//! DecomposeGroupQueryAttentionPass — 1:1 (corpus-scoped) from
//! `ov::pass::GroupQueryAttentionDecomposition`
//! (openvino src/common/transformations/src/transformations/op_conversions/
//! group_query_attention_decomposition.cpp:60-800 @ 88f8c6bf).
//!
//! THE POSITION (the stage28-gqa finding): the reference runs this
//! decomposition in the OV frontend, BEFORE the IE import
//! (`NGraphPasses::runNGraphPasses` → `addCommonOptimizationsPasses`,
//! IE.cpp:6148-6171) — gated by `isGQAFlashEligible`
//! (frontend/group_query_attention_utils.cpp:87-121): a GQA node the
//! flash kernel cannot take (NPU40XX requires optimizationLevel==3,
//! `isPlatformCompatible` :32-42; and the flash kernel needs
//! totalSeqLen >= GQA_FLASH_KERNEL_MIN_SEQ_LEN=512, :34/:103) is
//! DECOMPOSED into RoPE + ScatterUpdate + mask + SDPA primitives, and
//! `ConvertGQAToAttentionDMA` (which only fires when the import kept
//! the GQA — "parsed directly to AttentionDMA at import time when
//! eligible", fuse_attention.cpp:1398-1401) runs as a NO-OP on it.
//!
//! zattn-gqa-rot's GQA (past_key [1,1,4,128] → totalSeqLen=4 < 512)
//! is NOT flash-eligible at ANY optimization level: the reference's
//! IR entering the IE pipeline is the DECOMPOSED graph (refdump
//! `zattn-gqa-rot` BEFORE ConvertVariadicSplitToStridedSlice — the
//! 55-op raw-import form; the golden blob's task.dpu + shave.text
//! sections are its product). The wave-4 "convert-gqa-to-attention-dma
//! fires on zattn-gqa-rot" pin recorded OUR chain's behavior, not the
//! reference's — corrected this session.
//!
//! Our substrate imports the XML directly (no ov pass manager), so the
//! decomposition runs at the head of the IE chain — positionally the
//! OV pre-import pass. The output is pinned against the reference's
//! raw-import dump (op sequence, types, attrs, constant values — the
//! canonical-ov-model serialization, NPU_SERIALIZE_CANONICAL_MODEL=1).
//!
//! LOC NAMES (a finding): the reference's decomposed nodes carry ov
//! process-global instance-counter names (ov::Node::m_next_instance_id,
//! node.cpp:57 — "Reshape_483", "Constant_2771"); the counter depends
//! on every node construction inside libopenvino's pass machinery and
//! is not 1:1-translatable. Loc names provably do not reach the blob
//! (zattn-rope/zattn-m4 are byte-identical with our own loc chains);
//! this pass uses appendLoc chains off the GQA's own loc.

use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
    let rank = shape.len();
    NdType::new(
        Shape(shape),
        DimsOrder::from_num_dims(rank),
        elem,
        MemoryKind::DDR,
    )
}

fn elem_of(ctx: &IrContext, v: ValueId) -> ElemType {
    ctx.value(v).ty.elem_type
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn set_auto_broadcast(ctx: &mut IrContext, op: OpId) {
    ctx.set_attr(op, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
}

/// A const.Declare over raw little-endian element bytes (the ov
/// Constant the decomposition builds, `v0::Constant::create`).
fn create_const(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    shape: Vec<i64>,
    elem: ElemType,
    bytes: Vec<u8>,
) -> ValueId {
    let op = create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty(shape, elem)],
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(
        op,
        "content",
        Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
    );
    ctx.set_attr(op, "content_bytes", Attribute::Bytes(bytes));
    ctx.op(op).results[0]
}

fn create_const_i64(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    shape: Vec<i64>,
    values: &[i64],
) -> ValueId {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    create_const(ctx, anchor, loc, shape, ElemType::I64, bytes)
}

/// `v0::Constant::create(T, {}, {-65504.0f})` — the f16 `lowest()`
/// the mask's Select builds (`std::numeric_limits<ov::float16>::lowest()`,
/// group_query_attention_decomposition.cpp:509-511).
fn create_const_f16(ctx: &mut IrContext, anchor: InsertPos, loc: &str, value_f32: f32) -> ValueId {
    let bits = crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(value_f32);
    create_const(
        ctx,
        anchor,
        loc,
        vec![],
        ElemType::F16,
        bits.to_le_bytes().to_vec(),
    )
}

/// The imported IE.Reshape form: (input, shape-const) operands + the
/// parsed `shape` attr (our parse_reshape, IE.cpp:2190-2236).
fn reshape(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input: ValueId,
    shape_const: ValueId,
    out_shape: Vec<i64>,
) -> ValueId {
    let elem = elem_of(ctx, input);
    let op = create_op_at(
        ctx,
        OpName::new("IE", "Reshape"),
        vec![input, shape_const],
        vec![ty(out_shape.clone(), elem)],
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(op, "shape", Attribute::IntArray(out_shape));
    ctx.op(op).results[0]
}

/// The imported IE.Transpose form: (input, order-const) operands, no
/// attrs (our parse_transpose, IE.cpp:2737-2762 — the order rides as
/// the constant operand).
fn transpose(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input: ValueId,
    order_const: ValueId,
    order: &[i64],
    out_shape: Vec<i64>,
) -> ValueId {
    let elem = elem_of(ctx, input);
    let op = create_op_at(
        ctx,
        OpName::new("IE", "Transpose"),
        vec![input, order_const],
        vec![ty(out_shape, elem)],
        Some(loc.to_string()),
        anchor,
    );
    // the raw-import form: the order rides as the const operand, no
    // attr (our parse_transpose; the PostImport canonicalizer's
    // ConvertConstToAttr folds it into `order`)
    let _ = order;
    ctx.op(op).results[0]
}

/// The imported IE.VariadicSplit form: 1 data operand + axis /
/// split_lengths attrs (the const axis/split inputs fold at import —
/// the reference's own raw-import dump form).
fn variadic_split(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input: ValueId,
    axis: i64,
    split_lengths: Vec<i64>,
    out_shapes: Vec<Vec<i64>>,
) -> Vec<ValueId> {
    let elem = elem_of(ctx, input);
    let tys: Vec<NdType> = out_shapes.into_iter().map(|s| ty(s, elem)).collect();
    let op = create_op_at(
        ctx,
        OpName::new("IE", "VariadicSplit"),
        vec![input],
        tys,
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(
        op,
        "axis",
        Attribute::Int {
            value: axis,
            width: 64,
        },
    );
    ctx.set_attr(op, "split_lengths", Attribute::IntArray(split_lengths));
    ctx.op(op).results.clone()
}

/// An eltwise (Add/Subtract/Multiply/Greater) in the imported form.
fn eltwise(
    ctx: &mut IrContext,
    anchor: InsertPos,
    name: &str,
    loc: &str,
    a: ValueId,
    b: ValueId,
    out: NdType,
) -> ValueId {
    let op = create_op_at(
        ctx,
        OpName::new("IE", name),
        vec![a, b],
        vec![out],
        Some(loc.to_string()),
        anchor,
    );
    set_auto_broadcast(ctx, op);
    ctx.op(op).results[0]
}

/// `rotaryEmbedding` (:562-660) — the INTERLEAVED arm, corpus-scoped
/// (rotary_interleaved=true; is_partial_rotary=false — the eligibility
/// gate already checked 2*cos.shape[-1] == head_size... NOTE: the OV
/// decomposition supports partial rotary via Slice+ScatterUpdate; the
/// corpus is full-rotary, the partial arm is loud).
///
/// The ov-level ConstantFolding/CommonOptimizations normalizations the
/// reference's frontend applies to the raw decomposition output are
/// applied at creation here (each cited): the ShapeOf/Range/Concat
/// shape constants fold to Const, the Unsqueeze(cos/sin, [0,1]) becomes
/// a Reshape to [1,1,S,E/2], and the fresh per-call perm const stays a
/// distinct constant (perm_5d per rotaryEmbedding call — Q and K each
/// carry their own [0,1,2,4,3], SharedOpOptimization does not merge
/// them in the reference's canonical model).
fn rotary_embedding(
    ctx: &mut IrContext,
    anchor: InsertPos,
    base_loc: &str,
    input: ValueId,
    cos: ValueId,
    sin: ValueId,
) -> Result<ValueId, String> {
    let in_shape = shape_of(ctx, input);
    let (b, n, s) = (in_shape[0], in_shape[1], in_shape[2]);
    let head_size = *in_shape.last().unwrap();
    let half = head_size / 2;
    let elem = elem_of(ctx, input);

    // deinterleave_5d = Concat(dim_bns, half_head_size, two) (:612) —
    // Const [b, n, s, half, 2]
    let deinterleave_5d = create_const_i64(
        ctx,
        anchor,
        &format!("{base_loc}.deinterleave_5d"),
        vec![5],
        &[b, n, s, half, 2],
    );
    let reshaped_5d = reshape(
        ctx,
        anchor,
        &format!("{base_loc}.reshaped_5d"),
        input,
        deinterleave_5d,
        vec![b, n, s, half, 2],
    );
    // perm_5d [0,1,2,4,3] (:606) — a FRESH const per call
    let perm_5d = create_const_i64(
        ctx,
        anchor,
        &format!("{base_loc}.perm_5d"),
        vec![5],
        &[0, 1, 2, 4, 3],
    );
    let transposed_5d = transpose(
        ctx,
        anchor,
        &format!("{base_loc}.transposed_5d"),
        reshaped_5d,
        perm_5d,
        &[0, 1, 2, 4, 3],
        vec![b, n, s, 2, half],
    );
    // reshape back to the input shape (:615) — input_shape = ShapeOf
    // folded to the Const [b,n,s,head_size]
    let input_shape_const = create_const_i64(
        ctx,
        anchor,
        &format!("{base_loc}.input_shape"),
        vec![4],
        &[b, n, s, head_size],
    );
    let rope_input = reshape(
        ctx,
        anchor,
        &format!("{base_loc}.deinterleaved"),
        transposed_5d,
        input_shape_const,
        vec![b, n, s, head_size],
    );

    // VariadicSplit(rope_input, axis=-1, [half, half]) (:621-625)
    let halves = variadic_split(
        ctx,
        anchor,
        &format!("{base_loc}.split"),
        rope_input,
        -1,
        vec![half, half],
        vec![vec![b, n, s, half], vec![b, n, s, half]],
    );

    // res_0 = first*cos - second*sin; res_1 = second*cos + first*sin
    // (:626-634)
    let first_mul_cos = eltwise(
        ctx,
        anchor,
        "Multiply",
        &format!("{base_loc}.first_mul_cos"),
        halves[0],
        cos,
        ty(vec![b, n, s, half], elem),
    );
    let second_mul_sin = eltwise(
        ctx,
        anchor,
        "Multiply",
        &format!("{base_loc}.second_mul_sin"),
        halves[1],
        sin,
        ty(vec![b, n, s, half], elem),
    );
    let res_0 = eltwise(
        ctx,
        anchor,
        "Subtract",
        &format!("{base_loc}.res_0"),
        first_mul_cos,
        second_mul_sin,
        ty(vec![b, n, s, half], elem),
    );
    let second_mul_cos = eltwise(
        ctx,
        anchor,
        "Multiply",
        &format!("{base_loc}.second_mul_cos"),
        halves[1],
        cos,
        ty(vec![b, n, s, half], elem),
    );
    let first_mul_sin = eltwise(
        ctx,
        anchor,
        "Multiply",
        &format!("{base_loc}.first_mul_sin"),
        halves[0],
        sin,
        ty(vec![b, n, s, half], elem),
    );
    let res_1 = eltwise(
        ctx,
        anchor,
        "Add",
        &format!("{base_loc}.res_1"),
        second_mul_cos,
        first_mul_sin,
        ty(vec![b, n, s, half], elem),
    );
    // Concat(res_0, res_1, -1) (:634)
    let concat = create_op_at(
        ctx,
        OpName::new("IE", "Concat"),
        vec![res_0, res_1],
        vec![ty(vec![b, n, s, head_size], elem)],
        Some(format!("{base_loc}.concat")),
        anchor,
    );
    ctx.set_attr(
        concat,
        "per_axis",
        Attribute::Int {
            value: -1,
            width: 64,
        },
    );
    let output = ctx.op(concat).results[0];

    // re-interleave (:642-645): reshape [b,n,s,2,half] → transpose →
    // reshape back
    let reinterleave_5d = create_const_i64(
        ctx,
        anchor,
        &format!("{base_loc}.reinterleave_5d"),
        vec![5],
        &[b, n, s, 2, half],
    );
    let result_5d = reshape(
        ctx,
        anchor,
        &format!("{base_loc}.result_5d"),
        output,
        reinterleave_5d,
        vec![b, n, s, 2, half],
    );
    let result_transposed = transpose(
        ctx,
        anchor,
        &format!("{base_loc}.result_transposed"),
        result_5d,
        perm_5d,
        &[0, 1, 2, 4, 3],
        vec![b, n, s, half, 2],
    );
    Ok(reshape(
        ctx,
        anchor,
        &format!("{base_loc}.reinterleaved"),
        result_transposed,
        input_shape_const,
        vec![b, n, s, head_size],
    ))
}

/// `decompose` (:82-396) — the corpus branch: do_rotary + interleaved,
/// full-length static cache, causal, no window, no sink, no external
/// bias, scale == 0, no KV quantization, kv_num_heads_factor == 1.
/// The not-taken branches are loud.
fn decompose(ctx: &mut IrContext, gqa: OpId) -> Result<(), String> {
    let loc = ctx.op(gqa).loc.clone().unwrap_or_default();
    let before = InsertPos::Before(gqa);
    let gqa_name = loc.clone();

    let operands = ctx.op(gqa).operands.clone();
    if operands.len() < 9 {
        return Err(format!(
            "GroupQueryAttention at '{loc}' has {} inputs (the corpus prefix is 9)",
            operands.len()
        ));
    }
    let query = operands[0];
    let key = operands[1];
    let value = operands[2];
    let past_key = operands[3];
    let past_value = operands[4];
    let seqlens_k = operands[5];

    let q_shape = shape_of(ctx, query);
    let (b, n) = (q_shape[0], q_shape[1]);
    let s = q_shape[2];
    let head_size = q_shape[3];

    // The mask Select constants (:503-519): typed_zero and the
    // finite f16 lowest() (NOT -inf — a fully-masked row would
    // softmax to NaN).
    let typed_zero = create_const_f16(ctx, before, &format!("{gqa_name}.typed_zero"), 0.0);
    let minus_inf = create_const_f16(ctx, before, &format!("{gqa_name}.minus_inf"), -65504.0);

    // seqlens_k → i64, real_seqlens = seqlens + 1, past_seqlen =
    // real_seqlens - current_seqlen (:145-150). The OV frontend folds
    // the chain into Add(Convert(seqlens_k), const(1 - S))
    // (ConvertSubtractWithConstant + the associative Add fusion —
    // pinned on the canonical model: Constant_2771 = [1-S]).
    let convert_459 = create_op_at(
        ctx,
        OpName::new("IE", "Convert"),
        vec![seqlens_k],
        vec![ty(vec![1], ElemType::I64)],
        Some(format!("{gqa_name}.seqlens_k_to_si64")),
        before,
    );
    ctx.set_attr(convert_459, "dst_elem_type", Attribute::Str("i64".into()));
    let convert_v = ctx.op(convert_459).results[0];
    let one_minus_s = create_const_i64(
        ctx,
        before,
        &format!("{gqa_name}.past_seqlen_const"),
        vec![1],
        &[1 - s],
    );
    let past_seqlen = eltwise(
        ctx,
        before,
        "Add",
        &format!("{gqa_name}.past_seqlen"),
        convert_v,
        one_minus_s,
        ty(vec![1], ElemType::I64),
    );

    // do_rotary (:153-175): position_ids = Range(0, S, 1) + past_seqlen
    // — the Range folds to the Const [0..S), the Add stays (dynamic
    // operand).
    let do_rotary = matches!(ctx.get_attr(gqa, "do_rotary"), Some(Attribute::Bool(true)))
        || ctx.get_attr(gqa, "do_rotary").is_some();
    if !do_rotary {
        return Err(format!(
            "GroupQueryAttention at '{loc}' without do_rotary is not translated \
             (group_query_attention_decomposition.cpp:153-175 non-rotary arm)"
        ));
    }
    let rotary_interleaved = ctx.get_attr(gqa, "rotary_interleaved").is_some();
    if !rotary_interleaved {
        return Err(format!(
            "GroupQueryAttention at '{loc}' with non-interleaved rotary is not translated \
             (group_query_attention_decomposition.cpp:602-616 the PAIRS arm)"
        ));
    }
    let range_const = create_const_i64(
        ctx,
        before,
        &format!("{gqa_name}.position_range"),
        vec![s],
        &(0..s).collect::<Vec<i64>>(),
    );
    let position_ids = eltwise(
        ctx,
        before,
        "Add",
        &format!("{gqa_name}.position_ids"),
        past_seqlen,
        range_const,
        ty(vec![s], ElemType::I64),
    );

    // cos = Gather(cos_cache, position_ids, axis=0); the Unsqueeze to
    // [1,1,S,half] (:171-173 + :593-595) — the Unsqueeze normalizes to
    // a Reshape (canonical form).
    let cos_cache = operands[7];
    let sin_cache = operands[8];
    let cache_shape = shape_of(ctx, cos_cache);
    let half = cache_shape[1];
    if 2 * half != head_size {
        return Err(format!(
            "GroupQueryAttention at '{loc}' with partial rotary embedding is not translated \
             (group_query_attention_decomposition.cpp:578-590 the Slice/ScatterUpdate arm)"
        ));
    }
    let make_rotary_table = |ctx: &mut IrContext, cache: ValueId, name: &str| -> ValueId {
        let gather = create_op_at(
            ctx,
            OpName::new("IE", "Gather"),
            vec![cache, position_ids],
            vec![ty(vec![s, half], elem_of(ctx, cache))],
            Some(format!("{gqa_name}.{name}_gather")),
            before,
        );
        for (k, v) in [
            (
                "axis",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            ),
            (
                "batch_dims",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            ),
            (
                "indices_rank",
                Attribute::Int {
                    value: 1,
                    width: 64,
                },
            ),
        ] {
            ctx.set_attr(gather, k, v);
        }
        let gathered = ctx.op(gather).results[0];
        let shape_const = create_const_i64(
            ctx,
            before,
            &format!("{gqa_name}.{name}_unsqueeze"),
            vec![4],
            &[1, 1, s, half],
        );
        reshape(
            ctx,
            before,
            &format!("{gqa_name}.{name}_4d"),
            gathered,
            shape_const,
            vec![1, 1, s, half],
        )
    };
    let cos = make_rotary_table(ctx, cos_cache, "cos");
    let sin = make_rotary_table(ctx, sin_cache, "sin");

    // Q = rotaryEmbedding(Q, cos, sin, interleaved); K = same (:173-174)
    let q_rot = rotary_embedding(ctx, before, &format!("{gqa_name}.rope_q"), query, cos, sin)?;
    let k_rot = rotary_embedding(ctx, before, &format!("{gqa_name}.rope_k"), key, cos, sin)?;

    // Static full-length cache (:275-288): ScatterUpdate the current
    // K/V in at [past_seqlen, past_seqlen+S) along axis 2. The ov form
    // carries the axis as a Constant input; the reference's PostImport
    // canonicalizer folds it into the axis attr — created folded here.
    let scatter_axis = 2i64;
    let make_scatter =
        |ctx: &mut IrContext, past: ValueId, updates: ValueId, name: &str| -> ValueId {
            let out_shape = shape_of(ctx, past);
            let op = create_op_at(
                ctx,
                OpName::new("IE", "ScatterUpdate"),
                vec![past, position_ids, updates],
                vec![ty(out_shape, elem_of(ctx, past))],
                Some(format!("{gqa_name}.{name}")),
                before,
            );
            ctx.set_attr(
                op,
                "axis_value",
                Attribute::Int {
                    value: scatter_axis,
                    width: 64,
                },
            );
            ctx.op(op).results[0]
        };
    let k_full = make_scatter(ctx, past_key, k_rot, "scatter_k");
    let v_full = make_scatter(ctx, past_value, value, "scatter_v");
    let present_k = k_full;
    let present_v = v_full;

    // kv_num_heads_factor broadcast (:313-327) — corpus: num_heads ==
    // kv_num_heads == 1, factor 1, the arm does not fire.
    let num_heads = ctx
        .get_attr(gqa, "num_heads")
        .and_then(|a| a.as_int())
        .unwrap_or(1);
    let kv_num_heads = ctx
        .get_attr(gqa, "kv_num_heads")
        .and_then(|a| a.as_int())
        .unwrap_or(1);
    if num_heads / kv_num_heads > 1 {
        return Err(format!(
            "GroupQueryAttention at '{loc}' with kv_num_heads_factor > 1 is not translated \
             (group_query_attention_decomposition.cpp:313-327 the broadcast arm)"
        ));
    }

    // make_attention_mask (:443-546), the causal arm (:475-492), no
    // window, no bias: hori_range = Unsqueeze(Range(0, kv_len), 0),
    // vert_range = Unsqueeze(Range(0, S), 1) + past_seqlen, masked =
    // Greater(hori, vert) — the Ranges fold to Consts ([1,S] / [S,1])
    // and the vert Add keeps the dynamic past_seqlen.
    let kv_len = shape_of(ctx, k_full)[2];
    let hori = create_const_i64(
        ctx,
        before,
        &format!("{gqa_name}.hori_range"),
        vec![1, kv_len],
        &(0..kv_len).collect::<Vec<i64>>(),
    );
    let vert_range = create_const_i64(
        ctx,
        before,
        &format!("{gqa_name}.vert_range"),
        vec![s, 1],
        &(0..s).collect::<Vec<i64>>(),
    );
    let vert = eltwise(
        ctx,
        before,
        "Add",
        &format!("{gqa_name}.vert"),
        past_seqlen,
        vert_range,
        ty(vec![s, 1], ElemType::I64),
    );
    let greater = create_op_at(
        ctx,
        OpName::new("IE", "Greater"),
        vec![hori, vert],
        vec![ty(vec![s, kv_len], ElemType::I8)],
        Some(format!("{gqa_name}.mask_greater")),
        before,
    );
    set_auto_broadcast(ctx, greater);
    let masked = ctx.op(greater).results[0];

    // Select(masked, minus_inf, typed_zero) (:519)
    let select = create_op_at(
        ctx,
        OpName::new("IE", "Select"),
        vec![masked, minus_inf, typed_zero],
        vec![ty(vec![s, kv_len], ElemType::F16)],
        Some(format!("{gqa_name}.mask_select")),
        before,
    );
    set_auto_broadcast(ctx, select);
    let mask = ctx.op(select).results[0];

    // make_sdpa (:381-386): scale == 0 and a mask exists → the 4-input
    // v13::ScaledDotProductAttention with is_causal=false (the mask
    // carries the causality).
    let attr_scale = match ctx.get_attr(gqa, "scale") {
        Some(Attribute::Opaque(s)) => s
            .trim_start_matches("F32(")
            .trim_end_matches(')')
            .parse::<f32>()
            .unwrap_or(0.0),
        _ => 0.0,
    };
    if attr_scale != 0.0 {
        return Err(format!(
            "GroupQueryAttention at '{loc}' with explicit scale is not translated \
             (group_query_attention_decomposition.cpp:373-383 the scale-node arm)"
        ));
    }
    let sdpa = create_op_at(
        ctx,
        OpName::new("IE", "SDPA"),
        vec![q_rot, k_full, v_full, mask],
        vec![ty(vec![b, n, s, head_size], elem_of(ctx, query))],
        Some(format!("{gqa_name}.sdpa")),
        before,
    );
    ctx.set_attr(
        sdpa,
        "operandSegmentSizes",
        Attribute::IntArray(vec![1, 1, 1, 1, 0, 0]),
    );
    let sdpa_out = ctx.op(sdpa).results[0];

    // Output (:388-393): Transpose(perm 0,2,1,3) + Reshape(dim_merge
    // [0,0,-1], special_zero) — the pair folds to the single Reshape
    // [b, s, n*head] (canonical form: Constant_2861 = [1,4,128]).
    let output_shape_const = create_const_i64(
        ctx,
        before,
        &format!("{gqa_name}.output_shape"),
        vec![3],
        &[b, s, n * head_size],
    );
    let output = reshape(
        ctx,
        before,
        &format!("{gqa_name}.output_reshape"),
        sdpa_out,
        output_shape_const,
        vec![b, s, n * head_size],
    );

    // replace_node (:74): output + present_k + present_v. The corpus
    // Result consumes output only; a present output with users is loud.
    let results = ctx.op(gqa).results.clone();
    if results.len() != 3 {
        return Err(format!(
            "GroupQueryAttention at '{loc}' has {} outputs (expected 3)",
            results.len()
        ));
    }
    for (i, present) in results.iter().enumerate().skip(1) {
        if !ctx.users(*present).is_empty() {
            return Err(format!(
                "GroupQueryAttention at '{loc}' present output {i} has users — the \
                 decomposed present_k/present_v routing is not translated"
            ));
        }
    }
    let old_output = results[0];
    // replace_node (:74) — the output rewires FIRST (the uses ride the
    // result value), then the GQA (with its dead present results) dies.
    ctx.replace_all_uses_with(old_output, output);
    ctx.erase_op(gqa);
    let _ = (present_k, present_v);
    Ok(())
}

/// DecomposeGroupQueryAttentionPass — the OV frontend's
/// GroupQueryAttentionDecomposition at the head of the IE chain.
pub struct DecomposeGroupQueryAttentionPass;

impl Pass for DecomposeGroupQueryAttentionPass {
    fn name(&self) -> &'static str {
        "IE.decompose-group-query-attention"
    }
    fn reference(&self) -> &'static str {
        "openvino src/common/transformations/src/transformations/op_conversions/\
         group_query_attention_decomposition.cpp:60-800 (via IE.cpp:6148-6171)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let body = module.module_block();
        let gqas: Vec<OpId> = module
            .walk_block(body)
            .into_iter()
            .filter(|&op| module.op(op).name == OpName::new("IE", "GroupQueryAttention"))
            .collect();
        for gqa in gqas {
            decompose(module, gqa).map_err(|e| PassError {
                pass: "IE.decompose-group-query-attention",
                message: e,
            })?;
        }
        Ok(())
    }
}
