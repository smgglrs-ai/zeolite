//! FuseAttentionPass — the SDPA arm, 1:1 (corpus-scoped) from
//! `dialect/IE/transforms/passes/fuse_attention.cpp`
//! (NPU40XX pipelines.cpp — member 43 of the DefaultHW IE tail).
//!
//! STAGE28-GQA: the decomposed gqa-rot graph carries a whole `IE.SDPA`
//! (the OV GQA decomposition's product); the reference converts it to
//! `IE.Attention` here — `FuseAttentionPass::safeRunOnFunc`'s
//! `func->walk([&](IE::SDPAOp ...))` (:990-1034) →
//! `createAttentionFromSDPA` (:471-505):
//! - `extractUnbroadcastedInput` on K/V (:542-600 — the
//!   WH-swap-Transpose / Reshape / AffineReshape / Broadcast peel);
//! - the V last-two-dims Transpose ("transpose_v", the
//!   [0..rank-2, rank-1, rank-2] order);
//! - the default scale const when the SDPA carries none (1/sqrt(E) as
//!   an f32 [1,1,1,1] const — the member-48 dump's
//!   dense<0.0883883461>);
//! - `isLegalAttentionDMAInputs` (:758-809) over
//!   `isLegalNonFlashAttentionDMAConfig` (VPU/utils/
//!   attention_dma_utils.cpp:27-35 — the {12,3600,3600,16,16} table):
//!   our config declines → `optimizeAttentionInputs` (:226-470, the
//!   GQA reshape / batch-to-channels arms) — a no-op on the corpus
//!   (batch 1, qChannels == kChannels), loud on reach;
//! - the `IE.Attention` create with operandSegmentSizes
//!   [1,1,1,1,1,0,0] (Q, K, V^T, mask, scale, no sink, no bias).
//!
//! The custom MatMul-pattern fusions (`createAttention`, :507-540) and
//! the AttentionDMA conversions (:1398-1420) do not fire on the corpus
//! (no MatMul→SoftMax chains exist before DecomposeAttention; the
//! flash path is what the OV frontend already declined) — loud on
//! reach.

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

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn elem_of(ctx: &IrContext, v: ValueId) -> ElemType {
    ctx.value(v).ty.elem_type
}

/// The LEGAL_NON_FLASH_ATTENTION_DMA_CONFIGS table
/// (attention_dma_utils.cpp:23-25) — the single config the non-flash
/// attention_dma kernel takes.
fn is_legal_non_flash_attention_dma_config(
    q_head_size: i64,
    t_sl: i64,
    s_sl: i64,
    e_dim: i64,
    e_v_dim: i64,
) -> bool {
    (q_head_size, t_sl, s_sl, e_dim, e_v_dim) == (12, 3600, 3600, 16, 16)
}

/// isLegalAttentionDMAInputs (fuse_attention.cpp:758-809).
fn is_legal_attention_dma_inputs(
    ctx: &IrContext,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    mask: Option<ValueId>,
) -> bool {
    for x in [q, k, v] {
        let rank = shape_of(ctx, x).len();
        if !(3..=4).contains(&rank) {
            return false;
        }
    }
    // a Boolean (i8) mask is not supported in legal configs (:776-783)
    if let Some(m) = mask {
        if elem_of(ctx, m) == ElemType::I8 {
            return false;
        }
    }
    let shape_q = shape_of(ctx, q);
    let shape_k = shape_of(ctx, k);
    let shape_v = shape_of(ctx, v);
    let rank_q = shape_q.len();
    let rank_k = shape_k.len();
    let rank_v = shape_v.len();
    let q_head_size = if rank_q == 3 {
        shape_q[0]
    } else {
        shape_q[0] * shape_q[1]
    };
    let t_sl = shape_q[rank_q - 2];
    let s_sl = shape_k[rank_k - 2];
    let e_dim = shape_k[rank_k - 1];
    // mirror AttentionOp type inference for the (possibly transposed) V
    let is_transposed_v = shape_k[rank_k - 2] != shape_v[rank_v - 2];
    let e_v_dim = if is_transposed_v {
        shape_v[rank_v - 2]
    } else {
        shape_v[rank_v - 1]
    };
    is_legal_non_flash_attention_dma_config(q_head_size, t_sl, s_sl, e_dim, e_v_dim)
}

/// extractUnbroadcastedInput (:542-600): peel the WH-swap Transpose /
/// Reshape / AffineReshape / Broadcast producer chain off a K/V input.
/// The peels feed the BROADCAST arm only — without a Broadcast the
/// function returns the ORIGINAL input (:600 `return input;`). The
/// Broadcast arm (:578-600): peel the broadcast (+ a further
/// Reshape/AffineReshape), verify the last two dims (seq len + embedding)
/// survive, build the expected shape with the UNBROADCASTED KV-head
/// count (MQA and GQA), and Reshape to it when needed.
fn extract_unbroadcasted_input(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input: ValueId,
) -> Result<ValueId, String> {
    let mut current = input;
    // (:542-543) the input's rank — the expected-shape reference
    let input_rank = shape_of(ctx, input).len();
    // the WH-swap Transpose peel (:545-549)
    if let Some(def) = ctx.defining_op(current) {
        if ctx.op(def).name == OpName::new("IE", "Transpose") {
            // isWHSwappingTranspose: the [0,1,3,2]-class order — the
            // peel only applies to the exact swap; our V-transpose is
            // created AFTER this call, so a pre-existing one here is
            // the reference's own product
            let order = crate::vpux::dialect::ie::transpose_order(ctx, def).unwrap_or_default();
            let rank = shape_of(ctx, ctx.op(def).operands[0]).len();
            let is_wh_swap = order.len() == rank
                && order.iter().enumerate().all(|(i, &o)| {
                    if i == rank - 2 {
                        o == rank as i64 - 1
                    } else if i == rank - 1 {
                        o == rank as i64 - 2
                    } else {
                        o == i as i64
                    }
                });
            if is_wh_swap {
                current = ctx.op(def).operands[0];
            }
        }
    }
    // (:551-552) currentShape — captured AFTER the transpose peel,
    // BEFORE the reshape peel (the expected-shape base)
    let current_shape = shape_of(ctx, current);
    // the Reshape/AffineReshape peel (:554-558)
    if let Some(def) = ctx.defining_op(current) {
        let n = ctx.op(def).name.to_string();
        if n == "IE.Reshape" || n == "IE.AffineReshape" {
            current = ctx.op(def).operands[0];
        }
    }
    // the Broadcast arm (:560-596)
    if let Some(def) = ctx.defining_op(current) {
        if ctx.op(def).name == OpName::new("IE", "Broadcast") {
            current = ctx.op(def).operands[0];
            // (:562-566) a further Reshape/AffineReshape under the
            // broadcast
            if let Some(d2) = ctx.defining_op(current) {
                let n2 = ctx.op(d2).name.to_string();
                if n2 == "IE.Reshape" || n2 == "IE.AffineReshape" {
                    current = ctx.op(d2).operands[0];
                }
            }
            let un_shape = shape_of(ctx, current);
            let un_rank = un_shape.len();
            // (:572-577) verify the last two dimensions (sequence
            // length and embedding dimension) match — else the whole
            // function is the identity
            if un_rank < 2
                || un_shape[un_rank - 1] != current_shape[input_rank - 1]
                || un_shape[un_rank - 2] != current_shape[input_rank - 2]
            {
                return Ok(input);
            }
            // (:579-582) build the expected shape preserving the actual
            // KV heads (supports both MQA and GQA)
            let mut expected = current_shape.clone();
            let unbroadcasted_heads = if un_rank == 2 {
                1
            } else {
                un_shape[un_rank - 3]
            };
            expected[input_rank - 3] = unbroadcasted_heads;
            // (:585-588) if the same rank, check the shape matches
            let needs_reshape = un_rank != input_rank || un_shape != expected;
            if needs_reshape {
                // (:590-593) IE::ReshapeOp::create(builder,
                // appendLoc(loc, "reshape_unbroadcast"), current, expected)
                let in_ty = ctx.value(current).ty.clone();
                let out_ty = crate::vpux::ir::types::NdType::new(
                    crate::vpux::ir::types::Shape(expected.clone()),
                    in_ty.order,
                    in_ty.elem_type,
                    in_ty.mem_kind,
                );
                let r = create_op_at(
                    ctx,
                    OpName::new("IE", "Reshape"),
                    vec![current],
                    vec![out_ty],
                    Some(crate::vpux::dialect::ie::append_loc_str(
                        loc,
                        "reshape_unbroadcast",
                    )),
                    anchor,
                );
                ctx.set_attr(r, "shape", Attribute::IntArray(expected));
                current = ctx.op(r).results[0];
            }
            return Ok(current);
        }
    }
    // (:598) no Broadcast — the ORIGINAL input (the peels above fed
    // only the broadcast detection)
    let _ = anchor;
    Ok(input)
}

/// extractUnbroadcastedMask (:136-207): peel the mask's
/// Squeeze/Reshape/AffineReshape → Select(Broadcast(cond), 0, -inf)
/// pattern so the kernel consumes 1x...x1xsSL via stride broadcast —
/// the new Select reads the UNBROADCASTED cond directly.
fn extract_unbroadcasted_mask(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    mask: Option<ValueId>,
) -> Option<ValueId> {
    let mask = mask?;
    let mut current = mask;
    // (:140-146) the shape-op peel
    if let Some(def) = ctx.defining_op(current) {
        let n = ctx.op(def).name.to_string();
        if n == "IE.Squeeze" || n == "IE.Reshape" || n == "IE.AffineReshape" {
            current = ctx.op(def).operands[0];
        }
    }
    // (:148-152) the Select
    let select = ctx.defining_op(current)?;
    if ctx.op(select).name != OpName::new("IE", "Select") {
        return None;
    }
    let sel_ops = ctx.op(select).operands.clone();
    if sel_ops.len() != 3 {
        return None;
    }
    // (:153-156) input1's Broadcast producer + the numpy gate
    let broadcast = ctx.defining_op(sel_ops[0])?;
    if ctx.op(broadcast).name != OpName::new("IE", "Broadcast") {
        return None;
    }
    match ctx.get_attr(select, "auto_broadcast") {
        Some(Attribute::Opaque(a)) if a == "NUMPY" => {}
        _ => return None,
    }
    let unbroadcasted_cond = ctx.op(broadcast).operands[0];
    // (:163-176) cond is 1x...x1xsSL at the broadcast mask's rank
    let cond_shape = shape_of(ctx, unbroadcasted_cond);
    let mask_shape = shape_of(ctx, ctx.op(broadcast).results[0]);
    if cond_shape.is_empty()
        || cond_shape.len() != mask_shape.len()
        || cond_shape.last() != mask_shape.last()
        || !cond_shape[..cond_shape.len() - 1].iter().all(|&d| d == 1)
    {
        return None;
    }
    // (:179-182) the broadcast output must match the Select output
    if shape_of(ctx, ctx.op(broadcast).results[0]) != shape_of(ctx, ctx.op(select).results[0]) {
        return None;
    }
    // (:184-204) both branches are 1-element float splat sentinels
    // (0 to keep, -inf to mask)
    if !is_mask_sentinel_splat(ctx, sel_ops[1]) || !is_mask_sentinel_splat(ctx, sel_ops[2]) {
        return None;
    }
    // (:206-207) the new Select on the unbroadcasted cond
    let out_ty = {
        let t = ctx.value(ctx.op(select).results[0]).ty.clone();
        NdType::new(Shape(cond_shape), t.order, t.elem_type, t.mem_kind)
    };
    let new_select = create_op_at(
        ctx,
        OpName::new("IE", "Select"),
        vec![unbroadcasted_cond, sel_ops[1], sel_ops[2]],
        vec![out_ty],
        Some(crate::vpux::dialect::ie::append_loc_str(
            loc,
            "unbroadcast_mask",
        )),
        anchor,
    );
    if let Some(a) = ctx.get_attr(select, "auto_broadcast").cloned() {
        ctx.set_attr(new_select, "auto_broadcast", a);
    }
    Some(ctx.op(new_select).results[0])
}

/// The 1-element float splat sentinel check (:187-203): 0.0 or -inf.
fn is_mask_sentinel_splat(ctx: &IrContext, v: ValueId) -> bool {
    let Some(def) = ctx.defining_op(v) else {
        return false;
    };
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return false;
    }
    let Some(bytes) = ctx
        .get_attr(def, "content_bytes")
        .and_then(|a| a.as_byte_slice())
    else {
        return false;
    };
    let ty_ = &ctx.value(v).ty;
    if !matches!(ty_.elem_type, ElemType::F16 | ElemType::F32 | ElemType::F64) {
        return false;
    }
    if ty_.shape.total_size().unwrap_or(0) != 1 {
        return false;
    }
    let val: f64 = match (ty_.elem_type, bytes.len()) {
        (ElemType::F32, 4) => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        (ElemType::F16, 2) => f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])) as f64,
        (ElemType::F64, 8) => f64::from_le_bytes(bytes[..8].try_into().unwrap()),
        _ => return false,
    };
    val == 0.0 || val.is_infinite() && val < 0.0
}

/// f16 -> f32 (exact upcast) — the same form fuse_scale.rs carries.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    let bits: u32 = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // subnormal
            let mut e = -1i32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e += 1;
            }
            (sign << 31) | (((127 - 15 - e) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f800000 | (mant << 13)
    } else {
        (sign << 31) | (((exp + 127 - 15) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// One GQA-reshapable operand (mask/bias/sink) — the
/// reshapeGQAOperand lambda (:316-363). The multi-batch pre-broadcast
/// path (operandBatch==batch && batch>1) is loud on reach (the corpus
/// is batch 1).
fn reshape_gqa_operand(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    operand: Option<ValueId>,
    name: &str,
    batch: i64,
    _k_channels: i64,
    q_channels: i64,
    new_batch: i64,
    new_q_channels: i64,
) -> Result<Option<ValueId>, String> {
    let Some(operand) = operand else {
        return Ok(operand);
    };
    let operand_shape = shape_of(ctx, operand);
    if operand_shape.len() != 4 {
        return Ok(Some(operand));
    }
    let (operand_batch, operand_channels) = (operand_shape[0], operand_shape[1]);
    if operand_batch == batch && operand_channels == 1 && batch > 1 {
        return Err(format!(
            "FuseAttention reshapeGQAOperand at '{loc}' hit the multi-batch \
             pre-broadcast path ({name}) — the Broadcast+AffineReshape build \
             (fuse_attention.cpp:325-348) is not translated"
        ));
    }
    let (mut new_ob, mut new_oc) = (operand_batch, operand_channels);
    if operand_channels == q_channels && operand_channels > 1 {
        new_oc = new_q_channels;
        if operand_batch == batch {
            new_ob = new_batch;
        }
    } else if operand_batch == batch && operand_batch > 1 {
        new_ob = new_batch;
    }
    if new_ob != operand_batch || new_oc != operand_channels {
        let new_shape = vec![new_ob, new_oc, operand_shape[2], operand_shape[3]];
        let in_ty = ctx.value(operand).ty.clone();
        let out_ty = NdType::new(
            Shape(new_shape.clone()),
            in_ty.order,
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let r = create_op_at(
            ctx,
            OpName::new("IE", "Reshape"),
            vec![operand],
            vec![out_ty],
            Some(crate::vpux::dialect::ie::append_loc_str(loc, name)),
            anchor,
        );
        ctx.set_attr(r, "shape", Attribute::IntArray(new_shape));
        return Ok(Some(ctx.op(r).results[0]));
    }
    Ok(Some(operand))
}

/// optimizeAttentionInputs (:226-470) — the GQA arm TRANSLATED (the
/// LLM fire: Q=[N,qC,H,W] K=[N,kC,H,W] -> Q=[N*kC,qC/kC,H,W]
/// K/V=[N*kC,1,H,W], the output reshaped back to [N,qC,tSL,vE]); the
/// batch-to-channels arm (batch != 1) is loud on reach.
#[allow(clippy::type_complexity)]
fn optimize_attention_inputs(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input_q: ValueId,
    input_k: ValueId,
    input_v: ValueId,
    mask: Option<ValueId>,
    bias: Option<ValueId>,
    sink: Option<ValueId>,
) -> Result<
    (
        ValueId,
        ValueId,
        ValueId,
        Option<ValueId>,
        Option<ValueId>,
        Option<ValueId>,
        bool,
        Vec<i64>,
    ),
    String,
> {
    let query_shape = shape_of(ctx, input_q);
    let rank = query_shape.len();
    if rank != 4 {
        // (:233-235) the identity return
        return Ok((input_q, input_k, input_v, mask, bias, sink, false, vec![]));
    }
    // (:238) the mask peel runs FIRST (before any arm)
    let mask = extract_unbroadcasted_mask(ctx, anchor, loc, mask).or(mask);
    let (batch, q_channels) = (query_shape[0], query_shape[1]);
    let key_shape = shape_of(ctx, input_k);
    let value_shape = shape_of(ctx, input_v);
    let (k_channels, v_channels) = (key_shape[1], value_shape[1]);
    let same_batch = key_shape[0] == batch && value_shape[0] == batch;
    // (:266-267) GQA: qHeads > kvHeads and kvHeads > 1
    let is_gqa = same_batch
        && q_channels > k_channels
        && k_channels > 1
        && k_channels == v_channels
        && q_channels % k_channels == 0;
    if is_gqa {
        // (:270-296) the GQA reshapes
        let (q_seq_len, q_head_dim) = (query_shape[2], query_shape[3]);
        let (k_seq_len, k_head_dim) = (key_shape[2], key_shape[3]);
        let (v_seq_len, v_head_dim) = (value_shape[2], value_shape[3]);
        let new_batch = batch * k_channels;
        let new_q_channels = q_channels / k_channels;
        let mk_reshape =
            |ctx: &mut IrContext, input: ValueId, new_shape: Vec<i64>, suffix: &str| -> ValueId {
                let in_ty = ctx.value(input).ty.clone();
                let out_ty = NdType::new(
                    Shape(new_shape.clone()),
                    in_ty.order,
                    in_ty.elem_type,
                    in_ty.mem_kind,
                );
                let r = create_op_at(
                    ctx,
                    OpName::new("IE", "Reshape"),
                    vec![input],
                    vec![out_ty],
                    Some(crate::vpux::dialect::ie::append_loc_str(loc, suffix)),
                    anchor,
                );
                ctx.set_attr(r, "shape", Attribute::IntArray(new_shape));
                ctx.op(r).results[0]
            };
        let optimized_q = mk_reshape(
            ctx,
            input_q,
            vec![new_batch, new_q_channels, q_seq_len, q_head_dim],
            "reshape_q_gqa",
        );
        let optimized_k = mk_reshape(
            ctx,
            input_k,
            vec![new_batch, 1, k_seq_len, k_head_dim],
            "reshape_k_gqa",
        );
        let optimized_v = mk_reshape(
            ctx,
            input_v,
            vec![new_batch, 1, v_seq_len, v_head_dim],
            "reshape_v_gqa",
        );
        let optimized_mask = reshape_gqa_operand(
            ctx,
            anchor,
            loc,
            mask,
            "reshape_mask_gqa",
            batch,
            k_channels,
            q_channels,
            new_batch,
            new_q_channels,
        )?;
        let optimized_bias = reshape_gqa_operand(
            ctx,
            anchor,
            loc,
            bias,
            "reshape_bias_gqa",
            batch,
            k_channels,
            q_channels,
            new_batch,
            new_q_channels,
        )?;
        let optimized_sink = reshape_gqa_operand(
            ctx,
            anchor,
            loc,
            sink,
            "reshape_sink_gqa",
            batch,
            k_channels,
            q_channels,
            new_batch,
            new_q_channels,
        )?;
        // (:365-368) needsReshapeBack + the [N, qC, tSL, vE] output
        // (dimension 2 from V — the existing convention)
        let orig_output_shape = vec![batch, q_channels, q_seq_len, v_seq_len];
        return Ok((
            optimized_q,
            optimized_k,
            optimized_v,
            optimized_mask,
            optimized_bias,
            optimized_sink,
            true,
            orig_output_shape,
        ));
    }
    if batch != 1 {
        return Err(format!(
            "FuseAttention optimizeAttentionInputs at '{loc}' hit the batch-to-channels \
             arm (batch {batch} != 1) — the N*C concentration build (fuse_attention.cpp:\
             370-468) is not translated"
        ));
    }
    Ok((input_q, input_k, input_v, mask, bias, sink, false, vec![]))
}

/// createAttentionFromSDPA (:471-505) — the corpus arm: the default
/// scale const + the IE.Attention create (optimizeAttentionInputs is a
/// proven no-op on the corpus config: batch 1, qChannels == kChannels —
/// both reshape arms decline; loud on any other shape).
fn create_attention_from_sdpa(
    ctx: &mut IrContext,
    sdpa: OpId,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    mask: Option<ValueId>,
    scale: Option<ValueId>,
) -> Result<(), String> {
    let loc = ctx.op(sdpa).loc.clone().unwrap_or_default();
    let before = InsertPos::Before(sdpa);

    let scale = match scale {
        Some(s) => s,
        None => {
            // (:477-486) 1/sqrt(E) as an f32 [rank-of-Q ones] const
            let e_dim = *shape_of(ctx, q).last().unwrap();
            let rank = shape_of(ctx, q).len();
            let scale_value = 1.0f32 / (e_dim as f32).sqrt();
            let bytes = scale_value.to_le_bytes().to_vec();
            let op = create_op_at(
                ctx,
                OpName::new("const", "Declare"),
                vec![],
                vec![ty(vec![1; rank], ElemType::F32)],
                Some(crate::vpux::dialect::ie::append_loc_str(&loc, "scale")),
                before,
            );
            ctx.set_attr(
                op,
                "content",
                Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
            );
            ctx.set_attr(op, "content_bytes", Attribute::Bytes(bytes.into()));
            ctx.op(op).results[0]
        }
    };

    // (:488-505) the input optimization + the Attention create
    let (
        mut final_q,
        mut final_k,
        mut final_v,
        mut final_mask,
        mut needs_reshape_back,
        mut orig_output_shape,
    ) = (q, k, v, mask, false, Vec::new());
    if !is_legal_attention_dma_inputs(ctx, q, k, v, mask) {
        // optimizeAttentionInputs (:226-470) — the GQA arm translated
        // (the LLM fire); the mask peel runs inside it
        let (fq, fk, fv, fm, _fb, _fs, nrb, oos) =
            optimize_attention_inputs(ctx, before, &loc, q, k, v, mask, None, None)?;
        final_q = fq;
        final_k = fk;
        final_v = fv;
        final_mask = fm;
        needs_reshape_back = nrb;
        orig_output_shape = oos;
    }

    // IE.Attention(Q, K, V^T, mask, scale, sink, bias)
    // (:496-498) — operandSegmentSizes [1,1,1,1,1,0,0]. The output
    // type follows the OPTIMIZED Q (AttentionOp type inference).
    let out = ty(shape_of(ctx, final_q), elem_of(ctx, final_q));
    let operands: Vec<ValueId> = [
        Some(final_q),
        Some(final_k),
        Some(final_v),
        final_mask,
        Some(scale),
    ]
    .into_iter()
    .flatten()
    .collect();
    let attention = create_op_at(
        ctx,
        OpName::new("IE", "Attention"),
        operands,
        vec![out],
        Some(crate::vpux::dialect::ie::append_loc_str(
            &loc,
            "attention_full",
        )),
        before,
    );
    ctx.set_attr(
        attention,
        "operandSegmentSizes",
        Attribute::IntArray(vec![1, 1, 1, 1, 1, 0, 0]),
    );
    let attention_out = ctx.op(attention).results[0];
    let old = ctx.op(sdpa).results[0];
    if needs_reshape_back {
        // (:500-503) reshape_output_channels_to_batch
        let in_ty = ctx.value(attention_out).ty.clone();
        let out_ty = NdType::new(
            Shape(orig_output_shape.clone()),
            in_ty.order,
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let rb = create_op_at(
            ctx,
            OpName::new("IE", "Reshape"),
            vec![attention_out],
            vec![out_ty],
            Some(crate::vpux::dialect::ie::append_loc_str(
                &loc,
                "reshape_output_channels_to_batch",
            )),
            before,
        );
        ctx.set_attr(rb, "shape", Attribute::IntArray(orig_output_shape));
        ctx.replace_all_uses_with(old, ctx.op(rb).results[0]);
    } else {
        ctx.replace_all_uses_with(old, attention_out);
    }
    ctx.erase_op(sdpa);
    Ok(())
}

/// FuseAttentionPass — safeRunOnFunc's SDPA walk (:990-1034).
pub struct FuseAttentionPass;

impl Pass for FuseAttentionPass {
    fn name(&self) -> &'static str {
        "IE.fuse-attention"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/fuse_attention.cpp:974-1034 + :471-505"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let body = module.module_block();
        let sdpas: Vec<OpId> = module
            .walk_block(body)
            .into_iter()
            .filter(|&op| module.op(op).name == OpName::new("IE", "SDPA"))
            .collect();
        for sdpa in sdpas {
            let err_pass = "IE.fuse-attention";
            convert_sdpa(module, sdpa).map_err(|e| PassError {
                pass: err_pass,
                message: e,
            })?;
        }
        Ok(())
    }
}

fn convert_sdpa(ctx: &mut IrContext, sdpa: OpId) -> Result<(), String> {
    let loc = ctx.op(sdpa).loc.clone().unwrap_or_default();
    let before = InsertPos::Before(sdpa);
    let operands = ctx.op(sdpa).operands.clone();
    // operandSegmentSizes [1,1,1,1,0,0]: Q, K, V, mask (no scale/sink)
    let (q, k, v) = (operands[0], operands[1], operands[2]);
    let mask = operands.get(3).copied();
    let scale = operands.get(4).copied();
    let sink = operands.get(5).copied();
    if sink.is_some() {
        return Err(format!(
            "FuseAttention at '{loc}': a sink-bearing SDPA is not translated \
             (fuse_attention.cpp:471-505 the sink arm)"
        ));
    }

    // (:996-1004) K/V rank in [3,4] and the seq dims equal
    let shape_k = shape_of(ctx, k);
    let shape_v = shape_of(ctx, v);
    let rank = shape_k.len();
    if !(3..=4).contains(&rank) {
        return Ok(()); // the walk skips it (the reference returns)
    }
    if shape_k[rank - 2] != shape_v[rank - 2] {
        return Ok(());
    }

    // extractUnbroadcastedInput on K and V (:1012-1013)
    let input_k = extract_unbroadcasted_input(ctx, before, &loc, k)?;
    let input_v = extract_unbroadcasted_input(ctx, before, &loc, v)?;

    // (:1020-1028) if the extracted K/V heads diverge, fall back to the
    // original operands
    let (input_k, input_v) = {
        let ek = shape_of(ctx, input_k);
        let ev = shape_of(ctx, input_v);
        if ek[rank - 3] != ev[rank - 3] {
            (k, v)
        } else {
            (input_k, input_v)
        }
    };

    // the V last-two-dims Transpose (:1030-1036)
    let mut order: Vec<i64> = (0..rank as i64 - 2).collect();
    order.push(rank as i64 - 1);
    order.push(rank as i64 - 2);
    let mut v_shape = shape_of(ctx, input_v);
    v_shape.swap(rank - 2, rank - 1);
    let transposed_v = create_op_at(
        ctx,
        OpName::new("IE", "Transpose"),
        vec![input_v],
        vec![ty(v_shape, elem_of(ctx, input_v))],
        Some(crate::vpux::dialect::ie::append_loc_str(
            &loc,
            "transpose_v",
        )),
        before,
    );
    ctx.set_attr(transposed_v, "order", Attribute::IntArray(order));
    let v_t = ctx.op(transposed_v).results[0];

    create_attention_from_sdpa(ctx, sdpa, q, input_k, v_t, mask, scale)
}
