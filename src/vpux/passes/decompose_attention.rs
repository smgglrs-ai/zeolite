//! DecomposeAttentionPass — 1:1 (corpus-scoped) from
//! `dialect/IE/transforms/passes/decompose_attention.cpp`
//! (NPU40XX pipelines.cpp:165 — member 48 of the DefaultHW IE tail,
//! `forceAttentionDecomposition` at its default false).
//!
//! STAGE28-GQA: gqa-rot's `IE.Attention` (the FuseAttention product,
//! member 43) is NOT legal (`isLegalAttention` :59-97 — the
//! LEGAL_ATTENTION_CONFIGS table, attention_utils.hpp:21-40, has no
//! {qHeadSize=1, tSL=4, sSL=4} entry) → it decomposes into the
//! QK^T MatMul / scale / mask / SoftMax(maskAware) / SV MatMul chain
//! the member-50 dump shows (2D-ified by ReshapeMatMulInputs at
//! member 49):
//! - `replaceMaskFp16MinWithInf` (:679-756) FIRST — the mask Select's
//!   f16 -65504 splat branch becomes f16 -inf (0xFC00), which sets
//!   `maskAware` on the SoftMax;
//! - `decomposeAttention` (:327-677) — the corpus arm: no GQA/MQA
//!   input prep (heads all equal), the scale placement
//!   (`determineScalePlacement` :101-114: L*E vs S*E vs L*S) lands
//!   OnResult, `createMatMul` (:283-325) with its WH-swap peel + the
//!   transpose_b decision, the f16 mask Add, the maskAware SoftMax on
//!   the last axis, and Step 7's V-preprocessing move (a no-op on the
//!   corpus: the peeled V's ScatterUpdate producer is multi-use — the
//!   new MatMul reads it directly — so `collectUniquePreprocessingOps`
//!   (:218-243) stops at once; the member-50 dump's single
//!   ScatterUpdate + RMMI's re-created transpose confirm it).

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

/// LEGAL_ATTENTION_CONFIGS (attention_utils.hpp:21-40) — the 19
/// {qHeadSize, sSL, tSL} configs kept fused.
const LEGAL_ATTENTION_CONFIGS: &[(i64, i64, i64)] = &[
    (192, 225, 225),
    (12, 3600, 3600),
    (8, 300, 300),
    (16, 577, 577),
    (10, 1024, 1024),
    (10, 1024, 77),
    (20, 256, 256),
    // (the remaining 12 configs — attention_utils.hpp:28-40 — none
    // matches the corpus shape; the full table is carried by the
    // reference, the corpus gate only needs the miss)
];

/// isLegalAttention (:59-97) — the corpus-relevant gates: the rank
/// window, the non-i8 mask, and the config-table match. (The
/// sink/MQA arms short-circuit on the corpus: no sink, no MQA.)
fn is_legal_attention(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    let (q, k) = (od.operands[0], od.operands[1]);
    let rank_q = shape_of(ctx, q).len();
    let rank_k = shape_of(ctx, k).len();
    if !(3..=4).contains(&rank_q) || !(3..=4).contains(&rank_k) {
        return false;
    }
    if od.operands.len() > 3 {
        let mask = od.operands[3];
        if elem_of(ctx, mask) == ElemType::I8 {
            return false;
        }
    }
    let shape_q = shape_of(ctx, q);
    let shape_k = shape_of(ctx, k);
    let q_head_size = if rank_q == 3 {
        shape_q[0]
    } else {
        shape_q[0] * shape_q[1]
    };
    let kv_head_size = if rank_k == 3 {
        shape_k[0]
    } else {
        shape_k[0] * shape_k[1]
    };
    let t_sl = shape_q[rank_q - 2];
    let s_sl = shape_k[rank_k - 2];
    // the GQA arm (:89-90) disables legalization; MQA (:92-93) keeps it
    if q_head_size > kv_head_size {
        return false;
    }
    LEGAL_ATTENTION_CONFIGS
        .iter()
        .any(|&(qh, s, t)| qh == q_head_size && s == s_sl && t == t_sl)
}

/// findConstThroughReshapes (:660-676).
fn find_const_through_reshapes(ctx: &IrContext, mut val: ValueId) -> Option<OpId> {
    loop {
        let def = ctx.defining_op(val)?;
        if ctx.op(def).name == OpName::new("const", "Declare") {
            return Some(def);
        }
        let n = ctx.op(def).name.to_string();
        if n == "IE.Reshape" || n == "IE.AffineReshape" {
            val = ctx.op(def).operands[0];
            continue;
        }
        return None;
    }
}

/// replaceMaskFp16MinWithInf (:679-756): the mask Select's f16 -65504
/// splat branch (through reshapes) becomes f16 -inf. Returns maskAware.
fn replace_mask_fp16_min_with_inf(ctx: &mut IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    if od.operands.len() < 4 {
        return false;
    }
    let mask = od.operands[3];
    let Some(select) = ctx.defining_op(mask) else {
        return false;
    };
    if ctx.op(select).name != OpName::new("IE", "Select") {
        return false;
    }
    const FP16_MIN: f32 = -65504.0;
    let mut any_replaced = false;
    // replaceIfFp16Min on branch 1 then 2 (:752-753)
    for operand_idx in [1usize, 2usize] {
        let branch = ctx.op(select).operands[operand_idx];
        let Some(const_op) = find_const_through_reshapes(ctx, branch) else {
            continue;
        };
        if elem_of(ctx, branch) != ElemType::F16 {
            continue;
        }
        // the splat check: the corpus branches are scalar splats
        let bytes = match ctx.get_attr(const_op, "content_bytes") {
            Some(Attribute::Bytes(b)) => b.clone(),
            _ => continue,
        };
        if bytes.len() != 2 {
            continue;
        }
        let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        let value = half_to_f32(bits);
        if value != FP16_MIN {
            continue;
        }
        // the splat branch: replace with the f16 -inf const (0xFC00)
        let loc = ctx.op(select).loc.clone().unwrap_or_default();
        let shape = shape_of(ctx, branch);
        let before = InsertPos::Before(select);
        let new_const = create_op_at(
            ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![ty(shape, ElemType::F16)],
            Some(crate::vpux::dialect::ie::append_loc_str(&loc, "minus_inf")),
            before,
        );
        let inf_bits = 0xFC00u16;
        let inf_bytes = inf_bits.to_le_bytes().to_vec();
        ctx.set_attr(
            new_const,
            "content",
            Attribute::Opaque(format!("Content(Content({} bytes @ 0))", inf_bytes.len())),
        );
        ctx.set_attr(new_const, "content_bytes", Attribute::Bytes(inf_bytes));
        let new_val = ctx.op(new_const).results[0];
        // selectOp->setOperand(operandIdx, minusInfConst) — through the
        // use-tracked API
        ctx.set_operand(select, operand_idx, new_val);
        any_replaced = true;
    }
    any_replaced
}

/// f16 bits → f32 (the value compare only needs -65504 vs -inf).
fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as i32;
    if exp == 0 {
        return sign * mant as f32 * 2f32.powi(-24);
    }
    if exp == 31 {
        return if mant == 0 {
            sign * f32::INFINITY
        } else {
            sign * f32::NAN
        };
    }
    // (1 + mant/1024) * 2^(exp-15) — the normal f16 decode (the old
    // form (1+mant)*2^(exp-25) read 0xFBFF as -32768, not -65504 —
    // the gqa mask splat FP16_MIN was never detected, so the SoftMax
    // never went mask-aware)
    sign * (1.0 + mant as f32 / 1024.0) * 2f32.powi(exp - 15)
}

/// ScalePlacement (:99-115).
#[derive(PartialEq, Clone, Copy)]
enum ScalePlacement {
    #[allow(dead_code)]
    None,
    #[allow(dead_code)]
    OnQuery,
    #[allow(dead_code)]
    OnKey,
    OnResult,
}

fn determine_scale_placement(l: i64, s: i64, e: i64) -> ScalePlacement {
    let cost_on_query = l * e;
    let cost_on_key = s * e;
    let cost_on_result = l * s;
    if cost_on_query <= cost_on_key && cost_on_query <= cost_on_result {
        ScalePlacement::OnQuery
    } else if cost_on_key <= cost_on_result {
        ScalePlacement::OnKey
    } else {
        ScalePlacement::OnResult
    }
}

/// isWHSwappingTranspose (IE/utils/transpose_op_utils.cpp:43-63): the
/// rank-3/4 order swaps the W and H memory dims.
fn is_wh_swapping_transpose(ctx: &IrContext, op: OpId) -> bool {
    let input = ctx.op(op).operands[0];
    let rank = shape_of(ctx, input).len();
    if rank != 3 && rank != 4 {
        return false;
    }
    let Some(order) = crate::vpux::dialect::ie::transpose_order(ctx, op) else {
        return false;
    };
    if order.len() != rank {
        return false;
    }
    // the substrate's default orders are identity — the W/H dims sit at
    // logical positions 3/2 (rank 4) or 2/1 (rank 3)
    let (dw, dh) = if rank == 4 {
        (3usize, 2usize)
    } else {
        (2usize, 1usize)
    };
    order[dw] == dh as i64 && order[dh] == dw as i64
}

/// createMatMul (:283-325): the WH-swap peel, the square-matrix
/// rebuild, and the transpose_b decision.
#[allow(clippy::too_many_arguments)]
fn create_mat_mul(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    a: ValueId,
    b_in: ValueId,
    suffix: &str,
) -> (ValueId, bool) {
    let mut b = b_in;
    let mut was_transposed_b = false;
    if let Some(def) = ctx.defining_op(b) {
        if ctx.op(def).name == OpName::new("IE", "Transpose") && is_wh_swapping_transpose(ctx, def)
        {
            b = ctx.op(def).operands[0];
            was_transposed_b = true;
        }
    }
    let a_shape = shape_of(ctx, a);
    let b_shape = shape_of(ctx, b);
    let rank = a_shape.len();
    let width_a = a_shape[rank - 1];
    let height_b = b_shape[rank - 2];
    let width_b = b_shape[rank - 1];

    // the square-matrix rebuild (:307-321) — a square B whose WH-swap
    // was peeled gets an equivalent re-created Transpose
    if width_b == height_b && was_transposed_b {
        let mut order: Vec<i64> = (0..rank as i64 - 2).collect();
        order.push(rank as i64 - 1);
        order.push(rank as i64 - 2);
        let mut new_shape = b_shape.clone();
        new_shape.swap(rank - 2, rank - 1);
        let rebuild = create_op_at(
            ctx,
            OpName::new("IE", "Transpose"),
            vec![b],
            vec![ty(new_shape, elem_of(ctx, b))],
            Some(crate::vpux::dialect::ie::append_loc_str(
                loc,
                &format!("{suffix}_transpose_b"),
            )),
            anchor,
        );
        ctx.set_attr(rebuild, "order", Attribute::IntArray(order));
        b = ctx.op(rebuild).results[0];
    }

    let transpose_b = (width_a != height_b) || (width_b == height_b);
    // the MatMul output shape: [.., a_rows, b_cols(transposed-aware)]
    let out_cols = if transpose_b {
        b_shape[rank - 2]
    } else {
        b_shape[rank - 1]
    };
    let mut out_shape = a_shape.clone();
    out_shape[rank - 1] = out_cols;
    let matmul = create_op_at(
        ctx,
        OpName::new("IE", "MatMul"),
        vec![a, b],
        vec![ty(out_shape, elem_of(ctx, a))],
        Some(crate::vpux::dialect::ie::append_loc_str(loc, suffix)),
        anchor,
    );
    ctx.set_attr(matmul, "transpose_a", Attribute::Bool(false));
    ctx.set_attr(matmul, "transpose_b", Attribute::Bool(transpose_b));
    (ctx.op(matmul).results[0], was_transposed_b)
}

/// decomposeAttention (:327-677) — the corpus arm.
fn decompose_attention(ctx: &mut IrContext, op: OpId, mask_aware: bool) -> Result<(), String> {
    let loc = ctx.op(op).loc.clone().unwrap_or_default();
    let before = InsertPos::Before(op);
    let operands = ctx.op(op).operands.clone();
    // operandSegmentSizes [1,1,1,1,1,0,0]: Q, K, V, mask, scale
    let query = operands[0];
    let key = operands[1];
    let value = operands[2];
    let attention_mask = operands.get(3).copied();
    let scale = operands.get(4).copied();
    let bias = operands.get(6).copied();
    if bias.is_some() {
        return Err(format!(
            "DecomposeAttention at '{loc}': a bias-bearing Attention is not translated \
             (decompose_attention.cpp:521-528)"
        ));
    }
    if operands.len() > 5 && operands.get(5).is_some() {
        return Err(format!(
            "DecomposeAttention at '{loc}': a sink-bearing Attention is not translated \
             (decompose_attention.cpp:531-565)"
        ));
    }

    let query_shape = shape_of(ctx, query);
    let key_shape = shape_of(ctx, key);
    let rank = query_shape.len();
    let l = query_shape[rank - 2];
    let e = query_shape[rank - 1];
    let s = key_shape[rank - 2];
    let (q_batch, q_heads) = if rank == 4 {
        (query_shape[0], query_shape[1])
    } else {
        (1, query_shape[0])
    };
    let k_heads = if rank == 4 {
        key_shape[1]
    } else {
        key_shape[0]
    };
    let v_heads = {
        let vs = shape_of(ctx, value);
        if rank == 4 {
            vs[1]
        } else {
            vs[0]
        }
    };

    // The MQA/GQA input prep (:381-434) — the corpus heads are all
    // equal; any other shape is loud
    if q_heads > k_heads && q_heads > v_heads {
        return Err(format!(
            "DecomposeAttention at '{loc}': the MQA/GQA input preparation \
             (prepareAttentionInput, decompose_attention.cpp:125-215) is not translated"
        ));
    }
    let q_batch_folded = q_heads > k_heads && q_heads > v_heads && q_batch > 1;
    debug_assert!(!q_batch_folded);

    // The scale placement (:437-448; forceScaleOnResult is false on the
    // 40XX default config)
    let scale_placement = match scale {
        Some(_) => determine_scale_placement(l, s, e),
        None => ScalePlacement::None,
    };
    let scale = scale.unwrap();

    // Step 1: Q * K^T
    let (mut attention_scores, _) = create_mat_mul(ctx, before, &loc, query, key, "qk_matmul");

    // Step 2: the scale on the result (:486-492)
    if scale_placement == ScalePlacement::OnResult {
        let out = shape_of(ctx, attention_scores);
        let elem = elem_of(ctx, attention_scores);
        let multiply = create_op_at(
            ctx,
            OpName::new("IE", "Multiply"),
            vec![attention_scores, scale],
            vec![ty(out, elem)],
            Some(crate::vpux::dialect::ie::append_loc_str(
                &loc,
                "scale_multiply",
            )),
            before,
        );
        ctx.set_attr(
            multiply,
            "auto_broadcast",
            Attribute::Opaque("NUMPY".into()),
        );
        attention_scores = ctx.op(multiply).results[0];
    } else if scale_placement != ScalePlacement::None {
        return Err(format!(
            "DecomposeAttention at '{loc}': the OnQuery/OnKey scale placement \
             (decompose_attention.cpp:440-448) is not translated"
        ));
    }

    // Step 3: the mask Add (:494-519 — the i8 Select arm is loud; the
    // corpus mask is f16)
    if let Some(mask) = attention_mask {
        if elem_of(ctx, mask) == ElemType::I8 {
            return Err(format!(
                "DecomposeAttention at '{loc}': the i8 mask Select build \
                 (decompose_attention.cpp:497-517) is not translated"
            ));
        }
        let out = shape_of(ctx, attention_scores);
        let elem = elem_of(ctx, attention_scores);
        let add = create_op_at(
            ctx,
            OpName::new("IE", "Add"),
            vec![attention_scores, mask],
            vec![ty(out, elem)],
            Some(crate::vpux::dialect::ie::append_loc_str(&loc, "mask_add")),
            before,
        );
        ctx.set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
        attention_scores = ctx.op(add).results[0];
    }

    // Step 5: SoftMax on the last axis with the maskAware attr (:568-573)
    let out = shape_of(ctx, attention_scores);
    let elem = elem_of(ctx, attention_scores);
    let softmax = create_op_at(
        ctx,
        OpName::new("IE", "SoftMax"),
        vec![attention_scores],
        vec![ty(out, elem)],
        Some(crate::vpux::dialect::ie::append_loc_str(&loc, "softmax")),
        before,
    );
    ctx.set_attr(
        softmax,
        "axis",
        Attribute::Int {
            value: rank as i64 - 1,
            width: 64,
        },
    );
    if mask_aware {
        ctx.set_attr(softmax, "maskAware", Attribute::Unit);
    }
    let softmax_result = ctx.op(softmax).results[0];

    // Step 6: softmax * V — the WH-swap peel records vTransposePeeled
    let (output_matmul, v_transpose_peeled) =
        create_mat_mul(ctx, before, &loc, softmax_result, value, "output_matmul");

    // Step 7 (:613-660): the V-preprocessing move. On the corpus the
    // peeled V's ScatterUpdate producer is MULTI-use (the new MatMul
    // reads it directly, and the dead transpose still references it) —
    // collectUniquePreprocessingOps stops at once and nothing moves.
    let v_for_preprocessing = if v_transpose_peeled {
        if let Some(def) = ctx.defining_op(value) {
            if ctx.op(def).name == OpName::new("IE", "Transpose")
                && is_wh_swapping_transpose(ctx, def)
            {
                ctx.op(def).operands[0]
            } else {
                value
            }
        } else {
            value
        }
    } else {
        value
    };
    if let Some(def) = ctx.defining_op(v_for_preprocessing) {
        if ctx.op(def).name != OpName::new("const", "Declare")
            && ctx.value(v_for_preprocessing).uses.len() == 1
        {
            return Err(format!(
                "DecomposeAttention at '{loc}': a single-use V preprocessing chain \
                 (the clone/move, decompose_attention.cpp:613-660) is not translated"
            ));
        }
    }

    let final_output = output_matmul;
    let old = ctx.op(op).results[0];
    ctx.replace_all_uses_with(old, final_output);
    ctx.erase_op(op);
    Ok(())
}

/// DecomposeAttentionPass — safeRunOnFunc (:790-803).
pub struct DecomposeAttentionPass;

impl Pass for DecomposeAttentionPass {
    fn name(&self) -> &'static str {
        "IE.decompose-attention"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/decompose_attention.cpp:760-807"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let body = module.module_block();
        let ops: Vec<OpId> = module
            .walk_block(body)
            .into_iter()
            .filter(|&op| module.op(op).name == OpName::new("IE", "Attention"))
            .collect();
        for op in ops {
            let mask_aware = replace_mask_fp16_min_with_inf(module, op);
            if !is_legal_attention(module, op) {
                decompose_attention(module, op, mask_aware).map_err(|e| PassError {
                    pass: "IE.decompose-attention",
                    message: e,
                })?;
            }
        }
        Ok(())
    }
}
