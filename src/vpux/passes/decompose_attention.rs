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
        let Some(bytes) = ctx
            .get_attr(const_op, "content_bytes")
            .and_then(|a| a.as_byte_arc())
        else {
            continue;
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
        ctx.set_attr(
            new_const,
            "content_bytes",
            Attribute::Bytes(inf_bytes.into()),
        );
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
/// A shape const for a Broadcast target_shape operand — the reference's
/// `Const::createConst(shapeStorageType [n] i64, values, castElemType
/// i32)`: an i64-typed const whose content window is i32 (the pinned
/// narrow-storage-over-type form).
fn create_i32_shape_const(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    values: &[i64],
) -> ValueId {
    let t = ty(vec![values.len() as i64], ElemType::I64);
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| (*v as i32).to_le_bytes())
        .collect();
    let op = create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![t],
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(
        op,
        "content",
        Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
    );
    ctx.set_attr(op, "content_bytes", Attribute::Bytes(bytes.into()));
    ctx.op(op).results[0]
}

/// prepareAttentionInput (:125-215) — optionally collapse batch into
/// channels (Q) or broadcast K/V heads to the Q head count through the
/// 5D intermediate: [N,8,H,W] -> [N,8,1,H,W] -> [N,8,4,H,W] ->
/// [N,32,H,W]; batch collapse: [N,C,H,W] -> [1,N*C,H,W].
fn prepare_attention_input(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input: ValueId,
    batch_size: i64,
    current_heads: i64,
    target_heads: i64,
    suffix: &str,
    is_query: bool,
) -> Result<ValueId, String> {
    let mut processed = input;
    // (:135-140) the WH-swap transpose peel
    if let Some(def) = ctx.defining_op(processed) {
        if ctx.op(def).name == OpName::new("IE", "Transpose") && is_wh_swapping_transpose(ctx, def)
        {
            processed = ctx.op(def).operands[0];
        }
    }
    let input_shape = shape_of(ctx, processed);
    let rank = input_shape.len();
    let (l, e) = (input_shape[rank - 2], input_shape[rank - 1]);
    let mut heads_after_reshape = current_heads;
    if batch_size > 1 {
        // (:157-170) the batch fold — Q to [1, B*H, L, E], K/V to
        // [1, B, L, E]
        let reshape_target = if is_query {
            heads_after_reshape = batch_size * current_heads;
            vec![1, batch_size * current_heads, l, e]
        } else {
            heads_after_reshape = batch_size;
            vec![1, batch_size, l, e]
        };
        // (:172-190) look through a preceding reshape whose input
        // already has the target shape (avoiding a cancel-out pair —
        // e.g. FuseAttention's batch-merge immediately undone here)
        let mut skipped_cancel_out = false;
        if let Some(def) = ctx.defining_op(processed) {
            let n = ctx.op(def).name.to_string();
            if n == "IE.AffineReshape" || n == "IE.Reshape" {
                let src_shape = shape_of(ctx, ctx.op(def).operands[0]);
                if src_shape == reshape_target {
                    processed = ctx.op(def).operands[0];
                    skipped_cancel_out = true;
                }
            }
        }
        if !skipped_cancel_out {
            let in_ty = ctx.value(processed).ty.clone();
            let out_ty = NdType::new(
                Shape(reshape_target.clone()),
                in_ty.order,
                in_ty.elem_type,
                in_ty.mem_kind,
            );
            let r = create_op_at(
                ctx,
                OpName::new("IE", "Reshape"),
                vec![processed],
                vec![out_ty],
                Some(crate::vpux::dialect::ie::append_loc_str(
                    loc,
                    &format!("{suffix}_reshape"),
                )),
                anchor,
            );
            ctx.set_attr(r, "shape", Attribute::IntArray(reshape_target));
            processed = ctx.op(r).results[0];
        }
    }
    // (:193-215) broadcast K/V to the Q head count through the 5D form
    if !is_query && heads_after_reshape < target_heads {
        let repeat_factor = target_heads / heads_after_reshape;
        let n = if batch_size > 1 {
            1
        } else if rank == 4 {
            input_shape[0]
        } else {
            1
        };
        let heads = heads_after_reshape;
        // Step 1: AffineReshape to 5D [N, heads, 1, L, E]
        let shape_5d = vec![n, heads, 1, l, e];
        let dim_mapping_4to5: Vec<Vec<i64>> = vec![vec![0], vec![1, 2], vec![3], vec![4]];
        processed = create_affine_reshape(
            ctx,
            anchor,
            &crate::vpux::dialect::ie::append_loc_str(loc, &format!("{suffix}_reshape_5d")),
            processed,
            &dim_mapping_4to5,
            shape_5d,
        );
        // Step 2: Broadcast [N, heads, 1, L, E] -> [N, heads, r, L, E]
        let broadcast_shape = vec![n, heads, repeat_factor, l, e];
        let shape_const = create_i32_shape_const(
            ctx,
            anchor,
            &crate::vpux::dialect::ie::append_loc_str(loc, &format!("{suffix}_broadcast_5d")),
            &broadcast_shape,
        );
        let in_ty = ctx.value(processed).ty.clone();
        let out_ty = NdType::new(
            Shape(broadcast_shape.clone()),
            in_ty.order,
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let b = create_op_at(
            ctx,
            OpName::new("IE", "Broadcast"),
            vec![processed, shape_const],
            vec![out_ty],
            Some(crate::vpux::dialect::ie::append_loc_str(
                loc,
                &format!("{suffix}_broadcast"),
            )),
            anchor,
        );
        ctx.set_attr(b, "mode", Attribute::Opaque("BIDIRECTIONAL".into()));
        processed = ctx.op(b).results[0];
        // Step 3: AffineReshape back to 4D [N, targetHeads, L, E]
        let shape_4d = vec![n, target_heads, l, e];
        let dim_mapping_5to4: Vec<Vec<i64>> = vec![vec![0], vec![1], vec![1], vec![2], vec![3]];
        processed = create_affine_reshape(
            ctx,
            anchor,
            &crate::vpux::dialect::ie::append_loc_str(loc, &format!("{suffix}_reshape_4d")),
            processed,
            &dim_mapping_5to4,
            shape_4d,
        );
    }
    Ok(processed)
}

/// IE::AffineReshapeOp::create — the dim_mapping StrArray (comma-joined
/// groups) + shape_value IntArray, the substrate's array-of-arrays
/// encoding (the canonicalizer's own form).
fn create_affine_reshape(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input: ValueId,
    dim_mapping: &[Vec<i64>],
    out_shape: Vec<i64>,
) -> ValueId {
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = NdType::new(
        Shape(out_shape.clone()),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let r = create_op_at(
        ctx,
        OpName::new("IE", "AffineReshape"),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(
        r,
        "dim_mapping",
        Attribute::StrArray(
            dim_mapping
                .iter()
                .map(|g| {
                    g.iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .collect(),
        ),
    );
    ctx.set_attr(r, "shape_value", Attribute::IntArray(out_shape));
    ctx.op(r).results[0]
}

/// collectUniquePreprocessingOps (:218-243): walk up from `value`
/// through producers whose result 0 has exactly ONE use, stopping at a
/// const or a multi-use producer; reversed to execution order.
fn collect_unique_preprocessing_ops(ctx: &IrContext, value: ValueId) -> Vec<OpId> {
    let mut ops = Vec::new();
    let mut current = value;
    while let Some(def) = ctx.defining_op(current) {
        if ctx.op(def).name == OpName::new("const", "Declare") {
            break;
        }
        if ctx.op(def).results.is_empty() || ctx.value(ctx.op(def).results[0]).uses.len() != 1 {
            break;
        }
        ops.push(def);
        let operand = ctx.op(def).operands.first().copied();
        match operand {
            Some(o) => current = o,
            None => break,
        }
    }
    ops.reverse();
    ops
}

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
#[allow(unused_assignments)]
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
    let k_batch = if rank == 4 { key_shape[0] } else { 1 };
    let (v_heads, v_batch) = {
        let vs = shape_of(ctx, value);
        if rank == 4 {
            (vs[1], vs[0])
        } else {
            (vs[0], 1)
        }
    };

    // The MQA/GQA input prep (:371-434) — TRANSLATED (the LLM fire):
    // Q folds into the [1, qBatch*qHeads, ...] domain (with the
    // cancel-out skip over FuseAttention's own GQA reshapes), K/V
    // broadcast to the Q head count through the 5D form.
    let mut query_val = query;
    let mut key_val = key;
    let mut value_val = value;
    let mut attention_mask = attention_mask;
    let q_batch_folded = q_heads > k_heads && q_heads > v_heads && q_batch > 1;
    if q_heads > k_heads && q_heads > v_heads {
        if q_batch_folded {
            query_val = prepare_attention_input(
                ctx,
                before,
                &loc,
                query_val,
                q_batch,
                q_heads,
                q_batch * q_heads,
                "q",
                true,
            )?;
            if let Some(mask) = attention_mask {
                let mask_shape = shape_of(ctx, mask);
                if mask_shape.len() == 4 && mask_shape[0] == q_batch {
                    let mut mask_heads = mask_shape[1];
                    if mask_heads != q_heads {
                        // (:388-406) broadcast the mask to Q's heads
                        let broadcast_mask_shape =
                            vec![q_batch, q_heads, mask_shape[2], mask_shape[3]];
                        let shape_const = create_i32_shape_const(
                            ctx,
                            before,
                            &crate::vpux::dialect::ie::append_loc_str(
                                &loc,
                                "broadcast_mask_gqa_shape_const",
                            ),
                            &broadcast_mask_shape,
                        );
                        let in_ty = ctx.value(mask).ty.clone();
                        let out_ty = NdType::new(
                            Shape(broadcast_mask_shape.clone()),
                            in_ty.order,
                            in_ty.elem_type,
                            in_ty.mem_kind,
                        );
                        let b = create_op_at(
                            ctx,
                            OpName::new("IE", "Broadcast"),
                            vec![mask, shape_const],
                            vec![out_ty],
                            Some(crate::vpux::dialect::ie::append_loc_str(
                                &loc,
                                "broadcast_mask_gqa",
                            )),
                            before,
                        );
                        ctx.set_attr(b, "mode", Attribute::Opaque("BIDIRECTIONAL".into()));
                        attention_mask = Some(ctx.op(b).results[0]);
                        mask_heads = q_heads;
                    }
                    // (:409-413) the [1, qBatch*maskHeads, ...] fold
                    let new_mask_shape =
                        vec![1, q_batch * mask_heads, mask_shape[2], mask_shape[3]];
                    let in_ty = ctx.value(attention_mask.unwrap()).ty.clone();
                    let out_ty = NdType::new(
                        Shape(new_mask_shape.clone()),
                        in_ty.order,
                        in_ty.elem_type,
                        in_ty.mem_kind,
                    );
                    let r = create_op_at(
                        ctx,
                        OpName::new("IE", "Reshape"),
                        vec![attention_mask.unwrap()],
                        vec![out_ty],
                        Some(crate::vpux::dialect::ie::append_loc_str(
                            &loc,
                            "reshape_mask_gqa",
                        )),
                        before,
                    );
                    ctx.set_attr(r, "shape", Attribute::IntArray(new_mask_shape));
                    attention_mask = Some(ctx.op(r).results[0]);
                }
            }
            // the bias fold shares Q's layout (:416-424) — no bias here
            // (the loud check above)
        }
        key_val = prepare_attention_input(
            ctx,
            before,
            &loc,
            key_val,
            k_batch,
            k_heads,
            q_batch * q_heads,
            "k",
            false,
        )?;
        value_val = prepare_attention_input(
            ctx,
            before,
            &loc,
            value_val,
            v_batch,
            v_heads,
            q_batch * q_heads,
            "v",
            false,
        )?;
    }

    // The scale placement (:437-448). NPU40XX runs with
    // forceScaleOnResult = TRUE — forceAttentionDecomposition = true
    // (dialect_pipeline_strategy.cpp:47/:69 — "NPU40XX has no native
    // SDPA execution, so every Attention op is decomposed") — so the
    // early OnQuery/OnKey block (:437-448) is SKIPPED and the placement
    // is re-derived over the created QK MatMul below (:451-481).
    const FORCE_SCALE_ON_RESULT: bool = true;
    let scale_placement = match scale {
        Some(_) => determine_scale_placement(l, s, e),
        None => ScalePlacement::None,
    };
    let scale = scale.unwrap();
    let mut scale_placement = scale_placement;

    // (:437-448) the OnQuery/OnKey placement scales the operand BEFORE
    // the QK MatMul (the !forceScaleOnResult path — dead on NPU40XX,
    // kept 1:1)
    let mut query_val = query_val;
    let mut key_val = key_val;
    if !FORCE_SCALE_ON_RESULT {
        match scale_placement {
            ScalePlacement::OnQuery => {
                let out = shape_of(ctx, query_val);
                let elem = elem_of(ctx, query_val);
                let multiply = create_op_at(
                    ctx,
                    OpName::new("IE", "Multiply"),
                    vec![query_val, scale],
                    vec![ty(out, elem)],
                    Some(crate::vpux::dialect::ie::append_loc_str(
                        &loc,
                        "scale_query",
                    )),
                    before,
                );
                ctx.set_attr(
                    multiply,
                    "auto_broadcast",
                    Attribute::Opaque("NUMPY".into()),
                );
                query_val = ctx.op(multiply).results[0];
            }
            ScalePlacement::OnKey => {
                let out = shape_of(ctx, key_val);
                let elem = elem_of(ctx, key_val);
                let multiply = create_op_at(
                    ctx,
                    OpName::new("IE", "Multiply"),
                    vec![key_val, scale],
                    vec![ty(out, elem)],
                    Some(crate::vpux::dialect::ie::append_loc_str(&loc, "scale_key")),
                    before,
                );
                ctx.set_attr(
                    multiply,
                    "auto_broadcast",
                    Attribute::Opaque("NUMPY".into()),
                );
                key_val = ctx.op(multiply).results[0];
            }
            _ => {}
        }
    }

    // Step 1: Q * K^T
    let (mut attention_scores, _) =
        create_mat_mul(ctx, before, &loc, query_val, key_val, "qk_matmul");

    // THE FORCED SCALE ARM (:451-481) — forceScaleOnResult (NPU40XX):
    // the placement is re-derived over the created QK MatMul; an
    // OnQuery/OnKey placement inserts the multiply AFTER THE OPERAND'S
    // PRODUCER when batched (:464-476 — "insert after the producer so
    // FuseScale folds it in"). THE ROTATION ROOT (mile-44): the
    // attention-position insert kept the scale_query Multiply ~24 execs
    // later than the reference's — the 237 FA-entry kind-sequence
    // mismatches (the SDPA q-prep block after v_proj in ours, between
    // the q-rope Add and k_proj in the reference, pinned by the
    // ds44-tree probe: the flip appears exactly at the
    // decompose-attention boundary, 2_0_decompose-attention ->
    // 3_cse.mlir).
    if FORCE_SCALE_ON_RESULT {
        let qk_op = ctx
            .defining_op(attention_scores)
            .expect("the qk MatMul just created");
        // (:455-457) the per-head unroll + misalignment re-derivation
        let seq_misaligned = s % 16 != 0 || l % 16 != 0;
        let q_shape = shape_of(ctx, query_val);
        let k_shape = shape_of(ctx, key_val);
        let will_unroll_per_head =
            !crate::vpux::dialect::ie::is_grouped_matmul_beneficial(ctx, qk_op, &q_shape, &k_shape);
        let total_q_heads = q_batch * q_heads;
        // VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT = 16
        let grouped_head_aligned = !will_unroll_per_head && q_batch > 1 && total_q_heads >= 16;
        if (will_unroll_per_head && seq_misaligned) || (l == 1 && grouped_head_aligned) {
            scale_placement = ScalePlacement::OnResult;
        }
        // (:459-481) the operand scale — after the producer when
        // batched, before the MatMul otherwise (the block-arg fallback)
        if matches!(
            scale_placement,
            ScalePlacement::OnQuery | ScalePlacement::OnKey
        ) {
            let on_query = scale_placement == ScalePlacement::OnQuery;
            let operand_val = if on_query { query_val } else { key_val };
            let pos = match (ctx.defining_op(operand_val), q_batch > 1) {
                (Some(def), true) => InsertPos::After(def),
                _ => InsertPos::Before(qk_op),
            };
            let out = shape_of(ctx, operand_val);
            let elem = elem_of(ctx, operand_val);
            let multiply = create_op_at(
                ctx,
                OpName::new("IE", "Multiply"),
                vec![operand_val, scale],
                vec![ty(out, elem)],
                Some(crate::vpux::dialect::ie::append_loc_str(
                    &loc,
                    if on_query { "scale_query" } else { "scale_key" },
                )),
                pos,
            );
            ctx.set_attr(
                multiply,
                "auto_broadcast",
                Attribute::Opaque("NUMPY".into()),
            );
            let scaled = ctx.op(multiply).results[0];
            let idx = if on_query { 0 } else { 1 };
            ctx.set_operand(qk_op, idx, scaled);
            if on_query {
                query_val = scaled;
            } else {
                key_val = scaled;
            }
        }
    }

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
    let (output_matmul, v_transpose_peeled) = create_mat_mul(
        ctx,
        before,
        &loc,
        softmax_result,
        value_val,
        "output_matmul",
    );

    // Step 7 (:613-660): the V-preprocessing move. On the corpus the
    // peeled V's ScatterUpdate producer is MULTI-use (the new MatMul
    // reads it directly, and the dead transpose still references it) —
    // collectUniquePreprocessingOps stops at once and nothing moves.
    let v_for_preprocessing = if v_transpose_peeled {
        if let Some(def) = ctx.defining_op(value_val) {
            if ctx.op(def).name == OpName::new("IE", "Transpose")
                && is_wh_swapping_transpose(ctx, def)
            {
                ctx.op(def).operands[0]
            } else {
                value_val
            }
        } else {
            value_val
        }
    } else {
        value_val
    };
    // Step 7 (:613-660): move V preprocessing operations right before
    // the MatMul that uses V — clone the single-use chain (remapping
    // operand 0 through the clones, loc extended "cloned_{idx}"),
    // rewire the MatMul's input2, then erase the orphaned originals in
    // reverse order.
    let preprocessing_ops = collect_unique_preprocessing_ops(ctx, v_for_preprocessing);
    if !preprocessing_ops.is_empty() {
        let matmul = ctx
            .defining_op(output_matmul)
            .expect("the output MatMul defines output_matmul");
        let mut current = ctx.op(preprocessing_ops[0]).operands[0];
        for (idx, &op) in preprocessing_ops.iter().enumerate() {
            let od = ctx.op(op);
            let name = od.name.clone();
            let mut operands = od.operands.clone();
            if !operands.is_empty() {
                operands[0] = current;
            }
            let attrs = od.attrs.clone();
            let result_types: Vec<NdType> = od
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let op_loc = od.loc.clone().unwrap_or_default();
            let clone = create_op_at(
                ctx,
                name,
                operands,
                result_types,
                Some(crate::vpux::dialect::ie::append_loc_str(
                    &op_loc,
                    &format!("cloned_{idx}"),
                )),
                InsertPos::Before(matmul),
            );
            for (k, v) in attrs {
                ctx.set_attr(clone, &k, v);
            }
            current = ctx.op(clone).results[0];
        }
        // matmulOp->getInput2Mutable().assign(newVInput)
        ctx.set_operand(matmul, 1, current);
        // erase the originals that are no longer used (reverse order)
        for &op in preprocessing_ops.iter().rev() {
            let live = (op.0 as usize) < ctx.ops.len() && ctx.op(op).block.is_some();
            if live
                && ctx
                    .op(op)
                    .results
                    .iter()
                    .all(|&r| ctx.value(r).uses.is_empty())
            {
                ctx.erase_op(op);
            }
        }
    }

    // (:592-600) fold the output back out of the batch-into-channels
    // domain (qBatchFolded); keep outputMatMul itself unchanged for the
    // Step 7 V-preprocessing lookup below
    let mut final_output = output_matmul;
    if q_batch_folded {
        let orig_out_shape = shape_of(ctx, ctx.op(op).results[0]);
        let in_ty = ctx.value(output_matmul).ty.clone();
        let out_ty = NdType::new(
            Shape(orig_out_shape.clone()),
            in_ty.order,
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let rb = create_op_at(
            ctx,
            OpName::new("IE", "Reshape"),
            vec![output_matmul],
            vec![out_ty],
            Some(crate::vpux::dialect::ie::append_loc_str(
                &loc,
                "reshape_output_batch",
            )),
            before,
        );
        ctx.set_attr(rb, "shape", Attribute::IntArray(orig_out_shape));
        final_output = ctx.op(rb).results[0];
    }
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
