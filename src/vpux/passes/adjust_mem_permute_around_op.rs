//! IE.adjust-mem-permute-around-op (member 240, MemPermutePositioning:16)
//! — `dialect/IE/transforms/passes/adjust_mem_permute_around_op.cpp`.
//!
//! THE SDPA MARSHALLING OWNER (the LFM prefill r17 bisect, zeolite #1):
//! the reference runs this pass at member 240 to convert the
//! move-permute-post-eltwise ShapeCast sandwich around the SDPA
//! mask_add into the keys-as-C eltwise+softmax form the DHW tiling
//! pins (lfm_pf_sdpa_eltwise/softmax [1,1152,32,16]). Probe-verified
//! on the reference compiler (r17-pf-240-adjmp.ir): the pass's AFTER
//! state presents `ShapeCast ×2 → IE.Add [1,1152,32,16] →
//! IE.SoftMax{axisInd=1}` where member 237's AFTER (and our walk's
//! frozen state) carry `IE.Add [1,32,16,1152] → ShapeCast →
//! PermuteCast → IE.SoftMax{axisInd=3}` — AdjustForSoftmax's rewrite
//! diagram verbatim.
//!
//! THE SCOPED GAPS — the reference's safeRunOnFunc (:1649-1677) also
//! registers AdjustForTile (:513-571), AdjustForConvert (:573-633),
//! AdjustForConcat (:757-967), AdjustConcatLayoutForMultiUser
//! (:969-1194, arch/cluster-gated), FusePermuteCastAroundEltwise
//! (:1349-1387, Add + NPU50XX Multiply), AdjustForDynamicDequantize
//! (:1504+), AdjustForNCEEltwise (:1196+), AdjustForNCEIdentityPool
//! (:408+, AvgPool) and the MemPermute canonicalization patterns.
//! AdjustForEltwise (:281-403, the least-nontrivial-permute search)
//! TRANSLATED in the r18 round — the lm_head band owner (the
//! multiply_scales output reorder, the DHW-38 walk stop; the
//! reference's own IE-exit band is its product). NOT translated: the
//! rest stay loud — any band they own surfaces as a walk census delta
//! or a downstream stop, the same fail-closed discipline the other
//! scoped gaps carry.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::DimsOrder;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::propagate_mem_permute_through_softmax::{
    mem_permute_dst_order, mem_permute_mem_perm,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The mem_perm attr's print form ("[d0, d1, …]" over the permutation)
/// — the same string the sibling marshalling passes carry.
fn perm_attr_string(order: &DimsOrder) -> String {
    format!(
        "[{}]",
        order
            .to_permutation()
            .iter()
            .map(|d| d.0.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// The ops carrying the IE_EltwiseOp trait (ops_interfaces.td:347 —
/// "single output element depends only on single input element"), the
/// td-swept table over IE/ops/*.td.
const ELTWISE_OP_TRAIT_CARRIERS: &[&str] = &[
    "Abs",
    "Acosh",
    "Acos",
    "Add",
    "And",
    "Asinh",
    "Asin",
    "Atanh",
    "Atan",
    "BitwiseAnd",
    "BitwiseLeftShift",
    "BitwiseNot",
    "BitwiseOr",
    "BitwiseRightShift",
    "BitwiseXor",
    "Ceiling",
    "Clamp",
    "Convert",
    "Cosh",
    "Cos",
    "Dequantize",
    "Divide",
    "DynamicDequantize",
    "DynamicFakeQuantize",
    "Elu",
    "Equal",
    "ErfInv",
    "Erf",
    "Exp",
    "FakeConvert",
    "FakeQuantize",
    "FloorMod",
    "Floor",
    "Gelu",
    "GreaterEqual",
    "Greater",
    "HSigmoid",
    "HSwish",
    "IsFinite",
    "IsInf",
    "LeakyRelu",
    "LessEqual",
    "Less",
    "Log",
    "LogicalNot",
    "LogicalOr",
    "LogicalXor",
    "Maximum",
    "Minimum",
    "Mish",
    "Mod",
    "Multiply",
    "Negative",
    "NotEqual",
    "Power",
    "PRelu",
    "Quantize",
    "ReLU",
    "Round",
    "ScaleShift",
    "Select",
    "Selu",
    "Sigmoid",
    "Sign",
    "Sinh",
    "Sin",
    "SoftPlus",
    "SoftSign",
    "Sqrt",
    "SquaredDifference",
    "Subtract",
    "Swish",
    "Tanh",
    "Tan",
];

/// `eltwiseOp->hasTrait<IE::EltwiseOp>()` (:674).
fn has_eltwise_op_trait(name: &OpName) -> bool {
    name.dialect == "IE" && ELTWISE_OP_TRAIT_CARRIERS.contains(&name.op.as_str())
}

/// IE::broadcastEltwiseShape (the NUMPY elementwise broadcast the
/// eltwise return-type inference carries; identical shapes are the
/// dump-proven band form, the 1-or-equal dims the general NUMPY arm).
fn broadcast_eltwise_shape(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    if a.len() != b.len() {
        return None;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            if x == y {
                Some(x)
            } else if x == 1 {
                Some(y)
            } else if y == 1 {
                Some(x)
            } else {
                None
            }
        })
        .collect()
}

/// The value's single user, or None — mlir's `hasOneUse` on the
/// defining op's result.
fn single_user(ctx: &IrContext, value: ValueId) -> Option<OpId> {
    let users = ctx.users(value);
    if users.len() != 1 {
        return None;
    }
    Some(users[0])
}

// ---------------------------------------------------------------------------
// AdjustForEltwise (:281-403) — the interface-rooted least-nontrivial-
// permute search (the r18 lm_head band owner)
// ---------------------------------------------------------------------------

/// The MemPermute/PermuteQuantize op names — `getSupportedInputPermuteLikeOp`
/// (:63-68) / the output twin (:119-129).
fn mem_permute_name() -> OpName {
    OpName::new("IE", "MemPermute")
}
fn permute_quantize_name() -> OpName {
    OpName::new("IE", "PermuteQuantize")
}
fn dynamic_dequantize_name() -> OpName {
    OpName::new("IE", "DynamicDequantize")
}

/// :63-68 — the input's producer, when it is a MemPermute or a
/// PermuteQuantize.
fn supported_input_permute_like_op(ctx: &IrContext, input: ValueId) -> Option<OpId> {
    let op = ctx.defining_op(input)?;
    let name = &ctx.op(op).name;
    if *name == mem_permute_name() || *name == permute_quantize_name() {
        Some(op)
    } else {
        None
    }
}

/// :107-117 `getMemPermFromPermuteLikeOp` — the permute-like op's
/// mem_perm order (the "mem_perm" attr both dialect forms carry).
fn mem_perm_from_permute_like_op(ctx: &IrContext, op: OpId) -> Option<DimsOrder> {
    mem_permute_mem_perm(ctx, op)
}

/// A permutation's array form — `to_permutation()`: the dim index the
/// position i reads (`dst_mem[i] = src_mem[p[i]]`, the applyPerm
/// convention the mem-shape helpers share).
fn perm_array(order: &DimsOrder) -> Vec<i64> {
    order.to_permutation().iter().map(|d| d.0).collect()
}

/// The identity permutation at `rank`.
fn identity_perm(rank: usize) -> Vec<i64> {
    (0..rank as i64).collect()
}

/// `A.compose(B)` — A applied after B: `(A∘B)[i] = B[A[i]]` (both in
/// the applyPerm array form).
fn compose(after: &[i64], first: &[i64]) -> Vec<i64> {
    after.iter().map(|&a| first[a as usize]).collect()
}

/// `mlir::inversePermutation` — `inv[p[i]] = i`.
fn inverse_perm(p: &[i64]) -> Vec<i64> {
    let mut inv = vec![0i64; p.len()];
    for (i, &v) in p.iter().enumerate() {
        inv[v as usize] = i as i64;
    }
    inv
}

/// `applyPerm` — the mem shape under a permutation:
/// `out[i] = mem[p[i]]`.
fn apply_perm_shape(mem_shape: &[i64], p: &[i64]) -> Vec<i64> {
    p.iter().map(|&i| mem_shape[i as usize]).collect()
}

/// :75-95 `getReusableSiblingPermuteOp` — another user of the same
/// input that is a MemPermute with the expected mem_perm, in the same
/// block. The later-sibling repositioning (`:112-126` — moveBefore the
/// consumer) is a recorded gap: this corpus has no sibling fires, so a
/// sibling sitting after the consumer declines instead of moving.
fn reusable_sibling_permute_value(
    ctx: &IrContext,
    input: ValueId,
    consumer: OpId,
    expected: &DimsOrder,
) -> Option<ValueId> {
    for user in ctx.users(input) {
        if user == consumer {
            continue;
        }
        if ctx.op(user).name != mem_permute_name() {
            continue;
        }
        let (ub, cb) = (ctx.op(user).block, ctx.op(consumer).block);
        if ub.is_none() || ub != cb {
            continue;
        }
        let Some(mp) = mem_permute_mem_perm(ctx, user) else {
            continue;
        };
        if &mp != expected {
            continue;
        }
        // the same-block ordering: the block's op list, index compare
        let ops = &ctx.block(ub.unwrap()).ops;
        let pos = |o: OpId| ops.iter().position(|&x| x == o);
        let (Some(up), Some(cp)) = (pos(user), pos(consumer)) else {
            continue;
        };
        if up > cp {
            return None; // the move-before arm — the recorded gap
        }
        return Some(ctx.op(user).results[0]);
    }
    None
}

/// :138-157 `canAbsorbPermuteInUpstreamChain` — a single-use
/// PermuteCast chain rooted at a single-use eltwise whose every input
/// is effectively 1D (at most one non-unit mem dim).
fn can_absorb_permute_in_upstream_chain(ctx: &IrContext, input: ValueId) -> bool {
    let mut current = ctx.defining_op(input);
    while let Some(op) = current {
        if ctx.op(op).name != ie::PERMUTE_CAST() {
            break;
        }
        let out = ctx.op(op).results[0];
        if ctx.users(out).len() != 1 {
            return false;
        }
        current = ctx.defining_op(ctx.op(op).operands[0]);
    }
    let Some(root) = current else {
        return false;
    };
    let out = ctx.op(root).results[0];
    if ctx.users(out).len() != 1 {
        return false;
    }
    if !has_eltwise_op_trait(&ctx.op(root).name) || ctx.op(root).name == dynamic_dequantize_name() {
        return false;
    }
    ctx.op(root).operands.iter().all(|&v| {
        ctx.value(v)
            .ty
            .mem_shape()
            .iter()
            .filter(|&&d| d != 1)
            .count()
            <= 1
    })
}

/// :161-212 `calcNumNonTrivialPermutesAroundEltwiseWithMemPerm` — the
/// cost model: the nontrivial permutes the eltwise's surroundings carry
/// if the eltwise were retyped by `new_mem_perm`.
fn calc_num_nontrivial_permutes(ctx: &IrContext, op: OpId, new_mem_perm: &[i64]) -> usize {
    let result = ctx.op(op).results[0];
    let rank = ctx.value(result).ty.shape.raw().len();
    let id = identity_perm(rank);
    let mut total = 0usize;
    // :172-176 the same-input dedup (a Value can feed several operands)
    let mut counted: Vec<ValueId> = Vec::new();
    for &input in &ctx.op(op).operands {
        if counted.contains(&input) {
            continue;
        }
        counted.push(input);
        // :179-186 the existing input permute, when present
        let mut in_mem_perm = id.clone();
        let mut permute_input = input;
        if let Some(producer) = supported_input_permute_like_op(ctx, input) {
            if let Some(mp) = mem_perm_from_permute_like_op(ctx, producer) {
                in_mem_perm = perm_array(&mp);
            }
            permute_input = ctx.op(producer).operands[0];
        } else {
            // :188-190 the reusable sibling contributes no new permute
            let expected = DimsOrder::from_permutation(
                &new_mem_perm
                    .iter()
                    .map(|&i| crate::vpux::ir::types::Dim(i))
                    .collect::<Vec<_>>(),
            );
            if expected
                .ok()
                .and_then(|e| reusable_sibling_permute_value(ctx, input, op, &e))
                .is_some()
            {
                continue;
            }
            // :192-194 the upstream-absorbable chain contributes none
            if can_absorb_permute_in_upstream_chain(ctx, input) {
                continue;
            }
        }
        // :192-194 the composed input permute over the ORIGINAL value
        let in_mem_shape = ctx.value(permute_input).ty.mem_shape();
        let new_in = compose(new_mem_perm, &in_mem_perm);
        if !crate::vpux::passes::canonicalizer::is_trivial_permute(&in_mem_shape, &new_in) {
            total += 1;
        }
    }
    // :196-206 the output side — the single user's mem_perm composed
    let mut out_mem_perm = id;
    if let Some(user) = single_user(ctx, result) {
        if ctx.op(user).name == mem_permute_name() {
            if let Some(mp) = mem_permute_mem_perm(ctx, user) {
                out_mem_perm = perm_array(&mp);
            }
        }
    }
    let out_mem_shape = ctx.value(result).ty.mem_shape();
    let new_mem_shape = apply_perm_shape(&out_mem_shape, new_mem_perm);
    let new_out = compose(&out_mem_perm, &inverse_perm(new_mem_perm));
    if !crate::vpux::passes::canonicalizer::is_trivial_permute(&new_mem_shape, &new_out) {
        total += 1;
    }
    total
}

/// :214-269 `getBestMemPerm` — the candidate search. `None` marks the
/// early aborts (an input order mismatch, an unfused permute pair) that
/// return the identity map without trying the remaining candidates.
fn get_best_mem_perm(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    let result = ctx.op(op).results[0];
    let rank = ctx.value(result).ty.shape.raw().len();
    let id = identity_perm(rank);
    let out_order = ctx.value(result).ty.order;
    let mut best = id.clone();
    let mut best_count = calc_num_nontrivial_permutes(ctx, op, &best);

    // :221-252 the input candidates
    for &input in &ctx.op(op).operands {
        // :223-226 every input must share the output's order
        if ctx.value(input).ty.order != out_order {
            return None;
        }
        let Some(producer) = supported_input_permute_like_op(ctx, input) else {
            continue;
        };
        // :233-240 an unfused pair on the input chain defers to the
        // MemPermute canonicalization
        if let Some(grand) = ctx.defining_op(ctx.op(producer).operands[0]) {
            if ctx.op(grand).name == mem_permute_name() {
                return None;
            }
        }
        // :243-251 the candidate: permute back to the producer's input
        let Some(mp) = mem_perm_from_permute_like_op(ctx, producer) else {
            continue;
        };
        let candidate = inverse_perm(&perm_array(&mp));
        let count = calc_num_nontrivial_permutes(ctx, op, &candidate);
        if count < best_count {
            best = candidate;
            best_count = count;
        }
    }

    // :254-268 the output candidate
    if let Some(user) = single_user(ctx, result) {
        if ctx.op(user).name == mem_permute_name() {
            // :258-263 an unfused pair on the output chain defers too
            if let Some(child) = single_user(ctx, ctx.op(user).results[0]) {
                if ctx.op(child).name == mem_permute_name() {
                    return None;
                }
            }
            if let Some(mp) = mem_permute_mem_perm(ctx, user) {
                let candidate = perm_array(&mp);
                let count = calc_num_nontrivial_permutes(ctx, op, &candidate);
                if count < best_count {
                    best = candidate;
                }
            }
        }
    }
    Some(best)
}

/// :286-296 `inferNewTypeWithMemPerm` (the non-quantized path — the
/// per-axis-quant axis remap at :296-304 is a loud decline in the
/// pattern gate, this corpus's eltwise outputs are plain f16/f32).
fn infer_new_type_with_mem_perm(
    in_ty: &crate::vpux::ir::types::NdType,
    mem_perm: &[i64],
    dst_order: &DimsOrder,
) -> crate::vpux::ir::types::NdType {
    let old_mem = in_ty.mem_shape();
    let new_mem = apply_perm_shape(&old_mem, mem_perm);
    let new_shape = dst_order.to_logical_order(&new_mem);
    let mut out_ty = in_ty.clone();
    out_ty.shape = new_shape;
    out_ty.order = *dst_order;
    out_ty
}

/// `applyPermutation` (utils/permute_utils.cpp:226-236) —
/// `result[i] = srcOrder.dimAt(dstOrder.permutation[i])`, both in the
/// array form: `new[i] = src[p[i]]`.
fn apply_permutation_order(src_order: &DimsOrder, perm: &[i64]) -> Result<DimsOrder, String> {
    let src = perm_array(src_order);
    let result: Vec<crate::vpux::ir::types::Dim> = perm
        .iter()
        .map(|&i| crate::vpux::ir::types::Dim(src[i as usize]))
        .collect();
    DimsOrder::from_permutation(&result)
}

/// AdjustForEltwise (:281-403) — searches every eltwise's surroundings
/// for the mem_perm with the least nontrivial permutes and retypes the
/// eltwise into it (the input permutes inserted on top of the existing
/// ones, the output permute restoring the old order — the fold-
/// interleaved driver's canonicalization then fuses the trivial pairs
/// away). THE R18 lm_head BAND OWNER: the multiply_scales Multiply's
/// [1,65536,4,4] NCHW→NHWC output reorder (the DHW-38 walk stop) dies
/// here — the candidate costs 0 against the current 1 (the reduce's
/// [1,1,4,4] and the const's [1,65536,1,1] single-non-unit-dim inputs
/// are trivial under any perm), giving the reference's own IE-exit band
/// (Multiply NHWC feeding the Add directly, the const NHWC'd).
struct AdjustForEltwise;

impl RewritePattern for AdjustForEltwise {
    fn name(&self) -> &'static str {
        "AdjustForEltwise"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_mem_permute_around_op.cpp:281-403"
    }
    // OpInterfaceRewritePattern<IE::LayerOpInterface> — the interface
    // root is every op; the EltwiseOp-trait check is the match gate
    fn root_op(&self) -> Option<OpName> {
        None
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // :290-295 the trait + DynamicDequantize gates
        if !has_eltwise_op_trait(&rw.ctx.op(op).name)
            || rw.ctx.op(op).name == dynamic_dequantize_name()
        {
            return Ok(false);
        }
        if rw.ctx.op(op).results.len() != 1 || rw.ctx.op(op).operands.is_empty() {
            return Ok(false);
        }
        let result = rw.ctx.op(op).results[0];
        let orig_ty = rw.ctx.value(result).ty.clone();
        // the per-axis-quant output arm (:296-304 — changeAxis) stays a
        // loud decline: no corpus eltwise output carries it
        if orig_ty.quant.is_some() {
            return Ok(false);
        }
        let rank = orig_ty.shape.raw().len();
        let id = identity_perm(rank);
        // :316-318 the search
        let Some(best) = get_best_mem_perm(rw.ctx, op) else {
            return Ok(false);
        };
        if best == id {
            return Ok(false); // "Already the best solution"
        }
        let best_order = DimsOrder::from_permutation(
            &best
                .iter()
                .map(|&i| crate::vpux::ir::types::Dim(i))
                .collect::<Vec<_>>(),
        )
        .map_err(|e| format!("AdjustForEltwise: the best perm is not an order: {e}"))?;
        let orig_order = orig_ty.order;
        let new_order = apply_permutation_order(&orig_order, &best)
            .map_err(|e| format!("AdjustForEltwise: the new order is not an order: {e}"))?;

        // :326-332 the layout gate — the op must support the new order
        // on its first input and its output
        if let Some(model) =
            crate::vpux::dialect::layout_info::ie_op_layout_model(&rw.ctx.op(op).name)
        {
            let mut info = crate::vpux::dialect::layout_info::LayerLayoutInfo::of(rw.ctx, op);
            info.set_input(0, new_order)?;
            crate::vpux::dialect::layout_info::infer_layout_info(rw.ctx, op, &model, &mut info)
                .map_err(|e| {
                    format!(
                        "AdjustForEltwise: the layout inference failed at {:?}: {e}",
                        rw.ctx.op(op).loc
                    )
                })?;
            if info.get_input(0) != new_order || info.get_output(0) != new_order {
                return Ok(false); // "New order could not be supported"
            }
        }

        // :334-371 the input permutes (the dedup map, the sibling
        // reuse, the on-top creation — the folds clean the pairs)
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let mut inserted: std::collections::HashMap<ValueId, ValueId> =
            std::collections::HashMap::new();
        let operands: Vec<ValueId> = rw.ctx.op(op).operands.clone();
        for (i, input) in operands.iter().enumerate() {
            if let Some(&cached) = inserted.get(input) {
                ie::set_operand(rw.ctx, op, i, cached);
                continue;
            }
            let in_ty = rw.ctx.value(*input).ty.clone();
            if supported_input_permute_like_op(rw.ctx, *input).is_none() {
                let expected = DimsOrder::from_permutation(
                    &best
                        .iter()
                        .map(|&x| crate::vpux::ir::types::Dim(x))
                        .collect::<Vec<_>>(),
                );
                if let Some(reused) = expected
                    .ok()
                    .and_then(|e| reusable_sibling_permute_value(rw.ctx, *input, op, &e))
                {
                    // :352-369 the sibling's order may need a
                    // PermuteCast to the new order
                    let reused_ty = rw.ctx.value(reused).ty.clone();
                    let new_val = if reused_ty.order != new_order {
                        let cast_ty = infer_new_type_with_mem_perm(
                            &reused_ty,
                            &identity_perm(rank),
                            &new_order,
                        );
                        let cast_loc = format!("{loc}.reused_sibling_perm_cast_{i}");
                        let cast = crate::vpux::ir::create_op_at(
                            rw.ctx,
                            ie::PERMUTE_CAST(),
                            vec![reused],
                            vec![cast_ty],
                            Some(cast_loc),
                            crate::vpux::ir::InsertPos::Before(op),
                        );
                        rw.ctx.set_attr(
                            cast,
                            "dst_order",
                            Attribute::Opaque(ie::order_attr_str(&new_order)),
                        );
                        rw.ctx.set_attr(
                            cast,
                            "mem_perm",
                            Attribute::Opaque(perm_attr_string(
                                &DimsOrder::from_permutation(
                                    &identity_perm(rank)
                                        .iter()
                                        .map(|&x| crate::vpux::ir::types::Dim(x))
                                        .collect::<Vec<_>>(),
                                )
                                .unwrap_or(new_order),
                            )),
                        );
                        rw.ctx.op(cast).results[0]
                    } else {
                        reused
                    };
                    ie::set_operand(rw.ctx, op, i, new_val);
                    inserted.insert(*input, new_val);
                    continue;
                }
            }
            let out_ty = infer_new_type_with_mem_perm(&in_ty, &best, &new_order);
            let mp_loc = format!("{loc}.input_{i}");
            let mp = crate::vpux::ir::create_op_at(
                rw.ctx,
                mem_permute_name(),
                vec![*input],
                vec![out_ty],
                Some(mp_loc),
                crate::vpux::ir::InsertPos::Before(op),
            );
            rw.ctx.set_attr(
                mp,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&new_order)),
            );
            rw.ctx.set_attr(
                mp,
                "mem_perm",
                Attribute::Opaque(perm_attr_string(&best_order)),
            );
            let mp_val = rw.ctx.op(mp).results[0];
            ie::set_operand(rw.ctx, op, i, mp_val);
            inserted.insert(*input, mp_val);
        }

        // :373-389 the output retype + the restoring permute
        let new_ty = infer_new_type_with_mem_perm(&orig_ty, &best, &new_order);
        rw.ctx.values[result.0 as usize].ty = new_ty.clone();
        let inv_order = DimsOrder::from_permutation(
            &inverse_perm(&best)
                .iter()
                .map(|&x| crate::vpux::ir::types::Dim(x))
                .collect::<Vec<_>>(),
        )
        .map_err(|e| format!("AdjustForEltwise: the inverse perm is not an order: {e}"))?;
        let out_ty = infer_new_type_with_mem_perm(&new_ty, &inverse_perm(&best), &orig_order);
        let out_loc = format!("{loc}.output");
        let out_mp = crate::vpux::ir::create_op_at(
            rw.ctx,
            mem_permute_name(),
            vec![result],
            vec![out_ty],
            Some(out_loc),
            crate::vpux::ir::InsertPos::After(op),
        );
        rw.ctx.set_attr(
            out_mp,
            "dst_order",
            Attribute::Opaque(ie::order_attr_str(&orig_order)),
        );
        rw.ctx.set_attr(
            out_mp,
            "mem_perm",
            Attribute::Opaque(perm_attr_string(&inv_order)),
        );
        let out_val = rw.ctx.op(out_mp).results[0];
        ie::replace_all_uses_except(rw.ctx, result, out_val, out_mp);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustForSoftmax (:639-735)
// ---------------------------------------------------------------------------

/// AdjustForSoftmax (:639-735): moves the PermuteCast after the
/// SoftMax when the softmax's producer chain is an eltwise (through an
/// optional single-use ShapeCast), giving the eltwise+softmax vertical
/// fusion form:
///
/// ```text
///    src1   src2              src1           src2
///      \    /                   \             /
///     Eltwise                 (ShapeCast) (ShapeCast)
///        |                        \       /
///    (ShapeCast)                   Eltwise
///        |                            |
///    PermuteCast        =>        SoftmaxOp
///        |                            |
///     SoftmaxOp                   PermuteCast
///        |                            |
///    AffineReshape               AffineReshape
/// ```
struct AdjustForSoftmax;

impl RewritePattern for AdjustForSoftmax {
    fn name(&self) -> &'static str {
        "AdjustForSoftmax"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_mem_permute_around_op.cpp:639-735"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::SOFTMAX())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::SOFTMAX() {
            return Ok(false);
        }
        // :653-656 — the operand's producer: a single-use PermuteCast
        let sm_input = rw.ctx.op(op).operands[0];
        let Some(pc) = rw.ctx.defining_op(sm_input) else {
            return Ok(false);
        };
        if rw.ctx.op(pc).name != ie::PERMUTE_CAST() {
            return Ok(false);
        }
        if single_user(rw.ctx, sm_input).is_none() {
            return Ok(false);
        }
        // :658-663 — the memshape must be consistent through the
        // permute (the pure view class)
        let pc_in = rw.ctx.op(pc).operands[0];
        if rw.ctx.value(pc_in).ty.mem_shape() != rw.ctx.value(sm_input).ty.mem_shape() {
            return Ok(false);
        }
        // :665-673 — the eltwise (through an optional single-use
        // ShapeCast)
        let Some(mut eltwise) = rw.ctx.defining_op(pc_in) else {
            return Ok(false);
        };
        let mut has_shape_cast_between = false;
        if rw.ctx.op(eltwise).name == OpName::new("IE", "ShapeCast")
            && single_user(rw.ctx, pc_in).is_some()
        {
            let sc_in = rw.ctx.op(eltwise).operands[0];
            eltwise = rw
                .ctx
                .defining_op(sc_in)
                .ok_or("ShapeCast without producer")?;
            has_shape_cast_between = true;
        }
        // :674-677 — the EltwiseOp trait + single use
        if !has_eltwise_op_trait(&rw.ctx.op(eltwise).name) {
            return Ok(false);
        }
        let eltwise_out = rw.ctx.op(eltwise).results[0];
        if single_user(rw.ctx, eltwise_out).is_none() {
            return Ok(false);
        }
        // :685-694 — the axis must be optimal in the softmax's own
        // order (the innermost memory dim) so the move keeps it
        // innermost after the swap
        let axis = ie::softmax_axis(rw.ctx, op);
        let sm_out = rw.ctx.op(op).results[0];
        let orig_perm = rw.ctx.value(sm_out).ty.order.to_permutation();
        let Some(orig_last) = orig_perm.last() else {
            return Ok(false);
        };
        if axis != orig_last.0 {
            return Ok(false);
        }
        // :697-703 — the new softmax axis: the eltwise's order,
        // innermost memory dim
        let eltwise_perm = rw.ctx.value(eltwise_out).ty.order.to_permutation();
        let Some(optimal_last) = eltwise_perm.last() else {
            return Ok(false);
        };
        let optimal_axis = optimal_last.0;

        // :705-715 — relocate the between ShapeCast to the eltwise's
        // inputs (one ShapeCast per operand, the eltwise re-typed)
        if has_shape_cast_between {
            let sc_op = single_user(rw.ctx, eltwise_out)
                .ok_or("AdjustForSoftmax: the eltwise user is not the ShapeCast")?;
            if rw.ctx.op(sc_op).name != OpName::new("IE", "ShapeCast") {
                return Err(format!(
                    "AdjustForSoftmax: unexpected op between eltwise and softmax at {:?}",
                    rw.ctx.op(op).loc
                ));
            }
            let sc_shape = rw
                .ctx
                .get_attr(sc_op, "shape")
                .and_then(|a| a.as_int_array())
                .map(|v| v.to_vec())
                .ok_or("AdjustForSoftmax: the ShapeCast carries no shape attr")?;
            let sc_loc = rw.ctx.op(sc_op).loc.clone().unwrap_or_default();
            let operands = rw.ctx.op(eltwise).operands.clone();
            for (i, input) in operands.iter().enumerate() {
                // ShapeCastOp::create — the output keeps the INPUT's
                // order (shape_cast.cpp:36-42)
                let in_ty = rw.ctx.value(*input).ty.clone();
                let mut out_ty = in_ty.clone();
                out_ty.shape = crate::vpux::ir::types::Shape(sc_shape.clone());
                let sc = rw.create_before(
                    eltwise,
                    OpName::new("IE", "ShapeCast"),
                    vec![*input],
                    vec![out_ty],
                );
                rw.ctx.op_mut(sc).loc = Some(sc_loc.clone());
                rw.ctx
                    .set_attr(sc, "shape", Attribute::IntArray(sc_shape.clone()));
                let sc_val = rw.ctx.op(sc).results[0];
                ie::set_operand(rw.ctx, eltwise, i, sc_val);
            }
            // vpux::inferReturnTypes — the NUMPY broadcast of the new
            // operand shapes in their (common) order
            let first_ty = rw.ctx.value(rw.ctx.op(eltwise).operands[0]).ty.clone();
            let second_ty = rw.ctx.value(rw.ctx.op(eltwise).operands[1]).ty.clone();
            let bc = broadcast_eltwise_shape(first_ty.shape.raw(), second_ty.shape.raw())
                .ok_or_else(|| {
                    format!(
                        "AdjustForSoftmax: incompatible eltwise shapes {:?} vs {:?} at {:?}",
                        first_ty.shape.raw(),
                        second_ty.shape.raw(),
                        rw.ctx.op(op).loc
                    )
                })?;
            let mut out_ty = first_ty;
            out_ty.shape = crate::vpux::ir::types::Shape(bc);
            rw.ctx.values[eltwise_out.0 as usize].ty = out_ty;
        }

        // :717-720 — the new SoftMax on the eltwise's output (the old
        // softmax's attrs ride: dst_elem_type + mask awareness; the
        // pad_size stays null as the reference's create leaves it)
        let new_sm_ty = rw.ctx.value(eltwise_out).ty.clone();
        let sm_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let new_sm = crate::vpux::ir::create_op_at(
            rw.ctx,
            ie::SOFTMAX(),
            vec![eltwise_out],
            vec![new_sm_ty],
            Some(sm_loc),
            crate::vpux::ir::InsertPos::After(eltwise),
        );
        rw.ctx.set_attr(
            new_sm,
            "axis",
            Attribute::Int {
                value: optimal_axis,
                width: 64,
            },
        );
        for attr in ["dst_elem_type", "mask_aware", "maskAware"] {
            if let Some(a) = rw.ctx.get_attr(op, attr).cloned() {
                rw.ctx.set_attr(new_sm, attr, a);
            }
        }
        let new_sm_val = rw.ctx.op(new_sm).results[0];

        // :721-722 — the new PermuteCast after the softmax, carrying
        // the old PermuteCast's dst_order + mem_perm
        let dst_order = mem_permute_dst_order(rw.ctx, pc).ok_or("PermuteCast without dst_order")?;
        let mem_perm = mem_permute_mem_perm(rw.ctx, pc).ok_or("PermuteCast without mem_perm")?;
        let pc_loc = rw.ctx.op(pc).loc.clone().unwrap_or_default();
        let new_pc = {
            let in_ty = rw.ctx.value(new_sm_val).ty.clone();
            let out_mem: Vec<i64> = (0..in_ty.mem_shape().len())
                .map(|i| in_ty.mem_shape()[mem_perm.dim_at(i).map(|d| d.0 as usize).unwrap_or(i)])
                .collect();
            let out_shape = dst_order.to_logical_order(&out_mem);
            let mut out_ty = in_ty;
            out_ty.shape = out_shape;
            out_ty.order = dst_order;
            let new = crate::vpux::ir::create_op_at(
                rw.ctx,
                ie::PERMUTE_CAST(),
                vec![new_sm_val],
                vec![out_ty],
                Some(pc_loc),
                crate::vpux::ir::InsertPos::After(new_sm),
            );
            rw.ctx.set_attr(
                new,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&dst_order)),
            );
            rw.ctx.set_attr(
                new,
                "mem_perm",
                Attribute::Opaque(perm_attr_string(&mem_perm)),
            );
            new
        };
        let new_pc_val = rw.ctx.op(new_pc).results[0];

        // :724 — replaceOp(origOp, newPermuteCast); the dead
        // between-chain (the old PermuteCast + ShapeCast) falls to the
        // driver's dead-op sweep, mlir's greedy driver equivalent
        rw.replace_op(op, &[new_pc_val]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct AdjustMemPermuteAroundOpPass;

impl Pass for AdjustMemPermuteAroundOpPass {
    fn name(&self) -> &'static str {
        "IE.adjust-mem-permute-around-op"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_mem_permute_around_op.cpp:1649-1677"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // :1653-1672 — the registered pattern set; AdjustForSoftmax
            // (the SDPA band owner, r17) + AdjustForEltwise (the r18
            // lm_head band owner — the least-nontrivial-permute search
            // over every eltwise), the other families stay the loud
            // scoped gaps the module doc records
            let mut set = PatternSet::new();
            set.add(Box::new(AdjustForEltwise));
            set.add(Box::new(AdjustForSoftmax));
            // :1680 — IE::MemPermuteOp::getCanonicalizationPatterns
            // (mem_permute.cpp:706-716): the fire's cleanup arm — the
            // on-top input/output permutes AdjustForEltwise creates
            // fuse with the existing chains here and the identity
            // forms fold away inside THIS pass's greedy driver (the
            // reference's own IE-exit band is the fused product)
            use crate::vpux::passes::canonicalizer as canon;
            set.add(Box::new(canon::FuseMemPermutes));
            set.add(Box::new(canon::MemPermuteConvertToPermuteCast));
            set.add(Box::new(canon::FusePermCastAndMemPerm));
            set.add(Box::new(canon::FuseMemPermuteThroughConcat));
            set.add(Box::new(canon::FuseMemPermuteThroughExpand));
            set.add(Box::new(canon::FuseMemPermuteAndPermuteQuantize));
            set.add(Box::new(canon::ConvertShapeCastToPermuteCast));
            set.add(Box::new(canon::EliminateMemPermuteThroughReshapeSlice));
            // :1673-1676 — applyPatternsGreedily with maxIterations x10
            drivers::apply_patterns_greedily_fold_interleaved(module, body, set, 10).map_err(
                |e| PassError {
                    pass: "IE.adjust-mem-permute-around-op",
                    message: e,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn mk(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        name: &str,
        inputs: Vec<ValueId>,
        out_ty: NdType,
        loc: &str,
    ) -> OpId {
        let op = b.create(OpName::new("IE", name), inputs, vec![out_ty], body);
        b.ctx().op_mut(op).loc = Some(loc.into());
        op
    }

    fn set(b: &mut OpBuilder, op: OpId, key: &str, attr: Attribute) {
        b.ctx().set_attr(op, key, attr);
    }

    /// The mask_add sandwich at member 240's input (the CSE'd
    /// move-permute-post-eltwise product): Add → ShapeCast →
    /// PermuteCast → SoftMax{axis=3}.
    fn build_sandwich(
        ctx: &mut IrContext,
        pc_out_ty: NdType,
        softmax_axis: i64,
    ) -> (crate::vpux::ir::BlockId, OpId) {
        let body = build_func(ctx);
        let a1 = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NHWC));
        let a2 = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NHWC));
        let mut b = OpBuilder::new(ctx);
        let add = mk(
            &mut b,
            body,
            "Add",
            vec![a1, a2],
            f16(vec![1, 32, 16, 1152], DimsOrder::NHWC),
            "mask_add.as_add",
        );
        let add_val = b.ctx().op(add).results[0];
        // the between ShapeCast: [1,32,16,1152] NHWC -> [1,1152,32,16]
        // NHWC (the forward view)
        let sc = mk(
            &mut b,
            body,
            "ShapeCast",
            vec![add_val],
            f16(vec![1, 1152, 32, 16], DimsOrder::NHWC),
            "mask_add.as_add",
        );
        set(
            &mut b,
            sc,
            "shape",
            Attribute::IntArray(vec![1, 1152, 32, 16]),
        );
        let sc_val = b.ctx().op(sc).results[0];
        // the view PermuteCast: [1,1152,32,16] NHWC -> [1,32,16,1152]
        // NCHW, mem_perm identity
        let pc = mk(
            &mut b,
            body,
            "PermuteCast",
            vec![sc_val],
            pc_out_ty.clone(),
            "mask_add.as_add",
        );
        set(&mut b, pc, "dst_order", Attribute::Opaque("NCHW".into()));
        set(
            &mut b,
            pc,
            "mem_perm",
            Attribute::Opaque("[0, 1, 2, 3]".into()),
        );
        let pc_val = b.ctx().op(pc).results[0];
        let sm = mk(
            &mut b,
            body,
            "SoftMax",
            vec![pc_val],
            pc_out_ty.clone(),
            "attention_full.softmax",
        );
        set(
            &mut b,
            sm,
            "axis",
            Attribute::Int {
                value: softmax_axis,
                width: 64,
            },
        );
        let sm_val = b.ctx().op(sm).results[0];
        b.create(OpName::new("func", "return"), vec![sm_val], vec![], body);
        (body, sm)
    }

    /// :639-735 — the sandwich converts to the keys-as-C form: the
    /// between ShapeCast propagates to the Add's inputs, the Add
    /// re-types [1,1152,32,16] NHWC, the SoftMax moves onto the Add
    /// with axisInd=1, the PermuteCast lands after the softmax.
    #[test]
    fn adjust_for_softmax_converts_the_sandwich() {
        let mut ctx = IrContext::default();
        let (body, _sm) = build_sandwich(&mut ctx, f16(vec![1, 32, 16, 1152], DimsOrder::NCHW), 3);
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let find = |n: &str| -> Vec<OpId> {
            ops.iter()
                .copied()
                .filter(|&o| ctx.op(o).name.op == n)
                .collect()
        };
        // the Add: re-typed [1,1152,32,16] NHWC, both operands
        // ShapeCast-wrapped into the same form
        let adds = find("Add");
        assert_eq!(adds.len(), 1);
        let add_out = ctx.op(adds[0]).results[0];
        assert_eq!(
            ctx.value(add_out).ty.shape.raw().to_vec(),
            vec![1, 1152, 32, 16]
        );
        assert_eq!(ctx.value(add_out).ty.order, DimsOrder::NHWC);
        for &o in &ctx.op(adds[0]).operands.clone() {
            let def = ctx.defining_op(o).expect("shaped operand");
            assert_eq!(ctx.op(def).name.op, "ShapeCast");
            assert_eq!(ctx.value(o).ty.shape.raw().to_vec(), vec![1, 1152, 32, 16]);
            assert_eq!(ctx.value(o).ty.order, DimsOrder::NHWC);
        }
        // the SoftMax: on the Add's result, axisInd=1, the same
        // [1,1152,32,16] NHWC form
        let sms = find("SoftMax");
        assert_eq!(sms.len(), 1);
        assert_eq!(ctx.op(sms[0]).operands[0], add_out);
        let axis = ctx
            .get_attr(sms[0], "axis")
            .and_then(|a| a.as_int())
            .unwrap();
        assert_eq!(axis, 1);
        assert_eq!(
            ctx.value(ctx.op(sms[0]).results[0]).ty.shape.raw().to_vec(),
            vec![1, 1152, 32, 16]
        );
        // the PermuteCast: after the softmax, [1,32,16,1152] NCHW
        let pcs = find("PermuteCast");
        assert_eq!(pcs.len(), 1);
        assert_eq!(ctx.op(pcs[0]).operands[0], ctx.op(sms[0]).results[0]);
        assert_eq!(
            ctx.value(ctx.op(pcs[0]).results[0]).ty.shape.raw().to_vec(),
            vec![1, 32, 16, 1152]
        );
        assert_eq!(
            ctx.value(ctx.op(pcs[0]).results[0]).ty.order,
            DimsOrder::NCHW
        );
        // the return reads the new PermuteCast; the dead old chain is
        // swept (one ShapeCast pair on the inputs only — the old
        // between-chain's two ops are gone)
        assert_eq!(find("ShapeCast").len(), 2);
        let ret = *ops
            .iter()
            .find(|&&o| ctx.op(o).name.op == "return")
            .unwrap();
        assert_eq!(ctx.op(ret).operands[0], ctx.op(pcs[0]).results[0]);
    }

    /// :653-656 — a softmax whose producer is not a single-use
    /// PermuteCast declines (here: the producer is a plain arg).
    #[test]
    fn declines_without_permute_cast_producer() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NCHW));
        let mut b = OpBuilder::new(&mut ctx);
        let sm = mk(
            &mut b,
            body,
            "SoftMax",
            vec![arg],
            f16(vec![1, 32, 16, 1152], DimsOrder::NCHW),
            "sm0",
        );
        set(
            &mut b,
            sm,
            "axis",
            Attribute::Int {
                value: 3,
                width: 64,
            },
        );
        let sm_val = b.ctx().op(sm).results[0];
        b.create(OpName::new("func", "return"), vec![sm_val], vec![], body);
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "ShapeCast")
                .count(),
            0
        );
    }

    /// :658-663 — a memshape-inconsistent PermuteCast (a real data
    /// movement, not the pure view) declines.
    #[test]
    fn declines_on_memshape_inconsistent_permute_cast() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let a1 = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NHWC));
        let a2 = ctx.add_block_arg(body, f16(vec![1, 32, 16, 1152], DimsOrder::NHWC));
        let mut b = OpBuilder::new(&mut ctx);
        let add = mk(
            &mut b,
            body,
            "Add",
            vec![a1, a2],
            f16(vec![1, 32, 16, 1152], DimsOrder::NHWC),
            "mask_add.as_add",
        );
        let add_val = b.ctx().op(add).results[0];
        // a NON-view PermuteCast: mem_perm [0, 3, 1, 2] moves data —
        // the memshapes differ through it
        let pc = mk(
            &mut b,
            body,
            "PermuteCast",
            vec![add_val],
            f16(vec![1, 1152, 32, 16], DimsOrder::NCHW),
            "pc0",
        );
        set(&mut b, pc, "dst_order", Attribute::Opaque("NCHW".into()));
        set(
            &mut b,
            pc,
            "mem_perm",
            Attribute::Opaque("[0, 3, 1, 2]".into()),
        );
        let pc_val = b.ctx().op(pc).results[0];
        let sm = mk(
            &mut b,
            body,
            "SoftMax",
            vec![pc_val],
            f16(vec![1, 1152, 32, 16], DimsOrder::NCHW),
            "sm0",
        );
        set(
            &mut b,
            sm,
            "axis",
            Attribute::Int {
                value: 1,
                width: 64,
            },
        );
        let sm_val = b.ctx().op(sm).results[0];
        b.create(OpName::new("func", "return"), vec![sm_val], vec![], body);
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // untouched: the Add keeps its arg operands, no ShapeCasts
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "ShapeCast")
                .count(),
            0
        );
        assert_eq!(
            ctx.op(*ops.iter().find(|&&o| ctx.op(o).name.op == "Add").unwrap())
                .operands
                .len(),
            2
        );
    }

    /// :685-694 — a softmax whose axis is not the innermost dim of its
    /// own order declines (the move would regress the axis).
    #[test]
    fn declines_on_non_optimal_axis() {
        let mut ctx = IrContext::default();
        let (_body, _sm) = build_sandwich(
            &mut ctx,
            f16(vec![1, 32, 16, 1152], DimsOrder::NCHW),
            2, // axis=2 over NCHW: W is not innermost
        );
        let before = ctx.walk_block(_body).len();
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let after = ctx.walk_block(_body).len();
        assert_eq!(before, after, "the non-optimal-axis form must not rewrite");
    }

    /// The r18 lm_head band at member 253's entry: ReduceSum(NHWC) →
    /// PermuteCast(NCHW) → Multiply(NCHW) with an NCHW const input and
    /// a single MemPermute user (NCHW→NHWC) feeding the Add — the
    /// AdjustForEltwise fire (the output-side candidate costs 0 against
    /// the current 1: the [1,1,4,4] and [1,65536,1,1] inputs are
    /// trivial under any perm).
    #[test]
    fn adjust_for_eltwise_absorbs_the_lm_head_reorder() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let rs_out = ctx.add_block_arg(body, f16(vec![1, 1, 4, 4], DimsOrder::NHWC));
        let conv_out = ctx.add_block_arg(body, f16(vec![1, 65536, 4, 4], DimsOrder::NHWC));
        let mut b = OpBuilder::new(&mut ctx);
        // the trivial input permute (the reduce's output_reorder form
        // at member 253's entry — a PermuteCast, not a permute-like op)
        let pc = mk(
            &mut b,
            body,
            "PermuteCast",
            vec![rs_out],
            f16(vec![1, 1, 4, 4], DimsOrder::NCHW),
            "reduce_in.output_reorder",
        );
        set(&mut b, pc, "dst_order", Attribute::Opaque("NCHW".into()));
        set(
            &mut b,
            pc,
            "mem_perm",
            Attribute::Opaque("[0, 1, 2, 3]".into()),
        );
        let pc_out = b.ctx().op(pc).results[0];
        // the scales const
        let cst = mk(
            &mut b,
            body,
            "Declare",
            vec![],
            f16(vec![1, 65536, 1, 1], DimsOrder::NCHW),
            "scales_f16",
        );
        set(
            &mut b,
            cst,
            "content_bytes",
            Attribute::Bytes(vec![0u8; 2].into()),
        );
        let cst_out = b.ctx().op(cst).results[0];
        // the Multiply (the band's eltwise)
        let mul = mk(
            &mut b,
            body,
            "Multiply",
            vec![pc_out, cst_out],
            f16(vec![1, 65536, 4, 4], DimsOrder::NCHW),
            "multiply_scales",
        );
        set(
            &mut b,
            mul,
            "auto_broadcast",
            Attribute::Str("NUMPY".into()),
        );
        let mul_out = b.ctx().op(mul).results[0];
        // the blocking output reorder (the DHW-38 stop op's IE form)
        let mp = mk(
            &mut b,
            body,
            "MemPermute",
            vec![mul_out],
            f16(vec![1, 65536, 4, 4], DimsOrder::NHWC),
            "subtract_reduction.reorder_in_1",
        );
        set(&mut b, mp, "dst_order", Attribute::Opaque("NHWC".into()));
        set(
            &mut b,
            mp,
            "mem_perm",
            Attribute::Opaque("[0, 2, 3, 1]".into()),
        );
        let mp_out = b.ctx().op(mp).results[0];
        // the Add (the permute's non-MemPermute user — the pair guard)
        let add = mk(
            &mut b,
            body,
            "Add",
            vec![conv_out, mp_out],
            f16(vec![1, 65536, 4, 4], DimsOrder::NHWC),
            "subtract_reduction",
        );
        set(
            &mut b,
            add,
            "auto_broadcast",
            Attribute::Str("NUMPY".into()),
        );
        let _ = b.ctx().op(add).results[0];

        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the Multiply is retyped NHWC (the least-nontrivial solution)
        assert_eq!(ctx.value(mul_out).ty.order, DimsOrder::NHWC);
        // the Add consumes the Multiply directly — the output pair
        // fused to the identity and folded away
        let add_in1 = ctx.op(add).operands[1];
        assert_eq!(
            ctx.defining_op(add_in1),
            Some(mul),
            "the reorder chain must fold to the direct Multiply"
        );
        // the const got the input permute folded in (NHWC order)
        let mul_in1 = ctx.op(mul).operands[1];
        assert_eq!(ctx.value(mul_in1).ty.order, DimsOrder::NHWC);
        // no MemPermute survives in the band
        for op in ctx.walk_block(body) {
            assert_ne!(
                ctx.op(op).name,
                OpName::new("IE", "MemPermute"),
                "no MemPermute survives at {:?}",
                ctx.op(op).loc
            );
        }
    }

    /// :223-226 — an input whose order differs from the output's
    /// aborts the search (the early return idMap).
    #[test]
    fn adjust_for_eltwise_declines_on_input_order_mismatch() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let a0 = ctx.add_block_arg(body, f16(vec![1, 1, 4, 4], DimsOrder::NHWC));
        let mut b = OpBuilder::new(&mut ctx);
        // a const in NHWC while the Multiply's output is NCHW — the
        // order mismatch gate
        let cst = mk(
            &mut b,
            body,
            "Declare",
            vec![],
            f16(vec![1, 65536, 1, 1], DimsOrder::NHWC),
            "scales_f16",
        );
        set(
            &mut b,
            cst,
            "content_bytes",
            Attribute::Bytes(vec![0u8; 2].into()),
        );
        let cst_out = b.ctx().op(cst).results[0];
        let mul = mk(
            &mut b,
            body,
            "Multiply",
            vec![a0, cst_out],
            f16(vec![1, 65536, 4, 4], DimsOrder::NCHW),
            "multiply_scales",
        );
        set(
            &mut b,
            mul,
            "auto_broadcast",
            Attribute::Str("NUMPY".into()),
        );
        let mul_out = b.ctx().op(mul).results[0];
        let before = ctx.walk_block(body).len();
        AdjustMemPermuteAroundOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(before, ctx.walk_block(body).len());
        assert_eq!(ctx.value(mul_out).ty.order, DimsOrder::NCHW);
    }
}
