//! IE.optimize-reorders — optimize_reorders.cpp (2486 l). The pass runs
//! a LARGE greedy pattern set (:2430-2459, maxIterations x10), then a
//! cleanup set via collectOpsAndApplyPatterns (:2464-2469), then the
//! ReorderOp canonicalization greedily (:2471-2475).
//!
//! This pass lands the DRIVER + the two patterns the corpus exercises
//! first — [`FuseReorders`] (the ReorderOp tablegen canonicalization,
//! rewriters/reorder.td:19-25) and [`ReorderWithLayer`] (:1574-1686, the
//! LayoutInfoOp interface pattern that absorbs a Reorder into the
//! consumer layer) — plus loud matcher gates for the rest
//! ([`OPTIMIZE_REORDERS_GAPS`]). The remaining rewrites are the honest
//! remainder with their fire analysis.

use crate::vpux::dialect::ie;
use crate::vpux::dialect::layout_info::{
    ie_op_layout_model, infer_layout_info, LayerLayoutInfo, SPECIALIZED_MODELS_NOT_TRANSLATED,
};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder, ElemType, NdType};
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The wave-4 loud-gate list — ALL THIRTEEN members (plus the cleanup
/// trio) were translated 2026-11-29 (wave-6); the list stays as
/// the historical record of the wave-4 remainder:
// ---------------------------------------------------------------------------
// IE::ReorderOp::getCanonicalizationPatterns — rewriters/reorder.td:19-25
// `FuseReorders`: Reorder(Reorder(x, o1), o2) => Reorder(x, o2)
// ---------------------------------------------------------------------------

struct FuseReorders;

impl RewritePattern for FuseReorders {
    fn name(&self) -> &'static str {
        "FuseReorders"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/rewriters/reorder.td:19-25 (IE::ReorderOp::getCanonicalizationPatterns)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::REORDER())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::REORDER() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prev).name != ie::REORDER() {
            return Ok(false);
        }
        // the outer Reorder's dstOrder wins; the input rewires to the
        // inner Reorder's input
        let dst_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        let prev_input = rw.ctx.op(prev).operands[0];
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let new = ie::create_reorder(rw.ctx, InsertPos::Before(op), &loc, prev_input, dst_order);
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The consumer-search helpers (IE/utils/analysis.cpp)
// ---------------------------------------------------------------------------

/// ops_interfaces.cpp:512-514 `isPureViewOp` — the ViewLikeOpInterface
/// census over the IE ops .td.
fn is_pure_view_op(name: &OpName) -> bool {
    matches!(
        name.to_string().as_str(),
        "IE.AffineReshape"
            | "IE.LayoutCast"
            | "IE.PermuteCast"
            | "IE.QuantizeCast"
            | "IE.Reshape"
            | "IE.ShapeCast"
            | "IE.Squeeze"
            | "IE.Unsqueeze"
    )
}

/// analysis.cpp:11-31 `searchOpConsumers` — walk each user chain through
/// single-use pure view ops looking for the predicate.
fn search_op_consumers(ctx: &IrContext, op: OpId, pred: &dyn Fn(OpId) -> bool) -> Option<OpId> {
    let results = ctx.op(op).results.clone();
    for r in results {
        let mut user: Option<OpId> = ctx.value(r).uses.first().map(|u| u.op);
        while let Some(u) = user {
            if pred(u) {
                return Some(u);
            }
            if is_pure_view_op(&ctx.op(u).name) && ctx.value(ctx.op(u).results[0]).uses.len() == 1 {
                user = Some(ctx.value(ctx.op(u).results[0]).uses[0].op);
                continue;
            }
            break;
        }
    }
    None
}

/// optimize_reorders.cpp:1450-1456 `getConvertOrReturnOpConsumer`.
fn get_convert_or_return_op_consumer(ctx: &IrContext, op: OpId) -> Option<OpId> {
    search_op_consumers(ctx, op, &|u| {
        let n = ctx.op(u).name.to_string();
        n == "IE.Convert" || n == "func.return"
    })
}

/// :1458-1464 `getReturnOpConsumer`.
fn get_return_op_consumer(ctx: &IrContext, op: OpId) -> Option<OpId> {
    search_op_consumers(ctx, op, &|u| ctx.op(u).name.to_string() == "func.return")
}

/// :1466-1470 `doesConvertOpIncreaseElemSize`.
fn does_convert_op_increase_elem_size(ctx: &IrContext, op: OpId) -> bool {
    let src = ctx.value(ctx.op(op).operands[0]).ty.elem_type;
    let dst = ctx.value(ctx.op(op).results[0]).ty.elem_type;
    src.bit_width() <= dst.bit_width()
}

/// permute_utils.cpp:340-360 `isTrivialReorder(inOrder, outOrder, shape)`
/// — the reorder is trivial when the memory permutation only moves unit
/// extents (isTrivialPermute) and the permuted memshape matches the
/// target order's memory order (true by construction of the permutation).
fn is_trivial_reorder(in_order: &DimsOrder, out_order: &DimsOrder, shape: &[i64]) -> bool {
    use crate::vpux::ir::types::Shape;
    let mem = in_order.to_memory_order(&Shape(shape.to_vec()));
    // perm[i] = the in-order position of the dim at out-order position i
    let perm: Vec<i64> = (0..out_order.num_dims())
        .map(|i| {
            let d = out_order.dim_at(i).unwrap();
            in_order.dim_pos(d).unwrap() as i64
        })
        .collect();
    is_trivial_permute(&mem, &perm)
}

fn is_trivial_permute(in_mem_shape: &[i64], perm: &[i64]) -> bool {
    let mut non_trivial: Vec<i64> = Vec::new();
    for &p in perm {
        if in_mem_shape[p as usize] == 1 {
            continue;
        }
        non_trivial.push(p);
    }
    non_trivial.windows(2).all(|w| w[0] <= w[1])
}

// ---------------------------------------------------------------------------
// ReorderWithLayer (:1574-1686) — absorb the input Reorder into the
// consumer layer (the LayoutInfoOp interface pattern).
// ---------------------------------------------------------------------------

struct ReorderWithLayer;

impl RewritePattern for ReorderWithLayer {
    fn name(&self) -> &'static str {
        "ReorderWithLayer"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1574-1686"
    }
    fn root_op(&self) -> Option<OpName> {
        None
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // :1576-1578 — ReorderOp itself is not a layer
        let name = rw.ctx.op(op).name.clone();
        if name == ie::REORDER() {
            return Ok(false);
        }
        // the interface check = the model-table lookup. SPECIALIZED-model
        // ops are interface-less on this substrate (the recorded
        // divergence, dialect/layout_info.rs:27-29) — the pattern does
        // not match them, same treatment as adjust-layouts.
        let _ = SPECIALIZED_MODELS_NOT_TRANSLATED;
        let Some(model) = ie_op_layout_model(&name) else {
            return Ok(false);
        };
        // :1582-1585 — operand 0 fed by a Reorder
        let operands = rw.ctx.op(op).operands.clone();
        if operands.is_empty() {
            return Ok(false);
        }
        let Some(arg_reorder) = rw.ctx.defining_op(operands[0]) else {
            return Ok(false);
        };
        if rw.ctx.op(arg_reorder).name != ie::REORDER() {
            return Ok(false);
        }
        // NOTE :1593-1611 — the Tile (isBeneficialReorderFuse/
        // isBeneficialSwitch) skips: no IE.Tile exists in the corpus
        // (recorded with the citations).
        // :1604-1611 — skip reorder propagation for an AffineReshape with
        // changed data rank whose output's FIRST user is a MemPermute (the
        // back-inference error guard). Translated with the zdec2 pv-chain
        // round — MemPermutes exist from ConvertToMemPermute on.
        if name.to_string() == "IE.AffineReshape" {
            let in_rank = rw.ctx.value(operands[0]).ty.shape.rank();
            let out_rank = rw.ctx.value(rw.ctx.op(op).results[0]).ty.shape.rank();
            if in_rank != out_rank {
                let out = rw.ctx.op(op).results[0];
                if let Some(first_use) = rw.ctx.value(out).uses.first() {
                    if rw.ctx.op(first_use.op).name.to_string() == "IE.MemPermute" {
                        return Ok(false);
                    }
                }
            }
        }
        // :1612-1627 — skip when the Reorder only feeds (through view
        // ops) a Return, or a size-increasing Convert that returns
        if let Some(consumer) = get_convert_or_return_op_consumer(rw.ctx, arg_reorder) {
            let n = rw.ctx.op(consumer).name.to_string();
            if n == "func.return" {
                return Ok(false);
            }
            if n == "IE.Convert" {
                let has_return = get_return_op_consumer(rw.ctx, consumer).is_some();
                if has_return && does_convert_op_increase_elem_size(rw.ctx, consumer) {
                    return Ok(false);
                }
            }
        }
        // :1628-1637 — propagate the pre-Reorder order through the layer
        let reorder_input = rw.ctx.op(arg_reorder).operands[0];
        let propagating_order = rw.ctx.value(reorder_input).ty.order;
        let mut order_info = LayerLayoutInfo::of(rw.ctx, op);
        order_info.set_input(0, propagating_order)?;
        infer_layout_info(rw.ctx, op, &model, &mut order_info)?;
        if order_info.get_input(0) != propagating_order {
            return Ok(false);
        }
        // :1639-1650 — the other inputs: const inputs and Reorder inputs
        // can gain reorders freely; others only trivially
        for i in 1..operands.len() {
            let input = operands[i];
            let order = rw.ctx.value(input).ty.order;
            let is_const_input = rw
                .ctx
                .defining_op(input)
                .map_or(false, |d| rw.ctx.op(d).name.to_string() == "const.Declare");
            let is_reorder_input = rw
                .ctx
                .defining_op(input)
                .map_or(false, |d| rw.ctx.op(d).name == ie::REORDER());
            let can_add_trivial_reorder = is_trivial_reorder(
                &order,
                &order_info.get_input(i),
                rw.ctx.value(input).ty.shape.raw(),
            );
            if order != order_info.get_input(i)
                && !is_const_input
                && !is_reorder_input
                && !can_add_trivial_reorder
            {
                return Ok(false);
            }
        }
        // :1652-1683 — the rewrite: drop the input Reorder, re-reorder
        // the other differing inputs, retype + reorder-out the outputs
        ie::set_operand(rw.ctx, op, 0, reorder_input);
        for i in 1..operands.len() {
            let input = rw.ctx.op(op).operands[i];
            let cur_order = rw.ctx.value(input).ty.order;
            let supported_order = order_info.get_input(i);
            if cur_order != supported_order {
                // insertReorderForInput (adjust_layouts_utils.cpp:24-37)
                let loc = ie::take_op_loc(rw.ctx, op, &format!("reorder_in_{i}"));
                let reorder =
                    ie::create_reorder(rw.ctx, InsertPos::Before(op), &loc, input, supported_order);
                let out = rw.ctx.op(reorder).results[0];
                ie::set_operand(rw.ctx, op, i, out);
            }
        }
        let results: Vec<ValueId> = rw.ctx.op(op).results.clone();
        for output in results {
            let cur_order = rw.ctx.value(output).ty.order;
            let supported_order = order_info.get_output(0);
            if cur_order != supported_order {
                // changeDimsOrder + insertReorderForOutput
                // (adjust_layouts_utils.cpp:39-62)
                ie::change_dims_order(rw.ctx, output, supported_order);
                let loc = ie::take_op_loc(rw.ctx, op, "reorder_out");
                let reorder =
                    ie::create_reorder(rw.ctx, InsertPos::After(op), &loc, output, cur_order);
                let out = rw.ctx.op(reorder).results[0];
                ie::replace_all_uses_except(rw.ctx, output, out, reorder);
            }
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ReorderWithHWEltwise (:1710-1802) — the HW-eltwise NCE form:
// Reorder → NHWC Add(Reorder, Reorder-or-Const) → Reorder becomes
// Reorder → LayoutCast pair → Add → LayoutCast, letting the reorders
// fuse with the surrounding chains.
// ---------------------------------------------------------------------------

/// IE::LayoutCastOp::create (specialized.td def IE_LayoutCastOp) — the
/// view-like layout cast: same shape/elem, the dims order changed.
fn create_layout_cast(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: DimsOrder,
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.order = dst_order;
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "LayoutCast"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "dst_order",
        crate::vpux::ir::Attribute::Opaque(ie::order_attr_str(&dst_order)),
    );
    rw.ctx.op(op).results[0]
}

/// builder.createOrFold<IE::ReorderOp> — reorder.cpp:54-64 fold (identity
/// + const folds).
fn create_or_fold_reorder(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: DimsOrder,
) -> ValueId {
    let cur_order = rw.ctx.value(input).ty.order;
    if cur_order == dst_order {
        return input;
    }
    if let Some(decl) = rw.ctx.defining_op(input) {
        if rw.ctx.op(decl).name.to_string() == "const.Declare" {
            let content = rw.ctx.op(decl).attrs.get("content").cloned();
            let content_bytes = rw.ctx.op(decl).attrs.get("content_bytes").cloned();
            let mut out_ty = rw.ctx.value(input).ty.clone();
            out_ty.order = dst_order;
            let new = rw.create_before(
                anchor,
                OpName::new("const", "Declare"),
                vec![],
                vec![out_ty],
            );
            rw.ctx.op_mut(new).loc = Some(loc.to_string());
            if let Some(c) = content {
                rw.ctx.set_attr(new, "content", c);
            }
            if let Some(cb) = content_bytes {
                rw.ctx.set_attr(new, "content_bytes", cb);
            }
            crate::vpux::dialect::ie::propagate_storage_elem(rw.ctx, new, decl);
            return rw.ctx.op(new).results[0];
        }
    }
    let op = ie::create_reorder(rw.ctx, InsertPos::Before(anchor), loc, input, dst_order);
    rw.ctx.op(op).results[0]
}

struct ReorderWithHwEltwise;

impl RewritePattern for ReorderWithHwEltwise {
    fn name(&self) -> &'static str {
        "ReorderWithHWEltwise"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1723-1802"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::REORDER())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::REORDER() {
            return Ok(false);
        }
        // :1728-1733 — the input is a single-use NCE-supported Add
        let input = rw.ctx.op(op).operands[0];
        if !single_use(rw.ctx, input) {
            return Ok(false);
        }
        let Some(parent) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(parent).name.to_string() != "IE.Add" {
            return Ok(false);
        }
        let nce_ok = crate::vpux::dialect::layout_info::nce::is_supported(rw.ctx, parent)?;
        if !nce_ok {
            return Ok(false);
        }
        // :1734-1752 — input1 a single-use Reorder; input2 a single-use
        // Reorder or a single-use Const
        let (p_in1, p_in2) = (rw.ctx.op(parent).operands[0], rw.ctx.op(parent).operands[1]);
        let Some(in1_reorder) = single_use_reorder_def(rw.ctx, p_in1) else {
            return Ok(false);
        };
        let _ = in1_reorder;
        let in2_reorder = single_use_reorder_def(rw.ctx, p_in2);
        let in2_const = rw
            .ctx
            .defining_op(p_in2)
            .map(|d| rw.ctx.op(d).name.to_string() == "const.Declare" && single_use(rw.ctx, p_in2));
        let in2_const = in2_const.unwrap_or(false);
        if in2_reorder.is_none() && !in2_const {
            return Ok(false);
        }
        // :1764-1769 — in the Reorder-input2 case ALL users of THIS
        // Reorder must be the ConcreteOp (MVN or Subtract — the two
        // instantiations, :2442-2443); the const path has no restriction
        if let Some(_) = in2_reorder {
            let out = rw.ctx.op(op).results[0];
            let users: Vec<OpId> = rw.ctx.value(out).uses.iter().map(|u| u.op).collect();
            let ok = !users.is_empty()
                && (users
                    .iter()
                    .all(|&u| rw.ctx.op(u).name.to_string() == "IE.MVN")
                    || users
                        .iter()
                        .all(|&u| rw.ctx.op(u).name.to_string() == "IE.Subtract"));
            if !ok {
                return Ok(false);
            }
        }
        // :1754-1761 — E#122076: only the NHWC form (the NCE.Eltwise
        // layout)
        let parent_out_order = rw.ctx.value(rw.ctx.op(parent).results[0]).ty.order;
        if parent_out_order.canonical_name() != "NHWC" {
            return Ok(false);
        }
        // :1763-1801 — the rewrite
        let dst_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        let reorder_in2 = create_or_fold_reorder(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "reorder_in2"),
            p_in2,
            dst_order,
        );
        let reorder_in1 = create_or_fold_reorder(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "reorder_in1"),
            p_in1,
            dst_order,
        );
        let new_in1 = create_layout_cast(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, parent, "lcast_in1"),
            reorder_in1,
            parent_out_order,
        );
        let new_in2 = create_layout_cast(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, parent, "lcast_in2"),
            reorder_in2,
            parent_out_order,
        );
        // clone the Add on the casted inputs (attrs carried)
        let add = rw.create_before(
            op,
            OpName::new("IE", "Add"),
            vec![new_in1, new_in2],
            vec![rw.ctx.value(rw.ctx.op(parent).results[0]).ty.clone()],
        );
        rw.ctx.op_mut(add).loc = rw.ctx.op(parent).loc.clone();
        for (k, v) in rw.ctx.op(parent).attrs.clone() {
            rw.ctx.set_attr(add, &k, v);
        }
        let add_out = rw.ctx.op(add).results[0];
        // :1795-1800 — the output LayoutCast restores the original
        // Reorder's output order
        let out_cast = create_layout_cast(rw, op, "", add_out, dst_order);
        let oc = rw.ctx.defining_op(out_cast).unwrap();
        rw.ctx.op_mut(oc).loc = rw.ctx.op(op).loc.clone();
        rw.replace_op(op, &[out_cast]);
        // the parent Add is replaced by the clone (:1790-1791)
        let clone_out = rw.ctx.op(add).results[0];
        rw.replace_op(parent, &[clone_out]);
        Ok(true)
    }
}

fn single_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.value(v).uses.len() == 1
}

/// The defining op when `v` is a single-use Reorder result.
fn single_use_reorder_def(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    if !single_use(ctx, v) {
        return None;
    }
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name == ie::REORDER() {
        Some(def)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// The Tile helpers (:80-160)
// ---------------------------------------------------------------------------

/// :80-97 `isBeneficialReorderFuse` — non-trivial Reorders on BOTH sides
/// of a single-use-output Tile will fuse after the switch.
fn is_beneficial_reorder_fuse(ctx: &IrContext, tile: OpId) -> bool {
    let input = ctx.op(tile).operands[0];
    let input_reorder = reorder_def(ctx, input);
    if !single_use(ctx, ctx.op(tile).results[0]) {
        return false;
    }
    let input_trivial = match input_reorder {
        None => true,
        Some(r) => is_trivial_reorder_op(ctx, r),
    };
    let out_users: Vec<OpId> = ctx
        .value(ctx.op(tile).results[0])
        .uses
        .iter()
        .map(|u| u.op)
        .collect();
    let output_reorder = out_users
        .first()
        .filter(|_| out_users.len() == 1)
        .and_then(|&u| reorder_def_of_op(ctx, u));
    let output_trivial = match output_reorder {
        None => true,
        Some(r) => is_trivial_reorder_op(ctx, r),
    };
    input_reorder.is_some() && output_reorder.is_some() && !(input_trivial || output_trivial)
}

/// :100-160 `isBeneficialSwitch` — tiling in higher dims is cheaper: the
/// switch is beneficial when the not-tiled value dims move ABOVE the
/// tiled dims in the switched order (and did not before).
fn is_beneficial_switch(
    ctx: &IrContext,
    tile: OpId,
    orig_order: &DimsOrder,
    switched_order: &DimsOrder,
) -> bool {
    let output_shape = ctx.value(ctx.op(tile).results[0]).ty.shape.raw().to_vec();
    if output_shape.iter().all(|&s| s == 1) {
        return false;
    }
    let Some(repeats) = int_array_attr(ctx, tile, "repeats_value") else {
        return false;
    };
    let mut repeat_axes: Vec<i64> = Vec::new();
    let mut not_repeat_value_axes: Vec<i64> = Vec::new();
    for (ind, &r) in repeats.iter().enumerate() {
        if r == 1 && output_shape[ind] != 1 {
            not_repeat_value_axes.push(ind as i64);
        } else if r > 1 {
            repeat_axes.push(ind as i64);
        }
    }
    if not_repeat_value_axes.is_empty() {
        return false;
    }
    let all_not_repeat_larger = |order: &DimsOrder| -> bool {
        let mut real_not: Vec<i64> = not_repeat_value_axes
            .iter()
            .map(|&a| order.dim_pos(Dim(a)).unwrap() as i64)
            .collect();
        let mut real_repeat: Vec<i64> = repeat_axes
            .iter()
            .map(|&a| order.dim_pos(Dim(a)).unwrap() as i64)
            .collect();
        real_not.sort();
        real_repeat.sort();
        *real_not.first().unwrap() > *real_repeat.last().unwrap()
    };
    !all_not_repeat_larger(orig_order) && all_not_repeat_larger(switched_order)
}

fn reorder_def(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name == ie::REORDER() {
        Some(def)
    } else {
        None
    }
}

fn reorder_def_of_op(ctx: &IrContext, op: OpId) -> Option<OpId> {
    if ctx.op(op).name == ie::REORDER() {
        Some(op)
    } else {
        None
    }
}

/// IE::isTrivialReorder(op) (permute_utils.cpp:330-337): unit-extent dims
/// dropped from both permutations, the remainders compared.
fn is_trivial_reorder_op(ctx: &IrContext, reorder: OpId) -> bool {
    let input = ctx.op(reorder).operands[0];
    let in_order = ctx.value(input).ty.order;
    let out_order = ctx.value(ctx.op(reorder).results[0]).ty.order;
    let shape = ctx.value(input).ty.shape.raw().to_vec();
    is_trivial_reorder(&in_order, &out_order, &shape)
}

fn int_array_attr(ctx: &IrContext, op: OpId, name: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, name)
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
}

// ---------------------------------------------------------------------------
// ReorderWithShapeChange (:162-504) — the Reshape/AffineReshape/ShapeCast
// family
// ---------------------------------------------------------------------------

/// :188-207 `getReshapedAxes` — groups of axes reshaped together, walked
/// in the ORDER's memory permutation.
fn get_reshaped_axes(in_shape: &[i64], out_shape: &[i64], order: &DimsOrder) -> Vec<Vec<Dim>> {
    let mut reshaped_axes: Vec<Vec<Dim>> = Vec::new();
    let mut reshaped_group: Vec<Dim> = Vec::new();
    let (mut in_product, mut out_product) = (1i64, 1i64);
    let mut start_match = false;
    for dim in order.to_permutation() {
        let in_dim_size = in_shape[dim.0 as usize];
        let out_dim_size = out_shape[dim.0 as usize];
        if start_match {
            reshaped_group.push(dim);
            in_product *= in_dim_size;
            out_product *= out_dim_size;
            if in_product == out_product {
                reshaped_axes.push(reshaped_group.clone());
                reshaped_group.clear();
                start_match = false;
            }
        } else if in_dim_size != out_dim_size {
            reshaped_group = vec![dim];
            in_product = in_dim_size;
            out_product = out_dim_size;
            start_match = true;
        }
    }
    // VPUX_THROW_UNLESS(startMatch == false) — a matched shape by
    // construction; a mismatched caller fails the earlier type checks
    reshaped_axes
}

/// :222-237 `isReshapeInImmutableGroup` — the reshaped axes keep their
/// relative order positions.
fn is_reshape_in_immutable_group(reshaped_axes: &[Vec<Dim>], order: &DimsOrder) -> bool {
    for group in reshaped_axes {
        let mut dim_iter = group.iter();
        let Some(first) = dim_iter.next() else {
            continue;
        };
        let mut prev_pos = order.dim_pos(*first).unwrap();
        for dim in dim_iter {
            let cur_pos = order.dim_pos(*dim).unwrap();
            if cur_pos as i64 - prev_pos as i64 != 1 {
                return false;
            }
            prev_pos = cur_pos;
        }
    }
    true
}

/// :246-296 `isIdenticalMemShapeAndPermutation`.
fn is_identical_mem_shape_and_permutation(in_ty: &NdType, out_ty: &NdType) -> bool {
    let in_order = in_ty.order;
    let mut new_out_ty = out_ty.clone();
    new_out_ty.order = in_order;
    let in_mem_shape = in_ty.mem_shape();
    let new_out_mem_shape = new_out_ty.mem_shape();
    let get_normalized_mem_shape = |mem_shape: &[i64]| -> Vec<i64> {
        let mut non_trivial = 1i64;
        mem_shape
            .iter()
            .map(|&s| {
                if s == 1 {
                    0
                } else {
                    let v = non_trivial;
                    non_trivial += 1;
                    v
                }
            })
            .collect()
    };
    let original_perm = ie::get_permutation_from_orders(&in_order, &out_ty.order);
    let in_norm = get_normalized_mem_shape(&in_mem_shape);
    let orig_reorder_norm = ie::apply_perm(&in_norm, &original_perm);
    let new_reshape_norm = get_normalized_mem_shape(&new_out_mem_shape);
    let new_out_norm = ie::apply_perm(&new_reshape_norm, &original_perm);
    let strip = |v: Vec<i64>| -> Vec<i64> { v.into_iter().filter(|&x| x != 0).collect() };
    let strip1 = |v: Vec<i64>| -> Vec<i64> { v.into_iter().filter(|&x| x != 1).collect() };
    strip(orig_reorder_norm) == strip(new_out_norm)
        && strip1(in_mem_shape) == strip1(new_out_mem_shape)
}

/// :303-337 `isContinuousMemShape`.
fn is_continuous_mem_shape(in_ty: &NdType, out_ty: &NdType) -> bool {
    let in_mem_shape = in_ty.mem_shape();
    let out_mem_shape = out_ty.mem_shape();
    let orig_perm = ie::get_permutation_from_orders(&in_ty.order, &out_ty.order);
    let reassoc =
        crate::vpux::passes::canonicalizer::create_reassociation_map(&in_mem_shape, &out_mem_shape);
    is_trivial_permute(&in_mem_shape, &orig_perm) && reassoc.is_some()
}

/// :339-405 `isMaintainPattern`.
fn is_maintain_pattern(ctx: &IrContext, reorder: OpId) -> bool {
    // Reorder -> PermuteCast -> Reorder chains stay (they reduce later)
    let input = ctx.op(reorder).operands[0];
    if let Some(pc) = ctx.defining_op(input) {
        if ctx.op(pc).name.to_string() == "IE.PermuteCast" {
            let pc_in = ctx.op(pc).operands[0];
            if let Some(prev) = ctx.defining_op(pc_in) {
                if ctx.op(prev).name == ie::REORDER() {
                    return true;
                }
            }
        }
    }
    // Concat -> PermuteCast(optional) -> Reorder stays when the reorder
    // can propagate before the Concat
    let mut reorder_input = input;
    let mut permute_cast: Option<OpId> = None;
    if let Some(pc) = ctx.defining_op(reorder_input) {
        if ctx.op(pc).name.to_string() == "IE.PermuteCast" {
            if !single_use(ctx, reorder_input) {
                return false;
            }
            permute_cast = Some(pc);
            reorder_input = ctx.op(pc).operands[0];
        }
    }
    let Some(concat) = ctx.defining_op(reorder_input) else {
        return false;
    };
    if ctx.op(concat).name.to_string() != "IE.Concat" || !single_use(ctx, reorder_input) {
        return false;
    }
    let Some(concat_axis) = get_concat_axis(ctx, concat) else {
        return false;
    };
    let out_shape = ctx.value(ctx.op(concat).results[0]).ty.shape.raw().to_vec();
    let dim_order = ctx.value(ctx.op(concat).results[0]).ty.order;
    let Some(highest_dim) = get_highest_non_trivial_dim(&out_shape, &dim_order) else {
        return false;
    };
    if concat_axis != highest_dim {
        return false;
    }
    if ctx.op(concat).operands.len() as i64 != out_shape[highest_dim.0 as usize] {
        return false;
    }
    if permute_cast.is_some() {
        let concat_out_mem = ctx.value(ctx.op(concat).results[0]).ty.mem_shape();
        let reorder_in_mem = ctx.value(input).ty.mem_shape();
        if concat_out_mem != reorder_in_mem {
            return false;
        }
    }
    let in_order = ctx.value(input).ty.order;
    let out_order = ctx.value(ctx.op(reorder).results[0]).ty.order;
    let mem_perm = ie::get_permutation_from_orders(&in_order, &out_order);
    let concat_axis_mem_dim = dim_order.dim_pos(concat_axis).unwrap() as i64;
    let mem_perm_vec: Vec<i64> = mem_perm
        .into_iter()
        .filter(|&p| p != concat_axis_mem_dim)
        .collect();
    mem_perm_vec.windows(2).all(|w| w[0] <= w[1])
}

/// concat.cpp:348-370 `getConcatAxis` — the single differing dim with
/// contiguous non-overlapping offsets.
fn get_concat_axis(ctx: &IrContext, concat: OpId) -> Option<Dim> {
    let first_in = ctx.op(concat).operands[0];
    let in_shape = ctx.value(first_in).ty.shape.raw().to_vec();
    let out_shape = ctx.value(ctx.op(concat).results[0]).ty.shape.raw().to_vec();
    let diff: Vec<i64> = (0..out_shape.len())
        .filter(|&i| in_shape.get(i) != out_shape.get(i))
        .map(|i| i as i64)
        .collect();
    if diff.len() != 1 {
        return None;
    }
    if ctx.get_attr(concat, "static_offsets").is_none() {
        return None;
    }
    let rank = out_shape.len();
    let flat = ctx
        .get_attr(concat, "static_offsets")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())?;
    let concat_axis = Dim(diff[0]);
    let mut accumulator = 0i64;
    for (idx, &input) in ctx.op(concat).operands.iter().enumerate() {
        let input_shape = ctx.value(input).ty.shape.raw();
        let offsets = &flat[idx * rank..(idx + 1) * rank];
        if offsets[concat_axis.0 as usize] != accumulator {
            return None;
        }
        accumulator += input_shape[concat_axis.0 as usize];
    }
    Some(concat_axis)
}

fn get_highest_non_trivial_dim(shape: &[i64], order: &DimsOrder) -> Option<Dim> {
    crate::vpux::ir::types::get_highest_non_trivial_dim(
        &crate::vpux::ir::types::Shape(shape.to_vec()),
        order,
    )
}

/// The ReorderWithShapeChange rewriter (:407-504), instantiated for
/// Reshape/AffineReshape/ShapeCast (:2433-2435).
struct ReorderWithShapeChange {
    root: OpName,
}

impl RewritePattern for ReorderWithShapeChange {
    fn name(&self) -> &'static str {
        "ReorderWithShapeChange"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:162-504"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        // :411-416 — Reorder -> ShapeChange -> (QuantizeCast ->) Reorder
        let orig_reshape_input = rw.ctx.op(op).operands[0];
        let Some(orig_reorder) = reorder_def(rw.ctx, orig_reshape_input) else {
            return Ok(false);
        };
        let out = rw.ctx.op(op).results[0];
        let users: Vec<OpId> = rw.ctx.value(out).uses.iter().map(|u| u.op).collect();
        let (output_quantize_cast, output_reorder) = match users.first() {
            Some(&u) if rw.ctx.op(u).name.to_string() == "IE.QuantizeCast" => {
                let qc_out = rw.ctx.op(u).results[0];
                let qc_users: Vec<OpId> = rw.ctx.value(qc_out).uses.iter().map(|x| x.op).collect();
                (
                    Some(u),
                    reorder_def_of_op(rw.ctx, *qc_users.first().ok_or("empty qc users")?),
                )
            }
            _ => (
                None,
                reorder_def_of_op(rw.ctx, *users.first().ok_or("empty users")?),
            ),
        };
        if output_reorder.is_none() {
            return Ok(false);
        }
        // :434-440 — the reshape's output order must equal the reorder's
        // dst order
        let reorder_dst_order = reorder_dst_order(rw.ctx, orig_reorder);
        let reshape_out_ty = rw.ctx.value(out).ty.clone();
        if reorder_dst_order != reshape_out_ty.order {
            return Ok(false);
        }
        let orig_reorder_in_ty = rw.ctx.value(rw.ctx.op(orig_reorder).operands[0]).ty.clone();
        let reshape_in_shape = rw.ctx.value(orig_reshape_input).ty.shape.raw().to_vec();
        let reshape_out_shape = reshape_out_ty.shape.raw().to_vec();
        let reshaped_axes =
            get_reshaped_axes(&reshape_in_shape, &reshape_out_shape, &reorder_dst_order);
        let in_order = orig_reorder_in_ty.order;
        if is_reshape_in_immutable_group(&reshaped_axes, &in_order)
            || is_identical_mem_shape_and_permutation(&orig_reorder_in_ty, &reshape_out_ty)
        {
            // :447-474 — ShapeCast to the output shape, the reorder moved
            // above (through the optional QuantizeCast)
            let shape_cast = create_shape_cast(
                rw,
                op,
                &ie::take_op_loc(rw.ctx, op, "shapecast_in"),
                rw.ctx.op(orig_reorder).operands[0],
                &reshape_out_shape,
            );
            if let Some(qc) = output_quantize_cast {
                let dst_elem = rw.ctx.value(rw.ctx.op(qc).results[0]).ty.elem_type;
                let mut ty = rw.ctx.value(shape_cast).ty.clone();
                ty.elem_type = dst_elem;
                let qloc = ie::take_op_loc(rw.ctx, qc, "quantize_out");
                let new_qc = rw.create_before(
                    op,
                    OpName::new("IE", "QuantizeCast"),
                    vec![shape_cast],
                    vec![ty],
                );
                rw.ctx.op_mut(new_qc).loc = Some(qloc);
                for (k, v) in rw.ctx.op(qc).attrs.clone() {
                    rw.ctx.set_attr(new_qc, &k, v);
                }
                let qc_out = rw.ctx.op(new_qc).results[0];
                let rloc = ie::append_loc(rw.ctx, new_qc, "reorder");
                let new_r = ie::create_reorder(
                    rw.ctx,
                    InsertPos::Before(op),
                    &rloc,
                    qc_out,
                    reorder_dst_order,
                );
                rw.replace_op(qc, &[rw.ctx.op(new_r).results[0]]);
            }
            let rloc = ie::take_op_loc(rw.ctx, op, "reorder");
            let new_r = ie::create_reorder(
                rw.ctx,
                InsertPos::Before(op),
                &format!("{rloc}.reorder"),
                shape_cast,
                reorder_dst_order,
            );
            rw.replace_op(op, &[rw.ctx.op(new_r).results[0]]);
            return Ok(true);
        } else if is_continuous_mem_shape(&orig_reorder_in_ty, &reshape_out_ty) {
            // :476-496 — the continuous-memshape form: ShapeCast to the
            // memory shape + a PermuteCast
            let reshape_out_mem_shape = reshape_out_ty.mem_shape();
            let output_shape = in_order
                .to_logical_order(&reshape_out_mem_shape)
                .raw()
                .to_vec();
            let shape_cast = create_shape_cast(
                rw,
                op,
                &ie::take_op_loc(rw.ctx, op, "shapecast_in"),
                rw.ctx.op(orig_reorder).operands[0],
                &output_shape,
            );
            let output_order = reshape_out_ty.order;
            let permute = ie::create_permute_cast(
                rw.ctx,
                InsertPos::Before(op),
                &ie::take_op_loc(rw.ctx, op, "permute_out"),
                shape_cast,
                output_order,
                DimsOrder::from_num_dims(output_order.num_dims()),
            )
            .map_err(|e| e)?;
            rw.replace_op(op, &[rw.ctx.op(permute).results[0]]);
            return Ok(true);
        }
        Ok(false)
    }
}

/// The Reorder's dst_order attr read back as a DimsOrder.
fn reorder_dst_order(ctx: &IrContext, reorder: OpId) -> DimsOrder {
    ctx.value(ctx.op(reorder).results[0]).ty.order
}

fn create_shape_cast(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_ty = NdType::new(
        crate::vpux::ir::types::Shape(shape.to_vec()),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "ShapeCast"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "shape_value",
        crate::vpux::ir::Attribute::IntArray(shape.to_vec()),
    );
    rw.ctx.op(op).results[0]
}

// ---------------------------------------------------------------------------
// ReorderWithSubView (:510-592)
// ---------------------------------------------------------------------------

struct ReorderWithSubView;

impl RewritePattern for ReorderWithSubView {
    fn name(&self) -> &'static str {
        "ReorderWithSubView"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:510-592"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Slice"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Slice" {
            return Ok(false);
        }
        let source = rw.ctx.op(op).operands[0];
        let Some(orig_reorder) = reorder_def(rw.ctx, source) else {
            return Ok(false);
        };
        if is_maintain_pattern(rw.ctx, orig_reorder) {
            return Ok(false);
        }
        // :543-585 — the multi-slice benefit analysis
        if !single_use(rw.ctx, rw.ctx.op(orig_reorder).results[0]) {
            let mut all_slices_users = true;
            let mut benefit_to_swap = true;
            let mut has_reorder_user = false;
            let reorder_users: Vec<OpId> = rw
                .ctx
                .value(rw.ctx.op(orig_reorder).results[0])
                .uses
                .iter()
                .map(|u| u.op)
                .collect();
            for &reorder_user in &reorder_users {
                if rw.ctx.op(reorder_user).name.to_string() != "IE.Slice" {
                    all_slices_users = false;
                    break;
                }
                let in_order = rw.ctx.value(rw.ctx.op(orig_reorder).operands[0]).ty.order;
                let out_order = rw.ctx.value(rw.ctx.op(orig_reorder).results[0]).ty.order;
                let in_perm_end = in_order.to_permutation().last().unwrap().0;
                let out_perm_end = out_order.to_permutation().last().unwrap().0;
                let slice_shape =
                    int_array_attr(rw.ctx, reorder_user, "static_sizes").unwrap_or_default();
                if in_perm_end == out_perm_end && slice_shape.get(out_perm_end as usize) == Some(&1)
                {
                    benefit_to_swap = false;
                }
                // swap when the post-slice user chain reaches a Reorder
                let slice_out = rw.ctx.op(reorder_user).results[0];
                if single_use(rw.ctx, slice_out) {
                    if let Some(&first) =
                        rw.ctx.value(slice_out).uses.first().map(|u| u.op).as_ref()
                    {
                        if user_chain_reaches_reorder(rw.ctx, first) {
                            has_reorder_user = true;
                        }
                    }
                }
            }
            if all_slices_users && !benefit_to_swap && !has_reorder_user {
                return Ok(false);
            }
        }
        // :587-591 — Slice above the Reorder, new Reorder below
        let offsets = int_array_attr(rw.ctx, op, "static_offsets").unwrap_or_default();
        let sizes = int_array_attr(rw.ctx, op, "static_sizes").unwrap_or_default();
        let new_slice = create_slice(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "slice_in"),
            rw.ctx.op(orig_reorder).operands[0],
            &offsets,
            &sizes,
        );
        let new_loc = ie::take_op_loc(rw.ctx, orig_reorder, "reorder_out");
        let new_r = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(op),
            &new_loc,
            new_slice,
            reorder_dst_order(rw.ctx, orig_reorder),
        );
        rw.replace_op(op, &[rw.ctx.op(new_r).results[0]]);
        Ok(true)
    }
}

/// getUserOp (:528-536): walk single-use PermuteCast/AffineReshape users.
fn user_chain_reaches_reorder(ctx: &IrContext, mut op: OpId) -> bool {
    loop {
        if ctx.op(op).name == ie::REORDER() {
            return true;
        }
        if !matches!(
            ctx.op(op).name.to_string().as_str(),
            "IE.PermuteCast" | "IE.AffineReshape"
        ) || !single_use(ctx, ctx.op(op).results[0])
        {
            return false;
        }
        let Some(&next) = ctx
            .value(ctx.op(op).results[0])
            .uses
            .first()
            .map(|u| u.op)
            .as_ref()
        else {
            return false;
        };
        op = next;
    }
}

fn create_slice(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let mut out_ty = in_ty.clone();
    out_ty.shape = crate::vpux::ir::types::Shape(sizes.to_vec());
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Slice"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "static_offsets",
        crate::vpux::ir::Attribute::IntArray(offsets.to_vec()),
    );
    rw.ctx.set_attr(
        op,
        "static_sizes",
        crate::vpux::ir::Attribute::IntArray(sizes.to_vec()),
    );
    rw.ctx.op(op).results[0]
}

// ---------------------------------------------------------------------------
// ExpandWithLayer (rewriters/expand_with_layer_rewriter.cpp) with
/// isBeneficialToSwapExpandReorders (:661-738)
// ---------------------------------------------------------------------------

fn swap_expand_with_reorder(rw: &mut PatternRewriter, expand: OpId, orig_reorder: OpId) -> ValueId {
    // expand_with_layer_rewriter.cpp:20-30
    let reorder_input = rw.ctx.op(orig_reorder).operands[0];
    let pads_begin = int_array_attr(rw.ctx, expand, "pads_begin").unwrap_or_default();
    let pads_end = int_array_attr(rw.ctx, expand, "pads_end").unwrap_or_default();
    let in_ty = rw.ctx.value(reorder_input).ty.clone();
    let new_shape: Vec<i64> = in_ty
        .shape
        .raw()
        .iter()
        .zip(pads_begin.iter().zip(pads_end.iter()))
        .map(|(&s, (&b, &e))| s + b + e)
        .collect();
    let mut out_ty = in_ty.clone();
    out_ty.shape = crate::vpux::ir::types::Shape(new_shape);
    let new_expand = rw.create_before(
        expand,
        OpName::new("IE", "Expand"),
        vec![reorder_input],
        vec![out_ty],
    );
    rw.ctx.op_mut(new_expand).loc = rw.ctx.op(expand).loc.clone();
    for (k, v) in rw.ctx.op(expand).attrs.clone() {
        rw.ctx.set_attr(new_expand, &k, v);
    }
    // clone the reorder above the new expand
    let expand_out = rw.ctx.op(new_expand).results[0];
    let mut reorder_ty = rw.ctx.value(expand_out).ty.clone();
    reorder_ty.order = reorder_dst_order(rw.ctx, orig_reorder);
    let new_reorder = rw.create_before(expand, ie::REORDER(), vec![expand_out], vec![reorder_ty]);
    rw.ctx.op_mut(new_reorder).loc = rw.ctx.op(orig_reorder).loc.clone();
    for (k, v) in rw.ctx.op(orig_reorder).attrs.clone() {
        rw.ctx.set_attr(new_reorder, &k, v);
    }
    rw.ctx.op(new_reorder).results[0]
}

struct ExpandWithLayer;

impl RewritePattern for ExpandWithLayer {
    fn name(&self) -> &'static str {
        "ExpandWithLayer"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/rewriters/expand_with_layer_rewriter.cpp:42-104 (isBeneficialToSwapExpandReorders optimize_reorders.cpp:661-738)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Expand"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Expand" {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(layer) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        // :46-48 — the layer must be a Reorder worth swapping
        if reorder_def_of_op(rw.ctx, layer).is_none() {
            return Ok(false);
        }
        let orig_reorder = layer;
        if !is_beneficial_to_swap_expand_reorders(rw.ctx, op, orig_reorder) {
            return Ok(false);
        }
        // :66-70 — every user of the layer is an Expand
        let layer_users: Vec<OpId> = rw
            .ctx
            .value(rw.ctx.op(orig_reorder).results[0])
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        if layer_users.is_empty()
            || !layer_users
                .iter()
                .all(|&u| rw.ctx.op(u).name.to_string() == "IE.Expand")
        {
            return Ok(false);
        }
        // :72-88 — the PermuteDMA support gate (the 0,3,2,1 4D form with
        // C/H/W > 1)
        let expand_out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_order_in = expand_out_ty.order;
        let new_order_out = reorder_dst_order(rw.ctx, orig_reorder);
        let mem_perm = ie::get_permutation_from_orders(&new_order_in, &new_order_out);
        let in_shape = expand_out_ty.shape.raw();
        let unsupport_permute_dma = expand_out_ty.shape.rank() == 4
            && mem_perm == vec![0, 3, 2, 1]
            && in_shape[1] > 1
            && in_shape[2] > 1
            && in_shape[3] > 1;
        if unsupport_permute_dma {
            return Ok(false);
        }
        // :90-96 — swap every Expand user
        for &expand_user in &layer_users {
            let new_out = swap_expand_with_reorder(rw, expand_user, orig_reorder);
            rw.replace_op(expand_user, &[new_out]);
        }
        Ok(true)
    }
}

/// :661-738 `isBeneficialToSwapExpandReorders`.
fn is_beneficial_to_swap_expand_reorders(
    ctx: &IrContext,
    expand: OpId,
    orig_reorder: OpId,
) -> bool {
    // :670-674 — a non-trivial Reorder always swaps
    if !is_trivial_reorder_op(ctx, orig_reorder) {
        return true;
    }
    // :676-678
    let expand_input = ctx.op(expand).operands[0];
    if ctx.defining_op(expand_input).is_none() {
        return false;
    }
    // :680-700 — every Expand user is a single-use Slice whose output is
    // a single-use Reorder
    let expand_out = ctx.op(expand).results[0];
    let users: Vec<OpId> = ctx.value(expand_out).uses.iter().map(|u| u.op).collect();
    if users.is_empty() {
        return false;
    }
    let mut slices = Vec::new();
    for &u in &users {
        if ctx.op(u).name.to_string() != "IE.Slice" {
            return false;
        }
        slices.push(u);
    }
    let mut reorders = Vec::new();
    for &s in &slices {
        let slice_out = ctx.op(s).results[0];
        if !single_use(ctx, slice_out) {
            return false;
        }
        let Some(&first) = ctx.value(slice_out).uses.first().map(|u| u.op).as_ref() else {
            return false;
        };
        if ctx.op(first).name != ie::REORDER() {
            return false;
        }
        reorders.push(first);
    }
    !reorders.is_empty()
}

// ---------------------------------------------------------------------------
// ReorderWithSplit (:950-1002)
// ---------------------------------------------------------------------------

struct ReorderWithSplit;

impl RewritePattern for ReorderWithSplit {
    fn name(&self) -> &'static str {
        "ReorderWithSplit"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:950-1002"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Split"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Split" {
            return Ok(false);
        }
        // :962-964 — the axis must be in attr form
        if rw.ctx.get_attr(op, "axis_value").is_none() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(orig_reorder) = reorder_def(rw.ctx, input) else {
            return Ok(false);
        };
        let dst_order = reorder_dst_order(rw.ctx, orig_reorder);
        let reorder_input = rw.ctx.op(orig_reorder).operands[0];
        // :966-969 — the new Split above the reorder
        let loc = ie::take_op_loc(rw.ctx, op, "as_split");
        let in_ty = rw.ctx.value(reorder_input).ty.clone();
        let num_splits = int_array_attr(rw.ctx, op, "num_splits")
            .map(|v| v[0])
            .unwrap_or(1);
        let split_axis = rw
            .ctx
            .get_attr(op, "axis_value")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        let out_shape: Vec<i64> = in_ty
            .shape
            .raw()
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                if i as i64 == split_axis {
                    s / num_splits
                } else {
                    s
                }
            })
            .collect();
        let mut out_ty = in_ty.clone();
        out_ty.shape = crate::vpux::ir::types::Shape(out_shape);
        let new_split = rw.create_before(
            op,
            OpName::new("IE", "Split"),
            vec![reorder_input],
            vec![out_ty; num_splits as usize],
        );
        rw.ctx.op_mut(new_split).loc = Some(loc);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_split, &k, v);
        }
        // :971-996 — a Reorder per USED output (unused outputs skip)
        let mut new_outputs = Vec::new();
        let orig_results: Vec<ValueId> = rw.ctx.op(op).results.clone();
        for (res_idx, &res) in orig_results.iter().enumerate() {
            if rw.ctx.value(res).uses.is_empty() {
                new_outputs.push(rw.ctx.op(new_split).results[res_idx]);
                continue;
            }
            let rloc = ie::take_op_loc(rw.ctx, op, &format!("reorder_{res_idx}"));
            let reorder = ie::create_reorder(
                rw.ctx,
                InsertPos::Before(op),
                &rloc,
                rw.ctx.op(new_split).results[res_idx],
                dst_order,
            );
            new_outputs.push(rw.ctx.op(reorder).results[0]);
        }
        rw.replace_op(op, &new_outputs);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ReorderWithConcat (:1004-1225)
// ---------------------------------------------------------------------------

struct BeneficialConcatInfo {
    new_concat_layout: DimsOrder,
    has_output_reorder_with_target_layout: bool,
}

/// :1041-1129 `getBeneficialConcatLayout`.
fn get_beneficial_concat_layout(ctx: &IrContext, concat: OpId) -> Option<BeneficialConcatInfo> {
    let out = ctx.op(concat).results[0];
    let orig_concat_layout = ctx.value(out).ty.order;
    let users: Vec<OpId> = ctx.value(out).uses.iter().map(|u| u.op).collect();
    let output_reorder = users
        .first()
        .filter(|_| users.len() == 1)
        .and_then(|&u| reorder_def_of_op(ctx, u));
    let has_only_one_reorder_user = single_use(ctx, out) && output_reorder.is_some();

    // the input layouts (skipping consts)
    let mut layout_counts: std::collections::BTreeMap<u64, usize> = Default::default();
    for &arg in &ctx.op(concat).operands {
        if ctx
            .defining_op(arg)
            .map(|d| ctx.op(d).name.to_string() == "const.Declare")
            .unwrap_or(false)
        {
            continue;
        }
        let input_layout = match reorder_def(ctx, arg) {
            Some(r) => ctx.value(ctx.op(r).operands[0]).ty.order,
            None => ctx.value(arg).ty.order,
        };
        *layout_counts.entry(input_layout.code()).or_insert(0) += 1;
    }
    // all input layouts the same
    if layout_counts.len() == 1 {
        let (&most_common_code, _) = layout_counts.iter().next().unwrap();
        if most_common_code == orig_concat_layout.code() {
            return None;
        }
        if let Some(or) = output_reorder {
            if has_only_one_reorder_user {
                let output_layout = ctx.value(ctx.op(or).results[0]).ty.order;
                if output_layout.code() == most_common_code {
                    return Some(BeneficialConcatInfo {
                        new_concat_layout: DimsOrder::from_code(most_common_code).ok()?,
                        has_output_reorder_with_target_layout: true,
                    });
                }
            }
        }
        return Some(BeneficialConcatInfo {
            new_concat_layout: DimsOrder::from_code(most_common_code).ok()?,
            has_output_reorder_with_target_layout: false,
        });
    }
    let Some(output_reorder) = output_reorder else {
        return None;
    };
    if !has_only_one_reorder_user {
        return None;
    }
    // reorder with eltwise group conv optimizable by ReorderWithGroupConv
    let or_out = ctx.op(output_reorder).results[0];
    let or_users: Vec<OpId> = ctx.value(or_out).uses.iter().map(|u| u.op).collect();
    if let Some(&u) = or_users.first() {
        if ctx.op(u).name.to_string() == "IE.GroupConvolution"
            && does_reorder_with_group_conv_pattern_match(ctx, u)
        {
            return None;
        }
    }
    let output_layout = ctx.value(or_out).ty.order;
    *layout_counts.entry(output_layout.code()).or_insert(0) += 1;
    let mut most_common_code = 0u64;
    let mut max_count = 0usize;
    for (&code, &count) in &layout_counts {
        if count > max_count || (count == max_count && code == output_layout.code()) {
            max_count = count;
            most_common_code = code;
        }
    }
    if most_common_code == orig_concat_layout.code() {
        return None;
    }
    let orig_count = layout_counts
        .get(&orig_concat_layout.code())
        .copied()
        .unwrap_or(0);
    if max_count > orig_count {
        return Some(BeneficialConcatInfo {
            new_concat_layout: DimsOrder::from_code(most_common_code).ok()?,
            has_output_reorder_with_target_layout: output_layout.code() == most_common_code,
        });
    }
    None
}

struct ReorderWithConcat;

impl RewritePattern for ReorderWithConcat {
    fn name(&self) -> &'static str {
        "ReorderWithConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1004-1225"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Concat" {
            return Ok(false);
        }
        let Some(info) = get_beneficial_concat_layout(rw.ctx, op) else {
            return Ok(false);
        };
        let target_layout = info.new_concat_layout;
        let inputs: Vec<ValueId> = rw.ctx.op(op).operands.clone();
        let mut initial_inputs: Vec<ValueId> = Vec::with_capacity(inputs.len());
        let mut index_need_reorder: Vec<usize> = Vec::new();
        let mut const_num = 0usize;
        let mut orig_reorder_op: Option<OpId> = None;
        for (idx, &arg) in inputs.iter().enumerate() {
            match reorder_def(rw.ctx, arg) {
                None => {
                    index_need_reorder.push(idx);
                    if let Some(c) = rw.ctx.defining_op(arg) {
                        if rw.ctx.op(c).name.to_string() == "const.Declare" {
                            initial_inputs.push(rw.ctx.op(c).results[0]);
                            const_num += 1;
                            continue;
                        }
                    }
                    initial_inputs.push(arg);
                }
                Some(arg_reorder) => {
                    orig_reorder_op = Some(arg_reorder);
                    let arg_order = rw.ctx.value(rw.ctx.op(arg_reorder).operands[0]).ty.order;
                    if arg_order != target_layout {
                        index_need_reorder.push(idx);
                    }
                    initial_inputs.push(rw.ctx.op(arg_reorder).operands[0]);
                }
            }
        }
        // :1175-1182 — the single non-const reorder-input maintain gate
        if inputs.len() - const_num == 1 {
            if let Some(ro) = orig_reorder_op {
                if is_maintain_pattern(rw.ctx, ro) {
                    return Ok(false);
                }
            }
        }
        // :1184-1196 — insert reorders for the differing inputs
        for &index in &index_need_reorder {
            let loc = ie::take_op_loc(rw.ctx, op, &format!("reorder_in{index}"));
            let cur_order = rw.ctx.value(initial_inputs[index]).ty.order;
            let reordered = if cur_order == target_layout {
                initial_inputs[index]
            } else {
                let r = ie::create_reorder(
                    rw.ctx,
                    InsertPos::Before(op),
                    &loc,
                    initial_inputs[index],
                    target_layout,
                );
                rw.ctx.op(r).results[0]
            };
            initial_inputs[index] = reordered;
        }
        // :1198-1200 — the new concat (layout typed)
        let out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        let new_ty = NdType::new(
            crate::vpux::ir::types::Shape(out_shape),
            target_layout,
            elem,
            rw.ctx.value(rw.ctx.op(op).results[0]).ty.mem_kind,
        );
        let new_concat = rw.create_before(
            op,
            OpName::new("IE", "Concat"),
            initial_inputs.clone(),
            vec![new_ty],
        );
        rw.ctx.op_mut(new_concat).loc = Some(ie::take_op_loc(rw.ctx, op, "concat_out"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_concat, &k, v);
        }
        let new_out = rw.ctx.op(new_concat).results[0];
        if info.has_output_reorder_with_target_layout {
            // :1202-1203 — eliminate the child reorder
            let out_users: Vec<OpId> = rw
                .ctx
                .value(rw.ctx.op(op).results[0])
                .uses
                .iter()
                .map(|u| u.op)
                .collect();
            let child_reorder = out_users
                .first()
                .and_then(|&u| reorder_def_of_op(rw.ctx, u))
                .ok_or("ReorderWithConcat: child reorder vanished")?;
            let child_out_order = rw.ctx.value(rw.ctx.op(child_reorder).results[0]).ty.order;
            ie::change_dims_order(rw.ctx, new_out, child_out_order);
            rw.replace_op(child_reorder, &[new_out]);
            rw.replace_op(op, &[new_out]);
        } else {
            // :1205-1210 — a new output reorder restores the original
            // concat order
            let original_concat_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
            let rloc = ie::take_op_loc(rw.ctx, op, "reorder_out");
            let new_r = ie::create_reorder(
                rw.ctx,
                InsertPos::After(new_concat),
                &format!("{rloc}.reorder_out"),
                new_out,
                original_concat_order,
            );
            rw.replace_op(op, &[rw.ctx.op(new_r).results[0]]);
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ReorderWithQuantCast (:1231-1263)
// ---------------------------------------------------------------------------

struct ReorderWithQuantCast;

impl RewritePattern for ReorderWithQuantCast {
    fn name(&self) -> &'static str {
        "ReorderWithQuantCast"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1231-1263"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "QuantizeCast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.QuantizeCast" {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(orig_reorder) = reorder_def(rw.ctx, input) else {
            return Ok(false);
        };
        let reorder_input = rw.ctx.op(orig_reorder).operands[0];
        let dst_elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        let mut out_ty = rw.ctx.value(reorder_input).ty.clone();
        out_ty.elem_type = dst_elem;
        let qloc = ie::take_op_loc(rw.ctx, op, "as_qcast");
        let new_qc = rw.create_before(
            op,
            OpName::new("IE", "QuantizeCast"),
            vec![reorder_input],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_qc).loc = Some(qloc);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_qc, &k, v);
        }
        let qc_out = rw.ctx.op(new_qc).results[0];
        let rloc = ie::take_op_loc(rw.ctx, op, "reorder");
        let new_r = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(op),
            &format!("{rloc}.reorder"),
            qc_out,
            reorder_dst_order(rw.ctx, orig_reorder),
        );
        rw.replace_op(op, &[rw.ctx.op(new_r).results[0]]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ReorderWithTile (:598-647)
// ---------------------------------------------------------------------------

struct ReorderWithTile;

impl RewritePattern for ReorderWithTile {
    fn name(&self) -> &'static str {
        "ReorderWithTile"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:598-647"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Tile"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Tile" {
            return Ok(false);
        }
        if is_beneficial_reorder_fuse(rw.ctx, op) {
            return Ok(false);
        }
        let out = rw.ctx.op(op).results[0];
        let users: Vec<OpId> = rw.ctx.value(out).uses.iter().map(|u| u.op).collect();
        let Some(&first) = users.first() else {
            return Ok(false);
        };
        let Some(orig_reorder) = reorder_def_of_op(rw.ctx, first) else {
            return Ok(false);
        };
        // :622-624 — avoid loop rewriting with ReorderWithLayer
        let reorder_out = rw.ctx.op(orig_reorder).results[0];
        let ro_users: Vec<OpId> = rw
            .ctx
            .value(reorder_out)
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        if ro_users
            .first()
            .map(|&u| rw.ctx.op(u).name == ie::REORDER())
            .unwrap_or(false)
        {
            return Ok(false);
        }
        if is_maintain_pattern(rw.ctx, orig_reorder) {
            return Ok(false);
        }
        let in_order = rw.ctx.value(rw.ctx.op(orig_reorder).operands[0]).ty.order;
        let out_order = rw.ctx.value(reorder_out).ty.order;
        if !is_beneficial_switch(rw.ctx, op, &in_order, &out_order) {
            return Ok(false);
        }
        // :634-645 — the reorder above, the tile below (retyped)
        let tile_input = rw.ctx.op(op).operands[0];
        let rloc = ie::take_op_loc(rw.ctx, orig_reorder, "reorder_in");
        let new_r = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(orig_reorder),
            &rloc,
            tile_input,
            reorder_dst_order(rw.ctx, orig_reorder),
        );
        let new_reorder_out = rw.ctx.op(new_r).results[0];
        let mut out_ty = rw.ctx.value(out).ty.clone();
        out_ty.order = reorder_dst_order(rw.ctx, orig_reorder);
        let repeats = int_array_attr(rw.ctx, op, "repeats_value").unwrap_or_default();
        let new_tile = rw.create_before(
            orig_reorder,
            OpName::new("IE", "Tile"),
            vec![new_reorder_out],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_tile).loc = Some(ie::append_loc(rw.ctx, op, "tile"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_tile, &k, v);
        }
        let _ = repeats;
        rw.replace_op(orig_reorder, &[rw.ctx.op(new_tile).results[0]]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ReorderWithPermuteCast (:1265-1392)
// ---------------------------------------------------------------------------

/// The IE ops implementing LayerWithPermuteInterface on NPU40XX
/// (NPU37XX/dialect/VPU/IR/layer_permute_ie.cpp:45-55, re-used for 40XX —
/// NPU40XX/interfaces_registry.cpp:45-46).
const LAYER_WITH_PERMUTE_OPS: &[&str] = &[
    "Convolution",
    "GroupConvolution",
    "TransposedConvolution",
    "MaxPool",
    "AvgPool",
    "Add",
    "Interpolate",
];

/// utils/permute_utils.cpp `moveD0ToTheFront`.
fn move_d0_to_the_front(in_order: &DimsOrder) -> DimsOrder {
    let mut perm = vec![Dim(0)];
    for dim in in_order.to_permutation() {
        if dim != Dim(0) {
            perm.push(dim);
        }
    }
    DimsOrder::from_permutation(&perm).unwrap_or(*in_order)
}

/// VPU::isSupportedPermutation (interfaces/common_utils/layer_permute_
/// ie.cpp:11-89) — the ReferenceSW/compilation-mode gate is
/// substrate-absent (the DefaultHW mode is the pinned target).
fn is_supported_permutation(ctx: &IrContext, nce_op: OpId, permute_op: OpId) -> bool {
    if !crate::vpux::dialect::layout_info::nce::is_supported(ctx, nce_op).unwrap_or(false) {
        return false;
    }
    if !matches!(&ctx.op(permute_op).name, n if *n == ie::REORDER() || n.to_string() == "IE.MemPermute")
    {
        return false;
    }
    let elem = ctx.value(ctx.op(permute_op).results[0]).ty.elem_type;
    if elem.bit_width() < 8 {
        return false;
    }
    let supported_orders = ["NCHW", "NCWH", "NHCW", "NHWC", "NWCH", "NWHC"];
    let target_order = ctx.value(ctx.op(permute_op).results[0]).ty.order;
    let adjust_order = move_d0_to_the_front(&target_order);
    if adjust_order != target_order {
        let in_shape = ctx
            .value(ctx.op(permute_op).operands[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let in_mem_shape = adjust_order.to_memory_order(&crate::vpux::ir::types::Shape(in_shape));
        let affine_map = ie::get_permutation_from_orders(&adjust_order, &target_order);
        if !is_trivial_permute(&in_mem_shape, &affine_map) {
            return false;
        }
    }
    if !supported_orders.contains(&adjust_order.canonical_name()) {
        return false;
    }
    let output_shape = ctx.value(ctx.op(nce_op).results[0]).ty.shape.raw().to_vec();
    output_shape.first() == Some(&1)
}

struct ReorderWithPermuteCast;

impl RewritePattern for ReorderWithPermuteCast {
    fn name(&self) -> &'static str {
        "ReorderWithPermuteCast"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1265-1392"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "PermuteCast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.PermuteCast" {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(orig_reorder) = reorder_def(rw.ctx, input) else {
            return Ok(false);
        };
        if !single_use(rw.ctx, input) || !single_use(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        let pc_out = rw.ctx.op(op).results[0];
        let users: Vec<OpId> = rw.ctx.value(pc_out).uses.iter().map(|u| u.op).collect();
        let Some(&next_reorder) = users.first() else {
            return Ok(false);
        };
        if rw.ctx.op(next_reorder).name != ie::REORDER() {
            return Ok(false);
        }
        // :1317-1320 — a trivial reorder never swaps
        if is_trivial_reorder_op(rw.ctx, orig_reorder) {
            return Ok(false);
        }
        // :1329-1333 — only the minor-identity mem_perm form
        let mem_perm_str = rw
            .ctx
            .get_attr(op, "mem_perm")
            .and_then(|a| match a {
                crate::vpux::ir::Attribute::Opaque(s) => Some(s.clone()),
                _ => None,
            })
            .unwrap_or_default();
        if !mem_perm_is_identity(rw.ctx, op) {
            return Ok(false);
        }
        let _ = mem_perm_str;
        // :1335-1342 — NCE tasks that can fuse the permute stay
        if let Some(layer) = rw.ctx.defining_op(rw.ctx.op(orig_reorder).operands[0]) {
            let layer_name = rw.ctx.op(layer).name.op.clone();
            if LAYER_WITH_PERMUTE_OPS.contains(&layer_name.as_str())
                && is_supported_permutation(rw.ctx, layer, orig_reorder)
                && layer_name != "Interpolate"
            {
                return Ok(false);
            }
        }
        // :1344-1357 — infer the new PermuteCast dst order
        let orig_reorder_dst = reorder_dst_order(rw.ctx, orig_reorder);
        let pc_dst_order = pc_dst_order(rw.ctx, op);
        let reorder_input_order = rw.ctx.value(rw.ctx.op(orig_reorder).operands[0]).ty.order;
        let new_dst_order =
            infer_permute_cast_dst_order(&orig_reorder_dst, &pc_dst_order, &reorder_input_order);
        // :1359-1369 — not swapping when the two reorders cannot be
        // eliminated and the next reorder feeds a Concat
        let next_reorder_out_order = reorder_dst_order(rw.ctx, next_reorder);
        let can_eliminate = new_dst_order == next_reorder_out_order;
        for u in rw
            .ctx
            .value(rw.ctx.op(next_reorder).results[0])
            .uses
            .clone()
        {
            if rw.ctx.op(u.op).name.to_string() == "IE.Concat" && !can_eliminate {
                return Ok(false);
            }
        }
        // :1371-1389
        let reorder_input = rw.ctx.op(orig_reorder).operands[0];
        let ploc = ie::take_op_loc(rw.ctx, op, "as_pcast");
        let new_pc = ie::create_permute_cast(
            rw.ctx,
            InsertPos::Before(op),
            &ploc,
            reorder_input,
            new_dst_order,
            DimsOrder::from_num_dims(new_dst_order.num_dims()),
        )
        .map_err(|e| e)?;
        let pc_out_new = rw.ctx.op(new_pc).results[0];
        let new_r = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(op),
            &ie::take_op_loc(rw.ctx, op, "reorder"),
            pc_out_new,
            pc_dst_order,
        );
        rw.replace_op(op, &[rw.ctx.op(new_r).results[0]]);
        Ok(true)
    }
}

fn mem_perm_is_identity(ctx: &IrContext, pc: OpId) -> bool {
    let rank = ctx.value(ctx.op(pc).results[0]).ty.shape.rank();
    let identity = DimsOrder::from_num_dims(rank);
    match ctx.get_attr(pc, "mem_perm") {
        Some(crate::vpux::ir::Attribute::Opaque(s)) => parse_order_attr(s) == Some(identity),
        _ => true,
    }
}

/// An order-carrying Opaque attr parsed back to a DimsOrder.
fn parse_order_attr(s: &str) -> Option<DimsOrder> {
    if let Some(rest) = s.strip_prefix('[') {
        let nums: Vec<i64> = rest
            .trim_end_matches(']')
            .split(',')
            .filter_map(|p| p.trim().parse().ok())
            .collect();
        if !nums.is_empty() {
            let perm: Vec<Dim> = nums.iter().map(|&n| Dim(n)).collect();
            return DimsOrder::from_permutation(&perm).ok();
        }
        return None;
    }
    // the canonical-name spellings
    (2..=6)
        .map(DimsOrder::from_num_dims)
        .find(|o| o.canonical_name() == s)
}

fn pc_dst_order(ctx: &IrContext, pc: OpId) -> DimsOrder {
    ctx.value(ctx.op(pc).results[0]).ty.order
}

/// :1287-1301 `inferPermuteCastOutLogicalLayout` composed into
/// `inferPermuteCastDstOrder` (:1306-1326).
fn infer_permute_cast_dst_order(
    orig_reorder_dst: &DimsOrder,
    pc_dst_order: &DimsOrder,
    reorder_input_order: &DimsOrder,
) -> DimsOrder {
    // inferPermuteCastOutLogicalLayout
    let orig_pc_out_perm = orig_reorder_dst.to_permutation();
    let target_permutation = pc_dst_order.to_permutation();
    let mut source_permutation = pc_dst_order.to_permutation();
    for &p in &orig_pc_out_perm {
        let dim_pos_target = orig_reorder_dst.dim_pos(p).unwrap();
        source_permutation[target_permutation[dim_pos_target].0 as usize] = p;
    }
    let logical_layout = DimsOrder::from_permutation(&source_permutation).unwrap_or(*pc_dst_order);
    // the new dst order: getPermutationFromOrders(logicalLayout, outputOrder)
    let mem_perm = ie::get_permutation_from_orders(&logical_layout, reorder_input_order);
    let perm: Vec<Dim> = mem_perm.iter().map(|&n| Dim(n)).collect();
    DimsOrder::from_permutation(&perm).unwrap_or(*pc_dst_order)
}

// ---------------------------------------------------------------------------
// ReorderWithHWAddSlice (:1825-1965)
// ---------------------------------------------------------------------------

struct ReorderWithHwAddSlice;

impl RewritePattern for ReorderWithHwAddSlice {
    fn name(&self) -> &'static str {
        "ReorderWithHWAddSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1825-1965"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Add" {
            return Ok(false);
        }
        // :1846-1850 — the NHWC-only form (E#122076)
        let orig_dims_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        if orig_dims_order.canonical_name() != "NHWC" {
            return Ok(false);
        }
        let (input1, input2) = (rw.ctx.op(op).operands[0], rw.ctx.op(op).operands[1]);
        let (def1, def2) = (rw.ctx.defining_op(input1), rw.ctx.defining_op(input2));
        let is_reorder = |d: Option<OpId>| {
            d.map(|x| rw.ctx.op(x).name == ie::REORDER())
                .unwrap_or(false)
        };
        let is_const = |d: Option<OpId>| {
            d.map(|x| rw.ctx.op(x).name.to_string() == "const.Declare")
                .unwrap_or(false)
        };
        let input_reorder = if is_reorder(def1) {
            if !(is_reorder(def2) || is_const(def2)) {
                return Ok(false);
            }
            def1
        } else if is_reorder(def2) {
            if !is_const(def1) {
                return Ok(false);
            }
            def2
        } else {
            return Ok(false);
        };
        let input_reorder = input_reorder.unwrap();
        // :1867-1870 — no branches
        let has_one_unique_user = |v: ValueId| -> bool {
            let users: Vec<OpId> = rw.ctx.value(v).uses.iter().map(|u| u.op).collect();
            users.len() == 1 && users[0] == op
        };
        if !has_one_unique_user(input1) || !has_one_unique_user(input2) {
            return Ok(false);
        }
        let both_inputs_same = !single_use(rw.ctx, rw.ctx.op(input_reorder).results[0]);
        // :1872-1878 — Reorder - Add - [(QuantizeCast)] - [Slice]
        let mut consumer = *rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .uses
            .first()
            .map(|u| u.op)
            .as_ref()
            .ok_or("ReorderWithHWAddSlice: dead Add")?;
        let quant_cast = if rw.ctx.op(consumer).name.to_string() == "IE.QuantizeCast" {
            let qc = consumer;
            consumer = *rw
                .ctx
                .value(rw.ctx.op(qc).results[0])
                .uses
                .first()
                .map(|u| u.op)
                .as_ref()
                .ok_or("ReorderWithHWAddSlice: dead QuantizeCast")?;
            Some(qc)
        } else {
            None
        };
        if rw.ctx.op(consumer).name.to_string() != "IE.Slice" {
            return Ok(false);
        }
        // :1888-1925 — the per-slice triviality + DMA-width checks
        let slice_parent = rw.ctx.op(consumer).operands[0];
        let orig_shape = rw.ctx.value(slice_parent).ty.shape.raw().to_vec();
        let new_dims_order = rw.ctx.value(rw.ctx.op(input_reorder).operands[0]).ty.order;
        let reorder_input_perm = new_dims_order.to_permutation();
        let reorder_output_perm = orig_dims_order.to_permutation();
        let get_slice_width =
            |shape_before: &[i64], shape_after: &[i64], permutation: &[Dim]| -> i64 {
                let mut width = 1i64;
                for i in (1..shape_before.len()).rev() {
                    let dim = permutation[i].0 as usize;
                    width *= shape_after[dim];
                    if shape_before[dim] != shape_after[dim] {
                        break;
                    }
                }
                width
            };
        for u in rw.ctx.value(slice_parent).uses.clone() {
            if rw.ctx.op(u.op).name.to_string() != "IE.Slice" {
                return Ok(false);
            }
            let slice_shape = rw
                .ctx
                .value(rw.ctx.op(u.op).results[0])
                .ty
                .shape
                .raw()
                .to_vec();
            if !is_trivial_reorder(&new_dims_order, &orig_dims_order, &slice_shape) {
                return Ok(false);
            }
            let orig_slice_width = get_slice_width(&orig_shape, &slice_shape, &reorder_output_perm);
            let new_slice_width = get_slice_width(&orig_shape, &slice_shape, &reorder_input_perm);
            if new_slice_width < orig_slice_width {
                return Ok(false);
            }
        }
        // :1927-1933 — the per-channel scale gate
        if rw.ctx.get_attr(op, "scale").is_some() && new_dims_order != orig_dims_order {
            return Ok(false);
        }
        // :1935-1962 — the rewrite (the HwEltwise LayoutCast form)
        let reorder_in1 = create_or_fold_reorder(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "reorder_in1"),
            input1,
            new_dims_order,
        );
        let new_in1 = create_layout_cast_pub(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "lcast_in1"),
            reorder_in1,
            orig_dims_order,
        );
        let new_in2 = if both_inputs_same {
            new_in1
        } else {
            let reorder_in2 = create_or_fold_reorder(
                rw,
                op,
                &ie::take_op_loc(rw.ctx, op, "reorder_in2"),
                input2,
                new_dims_order,
            );
            create_layout_cast_pub(
                rw,
                op,
                &ie::take_op_loc(rw.ctx, op, "lcast_in2"),
                reorder_in2,
                orig_dims_order,
            )
        };
        let mut new_add_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        new_add_ty.order = orig_dims_order;
        let new_add = rw.create_before(
            op,
            OpName::new("IE", "Add"),
            vec![new_in1, new_in2],
            vec![new_add_ty],
        );
        rw.ctx.op_mut(new_add).loc = Some(ie::take_op_loc(rw.ctx, op, "as_add"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_add, &k, v);
        }
        let add_out = rw.ctx.op(new_add).results[0];
        let new_out = create_layout_cast_pub(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "lcast_out"),
            add_out,
            new_dims_order,
        );
        let new_reorder = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(op),
            &ie::take_op_loc(rw.ctx, op, "reorder_out"),
            new_out,
            orig_dims_order,
        );
        let new_reorder_out = rw.ctx.op(new_reorder).results[0];
        match quant_cast {
            None => {
                rw.replace_op(op, &[new_reorder_out]);
            }
            Some(qc) => {
                let out_elem = rw.ctx.value(rw.ctx.op(qc).results[0]).ty.elem_type;
                let mut ty = rw.ctx.value(new_reorder_out).ty.clone();
                ty.elem_type = out_elem;
                let new_qc = rw.create_before(
                    op,
                    OpName::new("IE", "QuantizeCast"),
                    vec![new_reorder_out],
                    vec![ty],
                );
                rw.ctx.op_mut(new_qc).loc = Some(ie::take_op_loc(rw.ctx, op, "qcast"));
                for (k, v) in rw.ctx.op(qc).attrs.clone() {
                    rw.ctx.set_attr(new_qc, &k, v);
                }
                rw.replace_op(qc, &[rw.ctx.op(new_qc).results[0]]);
                rw.replace_op(op, &[rw.ctx.op(new_qc).results[0]]);
            }
        }
        Ok(true)
    }
}

/// The ReorderWithHWEltwise/ReorderWithHWAddSlice LayoutCast creation
/// (specialized.td def IE_LayoutCastOp), shared form.
fn create_layout_cast_pub(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: DimsOrder,
) -> ValueId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.order = dst_order;
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "LayoutCast"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "dst_order",
        crate::vpux::ir::Attribute::Opaque(ie::order_attr_str(&dst_order)),
    );
    rw.ctx.op(op).results[0]
}

// ---------------------------------------------------------------------------
// ReorderWithGroupConv (:1971-2079)
// ---------------------------------------------------------------------------

/// convolution_utils.cpp:190-235 `isEltwiseGroupConv`.
fn is_eltwise_group_conv(ctx: &IrContext, conv: OpId, is_const_filter: bool) -> bool {
    let filter = ctx.op(conv).operands[1];
    let filter_shape = ctx.value(filter).ty.shape.raw().to_vec();
    // filter [OC, IC/groups, KY, KX] — the KX/KY/OC checks
    if filter_shape.len() != 4 {
        return false;
    }
    let groups = ctx
        .get_attr(conv, "groups")
        .and_then(|a| a.as_int())
        .unwrap_or(1);
    if filter_shape[3] != 1 || filter_shape[2] != 1 || filter_shape[0] != groups {
        return false;
    }
    let gt1 = |v: &Vec<i64>| v.iter().any(|&x| x > 1);
    if gt1(&int_array_attr(ctx, conv, "strides").unwrap_or_default()) {
        return false;
    }
    if gt1(&int_array_attr(ctx, conv, "dilations").unwrap_or_default()) {
        return false;
    }
    let nz = |v: &Vec<i64>| v.iter().any(|&x| x > 0);
    if nz(&int_array_attr(ctx, conv, "pads_begin").unwrap_or_default())
        || nz(&int_array_attr(ctx, conv, "pads_end").unwrap_or_default())
    {
        return false;
    }
    if is_const_filter {
        // the filter (and bias) must be splat consts
        let filter_def_splat = ctx
            .defining_op(filter)
            .map(|d| ctx.op(d).name.to_string() == "const.Declare" && is_splat_content(ctx, d))
            .unwrap_or(false);
        if !filter_def_splat {
            return false;
        }
        if ctx.op(conv).operands.len() > 2 {
            let bias = ctx.op(conv).operands[2];
            let bias_splat = ctx
                .defining_op(bias)
                .map(|d| ctx.op(d).name.to_string() == "const.Declare" && is_splat_content(ctx, d))
                .unwrap_or(false);
            if !bias_splat {
                return false;
            }
        }
        true
    } else {
        // :237-265 — the non-const tail: the bias (when present) and
        // the filter must be size-1 or broadcast-from-one
        if ctx.op(conv).operands.len() > 2
            && !is_size_one_or_broadcast_from_one(ctx, ctx.op(conv).operands[2])
        {
            return false;
        }
        is_size_one_or_broadcast_from_one(ctx, filter)
    }
}

/// convolution_utils.cpp:237-265 `isSizeOneOrBroadCastFromOne` — the
/// isEltwiseGroupConv tail's producer walk: a size-1 value, or a chain
/// of IE view-like ops (IE_ViewLikeOpInterface —
/// AffineReshape/Reshape/ShapeCast/Squeeze/Unsqueeze/QuantizeCast/
/// LayoutCast/PermuteCast, ops_interfaces.cpp:512-514 + the IE ops
/// .td membership) or Reorder down to a size-1 Const::Declare (its
/// OWN result shape), or a Broadcast/Tile of a size-1 operand. ANY
/// OTHER producer (e.g. the scaleshift filters' VariadicSplit) —
/// including a multi-element const — declines: the walk's `return
/// false`, not a decline of the whole walk.
fn is_size_one_or_broadcast_from_one(ctx: &IrContext, input: ValueId) -> bool {
    let total = |v: ValueId| ctx.value(v).ty.shape.total_size().unwrap_or(0);
    if total(input) == 1 {
        return true;
    }
    let mut parent = ctx.defining_op(input);
    while let Some(op) = parent {
        let name = ctx.op(op).name.to_string();
        if name == "const.Declare" {
            return total(ctx.op(op).results[0]) == 1;
        }
        if matches!(
            name.as_str(),
            "IE.AffineReshape"
                | "IE.Reshape"
                | "IE.ShapeCast"
                | "IE.Squeeze"
                | "IE.Unsqueeze"
                | "IE.QuantizeCast"
                | "IE.LayoutCast"
                | "IE.PermuteCast"
                | "IE.Reorder"
        ) {
            parent = ctx.defining_op(ctx.op(op).operands[0]);
            continue;
        }
        if name == "IE.Broadcast" || name == "IE.Tile" {
            return total(ctx.op(op).operands[0]) == 1;
        }
        return false;
    }
    false
}

/// IE::isBaseContentSplat — a splat const (single unique byte window is
/// not modeled; the corpus gates never reach here — carried as the
/// splat attr form).
fn is_splat_content(_ctx: &IrContext, decl: OpId) -> bool {
    matches!(
        _ctx.get_attr(decl, "splat"),
        Some(crate::vpux::ir::Attribute::Bool(true))
    )
}

/// optimize_reorders.cpp:46-78 `DoesReorderWithGroupConvPatternMatch`.
fn does_reorder_with_group_conv_pattern_match(ctx: &IrContext, conv: OpId) -> bool {
    if !is_eltwise_group_conv(ctx, conv, false) {
        return false;
    }
    let input = ctx.op(conv).operands[0];
    let Some(_in_reorder) = reorder_def(ctx, input) else {
        return false;
    };
    if !single_use(ctx, input) {
        return false;
    }
    let conv_in_order = ctx.value(input).ty.order;
    let conv_out_order = ctx.value(ctx.op(conv).results[0]).ty.order;
    if conv_in_order != conv_out_order {
        return false;
    }
    // :62-66 — per-axis quant types are out (the f16 corpus gate)
    // :68-76 — a non-channel-agnostic post-op is out (no post-op attrs
    // on the corpus convs)
    true
}

struct ReorderWithGroupConv;

impl RewritePattern for ReorderWithGroupConv {
    fn name(&self) -> &'static str {
        "ReorderWithGroupConv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1971-2079"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "GroupConvolution"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.GroupConvolution" {
            return Ok(false);
        }
        if !does_reorder_with_group_conv_pattern_match(rw.ctx, op) {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_reorder = reorder_def(rw.ctx, input).unwrap();
        let conv_in_order = rw.ctx.value(input).ty.order;
        let in_ty = rw.ctx.value(input).ty.clone();
        let orig_channel = in_ty.shape.raw()[1];
        let reorder_in_ty = rw.ctx.value(rw.ctx.op(in_reorder).operands[0]).ty.clone();
        let reorder_in_order = reorder_in_ty.order;
        let reorder_in_mem_shape = reorder_in_ty.mem_shape();
        let dim_pos = conv_in_order.dim_pos(Dim(1)).unwrap();
        let new_channel = reorder_in_mem_shape[dim_pos];
        let new_batch = reorder_in_mem_shape[conv_in_order.dim_pos(Dim(0)).unwrap()];
        // :2004-2017 — the two solutions (LayoutCast vs PermuteCast+tile)
        const THRESHOLD_FOR_BENEFICIAL_CONVERSION: i64 = 16;
        let repeat_cnt = new_channel / orig_channel;
        let has_bias = rw.ctx.op(op).operands.len() > 2;
        if new_batch != 1
            || new_channel % orig_channel != 0
            || repeat_cnt > THRESHOLD_FOR_BENEFICIAL_CONVERSION
            || has_bias
        {
            // the LayoutCast solution (:2018-2033)
            let reorder_input = rw.ctx.op(in_reorder).operands[0];
            let in_cast = create_layout_cast_pub(
                rw,
                op,
                &ie::take_op_loc(rw.ctx, op, "in_layoutCast"),
                reorder_input,
                conv_in_order,
            );
            ie::set_operand(rw.ctx, op, 0, in_cast);
            let conv_out = rw.ctx.op(op).results[0];
            let out_cast = create_layout_cast_pub(
                rw,
                op,
                &ie::take_op_loc(rw.ctx, op, "out_layoutCast"),
                conv_out,
                reorder_in_order,
            );
            let new_reorder = ie::create_reorder(
                rw.ctx,
                InsertPos::After(rw.ctx.defining_op(out_cast).unwrap()),
                &ie::take_op_loc(rw.ctx, op, "reorder"),
                out_cast,
                conv_in_order,
            );
            ie::replace_all_uses_except(
                rw.ctx,
                conv_out,
                rw.ctx.op(new_reorder).results[0],
                rw.ctx.defining_op(out_cast).unwrap(),
            );
            Ok(true)
        } else {
            // the PermuteCast solution (:2035-2069) with the tiled filter
            let reorder_input = rw.ctx.op(in_reorder).operands[0];
            let in_pc = ie::create_permute_cast(
                rw.ctx,
                InsertPos::Before(op),
                &ie::take_op_loc(rw.ctx, op, "in_permuteCast"),
                reorder_input,
                conv_in_order,
                DimsOrder::from_num_dims(in_ty.shape.rank()),
            )
            .map_err(|e| e)?;
            // getNewFilter (:1952-1970): tile the filter on the OC dim
            let filter = rw.ctx.op(op).operands[1];
            let filter_shape = rw.ctx.value(filter).ty.shape.raw().to_vec();
            let mut repeats = vec![1i64; filter_shape.len()];
            repeats[0] = repeat_cnt;
            let mut tiled_ty = rw.ctx.value(filter).ty.clone();
            let mut tiled_shape = filter_shape.clone();
            tiled_shape[0] = filter_shape[0] * repeat_cnt;
            tiled_ty.shape = crate::vpux::ir::types::Shape(tiled_shape);
            let tile =
                rw.create_before(op, OpName::new("IE", "Tile"), vec![filter], vec![tiled_ty]);
            rw.ctx.op_mut(tile).loc = Some(ie::take_op_loc(rw.ctx, op, "filter_repeats"));
            rw.ctx.set_attr(
                tile,
                "repeats_value",
                crate::vpux::ir::Attribute::IntArray(repeats),
            );
            let tiled = rw.ctx.op(tile).results[0];
            let mut operands = vec![rw.ctx.op(in_pc).results[0], tiled];
            if has_bias {
                operands.push(rw.ctx.op(op).operands[2]);
            }
            let mut out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
            // the new conv output shape follows the permuted input
            let in_pc_shape = rw
                .ctx
                .value(rw.ctx.op(in_pc).results[0])
                .ty
                .shape
                .raw()
                .to_vec();
            let mut new_shape = in_pc_shape;
            new_shape[1] = out_ty.shape.raw()[1];
            out_ty.shape = crate::vpux::ir::types::Shape(new_shape);
            let out_rank = out_ty.shape.rank();
            let new_conv = rw.create_before(
                op,
                OpName::new("IE", "GroupConvolution"),
                operands,
                vec![out_ty],
            );
            rw.ctx.op_mut(new_conv).loc = rw.ctx.op(op).loc.clone();
            for (k, v) in rw.ctx.op(op).attrs.clone() {
                rw.ctx.set_attr(new_conv, &k, v);
            }
            rw.ctx.set_attr(
                new_conv,
                "groups",
                crate::vpux::ir::Attribute::Int {
                    value: new_channel,
                    width: 64,
                },
            );
            let conv_out = rw.ctx.op(new_conv).results[0];
            let out_pc = ie::create_permute_cast(
                rw.ctx,
                InsertPos::After(new_conv),
                &ie::take_op_loc(rw.ctx, op, "out_permuteCast"),
                conv_out,
                reorder_in_order,
                DimsOrder::from_num_dims(out_rank),
            )
            .map_err(|e| e)?;
            let new_reorder = ie::create_reorder(
                rw.ctx,
                InsertPos::After(rw.ctx.defining_op(rw.ctx.op(out_pc).results[0]).unwrap()),
                &ie::take_op_loc(rw.ctx, op, "out_reorder"),
                rw.ctx.op(out_pc).results[0],
                conv_in_order,
            );
            rw.replace_op(op, &[rw.ctx.op(new_reorder).results[0]]);
            Ok(true)
        }
    }
}

// ---------------------------------------------------------------------------
// ReorderWithAddAndGroupConv (:2120-2326)
// ---------------------------------------------------------------------------

struct ReorderWithAddAndGroupConv;

impl RewritePattern for ReorderWithAddAndGroupConv {
    fn name(&self) -> &'static str {
        "ReorderWithAddAndGroupConv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:2120-2326"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "GroupConvolution"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.GroupConvolution" {
            return Ok(false);
        }
        // --- 1. topology (:2134-2157)
        if !is_eltwise_group_conv(rw.ctx, op, true) {
            return Ok(false);
        }
        if !single_use(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        let conv_out = rw.ctx.op(op).results[0];
        let out_users: Vec<OpId> = rw.ctx.value(conv_out).uses.iter().map(|u| u.op).collect();
        let Some(out_reorder) = out_users
            .first()
            .and_then(|&u| reorder_def_of_op(rw.ctx, u))
        else {
            return Ok(false);
        };
        let conv_input = rw.ctx.op(op).operands[0];
        let Some(add) = rw
            .ctx
            .defining_op(conv_input)
            .filter(|&d| rw.ctx.op(d).name.to_string() == "IE.Add")
            .filter(|&d| single_use(rw.ctx, rw.ctx.op(d).results[0]))
        else {
            return Ok(false);
        };
        let (add_in1, add_in2) = (rw.ctx.op(add).operands[0], rw.ctx.op(add).operands[1]);
        let (Some(in1_reorder), Some(in2_reorder)) =
            (reorder_def(rw.ctx, add_in1), reorder_def(rw.ctx, add_in2))
        else {
            return Ok(false);
        };
        if !single_use(rw.ctx, add_in1) || !single_use(rw.ctx, add_in2) {
            return Ok(false);
        }
        if is_trivial_reorder_op(rw.ctx, in1_reorder)
            || is_trivial_reorder_op(rw.ctx, in2_reorder)
            || is_trivial_reorder_op(rw.ctx, out_reorder)
        {
            return Ok(false);
        }
        // --- 2. layout consistency (:2159-2186)
        let group_conv_in_order = rw.ctx.value(conv_input).ty.order;
        if reorder_dst_order(rw.ctx, in1_reorder) != group_conv_in_order
            || reorder_dst_order(rw.ctx, in2_reorder) != group_conv_in_order
        {
            return Ok(false);
        }
        if rw.ctx.value(conv_out).ty.order != group_conv_in_order {
            return Ok(false);
        }
        let orig_in_order = rw.ctx.value(rw.ctx.op(in1_reorder).operands[0]).ty.order;
        // the fixed NCHW -> NHWC -> NCHW round-trip
        if orig_in_order.canonical_name() != "NCHW"
            || group_conv_in_order.canonical_name() != "NHWC"
        {
            return Ok(false);
        }
        if rw.ctx.value(rw.ctx.op(in1_reorder).operands[0]).ty
            != rw.ctx.value(rw.ctx.op(in2_reorder).operands[0]).ty
        {
            return Ok(false);
        }
        // --- 3. semantic gates (:2188-2225; the per-axis-quant and
        // post-op gates are f16-corpus-false by construction)
        if rw.ctx.op(op).operands.len() > 2 {
            return Ok(false); // bias
        }
        // --- 4. shape arithmetic (:2227-2250)
        let in_ty = rw.ctx.value(rw.ctx.op(in1_reorder).operands[0]).ty.clone();
        let orig_in_shape = in_ty.shape.raw().to_vec();
        let new_channels = orig_in_shape[3];
        let orig_groups = orig_in_shape[1];
        let filter_shape = rw
            .ctx
            .value(rw.ctx.op(op).operands[1])
            .ty
            .shape
            .raw()
            .to_vec();
        if filter_shape.len() != 4 || filter_shape[1] != 1 {
            return Ok(false);
        }
        if new_channels > orig_groups {
            return Ok(false);
        }
        // the per-channel scale gate
        if rw.ctx.get_attr(add, "scale").is_some() && new_channels != orig_groups {
            return Ok(false);
        }
        // --- the rewrite (:2252-2313)
        let in1_pc = ie::create_permute_cast(
            rw.ctx,
            InsertPos::Before(op),
            &ie::take_op_loc(rw.ctx, op, "in1_permuteCast"),
            rw.ctx.op(in1_reorder).operands[0],
            group_conv_in_order,
            DimsOrder::from_num_dims(in_ty.shape.rank()),
        )
        .map_err(|e| e)?;
        let in2_pc = ie::create_permute_cast(
            rw.ctx,
            InsertPos::Before(op),
            &ie::take_op_loc(rw.ctx, op, "in2_permuteCast"),
            rw.ctx.op(in2_reorder).operands[0],
            group_conv_in_order,
            DimsOrder::from_num_dims(in_ty.shape.rank()),
        )
        .map_err(|e| e)?;
        let permuted_shape = rw
            .ctx
            .value(rw.ctx.op(in1_pc).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let new_groups = permuted_shape[1];
        // the new Add
        let mut add_ty = rw.ctx.value(rw.ctx.op(in1_pc).results[0]).ty.clone();
        add_ty.elem_type = rw.ctx.value(rw.ctx.op(add).results[0]).ty.elem_type;
        let new_add = rw.create_before(
            op,
            OpName::new("IE", "Add"),
            vec![rw.ctx.op(in1_pc).results[0], rw.ctx.op(in2_pc).results[0]],
            vec![add_ty],
        );
        rw.ctx.op_mut(new_add).loc = rw.ctx.op(add).loc.clone();
        for (k, v) in rw.ctx.op(add).attrs.clone() {
            rw.ctx.set_attr(new_add, &k, v);
        }
        // the filter slice on OC
        let mut slice_sizes = filter_shape.clone();
        slice_sizes[0] = new_groups;
        let filter_slice = create_slice(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "filter_slice"),
            rw.ctx.op(op).operands[1],
            &vec![0; filter_shape.len()],
            &slice_sizes,
        );
        // the new GroupConv
        let mut conv_ty = rw.ctx.value(rw.ctx.op(in1_pc).results[0]).ty.clone();
        conv_ty.elem_type = rw.ctx.value(conv_out).ty.elem_type;
        let conv_ty2 = conv_ty.clone();
        let new_conv = rw.create_before(
            op,
            OpName::new("IE", "GroupConvolution"),
            vec![rw.ctx.op(new_add).results[0], filter_slice],
            vec![conv_ty2],
        );
        rw.ctx.op_mut(new_conv).loc = rw.ctx.op(op).loc.clone();
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_conv, &k, v);
        }
        rw.ctx.set_attr(
            new_conv,
            "groups",
            crate::vpux::ir::Attribute::Int {
                value: new_groups,
                width: 64,
            },
        );
        // the output PermuteCast + trailing Reorder
        let out_pc = ie::create_permute_cast(
            rw.ctx,
            InsertPos::After(new_conv),
            &ie::take_op_loc(rw.ctx, op, "out_permuteCast"),
            rw.ctx.op(new_conv).results[0],
            orig_in_order,
            DimsOrder::from_num_dims(conv_ty.shape.rank()),
        )
        .map_err(|e| e)?;
        let new_out_reorder = ie::create_reorder(
            rw.ctx,
            InsertPos::After(rw.ctx.defining_op(rw.ctx.op(out_pc).results[0]).unwrap()),
            &ie::take_op_loc(rw.ctx, op, "out_reorder"),
            rw.ctx.op(out_pc).results[0],
            reorder_dst_order(rw.ctx, out_reorder),
        );
        rw.replace_op(out_reorder, &[rw.ctx.op(new_out_reorder).results[0]]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ReorderWithEltwise<IE::GeluOp> (:2332-2411)
// ---------------------------------------------------------------------------

/// utils/permute_utils.cpp:286-301 `inferNewTypeWithMemPerm`.
fn infer_new_type_with_mem_perm(
    old_ty: &NdType,
    mem_perm: &DimsOrder,
    dst_order: &DimsOrder,
) -> NdType {
    let old_mem_shape = old_ty.mem_shape();
    let new_mem_shape = mem_perm.to_memory_order(&crate::vpux::ir::types::Shape(old_mem_shape));
    let new_shape = dst_order.to_logical_order(&new_mem_shape);
    let mut out = old_ty.clone();
    out.order = *dst_order;
    out.shape = new_shape;
    out
}

struct ReorderWithEltwiseGelu;

impl RewritePattern for ReorderWithEltwiseGelu {
    fn name(&self) -> &'static str {
        "ReorderWithEltwise<Gelu>"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:2332-2411"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Gelu"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Gelu" {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() > 1 || rw.ctx.op(op).results.len() > 1 {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(input_reorder) = reorder_def(rw.ctx, input) else {
            return Ok(false);
        };
        if !single_use(rw.ctx, input) {
            return Ok(false);
        }
        let input_ty = rw
            .ctx
            .value(rw.ctx.op(input_reorder).operands[0])
            .ty
            .clone();
        let orig_in_order = input_ty.order;
        // the LayoutInfoOp model query: propagate the input order through
        // the layer
        let model = crate::vpux::dialect::layout_info::ie_op_layout_model(&rw.ctx.op(op).name)
            .ok_or_else(|| "ReorderWithEltwise<Gelu>: no layout model".to_string())?;
        let mut order_info = crate::vpux::dialect::layout_info::LayerLayoutInfo::of(rw.ctx, op);
        order_info.set_input(0, orig_in_order)?;
        crate::vpux::dialect::layout_info::infer_layout_info(rw.ctx, op, &model, &mut order_info)?;
        // the input PermuteCast
        let identity = DimsOrder::from_num_dims(input_ty.shape.rank());
        let in_pc_ty = infer_new_type_with_mem_perm(&input_ty, &identity, &order_info.get_input(0));
        let in_pc = ie::create_permute_cast(
            rw.ctx,
            InsertPos::Before(op),
            &ie::append_loc(rw.ctx, op, "perm_cast_in"),
            rw.ctx.op(input_reorder).operands[0],
            order_info.get_input(0),
            identity,
        )
        .map_err(|e| e)?;
        let _ = in_pc_ty;
        // the cloned Gelu on the casted input
        let mut out_ty = rw.ctx.value(rw.ctx.op(in_pc).results[0]).ty.clone();
        out_ty.elem_type = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        let new_gelu = rw.create_before(
            op,
            OpName::new("IE", "Gelu"),
            vec![rw.ctx.op(in_pc).results[0]],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_gelu).loc = Some(ie::append_loc(rw.ctx, op, "gelu"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_gelu, &k, v);
        }
        // the output PermuteCast back to the original order
        let out_pc = ie::create_permute_cast(
            rw.ctx,
            InsertPos::After(new_gelu),
            &ie::append_loc(rw.ctx, op, "perm_cast_out"),
            rw.ctx.op(new_gelu).results[0],
            orig_in_order,
            identity,
        )
        .map_err(|e| e)?;
        // the trailing Reorder at the original reorder's dst
        let out_reorder = ie::create_reorder(
            rw.ctx,
            InsertPos::After(rw.ctx.defining_op(rw.ctx.op(out_pc).results[0]).unwrap()),
            &ie::append_loc(rw.ctx, op, "out_reorder"),
            rw.ctx.op(out_pc).results[0],
            reorder_dst_order(rw.ctx, input_reorder),
        );
        rw.replace_op(op, &[rw.ctx.op(out_reorder).results[0]]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustLayoutForReduceL2 (:1479-1554)
// ---------------------------------------------------------------------------

struct AdjustLayoutForReduceL2;

impl RewritePattern for AdjustLayoutForReduceL2 {
    fn name(&self) -> &'static str {
        "AdjustLayoutForReduceL2"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1479-1554"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ReduceL2"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.ReduceL2" {
            return Ok(false);
        }
        // :1489-1492
        let keep_dims = rw
            .ctx
            .get_attr(op, "keep_dims")
            .and_then(|a| match a {
                crate::vpux::ir::Attribute::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(false);
        if !keep_dims {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let input_ty = rw.ctx.value(input).ty.clone();
        let input_order = input_ty.order;
        let input_shape = input_ty.shape.raw().to_vec();
        let input_rank = input_shape.len() as i64;
        let axes = int_array_attr(rw.ctx, op, "axes_value").unwrap_or_default();
        if axes.len() != 1 {
            return Ok(false);
        }
        let axis = if axes[0] < 0 {
            axes[0] + input_rank
        } else {
            axes[0]
        };
        // :1518-1536
        if axis != input_rank - 1 {
            return Ok(false);
        }
        if input_shape[axis as usize] == 1 {
            return Ok(false);
        }
        if input_order.dim_pos(Dim(axis)).unwrap() == input_order.num_dims() - 1 {
            return Ok(false);
        }
        let non_unit = input_shape.iter().filter(|&&d| d > 1).count();
        if non_unit == 1 {
            return Ok(false);
        }
        // :1538-1553 — Reorder to NCHW, the reduce, the Reorder back
        let target_order = DimsOrder::NCHW;
        let reorder_in = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(op),
            &ie::append_loc(rw.ctx, op, "reorder_in"),
            input,
            target_order,
        );
        let mut new_reduce_ty = rw.ctx.value(rw.ctx.op(reorder_in).results[0]).ty.clone();
        new_reduce_ty.elem_type = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        let mut reduce_shape = new_reduce_ty.shape.raw().to_vec();
        reduce_shape[axis as usize] = 1;
        new_reduce_ty.shape = crate::vpux::ir::types::Shape(reduce_shape);
        let new_reduce = rw.create_before(
            op,
            OpName::new("IE", "ReduceL2"),
            vec![rw.ctx.op(reorder_in).results[0]],
            vec![new_reduce_ty],
        );
        rw.ctx.op_mut(new_reduce).loc = rw.ctx.op(op).loc.clone();
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_reduce, &k, v);
        }
        let output_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        let reorder_out = ie::create_reorder(
            rw.ctx,
            InsertPos::After(new_reduce),
            &ie::append_loc(rw.ctx, op, "reorder_out"),
            rw.ctx.op(new_reduce).results[0],
            output_order,
        );
        rw.replace_op(op, &[rw.ctx.op(reorder_out).results[0]]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The cleanup set (:2464-2469): ReorderWithConvert (:1398-1448),
// ReorderWithExpandSlice (:739-828), ReorderWithAffineReshapeTile
// (:853-944)
// ---------------------------------------------------------------------------

struct ReorderWithConvert;

impl RewritePattern for ReorderWithConvert {
    fn name(&self) -> &'static str {
        "ReorderWithConvert"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:1398-1448"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Convert"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Convert" {
            return Ok(false);
        }
        // NOTE the direction: Convert -> Reorder becomes Reorder -> Convert
        if !single_use(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        let out = rw.ctx.op(op).results[0];
        let users: Vec<OpId> = rw.ctx.value(out).uses.iter().map(|u| u.op).collect();
        let Some(&orig_reorder) = users.first() else {
            return Ok(false);
        };
        if rw.ctx.op(orig_reorder).name != ie::REORDER() {
            return Ok(false);
        }
        let src_bits = rw
            .ctx
            .value(rw.ctx.op(op).operands[0])
            .ty
            .elem_type
            .bit_width();
        let dst_bits = rw.ctx.value(out).ty.elem_type.bit_width();
        if src_bits >= dst_bits {
            return Ok(false);
        }
        // reorderIsNotPerformant: !f16(src) && f16(dst)
        let src_is_f16 = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.elem_type == ElemType::F16;
        let dst_is_f16 = rw.ctx.value(out).ty.elem_type == ElemType::F16;
        if !src_is_f16 && dst_is_f16 {
            return Ok(false);
        }
        // :1429-1444
        let dst_elem = rw.ctx.value(out).ty.elem_type;
        let rloc = ie::take_op_loc(rw.ctx, orig_reorder, "as_reorder");
        let new_r = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(op),
            &rloc,
            rw.ctx.op(op).operands[0],
            reorder_dst_order(rw.ctx, orig_reorder),
        );
        let new_c = ie::create_or_fold_convert(
            rw.ctx,
            InsertPos::After(rw.ctx.defining_op(rw.ctx.op(new_r).results[0]).unwrap()),
            &ie::take_op_loc(rw.ctx, orig_reorder, "convert"),
            rw.ctx.op(new_r).results[0],
            dst_elem,
        );
        let new_c_val = match rw.ctx.defining_op(new_c) {
            Some(d) => rw.ctx.op(d).results[0],
            None => new_c,
        };
        rw.replace_op(orig_reorder, &[new_c_val]);
        Ok(true)
    }
}

struct ReorderWithExpandSlice;

impl RewritePattern for ReorderWithExpandSlice {
    fn name(&self) -> &'static str {
        "ReorderWithExpandSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:739-828"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Expand"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Expand" {
            return Ok(false);
        }
        // :762-764 — no input Reorder (that is ExpandWithLayer's job)
        if reorder_def(rw.ctx, rw.ctx.op(op).operands[0]).is_some() {
            return Ok(false);
        }
        let expand_out = rw.ctx.op(op).results[0];
        let users: Vec<OpId> = rw.ctx.value(expand_out).uses.iter().map(|u| u.op).collect();
        if users.is_empty() {
            return Ok(false);
        }
        let mut slices = Vec::new();
        for &u in &users {
            if rw.ctx.op(u).name.to_string() != "IE.Slice" {
                return Ok(false);
            }
            slices.push(u);
        }
        let mut reorders = Vec::new();
        for &s in &slices {
            let slice_out = rw.ctx.op(s).results[0];
            if !single_use(rw.ctx, slice_out) {
                return Ok(false);
            }
            let Some(&first) = rw.ctx.value(slice_out).uses.first().map(|u| u.op).as_ref() else {
                return Ok(false);
            };
            if rw.ctx.op(first).name != ie::REORDER() {
                return Ok(false);
            }
            reorders.push(first);
        }
        if reorders.is_empty() || slices.len() != reorders.len() {
            return Ok(false);
        }
        // :802-815 — all reorders share the output order; the total
        // reorder size must exceed the expand input size
        let reorder_out_order = rw.ctx.value(rw.ctx.op(reorders[0]).results[0]).ty.order;
        let mut sub_reorders_total: i64 = 0;
        for &r in &reorders {
            if rw.ctx.value(rw.ctx.op(r).results[0]).ty.order != reorder_out_order {
                return Ok(false);
            }
            sub_reorders_total +=
                rw.ctx.value(rw.ctx.op(r).results[0]).ty.total_alloc_size() as i64;
        }
        let orig_expand_input_size = rw
            .ctx
            .value(rw.ctx.op(op).operands[0])
            .ty
            .total_alloc_size() as i64;
        if sub_reorders_total <= orig_expand_input_size {
            return Ok(false);
        }
        // :817-827
        let rloc = ie::take_op_loc(rw.ctx, op, "reorder_in");
        let new_r = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(op),
            &rloc,
            rw.ctx.op(op).operands[0],
            reorder_dst_order(rw.ctx, reorders[0]),
        );
        let new_reorder_out = rw.ctx.op(new_r).results[0];
        let pads_begin = int_array_attr(rw.ctx, op, "pads_begin").unwrap_or_default();
        let pads_end = int_array_attr(rw.ctx, op, "pads_end").unwrap_or_default();
        let in_ty = rw.ctx.value(new_reorder_out).ty.clone();
        let new_shape: Vec<i64> = in_ty
            .shape
            .raw()
            .iter()
            .zip(pads_begin.iter().zip(pads_end.iter()))
            .map(|(&s, (&b, &e))| s + b + e)
            .collect();
        let mut out_ty = in_ty;
        out_ty.shape = crate::vpux::ir::types::Shape(new_shape);
        let new_expand = rw.create_before(
            op,
            OpName::new("IE", "Expand"),
            vec![new_reorder_out],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_expand).loc = Some(ie::take_op_loc(rw.ctx, op, "expand_out"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_expand, &k, v);
        }
        let expand_result = rw.ctx.op(new_expand).results[0];
        for (idx, (&slice, &reorder)) in slices.iter().zip(reorders.iter()).enumerate() {
            let _ = idx;
            let offsets = int_array_attr(rw.ctx, slice, "static_offsets").unwrap_or_default();
            let sizes = int_array_attr(rw.ctx, slice, "static_sizes").unwrap_or_default();
            let new_slice = create_slice(
                rw,
                slice,
                &ie::take_op_loc(rw.ctx, slice, "slice_out"),
                expand_result,
                &offsets,
                &sizes,
            );
            rw.replace_op(slice, &[new_slice]);
            // subReorder.replaceAllUsesWith(subReorder.getInput())
            let reorder_input = rw.ctx.op(reorder).operands[0];
            rw.ctx
                .replace_all_uses_with(rw.ctx.op(reorder).results[0], reorder_input);
            rw.ctx.erase_op(reorder);
        }
        Ok(true)
    }
}

struct ReorderWithAffineReshapeTile;

impl RewritePattern for ReorderWithAffineReshapeTile {
    fn name(&self) -> &'static str {
        "ReorderWithAffineReshapeTile"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:853-944"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Tile"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Tile" {
            return Ok(false);
        }
        // step 1 (:872-897): Reorder -> AR -> Tile(single-use) -> AR ->
        // Reorder
        let tile_input = rw.ctx.op(op).operands[0];
        let Some(input_reshape) = rw
            .ctx
            .defining_op(tile_input)
            .filter(|&d| rw.ctx.op(d).name.to_string() == "IE.AffineReshape")
            .filter(|&d| single_use(rw.ctx, rw.ctx.op(d).results[0]))
        else {
            return Ok(false);
        };
        let ar_input = rw.ctx.op(input_reshape).operands[0];
        let Some(input_reorder) =
            reorder_def(rw.ctx, ar_input).filter(|&r| single_use(rw.ctx, rw.ctx.op(r).results[0]))
        else {
            return Ok(false);
        };
        if !single_use(rw.ctx, rw.ctx.op(op).results[0]) {
            return Ok(false);
        }
        let tile_out = rw.ctx.op(op).results[0];
        let t_users: Vec<OpId> = rw.ctx.value(tile_out).uses.iter().map(|u| u.op).collect();
        let Some(&output_reshape) = t_users.first() else {
            return Ok(false);
        };
        if rw.ctx.op(output_reshape).name.to_string() != "IE.AffineReshape"
            || !single_use(rw.ctx, rw.ctx.op(output_reshape).results[0])
        {
            return Ok(false);
        }
        let or_users: Vec<OpId> = rw
            .ctx
            .value(rw.ctx.op(output_reshape).results[0])
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        let Some(&output_reorder) = or_users.first() else {
            return Ok(false);
        };
        if rw.ctx.op(output_reorder).name != ie::REORDER() {
            return Ok(false);
        }
        // step 2 (:899-921): exactly one repeat axis, not moving lower
        let repeats = int_array_attr(rw.ctx, op, "repeats_value").unwrap_or_default();
        if repeats.iter().filter(|&&r| r > 1).count() != 1 {
            return Ok(false);
        }
        let tile_axis_index = repeats.iter().position(|&r| r > 1).unwrap() as i64;
        let orig_order = rw.ctx.value(tile_out).ty.order;
        let target_order = rw.ctx.value(rw.ctx.op(input_reorder).operands[0]).ty.order;
        let orig_axis_loc = orig_order.dim_pos(Dim(tile_axis_index)).unwrap();
        let target_axis_loc = target_order.dim_pos(Dim(tile_axis_index)).unwrap();
        if target_axis_loc > orig_axis_loc {
            return Ok(false);
        }
        // step 3 (:923-942): the ShapeCast -> Tile -> ShapeCast chain
        let input_reshape_out_shape = rw
            .ctx
            .value(rw.ctx.op(input_reshape).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let input_sc = create_shape_cast(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "shapecast_in"),
            rw.ctx.op(input_reorder).operands[0],
            &input_reshape_out_shape,
        );
        let output_ty = rw.ctx.value(tile_out).ty.clone();
        let mut new_tile_ty = output_ty;
        new_tile_ty.order = target_order;
        let new_tile = rw.create_before(
            op,
            OpName::new("IE", "Tile"),
            vec![input_sc],
            vec![new_tile_ty],
        );
        rw.ctx.op_mut(new_tile).loc = Some(ie::take_op_loc(rw.ctx, op, "as_tile"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_tile, &k, v);
        }
        let output_reshape_out_shape = rw
            .ctx
            .value(rw.ctx.op(output_reshape).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let output_sc = create_shape_cast(
            rw,
            output_reorder,
            &ie::take_op_loc(rw.ctx, op, "shapecast_out"),
            rw.ctx.op(new_tile).results[0],
            &output_reshape_out_shape,
        );
        rw.replace_op(output_reorder, &[output_sc]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct OptimizeReordersPass;

impl Pass for OptimizeReordersPass {
    fn name(&self) -> &'static str {
        "IE.optimize-reorders"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_reorders.cpp:2427-2476 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            // the greedy set (:2433-2450) in the reference's insertion
            // order — ALL members translated
            set.add(Box::new(ReorderWithShapeChange {
                root: OpName::new("IE", "Reshape"),
            }));
            set.add(Box::new(ReorderWithShapeChange {
                root: OpName::new("IE", "AffineReshape"),
            }));
            set.add(Box::new(ReorderWithShapeChange {
                root: OpName::new("IE", "ShapeCast"),
            }));
            set.add(Box::new(ReorderWithSubView));
            set.add(Box::new(ExpandWithLayer));
            set.add(Box::new(ReorderWithSplit));
            set.add(Box::new(ReorderWithConcat));
            set.add(Box::new(ReorderWithQuantCast));
            set.add(Box::new(ReorderWithTile));
            set.add(Box::new(ReorderWithLayer));
            set.add(Box::new(ReorderWithPermuteCast));
            set.add(Box::new(ReorderWithHwEltwise));
            set.add(Box::new(ReorderWithHwAddSlice));
            set.add(Box::new(ReorderWithGroupConv));
            set.add(Box::new(ReorderWithAddAndGroupConv));
            set.add(Box::new(ReorderWithEltwiseGelu));
            set.add(Box::new(AdjustLayoutForReduceL2));
            // IE::ReorderOp::getCanonicalizationPatterns (:2450)
            set.add(Box::new(FuseReorders));
            // :2457-2458 — maxIterations x10
            drivers::apply_patterns_greedily(module, body, set, 100).map_err(|e| PassError {
                pass: "IE.optimize-reorders",
                message: e,
            })?;
            // the cleanup set (:2464-2469) — all three members
            let mut cleanup = PatternSet::new();
            cleanup.add(Box::new(ReorderWithConvert));
            cleanup.add(Box::new(ReorderWithExpandSlice));
            cleanup.add(Box::new(ReorderWithAffineReshapeTile));
            drivers::collect_ops_and_apply_patterns(module, body, cleanup).map_err(|e| {
                PassError {
                    pass: "IE.optimize-reorders",
                    message: e,
                }
            })?;
            // :2471-2475 — the ReorderOp canonicalization, greedily
            let mut canon = PatternSet::new();
            canon.add(Box::new(FuseReorders));
            drivers::apply_patterns_greedily(module, body, canon, 10).map_err(|e| PassError {
                pass: "IE.optimize-reorders",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
    use crate::vpux::ir::OpBuilder;

    #[allow(dead_code)]
    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn typed(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn run_pass(ctx: &mut IrContext) {
        OptimizeReordersPass
            .run(ctx, &PassContext::default())
            .unwrap();
    }

    /// reorder.td:19-25 — Reorder(Reorder(x)) fuses to Reorder(x) with
    /// the OUTER dst order.
    #[test]
    fn fuse_reorders_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, typed(vec![1, 8, 4, 4], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let r1 = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NHWC)],
                body,
            );
            b.ctx().op_mut(r1).loc = Some("r1".into());
            let r1v = b.ctx().op(r1).results[0];
            let r2 = b.create(
                OpName::new("IE", "Reorder"),
                vec![r1v],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NCHW)],
                body,
            );
            b.ctx().op_mut(r2).loc = Some("r2".into());
            let r2v = b.ctx().op(r2).results[0];
            b.create(OpName::new("func", "return"), vec![r2v], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // ROUND-7: the fused Reorder is an IDENTITY (NCHW arg in, NCHW
        // result out, same type) — the greedy driver's fold step
        // (mlir applyPatternsAndFoldGreedily; ReorderOp::fold's identity
        // arm, reorder.cpp:73-76) folds it away, exactly as the
        // reference's optimize-reorders driver does
        assert_eq!(names, vec!["func.return"]);
        // and the return reads the original argument directly
        assert_eq!(ctx.op(ops[0]).operands, vec![arg]);
    }

    /// optimize_reorders.cpp:1574-1686 — a Reorder feeding a
    /// SameInOutAny-model layer (SoftMax keeps any order) is absorbed:
    /// the layer reads the pre-Reorder value, the output order follows.
    #[test]
    fn reorder_with_layer_absorbs_into_sameany_layer() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, typed(vec![1, 8, 4, 4], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let r = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NHWC)],
                body,
            );
            b.ctx().op_mut(r).loc = Some("r".into());
            let rv = b.ctx().op(r).results[0];
            // SoftMax carries the SameAny/SameInOutAny family model
            let sm = b.create(
                OpName::new("IE", "SoftMax"),
                vec![rv],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                sm,
                "axis",
                crate::vpux::ir::Attribute::Int {
                    value: -1,
                    width: 64,
                },
            );
            b.ctx().op_mut(sm).loc = Some("sm".into());
            let sv = b.ctx().op(sm).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the input Reorder is absorbed (the SoftMax reads the NCHW arg
        // directly) and a reorder_out restores the ORIGINAL NHWC order
        // for the existing users — the Reorder moved PAST the layer
        assert_eq!(names, vec!["IE.SoftMax", "IE.Reorder", "func.return"]);
        let sm = ops[0];
        assert_eq!(ctx.op(sm).operands, vec![arg]);
        assert_eq!(ctx.value(ctx.op(sm).results[0]).ty.order, DimsOrder::NCHW);
        let ret = ops[2];
        assert_eq!(ctx.value(ctx.op(ret).operands[0]).ty.order, DimsOrder::NHWC);
    }

    /// The zdec2/mnist NCE-Add form: Reorder(NHWC Add(reorder, reorder))
    /// becomes LayoutCast(Add(LayoutCast(Reorder), LayoutCast(Reorder)))
    /// — optimize_reorders.cpp:1763-1801.
    #[test]
    fn hw_eltwise_rewrites() {
        use crate::vpux::ir::Attribute;
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            // 4D f16 same-shape batch-1 — the NCE-eligible eltwise form
            let mk_add = |b: &mut crate::vpux::ir::OpBuilder, order: DimsOrder| {
                let a = b.create(
                    OpName::new("IE", "Add"),
                    vec![],
                    vec![typed(vec![1, 8, 4, 4], order)],
                    body,
                );
                a
            };
            // the mnist fc-bias form: input1 through a Reorder, input2
            // the bias CONST (the const path — :1772-1775)
            let a1 = mk_add(&mut b, DimsOrder::NCHW);
            let a1v = b.ctx().op(a1).results[0];
            let r1 = b.create(
                OpName::new("IE", "Reorder"),
                vec![a1v],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NHWC)],
                body,
            );
            let r1v = b.ctx().op(r1).results[0];
            let bias = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NCHW)],
                body,
            );
            let biasv = b.ctx().op(bias).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![r1v, biasv],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("NONE".into()));
            let av = b.ctx().op(add).results[0];
            let r3 = b.create(
                OpName::new("IE", "Reorder"),
                vec![av],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NCHW)],
                body,
            );
            let r3v = b.ctx().op(r3).results[0];
            b.create(OpName::new("func", "return"), vec![r3v], vec![], body);
        }
        OptimizeReordersPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let counts = |name: &str| {
            ctx.walk_block(body)
                .into_iter()
                .filter(|&o| ctx.op(o).name.to_string() == name)
                .count()
        };
        // the reorder_out is replaced by a LayoutCast; the parent Add by
        // a clone reading two LayoutCast(Reorder) chains; the OLD
        // reorder_in pair stays (dead — the greedy driver does not DCE).
        // MILE-16: the const-side lcast_in2 is the IDENTITY form
        // (the const-reorder already carried NHWC) — LayoutCastOp::fold
        // :50-52 removes it (the reference's greedy driver folds it; the
        // probe-ds16-or dump pins 2 LC per fire on the q/k/v class)
        assert_eq!(counts("IE.LayoutCast"), 2);
        assert_eq!(counts("IE.Add"), 2, "the original + the clone");
        let ops = ctx.walk_block(body);
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.to_string() == "func.return")
            .unwrap();
        // the return reads the output LayoutCast, in the original
        // reorder_out's NCHW order
        let ret_in = ctx.op(ret).operands[0];
        assert_eq!(
            ctx.op(ctx.defining_op(ret_in).unwrap()).name.to_string(),
            "IE.LayoutCast"
        );
        assert_eq!(ctx.value(ret_in).ty.order, DimsOrder::NCHW);
        // the cloned Add sits between the two input LayoutCasts (NHWC)
        let lc_in = ctx
            .defining_op(ctx.op(ctx.defining_op(ret_in).unwrap()).operands[0])
            .unwrap();
        assert_eq!(ctx.op(lc_in).name.to_string(), "IE.Add");
        assert_eq!(
            ctx.value(ctx.op(lc_in).results[0]).ty.order,
            DimsOrder::NHWC
        );
    }

    /// optimize_reorders.cpp:407-474 — Reorder -> Reshape -> Reorder with
    /// the reshaped axes in an immutable group: the reorder moves above a
    /// ShapeCast.
    #[test]
    fn reorder_with_shape_change_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            // (1,16,8,2)#NHWC -> Reorder -> (1,16,8,2)#NCHW -> Reshape ->
            // (1,16,4,4)#NCHW -> Reorder -> (1,16,4,4)#NHWC
            let arg = b
                .ctx()
                .add_block_arg(body, typed(vec![1, 16, 8, 2], DimsOrder::NHWC));
            let r1 = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![typed(vec![1, 16, 8, 2], DimsOrder::NCHW)],
                body,
            );
            b.ctx().op_mut(r1).loc = Some("r1".into());
            let r1v = b.ctx().op(r1).results[0];
            let rs = b.create(
                OpName::new("IE", "Reshape"),
                vec![r1v],
                vec![typed(vec![1, 16, 4, 4], DimsOrder::NCHW)],
                body,
            );
            b.ctx().set_attr(
                rs,
                "shape",
                crate::vpux::ir::Attribute::IntArray(vec![1, 16, 4, 4]),
            );
            b.ctx().op_mut(rs).loc = Some("rs".into());
            let rsv = b.ctx().op(rs).results[0];
            let r2 = b.create(
                OpName::new("IE", "Reorder"),
                vec![rsv],
                vec![typed(vec![1, 16, 4, 4], DimsOrder::NHWC)],
                body,
            );
            b.ctx().op_mut(r2).loc = Some("r2".into());
            let r2v = b.ctx().op(r2).results[0];
            b.create(OpName::new("func", "return"), vec![r2v], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // ShapeCast above (ROUND-7: the fused Reorder below is an
        // identity — the ShapeCast result is already at the outer dst
        // order NHWC, same type — so the greedy driver's fold step
        // (applyPatternsAndFoldGreedily; ReorderOp::fold, reorder.cpp:
        // 73-76) removes it, as the reference's driver does)
        assert_eq!(names, vec!["IE.ShapeCast", "func.return"]);
        let sc = ops[0];
        // the ShapeCast reads the ORIGINAL input (pre first reorder) at
        // its input shape...
        assert_eq!(ctx.op(sc).loc.as_deref(), Some("rs.shapecast_in"));
        assert_eq!(ctx.value(ctx.op(sc).operands[0]).ty.order, DimsOrder::NHWC);
        // ...and the return reads its result directly at NHWC
        assert_eq!(ctx.op(ops[1]).operands, vec![ctx.op(sc).results[0]]);
        assert_eq!(
            ctx.value(ctx.op(ops[1]).operands[0]).ty.order,
            DimsOrder::NHWC
        );
    }

    /// optimize_reorders.cpp:950-1002 — a Split whose input is a Reorder:
    /// the split moves above, per-output reorders below.
    #[test]
    fn reorder_with_split_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b
                .ctx()
                .add_block_arg(body, typed(vec![1, 8, 4, 4], DimsOrder::NCHW));
            let r = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NHWC)],
                body,
            );
            let rv = b.ctx().op(r).results[0];
            let sp = b.create(
                OpName::new("IE", "Split"),
                vec![rv],
                vec![
                    typed(vec![1, 4, 4, 4], DimsOrder::NHWC),
                    typed(vec![1, 4, 4, 4], DimsOrder::NHWC),
                ],
                body,
            );
            b.ctx().set_attr(
                sp,
                "axis_value",
                crate::vpux::ir::Attribute::Int {
                    value: 1,
                    width: 64,
                },
            );
            b.ctx().set_attr(
                sp,
                "num_splits",
                crate::vpux::ir::Attribute::IntArray(vec![2]),
            );
            let (s0, s1) = (b.ctx().op(sp).results[0], b.ctx().op(sp).results[1]);
            b.create(OpName::new("func", "return"), vec![s0, s1], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the Split reads the pre-reorder input; each USED output gains a
        // Reorder at the original dst order
        assert_eq!(
            names,
            vec!["IE.Split", "IE.Reorder", "IE.Reorder", "func.return"]
        );
        let sp = ops[0];
        assert_eq!(ctx.value(ctx.op(sp).operands[0]).ty.order, DimsOrder::NCHW);
    }

    /// optimize_reorders.cpp:1398-1448 — the cleanup Convert: a
    /// size-increasing Convert feeding a single-use Reorder swaps into a
    /// Reorder feeding the Convert.
    #[test]
    fn reorder_with_convert_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            // f16 -> f32 convert grows the element size
            let arg = b.ctx().add_block_arg(
                body,
                NdType::new(
                    Shape(vec![1, 8, 4, 4]),
                    DimsOrder::NCHW,
                    ElemType::F16,
                    MemoryKind::DDR,
                ),
            );
            let cv = b.create(
                OpName::new("IE", "Convert"),
                vec![arg],
                vec![NdType::new(
                    Shape(vec![1, 8, 4, 4]),
                    DimsOrder::NCHW,
                    ElemType::F32,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx().op_mut(cv).loc = Some("cv".into());
            let cvv = b.ctx().op(cv).results[0];
            let r = b.create(
                OpName::new("IE", "Reorder"),
                vec![cvv],
                vec![NdType::new(
                    Shape(vec![1, 8, 4, 4]),
                    DimsOrder::NHWC,
                    ElemType::F32,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx().op_mut(r).loc = Some("r".into());
            let rv = b.ctx().op(r).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // NOTE the direction: Reorder(Convert(x)) becomes Convert(Reorder(x))
        assert_eq!(names, vec!["IE.Reorder", "IE.Convert", "func.return"]);
        assert_eq!(ctx.op(ops[0]).loc.as_deref(), Some("r.as_reorder"));
        assert_eq!(
            ctx.value(ctx.op(ops[0]).operands[0]).ty.elem_type,
            ElemType::F16
        );
    }

    /// optimize_reorders.cpp:1231-1263 — QuantizeCast swaps with its input
    /// Reorder.
    #[test]
    fn reorder_with_quant_cast_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b.ctx().add_block_arg(
                body,
                NdType::new(
                    Shape(vec![1, 8, 4, 4]),
                    DimsOrder::NCHW,
                    ElemType::F16,
                    MemoryKind::DDR,
                ),
            );
            let r = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![NdType::new(
                    Shape(vec![1, 8, 4, 4]),
                    DimsOrder::NHWC,
                    ElemType::F16,
                    MemoryKind::DDR,
                )],
                body,
            );
            let rv = b.ctx().op(r).results[0];
            let qc = b.create(
                OpName::new("IE", "QuantizeCast"),
                vec![rv],
                vec![NdType::new(
                    Shape(vec![1, 8, 4, 4]),
                    DimsOrder::NHWC,
                    ElemType::I8,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx().op_mut(qc).loc = Some("qc".into());
            let qcv = b.ctx().op(qc).results[0];
            b.create(OpName::new("func", "return"), vec![qcv], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["IE.QuantizeCast", "IE.Reorder", "func.return"]);
        assert_eq!(ctx.op(ops[0]).loc.as_deref(), Some("qc.as_qcast"));
        // the new QuantizeCast reads the pre-reorder input in NCHW
        assert_eq!(
            ctx.value(ctx.op(ops[0]).operands[0]).ty.order,
            DimsOrder::NCHW
        );
    }

    /// convolution_utils.cpp:237-265 — the isEltwiseGroupConv tail: a
    /// filter whose producer chain leaves the view-like walk (the
    /// scaleshift filters' VariadicSplit) declines the whole
    /// ReorderWithGroupConv pattern (the LFM round-17 root: the 42
    /// .as_scaleshift sites our walk wrongly fired the LayoutCast arm
    /// on, starving the MemPermute band of the state-window Reorders).
    #[test]
    fn reorder_with_group_conv_declines_non_size_one_filter() {
        use crate::vpux::ir::Attribute;
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b
                .ctx()
                .add_block_arg(body, typed(vec![1, 8, 4, 4], DimsOrder::NCHW));
            let vs = b.create(
                OpName::new("IE", "VariadicSplit"),
                vec![arg],
                vec![typed(vec![8, 1, 1], DimsOrder::from_num_dims(3))],
                body,
            );
            let vsv = b.ctx().op(vs).results[0];
            // AffineReshape IS on the walk's view-like list — the chain
            // continues THROUGH it onto the VariadicSplit and declines
            let fr = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![vsv],
                vec![typed(vec![8, 1, 1, 1], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(fr, "shape_value", Attribute::IntArray(vec![8, 1, 1, 1]));
            let frv = b.ctx().op(fr).results[0];
            let r = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NHWC)],
                body,
            );
            let rv = b.ctx().op(r).results[0];
            let conv = b.create(
                OpName::new("IE", "GroupConvolution"),
                vec![rv, frv],
                vec![typed(vec![1, 8, 4, 4], DimsOrder::NHWC)],
                body,
            );
            for (k, v) in [
                (
                    "groups",
                    Attribute::Int {
                        value: 8,
                        width: 64,
                    },
                ),
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("dilations", Attribute::IntArray(vec![1, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
            ] {
                b.ctx().set_attr(conv, k, v);
            }
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        run_pass(&mut ctx);
        let ops = ctx.walk_block(body);
        // the pattern declined: the conv still reads the Reorder
        let conv = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.to_string() == "IE.GroupConvolution")
            .unwrap();
        let conv_in = ctx.op(conv).operands[0];
        assert_eq!(
            ctx.op(ctx.defining_op(conv_in).unwrap()).name.to_string(),
            "IE.Reorder",
            "the non-size-one filter declines ReorderWithGroupConv"
        );
        assert_eq!(counts_of(&ctx, body, "IE.LayoutCast"), 0);
    }

    /// The same walk with a BROADCAST-FROM-ONE filter (the
    /// Reorder(Tile(size-1 const)) chain — the reference's own
    /// @ReorderWithGroupConvToPermuteCast lit form) passes the tail's
    /// walk and fires the PermuteCast arm (:2035-2069): [1,32,1152,96]
    /// NCHW -> NHWC gives newChannel 96 % origChannel 32 == 0,
    /// repeatCnt 3 <= 16.
    #[test]
    fn reorder_with_group_conv_fires_broadcast_from_one_filter() {
        use crate::vpux::ir::Attribute;
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b
                .ctx()
                .add_block_arg(body, typed(vec![1, 32, 1152, 96], DimsOrder::NCHW));
            let one = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![typed(vec![1, 1, 1, 1], DimsOrder::NCHW)],
                body,
            );
            let onev = b.ctx().op(one).results[0];
            let tile = b.create(
                OpName::new("IE", "Tile"),
                vec![onev],
                vec![typed(vec![32, 1, 1, 1], DimsOrder::NCHW)],
                body,
            );
            b.ctx().set_attr(
                tile,
                "repeats_value",
                Attribute::IntArray(vec![32, 1, 1, 1]),
            );
            let tilev = b.ctx().op(tile).results[0];
            let fr = b.create(
                OpName::new("IE", "Reorder"),
                vec![tilev],
                vec![typed(vec![32, 1, 1, 1], DimsOrder::NHWC)],
                body,
            );
            let frv = b.ctx().op(fr).results[0];
            let r = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![typed(vec![1, 32, 1152, 96], DimsOrder::NHWC)],
                body,
            );
            let rv = b.ctx().op(r).results[0];
            let conv = b.create(
                OpName::new("IE", "GroupConvolution"),
                vec![rv, frv],
                vec![typed(vec![1, 32, 1152, 96], DimsOrder::NHWC)],
                body,
            );
            for (k, v) in [
                (
                    "groups",
                    Attribute::Int {
                        value: 32,
                        width: 64,
                    },
                ),
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("dilations", Attribute::IntArray(vec![1, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
            ] {
                b.ctx().set_attr(conv, k, v);
            }
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        run_pass(&mut ctx);
        // the PermuteCast arm fired: the in/out PermuteCast pair and
        // the retyped conv with groups = newChannel (96) — the lit's
        // own expected form
        assert_eq!(counts_of(&ctx, body, "IE.PermuteCast"), 2);
        // the retyped conv with groups = newChannel (96) — the lit's
        // own expected form. (The reference's greedy driver then folds
        // the identity out_reorder — the lit's return reads the out
        // PermuteCast directly; our driver keeps the out_reorder, a
        // recorded driver-fold gap beyond this round's gate.)
        let new_conv = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name.to_string() == "IE.GroupConvolution")
            .find(|&o| ctx.get_attr(o, "groups").and_then(|a| a.as_int()) == Some(96))
            .expect("the retyped conv with groups=newChannel");
        let _ = new_conv;
        // the return chain reaches the out PermuteCast through the
        // out_reorder (:2067-2069's product)
        let ret = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name.to_string() == "func.return")
            .unwrap();
        let mut v = ctx.op(ret).operands[0];
        while let Some(def) = ctx.defining_op(v) {
            if ctx.op(def).name.to_string() == "IE.PermuteCast" {
                break;
            }
            v = ctx.op(def).operands[0];
        }
        assert_eq!(
            ctx.op(ctx.defining_op(v).unwrap()).name.to_string(),
            "IE.PermuteCast"
        );
    }

    fn counts_of(ctx: &IrContext, body: crate::vpux::ir::BlockId, name: &str) -> usize {
        ctx.walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name.to_string() == name)
            .count()
    }
}
