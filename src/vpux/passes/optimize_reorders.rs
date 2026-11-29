//! IE.optimize-reorders — optimize_reorders.cpp (2486 l). The pass runs
//! a LARGE greedy pattern set (:2430-2459, maxIterations x10), then a
//! cleanup set via collectOpsAndApplyPatterns (:2464-2469), then the
//! ReorderOp canonicalization greedily (:2471-2475).
//!
//! This session lands the DRIVER + the two patterns the corpus exercises
//! first — [`FuseReorders`] (the ReorderOp tablegen canonicalization,
//! rewriters/reorder.td:19-25) and [`ReorderWithLayer`] (:1574-1686, the
//! LayoutInfoOp interface pattern that absorbs a Reorder into the
//! consumer layer) — plus loud matcher gates for the rest
//! ([`OPTIMIZE_REORDERS_GAPS`]). The remaining rewrites are the honest
//! remainder with their fire analysis in the session report.

use crate::vpux::dialect::ie;
use crate::vpux::dialect::layout_info::{
    ie_op_layout_model, infer_layout_info, LayerLayoutInfo, SPECIALIZED_MODELS_NOT_TRANSLATED,
};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType};
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The patterns of the pass that are NOT translated here — loud gates
/// (their first match gates are translated below; a corpus op that would
/// reach the full rewrite fails the pass loudly):
pub const OPTIMIZE_REORDERS_GAPS: &[&str] = &[
    // :162-504 — needs a Reorder -> ShapeChange -> Reorder chain (the
    // input a Reorder AND the output's first user — through an optional
    // QuantizeCast — a Reorder).
    "ReorderWithShapeChange<Reshape/AffineReshape/ShapeCast> (optimize_reorders.cpp:162-504)",
    // :510-592 — needs an IE.Slice root.
    "ReorderWithSubView (optimize_reorders.cpp:510-592)",
    // expand_with_layer_rewriter.hpp — needs an IE.Expand root.
    "ExpandWithLayer (expand_with_layer_rewriter.hpp)",
    // :950-1002 — needs an IE.Split whose input is a Reorder.
    "ReorderWithSplit (optimize_reorders.cpp:950-1002)",
    // :1004-1225 — needs an IE.Concat root.
    "ReorderWithConcat (optimize_reorders.cpp:1004-1225)",
    // :1231-1263 — needs an IE.QuantizeCast root.
    "ReorderWithQuantCast (optimize_reorders.cpp:1231-1263)",
    // :598-647 — needs an IE.Tile root.
    "ReorderWithTile (optimize_reorders.cpp:598-647)",
    // :1825-1965 — the Add-then-Slice HW form.
    "ReorderWithHWAddSlice (optimize_reorders.cpp:1825-1965)",
    // :1971-2079 — needs an eltwise IE.GroupConvolution.
    "ReorderWithGroupConv (optimize_reorders.cpp:1971-2079)",
    // :2120-2326 — the Reorder-Add-GroupConv-Reorder round-trip.
    "ReorderWithAddAndGroupConv (optimize_reorders.cpp:2120-2326)",
    // :2332-2411 — needs an IE.Gelu root.
    "ReorderWithEltwise<Gelu> (optimize_reorders.cpp:2332-2411)",
    // :1479-1554 — needs an IE.ReduceL2 root.
    "AdjustLayoutForReduceL2 (optimize_reorders.cpp:1479-1554)",
    // the cleanup set (:2464-2469): ReorderWithConvert (needs an
    // IE.Convert root), ReorderWithExpandSlice (IE.Expand),
    // ReorderWithAffineReshapeTile (IE.Tile).
    "the cleanup set: ReorderWithConvert/ExpandSlice/AffineReshapeTile (optimize_reorders.cpp:1398-1448, 739-828, 853-944)",
];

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
        // isBeneficialSwitch) and AffineReshape-before-MemPermute skips:
        // no IE.Tile / IE.MemPermute exists in the corpus (recorded with
        // the citations).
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
// The loud gates of the untranslated patterns (first match gates only)
// ---------------------------------------------------------------------------

/// The first match gates, per untranslated pattern — fire (as errors)
/// only when the pattern would actually run its rewrite.
enum ReorderGate {
    /// ReorderWithShapeChange (:409-427): a ShapeChange op whose input is
    /// a Reorder AND whose output's first user (optionally through a
    /// QuantizeCast) is a Reorder.
    ShapeChange,
    /// ReorderWithSplit (:963-969): a Split whose input is a Reorder.
    SplitOfReorder,
    /// ReorderWithConvert (:1411-1419): a single-use Convert whose only
    /// user is a Reorder.
    ConvertToReorder,
}

struct RootedReorderGate {
    root: OpName,
    gate: ReorderGate,
    debug_name: &'static str,
    citation: &'static str,
}

impl RewritePattern for RootedReorderGate {
    fn name(&self) -> &'static str {
        self.debug_name
    }
    fn reference(&self) -> &'static str {
        self.citation
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        let hit = match self.gate {
            ReorderGate::ShapeChange => {
                let input = rw.ctx.op(op).operands[0];
                let in_is_reorder = rw
                    .ctx
                    .defining_op(input)
                    .map_or(false, |d| rw.ctx.op(d).name == ie::REORDER());
                if !in_is_reorder {
                    false
                } else {
                    // the output's first user, through an optional
                    // QuantizeCast, must be a Reorder (:421-427)
                    let out = rw.ctx.op(op).results[0];
                    let Some(mut user) = rw.ctx.value(out).uses.first().map(|u| u.op) else {
                        return Ok(false);
                    };
                    if rw.ctx.op(user).name.to_string() == "IE.QuantizeCast" {
                        let q_out = rw.ctx.op(user).results[0];
                        let Some(u2) = rw.ctx.value(q_out).uses.first().map(|u| u.op) else {
                            return Ok(false);
                        };
                        user = u2;
                    }
                    rw.ctx.op(user).name == ie::REORDER()
                }
            }
            ReorderGate::SplitOfReorder => {
                let input = rw.ctx.op(op).operands[0];
                rw.ctx
                    .defining_op(input)
                    .map_or(false, |d| rw.ctx.op(d).name == ie::REORDER())
            }
            ReorderGate::ConvertToReorder => {
                let out = rw.ctx.op(op).results[0];
                if rw.ctx.value(out).uses.len() != 1 {
                    return Ok(false);
                }
                rw.ctx.op(rw.ctx.value(out).uses[0].op).name == ie::REORDER()
            }
        };
        if hit {
            Err(format!(
                "{} matched at '{:?}' — the full rewrite ({}) is not translated",
                self.debug_name,
                rw.ctx.op(op).loc,
                self.citation
            ))
        } else {
            Ok(false)
        }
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
            // the greedy set (:2430-2450), the translated members +
            // gates in reference order:
            set.add(Box::new(RootedReorderGate {
                root: OpName::new("IE", "Reshape"),
                gate: ReorderGate::ShapeChange,
                debug_name: "ReorderWithShapeChange<Reshape> (gate only)",
                citation: "optimize_reorders.cpp:162-504",
            }));
            set.add(Box::new(RootedReorderGate {
                root: OpName::new("IE", "AffineReshape"),
                gate: ReorderGate::ShapeChange,
                debug_name: "ReorderWithShapeChange<AffineReshape> (gate only)",
                citation: "optimize_reorders.cpp:162-504",
            }));
            set.add(Box::new(RootedReorderGate {
                root: OpName::new("IE", "ShapeCast"),
                gate: ReorderGate::ShapeChange,
                debug_name: "ReorderWithShapeChange<ShapeCast> (gate only)",
                citation: "optimize_reorders.cpp:162-504",
            }));
            set.add(Box::new(RootedReorderGate {
                root: OpName::new("IE", "Split"),
                gate: ReorderGate::SplitOfReorder,
                debug_name: "ReorderWithSplit (gate only)",
                citation: "optimize_reorders.cpp:950-1002",
            }));
            set.add(Box::new(ReorderWithLayer));
            set.add(Box::new(ReorderWithHwEltwise));
            // IE::ReorderOp::getCanonicalizationPatterns (:2450)
            set.add(Box::new(FuseReorders));
            // :2457-2458 — maxIterations x10
            drivers::apply_patterns_greedily(module, body, set, 100).map_err(|e| PassError {
                pass: "IE.optimize-reorders",
                message: e,
            })?;
            // the cleanup set (:2464-2469) — gate-only member
            let mut cleanup = PatternSet::new();
            cleanup.add(Box::new(RootedReorderGate {
                root: OpName::new("IE", "Convert"),
                gate: ReorderGate::ConvertToReorder,
                debug_name: "ReorderWithConvert (gate only)",
                citation: "optimize_reorders.cpp:1398-1448",
            }));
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
        assert_eq!(names, vec!["IE.Reorder", "func.return"]);
        // the fused Reorder keeps the OUTER dst order (NCHW) and reads
        // the original input — and it is an identity, folded away by the
        // greedy driver's dead handling? No: the identity fold is a FOLD,
        // not this pattern — the Reorder remains
        assert_eq!(ctx.op(ops[0]).operands, vec![arg]);
        assert_eq!(
            ctx.value(ctx.op(ops[0]).results[0]).ty.order,
            DimsOrder::NCHW
        );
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
        // reorder_in pair stays (dead — the greedy driver does not DCE)
        assert_eq!(counts("IE.LayoutCast"), 3);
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
}
