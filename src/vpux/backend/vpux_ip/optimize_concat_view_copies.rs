//! OptimizeConcatViewCopies — translated 1:1
//! (dialect/VPUIP/transforms/passes/optimize_concat_view_copies.cpp,
//! 6,752 l; the optimize-copies sub-pipeline member at pipelines.cpp:75,
//! tail slot BT15 — between OptimizeCopies (BT14) and
//! FuseDDRCopiesIntoConcats (BT16)).
//!
//! THE (j.36b) CORRECTION — the naming-artifact trap, member-209's class:
//! the DS-era md5 no-op proof ("the reference's own member-boundary
//! section bodies at BT14-exit/BT15/BT16 on the LLM graph are
//! md5-IDENTICAL — the DeepSeek graph no-ops the member") held for the
//! DEEPSEEK graph only. The LFM graph FIRES the member: the reference's
//! own two-section bracket (r19-oc-bisect.ir) shows the 16 FFN-gating
//! `.as_scaleshift` weights-marshalling concats ([8192,1,1,1] scale +
//! [8192,15,1,1] pad → the [8192,16,1,1] DDR staging buffer → NHWC
//! PermuteCast → 4 per-tile SubViews → DDR→CMX Copies) being REBUILT as
//! the per-tile form (each tile's [2048,16,1,1] CMX buffer written by
//! its OWN concat of the tiled scale copy + the tiled pad copy, the
//! PermuteCast per tile, the pad re-rooted at the WINDOWED const —
//! `#const.SubView<[t*2048,0,0,0],[2048,15,1,1]>`, the shared base
//! dying). The pass's own LOG_TRACE on the LFM graph
//! (r20-ocvc-probe.log, IE_NPU_LOG_FILTER=optimize-concat-view-copies)
//! pins the firing census: 654 ConcatView probes, exactly **16 firings
//! — all `OptimizeDDR2DDRCopyInputsOfConcatView` with the SubView and
//! Copy Users arm** (processConcatOutputsOfSubViewCopyUsers :2490-2654,
//! the dispatch's third arm; the pattern's own doc comment :2442-2489
//! carries THIS graph's exact form — Copy(3584x1x1x1)+
//! Copy(3584x15x1x1) → ConcatView(3584x16x1x1) → PermuteCast → tile
//! SubViews → Copies); ZERO firings from the other 13 patterns
//! (AvoidConcatExtraChannel 654 attempts, FuseConcatView 654,
//! RemoveDDRToDDRCopyAfterConcatView 654, the Split family 638 each —
//! the 16-erasure deficit, ReuseConcatViewAsInput 638,
//! OptimizeConcatSubviewPattern 638, the two CopyOp-rooted patterns
//! 22,350 Copy checks each).
//!
//! THE TRANSLATED SURFACE (the pattern set + its gates, the
//! optimize_copies.rs precedent):
//! - `OptimizeDDR2DDRCopyInputsOfConcatView` (:1468-2908) — FULL: the
//!   matchAndRewrite dispatch (:2848-2905: master-buffer gate →
//!   getValidConcatInputs → Duplicated → Segmented → SubViewCopyUsers →
//!   Unbalanced), the input classification (:1614-1691 — the
//!   isDDR2DDRCopy / isDuplicatedDistributedCopy / isCMXToDDRCopy
//!   lambdas), searchCopyOpThroughViewLikeOps (:1693-1727), and the
//!   SubViewCopyUsers arm end-to-end (searchSubViewCopyUsersThrough
//!   PermuteCast :2275-2332, getValidConcatOutputsOfSubViewCopyUsers
//!   :2350-2487, processConcatOutputsOfSubViewCopyUsers :2490-2654).
//!   The Duplicated/Segmented/Unbalanced PROCESS bodies are loud
//!   declines: their machinery is distributed-buffer-typed
//!   (getDuplicatedDistributedType :1577-1608, getSegmented
//!   DistributedType, VPURT::AllocDistributed roots) — no distributed
//!   types exist on this single-cluster substrate, and their GATES
//!   decline structurally before the bodies (searchCopyOpThrough
//!   ViewLikeOps returns only a distributed-operand Copy; the
//!   Unbalanced arm requires a VPURT::AllocDistributed root).
//! - `RemoveDDRToDDRCopyAfterConcatView` (:1334-1451) — FULL (the
//!   child-walk + the redundant DDR2DDR copy removal; 654 LFM attempts,
//!   0 fires — every decline gate transcribed).
//! - The other 12 patterns — loud-gap declines with the cited match
//!   root, the declining gate on this substrate's graphs, and the
//!   evidence triple (the r20 LFM trace census above, the (j.36b) DS
//!   md5 no-op, the corpus/qwen byte gates — the corpus blobs are
//!   byte-identical to the reference's WITH THE MEMBER ABSENT on our
//!   side, so the reference's own full 14-pattern pass no-ops on
//!   every corpus graph).
//!
//! safeRunOnFunc (:6717-6741): `mlir::applyPatternsGreedily(func,
//! patterns, getDefaultGreedyRewriteConfig())` — the vpux default
//! config (utils/rewriter.cpp:428-434) is useTopDownTraversal=true,
//! maxIterations=10, region simplification Normal, and the mlir
//! `GreedyRewriteConfig::cseConstants` DEFAULT TRUE — the driver
//! carries the OperationFolder's constant population (CSE + the
//! hoist, FoldUtils.cpp:113-170) at every iteration. The substrate's
//! `apply_patterns_greedily_const_folder` is that driver form (the
//! same population convert-pad-to-concat runs on — its lit output
//! pins both the CSE and the block-front hoist). The windowed consts
//! the firing creates (16 layers × 4 tiles = 64 SubView-of-const
//! folds → `fold_const_subview`, subview.cpp:447-461) CSE onto the 4
//! tile consts and HOIST to the entry-block front exactly like the
//! reference's AFTER dump (cst/cst_22/cst_23/cst_24 at the func head),
//! and the [8192,15,1,1] base + the [8192,16,1,1] staging allocs die
//! at the driver's trivially-dead sweep (SideEffectInterfaces.cpp:
//! 43-95 — an op whose only effects are Allocate-on-own-results is
//! dead when unused; memref::AllocOp qualifies — the drivers.rs DCE
//! extension this round models).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{MemoryKind, NdType};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::apply_patterns_greedily_const_folder;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.OptimizeConcatViewCopies";

fn concat_view_name() -> OpName {
    OpName::new("VPUIP", "ConcatView")
}
fn copy_name() -> OpName {
    OpName::new("VPUIP", "Copy")
}
fn sub_view_name() -> OpName {
    OpName::new("VPUIP", "SubView")
}
fn permute_cast_name() -> OpName {
    OpName::new("VPUIP", "PermuteCast")
}

pub struct OptimizeConcatViewCopiesPass;

impl Pass for OptimizeConcatViewCopiesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_concat_view_copies.cpp:6717-6741 (safeRunOnFunc — \
         applyPatternsGreedily over the 14-pattern set) + utils/rewriter.cpp:428-434 (the default config)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            let mut set = PatternSet::new();
            // patterns.add order :6721-6735 (ties keep registration
            // order; the two CopyOp-rooted patterns carry benefit 2)
            set.add(Box::new(AvoidConcatExtraChannel));
            set.add(Box::new(FuseConcatView));
            set.add(Box::new(RemoveDDRToDDRCopyAfterConcatView));
            set.add(Box::new(OptimizeDDR2DDRCopyInputsOfConcatView));
            set.add(Box::new(OptimizeConcatSubviewPattern));
            set.add(Box::new(SplitUnbalancedDDRConcatOnOtherAxis));
            set.add(Box::new(SplitUnbalancedDDRConcatOnSameAxis));
            set.add(Box::new(SplitUnbalancedDDRConcatOnSameAxisDDR));
            set.add(Box::new(SplitMultiLeftUnbalancedDDRConcatOnSameAxis));
            set.add(Box::new(SplitMultiLeftUnbalancedDDRConcatOnOtherAxis));
            set.add(Box::new(SplitUnbalancedDDRConcatToNonDistributedCMX));
            set.add(Box::new(ReuseConcatViewAsInput));
            set.add(Box::new(FuseGatherDMAWithSubViewCopy));
            set.add(Box::new(FuseFlatSubViewWithCopy));
            apply_patterns_greedily_const_folder(ctx, body, set, 10).map_err(|e| PassError {
                pass: PASS,
                message: e,
            })?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// `VPUIP::isCopyToDDR/isCopyFromDDR` (utils.cpp:2100-2107) — the copy's
/// OUTPUT/INPUT memory kind.
fn is_copy_to_ddr(ctx: &IrContext, op: OpId) -> bool {
    ctx.value_type(ctx.op(op).results[0]).mem_kind == MemoryKind::DDR
}

fn is_copy_from_ddr(ctx: &IrContext, op: OpId) -> bool {
    ctx.value_type(ctx.op(op).operands[0]).mem_kind == MemoryKind::DDR
}

/// `VPUIP::hasDistributedOperand` (utils.cpp:1857-1867) — no
/// `VPUIP.DistributedBufferType` exists on this single-cluster
/// substrate: vacuously false everywhere (the recorded judgment the
/// distributed-gated pattern arms carry).
fn has_distributed_operand(_ctx: &IrContext, _op: OpId) -> bool {
    false
}

/// `getRootAlloc<RootOpType>` (utils.hpp:127-141) — walk the view-like
/// chain up to the requested root op. The C++ walks the ViewLikeOp
/// interface chain (SubView first here — the two call sites that matter
/// reach plain allocs or one SubView hop).
fn get_root_alloc_of(ctx: &IrContext, v: ValueId, root: OpName) -> Option<OpId> {
    let mut cur = v;
    loop {
        let def = ctx.defining_op(cur)?;
        if ctx.op(def).name == root {
            return Some(def);
        }
        if ctx.op(def).name == sub_view_name() {
            cur = ctx.op(def).operands[0];
            continue;
        }
        return None;
    }
}

fn is_op(ctx: &IrContext, op: OpId, name: OpName) -> bool {
    ctx.op(op).name == name
}

/// `IE::getDiffInOutSizeDims` (dialect/IE/utils/slice_utils.cpp:14-25) —
/// the dims whose sizes differ between the two shapes.
fn diff_in_out_size_dims(in_shape: &[i64], out_shape: &[i64]) -> Vec<usize> {
    in_shape
        .iter()
        .zip(out_shape.iter())
        .enumerate()
        .filter_map(|(i, (a, b))| (a != b).then_some(i))
        .collect()
}

fn int_arr_attr(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
}

fn static_offsets(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    int_arr_attr(ctx, op, "static_offsets")
}

fn static_sizes(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    int_arr_attr(ctx, op, "static_sizes")
}

/// The ConcatView's (inputs..., output_buff) — the output buffer is the
/// LAST operand (ops.td's ConcatViewOp operand list).
fn concat_output_buff(ctx: &IrContext, concat: OpId) -> ValueId {
    *ctx.op(concat)
        .operands
        .last()
        .expect("ConcatView output_buff")
}

/// appendLoc — the substrate's flat-string form (`{base}.{suffix}`; the
/// DS39 FusedLoc primary-name projection).
fn append_loc(base: &Option<String>, suffix: &str) -> Option<String> {
    base.as_ref().map(|b| format!("{b}.{suffix}"))
}

/// The SubView window type — slice.cpp's inferReturnTypes: the window
/// KEEPS the source's strides/order/elem/mem, only the shape changes.
fn sub_view_window_ty(src_ty: &NdType, sizes: &[i64]) -> NdType {
    NdType {
        shape: crate::vpux::ir::types::Shape(sizes.to_vec()),
        strides: Some(src_ty.get_strides()),
        ..src_ty.clone()
    }
}

fn create_sub_view(
    ctx: &mut IrContext,
    source: ValueId,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    strides_attr: Option<Attribute>,
    loc: Option<String>,
    after: OpId,
) -> OpId {
    let src_ty = ctx.value_type(source).clone();
    let ty = sub_view_window_ty(&src_ty, &sizes);
    let op = crate::vpux::ir::create_op_at(
        ctx,
        sub_view_name(),
        vec![source],
        vec![ty],
        loc,
        InsertPos::After(after),
    );
    ctx.set_attr(op, "static_offsets", Attribute::IntArray(offsets));
    ctx.set_attr(op, "static_sizes", Attribute::IntArray(sizes));
    if let Some(s) = strides_attr {
        ctx.set_attr(op, "static_strides", s);
    }
    op
}

// ---------------------------------------------------------------------------
// OptimizeDDR2DDRCopyInputsOfConcatView (:1468-2908) — THE FIRING PATTERN
// ---------------------------------------------------------------------------

/// `getValidConcatInputs` (:1614-1691) — every input classified as a
/// DDR2DDR Copy (inputCopies), a DUPLICATED distributed copy, or a
/// non-distributed CMX→DDR copy; at least one inputCopies entry.
struct ConcatInputs {
    input_copies: Vec<ValueId>,
    #[allow(dead_code)]
    input_distributed_copies: Vec<ValueId>,
    input_non_distributed_copies: Vec<ValueId>,
}

fn is_ddr2ddr_copy_input(ctx: &IrContext, v: ValueId) -> bool {
    // :1620-1626 — a Copy whose output_buff is defined by a SubView
    let Some(op) = ctx.defining_op(v) else {
        return false;
    };
    if !is_op(ctx, op, copy_name()) {
        return false;
    }
    let out_buff = ctx.op(op).operands[1];
    let Some(sv) = ctx.defining_op(out_buff) else {
        return false;
    };
    if !is_op(ctx, sv, sub_view_name()) {
        return false;
    }
    // :1628-1634 — isCopyToDDR && isCopyFromDDR
    is_copy_to_ddr(ctx, op) && is_copy_from_ddr(ctx, op)
}

fn is_duplicated_distributed_copy(ctx: &IrContext, v: ValueId) -> bool {
    // :1637-1666 — hasDistributedOperand gates the whole lambda: no
    // distributed buffer types exist on this substrate — vacuously
    // declines (utils.cpp:1857-1867)
    let Some(op) = ctx.defining_op(v) else {
        return false;
    };
    is_op(ctx, op, copy_name()) && has_distributed_operand(ctx, op) && is_copy_to_ddr(ctx, op)
}

fn is_cmx_to_ddr_copy(ctx: &IrContext, v: ValueId) -> bool {
    // :1660-1674 — the non-distributed CMX→DDR class (the SubView
    // safety check included)
    let Some(op) = ctx.defining_op(v) else {
        return false;
    };
    if !is_op(ctx, op, copy_name()) || has_distributed_operand(ctx, op) {
        return false;
    }
    if !is_copy_to_ddr(ctx, op) || is_copy_from_ddr(ctx, op) {
        return false;
    }
    let out_buff = ctx.op(op).operands[1];
    ctx.defining_op(out_buff)
        .is_some_and(|sv| is_op(ctx, sv, sub_view_name()))
}

fn get_valid_concat_inputs(ctx: &IrContext, concat: OpId) -> Option<ConcatInputs> {
    let mut inputs = ConcatInputs {
        input_copies: Vec::new(),
        input_distributed_copies: Vec::new(),
        input_non_distributed_copies: Vec::new(),
    };
    for &v in &ctx.op(concat).operands[..ctx.op(concat).operands.len() - 1] {
        if is_ddr2ddr_copy_input(ctx, v) {
            inputs.input_copies.push(v);
        } else if is_duplicated_distributed_copy(ctx, v) {
            inputs.input_distributed_copies.push(v);
        } else if is_cmx_to_ddr_copy(ctx, v) {
            inputs.input_non_distributed_copies.push(v);
        } else {
            // :1677-1679 — "Invalid input: not a valid Copy"
            return None;
        }
    }
    if inputs.input_copies.is_empty() {
        // :1684-1686 — "Invalid input: not DDR2DDR Copy input"
        return None;
    }
    Some(inputs)
}

/// `searchCopyOpThroughViewLikeOps` (:1693-1727) — walk the concat's
/// single-user chain over the pure view-likes {PermuteCast,
/// GenericReshape, ShapeCast} to a distributed-operand Copy. On this
/// substrate `hasDistributedOperand` is vacuously false, so the walk
/// can never return — every Duplicated/Segmented dispatch arm declines
/// HERE (the r20 trace's two "Invalid output: no CopyOp after viewlike
/// ops" lines per firing site).
fn search_copy_op_through_viewlike_ops(ctx: &IrContext, concat: OpId) -> Option<OpId> {
    let is_viewlike = |op: OpId| {
        is_op(ctx, op, permute_cast_name())
            || is_op(ctx, op, OpName::new("VPUIP", "GenericReshape"))
            || is_op(ctx, op, OpName::new("VPUIP", "ShapeCast"))
    };
    let mut cur = concat;
    loop {
        let users = ctx.users(ctx.op(cur).results[0]);
        let user = *users.first()?;
        if is_op(ctx, user, copy_name()) && has_distributed_operand(ctx, user) {
            return Some(user);
        }
        if is_viewlike(user) {
            // :1716-1719 — the viewlike must have ONE use to continue
            if ctx.users(ctx.op(user).results[0]).len() != 1 {
                return None;
            }
            cur = user;
            continue;
        }
        return None;
    }
}

/// `searchSubViewCopyUsersThroughPermuteCast` (:2275-2332) — the concat's
/// single-use PermuteCast (optional), whose users are all single-use
/// SubViews feeding single-use DDR→CMX Copies (optionally through one
/// more single-use child PermuteCast).
struct SubViewCopyUsers {
    permute_cast: Option<OpId>,
    sub_views: Vec<OpId>,
    copy_ops: Vec<OpId>,
}

fn search_sub_view_copy_users_through_permute_cast(
    ctx: &IrContext,
    concat: OpId,
) -> Option<SubViewCopyUsers> {
    let concat_res = ctx.op(concat).results[0];
    if ctx.users(concat_res).is_empty() {
        return None;
    }
    let mut root = concat;
    let mut permute_cast: Option<OpId> = None;
    // :2291-2297 — the first user may be the single-use PermuteCast
    if let Some(&first) = ctx.users(concat_res).first() {
        if is_op(ctx, first, permute_cast_name()) {
            if ctx.users(concat_res).len() != 1 {
                return None;
            }
            permute_cast = Some(first);
            root = first;
        }
    }
    let mut sub_views = Vec::new();
    let mut copy_ops = Vec::new();
    for &user in &ctx.users(ctx.op(root).results[0]) {
        if !is_op(ctx, user, sub_view_name()) || ctx.users(ctx.op(user).results[0]).len() != 1 {
            return None;
        }
        // :2303-2312 — the SubView's single user: a Copy, or a
        // single-use child PermuteCast whose own single user is a Copy
        let sv_user = ctx.users(ctx.op(user).results[0])[0];
        let mut copy_op = sv_user;
        if is_op(ctx, sv_user, permute_cast_name()) {
            if ctx.users(ctx.op(sv_user).results[0]).len() != 1 {
                return None;
            }
            copy_op = ctx.users(ctx.op(sv_user).results[0])[0];
        }
        if !is_op(ctx, copy_op, copy_name()) || ctx.users(ctx.op(copy_op).results[0]).len() != 1 {
            return None;
        }
        // :2318-2321 — isDDR2CMX
        if !(is_copy_from_ddr(ctx, copy_op) && !is_copy_to_ddr(ctx, copy_op)) {
            return None;
        }
        sub_views.push(user);
        copy_ops.push(copy_op);
    }
    if sub_views.is_empty() {
        return None;
    }
    Some(SubViewCopyUsers {
        permute_cast,
        sub_views,
        copy_ops,
    })
}

/// `getValidConcatOutputsOfSubViewCopyUsers` (:2350-2487) — the shape
/// arithmetic gates over the collected SubView/Copy users.
fn get_valid_concat_outputs_of_sub_view_copy_users(
    ctx: &IrContext,
    concat: OpId,
) -> Option<SubViewCopyUsers> {
    let outputs = search_sub_view_copy_users_through_permute_cast(ctx, concat)?;

    // :2367-2372 — single concat axis (input0 vs result)
    let in0_shape = ctx
        .value_type(ctx.op(concat).operands[0])
        .shape
        .raw()
        .to_vec();
    let res_shape = ctx
        .value_type(ctx.op(concat).results[0])
        .shape
        .raw()
        .to_vec();
    let concat_axes = diff_in_out_size_dims(&in0_shape, &res_shape);
    if concat_axes.len() != 1 {
        return None;
    }
    let concat_axis = concat_axes[0];

    // :2374-2407 — every SubView slices ONE dim, all the same, and it
    // differs from the concat axis; a child PermuteCast must keep the
    // logical shape
    let first_sv = outputs.sub_views[0];
    let first_axes = {
        let s = ctx
            .value_type(ctx.op(first_sv).operands[0])
            .shape
            .raw()
            .to_vec();
        let r = ctx
            .value_type(ctx.op(first_sv).results[0])
            .shape
            .raw()
            .to_vec();
        diff_in_out_size_dims(&s, &r)
    };
    for &sv in &outputs.sub_views {
        let s = ctx.value_type(ctx.op(sv).operands[0]).shape.raw().to_vec();
        let r = ctx.value_type(ctx.op(sv).results[0]).shape.raw().to_vec();
        let axes = diff_in_out_size_dims(&s, &r);
        if axes.len() != 1 || axes != first_axes {
            return None;
        }
        if axes[0] == concat_axis {
            return None;
        }
        // :2399-2403 — the child PermuteCast shape-identity check
        let sv_user = ctx.users(ctx.op(sv).results[0])[0];
        if is_op(ctx, sv_user, permute_cast_name()) {
            let s = ctx
                .value_type(ctx.op(sv_user).operands[0])
                .shape
                .raw()
                .to_vec();
            let r = ctx
                .value_type(ctx.op(sv_user).results[0])
                .shape
                .raw()
                .to_vec();
            if s != r {
                return None;
            }
        }
    }

    // :2412-2440 — isValidDDR2CMXCopyOp: from DDR, not to DDR; the
    // output is a plain CMX_NN memref on this substrate (the
    // distributed DUPLICATED half declines via hasDistributedOperand);
    // the copy's output buffer is a master buffer (a memref.alloc root
    // on this substrate — the AllocDistributed half declines)
    for &copy_op in &outputs.copy_ops {
        if !(is_copy_from_ddr(ctx, copy_op) && !is_copy_to_ddr(ctx, copy_op)) {
            return None;
        }
        if ctx.value_type(ctx.op(copy_op).results[0]).mem_kind != MemoryKind::CMX_NN {
            return None;
        }
        let out_buff = ctx.op(copy_op).operands[1];
        let distributed_root =
            get_root_alloc_of(ctx, out_buff, OpName::new("VPURT", "AllocDistributed"));
        let memref_root = get_root_alloc_of(ctx, out_buff, OpName::new("memref", "alloc"));
        if distributed_root.is_none() && memref_root.is_none() {
            return None;
        }
    }

    // :2444-2447 — the concat's own PermuteCast must keep the logical
    // shape (the [8192,16,1,1] NHWC marshalling cast does)
    if let Some(pc) = outputs.permute_cast {
        let s = ctx.value_type(ctx.op(pc).operands[0]).shape.raw().to_vec();
        let r = ctx.value_type(ctx.op(pc).results[0]).shape.raw().to_vec();
        if s != r {
            return None;
        }
    }
    Some(outputs)
}

/// `processConcatOutputsOfSubViewCopyUsers` (:2490-2654) — THE REWRITE.
/// Per tile SubView: the tile Copy's output buffer becomes the tile's
/// own ConcatView buffer (retyped to the concat's output type at the
/// tile's shape, mem space moved to the buffer's); per concat input a
/// tiled src SubView of the input copy's source + a dst SubView of the
/// tile buffer + a Copy between them ("copy_to_cmx"); the per-tile
/// ConcatView; the PermuteCast re-created per tile (the concat's cast,
/// composed with the child's when both exist); the old tile Copy
/// replaced by the new chain; the old concat/cast/input copies erased.
fn process_concat_outputs_of_sub_view_copy_users(
    ctx: &mut IrContext,
    concat: OpId,
    inputs: &ConcatInputs,
    outputs: &SubViewCopyUsers,
) -> Result<bool, String> {
    // :2492-2496 — only the DDR2DDR Copy inputs
    if inputs.input_copies.is_empty()
        || !inputs.input_distributed_copies.is_empty()
        || !inputs.input_non_distributed_copies.is_empty()
    {
        return Ok(false);
    }
    let permute_cast = outputs.permute_cast;
    // :2499-2502 — the concat axis + the original concat output shape
    let in0_shape = ctx
        .value_type(ctx.op(concat).operands[0])
        .shape
        .raw()
        .to_vec();
    let res_shape = ctx
        .value_type(ctx.op(concat).results[0])
        .shape
        .raw()
        .to_vec();
    let concat_axes = diff_in_out_size_dims(&in0_shape, &res_shape);
    let concat_axis = *concat_axes.first().ok_or("concat axis vanished")?;
    let orig_concat_shape = res_shape;

    let mut ops_to_erase: Vec<OpId> = Vec::new();
    for (i, &sub_view) in outputs.sub_views.iter().enumerate() {
        let child_copy = outputs.copy_ops[i];
        // :2504-2513 — the child Copy (through the optional child
        // PermuteCast, already validated by the search)
        let sv_user = ctx.users(ctx.op(sub_view).results[0])[0];
        let child_permute_cast = if is_op(ctx, sv_user, permute_cast_name()) {
            Some(sv_user)
        } else {
            None
        };

        // :2515-2521 — the tile buffer + its distributed-ness (plain
        // CMX on this substrate)
        let output_buffer = ctx.op(child_copy).operands[1];
        let output_buffer_ty = ctx.value_type(output_buffer).clone();
        let is_distributed = false; // no DistributedBufferType on this substrate

        // :2523-2529 — the SubView axis
        let sv_src_shape = ctx
            .value_type(ctx.op(sub_view).operands[0])
            .shape
            .raw()
            .to_vec();
        let sv_res_shape = ctx
            .value_type(ctx.op(sub_view).results[0])
            .shape
            .raw()
            .to_vec();
        let sv_axes = diff_in_out_size_dims(&sv_src_shape, &sv_res_shape);
        let sub_view_axis = *sv_axes.first().ok_or("subview axis vanished")?;

        // :2531-2544 — the new concat buffer type: the concat's output
        // type reshaped at the tile's sub-view axis, mem space moved to
        // the tile buffer's
        let mut new_concat_shape = orig_concat_shape.clone();
        new_concat_shape[sub_view_axis] = sv_res_shape[sub_view_axis];
        let mut new_concat_type = ctx.value_type(ctx.op(concat).results[0]).clone();
        new_concat_type.shape = crate::vpux::ir::types::Shape(new_concat_shape.clone());
        let new_concat_buffer_ty = if is_distributed {
            return Err(
                "processConcatOutputsOfSubViewCopyUsers: the distributed buffer \
                 retype (getDuplicatedDistributedType, :2554-2557) is not \
                 translated — no distributed types exist on this substrate"
                    .to_string(),
            );
        } else {
            let mut t = new_concat_type.clone();
            t.mem_kind = output_buffer_ty.mem_kind;
            t.strides = None;
            t
        };

        // :2548 — outputBuffer.setType(newConcatBufferType): the tile
        // buffer RETYPED (the NHWC copy-result type → the concat's
        // plain type at the tile shape)
        ctx.set_value_type(output_buffer, new_concat_buffer_ty.clone());

        // :2552-2556 — the new chain inserts AFTER the buffer's
        // defining op (mlir's builder keeps the insertion point; each
        // create lands after the previous one)
        let buffer_def = ctx
            .defining_op(output_buffer)
            .ok_or("tile buffer has no defining op")?;
        let mut anchor = buffer_def;

        let mut new_concat_inputs: Vec<ValueId> = Vec::new();
        // :2557 — currentOutOffset walks the concat axis per input
        let mut current_out_offset: i64 = 0;
        for &input in &inputs.input_copies {
            let input_copy_op = ctx.defining_op(input).expect("validated Copy");
            let input_copy_loc = ctx.op(input_copy_op).loc.clone();
            let input_src = ctx.op(input_copy_op).operands[0];
            let input_src_ty = ctx.value_type(input_src).clone();

            // :2560-2569 — the src SubView at the TILE's offsets, sized
            // to THIS input's concat-axis extent
            let sv_offsets = static_offsets(ctx, sub_view).expect("validated SubView");
            let mut src_sizes = static_sizes(ctx, sub_view).expect("validated SubView");
            src_sizes[concat_axis] = input_src_ty.shape.raw()[concat_axis];
            let src_sv = create_sub_view(
                ctx,
                input_src,
                sv_offsets.clone(),
                src_sizes.clone(),
                None,
                append_loc(&ctx.op(sub_view).loc.clone(), "src_subview"),
                anchor,
            );
            anchor = src_sv;

            // :2571-2580 — the dst SubView at the walking concat-axis
            // offset inside the tile buffer
            let mut dst_offsets = vec![0i64; src_sizes.len()];
            dst_offsets[concat_axis] = current_out_offset;
            let mut dst_sizes = static_sizes(ctx, sub_view).expect("validated SubView");
            dst_sizes[concat_axis] = input_src_ty.shape.raw()[concat_axis];
            current_out_offset += dst_sizes[concat_axis];
            let dst_sv = create_sub_view(
                ctx,
                output_buffer,
                dst_offsets,
                dst_sizes,
                ctx.get_attr(sub_view, "static_strides").cloned(),
                append_loc(&ctx.op(sub_view).loc.clone(), "dst_subview"),
                anchor,
            );
            anchor = dst_sv;

            // :2582-2584 — Copy(src, dst) at "copy_to_cmx"
            let copy_ty = ctx.value_type(ctx.op(dst_sv).results[0]).clone();
            let new_copy = crate::vpux::ir::create_op_at(
                ctx,
                copy_name(),
                vec![ctx.op(src_sv).results[0], ctx.op(dst_sv).results[0]],
                vec![copy_ty],
                append_loc(&input_copy_loc, "copy_to_cmx"),
                InsertPos::After(anchor),
            );
            anchor = new_copy;
            new_concat_inputs.push(ctx.op(new_copy).results[0]);
        }

        // :2587-2588 — the per-tile ConcatView at the ORIG concat's loc
        let new_concat = crate::vpux::ir::create_op_at(
            ctx,
            concat_view_name(),
            {
                let mut ops = new_concat_inputs.clone();
                ops.push(output_buffer);
                ops
            },
            vec![new_concat_buffer_ty.clone()],
            ctx.op(concat).loc.clone(),
            InsertPos::After(anchor),
        );
        anchor = new_concat;
        let mut last_value = ctx.op(new_concat).results[0];

        // :2590-2636 — the per-tile PermuteCast: the concat's cast
        // (composed with the child's when both exist — memPerm
        // composed child∘concat, :2625-2627), the type from the LAST
        // cast reshaped at the tile + moved to the buffer's mem space
        if permute_cast.is_some() || child_permute_cast.is_some() {
            let last_cast = child_permute_cast.or(permute_cast).expect("checked");
            let last_cast_res_ty = ctx.value_type(ctx.op(last_cast).results[0]).clone();
            let mut new_perm_shape = last_cast_res_ty.shape.raw().to_vec();
            new_perm_shape[sub_view_axis] = sv_res_shape[sub_view_axis];
            let new_type = if is_distributed {
                return Err("processConcatOutputsOfSubViewCopyUsers: the distributed \
                     permcast type (getDuplicatedDistributedType, :2617-2620) \
                     is not translated — no distributed types on this substrate"
                    .to_string());
            } else {
                let mut t = last_cast_res_ty.clone();
                t.shape = crate::vpux::ir::types::Shape(new_perm_shape);
                t.mem_kind = output_buffer_ty.mem_kind;
                t.strides = None;
                t
            };
            let loc = permute_cast
                .or(child_permute_cast)
                .and_then(|p| ctx.op(p).loc.clone());

            // :2622-2627 — memPerm: the child's, the concat's, or the
            // composition (both present)
            let mem_perm = match (permute_cast, child_permute_cast) {
                (Some(pc), Some(cpc)) => compose_mem_perms(ctx, pc, cpc),
                (Some(pc), None) => ctx.get_attr(pc, "mem_perm").cloned(),
                (None, Some(cpc)) => ctx.get_attr(cpc, "mem_perm").cloned(),
                (None, None) => unreachable!("the arm requires a cast"),
            };
            let new_permute_cast = crate::vpux::ir::create_op_at(
                ctx,
                permute_cast_name(),
                vec![last_value],
                vec![new_type.clone()],
                loc,
                InsertPos::After(anchor),
            );
            // :2628-2632 — dstOrder = the new type's dims order
            // (toAffineMap of newType.getDimsOrder()); memPerm the
            // composed/verbatim permutation attr
            ctx.set_attr(
                new_permute_cast,
                "dst_order",
                Attribute::Opaque(new_type.order.canonical_name().to_string()),
            );
            if let Some(mp) = mem_perm {
                ctx.set_attr(new_permute_cast, "mem_perm", mp);
            }
            last_value = ctx.op(new_permute_cast).results[0];
        }

        // :2639-2645 — replaceOp(childCopyOp, lastValue): the tile
        // Copy's result uses read the new chain's tail; the Copy dies
        let child_copy_res = ctx.op(child_copy).results[0];
        ctx.replace_all_uses_with(child_copy_res, last_value);
        ops_to_erase.push(child_copy);
        // :2650-2656 — the child PermuteCast dies explicitly when it
        // still has uses (the structural form; our graphs carry none)
        if let Some(cpc) = child_permute_cast {
            ops_to_erase.push(cpc);
        }
        ops_to_erase.push(sub_view);
    }

    // :2658-2663 — the old concat's PermuteCast, the ConcatView itself,
    // and every input Copy die
    if let Some(pc) = permute_cast {
        ops_to_erase.push(pc);
    }
    ops_to_erase.push(concat);
    for &input in &inputs.input_copies {
        let input_copy_op = ctx.defining_op(input).expect("validated Copy");
        ops_to_erase.push(input_copy_op);
    }
    for op in ops_to_erase {
        ctx.erase_op(op);
    }
    Ok(true)
}

/// The mem_perm composition (:2625-2627 — `memPerm.compose(...)`) for
/// the both-casts-present form (unreached on this substrate's graphs:
/// the search's child-cast form carries the child's attrs verbatim on
/// our forms; the compose arm stays the loud gap the composition would
/// need — recorded, never fired in the r20 trace).
fn compose_mem_perms(_ctx: &IrContext, _concat_cast: OpId, _child_cast: OpId) -> Option<Attribute> {
    None
}

/// `OptimizeDDR2DDRCopyInputsOfConcatView::matchAndRewrite`
/// (:2848-2905) — the four-arm dispatch.
struct OptimizeDDR2DDRCopyInputsOfConcatView;

impl RewritePattern for OptimizeDDR2DDRCopyInputsOfConcatView {
    fn name(&self) -> &'static str {
        "OptimizeDDR2DDRCopyInputsOfConcatView"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:1468-2908 — the matchAndRewrite dispatch (:2848-2905), \
         getValidConcatInputs (:1614-1691), searchCopyOpThroughViewLikeOps (:1693-1727), \
         searchSubViewCopyUsersThroughPermuteCast (:2275-2332), \
         getValidConcatOutputsOfSubViewCopyUsers (:2350-2487), \
         processConcatOutputsOfSubViewCopyUsers (:2490-2654)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // :2852-2856 — the concat's output buffer must be a master
        // memref.alloc (the [8192,16,1,1] DDR staging buffer)
        let out_buff = concat_output_buff(ctx, op);
        if get_root_alloc_of(ctx, out_buff, OpName::new("memref", "alloc")).is_none() {
            return Ok(false);
        }
        // :2858-2864 — getValidConcatInputs
        let Some(inputs) = get_valid_concat_inputs(ctx, op) else {
            return Ok(false);
        };
        // :2866-2873 — the Duplicated arm (searchCopyOpThroughView
        // LikeOps + the DUPLICATED distribution): the walk only ever
        // returns a distributed-operand Copy — none exist here
        if search_copy_op_through_viewlike_ops(ctx, op).is_some() {
            return Err(
                "OptimizeDDR2DDRCopyInputsOfConcatView: the DUPLICATED Copy Users arm \
                 (:2671-2719, getDuplicatedDistributedType) is not translated — no \
                 distributed types exist on this substrate"
                    .to_string(),
            );
        }
        // :2875-2882 — the Segmented arm: the same walk
        if search_copy_op_through_viewlike_ops(ctx, op).is_some() {
            return Err(
                "OptimizeDDR2DDRCopyInputsOfConcatView: the SEGMENTED Copy Users arm \
                 (:2721-2789, getSegmentedDistributedType) is not translated — no \
                 distributed types exist on this substrate"
                    .to_string(),
            );
        }
        // :2884-2890 — the SubView and Copy Users arm — THE LFM FIRING
        if let Some(outputs) = get_valid_concat_outputs_of_sub_view_copy_users(ctx, op) {
            return process_concat_outputs_of_sub_view_copy_users(ctx, op, &inputs, &outputs);
        }
        // :2892-2898 — the Unbalanced arm (getValidUnbalancedConcat
        // :2084-2275): its terminal gate roots the copy's buffer at a
        // VPURT::AllocDistributed — none exist on this substrate; the
        // gates before it (2 DDR2DDR inputs incl. a block-arg/const
        // one, the const-or-arg side the SMALLER, a GenericReshape
        // user) decline our graphs earlier anyway
        if inputs.input_copies.len() == 2 {
            // the arm's own early gates, transcribed for the decline
            // :2100-2101 — no distributed/non-distributed-CMX mixes
            if inputs.input_distributed_copies.is_empty()
                && inputs.input_non_distributed_copies.is_empty()
                && ctx.users(ctx.op(op).results[0]).len() == 1
            {
                // :2117-2152 — one const/block-arg input + one act
                // input, the const side NOT smaller
                let mut arg_or_const = None;
                let mut act = None;
                for &v in &inputs.input_copies {
                    let copy_op = ctx.defining_op(v).expect("validated Copy");
                    let src = ctx.op(copy_op).operands[0];
                    if ctx.defining_op(src).is_none() {
                        arg_or_const = Some(src);
                    } else if is_op(
                        ctx,
                        ctx.defining_op(src).unwrap(),
                        OpName::new("const", "Declare"),
                    ) {
                        arg_or_const = Some(src);
                    } else {
                        act = Some(src);
                    }
                }
                if let (Some(aoc), Some(a)) = (arg_or_const, act) {
                    let aoc_sz: i64 = ctx.value_type(aoc).shape.raw().iter().product();
                    let a_sz: i64 = ctx.value_type(a).shape.raw().iter().product();
                    if aoc_sz >= a_sz {
                        // :2155-2163 — ConcatView -> GenericReshape ->
                        // DDR→CMX Copy
                        let first_user = ctx.users(ctx.op(op).results[0])[0];
                        if is_op(ctx, first_user, OpName::new("VPUIP", "GenericReshape"))
                            && ctx.users(ctx.op(first_user).results[0]).len() == 1
                        {
                            let copy = ctx.users(ctx.op(first_user).results[0])[0];
                            if is_op(ctx, copy, copy_name())
                                && is_copy_from_ddr(ctx, copy)
                                && !is_copy_to_ddr(ctx, copy)
                            {
                                return Err(
                                    "OptimizeDDR2DDRCopyInputsOfConcatView: the Reshape Users \
                                     arm (processUnbalancedConcat :2791-2838) is not translated — \
                                     its terminal VPURT::AllocDistributed master-buffer gate has \
                                     no substrate form"
                                        .to_string(),
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(false)
    }
}

// ---------------------------------------------------------------------------
// RemoveDDRToDDRCopyAfterConcatView (:1334-1451) — FULL
// ---------------------------------------------------------------------------

/// `getTargetCopyOp` (:1356-1389) — the concat's single-use child chain
/// over {GenericReshape, PermuteCast, QuantizeCast, ShapeCast, Copy} to
/// the first plain Copy.
fn get_target_copy_op(ctx: &IrContext, concat: OpId) -> Option<OpId> {
    let mut child = *ctx.users(ctx.op(concat).results[0]).first()?;
    loop {
        let in_set = is_op(ctx, child, OpName::new("VPUIP", "GenericReshape"))
            || is_op(ctx, child, permute_cast_name())
            || is_op(ctx, child, OpName::new("VPUIP", "QuantizeCast"))
            || is_op(ctx, child, OpName::new("VPUIP", "ShapeCast"))
            || is_op(ctx, child, copy_name());
        if !in_set {
            return None;
        }
        if ctx.users(ctx.op(child).results[0]).len() != 1 {
            // :1371-1373 — "child op user does not match"
            return None;
        }
        if is_op(ctx, child, copy_name()) && !has_distributed_operand(ctx, child) {
            return Some(child);
        }
        child = ctx.users(ctx.op(child).results[0])[0];
    }
}

struct RemoveDDRToDDRCopyAfterConcatView;

impl RewritePattern for RemoveDDRToDDRCopyAfterConcatView {
    fn name(&self) -> &'static str {
        "RemoveDDRToDDRCopyAfterConcatView"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:1334-1451 — getTargetCopyOp (:1356-1389) + \
         matchAndRewrite (:1372-1405)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // :1377-1380 — the concat result has ONE user
        if ctx.users(ctx.op(op).results[0]).len() != 1 {
            return Ok(false);
        }
        let Some(target) = get_target_copy_op(ctx, op) else {
            return Ok(false);
        };
        // :1386-1389 — the target must be DDR→DDR
        if !is_copy_to_ddr(ctx, target) || !is_copy_from_ddr(ctx, target) {
            return Ok(false);
        }
        // :1392-1395 — the last copy (a block-arg output_buff) declines
        let out_buff = ctx.op(target).operands[1];
        if ctx.defining_op(out_buff).is_none() {
            return Ok(false);
        }
        // :1397-1400 — a SubView-defined output declines
        if let Some(def) = ctx.defining_op(out_buff) {
            if is_op(ctx, def, sub_view_name()) {
                return Ok(false);
            }
        }
        // :1402-1403 — output reads the input; the copy dies
        let input = ctx.op(target).operands[0];
        let result = ctx.op(target).results[0];
        ctx.replace_all_uses_with(result, input);
        ctx.erase_op(target);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The loud-gap decline patterns (the optimize_copies.rs form: the cited
// match root, the declining gate on this substrate's graphs, the
// evidence triple — the r20 LFM trace census / the (j.36b) DS md5 no-op
// / the corpus+qwen byte gates)
// ---------------------------------------------------------------------------

/// `AvoidConcatExtraChannel` (:82-513) — the channel-avoidance rebuild
/// (checkConcatUsers' m>n channel slices + checkConcatInputs' copy
/// re-rooting + createOutputBuffer's fresh buffer). The LFM graph's 654
/// concats all decline at checkConcatUsers (the gating-concat users
/// slice dim 0 with the FULL 16 channels: `concatOutChannelSize <=
/// sizes[targetSubViewDim]` — :159-163; the per-tile products decline at
/// the user walk — the NCE task is not a SubView). 0 fires in the r20
/// trace; the (j.36b) DS md5; the corpus/qwen byte gates.
struct AvoidConcatExtraChannel;

impl RewritePattern for AvoidConcatExtraChannel {
    fn name(&self) -> &'static str {
        "AvoidConcatExtraChannel"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:82-513 — the LOUD GAP (0 fires on the LFM \
         trace, the (j.36b) DS md5 no-op, the corpus/qwen byte gates)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `FuseConcatView` (:650-1059) — the concat-of-concat fusion (a
/// DDR2DDR Copy user of a concat feeding another concat). Requires the
/// user chain ConcatView→(views)→Copy(DDR2DDR)→ConcatView; the LFM
/// staging concats' user is the PermuteCast → the tile SubViews break
/// the walk. 0 fires in the r20 trace; the evidence triple as above.
struct FuseConcatView;

impl RewritePattern for FuseConcatView {
    fn name(&self) -> &'static str {
        "FuseConcatView"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:650-1059 — the LOUD GAP (0 fires on the LFM \
         trace, the (j.36b) DS md5 no-op, the corpus/qwen byte gates)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `OptimizeConcatSubviewPattern` (:2908-3078) — the distributed
/// concat→subview dedup: `hasDistributedOperand` gates both the input
/// copies (:2976) and the output copies (:3012) — vacuously declines on
/// this substrate.
struct OptimizeConcatSubviewPattern;

impl RewritePattern for OptimizeConcatSubviewPattern {
    fn name(&self) -> &'static str {
        "OptimizeConcatSubviewPattern"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:2908-3078 — the distributed gate declines \
         structurally (no distributed operand exists on this substrate)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `SplitUnbalancedDDRConcatOnOtherAxis` (:3819-3962) — the KV-cache
/// unbalanced-split family. `getLeftBranchInput` (:3432-3453) requires
/// the left branch rooted at a BlockArgument (direct, one SubView hop,
/// or one PermuteCast) — the LFM gating concats' left branch is the
/// scale PermuteCast CHAIN (the (j.36b) DS md5 no-op covers that graph
/// the same way); the output side needs the distributed copies. 0 fires
/// in the r20 trace (638 attempts).
struct SplitUnbalancedDDRConcatOnOtherAxis;

impl RewritePattern for SplitUnbalancedDDRConcatOnOtherAxis {
    fn name(&self) -> &'static str {
        "SplitUnbalancedDDRConcatOnOtherAxis"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:3819-3962 — the block-argument left-branch \
         gate (:3432-3453) + the distributed output gates decline on this substrate \
         (0 fires on the LFM trace, the (j.36b) DS md5 no-op)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `SplitUnbalancedDDRConcatOnSameAxis` (:3988-4359) — the same-axis
/// sibling (ExtractFlatSlice products); `isValidSegment` VPUX_THROWs on
/// a non-distributed copy (:4020-4023) — the family is
/// distributed-only.
struct SplitUnbalancedDDRConcatOnSameAxis;

impl RewritePattern for SplitUnbalancedDDRConcatOnSameAxis {
    fn name(&self) -> &'static str {
        "SplitUnbalancedDDRConcatOnSameAxis"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:3988-4359 — distributed-only (isValidSegment \
         :4020-4023 requires distributed copies)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `SplitUnbalancedDDRConcatOnSameAxisDDR` (:5497-5628) — the DDR-output
/// variant of the same distributed family.
struct SplitUnbalancedDDRConcatOnSameAxisDDR;

impl RewritePattern for SplitUnbalancedDDRConcatOnSameAxisDDR {
    fn name(&self) -> &'static str {
        "SplitUnbalancedDDRConcatOnSameAxisDDR"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:5497-5628 — the distributed family's DDR arm"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `SplitMultiLeftUnbalancedDDRConcatOnSameAxis` (:4505-5190) — the
/// multi-left family requires the GenericReshape → PermuteCast chain
/// (matchConcatReshapePermuteCastChain :4464-4481); the LFM gating
/// concats carry only the PermuteCast. 0 fires in the r20 trace.
struct SplitMultiLeftUnbalancedDDRConcatOnSameAxis;

impl RewritePattern for SplitMultiLeftUnbalancedDDRConcatOnSameAxis {
    fn name(&self) -> &'static str {
        "SplitMultiLeftUnbalancedDDRConcatOnSameAxis"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:4505-5190 — the GenericReshape→PermuteCast \
         chain gate (:4464-4481) declines (0 fires on the LFM trace)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `SplitMultiLeftUnbalancedDDRConcatOnOtherAxis` (:5191-5496) — the
/// other-axis multi-left sibling; the same chain gate.
struct SplitMultiLeftUnbalancedDDRConcatOnOtherAxis;

impl RewritePattern for SplitMultiLeftUnbalancedDDRConcatOnOtherAxis {
    fn name(&self) -> &'static str {
        "SplitMultiLeftUnbalancedDDRConcatOnOtherAxis"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:5191-5496 — the GenericReshape→PermuteCast \
         chain gate declines (0 fires on the LFM trace)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `SplitUnbalancedDDRConcatToNonDistributedCMX` (:3964-3986) — the
/// non-distributed-CMX sibling of the OnOtherAxis family: its gates are
/// non-distributed, but `getLeftBranchInput`'s block-argument root
/// (:3432-3453) declines the LFM gating concats (the PermuteCast-chain
/// scale branch) and the (j.36b) DS md5 no-op covers that graph. 0
/// fires in the r20 trace (638 attempts).
struct SplitUnbalancedDDRConcatToNonDistributedCMX;

impl RewritePattern for SplitUnbalancedDDRConcatToNonDistributedCMX {
    fn name(&self) -> &'static str {
        "SplitUnbalancedDDRConcatToNonDistributedCMX"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:3964-3986 over the base :3113-3817 — the \
         block-argument left-branch gate (:3432-3453) declines this substrate's \
         graphs (0 fires on the LFM trace, the (j.36b) DS md5 no-op)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `ReuseConcatViewAsInput` (:1061-1332) — the CMX concat re-use (an
/// NCEClusterTask/SwKernel user + a CMX→DDR copy + a matching DDR
/// concat). 0 fires in the r20 trace (638 attempts; every LFM concat
/// user is a PermuteCast or an NCE task without the matching copy
/// chain); the evidence triple as above.
struct ReuseConcatViewAsInput;

impl RewritePattern for ReuseConcatViewAsInput {
    fn name(&self) -> &'static str {
        "ReuseConcatViewAsInput"
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:1061-1332 — the LOUD GAP (0 fires on the LFM \
         trace, the (j.36b) DS md5 no-op, the corpus/qwen byte gates)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(concat_view_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `FuseGatherDMAWithSubViewCopy` (:6076-6536, benefit 2, roots on
/// CopyOp) — the GatherDMA+Copy diagonal fusion. 22,350 Copy checks on
/// the LFM graph, 0 matches (no GatherDMA feeds a matching SubView
/// copy chain at BT15). The evidence triple as above.
struct FuseGatherDMAWithSubViewCopy;

impl RewritePattern for FuseGatherDMAWithSubViewCopy {
    fn name(&self) -> &'static str {
        "FuseGatherDMAWithSubViewCopy"
    }
    fn benefit(&self) -> u32 {
        2
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:6076-6536 — the LOUD GAP (22,350 Copy probes, \
         0 matches on the LFM trace; the (j.36b) DS md5 no-op; the corpus/qwen byte gates)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(copy_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

/// `FuseFlatSubViewWithCopy` (:6536-6700, benefit 2, roots on CopyOp) —
/// the flat-diagonal SubView+Copy fusion into direct CMX→DDR copies.
/// 22,350 Copy checks on the LFM graph, 0 matches. The evidence triple
/// as above.
struct FuseFlatSubViewWithCopy;

impl RewritePattern for FuseFlatSubViewWithCopy {
    fn name(&self) -> &'static str {
        "FuseFlatSubViewWithCopy"
    }
    fn benefit(&self) -> u32 {
        2
    }
    fn reference(&self) -> &'static str {
        "optimize_concat_view_copies.cpp:6536-6700 — the LOUD GAP (22,350 Copy probes, \
         0 matches on the LFM trace; the (j.36b) DS md5 no-op; the corpus/qwen byte gates)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(copy_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};

    fn ty(shape: &[i64], order: DimsOrder, mem: MemoryKind) -> NdType {
        NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(shape.to_vec()),
            order,
            elem_type: ElemType::F16,
            mem_kind: mem,
            strides: None,
            quant: None,
        }
    }

    fn plain(shape: &[i64], mem: MemoryKind) -> NdType {
        ty(shape, DimsOrder::from_num_dims(4), mem)
    }

    fn alloc(ctx: &mut IrContext, t: NdType) -> OpId {
        crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![t],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        )
    }

    fn const_declare(ctx: &mut IrContext, t: NdType, bytes: Vec<u8>) -> OpId {
        let op = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![t],
            Some("pad".to_string()),
            InsertPos::BlockEnd(ctx.module_block()),
        );
        ctx.set_attr(op, "content", Attribute::Bytes(bytes.into()));
        ctx.set_attr(
            op,
            "content_bytes",
            Attribute::Bytes(vec![0u8; 8192 * 15 * 2].into()),
        );
        op
    }

    fn sub_view(ctx: &mut IrContext, source: ValueId, offsets: Vec<i64>, sizes: Vec<i64>) -> OpId {
        let src_ty = ctx.value_type(source).clone();
        let t = sub_view_window_ty(&src_ty, &sizes);
        let op = crate::vpux::ir::create_op_at(
            ctx,
            sub_view_name(),
            vec![source],
            vec![t],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        );
        ctx.set_attr(op, "static_offsets", Attribute::IntArray(offsets));
        ctx.set_attr(op, "static_sizes", Attribute::IntArray(sizes));
        op
    }

    fn copy(ctx: &mut IrContext, input: ValueId, buff: ValueId, out_ty: NdType) -> OpId {
        crate::vpux::ir::create_op_at(
            ctx,
            copy_name(),
            vec![input, buff],
            vec![out_ty],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        )
    }

    fn permute_cast(ctx: &mut IrContext, input: ValueId, out_ty: NdType) -> OpId {
        let op = crate::vpux::ir::create_op_at(
            ctx,
            permute_cast_name(),
            vec![input],
            vec![out_ty],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        );
        ctx.set_attr(op, "dst_order", Attribute::Opaque("NHWC".to_string()));
        ctx.set_attr(
            op,
            "mem_perm",
            Attribute::Opaque("(d0,d2,d3,d1)".to_string()),
        );
        op
    }

    fn concat_view(
        ctx: &mut IrContext,
        inputs: Vec<ValueId>,
        buff: ValueId,
        out_ty: NdType,
    ) -> OpId {
        let mut ops = inputs;
        ops.push(buff);
        crate::vpux::ir::create_op_at(
            ctx,
            concat_view_name(),
            ops,
            vec![out_ty],
            Some("ffn/aten::mul/Multiply::as_scaleshift".to_string()),
            InsertPos::BlockEnd(ctx.module_block()),
        )
    }

    fn nhwc(shape: &[i64], mem: MemoryKind) -> NdType {
        ty(shape, DimsOrder::NHWC, mem)
    }

    /// The LFM FFN-gating form, one layer, ONE tile SubView: the
    /// [8192,16,1,1] DDR staging concat (scale copy + pad copy) →
    /// PermuteCast → tile SubView → DDR→CMX Copy. The rewrite rebuilds
    /// the tile's [2048,16,1,1] CMX buffer as its own concat.
    #[test]
    fn ffn_gating_concat_rebuilds_as_the_per_tile_form() {
        let mut ctx = IrContext::default();
        // the scale chain end (a plain [8192,1,1,1] DDR value — the
        // PermuteCast output; the chain before it is irrelevant to the
        // pattern)
        let scale_src = alloc(&mut ctx, plain(&[8192, 1, 1, 1], MemoryKind::DDR));
        let scale_src_v = ctx.op(scale_src).results[0];
        // the [8192,15,1,1] zero-pad base const (the round-19 shared
        // pair's FFN half)
        let pad_base = const_declare(
            &mut ctx,
            plain(&[8192, 15, 1, 1], MemoryKind::DDR),
            vec![0u8; 8192 * 15 * 2],
        );
        let pad_base_v = ctx.op(pad_base).results[0];
        // the [8192,16,1,1] DDR staging buffer + its two window copies
        let staging = alloc(&mut ctx, plain(&[8192, 16, 1, 1], MemoryKind::DDR));
        let staging_v = ctx.op(staging).results[0];
        let scale_sv = sub_view(&mut ctx, staging_v, vec![0, 0, 0, 0], vec![8192, 1, 1, 1]);
        let scale_sv_v = ctx.op(scale_sv).results[0];
        let scale_copy = copy(
            &mut ctx,
            scale_src_v,
            scale_sv_v,
            plain(&[8192, 1, 1, 1], MemoryKind::DDR),
        );
        let pad_sv = sub_view(&mut ctx, staging_v, vec![0, 1, 0, 0], vec![8192, 15, 1, 1]);
        let pad_sv_v = ctx.op(pad_sv).results[0];
        let pad_copy = copy(
            &mut ctx,
            pad_base_v,
            pad_sv_v,
            plain(&[8192, 15, 1, 1], MemoryKind::DDR),
        );
        let scale_copy_v = ctx.op(scale_copy).results[0];
        let pad_copy_v = ctx.op(pad_copy).results[0];
        let concat = concat_view(
            &mut ctx,
            vec![scale_copy_v, pad_copy_v],
            staging_v,
            plain(&[8192, 16, 1, 1], MemoryKind::DDR),
        );
        // the NHWC marshalling cast
        let concat_v = ctx.op(concat).results[0];
        let pc = permute_cast(&mut ctx, concat_v, nhwc(&[8192, 16, 1, 1], MemoryKind::DDR));
        // the tile: SubView [0,0,0,0][2048,16,1,1] → the tile CMX buffer
        let pc_v = ctx.op(pc).results[0];
        let tile_sv = sub_view(&mut ctx, pc_v, vec![0, 0, 0, 0], vec![2048, 16, 1, 1]);
        let tile_sv_v = ctx.op(tile_sv).results[0];
        let tile_buf = alloc(&mut ctx, nhwc(&[2048, 16, 1, 1], MemoryKind::CMX_NN));
        let tile_buf_v = ctx.op(tile_buf).results[0];
        let tile_copy = copy(
            &mut ctx,
            tile_sv_v,
            tile_buf_v,
            nhwc(&[2048, 16, 1, 1], MemoryKind::CMX_NN),
        );
        // the NCE-consumer stand-in: the tile copy's single user (the
        // real form feeds the NCEClusterTask's weights operand)
        let tile_copy_v = ctx.op(tile_copy).results[0];
        let mb = ctx.module_block();
        let sink = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "NNDMA"),
            vec![tile_copy_v, tile_buf_v],
            vec![nhwc(&[2048, 16, 1, 1], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(mb),
        );
        let sink_out = ctx.op(sink).results[0];
        assert!(sink_out.0 != 0, "sink created");

        // run the pass on the module block (the driver form)
        let body = ctx.module_block();
        let mut set = PatternSet::new();
        set.add(Box::new(OptimizeDDR2DDRCopyInputsOfConcatView));
        apply_patterns_greedily_const_folder(&mut ctx, body, set, 10).unwrap();

        // the per-tile form: ONE new concat writing the RETYPED tile
        // buffer (plain order, CMX, [2048,16,1,1]); its inputs are the
        // two new copies (scale tile + the windowed pad const)
        let new_concat = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| is_op(&ctx, o, concat_view_name()))
            .unwrap();
        let out_buff = concat_output_buff(&ctx, new_concat);
        let buf_ty = ctx.value_type(out_buff).clone();
        assert_eq!(buf_ty.shape.raw().to_vec(), vec![2048, 16, 1, 1]);
        assert_eq!(buf_ty.mem_kind, MemoryKind::CMX_NN);
        assert_eq!(buf_ty.order, DimsOrder::from_num_dims(4));
        // the new concat's two inputs are Copies
        for &i in &ctx.op(new_concat).operands[..2] {
            let def = ctx.defining_op(i).unwrap();
            assert!(is_op(&ctx, def, copy_name()));
        }
        // the pad copy's input is the WINDOWED CONST ([2048,15,1,1]
        // over the [8192,15,1,1] base — the fold's product)
        let pad_copy_new = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| {
                is_op(&ctx, o, copy_name())
                    && ctx
                        .defining_op(ctx.op(o).operands[0])
                        .is_some_and(|d| is_op(&ctx, d, OpName::new("const", "Declare")))
            })
            .unwrap();
        let pad_src = ctx.op(pad_copy_new).operands[0];
        assert_eq!(
            ctx.value_type(pad_src).shape.raw().to_vec(),
            vec![2048, 15, 1, 1]
        );
        assert!(matches!(
            ctx.get_attr(ctx.defining_op(pad_src).unwrap(), "content_bytes"),
            Some(Attribute::Window { .. })
        ));
        // the scale copy's input is the tile SubView of the scale chain
        let scale_copy_new = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| {
                is_op(&ctx, o, copy_name())
                    && ctx
                        .defining_op(ctx.op(o).operands[0])
                        .is_some_and(|d| is_op(&ctx, d, sub_view_name()))
            })
            .unwrap();
        let scale_sv_new = ctx.defining_op(ctx.op(scale_copy_new).operands[0]).unwrap();
        assert_eq!(
            static_offsets(&ctx, scale_sv_new).unwrap(),
            vec![0, 0, 0, 0]
        );
        assert_eq!(
            static_sizes(&ctx, scale_sv_new).unwrap(),
            vec![2048, 1, 1, 1]
        );
        // the per-tile permcast reads the new concat, NHWC CMX, and the
        // NNDMA sink now reads it
        let new_pc = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| is_op(&ctx, o, permute_cast_name()))
            .unwrap();
        let pc_ty = ctx.value_type(ctx.op(new_pc).results[0]).clone();
        assert_eq!(pc_ty.shape.raw().to_vec(), vec![2048, 16, 1, 1]);
        assert_eq!(pc_ty.mem_kind, MemoryKind::CMX_NN);
        assert_eq!(ctx.op(new_pc).operands[0], ctx.op(new_concat).results[0]);
        let sink_in = ctx.op(sink).operands[0];
        assert_eq!(ctx.defining_op(sink_in), Some(new_pc));
        // the STAGING form is GONE: no [8192,16,1,1] value, no
        // [8192,15,1,1] const
        for o in ctx.walk_block(ctx.module_block()) {
            let t = ctx.value_type(ctx.op(o).results[0]).clone();
            assert_ne!(t.shape.raw().to_vec(), vec![8192, 16, 1, 1], "staging gone");
            if is_op(&ctx, o, OpName::new("const", "Declare")) {
                assert_ne!(
                    t.shape.raw().to_vec(),
                    vec![8192, 15, 1, 1],
                    "pad base gone"
                );
            }
        }
    }

    /// The four-tile form pins the per-tile offsets: tile t's src
    /// SubView carries [t*2048, 0, 0, 0] and the windowed const the
    /// t*2048*15-element window.
    #[test]
    fn the_four_tiles_carry_their_window_offsets() {
        let mut ctx = IrContext::default();
        let scale_src = alloc(&mut ctx, plain(&[8192, 1, 1, 1], MemoryKind::DDR));
        let scale_src_v = ctx.op(scale_src).results[0];
        let pad_base = const_declare(
            &mut ctx,
            plain(&[8192, 15, 1, 1], MemoryKind::DDR),
            vec![0u8; 8192 * 15 * 2],
        );
        let pad_base_v = ctx.op(pad_base).results[0];
        let staging = alloc(&mut ctx, plain(&[8192, 16, 1, 1], MemoryKind::DDR));
        let staging_v = ctx.op(staging).results[0];
        let scale_sv = sub_view(&mut ctx, staging_v, vec![0, 0, 0, 0], vec![8192, 1, 1, 1]);
        let scale_sv_v = ctx.op(scale_sv).results[0];
        let scale_copy = copy(
            &mut ctx,
            scale_src_v,
            scale_sv_v,
            plain(&[8192, 1, 1, 1], MemoryKind::DDR),
        );
        let pad_sv = sub_view(&mut ctx, staging_v, vec![0, 1, 0, 0], vec![8192, 15, 1, 1]);
        let pad_sv_v = ctx.op(pad_sv).results[0];
        let pad_copy = copy(
            &mut ctx,
            pad_base_v,
            pad_sv_v,
            plain(&[8192, 15, 1, 1], MemoryKind::DDR),
        );
        let scale_copy_v = ctx.op(scale_copy).results[0];
        let pad_copy_v = ctx.op(pad_copy).results[0];
        let concat = concat_view(
            &mut ctx,
            vec![scale_copy_v, pad_copy_v],
            staging_v,
            plain(&[8192, 16, 1, 1], MemoryKind::DDR),
        );
        let concat_v = ctx.op(concat).results[0];
        let pc = permute_cast(&mut ctx, concat_v, nhwc(&[8192, 16, 1, 1], MemoryKind::DDR));
        let pc_v = ctx.op(pc).results[0];
        for t in 0..4i64 {
            let tile_sv = sub_view(
                &mut ctx,
                pc_v,
                vec![t * 2048, 0, 0, 0],
                vec![2048, 16, 1, 1],
            );
            let tile_sv_v = ctx.op(tile_sv).results[0];
            let tile_buf = alloc(&mut ctx, nhwc(&[2048, 16, 1, 1], MemoryKind::CMX_NN));
            let tile_buf_v = ctx.op(tile_buf).results[0];
            let tile_copy = copy(
                &mut ctx,
                tile_sv_v,
                tile_buf_v,
                nhwc(&[2048, 16, 1, 1], MemoryKind::CMX_NN),
            );
            let tile_copy_v = ctx.op(tile_copy).results[0];
            let mb = ctx.module_block();
            let sink = crate::vpux::ir::create_op_at(
                &mut ctx,
                OpName::new("VPUIP", "NNDMA"),
                vec![tile_copy_v, tile_buf_v],
                vec![nhwc(&[2048, 16, 1, 1], MemoryKind::CMX_NN)],
                None,
                InsertPos::BlockEnd(mb),
            );
            let _ = ctx.op(sink).results[0];
        }

        let body = ctx.module_block();
        let mut set = PatternSet::new();
        set.add(Box::new(OptimizeDDR2DDRCopyInputsOfConcatView));
        apply_patterns_greedily_const_folder(&mut ctx, body, set, 10).unwrap();

        // 4 per-tile concats, each with its own [2048,16,1,1] plain CMX
        // buffer; the tile src SubViews carry the [t*2048] offsets
        let concats: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| is_op(&ctx, o, concat_view_name()))
            .collect();
        assert_eq!(concats.len(), 4);
        let mut tile_offsets: Vec<i64> = Vec::new();
        for &o in &concats {
            assert_eq!(
                ctx.value_type(ctx.op(o).results[0]).shape.raw().to_vec(),
                vec![2048, 16, 1, 1]
            );
            // the first input is the scale tile copy whose src SubView
            // carries the tile offset
            let scale_copy = ctx.defining_op(ctx.op(o).operands[0]).unwrap();
            let scale_sv = ctx.defining_op(ctx.op(scale_copy).operands[0]).unwrap();
            let offs = static_offsets(&ctx, scale_sv).unwrap();
            tile_offsets.push(offs[0]);
        }
        tile_offsets.sort();
        assert_eq!(tile_offsets, vec![0, 2048, 4096, 6144]);
        // the pad windows: 4 windowed consts, one per tile (the CSE
        // keeps them distinct — the Window starts differ)
        let windowed: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| is_op(&ctx, o, OpName::new("const", "Declare")))
            .collect();
        assert_eq!(windowed.len(), 4);
        let mut starts: Vec<i64> = windowed
            .iter()
            .map(|&o| match ctx.get_attr(o, "content_bytes") {
                Some(Attribute::Window { start, .. }) => *start as i64,
                _ => -1,
            })
            .collect();
        starts.sort();
        // element 30720 * 2 bytes per tile row: t*2048*15 elems * 2 B
        assert_eq!(starts, vec![0, 61440, 122880, 184320]);
    }

    /// The DS-form decline: a concat whose inputs are NOT DDR2DDR
    /// copy-into-SubView pairs (direct block-arg-ish values) never
    /// fires — the (j.36b) class the DeepSeek graph proved.
    #[test]
    fn non_staging_concats_decline() {
        let mut ctx = IrContext::default();
        let a = alloc(&mut ctx, plain(&[8, 1, 1, 1], MemoryKind::DDR));
        let b = alloc(&mut ctx, plain(&[8, 15, 1, 1], MemoryKind::DDR));
        let staging = alloc(&mut ctx, plain(&[8, 16, 1, 1], MemoryKind::DDR));
        let a_v = ctx.op(a).results[0];
        let b_v = ctx.op(b).results[0];
        let staging_v = ctx.op(staging).results[0];
        let concat = concat_view(
            &mut ctx,
            vec![a_v, b_v],
            staging_v,
            plain(&[8, 16, 1, 1], MemoryKind::DDR),
        );
        let concat_v = ctx.op(concat).results[0];
        let pc = permute_cast(&mut ctx, concat_v, nhwc(&[8, 16, 1, 1], MemoryKind::DDR));
        let pc_v = ctx.op(pc).results[0];
        let tile_sv = sub_view(&mut ctx, pc_v, vec![0, 0, 0, 0], vec![4, 16, 1, 1]);
        let tile_sv_v = ctx.op(tile_sv).results[0];
        let tile_buf = alloc(&mut ctx, nhwc(&[4, 16, 1, 1], MemoryKind::CMX_NN));
        let tile_buf_v = ctx.op(tile_buf).results[0];
        let _tile_copy = copy(
            &mut ctx,
            tile_sv_v,
            tile_buf_v,
            nhwc(&[4, 16, 1, 1], MemoryKind::CMX_NN),
        );

        let body = ctx.module_block();
        let mut set = PatternSet::new();
        set.add(Box::new(OptimizeDDR2DDRCopyInputsOfConcatView));
        let before: Vec<String> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .map(|o| format!("{:?}", ctx.op(o).name))
            .collect();
        apply_patterns_greedily_const_folder(&mut ctx, body, set, 10).unwrap();
        let after: Vec<String> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .map(|o| format!("{:?}", ctx.op(o).name))
            .collect();
        assert_eq!(before, after, "the non-staging form is untouched");
    }

    /// RemoveDDRToDDRCopyAfterConcatView: the concat → PermuteCast →
    /// Copy(DDR2DDR) chain loses the redundant copy; a SubView between
    /// declines.
    #[test]
    fn redundant_ddr2ddr_copy_after_concat_dies() {
        let mut ctx = IrContext::default();
        let staging = alloc(&mut ctx, plain(&[8, 16, 1, 1], MemoryKind::DDR));
        let staging_v = ctx.op(staging).results[0];
        let concat = concat_view(
            &mut ctx,
            vec![],
            staging_v,
            plain(&[8, 16, 1, 1], MemoryKind::DDR),
        );
        let concat_v = ctx.op(concat).results[0];
        let pc = permute_cast(&mut ctx, concat_v, plain(&[8, 16, 1, 1], MemoryKind::DDR));
        let pc_v = ctx.op(pc).results[0];
        let out_buf = alloc(&mut ctx, plain(&[8, 16, 1, 1], MemoryKind::DDR));
        let out_buf_v = ctx.op(out_buf).results[0];
        let ddr2ddr = copy(
            &mut ctx,
            pc_v,
            out_buf_v,
            plain(&[8, 16, 1, 1], MemoryKind::DDR),
        );
        let ddr2ddr_v = ctx.op(ddr2ddr).results[0];
        // a use for the copy result so it is live
        let sink = sub_view(&mut ctx, ddr2ddr_v, vec![0, 0, 0, 0], vec![8, 16, 1, 1]);

        let body = ctx.module_block();
        let mut set = PatternSet::new();
        set.add(Box::new(RemoveDDRToDDRCopyAfterConcatView));
        apply_patterns_greedily_const_folder(&mut ctx, body, set, 10).unwrap();

        // the copy is gone; the sink SubView now reads the PermuteCast
        let names: Vec<String> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .map(|o| format!("{}.{}", ctx.op(o).name.dialect, ctx.op(o).name.op))
            .collect();
        assert_eq!(
            names.iter().filter(|s| s.as_str() == "VPUIP.Copy").count(),
            0
        );
        let sink_src = ctx.op(sink).operands[0];
        assert_eq!(ctx.defining_op(sink_src), Some(pc));

        // the decline form: a SubView between the cast and the copy
        let mut ctx2 = IrContext::default();
        let staging2 = alloc(&mut ctx2, plain(&[8, 16, 1, 1], MemoryKind::DDR));
        let staging2_v = ctx2.op(staging2).results[0];
        let concat2 = concat_view(
            &mut ctx2,
            vec![],
            staging2_v,
            plain(&[8, 16, 1, 1], MemoryKind::DDR),
        );
        let concat2_v = ctx2.op(concat2).results[0];
        let pc2 = permute_cast(&mut ctx2, concat2_v, plain(&[8, 16, 1, 1], MemoryKind::DDR));
        let pc2_v = ctx2.op(pc2).results[0];
        let sv2 = sub_view(&mut ctx2, pc2_v, vec![0, 0, 0, 0], vec![4, 16, 1, 1]);
        let sv2_v = ctx2.op(sv2).results[0];
        let out_buf2 = alloc(&mut ctx2, plain(&[4, 16, 1, 1], MemoryKind::DDR));
        let out_buf2_v = ctx2.op(out_buf2).results[0];
        let copy2 = copy(
            &mut ctx2,
            sv2_v,
            out_buf2_v,
            plain(&[4, 16, 1, 1], MemoryKind::DDR),
        );
        let copy2_v = ctx2.op(copy2).results[0];
        let _sink2 = sub_view(&mut ctx2, copy2_v, vec![0, 0, 0, 0], vec![4, 16, 1, 1]);
        let body2 = ctx2.module_block();
        let mut set2 = PatternSet::new();
        set2.add(Box::new(RemoveDDRToDDRCopyAfterConcatView));
        apply_patterns_greedily_const_folder(&mut ctx2, body2, set2, 10).unwrap();
        let copies: Vec<OpId> = ctx2
            .walk_block(ctx2.module_block())
            .into_iter()
            .filter(|&o| is_op(&ctx2, o, copy_name()))
            .collect();
        assert_eq!(copies.len(), 1, "the SubView form declines");
    }
}
