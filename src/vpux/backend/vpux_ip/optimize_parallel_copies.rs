//! OptimizeParallelCopies — translated 1:1
//! (dialect/VPUIP/transforms/passes/optimize_parallel_copies.cpp,
//! 1460 l at the pinned checkout 0ce4ad625; the third member of the
//! optimize-copies sub-pipeline, dialect/VPUIP/transforms/pipelines.cpp:75
//! — `createOptimizeParallelCopiesPass(options.enableOptimizeConstCopies,
//! log)`, the option defaulting TRUE, pipelines_options.hpp:16-17).
//!
//! THE zdec2 8-vs-2 COS/SIN OWNER (the zdec9 report's view-composition
//! root): the "ParentOp -> CopyOp" arm fuses the sibling copies of one
//! shared input value — the FIRST copy in IR order becomes the root,
//! every equivalent sibling's output buffer and result are RAUW'd to
//! the root's, and the sibling copies die with their (now use-free)
//! allocs (the reference's 197_664→665 dump: 58→52 Copy ops, 90→84
//! memref.allocs). The zdec2 cascade (the constant band's DMA-task-
//! ordered slots, mapped_inference lists, WLM pages, the barrier
//! count) re-derives from this fusion.
//!
//! MILE-32: **the SubView-parent arm TRANSLATED** — the −1,676-copy
//! gap (the largest copy-class owner, (j.36b)(3)): the reference's
//! member boundary on the LLM removes −1708 copies/−1708 allocs at
//! BT17 where ours removed −28; the residual was this arm, which the
//! corpus-scoped pass declined ("no corpus copy at this position has
//! a SubView-defined input" — the LLM's sliced/tiled weights DO).
//! Translated now, with every gate the arm's fusion decision reads:
//! - `isCopyFusable`'s SubView branch :407-425 — `hasSiblingCopyFusable`
//!   over the SubView SOURCE's users (the E#116963 SubView-sibling arm
//!   :261-282: the sibling SubView's LAST child must be a Copy with
//!   equal static offsets+sizes) + the `isBeneficialToKeepCopy`
//!   full-buffer-reload decline (:126-251, cached per source value in
//!   `_fullBufferReloadCopyCache` :89).
//! - `isBeneficialToKeepCopy` :126-251 — the repeated-cycle detector
//!   (sort by IR order, one-use SubView→Copy pairs, adjacent-duplicate
//!   rejection, the commonRangeLengths suffix DP, the A-B-A-B cycle
//!   scan) + `repeatedRangeExceedsCmx` :176-192 (every cycle copy
//!   CMX_NN; `calculateAlignedBuffersMemoryRequirement` ≥
//!   `getTotalCMXSize`).
//! - the rewrite's "SharedBuffer -> ParentOp(SubView) -> CopyOp" arm
//!   :884-925 — the sibling SubViews with the same static ranges
//!   (`isSubViewSameFunc` :463-471), the sibling copy (its result's
//!   FIRST user), `areEquivalentCopies` + `isWithinCostDistance` +
//!   `isIdenticalCopyOp`, the output-buff RAUW
//!   (`updateSiblingCopyOutputBuff` :858-871), the SubView/copy result
//!   RAUWs, the double erasure, the three moveBefore fixup loops.
//! - THE COST-DISTANCE GATES the arm is fused under (the recorded
//!   (j.36) gap — the LLM's copy users ARE NCE CONVs, so the gates are
//!   LIVE here, not vacuous): `getDistanceMap` :997-1021 (the
//!   NCEClusterTask/SW.Kernel IR-order position map),
//!   `getComputeOpPosition` :94-114, `getSiblingEltwise` :519-557
//!   (hasEltwiseUser), `isWithinCostDistance` :794-856 (the
//!   COMPUTE_OP_DISTANCE_COST=3 gate + the two-axis gate with the
//!   mutable newRootCopyOp/prevCopyOp reassignment :816-818),
//!   `isTilingOnTwoAxis` :757-789 + `checkSiblingCopies` :589-755 (the
//!   consecutive-CONV positions test `arePositionsConsecutive`
//!   :558-587 — NPU40XX is not VPUX3XXX, ratio ≥ 0.9 — and the
//!   DynamicDequantConvVF weights-tiling matcher :614-676), and the
//!   tiled-sibling machinery `getTiledSiblingOps` :1024-1143 +
//!   `getNearestDistanceForTiledOps` :1145-1192 (the
//!   `_tiledOpNearestDistances` map, sorted by IR position for
//!   determinism :1165-1173). `_twoAxisTilingCache` :88 persists
//!   across rewrites exactly as the mutable DenseSet does.
//!
//! Line citations below are the PINNED-CHECKOUT numbers (the file at
//! 0ce4ad625 / content 37a2ec119, 1460 l); the pre-mile-32 module
//! header cited a near-revision with a ~23-line drift — re-verified
//! against the pinned checkout.
//!
//! ORDERING MODEL (the users()/use-list divergence, recorded): MLIR
//! iterates a value's uses most-recent-first; our `uses` Vec is
//! append-ordered (oldest first). Every `*users.begin()` pick here
//! reads `users()[0]` and every `to_vector(users).back()` reads
//! `users().last()` — the established codebase precedent (mile-31's
//! reference-exact −364 went through the same picks). The LLM census
//! is the arbiter; a begin/back flip is the first divergence lever if
//! the member delta misses.
//!
//! RECORDED GAPS (each declines, never silently mutates):
//! - `ParallelToDDRCopiesRewriter` :1194-1273 and `SplatConstRewriter`
//!   :1280-1433: the →DDR fusion root requires a plain-alloc
//!   output_buff shared by same-input siblings, the splat root
//!   requires sub-byte weights (the substrate weights are f16) — the
//!   (j.36) corpus declines hold; the LLM arbiter is the BT17 census
//!   (a −1708 Copy/alloc delta with no unexpected →DDR side effects).
//! - the distributed arms (`hasDistributedOperand`, the cluster-copy
//!   RAUW conditional :946-955, the distributed SubView comparison
//!   :489-492): unreachable on the substrate (the 1-tile oracle — no
//!   value is distributed); `isClusterCopy` is constantly false.

use crate::vpux::backend::vpux_ip::ops::is_pure_view_op;
use crate::vpux::ir::{Attribute, IrContext, MemoryKind, OpId, ValueDef, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};
use std::collections::{BTreeSet, HashMap};

const PASS: &str = "VPUIP.OptimizeParallelCopies";

/// pipelines_options.hpp:16-17 — `optimize-const-copies`, init(true).
const ENABLE_OPTIMIZE_CONST_COPIES: bool = true;

/// :52 COMPUTE_OP_DISTANCE_COST — fuse only when the sibling's compute
/// op is within 3 steps of the previous compute op.
const COMPUTE_OP_DISTANCE_COST: i64 = 3;
/// :53 TWO_AXIS_DISTANCE_COST.
const TWO_AXIS_DISTANCE_COST: i64 = 2;

/// VPUIP::NCETaskType (ops.td) — CONV / ELTWISE.
const TASK_CONV: i64 = 0;
const TASK_ELTWISE: i64 = 4;

/// `VPU::getTotalCMXSize` — the trace-pinned effective CMX on the
/// NPU40XX oracle (attributes.cpp:147-160; the same constant
/// optimize_subview_copies.rs / cmx_concat.rs carry).
const TOTAL_CMX_SIZE: i64 = 1_471_472;

/// `calculateAlignedBuffersMemoryRequirement` (const_utils.cpp:475-483)
/// on ArchKind::NPU40XX: offsetAlignment =
/// getAddressAlignmentForSwizzling(SWIZZLING_KEY_5, NPU40XX) =
/// 16384 × archMultiplier(2) (swizzling_utils.cpp:25-36), sizeAlignment
/// = SWIZZLING_SIZE_ALIGNMENT_VPUX40XX = 1024 (swizzling_utils.hpp:32).
const CMX_OFFSET_ALIGNMENT: i64 = 32_768;
const CMX_SIZE_ALIGNMENT: i64 = 1_024;

/// :513/:538 — std::numeric_limits<uint32_t>::max().
const INVALID_POSITION: u32 = u32::MAX;

pub struct OptimizeParallelCopiesPass;

impl Pass for OptimizeParallelCopiesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_parallel_copies.cpp (1460 l) — ParallelCopiesRewriter's \
         ParentOp->CopyOp + SubView-parent sibling fusions (the zdec2 8-vs-2 cos/sin owner; the LLM -1708 \
         copy/alloc owner, mile-32)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // :1435-1450 safeRunOnFunc — the maps are built ONCE per pass
        // (positions fixed at entry; the rewrites only move/erase ops,
        // and the reference never rebuilds them either), then the
        // patterns apply greedily to fixpoint.
        let compute_op_position = get_distance_map(ctx);
        let maps = DistanceMaps {
            tiled_op_nearest_distances: get_nearest_distance_for_tiled_ops(
                ctx,
                &compute_op_position,
            ),
            compute_op_position,
        };
        let mut state = RewriterState::default();
        loop {
            let copies: Vec<OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| {
                    let d = ctx.op(o);
                    d.name.dialect == "VPUIP" && d.name.op == "Copy" && d.operands.len() >= 2
                })
                .collect();
            let mut changed = false;
            for &c in &copies {
                // the tombstone guard: an earlier iteration's rewrite can
                // erase a snapshot entry (the arena drops a detached op's
                // operands/results)
                if ctx.op(c).block.is_none() {
                    continue;
                }
                // :452-454 — a use-free result never matches
                if ctx.users(ctx.op(c).results[0]).is_empty() {
                    continue;
                }
                // :457-459 isCopyFusable
                if !is_copy_fusable(ctx, &mut state, c) {
                    continue;
                }
                changed |= parallel_copies_rewrite(ctx, &maps, &mut state, c)?;
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }
}

/// The pass-wide rewriter state — the mutable members of
/// `ParallelCopiesRewriter` (:88-89) that persist across
/// matchAndRewrite calls inside one greedy application.
struct RewriterState {
    /// `_twoAxisTilingCache` (:88) — copies declined by the two-axis
    /// distance gate; blocks isCopyFusable (:432-436) and short-
    /// circuits isTilingOnTwoAxis (:763-767).
    two_axis_cache: Vec<OpId>,
    /// `_fullBufferReloadCopyCache` (:89) — isBeneficialToKeepCopy,
    /// memoized per SubView source value.
    reload_cache: Vec<(ValueId, bool)>,
}

impl Default for RewriterState {
    fn default() -> Self {
        RewriterState {
            two_axis_cache: Vec::new(),
            reload_cache: Vec::new(),
        }
    }
}

/// `getDistanceMap` + `getNearestDistanceForTiledOps` (:1439-1440) —
/// the pass-entry maps, shared by every rewriter call.
struct DistanceMaps {
    compute_op_position: HashMap<OpId, u32>,
    tiled_op_nearest_distances: HashMap<u32, Option<u32>>,
}

/// The per-matchAndRewrite mutable locals of `isWithinCostDistance`
/// (:511-515, :794-856) — the cost-gate state and the fusion root it
/// can reassign (:816-818).
struct CostState {
    /// :792 hasEltwiseUser = getSiblingEltwise(originCopyOp).
    has_eltwise_user: bool,
    origin: OpId,
    prev_compute_pos: u32,
    prev_copy: Option<OpId>,
    /// newRootCopyOp — starts at the origin, reassigned by the eltwise
    /// cost gate (:817).
    new_root: OpId,
    prev_compute_pos_4two: u32,
}

// ---------------------------------------------------------------------------
// The compute-position maps (:94-136, :997-1192)
// ---------------------------------------------------------------------------

/// `getDistanceMap` (:997-1021) — NCEClusterTask + SW.Kernel ops in
/// IR (pre-order walk) position order.
fn get_distance_map(ctx: &IrContext) -> HashMap<OpId, u32> {
    let mut map = HashMap::new();
    let mut pos = 0u32;
    for op in ctx.walk_block(ctx.module_block()) {
        let n = &ctx.op(op).name;
        if (n.dialect == "VPUIP" && n.op == "NCEClusterTask")
            || (n.dialect == "VPUIP" && n.op == "SW.Kernel")
        {
            map.insert(op, pos);
            pos += 1;
        }
    }
    map
}

/// `getComputeOpPosition` (:94-114) — the closest (min-position) user
/// of `op` that is an in-place ELTWISE or a CONV NCEClusterTask.
fn get_compute_op_position(ctx: &IrContext, maps: &DistanceMaps, op: OpId) -> Option<u32> {
    let mut minimum = INVALID_POSITION;
    for &r in &ctx.op(op).results.clone() {
        for &user in &ctx.users(r) {
            if !is_nce_task(ctx, user) {
                continue;
            }
            let tt = nce_task_type(ctx, user);
            let inplace = matches!(
                ctx.get_attr(user, "is_inplace"),
                Some(Attribute::Bool(true))
            );
            if !((tt == Some(TASK_ELTWISE) && inplace) || tt == Some(TASK_CONV)) {
                continue;
            }
            let Some(&p) = maps.compute_op_position.get(&user) else {
                // :102-103 VPUX_THROW_WHEN — unreachable for live users
                // (the map covers every compute op at pass entry)
                continue;
            };
            if p < minimum {
                minimum = p;
            }
        }
    }
    (minimum != INVALID_POSITION).then_some(minimum)
}

/// `getNearestDistanceForTiledOps` (:1145-1192) — for every compute-op
/// position, the nearest sibling distance of its tiled-sibling set.
fn get_nearest_distance_for_tiled_ops(
    ctx: &IrContext,
    compute_op_position: &HashMap<OpId, u32>,
) -> HashMap<u32, Option<u32>> {
    // :1165-1173 — sort by IR position for determinism (DenseMap
    // pointer-hash order varies across runs; the sort makes overlapping
    // sibling sets resolve identically).
    let mut sorted: Vec<(OpId, u32)> = compute_op_position.iter().map(|(&o, &p)| (o, p)).collect();
    sorted.sort_by_key(|&(_, p)| p);

    let mut result: HashMap<u32, Option<u32>> = HashMap::new();
    let mut processed: BTreeSet<u32> = BTreeSet::new();
    for (op, pos) in sorted {
        if processed.contains(&pos) {
            continue;
        }
        let sibling_set = get_tiled_sibling_ops(ctx, compute_op_position, op);
        // :1150-1163 findNearestDistance
        let nearest = find_nearest_distance(&sibling_set);
        for &s in &sibling_set {
            result.insert(s, nearest);
            processed.insert(s);
        }
    }
    // :1187-1190 — every compute op is its own sibling (:1045), so the
    // map covers the position space exactly.
    assert_eq!(
        result.len(),
        compute_op_position.len(),
        "Missing some compute ops in nearestDistanceForTiledOp map"
    );
    result
}

/// :1150-1163 — nullopt for singleton sets, else the min adjacent gap.
fn find_nearest_distance(set: &BTreeSet<u32>) -> Option<u32> {
    if set.len() <= 1 {
        return None;
    }
    let pos_list: Vec<u32> = set.iter().copied().collect();
    let mut nearest = u32::MAX;
    for pair in pos_list.windows(2) {
        let dist = pair[1].abs_diff(pair[0]);
        if dist < nearest {
            nearest = dist;
        }
    }
    Some(nearest)
}

/// `getTiledSiblingOps` (:1024-1143) — the tiled-sibling position set
/// of compute op `op`: sibling compute ops reading (a copy of) the
/// same sliced/unsliced source at the SAME operand index.
fn get_tiled_sibling_ops(
    ctx: &IrContext,
    compute_op_position: &HashMap<OpId, u32>,
    op: OpId,
) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    if let Some(&own) = compute_op_position.get(&op) {
        set.insert(own);
    }
    let operand_idx_of = |arg_index: usize| arg_index;
    for (arg_index, &operand) in ctx.op(op).operands.clone().iter().enumerate() {
        let operand_idx = operand_idx_of(arg_index);
        // :1050-1053 — the operand must be defined by a Copy
        let Some(copy_op) = ctx.defining_op(operand) else {
            continue;
        };
        if !is_copy(ctx, copy_op) {
            continue;
        }
        // :1056-1061 — walk the copy's input through view-likes
        let orig_input = ctx.op(copy_op).operands[0];
        let mut input = orig_input;
        loop {
            let Some(def) = ctx.defining_op(input) else {
                break;
            };
            let n = &ctx.op(def).name;
            if n.dialect == "VPUIP" && (n.op == "GenericReshape" || n.op == "PermuteCast") {
                input = ctx.op(def).operands[0];
            } else {
                break;
            }
        }
        let input_def = ctx.defining_op(input);
        if let Some(sub_view_op) = input_def.filter(|&o| is_subview(ctx, o)) {
            // :1062-1115 — the SubView pattern: the source's SubView
            // children, each walked through view-likes to its copy
            let source = ctx.op(sub_view_op).operands[0];
            let mut sibling_copy_ops: Vec<OpId> = Vec::new();
            for &sibling in &ctx.users(source) {
                if !is_subview(ctx, sibling) {
                    continue;
                }
                // :1077-1080 — op-level use checks
                if op_use_empty(ctx, sibling) || has_multi_branches(ctx, sibling) {
                    continue;
                }
                // :1083 — currentOp = the sibling's first result user
                let sib_users = ctx.users(ctx.op(sibling).results[0]);
                if sib_users.is_empty() {
                    continue;
                }
                let mut current = sib_users[0];
                // :1084-1087 — walk view-likes while single-use
                loop {
                    let n = ctx.op(current).name.clone();
                    let is_vl =
                        n.dialect == "VPUIP" && (n.op == "GenericReshape" || n.op == "PermuteCast");
                    if !is_vl || !op_has_one_use(ctx, current) {
                        break;
                    }
                    let nexts = ctx.users(ctx.op(current).results[0]);
                    if nexts.is_empty() {
                        break;
                    }
                    current = nexts[0];
                }
                if is_copy(ctx, current) {
                    sibling_copy_ops.push(current);
                    continue;
                }
                for &user in &op_users(ctx, current) {
                    if is_copy(ctx, user) {
                        sibling_copy_ops.push(user);
                    }
                }
            }
            for sibling_copy in sibling_copy_ops {
                if op_use_empty(ctx, sibling_copy) || has_multi_branches(ctx, sibling_copy) {
                    continue;
                }
                // :1105-1107 — the copy's FIRST use, same operand index
                let Some((sibling_compute, idx)) = first_op_use(ctx, sibling_copy) else {
                    continue;
                };
                if idx != operand_idx
                    || !is_same_task_type(ctx, sibling_compute, op)
                    || sibling_compute == op
                {
                    continue;
                }
                if let Some(&p) = compute_op_position.get(&sibling_compute) {
                    set.insert(p);
                }
            }
        } else {
            // :1116-1140 — the plain pattern: sibling copies of the
            // same input value
            for &sibling in &ctx.users(orig_input) {
                if sibling == copy_op
                    || !is_copy(ctx, sibling)
                    || op_use_empty(ctx, sibling)
                    || has_multi_branches(ctx, sibling)
                {
                    continue;
                }
                let Some((sibling_compute, idx)) = first_op_use(ctx, sibling) else {
                    continue;
                };
                if idx != operand_idx || ctx.op(sibling_compute).name != ctx.op(op).name {
                    continue;
                }
                if let Some(&p) = compute_op_position.get(&sibling_compute) {
                    set.insert(p);
                }
            }
        }
    }
    set
}

/// :1029-1042 isSameTaskType — NCE pair: equal task types; SW pair:
/// equal kernel entry names.
fn is_same_task_type(ctx: &IrContext, op1: OpId, op2: OpId) -> bool {
    let (n1, n2) = (ctx.op(op1).name.clone(), ctx.op(op2).name.clone());
    let nce1 = n1.dialect == "VPUIP" && n1.op == "NCEClusterTask";
    let nce2 = n2.dialect == "VPUIP" && n2.op == "NCEClusterTask";
    if nce1 && nce2 {
        return nce_task_type(ctx, op1) == nce_task_type(ctx, op2);
    }
    let sw1 = n1.dialect == "VPUIP" && n1.op == "SW.Kernel";
    let sw2 = n2.dialect == "VPUIP" && n2.op == "SW.Kernel";
    if sw1 && sw2 {
        return match (kernel_entry_name(ctx, op1), kernel_entry_name(ctx, op2)) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        };
    }
    false
}

// ---------------------------------------------------------------------------
// isBeneficialToKeepCopy (:126-251) + the CMX alignment arithmetic
// ---------------------------------------------------------------------------

/// `isBeneficialToKeepCopy` (:126-251) — true when the SubView→Copy
/// group contains a repeated full-buffer cycle whose first pass
/// already needs the whole CMX (reloading beats spilling).
fn is_beneficial_to_keep_copy(
    ctx: &IrContext,
    parent_op_users: &[OpId],
    _origin_copy: OpId,
) -> bool {
    // :127-129
    if parent_op_users.is_empty() {
        return false;
    }
    // :131-134 — sort by IR order
    let mut sorted = parent_op_users.to_vec();
    sorted.sort_by(|&a, &b| block_pos(ctx, a).cmp(&block_pos(ctx, b)));

    // :150-171 — keep only one-use SubView→Copy pairs; ANY other user
    // shape declines (sharing one buffer is the better form)
    let mut sub_view_copies: Vec<(OpId, OpId)> = Vec::new();
    for &parent_user in &sorted {
        if !is_subview(ctx, parent_user) {
            return false;
        }
        if !result_has_one_use(ctx, ctx.op(parent_user).results[0]) {
            return false;
        }
        if let Some(copy) = get_copy_user(ctx, parent_user) {
            sub_view_copies.push((parent_user, copy));
        }
    }
    if sub_view_copies.len() < 2 {
        return false;
    }

    // :176-192 repeatedRangeExceedsCmx — every cycle copy CMX_NN, the
    // aligned requirement >= the available CMX per cluster.
    let repeated_range_exceeds_cmx = |range: &[(OpId, OpId)]| -> bool {
        let mut sizes: Vec<i64> = Vec::new();
        for &(_, copy) in range {
            let out = ctx.op(copy).results[0];
            let ty = ctx.value_type(out);
            if ty.mem_kind != MemoryKind::CMX_NN {
                return false;
            }
            sizes.push(ty.total_alloc_size() as i64);
        }
        calculate_aligned_buffers_memory_requirement(&sizes) >= TOTAL_CMX_SIZE
    };

    // :194-199 — adjacent duplicate ranges (A A B B) expect fusion, not
    // reload
    for index in 1..sub_view_copies.len() {
        if is_same_sub_view_range(ctx, sub_view_copies[index - 1].0, sub_view_copies[index].0) {
            return false;
        }
    }

    // :201-215 — the commonRangeLengths suffix DP
    let n = sub_view_copies.len();
    let mut common = vec![vec![0usize; n + 1]; n + 1];
    for lhs_pos in (1..=n).rev() {
        let lhs = lhs_pos - 1;
        for rhs_pos in (1..=n).rev() {
            let rhs = rhs_pos - 1;
            if is_same_sub_view_range(ctx, sub_view_copies[lhs].0, sub_view_copies[rhs].0) {
                common[lhs][rhs] = common[lhs + 1][rhs + 1] + 1;
            }
        }
    }
    let is_same_range_at = |lhs: usize, rhs: usize, size: usize| common[lhs][rhs] >= size;

    // :224-248 — detect repeated cycles (A B A B: cycle A B) and check
    // the first cycle's CMX fit
    let mut start_index = 0usize;
    while start_index < n {
        let remaining = n - start_index;
        let mut repeated_cycle_size: Option<usize> = None;
        for cycle_size in 1..=(remaining / 2) {
            if is_same_range_at(start_index, start_index + cycle_size, cycle_size) {
                repeated_cycle_size = Some(cycle_size);
                break;
            }
        }
        let Some(cycle_size) = repeated_cycle_size else {
            start_index += 1;
            continue;
        };
        let cycle_start = start_index;
        if repeated_range_exceeds_cmx(&sub_view_copies[cycle_start..cycle_start + cycle_size]) {
            return true;
        }
        start_index += 2 * cycle_size;
        while start_index + cycle_size <= n
            && is_same_range_at(cycle_start, start_index, cycle_size)
        {
            start_index += cycle_size;
        }
    }
    false
}

/// `VPU::calculateAlignedBuffersMemoryRequirement` on NPU40XX
/// (const_utils.cpp:475-483 → swizzling_utils.cpp:47-88): pack the
/// buffers at the 32768-B offset alignment (largest alignment gap
/// first) with 1024-B size rounding.
fn calculate_aligned_buffers_memory_requirement(buffer_sizes: &[i64]) -> i64 {
    let mut sum = 0i64;
    for &s in buffer_sizes {
        assert!(s > 0, "Zero-sized buffer allocation requested.");
        sum += s;
    }
    let _ = sum;
    // (the offsetAlignment==1 && sizeAlignment==1 early-out at :61-64
    // is not the NPU40XX arm)
    // :66-77 — sort by decreasing offset-alignment gap (llvm::sort is
    // unstable; a stable sort keeps input order on ties — the
    // deterministic stand-in, recorded)
    let mut buffers: Vec<(i64, i64)> = buffer_sizes
        .iter()
        .map(|&buff| {
            let delta = if buff % CMX_OFFSET_ALIGNMENT == 0 {
                0
            } else {
                CMX_OFFSET_ALIGNMENT - buff % CMX_OFFSET_ALIGNMENT
            };
            (buff, delta)
        })
        .collect();
    buffers.sort_by(|a, b| b.1.cmp(&a.1));
    // :80-88 — the packed requirement
    let mut offset = 0i64;
    for &(buff, _) in &buffers {
        if offset % CMX_OFFSET_ALIGNMENT != 0 {
            offset += CMX_OFFSET_ALIGNMENT - offset % CMX_OFFSET_ALIGNMENT;
        }
        offset += if buff % CMX_SIZE_ALIGNMENT == 0 {
            buff
        } else {
            (buff / CMX_SIZE_ALIGNMENT + 1) * CMX_SIZE_ALIGNMENT
        };
    }
    offset
}

// ---------------------------------------------------------------------------
// hasSiblingCopyFusable (:253-327)
// ---------------------------------------------------------------------------

/// :253-327 — the sibling census over a buffer's users. `sub_view_op`:
/// the origin's SubView when called from the SubView-parent arm (None
/// in the plain CopyOp arm, where SubView siblings are skipped — the
/// E#116963 TODO, :262-264).
fn has_sibling_copy_fusable(
    ctx: &IrContext,
    sub_view_op: Option<OpId>,
    copy: OpId,
    buffer: ValueId,
) -> bool {
    // :255-258 — the parent must have consumers
    if let ValueDef::OpResult { op: parent, .. } = ctx.value(buffer).def {
        if ctx.op(parent).results.is_empty() {
            return false;
        }
    }
    for sibling0 in ctx.users(buffer) {
        let mut sibling = sibling0;
        if !is_copy(ctx, sibling) {
            if !is_subview(ctx, sibling) {
                continue;
            }
            // :265-282 — the SubView-sibling arm (E#116963): the
            // sibling SubView's LAST child must be a Copy, and the
            // origin SubView must carry the same offsets+sizes
            // (strides are NOT compared here)
            let users = ctx.users(ctx.op(sibling).results[0]);
            if users.is_empty() {
                // (to_vector(...).back() on an empty user set is
                // unreachable in the reference's live graphs — guarded)
                continue;
            }
            let child = *users.last().unwrap();
            if !is_copy(ctx, child) {
                continue;
            }
            let Some(sv) = sub_view_op else {
                continue;
            };
            if static_attr(ctx, sv, "static_offsets") != static_attr(ctx, sibling, "static_offsets")
                || static_attr(ctx, sv, "static_sizes") != static_attr(ctx, sibling, "static_sizes")
            {
                continue;
            }
            sibling = child;
        }
        // :287-316 Check 3 — the sibling's consumers must be copied
        // back to DDR right after execution (through a ConcatView for
        // multi-shave ops): a grandchild Copy that is NOT CMX→DDR
        // blocks the whole group
        let mut ok = true;
        'outer: for child in ctx.users(ctx.op(sibling).results[0]) {
            let child_res = match ctx.op(child).results.first() {
                Some(&r) => r,
                None => continue,
            };
            if ctx.users(child_res).is_empty() {
                // :289-291 use-free children are ignored
                continue;
            }
            for grand in ctx.users(child_res) {
                let gn = ctx.op(grand).name.clone();
                // :294-299 — skip the multi-shave ConcatView
                let child_copy = if gn.dialect == "VPUIP" && gn.op == "ConcatView" {
                    let outs = ctx.users(ctx.op(grand).results[0]);
                    if outs.is_empty() {
                        continue;
                    }
                    outs[0]
                } else {
                    grand
                };
                if !is_copy(ctx, child_copy) {
                    // :300-303 — not a Copy consumer: not blocking
                    continue;
                }
                let cin = ctx.op(child_copy).operands[0];
                let cout = ctx.op(child_copy).operands[1];
                let in_mem = ctx.value_type(cin).mem_kind;
                let out_mem = ctx.value_type(cout).mem_kind;
                if in_mem != MemoryKind::CMX_NN || out_mem != MemoryKind::DDR {
                    // :305-311 — a non-CMX→DDR child copy blocks
                    ok = false;
                    break 'outer;
                }
            }
        }
        if !ok {
            return false;
        }
        // :322-324 — at least one OTHER copy sibling
        if sibling != copy {
            return true;
        }
    }
    false
}

/// :141-148 getCopyUser — the first Copy among the SubView result's
/// users.
fn get_copy_user(ctx: &IrContext, sub_view: OpId) -> Option<OpId> {
    ctx.users(ctx.op(sub_view).results[0])
        .into_iter()
        .find(|&u| is_copy(ctx, u))
}

// ---------------------------------------------------------------------------
// isCopyFusable (:329-439)
// ---------------------------------------------------------------------------

/// :329-439 `isCopyFusable` — the full decision tree.
fn is_copy_fusable(ctx: &IrContext, state: &mut RewriterState, copy: OpId) -> bool {
    let d = ctx.op(copy);
    let input = d.operands[0];
    let output_buff = d.operands[1];

    // :331-336 Check 1 — DDR->CMX (src != dst && src != CMX_NN)
    let src_mem = ctx.value_type(input).mem_kind;
    let dst_mem = ctx.value_type(output_buff).mem_kind;
    if src_mem == dst_mem || src_mem == MemoryKind::CMX_NN {
        return false;
    }

    // :338-354 — walk each user through pure views; a ConcatView user
    // blocks the fusion (different inputs need dedicated buffers)
    for user in ctx.users(d.results[0]) {
        let mut user = user;
        while is_pure_view_op(ctx, user) {
            let n = ctx.op(user).name.clone();
            if n.dialect == "VPUIP" && n.op == "ConcatView" {
                return false;
            }
            let nexts = match ctx.op(user).results.first() {
                Some(&r) => ctx.users(r),
                None => break,
            };
            if nexts.is_empty() {
                break;
            }
            user = nexts[0];
        }
    }

    // :356-405 — the weights arm: input defined by a const.Declare
    if let ValueDef::OpResult { op: def, .. } = ctx.value(input).def {
        let dn = ctx.op(def).name.clone();
        if dn.dialect == "const" && dn.op == "Declare" {
            // :363-366 the option gate (default true)
            if !ENABLE_OPTIMIZE_CONST_COPIES {
                return false;
            }
            // :367-370 — a single-use const has no parallel copies
            if ctx.users(ctx.op(def).results[0]).len() == 1 {
                return false;
            }
            // :373-403 — every user must survive the compute checks
            for user in ctx.users(d.results[0]) {
                let un = ctx.op(user).name.clone();
                if un.dialect == "VPUIP" && un.op == "SW.Kernel" {
                    // :374-379 — the DYNAMIC-operation decline only:
                    // hasBoundedBuffers (any operand/result a
                    // VPUIP.BoundedBufferType — no such type exists on
                    // this substrate; the UngroupBoundedBuffers family
                    // is a recorded no-op and every value is a static
                    // NdType, so that arm is constantly false) ||
                    // getDynamicInputShapesMap().has_value() (the
                    // optional attr a static-shape graph never stamps —
                    // read it anyway, the faithful form). A STATIC
                    // SwKernel user falls through: the LFM RMS-gamma
                    // class — the two per-tile copies of one [1,1,1,64]
                    // gamma Declare a tiled rms_norm kernel reads —
                    // stays fusable (the reference's 24→12 gamma-copy
                    // merge this member owns).
                    if ctx.get_attr(user, "dynamic_input_shapes_map").is_some() {
                        return false;
                    }
                }
                if un.dialect == "VPUIP" && un.op == "NCEClusterTask" {
                    // :383-402 — the operand frame via the task's own
                    // operandSegmentSizes (weights=seg-slot 3,
                    // weights_sparsity_map=4, weight_table=5)
                    let Some(weights) = nce_slot_operand(ctx, user, 3) else {
                        continue;
                    };
                    // :387-394 — a copy feeding the weight TABLE (or
                    // the sparsity map / pallet) is not the weights
                    // copy the arm optimizes; sub-byte tables continue
                    // (:389-390), else decline
                    let copy_out = d.results[0];
                    let is_table = [4usize, 5]
                        .iter()
                        .any(|&s| nce_slot_operand(ctx, user, s) == Some(copy_out));
                    if is_table {
                        // the substrate tables are si32/f16 (not
                        // sub-byte) — decline exactly as the reference
                        // does on the shared si32 weight-table consts
                        return false;
                    }
                    if weights != copy_out {
                        // :397 "copyOutput is not weights"
                        return false;
                    }
                    // :397-401 canWeightsBeCompressed (the
                    // ConvWeightsCompression pass runs LATER — vacuous
                    // here) + weightsSparsityMap != nullptr
                    if nce_slot_operand(ctx, user, 4).is_some() {
                        return false;
                    }
                }
            }
            return true;
        }
    }

    // :407-425 — the SubView-parent arm (mile-32): the input defined
    // by a SubView — the sibling census over the SubView SOURCE, then
    // the full-buffer-reload decline
    let mut sub_view_fusable = false;
    if let Some(sv) = ctx.defining_op(input).filter(|&o| is_subview(ctx, o)) {
        let sub_view_source = ctx.op(sv).operands[0];
        sub_view_fusable = has_sibling_copy_fusable(ctx, Some(sv), copy, sub_view_source);
        if sub_view_fusable {
            // :414-424 — the per-source memoized keep-copy decision
            let keep = match state
                .reload_cache
                .iter()
                .find(|(v, _)| *v == sub_view_source)
            {
                Some(&(_, k)) => k,
                None => {
                    let parent_users = ctx.users(sub_view_source);
                    let k = is_beneficial_to_keep_copy(ctx, &parent_users, copy);
                    state.reload_cache.push((sub_view_source, k));
                    k
                }
            };
            if keep {
                return false;
            }
        }
    }
    // :427-430 — Check pattern CopyOp 1..n CopyOp over the input's own
    // users (also covers multiple CopyOps from one SubView result)
    if !sub_view_fusable && !has_sibling_copy_fusable(ctx, None, copy, input) {
        return false;
    }

    // :432-436 — a copy declined by the two-axis gate stays declined
    if state.two_axis_cache.contains(&copy) {
        return false;
    }
    true
}

// ---------------------------------------------------------------------------
// matchAndRewrite (:448-973)
// ---------------------------------------------------------------------------

/// :472-973 `matchAndRewrite` — both fusion arms. Returns whether any
/// sibling was fused.
fn parallel_copies_rewrite(
    ctx: &mut IrContext,
    maps: &DistanceMaps,
    state: &mut RewriterState,
    origin: OpId,
) -> Result<bool, PassError> {
    // :511-515 — the cost-gate state (prevCopyOp/newRootCopyOp start
    // null/origin; prevComputePostion(s) invalid)
    let mut cost = CostState {
        has_eltwise_user: get_sibling_eltwise(ctx, maps, origin),
        origin,
        prev_compute_pos: INVALID_POSITION,
        prev_copy: None,
        new_root: origin,
        prev_compute_pos_4two: INVALID_POSITION,
    };

    // :873 — sharedBuffer = newRootCopyOp.getInput() (== the origin's
    // input: newRootCopyOp cannot have been reassigned yet)
    let shared_buffer = ctx.op(origin).operands[0];
    let mut changed = false;

    // :875-883 — the two-axis classification of the root + the
    // nearest tiled distance
    let mut is_root_two_axis = is_tiling_on_two_axis(ctx, state, maps, origin);
    let mut nearest_distance: Option<u32> = None;
    if is_root_two_axis {
        if let Some(p) = get_compute_op_position(ctx, maps, origin) {
            cost.prev_compute_pos_4two = p;
            nearest_distance = maps.tiled_op_nearest_distances.get(&p).copied().flatten();
        }
    }

    // :884-925 — Optimize pattern: SharedBuffer -> ParentOp(SubView)
    // -> CopyOp (THE MILE-32 ARM)
    if let Some(sub_view_op) = ctx
        .defining_op(shared_buffer)
        .filter(|&o| is_subview(ctx, o))
    {
        let parent_users = ctx.users(ctx.op(sub_view_op).operands[0]);
        for &sibling in parent_users.iter().rev() {
            if !is_subview(ctx, sibling) {
                continue;
            }
            // :888-891 — a DIFFERENT SubView with the same static
            // offsets/sizes/strides
            if !is_sub_view_same_func(ctx, sub_view_op, sibling) {
                continue;
            }
            // :893 — the sibling copy = the sibling SubView result's
            // FIRST user
            let sib_users = ctx.users(ctx.op(sibling).results[0]);
            if sib_users.is_empty() {
                continue;
            }
            let sibling_copy = sib_users[0];
            if !is_copy(ctx, sibling_copy) {
                continue;
            }
            // :894-896 — the && chain evaluates LEFT to RIGHT:
            // areEquivalentCopies reads the root BEFORE the cost gate
            // (which may reassign it at :817), isIdenticalCopyOp after
            if !are_equivalent_copies(ctx, cost.new_root, sibling_copy) {
                continue;
            }
            if !is_within_cost_distance(
                ctx,
                maps,
                state,
                &mut cost,
                sibling_copy,
                is_root_two_axis,
                nearest_distance,
            ) {
                continue;
            }
            if cost.new_root == sibling_copy {
                continue;
            }

            // :901 updateSiblingCopyOutputBuff — the sibling copy's
            // output buffer is replaced by the root's
            let sib_buff = ctx.op(sibling_copy).operands[1];
            let root_buff = ctx.op(cost.new_root).operands[1];
            if sib_buff != root_buff {
                ctx.replace_all_uses_with(sib_buff, root_buff);
            }
            // :902-903 — the SubView and copy results redirect to the
            // root's
            ctx.replace_all_uses_with(ctx.op(sibling).results[0], ctx.op(sub_view_op).results[0]);
            ctx.replace_all_uses_with(
                ctx.op(sibling_copy).results[0],
                ctx.op(cost.new_root).results[0],
            );
            // :904-905 — the double erasure
            ctx.erase_op(sibling_copy);
            ctx.erase_op(sibling);
            // the driver's region DCE — the sibling's (now use-free)
            // buff alloc dies with the copy (the reference's
            // −1708/−1708 copy/alloc member delta)
            if let ValueDef::OpResult { op: alloc, .. } = ctx.value(sib_buff).def {
                if ctx.users(sib_buff).is_empty() && is_dead_alloc(ctx, alloc) {
                    ctx.erase_op(alloc);
                }
            }
            changed = true;

            // :908-923 — the three moveBefore fixups: the root copy,
            // the (surviving) SubView, and the root's buff alloc must
            // precede every user they acquired
            let root_res = ctx.op(cost.new_root).results[0];
            for &user in &ctx.users(root_res) {
                move_before_if_earlier_user(ctx, cost.new_root, user);
            }
            for &user in &ctx.users(ctx.op(sub_view_op).results[0]) {
                move_before_if_earlier_user(ctx, sub_view_op, user);
            }
            if let ValueDef::OpResult { op: alloc, .. } = ctx.value(root_buff).def {
                for &user in &ctx.users(root_buff) {
                    move_before_if_earlier_user(ctx, alloc, user);
                }
            }
        }
    }

    // :927-970 — Optimize pattern: ParentOp -> CopyOp
    cost.prev_copy = None;
    cost.prev_compute_pos = INVALID_POSITION;
    let parent_users = ctx.users(shared_buffer);
    // :931-937 — the two-axis classification is RE-computed against
    // the (possibly reassigned) root; nearestDistance and
    // prevComputePostion4TwoAxis persist from :876-883
    is_root_two_axis = is_tiling_on_two_axis(ctx, state, maps, cost.new_root);
    if is_root_two_axis {
        if let Some(p) = get_compute_op_position(ctx, maps, cost.new_root) {
            cost.prev_compute_pos_4two = p;
        }
    }
    for &sibling in parent_users.iter().rev() {
        if !is_copy(ctx, sibling) {
            continue;
        }
        if !are_equivalent_copies(ctx, cost.new_root, sibling) {
            continue;
        }
        if !is_within_cost_distance(
            ctx,
            maps,
            state,
            &mut cost,
            sibling,
            is_root_two_axis,
            nearest_distance,
        ) {
            continue;
        }
        // :941 isIdenticalCopyOp — the root itself (NOT the origin:
        // the root may have been reassigned, and the origin can then
        // be fused into it)
        if cost.new_root == sibling {
            continue;
        }

        // :945 updateSiblingCopyOutputBuff
        let sib_buff = ctx.op(sibling).operands[1];
        let root_buff = ctx.op(cost.new_root).operands[1];
        if sib_buff != root_buff {
            ctx.replace_all_uses_with(sib_buff, root_buff);
        }
        // :946-955 — the non-cluster RAUW (the distributed arm is
        // unreachable on the substrate)
        ctx.replace_all_uses_with(ctx.op(sibling).results[0], ctx.op(cost.new_root).results[0]);
        ctx.erase_op(sibling);
        // the driver DCE — the use-free sibling alloc dies with the
        // copy (the reference's 90→84 memref.alloc count)
        if let ValueDef::OpResult { op: alloc, .. } = ctx.value(sib_buff).def {
            if ctx.users(sib_buff).is_empty() && is_dead_alloc(ctx, alloc) {
                ctx.erase_op(alloc);
            }
        }
        changed = true;

        // :959-969 — the two moveBefore fixups
        let root_res = ctx.op(cost.new_root).results[0];
        for &user in &ctx.users(root_res) {
            move_before_if_earlier_user(ctx, cost.new_root, user);
        }
        if let ValueDef::OpResult { op: alloc, .. } = ctx.value(root_buff).def {
            for &user in &ctx.users(root_buff) {
                move_before_if_earlier_user(ctx, alloc, user);
            }
        }
    }

    Ok(changed)
}

/// :473-503 `areEquivalentCopies` — same result type + the
/// output_buff SubView comparison (both plain buffers, or both
/// SubViews with equal offsets/sizes/strides). The distributed arm
/// (:474, :489-492) is unreachable on the substrate (no value is
/// distributed — hasDistributedOperand is constantly false).
fn are_equivalent_copies(ctx: &IrContext, src: OpId, op: OpId) -> bool {
    let src_res = ctx.op(src).results[0];
    let op_res = ctx.op(op).results[0];
    if ctx.value_type(src_res) != ctx.value_type(op_res) {
        return false;
    }
    let sub_view_same = |a: OpId, b: OpId| -> Option<bool> {
        let av = ctx.op(a).operands[1];
        let bv = ctx.op(b).operands[1];
        let (ad, bd) = (ctx.value(av).def, ctx.value(bv).def);
        let a_def = match ad {
            ValueDef::OpResult { op, .. } => Some(op),
            _ => None,
        };
        let b_def = match bd {
            ValueDef::OpResult { op, .. } => Some(op),
            _ => None,
        };
        match (a_def, b_def) {
            (Some(ao), Some(bo)) => {
                let a_sv = is_subview(ctx, ao);
                let b_sv = is_subview(ctx, bo);
                match (a_sv, b_sv) {
                    (true, true) => Some(is_same_sub_view_range(ctx, ao, bo)),
                    (false, false) => Some(true),
                    _ => Some(false),
                }
            }
            // a block-arg buff is not a SubView; a SubView-vs-arg pair
            // is not equivalent
            (None, None) => Some(true),
            (None, Some(bo)) => Some(!is_subview(ctx, bo)),
            (Some(ao), None) => Some(!is_subview(ctx, ao)),
        }
    };
    sub_view_same(src, op).unwrap_or(false)
}

/// :519-557 `getSiblingEltwise` — true when the copy's parent chain
/// carries an in-place NCE ELTWISE among its sibling compute ops (the
/// compute-distance gate arms only then).
fn get_sibling_eltwise(ctx: &IrContext, maps: &DistanceMaps, root_copy: OpId) -> bool {
    // :520-522
    if get_compute_op_position(ctx, maps, root_copy).is_none() {
        return false;
    }
    // :524-528 — the input's definer, one more level up through a
    // SubView
    let Some(parent_op) = ctx.defining_op(ctx.op(root_copy).operands[0]) else {
        return false;
    };
    let cur_parent = if is_subview(ctx, parent_op) {
        ctx.defining_op(ctx.op(parent_op).operands[0])
    } else {
        Some(parent_op)
    };
    let Some(cur_parent) = cur_parent else {
        return false;
    };
    if ctx.op(cur_parent).results.is_empty() {
        return false;
    }
    // :533-547 — the sibling compute census (SmallSetVector: dedup,
    // order irrelevant to the boolean)
    let parent_users = ctx.users(ctx.op(cur_parent).results[0]);
    let mut all: Vec<OpId> = Vec::new();
    for &user in parent_users.iter().rev() {
        if is_subview(ctx, user) {
            for &sibling_copy in &ctx.users(ctx.op(user).results[0]) {
                for item in op_users(ctx, sibling_copy) {
                    if !all.contains(&item) {
                        all.push(item);
                    }
                }
            }
        } else {
            for item in op_users(ctx, user) {
                if !all.contains(&item) {
                    all.push(item);
                }
            }
        }
    }
    // :549-556
    for may_compute in all {
        if is_nce_task(ctx, may_compute)
            && nce_task_type(ctx, may_compute) == Some(TASK_ELTWISE)
            && matches!(
                ctx.get_attr(may_compute, "is_inplace"),
                Some(Attribute::Bool(true))
            )
        {
            return true;
        }
    }
    false
}

/// :558-587 `arePositionsConsecutive` — ≥90% consecutive (NPU40XX is
/// not VPUX3XXX, so the strict 100% arm at :586 does not apply); the
/// multi-dim-VF workaround accepts distance == the tiled nearest
/// distance for ≥4-position sets.
fn are_positions_consecutive(
    positions: &BTreeSet<u32>,
    tiled_op_nearest_distances: &HashMap<u32, Option<u32>>,
) -> bool {
    if positions.len() < 2 {
        return false;
    }
    let nearest_tiled_op_distance = tiled_op_nearest_distances
        .get(positions.iter().next().unwrap())
        .and_then(|x| *x)
        .unwrap_or(0);
    let is_candidate_for_vf = positions.len() >= 4;
    let mut count_consecutive = 0usize;
    let mut it = positions.iter();
    let mut prev = *it.next().unwrap();
    for &cur in it {
        let distance = cur - prev;
        if cur <= prev + 1 || (is_candidate_for_vf && distance == nearest_tiled_op_distance) {
            count_consecutive += 1;
        }
        prev = cur;
    }
    let consecutive_ratio = count_consecutive as f64 / (positions.len() - 1) as f64;
    // isArchVPUX3XXX(NPU40XX) == false → the 0.9 bar
    consecutive_ratio >= 0.9
}

/// :589-755 `checkSiblingCopies` — the two-axis precondition: the
/// other operand's copy feeds consecutive CONVs (or the
/// DynamicDequantConvVF weights-tiling pattern).
fn check_sibling_copies(ctx: &IrContext, maps: &DistanceMaps, target: OpId) -> bool {
    // :614-676 checkDynamicDequantConvVFPatternWeightsTiling
    if check_dynamic_dequant_conv_vf(ctx, target) {
        return true;
    }
    // :681-689
    if !is_copy(ctx, target) {
        return false;
    }
    let src_mem = ctx.value_type(ctx.op(target).operands[0]).mem_kind;
    let dst_mem = ctx.value_type(ctx.op(target).results[0]).mem_kind;
    if src_mem == dst_mem || src_mem == MemoryKind::CMX_NN {
        return false;
    }
    let mut positions: BTreeSet<u32> = BTreeSet::new();
    // :694-701 — 1. the users of the root copy must be consecutive
    // CONVs
    for user in op_users(ctx, target) {
        if !is_nce_task(ctx, user) || nce_task_type(ctx, user) != Some(TASK_CONV) {
            return false;
        }
        insert_user_position(maps, user, &mut positions);
    }
    if positions.len() >= 2 {
        return are_positions_consecutive(&positions, &maps.tiled_op_nearest_distances);
    }
    // :707-711
    positions.clear();
    let Some(parent_op) = ctx.defining_op(ctx.op(target).operands[0]) else {
        return false;
    };
    // :715-738 — 2. the SubView parent's sibling subview copies, used
    // by consecutive CONVs
    if is_subview(ctx, parent_op) {
        if let Some(sub_parent) = ctx.defining_op(ctx.op(parent_op).operands[0]) {
            if !ctx.op(sub_parent).results.is_empty() {
                let parent_users = ctx.users(ctx.op(sub_parent).results[0]);
                for &sibling in parent_users.iter().rev() {
                    if !is_subview(ctx, sibling) {
                        continue;
                    }
                    // :721-722 — same range or the identical SubView
                    if !is_sub_view_same_func(ctx, parent_op, sibling) && parent_op != sibling {
                        continue;
                    }
                    let sv_users = ctx.users(ctx.op(sibling).results[0]);
                    if sv_users.is_empty() {
                        continue;
                    }
                    let sibling_copy = sv_users[0];
                    if are_equivalent_copies(ctx, target, sibling_copy) {
                        let copy_users = op_users(ctx, sibling_copy);
                        if copy_users.is_empty() {
                            return false;
                        }
                        let user = copy_users[0];
                        if !is_nce_task(ctx, user) || nce_task_type(ctx, user) != Some(TASK_CONV) {
                            return false;
                        }
                        insert_user_position(maps, user, &mut positions);
                    }
                }
                return are_positions_consecutive(&positions, &maps.tiled_op_nearest_distances);
            }
        }
    }
    // :740-754 — 3. the parent's sibling copies, used by consecutive
    // CONVs
    if ctx.op(parent_op).results.is_empty() {
        return false;
    }
    let parent_users = ctx.users(ctx.op(parent_op).results[0]);
    for &sibling in parent_users.iter().rev() {
        if are_equivalent_copies(ctx, target, sibling) {
            let users = op_users(ctx, sibling);
            if users.is_empty() {
                return false;
            }
            let user = users[0];
            if !is_nce_task(ctx, user) || nce_task_type(ctx, user) != Some(TASK_CONV) {
                return false;
            }
            insert_user_position(maps, user, &mut positions);
        }
    }
    are_positions_consecutive(&positions, &maps.tiled_op_nearest_distances)
}

/// :614-676 — Root buffer → SubView [Copy] PermuteDMA →
/// DynamicDequantize → Conv, with the root sliced into multiple parts.
fn check_dynamic_dequant_conv_vf(ctx: &IrContext, op: OpId) -> bool {
    // :615-617
    if ctx.op(op).results.is_empty() {
        return false;
    }
    let output = ctx.op(op).results[0];
    let out_users = ctx.users(output);
    if out_users.is_empty() || !is_nce_task(ctx, out_users[0]) {
        return false;
    }
    // :625-629 — walk through the view-like ops
    let mut current: Option<OpId> = Some(op);
    loop {
        let Some(c) = current else {
            break;
        };
        let n = ctx.op(c).name.clone();
        let is_vl = n.dialect == "VPUIP"
            && (n.op == "GenericReshape" || n.op == "PermuteCast" || n.op == "ConcatView");
        if !is_vl {
            break;
        }
        current = ctx.defining_op(ctx.op(c).operands[0]);
    }
    // :632-635 — the DynamicDequantize SwKernel
    let Some(sw) = current else {
        return false;
    };
    let swn = ctx.op(sw).name.clone();
    if !(swn.dialect == "VPUIP" && swn.op == "SW.Kernel") {
        return false;
    }
    if kernel_entry_name(ctx, sw).as_deref() != Some("dynamic_dequantize") {
        return false;
    }
    // :637-643
    let inputs = ctx.op(sw).operands.clone();
    if inputs.is_empty() {
        return false;
    }
    let mut maybe_permute = ctx.defining_op(inputs[0]);
    // :647-649 — the SubView coming from shave tiling
    if let Some(p) = maybe_permute {
        if is_subview(ctx, p) {
            maybe_permute = ctx.defining_op(ctx.op(p).operands[0]);
        }
    }
    // :652-655 — the PermuteDMA
    let Some(permute) = maybe_permute else {
        return false;
    };
    let pn = ctx.op(permute).name.clone();
    if !(pn.dialect == "VPUIP" && pn.op == "PermuteDMA") {
        return false;
    }
    // :657-660
    let mut parent = ctx.defining_op(ctx.op(permute).operands[0]);
    if let Some(p) = parent {
        if is_copy(ctx, p) {
            parent = ctx.defining_op(ctx.op(p).operands[0]);
        }
    }
    // :661-673 — the root buffer sliced into multiple parts
    if let Some(sv) = parent.filter(|&o| is_subview(ctx, o)) {
        if let Some(sv_parent) = ctx.defining_op(ctx.op(sv).operands[0]) {
            if !ctx.op(sv_parent).results.is_empty() {
                for sibling in ctx.users(ctx.op(sv_parent).results[0]) {
                    if is_subview(ctx, sibling)
                        && sv != sibling
                        && !is_sub_view_same_func(ctx, sv, sibling)
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// :757-789 `isTilingOnTwoAxis` — the root copy IS the conv's weights
/// or input copy, and the OTHER operand's copy feeds consecutive
/// CONVs (checkSiblingCopies).
fn is_tiling_on_two_axis(
    ctx: &IrContext,
    state: &RewriterState,
    maps: &DistanceMaps,
    root: OpId,
) -> bool {
    if !is_copy(ctx, root) {
        return false;
    }
    // :763-767 — the cache short-circuit
    if state.two_axis_cache.contains(&root) {
        return true;
    }
    // :769-773 — the first user must be a CONV
    let users = op_users(ctx, root);
    if users.is_empty() {
        return false;
    }
    let user = users[0];
    if !is_nce_task(ctx, user) || nce_task_type(ctx, user) != Some(TASK_CONV) {
        return false;
    }
    // :775-778
    let weights = nce_slot_operand(ctx, user, 3);
    let input = ctx.op(user).operands.first().copied();
    let weights_def = weights.and_then(|w| ctx.defining_op(w));
    let input_def = input.and_then(|i| ctx.defining_op(i));
    let (Some(w), Some(i)) = (weights_def, input_def) else {
        return false;
    };
    // :782-787 — isIdenticalCopyOp(root, the defining op)
    if w == root {
        check_sibling_copies(ctx, maps, i)
    } else if i == root {
        check_sibling_copies(ctx, maps, w)
    } else {
        false
    }
}

/// :794-856 `isWithinCostDistance` — the cost-based gate. When
/// hasEltwiseUser: siblings within COMPUTE_OP_DISTANCE_COST of the
/// previous compute op fuse INTO that previous copy (the
/// newRootCopyOp reassignment :816-818); others are declined and
/// become the next anchor. When two-axis: the TWO_AXIS_DISTANCE_COST /
/// (COST + nearestDistance) gate, with declines cached in
/// _twoAxisTilingCache. Otherwise vacuously true.
fn is_within_cost_distance(
    ctx: &IrContext,
    maps: &DistanceMaps,
    state: &mut RewriterState,
    cost: &mut CostState,
    op: OpId,
    is_tiling_on_two_axis: bool,
    nearest_distance_for_tiling_on_two_axis: Option<u32>,
) -> bool {
    // :805-819 — the eltwise arm
    if cost.has_eltwise_user {
        if let Some(curr) = get_compute_op_position(ctx, maps, op) {
            let close_to_prev = cost.prev_compute_pos != INVALID_POSITION
                && (curr as i64 - cost.prev_compute_pos as i64).abs() < COMPUTE_OP_DISTANCE_COST;
            if !close_to_prev || cost.origin == op {
                // :811-814 — decline, become the next anchor
                cost.prev_compute_pos = curr;
                cost.prev_copy = Some(op);
                return false;
            }
            // :816-818 — update newRootCopyOp with prevCopyOp
            cost.new_root = cost
                .prev_copy
                .expect("prevCopyOp set whenever closeToPrev holds");
        }
    }
    // :823-852 — the two-axis arm
    if is_tiling_on_two_axis {
        if let Some(curr) = get_compute_op_position(ctx, maps, op) {
            let mut distance_cost = 0i64;
            if let Some(d) = nearest_distance_for_tiling_on_two_axis {
                if d == 1 {
                    // two-axis tiling only without VF
                    distance_cost = TWO_AXIS_DISTANCE_COST;
                } else {
                    // two-axis tiling with VF: a larger threshold
                    distance_cost = COMPUTE_OP_DISTANCE_COST + d as i64;
                }
            }
            let close_to_prev = cost.prev_compute_pos_4two != INVALID_POSITION
                && (curr as i64 - cost.prev_compute_pos_4two as i64).abs() < distance_cost;
            if cost.prev_compute_pos_4two == INVALID_POSITION {
                cost.prev_compute_pos_4two = curr;
            }
            if !close_to_prev {
                // :845-848 — decline + cache
                if is_copy(ctx, op) {
                    state.two_axis_cache.push(op);
                }
                return false;
            }
            cost.prev_compute_pos_4two = curr;
        }
    }
    // :853-855 — not a targeted compute op, or within the cost step
    true
}

/// :441-446 `insertUserPosition`.
fn insert_user_position(maps: &DistanceMaps, nce_conv_user: OpId, positions: &mut BTreeSet<u32>) {
    let pos = maps
        .compute_op_position
        .get(&nce_conv_user)
        .copied()
        .unwrap_or(INVALID_POSITION);
    positions.insert(pos);
}

// ---------------------------------------------------------------------------
// The IR-model helpers (name/attr/shape reads shared by the arms)
// ---------------------------------------------------------------------------

fn is_copy(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPUIP" && n.op == "Copy" && ctx.op(op).operands.len() >= 2
}

fn is_subview(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPUIP" && n.op == "SubView"
}

fn is_nce_task(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPUIP" && n.op == "NCEClusterTask"
}

fn nce_task_type(ctx: &IrContext, task: OpId) -> Option<i64> {
    ctx.get_attr(task, "nce_task_type").and_then(|a| a.as_int())
}

/// The NCE operand frame via operandSegmentSizes (the 26-slot .td
/// segmentation; input=0, weights=3, weights_sparsity_map=4,
/// weight_table=5 — the patch_weights_table slot map).
fn nce_slot_operand(ctx: &IrContext, task: OpId, slot: usize) -> Option<ValueId> {
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut op_idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == slot {
            return if sz == 1 {
                operands.get(op_idx).copied()
            } else {
                None
            };
        }
        op_idx += sz as usize;
    }
    None
}

/// :463-471 `isSubViewSameFunc` — different ops with equal static
/// offsets/sizes/strides.
fn is_sub_view_same_func(ctx: &IrContext, a: OpId, b: OpId) -> bool {
    if a == b {
        return false;
    }
    is_same_sub_view_range(ctx, a, b)
}

/// :136-139 `isSameSubViewRange` — content equality of the three
/// static attrs (MLIR uniqued-attribute `==`).
fn is_same_sub_view_range(ctx: &IrContext, a: OpId, b: OpId) -> bool {
    static_attr(ctx, a, "static_offsets") == static_attr(ctx, b, "static_offsets")
        && static_attr(ctx, a, "static_sizes") == static_attr(ctx, b, "static_sizes")
        && static_attr(ctx, a, "static_strides") == static_attr(ctx, b, "static_strides")
}

fn static_attr(ctx: &IrContext, op: OpId, name: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, name)
        .and_then(|a| a.as_int_array().map(|s| s.to_vec()))
}

/// `getSwKernelEntryName` (sw_utils.cpp:436-455) — the builtin
/// function's VPU.kernel_entry (the convert_to_dma.rs form).
fn kernel_entry_name(ctx: &IrContext, op: OpId) -> Option<String> {
    let Attribute::Str(kernel_fn) = ctx.get_attr(op, "kernel_function")? else {
        return None;
    };
    let func_name = kernel_fn.rsplit('@').next()?;
    for f in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(f);
        if d.name.dialect == "func" && d.name.op == "func" {
            if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name) {
                return ctx
                    .get_attr(f, "VPU.kernel_entry")
                    .and_then(|a| a.as_str())
                    .map(str::to_string);
            }
        }
    }
    None
}

/// `VPU::hasMultiBranches` (generate_tiling.cpp:256-283) — false only
/// for single-result ops whose uses all belong to one op.
fn has_multi_branches(ctx: &IrContext, op: OpId) -> bool {
    if ctx.op(op).results.len() != 1 {
        return true;
    }
    let r = ctx.op(op).results[0];
    let uses = &ctx.values[r.0 as usize].uses;
    if uses.len() <= 1 {
        return false;
    }
    let first = uses[0].op;
    uses.iter().any(|u| u.op != first)
}

/// mlir::Operation::getUsers — the deduplicated op set over all
/// results.
fn op_users(ctx: &IrContext, op: OpId) -> Vec<OpId> {
    let mut seen: Vec<OpId> = Vec::new();
    for &r in &ctx.op(op).results {
        for u in ctx.users(r) {
            if !seen.contains(&u) {
                seen.push(u);
            }
        }
    }
    seen
}

/// mlir::Operation::use_empty — every result use-free.
fn op_use_empty(ctx: &IrContext, op: OpId) -> bool {
    ctx.op(op).results.iter().all(|&r| ctx.users(r).is_empty())
}

/// mlir::Operation::hasOneUse — exactly one use across all results.
fn op_has_one_use(ctx: &IrContext, op: OpId) -> bool {
    ctx.op(op)
        .results
        .iter()
        .map(|&r| ctx.values[r.0 as usize].uses.len())
        .sum::<usize>()
        == 1
}

/// mlir::Operation::use_begin — the first use (owner op + its operand
/// index) over the results in order.
fn first_op_use(ctx: &IrContext, op: OpId) -> Option<(OpId, usize)> {
    for &r in &ctx.op(op).results {
        if let Some(u) = ctx.values[r.0 as usize].uses.first() {
            return Some((u.op, u.operand));
        }
    }
    None
}

/// mlir::Value::hasOneUse — the exact use count (the use-list length,
/// not the deduplicated user count).
fn result_has_one_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.values[v.0 as usize].uses.len() == 1
}

/// `isBeforeInBlock` as a total sort key (block, index).
fn block_pos(ctx: &IrContext, op: OpId) -> (u32, usize) {
    match ctx.op(op).block {
        Some(b) => (b.0, ctx.op_index_in_block(op)),
        None => (u32::MAX, 0),
    }
}

/// The driver DCE model for a use-free memref.alloc (no operands, one
/// result — the bufferization allocation).
fn is_dead_alloc(ctx: &IrContext, op: OpId) -> bool {
    let n = ctx.op(op).name.clone();
    n.dialect == "memref" && n.op == "alloc" && ctx.op(op).operands.is_empty()
}

/// :908-923/:959-969 — `if (user->isBeforeInBlock(op)) op->moveBefore(user)`
/// over the same block (the graph is flat at this position).
fn move_before_if_earlier_user(ctx: &mut IrContext, op: OpId, user: OpId) {
    let (ob, ub) = (ctx.op(op).block, ctx.op(user).block);
    if let (Some(ob), Some(ub)) = (ob, ub) {
        if ob == ub {
            let oi = ctx.op_index_in_block(op);
            let ui = ctx.op_index_in_block(user);
            if ui < oi {
                ctx.move_before(op, user);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{InsertPos, OpName};
    use crate::vpux::passes::PassContext;

    fn mk(shape: &[i64], mem: MemoryKind) -> NdType {
        NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(shape.to_vec()),
            order: DimsOrder::from_num_dims(shape.len()),
            elem_type: ElemType::F16,
            mem_kind: mem,
            strides: None,
            quant: None,
        }
    }

    fn alloc(ctx: &mut IrContext, ty: NdType) -> OpId {
        crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ty],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        )
    }

    fn subview(
        ctx: &mut IrContext,
        source: OpId,
        ty: NdType,
        offsets: &[i64],
        sizes: &[i64],
    ) -> OpId {
        let src_res = ctx.op(source).results[0];
        let sv = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![src_res],
            vec![ty],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        );
        ctx.set_attr(sv, "static_offsets", Attribute::IntArray(offsets.to_vec()));
        ctx.set_attr(sv, "static_sizes", Attribute::IntArray(sizes.to_vec()));
        sv
    }

    fn copy(ctx: &mut IrContext, input: OpId, buff: OpId, out_ty: NdType) -> OpId {
        let (input_res, buff_res) = (ctx.op(input).results[0], ctx.op(buff).results[0]);
        crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![input_res, buff_res],
            vec![out_ty],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        )
    }

    fn conv(ctx: &mut IrContext, input: OpId, out_ty: NdType) -> OpId {
        let input_res = ctx.op(input).results[0];
        let c = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "NCEClusterTask"),
            vec![input_res],
            vec![out_ty],
            None,
            InsertPos::BlockEnd(ctx.module_block()),
        );
        ctx.set_attr(
            c,
            "nce_task_type",
            Attribute::Int {
                value: TASK_CONV,
                width: 64,
            },
        );
        c
    }

    fn copy_count(ctx: &IrContext) -> usize {
        ctx.walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| is_copy(ctx, o))
            .count()
    }

    #[test]
    fn pass_identity() {
        assert_eq!(
            OptimizeParallelCopiesPass.name(),
            "VPUIP.OptimizeParallelCopies"
        );
        assert!(ENABLE_OPTIMIZE_CONST_COPIES);
    }

    /// The plain "ParentOp -> CopyOp" arm (the zdec2 cos/sin owner):
    /// two copies of one shared DDR input fuse into the first.
    #[test]
    fn plain_arm_fuses_sibling_copies() {
        let mut ctx = IrContext::default();
        let src = alloc(&mut ctx, mk(&[1, 64, 1, 1], MemoryKind::DDR));
        let b1 = alloc(&mut ctx, mk(&[1, 64, 1, 1], MemoryKind::CMX_NN));
        let b2 = alloc(&mut ctx, mk(&[1, 64, 1, 1], MemoryKind::CMX_NN));
        let c1 = copy(&mut ctx, src, b1, mk(&[1, 64, 1, 1], MemoryKind::CMX_NN));
        let c2 = copy(&mut ctx, src, b2, mk(&[1, 64, 1, 1], MemoryKind::CMX_NN));
        // both copies need live results (conv users with use-free
        // results — Check 3 passes them)
        let _ = conv(&mut ctx, c1, mk(&[1, 64, 1, 1], MemoryKind::DDR));
        let _ = conv(&mut ctx, c2, mk(&[1, 64, 1, 1], MemoryKind::DDR));
        let pc = PassContext::default();
        OptimizeParallelCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        assert_eq!(copy_count(&ctx), 1, "the sibling copies must fuse");
        assert!(ctx.op(c2).block.is_none(), "the sibling copy is erased");
        assert!(ctx.op(b2).block.is_none(), "the dead sibling alloc dies");
        assert!(ctx.op(c1).block.is_some(), "the root copy survives");
    }

    /// THE LFM RMS-GAMMA CLASS (:373-379): two copies of one MULTI-USE
    /// const.Declare whose only user is a STATIC SW.Kernel (the tiled
    /// rms_norm kernel reads both per-tile gamma copies) — the copies
    /// FUSE. The C++ declines only DYNAMIC SwKernel users
    /// (hasBoundedBuffers || getDynamicInputShapesMap); the old
    /// translation declined every SW.Kernel user and kept both copies
    /// (the 25-vs-13 [1,1,1,64] NNDMA row).
    #[test]
    fn const_arm_fuses_static_sw_kernel_user_copies() {
        let mut ctx = IrContext::default();
        let gamma = {
            let block = ctx.module_block();
            crate::vpux::ir::create_op_at(
                &mut ctx,
                OpName::new("const", "Declare"),
                vec![],
                vec![mk(&[1, 1, 1, 64], MemoryKind::DDR)],
                None,
                InsertPos::BlockEnd(block),
            )
        };
        let b1 = alloc(&mut ctx, mk(&[1, 1, 1, 64], MemoryKind::CMX_NN));
        let b2 = alloc(&mut ctx, mk(&[1, 1, 1, 64], MemoryKind::CMX_NN));
        let c1 = copy(&mut ctx, gamma, b1, mk(&[1, 1, 1, 64], MemoryKind::CMX_NN));
        let c2 = copy(&mut ctx, gamma, b2, mk(&[1, 1, 1, 64], MemoryKind::CMX_NN));
        // the tiled rms_norm form (the LFM BT1-exit shape): ONE
        // SW.Kernel reading BOTH per-tile gamma copies + its out buff
        let out = alloc(&mut ctx, mk(&[1, 1, 16, 64], MemoryKind::CMX_NN));
        let (c1_res, c2_res, out_res) = (
            ctx.op(c1).results[0],
            ctx.op(c2).results[0],
            ctx.op(out).results[0],
        );
        let sw = {
            let block = ctx.module_block();
            crate::vpux::ir::create_op_at(
                &mut ctx,
                OpName::new("VPUIP", "SW.Kernel"),
                vec![c1_res, c2_res, out_res],
                vec![mk(&[1, 1, 16, 64], MemoryKind::CMX_NN)],
                None,
                InsertPos::BlockEnd(block),
            )
        };
        let pc = PassContext::default();
        OptimizeParallelCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        assert_eq!(copy_count(&ctx), 1, "the per-tile gamma copies must fuse");
        assert!(ctx.op(c2).block.is_none(), "the sibling copy is erased");
        assert!(ctx.op(b2).block.is_none(), "the dead sibling alloc dies");
        assert!(ctx.op(c1).block.is_some(), "the root copy survives");
        // the kernel now reads the root's result at BOTH per-tile slots
        let sw_ops = ctx.op(sw).operands.clone();
        assert_eq!(sw_ops[0], ctx.op(c1).results[0]);
        assert_eq!(sw_ops[1], ctx.op(c1).results[0]);
    }

    /// THE MILE-32 ARM: SharedBuffer -> SubView -> Copy — two sibling
    /// SubViews with the same static range; the sibling copy + subview
    /// die, the convs retarget the root.
    #[test]
    fn subview_parent_arm_fuses_same_range_siblings() {
        let mut ctx = IrContext::default();
        let source = alloc(&mut ctx, mk(&[1, 256, 1, 1], MemoryKind::DDR));
        let sv1 = subview(
            &mut ctx,
            source,
            mk(&[1, 128, 1, 1], MemoryKind::DDR),
            &[0, 0, 0, 0],
            &[1, 128, 1, 1],
        );
        let sv2 = subview(
            &mut ctx,
            source,
            mk(&[1, 128, 1, 1], MemoryKind::DDR),
            &[0, 0, 0, 0],
            &[1, 128, 1, 1],
        );
        let b1 = alloc(&mut ctx, mk(&[1, 128, 1, 1], MemoryKind::CMX_NN));
        let b2 = alloc(&mut ctx, mk(&[1, 128, 1, 1], MemoryKind::CMX_NN));
        let c1 = copy(&mut ctx, sv1, b1, mk(&[1, 128, 1, 1], MemoryKind::CMX_NN));
        let c2 = copy(&mut ctx, sv2, b2, mk(&[1, 128, 1, 1], MemoryKind::CMX_NN));
        let conv1 = conv(&mut ctx, c1, mk(&[1, 128, 1, 1], MemoryKind::DDR));
        let conv2 = conv(&mut ctx, c2, mk(&[1, 128, 1, 1], MemoryKind::DDR));
        let pc = PassContext::default();
        OptimizeParallelCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        assert_eq!(copy_count(&ctx), 1, "the SubView sibling copies must fuse");
        assert!(ctx.op(c2).block.is_none(), "the sibling copy is erased");
        assert!(ctx.op(sv2).block.is_none(), "the sibling SubView is erased");
        assert!(ctx.op(b2).block.is_none(), "the dead sibling alloc dies");
        assert!(ctx.op(c1).block.is_some() && ctx.op(sv1).block.is_some());
        // conv2 now reads the ROOT copy's result (the SubView + copy
        // result RAUWs)
        assert_eq!(ctx.op(conv2).operands[0], ctx.op(c1).results[0]);
        assert_eq!(ctx.op(conv1).operands[0], ctx.op(c1).results[0]);
    }

    /// `isBeneficialToKeepCopy` — the A-B-A-B repeated cycle whose
    /// first pass exceeds the CMX: the copies are KEPT (reload beats
    /// spill).
    #[test]
    fn full_buffer_reload_cycle_keeps_copies() {
        let mut ctx = IrContext::default();
        // two 800,000-B CMX buffers per cycle — the aligned pair
        // (1,619,968 B) exceeds the 1,471,472-B effective CMX
        let source = alloc(&mut ctx, mk(&[1, 800_000, 1, 1], MemoryKind::DDR));
        let ranges: [(&[i64], &[i64]); 4] = [
            (&[0, 0, 0, 0], &[1, 400_000, 1, 1]),
            (&[0, 400_000, 0, 0], &[1, 400_000, 1, 1]),
            (&[0, 0, 0, 0], &[1, 400_000, 1, 1]),
            (&[0, 400_000, 0, 0], &[1, 400_000, 1, 1]),
        ];
        for (offsets, sizes) in ranges {
            let sv = subview(&mut ctx, source, mk(sizes, MemoryKind::DDR), offsets, sizes);
            let buff = alloc(&mut ctx, mk(sizes, MemoryKind::CMX_NN));
            let c = copy(&mut ctx, sv, buff, mk(sizes, MemoryKind::CMX_NN));
            let _ = conv(&mut ctx, c, mk(sizes, MemoryKind::DDR));
        }
        let pc = PassContext::default();
        OptimizeParallelCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        assert_eq!(
            copy_count(&ctx),
            4,
            "the full-buffer-reload cycle must keep its copies"
        );
    }

    /// `calculateAlignedBuffersMemoryRequirement` on NPU40XX — the
    /// 32768-B offset packing with 1024-B size rounding.
    #[test]
    fn aligned_buffers_requirement_npu40xx() {
        // 32768 fits both alignments exactly
        assert_eq!(
            calculate_aligned_buffers_memory_requirement(&[32_768]),
            32_768
        );
        // two 1024-B buffers: the second needs a 32768-B-aligned start
        assert_eq!(
            calculate_aligned_buffers_memory_requirement(&[1_024, 1_024]),
            33_792
        );
        // the isBeneficialToKeepCopy test sizes: 800000 rounds to
        // 800768; the second start realigns to 819200
        assert_eq!(
            calculate_aligned_buffers_memory_requirement(&[800_000, 800_000]),
            1_619_968
        );
    }
}
