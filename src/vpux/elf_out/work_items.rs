//! The WLM work-item list — the enqueue-op model, 1:1 over the
//! reference's VPUMI40XX enqueue chain as it behaves on the PWLM_V0_1
//! corpora (the zdec11/round-11 sessions; the wave-11 model was the
//! degenerate per-HW-queue form):
//!
//! - `AddEnqueueOps` (add_enqueue_ops.cpp): `addPredefinedEnqusFor
//!   TasksWithFetch` (:203-272 — one enqueue per DPU invariant /
//!   ActKernelRange run, MERGING consecutive same-barrier groups) +
//!   `addPredefinedEnqusForDmas` (:275-335 — per DMA FIFO, maximal
//!   same-enqueue-barrier runs; barrier-less tasks extend the current
//!   run, a leading barrier-less run is the BOOTSTRAP set) +
//!   `getEnqueueOpsOrder` (:611-617 — the EnqueueOpGroupsGraph
//!   topological order: nodes = barrier groups in barrier order,
//!   edges per HW queue by last-task index, Kahn picking the smallest
//!   barrier index; within a group the EnqueTypeComparator orders
//!   DPU -> SHV -> DMA, :358-371).
//! - `AddBootstrapWorkItems` (add_bootstrap_work_items.cpp:78-111):
//!   one bootstrap enqueue per queue whose HEAD is not covered by an
//!   enqueue op — placed at the FRONT of the work-item list.
//! - **`GroupExecutionOps` + `SplitEnqueueOps` (the round-11 arms)**:
//!   group_exec_ops.cpp:154-240 walks each queue's
//!   DPUInvariant x DPUVariant (and ActKernelRange x
//!   ActKernelInvocation) chain with `getNextUntil` (:60-86) bounded
//!   by `METADATA_MAX_INVARIANT_COUNT`/`_VARIANT_COUNT`/
//!   `_KERNEL_RANGE_COUNT`/`_KERNEL_INVOCATION_COUNT` each /2
//!   (group_exec_ops.cpp:131-152; the NPU40XX capacities —
//!   wlm_constraint_utils.cpp:12-16: invariant 64 / variant 128 /
//!   kernel-range 64 / kernel-invo 64, so the walk bounds are 32
//!   invariants / 64 variants / 32 ranges / 32 invocations — and the
//!   SHAVE pair is NOT divided per engine on PWLM_V0_1:
//!   `_enableSwFifoPerShave` is only true for FWLM_V1_PAGES,
//!   setup_npu_constraint.cpp:118) and stamps each group's
//!   max-secondary task `lastSecondaryTaskInExecutionGroup`
//!   (:196-197). split_enqueue_ops.cpp:60-89 then splits every
//!   EnqueueOp right after the marked tasks (the walk excludes the
//!   enqueue's LAST task — a marker on the last task is the run
//!   boundary itself, no split): EACH SPLIT = ONE MORE WORK ITEM. The
//!   boundary semantics — extend the group while the counts INCLUDING
//!   the candidate stay within the bounds — are the reference's own
//!   execution-group packing (execution_group_analysis.cpp:42-142,
//!   `ExecutionGroupAnalysis`, the same groups the fetch-DMA
//!   placeholders carry via `exec_group_idx`), so the translation
//!   rides the already-translated analysis.
//!   The new enqueue pieces keep the original's barrier and take its
//!   position in the enqueue-list order (:74-97, insertion at the
//!   split op, prevEnqueue chained through the pieces).
//! - `LinkEnqueueTargets` (link_enqueue_targets.cpp:132-195): DMA/DPU
//!   multi-task enqueues link their tasks and shrink to the HEAD
//!   (`supportsTaskLink`); AKI runs of >= 3 link round-robin into TWO
//!   chains — the enqueue keeps the two chain HEADS — and the links
//!   (the DPU variant chain + the SHV round-robin in task_sections)
//!   cut at the SAME markers the split cut at.
//! - `UnrollEnqueueOps` (unroll_enqueue_ops.cpp:40-76): every
//!   remaining multi-task enqueue splits one-per-task.
//!
//! Composed effect per enqueue run (the byte-proven zdec2 census, +
//! the round-11 split): DMA run -> ONE work item (the head task);
//! DPU run -> ONE per SPLIT PIECE (the piece head invariant); SHV run
//! -> the first min(2, len) tasks per split piece (the two
//! round-robin chain heads; a 2-run unrolls to both). One work item
//! per queue whose head lacks coverage (the bootstrap set — DMA-only
//! on the corpora: every non-DMA page-0 task enqueues at the start
//! barrier).

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use crate::vpux::core::barrier_info::{get_task_queue_type, nce_variant_ops_pub};
use crate::vpux::core::execution_group_analysis::{
    ExecutionGroupAnalysis, ExecutorKind, TaskQueueType,
};
use crate::vpux::ir::{IrContext, OpId};

fn is_task(ctx: &IrContext, op: OpId) -> bool {
    ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "Task"
}

fn inner_op(ctx: &IrContext, task: OpId) -> OpId {
    let body = ctx.exec_body_block(task);
    ctx.block(body).ops[0]
}

/// The DMA FIFO (list) of a task — the src memory kind (DDR -> 0,
/// CMX -> 1), the fetch placeholders riding list 0
/// (add_placeholder_fetch_dmas_pwlm.cpp:366-368).
pub fn dma_list_of(ctx: &IrContext, task: OpId) -> u32 {
    let inner = inner_op(ctx, task);
    if ctx.op(inner).name.op == "FetchDMA" {
        return 0;
    }
    let src = ctx.op(inner).operands[0];
    match ctx.value(src).ty.mem_kind {
        crate::vpux::ir::types::MemoryKind::DDR => 0,
        _ => 1,
    }
}

/// The execution groups over the WLM enqueue queues — GroupExecutionOps
/// (group_exec_ops.cpp:154-240): per queue, the metadata-capacity
/// packing of the primary tasks (DPUInvariant / ActKernelRange) with
/// the secondary weights (DPUVariant count / SwKernelRun count). The
/// bounds are the getMetadataSize /2 values (group_exec_ops.cpp
/// :131-152 + setup_npu_constraint.cpp:169-204): variant 128/2 = 64,
/// invariant 64/2 = 32, kernel-invocation 64/2 = 32, kernel-range
/// 64/2 = 32 (the SHAVE counts are NOT per-engine on PWLM_V0_1 —
/// `_enableSwFifoPerShave` is FWLM_V1_PAGES only, :118).
struct QueueGroups {
    /// per HW queue, the tasks in FIFO (IR) order
    queues: BTreeMap<TaskQueueType, Vec<OpId>>,
    /// per HW queue, each execution group's member QUEUE POSITIONS
    /// (the ExecutionGroupOps' primary members — GroupExecutionOps
    /// moves each group's invariants/ranges into its group op)
    groups: BTreeMap<TaskQueueType, Vec<Vec<usize>>>,
    /// per HW queue, the queue POSITIONS of each execution group's
    /// last primary task (the `lastSecondaryTaskInExecutionGroup`
    /// markers sit on their LAST secondary task)
    group_ends: BTreeMap<TaskQueueType, BTreeSet<usize>>,
}

fn queues_and_group_ends(ctx: &IrContext) -> QueueGroups {
    let tasks: Vec<OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| is_task(ctx, o))
        .collect();
    let ord_of: BTreeMap<OpId, u32> = tasks
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, i as u32))
        .collect();

    // the HW queues in IR (task-chain) order
    let mut queues: BTreeMap<TaskQueueType, Vec<OpId>> = BTreeMap::new();
    for &t in &tasks {
        queues
            .entry(get_task_queue_type(ctx, t, false, 1))
            .or_default()
            .push(t);
    }

    // the secondary weights (execution_group_analysis.cpp:56-61 the
    // SwKernelRun count per SHV task, :109-121 the DPUTask count per
    // NCEClusterTask) + the queue maps in the analysis's ordinal space
    let mut sw_weights: std::collections::HashMap<u32, usize> = Default::default();
    let mut dpu_weights: std::collections::HashMap<u32, usize> = Default::default();
    let mut queue_ordinals: BTreeMap<TaskQueueType, Vec<u32>> = BTreeMap::new();
    for (queue, q_tasks) in &queues {
        let mut ords = Vec::with_capacity(q_tasks.len());
        for &t in q_tasks {
            let ord = ord_of[&t];
            ords.push(ord);
            match queue.exec_kind {
                ExecutorKind::DPU => {
                    dpu_weights.insert(ord, nce_variant_ops_pub(ctx, t).len().max(1));
                }
                ExecutorKind::SHAVE_ACT => {
                    // execution_group_analysis.cpp:55-61 — the number of
                    // SwKernelOp runs in the task body (>= 1; 1 on the
                    // corpora)
                    let body = ctx.exec_body_block(t);
                    sw_weights.insert(ord, ctx.block(body).ops.len().max(1));
                }
                _ => {}
            }
        }
        queue_ordinals.insert(*queue, ords);
    }

    let analysis = ExecutionGroupAnalysis::with_task_weights(
        queue_ordinals,
        sw_weights,
        dpu_weights,
        /* maxVariant */ 128 / 2,
        /* maxInvariant */ 64 / 2,
        /* maxInvocation */ 64 / 2,
        /* maxRange */ 64 / 2,
        /* tiles */ 1,
    );

    // the ordinals back to queue positions; each group's LAST task is
    // the marker carrier's primary (getNextUntil's return value =
    // the group's maxPrimary)
    let mut groups_by_queue: BTreeMap<TaskQueueType, Vec<Vec<usize>>> = BTreeMap::new();
    let mut group_ends: BTreeMap<TaskQueueType, BTreeSet<usize>> = BTreeMap::new();
    let mut add_queue = |queue: &TaskQueueType, list: &BTreeMap<TaskQueueType, Vec<Vec<u32>>>| {
        let Some(gs) = list.get(queue) else {
            return;
        };
        let q_tasks = &queues[queue];
        let mut by_pos: Vec<Vec<usize>> = Vec::with_capacity(gs.len());
        let ends = group_ends.entry(*queue).or_default();
        for g in gs {
            let mut positions: Vec<usize> = Vec::with_capacity(g.len());
            for &ord in g {
                let Some(pos) = q_tasks.iter().position(|&t| ord_of[&t] == ord) else {
                    continue;
                };
                positions.push(pos);
            }
            if let Some(&last) = positions.last() {
                ends.insert(last);
            }
            by_pos.push(positions);
        }
        groups_by_queue.entry(*queue).or_default().extend(by_pos);
    };
    for queue in queues.keys() {
        match queue.exec_kind {
            ExecutorKind::DPU => add_queue(queue, analysis.get_dpu_execution_groups()),
            ExecutorKind::SHAVE_ACT => add_queue(queue, analysis.get_act_shv_execution_groups()),
            _ => {}
        }
    }

    QueueGroups {
        queues,
        groups: groups_by_queue,
        group_ends,
    }
}

/// The ExecutionGroupOps — GroupExecutionOps' actual group membership
/// (group_exec_ops.cpp:154-240): per group, the member primary tasks
/// (the DPU invariants / SHV ranges), FIFO-packed to the metadata
/// capacity with the secondary weights. Public for
/// ResolveWLMTaskLocation (task_locations.rs): the reference's CMX
/// slot walk runs between GroupExecutionOps and UnGroupExecutionOps
/// and iterates THESE group ops (resolve_WLM_task_locations.cpp
/// :95-123 — numberOfOpsInGroup is the group's per-type member count,
/// not a flat chunk); DPUVariant window slots and the fetch DMA
/// widths both derive from the same groups. Corpus-scoped: 1 tile
/// (the per-tile list heads collapse into the queue-ordered groups).
pub struct ExecGroups {
    /// the DPU invariant groups — per group, the member NCE tasks
    pub dpu: Vec<Vec<OpId>>,
    /// the SHV range groups — per group, the member SW.Kernel tasks
    pub shv: Vec<Vec<OpId>>,
}

pub fn exec_groups(ctx: &IrContext) -> ExecGroups {
    let qg = queues_and_group_ends(ctx);
    let mut dpu = Vec::new();
    let mut shv = Vec::new();
    for (queue, groups) in &qg.groups {
        let q_tasks = &qg.queues[queue];
        let out = match queue.exec_kind {
            ExecutorKind::DPU => &mut dpu,
            ExecutorKind::SHAVE_ACT => &mut shv,
            _ => continue,
        };
        for g in groups {
            out.push(g.iter().map(|&p| q_tasks[p]).collect());
        }
    }
    ExecGroups { dpu, shv }
}

/// The execution-group END tasks — the tasks whose LAST secondary task
/// carries `lastSecondaryTaskInExecutionGroup`
/// (group_exec_ops.cpp:196-197): SplitEnqueueOps
/// (split_enqueue_ops.cpp:60-89) cuts every enqueue op right after
/// them, so the DPU variant chain and the SHV round-robin links
/// (task_sections.rs) cut at the same markers.
pub fn exec_group_end_tasks(ctx: &IrContext) -> BTreeSet<OpId> {
    let qg = queues_and_group_ends(ctx);
    let mut out = BTreeSet::new();
    for (queue, ends) in &qg.group_ends {
        let q_tasks = &qg.queues[queue];
        for &p in ends {
            if let Some(&t) = q_tasks.get(p) {
                out.insert(t);
            }
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WiKind {
    Dma { list: u32 },
    Dpu,
    Shv,
}

/// One serialized work item: the executor class, the FIRST task it
/// enqueues (the wi_desc_ptr target — the DMA list offset / the
/// variant / invocation location of the head), and its enqueue
/// barrier (None = bootstrap).
#[derive(Clone, Debug)]
pub struct WorkItem {
    pub kind: WiKind,
    pub head: OpId,
    pub barrier: Option<OpId>,
}

/// The queue key of a work item's run — the EnqueTypeComparator
/// (add_enqueue_ops.cpp:358-371): task type first (the enum is
/// DMA -> SHV -> DPU and the comparator REVERSES it — the PWLM
/// enqueue order is DPU, SHV, DMA), then tile, then list.
fn queue_sort_key(kind: &WiKind, queue: &TaskQueueType) -> (u8, i64, i64) {
    match kind {
        WiKind::Dpu => (0, 0, 0),
        WiKind::Shv => {
            // the SHV queue id encodes list*numTiles + tile (1 tile:
            // shave.cpp:15)
            (1, queue.id % 1, queue.id / 1)
        }
        WiKind::Dma { list } => (2, 0, *list as i64),
    }
}

/// One enqueue op — a maximal same-barrier run over one HW queue, in
/// queue positions ([first_pos, last_pos] inclusive).
struct WiRun {
    kind: WiKind,
    queue: TaskQueueType,
    barrier: OpId,
    first_pos: usize,
    last_pos: usize,
    heads: Vec<OpId>,
}

/// Build the work-item list — the composed AddEnqueueOps +
/// AddBootstrapWorkItems + SplitEnqueueOps + LinkEnqueueTargets +
/// UnrollEnqueueOps semantics over the task graph the pipeline leaves
/// (each task's `enqueueBarrier` attr, stamped by
/// FindWlmEnqueueBarrierWithPages).
pub fn build_work_items(ctx: &IrContext) -> Vec<WorkItem> {
    let qg = queues_and_group_ends(ctx);
    let enq_of = |t: OpId| -> Option<OpId> {
        ctx.get_attr(t, crate::vpux::backend::vpurt::TASK_ENQUEUE_BARRIER)
            .and_then(|a| a.as_int())
            .map(|v| OpId(v as u32))
    };

    // the enqueue runs per queue (maximal consecutive same-barrier
    // groups; barrier-less tasks extend the current run — :300-322)
    // + the bootstrap prefixes (the leading uncovered runs)
    let mut runs: Vec<WiRun> = Vec::new();
    let mut bootstraps: Vec<(WiKind, TaskQueueType, OpId)> = Vec::new();
    for (queue, q_tasks) in &qg.queues {
        let kind = match queue.exec_kind {
            ExecutorKind::DMA_NN => WiKind::Dma {
                list: dma_list_of(ctx, q_tasks[0]),
            },
            ExecutorKind::DPU => WiKind::Dpu,
            _ => WiKind::Shv,
        };
        let mut boot_prefix: Vec<OpId> = Vec::new();
        // localPreviousEnqu — the queue's OWN last enqueue (reset per
        // FIFO iteration, :292)
        let mut queue_last_run: Option<usize> = None;
        for (pos, &t) in q_tasks.iter().enumerate() {
            match enq_of(t) {
                Some(bar) => {
                    let extends = queue_last_run
                        .map(|i| runs[i].barrier == bar)
                        .unwrap_or(false);
                    if extends {
                        // localPreviousEnqu.getEndMutable().assign (:300-303)
                        let i = queue_last_run.unwrap();
                        runs[i].last_pos = pos;
                    } else {
                        runs.push(WiRun {
                            kind,
                            queue: *queue,
                            barrier: bar,
                            first_pos: pos,
                            last_pos: pos,
                            heads: Vec::new(),
                        });
                        queue_last_run = Some(runs.len() - 1);
                    }
                }
                None => match queue_last_run {
                    // a barrier-less task extends the queue's current
                    // run (:319-322)
                    Some(i) => runs[i].last_pos = pos,
                    None => boot_prefix.push(t),
                },
            }
        }
        // addEnqueueForOp (:78-111) — a queue whose HEAD is not
        // covered gets ONE bootstrap work item (the chain head)
        if !boot_prefix.is_empty() {
            bootstraps.push((kind, *queue, boot_prefix[0]));
        }
    }

    // SplitEnqueueOps (split_enqueue_ops.cpp:60-89): split every
    // DPU/SHV enqueue run at the execution-group markers — every task
    // of the run EXCEPT the last is checked; a cut right after the
    // marked task starts the next enqueue piece at the following
    // task. DMA enqueues never split (no markers on DMA tasks).
    // bootstrap enqueues keep the pass too — but the leading
    // barrier-less coverage on the corpora is DMA-only (:48-58 the
    // walk skips the enqueue's last task, so the bootstrap DMA runs
    // are untouched anyway).
    let mut split_runs: Vec<WiRun> = Vec::with_capacity(runs.len());
    for r in runs {
        let cut = match r.kind {
            WiKind::Dpu | WiKind::Shv => {
                let empty = BTreeSet::new();
                let ends = qg.group_ends.get(&r.queue).unwrap_or(&empty);
                let mut prev = r.first_pos;
                let mut pieces: Vec<(usize, usize)> = Vec::new();
                for &p in ends.range(r.first_pos..r.last_pos) {
                    pieces.push((prev, p));
                    prev = p + 1;
                }
                pieces.push((prev, r.last_pos));
                pieces
            }
            WiKind::Dma { .. } => vec![(r.first_pos, r.last_pos)],
        };
        for (lo, hi) in cut {
            split_runs.push(WiRun {
                kind: r.kind,
                queue: r.queue,
                barrier: r.barrier,
                first_pos: lo,
                last_pos: hi,
                heads: Vec::new(),
            });
        }
    }
    let mut runs = split_runs;

    // the per-run work items: DMA/DPU -> the piece head
    // (LinkEnqueueTargets shrinks the linked chain to the head,
    // :148-154); SHV -> the first min(2, len) tasks per PIECE (the
    // two round-robin chain heads :165-169; a 2-run unrolls to both —
    // the weights are 1 on the corpora so task == invocation)
    for r in &mut runs {
        let q_tasks = &qg.queues[&r.queue];
        let piece: Vec<OpId> = q_tasks[r.first_pos..=r.last_pos].to_vec();
        r.heads = match r.kind {
            WiKind::Dma { .. } | WiKind::Dpu => vec![piece[0]],
            WiKind::Shv => piece.iter().take(2).copied().collect(),
        };
    }

    // EnqueueOpGroupsGraph (add_enqueue_ops.cpp:351-573): nodes = the
    // barrier groups, edges per HW queue by the run's last-task
    // order, Kahn's algorithm picking the smallest barrier index
    let barriers: Vec<OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .collect();
    let barrier_vidx: BTreeMap<OpId, usize> =
        barriers.iter().enumerate().map(|(i, &b)| (b, i)).collect();

    let mut group_of: BTreeMap<OpId, Vec<usize>> = BTreeMap::new();
    for (i, r) in runs.iter().enumerate() {
        group_of.entry(r.barrier).or_default().push(i);
    }
    let node_barriers: Vec<OpId> = group_of.keys().copied().collect();
    let node_of: BTreeMap<OpId, usize> = node_barriers
        .iter()
        .enumerate()
        .map(|(i, &b)| (b, i))
        .collect();

    // edges: per queue, chain the groups by their run's last-task
    // order (:532-567 — the sort by the enqueue END task index)
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); node_barriers.len()];
    let mut indegree = vec![0usize; node_barriers.len()];
    let mut per_queue_runs: BTreeMap<TaskQueueType, Vec<usize>> = BTreeMap::new();
    for (i, r) in runs.iter().enumerate() {
        per_queue_runs.entry(r.queue).or_default().push(i);
    }
    for run_idxs in per_queue_runs.values() {
        let mut sorted = run_idxs.clone();
        sorted.sort_by_key(|&i| runs[i].last_pos);
        for w in sorted.windows(2) {
            let (a, b) = (node_of[&runs[w[0]].barrier], node_of[&runs[w[1]].barrier]);
            if a != b && !adj[a].contains(&b) {
                adj[a].push(b);
                indegree[b] += 1;
            }
        }
    }

    // Kahn with the smallest barrier index first (:415-456 — the
    // ready set is ordered by the node VALUE = the barrier index)
    let mut ready: Vec<usize> = (0..node_barriers.len())
        .filter(|&n| indegree[n] == 0)
        .collect();
    ready.sort_by_key(|&n| barrier_vidx[&node_barriers[n]]);
    let mut order: Vec<usize> = Vec::new();
    let mut indeg = indegree;
    while !ready.is_empty() {
        let cur = ready.remove(0);
        order.push(cur);
        for &n in &adj[cur] {
            indeg[n] -= 1;
            if indeg[n] == 0 {
                ready.push(n);
                ready.sort_by_key(|&n| barrier_vidx[&node_barriers[n]]);
            }
        }
    }

    // the bootstrap work items first (addEnqueueForOp moves them
    // before the first enqueue op), ordered by the queue comparator
    let mut boot_sorted = bootstraps;
    boot_sorted.sort_by_key(|(k, q, _)| queue_sort_key(k, q));
    let mut out: Vec<WorkItem> = boot_sorted
        .into_iter()
        .map(|(kind, _, head)| WorkItem {
            kind,
            head,
            barrier: None,
        })
        .collect();
    // the groups in topological order; within a group the runs by the
    // EnqueTypeComparator (DPU -> SHV -> DMA, then tile, then list) —
    // the split pieces keep the run's position, in chain order
    // (split_enqueue_ops.cpp:74-97 inserts each piece at the split
    // point, prevEnqueue threaded through)
    for &node in &order {
        let bar = node_barriers[node];
        let mut group = group_of[&bar].clone();
        group.sort_by_key(|&i| queue_sort_key(&runs[i].kind, &runs[i].queue));
        for i in group {
            for &h in &runs[i].heads {
                out.push(WorkItem {
                    kind: runs[i].kind,
                    head: h,
                    barrier: Some(bar),
                });
            }
        }
    }
    out
}

/// The per-barrier work-item index/count — the managedBarrier
/// `work_item_idx`/`enqueue_count` words: the FIRST work item
/// enqueued at the barrier and how many (the final per-task enqueue
/// census after UnrollEnqueueOps).
pub fn barrier_wi_counts(wis: &[WorkItem]) -> BTreeMap<OpId, (u32, u32)> {
    let mut out: BTreeMap<OpId, (u32, u32)> = BTreeMap::new();
    for (i, wi) in wis.iter().enumerate() {
        if let Some(bar) = wi.barrier {
            let e = out.entry(bar).or_insert((i as u32, 0));
            e.1 += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // getNextUntil's boundary (group_exec_ops.cpp:60-86, via the
    // reference's own packing in execution_group_analysis.cpp:92-142
    // — the DPU arm, bounds invariant 32 / variant 64): a candidate
    // PRIMARY joins the group iff the counts INCLUDING it stay within
    // the bounds — the first overflowing task starts the next group
    // and the marker (its group's maxSecondary) sits at the end of
    // the group BEFORE it.
    #[test]
    fn dpu_groups_hit_the_invariant_bound() {
        let q = TaskQueueType::new(ExecutorKind::DPU, 0);
        let analysis = ExecutionGroupAnalysis::with_task_weights(
            BTreeMap::from([(q, (0..100u32).collect())]),
            Default::default(),
            (0..100u32).map(|i| (i, 1usize)).collect(),
            128 / 2,
            64 / 2,
            64 / 2,
            64 / 2,
            1,
        );
        let groups = &analysis.get_dpu_execution_groups()[&q];
        assert_eq!(groups.len(), 4);
        assert_eq!(groups[0].len(), 32); // single-variant invariants: the 33rd overflows
        assert_eq!(groups[1].len(), 32);
        assert_eq!(groups[2].len(), 32);
        assert_eq!(groups[3].len(), 4);
        assert_eq!(groups[0].last(), Some(&31));
        assert_eq!(groups[1].last(), Some(&63));
    }

    // the VARIANT bound: 3-variant invariants — the 22nd would take
    // the cumulative variants to 66 > 64, so the group ends at 21
    #[test]
    fn dpu_groups_hit_the_variant_bound() {
        let q = TaskQueueType::new(ExecutorKind::DPU, 0);
        let analysis = ExecutionGroupAnalysis::with_task_weights(
            BTreeMap::from([(q, (0..60u32).collect())]),
            Default::default(),
            (0..60u32).map(|i| (i, 3usize)).collect(),
            128 / 2,
            64 / 2,
            64 / 2,
            64 / 2,
            1,
        );
        let groups = &analysis.get_dpu_execution_groups()[&q];
        assert_eq!(groups[0].len(), 21);
        assert_eq!(groups[0].last(), Some(&20));
    }

    // the SHV arm (execution_group_analysis.cpp:42-90 — bounds
    // invocation 32 / range 32): equal counts, the range bound fires
    #[test]
    fn shv_groups_hit_the_range_bound() {
        let q = TaskQueueType::new(ExecutorKind::SHAVE_ACT, 0);
        let analysis = ExecutionGroupAnalysis::with_task_weights(
            BTreeMap::from([(q, (0..70u32).collect())]),
            (0..70u32).map(|i| (i, 1usize)).collect(),
            Default::default(),
            128 / 2,
            64 / 2,
            64 / 2,
            64 / 2,
            1,
        );
        let groups = &analysis.get_act_shv_execution_groups()[&q];
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].len(), 32);
        assert_eq!(groups[0].last(), Some(&31));
        assert_eq!(groups[2].len(), 6);
    }
}
