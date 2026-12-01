//! The WLM work-item list — the enqueue-op model, 1:1 over the
//! reference's VPUMI40XX enqueue chain as it behaves on the PWLM_V0_1
//! corpora (the zdec11 session; the wave-11 model was the degenerate
//! per-HW-queue form):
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
//! - `LinkEnqueueTargets` (link_enqueue_targets.cpp:132-195): DMA/DPU
//!   multi-task enqueues link their tasks and shrink to the HEAD
//!   (`supportsTaskLink`); AKI runs of >= 3 link round-robin into TWO
//!   chains — the enqueue keeps the two chain HEADS.
//! - `UnrollEnqueueOps` (unroll_enqueue_ops.cpp:40-76): every
//!   remaining multi-task enqueue splits one-per-task.
//!
//! Composed effect per enqueue run (the byte-proven zdec2 census):
//! DMA run -> ONE work item (the head task); DPU run -> ONE (the
//! head); SHV run -> the first min(2, len) tasks (the two round-robin
//! chain heads; a 2-run unrolls to both). One work item per queue
//! whose head lacks coverage (the bootstrap set — DMA-only on the
//! corpora: every non-DMA page-0 task enqueues at the start barrier).

use std::collections::BTreeMap;

use crate::vpux::core::barrier_info::{get_task_queue_type, TaskQueueType};
use crate::vpux::core::execution_group_analysis::ExecutorKind;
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

struct WiRun {
    kind: WiKind,
    queue: TaskQueueType,
    barrier: OpId,
    heads: Vec<OpId>,
    last: OpId,
}

/// Build the work-item list — the composed AddEnqueueOps +
/// AddBootstrapWorkItems + LinkEnqueueTargets + UnrollEnqueueOps
/// semantics over the task graph the pipeline leaves (each task's
/// `enqueueBarrier` attr, stamped by FindWlmEnqueueBarrierWithPages).
pub fn build_work_items(ctx: &IrContext) -> Vec<WorkItem> {
    let tasks: Vec<OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| is_task(ctx, o))
        .collect();
    let pos_of: BTreeMap<OpId, usize> = tasks.iter().enumerate().map(|(i, &t)| (t, i)).collect();
    let enq_of = |t: OpId| -> Option<OpId> {
        ctx.get_attr(t, crate::vpux::backend::vpurt::TASK_ENQUEUE_BARRIER)
            .and_then(|a| a.as_int())
            .map(|v| OpId(v as u32))
    };

    // the HW queues in IR (task-chain) order
    let mut queues: BTreeMap<TaskQueueType, Vec<OpId>> = BTreeMap::new();
    for &t in &tasks {
        queues
            .entry(get_task_queue_type(ctx, t, false, 1))
            .or_default()
            .push(t);
    }

    // the enqueue runs per queue (maximal consecutive same-barrier
    // groups; barrier-less tasks extend the current run — :300-322)
    // + the bootstrap prefixes (the leading uncovered runs)
    let mut runs: Vec<WiRun> = Vec::new();
    let mut bootstraps: Vec<(WiKind, TaskQueueType, OpId)> = Vec::new();
    for (queue, q_tasks) in &queues {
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
        for &t in q_tasks {
            match enq_of(t) {
                Some(bar) => {
                    let extends = queue_last_run
                        .map(|i| runs[i].barrier == bar)
                        .unwrap_or(false);
                    if extends {
                        // localPreviousEnqu.getEndMutable().assign (:300-303)
                        let i = queue_last_run.unwrap();
                        runs[i].last = t;
                    } else {
                        runs.push(WiRun {
                            kind,
                            queue: *queue,
                            barrier: bar,
                            heads: vec![t],
                            last: t,
                        });
                        queue_last_run = Some(runs.len() - 1);
                    }
                }
                None => match queue_last_run {
                    // a barrier-less task extends the queue's current
                    // run (:319-322)
                    Some(i) => runs[i].last = t,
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

    // the per-run work items: DMA/DPU -> the head (LinkEnqueueTargets
    // shrinks the enqueue to the linked chain head, :148-154); SHV ->
    // the first min(2, len) (the two round-robin chain heads :165-169;
    // a 2-run unrolls to both)
    for r in &mut runs {
        if let WiKind::Shv = r.kind {
            // the heads were recorded per task; collect the run's
            // tasks from heads..last via the queue positions
            let queue_tasks = &queues[&r.queue];
            let start = pos_of[&r.heads[0]];
            let end = pos_of[&r.last];
            let run_tasks: Vec<OpId> = queue_tasks
                .iter()
                .copied()
                .filter(|t| {
                    let p = pos_of[t];
                    p >= start && p <= end
                })
                .collect();
            r.heads = run_tasks.iter().take(2).copied().collect();
        }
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
    // order (:532-567)
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); node_barriers.len()];
    let mut indegree = vec![0usize; node_barriers.len()];
    let mut per_queue_runs: BTreeMap<TaskQueueType, Vec<usize>> = BTreeMap::new();
    for (i, r) in runs.iter().enumerate() {
        per_queue_runs.entry(r.queue).or_default().push(i);
    }
    for run_idxs in per_queue_runs.values() {
        let mut sorted = run_idxs.clone();
        sorted.sort_by_key(|&i| pos_of[&runs[i].last]);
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
    // EnqueTypeComparator (DPU -> SHV -> DMA, then tile, then list)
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
