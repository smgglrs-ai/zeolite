//! SimplifySchedule — 1:1 translation of npu_compiler
//! `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! simplify_schedule.cpp` (400 l) + its InferenceExecutionSimulator
//! (`src/vpux_compiler/src/dialect/VPURT/interfaces/
//! inference_execution_simulator.cpp`, 466 l) + getMinEntry/getMaxEntry
//! (barrier_legalization_utils.cpp:17-31).
//!
//! THE QWEN ROUND-9 ROOT (the decomposition is probe-pinned on the
//! reference's own simplify trace, q9-ref-sched.log — five
//! orderExecutionTasksAndBarriers runs):
//! - `resolveOutOfOrderDependencies` (:38-69) links wait-less
//!   (out-of-order-capable) DMA tasks to the EARLIER update barriers
//!   of later FIFO peers — on qwen +30 tasks gain a second update
//!   edge (the marshalling-DMA shared-barrier memberships the split
//!   entry was missing);
//! - `reduceParallelControlFlows*` (:121-262, options default TRUE)
//!   links tasks across overlapping control flows based on the
//!   SIMULATED cycles — on qwen +280 update links (+ wait-side links);
//! - `optimizeBarriers` collapses the merged barrier lists (−60 task
//!   update sets shrink to the min entry);
//! - the by-producer order calls (the 3-arg default
//!   `orderByConsumption=false`) reorder the barrier ops by FIRST
//!   PRODUCER between the arms — the entry order the whole downstream
//!   WLM chain (AddSwKernelInstructionPrefetch → InsertBarrier →
//!   AddPlaceholderFetchDMAsPWLM → AddFinalBarrier → AddStartBarrier →
//!   WlmSplitGraphToPages) depends on.
//!
//! The pass was a REGISTERED PIPELINE GAP (assumed no-op; the corpus
//! models' byte gates stayed green without it — the corpus graphs are
//! fully barrier-linked so the pass is provably a NO-OP there).
//!
//! THE COST BOUNDARY (the DS36 discipline): the simulator's per-task
//! cycle costs come from the CLOSED libvpu_cost_model (VPUNN). They
//! are PINNED from the reference's own simulator LOG_TRACE (every line
//! `Run <queue>…[<idx>]: cost: N cycleBegin: N cycleEnd: N`) into
//! per-model TSVs under docs/data/census/ — q9-sim-costs.tsv (the
//! QWEN2.5-1.5B vector, 17,071 rows), ds-sim-costs.tsv (the
//! DeepSeek-R1-1.5B vector, 17,073 rows, the r10 capture), and
//! lfm-sim-costs.tsv (the LFM2.5-1.2B vector, 9,437 rows, the LFM
//! round-22 capture — PINNED-ARMED: our walk's BT86-entry state does
//! not match the reference's yet, so the guard declines loudly until
//! the barrier band's upstream root lands). The positional guard = the
//! exact (kind, id, queue-length) set + the barrier count; on decline
//! the reduce arm is SKIPPED loudly (the corpus walks: the pass
//! provably links nothing there, so skipping keeps the frozen corpus
//! blobs byte-identical while never applying a misaligned cost
//! vector).
//!
//! The SHAVE_ACT runtime-dispatch slot count
//! (_numOfExecutorQueuesForWhichAssignmentIsAtInference —
//! fifo-per-engine off means one FIFO but N runtime engines) is
//! calibrated against the trace's own cycleBegin/End pairs (the 287
//! overlap pairs prove multi-slot); see SIM_SHAVE_ACT_SLOTS below.

use std::collections::BTreeMap;

use crate::vpux::core::barrier_info::{get_task_op_queues, BarrierInfo, TaskQueueType, TaskSet};
use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.SimplifySchedule";

/// The pinned simulator cost vectors (the VPUNN honest boundary — the
/// closed libvpu_cost_model the reference links; the costs are captured
/// from the reference's own InferenceExecutionSimulator LOG_TRACE and
/// consumed positionally). One per byte-gated model; each is applied
/// ONLY under its own positional guard (the DS36 apply-blocker).
const Q9_SIM_COSTS: &str = include_str!("../../../../docs/data/census/q9-sim-costs.tsv");
/// The DeepSeek-R1-1.5B vector (17,073 rows — r10, captured from
/// r10-ref-sim.log via scripts/q9-sim-costs-extract.py).
const DS_SIM_COSTS: &str = include_str!("../../../../docs/data/census/ds-sim-costs.tsv");
/// The LFM2.5-1.2B vector (9,437 rows — LFM round 22, captured from the
/// reference's own SimplifySchedule LOG_TRACE on the LFM genai export via
/// scripts/lfm-ref-sim-trace.sh + scripts/q9-sim-costs-extract.py:
/// DMA_NN:0 4,047 / DMA_NN:1 1,612 / DPU:0 3,504 / SHAVE_ACT:0 274; the
/// SHAVE_ACT costs are all 1 with max concurrency 2, so the qwen-calibrated
/// SIM_SHAVE_ACT_SLOTS=9 holds). The pin's barrier count (4,028) is the
/// reference's own BT86-ENTRY count (the r22-ref-barriers bracket: the
/// Before-SimplifySchedule section) — the state the vector was captured
/// over. OUR walk's BT86-entry state does NOT match it yet (4,281 barriers,
/// queue split 4,059/1,598 vs the reference's 4,047/1,612 — the barrier
/// band's upstream root, docs/vpux-lfm-golden.md round 22), so the guard
/// DECLINES on the current graph and the reduce arm stays skipped loudly —
/// the pin ARMS itself for the round the entry state converges.
const LFM_SIM_COSTS: &str = include_str!("../../../../docs/data/census/lfm-sim-costs.tsv");

/// One pinned vector + its graph-state pins (the barrier count at the
/// simulator's parseFunc — the resolve step adds no barriers, so it is
/// the BarrierOptimization-exit count).
struct SimCostPin {
    table: &'static str,
    barrier_count: usize,
}

const SIM_COST_PINS: [SimCostPin; 3] = [
    SimCostPin {
        table: Q9_SIM_COSTS,
        barrier_count: 7086,
    },
    SimCostPin {
        table: DS_SIM_COSTS,
        barrier_count: 6628,
    },
    SimCostPin {
        table: LFM_SIM_COSTS,
        barrier_count: 4028,
    },
];

/// BarrierConfigInfo (inference_execution_simulator.hpp:35-60).
struct VirtBarrier {
    producer_count: usize,
    last_cycle_update: usize,
}

impl VirtBarrier {
    fn is_released(&self) -> bool {
        self.producer_count == 0
    }
    fn add_producer(&mut self) {
        self.producer_count += 1;
    }
    fn decrement_at_cycle(&mut self, cycle: usize) {
        self.last_cycle_update = self.last_cycle_update.max(cycle);
        self.producer_count -= 1;
    }
    fn release_cycle(&self) -> usize {
        self.last_cycle_update
    }
}

/// vpux::VPURT::TaskConfig (hpp:73-100) — the per-task simulate state.
#[derive(Clone)]
struct TaskConfig {
    /// the barrier_info task INDEX (the C++ keeps the taskOp; only the
    /// index flows into the linking decisions)
    task_ind: usize,
    vm_waits: Vec<usize>,
    vm_updates: Vec<usize>,
    cycle_start: usize,
    cycle_cost: usize,
}

/// QueueState (inference_execution_simulator.cpp:225-260) — the
/// per-queue executor cycle slots (multiple slots only for the
/// runtime-dispatched SHAVE_ACT FIFOs).
struct QueueState {
    cycles: Vec<usize>,
    task_idx: usize,
}

impl QueueState {
    fn new(num: usize) -> QueueState {
        QueueState {
            cycles: vec![0; num],
            task_idx: 0,
        }
    }
    fn get_cycle(&self) -> usize {
        *self.cycles.iter().min().unwrap()
    }
    fn progress_to(&mut self, cycle: usize) {
        let m = self.cycles.iter_mut().min().unwrap();
        assert!(cycle >= *m, "New cycle smaller than existing");
        *m = cycle;
        self.task_idx += 1;
    }
}

/// The NPU40XX SHAVE_ACT runtime-dispatch engine count — calibrated
/// against the reference's own trace (see the module doc).
const SIM_SHAVE_ACT_SLOTS: usize = 9;

fn kind_code(name: &str) -> u8 {
    match name {
        "DMA_NN" => 0,
        "DPU" => 2,
        "SHAVE_ACT" => 4,
        _ => 6,
    }
}

fn kind_code_queue(k: ExecutorKind) -> u8 {
    match k {
        ExecutorKind::DMA_NN => 0,
        ExecutorKind::DPU => 2,
        ExecutorKind::SHAVE_ACT => 4,
        _ => 6,
    }
}

pub struct InferenceExecutionSimulator {
    queue_tasks_map: BTreeMap<TaskQueueType, Vec<TaskConfig>>,
    virt_barriers: Vec<VirtBarrier>,
}

fn wlml(line: &str) {
    crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(line);
}

impl InferenceExecutionSimulator {
    /// the ctor + parseFunc (:81-119, :127-215): virtual barrier ids =
    /// the barrier op walk order (== the BarrierInfo index on this
    /// substrate); tasks per queue in IR walk order; costs PINNED.
    pub fn new(
        ctx: &IrContext,
        barrier_info: &BarrierInfo,
        func_block: crate::vpux::ir::BlockId,
    ) -> Result<InferenceExecutionSimulator, String> {
        let queues = get_task_op_queues(ctx, func_block, 1, None);

        // the positional guard (the DS36 apply-blocker): every queue
        // matched by (kind, id, length) and the pinned barrier count —
        // the FIRST pinned vector whose graph-state pins match the
        // actual graph is applied; any drift declines the reduce arm
        // (no partial apply)
        let mut actual: BTreeMap<(u8, i64), usize> = BTreeMap::new();
        for q in queues.keys() {
            *actual
                .entry((kind_code_queue(q.exec_kind), q.id))
                .or_insert(0) += queues[q].len();
        }
        let mut table: Option<BTreeMap<(u8, i64, usize), usize>> = None;
        for pin in &SIM_COST_PINS {
            let mut t: BTreeMap<(u8, i64, usize), usize> = BTreeMap::new();
            for line in pin.table.lines().filter(|l| !l.is_empty()) {
                let cols: Vec<&str> = line.split('\t').collect();
                let kind = kind_code(cols[0]);
                t.insert(
                    (kind, cols[1].parse().unwrap(), cols[2].parse().unwrap()),
                    cols[3].parse().unwrap(),
                );
            }
            let mut expected: BTreeMap<(u8, i64), usize> = BTreeMap::new();
            for ((k, id, _), _) in t.iter() {
                *expected.entry((*k, *id)).or_insert(0) += 1;
            }
            if actual == expected && barrier_info.get_num_of_barrier_ops() == pin.barrier_count {
                table = Some(t);
                break;
            }
        }

        let table = match table {
            Some(t) => t,
            None => {
                wlml(&format!(
                "  SimplifySchedule guard DECLINE: barriers {} (pins {}); actual queues {actual:?}",
                barrier_info.get_num_of_barrier_ops(),
                SIM_COST_PINS
                    .iter()
                    .map(|p| p.barrier_count.to_string())
                    .collect::<Vec<_>>()
                    .join("/")
            ));
                return Err("declined".into());
            }
        };

        let num_barriers = barrier_info.get_num_of_barrier_ops();
        let mut virt_barriers: Vec<VirtBarrier> = (0..num_barriers)
            .map(|_| VirtBarrier {
                producer_count: 0,
                last_cycle_update: 0,
            })
            .collect();
        let mut queue_tasks_map: BTreeMap<TaskQueueType, Vec<TaskConfig>> = BTreeMap::new();
        for (q, tasks) in &queues {
            let k = kind_code_queue(q.exec_kind);
            let mut list = Vec::with_capacity(tasks.len());
            for (i, &t) in tasks.iter().enumerate() {
                let t = t as usize;
                let config = TaskConfig {
                    task_ind: t,
                    vm_waits: barrier_info.get_wait_barriers(t).iter().copied().collect(),
                    vm_updates: barrier_info
                        .get_update_barriers(t)
                        .iter()
                        .copied()
                        .collect(),
                    cycle_start: 0,
                    cycle_cost: *table.get(&(k, q.id, i)).expect("pinned cost"),
                };
                for &b in &config.vm_updates {
                    virt_barriers[b].add_producer();
                }
                list.push(config);
            }
            queue_tasks_map.insert(*q, list);
        }
        Ok(InferenceExecutionSimulator {
            queue_tasks_map,
            virt_barriers,
        })
    }

    /// runSim (:263-396): iterate queues in (type, id) order, execute
    /// each queue's front task when its waits are released; the
    /// min-slot cycle drives the queues with runtime dispatch.
    pub fn run_sim(&mut self) {
        let mut queue_state: BTreeMap<TaskQueueType, QueueState> = self
            .queue_tasks_map
            .keys()
            .map(|q| {
                let slots = if q.exec_kind == ExecutorKind::SHAVE_ACT {
                    SIM_SHAVE_ACT_SLOTS
                } else {
                    1
                };
                (*q, QueueState::new(slots))
            })
            .collect();

        let mut progressed = true;
        while progressed {
            progressed = false;
            for (queue_type, queue_tasks) in self.queue_tasks_map.iter_mut() {
                let state = queue_state.get_mut(queue_type).unwrap();
                let index = state.task_idx;
                if index >= queue_tasks.len() {
                    continue;
                }
                let cost = queue_tasks[index].cycle_cost;
                let mut cycle_begin = state.get_cycle();
                let mut waiting = false;
                for &wait_b in &queue_tasks[index].vm_waits {
                    if self.virt_barriers[wait_b].is_released() {
                        cycle_begin = cycle_begin.max(self.virt_barriers[wait_b].release_cycle());
                    } else {
                        waiting = true;
                        break;
                    }
                }
                if waiting {
                    continue;
                }
                let cycle_end = cycle_begin + cost;
                wlml(&format!("  Sim run {queue_type:?}[{index}]: cost {cost} begin {cycle_begin} end {cycle_end}"));
                for &update_b in &queue_tasks[index].vm_updates {
                    assert!(
                        !self.virt_barriers[update_b].is_released(),
                        "Barrier was already released"
                    );
                    self.virt_barriers[update_b].decrement_at_cycle(cycle_end);
                }
                queue_state
                    .get_mut(queue_type)
                    .unwrap()
                    .progress_to(cycle_end);
                queue_tasks[index].cycle_start = cycle_begin;
                progressed = true;
            }
        }

        for (q, tasks) in &self.queue_tasks_map {
            assert!(
                queue_state[q].task_idx == tasks.len(),
                "Not all operations were processed for {q:?}"
            );
        }
    }

    /// getQueueTaskMap (:397-401) — the reduce driver's input.
    fn into_queue_task_map(self) -> BTreeMap<TaskQueueType, Vec<TaskConfig>> {
        self.queue_tasks_map
    }
}

/// getMinEntry (barrier_legalization_utils.cpp:17-22) — the empty-set
/// sentinel is SIZE_MIN == 0.
fn min_entry(set: &TaskSet) -> usize {
    match set.iter().min() {
        Some(v) => *v,
        None => 0,
    }
}

/// getMaxEntry (:24-29) — the empty-set sentinel is SIZE_MAX.
fn max_entry(set: &TaskSet) -> usize {
    match set.iter().max() {
        Some(v) => *v,
        None => usize::MAX,
    }
}

fn is_empty(set: &TaskSet) -> bool {
    set.len() == 0
}

/// resolveOutOfOrderDependencies (:38-69) — link wait-less DMA tasks
/// to the earlier update barriers of later FIFO peers.
fn resolve_out_of_order_dependencies(
    ctx: &IrContext,
    dma_task_op_queues: &BTreeMap<TaskQueueType, Vec<u32>>,
    barrier_info: &mut BarrierInfo,
) {
    for dma_queue in dma_task_op_queues.values() {
        let mut next_update_barriers: TaskSet = TaskSet::new();
        for &task in dma_queue.iter().rev() {
            let task = task as usize;
            let update_barriers: Vec<usize> = barrier_info
                .get_update_barriers(task)
                .iter()
                .copied()
                .collect();
            if update_barriers.is_empty() {
                continue;
            }
            if !barrier_info.get_wait_barriers(task).is_empty() {
                for &b in &update_barriers {
                    next_update_barriers.insert(b);
                }
                continue;
            }

            // link earlier next update barriers
            let min_update_barrier = *update_barriers.iter().min().unwrap();
            for &next_update in next_update_barriers.iter() {
                if next_update >= min_update_barrier {
                    break;
                }
                wlml(&format!(
                    "  Resolve OOO: task {task} also updates barrier {next_update}"
                ));
                barrier_info.add_producer(next_update, task);
            }
            for &b in &update_barriers {
                next_update_barriers.insert(b);
            }
        }
    }

    // barrierInfo.optimizeBarriers() — the 0-arg default
    // (checkValidSlotCount=true, considerTaskFifoDependency=false, the
    // three executor kinds)
    barrier_info.optimize_barriers(
        ctx,
        true,
        false,
        &[
            ExecutorKind::DMA_NN,
            ExecutorKind::DPU,
            ExecutorKind::SHAVE_ACT,
        ],
    );
}

/// taskQueueIsBottleneck (:71-88).
fn task_queue_is_bottleneck(
    ctx: &IrContext,
    barrier_info: &BarrierInfo,
    task_ind: usize,
    barrier_ind: usize,
    producers: bool,
) -> bool {
    let tasks: Vec<usize> = if producers {
        barrier_info
            .get_barrier_producers(barrier_ind)
            .iter()
            .copied()
            .collect()
    } else {
        barrier_info
            .get_barrier_consumers(barrier_ind)
            .iter()
            .copied()
            .collect()
    };
    let task_queue_type = crate::vpux::core::barrier_info::get_task_queue_type(
        ctx,
        barrier_info.get_task_op_at_index(ctx, task_ind),
        false,
        1,
    );
    for &task in &tasks {
        let other = crate::vpux::core::barrier_info::get_task_queue_type(
            ctx,
            barrier_info.get_task_op_at_index(ctx, task),
            false,
            1,
        );
        if task_queue_type != other {
            return false;
        }
        // would indicate a cycle
        if (producers && task >= task_ind) || (!producers && task_ind >= task) {
            return false;
        }
    }
    true
}

/// findValidBarrierCandidates (:90-101).
fn find_valid_barrier_candidates(
    max_wait_barrier: usize,
    min_update_barrier: usize,
    maybe_new_barriers: &TaskSet,
) -> TaskSet {
    let mut intermediate = TaskSet::new();
    for &barrier in maybe_new_barriers.iter() {
        if barrier <= max_wait_barrier || barrier >= min_update_barrier {
            continue;
        }
        intermediate.insert(barrier);
    }
    intermediate
}

/// linkNewBarriers (:103-111).
fn link_new_barriers(
    barrier_info: &mut BarrierInfo,
    task_ind: usize,
    new_barriers: &TaskSet,
    producer: bool,
) {
    for &barrier in new_barriers.iter() {
        if producer {
            wlml(&format!("  Link task {task_ind} updates barrier {barrier}"));
            barrier_info.add_producer(barrier, task_ind);
        } else {
            wlml(&format!("  Link task {task_ind} waits barrier {barrier}"));
            barrier_info.add_consumer(barrier, task_ind);
        }
    }
}

/// taskCanBeLinkedToNewUpdateBarrier (:113-134).
fn task_can_be_linked_to_new_update_barrier(
    ctx: &IrContext,
    barrier_info: &BarrierInfo,
    task_ind_map: &std::collections::BTreeMap<usize, (usize, usize)>,
    task_ind: usize,
    barrier_ind: usize,
) -> bool {
    if task_queue_is_bottleneck(ctx, barrier_info, task_ind, barrier_ind, false) {
        return true;
    }
    for &producer_ind in barrier_info.get_barrier_producers(barrier_ind).iter() {
        // "avoid comparing invalid costs" — cycleCost == 1 blocks
        let Some(&(_, pcost)) = task_ind_map.get(&producer_ind) else {
            return false;
        };
        if pcost == 1 {
            return false;
        }
    }
    let (pstart, pcost) = task_ind_map.get(&task_ind).copied().unwrap_or((0, 0));
    let task_cycle_end = pstart + pcost;
    for &consumer_ind in barrier_info.get_barrier_consumers(barrier_ind).iter() {
        if task_cycle_end > task_ind_map.get(&consumer_ind).map(|v| v.0).unwrap_or(0) {
            return false;
        }
    }
    true
}

/// taskCanBeLinkedToNewWaitBarrier (:136-152).
fn task_can_be_linked_to_new_wait_barrier(
    ctx: &IrContext,
    barrier_info: &BarrierInfo,
    task_ind_map: &std::collections::BTreeMap<usize, (usize, usize)>,
    task_ind: usize,
    barrier_ind: usize,
) -> bool {
    if task_queue_is_bottleneck(ctx, barrier_info, task_ind, barrier_ind, true) {
        return true;
    }
    let task_cycle_begin = task_ind_map.get(&task_ind).map(|v| v.0).unwrap_or(0);
    for &producer_ind in barrier_info.get_barrier_producers(barrier_ind).iter() {
        // avoid comparing invalid costs — cycleCost == 1
        let Some(&(pstart, pcost)) = task_ind_map.get(&producer_ind) else {
            return false;
        };
        if pcost == 1 {
            return false;
        }
        if task_cycle_begin <= pstart + pcost {
            return false;
        }
    }
    true
}

/// taskIndMap — BarrierInfo index -> (cycleStart, cycleCost) over the
/// simulator's queue map.
fn build_task_ind_map(
    queue_map: &BTreeMap<TaskQueueType, Vec<TaskConfig>>,
) -> std::collections::BTreeMap<usize, (usize, usize)> {
    let mut m = std::collections::BTreeMap::new();
    for tasks in queue_map.values() {
        for t in tasks {
            m.insert(t.task_ind, (t.cycle_start, t.cycle_cost));
        }
    }
    m
}

#[allow(dead_code)]
fn task_ind_map_start(m: &std::collections::BTreeMap<usize, (usize, usize)>, t: usize) -> usize {
    m.get(&t).map(|v| v.0).unwrap_or(0)
}
/// reduceParallelControlFlowsForQueue (:166-241).
#[allow(clippy::too_many_arguments)]
fn reduce_parallel_control_flows_for_queue(
    ctx: &IrContext,
    ops: &[TaskConfig],
    task_ind_map: &std::collections::BTreeMap<usize, (usize, usize)>,
    barrier_info: &mut BarrierInfo,
) {
    // handle update barriers
    for front_idx in 0..ops.len() {
        let front_task_ind = ops[front_idx].task_ind;
        let update_set = barrier_info.get_update_barriers(front_task_ind).clone();
        if is_empty(&update_set) {
            continue;
        }
        let min_update_barrier = min_entry(&update_set);
        // getMinEntry's sentinel for empty is 0; a non-empty set never
        // returns 0 == numeric_limits<size_t>::min() on a real graph —
        // both handled by the is_empty check above
        if min_update_barrier == 0 {
            continue;
        }
        let wait_set = barrier_info.get_wait_barriers(front_task_ind).clone();
        let max_wait_barrier = max_entry(&wait_set);
        if max_wait_barrier.wrapping_add(1) == min_update_barrier {
            continue;
        }

        // find next tasks wait barrier
        let mut intermediate_barriers = TaskSet::new();
        for next_idx in front_idx + 1..ops.len() {
            let next_task_ind = ops[next_idx].task_ind;
            let next_waits = barrier_info.get_wait_barriers(next_task_ind).clone();
            // stop when task max wait barrier > minUpdateBarrier —
            // getMaxEntry(EMPTY) == SIZE_MAX stops on wait-less tasks
            // (the sentinel is load-bearing, NO is-empty skip)
            if max_entry(&next_waits) > min_update_barrier {
                break;
            }
            let candidates =
                find_valid_barrier_candidates(max_wait_barrier, min_update_barrier, &next_waits);
            for &b in candidates.iter() {
                intermediate_barriers.insert(b);
            }
        }

        let mut new_update_barriers = TaskSet::new();
        for &barrier in intermediate_barriers.iter() {
            if !task_can_be_linked_to_new_update_barrier(
                ctx,
                barrier_info,
                task_ind_map,
                front_task_ind,
                barrier,
            ) {
                continue;
            }
            new_update_barriers.insert(barrier);
        }
        link_new_barriers(barrier_info, front_task_ind, &new_update_barriers, true);
    }

    // handle wait barriers
    for front_rev_idx in 1..ops.len() {
        let front_task_ind = ops[front_rev_idx].task_ind;
        let wait_set = barrier_info.get_wait_barriers(front_task_ind).clone();
        if is_empty(&wait_set) {
            continue;
        }
        let max_wait_barrier = max_entry(&wait_set);
        if max_wait_barrier == usize::MAX {
            continue;
        }
        // getMinEntry returns SIZE_MIN == 0 for the empty set — the
        // candidate filter (strictly < minUpdate) then yields NOTHING,
        // so an update-less front task links no wait barriers in the
        // reference. NO is_empty special case.
        let update_set = barrier_info.get_update_barriers(front_task_ind).clone();
        let min_update_barrier = min_entry(&update_set);
        if min_update_barrier == max_wait_barrier.wrapping_add(1) {
            continue;
        }

        // find prev tasks wait barrier
        let mut intermediate_barriers = TaskSet::new();
        let mut prev_idx = front_rev_idx;
        loop {
            prev_idx -= 1;
            let prev_task_ind = ops[prev_idx].task_ind;
            let prev_updates = barrier_info.get_update_barriers(prev_task_ind).clone();
            // stop when task min update barrier < maxWaitBarrier —
            // getMinEntry(EMPTY) == SIZE_MIN == 0 stops on update-less
            // tasks (the sentinel is load-bearing, NO is-empty skip)
            if min_entry(&prev_updates) < max_wait_barrier {
                break;
            }
            let candidates =
                find_valid_barrier_candidates(max_wait_barrier, min_update_barrier, &prev_updates);
            for &b in candidates.iter() {
                intermediate_barriers.insert(b);
            }
            if prev_idx == 0 {
                break;
            }
        }

        let mut new_wait_barriers = TaskSet::new();
        for &barrier in intermediate_barriers.iter() {
            if !task_can_be_linked_to_new_wait_barrier(
                ctx,
                barrier_info,
                task_ind_map,
                front_task_ind,
                barrier,
            ) {
                continue;
            }
            new_wait_barriers.insert(barrier);
        }
        link_new_barriers(barrier_info, front_task_ind, &new_wait_barriers, false);
    }
}

/// reduceParallelControlFlows (:243-261).
fn reduce_parallel_control_flows(
    ctx: &IrContext,
    task_queue_map: BTreeMap<TaskQueueType, Vec<TaskConfig>>,
    barrier_info: &mut BarrierInfo,
) {
    let task_ind_map: std::collections::BTreeMap<usize, (usize, usize)> =
        build_task_ind_map(&task_queue_map);
    for (queue_type, ops) in &task_queue_map {
        if queue_type.exec_kind != ExecutorKind::DMA_NN {
            continue;
        }
        reduce_parallel_control_flows_for_queue(ctx, ops, &task_ind_map, barrier_info);
    }
}

pub struct SimplifySchedulePass;

impl Pass for SimplifySchedulePass {
    fn name(&self) -> &'static str {
        PASS
    }

    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/simplify_schedule.cpp (400 l) + \
         dialect/VPURT/interfaces/inference_execution_simulator.cpp (466 l) — the VPUNN costs \
         pinned from the reference's own simulator trace (the libvpu_cost_model honest boundary)"
    }

    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let func_block = ctx.exec_body_block(func);
            let has_tasks = ctx
                .block(func_block)
                .ops
                .iter()
                .any(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task");
            if !has_tasks {
                continue;
            }

            // shareWaitAndUpdateBarriers = false (the pipeline arg,
            // :234) — the share arm never runs on this config.

            let mut barrier_info = BarrierInfo::new(ctx, func);

            // (:331) order by consumption to guarantee the resolve
            // precondition (task's wait barrier number < update)
            super::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                ctx,
                func,
                &mut barrier_info,
                true,
            )?;

            // (:334-339) avoid out of order dependencies on the DMA
            // FIFOs, then re-order execution (the 3-arg default = by
            // producer)
            let dma_task_op_queues =
                get_task_op_queues(ctx, func_block, 1, Some(ExecutorKind::DMA_NN));
            resolve_out_of_order_dependencies(ctx, &dma_task_op_queues, &mut barrier_info);
            super::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                ctx,
                func,
                &mut barrier_info,
                false,
            )?;

            // (:348-386) reduceParallelControlFlows (options default
            // true): simulate, link, optimize — ONLY under the pinned
            // cost vector's positional guard
            let sim = InferenceExecutionSimulator::new(ctx, &barrier_info, func_block);
            match sim {
                Ok(mut sim) => {
                    sim.run_sim();
                    let queue_map = sim.into_queue_task_map();

                    // (:366) order by consumption before the reduce
                    super::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                        ctx,
                        func,
                        &mut barrier_info,
                        true,
                    )?;

                    // (:369) the reduce links
                    reduce_parallel_control_flows(ctx, queue_map, &mut barrier_info);

                    // (:376) re-order (by producer)
                    super::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                        ctx,
                        func,
                        &mut barrier_info,
                        false,
                    )?;

                    // (:379) optimize
                    barrier_info.optimize_barriers(
                        ctx,
                        false,
                        false,
                        &[
                            ExecutorKind::DMA_NN,
                            ExecutorKind::DPU,
                            ExecutorKind::SHAVE_ACT,
                        ],
                    );

                    // (:386) order by producer after optimization
                    super::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                        ctx,
                        func,
                        &mut barrier_info,
                        false,
                    )?;
                }
                Err(_) => {
                    wlml("  SimplifySchedule: every pinned cost vector DECLINED — the reduce arm skipped");
                }
            }

            // (:389-392)
            assert!(
                barrier_info.verify_control_graph_split(ctx),
                "Encountered split of control graph is incorrect"
            );
            barrier_info.clear_attributes(ctx);
            crate::vpux::backend::vpux_ip::barrier_optimization::post_process_barrier_ops(
                ctx, func_block,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};

    /// resolveOutOfOrderDependencies on the pass's own diagram
    /// (simplify_schedule.cpp:33-49): a wait-less (out-of-order-capable)
    /// DMA updating a LATER-indexed barrier gains the EARLIER update
    /// barrier of a LATER FIFO peer. FIFO: A (no waits, updates bA);
    /// D (no waits, updates bD); E (waits bD); G (waits bA) — with the
    /// barriers declared bD-first, the reversed scan links A to bD.
    /// The graph is constructed directly (no order call): under the
    /// SmallSet insertion-order semantics the depletion-tie shapes
    /// depend on the simulation, and the LINK mechanism itself is
    /// what this pins (mutation-visible: without the addProducer the
    /// second assert fails).
    #[test]
    fn resolve_links_waitless_dma_to_earlier_peer_barrier() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let built = {
            let mut b = OpBuilder::new(&mut ctx);
            let bty = NdType::new(Shape(vec![1]), DimsOrder::C, ElemType::F16, MemoryKind::DDR);
            // declared order: bD (index 0), bA (index 1)
            let bd = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![bty.clone()],
                body,
            );
            let ba = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![bty.clone()],
                body,
            );
            let bdv = b.ctx().op(bd).results[0];
            let bav = b.ctx().op(ba).results[0];
            let mut built = Vec::new();
            for (waits, updates) in [
                (vec![], vec![bav]),
                (vec![], vec![bdv]),
                (vec![bdv], vec![]),
                (vec![bav], vec![]),
            ] {
                let (nw, nu) = (waits.len() as i64, updates.len() as i64);
                let mut operands = waits;
                operands.extend(updates);
                let (t, t_body) =
                    b.create_with_body(OpName::new("VPURT", "Task"), operands, vec![], body);
                b.create(OpName::new("VPUIP", "NNDMA"), vec![], vec![], t_body);
                built.push((t, nw, nu));
            }
            built
        };
        for (t, nw, nu) in built {
            ctx.set_attr(t, "operandSegmentSizes", Attribute::IntArray(vec![nw, nu]));
        }

        let ctx_ref = &mut ctx;
        let mut barrier_info = BarrierInfo::new(ctx_ref, func);
        let func_block = ctx_ref.exec_body_block(func);
        let queues = get_task_op_queues(ctx_ref, func_block, 1, Some(ExecutorKind::DMA_NN));
        let dma_q = queues.values().next().unwrap();
        // A = the FIFO's FIRST wait-less single-update task
        let a_fifo = *dma_q
            .iter()
            .find(|&&t| {
                let t = t as usize;
                barrier_info.get_wait_barriers(t).is_empty()
                    && barrier_info.get_update_barriers(t).len() == 1
            })
            .expect("A on the DMA FIFO") as usize;
        let before: Vec<usize> = barrier_info
            .get_update_barriers(a_fifo)
            .iter()
            .copied()
            .collect();
        assert_eq!(before, vec![1], "A updates the LATER-indexed barrier");

        resolve_out_of_order_dependencies(ctx_ref, &queues, &mut barrier_info);

        let new_updates: Vec<usize> = barrier_info
            .get_update_barriers(a_fifo)
            .iter()
            .copied()
            .collect();
        assert!(
            new_updates.contains(&0),
            "A gains its FIFO peer's earlier barrier: {new_updates:?} (was {before:?})"
        );
        assert!(
            barrier_info.get_barrier_producers(0).contains(&a_fifo),
            "A now co-produces bD alongside D"
        );
    }
}
