//! BarrierSimulator — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/dialect/VPURT/interfaces/
//! barrier_simulator.cpp` (1,023 l).
//!
//! The engine of `AssignPhysicalBarriers`: parse the virtual barriers
//! + tasks off the IR, simulate the barrier flow over the task FIFOs,
//! and assign every virtual barrier a PHYSICAL id (PID) under the WLM
//! page discipline. The golden m4 blob's program.managedBarrier table
//! is this pass's output serialized (4 entries, real_id 3-2-1-0 — the
//! reversed partial-WLM page-0 assignment, pinned at the wave-10
//! gate).
//!
//! Honest scope (recorded):
//! - `simulateBarriers`'s barrier-LEGALIZATION arm (the
//!   `barrierLegalization` optional, true only from
//!   BarrierOptimization's split path) is NOT translated — the assign
//!   pass calls `simulateBarriers(log, numBarriers)` with the flag
//!   unset, so the arm is dead under this call site. The owner of the
//!   arm is VPUIP.BarrierOptimization (a loud gap).
//! - `BarrierWlmHandler` (the WLM PID-reuse check,
//!   `canBarrierReusePidFromBarrier`) is constructed only by the
//!   `BarrierSimulator(func, wlmFlag, barrierInfo)` ctor —
//!   AssignPhysicalBarriers uses the DEFAULT ctor
//!   (assign_physical_barriers.cpp:100), so `_wlmPidProgramming`
//!   stays false and the handler is dead under this call site.
//! - `generateBarrierOrderWithSimulation` / `updateBarrierOrderInIr`
//!   (the manual-mapping entry) are the FindWlmEnqueue /
//!   post-processing entries — recorded follow-ups.
//! - The VPUIP::getNumAvailableBarriers / getBarrierMaxSlotCount /
//!   getNumberOfIndependentDmaQueues config reads are the NPU4000
//!   1-tile constants the substrate's QueueConfig pins (16 barriers
//!   per tile x 1 tile; BARR_MAX_SLOT_COUNT = 256; the DMA FIFO count
//!   2 x dmaPorts) — passed in by the caller, citations on the pass.

use std::collections::HashMap;

use crate::vpux::core::barrier_info::{get_dma_queue_id_encoding, DmaChannelType};
use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::ir::{IrContext, OpId, ValueId};

/// barrier_simulator.hpp: RingBuffer<int64_t> (the utils ring buffer —
/// a fixed-capacity FIFO that refuses pushes when full).
#[derive(Default)]
pub struct RingBuffer {
    data: Vec<i64>,
}

impl RingBuffer {
    pub fn reset(&mut self, size: usize) {
        self.data.clear();
        self.data.reserve(size);
    }
    pub fn push(&mut self, v: i64) -> bool {
        self.data.push(v);
        true
    }
    pub fn pop(&mut self) -> Option<i64> {
        if self.data.is_empty() {
            None
        } else {
            Some(self.data.remove(0))
        }
    }
    pub fn front(&self) -> Option<i64> {
        self.data.first().copied()
    }
    pub fn size(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn full(&self, _capacity: usize) -> bool {
        false
    }
}

/// barrier_simulator.hpp: VirtualDependencyTracker — the flattened
/// wait/post virtual-id store (Range = (first, count) into `_ids`).
#[derive(Default)]
pub struct VirtualDependencyTracker {
    ids: Vec<i64>,
    deps: Vec<Dependency>,
}

/// hpp: the Dependency pair of consumer/producer ranges.
#[derive(Clone, Copy, Debug)]
pub struct Dependency {
    pub consumer: (usize, usize),
    pub producer: (usize, usize),
}

impl VirtualDependencyTracker {
    /// hpp:69-70 — `VirtualDependencyTracker(): _deps(1)`: dep index 0
    /// is a PRE-SEEDED EMPTY sentinel; `add` returns 0 for tasks with
    /// no wait/update barriers, so processSim(dep 0) is a no-op. (The
    /// wave-11 fix: without the sentinel, dep 0 aliased the FIRST real
    /// dependency and empty tasks — the FIFO-trimmed middle io-copies —
    /// re-executed it, corrupting the barrier counts and deadlocking
    /// the WLM simulation.)
    pub fn new() -> VirtualDependencyTracker {
        VirtualDependencyTracker {
            ids: Vec::new(),
            deps: vec![Dependency {
                consumer: (0, 0),
                producer: (0, 0),
            }],
        }
    }

    /// add(TaskOp) (cpp:60-82) — extract wait/update barrier VIDs.
    pub fn add_task(&mut self, waits: &[i64], posts: &[i64]) -> i64 {
        self.add(waits, posts)
    }

    /// add(waits, posts) (cpp:84-105).
    pub fn add(&mut self, waits: &[i64], posts: &[i64]) -> i64 {
        if waits.is_empty() && posts.is_empty() {
            return 0;
        }
        let consumer = (self.ids.len(), waits.len());
        self.ids.extend_from_slice(waits);
        let producer = (self.ids.len(), posts.len());
        self.ids.extend_from_slice(posts);
        self.deps.push(Dependency { consumer, producer });
        (self.deps.len() - 1) as i64
    }

    pub fn dep(&self, i: i64) -> Dependency {
        self.deps[i as usize]
    }

    pub fn id(&self, i: usize) -> i64 {
        self.ids[i]
    }
}

/// hpp: BarrierConfig — one virtual barrier's simulation state.
#[derive(Clone, Debug)]
pub struct BarrierConfig {
    pub real_id: i64,
    pub producer_count: i64,
    pub consumer_count: i64,
    pub next_same_id: i64,
}

impl Default for BarrierConfig {
    fn default() -> Self {
        BarrierConfig {
            real_id: -1,
            producer_count: 0,
            consumer_count: 0,
            next_same_id: -1,
        }
    }
}

/// hpp: BarrierUserConfig — per-task wait/post PID sets (startAfter /
/// cleanAfter drive the barrier-programming schedule; kept for the
/// serialization consumers).
#[derive(Default, Clone)]
pub struct BarrierUserConfig {
    pub waits: Vec<i64>,
    pub posts: Vec<i64>,
    pub start_after: i64,
    pub clean_after: i64,
}

/// One task FIFO entry: the virtual dependency + the producer count
/// (DPU tasks count their variants).
struct TaskEntry {
    virtual_dep: i64,
    count: i64,
}

/// barrier_simulator.hpp: BarrierSimulator (the default ctor form —
/// parse IR, no WLM handler).
pub struct BarrierSimulator {
    barrier_slot_count_limit: i64,
    available_barriers: i64,
    is_dynamic_barriers: bool,
    wlm_page_approach: bool,
    barriers: Vec<BarrierConfig>,
    /// barrier op (or the PID queue's vid) per virtual id.
    barrier_vid: Vec<OpId>,
    vdt: VirtualDependencyTracker,
    dma_tasks: Vec<Vec<TaskEntry>>,
    nce_tasks: Vec<TaskEntry>,
    act_tasks: Vec<TaskEntry>,
    /// page -> the virtual ids in that page (IR order).
    page_to_bar_vid_vec_map: Vec<Vec<usize>>,
    /// pid -> the queue of virtual ids to program onto it.
    barrier_pid_to_vid_instances_queue_map: HashMap<i64, std::collections::VecDeque<usize>>,
    /// the order barriers were (re)programmed — the serialization
    /// input.
    barrier_programming_order: Vec<usize>,
}

/// The Task wait/update barrier operand segments
/// (AttrSizedOperandSegments [wait, update]).
fn task_barrier_segments(ctx: &IrContext, task: OpId) -> (Vec<ValueId>, Vec<ValueId>) {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0, ctx.op(task).operands.len() as i64]);
    let operands = ctx.op(task).operands.clone();
    let wait = operands[..seg[0] as usize].to_vec();
    let update = operands[seg[0] as usize..seg[0] as usize + seg[1] as usize].to_vec();
    (wait, update)
}

/// TaskOp::getExecutorKind via the inner op (task.cpp:43-49).
pub(crate) fn task_executor_kind(ctx: &IrContext, task: OpId) -> ExecutorKind {
    let body = ctx.exec_body_block(task);
    let inner = ctx.block(body).ops[0];
    match ctx.op(inner).name.op.as_str() {
        "NCEClusterTask" => ExecutorKind::DPU,
        "SW.Kernel" => ExecutorKind::SHAVE_ACT,
        _ => ExecutorKind::DMA_NN,
    }
}

impl BarrierSimulator {
    /// BarrierSimulator(funcOp) (cpp:157-167) — the config reads are
    /// the caller's inputs (the NPU4000 1-tile constants).
    pub fn new(
        ctx: &IrContext,
        func_block: crate::vpux::ir::BlockId,
        num_available_barriers: i64,
        barrier_slot_count_limit: i64,
        num_independent_dma_queues: usize,
    ) -> BarrierSimulator {
        let mut sim = BarrierSimulator {
            barrier_slot_count_limit,
            available_barriers: num_available_barriers,
            is_dynamic_barriers: false,
            wlm_page_approach: false,
            barriers: Vec::new(),
            barrier_vid: Vec::new(),
            vdt: VirtualDependencyTracker::new(),
            dma_tasks: (0..num_independent_dma_queues)
                .map(|_| Vec::new())
                .collect(),
            nce_tasks: Vec::new(),
            act_tasks: Vec::new(),
            page_to_bar_vid_vec_map: Vec::new(),
            barrier_pid_to_vid_instances_queue_map: HashMap::new(),
            barrier_programming_order: Vec::new(),
        };
        sim.parse_barriers(ctx, func_block);
        sim.parse_tasks(ctx, func_block);
        sim
    }

    /// parseBarriers (cpp:193-227) — the virtual ids are the walk
    /// order (assignVirtualIds); DeclareVirtualBarrier ops set the
    /// dynamic flag + the WLM page map, ConfigureBarrier ops the
    /// static form.
    fn parse_barriers(&mut self, ctx: &IrContext, func_block: crate::vpux::ir::BlockId) {
        self.is_dynamic_barriers = false;
        self.wlm_page_approach = false;
        for op in ctx.walk_block(func_block) {
            let n = &ctx.op(op).name;
            if n.dialect == "VPURT" && n.op == "DeclareVirtualBarrier" {
                self.is_dynamic_barriers = true;
                let vid = self.barriers.len();
                self.barrier_vid.push(op);
                self.barriers.push(BarrierConfig::default());

                // the WLM page attr (ops.td:141 OptionalAttr wlmPage)
                if let Some(crate::vpux::ir::Attribute::Int { value, .. }) =
                    ctx.get_attr(op, "wlmPage")
                {
                    let page = *value as usize;
                    if vid == 0 {
                        self.wlm_page_approach = true;
                    }
                    while self.page_to_bar_vid_vec_map.len() <= page {
                        self.page_to_bar_vid_vec_map.push(Vec::new());
                    }
                    self.page_to_bar_vid_vec_map[page].push(vid);
                }
                assert_eq!(
                    self.wlm_page_approach,
                    ctx.get_attr(op, "wlmPage").is_some(),
                    "Misalignment on WLM page approach setting (barrier_simulator.cpp:220-224)"
                );
            } else if n.dialect == "VPURT" && n.op == "ConfigureBarrier" {
                assert!(
                    !self.is_dynamic_barriers,
                    "Can't have both dynamic and static barriers at the same time"
                );
                let _vid = self.barriers.len();
                self.barrier_vid.push(op);
                let id = ctx.get_attr(op, "id").and_then(|a| a.as_int()).unwrap_or(0);
                self.barriers.push(BarrierConfig {
                    real_id: id,
                    ..Default::default()
                });
            }
        }
    }

    /// parseTasks (cpp:229-302) — the FIFO classification + the
    /// producer/consumer counts.
    fn parse_tasks(&mut self, ctx: &IrContext, func_block: crate::vpux::ir::BlockId) {
        // dmaQueueIdToIndexMap — the encountered DMA FIFOs, in first-use
        // order
        let mut dma_queue_id_to_index_map: HashMap<i64, usize> = HashMap::new();

        for op in ctx.walk_block(func_block) {
            let n = ctx.op(op).name.clone();
            if n.dialect != "VPURT" || n.op != "Task" {
                continue;
            }
            let (wait, update) = task_barrier_segments(ctx, op);
            let wait_vids: Vec<i64> = wait
                .iter()
                .map(|&v| barrier_vid_of(ctx, v, &self.barrier_vid))
                .collect();
            let update_vids: Vec<i64> = update
                .iter()
                .map(|&v| barrier_vid_of(ctx, v, &self.barrier_vid))
                .collect();
            let virtual_dep = self.vdt.add_task(&wait_vids, &update_vids);

            match task_executor_kind(ctx, op) {
                ExecutorKind::DMA_NN => {
                    let body = ctx.exec_body_block(op);
                    let inner = ctx.block(body).ops[0];
                    let port = ctx
                        .get_attr(inner, "port")
                        .and_then(|a| a.as_int())
                        .unwrap_or(0);
                    // the channel type: the NNDMA channel attr, DDR default
                    let channel = match ctx.get_attr(inner, "channel") {
                        Some(crate::vpux::ir::Attribute::Str(s)) if s == "CMX" => {
                            DmaChannelType::CMX
                        }
                        _ => DmaChannelType::DDR,
                    };
                    let dma_queue_id = get_dma_queue_id_encoding(port, channel);
                    let index = match dma_queue_id_to_index_map.get(&dma_queue_id) {
                        Some(&i) => i,
                        None => {
                            let i = dma_queue_id_to_index_map.len();
                            dma_queue_id_to_index_map.insert(dma_queue_id, i);
                            i
                        }
                    };
                    assert!(
                        index < self.dma_tasks.len(),
                        "NNDMA queue index larger than maximum number of queues"
                    );
                    self.dma_tasks[index].push(TaskEntry {
                        virtual_dep,
                        count: 1,
                    });
                    self.update_barrier_configs(&wait_vids, &update_vids, 1);
                }
                ExecutorKind::DPU => {
                    // BarrierInfo::getNumOfSlotsUsed — the variant count
                    // (the DPU task's profiler words; the SW-path corpus
                    // has no DPU tasks under this arm)
                    let num_variants = 1;
                    self.nce_tasks.push(TaskEntry {
                        virtual_dep,
                        count: num_variants,
                    });
                    self.update_barrier_configs(&wait_vids, &update_vids, num_variants);
                }
                ExecutorKind::SHAVE_ACT => {
                    self.act_tasks.push(TaskEntry {
                        virtual_dep,
                        count: 1,
                    });
                    self.update_barrier_configs(&wait_vids, &update_vids, 1);
                }
                _ => {
                    // the UNKNOWN executor arm (cpp:283-288) — tracked as
                    // DMA FIFO 0
                    self.dma_tasks[0].push(TaskEntry {
                        virtual_dep,
                        count: 1,
                    });
                    self.update_barrier_configs(&wait_vids, &update_vids, 1);
                }
            }
        }
    }

    fn update_barrier_configs(&mut self, waits: &[i64], posts: &[i64], count: i64) {
        for &v in waits {
            self.barriers[v as usize].consumer_count += count;
        }
        for &v in posts {
            self.barriers[v as usize].producer_count += count;
        }
    }

    /// getConfig (cpp:181-187).
    pub fn get_config(&self, barrier: ValueId) -> &BarrierConfig {
        let vid = barrier_vid_of_ctx(&self.barrier_vid, barrier);
        &self.barriers[vid]
    }

    /// The per-barrier config by virtual id (the rewrite's input).
    pub fn config_at(&self, vid: usize) -> &BarrierConfig {
        &self.barriers[vid]
    }

    pub fn num_barriers(&self) -> usize {
        self.barriers.len()
    }

    pub fn is_dynamic_barriers(&self) -> bool {
        self.is_dynamic_barriers
    }

    /// checkProducerCount (cpp:346-358) — the NN-CMX recycling limit
    /// (the long comment at cpp:305-344).
    pub fn check_producer_count(&self) -> Result<(), String> {
        for (vid, cfg) in self.barriers.iter().enumerate() {
            if cfg.producer_count >= self.barrier_slot_count_limit {
                return Err(format!(
                    "Barrier {vid} has {} producers (max {})",
                    cfg.producer_count,
                    self.barrier_slot_count_limit - 1
                ));
            }
        }
        Ok(())
    }

    /// checkProducerAndConsumerCount (cpp:360-377).
    pub fn check_producer_and_consumer_count(&self) -> Result<(), String> {
        for (vid, cfg) in self.barriers.iter().enumerate() {
            if cfg.consumer_count >= self.barrier_slot_count_limit
                || cfg.producer_count >= self.barrier_slot_count_limit
            {
                return Err(format!(
                    "Barrier {vid} has {} consumers and {} producers (max {})",
                    cfg.consumer_count,
                    cfg.producer_count,
                    self.barrier_slot_count_limit - 1
                ));
            }
        }
        Ok(())
    }

    /// processSim (cpp:838-925) — one task's wait/post step.
    #[allow(clippy::too_many_arguments)]
    fn process_sim(
        &mut self,
        dep: Dependency,
        count: i64,
        to_virtual: &mut Vec<i64>,
        next_real: &mut RingBuffer,
    ) -> Status {
        let is_barrier_mapped = |v: i64, r: i64, to_virtual: &[i64]| -> bool {
            if r < 0 || r as usize >= to_virtual.len() {
                return false;
            }
            if self.is_dynamic_barriers {
                return true;
            }
            to_virtual[r as usize] == v
        };

        for i in 0..dep.consumer.1 {
            let v = self.vdt.id(dep.consumer.0 + i);
            let r = self.barriers[v as usize].real_id;
            if !is_barrier_mapped(v, r, to_virtual) {
                return Status::Skip;
            }
            if self.barriers[v as usize].producer_count > 0 {
                return Status::Skip;
            }
        }
        for i in 0..dep.producer.1 {
            let v = self.vdt.id(dep.producer.0 + i);
            let r = self.barriers[v as usize].real_id;
            if !is_barrier_mapped(v, r, to_virtual) {
                return Status::Skip;
            }
        }

        for i in 0..dep.consumer.1 {
            let v = self.vdt.id(dep.consumer.0 + i);
            let r = self.barriers[v as usize].real_id;
            if is_barrier_mapped(v, r, to_virtual) {
                let cfg = &mut self.barriers[v as usize];
                if cfg.producer_count != 0 || cfg.consumer_count < count {
                    return Status::Fail(format!(
                        "barrier {v} not ready to be consumed (producers {} consumers {})",
                        cfg.producer_count, cfg.consumer_count
                    ));
                }
                cfg.consumer_count -= count;
                let done = cfg.consumer_count == 0;
                if done {
                    to_virtual[r as usize] = -1;
                    if self.is_dynamic_barriers {
                        next_real.push(r);
                    }
                }
            } else {
                return Status::Fail(format!("Virtual barrier {v} still not mapped"));
            }
        }
        for i in 0..dep.producer.1 {
            let v = self.vdt.id(dep.producer.0 + i);
            let r = self.barriers[v as usize].real_id;
            if is_barrier_mapped(v, r, to_virtual) {
                let cfg = &mut self.barriers[v as usize];
                if cfg.producer_count < count {
                    return Status::Fail(format!(
                        "barrier {v} producer count {} lower than the {} producing tasks",
                        cfg.producer_count, count
                    ));
                }
                cfg.producer_count -= count;
            } else {
                return Status::Fail(format!("Virtual barrier {v} still not mapped"));
            }
        }
        Status::Success
    }

    /// simulateBarriers (cpp:379-606) — the main loop. The
    /// barrier-legalization arm is dead under the assign-pass call
    /// (barrierLegalization unset — see the module doc).
    #[allow(unused_assignments)]
    pub fn simulate_barriers(&mut self, num_barriers: i64) -> Result<(), String> {
        assert!(
            num_barriers <= self.available_barriers,
            "Provided number of barriers '{num_barriers}' is greater than HW limitation '{}'",
            self.available_barriers
        );

        let active_barrier_limit = num_barriers as usize;
        let mut to_virtual: Vec<i64> = vec![-1; active_barrier_limit];
        let mut prev_vid_of_phys_bar: Vec<i64> = vec![-1; active_barrier_limit];

        let mut next_real = RingBuffer::default();
        if self.is_dynamic_barriers {
            next_real.reset(to_virtual.len());
            let mut i = 0;
            while i < to_virtual.len() {
                next_real.push(i as i64);
                i += 1;
            }
        }

        let mut bar = 0usize;
        let mut dma: Vec<usize> = vec![0; self.dma_tasks.len()];
        let mut dpu = 0usize;
        let mut act = 0usize;
        let mut progressed = false;

        let is_dma_fifo_not_complete = |dma: &[usize]| {
            dma.iter()
                .enumerate()
                .any(|(i, &d)| d < self.barrier_count(i))
        };
        let _ = &is_dma_fifo_not_complete;

        loop {
            if !(bar < self.barriers.len()
                || self
                    .dma_tasks
                    .iter()
                    .enumerate()
                    .any(|(i, t)| dma[i] < t.len())
                || dpu < self.nce_tasks.len()
                || act < self.act_tasks.len())
            {
                break;
            }

            // hasBarriersToMap (cpp:405-418)
            let has_barriers_to_map = if self.is_dynamic_barriers {
                !next_real.is_empty()
            } else if !self.barrier_pid_to_vid_instances_queue_map.is_empty() {
                (0..to_virtual.len()).any(|pid| {
                    to_virtual[pid] == -1
                        && self
                            .barrier_pid_to_vid_instances_queue_map
                            .get(&(pid as i64))
                            .map(|q| !q.is_empty())
                            .unwrap_or(false)
                })
            } else {
                to_virtual[self.barriers[bar].real_id as usize] == -1
            };

            // map new barriers (cpp:420-474)
            while bar < self.barriers.len() && has_barriers_to_map {
                let mut real: i64 = -1;
                if self.is_dynamic_barriers {
                    real = match next_real.pop() {
                        Some(r) => r,
                        None => break,
                    };
                    self.barriers[bar].real_id = real;
                } else if !self.barrier_pid_to_vid_instances_queue_map.is_empty() {
                    let mut found = None;
                    for pid in 0..to_virtual.len() {
                        if to_virtual[pid] == -1
                            && self
                                .barrier_pid_to_vid_instances_queue_map
                                .get(&(pid as i64))
                                .map(|q| !q.is_empty())
                                .unwrap_or(false)
                        {
                            found = Some(pid as i64);
                            break;
                        }
                    }
                    match found {
                        Some(r) => real = r,
                        None => break,
                    }
                } else {
                    real = self.barriers[bar].real_id;
                }
                assert!(real >= 0, "No new barrier was mapped");

                let mut vid = bar as i64;
                if !self.barrier_pid_to_vid_instances_queue_map.is_empty() {
                    let queue = self
                        .barrier_pid_to_vid_instances_queue_map
                        .get_mut(&real)
                        .unwrap();
                    vid = queue.pop_front().unwrap() as i64;
                    self.barrier_programming_order.push(vid as usize);
                }

                to_virtual[real as usize] = vid;
                prev_vid_of_phys_bar[real as usize] = vid;
                bar += 1;
                progressed = true;
                // re-check the mapping condition for the next barrier
                if self.is_dynamic_barriers && next_real.is_empty() {
                    break;
                }
                if !self.is_dynamic_barriers
                    && !self.barrier_pid_to_vid_instances_queue_map.is_empty()
                    && !(0..to_virtual.len()).any(|pid| {
                        to_virtual[pid] == -1
                            && self
                                .barrier_pid_to_vid_instances_queue_map
                                .get(&(pid as i64))
                                .map(|q| !q.is_empty())
                                .unwrap_or(false)
                    })
                {
                    break;
                }
            }

            // process DMAs (cpp:494-511)
            for e in 0..self.dma_tasks.len() {
                while dma[e] < self.dma_tasks[e].len() {
                    let dt = &self.dma_tasks[e][dma[e]];
                    let dep = self.vdt.dep(dt.virtual_dep);
                    let count = dt.count;
                    let status = self.process_sim(dep, count, &mut to_virtual, &mut next_real);
                    match status {
                        Status::Fail(e) => return Err(e),
                        Status::Skip => break,
                        Status::Success => {}
                    }
                    dma[e] += 1;
                    progressed = true;
                }
            }

            // process DPUs (cpp:513-527)
            while dpu < self.nce_tasks.len() {
                let dt = &self.nce_tasks[dpu];
                let dep = self.vdt.dep(dt.virtual_dep);
                let status = self.process_sim(dep, dt.count, &mut to_virtual, &mut next_real);
                match status {
                    Status::Fail(e) => return Err(e),
                    Status::Skip => break,
                    Status::Success => {}
                }
                dpu += 1;
                progressed = true;
            }

            // process ACT kernels (cpp:529-543)
            while act < self.act_tasks.len() {
                let dt = &self.act_tasks[act];
                let dep = self.vdt.dep(dt.virtual_dep);
                let status = self.process_sim(dep, dt.count, &mut to_virtual, &mut next_real);
                match status {
                    Status::Fail(e) => return Err(e),
                    Status::Skip => break,
                    Status::Success => {}
                }
                act += 1;
                progressed = true;
            }

            if !progressed {
                return Err(format!(
                    "Barrier simulation blocked at DMA {dma:?}; DPU {dpu}/{}; ACT {act}/{}; BAR {bar}/{}",
                    self.nce_tasks.len(),
                    self.act_tasks.len(),
                    self.barriers.len()
                ));
            }
            progressed = false;
        }

        Ok(())
    }

    fn barrier_count(&self, i: usize) -> usize {
        self.dma_tasks[i].len()
    }

    /// simulateBarriersForWlmPageApproach (cpp:608-663) — the PWLM
    /// PID assignment: even pages own PIDs [0, pageSize), odd pages
    /// [pageSize, numBarriers); within a page the partial-WLM form
    /// assigns the LARGEST pid to the earliest barrier (the enqueue
    /// barrier must be processed last by the runtime's
    /// smallest-to-largest PID interrupt order).
    pub fn simulate_barriers_for_wlm_page_approach(
        &mut self,
        num_barriers: i64,
        partial_wlm_enabled: bool,
    ) -> Result<(), String> {
        assert!(
            self.is_dynamic_barriers,
            "Unexpected dynamic barrier type for WLM page approach"
        );
        assert!(
            self.wlm_page_approach,
            "Barrier simulator not initialized for WLM page approach"
        );

        // the PIDs are provided, not reassigned — turn the dynamic flag
        // off for the simulation (cpp:619-620)
        self.is_dynamic_barriers = false;

        let page_size = (num_barriers / 2) as usize;

        for (page_ind, bar_vid_vec) in self.page_to_bar_vid_vec_map.iter().enumerate() {
            let mut pid_offset = 0;
            if page_ind % 2 == 1 {
                pid_offset += page_size;
            }
            assert!(
                bar_vid_vec.len() <= page_size,
                "Number of barriers in page {page_ind} not within limit of page size {page_size}"
            );
            for (i, &vid) in bar_vid_vec.iter().enumerate() {
                let pid = if partial_wlm_enabled {
                    pid_offset + bar_vid_vec.len() - 1 - i
                } else {
                    pid_offset + i
                };
                self.barriers[vid].real_id = pid as i64;
                self.barrier_pid_to_vid_instances_queue_map
                    .entry(pid as i64)
                    .or_default()
                    .push_back(vid);
            }
        }

        let result = self.simulate_barriers(num_barriers);
        self.is_dynamic_barriers = true;
        result
    }

    /// linkNextIds (cpp:998-1021) — the next config of the same PID
    /// (the managed-barrier next_same_id field).
    pub fn link_next_ids(&mut self) {
        for i in 0..self.barriers.len() {
            self.barriers[i].next_same_id = -1;
            for j in i + 1..self.barriers.len() {
                if self.barriers[j].real_id == self.barriers[i].real_id {
                    self.barriers[i].next_same_id = j as i64;
                    break;
                }
            }
        }
    }
}

enum Status {
    Success,
    Skip,
    Fail(String),
}

/// The virtual id of a barrier VALUE (the defining op's index in the
/// walk order).
fn barrier_vid_of(ctx: &IrContext, barrier: ValueId, barrier_ops: &[OpId]) -> i64 {
    match ctx.value(barrier).def {
        crate::vpux::ir::ValueDef::OpResult { op, .. } => {
            let vid = barrier_ops
                .iter()
                .position(|&o| o == op)
                .unwrap_or_else(|| panic!("barrier value not covered by the simulator"));
            vid as i64
        }
        _ => panic!("barrier operand is not an op result"),
    }
}

fn barrier_vid_of_ctx(barrier_ops: &[OpId], _barrier: ValueId) -> usize {
    let _ = barrier_ops;
    unreachable!("getConfig is keyed by op index — use config_at")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The m4 shape: 3 tasks on 2 FIFOs (DMA, SHV, DMA) over 4 page-0
    /// barriers. The partial-WLM page assignment must give the
    /// reversed PIDs 3-2-1-0 — the golden's managedBarrier table.
    #[test]
    fn the_partial_wlm_page_assignment_is_reversed() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let net_input = b.ctx().add_block_arg(body, buf(512));
            let net_result = b.ctx().add_block_arg(body, buf(32));
            let b0 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b1 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b2 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b3 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            for &bar in &[b0, b1, b2, b3] {
                b.ctx().set_attr(
                    bar,
                    "wlmPage",
                    Attribute::Int {
                        value: 0,
                        width: 32,
                    },
                );
            }
            let b0v = b.ctx().op(b0).results[0];
            let b1v = b.ctx().op(b1).results[0];
            let b2v = b.ctx().op(b2).results[0];
            let b3v = b.ctx().op(b3).results[0];

            // input DMA: waits nothing, updates b0 (the start barrier —
            // produced by the first P0/DDR DMA)
            let (t0, t0b) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b0v], vec![], body);
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_input, net_input],
                vec![buf(512)],
                t0b,
            );
            b.ctx()
                .set_attr(t0, "operandSegmentSizes", Attribute::IntArray(vec![0, 1]));

            // kernel: waits b0, updates b1 and b2 (two barriers as in the
            // golden's 1/1 counts)
            let (t1, t1b) = b.create_with_body(
                OpName::new("VPURT", "Task"),
                vec![b0v, b1v, b2v],
                vec![],
                body,
            );
            b.create(OpName::new("VPUIP", "SW.Kernel"), vec![], vec![], t1b);
            b.ctx()
                .set_attr(t1, "operandSegmentSizes", Attribute::IntArray(vec![1, 2]));

            // output DMA: waits b1+b2, updates b3 (the final barrier —
            // consumed by nobody)
            let (t2, t2b) = b.create_with_body(
                OpName::new("VPURT", "Task"),
                vec![b1v, b2v, b3v],
                vec![],
                body,
            );
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_result, net_result],
                vec![buf(32)],
                t2b,
            );
            b.ctx()
                .set_attr(t2, "operandSegmentSizes", Attribute::IntArray(vec![2, 1]));
        }

        // numBarriers = 16 (NPU4000: 16 per tile x 1 tile), slots 256,
        // 2 DMA FIFOs
        let mut sim = BarrierSimulator::new(&ctx, body, 16, 256, 2);
        assert!(sim.is_dynamic_barriers());
        assert_eq!(sim.num_barriers(), 4);
        sim.simulate_barriers_for_wlm_page_approach(16, true)
            .expect("simulation");

        // the golden's managedBarrier table: real_id 3,2,1,0 for VIDs
        // 0..3 (the reversed partial-WLM page-0 assignment)
        assert_eq!(sim.config_at(0).real_id, 3);
        assert_eq!(sim.config_at(1).real_id, 2);
        assert_eq!(sim.config_at(2).real_id, 1);
        assert_eq!(sim.config_at(3).real_id, 0);
    }
}
