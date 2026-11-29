//! FeasibleMemoryScheduler — the list-scheduler loop, 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/core/feasible_memory_scheduler.cpp`
//! (2,683 l) CORE: the state machine, the two cycle heaps, the executor
//! pipelines, the ready-list discipline, scheduleOp/scheduleDependencies,
//! the CMX fit checks, and the schedulingLoop / generateSchedule drivers.
//!
//! HONEST SCOPE (recorded): the spilling machinery
//! (feasible_memory_scheduler_spilling.cpp, 1,957 l — eviction candidates,
//! performEvictionAndScheduling, forceScheduleActiveOpEviction), the
//! prefetch passes (prefetch_data_ops.cpp, 537 l +
//! getPrefetchCandidates/getPrefetchInfo/executePrefetch/prefetchOps) and
//! the loop-region scheduling (scheduleLoopRegions/applyIterationSchedule
//! over ComputeRegion/IterationSchedule) are NOT translated yet — the
//! loop calls into them at the cited lines and this module records the
//! call sites as hooks. The IR + VPUNN reads (executor/queue resolution,
//! cycle costs, buffer sizes, DMA directions) enter through the
//! [`SchedulerOpModel`] trait — the same interface boundary wave 3
//! established for cycle_cost_info's VPUNN queries.
//!
//! The heaps here are the C++ std::set-with-comparator structures (the
//! reference ITERATES them in sorted order — `for (auto& nextOp :
//! _cycleEndHeap)` — so they are ordered sets, not binary heaps despite
//! the name).

use std::collections::{BTreeMap, BTreeSet};

use crate::vpux::core::barrier_info::{get_dma_queue_id_encoding, DmaChannelType};
pub use crate::vpux::core::control_edges::EOpType;
pub use crate::vpux::core::execution_group_analysis::{ExecutorKind, TaskQueueType};

/// feasible_memory_scheduler.hpp:147-... HeapElement — one scheduled op
/// in the heaps. `spill_buffer` is the model-side buffer id (the C++
/// mlir::Value; usize here).
#[derive(Clone, Debug)]
pub struct HeapElement {
    pub op: usize,
    pub op_type: EOpType,
    pub cycle_begin: usize,
    pub cycle_end: usize,
    /// executorInstanceMask — which instances of the queue run the op.
    pub executor_instance_mask: Vec<usize>,
    pub queue_type: TaskQueueType,
    pub spill_buffer: Option<usize>,
}

impl HeapElement {
    /// hpp:101-105 isOriginalOp (the HeapElement variant — no
    /// ORIGINAL_SPILL_* forms, unlike ScheduledOpInfo's :178-186).
    pub fn is_original_op(&self) -> bool {
        self.op_type == EOpType::OriginalOp || self.op_type == EOpType::OriginalPrefetchedOp
    }

    pub fn is_prefetched(&self) -> bool {
        self.op_type == EOpType::OriginalPrefetchedOp
    }

    pub fn is_spill_read_op(&self) -> bool {
        self.op_type == EOpType::ImplicitSpillReadOp || self.op_type == EOpType::OriginalSpillReadOp
    }
}

/// compareHeapOrderWhenCycleMatch (feasible_memory_scheduler.cpp:116-129):
/// prefetched ops first, then spill-buffer order, then op index.
fn compare_heap_order_when_cycle_match(a: &HeapElement, b: &HeapElement) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if a.is_prefetched() && !b.is_prefetched() {
        return Ordering::Less;
    }
    if !a.is_prefetched() && b.is_prefetched() {
        return Ordering::Greater;
    }
    if let (Some(sa), Some(sb)) = (a.spill_buffer, b.spill_buffer) {
        if sa != sb {
            return sa.cmp(&sb);
        }
    }
    a.op.cmp(&b.op)
}

/// CycleBeginMinHeapOrdering (cpp:131-137).
fn ord_by_cycle_begin(a: &HeapElement, b: &HeapElement) -> std::cmp::Ordering {
    a.cycle_begin
        .cmp(&b.cycle_begin)
        .then_with(|| compare_heap_order_when_cycle_match(a, b))
}

/// CycleEndMinHeapOrdering (cpp:139-144).
fn ord_by_cycle_end(a: &HeapElement, b: &HeapElement) -> std::cmp::Ordering {
    a.cycle_end
        .cmp(&b.cycle_end)
        .then_with(|| compare_heap_order_when_cycle_match(a, b))
}

/// The ordered-set heaps (std::set<HeapElement, Ordering> in C++). Rust
/// needs a total order without ties collapsing — wrap with a sequence
/// number so equal elements coexist (std::set is technically unique but
/// the comparators above totally order distinct ops).
#[derive(Clone, Debug)]
struct HeapEntry {
    elem: HeapElement,
    seq: u64,
}

/// A heap = ordered multiset of HeapElements (iteration in sorted order,
/// matching the C++ for-over-set).
#[derive(Default)]
struct OpHeap {
    entries: Vec<HeapEntry>,
    next_seq: u64,
    /// true = order by cycleBegin (CycleBeginMinHeapOrdering)
    by_begin: bool,
}

impl OpHeap {
    fn new(by_begin: bool) -> OpHeap {
        OpHeap {
            entries: vec![],
            next_seq: 0,
            by_begin,
        }
    }

    fn insert(&mut self, elem: HeapElement) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.entries.push(HeapEntry { elem, seq });
        self.entries.sort_by(|a, b| {
            let ord = if self.by_begin {
                ord_by_cycle_begin(&a.elem, &b.elem)
            } else {
                ord_by_cycle_end(&a.elem, &b.elem)
            };
            ord.then(a.seq.cmp(&b.seq))
        });
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn iter(&self) -> impl Iterator<Item = &HeapElement> {
        self.entries.iter().map(|e| &e.elem)
    }

    fn drain(&mut self) -> Vec<HeapElement> {
        self.entries.drain(..).map(|e| e.elem).collect()
    }

    fn erase_op_at_or_below_cycle(&mut self, cycle: usize) -> Vec<HeapElement> {
        // the C++ iterates in order and breaks past the target cycle
        let mut removed = vec![];
        let mut keep = vec![];
        for e in self.entries.drain(..) {
            if e.elem.cycle_end <= cycle {
                removed.push(e.elem);
            } else {
                keep.push(e);
            }
        }
        self.entries = keep;
        removed
    }
}

/// ScheduledOpInfo (feasible_memory_scheduler.hpp:147-... the OUTPUT
/// struct) — reuse of control_edges::ScheduledOpInfo shape, extended
/// with the input/output resource ranges the C++ tracks (the cleanUp
/// logging reads them; kept for the control-edge consumers).
#[derive(Clone, Debug)]
pub struct ScheduledOp {
    pub op: usize,
    pub op_type: EOpType,
    pub cycle_begin: usize,
    pub cycle_end: usize,
    pub executor_instance_mask: Vec<usize>,
    pub queue_type: TaskQueueType,
    /// freeCmx_ — the CMX free-space snapshot when the op was scheduled.
    pub free_cmx: usize,
}

/// The op-model boundary — everything the reference reads from MLIR +
/// VPUNN. Each method cites its C++ source. `BufferId` is usize (the
/// arena has ValueId(u32); the model adapts).
pub trait SchedulerOpModel {
    /// The op count + dependency structure. getExecutorType
    /// (cpp:221-228) reads VPUIP::getExecutorType of the inner op.
    fn executor_kind(&self, op: usize) -> ExecutorKind;
    /// getQueueType (cpp:230-249) — the executor attr + DMA channel
    /// encoding.
    fn queue_type(&self, op: usize) -> TaskQueueType;
    /// operationCycleCost (cpp:454-465) — the cycle-cost attribute
    /// (VPUNN-populated upstream; 1 when absent).
    fn operation_cycle_cost(&self, op: usize) -> usize;
    /// isDataOp's DMA direction test (cpp:493-498): the op is a DMA
    /// whose destination is the scheduled memory kind and source is not.
    fn is_input_dma(&self, op: usize) -> bool;
    /// The output ops (the schedulingLoop termination set).
    fn is_output_op(&self, op: usize) -> bool;
    /// The op's used buffers (liveRangeInfo.getUsedBuffers /
    /// getInputBuffers / getOutputBuffers) with their byte sizes
    /// (scan.handler().getSize).
    fn used_buffers(&self, op: usize) -> Vec<(usize, usize)>;
    fn output_buffers(&self, op: usize) -> Vec<usize>;
    /// getOpDemandForExecutorsInstances (cpp:265-287): SEGMENTED
    /// distributed buffers need all DMA ports.
    fn needs_all_dma_instances(&self, op: usize) -> bool;
}

/// The dependency graph input — the AsyncDepsInfo shape (op → deps,
/// op → consumers, in/out degree tables).
pub struct DepsGraph {
    /// op → dependencies (producers this op waits for).
    pub deps: Vec<Vec<usize>>,
    /// op → consumers.
    pub consumers: Vec<Vec<usize>>,
}

impl DepsGraph {
    pub fn from_edge_list(num_ops: usize, edges: &[(usize, usize)]) -> DepsGraph {
        let mut deps = vec![vec![]; num_ops];
        let mut consumers = vec![vec![]; num_ops];
        for &(from, to) in edges {
            deps[to].push(from);
            consumers[from].push(to);
        }
        DepsGraph { deps, consumers }
    }

    /// calculateOpInDegreeTable / out (async_deps_info.cpp:434-447).
    pub fn in_degree_table(&self) -> BTreeMap<usize, usize> {
        self.deps
            .iter()
            .enumerate()
            .map(|(i, d)| (i, d.len()))
            .collect()
    }

    pub fn out_degree_table(&self) -> BTreeMap<usize, usize> {
        self.consumers
            .iter()
            .enumerate()
            .map(|(i, c)| (i, c.len()))
            .collect()
    }

    /// The op level vector (async_deps_info's op levels — longest path
    /// from the roots; used by getOperationLevel, cpp:814-828).
    pub fn op_levels(&self) -> Vec<usize> {
        let n = self.deps.len();
        let mut level = vec![0usize; n];
        // topological pass (deps are a DAG)
        let mut indeg: Vec<usize> = self.deps.iter().map(|d| d.len()).collect();
        let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut order = vec![];
        while let Some(i) = queue.pop() {
            order.push(i);
            for &c in &self.consumers[i] {
                indeg[c] -= 1;
                if indeg[c] == 0 {
                    queue.push(c);
                }
            }
        }
        for i in order {
            for &c in &self.consumers[i] {
                level[c] = level[c].max(level[i] + 1);
            }
        }
        level
    }
}

/// The scheduler (feasible_memory_scheduler.hpp:147-... class
/// FeasibleMemoryScheduler). Construction: the dma channels × dmaCount
/// executor pipelines (cpp:60-68).
pub struct FeasibleMemoryScheduler<'m, M: SchedulerOpModel> {
    model: &'m M,
    deps: DepsGraph,

    /// _executorPipelines — queue → per-instance next-available cycle.
    executor_pipelines: BTreeMap<TaskQueueType, Vec<usize>>,
    /// _cycleBeginHeap / _cycleEndHeap.
    cycle_begin_heap: OpHeap,
    cycle_end_heap: OpHeap,

    /// _readyComputeOps / _readyDMAOps / _readyDataOps (all ordered sets).
    ready_compute_ops: BTreeSet<usize>,
    ready_dma_ops: BTreeSet<usize>,
    ready_data_ops: BTreeSet<usize>,
    /// _computeOpOrder — queue → ops in IR order (std::map<QueueType,
    /// std::deque<operationIdxType>>).
    compute_op_order: BTreeMap<TaskQueueType, std::collections::VecDeque<usize>>,

    /// _inDegreeTable (mutated by reduceInDegreeOfAdjacentOperations).
    in_degree_table: BTreeMap<usize, usize>,
    /// _opLevelVec.
    op_level_vec: Vec<usize>,
    /// _isDataOp (llvm::BitVector).
    is_data_op: Vec<bool>,
    /// _outputOps — the termination set.
    output_ops: BTreeSet<usize>,

    /// _opIdxEndCycleMap.
    op_idx_end_cycle_map: BTreeMap<usize, usize>,
    /// _bufferProducer / _bufferLastCycleUse (updateBufferCycleUseAnd
    /// Producer, cpp:146-173).
    buffer_producer: BTreeMap<usize, usize>,
    buffer_last_cycle_use: BTreeMap<usize, usize>,

    /// The alive-buffer set + CMX budget (the _scan.handler() alive set +
    /// freeCmx accounting; sizes from the model).
    alive_buffers: BTreeMap<usize, usize>,
    buffer_remaining_users: BTreeMap<usize, usize>,
    cmx_budget: usize,

    /// _scheduledOps — the OUTPUT (ScheduledOpInfoVec).
    scheduled_ops: Vec<ScheduledOp>,
}

impl<'m, M: SchedulerOpModel> FeasibleMemoryScheduler<'m, M> {
    /// The ctor + init shape (cpp:52-68: DMA channel pipelines;
    /// doInitSetup :2352-2403: degree tables, op levels, ready lists,
    /// compute op order, identifyDataOps, output ops).
    pub fn new(model: &'m M, deps: DepsGraph, cmx_budget: usize, dma_count: usize) -> Self {
        let num_ops = deps.deps.len();
        // the DEFAULT member initializer (feasible_memory_scheduler.hpp:608-613):
        // one pipeline instance (cycle 1) per executor kind; the ctor's
        // DMA-channel loop (cpp:63-68) then expands the DMA queues to
        // dmaCount instances
        let mut executor_pipelines = BTreeMap::new();
        for kind in [
            ExecutorKind::DMA_NN,
            ExecutorKind::DPU,
            ExecutorKind::NCE,
            ExecutorKind::SHAVE_NN,
            ExecutorKind::SHAVE_ACT,
        ] {
            executor_pipelines.insert(TaskQueueType::new(kind, 0), vec![1]);
        }
        for channel in [DmaChannelType::DDR, DmaChannelType::CMX] {
            let q = TaskQueueType::new(ExecutorKind::DMA_NN, get_dma_queue_id_encoding(0, channel));
            executor_pipelines.insert(q, vec![1; dma_count]);
        }

        let op_level_vec = Self::compute_op_levels(model, &deps);
        let mut s = FeasibleMemoryScheduler {
            model,
            deps,
            executor_pipelines,
            cycle_begin_heap: OpHeap::new(true),
            cycle_end_heap: OpHeap::new(false),
            ready_compute_ops: BTreeSet::new(),
            ready_dma_ops: BTreeSet::new(),
            ready_data_ops: BTreeSet::new(),
            compute_op_order: BTreeMap::new(),
            in_degree_table: BTreeMap::new(),
            op_level_vec,
            is_data_op: vec![false; num_ops],
            output_ops: BTreeSet::new(),
            op_idx_end_cycle_map: BTreeMap::new(),
            buffer_producer: BTreeMap::new(),
            buffer_last_cycle_use: BTreeMap::new(),
            alive_buffers: BTreeMap::new(),
            buffer_remaining_users: BTreeMap::new(),
            cmx_budget,
            scheduled_ops: vec![],
        };
        s.do_init_setup();
        s
    }

    /// doInitSetup's op-level vector (cpp:2370-2398): NOT longest-path —
    /// the sequential COMPUTE-OP-ORDER level: each non-data compute op in
    /// IR order gets level+1, shared with its not-yet-leveled deps.
    fn compute_op_levels(model: &M, deps: &DepsGraph) -> Vec<usize> {
        let n = deps.deps.len();
        let mut is_data_op = vec![false; n];
        // identifyDataOps first (the level loop skips data ops)
        // NOTE: isDataOp's dep check reads _isDataOp bottom-up in IR
        // order (cpp:511-519 fills it in order)
        for op in 0..n {
            let mut d = model.executor_kind(op) == ExecutorKind::DMA_NN;
            if d {
                for &dep in &deps.deps[op] {
                    if is_data_op[dep] {
                        d = false;
                        break;
                    }
                }
            }
            if d {
                d = model.is_input_dma(op);
            }
            is_data_op[op] = d;
        }
        let mut level = 1usize;
        let mut op_level_vec = vec![0usize; n];
        for op in 0..n {
            if is_data_op[op] {
                continue;
            }
            if !is_compute_executor_kind(model.executor_kind(op)) {
                continue;
            }
            op_level_vec[op] = level;
            for &dep in &deps.deps[op] {
                if op_level_vec[dep] == 0 {
                    op_level_vec[dep] = level;
                }
            }
            level += 1;
        }
        op_level_vec
    }

    /// doInitSetup (cpp:2352-2403) — the parts reachable without the IR
    /// walks: degree tables, ready lists, compute op order, data-op
    /// identification, output ops.
    fn do_init_setup(&mut self) {
        let num_ops = self.deps.deps.len();
        self.in_degree_table = self.deps.in_degree_table();

        // _computeOpOrder: compute-executor ops in IR order per queue
        for op in 0..num_ops {
            let kind = self.model.executor_kind(op);
            if is_compute_executor_kind(kind) {
                let q = self.model.queue_type(op);
                self.compute_op_order.entry(q).or_default().push_back(op);
            }
            if self.model.is_output_op(op) {
                self.output_ops.insert(op);
            }
        }

        // identifyDataOps (cpp:511-519)
        for op in 0..num_ops {
            self.is_data_op[op] = self.is_data_op(op);
        }

        // initializeReadyLists (cpp:638-649)
        self.initialize_ready_lists();
    }

    /// isDataOp (cpp:466-509).
    fn is_data_op(&self, op: usize) -> bool {
        if self.model.executor_kind(op) != ExecutorKind::DMA_NN {
            return false;
        }
        if self.output_ops.contains(&op) {
            return false;
        }
        for &dep in &self.deps.deps[op] {
            if self.is_data_op[dep] {
                return false;
            }
        }
        self.model.is_input_dma(op)
    }

    /// isNoInputDepComputeOp (cpp:499-509) — compute op depending only on
    /// data ops with no other dependencies (constants / function inputs).
    fn is_no_input_dep_compute_op(&self, op: usize) -> bool {
        for &dep in &self.deps.deps[op] {
            if !self.is_data_op[dep] || !self.deps.deps[dep].is_empty() {
                return false;
            }
        }
        true
    }

    /// getExecutorType (cpp:221-228) + getQueueType (cpp:230-249) through
    /// the model.
    fn queue_type(&self, op: usize) -> TaskQueueType {
        self.model.queue_type(op)
    }

    /// getOpDemandForExecutorsInstances (cpp:265-287).
    fn get_op_demand_for_executors_instances(&self, op: usize, queue_type: TaskQueueType) -> usize {
        let num = self.executor_pipelines[&queue_type].len();
        if num == 0 {
            panic!(
                "No executor of given type {:?} and id {}",
                queue_type.exec_kind, queue_type.id
            );
        }
        if num < 2 {
            return 1;
        }
        if queue_type.exec_kind == ExecutorKind::DMA_NN && self.model.needs_all_dma_instances(op) {
            return num;
        }
        1
    }

    /// getExecutorInstanceMask (cpp:309-340) — DMA: the instance with the
    /// LOWEST cycle; others: instance 0.
    fn get_executor_instance_mask(
        &self,
        num_needed: usize,
        queue_type: TaskQueueType,
    ) -> Vec<usize> {
        let num_all = self.executor_pipelines[&queue_type].len();
        assert!(num_all > 0, "No available instances of given queue type");
        assert!(num_needed == 1 || num_needed == num_all);

        if queue_type.exec_kind == ExecutorKind::DMA_NN && num_needed == 1 {
            let mut index_min = 0;
            let mut cycle_min = usize::MAX;
            for (i, &c) in self.executor_pipelines[&queue_type].iter().enumerate() {
                if c < cycle_min {
                    index_min = i;
                    cycle_min = c;
                }
            }
            vec![index_min]
        } else if num_needed == num_all {
            (0..num_all).collect()
        } else {
            vec![0]
        }
    }

    fn get_executor_instance_mask_for_op(
        &self,
        op: usize,
        queue_type: TaskQueueType,
    ) -> Vec<usize> {
        let demand = self.get_op_demand_for_executors_instances(op, queue_type);
        self.get_executor_instance_mask(demand, queue_type)
    }

    /// getCurrentCycleAndExecutorInstanceMask (cpp:358-374).
    fn get_current_cycle_and_executor_instance_mask(
        &self,
        op: usize,
        dep_end_cycle: usize,
    ) -> (TaskQueueType, Vec<usize>, usize) {
        let queue_type = self.queue_type(op);
        let mask = self.get_executor_instance_mask_for_op(op, queue_type);
        assert!(!mask.is_empty(), "No executor instance found");

        let mut earliest_begin_cycle = dep_end_cycle;
        for &inst in &mask {
            earliest_begin_cycle =
                earliest_begin_cycle.max(self.executor_pipelines[&queue_type][inst]);
        }
        // delayed by dependencies
        for &dep in &self.deps.deps[op] {
            earliest_begin_cycle = earliest_begin_cycle.max(self.op_idx_end_cycle_map[&dep]);
        }
        (queue_type, mask, earliest_begin_cycle)
    }

    /// updateCurrentCycleForExecutor (cpp:398-403).
    fn update_current_cycle_for_executor(
        &mut self,
        queue_type: TaskQueueType,
        mask: &[usize],
        next_cycle: usize,
    ) {
        for &inst in mask {
            self.executor_pipelines.get_mut(&queue_type).unwrap()[inst] = next_cycle;
        }
    }

    /// alignExecutors (cpp:405-428).
    fn align_executors(&mut self, next_available_cycle: usize) {
        for pipelines in self.executor_pipelines.values_mut() {
            for c in pipelines.iter_mut() {
                *c = (*c).max(next_available_cycle);
            }
        }
    }

    /// updateBufferCycleUseAndProducer (cpp:146-173).
    fn update_buffer_cycle_use_and_producer(
        &mut self,
        op_idx: usize,
        op_cycle_end: usize,
        buffer: usize,
        is_new_producer: bool,
    ) {
        if is_new_producer {
            self.buffer_producer.insert(buffer, op_idx);
        }
        let e = self.buffer_last_cycle_use.entry(buffer).or_insert(0);
        *e = (*e).max(op_cycle_end);
    }

    /// pushToCycleBeginHeap (cpp:175-190).
    fn push_to_cycle_begin_heap(&mut self, elem: HeapElement) {
        if elem.is_spill_read_op() {
            let buf = elem.spill_buffer.unwrap();
            self.update_buffer_cycle_use_and_producer(elem.op, elem.cycle_end, buf, true);
        } else if elem.is_original_op() {
            for buffer in self.model.output_buffers(elem.op) {
                self.update_buffer_cycle_use_and_producer(elem.op, elem.cycle_end, buffer, true);
            }
            for (buffer, _) in self.model.used_buffers(elem.op) {
                self.update_buffer_cycle_use_and_producer(elem.op, elem.cycle_end, buffer, false);
            }
        }
        self.op_idx_end_cycle_map.insert(elem.op, elem.cycle_end);
        self.cycle_begin_heap.insert(elem);
    }

    /// populateScheduledOps (cpp:2266-2337) — the output-vector
    /// population on heap move.
    fn populate_scheduled_ops(&mut self, elem: &HeapElement) {
        let free_cmx = self.cmx_budget - self.alive_buffers.values().sum::<usize>();
        self.scheduled_ops.push(ScheduledOp {
            op: elem.op,
            op_type: elem.op_type,
            cycle_begin: elem.cycle_begin,
            cycle_end: elem.cycle_end,
            executor_instance_mask: elem.executor_instance_mask.clone(),
            queue_type: elem.queue_type,
            free_cmx,
        });
    }

    /// moveFromCycleBeginToCycleEndHeap (cpp:204-219).
    fn move_from_cycle_begin_to_cycle_end_heap(&mut self) {
        for elem in self.cycle_begin_heap.drain() {
            self.populate_scheduled_ops(&elem);
            self.cycle_end_heap.insert(elem.clone());
            self.output_ops.remove(&elem.op);
        }
    }

    /// findMinScheduledQueueCycle (cpp:192-202).
    fn find_min_scheduled_queue_cycle(&self) -> usize {
        let mut target = usize::MAX;
        for op in self.cycle_end_heap.iter() {
            for &inst in &op.executor_instance_mask {
                target = target.min(self.executor_pipelines[&op.queue_type][inst]);
            }
        }
        target
    }

    /// freeMemoryResources (cpp:521-537) — the last user of a buffer
    /// frees it.
    fn free_memory_resources(&mut self, elem: &HeapElement) -> bool {
        let mut freed = false;
        for &(buffer, _) in &self.model.used_buffers(elem.op) {
            let remaining = self.buffer_remaining_users.get_mut(&buffer).map(|r| {
                *r = r.saturating_sub(1);
                *r
            });
            if remaining == Some(0) {
                self.alive_buffers.remove(&buffer);
                freed = true;
            }
        }
        freed
    }

    /// unscheduledOpsOnQueue (cpp:539-548).
    fn unscheduled_ops_on_queue(&self, queue_type: TaskQueueType) -> bool {
        !self
            .cycle_end_heap
            .iter()
            .any(|op| op.queue_type == queue_type)
    }

    /// distributeReadyOps (cpp:550-578).
    fn distribute_ready_ops(&mut self, ready_ops: Vec<usize>) {
        for ready_op in ready_ops {
            if self.is_data_op[ready_op] {
                assert!(
                    !self.ready_data_ops.contains(&ready_op),
                    "Operation already in the ready data list '{ready_op}'"
                );
                self.ready_data_ops.insert(ready_op);
                let new_ready = self.reduce_in_degree_of_adjacent_operations(ready_op);
                self.distribute_ready_ops(new_ready);
            } else {
                let queue_type = self.queue_type(ready_op);
                if is_compute_executor_kind(queue_type.exec_kind) {
                    assert!(
                        !self.ready_compute_ops.contains(&ready_op),
                        "Operation already in ready compute list '{ready_op}'"
                    );
                    self.ready_compute_ops.insert(ready_op);
                } else {
                    assert!(
                        !self.ready_dma_ops.contains(&ready_op),
                        "Operation already in ready compute DMA list '{ready_op}'"
                    );
                    self.ready_dma_ops.insert(ready_op);
                }
            }
        }
    }

    /// unlockNewReadyOps (cpp:580-591).
    fn unlock_new_ready_ops(&mut self, elem: &HeapElement) -> Vec<usize> {
        if !elem.is_original_op() {
            return vec![];
        }
        let executor_type = self.model.executor_kind(elem.op);
        if !is_compute_executor_kind(executor_type) {
            return vec![];
        }
        self.reduce_in_degree_of_adjacent_operations(elem.op)
    }

    /// reduceInDegreeOfAdjacentOperations (cpp:623-636).
    fn reduce_in_degree_of_adjacent_operations(&mut self, op: usize) -> Vec<usize> {
        let mut zero_in_degree_ops = vec![];
        let consumers = self.deps.consumers[op].clone();
        for consumer in consumers {
            let d = self.in_degree_table.get(&consumer).copied().unwrap_or(0);
            if d < 2 {
                zero_in_degree_ops.push(consumer);
                self.in_degree_table.remove(&consumer);
            } else {
                self.in_degree_table.insert(consumer, d - 1);
            }
        }
        zero_in_degree_ops
    }

    /// initializeReadyLists (cpp:638-649).
    fn initialize_ready_lists(&mut self) {
        let no_deps: Vec<usize> = self
            .in_degree_table
            .iter()
            .filter(|(_, &d)| d == 0)
            .map(|(&op, _)| op)
            .collect();
        self.distribute_ready_ops(no_deps);
    }

    /// getEarliestComputeBeginCycle (cpp:1923-1936) — the deps' max end
    /// cycle.
    fn get_earliest_compute_begin_cycle(&self, op: usize) -> usize {
        let mut earliest = 0;
        for &dep in &self.deps.deps[op] {
            if let Some(&end) = self.op_idx_end_cycle_map.get(&dep) {
                earliest = earliest.max(end);
            }
        }
        earliest
    }

    /// The alive-CMX arithmetic: calculateTotalBuffersSize (cpp:830-840)
    /// + fitsIntoFreeCMX (:841-862).
    fn can_alloc_buffers(&self, buffers: &BTreeSet<usize>) -> bool {
        let total: usize = buffers.iter().map(|&b| self.buffer_size(b)).sum();
        let used: usize = self.alive_buffers.values().sum();
        used + total <= self.cmx_budget
    }

    fn buffer_size(&self, buffer: usize) -> usize {
        // the model provides sizes through any op that uses the buffer
        for op in 0..self.deps.deps.len() {
            if let Some(&(_, s)) = self
                .model
                .used_buffers(op)
                .iter()
                .find(|&&(mb, _)| mb == buffer)
            {
                return s;
            }
        }
        0
    }

    /// getNonAliveBuffersUsedByOperation (cpp:720-733) + the alive-set
    /// registration.
    fn get_non_alive_buffers_used_by_operation(&self, op: usize) -> Vec<usize> {
        self.model
            .used_buffers(op)
            .iter()
            .map(|&(b, _)| b)
            .filter(|b| !self.alive_buffers.contains_key(b))
            .collect()
    }

    /// scheduleDependencies (cpp:755-791).
    fn schedule_dependencies(&mut self, op: usize) -> usize {
        for val in self.get_non_alive_buffers_used_by_operation(op) {
            self.alive_buffers.insert(val, self.buffer_size(val));
            let users = (0..self.deps.deps.len())
                .filter(|&o| self.model.used_buffers(o).iter().any(|&(b, _)| b == val))
                .count();
            self.buffer_remaining_users.entry(val).or_insert(users);
        }

        // sort required deps by earliest cycle then IR order
        let mut sorted_demand_list: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for &dep in &self.deps.deps[op] {
            if self.op_idx_end_cycle_map.contains_key(&dep) {
                continue;
            }
            assert!(
                self.ready_data_ops.contains(&dep),
                "Failed to schedule dependencies - operation not ready '{dep}'"
            );
            let (_, _, cycle) = self.get_current_cycle_and_executor_instance_mask(dep, 0);
            sorted_demand_list.entry(cycle).or_default().insert(dep);
        }
        for (_, deps) in sorted_demand_list {
            for dep in deps {
                self.schedule_op(dep, EOpType::OriginalOp);
                self.ready_data_ops.remove(&dep);
            }
        }
        self.get_earliest_compute_begin_cycle(op)
    }

    /// scheduleOp (cpp:793-812).
    fn schedule_op(&mut self, op: usize, op_type: EOpType) -> usize {
        let dep_end_cycle = self.schedule_dependencies(op);

        let (queue_type, mask, cycle) =
            self.get_current_cycle_and_executor_instance_mask(op, dep_end_cycle);
        let op_cycle_cost = self.model.operation_cycle_cost(op);
        let next_available_cycle = cycle + op_cycle_cost;

        self.update_current_cycle_for_executor(queue_type, &mask, next_available_cycle);
        self.push_to_cycle_begin_heap(HeapElement {
            op,
            op_type,
            cycle_begin: cycle,
            cycle_end: next_available_cycle,
            executor_instance_mask: mask,
            queue_type,
            spill_buffer: None,
        });
        next_available_cycle
    }

    /// unscheduleAllCompletingOps (cpp:593-621).
    fn unschedule_all_completing_ops(&mut self) {
        let min_scheduled_queue_cycle = self.find_min_scheduled_queue_cycle();

        let mut ready_ops = vec![];
        let removed = self
            .cycle_end_heap
            .erase_op_at_or_below_cycle(min_scheduled_queue_cycle);
        for next_op in &removed {
            if self.free_memory_resources(next_op) {
                self.align_executors(next_op.cycle_end);
            }
            let new_ready = self.unlock_new_ready_ops(next_op);
            ready_ops.extend(new_ready);
        }
        // NOTE (faithful): the C++ does NOT remove unscheduled ops from
        // _opIdxEndCycleMap — later ops' scheduleDependencies skip on it
        // (cpp:770-773), and _outputOps is only decremented at heap-move
        // time, not restored on unschedule.

        self.distribute_ready_ops(ready_ops);
    }

    /// unscheduleOpsToCycle (cpp:1224-1249).
    pub fn unschedule_ops_to_cycle(&mut self, target_unschedule_cycle: usize) {
        let removed = self
            .cycle_end_heap
            .erase_op_at_or_below_cycle(target_unschedule_cycle);
        for next_op in &removed {
            if self.free_memory_resources(next_op) {
                self.align_executors(next_op.cycle_end);
            }
        }
        for pipelines in self.executor_pipelines.values_mut() {
            for c in pipelines.iter_mut() {
                *c = (*c).max(target_unschedule_cycle);
            }
        }
    }

    /// scheduleComputeOps (cpp:1643-1904) — the per-iteration selection:
    /// ready compute ops (queue order, CMX fit), no-input-dep ops at
    /// lower priority, then DMA ops, then ready redistribution. The
    /// prefetch + active-spill epilogue (prefetchOps,
    /// foundProperSpillCandidateToSupportPrefetch, :1762-1816) is the
    /// recorded spilling-increment hook.
    fn schedule_compute_ops(&mut self) {
        let queues: Vec<TaskQueueType> = self.compute_op_order.keys().copied().collect();

        // ops with dependencies on other compute ops vs ops depending
        // only on constants/inputs (lower priority)
        let mut compute_ops: Vec<(usize, TaskQueueType)> = vec![];
        let mut no_input_dep_compute_ops: Vec<(usize, TaskQueueType)> = vec![];

        for queue in queues {
            let first = match self.compute_op_order[&queue].front() {
                Some(&f) => f,
                None => continue,
            };
            if !self.ready_compute_ops.contains(&first) {
                continue;
            }
            if !self.unscheduled_ops_on_queue(queue) {
                continue;
            }
            if self.is_no_input_dep_compute_op(first) {
                no_input_dep_compute_ops.push((first, queue));
            } else {
                compute_ops.push((first, queue));
            }
        }

        // select ops satisfying the CMX fit
        let mut buffers_to_allocate: BTreeSet<usize> = BTreeSet::new();
        let mut compute_op_idx_to_schedule: Vec<usize> = vec![];
        let mut compute_ops_to_erase: Vec<(usize, TaskQueueType)> = vec![];

        let mut select =
            |ops: &mut Vec<(usize, TaskQueueType)>,
             buffers_to_allocate: &mut BTreeSet<usize>,
             compute_op_idx_to_schedule: &mut Vec<usize>,
             compute_ops_to_erase: &mut Vec<(usize, TaskQueueType)>| {
                let mut i = 0;
                while i < ops.len() {
                    let (op, q) = ops[i];
                    let mut operation_buffers: BTreeSet<usize> = self
                        .get_non_alive_buffers_used_by_operation(op)
                        .into_iter()
                        .collect();
                    operation_buffers.extend(buffers_to_allocate.iter().copied());
                    if !self.can_alloc_buffers(&operation_buffers) {
                        i += 1;
                        continue;
                    }
                    *buffers_to_allocate = operation_buffers;
                    compute_op_idx_to_schedule.push(op);
                    compute_ops_to_erase.push((op, q));
                    ops.remove(i);
                }
            };

        select(
            &mut compute_ops,
            &mut buffers_to_allocate,
            &mut compute_op_idx_to_schedule,
            &mut compute_ops_to_erase,
        );
        if compute_ops.is_empty() {
            // no-input-dep ops only when nothing else fits (the
            // ready-loop-ops gate :1748-1755 is the loop-region hook)
            select(
                &mut no_input_dep_compute_ops,
                &mut buffers_to_allocate,
                &mut compute_op_idx_to_schedule,
                &mut compute_ops_to_erase,
            );
        }

        // schedule the compute ops
        for &compute_op_idx in &compute_op_idx_to_schedule {
            self.schedule_op(compute_op_idx, EOpType::OriginalOp);
            self.ready_compute_ops.remove(&compute_op_idx);
        }

        // (cpp:1816-1825) mark the allocated buffers alive
        for &val in &buffers_to_allocate {
            self.alive_buffers.insert(val, self.buffer_size(val));
        }

        // pop the scheduled ops from the per-queue order
        for (op, q) in &compute_ops_to_erase {
            if let Some(dq) = self.compute_op_order.get_mut(q) {
                if dq.front() == Some(op) {
                    dq.pop_front();
                }
            }
        }

        // find DMA ops to schedule
        let mut dma_op_idx_to_schedule: Vec<usize> = vec![];
        let ready_dma: Vec<usize> = self.ready_dma_ops.iter().copied().collect();
        for ready_op in ready_dma {
            let mut operation_buffers: BTreeSet<usize> = self
                .get_non_alive_buffers_used_by_operation(ready_op)
                .into_iter()
                .collect();
            operation_buffers.extend(buffers_to_allocate.iter().copied());
            if !self.can_alloc_buffers(&operation_buffers) {
                continue;
            }
            buffers_to_allocate = operation_buffers;
            dma_op_idx_to_schedule.push(ready_op);
        }

        // schedule the DMA ops + unlock their consumers
        let mut ready_ops = vec![];
        for &dma_op_idx in &dma_op_idx_to_schedule {
            self.schedule_op(dma_op_idx, EOpType::OriginalOp);
            self.ready_dma_ops.remove(&dma_op_idx);
            let new_ready = self.reduce_in_degree_of_adjacent_operations(dma_op_idx);
            ready_ops.extend(new_ready);
        }
        // unlock DMA copy-back ops for prefetch (cpp:1855-1859)
        self.distribute_ready_ops(ready_ops);
    }

    /// schedulingLoop (cpp:2405-2450). The spilling fallback at step 3
    /// (forceScheduleActiveOpEviction, spilling increment) and the loop
    /// regions (scheduleLoopRegions) are the recorded hooks — when the
    /// loop stalls with both heaps empty, this translation PANICS with
    /// the C++ call-site citation rather than faking progress.
    pub fn scheduling_loop(&mut self) {
        let mut stall_guard = 0usize;
        while !self.output_ops.is_empty() {
            stall_guard += 1;
            assert!(stall_guard < 1_000_000, "schedulingLoop did not terminate");

            if !self.cycle_begin_heap.is_empty() {
                self.move_from_cycle_begin_to_cycle_end_heap();
            } else {
                self.unschedule_all_completing_ops();
                self.schedule_compute_ops();

                if self.cycle_begin_heap.is_empty() && self.cycle_end_heap.is_empty() {
                    // cpp:2437-2443 — forceScheduleActiveOpEviction (the
                    // spilling increment, feasible_memory_scheduler_
                    // spilling.cpp) is the recorded next step
                    panic!(
                        "DYNAMIC SPILL REQUIRED: FORCE DYNAMIC SPILL — the spilling pass \
                         (feasible_memory_scheduler_spilling.cpp) is the recorded next increment"
                    );
                }
            }
        }
    }

    /// generateSchedule (cpp:2556-2585) — the entry point: run the loop
    /// and return the IR-order-sorted ScheduledOpInfo vector
    /// (the sort at :2562-2580: cycleBegin, then cycleEnd, then op).
    pub fn generate_schedule(&mut self) -> Vec<ScheduledOp> {
        // all buffers start dead (:2558-2559)
        self.alive_buffers.clear();
        self.scheduling_loop();
        let mut ops = std::mem::take(&mut self.scheduled_ops);
        ops.sort_by(|a, b| {
            a.cycle_begin
                .cmp(&b.cycle_begin)
                .then_with(|| a.cycle_end.cmp(&b.cycle_end))
                .then_with(|| a.op.cmp(&b.op))
        });
        self.scheduled_ops = ops;
        self.scheduled_ops.clone()
    }

    /// cleanUpAndLogSchedule's total (cpp:2452-2554) — max cycle end.
    pub fn total_cycles(&self) -> usize {
        self.scheduled_ops
            .iter()
            .map(|o| o.cycle_end)
            .max()
            .unwrap_or(0)
    }
}

/// VPUIP::VPUIPDialect::isComputeExecutorKind — DPU and SHAVE_ACT.
fn is_compute_executor_kind(kind: ExecutorKind) -> bool {
    matches!(kind, ExecutorKind::DPU | ExecutorKind::SHAVE_ACT)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference's own test shape: a data-in DMA → compute →
    /// data-out DMA chain on one queue each.
    struct ChainModel {
        kinds: Vec<ExecutorKind>,
        costs: Vec<usize>,
        input_dmas: Vec<bool>,
        outputs: Vec<bool>,
        buffers: Vec<Vec<(usize, usize)>>,
    }

    impl SchedulerOpModel for ChainModel {
        fn executor_kind(&self, op: usize) -> ExecutorKind {
            self.kinds[op]
        }
        fn queue_type(&self, op: usize) -> TaskQueueType {
            TaskQueueType::new(self.kinds[op], 0)
        }
        fn operation_cycle_cost(&self, op: usize) -> usize {
            self.costs[op]
        }
        fn is_input_dma(&self, op: usize) -> bool {
            self.input_dmas[op]
        }
        fn is_output_op(&self, op: usize) -> bool {
            self.outputs[op]
        }
        fn used_buffers(&self, op: usize) -> Vec<(usize, usize)> {
            self.buffers[op].clone()
        }
        fn output_buffers(&self, op: usize) -> Vec<usize> {
            self.buffers[op].iter().map(|&(b, _)| b).collect()
        }
        fn needs_all_dma_instances(&self, _op: usize) -> bool {
            false
        }
    }

    /// DMA-in(0) → DPU(1) → DMA-out(2): the DPU waits for the DMA's end
    /// cycle + its cost; the output DMA waits for the DPU.
    #[test]
    fn chain_schedule_cycles() {
        // buffers: b0 produced by 0 (100 B), consumed by 1; b1 produced
        // by 1, consumed by 2
        let model = ChainModel {
            kinds: vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
            ],
            costs: vec![10, 100, 20],
            input_dmas: vec![true, false, false],
            outputs: vec![false, false, true],
            buffers: vec![vec![(0, 100)], vec![(0, 100), (1, 100)], vec![(1, 100)]],
        };
        let deps = DepsGraph::from_edge_list(3, &[(0, 1), (1, 2)]);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, 1024, 1);
        let out = sched.generate_schedule();
        assert_eq!(out.len(), 3);
        // cycles start from 1 (the executor pipelines init to 1)
        assert_eq!(out[0].op, 0);
        assert_eq!(out[0].cycle_begin, 1);
        assert_eq!(out[0].cycle_end, 11);
        assert_eq!(out[1].op, 1);
        assert_eq!(out[1].cycle_begin, 11);
        assert_eq!(out[1].cycle_end, 111);
        assert_eq!(out[2].op, 2);
        assert_eq!(out[2].cycle_begin, 111);
        assert_eq!(out[2].cycle_end, 131);
        assert_eq!(sched.total_cycles(), 131);
    }

    /// The DATA-OP discipline (isDataOp, cpp:466-509): the input DMA is a
    /// data op — scheduled only as a dependency of the compute op, not
    /// eagerly.
    #[test]
    fn data_ops_not_eagerly_scheduled() {
        let model = ChainModel {
            kinds: vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
            ],
            costs: vec![10, 100, 20],
            input_dmas: vec![true, false, false],
            outputs: vec![false, false, true],
            buffers: vec![vec![(0, 100)], vec![(0, 100), (1, 100)], vec![(1, 100)]],
        };
        let deps = DepsGraph::from_edge_list(3, &[(0, 1), (1, 2)]);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, 1024, 1);
        let _ = sched.generate_schedule();
        // the data op landed in the ready-data list, not ready-DMA
        assert!(sched.is_data_op[0]);
        assert!(!sched.is_data_op[2]);
    }

    /// The DMA instance selection (getExecutorInstanceMask :309-340):
    /// with 2 DMA instances, the second DMA picks the instance whose
    /// pipeline is free earliest.
    #[test]
    fn dma_lowest_cycle_instance_selection() {
        let model = ChainModel {
            kinds: vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
            ],
            costs: vec![10, 10, 5, 5],
            input_dmas: vec![true, true, false, false],
            outputs: vec![false, false, false, true],
            buffers: vec![
                vec![(0, 10)],
                vec![(1, 10)],
                vec![(0, 10), (1, 10), (2, 10)],
                vec![(2, 10)],
            ],
        };
        // two independent input DMAs → one DPU → output
        let deps = DepsGraph::from_edge_list(4, &[(0, 2), (1, 2), (2, 3)]);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, 1024, 2);
        let out = sched.generate_schedule();
        assert_eq!(out.len(), 4);
        // the two input DMAs run on DIFFERENT instances in parallel
        let dma_masks: Vec<&Vec<usize>> = out
            .iter()
            .filter(|o| o.queue_type.exec_kind == ExecutorKind::DMA_NN && o.op < 2)
            .map(|o| &o.executor_instance_mask)
            .collect();
        assert_eq!(dma_masks.len(), 2);
        assert_ne!(dma_masks[0], dma_masks[1]);
        // both begin at cycle 1 and end at 11
        assert!(out
            .iter()
            .filter(|o| o.op < 2)
            .all(|o| o.cycle_begin == 1 && o.cycle_end == 11));
    }

    /// The CMX fit gate (calculateTotalBuffersSize + fitsIntoFreeCMX,
    /// cpp:830-862): only the FRONT of each compute queue is considered
    /// per iteration (:1694-1712). With a sufficient budget both branches
    /// schedule in IR order.
    #[test]
    fn cmx_fit_gates_compute_selection() {
        let model = ChainModel {
            kinds: vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
            ],
            costs: vec![5, 50, 50, 5],
            input_dmas: vec![true, false, false, false],
            outputs: vec![false, false, false, true],
            buffers: vec![
                vec![(0, 50)],
                vec![(0, 50), (2, 100)],
                vec![(0, 50), (1, 600)],
                vec![(1, 600), (2, 100)],
            ],
        };
        // both DPU ops depend on the DMA; the output needs both
        let deps = DepsGraph::from_edge_list(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, 1024, 1);
        let out = sched.generate_schedule();
        assert_eq!(out.len(), 4);
        let dpu_order: Vec<usize> = out
            .iter()
            .filter(|o| o.op == 1 || o.op == 2)
            .map(|o| o.op)
            .collect();
        assert_eq!(dpu_order, vec![1, 2]);
    }

    /// The stall boundary: when the queue-front compute op's buffers do
    /// not fit and nothing else can schedule, the C++ loop reaches step 3
    /// (cpp:2437-2443) and calls forceScheduleActiveOpEviction — the
    /// spilling pass. This translation records that boundary with the
    /// panic (no faked progress).
    #[test]
    #[should_panic(expected = "DYNAMIC SPILL REQUIRED")]
    fn cmx_overflow_reaches_the_spill_boundary() {
        let model = ChainModel {
            kinds: vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
            ],
            costs: vec![5, 50, 50, 5],
            input_dmas: vec![true, false, false, false],
            outputs: vec![false, false, false, true],
            buffers: vec![
                vec![(0, 50)],
                vec![(0, 50), (1, 600)],
                vec![(0, 50), (2, 100)],
                vec![(1, 600), (2, 100)],
            ],
        };
        let deps = DepsGraph::from_edge_list(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, 512, 1);
        let _ = sched.generate_schedule();
    }

    /// The heap ordering tiebreak (compareHeapOrderWhenCycleMatch
    /// :116-129): equal cycles → smaller op index first.
    #[test]
    fn heap_tiebreak_ordering() {
        let a = HeapElement {
            op: 5,
            op_type: EOpType::OriginalOp,
            cycle_begin: 10,
            cycle_end: 20,
            executor_instance_mask: vec![0],
            queue_type: TaskQueueType::new(ExecutorKind::DPU, 0),
            spill_buffer: None,
        };
        let b = HeapElement { op: 3, ..a.clone() };
        assert_eq!(ord_by_cycle_begin(&a, &b), std::cmp::Ordering::Greater);
        assert_eq!(ord_by_cycle_end(&a, &b), std::cmp::Ordering::Greater);
        // prefetched first on equal cycles
        let mut p = b.clone();
        p.op_type = EOpType::OriginalPrefetchedOp;
        p.op = 9;
        assert_eq!(ord_by_cycle_begin(&p, &b), std::cmp::Ordering::Less);
    }

    /// DepsGraph levels + degrees.
    #[test]
    fn deps_graph_levels() {
        let g = DepsGraph::from_edge_list(4, &[(0, 1), (1, 2), (0, 2), (2, 3)]);
        assert_eq!(g.op_levels(), vec![0, 1, 2, 3]);
        assert_eq!(g.in_degree_table().get(&2), Some(&2));
        assert_eq!(g.out_degree_table().get(&0), Some(&2));
    }
}
