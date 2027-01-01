//! FeasibleMemoryScheduler — the list-scheduler loop, 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/core/feasible_memory_scheduler.cpp`
//! (2,683 l) CORE: the state machine, the two cycle heaps, the executor
//! pipelines, the ready-list discipline, scheduleOp/scheduleDependencies,
//! the CMX fit checks over the LinearScan, the per-round allocation
//! (sortUsedBuffers + sortAndAllocateBuffers), liveness-driven
//! freeDeadRanges, and the prefetch arms — and the schedulingLoop /
//! generateSchedule drivers.
//!
//! HONEST SCOPE (updated mile-29): the IN-LOOP spilling machinery is
//! now translated (forceScheduleActiveOpEviction /
//! performEvictionAndScheduling / evictActiveOp /
//! chooseCandidateForEviction with the candidate cache,
//! scheduleSpilledOpBuffer + the scheduleDependencies spilled-read
//! arm, the spill prefetch candidates, and the spill arms of
//! populateScheduledOps — cpp:376-460, 692-771, 1938-2244, 2266-2337,
//! 2405-2450). The spill DMA cycle COST is the VPUNN boundary
//! (getDMACost → libvpu_cost_model, the closed prebuilt library —
//! the model hook defaults to the unit cost). The spilling POST-PASS
//! (feasible_memory_scheduler_spilling.cpp — the schedule
//! optimizers + insertSpillDmaOps) lives in
//! [`crate::vpux::core::feasible_memory_scheduler_spilling`]. The
//! loop-region scheduling (scheduleLoopRegions) remains untranslated
//! (no loop regions on the corpus; the call sites cite it). The IR + VPUNN reads (executor/queue resolution,
//! cycle costs, buffer sizes, DMA directions) enter through the
//! [`SchedulerOpModel`] trait — the same interface boundary wave 3
//! established for cycle_cost_info's VPUNN queries.
//!
//! THE ALLOCATION INTEGRATION (stage30-mnist5): the
//! scheduler owns the `LinearScan<ValueId, LinearScanHandler>` exactly
//! as the C++ does (`_scan`), allocates the round's buffers via
//! sortAndAllocateBuffers (:2629-2664) in sortUsedBuffers order
//! (:651-683), and frees dead ranges on op completion
//! (freeMemoryResources :521-537). The stage29 bulk-sort model is
//! GONE — the round structure is the load-bearing part (the golden
//! mnist's fresh order [conv1-in, conv1-out, conv2-w, fc-w, conv1-w]
//! is round-1's sortUsedBuffers order with the two prefetched weight
//! DMAs joining the round; the reuse offsets come from the per-round
//! best-fit over the freed gaps).
//!
//! The heaps here are the C++ std::set-with-comparator structures (the
//! reference ITERATES them in sorted order — `for (auto& nextOp :
//! _cycleEndHeap)` — so they are ordered sets, not binary heaps despite
//! the name).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::vpux::core::barrier_info::{get_dma_queue_id_encoding, DmaChannelType};
pub use crate::vpux::core::control_edges::EOpType;
pub use crate::vpux::core::execution_group_analysis::{ExecutorKind, TaskQueueType};
use crate::vpux::core::linear_scan::{LinearScan, LinearScanHandler, ScanHandler};
use crate::vpux::core::mem_live_range_info::MemLiveRangeInfo;
// GQA/ZDEC2 RECONCILE (zdec13): env-gated probe-only trace (sched_trace) —
// zero behavior change when ZDEC13_SCHED_TRACE is unset.
use crate::vpux::core::partitioner::{AddressType, Direction};
use crate::vpux::core::sched_trace::strace;
use crate::vpux::ir::{OpId, ValueId};

/// feasible_memory_scheduler.hpp:147-... HeapElement — one scheduled op
/// in the heaps.
#[derive(Clone, Debug)]
pub struct HeapElement {
    pub op: usize,
    pub op_type: EOpType,
    pub cycle_begin: usize,
    pub cycle_end: usize,
    /// executorInstanceMask — which instances of the queue run the op.
    pub executor_instance_mask: Vec<usize>,
    pub queue_type: TaskQueueType,
    pub spill_buffer: Option<ValueId>,
}

impl HeapElement {
    /// hpp:101-105 isOriginalOp.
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

/// compareHeapOrderWhenCycleMatch (cpp:116-129).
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

/// The ordered-set heaps (std::set<HeapElement, Ordering> in C++).
#[derive(Clone, Debug)]
struct HeapEntry {
    elem: HeapElement,
    seq: u64,
}

/// A heap = ordered multiset of HeapElements.
#[derive(Default)]
struct OpHeap {
    entries: Vec<HeapEntry>,
    next_seq: u64,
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

/// feasible_memory_scheduler.hpp:103-110 IntervalInfo — one resource
/// range a scheduled op reads (input) or writes (output). The spill
/// optimizers (feasible_memory_scheduler_spilling.cpp) and the control
/// edges consume these.
#[derive(Clone, Debug, PartialEq)]
pub struct IntervalInfo {
    /// begin_ — the scanned CMX offset.
    pub begin: usize,
    /// end_ — begin + size (one PAST the last byte; the C++ stores the
    /// closed form `begin + size` and consumers subtract 1).
    pub end: usize,
    /// buffer_ — the alias-root buffer the range belongs to.
    pub buffer: ValueId,
}

/// One compute-queue front at the scheduling stop (the
/// "Next operations to schedule" rows, cpp:2213-2216).
#[derive(Clone, Debug)]
pub struct FrontState {
    pub op: usize,
    pub queue: TaskQueueType,
    /// getOpCmxDemand (cpp:864-867) — the front op's buffers-to-allocate
    /// total size, computed only when the front is READY (the walk
    /// assumes every unscheduled dep is a ready data op).
    pub demand: Option<AddressType>,
    /// whether the front op's dependencies are all complete.
    pub ready: bool,
}

/// The no-alive-buffer scheduling stop — the reference's own
/// compilation failure (forceScheduleActiveOpEviction cpp:2210-2240:
/// the free-CMX + queue-fronts + ready-ops report, then VPUX_THROW).
/// The graph presents an op whose CMX demand exceeds the whole memory,
/// so no eviction can unblock it.
#[derive(Clone, Debug)]
pub struct SchedulingDeadlock {
    pub free_cmx: AddressType,
    pub queue_fronts: Vec<FrontState>,
    pub ready_compute: usize,
    pub ready_dma: usize,
    pub ready_data: usize,
}

/// ScheduledOpInfo (the OUTPUT struct) — reuse of
/// control_edges::ScheduledOpInfo shape, extended with freeCmx_.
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
    /// outputResourceInfo_ / inputResourceInfo_ (populateScheduledOps
    /// cpp:2266-2337). Empty on the pre-spill corpus path (the control
    /// edges recompute them from the final scan); populated per the C++
    /// when spill ops appear (the spill arms cpp:2273-2289).
    pub output_resource_info: Vec<IntervalInfo>,
    pub input_resource_info: Vec<IntervalInfo>,
    /// isDataOp_ (cpp:2319 `scheduled.isDataOp_ = _isDataOp[scheduledOp.op_]`)
    /// — the scheduler's OWN classification (identifyDataOps, cpp:511-519,
    /// computed over the pre-linearize deps graph), captured at schedule
    /// time. GQA/ZDEC2 RECONCILE (zdec14): PrefetchDataOps::init()
    /// (prefetch_data_ops.cpp:33-36) reads EXACTLY this bit with no
    /// op-type guard — the old translation recomputed the classification
    /// post-linearize via a driver-side set, which diverged on zdec2's
    /// run-1 op 11 (ORIGINAL_PREFETCHED, the scheduler's one prefetch
    /// candidate: a data op the recompute dropped, mis-sorting it into
    /// the compute list and placing it late in the run-2 reorder).
    pub is_data_op: bool,
}

/// The op-model boundary — everything the reference reads from MLIR +
/// VPUNN. Each method cites its C++ source. `BufferId` is the arena
/// `ValueId` (the C++ mlir::Value).
pub trait SchedulerOpModel {
    /// getExecutorType (cpp:221-228).
    fn executor_kind(&self, op: usize) -> ExecutorKind;
    /// getQueueType (cpp:230-249) — the executor attr + DMA channel
    /// encoding (getDMAQueueIdEncoding of the inner DMA's channel).
    fn queue_type(&self, op: usize) -> TaskQueueType;
    /// operationCycleCost (cpp:454-465).
    fn operation_cycle_cost(&self, op: usize) -> usize;
    /// isDataOp's DMA direction test (cpp:493-498).
    fn is_input_dma(&self, op: usize) -> bool;
    /// The output ops (the schedulingLoop termination set).
    fn is_output_op(&self, op: usize) -> bool;
    /// liveRangeInfo.getUsedBuffers / getInputBuffers /
    /// getOutputBuffers (the alias-resolved CMX buffer roots).
    fn used_buffers(&self, op: usize) -> Vec<ValueId>;
    fn output_buffers(&self, op: usize) -> Vec<ValueId>;
    /// getOpDemandForExecutorsInstances (cpp:265-287): SEGMENTED
    /// distributed buffers need all DMA ports.
    fn needs_all_dma_instances(&self, op: usize) -> bool;
    /// The exec op (async.execute) at an index — the live-range user
    /// key and the IR-reorder handle.
    fn exec_op(&self, op: usize) -> OpId;
    /// isBeforeInBlock over the buffers' DEFINING ops (the
    /// sortUsedBuffers tie-break, cpp:681-682).
    fn buffer_def_pos(&self, buffer: ValueId) -> usize;
    /// The trace label for a buffer (the zdec13 probe; the reference
    /// prints the alloc's SSA form — the driver's model gives the
    /// alloc ordinal + shape).
    fn buffer_label(&self, _buffer: ValueId) -> String {
        format!("{_buffer:?}")
    }
    /// spilledOperationCycleCost (cpp:430-460) — getDMACost over the
    /// spilled buffer. The reference prices this through VPUNN
    /// (libvpu_cost_model, the closed prebuilt library — the SAME
    /// honest boundary CalculateAsyncRegionCycleCost pins). The default
    /// is the unit cost; the LLM-scale driver records the boundary in
    /// its diff ledger.
    fn spill_dma_cycle_cost(&self, _buffer: ValueId, _ddr_to_cmx: bool) -> usize {
        1
    }
    /// evictionPriority's CMX-contactable test (cpp:1963-1968): the
    /// buffer has a ConcatView user.
    fn buffer_has_concat_view_user(&self, _buffer: ValueId) -> bool {
        false
    }
    /// areMultipleDmaPortsNeeded (getBufferDemandForExecutorsInstances
    /// cpp:265-287): SEGMENTED distributed buffers need every DMA port.
    fn buffer_needs_all_dma_instances(&self, _buffer: ValueId) -> bool {
        false
    }
    /// liveRangeInfo.getInputBuffers (populateScheduledOps's input-arm
    /// source, cpp:2315).
    fn input_buffers(&self, op: usize) -> Vec<ValueId>;
    /// The StaticAlloc fixed-offset arm of getAddress
    /// (linear_scan_handler.cpp:80-89) — Some(offset) for
    /// VPUIP.StaticAlloc results, None otherwise (the scanned
    /// valOffsets address is used then).
    fn buffer_fixed_address(&self, _buffer: ValueId) -> Option<u64> {
        None
    }
}

/// feasible_memory_scheduler.hpp:301-317 EvictionCandidate — one alive
/// buffer chosen as a spill target, ordered by EvictionPriority
/// (hpp:319-352).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictionCandidate {
    /// priority_ — the evictionPriority class (0 concat-contactable,
    /// 2 compute-op result, 3 data-op result; cpp:1953-1975).
    pub priority: usize,
    /// earliestConsumerIdx_ — min unscheduled compute consumer
    /// (getEarliestConsumerIdx cpp:1993-2006); higher = evicted first.
    pub earliest_consumer_idx: usize,
    /// size_ — the buffer's scanned size.
    pub size: u64,
    /// bufferWriterIdx_ — the op that produced the buffer.
    pub buffer_writer_idx: usize,
    /// outputIdx_ — which output of the writer this buffer is.
    pub output_idx: usize,
    /// buffer_.
    pub buffer: ValueId,
}

impl EvictionCandidate {
    /// EvictionPriority::operator() (hpp:320-351) — "less" = placed
    /// EARLIER in the std::set = evicted FIRST.
    fn eviction_less(&self, other: &EvictionCandidate) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        // higher eviction priority first
        if self.priority != other.priority {
            return other.priority.cmp(&self.priority);
        }
        // last first consumer
        if self.earliest_consumer_idx != other.earliest_consumer_idx {
            return other.earliest_consumer_idx.cmp(&self.earliest_consumer_idx);
        }
        // smaller size (with the extremely-small-buffer guard: avoid
        // spilling <=512B buffers, they cost more than they free)
        if self.size != other.size {
            const EXTREMELY_SMALL_SIZE_THRESHOLD: u64 = 512;
            if self.size > EXTREMELY_SMALL_SIZE_THRESHOLD
                && other.size <= EXTREMELY_SMALL_SIZE_THRESHOLD
            {
                return Ordering::Less;
            } else if self.size <= EXTREMELY_SMALL_SIZE_THRESHOLD
                && other.size > EXTREMELY_SMALL_SIZE_THRESHOLD
            {
                return Ordering::Greater;
            }
            return self.size.cmp(&other.size);
        }
        // place in IR (later writer first)
        if self.buffer_writer_idx != other.buffer_writer_idx {
            return other.buffer_writer_idx.cmp(&self.buffer_writer_idx);
        }
        // same writer, multiple outputs: later output idx first
        other.output_idx.cmp(&self.output_idx)
    }
}

impl Ord for EvictionCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.eviction_less(other)
    }
}
impl PartialOrd for EvictionCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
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
}

/// hpp:569 — barrierPerCluster.
const BARRIER_PER_CLUSTER: usize = 8;
/// hpp:590 — prefetchingLevelLimit.
const PREFETCHING_LEVEL_LIMIT: usize = 35;

/// The scheduler (feasible_memory_scheduler.hpp:147-... class
/// FeasibleMemoryScheduler). Construction: the dma channels × dmaCount
/// executor pipelines (cpp:60-68).
pub struct FeasibleMemoryScheduler<'m, M: SchedulerOpModel> {
    model: &'m M,
    deps: DepsGraph,
    /// The live-range user counts (the MemLiveRangeInfo the C++ holds by
    /// analysis reference; erase_user drives buffer death).
    live: MemLiveRangeInfo,

    /// _scan — the LinearScan the scheduler allocates through
    /// (feasible_allocation.cpp:667 constructs it, the pass MOVES the
    /// final scan out).
    pub scan: LinearScan<ValueId, LinearScanHandler>,

    /// _executorPipelines — queue → per-instance next-available cycle.
    executor_pipelines: BTreeMap<TaskQueueType, Vec<usize>>,
    /// _cycleBeginHeap / _cycleEndHeap.
    cycle_begin_heap: OpHeap,
    cycle_end_heap: OpHeap,

    /// _readyComputeOps / _readyDMAOps / _readyDataOps (all ordered sets).
    ready_compute_ops: BTreeSet<usize>,
    ready_dma_ops: BTreeSet<usize>,
    ready_data_ops: BTreeSet<usize>,
    /// _computeOpOrder — queue → ops in IR order.
    compute_op_order: BTreeMap<TaskQueueType, std::collections::VecDeque<usize>>,

    /// _inDegreeTable (mutated by reduceInDegreeOfAdjacentOperations).
    in_degree_table: BTreeMap<usize, usize>,
    /// _outDegreeTable (the sortUsedBuffers degree source).
    out_degree_table: Vec<usize>,
    /// _bufferOpIdxMap — buffer → the ops that PRODUCE it
    /// (createBufferAsyncIdxMap, cpp:2246-2265).
    buffer_producer_map: HashMap<ValueId, Vec<usize>>,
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
    buffer_producer: BTreeMap<ValueId, usize>,
    buffer_last_cycle_use: BTreeMap<ValueId, usize>,

    /// _readySpilledOps (evictActiveOp cpp:1942) — spilled buffer →
    /// its writer op (the spill-read candidates).
    ready_spilled_ops: BTreeMap<ValueId, usize>,
    /// _spillBufferMap (cpp:1943) — writer op → its spilled buffers.
    spill_buffer_map: BTreeMap<usize, BTreeSet<ValueId>>,
    /// _evictionCandidatesCache (chooseCandidateForEviction
    /// cpp:2094-2125) — the ordered spill-candidate set, drained on
    /// subsequent spill writes.
    eviction_candidates_cache: BTreeSet<EvictionCandidate>,
    /// _spillBufferCycleCost (spilledOperationCycleCost cpp:434-438).
    spill_buffer_cycle_cost: HashMap<(ValueId, bool), usize>,

    /// _scheduledOps — the OUTPUT (ScheduledOpInfoVec).
    scheduled_ops: Vec<ScheduledOp>,
}

impl<'m, M: SchedulerOpModel> FeasibleMemoryScheduler<'m, M> {
    /// The ctor + init shape (cpp:52-68: DMA channel pipelines;
    /// doInitSetup :2352-2403: degree tables, op levels, ready lists,
    /// compute op order, identifyDataOps, output ops,
    /// createBufferAsyncIdxMap).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'m M,
        deps: DepsGraph,
        live: MemLiveRangeInfo,
        scan: LinearScan<ValueId, LinearScanHandler>,
        out_degree_table: Vec<usize>,
        dma_count: usize,
    ) -> Self {
        let num_ops = deps.deps.len();
        strace("Feasible Memory Scheduler init()");
        // the DEFAULT member initializer (feasible_memory_scheduler.hpp:608-613)
        // + the ctor's DMA-channel loop (cpp:63-68)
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
            live,
            scan,
            executor_pipelines,
            cycle_begin_heap: OpHeap::new(true),
            cycle_end_heap: OpHeap::new(false),
            ready_compute_ops: BTreeSet::new(),
            ready_dma_ops: BTreeSet::new(),
            ready_data_ops: BTreeSet::new(),
            compute_op_order: BTreeMap::new(),
            in_degree_table: BTreeMap::new(),
            out_degree_table,
            buffer_producer_map: HashMap::new(),
            op_level_vec,
            is_data_op: vec![false; num_ops],
            output_ops: BTreeSet::new(),
            op_idx_end_cycle_map: BTreeMap::new(),
            buffer_producer: BTreeMap::new(),
            buffer_last_cycle_use: BTreeMap::new(),
            ready_spilled_ops: BTreeMap::new(),
            spill_buffer_map: BTreeMap::new(),
            eviction_candidates_cache: BTreeSet::new(),
            spill_buffer_cycle_cost: HashMap::new(),
            scheduled_ops: vec![],
        };
        s.do_init_setup();
        s
    }

    /// doInitSetup's op-level vector (cpp:2370-2398): the sequential
    /// COMPUTE-OP-ORDER level: each non-data compute op in IR order gets
    /// level+1, shared with its not-yet-leveled deps.
    fn compute_op_levels(model: &M, deps: &DepsGraph) -> Vec<usize> {
        let n = deps.deps.len();
        let mut is_data_op = vec![false; n];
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

    /// doInitSetup (cpp:2352-2403).
    fn do_init_setup(&mut self) {
        let num_ops = self.deps.deps.len();
        self.in_degree_table = self.deps.in_degree_table();

        // _computeOpOrder: compute-executor ops in IR order per queue
        for op in 0..num_ops {
            let kind = self.model.executor_kind(op);
            if is_compute_executor_kind(kind) {
                let q = self.model.queue_type(op);
                self.compute_op_order.entry(q).or_default().push_back(op);
                strace(&format!("Compute op order: '{op}'"));
            }
            if self.model.is_output_op(op) {
                self.output_ops.insert(op);
            }
        }

        // identifyDataOps (cpp:511-519)
        for op in 0..num_ops {
            self.is_data_op[op] = self.is_data_op(op);
        }

        // createBufferAsyncIdxMap (cpp:2246-2265): buffer → producing ops
        for op in 0..num_ops {
            for buffer in self.model.output_buffers(op) {
                self.buffer_producer_map.entry(buffer).or_default().push(op);
            }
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

    /// getQueueType (cpp:230-249) through the model.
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

    /// getAddress (linear_scan_handler.cpp:80-89) through the model
    /// boundary: the StaticAlloc fixed-offset override, else the
    /// scanned valOffsets address.
    fn buffer_scanned_address(&self, buffer: ValueId) -> u64 {
        if let Some(fixed) = self.model.buffer_fixed_address(buffer) {
            return fixed;
        }
        match self.scan.handler().get_address_opt(buffer) {
            Some(a) => a,
            None => panic!(
                "linear_scan_handler.cpp:80-89 getAddress: the buffer {:?} was \
                 never allocated by the scan",
                buffer
            ),
        }
    }

    /// getExecutorInstanceMaskForBuffer (cpp:352-356) — the spill-DMA
    /// variant of the instance-mask selection, keyed by the BUFFER's
    /// port demand instead of an op's.
    fn get_executor_instance_mask_for_buffer(
        &self,
        buffer: ValueId,
        queue_type: TaskQueueType,
    ) -> Vec<usize> {
        // getBufferDemandForExecutorsInstances (cpp:289-307)
        let num = self.executor_pipelines[&queue_type].len();
        let demand = if num < 2 {
            1
        } else if queue_type.exec_kind == ExecutorKind::DMA_NN
            && self.model.buffer_needs_all_dma_instances(buffer)
        {
            num
        } else {
            1
        };
        self.get_executor_instance_mask(demand, queue_type)
    }

    /// getCurrentCycleAndExecutorInstanceMaskForSpill (cpp:376-396) —
    /// the spill DMA's queue (WRITE on the CMX channel, READ on the
    /// second-level/DDR channel) + the earliest begin cycle over the
    /// buffer's dep end and the chosen instances.
    fn get_current_cycle_and_executor_instance_mask_for_spill(
        &self,
        buffer: ValueId,
        spill_read: bool,
        dep_end_cycle: usize,
    ) -> (TaskQueueType, Vec<usize>, usize) {
        let channel = if spill_read {
            DmaChannelType::DDR
        } else {
            DmaChannelType::CMX
        };
        let queue_type =
            TaskQueueType::new(ExecutorKind::DMA_NN, get_dma_queue_id_encoding(0, channel));
        let mask = self.get_executor_instance_mask_for_buffer(buffer, queue_type);
        assert!(!mask.is_empty(), "No executor instance found");
        let mut earliest_begin_cycle = dep_end_cycle;
        for &inst in &mask {
            earliest_begin_cycle =
                earliest_begin_cycle.max(self.executor_pipelines[&queue_type][inst]);
        }
        (queue_type, mask, earliest_begin_cycle)
    }

    /// spilledOperationCycleCost (cpp:430-460) — the spill DMA's cycle
    /// cost (cached per (buffer, direction)). NOTE the E#228695
    /// workaround: a non-multi-cluster buffer is priced CMX_TO_CMX
    /// regardless of the real direction; only SEGMENTED/OVERLAPPED
    /// buffers take their real direction. The VPUNN getDMACost is the
    /// model boundary (the closed libvpu_cost_model).
    fn spilled_operation_cycle_cost(&mut self, spilled_buffer: ValueId, ddr_to_cmx: bool) -> usize {
        let pricing_direction = if self.model.buffer_needs_all_dma_instances(spilled_buffer) {
            ddr_to_cmx
        } else {
            // CMX_TO_CMX
            false
        };
        let key = (spilled_buffer, pricing_direction);
        if let Some(&cost) = self.spill_buffer_cycle_cost.get(&key) {
            return cost;
        }
        let cost = self
            .model
            .spill_dma_cycle_cost(spilled_buffer, pricing_direction);
        self.spill_buffer_cycle_cost.insert(key, cost);
        cost
    }

    /// scheduleSpilledOpBuffer (cpp:692-719) — schedule the SPILL_READ
    /// DMA that brings an evicted buffer back into CMX.
    fn schedule_spilled_op_buffer(&mut self, op_idx: usize, buffer: ValueId) -> usize {
        let (queue_type, mask, cycle) =
            self.get_current_cycle_and_executor_instance_mask_for_spill(buffer, true, 0);
        strace(&format!(
            "Scheduling spilled op:'{op_idx}' at cycle {cycle}"
        ));
        assert!(
            self.ready_spilled_ops.contains_key(&buffer),
            "Failed to find spill buffer"
        );
        self.ready_spilled_ops.remove(&buffer);
        let bufs = self
            .spill_buffer_map
            .get_mut(&op_idx)
            .expect("Failed to find spill opIdx");
        if bufs.len() > 1 {
            bufs.remove(&buffer);
        } else {
            self.spill_buffer_map.remove(&op_idx);
        }
        self.scan.handler_mut().remove_dynamic_spill(buffer);
        let op_cycle_cost = self.spilled_operation_cycle_cost(buffer, true);
        let next_available_cycle = cycle + op_cycle_cost;
        self.update_current_cycle_for_executor(queue_type, &mask, next_available_cycle);
        self.push_to_cycle_begin_heap(HeapElement {
            op: op_idx,
            op_type: EOpType::ImplicitSpillReadOp,
            cycle_begin: cycle,
            cycle_end: next_available_cycle,
            executor_instance_mask: mask,
            queue_type,
            spill_buffer: Some(buffer),
        });
        next_available_cycle
    }

    /// evictionPriority (cpp:1953-1975) — (0) CMX-contactable (a
    /// ConcatView user), (2) compute-op result, (3) data-op result.
    fn eviction_priority(&self, writer_op_idx: usize, buffer: ValueId) -> usize {
        if self.model.buffer_has_concat_view_user(buffer) {
            return 0;
        }
        if !self.is_data_op[writer_op_idx] {
            return 2;
        }
        3
    }

    /// getOpBufferOutputIdx (cpp:1977-1991) — which output of the
    /// writer the buffer is.
    fn get_op_buffer_output_idx(&self, op_idx: usize, buffer: ValueId) -> usize {
        for (i, &out) in self.model.output_buffers(op_idx).iter().enumerate() {
            if out == buffer {
                return i;
            }
        }
        panic!("Unable to find async.execOp (opIdx - '{op_idx}') result corresponding to buffer");
    }

    /// getEarliestConsumerIdx (cpp:1993-2006) — the min UNSCHEDULED
    /// compute consumer (usize::MAX when none).
    fn get_earliest_consumer_idx(&self, op_idx: usize) -> usize {
        let mut earliest = usize::MAX;
        for &consumer_idx in &self.deps.consumers[op_idx] {
            if !is_compute_executor_kind(self.model.executor_kind(consumer_idx)) {
                continue;
            }
            if self.op_idx_end_cycle_map.contains_key(&consumer_idx) {
                continue;
            }
            earliest = earliest.min(consumer_idx);
        }
        earliest
    }

    /// chooseCandidateForEviction (cpp:2094-2125) — the ordered
    /// candidate set over the alive buffers; a subsequent spill write
    /// drains the cache instead of re-searching.
    fn choose_candidate_for_eviction(&mut self, alive_buffers: Vec<ValueId>) -> EvictionCandidate {
        // cpp:2099-2103 — check if the last SCHEDULED op was a
        // SPILL_WRITE: a direct subsequent spill drains the cache
        // prepared during the previous search.
        let last_was_spill_write = self
            .scheduled_ops
            .last()
            .map(|op| {
                matches!(
                    op.op_type,
                    EOpType::ImplicitSpillWriteOp | EOpType::ImplicitSpillWriteFragOp
                )
            })
            .unwrap_or(false);
        if !self.eviction_candidates_cache.is_empty() && last_was_spill_write {
            let first = self
                .eviction_candidates_cache
                .iter()
                .next()
                .cloned()
                .unwrap();
            self.eviction_candidates_cache.remove(&first);
            return first;
        }
        // cpp:2104-2117 — (re)build the ordered cache
        self.eviction_candidates_cache.clear();
        for buffer in alive_buffers {
            let execute_op_idx = *self
                .buffer_producer
                .get(&buffer)
                .expect("Buffer not scheduled yet, invalid eviction candidate");
            let priority = self.eviction_priority(execute_op_idx, buffer);
            let earliest_consumer_idx = self.get_earliest_consumer_idx(execute_op_idx);
            let size = self.scan.handler().get_size(buffer);
            let output_idx = self.get_op_buffer_output_idx(execute_op_idx, buffer);
            eprintln!(
                "DBG eviction cand: p={priority} e={earliest_consumer_idx} s={size} w={execute_op_idx} o={output_idx} buf={buffer:?}"
            );
            self.eviction_candidates_cache.insert(EvictionCandidate {
                priority,
                earliest_consumer_idx,
                size,
                buffer_writer_idx: execute_op_idx,
                output_idx,
                buffer,
            });
        }
        assert!(
            !self.eviction_candidates_cache.is_empty(),
            "no alive buffer produced a eviction candidate"
        );
        // cpp:2119-2122 — highest priority first; the rest stays cached
        let first = self
            .eviction_candidates_cache
            .iter()
            .next()
            .cloned()
            .unwrap();
        self.eviction_candidates_cache.remove(&first);
        first
    }

    /// evictActiveOp (cpp:1938-1951) — mark the spilled buffer dead +
    /// dynamic-spill, free its range.
    fn evict_active_op(&mut self, eviction_candidate: &EvictionCandidate) {
        assert!(
            self.op_idx_end_cycle_map
                .contains_key(&eviction_candidate.buffer_writer_idx),
            "Attempt to evict a non-scheduled operation"
        );
        self.ready_spilled_ops.insert(
            eviction_candidate.buffer,
            eviction_candidate.buffer_writer_idx,
        );
        self.spill_buffer_map
            .entry(eviction_candidate.buffer_writer_idx)
            .or_default()
            .insert(eviction_candidate.buffer);
        strace(&format!(
            "Mark dynamically spilled buffer as dead, '{}'",
            self.model.buffer_label(eviction_candidate.buffer)
        ));
        self.scan
            .handler_mut()
            .mark_as_dead(eviction_candidate.buffer);
        self.scan
            .handler_mut()
            .mark_as_dynamic_spill(eviction_candidate.buffer);
        strace("Free non alive buffers");
        self.scan.free_dead_ranges();
    }

    /// performEvictionAndScheduling (cpp:2127-2194) — evict the
    /// candidate, then schedule its SPILL_WRITE DMA onto the CMX
    /// channel.
    fn perform_eviction_and_scheduling(
        &mut self,
        eviction_candidate: &EvictionCandidate,
        align_executors_flag: bool,
    ) -> usize {
        // cpp:2129-2164 — the fragmentation classification
        // (_enableScheduleStatistics=false on the resolved config, so
        // the spill type stays IMPLICIT_SPILL_WRITE_OP).
        let spill_type = EOpType::ImplicitSpillWriteOp;

        strace(&format!(
            "Candidate selected for eviction '{}' {:?}",
            eviction_candidate.buffer_writer_idx, eviction_candidate.buffer
        ));
        // free the memory space by freeing the op output buffer
        self.evict_active_op(eviction_candidate);
        strace("Candidate evicted and spilled");

        // consider spilling operation cycle end
        let dep_end_cycle = *self
            .buffer_last_cycle_use
            .get(&eviction_candidate.buffer)
            .unwrap_or(&0);
        let (queue_type, mask, cycle) = self
            .get_current_cycle_and_executor_instance_mask_for_spill(
                eviction_candidate.buffer,
                false,
                dep_end_cycle,
            );
        let op_cycle_cost = self.spilled_operation_cycle_cost(eviction_candidate.buffer, false);
        let next_available_cycle = cycle + op_cycle_cost;

        // add with a spilled write state
        self.push_to_cycle_begin_heap(HeapElement {
            op: eviction_candidate.buffer_writer_idx,
            op_type: spill_type,
            cycle_begin: cycle,
            cycle_end: next_available_cycle,
            executor_instance_mask: mask.clone(),
            queue_type,
            spill_buffer: Some(eviction_candidate.buffer),
        });
        // update current cycle directly
        self.update_current_cycle_for_executor(queue_type, &mask, next_available_cycle);

        // memory resource freed, need to align executors to only
        // allocate in future cycles
        if align_executors_flag {
            self.align_executors(next_available_cycle);
        }

        next_available_cycle
    }

    /// forceScheduleActiveOpEviction (cpp:2204-2244) — the scheduling
    /// loop's step-3 fallback when nothing can be scheduled. The
    /// no-alive-buffer stop is the reference's own compilation failure
    /// (the _log.error report at cpp:2210-2240 + VPUX_THROW) — this
    /// translation returns it as [`SchedulingDeadlock`] so the pass
    /// reports a loud boundary instead of aborting the process.
    fn force_schedule_active_op_eviction(&mut self) -> Result<(), SchedulingDeadlock> {
        strace("Unable to schedule an operation, forcing dynamic spill");

        // retrieve the alive buffers
        let alive_buffers = self.scan.handler().alive_values();
        if alive_buffers.is_empty() {
            // cpp:2210-2216 — the next ops (the compute-queue fronts).
            // The demand is only defined for READY fronts — a blocked
            // front has unscheduled compute deps and the C++ report
            // prints those without a demand row (the getOpCmxDemand
            // walk assumes the ready invariant).
            let mut queue_fronts = vec![];
            for (q, order) in &self.compute_op_order {
                if let Some(&front) = order.front() {
                    let ready = self.ready_compute_ops.contains(&front);
                    queue_fronts.push(FrontState {
                        op: front,
                        queue: *q,
                        demand: ready.then(|| self.get_op_cmx_demand(front)),
                        ready,
                    });
                }
            }
            return Err(SchedulingDeadlock {
                free_cmx: self.scan.total_free_size(),
                queue_fronts,
                ready_compute: self.ready_compute_ops.len(),
                ready_dma: self.ready_dma_ops.len(),
                ready_data: self.ready_data_ops.len(),
            });
        }

        let eviction_candidate = self.choose_candidate_for_eviction(alive_buffers);
        self.perform_eviction_and_scheduling(&eviction_candidate, true);
        Ok(())
    }

    /// getOpCmxDemand (cpp:864-867) — the op's buffers-to-allocate
    /// total size (calculateTotalBuffersSize :830-838).
    fn get_op_cmx_demand(&self, op: usize) -> AddressType {
        self.get_buffers_to_allocate_for_op(op)
            .iter()
            .map(|&b| self.scan.handler().get_size(b))
            .sum()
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
        for (q, pipelines) in self.executor_pipelines.iter_mut() {
            for c in pipelines.iter_mut() {
                *c = (*c).max(next_available_cycle);
                strace(&format!(
                    "Aligning executor pipeline {} = {c}",
                    crate::vpux::core::sched_trace::pipeline_name(q)
                ));
            }
        }
    }

    /// updateBufferCycleUseAndProducer (cpp:146-173).
    fn update_buffer_cycle_use_and_producer(
        &mut self,
        op_idx: usize,
        op_cycle_end: usize,
        buffer: ValueId,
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
            for buffer in self.model.used_buffers(elem.op) {
                self.update_buffer_cycle_use_and_producer(elem.op, elem.cycle_end, buffer, false);
            }
        }
        self.op_idx_end_cycle_map.insert(elem.op, elem.cycle_end);
        self.cycle_begin_heap.insert(elem);
    }

    /// populateScheduledOps (cpp:2266-2337) — the output-vector
    /// population on heap move, WITH the resource intervals (the spill
    /// arms cpp:2273-2289) and the spill-buffer deallocation.
    fn populate_scheduled_ops(&mut self, elem: &HeapElement) {
        let free_cmx = self.scan.total_free_size() as usize;
        let type_name = match elem.op_type {
            EOpType::OriginalOp => "ORIGINAL",
            EOpType::OriginalPrefetchedOp => "ORIGINAL_PREFETCHED",
            EOpType::OriginalSpillReadOp => "ORIGINAL_SPILL_READ",
            EOpType::OriginalSpillWriteOp => "ORIGINAL_SPILL_WRITE",
            EOpType::ImplicitSpillReadOp => "IMPLICIT_SPILL_READ",
            EOpType::ImplicitSpillWriteOp => "IMPLICIT_SPILL_WRITE",
            EOpType::ImplicitSpillWriteFragOp => "IMPLICIT_SPILL_WRITE_FRAG",
            EOpType::LoopOp => "LOOP",
        };
        strace(&format!(
            "Scheduled op: '{}' during cycles: {} -> {}, of type: {type_name}",
            elem.op, elem.cycle_begin, elem.cycle_end
        ));

        let is_spill_write = matches!(
            elem.op_type,
            EOpType::ImplicitSpillWriteOp | EOpType::ImplicitSpillWriteFragOp
        );
        let is_spill_read = elem.is_spill_read_op();
        let mut input_intervals: Vec<IntervalInfo> = vec![];
        let mut output_intervals: Vec<IntervalInfo> = vec![];
        if is_spill_write {
            // cpp:2273-2286 — the spill write has only an input
            // resource (the spilled buffer's current range); the buffer
            // is deallocated right after the interval is recorded.
            let buffer = elem.spill_buffer.expect("spill write carries a buffer");
            let begin = self.buffer_scanned_address(buffer);
            let size = self.scan.handler().get_size(buffer);
            input_intervals.push(IntervalInfo {
                begin: begin as usize,
                end: (begin + size) as usize,
                buffer,
            });
            self.scan.handler_mut().deallocate(buffer);
        } else if is_spill_read {
            // cpp:2287-2296 — the spill read has only an output
            // resource.
            let buffer = elem.spill_buffer.expect("spill read carries a buffer");
            let begin = self.buffer_scanned_address(buffer);
            let size = self.scan.handler().get_size(buffer);
            output_intervals.push(IntervalInfo {
                begin: begin as usize,
                end: (begin + size) as usize,
                buffer,
            });
        } else {
            // cpp:2298-2320 — input intervals only for buffers with a
            // known producer (function-level buffers stay implicit);
            // output intervals only for original ops.
            let add_intervals =
                |is_input: bool, buffers: Vec<ValueId>, intervals: &mut Vec<IntervalInfo>| {
                    for buffer in buffers {
                        if (is_input && !self.buffer_producer.contains_key(&buffer))
                            || (!is_input && !elem.is_original_op())
                        {
                            continue;
                        }
                        let begin = self.buffer_scanned_address(buffer);
                        let size = self.scan.handler().get_size(buffer);
                        intervals.push(IntervalInfo {
                            begin: begin as usize,
                            end: (begin + size) as usize,
                            buffer,
                        });
                    }
                };
            add_intervals(
                true,
                self.model.input_buffers(elem.op),
                &mut input_intervals,
            );
            add_intervals(
                false,
                self.model.output_buffers(elem.op),
                &mut output_intervals,
            );
        }

        self.scheduled_ops.push(ScheduledOp {
            op: elem.op,
            op_type: elem.op_type,
            cycle_begin: elem.cycle_begin,
            cycle_end: elem.cycle_end,
            executor_instance_mask: elem.executor_instance_mask.clone(),
            queue_type: elem.queue_type,
            free_cmx,
            output_resource_info: output_intervals,
            input_resource_info: input_intervals,
            is_data_op: self.is_data_op[elem.op],
        });
    }

    /// moveFromCycleBeginToCycleEndHeap (cpp:204-219).
    fn move_from_cycle_begin_to_cycle_end_heap(&mut self) {
        for elem in self.cycle_begin_heap.drain() {
            strace(&format!("Move opIdx '{}'", elem.op));
            self.populate_scheduled_ops(&elem);
            self.cycle_end_heap.insert(elem.clone());
            self.output_ops.remove(&elem.op);
        }
    }

    /// findMinScheduledQueueCycle (cpp:192-202) — min over the heap ops'
    /// executor-pipeline next-available cycles.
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
    /// frees it. FIDELITY FIX (mile-29): the buffer list comes from the
    /// MUTATED live-range map (`_liveRangeInfo.getUsedBuffers(op)`),
    /// not the static model — a spill element re-unschedules its
    /// writer op and the already-erased users must not be re-erased
    /// (the C++ reads the emptied map; the model view diverged the
    /// moment spill elements appeared).
    fn free_memory_resources(&mut self, elem: &HeapElement) -> bool {
        let mut freed = false;
        let exec_op = self.model.exec_op(elem.op);
        for buffer in self.live.get_used_buffers(exec_op) {
            if self.live.erase_user(buffer, exec_op) == 0 {
                strace(&format!(
                    "Mark buffer as dead, '{}'",
                    self.model.buffer_label(buffer)
                ));
                self.scan.handler_mut().mark_as_dead(buffer);
                freed = true;
            }
        }
        if freed {
            strace("Free non alive buffers");
            self.scan.free_dead_ranges();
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
        strace("Distribute new ready ops");
        for ready_op in ready_ops {
            if self.is_data_op[ready_op] {
                assert!(
                    !self.ready_data_ops.contains(&ready_op),
                    "Operation already in the ready data list '{ready_op}'"
                );
                self.ready_data_ops.insert(ready_op);
                strace(&format!("Add to ready data ops '{ready_op}'"));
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
                    strace(&format!("Add to ready compute ops '{ready_op}'"));
                } else {
                    assert!(
                        !self.ready_dma_ops.contains(&ready_op),
                        "Operation already in ready compute DMA list '{ready_op}'"
                    );
                    self.ready_dma_ops.insert(ready_op);
                    strace(&format!("Add to ready DMA ops '{ready_op}'"));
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

    /// sortUsedBuffers (cpp:651-683) — degree DESC (Σ out-degree of the
    /// buffer's producing ops), size DESC, IR position of the defining
    /// op.
    fn sort_used_buffers(&self, buffers: &BTreeSet<ValueId>) -> Vec<ValueId> {
        let mut vec: Vec<ValueId> = buffers.iter().copied().collect();
        vec.sort_by(|&a, &b| {
            let deg = |v: ValueId| -> usize {
                self.buffer_producer_map
                    .get(&v)
                    .map(|ops| ops.iter().map(|&o| self.out_degree_table[o]).sum())
                    .unwrap_or(0)
            };
            let (da, db) = (deg(a), deg(b));
            if da != db {
                return db.cmp(&da);
            }
            let (sa, sb) = (
                self.scan.handler().get_size(a),
                self.scan.handler().get_size(b),
            );
            if sa != sb {
                return sb.cmp(&sa);
            }
            self.model
                .buffer_def_pos(a)
                .cmp(&self.model.buffer_def_pos(b))
        });
        vec
    }

    /// getNonAliveBuffersUsedByOperation (cpp:720-733).
    fn get_non_alive_buffers_used_by_operation(&self, op: usize) -> Vec<ValueId> {
        self.model
            .used_buffers(op)
            .into_iter()
            .filter(|b| !self.scan.handler().is_alive(*b))
            .collect()
    }

    /// canAllocBuffers (cpp:2653-2662) — _optimizeFragmentation=true on
    /// the resolved config (the sorted order is load-bearing: the
    /// golden's fresh order is the sortUsedBuffers order).
    fn can_alloc_buffers(&self, buffers: &BTreeSet<ValueId>) -> bool {
        let sorted = self.sort_used_buffers(buffers);
        self.scan.can_alloc(&sorted, Direction::Up)
    }

    /// sortAndAllocateBuffers (cpp:2629-2650) — mark alive + alloc in
    /// sortUsedBuffers order.
    fn sort_and_allocate_buffers(&mut self, buffers: &BTreeSet<ValueId>) {
        if buffers.is_empty() {
            return;
        }
        strace("Allocate memory for the alive buffers");
        for &val in buffers {
            strace(&format!(
                "3. Mark as alive '{}'",
                self.model.buffer_label(val)
            ));
            self.scan.handler_mut().mark_as_alive(val);
        }
        let sorted = self.sort_used_buffers(buffers);
        assert!(
            self.scan.alloc(&sorted, false, Direction::Up),
            "Failed to statically allocate memory"
        );
        // QWEN round-5 (the slot-rotation attribution): the per-buffer
        // address the scan just committed — the partitioner-event replay
        // instrument (the reference's own final offsets come from the
        // DeclareBuffer replacement log / q3-vpuasm.ir).
        if crate::vpux::core::sched_trace::enabled() {
            for &val in &sorted {
                strace(&format!(
                    "Allocated '{}' at {} size {}",
                    self.model.buffer_label(val),
                    ScanHandler::get_address(self.scan.handler(), &val),
                    ScanHandler::get_size(self.scan.handler(), &val)
                ));
            }
        }
    }

    /// getBuffersToAllocateForOp (cpp:735-753) — the op's non-alive
    /// buffers + the recursive set of its unscheduled deps.
    fn get_buffers_to_allocate_for_op(&self, op: usize) -> BTreeSet<ValueId> {
        let mut buffers: BTreeSet<ValueId> = self
            .get_non_alive_buffers_used_by_operation(op)
            .into_iter()
            .collect();
        for &dep in &self.deps.deps[op] {
            if self.op_idx_end_cycle_map.contains_key(&dep) {
                continue;
            }
            assert!(
                self.ready_data_ops.contains(&dep),
                "Failed to schedule dependencies - operation not ready '{dep}'"
            );
            let dep_buffers = self.get_buffers_to_allocate_for_op(dep);
            buffers.extend(dep_buffers);
        }
        buffers
    }

    /// scheduleDependencies (cpp:755-791) — WITH the spilled-read arm
    /// (cpp:757-771): a non-alive buffer that was dynamically spilled
    /// schedules its SPILL_READ DMA before the op can run.
    fn schedule_dependencies(&mut self, op: usize) -> usize {
        for val in self.get_non_alive_buffers_used_by_operation(op) {
            strace(&format!("Mark as alive '{}'", self.model.buffer_label(val)));
            self.scan.handler_mut().mark_as_alive(val);
            if !self.scan.handler().is_dynamic_spill(val) {
                continue;
            }
            // special case for spilled reads
            let buffer_producer = *self
                .buffer_producer
                .get(&val)
                .expect("Failed to find buffer producer");
            self.schedule_spilled_op_buffer(buffer_producer, val);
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

        strace(&format!("Scheduling op: '{op}'"));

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
        strace("1. UNSCHEDULE OPS FROM CYCLE END HEAP");
        let min_scheduled_queue_cycle = self.find_min_scheduled_queue_cycle();

        let mut ready_ops = vec![];
        let removed = self
            .cycle_end_heap
            .erase_op_at_or_below_cycle(min_scheduled_queue_cycle);
        for next_op in &removed {
            strace(&format!("Unschedule opIdx '{}'", next_op.op));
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

    /// getPrefetchCandidates (cpp:893-956) — ready data ops at or before
    /// the last scheduled compute op in IR order, within the level
    /// window, PLUS the spilled-read candidates (cpp:925-955).
    fn get_prefetch_candidates(
        &self,
        last_scheduled_op: usize,
        last_scheduled_level: usize,
    ) -> BTreeMap<usize, BTreeSet<usize>> {
        let curr_level_limit = last_scheduled_level + PREFETCHING_LEVEL_LIMIT;
        let mut sorted_candidates: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for &data_op in &self.ready_data_ops {
            if data_op > last_scheduled_op {
                continue;
            }
            let op_level = self.op_level_vec[data_op];
            if op_level > curr_level_limit {
                continue;
            }
            strace(&format!("Prefetch candidate: '{data_op}'"));
            sorted_candidates
                .entry(op_level)
                .or_default()
                .insert(data_op);
        }
        // cpp:925-955 — also consider spilled buffer read operations as
        // prefetch candidates (buffers evicted to DDR that need to come
        // back into CMX).
        for (&spill_buffer, &spill_op) in &self.ready_spilled_ops {
            let _ = spill_buffer;
            // Respect IR ordering
            if spill_op > last_scheduled_op {
                continue;
            }
            // For spilled ops the level is the minimum level of
            // remaining (unscheduled) consumers (isSpilled=true)
            let op_level = self.get_operation_level(spill_op, true);
            if op_level > curr_level_limit {
                continue;
            }
            // Skip if the buffer is already alive (already in CMX)
            if self.scan.handler().is_alive(spill_buffer) {
                continue;
            }
            strace(&format!("Prefetch spill candidate: '{spill_op}'"));
            sorted_candidates
                .entry(op_level)
                .or_default()
                .insert(spill_op);
        }
        sorted_candidates
    }

    /// getOperationLevel (cpp:2340-2350 region) — the spilled variant
    /// (isSpilled=true): the minimum level over the op's remaining
    /// unscheduled consumers.
    fn get_operation_level(&self, op_idx: usize, is_spilled: bool) -> usize {
        if !is_spilled {
            return self.op_level_vec[op_idx];
        }
        // original consumer(s) could have been already scheduled
        let mut min_remaining_consumer_level = usize::MAX;
        for &consumer in &self.deps.consumers[op_idx] {
            if self.op_idx_end_cycle_map.contains_key(&consumer) {
                continue;
            }
            min_remaining_consumer_level =
                min_remaining_consumer_level.min(self.op_level_vec[consumer]);
        }
        min_remaining_consumer_level
    }

    /// getPrefetchInfo (cpp:958-989) — the data-op arm + the spilled-op
    /// arm (the spill buffers' earliest read cycles).
    fn get_prefetch_info(&self, op_idx: usize) -> (usize, BTreeSet<ValueId>) {
        if self.ready_data_ops.contains(&op_idx) {
            let operation_buffers = self.get_buffers_to_allocate_for_op(op_idx);
            let schedule_cycle = self
                .get_current_cycle_and_executor_instance_mask(op_idx, 0)
                .2;
            (schedule_cycle, operation_buffers)
        } else if let Some(spill_buffers) = self.spill_buffer_map.get(&op_idx) {
            let mut schedule_cycle = 0;
            for &val in spill_buffers {
                let (_, _, cycle) =
                    self.get_current_cycle_and_executor_instance_mask_for_spill(val, true, 0);
                schedule_cycle = schedule_cycle.max(cycle);
            }
            (schedule_cycle, spill_buffers.clone())
        } else {
            // cpp:968-977 — already scheduled (in the cycle begin heap)
            (0, BTreeSet::new())
        }
    }

    /// executePrefetch (cpp:991-1013) — the data-op arm + the
    /// spilled-buffer arm (mark alive, then schedule every spill read
    /// in sortUsedBuffers order).
    fn execute_prefetch(&mut self, op_idx: usize) -> usize {
        if self.ready_data_ops.contains(&op_idx) {
            strace(&format!("Scheduling prefetch op: '{op_idx}'"));
            self.schedule_op(op_idx, EOpType::OriginalPrefetchedOp);
            self.ready_data_ops.remove(&op_idx);
            1
        } else {
            // Spilled buffer read operation (buffer was evicted to
            // DDR, bring it back)
            let spilled_buffers: BTreeSet<ValueId> = self
                .spill_buffer_map
                .get(&op_idx)
                .cloned()
                .unwrap_or_default();
            let spilled_buffers_vec = self.sort_used_buffers(&spilled_buffers);
            for val in spilled_buffers_vec.clone() {
                strace(&format!("Scheduling spill prefetch op: '{op_idx}'"));
                // mark the spilled buffer as alive in case another
                // operation scheduled in this prefetch iteration also
                // depends on it
                self.scan.handler_mut().mark_as_alive(val);
                // cpp:1006 — the reference's own trace line
                strace(&format!("Mark as alive '{}'", self.model.buffer_label(val)));
                self.schedule_spilled_op_buffer(op_idx, val);
            }
            spilled_buffers_vec.len()
        }
    }

    /// prefetchOps (cpp:1015-1105) — the round's prefetch: schedule the
    /// ready data ops ahead of their consumers, joining their buffers to
    /// the round's allocation set. (The fragmentation/active-spill arms
    /// are the recorded spilling-increment hooks.)
    fn prefetch_ops(
        &mut self,
        scheduled_ops: &[(usize, usize)],
        buffers_to_allocate: &mut BTreeSet<ValueId>,
    ) {
        // consider barrier limitations (cpp:1019-1029)
        let mut alive_operations: BTreeSet<usize> = BTreeSet::new();
        for alive_buffer in self.scan.handler().alive_values() {
            if let Some(&alive_op_idx) = self.buffer_producer.get(&alive_buffer) {
                if self.is_data_op[alive_op_idx] {
                    alive_operations.insert(alive_op_idx);
                }
            }
        }
        let mut alive_operation_count = alive_operations.len();
        // nceClusterCount = 1 on the corpus (NPU_MAX_TILES=1, the
        // resolved config the trace pins)
        let barrier_limit = BARRIER_PER_CLUSTER - scheduled_ops.len();
        strace(&format!(
            "pdma: prefetch entry: alive_count {alive_operation_count} barrier_limit {barrier_limit} scheduled {} alive_ops {:?}",
            scheduled_ops.len(),
            alive_operations.iter().collect::<Vec<_>>(),
        ));
        if barrier_limit <= alive_operation_count {
            return;
        }

        // use IR order for prefetching (cpp:1031-1045)
        let mut last_scheduled_op = 0;
        let mut last_scheduled_cycle = 0;
        let mut last_scheduled_level = 0;
        for &(op, cycle_end) in scheduled_ops {
            if self.model.executor_kind(op) == ExecutorKind::DMA_NN {
                continue;
            }
            last_scheduled_op = last_scheduled_op.max(op);
            last_scheduled_level = last_scheduled_level.max(self.op_level_vec[op]);
            if self.model.operation_cycle_cost(op) <= 1 {
                continue;
            }
            last_scheduled_cycle = last_scheduled_cycle.max(cycle_end);
        }

        let sorted_candidates =
            self.get_prefetch_candidates(last_scheduled_op, last_scheduled_level);

        for (_, candidates) in sorted_candidates {
            for op_idx in candidates {
                let (schedule_cycle, mut operation_buffers) = self.get_prefetch_info(op_idx);
                if operation_buffers.is_empty() {
                    // cpp:1064-1066 — the reference's own trace line (the
                    // already-scheduled/empty-buffers continue)
                    strace(&format!("No buffers to allocate for: '{op_idx}'"));
                    continue;
                }

                // skip prefetch candidates too far ahead that would
                // finish after the next compute op (cpp:1067-1073)
                if last_scheduled_cycle != 0
                    && last_scheduled_level + 1 < self.op_level_vec[op_idx]
                    && schedule_cycle >= last_scheduled_cycle
                {
                    return;
                }

                operation_buffers.extend(buffers_to_allocate.iter().copied());
                let can = self.can_alloc_buffers(&operation_buffers);
                strace(&format!(
                    "pdma: prefetch cand {op_idx}: can_alloc {can} bufs {} total {}",
                    operation_buffers.len(),
                    operation_buffers
                        .iter()
                        .map(|&b| self.scan.handler().get_size(b))
                        .sum::<u64>()
                ));
                if !can {
                    return;
                }

                // need to allocate more buffers
                *buffers_to_allocate = operation_buffers;

                // schedule prefetch op
                alive_operation_count += self.execute_prefetch(op_idx);

                if barrier_limit <= alive_operation_count {
                    return;
                }
            }
        }
    }

    /// scheduleComputeOps (cpp:1643-1904) — the per-iteration selection:
    /// ready compute ops (queue-front order, the scan fit), no-input-dep
    /// ops at lower priority, then DMA ops, then the prefetch + the
    /// round's sortAndAllocateBuffers.
    fn schedule_compute_ops(&mut self) {
        let queues: Vec<TaskQueueType> = self.compute_op_order.keys().copied().collect();

        let mut compute_ops: Vec<(usize, TaskQueueType)> = vec![];
        let mut no_input_dep_compute_ops: Vec<(usize, TaskQueueType)> = vec![];

        for queue in queues {
            let first = match self.compute_op_order[&queue].front() {
                Some(&f) => f,
                None => continue,
            };
            strace(&format!("Next compute op: '{first}'"));
            if !self.ready_compute_ops.contains(&first) {
                strace(&format!("Not ready {first}"));
                continue;
            }
            if !self.unscheduled_ops_on_queue(queue) {
                continue;
            }
            if self.is_no_input_dep_compute_op(first) {
                strace(&format!(
                    "Compute op '{first}' depends only on constants so added to lower prio queue"
                ));
                no_input_dep_compute_ops.push((first, queue));
            } else {
                compute_ops.push((first, queue));
            }
        }

        // select ops satisfying the scan fit (selectOpsToSchedule
        // :1741-1762)
        let mut buffers_to_allocate: BTreeSet<ValueId> = BTreeSet::new();
        let mut compute_op_idx_to_schedule: Vec<usize> = vec![];
        let mut compute_ops_to_erase: Vec<(usize, TaskQueueType)> = vec![];

        let select = |ops: &mut Vec<(usize, TaskQueueType)>,
                      buffers_to_allocate: &mut BTreeSet<ValueId>,
                      compute_op_idx_to_schedule: &mut Vec<usize>,
                      compute_ops_to_erase: &mut Vec<(usize, TaskQueueType)>| {
            let mut i = 0;
            while i < ops.len() {
                let (op, q) = ops[i];
                strace(&format!("Try to schedule compute op: '{op}'"));
                let mut operation_buffers: BTreeSet<ValueId> =
                    self.get_buffers_to_allocate_for_op(op);
                operation_buffers.extend(buffers_to_allocate.iter().copied());
                if !self.can_alloc_buffers(&operation_buffers) {
                    strace(&format!("Operation does not fit in memory: '{op}'"));
                    i += 1;
                    continue;
                }
                *buffers_to_allocate = operation_buffers;
                compute_op_idx_to_schedule.push(op);
                strace(&format!("Compute op to schedule: '{op}'"));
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
            select(
                &mut no_input_dep_compute_ops,
                &mut buffers_to_allocate,
                &mut compute_op_idx_to_schedule,
                &mut compute_ops_to_erase,
            );
        }

        // schedule the compute ops
        let mut scheduled_ops: Vec<(usize, usize)> = vec![];
        for &compute_op_idx in &compute_op_idx_to_schedule {
            strace(&format!("Scheduling compute op: '{compute_op_idx}'"));
            let op_cycle_end = self.schedule_op(compute_op_idx, EOpType::OriginalOp);
            self.ready_compute_ops.remove(&compute_op_idx);
            scheduled_ops.push((compute_op_idx, op_cycle_end));
        }

        // prefetch data ops (:1786-1791 — the first call,
        // _activelySpillForPrefetching=false)
        if !compute_op_idx_to_schedule.is_empty() {
            self.prefetch_ops(&scheduled_ops, &mut buffers_to_allocate);
            // cpp:1816-1825 — mark the allocated buffers alive
            for &val in &buffers_to_allocate {
                strace(&format!(
                    "5. Mark as alive '{}'",
                    self.model.buffer_label(val)
                ));
                self.scan.handler_mut().mark_as_alive(val);
            }
        }

        // pop the scheduled ops from the per-queue order
        for (op, q) in &compute_ops_to_erase {
            if let Some(dq) = self.compute_op_order.get_mut(q) {
                if dq.front() == Some(op) {
                    dq.pop_front();
                }
            }
        }

        // find DMA ops to schedule (:1829-1847)
        let mut dma_op_idx_to_schedule: Vec<usize> = vec![];
        let ready_dma: Vec<usize> = self.ready_dma_ops.iter().copied().collect();
        for ready_op in ready_dma {
            let mut operation_buffers: BTreeSet<ValueId> =
                self.get_buffers_to_allocate_for_op(ready_op);
            operation_buffers.extend(buffers_to_allocate.iter().copied());
            if !self.can_alloc_buffers(&operation_buffers) {
                continue;
            }
            buffers_to_allocate = operation_buffers;
            dma_op_idx_to_schedule.push(ready_op);
        }

        // schedule the DMA ops + unlock their consumers
        let mut scheduled_dma_ops: Vec<(usize, usize)> = vec![];
        let mut ready_ops = vec![];
        for &dma_op_idx in &dma_op_idx_to_schedule {
            strace(&format!("Scheduling DMA op: '{dma_op_idx}'"));
            let op_cycle_end = self.schedule_op(dma_op_idx, EOpType::OriginalOp);
            self.ready_dma_ops.remove(&dma_op_idx);
            scheduled_dma_ops.push((dma_op_idx, op_cycle_end));
            let new_ready = self.reduce_in_degree_of_adjacent_operations(dma_op_idx);
            ready_ops.extend(new_ready);
        }
        self.distribute_ready_ops(ready_ops);

        // prefetch data ops - activation reads (:1855-1859)
        if !dma_op_idx_to_schedule.is_empty() {
            let mut dma_buffers = buffers_to_allocate.clone();
            let mut scheduled_all = scheduled_ops.clone();
            scheduled_all.extend(scheduled_dma_ops.iter().copied());
            self.prefetch_ops(&scheduled_all, &mut dma_buffers);
            buffers_to_allocate.extend(dma_buffers);
        }

        // allocate buffers (:1903)
        self.sort_and_allocate_buffers(&buffers_to_allocate);
    }

    /// schedulingLoop (cpp:2405-2450). The spilling fallback at step 3
    /// (forceScheduleActiveOpEviction) returns the reference's own
    /// compilation failure (the VPUX_THROW at cpp:2240) when the stall
    /// has no alive buffer to evict — an op whose CMX demand exceeds
    /// the whole memory can never be scheduled.
    pub fn scheduling_loop(&mut self) -> Result<(), SchedulingDeadlock> {
        let mut stall_guard = 0usize;
        while !self.output_ops.is_empty() {
            stall_guard += 1;
            assert!(stall_guard < 1_000_000, "schedulingLoop did not terminate");

            if !self.cycle_begin_heap.is_empty() {
                strace("0. MOVE FROM CYCLE BEGIN TO CYCLE END HEAP");
                self.move_from_cycle_begin_to_cycle_end_heap();
            } else {
                self.unschedule_all_completing_ops();
                strace("2. SCHEDULE OPS TO CYCLE BEGIN HEAP");
                self.schedule_compute_ops();

                // 3. if no operation was added to cycle begin heap
                //  after scheduling — unable to schedule an operation,
                //  perform dynamic spill (cpp:2444-2447)
                if self.cycle_begin_heap.is_empty() && self.cycle_end_heap.is_empty() {
                    strace("3. DYNAMIC SPILL REQUIRED: FORCE DYNAMIC SPILL");
                    self.force_schedule_active_op_eviction()?;
                }
            }
        }
        Ok(())
    }

    /// generateSchedule (cpp:2556-2585) — the entry point: run the loop
    /// and return the IR-order-sorted ScheduledOpInfo vector
    /// (the sort at :2562-2580: cycleBegin, then cycleEnd, then op).
    pub fn generate_schedule(&mut self) -> Result<Vec<ScheduledOp>, SchedulingDeadlock> {
        // all buffers start dead (:2558-2559)
        self.scan.handler_mut().mark_all_buffers_as_dead();
        self.scheduling_loop()?;
        let mut ops = std::mem::take(&mut self.scheduled_ops);
        ops.sort_by(|a, b| {
            a.cycle_begin
                .cmp(&b.cycle_begin)
                .then_with(|| a.cycle_end.cmp(&b.cycle_end))
                .then_with(|| a.op.cmp(&b.op))
        });
        self.scheduled_ops = ops;
        Ok(self.scheduled_ops.clone())
    }

    /// The pass moves the final scan out (feasible_allocation.cpp:739
    /// `scan = std::move(bestSchedule.result.value().scan)`).
    pub fn into_scan(self) -> LinearScan<ValueId, LinearScanHandler> {
        self.scan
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
    use crate::vpux::core::aliases_info::AliasesInfo;
    use crate::vpux::core::mem_live_range_info::MemLiveRangeInfo;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{Attribute, IrContext, MemoryKind, OpBuilder, OpName};

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    /// The reference's own test shape over a REAL mini-IR: memref.allocs
    /// in the func body + async.execute ops whose inner NNDMA ops use
    /// them (the MemLiveRangeInfo user map the liveness model needs).
    struct ChainModel {
        kinds: Vec<ExecutorKind>,
        costs: Vec<usize>,
        input_dmas: Vec<bool>,
        outputs: Vec<bool>,
        /// op → buffer indices (input and output alike).
        buffers: Vec<Vec<usize>>,
        /// op → (input buffer indices, output buffer indices) — the
        /// NNDMA wiring inside the exec region.
        dma_wiring: Vec<(Vec<usize>, Vec<usize>)>,
        ctx: IrContext,
        allocs: Vec<OpId>,
        execs: Vec<OpId>,
    }

    impl ChainModel {
        #[allow(clippy::too_many_arguments)]
        fn build(
            kinds: Vec<ExecutorKind>,
            costs: Vec<usize>,
            input_dmas: Vec<bool>,
            outputs: Vec<bool>,
            buffers: Vec<Vec<usize>>,
            dma_wiring: Vec<(Vec<usize>, Vec<usize>)>,
            edges: &[(usize, usize)],
        ) -> ChainModel {
            let mut ctx = IrContext::default();
            let mb = ctx.module_block();
            let (_func, body) = {
                let mut b = OpBuilder::new(&mut ctx);
                b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
            };
            let n_bufs = buffers
                .iter()
                .flat_map(|b| b.iter().copied())
                .max()
                .map(|m| m + 1)
                .unwrap_or(0);
            let ty = |elems: usize| {
                NdType::new(
                    Shape(vec![1, 1, 1, elems as i64]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F16,
                    MemoryKind::CMX_NN,
                )
            };
            let buf_ty = |elems: usize| {
                NdType::new(
                    Shape(vec![1, 1, elems as i64, elems as i64]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F16,
                    MemoryKind::CMX_NN,
                )
            };
            let mut allocs = vec![];
            let mut alloc_vals = vec![];
            {
                let mut b = OpBuilder::new(&mut ctx);
                let _task = b.create(OpName::new("VPURT", "Task"), vec![], vec![], body);
                for bi in 0..n_bufs {
                    let elems: usize = buffers
                        .iter()
                        .filter_map(|b| b.get(bi))
                        .next()
                        .map(|&sz| sz / 2)
                        .unwrap_or(8);
                    let a = b.create(
                        OpName::new("memref", "alloc"),
                        vec![],
                        vec![ty(elems.max(1))],
                        body,
                    );
                    allocs.push(a);
                    alloc_vals.push(b.ctx().op(a).results[0]);
                }
            }
            // the exec ops in IR order, deps as token operands
            let mut execs = vec![];
            let mut exec_tokens = vec![];
            let n_ops = kinds.len();
            {
                let mut b = OpBuilder::new(&mut ctx);
                for op in 0..n_ops {
                    let deps: Vec<usize> = edges
                        .iter()
                        .filter(|&&(_f, t)| t == op)
                        .map(|&(f, _)| f)
                        .collect();
                    let operands: Vec<_> = deps.iter().map(|&d| exec_tokens[d]).collect();
                    let (exec, _) = b.create_with_body(
                        OpName::new("async", "execute"),
                        operands,
                        vec![barrier_ty(), buf_ty(4)],
                        body,
                    );
                    b.ctx().set_attr(
                        exec,
                        "async-deps-count",
                        Attribute::Int {
                            value: deps.len() as i64,
                            width: 32,
                        },
                    );
                    b.ctx().set_attr(
                        exec,
                        "cycleCost",
                        Attribute::Int {
                            value: costs[op] as i64,
                            width: 64,
                        },
                    );
                    let eb = b.ctx().exec_body_block(exec);
                    let (ins, outs) = &dma_wiring[op];
                    let mut operands: Vec<_> = ins.iter().map(|&i| alloc_vals[i]).collect();
                    operands.extend(outs.iter().map(|&o| alloc_vals[o]));
                    let dma =
                        b.create(OpName::new("VPUIP", "NNDMA"), operands, vec![buf_ty(4)], eb);
                    let dma_v = b.ctx().op(dma).results[0];
                    b.create(OpName::new("async", "yield"), vec![dma_v], vec![], eb);
                    exec_tokens.push(b.ctx().op(exec).results[0]);
                    execs.push(exec);
                }
            }
            ChainModel {
                kinds,
                costs,
                input_dmas,
                outputs,
                buffers,
                dma_wiring,
                ctx,
                allocs,
                execs,
            }
        }

        fn body(&self) -> crate::vpux::ir::BlockId {
            let f = self
                .ctx
                .get_ops_by_name(self.ctx.module_block(), "func", "func")
                .into_iter()
                .next()
                .unwrap();
            self.ctx.regions[self.ctx.op(f).regions[0].0 as usize].blocks[0]
        }

        fn value(&self, buffer: usize) -> ValueId {
            self.ctx.op(self.allocs[buffer]).results[0]
        }

        fn live_and_scan(
            &self,
            sizes: &[u64],
        ) -> (MemLiveRangeInfo, LinearScan<ValueId, LinearScanHandler>) {
            let aliases = AliasesInfo::new(&self.ctx, self.body());
            let live =
                MemLiveRangeInfo::new(&self.ctx, self.body(), &aliases, Some(MemoryKind::CMX_NN));
            let handler = LinearScanHandler::new(64);
            let mut scan = LinearScan::new(1 << 20, handler);
            for (bi, &a) in self.allocs.iter().enumerate() {
                let v = self.ctx.op(a).results[0];
                scan.handler_mut().register_size_raw(v, sizes[bi]);
            }
            (live, scan)
        }

        fn live_and_scan_budget(
            &self,
            sizes: &[u64],
            budget: u64,
        ) -> (MemLiveRangeInfo, LinearScan<ValueId, LinearScanHandler>) {
            let aliases = AliasesInfo::new(&self.ctx, self.body());
            let live =
                MemLiveRangeInfo::new(&self.ctx, self.body(), &aliases, Some(MemoryKind::CMX_NN));
            let handler = LinearScanHandler::new(64);
            let mut scan = LinearScan::new(budget, handler);
            for (bi, &a) in self.allocs.iter().enumerate() {
                let v = self.ctx.op(a).results[0];
                scan.handler_mut().register_size_raw(v, sizes[bi]);
            }
            (live, scan)
        }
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
        fn used_buffers(&self, op: usize) -> Vec<ValueId> {
            self.buffers[op].iter().map(|&b| self.value(b)).collect()
        }
        fn output_buffers(&self, op: usize) -> Vec<ValueId> {
            self.dma_wiring[op]
                .1
                .iter()
                .map(|&b| self.value(b))
                .collect()
        }
        fn input_buffers(&self, op: usize) -> Vec<ValueId> {
            self.dma_wiring[op]
                .0
                .iter()
                .map(|&b| self.value(b))
                .collect()
        }
        fn needs_all_dma_instances(&self, _op: usize) -> bool {
            false
        }
        fn exec_op(&self, op: usize) -> OpId {
            self.execs[op]
        }
        fn buffer_def_pos(&self, buffer: ValueId) -> usize {
            self.allocs
                .iter()
                .position(|&a| self.ctx.op(a).results[0] == buffer)
                .unwrap_or(0)
        }
    }

    /// DMA-in(0) → DPU(1) → DMA-out(2): the cycles match the
    /// reference's own chain test.
    #[test]
    fn chain_schedule_cycles() {
        // buffers: b0 (100 B), b1 (100 B)
        let model = ChainModel::build(
            vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
            ],
            vec![10, 100, 20],
            vec![true, false, false],
            vec![false, false, true],
            vec![vec![0], vec![0, 1], vec![1]],
            // the DMA wiring: op0 writes b0; op1 passes b0 through (a
            // compute-shaped NNDMA for the model); op2 reads b1
            vec![(vec![], vec![0]), (vec![0], vec![1]), (vec![1], vec![])],
            &[(0, 1), (1, 2)],
        );
        let deps = DepsGraph::from_edge_list(3, &[(0, 1), (1, 2)]);
        let (live, scan) = model.live_and_scan(&[64, 64]);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, live, scan, vec![1; 3], 1);
        let out = sched.generate_schedule().unwrap();
        assert_eq!(out.len(), 3);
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
        // the scan assigned b0 at 0 and b1 at 64 (round-1 bump order,
        // both allocated together in the single round)
        let (b0, b1) = (model.value(0), model.value(1));
        assert_eq!(sched.scan.handler().get_address_ctx(b0, &model.ctx), 0);
        assert_eq!(sched.scan.handler().get_address_ctx(b1, &model.ctx), 64);
    }

    /// The DATA-OP discipline (isDataOp, cpp:466-509).
    #[test]
    fn data_ops_not_eagerly_scheduled() {
        let model = ChainModel::build(
            vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
            ],
            vec![10, 100, 20],
            vec![true, false, false],
            vec![false, false, true],
            vec![vec![0], vec![0, 1], vec![1]],
            vec![(vec![], vec![0]), (vec![0], vec![1]), (vec![1], vec![])],
            &[(0, 1), (1, 2)],
        );
        let deps = DepsGraph::from_edge_list(3, &[(0, 1), (1, 2)]);
        let (live, scan) = model.live_and_scan(&[64, 64]);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, live, scan, vec![1; 3], 1);
        let _ = sched.generate_schedule().unwrap();
        assert!(sched.is_data_op[0]);
        assert!(!sched.is_data_op[2]);
    }

    /// THE ROUND-STRUCTURE GATE (the stage30 ground truth, derived from
    /// the reference's own LOG_TRACE run): the buffers of a LATER round
    /// land in the slots the earlier round freed — b0 dies when op1
    /// completes, so round-2's b2 takes offset 0 and b3 follows it.
    #[test]
    fn liveness_reuse_allocates_dead_slots() {
        // ops: 0 = DMA-in (data op, writes b0), 1 = DPU (b0 → b1),
        // 2 = DMA-out (b1), 3 = DPU (b2 → b3) restarting the chain
        let model = ChainModel::build(
            vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
            ],
            vec![10, 100, 20, 50],
            vec![true, false, false, false],
            vec![false, false, false, true],
            vec![vec![0], vec![0, 1], vec![1], vec![2, 3]],
            vec![
                (vec![], vec![0]),
                (vec![0], vec![1]),
                (vec![1], vec![]),
                (vec![2], vec![3]),
            ],
            &[(0, 1), (1, 2), (2, 3)],
        );
        let deps = DepsGraph::from_edge_list(4, &[(0, 1), (1, 2), (2, 3)]);
        let (live, scan) = model.live_and_scan(&[64, 128, 64, 32]);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, live, scan, vec![1, 1, 1, 0], 1);
        let out = sched.generate_schedule().unwrap();
        assert_eq!(out.len(), 4);
        // round 1 (size-desc sort): b1 @0 [0,128), b0 @128. b0 dies
        // when op1 completes, b1 when op2 completes. round 3 (op3): the
        // freed workspace is one gap [0, top) — b2 @0, b3 @64.
        let (b2, b3) = (model.value(2), model.value(3));
        assert_eq!(sched.scan.handler().get_address_ctx(b2, &model.ctx), 0);
        assert_eq!(sched.scan.handler().get_address_ctx(b3, &model.ctx), 64);
    }

    /// The heap ordering tiebreak (compareHeapOrderWhenCycleMatch
    /// :116-129).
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
        let mut p = b.clone();
        p.op_type = EOpType::OriginalPrefetchedOp;
        p.op = 9;
        assert_eq!(ord_by_cycle_begin(&p, &b), std::cmp::Ordering::Less);
    }

    /// DepsGraph degrees.
    #[test]
    fn deps_graph_levels() {
        let g = DepsGraph::from_edge_list(4, &[(0, 1), (1, 2), (0, 2), (2, 3)]);
        assert_eq!(g.in_degree_table().get(&2), Some(&2));
        assert_eq!(g.out_degree_table().get(&0), Some(&2));
    }

    /// MILE-29: the dynamic-spill in-loop machinery
    /// (forceScheduleActiveOpEviction, feasible_memory_scheduler.cpp
    /// :2204-2244 + performEvictionAndScheduling :2127-2194 +
    /// scheduleSpilledOpBuffer :692-719). The pressure shape: two
    /// independent DPU chains over a 1.5 MB budget where the second
    /// chain's DMA cannot be prefetched (its input + the first chain's
    /// live output exceed the budget), so the scheduler STALLS with
    /// both heaps empty and must evict (spill) the first chain's
    /// output, run the second chain, and re-read the spilled buffer at
    /// the final consumer.
    #[test]
    fn dynamic_spill_unblocks_the_stall() {
        // buffers (bytes): b0=300K b1=500K b2=800K b3=400K b4=100K
        let sizes: Vec<u64> = vec![300_000, 500_000, 800_000, 400_000, 100_000];
        let model = ChainModel::build(
            vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DPU,
                ExecutorKind::DPU,
            ],
            vec![10, 10, 100, 100, 100],
            vec![true, true, false, false, false],
            vec![false, false, false, false, true],
            vec![
                vec![0],       // op0 uses b0
                vec![1],       // op1 uses b1
                vec![0, 2],    // op2 uses b0, b2
                vec![1, 3],    // op3 uses b1, b3
                vec![2, 3, 4], // op4 uses b2, b3, b4
            ],
            vec![
                (vec![], vec![0]),
                (vec![], vec![1]),
                (vec![0], vec![2]),
                (vec![1], vec![3]),
                (vec![2, 3], vec![4]),
            ],
            &[(0, 2), (1, 3), (2, 4), (3, 4)],
        );
        let (live, mut scan) = model.live_and_scan_budget(&sizes, 1_500_000);
        let deps = DepsGraph::from_edge_list(5, &[(0, 2), (1, 3), (2, 4), (3, 4)]);
        let out_degree = vec![1, 1, 1, 1, 0];
        let mut scheduler =
            FeasibleMemoryScheduler::new(&model, deps, live, scan.clone(), out_degree, 1);
        let scheduled = scheduler.generate_schedule().unwrap();
        scan = scheduler.into_scan();

        // the schedule COMPLETES (no panic — the pre-mile-29 form
        // panicked at the stall). TWO spills fire: b2 at the first
        // stall (op3's round cannot fit beside b2), then b3 at the
        // second stall (fragmentation: after op3 lands, the remaining
        // 600K gap cannot hold b2's 800K re-read) — the eviction
        // machinery unblocks both, and op4's scheduleDependencies
        // re-reads both spilled buffers.
        for s in &scheduled {
            eprintln!(
                "SCHED op={} type={:?} begin={} end={}",
                s.op, s.op_type, s.cycle_begin, s.cycle_end
            );
        }
        assert_eq!(
            scheduled.len(),
            9,
            "5 originals + 2 spill writes + 2 spill reads"
        );
        let spill_writes: Vec<&ScheduledOp> = scheduled
            .iter()
            .filter(|s| s.is_spill_write() || s.op_type == EOpType::OriginalSpillWriteOp)
            .collect();
        let spill_reads: Vec<&ScheduledOp> = scheduled
            .iter()
            .filter(|s| s.is_spill_read() || s.op_type == EOpType::OriginalSpillReadOp)
            .collect();
        assert_eq!(spill_writes.len(), 2, "b2 (op2) + b3 (op3) spilled");
        assert_eq!(spill_reads.len(), 2, "both re-read at op4");
        let write_b2 = spill_writes
            .iter()
            .find(|s| s.input_resource_info[0].buffer == model.value(2))
            .expect("b2 spill write");
        let read_b2 = spill_reads
            .iter()
            .find(|s| s.output_resource_info[0].buffer == model.value(2))
            .expect("b2 spill read");
        assert_eq!(write_b2.op, 2, "the spilled buffer's writer is op2");
        assert_eq!(read_b2.op, 2);
        assert_eq!(
            write_b2.input_resource_info[0].end - write_b2.input_resource_info[0].begin,
            800_000
        );

        // the spill read re-allocated b2 below the budget, and the
        // read's interval carries the re-allocated address
        let addr = scan.handler().get_address_opt(model.value(2));
        assert!(addr.is_some(), "the spill read re-allocated b2");
        assert!(addr.unwrap() + sizes[2] <= 1_500_000);
        assert_eq!(read_b2.output_resource_info[0].begin as u64, addr.unwrap());

        // the read happens after the write
        assert!(read_b2.cycle_end > write_b2.cycle_begin);

        // the final consumer still ran last
        let last = scheduled.last().unwrap();
        assert_eq!(last.op, 4);
    }

    /// The no-alive-buffer stop (forceScheduleActiveOpEviction
    /// cpp:2210-2240): an op whose CMX demand exceeds the WHOLE memory
    /// can never fit — no eviction can unblock the queue — so the
    /// scheduler returns the reference's own failure report instead of
    /// aborting (the C++ VPUX_THROW surface).
    #[test]
    fn over_cmxdemand_reports_the_deadlock() {
        // DMA-in(0) -> DPU(1) -> DMA-out(2) over a 100 B budget where
        // op1 needs b0 + b1 = 128 B — unfit even with everything free.
        let model = ChainModel::build(
            vec![
                ExecutorKind::DMA_NN,
                ExecutorKind::DPU,
                ExecutorKind::DMA_NN,
            ],
            vec![10, 100, 20],
            vec![true, false, false],
            vec![false, false, true],
            vec![vec![0], vec![0, 1], vec![1]],
            vec![(vec![], vec![0]), (vec![0], vec![1]), (vec![1], vec![])],
            &[(0, 1), (1, 2)],
        );
        let deps = DepsGraph::from_edge_list(3, &[(0, 1), (1, 2)]);
        let (live, scan) = model.live_and_scan_budget(&[64, 64], 100);
        let mut sched = FeasibleMemoryScheduler::new(&model, deps, live, scan, vec![1; 3], 1);
        let err = sched.generate_schedule().unwrap_err();
        // the whole budget is free (nothing could ever be allocated)
        assert_eq!(err.free_cmx, 100);
        // the DPU queue front is op1, ready, demanding 128 B
        assert_eq!(err.queue_fronts.len(), 1);
        let f = &err.queue_fronts[0];
        assert_eq!(f.op, 1);
        assert_eq!(f.queue, TaskQueueType::new(ExecutorKind::DPU, 0));
        assert_eq!(f.demand, Some(128));
        assert!(f.ready);
        // op0 reached the data list; op2 is still behind op1
        assert_eq!(err.ready_compute, 1);
        assert_eq!(err.ready_dma, 0);
        assert_eq!(err.ready_data, 1);
    }

    /// The eviction-priority comparator (hpp:319-352): priority class
    /// dominates, then latest first consumer, then the size rules with
    /// the extremely-small-buffer guard.
    #[test]
    fn eviction_candidate_ordering() {
        use super::EvictionCandidate;
        let mk = |priority: usize, consumer: usize, size: u64| -> EvictionCandidate {
            EvictionCandidate {
                priority,
                earliest_consumer_idx: consumer,
                size,
                buffer_writer_idx: 1,
                output_idx: 0,
                buffer: ValueId(0),
            }
        };
        // priority 3 (data-op result) is evicted FIRST (before 2)
        assert!(mk(3, 0, 100) < mk(2, 0, 100));
        // later first consumer first
        assert!(mk(2, 7, 100) < mk(2, 3, 100));
        // the <=512B guard: a 600B candidate sorts before a 100B one
        assert!(mk(2, 3, 600) < mk(2, 3, 100));
        // ...but among two small buffers the smaller wins
        assert!(mk(2, 3, 100) < mk(2, 3, 400));
        // ...and among two large buffers the smaller wins
        assert!(mk(2, 3, 20_000) < mk(2, 3, 30_000));
    }
}
