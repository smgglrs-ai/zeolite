//! BarrierInfo — 1:1 translation of npu_compiler
//! `src/vpux_compiler/src/core/barrier_info.cpp` (3,781 l) +
//! `include/vpux/compiler/core/barrier_info.hpp` (578 l).
//!
//! THE central control-graph analysis of the VPURT layer: the
//! producer/consumer/wait/update maps between tasks and barriers, the
//! control-graph split into blocks at sync points, the barrier
//! optimization passes (transitive reduction of update/wait deps, merging
//! same-producer barriers), variant-slot splitting (the 256-slot barrier
//! counter constraint), FIFO/WLM implied dependencies materialized as
//! temporary barriers, and the task control map used to answer
//! "can these two tasks run in parallel".
//!
//! This is where the layer.md §8.3.1 boundary answer lives: the geometry
//! the real compiler emits (how many virtual barriers, how they are
//! batched into hardware slots, which tasks share them) is decided by the
//! optimization passes below.
//!
//! IR interop conventions (judgment calls, rule 5):
//! - task ops are `VPURT.task` ops directly in the func body; their
//!   operands are `[wait barriers..., update barriers...]` split by an
//!   `operandSegmentSizes` IntArray attr (the MLIR tablegen convention
//!   the reference's ODS builders use);
//! - barrier ops are `VPURT.DeclareVirtualBarrier` /
//!   `VPURT.ConfigureBarrier` results referenced by task operands;
//! - task/barrier indices are stored as `taskIndex`/`barrierIndex`
//!   IntegerAttrs (the C++ stores them in op properties —
//!   `_allTaskOps[p.index()].getProperties().setTaskIndex`, arena attrs
//!   are the equivalent storage);
//! - the executor/queue-type resolution mirrors
//!   VPURT/IR/ops/task.cpp:83-131 over the inner op
//!   (`VPUIP.NCEClusterTask` → DPU, `VPUIP.SwKernel` → SHAVE_ACT,
//!   `VPUIP.NNDMA` → DMA_NN) with the cluster/tile/port ids read from
//!   the same attrs the reference reads from op fields.

use std::collections::{BTreeMap, BTreeSet};

use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};

pub use crate::vpux::core::execution_group_analysis::TaskQueueType;

/// barrier_info.hpp:75 `using TaskSet = llvm::SmallSet<size_t, 16>` —
/// SmallSet iterates in sorted order; BTreeSet is the same observable
/// behavior (the C++ dump code re-sorts "because SmallSet order is not
/// specified", sorted covers both).
/// llvm::SmallSet<size_t, 16> — the reference's BarrierInfo::TaskSet
/// (llvm/ADT/SmallSet.h:150-265 at the npu_compiler thirdparty
/// checkout; barrier_info.hpp:45 `using TaskSet = llvm::SmallSet<size_t,
/// 16>`): up to 16 inline elements stored as a PUSH-BACK VECTOR —
/// iteration in INSERTION order, erase shifts the vector — and the
/// 17th distinct insert GROWS the container into a std::set, after
/// which iteration is sorted and the big mode is permanent (clear()
/// resets it).
///
/// THE QWEN ROUND-9 SUBSTRATE ROOT: ours was a plain BTreeSet (always
/// sorted). In orderExecutionTasksAndBarriers' decrement loop the
/// same-step barrier depletion TIES break by iteration order — the
/// reference's insertion order vs ours' sorted order — which reordered
/// the whole downstream barrier op sequence (pinned on the simplify
/// order#4 stream: task 230 decrements [63, 60] in the reference,
/// [60, 63] in ours, the sets otherwise identical).
#[derive(Clone, Debug, Default)]
pub struct TaskSet {
    vector: Vec<usize>,
    set: std::collections::BTreeSet<usize>,
}

/// SmallSet's inline capacity (the template N).
const SMALL_SET_INLINE: usize = 16;

impl TaskSet {
    pub fn new() -> TaskSet {
        TaskSet::default()
    }

    /// insertImpl (:236-257) — dedup, push-back while small, grow on
    /// the (N+1)-th distinct element.
    pub fn insert(&mut self, v: usize) -> bool {
        if !self.set.is_empty() {
            return self.set.insert(v);
        }
        if self.vector.contains(&v) {
            return false;
        }
        if self.vector.len() < SMALL_SET_INLINE {
            self.vector.push(v);
            return true;
        }
        self.set.extend(self.vector.drain(..));
        self.set.insert(v)
    }

    /// erase (:200-208) — the big-set arm erases from std::set, the
    /// small arm shifts the vector.
    pub fn remove(&mut self, v: &usize) -> bool {
        if !self.set.is_empty() {
            return self.set.remove(v);
        }
        match self.vector.iter().position(|x| x == v) {
            Some(p) => {
                self.vector.remove(p);
                true
            }
            None => false,
        }
    }

    /// contains (:227-230).
    pub fn contains(&self, v: &usize) -> bool {
        if !self.set.is_empty() {
            self.set.contains(v)
        } else {
            self.vector.contains(v)
        }
    }

    /// size (:172) / empty (:169).
    pub fn len(&self) -> usize {
        if !self.set.is_empty() {
            self.set.len()
        } else {
            self.vector.len()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.vector.is_empty() && self.set.is_empty()
    }

    /// clear (:210-213).
    pub fn clear(&mut self) {
        self.vector.clear();
        self.set.clear();
    }

    /// begin/end (:215-222) — INSERTION order while small, sorted once
    /// grown.
    pub fn iter(&self) -> TaskSetIter<'_> {
        if !self.set.is_empty() {
            TaskSetIter::Big(self.set.iter())
        } else {
            TaskSetIter::Small(self.vector.iter())
        }
    }
}

/// set equality (the same membership), independent of iteration order.
impl PartialEq for TaskSet {
    fn eq(&self, other: &TaskSet) -> bool {
        self.len() == other.len() && self.iter().all(|v| other.contains(v))
    }
}
impl Eq for TaskSet {}

pub enum TaskSetIter<'a> {
    Small(std::slice::Iter<'a, usize>),
    Big(std::collections::btree_set::Iter<'a, usize>),
}

impl<'a> Iterator for TaskSetIter<'a> {
    type Item = &'a usize;
    fn next(&mut self) -> Option<&'a usize> {
        match self {
            TaskSetIter::Small(it) => it.next(),
            TaskSetIter::Big(it) => it.next(),
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            TaskSetIter::Small(it) => it.size_hint(),
            TaskSetIter::Big(it) => it.size_hint(),
        }
    }
}

impl<'a> ExactSizeIterator for TaskSetIter<'a> {}

impl std::iter::Extend<usize> for TaskSet {
    fn extend<I: IntoIterator<Item = usize>>(&mut self, it: I) {
        for v in it {
            self.insert(v);
        }
    }
}

impl std::iter::FromIterator<usize> for TaskSet {
    fn from_iter<I: IntoIterator<Item = usize>>(it: I) -> TaskSet {
        let mut s = TaskSet::new();
        s.extend(it);
        s
    }
}

impl<'a> IntoIterator for &'a TaskSet {
    type Item = &'a usize;
    type IntoIter = TaskSetIter<'a>;
    fn into_iter(self) -> TaskSetIter<'a> {
        self.iter()
    }
}

/// by-value iteration (the C++ range-for copy semantics).
impl IntoIterator for TaskSet {
    type Item = usize;
    type IntoIter = std::vec::IntoIter<usize>;
    fn into_iter(mut self) -> std::vec::IntoIter<usize> {
        if !self.set.is_empty() {
            let v: Vec<usize> = self.set.iter().copied().collect();
            v.into_iter()
        } else {
            std::mem::take(&mut self.vector).into_iter()
        }
    }
}

impl TaskSet {
    /// set difference (self - other), the BTreeSet::difference shape
    /// used by the diff tests.
    pub fn difference<'a>(&'a self, other: &'a TaskSet) -> impl Iterator<Item = usize> + 'a {
        self.iter().copied().filter(move |v| !other.contains(&v))
    }
}

/// barrier_info.hpp:39-47 BarrierInfoMaps — the low-level map bundle the
/// test surface (BarrierInfoTest) reads/writes.
#[derive(Default, Clone)]
pub struct BarrierInfoMaps {
    pub barrier_producer_map: Vec<Vec<usize>>,
    pub barrier_consumer_map: Vec<Vec<usize>>,
    pub task_update_barriers: Vec<Vec<usize>>,
    pub task_wait_barriers: Vec<Vec<usize>>,
    pub sync_tasks_ids: Vec<usize>,
    pub task_queue_type_map: BTreeMap<TaskQueueType, Vec<u32>>,
    pub wlm_task_dependencies: Vec<(usize, usize)>,
}

/// llvm::BitVector — the set-of-tasks-per-queue representation the
/// reference uses (find_first/find_next/find_prev/find_last/any/count).
#[derive(Clone, Default, PartialEq, Eq)]
pub struct BitVector {
    bits: Vec<u64>,
    len: usize,
}

impl BitVector {
    /// BitVector(n, false).
    pub fn new(len: usize) -> BitVector {
        BitVector {
            bits: vec![0; len.div_ceil(64)],
            len,
        }
    }

    pub fn resize(&mut self, len: usize, value: bool) {
        if len > self.len {
            let old = self.len;
            self.bits.resize(len.div_ceil(64), 0);
            self.len = len;
            if value {
                for i in old..len {
                    self.set(i);
                }
            }
        } else {
            self.len = len;
            self.bits.truncate(len.div_ceil(64));
            let rem = self.len % 64;
            if rem != 0 {
                let last = self.bits.len() - 1;
                self.bits[last] &= (1u64 << rem) - 1;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn test(&self, i: usize) -> bool {
        assert!(
            i < self.len,
            "BitVector::test {i} out of range {0}",
            self.len
        );
        self.bits[i / 64] & (1u64 << (i % 64)) != 0
    }

    pub fn set(&mut self, i: usize) {
        assert!(i < self.len);
        self.bits[i / 64] |= 1u64 << (i % 64);
    }

    pub fn reset_bit(&mut self, i: usize) {
        assert!(i < self.len);
        self.bits[i / 64] &= !(1u64 << (i % 64));
    }

    pub fn reset(&mut self) {
        self.bits.iter_mut().for_each(|w| *w = 0);
    }

    pub fn any(&self) -> bool {
        self.bits.iter().any(|w| *w != 0)
    }

    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// find_first — lowest set index, None if empty.
    pub fn find_first(&self) -> Option<usize> {
        self.set_bits().next()
    }

    /// find_last — highest set index, None if empty.
    pub fn find_last(&self) -> Option<usize> {
        self.set_bits().last()
    }

    /// find_next(x) — lowest set index STRICTLY greater than x
    /// (llvm BitVector semantics).
    pub fn find_next(&self, x: usize) -> Option<usize> {
        if x + 1 >= self.len {
            return None;
        }
        (x + 1..self.len).find(|&i| self.test(i))
    }

    /// find_prev(x) — highest set index STRICTLY less than x.
    pub fn find_prev(&self, x: usize) -> Option<usize> {
        if x == 0 {
            return None;
        }
        (0..x).rev().find(|&i| self.test(i))
    }

    /// find_first_in(range) — lowest set index in [lo, hi]
    /// (llvm BitVector::find_first_in with a closed range; the reference
    /// calls it as find_first_in(blockStartInd, blockEndInd)).
    pub fn find_first_in(&self, lo: usize, hi: usize) -> Option<usize> {
        (lo..=hi.min(self.len.saturating_sub(1))).find(|&i| self.test(i))
    }

    pub fn set_bits(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.len).filter(move |&i| self.test(i))
    }

    /// operator|= — OR-accumulate (llvm BitVector::operator|=).
    pub fn or_with(&mut self, other: &BitVector) {
        assert_eq!(self.len, other.len);
        for i in 0..self.bits.len() {
            self.bits[i] |= other.bits[i];
        }
    }
}

impl std::fmt::Debug for BitVector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BitVector{:?}", self.set_bits().collect::<Vec<_>>())
    }
}

//
// The queue-id encodings — utils/dma.cpp:22-51 + utils/shave.hpp/shave.cpp:11-16.
//

/// VPUIP DmaChannelType (tblgen VPUIP/attributes.td:186-195):
/// DDR=0, CMX=1, NOT_SPECIFIED=2.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_camel_case_types)]
pub enum DmaChannelType {
    DDR = 0,
    CMX = 1,
    NOT_SPECIFIED = 2,
}

/// dma.cpp:23 getMaxEnumValForDmaChannelType() + 1 == 3.
pub const DMA_CHANNEL_ENUM_SIZE: i64 = 3;

/// dma.cpp:22 `port * 3 + channel`.
pub fn get_dma_queue_id_encoding(port: i64, channel: DmaChannelType) -> i64 {
    port * DMA_CHANNEL_ENUM_SIZE + channel as i64
}

/// dma.cpp:43.
pub fn get_dma_port_from_encoded_id(enc: i64) -> i64 {
    enc / DMA_CHANNEL_ENUM_SIZE
}

/// dma.cpp:47 (arch >= NPU40XX: the channel is the low bits).
pub fn get_dma_channel_from_encoded_id(enc: i64) -> DmaChannelType {
    match enc % DMA_CHANNEL_ENUM_SIZE {
        0 => DmaChannelType::DDR,
        1 => DmaChannelType::CMX,
        _ => DmaChannelType::NOT_SPECIFIED,
    }
}

/// dma.cpp:13-19 — on NPU40XX the two link-agent channels are independent.
pub fn get_dma_channels_with_independent_link_agents() -> Vec<DmaChannelType> {
    vec![DmaChannelType::DDR, DmaChannelType::CMX]
}

/// shave.cpp:15 `listIndex * numTiles + tileIndex`.
pub fn get_shave_queue_id_encoding(num_tiles: i64, tile_index: i64, list_index: i64) -> i64 {
    assert!(num_tiles > 0, "Incorrect number of tiles: {num_tiles}");
    assert!(
        tile_index < num_tiles,
        "Incorrect tile index ({tile_index}) for given number of tiles ({num_tiles})"
    );
    list_index * num_tiles + tile_index
}

/// shave.cpp:18.
pub fn get_shave_tile_index_from_encoded_id(enc: i64, num_tiles: i64) -> i64 {
    enc % num_tiles
}

/// shave.cpp:21 (truncated form).
pub fn get_shave_list_index_from_encoded_id(enc: i64, num_tiles: i64) -> i64 {
    enc / num_tiles
}

/// task.cpp:170-183 getQueueTypeFromTileAndListIndex.
pub fn get_queue_type_from_tile_and_list_index(
    executor_kind: ExecutorKind,
    tile_index: usize,
    list_index: usize,
    num_tiles: i64,
) -> TaskQueueType {
    match executor_kind {
        ExecutorKind::SHAVE_ACT => TaskQueueType::new(
            executor_kind,
            get_shave_queue_id_encoding(num_tiles, tile_index as i64, list_index as i64),
        ),
        ExecutorKind::DPU => {
            assert!(
                list_index == 0,
                "DPU queue does not support list index different than 0"
            );
            TaskQueueType::new(executor_kind, tile_index as i64)
        }
        ExecutorKind::DMA_NN => {
            assert!(
                list_index <= 1,
                "DMA queue supports only list index 0 and 1"
            );
            let channel = if list_index == 1 {
                DmaChannelType::CMX
            } else {
                DmaChannelType::DDR
            };
            TaskQueueType::new(
                executor_kind,
                get_dma_queue_id_encoding(tile_index as i64, channel),
            )
        }
        _ => panic!("Unsupported executor kind {executor_kind:?}"),
    }
}

//
// Task-op helpers over the arena IR (VPURT/IR/ops/task.cpp + TaskOp
// ODS accessors).
//

/// TaskOp::getInnerTaskOp (task.cpp:23-25): the first op of the task
/// body's first block.
pub fn get_inner_task_op(ctx: &IrContext, task: OpId) -> OpId {
    let body = ctx.exec_body_block(task);
    ctx.block(body).ops[0]
}

/// TaskOp::getExecutorKind (task.cpp:52-60) — from the inner op.
pub fn get_executor_kind(ctx: &IrContext, task: OpId) -> ExecutorKind {
    let inner = get_inner_task_op(ctx, task);
    let name = &ctx.op(inner).name;
    match (name.dialect.as_str(), name.op.as_str()) {
        ("VPUIP", "NCEClusterTask") => ExecutorKind::DPU,
        ("VPUIP", "SwKernel") | ("VPUIP", "SwKernelPlay") => ExecutorKind::SHAVE_ACT,
        ("VPUIP", "NNDMA")
        | ("VPUIP", "SyncDMA")
        | ("VPUIP", "EnqueueDMA")
        | ("VPUIP", "SkipDMA")
        // FetchDMAOp::getExecutorKind() = DMA_NN (ops.td:2704-2707);
        // the whole DMATypeOp family carries it (ops.td:68-84 —
        // ConvertDMA/PermuteDMA/GatherDMA/ReadOnlyDMA/BarProgDMA/
        // DecompressDMA/CompressDMA)
        | ("VPUIP", "FetchDMA")
        | ("VPUIP", "ConvertDMA")
        | ("VPUIP", "PermuteDMA")
        | ("VPUIP", "GatherDMA")
        | ("VPUIP", "ReadOnlyDMA")
        | ("VPUIP", "BarProgDMA")
        | ("VPUIP", "DecompressDMA")
        | ("VPUIP", "CompressDMA") => ExecutorKind::DMA_NN,
        _ => ExecutorKind::UNKNOWN,
    }
}

/// The variants region of an NCEClusterTask (region 0 in our transcription
/// of the ODS regions; the DPUTask ops live there).
pub fn nce_variant_ops_pub(ctx: &IrContext, task: OpId) -> Vec<OpId> {
    nce_variant_ops(ctx, task)
}

/// The variants region of an NCEClusterTask (region 0 in our transcription
/// of the ODS regions; the DPUTask ops live there).
fn nce_variant_ops(ctx: &IrContext, task: OpId) -> Vec<OpId> {
    let inner = get_inner_task_op(ctx, task);
    let regions = &ctx.op(inner).regions;
    if regions.is_empty() {
        return vec![];
    }
    let region = regions[0];
    let mut out = vec![];
    for &block in &ctx.region(region).blocks {
        for &op in &ctx.block(block).ops {
            let n = &ctx.op(op).name;
            if n.dialect == "VPUIP" && n.op == "DPUTask" {
                out.push(op);
            }
        }
    }
    out
}

/// VPURT::getTaskQueueType (task.cpp:83-131). `ignore_index_for_nce`
/// mirrors the reference default (true).
pub fn get_task_queue_type(
    ctx: &IrContext,
    task: OpId,
    ignore_index_for_nce: bool,
    num_tiles: i64,
) -> TaskQueueType {
    let inner = get_inner_task_op(ctx, task);
    let name = ctx.op(inner).name.clone();
    match (name.dialect.as_str(), name.op.as_str()) {
        ("VPUIP", "NCEClusterTask") => {
            let mut id = 0i64;
            if !ignore_index_for_nce {
                // task.cpp:96-115 — the cluster id of the first DPUTask in
                // the variants region.
                if let Some(dpu) = nce_variant_ops(ctx, task).first() {
                    id = ctx
                        .get_attr(*dpu, "cluster-id")
                        .and_then(|a| a.as_int())
                        .unwrap_or(0);
                }
            }
            TaskQueueType::new(ExecutorKind::DPU, id)
        }
        ("VPUIP", "SW.Kernel") | ("VPUIP", "SwKernelPlay") => {
            let mut id = 0i64;
            if !ignore_index_for_nce {
                // task.cpp:117-121
                let tile_index = ctx
                    .get_attr(inner, "tileIndex")
                    .or_else(|| ctx.get_attr(inner, "tile_index"))
                    .and_then(|a| a.as_int())
                    .unwrap_or(0);
                let list_index = ctx
                    .get_attr(inner, "listIndex")
                    .or_else(|| ctx.get_attr(inner, "list_index"))
                    .and_then(|a| a.as_int())
                    .unwrap_or(0);
                id = get_shave_queue_id_encoding(num_tiles, tile_index, list_index);
            }
            TaskQueueType::new(ExecutorKind::SHAVE_ACT, id)
        }
        ("VPUIP", "NNDMA")
        | ("VPUIP", "SyncDMA")
        | ("VPUIP", "EnqueueDMA")
        | ("VPUIP", "SkipDMA")
        | ("VPUIP", "FetchDMA")
        | ("VPUIP", "ConvertDMA")
        | ("VPUIP", "PermuteDMA")
        | ("VPUIP", "GatherDMA")
        | ("VPUIP", "ReadOnlyDMA")
        | ("VPUIP", "BarProgDMA")
        | ("VPUIP", "DecompressDMA")
        | ("VPUIP", "CompressDMA")
        | ("VPUIP", "PerAxisTileDMA")
        | ("VPUIP", "SpaceToDepthDMA")
        | ("VPUIP", "DepthToSpaceDMA")
        | ("VPUIP", "ExpandDMA")
        | ("VPUIP", "UpsamplingDMA") => {
            // task.cpp:113-117 dyn_cast<VPUIP::DMATypeOpInterface> — ANY
            // interface carrier classifies DMA_NN; the five ViewLike DMA
            // ops (ops.td:1318/1382/1445/2316/2380 — the round-7
            // DMA_VIEW_OPS members) were missing, leaving the layer-0
            // shared tiled-mask PerAxisTileDMA UNKNOWN in the handler's
            // direct-query fallback (the reference: DMA_NN:1 — CMX src)
            // task.cpp:122-125 (FetchDMAOp carries the same
            // DMATypeOpInterface — ops.td:2698-2712, getExecutorKind()
            // = DMA_NN)
            let port = ctx
                .get_attr(inner, "port")
                .and_then(|a| a.as_int())
                .unwrap_or(0);
            // ops_interfaces.cpp:534-551 getChannelType: on NPU40XX the
            // channel is DERIVED from the source operand's memory kind
            // (the channel attr overrides when set)
            let channel = match ctx.get_attr(inner, "channel").and_then(|a| a.as_int()) {
                Some(0) => DmaChannelType::DDR,
                Some(1) => DmaChannelType::CMX,
                _ => match ctx
                    .op(inner)
                    .operands
                    .first()
                    .map(|&v| ctx.value_type(v).mem_kind)
                {
                    Some(crate::vpux::ir::MemoryKind::DDR) => DmaChannelType::DDR,
                    Some(crate::vpux::ir::MemoryKind::CMX_NN) => DmaChannelType::CMX,
                    _ => DmaChannelType::NOT_SPECIFIED,
                },
            };
            TaskQueueType::new(
                ExecutorKind::DMA_NN,
                get_dma_queue_id_encoding(port, channel),
            )
        }
        _ => {
            // task.cpp:126-129 fallback
            TaskQueueType::new(get_executor_kind(ctx, task), 0)
        }
    }
}

/// VPURT::getTaskOpQueues (VPURT/utils/barrier_legalization_utils.cpp:36-51)
/// — FIFOs of task indices keyed by queue type, in IR order.
pub fn get_task_op_queues(
    ctx: &IrContext,
    func_body: crate::vpux::ir::BlockId,
    num_tiles: i64,
    target_executor_kind: Option<ExecutorKind>,
) -> BTreeMap<TaskQueueType, Vec<u32>> {
    let mut queues: BTreeMap<TaskQueueType, Vec<u32>> = BTreeMap::new();
    for op in ctx.walk_block(func_body) {
        let n = ctx.op(op).name.clone();
        if n.dialect != "VPURT" || n.op != "Task" {
            continue;
        }
        let q = get_task_queue_type(ctx, op, false, num_tiles);
        if let Some(t) = target_executor_kind {
            if t != q.exec_kind {
                continue;
            }
        }
        let ind = ctx
            .get_attr(op, "taskIndex")
            .and_then(|a| a.as_int())
            .unwrap_or(0) as u32;
        queues.entry(q).or_default().push(ind);
    }
    queues
}

//
// BarrierInfo
//

/// The config boundary (resources.cpp:186-196, NPU40XX defaults for the
/// 1-tile 0x643E device the goldens target; dmaPortNum =
/// min(numDPUGroups, MAX_DMA_PORTS_2), SHAVE_ACT per tile = 2,
/// isFifoPerShaveEngineEnabled per platform).
#[derive(Clone, Debug)]
pub struct QueueConfig {
    pub dma_port_num: usize,
    pub dpu_cluster_count: usize,
    pub num_tiles: i64,
    pub shave_executors_per_tile: usize,
    /// config::isFifoPerShaveEngineEnabled — false for the NPU40XX
    /// platform default (one SHAVE_ACT FIFO per tile).
    pub fifo_per_shave_engine: bool,
    /// VPUIP::getBarrierMaxSlotCount — BARR_MAX_SLOT_COUNT
    /// (arch37xx::PerBarrierSlotConstraint maxBarrierUsersCount = 256).
    pub barrier_max_slot_count: usize,
}

impl Default for QueueConfig {
    fn default() -> QueueConfig {
        QueueConfig {
            dma_port_num: 1,
            dpu_cluster_count: 1,
            num_tiles: 1,
            shave_executors_per_tile: 2,
            fifo_per_shave_engine: false,
            barrier_max_slot_count: 256,
        }
    }
}

/// barrier_info.hpp:104 BarrierInfo.
pub struct BarrierInfo {
    /// _func (None = the test/no-IR construction, barrier_info.cpp:37-39).
    func: Option<OpId>,
    /// _syncTaskAttrName ("sync-task", cpp:31).
    sync_task_attr_name: String,

    /// _allTaskOps / _allBarrierOps (IR order; index == position).
    all_task_ops: Vec<OpId>,
    all_barrier_ops: Vec<OpId>,

    /// _enableUnevenVariantSplit (cpp:2464-2466).
    enable_uneven_variant_split: bool,

    // Control graph split state (hpp:520-547).
    sync_tasks_ids: Vec<usize>,
    task_to_block_map: Vec<usize>,

    /// indexOf(barrier) 'is produced by' [task...].
    barrier_producer_map: Vec<TaskSet>,
    /// indexOf(barrier) 'is consumed by' [task...].
    barrier_consumer_map: Vec<TaskSet>,
    /// indexOf(task) 'waits for' [barrier...].
    task_wait_barriers: Vec<TaskSet>,
    /// indexOf(task) 'updates' [barrier...].
    task_update_barriers: Vec<TaskSet>,

    /// _temporaryBarrierDependencies: (barrierIdx, parentTask, childTask).
    temporary_barrier_dependencies: Vec<(usize, usize, usize)>,

    /// _taskQueueTypeMap: queue 'contains' task bit vector.
    task_queue_type_map: BTreeMap<TaskQueueType, BitVector>,

    /// _wlmTaskDependencies (producer, consumer), kept sorted.
    wlm_task_dependencies: Vec<(usize, usize)>,

    /// BarrierInfoTest hooks (hpp:552-570): the test ctor overrides
    /// getNumOfTasks/getBarrierMaxSlotCount/getNumOfSlotsUsedByTask.
    max_variant_count_per_barrier: Option<usize>,
    task_slots_override: Option<usize>,

    /// The config boundary (queue counts + barrier slot count).
    pub queue_config: QueueConfig,
}

impl BarrierInfo {
    //
    // Constructors — barrier_info.cpp:30-39
    //

    /// BarrierInfo(func) — builds all maps from the IR.
    pub fn new(ctx: &mut IrContext, func: OpId) -> BarrierInfo {
        let mut bi = BarrierInfo::empty();
        bi.func = Some(func);
        bi.sync_task_attr_name = "sync-task".to_string();
        bi.build_barrier_maps(ctx, func);
        bi
    }

    /// BarrierInfo() / BarrierInfoTest(barrierMaps) — the no-IR test
    /// construction (cpp:37-39, 3606-3674).
    pub fn empty() -> BarrierInfo {
        BarrierInfo {
            func: None,
            sync_task_attr_name: "sync-task".to_string(),
            all_task_ops: vec![],
            all_barrier_ops: vec![],
            enable_uneven_variant_split: false,
            sync_tasks_ids: vec![],
            task_to_block_map: vec![],
            barrier_producer_map: vec![],
            barrier_consumer_map: vec![],
            task_wait_barriers: vec![],
            task_update_barriers: vec![],
            temporary_barrier_dependencies: vec![],
            task_queue_type_map: BTreeMap::new(),
            wlm_task_dependencies: vec![],
            max_variant_count_per_barrier: None,
            task_slots_override: None,
            queue_config: QueueConfig::default(),
        }
    }

    /// BarrierInfoTest::initializeBarrierMaps (cpp:3610-3674).
    pub fn new_from_maps(maps: &BarrierInfoMaps) -> BarrierInfo {
        let mut bi = BarrierInfo::empty();
        bi.barrier_producer_map = maps
            .barrier_producer_map
            .iter()
            .map(|v| v.iter().copied().collect())
            .collect();
        bi.barrier_consumer_map = maps
            .barrier_consumer_map
            .iter()
            .map(|v| v.iter().copied().collect())
            .collect();
        bi.task_update_barriers = maps
            .task_update_barriers
            .iter()
            .map(|v| v.iter().copied().collect())
            .collect();
        bi.task_wait_barriers = maps
            .task_wait_barriers
            .iter()
            .map(|v| v.iter().copied().collect())
            .collect();
        bi.all_barrier_ops = vec![OpId(u32::MAX); maps.barrier_producer_map.len()];
        bi.all_task_ops = vec![OpId(u32::MAX); maps.task_update_barriers.len()];
        bi.sync_tasks_ids = maps.sync_tasks_ids.clone();
        if !bi.sync_tasks_ids.is_empty() {
            bi.build_task_block_map();
        }
        // setTaskQueueTypeMap (cpp:3650-3655)
        for (q, tasks) in &maps.task_queue_type_map {
            let mut bv = BitVector::new(bi.get_num_of_tasks());
            for &t in tasks {
                bv.set(t as usize);
            }
            bi.task_queue_type_map.insert(*q, bv);
        }
        bi
    }

    /// BarrierInfoTest::setWlmTaskDependencies (cpp:3657-3659).
    pub fn set_wlm_task_dependencies(&mut self, deps: Vec<(usize, usize)>) {
        self.wlm_task_dependencies = deps;
    }

    /// BarrierInfoTest::setMaxVariantCountPerBarrier (cpp:3661-3663).
    pub fn set_max_variant_count_per_barrier(&mut self, count: usize) {
        self.max_variant_count_per_barrier = Some(count);
    }

    /// BarrierInfoTest test-only slot override.
    pub fn set_task_slots_override(&mut self, slots: usize) {
        self.task_slots_override = Some(slots);
    }

    //
    // clearAttributes — cpp:44-56
    //
    pub fn clear_attributes(&self, ctx: &mut IrContext) {
        for &op in &self.all_task_ops {
            assert!(
                ctx.get_attr(op, "taskIndex").is_some(),
                "Remove: task index was not set for '{:?}' operation",
                ctx.op(op).name
            );
            ctx.set_attr(op, "taskIndex", Attribute::Opaque("".into()));
            ctx.op_mut(op).attrs.remove("taskIndex");
        }
        for &op in &self.all_barrier_ops {
            assert!(
                ctx.get_attr(op, "barrierIndex").is_some(),
                "Remove: barrier index was not set for '{:?}' operation",
                ctx.op(op).name
            );
            ctx.op_mut(op).attrs.remove("barrierIndex");
        }
    }

    //
    // getIndex / at-index — cpp:62-101
    //

    /// getIndex(TaskOp) (cpp:62-68).
    pub fn get_index_of_task(&self, ctx: &IrContext, task: OpId) -> u32 {
        ctx.get_attr(task, "taskIndex")
            .and_then(|a| a.as_int())
            .expect("Get: task index was not set") as u32
    }

    /// getIndex(BarrierOpInterface) (cpp:74-80).
    pub fn get_index_of_barrier(&self, ctx: &IrContext, barrier: OpId) -> u32 {
        ctx.get_attr(barrier, "barrierIndex")
            .and_then(|a| a.as_int())
            .expect("Get: barrier index was not set") as u32
    }

    /// getBarrierOpAtIndex (cpp:86-91).
    pub fn get_barrier_op_at_index(&self, idx: usize) -> OpId {
        assert!(
            self.all_barrier_ops.len() > idx,
            "Barrier: Invalid index '{idx}' for _allBarrierOps"
        );
        self.all_barrier_ops[idx]
    }

    /// getTaskOpAtIndex (cpp:97-101) — with the index-matching check.
    pub fn get_task_op_at_index(&self, ctx: &IrContext, idx: usize) -> OpId {
        assert!(
            self.get_num_of_tasks() > idx,
            "Task: Invalid index '{idx}' for _allTaskOps"
        );
        assert_eq!(
            self.get_index_of_task(ctx, self.all_task_ops[idx]) as usize,
            idx,
            "Task: Index not matching"
        );
        self.all_task_ops[idx]
    }

    //
    // Task queue map queries — cpp:103-225
    //

    /// isTaskQueueTypeInitialized (cpp:103-108).
    pub fn is_task_queue_type_initialized(&self, t: TaskQueueType) -> bool {
        if t.exec_kind == ExecutorKind::UNKNOWN {
            return false;
        }
        self.task_queue_type_map.contains_key(&t)
    }

    /// getTaskQueueType(taskInd) (cpp:110-119) — first queue containing
    /// the task (std::map order).
    pub fn get_task_queue_type(&self, task_ind: usize) -> TaskQueueType {
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        for (q, bv) in &self.task_queue_type_map {
            if bv.test(task_ind) {
                return *q;
            }
        }
        TaskQueueType::new(ExecutorKind::UNKNOWN, 0)
    }

    /// getNonEmptyTaskQueueTypes (cpp:121-131).
    pub fn get_non_empty_task_queue_types(&self) -> Vec<TaskQueueType> {
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        self.task_queue_type_map
            .iter()
            .filter(|(_, bv)| bv.any())
            .map(|(q, _)| *q)
            .collect()
    }

    /// getLastTaskForQueueType (cpp:133-145).
    pub fn get_last_task_for_queue_type(&self, t: TaskQueueType) -> usize {
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        let bv = self.task_queue_type_map.get(&t).unwrap_or_else(|| {
            panic!(
                "Task queue map not initialized for executor {:?}",
                t.exec_kind
            )
        });
        bv.find_last()
            .unwrap_or_else(|| panic!("No task for queue type {:?}:{}", t.exec_kind, t.id))
    }

    /// getPrevTaskOnQueue (cpp:147-158).
    pub fn get_prev_task_on_queue(&self, task_ind: usize, t: TaskQueueType) -> Option<usize> {
        assert!(
            self.get_num_of_tasks() > task_ind,
            "Task index '{task_ind}' out of range"
        );
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        self.task_queue_type_map
            .get(&t)
            .unwrap_or_else(|| {
                panic!(
                    "Task queue map not initialized for executor {:?}:{}",
                    t.exec_kind, t.id
                )
            })
            .find_prev(task_ind)
    }

    /// getNextTaskOnQueue (cpp:160-171).
    pub fn get_next_task_on_queue(&self, task_ind: usize, t: TaskQueueType) -> Option<usize> {
        assert!(
            self.get_num_of_tasks() > task_ind,
            "Task index '{task_ind}' out of range"
        );
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        self.task_queue_type_map
            .get(&t)
            .unwrap_or_else(|| {
                panic!(
                    "Task queue map not initialized for executor {:?}:{}",
                    t.exec_kind, t.id
                )
            })
            .find_next(task_ind)
    }

    /// getPrevTaskOnQueueWithWaitBar (cpp:176-196).
    pub fn get_prev_task_on_queue_with_wait_bar(
        &self,
        task_ind: usize,
        t: TaskQueueType,
    ) -> Option<usize> {
        assert!(
            self.get_num_of_tasks() > task_ind,
            "Task index '{task_ind}' out of range"
        );
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        let bv = self.task_queue_type_map.get(&t).unwrap_or_else(|| {
            panic!(
                "Task queue map not initialized for executor {:?}:{}",
                t.exec_kind, t.id
            )
        });
        let mut current = task_ind;
        loop {
            let prev = bv.find_prev(current)?;
            current = prev;
            if !self.task_wait_barriers[current].is_empty() {
                return Some(current);
            }
        }
    }

    /// getNextTaskOnQueueWithUpdateBar (cpp:201-225).
    pub fn get_next_task_on_queue_with_update_bar(
        &self,
        task_ind: usize,
        t: TaskQueueType,
    ) -> Option<usize> {
        assert!(
            self.get_num_of_tasks() > task_ind,
            "Task index '{task_ind}' out of range"
        );
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        let bv = self.task_queue_type_map.get(&t).unwrap_or_else(|| {
            panic!(
                "Task queue map not initialized for executor {:?}:{}",
                t.exec_kind, t.id
            )
        });
        let mut current = task_ind;
        loop {
            let next = bv.find_next(current)?;
            current = next;
            if !self.task_update_barriers[current].is_empty() {
                return Some(current);
            }
        }
    }

    //
    // Map accessors — cpp:227-411
    //

    /// getWaitBarriers (cpp:227-230).
    pub fn get_wait_barriers(&self, task_ind: usize) -> &TaskSet {
        assert!(
            task_ind <= self.task_wait_barriers.len(),
            "Task not found in _taskWaitBarriers, '{task_ind}'"
        );
        &self.task_wait_barriers[task_ind]
    }

    /// getUpdateBarriers (cpp:361-364).
    pub fn get_update_barriers(&self, task_ind: usize) -> &TaskSet {
        assert!(
            task_ind < self.task_update_barriers.len(),
            "Task not found in _taskUpdateBarriers, '{task_ind}'"
        );
        &self.task_update_barriers[task_ind]
    }

    /// getBarrierProducers (cpp:370-374).
    pub fn get_barrier_producers(&self, barrier_ind: usize) -> &TaskSet {
        assert!(
            barrier_ind < self.barrier_producer_map.len(),
            "Barrier not found in _barrierProducerMap, '{barrier_ind}'"
        );
        &self.barrier_producer_map[barrier_ind]
    }

    /// getBarrierConsumers (cpp:380-384).
    pub fn get_barrier_consumers(&self, barrier_ind: usize) -> &TaskSet {
        assert!(
            barrier_ind < self.barrier_consumer_map.len(),
            "Barrier not found in _barrierConsumerMap, '{barrier_ind}'"
        );
        &self.barrier_consumer_map[barrier_ind]
    }

    /// getBarriersUsers (cpp:386-393).
    pub fn get_barriers_users(&self, barrier_inds: &std::collections::BTreeSet<i64>) -> TaskSet {
        let mut users = TaskSet::new();
        for &bi in barrier_inds {
            let bi = bi as usize;
            users.extend(self.get_barrier_producers(bi).iter().copied());
            users.extend(self.get_barrier_consumers(bi).iter().copied());
        }
        users
    }

    //
    // Slot counts — cpp:417-495
    //

    /// getNumOfSlotsUsed(TaskOp) (cpp:417-455) — the barrier variant-slot
    /// count of a task. Static in C++; here a free-standing fn over the
    /// arena since it only reads the task's IR.
    pub fn get_num_of_slots_used(ctx: &IrContext, task: OpId) -> usize {
        match get_executor_kind(ctx, task) {
            ExecutorKind::DPU => {
                // cpp:437-443 — on NPU4+ (>= NPU40XX, single DPU per tile)
                // only the first/last variant of an invariant touches a
                // barrier (VPUIP::supportsPerVariantBarrierConfiguration,
                // utils.cpp:157-163).
                1
            }
            ExecutorKind::SHAVE_ACT => {
                // cpp:445-451 — the number of SwKernelRun ops in the body.
                let body = ctx.exec_body_block(task);
                ctx.block(body)
                    .ops
                    .iter()
                    .filter(|&&op| {
                        let n = &ctx.op(op).name;
                        n.dialect == "VPUIP" && (n.op == "SwKernelRun" || n.op == "SwKernel")
                    })
                    .count()
                    .max(1)
            }
            ExecutorKind::DMA_NN => 1,
            ExecutorKind::UNKNOWN => 1,
            _ => panic!("Unsupported executor"),
        }
    }

    /// getNumOfSlotsUsedByTask (cpp:457-459) — with the test override.
    pub fn get_num_of_slots_used_by_task(&self, ctx: &IrContext, task: OpId) -> usize {
        if let Some(s) = self.task_slots_override {
            return s;
        }
        BarrierInfo::get_num_of_slots_used(ctx, task)
    }

    /// getNumOfSlotsUsedByTask by index (the form the slot-count
    /// arithmetic in the optimization passes uses).
    fn slots_of_task(&self, ctx: &IrContext, task_ind: usize) -> usize {
        if let Some(s) = self.task_slots_override {
            return s;
        }
        let op = self.all_task_ops[task_ind];
        BarrierInfo::get_num_of_slots_used(ctx, op)
    }

    /// getProducerSlotCount (cpp:465-471).
    pub fn get_producer_slot_count(&self, ctx: &IrContext, barrier_ind: usize) -> usize {
        self.get_barrier_producers(barrier_ind)
            .iter()
            .map(|&p| self.slots_of_task(ctx, p))
            .sum()
    }

    /// getConsumerSlotCount (cpp:477-483).
    pub fn get_consumer_slot_count(&self, ctx: &IrContext, barrier_ind: usize) -> usize {
        self.get_barrier_consumers(barrier_ind)
            .iter()
            .map(|&c| self.slots_of_task(ctx, c))
            .sum()
    }

    /// getNumOfBarrierOps (cpp:489-491).
    pub fn get_num_of_barrier_ops(&self) -> usize {
        self.all_barrier_ops.len()
    }

    /// getBarrierMaxSlotCount (cpp:493-495) — BARR_MAX_SLOT_COUNT with the
    /// BarrierInfoTest override (cpp:3667-3671).
    pub fn get_barrier_max_slot_count(&self) -> usize {
        self.max_variant_count_per_barrier
            .unwrap_or(self.queue_config.barrier_max_slot_count)
    }

    /// getNumOfTasks() (cpp:501-503).
    pub fn get_num_of_tasks(&self) -> usize {
        self.all_task_ops.len()
    }

    /// getNumOfTasks(executorKind) (cpp:505-515).
    pub fn get_num_of_tasks_of_kind(&self, kind: ExecutorKind) -> usize {
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        self.task_queue_type_map
            .iter()
            .filter(|(q, _)| q.exec_kind == kind)
            .map(|(_, bv)| bv.count())
            .sum()
    }

    //
    // Block/geometry queries — cpp:534-598, 2088-2124
    //

    /// getBarriersForTaskBlock (cpp:534-566).
    pub fn get_barriers_for_task_block(
        &self,
        block_ind: usize,
        block_start_sync_point: bool,
        block_end_sync_point: bool,
        update_barriers: bool,
    ) -> Vec<usize> {
        assert!(
            block_ind < self.get_control_graph_block_count(),
            "Invalid task block index ({block_ind})"
        );
        let (block_start_ind, block_end_ind) = self.get_control_graph_block_task_range(
            block_ind,
            block_start_sync_point,
            block_end_sync_point,
        );

        let total_bars = self.get_num_of_barrier_ops() + self.temporary_barrier_dependencies.len();
        let mut barrier_ind = BitVector::new(total_bars);
        for task_ind in block_start_ind..=block_end_ind {
            let bars = if update_barriers {
                &self.task_update_barriers[task_ind]
            } else {
                &self.task_wait_barriers[task_ind]
            };
            for &b in bars {
                barrier_ind.set(b);
            }
        }
        barrier_ind.set_bits().collect()
    }

    /// getControlGraphBlockIndex (cpp:568-575).
    pub fn get_control_graph_block_index(&self, task_ind: usize) -> usize {
        if self.sync_tasks_ids.is_empty() {
            return 0;
        }
        assert!(
            task_ind < self.task_to_block_map.len(),
            "Task index '{task_ind}' out of range. Needs to be < '{}'",
            self.task_to_block_map.len()
        );
        self.task_to_block_map[task_ind]
    }

    /// getBarrierBlockIndex (cpp:577-583).
    pub fn get_barrier_block_index(&self, bar_ind: usize) -> usize {
        let last_producer = self.get_barrier_latest_producer(bar_ind);
        if self.is_sync_point(last_producer) {
            return self.get_control_graph_block_index(last_producer) + 1;
        }
        self.get_control_graph_block_index(last_producer)
    }

    /// getControlGraphSyncPoint (cpp:585-588).
    pub fn get_control_graph_sync_point(&self, task_ind: usize) -> Option<usize> {
        let block = self.get_control_graph_block_index(task_ind);
        self.get_control_graph_sync_point_for_block(block)
    }

    /// getControlGraphSyncPointForBlock (cpp:590-595).
    pub fn get_control_graph_sync_point_for_block(&self, block_ind: usize) -> Option<usize> {
        self.sync_tasks_ids.get(block_ind).copied()
    }

    /// getControlGraphBlockCount (cpp:2103-2105).
    pub fn get_control_graph_block_count(&self) -> usize {
        self.sync_tasks_ids.len() + 1
    }

    /// getControlGraphBlockTaskRange (cpp:2107-2124).
    pub fn get_control_graph_block_task_range(
        &self,
        block_ind: usize,
        block_start_sync_point: bool,
        block_end_sync_point: bool,
    ) -> (usize, usize) {
        assert!(
            block_ind < self.get_control_graph_block_count(),
            "Invalid task block index ({block_ind})"
        );
        let block_start_ind = if block_ind == 0 {
            0
        } else if block_start_sync_point {
            self.sync_tasks_ids[block_ind - 1]
        } else {
            self.sync_tasks_ids[block_ind - 1] + 1
        };
        let block_end_ind = if block_ind == self.get_control_graph_block_count() - 1 {
            self.get_num_of_tasks() - 1
        } else if block_end_sync_point {
            self.sync_tasks_ids[block_ind]
        } else {
            self.sync_tasks_ids[block_ind] - 1
        };
        (block_start_ind, block_end_ind)
    }

    /// isSyncPoint (cpp:2088-2101).
    pub fn is_sync_point(&self, task_idx: usize) -> bool {
        let n = self.get_num_of_tasks();
        assert!(
            task_idx < n,
            "Requested task index ({task_idx}) is too large for the number of tasks ({n})"
        );
        if self.sync_tasks_ids.is_empty() || task_idx == n - 1 {
            return false;
        }
        assert_eq!(
            self.task_to_block_map.len(),
            n,
            "_taskToBlockMap was not initialized (size {}) for {n} tasks.",
            self.task_to_block_map.len()
        );
        self.task_to_block_map[task_idx + 1] != self.task_to_block_map[task_idx]
    }

    /// getPreviousBlockSyncPoint (cpp:1917-1925).
    pub fn get_previous_block_sync_point(&self, task_ind: usize) -> Option<usize> {
        let block = self.get_control_graph_block_index(task_ind);
        if block == 0 {
            None
        } else if block == self.sync_tasks_ids.len() {
            self.sync_tasks_ids.last().copied()
        } else {
            Some(self.sync_tasks_ids[block - 1])
        }
    }

    /// getNextBlockSyncPoint (cpp:1927-1933).
    pub fn get_next_block_sync_point(&self, task_ind: usize) -> Option<usize> {
        let block = self.get_control_graph_block_index(task_ind);
        if block + 1 >= self.sync_tasks_ids.len() {
            return None;
        }
        Some(self.sync_tasks_ids[block + 1])
    }

    //
    // canBarProducersControlBarConsumers — cpp:601-640
    //
    fn can_bar_producers_control_bar_consumers(
        &self,
        ctx: &IrContext,
        producers: &TaskSet,
        consumers: &TaskSet,
        orig_wait_barriers_map: &[TaskSet],
    ) -> bool {
        if consumers.is_empty() {
            return true;
        }
        if producers.is_empty() {
            return false;
        }

        let have_dma_executor_type = |tasks: &TaskSet| -> bool {
            self.have_same_executor_kind(ctx, tasks) == Some(ExecutorKind::DMA_NN)
        };

        // cpp:619-631 — the deliberate simplification: only DMA-type
        // producer/consumer sets may be merged past each other.
        if !have_dma_executor_type(consumers) {
            return false;
        }
        if !have_dma_executor_type(producers) {
            return false;
        }

        if *producers.iter().max().unwrap() >= *consumers.iter().min().unwrap() {
            return false;
        }

        let any_producer_can_run_parallel_with_consumer = producers.iter().any(|&producer| {
            consumers.iter().any(|&consumer| {
                orig_wait_barriers_map[producer] == orig_wait_barriers_map[consumer]
            })
        });
        !any_producer_can_run_parallel_with_consumer
    }

    //
    // buildBarrierMaps — cpp:646-714
    //
    fn build_barrier_maps(&mut self, ctx: &mut IrContext, func: OpId) {
        let func_block = ctx.exec_body_block(func);

        for op in ctx.walk_block(func_block) {
            let n = ctx.op(op).name.clone();
            if n.dialect == "VPURT" && n.op == "Task" {
                self.all_task_ops.push(op);
            } else if n.dialect == "VPURT"
                && (n.op == "DeclareVirtualBarrier" || n.op == "ConfigureBarrier")
            {
                self.all_barrier_ops.push(op);
            }
        }

        let num_tasks = self.get_num_of_tasks();
        self.task_wait_barriers = vec![TaskSet::new(); num_tasks];
        self.task_update_barriers = vec![TaskSet::new(); num_tasks];
        self.barrier_consumer_map = vec![TaskSet::new(); self.all_barrier_ops.len()];
        self.barrier_producer_map = vec![TaskSet::new(); self.all_barrier_ops.len()];

        // assign an index to barrier ops and check all barrier users are
        // TaskOps (cpp:668-688)
        for (i, &barrier_op) in self.all_barrier_ops.iter().enumerate() {
            ctx.set_attr(
                barrier_op,
                "barrierIndex",
                Attribute::Int {
                    value: i as i64,
                    width: 32,
                },
            );
            let barrier_val = ctx.op(barrier_op).results[0];
            for &user in &ctx.value(barrier_val).uses {
                let n = ctx.op(user.op).name.clone();
                assert!(
                    n.dialect == "VPURT" && n.op == "Task",
                    "Got non-TaskOp barrier user '{n}'"
                );
            }
        }

        // assign an index to task ops and detect sync tasks (cpp:690-698)
        for (i, &task_op) in self.all_task_ops.iter().enumerate() {
            ctx.set_attr(
                task_op,
                "taskIndex",
                Attribute::Int {
                    value: i as i64,
                    width: 32,
                },
            );
            if ctx.get_attr(task_op, &self.sync_task_attr_name).is_some() {
                self.sync_tasks_ids.push(i);
            }
        }

        // build block map if control graph split is detected (cpp:700-711)
        if !self.sync_tasks_ids.is_empty() {
            self.build_task_block_map();
        }

        // fill barriers map of TaskOps (cpp:713-714)
        let tasks = self.all_task_ops.clone();
        for task_op in tasks {
            self.add_task_op(ctx, task_op);
        }
    }

    /// buildTaskBlockMap (cpp:716-736).
    fn build_task_block_map(&mut self) {
        assert!(
            !self.sync_tasks_ids.is_empty(),
            "Control graph split was not detected. Building task block map is not necessary."
        );
        let n_tasks = self.get_num_of_tasks();
        self.task_to_block_map = vec![0; n_tasks];

        let mut block_start_ind = 0;
        let mut block_ind = 0;
        for &sync_task_ind in &self.sync_tasks_ids {
            for task_ind in block_start_ind..=sync_task_ind {
                self.task_to_block_map[task_ind] = block_ind;
            }
            block_ind += 1;
            block_start_ind = sync_task_ind + 1;
        }
        for task_ind in block_start_ind..n_tasks {
            self.task_to_block_map[task_ind] = block_ind;
        }
    }

    //
    // Producer/consumer mutation — cpp:742-935
    //

    /// addConsumer (cpp:742-750).
    pub fn add_consumer(&mut self, barrier_ind: usize, task_ind: usize) {
        self.barrier_consumer_map[barrier_ind].insert(task_ind);
        self.task_wait_barriers[task_ind].insert(barrier_ind);
    }

    /// addConsumers (cpp:756-761).
    pub fn add_consumers(&mut self, barrier_ind: usize, task_inds: &TaskSet) {
        for &task_ind in task_inds {
            self.barrier_consumer_map[barrier_ind].insert(task_ind);
            self.task_wait_barriers[task_ind].insert(barrier_ind);
        }
    }

    /// addProducer (cpp:767-775).
    pub fn add_producer(&mut self, barrier_ind: usize, task_ind: usize) {
        self.barrier_producer_map[barrier_ind].insert(task_ind);
        self.task_update_barriers[task_ind].insert(barrier_ind);
    }

    /// addProducers (cpp:781-786).
    pub fn add_producers(&mut self, barrier_ind: usize, task_inds: &TaskSet) {
        for &task_ind in task_inds {
            self.barrier_producer_map[barrier_ind].insert(task_ind);
            self.task_update_barriers[task_ind].insert(barrier_ind);
        }
    }

    /// removeProducers (cpp:791-804).
    pub fn remove_producers(&mut self, barrier_ind: usize, task_inds: &TaskSet) {
        for &task_ind in task_inds {
            self.barrier_producer_map[barrier_ind].remove(&task_ind);
            self.task_update_barriers[task_ind].remove(&barrier_ind);
        }
    }

    /// removeConsumers (cpp:806-819).
    pub fn remove_consumers(&mut self, barrier_ind: usize, task_inds: &TaskSet) {
        for &task_ind in task_inds {
            self.barrier_consumer_map[barrier_ind].remove(&task_ind);
            self.task_wait_barriers[task_ind].remove(&barrier_ind);
        }
    }

    /// removeProducer (cpp:911-922).
    pub fn remove_producer(&mut self, barrier_ind: usize, task_ind: usize) {
        self.barrier_producer_map[barrier_ind].remove(&task_ind);
        self.task_update_barriers[task_ind].remove(&barrier_ind);
    }

    /// removeConsumer (cpp:924-935).
    pub fn remove_consumer(&mut self, barrier_ind: usize, task_ind: usize) {
        self.barrier_consumer_map[barrier_ind].remove(&task_ind);
        self.task_wait_barriers[task_ind].remove(&barrier_ind);
    }

    /// addTaskOp (cpp:822-839) — fill a task's wait/update maps from its
    /// IR operand segments.
    fn add_task_op(&mut self, ctx: &IrContext, task_op: OpId) {
        let task_ind = self.get_index_of_task(ctx, task_op) as usize;
        let (wait, update) = task_barrier_operands(ctx, task_op);
        for w in wait {
            let barrier_op = ctx
                .defining_op(w)
                .expect("Invalid wait barrier — operand has no defining op");
            self.add_consumer(
                self.get_index_of_barrier(ctx, barrier_op) as usize,
                task_ind,
            );
        }
        for u in update {
            let barrier_op = ctx
                .defining_op(u)
                .expect("Invalid update barrier — operand has no defining op");
            self.add_producer(
                self.get_index_of_barrier(ctx, barrier_op) as usize,
                task_ind,
            );
        }
    }

    /// addNewBarrier (cpp:845-855) — the IR-mutating form: creates the
    /// DeclareVirtualBarrierOp before `insert_before` in the task's block
    /// (OpBuilder insertion points in the reference: splitControlGraph/
    /// splitBarrier*/linkTasks all insert at a task or barrier op).
    pub fn add_new_barrier(&mut self, ctx: &mut IrContext, insert_before: Option<OpId>) -> usize {
        let barrier_ind = self.all_barrier_ops.len();
        let block = match insert_before {
            Some(op) => ctx.op(op).block.expect("insert-before op has no block"),
            None => ctx.exec_body_block(self.func.expect("BarrierInfo has no func")),
        };
        let barrier_op = {
            let mut b = crate::vpux::ir::OpBuilder::new(ctx);
            let ty = crate::vpux::ir::types::NdType::new(
                crate::vpux::ir::types::Shape(vec![1]),
                crate::vpux::ir::types::DimsOrder::C,
                crate::vpux::ir::types::ElemType::F16,
                crate::vpux::ir::types::MemoryKind::DDR,
            );
            b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![ty],
                block,
            )
        };
        if let Some(before) = insert_before {
            // move the freshly appended op to before `before`
            let block_ops = &mut ctx.blocks[block.0 as usize].ops;
            if let Some(pos) = block_ops.iter().position(|&o| o == before) {
                let last = block_ops.len() - 1;
                block_ops.swap(pos, last);
                let last = block_ops.len() - 1;
                block_ops.insert(pos, block_ops[last]);
                block_ops.remove(last + 1);
                block_ops.truncate(last + 1);
                // fix ordering: after swap+insert+remove the op now sits at pos
            }
        }
        ctx.set_attr(
            barrier_op,
            "barrierIndex",
            Attribute::Int {
                value: barrier_ind as i64,
                width: 32,
            },
        );
        self.all_barrier_ops.push(barrier_op);
        self.barrier_consumer_map.push(TaskSet::new());
        self.barrier_producer_map.push(TaskSet::new());
        barrier_ind
    }

    /// addNewTaskOp (cpp:861-873).
    pub fn add_new_task_op(&mut self, ctx: &mut IrContext, task_op: OpId) -> usize {
        let task_op_idx = self.get_num_of_tasks();
        ctx.set_attr(
            task_op,
            "taskIndex",
            Attribute::Int {
                value: task_op_idx as i64,
                width: 32,
            },
        );
        self.all_task_ops.push(task_op);
        self.task_update_barriers.push(TaskSet::new());
        self.task_wait_barriers.push(TaskSet::new());
        task_op_idx
    }

    /// setWaitBarriers (cpp:879-889).
    pub fn set_wait_barriers(&mut self, task_ind: usize, barriers: &TaskSet) {
        let old: Vec<usize> = self.task_wait_barriers[task_ind].iter().copied().collect();
        for barrier_ind in old {
            self.barrier_consumer_map[barrier_ind].remove(&task_ind);
        }
        for &barrier_ind in barriers {
            self.barrier_consumer_map[barrier_ind].insert(task_ind);
        }
        self.task_wait_barriers[task_ind] = barriers.clone();
    }

    /// setUpdateBarriers (cpp:895-905).
    pub fn set_update_barriers(&mut self, task_ind: usize, barriers: &TaskSet) {
        let old: Vec<usize> = self.task_update_barriers[task_ind]
            .iter()
            .copied()
            .collect();
        for barrier_ind in old {
            self.barrier_producer_map[barrier_ind].remove(&task_ind);
        }
        for &barrier_ind in barriers {
            self.barrier_producer_map[barrier_ind].insert(task_ind);
        }
        self.task_update_barriers[task_ind] = barriers.clone();
    }

    /// resetBarrier (cpp:938-978).
    pub fn reset_barrier(&mut self, barrier_ind: usize) {
        let producers: Vec<usize> = self.barrier_producer_map[barrier_ind]
            .iter()
            .copied()
            .collect();
        for task_ind in producers {
            self.task_update_barriers[task_ind].remove(&barrier_ind);
        }
        self.barrier_producer_map[barrier_ind].clear();

        let consumers: Vec<usize> = self.barrier_consumer_map[barrier_ind]
            .iter()
            .copied()
            .collect();
        for task_ind in consumers {
            self.task_wait_barriers[task_ind].remove(&barrier_ind);
        }
        self.barrier_consumer_map[barrier_ind].clear();
    }

    //
    // splitControlGraphToBlocks — cpp:980-1391
    //

    /// The 7-step control-graph split at caller-provided sync points.
    pub fn split_control_graph_to_blocks(
        &mut self,
        ctx: &mut IrContext,
        sync_point_task_indices: &[usize],
    ) {
        assert!(
            self.sync_tasks_ids.is_empty(),
            "Partitioning on control graph was already performed, current size - {}",
            if self.sync_tasks_ids.is_empty() {
                0
            } else {
                self.sync_tasks_ids[0] + 1
            }
        );

        let tasks_size = self.get_num_of_tasks();
        for (i, &sync_task_ind) in sync_point_task_indices.iter().enumerate() {
            assert!(
                sync_task_ind < tasks_size - 1,
                "Sync task index '{sync_task_ind}' is invalid for task count '{tasks_size}' (last task cannot be sync)"
            );
            if i > 0 {
                assert!(
                    sync_point_task_indices[i - 1] < sync_task_ind,
                    "Sync points must be strictly increasing"
                );
            }
        }

        let get_task_block_ind = |task_ind: usize| -> usize {
            sync_point_task_indices.partition_point(|&x| x < task_ind)
        };
        let get_sync_task_for_block =
            |block_ind: usize| -> Option<usize> { sync_point_task_indices.get(block_ind).copied() };
        let get_prev_sync_task_for_block = |block_ind: usize| -> Option<usize> {
            if block_ind == 0 || block_ind - 1 >= sync_point_task_indices.len() {
                None
            } else {
                Some(sync_point_task_indices[block_ind - 1])
            }
        };
        // local isSyncPoint (graph split not finished yet, cpp:1015-1019)
        let is_sync_point_local = |task_idx: usize| -> bool {
            if task_idx == tasks_size - 1 {
                return false;
            }
            sync_point_task_indices.binary_search(&task_idx).is_ok()
        };

        let barriers_count = self.all_barrier_ops.len();
        let mut sync_task_wait_and_update_barrier_ind_map: BTreeMap<usize, (usize, usize)> =
            BTreeMap::new();

        // STEP 1 (cpp:1042-1074): explicit sync-task wait + update barriers
        for (sync_ordinal, &sync_task_ind) in sync_point_task_indices.iter().enumerate() {
            let block_start_task_ind = if sync_ordinal == 0 {
                0
            } else {
                sync_point_task_indices[sync_ordinal - 1] + 1
            };
            let insertion_op = self.all_task_ops[block_start_task_ind];

            let wait_bar_ind = self.add_new_barrier(ctx, Some(insertion_op));
            self.add_consumer(wait_bar_ind, sync_task_ind);

            let update_bar_ind = self.add_new_barrier(ctx, Some(self.all_task_ops[sync_task_ind]));
            self.add_producer(update_bar_ind, sync_task_ind);

            sync_task_wait_and_update_barrier_ind_map
                .insert(sync_task_ind, (wait_bar_ind, update_bar_ind));
        }

        let mut last_task_with_no_update_bar_for_queue_in_block_map: BTreeMap<
            TaskQueueType,
            usize,
        > = BTreeMap::new();
        let mut first_task_with_no_wait_bar_for_queue_in_block_map: BTreeMap<TaskQueueType, usize> =
            BTreeMap::new();

        // STEP 2 (cpp:1076-1145): queue-first/last tasks without barriers
        for task_ind in 0..tasks_size {
            let task_block_ind = get_task_block_ind(task_ind);
            let sync_task_ind_opt = get_sync_task_for_block(task_block_ind);
            let sync_task_ind = sync_task_ind_opt.unwrap_or(tasks_size);

            if sync_task_ind_opt.is_some() {
                if task_ind == sync_task_ind {
                    let sync_task_wait_bar_ind =
                        sync_task_wait_and_update_barrier_ind_map[&sync_task_ind].0;
                    let to_link: Vec<usize> = last_task_with_no_update_bar_for_queue_in_block_map
                        .values()
                        .copied()
                        .collect();
                    for t in to_link {
                        self.add_producer(sync_task_wait_bar_ind, t);
                    }
                    last_task_with_no_update_bar_for_queue_in_block_map.clear();
                } else if self.task_update_barriers[task_ind].is_empty() {
                    let task_op = self.all_task_ops[task_ind];
                    let task_queue_type =
                        get_task_queue_type(ctx, task_op, false, self.queue_config.num_tiles);
                    last_task_with_no_update_bar_for_queue_in_block_map
                        .insert(task_queue_type, task_ind);
                }
            }

            if task_block_ind > 0 {
                if task_ind == sync_task_ind || task_ind == tasks_size - 1 {
                    let prev_sync_task_ind = get_prev_sync_task_for_block(task_block_ind)
                        .expect("Missing previous sync task for block");
                    let prev_sync_task_update_bar_ind =
                        sync_task_wait_and_update_barrier_ind_map[&prev_sync_task_ind].1;
                    let to_link: Vec<usize> = first_task_with_no_wait_bar_for_queue_in_block_map
                        .values()
                        .copied()
                        .collect();
                    for t in to_link {
                        self.add_consumer(prev_sync_task_update_bar_ind, t);
                    }
                    first_task_with_no_wait_bar_for_queue_in_block_map.clear();
                } else if self.task_wait_barriers[task_ind].is_empty() {
                    let task_op = self.all_task_ops[task_ind];
                    let task_queue_type =
                        get_task_queue_type(ctx, task_op, false, self.queue_config.num_tiles);
                    first_task_with_no_wait_bar_for_queue_in_block_map
                        .entry(task_queue_type)
                        .or_insert(task_ind);
                }
            }
        }

        let get_set_with_no_sync_tasks = |task_set: &TaskSet| -> TaskSet {
            task_set
                .iter()
                .copied()
                .filter(|&t| !is_sync_point_local(t))
                .collect()
        };

        // STEP 3 (cpp:1163-1339): split long dependencies through sync points
        for bar_ind in 0..barriers_count {
            assert!(
                !self.barrier_producer_map[bar_ind].is_empty(),
                "Barrier has no producers"
            );
            assert!(
                !self.barrier_consumer_map[bar_ind].is_empty(),
                "Barrier has no consumers"
            );

            let mut bar_prod_block_tasks_map: BTreeMap<usize, TaskSet> = BTreeMap::new();
            for &task_ind in &self.barrier_producer_map[bar_ind] {
                let b = get_task_block_ind(task_ind);
                bar_prod_block_tasks_map
                    .entry(b)
                    .or_default()
                    .insert(task_ind);
            }
            let mut bar_cons_block_tasks_map: BTreeMap<usize, TaskSet> = BTreeMap::new();
            for &task_ind in &self.barrier_consumer_map[bar_ind] {
                let b = get_task_block_ind(task_ind);
                bar_cons_block_tasks_map
                    .entry(b)
                    .or_default()
                    .insert(task_ind);
            }

            let mut blocks: BTreeSet<usize> = BTreeSet::new();
            blocks.extend(bar_prod_block_tasks_map.keys().copied());
            blocks.extend(bar_cons_block_tasks_map.keys().copied());
            if blocks.len() < 2 {
                continue;
            }

            let bar_block_id = *bar_prod_block_tasks_map
                .keys()
                .min()
                .unwrap()
                .min(bar_cons_block_tasks_map.keys().min().unwrap());

            for (&block_id, prod_tasks) in &bar_prod_block_tasks_map {
                if block_id == bar_block_id {
                    continue;
                }
                self.remove_producers(bar_ind, prod_tasks);

                let is_last_prod_block = block_id
                    == *bar_prod_block_tasks_map.keys().last().unwrap()
                    && !bar_cons_block_tasks_map.contains_key(&block_id);
                if !is_last_prod_block {
                    if let Some(next_sync_task_ind) = get_sync_task_for_block(block_id) {
                        let sync_task_wait_bar_ind =
                            sync_task_wait_and_update_barrier_ind_map[&next_sync_task_ind].0;
                        let no_sync = get_set_with_no_sync_tasks(prod_tasks);
                        self.add_producers(sync_task_wait_bar_ind, &no_sync);
                    }
                } else {
                    // last block produced by this barrier + consumers in
                    // this block: new barrier for the remaining deps
                    let task_op = self.all_task_ops[*prod_tasks.iter().next().unwrap()];
                    let new_bar_ind = self.add_new_barrier(ctx, Some(task_op));
                    self.add_producers(new_bar_ind, prod_tasks);
                    self.add_consumers(new_bar_ind, &bar_cons_block_tasks_map[&block_id]);
                }

                let sync_task_ind = get_prev_sync_task_for_block(block_id)
                    .expect("Missing previous sync task for block");
                let sync_task_upd_bar_ind =
                    sync_task_wait_and_update_barrier_ind_map[&sync_task_ind].1;
                let no_sync = get_set_with_no_sync_tasks(prod_tasks);
                self.add_consumers(sync_task_upd_bar_ind, &no_sync);
            }

            for (&block_id, cons_tasks) in &bar_cons_block_tasks_map {
                if block_id == bar_block_id {
                    continue;
                }
                self.remove_consumers(bar_ind, cons_tasks);
            }

            let bar_sync_task_ind_opt = get_sync_task_for_block(bar_block_id);
            let bar_sync_task_ind = match bar_sync_task_ind_opt {
                Some(t) => t,
                None => continue,
            };

            if *self.barrier_producer_map[bar_ind].iter().min().unwrap() != bar_sync_task_ind {
                self.remove_producer(bar_ind, bar_sync_task_ind);
                self.add_consumer(bar_ind, bar_sync_task_ind);
            }

            for (&block_id, cons_tasks) in &bar_cons_block_tasks_map {
                if block_id == bar_block_id {
                    continue;
                }
                let sync_task_ind = get_prev_sync_task_for_block(block_id)
                    .expect("Missing previous sync task for block");
                let sync_task_upd_bar_ind =
                    sync_task_wait_and_update_barrier_ind_map[&sync_task_ind].1;
                let no_sync = get_set_with_no_sync_tasks(cons_tasks);
                self.add_consumers(sync_task_upd_bar_ind, &no_sync);
            }
        }

        // STEP 4 (cpp:1341-1356): chain the sync tasks
        for sync_ordinal in 1..sync_point_task_indices.len() {
            let sync_task_ind = sync_point_task_indices[sync_ordinal - 1];
            let next_sync_task_ind = sync_point_task_indices[sync_ordinal];
            let sync_task_update_bar_ind =
                sync_task_wait_and_update_barrier_ind_map[&sync_task_ind].1;
            self.add_consumer(sync_task_update_bar_ind, next_sync_task_ind);
        }

        // STEP 5 (cpp:1358-1387): sanitize after STEP 3
        for bar_ind in 0..barriers_count {
            if self.barrier_consumer_map[bar_ind].is_empty()
                && !self.barrier_producer_map[bar_ind].is_empty()
            {
                let producers: Vec<usize> =
                    self.barrier_producer_map[bar_ind].iter().copied().collect();
                for task_ind in producers {
                    let task_block_ind = get_task_block_ind(task_ind);
                    if let Some(sync_task_ind) = get_sync_task_for_block(task_block_ind) {
                        if task_ind != sync_task_ind {
                            let sync_task_wait_bar_ind =
                                sync_task_wait_and_update_barrier_ind_map[&sync_task_ind].0;
                            self.add_producer(sync_task_wait_bar_ind, task_ind);
                        }
                    }
                }
                self.reset_barrier(bar_ind);
            }
            if self.barrier_producer_map[bar_ind].is_empty() {
                assert!(
                    self.barrier_consumer_map[bar_ind].is_empty(),
                    "Barrier {bar_ind} has no producers but has consumers"
                );
            }
        }

        // STEP 6 (cpp:1389-1401): remove unused sync barriers
        // NOTE: faithful to the reference's own bug — both .second reads
        // (cpp:1396-1397) use the WAIT barrier index twice.
        for (_, &(wait_bar_ind, update_bar_ind)) in &sync_task_wait_and_update_barrier_ind_map {
            if self.barrier_producer_map[wait_bar_ind].is_empty() {
                self.reset_barrier(wait_bar_ind);
            }
            if self.barrier_consumer_map[update_bar_ind].is_empty() {
                self.reset_barrier(update_bar_ind);
            }
        }

        // STEP 7 (cpp:1403-1409): mark sync tasks with the attribute
        for &sync_task_ind in sync_point_task_indices {
            let sync_task_op = self.all_task_ops[sync_task_ind];
            ctx.set_attr(sync_task_op, &self.sync_task_attr_name, Attribute::Unit);
        }
    }

    //
    // verifyControlGraphSplit — cpp:1480-1683
    //

    /// verifyControlGraphSplit (cpp:1480-1683). The queue-map rebuild path
    /// (`_func != nullptr`, cpp:1558-1566) is the IR construction — in the
    /// arena it rebuilds from the task ops; kept 1:1.
    pub fn verify_control_graph_split(&mut self, ctx: &IrContext) -> bool {
        if self.sync_tasks_ids.is_empty() {
            return true;
        }

        let first_block_size = self.sync_tasks_ids[0] + 1;
        for i in 1..self.sync_tasks_ids.len() {
            let next_block_size = self.sync_tasks_ids[i] - self.sync_tasks_ids[i - 1];
            assert!(next_block_size != 0, "Detected 0-sized task block");
            let _ = (first_block_size, next_block_size);
        }

        let get_sync_task_ind = |block_ind: usize| -> usize {
            if block_ind == self.sync_tasks_ids.len() {
                self.get_num_of_tasks() - 1
            } else {
                self.sync_tasks_ids[block_ind]
            }
        };

        for task_ind in 0..self.get_num_of_tasks() {
            let task_block_ind = self.get_control_graph_block_index(task_ind);
            let sync_task_ind = get_sync_task_ind(task_block_ind);

            let update_bars: Vec<usize> = self.task_update_barriers[task_ind]
                .iter()
                .copied()
                .collect();
            for update_barrier_ind in update_bars {
                let consumers: Vec<usize> = self.barrier_consumer_map[update_barrier_ind]
                    .iter()
                    .copied()
                    .collect();
                for child_task_ind in consumers {
                    let child_block_ind = self.get_control_graph_block_index(child_task_ind);
                    if task_ind == sync_task_ind && task_block_ind + 1 != child_block_ind {
                        return false;
                    } else if task_ind != sync_task_ind && task_block_ind != child_block_ind {
                        return false;
                    }
                }
            }
        }

        // The queue-passage verification (cpp:1570-1683) — the reference
        // rebuilds the queue map from the IR first (cpp:1556-1566,
        // _func != nullptr: save orig, clear, build, throw when empty)
        let _orig = std::mem::take(&mut self.task_queue_type_map);
        self.clear_task_queue_type_map();
        self.build_task_queue_type_map(ctx);
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        let mut task_control_map: Vec<BitVector> = vec![];
        let mut task_control_map_block_ind = usize::MAX;
        let mut task_control_map_offset = 0usize;

        let update_control_map = |bi: &mut BarrierInfo,
                                  block_ind: usize,
                                  control_map: &mut Vec<BitVector>,
                                  offset: &mut usize,
                                  cached_block: &mut usize| {
            if *cached_block != block_ind {
                let (m, o) = bi.build_task_control_map(block_ind, true, false);
                *control_map = m;
                *offset = o;
                *cached_block = block_ind;
            }
        };

        for task_ind in 0..self.get_num_of_tasks() {
            if self.is_sync_point(task_ind) {
                continue;
            }

            let task_block_ind = self.get_control_graph_block_index(task_ind);
            let task_sync_point = self.get_control_graph_sync_point(task_ind);
            let task_queue_type = self.get_task_queue_type(task_ind);
            let next_task = if task_queue_type.exec_kind != ExecutorKind::UNKNOWN {
                self.get_next_task_on_queue(task_ind, task_queue_type)
            } else {
                None
            };

            if let Some(next_task) = next_task {
                let next_task_block_ind = self.get_control_graph_block_index(next_task);

                if task_sync_point.is_none() || task_block_ind == next_task_block_ind {
                    continue;
                }

                assert!(
                    next_task != task_sync_point.unwrap(),
                    "A pair of consecutive tasks on a queue, where the second one is a sync-point for the first task, must belong to the same task block"
                );

                update_control_map(
                    self,
                    task_block_ind,
                    &mut task_control_map,
                    &mut task_control_map_offset,
                    &mut task_control_map_block_ind,
                );
                if !self.control_path_exists_between_tasks_in_same_block(
                    &task_control_map,
                    task_ind - task_control_map_offset,
                    task_sync_point.unwrap() - task_control_map_offset,
                    false,
                ) {
                    return false;
                }

                let prev_block_sync_point = self
                    .get_control_graph_sync_point_for_block(next_task_block_ind - 1)
                    .expect("Could not find preceding sync-task for task");

                update_control_map(
                    self,
                    next_task_block_ind,
                    &mut task_control_map,
                    &mut task_control_map_offset,
                    &mut task_control_map_block_ind,
                );
                if !self.control_path_exists_between_tasks_in_same_block(
                    &task_control_map,
                    prev_block_sync_point - task_control_map_offset,
                    next_task - task_control_map_offset,
                    false,
                ) {
                    return false;
                }
            } else {
                // last task on the queue
                if let Some(sync_point) = task_sync_point {
                    update_control_map(
                        self,
                        task_block_ind,
                        &mut task_control_map,
                        &mut task_control_map_offset,
                        &mut task_control_map_block_ind,
                    );
                    if !self.control_path_exists_between_tasks_in_same_block(
                        &task_control_map,
                        task_ind - task_control_map_offset,
                        sync_point - task_control_map_offset,
                        false,
                    ) {
                        return false;
                    }
                }
                if task_block_ind > 0 {
                    let prev_block_sync_point = self
                        .get_control_graph_sync_point_for_block(task_block_ind - 1)
                        .expect("Could not find preceding sync-task for task");
                    update_control_map(
                        self,
                        task_block_ind,
                        &mut task_control_map,
                        &mut task_control_map_offset,
                        &mut task_control_map_block_ind,
                    );
                    if !self.control_path_exists_between_tasks_in_same_block(
                        &task_control_map,
                        prev_block_sync_point - task_control_map_offset,
                        task_ind - task_control_map_offset,
                        false,
                    ) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// verifyBarriersUsersCount (cpp:1686-1699).
    pub fn verify_barriers_users_count(&self, max_users_count: usize) -> bool {
        for (i, m) in self.barrier_producer_map.iter().enumerate() {
            if m.len() > max_users_count {
                let _ = i;
                return false;
            }
        }
        for m in &self.barrier_consumer_map {
            if m.len() > max_users_count {
                return false;
            }
        }
        true
    }

    /// verifyBarriersForTaskDescriptorFetch (cpp:1701-1721).
    pub fn verify_barriers_for_task_descriptor_fetch(
        &mut self,
        ctx: &IrContext,
        execution_groups: &crate::vpux::core::execution_group_analysis::ExecutionGroupListMap,
    ) -> bool {
        self.clear_task_queue_type_map();
        self.build_task_queue_type_map(ctx);

        for block_idx in 0..self.get_control_graph_block_count() {
            for (queue, fifo_exec_groups) in execution_groups {
                let num_groups = fifo_exec_groups.len() as i64;
                for grp_idx in 0..num_groups - 1 {
                    if !self.has_barrier_dependency_required_for_descriptor_fetch(
                        grp_idx,
                        block_idx,
                        fifo_exec_groups,
                    ) {
                        return false;
                    }
                }
                let _ = queue;
            }
        }
        true
    }

    /// getFirstTaskInGroupFromBlock (cpp:1723-1737).
    pub fn get_first_task_in_group_from_block(
        &self,
        grp_idx: i64,
        block_idx: usize,
        fifo_exec_groups: &[Vec<u32>],
    ) -> Option<usize> {
        let number_of_groups = fifo_exec_groups.len() as i64;
        let (block_start_ind, block_end_ind) =
            self.get_control_graph_block_task_range(block_idx, false, true);

        let mut first_task_in_group_in_block = None;
        if grp_idx < number_of_groups {
            let first_task_in_group = fifo_exec_groups[grp_idx as usize][0] as usize;
            if Self::in_range(block_start_ind, block_end_ind, first_task_in_group) {
                first_task_in_group_in_block = Some(first_task_in_group);
            }
        }
        first_task_in_group_in_block
    }

    /// hasBarrierDependencyRequiredForDescriptorFetch (cpp:1739-1772).
    fn has_barrier_dependency_required_for_descriptor_fetch(
        &self,
        grp_idx: i64,
        block_idx: usize,
        fifo_exec_groups: &[Vec<u32>],
    ) -> bool {
        let number_of_groups = fifo_exec_groups.len() as i64;
        assert!(
            grp_idx >= 0 && grp_idx < number_of_groups,
            "Invalid group index"
        );

        if grp_idx + 1 == number_of_groups {
            return true;
        }
        let last_task_in_group = *fifo_exec_groups[grp_idx as usize].last().unwrap() as usize;
        let first_task_in_child_group = fifo_exec_groups[(grp_idx + 1) as usize][0] as usize;
        if self.get_control_graph_block_index(last_task_in_group) != block_idx
            || self.get_control_graph_block_index(first_task_in_child_group) != block_idx
        {
            return true;
        }

        let first_task_in_grand_child_group = if grp_idx < number_of_groups - 2 {
            Some(fifo_exec_groups[(grp_idx + 2) as usize][0])
        } else {
            None
        };

        if first_task_in_grand_child_group.is_none() {
            return true;
        }

        let end_grp_update_barriers = self.get_update_barriers(last_task_in_group);
        if end_grp_update_barriers.is_empty() {
            return false;
        }
        true
    }

    /// adjustTasksDependenciesToGraphSplitConstraints (cpp:1776-1915).
    pub fn adjust_tasks_dependencies_to_graph_split_constraints(
        &mut self,
        ctx: &IrContext,
        tasks: &TaskSet,
    ) -> bool {
        if self.sync_tasks_ids.is_empty() {
            return false;
        }

        let mut dependencies_changed = false;
        let mut control_map_block_ind = usize::MAX;
        let mut task_control_map: Vec<BitVector> = vec![];
        let mut control_map_offset = 0usize;

        for &task_ind in tasks {
            let task_block_ind = self.get_control_graph_block_index(task_ind);
            let task_sync_point = self.get_control_graph_sync_point(task_ind);

            let task_update_bars: Vec<usize> = self.task_update_barriers[task_ind]
                .iter()
                .copied()
                .collect();
            for update_barrier_ind in task_update_bars {
                let barrier_block_index = self.get_barrier_block_index(update_barrier_ind);

                if task_sync_point.is_none() {
                    assert!(
                        barrier_block_index == task_block_ind,
                        "taskInd '{task_ind}' does not have sync point and should not have out-of-block consumers"
                    );
                }
                if task_block_ind == barrier_block_index {
                    continue;
                }
                if self.is_sync_point(task_ind) && task_block_ind + 1 == barrier_block_index {
                    continue;
                }
                dependencies_changed = true;

                // remove out-of-block connection from a producer
                self.remove_producer(update_barrier_ind, task_ind);

                let sync_point_wait_bars: Vec<usize> = self
                    .get_wait_barriers(
                        task_sync_point.expect("task has no sync point but out-of-block dep"),
                    )
                    .iter()
                    .copied()
                    .collect();
                assert!(
                    !sync_point_wait_bars.is_empty(),
                    "Sync point does not have wait barriers."
                );

                if control_map_block_ind != task_block_ind {
                    let (m, o) = self.build_task_control_map(task_block_ind, false, true);
                    task_control_map = m;
                    control_map_offset = o;
                    control_map_block_ind = task_block_ind;
                }

                if !self.is_sync_point(task_ind)
                    && !self.control_path_exists_between_tasks_in_same_block(
                        &task_control_map,
                        task_ind - control_map_offset,
                        task_sync_point.unwrap() - control_map_offset,
                        false,
                    )
                {
                    for sync_point_wait_bar in sync_point_wait_bars {
                        self.add_producer(sync_point_wait_bar, task_ind);
                    }
                }
            }

            let task_wait_bars: Vec<usize> =
                self.task_wait_barriers[task_ind].iter().copied().collect();
            for wait_barrier_ind in task_wait_bars {
                let barrier_block_index = self.get_barrier_block_index(wait_barrier_ind);
                let barrier_last_producer = self.get_barrier_latest_producer(wait_barrier_ind);

                if task_block_ind == barrier_block_index {
                    continue;
                }
                if self.is_sync_point(barrier_last_producer)
                    && task_block_ind - 1 == barrier_block_index
                {
                    continue;
                }
                dependencies_changed = true;

                self.remove_consumer(wait_barrier_ind, task_ind);
                if self.get_barrier_consumers(wait_barrier_ind).is_empty() {
                    let producers = self.get_barrier_producers(wait_barrier_ind).clone();
                    self.remove_producers(wait_barrier_ind, &producers);
                }

                let prev_sync_point = self
                    .get_previous_block_sync_point(task_ind)
                    .expect("There's no sync-point preceding task");

                if control_map_block_ind != task_block_ind {
                    let (m, o) = self.build_task_control_map(task_block_ind, false, true);
                    task_control_map = m;
                    control_map_offset = o;
                    control_map_block_ind = task_block_ind;
                }

                if !self.is_sync_point(task_ind)
                    && !self.control_path_exists_between_tasks_in_same_block(
                        &task_control_map,
                        prev_sync_point - control_map_offset,
                        task_ind - control_map_offset,
                        false,
                    )
                {
                    let prev_sync_point_update_barriers: Vec<usize> = self
                        .get_update_barriers(prev_sync_point)
                        .iter()
                        .copied()
                        .collect();
                    for b in prev_sync_point_update_barriers {
                        self.add_consumer(b, task_ind);
                    }
                }
            }
        }
        let _ = ctx;
        dependencies_changed
    }

    //
    // Variant-slot splitting — cpp:1935-2073
    //

    /// splitBarriersWithExceedingVariantCount (cpp:1935-1952).
    pub fn split_barriers_with_exceeding_variant_count(
        &mut self,
        ctx: &mut IrContext,
        available_slots: usize,
        max_slots_sum: usize,
        max_slots_sum_limit_enabled: bool,
    ) {
        self.split_barrier_producers_walk(
            ctx,
            available_slots,
            max_slots_sum,
            max_slots_sum_limit_enabled,
        );
        self.split_barrier_consumers_walk(
            ctx,
            available_slots,
            max_slots_sum,
            max_slots_sum_limit_enabled,
        );
    }

    /// splitBarrierProducers(barrierOp, slots) (cpp:1954-2001).
    fn split_barrier_producers_op(
        &mut self,
        ctx: &mut IrContext,
        barrier_ind: usize,
        available_slots: usize,
    ) {
        let barrier_producers = self.get_barrier_producers(barrier_ind).clone();
        let barrier_consumers = self.get_barrier_consumers(barrier_ind).clone();
        let producer_batches =
            self.create_legal_variant_batches(ctx, &barrier_producers, available_slots, false);

        let barrier_op = self.all_barrier_ops[barrier_ind];
        for producer_batch in producer_batches {
            let new_barrier = self.add_new_barrier(ctx, Some(barrier_op));
            for &producer in &producer_batch {
                self.add_producer(new_barrier, producer);
            }
            for &consumer in &barrier_consumers {
                self.add_consumer(new_barrier, consumer);
            }
        }

        self.reset_barrier(barrier_ind);
    }

    /// splitBarrierConsumers(barrierOp, slots) (cpp:2003-2040).
    fn split_barrier_consumers_op(
        &mut self,
        ctx: &mut IrContext,
        barrier_ind: usize,
        available_slots: usize,
    ) {
        let barrier_consumers = self.get_barrier_consumers(barrier_ind).clone();
        let barrier_producers = self.get_barrier_producers(barrier_ind).clone();
        let consumer_batches =
            self.create_legal_variant_batches(ctx, &barrier_consumers, available_slots, false);

        let barrier_op = self.all_barrier_ops[barrier_ind];
        for consumer_batch in consumer_batches {
            let new_barrier = self.add_new_barrier(ctx, Some(barrier_op));
            for &producer in &barrier_producers {
                self.add_producer(new_barrier, producer);
            }
            for &consumer in &consumer_batch {
                self.add_consumer(new_barrier, consumer);
            }
        }

        self.reset_barrier(barrier_ind);
    }

    /// splitBarrierProducers(slots, ...) (cpp:2041-2056) — the func walk.
    pub fn split_barrier_producers_walk(
        &mut self,
        ctx: &mut IrContext,
        available_slots: usize,
        max_slots_sum: usize,
        max_slots_sum_limit_enabled: bool,
    ) {
        for bar_ind in 0..self.get_num_of_barrier_ops() {
            let producer_num = self.get_producer_slot_count(ctx, bar_ind);
            let consumer_num = self.get_consumer_slot_count(ctx, bar_ind);
            if max_slots_sum_limit_enabled && (producer_num + consumer_num <= max_slots_sum) {
                continue;
            }
            if producer_num <= available_slots {
                continue;
            }
            self.split_barrier_producers_op(ctx, bar_ind, available_slots);
        }
    }

    /// splitBarrierConsumers(slots, ...) (cpp:2058-2073).
    pub fn split_barrier_consumers_walk(
        &mut self,
        ctx: &mut IrContext,
        available_slots: usize,
        max_slots_sum: usize,
        max_slots_sum_limit_enabled: bool,
    ) {
        for bar_ind in 0..self.get_num_of_barrier_ops() {
            let producer_num = self.get_producer_slot_count(ctx, bar_ind);
            let consumer_num = self.get_consumer_slot_count(ctx, bar_ind);
            if max_slots_sum_limit_enabled && (producer_num + consumer_num <= max_slots_sum) {
                continue;
            }
            if consumer_num <= available_slots {
                continue;
            }
            self.split_barrier_consumers_op(ctx, bar_ind, available_slots);
        }
    }

    /// removeSyncTaskAttributes (cpp:2075-2086).
    pub fn remove_sync_task_attributes(&mut self, ctx: &mut IrContext) {
        if self.sync_tasks_ids.is_empty() {
            return;
        }
        for &sync_task_ind in &self.sync_tasks_ids {
            let op = self.all_task_ops[sync_task_ind];
            assert!(
                ctx.get_attr(op, &self.sync_task_attr_name).is_some(),
                "Expected sync task attribute at task index '{sync_task_ind}'"
            );
            ctx.op_mut(op).attrs.remove(&self.sync_task_attr_name);
        }
    }

    //
    // findParallelTasksWithBarrierDependence — cpp:2126-2206
    //
    pub fn find_parallel_tasks_with_barrier_dependence(
        &mut self,
        ctx: &IrContext,
        tasks: &TaskSet,
        max_count: usize,
    ) -> Vec<std::collections::BTreeSet<usize>> {
        let mut parallel_tasks: Vec<std::collections::BTreeSet<usize>> =
            vec![Default::default(); tasks.len()];

        self.build_task_queue_type_map(ctx);

        let mut control_map_block_ind = usize::MAX;
        let mut task_control_map: Vec<BitVector> = vec![];
        let mut control_map_offset = 0usize;

        for (i, &task_idx) in tasks.iter().enumerate() {
            let task_block_idx = self.get_control_graph_block_index(task_idx);
            let (from_idx, _) =
                self.get_control_graph_block_task_range(task_block_idx, false, true);
            let to_idx = task_idx;

            if control_map_block_ind != task_block_idx {
                let (m, o) = self.build_task_control_map(task_block_idx, true, false);
                task_control_map = m;
                control_map_offset = o;
                control_map_block_ind = task_block_idx;
            }

            for idx in (from_idx..to_idx).rev() {
                if !self.control_path_exists_between_tasks_in_same_block(
                    &task_control_map,
                    idx - control_map_offset,
                    task_idx - control_map_offset,
                    false,
                ) {
                    if self.get_update_barriers(idx).is_empty()
                        && self.get_wait_barriers(idx).is_empty()
                    {
                        continue;
                    }
                    parallel_tasks[i].insert(idx);
                    if parallel_tasks[i].len() >= max_count {
                        break;
                    }
                }
            }
        }

        for (i, &task_idx) in tasks.iter().enumerate() {
            if parallel_tasks[i].len() >= max_count {
                continue;
            }
            let task_block_idx = self.get_control_graph_block_index(task_idx);
            let (_, to_idx) = self.get_control_graph_block_task_range(task_block_idx, false, true);
            let from_idx = task_idx + 1;

            if control_map_block_ind != task_block_idx {
                let (m, o) = self.build_task_control_map(task_block_idx, true, false);
                task_control_map = m;
                control_map_offset = o;
                control_map_block_ind = task_block_idx;
            }

            for idx in from_idx..=to_idx {
                if !self.control_path_exists_between_tasks_in_same_block(
                    &task_control_map,
                    task_idx - control_map_offset,
                    idx - control_map_offset,
                    false,
                ) {
                    if self.get_update_barriers(idx).is_empty()
                        && self.get_wait_barriers(idx).is_empty()
                    {
                        continue;
                    }
                    parallel_tasks[i].insert(idx);
                    if parallel_tasks[i].len() >= max_count {
                        break;
                    }
                }
            }
        }

        parallel_tasks
    }

    //
    // optimizeBarriers — cpp:2208-2270
    //
    pub fn optimize_barriers(
        &mut self,
        ctx: &IrContext,
        check_valid_slot_count: bool,
        consider_task_fifo_dependency: bool,
        executors: &[ExecutorKind],
    ) {
        if consider_task_fifo_dependency {
            self.build_task_queue_type_map(ctx);
        }

        let num_barriers_before_optimization = self.get_num_of_barrier_ops();

        for task_block_index in 0..self.get_control_graph_block_count() {
            if consider_task_fifo_dependency {
                let new_deps_count = self
                    .create_barrier_dependencies_implied_by_fifo(task_block_index, Some(executors));
                let _ = new_deps_count;
            }

            self.optimize_barrier_producers(task_block_index);
            self.optimize_barriers_with_same_producers(
                ctx,
                task_block_index,
                check_valid_slot_count,
            );
            self.optimize_barrier_consumers(task_block_index);

            let num_barriers_after_optimization = self.get_num_of_barrier_ops();
            assert!(
                num_barriers_after_optimization == num_barriers_before_optimization,
                "Number of barriers changed during optimization."
            );

            if consider_task_fifo_dependency {
                let removed = self.remove_temporary_barrier_dependencies();
                let _ = removed;
                assert_eq!(
                    self.get_num_of_barrier_ops(),
                    num_barriers_before_optimization,
                    "Incorrect number of barriers after removing barrier representation of FIFO dependencies."
                );
            }
        }
    }

    /// optimizeBarrierProducers (cpp:2272-2331).
    pub fn optimize_barrier_producers(&mut self, block_idx: usize) {
        let (block_start_ind, block_end_ind_raw) =
            self.get_control_graph_block_task_range(block_idx, true, true);
        let barriers_range_vec = self.get_barriers_for_task_block(block_idx, true, true, true);
        if barriers_range_vec.is_empty() {
            return;
        }
        let barrier_offset = barriers_range_vec[0];

        let block_end_ind = block_end_ind_raw.min(self.get_num_of_tasks() - 1);
        assert!(
            block_start_ind <= block_end_ind,
            "Lower bound of task optimization range is greater than upper bound"
        );

        let block_size = block_end_ind - block_start_ind + 1;
        let barrier_size =
            barriers_range_vec.last().unwrap() - barriers_range_vec.first().unwrap() + 1;

        let mut update_barriers: Vec<BitVector> = (0..block_size)
            .map(|_| BitVector::new(barrier_size))
            .collect();

        // collect redundant dependencies (reverse scan)
        for task_ind in (block_start_ind..=block_end_ind).rev() {
            Self::set_barrier_mask(
                &mut update_barriers[task_ind - block_start_ind],
                &self.task_update_barriers[task_ind],
                barrier_offset,
            );
            if task_ind == block_end_ind && self.is_sync_point(task_ind) {
                continue;
            }
            let bars: Vec<usize> = self.task_update_barriers[task_ind]
                .iter()
                .copied()
                .collect();
            for update_barrier_ind in bars {
                let consumers: Vec<usize> = self.barrier_consumer_map[update_barrier_ind]
                    .iter()
                    .copied()
                    .collect();
                for child_task_ind in consumers {
                    if Self::in_range(block_start_ind, block_end_ind, child_task_ind) {
                        let src = update_barriers[child_task_ind - block_start_ind].clone();
                        update_barriers[task_ind - block_start_ind].or_with(&src);
                    } else {
                        panic!(
                            "Task {task_ind} has update barriers with a consumer ({child_task_ind}) from outside of the current range"
                        );
                    }
                }
            }
        }

        // remove redundant dependencies
        for task_ind in block_start_ind..=block_end_ind {
            let bars: Vec<usize> = self.task_update_barriers[task_ind]
                .iter()
                .copied()
                .collect();
            for update_barrier_ind in bars {
                let consumers: Vec<usize> = self.barrier_consumer_map[update_barrier_ind]
                    .iter()
                    .copied()
                    .collect();
                for child_task_ind in consumers {
                    if Self::in_range(block_start_ind, block_end_ind, child_task_ind) {
                        let child_mask = update_barriers[child_task_ind - block_start_ind].clone();
                        for b in child_mask.set_bits() {
                            update_barriers[task_ind - block_start_ind].reset_bit(b);
                        }
                    }
                }
            }
            let mut target_update_barriers = TaskSet::new();
            for bar in update_barriers[task_ind - block_start_ind].set_bits() {
                target_update_barriers.insert(bar + barrier_offset);
            }
            self.set_update_barriers(task_ind, &target_update_barriers);
        }
    }

    /// optimizeBarrierConsumers (cpp:2333-2392).
    pub fn optimize_barrier_consumers(&mut self, block_idx: usize) {
        let (block_start_ind, block_end_ind_raw) =
            self.get_control_graph_block_task_range(block_idx, true, true);
        let barriers_range_vec = self.get_barriers_for_task_block(block_idx, true, true, false);
        if barriers_range_vec.is_empty() {
            return;
        }
        let barrier_offset = barriers_range_vec[0];

        let block_end_ind = block_end_ind_raw.min(self.get_num_of_tasks() - 1);
        assert!(
            block_start_ind <= block_end_ind,
            "Lower bound of task optimization range is greater than upper bound"
        );

        let block_size = block_end_ind - block_start_ind + 1;
        let barrier_size =
            barriers_range_vec.last().unwrap() - barriers_range_vec.first().unwrap() + 1;

        let mut wait_barriers: Vec<BitVector> = (0..block_size)
            .map(|_| BitVector::new(barrier_size))
            .collect();

        // collect redundant dependencies (forward scan)
        for task_ind in block_start_ind..=block_end_ind {
            Self::set_barrier_mask(
                &mut wait_barriers[task_ind - block_start_ind],
                &self.task_wait_barriers[task_ind],
                barrier_offset,
            );
            if task_ind == block_start_ind && self.is_sync_point(task_ind) {
                continue;
            }
            let bars: Vec<usize> = self.task_wait_barriers[task_ind].iter().copied().collect();
            for wait_barrier_ind in bars {
                let producers: Vec<usize> = self.barrier_producer_map[wait_barrier_ind]
                    .iter()
                    .copied()
                    .collect();
                for parent_task_ind in producers {
                    if Self::in_range(block_start_ind, block_end_ind, parent_task_ind) {
                        let src = wait_barriers[parent_task_ind - block_start_ind].clone();
                        wait_barriers[task_ind - block_start_ind].or_with(&src);
                    } else {
                        panic!(
                            "Task {task_ind} has wait barriers with a producer ({parent_task_ind}) from outside of the current range"
                        );
                    }
                }
            }
        }

        for task_ind in (block_start_ind..=block_end_ind).rev() {
            let bars: Vec<usize> = self.task_wait_barriers[task_ind].iter().copied().collect();
            for wait_barrier_ind in bars {
                let producers: Vec<usize> = self.barrier_producer_map[wait_barrier_ind]
                    .iter()
                    .copied()
                    .collect();
                for parent_task_ind in producers {
                    if Self::in_range(block_start_ind, block_end_ind, parent_task_ind) {
                        let parent_mask = wait_barriers[parent_task_ind - block_start_ind].clone();
                        for b in parent_mask.set_bits() {
                            wait_barriers[task_ind - block_start_ind].reset_bit(b);
                        }
                    }
                }
            }
            let mut target_wait_barriers = TaskSet::new();
            for bar in wait_barriers[task_ind - block_start_ind].set_bits() {
                target_wait_barriers.insert(bar + barrier_offset);
            }
            self.set_wait_barriers(task_ind, &target_wait_barriers);
        }
    }

    /// optimizeBarriersWithSameProducers (cpp:2394-2462).
    pub fn optimize_barriers_with_same_producers(
        &mut self,
        ctx: &IrContext,
        block_idx: usize,
        check_valid_slot_count: bool,
    ) {
        let barriers_range_vec = self.get_barriers_for_task_block(block_idx, true, false, true);
        if barriers_range_vec.is_empty() {
            return;
        }
        let max_barrier_index =
            self.all_barrier_ops.len() + self.temporary_barrier_dependencies.len();
        assert!(
            *barriers_range_vec.last().unwrap() < max_barrier_index,
            "Invalid barrier index for upper limit of barrier range optimization"
        );

        let max_slot_count = self.get_barrier_max_slot_count();

        let slots = |s: &Self, t: usize| s.slots_of_task(ctx, t);
        let legal_merge_slot_count = |s: &Self, bar1: usize, bar2: usize| -> bool {
            if !check_valid_slot_count {
                return true;
            }
            let mut slot_count: usize = s.barrier_producer_map[bar1]
                .iter()
                .map(|&t| slots(s, t))
                .sum();
            let mut consumers = s.barrier_consumer_map[bar1].clone();
            consumers.extend(s.barrier_consumer_map[bar2].iter().copied());
            slot_count += consumers.iter().map(|&t| slots(s, t)).sum::<usize>();
            slot_count <= max_slot_count
        };

        let mut block_barrier_producer_map: Vec<Vec<usize>> = barriers_range_vec
            .iter()
            .map(|&bar_ind| self.barrier_producer_map[bar_ind].iter().copied().collect())
            .collect();

        for ind1 in 0..barriers_range_vec.len() {
            let bar_ind = barriers_range_vec[ind1];
            for ind2 in (ind1 + 1)..barriers_range_vec.len() {
                let child_bar_ind = barriers_range_vec[ind2];
                if block_barrier_producer_map[ind1] == block_barrier_producer_map[ind2] {
                    if legal_merge_slot_count(self, bar_ind, child_bar_ind) {
                        let consumers: Vec<usize> = self.barrier_consumer_map[child_bar_ind]
                            .iter()
                            .copied()
                            .collect();
                        for consumer_ind in consumers {
                            self.add_consumer(bar_ind, consumer_ind);
                        }
                        self.reset_barrier(child_bar_ind);
                        block_barrier_producer_map[ind2].clear();
                    }
                }
            }
        }
    }

    /// enableUnevenVariantSplit (cpp:2464-2466).
    pub fn enable_uneven_variant_split(&mut self) {
        self.enable_uneven_variant_split = true;
    }

    /// shareWaitAndUpdateBarriers (cpp:2468-2500).
    pub fn share_wait_and_update_barriers(&mut self, ctx: &mut IrContext, available_slots: usize) {
        assert!(
            !self.task_queue_type_map.is_empty(),
            "TaskQueueTypeMap has not been created"
        );
        let queues: Vec<TaskQueueType> = self.task_queue_type_map.keys().copied().collect();
        for queue in queues {
            let dma_queue = self.task_queue_type_map[&queue].clone();

            // handle update barriers
            let mut tasks_no_update_barrier = TaskSet::new();
            for task_ind in dma_queue.set_bits() {
                let task_update_barriers = self.get_update_barriers(task_ind).clone();
                if task_update_barriers.is_empty() {
                    tasks_no_update_barrier.insert(task_ind);
                } else if !tasks_no_update_barrier.is_empty() {
                    self.link_tasks_to_barriers(
                        &tasks_no_update_barrier.clone(),
                        &task_update_barriers,
                        false,
                        available_slots,
                        ctx,
                    );
                    tasks_no_update_barrier.clear();
                }
            }

            // handle wait barriers (reverse walk)
            let mut tasks_no_wait_barrier = TaskSet::new();
            let mut cur = dma_queue.find_last();
            while let Some(task_ind) = cur {
                let task_wait_barriers = self.get_wait_barriers(task_ind).clone();
                if task_wait_barriers.is_empty() {
                    tasks_no_wait_barrier.insert(task_ind);
                } else if !tasks_no_wait_barrier.is_empty() {
                    self.link_tasks_to_barriers(
                        &tasks_no_wait_barrier.clone(),
                        &task_wait_barriers,
                        true,
                        available_slots,
                        ctx,
                    );
                    tasks_no_wait_barrier.clear();
                }
                cur = dma_queue.find_prev(task_ind);
            }
        }
    }

    /// linkTasksToBarriers (cpp:2502-2549).
    fn link_tasks_to_barriers(
        &mut self,
        tasks_to_add: &TaskSet,
        new_barriers: &TaskSet,
        wait_barriers: bool,
        available_slots: usize,
        ctx: &mut IrContext,
    ) {
        assert!(
            self.temporary_barrier_dependencies.is_empty(),
            "Cannot create new barriers while temporary barrier dependencies are present"
        );
        let mut new_barrier_batch = TaskSet::new();

        for &barrier_idn in new_barriers {
            let mut barrier_tasks = if wait_barriers {
                self.get_barrier_consumers(barrier_idn).clone()
            } else {
                self.get_barrier_producers(barrier_idn).clone()
            };
            barrier_tasks.extend(tasks_to_add.iter().copied());
            let mut batches =
                self.create_legal_variant_batches(ctx, &barrier_tasks, available_slots, false);
            if batches.len() > 1 {
                let insertion_point = self.all_barrier_ops[barrier_idn];
                let mut prev_batch: TaskSet = if wait_barriers {
                    self.get_barrier_producers(barrier_idn).clone()
                } else {
                    TaskSet::new()
                };
                if !wait_barriers {
                    batches.push(self.get_barrier_consumers(barrier_idn).clone());
                }
                for batch in batches {
                    if !prev_batch.is_empty() {
                        let new_barrier = self.add_new_barrier(ctx, Some(insertion_point));
                        new_barrier_batch.insert(new_barrier);
                        let pb = prev_batch.clone();
                        self.add_producers(new_barrier, &pb);
                        let b = batch.clone();
                        self.add_consumers(new_barrier, &b);
                    }
                    prev_batch = batch;
                }
                self.reset_barrier(barrier_idn);
            } else if wait_barriers {
                self.add_consumers(barrier_idn, tasks_to_add);
                new_barrier_batch.insert(barrier_idn);
            } else {
                self.add_producers(barrier_idn, tasks_to_add);
                new_barrier_batch.insert(barrier_idn);
            }
        }
    }

    //
    // Latest/earliest producers & consumers — cpp:2552-2592
    //

    /// getBarrierLatestProducer (cpp:2552-2558).
    pub fn get_barrier_latest_producer(&self, bar_ind: usize) -> usize {
        let producers = self.get_barrier_producers(bar_ind);
        assert!(
            !producers.is_empty(),
            "Barrier {bar_ind} does not have any producers."
        );
        *producers.iter().max().unwrap()
    }

    /// getBarriersLatestProducer (cpp:2560-2566).
    pub fn get_barriers_latest_producer(&self, barriers: &TaskSet) -> usize {
        let mut latest = 0;
        for &bar_ind in barriers {
            latest = latest.max(self.get_barrier_latest_producer(bar_ind));
        }
        latest
    }

    /// getBarrierLatestConsumer (cpp:2569-2575).
    pub fn get_barrier_latest_consumer(&self, bar_ind: usize) -> usize {
        let consumers = self.get_barrier_consumers(bar_ind);
        assert!(
            !consumers.is_empty(),
            "Barrier {bar_ind} does not have any consumers."
        );
        *consumers.iter().max().unwrap()
    }

    /// getBarrierEarliestConsumer (cpp:2577-2583).
    pub fn get_barrier_earliest_consumer(&self, bar_ind: usize) -> usize {
        let consumers = self.get_barrier_consumers(bar_ind);
        assert!(
            !consumers.is_empty(),
            "Barrier {bar_ind} does not have any consumers."
        );
        *consumers.iter().min().unwrap()
    }

    /// getBarriersEarliestConsumer (cpp:2585-2592).
    pub fn get_barriers_earliest_consumer(&self, barriers: &TaskSet) -> usize {
        let mut earliest = usize::MAX;
        for &bar_ind in barriers {
            earliest = earliest.min(self.get_barrier_earliest_consumer(bar_ind));
        }
        earliest
    }

    //
    // Temporary (FIFO/WLM) dependencies — cpp:2594-2697
    //

    /// addTemporaryBarrierDependence (cpp:2594-2614).
    fn add_temporary_barrier_dependence(
        &mut self,
        producer_task_ind: usize,
        consumer_task_ind: usize,
    ) -> Option<usize> {
        if let Some(_) = self.has_barrier_dependency(producer_task_ind, consumer_task_ind) {
            return None;
        }
        let temp_barrier_ind = self.barrier_producer_map.len();
        self.barrier_producer_map.push(TaskSet::new());
        self.barrier_consumer_map.push(TaskSet::new());
        self.add_producer(temp_barrier_ind, producer_task_ind);
        self.add_consumer(temp_barrier_ind, consumer_task_ind);
        self.temporary_barrier_dependencies.push((
            temp_barrier_ind,
            producer_task_ind,
            consumer_task_ind,
        ));
        Some(temp_barrier_ind)
    }

    /// createBarrierDependenciesImpliedByFIFO (cpp:2616-2655).
    pub fn create_barrier_dependencies_implied_by_fifo(
        &mut self,
        block_idx: usize,
        executor_kind: Option<&[ExecutorKind]>,
    ) -> u32 {
        assert!(
            !self.task_queue_type_map.is_empty(),
            "TaskQueueTypeMap has not been created"
        );
        let mut new_deps_count = 0u32;

        let (block_start_ind, block_end_ind) =
            self.get_control_graph_block_task_range(block_idx, true, true);

        let queues: Vec<(TaskQueueType, BitVector)> = self
            .task_queue_type_map
            .iter()
            .map(|(q, bv)| (*q, bv.clone()))
            .collect();
        for (queue_type, fifo_tasks) in queues {
            if let Some(kinds) = executor_kind {
                if !kinds.contains(&queue_type.exec_kind) {
                    continue;
                }
            }
            if fifo_tasks.count() < 2 {
                continue;
            }
            let mut prev_index = match fifo_tasks.find_first_in(block_start_ind, block_end_ind) {
                Some(i) => i,
                None => continue,
            };
            let mut curr_index = fifo_tasks.find_next(prev_index);

            while let Some(curr) = curr_index {
                if curr > block_end_ind {
                    break;
                }
                if self
                    .add_temporary_barrier_dependence(prev_index, curr)
                    .is_some()
                {
                    new_deps_count += 2;
                }
                prev_index = curr;
                curr_index = fifo_tasks.find_next(curr);
            }
        }
        new_deps_count
    }

    /// removeTemporaryBarrierDependencies (cpp:2657-2693).
    pub fn remove_temporary_barrier_dependencies(&mut self) -> u32 {
        let mut removed_deps_count = 0u32;
        let deps = self.temporary_barrier_dependencies.clone();
        for (barrier_idx, parent_task_idx, child_task_idx) in deps {
            if let Some(common) = self.has_barrier_dependency(parent_task_idx, child_task_idx) {
                if common == barrier_idx {
                    self.remove_producer(barrier_idx, parent_task_idx);
                    self.remove_consumer(barrier_idx, child_task_idx);
                    removed_deps_count += 2;
                }
            }
        }

        let n = self.temporary_barrier_dependencies.len();
        let prod_users: usize = self.barrier_producer_map[self.barrier_producer_map.len() - n..]
            .iter()
            .map(|s| s.len())
            .sum();
        let cons_users: usize = self.barrier_consumer_map[self.barrier_consumer_map.len() - n..]
            .iter()
            .map(|s| s.len())
            .sum();
        assert_eq!(prod_users, 0, "Found producers for temporary barrier.");
        assert_eq!(cons_users, 0, "Found consumers for temporary barrier.");
        let new_len = self.barrier_producer_map.len() - n;
        self.barrier_producer_map.truncate(new_len);
        self.barrier_consumer_map.truncate(new_len);
        self.temporary_barrier_dependencies.clear();
        removed_deps_count
    }

    /// inRange (cpp:2695-2697).
    pub fn in_range(low: usize, high: usize, val: usize) -> bool {
        val >= low && val <= high
    }

    /// setBarrierMask (cpp:2699-2703).
    fn set_barrier_mask(mask: &mut BitVector, barriers: &TaskSet, offset: usize) {
        for &bar in barriers {
            mask.set(bar - offset);
        }
    }

    //
    // Task queue type map — cpp:2705-2767, 2922-2959
    //

    /// initializeTaskQueueTypeMap (cpp:2705-2763).
    pub fn initialize_task_queue_type_map(
        &mut self,
        executor_kind: &std::collections::BTreeSet<ExecutorKind>,
    ) {
        for &exec_kind in executor_kind {
            let mut task_queue_type = TaskQueueType::new(exec_kind, 0);
            match exec_kind {
                ExecutorKind::DMA_NN => {
                    // cpp:2716-2727 — dmaPortNum x independent link-agent channels
                    for dma_port_idx in 0..self.queue_config.dma_port_num {
                        for channel in get_dma_channels_with_independent_link_agents() {
                            task_queue_type.id =
                                get_dma_queue_id_encoding(dma_port_idx as i64, channel);
                            self.task_queue_type_map
                                .insert(task_queue_type, BitVector::new(self.get_num_of_tasks()));
                        }
                    }
                }
                ExecutorKind::DPU => {
                    // cpp:2729-2739 — one queue per cluster
                    for cluster_id in 0..self.queue_config.dpu_cluster_count {
                        task_queue_type.id = cluster_id as i64;
                        self.task_queue_type_map
                            .insert(task_queue_type, BitVector::new(self.get_num_of_tasks()));
                    }
                }
                ExecutorKind::SHAVE_ACT => {
                    // cpp:2741-2761
                    let num_clusters = self.queue_config.dpu_cluster_count;
                    let num_executors_per_tile = if self.queue_config.fifo_per_shave_engine {
                        self.queue_config.shave_executors_per_tile
                    } else {
                        1
                    };
                    for cluster_id in 0..num_clusters {
                        for shave_id in 0..num_executors_per_tile {
                            task_queue_type.id = get_shave_queue_id_encoding(
                                self.queue_config.num_tiles,
                                cluster_id as i64,
                                shave_id as i64,
                            );
                            self.task_queue_type_map
                                .insert(task_queue_type, BitVector::new(self.get_num_of_tasks()));
                        }
                    }
                }
                _ => {
                    task_queue_type.id = 0;
                    self.task_queue_type_map
                        .insert(task_queue_type, BitVector::new(self.get_num_of_tasks()));
                }
            }
        }
    }

    /// clearTaskQueueTypeMap (cpp:2765-2767).
    pub fn clear_task_queue_type_map(&mut self) {
        self.task_queue_type_map.clear();
    }

    /// buildTaskQueueTypeMap (cpp:2922-2939) — needs the IR.
    pub fn build_task_queue_type_map(&mut self, ctx: &IrContext) {
        if self.task_queue_type_map.is_empty() {
            let mut executors = std::collections::BTreeSet::new();
            executors.insert(ExecutorKind::DMA_NN);
            executors.insert(ExecutorKind::DPU);
            if self.queue_config.fifo_per_shave_engine {
                executors.insert(ExecutorKind::SHAVE_ACT);
            }
            self.initialize_task_queue_type_map(&executors);
        }

        // reversed walk (cpp:2931-2938) — set bits; arena walk order gives
        // ascending task indexes so reverse to match.
        for &task_op in self.all_task_ops.iter().rev() {
            let task_ind = self.get_index_of_task(ctx, task_op) as usize;
            let task_queue_type =
                get_task_queue_type(ctx, task_op, false, self.queue_config.num_tiles);
            if let Some(bv) = self.task_queue_type_map.get_mut(&task_queue_type) {
                bv.set(task_ind);
            }
        }
    }

    //
    // WLM dependencies — cpp:2769-2919
    //

    /// buildWlmTasksDependenciesFromEnqueueDma (cpp:2769-2831). The
    /// EnqueueDMA attributes (target executor kind, tile idx, list idx,
    /// start task idx) are read from the inner op attrs.
    pub fn build_wlm_tasks_dependencies_from_enqueue_dma(&mut self, ctx: &IrContext) {
        let num_tiles = self.queue_config.num_tiles;

        let mut workload_to_task_cache: BTreeMap<TaskQueueType, Vec<usize>> = BTreeMap::new();

        for &task_op in &self.all_task_ops {
            let inner = get_inner_task_op(ctx, task_op);
            let n = ctx.op(inner).name.clone();
            if n.dialect != "VPUIP" || n.op != "EnqueueDMA" {
                continue;
            }

            let executor_kind = match ctx
                .get_attr(inner, "target-executor-kind")
                .and_then(|a| a.as_int())
            {
                Some(2) => ExecutorKind::DPU,
                Some(4) => ExecutorKind::SHAVE_ACT,
                _ => ExecutorKind::DMA_NN,
            };
            let tile_idx = ctx
                .get_attr(inner, "tile-idx")
                .and_then(|a| a.as_int())
                .unwrap_or(0) as usize;
            let list_idx = ctx
                .get_attr(inner, "list-idx")
                .and_then(|a| a.as_int())
                .unwrap_or(0) as usize;
            let start_task_idx = ctx
                .get_attr(inner, "start-task-idx")
                .and_then(|a| a.as_int())
                .unwrap_or(0) as usize;

            let queue_type = get_queue_type_from_tile_and_list_index(
                executor_kind,
                tile_idx,
                list_idx,
                num_tiles,
            );

            // per-queue workload->task expansion (numWorkloads per task, 1
            // in our transcription — VPURT::getNumberOfWorkloads)
            let workload_to_task =
                workload_to_task_cache
                    .entry(queue_type)
                    .or_insert_with(|| -> Vec<usize> {
                        if let Some(bv) = self.task_queue_type_map.get(&queue_type) {
                            bv.set_bits()
                                .map(|t| {
                                    let op = self.all_task_ops[t];
                                    let n = ctx
                                        .get_attr(op, "num-workloads")
                                        .and_then(|a| a.as_int())
                                        .unwrap_or(1);
                                    vec![t; n.max(1) as usize]
                                })
                                .flatten()
                                .collect()
                        } else {
                            vec![]
                        }
                    });

            let enqueued_task_ind = workload_to_task.get(start_task_idx).copied();
            let enqueued_task_ind = enqueued_task_ind.unwrap_or_else(|| {
                panic!("EnqueueDMAOp start task index {start_task_idx} is outside of queue")
            });

            let producer = self.get_index_of_task(ctx, task_op) as usize;
            self.wlm_task_dependencies
                .push((producer, enqueued_task_ind));
        }
    }

    /// buildWlmTasksDependenciesFromShvWithDma (cpp:2833-2894). The
    /// arch gate (isShvToDmaImplicitDep) and the logical-task-index
    /// attribute are read from the queue config / inner op attrs.
    pub fn build_wlm_tasks_dependencies_from_shv_with_dma(
        &mut self,
        ctx: &IrContext,
        shv_to_dma_implicit_dep: bool,
    ) {
        if !shv_to_dma_implicit_dep {
            return;
        }

        let mut latest_skip_dma_task_per_queue_by_logical_idx: BTreeMap<
            i64,
            BTreeMap<TaskQueueType, usize>,
        > = BTreeMap::new();
        let mut shv_kernels_by_logical_idx: BTreeMap<i64, Vec<usize>> = BTreeMap::new();

        for &task_op in &self.all_task_ops {
            let ind = self.get_index_of_task(ctx, task_op) as usize;
            let inner = get_inner_task_op(ctx, task_op);
            let n = ctx.op(inner).name.clone();
            if n.dialect == "VPUIP" && n.op == "SkipDMA" {
                if let Some(logical_idx) = ctx
                    .get_attr(inner, "logical-task-index")
                    .and_then(|a| a.as_int())
                {
                    latest_skip_dma_task_per_queue_by_logical_idx
                        .entry(logical_idx)
                        .or_default()
                        .insert(self.get_task_queue_type(ind), ind);
                }
            } else if n.dialect == "VPUIP" && (n.op == "SwKernel" || n.op == "SwKernelPlay") {
                if let Some(logical_idx) = ctx
                    .get_attr(inner, "logical-task-index")
                    .and_then(|a| a.as_int())
                {
                    shv_kernels_by_logical_idx
                        .entry(logical_idx)
                        .or_default()
                        .push(ind);
                }
            }
        }

        let mut next_dma_tasks_by_logical_idx: BTreeMap<i64, BTreeSet<usize>> = BTreeMap::new();
        for (logical_idx, per_queue) in &latest_skip_dma_task_per_queue_by_logical_idx {
            for (queue_type, &skip_dma_task_ind) in per_queue {
                if let Some(next) = self.get_next_task_on_queue(skip_dma_task_ind, *queue_type) {
                    next_dma_tasks_by_logical_idx
                        .entry(*logical_idx)
                        .or_default()
                        .insert(next);
                }
            }
        }

        for (logical_idx, shv_task_inds) in &shv_kernels_by_logical_idx {
            if let Some(next_dmas) = next_dma_tasks_by_logical_idx.get(logical_idx) {
                for &next_dma_task_ind in next_dmas {
                    for &shv_task_ind in shv_task_inds {
                        self.wlm_task_dependencies
                            .push((shv_task_ind, next_dma_task_ind));
                    }
                }
            }
        }
    }

    /// createBarrierDependenciesImpliedByWlm (cpp:2896-2920).
    pub fn create_barrier_dependencies_implied_by_wlm(
        &mut self,
        block_start_ind: usize,
        block_end_ind: usize,
    ) -> u32 {
        let mut new_deps_count = 0u32;
        if self.wlm_task_dependencies.is_empty() {
            return new_deps_count;
        }

        let deps = self.wlm_task_dependencies.clone();
        for (producer_task_ind, consumer_task_ind) in deps {
            if !(producer_task_ind >= block_start_ind && producer_task_ind <= block_end_ind) {
                continue;
            }
            if !Self::in_range(block_start_ind, block_end_ind, consumer_task_ind) {
                continue;
            }
            if self
                .add_temporary_barrier_dependence(producer_task_ind, consumer_task_ind)
                .is_some()
            {
                new_deps_count += 2;
            }
        }
        new_deps_count
    }

    /// buildWlmTasksDependencies (cpp:2941-2959).
    pub fn build_wlm_tasks_dependencies(
        &mut self,
        ctx: &IrContext,
        consider_enqueue_dma_dependency: bool,
    ) {
        assert!(
            self.wlm_task_dependencies.is_empty(),
            "buildWlmTasksDependencies() called with WLM dependencies already present"
        );
        if consider_enqueue_dma_dependency {
            self.build_wlm_tasks_dependencies_from_enqueue_dma(ctx);
        }
        // isShvToDmaImplicitDep: NPU40XX+ — recorded config boundary.
        self.build_wlm_tasks_dependencies_from_shv_with_dma(ctx, true);
        self.wlm_task_dependencies.sort();
    }

    //
    // Task control map — cpp:2962-3092
    //

    /// buildTaskControlMap (cpp:2962-3088). Returns (map, offset).
    pub fn build_task_control_map(
        &mut self,
        block_idx: usize,
        consider_non_barrier_task_dependencies: bool,
        ignore_out_of_block_dependencies: bool,
    ) -> (Vec<BitVector>, usize) {
        assert!(
            block_idx < self.get_control_graph_block_count(),
            "Invalid task block index ({block_idx})"
        );

        let (block_start_ind, block_end_ind) =
            self.get_control_graph_block_task_range(block_idx, true, true);
        assert!(
            block_start_ind <= block_end_ind,
            "Invalid range of tasks for building task control map"
        );

        let new_size = block_end_ind - block_start_ind + 1;
        let mut task_control_map: Vec<BitVector> =
            (0..new_size).map(|_| BitVector::new(new_size)).collect();

        let mut new_deps = 0u32;
        if consider_non_barrier_task_dependencies {
            new_deps += self.create_barrier_dependencies_implied_by_fifo(block_idx, None);
            new_deps +=
                self.create_barrier_dependencies_implied_by_wlm(block_start_ind, block_end_ind);
        }

        for task_ind in (block_start_ind..=block_end_ind).rev() {
            let bars: Vec<usize> = self.task_update_barriers[task_ind]
                .iter()
                .copied()
                .collect();
            for update_barrier_ind in bars {
                let consumers: Vec<usize> = self.barrier_consumer_map[update_barrier_ind]
                    .iter()
                    .copied()
                    .collect();
                for consumer_idx in consumers {
                    if Self::in_range(block_start_ind, block_end_ind, consumer_idx) {
                        task_control_map[task_ind - block_start_ind]
                            .set(consumer_idx - block_start_ind);
                    }
                }
            }
        }

        let mut tasks_with_deps_to_smaller_indexes: Vec<usize> = vec![];

        for task_ind in (block_start_ind..=block_end_ind).rev() {
            if task_ind == block_end_ind && self.is_sync_point(task_ind) {
                continue;
            }
            let bars: Vec<usize> = self.task_update_barriers[task_ind]
                .iter()
                .copied()
                .collect();
            for update_barrier_ind in bars {
                let consumers: Vec<usize> = self.barrier_consumer_map[update_barrier_ind]
                    .iter()
                    .copied()
                    .collect();
                for child_task_ind in consumers {
                    if Self::in_range(block_start_ind, block_end_ind, child_task_ind) {
                        if child_task_ind < task_ind {
                            tasks_with_deps_to_smaller_indexes.push(task_ind);
                        }
                        let src = task_control_map[child_task_ind - block_start_ind].clone();
                        task_control_map[task_ind - block_start_ind].or_with(&src);
                    } else {
                        assert!(
                            ignore_out_of_block_dependencies,
                            "Task {task_ind} has update barrier {update_barrier_ind} with a consumer ({child_task_ind}) from outside of the current range"
                        );
                    }
                }
            }
        }

        if !tasks_with_deps_to_smaller_indexes.is_empty() {
            tasks_with_deps_to_smaller_indexes.sort();
            let highest_task_ind = *tasks_with_deps_to_smaller_indexes.last().unwrap();
            for &task_ind in &tasks_with_deps_to_smaller_indexes {
                let bars: Vec<usize> = self.task_update_barriers[task_ind]
                    .iter()
                    .copied()
                    .collect();
                for update_barrier_ind in bars {
                    let consumers: Vec<usize> = self.barrier_consumer_map[update_barrier_ind]
                        .iter()
                        .copied()
                        .collect();
                    for child_task_ind in consumers {
                        if Self::in_range(block_start_ind, block_end_ind, child_task_ind) {
                            let src = task_control_map[child_task_ind - block_start_ind].clone();
                            task_control_map[task_ind - block_start_ind].or_with(&src);
                        }
                    }
                }
            }
            for task_ind in (block_start_ind..highest_task_ind).rev() {
                let bars: Vec<usize> = self.task_update_barriers[task_ind]
                    .iter()
                    .copied()
                    .collect();
                for update_barrier_ind in bars {
                    let consumers: Vec<usize> = self.barrier_consumer_map[update_barrier_ind]
                        .iter()
                        .copied()
                        .collect();
                    for child_task_ind in consumers {
                        if Self::in_range(block_start_ind, block_end_ind, child_task_ind) {
                            let src = task_control_map[child_task_ind - block_start_ind].clone();
                            task_control_map[task_ind - block_start_ind].or_with(&src);
                        }
                    }
                }
            }
        }

        if consider_non_barrier_task_dependencies {
            let removed_deps = self.remove_temporary_barrier_dependencies();
            assert!(
                new_deps == removed_deps,
                "Temporary barriers have not been correctly removed"
            );
        }

        (task_control_map, block_start_ind)
    }

    /// controlPathExistsBetweenTasksInSameBlock (cpp:3070-3092).
    pub fn control_path_exists_between_tasks_in_same_block(
        &self,
        task_control_map: &[BitVector],
        task_a_ind: usize,
        task_b_ind: usize,
        bi_direction: bool,
    ) -> bool {
        assert!(
            !task_control_map.is_empty(),
            "Task control map not initialized"
        );
        assert!(
            task_a_ind < task_control_map.len(),
            "taskAInd out of range {task_a_ind}"
        );
        assert!(
            task_b_ind < task_control_map.len(),
            "taskBInd out of range {task_b_ind}"
        );

        if task_a_ind == task_b_ind {
            return true;
        }
        if bi_direction {
            task_control_map[task_a_ind].test(task_b_ind)
                || task_control_map[task_b_ind].test(task_a_ind)
        } else {
            task_control_map[task_a_ind].test(task_b_ind)
        }
    }

    //
    // isDep* — cpp:3094-3185
    //

    /// isDepFromTaskAToTaskB (cpp:3094-3133). The control-map cache is
    /// caller-held in C++; here returned for reuse.
    pub fn is_dep_from_task_a_to_task_b(
        &mut self,
        _ctx: &IrContext,
        task_a: usize,
        task_b: usize,
        control_map_cache: &mut Option<(usize, Vec<BitVector>, usize)>,
    ) -> bool {
        let task_a_block = self.get_control_graph_block_index(task_a);
        let task_b_block = self.get_control_graph_block_index(task_b);
        if task_a_block < task_b_block {
            return true;
        }
        if task_a_block > task_b_block {
            return false;
        }

        let task_a_queue_type = self.get_task_queue_type(task_a);
        let task_b_queue_type = self.get_task_queue_type(task_b);
        if task_a_queue_type.exec_kind != ExecutorKind::UNKNOWN
            && task_b_queue_type.exec_kind != ExecutorKind::UNKNOWN
            && task_a_queue_type == task_b_queue_type
            && task_a < task_b
        {
            return true;
        }

        let need_rebuild = match control_map_cache {
            Some((block, _, _)) => *block != task_a_block,
            None => true,
        };
        if need_rebuild {
            let (m, o) = self.build_task_control_map(task_a_block, true, false);
            *control_map_cache = Some((task_a_block, m, o));
        }
        let (_, map, offset) = control_map_cache.as_ref().unwrap();
        self.control_path_exists_between_tasks_in_same_block(
            map,
            task_a - offset,
            task_b - offset,
            false,
        )
    }

    /// isDepFromTaskToBarrier (cpp:3135-3148).
    pub fn is_dep_from_task_to_barrier(
        &mut self,
        ctx: &IrContext,
        task_ind: usize,
        bar_ind: usize,
        cache: &mut Option<(usize, Vec<BitVector>, usize)>,
    ) -> bool {
        let producers: Vec<usize> = self
            .get_barrier_producers(bar_ind)
            .iter()
            .copied()
            .collect();
        producers
            .iter()
            .any(|&p| self.is_dep_from_task_a_to_task_b(ctx, task_ind, p, cache))
    }

    /// isDepFromBarrierToTask (cpp:3150-3162).
    pub fn is_dep_from_barrier_to_task(
        &mut self,
        ctx: &IrContext,
        bar_ind: usize,
        task_ind: usize,
        cache: &mut Option<(usize, Vec<BitVector>, usize)>,
    ) -> bool {
        let consumers: Vec<usize> = self
            .get_barrier_consumers(bar_ind)
            .iter()
            .copied()
            .collect();
        consumers
            .iter()
            .any(|&c| self.is_dep_from_task_a_to_task_b(ctx, c, task_ind, cache))
    }

    /// isDepFromBarAToBarB (cpp:3164-3185).
    pub fn is_dep_from_bar_a_to_bar_b(
        &mut self,
        ctx: &IrContext,
        bar_a: usize,
        bar_b: usize,
        cache: &mut Option<(usize, Vec<BitVector>, usize)>,
    ) -> bool {
        if bar_a > bar_b {
            return false;
        }
        let bar_a_consumers: Vec<usize> =
            self.get_barrier_consumers(bar_a).iter().copied().collect();
        let bar_b_producers: Vec<usize> =
            self.get_barrier_producers(bar_b).iter().copied().collect();
        for &consumer in &bar_a_consumers {
            for &producer in &bar_b_producers {
                if self.is_dep_from_task_a_to_task_b(ctx, consumer, producer, cache) {
                    return true;
                }
            }
        }
        false
    }

    //
    // updateIR — cpp:3188-3233
    //

    /// updateIR (cpp:3188-3193).
    pub fn update_ir(&self, ctx: &mut IrContext) {
        for task_ind in 0..self.get_num_of_tasks() {
            self.update_ir_for_task(ctx, task_ind);
        }
    }

    /// updateIRForTask (cpp:3195-3233) — write the wait/update barrier
    /// operand segments back onto the task op.
    pub fn update_ir_for_task(&self, ctx: &mut IrContext, task_ind: usize) {
        assert!(
            task_ind < self.get_num_of_tasks(),
            "Task index {task_ind} is out of range"
        );
        let task_op = self.all_task_ops[task_ind];

        let new_wait_barriers: Vec<ValueId> = self.task_wait_barriers[task_ind]
            .iter()
            .map(|&b| self.barrier_value(ctx, b))
            .collect();
        let new_update_barriers: Vec<ValueId> = self.task_update_barriers[task_ind]
            .iter()
            .map(|&b| self.barrier_value(ctx, b))
            .collect();

        let mut operands = new_wait_barriers.clone();
        operands.extend(new_update_barriers.iter().copied());
        // drop the task's stale use entries first (mlir's SSA use lists
        // are automatic; this substrate's are explicit — a rewritten
        // operand list must not leave phantom uses on REMOVED barrier
        // values, or the unused-barrier counts diverge; the wave-11
        // BarrierOptimization merge exposed it)
        for &v in &ctx.op(task_op).operands.clone() {
            ctx.values[v.0 as usize].uses.retain(|u| u.op != task_op);
        }
        ctx.op_mut(task_op).operands = operands;
        ctx.set_attr(
            task_op,
            "operandSegmentSizes",
            Attribute::IntArray(vec![
                new_wait_barriers.len() as i64,
                new_update_barriers.len() as i64,
            ]),
        );
        // re-register uses (arena use-lists are explicit)
        for (i, &v) in new_wait_barriers
            .iter()
            .chain(new_update_barriers.iter())
            .enumerate()
        {
            let u = crate::vpux::ir::Use {
                op: task_op,
                operand: i,
            };
            let uses = &mut ctx.values[v.0 as usize].uses;
            if !uses.contains(&u) {
                uses.push(u);
            }
        }
    }

    fn barrier_value(&self, ctx: &IrContext, barrier_ind: usize) -> ValueId {
        ctx.op(self.all_barrier_ops[barrier_ind]).results[0]
    }

    //
    // hasBarrierDependency — cpp:3270-3289
    //
    pub fn has_barrier_dependency(
        &self,
        task_one_idx: usize,
        task_two_idx: usize,
    ) -> Option<usize> {
        let one_update = &self.task_update_barriers[task_one_idx];
        let two_wait = &self.task_wait_barriers[task_two_idx];
        for &barrier in one_update {
            if two_wait.contains(&barrier) {
                return Some(barrier);
            }
        }
        None
    }

    //
    // createLegalVariantBatches — cpp:3291-3336
    //
    pub fn create_legal_variant_batches(
        &self,
        ctx: &IrContext,
        tasks: &TaskSet,
        available_slots: usize,
        consider_task_executor_type: bool,
    ) -> Vec<TaskSet> {
        let mut legal_batches: Vec<TaskSet> = vec![TaskSet::new()];
        let mut total_slot_count = 0usize;

        let ordered_tasks: Vec<usize> = tasks.iter().copied().collect();
        let mut cur_batch_executor_kind =
            get_executor_kind(ctx, self.all_task_ops[ordered_tasks[0]]);

        for &task_ind in &ordered_tasks {
            let num_slots_used_by_task = self.slots_of_task(ctx, task_ind);
            let cur_task_exec_kind = get_executor_kind(ctx, self.all_task_ops[task_ind]);

            let legal = total_slot_count + num_slots_used_by_task <= available_slots;
            let matching =
                !consider_task_executor_type || cur_task_exec_kind == cur_batch_executor_kind;
            if !legal || !matching {
                legal_batches.push(TaskSet::new());
                total_slot_count = 0;
                cur_batch_executor_kind = cur_task_exec_kind;
            }
            legal_batches.last_mut().unwrap().insert(task_ind);
            total_slot_count += num_slots_used_by_task;
        }
        legal_batches
    }

    //
    // haveSame* — cpp:3338-3397
    //

    /// haveSameImplicitDependencyTaskQueueType (cpp:3338-3360).
    pub fn have_same_implicit_dependency_task_queue_type(
        &self,
        task_inds: &TaskSet,
    ) -> Option<TaskQueueType> {
        if task_inds.is_empty() {
            return None;
        }
        let first_task_ind = *task_inds.iter().next().unwrap();
        assert!(
            !self.task_queue_type_map.is_empty(),
            "Task queue map not initialized"
        );
        for (q, bv) in &self.task_queue_type_map {
            if !bv.test(first_task_ind) {
                continue;
            }
            for &task_ind in task_inds {
                if !bv.test(task_ind) || self.is_sync_point(task_ind) {
                    return None;
                }
            }
            return Some(*q);
        }
        None
    }

    /// haveSameExecutorKind (cpp:3362-3397) — IR form.
    pub fn have_same_executor_kind(
        &self,
        ctx: &IrContext,
        task_inds: &TaskSet,
    ) -> Option<ExecutorKind> {
        if task_inds.is_empty() {
            return None;
        }
        if self.func.is_none() {
            // test path: from _taskQueueTypeMap
            let mut executors = std::collections::BTreeSet::new();
            for (q, bv) in &self.task_queue_type_map {
                for &task_ind in task_inds {
                    if bv.test(task_ind) {
                        executors.insert(q.exec_kind);
                        if executors.len() > 1 {
                            return None;
                        }
                    }
                }
            }
            return executors.into_iter().next();
        }
        let first = get_executor_kind(ctx, self.all_task_ops[*task_inds.iter().next().unwrap()]);
        for &task_ind in task_inds {
            if get_executor_kind(ctx, self.all_task_ops[task_ind]) != first {
                return None;
            }
        }
        Some(first)
    }

    //
    // canBarriersBeMerged — cpp:3399-3432
    //
    pub fn can_barriers_be_merged(
        &self,
        ctx: &IrContext,
        barrier_producers_a: &TaskSet,
        barrier_consumers_a: &TaskSet,
        barrier_producers_b: &TaskSet,
        barrier_consumers_b: &TaskSet,
        orig_wait_barriers_map: &[TaskSet],
    ) -> bool {
        // 1. producers of A control consumers of B not present in A
        let diff_b: TaskSet = barrier_consumers_b
            .difference(barrier_consumers_a)
            .collect();
        if !self.can_bar_producers_control_bar_consumers(
            ctx,
            barrier_producers_a,
            &diff_b,
            orig_wait_barriers_map,
        ) {
            return false;
        }
        // 2. producers of B control consumers of A not present in B
        let diff_a: TaskSet = barrier_consumers_a
            .difference(barrier_consumers_b)
            .collect();
        if !self.can_bar_producers_control_bar_consumers(
            ctx,
            barrier_producers_b,
            &diff_a,
            orig_wait_barriers_map,
        ) {
            return false;
        }
        true
    }

    //
    // removeRedundantBarrierProducersAndConsumers — cpp:3434-3529
    //
    pub fn remove_redundant_barrier_producers_and_consumers(
        &mut self,
        ctx: &IrContext,
        consider_task_fifo_dependency: bool,
    ) {
        let obsu_probe_on =
            crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_active();
        for task_block_index in 0..self.get_control_graph_block_count() {
            let (task_control_map, control_map_offset) =
                self.build_task_control_map(task_block_index, consider_task_fifo_dependency, false);

            let block_update_barriers =
                self.get_barriers_for_task_block(task_block_index, true, false, true);
            if obsu_probe_on {
                if block_update_barriers.is_empty() {
                    crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_probe(
                        &format!("No update barriers found in tasks block {task_block_index}"),
                    );
                } else {
                    crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_probe(&format!(
                        "Optimize producers for barrier range [{}, {}] in tasks block {task_block_index}",
                        block_update_barriers.first().unwrap(),
                        block_update_barriers.last().unwrap()
                    ));
                }
            }
            for barrier_idx in &block_update_barriers {
                let barrier_idx = *barrier_idx;
                let barrier_producers = self.get_barrier_producers(barrier_idx).clone();
                let producers_to_remove = Self::find_redundant_dependencies(
                    self,
                    &task_control_map,
                    control_map_offset,
                    &barrier_producers,
                    true,
                );
                if obsu_probe_on {
                    let iter: Vec<usize> = barrier_producers.iter().copied().collect();
                    let mut sorted = iter.clone();
                    sorted.sort_unstable();
                    let rm: Vec<usize> = producers_to_remove.iter().copied().collect();
                    crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_probe(
                        &format!(
                            "FRD-p bar {barrier_idx} iter {iter:?} sorted {sorted:?} remove {rm:?}"
                        ),
                    );
                }
                self.remove_producers(barrier_idx, &producers_to_remove);
            }

            let block_wait_barriers =
                self.get_barriers_for_task_block(task_block_index, false, true, false);
            if obsu_probe_on {
                if block_wait_barriers.is_empty() {
                    crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_probe(
                        &format!("No wait barriers found in tasks block {task_block_index}"),
                    );
                } else {
                    crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_probe(&format!(
                        "Optimize consumers for barrier range [{}, {}] in tasks block {task_block_index}",
                        block_wait_barriers.first().unwrap(),
                        block_wait_barriers.last().unwrap()
                    ));
                }
            }
            for barrier_idx in &block_wait_barriers {
                let barrier_idx = *barrier_idx;
                let barrier_consumers = self.get_barrier_consumers(barrier_idx).clone();
                let consumers_to_remove = Self::find_redundant_dependencies(
                    self,
                    &task_control_map,
                    control_map_offset,
                    &barrier_consumers,
                    false,
                );
                if obsu_probe_on {
                    let iter: Vec<usize> = barrier_consumers.iter().copied().collect();
                    let mut sorted = iter.clone();
                    sorted.sort_unstable();
                    let rm: Vec<usize> = consumers_to_remove.iter().copied().collect();
                    crate::vpux::backend::vpurt::optimize_barriers_slots_usage::obsu_probe(
                        &format!(
                            "FRD-c bar {barrier_idx} iter {iter:?} sorted {sorted:?} remove {rm:?}"
                        ),
                    );
                }
                self.remove_consumers(barrier_idx, &consumers_to_remove);
            }
        }
        let _ = ctx;
    }

    /// The findRedundantDependencies lambda (cpp:3437-3465).
    fn find_redundant_dependencies(
        &self,
        task_control_map: &[BitVector],
        task_control_map_offset: usize,
        dependencies: &TaskSet,
        producer: bool,
    ) -> TaskSet {
        let sorted: Vec<usize> = dependencies.iter().copied().collect();
        let mut dependencies_to_remove = TaskSet::new();
        for i in 0..sorted.len() {
            if self.is_sync_point(sorted[i]) {
                continue;
            }
            for j in (i + 1)..sorted.len() {
                if self.is_sync_point(sorted[j])
                    || !self.control_path_exists_between_tasks_in_same_block(
                        task_control_map,
                        sorted[i] - task_control_map_offset,
                        sorted[j] - task_control_map_offset,
                        false,
                    )
                {
                    continue;
                }
                if producer {
                    dependencies_to_remove.insert(sorted[i]);
                } else {
                    dependencies_to_remove.insert(sorted[j]);
                }
            }
        }
        dependencies_to_remove
    }

    //
    // removeExplicitDependencies — cpp:3531-3597
    //
    pub fn remove_explicit_dependencies(&mut self, ctx: &IrContext) {
        for task_block_index in 0..self.get_control_graph_block_count() {
            let block_update_barriers =
                self.get_barriers_for_task_block(task_block_index, true, false, true);

            for barrier_idx in block_update_barriers {
                let barrier_producers = self.get_barrier_producers(barrier_idx).clone();
                let producer_task_queue_type =
                    self.have_same_implicit_dependency_task_queue_type(&barrier_producers);
                if let Some(producer_q) = producer_task_queue_type {
                    let consumers = self.get_barrier_consumers(barrier_idx).clone();
                    let consumers_to_remove =
                        Self::find_explicit_dependencies(self, ctx, &consumers, producer_q);
                    self.remove_consumers(barrier_idx, &consumers_to_remove);
                }

                let barrier_consumers = self.get_barrier_consumers(barrier_idx).clone();
                let consumer_task_queue_type =
                    self.have_same_implicit_dependency_task_queue_type(&barrier_consumers);
                if consumer_task_queue_type.is_some() || barrier_consumers.is_empty() {
                    let mut producers_to_remove = TaskSet::new();
                    if barrier_consumers.is_empty() {
                        for &bar_prod in &barrier_producers {
                            if self.is_sync_point(bar_prod) {
                                continue;
                            }
                            producers_to_remove.insert(bar_prod);
                        }
                    } else {
                        producers_to_remove = Self::find_explicit_dependencies(
                            self,
                            ctx,
                            &barrier_producers,
                            consumer_task_queue_type.unwrap(),
                        );
                    }
                    self.remove_producers(barrier_idx, &producers_to_remove);
                }

                let invalid = self.get_barrier_consumers(barrier_idx).is_empty()
                    ^ self.get_barrier_producers(barrier_idx).is_empty();
                assert!(
                    !invalid,
                    "Invalid optimization : Only one of barrier producers/consumers became empty"
                );
            }
        }
    }

    /// The findExplicitDependencies lambda (cpp:3544-3557).
    fn find_explicit_dependencies(
        &self,
        ctx: &IrContext,
        dependencies: &TaskSet,
        ty: TaskQueueType,
    ) -> TaskSet {
        let mut to_remove = TaskSet::new();
        for &task_ind in dependencies {
            if self.is_sync_point(task_ind) {
                continue;
            }
            let q = get_task_queue_type(
                ctx,
                self.all_task_ops[task_ind],
                false,
                self.queue_config.num_tiles,
            );
            if q == ty {
                to_remove.insert(task_ind);
            }
        }
        to_remove
    }

    /// getWaitBarriersMap (cpp:3599-3601).
    pub fn get_wait_barriers_map(&self) -> Vec<TaskSet> {
        self.task_wait_barriers.clone()
    }

    /// getBarrierMaps (cpp:3704-3712) — the BarrierInfoMaps bundle.
    pub fn get_barrier_maps(&self) -> BarrierInfoMaps {
        BarrierInfoMaps {
            barrier_producer_map: self
                .barrier_producer_map
                .iter()
                .map(|s| s.iter().copied().collect())
                .collect(),
            barrier_consumer_map: self
                .barrier_consumer_map
                .iter()
                .map(|s| s.iter().copied().collect())
                .collect(),
            task_update_barriers: self
                .task_update_barriers
                .iter()
                .map(|s| s.iter().copied().collect())
                .collect(),
            task_wait_barriers: self
                .task_wait_barriers
                .iter()
                .map(|s| s.iter().copied().collect())
                .collect(),
            sync_tasks_ids: self.sync_tasks_ids.clone(),
            task_queue_type_map: self
                .task_queue_type_map
                .iter()
                .map(|(q, bv)| (*q, bv.set_bits().map(|i| i as u32).collect()))
                .collect(),
            wlm_task_dependencies: self.wlm_task_dependencies.clone(),
        }
    }

    //
    // dump* — cpp:232-355 (formatting; string-returning since Rust-side
    // tests embed them in assertions)
    //

    /// dumpBarrierDependencies (cpp:256-279).
    pub fn dump_barrier_dependencies(deps_map: &[TaskSet]) -> String {
        let mut out = String::new();
        for (i, deps) in deps_map.iter().enumerate() {
            out.push_str(&format!("{i} "));
            for dep in deps {
                out.push_str(&format!("{dep} "));
            }
            out.push('\n');
        }
        out
    }

    /// dumpSlots (cpp:281-291).
    pub fn dump_slots(&self, ctx: &IrContext) -> String {
        let mut out = String::new();
        for i in 0..self.get_num_of_tasks() {
            out.push_str(&format!("{i} {}\n", self.slots_of_task(ctx, i)));
        }
        out
    }

    /// dumpQueues (cpp:293-309).
    pub fn dump_queues(&self) -> String {
        let mut out = String::new();
        for (queue, deps) in &self.task_queue_type_map {
            out.push_str(&format!(
                "{:?}_{}({}): ",
                queue.exec_kind,
                queue.id,
                deps.count()
            ));
            for dep in deps.set_bits() {
                out.push_str(&format!("{dep} "));
            }
            out.push('\n');
        }
        out
    }

    /// The sync-task ids (for the gate experiments).
    pub fn sync_tasks_ids(&self) -> &[usize] {
        &self.sync_tasks_ids
    }

    /// The task→block map.
    pub fn task_to_block_map(&self) -> &[usize] {
        &self.task_to_block_map
    }
}

/// The task op's (wait, update) barrier operands, split by the
/// `operandSegmentSizes` attr (the ODS operand segment convention).
pub fn task_barrier_operands(ctx: &IrContext, task: OpId) -> (Vec<ValueId>, Vec<ValueId>) {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .unwrap_or_else(|| vec![0, ctx.op(task).operands.len() as i64]);
    let operands = ctx.op(task).operands.clone();
    let wait = operands[..seg[0] as usize].to_vec();
    let update = operands[seg[0] as usize..].to_vec();
    (wait, update)
}

/// Create a VPURT task op wrapping `inner_name` with the given
/// wait/update barrier values (the ODS TaskOp builder shape,
/// task.cpp:27-49) — the test/builder surface.
pub fn build_task_op(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    inner_name: &str,
    wait: Vec<ValueId>,
    update: Vec<ValueId>,
) -> OpId {
    let mut operands = wait.clone();
    operands.extend(update.iter().copied());
    let (task_op, body) = {
        let mut b = crate::vpux::ir::OpBuilder::new(ctx);
        let (t, body) = b.create_with_body(OpName::new("VPURT", "Task"), operands, vec![], block);
        ctx.set_attr(
            t,
            "operandSegmentSizes",
            Attribute::IntArray(vec![wait.len() as i64, update.len() as i64]),
        );
        (t, body)
    };
    // register uses
    let task_operands = ctx.op(task_op).operands.clone();
    for (i, &v) in task_operands.iter().enumerate() {
        let uses = &mut ctx.values[v.0 as usize].uses;
        let u = crate::vpux::ir::Use {
            op: task_op,
            operand: i,
        };
        if !uses.contains(&u) {
            uses.push(u);
        }
    }
    // the inner task op
    let inner = {
        let mut b = crate::vpux::ir::OpBuilder::new(ctx);
        b.create(OpName::new("VPUIP", inner_name), vec![], vec![], body)
    };
    if inner_name == "NNDMA" {
        // default to the DDR link-agent channel so the task lands in an
        // initialized queue (real NNDMA ops carry the channel by this
        // stage; tests must too)
        ctx.set_attr(
            inner,
            "channel",
            Attribute::Int {
                value: 0,
                width: 32,
            },
        );
    }
    task_op
}

/// Create a DeclareVirtualBarrier op in `block` (one dummy-typed result —
/// the barrier VALUE tasks reference; type is not consumed by any analysis).
pub fn build_virtual_barrier(ctx: &mut IrContext, block: crate::vpux::ir::BlockId) -> OpId {
    let mut b = crate::vpux::ir::OpBuilder::new(ctx);
    let ty = crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(vec![1]),
        crate::vpux::ir::types::DimsOrder::C,
        crate::vpux::ir::types::ElemType::F16,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    b.create(
        OpName::new("VPURT", "DeclareVirtualBarrier"),
        vec![],
        vec![ty],
        block,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::{IrContext, OpBuilder, OpName};

    fn make_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn barrier_val(ctx: &IrContext, op: OpId) -> ValueId {
        ctx.op(op).results[0]
    }

    fn task(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        inner: &str,
        wait: &[OpId],
        update: &[OpId],
    ) -> OpId {
        let w: Vec<ValueId> = wait.iter().map(|&b| barrier_val(ctx, b)).collect();
        let u: Vec<ValueId> = update.iter().map(|&b| barrier_val(ctx, b)).collect();
        build_task_op(ctx, body, inner, w, u)
    }

    /// A diamond: t0 (DMA) -> b0 -> t1 (DPU), t2 (DPU) -> b1,b2 -> t3 (DMA).
    /// Mirrors the BarrierInfo unit-test graphs in the reference.
    #[test]
    fn build_maps_and_accessors() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        let (b0, b1, b2) = {
            let mut x = (
                build_virtual_barrier(&mut ctx, body),
                build_virtual_barrier(&mut ctx, body),
                build_virtual_barrier(&mut ctx, body),
            );
            // ensure deterministic order: recreate in order
            let _ = &mut x;
            x
        };
        let _t0 = task(&mut ctx, body, "NNDMA", &[], &[b0]);
        let _t1 = task(&mut ctx, body, "NCEClusterTask", &[b0], &[b1]);
        let _t2 = task(&mut ctx, body, "NCEClusterTask", &[b0], &[b2]);
        let _t3 = task(&mut ctx, body, "NNDMA", &[b1, b2], &[]);
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let bi = BarrierInfo::new(&mut ctx, func);
        assert_eq!(bi.get_num_of_tasks(), 4);
        assert_eq!(bi.get_num_of_barrier_ops(), 3);
        assert_eq!(
            bi.get_barrier_producers(0),
            &vec![0usize].into_iter().collect::<TaskSet>()
        );
        assert_eq!(
            bi.get_barrier_consumers(0),
            &vec![1usize, 2].into_iter().collect::<TaskSet>()
        );
        assert_eq!(
            bi.get_wait_barriers(3),
            &vec![1usize, 2].into_iter().collect::<TaskSet>()
        );
        assert_eq!(
            bi.get_update_barriers(0),
            &vec![0usize].into_iter().collect::<TaskSet>()
        );
        assert_eq!(bi.get_barrier_latest_producer(0), 0);
        assert_eq!(bi.get_barrier_earliest_consumer(0), 1);
        assert_eq!(bi.get_barrier_latest_consumer(0), 2);
        assert!(bi.has_barrier_dependency(0, 1).is_some());
        assert!(bi.has_barrier_dependency(0, 3).is_none());
        // slot counts: DPU on NPU40XX = 1 per task, DMA = 1
        assert_eq!(bi.get_producer_slot_count(&ctx, 0), 1);
        assert_eq!(bi.get_consumer_slot_count(&ctx, 0), 2);
    }

    /// optimizeBarrierProducers/Consumers on the A->B->C transitive chain
    /// (the cpp:2214-2220 comment): C waits [A,B] — A removable.
    #[test]
    fn optimize_barriers_transitive_reduction() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        let b0 = build_virtual_barrier(&mut ctx, body);
        let b1 = build_virtual_barrier(&mut ctx, body);
        let t0 = task(&mut ctx, body, "NNDMA", &[], &[b0]);
        let t1 = task(&mut ctx, body, "NNDMA", &[b0], &[b1]);
        let _t2 = task(&mut ctx, body, "NNDMA", &[b0, b1], &[]);
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let mut bi = BarrierInfo::new(&mut ctx, func);
        bi.optimize_barrier_producers(0);
        bi.optimize_barrier_consumers(0);
        // t2's wait set is reduced to {b1} (b0 implied via t1) — the
        // CONSUMERS pass does the wait-side reduction (cpp:2333-2392)
        assert_eq!(
            bi.get_wait_barriers(2),
            &vec![1usize].into_iter().collect::<TaskSet>()
        );
        // t0's b0 consumer t2 was removed; t1 remains
        assert_eq!(
            bi.get_barrier_consumers(0),
            &vec![1usize].into_iter().collect::<TaskSet>()
        );
        let _ = (t0, t1);
    }

    /// The FIFO-implied dependencies: two DMA tasks with no barrier between
    /// them get a temporary barrier during optimizeBarriers(FIFO), then it
    /// is removed.
    #[test]
    fn fifo_temporary_dependencies() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        let b0 = build_virtual_barrier(&mut ctx, body);
        let b1 = build_virtual_barrier(&mut ctx, body);
        task(&mut ctx, body, "NNDMA", &[], &[b0]);
        task(&mut ctx, body, "NNDMA", &[], &[b1]);
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let mut bi = BarrierInfo::new(&mut ctx, func);
        bi.build_task_queue_type_map(&ctx);
        let n = bi.create_barrier_dependencies_implied_by_fifo(0, None);
        assert_eq!(n, 2);
        assert_eq!(
            bi.get_num_of_barrier_ops() + bi.temporary_barrier_dependencies_count(),
            3
        );
        let removed = bi.remove_temporary_barrier_dependencies();
        assert_eq!(removed, 2);
        assert_eq!(bi.get_num_of_barrier_ops(), 2);
    }

    /// createLegalVariantBatches: availableSlots caps the batch size.
    #[test]
    fn legal_variant_batches() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        for _ in 0..5 {
            task(&mut ctx, body, "NNDMA", &[], &[]);
        }
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let bi = BarrierInfo::new(&mut ctx, func);
        let tasks: TaskSet = (0..5).collect();
        let batches = bi.create_legal_variant_batches(&ctx, &tasks, 2, false);
        assert_eq!(batches.len(), 3); // 2 + 2 + 1
        assert_eq!(batches[0], vec![0usize, 1].into_iter().collect::<TaskSet>());
        assert_eq!(batches[2], vec![4usize].into_iter().collect::<TaskSet>());
    }

    /// The control-graph split: 10 tasks, sync at 4 — the split produces
    /// the sync wait/update barriers and routes a cross-block dependency
    /// through the sync task (the STEP 3 machinery).
    #[test]
    fn split_control_graph() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        let bl = build_virtual_barrier(&mut ctx, body);
        // t0 produces bl consumed by t7 (crossing the block boundary at 4)
        task(&mut ctx, body, "NNDMA", &[], &[bl]);
        for i in 1..10 {
            let wait: &[OpId] = if i == 7 { &[bl] } else { &[] };
            let name = if i % 2 == 0 {
                "NNDMA"
            } else {
                "NCEClusterTask"
            };
            task(&mut ctx, body, name, wait, &[]);
        }
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let mut bi = BarrierInfo::new(&mut ctx, func);
        let bars_before = bi.get_num_of_barrier_ops();
        bi.split_control_graph_to_blocks(&mut ctx, &[4]);
        // 2 new sync barriers (wait + update for sync task 4)
        assert_eq!(bi.get_num_of_barrier_ops(), bars_before + 2);
        // splitControlGraphToBlocks does NOT refresh _syncTasksIds in
        // place (the reference's own verifyControlGraphSplit right after
        // the split is trivially true for the same reason — cpp:1481);
        // a FRESH BarrierInfo picks up the sync-task attrs (what the
        // later passes do) — after flushing the maps into the IR
        // (orderExecutionTasksAndBarriers in the reference calls through
        // the same updateIR path).
        bi.update_ir(&mut ctx);
        let bi = BarrierInfo::new(&mut ctx, func);
        assert_eq!(bi.get_control_graph_block_count(), 2);
        assert_eq!(bi.get_control_graph_block_index(3), 0);
        assert_eq!(bi.get_control_graph_block_index(5), 1);
        assert!(bi.is_sync_point(4));
        assert!(!bi.is_sync_point(9));
        // t0 still produces bl; t7's cross-block dep was split: t7 no
        // longer consumes bl directly (producers of bl stay in block 0)
        // and instead consumes the sync task 4's update barrier.
        let sync_update_bar = bi.get_update_barriers(4).iter().copied().next().unwrap();
        assert!(bi.get_wait_barriers(7).contains(&sync_update_bar));
        // bl's producers no longer include any block-1 task (they never
        // did) and t7 is not among its consumers anymore
        assert!(!bi.get_barrier_consumers(0).contains(&7));
    }

    /// shareWaitAndUpdateBarriers: tasks without update barriers inherit
    /// the next barrier-bearing task's update barriers (the header diagram,
    /// hpp:126-142).
    #[test]
    fn share_wait_and_update_barriers() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        let b0 = build_virtual_barrier(&mut ctx, body);
        let b1 = build_virtual_barrier(&mut ctx, body);
        // DMA-0 no update, DMA-1 no wait, DMA-2 updates b1
        task(&mut ctx, body, "NNDMA", &[b0], &[]);
        task(&mut ctx, body, "NNDMA", &[], &[]);
        task(&mut ctx, body, "NNDMA", &[], &[b1]);
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let mut bi = BarrierInfo::new(&mut ctx, func);
        bi.build_task_queue_type_map(&ctx);
        bi.share_wait_and_update_barriers(&mut ctx, 256);
        // tasks 0 and 1 (no update barriers before task 2) now update b1
        assert!(bi.get_update_barriers(0).contains(&1));
        assert!(bi.get_update_barriers(1).contains(&1));
        // tasks 1 and 2 (no wait barriers before... reverse walk) wait b0
        assert!(bi.get_wait_barriers(1).contains(&0));
    }

    /// splitBarrierProducers: a barrier with 3 producer tasks at 2
    /// available slots becomes 2 barriers (batches 2+1).
    #[test]
    fn split_barrier_producers() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        let b0 = build_virtual_barrier(&mut ctx, body);
        for _ in 0..3 {
            task(&mut ctx, body, "NNDMA", &[], &[b0]);
        }
        task(&mut ctx, body, "NCEClusterTask", &[b0], &[]);
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let mut bi = BarrierInfo::new(&mut ctx, func);
        bi.split_barrier_producers_walk(&mut ctx, 2, usize::MAX, false);
        // original barrier reset; 2 new barriers with producer batches
        // {0,1} and {2}, each consumed by task 3
        assert!(bi.get_barrier_producers(0).is_empty());
        let mut found: Vec<TaskSet> = bi
            .get_barrier_maps()
            .barrier_producer_map
            .iter()
            .map(|v| v.iter().copied().collect())
            .filter(|s: &TaskSet| !s.is_empty())
            .collect();
        found.sort_by_key(|s| *s.iter().min().unwrap());
        assert_eq!(found.len(), 2);
        assert_eq!(found[0], vec![0usize, 1].into_iter().collect::<TaskSet>());
        assert_eq!(found[1], vec![2usize].into_iter().collect::<TaskSet>());
    }

    /// optimizeBarriersWithSameProducers: two barriers with identical
    /// producer sets merge consumers into the first.
    #[test]
    fn merge_same_producer_barriers() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        let b0 = build_virtual_barrier(&mut ctx, body);
        let b1 = build_virtual_barrier(&mut ctx, body);
        task(&mut ctx, body, "NNDMA", &[], &[b0, b1]);
        task(&mut ctx, body, "NCEClusterTask", &[b0], &[]);
        task(&mut ctx, body, "NCEClusterTask", &[b1], &[]);
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let mut bi = BarrierInfo::new(&mut ctx, func);
        bi.optimize_barriers_with_same_producers(&ctx, 0, true);
        assert_eq!(
            bi.get_barrier_consumers(0),
            &vec![1usize, 2].into_iter().collect::<TaskSet>()
        );
        assert!(bi.get_barrier_consumers(1).is_empty());
        assert!(bi.get_barrier_producers(1).is_empty());
    }

    /// buildTaskControlMap: the transitive closure of the diamond — task 0
    /// reaches task 3 through both branches.
    #[test]
    fn task_control_map_reachability() {
        let mut ctx = IrContext::default();
        let body = make_func(&mut ctx);
        let b0 = build_virtual_barrier(&mut ctx, body);
        let b1 = build_virtual_barrier(&mut ctx, body);
        let b2 = build_virtual_barrier(&mut ctx, body);
        task(&mut ctx, body, "NNDMA", &[], &[b0]);
        task(&mut ctx, body, "NCEClusterTask", &[b0], &[b1]);
        task(&mut ctx, body, "NCEClusterTask", &[b0], &[b2]);
        task(&mut ctx, body, "NNDMA", &[b1, b2], &[]);
        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let mut bi = BarrierInfo::new(&mut ctx, func);
        let (map, offset) = bi.build_task_control_map(0, false, false);
        assert_eq!(offset, 0);
        // task 0 -> 3 (transitively)
        assert!(bi.control_path_exists_between_tasks_in_same_block(&map, 0, 3, false));
        // task 1 and 2 are NOT connected in either direction
        assert!(!bi.control_path_exists_between_tasks_in_same_block(&map, 1, 2, true));
    }

    /// The BitVector semantics (llvm BitVector find_next/find_prev are
    /// strictly-after/before).
    #[test]
    fn bitvector_semantics() {
        let mut bv = BitVector::new(10);
        bv.set(2);
        bv.set(5);
        bv.set(9);
        assert_eq!(bv.find_first(), Some(2));
        assert_eq!(bv.find_last(), Some(9));
        assert_eq!(bv.find_next(2), Some(5));
        assert_eq!(bv.find_next(9), None);
        assert_eq!(bv.find_prev(5), Some(2));
        assert_eq!(bv.find_prev(2), None);
        assert_eq!(bv.count(), 3);
        assert!(bv.any());
        bv.reset();
        assert!(!bv.any());
        assert_eq!(bv.find_first_in(0, 9), None);
    }

    /// The queue-id encodings (dma.cpp/shave.cpp).
    #[test]
    fn queue_id_encodings() {
        assert_eq!(get_dma_queue_id_encoding(0, DmaChannelType::DDR), 0);
        assert_eq!(get_dma_queue_id_encoding(0, DmaChannelType::CMX), 1);
        assert_eq!(get_dma_queue_id_encoding(1, DmaChannelType::DDR), 3);
        assert_eq!(get_dma_port_from_encoded_id(3), 1);
        assert_eq!(get_dma_channel_from_encoded_id(3), DmaChannelType::DDR);
        assert_eq!(get_shave_queue_id_encoding(2, 0, 1), 2);
        assert_eq!(get_shave_tile_index_from_encoded_id(3, 2), 1);
        assert_eq!(get_shave_list_index_from_encoded_id(3, 2), 1);
    }

    /// The no-IR test construction (BarrierInfoTest maps ctor) + the task
    /// queue map round-trip.
    #[test]
    fn test_ctor_from_maps() {
        let maps = BarrierInfoMaps {
            barrier_producer_map: vec![vec![0], vec![1]],
            barrier_consumer_map: vec![vec![2], vec![3]],
            task_update_barriers: vec![vec![0], vec![1], vec![], vec![]],
            task_wait_barriers: vec![vec![], vec![], vec![0], vec![1]],
            sync_tasks_ids: vec![1],
            task_queue_type_map: {
                let mut m = BTreeMap::new();
                m.insert(TaskQueueType::new(ExecutorKind::DMA_NN, 0), vec![0, 2]);
                m
            },
            wlm_task_dependencies: vec![],
        };
        let bi = BarrierInfo::new_from_maps(&maps);
        assert_eq!(bi.get_num_of_tasks(), 4);
        assert_eq!(bi.get_num_of_barrier_ops(), 2);
        assert_eq!(bi.get_control_graph_block_count(), 2);
        assert!(bi.is_sync_point(1));
        assert_eq!(
            bi.get_task_queue_type(2),
            TaskQueueType::new(ExecutorKind::DMA_NN, 0)
        );
        assert_eq!(
            bi.get_task_queue_type(3),
            TaskQueueType::new(ExecutorKind::UNKNOWN, 0)
        );
        assert_eq!(
            bi.get_prev_task_on_queue(2, TaskQueueType::new(ExecutorKind::DMA_NN, 0)),
            Some(0)
        );
        assert_eq!(
            bi.get_next_task_on_queue(0, TaskQueueType::new(ExecutorKind::DMA_NN, 0)),
            Some(2)
        );
    }
}

impl BarrierInfo {
    /// test helper: the temporary-dep count.
    pub fn temporary_barrier_dependencies_count(&self) -> usize {
        self.temporary_barrier_dependencies.len()
    }
}
