# vpux wave 3 — IR substrate + core analysis layer

Session: 2026-11-29, branch `stage20-vpux3`, base `d6ac66b`.
Reference: `~/Code/github.com/openvinotoolkit/npu_compiler` @ `0ce4ad625`.
Scope per docs/vpux-translation.md §3 (the substrate decision) + §5 wave 3,
extended with the wave-5 core analyses the mission prioritized.
Commits: `652262e` (substrate), `daf0aa8` (core analyses + integration gate).

## (a) Substrate status

### The arena IR (`src/vpux/ir/mod.rs`)

The wave-0 tree-owning scaffold is REPLACED by an arena: `IrContext` owns
flat `Vec`s of ops / blocks / regions / values; every edge is an index
(`OpId`/`BlockId`/`RegionId`/`ValueId`). This is the shape the reference's
pointer-holding analyses translate onto, and it gives the O(1) def-use
chains the schedulers need. **Use-lists are ORDERED — new uses are
pushed to the FRONT** (mlir `IR/Operation.cpp` links each `OpOperand` as
the use-list head; the plan §3 pins use-list order as byte-observable),
`replace_all_uses_with` front-splices like MLIR's dropUse/addUse pair,
`walk` is pre-order, `parent_of_type` / `find_ancestor_op_in_region`
mirror `getParentOfType` / `findAncestorOpInRegion`. `OpBuilder` is the
construction surface (create / create-with-body for async.execute).
Attributes are a dictionary with `IntegerAttr` (the `async-deps-index`
contract), `Bool`/`Str`/`IntArray`/`Opaque`.

### Types (`src/vpux/ir/types.rs`) — 1:1 from `core/attributes/`

| C++ | Rust | status |
|---|---|---|
| dim.cpp (36 l) | `Dim`/`MemDim` + checked construction | full |
| shape.cpp (185 l) | `Shape`, `isDynamicDimValues`, `calcTotalShapeSize`, `getMemIndexND/1D` | full |
| dims_order.cpp (427 l) | `DimsOrder` — packed code + invertedCode + permutation construction, all canonical layouts, validateCode/fromCode/fromNumDims/fromPermutation, dimPos/dimAt/toMemDim/toPermutation, toMemoryOrder/toLogicalOrder, canonical names | full (AffineMap overloads excluded by the no-MLIR rule; the permutation IS the affine map) |
| strides.cpp (46 l) | `Strides`/`MemStrides`/dynamic detection | full |
| NDTypeInterface (dialect/core/interfaces) | `NdType` — shape/order/elemType/memKind/strides, memShape, compact strides, total/compact alloc size | full for the 1:1 corpus universe |
| — | `MemoryKind` (VPU types.td), `ElemType` | corpus universe |

**Faithful-quirk finds, pinned by tests:** (1) `validateCode` ACCEPTS
code `0x1235` — the prefix check stops at the first unused dim (3), so
the out-of-range dim 4 in the low nibble is never examined
(dims_order.cpp:106-113); (2) `NHWC.to_permutation() == [0,2,3,1]` —
the permutation is memory-order-as-logical-indices in the NCHW-canonical
assignment, NOT the letter order.

### Dialect registry (`src/vpux/ir/registry.rs`)

76 op definitions with .td + .cpp citations, in reference init order
(infrastructure < VPURT < VPUIP < VPU < IE):

- **IE, 47 ops** — every distinct IE op the CORPUS needs (inventoried
  from the layer `type=` strings of the five goldens' OV IR xmls; the
  SoftMax→Softmax and ScaledDotProductAttention→FlashSDPA frontend
  name mappings are encoded and tested), citing the exact .td file
  (IE/ops/{eltwise,activation,arithmetic,comparison,bitwise,
  data_movement,shape_manipulation,data_type,reduce,pooling,
  convolution,specialized,normalization}.td).
- **async.execute / async.await / func.func / builtin.module** — the
  MLIR-core ops the core analyses walk, cited to the llvm .td the
  reference pins (substrate decision: shape, not translation).
- **VPU/VPUIP/VPURT, 25 ops** — the scheduler-facing core the analyses
  dispatch on (NCEClusterTask, DPUTask, PPETask, SwKernel(SwKernelRun),
  NNDMA, SubView, StaticAlloc, VPURT task/DeclareBuffer/
  ConfigureBarrier/DeclareVirtualBarrier/SWRunTime, ...).

**Not covered:** the other ~175 IE / ~200 VPU / ~80 VPUIP ops (waves 4-6;
`lookup` returning `None` is the honest signal), typed attributes
(PaddingAttr etc.), the const dialect's data-flow.

### Rewriter (`src/vpux/ir/rewriter.rs`)

`PatternRewriter` (eraseOp/replaceOp/updateAttr), `RewritePattern` trait
with benefit ordering, `PatternSet` (benefit-descending stable sort, MLIR
`FrozenRewritePatternList` shape). The greedy matching DRIVER and
`ConversionTarget` land with the first translated pattern batch (wave 4).

### Pass manager

Unchanged pinned phase order (`DEFAULT_HW_PHASES`,
pipeline_strategies.cpp:45-56); signature moved from the old `Module` to
`IrContext`.

## (b) Per-analysis translation status (`src/vpux/core/`)

| C++ | lines | Rust | status |
|---|---|---|---|
| async_deps_info.cpp | 427 | async_deps_info.rs | **FULL** — DepsMapClosure (both storages + the 10k threshold), deps from exec operands, transitive closure + reduction, consumer map, degree tables, updateTokenDependencies IR writeback, insert/preAllocate, iterative 3-color cycle DFS. The getDepsVec sort pinned (E102917). |
| utils/partitioner.cpp | 345 | partitioner.rs | **FULL** — best-fit + the last-gap-lowest-priority quirk, allocFixed, 3-way merge free, Up/Down. |
| utils/linear_scan.hpp | 693 | linear_scan.rs | **FULL** — generic over LiveRange+Handler; fixed/dynamic paths, spill select/restore, guard rollback, canAlloc (clone-based, same observable behavior), reserved/excluded regions. |
| linear_scan_handler.cpp | 130 | linear_scan.rs | **FULL** — incl. the deliberate spills-not-implemented panics. |
| cycle_cost_info.cpp | 87 | cycle_cost_info.rs | **FULL** — caching + INVALID_COST_BASE/UNIT_COST discipline; VPUNN is a prebuilt closed library in the reference too, so cost values enter at the same interface boundary (query fn). |
| execution_group_analysis.cpp | 278 | execution_group_analysis.rs | **ALGORITHM FULL** — SW/DPU group splitting on the metadata limits, ExecutorKind (config/attributes.td:141-157 values), TaskQueueType. The IR ctor needs BarrierInfo → runs via the reference's own `ExecutionGroupAnalysisTest` ctor + a weight-carrying variant for the SwKernelOp/DPUTask counts. |
| feasible_memory_scheduler_control_edges.cpp | 321 | control_edges.rs | **FRAMEWORK** — EOpType/QueueType/HeapElement/ScheduledOpInfo (incl. the TWO different isOriginalOp definitions, header :101-105 vs :178-186), insertDependenciesBasic, insertScheduleOrderDepsForExecutor, updateScheduledOpsResourcesForControlEdgeBasic, updateControlEdgesInDepsInfo, updateDependenciesInIR. |
| **NOT translated** (recorded): barrier_info.cpp (3,781), feasible_memory_scheduler.cpp (2,683) + _spilling (1,957) + concurrent_scheduler (96), aliases_info.cpp (483), mem_live_range_info.cpp (226), allocation_info.cpp (279), tiling.cpp (4,700), cost_model_utils (1,034) + dma_cost_model_utils (1,060), prefetch_data_ops (537), schedule_builder/analysis_utils, reserved_memory_info, control_edge_generator.hpp (388) | ~13k | — | see (c)/(d) |

Gates: 588 lib tests + 4 integration (`tests/vpux_wave3_check.rs`) green;
fmt clean; `zeolite blob` sha256
`795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
unchanged. The integration test builds a 4-exec-op graph on the arena,
runs deps-from-operands → transitive reduction → control edges over a
hand-derived schedule → token writeback → linear-scan allocation →
cycle costs + execution groups, all checked against HAND-DERIVED
expectations from the C++ algorithms (cited per check).

## (c) The scheduler increment, honestly scoped

**Done:** the scheduler's data structures (HeapElement/ScheduledOpInfo/
QueueType/EOpType) and the CONTROL-EDGES layer — the pass that converts a
finished schedule (op, cycleBegin, cycleEnd, queue) into new dependency
edges (t→t+1 chains globally, per-executor/per-FIFO chains for enqueue
ordering) and flushes them into the IR. Unit + integration tested against
hand-derived expected edge sets.

**Not done, in dependency order:**
1. **barrier_info** (3,781 l) — the barrier graph the whole VPURT layer
   keys on; blocks execution_group_analysis's IR ctor and
   VPURT::getTaskOpQueues.
2. **aliases_info → mem_live_range_info → allocation_info** — the alias
   chain (SubView/View/Reshape roots) that decides which values are the
   same buffer; then live ranges; then runLinearScan (the driver OVER the
   translated LinearScan, allocation_info.cpp:23-231, which is now only
   ~80% translatable — everything it calls is in place except
   AliasesInfo + getAsyncExecuteCycleBegin/End).
3. **control_edge_generator.hpp** (388 l) — the overlap→edge algorithm
   consuming `ScheduledOpOneResource` (the basic producer is translated;
   the generator itself is not).
4. **feasible_memory_scheduler.cpp + _spilling + prefetch_data_ops +
   concurrent_scheduler** (~4,700 l) — the list-scheduler loop itself.
   The mission's fallback position was taken deliberately: framework +
   control edges translated, the loop recorded — no faked progress.
5. Cost models (cost_model_utils / dma_cost_model_utils / tiling).

The "88-chunk FFN boundary" answer lives in (4) + (2): the scheduler's
prefetch/spill geometry over the linear-scan allocations. The substrate
for it (deps graph + allocator + control edges + cost interface) is now
in place and gated.

## (d) What waves 4-5 inherit

1. **`src/vpux/ir/`** — the arena IR with ordered use-lists, builders,
   walk/ancestor queries, the typed attribute dictionary, and the
   registry with the corpus IE op set + citations. The wave-4 frontend
   imports and IE passes build on `OpBuilder`/`IrContext`; each new IE
   op adds a `registry.rs` entry with its .td citation.
2. **`src/vpux/core/async_deps_info.rs`** — the dependency graph API the
   schedulers and several VPU passes consume (addDependency/
   getOpDeps/insertNewExecOp), with the transitive-reduction and
   token-writeback semantics already pinned by tests.
3. **The allocator stack** (partitioner + linear_scan + handler) — wave 5's
   `runLinearScan` driver, CMX allocation and spilling plug directly in;
   the spilling contract (getSpillWeight/spilled panics today, exactly as
   the reference's LinearScanHandler does) is the extension point.
4. **`control_edges.rs`** — the ScheduledOpInfo/HeapElement vocabulary
   every scheduler-facing pass speaks, plus the two control-edge
   insertion algorithms already 1:1.
5. **`CycleCostInfo` + `ExecutionGroupAnalysis`** — with their recorded
   integration points (VPUNN query boundary; BarrierInfo dependency).
6. **The exact next-increment list** from (c) — barrier_info first.

Judgment calls (rule 5): exec-op identity = `OpId` + the
`async-deps-index` attribute (same contract, arena instead of pointers);
`canAlloc` clones the partitioner instead of the C++'s mutate-and-restore
(same observable result, no shared mutable state); LinearScanHandler size
registration is explicit (`register_size`) because the C++ computes
`getTotalSize` lazily from the value type — the arena equivalent needs
the context, which the generic `LinearScan` deliberately does not hold.
