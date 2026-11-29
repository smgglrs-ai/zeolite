# vpux wave 4 — the scheduler increment: barrier_info, control edges, the list-scheduler loop, THE GATE

Session: 2026-11-29 (stage 20 continuation), branch `stage20-sched`,
base `9ffb7c0` (wave 3). Reference:
`~/Code/github.com/openvinotoolkit/npu_compiler` @ `0ce4ad625`.
Commits: `261b982` (barrier_info + the ExecutionGroupAnalysis IR ctor),
`dee04de` (control_edge_generator), `34e2be1` (the list-scheduler loop
core), `c935235` (THE GATE + the §8.4.1 mechanism statement).

Final state: 616 lib tests + 12 integration tests green (588 at wave-3
base); fmt clean; `zeolite blob` sha256
`795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
unchanged.

## (a) barrier_info status — the honest line coverage

`src/vpux/core/barrier_info.rs` (~3,100 l) vs
`src/vpux_compiler/src/core/barrier_info.cpp` (3,781 l) +
`barrier_info.hpp` (578 l):

**Translated (full):** the ctor/buildBarrierMaps over the arena IR (the
VPURT.task operand-segment + taskIndex/barrierIndex conventions
documented as judgment calls); all map accessors and mutators
(add/remove/set/reset, producers/consumers, wait/update);
addNewBarrier/addNewTaskOp with the OpBuilder insertion-point handling;
the full 7-step splitControlGraphToBlocks; buildTaskBlockMap and the
block/sync-point geometry queries; canBarProducersControlBarConsumers
(incl. the deliberate DMA-only merge simplification, cpp:619-631);
optimizeBarriers + all three sub-passes (the bitmask transitive
reduction of update/wait deps, the same-producer merge with the slot
gate); shareWaitAndUpdateBarriers + linkTasksToBarriers;
createLegalVariantBatches; haveSameExecutorKind/
haveSameImplicitDependencyTaskQueueType; canBarriersBeMerged;
removeRedundantBarrierProducersAndConsumers; removeExplicitDependencies;
splitBarrier{Producers,Consumers} (per-op and walk forms — the 256-slot
BARR_MAX_SLOT_COUNT law); the full task-queue-type map machinery
(initialize/build/clear) with the dma.cpp/shave.cpp queue-id encodings;
the FIFO + WLM (EnqueueDMA, SHVwithDMA) temporary dependencies and
their materialization/removal; buildTaskControlMap (+ the
deps-to-smaller-indexes second pass); controlPathExists; the isDep*
family with the control-map cache; adjustTasksDependenciesToGraphSplit
Constraints; verifyControlGraphSplit / verifyBarriersUsersCount /
verifyBarriersForTaskDescriptorFetch; findParallelTasksWithBarrier
Dependence; updateIR/updateIRForTask; the BarrierInfoTest maps ctor +
hooks; dump* as string formatters.

**Faithful quirks pinned by tests:** the STEP-6 both-read-the-wait-index
reference bug (cpp:1396-1397) kept; splitControlGraphToBlocks does not
refresh _syncTasksIds in place (the reference's own verify-right-after-
split is trivially true for the same reason — a FRESH BarrierInfo picks
up the attrs); unscheduled ops stay in _opIdxEndCycleMap.

**Not translated (recorded):** dumpTaskIdxToQueueIdxMapping's
ExecutionGroup cross-reference (needs the pass-manager integration),
the Logger plumbing, MLIR DenseSet iteration-order nuances (BTreeSet
covers the observable order).

**Wired:** `ExecutionGroupAnalysis::new_ir`
(execution_group_analysis.cpp:15-29) — BarrierInfo + getTaskOpQueues +
the NPU40XX metadata constraints (wlm_constraint_utils.cpp:12-16,
halved), with the per-task SwKernel/DPUTask weights.

13 unit tests + the IR-ctor test, hand-derived from the C++ algorithms.

## (b) The scheduler loop status

`src/vpux/core/control_edge_generator.rs` (~700 l): the FULL
overlap→edge algorithm — ScheduledOpOneResource with the canOverlap
subview rule, IntervalUtils (integer-lattice xor), DisjointIntervalSet
(endpoint tree, snapshot-query judgment call documented), ControlEdge
Set, generateControlEdges/processNextInterval (the ownership walk, the
xor re-splitting, the _prevUsers cache, mergeAbuttingIntervals). 8
tests.

`src/vpux/core/feasible_memory_scheduler.rs` (~1,300 l): the list-
scheduler LOOP CORE of feasible_memory_scheduler.cpp (2,683 l) — the
two cycle heaps (the std::set comparators with the prefetched-first
tiebreak), the executor pipelines (the hpp:608-613 default + DMA
channel expansion), the recursive data-op ready distribution,
scheduleOp/scheduleDependencies, the DMA lowest-cycle instance
selection, alignExecutors, the buffer producer/last-use bookkeeping,
populateScheduledOps, unscheduleAllCompletingOps (findMinScheduled
QueueCycle + compute-only unlock), scheduleComputeOps (queue-front
selection, the CMX fit gate, no-input-dep lower priority, the DMA
pass), and the schedulingLoop/generateSchedule drivers. 7 tests.

**Recorded next increments (honest boundary):**
feasible_memory_scheduler_spilling.cpp (1,957 l — eviction candidates,
performEvictionAndScheduling, forceScheduleActiveOpEviction),
prefetch_data_ops.cpp (537 l + the getPrefetchCandidates/prefetchOps
machinery — this is what creates fill/compute overlap), the loop
regions (scheduleLoopRegions/applyIterationSchedule), and
concurrent_scheduler.cpp (96 l). The loop's step-3 stall path panics
with the citation instead of faking progress (pinned by test). The
IR/VPUNN reads enter through the `SchedulerOpModel` trait — the
cycle_cost_info boundary treatment (inputs/outputs cited per method).

## (c) THE MECHANISM STATEMENT (docs/layer.md §8.4.1)

Running the translated machinery on our FFN region's dependency
structure (88 chunks, double-buffered slots) reproduces the REAL
compiler's barrier geometry on our own graph — 351 virtual barriers /
64 reals / stride 63-67 / chains 5-6 deep / bootstrap 64 / 89 paced DMA
issue cycles — i.e. the zbarr200.blob class, NOT our failing
92-stride/2-deep/single-tick geometry. The mechanism:

1. The real compiler does not compress the barrier graph (the
   transitive reduction removes nothing on a streaming chain) —
   hundreds of virtual barriers is the design, not a failure.
2. The reuse geometry is a RING whose stride is the hardware barrier
   count: VIDs armed eagerly to a 64-entry bootstrap, a real recycled
   only after its LAST consumer runs. The firmware's bounded
   config-programming reach (~91, the §8.3.1 law) is satisfied BY
   CONSTRUCTION — next_same is ~64 VIDs ahead — while our 92-stride
   pool places round-2 configs exactly past it. That is why span 91
   passes, 92 fails, and the 404-barrier blob runs clean.
3. Enqueues are paced per page/barrier, not ticked.

**The recorded crack for the hand-rolled emitters:** ring-discipline
pool assignment (stride ≈ 64, deep chains, full-population bootstrap) +
paced enqueues — a local change to the emitter's pool assignment; the
dependency structure stays. Honest caveats in the doc: VPUNN costs are
structural stand-ins; fill/compute overlap needs the prefetch increment.

## (d) What wave 5 (the VPU backend) inherits

1. **`barrier_info.rs`** — the complete control-graph analysis every
   VPURT pass holds; the IR conventions (operand segments, index attrs)
   are now the substrate contract for all barrier-facing passes.
2. **`ExecutionGroupAnalysis::new_ir`** — the descriptor-group
   splitting ready for the backend's task-list emission.
3. **`control_edge_generator.rs`** — the memory-overlap→edge algorithm
   that turns scheduler allocations back into dependencies.
4. **`feasible_memory_scheduler.rs`** — the loop core + the
   `SchedulerOpModel` boundary: wave 5 implements the trait over the
   real VPU-dialect ops (VPUNN costs through cycle_cost_info) and adds
   the spilling/prefetch/loop increments at the recorded call sites.
5. **The gate experiment harness** (`tests/vpux_wave4_ffn_gate.rs`) —
   the geometric checks (stride/depth/bootstrap/enqueue pacing) that
   the wave-5/6 backend must reproduce on the corpus, and the
   mechanism statement that motivates the emitter fix in the meantime.
6. **The exact next-increment list:** spilling → prefetch → loop
   regions → aliases_info/mem_live_range_info (the remaining
   allocation_info inputs) → cost models (cost_model_utils,
   dma_cost_model_utils) → tiling.
