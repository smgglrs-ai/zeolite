# vpux wave 10 — the ALLOCATION / BARRIER-CONFIG / WLM session (2026-11-29, branch stage24-alloc)

The loud-gap owners between the wave-9 tail crossing and the ELF
content serialization: **the allocation family** (aliases_info →
mem_live_range_info → the runLinearScan driver → StaticAllocationDDR),
**the barrier-config finalization** (BarrierSimulator →
WlmSplitGraphToPages → AssignPhysicalBarriers →
OptimizeBarriersSlotsUsage), and **the WLM family** (the page-assignment
core translated; the rest proven dead on the corpus form or named as
the enqueue session's queue). All commits green (`cargo test` 804 lib +
all suites, fmt, `zeolite blob` sha256 795525b2…c96 unchanged, goldens
untouched).

## (a) Per-family translation status

### The allocation family — TRANSLATED 1:1

| reference | Rust | status |
|---|---|---|
| `core/aliases_info.cpp` (483 l) | `src/vpux/core/aliases_info.rs` | **TRANSLATED** — the full interface dispatch on the arena: the ViewLike arm (the VPUIP pure views, source = operand 0) AND the DMA task ops (NNDMA ops.td:73 carries ViewLikeOpInterface — `getViewSource` is the output_buff, the LAST operand), the MultiView arm (SW.Kernel ops.td:1135 — its results alias the output_buffs segment), the RegionBranch arm for async.execute (entry operands ↔ region args; async.yield operands ↔ the future results), async.await, the default self-root arm, the memKind filter (`AliasesInfoMemType`), the cycle closure, removeAlias/remove |
| `core/mem_live_range_info.cpp` (226 l) | `src/vpux/core/mem_live_range_info.rs` | **TRANSLATED** — buildRangeInfo (isBufAllocOp = utils/analysis.cpp:52-66: memref.alloc/VPURT.Alloc; **const.Declare is Pure → NOT an allocation**, it serializes via buffer.Constant), the alias-user walk mapping inner-region users to their async.execute ancestor, getUsedBuffers/eraseUser, the per-exec input/output ROOT maps over getInputsSanitized |
| `core/allocation_info.cpp` (279 l) | `src/vpux/core/allocation_info.rs` | **TRANSLATED** — THE runLinearScan driver (the wave-3 recorded gap): the cycle-ordered exec walk (DPU execs skipped; getAsyncExecuteCycleBegin/End with the reference's absent-attr-returns-0 semantics, cost_model_utils.cpp:474-490), getBuffersToAllocate / allocNewBuffers(allowSpills=false) / freeDeadBuffers, the freeBuffersCycleEnd map, **updateScheduledOpsResourcesForControlEdge** (feasible_memory_scheduler_control_edges.cpp:167-265 — the aliases-resolving form with the SubView chain walk; the wave-3 translation had only the `_basic` form), AllocationInfo with the ordered-cycle check |
| `dialect/VPUIP/transforms/passes/static_allocation.cpp` (299 l) | `src/vpux/backend/vpux_ip/static_allocation.rs` | **TRANSLATED (corpus-scoped), WIRED** — checkNoUnboundedAllocation, the driver + control-edge insertion + updateTokenDependencies, the memref.alloc → VPUIP.StaticAlloc(type, offset) rewrite (createAllocOp's memref specialization :88-90; the VPURT.Alloc → DeclareBuffer arm :92-96), the DMA port defaulting (:283-296 — the corpus NNDMAs get their P0 here) |
| `dialect/VPUIP/transforms/passes/feasible_allocation.cpp` (915 l) | — | **LOUD GAP (sharpened scope)** — owns the CMX allocation + the cycle attrs. On the all-DDR corpus its IR-level alloc rewrites cannot fire (the dynamically-legal check keeps every DDR alloc, :675-690) and the cycles it writes are read by runLinearScan as 0-when-absent; the golden's buffer.CMX_NN content is stage-2a-dependent in extent (the DPU workspaces). The scheduler core (feasible_memory_scheduler.cpp) is translated since wave 3/5 — the PASS wrapper (the VPUNN-driven generateSchedule + prefetching + spilling) remains the gap |

**The chain result**: m4's two memref.allocs are now
`VPUIP.StaticAlloc` ops carrying the linear-scan offsets — the io-copy
buffer at 0, the kernel output at 1024 (the input is still live at the
kernel exec's allocation) — plus the control-edge resource entries
(consumer@0, producer@1024, …) and every NNDMA ported to 0. rope and
gqa-rot cross unchanged in class.

### The barrier-config finalization — TRANSLATED 1:1

| reference | Rust | status |
|---|---|---|
| `dialect/VPURT/interfaces/barrier_simulator.cpp` (1,023 l) | `src/vpux/core/barrier_simulator.rs` | **TRANSLATED** — the VirtualDependencyTracker, the barrier/task parse (virtual ids in walk order, the DMA-FIFO classification, producer/consumer counts), processSim, the FULL simulateBarriers loop, simulateBarriersForWlmPageApproach (the partial-WLM reversed pid assignment), linkNextIds. Honest scope: the barrier-LEGALIZATION arm is dead under the assign-pass call (barrierLegalization unset — its owner is the loud VPUIP.BarrierOptimization); BarrierWlmHandler is dead under the default ctor the assign pass uses (assign_physical_barriers.cpp:100) |
| `wlm_split_graph_to_pages.cpp` (258 l) + the barrier_pages_split.cpp assignment core + `orderExecutionTasksAndBarriers` | `src/vpux/backend/vpurt/wlm_split_graph_to_pages.rs` | **TRANSLATED (corpus-scoped), WIRED** — orderExecutionTasksAndBarriers (barrier_legalization_utils.cpp:163-320: the FIFO readiness simulation, the barrier ordering with the final-last top placement, the BarrierInfo regeneration), initializeBarrierToPageAssignment (pageSize = numBarriers/2 packing with sync-point breaks), initializeTaskToPageAssignment (task page = max(wait-bar page, prev FIFO task's page)), the wlmPage IR stamping, the SHV-no-dedicated-FIFO monotonicity check. Corpus-dead arms cited in the module: scheduleLegalizeForShvWithDpu (no DPU sync task), the empty-page dummy DMAs (page 0 carries tasks) |
| `dialect/VPURT/transforms/passes/assign_physical_barriers.cpp` (143 l) | `src/vpux/backend/vpurt/assign_physical_barriers.rs` | **TRANSLATED, WIRED** — the WLM page approach with partialWlmEnabled (PWLM_V0_1), the DeclareVirtualBarrier → ConfigureBarrier(id=realId) rewrite carrying isFinalBarrier/isStartBarrier/wlmPage |
| `optimize_barriers_slots_usage.cpp` (58 l) | `src/vpux/backend/vpurt/optimize_barriers_slots_usage.rs` | **TRANSLATED, WIRED** — removeRedundantBarrierProducersAndConsumers + updateIR + verifyBarrierSlots (the simulator's producer/consumer count check) + verifyBarriersUsersCount |
| `dialect/VPUIP/transforms/passes/add_start_barrier.cpp` (287 l) | `src/vpux/backend/vpux_ip/add_start_barrier.rs` | **TRANSLATED, deliberately NOT WIRED** — both arms (the 4-filter candidate search, the reuse arm, the explicit-DMA-list dependency). The wiring decision is recorded with golden evidence (see (c)) |

### The WLM family — the minimum the golden demands, translated; the rest proven dead

- **WlmSplitGraphToPages**: the assignment core TRANSLATED (above).
- **WlmLegalizeSplitGraphToPages**: **PROVABLY NO-OP on the m4 form** —
  all four legalization predicates are vacuous on the single
  all-tasks page (each with its citation, in pipelines.rs):
  areNoDepsGoingBeyondNeighborPage (every dep inside page 0),
  getLastTasksOnFifoPerPageWithNoUpdBar (the DMA FIFO's last task
  updates the final barrier; the SHAVE FIFO's last task updates its
  exec barrier), areBoundaryTasksFromNeighborPagesDependent (one page
  → no neighbor pairs), and the closing verifies. The rewrite body
  fires only on multi-page graphs — the WLM-enqueue session's queue.
- **FindWlmEnqueueBarrierWithPages**: **LOUD** — the enqueue-barrier
  attrs (the golden's `managedBarrier[0].work_item_idx=2,
  enqueue_count=1`) are the remaining WLM-owned content; it needs the
  handler's initializeForEnqueue + getAndLegalizeEnqueueBarrierData.
- **WlmInsertDummyDmasInPages / WlmInsertDummyBarriersInPages /
  FindWlmEnqueueDmasBarrier / InsertShaveSubmitSkipDMAs**: FWLM_V1
  only — not run under the golden config (pipelines.cpp:309-337).

## (b) The updated section ledger (the wave-9 table, rows advanced)

| golden section | owner | status after wave 10 |
|---|---|---|
| program.managedBarrier | WlmSplitGraphToPages + AssignPhysicalBarriers + OptimizeBarriersSlotsUsage (translated) + AddFinalBarrier (wave 9) + AddStartBarrier (translated, unwired) | **CONTENT MATCHED** — the chain's ConfigureBarrier table reproduces the golden's reversed partial-WLM pid geometry (3-2-1-0) with the first two entries EXACT (id, producers, consumers); residuals named (below); the byte serialization is the ELF-lowering gap |
| buffer.DDR | StaticAllocationDDR (translated) | **CONTENT LANDED** — both m4 allocs carry physical offsets (0 / 1024) as VPUIP.StaticAlloc; the golden's DDR section carries no file bytes (loader-relocated IO + const) |
| program.workItem | WlmSplitGraphToPages (translated) + FindWlmEnqueueBarrierWithPages + the bootstrap serialization | **PARTIAL** — the pages exist on our chain (all page 0, matching the 4-barrier golden form); the work-item serialization + the enqueue attrs remain |
| buffer.CMX_NN | FeasibleAllocation (still loud, sharpened) | GAP — the extent is stage-2a-dependent (the DPU workspaces); the section SIZE is config-level pinned: 0x17FC00 = COMPILER_CMX_SIZE_1_5MB (platform_resources.hpp:27), and the metadata.cmx reserve (0x14400 @ +0x3C00) matches CMX_METADATA_SIZE |
| task.dma / task.dpu / the ELF-lowering rows | unchanged from wave 9 | — |

The named residuals on the managedBarrier match (each with its owner):

1. the golden's 3rd barrier (id 1, 1/1) is the **DPU-act chain hop** —
   the stage-2a IE-tail residual (the reference routes the MatMul to
   the DPU with an act-DMA hop our SW chain does not have);
2. our 3rd barrier is the CREATE-arm finishing barrier (1,1,0) and our
   4th is the **unused net-result-exec barrier** (0,0,0) —
   ConvertAsyncOpsToTasks creates the barrier unconditionally
   (convert_async_ops_to_tasks.cpp:60 does the same in the reference);
   the reference's 4-exec DPU chain consumes every token so its 4th
   barrier is the task's own (1,0) final.

## (c) Cross-check findings vs the translated barrier machinery + the stage-21 ring-discipline knowledge

1. **The pid geometry AGREES with the ring discipline.** The golden's
   managedBarrier tables (m4 AND rope — the shave path) are
   real_id 3-2-1-0 over 4 VIDs: exactly the partial-WLM reversed
   page-0 assignment (`pid = offset + n-1-i`,
   barrier_simulator.cpp:648-651) our translated
   simulateBarriersForWlmPageApproach produces. The runtime-side
   comment in the reference explains the reversal: the ENQUEUE barrier
   must carry the LARGEST pid so the runtime's smallest-to-largest
   interrupt order processes it last (all other barriers of the page
   already reprogrammed). The stage-21 workload-side ring
   (docs/layer.md §8.4.2: bootstrap = the first BUDGET virtuals, reuse
   stride 64 past the first wrap) is the SAME discipline at a
   different scale: the golden m4's `program.bootstrap` = [0,1,2,3] —
   one bootstrap entry per used barrier, identity first-use, exactly
   the "first BUDGET virtuals carry distinct reals" law.
2. **The barrier-BUDGET discrepancy is a finding, not a bug in either
   side.** The compiler model under the 1-tile oracle descriptor
   (vcl_device_desc_t tileCount 1) budgets `getNumAvailableBarriers` =
   16 (16/tile, attributes.cpp:53-55); the stage-21 hardware probing
   found 96 physical ids (16 × 6 tiles — the real NPU4000). m4/rope
   (≤4 barriers) cannot discriminate; the FFN-scale 64/96-real
   geometries belong to the driver-emitted blobs. Recorded: any future
   corpus entry with >16 concurrent barriers would expose whether the
   golden compile actually clamps to 16.
3. **The start-barrier arm is settled by the ROPE golden (the shave
   path).** rope carries the IDENTICAL 4-entry table (3-2-1-0, bar[0]
   wi=2/enq=1) — so the reference did NOT synthesize a 5th start
   barrier even with a shave task in the graph. The mechanism: the
   compute task is ENQUEUED at the start barrier
   (managedBarrier[0].work_item_idx = the compute work item,
   enqueue_count 1) rather than waiting it in its descriptor —
   AddStartBarrier's filter #2 (consumed only by DMA tasks) passes
   because the enqueue consumption is not a descriptor wait. On OUR
   chain the kernel waits the input DMA's barrier directly, so wiring
   the (translated) pass would force the synthesize arm and diverge
   the 4-barrier golden table. The pass lands with the WLM-enqueue
   session; the golden tables are the arbiter.
4. **Three latent fidelity bugs the wiring exposed, fixed**: the
   `VPURT.task` vs `VPURT.Task` op-name mismatch (BarrierInfo had
   NEVER run on chain IR — its fixtures used the lowercase form), the
   `operandSegmentSizes` attr-name normalization (the MLIR tablegen
   convention; the chain writers used snake_case), and the
   `SwKernel`→`SW.Kernel` name match + the NPU40XX DMA-channel
   DERIVATION from the source memory kind (ops_interfaces.cpp:534-551
   — the substrate read a nonexistent channel attr and keyed every
   DMA FIFO as NOT_SPECIFIED).

## (d) What remains

- **The ELF-lowering serialization itself** (buildLowerVPUIP2ELFPipeline,
  pinned since wave 6): the container is proven; the CONTENT now has
  its prerequisites landing — the physical buffer offsets
  (StaticAllocationDDR), the barrier configs (AssignPhysicalBarriers),
  and the pages (WlmSplitGraphToPages).
- **The stage-2a dependency** (the parallel IE-tail agent's queue): the
  golden's DPU task + its act-DMA chain own the 3rd managedBarrier
  entry, the task.dpu sections, and the CMX buffer extents.
- **The WLM-enqueue session**: FindWlmEnqueueBarrierWithPages (the
  enqueue attrs / work_item_idx content), the AddStartBarrier wiring
  decision (with this session's rope-golden analysis as the input),
  and the multi-page WlmLegalize body.
- **FeasibleAllocation's pass wrapper**: the VPUNN-driven
  generateSchedule + prefetching + spilling over the translated
  scheduler core (matters the day a corpus entry needs CMX
  allocation — i.e. after stage 2a).
