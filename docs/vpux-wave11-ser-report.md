# vpux wave 11 — the SERIALIZATION session (2026-11-30, branch stage25-ser)

The ELF-lowering stage's opening session: **the AddStartBarrier wiring
decision resolved by golden-byte evidence** (the wave-10 hypothesis
corrected), **the WLM-enqueue remainder translated**
(FindWlmEnqueueBarrierWithPages), **BarrierOptimization translated**
(the rope barrier merge), and **gate (b) opened —
program.managedBarrier + program.bootstrap byte-identical vs the
golden, m4 AND rope**. All commits green (`cargo test` 766 lib + all
suites, fmt, `zeolite blob` sha256 795525b2…c96 unchanged, goldens
verified against manifest.json).

## (a) The wiring decision — RESOLVED, the wave-10 hypothesis corrected

The golden's own bytes (the task.dma descriptor lists + the shave
invocation barrier masks decoded through the 1:1 reader; the masks are
over REAL ids — verified by the producer/consumer counts agreeing
entry-for-entry):

| evidence | the reading |
|---|---|
| rope task.dma.0.0[2]: width-0, prod mask real 3 | `createSyncDMA(..., "start_barrier_sync_dma")` (add_start_barrier.cpp:265-278) — the SYNTHESIZE arm's no-transfer SyncDMA producing the start barrier |
| rope task.dma.0.0[3] (the input copy): cons mask real 3 | `firstDma.getWaitBarriersMutable().append(startBarrier)` (:278-279) |
| the SHAVE invocation: wait real 2, post real 1 | the compute task does NOT descriptor-wait the start barrier — it is ENQUEUED there (managedBarrier[0].work_item_idx=2, enqueue_count=1), and that content is created LATE (FindWlmEnqueueBarrierWithPages at :316, after AddStartBarrier at :273) |
| m4/rope managedBarrier = 4 entries, pids 3-2-1-0 | the net-result exec's `DeclareVirtualBarrier` — Pure (VPURT ops.td:128-135), unused — is erased by the canonicalizer immediately after ConvertAsyncOpsToTasks (buildHardwareAdaptationPipeline :43), BEFORE AddFinalBarrier/AddStartBarrier/AssignPhysicalBarriers |

**The wave-10 "reuse arm" hypothesis is corrected**: at :273 the
reference's graph is still descriptor-wait form (the enqueue form is
created at :316), AddStartBarrier's filter #2 kills every candidate,
and the reference SYNTHESIZED. The wave-10 residuals both dissolve:
the golden's 3rd barrier (1,1,1) was never a stage-2a DPU-act hop —
it is the kernel-exec barrier our SW chain has too — and our 4th
"unused net-result-exec barrier" is the DCE gap, not a chain-property
difference.

Landed: the synthesize arm 1:1 in `backend/vpux_ip/add_start_barrier.rs`
(+ a use-maintaining `set_task_barrier_operands` — the wave-9
discipline; a direct operand write desynced the arena use lists),
`HardwareAdaptationCanonicalizerPass` (the substrate canonicalizer +
the mlir trivially-dead erasure over the VPURT Pure declarations;
ConfigureBarrier is NOT Pure, ops.td:172-180, and is never erased),
and the pass WIRED at its pinned tail position.

## (b) The reference-dump ground truth (scripts/vpux-refdump.sh zattn-rope)

The developer-build reference (0ce4ad625) dumped the IR before
SplitControlGraph / BarrierOptimization / AddStartBarrier /
AssignPhysicalBarriers:

- the reference's io-copies are **CHAINED** (each waits the previous
  copy's barrier — the AddAsyncSchedulingDependencies form; ours are
  parallel — a recorded async-family divergence, immaterial to the
  final table);
- BarrierOptimization's `removeExplicitDependencies` nukes the
  same-FIFO chain barriers, leaving the middle copies EMPTY and ONE
  input barrier produced by the LAST copy — the golden's exact
  descriptor-mask form;
- the final pre-Assign graph is EXACTLY our chain's form
  [SyncDMA→start, input waits start, cos EMPTY, sin produces, kernel,
  result→finishing] — the reference's AssignPhysicalBarriers runs on
  barrier-less middle tasks and succeeds, which exposed our VDT
  sentinel bug (below);
- **two new named divergences**: the reference's io-copies go
  **DDR→CMX** (the shave kernel reads CMX workspace buffers @98304+;
  ours copy DDR→DDR — the CMX-vs-DDR allocation for SW kernel inputs,
  the FeasibleAllocation lineage) and the **FetchDMA placeholder**
  (AddPlaceholderFetchDMAsPWLM — the SHAVE descriptor-group fetch,
  still a loud gap).

## (c) The translations

| reference | Rust | status |
|---|---|---|
| `find_wlm_enqueue_barrier_with_pages.cpp` (84 l) over barrier_pages_split.cpp:202-221/3479-3563 | `backend/vpurt/find_wlm_enqueue_barrier_with_pages.rs` | **TRANSLATED (corpus-scoped), WIRED** — the start-barrier location, the single-page enqueue rule (DMA→bootstrap, non-DMA→the start barrier), the prev-per-queue monotonic rule; the enqueue attr as the task's `enqueueBarrier` (the substrate judgment for the reference's dedicated operand slot) |
| `barrier_optimization.cpp` (239 l) | `backend/vpux_ip/barrier_optimization.rs` | **TRANSLATED (corpus-scoped), WIRED** — orderByConsumption added to `order_execution_tasks_and_barriers` (wlm_split), optimizeBarriers (PWLM DMA_NN set), removeRedundant/removeExplicitDependencies + mergeBarriers (:48-142) + postProcessBarrierOps (the unused-barrier erasure) |
| the WLM section emitters | `elf_out/wlm_sections.rs` | **NEW** — the managedBarrier (24-B VpuTaskBarrierMap entries) + bootstrap emitters + the work-item INDEX model (one work item per DMA descriptor list — the maximal DMA runs between compute tasks — then the compute tasks; the kernel = wi 2) |

**Two latent 1:1 fidelity bugs the merge exposed, FIXED**:
1. the `VirtualDependencyTracker` missed hpp:69-70's `_deps(1)`
   pre-seeded EMPTY sentinel — our dep 0 aliased the first real
   dependency, and empty tasks (the FIFO-trimmed middle io-copies —
   the golden's OWN form) re-executed it, corrupting the barrier
   counts and deadlocking the WLM simulation;
2. `update_ir_for_task` never dropped the task's stale use-list
   entries — phantom uses on removed barrier values broke the
   unused-barrier counts.

## (d) The gates

- **the full managedBarrier tables EXACT** (m4 + rope):
  [start(3,1,1) wi=2/enq=1, input(2,1,1), kernel-exec(1,1,1),
  finishing(0,1,0)] — both wave-10 residuals dissolved;
- **gate (b) OPENED**: `the_wlm_sections_are_byte_identical_to_the_
  golden` — the 96-B program.managedBarrier (incl. the enqueue
  content) and the 16-B program.bootstrap, byte-for-byte, both
  entries;
- the WLM-enqueue attrs gated: the kernel enqueues at the start
  barrier, the DMAs at bootstrap, and the start barrier's descriptor
  consumers stay exactly the input DMA (the enqueue consumption is
  not a descriptor wait);
- the ELF-lowering fire analysis TOTAL over the pinned member list
  (every member of buildLowerVPUIP2ELFPipeline + both elf subsets
  classified: byte-green / no-option / corpus-no-op / loud, each with
  its citation — `the_lower_vpuip2_elf_pipeline_fire_analysis`).

## (e) The updated section ledger (the wave-9/10 table, rows advanced)

| golden section | status after wave 11 |
|---|---|
| program.managedBarrier | **BYTE-IDENTICAL** (m4 + rope) |
| program.bootstrap | **BYTE-IDENTICAL** (m4 + rope) |
| program.workItem | PARTIAL — the work-item INDEX model byte-proven (the kernel = wi 2); the 64-B entries + the wi_desc_ptr relocations remain |
| buffer.DDR | CONTENT LANDED (wave 10) — the offsets exist as StaticAlloc; the byte serialization remains |
| task.dma.* | PARTIAL — the task form + the barrier masks now EXACTLY the golden's shape (the reference dump proves it); the descriptor serialization + the CMX-destination divergence remain |
| task.dpu.*, buffer.CMX_NN | GAP — UPSTREAM (stage 2a) |
| everything else (MetadataSection, io.Network*, symtab/rela content, perf.metrics, notes, hash, compatibility, mapped_inference, nnrt_config) | GAP — the ELF-lowering loud set (the fire analysis names each owner) |

## (f) What remains (the named queue)

- **ConvertVPUIP2VPUMI40XX** — the core lowering: the task sections
  (task.dma descriptor lists — the 224-B VpuDmaTask forms), the
  work-item entries, the mapped-inference op. The barrier/bootstrap
  halves are byte-green; this is the largest single remainder.
- **The CMX-vs-DDR divergence** — the reference's shave inputs live in
  CMX (the FeasibleAllocation lineage; affects the DMA descriptors'
  addresses + buffer.CMX_NN extents). Stage-2a-adjacent.
- **AddPlaceholderFetchDMAsPWLM** — the FetchDMA placeholder task the
  reference inserts before the start barrier.
- **The .NPUByte network description** (MetadataSection,
  io.NetworkInput/Output) through the wave-1 emitters.
- **The ELF finalization set** (symbol table content, relocations,
  offsets, the compiler hash) — the container is wave-0 proven.
- **The async-family chaining divergence** (the reference chains the
  io-copy execs; ours are parallel — immaterial to the final table,
  flagged for the first multi-barrier corpus entry where it could
  matter).
