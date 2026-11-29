# vpux wave 9 — the arch40xx VPUIP DefaultHW tail session report (2026-11-29, branch stage24-elfc)

The BACKEND TAIL session: the 91-member post-bufferization DefaultHW
pipeline **fire-analyzed end-to-end** (every member classified with an
executable proof where feasible), the **io-DMA members TRANSLATED**
(the input-side DDR copy + Copy→NNDMA), and **AddFinalBarrier
TRANSLATED** (the final-barrier half of the barrier finalization).
zattn-m4 now crosses the ENTIRE DefaultHW tail — through the loud gaps
(skip-recorded, each owning its divergence) — and lands in a task graph
whose class inventory matches the golden blob's shape modulo the known
stage-2a DPU divergence. All commits green (`cargo test` 746 lib + all
suites, fmt, `zeolite blob` sha256 795525b2…c96 unchanged, all five
goldens verified against manifest.json).

## (a) The fire-analysis table (the 91 pinned members)

`src/vpux/backend/npu40xx/tail.rs` — `run_default_hw_tail` runs the
pinned list in order; every member lands in exactly one class. The m4
numbers (the counts for rope/gqa differ only in the CouldFire set's
root scans):

| class | count (m4) | members |
|---|---|---|
| **Ran** (translated) | 15 | 6× mlir.canonicalizer, 2× Core.MoveDeclarationsToTop, **AddCopyBetweenSWKernelsAndNetworkIO** (:100), **ConvertTransferOpsToDMAs** (:130), the async four (:159), OptimizeAsyncDeps (:169), ConvertAsyncOpsToTasks (:181 inside hardware adaptation), **AddFinalBarrier** (:259) |
| **NoOpProven** (executable, cited) | 27 | SetMemorySpace (all-DDR — the substrate materializes the null→DDR update at import), ConvertVPUIPCopyToSWCopy (no i4/u4 copies, :272-278), ConvertToDMA (no MemPermute/DTS/STD/Tile kernel, no Expand/Upsampling), MovePureViewOpBeforeCopy (no view-after-copy, :96-140), LegalizeRepeatingFuncCalls/LinearizeCallOps/DispatchedInliner (no func.call ops), WrapWithPermuteAsNNDMA/OptimizeExpandSubview/ConvertExpand/ConvertEltwiseToInPlace/ConvertDynamicReshapeToInPlace/InsertCopyForEltwiseInPlaceInput/OptimizeConvertDMAOp/OptimizeConcatViewCopies/FuseDDRCopiesIntoConcats/OptimizeSubviewCopies/OptimizeTileOpAsNNDMA/ConvWeightsCompression/PatchWeightsTable/UnrollDistributedOps/BatchMatMulToMatMul/SegmentHalos/ComputeHaloRegionForDPUTaskOp/Unroll{DepthToSpace,SpaceToDepth,Permute,Upsampling,Expand,PerAxisTile,Gather}DMA/SplitLargeInvariants (root-op scans, each with its pattern citation) |
| **NoOpAnalysis** (no IR mutation) | 8 | CostModelAnalysisConstruct/Destroy, CalculateAsyncRegionCycleCost, QueryArgsAllocationAnalysis, UnrollDMAAnalysis/InvalidateUnrollDMAAnalysis, RevertTileExecutorNum (branch not taken, pipelines.cpp:205-207) |
| **LoudGap** (divergence owners) | 41 | the allocation (FeasibleAllocation, StaticAllocationDDR), the declarations (ConvertAllocationsToDeclarations, ConvertFuncArgs/ViewOpsToDeclarations), the SW task form (AssignShvLogicalTaskIndex, UnrollSwKernel, UpdateSwKernelParams, AddSwKernelCacheHandlingOps, AddSwKernelInstructionPrefetch), the copy/DMA heuristics (OptimizeDMACopies, OptimizeParallelCopies, FuseLastCopy, CopyOpTiling, FuseConstants, LegalizeStridedDMAs, DetectDMASplitCandidate, NNDMATiling, SplitDMAToBalanceLoad, LegalizeNNDMADimSizes, DMAOutOfOrderOptimization, BreakDataFlow), the barrier finalization remainder (BarrierOptimization, SimplifySchedule, SplitControlGraph, InsertBarrierToMarkTheEndOfDescriptorGroup, AddPlaceholderFetchDMAsPWLM, **AddStartBarrier**, AssignPhysicalBarriers, OptimizeBarriersSlotsUsage), the WLM family (WlmSplitGraphToPages, WlmLegalizeSplitGraphToPages, FindWlmEnqueueBarrierWithPages), InferenceExecutionAnalysis |

15 + 27 + 8 + 41 = 91 ✓ (pinned by the gate). The CouldFire members
are loud by design: their root ops exist on the corpus IR and the
pattern logic is untranslated — each owns its share of the blob bytes
until translated.

### The two io-DMA translations

- **AddCopyBetweenSWKernelsAndNetworkIO**
  (add_copy_between_swkernels_and_network_io.cpp, corpus-scoped): a SW
  kernel may not read a network input directly — for every kernel
  operand whose alias root (through pure views) is a main-func block
  arg, alloc a fresh DDR buffer at the function top + `Copy(input,
  newBuffer)` before the kernel; the kernel reads the copy's result
  (:211-213 replaceUsesWithIf). `isIoDmaSwKernel` via
  SW_KERNELS_IO_DMA (sw_utils.hpp:296-298 — AttentionDMA's inputs are
  NOT copied). The call-op and tile-pattern arms are loud
  (corpus-unreachable).
- **ConvertTransferOpsToDMAs** (convert_copy_to_DMA.cpp:89-95): every
  VPUIP.Copy → VPUIP.NNDMA (Timestamp is the reference's own 40XX
  throw).

**The chain result**: m4 = 1 SW.Kernel task + 2 NNDMA tasks (the input
io-copy reading the reshaped block arg + the net-result copy) — the
golden's task-class shape (task.shave↔SW.Kernel is the stage-2a delta;
the 2 io DMAs now EXIST). rope = 1 shave task + 4 io DMAs (the OV IR's
3 Parameters — input+cos+sin — each get a copy — + the net result);
gqa = 6 shave kernels + the Gather io-DMAs. A use-list fidelity bug
was caught by the gate en route (direct operand mutation desynced the
use lists; the RAUW in ConvertTransferOpsToDMAs missed the kernel's
use — fixed with the established use-maintenance discipline).

### AddFinalBarrier

(add_final_barrier.cpp over barrier_legalization_utils.cpp:341-427):
getFinalBarriersCount (the isFinalBarrier walk), the queue map
(executor-kind keyed — the port/channel id encodings are the recorded
corpus judgment), BOTH arms. m4 takes the CREATE arm (the net-result
DMA's exec token has no users — the await was on the yielded value) →
a fresh `finishing_barrier` marked final, 4 DeclareVirtualBarriers
total. AddStartBarrier (the start-barrier half) remains the loud owner
with AssignPhysicalBarriers.

## (b) The ELF-lowering status (buildLowerVPUIP2ELFPipeline)

**NOT STARTED this session** — pinned since wave 6
(`build_lower_vpuip2_elf_pipeline_40xx` + both elf subsets,
NPU40XX/conversion/pipelines.cpp:28-167: AddPlatformInfo →
SetupTaskDescriptorConstraints → ConvertVPUIP2VPUMI40XX → the WLM
machinery → VPUASM → ExpandDPUConfig → the NPUReg40XX conversions →
the ELF finalization). The CONTAINER is proven (wave-0: all five
goldens round-trip byte-identically through the 1:1 writer); the gap
is CONTENT, and the content's prerequisites are the tail's loud gaps:
the buffer addresses (allocation), the declarations
(ConvertAllocationsToDeclarations), the barrier config
(AssignPhysicalBarriers), and the WLM pages. The task FORMS our chain
now produces (NNDMA/SW.Kernel tasks + final barrier) are the inputs
that serialization consumes.

## (c) The section-level divergence ledger (gate (b), section granularity)

The golden m4 blob parsed through OUR 1:1 reader (gate (a)'s read
side): 33 sections, every one mapped to its owning pass in
`the_golden_m4_section_ledger` (tests/vpux_wave9_tail_check.rs). The
summary:

| golden section (size) | owner | status |
|---|---|---|
| .strtab/.symstrtab/symtab*/rela.* | the ELF writer | **PROVEN (wave-0 round-trip)** |
| task.dma.0.0 (1120 B) + 0.1 (224 B) | ConvertTransferOpsToDMAs (the 2 NNDMA tasks — TRANSLATED) + the register serialization + the DPU-act DMAs | **PARTIAL — the task form exists; the descriptor serialization is the ELF-lowering gap** |
| task.dpu.invariant/variant (352/224 B) | the NCE path | **GAP — UPSTREAM (stage 2a)** |
| program.managedBarrier (96 B) | AssignPhysicalBarriers (+OptimizeBarriersSlotsUsage; AddFinalBarrier TRANSLATED) | GAP |
| buffer.CMX_NN (1.5 MB) / buffer.DDR / program.metadata.cmx | FeasibleAllocation + StaticAllocationDDR | GAP |
| MetadataSection / io.NetworkInput/Output | the .NPUByte network description | GAP |
| program.workItem/bootstrap/mapped_inference/nnrt_config, meta.PlatformInfo, note.*, perf.metrics, info.compiler.hash, compatibility_string | the VPUMI40XX/VPUASM/ELF lowering members | GAP |
| buffer.Constant.0.constant | the const serialization | GAP |

THE BYTE GATE (c) is not reachable this session: it requires (1) the
stage-2a NCE flip (the parallel IE-tail agent's queue — the golden's
DPU task), (2) the allocation + declarations + barrier-config + WLM
loud gaps, and (3) the ELF-lowering serialization itself. The ledger
above is total over the golden's section set — a row going green is
the queue advancing, and the test fails if a new section appears
without an owner.

## (d) Compile-perf

Not measured — no blob emission yet (follows byte-equivalence by
construction). Note for that session: valgrind (memcheck/heap) is now
available on this host for the compile-chain allocation profiling.

## The wave-9 fidelity notes

1. **The LegalizeRepeatingFuncCalls pin fix**: the wave-6 pin had the
   guard inverted — `if (!DebatcherOptions::isAvailable(options))`
   ADDS the pass for the default compile (pipelines.cpp:125-127);
   corpus no-op (no func.call ops).
2. **The wave-8 '2 DMA tasks' reading corrected**: the golden's
   task.dma.0.<n> sections are DMA descriptor LISTS (m4: 1120+224 B),
   not one section per task — the per-descriptor count is only
   knowable at serialization.
3. **ConvertAsyncOpsToTasks** now runs INSIDE the tail at its pinned
   position (the hardware-adaptation entry flipped from gap to the
   translated pass; the two loud members before it are skipped with
   the wave-8 chain's proven alloc-form behavior).
4. Modeling judgments (the byte gate arbitrates): the substrate does
   not materialize net.NetworkInfo (the io-copy pass treats every
   module as having one); the DenseMap iteration order for
   multi-kernel entries is walked in program order (m4/rope have one
   kernel — immaterial; flagged for gqa); the queue map is
   executor-kind keyed (the DMA port/channel + shave-list id
   encodings land with their first consumer).
