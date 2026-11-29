# vpux wave 6 — session report (wave-6 session 1, 2026-11-29)

The VPUIP/NPU40XX backend lowering opening session: the **backend
pipeline skeleton** (`src/vpux/backend/`), the **async scheduling family
TRANSLATED in full** (all four members of `buildAsyncSchedulingPipeline`),
**ConvertAsyncOpsToTasks** (the async→VPURT bridge), **OptimizeAsyncDeps**,
and every backend pipeline **PINNED with the golden-config option
resolution** — LowerVPU2VPUIP, the arch40xx VPUIP DefaultHW, memory
allocation, and the VPUIP→ELF lowering. All commits green (`cargo test`
743, fmt, `zeolite blob` sha256 795525b2…c96 unchanged).

## (a) Lowering status per pipeline stage

### buildLowerVPU2VPUIPPipeline (conversion/pipelines.cpp:38-58) — PINNED
7 members, option-gated InPlaceBufferizationAnalyze resolved OFF
(core/pipelines_options.hpp:276-280). All members are loud gaps EXCEPT
the two canonicalizer slots. **THE OP-CONVERSION DECOMPOSITION finding**
(mission item 1c): the VPU→VPUIP op conversions are NOT a pattern set
of their own — they live INSIDE OneShotBufferizeVPU2VPUIP's type
converters, as the four `bufferize_*_interface` pattern files:

| pattern set | lines | converts |
|---|---|---|
| bufferize_vpu_nce_ops_interface.cpp | 1,244 | VPU.NCE* → VPUIP.NCEClusterTask (DPUTask+PPETask bodies, weight tables) |
| bufferize_vpu_ops_interface.cpp | 932 | VPU.Copy/Broadcast/... → VPUIP.Copy/DMA classes |
| bufferize_tensor_slice_ops_interface.cpp | 544 | VPU view ops → VPUIP view ops |
| bufferize_sw_ops_interface.cpp | 558 | VPU SW ops → VPUIP.SW.Kernel |
| bufferize_func_and_return.cpp + add_buffers_for_net_results.cpp | 187 | the func boundaries + the alloc/copy insertion (mission item 1b) |

### buildAsyncSchedulingPipeline (VPUIP/transforms/pipelines.cpp:23-28) — TRANSLATED
All four members, 1:1 (`backend/vpux_ip/async_scheduling.rs`):
MoveDeclarationsToTop (declaration_utils.cpp:12-32),
WrapIntoAsyncRegions (wrap_into_async_regions.cpp:34-103),
MoveViewOpsIntoAsyncRegions (:20-95), MoveWaitResultToAsyncBlockArgs
(:19-108 — including the AsyncDepsInfo::updateTokenDependencies call).

**THE FIDELITY FINDING of the session**: translating these exposed that
mlir::async::ExecuteOp's operands are SEGMENTED (dependencies | body
operands) and its results are `[token, futures...]`. The wave-3
`update_token_dependencies` replaced the WHOLE operand list (dropping
the body operands MoveWaitResult appends); fixed with the
`async-deps-count` prefix convention. WrapIntoAsyncRegions now creates
the token slot and the awaits wait on `getBodyResults()[i]` (index i+1)
— matching async_deps_info.cpp:309 `getToken()` = result 0.

### Hardware adaptation (pipelines.cpp:32-49) — ConvertAsyncOpsToTasks TRANSLATED
`backend/vpux_ip/convert_async_ops_to_tasks.rs`
(convert_async_ops_to_tasks.cpp:19-231): each async.execute inlines into
a VPURT.DeclareVirtualBarrier + one VPURT.Task per non-view body op
(wait = the exec's dependency tokens, update = the barrier when the
token has users; pure-view ops + VPURT.DeclareBuffer hoist before the
exec; exec results replaced by [barrier, …yielded values]); RemoveWait
erases the awaits or replaces them by their operand (the
traversePureViewOps single-user chain, func.return consumer gate).
The remaining 6 members are loud gaps (BreakDataFlow,
ConvertAllocationsToDeclarations, LinearizeCallOps, the two declaration
conversions).

### arch40xx VPUIP DefaultHW (NPU40XX/dialect/VPUIP/transforms/pipelines.cpp:50-368) — PINNED, ~100 members
`backend/npu40xx/pipelines.rs`: the full pass order with the
option-gated members RESOLVED for the golden config (each cited to its
`cl::init`): PWLM_V0_1_PAGES, enableOpsAsDMA=true, ShaveCodeGen/
profiling/sparsity/swizzling/SE/BTC/segmented-DMA-fusion/
async-region-outlining OFF, linearizeSchedule=false (⇒
BarrierOptimization RUNS). The translated members sit at their pinned
positions: the async-scheduling four (:159), OptimizeAsyncDeps (:169),
ConvertAsyncOpsToTasks (inside hardware adaptation, :181). Memory
allocation (:30-48) and the DMA-unrolling/optimize-copies sub-pipelines
pinned likewise.

### buildLowerVPUIP2ELFPipeline (NPU40XX/conversion/pipelines.cpp:28-167) — PINNED
`build_lower_vpuip2_elf_pipeline_40xx` + both elf subsets
(elfSubsetPipelineVPUMI :71-152 with the PWLM_V0_1 branches,
elfSubsetPipelineVPUASM :154-167): AddPlatformInfo →
SetupTaskDescriptorConstraints → ConvertVPUIP2VPUMI40XX → the WLM
machinery → VPUASM → ExpandDPUConfig → the NPUReg40XX conversions →
the ELF finalization (op offsets, CMX symbols, relocations, section
cleanup). All loud gaps; the ELF CONTAINER itself is proven
(wave-0 round-trip: all five goldens byte-identical through the 1:1
writer) — the gap is CONTENT, exactly as the plan predicted.

### VPURT (dialect/VPURT/) — surface landed
`backend/vpurt/mod.rs`: the seven-def op set (SWRunTime,
DeclareBuffer, DeclareVirtualBarrier, ConfigureBarrier, Task, Alloc,
AllocDistributed), Task's barrier operand segments
(AttrSizedOperandSegments → the `operand_segment_sizes` attr on this
substrate), the scheduling attrs (isTrailingSWLayer, wlmPage,
taskIndex, start_after, clean_after), `get_inner_task_op`. The NPU40XX
finalization passes that program it (AssignPhysicalBarriers — the
register-level barrier config the stage-21 ring-discipline knowledge
cross-checks, WlmSplitGraphToPages, OptimizeBarriersSlotsUsage, ...) are
pinned members of the DefaultHW pipeline, untranslated.

## (b) The gates

- **Structural (4a)**: `tests/vpux_wave6_backend_check.rs` — the
  pipeline chain in phase order with the translated members at their
  pinned positions; the golden-config option resolution; the
  end-to-end async→VPURT chain on a corpus-shaped fixture (two chained
  VPUIP.NCEClusterTasks → exactly 2 barriers + 2 tasks with the correct
  wait/update structure, task bodies holding the DPU tasks).
- **Section-level / full byte-equivalence (4b/4c)**: NOT REACHABLE this
  session — nothing reaches LowerVPU2VPUIP because the arch40xx VPU
  DefaultHW pipeline (wave-5 gap item 4, 50+ members) is unstarted. The
  honest deliverable is the divergence ledger below (also pinned as a
  gate test).
- **Compile-perf (5)**: not reached (follows byte-equivalence by
  construction).

### The zattn-m4 divergence ledger (the map for the next sessions)

| # | stage | owner | status |
|---|---|---|---|
| 1 | VPU DefaultHW pipeline | VPU/transforms/pipelines.cpp:100-186 | GAP (wave 5) — THE prerequisite |
| 2 | ConvertIEToVPUNCE (MatMul→NCEMatMul) | convert_IE_to_VPU_NCE_strategy.cpp | GAP (wave 5) |
| 3 | OneShotBufferizeVPU2VPUIP + the bufferize pattern sets | bufferize_vpu_*_interface.cpp | GAP (wave 6) — the op conversions |
| 4 | async scheduling + ConvertAsyncOpsToTasks | async_scheduling/ + convert_async_ops_to_tasks.cpp | **TRANSLATED** |
| 5 | the VPUIP DefaultHW tail (copies, DMA, allocation, barriers, WLM) | NPU40XX VPUIP pipelines.cpp | GAPS — order + options pinned |
| 6 | VPUIP→VPUMI40XX→VPUASM→NPUReg40XX→ELF | NPU40XX/conversion/pipelines.cpp:28-167 | GAP — container proven (wave-0) |

## (c) The remaining map to the other corpus entries

- **zattn-rope / zattn-gqa-rot**: same ledger as m4 (they convert
  IE→VPU today, wave-5); RoPE adds the SW-kernel path (RoPE is a
  specialized op → SW or decomposed on 40XX) — the shave surface enters
  at stages 3 (bufferize_sw_ops_interface) and 5 (UnrollSwKernel,
  UpdateSwKernelParams).
- **zdec2 / mnist-12**: BLOCKED one stage EARLIER (the optimize-reorders
  remainder — the parallel agent's IE tail). mnist additionally needs
  ConvToNCE (weight tables) — the largest single pattern set in stage 2.

## (d) Modeling judgments recorded (the byte gate arbitrates each)

1. async.execute results carry a placeholder i32 for the token/future
   TYPE forms; the operand/result INDEX structure is exact.
2. VPURT.Task's AttrSizedOperandSegments = flat operands +
   `operand_segment_sizes` IntArray attr.
3. MLIR walk-order nuances (post-order vs snapshot) are immaterial for
   the wrap pass (newly created ops are never revisited in MLIR either)
   — recorded in async_scheduling.rs.
4. The wave-3 fixtures updated to mark their dependency segments (the
   segment convention is now load-bearing for
   updateTokenDependencies).
