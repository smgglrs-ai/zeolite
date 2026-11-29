# vpux wave 8 (stage 3) — OneShotBufferizeVPU2VPUIP session report (2026-11-29, branch stage24-bufz)

Divergence-ledger **stage 3 — the bufferization boundary** —
TRANSLATED 1:1 (corpus-scoped): the one-shot driver (mlir semantics
mirrored onto the arena, per the substrate decision), the
`bufferizeOp` overload family the three NCE-free entries need
(const.Declare / the Reshape template / the SW-layer path with the
full `VPUIP.SW.Kernel` + `@VPU.SW` + `SwKernelRun` construction), and
`createAddBuffersForNetResults`. **The headline: zattn-m4/rope/gqa-rot
now cross IE→VPU→[DefaultHW prefix]→[bufferization]→[the async family
+ ConvertAsyncOpsToTasks] and land in a VPURT.Task graph — the first
corpus entries past the boundary, their inventories oracle-pinned.**
All commits green (`cargo test` 739+, the oracle re-pinned with six
new stage lines + honest BLOCKED lines for zdec2/mnist-12, fmt,
`zeolite blob` sha256 795525b2…c96 unchanged, all five goldens verified
against manifest.json).

## (a) The translation (with citations)

### The driver — `lower_vpu2_vpuip/one_shot_bufferize.rs`

The reference pass body is three lines
(one_shot_bufferize_VPU_to_VPUIP.cpp:41-51):
`getOneShotBufferizationOptions()` then
`mlir::bufferization::bufferizeOp(moduleOp, options, state)`. The mlir
machinery is MIRRORED (substrate decision, docs/vpux-translation.md §3),
each mirrored piece cited in the module doc:

- **The options** (utils/rewriter.cpp:513-582):
  bufferizeFunctionBoundaries=**true**, allowUnknownOps=**true**,
  copyBeforeWrite=false, testAnalysisOnly=true — and because the pass
  calls `bufferizeOp` DIRECTLY (not `runOneShotBufferize`), no analysis
  ever runs: testAnalysisOnly is inert here (the E#118032 comment's own
  subject), and `removeBufferizationAttributes` (:23-30) is the no-op
  safeguard it is in the reference. The opFilter dialect set and the
  three type-converter hooks all route through `vpux::getBufferType`.
- **The walk**: mlir's post-order walk over the module, terminators
  skipped (handled by the func-boundary conversion). On the
  straight-line single-block corpus funcs, program order IS the
  post-order — the mirror is a program-order sweep per func body.
- **getBuffer** (utils/rewriter.cpp:663-669 `bufferizeOperands`): the
  recorded mapping + the boundary-converted function args; the mlir
  `createAlloc` fallback for unfiltered producers is unreachable on the
  corpus and fails loudly.
- **replaceOpWithBufferizedValues** = record mapping + RAUW + erase
  (the observable end state of mlir's rewriter cleanup).

**THE TYPE JUDGMENT (load-bearing)**: `vpux::getBufferType`
(rewriter.cpp:596-625) maps a ranked tensor onto its buffer form via
`tensorToBuffer` — same shape, order, element type and memory space.
This substrate's `NdType` already IS that unified form (the mem space
is a field), so bufferization here is purely an **op-level rewrite**:
the func-boundary signature conversion is the identity on types, and
the blob-facing memref/tensor spellings live with the ELF stage.

### The op conversions

| VPU op | VPUIP form | reference |
|---|---|---|
| const.Declare | const.Declare (buffer type, content carried) | bufferize_vpu_ops_interface.cpp:884-893 |
| VPU.AffineReshape/Reshape/Squeeze/Unsqueeze | VPUIP.GenericReshape | :215-224 (the template) + :911-914 |
| VPU.MatMul | VPUIP.SW.Kernel(builtin_MatMul) | bufferize_sw_ops_interface.cpp:109-224; kernel info sw_kernel.cpp:1623-1638 (the transpose checks + the NCHW/CHW layout gate) |
| VPU.RoPE | SW.Kernel(builtin_RoPE) | sw_kernel.cpp:3282-3306 (the four-mode entry table) |
| VPU.Add | SW.Kernel(builtin_Add) | sw_kernel.cpp:1749-1751 |
| VPU.Gather | SW.Kernel(builtin_Gather) | sw_kernel.cpp:1253-1262 (axisParam via computeReverseMemDim :348-359, batchDims, indicesRank) |
| VPU.AttentionDMA | SW.Kernel(builtin_AttentionDMA) | sw_kernel.cpp:2633-2697 + :1025-1047 (the io-bit mask :204-221, the packed padSize/threshold word — threshold = f16::lowest + 500.0, passes.hpp:383-387 + core/pipelines_options.hpp:27 — the runInfo word {numShaves=2:NPU40XX attributes.cpp:186-190, numTiles=1}, the flash-only window/smooth words) |

The SW-layer path is the full `bufferizeSWLayerOp`
(bufferize_sw_ops_interface.cpp:109-224) minus the DMA-convertible arm
(:99-101 — MemPermute/SpaceToDepth/DepthToSpace/PerAxisTile; loud):
per-result `memref.alloc` (allocate_buffers.cpp:24-67),
`initSwKernelRuntime` (sw_utils.cpp:177-221 — the @VPU.SW module, the
"runtime" nnActEntry kernel func, `VPURT.SWRunTime` with the
[4096; tiles×shaves=2] stacks, no prefetch on 40XX),
`createBuiltInFunction` (:66-175 — the "builtin_" + op-name symbol,
the unranked-memref arg spellings, the kernel_entry/kernel_code/
kernel_name/task_type attrs), the `VPUIP.SW.Kernel` op (ops.td:1135 —
inputs ++ output_buffs, AttrSizedOperandSegments, results mirroring
the output buffs) and `initSwKernel` (:254-324 — the body block args
and the single `SwKernelRun` carrying the kernel args as an ArrayAttr,
the new substrate `Attribute::Array` form).

### createAddBuffersForNetResults — `add_buffers_for_net_results.rs`

add_buffers_for_net_results.cpp:63-105 over
allocate_buffers_for_net_results.cpp:34-125: `updateFuncOp` (the
appended entry args), `updateReturnOps<VPUIP::CopyOp>` (the copy
before each return, the operand becomes the copy's output),
`updateCallsForNetResults` (no call ops on the corpus — a call op is a
loud error, the tryEliminateResultCopy machinery untranslated). The
golden-config resolution: useMemrefForHostFunctionBufferization=FALSE
(core/pipelines_options.hpp:288).

## (b) THE GATE — the VPURT.Task inventory (oracle-pinned)

The chain (tests/vpux_wave8_bufz_check.rs + the oracle's new 26-31
stage lines):

| entry | stop member (wave-7) | DefaultHW skip record | post-chain inventory |
|---|---|---|---|
| zattn-m4 | VPU.TilingStrategyAssignment | **3 members**: TilingStrategyAssignment, OutputPipelineTiling, ApplyTiling | GenericReshape 2, SW.Kernel 1 (builtin_MatMul), SwKernelRun 1, Copy 1, alloc 1 ([1,4,1,8] f16 = 64 B), SWRunTime 1, @VPU.SW {builtin_MatMul, runtime}, **2 tasks** (SW.Kernel + Copy), 2 barriers |
| zattn-rope | VPU.TilingStrategyAssignment | (same prefix shape) | SW.Kernel 1 (RoPE), SwKernelRun 1, Copy 1, alloc 1, **2 tasks**, 2 barriers |
| zattn-gqa-rot | VPU.ConvertOpToDMAForPerformantExecution | (probe-pinned: NOTHING fires) | SW.Kernel 6 (Add/AttentionDMA/Gather×2/RoPE×2), SwKernelRun 6, GenericReshape 9 (5 outer + 4 async-family clones), Copy 1, alloc 8, **7 tasks**, 7 barriers |
| zdec2 | — | — | **BLOCKED** at VPU.PermuteCast (bufferizable, pattern untranslated — the oracle line names it) |
| mnist-12 | — | — | **BLOCKED** at VPU.MemPermute (the isDMAConvertibleSwOp arm) |

The m4 buffer structure is pinned op-by-op: the ONE alloc's shape and
size, the task bodies (SW.Kernel with its SwKernelRun region intact
through the async wrap, Copy), the kernel-function symbol, the
@VPU.SW table attrs (kernel_entry=matmul, kernel_code=matmul.cpp,
task_type=COMPUTE, runtime=nnActEntry).

## (c) The section-level divergence vs the golden blob

The golden zattn-m4 blob's task sections: **1 DPU task + 2 DMA tasks,
zero shave tasks** (task.dpu.invariant/variant + task.dma.0.0/0.1).
Ours: 1 SW.Kernel task + 1 Copy task. The delta owners, recorded in
the gate's ledger:

- the golden's **DPU task** needs the MatMul to become NCEMatMul —
  the stage-2a IE-tail residual owns that (the wave-7 finding, now
  THE binding constraint for m4's bytes);
- the golden's **2 io DMA tasks** vs our 1 Copy task — the VPUIP
  DefaultHW tail + the ELF lowering own those forms (the input-side
  DMA does not exist on our chain: the SW kernel reads the func arg
  directly);
- rope is the closest comparable: golden = 1 shave task + 2 DMA;
  ours = 1 SW task + 1 Copy task — the shave task MATCHES in class,
  the io DMAs are the recorded delta.

## (d) The three fidelity fixes found by the chain (each gate-pinned)

1. **The async wrap clone dropped regions** (async_scheduling.rs) —
   mlir's `OpBuilder::clone` carries regions with an IRMapping; the
   wave-6 form was immaterial for regionless fixture ops, LIVE the
   moment SW.Kernel bodies get wrapped. Fixed with a deep clone
   (`clone_op_deep`, value-mapped).
2. **VPUIP.CopyOp was missing from the async-layer surface** —
   `redirectOpInterfacesForVPUIP` (dialect/VPUIP/IR/ops.cpp:746-757)
   attaches AsyncLayerOpModelForDMA to Copy/Timestamp/Expand outside
   the TaskOp .td class; without it the net-result copies stay
   unwrapped and RemoveWait fails on their awaits. Added with the
   citation.
3. **Two greedy-driver semantics the wave-6 translations approximated**:
   - MoveViewOpsIntoAsyncRegions runs under `applyPatternsGreedily` +
     `GreedySimplifyRegionLevel::Normal` (rewriter.cpp:428-434), whose
     `simplifyRegions` runs `runRegionDCE` (RegionUtils.cpp:1080-1094)
     — the dead outer view op is ERASED. Mirrored as a fixpoint DCE
     over pure views (the wave-6 fixtures re-pinned: the outer SubView
     with no remaining uses now disappears, as in the reference).
   - `mlir::isOpTriviallyDead` treats ops WITHOUT a modeled
     memory-effect interface as having side effects (conservative);
     the substrate DCE in passes/drivers.rs erased the resultless
     SwKernelRun. Fixed to the modeled layer-op surface (IE/VPU/const).
     **Cross-boundary note**: this one line is in `src/vpux/passes/`
     (shared substrate infra, same class as the `Attribute::Array`
     addition to ir/) — flagged for the merge with the IE-tail agent.

## (e) The updated divergence ledger

| # | stage | status |
|---|---|---|
| 1 | VPU DefaultHW pipeline | PINNED + PREFIX-PROVEN + **SKIP-RECORDED** (this wave): m4's skip record is exactly 3 members (the tiling trio); the rest is translated or no-op-proven |
| 2 | ConvertIEToVPUNCE | TRANSLATED (wave 7), corpus no-op — the NCE divergence is upstream |
| 2a | the IE-tail residual | **THE BINDING CONSTRAINT for m4's blob bytes** (the golden's DPU task proves the reference routed the MatMul to the DPU) |
| 3 | OneShotBufferizeVPU2VPUIP + the bufferize pattern sets | **TRANSLATED (this wave, corpus-scoped)** — the m4/rope/gqa op set; every other bufferizable op loud (zdec2 blocks at PermuteCast, mnist at MemPermute — the recorded queue) |
| 4 | async scheduling + ConvertAsyncOpsToTasks | TRANSLATED (wave 6) + the three wave-8 fidelity fixes |
| 5 | the VPUIP DefaultHW tail | GAPS — order + options pinned; the io-DMAs and barrier config live here |
| 6 | VPUIP→VPUMI40XX→VPUASM→NPUReg40XX→ELF | GAP — container proven; the task-section content lives here |

## (f) What remains to zattn-m4 byte-equivalence

1. **The stage-2a IE-tail residual** (the parallel agent's queue):
   fuse-add-to-conv-bias, the MemPermute positioning tail, the 2nd
   propagate-affine-reshape, activation-channels expansion — landing
   it makes ConvertIEToVPUNCE fire the MatMul→NCEMatMul conversion,
   which flips the SW.Kernel task into the NCEClusterTask path
   (bufferize_vpu_nce_ops_interface.cpp — the one bufferize file still
   untranslated, 1,244 l).
2. **The tiling trio** (the 3-member skip record): TilingStrategyAssignment,
   OutputPipelineTiling, ApplyTiling — the cost-model decisions the
   DPU task's workloads need.
3. **The VPUIP DefaultHW tail + the ELF lowering**: the io DMAs, the
   barrier config (AssignPhysicalBarriers), WLM pages, and the
   task-section serialization (task.shave.range/invocation,
   task.dpu.invariant/variant, task.dma).
4. The auxiliary-buffer insertion for AttentionDMA (a skipped DefaultHW
   member owns the aux operand our substrate op lacks — recorded in
   sw_kernel.rs).

## (g) No-regression

- 739 lib tests + every integration suite green (the three wave-6
  async fixtures re-pinned to the corrected greedy-driver semantics,
  with citations).
- The oracle re-pinned: stages 26-31 for the three crossing entries +
  the honest BLOCKED lines for zdec2/mnist-12 (a BLOCKED line moving
  is the translation queue advancing).
- fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; all five goldens verified against manifest.json.
