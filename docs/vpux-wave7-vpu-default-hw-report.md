# vpux wave 7 — session report (wave-7 session 1, 2026-11-29, branch stage23-vpudpp)

The arch40xx **VPU DefaultHW pipeline** — divergence-ledger stage 1, the
named prerequisite between IE→VPU conversion and LowerVPU2VPUIP — is
**PINNED in its flattened, option-resolved form (80 members)**, its
**fire analysis is made executable** (self-checking no-op proofs — the
corpus entries run IE→VPU→[VPU DefaultHW] and stop at their NAMED
binding member with the IR provably unchanged through the crossed
prefix), and **VPU.AdjustMemorySpace is TRANSLATED 1:1** (the first
post-stage-2 firing member — the NCE CMX-copy insertion). All commits
green (757 tests, fmt, `zeolite blob` sha256 795525b2…c96 unchanged).

## (a) The flattened pipeline + the CORRECTED option resolution

`src/vpux/dialect/vpu/transforms/pipelines.rs` —
`VPU::arch40xx::buildDefaultHWPipeline`
(NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186 @ 0ce4ad625),
flattened through buildIncrementalPipeline (:21-75),
buildTilingPipeline (dialect/VPU/transforms/pipelines.cpp:171-227),
buildVFPipeline (:292-320), buildNCEWorkloadsPipeline (NPU40XX :80-93),
buildWeightsSparsityPipeline (dialect :125-133) and
buildActivationSparsityPipeline (dialect :101-119). **80 members**:
11 translated/pass slots (9 canonicalizer slots + AdjustMemorySpace +
EfficientIROrder-as-proof), 66 no-op proofs, 3 loud gaps.

### The option resolution (the wave-6 method, one level deeper)

The wave-6 method ("resolve every option-gated member to its cl::init
default") is refined by two mechanisms the VPU-dialect pipeline exposes:

1. **`PublicOptions(ArchKind)`** (core/public_options.hpp:173-180) —
   the vcl flow constructs DefaultHWOptions40XX from the device arch,
   and the constructor ASSIGNS arch-dependent values:
   `enableSEPtrsOperations = (arch >= NPU40XX) = TRUE`,
   `enableActivationSparsity = "auto"` (= ENABLED:
   sparsity_utils.cpp:50-55 counts AUTO as enabled),
   `enableDMAProfiling = "false"` on 40XX.
2. **`matchAndCopyOptionValuesFrom`** (the OpenVINO MLIR fork,
   PassRegistry.cpp:280-291) — the converting constructors
   (`MCAndTilingOptionsBase(options)`, `TilingOptions(options)`) copy
   same-named options UNCONDITIONALLY, default values included. So
   `vertical-fusion` (VPU DefaultHWOptionsDialectBase init **true**,
   passes.hpp:788-790) overwrites TilingOptions' own false default —
   **vertical fusion is ON** — and `output-pipelining`
   (PublicOptions init **true**) and `pipelining` (core init **true**)
   propagate likewise.

**CORRECTION of the wave-6 module doc**: "sparsity OFF" is wrong for
the DefaultHW option set — weights sparsity (public_options.hpp:66-67,
init(true)), activation sparsity (AUTO) and SE-ptrs operations are all
ON; they are opt-OUT options. The 40XX reference lit test
(tests/lit/NPU/dialect/VPU/pipelines/default_hw_mode_40XX.mlir)
confirms the members run — its CHECK lines show `#const.Sparsify<false>`
+ GroupSparseTensor on NCE weights, VF-outlined `@main_vf1/vf2`
functions and `@main_outline1` (OutlineEntireMainContent — ON,
core:229-232). The wave-6 VPUIP-side pins (enableCompressWeightsBTC,
segmented-DMA-fusion, …) are unaffected.

**The 1-tile oracle kills the multi-cluster machinery INSIDE the
members**: the oracle device descriptor passes tile_count = 1
(src/vpux/vcl.rs:96-100), and `getValidTileValue`
(model_preprocessor.cpp:138-153) makes that the compile's tile count —
so `MultiClusterStrategyAssignment` early-returns
(`if (tileOp.getCount() < 2) return;` multi_cluster_strategy_assignment.cpp:93-95)
and no op ever carries a `multiClusterStrategy` attr, which makes
`MakeOpsWithDistributedTensor` (:76-79), `MakeDistributedCopies` and
`AdjustDistributedTensorAroundOps` chained no-ops. (The lit test's
DistributedTensor-everywhere output is the 6-cluster platform default —
NOT the golden config.)

### The fire analysis (the inventory discipline, per member)

Status key: **no-op** = proven (the entry's run() re-verifies the
proof every time), **fires** = the proof breaks loudly today,
**post-stage-2** = no-op today only because ConvertIEToVPUNCE
(ledger stage 2) has not landed NCE ops — the proof is keyed on
`VPU.NCE*` absence and WILL break the day stage 2 lands.

Corpus state entering the pipeline (wave-5 gate):
zattn-m4 {AffineReshape 2, MatMul 1, const 1} · zattn-rope {RoPE 1} ·
zattn-gqa-rot {Add 1, AffineReshape 6, AttentionDMA 1, Gather 2,
RoPE 2, const 2}.

| member (pipelines.cpp:) | status | the proof / the debt |
|---|---|---|
| Shave.MaterializeScratchBuffers (:105) | no-op | walks Shave::ExternalKernelOp (:118-120) — none |
| Shave.HandleExternalKernelTilingRequirements (:106) | no-op | external kernels only |
| ConcatRepeatingBlocksOutlining (:109) | no-op | VPU.Concat absent |
| canonicalizer (:112) | no-op* | AffineReshapeOp::fold fires only on identity/const-fed forms (affine_reshape.cpp:842-857) — asserted |
| ConvertOpToDMAForPerformantExecution (:115) | **FIRES on gqa-rot** | all 5 patterns root at VPU.Gather/GatherDMA (:90-478); gqa's 2 Gathers break the proof — m4/rope no-op |
| MoveConvertAroundViewLikeOps (:116) | no-op | VPU.Convert absent |
| AdjustForOptimizedLayers (:117) | no-op | pattern roots SoftMax/Multiply/Gelu/Convert/Swish (:99,:369,:914-916) absent |
| DetectionOutputDecomposition (:118) | no-op | VPU.DetectionOutput absent |
| SplitRealDFTOps (:119) | no-op | RDFT/IRDFT/DFT/IDFT absent |
| AdjustLSTMCellInputs (:120) | no-op | VPU.LSTMCell absent |
| canonicalizer (:121) | no-op* | as :112 |
| SplitSEOps + LowerOpsToSENCE (:123-125, ON) | no-op | roots Interpolate/Roll + Interpolate/TransposedConv/GroupConv/Pad/Roll absent |
| FuseConvert (:128) | no-op | VPU.Convert/GroupQuantCorrection absent |
| EnsureNCEOpsSizeRequirements#1 (:130) | **post-stage-2** | VPU.NCE* absent |
| OptimizeConcat#1 (:135) | no-op | VPU.Concat absent |
| SparsifyWeights (:137, ON) | **post-stage-2** | candidates need NCEOpInterface + weights table + ≥8-bit weights (:150-176); the lit test fires it on NCE weights |
| RecomputeSparsityPtrs (:132) | post-stage-2 | chained on SparsifyWeights' GroupSparseTensor forms |
| act-sparsity chain (:138-141, ON) | no-op | WrapOps… needs an ALREADY-SparseTensor-typed operand/result (:146-156); the follow-ups need Sparsify/Desparsify ops |
| AddExplicitPaddingBeforeNCEPermute (:144) | no-op | VPU.NCEPermute absent |
| DetectInPlaceEltwise (:146) | post-stage-2 | VPU.NCEEltwise absent |
| CostModelAnalysisConstruct (:148) | no-op (no IR mutation) | :36-51 constructs cached analyses only |
| DecomposeMVN (:23) | no-op | VPU.MVN absent |
| MultiClusterStrategyAssignment (:25) | no-op (CONFIG) | tile count 1 guard :93-95 |
| ConvertNCEInterpolateToDW (:28) | no-op | VPU.NCEInterpolate absent |
| ManualStrategyUtils#1-4 | no-op (CONFIG) | write/read/dump flags all false |
| SplitGRUSequence / ApplyTilingMVN1Sum / TileLSTMSequence (:32-34) | no-op | GRUSequence/MVN1Sum/LSTMSequence absent |
| EnsureNCEOpsSizeRequirements#2 + OptimizeConcat#2 (:36-41) | post-stage-2 / no-op | as above |
| FlashSDPATiling (:174) | no-op | VPU.SDPA absent |
| **TilingStrategyAssignment (:176)** | **GAP — THE in-stage binding member** | walks TilingBuilderOpInterface (MatMul/RoPE/Gather/Add — ALL corpus compute ops); the decision needs LayerCostModel/VPUNN; probable no-op on ≤4 KB buffers but NOT provable |
| ConvolutionSplitOverInputChannel (:184, ON) | no-op | VPU.Convolution absent |
| WrapVerticalFusionRegion (:294, ON) | **FIRES on rope/gqa-rot** | RoPE (specialized.td:647) and Add (eltwise.td:24) implement VerticalFusionOpInterface and `isVFSupported()` defaults TRUE (ops_interfaces.td:683-690) — no-op only on m4 (MatMul/Gather lack the interface) |
| MoveViewOpsToVF / MergeVfSubgraphs / UnrollUnusedVF / VFOutlining / VfTiling | no-op on m4; chained on the wrap elsewhere | VPU.VerticalFusion regions absent iff the wrap did not fire |
| **EfficientIROrder (:193/:300)** | no-op on m4/rope; **FIRES on gqa-rot** | the reorders need >1 NCE/SW compute op or Concat (:70-90) — m4/rope have exactly 1; gqa has 5 |
| **OutputPipelineTiling (:208, ON)** | **GAP** | walks TilingBuilderOpInterface (:167) |
| **ApplyTiling (:219)** | **GAP** | applies the attrs TilingStrategyAssignment assigns |
| CorrectStorageElementTableSeSizeForSEPDWConv (:226) | no-op | VPU.StorageElementTable absent |
| BoundedTensorsToDynamicDimsMask / DynamicDimsMaskToBoundedTensors (:54/:68, ON) | no-op (CONFIG) | BoundsRepresentationInterface / dynamic-dims types — static compile |
| MakeOpsWithDistributedTensor (:57) | no-op (proof) | no multiClusterStrategy attr exists (1-tile chain) |
| ComputeInterpolateCoordinates (:59) | no-op | VPU.Interpolate absent |
| MakeDistributedCopies / AdjustDistributedTensorAroundOps (:63-64) | no-op (CONFIG) | no distributed types (1-tile chain) |
| **AdjustMemorySpace (:161)** | **TRANSLATED** | NCE-only legality; no-op today, fires on every NCE op post-stage-2 |
| OptimizeSharedInputCopyForConcat / OptimizeConcat#3 / CMXConcat / MoveReflectPadToCMX (:162-168) | no-op | VPU.Concat absent (MoveReflectPadToCMX walks ConcatOp — :365) |
| MoveTensorOpsToCMX (:169) | post-stage-2 | NCEOpInterface walk (:44) |
| NCEWorkloads four (:86-89) | post-stage-2 | NCEOpInterface patterns |
| canonicalizer (:173) | no-op* | as :112 |
| AdjustDynamicOpsBeforeBufferization (:179) | no-op | VPU.Unsqueeze absent |
| LegalizeDynamicShapeConcatForSWLayers (:180) | no-op | VPU.Concat absent |
| Shave.ExternalKernelMemSpaceAdjustment (:181) | no-op | external kernels only |
| AdjustMemorySpaceForSHVOps (:182) | no-op (CONFIG) | walks VPUIP::SoftwareLayerOpInterface (:57) — a POST-lowering op class |
| OutlineEntireMainContent (:184, **ON**) | no-op (proof) | early-returns unless main mixes call and non-call ops (:74-79); single-function corpus — FIRES the moment an earlier stage creates calls |

\* the canonicalizer slots run the wave-4 CanonicalizerPass (IE-keyed
hooks) and ASSERT the VPU fold surface stays closed
(`no_foldable_vpu_form`).

### The executable form

`run_until_first_loud_member` — the gate
(tests/vpux_wave7_vpu_default_hw_check.rs):

| entry | crossed unchanged | stops at |
|---|---|---|
| zattn-m4 | 26 members (whole prefix) | **VPU.TilingStrategyAssignment** |
| zattn-rope | 26 members | **VPU.TilingStrategyAssignment** |
| zattn-gqa-rot | 4 members | **VPU.ConvertOpToDMAForPerformantExecution** (its 2 Gathers) |

The no-op proofs are SELF-CHECKING: the absent trigger op is re-verified
at every run — when stage 2 lands NCE ops, `VPU.EnsureNCEOpsSizeRequirements#1`,
`VPU.SparsifyWeights`, the workloads four and `VPU.AdjustMemorySpace`'s
firing set all turn loud by themselves, which IS the translation queue
becoming executable.

## (b) The translated member

**VPU.AdjustMemorySpace** (adjust_memory_space.cpp:104-183, 185 l) —
`src/vpux/dialect/vpu/transforms/adjust_memory_space.rs`:
- the NCE-only dynamic legality (all tensor operands/results in CMX);
- `insertCmxCopies` 1:1: one DEDUPLICATED `VPU.Copy` into CMX_NN per
  distinct DDR operand (the DenseMap, :60-77), the op rewired; every
  non-CMX result retyped in place with a `VPU.Copy` back to the
  ORIGINAL space after the op and `replaceAllUsesExcept` the copy
  (:80-103).
- lib-test fixtures pin the exact form (the lit-test shape): Copy-in ×2
  + Copy-out around an NCEConvolution, the dedup case, and the
  non-NCE-untouched case.
- recorded judgments: the cluster-0 CMX indexing is not representable
  on this substrate (the multiclustered scf.forall branch is
  unreachable in this compile); createOrFold's fold never applies
  (copies are only created across differing spaces).

## (c) The updated divergence ledger (zattn-m4 bytes)

| # | stage | status |
|---|---|---|
| 1 | VPU DefaultHW pipeline | **PINNED + PREFIX-PROVEN (wave 7)** — 80 members, corrected options, corpus crosses 26 unchanged; in-stage binding member: **VPU.TilingStrategyAssignment** (LayerCostModel/VPUNN); gqa's is ConvertOpToDMAForPerformantExecution; AdjustMemorySpace TRANSLATED |
| 2 | ConvertIEToVPUNCE | **THE BINDING STAGE** — landing it flips the stage-1 post-stage-2 proofs and makes AdjustMemorySpace/SparsifyWeights/workloads firing |
| 3 | OneShotBufferizeVPU2VPUIP + bufferize pattern sets | GAP (wave 6) |
| 4 | async scheduling + ConvertAsyncOpsToTasks | TRANSLATED (wave 6) |
| 5 | VPUIP DefaultHW tail | GAPS — order + options pinned (wave 6) |
| 6 | VPUIP→…→ELF | GAP — container proven (wave-0 round-trip) |

## (d) The honest remainder

1. **VPU.TilingStrategyAssignment + OutputPipelineTiling + ApplyTiling**
   — the cost-model-facing tiling decision (LayerCostModel +
   TemporalTilingDriver/VPUNN). Probable no-op on the corpus shapes
   (all buffers ≤ 4 KB) but unprovable without the cost model. This is
   the largest single sub-gap inside stage 1 and the natural next
   session (it needs the same VPUNN surface the isSupported gaps use).
2. **The VF family on rope/gqa-rot** — RoPE/Add are
   VerticalFusionOpInterface ops with isVFSupported()=true, so
   WrapVerticalFusionRegion fires (wrap → merge/unroll/outlining →
   VfTiling; UnrollUnusedVerticalFusionRegion may revert isolated
   wraps — the END state needs the translation). Multi-session.
3. **ConvertOpToDMAForPerformantExecution on gqa-rot** — the GatherDMA
   legality gates (685 l, arch constants).
4. **The post-stage-2 queue** (ordered by when stage 2 makes them
   fire): SparsifyWeights (424 l — the weights-table/GroupSparseTensor
   form the lit test shows), the NCE workloads split (the DPU workload
   attrs), EnsureNCEOpsSizeRequirements (1083 l), the SE pair,
   MoveTensorOpsToCMX. AdjustMemorySpace is done.
5. zdec2/mnist-12 remain blocked one stage earlier (the parallel
   agent's IE-tail reorder remainder); their VPU DefaultHW members
   (SoftMax/Swish/Multiply/Conv roots) are recorded in the fire table
   and turn assessable when that tail lands.
