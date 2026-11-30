# vpux stage-27 — the two VPU-dialect passes land: ConvertOpToDMAForPerformantExecution (the Gather→GatherDMA performant conversion) + EnsureNCEOpsSizeRequirements (the NCE IC/output-size legality) — gqa-rot crosses its recorded blocker to the cost-model member, mnist-12/zdec2 cross theirs to the first genuinely-firing untranslated member (SparsifyWeights) (2026-11-30, branch stage27-vpup2)

The session the gate report queued: the two named passes blocking
zdec2 and mnist-12 from full-chain composition. Both are translated
1:1 (corpus-scoped where marked), both are live-dump-verified against
the real compiler, and the composition chain extends exactly as far
as the honest translated+no-op-proven prefix allows.

## (a) Per-pass translation status

### ConvertOpToDMAForPerformantExecution — TRANSLATED
(`src/vpux/dialect/vpu/transforms/convert_op_to_dma_for_performant_execution.rs`,
dialect/VPU/transforms/passes/convert_op_to_dma_for_performant_execution.cpp:655-675 @ 0ce4ad625)

- **safeRunOnFunc's four walkAndApplyPatterns rounds** in the pinned
  order (splitPatterns[ExpandIndices] → adaption[TileGatherElement,
  TileGatherIndices] → patterns[MoveToDMAGather] →
  to4D[ConvertGatherDMATo4D]).
- **MoveToDMAGather (:478-638) FULLY translated** — the corpus-firing
  rewrite: handleNegativeIndices (:493-520, the const-fed negative
  normalization), the indices reshape to the input rank with the axis
  dim carrying the total index count (:574-587),
  shouldConvertUseMultiShaves (sw_utils.cpp:2350-2368, thresholds 2048
  int64-widening / 8192 general) gating the reshape-to-4d round trip
  (:589-617), the i64 Convert, the GatherDMA creation, and the
  addressing-mode decision (:623-630): hasTilingDoneToBenefitAbsAddr-
  essing (:523-537) + canHaveMulticlusteringToBenefitAbsAddressing
  (:540-555) over GatherDMAOp::checkStrategyCompatibility
  (gather_dma.cpp:137-157) at the oracle's 1 tile → INDEXED (1) when
  the gather axis is C (SOH-compatible) or H (SOW-compatible).
- **isLegalConvertToGatherDMA 1:1** (gather_dma_utils.cpp:12-57) with
  the arch40xx constants (gather_dma_constants.hpp:19-22:
  DMA_MAX_INDICES_LIST_LENGTH 65536, GATHER_DMA_MAX_ELEMENT_SIZE
  4096 B); isOutermostGatherDMAWithLowBit (:124-146).
- **ConvertGatherDMATo4D (:399-472) fully translated** (the plain
  reshape-pair rewrite; never fires on the corpus — f16 is 16 bits
  against the ≤8-bit gate).
- **ExpandIndices / TileGatherElement / TileGatherIndices: the match
  gates are 1:1; the rewrite bodies are the loud gap** — they need
  fillDividedTiles/applyTileStrategy (the same tiling machinery
  VPU.TilingStrategyAssignment needs). Derived: no corpus gather
  passes their gates (the corpus per-index element sizes are 256/512 B
  against 4096 B; the index counts 4/8 against 65536).
- **Live evidence** (scripts/vpux-refdump.sh, BEFORE/AFTER at this
  pass): gqa-rot's 2 Gathers → `Reshape([1,1,4,1]) + Convert(i64) +
  GatherDMA{axis_value=2, batch_dims=0, addressing_mode=1} +
  Reshape([1,1,4,64])` each (the identity output reshape SURVIVES —
  walkAndApplyPatterns does not fold; VPU::ReshapeOp::fold is
  const-fed only, reshape.cpp:39-46); zdec2's embedding Gather
  ([96,128]f16, axis 0) → `Reshape([8,1]) + Convert(i64) +
  GatherDMA{axis_value=0, batch_dims=0}` + the identity Reshape — NO
  addressing_mode (axis 0 is neither C nor H). Both forms are pinned
  by lib tests with the reference's exact shapes.

### EnsureNCEOpsSizeRequirements — TRANSLATED (the legality 1:1)
(`src/vpux/dialect/vpu/transforms/ensure_nce_ops_size_requirements.rs`,
dialect/VPU/transforms/passes/ensure_nce_ops_size_requirements.cpp:802-1069)

- **Both pinned call sites wired**: #1 (dialect
  pipelines.cpp:130-133, enableDequantWeightEnsuranceBeforeStrategy
  TRUE) and #2 (NPU40XX pipelines.cpp:36-40, FALSE) as named pass
  slots; skipConvOC/skipEltwiseOC SKIP_NONE and
  enableSplitChannelForDynamicDequantize FALSE at both (so
  SplitMemPermuteAndDynamicDequantizeOp never runs, :981-983).
- **The IC legality** (:807-841): inputShape[C] ≤ computeMaxPipelinableIC
  — and the 40XX derivation is decisive:
  isPipelineAwareConvSplitOverICSupported is NPU5010/NPU6010-only
  (VPU/IR/attributes.cpp:582-594), so maxTileIC =
  VPU_DIMENSION_LIMIT = 8192 (nce_invariant.hpp:41) for every conv;
  getAlignmentFromConcatSlicePattern (:146-200) requires the
  weights-Slice chain (no corpus form — const.Declare producers).
- **The output ensurance** (:849-977): every input/output dim within
  the thresholds (8192; numClusters=1 kills the SOK C-extension
  :873-876, no op carries a multiClusterStrategy attr), the
  per-channel ops' C-erase (:923-928), the dequant-weight skip arm
  translated for the flag's own shape.
- **The tiling rewrites are the loud gap** (the applyTileStrategy /
  splitNCEConvolutionOverIC machinery — the TilingStrategyAssignment
  gap owner): a corpus op failing either legality errors loudly.
- **Live evidence**: BOTH occurrences are byte-identical no-ops on
  mnist-12 AND zdec2 (the refdump BEFORE/AFTER diffs are
  header-only). The corpus derivation: mnist ICs 16/16/256, zdec2 ICs
  ≤ 256, all dims ≤ 128 — everything is far under the limits.

### The no-op-proof refinements the firing forced

The created VPU.Convert ops break three AbsentOp("VPU","Convert")
proofs; each is refined to a Predicate that derives the reference
pattern's own decline (all dump-proven on gqa-rot post-DMA —
MoveConvertAroundViewLikeOps and AdjustForOptimizedLayers verified
byte-identical at the exact positions):
- **MoveConvertAroundViewLikeOps**: no Convert-feeding
  PermuteCast/ShapeCast with a single-use DMA-supported (f32→f16/bf16,
  NPU40XX utils.hpp:18-32) Convert producer; no Convert with an
  AffineReshape (non-4D out, 4D in) input; no ≥8-Slice-branch AR.
- **AdjustForOptimizedLayers**: the SoftMax/Multiply/Gelu/Swish roots
  stay absent; every Convert declines the multi-shave adjustment
  (not 4D — the zdec2 [8,1] form; or the highest non-trivial dim
  already carries the full tensor — the gqa [1,1,4,1] form,
  adjust_for_optimized_layers.cpp:264).
- **FuseConvert**: no Convert with a DepthToSpace input; no
  GroupQuantCorrection (fuse_convert.cpp:31-96).

## (b) THE CHAIN-CROSSING GATE TABLE

| entry | recorded blocker | now | evidence |
|---|---|---|---|
| zattn-gqa-rot | VPU.ConvertOpToDMAForPerformantExecution (stopped at member 4) | **CROSSES it — the pass FIRES** (Gather 2 → GatherDMA 2 + Convert 2 + Reshape 4; on our tail the gathers are the rank-2 cache form, so the chain is the reference's zdec2-class AFTER form — indices [4,1] i64, no addressing mode; the reference's own gqa axis-2 INDEXED form is pinned by the lib test) → **stops at VPU.TilingStrategyAssignment** (member 38, joining m4/rope at the cost-model member) | wave-7 gate, re-pinned |
| mnist-12 | VPU.EnsureNCEOpsSizeRequirements#1 (the AbsentOpPrefix(VPU.NCE) proof) | **CROSSES it — the translated pass runs the legality, all 5 NCE ops legal (dump-proven no-op at BOTH occurrences)** → **stops at VPU.SparsifyWeights** (member 16, the no_nce_op proof) — the first GENUINELY-FIRING untranslated member (the reference's own mnist dump shows the sparsified SparseTensor weights after it) | wave-7-nce gate, new test 5 |
| zdec2 | VPU.ConvertOpToDMAForPerformantExecution (its VPU.Gather) | on the honest reachable state (run-to-nce: ConvertLayers2VPU still blocked on the IE.Concat rename — the parallel agent's conversion/ tree) the embedding gather is IE.Gather, so ConvertOpToDMA runs as a no-op; **it crosses BOTH recorded blockers** (the firing form is pinned by the lib test with the reference's exact zdec2 shapes) → **stops at VPU.SparsifyWeights** (member 16 — the 13 NCEConvolution + 4 NCEEltwise break the no_nce_op proof; the reference fires it on zdec2 too) | wave-7-nce gate, new test 5 |
| zattn-m4 / zattn-rope | VPU.TilingStrategyAssignment | unchanged (the crossed prefix is inventory-identical) | wave-7 gate |

The wave-7 flip test (`the_default_hw_no_op_proofs_flip_when_nce_ops_
appear`) updated: the m4+NCEEltwise probe now crosses the translated
EnsureNCE#1 and stops at SparsifyWeights — the designed success
signal.

## (c) What the byte gate inherits

- **zattn-rope**: unchanged — byte-identical blob (66224 B,
  vpux-diff IDENTICAL), the full gate suite green.
- **zattn-m4**: unchanged — the SW-form emission with the named
  round-3 DPU-composition gap.
- **zattn-gqa-rot**: the wave-8/9 skip-proxy characterizations are
  RE-PINNED honestly: the pre-session "6 SW.Kernels / 24-30 tasks"
  forms were computed on IR the reference never has at the
  bufferization boundary (the skip left VPU.Gather ops unconverted);
  with the IR now matching the reference's real post-DefaultHW form,
  the bufferize BLOCKS on VPU.Convert — the named next gaps are the
  ConvertOpBufferizeModel (bufferize_sw_ops_interface.cpp:317-333:
  DMA for f32→f16/bf16, else SW layer) and the GatherDMA bufferize +
  UnrollGatherDMA path. NOT emittable end-to-end.
- **zdec2 / mnist-12**: NOT emittable — both stop at SparsifyWeights,
  which FIRES on both in the reference (mnist's #2-section dump
  carries the sparsified weights). The blob emission for these
  entries additionally needs SparsifyWeights → RecomputeSparsityPtrs
  → the workloads four → the tiling family → AdjustMemorySpace (fires)
  → the SHV memory-space pass → the bufferize NCE patterns → the DPU
  task-section path m4 already exercises.

Net: no new entry crosses the byte gate this session; the composition
FRONTIER advanced past both recorded blockers and the next owners are
named with live evidence.

## (d) The honest remainder

1. **VPU.SparsifyWeights** (sparsify_weights.cpp:150-176) — the next
   binding member for mnist-12 AND zdec2; it fires on both (the
   mnist dump evidence). Its translation needs the sparsification
   cost model (the NCE weights table interaction).
2. **VPU.TilingStrategyAssignment** — still the binding member for
   m4/rope/gqa-rot; ALSO the owner of the loud gap my two passes
   carry (ExpandIndices/TileGather* bodies + the EnsureNCE tiling
   rewrites all need fillDividedTiles/applyTileStrategy — one
   machinery, three loud call sites now).
3. **The gqa-rot bufferize pair** — VPU.Convert (ConvertOpBufferizeModel)
   and VPU.GatherDMA bufferize + UnrollGatherDMA.
4. **The zdec2 stage-25 IE.Concat rename** (the parallel agent's
   conversion/ tree) — the day it lands, zdec2 enters DefaultHW with
   VPU.Gather and ConvertOpToDMA fires for real on the chain (the
   form is already pinned).
5. The pre-DefaultHW shape divergence on gqa-rot (our gathers are the
   rank-2 cache form; the reference's enter as [1,1,8,64]/axis-2 4D)
   — the same middle-chain baseline class the round-7 report records;
   the addressing-mode=INDEXED arm is unit-pinned with the
   reference's exact shapes.
6. A PRE-EXISTING red fixed in passing: the stage26-gate merge
   (b5f7ae0) landed the greedy-driver AR identity fold without
   re-pinning the wave-4 zdec2 deltas (AR 51->39->35 at PAR, 39->24
   ->35->24 at optimize-reorders) — re-pinned with the derivation
   (the 4 identity-fold deaths; verified pre-existing on the bare
   merge via git stash).

838 lib test lines green (832 + the new pass tests) + all 21 suites,
fmt clean, `zeolite blob` sha256 795525b2..c96 unchanged, goldens
untouched. The oracle re-pinned (REGENERATE_ORACLE=1) with the
derivation comments in the characterization header.
