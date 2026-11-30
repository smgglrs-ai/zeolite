# vpux dump-derived round 5 — the PQ elimination lands (PropagateMemPermuteBeforeOp, dump-verified), the MemPermuteProcessing passes translate 1:1 (unit-gated on the reference's exact forms), zdec2's ConvertIEToVPUNCE CONVERTS; the executor wiring is blocked by the upstream order-annotation divergence (2026-11-30, branch stage25-r5)

The dump-derived IE-tail session, round 5. The round's instrument
upgrade: a FULL per-pass BEFORE/AFTER IR file tree of the real compiler
over zdec2 (`IE_NPU_IR_PRINT_TO_FILE_TREE` + `IE_NPU_PRINT_DEBUG_INFO`,
the recipe recorded in
docs/data/zdec2-mem-permute-tail-firing-table.md) — every pass from
member 258 to ConvertIEToVPUNCE attributed byte-exactly, plus the
created ops' loc fingerprints (`in_reshape`, `memperm_NHCW`,
`to_maxpool`) pinning the firing rewriters inside the dynamic-rewriter
executor. The round-4 report's residual list is RE-OWNED twice by this
instrument (see (e)).

## (a) Per-pass status (this session)

| pass | citation | status |
|---|---|---|
| PropagateMemPermuteBeforeOp (member 265) | rewriters/propagate_mem_permute_before_op.cpp, 1734 l | **TRANSLATED + WIRED** (propagate_mem_permute_before_op.rs) — `PropagatePermuteQuantize` (:325-473) with the memPermute arm -> `replaceWithNewSubGraph` (:130-196: the PC(id) -> MP(newPerm) -> AR -> PC subgraph, `calculateNewPermutation` :70-112 + `deduceInAxis`/`isSplitOutAxis` :39-68 + `areReshapedAxesPermutedIntegratedly` utils/permute_utils.cpp:42-64) + `OptimizeMemPermute` (:202-307, the extension-map fallback) + the Reshape/MemPermute canonicalization patterns the pass registers (:1680-1681 — the round-4 canonicalizer patterns). **THE PQ-ELIMINATION ROUTE**: the 2 qk MP->AR->PQ chains become MP->AR->PC — the fused MP carries mem_perm (0,2,1,3) on rope_q directly (old-MP o PC(id) o MP_new composed by the canon patterns in the same pass), the AR is [[0],[1],[1],[2,3]] [1,16,1,64], the PC is {dst (0,2,3,1), id}. VERIFIED vs the live pair at the exact position (docs/data/zdec2-PropagateMemPermuteBeforeOp-{BEFORE,AFTER}.ir): **PQ 2->0, PC 31->33, MP 6 — the reference's exact member-265 exit numbers** (oracle stage 23d5; unit test `propagate_permute_quantize_eliminates_the_qk_pq` pins every attr); mnist-12/zattn gate-proven no-ops. The MoveThrough* family (:621-1641) is the recorded scoped gap — dump-proven unfired (the member-265 diff touches ONLY the 2 qk chains) |
| MemPermuteProcessingPipelineRewriterExecutor (member 291) | passes/mem_permute_processing_pipeline_rewriter_executor.cpp:59-74 + factories/mem_permute_processing_pipeline_strategy_getter.cpp:12-27 + dynamic_rewriter/dynamic_rewriter_factory.cpp:199-242 | **TRANSLATED, unit-gated, NOT yet wired** (mem_permute_processing.rs) — the executor is ONE `applyPatternsGreedily` over ALL registered families (rewriterName unset -> "all"); the corpus-fired set translated: **`FuseMemPermuteThroughViewOps`** (rewriters/fuse-mem-permute.cpp:211-424 — the MP <- viewOps <- 1x1-conv lift with the innermost-mem-dim preservation walk :230-269, the H/W-rebalance ShapeCast at the `in_reshape` loc :390-393, the conv clone :395-397, the C-axis slice arm :405-421) and **`MemPermuteRewriter`** (:52-153 — the ODU fusion: the layer's output order retyped IN PLACE via the target order with d0 moved front :102-105, the residual trivial-mem_perm PermuteCast :140-141, the DimN-at-1 AffineReshape arm :135-138), plus the shared `VPU::isSupportedPermutation` gate (dialect/VPU/interfaces/common_utils/layer_permute_ie.cpp:29-100 — the six N-major ODU orders, moveD0ToTheFront + the trivial fallback, SUPPORTED_BATCH_SIZE=1; the 37XX external model NPU40XX registers, interfaces_registry.cpp:46). Unit-gated against the executor-AFTER dump form (test `executor_collapses_the_pv_tail_mp`: ShapeCast [1,16,2,8] at `in_reshape`, conv (1,64,2,8) retyped to order (0,3,2,1) with the loc unchanged, the trailing PC {id, id}). The other 7 registered families are dump-proven no-ops on the corpus (MEM_PERMUTE_PROCESSING_GAPS, each with the live-dump evidence) |
| ConvertMemPermuteToOpPass (member 292) | passes/convert_mem_permute_to_op.cpp:562-589 | **TRANSLATED, unit-gated, NOT yet wired** (same file) — the two-wave structure; the corpus-fired pool wave: **`ConvertMemPermuteWithPermuteCast`** (:183-241 — getMergedPermutationAndShape utils/permute_utils.cpp:181-249 + extendPermutationAndShape :251-284 + tryToFindPermutationForPermuteCast :305-360 + inferNewTypeWithMemPerm :286-301; the wrap PC{dst (1,2,3,0), mem_perm (1,0,2,3)} -> MP{(0,3,2,1)} -> PC) and **`ConvertMemPermuteToMaxPool`** (:69-152 — the identity-mem_perm NHWC inPermuteCast, `createIdentityMaxPool` pooling_utils.cpp:53-63 at the `to_maxpool` loc, the NWHC target order via `getNHWCOutputLayout` permute_to_pool_utils.cpp:32-49, the outPermuteCast, the createOrFold ShapeCast that never materializes on the corpus form), gated by `isLegalConvertToPool` (:129-268 — the corpus surface: the N-position gate, the f16 gate, the IC-aligned arm; the quantized/Expand-parent/NHCW-benefit/calculateConversions arms are the recorded scoped gaps). Unit-gated op-by-op against the member-292 AFTER dump (test `convert_mem_permute_to_op_takes_the_pv_filter_route`). The wave-1 PQ pattern + the WithShapeCast/WithExpand deep arms are the recorded scoped gaps (corpus-unreached) |
| the 293 canon / 294 CSE / 295 Uniquify | pipelines.cpp:335-341 | the canon's PC-pair fusion (PC 41->37) is the round-4 canonicalizer's existing PC surface — wired the day the executor wires; 294/295 dump-proven no-ops |

## (b) THE COMPOSITION CHAIN — ours vs the reference, per position (live dumps + our oracle)

| position | reference | ours (after this session) | verdict |
|---|---|---|---|
| the :311 canonicalizer AFTER | MP 6, PC 31, PQ 2 | MP 6, PC 31, PQ 2 (23b) | match |
| **PropagateMemPermuteBeforeOp AFTER (265)** | **MP 6, PC 33, PQ 0** | **MP 6, PC 33, PQ 0 (23d5)** | **MATCH — the round's dump-verified gate** |
| member 278 AFTER | AR 27->61 | AR 31->65 at 23j (the AR baseline delta, unchanged) | match modulo the AR baseline |
| executor BEFORE (291) | MP 6, PC 33, AR 47, SC 9, Expand 2, Slice 0 | MP 6, PC 33, AR 59, SC 4, Expand 9, Slice 7 (23o) | classes match; the AR/Expand/Slice/SC deltas are the (e) residuals |
| executor AFTER (291) | MP 4, AR 43, SC 11 | not wired (blocked on (e) item 1) | translated + unit-gated |
| ConvertMemPermuteToOp AFTER (292) | MP 2, PC 41, MaxPool 2 | not wired (same block) | translated + unit-gated |
| the 293 canon AFTER (the exit form) | **MP 2, PC 37, PQ 0, MaxPool 2** | not wired (same block) | translated + unit-gated |
| members 296-320 | all no-ops | — (the firing table records them) | dump-proven |
| **ConvertIEToVPUNCE (321)** | 13 NCEConvolution + 4 NCEEltwise (23 DPU tasks) | **CONVERTS: 15 VPU.NCEConvolution + 4 VPU.NCEEltwise, NO STAGE-FAILED** (24) — the round-4 PermuteQuantizeToNCEPermute blocker is DISSOLVED by the PQ elimination | the conversion completes; the 15-vs-13 and the surviving MP 6 are owned by (e) item 1 |

mnist-12: 23d5 no-op (N=1 legal, gate-proven), 24 unchanged (3
NCEConvolution + 2 NCEMaxPool), 25 passes — **no regression**. zattn
entries: 23d5 no-ops.

## (c) THE GATE, honestly

The mission gate asked for MP 2 / PC 37 / PQ 0 at the exit + the
completed NCE conversion. **PQ 0: LANDED and dump-verified. The NCE
conversion: COMPLETES (no STAGE-FAILED at 24, 15+4 tasks). MP 2 / PC
37: translated and unit-proven, but NOT wired** — wiring them on our
current IR would over-fire (CMTO would take all 4 MPs: MaxPool 4 vs 2,
PC 41 vs 37) and regress mnist-12's ConvertLayers2VPU (IE.MaxPool has
no VPU rename there — a cross-tree gap), because the executor's
faithful corpus gates decline on our form. The blocker is (e) item 1 —
a pre-existing, now precisely-instrumented upstream divergence, not a
gap in this round's translations.

## (d) What the byte gate inherits

The `zeolite blob` sha256 (795525b2…c96) is UNCHANGED. The golden-blob
byte equivalence now inherits, in order: **(1) the order-annotation
divergence (the round-6 head item — our pv convs carry NCHW where the
reference carries NHWC from member 258's own BEFORE; the executor + the
exit form MP 2 / PC 37 / MaxPool 2 wire the day it lands)**, then (2)
AdjustInputShape (279) + UniquifySimilarOps (283) — the AR/Expand/Slice
exit-form deltas (dump-identified this round), then (3) the +2 reorder
delta entering ConvertToMemPermute, then (4) the ConvertIEToVPUNCE
re-derivation on the complete population (the 15-vs-13 NCEConvolution
delta), then the cross-tree items (the IE.ShapeCast / IE.MaxPool
ConvertLayers2VPU renames, the NCE bufferization patterns, the ELF
lowering).

## (e) The residual list (the round-6 queue, pinned order)

1. **THE ORDER-ANNOTATION DIVERGENCE (the head item, new this round)**:
   our pipeline carries identity/NCHW orders on the pv convs (and their
   AR chains) where the reference carries NHWC — verified at EVERY
   stage of our chain (the conv never carries NHWC; the reference's
   comes from member 258's own BEFORE, i.e. the reorder-elimination
   family's order retype in rounds 1-4's translated passes). It blocks
   the executor's `isValidConvOp` NHWC gate (fuse-mem-permute.cpp:313)
   and therefore the whole MP 6->2 exit collapse. Instrument: the
   stage-wise order trace + the tree recipe in
   docs/data/zdec2-mem-permute-tail-firing-table.md.
2. AdjustInputShape (member 279, adjust_input_shape.cpp 1939 l) — the
   residual-Add Expand/Slice collapse (Expand 9->2 / Slice 7->0 class).
3. UniquifySimilarOps (member 283) — the AR+PC producer dedup (the
   AR 59->43 class).
4. The +2 reorder delta entering ConvertToMemPermute (upstream
   optimize-reorders family).
5. OptimizeSliceExpand's remaining ~20 patterns + the LeakyRelu PPE
   callback + the cross-tree items (unchanged from round 3; plus the
   IE.MaxPool ConvertLayers2VPU rename the wired executor will need).

## Findings recorded against the round-4 report

- The round-4 attribution "MemPermuteProcessing owns the MP 6->2 /
  PC 31->37 collapse" is CORRECTED to the three-step chain the per-pass
  tree shows: the EXECUTOR (291) owns MP 6->4 (FuseMemPermuteThroughViewOps
  + MemPermuteRewriter, the fuse-mem-permute.cpp family — NOT the
  MemPermuteOp canonicalizer), ConvertMemPermuteToOp (292) owns MP 4->2
  (+2 MaxPool), and the 293 CANONICALIZER owns PC 41->37.
- The round-4 item (c)3 "the 2 MaxPool + 2 Reshape owner is to be
  dump-identified": the 2 MaxPool are ConvertMemPermuteToMaxPool's
  identity pools (member 292); the 2 Reshape pre-exist; the
  AR/Expand/Slice deltas are owned by AdjustInputShape (279) +
  UniquifySimilarOps (283) — both dump-proven firing this round.
- Members 296-320 (25 passes) are ALL dump-proven no-ops on zdec2 —
  the exit form is fully reached at member 293's canon.

869 tests green (809 lib + the integration suites + doctests), fmt
clean, `zeolite blob` sha256 795525b2…c96 unchanged, goldens untouched.
