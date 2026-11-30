# vpux dump-derived round 6 — the order-annotation divergence RESOLVED at its root (our own AdjustConvolutionInputShape translation), AdjustInputShape (279) lands, the MemPermute tail WIRES: zdec2 reaches the reference's exit form MP 2 / PC 37 / PQ 0 / MaxPool 2; mnist-12 gate-proven clean (2026-11-30, branch stage25-r6)

The dump-derived IE-tail session, round 6 — the composition round. The
round-5 head item (the order-annotation divergence) turned out to be
ROOTED IN OUR OWN ROUND-4 TRANSLATION, not in a missed round-1..4
pass; fixing it 1:1 unblocked the whole tail, and the round-5
translated-but-unwired MemPermute passes wired the same day.

## (a) The divergence root owner, with the live evidence

**The owner is our `ReshapeConvInput` translation in
`adjust_convolution_input_shape.rs` (stage 23j, member 278) — the wrap
TYPES, not a missing pass.**

The bisect instrument (a fresh `IE_NPU_IR_PRINT_TO_FILE_TREE` run over
zdec2 — the round-5 recipe, regenerated at
`~/.cache/zeolite/refdump/tree-r6` — plus a stage-wise OUR-side
conv-order trace over the pinned pipeline):

1. BOTH sides carry NHWC convs entering member 278. Ours gets it at
   17-adjust-layouts (the LayerRewriter reorder wrap — the reference's
   own member-390 AdjustLayouts pair shows the same `reorder_in/out`
   forms) and keeps it through 23i (NHWC PermuteCast/ShapeCast conv
   inputs). The reference's member-278 BEFORE (117_436) carries NHWC
   too.
2. The reference's member-278 AFTER (117_437): every `balance_reshape_in`
   AR carries `{order (d0,d2,d3,d1)}` (NHWC) on its input AND output,
   and the cloned conv's output type is the original's `changeShape`
   — **the wrap PRESERVES the order**. The builders do this by type
   inference: `IE::AffineReshapeOp::create` runs
   `Const::inferAffineReshapeOutputLayout(inOrder, dimMapping)`
   (IE/IR/ops/affine_reshape.cpp:34-64), and the conv clone is
   retyped via `changeShape` on its OWN output type (:778-782).
3. OUR translation built all the wrap types with `ie::retyped` — the
   rank-canonical NCHW + DDR fresh type — dropping the NHWC annotation
   on all 17 convs at 23j EXACTLY (the before/after trace pair: 23i
   `NHWC:PermuteCast` inputs -> 23j `NCHW:AffineReshape` inputs +
   NCHW conv outputs). Every stage downstream then faithfully
   preserved the wrong NCHW to 23o.

**The fix** (1:1 with the reference's own builders): `change_shape`
(NDTypeInterface::changeShape — order/elem/mem kept) for the
cloned-conv/Expand/Slice output types, plus `affine_reshape_out_type`
(the AffineReshapeOp create's inferReturnTypeComponents, reusing the
substrate's existing `canonicalizer::infer_affine_reshape_output_layout`)
for all three AR sites (balance_reshape_in :768-770, the output AR
:783-787, the ShapeCast-arm AR :708-712). The fixed trace: all 17
convs NHWC through 23j-23o = the reference's member-278-exit form.

## (b) Per-pass status (this session)

| pass | citation | status |
|---|---|---|
| AdjustConvolutionInputShape (member 278) | adjust_convolution_input_shape.cpp:431-791 | **FIXED** — the wrap-type bug above; the 4 unit tests stay green |
| AdjustInputShape (member 279) | adjust_input_shape.cpp, 1939 l | **TRANSLATED + WIRED** (adjust_input_shape.rs, stage 23j5) — `ExpandEltwiseRewriter<Multiply/Subtract/Add>` with the full ExpandEltwisePattern machinery (init :204-449 incl. the classification gates, the common-unexpanded-shape check, onlyExpandOnDimC + hasEfficientWorkload + isLargeOpNeedTiling + the AlignedChannels producer-walk override; opCostReduced :451-482; rewrite :484-700 with the shapecast_expand_{0,1}/shapecast_out/expand_out chain, the owner-only use moves and the in-place result retype). VERIFIED against the live member-279 pair (docs/data/zdec2-AdjustInputShape-{BEFORE,AFTER}.ir): our 4 residual Adds take the exact chain at the [1,16,8,8] ShapeCast target, Expand 9->8 / SC 4->16; the ONLY new locs in the reference's whole 438->439 diff are shapecast_expand/shapecast_out/expand_out. The GroupConv/PQ/pooling/batched rewriters, the EltwiseShapeRewriter x20 greedy tail, and the const-input ContentAttr arm are the recorded scoped gaps (dump-proven unfired). mnist-12 is a dump-proven no-op (its single Expand feeds a Convolution, not an Add — the reference's own pre-conversion IR carries no shapecast locs) |
| UniquifySimilarOps (member 283) | — | **NOT TRANSLATED — the round-5 firing claim CORRECTED**: the fresh tree proves it is a NO-OP on zdec2 (the live pair 121_442/443: AR 57->57 byte-identical; all three of its pipeline runs are no-ops). The AR 61->57 dedup the round-5 table attributed to it happens in the canon(280)/CSE(282) members (mlir's own passes, no func-level dump files) — our existing 23k/23m stages own that surface. The firing-table doc is corrected with the evidence |
| MemPermuteProcessingPipelineRewriterExecutor (member 291) | mem_permute_processing.rs (round 5) | **WIRED** (stage 23p) — the NHWC gates now ACCEPT: zdec2 MP 6->4 (AR 55->51, SC 14->16); **mnist-12's executor FIRES in the reference too** (the round-5 no-op claim corrected — the fresh mnist tree pair shows its single MP fused into the pool ODU, MP 1->0) and ours now matches after adding MaxPool8 (the substrate frontend's name for the IE.MaxPool pool) to the two layer-name gates |
| ConvertMemPermuteToOpPass (member 292) | mem_permute_processing.rs (round 5) | **WIRED** (stage 23q) — MP 4->2, +2 identity MaxPool, PC -> 37 |
| the 293 canon | the existing CanonicalizerPass (stage 23r) | **WIRED** — the exit PC 37; plus `IE.PermuteCastOp::fold` (permute_cast.cpp:103-107, the identity form) added to the canonicalizer — the reference's greedy driver folds the residual identity PC (the mnist +1-PC residual it removed) |

## (c) THE COMPOSITION CHAIN — ours vs the reference, per position

| position | reference | ours (after this session) | verdict |
|---|---|---|---|
| the :311 canonicalizer AFTER | MP 6, PC 31, PQ 2 | MP 6, PC 31, PQ 2 | match |
| PropagateMemPermuteBeforeOp AFTER (265) | MP 6, PC 33, PQ 0 | MP 6, PC 33, PQ 0 | match |
| AdjustConvolutionInputShape AFTER (278) | AR 27->61, convs NHWC | AR 31->65, convs NHWC (the order FIXED; the +4 AR baseline delta unchanged) | order match; AR delta recorded |
| **AdjustInputShape AFTER (279)** | **AR 61, Expand 6, SC 12, Slice 4** | **AR 65, Expand 8, SC 16, Slice 8** | **the chain forms match (4 rewrites, the same locs); the counts carry the baseline deltas in** |
| OSE-2/CSE exit (282) | AR 57, Expand 2, Slice 0, SC 9 | AR 61, Expand 4, Slice 6, SC 16 | classes match; the Expand/Slice/SC residuals are the recorded OSE-remainder gap |
| PAR-2 AFTER (285) | AR 47 | AR 55 | classes match; the AR baseline delta |
| **executor AFTER (291)** | **MP 4, AR 43, SC 11** | **MP 4, AR 51, SC 16** | **MP MATCH — the wiring gate** |
| **CMTO AFTER (292)** | **MP 2, PC 41, MaxPool 2** | **MP 2, PC 37, MaxPool 2** (our canon-equivalent folds within the stage sequence) | **MP/MaxPool MATCH; PC reaches 37 one stage earlier in our numbering, the same exit** |
| **the 293 canon AFTER (THE EXIT FORM)** | **MP 2, PC 37, PQ 0, MaxPool 2** (AR 43, SC 11, Expand 2, Slice 0) | **MP 2, PC 37, PQ 0, MaxPool 2** (AR 51, SC 16, Expand 4, Slice 6) | **THE HEADLINE EXIT FORM MATCHES; the AR/SC/Expand/Slice residuals are the recorded OSE-remainder + baseline gaps** |
| members 296-320 | all no-ops | — (the firing table records them) | dump-proven |
| ConvertIEToVPUNCE (321) | 13 NCEConvolution + 4 NCEEltwise | **15 VPU.NCEConvolution + 4 VPU.NCEEltwise, NO STAGE-FAILED** | the conversion completes; the 15-vs-13 delta is owned by the exit-form residuals above (the same population difference) |

mnist-12 (the round-5 over-fire hazard, GATED): the first wiring DID
regress it (our CMTO took its single MP -> an IE.MaxPool blocking 25) —
root-caused against the fresh mnist tree (the reference's own executor
fuses that MP into the pool ODU), fixed by the MaxPool8 gate-name
addition + the identity-PC fold. FINAL: 23p MP 1->0, 23r PC 3 = the
reference's exit, 24 = 3 NCEConvolution + 2 NCEMaxPool, **25 PASSES —
no regression**. zattn entries: unchanged through the new stages.

## (d) THE GATE, honestly

The mission gate asked for zdec2 at **MP 2 / PC 37 / the 2 exit
MaxPools — the reference's exact exit form**: **LANDED and
oracle-pinned** (stage 23r). The NCE conversion re-derives to **15
NCEConvolution + 4 NCEEltwise** — the conversion completes with no
STAGE-FAILED, but the 13-vs-13 conv match is NOT yet reached: the
2-conv delta is owned by the exit-form residuals (AR 51-vs-43,
SC 16-vs-11, Expand 4-vs-2, Slice 6-vs-0), which decompose into (1)
the OptimizeSliceExpand remaining ~20 patterns (the round-3 recorded
gap — the reference's OSE-2 collapses Expand 6->2 / Slice 4->0 where
ours takes 8->4 / 8->6) and (2) the pre-existing +4 AR baseline delta
entering member 278. The IE-pipeline translation itself is otherwise
COMPLETE for the zdec2 corpus surface: every member from 258 to 321
that fires on zdec2 now has a translated, wired, dump-verified owner
in our stage list (the remaining untranslated members are all
dump-proven no-ops — the firing table).

## (e) The residual list (the round-7 queue, pinned order)

1. **The OSE remainder** (optimize_slice_expand.cpp's ~20 un-translated
   patterns — the implicit-expand instantiations, the softmax/
   layoutcast/shapecast/concat/eltwise/ops-chain families): owns the
   Expand 4-vs-2 / Slice 6-vs-0 / part of the SC 16-vs-11 exit deltas.
2. **The +4 AR baseline delta entering member 278** (AR 31-vs-27 at the
   23j entry) + the +2 reorder delta entering ConvertToMemPermute
   (upstream optimize-reorders family) — together they own the AR
   51-vs-43 exit delta and, through the population, the 15-vs-13
   NCEConvolution conversion delta.
3. The cross-tree items (the backend agent's): the IE.MaxPool
   ConvertLayers2VPU rename (zdec2's 25 now fails there — the
   round-5-predicted form, honestly recorded), the IE.ShapeCast rename,
   the NCE bufferization patterns, the ELF lowering.

## Findings recorded against the round-5 report

- The round-5 head-item framing "the divergence is created upstream in
  a round-1..4 gap: a reorder-elimination or layout pass we translated
  as no-op or missed" is CORRECTED: no pass was missed — our
  AdjustConvolutionInputShape translation itself dropped the order via
  `ie::retyped` (a round-4 bug invisible to the inventory-only oracle,
  since op-class counts do not see type annotations).
- The round-5 firing table's "UniquifySimilarOps (283) FIRES" is
  CORRECTED to a byte-identical no-op (the fresh-tree pair); the AR
  dedup it was credited for is the canon(280)/CSE(282) pair, and the
  AR 57->47 drop is the second PAR (285).
- The round-5 claim "mnist-12 executor no-op" is CORRECTED: the
  reference's member-291 executor fuses mnist's single MP into the pool
  ODU (the fresh mnist tree pair) — our wired executor now matches it.
- The round-5 wiring-block analysis (the CMTO over-fire + the mnist
  ConvertLayers2VPU regression) was EXACTLY right: the first wiring
  reproduced the predicted regression, and the fix path it sketched
  (the NHWC gates accepting once the divergence lands) held.

889 test lines green (811 lib + the integration suites), fmt clean,
`zeolite blob` sha256 795525b2…c96 unchanged, goldens untouched.
