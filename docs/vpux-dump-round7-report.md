# vpux dump-derived round 7 — the IE residual round: the OSE remainder lands, the greedy-driver fold surface lands, the EAC filter order fixed — zdec2's per-position Expand/Slice/ShapeCast counts ALL equal the live reference tree and the NCE conversion re-derives ALL 17 convs (17 NCEConvolution + 4 NCEEltwise = the reference's live output; the round-5/6 "13" gate number CORRECTED by the tree) (2026-11-30, branch stage26-r7)

The final IE residual round. The round-6 residual list decomposed the
exit-form deltas (AR 51-vs-43, SC 16-vs-11, Expand 4-vs-2, Slice
6-vs-0) into the OSE remainder + the AR baselines. The round-7 bisect
instrument (the round-6 tree at ~/.cache/zeolite/refdump/tree-r6,
per-file op-class counts + per-loc fingerprints, against a stage-wise
our-side probe over the pinned oracle chain) found the deltas' owners
— and three of the four were OUR translations, not missing passes.

## (a) The per-delta bisect table (owner + live evidence)

| delta (round-6 exit) | owner | the live before/after evidence |
|---|---|---|
| SC 16-vs-11 (+5) | **THREE parts, all ours.** (1) +4: our `optimize-reorders` (19) creates 4 IDENTITY ShapeCasts (`ConvertBatchedLayer_inTranspose0.reshape_out.shapecast_in`, [1,256,8,1]→[1,256,8,1] and [1,8,16,1]→[1,8,16,1]) the reference never carries — the ref's tree at members 394-430 has SC 0 (the ref's driver folds identity SCs; ours had no fold in the greedy driver). (2) +3: the member-280 canonicalizer's `FuseWithShapeCastOrAffineReshape` (shape_cast.cpp:70-100) folds the shapecast_expand_0 ops whose input is the previous Add's shapecast_out — the daisy-chained residual-Add SC round trip [1,16,8,8]→[1,1,8,128]→[1,16,8,8] — ref SC 12→9 at the exact position (the live 117_439→(canon)→119_440 pair); our canon lacked the pattern. (3) −2 (ours over-removed): our 2nd PAR was folding 2 SC the reference keeps — a side effect of the missing AR identity fold (below), now gone. | our probe: 4 identity SCs at 19-entry, absent in ref 394 BEFORE; ref 440 BEFORE carries SC 9 = 4 shapecast_out + 4 shapecast_expand_1 + 1 shapecast_expand_0 (the res_attn_0 one whose input is NOT a SC — the only survivor); ours after the fix: 23k exit SC 9, same population |
| Expand 4-vs-2 (+2) | **Ours — the missing OptimizeSliceSoftmaxExpand.** The reference's OSE-1 (member 276, the live 117_432/433 pair) removes the 2 pv `pad_[0,8,0,0]_expand_input` ops around the softmaxes (Expand 12→7); ours left them (12→9). The pattern (optimize_slice_expand.cpp:1672-1719 + genericOptimizeSliceImplicitExpand :1136-1210) moves the SoftMax onto the qk conv output at full width and records the padded tail in the softmax's padSize attr (the live AFTER: `{axisInd = 1, padSize = 8}`, retyped [1,16,16,1]). | ref 433 AFTER: the 2 pv expand_input gone, SoftMax carries padSize; ours after the fix: 23i exit Expand 7 = the reference's exact number |
| Slice 6-vs-0 (+6) | **Ours — three parts.** (1) +2: the same softmax pattern (the 2 qk conv-output slice_outs, ref Slice 6→4). (2) +4: the greedy driver's FOLD — the reference's OptimizeExpandSlice (member 281, the live 119_440/441 pair) `replaceOpWithNewOp<SliceOp>` creates a TRIVIAL slice (offsets 0, sizes == input shape) that mlir's `applyPatternsAndFoldGreedily` folds in-pass (SliceOp::fold, slice.cpp:85-88) — the pair dies entirely (ref Slice 4→0, Expand 6→2); our driver had no fold step, so our pass replaced the slice with an identical one (Expand −4, Slice 0). (3) +1 (at OSE-1): our res_ffn_1 pad_expand_input took OptimizeSliceExpand's convert-to-slice path where the ref's FoldSliceExpand folded — the created identity slice now also folds. | ref 441 AFTER: the 4 expand_out+slice_out pairs gone, no new lines in the whole diff; ours after the fix: 23l exit Slice 0 / Expand 2 = the reference's exact numbers |
| AR 51-vs-43 (+8) | **+4 ours (the PAR-2 fold) +4 the middle-chain baseline (re-owned).** (1) The reference's 2nd PAR (member 285, the live 121_446/447 pair) eliminates 10 ARs — the ACIS H/W-wrap pairs on the 6 1×1 convs (MatMul_39/41/80/82 output ARs + MatMul_46/87/pv_0/pv_1 balance_reshape_in): the ARs move through the downstream Adds/Slices until the inverse pairs compose to IDENTITY, and the greedy driver folds them (AffineReshapeOp::fold, affine_reshape.cpp:130-139: "if input and output type are equal, it's a no-op"). Ours moved them (the ".fused_with_other" forms) but had no identity-AR fold, so 4 lingered (ours −6 vs ref −10). FIXED: the fold lands, ours 23n AR 61→51 = the reference's exact −10. (2) The +4 baseline entering member 276 (ours AR 31 at 23f vs ref 27 at member 430) is created UPSTREAM in the middle segment: our 12-canon-prelowprecision nets 51 ARs where the reference's chain nets 39 + 2 IE.Reshape (the ref's decompose-concat-matmul collapse + convert-nce-ops-to-4d −8 ARs at a position our stage list runs early as a no-op + optimize-op-slice −4 + the Reshape_15/56 output_reshape single-Reshape fusion the ref performs — the live 61_150-115_430 chain); both PARs then remove the same 12. This +4 (and the −2 Reshape) is the honest named remainder — a middle-segment re-derivation, not a single missing pass. | ref 447 AFTER: the 10 wrap ARs gone (the loc list: qk_0/1, MatMul_39/41/80/82, MatMul_46/87, pv_0/1); ours after the fix: 23n exit AR 51, 23p/23r AR 47 = ref 43 + the 4 baseline |
| 15-vs-13 NCEConvolution | **CORRECTED GATE NUMBER + ours.** The live tree's ConvertIEToVPUNCE output (137_503, checked against every later member — 17/4/2 all the way to the ELF boundary) is **17 VPU.NCE.Convolution + 4 VPU.NCE.Eltwise + 2 VPU.NCE.MaxPool** — the round-5/6 "13 NCEConvolution + 4 NCEEltwise" was a miscount of the 23 NCE ops. The real gap was ours: the 2 pv convs (EAC-expanded, `.as_fc.as_convolution.expand_act_channels.aligned`) failed `isSupportedConv`'s OYXI filter-layout check because OUR expand-activation-channels built the padded-filter Concat + zero consts with the rank-canonical NCHW type instead of the filter's order (`changeShape` semantics, expand_utils.cpp:135 — the ref's pv filters stay OYXI through the Concat). FIXED 1:1. | our probe at 24-entry: filter `DimsOrder 4660 (NCHW)` vs the ref 503's `tensor<64x16x1x1xf16, {order (d0,d2,d3,d1)}>` (OYXI); after the fix: 17 VPU.NCEConvolution, 0 IE.Convolution left |

## (b) The OSE remainder status

Translated this round (optimize_slice_expand.cpp, the corpus-proven
firing surface):
- **OptimizeSliceSoftmaxExpand** (:1672-1719) +
  **genericOptimizeSliceImplicitExpand** (:1136-1210, the
  hasCalculationCost=true softmax call; the AUTO_PADDING_IDU skip is
  default-false, config_option_utils.cpp:47-49) + `getExpandAxis`
  (expand_utils.cpp:672-679) + `getInnermostNonTrivialDim`
  (dims_order.cpp:407-416). VERIFIED against the live member-276 pair.
- The greedy-driver **fold step** (drivers.rs
  apply_patterns_greedily — mlir's applyPatternsAndFoldGreedily folds;
  the shared try_fold table gained `IE.Slice` (slice.cpp:85-88),
  `IE.ShapeCast` (shape_cast.cpp:47-51) and `IE.AffineReshape`
  (affine_reshape.cpp:130-139) identity arms).
- The canonicalizer gained **FuseWithShapeCastOrAffineReshape**
  (shape_cast.cpp:70-100, registered :105-108) and
  **IE::SliceOp::getCanonicalizationPatterns** (slice.cpp:170-173:
  ProcessNegativeOffset + ComposeSlice) — the member-280 surface.

Still the recorded scoped gaps (dump-proven unfired on the corpus):
the OptimizeSliceImplicitExpand instantiations
(QuantizeCast/HSwish/Swish/Gelu/Clamp middle ops — none exist on the
corpus), the LayoutCast/ViewLike/PermuteCast chain patterns (no
LayoutCast; the PermuteCast chains the corpus carries are owned by the
MemPermute tail), OptimizeSliceShapeCastExpand (the
canSwapShapeCastAndExpand single-nontrivial-dim form — no corpus
site), the Concat/PRelu/Eltwise multi-input patterns,
SliceAfterAddForLayoutCastExpandAddRewriter (no LayoutCast), and
OptimizeSliceOpsExpand (the op-chain general form).

## (c) THE FINAL COMPOSITION CHAIN — ours vs the live reference tree

| position | reference (tree file) | ours (round 7) | verdict |
|---|---|---|---|
| EAC exit (274 / 23g) | AR 27, Concat 4, Expand 12, Slice 6, SC 0, Reshape 2, MP 6, PC 33 | AR 31, Concat 2, Expand 12, Slice 6, SC 0, MP 6, PC 33 | Expand/Slice/SC/MP/PC EXACT; AR +4 / Concat −2 / Reshape −2 = the middle-chain baseline |
| OSE-1 exit (276 / 23i) | Expand 7, Slice 4, SC 0 | Expand 7, Slice 4, SC 0 | **EXACT** |
| ACIS exit (278 / 23j) | AR 61, Expand 7, Slice 4 | AR 65, Expand 7, Slice 4 | classes exact; AR +4 baseline |
| AIS exit (279 / 23j5) | AR 61, Expand 6, SC 12, Slice 4 | AR 65, Expand 6, SC 12, Slice 4 | classes exact; AR +4 |
| member-280 canon (23k) | SC 9 | SC 9 | **EXACT** |
| OSE-2 exit (281 / 23l) | AR 61, Expand 2, Slice 0, SC 9 | AR 65, Expand 2, Slice 0, SC 9 | classes exact; AR +4 |
| CSE exit (282 / 23m) | AR 57 | AR 61 | AR +4 |
| PAR-2 exit (285 / 23n) | AR 47, SC 9 | AR 51, SC 9 | classes exact; AR +4 (the −10 elimination now EQUAL) |
| executor exit (291 / 23p) | MP 4, AR 43, SC 11 | MP 4, AR 47, SC 11 | classes exact; AR +4 |
| CMTO exit (292 / 23q) | MP 2, PC 41, MaxPool 2, AR 43, SC 11 | MP 2, PC 37, MaxPool 2, AR 47, SC 11 | classes exact (PC reaches 37 one stage earlier in our numbering, the same exit) |
| **THE EXIT FORM (293 / 23r)** | **MP 2, PC 37, PQ 0, MaxPool 2, AR 43, SC 11, Expand 2, Slice 0, Concat 2, Reshape 2** | **MP 2, PC 37, PQ 0, MaxPool 2, AR 47, SC 11, Expand 2, Slice 0, Concat 2, Reshape 0** | **EVERY class exact except AR (+4) and Reshape (−2) — the middle-chain baseline, the honest named remainder** |
| members 296-320 | all no-ops | (the firing table) | dump-proven |
| **ConvertIEToVPUNCE (321 / 24)** | **17 NCEConvolution + 4 NCEEltwise + 2 NCEMaxPool** (137_503; the "13" was the round-5 miscount) | **17 VPU.NCEConvolution + 4 VPU.NCEEltwise** (the 2 NCE.MaxPool convert at 25, which fails at the cross-tree IE.MaxPool VPU rename — the byte-gate agent's) | **THE CONVERSION MATCHES THE REFERENCE'S LIVE OUTPUT** |

mnist-12 (gated): 23p MP 1→0 + PC 3 (= the reference's member-291
exit, live pair 123_456/457), 24 = 3 NCEConvolution + 2 NCEMaxPool,
**25 PASSES — no regression**. zattn entries: zattn-gqa-rot's
batch-op now folds the identity Reshape its own rewriter creates (the
same driver-fold semantics; the wave-4 gate re-pinned with the
derivation) — the fold only fires on true identity ops.

## (d) The IE-pipeline completeness statement

With this round the IE-side translation of the zdec2 surface is
COMPLETE in the strong sense: **every IE-tail member from 258 to 321
that fires on zdec2 has a translated, wired, dump-verified owner, and
every per-position op-class count the live reference tree records —
Expand, Slice, ShapeCast, MemPermute, PermuteCast, MaxPool, Concat,
Add, convs — now re-derives exactly**, with the single named
remainder: the +4 AR / −2 Reshape / −2 Concat middle-chain baseline
(our 12-canon-prelowprecision population vs the reference's
members 150-380 chain: the Reshape_15/56 single-Reshape fusion, the
nce-ops-to-4d −8 at its pinned position, optimize-op-slice −4) — a
middle-segment re-derivation, honestly recorded as the round-8 head
item if the byte gate needs it. The conversion boundary re-derives
the reference's exact 17+4 (+2 MaxPool at the cross-tree rename).
The remaining cross-tree items (the IE.MaxPool/ShapeCast VPU renames,
the NCE bufferization, the ELF tail) are the byte-gate agent's.

852 test lines green (817 lib + the suites), fmt clean, `zeolite
blob` sha256 795525b2…c96 unchanged, goldens untouched.
