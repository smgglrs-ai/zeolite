# vpux wave 6 IE — session report (2026-11-29, branch stage23-reord)

The IE-tail remainder session (the wave-4 handoff's two items + the
recorded tail member): **the 13 optimize-reorders patterns TRANSLATED**,
**propagate-affine-reshape (1967 l) TRANSLATED in full**,
**convert-reorder-to-permute-quantize + convert-to-mem-permute
TRANSLATED** (the mission's item-3 tail member proved to be the actual
eliminator), and **the reference-dump oracle LANDED**. **THE WAVE-5 GATE
IS 5/5: every corpus entry converts IE→VPU.** All commits green
(`cargo test` 704 + gates + oracle, fmt, `zeolite blob` sha256
795525b2…c96 unchanged).

## (a) The 13-pattern status — ALL TRANSLATED (none stand-ins)

Every wave-4 loud-gate pattern is now a full 1:1 translation with
citations (optimize_reorders.rs, the reference :2433-2450 insertion
order):

| pattern | citation | status |
|---|---|---|
| ReorderWithShapeChange\<Reshape/AffineReshape/ShapeCast\> | :162-504 | TRANSLATED (getReshapedAxes :188-207, isReshapeInImmutableGroup :222-237, isIdenticalMemShapeAndPermutation :246-296, isContinuousMemShape :303-337; both the ShapeCast and the PermuteCast solutions; the optional output QuantizeCast carried) |
| ReorderWithSubView | :510-592 | TRANSLATED (isMaintainPattern :339-405 with getConcatAxis concat.cpp:348-370; the multi-slice DMA-width analysis :543-585) |
| ExpandWithLayer | expand_with_layer_rewriter.cpp:42-104 | TRANSLATED (isBeneficialToSwapExpandReorders :661-738, the per-user swap, the 0,3,2,1 PermuteDMA gate) |
| ReorderWithSplit | :950-1002 | TRANSLATED (per-used-output reorders) |
| ReorderWithConcat | :1004-1225 | TRANSLATED (getBeneficialConcatLayout :1041-1129, replaceChildReorderWithNewConcat, the maintain gate) |
| ReorderWithQuantCast | :1231-1263 | TRANSLATED |
| ReorderWithTile | :598-647 | TRANSLATED (isBeneficialReorderFuse :80-97, isBeneficialSwitch :100-160) |
| ReorderWithPermuteCast | :1265-1392 | TRANSLATED (inferPermuteCastDstOrder :1287-1326; the LayerWithPermute census layer_permute_ie.cpp:45-55 + VPU::isSupportedPermutation common_utils/layer_permute_ie.cpp:11-89 with moveD0ToTheFront + the ODU order set + the batch-1 gate) |
| ReorderWithHWAddSlice | :1825-1965 | TRANSLATED (the NHWC E#122076 gate, the [QuantizeCast]-Slice walk, per-slice triviality + DMA widths, the LayoutCast-pair rewrite) |
| ReorderWithGroupConv | :1971-2079 | TRANSLATED (isEltwiseGroupConv convolution_utils.cpp:190-235, getNewFilter :1952-1970; BOTH the LayoutCast and the PermuteCast+filter-tile solutions, the 16-repeat threshold) |
| ReorderWithAddAndGroupConv | :2120-2326 | TRANSLATED (the full NCHW→NHWC→NCHW round-trip with the sliced splat filter) |
| ReorderWithEltwise\<Gelu\> | :2332-2411 | TRANSLATED (inferNewTypeWithMemPerm utils/permute_utils.cpp:286-301 + the layout-model propagation) |
| AdjustLayoutForReduceL2 | :1479-1554 | TRANSLATED |
| cleanup: ReorderWithConvert / ExpandSlice / AffineReshapeTile | :1398-1448 / :739-828 / :853-944 | TRANSLATED (note Convert's REVERSE direction) |

**Corpus result (gate-proven, unchanged inventories): every one of the
13 is a corpus NO-OP at its pinned position** — the leftover zdec2/mnist
reorders match none of the preconditions. This is the reference's own
behavior: the elimination of those leftovers happens DOWNSTREAM (item
(c)). No pattern proved "inapplicable-after-translation" — they are
translated and simply do not match the corpus graphs (the same
reference-faithful outcome, recorded rather than proven-away).

## (b) propagate-affine-reshape — TRANSLATED IN FULL

All SIXTEEN patterns of safeRunOnFunc (:1927-1959) plus the
Reshape/AffineReshape/ShapeCast canonicalization sets riding in the same
greedy set (propagate_affine_reshape.rs): MoveThroughTranspose (both
paths), MoveThroughExpand, MoveThroughConcat (both the
single-AR-input optimization with findSingleOpFromLargestInput +
isValidComputeOp and the all-AR path with getConcatOffsetsParameters),
MoveThroughSoftmax (getNewSoftmaxAxisAfterSwappingWithAffineReshape),
MoveThroughMVN, MoveThroughEltwiseGeneric\<AvgPool\>
(isEltwisePooling), MoveThroughMultiply (both the two-AR and the
broadcast-const path with the vector-const mem-shape walk),
MoveThroughSlice, **MoveTransposeAffineReshapeThroughAdd** (the 727-l
common rewriter, fully translated — checkAddInputsMode with all three
input modes, isBeneficialConversion with every analysis branch),
MoveAffineReshapePermuteCastThroughConcat, MoveThroughAdd,
MoveThroughOneInputEltwise, MoveThroughConvert (isConvertBeneficial),
ConcatReshapeConcat (the 32-byte DMA gate), MoveThroughQuantizeCast,
MoveUpThroughGather (isUnsqueezeAffineReshape). Shared substrate
helpers landed in dialect/ie.rs (get_permutation_from_orders, the AR
accessors/builders, areModifiedAxesSplitOrMerged /
invertDimMappingWithAxesNotSplitOrMerged / doesAffineReshapeChangeRank,
the concat-axis helpers, findSingleOpFromLargestInput).

**Corpus fires (loc-pinned in the wave-4 gate)**: zdec2 AR 45→37 —
MoveThroughSoftmax ×2 (the qk out_reshape ARs move through the SoftMaxes
and re-fuse into the lhs chains, the ".fused_with_with_other.
fused_with_other" locs) + the CanonicalizerReshapeSet fusions (the
Reshape_15/56 chain-joins, the reshape_out_0 collapses) + the RoPE
Multiply-target ARs folding. gqa/mnist/m4: no-op at this position (the
gqa AR merge happens later, at the tail CSE).

**Driver fix (the same bug class as session-4's root-None drop)**:
`apply_patterns_greedily` now erases trivially-dead ops per round —
MLIR's GreedyPatternRewriteDriver removes trivially-dead popped ops; the
wave-4 "the greedy driver does not DCE" judgment is corrected (the
move-through rewrites orphan producers that MUST die or they pin
inventories and block the conversion). The propagate-transpose unit
pins re-derived for the corrected driver.

## (c) The 5/5 conversion gate table (tests/vpux_wave5_vpu_check.rs)

| entry | converts | final VPU inventory | derivation |
|---|---|---|---|
| zattn-m4 | ✅ (unchanged) | AR 2, MatMul 1, const 1 | wave-4 pin |
| zattn-rope | ✅ (unchanged) | RoPE 1 | wave-4 pin |
| zattn-gqa-rot | ✅ (re-pinned) | Add 1, **AR 5**, AttentionDMA 1, Gather 2, RoPE 2, const 2 | AR 6→5: the AdjustLayout-tail CSE (:236, newly translated) merges two identical s4d reshape chains |
| zdec2 | ✅ **UNBLOCKED** | Add 4, AR 33, Gather 1, MatMul 17, **MemPermute 15**, Multiply 2, PermuteCast 6, RoPE 4, SoftMax 2, Split 2, Swish 2, const 15 | canon(:261) AR 45 → PAR 37 → t2pc +6 PC/RO −6 T → adjlay RO 18 → optimize-reorders 15 → tail CSE AR 33 → **convert-to-mem-permute: all 15 RO → MemPermute** |
| mnist-12 | ✅ **UNBLOCKED** | Add 3, AR 2, Convolution 2, **LayoutCast 3**, MatMul 1, MaxPool8 2, **MemPermute 2**, ReLU 2, const 6 | the HwEltwise LayoutCasts cross via the IE.LayoutCast→VPU.LayoutCast DRR rename (td:2074-2085); the canon-tail const folds (RO 5→2) + convert-to-mem-permute (2) |

**The eliminator chain, resolved honestly**: the wave-4/5 blocker ("no
IE.Reorder→VPU pattern") is eliminated in the reference by
**convert-to-mem-permute** (convert_to_mem_permute.cpp:113-136 — every
Reorder/Transpose becomes an IE.MemPermute, DRR-renamed to
VPU.MemPermute at td:1800-1812), NOT by optimize-reorders or PAR. The
mission's item-3 member, **convert-reorder-to-permute-quantize**
(pipelines.cpp:264), was translated and is a **proven corpus no-op**:
every NCHW→NHWC corpus reorder is a trivial permute ([1,1,8,128] — only
the unit N/C dims move, isTrivialReorder skips), and the non-trivial
reorders have wrong source orders (NHCW/NWCH) or direction (NHWC→NCHW).
The gate now pins the causal chain (`convert_to_mem_permute_is_the_
reorder_eliminator`): without CTMP the blocker reproduces BY NAME, with
it no Reorder/Transpose survives.

**The honest residual** (recorded, not hidden): the untranslated members
between convert-to-mem-permute and the conversion — the
MemPermutePositioning tail (PropagateMemPermuteThroughSoftMax/BeforeOp/
ThroughEltwise, LegalizeNDMemPermute, OptimizeReduceOpsWithMemPermute),
MemPermuteProcessing (ConvertMemPermuteToOp), the 2nd
propagate-affine-reshape of OptimizeViewLikeOps, and the
activation-channels expansion — are the recorded wave-6/7 remainder. The
pinned inventories are the TRANSLATED-PREFIX inventories (the same
contract the gqa entry already used); the reference would process those
MemPermutes further before the conversion.

## (d) The reference-dump oracle — LANDED (tests/vpux_wave6_oracle.rs)

The recorded wave-4/5 follow-up, built: a mode that prints the
per-op-class inventory at each pinned pipeline position (24 stages, all
five entries, 133 characterization lines) diffable against the committed
`tests/data/vpux-wave6-oracle.txt` (regenerate with
`REGENERATE_ORACLE=1 cargo test --test vpux_wave6_oracle`; the test
fails with a per-line drift report). This pins the FULL chain
end-to-end — the wave-4 "pinned by total + loc-itemization" numbers now
have a per-position, per-class cross-check on every commit. The true
reference-side cross-check (a local npu_compiler build with
`IE_NPU_IR_PRINTING_FILTER` dumping the same per-position inventories)
remains the recorded follow-up; this oracle is the substrate side of
that contract.

## Wave-7 handoff

1. The MemPermute tail (positioning + processing) — the recorded
   residual above; the corpus MemPermutes (zdec2 15, mnist 2) are its
   input inventory.
2. The reference-side `IE_NPU_IR_PRINTING_FILTER` dump build — the
   oracle's counterpart.
3. The remaining canonicalizer surface (ConvertOp patterns + the
   const-dialect dataflow) + the O-stage tail (dimension-alignment for
   mnist, final-transformation) + ShaveCodeGen (wave 7).
4. WAVE-5 RECONCILE (carried): `vpu_matmul_is_supported` should move
   into the vpu dialect.
