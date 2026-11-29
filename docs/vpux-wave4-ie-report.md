# vpux wave 4 IE — session report (wave-4 session 3, 2026-11-29)

The layout passes session (session 2's recorded next-session list,
priority order): **adjust-layouts TRANSLATED** with its full
interface/NCE substrate, **transpose-to-permute-cast TRANSLATED** (the
pinned member immediately before it, required for the layout gate to be
meaningful), and **the canonicalizer fold hooks LANDED** at their four
pinned `mlir.canonicalizer` sites — the hook surface the layout chain
provably needs (ConvertConstToAttr + the Reshape/Convert/Reorder folds).
propagate-transpose and propagate-affine-reshape remain recorded gaps
with the no-op analysis extended (see (c)). All commits green
(`cargo test` 669, fmt, `zeolite blob` sha256 795525b2…c96 unchanged).

## (a) Per-pass status

### adjust-layouts — TRANSLATED (adjust_layouts.cpp, 146 l)

The pass proper is a partial conversion: the target marks every op
dynamically legal iff its (already-inferred) layout info has no changes
(`!orderInfo.hasChanges()`), `IE::ReorderOp` legal; the single
`LayerRewriter` (an `OpInterfaceRewritePattern<LayoutInfoOpInterface>`)
queries `getLayoutInfo`, runs `inferLayoutInfo`, and per differing
input/output inserts a Reorder (`adjust_layouts_utils.cpp:24-62`:
insertReorderForInput at `reorder_in_{i}` locs, changeDimsOrder +
insertReorderForOutput at `reorder_out`). The op is modified IN PLACE
(startOpModification) — never replaced.

The load-bearing substrate it required (all new this session,
`src/vpux/dialect/layout_info.rs`):

- **LayerDataInfo/LayerLayoutInfo** (IE/IR/ops_interfaces.cpp:395-450 +
  ops_interfaces.hpp:35-130) — the per-input/output DimsOrder vectors
  with change tracking and the rank-check throws.
- **The layout model table** — the IE ops do NOT declare
  `LayoutInfoOpInterface` in tablegen; the models are EXTERNAL,
  registered by `redirectLayoutOpInterfacesForIE`
  (NPU37XX/dialect/VPU/IR/layout_info.cpp:677-912, registered for NPU40XX
  through `VPU::arch37xx::registerLayoutInfoOpInterfaces`,
  NPU40XX/interfaces_registry.cpp:42). The table transcribes the
  static-model families (SameAny / SameInOutAny / SameInOutDefault /
  Default / SameInOutSpecific / SameMultipleSpecific / NCHW-NHWC /
  conv-SW / NHWC-fill — layout_utils.hpp:125-652 +
  layout_utils.cpp:154-351) and the HW-wrapped NCE ops
  (Add/Multiply/Subtract, Convolution/GroupConv/TransposedConv,
  MaxPool/MaxPool8/AvgPool, ReduceMean/ReduceSum, Pad — :854-911) as
  `LayoutInfoOpModelForHW<Op, SW, HW>` dispatches.
- **The HW/SW gate**: `canBeExecutedOnNCE` (layout_utils.hpp:100-118) →
  `VPU::NCEInvariant::isSupported` (nce_invariant.cpp:343-405 — the
  TypeSwitch; NOTE Multiply is NOT in it, #E157147) →
  `isNCEEltwiseSupported` (eltwise_utils.cpp:19-137: 4D, same-shape,
  batch-1, f16-f16 for the pure-float path) and `isSupportedConv` →
  `isNCEConvSupported` (conv_utils.cpp:43-135) with the NPU40XX
  constraints (maxKernelSize = arch37xx::DPU_MAX_KERNEL_SIZE = 11,
  NCE_MAX_STRIDE_SIZE = 8, verifyPads ≤ K/2). The quantized branches
  (per-axis/per-tensor) are loud errors — no quantized ElemType exists
  on the substrate yet.
- **The specialized models are LOUD gaps**
  (`SPECIALIZED_MODELS_NOT_TRANSLATED`): MVN/MVN6, the Reduce* family,
  Squeeze/Unsqueeze, AffineReshape, RegionYolo, TopK, LSTMSequence,
  Interpolate, Roll, SpaceToDepth, YuvToRgb, FlashSDPA — an op reaching
  the pass with one of these models fails naming the op (never a silent
  no-interface treatment). None are in the corpus.

Corpus outcome: **mnist-12 +9 Reorder** (2 NCE convs × {reorder_in_0
NCHW→NHWC, reorder_in_1 OIYX→OYXI, reorder_out} + the NCE-eligible
fc-bias Add × 3); **zdec2 +12 Reorder** (the 4 same-shape f16 4D
RoPE-position Adds × 3 — the broadcast bias Adds and MaxPool8 stay SW,
Multiply is not in the TypeSwitch). The conv-bias Adds prove the
broadcast reject (eltwise_utils.cpp:33-36) fires on the real corpus IR.

### transpose-to-permute-cast — TRANSLATED (120 l)

`deduceInverseOrder` (transpose_op_utils.cpp:23-56 — the worked example
is the unit test), the converter (Transpose → PermuteCast(dstOrder,
memPerm=minor-identity) → Reorder(origOutOrder)), the partial conversion
making TransposeOp illegal. `PermuteCastOp`'s result type follows
`VPU::inferPermuteReturnTypes` (type_infer.cpp:139-165:
outShape = dstOrder.toLogicalOrder(inMemShape) — NOT a plain order
swap; the first draft got this wrong and the gate caught it).
The Transpose order resolution transcribes the shared `getOrder`
(transpose.cpp:22-55): attr form OR const-operand form (the imported
shape), never both, empty const = reversed dims.

### The canonicalizer fold hooks — LANDED (the mission's item 4, first installment)

`mlir.canonicalizer` now runs at its four pinned sites (PostImport
:205, pre-LowPrecision :257, AdjustLayout :219/:224, optimize-reorders
tail) carrying:

- **ConvertConstToAttr** (transpose.cpp:120-152) — the hook the layout
  chain provably needs: without it the corpus Transposes keep their
  order as const operands and `deduceInverseOrder`'s getOrderValue read
  has nothing to see. Folds the const into the `order` attr
  (".const_to_attr" loc), the orphaned order consts DCE'd.
- **The fold hooks session 2 transcribed for createOrFold**, now
  applied as canonicalizer folds: `IE::ReshapeOp::fold`
  (reshape.cpp:123-137 — identity + const), `IE::ConvertOp::fold`
  (convert.cpp:59-68), `IE::ReorderOp::fold` (reorder.cpp:73-85).
- **Trivially-dead erasure** (the greedy driver's dead-op seeding).
- Driver form: bounded fixpoint over pre-order walks (the reference's
  worklist ORDER can differ when several patterns match one op across
  rounds — recorded judgment; the wired hooks are non-overlapping).

**Recorded gaps** (`HOOK_GAPS`): FuseTransposes,
ConvertTrivialTransposeToReshape, CollapseMutualTransposes (the other
three Transpose patterns), FuseReshapes, ConvertToAffineReshape (the
Reshape patterns — NOTE ConvertToAffineReshape is what would make
propagate-affine-reshape corpus-relevant), ConvertOp's patterns, and
the const-dialect dataflow + per-op canonicalizers of the remaining ~100
IE ops. The pass does strictly less than the reference at every site —
the gate pins the resulting inventories as the current contract.

### The pinned pipeline — expanded through the whole AdjustLayout stage

`build_ie_pipeline_40xx` now encodes the M-tail (:478-507 members),
AdjustForVPU, the inter-stage CSE, HandleHyperParameters,
ConvertToConvolution, ReorderFakeQuantize, the :257 canonicalizer,
ScaleShift, the 40XX LowPrecision, the late convert-shape-to-4d
(enableShapeVerification=true), SwapViewOpAndClamp, OptimizeActivations,
SplitAndMap, BatchTransformation, the full buildAdjustLayoutPipeline
member list (:212-241 — swap-mvn, insert-reorder-between-layer-and-concat
(enableForceZMajorConcat=true, passes.hpp:72-74), propagate-affine-
reshape, propagate-transpose, uniquify-branches, canonicalizer,
swap-transpose-concat, transpose-to-permute-cast, adjust-layouts,
canonicalizer, the enableOptimizeReorders=true family
(passes.hpp:69-71)), then OptimizeMemPermute/ViewLikeOps/SliceOp/
DimensionAlignment/FinalTransformation/Shave apply. 18 translated
entries; the rest loud gaps.

## (b) The integration gate table (tests/vpux_wave4_ie_check.rs)

Stages run in PINNED order over the imported corpus; every delta below
is derived in the gate comments (the canonicalizer sites SHIFTED every
downstream number — re-derived, not rebased):

| stage | zdec2 | zattn-m4 | zattn-rope | zattn-gqa-rot | mnist-12 |
|---|---|---|---|---|---|
| PostImport: variadic-split | C 33→32 (local DCE) | — | — | — | — |
| PostImport: canonicalizer | **C 32→24** (8 order consts fold + DCE) | — | — | — | **R 2→1, C 8→7** (fc weight const folds, shape const dies) |
| AttentionProcessing: gqa→attention-dma | — | — | — | +1 Add/AttentionDMA, +2 Gather, −1 GQA, +4 Reshape, +2 RoPE, +1 Transpose, +2 const | — |
| InitialTransformations: swish-fusion | Mul 4→2, Sig 2→0, Swish 0→2 | — | — | — | — |
| AdjustPrecision: convert-precision-to-fp | no-op (all f16) | — | — | — | **C 7→13** (6 folded f16 consts; dead f32 originals stay) |
| OperationConversion: cse | **C 24→18** (6 dup windows of the 24 survivors) | — | — | — | — |
| ConvertToEfficientOps: convert-shape-to-4d | R 8→72, C 18→31 | R 0→4, C 1→2 | no-op (all-4D) | R 4→7, C 2→4 | **R 1→6, C 13→17** |
| LateIE: convert-shape-to-4d | no-op | no-op | no-op | no-op | no-op |
| AdjustLayout: canonicalizer | **R 72→59, C 31→18** (13 reshape_rhs const folds + 13 dead weight consts) | R 4→3, C 2→1 | — | R 7→6, C 4→2 (identity seqlens reshape + 2 dead originals) | **R 6→5, C 17→7** (fc fold + 10 dead: 6 f32 originals, the 4D rhs target, 3 orphaned pre-fold consts) |
| AdjustLayout: transpose-to-permute-cast | **+8 PermuteCast, +8 Reorder, −8 Transpose** | — | — | +1 PC, +1 RO, −1 TR | — |
| AdjustLayout: adjust-layouts | **RO 8→20** (4 NCE Adds × 3) | — | — | — | **RO 0→9** (2 NCE convs × 3 + 1 NCE Add × 3) |
| AdjustLayout: post canonicalizer | no-op | — | — | — | **RO 9→6** (3 const-input Reorder folds) |

Plus a new precondition test: **no IE.AffineReshape exists in any
corpus entry at the AdjustLayout point** — the
propagate-affine-reshape no-op proof, asserted so a future translator
is forced to revisit it (ConvertToAffineReshape landing would break it).

## (c) The remaining gap ledger (what separates the IE pipeline from
complete on the corpus paths)

The AdjustLayout stage members still open (in pinned order):

1. **propagate-transpose** (993 l + the 727-l common rewriter file) —
   the cancellation/propagation chain (MoveThroughSoftmax/Slice/
   Eltwise/Multiply/Concat/RMS/ScatterUpdate/AttentionDMA +
   MoveTransposeAffineReshapeThroughAdd). Corpus reach at its pinned
   position (BEFORE the :219 canonicalizer, so the Transposes still
   exist): the consumer-op matchers need a single-use Transpose input —
   zdec2's 8 Transposes feed Reshape/MatMul chains (MoveThroughSlice
   needs Slice, MoveConcatThroughTranspose needs Concat — absent);
   gqa-rot's AttentionDMA has block-arg pastV (no WH-swap transpose) →
   MoveThroughAttentionDMA cannot match. LIKELY no-op on the corpus but
   NOT yet proven at pattern granularity — next session's first item.
   Needs the greedy driver (applyPatternsGreedily) — the walk-driver
   used by swish-fusion is not equivalent.
2. **propagate-affine-reshape** (1967 l) — PROVEN corpus no-op (the
   gate asserts the precondition); becomes relevant the moment
   ConvertToAffineReshape (a canonicalizer gap) lands.
3. **The canonicalizer hook gaps** (`HOOK_GAPS`) — the biggest remaining
   MLIR-infra surface. FuseReshapes will collapse zdec2's 59-reshape
   chains hard; ConvertToAffineReshape introduces AffineReshape;
   FuseTransposes/CollapseMutualTransposes remove Transposes earlier
   (changing every downstream number again). Expect another full gate
   re-derivation when they land.
4. **uniquify-branches** (1113 l) — patterns root at IE.ReorderOp /
   IE.ConvertOp; at its FIRST pinned site no Reorder exists yet (they
   appear at transpose-to-permute-cast/adjust-layouts, AFTER it) and no
   Convert chains — no-op on the corpus by matcher; the SECOND site
   (post-optimize-reorders) sees Reorders. Gap.
5. **swap-mvn-with-transpose / swap-transpose-concat /
   insert-reorder-between-layer-and-concat** — no MVN / no Concat in
   the corpus (matcher-cited no-ops). Gaps.
6. **The optimize-reorders family** (enableOptimizeReorders=true):
   fuse-reshape-mvn, optimize-reorders (~1000 l — the reorder
   fusion/cancellation chain that would eat most of the 20/9 Reorders
   adjust-layouts just inserted), optimize-reorders-across-function-
   calls, uniquify-branches(2), propagate-reorder-to-nce (needs
   getAdjustConvShapeParameters — adjust_layouts_utils.cpp:209-476),
   fuse-reorders. Gaps — the natural next-session target after
   propagate-transpose.
7. The rest of the O-stage tail (optimize-mempermute/channels-expand,
   view-like-ops, slice-op, dimension-alignment, final-transformation,
   Shave apply) + everything before AdjustLayout still gated (MatMulInputsTo2d
   wave-5-blocked on VPU::MatMulOp::isSupported; expand-activation-channels
   for mnist; the LowPrecision stage; the ~120-pass no-op long tail).

Also recorded: the layout substrate's own follow-ups — the config
dialect (compilation-mode attribute reads are hardcoded DefaultHW),
quantized element types (the eltwise/conv quantized branches), and the
SEOpInterface surface for Interpolate/Pad/Roll HW eligibility.

## (d) Wave-5 handoff

1. **propagate-transpose + the greedy driver** — the next session's
   first item (993 + 727 l, pattern-granular corpus-reach proof).
2. **The remaining canonicalizer hooks** (FuseReshapes,
   ConvertToAffineReshape, the Transpose patterns) — each landing
   re-derives the gate; ConvertToAffineReshape unlocks
   propagate-affine-reshape.
3. **The optimize-reorders family** — the payoff pass for the Reorders
   this session started inserting.
4. Reference-dump oracle (unchanged from session 2's handoff): the
   developer-config IR printing needs a local npu_compiler build; if
   wave 5 builds it, these hand-derived gate numbers get cross-checked
   against real `IE_NPU_IR_PRINTING_FILTER` dumps — the strongest
   possible validation of the DialectConversion + layout transcription.
5. MatMulInputsTo2d once VPU::MatMulOp::isSupported exists (wave 5
   opens the VPU dialect — note this session already translated the
   NCEInvariant::isSupported CHAIN it sits behind:
   nce_matmul.cpp:177-207 is the remaining leaf).
