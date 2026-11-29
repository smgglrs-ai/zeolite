# vpux wave 4 IE — session report (wave-4 session 4, 2026-11-29)

The IE-tail session (session 3's handoff list, in order): **MatMulInputsTo2d
TRANSLATED** (with the wave-5-blocked `VPU::MatMulOp::isSupported`
translated passes-locally — and the discovery that it is provably
always-false), **the greedy driver + propagate-transpose TRANSLATED** (a
proven corpus no-op at pattern granularity — plus a real driver bug fix
it exposed), **the remaining canonicalizer hooks LANDED** (FuseReshapes,
ConvertToAffineReshape, the three Transpose patterns — ConvertToAffineReshape
FLIPPED propagate-affine-reshape from proven-no-op to corpus-relevant),
and **optimize-reorders LANDED** (the driver + FuseReorders +
ReorderWithLayer + ReorderWithHWEltwise; 13 patterns as loud gates). All
commits green (`cargo test` 709, fmt, `zeolite blob` sha256
795525b2…c96 unchanged).

## (a) Per-item status

### 1. MatMulInputsTo2d — TRANSLATED (batch_op_processing.rs)

The pass is the `batch-op-processing-pipeline-rewriter-executor`
(batch_op_processing_pipeline_executor.cpp:59-70): its strategy registers
THREE rewriter sets (factories/batch_op_processing_pipeline_strategy_
getter.cpp:11-21), merged benefit-ordered and run through
`applyPatternsGreedily` (dynamic_rewriter_executor.cpp:199-229).
Benefit order (utils/passes.cpp:22-38, getBenefitLevels(5)=[4,3,2,1,0]):

- **SwapInputsConverter** (:730-789, benefit 4) — fully translated.
- **ReshapeNDInputConverter** (:584-701, benefit 3) — fully translated.
- **MatMulOpConverter** (:450-564, benefit 2) — fully translated,
  including `sliceTensor` (:62-109) and the DEAD
  `VPU::MatMulOp::isSupported`/transpose_b branch (see below).
- EliminateReshapeRoundtripInSDPA + PropagateOpThroughBatchConcat — loud
  matcher gates (`BATCH_OP_GAPS`): every pattern of both sets needs an
  `IE.Concat` in a producer position and NO Concat exists in the corpus
  (the executor pre-checks it).

**The wave-5-blocked surface, resolved**: the ledger's blocker citation
(nce_matmul.cpp:177-207) was WRONG — that is
`VPU::NCEMatMulOp::isSupported`, the NCEInvariant consumer. The actual
call (matmul_inputs_to_2d.cpp:456) is `VPU::MatMulOp::isSupported`
(matmul.cpp:137-140 → the anonymous-namespace `isSupported` :98-129),
whose `supportedHeightWidthConfigs` set is EMPTY ("The list is empty for
now, as the operation has efficient DPU support", :121-125) — so
isSupported returns FALSE for every input on every arch past the gates,
the transpose_b branch is dead code (translated faithfully, unit-pinned),
and NO wave-5 dependency actually existed. The function lives
passes-locally with a `// WAVE-5 RECONCILE:` note (the vpu dialect should
absorb it).

Also fixed en route: `clone_matmul` now RE-INFERS the result type
(matmul.hpp:34-39 `inferReturnTypes` — it was copying the original's;
`matmul_result_shape` from the IE matmul.cpp:17-24 doc rules).

Corpus: **zdec2 FIRES** — the four 4D-no-batch attention matmuls
(qk/pv × 2 layers, [1,2,8,64]×[1,1,64,8] and [1,2,8,8]×[1,1,8,64])
collapse to 2D×2D via ReshapeNDInputConverter (+3 Reshape each; the 13
FFN/fc matmuls are a fixpoint). mnist/m4 (2D×2D), gqa (no MatMul left),
rope: no-op.

### 2. propagate-transpose + the greedy driver — TRANSLATED (propagate_transpose.rs)

`apply_patterns_greedily` (drivers.rs, GreedyPatternRewriteDriver.cpp:
436-478 — the bounded-fixpoint substrate form, maxIterations) landed
FIRST (the executor needed it). propagate_transpose.cpp (993 l) carries
ten patterns; four are fully translated (the ones whose root ops exist
on the corpus):

- MoveThroughSoftmax (:58-82, the axis remap through the permutation)
- MoveTransposeThroughMultiply (:272-415, both the broadcast/vector and
  same-shape paths) + `createOrFold<TransposeOp>`
- MoveThroughOneInputEltwise (:435-469, with the IE_EltwiseOp trait
  census from ops_interfaces.td:347)
- MoveThroughAttentionDMA (:889-930, with isWHSwappingTranspose
  transpose_op_utils.cpp:43-61 + isAttentionVTransposed
  infer_output_shape.cpp:1080-1089)

The six root-absent patterns (MoveThroughSlice, MoveThroughEltwise-
Generic<AvgPool>, MoveConcatThroughTranspose, MoveTransposeThroughRMS,
MoveThroughScatterUpdate) plus MoveTransposeAffineReshapeThroughAdd (the
727-l common rewriter) are loud `RootedGate`s whose first match gates
are translated (`PROPAGATE_TRANSPOSE_GAPS`).

**The driver bug this exposed**: `collect_ops_for_patterns` dropped
root-None (OpTrait/OpInterface) patterns' ops in mixed sets — `any_root`
was `roots.is_empty()` instead of any-pattern-root-None, so the trait
pattern could NEVER fire. Fixed.

**Corpus no-op, PROVEN at pattern granularity** (gate-derived, the
session-3 reach analysis now enforced): zdec2's Transposes feed
Reshape/MatMul chains — MoveThroughSoftmax needs the SoftMax's input to
BE the Transpose (it is the qk matmul's out_reshape), MoveTranspose-
ThroughMultiply needs a Transpose input on the RoPE Multiplies (they
read Adds/Swishes), MoveThroughOneInputEltwise needs an Eltwise-trait
consumer (Reshape/MatMul are not), the RootedGates have no roots; gqa's
pastV is a block arg (no WH-swap Transpose).

### 3. The remaining canonicalizer hooks — LANDED (canonicalizer.rs)

All five HOOK_GAPS patterns from session 3:

- **FuseTransposes** (transpose.cpp:155-203) — the composed-order fusion.
- **ConvertTrivialTransposeToReshape** (:290-330) + `isTrivialPermute`
  (permute_utils.cpp:12-38).
- **CollapseMutualTransposes** (:331-386) — the
  Transpose→trivial-Reshape→Transpose round-trip collapse (careful: the
  trivial check reads the RESHAPE's operand/result, not the first
  transpose's input — the first draft got this wrong and the unit test
  caught it).
- **FuseReshapes** (reshape.cpp:155-170).
- **ConvertToAffineReshape** (:200-222) on the new reassociation
  substrate: `createReassociationMap` (reshape_utils.cpp:79-183 — the
  `MinDimension` holds a REFERENCE to the outer loop index; the do-loop's
  `++minimum.shapeIdx` advances `inIdx`/`outIdx` of the enclosing for —
  modeled exactly), `handleConsecutiveOnes` (:60-77), and
  `Const::inferAffineReshapeOutputLayout` (const/utils/affine_reshape.
  cpp:137-171). NOTE the mapping is the MERGE form the algorithm
  produces ([[0],[1],[2],[2]] — the reference's own comment), not the
  pretty split form.

Also fixed: ConvertConstToAttr lacked a name guard — in the mixed
pattern set it ran on Reshapes ("missed order" errors).

**The consequence (honest, gate-pinned)**: ConvertToAffineReshape
converts essentially EVERY corpus Reshape with a clear mapping — at its
pinned position propagate-affine-reshape now sees zdec2=45 / gqa=6 /
m4=2 / mnist=2 AffineReshapes (gate-asserted) and the 1967-l pass is
**THE honest remainder** (see (e)).

### 4. optimize-reorders — LANDED, partial (optimize_reorders.rs)

The pass (optimize_reorders.cpp, 2486 l): the greedy set
(maxIterations ×10, :2457-2458) + the cleanup set (:2464-2469) + the
final ReorderOp canonicalization (:2471-2475), carrying:

- **FuseReorders** (rewriters/reorder.td:19-25 — the ReorderOp tablegen
  canonicalization).
- **ReorderWithLayer** (:1574-1686, the LayoutInfoOp interface pattern
  that absorbs a Reorder into the consumer layer) on the new
  `searchOpConsumers`/`isPureViewOp` substrate (analysis.cpp:11-31,
  ops_interfaces.cpp:512-514) + the Convert/Return consumer gates
  (:1450-1470) + `isTrivialReorder` (permute_utils.cpp:340-360).
- **ReorderWithHWEltwise** (:1710-1802) — FULLY translated (the
  const-bias path fires on mnist's fc Add; the Reorder-input form's
  MVN/Subtract consumer gate is why zdec2's NCE-Add reorder_outs do NOT
  reach it — the reference's own gate, :1764-1769), with `IE.LayoutCast`
  creation + `createOrFold<ReorderOp>` const folds.

The remaining 13 patterns are loud gates with their first match gates
translated (`OPTIMIZE_REORDERS_GAPS`): ReorderWithShapeChange×3,
ReorderWithSubView, ExpandWithLayer, ReorderWithSplit, ReorderWithConcat,
ReorderWithQuantCast, ReorderWithTile, ReorderWithHWAddSlice,
ReorderWithGroupConv, ReorderWithAddAndGroupConv, ReorderWithEltwise<
Gelu>, AdjustLayoutForReduceL2, the cleanup trio.

Corpus: **zdec2 FIRES** (RO 18→15: ReorderWithLayer absorbs the
reorder_in_0 of 3 of the 4 NCE Adds — res_attn_1, res_ffn_0/1;
res_attn_0's chain fails the Convert/Return consumer gate); **mnist
FIRES** (LayoutCast 0→3, RO 6→5: the HWEltwise fc-bias rewrite + a
FuseReorders fusion).

## (b) The IE-pipeline completeness statement (the corpus paths)

Of the ~300-member flattened DefaultHW IE pipeline:

- **Translated and corpus-exercised** (the gate runs them at their
  pinned positions): 21 passes — variadic-split, canonicalizer ×4
  sites, gqa→attention-dma, nce4d, reshape-matmul-inputs ×2, swish,
  batch-op-processing (MatMulInputsTo2d), convert-precision-to-fp, CSE
  ×2, convert-matmul-to-conv, convert-shape-to-4d ×2, propagate-
  transpose, transpose-to-permute-cast, adjust-layouts, optimize-
  reorders.
- **Translated and proven corpus no-ops** (gate-asserted): decompose-
  attention (no AttentionOp post-GQA), convert-nce-ops-to-4d, convert-
  matmul-to-conv, reshape-matmul-inputs, the late s4d, propagate-
  transpose (pattern-granular proof), variadic-split (+ its local DCE).
- **Honest remainder** (untranslated, with fire analysis):
  1. **propagate-affine-reshape** (1967 l) — CORPUS-RELEVANT since the
     ConvertToAffineReshape landing (45/6/2/2 AffineReshapes at its
     pinned position). THE largest single item.
  2. **optimize-reorders, 13 gated patterns** (see OPTIMIZE_REORDERS_
     GAPS) — none fire on the corpus today (gates prove it); the
     ShapeChange/GroupConv families fire on other models.
  3. The canonicalizer's ConvertOp patterns + the const-dialect
     dataflow + the per-op canonicalizers of the remaining ~100 IE ops
     (HOOK_GAPS).
  4. The batch-op executor's SDPA/batch-concat rewrites (BATCH_OP_GAPS
     — Concat-gated, corpus-absent).
  5. propagate-transpose's six gated patterns (PROPAGATE_TRANSPOSE_
     GAPS — root-absent or AffineReshape-of-Transpose-gated).
  6. The O-stage tail: optimize-mempermute/channels-expand (mnist conv
     channels), view-like-ops (zdec2 AR chains), slice-op, dimension-
     alignment, final-transformation, Shave apply/CodeGen (wave 7), the
     LowPrecision FQ machinery (no FQ — corpus no-op), and the ~120-pass
     no-op long tail (matcher-cited in the inventory).

## (c) The integration gate table (tests/vpux_wave4_ie_check.rs)

Stages in PINNED order (the canonicalizer sites SHIFTED every downstream
number again — re-derived, not rebased; the AR-form compositions are
pinned by total with the created-op loc itemization, and the
reference-dump oracle cross-check is the recorded follow-up):

| stage | zdec2 | zattn-m4 | zattn-rope | zattn-gqa-rot | mnist-12 |
|---|---|---|---|---|---|
| PostImport: variadic-split | C 33→32 (local DCE) | — | — | — | — |
| PostImport: canonicalizer | **AR 0→8, R 8→0, T 8→6, C 32→16** (all 8 Reshapes affine-map; the 2 V-Transposes are trivial permutes chaining as_reshape→fused_with_other→AR, loc-pinned; 8 order + 8 shape-operand consts die) | — | — | — | **AR 0→1, R 2→0, C 8→6** |
| AttentionProcessing: gqa→attention-dma | — | — | — | +1 Add/AttentionDMA, +2 Gather, −1 GQA, +4 Reshape, +2 RoPE, +1 Transpose, +2 const | — |
| InitialTransformations: swish-fusion | Mul 4→2, Sig 2→0, Swish 0→2 | — | — | — | — |
| InitialTransformations: batch-op-processing | **R 0→12** (the four qk/pv matmuls collapse to 2D) | — | — | — | — |
| AdjustPrecision: convert-precision-to-fp | no-op (all f16) | — | — | — | C 6→12 |
| OperationConversion: cse | C 16→15 | — | — | — | — |
| ConvertToEfficientOps: convert-shape-to-4d | **R 12→96, C 15→28** (18 lhs + 19 rhs + 27 out + target casts + 2 in, by created-op loc) | R 0→4, C 1→2 | no-op | R 4→7, C 2→4 | R 0→5, C 12→16 |
| LateIE: convert-shape-to-4d | no-op | no-op | no-op | no-op | no-op |
| AdjustLayout: canonicalizer (:261) | **AR 8→45, R 96→0, C 28→15** (the AR sweep) | AR 0→2, R 4→0, C 2→1 | — | **AR 0→6, R 7→0, T 1→0**, C 4→2 | AR 1→2, R 5→0, C 16→6 |
| AdjustLayout: propagate-transpose (:216) | no-op (pattern-granular proof) | no-op | no-op | no-op | no-op |
| AdjustLayout: canonicalizer (:219) | no-op | no-op | no-op | no-op | no-op |
| AdjustLayout: transpose-to-permute-cast | +6 PC, +6 RO, −6 T (the 2 V-Transposes already died) | — | — | no-op (its Transpose died at :261) | — |
| AdjustLayout: adjust-layouts | RO 6→18 (4 NCE Adds × 3) | — | — | — | RO 0→9 |
| AdjustLayout: post canonicalizer (:224) | no-op | — | — | — | RO 9→6 (3 const-input Reorder folds) |
| AdjustLayout: optimize-reorders | **RO 18→15** (ReorderWithLayer × 3) | — | — | — | **LayoutCast 0→3, RO 6→5** (HWEltwise + FuseReorders) |

Final zdec2 inventory: Add 4, AffineReshape 45, Gather 1, MatMul 17,
Multiply 2, PermuteCast 6, Reorder 15, RoPE 4, SoftMax 2, Split 2,
Swish 2, const 15. Plus the flipped precondition test: the
AffineReshape counts at the propagate-affine-reshape position
(zdec2 45 / m4 2 / rope 0 / gqa 6 / mnist 2) are now gate-ASSERTED as
the input inventory for the next session.

## (d) Wave-6 handoff

1. **propagate-affine-reshape** (1967 l) — THE remainder. Its input
   inventory is gate-pinned (see (c)); the AffineReshape dim_mapping
   rides as the StrArray of comma-joined groups (recorded substrate
   encoding — the first thing to reconcile is whether the pass reads
   it back through the same form).
2. **The reference-dump oracle** (unchanged from session 3's handoff):
   the AR-form gate compositions (s4d +96, the :261 AR sweep) are
   pinned by total + loc-itemization; a local npu_compiler build with
   `IE_NPU_IR_PRINTING_FILTER` would cross-check every number in (c)
   against real reference dumps — the strongest possible validation.
3. The optimize-reorders gated patterns (13) — none fire on the corpus;
   translate as models need them.
4. The remaining canonicalizer surface (ConvertOp patterns +
   const-dialect dataflow).
5. The O-stage tail (channels-expand/dimension-alignment for mnist,
   view-like-ops for the zdec2 AR chains, slice-op, final-
   transformation) + ShaveCodeGen (wave 7).
6. WAVE-5 RECONCILE: `vpu_matmul_is_supported` (batch_op_processing.rs)
   should move into the vpu dialect when wave 5 lands its ops layer —
   with the corrected citation (matmul.cpp:96-140, NOT
   nce_matmul.cpp:177-207).
