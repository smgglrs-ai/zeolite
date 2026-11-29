# vpux wave 4 — the IE dialect lowering passes (session 1 of the wave)

Session: 2026-11-29, branch `stage21-ie`, base `1f5151b` (the stage20-sched
merge). Reference: `~/Code/github.com/openvinotoolkit/npu_compiler` @
`0ce4ad625`. Mission: the IE dialect + conversion passes
(`dialect/IE/` 157k + `conversion/` 24k), corpus-driven.

Commits: `74fbaa7` (the pass substrate + four translated passes + the
pinned pipeline skeleton), `81076b7` (the integration gate), + this
report. Final state: **658 tests green** (638 lib + 4 integration +
16 inherited), fmt clean, `zeolite blob` sha256
`795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
unchanged.

## (a) The corpus-driven inventory

**docs/vpux-wave4-ie-inventory.md** — the flattened, pinned NPU40XX
DefaultHW IE pipeline with per-entry fire analysis. Headlines:

- The debug-log ground truth was UNAVAILABLE (the shipped compiler .so is
  a release build — logging compiled out; `LOG_LEVEL=LOG_DEBUG` in the
  options string leaves the blob byte-identical, verified). The inventory
  is source-driven: matcher conditions vs the corpus opsets.
- **FIRES on the corpus** (translation priority): swish-fusion (zdec2 ✓
  translated), convert-shape-to-4d (everywhere), convert-precision-to-fp
  (mnist f32→f16), convert-nce-ops-to-4d (m4/zdec2/mnist), the gqa
  attention chain convert-gqa-to-attention-dma + decompose-attention
  (gqa-rot), adjust-layouts/propagate-transpose (zdec2/mnist),
  expand-activation-channels + align-dimensions-for-dpu (mnist, needs
  channel check), batch-op-processing MatMulInputsTo2d (zdec2 4D
  attention matmuls — needs VPU::MatMulOp::isSupported).
- **Provably no-op on the corpus** (with matcher citations): the entire
  FQ/low-precision machinery, conv/transposed-conv/pad/d2s/s2d/interpolate/
  scatter/NMS/STFT/LSTM/GRU families, convert-matmul-to-conv (2D×2D and
  4D×4D shapes never match shouldConvertMatMulOp), reshape-matmul-inputs
  (no 1D operands, softmax already 4D), convert-variadic-split (xml
  "Split" is opset1::Split → IE.SplitOp, NOT IE.VariadicSplitOp —
  IE.cpp:1381-1396 vs :5170-5196), reduce-num-tiles-for-small-models
  (ratio thresholds fail on every entry).
- **enableGroupedMatMul = false** on NPU40XX default-hw (passes.td:6186
  default, no overwrite in the 40XX setup — only NPU37XX pins it), which
  disables the TransposeInputs/CollapseBatch/To4D trio in
  reshape-matmul-inputs and the grouped paths in fuse-ops-to-matmul.

## (b) Per-pass translation status

| pass | reference | status |
|---|---|---|
| swish-fusion | swish_fusion.cpp (134 l) | **FULL** — the dequantized Sigmoid×Multiply→Swish pattern + collectOpsAndApplyPatterns + local DCE; the FQ-bridged sigmoid case recorded (no FQ in corpus). Ports the lit test's positive + negative shapes. |
| reshape-matmul-inputs | reshape_matmul_inputs.cpp (449 l) | **InputsTo2D + SoftMaxTo4D FULL** (the 40XX default path); the grouped-matmul trio (TransposeInputs/CollapseBatch/To4D, :100-340) errors with the citation (not on the 40XX path). createOrFold's const-fold path recorded (const-dialect gap). |
| convert-matmul-to-conv | convert_matmul_to_conv_and_permutecast.cpp (185 l) | **FULL** — shouldConvertMatMulOp matcher, the transpose normalization, filter/input reshapes, PermuteCast wrapping, Convolution creation; walkAndApplyPatterns driver. Corpus no-op PROVEN on the real IR. |
| convert-variadic-split-to-strided-slice | convert_variadic_split_to_strided_slice.cpp (117 l) | **FULL** — masks/begins/ends/strides construction, per-output StridedSlice, the num_splits/split_lengths inference. Corpus no-op (IE.SplitOp ≠ VariadicSplitOp) — but its runLocalDCE is NOT a no-op on zdec2 (see (c)). |
| CSE (mlir) | mlir/lib/Transforms/CSE.cpp | **substrate transcription** — pre-order walk, hash + structural equality, inline replacement, local DCE. MLIR is not translated (substrate decision §3) but CSE is a pipeline member whose observable effect is reproduced; the canonicalizer (fold hooks) is the recorded gap. |
| walk drivers | utils/walk_utils.cpp (107 l) | **FULL** — collectOpsForPatterns (name-keyed root filter), applyPatterns, collectOpsAndApplyPatterns + runLocalDCE (trivially-dead seeding + producer propagation); walkAndApplyPatterns (mlir WalkPatternRewriteDriver semantics, one visit per op). |
| the pinned skeleton | NPU40XX/dialect/IE/transforms/pipelines.cpp:174-289 | `build_ie_pipeline_40xx()` — the flattened pinned order with translated passes real and everything else a LOUD `UntranslatedPass` gap (~60 entries with citations; the full normative list is the inventory doc). |

Substrate additions: `src/vpux/dialect/ie.rs` (the IE op surface —
typed accessors + builders, .td-cited), `PatternRewriter::create_before`
(mlir insertion-point semantics), `RewritePattern::root_op` (the
collect-driver's root filter), registry +7 ops (SoftMax spelling fix +
citation fix to activation.td, FullyConnected, StridedSlice,
VariadicSplit, PermuteCast, MaxPool8, AffineReshape).

## (c) The integration gate table

`tests/vpux_wave4_ie_check.rs` — imports each corpus entry through the
wave-2 frontend onto the substrate, runs the TRANSLATED passes in their
pinned positions, and deltas the op inventory per stage:

| stage (pinned position) | m4 | rope | gqa | zdec2 | mnist |
|---|---|---|---|---|---|
| PostImport: convert-variadic-split (+local DCE) | = | = | = | const.Declare 33→32 (the dead axis const) | = |
| AttentionProcessing: reshape-matmul-inputs | = | = | = | = | = |
| InitialTransformations: swish-fusion | = | = | = | Multiply 4→2, Sigmoid 2→0, Swish 0→2 | = |
| OperationConversion: CSE | = | = | = | const.Declare 32→20 (12 shared windows) | = |
| OperationConversion: convert-matmul-to-conv | = | = | = | = | = |

The zdec2 CSE number is pinned by an independent source — the xml census:
33 Const layers cover 21 unique (offset,size) windows; the dead-axis DCE
removes one unique-window const, CSE removes the 12 duplicates. The
reference's own CSE at IE/transforms/pipelines.cpp:424 performs the same
dedup (const.Declare is pure; the content window is part of its attribute
dictionary) — 20 survivors.

The gate also asserts the pipeline scaffold: the pinned prefix order
(CMX reserve ×4 → locverif → PostImport → …), swish-fusion AFTER
decompose-attention/reshape-matmul-inputs, convert-matmul-to-conv AFTER
the FC passes, and that a full run fails LOUDLY at the first VPU gap.

## (d) What the next wave-4 session inherits

1. **The substrate**: walk/CSE drivers, `create_before`, root-op pattern
   filtering, the IE op surface — every remaining IE pass translates onto
   this without new infrastructure.
2. **The pinned pipeline skeleton** (`build_ie_pipeline_40xx`) + the
   normative inventory doc — fill the gaps in order; never reorder.
3. **The priority list** (inventory §Sub-increments):
   convert-shape-to-4d → convert-precision-to-fp → the gqa attention
   chain → convert-nce-ops-to-4d + adjust-layouts → MatMulInputsTo2d →
   the canonicalizer fold hooks → mnist channel alignment → the no-op
   long tail (translate the matchers so no-ops are PROVEN).
4. **Wave 5 boundary items** surfaced by the inventory: the
   config::ResourcesOp substrate (init_resources.cpp — needed by
   reduce-num-tiles and every CMX-touching pass), VPU::MatMulOp::
   isSupported (the MatMulInputsTo2d dispatch), the four CMX-reserve
   passes living inside the IE pipeline.
5. **Known substrate debts** (recorded, not blocking): IeAttr::Content
   rides as Debug-formatted Opaque in the substrate — CSE equality on
   content attrs compares (offset,size) windows, which is exact for the
   corpus but needs the typed ContentAttr before general const folding;
   locations are carried on ops (append_loc) but to_substrate does not
   yet populate them from the frontend's Loc (additive frontend follow-up
   when a pass needs location-sensitive behavior).
