# The NPU40XX DefaultHW IE-pipeline inventory, corpus-driven (wave 4)

The flattened, PINNED pass sequence of `IE::arch40xx::buildDefaultHWPipeline`
(`src/vpux_compiler/src/NPU40XX/dialect/IE/transforms/pipelines.cpp:174-289`
@ 0ce4ad625, flattened through `dialect/IE/transforms/pipelines.cpp`), with
the per-corpus-entry fire analysis. THE ORDER HERE IS NORMATIVE — it is the
contract the Rust `build_ie_pipeline_40xx` (src/vpux/passes/ie.rs) encodes;
never reorder.

Corpus opsets after import (the wave-2 gate's inventories):

| entry | IE ops (counts) |
|---|---|
| zattn-m4 | MatMul 1, const.Declare 1 (f16, 2D shapes [4,128]/[128,8]) |
| zattn-rope | RoPE 1 |
| zattn-gqa-rot | GroupQueryAttention 1 (9 inputs, 3 outputs) |
| zdec2 | MatMul 17, Transpose 8, Reshape 8, RoPE 4, Multiply 4, Add 4, Split 2, SoftMax 2, Sigmoid 2, Gather 1, const.Declare 33 (all f16) |
| mnist-12 | Convolution 2, MaxPool8 2, Add 3, Reshape 2, ReLU 2, MatMul 1, const.Declare 8 (all **f32**) |

Status key: **FIRES** (changes the corpus IR), **no-op** (provably cannot
fire — trigger op/shape absent; the citation is the matcher), **gap**
(not yet translated — the wave-4 increment list). Entries: m4 / rope /
gqa / zdec2 / mnist.

## Status (2026-11-29, session 4 — the IE-tail session)

See docs/vpux-wave4-ie-report.md — the session-4 report: MatMulInputsTo2d
TRANSLATED (the batch-op-processing executor, with the wave-5-blocked
VPU::MatMulOp::isSupported translated passes-locally — provably
always-false, the empty supportedHeightWidthConfigs set), the greedy
driver + propagate-transpose TRANSLATED (a PROVEN corpus no-op at
pattern granularity), the remaining canonicalizer hooks LANDED
(FuseTransposes / ConvertTrivialTransposeToReshape /
CollapseMutualTransposes / FuseReshapes / ConvertToAffineReshape — which
FLIPPED propagate-affine-reshape to corpus-relevant, now THE honest
remainder), and optimize-reorders LANDED (the driver + FuseReorders +
ReorderWithLayer + ReorderWithHWEltwise; 13 patterns as loud gates).
Every gate number re-derived; see the report for the table.

## The pinned sequence

### A. CMX reservation (pipelines.cpp:191-198) — VPU-dialect passes inside the IE pipeline
1. VPU.cmx-stack-frames-reserve-mem — **gap** (wave 5; changes reserved CMX, blob-relevant)
2. VPU.cmx-metadata-reserve-mem — **gap** (wave 5)
3. VPU.compress-dma-reserve-mem — skipped: `enableCompressActivationSpill` unset in the default config (options gate, :193-195)
4. VPU.reserve-profiling-mem — **gap** in general; profiling disabled by default so the pass is a no-op path — still needs the wave-5 config::ResourcesOp substrate
5. VPU.sw-kernel-instruction-prefetch-reserve-mem-for-dummy-kernels — **gap** (wave 5)

### B. locverif.start-location-verifier (:200) — verification only, no IR change. no-op all.

### C. Outlining (:202 → pipelines.cpp:270-282) — `functionOutlining` unset → adds NOTHING. no-op all (structural).

### D. PostImport (pipelines.cpp:350-354)
6. IE.input-quantization-restoration — **gap**; fires only on FQ-adjacent Parameter patterns — no FQ in the corpus (matcher: input_quantization_restoration.cpp)
7. IE.propagate-and-clean-up-fq — no-op (no FQ ops); **gap** (translation pending for the general case)
8. IE.convert-variadic-split-to-strided-slice — **no-op** on the corpus (xml "Split" is opset1::Split → **IE.SplitOp**, IE.cpp:1381-1396 — a different op from IE.VariadicSplitOp); **TRANSLATED** (its runLocalDCE erases the dead axis const on zdec2 — reference-faithful, walk_utils.cpp:65-68)
9. mlir.canonicalizer — **gap** (fold hooks: const-dialect dataflow + IE op folds — the biggest single wave-4/5 follow-up; see §Gaps)
10. IE.dump-statistics-of-ie-ops — logging only, no IR change

### E. Small-model tile reduction (:210-212)
11. IE.reduce-num-tiles-for-small-models — **gap** (needs config::ResourcesOp). Fire analysis from the thresholds (reduce_num_tiles_for_small_models.cpp:29-34,148-161):
    - m4: multiplyRatio = 0 (no Multiply) → **no-op**
    - rope/gqa: 0 or 1 ops → mean < 70000 ok, but multiply/matmul/softmax ratios fail → **no-op**
    - zdec2: needs the full config (tile count) — mean of in+out sizes is small (seq 8); multiply ratio 4/59 ≈ 0.07 < 0.2 → **no-op**
    - mnist: no Multiply/MatMul-heavy mix satisfying all three ratios → **no-op**
    → the pass is a recorded no-op on the whole corpus, but the translation still lands with wave 5's config substrate (it reads getNumTilesUsed).

### F. Dynamic-shape transformations (:219-221) — skipped: `enableDynamicShapeTransformationsPipeline` unset (static corpus). no-op all.

### G. Initial low-precision transformations (:222, NPU37XX builder) — no FQ anywhere in the corpus; every pattern is FQ-gated. no-op all (still **gap** for the general translation).

### H. Attention processing (:223, pipelines.cpp:146-168)
12. IE.convert-gqa-to-attention-dma — **FIRES on gqa** — **TRANSLATED** ✓ (convert_gqa_to_attention_dma.cpp:111-209; the WHOLE chain on the 40XX path — see 18)
13. IE.optimize-quantization-for-attention — no-op (no FQ) — gap
14. IE.convert-sdpa-to-flash-sdpa — no-op (no SDPA; deepseek-only) — gap
15. IE.resolve-strided-slice — no StridedSlice yet at this point (zdec2's IE.Split is not converted) — no-op — gap
16. IE.fuse-attention / fuse-sdpa — gated on `enableConvertToAttention` (the 40XX default-hw setup does NOT set it; DefaultHWOptions40XX → false per .td default) → skipped. **On gqa the DECOMPOSE path is what runs** (40XX has no native SDPA — forceAttentionDecomposition=true)
17. IE.adjust-qkv-transpose-for-unroll-sdpa — gap (gqa path)
18. IE.decompose-attention (force=true) — **no-op on the corpus, CORRECTED (2026-11-29 session 2)**: the pass matches ONLY IE::AttentionOp (decompose_attention.cpp:793), which never exists after member 12 converted the GQA to AttentionDMA — the walk finds nothing. Still **gap** for the general translation.
19. IE.reshape-matmul-inputs — **TRANSLATED**. Corpus: InputsTo2D no-op (all matmul operands ≥2D); SoftMaxTo4D no-op (zdec2 softmax inputs are rank-4 [1,2,8,8] or not reshape-of-matmul). enableGroupedMatMul=false on 40XX (passes.td:6186 default; no overwrite in NPU40XX setup) → TransposeInputs/CollapseBatch/To4D do not run.

### I. Initial transformations (:224, pipelines.cpp:147-195)
- fuse-dynamic-quantize, fuse-rms-norm: no-op (no matching patterns — no DQ/RMSNorm decompositions in the corpus) — gap
- mlir CSE (:153): **gap** (MLIR infra; the substrate CSE is translated, see J)
- resolve-strided-slice, optimize-parallel-layers, decompose-istft/lstm-sequence/lstm-cell/gru-cell/l2-ops/softplus, fuse-rope (zdec2/rope already HAVE IE.RoPE — the pattern fuses decomposed cos/sin/mul/add chains, which the corpus never has post-import): no-op — gap
- reshape-matmul-inputs (second pinned site, :166 — inside `createReshapeMatMulInputsPass(options.enableGroupedMatMul, ...)` at InitialTransformations:16): **TRANSLATED**, no-op on corpus
- **swish-fusion (:167): FIRES on zdec2** (FFN = Multiply(gate, Sigmoid(gate)), zoracle_gen_dec.cpp:205-213, 2 layers → 2 IE.Swish) — **TRANSLATED** ✓
- fuse-color-conversion, eltwise-fq-fusion, chunk-gated-delta-rule-loop, unroll-tensor-iterator, normalize-l2-fusion, mvn-fusion, fuse-onehot-select: no-op (trigger ops absent) — gap
- fuse-ops-to-matmul (:175): zdec2 Add/Multiply around MatMul — the pattern targets Multiply/Add feeding MatMul *inputs as scaled forms*; the corpus RoPE muls/adds feed Reshape/Transpose chains, not MatMul directly → no-op (needs verification at translation time) — gap
- decompose-stft, move-multiply-divide-post-op (zdec2 mul/add POST matmul? the FFN up-mul follows swish not matmul → no-op), fuse-normalize-l2-to-rms, unroll-sdpa-pattern, shrink-matmul-groups: no-op — gap
- batch-op-processing-pipeline-rewriter-executor (:187): MatMulInputsTo2d — fires on 3D×3D / 4D×{3,4}D matmuls (matmul_inputs_to_2d.cpp:478-485). zdec2 attention matmuls are 4D×4D with dim0=1 — the `VPU::MatMulOp::isSupported` branch (transpose_b → insert IE.Transpose + clear flags) **may fire on zdec2's QK^T/PV matmuls** — **gap, priority** (needs VPU::MatMulOp::isSupported — wave-5 interface)
- mlir canonicalizer (:188) — gap

### J. Adjust precision (:226-228, gated on enableAdjustPrecisionPipeline — default true)
- **convert-precision-to-fp: FIRES on mnist-12** (all-f32 graph → f16 with IE.Convert insertion + const casting; convert_precision_to_fp.cpp, 800 l, needs const.ContentAttr transforms) — **gap, TOP PRIORITY for mnist**
- convert-precision-to-i32, use-user-precision, adjust-software-ops-precision (mnist ReLU/MaxPool SW-precision adjustments — may fire post-fp-conversion), adjust-nce-ops-with-i32-inputs, legalize-epsilon-usage: gap
- convert-assign-read-value-to-returns-and-inputs (:231): no ReadValue/Assign in the corpus → no-op — gap
- OperationConversion (pipelines.cpp:420-460): CSE (:424 — **TRANSLATED substrate CSE**; on zdec2 dedups the 12 shared-window const.Declare, 32→20, pinned by the xml census), merge-parallel-fully-connected, convert-dq-raw-data-type, unroll-group-quantize, unroll-fully-connected (no IE.FullyConnected in the corpus pre-conversion → no-op), move-multiply-divide-post-op, swap-operations-with-gather-and-slice, merge-fully-connected: gap
- **convert-matmul-to-conv (:446): no-op on the corpus** (shouldConvertMatMulOp requires input1 rank 3 / 4D-N1 + input2 rank 2; all corpus matmuls at this point are 2D×2D or 4D×4D) — **TRANSLATED** ✓
- decompose-concat-matmul, convert-extract-image-patches, swap-eltwise-and-reduce, convert-reduce-sum-to-conv, unroll-reduce-min-all-axes, convert-reduce-to-pooling, convert-power-to-mult, convert-gather (zdec2 Gather! — fires if the gather matches the conversion cases; embedding Gather axis-0 [96,128] table — convert_gather.cpp targets GatherTree/GatherElements classes → likely no-op; verify at translation) — gap
- canonicalizer (:459) — gap

### K. AdjustShape (pipelines.cpp:201-207)
- **convert-nce-ops-to-4d: TRANSLATED** ✓ — and a **PROVEN corpus no-op, CORRECTED (2026-11-29 session 2)**: the pass targets Convolution/Group/TransposedConvolution with 3D inputs and MaxPool/AvgPool — the corpus convs are all 4D and its pools are IE.MaxPool8Op (a DIFFERENT op, outside the target). The earlier "FIRES on m4 (MatMul 2D)" analysis was wrong: MatMul is not an NCE op for this pass (that is convert-shape-to-4d's job).
- reshape-max-pool, adjust-maxpool-input-shape (mnist MaxPool shape handling — may fire), adapt-shapes-for-scale-shift, resolve-strided-slice: gap

### L. SplitLargeOps (pipelines.cpp:462-468) — conv3d/interpolate/avgpool-exclude-pad/large-kernels/dynamic-dequant: no-op on corpus — gap

### M. ConvertToEfficientOps (pipelines.cpp:470-507)
- convert-divide-to-multiply, reassociate-multiply: no-op (no Divide) — gap
- **convert-shape-to-4d (:477, and again at :250 with enableShapeVerification=true): FIRES on every entry** — **TRANSLATED** ✓ (4972 l, not 1219 — the inventory's line count was stale; the dialect-conversion driver substrate + the machinery + the corpus-exercised converters are in; the specialized converters for ops whose legality says illegal are LOUD stubs). Measured: zdec2 R 8→72 / C 20→33, m4 +4R +1C, mnist +6R +3C, gqa-rot +3R +2C, rope no-op — derivations in the gate + docs/vpux-wave4-ie-report.md.
- convert-gather-elements, convert-to-spatial-op, convert-subtract-to-add, swap-transpose-concat, convert-split-concat-to-affinereshape, convert-branches-concat-to-conv, swap-operations (zdec2 Multiply/Transpose swaps — may fire), swap-pad, fuse-scale, broadcast-input-for-add, convert-grn-to-normalize-l2, convert-to-scale-shift (zdec2 RoPE multiplies with 1×C constants? the corpus muls are same-shape → no-op; mnist Add with bias vector — the Add bias form, not Multiply → no-op), resolve-scatter-update-by-transpose, convert-groupconv-to-conv, convert-d2s-to-transposed-conv, swap-d2s-scale-shift, convert-reverse-to-dw-conv: gap (mostly no-op on corpus)
- adjust-for-vpu (pipelines.cpp:377-408): the legalized-conversions list — all conv/transposed-conv/pad/scatter/d2s/s2d classes absent from the corpus → no-op — gap
- handle-hyper-parameters (pipelines.cpp:509-518): mnist convs are 5x5/stride-1/pad-2 — within limits → no-op; zdec2 no convs — gap
- convert-to-convolution (pipelines.cpp:528-531): convert-groupconv-to-conv (no group convs), convert-strided-slice-2-conv (no strided slices survive) → no-op — gap
- reorder-fake-quantize (pipelines.cpp:520-526): no FQ → no-op — gap
- scaleshift-processing (pipelines.cpp:410-418): no ScaleShift created upstream on the corpus → no-op — gap

### N. LowPrecision (NPU40XX pipelines.cpp:25-119) — the whole FQ machinery: no FQ in the corpus. The non-FQ members: dequantize-const (const.Declare with QUANTIZED content — the corpus consts are f16/f32 → no-op), optimize-precision-across-function-calls (no calls → no-op). no-op all — gap.

### O. Late IE stages (:250-288)
- convert-shape-to-4d (again, :250) — see M
- swap-view-op-and-clamp — no-op — gap
- optimize-activations (pipelines.cpp:129-141): swap-convert-with-sw-op, run-f16-f32-convert-on-dpu (mnist post-fp-conversion), the activation rewriter executor (ReLU/Clamp/Swish forms), optimize-tile-op — **gap; mnist-relevant**
- split-and-map-bilinear (no interpolate) → no-op
- batch-transformation (pipelines.cpp:63-75): convert-batched-layer-to-1n — all corpus activations are batch-1 (m4's [4,128] dim0 is the M axis of a rank-2 matmul, not a batch dim; the pass keys on NCE op batch N>1 in ≥3D forms) → no-op — gap
- adjust-layout (pipelines.cpp:213-241): **propagate-affine-reshape, propagate-transpose — gaps** (propagate-affine-reshape is a PROVEN corpus no-op: no IE.AffineReshape exists, gate-asserted); **transpose-to-permute-cast TRANSLATED** ✓ (fires on zdec2/gqa-rot — every Transpose becomes PermuteCast+Reorder); **adjust-layouts TRANSLATED** ✓ (mnist +9 / zdec2 +12 Reorders — the NCE HW layouts; see the session-3 report); uniquify-branches/swap-* /optimize-reorders/fuse-reorders — gaps (matcher-cited no-ops for the swap family; the optimize-reorders family is the recorded next target)
- optimize-mempermute-and-activation-channels-expand (pipelines.cpp:261-268): expand-activation-channels — mnist conv channels (8? — needs check vs the 16-multiple DPU alignment; MNIST-12 conv1 has 8 filters → **may FIRE**); align-dimensions-for-dpu (dimension-alignment, :270) — same class — **gap, mnist priority**
- optimize-view-like-ops (pipelines.cpp:24-28): remove-view-like-ops-chain (zdec2 Reshape chains — **may fire**), CSE, uniquify-similar-ops — gap
- optimize-slice-op (pipelines.cpp:48-57): zdec2 IE.Split/Slice handling — gap
- final-transformation (NPU40XX pipelines.cpp:121-140): adapt-odu-permute, fuse-inefficient-tile-for-add, optimize-identity-pool (mnist avgpool identity — MaxPool only → no-op), propagate-shape-cast/permute-cast (created by M's conversions) — gap
- Shave.apply-external-kernel-configs — no custom kernels → no-op — gap
- ShaveCodeGen (enableShaveCodeGen default in DefaultHW mode: on for 40XX default-hw? — `options.enableShaveCodeGen` — recorded as needing the options audit; zdec2/mnist need SW stages for SoftMax/Gather/ReLU) — **gap, wave 7**

## Sub-increment list (priority order for the next wave-4 sessions)

1. **convert-shape-to-4d** — DONE ✓ (2026-11-29 session 2)
2. **convert-precision-to-fp** — DONE ✓ (mnist const 8→14: the 6 f32 data consts fold into f16 consts; the i64 shape consts are untouched; the dead f32 originals stay)
3. **the gqa attention chain** — DONE ✓ (convert-gqa-to-attention-dma IS the whole chain on 40XX; decompose-attention is a provable no-op post-conversion)
4. **convert-nce-ops-to-4d** — DONE ✓ (proven corpus no-op) + **adjust-layouts — DONE ✓ (session 3)** + **transpose-to-permute-cast — DONE ✓**; **propagate-transpose — DONE ✓ (session 4: the greedy driver + all four corpus-relevant patterns; a PROVEN corpus no-op, gate-derived)**; propagate-affine-reshape — **CORPUS-RELEVANT since session 4** (ConvertToAffineReshape landed; AffineReshapes exist at its pinned position — THE honest remainder, 1967 l)
5. **batch-op-processing (MatMulInputsTo2d)** — DONE ✓ (session 4: the executor + the three converters; VPU::MatMulOp::isSupported translated passes-locally, provably always-false; FIRES on zdec2's qk/pv matmuls)
6. **the canonicalizer fold hooks** — DONE ✓ (session 4: ConvertConstToAttr + the Reshape/Convert/Reorder folds + FuseTransposes + ConvertTrivialTransposeToReshape + CollapseMutualTransposes + FuseReshapes + ConvertToAffineReshape; the ConvertOp patterns + the const-dialect dataflow remain in HOOK_GAPS)
7. **optimize-reorders** — PARTIAL ✓ (session 4: the driver + FuseReorders + ReorderWithLayer + ReorderWithHWEltwise; 13 patterns as loud gates — OPTIMIZE_REORDERS_GAPS)
8. expand-activation-channels + align-dimensions-for-dpu — open
9. remove-view-like-ops-chain + uniquify-similar-ops — open (zdec2 AR chains may fire)
10. The recorded no-op long tail — open
