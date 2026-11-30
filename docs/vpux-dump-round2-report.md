# vpux dump-derived round 2 — the composition mechanisms (2026-11-30, branch stage25-ssft)

The dump-derived IE-tail session, round 2: closing the COMPOSITION gap
the reference dump exposed (stage 2a closed the count gap). The
reference's mechanisms — the MatMul→FullyConnected→Conv route, the
ScaleShift route, the post_op fusion route — are now identified at
source level (every one verified against a live reference dump at the
exact pipeline position) and the first two are TRANSLATED and WIRED at
their pinned positions.

## (a) How the reference actually builds the dump's composition

The dump-driven investigation (each step a live `vpux-refdump.sh` run):

1. **The FC route** (mnist's 3rd conv, zdec2's 17 convs, m4's conv):
   the XML `MatMul`s (all `transpose_b=false` on the corpus) hit the
   **IE.MatMulOp canonicalization** at the FIRST Canonicalizer (trace
   member 17): `TransposeInputs` (matmul.cpp:206-281 — normalizes to
   ta=false/tb=true; the gate `VPU::MatMulOp::isSupported` is
   CONSTANT-FALSE, the `supportedHeightWidthConfigs` set is empty,
   matmul.cpp:98-122) materializes the tb-transpose (which
   `TransposeOp::fold`, transpose.cpp:353-372, then folds into the
   weight consts), and `UseFullyConnected` (matmul.cpp:165-200)
   converts the 2D canonical form into **IE.FullyConnected**. The
   fc-bias Add is absorbed by `FuseFCAndBias`
   (fully_connected.cpp:100-147, the FullyConnected canonicalization)
   — verified: the reference's member-105 dump carries
   `IE.FullyConnected(%Times212_reshape0, %Transpose_2137,
   %Parameter194)` with the Plus214 Add GONE. The flattened qk/pv
   matmuls (MatMulInputsTo2d's 2D clones) convert at the member-81
   canonicalizer (right after the batch-op executor). **ConvertFCToConv**
   (convert_fc_to_conv.cpp, member 106, `enableConvertFCToConv`
   default TRUE — passes.td:1337-1339; ReferenceSW alone sets it
   false) then makes every FC a 1×1 3-operand Convolution.
2. **The ScaleShift route** (mnist's Adds-as-biases):
   **ConvertToScaleShift** (member 143) converts the conv-bias Adds
   into `IE.ScaleShift` with the operandSegmentSizes [1,0,1]
   weights-elided form (verified: the member-143 AFTER dump carries
   exactly `IE.ScaleShift(%Convolution28, %Constant_2497)
   {operandSegmentSizes = array<i32: 1, 0, 1>}`); the member-144
   Canonicalizer's **FuseConvAndBias** (convolution_utils.cpp:296-445,
   registered by ScaleShiftOp::getCanonicalizationPatterns,
   scale_shift.cpp:184-189) folds each ScaleShift into its conv's BIAS
   OPERAND (verified: the member-184 dump's convs carry 3 operands).
3. **The post_op route** (the ReLUs): the AdjustForVU rewriter
   executor (member 165) carries the fuse-activation-ops set
   (fuse_activation_ops.cpp — `FusePostOpsRewriter` roots at the
   Eltwise trait, `attributizePostOp` maps ReLU→`#IE.Relu`,
   `isSupportedPostOp` on 40XX reuses the arch37xx
   LayerWithPostOpModel — NPU40XX/interfaces_registry.cpp:39-40;
   verified: the member-165 AFTER dump carries
   `post_op = #IE.Relu<>` on both convs with the ReLUs gone).

## (b) Per-pass translation status (this session)

| pass | citation | status |
|---|---|---|
| MatMul canonicalization (TransposeInputs + UseFullyConnected) | matmul.cpp:165-287 | **TRANSLATED** (canonicalizer.rs; the constant-false isSupported transcribed as the named constant) |
| FullyConnected canonicalization (FuseFCAndBias) | fully_connected.cpp:100-147 | **TRANSLATED** |
| ScaleShift canonicalization (FuseScaleAndBias + FuseConvAndBias) | scale_shift.cpp:184-189 + convolution_utils.cpp:296-445 | **TRANSLATED** (the Convolution arm; GroupConv/TConv arms + the static-scale/scale-operand rescaling + FuseScaleShifts = scoped gaps, no corpus path) |
| TransposeOp::fold (identity + const materialization) | transpose.cpp:353-372 | **TRANSLATED** (transpose_content_bytes) |
| ConvertFCToConv | convert_fc_to_conv.cpp (185 l) | **TRANSLATED** (the static converter; the DynamicFullyConnectedRewriter is loud — no bounded tensor type on the substrate) |
| ConvertToScaleShift | convert_to_scale_shift.cpp (761 l) | **TRANSLATED** (the Add arm + the Subtract template instantiation with loud arms; the Multiply patterns = scoped gaps WITH corpus evidence — the reference's own zdec2 dump carries its 2 Multiplies unconverted) |
| the member-17/81/85/94 canonicalizer sites + members 82-87 records | the trace's pinned order | **WIRED** (the member-17 PostImport canonicalizer gap becomes a pass — its MatMul canonicalization is load-bearing) |
| fuse-activation-ops (the AdjustForVU executor, member 165) | fuse_activation_ops.cpp (303 l) | **NOT WIRED — the named residual**: the PPE post-op callback is untranslated in the shared dialect tree (dialect/vpu/nce.rs `retrieve_non_eltwise_ppe_attribute` errors on any post_op attr), so wiring it now would break the NCE conversion loudly; the re-entry condition is that callback (the conversion tree's owner) |
| OptimizeSliceExpand (members 276/281/308) | optimize_slice_expand.cpp (2035 l, ~25 patterns) | **GAP** — the next pinned item; the corpus-relevant pattern is OptimizeExpandSlice (the Expand/Slice pair fusion) |
| the MemPermute tail (MovePermutePostEltwise :262, BeforeOp :265, ThroughEltwise :267, AdjustAroundOp :270, MemPermuteProcessing :291-295) | per-member citations in build_ie_pipeline_40xx | **GAPS** — the owners of the zdec2 MemPermute 25→2 / PermuteCast 6→37 / ShapeCast divergence |
| AdjustConvolutionShape / AdjustConvWeights / AdjustConvInputShape (:272/:277/:278) | adjust_convolution_shape.cpp etc. | **GAPS** |

Three latent substrate bugs the route exposed, FIXED: the expansion's
bias pads were rank-1 (expand_activation_channels.cpp:167-176 requires
rank-matched C-dim pads), the pass-materialized consts now carry the
Bytes payload under both content attr spellings (the import's Opaque
print form vs the Bytes readers), and the PAR
CanonicalizerReshapeSet AR-fusion created unreadable ARs (the fused op
kept the outer name but lost dim_mapping — now derived via
create_reassociation_map, declining when inexpressible).

## (c) THE COMPOSITION GATE — ours vs the reference dump, per entry

| entry | the dump's NCE composition | ours (after this session) | verdict |
|---|---|---|---|
| mnist-12 | 3 conv + 2 pool (the FC as a conv, the Adds as conv biases, the ReLUs as post_op) — VPU.NCE ×5 | **3 VPU.NCEConvolution (all bias-folded) + 2 VPU.NCEMaxPool, 0 VPU.Add, 0 VPU.MatMul** — VPU.NCE ×5 | **CLASSES MATCH** (the gate asserts the composition, not just the count); residual: the 2 VPU.ReLU (the post_op route, see (a).3) |
| zdec2 | 17 Convolution / 4 Add / 2 MemPermute / 37 PermuteCast / 11 ShapeCast pre-conversion; 23 DPU tasks (17 conv + 4 eltwise + 2 pool) | **IE.Convolution ×17 pre-conversion** (pinned by the wave-4 final inventory — every MatMul an FC then a conv), **NCEConvolution ×13 + NCEEltwise ×4** at ConvertIEToVPUNCE | the conv/eltwise classes match; residuals: the qk/pv quartet blocks on the non-const IC-padding path (the MemPermute tail's un-collapsed chains leave unaligned IC), MemPermute 25 vs 2 / PermuteCast 6 vs 37 / ShapeCast 8 vs 11 (the tail), the 2 pools (the softmax-pad machinery), the ShapeCast VPU rename (cross-tree) |
| zattn-m4 | the matmul AS a Convolution [1,128,4,1]×[16,128,1,1] (fresh refdump); task.dpu + task.dma sections, NO shave | the conv form matches (the FC route's product); OC=8 unaligned on the short chain, NCE-converts with the expansion | the OLD SW.Kernel task graph was the divergence; the faithful conv form now blocks at the untranslated VPU.MemPermute bufferization pattern (the re-entry condition for the wave-8/9/10 m4 gates — re-pinned to the honest blocker) |
| zattn-rope / zattn-gqa-rot | RoPE/GQA SW paths | unchanged in class (the FC route is a no-op — no 2D matmuls) | unchanged |

The oracle (tests/data/vpux-wave6-oracle.txt) re-pinned with the new
07b/08b/10b/13b stages; zdec2's stage-25 line records the cross-tree
gap as a STAGE-FAILED entry (the IE.ShapeCast rename in conversion/ —
the parallel agent's tree).

## (d) The residual list (the round-3 queue, pinned order)

1. **The MemPermute tail** (MovePermutePostEltwise :262,
   PropagateMemPermuteBeforeOp :265, ThroughEltwise :267,
   AdjustAroundOp :270, MemPermuteProcessing :291-295) — owns zdec2's
   MemPermute 25→2 / PermuteCast 6→37 collapse AND the qk/pv convs'
   unaligned-IC blocker (their input chains re-shape through the tail)
   AND m4's 2 MemPermutes (the bufferization re-entry condition).
2. **fuse-activation-ops** (member 165) — gated on the PPE post-op
   callback in the shared dialect tree; closes mnist's 2 VPU.ReLU and
   the zdec2 post_ops.
3. **OptimizeSliceExpand** (members 276/281/308) — mnist's Expand 3 /
   Slice 3 → the reference's 1+1; the corpus pattern is
   OptimizeExpandSlice (the pads/sizes fusion algebra).
4. **AdjustConvolutionShape / Weights / InputShape** (:272/:277/:278).
5. The softmax-pad machinery (the reference's zdec2 MaxPool 1×1 ×2 +
   the Concat zero-pads — the [1,16,4,4] softmax/pool forms).
6. Cross-tree (the parallel agent's queue): the IE.ShapeCast VPU
   rename (ConvertLayers2VPU), the VPU.MemPermute bufferization
   pattern, the PPE post-op callback.

## What the byte gate inherits

The `zeolite blob` sha256 (795525b2…c96) is UNCHANGED (the workload
tree is untouched by the vpux passes; verified). The golden-blob byte
equivalence now inherits, in order: the MemPermute tail (the DPU task
shapes), then the NCE bufferization patterns, then the ELF lowering —
the stage-2a/round-2 composition work is what those stages serialize.
All 819 tests green, fmt, all five goldens verified against
manifest.json.
