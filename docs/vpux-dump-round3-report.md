# vpux dump-derived round 3 — the post_op route, OptimizeSliceExpand, and the zdec2 root-owner finding (2026-11-30, branch stage25-r3)

The dump-derived IE-tail session, round 3: the round-2 residual list
worked in pinned order, each item verified against a live
`vpux-refdump.sh` run at the exact pipeline position. Two of the
mission's gates CLOSE (mnist's 2 VPU.ReLU residual; the Expand/Slice
1+1); the zdec2 MemPermute gate is RE-OWNED — the round-3 dump
investigation proves its root is NOT the MemPermute tail but the
untranslated member-232 ConvertBatchedLayerTo1N (a finding that
redirects round 4).

## (a) Per-pass status (this session)

| pass | citation | status |
|---|---|---|
| fuse-activation-ops (the AdjustForVU executor's set, member 165) | fuse_activation_ops.cpp:275-288 + rewriters/fuse_activation_ops.cpp (303 l) | **TRANSLATED + WIRED** (FusePostOpsRewriter :54-129, FuseClampRewriter :135-178 the loud no-corpus arm, SwapSliceWithActivation :188-253, benefit order high/mid/low = utils/passes.cpp:17-19; attributizePostOp ops_interfaces.cpp:186-242; isSupportedPostOp = the arch37xx LayerWithPostOpModel reused on 40XX, NPU37XX/dialect/VPU/IR/layer_post_ops.cpp:46-84 + NPU40XX/interfaces_registry.cpp:39-40; getFusedClamp's no-clamp path :352-402) |
| the PPE post-op callback | NPU37XX/dialect/VPU/impl/ppe_factory.cpp:199-215 (callback<IE::ReluAttr>) + :397-403 (the eltwise delegation) | **TRANSLATED** in the shared dialect tree (dialect/vpu/nce.rs retrieveNonEltwisePPEAttribute + retrieveEltwisePPEAttribute): mode=LRELU on non-quantized output; the LeakyRelu callback (PReLUApproximation, utils/quantization.cpp:680-696) is the loud no-corpus arm |
| the substrate PostOpAttr form | ops_interfaces.cpp (setPostOpAttr/getPostOp) | **TRANSLATED** (dialect/ie.rs: the MLIR print form under `post_op` + the parameterized fields as sibling attrs — the one-key-per-.td-parameter convention) |
| OptimizeSliceExpand (members 276/281; 308 stays inside the DimensionAlignment gap) | optimize_slice_expand.cpp (2034 l) | **TRANSLATED** (the corpus-relevant surface): FoldSliceExpand :563-606, OptimizeSliceExpand :489-557 (getFuseMode :315-326 + getSliceExpandFusedParameters :365-406), OptimizeExpandSlice :1092-1133 (getExpandSliceFusedParameters :443-484), beneficialToKeepExpand IN FULL (expand_utils.cpp:263-303 + getShapeCastExpandedShape shape_infer.cpp:151-211 + getFactors :121-137 + the NCEInvariant eltwise arm nce_invariant.cpp:362-384); the ~20 remaining patterns = the recorded scoped gaps (the middle ops / pattern shapes do not exist on the corpus; the softmax form is item 5's machinery) |
| MovePermutePostEltwise / PropagateMemPermuteBeforeOp / ThroughEltwise / AdjustAroundOp / MemPermuteProcessing (members 262/265/267/270/291-295) | the round-2 pinned list | **GAPS, RE-OWNED**: the reference ENTERS the tail with MemPermute 6 + PermuteCast 31 (vs our 25 + 6) — the population is created upstream at member 232 (see (b)); translating the tail cannot close the composition gate until that lands |
| ConvertBatchedLayerTo1N (member 232) | convert_batched_layer_to_1n.cpp (751 l) | **THE ZDEC2 ROOT OWNER, IDENTIFIED** (still a gap — the round-4 head item); the old "all corpus activations are batch-1" no-op claim on the gap is REFUTED by the live dump |
| AdjustConvolutionShape (members 272/303) | adjust_convolution_shape.cpp (656 l) | **PROVEN CORPUS NO-OP** (live before/after dumps at BOTH sites: mnist-12 and zdec2 IR-identical) |
| AdjustConvolutionWeights (member 277) | adjust_convolution_weights.cpp (280 l) | **PROVEN CORPUS NO-OP** (both entries IR-identical) |
| AdjustConvolutionInputShape (member 278) | adjust_convolution_input_shape.cpp (1547 l) | **GAP, FIRE-ANALYZED**: no-op on mnist-12; FIRES on zdec2 (the AR→conv→AR H/W wrapping: [1,128,8,1]→AR[1,128,4,2]→conv→AR back) AND owns the softmax-connected machinery (the softmax-user/producer search :583-620 + the padSize/zero-const arms :868) — round-2's residual item 5 (the softmax-pad machinery, the [1,16,4,4] softmax/pool forms, the Concat zero-pads) is THIS pass |
| the cross-tree items (the IE.ShapeCast VPU rename, the VPU.MemPermute bufferization pattern) | the parallel agent's tree | unchanged (not this session's ownership) |

## (b) THE ZDEC2 ROOT-OWNER INVESTIGATION (the round-3 dump chain)

Each step a live refdump, per-section before/after at the exact
position (the dump files ACCUMULATE sections per matching pass — the
round-3 bisect learned this the hard way; counts are per-section):

1. entering the tail (member 262, MovePermutePostEltwise BEFORE):
   the reference carries **MemPermute 6 + PermuteCast 31** — our chain
   carries 25 + 6 at the same position. The tail is not the owner.
2. entering ConvertToMemPermute (member 258): the reference has R=0 +
   **PC 24** (ours: 26 leftover Reorders + 6 PCs) — the population
   difference exists BEFORE any tail pass.
3. entering OptimizeReorders (249): the reference has **R=116 +
   PC=56** (ours: R=57 + PC=6 entering it) — adjust-layouts on the
   reference's 28-PermuteCast population produced 116 reorders where
   ours produces 57 on our 6.
4. entering TransposeToPermuteCast (245): the reference has **T=28**
   (ours: T=6) — 22 more transposes upstream.
5. entering PropagateTranspose (241): T=40. Entering the late s4d
   (member 224/128, both sites): T=6 AR=39 — **matching our state
   exactly** (our divergence starts clean at member ~224).
6. the bisect through 225-239 lands on **member 232
   ConvertBatchedLayerTo1N**: a live before/after pair at the exact
   position shows **T 6→40 (+34 IE.Transpose), AR 39 unchanged** —
   the pass un-batches zdec2's qk/pv FC-route convs (their N=16/N=8
   forms are the flattened head batch, not batch-1 activations — the
   old gap claim is refuted).
7. PropagateTranspose (241) + PAR then shape the 40 into the 28 that
   t2pc converts; adjust-layouts/optimize-reorders/convert-to-
   mem-permute produce the reference's 24-PC/6-MP population; the
   tail (262-295) finishes at the dump's final **MP 2 + PC 37**.

CONCLUSION: the MemPermute 25→2 / PermuteCast 6→37 collapse AND the
qk/pv unaligned-IC blocker are owned by **member 232
ConvertBatchedLayerTo1N** (with member 278
AdjustConvolutionInputShape as the second zdec2-fired pass in the
same region). The MemPermute tail is downstream of a population we
never create.

## (c) THE COMPOSITION GATE — ours vs the reference dump, per entry

| entry | the dump's NCE composition | ours (after this session) | verdict |
|---|---|---|---|
| mnist-12 | 3 conv + 2 pool, the ReLUs as post_op=#IE.Relu (the member-165 AFTER dump), Expand 1 + Slice 1 (the member-276 AFTER dump) — VPU.NCE ×5 | **3 VPU.NCEConvolution (2 carrying ppe_mode=LRELU — the PPE post-op callback's product; the FC conv NOOP) + 2 VPU.NCEMaxPool, 0 VPU.ReLU, 0 VPU.Add, 0 VPU.MatMul, VPU.Expand 1, VPU.Slice 1** — VPU.NCE ×5 | **CLASSES MATCH, THE ROUND-2 RESIDUALS CLOSE** (the post_op form + the 1+1 Expand/Slice, both gate-asserted) |
| zdec2 | 17 conv / 4 Add / 2 MemPermute / 37 PermuteCast / 11 ShapeCast pre-conversion; 23 DPU tasks | 13 NCEConvolution + 4 NCEEltwise at ConvertIEToVPUNCE (unchanged this round); IE.Expand 5 / IE.Slice 5 (was 8/4 — OptimizeSliceExpand's algebra on our population) | conv/eltwise classes match; the residuals are RE-OWNED: the MemPermute/PermuteCast population + the qk/pv IC-pad blocker = member 232 ConvertBatchedLayerTo1N (see (b)); the 2 pools + softmax forms = member 278's softmax machinery; the ShapeCast rename stays cross-tree |
| zattn-m4 | the conv form ([1,128,4,1]×[16,128,1,1]) | unchanged (blocks at the VPU.MemPermute bufferization pattern, cross-tree) | unchanged |
| zattn-rope / zattn-gqa-rot | RoPE/GQA SW paths | unchanged (the executor is a no-op: the Swishes decline the HW model; no ReLUs) | unchanged |

The oracle (tests/data/vpux-wave6-oracle.txt) re-pinned with the 13c
(member-144 canon) + 13d (member-165 fuse-activation-ops) stages —
mnist's ReLU lines disappear at 13d; zdec2/m4/rope/gqa lines are
unchanged (their activations decline).

## (d) The residual list (the round-4 queue, pinned order)

1. **ConvertBatchedLayerTo1N** (member 232, 751 l) — THE zdec2 root
   owner: the +34 transposes, the MemPermute/PermuteCast population,
   the qk/pv unaligned-IC blocker.
2. **AdjustConvolutionInputShape** (member 278, 1547 l) — zdec2's
   H/W-wrapping + the softmax-pad machinery (round-2's item 5).
3. **The MemPermute tail** (members 262/265/267/270/291-295) —
   unblocked-in-principle once 232 lands; then the MemPermute 25→2
   gate becomes reachable.
4. OptimizeSliceExpand's remaining ~20 patterns (the
   implicit-expand/softmax/layoutcast/shapecast/concat/eltwise
   families — scoped gaps with corpus evidence) + the LeakyRelu PPE
   callback (PReLUApproximation).
5. Cross-tree (the parallel agent's queue): the IE.ShapeCast VPU
   rename, the VPU.MemPermute bufferization pattern.

## What the byte gate inherits

The `zeolite blob` sha256 (795525b2…c96) is UNCHANGED. The
golden-blob byte equivalence now inherits, in order:
ConvertBatchedLayerTo1N (the zdec2 DPU-task population — the
composition the 23-task golden blob serializes), then
AdjustConvolutionInputShape (the H/W forms + the softmax pads), then
the MemPermute tail, then the NCE bufferization patterns, then the
ELF lowering. 842 tests green, fmt, goldens untouched.
