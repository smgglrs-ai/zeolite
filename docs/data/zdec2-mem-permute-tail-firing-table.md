# zdec2 MemPermute-tail per-pass firing table (round 5 instrument,
# round 6 CORRECTED against a fresh full-pipeline tree,
# round 7 CORRECTED AGAIN — the conversion gate number + the OSE/canon
# member rows)

The round-5 per-pass attribution instrument: a full per-pass BEFORE/AFTER
IR dump of the REAL compiler over zdec2, via the developer-build env vars
(the same mechanism as scripts/vpux-refdump.sh, extended to a file tree):

```sh
IE_NPU_IR_PRINT_TO_FILE_TREE=1 \
IE_NPU_IR_PRINTING_FILTER='.*' \
IE_NPU_IR_PRINTING_ORDER=BEFORE_AFTER \
IE_NPU_IR_PRINTING_LOCATION=<dir> \
IE_NPU_PRINT_DEBUG_INFO=1 \
IE_NPU_PRINT_DEBUG_INFO_PRETTY_FORM=1 \
  zeolite vpux-golden corpus/zdec2.xml corpus/zdec2.bin -o probe.blob
```

The tree lands at `<dir>/builtin_module_Model0/func_func_main/` (mnist:
`builtin_module_onnx_Frontend_IR/`) with one BEFORE + one AFTER file per
pass (the created ops carry loc fingerprints that identify the firing
rewriters — `in_reshape`, `memperm_<order>`, `to_maxpool`, ...). The
round-6 regeneration is at ~/.cache/zeolite/refdump/tree-r6 (zdec2) and
tree-mnist-r6 (mnist-12).

## ROUND-6 CORRECTIONS to the round-5 table (fresh-tree evidence)

- **UniquifySimilarOps at member 283 is a NO-OP on zdec2** (the live
  pair 121_442/443: AR 57 -> 57, byte-identical modulo the header). The
  round-5 row "FIRES: dedups the identical AR+PC producer chains" was
  WRONG — the identical-balance_reshape_in AR dedup (AR 61 -> 57)
  happens BETWEEN OSE-2 (119_441 AFTER) and Uniquify-283's BEFORE, i.e.
  in the canon(280)/CSE(282) members (mlir's own passes — no func-level
  dump files); all three UniquifySimilarOps runs (420/421, 442/443,
  460/461) are byte-identical no-ops on zdec2. The AR 57 -> 47 drop is
  the SECOND PropagateAffineReshape (member 285, 446/447).
- The zdec2 IE tail order (fresh tree ownIdx): OSE(432) ACW(434) ACIS
  (436) **AdjustInputShape(438)** OSE-2(440) Uniquify(442) HEWSH(444)
  **PAR-2(446)** UniquifyBranches(448) PropagateExpand(450)
  FusePQExpand(452) SwapOperations(454) **executor(456) CMTO(458)**
  Uniquify-3(460) — no func-level canon/CSE files (mlir-internal
  passes).
- **mnist-12's executor (member 291) FIRES** (the live pair
  mnist-12-MemPermuteProcessingExecutor-291-{BEFORE,AFTER}.ir): the
  single Pooling160 MemPermute is fused into the pool's ODU (the pool
  output retyped in place, MP 1 -> 0, PC 3 -> 3 — the residual identity
  PC folds inside the greedy run). The round-5 "mnist executor no-op"
  claim was wrong at the member-291 position.

## ROUND-7 CORRECTIONS to the round-6 table (fresh-tree evidence)

- **The "13 NCEConvolution + 4 NCEEltwise" conversion gate number was
  a ROUND-5 MISCOUNT**: the live tree's ConvertIEToVPUNCE AFTER
  (137_503_convert-IE-to-VPU-NCE.mlir) carries **17 VPU.NCE.Convolution
  + 4 VPU.NCE.Eltwise + 2 VPU.NCE.MaxPool** (23 NCE ops — the "13+4"
  was a mis-decomposition of the 23), and every member from 503 to the
  ELF boundary keeps 17/4/2. Ours now re-derives 17+4 at stage 24 (the
  2 NCE.MaxPool convert at 25, blocked on the cross-tree IE.MaxPool
  rename).
- The round-6 OSE-2 row's "Expand 6->2, Slice 4->0" is
  OptimizeExpandSlice + the greedy driver's FOLD (SliceOp::fold,
  slice.cpp:85-88) — the trivial replacement slice folds in-pass; the
  round-3 scoped-gap claim "the shapecast family does not fire" is
  CORRECTED for the member-280 canonicalizer: FuseWithShapeCastOr-
  AffineReshape (shape_cast.cpp:70-100) folds the shapecast daisy
  chain, SC 12->9 at the exact position.
- The OSE-1 (member 276) diff also removes the 2 pv expand_input +
  2 qk slice_out around the softmaxes — OptimizeSliceSoftmaxExpand
  (optimize_slice_expand.cpp:1672-1719), translated round 7.
- The AR 57->47 drop at the second PAR (285) is the MoveThrough*
  patterns + the greedy driver's AffineReshapeOp identity fold
  (affine_reshape.cpp:130-139) composing the wrap pairs to identity.

## The firing table (zdec2; consecutive files compared byte-identical
## modulo the header line)

| member(s) | pass | verdict |
|---|---|---|
| 258-264 | ConvertToMemPermute .. LegalizeNDMemPermute | (round-4 records) MP 46->6 at the :311 canon |
| **265** | **PropagateMemPermuteBeforeOp** | **FIRES: the 2 qk MP->AR->PQ chains -> MP->AR->PC (PQ 2->0, PC 31->33)** |
| 266-270 | canon, PMThroughEltwise, CSE, Uniquify, AdjustAroundOp | no-op (266/268 keep the state) |
| 271-273 | OptimizeAvgPool, AdjustConvolutionShape, AdjustGroupConvShape | no-op |
| 274 | ExpandActivationChannels | fires (round-4 records) |
| 275-276 | canon, OptimizeSliceExpand | fires (the OSE rounds) |
| 277-278 | AdjustConvolutionWeights, AdjustConvolutionInputShape | **278 FIRES: AR 27->61 — ALL wrap types PRESERVE the NHWC order (the round-6 divergence root evidence: every balance_reshape_in AR carries {order (d0,d2,d3,d1)} in AND out)** |
| **279** | **AdjustInputShape** | **FIRES: the 4 residual-Add Expand/Slice wraps move into the ShapeCast domain — shapecast_expand_{0,1} + shapecast_out + expand_out at the [1,16,8,8] target; Expand 7->6, ShapeCast 0->12, the ONLY new locs in the whole 438->439 diff (docs/data/zdec2-AdjustInputShape-{BEFORE,AFTER}.ir)** |
| 280-282 | canon, OptimizeSliceExpand-2, CSE | fire (AR 61->57, Expand 6->2, Slice 4->0, SC 12->9; no func-level dump files — mlir's own passes) |
| 283 | UniquifySimilarOps | **NO-OP (round-6 correction — see above)** |
| 284-285 | HandleEltwiseWithSmallHeight, PropagateAffineReshape-2 | 285 FIRES: AR 57->47 (284 no-op) |
| 286-290 | UniquifyBranches .. SwapOperations, canon | no-op |
| **291** | **MemPermuteProcessingPipelineRewriterExecutor** | **FIRES: MP 6->4, AR 47->43, SC 9->11 — ONLY the 2 pv tail chains (the loc fingerprints: `in_reshape` = FuseMemPermuteThroughViewOps' ShapeCast, fuse-mem-permute.cpp:392; the conv loc UNCHANGED + the output order retyped to (0,3,2,1) = MemPermuteRewriter's in-place ODU fusion, :102-105; the `memperm_NHCW` PC = the residual PermuteCast, :140-141)** |
| **292** | **ConvertMemPermuteToOpPass** | **FIRES: MP 4->2, PC 33->41, +2 MaxPool — the 2 pv filter MPs take ConvertMemPermuteWithPermuteCast (:183-241: PC{dst (1,2,3,0), mem_perm (1,0,2,3)} -> MP{(0,3,2,1)} -> PC) then ConvertMemPermuteToMaxPool (:69-152: the identity-mem_perm NHWC PC, the `to_maxpool` identity pool at the NWHC target order, the out PC, the createOrFold ShapeCast)** |
| **293** | **Canonicalizer** | **FIRES: PC 41->37 (the two PC pairs of each pool conversion fuse)** |
| 294-295 | CSE, UniquifySimilarOps | no-op (295 byte-identical — the round-6 correction) |
| **296-320** | RemoveViewLikeOpsChain .. ConvertDynamicQuantToVPUNCE | **ALL no-ops (byte-identical IR from 295 to ConvertIEToVPUNCE — the exit form is reached at 293)** |
| 321 | ConvertIEToVPUNCE | **17 NCEConvolution + 4 NCEEltwise + 2 NCEMaxPool (the live 137_503 pair — the round-5/6 "13+4" CORRECTED, see above; ours re-derives 17+4 at stage 24)** |

The exit form the reference reaches: 17 conv / 4 Add / **MP 2 / PC 37 /
PQ 0** / 43 AR / 2 Concat / 2 Expand / **2 MaxPool** / 2 Reshape / 11
ShapeCast. OURS (round 7, stage 23r): MP 2 / PC 37 / PQ 0 / MaxPool 2 /
SC 11 / Expand 2 / Slice 0 ALL MATCH; AR 47 (+4) / Reshape 0 (−2) /
Concat 2 (−2) are the middle-chain baseline (the round-7 report's
named remainder).
