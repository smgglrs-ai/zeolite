# zdec2 MemPermute-tail per-pass firing table (round 5 instrument)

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

The tree lands at `<dir>/builtin_module_Model0/func_func_main/` with one
BEFORE + one AFTER file per pass (the created ops carry loc fingerprints
that identify the firing rewriters — `in_reshape`, `memperm_<order>`,
`to_maxpool`, ...).

## The firing table (members 258-321; consecutive files compared
## byte-identical modulo the header line)

| member(s) | pass | verdict |
|---|---|---|
| 258-264 | ConvertToMemPermute .. LegalizeNDMemPermute | (round-4 records) MP 46->6 at the :311 canon |
| **265** | **PropagateMemPermuteBeforeOp** | **FIRES: the 2 qk MP->AR->PQ chains -> MP->AR->PC (PQ 2->0, PC 31->33)** |
| 266-270 | canon, PMThroughEltwise, CSE, Uniquify, AdjustAroundOp | no-op (266/268 keep the state) |
| 271-273 | OptimizeAvgPool, AdjustConvolutionShape, AdjustGroupConvShape | no-op |
| 274-278 | ExpandActivationChannels .. AdjustConvolutionInputShape | fires (round-4 records) |
| **279** | **AdjustInputShape** | **FIRES: the residual-Add Expand/Slice wrap collapses (an AR/Expand/Slice owner — round-6 queue)** |
| 280-282 | canon, OptimizeSliceExpand, CSE | fires (the OSE rounds) |
| **283** | **UniquifySimilarOps** | **FIRES: dedups the identical AR+PC producer chains (an AR/PC owner — round-6 queue)** |
| 284-290 | HandleEltwiseWithSmallHeight .. SwapOperations, canon | no-op (285 PAR fires: round-4's 23n) |
| **291** | **MemPermuteProcessingPipelineRewriterExecutor** | **FIRES: MP 6->4, AR 47->43, SC 9->11 — ONLY the 2 pv tail chains (the loc fingerprints: `in_reshape` = FuseMemPermuteThroughViewOps' ShapeCast, fuse-mem-permute.cpp:392; the conv loc UNCHANGED + the output order retyped to (0,3,2,1) = MemPermuteRewriter's in-place ODU fusion, :102-105; the `memperm_NHCW` PC = the residual PermuteCast, :140-141)** |
| **292** | **ConvertMemPermuteToOpPass** | **FIRES: MP 4->2, PC 33->41, +2 MaxPool — the 2 pv filter MPs take ConvertMemPermuteWithPermuteCast (:183-241: PC{dst (1,2,3,0), mem_perm (1,0,2,3)} -> MP{(0,3,2,1)} -> PC) then ConvertMemPermuteToMaxPool (:69-152: the identity-mem_perm NHWC PC, the `to_maxpool` identity pool at the NWHC target order, the out PC, the createOrFold ShapeCast)** |
| **293** | **Canonicalizer** | **FIRES: PC 41->37 (the two PC pairs of each pool conversion fuse)** |
| 294-295 | CSE, UniquifySimilarOps | no-op |
| **296-320** | RemoveViewLikeOpsChain .. ConvertDynamicQuantToVPUNCE | **ALL no-ops (byte-identical IR from 295 to ConvertIEToVPUNCE — the exit form is reached at 293)** |
| 321 | ConvertIEToVPUNCE | 13 NCEConvolution + 4 NCEEltwise |

The exit form the reference reaches: 17 conv / 4 Add / **MP 2 / PC 37 /
PQ 0** / 43 AR / 2 Concat / 2 Expand / **2 MaxPool** / 2 Reshape / 11
ShapeCast.
