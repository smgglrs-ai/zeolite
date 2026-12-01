# vpux stage29-zdec5 (2026-12-01, branch stage29-zdec5) — the res-chain collapse closes at the IE level: zdec2's ConvertIEToVPUNCE-entry state is FORM-IDENTICAL to the reference (135/135 ops); the emission probe crosses the whole DefaultHW tail and names the next owner (the NCEEltwise DPU serializer)

THE MISSION: close zdec2's remaining named owners toward BYTE-IDENTICAL
(the rope + m4 gates already are). Three commits: the PermuteCast
canonicalization set, the AffineReshape canonicalization set, and the
FuseConstants decline fix + the emission probe. THE blob gate was NOT
reached; the emission now reaches the DPU task serializer and the
blocker chain is named at every level (section d).

## (a) The closure walk

### 1. THE BISECT CORRECTION — the "post-CMTO PC+PC fusions" (members 460-502) are ALL NO-OPS

The mission attributed the remaining IE-tail residual to "the post-CMTO
PC+PC fusions + the res-chain collapse, reference members 460-502".
The tree dump says otherwise: **every dumped member 460-501 has a
byte-identical BEFORE/AFTER pair** — none of them changes anything on
zdec2. The real owners are TWO canonicalizer slots the tree dump
leaves no file for (the numbering is `{pipelineSlot}_{dumpIndex}`;
canonicalizers between named passes are un-dumped):

- **the prefix-125 canonicalizer** — the plain mlir canonicalizer right
  after ConvertMemPermuteToOp (buildMemPermuteProcessingPipeline,
  pipelines.cpp:340-344: MPP-rewriter, CMTO, Canonicalizer, CSE,
  UniquifySimilarOps). Dump-pinned: tree `123_459` (CMTO AFTER, PC=41)
  → `127_460` (uniquify-similar-ops BEFORE, PC=37) — the pv-chain
  PC+PC pairs collapsing (PC(64x8x1x1→64x1x8x1) +
  PC(64x1x8x1→1x64x8x1) → ONE PC with mem_perm (d1,d0,d2,d3); the same
  pair after the MaxPool).
- **the prefix-62 canonicalizer** — the canonicalizer at the end of
  buildOperationConversionPipeline (pipelines.cpp:462, between
  convert-gather and convert-nce-ops-to-4d). Dump-pinned: tree
  `61_165` → `63_166`: the q-head as_fc pairs
  (AR output_reshape(8x128x1x1→8x128) + AR Reshape_15(8x128→1x8x2x64))
  become ONE IE.Reshape over the conv output — the reference keeps
  exactly 2 IE.Reshapes to the c2v entry BECAUSE of this fold.

### 2. IE.PermuteCastOp::getCanonicalizationPatterns — TRANSLATED (commit 1)

`permute_cast.cpp:58-93`: **FusePermuteCasts** (the outer PermuteCast
over an inner PermuteCast becomes ONE PermuteCast over the inner's
input with the composed mem_perm — fusePermutations'
`canFuseIntoPermuteCastOp` arm, permute_infer.hpp:44-49) and
**FuseMemPermAndPermCast** (the outer PC over an inner MemPermute
becomes one MemPermute — the mirror of the substrate's existing
MemPermute-rooted pattern). The multi-use decline (:31-37) applies
only to a MemPermute inner. The `memperm_` loc tag is
`DimsOrder::printFormat` (dims_order.cpp:368-374: canonical name, else
`[d1, d0, ...]`) — the existing MemPermute-rooted fusion's tag was
corrected from raw code digits to the same form (nothing pinned the
digits; the reference's own tags are the printFormat spelling).

**THE FLIP**: our 23r exit carries PC=37 with the pv chains in exactly
the reference's member-460 form; gqa-rot's task-graph PC drops 19→16
the same way (the reference's own canonicalization on its residual
pairs).

### 3. IE.AffineReshapeOp::getCanonicalizationPatterns — TRANSLATED (commit 2)

`affine_reshape.cpp:150-241`: **FuseAffineReshapes** — the outer AR
over an inner AR: ONE AR over the inner's input when the composed
reassociation (the vpux split-permissive `create_reassociation_map`) is
expressible AND `inferAffineReshapeOutputLayout` equals the outer's
output order; else ONE plain IE.Reshape when the outer's output order
is NCHW (the reference's own gate); **FuseWithReshape** — the outer AR
over a Squeeze/Unsqueeze/Reshape becomes one plain Reshape.

**THE FLIP**: zdec2's c2v entry reads AR=43, PC=37, IE.Reshape=2,
ShapeCast=11 — the reference's own `137_502` counts — and the
per-op (kind, shape-signature) inventory diff against `137_502` is
**ZERO mismatches across all 135 ops**. The zdec4 session's named
IE-tail residual (AR+3/PC+4/SC-2 family) is CLOSED. The fold also
matches the reference EARLIER in the chain (our 20-cse-tail AR 31→27
= the reference's member-397 count).

### 4. FuseConstants' matchFailed arms — CORRECTED (commit 3)

The emission probe found the substrate ERRORING where the reference
declines: a weights operand whose producer is not a Copy (the zdec2 pv
conv's weights are the ConcatView result — the "activation tensor"
weights source, constant_fusion.cpp:149-152 "Non constant layer
weights"). `getInputsInFusingOrder` treats every non-Copy producer as
matchFailed (matchAndRewrite failure, the task is left alone);
`copy_and_declare` now returns `Option` (None = matchFailed) for the
block-arg, ShapeCast (:204-208) and any-other-producer cases, and all
three operand slots decline the task. m4/rope unchanged (their weights
ARE the per-piece Copy).

## (b) THE zdec2 vpux-diff — NOT REACHED; the emission probe's ledger

The probe (`tests/zdec5_dbg.rs` — the mission's
`the_zdec2_full_blob_diff` in probe form: the gate session's pinned
full chain + the DefaultHW tail with the skip-and-record discipline +
`emit_blob` + the structure-aware differ) writes
`/tmp/opencode/zdec2_diff.txt`. The current output:

```
EMISSION FAILED: NCEClusterTask at 'Some("res_attn_0.expand_act_channels")':
nce_task_type 4 has no DPU serializer (task_sections.rs, the CONV/MAXPOOL corpus set)
```

**THE NAMED NEXT OWNER: the NCEEltwise DPU task descriptor** (the
VPUIPDPU eltwise expansion — the 4 res-chain Add tasks; the mission's
"23-task emission" item). The emission-entry inventory (ours vs the
reference's ConvertAsyncOpsToTasks exit,
`zdec2-ConvertAsyncOpsToTasks-AFTER.ir`):

| class | ours | reference | note |
|---|---|---|---|
| VPUIP.NCEClusterTask | 23 | 23 | **IDENTICAL** |
| VPUIP.PermuteCast | 44 | 44 | **IDENTICAL** |
| VPURT.Task | 85 | 76 | the copy-fusion tail + view-op composition |
| VPUIP.NNDMA | 45 | 39 (+2 PermuteDMA, +1 GatherDMA) | ConvertToDMA family (tail gaps) |
| VPUIP.SW.Kernel | 13 | 21 | UnrollSwKernel is a recorded tail gap |
| VPUIP.GenericReshape | 63 | 52 | the view-op composition family |
| VPUIP.ShapeCast | 14 | 16 | — |
| VPUIP.SubView | 38 | 98 | the ref composes views the tail gaps own |
| VPURT.DeclareBuffer | 75 | 71 | — |

The tail's one HARD failure (beyond the recorded wave-6 untranslated
ledger, `/tmp/opencode/zdec2-tail-skipped.txt`):
**VPURT.WlmSplitGraphToPages** — "the barrier re-wiring arm
(barrier_pages_split.cpp:668-693) is not translated for this shape"
(zdec2 is the first MULTI-PAGE corpus entry; m4/rope were single-page).

## (c) Compile perf — not reached (no zdec2 blob). The rope/m4 perf
gates stay green (unchanged code paths; `vpux_gate_check` 5/5).

## (d) The honest state

- **rope**: blob IDENTICAL (66224 B) — gate green, unchanged.
- **m4**: blob IDENTICAL (32528 B) — gate green, unchanged.
- **zdec2**: the IE boundary is CLOSED — the ConvertIEToVPUNCE-entry
  state is form-identical to the reference's own dump (135/135 ops);
  the DefaultHW exit carries the reference's own 23 NCE ops; the tail
  crosses entirely (FuseConstants fixed); the emission reaches the DPU
  serializer. The remainder, in dependency order: (1) the NCEEltwise
  DPU descriptor (the emission blocker), (2) WlmSplitGraphToPages'
  multi-page barrier re-wiring, (3) the copy-fusion/ConvertToDMA tail
  (Task 85→76, NNDMA 45→42), (4) UnrollSwKernel (SW.Kernel 13→21),
  (5) the view-op composition (SubView/ViewOp/GenericReshape), (6) the
  golden-vs-developer-build 64-byte attribution (zdec3 §4, on record).
- **gqa-rot** (the concurrent session's corpus): the boundary counts
  are UNCHANGED; the intermediate stage pins moved (07b AR 16→15,
  AdjustLayout canon 15→20, the PAR position 26→20 — RECONCILE notes
  in the pins; "the folds move, the net graph does not").
- The goldens are READ-ONLY and untouched; every refdump citation is
  from the existing tree-r6 dump; no new reference runs this session.
- No regression at any commit: all 954 tests green (943+ bar), fmt
  clean, `zeolite blob` sha256 795525b2…c96 unchanged.
