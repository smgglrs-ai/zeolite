# vpux stage36-gqa15 (2026-12-01, branch stage36-gqa15) — THE VF FAMILY + THE MISSING post-c2V CANONICALIZER LANDED; THE WRAP-ENTRY DIFF IS NOW ONE DELTA (the SDPA-output as_fc window) — 311480 of 311384 B (+96, every section size-identical, unchanged — both closed owners are provably blob-neutral on this tree)

THE MISSION: (1) the VF family (MoveViewOpsToVF + the wrap/unroll
relocations), (2) the ShapeCast forms, (3) the cascade, (4) THE GATE.

## (a) The VF family — TRANSLATED (commit 1011b58), dump-proven, and HONESTLY BLOB-NEUTRAL

**The mechanism, fully derived from the gqa full-pass refdump
(segments 366-373, `~/.cache/zeolite/refdump/zattn-gqa-rot.BEFORE.ir`):**

- `WrapVerticalFusionRegion` (#366) wraps **18** VPU.VerticalFusion
  regions on gqa (segment 367's census: 3 Add + 4 Convert + 2
  MemPermute + 2 NCE.Convolution + 1 NCE.Eltwise + 3 NCE.MaxPool +
  2 RoPE + 1 SoftMax — the VerticalFusionOpInterface census; Greater/
  Select/ScatterUpdate/Concat/GatherDMA do NOT implement it).
- `ManualStrategyUtils` (#367): flags all false.
- **`MoveViewOpsToVF` (#368)**: the v1 MoveViewOpsRewriter
  (move_view_ops_rewriter.cpp:19-82) — the only net-active member.
  The 368→369 diff pins its gqa effect: exactly THREE view ops move
  into their consumers' regions (Reshape_485, Reshape_518,
  Greater_558_31); every other candidate is excluded by the full
  predicate chain (dump-validated case by case):
  - the seqlens ARs: rank 1↔4 changes → `onlySupportPartialTilingDims`;
  - the cos/sin gather ARs: block-arg operands → the all-block-args/
    consts guard;
  - the ShapeCasts at the EAC sites: in/out dims orders differ → the
    v1 order guard;
  - the Expands feeding convs as FILTER: the NCE-weights exclusion
    (tilingStrategy[C]==1);
  - the expand_input Expand: `isSizeChangedOnly` (size differs, elem
    + order equal);
  - PermuteCast parents: the explicit v1 exclusion.
- `MergeVfSubgraphs` (#369): no VFPatternMatcher merge (the 369→371
  diff is the header line only).
- `EfficientIROrder` (#371): net identity on the wrapped IR.
- `UnrollUnusedVerticalFusionRegion` (#372): unwraps EVERY region
  (19 VF lines at the 372 entry, 0 at the 373 entry).

**The net-form translation.** Wrap+unroll alone is net identity BY
CONSTRUCTION (a single-op region unwraps at the VF op's own
position), so the family's whole net effect = the move's
relocations. `move_view_ops_to_vf.rs` translates the move's complete
predicate chain 1:1 (TilingViewLike + isPureViewOp, not-PermuteCast,
`onlySupportPartialTilingDims` including the AffineReshape
`isDimMappingSupported` simple/split/merge trio
(affine_reshape.cpp:159-265) and ShapeCast's adjacency rule
(shape_cast.cpp:138-169), the isVFSupported overrides (Expand's
`getSinglePaddedExpandDim`, Slice's single-use pair — Slice's deeper
`isViewOpSupportedForVF` arm fails LOUDLY as the honest boundary),
the NCE-weights exclusion, the all-block-args/consts decline,
`isSizeChangedOnly`, the dims-order guard), applies the relocation
in its provable normal form (clone-before-consumer = the unroll's
re-emit position; single-use originals DCE'd = the greedy driver's
Normal-level DCE), and keeps moved ops transparent to further scans
(region-internal in the reference). The wrap/unroll/merge members
stay no-ops with corrected derivations.

**NET RESULT on gqa:** the rope output AffineReshape
(`attn.rope_q.deinterleaved` / the reference's Reshape_485)
relocates from before the seqlens chain to after the sin GatherDMA —
the wrap-entry op order now matches the reference there (the gqa13
delta item (2) CLOSED).

**THE HONEST NEGATIVE (stash A/B, byte-proven): the relocation is
BLOB-NEUTRAL** — the gqa blob is byte-identical with the pass on and
off. A pure-view relocation emits no task, barrier, or DMA, and the
emission order of the real ops is unchanged. The gqa13 attribution
of blob bytes to the rope-GR position was WRONG; the remaining +96 B
was never owned by the VF family.

## (b) The ShapeCast forms — THE REAL OWNER: the MISSING post-c2V Canonicalizer (commit 8920e6d)

The reference's lower-IE2VPU pipeline is **[ConvertLayers2VPU,
Canonicalizer]** (NPU37XX/conversion/pipelines.cpp:31-35 — the
refdump 25839 slot, between convert-layers-to-VPU and
MaterializeScratchBuffers). **Our harnesses never ran that
Canonicalizer member** — and its `VPU::ReshapeOp::
getCanonicalizationPatterns` (VPU/IR/ops/reshape.cpp:159-165:
FuseReshapes + ConvertToShapeCast + ConvertToAffineReshape) is where
the reference converts the VPU-tail Reshapes. Dump-pinned
(25839→26020):

- the scatter_k updates Reshape [1,4,64,2]→[4,1,1,128] becomes
  **VPU.ShapeCast** (the identity-input-order + equal-rank arm,
  :49-76) — the gqa13 delta item (3)'s scatter site;
- the seqlens Reshapes become AffineReshapes;
- the const band gets its final hoists (gqa13's "post-c2V
  canonicalizer" attribution — the member our tree was missing).

**Translated:** the three VPU Reshape patterns
(`VpuFuseReshapes`/`VpuConvertToShapeCast`/`VpuConvertToAffineReshape`)
+ `VPU::ShapeCastOp::fold`'s identity arm (:288-294 — folds the
gather chains' identity Reshape→ShapeCast conversions away) + the
missing CanonicalizerPass member wired into the gate/gqa harnesses.
Probe-pinned: `attn.scatter_k.transposed_updates` is now
VPU.ShapeCast; the reference's post-c2V gqa census (AR=22, SC=4,
Reshape=0 at refdump 26020) vs our stage-26 form (AR=23, SC=4,
Reshape=0 — the +1 AR is the (c) residual). The wave-6 oracle
re-pinned per its documented protocol with the reference census
cited. NOTE: the substrate encodes IE/VPU Reshape's shape_value
under the attr key `shape` (a uniform substrate encoding, documented
in the pattern).

**The blob did not move** (+96 B unchanged): the ShapeCast-vs-
GenericReshape form difference is emission-neutral by itself (both
are pure views) — the wrap-entry ORDER still differs in one window,
and THAT is what drives the bytes.

## (c) THE cascade — now a SINGLE owner

The wrap-entry op-sequence diff (tests/gqa13_wrap_seq.rs vs refdump
50848) is now **ONE delta**:

```
=== delete ours[174:175]
  OURS: VPUIP.PermuteCast @transpose_in
=== delete ours[176:178]
  OURS: VPUIP.ShapeCast @.as_fc.filter_reshape...shapecast_in
        VPUIP.PermuteCast
=== insert ref[177:178]
  REF : VPUIP.PermuteCast @ScaledDotProductAttention_562_159
```

**The SDPA-output as_fc window**: ours lowers the output-projection
conv's view chain with [PC transpose_in + ShapeCast shapecast_in]
BEFORE the scattered-V maxpool task, where the reference puts the
task after THREE view ops and carries TWO post-task PermuteCasts
(562_159/160). Everything else — the [1]-sandwich (gqa14), the
rope-GR position (a), the scatter_k ShapeCast (b), the gather
identity folds (b) — matches the reference exactly.

The DMA-level decomposition of the remaining +96 B (unchanged from
gqa14, `scripts/zdec15-dma-dump.py`): the const-band DMA ORDER
(const+5760/NI.3/NI.4 window), the scatter-updates DMA pair swapped
(dma.0.1 [4]/[5]), the trailing DDR DMAs 26/27 swapped, and the DDR
allocation offsets (the filter DMA dest +0 vs +1024 class) — all
downstream of this window's op order through the schedule and the
alloc pass. THE ENTRY POINT for the next session: the as_fc
(UseFullyConnected → ConvertFCToConv) view-chain divergence at the
SDPA output — which reference pass creates the ref's PC 562_159/160
forms (the scattered-V maxpool's in/out permutes) vs our
transpose_in/shapecast_in pair, and where our chain should collapse.

## (d) THE gqa vpux-diff (this tree)

```
DIFFER: a=311480 bytes b=311384 bytes, first divergence at file offset Some(2464)
  [ 4] buffer.Constant.0.constant       DIFF a=8928  b=8928   (+3457)
  [ 7] shave.params                     DIFF a=6320  b=6320   (+1)
  [ 8] program.managedBarrier           DIFF a=744   b=744    (+198)
  [10] task.shave.invocation.0.0        DIFF a=1920  b=1920   (+92)
  [11] task.dpu.invariant.0.0           DIFF a=2112  b=2112   (+69)
  [12] task.dpu.variant.0.0             DIFF a=1568  b=1568   (+477)
  [13] task.dma.0.0                     DIFF a=6272  b=6272   (+1169)
  [14] task.dma.0.1                     DIFF a=1568  b=1568   (+116)
  [20] program.mapped_inference         DIFF a=2432  b=2432   (+816)
  [22] perf.metrics                     DIFF a=320   b=320    (+16)
  [45] rela.task.dma.0.0.symtab         DIFF a=1224  b=1176   (+432)
  [46] rela.task.dma.0.0.symtab.io.NetworkInput DIFF a=192 b=192 (+72)
  [47] rela.task.dma.0.1.symtab         DIFF a=240   b=192    (+72)
  [49] rela.program.workItem.symtab     DIFF a=144   b=144    (+64)
```

Every section size-identical; the whole delta = 4 extra
rela.task.dma entries, now owned 100% by the (c) window.

## (e) THE COMPILE-PERF GATE — GREEN

`the_gqa_compile_perf` median **0.0473 s** (runs 0.0472-0.0475) vs
the reference's own 0.089 s baseline.

## (f) The honest state

- **THE GATE is NOT asserted** — 311480 of 311384 B, +96. The two
  mission owners (the VF family, the ShapeCast forms) are CLOSED
  with 1:1 translations dump-pinned at every rung, and the wrap-entry
  op-sequence diff collapsed from six deltas (gqa13) to ONE — but
  BOTH closures are provably blob-neutral on this tree, and the
  remaining +96 B is owned entirely by the SDPA-output as_fc window
  (c). What remains: translate that window's reference form.
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL; zdec2 forms hold (zdec3-check, fin-check, wave9-tail
  green — the zdec harnesses were left on their own sequences, the
  zdec16 concurrent session's surface untouched); **1047 tests
  green** (the zdec6 compile-perf flap is the documented concurrent
  zdec16 load — baseline-reproduced solo at 0.1185 s, PASS); the
  wave-6 oracle re-pinned with the reference's own post-c2V census
  cited; fmt clean; `zeolite blob` sha256 795525b2…c96 unchanged;
  goldens untouched; every cargo through scripts/build-sem.sh.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853440 B (forms hold) | zdec16's surface (concurrent) |
| zattn-gqa-rot | EMITS (311480 of 311384 B, +96; VF family + ShapeCast forms + post-c2V member CLOSED — both blob-neutral; wrap-entry diff = ONE delta) | **the SDPA-output as_fc window (the transpose_in/shapecast_in pair vs the reference's post-task PermuteCasts 562_159/160) → the DMA-order/allocation cascade → THE GATE** |
