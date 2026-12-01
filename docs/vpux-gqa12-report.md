# vpux stage34-gqa12 (2026-12-01, branch stage34-gqa12) — THE LATE-ShapeTo4D POSITION FIXED + the #225-#232 unwind composed 1:1 + β/δ CLOSED: the wrap entry now structurally matches the reference — 310456 of 311384 B, the band permutation pinned as the remaining owner

THE MISSION: (1) the late-ShapeTo4D position, (2) the #225-#232
re-restructure + β + δ, (3) the band permutation, (4) THE GATE.

## (a) The pipeline-position fix — dump-derived, 1:1

The full-pass refdump's own numbering (the 565 "IR Dump Before"
markers) pins the reference's true order around the late ShapeTo4D:

- #207 FuseActivationOps — the exit state equals our 13d exit
  (the #208-#223 quant block is NET IDENTITY on this FP16 corpus —
  a 2-line diff: the header; every per-pass diff renumbers and
  cancels).
- **#224 ConvertShapeTo4D (late)** — re-4D-ifies the swapped seqlens
  Add: `Reshape(seqlens_k)[1,1,1,1]` + 4D const + 4D Add +
  `Reshape[1]` + `AR[1,1,1,1]` (the sandwich).
- #225 SwapViewOpAndClamp (folds the [1] const), #226
  SwapConvertWithSWOp (const reorder), #227 RunF16ToF32ConvertOnDPU
  (no-op) — net cosmetic.
- **#228 OptimizeActivations executor — THE UNWIND OWNER**: its
  swap-operations-set runs SwapWithBias<AddOp> (the rewriter set is
  registerSwapOperationsRewriters, the OptimizeActivations strategy,
  optimize_activations_pipeline_strategy_getter.cpp) — SwapWithBias
  matches the plain IE.Reshape parent (swap_operations.cpp:329-350
  "AffineReshapeOp/ReshapeOp/TransposeOp"), From
  `x→Reshape→Add(Reshape(x), const4D)` To `x→Add(x, const'[1])→
  Reshape` — the p228→p229 dump shows exactly this.
- #229 Canonicalizer — ConvertToAffineReshape on the moved Reshape +
  view-chain fusion.
- #230 OptimizeTileOp — Tile+Add → broadcast Add (a form our
  decomposition already emits; no Tiles on this chain).
- #232 ConvertBatchedLayerTo1N.

**The fix (tests/gqa_stage_list.rs):** `13-convert-shape-to-4d-late`
MOVED from right-after-fuse-scale (~#139) to its true #224 slot
(between 13d-fuse-activation-ops and 13e-convert-batched-layer-to-1n),
followed by the NEW `13d5-swap-operations-228` (our SwapOperationsPass
= the executor's swap set) + `13d6-canon-member-229`. Verified
op-for-op: our 13e-entry seqlens chain is now exactly the reference's
p232 form — `[const[1], Add[1], AffineReshape[1,1,1,1], broadcast
Add[1,1,1,4], AR[4]]` — and the wrap-entry position-1 block-top
materialization (`attn.past_seqlen.add_0.target`) is GONE (pinned by
the new `gqa12_late4d_position_pin` regression test).

**The translation gap the fix exposed (a real bug, closed 1:1):** the
rank-1 si32 seqlens Add now reaches ExpandActivationChannels exactly
as in the reference — and our translation PANICKED (calcPadsEnd
indexing shape[1] on rank 1). The reference's
`AlignedChannelsOpModel::verifyChannels` (NPU37XX/40XX
aligned_channels_ops.cpp:27-31) has the guard
`!canBeExecutedOnNCE(op) && !isAlignmentBeneficial(op) => LEGAL` —
an SW-fallback op is never expanded. Translated 1:1 including
`VPU::NCEInvariant::isAlignmentBeneficial` (VPU/utils/nce_invariant.cpp
:634-659 — the SoftMax axis-C/IC>256/isParentOptimalForAlignment gate
+ Attention/FlashSDPA) and the same guard in both alignment getters.

## (b) β + δ — the VPUIP view-op identity folds

- **β (the gather reshape_output):** our GatherDMA carried a trailing
  identity `GenericReshape [1,1,4,64]→[1,1,4,64]`; the reference's
  wrap chain ends at the DMA. Root: `VPUIP::GenericReshapeOp::fold`'s
  identity arm (generic_reshape.cpp:125-133) — translated into our
  canonicalizer with the FULL NdType comparison (strides encoding
  included) as the faithful mirror of the reference's MLIR memref
  equality: it fires exactly where the reference's types match and
  declines where the reference's strides differ (the m4 boundary).
  The gather chain now matches the reference's wrap form exactly.
- **δ (the posids SubView 6-vs-4):** the reference's
  TileActShaveKernelTask creates the identity SubView over the
  broadcast [1,1,1,1] operand too — and the greedy driver folds it
  IN-PASS (`VPUIP::SubViewOp::fold`'s identity arm, subview.cpp:447
  -449). Translated at our creation site (the exact point the
  reference's fold fires): the zero-offset + full-size condition —
  this substrate's encoding of the reference's type equality (our
  source types carry None strides, so a literal `==` would never see
  the identity). Wrap SubViews 6→4 (45→39 total) = the reference's
  own form.

The wave-6 oracle re-pinned per its documented protocol (the
GenericReshape census drops are the reference's own folds: gqa
26→24/31→27, zdec2 47→46/67→64; every other count unchanged).

## (c) THE gqa vpux-diff (this tree)

```
DIFFER: a=310456 bytes b=311384 bytes, first divergence at file offset Some(352)
  [ 4] buffer.Constant.0.constant       DIFF a=8960 b=8928  (first payload divergence +4)
  [ 7] shave.params                     DIFF a=6320 b=6320   (+1)
  [ 8] program.managedBarrier           DIFF a=720 b=744     (+30)  ← was 696 pre-session
  [10] task.shave.invocation.0.0        DIFF a=1920 b=1920   (+56)
  [11] task.dpu.invariant.0.0           DIFF a=2112 b=2112   (+69)
  [12] task.dpu.variant.0.0             DIFF a=1344 b=1568   (+30)
  [13] task.dma.0.0                     DIFF a=6272 b=6272   (+248)
  [14] task.dma.0.1                     DIFF a=1568 b=1568   (+64)
  [17] program.workItem                 DIFF a=960 b=960     (+128)
  [20] program.mapped_inference         DIFF a=2432 b=2432   (+816)
  [22] perf.metrics                     DIFF a=320 b=320     (+16)
  [45] rela.task.dma.0.0.symtab         DIFF a=1224 b=1176
  [47] rela.task.dma.0.1.symtab         DIFF a=240 b=192
  [49] rela.program.workItem.symtab     DIFF a=144 b=144
```

managedBarrier 696→720 (target 744) with the position fix; the
wrap-entry structural owners (position-1 materialization, β, δ) are
all closed but the blob bytes did not move — the remaining 928 B is
content-order, not structure.

## (d) The band permutation — pinned as THE remaining owner

The reference's const.Declare band at the wrap entry (and already at
the UngroupBoundedBuffersAsFuncArgs boundary, line 36070 of the
refdump — MoveDeclarationsToTop does NOT reorder it):
`[qk-weight [1,12,4,1], pv-weight [12,128,1,1], Subtract_462,
EAC-table [16,1,1,4], Add_557, Greater_558, Add_466, Select, Select]`.
OURS at the same boundary: `[Add_557, Greater_558, Add_466,
Subtract_462, Select, Select, EAC-table [16,1,1,4], as_conv
[128,12,1,1], EAC [128,1,1,4]]` — the conv-weight consts trail
instead of leading, and Subtract_462 sits at index 3 vs the
reference's 2. The const band order drives buffer.Constant.0
(8960-vs-8928), the DMA order (task.dma + rela sections), and through
the scheduled order the managedBarrier count (720-vs-744) and
dpu.variant (1344-vs-1568). The root is the IE-tail/VPU-boundary op
order (where the as_fc filter-reshape consts materialize relative to
the seqlens chain) — the next session's entry point, with the new
`gqa12_const_band_at_wrap` + `gqa12_gather_chain_at_wrap` probes and
the per-stage census as the ladder.

## (e) THE COMPILE-PERF GATE — GREEN

median 0.0419 s vs the reference's 0.089 s (ratio 0.47) under the
concurrent zdec13 session's load; the gqa11 solo measurement was
0.0082 s. Gate ≤ 0.089×1.2 PASSES either way.

## (f) The honest state

- **THE GATE is NOT asserted** — 310456 of 311384 B. The wrap-entry
  structural cascade (the late-ShapeTo4D position, the #225-#232
  unwind, β, δ) is CLOSED and dump-verified; what remains is the band
  permutation (the const/materialization order at the IE→VPU
  boundary) + its downstream schedule-order effects
  (managedBarrier 720-vs-744, dpu.variant 1344-vs-1568).
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL; zdec2 blob-form gates hold (zdec3-check + zdec5/10/11);
  1036 tests green — the zdec6/zdec7 compile-perf flaps are the
  documented concurrent-session load, baseline-reproduced with this
  session's changes stashed (0.128-0.139 s on the UNMODIFIED tree);
  fmt clean; `zeolite blob` sha256 795525b2…c96 unchanged; goldens
  untouched; every cargo through scripts/build-sem.sh.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853368 B (forms hold) | zdec13's surface (concurrent) |
| zattn-gqa-rot | EMITS (310456 of 311384 B; position+unwind+β+δ CLOSED, managedBarrier +30) | **the band permutation (the IE→VPU-boundary const order)** → THE GATE |
