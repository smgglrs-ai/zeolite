# vpux stage35-gqa14 (2026-12-01, branch stage35-gqa14) — TWO OF THE THREE PINNED CASCADE OWNERS CLOSED: the [1]-sandwich collapse (managedBarrier 744=744) + the CorrectNCEWorkloads depthwise split (dpu.variant 1568=1568); EVERY section size-identical, the blob delta down to +96 B (311480 vs 311384)

THE MISSION: (1) the [1]-sandwich collapse window, (2) the rope-GR
position + ShapeCast forms, (3) the EAC-in CMX pointers, (4) THE GATE.

## (a) The [1]-sandwich collapse — CLOSED (commit 999d0d4)

The window was pinned by gqa13 as "between refdump 36070 and 50848".
The bisect (Subtract_462_18/19 tracked rung-by-rung): the pair
survives UngroupBoundedBuffersAsFuncArgs, ConvertDynamicMemrefs
ToBoundedBuffers and AddBuffersForNetResults, and is GONE by the
UngroupBoundedBuffers dump (37755) — **the Canonicalizer at 37333**
(post-AddBuffersForNetResults) is the collapse site.

The mechanism, from the C++:

- `VPUIP::GenericReshapeOp::getCanonicalizationPatterns`
  (VPUIP/IR/ops/generic_reshape.cpp:167-172) registers exactly ONE
  pattern: **FuseReshapes** (:144-165) — `GR(GR(x, t1), t2)` →
  `GR(x, t2)` with the OUTER's output type, **no guard** (not even
  single-use).
- Applied to the sandwich `GR_19(GR_18(x,[1,1,1,1]→[1]), [1]→[1,1,1,1])`
  this yields the identity `GR(x, [1,1,1,1]→[1,1,1,1])`, which
  `GenericReshapeOp::fold`'s identity arm (generic_reshape.cpp:125,
  already translated in `try_fold`) removes.
- The orphaned inner GR_18 then has ZERO users — and here the second
  half: `VPUIP_GenericReshapeOp` is **`Pure`** in the ODS
  (tblgen VPUIP/ops.td:1791-1801), so MLIR's
  `wouldBeTriviallyDead` DCEs it. Our `run_local_dce` whitelisted only
  IE/VPU/const dialects — the VPUIP Pure-trait ops (SubView,
  ConcatView, PermuteCast, QuantizeCast, GenericReshape, ShapeCast,
  View, ExtractFlatSlice, the sparse/bounded group casts, StaticAlloc,
  Stub) are now in the trivially-dead surface, with the modeled-effect
  ops (NNDMA/Copy/SW.Kernel/PermuteDMA) still KEPT.

**RESULT:** `program.managedBarrier` **744 = 744** — the +3
ConfigureBarriers are gone. The wave-6 oracle characterization moved
coherently (GR 27→25 at stages 30/31, 26→24 at 29).

## (b) The dpu.variant +224 — CLOSED (commit 933e5d1)

The gqa13 attribution "+224 = the ShapeCast cascade" was WRONG — the
real owner is a workload split:

- 1568−1344 = 224 B = **exactly one extra 224-B VpuDPUVariant**: the
  golden has **7** variants over its 6 NCEClusterTasks.
- The reference at the bufferize (36070): the mask_add expand
  `NCE.MaxPool` ([1,128,4,1], the bufferize's
  ScaledDotProductAttention_562_204) carries **TWO DPUTasks** — the
  W-window pair [0,0,0,0]+[1,64,4,1] and [0,64,0,0]+[1,64,4,1].
- Traced to its birth: the op has ONE full-extent workload before
  `CorrectNCEWorkloads` (the dump before the pass) and TWO 64-channel
  workloads after it. The pass's old no-op predicate in our tree only
  checked `NCEDepthConvolution` — but `isDepthwiseOp`
  (nce_utils.cpp:63-65) **also classifies NCEMaxPool and
  NCEAveragePool**. A C=128 workload is invalid against
  `supportedChannelsDW` = {64, 32, 16} (the arch37xx table the NPU40XX
  factory reuses), and `splitWorkloadChannel`'s greedy max→min split
  (dpu_tiler.cpp:132-148) gives 2×64.

Translated (the DEPTHWISE arm; the sparse-activation and NCEPermute
arms still decline — no SparseTensorType results, no NCEPermute on the
corpus):

- `CorrectNCEWorkloadsPass` (split_nce_ops_onto_workloads.rs): the
  split + `splitWorkload`'s input-workload drop
  (workload_splitter.cpp:600-607 — a channel split re-reads different
  input channel ranges, so ComputeNCEInputWorkloads re-derives them).
- `ComputeNCEInputWorkloadsPass`: the per-workload z windows
  (`workload_in_z_split`).
- `addDPUTasks` (nce_cluster_task.rs): one `VPUIP.DPUTask` per
  workload, each with its own C-offset out tile / z-offset in tile.
- `task_locations.rs`: the **DpuVariant list enumerates the DPUTask
  ops** (7 slots, FIFO = NCE-task order then workload order — the
  VPUIP2VPUMI40XX conversion's own variant op order); DpuInvariant
  stays per-NCE-task.
- `emit_dpu_tasks` restructured per-workload: ONE invariant with
  `variant_count = the group size` (golden inv4 = 2, at +344) + N
  variants carrying:
  - the **per-variant barrier rule**
    (`lowerToRegBarrierCfgOpWithDPUVariantParent`): single-variant
    groups carry both masks; in a shared group ONLY the first waits
    and ONLY the last posts — golden V4 cbar=0x4000/pbar=0,
    V5 cbar=0/pbar=0x2000;
  - the **GLOBAL variant tag** (`var_tag` = the variant's own list
    index + 1, dpu_variant_rewriter.cpp:35-37 — golden tags 5/6 over
    invariant_index 4; the 1:1 corpora coincide with inv_idx+1, the
    split pair diverges);
  - `invar_lptr_force` (var_cfg bit 14) ONLY on the group's first
    variant (golden V4 0x0652c000 vs V5 0x06598000);
  - `DpuTile`'s new channel window (out_z/out_c/in_z/in_c): te_beg_z
    0/64, te_end_z 63/127, workload_start_z 0/64, wsize1/wsize/wnum
    64/64/64 — the golden pair's own words.
- the work-item descriptor pointer re-keyed to the head task's FIRST
  DPUTask slot (the m4/mnist workItem regression the byte gates
  caught — the location map is DPUTask-keyed now).

**RESULT:** `task.dpu.variant.0.0` **1568 = 1568**, and **our variant
4 is BYTE-IDENTICAL to the golden's V4 in every decoded word**
(invar_ptr 0x0005032a, wsize1 0x40, var_cfg 0x0652c000, cbar 0x4000,
pbar 0, dpu_cfg 0x064a4043, te_beg0 0, te_end0 0x0007e003,
wsize/wnum 0x40/0x40).

## (c) THE gqa vpux-diff (this tree)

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

**EVERY section is size-identical** (program.workItem is now fully OK
— the re-keyed descriptor pointer fixed its content too). The whole
+96 B delta is **4 extra `rela.task.dma` entries** (2+2), and the
content divergences decompose into exactly two classes:

1. **barrier-id swaps** (managedBarrier +198, the DMA relas' addends
   5760-vs-320 class, dpu.variant V5's pbar 0x1000-vs-0x2000,
   task.dma/mapped_inference/perf.metrics): the ConfigureBarrier
   assignment over a slightly different task/op order;
2. **CMX/KG address classes** (buffer.Constant +3457 — the EAC-in
   weight table's pointers 0x20 low; dpu.invariant +69/+188/189 —
   act/KG-table addresses).

Both classes are downstream of the op-ORDER owners — the gqa13
cascade items (2)+(3), now precisely entry-pointed:

- **The rope-GR position is owned by `VPU.MoveViewOpsToVF`** — NOT a
  VPUIP-tail pass. The reference wraps **36 `VPU.VerticalFusion`
  regions** on gqa (the wrap+merge+unroll family does NOT net to
  identity here — the old "dump-proven on all five corpus entries"
  claim held only for the wrap/unroll pair, not for the MOVE between
  them): at refdump segments 368→369, MoveViewOpsToVF relocates
  `Reshape_485` (the rope output AffineReshape) INTO the Concat_497
  VF region — the region's input list changes from Reshape_485 to its
  producer Transpose_484_3 — and `UnrollUnusedVerticalFusionRegion`
  then leaves it AFTER the GatherDMAs. The full family
  (wrap_vf_rewriter + move_view_ops_rewriter v1 + unroll, ~3000 lines
  with the scheduling/tiling config) is the next session's surface.
- **The ShapeCast forms** (the reference's `VPUIP.ShapeCast` at the
  scatter updates / SDPA sites vs our GenericReshape) are an upstream
  IE/VPU-conversion form choice — adjacent to zdec15's concurrent
  band-form work (kept additive here).

## (d) THE COMPILE-PERF GATE — GREEN

`the_gqa_compile_perf` median **0.0538 s** (runs 0.045–0.054) vs the
reference's own 0.089 s baseline.

## (e) The honest state

- **THE GATE is NOT asserted** — 311480 of 311384 B, **+96 B** (was
  −928 B at session start). Two of the three pinned cascade owners
  are CLOSED with the mechanisms translated 1:1 and dump/golden-
  pinned; every ELF section is now size-identical and our split-task
  variant 4 is byte-identical to the golden's. What remains is the
  op-ORDER cascade (the VF family's rope-GR relocation + the ShapeCast
  forms) driving the barrier-id and CMX-address classes above — the
  +3457 const payload, +198 managedBarrier, the 4 extra relas.
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL (vpux_gate_check 7/7 — the m4/mnist workItem regression
  the split introduced was caught by the gates and fixed in the same
  commit); zdec2 forms hold (zdec3-check, fin-check, wave9-tail
  green); **1040 tests green** (the zdec6 compile-perf flap is the
  documented concurrent zdec15 load — baseline-reproduced 0.2742 s
  UNMODIFIED vs 0.1581 s with these changes under the same load);
  fmt clean; `zeolite blob` sha256 795525b2…c96 unchanged; goldens
  untouched; every cargo through scripts/build-sem.sh.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853440 B (forms hold) | zdec15's surface (concurrent) |
| zattn-gqa-rot | EMITS (311480 of 311384 B, +96; every section size-identical, sandwich + dpu.variant CLOSED) | **VPU.MoveViewOpsToVF (the VF wrap/move/unroll family — the rope-GR relocation) + the ShapeCast forms → the barrier-id/CMX-address cascade → THE GATE** |
