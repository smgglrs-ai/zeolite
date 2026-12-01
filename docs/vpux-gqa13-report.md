# vpux stage35-gqa13 (2026-12-01, branch stage35-gqa13) — THE BAND-ORDER OWNER CLOSED: OperationFolder::insertKnownConstant translated, the #225/#226 stages landed, the c2V createOrFold gap fixed — buffer.Constant.0 SIZE-IDENTICAL (8928 = 8928), the wrap band matches the reference's 11-const order exactly; 310456 of 311384 B, the remaining cascade pinned to the VPUIP-tail [1]-sandwich collapse

THE MISSION: (1) bisect the band permutation, (2) fix the owner,
(3) the cascade, (4) THE GATE.

## (a) The band-order bisect — the mechanism, dump-pinned at every rung

The reference's const.Declare band order is set by **MLIR's
OperationFolder const-hoisting**, not by any vpux pass:

- `RegionPatternRewriteDriver::simplify` (GreedyPatternRewriteDriver.cpp
  :828-903) constructs a fresh `OperationFolder` per fixpoint iteration
  and, during the WORKLIST-POPULATION walk (GPRD.cpp:845-855), passes
  every ConstantLike op to `folder.insertKnownConstant` —
  `cseConstants` defaults TRUE (GreedyPatternRewriteDriver.h:150), so
  this runs in EVERY `mlir::applyPatternsGreedily` /
  `applyPatternsAndFoldGreedily` / `mlir.canonicalizer` invocation, not
  just canonicalizers.
- `OperationFolder::insertKnownConstant` (FoldUtils.cpp:113-172): a
  constant whose (dialect, ContentAttr, result type) is already
  registered is CSE'd onto the earlier op; otherwise the op is
  registered and **MOVED TO THE FRONT of the insertion block unless it
  is already at the front or its previous op is an already-registered
  constant** (`!isFolderOwnedConstant(op->getPrevNode())`,
  FoldUtils.cpp:158-165). Const::DeclareOp is the ConstantLike op
  (DeclareOp::fold returns getContentAttr(), const/ops.cpp:48-53 —
  also why processWorklist's own fold skips it, GPRD.cpp:492-496).

The operative rule: **consts created in-body by folds/decompositions
are hoisted to the block front in reverse body order, landing ahead of
the import chain (which never moves — each of its members directly
follows a registered const).** Dump-pinned twice on the refdump:

- the post-EAC canonicalizer hoists the in-body [128,12,1,1] zero-pad
  to band position 1 (21091 → 21154 → 21324);
- the post-c2V canonicalizer hoists Subtract_462_4D@13, EAC-in@54,
  EAC-out@75 to the front as [EAC-out, EAC-in, Subtract4D]
  (25839 → 26020).

And a third rung the gqa12 report mislabeled "net cosmetic": **#226
SwapConvertWithSWOp** (16907 → 16967). BOTH its pattern families
decline on gqa (phase 1 needs an f16→f32 Convert over an NCE parent —
the corpus is FP16 with only si32→f16 converts; phase 2 needs shape
size ≥ 1024 — the corpus Adds are [1,1,4,1]), but phase 2 runs
`mlir::applyPatternsGreedily` — the same Region greedy driver — and
the gqa const band sits BEHIND the leading seqlens Reshape at that
point, so the folder population REVERSES the whole band:
[Subtract4D, Select, Select, Add_466, Greater, Add_557] →
[Add_557, Greater, Add_466, Select, Select, Subtract4D]. That is the
eltwise-band owner.

## (b) The fixes — three landed

1. **`folder_insert_known_constants`** (canonicalizer.rs): the 1:1
   translation of insertKnownConstant's move arm, run at the top of
   every CanonicalizerPass fixpoint iteration (the population walk
   precedes processWorklist, matching the reference iteration order).
   The CSE arm is a RECORDED GAP: the substrate's materialized-bytes
   key cannot express ContentAttr base+chain identity — zdec2's
   post-import band (dump-pinned 32→16) carries a same-bytes/same-type
   pair the reference keeps distinct, and no corpus exercises the
   reference's const-CSE, so the arm is declined rather than
   approximated.
2. **The two missing IE stages** (gqa_stage_list.rs):
   `13e0-swap-viewop-and-clamp-225` (the Clamp rewriter declines — no
   IE.Clamp on the corpus; the pass's observable effect is its local
   DCE erasing the dead [1] Subtract_462 const the late 4D re-structure
   orphaned, refdump 16846→16907) and `13e1-swap-convert-with-sw-op-226`
   (both pattern guards translated 1:1 and declining on the corpus, the
   rewrite bodies LOUD; the driver effect = the folder hoist, landing
   the #226 reversal at its true slot). #227 RunF16ToF32ConvertOnDPU is
   a manual walk with no greedy driver — no stage needed (dump-pinned
   16967→17027: net identity).
3. **The c2V createOrFold gap** (convert_layers_to_vpu.rs AddRewrite):
   the reference's rank-wrap builds its input reshapes with
   `createOrFold`, and `VPU::ReshapeOp::fold` (VPU/IR/ops/reshape.cpp
   :39-45) materializes a RE-WRAPPED const.Declare at the Add's
   position. Our plain `create_reshape` left a VPU.Reshape over the
   const that survived the whole VPU tail and folded at the bufferize
   instead — materializing the 4D Subtract at a LATE body position
   (the [Subtract, EAC-out, EAC-in]-vs-[EAC-out, EAC-in, Subtract]
   3-cycle). The const-input half of the fold is now translated at the
   wrap site.

**RESULT:** the wrap-entry const band matches the reference's
11-const order EXACTLY — [qk-reorder [1,12,4,1], pv-reorder
[12,128,1,1], EAC-out [128,1,1,4]si32, EAC-in [16,1,1,4]si32,
Subtract_462, zero-pad [128,12,1,1], Add_557, Greater_558, Add_466,
Select, Select] — and buffer.Constant.0 is SIZE-IDENTICAL
(8928 = 8928; gqa12 left it 8960-vs-8928).

## (c) THE gqa vpux-diff (this tree)

```
DIFFER: a=310456 bytes b=311384 bytes, first divergence at file offset Some(608)
  [ 4] buffer.Constant.0.constant       DIFF a=8928 b=8928   (first payload divergence +3457 — was +4)
  [ 7] shave.params                     DIFF a=6320 b=6320   (+1)
  [ 8] program.managedBarrier           DIFF a=720 b=744     (+30; 90-vs-93 ConfigureBarriers)
  [10] task.shave.invocation.0.0        DIFF a=1920 b=1920   (+56)
  [11] task.dpu.invariant.0.0           DIFF a=2112 b=2112   (+69)
  [12] task.dpu.variant.0.0             DIFF a=1344 b=1568   (+30)
  [13] task.dma.0.0                     DIFF a=6272 b=6272   (+248)
  [14] task.dma.0.1                     DIFF a=1568 b=1568   (+64)
  [17] program.workItem                 DIFF a=960 b=960     (+128)
  [20] program.mapped_inference         DIFF a=2432 b=2432   (+816)
  [22] perf.metrics                     DIFF a=320 b=320     (+16)
```

The const-band payload divergence (+3457) is the EAC-in weight-table's
CMX pointers sitting 0x20 below the golden's — a downstream allocation
effect, not band content.

## (d) The cascade — pinned as the wrap-sequence diff (the next ladder)

A full op-sequence diff at the wrap entry (tests/gqa13_wrap_seq.rs vs
refdump 50848, nested regions excluded) pins the remaining owners:

1. **The [1]-sandwich tail does not collapse in our VPUIP tail.** The
   reference keeps `AR[1] + AR[1,1,1,1]` through its whole VPU tail
   (still present at 35448, AdjustMemorySpaceForSHVOps) and the
   bufferize (36070: Subtract_462_18/19), but by the wrap entry the
   pair is GONE — the SW.Add output feeds the position_ids chain
   directly through one NNDMA. Ours carries `GR[1] + GR[1,1,1,1]` to
   the wrap. The collapse happens between refdump 36070 and 50848 —
   the MovePureViewOpBeforeCopy / post-ConvertExpand Canonicalizer /
   TileActShaveKernelTask window.
2. **The rope output GenericReshape position**: ours places
   `attn.rope_q.deinterleaved` right after the PermuteDMA; the
   reference's Reshape_485 sits after the two GatherDMAs (a view-op
   movement in the same tail window).
3. **ShapeCast forms**: the reference carries VPUIP.ShapeCast at two
   sites where ours emits GenericReshape/PermuteCast.

These order-only differences drive the +3 ConfigureBarriers (720 vs
744), the dpu.variant +224, and through the schedule the EAC-in 0x20
CMX shift — the remaining 928 B.

## (e) THE COMPILE-PERF GATE — GREEN

`the_gqa_compile_perf` PASSES (the gqa7 protocol; the concurrent
zdec14 session's load is present — the zdec6 flap baseline-reproduced
0.194 s UNMODIFIED vs 0.1345 s with these changes under the same
load).

## (f) The honest state

- **THE GATE is NOT asserted** — 310456 of 311384 B. The band-order
  owner (THE final owner per the gqa12 report) is CLOSED with the
  mechanism translated 1:1 and dump-pinned at three rungs; the const
  band and buffer.Constant.0 now match the reference exactly in order
  and size. What remains is the VPUIP-tail cascade pinned in (d):
  the [1]-sandwich collapse, the rope-GR position, the ShapeCast
  forms → the +3 barriers / +224 variant bytes / the 0x20 CMX shift.
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL; zdec2 blob-form gates hold (zdec3-check, the wave-4 stage
  deltas at the corrected 32→16 census); 1036 tests green (the zdec6
  compile-perf flap is the documented concurrent-session load,
  baseline-reproduced with this session's changes stashed); fmt clean;
  `zeolite blob` sha256 795525b2…c96 unchanged; goldens untouched;
  every cargo through scripts/build-sem.sh.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853368 B (forms hold) | zdec14's surface (concurrent) |
| zattn-gqa-rot | EMITS (310456 of 311384 B; band order + const size CLOSED) | **the VPUIP-tail [1]-sandwich collapse (36070→50848) + the rope-GR position + the ShapeCast forms** → the +3 barriers → THE GATE |
