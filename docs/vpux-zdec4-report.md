# vpux stage29-zdec4 (2026-12-01, branch stage29-zdec4) — THE pv MemPermute CHAIN ROOT: bisected, fixed, and the zdec2 DefaultHW-exit NCE composition becomes THE REFERENCE'S OWN 23; the SHV-copy family's hidden abort root found and closed

THE MISSION (the ZDEC2-4 session): (1) bisect the pv MemPermute chain
root (the pool shape divergence), (2) close the NCE CMX-copy family +
EfficientIROrder's reorder + the copy-fusion tail (Task 128→76), (3)
the 23-task emission, (4) THE GATE: `the_zdec2_full_blob_diff` →
IDENTICAL (852248 bytes). Two commits landed before the session's
host died mid-increment-3; both are merged (e24b0ca). THE blob gate
was NOT reached in this session — it was reached by the continuation
lineage at stage36-zdec18 (e9620a0: **ZDEC2 BYTE-IDENTICAL, 852248
bytes, all 46 sections**). This report is the session's own record,
written retroactively at the lineage's request-for-completeness (the
docs numbering jumped zdec3 → zdec5).

## (a) The pv-chain bisect + fix — commit 1 (3d578b3)

THE BISECT (the live dump pair, the established discipline): a new
debug harness (tests/zdec4_dbg.rs) dumps OUR zdec2 chain after every
IE-tail stage; the reference side is the round-6 full-pipeline tree
(~/.cache/zeolite/refdump/tree-r6, one BEFORE/AFTER file per pass).
The divergence:

- OUR state entering OptimizeReorders (stage 19) matched the
  reference's 101_394 BEFORE **exactly**: `PC(transpose_in) → Reorder
  (row-major) → AR(filter_reshape [64,8,1,1]) → reorder_in_1(NHWC) →
  Conv`.
- The reference's AFTER (101_395) fuses it into
  `AR(PC-input, output order (d1,d2,d3,d0))` + ONE fused Reorder.
- The owning member: **ReorderWithLayer on the AR** — retargets the
  AR input to the PermuteCast (the row-major Reorder absorbed),
  retypes the AR output to the propagated order, inserts a
  `reorder_out` Reorder which fuses with `reorder_in_1` (FuseReorders).
- OUR decline root: `IE.AffineReshape` sat in
  `SPECIALIZED_MODELS_NOT_TRANSLATED` — the AR layout model was the
  missing piece, not a layout judgment.

THE FIX (three parts, each 1:1):

1. **AffineReshapeDimsOrderOpModelForSW TRANSLATED**
   (layout_utils.hpp:427-440 + layout_utils.cpp:403-416 +
   `Const::inferAffineReshapeOutputLayout`,
   const/utils/affine_reshape.cpp:130-171 — the canonicalizer's
   existing translation reused): `OpLayoutModel::AffineReshape` wired
   into `ie_op_layout_model`, removed from the SPECIALIZED list; the
   AR→MemPermute rank-change guard (:1604-1611) translated with it.
2. **THE NHCW-BENEFIT GATE** (permute_to_pool_utils.cpp:203-211 +
   PERMUTE_TO_POOLING_THRESHOLD hpp:19 = 32·16·224): the pv flip
   exposed the rope_q MemPermutes ([1,8,2,64], NHCW-class, 1024
   elems < threshold) to our CMTO's pool route — the gate was
   recorded "vacuous on this corpus" when only the (NWHC-class) pv
   MPs existed. With it, the rope_q pair stays MemPermute exactly as
   the reference keeps it.
3. **MaxPoolToNCE's ROOT corrected** to the reference's
   `IE::MaxPoolOp` (our CMTO pools are `IE.MaxPool`; the `MaxPool8`
   twin keeps covering the substrate importer's legacy ONNX name;
   `pool_to_nce` reads the kernel_size attr spelling; the
   ConversionTarget's dynamic-op arm the same twin). The zdec3
   session's "MaxPoolToNCE faithfully declines our divergent form"
   attribution was HALF-right: the pattern never matched at all —
   the root-op name, not the layout gate, was the blocker.

THE FLIP: zdec2's 2 pools convert at 24 — `VPU.NCEMaxPool 2`, the
DefaultHW-exit inventory **17 NCEConvolution + 4 NCEEltwise +
2 NCEMaxPool = THE REFERENCE'S OWN 23** (the zdec3 mission item 1
CLOSED; gqa-rot's 3 pools converted the same way — the gqa2
session's named next owner, closed by the same root fix). Our 23q
exit carries MaxPool 2 + MemPermute 2 + PermuteCast 41 = the
reference's own CMTO-AFTER counts (tree 123_459), the pool the
reference's **[1,64,8,1] NHWC-input form** (was [1,64,8,2] NWHC
rank-2).

## (b) The closure walk — commit 2 (3b761e1): the SHV-copy family

THE ROOT was not scattered declines but a **hidden abort**: our
AdjustMemorySpaceForSHVOps died at zdec2's graph head — the embedding
si32→i64 `VPU.Convert` hit the loud unimplemented
`isConvertSupportedOnDMA` arm, and the 26-line oracle convention
swallowed the error, so the pass never reached the
RoPE/softmax/Multiply/Gather/MemPermute ops at all.

THE ARM (NPU40XX/utils.hpp:18-32): a Convert is DMA-supported iff the
input elem is f32 AND the dst elem bf16/f16 — zdec2's si32→i64
Convert is shave-bound, exactly the reference's own judgment (the
tree's 634→635 pair: the Convert's input-0-CMX + output-DDR, the
embedding Gather chain). (MNIST/GQA RECONCILE: the stage29-mnist3
session landed the same arm on its branch; the merge reconciled.)

THE FLIP: the whole family lands — RoPE 4 ops × 3 input copies,
softmax 2, the FFN Multiply/Swish chains, the embedding Gather, the
qk MemPermute pair. **Copy 84 → 120 vs the reference's 117** (the
copy classes 36/27/21/36 vs the ref's 33/27/21/36). The reference's
per-member copy creation was pinned from the tree:
`adjust-memory-space` (member 610/611: 0→84, the NCE-op IO) +
`adjust-memory-space-for-shv-ops` (member 634/635: 84→117, the SHV
family).

## (c) THE zdec2 vpux-diff — not reached this session; the remainder named, then closed by the lineage

The honest remainder at session close: **Copy +3** (the res-chain
Adds' input-0 copies — ours' residual chains carried the
[1,1,8,128]→[1,16,8,8] ShapeCast/AR/PermuteCast forms in DDR where
the reference feeds the previous NCE.Eltwise's CMX result directly)
plus **AR +3 / PC +4 / SC −2**, attributed to "the post-CMTO PC+PC
fusions + the res-chain collapse, reference members 460-502".

**The attribution was corrected by the zdec5 session** (the tree dump
proves every member 460-501 is a no-op pair; the real owners are two
un-dumped canonicalizer slots) and the fixes landed across
zdec5-zdec18:

- **FusePermuteCasts + FuseMemPermAndPermCast** (the
  PermuteCastOp canonicalization, permute_cast.cpp:60-101 +
  permute_infer.hpp) — the PC+PC collapse. This session had the
  translation written and building when the host died (increment 3,
  uncommitted, lost with the worktree); the gqa3 session (9bec3f9)
  landed the identical translation independently, citing this
  session's zdec2 PC 41→37 pin.
- the res-chain view-op collapse, the copy-fusion tail
  (Task 128→76), the 23-task emission, and the last-mile serializer
  owners — zdec6 through zdec18.

**THE GATE (reached 2026-12-06, stage36-zdec18, commit e9620a0):
`zdec2` IS BYTE-IDENTICAL — 852248 bytes, all 46 sections** — and the
lineage closed all five corpus entries (rope 66224, m4 32528, mnist
86000, zdec2 852248, gqa 311384 — the stage37-gqa17 merge 64ea62c).
The deb-vs-developer-build 64-byte recording held: the gate target
was the golden (852248), and the last-mile diff attributed cleanly.

## (d) The honest state (at this session's close)

- **rope**: blob IDENTICAL (66224 B) — gate green, unchanged.
- **m4**: blob IDENTICAL (32528 B) — gate green, unchanged.
- **zdec2**: the DefaultHW-exit NCE composition = the reference's own
  23; the pool the reference's [1,64,8,1] NHWC form; the SHV-copy
  family landed (Copy 120 vs 117); the remainder named (Copy +3 /
  AR +3 / PC +4 / SC −2, the res-chain + PC-fusion family) — all
  subsequently closed by zdec5-18, the blob gate IDENTICAL.
- The mid-flight increment 3 (the PC+PC fusion translation) was lost
  with the worktree when the session host died; the identical
  translation landed via gqa3 — no work was lost in net.
- All 943 tests green at both commits (the wave-4 stage deltas, the
  zdec3 NCE pin, and the wave-6 oracle re-pinned with derivation
  notes), fmt clean, `zeolite blob` sha256 795525b2…c96 unchanged,
  goldens READ-ONLY and untouched (the refdump protocol held: only
  ~/.cache/zeolite/refdump writes).

## The session's method notes (for the lineage)

- The per-stage dump harness pattern (tests/zdec4_dbg.rs: run the
  pinned stage list, write our-N.ir per stage, result-typed op lines)
  became the standard bisect instrument for zdec5+ and gqa3+.
- "The 26-line oracle convention swallows pass errors" — a loud-arm
  abort silently disables a whole pass family downstream; the
  AdjustMemorySpaceForSHVOps case is the canonical example (the
  zdec3 table had attributed the missing copies to the pass's NCE
  handling, not its abort).
- A root-op NAME mismatch can masquerade as a layout decline
  (MaxPoolToNCE/`IE.MaxPool` vs `IE.MaxPool8`): the per-class
  inventory pins paper over exactly this class of bug — always
  confirm the pattern's root matches the op the dump shows.
