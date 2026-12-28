# MILE-51 — the resumption round: the mask chain's two GAP passes (the STOPNOTE's cpfp theory retired with the reference's own boundary dump)

**Session**: stage54-adjvpu round 5 (2026-12-22, the regulatory-relaxation
resumption). **Mission**: the DeepSeek byte-identity resumption — close
the +1 IE.Convert IE-exit census delta and the cascade behind it.

## (a) THE STOPNOTE'S THEORY, RETIRED BY THE REFERENCE'S OWN BOUNDARIES

The halt's named root candidate — our
`convert_precision_to_fp.rs` legality for `IE.Convert` (the claim: ours
marks Convert unconditionally legal where the reference runs it under
`fp16TypeConverter.isLegal`) — is DISPROVEN at the first probe:
`scripts/ds46-ref-ir.sh ds51-probe1 '[Cc]anonicalizer|ConvertPrecisionToI32|UseUserPrecision' BEFORE_AFTER`
(44.3 GB, 60 boundaries — every canonicalizer boundary of the reference
compile) shows the reference's own post-ConvertPrecisionToFP state
(ds51-cpfp-AFTER.ir, byte-verified) carries EXACTLY our mask chain:

- `to/Convert {dst=i8}: tensor<1x1152xsi64> -> i8` then
  `to/Convert_214 {dst=f16}` (the materialized f16 detour),
- `index/Reshape(f16) -> Gather(f16) -> Reshape_12(f16) ->
  Reshape_12_215 {dst=i8}` — the f16→i8 bridge AFTER the reshape,
- the member-73 canonicalizer then fuses the head pair to
  `Convert(%attention_mask) {dst=f16}: si64 -> f16` (getFusedLoc of the
  pair) — IDENTICAL to our fused head (our outer-loc form).

The legality reading was wrong because the reference ALSO marks
IE.Convert legal — inside `runConvertPrecision`
(IE/utils/convert_op_types.cpp:196-198, `target.addLegalOp<IE::ConvertOp>()`),
the shared helper every one of these conversion runs goes through.

## (b) THE REAL ROOT — two untranslated GAP passes own the collapse

The reference's chain then collapses in TWO steps, each inside a pass
our walk listed as a GAP:

1. **member 82 `IE.swap-operations-with-gather-and-slice`** —
   `MoveConvertBeforeGather` (swap_operations_with_gather_and_slice.cpp:246-352):
   the f16→i8 convert SINKS below the Gather (optionally through the
   AffineReshape feeding it) at the `.pre_gather` loc; the Gather and
   the trailing reshape retype i8. Pinned at the probe's member-93
   boundary (`index/Reshape_12` reading the [1152,1] f16 reshape,
   `Gather : tensor<1152x1xi8>`, the reshapes i8).
2. **member 145 `IE.swap-convert-with-reshape-kind-ops`** —
   `PropagateConvertToFuseConverter` (swap_convert_with_reshape_kind_ops.cpp:152-345):
   a one-use Convert whose consumer chain runs through reshape-kind ops
   AND Gather (`canPropagateThroughOp` :57-62) to a second Convert is
   fused with it; `decidePropagationDirection` (:201-224) picks the end
   with the smallest element width — 64/16/8 bits here → FORWARD —
   `propagateConvertForward` (:226-262) rebuilds the head as
   `Convert(si64->i8)@<first-convert-loc>.forward` reading the
   convert-shape-to-4d AffineReshape and RETYPES the middle chain i8 in
   place. Pinned at the probe's member-150 boundary (the head printed
   `to/Convert_15818 {dst=i8}` — the FusedLoc's first NameLoc is
   "to/Convert", the `.forward` append matching our loc-string form).

THE FIX (commit 8081c7c): both passes translated 1:1 —
`swap_operations_with_gather_and_slice.rs` (MoveConvertBeforeGather +
MoveConvertAfterGather; the thirteen Slice-rooted hoists recorded as
evidenced no-fires — the corpus byte gates and the qwen full-blob gate
were green with the pass ABSENT, which proves the reference's own runs
of those patterns changed nothing on every gated graph) and
`swap_convert_with_reshape_kind_ops.rs` (all three patterns:
OpSwapConverter, PropagateConvertToFuseConverter,
EliminateConvertRoundTripThroughReshapeAndSlice), wired at their exact
pinned member slots (order preserved).

## (c) THE LEDGER, before → after

| row | mile-50/51-halt state | round-5 state | reference |
|---|---|---|---|
| IE-exit census | 12432 ops, IE.Convert 118 vs 117 (+1) | **GATE PASS** (12431-class, 0 type diffs) | 117 converts |
| blob bytes | 1530529552 (+50808) | **1530478744 — the golden's EXACT size** | 1530478744 |
| DIFF sections | 21 (13 size-class + 8 spill-class) | **7, ALL size-equal payload-only** | 0 |
| spill population | +131 spill NNDMAs, +132 spill barriers | **GONE** (task.dma/shave sections SIZE-EXACT) | — |
| mask DMA CMX | [1420032,1421183] | **[101376,102527]** | [101376,102527] |
| addr-join deltas | 170 buffers | **113** (one uniform MLP class) | 0 |
| every walk census | NCE/SHAVE/DHW/BUFFERIZE PASS (with the +1) | PASS | PASS |

The remaining 7 sections (docs/data/census/ds51-run2-blob-diff.txt):
buffer.Constant @+176960 (the const payload diverges wholesale from
that offset — an ordering/class shift behind the schedule order),
program.managedBarrier @+1396, task.dma.0.0 @+39496, task.dma.0.1
@+4096, and their three rela symtabs.

## (d) THE REMAINDER — one named surface, the ds50 NEXT ladder

The first-divergence-in-schedule-order instrument (against the fresh
`ds50-catb-BEFORE.ir`, regenerated this session — 744 MB, 11,575
DeclareBuffers) names exactly two classes:

1. the rotary `Sin` @1420544 vs the ref's 1420288 (a 256-B placement
   gap — the ds50 report's same named first-div);
2. every layer's MLP `Swish`/`Multiply` [17920-B] buffers: ours at the
   high CMX region (1287680/1323520), the ref reusing the low
   per-layer band (101376/1305600) — the list-schedule order +
   the scan's free-list reuse policy
   (`compareHeapOrderWhenCycleMatch`, feasible_memory_scheduler.cpp:116-143;
   `insertMemoryControlEdges` :827-835).

The instruments: ZEOLITE_DS50_CE_TRACE + scripts/ds51-addr-join.py +
scripts/ds51-first-div.py (both now pointed at ds51-run2),
scripts/ds50-sched-diff.py (needs our BT49 dump — one more walk), and
the ZDEC13_SCHED_TRACE (970k records in ds51-run2-sched.trace). The
reference's own scheduler trace stays compiled out (vpux_utils
logger.hpp `#if BUILD_LOG_LEVEL >= 6` — scripts/ds50-ref-trace.sh
NEGATIVE note; a reference rebuild with BUILD_LOG_LEVEL=6 is the only
trace path, decision deferred to the next round).

## (e) GATES

The five corpus byte gates GREEN (vpux_gate_check 10/10);
`zeolite blob` sha256 795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
EXACT; the qwen full-blob gate IDENTICAL (1530556736 bytes,
vpux_qwen_full_blob_gate --ignored); the ds_* boundary gates re-pinned
to the round-5 state and run --ignored (the shave gate's walk asserts
the full census ladder + BLOB EMITTED 1530478744 + the 7-section
ledger); fmt clean.
