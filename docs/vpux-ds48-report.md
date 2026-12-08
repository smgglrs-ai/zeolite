# MILE-48 — the scheduler root found OUTSIDE the scheduler: the DDRToDDRCopy gap

**Session**: stage50-ds48 (solo, Dec 8). **Mission**: the FeasibleMemoryScheduler's
round assignment for the second rotary weight DMA (the one-op head
rotation) and its cascade — the convergence toward `vpux-diff`
IDENTICAL.

## (a) THE ROOT (with citations) — it is NOT in the scheduler

### The instrument

`scripts/ds48-ours-sched-trace.sh` — the DeepSeek LLM walk under
`ZDEC13_SCHED_TRACE` (the sched_trace mirror of the reference's
`feasible-memory-scheduler-allocator` LOG_TRACE), diffed
member-for-member against the reference's own captured trace
(ds36-ref-sched2.log, 3,222 scheduling events / 2,091
`Scheduled op … during cycles` records).

### The first divergence: round 1's ready-DMA batch, ONE op

Both schedules start identically (compute op 1, its dep 0, DMA op 52)
— then the reference's round-1 ready-DMA batch runs
`[52, 53, 75, 76, 81, 82, 643, …]` where ours runs
`[52, 75, 76, 81, 82, 643, …]`: **op 53 is missing from OUR batch**.
Every later cycle in the round shifts by exactly op 53's cost
(ref op 75 begins at 4899, ours at 3255 — the 1,644-cycle hole), and
the head rotation ([9,10] vs [9]+[131]) is op 53's absence.

The trace pinpoints WHY: the reference logs
`Add to ready DMA ops '53'` (op 53 in `_readyDMAOps`, i.e.
`_isDataOp[53] == false`, feasible_memory_scheduler.cpp:550-578) —
ours logs `Add to ready data ops '53'` (a DATA op, only schedulable
via prefetch or as a dependency — deferred to a later round). The
`isDataOp` classification (cpp:466-496) is the DDR→CMX direction
test — and the two graphs' op 53s are DIFFERENT OPS:

- **ref idx 53** (cost 1644) = the zeros 15×16 f16 **DDR→DDR** staging
  DMA into the Expand's expanded buffer (the `expand_copy_0_15`
  product) → NOT a data op → round 1, cycles 3255→4899;
- **our idx 53** (cost 1644) = the input-0 activation const
  **DDR→CMX** DMA (`aligned.input-0-CMX`) → a data op → deferred.

The (kind, cost) FA-entry sequences are IDENTICAL position-for-position
(the mile-45 gate) — the rotary cluster's ops are a PERMUTATION with
matching kind/cost columns, so every kind gate was blind to it.

### The structural root: OUR pipeline folds the wrong copy

At BT5-exit (post-ConvertExpand) the two clusters are IDENTICAL
(verified with the new pre-BT38 `net_func_block_for_dump` fallback —
previously the BT IR dump came out EMPTY before WrapIntoAsyncRegions
at BT38 because the dump keyed on async.execute/VPURT.Task ops): the
`pad_filter` Expand's ConcatView chain over the 16×16 DDR expanded
buffer, the input copy (the 1×16 concat → the buffer's row-0 SubView),
the zeros pad copy (→ the rows-1-15 SubView), and the outer
`input-1-CMX` Copy (16×16 DDR→CMX).

The flip happens INSIDE **BT14 = VPUIP.OptimizeCopies**:

- **The reference** runs `DDRToDDRCopy` (optimize_copies.cpp:1210,
  benefit [2] — the safeRunOnFunc order :3963-3980 puts it BETWEEN
  CMXToCMXCopy [1] and ConcatViewWithCopy [3]).
  `isDDR2DDRConcatInput` (:1427-1517) matches the Expand's input copy
  (input = the parent 1×16 ConcatView, single-use output feeding the
  child 16×16 ConcatView whose inputs trace the parent or the
  const-rooted zeros copy), and `removeDDR2DDRConcatInput`
  (:1704-1753) replaces the parent concat's own 1×16 buffer with a
  FRESH SubView at the matched copy's window of the CHILD buffer
  (the 16×16 expanded buffer) — the concat chain writes the expanded
  buffer's row 0 directly, the between ops re-infer
  (`inferOpsTypeBetween` :1665-1694), and the matched copy dies with
  its output reading the parent concat's result. The child concat's
  first input is now a **ConcatView result, not a Copy** — so
  `ConcatViewWithCopy`'s `isLegalConcatViewPattern` (:2082-2110,
  every input a single-use Copy) DECLINES on it, and the outer
  DDR→CMX Copy survives as **ONE DMA** (the ref's op 55, cost 1653,
  reading the assembled ConcatView).
- **OURS** had `DDRToDDRCopy` as a recorded LOUD gap (the module doc
  listed it among "the remaining twelve patterns") — so
  `ConcatViewWithCopy` fired on the outer concat instead, retargeting
  the input copy and the zeros copy onto SubViews of the CMX
  conv-input buffer and killing the outer Copy: ours = the 1×16
  concat DMA (1737) + the zeros-direct-to-CMX DMA (1653), the
  reference = the zeros-into-DDR staging DMA (1644) + ONE 16×16
  concat DMA (1653). Different ops, different dep graph, different
  isDataOp bits — the head rotation.

**THE FIX**: `DDRToDDRCopy` translated into
`src/vpux/backend/vpux_ip/optimize_copies.rs` — both non-distributed
arms (`isDDR2DDRCopyInput`/`removeDDR2DDRCopyInput` :1222-1263/
:1505-1519 and `isDDR2DDRConcatInput`/`removeDDR2DDRConcatInput`),
the `isStridedCopy` stride test (:1402-1424), `getRootConst`/
`getRootAlloc`, `checkOpsSupportInferType` (:1646-1663; the substrate
re-infer covers SubView/Copy/ConcatView/alloc — the view family a
range member of another class declines, not the LLM/corpus form),
the two `moveRootAllocBefore` ordering fixups, the dead-copy-window
erase (the greedy driver's trivially-dead fold), and the sweep
inserted at benefit [2] between CMXToCMXCopy and ConcatViewWithCopy.
The two distributed arms (`isDDR2DDROutput`/`isParallelDDR2DDROutput`
:1354-1400) decline on this substrate (no distributed operand) with
their citations. Two unit tests pin the rewrites
(`ddr2ddr_concat_input_moves_the_concat_into_the_child_buffer` — the
rotary-cluster form; `ddr2ddr_copy_input_removed`).

### THE PROOF

- **The scheduler event stream**: ours now matches the reference's
  captured LOG_TRACE **EXACTLY** — 3,222/3,222 scheduling events and
  **2,091/2,091 `Scheduled op … during cycles` records, zero
  differences** (the reference's own log truncates at op ~1965; every
  record it captured is reproduced bit-for-bit, including the
  round-1 op 53 at 3255→4899).
- **The pre-split task order** (ds46-task-order-diff.py, our fresh
  BT78 dump): **63 → 30 kind mismatches; the head [0..191] is now
  position-for-position EXACT** (the rotary pair restored at [9,10]);
  the first mismatch moved from 10 to 192.

## (b) THE LEDGER, before → after

| row | ds47 (before) | ds48 | reference |
|---|---|---|---|
| blob bytes | 1530470976 | **1530471000** | 1530478744 |
| blob gap | +7768 | **+7744** | 0 |
| DIFF sections (of 158) | 16 | **15** | 0 |
| pre-split kind mismatches | 63 (first at 10) | **30** (first at 192, head [0..191] EXACT) | 0 |
| scheduler cycle records vs the ref's captured trace | 1 divergent at record 3 | **0 of 2091** | — |
| round-1 ready-DMA batch | op 53 missing | **matches** | — |
| dpu invariant records differing | 5658 | 5657 (field classes now the barrier-word shifts) | 0 |
| barrier records (6608 vs 6606) | 5931 real_id deltas | 6259 differ — unchanged, behind the remaining 30 | 0 |

## (c) THE DIFF STATE

`vpux-diff` **NOT IDENTICAL** — 1530471000 vs 1530478744, 15 DIFF
sections (docs/data/census/ds48-blob-diff.txt): Constant, shave.text,
shave.params, managedBarrier, task.shave.range/invocation,
task.dpu.invariant/variant, task.dma.0.0/0.1, program.workItem,
program.mapped_inference + the three rela symtabs. The precise
remainder:

1. **The sin/cos twin ORDER at FA-entry** (the next root): the
   reference's async-deps indices 60-62 are [sin-DMA, sin-SW,
   cos-SW]; ours are [cos-DMA, cos-SW, sin-SW]. The model XML carries
   Cos (layer 114) before Sin (131); the reference's OWN mid-IE dump
   (FuseScale BEFORE) is cos-first — but its pre-FA (BT41-entry)
   order is sin-first, i.e. the reference's late-IE/VPU/VPUIP legs
   FLIP the twins where ours does not. The FA schedule sorts by
   (cycleBegin, cycleEnd, op-index) — the sin/cos twins tie on cycles,
   so the op-index order decides, rotating the layer-0/1 SDPA block
   (the remaining 30 mismatches at [192..282] and [725..766]: the
   BitwiseAnd mask DMA, the cat DMAs, the SDPA/k_proj/v_proj chain).
2. **The barrier cascade behind (1)**: 6608 vs 6606 records (ours
   +2), real_id/next_same/producer/consumer deltas on 6259 records,
   the workItem/enqueue words, the act_offset/odu_ac_base addresses.
3. The shave/Constant payload deltas (the allocation cascade behind
   (1)).

## (d) SUMMARY

The mile-47 hypothesis — "the divergence is in the scheduling
algorithm itself: the heap discipline, the tie-breaking, or a ready
condition" — is RETIRED with proof: the scheduler translation is
faithful; its INPUT GRAPH diverged. The FeasibleMemoryScheduler's
round assignment for the second rotary weight DMA was a downstream
symptom of `DDRToDDRCopy` being a recorded gap in our OptimizeCopies:
without it, `ConcatViewWithCopy` decomposed the rotary pad_filter
cluster into a different DMA set than the reference's (the zeros
straight into CMX instead of DDR staging + one concat DMA), which
flipped the isDataOp classification of the cluster's ops and rotated
the model head. With the pattern translated 1:1, our scheduler
reproduces the reference's own trace bit-for-bit over its whole
captured window and the pre-split head is position-for-position
exact. The gate did NOT close: a second, smaller rotation (the
sin/cos twins at FA-entry — the reference flips them between mid-IE
and the FA boundary where ours does not) still rotates the layer-0/1
SDPA block and with it the whole barrier cascade.

GATES: cargo test --release **1342/0** (the five corpus byte gates
GREEN — the reference runs the same pattern on the corpus, so the
corpus forms were already converged; the new arms are no-ops there);
`ds_shave_exit_gate --ignored` PASS 557 s (re-pinned: the blob
1530471000, the 15-section ledger); the LLM walk deterministic;
`zeolite blob` sha256
795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
EXACT (twice, fresh paths); fmt clean. TOOLS committed:
scripts/ds48-ours-sched-trace.sh (the LLM scheduler-trace walk),
docs/data/census/ds48-blob-diff.txt (the ledger), the pre-BT38
net-func dump fallback in main.rs (the BT5/BT14 boundary dumps this
session's root hunt rode on).
