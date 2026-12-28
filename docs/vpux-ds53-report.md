# MILE-53 — the const-pool order + DMA-list order round: the dump-walk anomaly root-caused (a round-6 misread HIDING a real regression — the dmaCount gate), the CAT-entry dep structure CONVERGED to the reference's own dump (0 count / 0 set mismatches over 16,729 rows), and the 7-section residue DECOMPOSED into exactly two named roots: the member-170 canonicalizer const flip + the BarrierOptimization merge-choice band

**Session**: stage54-adjvpu round 7 (2026-12-23). **Mission**: close the last
7 differing sections — the const-pool order + the barrier-scheduled DMA-list
order.

## (a) THE ANOMALY VERDICT (Step 0) — the dump-walk was HEALTHY; the reading was windowed; the round-6 gate was the real regression

The round-6 report's open anomaly — "the BT49 dump-walk printed
`async-deps-count=0` and no head-token lines at every exec" — decomposes
into three findings:

1. **The ds52-bt49b dump is COMPLETE and CONSISTENT.** The walk itself
   finished ("BLOB EMITTED … 987.0 s"); the dump ends at the net func's
   `func.return` with all 16,729 execs; and the `async-deps-count` attr
   equals the number of token-typed leading operands on every exec
   (0 mismatches). The multi-MB quant-scale attr lines explain the
   4.15 GB / 560,628-line shape; nothing died mid-emission.

2. **"Everywhere 0" was a windowed view.** The dump's head region is
   dominated by the zero-dep input-copy DMA execs (13 of the first 16) —
   the same head pattern as the reference's own dump (its exec 1 also
   carries no `[token]` list). Only 126 of 16,729 execs are zero-dep
   globally.

3. **The real divergence the anomaly pointed at: the round-6 dmaCount
   gate (6e202d1).** With the gate's hard-coded `dma_count = 2`, our BT49
   dep distribution broke from the reference's own CAT-entry dump
   (ds50-catb-BEFORE.ir): ours 0:126 / 1:9872 / 2:2141 / 3:3653 / 4:928
   vs the reference's 0:1 / 1:3320 / 2:11075 / 3:2215 / 4:113 (+ the
   5/6/28/30/33 singletons) — while our ROUND-5 walk (the chain
   un-gated) matches the reference BUCKET-FOR-BUCKET on all ten counts.
   The reference's own dump carries the chain edges verbatim: its rotary
   cluster `%MatMul_16289 -> %MatMul_16291 -> %MatMul_16293 ->
   %past_key_values.key_16295`, each DMA waiting on the previous
   same-queue op with no memory relation (its `aten::index` GatherDMA
   reads a network input yet waits exec 1's token).
   **THE FIX (2430ab7)**: `dmaCount` resolves to **1** — the pinned
   1-tile 0x643E NPU4000 device gives numOfDPUGroups = 1, so
   attributes.cpp:186-188's `min(numOfDPUGroups, MAX_DMA_PORTS_2)` = 1;
   options_setup.hpp's applyConfig ALWAYS sets numberOfDMAPorts via
   getNumberOfDMAEngines (the round-6 "stays nullopt → 2" reading missed
   this); and our own FeasibleMemoryScheduler construction
   (feasible_allocation.rs:1015/:1052) and barrier_info's QueueConfig
   (`dma_port_num = 1`) model the same single-DMA-engine resolution.
   The round-6 "barrier-ID cascade's root" claim was refuted by its own
   blob-neutrality observation: BarrierOptimization strips the chain's
   redundant waits, so the blob stayed `3998f9ca…f143` with the chain
   ON (round 5) and OFF (round 6) alike.

## (b) THE CONVERGENCE AT THE CAT ENTRY — the dep structure now IDENTICAL to the reference's own dump

The fresh chain-ON walk (ds53-run1, both round-6 fixes + the dmaCount
fix) re-dumped BT49, and the round's new SET-keyed instrument
(ds53-depset-diff.py — round 6's diff compared COUNTS only) reports:

- **dep-COUNT mismatches: 0** (round 6's 2-row residue at ops 132/164 is
  closed — e73575b's ComposeSubView did fix them),
- **dep-SET mismatches: 0** (equal-count transpositions: none).

All 16,729 rows, every token edge. The scheduler + control-edge +
schedule-order-chain surface is CONVERGED at the IR level. The blob is
byte-identical to the round-5/6 state (`3998f9ca…f143`) — the barrier
machinery's normalization hides the chain either way, and the ledger
holds at the 7 size-equal sections (docs/data/census/ds51-run2-blob-diff.txt).

## (c) THE RESIDUE DECOMPOSED — exactly two roots, both localized

The round's rela-addend permutation instrument (extracted to
/tmp staging: ds53-rela-perm.py, ds53-dma-records.py) over
ours (ds53-run1.blob) vs the golden (deepseek-genai.blob):

**ROOT 1 — the const-pool pair flip (the marshalling-order surface).**
The whole blob's `rela.task.dma.0.0.symtab` (16,785 entries) differs in
exactly TWO const-referencing entries: ours points DMA record 135's src
at `buffer.Constant+176,960` (the 466,747,392-B `embed_tokens.weight/
fq_weights_0.ddq.fq.const_dequantized` const — C) and record 8241's at
`+466,924,352` (the 303,872-B `lm_head…scales_f16` const — A); the
golden points record 135 at `+480,832` (C) and 8241 at `+176,960` (A).
Every other addend in all three rela tables matches: **ours emits
[head 176,960][C][A], the golden [head][A][C]** — a two-element swap
with the rest of the 1.52-GB pool realigned. THE OWNER PASS (the walk's
TRACE_LOC comma-list trace): our IE member 169 (split-fake-quant, C
created) leaves the pair **C-then-A** — the reference's own FA-entry
order — and **the member-170 `mlir.canonicalizer` flips it to A-then-C**
(verified single flip; the order holds through member 271). The
reference's FA-entry dump (ds52-ref-fa-BEFORE.ir:5135-5136) keeps
C-then-A. Round 6's "the FA-entry const.Declare order already matches"
was wrong for this pair. THE MECHANISM (which fold moves C below A at
member 170) is the next round's first job — the round's new
`ZEOLITE_DSIE_IE_IR_BT=169,170` + `ZEOLITE_DSIE_IE_IR=<prefix>`
instrument (the backend BT dump's exact print form, one file per
member) is built and committed for it.

**ROOT 2 — the BarrierOptimization merge-choice band (the "barrier
words").** NOT a positional reorder (0 adjacent swaps at the record
level; the record payloads match positionally): the
`program.managedBarrier` section (6,606 24-byte entries) has IDENTICAL
pid sequences and IDENTICAL next_same reuse chains — only 724
producer-count ±1 shifts; and the task.dma record diffs concentrate in
**word[8] (+0x40, the UPDATE masks — compose_dma_task's prod_lo)**:
~823 tasks whose OWN barrier pid is one slot off (ours updates pid k
where the golden updates k+1 — e.g. task.dma.0.1 records 24/30/36:
ours {9}/{3}/{13} vs gold {10}/{4}/{14}), with the wait masks matching.
Since the CAT-entry dep structure is now IDENTICAL, the divergence is
introduced by the post-CAT barrier machinery — the merge choices of
`BarrierOptimization` (BT85) / its input ordering
(`orderExecutionTasksAndBarriers`) / the FIFO-dependency trims
(`removeRedundantBarrierProducersAndConsumers`,
`removeExplicitDependencies`) — with `VPURT.SplitControlGraph`'s
block boundaries (CONTROL_GRAPH_SPLIT_BLOCK_SIZE 5000, ~17k tasks) and
the excluded-range adjustment as the block-structure suspect. The head
band (task.dma.0.0 records 176-180) adds the group-boundary class: the
golden's task 176 updates {0,7} and waits {0,7} where ours updates {0}
— an InsertBarrierToMarkTheEndOfDescriptorGroup-position divergence.

## (d) GATES

`cargo build --all-targets` 0 errors; the full default suite green
(73 test binaries ok, 0 failed); `vpux_gate_check` 10/10 (the corpus
blob sha256 `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
EXACT); the qwen full-blob gate IDENTICAL (1 passed, 1530556736 B,
896 s); the ds_shave_exit_gate --ignored PASS (1 passed, 867 s — the
full census ladder + the blob/section pins hold; the blob is byte-identical
to the round-5/6 pin state — `3998f9ca…f143`, re-verified by the
ds53-run1 walk: every boundary census gate passed, zero STOP lines);
fmt clean. The walk peaks 6.6 GB RSS (heavy-run 19G, the BT49 dump adds
the write).

## (e) THE HONEST RESIDUE — 7 sections, now with both roots named

1. `buffer.Constant` @+176,960 — the member-170 canonicalizer const
   flip ([C][A] vs [A][C]); instrument ready
   (ZEOLITE_DSIE_IE_IR_BT=169,170).
2. `program.managedBarrier` @+1,396 + `task.dma.0.{0,1}` @+39,496/+4,096
   — the BarrierOptimization merge-choice band (823 records, one-slot
   pid shifts + the group-boundary head class); the windowed
   BarrierOptimization-logger ref-trace (the ds52-ref-trace.sh method
   under its own logger name) is the named next instrument.
3. Their three rela symtabs — downstream of the two roots.

NEXT: (1) the member-169/170 IE-member dumps → the fold that moves C
below A → the const-pool fix; (2) the barrier-merge root (our final-IR
barrier dump vs the golden's reconstructed binding, or the reference's
own barrier-pass trace); (3) THE GATE when the ledger converges.
