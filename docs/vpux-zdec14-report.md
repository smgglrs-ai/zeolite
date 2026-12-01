# vpux stage34-zdec14 (2026-12-01, branch stage34-zdec14) — THE PASS-2 FIFO ROOT CLOSED: the PrefetchDataOps new order is EXACTLY the reference's; the slot-map cascade re-derived (program.metadata.cmx byte-identical); the remaining 1256 B re-attributed to a NEWLY-PINNED constant-band root

THE MISSION: close zdec2's last entry point (the pass-2
PrefetchDataOps FIFO arithmetic — 2 data ops placed one gap late in
the run-2 reorder) to byte-identical. THE ARITHMETIC ROOT IS CLOSED
(the reorder is now dump-proven IDENTICAL to the reference's,
position for position) — and the closure exposed that the remaining
blob delta was never schedule-attributable at all: it is a
CONSTANT-BAND structural root (the fused/sparse weight constants),
now pinned precisely as the next entry point.

## (a) THE FIX (one bit + one control-flow arm, both 1:1)

1. **THE DATA-OP SET READS THE SCHEDULER'S OWN CLASSIFICATION.**
   `PrefetchDataOps::init()` (prefetch_data_ops.cpp:33-36) reads
   ScheduledOpInfo's `isDataOp_` bit — captured at RUN-1 SCHEDULE TIME
   (feasible_memory_scheduler.cpp:2319
   `scheduled.isDataOp_ = _isDataOp[scheduledOp.op_]`, the
   identifyDataOps product over the PRE-linearize deps graph) with NO
   op-type guard and NO recompute. Our translation instead recomputed
   the classification DRIVER-SIDE (`data_op_set` over the
   POST-linearize deps) — a stand-in (TRANSLATION_PLAN rule 1) that
   diverged on zdec2's run-1 **op 11**: the scheduler's ONE prefetch
   candidate, typed ORIGINAL_PREFETCHED — a data op the recompute
   dropped. The fix: `ScheduledOp` now carries `is_data_op` (stamped
   in populate_scheduled_ops from the scheduler's own vector), and the
   `data_op_set` recompute is DELETED (the bit is the C++'s own).
2. **THE STALL-REDUCE NON-ERASE CASE RE-TRANSLATED**
   (prefetch_data_ops.cpp:146-159): the C++ RE-PROCESSES the same
   stall when the erase condition fails (the walk does not advance) —
   the second wrapped `cyclesFreed -= cost` always satisfies
   `>= cost`, so it terminates after at most two passes per stall. The
   zdec13 "re-loops forever, asserted loud" analysis was WRONG; the
   gqa network hits the case (cyclesFreed 2, cost 2: the first pass
   leaves 0 < 2, the second wraps and erases). The old `unreachable!`
   panicked on gqa10_async_region_graph once the data-op fix changed
   the gqa pass-1 routing — the panic was the tell.

## (b) THE PROOF INSTRUMENT + THE RESULT

`scripts/zdec14-ref-order-recover.py`: the reference's PrefetchDataOps
new order is RECOVERABLE from the run-2 traces — both run-2 traces
schedule the same graph, every op is identified by its
(cycleBegin, cycleEnd, type) Scheduled-op fingerprint (76/76 unique on
both sides), our run-2 numbering maps to run-1 via our own new order,
and AsyncDepsInfo indexes exec ops by IR position — so the alignment
composes into ref-run2-idx → run-1-idx = the ref's reorder order.

**RESULT: our new order is IDENTICAL to the reference's, position for
position** — the divergence segment [..., 10, 16, **11, 7, 67, 13, 17,
70, 73**, 22, 24, ...] (was ours [..., 16, **7, 67, 70, 73, 13, 17,
11**, ...]). The residual run-2 trace diff is only the known-inert
ready-cascade order (libstdc++ unordered_map vs BTreeMap — the ready
SETS are sorted) and two trace-only lines we don't emit. Note: the
zdec13 report's "2 data ops (13, 73) one gap late" description was
imprecise — the ground truth (this recovery) is that ops 11 and 13
were the misplaced ones, with 70/73/17 shifting in the cascade.

## (c) THE CASCADE — RE-DERIVED (the zdec12 root CLOSED)

The slot map follows the schedule, and the corrected schedule
re-derived it: **[30] program.metadata.cmx (59,904 B) is now
BYTE-IDENTICAL to the golden** (with buffer.CMX_NN.0). The zdec12
report's pinned slot chain now matches exactly — the layer-2 FFN
weight slots MatMul_80-w @105984, MatMul_82-w @175616, MatMul_87-w
@102400, lm_head-w @178176 (the zdec12-era dump had them at the
fresh-region chain 146944/216576/286208/353792), and the rope
cos/sin adjacency at the band head. managedBarrier (1176) and
workItem (1600) stay size-exact.

## (d) THE zdec2 vpux-diff (the deliverable, honest form)

```
DIFFER: a=853440 bytes b=852248 bytes, first divergence at +353
  BYTE-IDENTICAL: MetadataSection, .strtab, .symstrtab, shave.text
    (73184), shave.data, shave.runtime, meta.PlatformInfo, both notes,
    info.compiler.hash, compatibility_string, ALL io sections,
    program.metadata.cmx (NEW — the slot-map cascade closed),
    buffer.DDR.0, buffer.CMX_NN.0, all three symtabs,
    task.shave.range.0.0 + its relas, rela.task.shave.invocation,
    rela.task.dma.0.1.symtab.io.NetworkOutput,
    rela.program.mapped_inference.symtab, program.nnrt_config,
    program.workItem 1600 + its relas, program.bootstrap
  EXACT SIZE (content diff = the constant-band root):
    shave.params, shave.invocation, dpu.invariant, dpu.variant,
    managedBarrier 1176, dma.0.0, dma.0.1, mapped_inference,
    perf.metrics
  DIFF (count): buffer.Constant +1024 (678912 vs 677888),
    rela.task.dma.0.0.symtab 1848 vs 1752 (+4),
    rela.task.dma.0.1.symtab 336 vs 264 (+3)
```

The IDENTICAL gate is NOT met; the developer-reachable form (852184)
is NOT met either (our blob ≠ the devbuild blob, first divergence at
+353) — **1256 B of remaining translatable delta** (1192 + the 64-B
DEB boundary per zdec3 §4). THE HONEST ATTRIBUTION (a CORRECTION of
the zdec12 report): the remaining delta is NOT the band ORDER and NOT
the schedule — with the schedule and slot map now exact, it is the
**CONSTANT-BAND STRUCTURE**:

- Our FIRST fused weight constant is a 2-piece fusion
  [KG table 2048][flattened sparse blob 32768] — the weights piece is
  the `reorder_in_1.reorder` const whose content packs
  [compressed data 22528][sparsity-map-like records 2560][tail 7680]
  CONTIGUOUSLY (probe: `ZDEC14_FUSE_DEBUG=1` on fuse_constants.rs).
- The GOLDEN's corresponding band region is PIECED:
  [table][compressed weights window 23552 = data 22528 + 1024 zero
  pad][sparsity map window 3584 = records 2560 + 1024 zero pad]
  [next const 5632 @29184] — the golden's DMA tasks read FOUR
  separate sources inside the first region (24576, 25600, 28160,
  29184) where ours reads ONE (24576), and ours reads three sources
  in the 94-98 K region (94208/95488/97536) where the golden reads
  one (98816).
- I.e.: our pipeline FUSED (and pre-flattened) weight constants the
  reference keeps as SEPARATE pieces/consts — the FuseConstants /
  UngroupSparseBuffers / FlattenSparseWeightsTypes /
  PropagateSparsityCompression surface (vpip_012/029/031/065), UPSTREAM
  of and independent from the scheduler. The C++ semantics that
  produce the golden's windows: `appendContentToVector`
  (const/utils/utils.cpp:291-303) copies each folded const into the
  fused buffer at its TYPE's total-alloc size (zero pad tails), and
  `SparsifyAttr` (const/attributes/sparsify.cpp:116-166) zero-fills +
  packs per-OC segments aligned to VPU_WEIGHT_SET_BYTE_ALIGNMENT=16.
- The entry point for the next session: an IR-level census of the
  const band at the post-vpip position (which const.Declares exist,
  their piece structure and order) vs the reference's post-vpip MLIR
  dump — the same dump-diff method as the scheduler rounds.

## (e) perf + the honest state

- **rope**: blob IDENTICAL (66224 B) — green.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green.
- **zdec2**: 853440 B (unchanged in size; the schedule/allocation
  content shifted but the constant-band root dominates the diff).
- **zdec2 compile perf**: the zdec6 gate GREEN standalone (median
  0.1141 s over 7 runs, ≤ the 0.1236 bar = 1.2x the reference's
  0.103 s); the full-suite run flapped at 0.13 s under host load
  3.1-3.7 (the documented load-flap class — the parallel gqa agent's
  builds; not this change).
- **tests**: 1029 green + the one load-flap perf failure; the gqa
  forms hold (gqa10_async_region_graph PASSES with the stall-reduce
  fix — it exercises the non-erase case the old translation asserted
  unreachable).
- fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens read-only; every cargo invocation through
  scripts/build-sem.sh; nothing over 10 MB in /tmp
  (/tmp/opencode/zdec14_* probe names).
