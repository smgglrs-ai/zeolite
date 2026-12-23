# MILE-52 — the feasible-memory-scheduler step-2 round: the scheduler PROVEN faithful by the reference's own trace; two real fidelity gaps fixed; the residue re-named to the post-FA emission surface

**Session**: stage54-adjvpu round 6 (2026-12-23). **Mission**: close the last
7 differing sections — the named surface was the scheduler's step-2 order +
the scan free-list.

## (a) THE ORACLE UNBLOCKED — the ds50 NEGATIVE retired

The wheel's `libopenvino_intel_npu_compiler.so` CARRIES the scheduler
LOG_TRACE: every format string ("Scheduling op: '{0}'",
"Scheduled op: '{0}' during cycles…", "Add to ready DMA ops '{0}'") lives in
its `.rodata` — compiled in. The mile-50 NEGATIVE
(scripts/ds50-ref-trace.sh) failed on the INVOCATION, not compilation:

1. the scheduler logs under its OWN logger name
   `feasible-memory-scheduler-allocator` — the pass-argument filter
   `FeasibleAllocation`/`feasible-allocation` matches only the alloc-rewrite
   lines at the pass tail;
2. the level: `OV_NPU_COMPILE_LOG_LEVEL=4` / `LOG_LEVEL=5` never reach
   TRACE — the quoted+config forms both pinned to LOG_TRACE (the ds25
   tiling-probe method).

`scripts/ds52-ref-trace.sh` is the working capture (the logger's
localtime+strftime under a global mutex costs ~2.8k lines/min — run 1 alone
is ~340k lines ≈ 2 h; captures must be WINDOWED and detached; three
open-ended captures died silently this round).

## (b) THE TRACE VERDICT — the scheduler translation is FAITHFUL

Against the reference's own run-1+run-2 LOG_TRACE
(ds52-ref-trace3.log, 457k lines, both runs through op ~6910):

| stream | ours vs the reference |
|---|---|
| run-1 order-sensitive events | **86,013 / 86,013 IDENTICAL** |
| run-2 events (the captured window) | **66,776 / 66,776 IDENTICAL** |
| run-2 round-batch contents (953 batches) | **multisets IDENTICAL** |
| run-2 dead-event stream | **1,921 / 1,921 IDENTICAL** |

The FA-entry table (scripts/ds52-sched-table-diff.py, index-keyed over the
fresh ds50-bt49 dump): (executor, cycleBegin, cycleEnd) EXACT for ALL 16,729
rows; dep-count residue = 2 rows (132/164); the 208 missing `cycleCost`
attrs are the pinned-vector arm's deliberate cost==1 skip — schedule-neutral
(`operationCycleCost` returns 1 when absent, cpp:454-465).

**THE SIN/SWISH "SCAN DIVERGENCE" RETIRED AS A NAMING ARTIFACT**: the
addr-join's (loc,size) key mis-binds the reference's suffixed names — the
ref names the DMA-destination "Sin" (its input is the COS const!) where
ours names the SW-output; semantically both sides place the same buffers at
the same addresses. The regenerated reference FA-entry dump
(ds52-ref-fa-BEFORE.ir) confirms our `[1,1,1,1]`-pad_filter exec carries
the IDENTICAL single-token operand set at the FA boundary.

## (c) THE TWO FIXES (walls-green, both real divergences, both LLM-blob-neutral)

1. **e73575b — `VPUIP::SubViewOp::getCanonicalizationPatterns` TRANSLATED
   (ComposeSubView, subview.cpp:469-498)**: our graph kept the rotary
   pad_filter cluster's `[1,16]∘[1,15]` / `[1,16]∘[1,1,1,1]` SubView chains
   where the reference composes them at the post-ConvertExpand canonicalizer
   (40xx pipelines.cpp:61). The composition is dump-proven (our BT37-exit
   carries the composed `[0,1,0,0][1,15]` / `[0,0,0,0][1,1,1,1]` forms). 2
   unit tests (fires / declines-on-strides).
2. **6e202d1 — `insertScheduleOrderDepsForExecutor` under its dmaCount == 1
   gate (feasible_allocation.cpp:834-838)**: dmaCount =
   `config::getAvailableExecutor(module, DMA_NN).getCount()` =
   min(numOfDPUGroups, MAX_DMA_PORTS_2) = **2** on the pinned NPU4000
   platform (init_resources.cpp:86-88's default
   `getMaxDPUClusterNum` = DPU_GROUPS_6; attributes.cpp:186-188) — the
   reference NEVER runs the DMA schedule-order chain on any golden compile.
   Ours ran it unconditionally: the chain edges are transitive-reduction
   noise on the corpus (the byte gates stayed green) — but a real
   divergence class, now gated 1:1.

**The LLM blob did not move** (3998f9ca…f143 across run2/run3/run4 — the
fixes are blob-neutral on this graph): the scheduler/scan/dep surface was
already converged; the two gaps were real but sub-threshold here.

## (d) THE HONEST RESIDUE — 7 sections, unchanged, re-named

- **buffer.Constant @+176,960**: a **466,747,392-B const block misplaced**
  in the pool — ours places the embedding-class const right after the
  176,960-B matching head; the golden defers it ~466.9 MB (the golden's
  +176,960 bytes exist verbatim in ours at +466,924,352). The const
  marshalling-order surface (the FA-entry const.Declare ORDER already
  matches — the divergence is post-FA).
- **program.managedBarrier @+1396 + task.dma.0.{0,1} barrier-mask words**:
  823 DMA records with one-bit barrier-ID shifts — the rela tables expose
  them as **adjacent record PAIR SWAPS** (the same records in swapped
  order) — the barrier-scheduled DMA-list order. Likely the SAME root as
  the const pool (the const-feeding DMA order drives both).

**The named next instruments**: the rela-addend permutation compare (both
blobs' task.dma symtabs give the const-referencing order of the DMA list —
the first swapped pair localizes the ordering pass), the
q11-const-placement-map port (ZEOLITE_DEBUG_CMX manifest + the golden probe
search), and a windowed ref-trace capture of the barrier passes
(BarrierOptimization's own logger).

## (e) GATES

vpux_gate_check **10/10** (the corpus blob sha256
`795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96` EXACT at
both fixes); the qwen full-blob gate **IDENTICAL** (run twice: 845 s /
1160 s); **the ds_shave_exit_gate --ignored PASS (1,133 s)** — the full
census ladder + BLOB EMITTED 1530478744 + the 7-section ledger + the
perf.metrics pin all hold with both fixes (the blob state is byte-identical
to round 5: `3998f9ca…f143` across run2/run3/run4); the walk now peaks
**5.5 GB RSS** (the spill machinery stays gone); fmt clean.

**AN OPEN INSTRUMENT ANOMALY (the next round's first job)**: the BT49
DUMP-walk (ds52-bt49b, both fixes) printed `async-deps-count=0` and no
head-token lines at every exec — a state the byte-identical blob and the
gate's green diff both refute (the barriers encode the deps; the run-walk's
ce trace is full). The dump-walk died mid-emission under concurrent-walk
memory contention; re-dump under isolation and check whether one of the two
fixes broke the dump-walk's view (the `async-deps-count` attr path) before
trusting any BT49 dump-walk output.

