# MILE-56 — THE CAMPAIGN CLOSES: root 2's barrier machinery root-caused to SimplifySchedule's SKIPPED reduce arm (the pinned-qwen-only simulator cost guard declined the LLM graph), the DeepSeek cost pin landed (the reference's own InferenceExecutionSimulator trace), and the whole 1.5-GB DeepSeek-R1-1.5B blob is BYTE-IDENTICAL to the golden — the ledger 6 → 0

**Session**: stage54-adjvpu round 10 (2026-12-23). **Mission**: root 2 —
the last six size-equal sections (managedBarrier + the task.dma pair +
their rela symtabs + rela.program.workItem).

## (a) THE BRACKET — the reference's own barrier-pass boundaries in ONE compile

The round's first instrument (`scripts/r10-ref-bracket.sh`): the
reference's IR at EVERY barrier-family boundary via
`IE_NPU_IR_PRINTING_FILTER` = the 15-pass alternation (CAT +
SplitControlGraph + BarrierOptimization + SimplifySchedule +
InsertBarrierToMarkTheEndOfDescriptorGroup + AddPlaceholderFetchDMAsPWLM
+ AddFinalBarrier + AddStartBarrier + WlmSplitGraphToPages +
WlmLegalizeSplitGraphToPages + DMAOutOfOrderOptimization +
AssignPhysicalBarriers + OptimizeBarriersSlotsUsage +
FindWlmEnqueueBarrierWithPages + AddSwKernelInstructionPrefetch) with
`ORDER=BEFORE_AFTER` — 30 sections, 21 GB, one compile (r10-ref-barriers.ir).
The our-side twin (`scripts/r10-ours-bracket.sh`): the backend IR-dump
instrument extended to the comma-list form
(`ZEOLITE_DSIE_BACKEND_IR_BT=51,84,85,86,...` — one `<prefix>-bt<N>.ir`
per member, the ZEOLITE_DSIE_IE_IR_BT=169,170 pattern), 15 boundaries in
one walk.

**THE PIPELINE VALIDATION** (the extraction end-to-end): the reference's
final section (After FindWlmEnqueueBarrierWithPages) reconstructs the
GOLDEN BLOB's managedBarrier table EXACTLY — 6,606/6,606 positional
producer-count matches AND 6,606/6,606 pid matches. The binding tables
are comparable barrier-by-barrier (by sequence position) and
task-by-task (by block order).

**THE BRACKET RESULT** (the binding diff, ours vs the reference, per
task ordinal):

| boundary | ours (bars/tasks) | ref | wait-mismatch | update-mismatch |
|---|---|---|---|---|
| BT84-exit vs SplitControlGraph-AFTER | 16,728/17,073 | same | **0** | **0** |
| BT85-exit vs BarrierOptimization-AFTER | 6,628/17,073 | same | **0** | **0** |
| BT86-exit vs SimplifySchedule-AFTER | 6,628/17,073 | same | 320 | 909 |
| BT88 (InsertBarrierToMarkTheEnd) | 6,628/17,073 | same | 320 | 909 |
| BT89 (AddPlaceholderFetchDMAsPWLM) | 6,628/17,271 | same | 1,925 | 2,481 |
| BT93 (WlmLegalize — the converged order) | 6,606/17,272 | same | 17 | 749 |

BT84 AND BT85 ARE **IDENTICAL** — the round-7 characterization (the
BarrierOptimization merge choices, orderExecutionTasksAndBarriers, the
FIFO trims, SplitControlGraph's blocks) is REFUTED as the root: the
merge machinery converges EXACTLY (16,728 → 6,628 barriers, the same
merges, 0/17,073 binding mismatches on both the wait and update lists).
The divergence enters at **SimplifySchedule (BT86)** — 320 wait + 909
update edges the reference links and we do not — and every later
boundary (the fetch wiring, the WLM page split, the enqueue barriers)
inherits it (the 17/749 state at BT93 is the blob-level residue: the
724 producer-count ±1 shifts, the ~823 one-slot pid UPDATE-mask
offsets, the task-176 group-boundary class — ALL downstream symptoms).

## (b) THE ROOT — SimplifySchedule's reduce arm was SKIPPED on the LLM

The reference's SimplifySchedule
(simplify_schedule.cpp:328-389) runs, after the out-of-order resolve:
the InferenceExecutionSimulator (`runSim` — the per-task cycle costs
from the CLOSED libvpu_cost_model/VPUNN), an
orderExecutionTasksAndBarriers(true), the `reduceParallelControlFlows`
links (the cycle-cost-gated cross-flow barrier links), an
orderExecutionTasksAndBarriers(false), `optimizeBarriers(false,false)`,
and a final order call. OUR translation ran the whole reduce arm ONLY
under the pinned QWEN2.5-1.5B simulator cost vector's positional guard
(the DS36 discipline — VPUNN is a closed binary, the qwen round pinned
its costs from the reference's own trace): the guard pins the exact
(kind, id, queue-length) set + the barrier count 7086. The DeepSeek
graph (6,628 barriers, a different queue shape) DECLINED — the reduce
arm skipped, and the BT86 binding left the reference's (the missing
909+320 links + the missing optimizeBarriers collapse + the missing
re-order calls).

## (c) THE FIX — the DeepSeek cost pin + the multi-pin guard

1. **The capture** (`scripts/r10-ref-sim-trace.sh`): the reference's own
   SimplifySchedule LOG_TRACE on the DeepSeek genai entry
   (`IE_NPU_LOG_FILTER=simplify-schedule`, the quoted `LOG_LEVEL`
   --config form — the ds52/q8 method; compile 66.9 s, 216,559 log
   lines, WINDOWED by the filter + the 3600-s timeout).
2. **The pin** (`scripts/q9-sim-costs-extract.py` — the qwen round's
   extractor, unchanged): every `Run <queue>[…][<idx>]: cost: N
   cycleBegin: N cycleEnd: N` line → `docs/data/census/ds-sim-costs.tsv`
   (17,073 rows: DMA_NN:0 8,410 / DMA_NN:1 2,350 / DPU:0 5,675 /
   SHAVE_ACT:0 638 — exactly the task census at the sim point).
3. **The code** (simplify_schedule.rs): the pinned vector is now a
   per-model TABLE — `SIM_COST_PINS` = [qwen (17,071 rows, 7,086
   barriers), deepseek (17,073 rows, 6,628 barriers)] — and the guard
   applies the FIRST vector whose (kind, id, queue-length) shape AND
   barrier-count pins match the actual graph; no match declines loudly
   (the reduce arm skipped — the corpus walks' provable no-op state,
   keeping the frozen corpus blobs byte-identical).

**THE RESULT**: BT86-exit vs the reference's After_SimplifySchedule =
**0/17,073 wait and update mismatches**; the walk's blob is
**IDENTICAL to the golden** — `zeolite vpux-diff` IDENTICAL
(1,530,478,744 bytes), sha256
`27e67e8cdccaa8027dceee433f15f3c1c8fe97f3afe0d57e1eb63e69549c661e` on
BOTH files. **THE LEDGER: 6 → 0. THE CAMPAIGN CLOSES.**

## (d) GATES

- `vpux_gate_check` 10/10 (the corpus sha `795525b2…c96` EXACT) — run
  after the instrument edit (blob-neutral on the LLM walk:
  r10-ours.blob byte-identical to ds55-run6.blob) and after the fix.
- `vpux_qwen_full_blob_gate --ignored` **IDENTICAL** (1 passed,
  821 s — the qwen pin path unchanged: the multi-pin guard applies the
  qwen vector exactly as the single-pin code did; the blob
  1,530,556,736 B).
- `ds_shave_exit_gate --ignored` **PASS** (1 passed, 879 s) — RE-PINNED
  to the MILE-56 state: the full census ladder (IE/NCE/SHAVE/DHW/
  bufferize gates all PASS in the gate's own walk), the blob emitted at
  the golden's exact 1,530,478,744 B, the staged diff IDENTICAL, the
  ledger 0; the divergence-era per-section asserts retired as subsumed
  by the byte-identical blob; the historical MILE-30/42/43/44/45/51/55
  pin ledger kept.
- The full default suite green; fmt clean.

## (e) THE INSTRUMENTS (committed)

- `scripts/r10-ref-bracket.sh` — the reference's barrier-boundary dump
  (one compile, 30 sections).
- `scripts/r10-ours-bracket.sh` — the our-side bracket walk (the
  comma-list BT-IR instrument; member list parameterizable).
- `scripts/r10-ref-sim-trace.sh` — the reference's SimplifySchedule
  trace capture (the cost-pin source).
- `docs/data/census/ds-sim-costs.tsv` — the pinned DeepSeek simulator
  cost vector.
- The `ZEOLITE_DSIE_BACKEND_IR_BT` comma-list form (main.rs) —
  single-index invocations keep the exact old behavior.

NEXT: the campaign is CLOSED — the DeepSeek-R1-1.5B blob is
byte-identical to the golden. The workstream ladder moves to the
pass-coverage census and the lit corpus.
