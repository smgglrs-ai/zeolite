# vpux stage30-gqa4 (2026-12-01, branch stage30-gqa4) — THE SIMULATION BLOCK DIAGNOSED AND CROSSED: WlmLegalizeSplitGraphToPages landed (the missing owner), two real bugs fixed, the ELTWISE DPU serializer landed — gqa-rot's blob EMITS END-TO-END for the first time (172648 B) and the compile-perf gate PASSES at 0.388

THE MISSION: close gqa-rot's final owner to BYTE-IDENTICAL — (1)
diagnose the AssignPhysicalBarriers simulation block, (2) fix/translate
the owner, (3) walk to the emission, (4) THE GATE
(`the_gqa_full_blob_diff` → IDENTICAL, 311384 B) + compile perf.

## (a) The diagnosis — the deadlock mechanism, proven

The gqa-3 stop ("Barrier simulation (with WLM page) failed: blocked at
DMA [12,0]; DPU 0/6; ACT 8/16; BAR 27/39") reproduced offline: the
gqa4 debug harness (tests/gqa4_dbg.rs) dumps the machine-readable
simulation graph at the WlmSplitGraphToPages and
AssignPhysicalBarriers entries, and the Python replay of the simulator
reproduced the exact block and its chain:

- our graph entering the assignment: 39 barriers over 5 WLM pages
  (8/8/8/8/7 — the same page SIZE the reference cuts), 56 tasks
  (6 DPU: 3×MAXPOOL, 2×CONV, 1×ELTWISE; 16 ACT; 34 DMA);
- **the blocking edge**: the q-maxpool DPU task (IR position 18, a
  page-1 task) UPDATES the page-3 `.to_maxpool` barrier — a
  dependency spanning TWO page boundaries;
- **the mechanism**: pages 1 and 3 share the odd pid half (8-15) — the
  far barrier sits BEHIND page-1 barriers in pid 11's reuse queue, and
  consuming those page-1 barriers requires the blocked task itself:
  the WLM pid-reuse simulation deadlocks BY CONSTRUCTION on any
  dependency that goes beyond a neighbor page;
- **the reference's own answer** (the live refdumps
  `gqa-split-entry/legalize-entry/apb-entry.ir`, this session):
  the reference enters the split with 31 barriers/59 tasks/4 pages and
  enters the assignment with NO cross-page dependency beyond +1 —
  because it runs `VPURT.WlmLegalizeSplitGraphToPages` between the
  split and the assignment. Our tail recorded that pass as a GAP
  ("provably no-op on the m4 single-page form; the rewrite body is the
  multi-page queue") — gqa is that queue's first corpus carrier.
  **THE MISSING PIECE.**

## (b) What landed (5 commits)

1. **The harness** (commit 1): tests/gqa4_dbg.rs + the gqa-rot stage
   list extracted verbatim into tests/gqa_stage_list.rs (shared with
   gqa3_dbg via include!).
2. **WlmLegalizeSplitGraphToPages** (commit 2, the owner): 1:1 of
   wlm_legalize_split_graph_to_pages.cpp:52-127 + the
   BarrierPagesSplitHandler legalization subset (citations in the
   module doc): areNoDepsGoingBeyondNeighborPage →
   legalizeLongDependenciesForBarrierPagesSplit
   (legalizeWaitBarrierDependency :791-958 /
   legalizeUpdateBarrierDependency :960-1062 — the long edges re-route
   through the page-boundary tasks, NO new barriers),
   ensureBarrierHasProducer, cleanupRedundantBarriers, the
   getLastTasksOnFifoPerPageWithNoUpdBar family (:2497-2690), the
   boundary-task dependency family (:1167-1263), the verify family,
   and the driver's handler re-initialization dance. Wired into the
   tail replacing the gap entry (m4 single-page: no-op by
   construction, byte gate re-verified).
3. **Two real bugs** (commit 3): (1) WlmSplitGraphToPages DROPPED the
   SHV re-wiring arm's mutations — no orderExecutionTasksAndBarriers
   after the arm (and no boundary enforcement before it, :236-243);
   (2) the BarrierSimulator panicked on a free pid with no queue entry
   where the reference's DenseMap operator[] default-creates an empty
   entry.
4. **The ELTWISE DPU serializer** (commit 4): the walk's next stop was
   INSIDE the serializer — `nce_task_type 4` (NCETaskType::ELTWISE,
   the decomposed SDPA's mask Add; the mission's "the serializer
   machinery is all landed" was true only for the CONV/MAXPOOL
   corpus). The register model is the hardware-proven K-split-combine
   eltwise (workload_dpu_mm), generalized to the NCEEltwise task's
   shapes; ONE pinning fix (the ppe_scale_lclamp no-clamp 0x80000000).
   **PINNED**: the eltwise inv/variant words differ from the golden
   ONLY in (1) the CMX address words, (2) nvar_tag (task order), (3)
   the barrier mask words — the two recorded roots; ZERO eltwise-class
   register divergences.
5. **The compile-perf gate** (commit 5): 34.6 ms median (7 runs) vs
   the reference's own 89 ms = **0.388, the one-sided ≤ 1.2 gate
   PASSES** (rope 0.36 / m4 0.35 / mnist 0.35 precedent).

## (c) THE gqa vpux-diff output (the first ever)

The blob emits: **172648 B vs the golden's 311384 B** (the full
rendered report: /tmp/opencode/gqa_diff.txt, 52 sections). The honest
decomposition of the remaining owners:

| owner | evidence |
|---|---|
| **shave.text (ShaveCodeGen)** | 29648 vs 156512 B — the kernel texts (the largest single delta; the recorded gap) |
| **the CMX allocation** (the FeasibleMemoryScheduler's liveness reuse — the mnist4 root #1) | every address-class word (tensor_start/act_offsets/odu_ac_base/invar_ptr/weight_start), the KG pointers, the shave.params dataAddrs |
| **the task order + barrier graph** (the mnist4 root #2 + the boundary forms) | ours 56 tasks vs the reference's 59 (DPU order [MP,MP,MP,C,E,C] vs [MP,MP,C,E,MP,C]); 39 barriers vs 31; managedBarrier 888 vs 744 B; shave.range 16 vs 20; dma.0.1 +1 task |
| **the boundary forms** (the gqa-3 table) | the mm2conv value-chain factoring + the seqlens Broadcast/RS family — upstream of the task/barrier counts |
| **the DefaultHW prefix's loud gaps** | the recorded Concat/VF family (9 members) |

## (d) The honest state

- **THE GATE is NOT asserted** — the blob is 172648 B, not the
  golden's 311384 B, and the diff is the owner table above. The walk
  to the emission is DONE (every tail member through
  FindWlmEnqueueBarrierWithPages runs; the emission completes); the
  remaining work is the owner table, dominated by ShaveCodeGen and the
  two mnist4-carried roots.
- rope + m4 FULL-BLOB BYTE GATES GREEN through all five commits
  (re-verified after each), all 967 tests green, fmt clean, `zeolite
  blob` sha256 795525b2…c96 unchanged, goldens untouched (READ-ONLY).
- The reference dumps (gqa-split-entry / gqa-legalize-entry /
  gqa-apb-entry .ir) are preserved under ~/.cache/zeolite/refdump/ —
  the legalization's own input/output ground truth for the next
  session.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) — unchanged | — (done) |
| zattn-m4 | IDENTICAL (32528 B) — unchanged | — (done) |
| zattn-gqa-rot | EMITS (172648 B vs 311384) — the simulation crossed, the eltwise pinned | the owner table in (c): ShaveCodeGen (shave.text), the CMX allocation, the task-order/boundary forms |
