# vpux stage33-gqa10 (2026-12-01, branch stage33-gqa10) — THE COS-GATHER BARRIER ROOT BISECTED END-TO-END: the merge is NOT a barrier-pass bug — it bottoms out in the GQA DECOMPOSITION'S OP-EMISSION ORDER (the async-region token deps → FeasibleAllocation's executor linearization → the BO merge inputs); zdec11's WLM pages machinery COMPOSED from the merge (workItem at the EXACT golden size) — 310456 of 311384 B

THE MISSION: (1) the cos-gather barrier graph correction, (2) the
cascade, (3) the const-declare order + LinearScan, (4) THE GATE.

## (a) THE ROOT BISECT — the cos-gather barrier merge, chased to bedrock

**The observation (gqa9's pinned owner).** Our final graph's cos-SW
(`attn.cos_gather.gather_out`, the reference's Gather_467 Convert)
UPDATES the `.memperm_NCWH` barrier — 2 producers — where the
reference keeps it on its OWN Gather_467 barrier (1 producer; the cos
GatherDMA waits it). Our barrier count 30 vs the reference's 31.

**The bisect walk (every step dump-backed, reproducible from this
tree):**

1. **The merge fires in OUR `VPUIP.BarrierOptimization`** (the
   per-tail-pass wiring bisect, `gqa10_wiring_per_tail_pass`): at the
   BO entry the cos-SW still updates its OWN barrier; after BO it
   updates the cos-PermuteDMA's. The exact decision, traced inside
   `merge_barriers`:
   `MERGE A=cosP's barrier (prod {cosP} cons {sinSW}) <- B=cosSW's barrier (prod {cosSW} cons {sinSW, cosGatherDMA})`.
   The gate that lets it through: `canBarProducersControlBarConsumers
   (producersA={cosP}, consumersB∖A={cosGatherDMA})` — all-DMA ✓,
   max(cosP) < min(cosGatherDMA) ✓, no parallel pair ✓. `canBarriersBeMerged`
   is translated 1:1 (cpp:3399-3421 vs barrier_info.rs:3750) — the
   LOGIC is right; the INPUTS differ.

2. **The inputs differ PRE-BO, in two ways** (our wiring at the BO
   entry — `gqa10_wiring_at_bo_entry` — vs the reference's own
   pre-BO dump, freshly generated this session with
   `scripts/vpux-refdump.sh zattn-gqa-rot BarrierOptimization BEFORE`
   → `~/.cache/zeolite/refdump/zattn-gqa-rot.BEFORE.ir`, 56 tasks,
   the same inventory as ours):
   - **the sin-SW's wait set**: the reference's waits
     `(Transpose_517_50, Gather_467_59)` = the SIN-PermuteDMA's
     barrier + the cos-SW's; OURS waits `(cosP's barrier, cosSW's)`.
     CORRECTION OF THE GAQA9 REPORT: the reference's sin SW does NOT
     wait "THREE barriers (%Transpose_517_1, %Gather_467, <anon>)" —
     that was a misparse of MLIR's pretty operand syntax
     (`waits(%a, %b : !T, !T)` = TWO operands and their TWO types;
     there is no anon). The wait-set delta is exactly one edge: ours
     points at the COS permute, the reference's at the SIN permute.
   - **the task order**: the reference's pre-BO order is
     [in-DMA, in-DMA, SW, cosT-DMA, cosP, sinT-DMA, sinP, posids-DMA,
     SW, SW, scatterK-in-DMA, cosSW, sinSW, …]; ours interleaves the
     const DMAs early and permutes the compute tasks.

3. **The wait edges are created by the FEASIBLE-ALLOCATION
   SCHEDULER, not by any barrier pass.** The sin-SW's token deps at
   `ConvertAsyncOpsToTasks` (the ref's own dump at that filter):
   deps `[sinP, cosSW]`. Those edges are added by
   `FeasibleAllocationPass::linearizeScheduledComputeOps`
   (feasible_allocation.cpp:616-631: chain every COMPUTE-executor op
   to the previous same-executor op IN THE SCHEDULED ORDER) +
   `insertScheduleOrderDepsForExecutor`
   (feasible_memory_scheduler_control_edges.cpp:70-120) — both
   TRANSLATED in our feasible_allocation.rs (:401, :472). The edges
   are a pure function of the SCHEDULED ORDER — which is a function
   of the per-executor QUEUES — which are built in IR ORDER.

4. **The IR order at the async-scheduling entry diverges at the GQA
   decomposition.** Fresh refdump
   (`vpux-refdump.sh zattn-gqa-rot WrapIntoAsyncRegions BEFORE`) vs
   our `gqa10_op_order_at_wrap`. The ONNX model is a SINGLE
   `GroupQueryAttention` op — the whole graph is the decomposition's
   emission. The reference's group order:
   ```
   [cosT-permute (GenericReshape, NNDMA, PermuteDMA),
    pastlen      (GenericReshape, NNDMA, NNDMA, SW.Kernel),
    posids       (NNDMA, SubView×4, ConcatView, GenericReshape),
    cosGather    (GenericReshape, GenericReshape, SW.Kernel, GatherDMA),
    sinGather    (same 4),
    rope_q       (Reshape_485, SubView×8, ConcatView),
    NCE-q        (reshape, PermuteCast, NCEClusterTask, PermuteCast),
    sinT-permute (GenericReshape, NNDMA, PermuteDMA),
    rope_k       (SubView×8, ConcatView),
    NCE-k, scatters, mask chain, …]
   ```
   OURS:
   ```
   [pastlen, posids (NNDMA, SubView×6, SW, ConcatView, reshape),
    cosGather (reshape_in, reshape_indices, SW, GatherDMA, reshape_output),
    sinGather (same 5),
    rope_q: table-permute (reshape, NNDMA .memperm, PermuteDMA) + deinterleaved
            + SubView×8 + SW + ConcatView + reshape,
    NCE, rope_k: table-permute + …, NCE, scatters, mask chain, …]
   ```
   THE FOUR DELTAS (the next session's precise work list):
   - **(α) the table-permute chains' POSITIONS**: the reference
     emits the cos/sin cache permutes as STANDALONE groups at graph
     positions 1 and 8 (between rope_q's NCE and rope_k); ours
     inlines each permute directly before its rope concat.
   - **(β)** our extra `reshape_output` GenericReshape after each
     GatherDMA (the reference has none at wrap time).
   - **(γ)** our rope-concat groups carry an SW.Kernel at wrap time;
     the reference's are ConcatView-only.
   - **(δ)** posids SubView count: ours ×6, the reference ×4.

**THE CONCLUSION (the honest re-scope):** the cos-gather barrier
"correction" is not a barrier-allocation/updateIR fix — every barrier
pass between the async regions and the managedBarrier table is
translated 1:1 and behaves correctly on its inputs. The divergence
enters at our `group_query_attention_decomposition` emission order
(and the small inventory deltas β-γ-δ), then cascades:
op order → FeasibleMemoryScheduler queues → linearized compute-op
chains → async token deps → task waits → BO merge decisions →
the barrier count/graph → the task order walk → the WLM pages →
the managedBarrier/workItem/mapped_inference/perf sections → the
band's const-creation order (the fold patterns re-create consts at
their consumers' positions) → root 2's liveness sharing (the
schedule feeds the live ranges). ALL FOUR gqa9 roots are downstream
of (α).

## (b) The cascade state after the master merge (zdec11 composed)

The branch carries the gqa9↔zdec11 reconcile merge (baf2493): our
tasks now carry wlm_page attrs and the full work-item enqueue-op
model runs. THE EVIDENCE IT COMPOSES: **program.workItem is now
960 B = the EXACT golden size** (was 256-vs-960),
`rela.program.workItem.symtab` exists at 144 B (golden size, payload
diff only), and the managedBarrier section's first divergence moved
+16 → +126 (the head entries now match further in). The blob:
**310456 B** (was 309656; the golden 311384 — the remaining delta is
928 B: the dpu.variant section 1344-vs-1568, the band's 32-B
permutation overage, and the barrier-graph cascade).

## (c) THE gqa vpux-diff (the deliverable form, this tree)

```
DIFFER: a=310456 bytes b=311384 bytes, first divergence at file offset Some(352)
  [ 3] MetadataSection                  OK  (96368)
  [ 4] buffer.Constant.0.constant       DIFF a=8960 b=8928  (the declare-order permutation)
  [ 5] shave.text                       OK  (156512)
  [ 7] shave.params                     DIFF a=6320 b=6320   (+1)
  [ 8] program.managedBarrier           DIFF a=720 b=744     (+126)
  [10] task.shave.invocation.0.0        DIFF a=1920 b=1920   (+92)
  [11] task.dpu.invariant.0.0           DIFF a=2112 b=2112   (+69)
  [12] task.dpu.variant.0.0             DIFF a=1344 b=1568   (+30)
  [13] task.dma.0.0                     DIFF a=6272 b=6272   (+248)
  [14] task.dma.0.1                     DIFF a=1568 b=1568   (+64)
  [17] program.workItem                 DIFF a=960 b=960     (+128)  ← EXACT SIZE now
  [20] program.mapped_inference         DIFF a=2432 b=2432   (+816)
  [22] perf.metrics                     DIFF a=320 b=320     (+16)
  [45] rela.task.dma.0.0.symtab         DIFF a=1224 b=1176
  [46] rela.task.dma.0.0.symtab.io.NetworkInput DIFF a=192 b=192
  [47] rela.task.dma.0.1.symtab         DIFF a=240 b=192
  [49] rela.program.workItem.symtab     DIFF a=144 b=144     ← new, exact size
```
The byte-identical set (asserted in `the_gqa_state_pin`):
shave.text/.data/.runtime, task.shave.range.0.0, MetadataSection,
program.metadata.cmx, buffer.CMX_NN.0, io.NetworkInput.6,
rela.shave.params.symtab, rela.task.shave.range.0.0.symtab, the
symtabs, rela.task.dma.0.1.symtab.io.NetworkOutput,
**program.bootstrap**.

## (d) THE COMPILE-PERF GATE — GREEN

median 0.0427 s vs the reference's own 0.089 s = ratio 0.48
(runs 0.0426-0.0428, tight). The zdec6 perf test FLAKES under the
concurrent zdec12 session's load (0.1442 vs the 0.1236 bound) and
PASSES SOLO on this branch — the same load-induced pattern the gqa9
report documented with HEAD-solo evidence.

## (e) The honest state

- **THE GATE is NOT asserted** — 310456 of 311384 B (the delta
  halved from gqa9's 1728 B via the zdec11 composition, but the
  barrier-graph cascade is open). THE GATE is blocked on the
  decomposition op-order root (α) — a real translation-diff job in
  `group_query_attention_decomposition.rs` + the pass stack between
  it and WrapIntoAsyncRegions, NOT a barrier-pass fix. The bisect
  dumps and the exact work list are (a).
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL; 1021 tests green (the zdec6 perf flake is load-induced,
  solo-pass); fmt clean; `zeolite blob` sha256 795525b2…c96
  unchanged; goldens untouched; every cargo invocation through
  scripts/build-sem.sh; the reference dumps live under
  ~/.cache/zeolite/refdump (READ-ONLY protocol, generated with the
  staged developer build).
- New probes landed: `tests/gqa10_dbg.rs` (the BO-entry wiring, the
  barrier inventory, the per-tail-pass wiring bisect) and
  `tests/gqa10_async.rs` (the async-region dep graph, the op order at
  the wrap entry, and `gqa10_op_order_per_stage` — the per-IE-tail-
  stage op-census trace, the mechanical bisect for α: run each stage,
  diff the census/loc list against the reference's dump at the
  matching pipeline position via
  `scripts/vpux-refdump.sh zattn-gqa-rot <pass-regex> BEFORE`).

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853368 B (forms hold) | zdec12's FFN-tail barrier root (concurrent) |
| zattn-gqa-rot | EMITS (310456 of 311384 B; workItem at the exact golden size, bootstrap IDENTICAL) | **(α) the decomposition op order** → β/γ/δ inventory deltas → the BO merge inputs → THE GATE |
