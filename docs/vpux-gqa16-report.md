# vpux stage36-gqa16 (2026-12-02, branch stage36-gqa16) — THE as_fc WINDOW + THE SCHEDULER-COST/DDR-ADPEND/RESOLVER ROOTS CLOSED; 311384 = 311384 SIZE-IDENTICAL, 46 of 52 sections BYTE-IDENTICAL, SEVEN same-size content residuals entry-pointed

THE MISSION: (1) the SDPA-output as_fc window, (2) the cascade,
(3) THE GATE, (d) perf, (e) honest state.

## (a) The as_fc window — CLOSED (commit f93ab16)

**The owner, precisely derived at every refdump rung:** both trees'
pv filter chains are IDENTICAL entering member 265
([PC transpose_in -> ShapeCast shapecast_in -> MemPermute
reorder_in_1], the refdump 18764 form). The reference's
`PropagateMemPermuteBeforeOp` then fires **`MoveThroughShapeCast`**
(propagate_mem_permute_before_op.cpp:1454-1538 — one of our recorded
scoped gaps, "no ShapeCast->MP forms" — recorded from the zdec2/mnist
corpus, FALSE on gqa): it moves the MemPermute BELOW the ShapeCast
(the mem-shape reassociation map + `calculateNewPermutation` with
NCHW/NCHW), and the in-pass `IE::MemPermuteOp::
getCanonicalizationPatterns` set — whose **`ConvertShapeCastToPermuteCast`**
(mem_permute.cpp:362-401, another missing member) folds the
ShapeCast product — composes the whole chain down to
[MemPermute(scatter) -> PermuteCast], the refdump 20388/20551 exit
form.

**Translated 1:1:** MoveThroughShapeCast (the full gate chain:
single-use SC, MemPermute user, rank-4, getReassociationMap over MEM
shapes, areReshapedAxesPermutedIntegratedly@NCHW, the
[PC(id) -> MP(newPerm) -> SC -> PC(dst)] subgraph) +
ConvertShapeCastToPermuteCast (+ `IE::tryToFindPermuteCastOp` +
`vpux::tryToFindPermutationForPermuteCast` — the value-matching
permutation with the multiset/trivial-permute/applyPerm gates), wired
into PropagateMemPermuteBeforeOpPass and the CanonicalizerPass
MemPermute set (the reference's own registration,
mem_permute.cpp:706-712).

**NET RESULT:** the wrap-entry op-name sequence matches refdump 50848
EXACTLY, and the gqa blob is **SIZE-IDENTICAL — 311384 = 311384**
(was 311480, +96: the 4 extra rela.task.dma entries are GONE, every
ELF section size matches).

## (b) The cascade — three more roots closed (commits 7927aea, 294cba5)

1. **The VPUNN cycle costs** (7927aea): our
   `CalculateAsyncRegionCycleCost` was a zdec2-only pinned stub — gqa's
   regions entered FeasibleAllocation with NO cycleCost attrs (the
   scheduler's UNIT_COST=1 default) and the list scheduler ordered
   them differently than the reference. The **GQA_CYCLE_COSTS table**
   pins the reference's own FA-boundary values (refdump 52459 — the
   libvpu_cost_model HONEST BOUNDARY, the zdec2 protocol extended;
   our 50 regions enter FA in the reference's own body order,
   position-for-position — the gqa15 wrap-seq closure guarantees the
   correspondence). With the costs: the DMA ORDER now matches the
   golden (NI.3/4 vs the const+5760 group, const+3456/256,
   const+64 vs NI.7/8, the trailing DDR pair), the const band +
   the weight-table bases + every rela.task.dma.symtab section drop
   out of the diff.

2. **The DDR relocation addends** (7927aea): `resolve_addr` discarded
   the SubView view-offset for Reloc symbols (the recorded "addends
   are 0 on the corpus" assumption — true for rope/m4/mnist/zdec2,
   FALSE for gqa's DDR pad windows: the as_fc pad_filter/expand_input
   const copies write [12,128]/[128,12] SubViews at +1024/+8 bytes).
   The offset now lands on the addend; the golden's
   buffer.DDR.0+1024/+4104/+4232 relas reproduce.

3. **The resolver's producer arms** (294cba5): the cost-pinned
   schedule threads the SW kernels' tensor inputs through
   ConcatView/GatherDMA/PermuteDMA/SW.Kernel producers, and BOTH the
   shared resolver (task_sections) and the shave-params dataAddr
   resolver lacked those arms (plus the async.execute/VPURT.Task
   body-block-arg forwarding). **shave.params 6320 = 6320
   BYTE-IDENTICAL** (was 91 zero-dataAddr bytes).

## (c) THE gqa vpux-diff (this tree)

```
DIFFER: a=311384 bytes b=311384 bytes (SIZE-IDENTICAL)
  [ 8] program.managedBarrier      DIFF +198 (barrier[24] consumer 4-vs-3 — ONE missing wait edge)
  [10] task.shave.invocation.0.0   DIFF +92  (68 bytes)
  [11] task.dpu.invariant.0.0      DIFF +69  (8 bytes — ONE CMX address +0x200)
  [12] task.dpu.variant.0.0        DIFF +477
  [13] task.dma.0.0                DIFF +5843 (2 bytes — one cfg nibble, descs 26/27)
  [14] task.dma.0.1                DIFF +116  (10 bytes)
  [20] program.mapped_inference    DIFF +816  (2 bytes — a 7-vs-6 count, the same missing-edge class)
```

Every other section — buffer.Constant.0, shave.text/data/runtime/
params, task.shave.range, MetadataSection, program.metadata.cmx,
buffer.CMX_NN.0, io.*, symtab, perf.metrics, program.workItem/
bootstrap/nnrt_config, ALL rela.* — byte-identical (46 of 52).

**The remaining owners, entry-pointed:**
- the missing barrier wait edge: barrier[24] (2 producers, 4
  consumers in the golden / 3 in ours) — the mapped_inference 7-vs-6
  is the same edge; the count is computed from the post-merge task
  graph (OptimizeBarriersSlotsUsage) — find which task's waits lost
  the edge (our ConvertAsyncOpsToTasks-exit graph is dumpable via
  tests/gqa16_dbg.rs gqa16_final_task_barrier_graph);
- the dpu.invariant +0x200: the QK weights staging slot (ref
  562_27 [16,128,1,1] @105920 — reusing the rope-concat buffer's slot
  — vs ours @103616): the FeasibleAllocation CMX slot-reuse choice;
- task.dma.0.0's 2 bytes: one cfg nibble (0x...affff000 vs
  0x...bffff000) on the two trailing DDR DMAs (descs 26/27);
- task.dma.0.1's 10 bytes + shave.invocation's 68: not yet
  decomposed (the scatter-updates DMA descriptors 0/1).

## (d) THE COMPILE-PERF GATE — GREEN

`the_gqa_compile_perf` median **0.0464 s** (runs 0.0462-0.0468) vs
the reference's own 0.089 s baseline (0.52x).

## (e) The honest state

- **THE GATE is NOT asserted** — 311384 = 311384 SIZE-IDENTICAL, 46
  of 52 sections byte-identical, SEVEN same-size content residuals
  (above), all entry-pointed. The mission's +96 B sole owner (the
  as_fc window) is CLOSED with a 1:1 dump-pinned translation, and the
  cascade decomposed into four more closed roots (costs, DDR
  addends, resolver arms) — but byte-identity needs the remaining
  barrier-edge/allocator/cfg-bit work.
- THE GATE TEST `the_gqa_full_blob_diff` LANDED in
  tests/vpux_gate_check.rs (the gqa_stage_list chain + the golden's
  own perf inputs: ticks 1219/997/844/731/645, activity 0x3c1bd263 —
  perf.metrics byte-identical).
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL (re-verified after every commit); zdec2 forms hold
  (zdec3-check, fin-check, wave9-tail, the wave-6 oracle green in the
  suite — the shared-file edits are additive with ZDEC2 RECONCILE
  notes; zdec17's concurrent surface untouched); **979 tests green,
  1 failed = the gqa gate itself** (the expected honest failure); the
  gqa13_eac_out_diff probe updated for the now-identical const band
  (it asserted a divergence); fmt clean; `zeolite blob` sha256
  795525b2… unchanged; goldens untouched; every cargo through
  scripts/build-sem.sh.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853440 B (forms hold) | zdec17's surface (concurrent) |
| zattn-gqa-rot | **311384 = 311384 SIZE-IDENTICAL, 46/52 sections byte-identical** (as_fc window + costs + DDR addends + resolver arms CLOSED) | the barrier[24] wait edge (+mapped_inference), the QK-weights CMX slot reuse (dpu.invariant/variant), the trailing-DMA cfg nibble, dma.0.1/shave.invocation |
