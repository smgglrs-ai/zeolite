# vpux stage37-gqa17 (2026-12-02, branch stage37-gqa17) — **THE GATE: the gqa-rot blob is BYTE-IDENTICAL (311384 = 311384, all 52 sections) — the test flips green**

THE MISSION: (1) close the seven residuals, (2) THE GATE, (+ perf,
honest state).

## (a) Per-residual closure — six roots, each dump-pinned

The session opened at the gqa16 exit state (311384 = 311384
size-identical, 46/52 sections byte-identical, the gate test landed
and honestly failing). task.dma.0.0 had already closed at the merged
HEAD (the zdec17 reconcile); the live set was SIX sections.

1. **program.mapped_inference (the "7-vs-6 count")** — NOT the
   missing-edge class the gqa16 report guessed: the DPU VARIANT list
   count at +0x310 must be the FLAT FIFO variant count (one per
   DPUTask workload — CorrectNCEWorkloads' channel split gives the
   third .to_maxpool TWO), not the NCE-task count the invariant list
   carries. compose_mapped_inference moved after emit_dpu_tasks and
   takes dpu_variants.len()/224.

2. **task.dma.0.1's 10 bytes — two owners.** (i) The FOURTH
   transaction dim: the scatter-updates DMAs' 4-D dst patterns carry
   dim/stride words in the dims_3_5/strides_3_5 region (+128/+132
   dims, +144/+148 strides, the same minus-one encoding — the golden:
   dst [w=2, 2@128, 64@2, 4@256] -> dims_3_5[+132]=3,
   strides_3_5[+148]=0x100). DmaTaskFields gained the four words
   (config[3] = the pattern's fourth-from-inner dim, stride = the
   third-from-inner); the zdec17 "dims 3-5 corpus-never-hits cap" note
   retired. (ii) The ord bit on the pad_filter NNDMA (desc 2): the
   DMA-out-of-order overlap check now resolves the input window
   WHATEVER the memory (CMX Direct windows join the DDR relocs, both
   in_win and out_win) — the golden keeps that DMA IN-ORDER because
   its CMX window [0x40218900,+1024) overlaps the memperm PermuteDMA's
   output [0x40218c40,+1024) two tasks back on the channel-1 queue.
   The zdec17 direct-DeclareBuffer gate dropped with a ZDEC2
   RECONCILE note (subsumed by the resolved-window check; the zdec2
   pv-table loads stay OOO under the walk — the full suite holds).

3. **program.managedBarrier (the "barrier[24] consumer 4-vs-3",
   honestly entry-8 pid-15)** — the enqueue-barrier LEGALIZATION:
   FindWlmEnqueueBarrierWithPages's getAndLegalizeEnqueueBarrierData
   (barrier_pages_split.cpp:3502-3510) addConsumes
   firstBarrierInPage[N-2] onto page N-2's boundary tasks. On gqa
   page-3's enqueue barrier is page-1's FIRST barrier (pid 15) and
   BOTH vert tiles are page-1 boundary tasks (their update barrier is
   on page 2), so both wait on pid 15. OUR translation had the
   legalization but its boundary set collapsed every SHV task onto
   ONE queue: BarrierInfo::get_task_queue_type returns UNKNOWN for SW
   tasks (the map holds only DMA/DPU when fifo-per-shave-engine is
   off), so getTaskQueueTypeWithExplicitFifo's per-task fake-id arm
   never fired; the reference's HANDLER getTaskQueueType (:344-353)
   FALLS BACK to the direct per-op computation when the map does not
   cover the kind — the fallback is now translated and verttile_0
   gains the pid-15 wait (refdump-pinned: BEFORE
   ConvertVPUIP2VPUMI40XX both tiles waits(%ScatterUpdate_540,
   %Gather_468)).

4. **task.shave.invocation (the 68 bytes) — the next_aki_wl_addr
   form.** The reference links an invocation to the next op WITHIN 2
   whose taskLink points back at it (kernel_invocation_rewriter.cpp
   findNextInvocationSymRef) — the WLM's two round-robin fifo chains
   per SHV enqueue RUN (dump-pinned: run [inv0..inv10] chains
   0->2->4->6->8->10 and 1->3->5->7->9, run [inv11..inv17] chains
   11->13->15->17 and 12->14->16, run [inv18,19] all tails). The word
   = the target's resolved invocation-slot LOCATION address (the
   R_VPU_32_BIT_OR_B21_B26_UNSET relocation on the taskLocation
   symbol — 0x40211280+96*target on gqa; our TaskLocations already
   modeled the slots — the golden's own workItem SHV pointers are the
   chain HEADS' slots and were already byte-identical). The emitter
   computes the enqueue runs (the build_work_items grouping) and
   writes the +2-position member's location; 0 at the tails.

5. **task.dpu.variant — the chain + the odu bit.** (i) The
   next_sram_job chain groups by the DPU ENQUEUE RUNS (the maximal
   same-enqueueBarrier groups on the DPU queue — the golden gqa's
   runs [NCE0,NCE1]/[NCE2]/[NCE3,NCE4,NCE5] chain v0->v1, TERMINATE
   v2, chain v3->v4->v5->v6), NOT by WLM page — the zdec2
   page-boundary form was the enqueue-run boundary THERE, a
   coincidence of that graph. (ii) workload_odu_auto_upd (dpu_cfg bit
   8) = isLastVariant (VPUIPDPU dpu_variant_rewriter.cpp:69:
   variantCount > 1 && the group's last — the split pair's second).
   DpuTaskCfg gained the field; the standalone oracle-pinned emitters
   carry false (byte-neutral, the zeolite blob sha re-verified).

6. **task.dpu.invariant (the act_offset +0x200) + the last 2 bytes of
   the whole blob.** (i) nce_operand_addr's SW.Kernel arm took
   operands.LAST() regardless of which RESULT the walk arrived
   through — the chunked rope kernel's ConcatView piece is result 0
   (the +0 output chunk) but the arm picked the SECOND chunk's +512
   SubView, putting the maxpool invariants' input window 0x200 high.
   The arm is now result-index-aware (result i ->
   operands[n_ops-n_res+i], the split resolve_addr/resolve_addr_raw
   have carried since zdec17). (ii) With every section identical, the
   last diff bytes were the buffer.DDR.0 section header's sh_size:
   ours 0, the golden 8320 = the DDR STATIC-ALLOCATION EXTENT (max
   offset+size over the StaticAlloc DDR windows — gqa's as_fc pad
   windows 0..8320; the rope/m4/mnist corpora have no DDR static
   allocs and keep 0). blob.rs computes the extent.

## (b) THE gqa vpux-diff — IDENTICAL

```
IDENTICAL (311384 bytes)
```

`the_gqa_full_blob_diff` **passes** — all 52 sections, the whole ELF.

## (c) Perf

`the_gqa_compile_perf` (tests/gqa7_dbg.rs, the m4/rope protocol):
runs 0.0479-0.0482, **median 0.0481 s** vs the reference's own 0.089 s
baseline (0.54x — the 0.46-0.52x precedent band; the enqueue-run /
chain computations added ~1.5 ms over gqa16's 0.0464).

## (d) The honest state

- **THE GATE IS GREEN**: rope (66224) + m4 (32528) + mnist (86000) +
  **gqa-rot (311384) ALL FOUR full-blob byte gates IDENTICAL** —
  re-verified after every commit and post-fmt.
- The full suite **1072 tests green, 0 failed** (the zdec2 forms hold
  under the OOO-window widening and the enqueue-legalization fallback
  — both shared-surface changes carry ZDEC2 RECONCILE/GQA17 notes;
  zdec18's concurrent surface untouched; src/main.rs, ov_model.rs,
  workload_*.rs untouched).
- fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens read-only; every cargo through
  scripts/build-sem.sh.
- **The derivation surface**: the reference compiler was driven
  DIRECTLY (scripts/vpux-refdump.sh zattn-gqa-rot — ConvertVPUIP2VPUMI
  40XX BEFORE/AFTER, the WlmSplit..OptimizeBarriersSlotsUsage..
  FindWlmEnqueueBarrierWithPages AFTER bisect that localized the wait
  edge, the ConvertVPUMI40XX2VPUASM BEFORE dump that pinned the
  taskLink chains and the maxpool-input alias slot). The probe blob
  matches the golden in every real section (only the build-identity
  compiler.hash differs) — the refdump protocol is the standard
  instrument for the remaining corpus entries.
- **The board**:

| entry | blob gate |
|---|---|
| zattn-rope | IDENTICAL (66224 B) |
| zattn-m4 | IDENTICAL (32528 B) |
| mnist-12 | IDENTICAL (86000 B) |
| **zattn-gqa-rot** | **IDENTICAL (311384 B) — THE GATE** |
| zdec2 | 853440 B (forms hold; zdec17/18's surface — the same
  enqueue-legalization/chain/invocation classes landed here apply:
  the enqueue-barrier fallback, the enqueue-run chains, and the
  result-index-aware resolver are the shared roots) |
