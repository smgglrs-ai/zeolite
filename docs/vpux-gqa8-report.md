# vpux stage32-gqa8 (2026-12-01, branch stage32-gqa8) — the zdec9-merge regression CLOSED + ROOT 1's inventory driven to the reference's EXACT 26-NNDMA census + root 3's const-cast fix — gqa-rot at 309720 of 311384 B with the task inventory matching the pinned 50-op schedule class-for-class

THE MISSION: (0) fold in the zdec9 merge (the tiling-module
reconciliation), (1) close root 1 (task order/count), (2) root 2
(allocation), (3) root 3 (const band), (4) THE GATE.

(0) CLOSED. (1) the COUNT half closed (the inventory census); the
ORDER half (the scheduler's round-by-round walk) remains. (2) open.
(3) the first item closed (the Greater const's materialization); the
band order + slot census remain. (4) NOT asserted.

## (a) THE ZDEC9-MERGE REGRESSION CLOSED (commit 1)

The zdec9 merge swapped the DefaultHW :66 tiling slot to zdec8's
`tile_act_shave_kernel_task` (the superset with the RoPE
back-inference arm zdec2 needs) — and gqa's `task.shave.range.0.0`
regressed (19 SW tasks vs the golden's 20). ROOT: the superset
module's `kernel_entry_name` read `VPU.kernel_entry` ONLY, while the
reference's `getSwKernelEntryNameOpt` (sw_utils.cpp:436-455) prefers
**`VPU.kernel_name`** (the LAYER name) with kernel_entry the
backward-compat fallback (:447-450). On gqa's mask-aware softmax the
two differ (kernel_name "softmax" vs kernel_entry
"softmax_inner_mask_aware"): the tiling gates keyed on the entry
string and never fired. Fixed 1:1 — the same resolver rule
`update_sw_kernel_params` and gqa6's `tile_act_shave_kernel::
kernel_name_of` already carried. Both entries now hold: gqa's
task.shave.range BYTE-IDENTICAL (20 SW tasks), zdec2's 21-task form
(853368). The superset module is the ONE unified pass.

## (b) ROOT 1 — the task-graph COUNT half CLOSED (commits 2-3)

The gqa7 report attributed the +3 NNDMA and the missing DDR buffers
to the spilling surface. THE PINNED TRUTH (the AFTER-IR + trace
walk): no spilling fires on gqa at all ("No data ops spilling
identified") — the divergence is **AdjustMemorySpaceForSHVOps'
corpus-scoped op list**. The reference's SoftwareLayerOpModel attach
list (dialect/VPUIP/IR/ops.cpp:795-905) carries `VPU.ScatterUpdate`,
`VPU.Greater`, and `VPU.Select`; our list carried none of them. Each
missing member cascades:

- **ScatterUpdate** (commit 2): with the arm, the two KV-cache
  scatters' operands move to CMX exactly as the pinned schedule shows
  (ops 5/6/7 = scatter_out input-{0,2}-CMX, 3136 B all-fit). Without
  it the kernel inputs stayed block-arg-rooted and
  AddCopyBetweenSWKernelsAndNetworkIO inserted the THREE
  `as_reshapeddr_copy` DDR→DDR NNDMAs the golden does NOT carry. The
  qk pad_filter chain also lands in the reference's form (expand_copy
  DDR→DDR, pad_filter CMX→DDR, the expanded alloc @DDR —
  ConcatViewWithCopy's isLegalConcatViewPattern declines on the
  CMX→DDR main copy exactly as the reference's own trace records).
- **Greater + Select** (commit 3): the Greater's const input reads
  through the golden's op-10-class input-0-CMX DMA, the Select's two
  f16 consts through the op-11/12-class input-1/2-CMX DMAs, and the
  converted_to_f16 DDR round trips fold away (with the operands in
  CMX the chains match the reference's CopyOpSequence fold forms).

**The task inventory is now the reference's EXACT census: 26 NNDMA +
20 SW + 6 NCE + 2 Permute + 2 Gather + 2 Fetch + 1 Sync = 59 tasks**
(was 29 NNDMA / 62). The 26-name census matches the pinned 50-op
schedule class-for-class (the full mapping in the commit message).
`rela.task.dma.0.1.symtab.io.NetworkOutput` became byte-identical.

The ORDER half of root 1 remains: task.dma content (order), the
managedBarrier graph (720 vs 744), dpu.variant (1344 vs 1568),
workItem (256 vs 960), bootstrap, mapped_inference, perf — the
scheduler's round-by-round walk against the trace (the mnist5
method at gqa scale), NOW over a graph whose op census is correct.

## (c) ROOT 3 — the folded int→float const cast (commit 4)

The golden's Greater band slot @0xc0 = 8 B of f16 [0,1,2,3] (00 00 00
3c 00 40 00 42). Ours declared the const F16-typed but carried the
32-B **i64 payload unconverted** — `create_or_fold_convert`'s
storage_elem marker covered only float→float narrowing, so the
int→float fold (CastElemTypeAttr = Content::moveBuffer,
cast_elem_type.cpp:34-38 — bytes stay the source storage, readers
convert via getValues<T>) lost the conversion. Fixed: the marker now
covers integer→float casts + `materialize_elem_bytes`' (I64, F16)
arm. The const materializes as the golden's own 8 B.

The band SECTION still differs (8898 vs 8928): the remaining owners
are the band ORDER (ours = DMA-task order; the reference =
const.Declare IR order — and the declare order itself diverges: the
reference's Select pair first vs our -3 first, downstream of the IE
decomposition's const-creation order) + the slot census/padding.

## (d) ROOT 2 — unchanged state, closer baseline

The slot map moved (the scatter/CMX changes reshaped it): several
addresses now MATCH the reference's 42-buffer table (98304, 98368,
98880, 99392, 100416, 101440, 102464, 104640...), but the
liveness-reuse addresses and the scatter buffer set remain unbuilt —
the LinearScan best-fit-over-gaps reuse is still the recorded next
increment (ground truth: /tmp/opencode/gqa7/feasible-AFTER.ir).

## (e) THE COMPILE-PERF GATE — GREEN at 0.11x

runs [0.00986..0.01007], **median 0.0100 s vs the reference's own
0.089 s = ratio 0.11** (the zdec9 canonicalizer odometer fixes are
in the merge; we are ~9x faster than the reference).

## (f) The honest state

- **THE GATE is NOT asserted** — 309720 B vs 311384 B. the_gqa_state_pin
  (non-strict) green: the byte-identical set (shave.text/.data/.runtime,
  task.shave.range + relas, MetadataSection, metadata.cmx, the CMX
  workspace, io.NetworkInput.6, rela.shave.params, the symtabs, +
  rela.task.dma.0.1.symtab.io.NetworkOutput) + the exact-size set
  (shave.params 6320, invocation 1920, task.dma.0.1 1568).
- The remaining diff census (16 sections): the scheduler ORDER class
  (dma.0.0/0.1 content, managedBarrier, invocation, dpu.variant,
  workItem, bootstrap, mapped_inference, perf, 5 relas) + root 2
  (shave.params dataAddrs, dpu.invariant) + root 3 (the band order).
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL after every commit; zdec2's 21-task form holds (853368);
  1008 tests green; fmt clean; goldens untouched; every cargo
  invocation through scripts/build-sem.sh.
- The next session's entry points, dependency-ordered:
  1. ROOT 1's order half: the round-by-round scheduler walk against
     trace.log (the graph census is now correct — the walk is
     meaningful for the first time).
  2. ROOT 3's order half: the const.Declare creation order in the IE
     decomposition (the Select pair vs the -3), then the band
     assembly in declare order.
  3. ROOT 2: the LinearScan liveness best-fit reuse (the 42-buffer
     table is the pinned target).
  4. Then THE GATE: flip the_gqa_state_pin to the asserting
     the_gqa_full_blob_diff.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 853368 B (21-task form holds post-merge) | the zdec9 session's OptimizeDMACopies root |
| zattn-gqa-rot | EMITS (309720 of 311384 B; the byte-identical set + the EXACT 26-NNDMA/59-task inventory census) | ROOT 1 order → ROOT 3 order → ROOT 2 → THE GATE |
