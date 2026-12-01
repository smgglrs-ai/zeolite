# vpux stage33-zdec11 (2026-12-01, branch stage33-zdec11) — THE WLM ENQUEUE MACHINERY TRANSLATED (the multi-page FindWlmEnqueueBarrierWithPages + the work-item enqueue-op model + AddBootstrapBarriers); the remainder RE-PINNED to the FFN-tail barrier topology

THE MISSION: the WLM page-split at zdec2's 23-task scale — the
enqueue machinery the zdec10 report named as the primary entry
point. It is translated (both halves: the enqueue-BARRIER assignment
and the work-item serialization), and the zdec2 blob moves
852056 → **853376** (golden 852248; developer-reachable 852184). The
workItem section reaches 24 of the golden's 25 entries with the
first EIGHT byte-identical; bootstrap and rela.workItem land at the
golden's EXACT sizes. The remainder is now ONE dump-proven root: the
FFN-tail barrier topology (a BarrierOptimization/async-graph shape
divergence, NOT WLM machinery).

## (a) THE MULTI-PAGE ENQUEUE-BARRIER ASSIGNMENT (commit 1)

`find_wlm_enqueue_barrier_with_pages.rs` was the single-page corpus
scope (every non-DMA task at the start barrier, every DMA at
bootstrap). It now carries the FULL reference algorithm —
`getAndLegalizeEnqueueBarrierData` (barrier_pages_split.cpp:3479-3563)
over `initializeForEnqueue`/`initializePageSplitData` (:96-110,
:202-221) and the boundary-task census
(`initializeBoundaryTasksData` :500-557 +
`updateBoundaryTasksDataForTask` :374-410 +
`getLastBoundaryTasksForPage` :599-615, with
`getTaskQueueTypeWithExplicitFifo`'s fake per-task SHV ids :358-372):

- per-page enqueue barriers: the FIRST barrier of page N-2 (page 2's
  bumped past the start barrier, :3490-3500) — on zdec2:
  `[1, 8, 16, 23, 31]` (the reference's own `[1, 8, 15, 23, 31]`;
  the one-off at index 2 is the missing-barrier root, see (e));
- the boundary-task consumer LEGALIZATION (:3502-3510): page N-2's
  last boundary tasks become CONSUMERS of the page's enqueue barrier
  — real wait operands, materialized by `update_ir` (the extra
  barrier-mask words the final DMA descriptors carry);
- the per-task rules: page0/page1-non-boundary → start barrier
  (non-DMA) or bootstrap (DMA); pageN boundary → page N-1's enqueue
  barrier; pageN non-boundary → page N-2's; the prev-queue
  monotonic rule (:3546-3557).

PROBED against the tree-r6 8_23 oracle (the reference's own
per-task `enqueueBarrier` attrs, extracted from the dump):
softmax_0 (page-1 boundary) → 1 ✓, rope_q_1 (p3 non-boundary) → 8 ✓,
logits → 31 ✓, rope_k_0 (p1 non-boundary) → 0 ✓ — the assignment
matches everywhere except the page-3-boundary/page-4 class
(rope_k_1, softmax_1: 16 vs the reference's 15), which is exactly
the missing-barrier shift.

## (b) THE WORK-ITEM ENQUEUE-OP MODEL (commit 2)

`elf_out/work_items.rs` (NEW) — the composed semantics of the
reference's VPUMI40XX enqueue chain as it behaves on PWLM_V0_1
(the wave-11 per-HW-queue form was the m4/mnist-degenerate special
case):

- **AddEnqueueOps** (add_enqueue_ops.cpp): per-queue maximal
  same-enqueue-barrier runs (barrier-less tasks extend the current
  run, :300-322); the `EnqueueOpGroupsGraph` order (:351-573 — nodes
  = barrier groups, edges per HW queue by last-task order, Kahn
  smallest-barrier-first; within a group the EnqueTypeComparator
  :358-371 orders DPU → SHV → DMA);
- **AddBootstrapWorkItems** (:78-111): one bootstrap work item per
  queue whose HEAD is uncovered — placed at the front (DMA-only on
  the corpora: every non-DMA page-0 task enqueues at start);
- **LinkEnqueueTargets** (:132-195) + **UnrollEnqueueOps** (:40-76),
  composed per run: DMA/DPU runs → ONE work item (the linked chain
  head); SHV runs → the first min(2, len) tasks (the two
  round-robin chain heads; a 2-run unrolls to both).

The emitters rewired onto it:
- `task_sections.rs`: the workItem section + relas (the DMA head's
  spec offset per list via `DmaListSection.head_spec_pos`; the
  DPU/SHV `wi_desc_ptr` = the head's variant/invocation location);
  mapped_inference's work_items/bootstrap counts from the census;
- `wlm_sections.rs`: managedBarrier's `work_item_idx`/
  `enqueue_count` (the first WI at the barrier + the final per-task
  census — the golden's `[2/3, 5/4, 9/5, 14/5, 19/4, 23/2]`), and
  THE BOOTSTRAP SECTION = AddBootstrapBarriers 1:1 (:35-67): the
  first sixteen DISTINCT pids in ConfigureBarrier IR order, the
  words = the barriers' VIRTUAL INDICES, the count capped at
  numAvailableBarriers — the zdec2 golden `[0..14, 23]` (pid 15
  first occurs at vidx 23). The wave-11 sorted-all-pids form was a
  small-corpus coincidence of the same function.

## (c) THE zdec2 vpux-diff (the deliverable, at HEAD)

```
DIFFER: a=853376 bytes b=852248 bytes, first divergence at +353
  BYTE-IDENTICAL: MetadataSection, .strtab, .symstrtab, shave.text
    (73184), shave.data, shave.runtime, meta.PlatformInfo, both
    notes, info.compiler.hash, compatibility_string, ALL io
    sections, program.metadata.cmx, buffer.DDR.0, buffer.CMX_NN.0,
    all three symtabs, task.shave.range.0.0 + its relas,
    rela.task.shave.invocation.0.0.symtab,
    rela.task.dma.0.1.symtab.io.NetworkOutput,
    rela.program.mapped_inference.symtab, program.nnrt_config
  EXACT SIZE (landed this session):
    [18] program.bootstrap    64 = 64   (was 192)
    [43] rela.program.workItem.symtab 216 = 216 (was 48)
  EXACT SIZE (content diff = the barrier root):
    [ 7] shave.params, [10] shave.invocation, [11] dpu.invariant,
    [12] dpu.variant, [14] dma.0.1, [20] mapped_inference,
    [22] perf.metrics
  DIFF (count):
    [ 4] buffer.Constant   a=678912 b=677888  (+1024, the band ORDER)
    [ 8] managedBarrier    a=1152  b=1176   (48 vs 49 — the root)
    [13] dma.0.0           a=8512  b=8512   (content at +1169 — the
         legalized barrier masks + the shifted pids)
    [17] workItem          a=1536  b=1600   (24 vs 25 entries)
    [39] rela.task.dma.0.0.symtab a=1848 b=1752
    [41] rela.task.dma.0.1.symtab a=336  b=264  (the link chains)
```

THE WORK-ITEM CENSUS (ours vs golden): entries 0-7 BYTE-IDENTICAL
([bootDMA0, bootDMA1, DPU q_0, SHV embedding, SHV rope_q_0, DPU
pv_0, SHV softmax t0, SHV softmax t1]); the DMA work items carry
the golden's type/sub_unit/rela pattern with the addends +1..+3
specs shifted (the run heads sit later in our lists — the missing
barrier shifts which task first carries an enqueue barrier); the
MISSING 25th entry is the golden's `[23] DPU lm_head @0x4020cb20`
(see (e)). The managedBarrier wi/enq words: `[2/3, 5/4, 9/5, 14/5,
19/4, 23/1]` vs the golden's `[2/3, 5/4, 9/5, 14/5, 19/4, 23/2]`
— only the last count differs (the missing lm_head work item).

## (d) THE HONEST GATE FORM

The mission's gate (`the_zdec2_full_blob_diff` → IDENTICAL) is NOT
met: our blob (853376) is neither the golden (852248) nor the
developer-reachable 852184 — the constant band (+1024) and the
dma-link relas (+168) now dominate the OVER-size, while the barrier
root keeps workItem/managedBarrier UNDER. The gate stays the probe
form (`zdec11_the_full_blob_diff`, the full structure-aware report
vs the golden, written to /tmp/opencode/zdec11_diff.txt); the hard
green gates are rope + m4 + mnist FULL-BLOB BYTE-IDENTICAL. The
DEB-vs-developer 64-byte boundary (zdec3 §4) is unchanged and only
reachable after the remaining translatable ~1100 B close.

## (e) THE REMAINDER RE-PINNED — ONE root, dump-proven

Our barrier graph is missing ONE surviving middle barrier and
mis-wires the FFN tail around it. The reference's final chain
(tree-r6 8_23, golden managedBarrier):

```
Multiply_84_272 (p2: the two Multiply_84 SHVs)
  → consumed by the two Multiply_85 SHVs
MatMul_87_273 (p3: the MatMul_87 weights DMA + the two Multiply_85s)
  → consumed by the MatMul_87 DPU
MatMul_87_274 (p2) ← the MatMul_87 DPU's OUTPUT barrier
  → consumed by res_ffn_1
lm_head_275 (p2: res_ffn_1 + the lm_head weights DMA) → lm_head DPU
lm_head_276 (p1: the lm_head DPU) → the logits DMA → finishing
```

OURS:

```
bar 42 (p3: the Multiply_84 SHVs + THE MATMUL_87 WEIGHTS DMA MERGED IN)
  → consumed by the two Multiply_85 SHVs
bar 43 (p2: the two Multiply_85s) → the MatMul_87 DPU
bar 44 (p1: the MatMul_87 DPU) → res_ffn_1 DIRECTLY (no 274 intermediate)
bar 45 (p2: res_ffn_1 + the weights DMA) → the lm_head DPU
bar 46 (p1: the lm_head DPU) → the logits DMA → finishing
```

I.e. the tail TOPOLOGY matches from res_ffn_1 on (45↔275, 46↔276);
the divergence is (1) the weights DMA producing the Multiply_84
barrier instead of the MatMul_87_273 class, and (2) the missing
MatMul_87_274 intermediate. (NOTE — this CORRECTS commit 2's
message, which attributed the missing barrier to the tail
lm_head_276: the dump census shows our bar 46 IS the lm_head_276
equivalent; the surviving missing barrier is the MatMul_87_274
intermediate, and the lm_head DPU work-item loss is its DOWNSTREAM
effect — the lm_head DPU stays a page-5 non-boundary task because
its output barrier sits on page 5 in ours.) ROOT CLASS: the async-graph/
BarrierOptimization shape (dual-producer barriers ours merges) —
the same territory as the zdec9-era barrier-masks residue, NOT WLM
machinery. It owns, cascade-ordered:

1. the 49th managedBarrier entry (+24 B) and the extra legalization
   consumers on the golden's entries 4/8/15/19/23/31;
2. the 25th work item (the golden's DPU lm_head): in the reference
   the lm_head DPU UPDATES lm_head_276 (page 6) making it a page-5
   BOUNDARY task (enqueue barrier 31); in ours its output stays on
   page 5 (non-boundary, enqueue 23) so it merges into res_attn_1's
   run — no separate work item;
3. THE PAGE LAYOUT: the reference's pre-legalize graph carries a
   %MatMul_41@14 no-consumer barrier (791-position 14, 4 producers)
   that WlmLegalize DROPS (its consumer's cross-page wait is
   trimmed) — the drop leaves the golden's page 1 with SEVEN
   barriers (page 2 starting at vidx 15, pids 14..8); ours never
   creates that barrier, so our page 1 has EIGHT (page 2 at vidx
   16, pids 15..8) — every enqueue-barrier index, pid, and barrier
   mask downstream shifts one;
4. the constant-band order (+1024) and the CMX address cascade
   (shave.params/dpu content) — re-derive once 1-3 land;
5. the dma link-chain relas (1848/336 vs 1752/264 — the
   link_to_previous serialization at run boundaries).

THE NEXT SESSION'S ENTRY POINT: diff our post-BarrierOptimization
graph against tree-r6 221_777 (the 48-barrier pre-final form, the
producer/consumer census in /tmp/opencode/ref_777_graph.txt — the
task-level labels are extractable the same way from our
zdec11_wlm_state probe) and find the async-deps/BO arm that merges
the dual-producer barrier + drops the MatMul_87_274 intermediate;
then the WlmLegalize wait-trim arm (the reference's own
cross-page-wait removal that kills %MatMul_41@14) reproduces the
golden's 7-barrier page 1 for free.

## (f) perf + the honest state

- **rope**: blob IDENTICAL (66224 B) — green.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green (the model
  degenerates to the same 4-entry workItem section; the multi-page
  assignment reduces to the old behavior at pageCount <= 2).
- **zdec2**: 853376 B (was 852056; golden 852248, dev-reachable
  852184). The WLM serialization surface is now fully modeled:
  workItem 24/25 entries (0-7 byte-identical), bootstrap and
  rela.workItem at EXACT sizes, managedBarrier wi/enq = the golden
  pattern. The remainder is the single FFN-tail barrier root (e).
- **compile perf**: the three gates green (rope 0.0033 s, m4
  0.0053 s, mnist 0.0166 s medians at load 1.7-3.5).
- **tests**: 894 green; the_gqa_state_pin RED at the base commit
  c127555 (the zdec9-merge tiling-module regression handed to the
  running gqa-8 session) — NOT this change; the WLM passes and the
  emitters are dump-proven inert on gqa-rot (the byte-identical
  rope/m4/mnist gates are the proof on their corpora).
- fmt clean; `zeolite blob` sha256 795525b2…c96 unchanged; goldens
  read-only; every cargo invocation through scripts/build-sem.sh;
  nothing over 10 MB in /tmp (private /tmp/opencode/zdec11_*
  names); the stage29 WIP stashes untouched.
