# vpux stage32-zdec10 (2026-12-01, branch stage32-zdec10) — THE 8-vs-2 COS/SIN COPY OWNER CLOSED (OptimizeParallelCopies, with the zdec9 attribution CORRECTED by the dump) + THE REMAINING CASCADE RE-PINNED (the WLM pages machinery)

THE MISSION: close zdec2's single remaining root owner to
byte-identical. The named root — "OptimizeDMACopies' copy-reuse" —
is closed, but the dump shows the zdec9 report attributed it to the
WRONG PASS: **the dedup fires in `VPUIP.OptimizeParallelCopies`**
(OptimizeDMACopies is a NO-OP on zdec2). The blob:
**853368 → 852056 B (golden 852248)** — task.dma.0.0 lands at the
golden's EXACT size. The remaining 192-B delta is NOT downstream of
the copy root alone: it re-pins to the WLM pages/enqueue machinery
(the workItem 4-vs-25 owner) + the DMA task order.

## (a) THE ATTRIBUTION CORRECTION (dump-proven)

The tree-r6 ground truth (the staged developer build's own IR dumps,
`~/.cache/zeolite/refdump/tree-r6/.../func_func_main/`):

- `197_656 → 197_657` (**OptimizeDMACopies** BEFORE/AFTER):
  **byte-identical IR** — 133 VPUIP.Copy ops on both sides. The pass
  is a NO-OP on zdec2. The zdec9 report's "its OptimizeDMACopies
  dedups them" was wrong about the pass (right about the dedup).
- `197_664 → 197_665` (**OptimizeParallelCopies**): 58 → 52 Copy
  ops, 90 → 84 memref.allocs — **exactly the 6 cos/sin siblings
  die**; the four RoPE ops (rope_q_0/k_0/q_1/k_1) all SubView
  `%rope_q_0_26` (cos) and `%rope_q_0_28` (sin) — rope_q_0's two
  surviving copies (the FIRST in IR order — the greedy driver's
  top-down root selection).
- The pass is the third member of the optimize-copies sub-pipeline
  (`dialect/VPUIP/transforms/pipelines.cpp:75`), constructed with
  `options.enableOptimizeConstCopies` — **default TRUE**
  (pipelines_options.hpp:16-17).

## (b) THE TRANSLATION (commit 1, `optimize_parallel_copies.rs`)

`optimize_parallel_copies.cpp` (1461 l), corpus-scoped 1:1 — the
**`ParallelCopiesRewriter` "ParentOp -> CopyOp" sibling-fusion arm**,
the arm that fires on zdec2:

- `isCopyFusable` :352-470 — the full decision tree: the DDR→CMX
  gate, the user-walk-through-pure-views ConcatView gate, the
  const.Declare arm (the option gate, the hasOneUse decline, the
  NCE weights arm — the shared si32 weight-table consts decline via
  "copyOutput is not weights", exactly the reference's zdec2
  behavior), and the sibling census.
- `hasSiblingCopyFusable` :239-304 — check 3 (the
  children-through-grandchildren CMX→DDR copy test; SW.Kernel
  grandchildren are non-blocking "continue"s on the corpus).
- `areEquivalentCopies` :516-548 (result-type equality + the
  output_buff SubView comparison), `updateSiblingCopyOutputBuff`
  :609-625 (the sibling's buffer RAUW'd to the root's), the result
  RAUW + sibling erasure + the moveBefore fixups :651-667, and the
  driver-DCE alloc erasure (the reference's 90→84 alloc count).
- RECORDED GAPS (loud, cited, corpus-declined): the SubView-parent
  arm (:595-640 + `isBeneficialToKeepCopy` :150-237 — the zdec2 dump
  census counts ZERO SubView-defined copy inputs at this position),
  the compute-distance maps (`getDistanceMap`/`getTiledSiblingOps`/
  `getNearestDistanceForTiledOps` — vacuously open on the corpus:
  no copy user is an in-place NCE ELTWISE or a tiled CONV chain),
  `ParallelToDDRCopiesRewriter` (the corpus →DDR copies write
  SubView buffs or distinct inputs) and `SplatConstRewriter`
  (sub-byte weights — the corpus is f16).

**Verification**: our graph at the position carries the same 8
cos/sin DDR→CMX copies sharing the two CSE'd GenericReshape parents
(probe `zdec10_copies_at_parallel_position`); after the pass the 6
siblings die with their allocs. **task.dma.0.0: 9856 → 8512 = the
golden's EXACT size** (44 → 38 DMA tasks — the mission's +6 owner
closed). blob 853368 → 852056. managedBarrier 1080 → 1152 (45 → 48
barriers; the golden 49).

**gqa inertness** (the parallel-session safety): probe
`zdec10_gqa_copies_at_parallel_position` — NO Copy mutates on
zattn-gqa-rot at the position, SW.Kernel count 16 before/after.
`the_gqa_state_pin` is RED at this branch's BASE commit c127555
(a=309744 — the zdec9-merge tiling-module regression the merge
commit itself hands to the gqa-8 session); this change is
dump-proven inert there.

## (c) THE CASCADE RE-PINNED — the remaining 192 B, dependency-ordered

The zdec9 ledger said the band/barriers/pages "re-derive once the
task graph matches". They do NOT fully re-derive — the copy dedup
was necessary but not sufficient. The re-pinned owners:

1. **THE WLM PAGES/ENQUEUE MACHINERY — the workItem 4-vs-25 owner**
   (the largest: +1344 B). The golden's `program.workItem` holds 25
   entries in a REPEATING ~6-SEGMENT PATTERN: `[DMA list 0, DMA
   list 1, DPU, SHV, SHV] × ~5 + tails` — the task graph is split
   into PAGE SEGMENTS, each with its own DMA-list work items and
   per-segment DPU/SHV work items. Ours emits 4 (2 DMA lists + 1
   DPU queue + 1 SHV queue — the m4/mnist-pinned degenerate model;
   both those blobs are byte-identical WITHOUT pages, so the split
   is a zdec2-scale-only behavior). The engine:
   `dialect/VPURT/interfaces/barrier_pages_split.cpp` (**4121 l** —
   `pageSize = numPhysBarriers/2`, barrier/task page assignment,
   boundary-task data, SHV-with-DPU/DMA tracking) + the family
   (`find_wlm_enqueue_dmas_barrier.cpp`, `wlm_insert_dummy_barriers
   _in_pages.cpp`, `wlm_insert_dummy_dmas_in_pages.cpp`, the
   enqueue unrolling). This is the session-sized next root: it also
   owns the barrier count (48 vs 49 — the page-boundary/dummy
   barriers), the bootstrap (192 vs 64), and mapped_inference's
   list counts.
2. **The constant-band ORDER** (678912 vs 677888, +1024): the slots
   are DMA-task-ordered; our DDR-queue task order still differs
   (our sin DMA sits after the embedding Gather where the reference
   holds cos+sin adjacent), and the qk/pv attention-conv weight
   chains carry a different DMA form (ours: the
   pad_filter/expand_act_channels chains; the reference: separate
   `cst`/`cst_4` table+weights DMAs — same underlying tensors, the
   256/1024-B slots match by size). The band block-multiset diff:
   ours carries extra 64-B blocks at [0..576], [35776..36864],
   [69632..70656] and lacks the golden's at [25600..27904],
   [29184..31232], [64000..66048] — an ORDER + slot-set delta, not
   a content corruption (probe `zdec10_constant_slots`: 21 slots,
   first-read order dumped).
3. **The CMX address cascade** (shave.params content at +1,
   dpu.invariant/variant, shave.invocation): downstream of the
   allocation order — the 2 shared cos/sin buffers now exist on
   both sides, but the slot addresses differ (the allocation
   cascade re-derives once 1-2 land).

**THE DEB-vs-DEVELOPER 64-BYTE BOUNDARY (zdec3 §4, still the honest
last-mile note)**: the zdec2 golden (852248) reproduces only on the
DEB compiler build; the developer build 0ce4ad625 emits 852184 (−64,
first divergence at byte 1633). Our 852056 is 128 under the
developer-reachable target — i.e. the remaining TRANSLATABLE delta
is 128 B, and the final 64 B are DEB-build-only (documented; the
gate target stays the golden).

## (d) THE zdec2 vpux-diff (the deliverable, at HEAD)

```
DIFFER: a=852056 bytes b=852248 bytes, first divergence at +353
  OK (byte-identical): MetadataSection, .strtab, .symstrtab,
    shave.text (73184), shave.data, shave.runtime, meta.PlatformInfo,
    both notes, info.compiler.hash, compatibility_string, ALL io
    sections, program.metadata.cmx, buffer.DDR.0, buffer.CMX_NN.0,
    all three symtabs, task.shave.range.0.0 (840) + its relas (504),
    rela.task.shave.invocation.0.0.symtab (1008),
    rela.task.dma.0.1.symtab.io.NetworkOutput, program.nnrt_config
  DIFF (content or count):
  [ 4] buffer.Constant   a=678912 b=677888  (the band ORDER + slot
       set — owner 2 in (c))
  [ 7] shave.params      a=6344  b=6344   ★ EXACT SIZE (the dataAddr
       CMX words — the allocation cascade)
  [ 8] managedBarrier    a=1152  b=1176   (48 vs 49 — the WLM pages)
  [10] shave.invocation  a=2016  b=2016   ★ EXACT SIZE
  [11] dpu.invariant     a=8096  b=8096   ★ EXACT SIZE (content at +68)
  [12] dpu.variant       a=5152  b=5152   ★ EXACT SIZE
  [13] dma.0.0           a=8512  b=8512   ★ EXACT SIZE (content at
       +1169 — THE COPY ROOT CLOSED; the residue is barrier masks +
       band addends, owners 1-2)
  [14] dma.0.1           a=2016  b=2016   ★ EXACT SIZE
  [17] workItem          a=256   b=1600   (THE WLM PAGES — the next
       root, 4121 reference lines)
  [18] bootstrap         a=192   b=64     (the pages)
  [20] mapped_inference  a=2432  b=2432   ★ EXACT SIZE (list counts)
  [22] perf.metrics      a=320   b=320    (content at +16)
```

Five sections at EXACT size with content-only diffs; dma.0.0 — the
session's named owner — at exact size with the content residue
pinned to the barrier masks and the band addends.

## (e) The honest state

- **rope**: blob IDENTICAL (66224 B) — green.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green (and the reference's
  own OptimizeParallelCopies is a no-op on mnist — tree-mnist-r6
  197_664≡665, dump-verified).
- **zdec2**: 852056 B (192 under the golden; 128 under the
  developer-reachable 852184). THE COPY ROOT CLOSED
  (dma.0.0 exact). The remainder, dependency-ordered: (1) the WLM
  pages/enqueue machinery (workItem 4-vs-25, barriers 48-vs-49,
  bootstrap, mapped_inference counts — barrier_pages_split.cpp
  4121 l + the family); (2) the DMA task order + the qk/pv
  weight-chain form (the constant band); (3) the CMX address
  cascade. The DEB-vs-developer 64-byte note applies at the last
  mile.
- **compile perf**: 0.1396-0.1416 s at load 3-4.5, 0.187 at load 6
  (the zdec9-documented load-flap boundary — the semaphore
  serializes cargo invocations, not CPU time; the parallel
  sessions' compile storms). The pass's own cost is sub-ms (the
  whole 4-probe zdec10_dbg suite, four full chains, runs in 0.2 s).
- **the_gqa_state_pin**: RED at the base commit c127555 (the zdec9
  merge's tiling-module regression, handed to the running gqa-8
  session) — NOT this change; this pass is dump-proven inert on
  gqa-rot. All other suites green (886 lib + the binaries).
- fmt clean; `zeolite blob` sha256 795525b2…c96 unchanged; goldens
  read-only; every cargo invocation through scripts/build-sem.sh;
  nothing over 10 MB in /tmp (private /tmp/opencode/zdec10_*
  names). The stage29 WIP stashes in the shared stash list were
  NOT touched (one accidental pop was reset; the entries are
  intact).
