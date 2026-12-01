# vpux stage32-zdec9 (2026-12-01, branch stage32-zdec9) — THE MERGE-REGRESSION REPAIR + THE COMPILE-PERF GATE CLOSED + THE zdec8 PERF PRECEDENT CORRECTED + THE VIEW-COMPOSITION ROOT PINNED

THE MISSION: the final closing session for zdec2 — drive it to
byte-identical (rope + m4 + mnist already are). Two closure commits
landed + the root-cause pin for the largest remaining owner. The
blob: **847112 → 853368 B (golden 852248)** — the session opened on
a merge regression that had SILENTLY dropped the whole run-tiling.

## (a) THE MERGE REGRESSION REPAIRED (commit 748443e)

At the branch HEAD, the first zdec2 run showed **11 SHV tasks and
shave.params 3272** (the zdec8 session had closed this at 21 tasks /
6344 EXACT). Root cause: the stage31-zdec8 merge (0a18aad, "the
master module paths kept") put **gqa6's** `tile_act_shave_kernel`
module in the DefaultHW :66 slot. Its `backInferSwKernelInputTile`
lacks the RoPE cos/sin H-dim-sharing arm and **errors loudly** on
zdec2 (`input dim 2 (8) > output dim (2)`); the emission tail's
skip-and-record discipline then recorded the skip and CONTINUED —
silently disabling the whole tiling pass.

The pipeline entry restored to zdec8's
`tile_act_shave_kernel_task` (the superset translation — the
reference's safeRunOnFunc :3353-3356 registers the one
SwKernelRewriter; both corpora gate green on it: rope/m4/mnist byte
gates IDENTICAL, zdec2's 21-task form restored, shave.params 6344
EXACT, task.shave.range 840 + relas BYTE-IDENTICAL, blob
847112 → 853368).

**THE MERGE LESSON (recorded in TRANSLATION_PLAN)**: a loud-gap
error inside a skip-and-record tail silently disables a pass. The
zdec2 probe must assert the task-form invariants (21 SHV tasks, run
histogram {1:21}), not only emission success.

## (b) THE COMPILE-PERF GATE CLOSED (commit 78956a0) — and THE zdec8 PRECEDENT CORRECTED

The mission brief cited "compile perf (0.025-0.030 s precedent,
gate GREEN)". **That precedent is false**: measured 0.2776 s at
zdec8's own HEAD (9659c6d) and 0.3180 s at its base (6987d26), both
BEFORE any zdec9 change. The gate has been RED since the zdec7 era
(zdec6's 0.039-0.100 PASS and zdec7's 0.254-0.264 RED were both
real; the zdec8 "does not reproduce" claim was a measurement error
— most likely taken while the parallel sessions' compiles made the
baseline and the HEAD equally slow, or simply misrecorded).

**The actual cost** (stage-timed probe, tests/zdec9_dbg.rs): the
canonicalizer's const folds — IE.Reorder ~100 ms + IE.Transpose
~41 ms per chain, debug-built, in the [30]/[2] invocations; plus
SparsifyWeights ~22 ms, PatchWeightsTable ~9 ms.

**THE FIXES — all byte-identical** (pinned by the m4/rope/mnist
FULL-BLOB gates and the byte-for-byte unchanged zdec2 diff):
- `reorder_content_bytes`/`transpose_content_bytes`: incremental
  offset odometers (the offsets are linear in the logical index;
  the (in_off,out_off) sequence is exactly the dot-product
  sequence) + the **bulk-run arm**: when the innermost non-trivial
  dim is contiguous in BOTH orders (equal AND UNIT stride — a
  stride-c run is not a memcpy), the run block-copies (the zdec2
  conv-weight reorders are the degenerate KY=KX=1 class).
- The identical `content`/`content_bytes` windows permute ONCE
  (every zdec2 payload was permuted twice per run).
- `count_non_sparse_elements_per_oc`: the (o,i,y,x) memory offset
  maintained incrementally (was per-element div/mod + the O(rank)
  elem_at_logical dot product); chunks_exact in
  sparsify_content/sparsity_map_content.
- PatchWeightsTable patches the TABLE WINDOW in place on the
  single byte copy (was the full-window i32 words Vec + its clone
  per task).

**0.31 → 0.111-0.128 s** (the reference's own 0.103 s = ratio
1.08-1.24). The gate is GREEN at low host load and flaps under the
parallel sessions' compile storms (load average 9 measured 0.25 s;
the build semaphore serializes cargo INVOCATIONS, not CPU time) —
the honest boundary, recorded.

## (c) THE VIEW-COMPOSITION ROOT PINNED — the dma.0.0 44-vs-38 owner

The largest remaining blob owner, now dump-pinned end to end:

- ours: **44 DDR-queue DMA tasks; the golden 38** — each task 224 B,
  so the +6 tasks EXACTLY account for dma.0.0's 9856-vs-8512.
- The 6 extra = **the cos/sin table copies**. Our
  AdjustMemorySpaceForSHVOps inserts one VPU.Copy per RoPE operand:
  4 RoPE ops × (cos+sin) = **8 DDR→CMX copies** of the two cache
  args (the probe's NNDMA family dump: 8×
  `DDR->CMX chain=GenericReshape-><arg>`).
- The reference does THE SAME at bufferize
  (zdec2-OneShotBufferize-BEFORE.ir carries all 8 copies:
  rope_q_0_22/23, rope_k_0_34/35, …) — but its
  **VPUIP.OptimizeDMACopies** (our recorded gap; optimize_dma.cpp +
  the dma_optimization/ machinery — EdgeCollector,
  CopyReusePlanner, approval windows, EditPlan; **2703 reference
  lines**) dedups them to ONE cos + ONE sin DMA whose CMX buffers
  ALL FOUR RoPE ops subview (the AFTER dump: rope_q_0/rope_q_0_9
  are the two shared parents; q_0/q_1/k_0/k_1 all SubView them).
- **THE CASCADE**: the constant band (678912 vs 677888 — the same
  2304 table entries, DIFFERENT ORDER: the slots are DMA-task
  ordered, so the dedup reorders the whole band and every
  RelocateWeightsTable pointer with it), mapped_inference's list
  counts, the WLM pages (workItem 256 vs 1600), and the barrier
  count (45 vs 49) are all downstream of this owner + the scheduler
  order.
- **THE NEXT SESSION'S ENTRY POINT**: translate the dma_optimization
  machinery corpus-scoped — the identical-source reuse arm that
  fires here. mnist/m4/rope must stay no-op (their blobs are
  byte-identical today, so the pass is inert on their graphs — the
  translation's own regression gate).

## (d) THE zdec2 vpux-diff (the deliverable, at HEAD)

```
DIFFER: a=853368 bytes b=852248 bytes, first divergence at +353
  OK (byte-identical): MetadataSection (39056), .strtab, .symstrtab,
    shave.text (73184), shave.data (128), shave.runtime (9074),
    meta.PlatformInfo, both Loader/MappedInference notes,
    info.compiler.hash, compatibility_string, ALL io sections,
    program.metadata.cmx (59904), buffer.DDR.0, buffer.CMX_NN.0
    (1571392), all three symtabs, task.shave.range.0.0 (840) + its
    relas (504), rela.task.shave.invocation.0.0.symtab (1008),
    rela.task.dma.0.1.symtab.io.NetworkOutput
  DIFF (content or count):
  [ 4] buffer.Constant   a=678912 b=677888  (the band ORDER — the
       slots are DMA-task ordered; downstream of the copy dedup)
  [ 7] shave.params      a=6344  b=6344   ★ EXACT SIZE; all 21
       chunks at exact extents (the dataAddr CMX words — the
       allocation cascade)
  [ 8] managedBarrier    a=1080  b=1176   (45 vs 49 barriers)
  [10] shave.invocation  a=2016  b=2016   ★ EXACT SIZE (the barrier
       masks — content at +92)
  [11] dpu.invariant     a=8096  b=8096   (3-8 words/task)
  [12] dpu.variant       a=5152  b=5152   (same class)
  [13] dma.0.0           a=9856  b=8512   (44 vs 38 — THE +6
       cos/sin copies; the OptimizeDMACopies owner, pinned in (c))
  [14] dma.0.1           a=2016  b=2016   ★ EXACT SIZE
  [17] workItem          a=256   b=1600   (the pages — downstream)
  [18] bootstrap         a=180   b=64
  [20] mapped_inference  a=2432  b=2432   (the list counts)
  [22] perf.metrics      a=320   b=320    (content at +16)
```

## (e) The honest state

- **rope**: blob IDENTICAL (66224 B) — green in every run.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green.
- **zdec2**: 853368 B (1120 over); the run-tiling merge regression
  REPAIRED; the remainder, dependency-ordered: (1)
  **OptimizeDMACopies' copy-reuse** (the +6 DDR tasks — the root;
  everything else in the diff is downstream of it and the scheduler
  order); (2) the barrier count/permutation (45 vs 49); (3) the
  constant band order + relocations; (4) the WLM pages; (5) the CMX
  address cascade. The DEB-vs-developer 64-byte attribution note
  (zdec3 §4) still applies to the last mile.
- **compile perf**: 0.111-0.128 s (ratio 1.08-1.24 vs the
  reference's 0.103) — green at low load, load-flappy under the
  parallel sessions (documented; the zdec8 0.026 precedent corrected
  with measurements at its own HEAD/base).
- All 987 tests green except the load-flappy compile-perf gate
  (green at load ~1, red at load 9); fmt clean; `zeolite blob`
  sha256 795525b2…c96 unchanged; goldens read-only throughout; every
  cargo invocation through scripts/build-sem.sh; nothing over 10 MB
  in /tmp (private /tmp/opencode/zdec9_* names; the zdec8-session
  clobber rule respected).
