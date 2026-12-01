# vpux stage30-zdec7 (2026-12-01, branch stage30-zdec7) — THE MULTI-KERNEL SHV FORM + ConvertToDMA: shave.text/.data BYTE-IDENTICAL on zdec2; the SW-coverage attribution corrected; the byte-granular remainder re-ledgered

THE MISSION: re-run zdec2's diff under the new scheduler machinery
(the stage30-mnist5 allocation rounds + task order + PrefetchDataOps
merged to master), measure the cascade, close what remains toward
BYTE-IDENTICAL, and deliver the gate or the byte-granular remainder.
Two increments landed (each committed green); the blob went
791496 → 857640 → **848136 B (golden 852248)** — and **shave.text and
shave.data are now BYTE-IDENTICAL to the golden** (73184 / 128 B).

## (a) The cascade measurement (the merged scheduler on zdec2)

The first re-emission (no code changes, this branch's HEAD) held the
791496-B size but the machinery landed everywhere the zdec6 ledger
had named:

- **the CMX allocation**: EVERY DPU address word moved from the
  0xc0000-class to the golden's 0x18000-class head-of-map — the
  two-run FeasibleMemoryScheduler (run 1 → linearize →
  PrefetchDataOps reorder → run 2 with the in-scheduler prefetch)
  works on zdec2's 71-buffer graph. The per-task DPU invariant diff
  dropped from "every address word" to **3-8 words per task**: small
  CMX offset deltas (0x140-class), the maxpool/expand-conv order
  swap at DPU slots 2/3 + 13/14, and the barrier mask words
  ([74]/[78] + the pinned 0x401 pad at [80]).
- **the barrier count**: 56 → **44** ConfigureBarriers (golden 49);
  bootstrap 224 → **176** (golden 64).
- MetadataSection, PlatformInfo, both notes, compiler.hash,
  nnrt_config, metadata.cmx, the CMX workspace size, all symtabs and
  strtabs: OK throughout.

## (b) The closure walk

### 1. THE MULTI-KERNEL SHV FORM (commit 1)

The stage-inventory probe (`tests/zdec7_stage_probe.rs`) found the
SHV emitter's single-entry model: `emit_blob` materialized ONE
task's kernel entry — shave.text carried ONLY convert's 22016+128 B
regardless of the 13 SW tasks in flight. The golden's own layout
(decoded member-for-member against the prebuild ELFs):

```
shave.text (73184): convert@0 [22016]  rope_ilv@22528 [4400]
  softmax@27648 [18192]  activation_swish@46080 [2032]
  eltwise_mul@48128 [24928]  + ONE 128-B section-level prefetch pad
shave.data (128): all five entries' .data are empty + the pad
shave.params (6344): PER-TASK kernel-args blobs at 64-B-aligned
  offsets — the invocation relas' addends (0x0/0x80/0x200/0x380/…)
```

Translated: the distinct entries in first-use task order, each at a
1024-B-aligned offset, one section-level pad; the per-task params
concat with the per-task invocation-rela addend. The single-kernel
corpora degenerate to the old form — the m4/rope byte gates prove
it.

### 2. THE CORRECTED SW-COVERAGE ATTRIBUTION

The zdec6 ledger's owner ("isLegalAndBeneficialConvertToDMA: 8
MemPermutes the reference runs as SW kernels") was **INVERTED**. The
golden's exit IR census (zdec2-ConvertAsyncOpsToTasks-AFTER.ir):

```
golden: 11 SW.Kernel ops / 21 SwKernelRuns — Convert 1/1,
  RoPE 4/8, SoftMax 2/4, Swish 2/4, Multiply 2/4, ZERO MemPermute
ours:   13 SW.Kernel ops / 13 runs — Convert 1, MemPermute 2,
  Multiply 2, RoPE 4, SoftMax 2, Swish 2
```

- our 2 extra SW tasks are MemPermutes the golden does NOT run as SW;
- the golden's 8 extra RUNS are the 2-shave run tiling
  (TileActShaveKernelTask — `MAX_SHAVES_PER_TILE_2 = 2`,
  platform_resources.hpp:38): each 2-output RoPE/SoftMax/Swish/
  Multiply op carries TWO SwKernelRuns over SubView tiles
  (RoPE 1x8x2x64 → two 1x4x2x64 SubViews at [0,0,0,0]/[0,4,0,0]).

### 3. VPUIP.ConvertToDMA (commit 2)

`src/vpux/backend/vpux_ip/convert_to_dma.rs` (was a wave-6 gap):

- **the gate** (`isLegalAndBeneficialConvertToDMA`,
  convert_to_dma_utils.cpp:892-920) translated for the MemPermute
  arm: satisfiesOptimizedMemPermute (:144-161), the distribution
  check (:192-210), getPermuteDMASubInputShapes (:401-423) =
  getPermuteDMAInputShape (:257-340, the size-1-dropped consolidation
  + the 1/2/3/4-dim arms) + the double-sortIndex merged perm
  (:456-496) + the sub-byte rule + getPermuteDMANumPlaneDim +
  computeDMASubShape (:96-130, the 40XX engine limits — the
  520/521-plane examples unit-pinned).
- **the converter** (:546-551): arch > NPU37XX replaces the
  SwKernel with ONE PermuteDMA(input, outputBuf, memPerm) — no cost
  model on this arm. The 37XX split arms + the d2s/s2t/tile/
  upsampling/expand converters are loud gaps (none fires on the
  corpus).
- **THE IDENTIFICATION**: our 2 MemPermute SW kernels ARE the
  golden's 2 PermuteDMA ops — identical shapes
  (1x8x2x64#NCHW → 1x2x8x64#NCHW) and perm (d0,d2,d1,d3); only the
  loc strings differ (the golden's qk_0/qk_1 vs our
  as_fc-annotated locs). Both convert — exactly the golden's
  outcome; the gate evaluates TRUE as the golden itself proves.

## (c) THE zdec2 vpux-diff (the deliverable)

```
DIFFER: a=848136 bytes b=852248 bytes, first divergence at +353
  OK (byte-identical): MetadataSection (39056), .strtab, .symstrtab,
    shave.text (73184) ★, shave.data (128) ★, shave.runtime (9074),
    meta.PlatformInfo, note.MappedInferenceVersion,
    program.nnrt_config, note.LoaderABIVersion, info.compiler.hash,
    compatibility_string, ALL io sections, program.metadata.cmx
    (59904), buffer.DDR.0, buffer.CMX_NN.0 (1571392), both io
    symtabs, the main symtab, rela.task.dma.0.1.symtab.io
  DIFF (content or count):
  [ 4] buffer.Constant   a=678912 b=677888  (the content band)
  [ 7] shave.params      a=4424  b=6344   (11 vs 21 tasks)
  [ 8] managedBarrier    a=1080  b=1176   (45 vs 49 barriers)
  [ 9] shave.range       a=440   b=840
  [10] shave.invocation  a=1056  b=2016
  [11] dpu.invariant     a=8096  b=8096   (3-8 words/task)
  [12] dpu.variant       a=5152  b=5152   (same class)
  [13] dma.0.0           a=9856  b=8512   (44 vs 38 DDR tasks)
  [14] dma.0.1           a=2016  b=2016   (EXACT SIZE; content: the
       golden's 2 PermuteDMA descriptors carry the 2-D cfg …002 +
       direct CMX address words; ours serialize 1-D …000)
  [17] workItem          a=256   b=1600   (the pages)
  [18] bootstrap         a=180   b=64
  [20] mapped_inference  a=2432  b=2432   (the list counts)
  [22] perf.metrics      a=320   b=320    (the pinned ticks)
  + the follow-on rela sections
```

## (d) The honest state

- **rope**: blob IDENTICAL (66224 B) — gate green.
- **m4**: blob IDENTICAL (32528 B) — gate green (the wave9 fixture
  states re-pinned: the fixture chains carry MemPermute SwKernels
  the XML chains eliminate at the IE stage; ConvertToDMA converts
  them per the reference's own arm — m4's fixture 8→7 tasks,
  SW.Kernel 3→1, +2 PermuteDMA, the start-barrier SyncDMA arm
  changes; the FULL-BLOB gates prove the real chains unchanged).
- **zdec2**: 848136 B = 99.5% of the golden; shave.text/.data
  byte-identical; the DPU sections at exact extents with 3-8
  residual words per task; task.dma.0.1 at the exact golden size.
- **THE REMAINDER, dependency-ordered**:
  1. **TileActShaveKernelTask** (the run tiling — 11→21 runs): owns
     shave.params/range/invocation sizes + contents (the per-tile
     SubViews, the run attrs [0,0]→[0,8] class, the ConcatView
     replacement). The biggest single section owner left.
  2. **the PermuteDMA 2-D transaction** (the …002 cfg + the
     permuted plane/stride words in dma.0.1) + the queue order.
  3. **the view-composition family** (dma.0.0: 44 vs 38 DDR tasks;
     SubView 38 vs 98, GenericReshape 63 vs 52) — the IE-level
     divergence our chain materializes as extra copies.
  4. **the constant band** (678912 vs 677888 — the KG word-0 f32s +
     the compressed-weight band, its own root per mnist5).
  5. **the barrier real-id permutation** (AssignPhysicalBarriers'
     within-page order — the mnist5 characterization carries over)
     + the 2/3+13/14 task-order swap + managedBarrier 45 vs 49.
  6. **the WLM pages** (workItem 256 = 4 entries vs golden 1600 = 25 —
     the 32-barrier page packing). VERIFIED THIS SESSION:
     WlmLegalizeSplitGraphToPages RUNS on zdec2's 23-task graph (the
     stage inventory — tail[91] executes, no skip) and the variant
     chain is page-gated; the page BOUNDARIES still differ from the
     golden's ({1,3,8,12,14,17,22} vs {3,9,12,16,21,22}, the zdec6
     derivation — unchanged by ConvertToDMA) because the packing
     consumes the barrier count (44 vs 49) and the task order —
     owners 5's inputs.
  7. the small CMX address residuals in the DPU invariants (the
     allocation round structure's tail on the 71-buffer graph).
- **THE INHERITED PERF REGRESSION**: the zdec2 compile-perf gate is
  RED ON THE INHERITED HEAD — 0.254 s median at the stage30-zdec6
  merge commit b8f7b7d (where the session report recorded
  0.039-0.100 s PASS) and 0.264 s at this branch's HEAD, both
  measured BEFORE any zdec7 change; the emission itself is 6 ms
  (split-probed: chain 268 ms, emit 6 ms) — the cost is the IE
  chain, two mlir.canonicalizer runs at 158+86 ms dominating. The
  named lever for the next session (the zdec6 CSE Bytes-fingerprint
  fix's sibling in the canonicalizer).
- The DEB-vs-developer 64-byte attribution note (zdec3 §4) still
  applies to the last mile.
- All 970 tests green except that inherited perf gate; fmt clean;
  `zeolite blob` sha256 795525b2…c96 unchanged; every cargo
  invocation through scripts/build-sem.sh; goldens read-only
  throughout; nothing over 10 MB in /tmp.
