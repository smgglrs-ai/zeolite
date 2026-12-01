# vpux stage31-zdec8 (2026-12-01, branch stage31-zdec8) — THE RUN-TILING OWNER CLOSED: TileActShaveKernelTask + UnrollSwKernel + UpdateSwKernelParams; shave.params/range at the golden's EXACT sizes; the PermuteDMA 2-D transaction; the params pad bug that had silently broken the rope gate

THE MISSION: close zdec2's run-tiling owner (TileActShaveKernelTask's
2-shave form — the params/range/invocation owner), the PermuteDMA
2-D transaction, the barrier pad-rule check, THE
`the_zdec2_full_blob_diff` gate, and the perf lever.

Two increments landed (each committed green). The blob went
848136 → **854488 B (golden 852248)** — now 2240 OVER instead of
4112 under — and **shave.params is at the golden's EXACT 6344 B with
all 21 chunks at exact extents**, **task.shave.range.0.0 (840 B) and
its relas BYTE-IDENTICAL**, and **task.shave.invocation.0.0 at the
exact 2016** (content: the barrier masks + the queue order).

## (a) THE RUN-TILING OWNER (commit 1)

**TileActShaveKernelTask** (`src/vpux/backend/vpux_ip/
tile_act_shave_kernel_task.rs` NEW, tile_act_shave_kernel_task.cpp
:3345-3362 — the single-cluster SwKernelRewriter, corpus-scoped):
getSwKernelTileDim (the softmax highest-non-axis arm, the reorder
rank-2 arm, the generic tail), doesSwKernelSupportTiling (the
convert multi-shave thresholds 2048/8192, the softmax axis check,
the sigmoid 4096-B and eltwise 1024-B gates, the rope/sdpa width
rejection, the reorder PermuteDMA-benefit declination — reusing
convert_to_dma's gate, now pub(crate)), needInsertSubviewOnly (the
mem-contiguity + SW_KERNELS_SUPPORTING_STRIDE lists),
getSwKernelOutputTiling (fillDividedTiles' no-alignment arm — the
remainder spread across the FIRST tiles — plus the 32-B
address-alignment computation, which resolves to 1 on every corpus
kernel), backInferSwKernelInputTile (the RoPE cos/sin arm — the
H-dim sharing — and the generic broadcast tail), and the rewrite:
per-tile SubViews, the initSwKernel tile-layout body (run t's inputs
at block args [t·nIn..], outputs at [tileNum·nIn + t·nOut..]), the
ConcatView replacement. The exotic per-kernel arms error loudly.

**UnrollSwKernel** (unroll_sw_kernel.rs NEW, unroll_sw_kernel.cpp
:238-252): one VPURT.Task per run — the outer-operand mapping
through the body block args, the output-buffer split, the same
wait/update barriers, the `tile_{i}` loc — plus the listIndex
stamping (fifo-per-shave is ON for NPU40XX:
config_option_utils.cpp:194-201).

THE ZDEC2 FORM (verified against the golden's own
ConvertAsyncOpsToTasks-AFTER IR): RoPE 4→8 runs ([1,8,2,64] → two
[1,4,2,64] at C 0/4, cos/sin [1,1,8,32] → [1,1,2,32] at H 0 per
backInferRoPE), SoftMax 2→4 ([1,16,4,4]#NHCW → two [1,16,2,4] at H
0/2), Swish 2→4, Multiply 2→4, Convert NOT tiled (8 elements < the
8192 threshold) — 11 ops → **21 tasks, run histogram {1: 21}**.

## (b) THE KEY UNLOCK: UpdateSwKernelParams (commit 1)

The golden's softmax params chunks carry **8 packed u64 attrs** —
`[(0,8), (1,3), (16,16), (1,1), (8,8), (16,16), (1,1), (2048,2048)]`
— not the plain `[axis, padSize]`. The owner is
**VPUIP.UpdateSwKernelParams** (a pipeline gap):
`generateVpuipSoftmaxAttr` (update_sw_kernel_params.cpp:46-178)
rewrites the softmax run attrs into the packed dims/strides form
(the unit-dim exclusion, the stride fusion, the pad-to-3, the mode
selection, packAsI32intoU64). Translated 1:1
(update_sw_kernel_params.rs NEW); the dynamic-shape and
exp_stabilized_precalc_max arms are loud gaps.

**THE GQA6-SESSION ATTRIBUTION CORRECTED**: master's stage31-gqa6
report records the softmax 14-word region as "the
golden-build-vs-checkout divergence class — the checkout's
sw_kernel.cpp does not produce those words". **That is inverted**:
the words are UpdateSwKernelParams' product — the pinned checkout's
own pass — and this session reproduces them byte-for-byte modulo the
dataAddr CMX words (chunk 5/6 differ ONLY at the address bytes after
this fix). The reconcile note for the merge.

Enablers in the same commit: the softmax **padSize** fix (our sw
lowering hardcoded 0; sw_kernel.cpp:1348-1352 reads the op's
pad_size — OptimizeSliceExpand's Expand(SoftMax(Slice)) product,
8 on zdec2 — and packs it into the mask-aware form per :1354-1364),
and the params **dataAddr** resolution delegated to the shared
resolver (task_sections::resolve_addr, now pub(crate)) — the tiled
SW operands are SubView/view chains over NCEClusterTask outputs, 20
of which the old local walk silently resolved to 0.

## (c) THE PARAMS PAD BUG — the rope gate was silently RED at HEAD

The per-chunk 128-B "release tail" (the gqa5 merge's form, never
byte-gated — the rope test asserts only well-formedness) is WRONG:
the golden zdec2's chunk sizes are the RAW content 64-B aligned
(convert 128, RoPE 360→384, softmax 240→256, eltwise 264→320) with
ONE 128-B section pad after the last chunk (5952+264+128 = 6344;
rope 360+128 = 488). The tail reservation exists only on
KernelParamsOps with skip-DMA release descriptors
(finalize_skip_dma_chains.cpp:171-175 — maxNumReleaseDesc = 4 × 8 B,
none on these corpora). Removed; the vpux_fin_check rope-params pin
re-pinned (content 360 + section 488). **The rope gate was DIFFER at
the branch HEAD (params 616 vs 488) and is IDENTICAL again.**
(Master's stage31-mfix landed the same correction for the mnist
gate — the same root, independently found; reconcile at merge.)

## (d) THE PERMUTEDMA 2-D TRANSACTION (commit 2)

`getDMATransactionFromPermutation` (dma_utils.cpp:123-219) in the
DMA serializer: the reduce walk split out over explicit
(shape, strides, elem bits), the permutation bookkeeping 1:1 (the
loop order = the input's linear mem order — the unrolled
internalDataFlow form, unroll_permute_dma.cpp:326-330; the memPerm
mapping; the inversePermutation vectors), reduceDimsForDma on both
PERMUTED sides. Our two PermuteDMA descriptors now carry cfg
num_dim=2 with the golden's exact width pair [0x800, 0x800] and the
2-D/3-D dim/stride words — at OUR queue slots 1/5 vs the golden's
0/4 (the CMX-queue task order — the async-scheduling order owner).

## (e) THE zdec2 vpux-diff (the deliverable)

```
DIFFER: a=854488 bytes b=852248 bytes, first divergence at +353
  OK (byte-identical): MetadataSection (39056), .strtab, .symstrtab,
    shave.text (73184) ★, shave.data (128) ★, shave.runtime (9074),
    meta.PlatformInfo, note.MappedInferenceVersion,
    program.nnrt_config, note.LoaderABIVersion, info.compiler.hash,
    compatibility_string, ALL io sections, program.metadata.cmx
    (59904), buffer.DDR.0, buffer.CMX_NN.0 (1571392), both io
    symtabs, the main symtab,
    task.shave.range.0.0 (840) ★ + its relas (504) ★,
    rela.task.shave.invocation.0.0.symtab (1008) ★
  DIFF (content or count):
  [ 4] buffer.Constant   a=678912 b=677888  (the content band)
  [ 7] shave.params      a=6344  b=6344   ★ EXACT SIZE; all 21
       chunks at exact extents, contents differ only in the
       dataAddr CMX words (the allocation cascade)
  [ 8] managedBarrier    a=1080  b=1176   (45 vs 49 barriers)
  [10] shave.invocation  a=2016  b=2016   ★ EXACT SIZE (the barrier
       masks — the reduceWaitMaskTo8bit rule LANDED ON MASTER by
       mnist6 (2b9fe1a), not on this branch — reconcile at merge)
  [11] dpu.invariant     a=8096  b=8096   (3-8 words/task)
  [12] dpu.variant       a=5152  b=5152   (same class)
  [13] dma.0.0           a=10304 b=8512   (44 vs 38 DDR tasks — the
       view-composition family)
  [14] dma.0.1           a=2016  b=2016   ★ EXACT SIZE (the 2-D
       transaction forms landed; the queue order + addresses remain)
  [17] workItem          a=256   b=1600   (the pages)
  [18] bootstrap         a=180   b=64
  [20] mapped_inference  a=2432  b=2432   (the list counts)
  [22] perf.metrics      a=320   b=320    (the pinned ticks)
```

## (f) THE PERF LEVER — the gate is GREEN; the recorded regression does not reproduce

Four measurement rounds (the zdec7 protocol: warm cache, 7 runs,
median): **0.0254 s at the pre-session merge commit 6987d26,
0.026-0.030 s at this branch's HEAD** — vs the reference's own
0.103 s (zdec2.result.json) = **ratio 0.25-0.29, far inside the
≤ 1.2 gate**. The zdec7 session's 0.254-0.264 s "inherited
regression" and its 158+86 ms canonicalizer split DO NOT REPRODUCE
(the whole chain is ~26 ms; the zdec6 CSE Bytes-fingerprint fix is
verified in place, drivers.rs:250-256). The measurements were taken
under host load average 2.5-7.4 (the parallel mnist6/gqa6 sessions
compiling and testing) — the most probable attribution for the
zdec7-session numbers is the same contention class (the build
semaphore serializes cargo INVOCATIONS, not CPU time; a ~25 ms
compile stretches 10× under saturation). No code change made —
none was warranted.

## (g) The honest state

- **rope**: blob IDENTICAL (66224 B) — gate green (**REPAIRED**: it
  was silently DIFFER at the branch HEAD — the gqa5-merge params
  double-pad; the rope test asserts only well-formedness, recorded).
- **m4**: blob IDENTICAL (32528 B) — gate green (the hard assert).
- **zdec2**: 854488 B; the run-tiling owner CLOSED; shave.params,
  shave.range, and shave.invocation at exact golden sizes; the
  remaining owners, dependency-ordered: (1) the CMX-queue/DDR task
  order + the view-composition family (dma.0.0 44 vs 38 — the
  IE-level extra copies); (2) the barrier real-id permutation +
  count (45 vs 49 — master's mnist6 reduceWaitMaskTo8bit + barrier
  work lands part of this at merge); (3) the constant band
  (678912 vs 677888); (4) the WLM pages (workItem 256 vs 1600);
  (5) the small CMX address residuals (the allocation cascade).
- **THE MERGE RECONCILE** (master has moved: mnist6 + mfix + gqa6
  landed PARALLEL implementations of the same owners):
  - tile_act_shave_kernel_task.rs / unroll_sw_kernel.rs: gqa6's
    f31ac14 landed equivalent passes on master — both sessions
    landed equivalent forms (the zdec6/gqa5 precedent); reconcile
    keeping one.
  - the params pad: master's mfix 9c066fd landed the same
    correction — identical rule.
  - the softmax packed attrs: gqa6's "golden-build divergence"
    attribution is CORRECTED by this session (UpdateSwKernelParams
    is the owner; the words reproduce from the pinned checkout).
  - barrier masks: mnist6's reduceWaitMaskTo8bit lands the SHV
    invocation mask words at merge.
- **OPERATIONAL NOTE**: the stash stack is SHARED across worktrees —
  a bare `git stash pop` during a pre-change measurement applied
  another session's WIP (caught and reverted immediately; the three
  foreign stashes are intact). Also /tmp/opencode/zdec2-* files are
  clobbered by the parallel sessions — this session's probe uses
  private /tmp/opencode/zdec8_* names (tests/zdec8_dbg.rs).
- All 979 tests green (34 test binaries); fmt clean; `zeolite blob`
  sha256 795525b2…c96 unchanged; every cargo invocation through
  scripts/build-sem.sh; goldens read-only throughout; nothing over
  10 MB in /tmp.
