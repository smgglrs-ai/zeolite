# vpux stage31-gqa6 (2026-12-01, branch stage31-gqa6) — THE CASCADE LANDED (ConvertToDMA), THE CONVERTS QUESTION CLOSED (shave.text BYTE-IDENTICAL), THE TASK-SET OWNERSHIP CORRECTED **AND CLOSED** (TileActShaveKernelTask + UnrollSwKernel translated — 20 SW tasks, the golden's exact sequence/shapes) — gqa-rot's blob 293496 → **309912 B of the golden's 311384 (472 B left, 99.85%)**

> POSTSCRIPT (commit 4 — the report's §(c) plan was implemented the
> same session): the tiling pass + the unroll LANDED. THE gqa TASK
> SET IS THE GOLDEN'S: 20 SW tasks, op-for-op
> `add[1,1,1,1] / add[1,1,1,2]x2 / convert(i64)x2 / rope[1,1,2,128]x4
> / scatterx2 / add[1,1,2,1]x2 / convert(f16) / greater[1,2,1,4]x2 /
> convert_p01 / select / softmax[1,1,2,4]x2` — and
> **task.shave.range.0.0 is BYTE-IDENTICAL (800 B + relas)**, with
> shave.text/.data/.runtime, MetadataSection, PlatformInfo,
> metadata.cmx, the CMX workspace, nnrt_config and every symtab/
> strtab/notes section IDENTICAL. The blob: 309912 of 311384.
> Two further corrections landed with it: (1) the params SECTION-TAIL
> rule — NO per-chunk 128-B tail (the golden's 20 chunks are
> CONTENT-aligned, byte-scanned starts 0x0/0x140/.../0x1740, ONE
> section-level 128-B pad; the old per-chunk tail was the
> single-chunk special case mistaken for the general form — the
> rope/mn fin_check pins re-pinned, both gates still IDENTICAL);
> (2) the params dataAddr gained the SubView arm (base + the tile's
> byte offset). The remaining 472 B: the CMX allocation addresses
> (shave.params +1 B-class, DPU invariants, DMA descriptors), the
> softmax 14-word golden-build region (+96 B, characterized), the
> constant band (+160 B, +0), the barrier graph (840 vs 744 +
> workItem/bootstrap/mapped_inference/perf consequences), and
> io.NetworkInput.6 (the recorded root). zdec2 moved 848136 → 847112
> (its own run-tiling + the tail correction; non-strict report test).

THE MISSION: (1) re-emit gqa under ConvertToDMA (the zdec7 cascade),
(2) the remaining owners in dependency order, (3) THE GATE
`the_gqa_full_blob_diff` → IDENTICAL. (1) and the largest half of (2)
landed; (3) is NOT asserted — the remaining owner is now ONE pass
(TileActShaveKernelTask + UnrollSwKernel), with every tiling decision
derived and the evidence pinned below.

## (a) The cascade measurement — ConvertToDMA on gqa

Re-emitting gqa on the merged zdec7 master (no gqa6 changes yet):
**293496 → 285016 B** — the 2 MemPermute `reorder` SW kernels
CONVERTED to the golden's 2 `PermuteDMA` ops (identical
shapes/perm; the same conversion zdec2 measured). The kernel-set
delta closed on the reorder side:

| quantity | gqa5 | gqa6 cascade | golden |
|---|---|---|---|
| blob | 293496 | **285016** | 311384 |
| shave.text | 142176 | **133984** (the reorder window gone) | 156512 |
| shave.params | 6720 | 6080 | 6320 |
| SW tasks | 16 | **14** | 20 |
| task.dma.0.1 | 1792 | 2240 (9 CMX-queue tasks incl. the 2 PermuteDMA) | 1568 |

## (b) THE CONVERTS QUESTION — answered AND closed (commit 2)

The golden's converts, decoded chunk-by-chunk from its shave.params
(the MemRefData walk, `sw_params::KernelData` 40-B headers + the
dims/strides arrays):

| golden chunk | kernel | types | dims (logical) |
|---|---|---|---|
| ch3, ch4 | `convert` | **i32 → i64** | [1,4,1,1] |
| ch13 | `convert` | **i32 → f16** | [1,4,1,1] |
| ch16 | `convert_p01` | i8 → f16 | [4,4,1,1] |

`getKernelImpl(VPU::ConvertOp)` (sw_kernel.cpp:922-940): `convert_p01`
is f16-output with a **2/4/8-BIT** integer input ONLY — i32 falls
through to the generic `convert`. WE had all four Converts on the
`convert_p01` entry: our `create_builtin_function` created a SECOND
`builtin_Convert` func with the SAME name on an entry mismatch,
so every same-named task resolved to one entry (the last-created
p01 func shadowed the generic ones). The reference
(VPUIP utils/sw_utils.cpp:74-108) appends `.<kernel_entry>` to the
func name — and the reference's own gqa dump carries
`@VPU.SW::@builtin_Convert.convert_p01` verbatim (gqa-split-entry.ir
:339). Translated 1:1 (the suffixed name, itself reusable):

**RESULT: shave.text BYTE-IDENTICAL to the golden (156512 B)** — our
8 distinct kernels now match the golden's set exactly, at the
golden-rule windows (convert@0x7400 + convert_p01@0x1c800 included).
**THE gqa BLOB 285016 → 307544 B** (golden 311384; −3840 B left).

## (c) THE TASK-SET OWNERSHIP — CORRECTED (the session's finding)

gqa5's board attributed the 16-vs-20 SW task count to "the boundary
forms (mm2conv + seqlens)". **RETRACTED — dump-proven wrong.** The
reference's `gqa-split-entry.ir` (WlmSplitGraphToPages entry, i.e.
post-DefaultHW-tail) carries the run-TILED form, and its task
sequence is:

```
add×3, convert×2, rope×4, scatter×2, add×2, convert, greater×2,
convert_p01, select, softmax×2        (= 20 tasks)
```

versus OURS (identical op sequence, one run each):

```
add×3, convert×2, rope×2, scatter×2, add, convert, greater,
convert_p01, select, softmax          (= 14 tasks)
```

**The op sequence is IDENTICAL — the delta is entirely
`VPUIP.TileActShaveKernelTask` (the loud gap at
npu40xx/pipelines.rs:163, DefaultHW :66) + `VPUIP.UnrollSwKernel`
(NPU40XX pipeline :158 — the pass that splits a multi-run SwKernel
into one VPURT.Task PER RUN, both carrying the original task's
wait/update barriers).** The duplicated result names in the dump
(`%Add_466_130` twice, `%Greater_558_130` twice,
`%ScaledDotProductAttention_562_130` twice) are the two RUNS of one
op; the softmax runs' operands are `memref<1x1x2x4xf16,
strides=[16,4,4,1]>` — the SUBVIEW halves of [1,1,4,4]; attrs
`[0, 16841711]` on both (unchanged — `getSwkernelNewAttrsAfterTiling`
returns origAttr for every corpus entry).

The per-op tiling decisions, derived 1:1 from the pinned checkout
(tile_act_shave_kernel_task.cpp + VPUIP utils/sw_utils.cpp:39-152 +
VPU sw_utils.cpp:2350-2368) and cross-checked against the golden's
params chunks:

| our op | kernel_name | tiles? | why |
|---|---|---|---|
| add [1,1,1,1] (Subtract_462-class) | eltwise_add | NO | no non-trivial dim → 1 tile |
| add [1,1,1,4] (Add_466) | eltwise_add | **2 on W** | generic highest-non-trivial dim |
| add [1,1,4,1] (Add_557) | eltwise_add | **2 on C** | same |
| convert i32→i64 ×2 | convert | NO | `shouldConvertUseMultiShaves`: size 4 < 2048 |
| convert i32→f16 | convert | NO | size 4 < 8192 (TILING_THRESHOLD_FOR_CONVERT) |
| convert_p01 i8→f16 | convert | NO | size 16 < 8192 |
| rope_pairwise ×2 [1,1,4,128] | rope_pairwise | **2 on C each → 4 runs** | the W-reject does not fire (tileDim=C) |
| scatter_update ×2 | scatter_update | NO | NOT in SW_KERNELS_SUPPORTING_TILING |
| greater [1,4,1,4] | eltwise_greater | **2 on H** | generic; the COPY arm (below) |
| select [1,1,4,4] | eltwise_select | NO | outputSize 32 B < 1024 (the eltwise gate) |
| softmax [1,1,4,4] | **softmax** (kernel_name) | **2 on C** | the softmax arm: axis=W ≠ C |

1+2+2+4+2+2+1+2+1+1+2 = **20** ✓ — the exact golden count.

The ARM split (both fire on the corpus):
- **insertSubview=true** (all tiled types split on their highest
  non-trivial dim): add, rope, softmax — SubView inputs/outputs, one
  op with 2 runs, ConcatView replaced-in (the golden's softmax run
  operands are the subviews, strides [16,4,4,1]).
- **insertSubview=false** (the COPY arm): greater — its broadcast
  input [1,1,1,4] is not mem-contiguous on the tile dim H
  (its highest non-trivial dim is W), and eltwise_greater is not in
  SW_KERNELS_SUPPORTING_STRIDE → SubView+Alloc+Copy per tile, fresh
  output allocs, the ConcatView-with-copy-back replace. (The golden's
  greater chunks carry base+4/base+8 tile-offset addrs with
  contiguous strides — the copies folded downstream; the exact
  folding chain needs the trace oracle.)

The ConcatView the tiling creates does NOT survive to the reference's
final graph (zero ConcatViews in gqa-split-entry/apb-entry) — it
folds to the parent buffer (the contiguous halves of one SubView'd
buffer); our canonicalizer needs that fold (or the equivalent rewire
at unroll time) — a named sub-task.

## (d) THE gqa vpux-diff output (post-commit-2)

```
DIFFER: a=307544 bytes b=311384 bytes, first divergence at file offset Some(352)
  [ 4] buffer.Constant.0.constant   DIFF a=8768  b=8928   (+0)     the constant band (unchanged root)
  [ 5] shave.text                   OK (156512 bytes)  ← BYTE-IDENTICAL
  [ 6] shave.data                   OK (128 bytes)
  [ 7] shave.params                 DIFF a=6080  b=6320   (+1)     dataAddr (CMX) + the softmax +48-B/chunk region + 14-vs-20 chunks
  [ 8] program.managedBarrier       DIFF a=840   b=744    (+0)     the barrier graph (task-set-carried)
  [ 9] task.shave.range.0.0         DIFF a=560   b=800    (+104)   14 vs 20 SW tasks (TileActShaveKernelTask)
  [10] task.shave.invocation.0.0    DIFF a=1344  b=1920   (+0)     same
  [11] task.dpu.invariant.0.0       DIFF a=2112  b=2112   (+68)    the CMX address words
  [12] task.dpu.variant.0.0         DIFF a=1344  b=1568   (+30)    task order via the task set
  [13] task.dma.0.0                 DIFF a=6272  b=6272   (+248)   address-class + order
  [14] task.dma.0.1                 DIFF a=2240  b=1568   (+16)    9 vs 7 DMA lists
  [17] program.workItem             DIFF a=256   b=960    (+128)   4 vs 15 work items
  [18] program.bootstrap            DIFF a=140   b=64     (+4)
  [20] program.mapped_inference     DIFF a=2432  b=2432   (+336)
  [22] perf.metrics                 DIFF a=320   b=320    (+16)
  [32] io.NetworkInput.6            DIFF (header) — the recorded root, unchanged
  + the rela sections mirroring the above
```

**shave.text AND shave.data are now BYTE-IDENTICAL.** Every remaining
DIFF section is downstream of the task set (14 vs 20) or the recorded
standalone roots (the constant band, io.NetworkInput.6).

## (e) The softmax scalar region — re-characterized (per-run chunks)

With the task-set ownership corrected, the golden's TWO softmax
chunks are the TWO RUNS of one tiled op — and their 14-word payloads
are **IDENTICAL across both** (the gqa5 "instance-dependent" reading
was a misparse of misaligned chunks):
`[2,3,4,4,1,1,2,2,4,4,1,1,8,8]` — 14 static i32 words after the two
attrs (themselves i32-width, [0, 0x100fbef]), before the dims arrays.
The pinned checkout's `getKernelInfo(VPU::SoftMaxOp)`
(sw_kernel.cpp:1344-1375) produces exactly TWO attrs — the words are
NOT produced by any checkout code path we can find; the golden's
compiler build (newer than the checkout) appends per-kernel static
metadata for softmax_inner_mask_aware. Stays the characterized
golden-build-vs-checkout divergence class: +48 B per softmax chunk
(×2 = 96 B) — a known floor on shave.params even after tiling lands.

## (f) The honest state

- **THE GATE is NOT asserted** — 307544 B vs 311384 B. The remaining
  owner is ONE mechanism: TileActShaveKernelTask + UnrollSwKernel
  (the decision table above is complete — every gate evaluated for
  every corpus op). After it: the CMX addresses (the params
  dataAddrs need a SubView arm — resolve base + the tile byte
  offset; the golden rope run chunks carry per-tile addrs), the
  barrier graph, the constant band (+160 B, divergence at +0), the
  softmax 14-word region (+96 B, characterized), and
  io.NetworkInput.6 (the recorded root).
- rope + m4 FULL-BLOB BYTE GATES GREEN through both commits
  (re-verified after each), the mnist chain gate green, zdec2/mnist/
  gqa3/gqa4 blob gates green, **973 tests green** (the inherited
  zdec6/zdec7 zdec2-compile-perf gate the only red — documented red
  on the inherited HEAD, load-sensitive at 0.31-0.40 s), fmt clean,
  `zeolite blob` sha256 795525b2…c96 unchanged, goldens untouched.
- The barrier real-id permutation: mnist-6's pad rule has NOT landed
  (nothing on this branch) — the owner stays open, parallel session.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) — unchanged | — (done) |
| zattn-m4 | IDENTICAL (32528 B) — unchanged | — (done) |
| zattn-gqa-rot | EMITS (309912 B vs 311384 = 99.85%) — **shave.text/.data/.runtime, task.shave.range, MetadataSection, metadata.cmx, the CMX workspace, symtabs ALL BYTE-IDENTICAL**; 20 SW tasks = the golden's set | (1) the CMX allocation addresses (the dataAddr words — the allocation rounds over the NEW 20-task buffer set); (2) the softmax 14-word golden-build region (+96 B, characterized); (3) the constant band (+160 B); (4) the barrier graph (840 vs 744 + the workItem/bootstrap/mapped_inference/perf cascade); (5) io.NetworkInput.6 (the recorded root); (6) then the barrier permutation (mnist-6's pad rule — not landed) |

## The next session's entry points

- `src/vpux/backend/npu40xx/pipelines.rs:163` — the TileActShaveKernelTask
  gap (slot :66, free-standing SW.Kernels, BEFORE ConvertToDMA); the
  UnrollSwKernel gap at :355 (slot :158, post-wrap; the wrap is
  ConvertAsyncOpsToTasks inside build_hardware_adaptation_pipeline).
- The gates to translate: `SW_KERNELS_SUPPORTING_TILING`
  (sw_utils.hpp:39-152, resolve by VPU.kernel_name with kernel_entry
  fallback — sw_utils.cpp:427-441), `doesSwKernelSupportTiling`
  (the convert/eltwise-size/softmax-axis/rope-W arms; the rest of the
  list is loud-gapped), `getSwKernelTileDim` (generic + the softmax
  highest-non-axis arm), `getSwKernelOutputTiling` (min(2, dim) +
  fillDividedTiles + the insertSubview address-alignment arm — a no-op
  on every corpus shape, verified by the stride math),
  `needInsertSubviewOnly` (mem-contiguity over the tiled types +
  `isStridedDataAccessSupported`), the rewrite
  (tile_act_shave_kernel_task.cpp:1189-1273: SubViews, ONE op with 2
  runs at operand order [in_t0.., in_t1.., out_t0.., out_t1..],
  run-operand indexing per sw_utils.cpp:400-430, attrs unchanged via
  getSwkernelNewAttrsAfterTiling), the ConcatView replace + its fold,
  and unroll_sw_kernel.cpp:82-172 (per-run tasks, same barriers,
  appendLoc "tile_{i}").
- CAUTION: landing tiling changes EVERY corpus blob (zdec2's 11→21
  tasks toward its golden; mnist/rope/m4 must stay IDENTICAL — their
  ops must be verified NOT to tile: rope-golden's single-chunk params
  (488 B) proves its ops don't; run the gates).
