# vpux stage32-gqa7 (2026-12-01, branch stage32-gqa7) — the FINAL closing session for gqa-rot: TWO owners CLOSED (the softmax packed-attrs — shave.params at the golden's EXACT size with its relas IDENTICAL; io.NetworkInput.6), the compile-perf gate GREEN at 0.50x, and the remaining 1472 B driven to THREE precisely-pinned interlocked roots (the spilling cascade, the scheduler's task order, the const relocation) — gqa-rot at 309912 of 311384 B

THE MISSION: (1) re-emit under the merged master, (2) close the
remaining owners in dependency order (the CMX allocation addresses,
the barrier graph, the constant band, io.NetworkInput.6), (3) THE
GATE `the_gqa_full_blob_diff` → IDENTICAL.

(1) landed (the re-emission measurement: the merged zdec8 master did
NOT change gqa's blob — 309912 B, UpdateSwKernelParams wired but not
firing, see (a)); (2) closed TWO of the five named owners
(io.NetworkInput.6 fully; the softmax region — the "+96-B floor" —
fully); (3) is NOT asserted — the remaining diff census is pinned
below with the three roots, each traced to its reference source and
each a session-scale translation on its own.

## (a) THE SOFTMAX PACKED-ATTRS LANDED ON gqa (commit 1) — shave.params at the golden's EXACT 6320 B

The merged zdec8 master carries UpdateSwKernelParams, but on gqa it
never fired: the pass's family gate keys on `getSwKernelEntryName`,
which (sw_utils.cpp:436-461) resolves the builtin func's
**`VPU.kernel_name`** attr FIRST — the LAYER name, getKernelImpl's
third tuple member — and only falls back to `VPU.kernel_entry`. For
gqa's mask-aware softmax those differ: kernel_name = "softmax"
(getKernelImpl :1008-1010's triple), kernel_entry =
"softmax_inner_mask_aware". zdec8's translation read kernel_entry
only — right for zdec2 (both attrs are "softmax" there), silently
wrong for gqa.

Translated 1:1 (the same rule tile_act_shave_kernel.rs's
kernel_name_of already carries): the pass now fires, gqa's two
softmax run-attrs rewrite to the generateVpuipSoftmaxAttr packed
dims/strides form, the two softmax chunks grow 192 → 240 B, and
**shave.params is at the golden's EXACT 6320 B with
rela.shave.params.symtab IDENTICAL**. The gqa6 report's "+96-B
golden-build-vs-checkout divergence floor" is CLOSED — the zdec8
correction confirmed for gqa; the gqa6 §(e) attribution is retracted.
The remaining shave.params content diffs are the dataAddr words alone
(the CMX allocation owner, root 2 below).

## (b) io.NetworkInput.6 CLOSED (commit 2) — UpdateELFSectionFlags

The golden's io.NetworkInput.6 (the 4-B input no DMA reads) carries
flags 0x200003 while every DMA-fetched input carries 0x20200003. The
owner is `UpdateELFSectionFlags` (update_elf_section_flags.cpp:53-90):
the DDRMemoryAccessingOp loop ORs VPU_SHF_PROC_DMA into every ALLOC
section a DMA op accesses. Our emitter hardcoded 0x20200003 for every
input — coincidentally right for every DMA-read input. Now computed
from the final graph's DMA accessor set (every `*DMA` task's src
resolved through task_sections::resolve_addr). First regression
catch: mnist's input-0 reader is a **ConvertDMA** — the accessor match
must be the whole DMA op family, not the NNDMA/Gather/Fetch list
(tests/mnist7_ioflags.rs pins it).

## (c) THE gqa vpux-diff output (the deliverable, at HEAD)

```
DIFFER: a=309912 bytes b=311384 bytes, first divergence at file offset Some(352)
  [ 4] buffer.Constant.0.constant   DIFF a=8768  b=8928   (+0)     root 3
  [ 7] shave.params                 DIFF a=6320  b=6320   (+1)     root 2 (dataAddr words ONLY)
  [ 8] program.managedBarrier       DIFF a=840   b=744    (+0)     root 1
  [10] task.shave.invocation.0.0    DIFF a=1920  b=1920   (+92)    root 1 (barrier masks)
  [11] task.dpu.invariant.0.0       DIFF a=2112  b=2112   (+68)    root 2
  [12] task.dpu.variant.0.0         DIFF a=1344  b=1568   (+30)    root 1
  [13] task.dma.0.0                 DIFF a=6272  b=6272   (+248)   roots 1+2
  [14] task.dma.0.1                 DIFF a=2240  b=1568   (+116)   root 1 (29 vs 26 NNDMA)
  [17] program.workItem             DIFF a=256   b=960    (+128)   root 1
  [18] program.bootstrap            DIFF a=140   b=64     (+4)     root 1
  [20] program.mapped_inference     DIFF a=2432  b=2432   (+336)   root 1
  [22] perf.metrics                 DIFF a=320   b=320    (+16)    root 1
  [45-49] the dma/workItem relas    DIFF                    root 1
  BYTE-IDENTICAL: MetadataSection, shave.text (156512), shave.data,
    shave.runtime, task.shave.range.0.0 + its relas, PlatformInfo,
    metadata.cmx, the CMX workspace, nnrt_config, both notes,
    compiler.hash, compatibility_string, EVERY io section incl.
    io.NetworkInput.6, all three symtabs, rela.shave.params.symtab
```

## (d) THE THREE ROOTS — each pinned to reference source + ground truth

**THE ORACLE UPGRADE**: the staged reference developer build (the
refdump staging) re-run on gqa reproduces EVERY golden section
byte-for-byte (only info.compiler.hash — build identity — and a
DDR.0-size quirk differ): /tmp/opencode/gqa7/ref2.blob is a full
section-level ground truth, and the LOG_TRACE run
(/tmp/opencode/gqa7/trace.log, 17658 lines) pins the scheduler.

**ROOT 1 — the task order/count (the scheduler + spilling cascade).**
Our task inventory: 29 NNDMA + 20 SW + 6 NCE + 2 PermuteDMA +
2 GatherDMA + 2 FetchDMA + 1 SyncDMA = 62 tasks; the reference's
(gqa-apb-entry.ir): **26** NNDMA (59 total) — we have THREE extra
NNDMA, and the task ORDER diverges right after the start barrier
(we front 13 consecutive NNDMA; the reference fronts 11, then
interleaves compute). Downstream: managedBarrier (840 vs 744),
dpu.variant (1344 vs 1568), dma.0.1 (2240 vs 1568), workItem (256 vs
960), bootstrap, mapped_inference, perf, the relas. The spilling
subsystem is IN this root: the reference SPILLS 4 SDPA buffers to DDR
(buffer.DDR.0 = 8320 B in the golden; ours = 0 — our
FeasibleAllocation's spilling arms are the recorded corpus-unreached
surface; feasible_allocation.cpp:802-839 +
core/feasible_memory_scheduler_spilling.hpp: optimizeDataOpsSpills /
removeComputeOpRelocationSpills / removeRedundantSpillWrites /
insertSpillDmaOps). The prefetch barrier limit IS already translated
(feasible_memory_scheduler.rs:971) — the order divergence needs the
full round-by-round walk of our scheduler against the trace.

**ROOT 2 — the CMX allocation (the FeasibleAllocation slot map).**
The golden dataAddr = 0x40200000 + the DeclareBuffer byte_offset
(pinned: Subtract_462_6 @104576 → 0x40219880). Our slot map (37
buffers) vs the reference's AFTER-FeasibleAllocation table (42):
many offsets MATCH (98368/99392/98880/100416/101440/102464/...), but
(a) the FIVE [4,1,1,128] scatter buffers are absent from our graph's
CMX declares, (b) the liveness-reuse addresses (100032×3, 100096×3,
100160, 100224, 100544, 100608×2, 100672, 101248, 102400, 103424,
104512×3, 104640×2, 105664, 105920×3, 106944, 110016) are unbuilt —
our allocator does not reproduce the reference's best-fit-over-gaps
reuse on this graph (mnist5's closed form covered the simpler
mnist-12 liveness). Ground truth: /tmp/opencode/gqa7/feasible-AFTER.ir
+ the trace's mark-alive/dead sequence.

**ROOT 3 — the constant band (the const relocation).** The
reference's 8928-B band = ALL ELEVEN DMA-read consts in
const.Declare IR order, materialized at FINAL types (decoded:
Select_561_14 zero @0x0, Select_561_15 -inf f16 @0x40, Add_466 si32
@0x80, Greater f16 @0xc0, Add_557 si32 @0x100, SDPA_19 zeros 3072,
Subtract -3 @0xd40, the 256+2048 tables, SDPA_23/24 zeros 3072+96).
Ours (8768 B) = the NCE weight chains alone (task_sections'
constant_data walks only NCE tasks) — the Select 2-B pair and the
Greater 8-B consts are read by DMAs in our graph too but never
emitted, our Greater is duplicated (2×8 B vs the reference's ONE —
the tiled runs share one const), and our declare ORDER differs
(ours: Subtract, position_ids, vert, Greater×2, Select×2, ...). The
band order is itself downstream of root 1's IR reorder.

## (e) THE COMPILE-PERF GATE — GREEN

the_gqa_compile_perf (the m4/rope/mnist protocol: 2 warm-ups, 5 runs,
median vs the reference's own 0.089 s from zattn-gqa-rot.result.json):
**runs [0.0435, 0.0447, 0.0449, 0.0458, 0.0463], median 0.0449 s =
ratio 0.50**, far inside the one-sided ≤ 1.2 gate. (The 8.3-ms-vs-
89-ms precedent class — we are ~2x FASTER than the reference.)

## (f) The honest state

- **THE GATE is NOT asserted** — 309912 B vs 311384 B. the_gqa_state_pin
  (non-strict) lands instead: the byte-identical section set, the
  exact-size set (shave.params 6320, invocation 1920), and the
  remaining-owner census — every future session's regression floor.
- rope (66224) + m4 (32528) + mnist (86000) FULL-BLOB BYTE GATES
  IDENTICAL after every commit; zdec8/gqa3/gqa4/gqa5 gates green;
  980 tests green (the KNOWN inherited zdec6 compile-perf gate the
  only red — load-sensitive, documented red on the inherited HEAD);
  fmt clean; `zeolite blob` sha256 795525b2…c96 unchanged; goldens
  untouched; every cargo invocation through scripts/build-sem.sh.
- The next session's entry points, dependency-ordered:
  1. ROOT 1 first (it reorders everything): the spilling translation
     (feasible_memory_scheduler_spilling.hpp — the 4 SDPA DDR spills
     + insertSpillDmaOps) and the round-by-round scheduler walk
     against /tmp/opencode/gqa7/trace.log (the mnist5 method at gqa
     scale); then the 3-extra-NNDMA hunt inside the reordered graph.
  2. ROOT 2: the liveness best-fit reuse over the gap list (the
     reference's 42-buffer table is the pinned target) + the scatter
     buffer set.
  3. ROOT 3: the constant band = all DMA-read consts in declare
     order (extend task_sections' constant_data beyond the NCE
     chains) + the Greater const dedup.
  4. Then THE GATE: flip the_gqa_state_pin to the asserting
     the_gqa_full_blob_diff.

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) | — (done) |
| zattn-m4 | IDENTICAL (32528 B) | — (done) |
| mnist-12 | IDENTICAL (86000 B) | — (done) |
| zdec2 | 854488 B (its own session's remainder) | the zdec9 session |
| zattn-gqa-rot | EMITS (309912 of 311384 B; shave.text/.data/.runtime, task.shave.range + relas, MetadataSection, metadata.cmx, the CMX workspace, the symtabs, io.NetworkInput.6, rela.shave.params ALL BYTE-IDENTICAL; shave.params + invocation at EXACT golden sizes) | ROOT 1 (spilling + scheduler order) → ROOT 2 (allocation reuse) → ROOT 3 (const band) → THE GATE |
