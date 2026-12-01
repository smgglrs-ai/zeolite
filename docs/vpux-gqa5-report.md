# vpux stage30-gqa5 (2026-12-01, branch stage30-gqa5) — THE CASCADE MEASURED, THE SHAVE.TEXT QUESTION ANSWERED (the ordinary multi-kernel delivery, NOT the unrolled/DMA class), the multi-kernel shave delivery landed, and the mask-aware softmax chain fixed (two real bugs) — gqa-rot's blob 172648 → 293496 B of the golden's 311384

THE MISSION: re-run gqa-rot's diff under the new scheduler machinery
(stage30-mnist5's allocation rounds + task order + PrefetchDataOps),
close what remains to BYTE-IDENTICAL (311384 B), the gate
`the_gqa_full_blob_diff` + compile perf.

## (a) The cascade measurement — what the new scheduler moved

Re-emitting gqa's blob on the merged stage30-mnist5 master (no gqa5
changes yet): **172648 B, the same total as gqa4's first emission** —
but two sections MOVED and the APB-entry graph tightened:

| quantity | gqa4 (old scheduler) | gqa5 re-run (new scheduler) | golden |
|---|---|---|---|
| barriers at APB entry | 39 (5 pages 8/8/8/8/7) | **34** (8/8/8/8/2 over 5 pages) | 31 (8/8/8/7 over 4) |
| tasks at APB entry | 56 | 56 | 59 |
| program.managedBarrier | 888 B | **816 B** | 744 B |
| program.bootstrap | 148 B | **136 B** | 64 B |
| shave.params first divergence | +0 | **+1** (byte 1 = the dataAddr field — the CMX-allocation root) | — |

The shared scheduler roots (the FIFO batch, the enqueue-run model,
the DMA queue-type fix) moved the barrier/task machinery toward the
golden exactly as on mnist; the remaining barrier/task delta is now
gqa's OWN boundary-form roots (the task-count 56-vs-59 and the page
structure), not the scheduler.

## (b) THE SHAVE.TEXT QUESTION — answered

The gqa4 report sized shave.text 29.6K vs 156.5K and asked whether
the reference's section carries "the multi-kernel unrolled form —
the isLegalAndBeneficialConvertToDMA/SW-coverage class zdec6
characterized". **NO.** Decoding the golden's shave.text against the
pinned checkout's prebuild ELFs (`sw_runtime_kernels/kernels/
prebuild/act_shave_bin/*.4000xx.elf`) resolves EVERY byte: it is the
ORDINARY ShaveBinaryResources MULTI-KERNEL delivery —

```
eltwise_add               .text 0x7350  @ shave.text+0x0
convert                   .text 0x5600  @ +0x7400
rope_pairwise             .text 0x2240  @ +0xcc00
scatter_update            .text 0x0910  @ +0xf000
eltwise_greater           .text 0xc880  @ +0xfc00
convert_p01               .text 0x0ca0  @ +0x1c800
eltwise_select_p00        .text 0x5c50  @ +0x1d800
softmax_inner_mask_aware  .text 0x2ae0  @ +0x23800
section = last end 0x262e0 + the 128-B prefetch pad = 0x26360 = 156512 B ✓
```

8 DISTINCT kernels, each DeclareKernelTextOp appended at the 1-KiB
VPUX_SHAVE_ALIGNMENT (declare_kernel_text.cpp:27-29), the section
carrying the one 128-B pad — every kernel ELF present in the pinned
npu_compiler checkout (the same resource lineage the rope golden's
rope_ilv/nnActEntry fixtures pinned). The equivalent
shave.params rule (one VPUASM::KernelParamsOp per SW task, each at
its 64-B VPUX_DEFAULT_ALIGNMENT — kernel_params.cpp:61-63, the LAST
chunk un-padded, + the section pad) reproduces ALL 20 golden chunk
boundaries exactly (0x0/0x140/0x280/…/0x1740 + end 240 + 128 = 6320)
and degenerates to the single-chunk goldens (rope 360+128 = 488,
mnist 184+128 = 312).

## (c) The closure walk (3 commits)

1. **The multi-kernel shave delivery** (commit 1):
   `shave_resources::merge_kernel_sections` (the distinct-kernel
   window map in first-use order + the same 1-KiB rule for
   shave.data), `shave_params::emit_shave_params_section` (the
   per-task chunks + section-absolute R_VPU_32 relas + the per-task
   chunk offsets), task_sections threading the per-task window
   offsets into the range `text_window_base` addends and the chunk
   offsets into the invocation `kernel_args` addends, blob.rs
   emitting the merged sections. shave.text 29648 → 149392 B with
   OUR 8 kernels at the golden-rule windows (verified by re-decoding
   our own emitted blob); shave.params 392 → 6720 B.
2. **Two real bugs in the mask-aware softmax chain** (commit 2):
   - `half_to_f32` (decompose_attention.rs) computed
     `(1+mant)*2^(exp-25)` instead of `(1+mant/1024)*2^(exp-15)` —
     it read the gqa mask splat 0xFBFF as **-32768 instead of
     -65504**, so `replace_mask_fp16_min_with_inf` NEVER fired: the
     SoftMax never went mask-aware. (Found by the branch-value debug
     print: `branch1 value -32768 != -65504`.)
   - `propagate_mem_permute_through_softmax` carried the attr as
     `mask_aware` while the IE op stores `maskAware` — the
     MemPermute/SoftMax swap silently dropped it (the reference
     threads `getMaskAwareAttr` through, :93-95).
   With them: the getKernelImpl softmax arm (sw_kernel.cpp:998-1009 +
   :1344-1375 — softmax_inner_mask_aware + the threshold packed into
   padSize) and the MemRefData dimsOrder fix
   (DimsOrder::fromValue().invertedCode() — the golden's NHCW
   softmax tensors carry 0x4231, not the hardcoded identity).
   **Our softmax task's run attrs are now [0, 16841711] — the
   golden's own attrs, byte-exact** (16841711 = 0x100FBEF = the
   f16 bits of the -65504+500 default threshold + the enable bit).
   Pins updated with the honest cascade: the wave-4 stage deltas
   (decompose-attention +1 const.Declare = the minus_inf const the
   reference's own replace creates) and the wave-6 oracle
   characterization regenerated (const.Declare 7→8 across
   03c..05b).
3. The compile-perf gate: the gqa4_dbg harness re-run passes
   (8.3 ms median vs the reference's 89 ms).

## (d) THE gqa vpux-diff output (the byte-granular remainder)

```
DIFFER: a=293496 bytes b=311384 bytes, first divergence at file offset Some(352)
  [ 4] buffer.Constant.0.constant   DIFF a=8768  b=8928   (+0)     the constant band (its own root, unchanged)
  [ 5] shave.text                   DIFF a=142176 b=156512 (+29696) the KERNEL-SET delta (below)
  [ 7] shave.params                 DIFF a=6720  b=6320   (+1)     dataAddr (CMX alloc) + the softmax scalar region
  [ 8] program.managedBarrier       DIFF a=816   b=744    (+0)     the barrier real-id permutation + task graph
  [ 9] task.shave.range.0.0         DIFF a=640   b=800    (+104)   16 vs 20 SW tasks
  [10] task.shave.invocation.0.0    DIFF a=1536  b=1920   (+0)     16 vs 20 SW tasks
  [11] task.dpu.invariant.0.0       DIFF a=2112  b=2112   (+68)    the CMX address words (allocation)
  [12] task.dpu.variant.0.0         DIFF a=1344  b=1568   (+30)    6 vs 6 DPU tasks but the order differs
  [13] task.dma.0.0                 DIFF a=6272  b=6272   (+248)   address-class + order
  [14] task.dma.0.1                 DIFF a=1792  b=1568   (+16)    8 vs 7 DMA lists
  [17] program.workItem             DIFF a=256   b=960    (+128)   4 vs 15 work items
  [18] program.bootstrap            DIFF a=136   b=64     (+4)
  [20] program.mapped_inference     DIFF a=2432  b=2432   (+336)   the task-location region
  [22] perf.metrics                 DIFF a=320   b=320    (+16)
  [32] io.NetworkInput.6            DIFF (header) — the recorded root, unchanged
  + the rela sections mirroring the above
```

The shave.text remainder decomposed (our 8 kernels vs the golden's 8,
both at the golden-rule windows):

| delta | owner |
|---|---|
| we carry `reorder` (2 MemPermute SW tasks), the golden has NONE | the golden ELIMINATED its MemPermutes (33 DMA vs our 34 — the permutation absorbed into the DMA descriptors / the zdec6 isLegalAndBeneficialConvertToDMA class, here in the eliminate direction) |
| we carry 4×`convert_p01`, the golden 2×`convert` + 1×`convert_p01` | our io-copy Converts are int→f16 (p01) where the golden's 2 are the i32→i64 Gather-index materializations (generic `convert`) — the mm2conv/boundary-form roots upstream change WHICH converts exist |
| we carry 1 `softmax_inner_mask_aware`, the golden 2 | the task-count delta 16 vs 20 SW (the boundary forms) |
| we carry 2 `rope_pairwise`, the golden 4 | same |

The shave.params remainder (per-chunk, byte-granular):
1. **dataAddr = 0 on our softmax chunk's buffers** (and the address
   words everywhere) — the CMX allocation owner (mnist4 root #1's
   gqa carrier; the new scheduler landed the machinery but our
   task/buffer set differs from the golden's, so the addresses
   cannot match until the task set does).
2. **the softmax scalar region**: the golden carries
   `[0, 0x0100fbef]` (our two attrs, but as i32s) followed by 14
   more i32 words before the dims arrays — chunk-dependent
   ([2,3,4,1,1,2,2,4,4,1,1,8,8,4] vs [2,3,4,4,1,1,2,2,4,4,1,1,8,8]),
   shape-derived (the two golden softmax instances differ). Our
   chunk emits the two attrs as i64 (the rope golden's single-attr
   chunk IS 8-B, so the attr width is not uniform across kernels in
   the golden's own build) + nothing else. The 14 words are the
   precisely-characterized next target — they look like a per-mask
   shape/stride payload the golden's compiler build appended for the
   mask-aware kernel (the checkout's sw_kernel.cpp does not produce
   them — the golden's build predates it, the same class as the conv
   golden's 36-B MemRefData form recorded in shave_params.rs).
3. The chunk composition follows the task set (16 vs 20).

## The honest state

- **THE GATE is NOT asserted** — the blob is 293496 B vs the
  golden's 311384 B, and the diff is the owner table above. The
  largest single owner (shave.text, 126,864 B of pure missing
  kernel payload) is CLOSED MECHANISM-WISE: our merged section
  follows the golden's layout rule exactly (re-decoding our own blob
  finds our 8 kernels at the rule-correct windows), and the softmax
  kernel is now the golden's own variant with the golden's own attr
  words. What remains of shave.text is the KERNEL-SET delta —
  entirely upstream of the emitter (the MemPermute elimination, the
  boundary forms that change the task set 16→20).
- rope + m4 FULL-BLOB BYTE GATES GREEN through all three commits
  (re-verified after each), the mnist chain gate green, **969 tests
  green**, fmt clean, `zeolite blob` sha256 795525b2…c96 unchanged,
  goldens untouched (READ-ONLY).
- Compile perf: 8.3 ms median vs the reference's 89 ms — the
  one-sided ≤ 1.2 gate PASSES (the gqa4_dbg harness).

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) — unchanged | — (done) |
| zattn-m4 | IDENTICAL (32528 B) — unchanged | — (done) |
| zattn-gqa-rot | EMITS (293496 B vs 311384) — the shave delivery multi-kernel + the mask-aware softmax closed | (1) the MemPermute elimination (reorder → the DMA-absorbed form, the zdec6 class in the eliminate direction); (2) the boundary forms (mm2conv value-chain factoring + the seqlens Broadcast/RS family — they own the task-count 16-vs-20 and WHICH converts exist); (3) then the CMX allocation + the barrier real-id permutation (the mnist5 leftovers on gqa's own graph); (4) the softmax 14-word scalar region (the golden-build-vs-checkout divergence class) |

## The next session's entry points

- The golden's MemPermute elimination: compare our
  `23q-convert-mem-permute-to-op`/optimize-reorders products against
  the reference's — the golden has 33 DMA/20 SW/6 DPU vs our
  34/16/6; its shave.text has NO reorder window, so the 2 MemPermutes
  our chain keeps as SW kernels were folded away entirely.
- The task-set walk: the golden's SW task sequence (from its range
  code_sizes) is [add×3, convert×2, rope×4, scatter×2, add×2,
  convert, greater×2, convert_p01, select, softmax×2] vs ours
  [add×2, convert_p01×2, reorder×2, rope×2, scatter×2, add,
  convert_p01, greater, convert_p01, select, softmax] — the delta is
  upstream of the tail (the GQA decomposition's value-chain
  factoring), NOT in the task serialization.
- The params scalar region: golden chunk 18/19 words after the two
  attrs, before the dims arrays (14 i32s, instance-dependent).
