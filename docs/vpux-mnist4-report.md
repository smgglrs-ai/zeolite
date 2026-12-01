# vpux stage29-mnist4 — the four named owners closed + the mixed-form section frame: THE BLOB IS THE GOLDEN'S EXACT 86000 BYTES with every section size/header/symtab/strtab IDENTICAL; the remaining 11 content diffs trace to two characterized roots (the CMX allocation's liveness reuse, the barrier-graph task order); the compile-perf gate PASSES at 0.352 (2026-12-01, branch stage29-mnist4)

The mission: close mnist-12's remaining named owners (the zero-pad
const, the swizzled DPU addresses, the shave.params count, the
barrier counts) and drive the blob to the byte-identical 86000-B
gate. Five increments landed (each committed green); the blob went
62424 → 85976 → **86000 bytes** — the golden's exact extent with the
full section frame (sizes, headers, both symtabs, the strtab, the
section table, both notes, nnrt_config, perf, PlatformInfo, both io
sections, metadata.cmx, both buffer sections) BYTE-IDENTICAL. The
remaining 11 section diffs are content-only and trace to exactly two
roots, both characterized with the derivation notes below.

## (a) Per-owner closure

### Increment 1 — THE EMITTER'S DPU/DMA REGISTER MODEL (task_sections.rs)

- **reduceDimsForDma 1:1** (dma_transaction_utils.cpp:120-220): the
  old approximation collapsed one outer dim and paired the
  descriptor's stride with the wrong level. The reference's
  innermost-out walk accumulates EVERY compact dim (the 28-vs-784
  line-count bug), and getDMATransactionConfigFromTransaction
  (dma_transaction.cpp:122-144) REVERSES the pattern then DROPS the
  outermost stride — dma_stride_1 pairs with the INNERMOST dim (the
  line stride), a 1-D pattern contributes NO stride word. The mnist
  ConvertDMA/zero-pad descriptors now carry the golden's (783, 32)
  2-D form; m4's conv-act DMA keeps (3, 32) — its byte gate caught
  the first wrong pairing.
- **The SubView byte offset** via the BASE buffer's ORDER-AWARE
  logical strides (get_strides): a dense NHWC base's C-stride is ONE
  element — the EAC C-tail SubView [0,1,0,0] offsets by 2 B (the
  golden's zero-pad dst 0x40218002, was 0x40218620).
- **nce_operand_addr's chain**: ConvertDMA, ConcatView,
  PermuteCast/ShapeCast/QuantizeCast, NCEClusterTask/SW.Kernel
  results — conv1's act_offset resolves to the EAC buffer at
  0x40218000 (the golden's 0x18000, was the CMX_BASE fallback 0).
- **The invariant list BASE**: the first task's DpuInvariant location
  (the gen's +352*inv_idx steps to each task's slot; the per-task
  location double-counted and stepped tm pad_value/invar_ptr 704 B).
- **THE VARIANT CHAIN** (dpu_variant_rewriter.cpp:68-70):
  next_sram_job_valid + the next variant's encoded slot, list order,
  last terminates.
- **kernel_pad_cfg pad_*_en CLEARED**: NO lowerToReg writer sets them
  (the pads ride the variant's IDUPadding pad_counts,
  lower_to_registers.hpp:812-826); the golden's [2,2,2,2]-padded
  convs carry 0x40208aa0 with the bits clear.
- **odu_cfg permutation + superdense mode** (configurePermuteMode +
  configureMemoryMode): NCHW → PERMUTE_XYZ=5 (the golden pool2's bits
  27-29), isSuperdenseRequired on the final output type → mode bit 18.

### Increment 2 — THE SWIZZLING PASS (the named owner, closed 1:1)

- **THE CONFIG CORRECTION**: `enableActivationSwizzling` DEFAULTS
  TRUE on NPU40XX (passes.hpp:47-48) — the wave-6 "default off"
  resolution was wrong; the golden's DeclareBuffers empirically carry
  `{swizzlingKey = 5}`.
- **SwizzlingPass** (swizzling.cpp, corpus-scoped activation arm,
  member 447 after FuseConstants): canSwizzleActivation's
  eligibility — every user of the task's result an NCEClusterTask
  (the PermuteCast-feeding pool2 and the DMA-feeding fc decline,
  exactly the golden's swizzled set conv1/pool1/conv2), the output
  buffer an allocation, rank < 5 — stamps the alloc with
  swizzlingKey=5 + alignment=32768
  (getAddressAlignmentForSwizzling(5, NPU40XX) = 16384×2). The
  weights arm declines on the corpus (constantsFused +
  _enableSwizzlingOfFusedConsts=false, E#73720).
- **FeasibleAllocation consumes the stamp**: the swizzled SIZE aligns
  up to SWIZZLING_SIZE_ALIGNMENT_VPUX40XX = 1024 (the golden's
  conv1-out slot 25600 B for a 25088-B buffer) and the key
  PROPAGATES to the DeclareBuffer (the reference's own form:
  `VPURT.DeclareBuffer <CMX_NN> [0] <131072> {swizzlingKey = 5}`).
- **The emitter's register sources**: odu_cfg swizzle_key bits 21-23
  (the golden's 0x06a20004) from the OUTPUT buffer's key; the
  variant's offset_addr swizzle_key_offset bits 6-8
  (bf_SwizzlingKeyOffsetAddr size 3 pos 6 — the golden's 0x40000153)
  from the INPUT buffer's key.
- Effect: the DPU variant section's register words are ALL
  byte-identical to the golden; conv1's output lands at 131072 (the
  golden's own slot).

### Increment 3 — THE CONSTANT SECTION MODEL (the zero-pad const owner)

- **collect_constant_slots**: every const.Declare a DMA reads gets a
  slot in buffer.Constant — DMA-TASK order, 64-B-aligned starts (the
  golden's [zero-pad 23552][conv1 1792][conv2 7680][fc 5888] =
  38912; the zero region byte-verified all-zero in both).
- The DMA src relocations carry each const's SLOT as the addend (the
  golden's addends 0/23552/25344/33024 — the old model reloc'd every
  const to addend 0, degenerate on m4's single const).
- The blob 62424 → 85976 B; the section carries the golden's exact
  extent with the zero region byte-identical.

### Increment 4 — THE SHAVE.PARAMS SCALAR ARGS (the count owner)

- The stage28-fin "separator word" was actually the KERNEL'S SCALAR
  ARG: the rope golden's word at n*40 = its RoPE mode scalar (mode=1,
  the SwKernelRun's attrs, sw_utils.cpp:321-322). The mnist convert
  kernel carries NO scalar and its dims start directly at n*40.
  emit_shave_params now serializes the SwKernelRun's attrs (one u64
  per Int arg) — rope keeps its mode word byte-for-byte, mnist drops
  the phantom +8 B: 312 → 304 B, rela.shave.params.symtab
  byte-identical.

### Increment 5 — THE MIXED-FORM SECTION FRAME + THE COMPILE PERF

- **The nnrt_config runtime rela on the MIXED form**: the
  stage28-mnist2 XOR gate (!dpu_form) dropped
  rela.program.nnrt_config.symtab whenever DPU tasks existed — the
  golden's mixed blob CARRIES it (actShaveRt, R_VPU_64 at
  shv_rt_configs.act_rt_window_base = +16, nnrt_config.cpp:97-101,
  against the shave.runtime section symbol). Gate → shv_form.
- **The sec_index replay's matching XOR bug**: the mixed form
  registers shave.runtime (index 16) but the replay skipped it,
  shifting every later index by one (the last three relas' sh_info
  one section low). Gate → shv_form.
- With both: .strtab 921 OK, the nnrt rela present, all headers
  identical — **THE BLOB IS 86000 BYTES**.

## (b) THE mnist vpux-diff output (the honest ledger)

```
DIFFER: a=86000 bytes b=86000 bytes
  [ 3] MetadataSection        DIFF +11168 (the network descriptor's name words)
  [ 4] buffer.Constant        DIFF +23553 (the KG-table CMX-relative pointers
                                + the compressed-data band — ALLOCATION)
  [ 7] shave.params           DIFF +0     (the dataAddr words — ALLOCATION)
  [ 8] program.managedBarrier DIFF +12    (the barrier prod/cons counts —
                                the barrier-graph order)
  [10] task.shave.invocation  DIFF +65    (the barrier masks — same)
  [11] task.dpu.invariant     DIFF +321   (act_offset for inv[2..4] —
                                ALLOCATION; every other register matches)
  [12] task.dpu.variant       DIFF +189   (weight_start — ALLOCATION; every
                                other register matches)
  [13] task.dma.0.0           DIFF +464   (the descriptor ORDER + the const
                                dst addresses — ALLOCATION)
  [14] task.dma.0.1           DIFF +40    (the sink addresses — ALLOCATION)
  [37] rela.task.dma.0.0.symtab       DIFF +96  (the addends follow [13])
  [38] rela.task.dma.0.0.symtab.io.NetworkInput DIFF +0 (the same)
  OK (byte-identical): EVERYTHING ELSE — .strtab, .symstrtab, both
  symtabs, shave.text/data, task.shave.range, PlatformInfo,
  shave.runtime, program.workItem, program.bootstrap, both notes,
  program.mapped_inference, program.nnrt_config, perf.metrics,
  compiler.hash, compatibility_string, BOTH io sections,
  metadata.cmx, buffer.DDR.0, buffer.CMX_NN.0, both io symtabs,
  rela.shave.params.symtab, the range/invocation relas,
  rela.task.dma.0.1.symtab, rela.task.dma.0.1.symtab.io.NetworkOutput,
  rela.program.workItem/mapped_inference/nnrt_config.symtab
```

## (c) Compile perf

**45.4 ms median** (7 runs, the m4 protocol) vs the reference's own
0.129 s (mnist-12.result.json) = **ratio 0.352 — the one-sided ≤ 1.2
gate PASSES** (pinned by tests/mnist4_dbg.rs mnist4_compile_perf).

## (d) The honest remainder — two characterized roots

### ROOT 1: THE CMX ALLOCATION (the FeasibleMemoryScheduler's liveness reuse)

The golden's layout (the ground-truth refdump's DeclareBuffers):

```
conv1-in   @98304  [98304,123392)   25088 B
conv2-w    @123392 [123392,131072)  7680 B
conv1-out  @131072 [131072,156672)  25600 B (swizzled: 25048→25600)
fc-w       @156672 [156672,162560)  5888 B
conv1-w    @162560 [162560,164352)  1792 B
pool1-out  @98304  (REUSE of the dead conv1-in slot) 6656 B
conv2-out  @131072 (REUSE of the dead conv1-out slot) 6656 B
pool2-out  @138240, fc-out @138752, sink-f16 @98304, sink-f32 @98368
```

DERIVED (verified against every golden offset):
- the allocator = **LinearScan with BEST-FIT** (Partitioner::
  chooseMinimalGap, utils/partitioner.hpp:70) over liveness intervals
  — freeDeadRanges before each allocation round, adjacent freed gaps
  merge, swizzled buffers align 32768 with size align_up 1024;
- the fresh order [conv1-in, conv2-w, conv1-out, fc-w, conv1-w] does
  NOT follow the DMA-producer event order (conv1-w's DMA runs THIRD
  but its buffer allocates LAST) — the allocation is batched per
  scheduler ROUND with sortUsedBuffers (degree = Σ DAG-out-degrees of
  the ops touching the buffer, then size, then IR pos) WITHIN each
  round, and I could not derive the round structure analytically:
  every degree variant I tried (producers-only, consumers-only, both,
  with/without the OptimizeAsyncDeps-optimized DAG) mis-orders
  conv1-w vs conv1-out. The next session should trace
  feasible_memory_scheduler.cpp's main loop (the per-compute-op
  rounds at :1800-1903, getBuffersToAllocateForOp, prefetchOps
  :1609) directly — the corpus-degenerate model is within reach.

### ROOT 2: THE BARRIER GRAPH + TASK ORDER

- Our **BarrierOptimization**'s FIFO simulation (the shared
  order_execution_tasks_and_barriers) swaps the zero-pad ahead of the
  ConvertDMA; the reference keeps [ConvertDMA, zero-pad] (the golden
  blob order). The enqueue-barrier (virtual 495) modeling in the
  simulation is the suspect — the ConvertDMA's wait set must be
  pre-satisfied exactly as the reference's BarrierInfo treats it.
- Our **WlmSplitGraphToPages** then moves the ConvertDMA between the
  fetch placeholders ([fetch0, ConvertDMA, fetch1, sync] vs the
  golden's [fetch0, fetch1, sync, ConvertDMA]) — the same simulation
  walking the per-queue fronts (the queues: DMA_NN/0 = 7 tasks,
  DMA_NN/1 = 2, DPU = 5, SHAVE_ACT = 1, UNKNOWN = 1 (the sync)).
- These own managedBarrier (+12 — the prod/cons counts), the
  invocation (+65 — the barrier masks), and the dma.0.0 descriptor
  order. The probe: tests/mnist4_dbg.rs mnist4_tail_task_order_trace
  (the ORDER CHANGED trace isolates both passes).
- The barrier-counts owner (the mission's item 4) is THIS root, not
  an independent one.

## Gates

- m4 + rope FULL-BLOB BYTE GATES IDENTICAL (re-verified after every
  increment — the DMA-stride pairing and the fetch/nnrt XOR gates
  were both caught by them).
- The mnist boundary gate (vpux_gate_check) green; the wave-6 oracle
  green (the pipeline member count re-derived 99 → 100 for the
  Swizzling entry).
- All 961 tests green; fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens untouched; every cargo invocation through
  scripts/build-sem.sh.
