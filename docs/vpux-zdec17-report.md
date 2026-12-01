# vpux stage36-zdec17 (2026-12-01, branch stage36-zdec17) — THE RoPE-STAGING CLUSTER LARGELY CLOSED: both DMA sections + rela.task.dma.0.0 + program.mapped_inference + perf.metrics now BYTE-IDENTICAL (the zdec16 report's §(c) diff set of 5 sections reduced to a 5-section remainder with different owners); the zdec2 blob stays SIZE-IDENTICAL 852248 = 852248

THE MISSION: close zdec16's final root-cluster (the RoPE staging —
the 8×128B-at-stride-256 cache reads, the 3-D rope-output writes, the
six DDR staging addends, the four invariant CMX pointers, the two
barrier consumer counts) toward `the_zdec2_full_blob_diff` →
IDENTICAL.

## (a) THE STAGING-FORM BISECT + FIX (the cluster's roots, each 1:1)

The bisect instrument: `scripts/vpux-refdump.sh` at the pass rungs
(the full-pass dump + targeted AFTER-dumps at OneShotBufferize,
OptimizeCopies, MovePureViewOpBeforeCopy, ConvertTransferOpsToDMAs —
each copied to /tmp/opencode/zdec17/ immediately, the shared refdump
path gets overwritten). The reference's own IR pinned every form.

1. **bufferize_split's SubView type** — THE flat-1024 root. The
   reference's `createSubviewOp` (bufferize_vpu_ops_interface.cpp:60)
   passes `outType` ONLY to the distributed fixup;
   `SubViewOp::create` INFERS the result type via `inferReturnTypes`
   → `extractViewTile` (subview.cpp:252) — the window KEEPS the
   source's strides: the reference's split of the [8,128] rope
   staging is `%Split_13 = SubView ... [8,128] to [8,64] {strides =
   [128, 1]}` (OneShotBufferize-AFTER, dump-pinned). OURS passed the
   SPLIT's compact result type — the same judgment bufferize_slice
   already carried, missed in the split. With the strided window, the
   downstream GR/PermuteCast stride repairs compose the golden's
   forms ([1024,128,64,1] rope_k, [1024,1,128,64] .to_maxpool) and
   the emitter's reduceDimsForDma derives the golden's
   8×128B-at-stride-256 reads — **[17][18][28][29] byte-identical**.
   The DDR staging alloc sizes change with them and the linear scan
   packs at the golden's offsets — **the six addends
   (1024/2064/5120/6160/8320/128) + rela.task.dma.0.0.symtab
   BYTE-IDENTICAL**.
2. **The PermuteCast stride update** — the reference runs
   `updateStridesForReshape` for the PermuteCast arm TOO
   (move_pure_view_op_before_copy.cpp:361-363 — ONE arm for
   GenericReshape AND PermuteCast; there is no applyPermOnStrides).
   Our mem_perm-permutation form normalized size-1 dims to the
   ELEMENT stride ([1,1,128,1] on the .to_maxpool chain) where the
   reference composes [1024,1,128,64] — the compact back-fill on
   size-1 dims (inferReshapeOutputStrides' StrideReqs::compact,
   reshape_utils.cpp:106-162) that keeps the reduceDimsForDma walk
   compact through the size-1 dim.
3. **resolve_addr's RELOC addend** — the SubView byte offset now
   rides the reloc addend (the rope staging's second-half window
   [0,64] over the [8,128] DDR alloc = +128 B — the golden's 8320/128
   addends). The former discard was pinned when every corpus reloc
   window sat at its section base.
4. **The unrolled-kernel result-index alias** — unroll_sw_kernel
   CONCATENATES the tiles' operand lists (the rope kernel: 8 operands
   = 2 tiles' [x, cos, sin, out]); `operands.last()` picked the LAST
   tile's buffer for EVERY result (the layer-0 rope_q PermuteDMA src
   +1024). Now result i → output_buffs[i] (the LAST n_results
   operands, AttrSizedOperandSegments ops.td:1135).
5. **The THIRD transaction dim SERIALIZED** — dma_64_bit_word_14/15
   (types.td:949-973: dim_size_src_2 @+112, dim_size_dst_2 @+116,
   stride_src_2 @+120, stride_dst_2 @+124, the same minus-one
   encoding) from getDMATransactionConfigFromTransaction's config[2]
   (dma_transaction.cpp:122-144 — the pattern's third-from-inner dim
   + second-from-inner stride). The golden's rope_q PermuteDMA dst
   pattern [8,2,128]/[2048,128,1024] writes 7 and 128 — **task.dma.0.1
   ALL 9 descriptors BYTE-IDENTICAL** (was 4 diff bytes at +116/+124).
6. **The shave-params tensor resolver DELEGATED** to the shared
   resolve_addr (the ZDEC8 comment's named delegation, landed): the
   local walk knew DeclareBuffer/SubView/NNDMA/SW.Kernel but NOT the
   GenericReshape/PermuteCast/NCEClusterTask chains — the rope
   kernels' X inputs resolved to 0 where the golden carries
   0x4022a140/0x4022a540 — shave.params +128/+512 CLOSED.
7. **The OOO model's input gate** (dma_out_of_order_optimization
   .cpp:141-147): only DIRECTLY buffer-typed inputs are
   overlap-checked (`getDefiningOp<DeclareBufferOp>` — a view chain /
   an NNDMA result / a const is NOT walked; the task goes OOO
   unconditionally) + the overlap arm CLEARS the queue (:168-170).
   Our resolver-walked in_win made the pv-table loads ([30]/[32],
   ConcatView-defined over the staging NNDMA) in-order where the
   golden is OOO — **task.dma.0.0 ALL 38 descriptors BYTE-IDENTICAL**.
8. **The MMI's initial_barriers.count = BootstrapBarriersCount**
   (add_bootstrap_barriers.cpp:36-61 — the DISTINCT physical ids
   among the ConfigureBarriers, the golden's 16, NOT the total 49) —
   **program.mapped_inference BYTE-IDENTICAL**.
9. **The zdec2 perf input CORRECTED** in the zdec17 harness: the
   golden's own perf.metrics rows (ticks 2254/1844/1560/1352/1193,
   activity 0.037824519 = 0x3d1aede2, decoded from the golden blob).
   The zdec8/zdec11 harnesses had pinned the ROPE rows ([175,143,...]
   — a copy-paste the zdec16 report's "perf.metrics byte-identical"
   claim could not have been made against) — **perf.metrics
   BYTE-IDENTICAL** with the correct rows.

## (b) THE CASCADE (what dropped out of the diff)

Sections now BYTE-IDENTICAL that were in the zdec16 §(c) set or the
merged-HEAD set: **task.dma.0.0** (all 38 descriptors),
**task.dma.0.1** (all 9), **rela.task.dma.0.0.symtab**,
**program.mapped_inference**, **perf.metrics** — plus
**task.shave.invocation** moved +92 (its own remaining root, below).

## (c) THE zdec2 vpux-diff (the deliverable, honest form)

```
DIFFER: a=852248 bytes b=852248 bytes, first divergence at file offset Some(2081)
  [ 7] shave.params                     DIFF 6344=6344, first payload divergence at +Some(2257)
  [ 8] program.managedBarrier           DIFF 1176=1176, first payload divergence at +Some(198)
  [10] task.shave.invocation.0.0        DIFF 2016=2016, first payload divergence at +Some(92)
  [11] task.dpu.invariant.0.0           DIFF 8096=8096, first payload divergence at +Some(1477)
  [12] task.dpu.variant.0.0             DIFF 5152=5152, first payload divergence at +Some(253)
  [36] rela.shave.params.symtab         DIFF 2976=2976, first payload divergence at +Some(1072)
```

NOT IDENTICAL — 40 of 46 sections byte-identical (the whole constant
band, workItem, BOTH dma sections, BOTH dma rela sets, the bootstrap,
the shave runtime/range, dpu.variant's SIZE, mapped_inference,
perf.metrics, all the notes/symtabs). The remaining five decompose:

- **shave.params' rope-kernel dims/strides arrays** (+2257, 104 diff
  bytes over 4 chunks; rela addends +4 on 16 entries): the golden
  carries an EXTRA 1.0f word (0x3F800000) per rope chunk with the
  dims arrays starting 4 B later — the rope kernel's scalar-arg /
  params-struct serialization (kernel_params.cpp serializeCached) is
  the entry point; our X-input pointer words now match.
- **managedBarrier's two consumer counts** (+198/+558: ours 3 vs
  golden 4 on entries 8/23, pids 14/15): the golden's
  `.to_maxpool.input-0-CMX` task carries the barrier in its WAIT set
  — the staging-write → OOO-read dependency the async-deps surface
  owns (our task UPDATES pid 14 where the golden's form waits on it).
- **task.shave.invocation** (+92-class fields): ours writes small
  offsets (6/12/18…) where the golden writes absolute DDR addresses
  (0x402112e0 + n×0x60) — the invocation's barrier-config DDR
  pointer form.
- **dpu.invariant's four rope-buffer CMX pointers**
  (0x18500/0x19c00/0x18d00/0x2b000 vs golden
  0x18400/0x19400/0x18c00/0x2a800) + dpu.variant's eight — the CMX
  allocation cascade of the rope/attention buffers (the linear-scan
  placement of the strided rope buffers).

## (d) PERF

- **zdec2 compile**: 0.1604-0.1625 s median — the zdec6 gate (bar
  0.1236) FAILS, but this is a PRE-EXISTING merged-HEAD regression,
  baseline-reproduced this session: 0.1876 s at cc330e3 WITHOUT these
  changes; gqa14(2) alone 0.1223 s PASS; the zdec16-tip pass-time
  profile is the SAME ~0.10 s sum (FeasibleAllocation 0.015,
  SparsifyWeights 0.011, canonicalizers ~0.005×6, cse ~0.0036×3) —
  the regression is the zdec16+gqa14 MERGE composition, not this
  session's changes (which IMPROVE it 0.1876 → 0.16). Attributed,
  honestly not fixed — the next session's entry point alongside the
  five sections.
- rope/m4/mnist compile gates green (vpux_gate_check 7/7).

## (e) THE HONEST STATE

- **rope**: blob IDENTICAL (66224 B) — green, pre- and post-fmt.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green.
- **gqa**: not re-measured this session (gqa15 runs concurrently on
  the shared surface; the shared-file edits are additive with
  `// GQA RECONCILE (zdec17):` notes — the PermuteCast stride arm, the
  OOO input gate, the SW.Kernel result-index alias, the split SubView
  type). The full-suite run includes the gqa gates: 1050 green.
- **zdec2**: 852248 = 852248; the zdec16 §(c) five-section set is now
  TWO-AND-A-HALF closed (both DMA sections + the rela set +
  mapped_inference + perf) with a NEW five-section remainder whose
  owners are named above (the params scalar word, the wait edge, the
  invocation DDR pointers, the CMX alloc cascade, the pre-existing
  perf regression).
- **tests**: 1050 green, 1 failed (zdec6_dbg_compile_perf — the
  documented pre-existing merged-HEAD regression, baseline-reproduced
  0.1876 s unmodified). fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens read-only; every cargo invocation through
  scripts/build-sem.sh; nothing over 10 MB in /tmp (the probe names
  are /tmp/opencode/zdec17_*).
- **Instruments landed**: tests/zdec17_dbg.rs — the full-blob-diff
  gate with the CORRECT zdec2 perf rows, the rope-chain IR dump
  (resolve traces, SubView offsets, transaction patterns), the
  per-tail-pass snapshots, the pass-time profile, the barrier
  census/waiters probes.

## Commits (this session)

1. `zdec17 (1)` — the rope-cache 2-D reads: the split SubView
   strides + the PermuteCast updateStridesForReshape arm + the reloc
   addend; perf input corrected. [17][18][28][29] + the six addends +
   rela.task.dma.0.0 closed.
2. `zdec17 (2)` — the unrolled-kernel result-index alias + the 3-D
   transaction dim: task.dma.0.1 byte-identical.
3. `zdec17 (3)` — the shave-params resolver delegation + the OOO
   input gate/queue-clear + the BootstrapBarriersCount:
   task.dma.0.0 + program.mapped_inference byte-identical.
4. `zdec17 (4)` — this report + the TRANSLATION_PLAN stage36-zdec17
   entry.
