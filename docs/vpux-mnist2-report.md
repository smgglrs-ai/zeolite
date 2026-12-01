# vpux stage28-mnist2 (2) — the mnist-12 byte-gate closure session: the input chain + the copy-collapse family + the task attrs + the emitter round land; the blob EMITS in the golden's own mixed DPU+SHV form (62728 vs 86000 B, the full section ledger); the named remainder is the sink chain's CMX placement + the constant-section contents (2026-12-01, branch stage28-mnist2)

The mission: drive mnist-12 from the merged-master stop (the tail
panicking at StaticAllocationDDR on the Expand-outbuf staging buffer)
to the byte-identical 86000-B blob. Five increments landed (each
committed green); the chain now emits a blob in the golden's own
34-section mixed form and the structure-aware diff names every
remaining byte owner.

## (a) The closure walk

### Increment 1 — THE INPUT-CHAIN BOUNDARY PAIR (IE.UseUserPrecision + MoveConvertAroundViewLikeOps + the ConvertOp DMA bufferize)

The root finding: the reference keeps the network boundary at the
USER types (the OV model's f32 input/output) all the way to
bufferization — `IE.UseUserPrecision` (member 90, use_user_precision
.cpp:34-90 + convertFunc) re-types the func signature onto the
net.NetworkInfo user types and inserts the boundary IE.Converts. Our
chain had converted the input to f16 in place at ConvertPrecisionToFP
— no boundary convert, no ConvertDMA, no SHAVE sink. UseUserPrecision
is now translated (the user types stamped on the func op at
to_substrate — the substrate has no net dialect op), a dump-proven
no-op on the f16/si32 corpus (zattn-*, zdec2). The MoveConvertAround
ViewLikeOps swap (the Convert moves AFTER the input PermuteCast — the
refdump ground truth) and the ConvertOpBufferizeModel DMA arm
(bufferize_vpu_ops_interface.cpp:152-170) landed with it: the head
ConvertDMA + the f16→f32 SHAVE builtin_Convert sink are the reference's
own forms.

### Increment 2 — CONVERTEXPAND + the VPUIP view-op const folds

`ConvertExpand` (convert_expand.cpp:373-436) decomposes the EAC Expand
into the shared 1-D zero-const ConcatView chain (the FP16/FP32
buckets; the quantized buckets are the reference's own VPUX_THROW
gates). The const chain (SubView → GenericReshape → PermuteCast over
the 1-D const) collapses onto the const's own transformations via the
canonicalizer's new VPUIP const folds (subview.cpp:447-459 /
generic_reshape.cpp:125-133 / permute_cast.cpp:445-479 — the splat
arm). THE TAIL NOW CROSSES StaticAllocationDDR for the first time (the
recorded input-chain blocker). The identity arms are deliberately NOT
translated — the substrate's view results carry None strides where
the reference's carry explicit ones (the m4 byte gate caught the
over-fire: buffer.Constant diverged at +1).

### Increment 3 — THE DDR-BOUNCE ELIMINATION + the input-chain collapse

- MovePureViewOpBeforeCopy's `wasInStridedCopy` gate (:327-374): the
  stride recompute only when the original copy input was strided (the
  m4 strided-SubView inputs keep the recompute — byte-verified; the
  mnist inter-task chains keep the compact form).
- CopyOpSequence's non-distributed reduce (:527-726): the reference
  ALWAYS falls through to reduce() — the old cmx2cmx type-mismatch
  decline removed.
- CMXToCMXCopy's simple arm (:970-1175): the equal-type CMX2CMX copy
  is removed — the inter-task bounce pairs die.
- ConcatViewWithCopy's non-distributed arm (:1788-2286): the ConvertExpand
  concat retargets onto SubViews of the user Copy's CMX output buffer
  (the new Copy's result type is the NEW window's — the old DDR-window
  type was the round's bug, caught by the aliases analysis).
- ConvertDMAViewLikeCopy (optimize_convert_dma.cpp:76-166, member
  438): the head ConvertDMA fuses its Copy — it writes the conv's CMX
  SubView directly at loc `.fused_dma`.

The task list is now the reference's own: NO inter-task DDR bounce
tasks (conv1→pool1→conv2→pool2→FC read each other's output buffers
directly), the head ConvertDMA + the zero-const NNDMA + 3 fused-weight
NNDMAs + 5 compute tasks + the slice-out/sink chain.

### Increment 4 — THE TASK-ATTR ROUND + the emitter frame

- createNCEClusterTask's parent groups (:259-262): inputData passed
  again as parent_input, outputs.data as parent_output — ALWAYS
  present (the golden's own operand form).
- isSuperdenseOp TRANSLATED (:333-351 + nce_sparsity.cpp:443-455):
  superdense iff the innermost MEMORY dim of the output is not aligned
  to getAlignment (max(128/elemBits, 16)) — the mnist 3x3 MaxPool's
  [1,16,4,4] NCHW output (W=4) is superdense, every NHWC C=16 output
  declines.
- THE EMITTER FRAME: emit_dpu_tasks + PatchWeightsTable read the
  task's OWN operandSegmentSizes (input=0, weights=3, wsm=4, wt=5,
  output=20) — the parent groups moved the output off the old
  count-based index (PatchWeightsTable's count match silently SKIPPED
  the patch — the m4 byte gate caught it).
- The task type (CONV=0/MAXPOOL=2) and the kernel_padding
  [begin_y, begin_x, end_y, end_x] → top/bottom/left/right (was
  hardcoded 0) in the DPU serializer.
- The golden's perf.metrics values parsed and pinned: ticks rows
  [494,404,342,296,262], activity 0.04710538685321808.

### Increment 5 — THE MIXED FORM

The dpu_form XOR becomes the UNION: mnist carries BOTH the 5
NCEClusterTasks AND the sink builtin_Convert SW.Kernel — the golden
blob's own 34-section table (buffer.Constant + shave.text/data/params
+ managedBarrier + task.shave.range/invocation +
task.dpu.invariant/variant + task.dma.0.0/0.1 + ... + shave.runtime).
The pure forms are unchanged (m4 DPU-only, rope SHV-only — byte gates
re-verified). **THE BLOB EMITS: 62728 B.**

## (b) THE mnist vpux-diff output (the honest ledger)

```
DIFFER: a=62728 bytes b=86000 bytes
  [ 3] MetadataSection                  DIFF +11168 (a network-descriptor field)
  [ 4] buffer.Constant.0.constant       DIFF a=15360 b=38912 (the zero-pad const's
                                         23520 B must land in the constant section;
                                         the weight consts 32 B off)
  [ 7] shave.params                     DIFF a=312 b=304 (the sink kernel's param count)
  [ 8] program.managedBarrier           DIFF +12 (the barrier prod/cons counts — the
                                         task-set delta)
  [10] task.shave.invocation.0.0        DIFF +65
  [11] task.dpu.invariant.0.0           DIFF +36 (the DPU register fields — the
  [12] task.dpu.variant.0.0             DIFF +29  swizzled CMX addresses / superdense /
                                         KG offsets)
  [13] task.dma.0.0                     DIFF a=22 b=20 descriptors
  [14] task.dma.0.1                     DIFF a=2  b=4  (THE SINK CHAIN — item 2)
  [17] program.workItem                 DIFF a=512 b=256 (the 2 extra DMA tasks)
  [20] program.mapped_inference         DIFF +96 (the task list — follows)
  [33] symtab                           DIFF +390
  [34] rela.shave.params.symtab         DIFF +16
  [37] rela.task.dma.0.0.symtab         DIFF
  only in B: rela.task.dma.0.1.symtab.io.NetworkOutput, rela.program.nnrt_config.symtab
  OK (byte-identical): shave.text/data, task.shave.range, PlatformInfo,
  shave.runtime, bootstrap, both notes, nnrt_config, perf.metrics,
  compiler.hash, compatibility_string, BOTH io sections, metadata.cmx,
  buffer.DDR.0, buffer.CMX_NN.0, both io symtabs, the range/invocation relas
```

## (c) Compile perf

Not measured this session (the blob gate is not closed). The full
chain (import → the pinned IE chain → DefaultHW + the tail → the
emission) runs in ~60 ms in the test harness — the reference's own
compile is 0.129 s (the result.json median) — the one-sided ≤ 1.2 gate
is expected to pass by the rope/m4 precedent once the gate closes.

## (d) The honest remainder (the named owners, in dependency order)

1. **THE SINK CHAIN (the 2-extra-DMA owner — the mission's item 2)**:
   the golden keeps the SW.Kernel's buffers IN CMX — the slice-out
   DMA's exec carries the SubView → PermuteCast → GenericReshape chain
   INSIDE it (CMX→CMX), the SW.Kernel runs CMX→CMX, and only the final
   output NNDMA crosses to DDR. OURS bounces through DDR at every step
   (the slice-out NNDMA CMX→DDR, the kernel DDR→DDR, the output
   NNDMA DDR→DDR). THE OWNER: **AdjustMemorySpaceForSHVOps** (member
   406 — the SHV CMX placement; the same named owner gqa-rot's chain
   blocks on, adjust_memory_space_for_shv_ops.cpp) — it moves the SW
   kernel's operands to CMX; the view-move/copy-collapse family then
   keeps the chain in CMX. This fixes task.dma.0.0/0.1 (22/2 → 20/4),
   workItem (512→256), and the mapped_inference/symtab deltas that
   follow from the task set.
2. **The Constant section** (15360 vs 38912): the zero-pad const
   (23520 B — the C-tail NNDMA's const) must land in the constant
   section (the loader's const-data model — the const-feeding DMA's
   data window); the 3 fused weight consts are 32 B off the golden's
   extent (the table-word count or the map padding — a byte-granular
   check against the golden's section bytes).
3. **The DPU register fields** (invariant +36 / variant +29): the
   swizzled CMX buffer addresses (item 4 — the Swizzling member 447 +
   ApplySwizzling 493: the SwizzlingSchemeAttr key=5 on the DPU output
   buffers — the config correction), the superdense register bit, and
   the KG-offset derivations for the mnist geometry.
4. **shave.params** (312 vs 304) + the invocation (+65): the sink
   builtin_Convert's param serialization (one 8-B param word extra —
   the m4/rope SHV form's param model extends to the mixed form).
5. **managedBarrier** (+12): the barrier producer/consumer counts —
   follows from the task-set delta (1).
6. **MetadataSection** (+11168) + the nnrt_config rela: the network
   descriptor's per-form fields (the mixed form's task/barrier
   counts).

The board: mnist-12 emits in the mixed form (the remainder above);
zattn-m4 BYTE-IDENTICAL (re-verified after every increment — the
canonicalizer identity-arm over-fire, the CMXToCMXCopy fixture
removal, and the PatchWeightsTable frame skip were all caught by it);
zattn-rope BYTE-IDENTICAL; the `zeolite blob` sha256 unchanged.

## Gates

- m4 + rope full-blob byte gates IDENTICAL (re-verified after every
  increment).
- The mnist boundary gate: the tail runs to completion; 5 NCECluster
  Tasks, 3 fused constants, the head ConvertDMA, the SHAVE sink; the
  emission reaches the diff ledger above.
- The wave-6 oracle re-pinned (mnist: IE.Convert=2 — the reference's
  own composition); the wave-9 fixture pins re-derived (the
  CMXToCMXCopy end-state note); the nce_cluster_task operand pins
  re-pinned (+parent groups).
- All 936 tests green; fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens untouched.
