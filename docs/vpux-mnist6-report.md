# vpux stage30-mnist6 (2026-12-01, branch stage30-mnist6) — THE MNIST GATE CLOSES: mnist-12 IS BYTE-IDENTICAL TO THE GOLDEN (86000 bytes, every section); the six content diffs attributed, closed, and gated; THE FOLDED-CAST STORAGE MODEL lands (CastElemTypeAttr::moveBuffer + getValues' on-the-fly conversion)

THE MISSION: close mnist-12's final six content diffs to
byte-identical and land THE GATE (`the_mnist_full_blob_diff`).
DONE — the blob is IDENTICAL, the gate asserts it, the compile-perf
gate passes (median 0.0030 s vs the reference's own 0.129 s = ratio
0.023, the one-sided ≤ 1.2 gate), and every no-regression gate is
green (m4 + rope FULL-BLOB BYTE GATES IDENTICAL, 976 tests, fmt
clean, `zeolite blob` sha256 795525b2..c96 unchanged, goldens
untouched).

## (a) Per-diff closure

### The state at session entry (the honest correction first)

The mnist5 report's remaining-root ledger needed one correction: the
**barrier real-id permutation was ALREADY CLOSED** — the merge
1ec29c0 carried the id fix past the report (our post-tail dump
proves the golden's exact assignment: start=7, conv1w-B=6, conv1-B=5,
conv2w-B=4, conv2-B=3, fcw-B=2, fc-B=1, out16-B=0 — page 0 = EIGHT
barriers — SHV-B=9, finishing=8). The four "barrier-word" sections
still carried residual diffs with DIFFERENT roots — three separate
1:1 fixes, each pinned by the golden:

1. **The DPU invariant tail + the SHV invocation group/mask words**
   (task.dpu.invariant +0x140/0x2a0/0x400/0x560-class,
   task.shave.invocation +0x40): the staged
   `reduceWaitMaskTo8bit` rule (ELF/utils/utils.cpp:188-204) over the
   wait mask — the pinned 0x401 words replaced. The golden mnist:
   inv0 waits id 6 → 0x4001, inv1 → 0x2001, inv2 → 0x1001, inv3 →
   0x801, inv4 → 0x401 (the pinned value coincides), the SHV
   invocation waits id 0 → 0x101.
2. **pool2's tensor_size0/workload_size0** (task.dpu.invariant
   +0x448, task.dpu.variant +0x2a4): pool2 is the stride-3 3x3
   MaxPool (14→4) whose last window column ends at 12 of 14 — the
   workload's W window is back-inferred exactly like H
   (inputForOutputDim over the full output width, the halo to the
   pad counts), while the invariant's tensor_size carries the TASK
   INPUT TYPE's dims (the full [14,14] — the slab-view H only when
   the layer is H-split, preserving the oracle blobs' per-slab form;
   the golden pool2: tensor (14,14), workload (12,12)).
3. **The head ConvertDMA's cfg word** (task.dma.0.0 +0x474): the
   golden sets `conversion_cfg = DMA_DATA_CONV_FP32_FP16` (3) —
   setDMAConversionMode (dma_composer.cpp:33-51) over bits 39-41 of
   DmaConfigFields (vpu_dma_hw_40xx.h:265-305), with the
   dst-total == src-total/2 check over the transaction patterns.

### The weights-compression band (buffer.Constant, 12613 B)

The big root — and it was NOT an encoding bug in the emitters but a
**missing piece of the const model**. The reference's
`IE.ConvertOp::fold` folds a const cast into
`attr.transform().castElemType(dst)` — and
`CastElemTypeAttr::transform` is `Const::Content::moveBuffer`
(cast_elem_type.cpp:34-38): the cast **RE-TYPES the buffer**; the
bytes stay the SOURCE element's storage, and every reader converts
on the fly (`Content::getValues<T>` dispatches over
`getStorageElemType`, const/utils/content.hpp:174-213 — "convert
element type on the fly").

The substrate's fold kept the bytes but read them at the HEADER
element — three visible symptoms, one root:
- the KG word-3 bias words carried f16-misread garbage (3414.0 =
  f16(0x6AAB) = the low half of the f32 bias bits) where the golden
  carries the **un-rounded f32 bias bits** (getBiasFunc's
  `bias.fold().getValues<float>` reads the f32 STORAGE at full
  precision — nce_sparsity.cpp:43+88, byte-proven: golden w3[0] =
  0xBE256AAB = the model's exact f32);
- the compressed-weights band carried the raw f32 bytes (the EAC
  had padded them at the f16 stride) where the golden carries the
  **true f16-converted values** (getValues<f16> converts on read);
- the sparsity map was all-zero (built over the LOGICAL
  [ic][ky][kx] order) where the golden carries the per-element
  bitmap over the **MEMORY order** — generateSparsityMap's
  `inputBuffer[inStartIdx + inIdx]` iterates the storage buffer
  sequentially (get_sparsity_map.cpp:39-60); the EAC-expanded NHWC
  weights (IC innermost) carry their real values at every
  IC-stride-th buffer position (the golden's `01 00 01 00...` rows).

THE MODEL LANDED: the fold keeps the byte window + stamps
`storage_elem` (ie::create_or_fold_convert); every const fold
propagates it (reshape/reorder/subview/transpose in the
canonicalizer + optimize_reorders + propagate_transpose + the EAC
expand — the attr was being dropped by exactly those folds, found
by dumping the const state after each IE member); the reorder moves
bytes at the STORAGE granularity (memPermuteTransformation's
`getElemTypeSize(input.getStorageElemType())`,
transformations.cpp:1335-1380 — conv2's non-trivial NHWC permute of
the f32 bytes at f16 granularity was the last scrambling); and the
readers materialize: `ie::const_bytes_at_type` (the blob emission +
the sparsify read, at the FINAL type) and the bias read at the
SOURCE precision (convert_ie_to_vpu_nce's read_const_f64s). The
i64→i32 arm stays the eager low-word form (the integer cast IS the
value conversion — the zdec index consts' own pinned behavior).

### The descriptor name words (MetadataSection +11168)

The mOVResults OVNode's tensor_names[0] = "Plus214_Output_0" + its
count word: the Result layer's `output_names` xml attr
(xml_deserialize_util.cpp:1411-1419 — a Result's output tensor takes
these names; absent attr = the input tensor's names inherited) →
the result DataInfo's tensor_names (createTensorNamesAttr sorts) —
OvLayer gained `output_names`, ie.rs's build_network_info gained the
Result arm.

## (b) THE mnist vpux-diff output (the gate)

```
$ zeolite vpux-diff /tmp/opencode/mnist6/ours.blob <golden>
IDENTICAL (86000 bytes)
```

Every section, every byte — MetadataSection (19952), both strtabs +
symtabs, buffer.Constant.0.constant (38912 — the full compressed
weights band), shave.text/data/params/runtime,
program.managedBarrier (240), task.shave.range/invocation,
task.dpu.invariant (1760) + variant (1120), task.dma.0.0 (2240) +
0.1, PlatformInfo, workItem, bootstrap, both notes,
mapped_inference, nnrt_config, perf.metrics, compiler.hash,
compatibility_string, both io sections, metadata.cmx, buffer.DDR.0,
buffer.CMX_NN.0, and every rela section.

The gate lives in tests/vpux_gate_check.rs::the_mnist_full_blob_diff
(asserting IDENTICAL) with the perf gate beside it
(the_mnist_compile_perf).

## (c) Compile perf

**median 0.0030 s** (5 runs, the m4 protocol: warm cache, the full
chain read_model → import → the pinned IE chain → the DefaultHW tail
→ the blob emission) vs the reference's own 0.129 s
(mnist-12.result.json) = **ratio 0.023 — the one-sided ≤ 1.2 gate
PASSES** (the stage30-mnist5 report's 0.217 measured the pre-CSE-fix
binary class; the current release build with the Bytes-fingerprint
CSE runs the whole 22-op chain in ~3 ms).

## (d) The honest state

- The corpus board: **zattn-rope IDENTICAL (66224 B),
  zattn-m4 IDENTICAL (32528 B), mnist-12 IDENTICAL (86000 B)** —
  three of five corpus entries byte-closed. zdec2 emits (93%) with
  the recorded six-owner remainder; zattn-gqa-rot unchanged.
- The gqa chain carries an F16→I64 cross-type DMA (a view-artifact
  type divergence, recorded) — the conversion_cfg check is scoped to
  float pairs (the reference's throw arm is unreachable on its own
  chains); the gqa3 emission probe passes again.
- The wave-7 KG-bias probe re-pinned to the storage model (the
  table's word-3 = the folded const's f32 STORAGE bits — the
  golden-proven form; the old probe pinned the f16-rounded
  pre-model behavior).
- The remaining known-untranslated gaps are unchanged (the
  FuseLastCopy NCE-alias arm, the gqa bufferization members, the
  zdec2 owners) — no new gaps opened.
- The debug harness tests/mnist6_dbg.rs (the barrier-state dump,
  the hexdump/decode probes, the IE-chain const-state probe, the
  blob diff) lands with the session as the reproducible evidence.

## Gates

- m4 + rope FULL-BLOB BYTE GATES IDENTICAL (re-verified post-fmt)
- the mnist boundary gate green; THE new mnist blob gate green
- all 976 tests green (was 962; +the mnist gates/harness)
- fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens untouched (read-only); every cargo invocation
  through scripts/build-sem.sh; nothing over 10 MB in /tmp.
