# vpux stage27-m4fin (2026-11-30, branch stage27-m4fin) — THE M4 GATE CLOSES: zattn-m4 IS BYTE-IDENTICAL TO THE GOLDEN (all sections, 32528 B); rope unchanged; both owners (the sparsify-weights emitter side + the result-chain fusion) landed

THE MISSION: close the last two owners between zattn-m4 and
BYTE-IDENTICAL — owner A (FuseConstants + PatchWeightsTable +
FlattenSparseWeightsTypes + the register deltas) and owner B (the
result-chain fusion, the +1 barrier). Both landed; the gate asserts
identity now.

## (a) Per-owner closure status

### OWNER A — CLOSED (commits 1-2)

- **The ungroup family** (commit 1): `ungroup_sparse_weights` at task
  creation now wraps a Copy-wrapped grouped value in the substrate's
  `VPUIP.UngroupSparseBuffer` op (getIndividualBuffers,
  bufferize_vpu_nce_ops_interface.cpp:245-256), and
  **UngroupSparseBuffers** (ungroup_sparse_buffers.cpp:75-137,
  RemoveGroupUngroupRewriter) decomposes the grouped Copy into the two
  per-component Copies + allocs, resolving the task's
  weights/weights_sparsity_map operands to them — the reference's
  exact post-pass 5-operand frame.
  **PropagateSparsityCompression** (propagate_compression_scheme.cpp)
  stamps the scheme on the sparsified DATA const (the
  hasSparsifyTransformation gate — never the map const) and down the
  chains. **FlattenSparseWeightsTypes** translated with the recorded
  substrate judgments (the task's weights operand already
  dense-shaped; the const's compressed window already materialized;
  flattenShapes real over the attr-carrying views).
- **FuseConstants** (commit 2, fuse_constants.cpp:175-246): the fused
  const f16[1,1,1,1240] = [KG table 256 B][compressed weights
  1968 B][sparsity map 256 B] + ONE CMX alloc + ONE Copy + the
  SubView/View chains at element offsets 0/128/1112, `constantsFused`
  on the task, created at the task position (the rewriter's point —
  the exec-wrap order: activation DMA before the weights DMA, the
  golden's list-0 descriptor order).
- **PatchWeightsTable** (patch_weights_table.cpp +
  relocate_weights_table.cpp:223-375): the async-aware
  getConstAndDma chain (getConstAndDmaRecImpl's block-arg +
  deps-count adjustment), getRootBufferPointer's
  DeclareBuffer+SubView offsets, the fused weightTableSize =
  weightsPtr − baseOffset, and the compression arm — word0 =
  0x18100 + align16(numElems·2) steps (the zero-tail OCs at the data
  end 0x188b0, the 4-MS zero-point bits preserved), word1 =
  0x188b0 + 16·oc with the SPARSITY_PTR_WHEN_NO_SPARSITY gate.
- **The register deltas**: wt_dense CLEARED (the plan's wt_sparse —
  lower_to_registers.hpp:276 !wtSparse), wt_offset = 0x0 static (the
  input-placeholder reloc never emitted), weight_start = 0x18000,
  act_offset 0x189C0 / odu_ac_base 0x18DC0 (the FeasibleAllocation
  offsets moved by the fused buffer size alone — 2480 B at 0x18000).
- **RESULT**: `buffer.Constant.0.constant` byte-exact (2480 B), the
  weight path ONE DMA, the CMX allocation and every DPU register word
  byte-exact.

### OWNER B — CLOSED (commit 3), WITH AN ATTRIBUTION CORRECTION

The reports attributed the result-chain fusion to FuseLastCopy's
NCE-rooted alias arm. **The reference trace proves otherwise**: on m4
FuseLastCopy NO-OPS (its same-memory-space gate :51-56 bails on the
CMX→DDR result copy). The real owners, both translated:

- **MovePureViewOpBeforeCopy** (move_pure_view_op_before_copy.cpp):
  MoveSubviewToTheFrontOfCopy + MoveViewOpToTheFrontOfCopy, the greedy
  fixpoint walking the cast chain up copy-by-copy (in-place
  retargeting + the mem-permuted stride recomputation — the
  reference's own [16,1,1,1]/[16,1] forms) until it sits directly on
  the CMX SubView: SubView(NCE result) → PermuteCast(CMX) →
  GenericReshape(CMX) → ONE Copy(CMX → the net output).
- **OptimizeCopies** (optimize_copies.cpp): CopyOpSequence's
  non-distributed reduce folds the scratch-copy ladder (the golden's
  single result DMA), RemoveUnusedCopyOp cleans the dead copies.
- **The strided 2-D DMA transaction** (the emitter):
  reduceDimsForDma's contiguous-dim collapse over the mem strides —
  the golden's cfg 0xbffff001 (numDim 1), width_src 16 B, dim1 = 3
  (count−1), stride 32 B, width_dst 64; the src resolved through the
  view/NCE-task chains (the CMX ODU buffer direct at 0x40218dc0, the
  io.NetworkInput relas through the casts, the weights DMA's src rela
  to elfsym.buffer.Constant.0.constant). The SubViews now carry the
  SOURCE's strides (mlir SubViewOp inferReturnType — a window does
  not re-densify).
- **RESULT**: the barrier table back at the golden's 4 entries
  (managedBarrier 96 B), bootstrap 16 B, every barrier mask aligned,
  task.dma.0.0/0.1 + all rela sections byte-exact.
- The FuseLastCopy NCE-alias arm itself remains an UNTRANSLATED GAP
  with no corpus carrier (the same-space gate declines it everywhere
  on the corpus) — the honest record.

### The substrate bugs found and fixed on the way

- **THE OPERAND-WRITE BUG** (IrContext::set_operand): the direct
  `operands[i] =` field write bypassed the use lists — every later
  RAUW/users query corrupted (the duplicated-cast ladder this session
  chased). All pass operand writes now use the tracked API.
- **The async-scheduling chain fixpoint** (MoveViewOpsIntoAsyncRegions
  cloned only one view-chain level; the SubViews under the cloned
  Views stayed outside the region and the multi-consumer await broke
  ConvertAsyncOpsToTasks' RemoveWait).
- **The option resolutions corrected** (with citations):
  enableSEPtrsOperations = TRUE (arch ≥ NPU40XX,
  public_options.hpp:69-70), activation sparsity "auto" = ENABLED
  (sparsity_utils.cpp:50-54) — the SE/ComputeSESizes members added at
  their pinned NPU40XX slots as classified corpus no-ops (no
  storage-element forms); Swizzling RUNS after FuseConstants
  (enableWeightsSwizzling) but is a corpus no-op (the golden's const
  decodes unswizzled) — recorded.

## (b) THE m4 vpux-diff output (the gate)

```
$ zeolite vpux-diff /tmp/opencode/m4_ours.blob zattn-m4.blob
IDENTICAL (32528 bytes)
```

The gate (`tests/vpux_gate_check.rs::the_m4_full_blob_diff`) now
ASSERTS identity — every section, every byte: MetadataSection,
.strtab, .symstrtab, buffer.Constant.0.constant (2480),
program.managedBarrier (96), task.dpu.invariant.0.0 (352),
task.dpu.variant.0.0 (224), task.dma.0.0 (1120), task.dma.0.1 (224),
meta.PlatformInfo, program.workItem, program.bootstrap (16), both
notes, program.mapped_inference (2432), program.nnrt_config,
perf.metrics, info.compiler.hash, compatibility_string, both io NOBITS
sections, program.metadata.cmx, buffer.DDR.0, buffer.CMX_NN.0, both
io symtabs, the main symtab (456), and every rela section including
the io-split forms.

## (c) The m4 compile-perf number

`the_m4_compile_perf` (the rope protocol: warm cache, 5 runs, median
over the full chain read_model → import → the pinned IE chain → the
DefaultHW tail → the blob emission):

- ours: **median 0.0011 s** (runs 1.05-1.24 ms)
- the C++ baseline (docs/vpux-translation.md's table): 0.065 s
- **ratio 0.017 — 59× FASTER** (the one-sided not-slower gate is
  ≤ 1.2; rope's own number: 0.0007 s vs 0.049 s = 70×)

## (d) The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | **IDENTICAL** (66224 B) — unchanged through all three commits | — (done) |
| zattn-m4 | **IDENTICAL** (32528 B) — THIS SESSION | — (done) |
| mnist-12 | chain crosses the whole new family (the ungroup + fusion fire on its 3 sparsified convs) | VPU.TilingStrategyAssignment (the cost-model member — m4/rope/gqa-rot's own class) |
| zdec2 | crosses (its convs decline the ratio — derived) | VPU.DetectInPlaceEltwise (its 4 NCEEltwise) |
| zattn-gqa-rot | unchanged (no NCE op — the sparse family no-ops) | the bufferization members (ConvertOpBufferizeModel + the GatherDMA/UnrollGatherDMA bufferize — the stage27-vpup2 pins) |

No residual survives: every divergent byte the m4dpu/sparsifyweights
reports tabled is closed by the two owners above.

## No-regression

All 19 test suites green (845 lib tests + the gate/fin/wave checks;
the wave-6 oracle and the wave-9 SW-form fixture re-pinned with
derivation comments — the ungroup family's UngroupSparseBuffer ops and
the folded-copy counts), fmt clean, `zeolite blob` sha256
795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
unchanged, goldens untouched (read-only).
