# vpux stage27-sparse — SparsifyWeights + RecomputeSparsityPtrs LAND (the VPU-dialect half of the compressed-weight family); the golden m4's packed constant DECODED byte-for-byte (the emitter-side remainder precisely specified); mnist-12 fires the compression and joins the TilingStrategyAssignment class; zdec2 declines the ratio and advances to DetectInPlaceEltwise (2026-11-30, branch stage27-sparse)

The mission: owner A of the m4 blob diff — the compressed-weight
family (per-OC compressed weights, the packed single-DMA constant vs
our dense pair), the shared blocker for m4 / mnist-12 / zdec2's byte
equivalence.

## (a) The translation status (with citations)

### VPU.SparsifyWeights — TRANSLATED
(`src/vpux/dialect/vpu/transforms/sparsify_weights.rs`,
dialect/VPU/transforms/passes/sparsify_weights.cpp @ 0ce4ad625, 424 l)

- **The option resolution** (every field cited in the module doc):
  the DefaultHW weights-sparsity member calls
  `createSparsifyWeightsPass(Logger)` (dialect/VPU/transforms/
  pipelines.cpp:125-133; enableWeightsSparsity = true,
  core/public_options.hpp:66-67 cl::init(true)) ⇒ heuristic = RATIO
  (not CMX), manualThreshold = nullopt, largeConstThreshold = 200 MB
  (only the multithreaded batching set reads it), computeOpThreshold
  = 350, enableWeightSwizzling = true.
- **The candidate walk** (:167-227): the weights-table operand gate,
  the ≥8-bit weights gate, the const-producer gate, the
  NCECompressConvolution skip, the already-sparse skip.
- **The dead gates DERIVED, not assumed**: the fragmentation
  prevention block (:129-143) needs computeOpCount > 350 — the counts
  are computed from the IR (m4: 1, mnist-12: 5, zdec2: 17) and the
  pass goes LOUD if a network ever crosses the threshold; the
  IDU-autopad skip (:262-270) needs `config::hasAutoPaddingIDU` —
  false by default (config_option_utils.cpp:47-49).
- **countNonSparseElementsPerOC 1:1** (utils/sparsity.cpp:43-120):
  per-OC counts of elements != the sparsity value (0 for f16 — the
  `vpux::type::iszero` class, both signed zeros), read in the
  tensor's declared memory order (the substrate const window
  contract — the same reader `align_conv_weights_tensor` uses).
- **The RATIO strategy** (strategy_manager/sparsity_strategy.cpp:
  32-54 + nce_sparsity.cpp:391-421): sparsity ratio = 1 −
  compressedSize/uncompressedSize with the per-OC weight sets aligned
  to VPU_WEIGHT_SET_BYTE_ALIGNMENT = 16; thresholds 0.0625 (float
  input) / 0.125 (int) — sparsity_strategy.hpp:22-23.
- **The rewrite's three ops** (:232-253, :258-330): the
  compacted-data const (Const::SparsifyAttr::transform with
  compressOutputType=false, const/attributes/sparsify.cpp:126-186 —
  per-OC compaction of non-zero elements, each OC zero-padded to
  16 B; the const's TYPE stays the filter shape, the sparsify(false)
  "pretend" form), the sparsity-map const
  (GetSparsityMapAttr::transform, get_sparsity_map.cpp:23-59 — one
  LSB-first bit per workload element, rows at
  inferWeightsSparsityMapShape's align128(workload) bit width,
  nce_sparsity.cpp:342-349), and the `VPU.GroupSparseTensor` carrying
  the SparsityCompressionAttr fields {axis = OC, numElems,
  alignment = 16} — the substrate's named-attr form of the reference
  attribute. The per-weightsOp cache (:232-253) is the
  `sparsity_source` attr; the per-use replacement + dead-const erase
  (:322-327) is the operand-slot RAUW.

### VPU.RecomputeSparsityPtrs — TRANSLATED
(`src/vpux/dialect/vpu/transforms/recompute_sparsity_ptrs.rs`,
recompute_sparsity_ptrs.cpp, 131 l)

The KG-table word-1 sparsity pointers rewritten from the
SPARSITY_PTR_WHEN_NO_SPARSITY placeholder to 0-start + one-map-row
steps (`Bit(workloadSize).to<Byte>()` = the aligned bit width / 8,
:55-61) through the already-translated
`patch_weights_table_sparsity_ptrs` (nce_sparsity.rs). The
`canAutopadOutput` arm (:84-88) is DERIVED dead
(hasAutoPaddingODU defaults false, config_option_utils.cpp:51-53) —
ocOptional = nullopt, every entry patched.

### The bufferize arm — TRANSLATED
- `VPU.GroupSparseTensor` → `VPUIP.GroupSparseBuffer` over the
  bufferized data + map, carrying isWeights + the compression
  (bufferize_vpu_ops_interface.cpp:476-494) — one_shot_bufferize.rs.
- The NCE ungroup (nce_cluster_task.rs):
  createNCEClusterTask's `getIndividualBuffers` (:267-279) — a
  GroupSparseBuffer weights operand splits into the task's weights +
  weights_sparsity_map operands (the 26-slot operandSegmentSizes
  frame extended), the compression scheme riding the task as the
  substrate attr form of the SparseBufferType's
  SparsityCompressionAttr.

### The emitter's constant section — the fused layout carried
(task_sections.rs `emit_dpu_tasks`): a sparse weights operand rides
the NNDMA → GroupSparseBuffer chain; the constant section now
carries the FUSED layout **[KG table][compressed data][sparsity
map]** in fuse_constants.cpp's `getInputsInFusingOrder` order
(:125-173) — m4's buffer.Constant.0.constant is now **2480 B, the
golden's exact size**, with the pointer words and the 1-DMA form the
named gaps (below).

## (b) THE GOLDEN m4 PACKED CONSTANT — DECODED (the ground truth)

The golden's `buffer.Constant.0.constant` (2480 B), decoded
byte-for-byte (the parseable ground truth the mission named):

```
[KG table, 256 B = 16 entries x 16 B]
  OC0:  ptr=0x00018100  sparsity=0x000188b0  scale=1.0f  bias=0
  OC1:  ptr=0x000181f0  sparsity=0x000188c0  ...
  OC2:  ptr=0x000182f0  ...  (steps 0xf0/0x100 = align16(numElems*2))
  ...
  OC7:  ptr=0x000187c0  sparsity=0x00018920
  OC8-15 (the EAC zero tail): ptr=0x000188b0 (ALL at the data end)
                               sparsity=0x00018930 + 16*oc
[compressed data, 1968 B = sum align16(numElems*2)]
[sparsity map, 256 B = 16 rows x 16 B]
```

The semantics, every word cross-checked against the reference
sources:

| piece | rule | source |
|---|---|---|
| word0 (data ptr) | **CMX-base-relative** (0x40200000-relative) address of the OC's compressed set: the fused buffer's DeclareBuffer byte offset (0x18000) + the weights SubView offset (0x100 = after the 256-B table) + the running align16(numElems·2) steps; the zero-elems OCs all point at the data end (step 0) | PatchWeightsTable's getRootBufferPointer (patch_weights_table.cpp:289-327: DeclareBuffer byteOffset + SubView offsets) + relocateWeightsTablePointers' compression loop (relocate_weights_table.cpp:308-337) |
| word1 (sparsity ptr) | the map's CMX-relative base (0x188b0 = 0x18000 + 0x100 + 1968) + 16·oc — RecomputeSparsityPtrs' 0-start/16-step table OFFSET by the fused-buffer base at the PatchWeightsTable stage | relocate_weights_table.cpp:363-366 (`sparsityPtr + oc·sparsityPtrStep`) |
| the fused order | [weights table][weights][sparsity map] — constantVector[0/1/2] | fuse_constants.cpp getInputsInFusingOrder :125-173 |
| the fused type | f16 [1,1,1,1240] when the f16 bytes dominate (1968·2 > 2480) | getFusedConstantType :177-206 |
| inv `wt_offset` | **0x0, static, no reloc** — the wt_offset reloc's source is the INPUT placeholder (dpu.cpp:114-129, "Using input as source just as a placeholder") and no rela section patches the invariant in the golden | the golden's section table (no rela.task.dpu.*) |
| var `weight_start` | 0x18000 = the KG table's own CMX address (the weightsTable operand's root buffer offset; R_VPU_LO_21_SUM + the table sym) | dpu.cpp:226-234 |
| inv `kernel_pad_cfg` wt_dense bit | **CLEARED** (0x40208220 vs our dense 0x40218220) — wtSparse with compressed weights | lower_to_registers.hpp:276 (!wtSparse) |
| the single DMA | ONE width-0x9b0 (2480) copy of the fused constant to CMX 0x40218000 | the golden's task.dma.0.0 |
| the CMX allocation | the fused 2480-B buffer replaces the dense pair (4096 + 256) — the act_offset/odu_ac_base words move (golden 0x189c0/0x18dc0 vs our 0x19000/0x19500) | the FeasibleAllocation sizes |

### The cross-check vs the stage17-int4 derivation — AGREEMENTS + findings

The stage17-int4 KG format (docs/dpu-field-derivation.md §"The native
INT4 compressed-weight format") and this session's sparsity format
are the SAME table shape (16 B/OC, word0 data ptr, word1 sparsity ptr
0x00FFFFFF-when-dense, word2 f32 scale, word3 bias) — the compressed
(f16-sparsified) form fills word1 with real map pointers instead of
the placeholder, exactly as the derivation's "SPARSITY_PTR_WHEN_
NO_SPARSITY, masked & 0x0FFFFFFF" rule implies for the dense case.

Findings (both directions):
1. **The backend option mis-resolution CORRECTED**: our backend
   pipeline module doc claimed "weights/activation sparsity = false
   (the DefaultHW defaults)". WRONG for weights sparsity:
   `enableWeightsSparsity` is `cl::init(true)`
   (core/public_options.hpp:66-67) and DefaultHWOptionsBase inherits
   PublicOptions — BOTH the VPU-dialect pipeline AND the NPU40XX
   backend pipeline (NPU40XX/dialect/VPUIP/transforms/pipelines.cpp:
   173-175, `FlattenSparseWeightsTypes` gated on it) see TRUE on the
   golden config. The golden's packed blob is the empirical proof.
2. **The word0/word1 pointer convention**: the stage17-int4
   derivation described word0 as "16-B-aligned steps" relative to
   wt_offset; the sparsity-compressed golden pins the ABSOLUTE form:
   the words are CMX-base-relative (0x40200000-relative) ADDRESSES,
   and the invariant's wt_offset field is 0/unpatched — the hardware
   resolves the KG data via the words themselves, not via wt_offset
   (for this task class). The int4 blobs' wt_offset = the table base
   was the GENERATOR's convention (workload_dpu_gen), not the vpux
   chain's.
3. The stage22-qkv bias/scale semantics (word3 = bias verbatim,
   word2 = 1.0 for f16-in/out) carry over UNCHANGED — the golden's
   sparsified table carries scale=1.0/bias=0 on every entry, the
   same words our dense form emits.

## (c) The gate advances

| entry | before | now | evidence |
|---|---|---|---|
| mnist-12 | stopped at VPU.SparsifyWeights (member 16) | **FIRES it — 3 VPU.GroupSparseTensor forms (all 3 convs sparsified; the EAC IC-padding is exactly-zero weight data, ratio ≫ 0.0625)**, RecomputeSparsityPtrs patches the 3 KG tables, the chain advances to **VPU.TilingStrategyAssignment** — the cost-model member m4/rope/gqa-rot stop at: mnist-12 JOINS THE CLASS | wave-7-nce test 5, re-pinned |
| zdec2 | stopped at VPU.SparsifyWeights (idx 16) | **its 13 convs' weights DECLINE the ratio strategy (0 sparsified — the derivation: the trained weights carry < 6.25% exact zeros)**, the chain crosses both members and stops at **VPU.DetectInPlaceEltwise** (its 4 NCEEltwise — the next genuinely-firing untranslated member) | wave-7-nce test 5, re-pinned |
| zattn-m4 | blob: 18 sections byte-exact, owner A = the dense 4352-B pair | the chain COMPLETES with the GroupSparseTensor forms; buffer.Constant.0.constant now **2480 B = the golden's size** in the fused [table][data][map] order (the pointer words + the 1-DMA form + the register/CMX deltas the named remainder); rope BYTE-IDENTICAL (66224 B), the 18-section byte-exact set unchanged | the m4 gate diff |

The m4 flip probe (test 3): the chain crosses the translated pair and
stops at VPU.DetectInPlaceEltwise (the probe's own NCEEltwise).

## (d) The honest remainder (owner A's emitter side — precisely specified)

1. **VPUIP.FuseConstants** (fuse_constants.cpp, the backend gap at
   its pinned slot BEFORE the async/allocation family): fuse the
   three weight-path consts into ONE const (f16 [1,1,1,bytes/2] when
   f16-dominated) + ONE Copy into ONE alloc + the SubView/View chain
   replacing the task's weights/table operand chains
   (replaceConstantsWithFusedConstant :81-103). On our chain the
   current form is TWO NNDMAs (the grouped data+map value, the table)
   into two CMX buffers — the fusion collapses them to one 2480-B
   buffer, which moves the FeasibleAllocation offsets to the golden's
   (act 0x189c0, odu 0x18dc0).
2. **VPUIP.PatchWeightsTable** (patch_weights_table.cpp + the
   relocateWeightsTablePointers transform, relocate_weights_table.cpp:
   223-375 — the semantics tabled in (b)): patch word0/word1 with the
   final CMX-relative offsets at its pinned POST-allocation slot.
3. **The emitter's register deltas** (workload_dpu_gen/emit path):
   wt_dense CLEARED (sparse weights), wt_offset = 0 (the static,
   unpatched form), weight_start = the table's CMX offset; the
   DMA/rela/bootstrap knock-ons (the 2-vs-1 weight DMAs,
   mapped_inference's ddr count, the io relas on the DMA sections)
   follow the fused single-Copy form.
4. **FlattenSparseWeightsTypes** (flatten_sparse_weights_types.cpp —
   runs at NPU40XX pipelines.cpp:173-175 under the corrected
   enableWeightsSparsity=true): the type-flattening composition — on
   the substrate the judgment is recorded in nce_cluster_task.rs (the
   alloc/DMA sizes are carried by the flattened data const; the
   NCE-operand dense-pretend has no reader).
5. **zdec2's DetectInPlaceEltwise** — the next genuinely-firing
   untranslated VPU member on its chain.
6. Owner B (the result-chain fusion, FuseLastCopy's NCE-rooted alias
   arm) — untouched this session, unchanged.

No regression: 904 test lines green (837 lib + all 21 suites), fmt
clean, `zeolite blob` sha256
795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
unchanged, rope byte-identical, goldens untouched.
