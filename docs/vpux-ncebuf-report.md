# vpux nce-bufferization — the wave-12 named dependency session (2026-11-30, branch stage25-nbuf)

The NCE-BUFFERIZATION session: **bufferize_vpu_nce_ops_interface +
the remaining bufferize_vpu_ops_interface / SW-model patterns**, **the
DDR→CMX mechanism (AdjustMemorySpaceForSHVOps — the wave-11/12
four-residual root)**, and **the shave task serialization
(task.shave.range/invocation)**. Three commits, all green (789 lib
tests + all suites, fmt, `zeolite blob` sha256 795525b2…c96 unchanged,
goldens untouched, the oracle regenerated).

## (a) The bufferize translation status (with citations)

| reference pattern | Rust | status |
|---|---|---|
| bufferize_vpu_nce_ops_interface.cpp :446-516 (NCEConvolution) / :522-576 (NCEMaxPool) / :777-832 (NCEEltwise) | `backend/lower_vpu2_vpuip/nce_cluster_task.rs` | **TRANSLATED (corpus-scoped), unit-gated x4** — the full 27-group operand frame + operandSegmentSizes (ops.td:792-846), the NCETaskType enum (attributes.td:62-79), the kernel attr frame, the PPE tasks in the substrate attr form, the golden-config operand contracts LOUD |
| bufferize_sw_ops_interface.cpp:518 Convolution / :415 MemPermute / :352 SoftMax / :413 Swish / :373 Multiply / (:2323-2325 in sw_kernel.cpp) ReLU / (:3002-3053) MaxPool8 — the SW attach-list members the corpus carries | `sw_kernel.rs get_kernel_info` + the `one_shot_bufferize.rs` dispatch | **TRANSLATED** — every kernel-info arg form cited (the Convolution {strides,padsBegin,padsEnd,dilations,group=1} set; MemPermute's reversePermutation pinned against the convert_to_dma_utils.cpp:34-42 example; MaxPool8's 10-arg padded form) |
| bufferize_vpu_ops_interface.cpp:137-147 Copy / :415-429 PermuteCast / :249-290 Split | `one_shot_bufferize.rs` | **TRANSLATED** — VPUIP.Copy+buffer, the PermuteCast view form (no allocation), the Split SubView+Copy walking-offset form |

**The loud error's citation CORRECTED**: the wave-12 blocker test
named `bufferize_vpu_nce_ops_interface` as the owner of
`VPU.Convolution` — the reference actually carries VPU.ConvolutionOp
in the **SoftwareLayerOp attach list**
(bufferize_sw_ops_interface.cpp:518, the unconverted-conv fallback),
NOT the NCE interface. Both patterns are now translated; the golden
evidence decides which fires (below).

**The named gaps** (each with its owner):
- `addDPUTasks` (:36-124): ZERO DPU tasks — the substrate VPU.NCE ops
  carry no workloads region (the NCEWorkloadsPipeline member; the
  golden m4 carries 1 DPU task). The re-entry feeds the DPU task body
  (the round-3 composition).
- `isDMAConvertibleSwOp`/`moveSwOpToCMX` (:99-101/:151-210): the
  MemPermute DMA-convertible gate (isLegalAndBeneficialConvertToDMA,
  convert_to_dma_utils.cpp:892-920). Corpus-scoped by golden evidence:
  zdec2 carries 21 shave tasks vs our 28-SW-op inventory — the
  MemPermutes largely take the plain-SW path in the reference too.
- The superdense predication (isSuperdenseOp :333-351): loud — no
  corpus output is superdense.

**THE GATE (a) RESULT — m4's chain CROSSES**: the oracle's m4 line
flips from the VPU.Copy blocker to the full crossing (VPURT.Task=4 at
stage 31, in the SW form); mnist-12 crosses WITH
`VPUIP.NCEClusterTask=1` (the NCEMaxPool pattern fires on the real
corpus chain — 14 tasks); zdec2 advances to its round-3 ShapeCast gap
(ConvertLayers2VPU's IE.ShapeCast rename — the cross-tree item);
rope/gqa-rot unchanged. **The golden divergence, named**: the golden
m4 blob carries task.dpu + NO shave sections — the reference
NCE-converted the FC-route conv (VPU.NCEConvolution → the NCE
interface), while our chain's ConvertIEToVPUNCE declined it (OC=8
unaligned without the expansion), so it takes the reference's own SW
fallback. The DPU form is the round-3 composition dependency; the NCE
bufferize pattern that receives it is translated and unit-gated.

## (b) The DDR→CMX mechanism + findings

**The mechanism found**: `AdjustMemorySpaceForSHVOpsPass`
(dialect/VPU/transforms/passes/adjust_memory_space_for_shv_ops.cpp,
323 l) — NOT the FeasibleAllocation lineage the wave-11/12 ledgers
guessed. The pass walks the VPUIP::SoftwareLayerOpInterface ops (the
198-op attach list, dialect/VPUIP/IR/ops.cpp:817-1000 — attached to
the VPU-dialect layer ops, NOT a post-VPU2VPUIP class) and moves
their io into the CMX workspace: every DDR operand gets a VPU.Copy
into CMX_NN before the op, every DDR result is retyped to CMX with a
Copy back after — the copies the golden blobs carry with CMX
destinations.

**THE WRONG NO-OP CORRECTED**: our pipelines.rs entry claimed the
pass was a no-op because "SoftwareLayerOpInterface [is] a
POST-LowerVPU2VPUIP op class; none exist at the VPU stage" — false;
the pass FIRES at the VPU stage (pinned position
NPU40XX/pipelines.cpp:182). Translated 1:1
(`dialect/vpu/transforms/adjust_memory_space_for_shv_ops.rs`,
unit-gated x4): willBeBufferizedToShave (:93-101),
getOptimalCMXPlacement (:199-312 — the all-fit fast path + the
maximal-subset search, DEFAULT_CMX_ALIGNMENT=64, TOTAL_AVAILABLE_CMX =
the NPU4000 config.Resources 1,473,536 B), moveIntoCMX (:119-188),
the SwIoDmaOpInterface skips (AttentionDMA, specialized.td:568-571).

**The findings**:
1. the golden's two-list channel split is REPRODUCED (the
   result-class copy reads the CMX workspace → the CMX channel;
   task.dma.0.1 EXISTS on our chain now);
2. the 3-work-item form with the compute task at wi 2 — THE GOLDEN'S
   INDEX (the wave-11 kernel-wi divergence RESOLVED);
3. `dma_from_cmx_used=1` — the golden's (RESOLVED);
4. m4's weights-copy producer (the wave-12 named residual) NOW EXISTS
   (the SHV pass copies the conv's const weights operand into CMX);
5. **the honest regression**: the pre-fusion copy chain (the
   output-DDR copy + the zig-zag io copies) adds barriers — rope 5 vs
   the golden's 4 (ours[1..] == the golden's table entry-for-entry),
   the wave-11 managedBarrier byte gate regresses to
   form-modulo-the-named-residual (bootstrap modulo the extra id
   word). The reference collapses the copies via
   FuseLastCopy/OptimizeDMACopies/OptimizeCopies — loud gaps in our
   tail; THE RE-ENTRY for the byte gate.

## (c) The section ledger advance

| golden section | status after this session |
|---|---|
| task.dma.* (rope) | FORM-EXACT — the two-list split landed; every width EXACT vs the golden counterparts; the masks carry the copy-count deltas (the FuseLastCopy gap) |
| program.workItem (rope/m4) | **3 entries, the compute task at wi 2 — THE GOLDEN'S form** (was 2/wi 1) |
| task.shave.range/invocation | **GAP → FORM-EXACT-WITH-NAMED-RESIDUALS** — the 40-B range + 96-B invocation emitters, field-by-field gated vs the golden rope: every fixed word EXACT, the masks modulo the +1 shift, code_size the ShaveCodeGen gap |
| task.dpu.*, buffer.CMX_NN | the DPU task body + the CMX workspace serialization remain the round-3/NCEWorkloads composition items; m4's weights-copy + CMX-channel rows now exist on the chain side |
| program.mapped_inference | ddr 5 / **cmx 1 (the golden's 1)** / shv 1+1; barrier_configs 5 vs 4 (the +1), final_barrier 4 vs 3 (the +1), dma_from_cmx_used **1 = the golden's** |

The full-blob byte gate remains composition-blocked (the round-3 NCE
conversion for m4's DPU form + FuseLastCopy for the copy chain + the
FetchDMA placeholders + ShaveCodeGen) — every non-composition delta
this session touched is closed or named above.

## (d) Compile-perf numbers

Not reached — the full-blob emission remains composition-blocked. The
new emitters are O(tasks) with no IR mutation beyond the SHV copy
insertion (O(io) per SW op); no perf concern recorded.

## (e) What remains (the named queue)

- the round-3 NCE conversion of the FC-route conv (m4's DPU form) +
  the IE.ShapeCast rename (zdec2's crossing);
- FuseLastCopy / OptimizeDMACopies / OptimizeCopies (the copy-chain
  collapse — the +1 barrier owner, the byte-gate re-entry);
- AddPlaceholderFetchDMAsPWLM (the SyncDMA ord bit) +
  ResolveWLMTaskLocation + the fetch-task composer;
- the NCEWorkloadsPipeline member (the DPU task body);
- ShaveCodeGen (the shave.text/params/data sections + code_size);
- the MetadataSection / io.Network* payloads, the perf cost model,
  the ELF symtab/rela finalization (the wave-12 remainder queue).
