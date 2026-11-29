# vpux wave 5 — session report (wave-5 session 1, 2026-11-29)

The VPU-dialect opening session: the **corpus-scoped VPU op surface**
(`src/vpux/dialect/vpu/`), the **isSupported handoff leaf**
(`VPU::MatMulOp::isSupported` + `VPU::NCEMatMulOp::isSupported` — the
wave-4 handoff item 5), and the **IE→VPU conversion**
(`src/vpux/conversion/` — `buildLowerIE2VPUPipeline` in its pinned
shape + ConvertLayers2VPU translated for the corpus patterns). All
commits green (`cargo test` 675, fmt, `zeolite blob` sha256
795525b2…c96 unchanged).

## (a) Dialect op coverage (corpus-scoped, with citations)

`src/vpux/dialect/vpu/ops.rs` — the op names + create-builders the
conversion builds with; registry entries added
(`ir/registry.rs::vpu_corpus_defs`):

| VPU op | .td citation | built by |
|---|---|---|
| MatMul | VPU/ops/convolution.td (VPU_MatMulOp) | RewriteMatMul (td:1252-1274) |
| Add | VPU/ops/eltwise.td | AddRewrite (cpp:716-758) |
| Multiply | VPU/ops/eltwise.td | MultiplyRewrite (cpp:697-710) |
| SoftMax | VPU/ops/normalization.td | RewriteSoftMax (td:68-77) |
| ReLU / Sigmoid / Swish | VPU/ops/activation.td | td:399-414 / :414-429 / :1305-1325 |
| Reshape | VPU/ops/shape_manipulation.td | RewriteReshape (td:520-535) |
| PermuteCast | VPU/ops/data_movement.td | RewritePermuteCast (td:1818-1833) |
| Gather | VPU/ops/data_movement.td | RewriteGather (td:1623-1643) |
| RoPE | VPU/ops/specialized.td | RewriteRoPE (td:2278-2293) |
| Split | VPU/ops/data_movement.td | SplitRewrite (cpp:173-180) |
| Convolution | VPU/ops/convolution.td | RewriteConvolution (td:375-398) |
| MaxPool8 | VPU/ops/pooling.td | MaxPool8Rewrite (cpp:477-494) |
| AttentionDMA | VPU/ops/specialized.td | AttentionDMARewrite (cpp:831-846) |
| NCEConvolution / NCECompressConvolution / NCEMatMul / NCEEltwise / NCEPermute / NCEMaxPool / NCEAveragePool / NCEInterpolate | VPU/ops/nce.td | registry only — the ConvertIEToVPUNCE patterns are the recorded gap |

Recorded judgment: the DRR `VPU::XOp::create` builders' tablegen type
inference is identical to the IE ops' for every 1:1 rename, so the
builders take the IE op's result types (a divergence surfaces in the
wave-6 byte gate).

**The async finding (mission item, corrected against the reference):**
the async wrapping is NOT part of IE→VPU in this revision — it happens
at the VPUIP stage (`VPUIP::buildAsyncSchedulingPipeline`,
dialect/VPUIP/transforms/pipelines.cpp:23-28, inside LowerVPU2VPUIP =
wave 6). The wave-3 substrate (`create_with_body`, the async.execute /
async.await names in `core/async_deps_info.rs`) is the consumer surface
and is already shaped for it. Translating wrap_into_async_regions.cpp
now would violate the pinned-position rule (it rewrites bufferized
VPUIP ops that do not exist yet). Recorded in
`dialect/vpu/mod.rs`.

## (b) Conversion status per corpus entry

`ConvertLayers2VPU` is a FULL conversion (cpp:952 applyFullConversion;
IE dialect illegal, const/VPU/linalg/math/Shave legal, func ops +
Core.ReinterpretCast + VPU.AffineReshape legal, :895-912):

| entry | status | detail |
|---|---|---|
| zattn-m4 | **CONVERTED** | VPU.MatMul 1, VPU.Reshape 3, const.Declare 1 |
| zattn-rope | **CONVERTED** | VPU.RoPE 1 (cos/sin are block args — no consts) |
| zdec2 | BLOCKED — `IE.Reorder` | 20 Reorders at the boundary; the pass fails by name |
| zattn-gqa-rot | BLOCKED — `IE.Reorder` | 1 Reorder |
| mnist-12 | BLOCKED — `IE.Reorder` | 6 Reorders |

**The blocker is a cross-wave dependency, not a defect on this side:**
there is NO IE.Reorder→VPU conversion pattern anywhere in the reference
conversion tree (checked convert_layers_to_VPU.td, all IE2VPU .cpp,
the whole `conversion/` subtree). The reorder elimination lives in the
untranslated IE tail — the optimize-reorders family +
convert-reorder-to-permute-quantize (IE/transforms/pipelines.cpp:264),
wave-4 gap-ledger item 6. The gate asserts the failure NAMES IE.Reorder
so the tail landing flips these entries to converted (and re-derives
the pinned numbers).

Pipeline status (`buildLowerIE2VPUPipeline`, conversion/pipelines.cpp:26-33,
pinned): ConvertDynamicQuantToVPUNCE = gap, ConvertIEToVPUNCE = gap
(the NCE strategy — weight tables / PPE / sparsity, multi-session),
ConvertLayers2VPU = translated (corpus patterns), canonicalizer = the
wave-4 canonicalizer (no-op on VPU ops — no fold hooks root there yet).

## (c) The integration gate (tests/vpux_wave5_vpu_check.rs)

- `lower_ie2vpu_pipeline_is_pinned` — the 4-member pinned order + the
  translated-subset skip list is exactly the two NCE gaps.
- `convertible_entries_pin_the_vpu_inventory` — the m4/rope tables
  above, derived from the wave-4 post-AdjustLayout inventories (1:1
  renames; const legal and untouched), plus the tail-canonicalizer
  no-op assertion.
- `reorder_blocked_entries_fail_by_name` — zdec2/gqa-rot/mnist fail
  ConvertLayers2VPU with the IE.Reorder message.
- Unit tests: the MatMul rename (attrs carry), AddRewrite's rank<4 wrap
  (reshape x2 + 4D Add + reshape back, cpp:736-756), the loud full-
  conversion fail, MaxPool8's initial_input/output_dims attrs
  (cpp:481-491), `VPU::MatMulOp::isSupported`'s empty-config-set
  behavior (matmul.cpp:100-127 — the set is EMPTY in the reference),
  `isNCEMatMulSupported`'s groups-vs-clusters + GNHWC-layout gates
  (nce_matmul_utils.cpp:31-44).

## (d) The wave-6 handoff + wave-5 next steps

What VPUIP/NPU40XX lowering needs from the VPU side (and what remains
in wave 5 first):

1. **The IE-tail reorder elimination** (wave-4 ledger item 6) — the
   prerequisite for zdec2/gqa-rot/mnist to cross the boundary at all.
2. **ConvertIEToVPUNCE** — the NCE conversion (ConvToNCE / MatMulToNCE
   / EltwiseToNCE / pools / permute): weight tables (legacy + new
   format), PPE attrs, NCESparsity, the strategy factory. The blob's
   DPU tasks come from here; the isSupported surface it queries is
   stubbed as `NCE_STRATEGY_IS_SUPPORTED_GAPS`
   (dialect/vpu/is_supported.rs) with the dynamic-legality table shape
   recorded from NPU37XX/conversion/impl/
   convert_IE_to_VPU_NCE_strategy.cpp:31-72 (shared by 40XX,
   strategies_initializer.cpp:126-129).
3. **MatMulInputsTo2d unblocked**: `VPU::MatMulOp::isSupported` is
   translated (dialect/vpu/is_supported.rs — matmul.cpp:81-137; returns
   false on NPU40XX once the rank guards pass: the specialized-Shave
   config set is empty) and `VPU::NCEMatMulOp::isSupported` (the
   nce_matmul.cpp:177-207 leaf + isNCEMatMulSupported). The ietail
   agent wires matmul_inputs_to_2d.cpp:456 onto
   `matmul_op_is_supported` / `nce_matmul_is_supported_ie` (cluster
   count = the tile count the compilation configures — 1 for the
   oracle's vcl device desc).
4. **The VPU-dialect pipeline** (arch40xx::buildDefaultHWPipeline,
   NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186 — 50+ members
   before LowerVPU2VPUIP) — unstarted; the next wave-5 sessions.
5. For wave 6: the async wrapping is VPUIP's
   buildAsyncSchedulingPipeline (:23-28) — the substrate is ready; the
   bufferization (OneShotBufferizeVPU2VPUIP + add-buffers-for-net-
   results, conversion/pipelines.cpp:39-58) is the first VPUIP-stage
   work, and the alloc/copy insertion for function boundaries the
   mission mentions lives THERE (createAddBuffersForNetResults), not in
   IE→VPU.
