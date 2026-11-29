# vpux wave 7 (stage 2) — ConvertIEToVPUNCE session report (2026-11-29, branch stage24-nce)

Divergence-ledger **stage 2 — ConvertIEToVPUNCE** — TRANSLATED 1:1:
the NCE op surface + config attrs, the legacy KG weight-table builder,
the arch37xx PPE factory, the strategy targets with the closed
`NCE_STRATEGY_IS_SUPPORTED_GAPS`, and all seven conversion patterns.
**The honest headline: the pass is a PROVEN CORPUS NO-OP on the
substrate IR — and the reference's own blobs prove that is a
pre-conversion IR divergence, not a conversion defect.** All commits
green (`cargo test` 766, the oracle re-pinned with the new stage,
fmt, `zeolite blob` sha256 795525b2…c96 unchanged, all five goldens
verified against the manifest).

## (a) The translation (with citations)

### The NCE op surface (`dialect/vpu/nce.rs`)

The seven ops the strategy builds — NCEConvolution,
NCECompressConvolution, NCEMatMul, NCEEltwise, NCEPermute, NCEMaxPool,
NCEAveragePool — with the .td operand lists
(tblgen/vpux/compiler/dialect/VPU/ops/dpu.td:137/266/623/733/812/976)
and the config attributes:

- **PPE**: `VPU::PPEIntAttr` (attributes.td:313-351) as the
  `PpeIntAttr` struct (the .td neutral defaults kept) + the arch37xx
  factory's `retrievePPEAttribute` dispatch
  (NPU37XX/dialect/VPU/impl/ppe_factory.cpp — the factory NPU40XX
  registers via NPU40XX/interfaces_registry.cpp; eltwise /
  non-eltwise / PermuteQuantize legs, `applyStaticScale`,
  `computeQuantScale`). The post-op/clamp callbacks and every
  quantized branch are loud gaps (no post-op attrs exist on the
  substrate importer's ops; no quantized ElemType).
- **MPE engine**: `MPEEngine37XXAttr{SCL}` — every strategy op
  implements `IE::MPEEngineInfoOpInterface` on 40XX and the 37xx
  model answers SCL with null ZPs on non-quantized types
  (mpe_engine_info_utils.hpp:19-33).
- **EltwiseType** (attributes.td:156-185).

The substrate attr form: one op attr per .td parameter
(`ppe_mode`, `ppe_clamp_low`, …) — the stage-3 bufferization reads the
same fields back. The IR `Attribute` enum gained `Float`/`FloatArray`
(mlir FloatAttr) for the f64 fields.

### The weight-table builder (`dialect/vpu/nce_sparsity.rs`)

**The golden-config resolution that scopes everything:
`VPU::StrategyFactory40XX::useNewWeightTableFormat` returns FALSE**
(NPU40XX/dialect/VPU/strategies_initializer.cpp:117-119) — the NPU40XX
compilation uses the **legacy KG table**. Translated 1:1:
`getWeightsTable` (both forms, nce_sparsity.cpp:155-253),
`getMultShiftFunc` (hpp:73-122), `getBiasFunc` (cpp:33-107),
`getWeightPtrStep`/`get5DWeightPtrStep`, `getExpandedWeightsTable`,
`inferWeightsTableShape`/`infer5DWeightsTableShape`,
`patchWeightsTableSparsityPtrs`, `getRescaledBias` (quantized-only,
loud), `toFixedPoint`/`toHex`, the arch37xx converters
(`getScale`/`getBias` — f32 bits for float, (shift<<8)|(mult<<16) /
round-int32 for quantized), `WeightsTableParams` +
`createWeightsTableData` (const_utils.cpp:56-78),
`createTensorFromTableData` (the [OC,1,1,4] SI32 const), and
`alignConvWeightsTensor`/`alignDepthWiseWeightsTensor`
(const_utils.cpp:396-472 — the const path's
reshape→padWithZero→reorder(NHWC) content chain implemented over the
content bytes; the non-const path's VPU.Reshape+Expand+LayoutCast
chain). `supportsHWWeightSetPacking` = false on every arch
(nce_invariant.cpp:150-152) — ConvToNCE always aligns. The NPU6 split
format (`NewWeightsTableFormatMapper`, data-pointer/zero-point
tables) is dead config on 40XX: NOT translated, cited at every
branchpoint.

### The conversion (`conversion/convert_ie_to_vpu_nce.rs`)

`ConvertIEToVPUNCEPass` = `safeRunOnFunc` (:850-870) with the arch37xx
strategy NPU40XX registers (:126-129 of the strategies initializer):
the five legal dialects, the seven `addDynamicallyLegalOp` legs
(strategy :31-72 — MatMul's `!NCEMatMul || VPU.MatMul` escape, the
dilated-GroupConv guard, Add with allowDifferentScales/Zp=true), and
the seven patterns in `addPatterns` order (:78-85): ConvToNCE,
DepthConvToNCE, MaxPoolToNCE, AveragePoolToNCE,
PermuteQuantizeToNCEPermute, MatMulToNCE (the 4D→5D transpose chains
transcribed literally), EltwiseToNCE\<Add\>. Each pattern head
re-derives its legality check so an untranslatable branch fails the
pass loudly with the op named. `NCE_STRATEGY_IS_SUPPORTED_GAPS` is
now **empty** — all seven closed in `dialect/vpu/is_supported.rs`
(`isAligned`/`isInputActTypeSupported`/`isOutputActTypeSupported`,
the arch37xx AlignedChannelsOpModel incl. the conv NCHW⇒1 rule and
the f16-disabled compressed-channel probes, the pool/permute/depthwise
bodies).

## (b) The cross-check vs the derived KG/bias knowledge

**AGREEMENT, no findings against the reference** — the stage-17-int4 /
dpu-field-derivation knowledge and the compiler-side derivation are
the same format seen from two sides:

| KG field | docs/dpu-field-derivation.md | the translated builder |
|---|---|---|
| entry | 16 B `{data_offset; sparsity; f32 scale; bias}` | `getWeightsTable`: words 0-3, WEIGHT_TABLE_NUM_ELEMENTS_PER_OC=4 |
| sparsity word | 0xFFFFFF (SPARSITY_PTR_WHEN_NO_SPARSITY, masked 0x0FFFFFFF) | same constants (:163, :179-183) |
| scale word | "f32 scale = 1.0 (f16 in/out → identity)" | `arch37xx::getScale` → `toHex(rescale)`; rescale = s_in·s_w·static/s_out = 1.0 non-quantized |
| bias word | "KG word 3 bias in f32"; the stage22-qkv M1 hardware-probed order (f32 accumulate → bias → activation) | `arch37xx::getBias` → `toHex(biasVal)` for float input — the PPE FP pipeline the M1 probe validated reads exactly this word |
| data stride | IC_stored·KY·KX·eltSize | `getWeightPtrStep` |
| entry count | align16(C_out), tail repeats set[0]'s pointers | `getExpandedWeightsTable` (the autopad callers) |

Gate-pinned by the `aligned_conv_converts_with_the_kg_table` lib test:
an aligned 1x1/16ch conv produces the [16,1,1,4] SI32 table with word
values {0, 0xFFFFFF, 0x3F800000, 0} and word-0 stepping 32 B —
byte-for-byte the golden-blob KG form the emitters' decode documents.

One **substrate-side caveat recorded** (not a reference disagreement):
`fold_const_declare` (the canonicalizer's const Reorder fold) carries
the content window UNPERMUTED into the reordered type — the reference
materializes the reordered content. Any future const whose type order
was changed by a Reorder fold carries stale-order bytes for the
weight-table builder. Unreachable today (the corpus convs don't fire);
it becomes load-bearing the day one does.

## (c) The gates

- **The corpus no-op derivation** (lib tests + the oracle's new
  `24-convert-ie-to-vpu-nce` line + the wave-7 NCE gate): every
  strategy op on every entry fails its named check —
  - mnist convs: IC 1/8 vs the 16-channel NHWC alignment
    (AlignedChannelsOpModel; 5x5 kernels can't width-pad,
    adjust_layouts_utils.cpp:274-279); NCECompressConvolution needs
    IC==4; the Adds broadcast or misalign (C=10); the MatMul C=1 ≠
    filter IC=256;
  - zdec2 Adds: [1,1,8,128] NHWC — **logical C=1** (the AR chains put
    the features in W); zdec2 MatMuls: input C=8 ≠ filter C=128 (the
    no-broadcast gate);
  - m4/rope/gqa-rot MatMuls: same no-broadcast gate; gqa-rot's Add
    broadcasts.
- **The upstream-divergence evidence** (gate): the reference-compiled
  golden blobs carry DPU tasks on every entry except zattn-rope
  (mnist-12: task.dpu.invariant = 1760 B = 5 tasks; zdec2: 8096 B =
  23; gqa-rot, m4 too) — the REFERENCE's pre-conversion IR differs
  from the substrate's pinned IR. The remaining NCE divergence lives
  in the recorded IE-tail residual (fuse-add-to-conv-bias, the
  MemPermute positioning/processing tail, the 2nd
  propagate-affine-reshape, activation-channels expansion) — i.e.
  the mission's "mnist-12 now carries VPU.NCEConvolution" is TRUE of
  the reference pipeline but NOT reproducible from the substrate's
  current pre-conversion IR by the reference's own rules.
- **The proof-flip mechanism** (gate): a VPU.NCEEltwise built onto the
  corpus-shaped zattn-m4 module (the entry with the clean DefaultHW
  prefix) breaks the no-op proofs at **VPU.EnsureNCEOpsSizeRequirements#1**
  with the loud "no-op proof broken" form — the wave-7 success signal,
  demonstrated synthetically because the corpus does not (yet) produce
  NCE ops. (Found on the way: a raw `op_mut` operand write bypasses
  the use-registry and the canonicalizer DCEs the probe — the gate
  registers the use explicitly.)
- No-regression: 766 tests green, the wave-5 gate re-pinned
  (ConvertIEToVPUNCE leaves the translated-subset skip list), the
  oracle re-pinned (the stage-24 line pins the no-op per entry), fmt,
  `zeolite blob` sha256 795525b2…c96 unchanged, all five goldens
  verified against manifest.json.

## (d) The updated divergence ledger (what binds now)

| # | stage | status |
|---|---|---|
| 1 | VPU DefaultHW pipeline | PINNED + PREFIX-PROVEN (wave 7) — its NCE-facing members (EnsureNCEOpsSizeRequirements, SparsifyWeights, the workloads split, AdjustMemorySpace-fired) are the members that FIRE when NCE ops appear |
| 2 | ConvertIEToVPUNCE | **TRANSLATED (this session)** — corpus no-op on the substrate IR; the NCE divergence is UPSTREAM (the IE-tail residual, evidenced by the golden blobs' DPU tasks) |
| 2a | *(new)* the IE-tail residual | **THE BINDING CONSTRAINT for NCE ops**: fuse-add-to-conv-bias, MemPermute positioning/processing, 2nd propagate-affine-reshape, activation-channels expansion — plus the reference-side `IE_NPU_IR_PRINTING_FILTER` dump to diff the pre-conversion IRs |
| 3 | OneShotBufferizeVPU2VPUIP + the bufferize pattern sets | GAP — now the next binding stage for the blob bytes |
| 4 | async scheduling + ConvertAsyncOpsToTasks | TRANSLATED (wave 6) |
| 5 | the VPUIP DefaultHW tail | GAPS — order + options pinned |
| 6 | VPUIP→VPUMI40XX→VPUASM→NPUReg40XX→ELF | GAP — container proven |

The stopping point of the corpus chain is unchanged (m4/rope at
VPU.TilingStrategyAssignment, gqa-rot at
ConvertOpToDMAForPerformantExecution) because no NCE op appears; the
moment the upstream residual closes, the flip is already wired to
land at EnsureNCEOpsSizeRequirements#1.
