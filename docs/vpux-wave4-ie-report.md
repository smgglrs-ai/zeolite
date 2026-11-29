# vpux wave 4 IE — session report (wave-4 session 2, 2026-11-29)

The session-1 inventory's priority list, executed. Four passes landed
(convert-shape-to-4d, convert-precision-to-fp, the GQA attention chain,
convert-nce-ops-to-4d) on top of the piece they all needed and none of
them had: the MLIR dialect-conversion driver, transcribed at the shape
level. All commits green (`cargo test` 673, fmt, `zeolite blob` sha256
795525b2…c96 unchanged).

## (a) Per-pass status

### The dialect-conversion substrate (`src/vpux/passes/conversion.rs`)

The substrate decision does not translate MLIR, but the IE wave's largest
passes ARE dialect conversions whose observable effects (which ops get
rewritten, where materializations land, which round trips fold away) are
byte-relevant. Transcribed from llvm
`mlir/lib/Transforms/Utils/DialectConversion.cpp` (the modern
unresolved-materialization architecture, line-cited):

- PreOrder/ForwardDominance walk (`OperationConverter::convertOperations`,
  :2726-2743) — program order, producers before users;
- DEFERRED `replaceOp` (:739-760, :1590-1627) — the value mapping is
  recorded, the old op stays linked until commit, unprocessed users keep
  reading the OLD values;
- operand REMAPPING with the converted types as desired types
  (`remapValues` :1283-1335); a miss builds an unresolved
  `builtin.unrealized_conversion_cast`;
- at commit, replacements resolve to original-typed values, possibly via
  SOURCE materializations (`findOrBuildReplacementValue` :1517-1563); a
  value whose users all got replaced is dropped;
- casts are reconciled (dead ones DCE'd, A→B→A round trips collapsed,
  :2799-2866) and the survivors legalized through the converter's
  source/target hooks (:2678-2724);
- partial mode: an illegal op no pattern converts FAILS the run naming
  the op (:2648-2676) — the loud-gap discipline at pattern granularity;
- pattern order: benefit-descending with op-specific patterns winning
  ties (`PatternApplicator.cpp:155-169`, strict `<`).

Plus the `createOrFold` fold semantics the reference passes rely on:
`IE::ReshapeOp::fold` (reshape.cpp:123-137 — identity reshapes vanish;
const inputs fold into reshaped const.Declares) and `IE::ConvertOp::fold`
(convert.cpp:59-68 — const inputs fold into casted consts). Const
content windows now ride the substrate as `Attribute::Bytes`
(`content_bytes`) — the isSplat/clamp surface.

### convert-shape-to-4d (convert_shape_to_4d.cpp, 4972 l — the inventory's
"1219 l" was stale) — TRANSLATED

- The shape algebra (ie_shape.rs): the merge maps, balanced splits,
  softmax 4D params, NCE alignment — unit-tested against the reference's
  own worked examples (cpp comments = lit expectations). NOTE: several
  reference comments describe INTERMEDIATE results; the case-1/case-2
  arms then replace/split the maps (the tests pin the FINAL forms).
- The type converter + reshape materializers (:4200-4234, :4109-4180),
  the dynamic-legality table (:4262-4817 — the isLegalOp/is4DLegalOp/
  isLegalEltwiseOp families + SoftMax/Transpose/Gather/Split/Reduce/
  Broadcast/AttentionDMA transcribed; the not-yet-reachable special
  predicates are LOUD stubs: illegal, so the missing converter fails
  naming the op), and GenericConverter (:731-935 — convertGeneric +
  convertWith2Inputs + the Multiply NCE channel move) +
  AttentionOpConverter (:1447-1562).

### convert-precision-to-fp (convert_precision_to_fp.cpp:430-789 +
IE/utils/convert_op_types.cpp) — TRANSLATED

setupConvertPrecision's IE.Convert materializer (located
`converted_to_<elem>` on the SOURCE value's location), ConvertOpTypes
(match-any, benefitHigh=3), the func-signature conversion (block-arg
retyping — the substrate form of the new-block mechanics; judgment
recorded), RemoveDuplicatingConvert, the five follow-up conversions
(fp32/uniquify/additional/select — verified no-ops on the corpus but
still RUN), the const-clamp walk with a real f32→f16 bit converter, and
loud stubs for the preserver/epsilon-clamp/attr paths (no corpus reach).
Scoped out (recorded): `net::PrecisionSensitiveOps` (rt_info substrate),
quant expressed-type changes.

### The GQA attention chain — TRANSLATED (convert_gqa_to_attention_dma.cpp)

KEY FINDING: on the 40XX default-hw path the "chain" is this ONE pass —
`IE.decompose-attention` (force=true) matches only `IE::AttentionOp`,
which never exists after the GQA→AttentionDMA conversion (the
inventory's "decompose-attention FIRES on gqa" analysis is corrected
in the inventory doc). The pass is direct op-building: the position_ids
chain (Add of the reshaped seqlens_k and an i32 offsets const — the
corpus seqlens_k is already si32, so NO Converts), the two rotary tables
(Gather + Reshape), RoPE on Q/K (PAIRWISE_INTERLEAVED), the scale const,
the AttentionDMA, and the output Transpose+Reshape. The follow-on
shape-to-4d AttentionDMA handling (legality :4370-4405 + converter
:1447-1562) landed with it.

### convert-nce-ops-to-4d (convert_nce_ops_to_4d.cpp) — TRANSLATED

Conv/pool legality + ConvGeneralExpansion/PoolingGeneralExpansion (the
unit-appended output inference derived: kernel 1/stride 1/pad 0 ⇒ output
1 on the appended dim). Corpus no-op PROVEN, not assumed: the pass
targets Convolution/…Convolution with 3D inputs and MaxPool/AvgPool —
the corpus convs are 4D and its pools are **IE.MaxPool8Op**, a different
op outside the target. (The inventory's "FIRES on m4 (MatMul 2D)" was
wrong — MatMul is not an NCE op for this pass; corrected.)

### Not translated (still loud `UntranslatedPass` gaps)

- **MatMulInputsTo2d** (batch-op-processing, rewriters/
  matmul_inputs_to_2d.cpp, 806 l): blocked on
  `VPU::MatMulOp::isSupported` (wave-5 interface) — the inventory
  already records this dependency.
- **adjust-layouts / propagate-transpose / propagate-affine-reshape**
  (146 + 993 + 1967 l): the layout machinery — next session's natural
  target (zdec2/mnist DimsOrder propagation).
- **the canonicalizer fold hooks** (mission item 6, "if time remains"):
  the createOrFold surface (identity/const folds) DID land; the
  greedy-canonicalizer patterns (FuseReshapes, FuseConverts-as-cleanup,
  const-dialect dataflow folding beyond the reshape/convert folds) did
  not — still the biggest wave-4/5 MLIR-infra surface.
- expand-activation-channels / align-dimensions-for-dpu (mnist channel
  padding), optimize-view-like-ops-chain, optimize-slice, the ~120-pass
  no-op long tail.

## (b) The integration gate table (tests/vpux_wave4_ie_check.rs)

Stages run in PINNED order over the imported corpus (delta = op-name
inventory change; every non-listed stage is asserted no-op):

| stage | zdec2 | zattn-m4 | zattn-rope | zattn-gqa-rot | mnist-12 |
|---|---|---|---|---|---|
| PostImport: convert-variadic-split… | C 33→32 (local DCE of the folded axis const) | — | — | — | — |
| AttentionProcessing: convert-gqa-to-attention-dma | — | — | — | +1 Add, +1 AttentionDMA, +2 Gather, −1 GQA, +4 Reshape, +2 RoPE, +1 Transpose, +2 const | — |
| AttentionProcessing: reshape-matmul-inputs | no-op (2D×2D) | no-op | no-op | no-op | no-op |
| InitialTransformations: swish-fusion | Mul 4→2, Sig 2→0, Swish 0→2 | — | — | — | — |
| AdjustPrecision: convert-precision-to-fp | no-op (all f16) | no-op | no-op | no-op | **C 8→14** (6 folded f16 consts; dead f32 originals stay) |
| OperationConversion: cse | C 32→20 | no-op | no-op | no-op | no-op |
| OperationConversion: convert-matmul-to-conv | no-op (matcher) | no-op | no-op | no-op | no-op |
| AdjustShape: convert-nce-ops-to-4d | no-op (PROVEN) | no-op | no-op | no-op | no-op |
| ConvertToEfficientOps: convert-shape-to-4d | **R 8→72, C 20→33** | R 0→4, C 1→2 | no-op (all-4D RoPE) | R 4→7, C 2→4 | R 2→8, C 14→17 |

The zdec2 shape-to-4d decomposition (derived, in the gate comments):
13 2D matmuls × (1 lhs target-Reshape + 1 rhs target cast folding into a
reshaped const + reshape_lhs + reshape_rhs + reshape_out) = 39 R + 13 C;
4 Adds + 2 Multiplies × (1 new target cast + reshape_out; the other
operand's chain REUSES a producer's cast — ConversionValueMapping) =
12 R; 2 Swish operand casts = 2 R; the RoPE cos/sin block args = 2 casts
total (the other three RoPEs reuse them). mnist: the conv Adds fold
their bias casts into consts; the fc MatMul (+4 R +1 C) and final Add
(+2 R +1 C) convert like zdec2's. All numbers are pinned with the
derivation as the spec — a mismatch is a semantics bug, not a rebase.

## (c) The remaining UntranslatedPass ledger (34 gaps in
`build_ie_pipeline_40xx`)

VPU CMX/profiling reserve ×4 (wave 5), locverif, input-quantization-
restoration, propagate-and-clean-up-fq, **mlir.canonicalizer** (fold
hooks), dump-statistics, reduce-num-tiles (needs config::ResourcesOp),
37xx low-precision, optimize-quantization-for-attention,
convert-sdpa-to-flash-sdpa, resolve-strided-slice ×2, fuse-attention,
fuse-sdpa, adjust-qkv-transpose, **decompose-attention** (provably
no-op on the corpus — no IE.AttentionOp survives the GQA conversion),
fuse-dynamic-quantize, fuse-rms-norm, optimize-parallel-layers, the
decompose-* family ×7, fuse-rope, the fuse-* no-op family ×7,
fuse-ops-to-matmul, decompose-stft, move-multiply-divide ×2,
fuse-normalize-l2-to-rms, unroll-sdpa-pattern, shrink-matmul-groups,
**batch-op-processing (MatMulInputsTo2D — wave-5-blocked)**,
convert-precision-to-i32, use-user-precision,
adjust-software-ops-precision, adjust-nce-ops-with-i32-inputs,
legalize-epsilon-usage, convert-assign-read-value, the
OperationConversion members (merge/unroll/swap families),
convert-divide-to-multiply, reassociate-multiply, reshape-max-pool,
adjust-maxpool-input-shape, adapt-shapes-for-scale-shift,
split-large-ops, the ConvertToEfficientOps tail, adjust-for-vpu,
handle-hyper-parameters, convert-to-convolution members,
reorder-fake-quantize, scaleshift-processing, the LowPrecision stage,
the late-IE stages (optimize-activations, batch-transformation,
**adjust-layout**, optimize-mempermute/channels-expand, view-like-ops,
slice-op, dimension-alignment, final-transformation, ShaveCodeGen wave 7).

The `IE.<remaining-stages>` catch-all carries the inventory pointer; the
pinned per-member expansion (K/L/M stages) now encodes the members
around the translated convert-shape-to-4d (:477) and
convert-nce-ops-to-4d (:234) sites.

## (d) Wave-5 handoff

1. **adjust-layouts + propagate-transpose + propagate-affine-reshape**
   (2306 l total) — the layout machinery (DimsOrder propagation,
   per-op mempermute insertion). The substrate's DimsOrder is complete
   (wave 3); what's missing is the reorder-op insertion and the
   propagate analysis. zdec2's 8 Transposes and mnist's NCHW convs are
   the gate targets.
2. **The canonicalizer fold hooks** — the biggest remaining MLIR-infra
   surface; the createOrFold folds landed here are the building blocks.
   The post-canonicalizer inventories will SHIFT once it lands (dead
   const cleanup, FuseReshapes on the new reshape chains — expect the
   zdec2 R 72 number to drop; re-derive, don't rebase).
3. **MatMulInputsTo2d** once VPU::MatMulOp::isSupported exists (wave 5
   opens the VPU dialect).
4. Reference-dump oracle: the shipped loader is a RELEASE build (no
   IE_NPU_IR_PRINTING env strings); the developer-config IR printing
   needs a local npu_compiler build (LLVM submodule
   intel-staging/npu-compiler-llvm @ 980c1ca33aad). If wave 5 builds it,
   the gate's hand-derived numbers get cross-checked against real
   `IE_NPU_IR_PRINTING_FILTER` dumps — the strongest possible
   validation of this session's DialectConversion transcription.
5. Corpus watch: the Swish loc is now carried (swish_fusion.cpp:90);
   the substrate loc form is the layer NAME string with appendLoc
   chaining as ".suffix" (utils/rewriter.cpp:450-461) — the FusedLoc's
   node_type half is dropped (only name-extraction utilities read it;
   model it if a wave-5/6 consumer needs it).
