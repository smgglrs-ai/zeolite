# lit findings round-4 — the status report

**Session:** LIT FINDINGS ROUND-4 (stage49-lit4, commits `cf36a96` +
`61a3ae5` + `2c0e3dc` + `fde24c4` + `fee442e`).
**Mission:** the shared arms first (the [Const]->[Reshape/FQ]->op clone
arm), then the quant-IO arms, then the per-family remainders and the
parser/print classes; the portability number re-measured.

## (a) Findings closed — 26 of the recorded rows

### convert-to-scale-shift: 9 closed (21/37 → 30/37)

| Row class | Rows | Closed by |
|---|---|---|
| THE [Const]->[Reshape/FQ]->op CLONE ARM | 8 | `rebias_input_chain` (convert_to_scale_shift.cpp:241-310) translated WHOLE and SHARED by the bias and multiply forms: the const-first opsVec walk; the const-adjacent Reshape PREFIX folded into the const's ContentAttr as ONE composed `#const.Reshape` (ReshapeOp::fold, reshape.cpp:123-141 — the reference's greedy driver folds, GreedyRewriteConfig `fold = true` by default; the folded const feeds BOTH the converted and the surviving paths); the broadcast const inserted at the BASE CONST's position (the reference's products stack LIFO — CopyInputChainWhenUserHasAutoBroadcast's later [1,16] const prints before the earlier [1,8] one); `checkIfNeedToCloneOpChain` picking the arm — the CLONE arm clones the FRONT (const-closest) live op onto the broadcast const (`opsVecCopy.front()->getResult(0)` — the deeper clones dangle and DCE; the reference's own CHECKed output carries ONE copied op), the RE-BASE arm rewires the chain head and re-infers every live op (FQ = the NUMPY broadcast of its operands; Reshape = shape_value with -1 resolution). Plus TWO ROOT-CAUSE fixes the arm exposed: the `auto_broadcast` attr read (Opaque `"#IE.auto_broadcast_type<NUMPY>"` — `as_str()` only reads Str attrs, so every eltwise user took the NONE_OR_EXPLICIT equality path and forced the clone arm) and the greedy driver's OperationFolder CONSTANT CSE (FoldUtils.cpp:113-171 `insertKnownConstant` — duplicate (dialect, ContentAttr, type) consts merge; SITE-SCOPED as `apply_patterns_greedily_cse_consts` because the zdec2 stage deltas pin OTHER driver sites keeping duplicate scalar consts — the reference's drivers are not uniform here, recorded). Closed: ConvertAddWithConstFQToScaleShiftBroadcastChannels, ConvertMultiplyWithConstFQToScaleShiftBroadcastChannels, ConvertAddWithConstFQToScaleShiftSameShape, ConvertToScaleShiftFakeQuantizeMultipleUse, CopyInputChainWhenUserHasAutoBroadcast, CopyInputChainWhenUserDoesNotHaveAutoBroadcast, DoNotCopyInputChainWhenUsersAreBroadcastable, CopyInputChainIncludingReshape |
| The scalar-int attr print | (the SameShape row, counted above) | mlir prints SCALAR-INTEGER attributes typed (`256 : i64`) whatever the source spelling — the .td registry's transcribed attribute table decides (depth-0 comma split; IntAttr/I64Attr/SI64Attr/Optional/AnyAttrOf forms) |

### propagate-affine-reshape: 17 closed (68/95 → 85/95)

| Row class | Rows | Closed by |
|---|---|---|
| The per-axis quant gates | 4 | `IE::isPerAxisQuant` (quantization.cpp:29-33) translated (the NdType's quant decoration is the UniformPerAxis form) and gated into the three recorded sites: MoveThroughOneInputEltwise :1596 (Quantize IS IE_EltwiseOp-traited, data_type.td:280-286), MoveThroughAdd :1287, MoveThroughQuantizeCast :1777. Closed: NoPropagateForQuantizeWithPerAxisQuantOutput, ...ForOneInputEltwiseWithPerAxisQuantIO, NotSwapAffineReshapeWithPerAxisQuantizedAdd, NotPropagateThroughPerChannelQuantizeCast |
| The LUT QuantizeCast move | 1 | `enablesQuantizeCastPairFusion` (:1737-1752) translated (was a false-carrying stub): the dst quant storage must be a QuantileType and the single-use AR chain terminates in a single-use upstream QuantizeCast. REQUIRED the FuseQuantizeCasts move: it is a CANONICALIZATION PATTERN (quantize_cast.cpp:69-96), NOT a fold hook — removed from `try_fold`'s QuantizeCast arm and registered in the CanonicalizerPass's set (the greedy drivers only run `op->fold`; propagate-affine-reshape leaves the adjacent QC pair for the later canonicalizer — the reference's own MoveLUT CHECKed output keeps the pair). Closed: MoveLUTQuantizeCastThroughAffineReshape |
| The signless element-type spellings | 2 | mlir distinguishes i64/si64 and i4/si4 where the substrate's ElemType merges them — the printer now round-trips the SPLIT'S OWN spelling (learned at parse from the tensor<...> elem positions; no lit split mixes spellings of one width). Closed: NotPropagateThroughAffineReshape (the Gather i64 indices), DoNotPropagateAffineReshapeWithODUPermute (the si4 Convert output) |
| The standalone !quant.quantile alias | 1 | `QuantizedType::Quantile` variant (mlir::quant::QuantileType STANDALONE, QuantTypes.h:558-660 — the type IS a QuantizedType subclass; the NF4-LUT type OUTSIDE a !quant.uniform wrapper), DISTINCT from the uniform-wrapped QuantStorage::Quantile; parse_quantized_type's standalone arm reuses the quantile body parser. The re-keyed row PropagateAffineReshapeThroughQuantizeCast passes whole (the parse feeds MoveThroughQuantizeCast — the cast lifts, the reshapes consolidate) |
| The quant-decoration carry | 3 | The moved layer's re-created type carries the QUANT decoration: move_through_generic + MoveThroughMultiply's two clone sites (the broadcast-const arm included) and MoveTransposeAffineReshapeThroughAdd's new Add + post QuantizeCast + ie::create_transpose / ie::create_affine_reshape outputs. Closed: SwapAffineReshapeMultiplyWithScalarConstQuantizedOutput + LayoutChange, SwapWithQuantizeAdd (whose rewriter also needed the INLINE `order_value = affine_map<...>` parse resolution) |
| The const-reshape symbolic print | 1 | The broadcast-const arm's folded const (createOrFoldReshape, :1157-1205) stamps the ContentAttr print form — base content at the ORIGINAL const's type + `#const.Reshape<[new shape]>`. Closed: SwapAffineReshapeMultiplyWithConstBroadCastOnOneDim |
| The Str-attr print + the Gather axis key | 5 | `print_attr_value`'s Attribute::Str arm (a Str attr printed its Debug form — the moved Convert's `dstElemType = Str("f32")`); MoveUpThroughGather's axis read (the lit pretty key is `axis_value` — the pattern read the substrate `axis` only and declined every lit-shaped Gather; the moved Gather stamps BOTH keys, the printer prints the pretty one). Closed: PropagateAffineReshapeThroughConvert + WithOrderChanged, PropagateThroughAffineReshape + Axis1 + WithMerge (the unsqueeze-remap move) |

ie-canonicalize stays 62/62; fuse-rms-norm stays complete (59 rows /
59 pass on its own table).

## (b) The status tables before/after

| Family | before | after | findings closed |
|---|---|---|---|
| convert-to-scale-shift | 21 pass / 16 findings | **30 / 7** | 9 |
| propagate-affine-reshape | 68 pass / 27 findings | **85 / 10** | 17 |
| fuse-rms-norm | complete | complete (59/59) | 0 |
| ie-canonicalize | 62 / 0 | 62 / 0 | 0 |

## (c) The portability number

**44.8% parse-ok (6247 / 13950 cases), 42.8% unsupported, 12.4%
malformed** — `docs/data/lit-portability.tsv` regenerated (round-3:
44.6% / 6227; the +20 is the standalone !quant.quantile alias surface
this round unlocked).

## (d) The next entry points

1. **The const-transform CHAIN print** (propagate [40], [55], [59],
   [87]; css [28]): the multi-transform const products —
   `[#const.Reshape<...>, #const.CastElemType<f16>, #const.Transpose<#map>, #const.Reorder<#NHWC>, #const.Reshape<...>]`
   — the reorder/transpose/cast arms of the broadcast-const fold
   (create_reorder + the CastElemType const model), each stamping its
   own transform. The single-Reshape stamp landed this round; the
   chain is the generalization.
2. **The AddToCloseTo class** (propagate [58], [59], [60]): the
   Add-swap's ShapeCast creation for the non-AR input + the
   `IE.ShapeCast {shape = [...]} inputs(%x : ty) -> ty` CUSTOM
   ASSEMBLY print (shape_manipulation.td:102-124 — the print class is
   also needed by [87]).
3. **The spatial-transpose arms** (css [29], [31], [32], [34], [35]):
   the H/W-expanded weights transpose pair around ScaleShift
   (convert_to_scale_shift.cpp:313-333, 646-658) — still loud.
4. **The css remainders**: the Negative-bias negation (:429-437, [3]),
   the HSplatWeights SubView+Broadcast const ([28]), the
   bounded-dynamic type print `{bounds = #const.OpaqueI64Elements<...>}`
   ([36]).
5. **The Concat classes** (propagate [45], [74], [75], [87]): the 5D
   NCDHW concat swap, the PermuteCast-through-Concat move, the
   Concat-with-ShapeCast move.
6. **The generated !qElemType alias** (propagate [94], the ONE
   remaining LUT row): the reference's AsmState prints a GENERATED
   `!qElemType` alias for a quant-typed FUNC ARG whose input declared
   `!storageType` for the same value — the reference's alias-name
   generation for quant element types (the input-declared name is not
   reused there; it IS reused in type positions elsewhere — split 93
   vs 94 of the same file). The naming rule needs one more reference
   datum.

## Gates

- `cargo test --test vpux_lit_check` 4/4 families green (css 30/37,
  propagate 85/95, fuse-rms 59/59, ie-canonicalize 62/62).
- `cargo test`: green except `zdec6_dbg_compile_perf` — PRE-EXISTING
  on the base commit under this host's daytime load (round-3 recorded
  the same class; base 0.1867 s vs this round's 0.1504-0.1656 s
  against the 0.1236 s budget). `gqa4_dbg_compile_perf` flaked ONCE
  under full-suite load and re-ran green in isolation twice.
- `zeolite blob` sha256
  `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
  EXACT (fresh paths, re-verified after every batch).
- fmt clean. Tooling: `examples/litdbg.rs` now mirrors each family's
  own gate pass chain (css-only, propagate-only, fuse-rms+canon).
