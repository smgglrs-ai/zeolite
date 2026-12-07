# lit findings round-5 — the status report

**Session:** LIT FINDINGS ROUND-5 (stage49-lit5, commits `3bf7609` +
`93ac599` + `5c0afbf` + `ed740fc` + `58250a4` + `e3faf5b` + `a1973cb`).
**Mission:** the remaining 17 recorded findings in class order — the
const-transform CHAIN print, the AddToCloseTo/ShapeCast class, the
spatial-transpose arms, the css remainders, the Concat classes, the
generated !qElemType alias rule — plus the portability number
re-measured after the parser/print classes.

## (a) Findings closed — ALL 18 (every recorded row; both incomplete
## families went COMPLETE)

### convert-to-scale-shift: 8 closed (30/37 → 38/38 COMPLETE)

| Row class | Rows | Closed by |
|---|---|---|
| **FoldMultiplyHWSplatWeights** (convert_to_scale_shift.cpp:665-748, benefit level [0], FIRST in the set) | 2 | The [1,1,H,1]/[1,1,1,W] SPLAT weights const subviews to [1,1,1,1] — the splat window rides unchanged, the ContentAttr chain appends `#const.SubView<[0..],[1,1,1,1]>` (isSplat = lit_splat_count OR the uniform-window check), and ONLY the multiply's operand is rewired (replaceUsesWithIf owner == mulOp) — the C-scalar broadcast arm then owns the product, composing `[#const.SubView, #const.Broadcast]` on the ORIGINAL base type. Closed: ConvertMultiplyToScaleShiftWithHSplatWeights, ...WithWSplatWeights |
| **THE SPATIAL-TRANSPOSE CREATION ARMS** (:313-333 + :646-658 — the recorded loud gaps, GONE) | 4 | verifyAndBroadcastInput creates BOTH transposes at the H/W permutation (transposedActivation + the rebased weights; output types = computeTransposedShape = inputType.clone), the ScaleShift runs over the TRANSPOSED activation typed at ITS type, the INVERSE transpose restores the multiply output type; the const-side transpose folds in the driver appending `#const.Transpose<#perm>` to the chain. Closed: ...WithHExpandedWeightsBroadcast, ...WithWExpandedWeightsBroadcast, ...WithWExpanded, ...WithWExpandedAndTransposeInput (the pre-transposed activation composes Transpose(Transpose(x))) |
| **THE IN-PLACE TRANSPOSE CONST FOLD** (canonicalizer FoldKind::Transpose) | (the [34] row) | A LIT single-use declaring const takes the fold IN PLACE — retyped at its original position, transform appended (the reference's WExpanded output keeps the weights const ABOVE the activation transpose the pattern created). CORPUS consts keep the materialize-at-the-transpose form — the byte goldens pin the emission order (the unrestricted first cut diverged m4/mnist Constant.0; lit-only guard, the lit/corpus const models differ — recorded judgment) |
| **THE NEGATIVE-BIAS NEGATION** (:429-437, the recorded loud gap) | 1 | An Add whose bias input is IE.Negative over the bias const rescales the const by -1.0 (transformContentAttr().rescale(-1.0) — the existing rescale_const stamps `[#const.Rescale<-1.000000e+00 : f64>]` on the ORIGINAL base type; the Negative dies with the Add). Closed: ConvertAddWithNegativeConstToScaleShift |
| **THE BOUNDED-DYNAMIC TYPE** (Core::BoundedTensorType) + **the dynamic-shape decline** (:605-612) | 1 | NdType gains a bounds field (the ? dims' upper bounds; None on every corpus type); the lit parser extracts `bounds = #const.OpaqueI64Elements<[..]> : tensor<Nxsi64>` from the layout dict; print_type_in emits the encoding form `{bounds = ..., order = #NAME}` with the order ALWAYS named. The decline: a Multiply with a non-static output shape stays a Multiply (DefaultHW mode, isHostCompileMode false at every site). 214 NdType literal sites gained `bounds: None` mechanically. Closed: NoConvertMultiplyToScaleShiftWithDynamicShape |

### propagate-affine-reshape: 10 closed (85/95 → 95/95 COMPLETE)

| Row class | Rows | Closed by |
|---|---|---|
| **THE CONST-TRANSFORM CHAIN PRINT, part one** — createOrFoldReshape translated FAITHFULLY | 1 | The identity fold compares the input type against the RESHAPE OP's inferred type (reshape.cpp:95-115 — DimsOrder::fromNumDims), so a const whose order differs from the canonical rank order takes the CONST FOLD even at an unchanged shape; the folded const takes the CONTENT's type (const/attributes/reshape.cpp inferOutputType — the source const's ORDER and elem with the new shape; a rank change re-derives fromNumDims), NOT the op's type; the ContentAttr print form is stamped centrally via stamp_const_transform (base window + transform list + the appended #const.Reshape) — the pass-level re-stamping is GONE (it double-appended and overwrote the base type). Closed: SwapAffineReshapeMultiplyWithReorderedConstBroadCastOnOneDim (the 5-transform chain [Reshape, CastElemType<f16>, Transpose<#map>, Reorder<#NHWC>, Reshape]) |
| **THE AFFINE-MAP ALIASING OF TRANSFORM LISTS** (apply_map_aliases) | (the [55] row) | The reference AsmState aliases every affine map the ContentAttr print mentions, numbering shared with the ops' order attrs (the const prints first → its map takes #map, the Transpose op #map1); inline `affine_map<...>` spellings AND input-declared #alias references are canonicalized (perm parse + re-render) and re-aliased; the `->` arrow does not close the bracket match. Closed: SwapWithConstAdd ([#const.Reshape<[16, 1, 128, 1]>, #const.Transpose<#map>]) |
| **THE AddToCloseTo/ShapeCast CLASS** | 4 | (a) the IE.ShapeCast custom assembly print `{shape = [...]} inputs(%x : ty) -> ty` (shape_manipulation.td:102-124); (b) the ShapeCast CONST FOLD (shape_cast.cpp:60-70) — the cast over a const folds with a #const.Reshape appended, and a single-use declaring const takes the fold IN PLACE (retyped at its ORIGINAL position — the reference's AddToCloseToAdd output keeps the const ABOVE the ops the pattern created); (c) MoveThroughAdd's quant carry (:1360-1363 — newOutputType = origOutputType.changeShape: the moved Add prints !qElemType). Closed: SwapAffineReshapeWithAddToCloseToConv, ...WithAddToCloseToAdd, ...WithMixedPrecisionAdd, MoveThroughConcatWithShapeCast (the [87] Concat row rode along on the same print/fold class) |
| **THE PERMUTECAST-THROUGH-CONCAT CLASS** | 2 | (a) the mem_perm/dst_order ALIAS RESOLUTION (the parse gap that declined every lit-shaped PermuteCast): the #NCHW/#map spellings resolve into permutation IntArrays on the *_value SHADOW attrs (the Gather axis/axis_value twin-key discipline — the verbatim spelling rides for the print, the resolved perm for the patterns); (b) the AXIS-FORM CONCAT: IE::ConcatOp::create(loc, inputs, axis) — create_concat_axis stamps per_axis (`per_axis = #IE.Concat<axis = N : i64>`, static_offsets hidden); (c) the created-PermuteCast print gains the # on canonical order names. MoveAffineReshapePermuteCastThroughConcat now FIRES: the AR→PermuteCast→AR→Concat chains collapse to Concat(per_axis on N) + AR + PermuteCast(NCHW/NCHW) + AR. Closed: PropagateAffineReshapePermuteCastCMXConcat, ...PermuteCastThroughConcat |
| **THE DECLARED-ORDER ENCODING PRINT** | 1 | A parsed type that DECLARES its order is a DIFFERENT mlir type from the bare form — core/IR/tensor_attr.cpp:162 getTensorAttr ELIDES identity orders (derived types drop the encoding) while the PARSED encoding keeps it (an identity order like 5-D #NCDHW prints). NdType gains order_explicit (set ONLY by the lit parse; derivations drop it — 46 literal sites gained the default mechanically). The SwapConcatAffineReshape body ALREADY matched — only the func-arg encoding print was missing. Closed: SwapConcatAffineReshape |
| **THE GENERATED !qElemType ALIAS RULE** (the round-4 open datum, resolved) | 1 | IE/IR/dialect.cpp:72-84 — the IE Asm hooks: every quant element type gets a GENERATED alias on print — `qElemType` for a QuantizedType, `quantileType` for the standalone QuantileType — index-suffixed by FIRST VISIT in the printed stream (mlir's AliasInitializer walks the output; input-declared names are NEVER reused). The visit order: func args L-R, the return types, then ops in order — const.Declare visits its RESULT TYPE before its transform chain (the custom assembly prints the type before the content — pinned by ie-canonicalize ConstFoldQuant, whose reference output SWAPS the input names); generic ops visit attr types (dstElemType) then operand types then result types. Closed: DoNotMoveLUTQuantizeCastWithoutUpstreamQuantizeCast |

## (b) The status tables before/after

| Family | before | after | findings closed |
|---|---|---|---|
| convert-to-scale-shift | 30 pass / 7 findings | **38 / 0 — COMPLETE** | 8 |
| propagate-affine-reshape | 85 pass / 10 findings | **95 / 0 — COMPLETE** | 10 |
| fuse-rms-norm | complete | complete (59/59) | 0 |
| ie-canonicalize | 62 / 0 | 62 / 0 | 0 |

**All four ported families are now COMPLETE — 194 recorded rows, zero
findings remaining.**

## (c) The portability number

**44.8% parse-ok (6247 / 13950 cases), 42.8% unsupported, 12.4%
malformed** — `docs/data/lit-portability.tsv` regenerated. UNCHANGED
from round-4: this round's classes were print/fold/semantics-side (the
reference forms the ported families exercise were already
parse-covered); the parse surface did not grow. The top unsupported
forms remain: top-level form (1251), const content form (130), alias
form (130), element-type aliases (!InputDistributed,
!VPUIP.DistributedBuffer, !BoundedType — the VPU/VPUIP dialect type
surface).

## (d) The next entry points

1. **NEW FAMILIES** — the four ported families are done; the natural
   next surface is MORE of the reference's own lit tree:
   `propagate_affine_reshape_transpose.mlir` (the sibling file in the
   same dir), the `*_50XX+.mlir` variants, and the neighboring IE
   pass dirs (optimize-reorders-class, adjust-layouts-class — each
   with its own ported table). Every new family starts with the
   same split/parse/table bootstrap the harness already supports.
2. **THE PORTABILITY CLIMB** — the 5968 unsupported cases' top forms
   (the tsv): `top-level form` (1251 — ops/dirs outside the current
   grammar), `const content form` (130), `alias form` (130), and the
   VPU/VPUIP element-type aliases. Each form class is one parser
   round; the css/propagate rounds show the pass/print classes that
   follow once the parse lands.
3. **The corpus-fidelity debts recorded this round**: the in-place
   const-fold is LIT-ONLY (the byte goldens pin the corpus's
   materialize-at-the-transpose emission order — unifying would need
   a corpus golden regeneration against the reference's own output);
   the ShapeCast per-axis non-NHWC decline (corpus-absent); the
   css rescale on non-f16/f32 consts.
4. **litdbg** still mirrors each family's gate pass chain (css-only,
   propagate-only, fuse-rms+canon).

## Gates

- `cargo test --test vpux_lit_check` 4/4 families green — css 38/38,
  propagate 95/95, fuse-rms 59/59, ie-canonicalize 62/62.
- `cargo test`: green except `zdec6_dbg_compile_perf` — PRE-EXISTING
  under this host's daytime load (re-verified IDENTICAL on the
  round-4 base commit at 0.1448 s vs this round's 0.1411-0.1462 s
  against the 0.103 s budget — the load class round-4 recorded, not
  this round's changes).
- `cargo test --test vpux_gate_check` 10/10 — the five byte gates +
  the streaming twins + the ladder green at every batch.
- `zeolite blob` sha256
  `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
  EXACT (fresh paths, re-verified after every batch).
- fmt clean.
