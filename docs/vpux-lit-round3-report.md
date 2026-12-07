# lit findings round-3 — the status report

**Session:** LIT FINDINGS ROUND-3 (stage49-lit3, commits `1e4ac3e` + `1bdc126`).
**Mission:** close the recorded lit findings across the three newer
families (fuse-rms-norm 48, propagate-affine-reshape 42,
convert-to-scale-shift 26), the parser gaps the census ranks, and
re-measure the portability number.

## (a) Findings closed — 62 of the 116 recorded

### fuse-rms-norm: ALL 48 closed — 60/60 on the reference's own lit file

Every row, with the reference citation that closed it:

| Row class | Rows | Closed by (fuse_rms_norm.cpp) |
|---|---|---|
| The ReduceSum pattern | 26 | isReduceSumPattern :350-633 translated whole: the Equal+Select user gate (:359-378), findReduceSumUser (:388-396), tryGetSqrtAndDivideOps (:402-431), getEpsilon's Select arm :230-259 and Multiply(Cst_Scale)+Add arm :260-287 (eps/scale), getMultiplyScale :291-308, the computesMean/gammaScale/epsValue algebra + toSumEpsMode :325-334/:490-503, opBeforeScale :507-538 (the splat-1 Divide + Power(-0.5) self-multiply forms, skipReshapeIfPresent :472-480), skipDequantOpIfPresent :461-471 (FakeQuantize/DynamicDequantize), the DivideOp+AffineReshape in/out-reshape arm :547-571, the scale-Multiply folding :577-626 (splat / non-splat vector / non-const trailing-vector gamma) |
| The Transpose arm | 6 | getTransposeRMSNormInfo :808-907 (the square-operand Transpose/[AffineReshape]-to-numerator chain, the permutation gate, areModifiedAxesSplitOrMerged + invertDimMappingWithAxesNotSplitOrMerged, the mapped-to-last-input-dim gate, getReducedSize over the mapped axis) + the rewrite :1092-1114 (getGammaInfo :765-784, RMS→Transpose→[AffineReshape]) + the keep_dims gate :1067-1069 |
| eps/print divergences | 10 | the MLIR float printer is now AsmPrinter::printFloatValue exactly (AsmPrinter.cpp:2244-2276 + IEEEFloat::toStringImpl APFloat.cpp:4188-4380 on a big-int substrate — the FIRST AdjustToPrecision's integer-division truncation is what makes the reference print 9.9999997171806853E-10); the RMS eps_mode elision bug (contains("ADD") ate ADD_SUM); the default epsilon's exact f32 widening (float16.hpp:243); the Clamp opaque-attr read; OperationFolder's constant CSE for pass-created gammas (GPRD.cpp:843-866); lit_base_type on createGammaWithShape products; the symbolic #const.Broadcast print (transformContentAttr().broadcast) |
| The Select-equal eps (ReduceMean) | 1 | getEpsilon's Select arm (:230-259) + CONDITIONAL_EPS |
| Remaining divergence rows | 5 | subclasses of the printer/CSE fixes above |

Unit-pinned by `mlir_print_float_reference_forms` (20 reference
spellings) and the 60/60 family gate.

### propagate-affine-reshape: 8 closed (68/95, 27 findings remain)

- All 7 SoftMax rows (MoveThroughSoftmax): `ie::softmax_axis` now
  reads the .td pretty spelling `axisInd` (was `axis`-only → read -1
  and remapped garbage), the swapped SoftMax writes the remapped axis
  under the source's own key, padSize detection under both spellings
  (propagate_transpose_affine_reshape_common.cpp:91-139).
- NoChangesShiftReshape: the canonical order-name set
  (dims_order.cpp getCanonicalName :324-369 — 16 names); every other
  permutation prints a GENERATED `#map`-style affine_map alias (mlir
  AsmState numbering, input declarations not reused). The wide
  ORDER_NAMES table stays the parse table; NCDHW/NDHWC/GNHWC/YXOI
  added to the type-order print.

### convert-to-scale-shift: 6 closed (21/37, 16 findings remain)

- The scalar-broadcast arm of verifyAndBroadcastInput (:225-273)
  translated for the bias form (BroadcastChannels ×3: Add, Multiply,
  Subtract).
- The reversed-subtract arm's SWAPPED OPERANDS fixed (was
  input=const/bias=activation — convert_to_scale_shift.cpp:401-416).
- The (activation, const) Subtract arm rescales the BROADCAST value
  (Broadcast then Rescale, the reference's chain order, :429-437);
  rescale_const stamps `#const.Rescale<factor : f64>`.

### ie-canonicalize: 0 remain — the table is 62/62 Pass

The mission brief's "2 remaining ie-canonicalize findings" was stale:
both were closed before this session (mile-7's parser closures).

## (b) The status tables before/after

| Family | before | after | findings closed |
|---|---|---|---|
| fuse-rms-norm | 12 pass / 48 findings | **60 / 0** | 48 |
| propagate-affine-reshape | 60 pass / 35 findings | 68 / 27 | 8 |
| convert-to-scale-shift | 15 pass / 21 findings | 21 / 16 | 6 |
| ie-canonicalize | 62 / 0 | 62 / 0 | 0 |

## (c) The portability number

**44.6% parse-ok (6227 / 13950 cases), 43.0% unsupported, 12.4%
malformed** — `docs/data/lit-portability.tsv` regenerated. The
committed 37.1% predated the mile-7 parser closures (the
!quant.uniform surface); this round changed no parser path — the
delta is the stale census, not new parser work.

## (d) The next entry points

1. **propagate-affine-reshape's quant-IO arms** (13 of the 27
   remaining rows): the pass's per-axis quant gates/swaps — the
   no-propagate gates for Quantize/one-input-eltwise with per-axis
   quant IO, the Gather propagation with quant IO, the LUT
   QuantizeCast move/no-move gates, the ODU-permute gate. Root:
   `IE::isPerAxisQuantized` + the type-swap rewriters in
   propagate_affine_reshape.cpp.
2. **The [Const]->[Reshape/FQ]->op clone arm** (convert-to-scale-shift
   :287-310, 6 rows + propagate's SwapWithQuantizeAdd class): op-chain
   cloning with shape inference — needed by both families.
3. **The spatial-transpose creation arms** (convert-to-scale-shift
   :313-333/:646-658, 5 rows): the H/W-expanded weights transpose
   pair around ScaleShift (needs the SubView+Broadcast weights form —
   split 28's `[#const.SubView<...>, #const.Broadcast<...>]` chain).
4. **The `!quant.quantile<ui4:f16, {...}>` standalone element-type
   alias** (1 parser row, split 81): the NF4 LUT type outside a
   !quant.uniform wrapper.
5. **The const-transform alias print** (propagate split 55):
   `#const.Transpose<#map>` — the transform text is stamped at fold
   time where no alias pool exists; needs the printer to re-alias
   embedded affine_maps in lit_transforms strings.
6. **The remaining print classes**: ShapeCast's
   `IE.ShapeCast {shape} inputs(...)` custom assembly (2 rows), the
   bounded-dynamic type print `{bounds = #const.OpaqueI64Elements<...>}`
   (1 row), PermuteCast-through-Concat (2 rows), the FQ-reshaping Add
   arm (1 row).

## Gates

- `cargo test --test vpux_lit_check` 4/4 families green.
- `cargo test`: green except `zdec6_dbg_compile_perf` — PRE-EXISTING
  on the base commit under this host's daytime load (base median
  0.1486 s vs the same 1.2×0.103 s budget; this round 0.1504 s,
  within noise; verified via `git stash` on the base).
- `zeolite blob` sha256
  `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
  EXACT (fresh paths, re-verified after both commits).
- fmt clean. Tooling: `examples/litdbg.rs` — the one-split diagnostic
  (parse → pass chain → print) that drove every diagnosis.
