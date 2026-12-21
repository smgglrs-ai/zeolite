//! ConvertDynamicDequantizeToFakeQuantize — 1:1 from
//! `dialect/IE/transforms/passes/
//! convert_dynamic_dequantize_to_fakequantize.cpp`
//! (the SplitLargeOps tail member, IE/transforms/pipelines.cpp:467 —
//! AFTER handle-large-kernels; pinned by the reference dump evidence:
//! the LLM graph enters the arch40xx LowPrecision block with ZERO
//! DynamicDequantize and 2970 IE.FakeQuantize — this pass is the
//! conversion owner, see docs/vpux-dsgolden.md (j.14)).
//!
//! Bridge pass (the reference's own header comment): reconstructs the
//! exact `IE.FakeQuantize` that `WeightsDequantizeToFakeQuantize` would
//! have produced from an `IE.DynamicDequantize` emitted by
//! `WeightsDequantizeToDynamicDequantize` for a static-weights chain —
//! shielding the downstream (FakeQuantize-centric) pipeline while the
//! weights-import rewriter switches to DynamicDequantize.
//!
//! SUBSTRATE NOTES (recorded):
//! - the marker gate is `vpux.weights_import_dyn_dequant`; this
//!   substrate's builders stamped the bare `weights_import_dyn_dequant`
//!   spelling — both are accepted (same class as the synthetic marker
//!   note in convert_const_dynamic_dequantize_to_dequantize.rs).
//! - the reference's transform-chain re-attachment arm
//!   (`buildScaledBounds`' SubView/Reshape re-attach over the scale
//!   base resource) is a print-provenance concern; this substrate's
//!   scale consts post-unroll are freshly-built windows, so the
//!   materialized-values arm carries the semantics. Recorded scoped
//!   gap, not a numerical divergence.
//! - the precise scales/ZPs ride as `vpux.fq_precise_scales` /
//!   `vpux.fq_precise_zero_points` (FloatArray/IntArray attrs; the
//!   mlir DenseF32/DenseI32 array print forms are the future print
//!   surface).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, QuantStorage, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::convert_const_dynamic_dequantize_to_dequantize::read_const_as_doubles;
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const QUANTIZE_CAST: fn() -> OpName = || OpName::new("IE", "QuantizeCast");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const CONVERT: fn() -> OpName = || OpName::new("IE", "Convert");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// :46-66 `dropIdentityQuantizeCast` — drop the identity
/// CastElemType<quant.uniform scale=1 zp=0> the ConvertDQRaw fold
/// leaves at the tail of the const's transform chain (the const
/// framework never fuses casts to quantized types, E#151161). On this
/// substrate the identity-QuantizeCast const fold leaves the base
/// byte window untouched (elem unchanged), so the float rebuild below
/// already starts from the raw window — the drop is the fresh-NdType
/// construction's own quant-drop (types.rs' recorded substrate
/// decision). Kept as a named no-op check for the citation.
fn _drop_identity_quantize_cast() {}

fn has_weights_import_marker(ctx: &IrContext, op: OpId) -> bool {
    ctx.get_attr(op, "vpux.weights_import_dyn_dequant")
        .is_some()
        || ctx.get_attr(op, "weights_import_dyn_dequant").is_some()
}

fn result_of(ctx: &IrContext, op: OpId) -> ValueId {
    ctx.op(op).results[0]
}

/// fake_quantize_utils.cpp:504-523 `getQuantizationLevels` — the fixed
/// 2^width levels table (i2/i4/i8/i16); the quantile arm is future
/// surface (no quantile-typed DynDeq input on the corpus).
fn get_quantization_levels(elem: ElemType) -> Result<i64, String> {
    match elem.bit_width() {
        2 => Ok(4),
        4 => Ok(16),
        8 => Ok(256),
        16 => Ok(65536),
        w => Err(format!(
            "Got unsupported type when trying to compute levels: {elem:?} ({w} bits)"
        )),
    }
}

/// A freshly-built const.Declare carrying `bytes` at `ty`, with the
/// STORAGE element stamped `storage` (the #const.CastElemType
/// moveBuffer semantics — the bytes stay the storage element's words
/// and readers convert on the fly).
fn build_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    ty: NdType,
    bytes: Vec<u8>,
    storage: Option<ElemType>,
    loc: &str,
) -> ValueId {
    let new = rw.create_before(anchor, DECLARE(), vec![], vec![ty.clone()]);
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(new, "content", Attribute::Bytes(bytes.clone().into()));
    rw.ctx
        .set_attr(new, "content_bytes", Attribute::Bytes(bytes.into()));
    if let Some(s) = storage {
        if s != ty.elem_type {
            rw.ctx
                .set_attr(new, "storage_elem", Attribute::Str(s.name().to_string()));
        }
    }
    result_of(rw.ctx, new)
}

/// The pattern (:68-56 `ConvertDynamicDequantizeToFakeQuantize`).
struct ConvertDynamicDequantizeToFakeQuantize;

impl RewritePattern for ConvertDynamicDequantizeToFakeQuantize {
    fn name(&self) -> &'static str {
        "convert-dynamic-dequantize-to-fakequantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_dynamic_dequantize_to_fakequantize.cpp:68-397"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DYNAMIC_DEQUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DYNAMIC_DEQUANTIZE() {
            return Ok(false);
        }
        // :81-84 — only weights-import DynDeqs (the marker gate)
        if !has_weights_import_marker(rw.ctx, op) {
            return Ok(false);
        }

        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() < 2 {
            return Err(format!(
                "DynamicDequantize with {} operands (expected input+scale[+zp])",
                operands.len()
            ));
        }
        let weights_input = operands[0];
        let scale_val = operands[1];
        let zp_val = operands.get(2).copied();

        // :86-103 — the weights are either a compile-time constant
        // (static weights) or a block argument (weights-as-input);
        // ConvertDQRaw's identity QuantizeCast is looked through for
        // the static case
        let mut weights_const = rw.ctx.defining_op(weights_input);
        let mut identity_quant_cast: Option<OpId> = None;
        if weights_const
            .map(|d| rw.ctx.op(d).name != DECLARE())
            .unwrap_or(true)
        {
            weights_const = None;
            if let Some(def) = rw.ctx.defining_op(weights_input) {
                if rw.ctx.op(def).name == QUANTIZE_CAST() {
                    let inner = rw.ctx.op(def).operands[0];
                    if let Some(base) = rw.ctx.defining_op(inner) {
                        if rw.ctx.op(base).name == DECLARE() {
                            // identity check: the cast's quant type is
                            // scale=1, zp=0
                            let is_identity = matches!(
                                rw.ctx.value(result_of(rw.ctx, def)).ty.quant.as_deref(),
                                Some(crate::vpux::ir::types::QuantizedType::Uniform {
                                    scale, zero_point, ..
                                }) if *scale == 1.0 && *zero_point == 0
                            );
                            if is_identity {
                                identity_quant_cast = Some(def);
                                weights_const = Some(base);
                            }
                        }
                    }
                }
            }
        }

        let input_ty = rw.ctx.value(weights_input).ty.clone();
        // :105-110 — the input is quantized or a raw integer type;
        // the STORAGE side drives the levels/interval below
        let (storage_elem, storage_is_signed) = match input_ty.quant.as_deref() {
            Some(q) => match q.storage() {
                QuantStorage::Elem(e) => (*e, q.is_signed()),
                QuantStorage::Quantile(_) => {
                    return Err(
                        "quantile-typed weights storage not translated (future surface)"
                            .to_string(),
                    )
                }
            },
            None => {
                let e = input_ty.elem_type;
                (e, e.is_signed_int())
            }
        };

        // :112-118 — scale must be a compile-time constant
        let Some(scale_def) = rw.ctx.defining_op(scale_val) else {
            return Ok(false);
        };
        if rw.ctx.op(scale_def).name != DECLARE() {
            return Ok(false);
        }

        // :120-148 — the optional integer ZP: const-gated, read
        // through the f32 view, rounded to the nearest integer (the
        // 0.99999994 → 1 class the reference's own comment pins)
        let mut precise_zero_points: Vec<i32> = Vec::new();
        if let Some(zv) = zp_val {
            let Some(zp_def) = rw.ctx.defining_op(zv) else {
                return Ok(false);
            };
            if rw.ctx.op(zp_def).name != DECLARE() {
                return Ok(false);
            }
            let zp_elem = rw.ctx.value(zv).ty.elem_type;
            if !zp_elem.is_integer() {
                return Ok(false);
            }
            // :135-148 — capture the ZP values through the f32 view
            // (zpShiftAttr = content.castElemType<f32>,
            // getValues<float>) then round to the nearest integer:
            // this substrate's rank-aligned zp consts carry the SHIFT
            // const's float storage under the integer type (the
            // moveBuffer model), so the float read is the faithful
            // form (the 0.99999994 -> 1 class the reference's own
            // comment pins)
            let zp_vals = match read_const_as_doubles(rw.ctx, zv) {
                Ok(Some(v)) => v,
                Ok(None) => {
                    return Err(format!(
                        "weights-import DynDeq ZP read failed (zp def {zp_def:?})"
                    ))
                }
                Err(e) => return Err(format!("{e} (zp def {zp_def:?})")),
            };
            let raw: Vec<i64> = zp_vals.iter().map(|&v| v.round() as i64).collect();
            precise_zero_points = raw.iter().map(|&v| v as i32).collect();
        }

        let dst_elem = rw
            .ctx
            .get_attr(op, "dst_elem_type")
            .and_then(|a| a.as_str().map(|s| s.to_string()))
            .ok_or_else(|| "DynamicDequantize without dst_elem_type".to_string())?;
        let dst_elem = ElemType::from_name(&dst_elem)
            .ok_or_else(|| format!("DynamicDequantize dst_elem_type {dst_elem}"))?;
        let scale_elem = rw.ctx.value(scale_val).ty.elem_type;
        // :156-163 — keep the bridge output precision aligned with the
        // original weights-dequant path: f32 dst + f16 scale -> f16
        let fq_elem = if dst_elem == ElemType::F32 && scale_elem == ElemType::F16 {
            ElemType::F16
        } else {
            dst_elem
        };

        // :165-200 — recover the FQ input interval + levels from the
        // storage type (the IntegerType arm; the quantile/low-fp arms
        // are future surface)
        let levels = get_quantization_levels(storage_elem)?;
        let half_divisor = 2.0f32;
        let in_low: f32 = if storage_is_signed {
            -(levels as f32) / half_divisor
        } else {
            0.0
        };
        let in_high: f32 = levels as f32 + in_low - 1.0;

        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();

        // :202-231 — rebuild the float FQ input:
        // - const weights: the same byte window re-typed at fqElem
        //   (CastElemType moveBuffer — the storage element keeps the
        //   raw words; readers convert)
        // - block-arg weights: an IE.Convert at fqElem
        let out_ty = rw.ctx.value(result_of(rw.ctx, op)).ty.clone();
        let float_weights: ValueId;
        let fq_result_ty: NdType;
        if let Some(base) = weights_const {
            let base_ty = rw.ctx.value(result_of(rw.ctx, base)).ty.clone();
            let fw_ty = NdType::new(
                base_ty.shape.clone(),
                base_ty.order,
                fq_elem,
                base_ty.mem_kind,
            );
            let bytes = match rw
                .ctx
                .get_attr(base, "content_bytes")
                .or_else(|| rw.ctx.get_attr(base, "content"))
            {
                Some(a) => match a.as_byte_slice() {
                    Some(b) => b.to_vec(),
                    None => return Err("weights const without a content window".to_string()),
                },
                _ => return Err("weights const without a content window".to_string()),
            };
            let storage = crate::vpux::dialect::ie::storage_elem_of(rw.ctx, base)
                .unwrap_or(base_ty.elem_type);
            float_weights = build_const(
                rw,
                op,
                fw_ty,
                bytes,
                Some(storage),
                &format!("{loc}.fq_weights"),
            );
            // the FQ result type: the DynDeq's output type (same
            // shape; elem re-typed at fqElem — replaceOpWithNewOp's
            // own result-type inference)
            fq_result_ty =
                NdType::new(out_ty.shape.clone(), out_ty.order, fq_elem, out_ty.mem_kind);
        } else {
            // weights-as-input: an IE.Convert on the raw input (or the
            // identity cast's input), at fqElem
            let raw = match identity_quant_cast {
                Some(cast) => rw.ctx.op(cast).operands[0],
                None => weights_input,
            };
            let raw_ty = rw.ctx.value(raw).ty.clone();
            let conv_ty = NdType::new(raw_ty.shape.clone(), raw_ty.order, fq_elem, raw_ty.mem_kind);
            let conv = rw.create_before(op, CONVERT(), vec![raw], vec![conv_ty]);
            rw.ctx.op_mut(conv).loc = Some(format!("{loc}.fq_weights"));
            rw.ctx.set_attr(
                conv,
                "dst_elem_type",
                Attribute::Str(fq_elem.name().to_string()),
            );
            float_weights = result_of(rw.ctx, conv);
            let out_ty2 = rw.ctx.value(result_of(rw.ctx, op)).ty.clone();
            fq_result_ty = NdType::new(
                out_ty2.shape.clone(),
                out_ty2.order,
                fq_elem,
                out_ty2.mem_kind,
            );
        }

        // :233-249 — input_low/input_high: splat consts of shape
        // [1, ..., 1] (f32 base + CastElemType<fqElem> to keep f32
        // precision for downstream passes)
        let fw_rank = rw.ctx.value(float_weights).ty.shape.raw().len().max(1);
        let scalar_order = rw.ctx.value(float_weights).ty.order;
        let scalar_ty = NdType::new(
            Shape(vec![1i64; fw_rank]),
            scalar_order,
            fq_elem,
            MemoryKind::DDR,
        );
        let mut f32_scalar = |val: f32, name: &str| -> ValueId {
            let bytes = val.to_le_bytes().to_vec();
            build_const(
                rw,
                op,
                scalar_ty.clone(),
                bytes,
                Some(ElemType::F32),
                &format!("{loc}.{name}"),
            )
        };
        let in_low_const = f32_scalar(in_low, "fq_in_low");
        let in_high_const = f32_scalar(in_high, "fq_in_high");

        // :251-347 — output_low/output_high = (in - zp) * scale:
        // - unit splat scale, no zp: reuse the input bounds
        // - otherwise: elementwise scale * (bound - zp) over the
        //   scale's shape, f32-based (the reference's materialized
        //   fallback; the SubView re-attach arm is the recorded
        //   print-provenance gap)
        let scale_vals = read_const_as_doubles(rw.ctx, scale_val)?
            .ok_or_else(|| "scale const read failed".to_string())?;
        let scale_ty = rw.ctx.value(scale_val).ty.clone();

        let (out_low_vals, out_high_vals): (Vec<f32>, Vec<f32>) = if precise_zero_points.is_empty()
            && scale_vals.len() == 1
            && (scale_vals[0] - 1.0).abs() < f64::EPSILON
        {
            (vec![in_low], vec![in_high])
        } else {
            let zps: Vec<f64> = if precise_zero_points.is_empty() {
                vec![0.0; scale_vals.len()]
            } else if precise_zero_points.len() == 1 {
                vec![precise_zero_points[0] as f64; scale_vals.len()]
            } else {
                precise_zero_points.iter().map(|&v| v as f64).collect()
            };
            // the broadcast: DynDeq broadcasts scale against ZP —
            // one may be per-tensor while the other per-channel
            let n = scale_vals.len().max(zps.len());
            let sv = |i: usize| scale_vals[i.min(scale_vals.len() - 1)];
            let zv = |i: usize| zps[i.min(zps.len() - 1)];
            let mut lo = Vec::with_capacity(n);
            let mut hi = Vec::with_capacity(n);
            for i in 0..n {
                lo.push((sv(i) * (in_low as f64 - zv(i))) as f32);
                hi.push((sv(i) * (in_high as f64 - zv(i))) as f32);
            }
            (lo, hi)
        };

        let mut bounds_const = |vals: Vec<f32>, name: &str| -> ValueId {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            build_const(
                rw,
                op,
                scale_ty.clone(),
                bytes,
                Some(ElemType::F32),
                &format!("{loc}.{name}"),
            )
        };
        let out_low_const = bounds_const(out_low_vals, "fq_out_low");
        let out_high_const = bounds_const(out_high_vals, "fq_out_high");

        // :349-353 — the FakeQuantize itself
        let fq = rw.create_before(
            op,
            FAKE_QUANTIZE(),
            vec![
                float_weights,
                in_low_const,
                in_high_const,
                out_low_const,
                out_high_const,
            ],
            vec![fq_result_ty],
        );
        rw.ctx.op_mut(fq).loc = Some(format!("{loc}.fq"));
        rw.ctx.set_attr(
            fq,
            "levels_or_low_fp_type",
            Attribute::Int {
                value: levels,
                width: 64,
            },
        );
        rw.ctx
            .set_attr(fq, "auto_broadcast", Attribute::Str("NUMPY".into()));

        // :355-391 — capture the original f32 scales/ZPs as the
        // discardable precise-params attrs (ConvertPrecisionToFP later
        // rounds the bounds consts; SplitFakeQuant reads these instead)
        let mut precise_scales: Vec<f64> = scale_vals;
        if precise_zero_points.is_empty() {
            precise_zero_points = vec![0; precise_scales.len()];
        }
        if precise_scales.len() == 1 && precise_zero_points.len() > 1 {
            precise_scales = vec![precise_scales[0]; precise_zero_points.len()];
        } else if precise_zero_points.len() == 1 && precise_scales.len() > 1 {
            precise_zero_points = vec![precise_zero_points[0]; precise_scales.len()];
        }
        if precise_scales.len() == precise_zero_points.len() {
            rw.ctx.set_attr(
                fq,
                "vpux.fq_precise_scales",
                Attribute::FloatArray(precise_scales),
            );
            rw.ctx.set_attr(
                fq,
                "vpux.fq_precise_zero_points",
                Attribute::IntArray(precise_zero_points.iter().map(|&v| v as i64).collect()),
            );
        }

        let fq_out = result_of(rw.ctx, fq);
        rw.ctx.replace_all_uses_with(result_of(rw.ctx, op), fq_out);
        rw.ctx.erase_op(op);
        Ok(true)
    }
}

pub struct ConvertDynamicDequantizeToFakeQuantizePass;

impl Pass for ConvertDynamicDequantizeToFakeQuantizePass {
    fn name(&self) -> &'static str {
        "IE.convert-dynamic-dequantize-to-fake-quantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_dynamic_dequantize_to_fakequantize.cpp:400-414"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        // :400-414 safeRunOnFunc — applyPatternsGreedily (the
        // collect-and-apply driver is this substrate's greedy form)
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertDynamicDequantizeToFakeQuantize));
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::DimsOrder;
    use crate::vpux::ir::{create_op_at, InsertPos};

    fn ddq(
        ctx: &mut IrContext,
        block: crate::vpux::ir::BlockId,
        input: ValueId,
        scale: ValueId,
    ) -> OpId {
        let out_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let op = create_op_at(
            ctx,
            DYNAMIC_DEQUANTIZE(),
            vec![input, scale],
            vec![out_ty],
            None,
            InsertPos::BlockEnd(block),
        );
        ctx.set_attr(op, "dst_elem_type", Attribute::Str("f16".into()));
        ctx.set_attr(op, "weights_import_dyn_dequant", Attribute::Unit);
        op
    }

    fn const_f32(ctx: &mut IrContext, block: crate::vpux::ir::BlockId, vals: &[f32]) -> ValueId {
        let ty = NdType::new(
            Shape(vec![vals.len() as i64]),
            DimsOrder::C,
            ElemType::F32,
            MemoryKind::DDR,
        );
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let op = create_op_at(
            ctx,
            DECLARE(),
            vec![],
            vec![ty],
            None,
            InsertPos::BlockEnd(block),
        );
        // MILE-46 (memory): ONE Arc, two attr references
        let shared: std::sync::Arc<[u8]> = bytes.into();
        ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
        ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
        ctx.op(op).results[0]
    }

    #[test]
    fn rewrites_weights_import_dyn_deq_to_fake_quantize() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // raw si4 weights const
        let w_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::I4,
            MemoryKind::DDR,
        );
        let w = create_op_at(
            &mut ctx,
            DECLARE(),
            vec![],
            vec![w_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(w, "content", Attribute::Bytes(vec![0u8; 4].into()));
        ctx.set_attr(w, "content_bytes", Attribute::Bytes(vec![0u8; 4].into()));
        let w_val = ctx.op(w).results[0];
        let scale = const_f32(&mut ctx, blk, &[0.5]);
        let ddq_op = ddq(&mut ctx, blk, w_val, scale);
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(ConvertDynamicDequantizeToFakeQuantize
            .match_and_rewrite(ddq_op, &mut rw)
            .unwrap());
        // a FakeQuantize exists with levels=16, i4 storage interval
        // [-8, 7], out bounds = 0.5 * [-8, 7]
        let mut fq = None;
        for op in ctx.walk_block(blk) {
            if ctx.op(op).name == FAKE_QUANTIZE() {
                fq = Some(op);
            }
        }
        let fq = fq.expect("FakeQuantize exists");
        match ctx.get_attr(fq, "levels_or_low_fp_type") {
            Some(Attribute::Int { value, .. }) => assert_eq!(*value, 16),
            a => panic!("levels attr {a:?}"),
        }
        // 5 operands: weights, il, ih, ol, oh
        assert_eq!(ctx.op(fq).operands.len(), 5);
        // out bounds = scale * in bounds: read the ol/oh consts
        let ol = ctx.op(fq).operands[3];
        let ol_vals = read_const_as_doubles(&ctx, ol).unwrap().unwrap();
        let oh = ctx.op(fq).operands[4];
        let oh_vals = read_const_as_doubles(&ctx, oh).unwrap().unwrap();
        assert_eq!(ol_vals, vec![-4.0]);
        assert_eq!(oh_vals, vec![3.5]);
        // the precise params were captured
        match ctx.get_attr(fq, "vpux.fq_precise_scales") {
            Some(Attribute::FloatArray(v)) => assert_eq!(v, &vec![0.5]),
            a => panic!("precise scales {a:?}"),
        }
    }

    #[test]
    fn declines_unmarked_dyn_deq() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let w_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::I4,
            MemoryKind::DDR,
        );
        let w = create_op_at(
            &mut ctx,
            DECLARE(),
            vec![],
            vec![w_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(w, "content", Attribute::Bytes(vec![0u8; 4].into()));
        let w_val = ctx.op(w).results[0];
        let scale = const_f32(&mut ctx, blk, &[0.5]);
        let ddq_op = ddq(&mut ctx, blk, w_val, scale);
        // remove the marker entirely (hasAttr is presence-based)
        ctx.op_mut(ddq_op)
            .attrs
            .remove("weights_import_dyn_dequant");
        ctx.op_mut(ddq_op)
            .attrs
            .remove("vpux.weights_import_dyn_dequant");
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(!ConvertDynamicDequantizeToFakeQuantize
            .match_and_rewrite(ddq_op, &mut rw)
            .unwrap());
    }
}
