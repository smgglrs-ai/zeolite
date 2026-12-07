//! ConvertConstantDynamicDequantizeToDequantize — 1:1 from
//! `dialect/IE/transforms/passes/
//! convert_const_dynamic_dequantize_to_dequantize.cpp`
//! (the arch40xx LowPrecision member, NPU40XX/dialect/IE/transforms/
//! pipelines.cpp:47 — right after the second ConvertDQRawDataType-
//! ToQuantized site :46, before the canonicalizer that folds the
//! QuantizeCast into the weight const :49).
//!
//! Rewrites IE.DynamicDequantize whose scale and optional zero-point
//! operands are constants (and which carries the synthetic marker —
//! only compiler-created DynDeqs are touched, model-original ones are
//! not) into:
//!
//!   IE.QuantizeCast  -- embeds the const scales/zps into the
//!                      quant.uniform element type
//!   IE.Dequantize    -- static dequantization, the form the downstream
//!                      LowPrecision members (fuse-quantized-ops,
//!                      convert-to-mixed-precision) consume
//!
//! This is the bridge-adaptation pass (the reference's own header
//! comment): higher-level passes express weights quantization via
//! DynamicDequantize while the rest of the pipeline uses the static
//! Dequantize representation.
//!
//! THE SUBSTRATE NOTE (recorded): the reference attr is
//! `vpux.synthetic_dyn_dequant` (dynamic_dequantize_utils.hpp:17); this
//! substrate's earlier DynDeq builders stamped the bare
//! `synthetic_dyn_dequant` spelling (merge-parallel-FC, unroll-group-
//! quantize) — the pattern accepts BOTH spellings, the marker
//! semantics are identical.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{ElemType, NdType, QuantStorage, QuantizedType, QUANT_FLAG_SIGNED};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const QUANTIZE_CAST: fn() -> OpName = || OpName::new("IE", "QuantizeCast");
const DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "Dequantize");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// :81 — the synthetic-marker gate. Only compiler-created DynDeqs
/// (SplitFakeQuant / ConsolidateWeightsDequantization products) are
/// converted; model-original DynamicDequantize ops must not be touched.
fn has_synthetic_marker(ctx: &IrContext, op: OpId) -> bool {
    ctx.get_attr(op, "vpux.synthetic_dyn_dequant").is_some()
        || ctx.get_attr(op, "synthetic_dyn_dequant").is_some()
}

/// IE::readConstAsDoubles (utils/const_attributes.cpp:94-106) — the
/// folded content read as f64. The fold resolves the const's transform
/// chain; on this substrate the storage element is the declared elem
/// or the `storage_elem` override a folded CastElemType left behind
/// (moveBuffer keeps the source bytes).
pub(crate) fn read_const_as_doubles(
    ctx: &IrContext,
    v: ValueId,
) -> Result<Option<Vec<f64>>, String> {
    let Some(def) = ctx.defining_op(v) else {
        return Ok(None);
    };
    if ctx.op(def).name != DECLARE() {
        return Ok(None);
    }
    let ty = ctx.value(v).ty.clone();
    // the payload may ride as Bytes under either spelling (import
    // consts keep "content" as the Opaque print form; pass-materialized
    // consts may keep "content" symbolic) — take whichever is Bytes
    let bytes = [
        ctx.get_attr(def, "content"),
        ctx.get_attr(def, "content_bytes"),
    ]
    .into_iter()
    .flatten()
    .find_map(|a| match a {
        Attribute::Bytes(b) => Some(b.clone()),
        _ => None,
    });
    let bytes = match bytes {
        Some(b) => b,
        None => return Ok(None),
    };
    let n = ty.shape.raw().iter().product::<i64>() as usize;
    let elem = crate::vpux::dialect::ie::storage_elem_of(ctx, def).unwrap_or(ty.elem_type);
    let mut out = Vec::with_capacity(n);
    match elem {
        ElemType::F16 => {
            let mut i = 0;
            while i + 1 < bytes.len() {
                let b = u16::from_le_bytes([bytes[i], bytes[i + 1]]);
                out.push(crate::vpux::dialect::ie::f16_bits_to_f32_pub(b) as f64);
                i += 2;
            }
        }
        ElemType::F32 => {
            let mut i = 0;
            while i + 3 < bytes.len() {
                let b = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
                out.push(f32::from_bits(b) as f64);
                i += 4;
            }
        }
        ElemType::F64 => {
            let mut i = 0;
            while i + 7 < bytes.len() {
                let b = u64::from_le_bytes([
                    bytes[i],
                    bytes[i + 1],
                    bytes[i + 2],
                    bytes[i + 3],
                    bytes[i + 4],
                    bytes[i + 5],
                    bytes[i + 6],
                    bytes[i + 7],
                ]);
                out.push(f64::from_bits(b));
                i += 8;
            }
        }
        _ => {
            return Err(format!(
                "readConstAsDoubles: scale content elem {elem:?} not translated"
            ))
        }
    }
    Ok(Some(out))
}

/// IE::readConstAsInt64 (utils/const_attributes.cpp:108-121) — the
/// folded content read as i64. The reference's dispatchByElemType maps
/// signless integers to UNSIGNED C++ types (uint8_t...) — negative
/// values like -10 read as 246; the caller sign-extends (:199-211).
pub(crate) fn read_const_as_u64(ctx: &IrContext, v: ValueId) -> Result<Option<Vec<u64>>, String> {
    let Some(def) = ctx.defining_op(v) else {
        return Ok(None);
    };
    if ctx.op(def).name != DECLARE() {
        return Ok(None);
    };
    let ty = ctx.value(v).ty.clone();
    // the payload may ride as Bytes under either spelling (import
    // consts keep "content" as the Opaque print form; pass-materialized
    // consts may keep "content" symbolic) — take whichever is Bytes
    let bytes = [
        ctx.get_attr(def, "content"),
        ctx.get_attr(def, "content_bytes"),
    ]
    .into_iter()
    .flatten()
    .find_map(|a| match a {
        Attribute::Bytes(b) => Some(b.clone()),
        _ => None,
    });
    let bytes = match bytes {
        Some(b) => b,
        None => return Ok(None),
    };
    let elem = crate::vpux::dialect::ie::storage_elem_of(ctx, def).unwrap_or(ty.elem_type);
    let width = elem.bit_width() as usize;
    if width == 0 || width % 8 != 0 {
        // sub-byte zp consts: the reference reads the ZP through an
        // f32 view (zpShiftAttr = content.transform().castElemType<
        // f32> then getValues<float>, :135-141) — Content::getValues
        // converts the sub-byte storage elementwise. Decline loudly
        // (the packed nibble read is the materialize_elem_bytes
        // surface, not this reader's).
        return Err(format!(
            "readConstAsInt64: zp content elem {elem:?} (sub-byte) not translated"
        ));
    }
    let bw = width / 8;
    let n = bytes.len() / bw;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let w = &bytes[i * bw..(i + 1) * bw];
        let mut v: u64 = 0;
        for (j, b) in w.iter().enumerate() {
            v |= (*b as u64) << (8 * j);
        }
        out.push(v);
    }
    Ok(Some(out))
}

/// Const::ContentAttr::fold().isSplat() over the zp const — a splat ZP
/// is effectively per-tensor and contributes no axis information
/// (:161-165). On this substrate a splat is an all-equal value window
/// (the folded read).
fn const_is_splat(ctx: &IrContext, v: ValueId) -> Result<bool, String> {
    let vals = read_const_as_u64(ctx, v)?;
    Ok(match vals {
        Some(vs) => vs.windows(2).all(|w| w[0] == w[1]),
        None => false,
    })
}

/// buildQuantTypeWithEmbeddedParams (:67-84) — the new quantized
/// element type with the const scales/zps embedded. scales.size()==1
/// -> Uniform; otherwise UniformPerAxis at quantAxis.
fn build_quant_type_with_embedded_params(
    flags: u32,
    storage: QuantStorage,
    expressed: ElemType,
    storage_min: i64,
    storage_max: i64,
    scales: Vec<f64>,
    zero_points: Vec<i64>,
    quant_axis: i32,
) -> Result<QuantizedType, String> {
    if scales.len() != zero_points.len() {
        return Err(format!(
            "scales and zeroPoints must have the same size, got {} vs {}",
            scales.len(),
            zero_points.len()
        ));
    }
    if scales.len() == 1 {
        Ok(QuantizedType::Uniform {
            flags,
            storage,
            expressed,
            scale: scales[0],
            zero_point: zero_points[0],
            storage_min,
            storage_max,
        })
    } else {
        Ok(QuantizedType::UniformPerAxis {
            flags,
            storage,
            expressed,
            scales,
            zero_points,
            quantized_dim: quant_axis,
            storage_min,
            storage_max,
        })
    }
}

/// The pattern (:46-63 `ConvertConstantDynamicDequantizeToDequantize`).
struct ConvertConstantDynamicDequantizeToDequantize;

impl RewritePattern for ConvertConstantDynamicDequantizeToDequantize {
    fn name(&self) -> &'static str {
        "convert-constant-dynamic-dequantize-to-dequantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_const_dynamic_dequantize_to_dequantize.cpp:46-63"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DYNAMIC_DEQUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DYNAMIC_DEQUANTIZE() {
            return Ok(false);
        }
        // :76-83 — only synthetically created DynamicDequantize ops
        if !has_synthetic_marker(rw.ctx, op) {
            return Ok(false);
        }

        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() < 2 {
            return Err(format!(
                "DynamicDequantize with {} operands (expected input+scale[+zp])",
                operands.len()
            ));
        }
        let input_val = operands[0];
        let scale_val = operands[1];
        let zp_val = operands.get(2).copied();

        // :85-93 — both scale and optional ZP must be compile-time
        // constants
        let Some(scale_def) = rw.ctx.defining_op(scale_val) else {
            return Ok(false);
        };
        if rw.ctx.op(scale_def).name != DECLARE() {
            return Ok(false);
        }
        if let Some(zv) = zp_val {
            match rw.ctx.defining_op(zv) {
                Some(d) if rw.ctx.op(d).name == DECLARE() => {}
                None => return Ok(false),
                _ => return Ok(false),
            }
        }

        let input_ty = rw.ctx.value(input_val).ty.clone();
        let dst_elem = rw
            .ctx
            .get_attr(op, "dst_elem_type")
            .and_then(|a| a.as_str().map(|s| s.to_string()))
            .ok_or_else(|| "DynamicDequantize without dst_elem_type".to_string())?;
        let expressed = ElemType::from_name(&dst_elem)
            .ok_or_else(|| format!("DynamicDequantize dst_elem_type {dst_elem}"))?;

        // :95-151 — extract storage parameters from either an
        // already-quantized input or a raw storage type
        let mut flags: u32 = 0;
        let mut storage_min: i64 = 0;
        let mut storage_max: i64 = 0;
        let base_qtype = input_ty.quant.as_deref().cloned();
        match &base_qtype {
            Some(q) => {
                // isa<QuantizedType>: flags/storage/min/max from the type
                flags = q.flags();
                storage_min = q.storage_min();
                storage_max = q.storage_max();
            }
            None => {
                let elem = input_ty.elem_type;
                if !elem.is_integer() {
                    // :139-150 — the raw float / quantile storage arm
                    // (getStorageParams on low-fp spellings); this
                    // substrate has no low-fp ElemType form — decline
                    // loudly per the recorded substrate boundary.
                    return Err(format!(
                        "unsupported input element type {} (low-fp/quantile raw arm not translated)",
                        elem.name()
                    ));
                }
                // :119-131 — the IntegerType arm
                let is_signed = elem.is_signed_int();
                flags = if is_signed { QUANT_FLAG_SIGNED } else { 0 };
                let (mn, mx) = elem.int_storage_range()?;
                storage_min = mn as i64;
                storage_max = mx as i64;
            }
        }

        // :153-176 — the quantization axis from the scale shape,
        // falling back to the ZP shape when scale is per-tensor
        // (all dims 1) but ZP is per-channel (non-splat)
        let scale_shape = rw.ctx.value(scale_val).ty.shape.raw().to_vec();
        let mut non_one_axes: Vec<i32> = Vec::new();
        for (i, &dim) in scale_shape.iter().enumerate() {
            if dim != 1 {
                non_one_axes.push(i as i32);
            }
        }
        if let Some(zv) = zp_val {
            if non_one_axes.is_empty() && !const_is_splat(rw.ctx, zv)? {
                let zp_shape = rw.ctx.value(zv).ty.shape.raw().to_vec();
                for (i, &dim) in zp_shape.iter().enumerate() {
                    if dim != 1 {
                        non_one_axes.push(i as i32);
                    }
                }
            }
        }
        if non_one_axes.len() > 1 {
            return Ok(false);
        }
        let quant_axis = non_one_axes.first().copied().unwrap_or(0);

        let mut scales = read_const_as_doubles(rw.ctx, scale_val)?
            .ok_or_else(|| "scale const read failed".to_string())?;

        // :180-236 — zero points: the explicit ZP tensor (primary) or
        // inherited from the input quant type; scalar broadcast; the
        // signed-storage sign-extension (:199-211).
        let mut zero_points: Vec<i64>;
        if let Some(zv) = zp_val {
            let raw =
                read_const_as_u64(rw.ctx, zv)?.ok_or_else(|| "zp const read failed".to_string())?;
            zero_points = raw.iter().map(|&v| v as i64).collect();

            // sign-extend from the ZP element bit width when the
            // quantized storage type is signed (dispatchByElemType maps
            // signless ints to unsigned C++ types: -10 reads as 246)
            let zp_elem = rw.ctx.value(zv).ty.elem_type;
            let is_signed = (flags & QUANT_FLAG_SIGNED) != 0;
            if is_signed && zp_elem.is_integer() {
                let bit_width = zp_elem.bit_width() as i64;
                if bit_width < 64 {
                    let shift = 64 - bit_width;
                    for zp in zero_points.iter_mut() {
                        *zp = (*zp << shift) >> shift;
                    }
                }
            }

            // :218-221 — collapse all-equal ZP arrays to a single value
            if zero_points.len() > 1 && zero_points.windows(2).all(|w| w[0] == w[1]) {
                zero_points.truncate(1);
            }
            // :223-231 — the scalar broadcasts
            if zero_points.len() == 1 {
                zero_points = vec![zero_points[0]; scales.len()];
            } else if scales.len() == 1 {
                scales = vec![scales[0]; zero_points.len()];
            } else if zero_points.len() != scales.len() {
                return Ok(false);
            }
        } else {
            // :233-248 — no explicit ZP tensor: inherit from the
            // input's quantized element type or default to zero
            zero_points = match &base_qtype {
                Some(QuantizedType::UniformPerAxis { zero_points, .. }) => zero_points.clone(),
                Some(QuantizedType::Uniform { zero_point, .. }) => {
                    vec![*zero_point; scales.len()]
                }
                _ => vec![0; scales.len()],
            };
        }

        // The storage side of the new type: the reference re-uses the
        // input's storage type verbatim (the IntegerType arm rebuilds it
        // at the same width/signedness; the quantized arm takes
        // qType.getStorageType()). NOTE the width/signedness re-derive:
        // the raw si4 input arm builds the storage from the INPUT elem.
        let storage = match &base_qtype {
            Some(q) => q.storage().clone(),
            None => QuantStorage::Elem(input_ty.elem_type),
        };

        let new_qtype = build_quant_type_with_embedded_params(
            flags,
            storage,
            expressed,
            storage_min,
            storage_max,
            scales,
            zero_points,
            quant_axis,
        )?;
        new_qtype.verify()?;

        // :250-262 — if the input is already a quantized type with REAL
        // scale/ZP (not the identity placeholder ConvertDQRaw inserted),
        // apply Dequantize directly without a QuantizeCast (a cast here
        // would introduce an f32-precision-loss type mismatch that
        // blocks FuseOutstandingDequant).
        if let Some(q) = &base_qtype {
            let is_identity_placeholder = matches!(
                q,
                QuantizedType::Uniform { scale, zero_point, .. }
                    if *scale == 1.0 && *zero_point == 0
            );
            if !is_identity_placeholder {
                let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
                let deq = rw.create_before(op, DEQUANTIZE(), vec![input_val], vec![out_ty]);
                rw.ctx
                    .set_attr(deq, "dst_elem_type", Attribute::Str(dst_elem));
                let deq_out = rw.ctx.op(deq).results[0];
                rw.ctx
                    .replace_all_uses_with(rw.ctx.op(op).results[0], deq_out);
                rw.ctx.erase_op(op);
                return Ok(true);
            }
        }

        // :264-272 — the raw-storage / identity-placeholder arm: embed
        // the reconstructed quant type via QuantizeCast before
        // Dequantize.
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let cast_ty = input_ty.with_quant(std::rc::Rc::new(new_qtype));
        let cast = rw.create_before(op, QUANTIZE_CAST(), vec![input_val], vec![cast_ty]);
        rw.ctx.op_mut(cast).loc = Some(format!("{loc}.quant_cast"));
        rw.ctx.set_attr(
            cast,
            "dst_elem_type",
            Attribute::Str(
                rw.ctx
                    .value(rw.ctx.op(cast).results[0])
                    .ty
                    .quant
                    .as_ref()
                    .unwrap()
                    .to_mlir_string(),
            ),
        );
        let cast_out = rw.ctx.op(cast).results[0];
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let deq = rw.create_before(op, DEQUANTIZE(), vec![cast_out], vec![out_ty]);
        rw.ctx
            .set_attr(deq, "dst_elem_type", Attribute::Str(dst_elem));
        let deq_out = rw.ctx.op(deq).results[0];
        rw.ctx
            .replace_all_uses_with(rw.ctx.op(op).results[0], deq_out);
        rw.ctx.erase_op(op);
        Ok(true)
    }
}

pub struct ConvertConstantDynamicDequantizeToDequantizePass;

impl Pass for ConvertConstantDynamicDequantizeToDequantizePass {
    fn name(&self) -> &'static str {
        "IE.convert-constant-dynamic-dequantize-to-dequantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_const_dynamic_dequantize_to_dequantize.cpp:275-283"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        // :275-283 safeRunOnFunc — collectOpsAndApplyPatterns
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertConstantDynamicDequantizeToDequantize));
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
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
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
        ctx.set_attr(op, "vpux.synthetic_dyn_dequant", Attribute::Unit);
        op
    }

    fn const_f16(ctx: &mut IrContext, block: crate::vpux::ir::BlockId, vals: &[f32]) -> ValueId {
        let ty = NdType::new(
            Shape(vec![vals.len() as i64]),
            DimsOrder::C,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| {
                crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(*v).to_le_bytes()
            })
            .collect();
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
    fn rewrites_synthetic_const_scale_dyn_deq() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // raw i4 input
        let arg_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::I4,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(blk, arg_ty.clone());
        let scale = const_f16(&mut ctx, blk, &[0.5, 0.25]);
        let ddq_op = ddq(&mut ctx, blk, arg, scale);
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(ConvertConstantDynamicDequantizeToDequantize
            .match_and_rewrite(ddq_op, &mut rw)
            .unwrap());
        // the DynDeq is detached (erased — the arena keeps the shell)
        assert!(ctx.users(ctx.op(ddq_op).results[0]).is_empty());
        // find the Dequantize
        let mut found_deq = None;
        for op in ctx.walk_block(blk) {
            if ctx.op(op).name == DEQUANTIZE() {
                found_deq = Some(op);
            }
        }
        let deq = found_deq.expect("Dequantize exists");
        // its input is a QuantizeCast whose type embeds the 2 scales
        let cast_in = ctx.op(deq).operands[0];
        let cast_ty = ctx.value(cast_in).ty.clone();
        assert!(cast_ty.is_quantized());
        match cast_ty.quant.as_deref().unwrap() {
            QuantizedType::UniformPerAxis {
                scales,
                zero_points,
                quantized_dim,
                ..
            } => {
                assert_eq!(scales, &vec![0.5, 0.25]);
                // no explicit zp -> inherited zero default
                assert_eq!(zero_points, &vec![0, 0]);
                assert_eq!(*quantized_dim, 0);
            }
            _ => panic!("wrong form"),
        }
    }

    #[test]
    fn declines_without_synthetic_marker() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let arg_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::I4,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(blk, arg_ty.clone());
        let scale = const_f16(&mut ctx, blk, &[1.0]);
        let ddq_op = ddq(&mut ctx, blk, arg, scale);
        // remove the marker entirely (hasAttr is presence-based)
        ctx.op_mut(ddq_op)
            .attrs
            .remove("vpux.synthetic_dyn_dequant");
        ctx.op_mut(ddq_op).attrs.remove("synthetic_dyn_dequant");
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(!ConvertConstantDynamicDequantizeToDequantize
            .match_and_rewrite(ddq_op, &mut rw)
            .unwrap());
    }

    #[test]
    fn declines_non_const_scale() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let arg_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::I4,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(blk, arg_ty.clone());
        let dyn_scale = ctx.add_block_arg(
            blk,
            NdType::new(Shape(vec![1]), DimsOrder::C, ElemType::F16, MemoryKind::DDR),
        );
        let ddq_op = ddq(&mut ctx, blk, arg, dyn_scale);
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(!ConvertConstantDynamicDequantizeToDequantize
            .match_and_rewrite(ddq_op, &mut rw)
            .unwrap());
    }

    #[test]
    fn identity_placeholder_quant_input_gets_the_cast_arm() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // identity-quantized input (ConvertDQRaw's placeholder)
        let mut q_ty = NdType::new(
            Shape(vec![8, 4]),
            DimsOrder::NC,
            ElemType::I4,
            MemoryKind::DDR,
        );
        q_ty.quant = Some(std::rc::Rc::new(QuantizedType::Uniform {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I4),
            expressed: ElemType::F16,
            scale: 1.0,
            zero_point: 0,
            storage_min: -8,
            storage_max: 7,
        }));
        let arg = ctx.add_block_arg(blk, q_ty);
        let scale = const_f16(&mut ctx, blk, &[0.5]);
        let ddq_op = ddq(&mut ctx, blk, arg, scale);
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(ConvertConstantDynamicDequantizeToDequantize
            .match_and_rewrite(ddq_op, &mut rw)
            .unwrap());
        // QuantizeCast exists with the embedded scale 0.5 (per-tensor:
        // single scale)
        let mut found = None;
        for op in ctx.walk_block(blk) {
            if ctx.op(op).name == QUANTIZE_CAST() {
                found = Some(op);
            }
        }
        let cast = found.expect("QuantizeCast exists");
        match ctx
            .value(ctx.op(cast).results[0])
            .ty
            .quant
            .as_deref()
            .unwrap()
        {
            QuantizedType::Uniform {
                scale, zero_point, ..
            } => {
                assert_eq!(*scale, 0.5);
                assert_eq!(*zero_point, 0);
            }
            _ => panic!("wrong form"),
        }
    }
}
