//! `IE::createConvertPadToConcatPass` — dialect/IE/transforms/passes/
//! convert_pad_to_concat.cpp (189 l), 1:1 — the LAST member of the
//! AdjustForVU pad family.
//!
//! The pipeline position: the 18th member of
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp
//! :402) — after the rewriter-executor member, before
//! ConvertDepth2SpaceLayer (:403).
//!
//! ReplacePadWithConstAndConcat (:69-152): a CONSTANT-mode IE.Pad
//! (dynamic tensors and missing pad ATTRs decline; a missing
//! pad_value_attr is the one loud arm) unwraps per axis from the LAST
//! dim up into [begin const?, input, end const?] and one per-axis
//! IE.Concat — constShape[ind] = ind < reversedAxis ? inputShape :
//! outputShape (:129-132), constContentShape's axis dim replaced by
//! the pad (:114-115), the const's elem type via getConstElemType
//! (:38-49): the per-axis OUTPUT quant TILED on the quantized dim
//! (tileScalesAndZP's offset window over the scales/zero-points) or
//! the input's elem type. createConstContent (:25-36) builds the f32
//! splat base with castElemType + reorder riding the ContentAttr
//! transform chain (the identity reorder the reference's own print
//! elides).
//!
//! The driver (:169-179): the reference runs
//! mlir::applyPatternsGreedily with the DEFAULT OperationFolder
//! population — each fixpoint iteration re-walks the block through
//! the folder, which CSEs duplicate constants and hoists every
//! constant to the block front (FoldUtils.cpp:113-166). The pass's
//! own lit output pins both: the per-tensor quant case reuses ONE
//! const on both sides of the concat, and the multi-axis cases'
//! CHECK-DAG const blocks complete before the first concat. The
//! substrate form is drivers::apply_patterns_greedily_const_folder.

use std::rc::Rc;

use crate::vpux::dialect::ie::append_loc_str;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, QuantStorage, QuantizedType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::apply_patterns_greedily_const_folder;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PAD: fn() -> OpName = || OpName::new("IE", "Pad");
const CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");

/// extractPads (IE/utils/pad_extract.cpp:20-26) — the ATTR arm: a
/// missing attr is a decline (the reference's mlir::failure).
fn extract_pads(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

/// IE::hasDynamicTensors (IE/utils/dynamic_shape_utils.cpp) on the
/// static-substrate form: any dynamic dim on any operand/result.
fn has_dynamic_tensors(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    od.operands
        .iter()
        .chain(od.results.iter())
        .any(|&v| ctx.value(v).ty.shape.is_dynamic())
}

/// tileScalesAndZP (utils/quantization.cpp:358-398 — the ShapeRef
/// shape / ShapeRef offsets / ShapeRef strides overload; the caller
/// passes no strides): the per-axis scales/zero_points sliced to the
/// const's window on the quantized dim; the full-cover window returns
/// the type unchanged; the slice rebuilds via getPerAxisTypeElem
/// (:214-229 — the flags/storage/expressed/quantizedDim/bounds frame
/// kept).
fn tile_scales_and_zp(
    per_axis_q: &QuantizedType,
    shape: &[i64],
    offsets: &[i64],
) -> Result<Rc<QuantizedType>, String> {
    let QuantizedType::UniformPerAxis {
        scales,
        zero_points,
        quantized_dim,
        ..
    } = per_axis_q
    else {
        // (:359-360) — VPUX_THROW_WHEN
        return Err("perAxisQType should be a UniformQuantizedPerAxisType!".into());
    };
    // (:362) — the offsets/shape rank match
    if offsets.len() != shape.len() {
        return Err(format!(
            "Offsets '{offsets:?}' doesn't match shape '{shape:?}'"
        ));
    }
    // (:366-368) — the quantized dim must be inside the shape
    let q_dim = *quantized_dim as usize;
    if shape.len() <= q_dim {
        return Err(format!(
            "Unsupported shape size {}. Quantized dimension index {quantized_dim}",
            shape.len()
        ));
    }
    // (:370-372)
    let q_slice_size = shape[q_dim];
    let q_slice_offset = offsets[q_dim];
    if q_slice_size < 0 || q_slice_offset < 0 {
        return Err(format!(
            "Negative quantized window: offset {q_slice_offset}, size {q_slice_size}"
        ));
    }
    // (:377-379) — the full-cover window keeps the type
    if q_slice_offset == 0 && q_slice_size as usize == scales.len() {
        return Ok(Rc::new(per_axis_q.clone()));
    }
    // (:385-387) — strides empty: the plain slice (ArrayRef::slice's
    // bounds expectation, loud)
    let (off, size) = (q_slice_offset as usize, q_slice_size as usize);
    if off + size > scales.len() {
        return Err(format!(
            "Slice exceeds full type length: {off} + {size} > {}",
            scales.len()
        ));
    }
    let QuantizedType::UniformPerAxis {
        flags,
        storage,
        expressed,
        storage_min,
        storage_max,
        ..
    } = per_axis_q
    else {
        unreachable!();
    };
    Ok(Rc::new(QuantizedType::UniformPerAxis {
        flags: *flags,
        storage: storage.clone(),
        expressed: *expressed,
        scales: scales[off..off + size].to_vec(),
        zero_points: zero_points[off..off + size].to_vec(),
        quantized_dim: *quantized_dim,
        storage_min: *storage_min,
        storage_max: *storage_max,
    }))
}

/// getConstElemType (:38-49): the per-axis OUTPUT quant tiled on the
/// quantized dim when the reversed axis IS the quantized dim, the
/// INPUT elem type otherwise. On the substrate the storage elem class
/// never changes — the QUANT decoration is the analogue (the input's
/// quant, or the tiled output quant).
fn get_const_elem_type(
    const_shape: &[i64],
    input_shape_size: usize,
    reversed_axis: usize,
    quant_axis_offset: i64,
    input_quant: Option<Rc<QuantizedType>>,
    output_quant: Option<Rc<QuantizedType>>,
) -> Result<Option<Rc<QuantizedType>>, String> {
    if let Some(q) = &output_quant {
        if let QuantizedType::UniformPerAxis { quantized_dim, .. } = &**q {
            // (:42) — reversedAxis == checked_cast<size_t>(qDim)
            if reversed_axis == *quantized_dim as usize {
                // (:43-44) — the all-zero offsets with the quantized
                // dim's window offset
                let mut offsets = vec![0i64; input_shape_size];
                offsets[*quantized_dim as usize] = quant_axis_offset;
                // (:45)
                return tile_scales_and_zp(q, const_shape, &offsets).map(Some);
            }
        }
    }
    // (:48) — inputType
    Ok(input_quant)
}

/// The MATERIALIZED window of the const's splat at its FINAL element
/// type (the substrate's content_bytes — what every downstream
/// consumer reads): the float storage keeps the value's own bits; a
/// quantized storage quantizes with the FIRST scale/zero-point of the
/// (possibly tiled) quant type (the per-channel values the
/// reference's ContentAttr computes lazily stay symbolic — one splat
/// element stands for the count on lit_splat_count, as the parser's
/// own splat model does).
fn materialize_splat_bytes(
    pad_value: f64,
    quant: &Option<Rc<QuantizedType>>,
    elem: ElemType,
) -> Vec<u8> {
    match quant {
        None => {
            crate::vpux::lit::mlir::f64_to_elem_bytes(pad_value, elem).unwrap_or_else(|| vec![0])
        }
        Some(q) => {
            let (scale, zp) = match &**q {
                QuantizedType::Uniform {
                    scale, zero_point, ..
                } => (*scale, *zero_point),
                QuantizedType::UniformPerAxis {
                    scales,
                    zero_points,
                    ..
                } => (scales[0], zero_points[0]),
                QuantizedType::Quantile { .. } => (1.0, 0),
            };
            let v =
                ((pad_value / scale).round() as i64 + zp).clamp(q.storage_min(), q.storage_max());
            let QuantStorage::Elem(e) = q.storage() else {
                return vec![v as u8];
            };
            match e.bit_width() {
                8 => vec![v as u8],
                _ => v.to_le_bytes().to_vec(),
            }
        }
    }
}

/// createConstContent (:25-36): the f32 storage splat with
/// setup.castElemType(elemType).reorder(dataOrder) riding the
/// ContentAttr transform chain. The const's RESULT type is the content
/// type AFTER the chain (constContentShape at the final elem type in
/// the input's dims order); the print keeps the reference's SYMBOLIC
/// form — the f32 base window + the transform list (the identity
/// reorder the reference's own print elides).
#[allow(clippy::too_many_arguments)]
fn create_const_content(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    const_shape: &[i64],
    const_quant: &Option<Rc<QuantizedType>>,
    input_ty: &NdType,
    pad_value: f64,
) -> Result<ValueId, String> {
    // (:27-28) — RankedTensorType::get(constShape, f32); the ContentAttr
    // type after the setup chain is the result type
    let mut res_ty = NdType::new(
        Shape(const_shape.to_vec()),
        input_ty.order,
        input_ty.elem_type,
        input_ty.mem_kind,
    );
    res_ty.quant = const_quant.clone();
    let op = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![res_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    // the substrate reads the MATERIALIZED window; the print reads the
    // symbolic base (const_print_parts: lit_base_bytes at
    // lit_base_type, then lit_transforms)
    let total: i64 = const_shape.iter().product::<i64>().max(0);
    let materialized = materialize_splat_bytes(pad_value, const_quant, input_ty.elem_type);
    let shared: std::sync::Arc<[u8]> = materialized.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    // (:28-29) — the f32 splat base
    rw.ctx.set_attr(
        op,
        "lit_base_bytes",
        Attribute::Bytes((pad_value as f32).to_le_bytes().to_vec().into()),
    );
    let dims = const_shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x");
    rw.ctx.set_attr(
        op,
        "lit_base_type",
        Attribute::Opaque(format!("tensor<{dims}xf32>")),
    );
    rw.ctx.set_attr(
        op,
        "lit_splat_count",
        Attribute::Int {
            value: total,
            width: 64,
        },
    );
    // (:33-34) — setup.castElemType(elemType).reorder(dataOrder)
    let cast_arg = match const_quant {
        Some(q) => q.to_mlir_string(),
        None => input_ty.elem_type.name().to_string(),
    };
    let mut transforms = format!("[#const.CastElemType<{cast_arg}>");
    if input_ty.order != DimsOrder::from_num_dims(const_shape.len()) {
        let name = input_ty.order.canonical_name();
        if name.is_empty() {
            // a non-canonical order prints the map form (the print-side
            // alias machinery resolves it)
            let perm: Vec<i64> = input_ty
                .order
                .to_permutation()
                .iter()
                .map(|d| d.0)
                .collect();
            let vars = (0..perm.len())
                .map(|i| format!("d{i}"))
                .collect::<Vec<_>>()
                .join(", ");
            let rhs = perm
                .iter()
                .map(|d| format!("d{d}"))
                .collect::<Vec<_>>()
                .join(", ");
            transforms.push_str(&format!(
                ", #const.Reorder<affine_map<({vars}) -> ({rhs})>>"
            ));
        } else {
            transforms.push_str(&format!(", #const.Reorder<#{name}>"));
        }
    }
    transforms.push(']');
    rw.ctx
        .set_attr(op, "lit_transforms", Attribute::Opaque(transforms));
    Ok(rw.ctx.op(op).results[0])
}

/// addPaddingConstForConcat (:107-120): the padding const exists only
/// when this axis has a pad on this side; constContentShape is the
/// constShape with the axis dim replaced by the pad; the elem type is
/// getConstElemType's (:116-117).
#[allow(clippy::too_many_arguments)]
fn add_padding_const_for_concat(
    rw: &mut PatternRewriter,
    anchor: OpId,
    orig_loc: &str,
    loc_suffix: &str,
    const_shape: &[i64],
    pads_shape_value: &[i64],
    value_range: &mut Vec<ValueId>,
    quant_axis_offset: i64,
    reversed_axis: usize,
    input_ty: &NdType,
    output_ty: &NdType,
    pad_value: f64,
) -> Result<(), String> {
    // (:110-112)
    if pads_shape_value[reversed_axis] == 0 {
        return Ok(());
    }
    // (:114-115)
    let mut const_content_shape = const_shape.to_vec();
    const_content_shape[reversed_axis] = pads_shape_value[reversed_axis];
    // (:116-117)
    let const_quant = get_const_elem_type(
        &const_content_shape,
        input_ty.shape.rank(),
        reversed_axis,
        quant_axis_offset,
        input_ty.quant.clone(),
        output_ty.quant.clone(),
    )?;
    // (:118-119)
    let loc = append_loc_str(orig_loc, &format!("{loc_suffix}_{reversed_axis}"));
    value_range.push(create_const_content(
        rw,
        anchor,
        &loc,
        &const_content_shape,
        &const_quant,
        input_ty,
        pad_value,
    )?);
    Ok(())
}

/// IE::ConcatOp::create's inferred result type (data_movement.cpp
/// :231-303 inferReturnTypeComponents): the first input's frame with
/// the axis dim grown to the SUM of the operand axis dims, and the
/// element type of inferOutElemTypeWithAxis
/// (IE/utils/elem_type_info_utils.cpp:321-371): a per-axis-quantized
/// FIRST input on the concat axis merges every operand's
/// scales/zero-points (concatScalesAndZP, utils/quantization.cpp
/// :564-586 — getPerAxisTypeElem's frame from the FIRST type);
/// otherwise the first input's element type.
pub(crate) fn infer_concat_out_type(
    ctx: &IrContext,
    operands: &[ValueId],
    axis: usize,
) -> Result<NdType, String> {
    let first_ty = ctx.value(operands[0]).ty.clone();
    let quant = match &first_ty.quant {
        Some(q)
            if matches!(
                &**q,
                QuantizedType::UniformPerAxis {
                    quantized_dim,
                    ..
                }
                if *quantized_dim as usize == axis
            ) =>
        {
            let mut scales: Vec<f64> = Vec::new();
            let mut zero_points: Vec<i64> = Vec::new();
            for &v in operands {
                let Some(vq) = ctx.value(v).ty.quant.clone() else {
                    return Err(
                        "Misaligned element types : not all of them are per-axis quantized".into(),
                    );
                };
                let QuantizedType::UniformPerAxis {
                    scales: s,
                    zero_points: z,
                    quantized_dim,
                    ..
                } = &*vq
                else {
                    return Err(
                        "Misaligned element types : not all of them are per-axis quantized".into(),
                    );
                };
                if *quantized_dim as usize != axis {
                    return Err(
                        "Misaligned element types : per-axis quantization is done on different axis"
                            .into(),
                    );
                }
                scales.extend_from_slice(s);
                zero_points.extend_from_slice(z);
            }
            let QuantizedType::UniformPerAxis {
                flags,
                storage,
                expressed,
                quantized_dim,
                storage_min,
                storage_max,
                ..
            } = &**first_ty.quant.as_ref().unwrap()
            else {
                unreachable!()
            };
            Some(Rc::new(QuantizedType::UniformPerAxis {
                flags: *flags,
                storage: storage.clone(),
                expressed: *expressed,
                scales,
                zero_points,
                quantized_dim: *quantized_dim,
                storage_min: *storage_min,
                storage_max: *storage_max,
            }))
        }
        _ => first_ty.quant.clone(),
    };
    let mut out_ty = first_ty;
    out_ty.quant = quant;
    let mut out_shape = out_ty.shape.raw().to_vec();
    out_shape[axis] = operands
        .iter()
        .map(|&v| ctx.value(v).ty.shape.raw()[axis])
        .sum();
    out_ty.shape = Shape(out_shape);
    Ok(out_ty)
}

struct ReplacePadWithConstAndConcat;

impl RewritePattern for ReplacePadWithConstAndConcat {
    fn name(&self) -> &'static str {
        "ConvertPadToConcatPass::ReplacePadWithConstAndConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_pad_to_concat.cpp:69-152"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(PAD())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != PAD() {
            return Ok(false);
        }
        // (:73-75) — only CONSTANT mode
        let is_constant = matches!(
            rw.ctx.get_attr(op, "mode"),
            Some(Attribute::Opaque(m)) if m.trim() == "#IE.pad_mode<CONSTANT>"
        );
        if !is_constant {
            return Ok(false);
        }
        // (:76-79) — skip this replacement if Pad is dynamic
        if has_dynamic_tensors(rw.ctx, op) {
            return Ok(false);
        }
        // (:81-89) — extractPads over the ATTR form (declines)
        let Some(pads_begin_value) = extract_pads(rw.ctx, op, "pads_begin_attr") else {
            return Ok(false);
        };
        let Some(pads_end_value) = extract_pads(rw.ctx, op, "pads_end_attr") else {
            return Ok(false);
        };
        // (:91-93) — VPUX_THROW_UNLESS: the pad value must be there
        let pad_value = match rw.ctx.get_attr(op, "pad_value_attr") {
            Some(Attribute::Opaque(t)) => {
                let t = t.trim();
                let t = t.strip_suffix(" : f64").unwrap_or(t);
                t.parse::<f64>()
                    .map_err(|e| format!("IE::PadOp has getPadValueAttr() == nullptr: {e}"))?
            }
            Some(Attribute::Float(f)) => *f,
            _ => return Err("IE::PadOp has getPadValueAttr() == nullptr".to_string()),
        };
        // the owned snapshot (the rewriter mutates below)
        let input = rw.ctx.op(op).operands[0];
        let input_ty = rw.ctx.value(input).ty.clone();
        let output_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let orig_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let input_shape = input_ty.shape.raw().to_vec();
        let output_shape = output_ty.shape.raw().to_vec();
        let mut mid_input = input;
        // (:103-105) — VPUX_THROW_UNLESS: the pads rank must match the
        // input rank (the verifier upstream guarantees it)
        if pads_begin_value.len() != input_shape.len() || pads_end_value.len() != input_shape.len()
        {
            return Err(format!(
                "`IE::PadOp` shape size {} mismatch with input size {}",
                pads_begin_value.len(),
                input_shape.len()
            ));
        }
        // (:122) — for reversedAxis in irange(rank) | reversed
        for reversed_axis in (0..input_shape.len()).rev() {
            // (:123-125) — skip axes with zero pads both ends
            if pads_begin_value[reversed_axis] == 0 && pads_end_value[reversed_axis] == 0 {
                continue;
            }
            let mut value_range: Vec<ValueId> = Vec::new();
            // (:129-132) — ind < reversedAxis ? inputShape : outputShape
            let const_shape: Vec<i64> = (0..input_shape.len())
                .map(|ind| {
                    if ind < reversed_axis {
                        input_shape[ind]
                    } else {
                        output_shape[ind]
                    }
                })
                .collect();
            // (:134-136) — the begin const (quantAxisOffset = 0)
            add_padding_const_for_concat(
                rw,
                op,
                &orig_loc,
                "pad_begin",
                &const_shape,
                &pads_begin_value,
                &mut value_range,
                0,
                reversed_axis,
                &input_ty,
                &output_ty,
                pad_value,
            )?;
            // (:138)
            value_range.push(mid_input);
            // (:140-142) — the end const (offset past the input window)
            add_padding_const_for_concat(
                rw,
                op,
                &orig_loc,
                "pad_end",
                &const_shape,
                &pads_end_value,
                &mut value_range,
                pads_begin_value[reversed_axis] + input_shape[reversed_axis],
                reversed_axis,
                &input_ty,
                &output_ty,
                pad_value,
            )?;
            // (:144-145) — IE::ConcatOp::create(valueRange, reversedAxis)
            let out_ty = infer_concat_out_type(rw.ctx, &value_range, reversed_axis)?;
            let concat = rw.create_before(op, CONCAT(), value_range, vec![out_ty]);
            rw.ctx.op_mut(concat).loc = Some(append_loc_str(
                &orig_loc,
                &format!("concat_{reversed_axis}"),
            ));
            rw.ctx.set_attr(
                concat,
                "per_axis",
                Attribute::Int {
                    value: reversed_axis as i64,
                    width: 64,
                },
            );
            // (:147)
            mid_input = rw.ctx.op(concat).results[0];
        }
        // (:150)
        rw.replace_op(op, &[mid_input]);
        Ok(true)
    }
}

pub struct ConvertPadToConcatPass;

impl Pass for ConvertPadToConcatPass {
    fn name(&self) -> &'static str {
        "IE.convert-pad-to-concat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_pad_to_concat.cpp:25-189 + pipelines.cpp:402"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ReplacePadWithConstAndConcat));
            // (:176) — mlir::applyPatternsGreedily(func, patterns,
            // getDefaultGreedyRewriteConfig()): the reference's driver
            // carries the OperationFolder's default constant population
            // (CSE + the hoist) — the pass's own lit output pins it
            apply_patterns_greedily_const_folder(module, body, set, 10).map_err(|e| PassError {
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
    use crate::vpux::ir::types::{ElemType, MemoryKind, QUANT_FLAG_SIGNED};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn per_axis_q(scales: Vec<f64>, zps: Vec<i64>, dim: i32) -> QuantizedType {
        QuantizedType::UniformPerAxis {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I8),
            expressed: ElemType::F16,
            scales,
            zero_points: zps,
            quantized_dim: dim,
            storage_min: -128,
            storage_max: 127,
        }
    }

    fn uniform_q(scale: f64, zp: i64) -> QuantizedType {
        QuantizedType::Uniform {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I8),
            expressed: ElemType::F16,
            scale,
            zero_point: zp,
            storage_min: -128,
            storage_max: 127,
        }
    }

    fn quant_ty(shape: Vec<i64>, q: QuantizedType) -> NdType {
        let mut t = ty(shape, ElemType::I8);
        t.quant = Some(Rc::new(q));
        t
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        block: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(name, operands, vec![t], block)
    }

    fn arg(ctx: &mut IrContext, t: NdType, body: BlockId) -> ValueId {
        let src = build(ctx, OpName::new("IE", "FakeQuantize"), vec![], t, body);
        ctx.op(src).results[0]
    }

    /// Terminate the fixture with a func.return over `value` — the
    /// driver's local DCE would otherwise eat the whole unused tail.
    fn ret(ctx: &mut IrContext, value: ValueId, body: BlockId) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![value], vec![], body)
    }

    fn pad(
        ctx: &mut IrContext,
        in_v: ValueId,
        out_t: NdType,
        pb: Vec<i64>,
        pe: Vec<i64>,
        pad_value: &str,
        body: BlockId,
    ) -> OpId {
        let pad_op = build(ctx, PAD(), vec![in_v], out_t, body);
        ctx.set_attr(
            pad_op,
            "mode",
            Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
        );
        ctx.set_attr(
            pad_op,
            "pad_value_attr",
            Attribute::Opaque(pad_value.into()),
        );
        ctx.set_attr(pad_op, "pads_begin_attr", Attribute::IntArray(pb));
        ctx.set_attr(pad_op, "pads_end_attr", Attribute::IntArray(pe));
        pad_op
    }

    /// The convertPadToConcatWithHW lit shape: pads on two axes — the
    /// W-axis concat first (reversedAxis = 3), the H-axis concat over
    /// its result; the driver's OperationFolder hoists all four consts
    /// to the block head (the reference's own CHECK-DAG const block).
    #[test]
    fn test_2d_pad_const_concat_chain() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 8, 16, 16], ElemType::F16), body);
        let pad_op = pad(
            &mut ctx,
            in_v,
            ty(vec![1, 8, 19, 19], ElemType::F16),
            vec![0, 0, 1, 2],
            vec![0, 0, 2, 1],
            "1.000000e+00 : f64",
            body,
        );
        let pad_result = ctx.op(pad_op).results[0];
        ret(&mut ctx, pad_result, body);
        let mut pass = ConvertPadToConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        // no Pad survives
        assert!(ops.iter().all(|&o| ctx.op(o).name != PAD()));
        let consts: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("const", "Declare"))
            .collect();
        let concats: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == CONCAT())
            .collect();
        assert_eq!(consts.len(), 4);
        assert_eq!(concats.len(), 2);
        // the consts sit at the block head (the OperationFolder hoist)
        assert!(ops[..4]
            .iter()
            .all(|&o| ctx.op(o).name == OpName::new("const", "Declare")));
        // the const shapes: W-begin/end [1,8,16,2]/[1,8,16,1],
        // H-begin/end [1,8,1,19]/[1,8,2,19]
        let mut shapes: Vec<Vec<i64>> = consts
            .iter()
            .map(|&o| ctx.op(o).results[0])
            .map(|v| ctx.value(v).ty.shape.raw().to_vec())
            .collect();
        shapes.sort();
        assert_eq!(
            shapes,
            vec![
                vec![1, 8, 1, 19],
                vec![1, 8, 2, 19],
                vec![1, 8, 16, 1],
                vec![1, 8, 16, 2]
            ]
        );
        // the locs: pad_begin/pad_end per axis, concat per axis
        let locs: Vec<String> = consts
            .iter()
            .map(|&o| ctx.op(o).loc.clone().unwrap_or_default())
            .collect();
        for suffix in ["pad_begin_3", "pad_end_3", "pad_begin_2", "pad_end_2"] {
            assert!(
                locs.iter().any(|l| l.ends_with(suffix)),
                "missing {suffix} in {locs:?}"
            );
        }
        // the axis-3 concat precedes the axis-2 concat; the axis-2
        // concat's mid input is the axis-3 concat's result
        let axis_of = |o: OpId| match ctx.get_attr(o, "per_axis") {
            Some(Attribute::Int { value, .. }) => Some(*value),
            _ => None,
        };
        let (concat3, concat2) = if axis_of(concats[0]) == Some(3) {
            (concats[0], concats[1])
        } else {
            (concats[1], concats[0])
        };
        assert_eq!(axis_of(concat3), Some(3));
        assert_eq!(axis_of(concat2), Some(2));
        assert_eq!(ctx.op(concat3).operands.len(), 3);
        assert_eq!(ctx.op(concat2).operands.len(), 3);
        assert_eq!(
            ctx.op(concat2).operands[1],
            ctx.op(concat3).results[0],
            "the axis-2 concat consumes the axis-3 concat"
        );
        // the final result shapes
        assert_eq!(
            ctx.value(ctx.op(concat3).results[0]).ty.shape.raw(),
            &[1, 8, 16, 19]
        );
        assert_eq!(
            ctx.value(ctx.op(concat2).results[0]).ty.shape.raw(),
            &[1, 8, 19, 19]
        );
        // the return reads the axis-2 concat
        let ret_op = ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(*ret_op).operands[0], ctx.op(concat2).results[0]);
        // the const print metadata: the f32 base + the f16 cast
        for &c in &consts {
            assert_eq!(
                ctx.get_attr(c, "lit_base_type"),
                Some(&Attribute::Opaque(format!(
                    "tensor<{}xf32>",
                    ctx.value(ctx.op(c).results[0])
                        .ty
                        .shape
                        .raw()
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join("x")
                )))
            );
            assert_eq!(
                ctx.get_attr(c, "lit_transforms"),
                Some(&Attribute::Opaque("[#const.CastElemType<f16>]".into()))
            );
        }
    }

    /// The convertQuantPadToConcat case: the consts' quant types are
    /// the OUTPUT scales sliced at the pad windows, and the concat's
    /// merged quant reconstructs the output scales.
    #[test]
    fn test_per_axis_quant_tiling() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(
            &mut ctx,
            quant_ty(
                vec![8, 2, 16, 16],
                per_axis_q(vec![0.00906, 0.00819], vec![0, 0], 1),
            ),
            body,
        );
        let pad_op = pad(
            &mut ctx,
            in_v,
            quant_ty(
                vec![8, 4, 16, 16],
                per_axis_q(
                    vec![0.00906, 0.00906, 0.00819, 0.00819],
                    vec![0, 0, 0, 0],
                    1,
                ),
            ),
            vec![0, 1, 0, 0],
            vec![0, 1, 0, 0],
            "1.000000e+00 : f64",
            body,
        );
        let pad_result = ctx.op(pad_op).results[0];
        ret(&mut ctx, pad_result, body);
        let mut pass = ConvertPadToConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        let consts: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("const", "Declare"))
            .collect();
        assert_eq!(consts.len(), 2);
        let mut const_scales: Vec<Vec<f64>> = consts
            .iter()
            .map(|&o| {
                let q = ctx.value(ctx.op(o).results[0]).ty.quant.clone().unwrap();
                match &*q {
                    QuantizedType::UniformPerAxis { scales, .. } => scales.clone(),
                    _ => panic!("expected per-axis quant"),
                }
            })
            .collect();
        const_scales.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(const_scales, vec![vec![0.00819], vec![0.00906]]);
        // the concat's merged quant: begin + input + end scales
        let concat = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == CONCAT())
            .unwrap();
        let q = ctx
            .value(ctx.op(concat).results[0])
            .ty
            .quant
            .clone()
            .unwrap();
        match &*q {
            QuantizedType::UniformPerAxis {
                scales,
                quantized_dim,
                ..
            } => {
                assert_eq!(scales, &vec![0.00906, 0.00906, 0.00819, 0.00819]);
                assert_eq!(*quantized_dim, 1);
            }
            _ => panic!("expected per-axis quant"),
        }
        // the const shapes: [8,1,16,16] both sides
        for &c in &consts {
            assert_eq!(
                ctx.value(ctx.op(c).results[0]).ty.shape.raw(),
                &[8, 1, 16, 16]
            );
        }
    }

    /// The convertQuantPadToConcatPerTensor case: the two identical
    /// padding consts CSE to ONE (the driver's OperationFolder), used
    /// on both sides of the concat.
    #[test]
    fn test_per_tensor_quant_const_cse() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(
            &mut ctx,
            quant_ty(vec![8, 2, 16, 16], uniform_q(0.5, 120)),
            body,
        );
        let pad_op = pad(
            &mut ctx,
            in_v,
            quant_ty(vec![8, 4, 16, 16], uniform_q(0.5, 120)),
            vec![0, 1, 0, 0],
            vec![0, 1, 0, 0],
            "1.000000e+00 : f64",
            body,
        );
        let pad_result = ctx.op(pad_op).results[0];
        ret(&mut ctx, pad_result, body);
        let mut pass = ConvertPadToConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        let ops = ctx.walk_block(body);
        let consts: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("const", "Declare"))
            .collect();
        assert_eq!(consts.len(), 1, "the duplicate const must CSE away");
        let concat = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == CONCAT())
            .unwrap();
        let operands = ctx.op(concat).operands.clone();
        assert_eq!(operands.len(), 3);
        assert_eq!(operands[0], operands[2], "one const on both sides");
        assert_eq!(operands[1], in_v);
    }

    /// The declines: non-CONSTANT mode survives; a missing pads attr
    /// declines; a missing pad_value_attr is the loud arm.
    #[test]
    fn test_declines_and_throw() {
        // REFLECT mode: this pass's business is CONSTANT only
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 8, 13, 29], ElemType::F16), body);
        let pad_op = build(
            &mut ctx,
            PAD(),
            vec![in_v],
            ty(vec![1, 8, 14, 30], ElemType::F16),
            body,
        );
        ctx.set_attr(
            pad_op,
            "mode",
            Attribute::Opaque("#IE.pad_mode<REFLECT>".into()),
        );
        ctx.set_attr(
            pad_op,
            "pads_begin_attr",
            Attribute::IntArray(vec![0, 0, 1, 1]),
        );
        ctx.set_attr(
            pad_op,
            "pads_end_attr",
            Attribute::IntArray(vec![0, 0, 1, 0]),
        );
        let pad_result = ctx.op(pad_op).results[0];
        ret(&mut ctx, pad_result, body);
        let mut pass = ConvertPadToConcatPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == pad_op));

        // missing pads attrs: the operand-carried pads are not this
        // pass's arm — decline
        let mut ctx2 = IrContext::default();
        let body2 = func_body(&mut ctx2);
        let in_v2 = arg(&mut ctx2, ty(vec![1, 8, 16, 16], ElemType::F16), body2);
        let pad2 = build(
            &mut ctx2,
            PAD(),
            vec![in_v2],
            ty(vec![4, 8, 16, 16], ElemType::F16),
            body2,
        );
        ctx2.set_attr(
            pad2,
            "mode",
            Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
        );
        let pad2_result = ctx2.op(pad2).results[0];
        ret(&mut ctx2, pad2_result, body2);
        let mut pass = ConvertPadToConcatPass;
        pass.run(&mut ctx2, &PassContext::default()).unwrap();
        assert!(ctx2.walk_block(body2).iter().any(|&o| o == pad2));

        // missing pad_value_attr: VPUX_THROW_UNLESS (:91-93)
        let mut ctx3 = IrContext::default();
        let body3 = func_body(&mut ctx3);
        let in_v3 = arg(&mut ctx3, ty(vec![1, 8, 16, 16], ElemType::F16), body3);
        let pad3 = build(
            &mut ctx3,
            PAD(),
            vec![in_v3],
            ty(vec![4, 8, 16, 16], ElemType::F16),
            body3,
        );
        ctx3.set_attr(
            pad3,
            "mode",
            Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
        );
        ctx3.set_attr(
            pad3,
            "pads_begin_attr",
            Attribute::IntArray(vec![1, 0, 0, 0]),
        );
        ctx3.set_attr(pad3, "pads_end_attr", Attribute::IntArray(vec![2, 0, 0, 0]));
        let pad3_result = ctx3.op(pad3).results[0];
        ret(&mut ctx3, pad3_result, body3);
        let mut pass = ConvertPadToConcatPass;
        assert!(pass.run(&mut ctx3, &PassContext::default()).is_err());
    }
}
