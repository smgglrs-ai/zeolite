//! `IE::createConvertToScaleShiftPass` — dialect/IE/transforms/passes/
//! convert_to_scale_shift.cpp (761 l), 1:1 (the corpus-relevant surface).
//!
//! The pipeline position: the trace's member 143 (buildConvertToEfficient-
//! OpsPipeline's post-convert-shape-to-4d tail — right before the member-144
//! Canonicalizer whose ScaleShift canonicalization folds the product into
//! the convs' bias operands).
//!
//! safeRunOnFunc's pattern set (:833-845):
//! - `ConvertBiasToScaleShift<IE::AddOp>` / `<IE::SubtractOp>` (benefit
//!   level 1) — TRANSLATED (the Add arm is the mnist route: the two
//!   conv-bias Adds become ScaleShift; the reference's member-143 dump
//!   carries exactly these). The Subtract-specific arms (the reversed
//!   const-minus-activation scale=-1 form, :441-461, and the Negative/
//!   Subtract bias negation, :429-437) are LOUD — no Subtract exists in
//!   the corpus.
//! - `FoldMultiplyHWSplatWeights` (benefit 0, :684-730) — declines
//!   structurally on the corpus (no [1,1,H,1]/[1,1,1,W] splat-weights
//!   Multiply; recorded no-fire, the gate is translated inside
//!   ConvertMultiplyToScaleShift's needs_spatial_transpose).
//! - `ConvertMultiplyToScaleShift` (benefit 1, :598-663) — TRANSLATED
//!   (MILE-13: the scale-query Multiplies [1,12,1,128]x[1,1,1,1]
//!   become ScaleShift with the C-broadcast [1,12,1,1] weights —
//!   probe-ds13-css2dw's 28 ScaleShift; the scalar-broadcast arm of
//!   verifyAndBroadcastInput included).
//! - `AdjustMultiplyLayoutToNHWC` (benefit 2, the enableNCEEltwiseMultiply
//!   arm) — never registered at this site (pipelines.cpp:495 passes
//!   false).
//!
//! `verifyAndBroadcastInput` (:187-285) is translated on the
//! non-broadcast path (the rank-4 [1,C,1,1] bias form with the C dim
//! matching the output — the mnist form). The scalar-broadcast arm
//! (:225-273, the ContentAttr broadcast + the op-chain cloning) and the
//! spatial-transpose arms (:74-133, the H/W-expanded weights) are LOUD —
//! no corpus bias needs them.

use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};

/// const_attributes.cpp:52-64 `IE::getConstParentOp` (the canonicalizer's
/// copy is private; the pass form).
pub(crate) fn get_const_parent_pub(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    get_const_parent(ctx, v)
}

fn get_const_parent(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let mut parent = ctx.defining_op(v)?;
    loop {
        let name = ctx.op(parent).name.to_string();
        if matches!(
            name.as_str(),
            "IE.FakeQuantize"
                | "IE.Transpose"
                | "IE.Negative"
                | "IE.Reshape"
                | "IE.Broadcast"
                | "IE.AffineReshape"
        ) {
            parent = ctx.defining_op(ctx.op(parent).operands[0])?;
        } else {
            break;
        }
    }
    if ctx.op(parent).name == OpName::new("const", "Declare") {
        Some(parent)
    } else {
        None
    }
}

/// scale_shift_utils.cpp:12-24 `isScaleShiftAdaptationSupported` — the
/// bias operand's element type is F16 (the Add/Subtract case).
fn is_scale_shift_adaptation_supported(ctx: &IrContext, op: OpId) -> bool {
    let input2 = ctx.op(op).operands[1];
    matches!(
        ctx.value(input2).ty.elem_type,
        crate::vpux::ir::types::ElemType::F16
    )
}

/// Stamp the reference's SYMBOLIC const print form onto a
/// pass-created const (the materialized window stays under
/// content_bytes for the substrate; the print reads lit_base_bytes at
/// lit_base_type with the lit_transforms list appended). Composes
/// over the base const's own chain.
fn stamp_lit_transform(ctx: &mut IrContext, new: OpId, base: OpId, transform: String) {
    let base_ty_text = match ctx.get_attr(base, "lit_base_type") {
        Some(Attribute::Opaque(s)) => s.clone(),
        _ => crate::vpux::lit::mlir::print_type(&ctx.value(ctx.op(base).results[0]).ty),
    };
    if let Some(w) = ctx
        .get_attr(base, "lit_base_bytes")
        .or_else(|| ctx.get_attr(base, "content_bytes"))
    {
        ctx.set_attr(new, "lit_base_bytes", w.clone());
    }
    ctx.set_attr(new, "lit_base_type", Attribute::Opaque(base_ty_text));
    let transforms = match ctx.get_attr(base, "lit_transforms") {
        Some(Attribute::Opaque(t)) if !t.trim().is_empty() => {
            let inner = t.trim().trim_start_matches('[').trim_end_matches(']');
            format!("[{}, {transform}]", inner.trim())
        }
        _ => format!("[{transform}]"),
    };
    ctx.set_attr(new, "lit_transforms", Attribute::Opaque(transforms));
}

/// The NUMPY broadcast of a set of shapes (right-aligned, 1s expand).
fn numpy_broadcast_shapes(shapes: &[&[i64]]) -> Option<Vec<i64>> {
    let rank = shapes.iter().map(|s| s.len()).max()?;
    let mut out = vec![1i64; rank];
    for s in shapes {
        for (i, &d) in s.iter().rev().enumerate() {
            let cur = &mut out[rank - 1 - i];
            if *cur == 1 {
                *cur = d;
            } else if d != 1 && d != *cur {
                return None;
            }
        }
    }
    Some(out)
}

/// IE.ReshapeOp::inferReturnTypeComponents (reshape.cpp:96-118): the
/// shape_value reinterpretation (a single -1 resolves by element
/// count), the layout from DimsOrder::fromNumDims, the element type
/// and quant decoration preserved.
fn infer_reshape_type(ctx: &IrContext, o: OpId) -> Option<NdType> {
    let sv = match ctx.get_attr(o, "shape_value") {
        Some(Attribute::IntArray(v)) => v.to_vec(),
        _ => return None,
    };
    let in_ty = ctx.value(ctx.op(o).operands[0]).ty.clone();
    let in_elems: i64 = in_ty.shape.raw().iter().product();
    let mut new_shape = sv;
    if let Some(pos) = new_shape.iter().position(|&d| d == -1) {
        let others: i64 = new_shape.iter().filter(|&&d| d != -1).product();
        if others == 0 || in_elems % others != 0 {
            return None;
        }
        new_shape[pos] = in_elems / others;
    }
    let mut ty = NdType::new(
        Shape(new_shape.clone()),
        DimsOrder::from_num_dims(new_shape.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    ty.quant = in_ty.quant;
    Some(ty)
}

/// IE.FakeQuantizeOp::inferReturnTypeComponents: the broadcast of the
/// five operand shapes (eltwise.pyd semantics — the input dominates
/// the [1,1,1,1] bounds), element type and layout from the input.
fn infer_fake_quantize_type(ctx: &IrContext, o: OpId) -> Option<NdType> {
    let shapes: Vec<Vec<i64>> = ctx
        .op(o)
        .operands
        .iter()
        .map(|&v| ctx.value(v).ty.shape.raw().to_vec())
        .collect();
    let refs: Vec<&[i64]> = shapes.iter().map(|s| s.as_slice()).collect();
    let bc = numpy_broadcast_shapes(&refs)?;
    let in_ty = ctx.value(ctx.op(o).operands[0]).ty.clone();
    let mut ty = NdType::new(
        Shape(bc),
        DimsOrder::from_num_dims(shapes[0].len().max(shapes.iter().map(|s| s.len()).max()?)),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    ty.quant = in_ty.quant;
    Some(ty)
}

/// convert_to_scale_shift.cpp:241-310 — the [Const] -> [Reshapes] ->
/// [FQ] -> [Reshapes] -> eltwise input chain, SHARED by the bias and
/// multiply forms (the rank/NHW/C gates already ran on the eltwise
/// input's shape; reaching here means the C-scalar broadcast arm).
///
/// The walk collects the Reshape/FQ ops between the eltwise input and
/// the base const (const-first order). The const-adjacent Reshape
/// PREFIX folds into the const's ContentAttr as ONE composed
/// #const.Reshape (ReshapeOp::fold, reshape.cpp:123-141 — the
/// reference's greedy driver folds, GreedyRewriteConfig fold=true by
/// default; the CHECKed product carries the composed stamp on BOTH
/// the converted and the surviving paths). The broadcast const is
/// inserted at the BASE CONST's position (the reference's products
/// stack there LIFO — CopyInputChainWhenUserHasAutoBroadcast's
/// [1,16] const prints before the earlier-created [1,8] one). Then
/// checkIfNeedToCloneOpChain picks the arm: the clone arm clones the
/// FRONT (const-closest) live op onto the broadcast const (the
/// reference's `opsVecCopy.front()->getResult(0)` — the deeper
/// clones dangle and DCE, CopyInputChainWhenUserDoesNotHaveAuto
/// Broadcast's single FQ_COPY); the re-base arm rewires the live
/// chain's head and re-infers every live op's shape
/// (ConvertMultiplyWithConstFQ*'s FQ->Reshape->Reshape chain).
fn rebias_input_chain(
    rw: &mut PatternRewriter,
    op: OpId,
    input: ValueId,
    input_shape: &[i64],
    output_shape: &[i64],
) -> Result<Option<ValueId>, String> {
    // (:241-258) — the walk, const-first
    let mut ops_vec: Vec<OpId> = Vec::new();
    let mut input2_const: Option<OpId> = None;
    let mut walk = rw.ctx.defining_op(input);
    while let Some(cur) = walk {
        let name = rw.ctx.op(cur).name.clone();
        if name == OpName::new("IE", "Reshape") || name == OpName::new("IE", "FakeQuantize") {
            ops_vec.insert(0, cur);
            walk = rw.ctx.defining_op(rw.ctx.op(cur).operands[0]);
            continue;
        }
        if name == OpName::new("const", "Declare") {
            input2_const = Some(cur);
        }
        break;
    }
    let Some(mut base_const) = input2_const else {
        return Ok(None);
    };
    // the const-adjacent Reshape prefix folds (everything before the
    // first FQ; an all-Reshape chain folds whole)
    let live_from = ops_vec
        .iter()
        .position(|o| rw.ctx.op(*o).name == OpName::new("IE", "FakeQuantize"))
        .unwrap_or(ops_vec.len());
    if live_from > 0 {
        let last_prefix = ops_vec[live_from - 1];
        let folded_ty = rw.ctx.value(rw.ctx.op(last_prefix).results[0]).ty.clone();
        let folded = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![folded_ty.clone()],
            rw.ctx.op(op).loc.clone(),
            crate::vpux::ir::InsertPos::After(base_const),
        );
        for key in ["content", "content_bytes"] {
            if let Some(a) = rw.ctx.get_attr(base_const, key) {
                rw.ctx.set_attr(folded, key, a.clone());
            }
        }
        crate::vpux::dialect::ie::propagate_storage_elem(rw.ctx, folded, base_const);
        let shape_text = folded_ty
            .shape
            .raw()
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        stamp_lit_transform(
            rw.ctx,
            folded,
            base_const,
            format!("#const.Reshape<[{shape_text}]>"),
        );
        let folded_out = rw.ctx.op(folded).results[0];
        rw.ctx
            .replace_all_uses_with(rw.ctx.op(last_prefix).results[0], folded_out);
        base_const = folded;
        ops_vec.drain(..live_from);
    }
    // transformContentAttr().broadcast(C, outC) — the materialized
    // window for the substrate, the symbolic print form for the
    // reference's own output
    let out_c = output_shape[1] as usize;
    let src_ty = rw.ctx.value(rw.ctx.op(base_const).results[0]).ty.clone();
    let bytes = rw
        .ctx
        .get_attr(base_const, "content_bytes")
        .and_then(|a| a.as_byte_arc())
        .ok_or("ConvertToScaleShift: the bias const has no readable content")?;
    let storage = crate::vpux::dialect::ie::storage_elem_of(rw.ctx, base_const);
    let per = match storage.unwrap_or(src_ty.elem_type) {
        crate::vpux::ir::types::ElemType::F16 => 2usize,
        crate::vpux::ir::types::ElemType::F32 => 4usize,
        other => return Err(format!("ConvertToScaleShift: broadcast on {other:?} const")),
    };
    if bytes.len() != per {
        return Err("ConvertToScaleShift: the bias const is not a single value".into());
    }
    let mut broadcast_bytes = Vec::with_capacity(per * out_c);
    for _ in 0..out_c {
        broadcast_bytes.extend_from_slice(&bytes);
    }
    let mut bc_shape = input_shape.to_vec();
    bc_shape[1] = output_shape[1];
    let bc_ty = NdType::new(
        Shape(bc_shape),
        src_ty.order,
        src_ty.elem_type,
        src_ty.mem_kind,
    );
    let data_const = crate::vpux::ir::create_op_at(
        rw.ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![bc_ty],
        rw.ctx.op(op).loc.clone(),
        crate::vpux::ir::InsertPos::After(base_const),
    );
    let shared: std::sync::Arc<[u8]> = broadcast_bytes.into();
    rw.ctx.set_attr(
        data_const,
        "content_bytes",
        Attribute::Bytes(shared.clone()),
    );
    rw.ctx
        .set_attr(data_const, "content", Attribute::Bytes(shared));
    crate::vpux::dialect::ie::propagate_storage_elem(rw.ctx, data_const, base_const);
    stamp_lit_transform(
        rw.ctx,
        data_const,
        base_const,
        format!("#const.Broadcast<1 : i64, {} : i64>", output_shape[1]),
    );
    let data_const_out = rw.ctx.op(data_const).results[0];
    if ops_vec.is_empty() {
        // (:277-286) — no live chain: the broadcast const IS the input
        return Ok(Some(data_const_out));
    }
    let data_const_shape = rw.ctx.value(data_const_out).ty.shape.raw().to_vec();
    let needs_clone = check_if_need_to_clone_op_chain(rw.ctx, base_const, &data_const_shape);
    if needs_clone {
        // (:288-301) — the clone arm: the FRONT (const-closest) live op
        // cloned onto the broadcast const (rewriter.clone +
        // front()->getOpOperand(0).set + front()->getResult(0); the
        // deeper clones dangle and the driver's local DCE removes
        // them — the reference's own CHECKed output carries ONE
        // copied op)
        let front = ops_vec[0];
        let name = rw.ctx.op(front).name.clone();
        let mut operands = rw.ctx.op(front).operands.clone();
        operands[0] = data_const_out;
        // the clone's inferred type: FQ = the broadcast of ITS
        // operands (the broadcast const head included); Reshape =
        // the shape_value reinterpretation over the broadcast
        // const's element count
        let out_ty = if name == OpName::new("IE", "FakeQuantize") {
            let shapes: Vec<Vec<i64>> = operands
                .iter()
                .map(|&v| rw.ctx.value(v).ty.shape.raw().to_vec())
                .collect();
            let refs: Vec<&[i64]> = shapes.iter().map(|s| s.as_slice()).collect();
            let bc = numpy_broadcast_shapes(&refs)
                .ok_or("ConvertToScaleShift: the clone arm cannot broadcast")?;
            let in_ty = rw.ctx.value(operands[0]).ty.clone();
            let mut ty = NdType::new(
                Shape(bc.clone()),
                DimsOrder::from_num_dims(bc.len()),
                in_ty.elem_type,
                in_ty.mem_kind,
            );
            ty.quant = in_ty.quant;
            ty
        } else {
            let sv = match rw.ctx.get_attr(front, "shape_value") {
                Some(Attribute::IntArray(v)) => v.to_vec(),
                _ => {
                    return Err(
                        "ConvertToScaleShift: the clone arm's Reshape has no shape_value".into(),
                    )
                }
            };
            let in_ty = rw.ctx.value(data_const_out).ty.clone();
            let in_elems: i64 = in_ty.shape.raw().iter().product();
            let mut new_shape = sv;
            if let Some(pos) = new_shape.iter().position(|&d| d == -1) {
                let others: i64 = new_shape.iter().filter(|&&d| d != -1).product();
                if others == 0 || in_elems % others != 0 {
                    return Err(
                        "ConvertToScaleShift: the clone arm cannot resolve shape_value -1".into(),
                    );
                }
                new_shape[pos] = in_elems / others;
            }
            let mut ty = NdType::new(
                Shape(new_shape.clone()),
                DimsOrder::from_num_dims(new_shape.len()),
                in_ty.elem_type,
                in_ty.mem_kind,
            );
            ty.quant = in_ty.quant;
            ty
        };
        let clone = crate::vpux::ir::create_op_at(
            rw.ctx,
            name,
            operands,
            vec![out_ty],
            Some(crate::vpux::dialect::ie::append_loc_str(
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                "copy_scale_shift",
            )),
            crate::vpux::ir::InsertPos::Before(op),
        );
        for (k, v) in rw.ctx.op(front).attrs.clone() {
            rw.ctx.set_attr(clone, &k, v);
        }
        return Ok(Some(rw.ctx.op(clone).results[0]));
    }
    // (:302-310) — the re-base arm: the live chain's head reads the
    // broadcast const, every live op re-inferred
    rw.ctx.set_operand(ops_vec[0], 0, data_const_out);
    for &live in &ops_vec {
        let name = rw.ctx.op(live).name.clone();
        let inferred = if name == OpName::new("IE", "Reshape") {
            infer_reshape_type(rw.ctx, live)
        } else {
            infer_fake_quantize_type(rw.ctx, live)
        };
        if let Some(ty) = inferred {
            let res = rw.ctx.op(live).results[0];
            rw.ctx.values[res.0 as usize].ty = ty;
        }
    }
    Ok(Some(input))
}

/// convert_to_scale_shift.cpp:187-285 `verifyAndBroadcastInput` — the
/// non-broadcast path: both shapes rank 4, the input [1, C, 1, 1] with
/// C matching the output's C. The scalar-broadcast arm (:225-273):
/// a [1,1,1,1] bias const re-declared at [1, C, 1, 1] via
/// transformContentAttr().broadcast. Returns the bias VALUE to use
/// (the broadcast const on the scalar arm, the original otherwise);
/// None = decline.
fn verify_and_broadcast_bias(
    rw: &mut PatternRewriter,
    op: OpId,
    bias_input: ValueId,
    output_shape: &[i64],
) -> Result<Option<ValueId>, String> {
    let input_shape = rw.ctx.value(bias_input).ty.shape.raw().to_vec();
    if input_shape.len() != 4 || output_shape.len() != 4 {
        return Ok(None);
    }
    if input_shape[0] != 1 || input_shape[2] != 1 || input_shape[3] != 1 {
        return Ok(None);
    }
    if input_shape[1] != output_shape[1] && input_shape[1] != 1 {
        return Ok(None);
    }
    if input_shape[1] == output_shape[1] {
        return Ok(Some(bias_input));
    }
    rebias_input_chain(rw, op, bias_input, &input_shape, output_shape)
}

/// convert_to_scale_shift.cpp:73-88 `needsSpatialTranspose` — the
/// H/W-expanded weights form ([1,1,H,1] / [1,1,1,W]) needs the C-axis
/// transpose pair around the ScaleShift.
struct TransposeInfo {
    #[allow(dead_code)]
    permutation: [u64; 4],
    #[allow(dead_code)]
    inverse: [u64; 4],
    is_h_expanded: bool,
}

fn needs_spatial_transpose(weights_shape: &[i64]) -> Option<TransposeInfo> {
    if weights_shape.len() != 4 || weights_shape[0] != 1 || weights_shape[1] != 1 {
        return None;
    }
    let h_expanded = weights_shape[2] > 1 && weights_shape[3] == 1;
    let w_expanded = weights_shape[2] == 1 && weights_shape[3] > 1;
    if !h_expanded && !w_expanded {
        return None;
    }
    // H_EXPAND_PERMUTATION {0,2,1,3} (self-inverse) /
    // W_EXPAND_PERMUTATION {0,3,1,2} + inverse {0,2,3,1} (:39-49)
    Some(TransposeInfo {
        permutation: if h_expanded {
            [0, 2, 1, 3]
        } else {
            [0, 3, 1, 2]
        },
        inverse: if h_expanded {
            [0, 2, 1, 3]
        } else {
            [0, 2, 3, 1]
        },
        is_h_expanded: h_expanded,
    })
}

/// convert_to_scale_shift.cpp:129-157 `checkIfShapesAreBroadcastable`
/// (the NUMPY pairwise rule; the NONE_OR_EXPLICIT equality rule).
fn check_if_shapes_are_broadcastable(shape1: &[i64], shape2: &[i64], numpy: bool) -> bool {
    if !numpy {
        return shape1 == shape2;
    }
    let mut it1 = shape1.iter().rev();
    let mut it2 = shape2.iter().rev();
    loop {
        match (it1.next(), it2.next()) {
            (Some(a), Some(b)) => {
                if *a != 1 && *b != 1 && a != b {
                    return false;
                }
            }
            _ => return true,
        }
    }
}

/// convert_to_scale_shift.cpp:159-190 `checkIfNeedToCloneOpChain` —
/// whether the (replaced) const's OTHER consumers force a chain clone.
fn check_if_need_to_clone_op_chain(
    ctx: &IrContext,
    chain_op: OpId,
    data_const_shape: &[i64],
) -> bool {
    let result = ctx.op(chain_op).results[0];
    for u in ctx.value(result).uses.clone() {
        let user = u.op;
        let out_shape = ctx.value(ctx.op(user).results[0]).ty.shape.raw().to_vec();
        let broadcast_type = ctx
            .get_attr(user, "auto_broadcast")
            .and_then(|a| match a {
                Attribute::Str(s) => Some(s.clone()),
                Attribute::Opaque(s) => Some(s.clone()),
                _ => None,
            })
            .map(|s| {
                s.trim()
                    .trim_start_matches("#IE.auto_broadcast_type<")
                    .trim_end_matches('>')
                    .to_string()
            });
        match broadcast_type.as_deref() {
            Some(bt) => {
                let numpy = bt == "NUMPY";
                if !check_if_shapes_are_broadcastable(&out_shape, data_const_shape, numpy) {
                    return true;
                }
            }
            None => {
                let is_reshape = ctx.op(user).name == OpName::new("IE", "Reshape");
                if !is_reshape && out_shape != data_const_shape {
                    return true;
                }
            }
        }
        let is_view = ctx.op(user).name == OpName::new("IE", "Reshape")
            || ctx.op(user).name == OpName::new("IE", "FakeQuantize");
        if is_view {
            if check_if_need_to_clone_op_chain(ctx, user, data_const_shape) {
                return true;
            }
        }
    }
    false
}

/// convert_to_scale_shift.cpp:192-336 `verifyAndBroadcastInput` — the
/// MULTIPLY call form (activationInput + transposedActivation +
/// transposeInfo): returns (the new weights value, the transposed
/// activation) — the broadcast const when the C-scalar arm fires, the
/// spatial-transpose pair when the H/W-expanded form demands it
/// (:313-333 — BOTH transposes created here, the const one folding
/// into the ContentAttr chain in the driver) — or None on the
/// mlir-failure declines.
fn verify_and_broadcast_multiply_input(
    rw: &mut PatternRewriter,
    op: OpId,
    input: ValueId,
    output_shape: &[i64],
    activation_input: ValueId,
) -> Result<Option<(ValueId, ValueId)>, String> {
    let mut new_input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let mut new_output_shape = output_shape.to_vec();
    let transpose_info = needs_spatial_transpose(&new_input_shape.clone());
    // :202-227 — the transpose pre-gate
    if let Some(info) = &transpose_info {
        let pre_transpose_op = rw
            .ctx
            .defining_op(activation_input)
            .filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "Transpose"));
        let weights_const = rw
            .ctx
            .defining_op(input)
            .filter(|&d| rw.ctx.op(d).name == OpName::new("const", "Declare"));
        if (info.is_h_expanded || weights_const.is_none())
            && get_const_parent(rw.ctx, activation_input).is_none()
            && pre_transpose_op.is_none()
        {
            return Ok(None);
        }
        // validateTransposeOperations (:102-127) + the transposed shapes
        let activation_shape = rw.ctx.value(activation_input).ty.shape.raw().to_vec();
        let transposed = |shape: &[i64]| -> Vec<i64> {
            if info.is_h_expanded {
                vec![shape[0], shape[2], shape[1], shape[3]]
            } else {
                vec![shape[0], shape[3], shape[1], shape[2]]
            }
        };
        let tw = transposed(&new_input_shape);
        let ta = transposed(&activation_shape);
        if tw.len() != 4 || ta.len() != 4 || tw[0] != 1 || tw[2] != 1 || tw[3] != 1 {
            return Ok(None);
        }
        if tw[1] != ta[1] && tw[1] != 1 {
            return Ok(None);
        }
        new_input_shape = tw;
        new_output_shape = ta;
    }
    // :229-238 — the rank/NHW/C gates
    if new_output_shape.len() != 4 || new_input_shape.len() != 4 {
        return Ok(None);
    }
    if new_input_shape[0] != 1 || new_input_shape[2] != 1 || new_input_shape[3] != 1 {
        return Ok(None);
    }
    if new_input_shape[1] != new_output_shape[1] && new_input_shape[1] != 1 {
        return Ok(None);
    }
    // :241-311 — the scalar-broadcast arm
    let mut input = input;
    if new_input_shape[1] != new_output_shape[1] && new_input_shape[1] == 1 {
        input = match rebias_input_chain(rw, op, input, &new_input_shape, &new_output_shape)? {
            Some(v) => v,
            None => return Ok(None),
        };
    }
    // :313-333 — the spatial-transpose creation arms: transposes of the
    // activation and the (possibly rebased) weights at the permutation,
    // output types = computeTransposedShape (inputType.clone(shape))
    if let Some(info) = &transpose_info {
        let perm: Vec<i64> = info.permutation.iter().map(|&p| p as i64).collect();
        let transposed_activation =
            crate::vpux::dialect::ie::create_transpose(rw, op, activation_input, perm.clone());
        input = crate::vpux::dialect::ie::create_transpose(rw, op, input, perm);
        return Ok(Some((input, transposed_activation)));
    }
    Ok(Some((input, activation_input)))
}

/// convert_to_scale_shift.cpp:545-580
/// `ConvertMultiplyToScaleShift::isBeneficialToConvertMultiplyToScaleShift`
/// — the enableNCEEltwiseMultiply arm is OFF at this pipeline site
/// (pipelines.cpp:495 passes false; AdjustMultiplyLayoutToNHWC is
/// never registered). NPU40XX: C <= 8192 converts; larger stays SHAVE
/// (config::getArch <= NPU40XX returns false before the
/// DPU_BENEFIT_FACTOR arm — unreachable on this target, recorded).
fn is_beneficial_to_convert_multiply_to_scale_shift(output_shape: &[i64]) -> bool {
    const VPU_DIMENSION_LIMIT: i64 = 8192; // VPU::NCEInvariant (nce_invariant.hpp:41)
    output_shape[1] <= VPU_DIMENSION_LIMIT
}

/// convert_to_scale_shift.cpp:665-748 `FoldMultiplyHWSplatWeights` —
/// benefit level [0], FIRST in the set: a [1,1,H,1]/[1,1,1,W] SPLAT
/// weights const subviews to [1,1,1,1] (the H/W splat collapses to the
/// single C scalar; the SubView transform appends to the ContentAttr
/// chain) and ONLY the multiply's own operand is rewired
/// (replaceUsesWithIf owner == mulOp).
struct FoldMultiplyHWSplatWeights;

impl RewritePattern for FoldMultiplyHWSplatWeights {
    fn name(&self) -> &'static str {
        "ConvertToScaleShiftPass::FoldMultiplyHWSplatWeights"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_scale_shift.cpp:665-748"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(crate::vpux::dialect::ie::MULTIPLY())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != crate::vpux::dialect::ie::MULTIPLY() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() != 2 {
            return Ok(false);
        }
        let out_shape = rw.ctx.value(od.results[0]).ty.shape.raw().to_vec();
        let lhs_shape = rw.ctx.value(od.operands[0]).ty.shape.raw().to_vec();
        let rhs_shape = rw.ctx.value(od.operands[1]).ty.shape.raw().to_vec();
        // :692-696 — the input matching the output is the activation
        let w_i = if lhs_shape == out_shape {
            1usize
        } else if rhs_shape == out_shape {
            0usize
        } else {
            return Ok(false);
        };
        let weights_input = od.operands[w_i];
        let weights_shape = rw.ctx.value(weights_input).ty.shape.raw().to_vec();
        // :698-709 — <1x1xHx1> / <1x1x1xW>
        if weights_shape.len() != 4 || out_shape.len() != 4 {
            return Ok(false);
        }
        if !(weights_shape[0] == 1
            && weights_shape[1] == 1
            && ((weights_shape[3] == 1 && weights_shape[2] != 1)
                || (weights_shape[2] == 1 && weights_shape[3] != 1)))
        {
            return Ok(false);
        }
        // :711-715 — the weights must be a splat const
        let Some(decl) = rw
            .ctx
            .defining_op(weights_input)
            .filter(|&d| rw.ctx.op(d).name == OpName::new("const", "Declare"))
        else {
            return Ok(false);
        };
        let is_splat = match rw.ctx.get_attr(decl, "lit_splat_count") {
            Some(_) => true,
            None => {
                // a materialized window: splat iff every element chunk
                // equals the first (ContentAttr::isSplat)
                let (bytes, elem) = match rw.ctx.get_attr(decl, "lit_base_type") {
                    Some(Attribute::Opaque(t)) => {
                        let ty = crate::vpux::lit::mlir::parse_type(&t).ok();
                        let w = rw
                            .ctx
                            .get_attr(decl, "lit_base_bytes")
                            .or_else(|| rw.ctx.get_attr(decl, "content_bytes"))
                            .and_then(|a| a.as_byte_arc());
                        match (w, ty) {
                            (Some(w), Some(ty)) => (w, ty.elem_type),
                            _ => (std::sync::Arc::from([]), ElemType::F16),
                        }
                    }
                    _ => {
                        let ty = rw.ctx.value(weights_input).ty.clone();
                        let w = rw
                            .ctx
                            .get_attr(decl, "content_bytes")
                            .or_else(|| rw.ctx.get_attr(decl, "content"))
                            .and_then(|a| a.as_byte_arc());
                        match w {
                            Some(w) => (w, ty.elem_type),
                            None => (std::sync::Arc::from([]), ElemType::F16),
                        }
                    }
                };
                let per = (elem.bit_width() / 8).max(1) as usize;
                !bytes.is_empty()
                    && bytes.len() % per == 0
                    && bytes.chunks_exact(per).all(|c| c == &bytes[..per])
            }
        };
        if !is_splat {
            return Ok(false);
        }
        // :717-723 — subview(offset 0, shape all-ones): the splat window
        // rides unchanged, the ContentAttr chain appends #const.SubView
        let ones = vec![1i64; weights_shape.len()];
        let sv_ty = {
            let t = rw.ctx.value(weights_input).ty.clone();
            NdType::new(Shape(ones.clone()), t.order, t.elem_type, t.mem_kind)
        };
        let new = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![sv_ty],
            rw.ctx.op(op).loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        for key in ["content", "content_bytes"] {
            if let Some(a) = rw.ctx.get_attr(decl, key) {
                rw.ctx.set_attr(new, key, a.clone());
            }
        }
        crate::vpux::dialect::ie::propagate_storage_elem(rw.ctx, new, decl);
        rw.ctx.set_attr(
            new,
            "lit_splat_count",
            Attribute::Int {
                value: 1,
                width: 64,
            },
        );
        let off_text = vec!["0"; ones.len()].join(", ");
        let size_text = vec!["1"; ones.len()].join(", ");
        stamp_lit_transform(
            rw.ctx,
            new,
            decl,
            format!("#const.SubView<[{off_text}], [{size_text}]>"),
        );
        // :725-729 — ONLY this multiply's operand (replaceUsesWithIf)
        rw.ctx.set_operand(op, w_i, rw.ctx.op(new).results[0]);
        Ok(true)
    }
}

/// convert_to_scale_shift.cpp:524-543 + 582-662
/// `ConvertMultiplyToScaleShift` — THE MILE-13 Multiply(scale) ROW
/// OWNER (dump-first pinned, probe-ds13-css2dw: the reference enters
/// ConvertScaleShiftToDW with exactly 28 ScaleShift(add, [1,12,1,1])
/// at the ScaledDotProductAttention locs — this pattern's product).
struct ConvertMultiplyToScaleShift;

impl RewritePattern for ConvertMultiplyToScaleShift {
    fn name(&self) -> &'static str {
        "ConvertToScaleShiftPass::ConvertMultiplyToScaleShift"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_scale_shift.cpp:524-662"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(crate::vpux::dialect::ie::MULTIPLY())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != crate::vpux::dialect::ie::MULTIPLY() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() != 2 {
            return Ok(false);
        }
        let out_result = od.results[0];
        // :585-596 — the input matching the output shape is the
        // activation (neither matches -> decline; both match -> lhs)
        let mul_out_shape = rw.ctx.value(out_result).ty.shape.raw().to_vec();
        let lhs_shape = rw.ctx.value(od.operands[0]).ty.shape.raw().to_vec();
        let rhs_shape = rw.ctx.value(od.operands[1]).ty.shape.raw().to_vec();
        let lhs_is_activation = lhs_shape == mul_out_shape;
        let rhs_is_activation = rhs_shape == mul_out_shape;
        if !lhs_is_activation && !rhs_is_activation {
            return Ok(false);
        }
        // :598-603 — F16 only
        if !matches!(
            rw.ctx.value(od.operands[0]).ty.elem_type,
            crate::vpux::ir::types::ElemType::F16
        ) {
            return Ok(false);
        }
        // :605-612 — the dynamic-shape decline is unreachable on the
        // static substrate (recorded)
        let (activation_input, weights_input) = if lhs_is_activation {
            (od.operands[0], od.operands[1])
        } else {
            (od.operands[1], od.operands[0])
        };
        // :605-612 — the dynamic-shape decline (DefaultHW mode: a
        // non-static output shape stays a Multiply; isHostCompileMode
        // is false at every site this substrate runs)
        if mul_out_shape
            .iter()
            .any(|&d| d == crate::vpux::ir::types::DYNAMIC_DIM)
        {
            return Ok(false);
        }
        // :620-627
        let activation_shape = rw.ctx.value(activation_input).ty.shape.raw().to_vec();
        if activation_shape != mul_out_shape {
            return Ok(false);
        }
        if !is_beneficial_to_convert_multiply_to_scale_shift(&mul_out_shape) {
            return Ok(false);
        }
        // :629-638 — verifyAndBroadcastInput (the multiply call form)
        let Some((new_input, transposed_activation)) = verify_and_broadcast_multiply_input(
            rw,
            op,
            weights_input,
            &mul_out_shape,
            activation_input,
        )?
        else {
            return Ok(false);
        };
        // :640-644 — the ScaleShift over the (possibly transposed)
        // activation, typed at ITS type (the transposed form)
        let out_ty = rw.ctx.value(transposed_activation).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("IE", "ScaleShift"),
            vec![transposed_activation, new_input],
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = Some(crate::vpux::dialect::ie::take_op_loc(
            rw.ctx,
            op,
            "as_scaleshift",
        ));
        rw.ctx.set_attr(
            new,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 1, 0]),
        );
        let mut final_out = rw.ctx.op(new).results[0];
        // :646-658 — the inverse transpose restores the original layout
        if let Some(info) =
            needs_spatial_transpose(&rw.ctx.value(weights_input).ty.shape.raw().to_vec())
        {
            let inverse: Vec<i64> = info.inverse.iter().map(|&p| p as i64).collect();
            let restore_ty = rw.ctx.value(out_result).ty.clone();
            let inv = rw.create_before(
                op,
                crate::vpux::dialect::ie::TRANSPOSE(),
                vec![final_out],
                vec![restore_ty],
            );
            rw.ctx.set_attr(inv, "order", Attribute::IntArray(inverse));
            final_out = rw.ctx.op(inv).results[0];
        }
        rw.replace_op(op, &[final_out]);
        Ok(true)
    }
}

/// convert_to_scale_shift.cpp:335-452 `ConvertBiasToScaleShift<BiasTypeOp>`
/// — the Add arm (the Subtract-specific arms are loud).
struct ConvertBiasToScaleShift {
    root: OpName,
}

impl RewritePattern for ConvertBiasToScaleShift {
    fn name(&self) -> &'static str {
        "ConvertToScaleShiftPass::ConvertBiasToScaleShift"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_scale_shift.cpp:335-452"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() != 2 {
            return Ok(false);
        }
        // :337-341 — ScaleShift supports F16 only
        if !is_scale_shift_adaptation_supported(rw.ctx, op) {
            return Ok(false);
        }
        // :343-347 — the static_scale attribute bars the conversion
        if rw.ctx.get_attr(op, "static_scale").is_some() {
            return Ok(false);
        }
        // :349-352 — the in/out element types must match
        let in_elem = rw.ctx.value(rw.ctx.op(op).operands[1]).ty.elem_type;
        let out_elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        if in_elem != out_elem {
            return Ok(false);
        }
        // :354-358 — the activation is the non-const side, the bias the
        // const one
        let (input1, input2) = (rw.ctx.op(op).operands[0], rw.ctx.op(op).operands[1]);
        let lhs_is_activation = get_const_parent(rw.ctx, input1).is_none();
        let (activation_input, bias_input) = if lhs_is_activation {
            (input1, input2)
        } else {
            (input2, input1)
        };
        if get_const_parent(rw.ctx, bias_input).is_none() {
            return Ok(false);
        }
        // :360-376 — verifyAndBroadcastInput (the scalar-broadcast arm
        // lands here; the spatial-transpose arms stay loud)
        let mul_out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let Some(bias_value) = verify_and_broadcast_bias(rw, op, bias_input, &mul_out_shape)?
        else {
            return Ok(false);
        };
        // :429-437 — the Negative-bias negation: `newInput` defined by an
        // IE.Negative over the bias const => the const rescaled by -1.0
        // (transformContentAttr().rescale(-1.0) — the negated const
        // replaces the bias; the Negative op dies with the Add)
        let mut bias_value = bias_value;
        if rw
            .ctx
            .defining_op(bias_value)
            .map(|d| rw.ctx.op(d).name.to_string())
            .is_some_and(|n| n == "IE.Negative")
        {
            let bias_const = get_const_parent(rw.ctx, bias_value)
                .ok_or("ConvertToScaleShift: the Negative bias has no const parent")?;
            let negated = rescale_const(rw.ctx, InsertPos::Before(op), bias_const, -1.0)?;
            bias_value = rw.ctx.op(negated).results[0];
        }
        if self.root.op == "Subtract" {
            let operands: Vec<ValueId> = rw.ctx.op(op).operands.clone();
            let out_result = rw.ctx.op(op).results[0];
            // (:401-416) — Subtract(const, activation) =>
            // ScaleShift(activation, scale=-1, bias=const-broadcast);
            // the equal-shape form declines
            if get_const_parent(rw.ctx, operands[0]).is_some() {
                let (i1, i2) = (operands[0], operands[1]);
                if rw.ctx.value(i1).ty.shape.raw() == rw.ctx.value(i2).ty.shape.raw() {
                    return Ok(false);
                }
                let activation_input = i2;
                let mul_out_shape2 = rw.ctx.value(out_result).ty.shape.raw().to_vec();
                let out_channels = mul_out_shape2[1];
                let elem_type = rw.ctx.value(out_result).ty.elem_type;
                let scale_ty = NdType::new(
                    Shape(vec![1, out_channels, 1, 1]),
                    DimsOrder::from_num_dims(4),
                    elem_type,
                    rw.ctx.value(out_result).ty.mem_kind,
                );
                let neg_bytes = splat_bytes_pub(elem_type, -1.0, out_channels as usize);
                let scale_const =
                    rw.create_before(op, OpName::new("const", "Declare"), vec![], vec![scale_ty]);
                rw.ctx.op_mut(scale_const).loc = Some(crate::vpux::dialect::ie::append_loc_str(
                    &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                    "neg_scale",
                ));
                if let Some(bytes) = neg_bytes {
                    rw.ctx
                        .set_attr(scale_const, "content_bytes", Attribute::Bytes(bytes.into()));
                }
                let scale_val = rw.ctx.op(scale_const).results[0];
                let out_ty = rw.ctx.value(out_result).ty.clone();
                let new = rw.create_before(
                    op,
                    OpName::new("IE", "ScaleShift"),
                    vec![activation_input, scale_val, bias_value],
                    vec![out_ty],
                );
                rw.ctx.set_attr(
                    new,
                    "operandSegmentSizes",
                    Attribute::IntArray(vec![1, 1, 1]),
                );
                let out = rw.ctx.op(new).results[0];
                rw.replace_op(op, &[out]);
                return Ok(true);
            }
            // (:429-437) — Subtract(activation, const): the bias const
            // (already broadcast) is rescaled by -1
            let Some(bias_const) = get_const_parent(rw.ctx, bias_value) else {
                return Ok(false);
            };
            let negated = rescale_const(rw.ctx, InsertPos::Before(op), bias_const, -1.0)?;
            let negated_val = rw.ctx.op(negated).results[0];
            let out_ty = rw.ctx.value(out_result).ty.clone();
            let new = rw.create_before(
                op,
                OpName::new("IE", "ScaleShift"),
                vec![activation_input, negated_val],
                vec![out_ty],
            );
            rw.ctx.set_attr(
                new,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 0, 1]),
            );
            let out = rw.ctx.op(new).results[0];
            rw.replace_op(op, &[out]);
            return Ok(true);
        }
        // :464-465 — replaceOpWithNewOp<IE::ScaleShiftOp>(type, activation,
        // /*weights=*/nullptr, biases)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("IE", "ScaleShift"),
            vec![activation_input, bias_value],
            vec![out_ty],
        );
        rw.ctx.set_attr(
            new,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 0, 1]),
        );
        let out = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// Const::createFloatConst — the splat byte window at the element type
/// (f16/f32/f64; bf16 not produced by the corpus paths).
pub(crate) fn splat_bytes_pub(
    elem: crate::vpux::ir::types::ElemType,
    value: f32,
    count: usize,
) -> Option<Vec<u8>> {
    use crate::vpux::ir::types::ElemType;
    let mut out = Vec::new();
    for _ in 0..count {
        match elem {
            ElemType::F16 => out.extend_from_slice(
                &crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(value).to_le_bytes(),
            ),
            ElemType::F32 => out.extend_from_slice(&value.to_le_bytes()),
            ElemType::F64 => out.extend_from_slice(&(value as f64).to_le_bytes()),
            _ => return None,
        }
    }
    Some(out)
}

/// biasConst.transformContentAttr().rescale(-1.0) — a new const with
/// every element negated (the byte window at the final element type).
fn rescale_const(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    decl: OpId,
    factor: f32,
) -> Result<OpId, String> {
    let Some(bytes) = ctx
        .get_attr(decl, "content_bytes")
        .and_then(|a| a.as_byte_arc())
    else {
        return Err("ConvertToScaleShift: bias const without content".into());
    };
    let ty = ctx.value(ctx.op(decl).results[0]).ty.clone();
    let per = match ty.elem_type {
        crate::vpux::ir::types::ElemType::F16 => 2,
        crate::vpux::ir::types::ElemType::F32 => 4,
        crate::vpux::ir::types::ElemType::F64 => 8,
        other => return Err(format!("ConvertToScaleShift: rescale on {other:?} const")),
    };
    let mut new_bytes = Vec::with_capacity(bytes.len());
    for w in bytes.chunks(per) {
        let v = match per {
            2 => {
                let h = u16::from_le_bytes([w[0], w[1]]);
                crate::vpux::dialect::ie::f16_bits_to_f32_pub(h)
            }
            4 => f32::from_le_bytes([w[0], w[1], w[2], w[3]]),
            _ => f64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]) as f32,
        };
        let scaled = v * factor;
        match per {
            2 => new_bytes.extend_from_slice(
                &crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(scaled)
                    .to_le_bytes(),
            ),
            4 => new_bytes.extend_from_slice(&scaled.to_le_bytes()),
            _ => new_bytes.extend_from_slice(&(scaled as f64).to_le_bytes()),
        }
    }
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        Some(crate::vpux::dialect::ie::take_op_loc(
            ctx,
            decl_for_loc(ctx, decl),
            "bias_in",
        )),
        pos,
    );
    ctx.set_attr(new, "content_bytes", Attribute::Bytes(new_bytes.into()));
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, decl);
    // the reference keeps the fold SYMBOLIC (ContentAttr::rescale) —
    // base window + the #const.Rescale transform carry the print form
    stamp_lit_transform(
        ctx,
        new,
        decl,
        format!(
            "#const.Rescale<{} : f64>",
            crate::vpux::lit::mlir::fmt_f64(factor as f64)
        ),
    );
    Ok(new)
}

fn decl_for_loc(_ctx: &IrContext, decl: OpId) -> OpId {
    decl
}

/// convert_to_scale_shift.cpp:833-845 `ConvertToScaleShiftPass::
/// safeRunOnFunc` — applyPatternsGreedily over the pattern set (the
/// Multiply patterns are the recorded scoped gaps, see the module doc).
pub struct ConvertToScaleShiftPass;

impl Pass for ConvertToScaleShiftPass {
    fn name(&self) -> &'static str {
        "IE.convert-to-scale-shift"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_scale_shift.cpp:833-845"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            // :837 — benefit level [0]: the H/W-splat fold runs BEFORE the
            // convert patterns (the [1,1,H,1] splat weights collapse to
            // [1,1,1,1] so the C-scalar broadcast arm owns the product)
            set.add(Box::new(FoldMultiplyHWSplatWeights));
            set.add(Box::new(ConvertBiasToScaleShift {
                root: OpName::new("IE", "Add"),
            }));
            // the Subtract instantiation of the same template (loud arms)
            set.add(Box::new(ConvertBiasToScaleShift {
                root: OpName::new("IE", "Subtract"),
            }));
            // MILE-13: the Multiply pattern (the scale-query row owner;
            // FoldMultiplyHWSplatWeights declines structurally — no
            // H/W-splat weights form on the corpus, and
            // AdjustMultiplyLayoutToNHWC is never registered at this
            // site — pipelines.cpp:495 passes enableNCEEltwiseMultiply
            // = false)
            set.add(Box::new(ConvertMultiplyToScaleShift));
            drivers::apply_patterns_greedily_cse_consts(module, body, set, 10).map_err(|e| {
                PassError {
                    pass: "IE.convert-to-scale-shift",
                    message: e,
                }
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// convert_to_scale_shift.cpp:464 — the mnist form: Add(conv_out
    /// [1,8,28,28], const [1,8,1,1]) becomes ScaleShift with the
    /// operandSegmentSizes [1,0,1] (weights elided).
    #[test]
    fn add_bias_becomes_scale_shift() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let act = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let bias = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 8, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(bias, "content", Attribute::Bytes(vec![0u8; 8 * 2].into()));
            let (av, bv) = (b.ctx().op(act).results[0], b.ctx().op(bias).results[0]);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, bv],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            b.ctx().op_mut(add).loc = Some("Plus30".into());
            let out = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        ConvertToScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Convolution".to_string(),
                "const.Declare".to_string(),
                "IE.ScaleShift".to_string(),
                "func.return".to_string(),
            ]
        );
        let ss = ops[2];
        assert_eq!(ctx.op(ss).operands.len(), 2);
        assert_eq!(
            ctx.get_attr(ss, "operandSegmentSizes")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 0, 1].as_slice())
        );
    }

    /// the non-const bias declines (getConstParentOp fails).
    #[test]
    fn non_const_bias_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let c = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 1, 1])],
                body,
            );
            let (av, cv) = (b.ctx().op(a).results[0], b.ctx().op(c).results[0]);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, cv],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let out = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        ConvertToScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "no conversion");
    }

    /// the f32 bias declines (isScaleShiftAdaptationSupported).
    #[test]
    fn f32_bias_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let bias = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    Shape(vec![1, 8, 1, 1]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F32,
                    MemoryKind::DDR,
                )],
                body,
            );
            let (av, bv) = (b.ctx().op(a).results[0], b.ctx().op(bias).results[0]);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, bv],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let out = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        ConvertToScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "no conversion");
    }

    /// QWEN ROUND-2 repro: the member-97 product — Add(Transpose(Convert)
    /// [1,1152,1,1], const [1,1152,1,1]) — must become ScaleShift.
    #[test]
    fn add_qwen_member97_product_becomes_scale_shift() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 1, 1, 1152]));
        let cvt = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                OpName::new("IE", "Convert"),
                vec![arg],
                vec![f16(vec![1, 1, 1, 1152])],
                body,
            )
        };
        let cvt_v = ctx.op(cvt).results[0];
        let tr = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                OpName::new("IE", "Transpose"),
                vec![cvt_v],
                vec![f16(vec![1, 1152, 1, 1])],
                body,
            )
        };
        ctx.set_attr(tr, "order", Attribute::IntArray(vec![0, 3, 1, 2]));
        let tr_v = ctx.op(tr).results[0];
        let cst = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 1152, 1, 1])],
                body,
            )
        };
        ctx.set_attr(
            cst,
            "content_bytes",
            Attribute::Bytes(vec![0u8; 1152 * 2].into()),
        );
        let cst_v = ctx.op(cst).results[0];
        let add = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                OpName::new("IE", "Add"),
                vec![tr_v, cst_v],
                vec![f16(vec![1, 1152, 1, 1])],
                body,
            )
        };
        let ret_v = ctx.op(add).results[0];
        {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(OpName::new("func", "return"), vec![ret_v], vec![], body);
        }
        let mut pass = ConvertToScaleShiftPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .into_iter()
            .map(|o| ctx.op(o).name.to_string())
            .collect();
        eprintln!("ops: {names:?}");
        assert!(
            names.iter().any(|n| n == "IE.ScaleShift"),
            "the Add did not convert: {names:?}"
        );
    }
}
