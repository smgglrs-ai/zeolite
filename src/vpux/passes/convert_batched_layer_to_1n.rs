//! ConvertBatchedLayerTo1NPass 1:1
//! (dialect/IE/transforms/passes/convert_batched_layer_to_1n.cpp, 751 l —
//! the trace's member 232, THE zdec2 root owner the round-3 dump bisect
//! identified).
//!
//! A dialect conversion (`mlir::applyPartialConversion`,
//! convert_batched_layer_to_1n.cpp:701-741) that un-batches N>1 layers to
//! N=1: every dynamically-ILLEGAL op of the ten registered classes is
//! rewritten by its converter. The generic [`BaseLayerConverter`] path
//! (:124-146) transposes the layer's input(s) — swapping the batch dim N
//! with the first spatial dim that is 1 (H, then W — `getDimEqualsToOne`
//! :45-56) — clones the layer over the transposed input, then transposes
//! the output back with the same permutation. The zdec2 evidence (the
//! round-3 live before/after pair at member 232, docs/data/
//! zdec2-ConvertBatchedLayerTo1N-{BEFORE,AFTER}.ir): all 17 FC-route
//! Convolutions carry the flattened head batch (N=8/16, H=W=1), each gets
//! the in+out `(d2,d1,d0,d3)` transpose pair — T 6→40, every other class
//! untouched (the Adds/Multiplies are N=1 post-AR, the Swishes decline,
//! the pools/mnist classes never fire — gate-proven no-op on mnist-12).

use crate::vpux::dialect::ie;
use crate::vpux::ir::types::{Dim, DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, LegalityFn, TypeConverter,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

// ---------------------------------------------------------------------------
// The shared shape predicates (:39-61 + the isLegal* family :499-600)
// ---------------------------------------------------------------------------

/// convert_batched_layer_to_1n.cpp:39-43 `isEqualToOne`.
fn is_equal_to_one(ctx: &IrContext, value: ValueId, dim: Dim) -> bool {
    let shape = &ctx.value(value).ty.shape;
    shape.get(dim) == 1
}

/// :45-56 `getDimEqualsToOne` — the candidates are H then W
/// (Dims4D::Act::H=2, W=3); the first dim at which EVERY value is 1.
fn get_dim_equals_to_one(ctx: &IrContext, values: &[ValueId]) -> Option<Dim> {
    for dim in [Dim::unchecked(2), Dim::unchecked(3)] {
        if values.iter().all(|&v| is_equal_to_one(ctx, v, dim)) {
            return Some(dim);
        }
    }
    None
}

/// :58-61 `isShapeRankEq4`.
fn is_shape_rank_eq4(ctx: &IrContext, value: ValueId) -> bool {
    ctx.value(value).ty.shape.rank() == 4
}

/// IE::isPerAxisQuant (dialect/IE/utils/quantization.hpp) — whether the
/// type is a per-axis quantized type. The substrate's element-type
/// universe carries no quantized kinds (the f16 corpus), so this is the
/// constant false with the citation — the recorded judgment.
fn is_per_axis_quant(_ctx: &IrContext, _value: ValueId) -> bool {
    false
}

/// IE::hasDynamicTensors — the substrate shapes are static (the corpus
/// imports bounded forms); the dynamic arm is the recorded constant.
fn has_dynamic_tensors(ctx: &IrContext, value: ValueId) -> bool {
    ctx.value(value).ty.shape.is_dynamic()
}

/// :499-510 `isLegalGeneric` — dynamic, non-4D, batch-1, or per-axis
/// quantized inputs are LEGAL (left alone).
fn is_legal_generic(ctx: &IrContext, input: ValueId, output: ValueId) -> bool {
    if has_dynamic_tensors(ctx, input) {
        return true;
    }
    let has_per_axis = is_per_axis_quant(ctx, input) || is_per_axis_quant(ctx, output);
    !is_shape_rank_eq4(ctx, input) || is_equal_to_one(ctx, input, Dim::unchecked(0)) || has_per_axis
}

/// :63-80 `isLegalConvToGroupConv` — only the 4D IC=OC=FC=1, N>1, H>1,
/// W>1 conv would take the GroupConvolution route (TRUE = legal for that
/// check, i.e. NOT converted to GroupConv).
fn is_legal_conv_to_group_conv(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    let input = od.operands[0];
    let filter = od.operands[1];
    let input_shape = ctx.value(input).ty.shape.raw();
    let filter_shape = ctx.value(filter).ty.shape.raw();
    // :68-70 — non-4D tensors are legal for this check
    if input_shape.len() != 4 || filter_shape.len() != 4 {
        return true;
    }
    let (n, ic, h, w) = (
        input_shape[0],
        input_shape[1],
        input_shape[2],
        input_shape[3],
    );
    let (oc, fc) = (filter_shape[0], filter_shape[1]);
    !(ic == 1 && oc == 1 && fc == 1 && n > 1 && h > 1 && w > 1)
}

/// :512-518 `isLegalConvOp`.
fn is_legal_conv_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    let (input, filter, output) = (od.operands[0], od.operands[1], od.results[0]);
    if is_legal_generic(ctx, input, output) {
        return true;
    }
    let transposed_dim = get_dim_equals_to_one(ctx, &[input]);
    match transposed_dim {
        // :517 — legal when the filter is NOT 1 at the transposed dim
        Some(dim) => !is_equal_to_one(ctx, filter, dim),
        None => true,
    }
}

/// :520-527 `isLegalGroupConvOp`.
fn is_legal_group_conv_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    let (input, filter, output) = (od.operands[0], od.operands[1], od.results[0]);
    if is_legal_generic(ctx, input, output) {
        return true;
    }
    let transposed_dim = get_dim_equals_to_one(ctx, &[input]);
    let perm_ok = match transposed_dim {
        Some(dim) => !is_equal_to_one(ctx, filter, dim),
        None => true,
    };
    perm_ok && !is_equal_to_one(ctx, input, Dim::unchecked(1))
}

/// pooling_utils.hpp:19-40 `isEltwisePooling` + :42-60
/// `isIdentityPooling` — kernel/strides all 1, pads all 0, no post-op,
/// no clamp (the AvgPool non-one static scale arm is recorded; the
/// substrate carries no static_scale attr on the corpus pools).
fn is_identity_pooling(ctx: &IrContext, op: OpId) -> bool {
    let all = |key: &str, f: &dyn Fn(i64) -> bool| match ctx.get_attr(op, key) {
        Some(Attribute::IntArray(v)) => v.iter().all(|&x| f(x)),
        _ => false,
    };
    all("kernel", &|x| x == 1)
        && all("strides", &|x| x == 1)
        && all("pads_begin", &|x| x == 0)
        && all("pads_end", &|x| x == 0)
        && ctx.get_attr(op, "post_op").is_none()
        && ctx.get_attr(op, "clamp").is_none()
}

/// :529-550 `isLegalPoolOp`.
fn is_legal_pool_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    let (input, output) = (od.operands[0], od.results[0]);
    if is_legal_generic(ctx, input, output) {
        return true;
    }
    if is_identity_pooling(ctx, op) {
        return false;
    }
    let Some(transposed_dim) = get_dim_equals_to_one(ctx, &[input]) else {
        return true;
    };
    let kernel = match ctx.get_attr(op, "kernel") {
        Some(Attribute::IntArray(v)) => v,
        _ => return true,
    };
    if transposed_dim == Dim::unchecked(2) {
        // H — Dims4D::Kernel::Y
        kernel[0] != 1
    } else {
        // W — Dims4D::Kernel::X
        kernel[1] != 1
    }
}

/// utils/infer_output_shape.cpp:41-43 `isBroadcastable`.
fn is_broadcastable(d0: i64, d1: i64) -> bool {
    d0 == 1 || d1 == 1 || d0 == d1
}

/// :571-600 `isLegalEltwiseOp`.
fn is_legal_eltwise_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    if od.operands.len() < 2 {
        return true;
    }
    let (i1, i2, out) = (od.operands[0], od.operands[1], od.results[0]);
    let has_per_axis =
        is_per_axis_quant(ctx, i1) || is_per_axis_quant(ctx, i2) || is_per_axis_quant(ctx, out);
    let s1 = ctx.value(i1).ty.shape.raw();
    let s2 = ctx.value(i2).ty.shape.raw();
    // :583-593 — the Multiply arm: a weights operand with spatial extent
    // and N < C stays legal (not un-batched — the ScaleShift direction)
    if od.name == ie::MULTIPLY() {
        let out_shape = ctx.value(out).ty.shape.raw();
        let lhs_is_activation = s1 == out_shape;
        let weights_shape = if lhs_is_activation { s2 } else { s1 };
        if (weights_shape[2] != 1 || weights_shape[3] != 1) && weights_shape[0] < weights_shape[1] {
            return true;
        }
    }
    // :595-599
    !is_shape_rank_eq4(ctx, i2)
        || is_equal_to_one(ctx, i1, Dim::unchecked(0))
        || !is_shape_rank_eq4(ctx, i1)
        || !is_broadcastable(s1[0] * s1[1], s2[0] * s2[1])
        || has_per_axis
}

/// :552-569 `isLegalImplicitOp` (Sigmoid/Convert).
fn is_legal_implicit_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    let has_per_axis =
        is_per_axis_quant(ctx, od.operands[0]) || is_per_axis_quant(ctx, od.results[0]);
    // :556-565 — a Convert whose single use is a Convolution reading it
    // as the SCALE operand stays legal
    if od.name == OpName::new("IE", "Convert") {
        let result = od.results[0];
        let uses = ctx.value(result).uses.clone();
        if uses.len() == 1 {
            let user = uses[0].op;
            if ctx.op(user).name == ie::CONVOLUTION() {
                // the conv's scale operand slot (the substrate conv
                // operand order: input, filter, bias?, scale?)
                if ctx.op(user).operands.last() == Some(&result) && ctx.op(user).operands.len() > 3
                {
                    return true;
                }
            }
        }
    }
    // :567-568
    !is_shape_rank_eq4(ctx, od.operands[0])
        || is_equal_to_one(ctx, od.operands[0], Dim::unchecked(0))
        || has_per_axis
        // inShape.isDynamic() — the substrate shapes are static
        || od.operands.len() != 1
        || od.results.len() != 1
}

// ---------------------------------------------------------------------------
// createTransposeForLayerInput (:82-97) + the clone type inference
// ---------------------------------------------------------------------------

/// :82-97 — the input transpose: the identity permutation with the
/// positions of N and `dim` (per the INPUT's dims order) swapped. The
/// result type keeps the substrate's rank-canonical order (the recorded
/// convention of ie::create_transpose — the perm rides the attr).
fn create_transpose_for_layer_input(
    rw: &mut ConversionDriver,
    input: ValueId,
    dim: Dim,
    anchor: OpId,
    index: Option<usize>,
) -> Result<(ValueId, Vec<i64>), String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    let dim_order = in_ty.order;
    let rank = dim_order.num_dims();
    let mut trans_perm: Vec<i64> = (0..rank as i64).collect();
    let n_pos = dim_order
        .dim_pos(Dim::unchecked(0))
        .map_err(|e| e.to_string())?;
    let dim_pos = dim_order.dim_pos(dim).map_err(|e| e.to_string())?;
    trans_perm[n_pos] = dim_pos as i64;
    trans_perm[dim_pos] = n_pos as i64;
    // the permuted shape + the rank-canonical result order
    let out_shape: Vec<i64> = trans_perm
        .iter()
        .map(|&p| in_ty.shape.raw()[p as usize])
        .collect();
    let out_ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(rank),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let op = rw.create_before(anchor, ie::TRANSPOSE(), vec![input], vec![out_ty]);
    rw.ctx
        .set_attr(op, "order", Attribute::IntArray(trans_perm.clone()));
    // appendLoc(loc, "ConvertBatchedLayer_inTranspose{0}", idx) — :94-95
    let base = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    let new_loc = match index {
        Some(i) => format!("{base}.ConvertBatchedLayer_inTranspose{i}"),
        None => format!("{base}.ConvertBatchedLayer_inTranspose"),
    };
    rw.ctx.op_mut(op).loc = Some(new_loc);
    Ok((rw.ctx.op(op).results[0], trans_perm))
}

/// ConvolutionOp::inferReturnTypeComponents
/// (dialect/IE/IR/ops/convolution.cpp:222-265 → inferConvolutionOutputShapeInfo,
/// utils/infer_output_shape.cpp:443 — the ov::op::v1::Convolution
/// formula): [N, OC, (H+pb+pe-dil*(KH-1)-1)/st+1, (W+pb+pe-dil*(KW-1)-1)/st+1].
fn conv_result_type(
    ctx: &IrContext,
    input: ValueId,
    filter: ValueId,
    op: OpId,
) -> Result<NdType, String> {
    let i = ctx.value(input).ty.shape.raw();
    let f = ctx.value(filter).ty.shape.raw();
    let elem = ctx.value(ctx.op(op).results[0]).ty.elem_type;
    let attr = |k: &str| -> Vec<i64> {
        ctx.get_attr(op, k)
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .unwrap_or_else(|| vec![1, 1])
    };
    let (st, pb, pe, dil) = (
        attr("strides"),
        attr("pads_begin"),
        attr("pads_end"),
        attr("dilations"),
    );
    let oh = (i[2] + pb[0] + pe[0] - dil[0] * (f[2] - 1) - 1) / st[0] + 1;
    let ow = (i[3] + pb[1] + pe[1] - dil[1] * (f[3] - 1) - 1) / st[1] + 1;
    Ok(ie::retyped(vec![i[0], f[0], oh, ow], elem))
}

/// The eltwise clone's result type — the numpy broadcast of the two
/// transposed inputs (the Eltwise ops' inferReturnTypeComponents shape
/// rule, eltwise.td's NumpyBroadcast).
fn eltwise_result_type(
    ctx: &IrContext,
    i1: ValueId,
    i2: ValueId,
    out: ValueId,
) -> Result<NdType, String> {
    let s1 = ctx.value(i1).ty.shape.raw();
    let s2 = ctx.value(i2).ty.shape.raw();
    if s1.len() != s2.len() {
        return Err(format!("eltwise clone: rank mismatch {s1:?} vs {s2:?}"));
    }
    let shape: Vec<i64> = s1
        .iter()
        .zip(s2.iter())
        .map(|(&a, &b)| if a >= b { a } else { b })
        .collect();
    Ok(ie::retyped(shape, ctx.value(out).ty.elem_type))
}

/// The pool clone's result type (pooling.td inferReturnTypeComponents —
/// the conv-family window formula over the kernel/strides/pads attrs).
fn pool_result_type(ctx: &IrContext, input: ValueId, op: OpId) -> Result<NdType, String> {
    let i = ctx.value(input).ty.shape.raw();
    let elem = ctx.value(ctx.op(op).results[0]).ty.elem_type;
    let attr = |k: &str| -> Vec<i64> {
        ctx.get_attr(op, k)
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .unwrap_or_else(|| vec![1, 1])
    };
    let (k, st, pb, pe) = (
        attr("kernel"),
        attr("strides"),
        attr("pads_begin"),
        attr("pads_end"),
    );
    let oh = (i[2] + pb[0] + pe[0] - k[0]) / st[0] + 1;
    let ow = (i[3] + pb[1] + pe[1] - k[1]) / st[1] + 1;
    Ok(ie::retyped(vec![i[0], i[1], oh, ow], elem))
}

/// The single-input clone's result type (Sigmoid/Convert — the same
/// shape as the transposed input, the original output's elem type).
fn unary_result_type(ctx: &IrContext, input: ValueId, out: ValueId) -> NdType {
    let ty = ctx.value(input).ty.clone();
    ie::retyped(ty.shape.raw().to_vec(), ctx.value(out).ty.elem_type)
}

// ---------------------------------------------------------------------------
// BaseLayerConverter (:103-169) — the generic transpose path
// ---------------------------------------------------------------------------

/// Which operands mapOperands transposes (:154-159): index 0 only for
/// non-eltwise ops (conv/pool), every operand for the Eltwise-trait ops.
fn is_eltwise_op(name: &OpName) -> bool {
    matches!(name.op.as_str(), "Add" | "Multiply" | "Subtract" | "Power")
}

/// The layer family's clone result type (:136 inferReturnTypes on the
/// cloned op — SHAPE | LAYOUT).
fn layer_clone_result_type(
    ctx: &IrContext,
    op: OpId,
    mapped_operands: &[ValueId],
) -> Result<Vec<NdType>, String> {
    let od = ctx.op(op);
    let out = od.results[0];
    let ty = match od.name.op.as_str() {
        "Convolution" | "GroupConvolution" => {
            conv_result_type(ctx, mapped_operands[0], od.operands[1], op)?
        }
        "Add" | "Multiply" | "Subtract" | "Power" => {
            eltwise_result_type(ctx, mapped_operands[0], mapped_operands[1], out)?
        }
        "MaxPool" | "AvgPool" => pool_result_type(ctx, mapped_operands[0], op)?,
        "Sigmoid" | "Convert" => unary_result_type(ctx, mapped_operands[0], out),
        other => {
            return Err(format!(
                "BaseLayerConverter: unsupported clone family {other}"
            ))
        }
    };
    Ok(vec![ty])
}

/// :124-146 `BaseLayerConverter::matchAndRewrite` — the generic path.
/// `layer_specific` is the family's layerSpecificRewriter arm (:114);
/// `None` = failure (fall through to the generic path), `Some(())` =
/// success (the arm already rewrote the op).
fn base_layer_match_and_rewrite(
    rw: &mut ConversionDriver,
    op: OpId,
    layer_specific: impl Fn(&mut ConversionDriver, OpId) -> Result<Option<()>, String>,
) -> Result<bool, String> {
    if layer_specific(rw, op)?.is_some() {
        return Ok(true);
    }
    // :132-135 — mapOperands: transpose every mapped input, keep the
    // FIRST transpose's perm as the output perm (:164)
    let operands: Vec<ValueId> = rw.ctx.op(op).operands.clone();
    let input_vals: Vec<ValueId> = if is_eltwise_op(&rw.ctx.op(op).name) {
        operands.clone()
    } else {
        vec![operands[0]]
    };
    // :160 — getDimEqualsToOne(...).value(); a miss cannot happen for an
    // op the legality predicates made illegal (they require the dim),
    // except the identity-pooling arm — loud on this substrate
    let Some(dim) = get_dim_equals_to_one(rw.ctx, &input_vals) else {
        return Err(format!(
            "ConvertBatchedLayerTo1N: no dim equals one for {} at {:?} (the identity-pooling arm without a free dim)",
            rw.ctx.op(op).name,
            rw.ctx.op(op).loc
        ));
    };
    // mapper.map(input, inTranspose.getOutput()) — the IRMapping is
    // VALUE-keyed; a duplicated operand value maps once (the LAST
    // transpose wins, as IRMapping::map overwrites)
    let mut value_map: std::collections::HashMap<ValueId, ValueId> =
        std::collections::HashMap::new();
    let mut order_perm: Option<Vec<i64>> = None;
    for (idx, &input) in input_vals.iter().enumerate() {
        let (in_transpose, perm) = create_transpose_for_layer_input(rw, input, dim, op, Some(idx))?;
        if order_perm.is_none() {
            order_perm = Some(perm);
        }
        value_map.insert(input, in_transpose);
    }
    let trans_perm = order_perm.unwrap();
    // :135-136 — clone(*origOp, mapper) + inferReturnTypes(SHAPE|LAYOUT)
    let new_operands: Vec<ValueId> = operands
        .iter()
        .map(|&o| *value_map.get(&o).unwrap_or(&o))
        .collect();
    let result_types = layer_clone_result_type(rw.ctx, op, &new_operands)?;
    let new_op = rw.clone_op(op, new_operands, result_types);
    // :138-143 — the output transpose with the SAME perm, replacing the
    // original op
    let output = rw.ctx.op(new_op).results[0];
    let in_ty = rw.ctx.value(output).ty.clone();
    let out_shape: Vec<i64> = trans_perm
        .iter()
        .map(|&p| in_ty.shape.raw()[p as usize])
        .collect();
    let out_ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(in_ty.shape.rank()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let out_transpose = rw.create_before(op, ie::TRANSPOSE(), vec![output], vec![out_ty]);
    rw.ctx
        .set_attr(out_transpose, "order", Attribute::IntArray(trans_perm));
    let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(out_transpose).loc = Some(format!("{base}.transpose_output"));
    let out_value = rw.ctx.op(out_transpose).results[0];
    rw.replace_op(op, &[out_value]);
    Ok(true)
}

// ---------------------------------------------------------------------------
// The layer-specific arms
// ---------------------------------------------------------------------------

/// :350-415 `ConvLayerConverter::layerSpecificRewriter`.
fn conv_layer_specific(rw: &mut ConversionDriver, op: OpId) -> Result<Option<()>, String> {
    let (input, filter) = {
        let od = rw.ctx.op(op);
        (od.operands[0], od.operands[1])
    };
    // :352-354 — the GroupConv route declines (isLegalConvToGroupConv)
    if input != filter && is_legal_conv_to_group_conv(rw.ctx, op) {
        return Ok(None);
    }
    if input == filter {
        // :356-372 — the input==filter arm: the same transpose + clone +
        // output-transpose chain, with the clone's result elem type
        // pinned to the ORIGINAL output's (:363-365)
        let dim = get_dim_equals_to_one(rw.ctx, &[input])
            .ok_or_else(|| "conv input==filter arm: no dim equals one".to_string())?;
        let (in_transpose, trans_perm) =
            create_transpose_for_layer_input(rw, input, dim, op, None)?;
        let mut new_operands = rw.ctx.op(op).operands.clone();
        new_operands[0] = in_transpose;
        new_operands[1] = in_transpose; // the filter IS the input
        let result_types = vec![conv_result_type(rw.ctx, in_transpose, in_transpose, op)?];
        let new_op = rw.clone_op(op, new_operands, result_types);
        let output = rw.ctx.op(new_op).results[0];
        let in_ty = rw.ctx.value(output).ty.clone();
        let out_shape: Vec<i64> = trans_perm
            .iter()
            .map(|&p| in_ty.shape.raw()[p as usize])
            .collect();
        let out_ty = NdType::new(
            Shape(out_shape),
            DimsOrder::from_num_dims(in_ty.shape.rank()),
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let out_transpose = rw.create_before(op, ie::TRANSPOSE(), vec![output], vec![out_ty]);
        rw.ctx
            .set_attr(out_transpose, "order", Attribute::IntArray(trans_perm));
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(out_transpose).loc = Some(format!("{base}.transpose_output"));
        let out_value = rw.ctx.op(out_transpose).results[0];
        rw.replace_op(op, &[out_value]);
        return Ok(Some(()));
    }
    // :374-414 — the Convolution→GroupConvolution route (IC=OC=FC=1,
    // N>1, H>1, W>1): IE::createBroadcast + IE.ShapeCast in/out + the
    // GroupConvolution with groups=N. No corpus op reaches it (the
    // zdec2/mnist convs all have IC>1 or H=W=1 — the live dumps); the
    // arm is LOUD per the no-stand-in rule.
    Err(concat!(
        "ConvLayerConverter: the Convolution->GroupConvolution route ",
        "(convert_batched_layer_to_1n.cpp:374-414) is not translated — ",
        "no corpus conv carries the IC=OC=FC=1, N>1, H>1, W>1 form",
    )
    .to_string())
}

/// :433-463 `GroupConvLayerConverter::layerSpecificRewriter` + :465-493
/// `reshapeForGroupConv` — no IE.GroupConvolution exists on the corpus
/// (the wave-4 final inventories); the arm is LOUD.
fn group_conv_layer_specific(_rw: &mut ConversionDriver, _op: OpId) -> Result<Option<()>, String> {
    Err(concat!(
        "GroupConvLayerConverter (convert_batched_layer_to_1n.cpp:421-493) ",
        "is not translated — no IE.GroupConvolution exists on the corpus"
    )
    .to_string())
}

/// :292-334 `PoolLayerConverter::layerSpecificRewriter` — the
/// identity-pooling arm without a free dim: the AffineReshape wrap
/// [N,C,H,W]→[1,N,C,H*W] (in) / back (out), with the reference's exact
/// dim_mappings.
fn pool_layer_specific(rw: &mut ConversionDriver, op: OpId) -> Result<Option<()>, String> {
    if !is_identity_pooling(rw.ctx, op) {
        return Ok(None);
    }
    // :299-302 — prefer the generic transpose path when a free dim exists
    if get_dim_equals_to_one(rw.ctx, &[rw.ctx.op(op).operands[0]]).is_some() {
        return Ok(None);
    }
    let input = rw.ctx.op(op).operands[0];
    let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let out_shape_orig = rw
        .ctx
        .value(rw.ctx.op(op).results[0])
        .ty
        .shape
        .raw()
        .to_vec();
    // :308-309 — [1, N, C, H*W]
    let new_in_shape = vec![1, in_shape[0], in_shape[1], in_shape[2] * in_shape[3]];
    let in_ar = {
        let ty = ie::retyped(new_in_shape.clone(), rw.ctx.value(input).ty.elem_type);
        let o = rw.create_before(
            op,
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![ty],
        );
        // :311-314 — the exact in dim mapping
        rw.ctx.set_attr(
            o,
            "dim_mapping",
            Attribute::StrArray(vec!["0,1".into(), "2".into(), "3".into(), "3".into()]),
        );
        rw.ctx
            .set_attr(o, "shape_value", Attribute::IntArray(new_in_shape));
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(o).loc = Some(format!("{base}.reshape_in"));
        rw.ctx.op(o).results[0]
    };
    // :318-322 — the cloned pool over the reshaped input
    let mut new_operands = rw.ctx.op(op).operands.clone();
    new_operands[0] = in_ar;
    let result_types = vec![pool_result_type(rw.ctx, in_ar, op)?];
    let new_pool = rw.clone_op(op, new_operands, result_types);
    let output = rw.ctx.op(new_pool).results[0];
    // :324-331 — the output AffineReshape back to the original shape
    let out_ar = rw.create_before(
        op,
        OpName::new("IE", "AffineReshape"),
        vec![output],
        vec![ie::retyped(
            out_shape_orig.clone(),
            rw.ctx.value(output).ty.elem_type,
        )],
    );
    rw.ctx.set_attr(
        out_ar,
        "dim_mapping",
        Attribute::StrArray(vec!["0".into(), "0,1".into(), "2".into(), "3".into()]),
    );
    rw.ctx
        .set_attr(out_ar, "shape_value", Attribute::IntArray(out_shape_orig));
    let out_value = rw.ctx.op(out_ar).results[0];
    rw.replace_op(op, &[out_value]);
    Ok(Some(()))
}

/// :192-201 `EltwiseLayerConverter::layerSpecificRewriter` — the
/// no-free-dim arm: reshape both inputs to [1, C*N, H, W] via
/// IE.ShapeCast (:218-244), the new eltwise (:248-260), and the output
/// ShapeCast back.
fn eltwise_layer_specific(rw: &mut ConversionDriver, op: OpId) -> Result<Option<()>, String> {
    let (i1, i2, out_elem) = {
        let od = rw.ctx.op(op);
        (
            od.operands[0],
            od.operands[1],
            rw.ctx.value(od.results[0]).ty.elem_type,
        )
    };
    if get_dim_equals_to_one(rw.ctx, &[i1, i2]).is_some() {
        return Ok(None);
    }
    let s1 = rw.ctx.value(i1).ty.shape.raw().to_vec();
    let s2 = rw.ctx.value(i2).ty.shape.raw().to_vec();
    let out_shape = rw
        .ctx
        .value(rw.ctx.op(op).results[0])
        .ty
        .shape
        .raw()
        .to_vec();
    // :225-233 — C*N collapsing
    let new_in1 = vec![1, s1[1] * s1[0], s1[2], s1[3]];
    let new_in2 = vec![1, s2[1] * s2[0], s2[2], s2[3]];
    let new_out = vec![1, out_shape[1] * out_shape[0], out_shape[2], out_shape[3]];
    let shape_cast =
        |rw: &mut ConversionDriver, input: ValueId, shape: Vec<i64>, loc_suffix: &str| {
            let ty = ie::retyped(shape.clone(), rw.ctx.value(input).ty.elem_type);
            let o = rw.create_before(op, OpName::new("IE", "ShapeCast"), vec![input], vec![ty]);
            rw.ctx
                .set_attr(o, "shape_value", Attribute::IntArray(shape));
            let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
            rw.ctx.op_mut(o).loc = Some(format!("{base}.{loc_suffix}"));
            rw.ctx.op(o).results[0]
        };
    let sc1 = shape_cast(rw, i1, new_in1, "shapecast_in1");
    let sc2 = shape_cast(rw, i2, new_in2, "shapecast_in2");
    // :253-256 — ConcreteOp::create carrying auto_broadcast/post_op/
    // clamp/output_padding/input_padding (the clone carries every attr)
    let result_type = ie::retyped(new_out, out_elem);
    let new_eltwise = rw.clone_op(op, vec![sc1, sc2], vec![result_type]);
    let new_out_value = rw.ctx.op(new_eltwise).results[0];
    // :258-259 — replaceOpWithNewOp<IE::ShapeCastOp>(..., outputShape)
    let out_sc = rw.create_before(
        op,
        OpName::new("IE", "ShapeCast"),
        vec![new_out_value],
        vec![ie::retyped(out_shape.clone(), out_elem)],
    );
    rw.ctx
        .set_attr(out_sc, "shape_value", Attribute::IntArray(out_shape));
    let out_value = rw.ctx.op(out_sc).results[0];
    rw.replace_op(op, &[out_value]);
    Ok(Some(()))
}

/// :664-681 `ImplicitLayerConverter::matchAndRewrite` — the
/// AffineReshape wrap for Sigmoid/Convert: in with the :625-628 mapping,
/// the clone (ALL-mode inference), out with the :629-632 mapping.
fn implicit_layer_match_and_rewrite(rw: &mut ConversionDriver, op: OpId) -> Result<bool, String> {
    let input = rw.ctx.op(op).operands[0];
    let orig_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    // affineReshapeInput :645-654 — C *= N, N = 1
    let mut target = orig_shape.clone();
    target[1] *= target[0];
    target[0] = 1;
    let reshape_in = {
        let ty = ie::retyped(target.clone(), rw.ctx.value(input).ty.elem_type);
        let o = rw.create_before(
            op,
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![ty],
        );
        // buildAffineReshape :625-628 — the in dim mapping
        rw.ctx.set_attr(
            o,
            "dim_mapping",
            Attribute::StrArray(vec!["0,1".into(), "1".into(), "2".into(), "3".into()]),
        );
        rw.ctx
            .set_attr(o, "shape_value", Attribute::IntArray(target));
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(o).loc = Some(format!("{base}.reshape input for implicit layer"));
        rw.ctx.op(o).results[0]
    };
    // :671-675 — the clone with ALL-mode inference (same shape, the
    // original output elem type)
    let result_type = unary_result_type(rw.ctx, reshape_in, rw.ctx.op(op).results[0]);
    let new_op = rw.clone_op(op, vec![reshape_in], vec![result_type]);
    let output = rw.ctx.op(new_op).results[0];
    // affineReshapeOutput :656-662 + buildAffineReshape :629-632 — the
    // out dim mapping, replacing the original
    let out_ar = rw.create_before(
        op,
        OpName::new("IE", "AffineReshape"),
        vec![output],
        vec![ie::retyped(
            orig_shape.clone(),
            rw.ctx.value(output).ty.elem_type,
        )],
    );
    rw.ctx.set_attr(
        out_ar,
        "dim_mapping",
        Attribute::StrArray(vec!["0".into(), "0,1".into(), "2".into(), "3".into()]),
    );
    rw.ctx
        .set_attr(out_ar, "shape_value", Attribute::IntArray(orig_shape));
    let out_value = rw.ctx.op(out_ar).results[0];
    rw.replace_op(op, &[out_value]);
    Ok(true)
}

// ---------------------------------------------------------------------------
// The ConversionPattern shells (one per registered pattern, :725-735)
// ---------------------------------------------------------------------------

macro_rules! layer_converter {
    ($name:ident, $op_name:expr, $specific:ident) => {
        struct $name;
        impl ConversionPattern for $name {
            fn name(&self) -> &'static str {
                concat!(stringify!($name), " (convert_batched_layer_to_1n.cpp)")
            }
            fn reference(&self) -> &'static str {
                "dialect/IE/transforms/passes/convert_batched_layer_to_1n.cpp:103-169"
            }
            fn root_op(&self) -> Option<OpName> {
                Some($op_name)
            }
            fn match_and_rewrite(
                &self,
                op: OpId,
                rw: &mut ConversionDriver,
            ) -> Result<bool, String> {
                base_layer_match_and_rewrite(rw, op, $specific)
            }
        }
    };
}

layer_converter!(ConvLayerConverter, ie::CONVOLUTION(), conv_layer_specific);
layer_converter!(
    GroupConvLayerConverter,
    OpName::new("IE", "GroupConvolution"),
    group_conv_layer_specific
);
layer_converter!(
    MaxPoolLayerConverter,
    OpName::new("IE", "MaxPool"),
    pool_layer_specific
);
layer_converter!(
    AvgPoolLayerConverter,
    OpName::new("IE", "AvgPool"),
    pool_layer_specific
);
layer_converter!(
    AddLayerConverter,
    OpName::new("IE", "Add"),
    eltwise_layer_specific
);
layer_converter!(
    MultiplyLayerConverter,
    ie::MULTIPLY(),
    eltwise_layer_specific
);
layer_converter!(
    SubtractLayerConverter,
    OpName::new("IE", "Subtract"),
    eltwise_layer_specific
);
layer_converter!(
    PowerLayerConverter,
    OpName::new("IE", "Power"),
    eltwise_layer_specific
);

macro_rules! implicit_converter {
    ($name:ident, $op_name:expr) => {
        struct $name;
        impl ConversionPattern for $name {
            fn name(&self) -> &'static str {
                concat!(stringify!($name), " (convert_batched_layer_to_1n.cpp)")
            }
            fn reference(&self) -> &'static str {
                "dialect/IE/transforms/passes/convert_batched_layer_to_1n.cpp:606-681"
            }
            fn root_op(&self) -> Option<OpName> {
                Some($op_name)
            }
            fn match_and_rewrite(
                &self,
                op: OpId,
                rw: &mut ConversionDriver,
            ) -> Result<bool, String> {
                implicit_layer_match_and_rewrite(rw, op)
            }
        }
    };
}

implicit_converter!(SigmoidLayerConverter, ie::SIGMOID());
implicit_converter!(ConvertLayerConverter, OpName::new("IE", "Convert"));

// ---------------------------------------------------------------------------
// ConvertBatchedLayerTo1NPass (:687-741)
// ---------------------------------------------------------------------------

pub struct ConvertBatchedLayerTo1NPass;

impl Pass for ConvertBatchedLayerTo1NPass {
    fn name(&self) -> &'static str {
        "IE.convert-batched-layer-to-1n"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_batched_layer_to_1n.cpp:687-741"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in crate::vpux::passes::ie::func_bodies(module) {
            // :704-723 — the ConversionTarget: the ten dynamically-legal
            // classes + the always-legal view ops
            let mut target = ConversionTarget::new();
            // :705-707 — the conv's legality is isLegalConvOp &&
            // isLegalConvToGroupConv (ONE dynamic predicate)
            let conv_fn: LegalityFn = Box::new(|ctx, op, _| {
                is_legal_conv_op(ctx, op) && is_legal_conv_to_group_conv(ctx, op)
            });
            target.add_dynamic_op(ie::CONVOLUTION(), conv_fn);
            let group_conv_fn: LegalityFn = Box::new(|ctx, op, _| is_legal_group_conv_op(ctx, op));
            target.add_dynamic_op(OpName::new("IE", "GroupConvolution"), group_conv_fn);
            for name in ["MaxPool", "AvgPool"] {
                let f: LegalityFn = Box::new(|ctx, op, _| is_legal_pool_op(ctx, op));
                target.add_dynamic_op(OpName::new("IE", name), f);
            }
            for name in ["Add", "Multiply", "Subtract", "Power"] {
                let f: LegalityFn = Box::new(|ctx, op, _| is_legal_eltwise_op(ctx, op));
                target.add_dynamic_op(OpName::new("IE", name), f);
            }
            for name in ["Sigmoid", "Convert"] {
                let f: LegalityFn = Box::new(|ctx, op, _| is_legal_implicit_op(ctx, op));
                target.add_dynamic_op(OpName::new("IE", name), f);
            }
            for name in [
                ie::TRANSPOSE(),
                OpName::new("IE", "ShapeCast"),
                OpName::new("IE", "Broadcast"),
                OpName::new("IE", "AffineReshape"),
                OpName::new("const", "Declare"),
            ] {
                target.add_legal_op(name);
            }
            // :725-738 — the pattern set in registration order
            let patterns: Vec<Box<dyn ConversionPattern>> = vec![
                Box::new(ConvLayerConverter),
                Box::new(GroupConvLayerConverter),
                Box::new(MaxPoolLayerConverter),
                Box::new(AvgPoolLayerConverter),
                Box::new(AddLayerConverter),
                Box::new(MultiplyLayerConverter),
                Box::new(SubtractLayerConverter),
                Box::new(PowerLayerConverter),
                Box::new(SigmoidLayerConverter),
                Box::new(ConvertLayerConverter),
            ];
            // the identity converter — the pass registers NO type
            // converter (the patterns are plain OpRewritePatterns in a
            // partial conversion; no materializations can arise)
            let identity = TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()));
            let mut driver = ConversionDriver::new(module, vec![identity]);
            driver
                .apply_partial_conversion(body, &target, patterns)
                .map_err(|e| PassError {
                    pass: "IE.convert-batched-layer-to-1n",
                    message: e,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn conv(
        ctx: &mut IrContext,
        body: BlockId,
        in_ty: NdType,
        filter_ty: NdType,
        out_ty: NdType,
    ) -> (OpId, OpId, OpId) {
        let mut b = OpBuilder::new(ctx);
        let input = b.create(OpName::new("IE", "Add"), vec![], vec![in_ty], body);
        let filter = b.create(OpName::new("IE", "Add"), vec![], vec![filter_ty], body);
        let iv = b.ctx().op(input).results[0];
        let fv = b.ctx().op(filter).results[0];
        let conv = b.create(
            OpName::new("IE", "Convolution"),
            vec![iv, fv],
            vec![out_ty],
            body,
        );
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
        ] {
            b.ctx().set_attr(conv, k, v);
        }
        let cv = b.ctx().op(conv).results[0];
        b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        (input, filter, conv)
    }

    /// The zdec2 q_0 form: input [8,128,1,1] x filter [128,128,1,1] ->
    /// [8,128,1,1] — the generic path wraps the conv in the (2,1,0,3)
    /// in/out transpose pair (the AFTER dump's %q_0_2..%q_0_4 chain).
    #[test]
    fn batched_conv_gets_the_transpose_pair() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let (input, filter, conv) = conv(
            &mut ctx,
            body,
            f16(vec![8, 128, 1, 1]),
            f16(vec![128, 128, 1, 1]),
            f16(vec![8, 128, 1, 1]),
        );
        ConvertBatchedLayerTo1NPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        assert_eq!(
            names,
            &[
                "Add",
                "Add",
                "Transpose",
                "Convolution",
                "Transpose",
                "return"
            ],
            "the conv is wrapped by the in/out transpose pair"
        );
        // the in transpose: (2,1,0,3), [8,128,1,1] -> [1,128,8,1]
        let in_t = ops[2];
        assert_eq!(
            ctx.get_attr(in_t, "order").and_then(|a| a.as_int_array()),
            Some(vec![2, 1, 0, 3].as_slice())
        );
        assert_eq!(
            ctx.value(ctx.op(in_t).results[0]).ty.shape.raw(),
            &[1, 128, 8, 1]
        );
        // the cloned conv reads the transposed input + the ORIGINAL
        // filter, result [1,128,8,1]
        let new_conv = ops[3];
        assert_eq!(
            ctx.value(ctx.op(new_conv).results[0]).ty.shape.raw(),
            &[1, 128, 8, 1]
        );
        assert_eq!(
            ctx.op(new_conv).operands,
            vec![ctx.op(in_t).results[0], ctx.op(filter).results[0]]
        );
        // the out transpose: same perm, back to [8,128,1,1], and the
        // return reads it
        let out_t = ops[4];
        assert_eq!(
            ctx.value(ctx.op(out_t).results[0]).ty.shape.raw(),
            &[8, 128, 1, 1]
        );
        let ret = ops[5];
        assert_eq!(ctx.op(ret).operands, vec![ctx.op(out_t).results[0]]);
        assert!(
            !ctx.ops[conv.0 as usize].block.is_some(),
            "the original conv is erased"
        );
        let _ = input;
    }

    /// The zdec2 qk form: [16,64,1,1] x [8,64,1,1] -> [16,8,1,1] — the
    /// output transpose lands at [16,8,1,1] from the [1,8,16,1] clone
    /// (the AFTER dump's %qk_0_11..%qk_0_13 chain).
    #[test]
    fn qk_conv_output_transpose_round_trips() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let (_input, _filter, _conv) = conv(
            &mut ctx,
            body,
            f16(vec![16, 64, 1, 1]),
            f16(vec![8, 64, 1, 1]),
            f16(vec![16, 8, 1, 1]),
        );
        ConvertBatchedLayerTo1NPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let new_conv = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "Convolution")
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(new_conv).results[0]).ty.shape.raw(),
            &[1, 8, 16, 1]
        );
        let out_t = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "Transpose")
            .collect::<Vec<_>>()[1];
        assert_eq!(
            ctx.value(ctx.op(out_t).results[0]).ty.shape.raw(),
            &[16, 8, 1, 1]
        );
    }

    /// N=1 convs are LEGAL (isLegalGeneric) — the mnist form, no-op.
    #[test]
    fn batch_one_conv_is_legal_noop() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        conv(
            &mut ctx,
            body,
            f16(vec![1, 128, 1, 1]),
            f16(vec![128, 128, 1, 1]),
            f16(vec![1, 128, 1, 1]),
        );
        let before: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        ConvertBatchedLayerTo1NPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let after: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(before, after);
    }

    /// N>1 eltwise with no free spatial dim takes the ShapeCast arm
    /// (:192-244): [8,128,2,2] adds -> shapecast to [1,1024,2,2], the
    /// cloned add, shapecast back.
    #[test]
    fn eltwise_no_free_dim_takes_shapecast_arm() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 128, 2, 2])],
                body,
            );
            let c = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 128, 2, 2])],
                body,
            );
            let av = b.ctx().op(a).results[0];
            let cv = b.ctx().op(c).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, cv],
                vec![f16(vec![8, 128, 2, 2])],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            let sv = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        ConvertBatchedLayerTo1NPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        assert_eq!(
            names,
            &[
                "Add",
                "Add",
                "ShapeCast",
                "ShapeCast",
                "Add",
                "ShapeCast",
                "return"
            ]
        );
        let in_sc = ops[2];
        assert_eq!(
            ctx.value(ctx.op(in_sc).results[0]).ty.shape.raw(),
            &[1, 1024, 2, 2]
        );
        let ret = ops[6];
        let ret_in = ctx.op(ret).operands[0];
        assert_eq!(ctx.value(ret_in).ty.shape.raw(), &[8, 128, 2, 2]);
    }

    /// The ImplicitLayerConverter arm (:664-681): an N=8 Sigmoid with no
    /// free dim gets the AffineReshape in/out wrap.
    #[test]
    fn sigmoid_gets_the_affine_reshape_wrap() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 128, 2, 2])],
                body,
            );
            let av = b.ctx().op(a).results[0];
            let sig = b.create(
                OpName::new("IE", "Sigmoid"),
                vec![av],
                vec![f16(vec![8, 128, 2, 2])],
                body,
            );
            let sv = b.ctx().op(sig).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        ConvertBatchedLayerTo1NPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        assert_eq!(
            names,
            &["Add", "AffineReshape", "Sigmoid", "AffineReshape", "return"]
        );
        let in_ar = ops[1];
        assert_eq!(
            ctx.value(ctx.op(in_ar).results[0]).ty.shape.raw(),
            &[1, 1024, 2, 2]
        );
    }
}
