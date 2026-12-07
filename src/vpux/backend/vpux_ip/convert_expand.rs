//! VPUIP.ConvertExpand — dialect/VPUIP/transforms/passes/
//! convert_expand.cpp, translated 1:1 (the stage28-mnist2 session).
//!
//! safeRunOnFunc (:373-436): every supported VPUIP.Expand is decomposed
//! into a SubView+Copy chain over a single SHARED 1-D zero constant per
//! element-type bucket:
//!
//! ```text
//!     input                input      const
//!       |                    \          /
//!     Expand         =>         ConcatView
//!       |                         |
//!                              alloc
//! ```
//!
//! - getZeroConstInfo/getZeroConstOps (:151-233, :235-346): a pre-walk
//!   buckets the Expands by element type (FP16/FP32/I8/U8/FP8E4M3FN/
//!   FP8E5M2) and emits ONE `const.Declare` of [maxSize] zeros per
//!   non-empty bucket at loc `global_expand_const` — maxSize is the
//!   largest out-in total-size difference.
//! - applyPadding (:126-172): the pad slice = SubView of the 1-D const
//!   (the full [0, totalSize) window at the pad's shape size) →
//!   GenericReshape onto the pad shape → PermuteCast onto the expanded
//!   buffer's dims order → Copy into the expanded buffer's SubView at
//!   the running offsets.
//! - the input copy: SubView of the expanded buffer at the running
//!   offsets + Copy(input → subView); the ConcatView over [pads_begin
//!   copy,] input copy [, pads_end copy] into the expanded buffer.
//! - shouldDeferToExpandDMA (:154-163): deferExpandToExpandDMA = false
//!   for the device compile (passes.hpp:226-231 cl::init(false);
//!   options_setup.hpp:249 sets true only for HostCompile) — every
//!   supported Expand decomposes here (the refdump ground truth: the
//!   mnist Expand becomes the ConcatView chain at this member).
//!
//! The corpus form: FP16 with all-zero pads_begin and one pads_end
//! axis (the EAC C-pad). The quantized buckets and the non-zero
//! pads_begin arm error LOUDLY (no corpus member; the reference's own
//! VPUX_THROW gates).

use crate::vpux::ir::{
    types::{DimsOrder, ElemType, MemoryKind, NdType, Shape},
    Attribute, InsertPos, IrContext, OpId, OpName, ValueId,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.ConvertExpand";

pub struct ConvertExpandPass;

/// getZeroConstOps (:235-346) — the FP16/FP32 buckets on this
/// substrate; the quantized/fp8 buckets have no corpus member and the
/// reference's own getExpandConstKind VPUX_THROW gates them.
fn zero_const_for(ctx: &mut IrContext, func: OpId, elem: ElemType) -> Result<OpId, PassError> {
    // collectExpandConstInfo (:244-295): the max out-in size difference
    // over the bucket's Expands (func-scoped — the reference walks the
    // func, not the module)
    let body = ctx.region(ctx.op(func).regions[0]).blocks[0];
    let mut max_size: i64 = 0;
    for &o in &ctx.walk_block(body) {
        if ctx.op(o).name != OpName::new("VPUIP", "Expand") {
            continue;
        }
        let in_ty = ctx.value_type(ctx.op(o).operands[0]).clone();
        if in_ty.elem_type != elem {
            continue;
        }
        let out_ty = ctx.value_type(ctx.op(o).results[0]).clone();
        let diff = out_ty.shape.total_size().unwrap() - in_ty.shape.total_size().unwrap();
        max_size = max_size.max(diff);
    }
    if max_size == 0 {
        return Err(PassError {
            pass: PASS,
            message: "Missing constant definition for ExpandOp type (convert_expand.cpp:398)"
                .into(),
        });
    }
    // declareBucketConst (:289-296): a 1-D [maxSize] zero const at loc
    // global_expand_const
    let ty = NdType::new(
        Shape::new(vec![max_size]),
        DimsOrder::from_num_dims(1),
        elem,
        MemoryKind::DDR,
    );
    let byte_len = (max_size as usize) * (elem.bit_width() as usize / 8);
    // the first op of the function body — getZeroConstOps builds at
    // the body front (:376-378 OpBuilder at func.getBody().front
    // ().front())
    let body = ctx.region(ctx.op(func).regions[0]).blocks[0];
    let Some(&first) = ctx.block(body).ops.first() else {
        return Err(PassError {
            pass: PASS,
            message: "the function body is empty — no Expand bucket can exist \
                      (convert_expand.cpp:376-378)"
                .into(),
        });
    };
    let decl = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        Some("global_expand_const".into()),
        InsertPos::Before(first),
    );
    ctx.set_attr(
        decl,
        "content",
        Attribute::Opaque(format!("Content({byte_len} bytes @ 0)")),
    );
    ctx.set_attr(
        decl,
        "content_bytes",
        Attribute::Bytes(vec![0u8; byte_len].into()),
    );
    Ok(decl)
}

impl Pass for ConvertExpandPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/convert_expand.cpp:373-436 (safeRunOnFunc) + :126-172 (applyPadding)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name == OpName::new("func", "func"))
            .collect();
        for func in funcs {
            if module.op(func).regions.is_empty() {
                continue;
            }
            // the element-type buckets with a member (the FP16 corpus
            // form; FP32 supported, the quantized buckets loud)
            let body = module.region(module.op(func).regions[0]).blocks[0];
            let body_ops = module.walk_block(body);
            let mut buckets: Vec<(ElemType, OpId)> = Vec::new();
            for elem in [ElemType::F16, ElemType::F32] {
                let has = body_ops.iter().any(|&o| {
                    module.op(o).name == OpName::new("VPUIP", "Expand")
                        && module.value_type(module.op(o).operands[0]).elem_type == elem
                });
                if has {
                    buckets.push((elem, zero_const_for(module, func, elem)?));
                }
            }
            // the unsupported-element gate (:391-397)
            for &o in &body_ops {
                if module.op(o).name == OpName::new("VPUIP", "Expand") {
                    let elem = module.value_type(module.op(o).operands[0]).elem_type;
                    if !matches!(elem, ElemType::F16 | ElemType::F32) {
                        return Err(PassError {
                            pass: PASS,
                            message: format!(
                                "ExpandOp element type unsupported: '{elem:?}' (expected FP16/FP32 \
                                 on this substrate — the quantized buckets are the reference's own \
                                 VPUX_THROW, convert_expand.cpp:391-397)"
                            ),
                        });
                    }
                }
            }
            let expands: Vec<OpId> = body_ops
                .into_iter()
                .filter(|&o| module.op(o).name == OpName::new("VPUIP", "Expand"))
                .collect();
            for op in expands {
                let input = module.op(op).operands[0];
                let in_ty = module.value_type(input).clone();
                let out_ty = module.value_type(module.op(op).results[0]).clone();
                let elem = in_ty.elem_type;
                let const_decl = *buckets
                    .iter()
                    .find(|(e, _)| *e == elem)
                    .map(|(_, d)| d)
                    .unwrap();
                let const_out = module.op(const_decl).results[0];
                let loc = module.op(op).loc.clone().unwrap_or_default();
                // memref::AllocOp of the output type (:399-400)
                let expanded_buffer = crate::vpux::ir::create_op_at(
                    module,
                    OpName::new("memref", "alloc"),
                    vec![],
                    vec![out_ty.clone()],
                    Some(loc.clone()),
                    InsertPos::Before(op),
                );
                let expanded_buffer = module.op(expanded_buffer).results[0];
                let pads_begin = module
                    .get_attr(op, "pads_begin")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                let pads_end = module
                    .get_attr(op, "pads_end")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                let in_shape = in_ty.shape.raw().to_vec();
                let mut sub_view_offsets = vec![0i64; in_shape.len()];
                let mut concat_inputs: Vec<ValueId> = Vec::new();
                // pads_begin arm (:412-420) — the corpus gate (all-zero
                // on every member; the nonzero arm is applyPadding at
                // the head offsets)
                if let Some(axis) = pads_begin.iter().position(|&p| p > 0) {
                    let pad_value = pads_begin[axis];
                    concat_inputs.push(apply_padding(
                        module,
                        op,
                        axis,
                        pad_value,
                        &sub_view_offsets,
                        &in_shape,
                        expanded_buffer,
                        const_out,
                        &elem,
                    )?);
                    sub_view_offsets[axis] += pad_value;
                }
                // the input copy (:423-427)
                let tensor_sub_view = create_sub_view(
                    module,
                    op,
                    &loc,
                    expanded_buffer,
                    &sub_view_offsets,
                    &in_shape,
                );
                let tensor_copy = crate::vpux::ir::create_op_at(
                    module,
                    OpName::new("VPUIP", "Copy"),
                    vec![input, tensor_sub_view],
                    vec![in_ty.clone()],
                    Some(loc.clone()),
                    InsertPos::Before(op),
                );
                concat_inputs.push(module.op(tensor_copy).results[0]);
                // getPadDim (:348-365): the first axis where the shapes
                // differ
                let out_shape = out_ty.shape.raw();
                let pad_axis = in_shape
                    .iter()
                    .zip(out_shape.iter())
                    .position(|(a, b)| a != b)
                    .ok_or_else(|| PassError {
                        pass: PASS,
                        message: format!(
                            "Expand inShape '{in_shape:?}' same with the outShape '{out_shape:?}' \
                             (convert_expand.cpp:357-359)"
                        ),
                    })?;
                sub_view_offsets[pad_axis] += in_shape[pad_axis];
                // pads_end arm (:433-441)
                if let Some(axis) = pads_end.iter().position(|&p| p > 0) {
                    let pad_value = pads_end[axis];
                    concat_inputs.push(apply_padding(
                        module,
                        op,
                        axis,
                        pad_value,
                        &sub_view_offsets,
                        &in_shape,
                        expanded_buffer,
                        const_out,
                        &elem,
                    )?);
                }
                // ConcatViewOp(concatInputs, expandedBuffer) (:443-444)
                let concat = crate::vpux::ir::create_op_at(
                    module,
                    OpName::new("VPUIP", "ConcatView"),
                    {
                        let mut ops = concat_inputs.clone();
                        ops.push(expanded_buffer);
                        ops
                    },
                    vec![out_ty.clone()],
                    Some(loc),
                    InsertPos::Before(op),
                );
                let old_result = module.op(op).results[0];
                let new_result = module.op(concat).results[0];
                module.replace_all_uses_with(old_result, new_result);
                module.erase_op(op);
            }
        }
        Ok(())
    }
}

/// applyPadding (:126-172) — the pad slice chain over the shared const.
#[allow(clippy::too_many_arguments)]
fn apply_padding(
    module: &mut IrContext,
    anchor: OpId,
    pad_axis: usize,
    pad_value: i64,
    in_sub_view_offsets: &[i64],
    in_shape: &[i64],
    expanded_buffer: ValueId,
    constant_buffer: ValueId,
    _elem: &ElemType,
) -> Result<ValueId, PassError> {
    let loc = module.op(anchor).loc.clone().unwrap_or_default();
    // Step 1 (:164-170): SubView of the 1-D const — the full
    // [0, totalSize) window at the pad slice's element count
    let mut sub_view_shape: Vec<i64> = in_shape.to_vec();
    sub_view_shape[pad_axis] = pad_value;
    let total: i64 = sub_view_shape.iter().product();
    let const_sv = crate::vpux::ir::create_op_at(
        module,
        OpName::new("VPUIP", "SubView"),
        vec![constant_buffer],
        vec![module.value_type(constant_buffer).clone()],
        Some(format!("{loc}.constant_subview_{pad_axis}_{pad_value}")),
        InsertPos::Before(anchor),
    );
    module.set_attr(const_sv, "static_offsets", Attribute::IntArray(vec![0]));
    module.set_attr(const_sv, "static_sizes", Attribute::IntArray(vec![total]));
    let const_sv_res = module.op(const_sv).results[0];
    // Step 2 (:172-180): GenericReshape onto the pad shape
    let reshaped_ty = NdType::new(
        Shape::new(sub_view_shape.clone()),
        DimsOrder::from_num_dims(sub_view_shape.len()),
        module.value_type(const_sv_res).elem_type,
        module.value_type(const_sv_res).mem_kind,
    );
    let reshape = crate::vpux::ir::create_op_at(
        module,
        OpName::new("VPUIP", "GenericReshape"),
        vec![const_sv_res],
        vec![reshaped_ty.clone()],
        Some(format!("{loc}.constant_reshape_{pad_axis}_{pad_value}")),
        InsertPos::Before(anchor),
    );
    let reshape_res = module.op(reshape).results[0];
    // Step 3 (:182-196): PermuteCast onto the expanded buffer's order
    let out_order = module.value_type(expanded_buffer).order;
    let mut layout_ty = reshaped_ty.clone();
    layout_ty.order = out_order;
    let permute = crate::vpux::ir::create_op_at(
        module,
        OpName::new("VPUIP", "PermuteCast"),
        vec![reshape_res],
        vec![layout_ty],
        Some(format!("{loc}.constant_permute_{pad_axis}_{pad_value}")),
        InsertPos::Before(anchor),
    );
    module.set_attr(
        permute,
        "dst_order",
        Attribute::Opaque(out_order.canonical_name().to_string()),
    );
    module.set_attr(
        permute,
        "mem_perm",
        Attribute::Opaque(format!("{:?}", reshaped_ty.order.to_permutation())),
    );
    let permute_res = module.op(permute).results[0];
    // Step 4 (:198-201): the expanded buffer's SubView at the running
    // offsets + the Copy into it
    let sub_view = create_sub_view(
        module,
        anchor,
        &format!("{loc}.expand_subview_{pad_axis}_{pad_value}"),
        expanded_buffer,
        in_sub_view_offsets,
        &sub_view_shape,
    );
    let copy = crate::vpux::ir::create_op_at(
        module,
        OpName::new("VPUIP", "Copy"),
        vec![permute_res, sub_view],
        vec![module.value_type(sub_view).clone()],
        Some(format!("{loc}.expand_copy_{pad_axis}_{pad_value}")),
        InsertPos::Before(anchor),
    );
    Ok(module.op(copy).results[0])
}

/// VPUIP::SubViewOp::create over a buffer — the result KEEPS the
/// source's strides (the sub-window does not re-densify; the same
/// inferReturnType judgment one_shot_bufferize's Slice arm records).
fn create_sub_view(
    module: &mut IrContext,
    anchor: OpId,
    loc: &str,
    buffer: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let src_ty = module.value_type(buffer).clone();
    let mut sub_ty = NdType::new(
        Shape::new(sizes.to_vec()),
        src_ty.order,
        src_ty.elem_type,
        src_ty.mem_kind,
    );
    // the window KEEPS the source's strides — get_strides computes the
    // compact form when the source carries none (the same judgment the
    // Slice arm records: a sub-window does not re-densify)
    sub_ty.strides = Some(src_ty.get_strides());
    let sv = crate::vpux::ir::create_op_at(
        module,
        OpName::new("VPUIP", "SubView"),
        vec![buffer],
        vec![sub_ty],
        Some(loc.to_string()),
        InsertPos::Before(anchor),
    );
    module.set_attr(sv, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    module.set_attr(sv, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    module.op(sv).results[0]
}
