//! VPUIP.OptimizeConvertDMAOp — dialect/VPUIP/transforms/passes/
//! optimize_convert_dma.cpp, translated (stage28-mnist2).
//!
//! `ConvertDMAViewLikeCopy` (:76-166): a single-use ConvertDMA whose
//! user chain is pure view ops (each single-use, one operand) ending
//! in a Copy — the Copy is fused INTO the ConvertDMA: the view chain
//! is re-created over the ConvertDMA's INPUT (BackInferUtils::
//! inferOutputType) and a new ConvertDMA(view-chain result → the
//! Copy's output buffer) replaces the Copy, the old views + the old
//! ConvertDMA erased (loc = appendLoc(convertLoc, "fused_dma")).
//!
//! THE MNIST-12 FORM (the input chain's last owner): after
//! ConcatViewWithCopy the head chain is
//! `ConvertDMA(PermuteCast(f32 DDR) → DDR alloc)` →
//! `Copy(ConvertDMA result → the CMX SubView of the conv input buffer)`
//! — an EMPTY view chain (the pattern's viewLikeOps is empty; the
//! gates at :126-151 are vacuous) — the fused product is
//! `ConvertDMA(PermuteCast → the CMX SubView)`, the reference's own
//! final form (the golden's first DMA task).
//!
//! THE LFM PREFILL FORM (the non-empty arm, LFM r21): the 46
//! ConvertDMAs split 36 empty + 10 [GenericReshape] chains — the
//! KV-cache conv bands
//! (`ConvertDMA(f32 [1,1,2048,3] DDR) → GenericReshape([1,2048,3,1])
//! → Copy(the concat buffer's SubView)`) — and the back-inference is
//! TRANSLATED: createNewViewLikeOps (:116-151) over the reference's
//! BackInferViewTypeOpInterface — GenericReshape FULL
//! (generic_reshape.cpp:75-105: inferReshapeOutputType's
//! element-type propagation (reshape_utils.cpp:245-260) + the
//! isSupportedGenericReshapeType validity gates (:18-56) + the
//! updateStridesForReshape repair arm (move_pure_view_op_before_copy's
//  reshaped_strides_type)); the other interface classes (SubView,
//! PermuteCast, ShapeCast, QuantizeCast, View, the distributed casts)
//! are LOUD — no chain on the wall-gated graphs carries them.
//!
//! `CopyConvertDMA` (:169-232, the Copy-rooted twin) is translated
//! (the corpus + LFM form).

use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.OptimizeConvertDMAOp";

/// `isCompactStride` (:59-61) = `StrideReqs::compact(rank).checkStrides`
/// (stride_reqs.cpp:258-313): every mem dim carries the Compact
/// requirement — the last stride equals the element size, each outer
/// equals the inner stride × the inner dim.
fn is_compact_stride(ty: &crate::vpux::ir::NdType) -> bool {
    let mem_shape = ty.mem_shape();
    let mem_strides = ty.get_mem_strides();
    if mem_shape.is_empty() {
        return true;
    }
    let elem_bits = ty.elem_type.bit_width() as i64;
    for ind in 0..mem_shape.len() {
        if ind == mem_shape.len() - 1 {
            // (:302-306 the Compact req's last-dim equality; the
            // :269-271 base check is subsumed)
            if mem_strides[ind] != elem_bits {
                return false;
            }
        } else {
            let prev = ind + 1;
            // (:308-312 the Compact req's chain equality)
            if mem_strides[ind] != mem_strides[prev] * mem_shape[prev] {
                return false;
            }
        }
    }
    true
}

/// `getStridesMemDims` (strides_utils.cpp:12-30): the mem dims whose
/// stride breaks the compact chain, highest-index first.
fn get_strides_mem_dims(ty: &crate::vpux::ir::NdType) -> Vec<usize> {
    let elem_bits = ty.elem_type.bit_width() as i64;
    let mem_shape = ty.mem_shape();
    let mem_strides = ty.get_mem_strides();
    let mut dims = Vec::new();
    for ind in (0..mem_shape.len()).rev() {
        if ind == mem_shape.len() - 1 {
            if mem_strides[ind] != elem_bits {
                dims.push(ind);
            }
        } else {
            let prev = ind + 1;
            if mem_strides[ind] != mem_strides[prev] * mem_shape[prev] {
                dims.push(ind);
            }
        }
    }
    dims
}

/// `isInAndOutStridesCompatible` (reshape_utils.cpp:180-236): the
/// left-memory-products around the strided dims must match — the
/// reshape preserves the same left/right memory products around every
/// stride dim (the size-1-product entries are dropped).
fn is_in_and_out_strides_compatible(
    in_ty: &crate::vpux::ir::NdType,
    out_ty: &crate::vpux::ir::NdType,
) -> bool {
    type ProductStride = (i64, i64);
    let get_left_products = |mem_shape: &[i64],
                             mem_strides: &[i64],
                             strides_mem_dims: &[usize]|
     -> Vec<ProductStride> {
        let mut left_products: Vec<ProductStride> = Vec::new();
        if strides_mem_dims.is_empty() {
            return left_products;
        }
        let mut left_product = 1i64;
        let mut cnt = 0usize;
        for i in 0..mem_shape.len() {
            left_product *= mem_shape[i];
            if cnt < strides_mem_dims.len() && strides_mem_dims.contains(&i) {
                left_products.push((left_product, mem_strides[i]));
                left_product = 1;
                cnt += 1;
                continue;
            }
            if cnt == strides_mem_dims.len() {
                break;
            }
        }
        left_products
    };
    let mut left_in = get_left_products(
        &in_ty.mem_shape(),
        &in_ty.get_mem_strides(),
        &get_strides_mem_dims(in_ty),
    );
    let mut left_out = get_left_products(
        &out_ty.mem_shape(),
        &out_ty.get_mem_strides(),
        &get_strides_mem_dims(out_ty),
    );
    // (:226-233) remove the product == 1 entries
    left_in.retain(|&(p, _)| p != 1);
    left_out.retain(|&(p, _)| p != 1);
    left_in == left_out
}

/// `isSupportedElemTypeQuantization` (quantization.cpp:150-178): a
/// non-per-axis element type is always supported; a per-axis one needs
/// the quantized axis in range and the scale count equal to the axis
/// dim size.
fn is_supported_elem_type_quantization(
    quant: &Option<std::rc::Rc<crate::vpux::ir::types::QuantizedType>>,
    other_shape: &[i64],
) -> bool {
    let Some(q) = quant else {
        return true;
    };
    let crate::vpux::ir::types::QuantizedType::UniformPerAxis {
        scales,
        quantized_dim,
        ..
    } = q.as_ref()
    else {
        return true;
    };
    let rank = other_shape.len() as i32;
    if *quantized_dim < 0 || *quantized_dim >= rank {
        return false;
    }
    let dim_size = other_shape[*quantized_dim as usize];
    if dim_size >= 0 && dim_size as usize != scales.len() {
        return false;
    }
    true
}

/// `inferReshapeElementType` (reshape_utils.cpp:245-260): propagate
/// the element type across a shape-only view. The reference's mlir
/// element type carries its quant decoration inline; the substrate's
/// (elem_type, quant) pair is the same carrier.
fn infer_reshape_elem_type(
    new_known: &crate::vpux::ir::NdType,
    orig_known: &crate::vpux::ir::NdType,
    orig_other: &crate::vpux::ir::NdType,
) -> Option<(
    crate::vpux::ir::types::ElemType,
    Option<std::rc::Rc<crate::vpux::ir::types::QuantizedType>>,
)> {
    let inferred = if orig_known.elem_type == new_known.elem_type
        && orig_known.quant == new_known.quant
    {
        (orig_other.elem_type, orig_other.quant.clone())
    } else if orig_known.elem_type != orig_other.elem_type || orig_known.quant != orig_other.quant {
        // "if the caller changes the known-side element type" with a
        // differing original pair — no generic rule to reconstruct
        return None;
    } else {
        (new_known.elem_type, new_known.quant.clone())
    };
    if !is_supported_elem_type_quantization(&inferred.1, &orig_other.shape.raw().to_vec()) {
        return None;
    }
    Some(inferred)
}

/// `inferReshapeOutputType` (reshape_utils.cpp:263-303), the
/// non-distributed arm: `newInputNDType.changeShapeElemType(outShape,
/// outElemType).changeDimsOrder(origOutputNDType.getDimsOrder())` —
/// the shape/elem-type/order change keeps the input's mem space and
/// takes COMPACT strides (MemRefNDTypeInterface::changeShapeElemType,
/// type_interfaces.cpp:771-790: getMemRefType over StridesRef()).
fn infer_reshape_output_type(
    new_input: &crate::vpux::ir::NdType,
    orig_input: &crate::vpux::ir::NdType,
    orig_output: &crate::vpux::ir::NdType,
) -> Option<crate::vpux::ir::NdType> {
    let (elem, quant) = infer_reshape_elem_type(new_input, orig_input, orig_output)?;
    let mut ty = new_input.clone();
    ty.shape = orig_output.shape.clone();
    ty.elem_type = elem;
    ty.quant = quant;
    ty.order = orig_output.order;
    ty.order_explicit = orig_output.order_explicit;
    ty.strides = None;
    Some(ty)
}

/// `isSupportedGenericReshapeType` (generic_reshape.cpp:18-56): the
/// ND-type pair validity — non-distributed (no DistributedBufferType
/// on this substrate, the gate is vacuous), no unbounded dynamic
/// shape (the substrate's types are static; a negative dim declines),
/// equal element counts, and the strides compatibility.
fn is_supported_generic_reshape_type(
    in_ty: &crate::vpux::ir::NdType,
    out_ty: &crate::vpux::ir::NdType,
) -> bool {
    if in_ty.shape.raw().iter().any(|&d| d < 0) || out_ty.shape.raw().iter().any(|&d| d < 0) {
        return false;
    }
    if in_ty.num_elements() != out_ty.num_elements() {
        return false;
    }
    is_in_and_out_strides_compatible(in_ty, out_ty)
}

/// `VPUIP::GenericReshapeOp::inferOutputTypeFromInput`
/// (generic_reshape.cpp:75-105): the reshape back-inference — the
/// output type by element-type propagation, the validity gates, and
/// the stride-repair arm when the propagated type breaks the strides.
fn infer_generic_reshape_output(
    orig_input: &crate::vpux::ir::NdType,
    orig_output: &crate::vpux::ir::NdType,
    new_input: &crate::vpux::ir::NdType,
) -> Option<crate::vpux::ir::NdType> {
    let out_ty = infer_reshape_output_type(new_input, orig_input, orig_output)?;
    if is_supported_generic_reshape_type(new_input, &out_ty) {
        return Some(out_ty);
    }
    // (:96-105) the stride-repair arm — updateStridesForReshape over
    // the propagated type (move_pure_view_op_before_copy's
    // reshaped_strides_type, the 1:1 translation)
    let repaired =
        crate::vpux::backend::vpux_ip::move_pure_view_op_before_copy::reshaped_strides_type(
            new_input, &out_ty,
        )
        .ok()?;
    if is_supported_generic_reshape_type(new_input, &repaired) {
        Some(repaired)
    } else {
        None
    }
}

/// `BackInferUtils::inferOutputType` (back_infer_utils.cpp:74-81):
/// the per-class `BackInferViewTypeOpInterface` dispatch
/// (`inferOutputTypeFromInput`). GenericReshape is translated (the
/// LFM chain class); the other interface classes are loud — no chain
/// on the wall-gated graphs carries them.
fn back_infer_output_type(
    ctx: &IrContext,
    view_op: OpId,
    new_input_type: &crate::vpux::ir::NdType,
) -> Result<Option<crate::vpux::ir::NdType>, PassError> {
    let n = ctx.op(view_op).name.clone();
    if n.dialect == "VPUIP" && n.op == "GenericReshape" {
        let orig_input = ctx.value_type(ctx.op(view_op).operands[0]);
        let orig_output = ctx.value_type(ctx.op(view_op).results[0]);
        return Ok(infer_generic_reshape_output(
            orig_input,
            orig_output,
            new_input_type,
        ));
    }
    Err(PassError {
        pass: PASS,
        message: format!(
            "{PASS}: the {} back-inference (BackInferUtils::inferOutputType over \
             {}.{}, back_infer_utils.cpp:74-81) has no member on the wall-gated \
             graphs' view chains",
            n.op, n.dialect, n.op
        ),
    })
}

/// `createNewViewLikeOps` (optimize_convert_dma.cpp:116-151): the view
/// chain re-created over the ConvertDMA's INPUT — first the OUTPUT
/// TYPES by back-inference down the chain, then the CLONES (the op
/// class + attrs kept, the operand mapped to the running input, the
/// result type overridden to the back-inferred one). The clones land
/// at the rewriter's saved insertion point (after the user Copy,
/// :152) in chain order.
fn create_new_view_like_ops(
    ctx: &mut IrContext,
    view_like_ops: &[OpId],
    new_input: crate::vpux::ir::ValueId,
    insert_after: OpId,
) -> Result<Option<crate::vpux::ir::ValueId>, PassError> {
    // (:118-132) the type computation down the chain
    let mut new_input_type = ctx.value(new_input).ty.clone();
    let mut new_output_types = Vec::with_capacity(view_like_ops.len());
    for &v in view_like_ops {
        let Some(out_ty) = back_infer_output_type(ctx, v, &new_input_type)? else {
            return Ok(None);
        };
        new_output_types.push(out_ty.clone());
        new_input_type = out_ty;
    }
    // (:134-149) the clones: mapper.map(viewLikeOp->getOperands(),
    // {newInput}) + rewriter.clone + the result type override
    let mut cur_input = new_input;
    let mut insert_after = insert_after;
    for (&v, out_ty) in view_like_ops.iter().zip(new_output_types) {
        let od = ctx.op(v);
        let name = od.name.clone();
        let loc = od.loc.clone();
        let attrs: Vec<(String, crate::vpux::ir::Attribute)> = od
            .attrs
            .iter()
            .map(|(k, a)| (k.clone(), a.clone()))
            .collect();
        let new_op = crate::vpux::ir::create_op_at(
            ctx,
            name,
            vec![cur_input],
            vec![out_ty],
            loc,
            crate::vpux::ir::InsertPos::After(insert_after),
        );
        for (k, a) in attrs {
            ctx.set_attr(new_op, &k, a);
        }
        cur_input = ctx.op(new_op).results[0];
        insert_after = new_op;
    }
    Ok(Some(cur_input))
}

pub struct OptimizeConvertDMAOpPass;

impl Pass for OptimizeConvertDMAOpPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_convert_dma.cpp:76-166 (ConvertDMAViewLikeCopy) + :169-232 (CopyConvertDMA) + :236-467 (ConvertDMASubViewCopy, the declined-by-structure arm)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        loop {
            // the three registered patterns (:485-487) applied to a
            // shared fixpoint — ViewLikeCopy first (the walk order the
            // greedy driver seeds), then the Copy-rooted twin
            if let Some((convert, view_chain, user_copy)) = self.find_view_like_copy(ctx)? {
                self.apply_view_like_copy(ctx, convert, &view_chain, user_copy)?;
                continue;
            }
            if let Some(copy) = self.find_copy_convert_dma(ctx) {
                self.apply_copy_convert_dma(ctx, copy);
                continue;
            }
            break;
        }
        Ok(())
    }
}

impl OptimizeConvertDMAOpPass {
    /// ConvertDMAViewLikeCopy's match (:101-151): a single-use
    /// ConvertDMA whose user chain is pure view ops ending in a Copy.
    /// Returns (the ConvertDMA, the view chain, the user Copy).
    fn find_view_like_copy(
        &self,
        ctx: &IrContext,
    ) -> Result<Option<(OpId, Vec<OpId>, OpId)>, PassError> {
        for &o in &ctx.walk_block(ctx.module_block()) {
            if ctx.op(o).name != OpName::new("VPUIP", "ConvertDMA") {
                continue;
            }
            // :101-103 — the ConvertDMA has ONE use
            if ctx.users(ctx.op(o).results[0]).len() != 1 {
                continue;
            }
            // the user-chain walk (:105-110): pure view ops while
            // single-use one-operand
            let user = ctx.users(ctx.op(o).results[0])[0];
            let mut cur = user;
            let mut view_chain = Vec::new();
            loop {
                let n = &ctx.op(cur).name;
                let pure_view = n.dialect == "VPUIP"
                    && matches!(
                        n.op.as_str(),
                        "SubView" | "PermuteCast" | "GenericReshape" | "ShapeCast" | "QuantizeCast"
                    );
                if !pure_view
                    || ctx.users(ctx.op(cur).results[0]).len() != 1
                    || ctx.op(cur).operands.len() != 1
                {
                    break;
                }
                view_chain.push(cur);
                cur = ctx.users(ctx.op(cur).results[0])[0];
            }
            // :111-114 — the chain end must be a Copy
            if ctx.op(cur).name != OpName::new("VPUIP", "Copy") {
                continue;
            }
            // (:126-151) the non-empty-chain gates
            if !view_chain.is_empty() {
                // :127-129 — the user Copy must be single-use
                if ctx.users(ctx.op(cur).results[0]).len() != 1 {
                    continue;
                }
                // :131-135 — hasDistributedOperand declines; no
                // DistributedBufferType exists on this single-cluster
                // substrate (vacuously false, the recorded judgment)
                // :137-141 — "ConvertDMA input is strided" declines
                let input_ty = ctx.value_type(ctx.op(o).operands[0]);
                if !is_compact_stride(input_ty) {
                    continue;
                }
                // :142-148 — a ReinterpretCast in the chain declines
                // (E#179283): no Core.ReinterpretCast op exists on
                // this substrate — the chain walk's pure-view list
                // cannot match one (the recorded judgment)
            }
            return Ok(Some((o, view_chain, cur)));
        }
        Ok(None)
    }

    /// ConvertDMAViewLikeCopy's rewrite (:152-166).
    fn apply_view_like_copy(
        &self,
        ctx: &mut IrContext,
        convert: OpId,
        view_chain: &[OpId],
        user_copy: OpId,
    ) -> Result<(), PassError> {
        let convert_input = ctx.op(convert).operands[0];
        let old_out_buff = ctx.op(convert).operands[1];
        let output_buffer = ctx.op(user_copy).operands[1];
        let loc = ctx.op(convert).loc.clone().unwrap_or_default();
        // (:152-155) the view chain re-created over the ConvertDMA's
        // INPUT — the back-inference clone; a failed inference is the
        // pattern's own decline (mlir::failed → no rewrite)
        let new_input = match create_new_view_like_ops(ctx, view_chain, convert_input, user_copy)? {
            Some(v) => v,
            None => return Ok(()),
        };
        // ConvertDMAOp::create(input, outputBuff) at
        // appendLoc(convertLoc, "fused_dma") (:155-157)
        let new_convert = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "ConvertDMA"),
            vec![new_input, output_buffer],
            vec![ctx.value(output_buffer).ty.clone()],
            Some(format!("{loc}.fused_dma")),
            crate::vpux::ir::InsertPos::After(user_copy),
        );
        // replaceOp(userCopyOp, newConvertOp.getOutput()) (:158)
        let user_result = ctx.op(user_copy).results[0];
        let new_result = ctx.op(new_convert).results[0];
        ctx.replace_all_uses_with(user_result, new_result);
        ctx.erase_op(user_copy);
        // :160-163 — the view chain erased in reverse
        for &v in view_chain.iter().rev() {
            ctx.erase_op(v);
        }
        // :165 — the old ConvertDMA
        ctx.erase_op(convert);
        // the old ConvertDMA's DDR output alloc dies when use-free
        // (the greedy driver's dead-code elimination — same end
        // state)
        if let Some(alloc) = ctx.defining_op(old_out_buff) {
            if ctx.op(alloc).name == OpName::new("memref", "alloc")
                && ctx
                    .op(alloc)
                    .results
                    .iter()
                    .all(|&r| ctx.users(r).is_empty())
            {
                ctx.erase_op(alloc);
            }
        }
        Ok(())
    }

    /// CopyConvertDMA's match (:185-227): a single-result single-use
    /// Copy whose ONLY user is a ConvertDMA (no view chain — the user
    /// IS the ConvertDMA, getConvertDMAOp's direct dyn_cast :30-35).
    fn find_copy_convert_dma(&self, ctx: &IrContext) -> Option<OpId> {
        for &o in &ctx.walk_block(ctx.module_block()) {
            if ctx.op(o).name != OpName::new("VPUIP", "Copy") {
                continue;
            }
            // :194-197 — one result
            if ctx.op(o).results.len() != 1 {
                continue;
            }
            // :199-202 — hasOneUse
            if ctx.users(ctx.op(o).results[0]).len() != 1 {
                continue;
            }
            // :204-205 — the single user
            let copy_output = ctx.users(ctx.op(o).results[0])[0];
            // :208-212 — the user must BE the ConvertDMA
            if ctx.op(copy_output).name != OpName::new("VPUIP", "ConvertDMA") {
                continue;
            }
            // (the distributed-compat gate :214-226 — no distributed
            // buffers on this substrate, the arm cannot fire)
            return Some(o);
        }
        None
    }

    /// CopyConvertDMA's rewrite (:229-233): the ConvertDMA re-reads
    /// the Copy's INPUT directly; the old ConvertDMA is replaced; the
    /// Copy dies when use-free.
    fn apply_copy_convert_dma(&self, ctx: &mut IrContext, copy: OpId) {
        let copy_output = ctx.users(ctx.op(copy).results[0])[0];
        let new_convert_input = ctx.op(copy).operands[0];
        let output_buff = ctx.op(copy_output).operands[1];
        // replaceOpWithNewOp keeps the REPLACED op's loc (no appendLoc
        // in CopyConvertDMA — unlike ViewLikeCopy's .fused_dma)
        let loc = ctx.op(copy_output).loc.clone();
        // replaceOpWithNewConvertDMAOp(rewriter, input, outputBuff,
        // convertDMAOp) — inserted AFTER the old ConvertDMA
        // (:228-231, rewriter.setInsertionPointAfter)
        let new_convert = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "ConvertDMA"),
            vec![new_convert_input, output_buff],
            vec![ctx.value(output_buff).ty.clone()],
            loc,
            crate::vpux::ir::InsertPos::After(copy_output),
        );
        let old_result = ctx.op(copy_output).results[0];
        let new_result = ctx.op(new_convert).results[0];
        ctx.replace_all_uses_with(old_result, new_result);
        ctx.erase_op(copy_output);
        // if (copyOp->use_empty()) eraseOp (:231-233)
        if ctx
            .op(copy)
            .results
            .iter()
            .all(|&r| ctx.users(r).is_empty())
        {
            let old_out_buff = ctx.op(copy).operands[1];
            ctx.erase_op(copy);
            // the Copy's output alloc dies when use-free (the greedy
            // driver's dead-code elimination — same end state)
            if let Some(alloc) = ctx.defining_op(old_out_buff) {
                if ctx.op(alloc).name == OpName::new("memref", "alloc")
                    && ctx
                        .op(alloc)
                        .results
                        .iter()
                        .all(|&r| ctx.users(r).is_empty())
                {
                    ctx.erase_op(alloc);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{InsertPos, MemoryKind, OpName};
    use crate::vpux::passes::PassContext;

    fn mk(shape: &[i64], mem: MemoryKind) -> NdType {
        NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(shape.to_vec()),
            order: DimsOrder::from_num_dims(shape.len()),
            elem_type: ElemType::F16,
            mem_kind: mem,
            strides: None,
            quant: None,
        }
    }

    fn alloc(ctx: &mut IrContext, ty: NdType) -> OpId {
        let blk = ctx.module_block();
        crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ty],
            None,
            InsertPos::BlockEnd(blk),
        )
    }

    #[test]
    fn is_a_named_pass() {
        assert_eq!(OptimizeConvertDMAOpPass.name(), PASS);
    }

    /// CopyConvertDMA (:169-232): a single-use Copy whose only user is
    /// a ConvertDMA fuses into ConvertDMA(copy.input → convert.output)
    /// — the LLM's second -112 Copy class (the (j.41) +112 exec
    /// divergence owner).
    #[test]
    fn copy_convert_dma_fuses() {
        let mut ctx = IrContext::default();
        let a = alloc(&mut ctx, mk(&[4, 8], MemoryKind::DDR));
        let b = alloc(&mut ctx, mk(&[4, 8], MemoryKind::DDR));
        let c = alloc(&mut ctx, mk(&[4, 8], MemoryKind::CMX_NN));
        let (ar, br, cr) = (
            ctx.op(a).results[0],
            ctx.op(b).results[0],
            ctx.op(c).results[0],
        );
        let blk = ctx.module_block();
        let copy = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ar, br],
            vec![mk(&[4, 8], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let blk = ctx.module_block();
        let copy_res = ctx.op(copy).results[0];
        let convert = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ConvertDMA"),
            vec![copy_res, cr],
            vec![mk(&[4, 8], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let mut pass = OptimizeConvertDMAOpPass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        let mut copies = 0;
        let mut converts = 0;
        for &o in &ctx.walk_block(ctx.module_block()) {
            let n = &ctx.op(o).name;
            if *n == OpName::new("VPUIP", "Copy") {
                copies += 1;
            }
            if *n == OpName::new("VPUIP", "ConvertDMA") {
                converts += 1;
                // the fused product reads the Copy's INPUT and the
                // ConvertDMA's output buffer
                assert_eq!(ctx.op(o).operands[0], ar);
                assert_eq!(ctx.op(o).operands[1], cr);
            }
        }
        assert_eq!(copies, 0, "the Copy is erased");
        assert_eq!(converts, 1, "one fused ConvertDMA remains");
        assert!(
            ctx.op(convert).block.is_none(),
            "the old ConvertDMA is erased"
        );
    }

    /// The decline: a Copy whose single user is NOT a ConvertDMA
    /// stays untouched.
    #[test]
    fn copy_convert_dma_declines_non_convert_user() {
        let mut ctx = IrContext::default();
        let a = alloc(&mut ctx, mk(&[4, 8], MemoryKind::DDR));
        let b = alloc(&mut ctx, mk(&[4, 8], MemoryKind::CMX_NN));
        let (ar, br) = (ctx.op(a).results[0], ctx.op(b).results[0]);
        let blk = ctx.module_block();
        let copy = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ar, br],
            vec![mk(&[4, 8], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let blk = ctx.module_block();
        let copy_res = ctx.op(copy).results[0];
        let _user = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "NNDMA"),
            vec![copy_res, br],
            vec![mk(&[4, 8], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let mut pass = OptimizeConvertDMAOpPass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        let copies = ctx
            .walk_block(ctx.module_block())
            .iter()
            .filter(|&&o| ctx.op(o).name == OpName::new("VPUIP", "Copy"))
            .count();
        assert_eq!(copies, 1, "the Copy is untouched");
    }

    /// The LFM prefill form (the non-empty view chain): ConvertDMA →
    /// GenericReshape → Copy — the KV-cache conv band's
    /// f16-conversion chain. The back-inference re-creates the
    /// GenericReshape over the ConvertDMA's F32 INPUT (the elem type
    /// propagates), and the new ConvertDMA reads the reshaped F32
    /// source and writes the Copy's output buffer directly
    /// (optimize_convert_dma.cpp:116-166).
    #[test]
    fn view_like_copy_back_infers_the_non_empty_chain() {
        let f32_ty = |shape: &[i64], mem: MemoryKind| {
            let mut t = mk(shape, mem);
            t.elem_type = ElemType::F32;
            t
        };
        let mut ctx = IrContext::default();
        let blk = ctx.module_block();
        // the F32 source (the .target reshape's result class)
        let src = alloc(&mut ctx, f32_ty(&[1, 1, 2048, 3], MemoryKind::DDR));
        let src_res = ctx.op(src).results[0];
        // the old ConvertDMA's F16 scratch + the Copy's output buffer
        let old_out = alloc(&mut ctx, mk(&[1, 1, 2048, 3], MemoryKind::DDR));
        let old_out_res = ctx.op(old_out).results[0];
        let window = alloc(&mut ctx, mk(&[1, 2048, 3, 1], MemoryKind::DDR));
        let window_res = ctx.op(window).results[0];
        let convert = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ConvertDMA"),
            vec![src_res, old_out_res],
            vec![mk(&[1, 1, 2048, 3], MemoryKind::DDR)],
            Some("cache_params.past.conv.0.converted_to_f16".into()),
            InsertPos::BlockEnd(blk),
        );
        let convert_res = ctx.op(convert).results[0];
        // the view chain: ONE GenericReshape (the .reshape_in_0 form)
        let gr = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "GenericReshape"),
            vec![convert_res],
            vec![mk(&[1, 2048, 3, 1], MemoryKind::DDR)],
            Some("cache.reshape".into()),
            InsertPos::BlockEnd(blk),
        );
        let gr_res = ctx.op(gr).results[0];
        let copy = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![gr_res, window_res],
            vec![mk(&[1, 2048, 3, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(blk),
        );
        let copy_res = ctx.op(copy).results[0];
        crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![copy_res],
            vec![],
            None,
            InsertPos::BlockEnd(blk),
        );

        let mut pass = OptimizeConvertDMAOpPass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");

        let mut converts = 0;
        let mut reshapes = 0;
        let mut copies = 0;
        for &o in &ctx.walk_block(ctx.module_block()) {
            let n = ctx.op(o).name.clone();
            if n == OpName::new("VPUIP", "ConvertDMA") {
                converts += 1;
                // the new ConvertDMA reads the back-inferred reshape's
                // F32 product and the Copy's output buffer
                let in_v = ctx.op(o).operands[0];
                let in_ty = ctx.value(in_v).ty.clone();
                assert_eq!(in_ty.shape.raw(), vec![1, 2048, 3, 1]);
                assert_eq!(in_ty.elem_type, ElemType::F32);
                assert_eq!(ctx.op(o).operands[1], window_res);
                // the loc = appendLoc(convertLoc, "fused_dma") (:155-157)
                assert_eq!(
                    ctx.op(o).loc.as_deref(),
                    Some("cache_params.past.conv.0.converted_to_f16.fused_dma")
                );
                // the return reads the new ConvertDMA's result
                let ret = ctx
                    .walk_block(ctx.module_block())
                    .iter()
                    .copied()
                    .find(|&x| ctx.op(x).name == OpName::new("func", "return"))
                    .unwrap();
                assert_eq!(ctx.op(ret).operands[0], ctx.op(o).results[0]);
            }
            if n == OpName::new("VPUIP", "GenericReshape") {
                reshapes += 1;
                // the clone: the same reshape over the F32 source
                assert_eq!(ctx.op(o).operands[0], src_res);
                let out_ty = ctx.value(ctx.op(o).results[0]).ty.clone();
                assert_eq!(out_ty.shape.raw(), vec![1, 2048, 3, 1]);
                assert_eq!(out_ty.elem_type, ElemType::F32);
                assert_eq!(ctx.op(o).loc.as_deref(), Some("cache.reshape"));
            }
            if n == OpName::new("VPUIP", "Copy") {
                copies += 1;
            }
        }
        assert_eq!(converts, 1, "one fused ConvertDMA");
        assert_eq!(reshapes, 1, "the back-inferred reshape");
        assert_eq!(copies, 0, "the user Copy is fused away");
        // the old ConvertDMA's scratch died use-free
        let old_out_live = ctx.walk_block(ctx.module_block()).contains(&old_out);
        assert!(!old_out_live, "the old scratch alloc is swept");
    }
}
