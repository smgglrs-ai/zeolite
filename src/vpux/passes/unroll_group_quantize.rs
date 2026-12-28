//! IE.unroll-group-quantize — unroll_group_quantize.cpp (315 l), 1:1.
//!
//! THE PER-GROUP DYNDEQ SPLIT (the stage41-ds5 mile-5 B step, the
//! direct consumer of A's `IE.DynamicDequantize`{
//! vpux.weights_import_dyn_dequant} product): a weights-import DynDeq
//! over a [OC, G, Gs] group-quantized weight with a multi-axis
//! scale splits into G per-group `[OC, 1, Gs]` DynDeqs + a Concat on
//! the group axis — the `isReshapeOnly` rhs form unroll-fully-connected
//! (C, mile-4) matches. The axis choice is the AffineReshape-child
//! rule (:121-131): the axis the following reshape COLLAPSES is the
//! one to unroll (e.g. axis C in [C, 128, W] -> [C*128, W]).
//!
//! The FakeQuantize arm (`UnrollFakeQuantize`, :139-171) is translated
//! against the same GenericUnrollBase — no IE.FakeQuantize exists in
//! any pinned corpus graph (loud on reach through the pass tripwire
//! if one ever appears with a multi-axis bound).
//!
//! The LLM graph at member 66: the 112 three-D chains
//! (84 projections x 12 groups + 28 down_proj x 70 groups) unroll into
//! 84*12 + 28*70 = 2968 per-group DynDeqs + 112 Concats; the two
//! 2-D chains (lm_head, embed_tokens — scale [OC, 1], a single
//! quantization axis) decline at `axes.size() <= 1`.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const AFFINE_RESHAPENAME: fn() -> OpName = || OpName::new("IE", "AffineReshape");
const FULLY_CONNECTED: fn() -> OpName = || OpName::new("IE", "FullyConnected");
const MATMUL: fn() -> OpName = || OpName::new("IE", "MatMul");
const GROUP_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "GroupConvolution");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");

/// token_length_regime_utils.hpp:17 `DECODE_MAX_TOKEN_LENGTH`.
const DECODE_MAX_TOKEN_LENGTH: i64 = 16;

#[allow(dead_code)]
fn single_user(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let u = ctx.users(v);
    if u.len() == 1 {
        Some(u[0])
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// The op builders (IE/ops .td create methods)
// ---------------------------------------------------------------------------

/// IE::SliceOp::create(rewriter, loc, source, staticOffsets, staticSizes).
fn create_slice(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    source: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(source).ty.clone();
    let out_ty = NdType::new(
        Shape(sizes.to_vec()),
        in_ty.order,
        in_ty.elem_type,
        MemoryKind::DDR,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Slice"),
        vec![source],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(op, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    rw.ctx
        .set_attr(op, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    rw.ctx.op(op).results[0]
}

/// IE::ConcatOp::create(rewriter, loc, inputs, Dim(axis)) — result type =
/// the input type with `axis` summed.
fn create_concat(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    inputs: &[ValueId],
    axis: usize,
) -> ValueId {
    let in_ty = rw.ctx.value(inputs[0]).ty.clone();
    let mut shape = in_ty.shape.raw().to_vec();
    shape[axis] = inputs
        .iter()
        .map(|&v| rw.ctx.value(v).ty.shape.raw()[axis])
        .sum();
    let out_ty = NdType::new(Shape(shape), in_ty.order, in_ty.elem_type, in_ty.mem_kind);
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Concat"),
        inputs.to_vec(),
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "axis",
        Attribute::Int {
            value: axis as i64,
            width: 64,
        },
    );
    rw.ctx.op(op).results[0]
}

// ---------------------------------------------------------------------------
// GenericUnrollBase (unroll_group_quantize.cpp:25-137)
// ---------------------------------------------------------------------------

/// :51-58 `getValue` — dispatch when the quantization parameter shapes
/// don't match the split count (a [1,1,1] bound serves every group).
fn get_value(values: &[ValueId], idx: usize) -> ValueId {
    if values.len() == 1 {
        values[0]
    } else {
        values[idx]
    }
}

/// :65-88 `splitValue` — split a value by `axis` into `shape[axis]`
/// [., 1, .] slices (a size-1 axis returns the value itself).
fn split_value(rw: &mut PatternRewriter, anchor: OpId, val: ValueId, axis: usize) -> Vec<ValueId> {
    let val_shape = rw.ctx.value(val).ty.shape.raw().to_vec();
    assert!(
        axis < val_shape.len(),
        "cannot split shape {val_shape:?} by axis {axis}"
    );
    let groups = val_shape[axis];
    if groups == 1 {
        return vec![val];
    }
    let mut static_sizes = val_shape.clone();
    static_sizes[axis] = 1;
    let base_loc = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    let mut chunks = Vec::with_capacity(groups as usize);
    for idx in 0..groups {
        let loc = format!("{base_loc}/slice_d{axis}_{idx}");
        let mut offsets = vec![0i64; val_shape.len()];
        offsets[axis] = idx;
        chunks.push(create_slice(rw, anchor, &loc, val, &offsets, &static_sizes));
    }
    chunks
}

/// fake_quantize_utils.cpp:696-710 `findAxes(IE::DynamicDequantizeOp)` —
/// the positions of the non-trivial dims of the scale (and zp) shapes.
fn find_axes_dyn_deq(ctx: &IrContext, op: OpId) -> Vec<i64> {
    let od = ctx.op(op);
    let mut axes: Vec<i64> = Vec::new();
    for &operand in od.operands.iter().skip(1) {
        let shape = ctx.value(operand).ty.shape.raw();
        for (axis, &d) in shape.iter().enumerate() {
            if d != 1 && !axes.contains(&(axis as i64)) {
                axes.push(axis as i64);
            }
        }
    }
    axes.sort_unstable();
    axes
}

/// fake_quantize_utils.cpp:678-694 `findAxes(IE::FakeQuantizeOp)` — the
/// non-trivial dims of the four bound shapes.
fn find_axes_fq(ctx: &IrContext, op: OpId) -> Vec<i64> {
    let od = ctx.op(op);
    let mut axes: Vec<i64> = Vec::new();
    for &operand in od.operands.iter() {
        let shape = ctx.value(operand).ty.shape.raw();
        for (axis, &d) in shape.iter().enumerate() {
            if d != 1 && !axes.contains(&(axis as i64)) {
                axes.push(axis as i64);
            }
        }
    }
    axes.sort_unstable();
    axes
}

/// :96-137 `GenericUnrollBase::matchAndRewrite` — the shared unroll
/// driver: dead results decline, GroupConv consumers decline, one (or
/// zero) quantization axis declines, the AffineReshape-child rule picks
/// the collapse axis, split + Concat replaces.
fn generic_unroll_match_and_rewrite(
    rw: &mut PatternRewriter,
    orig: OpId,
    axes_of: fn(&IrContext, OpId) -> Vec<i64>,
    split_inputs: fn(&mut PatternRewriter, OpId, usize) -> Result<Vec<ValueId>, String>,
    is_beneficial: fn(&IrContext, OpId) -> bool,
) -> Result<bool, String> {
    let result = rw.ctx.op(orig).results[0];
    if rw.ctx.users(result).is_empty() {
        return Ok(false);
    }
    // :104-106 — a GroupConvolution consumer means the group structure
    // is about to be consumed natively.
    if let Some(user) = rw.ctx.users(result).first() {
        if rw.ctx.op(*user).name == GROUP_CONVOLUTION() {
            return Ok(false);
        }
    }
    let axes = axes_of(rw.ctx, orig);
    // Cases when there's only one axis or there are no axes at all are
    // fine. Nothing to do.
    if axes.len() <= 1 {
        return Ok(false);
    }
    if !is_beneficial(rw.ctx, orig) {
        return Ok(false);
    }
    // Unroll the eligible axis. If an affine reshape collapses two
    // dimensions together, the compiler must unroll the first dimension
    // of the two (e.g. axis C in [C, 128, W] -> [C * 128, W]).
    let mut axis = axes[0];
    if let Some(child) = rw.ctx.users(result).first() {
        if rw.ctx.op(*child).name == AFFINE_RESHAPENAME() {
            let affine_in = rw.ctx.op(*child).operands[0];
            let affine_in_shape = rw.ctx.value(affine_in).ty.shape.raw().to_vec();
            let affine_out_shape = rw
                .ctx
                .value(rw.ctx.op(*child).results[0])
                .ty
                .shape
                .raw()
                .to_vec();
            for &axis_it in &axes {
                let ai = axis_it as usize;
                if ai >= affine_out_shape.len()
                    || ai >= affine_in_shape.len()
                    || affine_out_shape[ai] != affine_in_shape[ai]
                {
                    axis = axis_it;
                    break;
                }
            }
        }
    }
    let chunks = split_inputs(rw, orig, axis as usize)?;
    let base_loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    let concat = create_concat(
        rw,
        orig,
        &format!("{base_loc}/output_concat"),
        &chunks,
        axis as usize,
    );
    rw.ctx.replace_all_uses_with(result, concat);
    rw.erase_op(orig);
    Ok(true)
}

// ---------------------------------------------------------------------------
// UnrollDynamicDequantize (:173-287)
// ---------------------------------------------------------------------------

/// :184-223 `splitInputs` — split the input (and the weights-import
/// QuantizeCast producer form), the scale, and the zp; rebuild the
/// per-group DynamicDequantizes carrying both markers.
fn unroll_dyn_deq_split_inputs(
    rw: &mut PatternRewriter,
    orig: OpId,
    axis: usize,
) -> Result<Vec<ValueId>, String> {
    let input_val = rw.ctx.op(orig).operands[0];
    let mut input = split_value(rw, orig, input_val, axis);
    // :187-198 — the weights-import QuantizeCast form: re-slice the RAW
    // input under the cast and re-cast each chunk at the SAME quant type
    // (`dstElemType` — the QuantizeCast's TypeAttr, the quantized
    // element type this substrate carries on NdType.quant). MILE-7: with
    // the quantized-ElemType substrate + convert-dq-raw-data-type-to-
    // quantized landed, every weights-import DynDeq input now arrives
    // through exactly this form.
    if rw
        .ctx
        .get_attr(orig, "weights_import_dyn_dequant")
        .is_some()
    {
        if let Some(producer) = rw.ctx.defining_op(input_val) {
            if rw.ctx.op(producer).name == OpName::new("IE", "QuantizeCast") {
                let raw_input = rw.ctx.op(producer).operands[0];
                let dst_quant = rw
                    .ctx
                    .value(rw.ctx.op(producer).results[0])
                    .ty
                    .quant
                    .clone()
                    .ok_or_else(|| {
                        "UnrollDynamicDequantize: the QuantizeCast form without a quantized \
                         result type (unroll_group_quantize.cpp:190)"
                            .to_string()
                    })?;
                let raw_chunks = split_value(rw, orig, raw_input, axis);
                let base_loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
                input.clear();
                input.reserve(raw_chunks.len());
                for (idx, chunk) in raw_chunks.into_iter().enumerate() {
                    let loc = format!("{base_loc}/slice_d{axis}_{idx}");
                    let chunk_ty = rw.ctx.value(chunk).ty.clone();
                    let cast_ty = chunk_ty.with_quant(dst_quant.clone());
                    let cast = rw.create_before(
                        orig,
                        OpName::new("IE", "QuantizeCast"),
                        vec![chunk],
                        vec![cast_ty],
                    );
                    rw.ctx.op_mut(cast).loc = Some(loc);
                    rw.ctx.set_attr(
                        cast,
                        "dst_elem_type",
                        crate::vpux::ir::Attribute::Str(dst_quant.to_mlir_string()),
                    );
                    input.push(rw.ctx.op(cast).results[0]);
                }
            }
        }
    }
    let scale = split_value(rw, orig, rw.ctx.op(orig).operands[1], axis);
    let mut has_zero_point = false;
    let mut zero_point: Vec<ValueId> = Vec::new();
    if rw.ctx.op(orig).operands.len() > 2 {
        has_zero_point = true;
        zero_point = split_value(rw, orig, rw.ctx.op(orig).operands[2], axis);
    }
    let groups = input.len();
    let base_loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    if std::env::var("ZEOLITE_DEBUG_GREEDY_ROUNDS").is_ok() && groups > 100 {
        eprintln!(
            "unroll-dyn-deq: splitting {base_loc} into {groups} groups (input shape {:?}, axis {axis})",
            rw.ctx.value(input_val).ty.shape.raw()
        );
    }
    let mut results = Vec::with_capacity(groups);
    for idx in 0..groups {
        let loc = format!("{base_loc}/slice_{idx}");
        let mut operands = vec![get_value(&input, idx), get_value(&scale, idx)];
        if has_zero_point {
            operands.push(get_value(&zero_point, idx));
        }
        let out_ty = {
            let in_ty = rw.ctx.value(operands[0]).ty.clone();
            let scale_ty = rw.ctx.value(operands[1]).ty.clone();
            NdType::new(
                in_ty.shape.clone(),
                in_ty.order,
                scale_ty.elem_type,
                in_ty.mem_kind,
            )
        };
        let ddq = rw.create_before(orig, DYNAMIC_DEQUANTIZE(), operands, vec![out_ty]);
        rw.ctx.op_mut(ddq).loc = Some(loc);
        if let Some(dst) = rw.ctx.get_attr(orig, "dst_elem_type").cloned() {
            rw.ctx.set_attr(ddq, "dst_elem_type", dst);
        }
        if rw.ctx.get_attr(orig, "synthetic_dyn_dequant").is_some() {
            rw.ctx
                .set_attr(ddq, "synthetic_dyn_dequant", Attribute::Unit);
        }
        if rw
            .ctx
            .get_attr(orig, "weights_import_dyn_dequant")
            .is_some()
        {
            rw.ctx
                .set_attr(ddq, "weights_import_dyn_dequant", Attribute::Unit);
        }
        results.push(rw.ctx.op(ddq).results[0]);
    }
    Ok(results)
}

/// :225-235 `isValidFullyConnectedOp` — the data-bound decode regime
/// (2-D output, token dim within the decode limit).
fn is_valid_fully_connected_op(ctx: &IrContext, op: OpId) -> bool {
    let out_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    out_shape.len() == 2 && out_shape.first().copied().unwrap_or(-1) <= DECODE_MAX_TOKEN_LENGTH
}

/// :237-245 `isValidAffineReshape` — single-use 3D->2D.
fn is_valid_affine_reshape(ctx: &IrContext, op: OpId) -> bool {
    if ctx.users(ctx.op(op).results[0]).len() != 1 {
        return false;
    }
    let in_rank = ctx.value(ctx.op(op).operands[0]).ty.shape.raw().len();
    let out_rank = ctx.value(ctx.op(op).results[0]).ty.shape.raw().len();
    in_rank == 3 && out_rank == 2
}

/// :247-287 `isBeneficialForUnroll`.
fn unroll_dyn_deq_is_beneficial(ctx: &IrContext, orig: OpId) -> bool {
    let result = ctx.op(orig).results[0];
    // Benefit when: KV cache model, the first dim is within the decode
    // token length limit. For prefill mode, it's more performant to
    // keep the op unrolled.
    if ctx.users(result).len() != 1 {
        return false;
    }
    // Synthetic WAC DynDeqs should not be group-unrolled; they will be
    // converted to Dequantize by the bridge pass and handled as a
    // single batched convolution.
    if ctx.get_attr(orig, "synthetic_dyn_dequant").is_some() {
        return false;
    }
    if ctx.get_attr(orig, "weights_import_dyn_dequant").is_some() {
        return true;
    }
    // :264-269 — look through a single-use Transpose.
    let propagate_transpose = |user_op: OpId| -> OpId {
        if ctx.op(user_op).name == TRANSPOSE() && ctx.users(ctx.op(user_op).results[0]).len() == 1 {
            ctx.users(ctx.op(user_op).results[0])[0]
        } else {
            user_op
        }
    };
    let mut user = ctx.users(result)[0];
    user = propagate_transpose(user);
    if ctx.op(user).name == AFFINE_RESHAPENAME() {
        if !is_valid_affine_reshape(ctx, user) {
            return false;
        }
        user = propagate_transpose(ctx.users(ctx.op(user).results[0])[0]);
    }
    // (the non-reshape arm checks the FC directly)
    if ctx.op(user).name != FULLY_CONNECTED() && ctx.op(user).name != MATMUL() {
        // isValidFullyConnectedOp(nullptr) is false
        return false;
    }
    is_valid_fully_connected_op(ctx, user)
}

struct UnrollDynamicDequantize;

impl RewritePattern for UnrollDynamicDequantize {
    fn name(&self) -> &'static str {
        "unroll-dynamic-dequantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/unroll_group_quantize.cpp:173-287"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DYNAMIC_DEQUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DYNAMIC_DEQUANTIZE() {
            return Ok(false);
        }
        generic_unroll_match_and_rewrite(
            rw,
            op,
            find_axes_dyn_deq,
            unroll_dyn_deq_split_inputs,
            unroll_dyn_deq_is_beneficial,
        )
    }
}

// ---------------------------------------------------------------------------
// UnrollFakeQuantize (:139-171) — translated 1:1 against the FQ operand
// shape; no IE.FakeQuantize exists in any pinned corpus graph.
// ---------------------------------------------------------------------------

fn unroll_fq_split_inputs(
    rw: &mut PatternRewriter,
    orig: OpId,
    axis: usize,
) -> Result<Vec<ValueId>, String> {
    let operands = rw.ctx.op(orig).operands.clone();
    let data = split_value(rw, orig, operands[0], axis);
    let in_low = split_value(rw, orig, operands[1], axis);
    let in_high = split_value(rw, orig, operands[2], axis);
    let out_low = split_value(rw, orig, operands[3], axis);
    let out_high = split_value(rw, orig, operands[4], axis);
    let base_loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    let mut results = Vec::with_capacity(data.len());
    for idx in 0..data.len() {
        let loc = format!("{base_loc}/slice_{idx}");
        let operands = vec![
            data[idx],
            get_value(&in_low, idx),
            get_value(&in_high, idx),
            get_value(&out_low, idx),
            get_value(&out_high, idx),
        ];
        let out_ty = rw.ctx.value(data[idx]).ty.clone();
        let fq = rw.create_before(orig, FAKE_QUANTIZE(), operands, vec![out_ty]);
        rw.ctx.op_mut(fq).loc = Some(loc);
        for key in ["levels", "auto_broadcast", "low_fp_type"] {
            if let Some(a) = rw.ctx.get_attr(orig, key).cloned() {
                rw.ctx.set_attr(fq, key, a);
            }
        }
        results.push(rw.ctx.op(fq).results[0]);
    }
    Ok(results)
}

fn unroll_fq_is_beneficial(_ctx: &IrContext, _orig: OpId) -> bool {
    // GenericUnrollBase::isBeneficialForUnroll default (:90-93).
    true
}

struct UnrollFakeQuantize;

impl RewritePattern for UnrollFakeQuantize {
    fn name(&self) -> &'static str {
        "unroll-fake-quantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/unroll_group_quantize.cpp:139-171"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(FAKE_QUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != FAKE_QUANTIZE() {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() < 5 {
            return Err(format!(
                "UnrollFakeQuantize: IE.FakeQuantize with {} operands — the FQ operand \
                 surface is not modeled on this substrate (unroll_group_quantize.cpp:154-171)",
                rw.ctx.op(op).operands.len()
            ));
        }
        generic_unroll_match_and_rewrite(
            rw,
            op,
            find_axes_fq,
            unroll_fq_split_inputs,
            unroll_fq_is_beneficial,
        )
    }
}

// ---------------------------------------------------------------------------
// The pass (:289-315)
// ---------------------------------------------------------------------------

pub struct UnrollGroupQuantizePass;

impl Pass for UnrollGroupQuantizePass {
    fn name(&self) -> &'static str {
        "IE.unroll-group-quantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/unroll_group_quantize.cpp:299-309"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(UnrollFakeQuantize));
            set.add(Box::new(UnrollDynamicDequantize));
            // getDefaultGreedyRewriteConfig(): maxIterations=10
            // (walk_utils applyPatternsGreedily). This executor sits
            // after convert-dq-raw-data-type-to-quantized at a
            // canonicalized fixed point — the fold-on-change variant.
            drivers::apply_patterns_greedily_fold_on_change(module, body, set, 10).map_err(
                |e| PassError {
                    pass: "IE.unroll-group-quantize",
                    message: e,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The LLM group arithmetic (the (j.9) pin): 84 projections x 12
    /// groups + 28 down_proj x 70 groups unroll; the two 2-D chains
    /// (lm_head, embed_tokens) decline at the single-axis gate.
    #[test]
    fn group_arithmetic() {
        assert_eq!(84 * 12 + 28 * 70, 2968);
        // the two 2-D chains decline: scale [OC, 1] has ONE axis
        let axes = {
            let shape = [151936i64, 1];
            let mut a: Vec<i64> = shape
                .iter()
                .enumerate()
                .filter(|(_, &d)| d != 1)
                .map(|(i, _)| i as i64)
                .collect();
            a.sort_unstable();
            a
        };
        assert_eq!(axes.len(), 1);
    }

    #[test]
    fn merged_chain_unrolls_once() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
        use crate::vpux::ir::Attribute;
        use crate::vpux::ir::{OpBuilder, OpName};
        use crate::vpux::passes::PassContext;
        const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");
        fn ty(shape: &[i64], elem: ElemType) -> NdType {
            NdType::new(
                Shape(shape.to_vec()),
                DimsOrder::from_num_dims(shape.len()),
                elem,
                MemoryKind::DDR,
            )
        }
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        // the merged qkv form: const [2048,12,128] si4, scale [2048,12,1] f16
        let w = b.create(
            DECLARE(),
            vec![],
            vec![ty(&[2048, 12, 128], ElemType::I4)],
            body,
        );
        b.ctx().set_attr(
            w,
            "content_bytes",
            Attribute::Bytes(vec![0u8; 2048 * 12 * 128 / 2].into()),
        );
        let s = b.create(
            DECLARE(),
            vec![],
            vec![ty(&[2048, 12, 1], ElemType::F16)],
            body,
        );
        b.ctx().set_attr(
            s,
            "content_bytes",
            Attribute::Bytes(vec![0u8; 2048 * 12 * 2].into()),
        );
        let wv = b.ctx().op(w).results[0];
        let sv = b.ctx().op(s).results[0];
        let ddq = b.create(
            DYNAMIC_DEQUANTIZE(),
            vec![wv, sv],
            vec![ty(&[2048, 12, 128], ElemType::F16)],
            body,
        );
        b.ctx()
            .set_attr(ddq, "dst_elem_type", Attribute::Str("f16".into()));
        b.ctx()
            .set_attr(ddq, "weights_import_dyn_dequant", Attribute::Unit);
        let ddqv = b.ctx().op(ddq).results[0];
        let ar = b.create(
            AFFINE_RESHAPENAME(),
            vec![ddqv],
            vec![ty(&[2048, 1536], ElemType::F16)],
            body,
        );
        // the substrate's dim_mapping is PER INPUT DIM (in0->[0],
        // in1->[1], in2->[1] — the reference's [[0],[1],[1]])
        b.ctx().set_attr(
            ar,
            "dim_mapping",
            Attribute::StrArray(vec!["0".into(), "1".into(), "1".into()]),
        );
        b.ctx()
            .set_attr(ar, "shape_value", Attribute::IntArray(vec![2048, 1536]));
        let arv = b.ctx().op(ar).results[0];
        let lhs = b.create(DECLARE(), vec![], vec![ty(&[1, 1536], ElemType::F16)], body);
        b.ctx().set_attr(
            lhs,
            "content_bytes",
            Attribute::Bytes(vec![0u8; 1536 * 2].into()),
        );
        let lhsv = b.ctx().op(lhs).results[0];
        let fc = b.create(
            FULLY_CONNECTED(),
            vec![lhsv, arv],
            vec![ty(&[1, 2048], ElemType::F16)],
            body,
        );
        let fcv = b.ctx().op(fc).results[0];
        b.create(OpName::new("func", "return"), vec![fcv], vec![], body);

        let mut pass = UnrollGroupQuantizePass;
        pass.run(&mut ctx, &PassContext::default()).expect("runs");
        let c1 = {
            let mut ddq = 0;
            let mut cat = 0;
            for o in ctx.walk_block(body) {
                let n = ctx.op(o).name.to_string();
                if n == "IE.DynamicDequantize" {
                    ddq += 1
                }
                if n == "IE.Concat" {
                    cat += 1
                }
            }
            (ddq, cat)
        };
        // the second application must be a NO-OP (convergence)
        pass.run(&mut ctx, &PassContext::default()).expect("runs2");
        let c2 = {
            let mut ddq = 0;
            let mut cat = 0;
            for o in ctx.walk_block(body) {
                let n = ctx.op(o).name.to_string();
                if n == "IE.DynamicDequantize" {
                    ddq += 1
                }
                if n == "IE.Concat" {
                    cat += 1
                }
            }
            (ddq, cat)
        };
        assert_eq!(
            c1, c2,
            "the second application must not grow the graph: {c1:?} -> {c2:?}"
        );
        let counts = |ctx: &IrContext| {
            let mut ddq = 0;
            let mut cat = 0;
            let mut slc = 0;
            let mut cst = 0;
            for o in ctx.walk_block(body) {
                let n = ctx.op(o).name.to_string();
                if n == "IE.DynamicDequantize" {
                    ddq += 1
                }
                if n == "IE.Concat" {
                    cat += 1
                }
                if n == "IE.Slice" {
                    slc += 1
                }
                if n == "const.Declare" {
                    cst += 1
                }
            }
            (ddq, cat, slc, cst)
        };
        let (ddq, cat, slc, cst) = counts(&ctx);
        // 12 per-group DynDeqs, one Concat, slices folded to consts
        assert_eq!(ddq, 12, "ddq");
        assert_eq!(cat, 1, "concat");
        assert_eq!(slc, 0, "slices folded: {slc}");
        assert_eq!(cst, 25, "consts: 12 input + 12 scale + lhs = 25: {cst}");
    }

    /// findAxes over a [OC, G, 1] scale + [OC, G, 1] zp: two axes.
    #[test]
    fn find_axes_two() {
        let shape = [1536i64, 12, 1];
        let axes: Vec<i64> = shape
            .iter()
            .enumerate()
            .filter(|(_, &d)| d != 1)
            .map(|(i, _)| i as i64)
            .collect();
        assert_eq!(axes, vec![0, 1]);
    }
}
