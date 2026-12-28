//! VPU.AdjustForOptimizedLayers — dialect/VPU/transforms/passes/
//! adjust_for_optimized_layers.cpp (941 l), translated 1:1 (mile-23).
//!
//! `safeRunOnFunc` (:908-941) builds the 18-pattern set and runs it
//! through `collectOpsAndApplyPatterns` (walk_utils.cpp:65-68 — the
//! root-filtered single-round driver, NOT a greedy fixpoint).
//!
//! # The LLM firing surface (dump-derived, the mile-22 pin)
//!
//! The reference's member 6 on the DeepSeek LLM graph adds **+112
//! AffineReshapes** (767→879, exactly 4 per layer × 28 — census 15747
//! → 15859, docs/data/census/ds-afol-after.txt, every other row
//! unchanged). The owner is **`AdjustShapeForNCEMatMul`** (:673-807):
//! the ONLY pattern in the set that creates `VPU.AffineReshapeOp`s —
//! the LLM graph's 56 NCE.MatMuls (2/layer) all carry the 5D
//! activation `[G=2, 1, C, H=6, W=1]` (mem order GHNWC), so
//! `getBalanceHW(6)` = 3×2 (VPU_SPATIAL_ALIGNMENT=4 does not divide 6;
//! the sqrt factor search finds 2) and every MatMul fires, inserting
//! the input AR `[2,1,C,3,2]` + the output AR back to `[2,1,OC,6,1]`.
//! Every ShapeCast-creating pattern declines on this graph (ShapeCast
//! stays 532 across the member): SoftMax's axis IS the last mem dim
//! and its order is NHCW (neither NCHW nor NHWC), Swish/Multiply
//! tiles carry a ≥2-sized non-N dim, the Reduce's axis is the last
//! mem dim, AveragePool has N==1.
//!
//! The remaining roots (Gelu/MVN/NCE.Permute) are absent from every
//! corpus graph — their patterns are translated but unexercised.

use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType, Shape};
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.AdjustForOptimizedLayers";

/// `config::getTotalNumOfEngines(op, ExecutorKind::SHAVE_ACT)` — the
/// 1-tile 0x643E oracle device's SHAVE_ACT executor count (the same
/// pin the mile-22 predicate carried; resources.cpp:186-196).
const NUM_ACT_SHAVES: i64 = 2;

/// nce_invariant.hpp:50 — `VPU::NCEInvariant::VPU_SPATIAL_ALIGNMENT`.
const VPU_SPATIAL_ALIGNMENT: i64 = 4;
/// nce_invariant.hpp:35 — `VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT`.
const VPU_CHANNEL_ALIGNMENT: i64 = 16;

// ---------------------------------------------------------------------------
// Common utils (:45-69)
// ---------------------------------------------------------------------------

/// :45-54 `getLowestDim` — the last dim (major-to-min) with size > 1.
fn get_lowest_dim(shape: &[i64], order: &DimsOrder) -> crate::vpux::ir::types::Dim {
    let rank = order.num_dims();
    let mut lowest = order.dim_at(rank - 1).expect("order dimAt");
    for idx in 0..rank {
        let dim = order.dim_at(idx).expect("order dimAt");
        if shape[dim.0 as usize] > 1 {
            lowest = dim;
        }
    }
    lowest
}

/// :57-65 `getTotalSizeBeforeDim` — the product of the order dims
/// before `dim` (exclusive).
fn get_total_size_before_dim(
    shape: &[i64],
    order: &DimsOrder,
    dim: crate::vpux::ir::types::Dim,
) -> i64 {
    let pos = order.dim_pos(dim).expect("order dimPos");
    let mut total = 1i64;
    for idx in 0..pos {
        total *= shape[order.dim_at(idx).expect("order dimAt").0 as usize];
    }
    total
}

/// :74-93 `adjustForAxisZeroOpt` — swap the lowest dim with the last
/// mem dim so the axis becomes the last dim in memory (the axis-0
/// softmax kernel). Mutates `shape`/`axis_ind` on success.
fn adjust_for_axis_zero_opt(shape: &mut [i64], axis_ind: &mut i64, order: &DimsOrder) -> bool {
    let axis_dim = crate::vpux::ir::types::Dim(*axis_ind);
    let lowest_dim = get_lowest_dim(shape, order);
    let last_dim_in_mem = order.dim_at(shape.len() - 1).expect("order dimAt");

    if axis_dim != lowest_dim || axis_dim == last_dim_in_mem {
        return false;
    }

    // swap lowest dim with the last memdim
    shape[last_dim_in_mem.0 as usize] = shape[lowest_dim.0 as usize];
    shape[lowest_dim.0 as usize] = 1;
    // axis becomes the last memdim
    *axis_ind = last_dim_in_mem.0;
    true
}

/// :129-183 `AdjustShapeForSoftmax::adjustForMultiShaveOpt` — gather
/// dims on the tile dim (NCHW tile at C, NHWC tile at H) for
/// multi-shave tiling, or fuse the batch dim into it. Mutates
/// `shape`/`axis_ind` on success.
fn softmax_adjust_for_multi_shave_opt(
    shape: &mut [i64],
    axis_ind: &mut i64,
    order: &DimsOrder,
    num_act_shaves: i64,
) -> bool {
    let axis_dim = crate::vpux::ir::types::Dim(*axis_ind);

    // only support NCHW and NHWC layout
    if *order != DimsOrder::NCHW && *order != DimsOrder::NHWC {
        return false;
    }

    // NCHW tile at C, NHWC tile at H
    let tile_dim = order.dim_at(1).expect("order dimAt");
    // Fuse batch dim to tile dim
    let batch_dim = order.dim_at(0).expect("order dimAt");

    // the axis dim on or before the tile dim is not supported
    if order.dim_pos(tile_dim).expect("dimPos") >= order.dim_pos(axis_dim).unwrap_or(usize::MAX) {
        return false;
    }

    // no need to adjust if the tile dim is large enough or equal to
    // the max possible dim shape
    let max_possible_dim_shape = get_total_size_before_dim(shape, order, axis_dim);
    if (shape[tile_dim.0 as usize] >= num_act_shaves && shape[batch_dim.0 as usize] == 1)
        || shape[tile_dim.0 as usize] == max_possible_dim_shape
    {
        return false;
    }

    let next_dim = order.dim_at(2).expect("order dimAt");
    let total_size_before_next_dim = get_total_size_before_dim(shape, order, next_dim);
    // gather shape on the tile dim
    for idx in 0..order.dim_pos(next_dim).expect("dimPos") {
        let dim = order.dim_at(idx).expect("order dimAt");
        shape[dim.0 as usize] = if dim == tile_dim {
            total_size_before_next_dim
        } else {
            1
        };
    }

    if shape[tile_dim.0 as usize] >= num_act_shaves {
        return true;
    }

    // Find the smallest factor which can satisfy multi-shave requirement
    if next_dim != axis_dim {
        let tile_dim_shape = shape[tile_dim.0 as usize];
        let next_dim_shape = shape[next_dim.0 as usize];
        for factor in 2..next_dim_shape {
            if next_dim_shape % factor == 0 && tile_dim_shape * factor >= num_act_shaves {
                shape[next_dim.0 as usize] = next_dim_shape / factor;
                shape[tile_dim.0 as usize] = tile_dim_shape * factor;
                return true;
            }
        }
    }

    false
}

/// :240-277 `adjustForMultiShaveOptGeneric` — the shared gather on the
/// tile dim (the Multiply/Unary pattern shape adjustment). Mutates
/// `shape` on success.
fn adjust_for_multi_shave_opt_generic(
    shape: &mut [i64],
    order: &DimsOrder,
    num_act_shaves: i64,
) -> bool {
    // only support NCHW and NHWC layout
    if *order != DimsOrder::NCHW && *order != DimsOrder::NHWC {
        return false;
    }
    // (shape.isDynamic() declines — this substrate is static-only,
    // the E#178570 tracking arm)

    // getHighestNonTrivialDim (dims_order.cpp:396-405): the first
    // order dim (major to minor) with size != 1
    let perm = order.to_permutation();
    let Some(&orig_tile_dim) = perm.iter().find(|&d| shape[d.0 as usize] != 1) else {
        return false; // impossible to adjust for shape 1x1x1x1
    };

    // NCHW tile at C, NHWC tile at H
    let tile_dim = order.dim_at(1).expect("order dimAt");
    let dim_n = order.dim_at(0).expect("order dimAt");

    // always adjust shape when dim N is not 1 to prevent Clustering
    // strategy; no need to adjust if the original tile dim is large
    // enough or equal to the max possible dim shape
    let max_possible_dim_shape: i64 = shape.iter().product();
    let shape_at_tile_dim = shape[orig_tile_dim.0 as usize];
    if shape[dim_n.0 as usize] == 1
        && (shape_at_tile_dim >= num_act_shaves || shape_at_tile_dim == max_possible_dim_shape)
    {
        return false;
    }

    // gather shape on the tile dim
    for idx in 0..shape.len() {
        let dim = order.dim_at(idx).expect("order dimAt");
        shape[dim.0 as usize] = if dim == tile_dim {
            max_possible_dim_shape
        } else {
            1
        };
    }

    true
}

// ---------------------------------------------------------------------------
// The builder helpers (the rewriter's create-with-insertion-point form)
// ---------------------------------------------------------------------------

/// `VPU::ShapeCastOp::create(rewriter, loc, resultType, input,
/// shapeAttr)` — the explicit-result-type form (ShapeCast carries no
/// inference; the callers pass changeShape'd types).
fn create_vpu_shapecast(
    ctx: &mut IrContext,
    anchor: OpId,
    input: ValueId,
    result_ty: NdType,
    shape: &[i64],
) -> OpId {
    let loc = ctx.op(anchor).loc.clone();
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPU", "ShapeCast"),
        vec![input],
        vec![result_ty],
        loc,
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(
        op,
        "shape",
        crate::vpux::ir::Attribute::IntArray(shape.to_vec()),
    );
    op
}

/// `VPU::AffineReshapeOp::create(rewriter, loc, input, dimMapping,
/// shapeValue)` — the create INFERS the result type
/// (VPU/IR/ops/affine_reshape.cpp:96-108: shape from shape_value,
/// layout from `Const::inferAffineReshapeOutputLayout`, element/mem
/// from the input).
fn create_vpu_affine_reshape(
    ctx: &mut IrContext,
    anchor: OpId,
    input: ValueId,
    dim_mapping: &[Vec<i64>],
    out_shape: &[i64],
) -> OpId {
    let in_ty = ctx.value(input).ty.clone();
    let out_order = crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
        &in_ty.order.to_permutation(),
        dim_mapping,
    )
    .expect("VPU::AffineReshapeOp::create: no inferable output layout");
    let out_ty = NdType {
        bounds: None,
        order_explicit: false,
        shape: Shape(out_shape.to_vec()),
        order: out_order,
        strides: None,
        // changeTypeComponents (affine_reshape.cpp:112-116): the
        // element type — incl. the quant decoration — comes from the
        // INPUT verbatim (inferElemType's non-quantized arm); the
        // weights' !quant.quantile type must survive the 2D->4D
        // reshape or the DPU serializer cannot derive the
        // palletization LUT (the (j.50) gate_up pallet loss)
        ..in_ty.clone()
    };
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPU", "AffineReshape"),
        vec![input],
        vec![out_ty],
        ctx.op(anchor).loc.clone(),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(
        op,
        "dim_mapping",
        crate::vpux::dialect::ie::ar_dim_mapping_attr(dim_mapping),
    );
    ctx.set_attr(
        op,
        "shape_value",
        crate::vpux::ir::Attribute::IntArray(out_shape.to_vec()),
    );
    op
}

/// NDTypeInterface::changeShape — same type, new shape.
fn change_shape(ty: &NdType, shape: &[i64]) -> NdType {
    NdType {
        bounds: None,
        order_explicit: false,
        shape: Shape(shape.to_vec()),
        ..ty.clone()
    }
}

/// The op-clone-with-edits the rewriter bodies use: same name, same
/// attrs, new operands/result types.
fn clone_op_with(
    ctx: &mut IrContext,
    anchor: OpId,
    operands: Vec<ValueId>,
    result_tys: Vec<NdType>,
) -> OpId {
    let attrs = ctx.op(anchor).attrs.clone();
    let op = crate::vpux::ir::create_op_at(
        ctx,
        ctx.op(anchor).name.clone(),
        operands,
        result_tys,
        ctx.op(anchor).loc.clone(),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    for (k, v) in attrs {
        ctx.set_attr(op, &k, v);
    }
    op
}

// ---------------------------------------------------------------------------
// AdjustShapeForSoftmax (:99-225)
// ---------------------------------------------------------------------------

struct AdjustShapeForSoftmax;

impl RewritePattern for AdjustShapeForSoftmax {
    fn name(&self) -> &'static str {
        "AdjustShapeForSoftmax"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:99-225"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "SoftMax"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<VPU::SoftMaxOp>'s root cast — the driver
        // visits every collected op with every pattern
        if rw.ctx.op(op).name != OpName::new("VPU", "SoftMax") {
            return Ok(false);
        }
        // :185-225 matchAndRewrite
        let (input, softmax_results, num_operands) = {
            let od = rw.ctx.op(op);
            (od.operands[0], od.results.clone(), od.operands.len())
        };
        let in_ty = rw.ctx.value(input).ty.clone();
        let out_ty = rw.ctx.value(softmax_results[0]).ty.clone();
        let in_order = in_ty.order;
        let in_shape = in_ty.shape.raw().to_vec();

        let mut shape = in_shape.clone();
        // getAxisInd() — the substrate's folded-attr spellings
        let mut axis_ind = rw
            .ctx
            .get_attr(op, "axisInd")
            .or_else(|| rw.ctx.get_attr(op, "axis"))
            .and_then(|a| a.as_int())
            .unwrap_or(-1);

        let axis_zero_opt = adjust_for_axis_zero_opt(&mut shape, &mut axis_ind, &in_order);
        let multi_shave_opt = softmax_adjust_for_multi_shave_opt(
            &mut shape,
            &mut axis_ind,
            &in_order,
            NUM_ACT_SHAVES,
        );

        if !axis_zero_opt && !multi_shave_opt {
            return Ok(false);
        }

        let reshape_in =
            create_vpu_shapecast(rw.ctx, op, input, change_shape(&in_ty, &shape), &shape);
        let new_input = rw.ctx.op(reshape_in).results[0];

        // the optional max operand (VPU::SoftMaxOp::getMax()): a
        // second operand reshapes with the axis dim set to 1 — the
        // LOUD gap arm (no corpus graph carries a max operand)
        if num_operands > 1 {
            return Err(
                "AdjustShapeForSoftmax: the max-operand arm fired — the VPU.SoftMax \
                 max reshape chain (maxShape = shape with axisInd set to 1, \
                 reshapeMaxOp into the new SoftMax's max slot) is not exercised \
                 by any corpus graph (the operand is absent everywhere)"
                    .to_string(),
            );
        }

        // VPU::SoftMaxOp::create — the result type inferred from the
        // reshaped input; padSize/dstElemType/maskAware carried; the
        // axis set to the adjusted index
        let new_softmax = clone_op_with(
            rw.ctx,
            op,
            vec![new_input],
            vec![change_shape(&in_ty, &shape)],
        );
        let axis_key = if rw.ctx.get_attr(op, "axisInd").is_some() {
            "axisInd"
        } else if rw.ctx.get_attr(op, "axis").is_some() {
            "axis"
        } else {
            "axisInd"
        };
        rw.ctx.set_attr(
            new_softmax,
            axis_key,
            crate::vpux::ir::Attribute::Int {
                value: axis_ind,
                width: 64,
            },
        );
        let softmax_out = rw.ctx.op(new_softmax).results[0];

        let reshape_out = create_vpu_shapecast(rw.ctx, op, softmax_out, out_ty.clone(), &in_shape);
        let out = rw.ctx.op(reshape_out).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustShapeForUnaryMultiShave<Gelu/Convert/Swish> (:287-366)
// ---------------------------------------------------------------------------

struct AdjustShapeForUnaryMultiShave {
    unary_op: &'static str,
}

impl RewritePattern for AdjustShapeForUnaryMultiShave {
    fn name(&self) -> &'static str {
        "AdjustShapeForUnaryMultiShave"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:287-366"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", self.unary_op))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<UnaryOp>'s root cast
        if rw.ctx.op(op).name != OpName::new("VPU", self.unary_op) {
            return Ok(false);
        }
        // :301-366 matchAndRewrite
        // Skip SwishOp with a tensor beta operand: reshaping both
        // input and beta would require per-operand shape analysis.
        if self.unary_op == "Swish" && rw.ctx.op(op).operands.len() > 1 {
            return Ok(false);
        }

        let input = rw.ctx.op(op).operands[0];
        let orig_input_ty = rw.ctx.value(input).ty.clone();
        let orig_output_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let orig_io_order = orig_output_ty.order;
        let orig_io_shape = orig_output_ty.shape.raw().to_vec();

        let mut shape = orig_io_shape.clone();
        // (dynamic shapes decline — E#178570; static-only substrate)

        if !adjust_for_multi_shave_opt_generic(&mut shape, &orig_io_order, NUM_ACT_SHAVES) {
            return Ok(false);
        }

        let dim_n = orig_io_order.dim_at(0).expect("order dimAt");
        let any_non_n_dim_is_greater_than_shave_num = (1..orig_io_order.num_dims()).any(|idx| {
            orig_io_shape[orig_io_order.dim_at(idx).expect("order dimAt").0 as usize]
                >= NUM_ACT_SHAVES
        });
        if orig_io_shape[dim_n.0 as usize] == 1 && any_non_n_dim_is_greater_than_shave_num {
            return Ok(false);
        }

        // ShapeCast in + the cloned op + ShapeCast out
        let reshape_in = create_vpu_shapecast(
            rw.ctx,
            op,
            input,
            change_shape(&orig_input_ty, &shape),
            &shape,
        );
        let cloned = clone_op_with(
            rw.ctx,
            op,
            vec![rw.ctx.op(reshape_in).results[0]],
            vec![change_shape(&orig_output_ty, &shape)],
        );
        let reshape_out = create_vpu_shapecast(
            rw.ctx,
            op,
            rw.ctx.op(cloned).results[0],
            orig_output_ty.clone(),
            &orig_io_shape,
        );
        let out = rw.ctx.op(reshape_out).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustShapeForMultiply (:369-437)
// ---------------------------------------------------------------------------

struct AdjustShapeForMultiply;

impl RewritePattern for AdjustShapeForMultiply {
    fn name(&self) -> &'static str {
        "AdjustShapeForMultiply"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:369-437"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Multiply"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<VPU::MultiplyOp>'s root cast
        if rw.ctx.op(op).name != OpName::new("VPU", "Multiply") {
            return Ok(false);
        }
        // :389-437 matchAndRewrite
        let (in1, in2, multiply_results) = {
            let od = rw.ctx.op(op);
            (od.operands[0], od.operands[1], od.results.clone())
        };
        if rw.ctx.value_type(in1) != rw.ctx.value_type(in2) {
            return Ok(false);
        }
        // isConstInput
        let is_const_input = |v: ValueId, ctx: &IrContext| {
            ctx.defining_op(v)
                .map(|d| ctx.op(d).name == OpName::new("const", "Declare"))
                .unwrap_or(false)
        };
        if is_const_input(in1, rw.ctx) || is_const_input(in2, rw.ctx) {
            return Ok(false);
        }

        let orig_in_ty = rw.ctx.value_type(in1).clone();
        let orig_io_ty = rw.ctx.value_type(multiply_results[0]).clone();
        let orig_io_order = orig_io_ty.order;
        let orig_io_shape = orig_io_ty.shape.raw().to_vec();

        let mut shape = orig_io_shape.clone();
        if !adjust_for_multi_shave_opt_generic(&mut shape, &orig_io_order, NUM_ACT_SHAVES) {
            return Ok(false);
        }

        let reshape_in1 =
            create_vpu_shapecast(rw.ctx, op, in1, change_shape(&orig_in_ty, &shape), &shape);
        let reshape_in2 =
            create_vpu_shapecast(rw.ctx, op, in2, change_shape(&orig_in_ty, &shape), &shape);
        let new_multiply = clone_op_with(
            rw.ctx,
            op,
            vec![
                rw.ctx.op(reshape_in1).results[0],
                rw.ctx.op(reshape_in2).results[0],
            ],
            vec![change_shape(&orig_io_ty, &shape)],
        );
        let reshape_out = create_vpu_shapecast(
            rw.ctx,
            op,
            rw.ctx.op(new_multiply).results[0],
            orig_io_ty.clone(),
            &orig_io_shape,
        );
        let out = rw.ctx.op(reshape_out).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustShapeForMVN (:445-517)
// ---------------------------------------------------------------------------

struct AdjustShapeForMVN;

impl RewritePattern for AdjustShapeForMVN {
    fn name(&self) -> &'static str {
        "AdjustShapeForMVN"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:445-517"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "MVN"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<VPU::MVNOp>'s root cast
        if rw.ctx.op(op).name != OpName::new("VPU", "MVN") {
            return Ok(false);
        }
        // :459-477 adjustForMultiShaveOpt (the MVN form): NCHW with
        // N > 1 — the across-channels arm rewrites
        // [N,C,H,W] -> [1,N,H*W/C? ...] literally:
        //   across: H = total/N; W = 1; C = N
        //   else:   C = N * C
        //   N = 1
        let od = rw.ctx.op(op);
        let input = od.operands[0];
        let orig_io_ty = rw.ctx.value(od.results[0]).ty.clone();
        let orig_io_order = orig_io_ty.order;
        let mut shape = orig_io_ty.shape.raw().to_vec();

        // Dims4D::Act: N=0, C=1, H=2, W=3
        const ACT_N: usize = 0;
        const ACT_C: usize = 1;
        const ACT_H: usize = 2;
        const ACT_W: usize = 3;

        let n = shape[ACT_N];
        if orig_io_order != DimsOrder::NCHW || n == 1 {
            return Ok(false);
        }

        let mut is_across_channels = rw
            .ctx
            .get_attr(op, "across_channels")
            .or_else(|| rw.ctx.get_attr(op, "acrossChannels"))
            .and_then(|a| match a {
                crate::vpux::ir::Attribute::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(false);
        let total: i64 = shape.iter().product();
        if is_across_channels {
            shape[ACT_H] = total / n;
            shape[ACT_W] = 1;
            shape[ACT_C] = n as i64;
            is_across_channels = false;
        } else {
            shape[ACT_C] = n * shape[ACT_C];
        }
        shape[ACT_N] = 1;

        // :479-517 — the ShapeCast chain
        let reshape_in =
            create_vpu_shapecast(rw.ctx, op, input, change_shape(&orig_io_ty, &shape), &shape);
        let new_mvn = clone_op_with(
            rw.ctx,
            op,
            vec![rw.ctx.op(reshape_in).results[0]],
            vec![change_shape(&orig_io_ty, &shape)],
        );
        rw.ctx.set_attr(
            new_mvn,
            "across_channels",
            crate::vpux::ir::Attribute::Bool(is_across_channels),
        );
        let orig_io_shape = orig_io_ty.shape.raw().to_vec();
        let reshape_out = create_vpu_shapecast(
            rw.ctx,
            op,
            rw.ctx.op(new_mvn).results[0],
            orig_io_ty.clone(),
            &orig_io_shape,
        );
        let out = rw.ctx.op(reshape_out).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustShapeForReduce<...> (:520-587)
// ---------------------------------------------------------------------------

struct AdjustShapeForReduce {
    reduce_op: &'static str,
}

impl RewritePattern for AdjustShapeForReduce {
    fn name(&self) -> &'static str {
        "AdjustShapeForReduce"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:520-587"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", self.reduce_op))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<ReduceOp>'s root cast
        if rw.ctx.op(op).name != OpName::new("VPU", self.reduce_op) {
            return Ok(false);
        }
        // :534-587 matchAndRewrite
        let od = rw.ctx.op(op);
        let input = od.operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let in_order = in_ty.order;
        let in_shape = in_ty.shape.raw().to_vec();

        // a single non-1 dim, reduced by a single axis that IS that dim
        let has_single_non_one_dim = in_shape.iter().filter(|&&d| d > 1).count() == 1;
        if !has_single_non_one_dim {
            return Ok(false);
        }
        let axes_value = rw
            .ctx
            .get_attr(op, "axes_value")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
            .unwrap_or_default();
        if axes_value.len() != 1 {
            return Ok(false);
        }
        let mut axis_ind = axes_value[0];
        if axis_ind < 0 {
            axis_ind += in_shape.len() as i64;
        }
        if in_shape[axis_ind as usize] == 1 {
            return Ok(false);
        }

        let mut target_shape = in_shape.clone();
        if !adjust_for_axis_zero_opt(&mut target_shape, &mut axis_ind, &in_order) {
            return Ok(false);
        }

        let out_ty = rw.ctx.value(od.results[0]).ty.clone();
        let reshape_in = create_vpu_shapecast(
            rw.ctx,
            op,
            input,
            change_shape(&in_ty, &target_shape),
            &target_shape,
        );
        let new_reduce = clone_op_with(
            rw.ctx,
            op,
            vec![rw.ctx.op(reshape_in).results[0]],
            vec![change_shape(&in_ty, &target_shape)],
        );
        rw.ctx.set_attr(
            new_reduce,
            "axes_value",
            crate::vpux::ir::Attribute::IntArray(vec![axis_ind]),
        );
        let out_shape = out_ty.shape.raw().to_vec();
        let reshape_out = create_vpu_shapecast(
            rw.ctx,
            op,
            rw.ctx.op(new_reduce).results[0],
            out_ty.clone(),
            &out_shape,
        );
        let out = rw.ctx.op(reshape_out).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustShapeForNCEPermute (:593-670)
// ---------------------------------------------------------------------------

struct AdjustShapeForNCEPermute;

impl RewritePattern for AdjustShapeForNCEPermute {
    fn name(&self) -> &'static str {
        "AdjustShapeForNCEPermute"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:593-670"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "NCE.Permute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<VPU::NCEPermuteOp>'s root cast
        if rw.ctx.op(op).name != OpName::new("VPU", "NCE.Permute") {
            return Ok(false);
        }
        // :607-670 matchAndRewrite
        let od = rw.ctx.op(op);
        let input = od.operands[0];
        let input_ty = rw.ctx.value(input).ty.clone();
        let output_ty = rw.ctx.value(od.results[0]).ty.clone();

        let in_order = input_ty.order;
        let out_order = output_ty.order;
        if in_order != DimsOrder::NCHW || out_order != DimsOrder::NHWC {
            return Ok(false);
        }

        const MIN_HEIGHT_SIZE_PER_CLUSTER: i64 = 4;
        // getTileExecutor(moduleOp).getCount() — the 1-tile oracle
        const TILE_COUNT: i64 = 1;
        let min_dim_size_for_tiling = TILE_COUNT * MIN_HEIGHT_SIZE_PER_CLUSTER;
        let in_shape = input_ty.shape.raw().to_vec();
        // Dims4D::Act: H=2
        const ACT_H: usize = 2;
        const ACT_W: usize = 3;
        if in_shape[ACT_H] >= min_dim_size_for_tiling {
            return Ok(false);
        }

        // VPU::NCEInvariant::getAlignment (nce_invariant.cpp:135-138):
        // max(128 / elemBits, 16)
        let out_elem_type = output_ty.elem_type;
        let alignment = std::cmp::max(128 / (out_elem_type.bit_width() as i64), 16);
        if in_shape[ACT_H] * in_shape[ACT_W] % alignment != 0 {
            return Ok(false);
        }

        let new_height = in_shape[ACT_H] * in_shape[ACT_W] / alignment;
        if new_height < min_dim_size_for_tiling {
            return Ok(false);
        }

        // targetShape = {N, C, newHeight, alignment}
        let target_shape = vec![in_shape[0], in_shape[1], new_height, alignment];
        let in_shapecast = create_vpu_shapecast(
            rw.ctx,
            op,
            input,
            change_shape(&input_ty, &target_shape),
            &target_shape,
        );
        // the new NCE.Permute: expandedChannels attr sets the C dim
        let mut new_output_shape = target_shape.clone();
        let expanded_channels = rw
            .ctx
            .get_attr(op, "expanded_channels")
            .and_then(|a| a.as_int())
            .unwrap_or(new_output_shape[1]);
        new_output_shape[1] = expanded_channels;
        let new_permute = clone_op_with(
            rw.ctx,
            op,
            vec![rw.ctx.op(in_shapecast).results[0]],
            vec![change_shape(&output_ty, &new_output_shape)],
        );
        let orig_output_shape = output_ty.shape.raw().to_vec();
        let out_shapecast = create_vpu_shapecast(
            rw.ctx,
            op,
            rw.ctx.op(new_permute).results[0],
            output_ty.clone(),
            &orig_output_shape,
        );
        let out = rw.ctx.op(out_shapecast).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustShapeForNCEMatMul (:673-807) — THE LLM FIRING OWNER
// ---------------------------------------------------------------------------

/// :687-706 `getBalanceHW` — split `in_size` into (H, W) with W as
/// large as the spatial alignment (or its largest divisor ≤ sqrt).
fn get_balance_hw(in_size: i64) -> (i64, i64) {
    let mut new_size_w = 1;
    if in_size % VPU_SPATIAL_ALIGNMENT == 0 {
        new_size_w = VPU_SPATIAL_ALIGNMENT;
    } else {
        let sqrt_val = (in_size as f64).sqrt() as i64;
        let mut factor = sqrt_val;
        while factor > 1 {
            if in_size % factor == 0 {
                new_size_w = factor;
                break;
            }
            factor -= 1;
        }
    }
    (in_size / new_size_w, new_size_w)
}

struct AdjustShapeForNCEMatMul;

impl RewritePattern for AdjustShapeForNCEMatMul {
    fn name(&self) -> &'static str {
        "AdjustShapeForNCEMatMul"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:673-807"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "NCE.MatMul"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<VPU::NCEMatMulOp>'s root cast
        if rw.ctx.op(op).name != OpName::new("VPU", "NCE.MatMul") {
            return Ok(false);
        }
        // :725-807 matchAndRewrite
        let (input, tail_operands, matmul_results) = {
            let od = rw.ctx.op(op);
            (
                od.operands[0],
                od.operands[1..].to_vec(),
                od.results.clone(),
            )
        };
        let weights = tail_operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();

        // DimsGroups5D::Act: G=0, N=1, C=2, H=3, W=4 — only the rank
        // is checked (the 1x1-kernel/stride-1/pad-0 contract)
        const G: usize = 0;
        const N5: usize = 1;
        const C5: usize = 2;
        const H5: usize = 3;
        const W5: usize = 4;
        if input_shape.len() != 5 {
            return Ok(false); // "Only NCE MatMul with a 5D shape is supported"
        }

        let orig_h = input_shape[H5];
        let orig_w = input_shape[W5];
        if orig_h == 1 || orig_w != 1 {
            return Ok(false); // "NCE MatMul does not need balancing"
        }

        let (new_h, new_w) = get_balance_hw(orig_h);
        if new_w == 1 {
            return Ok(false); // "NCE MatMul cannot balance H and W"
        }

        // the input AffineReshape: {{G},{N},{C},{H,W},{W}} with the
        // balanced shape
        let mut new_in_shape = input_shape.clone();
        new_in_shape[H5] = new_h;
        new_in_shape[W5] = new_w;
        let in_dim_mapping: Vec<Vec<i64>> = vec![
            vec![G as i64],
            vec![N5 as i64],
            vec![C5 as i64],
            vec![H5 as i64, W5 as i64],
            vec![W5 as i64],
        ];
        let new_input_op =
            create_vpu_affine_reshape(rw.ctx, op, input, &in_dim_mapping, &new_in_shape);
        let new_input = rw.ctx.op(new_input_op).results[0];

        // inferNCEMatmulOutputType (nce_matmul_utils.cpp:17-26):
        // [i1[0], i1[1], i2[1], i1[3], i1[4]], elem from the ORIG
        // output, tensor attr (order/mem) from INPUT1
        let input1_ty = rw.ctx.value(new_input).ty.clone();
        let input2_shape = rw.ctx.value(weights).ty.shape.raw().to_vec();
        let orig_output_ty = rw.ctx.value(matmul_results[0]).ty.clone();
        let output_shape = vec![
            input1_ty.shape.raw()[0],
            input1_ty.shape.raw()[1],
            input2_shape[1],
            input1_ty.shape.raw()[3],
            input1_ty.shape.raw()[4],
        ];
        let output_ty = NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(output_shape),
            order: input1_ty.order,
            elem_type: orig_output_ty.elem_type,
            mem_kind: input1_ty.mem_kind,
            strides: None,
            quant: orig_output_ty.quant.clone(),
        };

        // the new NCE.MatMul: every operand past the input and every
        // attr carried verbatim (weights/weightsTable/scales/bias/
        // zeroPoints/strides/pad/ppe/mpeEngine/rawFilterShape/
        // staticRawFilterShape/axesValue — multiClusterStrategy is
        // dropped, nullptr in the reference)
        let mut operands = vec![new_input];
        operands.extend_from_slice(&tail_operands);
        let new_matmul = clone_op_with(rw.ctx, op, operands, vec![output_ty]);
        let new_matmul_out = rw.ctx.op(new_matmul).results[0];

        // the output AffineReshape: {{G},{N},{C},{H},{H,W}} back to
        // the ORIGINAL output shape
        let out_dim_mapping: Vec<Vec<i64>> = vec![
            vec![G as i64],
            vec![N5 as i64],
            vec![C5 as i64],
            vec![H5 as i64],
            vec![H5 as i64, W5 as i64],
        ];
        let out_shape = orig_output_ty.shape.raw().to_vec();
        let out_ar =
            create_vpu_affine_reshape(rw.ctx, op, new_matmul_out, &out_dim_mapping, &out_shape);
        let out = rw.ctx.op(out_ar).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// AdjustShapeForNCEAvgPool (:810-894)
// ---------------------------------------------------------------------------

/// `VPU::isEltwiseNCEPooling` (nce_utils.cpp:98-129) — an
/// NCE.AveragePool with equal in/out orders, all-1 kernel and
/// strides, and no padding.
fn is_eltwise_nce_pooling(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    let input_ty = ctx.value_type(od.operands[0]);
    let output_ty = ctx.value_type(od.results[0]);
    if input_ty.order != output_ty.order {
        return false;
    }
    let kernel = ctx
        .get_attr(op, "kernel_size")
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .unwrap_or_default();
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .unwrap_or_default();
    let pad = ctx
        .get_attr(op, "pad")
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        .unwrap_or_default();
    let no_padding = pad.iter().all(|&p| p == 0);
    kernel.iter().all(|&k| k == 1) && strides.iter().all(|&s| s == 1) && no_padding
}

/// `IE::isPerAxisQuant` — the per-axis quantized element class.
fn is_per_axis_quant(ctx: &IrContext, v: ValueId) -> bool {
    matches!(
        ctx.value_type(v).quant.as_deref(),
        Some(crate::vpux::ir::types::QuantizedType::UniformPerAxis { .. })
    )
}

struct AdjustShapeForNCEAvgPool;

impl RewritePattern for AdjustShapeForNCEAvgPool {
    fn name(&self) -> &'static str {
        "AdjustShapeForNCEAvgPool"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:810-894"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "NCE.AveragePool"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<VPU::NCEAveragePoolOp>'s root cast
        if rw.ctx.op(op).name != OpName::new("VPU", "NCE.AveragePool") {
            return Ok(false);
        }
        // :824-894 matchAndRewrite
        let od = rw.ctx.op(op);
        if !is_eltwise_nce_pooling(rw.ctx, op) {
            return Ok(false);
        }
        if is_per_axis_quant(rw.ctx, od.operands[0]) || is_per_axis_quant(rw.ctx, od.results[0]) {
            return Ok(false);
        }

        let input = od.operands[0];
        let input_ty = rw.ctx.value(input).ty.clone();
        let input_shape = input_ty.shape.raw().to_vec();
        if input_shape.len() != 4 {
            return Ok(false); // "Only NCE AveragePoolOp with a 4D shape is supported"
        }

        // Dims4D::Act: N=0, C=1, H=2, W=3
        const ACT_N: usize = 0;
        const ACT_C: usize = 1;
        const ACT_H: usize = 2;
        const ACT_W: usize = 3;

        let need_to_adjust_shape = input_shape[ACT_N] > 1;
        if !need_to_adjust_shape {
            return Ok(false); // "No need for shape adjustment"
        }

        let total_shape_size: i64 = input_shape.iter().product();
        if total_shape_size % VPU_CHANNEL_ALIGNMENT != 0 {
            return Ok(false);
        }

        // vpux::getFactorsList (utils/factors.cpp:10-19): (larger,
        // smaller) pairs i = 1..sqrt(n); the LAST entry is the most
        // square one
        let remaining = total_shape_size / VPU_CHANNEL_ALIGNMENT;
        let sqrt_val = (remaining as f64).sqrt() as i64;
        let mut factors: Vec<(i64, i64)> = Vec::new();
        for i in 1..=sqrt_val {
            if remaining % i == 0 {
                factors.push((remaining / i, i));
            }
        }
        let Some(&(h_factor, w_factor)) = factors.last() else {
            return Ok(false); // "Failed to get factors list"
        };

        let mut new_in_shape = input_shape.clone();
        new_in_shape[ACT_N] = 1;
        new_in_shape[ACT_C] = VPU_CHANNEL_ALIGNMENT;
        new_in_shape[ACT_H] = h_factor;
        new_in_shape[ACT_W] = w_factor;

        let orig_output_ty = rw.ctx.value(od.results[0]).ty.clone();
        let in_shapecast = create_vpu_shapecast(
            rw.ctx,
            op,
            input,
            change_shape(&input_ty, &new_in_shape),
            &new_in_shape,
        );
        let new_pool = clone_op_with(
            rw.ctx,
            op,
            vec![rw.ctx.op(in_shapecast).results[0]],
            vec![change_shape(&orig_output_ty, &new_in_shape)],
        );
        let orig_output_shape = orig_output_ty.shape.raw().to_vec();
        let out_shapecast = create_vpu_shapecast(
            rw.ctx,
            op,
            rw.ctx.op(new_pool).results[0],
            orig_output_ty.clone(),
            &orig_output_shape,
        );
        let out = rw.ctx.op(out_shapecast).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass (:897-941)
// ---------------------------------------------------------------------------

pub struct AdjustForOptimizedLayersPass;

impl Pass for AdjustForOptimizedLayersPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_for_optimized_layers.cpp:897-941"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            // safeRunOnFunc (:908-941) — the 18-pattern set in
            // registration order, collectOpsAndApplyPatterns
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(AdjustShapeForSoftmax));
            set.add(Box::new(AdjustShapeForUnaryMultiShave { unary_op: "Gelu" }));
            set.add(Box::new(AdjustShapeForUnaryMultiShave {
                unary_op: "Convert",
            }));
            set.add(Box::new(AdjustShapeForUnaryMultiShave {
                unary_op: "Swish",
            }));
            set.add(Box::new(AdjustShapeForMultiply));
            set.add(Box::new(AdjustShapeForMVN));
            for reduce in [
                "ReduceMin",
                "ReduceMax",
                "ReduceMean",
                "ReduceSum",
                "ReduceProd",
                "ReduceL1",
                "ReduceL2",
                "ReduceLogicalAnd",
                "ReduceLogicalOr",
            ] {
                set.add(Box::new(AdjustShapeForReduce { reduce_op: reduce }));
            }
            set.add(Box::new(AdjustShapeForNCEPermute));
            set.add(Box::new(AdjustShapeForNCEMatMul));
            set.add(Box::new(AdjustShapeForNCEAvgPool));
            collect_ops_and_apply_patterns(ctx, body, set).map_err(|m| PassError {
                pass: PASS,
                message: m,
            })?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::types::{Dim, MemoryKind};
    use crate::vpux::ir::OpBuilder;

    fn f16_type(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    /// The LLM matmul form: [G=2,1,C,H,W] in the GHNWC-class memory
    /// order (perm [0,1,3,4,2]), weights [G,OC,1,1,IC], output
    /// [G,1,OC,H,W] in the input's order.
    fn ctx_with_matmul(h: i64, w: i64) -> (IrContext, OpId, ValueId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        drop(b);
        let ghnwc = DimsOrder::from_permutation(&[Dim(0), Dim(1), Dim(3), Dim(4), Dim(2)]).unwrap();
        let in_ty = f16_type(vec![2, 1, 64, h, w], ghnwc);
        let w_ty = f16_type(vec![2, 32, 1, 1, 64], DimsOrder::from_num_dims(5));
        let out_ty = f16_type(vec![2, 1, 32, h, w], ghnwc);
        let input = ctx.add_block_arg(body, in_ty);
        let weights = ctx.add_block_arg(body, w_ty);
        let op = ctx.create_op(
            OpName::new("VPU", "NCE.MatMul"),
            vec![input, weights],
            vec![out_ty],
        );
        ctx.append_to_block(op, body);
        // the result must stay live — collectOpsAndApplyPatterns runs
        // runLocalDCE (walk_utils.cpp:65-68), an unused chain is erased
        let ret = ctx.create_op(
            OpName::new("func", "return"),
            vec![ctx.op(op).results[0]],
            vec![],
        );
        ctx.append_to_block(ret, body);
        (ctx, op, input)
    }

    /// getBalanceHW (:687-706): 6 % 4 != 0 -> the sqrt(6)=2 factor
    /// search finds 2 -> (3, 2); multiples of 4 take W=4.
    #[test]
    fn get_balance_hw_matches_reference() {
        assert_eq!(get_balance_hw(6), (3, 2));
        assert_eq!(get_balance_hw(8), (2, 4));
        assert_eq!(get_balance_hw(4), (1, 4));
        // prime: only factor 1 -> (n, 1) -> the caller declines
        assert_eq!(get_balance_hw(7), (7, 1));
    }

    /// The LLM firing form: the 56 MatMuls' [G,1,C,H=6,W=1] activation
    /// balances to 3x2, the two AffineReshapes land with the inferred
    /// GHNWC-class layout, and the output type is re-inferred from the
    /// balanced input.
    #[test]
    fn nce_matmul_balances_h_into_hw() {
        let (ctx, op, input) = ctx_with_matmul(6, 1);
        let mut ctx = ctx;
        let (orig_in_order, orig_out_order, orig_weights) = (
            ctx.value_type(input).order,
            ctx.value_type(ctx.op(op).results[0]).order,
            ctx.op(op).operands[1],
        );
        let pc = PassContext::default();
        AdjustForOptimizedLayersPass.run(&mut ctx, &pc).unwrap();
        let ars: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("VPU", "AffineReshape"))
            .collect();
        assert_eq!(ars.len(), 2, "the input + output AffineReshapes");
        let in_ar = ars
            .iter()
            .copied()
            .find(|&o| ctx.value_type(ctx.op(o).results[0]).shape.raw() == [2, 1, 64, 3, 2])
            .expect("the balanced input AR [2,1,64,3,2]");
        // the inferred output layout keeps the input's memory order
        assert_eq!(
            ctx.value_type(ctx.op(in_ar).results[0]).order,
            orig_in_order
        );
        // the new MatMul output is [G, N, OC, newH, newW]
        let mm = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("VPU", "NCE.MatMul"))
            .expect("the rebuilt matmul");
        assert_eq!(
            ctx.value_type(ctx.op(mm).results[0]).shape.raw(),
            [2, 1, 32, 3, 2]
        );
        assert_eq!(
            ctx.value_type(ctx.op(mm).results[0]).order,
            ctx.value_type(ctx.op(mm).operands[0]).order
        );
        // the out AR restores the original [2,1,32,6,1]
        let out_ar = ars
            .iter()
            .copied()
            .find(|&o| ctx.value_type(ctx.op(o).results[0]).shape.raw() == [2, 1, 32, 6, 1])
            .expect("the restoring output AR");
        assert_eq!(
            ctx.value_type(ctx.op(out_ar).results[0]).order,
            orig_out_order
        );
        // the dim mappings are the reference's literal
        // {{G},{N},{C},{H,W},{W}} / {{G},{N},{C},{H},{H,W}}
        let in_map = crate::vpux::dialect::ie::ar_dim_mapping(&ctx, in_ar).unwrap();
        assert_eq!(in_map, vec![vec![0], vec![1], vec![2], vec![3, 4], vec![4]]);
        let out_map = crate::vpux::dialect::ie::ar_dim_mapping(&ctx, out_ar).unwrap();
        assert_eq!(
            out_map,
            vec![vec![0], vec![1], vec![2], vec![3], vec![3, 4]]
        );
        // the weights operand is carried verbatim
        assert_eq!(ctx.op(mm).operands[1], orig_weights);
    }

    /// W != 1 declines (the "does not need balancing" arm) and H == 1
    /// declines — no ARs land.
    #[test]
    fn nce_matmul_declines_when_unbalanced() {
        for (h, w) in [(1, 1), (6, 2)] {
            let (mut ctx, _op, _input) = ctx_with_matmul(h, w);
            let pc = PassContext::default();
            AdjustForOptimizedLayersPass.run(&mut ctx, &pc).unwrap();
            let ars = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("VPU", "AffineReshape"))
                .count();
            assert_eq!(ars, 0, "h={h} w={w} declines");
        }
    }
}
