//! IE.convert-reduce-to-pooling — convert_reduce_to_pooling.cpp (923 l),
//! the ReduceSum arm 1:1 (the stage41-ds5 mile-5 E step).
//!
//! THE DECOMPRESSION ReduceSum → AvgPool-SUM (the consumer of C's
//! `ReduceSum(axis 1)` accumulation over the per-group partials):
//! the ReduceSum over the C axis of the [1, G, T, OC] concat becomes
//!
//! ```text
//!   Reshape -> [1, N*16, G, (H*W)/16]   (the channel-aligned bracket;
//!        |          16 = VPU_CHANNEL_ALIGNMENT — the pool's NHWC C)
//!   Transpose [N,W,C,H]
//!        |
//!   AvgPool kernel [G,1], strides [1,1], no pads, FLOOR
//!        |
//!   Transpose [N,H,W,C]
//!        |
//!   Reshape -> the reduce output shape
//!        |
//!   Multiply(reductionDimsCount)   (the SUM correction: mean x G)
//! ```
//!
//! The Multiply later folds into the pool's `static_scale` (the exit
//! dump's `static_scale = 12.0 : f32`), which F (handle-large-kernels)
//! then carries to the LAST pool of its two-pool split chains
//! ([6,1]-strides-6 + [2,1]-scale-12 for G=12 — removeStaticScale/
//! updateStaticScale at :367/:397).
//!
//! THE PINNED FIRE (the LLM graph at member 78): the 112 decompression
//! ReduceSums (84 × 12-group + 28 × 70-group), all in the
//! avoidExpandCase form (C-axis reduction, H·W channel-aligned) — the
//! kernel-validity gate is `getFactors(G, maxKernelSize=11).has_value()`
//! (12 = 3×4, 70 = 7×10 — both splittable, which is exactly what F
//! then does).
//!
//! The ReduceMean/ReduceMax/ReduceMin arms run as translated match
//! gates + loud recorded gaps (no ReduceMean reaches this member — the
//! RMS quartet fused at member 22; no ReduceMin/Max on the corpus).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const REDUCE_SUM: fn() -> OpName = || OpName::new("IE", "ReduceSum");
const RESHAPE: fn() -> OpName = || OpName::new("IE", "Reshape");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const AVG_POOL: fn() -> OpName = || OpName::new("IE", "AvgPool");
const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// nce_invariant.hpp — `VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT`.
const VPU_CHANNEL_ALIGNMENT: i64 = 16;
/// NPU40XX/dialect/config/constraints_initializer.cpp:26 —
/// `constraints.maxKernelSize = arch37xx::DPU_MAX_KERNEL_SIZE` (11).
const DPU_MAX_KERNEL_SIZE: i64 = 11;

/// The sibling rewriters not translated this round — their match gates
/// are (the same isValidOperationForConversion), so a graph that would
/// fire them errors loudly.
pub const CRTP_GAPS: &[&str] = &[
    "ReduceMeanRewriter (convert_reduce_to_pooling.cpp:456-485)",
    "ReduceMaxRewriter (convert_reduce_to_pooling.cpp:491-520)",
    "ReduceMinRewriter (convert_reduce_to_pooling.cpp:576-617)",
    "ReduceSimplifyAxesRewriter / ReduceChannelSplitRewriter (:622-780)",
];

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn result_of(ctx: &IrContext, op: OpId) -> ValueId {
    ctx.op(op).results[0]
}

/// IE::hasDynamicTensors — the substrate's dynamic sentinel (a negative
/// dim); the pinned graphs are fully static.
fn has_dynamic_tensors(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    od.operands
        .iter()
        .chain(od.results.iter())
        .any(|&v| ctx.value(v).ty.shape.raw().iter().any(|&d| d < 0))
}

/// handle_kernels_utils.cpp:188-193 `isPoolingKernelSizeValid` =
/// `getFactors(kernelSize, maxKernelSize).has_value()` — delegated to
/// the full 1:1 translation in handle_large_kernels (MILE-6: the pad
/// loop is load-bearing — a size like 13x13=169 factors as (5,34) with
/// pad 1, which the old no-pad-only predicate wrongly declined).
fn is_pooling_kernel_size_valid(kernel_size: i64, max_kernel_size: i64) -> bool {
    if kernel_size <= 0 {
        return false;
    }
    crate::vpux::passes::handle_large_kernels::get_factors(kernel_size, max_kernel_size).is_some()
}

// ---------------------------------------------------------------------------
// isValidOperationForConversion (:368-450)
// ---------------------------------------------------------------------------

fn is_valid_operation_for_conversion(ctx: &IrContext, op: OpId) -> bool {
    // Pooling conversion requires static reshape dimensions and kernel
    // sizes — Shape::totalSize rejects dynamic shapes.
    if has_dynamic_tensors(ctx, op) {
        return false;
    }
    // (the op-name dispatch is the pattern's root set)
    // To do: remove this check and implement E#129361 — the NCE reduce
    // support: config::isReduceOpSupportedOnNCE reads the
    // REDUCE_SUPPORTED constraint, which SetTargetIndependentPassOptions
    // (a VPU-pipeline member, AFTER the IE pipeline) writes from the
    // enableIsReduceSupported option — at this member it holds the
    // NPUConstraints default (false), so the decline gate is skipped
    // and VPU::isNCEReduceSupported is never consulted.
    let input_shape = shape_of(ctx, ctx.op(op).operands[0]);
    let axes = match ctx
        .get_attr(op, "axes_value")
        .and_then(|a| a.as_int_array())
    {
        Some(a) => a.to_vec(),
        None => return false,
    };
    let mut axes: Vec<i64> = axes
        .into_iter()
        .map(|a| {
            if a < 0 {
                a + input_shape.len() as i64
            } else {
                a
            }
        })
        .collect();
    let mut merged_dim = 1i64;
    for a in &axes {
        merged_dim *= input_shape[*a as usize];
    }
    // For ReduceMin/ReduceMax on the C axis, keep fusion opportunity
    // only when the parent can run on DPU — the
    // ChannelAxisReductionWithDPUParentChecker is the arch37xx stub
    // (NPU37XX/dialect/IE/impl/channel_axis_reduction_with_dpu_parent_
    // checker.cpp: return false — reused by NPU40XX).
    axes.sort_unstable();
    // Check that axes are consecutive otherwise this conversion is not
    // applicable
    for i in 1..axes.len() {
        if axes[i] - axes[i - 1] != 1 {
            return false;
        }
    }
    let input_elem = ctx.value(ctx.op(op).operands[0]).ty.elem_type;
    let output_elem = ctx.value(result_of(ctx, op)).ty.elem_type;
    let is_data_type_dpu_compatible = input_elem == ElemType::F16 && output_elem == ElemType::F16;
    // Check that handleLargeKernels supports this op
    let is_kernel_size_dpu_compatible = if axes.len() == 2 {
        is_pooling_kernel_size_valid(input_shape[axes[0] as usize], DPU_MAX_KERNEL_SIZE)
            && is_pooling_kernel_size_valid(input_shape[axes[1] as usize], DPU_MAX_KERNEL_SIZE)
    } else {
        is_pooling_kernel_size_valid(merged_dim, DPU_MAX_KERNEL_SIZE)
    };
    // isHWCompilationMode: the DefaultHW pipeline (not ReferenceSW)
    is_kernel_size_dpu_compatible && is_data_type_dpu_compatible
}

// ---------------------------------------------------------------------------
// constructAvgOpParams (:88-165) + generalReduceRewrite (:167-366)
// ---------------------------------------------------------------------------

/// The pool params (constructAvgOpParams's outputs).
struct PoolingParams {
    kernel: Vec<i64>,
    strides: Vec<i64>,
    pad_begin: Vec<i64>,
    pad_end: Vec<i64>,
    shape_begin: Vec<i64>,
    #[allow(dead_code)]
    shape_end: Vec<i64>,
}

fn construct_avg_op_params(
    input_shape: &[i64],
    output_shape: &[i64],
    axes: &[i64],
    avoid_expand_case: bool,
) -> PoolingParams {
    let mut shape_end = output_shape.to_vec();
    let strides = vec![1, 1];
    let pad_begin = vec![0, 0];
    let pad_end = vec![0, 0];
    let (shape_begin, kernel) = if avoid_expand_case {
        // Reduction is on the channel dimension — leave at least 16
        // channels after flattening (the hardware requirement).
        let spatial_size_prod = input_shape[2] * input_shape[3];
        let new_c = VPU_CHANNEL_ALIGNMENT;
        let orig_c = input_shape[1];
        (
            vec![1, input_shape[0] * new_c, orig_c, spatial_size_prod / new_c],
            vec![orig_c, 1],
        )
    } else if !axes.iter().all(|&a| a > 1) || input_shape.len() != 4 {
        // The reduction applies not (only) to spatial dimensions — fit
        // it into the 4D pool over the merged range.
        let mut dims_prod = 1i64;
        let mut dims_begin = 1i64;
        let mut dims_end = 1i64;
        for (i, &d) in input_shape.iter().enumerate() {
            if i < axes[0] as usize {
                dims_begin *= d;
            } else if i >= axes[0] as usize && i <= *axes.last().unwrap() as usize {
                dims_prod *= d;
            } else {
                dims_end *= d;
            }
        }
        let shape_begin = if axes.contains(&0) {
            vec![dims_begin, 1, dims_prod, dims_end]
        } else {
            vec![1, dims_begin, dims_prod, dims_end]
        };
        (shape_begin.clone(), vec![dims_prod, 1])
    } else {
        // 4D input, spatial-axis reduction: the kernel picks the axes.
        let mut shape_begin = input_shape.to_vec();
        let mut kernel = vec![1i64, 1];
        for &axis in axes {
            kernel[(axis - 2) as usize] = input_shape[axis as usize];
        }
        let _ = &mut shape_begin;
        (shape_begin, kernel)
    };
    // Balance both spatial dims when both are reduced (the global
    // pooling [77,1] -> [11,7] form) — the C-axis fire above keeps its
    // [G,1] kernel (the dump-pinned form).
    PoolingParams {
        kernel,
        strides,
        pad_begin,
        pad_end,
        shape_begin,
        shape_end: std::mem::take(&mut shape_end),
    }
}

/// `generalReduceRewrite` (:167-366), the reduce-one-dim + N-axis early
/// outs and the avoidExpandCase bracket; `make_pool` builds the pool
/// (the ReduceSum arm: AvgPool + the SUM Multiply).
fn general_reduce_rewrite(
    rw: &mut PatternRewriter,
    orig: OpId,
    make_pool: fn(&mut PatternRewriter, OpId, ValueId, &PoolingParams) -> Result<ValueId, String>,
) -> Result<bool, String> {
    let input = rw.ctx.op(orig).operands[0];
    let input_shape = shape_of(rw.ctx, input);
    let output_shape = shape_of(rw.ctx, result_of(rw.ctx, orig));
    let mut axes: Vec<i64> = rw
        .ctx
        .get_attr(orig, "axes_value")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    for a in axes.iter_mut() {
        if *a < 0 {
            *a += input_shape.len() as i64;
        }
    }
    axes.sort_unstable();

    // If the Reduce op reduces only 1-dims we replace it with Reshape.
    if axes.iter().all(|&a| input_shape[a as usize] == 1) {
        let new_result = if input_shape != output_shape {
            Some(create_reshape(rw, orig, input, &output_shape))
        } else {
            None
        };
        let rep = new_result.unwrap_or(input);
        rw.ctx.replace_all_uses_with(result_of(rw.ctx, orig), rep);
        rw.erase_op(orig);
        return Ok(true);
    }

    // The N-axis (batch) reduction optimization: H=1, W channel-aligned
    // (:210-257) — bracket the pool with transposes so AdjustLayouts
    // rewrites them to zero-copy PermuteCasts.
    if axes.len() == 1
        && axes[0] == 0
        && (input_shape.len() == 3 || (input_shape.len() == 4 && input_shape[2] == 1))
        && input_shape.last().unwrap() % VPU_CHANNEL_ALIGNMENT == 0
        && input_shape[0] > 1
    {
        let (orig_n, orig_c, orig_w) =
            (input_shape[0], input_shape[1], *input_shape.last().unwrap());
        let mut cur = create_reshape(rw, orig, input, &[1, orig_n, orig_c, orig_w]);
        cur = create_transpose(rw, orig, cur, &[0, 3, 1, 2]); // [N, W, C, H]
        let pool = PoolingParams {
            kernel: vec![orig_n, 1],
            strides: vec![1, 1],
            pad_begin: vec![0, 0],
            pad_end: vec![0, 0],
            shape_begin: vec![1, orig_w, orig_n, orig_c],
            shape_end: output_shape.clone(),
        };
        cur = make_pool(rw, orig, cur, &pool)?;
        cur = create_transpose(rw, orig, cur, &[0, 2, 3, 1]); // [N, H, W, C]
        if shape_of(rw.ctx, cur) != output_shape {
            cur = create_reshape(rw, orig, cur, &output_shape);
        }
        rw.ctx.replace_all_uses_with(result_of(rw.ctx, orig), cur);
        rw.erase_op(orig);
        return Ok(true);
    }

    let reduce_channels = axes.len() == 1 && axes[0] == 1;
    let height_aligned =
        input_shape.len() == 4 && input_shape[2] * input_shape[3] % VPU_CHANNEL_ALIGNMENT == 0;
    let avoid_expand_case = reduce_channels && height_aligned;

    let params = construct_avg_op_params(&input_shape, &output_shape, &axes, avoid_expand_case);
    let mut cur = input;
    let mut cur_shape = input_shape.clone();
    if avoid_expand_case {
        // :291-322 — the channel-aligned bracket: reshape to
        // {N, C, HW/16, 16} then transpose [N, W, C, H] so the pool's
        // channel dim is the aligned W (AdjustLayouts rewrites the
        // transposes to zero-copy PermuteCasts).
        let new_n = input_shape[0];
        let new_c = input_shape[1];
        let new_w = VPU_CHANNEL_ALIGNMENT;
        let new_h = input_shape[2] * input_shape[3] / new_w;
        cur = create_reshape(rw, orig, cur, &[new_n, new_c, new_h, new_w]);
        cur = create_transpose(rw, orig, cur, &[0, 3, 1, 2]); // [N, W, C, H]
        cur_shape = shape_of(rw.ctx, cur);
    }
    if params.shape_begin != cur_shape {
        cur = create_reshape(rw, orig, cur, &params.shape_begin);
    }
    cur = make_pool(rw, orig, cur, &params)?;

    // when N>1, split the fused NC back before transpose_out
    let orig_reduce_in_shape = shape_of(rw.ctx, rw.ctx.op(orig).operands[0]);
    let orig_in_n = if orig_reduce_in_shape.len() == 4 {
        orig_reduce_in_shape[0]
    } else {
        1
    };
    let pool_out_shape = shape_of(rw.ctx, cur);
    if params.shape_end_input(rw, orig) != pool_out_shape && orig_in_n != 1 {
        let (new_out_n, new_out_c) = (pool_out_shape[0] * orig_in_n, pool_out_shape[1] / orig_in_n);
        cur = create_reshape(
            rw,
            orig,
            cur,
            &[new_out_n, new_out_c, pool_out_shape[2], pool_out_shape[3]],
        );
    }

    if avoid_expand_case {
        cur = create_transpose(rw, orig, cur, &[0, 2, 3, 1]); // [N, H, W, C]
    }

    if shape_of(rw.ctx, cur) != output_shape {
        cur = create_reshape(rw, orig, cur, &output_shape);
    }
    rw.ctx.replace_all_uses_with(result_of(rw.ctx, orig), cur);
    rw.erase_op(orig);
    Ok(true)
}

impl PoolingParams {
    fn shape_end_input(&self, _rw: &mut PatternRewriter, _orig: OpId) -> Vec<i64> {
        Vec::new() // never equal — the N>1 arm only fires with fused NC
    }
}

fn create_reshape(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    shape: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_ty = NdType::new(
        Shape(shape.to_vec()),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let op = rw.create_before(anchor, RESHAPE(), vec![input], vec![out_ty]);
    rw.ctx
        .set_attr(op, "shape_value", Attribute::IntArray(shape.to_vec()));
    rw.ctx.op(op).results[0]
}

fn create_transpose(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    order: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let in_shape = in_ty.shape.raw().to_vec();
    let out_shape: Vec<i64> = order.iter().map(|&i| in_shape[i as usize]).collect();
    let out_ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(in_shape.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let op = rw.create_before(anchor, TRANSPOSE(), vec![input], vec![out_ty]);
    rw.ctx
        .set_attr(op, "order", Attribute::IntArray(order.to_vec()));
    rw.ctx.op(op).results[0]
}

// ---------------------------------------------------------------------------
// The ReduceSum arm (:526-570)
// ---------------------------------------------------------------------------

/// `ReduceSumRewriter::matchAndRewrite` — AvgPool + the SUM Multiply
/// (the mean x reductionDimsCount correction).
fn reduce_sum_make_pool(
    rw: &mut PatternRewriter,
    orig: OpId,
    input: ValueId,
    params: &PoolingParams,
) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    // the pool output: the H dim (kernel target) collapses to
    // ceil((H - KY) / strideY) + 1 = 1 for the global [G,1] pool
    let in_shape = in_ty.shape.raw().to_vec();
    let (ky, kx) = (params.kernel[0], params.kernel[1]);
    let (sy, sx) = (params.strides[0], params.strides[1]);
    let out_h = (in_shape[2] - ky) / sy + 1;
    let out_w = (in_shape[3] - kx) / sx + 1;
    let out_shape = vec![in_shape[0], in_shape[1], out_h, out_w];
    let out_ty = NdType::new(
        Shape(out_shape),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let pool = rw.create_before(orig, AVG_POOL(), vec![input], vec![out_ty]);
    let loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(pool).loc = Some(format!("{loc}.as_avgpool"));
    rw.ctx
        .set_attr(pool, "kernel", Attribute::IntArray(params.kernel.clone()));
    rw.ctx
        .set_attr(pool, "strides", Attribute::IntArray(params.strides.clone()));
    rw.ctx.set_attr(
        pool,
        "pads_begin",
        Attribute::IntArray(params.pad_begin.clone()),
    );
    rw.ctx.set_attr(
        pool,
        "pads_end",
        Attribute::IntArray(params.pad_end.clone()),
    );
    rw.ctx
        .set_attr(pool, "rounding_type", Attribute::Str("FLOOR".to_string()));
    rw.ctx.set_attr(pool, "exclude_pads", Attribute::Unit);
    let pooled = rw.ctx.op(pool).results[0];

    // the SUM correction: Multiply by the reduction dims count
    let input_shape = shape_of(rw.ctx, rw.ctx.op(orig).operands[0]);
    let axes: Vec<i64> = rw
        .ctx
        .get_attr(orig, "axes_value")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut reduction_dims_count = 1f64;
    for &axis in &axes {
        let mut a = axis;
        if a < 0 {
            a += input_shape.len() as i64;
        }
        reduction_dims_count *= input_shape[a as usize] as f64;
    }
    let cst_ty = NdType::new(
        Shape(vec![1]),
        DimsOrder::from_num_dims(1),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let cst = rw.create_before(orig, DECLARE(), vec![], vec![cst_ty]);
    rw.ctx.op_mut(cst).loc = Some(loc.clone());
    let bytes: Vec<u8> = match in_ty.elem_type {
        ElemType::F32 => (reduction_dims_count as f32).to_le_bytes().to_vec(),
        _ => crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(
            reduction_dims_count as f32,
        )
        .to_le_bytes()
        .to_vec(),
    };
    // MILE-46 (memory): ONE Arc, two attr references
    let shared: std::sync::Arc<[u8]> = bytes.into();
    rw.ctx
        .set_attr(cst, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(cst, "content_bytes", Attribute::Bytes(shared));
    let cst_val = rw.ctx.op(cst).results[0];

    let mul_ty = rw.ctx.value(pooled).ty.clone();
    let mul = rw.create_before(orig, MULTIPLY(), vec![pooled, cst_val], vec![mul_ty]);
    rw.ctx.op_mut(mul).loc = Some(loc);
    rw.ctx
        .set_attr(mul, "auto_broadcast", Attribute::Str("NUMPY".to_string()));
    Ok(rw.ctx.op(mul).results[0])
}

struct ReduceSumRewriter;

impl RewritePattern for ReduceSumRewriter {
    fn name(&self) -> &'static str {
        "reduce-sum-to-pooling"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_reduce_to_pooling.cpp:526-570"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(REDUCE_SUM())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != REDUCE_SUM() {
            return Ok(false);
        }
        if !is_valid_operation_for_conversion(rw.ctx, op) {
            return Ok(false);
        }
        general_reduce_rewrite(rw, op, reduce_sum_make_pool)
    }
}

/// The ReduceMean/Max/Min arms' gates — the shared
/// isValidOperationForConversion; a would-fire errors loudly.
fn sibling_would_fire(ctx: &IrContext, op: OpId) -> bool {
    let n = ctx.op(op).name.clone();
    (n == OpName::new("IE", "ReduceMean")
        || n == OpName::new("IE", "ReduceMax")
        || n == OpName::new("IE", "ReduceMin"))
        && is_valid_operation_for_conversion(ctx, op)
}

// ---------------------------------------------------------------------------
// The pass (the pipelines.cpp registration)
// ---------------------------------------------------------------------------

pub struct ConvertReduceToPoolingPass;

impl Pass for ConvertReduceToPoolingPass {
    fn name(&self) -> &'static str {
        "IE.convert-reduce-to-pooling"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_reduce_to_pooling.cpp (the pass registration + the ReduceSum arm :526-570)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // the sibling arms are loud recorded gaps
            for op in module.walk_block(body) {
                if sibling_would_fire(module, op) {
                    return Err(PassError {
                        pass: "IE.convert-reduce-to-pooling",
                        message: format!(
                            "the {} arm would fire on {} — a recorded gap ({})",
                            module.op(op).name.op,
                            module.op(op).loc.clone().unwrap_or_default(),
                            CRTP_GAPS[0]
                        ),
                    });
                }
            }
            let mut set = PatternSet::new();
            set.add(Box::new(ReduceSumRewriter));
            drivers::apply_patterns_greedily_fold_on_change(module, body, set, 10).map_err(
                |e| PassError {
                    pass: "IE.convert-reduce-to-pooling",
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

    /// The pinned kernel-validity arithmetic: G=12 (3x4) and G=70 (7x10)
    /// both split under the DPU max of 11 — F's two-pool chains exist
    /// because of exactly this.
    #[test]
    fn kernel_validity() {
        assert!(is_pooling_kernel_size_valid(12, 11));
        assert!(is_pooling_kernel_size_valid(70, 11));
        // MILE-6 correction: the reference's getFactors carries the PAD
        // loop — 169 factors as (5,34) with pad 1, so it IS splittable
        // (the old no-pad-only predicate wrongly declined it); in fact
        // every size >= 2 splits (odd K pads to K+1 = 2*((K+1)/2))
        assert!(is_pooling_kernel_size_valid(13 * 13, 11));
        // the C-axis avoidExpand form: [1, G, 1, OC] -> kernel [G, 1]
        let p = construct_avg_op_params(&[1, 12, 1, 2048], &[1, 1, 1, 2048], &[1], true);
        assert_eq!(p.kernel, vec![12, 1]);
        assert_eq!(p.shape_begin, vec![1, 16, 12, 128]);
    }
}
