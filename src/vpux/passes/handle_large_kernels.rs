//! IE.handle-large-kernels — handle_large_kernels.cpp (2104 l), the
//! mile-6 F step: the GeneralPoolingBase split (the two-pool chains the
//! decompression AvgPools [G,1] become — [6,1]-strides-6 + [2,1] for
//! G=12, [7,1] + [10,1] for G=70).
//!
//! TRANSLATED 1:1 this round:
//! - `IE/utils/handle_kernels_utils.cpp` IN FULL (getFactors/
//!   checkFactors/getFactorsWithLimitation/calculateKernelsInfo/
//!   hasSupportedKernels — the same size math convert-reduce-to-pooling's
//!   `is_pooling_kernel_size_valid` predicate summarizes);
//! - `GeneralPoolingBaseRewriter` (:238-471): isLegalGeneralPoolingOp,
//!   mappingNewOp (the clone + attr override + output re-inference),
//!   createFirstSplitOp (:342-378), createSecondSplitOp (:380-411),
//!   the matchAndRewrite driver (:413-471) with the padding gate;
//! - `GeneralAvgPoolRewriter` (:474-562): removeStaticScale/
//!   updateStaticScale (:487-509 — the static_scale contract: only the
//!   LAST pool of a cascade keeps it) + handlePoolWithPadding (the
//!   GroupConv-with-weightsScaleVal form, :511-562);
//! - `GeneralMaxPoolRewriter` (:565-640): the Slice+Concat padding form;
//! - `OverlappedMaxPoolRewriter` (:642-770);
//! - `SliceLargeKernelAvgPoolRewriter` (:1103-1310): the explicit-pad +
//!   sub-AvgPool + Add accumulation form with the per-sub static_scale
//!   correction ((subKY*subKX)/(KY*KX)*origScale).
//!
//! RECORDED GAPS (loud on fire — the conv-side rewriters; no corpus conv
//! carries KY/KX > maxKernelSize=11 — the FC-route convs are all 1x1, so
//! the gates below decline everything and a would-fire errors naming the
//! gap): PadLargeKernelRewriter (:777-1010), SliceLargeConvRewriter
//! (:1012-1097), ReshapeLargeConvRewriter (:1312-1690),
//! SliceLargePrimeKernelRewriter (:1692-1800), ReshapeGlobalConvRewriter
//! (:1802-1861), LargeKernelConvToSpaceToDepthRewriter (:1940-2065).
//!
//! Pinned positions: buildSplitLargeOpsPipeline member 4
//! (IE/transforms/pipelines.cpp:465) AND buildHandleHyperParametersPipeline
//! member 4 (:513) — the pass runs TWICE; the second site sees the pools
//! the first site already split (kernels within limits → no fire).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// NPU40XX `config::getNPUConstraints().maxKernelSize` = arch37xx
/// DPU_MAX_KERNEL_SIZE = 11 (constraints_initializer.cpp:26).
const MAX_KERNEL_SIZE: i64 = 11;
/// nce_invariant.hpp `VPU::NCEInvariant::MAX_STRIDE` (8).
const MAX_STRIDE: i64 = 8;

pub const CONV_REWRITER_GAPS: &[&str] = &[
    "PadLargeKernelRewriter (handle_large_kernels.cpp:777-1010)",
    "SliceLargeConvRewriter (:1012-1097)",
    "ReshapeLargeConvRewriter (:1312-1690)",
    "SliceLargePrimeKernelRewriter (:1692-1800)",
    "ReshapeGlobalConvRewriter (:1802-1861)",
    "LargeKernelConvToSpaceToDepthRewriter (:1940-2065)",
];

// ---------------------------------------------------------------------------
// IE/utils/handle_kernels_utils.cpp
// ---------------------------------------------------------------------------

/// utils/factors.hpp `vpux::Factors` (first <= second by construction
/// here: the factor search runs from the limit DOWN).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Factors {
    pub first: i64,
    pub second: i64,
}

/// handle_kernels_utils.hpp `IE::FactorsInfo`.
#[derive(Clone, Copy, Debug)]
pub struct FactorsInfo {
    pub factors: Factors,
    pub pad_value: i64,
}

/// handle_kernels_utils.hpp `IE::KernelsInfo`.
#[derive(Clone, Debug)]
pub struct KernelsInfo {
    pub first_kernel: [i64; 2],
    pub second_kernel: [i64; 2],
    pub pad_begin: [i64; 2],
    pub pad_end: [i64; 2],
}

/// handle_kernels_utils.cpp:135-147 `checkFactors`.
fn check_factors(factors: &Factors, kernel_size: i64, max_kernel_size: i64) -> bool {
    let has_zero_factors = factors.first == 0 || factors.second == 0;
    let factor_less_than_kernel_size = factors.first * factors.second < kernel_size;
    let is_illegal_first_factor = factors.first > max_kernel_size;
    let has_bad_factors = factors.first * factors.second > (kernel_size + factors.first / 2);
    !(has_zero_factors
        || factor_less_than_kernel_size
        || is_illegal_first_factor
        || has_bad_factors)
}

/// handle_kernels_utils.cpp:151-160 `getFactorsWithLimitation`.
pub fn get_factors_with_limitation(val: i64, limit: i64) -> Option<Factors> {
    if val <= limit {
        return Some(Factors {
            first: val,
            second: 1,
        });
    }
    for factor in (2..=limit).rev() {
        if val % factor == 0 {
            return Some(Factors {
                first: factor,
                second: val / factor,
            });
        }
    }
    None
}

/// handle_kernels_utils.cpp:162-164 `getFactorsAroundWithLimitation`.
fn get_factors_around_with_limitation(val: i64, around_val: i64, limit: i64) -> Option<Factors> {
    get_factors_with_limitation(val + around_val, limit)
}

/// handle_kernels_utils.cpp:166-186 `getFactors` — the per-axis size
/// split (factors + the pad needed to make the product reach the size).
pub fn get_factors(kernel_size: i64, max_kernel_size: i64) -> Option<FactorsInfo> {
    // :169 — the limit is the smaller of MAX_KERNEL_SIZE and MAX_STRIDE
    let limit = max_kernel_size.min(MAX_STRIDE);
    if kernel_size <= max_kernel_size {
        return Some(FactorsInfo {
            factors: Factors {
                first: kernel_size,
                second: 1,
            },
            pad_value: 0,
        });
    }
    let factors = get_factors_with_limitation(kernel_size, limit);
    if let Some(f) = factors {
        if check_factors(&f, kernel_size, max_kernel_size) {
            return Some(FactorsInfo {
                factors: f,
                pad_value: 0,
            });
        }
    }
    // :177-185 — pad up until a factorization passes
    let mut pad_value = 1;
    while pad_value < kernel_size {
        if let Some(f) = get_factors_around_with_limitation(kernel_size, pad_value, limit) {
            if check_factors(&f, kernel_size, max_kernel_size) {
                return Some(FactorsInfo {
                    factors: f,
                    pad_value,
                });
            }
        }
        pad_value += 1;
    }
    None
}

/// handle_kernels_utils.cpp:188-193 `hasSupportedKernels`.
pub fn has_supported_kernels(ky: i64, kx: i64, max_kernel_size: i64) -> bool {
    ky <= max_kernel_size && kx <= max_kernel_size
}

/// handle_kernels_utils.cpp:23-73 `calculateKernelsInfo` — the per-axis
/// FactorsInfo pair (firstKernel, secondKernel, padBegin=0, padEnd).
pub fn calculate_kernels_info(orig_kernel: &[i64; 2], max_kernel_size: i64) -> Option<KernelsInfo> {
    let (ky, kx) = (orig_kernel[0], orig_kernel[1]);
    // :26-49 getPerAxisFactorsInfo (the log traces dropped — emptyLogCb
    // class)
    let factors_info_at_y = get_factors(ky, max_kernel_size)?;
    let factors_info_at_x = get_factors(kx, max_kernel_size)?;
    Some(KernelsInfo {
        first_kernel: [
            factors_info_at_y.factors.first,
            factors_info_at_x.factors.first,
        ],
        second_kernel: [
            factors_info_at_y.factors.second,
            factors_info_at_x.factors.second,
        ],
        pad_begin: [0, 0],
        pad_end: [factors_info_at_y.pad_value, factors_info_at_x.pad_value],
    })
}

// ---------------------------------------------------------------------------
// The shared attr/shape readers
// ---------------------------------------------------------------------------

fn int_array_attr(ctx: &IrContext, op: OpId, key: &str) -> Vec<i64> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default()
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn input_of(ctx: &IrContext, op: OpId) -> ValueId {
    ctx.op(op).operands[0]
}

/// The pool op kinds GeneralPoolingBaseRewriter is instantiated over
/// (the CRTP ConcreteOp parameter).
#[derive(Clone, Copy, PartialEq)]
enum PoolKind {
    Avg,
    Max,
}

impl PoolKind {
    fn op_name(self) -> OpName {
        match self {
            PoolKind::Avg => OpName::new("IE", "AvgPool"),
            PoolKind::Max => OpName::new("IE", "MaxPool"),
        }
    }
}

/// `IE::AvgPoolOp::inferReturnTypes` → `vpux::inferAvgPoolOutputShape`
/// (utils/infer_output_shape.cpp:207-235 — the ov::op::v1::AvgPool shape
/// rule, FLOOR rounding on static shapes = integer division).
fn infer_pool_output_shape(
    in_shape: &[i64],
    kernel: &[i64; 2],
    strides: &[i64; 2],
    pads_begin: &[i64; 2],
    pads_end: &[i64; 2],
) -> Vec<i64> {
    let out_h = (in_shape[2] + pads_begin[0] + pads_end[0] - kernel[0]) / strides[0] + 1;
    let out_w = (in_shape[3] + pads_begin[1] + pads_end[1] - kernel[1]) / strides[1] + 1;
    vec![in_shape[0], in_shape[1], out_h, out_w]
}

// ---------------------------------------------------------------------------
// GeneralPoolingBaseRewriter (handle_large_kernels.cpp:238-471)
// ---------------------------------------------------------------------------

/// :305-340 `isLegalGeneralPoolingOp` — TRUE means "leave the op alone"
/// (the reference returns failure from matchAndRewrite).
fn is_legal_general_pooling_op(ctx: &IrContext, op: OpId) -> bool {
    let in_shape = shape_of(ctx, input_of(ctx, op));
    if in_shape.len() != 4 {
        // :311-313
        return true;
    }
    let kernel = int_array_attr(ctx, op, "kernel");
    let strides = int_array_attr(ctx, op, "strides");
    if has_supported_kernels(kernel[0], kernel[1], MAX_KERNEL_SIZE) {
        // :321-323
        return true;
    }
    // :327-337 — no data overlap: global pooling or stride == kernel
    let is_data_has_overlapped = |kernel_idx: usize, act_idx: usize, stride_idx: usize| {
        kernel[kernel_idx] < in_shape[act_idx] && kernel[kernel_idx] != strides[stride_idx]
    };
    if is_data_has_overlapped(0, 2, 0) || is_data_has_overlapped(1, 3, 1) {
        // :338-340
        return true;
    }
    false
}

/// :285-303 `mappingNewOp` — clone the orig pool with `input` as its
/// operand, override the four attrs, re-infer the output type.
fn mapping_new_op(
    rw: &mut PatternRewriter,
    orig: OpId,
    kind: PoolKind,
    input: ValueId,
    kernel: &[i64; 2],
    pad_begin: &[i64; 2],
    pad_end: &[i64; 2],
    strides: &[i64; 2],
    loc_suffix: &str,
) -> OpId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let in_shape = in_ty.shape.raw().to_vec();
    let out_shape = infer_pool_output_shape(&in_shape, kernel, strides, pad_begin, pad_end);
    let out_ty = NdType::new(
        Shape(out_shape),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let new_op = rw.create_before(orig, kind.op_name(), vec![input], vec![out_ty]);
    // the clone carries every attr of orig (mlir clone + IRMapping)
    let attrs = rw.ctx.op(orig).attrs.clone();
    rw.ctx.op_mut(new_op).attrs = attrs;
    let loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new_op).loc = Some(format!("{loc}.{loc_suffix}"));
    // :296-301 — the four overrides
    rw.ctx
        .set_attr(new_op, "kernel", Attribute::IntArray(kernel.to_vec()));
    rw.ctx.set_attr(
        new_op,
        "pads_begin",
        Attribute::IntArray(pad_begin.to_vec()),
    );
    rw.ctx
        .set_attr(new_op, "pads_end", Attribute::IntArray(pad_end.to_vec()));
    rw.ctx
        .set_attr(new_op, "strides", Attribute::IntArray(strides.to_vec()));
    new_op
}

/// :487-497 `GeneralAvgPoolRewriter::removeStaticScale` — only the LAST
/// pool of a cascade keeps the static_scale.
fn remove_static_scale_avg(ctx: &mut IrContext, op: OpId) {
    ctx.op_mut(op).attrs.remove("static_scale");
}

/// :499-509 `GeneralAvgPoolRewriter::updateStaticScale` — the second
/// split op inherits the ORIGINAL's static_scale.
fn update_static_scale_avg(ctx: &mut IrContext, orig: OpId, new_op: OpId) {
    if let Some(a) = ctx.op(orig).attrs.get("static_scale").cloned() {
        ctx.set_attr(new_op, "static_scale", a);
    }
}

/// :511-515 / :600-604 — the MaxPool halves THROW on an unexpected
/// static_scale (the reference's VPUX_THROW_WHEN).
fn max_pool_no_static_scale(ctx: &IrContext, op: OpId, what: &str) -> Result<(), String> {
    if ctx.get_attr(op, "static_scale").is_some() {
        return Err(format!(
            "Unexpected static_scale attribute on IE.MaxPool ({what}, \
             handle_large_kernels.cpp:600-604)"
        ));
    }
    Ok(())
}

/// :342-378 `createFirstSplitOp`.
#[allow(clippy::too_many_arguments)]
fn create_first_split_op(
    rw: &mut PatternRewriter,
    orig: OpId,
    kind: PoolKind,
    info: &KernelsInfo,
) -> Result<ValueId, String> {
    let first_kernel = info.first_kernel;
    let mut first_pad_end = [
        int_array_attr(rw.ctx, orig, "pads_end")[0],
        int_array_attr(rw.ctx, orig, "pads_end")[1],
    ];
    first_pad_end[0] += info.pad_end[0]; // Bottom
    first_pad_end[1] += info.pad_end[1]; // Right
    let first_pad_begin = [
        int_array_attr(rw.ctx, orig, "pads_begin")[0],
        int_array_attr(rw.ctx, orig, "pads_begin")[1],
    ];
    // :354-370 getStrides — global pooling takes stride 1, else stride
    // equal to the kernel size
    let in_shape = shape_of(rw.ctx, input_of(rw.ctx, orig));
    let mut strides = [1i64, 1];
    if first_kernel[0] != (in_shape[2] + first_pad_begin[0] + first_pad_end[0]) {
        strides[0] = first_kernel[0];
    }
    if first_kernel[1] != (in_shape[3] + first_pad_begin[1] + first_pad_end[1]) {
        strides[1] = first_kernel[1];
    }
    let first_op = mapping_new_op(
        rw,
        orig,
        kind,
        input_of(rw.ctx, orig),
        &first_kernel,
        &first_pad_begin,
        &first_pad_end,
        &strides,
        "first_split",
    );
    // :375-377 — remove static_scale from the first split
    match kind {
        PoolKind::Avg => remove_static_scale_avg(rw.ctx, first_op),
        PoolKind::Max => max_pool_no_static_scale(rw.ctx, first_op, "removeStaticScale")?,
    }
    Ok(rw.ctx.op(first_op).results[0])
}

/// :380-411 `createSecondSplitOp`.
fn create_second_split_op(
    rw: &mut PatternRewriter,
    orig: OpId,
    kind: PoolKind,
    input: ValueId,
    info: &KernelsInfo,
) -> Result<ValueId, String> {
    let second_in_shape = shape_of(rw.ctx, input);
    let second_kernel = info.second_kernel;
    // :385-387 — global over the dim ⇒ stride 1, else stride = kernel
    let global_over_h = second_in_shape[2] == second_kernel[0];
    let global_over_w = second_in_shape[3] == second_kernel[1];
    let strides = [
        if global_over_h { 1 } else { second_kernel[0] },
        if global_over_w { 1 } else { second_kernel[1] },
    ];
    let second_op = mapping_new_op(
        rw,
        orig,
        kind,
        input,
        &second_kernel,
        &[0, 0],
        &[0, 0],
        &strides,
        "second_split",
    );
    // :409-411 — the second split retains/updates the static_scale
    match kind {
        PoolKind::Avg => update_static_scale_avg(rw.ctx, orig, second_op),
        PoolKind::Max => max_pool_no_static_scale(rw.ctx, orig, "updateStaticScale")?,
    }
    Ok(rw.ctx.op(second_op).results[0])
}

/// :511-562 `GeneralAvgPoolRewriter::handlePoolWithPadding` — the
/// GroupConv-with-uniform-weights form (avg accuracy: the pad must not
/// change the denominator).
#[allow(clippy::too_many_arguments)]
fn handle_pool_with_padding_avg(rw: &mut PatternRewriter, orig: OpId) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input_of(rw.ctx, orig)).ty.clone();
    let in_shape = in_ty.shape.raw().to_vec();
    let out_shape = shape_of(rw.ctx, rw.ctx.op(orig).results[0]);
    let kernel = int_array_attr(rw.ctx, orig, "kernel");
    let pads_begin = int_array_attr(rw.ctx, orig, "pads_begin");
    let pads_end = int_array_attr(rw.ctx, orig, "pads_end");
    // :521-527 — the ORIGINAL pads (the first-split pads were grown by
    // kernelPadEnd; subtract back)
    let exclude_pads = matches!(
        rw.ctx.get_attr(orig, "exclude_pads"),
        Some(Attribute::Bool(true))
    );
    let in_h_with_pad = if !exclude_pads {
        in_shape[2] + pads_begin[0] + pads_end[0]
    } else {
        in_shape[2]
    };
    let in_w_with_pad = if !exclude_pads {
        in_shape[3] + pads_begin[1] + pads_end[1]
    } else {
        in_shape[3]
    };
    // :529-530 — the uniform weight = outArea/inArea
    let weights_scale_val =
        (out_shape[2] * out_shape[3]) as f64 / (in_h_with_pad * in_w_with_pad) as f64;
    // :532-538 — the [C, 1, KY, KX] uniform weights const
    let weight_shape = vec![in_shape[1], 1, kernel[0], kernel[1]];
    let weight_ty = NdType::new(
        Shape(weight_shape.clone()),
        DimsOrder::from_num_dims(4),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let weights = rw.create_before(
        orig,
        OpName::new("const", "Declare"),
        vec![],
        vec![weight_ty],
    );
    let loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(weights).loc = Some(format!("{loc}.weights"));
    let _elem_bytes = match in_ty.elem_type {
        crate::vpux::ir::types::ElemType::F32 => 4,
        _ => 2,
    };
    let one_elem: Vec<u8> = match in_ty.elem_type {
        crate::vpux::ir::types::ElemType::F32 => (weights_scale_val as f32).to_le_bytes().to_vec(),
        _ => {
            crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(weights_scale_val as f32)
                .to_le_bytes()
                .to_vec()
        }
    };
    let bytes: Vec<u8> = one_elem.repeat(weight_shape.iter().product::<i64>() as usize);
    rw.ctx
        .set_attr(weights, "content", Attribute::Bytes(bytes.clone().into()));
    rw.ctx
        .set_attr(weights, "content_bytes", Attribute::Bytes(bytes.into()));
    // :541-561 — the GroupConvolution with groups = C
    let out_ty = rw.ctx.value(rw.ctx.op(orig).results[0]).ty.clone();
    let gconv = rw.create_before(
        orig,
        OpName::new("IE", "GroupConvolution"),
        vec![input_of(rw.ctx, orig), rw.ctx.op(weights).results[0]],
        vec![out_ty],
    );
    rw.ctx.op_mut(gconv).loc = Some(format!("{loc}.as_groupconv"));
    for (k, v) in [
        (
            "strides",
            Attribute::IntArray(int_array_attr(rw.ctx, orig, "strides")),
        ),
        ("pads_begin", Attribute::IntArray(pads_begin)),
        ("pads_end", Attribute::IntArray(pads_end)),
        ("dilations", Attribute::IntArray(vec![1, 1])),
        (
            "groups",
            Attribute::Int {
                value: in_shape[1],
                width: 64,
            },
        ),
    ] {
        rw.ctx.set_attr(gconv, k, v);
    }
    let out = rw.ctx.op(gconv).results[0];
    rw.replace_op(orig, &[out]);
    Ok(out)
}

/// :600-640 `GeneralMaxPoolRewriter::handlePoolWithPadding` — slice the
/// edge rows/cols and Concat them back (max accuracy: a zero pad would
/// clamp negative maxima to 0).
fn handle_pool_with_padding_max(
    rw: &mut PatternRewriter,
    orig: OpId,
    info: &KernelsInfo,
) -> Result<ValueId, String> {
    let in_shape = shape_of(rw.ctx, input_of(rw.ctx, orig));
    let kernel_pad_end = info.pad_end;
    let mut input_val = input_of(rw.ctx, orig);
    // :606-617 paddingActivation — slice [.., 0:padSize] on the dim and
    // Concat input++slice on the same dim
    let mut pad_activation = |input: ValueId, pad_size: i64, pad_dim: usize, suffix: &str| {
        let offsets = vec![0; in_shape.len()];
        let mut slice_shape = in_shape.clone();
        slice_shape[pad_dim] = pad_size;
        let slice = create_slice(rw, orig, input, &offsets, &slice_shape, suffix);
        create_concat_pair(rw, orig, &[input, slice], pad_dim, suffix)
    };
    if kernel_pad_end[1] > 0 {
        input_val = pad_activation(input_val, kernel_pad_end[1], 3, "right");
    }
    if kernel_pad_end[0] > 0 {
        input_val = pad_activation(input_val, kernel_pad_end[0], 2, "bottom");
    }
    // :641-644 — the pads shrink back by the kernel pad
    let mut pads_end = [
        int_array_attr(rw.ctx, orig, "pads_end")[0],
        int_array_attr(rw.ctx, orig, "pads_end")[1],
    ];
    pads_end[0] -= kernel_pad_end[0];
    pads_end[1] -= kernel_pad_end[1];
    let out_ty = rw.ctx.value(rw.ctx.op(orig).results[0]).ty.clone();
    let new_pool = rw.create_before(
        orig,
        OpName::new("IE", "MaxPool"),
        vec![input_val],
        vec![out_ty],
    );
    let loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new_pool).loc = Some(format!("{loc}.second_split"));
    let attrs = rw.ctx.op(orig).attrs.clone();
    rw.ctx.op_mut(new_pool).attrs = attrs;
    rw.ctx
        .set_attr(new_pool, "pads_end", Attribute::IntArray(pads_end.to_vec()));
    let out = rw.ctx.op(new_pool).results[0];
    rw.replace_op(orig, &[out]);
    Ok(out)
}

/// IE::SliceOp::create (the static offsets/sizes form).
fn create_slice(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    offsets: &[i64],
    sizes: &[i64],
    loc_suffix: &str,
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_ty = NdType::new(
        Shape(sizes.to_vec()),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let slice = rw.create_before(
        anchor,
        OpName::new("IE", "Slice"),
        vec![input],
        vec![out_ty],
    );
    let loc = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(slice).loc = Some(format!("{loc}.slice_{loc_suffix}"));
    rw.ctx.set_attr(
        slice,
        "static_offsets",
        Attribute::IntArray(offsets.to_vec()),
    );
    rw.ctx
        .set_attr(slice, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    rw.ctx.op(slice).results[0]
}

/// IE::ConcatOp::create on `axis`.
fn create_concat_pair(
    rw: &mut PatternRewriter,
    anchor: OpId,
    inputs: &[ValueId],
    axis: usize,
    loc_suffix: &str,
) -> ValueId {
    let in_ty = rw.ctx.value(inputs[0]).ty.clone();
    let mut shape = in_ty.shape.raw().to_vec();
    shape[axis] = inputs
        .iter()
        .map(|&v| rw.ctx.value(v).ty.shape.raw()[axis])
        .sum();
    let out_ty = NdType::new(Shape(shape), in_ty.order, in_ty.elem_type, in_ty.mem_kind);
    let concat = rw.create_before(
        anchor,
        OpName::new("IE", "Concat"),
        inputs.to_vec(),
        vec![out_ty],
    );
    let loc = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(concat).loc = Some(format!("{loc}.concat_{loc_suffix}"));
    rw.ctx.set_attr(
        concat,
        "axis",
        Attribute::Int {
            value: axis as i64,
            width: 64,
        },
    );
    rw.ctx.op(concat).results[0]
}

/// :413-471 `GeneralPoolingBaseRewriter::matchAndRewrite`.
fn general_pooling_match_and_rewrite(
    rw: &mut PatternRewriter,
    orig: OpId,
    kind: PoolKind,
) -> Result<bool, String> {
    if is_legal_general_pooling_op(rw.ctx, orig) {
        return Ok(false);
    }
    let orig_kernel_arr = int_array_attr(rw.ctx, orig, "kernel");
    let orig_kernel = [orig_kernel_arr[0], orig_kernel_arr[1]];
    let Some(info) = calculate_kernels_info(&orig_kernel, MAX_KERNEL_SIZE) else {
        // :426-430
        return Ok(false);
    };
    // Step 1 (:432-433)
    let mut first_output = create_first_split_op(rw, orig, kind, &info)?;
    // Step 2 (:435-459) — the accuracy-padding gate
    let has_pad_value = info.pad_end.iter().any(|&p| p > 0);
    let in_shape = shape_of(rw.ctx, input_of(rw.ctx, orig));
    let pads_begin = int_array_attr(rw.ctx, orig, "pads_begin");
    let pads_end = int_array_attr(rw.ctx, orig, "pads_end");
    if has_pad_value {
        // :441-455 — only global pooling with extra padding is supported
        let orig_kernel_y = orig_kernel[0];
        let orig_kernel_x = orig_kernel[1];
        if (info.pad_end[0] > 0 && (in_shape[2] + pads_begin[0] + pads_end[0]) != orig_kernel_y)
            || (info.pad_end[1] > 0 && (in_shape[3] + pads_begin[1] + pads_end[1]) != orig_kernel_x)
        {
            // erase the first split op and decline
            if let Some(def) = rw.ctx.defining_op(first_output) {
                rw.erase_op(def);
            }
            return Ok(false);
        }
        let first_op = rw
            .ctx
            .defining_op(first_output)
            .ok_or("cannot get the first split op")?;
        first_output = match kind {
            PoolKind::Avg => handle_pool_with_padding_avg(rw, first_op)?,
            PoolKind::Max => handle_pool_with_padding_max(rw, first_op, &info)?,
        };
    }
    // Step 3 (:461-462)
    let second_output = create_second_split_op(rw, orig, kind, first_output, &info)?;
    rw.replace_op(orig, &[second_output]);
    Ok(true)
}

// ---------------------------------------------------------------------------
// OverlappedMaxPoolRewriter (:642-770)
// ---------------------------------------------------------------------------

/// :668-738 `isLegalOverlappedMaxPool` — TRUE means decline.
fn is_legal_overlapped_max_pool(ctx: &IrContext, op: OpId) -> bool {
    let in_shape = shape_of(ctx, input_of(ctx, op));
    if in_shape.len() != 4 {
        return true;
    }
    let kernel = int_array_attr(ctx, op, "kernel");
    if has_supported_kernels(kernel[0], kernel[1], MAX_KERNEL_SIZE) {
        return true;
    }
    let pad_begin = int_array_attr(ctx, op, "pads_begin");
    let pad_end = int_array_attr(ctx, op, "pads_end");
    let strides = int_array_attr(ctx, op, "strides");
    // :707-711 — strides must be all 1
    if strides.iter().any(|&s| s > 1) {
        return true;
    }
    // :718-721 — odd kernel, even pads
    if kernel.iter().any(|&k| k % 2 == 0) || !pad_begin.iter().all(|&p| p % 2 == 0) {
        return true;
    }
    // :726-738 — kernelVal == padVal*2 + 1 on every side
    let is_supported_relation = |kernel_val: i64, pad_val: i64| kernel_val == pad_val * 2 + 1;
    !(is_supported_relation(kernel[0], pad_begin[0])
        && is_supported_relation(kernel[0], pad_end[0])
        && is_supported_relation(kernel[1], pad_begin[1])
        && is_supported_relation(kernel[1], pad_end[1]))
}

/// :740-770 `OverlappedMaxPoolRewriter::matchAndRewrite`.
fn overlapped_max_pool_match_and_rewrite(
    rw: &mut PatternRewriter,
    orig: OpId,
) -> Result<bool, String> {
    if is_legal_overlapped_max_pool(rw.ctx, orig) {
        return Ok(false);
    }
    let kernel = int_array_attr(rw.ctx, orig, "kernel");
    let pads_begin = int_array_attr(rw.ctx, orig, "pads_begin");
    let pads_end = int_array_attr(rw.ctx, orig, "pads_end");
    // :748-757 — halve the kernel and the pads
    let new_kernels = [(kernel[0] + 1) / 2, (kernel[1] + 1) / 2];
    let new_pads_begin = [pads_begin[0] / 2, pads_begin[1] / 2];
    let new_pads_end = [pads_end[0] / 2, pads_end[1] / 2];
    // first_split on the ORIGINAL input
    let first = mapping_new_op(
        rw,
        orig,
        PoolKind::Max,
        input_of(rw.ctx, orig),
        &new_kernels,
        &new_pads_begin,
        &new_pads_end,
        &[
            int_array_attr(rw.ctx, orig, "strides")[0],
            int_array_attr(rw.ctx, orig, "strides")[1],
        ],
        "first_split",
    );
    max_pool_no_static_scale(rw.ctx, first, "OverlappedMaxPool first_split")?;
    let first_out = rw.ctx.op(first).results[0];
    // second_split on the first's output (replaceOpWithNewOp form)
    let second = mapping_new_op(
        rw,
        orig,
        PoolKind::Max,
        first_out,
        &new_kernels,
        &new_pads_begin,
        &new_pads_end,
        &[
            int_array_attr(rw.ctx, orig, "strides")[0],
            int_array_attr(rw.ctx, orig, "strides")[1],
        ],
        "second_split",
    );
    max_pool_no_static_scale(rw.ctx, second, "OverlappedMaxPool second_split")?;
    let out = rw.ctx.op(second).results[0];
    rw.replace_op(orig, &[out]);
    Ok(true)
}

// ---------------------------------------------------------------------------
// getExtendedActivation (:102-152) + SliceLargeKernelAvgPoolRewriter
// (:1103-1310)
// ---------------------------------------------------------------------------

/// :102-152 `getExtendedActivation` — pad the activation with zero
/// consts (W first: left+right, then H: top+bottom over the W-extended
/// width).
fn get_extended_activation(rw: &mut PatternRewriter, orig: OpId) -> Result<ValueId, String> {
    let input = input_of(rw.ctx, orig);
    let in_ty = rw.ctx.value(input).ty.clone();
    let input_shape = in_ty.shape.raw().to_vec();
    let mut new_width = input_shape[3];
    let pads_begin = int_array_attr(rw.ctx, orig, "pads_begin");
    let pads_end = int_array_attr(rw.ctx, orig, "pads_end");
    let elem = in_ty.elem_type;
    let mem = in_ty.mem_kind;

    let zeros_const = |rw: &mut PatternRewriter, shape: Vec<i64>| -> ValueId {
        let ty = NdType::new(Shape(shape), DimsOrder::from_num_dims(4), elem, mem);
        let n: usize = ty.shape.total_size().unwrap() as usize;
        let cst = rw.create_before(orig, OpName::new("const", "Declare"), vec![], vec![ty]);
        let loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(cst).loc = Some(format!("{loc}.zeros"));
        let per = match elem {
            crate::vpux::ir::types::ElemType::F32 => 4,
            _ => 2,
        };
        let bytes = vec![0u8; n * per];
        rw.ctx
            .set_attr(cst, "content", Attribute::Bytes(bytes.clone().into()));
        rw.ctx
            .set_attr(cst, "content_bytes", Attribute::Bytes(bytes.into()));
        rw.ctx.op(cst).results[0]
    };

    // W first (:112-134)
    let mut w_parts: Vec<ValueId> = Vec::new();
    if pads_begin[1] > 0 {
        let mut s = input_shape.clone();
        s[3] = pads_begin[1];
        w_parts.push(zeros_const(rw, s));
        new_width += pads_begin[1];
    }
    w_parts.push(input);
    if pads_end[1] > 0 {
        let mut s = input_shape.clone();
        s[3] = pads_end[1];
        w_parts.push(zeros_const(rw, s));
        new_width += pads_end[1];
    }
    let temp = if w_parts.len() == 1 {
        w_parts[0]
    } else {
        create_concat_pair(rw, orig, &w_parts, 3, "res")
    };
    // then H (:136-152)
    let mut h_parts: Vec<ValueId> = Vec::new();
    if pads_begin[0] > 0 {
        let mut s = input_shape.clone();
        s[2] = pads_begin[0];
        s[3] = new_width;
        h_parts.push(zeros_const(rw, s));
    }
    h_parts.push(temp);
    if pads_end[0] > 0 {
        let mut s = input_shape.clone();
        s[2] = pads_end[0];
        s[3] = new_width;
        h_parts.push(zeros_const(rw, s));
    }
    Ok(if h_parts.len() == 1 {
        h_parts[0]
    } else {
        create_concat_pair(rw, orig, &h_parts, 2, "res")
    })
}

/// :1103-1310 `SliceLargeKernelAvgPoolRewriter::matchAndRewrite` — the
/// explicit-pad + sub-AvgPool + Add form with the per-sub static_scale
/// correction.
fn slice_large_kernel_avg_pool_match_and_rewrite(
    rw: &mut PatternRewriter,
    orig: OpId,
) -> Result<bool, String> {
    let in_ty = rw.ctx.value(input_of(rw.ctx, orig)).ty.clone();
    let in_shape = in_ty.shape.raw().to_vec();
    let out_shape = shape_of(rw.ctx, rw.ctx.op(orig).results[0]);
    if in_shape.len() != 4 {
        return Ok(false);
    }
    // :1130-1133 — only exclude_pads = false
    if matches!(
        rw.ctx.get_attr(orig, "exclude_pads"),
        Some(Attribute::Bool(true))
    ) {
        return Ok(false);
    }
    let kernel = int_array_attr(rw.ctx, orig, "kernel");
    let (ky, kx) = (kernel[0], kernel[1]);
    if ky <= MAX_KERNEL_SIZE && kx <= MAX_KERNEL_SIZE {
        return Ok(false);
    }
    let strides = int_array_attr(rw.ctx, orig, "strides");
    let pads_begin = int_array_attr(rw.ctx, orig, "pads_begin");
    let pads_end = int_array_attr(rw.ctx, orig, "pads_end");
    let (ic, out_h, out_w) = (in_shape[1], out_shape[2], out_shape[3]);
    let (stride_y, stride_x) = (strides[0], strides[1]);
    let (pad_top, pad_left) = (pads_begin[0], pads_begin[1]);
    let (pad_bottom, pad_right) = (pads_end[0], pads_end[1]);
    // :1164-1177 — CEIL-rounding extension beyond the padded input
    // declines
    let padded_h = in_shape[2] + pad_top + pad_bottom;
    let padded_w = in_shape[3] + pad_left + pad_right;
    let required_h = (out_h - 1) * stride_y + ky;
    let required_w = (out_w - 1) * stride_x + kx;
    if required_h > padded_h || required_w > padded_w {
        return Ok(false);
    }
    // Step 1 (:1179-1181)
    let padded_input = get_extended_activation(rw, orig)?;
    // Step 2 (:1183-1186)
    let num_y_slices = (ky + MAX_KERNEL_SIZE - 1) / MAX_KERNEL_SIZE;
    let num_x_slices = (kx + MAX_KERNEL_SIZE - 1) / MAX_KERNEL_SIZE;
    // Step 3 (:1188-1276)
    let orig_area = (ky * kx) as f64;
    let orig_scale_val = match rw.ctx.get_attr(orig, "static_scale") {
        Some(Attribute::Float(v)) => *v as f32,
        _ => 1.0,
    };
    let mut sub_outputs: Vec<ValueId> = Vec::new();
    for j in 0..num_y_slices {
        for i in 0..num_x_slices {
            let sub_ky = if j < num_y_slices - 1 {
                MAX_KERNEL_SIZE
            } else {
                ky - j * MAX_KERNEL_SIZE
            };
            let sub_kx = if i < num_x_slices - 1 {
                MAX_KERNEL_SIZE
            } else {
                kx - i * MAX_KERNEL_SIZE
            };
            let offset_h = j * MAX_KERNEL_SIZE;
            let offset_w = i * MAX_KERNEL_SIZE;
            // :1226-1229
            let mut slice_h = (out_h - 1) * stride_y + sub_ky;
            let mut slice_w = (out_w - 1) * stride_x + sub_kx;
            slice_h = slice_h.min(padded_h - offset_h);
            slice_w = slice_w.min(padded_w - offset_w);
            // :1231-1241
            let mut offsets = vec![0i64; in_shape.len()];
            offsets[2] = offset_h;
            offsets[3] = offset_w;
            let slice_shape = vec![in_shape[0], ic, slice_h, slice_w];
            let slice = create_slice(
                rw,
                orig,
                padded_input,
                &offsets,
                &slice_shape,
                &format!("{j}_{i}"),
            );
            // :1243-1252 — the per-sub static_scale correction
            let sub_static_scale = (sub_ky * sub_kx) as f64 * orig_scale_val as f64 / orig_area;
            // :1254-1269 — the sub-AvgPool, no pads
            let sub_in_ty = rw.ctx.value(slice).ty.clone();
            let sub_out = infer_pool_output_shape(
                &slice_shape,
                &[sub_ky, sub_kx],
                &[stride_y, stride_x],
                &[0, 0],
                &[0, 0],
            );
            let sub_ty = NdType::new(
                Shape(sub_out),
                sub_in_ty.order,
                sub_in_ty.elem_type,
                sub_in_ty.mem_kind,
            );
            let pool = rw.create_before(
                orig,
                OpName::new("IE", "AvgPool"),
                vec![slice],
                vec![sub_ty],
            );
            let loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
            rw.ctx.op_mut(pool).loc = Some(format!("{loc}.sub_avgpool_{j}_{i}"));
            let attrs = rw.ctx.op(orig).attrs.clone();
            rw.ctx.op_mut(pool).attrs = attrs;
            for (k, v) in [
                ("kernel", Attribute::IntArray(vec![sub_ky, sub_kx])),
                ("strides", Attribute::IntArray(vec![stride_y, stride_x])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
                ("static_scale", Attribute::Float(sub_static_scale)),
            ] {
                rw.ctx.set_attr(pool, k, v);
            }
            sub_outputs.push(rw.ctx.op(pool).results[0]);
        }
    }
    // Step 4 (:1278-1300) — accumulate via Add
    if sub_outputs.is_empty() {
        return Err("No sub-AvgPool outputs generated for large kernel decomposition".into());
    }
    let mut result = sub_outputs[0];
    for (idx, &sub) in sub_outputs.iter().enumerate().skip(1) {
        let is_last = idx == sub_outputs.len() - 1;
        let lhs_ty = rw.ctx.value(result).ty.clone();
        let add = rw.create_before(
            orig,
            OpName::new("IE", "Add"),
            vec![result, sub],
            vec![lhs_ty],
        );
        let loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(add).loc = Some(format!("{loc}.sub_add_{idx}"));
        rw.ctx.set_attr(
            add,
            "auto_broadcast",
            Attribute::Str("NONE_OR_EXPLICIT".to_string()),
        );
        if is_last {
            // the post_op/clamp propagate to the LAST Add
            for k in ["post_op", "clamp"] {
                if let Some(v) = rw.ctx.op(orig).attrs.get(k).cloned() {
                    rw.ctx.set_attr(add, k, v);
                }
            }
        }
        result = rw.ctx.op(add).results[0];
    }
    rw.replace_op(orig, &[result]);
    Ok(true)
}

// ---------------------------------------------------------------------------
// The pattern set + the pass
// ---------------------------------------------------------------------------

struct GeneralAvgPoolRewriter;
impl RewritePattern for GeneralAvgPoolRewriter {
    fn name(&self) -> &'static str {
        "GeneralAvgPoolRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/handle_large_kernels.cpp:474-562"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AvgPool"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        general_pooling_match_and_rewrite(rw, op, PoolKind::Avg)
    }
}

struct GeneralMaxPoolRewriter;
impl RewritePattern for GeneralMaxPoolRewriter {
    fn name(&self) -> &'static str {
        "GeneralMaxPoolRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/handle_large_kernels.cpp:565-640"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MaxPool"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        general_pooling_match_and_rewrite(rw, op, PoolKind::Max)
    }
}

struct OverlappedMaxPoolRewriter;
impl RewritePattern for OverlappedMaxPoolRewriter {
    fn name(&self) -> &'static str {
        "OverlappedMaxPoolRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/handle_large_kernels.cpp:642-770"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MaxPool"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        overlapped_max_pool_match_and_rewrite(rw, op)
    }
}

struct SliceLargeKernelAvgPoolRewriter;
impl RewritePattern for SliceLargeKernelAvgPoolRewriter {
    fn name(&self) -> &'static str {
        "SliceLargeKernelAvgPoolRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/handle_large_kernels.cpp:1103-1310"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AvgPool"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        slice_large_kernel_avg_pool_match_and_rewrite(rw, op)
    }
}

pub struct HandleLargeKernelsPass;

impl Pass for HandleLargeKernelsPass {
    fn name(&self) -> &'static str {
        "IE.handle-large-kernels"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/handle_large_kernels.cpp:2069-2101 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // The conv-side pattern set (:2078-2083) — the rewriters are
            // recorded gaps; a conv with a large kernel reaching this
            // member is a LOUD error (never silently skipped)
            for op in module.walk_block(body) {
                if module.op(op).name == OpName::new("IE", "Convolution") {
                    let filter_shape = module
                        .op(op)
                        .operands
                        .get(1)
                        .map(|&v| module.value(v).ty.shape.raw().to_vec());
                    if let Some(fs) = filter_shape {
                        if fs.len() == 4 && (fs[2] > MAX_KERNEL_SIZE || fs[3] > MAX_KERNEL_SIZE) {
                            return Err(PassError {
                                pass: "IE.handle-large-kernels",
                                message: format!(
                                    "a Convolution with kernel {:?} > maxKernelSize {} \
                                     would fire the conv-side rewriters — recorded gaps: {}",
                                    &fs[2..],
                                    MAX_KERNEL_SIZE,
                                    CONV_REWRITER_GAPS.join(", ")
                                ),
                            });
                        }
                    }
                }
            }
            // The pooling pattern set (:2089-2100) — benefit order:
            // General/Overlapped (level 0) before SliceLargeKernelAvgPool
            // (level 1); the greedy driver re-runs until no change (the
            // cascade split note, :2085-2088)
            let mut set = PatternSet::new();
            set.add(Box::new(GeneralAvgPoolRewriter));
            set.add(Box::new(GeneralMaxPoolRewriter));
            set.add(Box::new(OverlappedMaxPoolRewriter));
            set.add(Box::new(SliceLargeKernelAvgPoolRewriter));
            drivers::apply_patterns_greedily_fold_on_change(module, body, set, 10).map_err(
                |e| PassError {
                    pass: "IE.handle-large-kernels",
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
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind};
    use crate::vpux::ir::{BlockId, OpBuilder};
    use crate::vpux::passes::Pass;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The handle_kernels_utils tables — the reference's own examples.
    #[test]
    fn factors_reference_cases() {
        // getFactors(12, 11): limit=min(11,8)=8; factor 6 -> (6,2), pad 0
        let f = get_factors(12, MAX_KERNEL_SIZE).unwrap();
        assert_eq!(f.factors.first, 6);
        assert_eq!(f.factors.second, 2);
        assert_eq!(f.pad_value, 0);
        // getFactors(70, 11): factor 7 -> (7,10)
        let f = get_factors(70, MAX_KERNEL_SIZE).unwrap();
        assert_eq!(f.factors.first, 7);
        assert_eq!(f.factors.second, 10);
        // 169 = 13^2: no factor <= 8, but pad 1 -> 170 = 5*34 passes
        // checkFactors (the PAD loop — the reference's own form)
        let f = get_factors(13 * 13, MAX_KERNEL_SIZE).unwrap();
        assert_eq!(f.factors.first, 5);
        assert_eq!(f.factors.second, 34);
        assert_eq!(f.pad_value, 1); // kernel within limits: identity
        let f = get_factors(8, MAX_KERNEL_SIZE).unwrap();
        assert_eq!(f.factors.first, 8);
        assert_eq!(f.factors.second, 1);
    }

    /// The G=12 decompression pool splits into the [6,1]-stride-6 +
    /// [2,1] cascade (the exit dump's own form).
    #[test]
    fn avg_pool_12_splits_into_cascade() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let iv = ctx.add_block_arg(body, f16(vec![1, 32, 12, 64], DimsOrder::NCHW));
        let pool = {
            let mut b = OpBuilder::new(&mut ctx);
            let p = b.create(
                OpName::new("IE", "AvgPool"),
                vec![iv],
                vec![f16(vec![1, 32, 1, 64], DimsOrder::NCHW)],
                body,
            );
            for (k, v) in [
                ("kernel", Attribute::IntArray(vec![12, 1])),
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
                ("rounding_type", Attribute::Str("FLOOR".to_string())),
                ("exclude_pads", Attribute::Unit),
                ("static_scale", Attribute::Float(12.0)),
            ] {
                b.ctx().set_attr(p, k, v);
            }
            let pv = b.ctx().op(p).results[0];
            b.create(OpName::new("func", "return"), vec![pv], vec![], body);
            p
        };
        HandleLargeKernelsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let pools: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "AvgPool"))
            .collect();
        assert_eq!(pools.len(), 2, "the two-pool cascade");
        // first: kernel [6,1], stride [6,1], NO static_scale
        let first = pools[0];
        assert_eq!(
            ctx.get_attr(first, "kernel").and_then(|a| a.as_int_array()),
            Some(&[6, 1][..])
        );
        assert_eq!(
            ctx.get_attr(first, "strides")
                .and_then(|a| a.as_int_array()),
            Some(&[6, 1][..])
        );
        assert!(ctx.get_attr(first, "static_scale").is_none());
        // second: kernel [2,1], stride [1,1] (global over H=2), the
        // static_scale carried over (updateStaticScale)
        let second = pools[1];
        assert_eq!(
            ctx.get_attr(second, "kernel")
                .and_then(|a| a.as_int_array()),
            Some(&[2, 1][..])
        );
        assert_eq!(
            ctx.get_attr(second, "strides")
                .and_then(|a| a.as_int_array()),
            Some(&[1, 1][..])
        );
        match ctx.get_attr(second, "static_scale") {
            Some(Attribute::Float(v)) => assert_eq!(*v, 12.0),
            other => panic!("no static_scale on the second pool: {other:?}"),
        }
        // the shapes: first [1,32,2,64], second [1,32,1,64]
        assert_eq!(
            ctx.value(ctx.op(first).results[0]).ty.shape.raw(),
            &[1, 32, 2, 64]
        );
        assert_eq!(
            ctx.value(ctx.op(second).results[0]).ty.shape.raw(),
            &[1, 32, 1, 64]
        );
        // the second pool consumes the first (the cascade wiring)
        assert_eq!(ctx.op(second).operands[0], ctx.op(first).results[0]);
        let _ = pool;
    }

    /// A pool already within limits is untouched (the second pinned site's
    /// no-fire form).
    #[test]
    fn small_kernel_pool_untouched() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let iv = ctx.add_block_arg(body, f16(vec![1, 32, 8, 64], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let p = b.create(
                OpName::new("IE", "AvgPool"),
                vec![iv],
                vec![f16(vec![1, 32, 2, 64], DimsOrder::NCHW)],
                body,
            );
            for (k, v) in [
                ("kernel", Attribute::IntArray(vec![6, 1])),
                ("strides", Attribute::IntArray(vec![6, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
            ] {
                b.ctx().set_attr(p, k, v);
            }
            let pv = b.ctx().op(p).results[0];
            b.create(OpName::new("func", "return"), vec![pv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        HandleLargeKernelsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before);
    }
}
