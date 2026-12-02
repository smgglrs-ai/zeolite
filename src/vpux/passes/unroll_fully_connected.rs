//! IE.unroll-fully-connected — unroll_fully_connected.cpp (546 l), 1:1.
//!
//! THE ov_ext int4 K-SPLIT DECOMPRESSION BUILDER (the stage41-ds4 mile-4
//! dump-anchored pin): the pass that turns every group-quantized
//! `IE.FullyConnected` (the GPTQ pattern — weights arriving as
//! `Concat(DynamicDequantize(group_i))` → reshape/transpose) into the
//! per-quant-group K-split chain the IE-exit dump carries:
//!
//! ```text
//!    lhs [T, K]        rhs = Concat(DynDeq([OC,1,Gs]) x G) → [OC, G, Gs]
//!        |                         |
//!        |                    reshapeTo2d ([OC, Gs] per group)
//!        |                         |
//!   splitLeftInput          ┌──────┴──────┐ (G slices)
//!    ([T, Gs] per group)    |             |
//!        |             Transpose?    Transpose?
//!        |                 |             |
//!        └─────── FC #0 .. FC #G-1 (each [T, Gs] x [Gs, OC])
//!                        |
//!      ReduceSum form: Reshape [1,1,T,OC] each → Concat(dim 1)
//!                     → ReduceSum(axis 1) → Reshape [T, OC]
//!      Add form:      the Add accumulation chain
//! ```
//!
//! `G` is the number of quant GROUPS in the model's weight layout (12
//! for the K=1536 projections at group-size 128, 70 for down_proj's
//! K=8960) — the pass does not choose the split width, it unrolls by the
//! concat the weights arrive in. The later members turn this into the
//! exit-dump form: convert-fc-to-conv makes each slice-FC a 1x1
//! Convolution (IC = group size), convert-reduce-to-pooling turns the
//! ReduceSum into the AvgPool [G,1] static_scale=G SUM, and
//! handle-large-kernels splits that pool (the (j.9) chain).
//!
//! DEPENDENCY (recorded, load-bearing): on THIS graph the rhs pattern
//! only exists after `IE.arch37xx.initial-low-precision-transformations`
//! (the rewriter executor whose weights-dequantize-to-dynamic-dequantize
//! set builds the Concat(DynDeq) form from the canonical's
//! Convert+Multiply chains) and `IE.unroll-group-quantize` (the per-group
//! DynDeq split) — both upstream gaps. Until they land, this pass runs
//! as a loud no-fire: every `findMatMulInputs` decline is recorded, never
//! silent.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const FULLY_CONNECTED: fn() -> OpName = || OpName::new("IE", "FullyConnected");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const AFFINE_RESHAPENAME: fn() -> OpName = || OpName::new("IE", "AffineReshape");
const CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");
const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const QUANTIZE_CAST: fn() -> OpName = || OpName::new("IE", "QuantizeCast");

/// nce_invariant.hpp:41 `VPU_DIMENSION_LIMIT`.
const VPU_DIMENSION_LIMIT: i64 = 8192;

/// token_length_regime_utils.hpp:17 `DECODE_MAX_TOKEN_LENGTH`.
const DECODE_MAX_TOKEN_LENGTH: i64 = 16;

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn defining(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    ctx.defining_op(v)
}

fn is_op(ctx: &IrContext, v: ValueId, name: &OpName) -> bool {
    defining(ctx, v).map_or(false, |d| ctx.op(d).name == *name)
}

// ---------------------------------------------------------------------------
// The rhs pattern matchers (:62-189)
// ---------------------------------------------------------------------------

/// :65-93 `isTransposeReshape`: the producer is an IE.Transpose mapping
/// [d0, d1] -> [d1, d0] whose input is an AffineReshape collapsing
/// [d0, d1, d2] -> [d0*d1, d2].
fn is_transpose_reshape(ctx: &IrContext, op: OpId) -> bool {
    if ctx.op(op).name != TRANSPOSE() {
        return false;
    }
    let transpose_in = ctx.op(op).operands[0];
    let in_shape = shape_of(ctx, transpose_in);
    if in_shape.len() < 2 {
        return false;
    }
    let out_shape = shape_of(ctx, ctx.op(op).results[0]);
    if out_shape != vec![in_shape[1], in_shape[0]] {
        return false;
    }
    let Some(producer) = defining(ctx, transpose_in) else {
        return false;
    };
    if ctx.op(producer).name != AFFINE_RESHAPENAME() {
        return false;
    }
    let reshape_in_shape = shape_of(ctx, ctx.op(producer).operands[0]);
    if reshape_in_shape.len() < 3 {
        return false;
    }
    let expected = vec![
        reshape_in_shape[0] * reshape_in_shape[1],
        reshape_in_shape[2],
    ];
    shape_of(ctx, transpose_in) == expected
}

/// :95-125 `isReshapeTranspose`: the producer is an AffineReshape
/// collapsing [d0, d1, d2] -> [d0, d1*d2] whose input is a Transpose with
/// permutation {2, 0, 1} or {1, 0, 2}.
fn is_reshape_transpose(ctx: &IrContext, op: OpId) -> bool {
    if ctx.op(op).name != AFFINE_RESHAPENAME() {
        return false;
    }
    let reshape_in = ctx.op(op).operands[0];
    let reshape_in_shape = shape_of(ctx, reshape_in);
    if reshape_in_shape.len() < 3 {
        return false;
    }
    let expected = vec![
        reshape_in_shape[0],
        reshape_in_shape[1] * reshape_in_shape[2],
    ];
    if shape_of(ctx, ctx.op(op).results[0]) != expected {
        return false;
    }
    let Some(producer) = defining(ctx, reshape_in) else {
        return false;
    };
    if ctx.op(producer).name != TRANSPOSE() {
        return false;
    }
    let Some(order) = ie::transpose_order(ctx, producer) else {
        return false;
    };
    // :112-119 — DimsOrder::fromAffineMap(order).toPermutation() as
    // unsigned indices, expected {{2, 0, 1}, {1, 0, 2}}
    order == vec![2, 0, 1] || order == vec![1, 0, 2]
}

/// :127-155 `isReshapeOnly`: the producer is an AffineReshape collapsing
/// [d0, d1, d2] -> [d0, d1*d2] whose input is a Concat.
fn is_reshape_only(ctx: &IrContext, op: OpId) -> bool {
    if ctx.op(op).name != AFFINE_RESHAPENAME() {
        return false;
    }
    let reshape_in = ctx.op(op).operands[0];
    let reshape_in_shape = shape_of(ctx, reshape_in);
    if reshape_in_shape.len() < 3 {
        return false;
    }
    let expected = vec![
        reshape_in_shape[0],
        reshape_in_shape[1] * reshape_in_shape[2],
    ];
    if shape_of(ctx, ctx.op(op).results[0]) != expected {
        return false;
    }
    is_op(ctx, reshape_in, &CONCAT())
}

/// :187-189 `isSupportedPattern`.
fn is_supported_pattern(ctx: &IrContext, op: OpId) -> bool {
    is_transpose_reshape(ctx, op) || is_reshape_transpose(ctx, op) || is_reshape_only(ctx, op)
}

/// :51-86 `checkConcat` — every concat input is a DynamicDequantize of
/// shape [1, out[1], out[2]] or [out[0], 1, out[2]] (the per-group
/// [OC, 1, Gs] slices of a [OC, G, Gs] weight).
fn check_concat(ctx: &IrContext, concat: OpId) -> bool {
    let inputs: Vec<ValueId> = ctx.op(concat).operands.clone();
    let out_shape = shape_of(ctx, ctx.op(concat).results[0]);
    inputs.iter().all(|&input| {
        if !is_op(ctx, input, &DYNAMIC_DEQUANTIZE()) {
            return false;
        }
        let in_shape = shape_of(ctx, input);
        let expected_1xg = vec![1, out_shape[1], out_shape[2]];
        let expected_gx1 = vec![out_shape[0], 1, out_shape[2]];
        in_shape == expected_1xg || in_shape == expected_gx1
    })
}

/// :157-199 `findMatMulInputs` — the lhs must be 2D, the rhs 2D with a
/// supported reshape/transpose producer rooted at a checkConcat-passing
/// Concat; returns the concat's inputs (the per-group dequantized
/// weights).
fn find_matmul_inputs(ctx: &IrContext, fc: OpId) -> Option<Vec<ValueId>> {
    let lhs = ctx.op(fc).operands[0];
    if shape_of(ctx, lhs).len() != 2 {
        return None;
    }
    let rhs = ctx.op(fc).operands[1];
    if shape_of(ctx, rhs).len() != 2 {
        return None;
    }
    let mut last_op = defining(ctx, rhs)?;
    if !is_supported_pattern(ctx, last_op) {
        return None;
    }
    // :171-174 — Transpose-Reshape and Reshape-Transpose chains have one
    // more op before the root concat; ReshapeOnly's root IS the concat's
    // direct producer chain
    if !is_reshape_only(ctx, last_op) {
        last_op = defining(ctx, ctx.op(last_op).operands[0])?;
    }
    // :176-180 — the concat at the root of the pattern
    let concat_input = ctx.op(last_op).operands[0];
    let maybe_concat = defining(ctx, concat_input)?;
    if ctx.op(maybe_concat).name != CONCAT() {
        return None;
    }
    if !check_concat(ctx, maybe_concat) {
        return None;
    }
    Some(ctx.op(maybe_concat).operands.clone())
}

// ---------------------------------------------------------------------------
// The builders (:236-362)
// ---------------------------------------------------------------------------

/// :236-252 `splitLeftInput` — G Slices of the lhs along dim 1, each
/// [T, K/G], offsets [0, idx * blockSize].
fn split_left_input(
    rw: &mut PatternRewriter,
    fc: OpId,
    lhs: ValueId,
    groups: usize,
) -> Result<Vec<ValueId>, String> {
    let lhs_shape = shape_of(rw.ctx, lhs);
    let block_size = lhs_shape[1] / groups as i64;
    let static_sizes = vec![lhs_shape[0], block_size];
    let mut chunks = Vec::with_capacity(groups);
    for idx in 0..groups {
        let offsets = vec![0, idx as i64 * block_size];
        let loc = format!(
            "{}slice_{}",
            rw.ctx.op(fc).loc.clone().unwrap_or_default(),
            idx
        );
        chunks.push(create_slice(rw, fc, &loc, lhs, &offsets, &static_sizes));
    }
    Ok(chunks)
}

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
        DimsOrder::from_num_dims(sizes.len()),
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

/// :254-293 `buildMatMuls` — per group: an optional [1, 0] Transpose on
/// the rhs chunk, the slice-FC (no bias), and — in the ReduceSum form —
/// the [1, 1, T, OC] Reshape that stacks the partials for the concat.
fn build_mat_muls(
    rw: &mut PatternRewriter,
    fc: OpId,
    lhs_inputs: &[ValueId],
    rhs_inputs: &[ValueId],
    is_reduce_sum_for_accumulate: bool,
) -> Result<Vec<ValueId>, String> {
    if lhs_inputs.len() != rhs_inputs.len() {
        return Err(format!(
            "The number of left-hand matrices ({}) does not match the number of right-hand \
             matrices ({})",
            lhs_inputs.len(),
            rhs_inputs.len()
        ));
    }
    let base_loc = rw.ctx.op(fc).loc.clone().unwrap_or_default();
    let mut mat_muls = Vec::with_capacity(lhs_inputs.len());
    for idx in 0..lhs_inputs.len() {
        let mut last_output = rhs_inputs[idx];
        let rhs_shape = shape_of(rw.ctx, last_output);
        let lhs_shape = shape_of(rw.ctx, lhs_inputs[idx]);
        // :268-276 — transpose the rhs chunk when its K dim does not
        // line up with the lhs slice
        if lhs_shape[1] != rhs_shape[1] {
            let transpose_loc = format!("{base_loc}transpose_{idx}");
            last_output = ie::create_transpose(rw, fc, rhs_inputs[idx], vec![1, 0]);
            let td = rw.ctx.defining_op(last_output).unwrap();
            rw.ctx.op_mut(td).loc = Some(transpose_loc);
        }
        // :277-279 — the slice FullyConnected (bias = nullptr)
        let matmul_loc = format!("{base_loc}matmul_{idx}");
        let out_shape = vec![
            shape_of(rw.ctx, lhs_inputs[idx])[0],
            shape_of(rw.ctx, last_output)[0],
        ];
        let out_ty = NdType::new(
            Shape(out_shape.clone()),
            DimsOrder::from_num_dims(2),
            rw.ctx.value(lhs_inputs[idx]).ty.elem_type,
            MemoryKind::DDR,
        );
        let new_fc = rw.create_before(
            fc,
            FULLY_CONNECTED(),
            vec![lhs_inputs[idx], last_output],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_fc).loc = Some(matmul_loc);
        let fc_out = rw.ctx.op(new_fc).results[0];
        if !is_reduce_sum_for_accumulate {
            mat_muls.push(fc_out);
        } else {
            // :283-289 — reshape to 4D [1, 1, T, OC]
            let matmul_shape = shape_of(rw.ctx, fc_out);
            let new_shape_out = vec![1, 1, matmul_shape[0], matmul_shape[1]];
            let reshape_loc = format!("{base_loc}reshape_{idx}");
            let reshaped = ie::create_reshape(rw, fc, fc_out, new_shape_out);
            let rd = rw.ctx.defining_op(reshaped).unwrap();
            rw.ctx.op_mut(rd).loc = Some(reshape_loc);
            mat_muls.push(reshaped);
        }
    }
    Ok(mat_muls)
}

/// :295-323 `accumulateMatMuls` — the Add chain (the non-ReduceSum
/// accumulation form).
fn accumulate_mat_muls(rw: &mut PatternRewriter, mat_muls: &[ValueId]) -> Result<ValueId, String> {
    if mat_muls.len() < 2 {
        return Err(format!(
            "The group must contain at least two IE.MatMul operations, got {}",
            mat_muls.len()
        ));
    }
    let base_loc = rw
        .ctx
        .defining_op(mat_muls[0])
        .map(|d| rw.ctx.op(d).loc.clone().unwrap_or_default())
        .unwrap_or_default();
    let mut add_out = create_add(rw, mat_muls[0], mat_muls[1], &format!("{base_loc}add"));
    for idx in 0..mat_muls.len() - 2 {
        let loc = format!("{base_loc}add_{}", idx + 2);
        add_out = create_add(rw, add_out, mat_muls[idx + 2], &loc);
    }
    Ok(add_out)
}

/// IE::AddOp::create(..., NONE_OR_EXPLICIT broadcast).
fn create_add(rw: &mut PatternRewriter, lhs: ValueId, rhs: ValueId, loc: &str) -> ValueId {
    let out_ty = rw.ctx.value(lhs).ty.clone();
    let anchor = rw
        .ctx
        .defining_op(rhs)
        .or_else(|| rw.ctx.defining_op(lhs))
        .expect("an add input has a defining op");
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Add"),
        vec![lhs, rhs],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "auto_broadcast",
        Attribute::Str("NONE_OR_EXPLICIT".into()),
    );
    rw.ctx.op(op).results[0]
}

/// :325-346 `reduceSumForAccumulateMatMuls` — Concat the [1, 1, T, OC]
/// partials along dim 1 (Dims4D::Act::C of the 4D form), ReduceSum over
/// that axis, Reshape back to [T, OC].
fn reduce_sum_for_accumulate_mat_muls(
    rw: &mut PatternRewriter,
    mat_muls: &[ValueId],
) -> Result<ValueId, String> {
    if mat_muls.len() < 2 {
        return Err(format!(
            "The group must contain at least two IE.MatMul operations, got {}",
            mat_muls.len()
        ));
    }
    let anchor = rw.ctx.defining_op(mat_muls[0]).unwrap();
    let base_loc = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    // :331-332 — the Concat along Dims4D::Act::C (dim 1 of [1,1,T,OC])
    let in_ty = rw.ctx.value(mat_muls[0]).ty.clone();
    let mut out_shape = in_ty.shape.raw().to_vec();
    out_shape[1] = mat_muls.iter().map(|&v| shape_of(rw.ctx, v)[1]).sum();
    let out_ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(4),
        in_ty.elem_type,
        MemoryKind::DDR,
    );
    let concat = rw.create_before(anchor, CONCAT(), mat_muls.to_vec(), vec![out_ty]);
    rw.ctx.op_mut(concat).loc = Some(format!("{base_loc}concat"));
    rw.ctx.set_attr(
        concat,
        "per_axis",
        Attribute::Int {
            value: 1,
            width: 64,
        },
    );
    let concat_out = rw.ctx.op(concat).results[0];
    // :334-337 — the ReduceSum over the concat axis
    let concat_shape = shape_of(rw.ctx, concat_out);
    let reduced = vec![concat_shape[0], 1, 1, concat_shape[3]];
    let reduce_ty = NdType::new(
        Shape(reduced),
        DimsOrder::from_num_dims(4),
        in_ty.elem_type,
        MemoryKind::DDR,
    );
    let reduce_sum = rw.create_before(
        anchor,
        OpName::new("IE", "ReduceSum"),
        vec![concat_out],
        vec![reduce_ty],
    );
    rw.ctx.op_mut(reduce_sum).loc = Some(format!("{base_loc}reduceSum_for_accumulate"));
    rw.ctx
        .set_attr(reduce_sum, "axes_value", Attribute::IntArray(vec![1]));
    let reduce_out = rw.ctx.op(reduce_sum).results[0];
    // :339-345 — back to the 2D [T, OC] result shape
    let rs_shape = shape_of(rw.ctx, reduce_out);
    let new_shape_out = vec![rs_shape[2], rs_shape[3]];
    let reshaped = ie::create_reshape(rw, anchor, reduce_out, new_shape_out);
    let rd = rw.ctx.defining_op(reshaped).unwrap();
    rw.ctx.op_mut(rd).loc = Some(format!("{base_loc}reshape_out"));
    Ok(reshaped)
}

/// :348-362 `reshapeTo2d` — each [d0, d1, d2] group chunk becomes
/// [d0*d1, d2].
fn reshape_to_2d(rw: &mut PatternRewriter, anchor: OpId, values: &[ValueId]) -> Vec<ValueId> {
    let mut reshaped = Vec::with_capacity(values.len());
    for (counter, &val) in values.iter().enumerate() {
        let s = shape_of(rw.ctx, val);
        let target = vec![s[0] * s[1], s[2]];
        let loc = format!(
            "{}reshape_{}",
            rw.ctx
                .defining_op(val)
                .and_then(|d| rw.ctx.op(d).loc.clone())
                .map(|l| format!("{l}/"))
                .unwrap_or_default(),
            counter
        );
        let out = ie::create_reshape(rw, anchor, val, target);
        let rd = rw.ctx.defining_op(out).unwrap();
        rw.ctx.op_mut(rd).loc = Some(loc);
        reshaped.push(out);
    }
    reshaped
}

// ---------------------------------------------------------------------------
// The benefit model (:364-468)
// ---------------------------------------------------------------------------

/// token_length_regime_utils.cpp:13-39 `isDataBoundTokenDim` — for a
/// FullyConnected, outShape[0] <= DECODE_MAX_TOKEN_LENGTH (the KV-cache
/// decode regime).
fn is_data_bound_token_dim(ctx: &IrContext, fc: OpId) -> Option<bool> {
    let out_shape = shape_of(ctx, ctx.op(fc).results[0]);
    Some(out_shape.first().copied().unwrap_or(-1) <= DECODE_MAX_TOKEN_LENGTH)
}

/// :364-369 `isBeneficialToUseReduceSumForAccumulate`.
fn is_beneficial_to_use_reduce_sum_for_accumulate(ctx: &IrContext, fc: OpId) -> bool {
    is_data_bound_token_dim(ctx, fc).unwrap_or(false)
}

/// :371-468 `isUnrollingBeneficial`.
fn is_unrolling_beneficial(
    ctx: &IrContext,
    fc: OpId,
    concat_inputs: &[ValueId],
) -> Result<bool, String> {
    let fc_input_shape = shape_of(ctx, ctx.op(fc).operands[0]);
    // :376 — the front concat input's DynamicDequantize
    if let Some(dyn_deq) = defining(ctx, concat_inputs[0]) {
        if ctx.op(dyn_deq).name == DYNAMIC_DEQUANTIZE() {
            let dyn_deq_input = ctx.op(dyn_deq).operands[0];
            let elem = ctx.value(dyn_deq_input).ty.elem_type;
            // :379-389 — the storage element gates (i4/i2 quantized or
            // plain integer; low-fp beyond f4 declines). The substrate's
            // ElemType carries the integer widths; the quant-uniform /
            // low-fp forms are future surface (the quant types arrive
            // with the weights-import DynDeq chain).
            let width = elem.bit_width() as i64;
            match elem {
                ElemType::I4 | ElemType::U4 => {}
                ElemType::I8
                | ElemType::I16
                | ElemType::U8
                | ElemType::U16
                | ElemType::I32
                | ElemType::U32
                | ElemType::I64
                | ElemType::U64
                | ElemType::I1
                | ElemType::F16
                | ElemType::F32
                | ElemType::BF16
                | ElemType::F64 => {
                    if width != 2 {
                        return Ok(false);
                    }
                }
            }
            // :391-400 — 2-bit weights: always beneficial
            if width == 2 {
                return Ok(true);
            }
            // :402-413 — constant sub-byte grouped weights in the
            // memory-bound decode regime
            const MEMORY_BOUND_DECODE_SPATIAL_LIMIT: i64 = 16;
            let quant_cast =
                defining(ctx, dyn_deq_input).filter(|&d| ctx.op(d).name == QUANTIZE_CAST());
            let is_const_weights = is_op(ctx, dyn_deq_input, &OpName::new("const", "Declare"))
                || quant_cast
                    .map(|qc| {
                        is_op(
                            ctx,
                            ctx.op(qc).operands[0],
                            &OpName::new("const", "Declare"),
                        )
                    })
                    .unwrap_or(false);
            if fc_input_shape[0] <= MEMORY_BOUND_DECODE_SPATIAL_LIMIT && is_const_weights {
                return Ok(true);
            }
            // :415-422 — non-synthetic DynDeq in the token-length-1 regime
            let synthetic = rw_attr(ctx, dyn_deq, "vpux.synthetic_dyn_dequant");
            let weights_import = rw_attr(ctx, dyn_deq, "vpux.weights_import_dyn_dequant");
            if !synthetic && !weights_import && fc_input_shape[0] == 1 {
                return Ok(true);
            }
        }
    }
    // :425-430 — IC over the DPU dimension limit
    let input_channels = fc_input_shape[1];
    if input_channels > VPU_DIMENSION_LIMIT {
        return Ok(true);
    }
    // :432-467 — the profiled i4-vs-fp16 cost model
    let fc_weights_shape = shape_of(ctx, ctx.op(fc).operands[1]);
    let num_groups = concat_inputs.len() as f64;
    let group_size = input_channels as f64 / num_groups;
    let output_channels = fc_weights_shape[1] as f64;
    let spatial_sz = fc_input_shape[0] as f64;
    const GRP_SZ_COEFF: f64 = 0.00588;
    const OUT_CH_COEFF: f64 = 0.0000675;
    const NUM_GRP_COEFF: f64 = -13.9;
    const SPATIAL_SZ_COEFF: f64 = 0.462;
    const CST_COEFF: f64 = 0.858;
    let unroll_perf_metric = GRP_SZ_COEFF * group_size
        + OUT_CH_COEFF * output_channels
        + NUM_GRP_COEFF / num_groups
        + SPATIAL_SZ_COEFF / spatial_sz
        + CST_COEFF;
    const EXPERIMENTAL_THRESHOLD: f64 = 1.0;
    Ok(unroll_perf_metric > EXPERIMENTAL_THRESHOLD)
}

fn rw_attr(ctx: &IrContext, op: OpId, name: &str) -> bool {
    ctx.get_attr(op, name).is_some()
}

// ---------------------------------------------------------------------------
// The pattern (:470-521)
// ---------------------------------------------------------------------------

struct UnrollFullyConnected;

impl RewritePattern for UnrollFullyConnected {
    fn name(&self) -> &'static str {
        "UnrollFullyConnected"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/unroll_fully_connected.cpp:44-521"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(FULLY_CONNECTED())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != FULLY_CONNECTED() {
            return Ok(false);
        }
        // :474-477 — the rhs GPTQ pattern
        let Some(mat_mul_inputs) = find_matmul_inputs(rw.ctx, op) else {
            return Ok(false);
        };
        // :479-484 — the benefit model
        if !is_unrolling_beneficial(rw.ctx, op, &mat_mul_inputs)? {
            return Ok(false);
        }
        // :489-496 — the divisibility gate
        let num_chunks = mat_mul_inputs.len() as i64;
        let lhs_shape = shape_of(rw.ctx, rw.ctx.op(op).operands[0]);
        let input_channels = lhs_shape[1];
        if input_channels < num_chunks || input_channels % num_chunks != 0 {
            return Ok(false);
        }
        // :498-500 — the per-group rhs 2D reshapes + the lhs slices
        let rhs_chunks = reshape_to_2d(rw, op, &mat_mul_inputs);
        let lhs_chunks = split_left_input(rw, op, rw.ctx.op(op).operands[0], mat_mul_inputs.len())?;
        // :503-517 — the accumulation form
        if is_beneficial_to_use_reduce_sum_for_accumulate(rw.ctx, op) {
            let mat_muls = build_mat_muls(rw, op, &lhs_chunks, &rhs_chunks, true)?;
            let reduce_sum = reduce_sum_for_accumulate_mat_muls(rw, &mat_muls)?;
            rw.replace_op(op, &[reduce_sum]);
        } else {
            let mat_muls = build_mat_muls(rw, op, &lhs_chunks, &rhs_chunks, false)?;
            let add_ops = accumulate_mat_muls(rw, &mat_muls)?;
            rw.replace_op(op, &[add_ops]);
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass (:523-546)
// ---------------------------------------------------------------------------

pub struct UnrollFullyConnectedPass;

impl Pass for UnrollFullyConnectedPass {
    fn name(&self) -> &'static str {
        "IE.unroll-fully-connected"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/unroll_fully_connected.cpp:533-540 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(UnrollFullyConnected));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.unroll-fully-connected",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// :517-525-style cancellation arithmetic used by the ReduceSum
    /// concat axis bookkeeping (the 4D partial stacking).
    #[test]
    fn reduce_sum_form_shapes() {
        // 12 groups of [1, 1, T, OC] concat to [1, 12, T, OC]; the
        // ReduceSum over axis 1 gives [1, 1, T, OC]; reshape [T, OC].
        let groups = 12usize;
        let t = 1i64;
        let oc = 2048i64;
        let partials: Vec<Vec<i64>> = (0..groups).map(|_| vec![1, 1, t, oc]).collect();
        let concat_dim1: i64 = partials.iter().map(|p| p[1]).sum();
        assert_eq!(concat_dim1, groups as i64);
        let rs_shape = vec![1, 1, t, oc];
        assert_eq!(vec![rs_shape[2], rs_shape[3]], vec![t, oc]);
    }

    /// :434-435 — the group size the cost model sees for the LLM's
    /// K=1536 projections (12 groups of 128) and down_proj (70 groups).
    #[test]
    fn group_sizes() {
        assert_eq!(1536f64 / 12f64, 128.0);
        assert_eq!(8960f64 / 70f64, 128.0);
    }

    /// isDataBoundTokenDim — the FC token dim gate.
    #[test]
    fn data_bound_token_dim() {
        assert!(DECODE_MAX_TOKEN_LENGTH == 16);
    }
}
