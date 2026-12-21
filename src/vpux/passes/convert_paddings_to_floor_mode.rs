//! `IE::createConvertPaddingsToFloorModePass` — dialect/IE/transforms/
//! passes/convert_paddings_to_floor_mode.cpp (235 l), 1:1.
//!
//! The pipeline position: the SECOND member of
//! `buildAdjustForVPUPipeline` (dialect/IE/transforms/pipelines.cpp:383)
//! — before every downstream conversion pass reads the pool/conv pads.
//!
//! safeRunOnFunc (:58-84) walks the func and retypes EVERY pool/conv:
//! MaxPool/MaxPool8/AvgPool/AvgPool16 via updatePoolOperation
//! (:128-177), AvgPool/AvgPool16 additionally through
//! updateAvgPoolOperation (:180-195, the exclude_pads stamp), and
//! Convolution/GroupConvolution via updateConvOperation (:198-225, the
//! kernel taken from the FILTER shape's spatial dims — :203-208 — and
//! no rounding_type write; convs have no rounding attr).
//!
//! cvtPaddingsToFloorMode (:94-126) per spatial axis: the floor-mode
//! input size `(outSize - 1) * stride - padBegin - padEnd + kernel`
//! with the DILATED kernel `kernel * dilation - (dilation - 1)`
//! (:123); the end pad absorbs the difference
//! `padEnd += inputSizeFloor - inputSize` (:98), then clamps to >= 0
//! (:143-145/:167-169/:216-218). The reference run is UNCONDITIONAL —
//! every pool gets rounding_type = FLOOR stamped (:152/:176), a
//! floor-rounded pool rewrites identical values.

use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const MAX_POOL: fn() -> OpName = || OpName::new("IE", "MaxPool");
const MAX_POOL8: fn() -> OpName = || OpName::new("IE", "MaxPool8");
const AVG_POOL: fn() -> OpName = || OpName::new("IE", "AvgPool");
const AVG_POOL16: fn() -> OpName = || OpName::new("IE", "AvgPool16");
const CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
const GROUP_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "GroupConvolution");

// (:26-28) — the kernel is rank-2 smaller than the input (NCHW input,
// XY kernel; NCDHW input, XYZ kernel)
const INPUT_AND_KERNEL_SIZE_DIFF: usize = 2;

/// parseIntArrayAttr<int64_t> over either attr spelling — the .td
/// pretty name (`kernel_size`) rides the lit-parsed forms; the
/// frontend imports stamp the short key (`kernel`).
fn int_array(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

/// kernel_size with the frontend's short-key fallback (the dual
/// spelling of is_supported.rs:551-554).
fn kernel_size_attr(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    int_array(ctx, op, "kernel_size").or_else(|| int_array(ctx, op, "kernel"))
}

/// (:90-92) inferInputSizeFloor.
fn infer_input_size_floor(
    output_size: i64,
    pad_begin: i64,
    pad_end: i64,
    kernel: i64,
    stride: i64,
) -> i64 {
    (output_size - 1) * stride - pad_begin - pad_end + kernel
}

/// (:94-99) — the per-axis end-pad absorb. Returns Err on the
/// VPUX_THROW_UNLESS size-mismatch guards (:105-108).
fn cvt_axis(
    input_size: i64,
    output_size: i64,
    kernel: i64,
    stride: i64,
    pad_begin: i64,
    pad_end: &mut i64,
) {
    let input_size_floor = infer_input_size_floor(output_size, pad_begin, *pad_end, kernel, stride);
    *pad_end += input_size_floor - input_size;
}

/// (:101-126) cvtPaddingsToFloorMode over the spatial axes; the
/// effective kernel folds the dilation (:123).
fn cvt_paddings(
    in_shape: &[i64],
    out_shape: &[i64],
    kernel: &[i64],
    strides: &[i64],
    dilations: &[i64],
    pads_begin: &mut [i64],
    pads_end: &mut [i64],
) -> Result<(), String> {
    let ksdp_size = in_shape.len() - INPUT_AND_KERNEL_SIZE_DIFF;
    if in_shape.len() != out_shape.len() {
        return Err(format!(
            "Wrong input/output shape: {in_shape:?} vs {out_shape:?}"
        ));
    }
    if kernel.len() != ksdp_size
        || strides.len() != ksdp_size
        || dilations.len() != ksdp_size
        || pads_begin.len() != ksdp_size
        || pads_end.len() != ksdp_size
        || ksdp_size < 2
    {
        return Err(format!(
            "Wrong kernel/strides/dilations/padsBegin/padsEnd: k={kernel:?} s={strides:?} \
             d={dilations:?} pb={pads_begin:?} pe={pads_end:?} ksdp={ksdp_size}"
        ));
    }
    for idx in 0..ksdp_size {
        let dim = idx + INPUT_AND_KERNEL_SIZE_DIFF;
        let dilation_axis = dilations[idx];
        let kernel_axis = kernel[idx] * dilation_axis - (dilation_axis - 1);
        cvt_axis(
            in_shape[dim],
            out_shape[dim],
            kernel_axis,
            strides[idx],
            pads_begin[idx],
            &mut pads_end[idx],
        );
    }
    Ok(())
}

fn shape_of(ctx: &IrContext, value: crate::vpux::ir::ValueId) -> Vec<i64> {
    ctx.value(value).ty.shape.raw().to_vec()
}

/// (:128-153) updatePoolOperation — the generic pool arm (dilations
/// default 1; MaxPool8 carries the attr). AvgPool16 rides the
/// explicit-dilations template at :155-177 (same body).
fn update_pool(ctx: &mut IrContext, op: OpId, with_dilations: bool) -> Result<(), String> {
    let od = ctx.op(op);
    let in_shape = shape_of(ctx, od.operands[0]);
    let out_shape = shape_of(ctx, od.results[0]);
    let kernel = kernel_size_attr(ctx, op).ok_or("no kernel_size")?;
    let strides = int_array(ctx, op, "strides").ok_or("no strides")?;
    let dilations = if with_dilations {
        int_array(ctx, op, "dilations").ok_or("no dilations")?
    } else {
        vec![1i64; kernel.len()]
    };
    let mut pads_begin = int_array(ctx, op, "pads_begin").ok_or("no pads_begin")?;
    let mut pads_end = int_array(ctx, op, "pads_end").ok_or("no pads_end")?;

    cvt_paddings(
        &in_shape,
        &out_shape,
        &kernel,
        &strides,
        &dilations,
        &mut pads_begin,
        &mut pads_end,
    )?;
    for pe in pads_end.iter_mut() {
        *pe = (*pe).max(0);
    }

    ctx.set_attr(op, "pads_begin", Attribute::IntArray(pads_begin));
    ctx.set_attr(op, "pads_end", Attribute::IntArray(pads_end));
    // IE::RoundingTypeAttr::get(ctx, FLOOR) — the enum attr's canonical
    // print spelling (the lit form round-trips verbatim; the
    // is_supported FLOOR reads match the Opaque/Str spellings alike)
    ctx.set_attr(
        op,
        "rounding_type",
        Attribute::Opaque("#IE.rounding_type<FLOOR>".into()),
    );
    Ok(())
}

/// (:180-195) updateAvgPoolOperation — the exclude_pads stamp when the
/// CEIL tail growth materialized pads on an originally-unpooled input
/// (`padsEndOriginal` all-zero and changed — :188-193).
fn update_avg_pool(ctx: &mut IrContext, op: OpId, with_dilations: bool) -> Result<(), String> {
    let pads_end_original = int_array(ctx, op, "pads_end").ok_or("no pads_end")?;
    let pads_begin_original = int_array(ctx, op, "pads_begin").ok_or("no pads_begin")?;
    update_pool(ctx, op, with_dilations)?;
    let pads_end = int_array(ctx, op, "pads_end").ok_or("no pads_end")?;
    let _ = &pads_begin_original;
    let no_pads =
        pads_begin_original.iter().all(|&v| v == 0) && pads_end_original.iter().all(|&v| v == 0);
    if no_pads && pads_end != pads_end_original {
        // mlir::UnitAttr::get — the bare-key unit form
        ctx.set_attr(op, "exclude_pads", Attribute::Unit);
    }
    Ok(())
}

/// (:198-225) updateConvOperation — the kernel from the filter's
/// spatial dims (filterShape[2..], :205-208); no rounding_type write.
fn update_conv(ctx: &mut IrContext, op: OpId) -> Result<(), String> {
    let od = ctx.op(op);
    let in_shape = shape_of(ctx, od.operands[0]);
    let filter_shape = shape_of(ctx, od.operands[1]);
    let out_shape = shape_of(ctx, od.results[0]);
    let kernel: Vec<i64> = filter_shape[INPUT_AND_KERNEL_SIZE_DIFF..].to_vec();
    let strides = int_array(ctx, op, "strides").ok_or("no strides")?;
    let dilations = int_array(ctx, op, "dilations").ok_or("no dilations")?;
    let mut pads_begin = int_array(ctx, op, "pads_begin").ok_or("no pads_begin")?;
    let mut pads_end = int_array(ctx, op, "pads_end").ok_or("no pads_end")?;

    cvt_paddings(
        &in_shape,
        &out_shape,
        &kernel,
        &strides,
        &dilations,
        &mut pads_begin,
        &mut pads_end,
    )?;
    for pe in pads_end.iter_mut() {
        *pe = (*pe).max(0);
    }

    ctx.set_attr(op, "pads_begin", Attribute::IntArray(pads_begin));
    ctx.set_attr(op, "pads_end", Attribute::IntArray(pads_end));
    Ok(())
}

pub struct ConvertPaddingsToFloorModePass;

impl Pass for ConvertPaddingsToFloorModePass {
    fn name(&self) -> &'static str {
        "IE.convert-paddings-to-floor-mode"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_paddings_to_floor_mode.cpp:58-235 + pipelines.cpp:383"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let ops = module.walk_block(body);
            for op in ops {
                let name = module.op(op).name.clone();
                let res = if name == MAX_POOL() {
                    update_pool(module, op, false).map_err(|e| (e, op))
                } else if name == MAX_POOL8() {
                    update_pool(module, op, true).map_err(|e| (e, op))
                } else if name == AVG_POOL() {
                    update_avg_pool(module, op, false).map_err(|e| (e, op))
                } else if name == AVG_POOL16() {
                    update_avg_pool(module, op, true).map_err(|e| (e, op))
                } else if name == CONVOLUTION() || name == GROUP_CONVOLUTION() {
                    update_conv(module, op).map_err(|e| (e, op))
                } else {
                    continue;
                };
                res.map_err(|(e, op)| PassError {
                    pass: self.name(),
                    message: format!("{e} — at {:?} ({})", module.op(op).loc, module.op(op).name),
                })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder, ValueId};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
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
        // a placeholder producer for the func argument value
        let src = build(
            ctx,
            OpName::new("IE", "FakeQuantize"),
            vec![],
            t.clone(),
            body,
        );
        ctx.op(src).results[0]
    }

    fn get_ints(ctx: &IrContext, op: OpId, key: &str) -> Vec<i64> {
        int_array(ctx, op, key).unwrap()
    }

    /// The Convolution5D lit case: pads [2,2,2]/[2,2,2] over a
    /// stride-2 kernel-3 input — the ceil tail folds into pads_end
    /// [1,1,1] (kernel 3: floor input = (20-1)*2-2-2+3 = 37 > 38 ->
    /// padEnd = 2 + 37-38 = 1).
    #[test]
    fn test_conv_5d_lit_case() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 3, 38, 38, 38], ElemType::F32), body);
        let f_v = arg(&mut ctx, ty(vec![16, 3, 3, 3, 3], ElemType::F32), body);
        let conv = build(
            &mut ctx,
            CONVOLUTION(),
            vec![in_v, f_v],
            ty(vec![1, 16, 20, 20, 20], ElemType::F32),
            body,
        );
        for (k, v) in [
            ("strides", vec![2, 2, 2]),
            ("dilations", vec![1, 1, 1]),
            ("pads_begin", vec![2, 2, 2]),
            ("pads_end", vec![2, 2, 2]),
        ] {
            ctx.set_attr(conv, k, Attribute::IntArray(v));
        }
        let mut pass = ConvertPaddingsToFloorModePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert_eq!(get_ints(&ctx, conv, "pads_begin"), vec![2, 2, 2]);
        assert_eq!(get_ints(&ctx, conv, "pads_end"), vec![1, 1, 1]);
        assert!(ctx.get_attr(conv, "rounding_type").is_none());
    }

    /// The AvgPoolExcludePadEnabled lit case: an originally-unpadded
    /// CEIL pool gains pads_end [1,1] -> exclude_pads stamps + the
    /// FLOOR rounding (30 -> 15 at stride 2 kernel 3: floor input =
    /// (15-1)*2-0-0+3 = 31 > 30 -> padEnd = 0 + 31-30 = 1).
    #[test]
    fn test_avgpool_exclude_pads() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 16, 30, 30], ElemType::F32), body);
        let pool = build(
            &mut ctx,
            AVG_POOL(),
            vec![in_v],
            ty(vec![1, 16, 15, 15], ElemType::F32),
            body,
        );
        for (k, v) in [
            ("kernel_size", vec![3, 3]),
            ("strides", vec![2, 2]),
            ("pads_begin", vec![0, 0]),
            ("pads_end", vec![0, 0]),
        ] {
            ctx.set_attr(pool, k, Attribute::IntArray(v));
        }
        ctx.set_attr(
            pool,
            "rounding_type",
            Attribute::Opaque("#IE.rounding_type<CEIL>".into()),
        );
        let mut pass = ConvertPaddingsToFloorModePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert_eq!(get_ints(&ctx, pool, "pads_end"), vec![1, 1]);
        assert_eq!(ctx.get_attr(pool, "exclude_pads"), Some(&Attribute::Unit));
        assert_eq!(
            ctx.get_attr(pool, "rounding_type"),
            Some(&Attribute::Opaque("#IE.rounding_type<FLOOR>".into()))
        );
    }

    /// A floor-rounded pool rewrites identical values and gains NO
    /// exclude_pads (the value-neutrality class the corpus byte gates
    /// arbitrate — the reference runs this pass on every graph).
    #[test]
    fn test_floor_pool_unchanged() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 512, 38, 38], ElemType::F32), body);
        let pool = build(
            &mut ctx,
            MAX_POOL(),
            vec![in_v],
            ty(vec![1, 512, 19, 19], ElemType::F32),
            body,
        );
        for (k, v) in [
            ("kernel_size", vec![1, 1]),
            ("strides", vec![2, 2]),
            ("pads_begin", vec![0, 0]),
            ("pads_end", vec![0, 0]),
        ] {
            ctx.set_attr(pool, k, Attribute::IntArray(v));
        }
        let mut pass = ConvertPaddingsToFloorModePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert_eq!(get_ints(&ctx, pool, "pads_begin"), vec![0, 0]);
        assert_eq!(get_ints(&ctx, pool, "pads_end"), vec![0, 0]);
        assert!(ctx.get_attr(pool, "exclude_pads").is_none());
        assert_eq!(
            ctx.get_attr(pool, "rounding_type"),
            Some(&Attribute::Opaque("#IE.rounding_type<FLOOR>".into()))
        );
    }

    /// MaxPool8 carries dilations and TWO results — the shape read
    /// stays on the first (:131 getShape(op.getOutput())). The lit
    /// case: kernel [3,5] strides [2,1] dilations [2,2] pads
    /// [0,2]/[0,2] -> pads_end [1,2] (H: kernel_eff 5, floor input
    /// (14-1)*2-0-2+5 = 29 < 30 -> padEnd 2-1 = 1; W: kernel_eff 9,
    /// floor input (26-1)*1-2-2+9 = 30 == 30 -> padEnd unchanged 2).
    #[test]
    fn test_maxpool8_dilated_two_results() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in_v = arg(&mut ctx, ty(vec![1, 3, 30, 30], ElemType::F16), body);
        let pool = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                MAX_POOL8(),
                vec![in_v],
                vec![
                    ty(vec![1, 3, 14, 26], ElemType::F16),
                    ty(vec![1, 3, 14, 26], ElemType::I32),
                ],
                body,
            )
        };
        for (k, v) in [
            ("kernel_size", vec![3, 5]),
            ("strides", vec![2, 1]),
            ("dilations", vec![2, 2]),
            ("pads_begin", vec![0, 2]),
            ("pads_end", vec![0, 2]),
        ] {
            ctx.set_attr(pool, k, Attribute::IntArray(v));
        }
        let mut pass = ConvertPaddingsToFloorModePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        assert_eq!(get_ints(&ctx, pool, "pads_end"), vec![1, 2]);
    }
}
