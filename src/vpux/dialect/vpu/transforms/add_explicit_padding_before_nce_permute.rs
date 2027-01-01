//! VPU.AddExplicitPaddingBeforeNCEPermute —
//! dialect/VPU/transforms/passes/add_explicit_padding_before_nce_permute.cpp
//! (159 l), 1:1. The LLM Compressor campaign rung 1.5: the prefill
//! shape's VPU.NCE.Permute products (the PermuteQuantize conversions)
//! reach this member — the previous no-op-proof gate (AbsentOp
//! NCE.Permute) broke on their presence.
//!
//! The pass guards the NCE.Permute channel-expansion NaN hazard: an
//! NCE.Permute whose expanded channels exceed its input's feeds
//! uninitialized lanes into users that compute on channels; a zeros
//! const + a C-axis Concat in front of the permute makes the padding
//! explicit. `isExplicitPadNeeded` (:76-90) fires ONLY when the output
//! elem type is F16 AND expandedChannels != inputChannels AND some
//! user propagates the expanded lanes (`userNeedsExplicitPad`
//! :52-90 — a channel-slicing VPU.Slice and a sparse-weights NCE op
//! both decline; the channelless NCE family recurses past its users;
//! view-likes recurse; everything else needs the pad).
//!
//! THE LOUD REWRITE ARM: `insertExplicitPad` (:95-119 — the zeros
//! const + the Concat + the rebuilt permute) has NO carrier — every
//! NCE.Permute on the LFM2.5 prefill graph declines at the second
//! gate (f16 output + expandedChannels == inputChannels == 16) — and
//! stays a loud error, the MoveThroughScatterUpdate convention.

use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.AddExplicitPaddingBeforeNCEPermute";

/// `isSliceOnChannels` (:36-50): a VPU.Slice whose channel window
/// (offsets[C] + sizes[C]) stops short of the source's C — it would
/// slice the expanded op back to the original channels.
fn is_slice_on_channels(ctx: &IrContext, user: OpId) -> bool {
    if ctx.op(user).name != OpName::new("VPU", "Slice") {
        return false;
    }
    let in_shape = ctx.value(ctx.op(user).operands[0]).ty.shape.raw().to_vec();
    let offsets = ctx
        .get_attr(user, "static_offsets")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec());
    let sizes = ctx
        .get_attr(user, "static_sizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec());
    match (offsets, sizes) {
        (Some(o), Some(s)) if o.len() == 4 && s.len() == 4 => o[1] + s[1] < in_shape[1],
        _ => false,
    }
}

/// The VPU-dialect ViewLikeOpInterface membership the recursion walks
/// (:82-85 — llvm::any_of over the result's users). The substrate's
/// VPU view-op spellings; the arm is unreachable on every current
/// carrier (the gate declines before the recursion).
fn is_vpu_view_like(ctx: &IrContext, op: OpId) -> bool {
    ctx.op(op).name.dialect == "VPU"
        && matches!(
            ctx.op(op).name.op.as_str(),
            "AffineReshape"
                | "Reshape"
                | "Squeeze"
                | "Unsqueeze"
                | "Slice"
                | "StridedSlice"
                | "PermuteCast"
                | "QuantizeCast"
                | "ShapeCast"
                | "LayoutCast"
                | "Expand"
                | "ConcatView"
                | "Upsampling"
        )
}

/// `userNeedsExplicitPad` (:52-90).
fn user_needs_explicit_pad(ctx: &IrContext, user: OpId, nce_permute_input_channels: i64) -> bool {
    // :46-52 — a channel-slicing VPU.Slice declines
    if is_slice_on_channels(ctx, user) {
        return false;
    }
    // :54-60 — an NCE op with SPARSE weights declines (expanded
    // activation lanes never reach the compute). No SparseTensorType
    // exists on this substrate — the arm is unreachable, not skipped.
    // :66-81 — the channelless NCE family: producesSlicedChannels
    // declines directly, else the answer is the USERS' answer
    let name = ctx.op(user).name.clone();
    if name.dialect == "VPU"
        && matches!(
            name.op.as_str(),
            "NCE.MaxPool" | "NCE.DepthConvolution" | "NCE.AveragePool" | "NCE.Eltwise"
        )
    {
        let result_shape = ctx.value(ctx.op(user).results[0]).ty.shape.raw().to_vec();
        let produces_sliced_channels = result_shape[1] <= nce_permute_input_channels;
        if produces_sliced_channels {
            return false;
        }
        return ctx
            .value(ctx.op(user).results[0])
            .uses
            .iter()
            .any(|u| user_needs_explicit_pad(ctx, u.op, nce_permute_input_channels));
    }
    // :82-86 — view-likes recurse
    if is_vpu_view_like(ctx, user) {
        return ctx
            .value(ctx.op(user).results[0])
            .uses
            .iter()
            .any(|u| user_needs_explicit_pad(ctx, u.op, nce_permute_input_channels));
    }
    // :88 — everything else propagates the expanded lanes
    true
}

/// `isExplicitPadNeeded` (:76-92): F16 output AND
/// expandedChannels != inputChannels AND a user needing the pad.
fn is_explicit_pad_needed(ctx: &IrContext, op: OpId) -> bool {
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    // :82-83 — "Explicit Padding must be introduced only if output
    // element type of NCE Permute is FP16 and output channels are
    // greater than input channels"
    if out_ty.elem_type != crate::vpux::ir::types::ElemType::F16 {
        return false;
    }
    let expanded_channels = ctx
        .get_attr(op, "expanded_channels")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    let input_channels = in_ty.shape.raw()[1];
    if expanded_channels == input_channels {
        return false;
    }
    // :86-90 — any user needing the pad
    let out = ctx.op(op).results[0];
    ctx.value(out)
        .uses
        .iter()
        .any(|u| user_needs_explicit_pad(ctx, u.op, input_channels))
}

pub struct AddExplicitPaddingBeforeNCEPermutePass;

impl Pass for AddExplicitPaddingBeforeNCEPermutePass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/add_explicit_padding_before_nce_permute.cpp:94-127"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // safeRunOnFunc (:121-127) — func.walk over the NCE.Permutes
        // (the walk snapshot; the rewritten permute declines the gate
        // itself — inputChannels == expandedChannels by construction)
        for body in crate::vpux::passes::ie::func_bodies(module) {
            let permutes: Vec<OpId> = module
                .walk_block(body)
                .into_iter()
                .filter(|&o| {
                    module.op(o).block.is_some()
                        && module.op(o).name == OpName::new("VPU", "NCE.Permute")
                })
                .collect();
            for op in permutes {
                if module.op(op).block.is_none() {
                    continue;
                }
                if is_explicit_pad_needed(module, op) {
                    // insertExplicitPad (:95-119) — the zeros const +
                    // the C-axis Concat + the rebuilt permute. No
                    // carrier: every current-graph NCE.Permute declines
                    // above (f16 + equal channels).
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "insertExplicitPad at '{:?}' — the rewrite arm \
                             (add_explicit_padding_before_nce_permute.cpp:95-119) is not \
                             translated (no carrier: every NCE.Permute on the current \
                             graphs declines at expandedChannels == inputChannels)",
                            module.op(op).loc
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// An NCE.Permute over [1,16,1,2048] NCHW -> NHWC with
    /// expanded_channels 16 (the LFM prefill form): the pass declines
    /// at expandedChannels == inputChannels — a no-op.
    #[test]
    fn equal_channels_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 1, 2048], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let nce = b.create(
                OpName::new("VPU", "NCE.Permute"),
                vec![arg],
                vec![f16(vec![1, 16, 1, 2048], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                nce,
                "expanded_channels",
                crate::vpux::ir::Attribute::Int {
                    value: 16,
                    width: 64,
                },
            );
            b.ctx().set_attr(
                nce,
                "dst_elem_type",
                crate::vpux::ir::Attribute::Str("F16".into()),
            );
            b.ctx().set_attr(
                nce,
                "dst_order",
                crate::vpux::ir::Attribute::Opaque("NHWC".into()),
            );
            // a non-view-like user: the pad WOULD be needed if the
            // channels differed
            let nv = b.ctx().op(nce).results[0];
            let conv = b.create(
                OpName::new("VPU", "NCE.Convolution"),
                vec![nv],
                vec![f16(vec![1, 16, 1, 2048], DimsOrder::NHWC)],
                body,
            );
            let _ = conv;
            let cv = b.ctx().op(nce).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        AddExplicitPaddingBeforeNCEPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name == OpName::new("VPU", "NCE.Permute"))
                .count(),
            1,
            "equal channels: no pad inserted"
        );
    }

    /// The f32-output decline: the elem-type gate fires first.
    #[test]
    fn f32_output_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 1, 2048], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let nce = b.create(
                OpName::new("VPU", "NCE.Permute"),
                vec![arg],
                vec![NdType::new(
                    Shape(vec![1, 32, 1, 2048]),
                    DimsOrder::NHWC,
                    ElemType::F32,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx().set_attr(
                nce,
                "expanded_channels",
                crate::vpux::ir::Attribute::Int {
                    value: 32,
                    width: 64,
                },
            );
            let nv = b.ctx().op(nce).results[0];
            b.create(OpName::new("func", "return"), vec![nv], vec![], body);
        }
        AddExplicitPaddingBeforeNCEPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name == OpName::new("VPU", "NCE.Permute"))
                .count(),
            1,
            "f32 output: no pad inserted"
        );
    }

    /// The channel-slicing user declines the recursion (NaN lanes are
    /// sliced away before any compute) — and the view-like recursion
    /// passes a channel-slicing Slice THROUGH to its own users.
    #[test]
    fn slice_on_channels_declines_the_user_walk() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 1, 2048], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let nce = b.create(
                OpName::new("VPU", "NCE.Permute"),
                vec![arg],
                vec![f16(vec![1, 32, 1, 2048], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                nce,
                "expanded_channels",
                crate::vpux::ir::Attribute::Int {
                    value: 32,
                    width: 64,
                },
            );
            let nv = b.ctx().op(nce).results[0];
            // the channel-slicing VPU.Slice: [1,32,1,2048] -> [1,16,1,2048]
            let sl = b.create(
                OpName::new("VPU", "Slice"),
                vec![nv],
                vec![f16(vec![1, 16, 1, 2048], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                sl,
                "static_offsets",
                crate::vpux::ir::Attribute::IntArray(vec![0, 0, 0, 0]),
            );
            b.ctx().set_attr(
                sl,
                "static_sizes",
                crate::vpux::ir::Attribute::IntArray(vec![1, 16, 1, 2048]),
            );
            let sv = b.ctx().op(sl).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        AddExplicitPaddingBeforeNCEPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name == OpName::new("VPU", "NCE.Permute"))
                .count(),
            1,
            "the channel-slicing user declines: no pad inserted"
        );
    }

    /// The firing form (f16 + expandedChannels > inputChannels + a
    /// compute user): the loud rewrite arm.
    #[test]
    fn firing_form_is_loud() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 1, 2048], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let nce = b.create(
                OpName::new("VPU", "NCE.Permute"),
                vec![arg],
                vec![f16(vec![1, 32, 1, 2048], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                nce,
                "expanded_channels",
                crate::vpux::ir::Attribute::Int {
                    value: 32,
                    width: 64,
                },
            );
            let nv = b.ctx().op(nce).results[0];
            let conv = b.create(
                OpName::new("VPU", "NCE.Convolution"),
                vec![nv],
                vec![f16(vec![1, 32, 1, 2048], DimsOrder::NHWC)],
                body,
            );
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        let err = AddExplicitPaddingBeforeNCEPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert!(err.message.contains("insertExplicitPad"));
    }
}
