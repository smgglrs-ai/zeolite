//! `IE::createFuseActivationOpsPass` — dialect/IE/transforms/rewriters/
//! fuse_activation_ops.cpp (303 l), 1:1 (the corpus-relevant surface).
//!
//! The pipeline position: the trace's member 165 — the AdjustForVU
//! rewriter executor (`IE::createAdjustForVPUPipelineRewriterExecutorPass`,
//! pipelines.cpp:395) carrying the "fuse-activation-ops-set" rewriter set
//! (registerFuseActivationOpsRewriters, fuse_activation_ops.cpp:292-298).
//! Verified against a live reference dump at the exact position: mnist-12
//! BEFORE member 165 carries `IE.ReLU(%Convolution28)` / `IE.ReLU
//! (%Convolution110)`; AFTER both convs carry
//! `post_op = #IE.Relu<>` and the IE.ReLU ops are GONE (the
//! member-165 AFTER dump, scripts/vpux-refdump.sh mnist-12
//! AdjustForVPUPipelineRewriterExecutor AFTER).
//!
//! safeRunOnFunc's pattern set (:279-287, benefit order —
//! utils/passes.cpp:17-19 benefitHigh=3/Mid=2/Low=1):
//! - `SwapSliceWithActivation` (benefitHigh 3, :188-253) — TRANSLATED
//!   (corpus no-op: it needs a unary eltwise activation directly after
//!   an IE.Slice whose source is a LayerWithPostOp producer — the
//!   corpus Slices read AffineReshape/Expand chains).
//! - `FuseClampRewriter` (benefitMid 2, :135-178) — TRANSLATED as the
//!   loud arm: it roots at IE.ClampOp, which does not exist on the
//!   corpus (the reference's own pre-conversion inventories carry
//!   none); the pattern declines every non-Clamp root by construction.
//! - `FusePostOpsRewriter` (benefitLow 1, :54-129) — TRANSLATED: the
//!   mnist route (IE.ReLU after the bias-folded IE.Convolution becomes
//!   `post_op = #IE.Relu<>` on the conv, the ReLU erased). zdec2's
//!   IE.Swish ops hit `isSupportedHWPostOp`'s Default arm
//!   (NPU37XX/dialect/VPU/IR/layer_post_ops.cpp:79-83 — the arch37xx
//!   model the 40XX registry reuses, interfaces_registry.cpp:39-40)
//!   and decline ("not supported on this HW platform").
//!
//! The substrate attr form: the reference stores ONE `IE::PostOpAttr`
//! on the producer under "post_op"; the substrate stores the attr's
//! MLIR PRINT FORM (`#IE.Relu<>`, ...) as an Opaque attr under the same
//! key, with the parameterized attrs' fields as sibling attrs
//! (`post_op_negative_slope`, `post_op_beta`) — the substrate's
//! one-key-per-.td-parameter convention (see dialect/vpu/nce.rs's PPE
//! form note). The dialect-side surface (`PostOpAttr`) lives in
//! dialect/ie.rs (both the pass and the PPE post-op callback read it).

use crate::vpux::dialect::ie::PostOpAttr;
use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};

/// ops_interfaces.cpp:186-242 `IE::attributizePostOp` — the op→attr map.
/// The PRelu arm (const-splat slopes → LeakyRelu, per-channel → PRelu)
/// is LOUD: no IE.PRelu exists on the corpus (all five entries).
fn attributize_post_op(ctx: &IrContext, op: OpId) -> Result<Option<PostOpAttr>, String> {
    let od = ctx.op(op);
    let name = od.name.to_string();
    match name.as_str() {
        "IE.ReLU" => Ok(Some(PostOpAttr::Relu)),
        "IE.LeakyRelu" => {
            // IE.LeakyReluOp::getNegativeSlopeAttr — the f64 slope param
            let slope = match ctx.get_attr(op, "negative_slope") {
                Some(Attribute::Float(f)) => *f,
                Some(_) => {
                    return Err(
                        "fuse-activation-ops: LeakyRelu negative_slope attr of unexpected form"
                            .into(),
                    )
                }
                None => 0.01,
            };
            Ok(Some(PostOpAttr::LeakyRelu {
                negative_slope: slope,
            }))
        }
        "IE.Tanh" => Ok(Some(PostOpAttr::Tanh)),
        "IE.Sigmoid" => Ok(Some(PostOpAttr::Sigmoid)),
        "IE.Swish" => {
            // :227-238 — beta_value attr, default 1.0; a non-const beta
            // operand returns nullptr (declines)
            let beta = match ctx.get_attr(op, "beta_value") {
                Some(Attribute::Float(f)) => Some(*f),
                Some(_) => {
                    return Err(
                        "fuse-activation-ops: Swish beta_value attr of unexpected form".into(),
                    )
                }
                None => None,
            };
            if ctx.get_attr(op, "beta").is_some() {
                return Err(
                    "fuse-activation-ops: the non-constant Swish beta operand form (the Swish \
                     canonicalizer's product) is not translated — no corpus path reaches it"
                        .into(),
                );
            }
            Ok(Some(PostOpAttr::Swish {
                beta: beta.unwrap_or(1.0),
            }))
        }
        "IE.Gelu" => Ok(Some(PostOpAttr::Gelu)),
        "IE.Exp" => Ok(Some(PostOpAttr::Exp)),
        "IE.HSwish" => Ok(Some(PostOpAttr::HSwish)),
        "IE.PRelu" => Err(
            "fuse-activation-ops: the PRelu arm of attributizePostOp (ops_interfaces.cpp:\
             210-222 — the const-slope fold to LeakyRelu / the per-channel PReluAttr) is not \
             translated — no IE.PRelu exists on the corpus"
                .into(),
        ),
        // the Eltwise-trait ops that are not activations (Add, Multiply,
        // ...) and every other op: the TypeSwitch Default arm → nullptr
        _ => Ok(None),
    }
}

/// NPU37XX/dialect/VPU/IR/layer_post_ops.cpp:130-143
/// `registerLayerWithPostOpModelInterface` — the IE ops the arch37xx
/// model (reused verbatim on 40XX, NPU40XX/interfaces_registry.cpp:39-40)
/// attaches `LayerWithPostOpModel` to. NOTE: the substrate's pool op is
/// IE.MaxPool8 at this position (the reference renamed MaxPool8→MaxPool
/// upstream of member 165); it is NOT in the set — the registration
/// attaches to IE::MaxPoolOp, and MaxPool declines Relu anyway
/// (layer_post_ops.cpp:50-56).
fn layer_with_post_op(name: &str) -> bool {
    matches!(
        name,
        "IE.Convolution"
            | "IE.TransposedConvolution"
            | "IE.GroupConvolution"
            | "IE.MaxPool"
            | "IE.AvgPool"
            | "IE.Add"
            | "IE.Subtract"
            | "IE.MatMul"
            | "IE.FullyConnected"
    )
}

/// layer_post_ops.cpp:46-84 `LayerWithPostOpModel::isSupportedHWPostOp`
/// — the Relu/LeakyRelu cases; the Default arm declines (Swish, Tanh,
/// Sigmoid, Gelu, Exp, HSwish, PRelu → "not supported on this HW
/// platform").
fn is_supported_post_op(ctx: &IrContext, main_op: OpId, post_op: &PostOpAttr) -> bool {
    let main_name = ctx.op(main_op).name.to_string();
    match post_op {
        PostOpAttr::Relu => {
            // :50-56 — MaxPool does not support fusing with Relu
            !matches!(main_name.as_str(), "IE.MaxPool")
        }
        PostOpAttr::LeakyRelu { .. } => {
            // :58-77 — MaxPool declines; the quantized-in/non-quantized-out
            // mix declines (no quantized ElemType on this substrate — the
            // branch is unreachable)
            !matches!(main_name.as_str(), "IE.MaxPool")
        }
        _ => false,
    }
}

/// ops_interfaces.cpp:352-402 `IE::getFusedClamp` — the no-clamp corpus
/// path: producerClamp == nullptr and consumerClamp == nullptr ⇒ the
/// optional carries nullptr (has_value, no clamp attr set). The
/// clamp-present paths (remapClampThroughActivation + the min/max
/// intersection + isSupportedClampProperties) are LOUD — no IE.Clamp
/// exists on the corpus.
fn get_fused_clamp(ctx: &IrContext, producer: OpId) -> Result<Option<Attribute>, String> {
    for key in ["clamp"] {
        if ctx.get_attr(producer, key).is_some() {
            return Err(
                "fuse-activation-ops: the clamp-fusion machinery (ops_interfaces.cpp:\
                 300-349 remapClampThroughActivation + getFusedClamp's min/max intersection) \
                 is not translated — no IE.Clamp exists on the corpus"
                    .into(),
            );
        }
    }
    Ok(None)
}

/// fuse_activation_ops.cpp:54-129 `FusePostOpsRewriter` — roots at the
/// IE::EltwiseOp trait (OpTraitRewritePattern), i.e. every elementwise
/// op; the match gates select the single-operand activations whose
/// producer is a LayerWithPostOp op.
struct FusePostOpsRewriter;

impl RewritePattern for FusePostOpsRewriter {
    fn name(&self) -> &'static str {
        "FuseActivationOps::FusePostOpsRewriter"
    }
    fn benefit(&self) -> u32 {
        1 // benefitLow
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/fuse_activation_ops.cpp:54-129"
    }
    fn match_and_rewrite(&self, post_op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let od = rw.ctx.op(post_op);
        // :71-74 — "PostOp is not supported for FP32" (the input's
        // element type)
        if od.operands.len() != 1 {
            // :97-101 — only single-input operations can attach
            return Ok(false);
        }
        let input = od.operands[0];
        if matches!(
            rw.ctx.value(input).ty.elem_type,
            crate::vpux::ir::types::ElemType::F32
        ) {
            return Ok(false);
        }
        // :76-78 — the postOp must be the only user of its input
        if rw.ctx.value(input).uses.len() != 1 {
            return Ok(false);
        }
        // :80-85 — the producer must be a LayerWithPostOp op
        let Some(producer) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if !layer_with_post_op(&rw.ctx.op(producer).name.to_string()) {
            return Ok(false);
        }
        // :92-96 — the producer must not already carry a post-op
        if rw.ctx.get_attr(producer, "post_op").is_some() {
            return Ok(false);
        }
        // :103-107 — attributizePostOp
        let Some(attr) = attributize_post_op(rw.ctx, post_op)? else {
            return Ok(false);
        };
        // :89-91 — isSupportedPostOp (the arch37xx model on 40XX)
        if !is_supported_post_op(rw.ctx, producer, &attr) {
            return Ok(false);
        }
        // :109-113 — getFusedClamp (the no-clamp corpus path)
        let fused_clamp = get_fused_clamp(rw.ctx, producer)?;
        // :115-126 — the fusion: the producer's result takes the postOp's
        // element type, the post_op attr lands on the producer, the
        // postOp is replaced by the producer's result
        let orig_elem = rw.ctx.value(od.results[0]).ty.elem_type;
        let producer_result = rw.ctx.op(producer).results[0];
        let mut new_ty = rw.ctx.value(producer_result).ty.clone();
        new_ty.elem_type = orig_elem;
        rw.ctx.values[producer_result.0 as usize].ty = new_ty;
        attr.set_on(rw.ctx, producer);
        if let Some(clamp) = fused_clamp {
            rw.update_attr(producer, "clamp", clamp);
        }
        let out = rw.ctx.op(producer).results[0];
        rw.replace_op(post_op, &[out]);
        Ok(true)
    }
}

/// fuse_activation_ops.cpp:135-178 `FuseClampRewriter` — roots at
/// IE.ClampOp; no IE.Clamp exists on the corpus, so the pattern is the
/// recorded loud arm (translated as the root gate: every non-Clamp op
/// declines by construction, matching OpRewritePattern<IE::ClampOp>).
struct FuseClampRewriter;

impl RewritePattern for FuseClampRewriter {
    fn name(&self) -> &'static str {
        "FuseActivationOps::FuseClampRewriter"
    }
    fn benefit(&self) -> u32 {
        2 // benefitMid
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/fuse_activation_ops.cpp:135-178"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Clamp"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<IE::ClampOp> — the root cast; every non-Clamp
        // op fails the match (the driver applies root-less pattern sets
        // to every op).
        if rw.ctx.op(op).name != OpName::new("IE", "Clamp") {
            return Ok(false);
        }
        Err(
            "fuse-activation-ops: FuseClampRewriter fired — the clamp-fusion machinery \
             (setClampOp + mergeClampAttrs, ops_interfaces.cpp:315-330) is not translated; \
             no IE.Clamp exists on the corpus"
                .into(),
        )
    }
}

/// fuse_activation_ops.cpp:188-253 `SwapSliceWithActivation` —
/// DPUOp → Slice → Activation becomes DPUOp → Activation → Slice
/// (benefitHigh; runs before FusePostOps so the activation can then
/// fuse into the producer).
struct SwapSliceWithActivation;

impl RewritePattern for SwapSliceWithActivation {
    fn name(&self) -> &'static str {
        "FuseActivationOps::SwapSliceWithActivation"
    }
    fn benefit(&self) -> u32 {
        3 // benefitHigh
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/fuse_activation_ops.cpp:188-253"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Slice"))
    }
    fn match_and_rewrite(&self, slice_op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // OpRewritePattern<IE::SliceOp> — the root cast
        if rw.ctx.op(slice_op).name != OpName::new("IE", "Slice") {
            return Ok(false);
        }
        let od = rw.ctx.op(slice_op);
        if od.operands.len() != 1 {
            return Ok(false);
        }
        let source = od.operands[0];
        // :206-208 — the slice result has exactly one user
        let result = od.results[0];
        if rw.ctx.value(result).uses.len() != 1 {
            return Ok(false);
        }
        // :210-214 — the user is a unary Eltwise op (an activation)
        let user = rw.ctx.value(result).uses[0].op;
        let user_od = rw.ctx.op(user);
        if user_od.operands.len() != 1 {
            return Ok(false);
        }
        if attributize_post_op(rw.ctx, user)?.is_none() {
            return Ok(false);
        }
        // :216-218 — the source has one use (the slice)
        if rw.ctx.value(source).uses.len() != 1 {
            return Ok(false);
        }
        // :220-227 — the source's producer is a post-op-free
        // LayerWithPostOp op
        let Some(producer) = rw.ctx.defining_op(source) else {
            return Ok(false);
        };
        if !layer_with_post_op(&rw.ctx.op(producer).name.to_string()) {
            return Ok(false);
        }
        if rw.ctx.get_attr(producer, "post_op").is_some() {
            return Ok(false);
        }
        // :229-234 — isSupportedPostOp
        let attr = attributize_post_op(rw.ctx, user)?.unwrap();
        if !is_supported_post_op(rw.ctx, producer, &attr) {
            return Ok(false);
        }
        // :236-251 — the swap: the activation retargets the unsliced
        // tensor (its result takes the source type with the activation's
        // element type), a new Slice lands after it
        let source_ty = rw.ctx.value(source).ty.clone();
        let activation_elem = rw.ctx.value(user_od.results[0]).ty.elem_type;
        let user_result = user_od.results[0];
        let offsets = rw
            .ctx
            .get_attr(slice_op, "static_offsets")
            .and_then(|a| a.as_int_array().map(<[i64]>::to_vec))
            .unwrap_or_default();
        let sizes = rw
            .ctx
            .get_attr(slice_op, "static_sizes")
            .and_then(|a| a.as_int_array().map(<[i64]>::to_vec))
            .unwrap_or_default();
        let base_loc = rw.ctx.op(slice_op).loc.clone().unwrap_or_default();
        crate::vpux::dialect::ie::set_operand(rw.ctx, user, 0, source);
        let mut new_user_ty = source_ty.clone();
        new_user_ty.elem_type = activation_elem;
        rw.ctx.values[user_result.0 as usize].ty = new_user_ty.clone();
        let new_slice = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("IE", "Slice"),
            vec![user_result],
            vec![new_user_ty],
            Some(crate::vpux::dialect::ie::append_loc_str(
                &base_loc, "swap_act",
            )),
            crate::vpux::ir::InsertPos::After(user),
        );
        rw.ctx
            .set_attr(new_slice, "static_offsets", Attribute::IntArray(offsets));
        rw.ctx
            .set_attr(new_slice, "static_sizes", Attribute::IntArray(sizes));
        // replaceAllUsesExcept(userResult, newSlice) + erase the old slice
        crate::vpux::dialect::ie::replace_all_uses_except(
            rw.ctx,
            user_result,
            rw.ctx.op(new_slice).results[0],
            new_slice,
        );
        rw.replace_op(slice_op, &[rw.ctx.op(new_slice).results[0]]);
        Ok(true)
    }
}

/// The AdjustForVU rewriter executor's fuse-activation-ops set —
/// `FuseActivationOpsPass::safeRunOnFunc` (:275-288):
/// applyPatternsGreedily over {SwapSliceWithActivation (3),
/// FuseClampRewriter (2), FusePostOpsRewriter (1)}.
pub struct FuseActivationOpsPass;

impl Pass for FuseActivationOpsPass {
    fn name(&self) -> &'static str {
        "IE.fuse-activation-ops"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/fuse_activation_ops.cpp:275-288 (the AdjustForVU rewriter executor's fuse-activation-ops set, member 165)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(SwapSliceWithActivation));
            set.add(Box::new(FuseClampRewriter));
            set.add(Box::new(FusePostOpsRewriter));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.fuse-activation-ops",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The mnist route (verified against the member-165 reference dump):
    /// ReLU(conv_out) fuses — the conv carries post_op = #IE.Relu<>,
    /// the ReLU is erased, the pool reads the conv result directly.
    #[test]
    fn relu_after_conv_fuses_as_post_op() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            b.ctx().op_mut(conv).loc = Some("Convolution28".into());
            let cv = b.ctx().op(conv).results[0];
            let relu = b.create(
                OpName::new("IE", "ReLU"),
                vec![cv],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let rv = b.ctx().op(relu).results[0];
            let pool = b.create(
                OpName::new("IE", "MaxPool8"),
                vec![rv],
                vec![f16(vec![1, 8, 14, 14])],
                body,
            );
            let pv = b.ctx().op(pool).results[0];
            b.create(OpName::new("func", "return"), vec![pv], vec![], body);
        }
        FuseActivationOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Convolution".to_string(),
                "IE.MaxPool8".to_string(),
                "func.return".to_string(),
            ]
        );
        let conv = ops[0];
        // the post_op attr, the reference print form
        assert_eq!(
            ctx.get_attr(conv, "post_op").map(|a| format!("{a:?}")),
            Some("Opaque(\"#IE.Relu<>\")".to_string())
        );
        // the pool reads the conv result (the ReLU replaced)
        assert_eq!(ctx.op(ops[1]).operands, vec![ctx.op(conv).results[0]]);
    }

    /// fuse_activation_ops.cpp:73-74 — an f32 input declines.
    #[test]
    fn f32_input_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![NdType::new(
                    Shape(vec![1, 8, 8, 8]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F32,
                    MemoryKind::DDR,
                )],
                body,
            );
            let cv = b.ctx().op(conv).results[0];
            let relu = b.create(
                OpName::new("IE", "ReLU"),
                vec![cv],
                vec![NdType::new(
                    Shape(vec![1, 8, 8, 8]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F32,
                    MemoryKind::DDR,
                )],
                body,
            );
            let rv = b.ctx().op(relu).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        FuseActivationOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "f32 declines");
    }

    /// layer_post_ops.cpp:79-83 — the arch37xx model's Default arm:
    /// Swish is NOT a supported post-op on this HW platform (the zdec2
    /// route — the Swishes stay ops).
    #[test]
    fn swish_declines_the_hw_model() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                OpName::new("IE", "MatMul"),
                vec![],
                vec![f16(vec![1, 256, 4, 2])],
                body,
            );
            let cv = b.ctx().op(conv).results[0];
            let swish = b.create(
                OpName::new("IE", "Swish"),
                vec![cv],
                vec![f16(vec![1, 256, 4, 2])],
                body,
            );
            b.ctx().set_attr(swish, "beta_value", Attribute::Float(1.0));
            let sv = b.ctx().op(swish).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        FuseActivationOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "Swish declines");
    }

    /// fuse_activation_ops.cpp:76-78 — a multi-use input declines (the
    /// producer's result feeds another op too).
    #[test]
    fn multi_use_input_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 8, 8])],
                body,
            );
            let cv = b.ctx().op(conv).results[0];
            let relu = b.create(
                OpName::new("IE", "ReLU"),
                vec![cv],
                vec![f16(vec![1, 8, 8, 8])],
                body,
            );
            let rv = b.ctx().op(relu).results[0];
            let other = b.create(
                OpName::new("IE", "AvgPool"),
                vec![cv],
                vec![f16(vec![1, 8, 4, 4])],
                body,
            );
            let ov = b.ctx().op(other).results[0];
            b.create(OpName::new("func", "return"), vec![rv, ov], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        FuseActivationOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "multi-use declines");
    }
}
