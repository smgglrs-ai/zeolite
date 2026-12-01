//! SwapConvertWithSWOpPass — 1:1 from
//! `dialect/IE/transforms/passes/swap_convert_with_sw_op.cpp` (261 l, IE
//! pipeline member #226 — between SwapViewOpAndClamp #225 and
//! RunF16ToF32ConvertOnDPU #227).
//!
//! THE PASS: two phases (safeRunOnFunc :239-255) —
//!  - phase 1: SwapSWOpWithConvert (an IE::ConvertOp rewriter, applied
//!    via mlir::walkAndApplyPatterns — the WalkPatternRewriteDriver, no
//!    folder) hoists a f16→f32 Convert whose input is a reshape-kind
//!    view over an NCE-supported parent past that parent;
//!  - phase 2: SwapConvertWithEltwiseOp<Multiply/Add/Subtract> (applied
//!    via mlir::applyPatternsGreedily — the REGION greedy driver) swaps
//!    an integer Eltwise under its int→f16 Convert, re-creating the
//!    const operand with CastElemType.
//!
//! THE CORPUS EFFECT (dump-pinned, zattn-gqa-rot refdump 16907→16967):
//! BOTH pattern families DECLINE on gqa-rot (phase 1 needs an f16→f32
//! Convert over an NCE parent — the corpus is FP16 with only si32→f16
//! converts; phase 2 needs shape size ≥ 1024 — the corpus Adds are
//! [1,1,4,1]) — but phase 2's driver is
//! `mlir::applyPatternsGreedily` → RegionPatternRewriteDriver::simplify
//! (GreedyPatternRewriteDriver.cpp:829-903), whose WORKLIST-POPULATION
//! walk constructs an OperationFolder and runs `insertKnownConstant`
//! on every ConstantLike op (GPRD.cpp:845-855, cseConstants defaults
//! TRUE — GreedyPatternRewriteDriver.h:150). The gqa const band sits
//! behind the leading seqlens Reshape at this point, so the folder
// HOISTS every const to the block front in reverse band order —
//! [Subtract4D, Select, Select, Add_466, Greater, Add_557] becomes
//! [Add_557, Greater, Add_466, Select, Select, Subtract4D] (16967's own
//! dump). THIS is the const-band reorder the gqa12 report recorded as
//! "#226 (const reorder), net cosmetic" — it is byte-relevant: it sets
//! the eltwise tail of the wrap-entry band.
//!
//! The phase-2 driver's hoist is the same OperationFolder mechanism the
//! canonicalizer runs (translated in canonicalizer.rs's
//! folder_insert_known_constants — FoldUtils.cpp:113-172); the phase-2
//! worklist processing also erases trivially-dead ops (GPRD.cpp:482-488),
//! mirrored by the local DCE.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::canonicalizer::folder_insert_known_constants;
use crate::vpux::passes::drivers::{apply_patterns, collect_ops_for_patterns, run_local_dce};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// isReshapeKindOp (:56-58)
fn is_reshape_kind(ctx: &IrContext, op: OpId) -> bool {
    matches!(
        ctx.op(op).name.to_string().as_str(),
        "IE.Transpose" | "IE.Reshape" | "IE.AffineReshape"
    )
}

/// shouldConvertOp (:60-105) — EXPERIMENTAL_F32_FUSION_THRESHOLD=36000,
/// f16→f32, one use, a reshape-kind chain over an NCE-supported parent
/// with C ≤ VPU_DIMENSION_LIMIT. On this corpus no Convert qualifies.
fn should_swap_sw_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    let out_ty = ctx.value(od.results[0]).ty.clone();
    let in_ty = ctx.value(od.operands[0]).ty.clone();
    if out_ty.shape.raw().iter().product::<i64>() < 36000 {
        return false;
    }
    if !matches!(in_ty.elem_type, crate::vpux::ir::types::ElemType::F16)
        || !matches!(out_ty.elem_type, crate::vpux::ir::types::ElemType::F32)
    {
        return false;
    }
    // hasOneUse on the Convert result
    if ctx.value(od.results[0]).uses.len() != 1 {
        return false;
    }
    let mut parent = match ctx.defining_op(od.operands[0]) {
        Some(p) => p,
        None => return false,
    };
    if !is_reshape_kind(ctx, parent) {
        return false;
    }
    while is_reshape_kind(ctx, parent) {
        if ctx.value(ctx.op(parent).results[0]).uses.len() != 1 {
            return false;
        }
        parent = match ctx.defining_op(ctx.op(parent).operands[0]) {
            Some(p) => p,
            None => return false,
        };
    }
    // VPU::NCEInvariant::isSupported(parent) + the C-dim limit: the
    // corpus's convert parents are IE.Add/Gather chains — not
    // NCE-supported layer ops (declines here; the LOUD record — the
    // full isSupported surface is the nce-invariant translation the
    // EAC closure already carries).
    matches!(
        ctx.op(parent).name.to_string().as_str(),
        "IE.Convolution" | "IE.AveragePool" | "IE.MaxPool" | "IE.Add" | "IE.Multiply"
    ) && {
        let c = ctx.value(ctx.op(parent).operands[0]).ty.shape.raw();
        *c.get(1).unwrap_or(&0) <= 65536
    }
}

/// SwapSWOpWithConvert (:43-54, 107-138) — LOUD GAP on the rewrite body:
/// no corpus Convert passes shouldConvertOp (dump-pinned 16907→16967:
/// the leading Reshape/const band is untouched by phase 1), so the
/// new-Convert-after-NCE repositioning is unexercised.
struct SwapSWOpWithConvert;

impl RewritePattern for SwapSWOpWithConvert {
    fn name(&self) -> &'static str {
        "SwapSWOpWithConvert"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_convert_with_sw_op.cpp:43-138 (the corpus declines at shouldConvertOp)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Convert"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if !should_swap_sw_op(rw.ctx, op) {
            return Ok(false);
        }
        Err(
            "SwapSWOpWithConvert matched on an unexercised corpus path — the \
             new-Convert-after-NCE repositioning (swap_convert_with_sw_op.cpp:107-138) \
             is not translated"
                .to_string(),
        )
    }
}

/// SwapConvertWithEltwiseOp<EltwiseOp> (:144-223) — the guards
/// translated 1:1 (one-use output, an IE.Convert user, integer→f16, a
/// const input2, shape ≥ 1024); the swap body (Convert on input1 + the
/// CastElemType const re-creation + the eltwise clone) is a LOUD GAP —
/// the corpus's integer Adds are [1,1,4,1] (size 4 < 1024), the guard
/// declines everywhere (dump-pinned 16907→16967).
struct SwapConvertWithEltwiseOp;

impl RewritePattern for SwapConvertWithEltwiseOp {
    fn name(&self) -> &'static str {
        "SwapConvertWithEltwiseOp"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_convert_with_sw_op.cpp:144-223 (the corpus declines at BENEFICIAL_SIZE)"
    }
    fn root_op(&self) -> Option<OpName> {
        // registered for Multiply/Add/Subtract (:248-250)
        None
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let name = rw.ctx.op(op).name.to_string();
        if !matches!(name.as_str(), "IE.Multiply" | "IE.Add" | "IE.Subtract") {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let out = od.results[0];
        if rw.ctx.value(out).uses.len() != 1 {
            return Ok(false);
        }
        let user = rw.ctx.value(out).uses[0].op;
        if rw.ctx.op(user).name != OpName::new("IE", "Convert") {
            return Ok(false);
        }
        let conv = rw.ctx.op(user);
        let conv_in = rw.ctx.value(conv.operands[0]).ty.clone();
        let conv_out = rw.ctx.value(conv.results[0]).ty.clone();
        if !conv_in.elem_type.is_integer()
            || !matches!(conv_out.elem_type, crate::vpux::ir::types::ElemType::F16)
        {
            return Ok(false);
        }
        // :196-198 — getConstParentOp(input2)
        let input2 = od.operands[1];
        let mut parent = match rw.ctx.defining_op(input2) {
            Some(p) => p,
            None => return Ok(false),
        };
        loop {
            let pname = rw.ctx.op(parent).name.to_string();
            if matches!(
                pname.as_str(),
                "IE.FakeQuantize"
                    | "IE.Transpose"
                    | "IE.Reshape"
                    | "IE.Broadcast"
                    | "IE.AffineReshape"
            ) {
                parent = match rw.ctx.defining_op(rw.ctx.op(parent).operands[0]) {
                    Some(p) => p,
                    None => return Ok(false),
                };
            } else {
                break;
            }
        }
        if rw.ctx.op(parent).name != OpName::new("const", "Declare") {
            return Ok(false);
        }
        // :201-205 — BENEFICIAL_SIZE
        if out_ty_size(rw.ctx, out) < 1024 {
            return Ok(false);
        }
        Err(
            "SwapConvertWithEltwiseOp matched on an unexercised corpus path — the \
             const CastElemType re-creation + eltwise clone (:207-222) is not translated"
                .to_string(),
        )
    }
}

fn out_ty_size(ctx: &IrContext, v: crate::vpux::ir::ValueId) -> i64 {
    ctx.value(v).ty.shape.raw().iter().product()
}

pub struct SwapConvertWithSWOPass;

impl Pass for SwapConvertWithSWOPass {
    fn name(&self) -> &'static str {
        "IE.SwapConvertWithSWOp"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_convert_with_sw_op.cpp (safeRunOnFunc :239-255 — walkAndApplyPatterns + applyPatternsGreedily)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // phase 1: walkAndApplyPatterns (the WalkPatternRewrite
            // driver — no folder, no DCE of its own)
            let mut set = PatternSet::new();
            set.add(Box::new(SwapSWOpWithConvert));
            let relevant = collect_ops_for_patterns(module, body, &set);
            apply_patterns(module, &set, &relevant).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
            // phase 2: applyPatternsGreedily — the REGION greedy driver:
            // the worklist POPULATION runs the OperationFolder over the
            // constants (the hoist + const CSE — the same mechanism the
            // canonicalizer runs; GPRD.cpp:845-855 with cseConstants
            // defaulting true), then the worklist applies the eltwise
            // patterns and erases trivially-dead ops.
            let mut set2 = PatternSet::new();
            set2.add(Box::new(SwapConvertWithEltwiseOp));
            folder_insert_known_constants(module, body).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
            let relevant2 = collect_ops_for_patterns(module, body, &set2);
            apply_patterns(module, &set2, &relevant2).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
            run_local_dce(module, body);
        }
        Ok(())
    }
}
