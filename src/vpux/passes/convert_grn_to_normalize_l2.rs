//! `IE::createConvertGRNToNormalizeL2Pass` — dialect/IE/transforms/
//! passes/convert_grn_to_normalize_l2.cpp (114 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block A): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:494), lit-arbitrated VERBATIM (2/2 Pass), and
//! the wave4 translated pin flipped 149 -> 150 (with the pass-3
//! commit). The pass id is the td name
//! (`convert-grn-to-normalizel2` — passes.td:2272; the old gap
//! marker's "IE.convert-grn-to-normalize-l2" spelling retires with
//! the flip).
//!
//! THE PATTERN (ConvertGRNToNormalizeL2, :372-413) — the IE.GRN ->
//! IE.NormalizeL2 rewrite, total on every GRN:
//!  - the rank gates (:388-393): input rank in [2, 4] and equal to
//!    the output rank (VPUX_THROW_UNLESS — a PassError on the
//!    substrate);
//!  - the eps (:394-404): the GRN's `bias` F64Attr carried verbatim,
//!    EXCEPT the f16/f16 small-epsilon arm — when both elem types are
//!    f16 and the bias is below float16's
//!    `smallest_mixed_precision_eps` (float16.hpp:243,
//!    0.000000001f — the (1/FLOAT16_MAX)^2 divide-by-zero guard), the
//!    eps is RAISED to it. The f32 constant promotes to f64 as
//!    9.9999997171806853e-10 — exactly the CHECKed spelling;
//!  - the axes (:406-409): the ArrayAttr [1 : si64];
//!  - the eps_mode (:410): #IE.eps_mode<ADD>.
//!
//! The driver: applyPartialConversion over a ConversionTarget with
//! GRN illegal (:433-447) — the rewriter is TOTAL on IE.GRN (no
//! failure path), so the substrate's
//! drivers::collect_ops_and_apply_patterns is the same walk-and-
//! rewrite behavior (recorded judgment).
//!
//! THE LIT-COVERAGE DECISION: the family's two cases are the plain
//! conversion (eps carried) and the small-epsilon arm (eps raised).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const GRN: fn() -> OpName = || OpName::new("IE", "GRN");

/// vpux::type::float16::smallest_mixed_precision_eps
/// (vpux/utils/core/type/float16.hpp:240-243) — 0.000000001f, the
/// (1/FLOAT16_MAX)^2 divide-by-zero guard for mixed-precision
/// normalization. The f32 constant promoted to f64.
const SMALLEST_MIXED_PRECISION_EPS: f64 = 0.000000001f32 as f64;

/// The `bias`/`eps` F64Attr's double value from the parsed attr form
/// (the Opaque "<value> : f64" text the parser stores) or the
/// Attribute::Float the pass itself stamps.
fn f64_attr_value(a: &Attribute) -> Option<f64> {
    match a {
        Attribute::Float(v) => Some(*v),
        Attribute::Opaque(t) => t
            .trim()
            .strip_suffix(": f64")
            .or_else(|| t.trim().strip_suffix(":f64"))
            .map(|v| v.trim())
            .and_then(|v| v.parse::<f64>().ok()),
        _ => None,
    }
}

/// ConvertGRNToNormalizeL2 (:372-413).
struct ConvertGRNToNormalizeL2;

impl RewritePattern for ConvertGRNToNormalizeL2 {
    fn name(&self) -> &'static str {
        "ConvertGRNToNormalizeL2Pass::ConvertGRNToNormalizeL2"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_grn_to_normalize_l2.cpp:372-413"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GRN())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GRN() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.is_empty() {
            return Ok(false);
        }
        let input = operands[0];
        let input_rank = rw.ctx.value(input).ty.shape.rank();
        let output_rank = rw.ctx.value(rw.ctx.op(op).results[0]).ty.shape.rank();
        // (:388-393) — VPUX_THROW_UNLESS: the rank gates
        if !(2..=4).contains(&input_rank) {
            return Err(format!(
                "GRN input rank {input_rank} need to be >= than 2 and <= than 4"
            ));
        }
        if input_rank != output_rank {
            return Err(format!(
                "GRN input rank {input_rank} need to be equal with output rank {output_rank}"
            ));
        }
        // (:394) — epsAttr = origOp.getBiasAttr()
        let Some(bias_attr) = rw.ctx.get_attr(op, "bias").cloned() else {
            return Ok(false);
        };
        let mut eps_attr = bias_attr;
        // (:396-404) — the f16/f16 small-epsilon arm
        let input_elem = rw.ctx.value(input).ty.elem_type;
        let output_elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        if input_elem == crate::vpux::ir::types::ElemType::F16
            && output_elem == crate::vpux::ir::types::ElemType::F16
        {
            if let Some(epsilon) = f64_attr_value(&eps_attr) {
                if epsilon < SMALLEST_MIXED_PRECISION_EPS {
                    // getFPAttr(ctx, minEpsilon) — the F64Attr at the
                    // promoted f32 constant
                    eps_attr = Attribute::Float(SMALLEST_MIXED_PRECISION_EPS);
                }
            }
        }
        // (:406-410) — the axes + eps_mode attrs
        let axes_input = "[1 : si64]";
        let eps_mode_attr = "#IE.eps_mode<ADD>";
        // (:411) — replaceOpWithNewOp<IE::NormalizeL2Op>
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let normalize_l2 = rw.create_before(
            op,
            OpName::new("IE", "NormalizeL2"),
            vec![input],
            vec![out_ty],
        );
        rw.ctx.op_mut(normalize_l2).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            normalize_l2,
            "axes_value",
            Attribute::Opaque(axes_input.into()),
        );
        rw.ctx.set_attr(normalize_l2, "eps", eps_attr);
        rw.ctx.set_attr(
            normalize_l2,
            "eps_mode",
            Attribute::Opaque(eps_mode_attr.into()),
        );
        let normalize_l2_out = rw.ctx.op(normalize_l2).results[0];
        rw.replace_op(op, &[normalize_l2_out]);
        Ok(true)
    }
}

/// ConvertGRNToNormalizeL2Pass (:419-448).
pub struct ConvertGRNToNormalizeL2Pass;

impl Pass for ConvertGRNToNormalizeL2Pass {
    fn name(&self) -> &'static str {
        "IE.convert-grn-to-normalizel2"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_grn_to_normalize_l2.cpp:419-458 + pipelines.cpp:494"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertGRNToNormalizeL2));
            // (:433-447) — applyPartialConversion over the GRN-illegal
            // target; the rewriter is total on IE.GRN, so the
            // collect-and-apply walk is the same behavior
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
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
    use crate::vpux::ir::{BlockId, OpBuilder};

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

    fn grn(
        ctx: &mut IrContext,
        input: crate::vpux::ir::ValueId,
        out: NdType,
        bias: &str,
        body: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(GRN(), vec![input], vec![out], body);
        ctx.set_attr(op, "bias", Attribute::Opaque(bias.into()));
        op
    }

    /// @ConvertGRNToNormalizeL2 — the plain conversion: the eps
    /// carried verbatim, the axes/eps_mode stamped.
    #[test]
    fn test_convert() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("IE", "Negative"),
                vec![],
                vec![ty(vec![1, 8, 24, 64], ElemType::F16)],
                body,
            );
            ctx.op(op).results[0]
        };
        let op = grn(
            &mut ctx,
            input,
            ty(vec![1, 8, 24, 64], ElemType::F16),
            "0.33000001311302185 : f64",
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGRNToNormalizeL2Pass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == GRN()));
        let nl2 = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "NormalizeL2"))
            .unwrap();
        assert_eq!(ctx.op(nl2).operands.len(), 1);
        assert_eq!(
            ctx.get_attr(nl2, "axes_value"),
            Some(&Attribute::Opaque("[1 : si64]".into()))
        );
        assert_eq!(
            ctx.get_attr(nl2, "eps"),
            Some(&Attribute::Opaque("0.33000001311302185 : f64".into()))
        );
        assert_eq!(
            ctx.get_attr(nl2, "eps_mode"),
            Some(&Attribute::Opaque("#IE.eps_mode<ADD>".into()))
        );
    }

    /// @ConvertGRNToNormalizeL2SmallEpsilon — the f16/f16 arm raises a
    /// below-minimum eps to smallest_mixed_precision_eps.
    #[test]
    fn test_small_epsilon() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("IE", "Negative"),
                vec![],
                vec![ty(vec![1, 8, 24, 64], ElemType::F16)],
                body,
            );
            ctx.op(op).results[0]
        };
        let op = grn(
            &mut ctx,
            input,
            ty(vec![1, 8, 24, 64], ElemType::F16),
            "1.0000000E-12 : f64",
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGRNToNormalizeL2Pass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let nl2 = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "NormalizeL2"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(nl2, "eps"),
            Some(&Attribute::Float(SMALLEST_MIXED_PRECISION_EPS))
        );
        // the promoted f32 constant's exact spelling
        assert_eq!(
            crate::vpux::lit::mlir::mlir_print_float(SMALLEST_MIXED_PRECISION_EPS, 53),
            "9.9999997171806853E-10"
        );
    }

    /// An f32 GRN does NOT hit the small-epsilon arm (the eps rides
    /// verbatim).
    #[test]
    fn test_f32_eps_carried() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("IE", "Negative"),
                vec![],
                vec![ty(vec![1, 8, 24, 64], ElemType::F32)],
                body,
            );
            ctx.op(op).results[0]
        };
        let op = grn(
            &mut ctx,
            input,
            ty(vec![1, 8, 24, 64], ElemType::F32),
            "1.0000000E-12 : f64",
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGRNToNormalizeL2Pass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let nl2 = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "NormalizeL2"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(nl2, "eps"),
            Some(&Attribute::Opaque("1.0000000E-12 : f64".into()))
        );
    }
}
