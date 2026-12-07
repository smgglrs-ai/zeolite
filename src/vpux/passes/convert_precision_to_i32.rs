//! ConvertPrecisionToI32Pass — 1:1 from
//! `dialect/IE/transforms/passes/convert_precision_to_i32.cpp`
//! (IE pipeline member 89, NPU40XX/dialect/IE/transforms/pipelines.cpp
//! — runs right after ConvertPrecisionToFP (88) and before
//! UseUserPrecision (90)).
//!
//! The pass retypes every si64/ui64 value in the graph to si32/uii32
//! through the shared convert_op_types machinery
//! (`setupConvertPrecision` + `runConvertPrecision`, IE/utils/
//! convert_op_types.cpp — see convert_precision_to_fp.rs for the
//! translation of the shared parts).
//!
//! THE CORPUS CARRIER (dump-pinned, ~/.cache/zeolite/refdump/
//! gqa-i32-AFTER.ir): zattn-gqa-rot's decomposed graph carries the
//! seqlens chain in si64 (the OV GQA decomposition's
//! Convert(seqlens_k -> si64)); this pass retypes the whole chain to
//! si32 (the const operands fold to CastElemType<si32> consts, the
//! i64->i64 ConvertOp pair the materialization builds collapses at the
//! next canonicalizer via FuseConverts + the identity fold). The
//! member-132 dump's tensor<4xsi32> indices are this pass's product.
//!
//! Scoped out with citations (no corpus reach):
//! - the TopK/AdaptiveMaxPool/MaxPool8/OneHot/ShapeOf/NonZero
//!   dst-element-type attr fixups (:130-160) — no corpus member has
//!   any of these ops; a future graph carrying one fails loudly;
//! - the per-op dynamic-legality registrations beyond the IE-dialect
//!   wide entry (Gather/Broadcast/Roll/reduces/... :94-125) — each
//!   installs the SAME isLegalOp predicate the dialect-wide entry
//!   already carries in this substrate (the reference's per-op
//!   entries override its addDynamicallyLegalDialect default; our
//!   substrate's dialect-wide entry is that predicate).

use crate::vpux::ir::types::ElemType;
use crate::vpux::ir::{IrContext, OpName};
use crate::vpux::passes::conversion::ConversionTarget;
use crate::vpux::passes::convert_precision_to_fp::{
    run_convert_precision, setup_convert_precision,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// convert_precision_to_i32.cpp:67-74 — si64 -> si32, ui64 -> ui32,
/// everything else unchanged. The substrate's ElemType has one 64-bit
/// integer class (I64) and one 32-bit (I32); the signedness split is
/// the reference's own mlir IntegerType distinction (si32 == the
/// network's i32 XML inputs).
fn i32_elem(elem: ElemType) -> ElemType {
    match elem {
        ElemType::I64 => ElemType::I32,
        other => other,
    }
}

pub struct ConvertPrecisionToI32Pass;

impl Pass for ConvertPrecisionToI32Pass {
    fn name(&self) -> &'static str {
        "ConvertPrecisionToI32"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_precision_to_i32.cpp:55-182"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let pass = "ConvertPrecisionToI32";
        // --- 1. the main si64 -> si32 conversion (:63-127) ---
        let converter = setup_convert_precision(0, i32_elem);
        let mut target = ConversionTarget::new();
        target.add_legal_dialect("const");
        // addDynamicallyLegalDialect<IE::IEDialect>(isLegalOp) — the
        // per-op registrations that follow in the reference
        // (:94-125) install the same predicate.
        target.add_dynamically_legal_dialect(
            "IE",
            Box::new(|ctx, op, conv| conv.is_legal_op(ctx, op)),
        );
        // :119-120 — Range and Select are unconditionally legal
        target.add_legal_op(OpName::new("IE", "Range"));
        target.add_legal_op(OpName::new("IE", "Select"));
        target.add_legal_op(OpName::new("IE", "Convert"));
        target.add_legal_op(OpName::new("builtin", "module"));
        // :126-129 — the func signature is legal iff every arg converts
        // to itself
        target.add_dynamic_op(
            OpName::new("func", "func"),
            Box::new(|ctx, op, conv| {
                let body = ctx
                    .op(op)
                    .regions
                    .first()
                    .and_then(|&r| ctx.region(r).blocks.first().copied());
                let Some(body) = body else {
                    return true;
                };
                ctx.block(body)
                    .args
                    .iter()
                    .all(|&a| conv.convert_type(&ctx.value(a).ty) == ctx.value(a).ty)
            }),
        );
        run_convert_precision(module, converter, target)
            .map_err(|e| PassError { pass, message: e })?;

        // --- 2. the SelectOp follow-up (:164-181) ---
        // selectOpConverter: EVERY elem type -> si32 (not just i64); the
        // legality gate isLegalSelectOp only marks INTEGER-output
        // Selects. On the corpus the mask Select's output is f16 — the
        // run is a verified no-op, kept 1:1 (the fp pass's follow-up
        // pattern).
        let select_converter = setup_convert_precision(0, |_| ElemType::I32);
        let mut select_target = ConversionTarget::new();
        select_target.unknown_dynamically_legal = Some(Box::new(|_, _, _| true));
        select_target.add_legal_dialect("const");
        select_target.add_legal_op(OpName::new("IE", "Convert"));
        select_target.add_dynamic_op(
            OpName::new("IE", "Select"),
            Box::new(|ctx, op, conv| {
                // isLegalSelectOp (:166-174): integer data outputs must
                // be legal; float outputs are always legal
                let data_elem = ctx.value(ctx.op(op).results[0]).ty.elem_type;
                if !data_elem.is_float() {
                    conv.is_legal_op(ctx, op)
                } else {
                    true
                }
            }),
        );
        run_convert_precision(module, select_converter, select_target)
            .map_err(|e| PassError { pass, message: e })?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName as N};
    use crate::vpux::passes::Pass;

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// THE CORPUS FORM (gqa-i32-AFTER.ir :96-99): the seqlens chain —
    /// a si32 arg -> Convert(si64) -> Add(+ i64 const) — retypes to
    /// si32 end-to-end: the const operand folds to a si32 const
    /// (CastElemType — the byte-cast baked into content_bytes), the Add
    /// operates on si32, and the leftover Convert(Convert) pair is left
    /// for the canonicalizer (FuseConverts + identity — pinned in the
    /// canonicalizer's own tests).
    #[test]
    fn seqlens_chain_retypes_to_i32() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, ty(vec![1], ElemType::I32));
            let mut b = OpBuilder::new(&mut ctx);
            let cv = b.create(
                N::new("IE", "Convert"),
                vec![arg],
                vec![ty(vec![1], ElemType::I64)],
                body,
            );
            b.ctx()
                .set_attr(cv, "dst_elem_type", Attribute::Str("i64".into()));
            let cvv = b.ctx().op(cv).results[0];
            let konst = b.create(
                N::new("const", "Declare"),
                vec![],
                vec![ty(vec![1], ElemType::I64)],
                body,
            );
            // one i64 element: LE 0xFFFF_FFFF_FFFF_FFFD (-3, the corpus
            // 1-S value)
            b.ctx().set_attr(
                konst,
                "content_bytes",
                Attribute::Bytes(vec![0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF].into()),
            );
            let kv = b.ctx().op(konst).results[0];
            let add = b.create(
                N::new("IE", "Add"),
                vec![cvv, kv],
                vec![ty(vec![1], ElemType::I64)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let av = b.ctx().op(add).results[0];
            b.create(N::new("func", "return"), vec![av], vec![], body);
        }
        ConvertPrecisionToI32Pass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the Add's result is si32 and BOTH operands are si32-typed
        let add = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == N::new("IE", "Add"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(add).results[0]).ty.elem_type,
            ElemType::I32
        );
        for &opd in &ctx.op(add).operands.clone() {
            assert_eq!(ctx.value(opd).ty.elem_type, ElemType::I32);
        }
        // the const operand: the materialized convert folded into a
        // si32 const with the CAST BYTES (the -3 low word, 4 bytes);
        // the original i64 const is dead (its only user was the folded
        // materialization — DCE's job downstream)
        let konst = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).name == N::new("const", "Declare")
                    && ctx.value(ctx.op(o).results[0]).ty.elem_type == ElemType::I32
            })
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(konst).results[0]).ty.elem_type,
            ElemType::I32
        );
        assert_eq!(
            ctx.get_attr(konst, "content_bytes"),
            Some(&Attribute::Bytes(vec![0xFD, 0xFF, 0xFF, 0xFF].into())),
            "the i64->i32 const fold casts the bytes (the low LE word)"
        );
    }

    /// The i64-free graph is untouched (the mnist/zdec2/m4/rope
    /// no-op — the pass's legality never binds).
    #[test]
    fn i32_free_graph_is_untouched() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, ty(vec![1, 4, 4], ElemType::F16));
            let mut b = OpBuilder::new(&mut ctx);
            let mm = b.create(
                N::new("IE", "SoftMax"),
                vec![arg],
                vec![ty(vec![1, 4, 4], ElemType::F16)],
                body,
            );
            b.ctx().set_attr(
                mm,
                "axis",
                Attribute::Int {
                    value: 3,
                    width: 64,
                },
            );
            let mv = b.ctx().op(mm).results[0];
            b.create(N::new("func", "return"), vec![mv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        ConvertPrecisionToI32Pass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before);
        assert_eq!(
            ctx.value(ctx.op(ctx.walk_block(body)[0]).results[0])
                .ty
                .elem_type,
            ElemType::F16
        );
    }
}
