//! mlir.canonicalizer — llvm mlir/lib/Transforms/Canonicalizer.cpp +
//! the greedy rewrite driver (mlir/lib/Transforms/Utils/
//! GreedyPatternRewriteDriver.cpp), transcribed at the shape level onto
//! the substrate, carrying THE FOLD/CANONICALIZATION HOOKS the corpus
//! path exercises:
//!
//! - `IE::TransposeOp::getCanonicalizationPatterns` —
//!   `ConvertConstToAttr` (dialect/IE/IR/ops/transpose.cpp:120-152): the
//!   imported const-operand order folds into the `order_value` attr.
//!   The other three Transpose patterns (FuseTransposes :155-203,
//!   ConvertTrivialTransposeToReshape :290-330, CollapseMutualTransposes
//!   :331-386) are RECORDED GAPS — see HOOK_GAPS.
//! - the `fold` hooks session 2 transcribed for the createOrFold
//!   surface: `IE::ReshapeOp::fold` (reshape.cpp:123-137 — identity
//!   reshapes vanish, const inputs fold into reshaped const.Declares)
//!   and `IE::ConvertOp::fold` (convert.cpp:59-68 — const inputs fold
//!   into casted consts). `IE::ReorderOp::fold` (reorder.cpp:73-85 —
//!   identity reorder + const reorder) rides along for the layout
//!   chain's output.
//! - trivially-dead op erasure (the greedy driver erases ops with no
//!   uses and no side effects — GreedyPatternRewriteDriver.cpp's
//!   `isOpTriviallyDead` seeding).
//!
//! Everything else (ReshapeOp's FuseReshapes/ConvertToAffineReshape,
//! the const-dialect dataflow folding, the per-op canonicalizers of the
//! other ~100 IE ops) remains the recorded wave-4/5 gap — the largest
//! remaining MLIR-infra surface (see the wave-4 report).
//!
//! Driver semantics: MLIR's greedy driver keeps a WORKLIST and re-adds
//! the users of changed ops (GreedyPatternRewriteDriver.cpp:436-478).
//! This substrate's form is a bounded fixpoint over full pre-order
//! walks (apply-until-no-change) — the same fixpoint for confluent
//! pattern sets; the worklist ORDER can differ when several patterns
//! match one op across rounds (recorded judgment; the corpus hooks are
//! non-overlapping).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::DimsOrder;
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::{apply_patterns, collect_ops_for_patterns, run_local_dce};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The canonicalization patterns of the reference that are NOT wired
/// here — loud records (the pass runs without them, doing strictly less
/// than the reference at every pinned mlir.canonicalizer site).
pub const HOOK_GAPS: &[&str] = &[
    "IE.TransposeOp::FuseTransposes (transpose.cpp:155-203)",
    "IE.TransposeOp::ConvertTrivialTransposeToReshape (transpose.cpp:290-330)",
    "IE.TransposeOp::CollapseMutualTransposes (transpose.cpp:331-386)",
    "IE.ReshapeOp::FuseReshapes (reshape.cpp:139-176)",
    "IE.ReshapeOp::ConvertToAffineReshape (reshape.cpp:186-224)",
    "IE.ConvertOp::getCanonicalizationPatterns (convert.cpp:51-56)",
    "the const-dialect dataflow folds + the per-op canonicalizers of the remaining IE ops",
];

// ---------------------------------------------------------------------------
// IE.TransposeOp::ConvertConstToAttr (transpose.cpp:120-152)
// ---------------------------------------------------------------------------

struct ConvertConstToAttr;

impl RewritePattern for ConvertConstToAttr {
    fn name(&self) -> &'static str {
        "ConvertConstToAttr"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/transpose.cpp:120-152"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // :128-130 — already in attr form
        if rw.ctx.get_attr(op, "order").is_some() {
            return Ok(false);
        }
        let order = ie::transpose_get_order(rw.ctx, op)?;
        let in_ty = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        // replaceOpWithNewOp<IE::TransposeOp>(input, /*order=*/nullptr,
        // orderAttr) — same types, the order operand dropped
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let new = rw.create_before(
            op,
            ie::TRANSPOSE(),
            vec![rw.ctx.op(op).operands[0]],
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = Some(loc);
        rw.ctx.set_attr(new, "order", Attribute::IntArray(order));
        let _ = in_ty;
        // extendOpLoc(newOp, "const_to_attr")
        let base = rw.ctx.op(new).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new).loc = Some(format!("{base}.const_to_attr"));
        let new_result = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[new_result]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The fold hooks (the createOrFold surface, applied as canonicalizer
// folds): ReshapeOp::fold / ConvertOp::fold / ReorderOp::fold
// ---------------------------------------------------------------------------

/// Apply one op's `fold` if it fires; returns the replacement value.
/// (mlir OperationFolder: fold → replaceAllUsesWith + erase.)
fn try_fold(ctx: &mut IrContext, op: OpId) -> Result<bool, String> {
    let name = ctx.op(op).name.clone();
    let results = ctx.op(op).results.clone();
    match name.to_string().as_str() {
        // reshape.cpp:123-137
        "IE.Reshape" => {
            let input = ctx.op(op).operands[0];
            let in_ty = ctx.value(input).ty.clone();
            let out_ty = ctx.value(results[0]).ty.clone();
            // :125-127 — identity reshapes fold to the input
            if in_ty == out_ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // :129-132 — constant inputs fold into reshaped const.Declares
            if let Some(folded) = fold_const_declare(ctx, op, out_ty, "reshape") {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // convert.cpp:59-68
        "IE.Convert" => {
            if let Some(folded) =
                fold_const_declare(ctx, op, ctx.value(results[0]).ty.clone(), "convert")
            {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // reorder.cpp:73-85
        "IE.Reorder" => {
            let input = ctx.op(op).operands[0];
            // :74-76 — identity reorder folds to the input
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // :78-82 — constant inputs fold into reordered const.Declares
            if let Some(folded) =
                fold_const_declare(ctx, op, ctx.value(results[0]).ty.clone(), "reorder")
            {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

/// The const-input halves of the fold hooks: the operand is a
/// const.Declare whose content window rides along; the folded const
/// carries the same window with the new result type (materializeConstant
/// at the fold loc + ".reshape"/".converted_to_..."/".reorder" — the
/// loc suffix spellings follow the createOrFold forms session 2 pinned).
fn fold_const_declare(
    ctx: &mut IrContext,
    op: OpId,
    out_ty: crate::vpux::ir::types::NdType,
    kind: &str,
) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    let content = ctx.op(def).attrs.get("content").cloned();
    let content_bytes = ctx.op(def).attrs.get("content_bytes").cloned();
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{base_loc}.{kind}")),
        InsertPos::Before(op),
    );
    if let Some(c) = content {
        ctx.set_attr(new, "content", c);
    }
    if let Some(cb) = content_bytes {
        ctx.set_attr(new, "content_bytes", cb);
    }
    Some(ctx.op(new).results[0])
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct CanonicalizerPass;

impl Pass for CanonicalizerPass {
    fn name(&self) -> &'static str {
        "mlir.canonicalizer"
    }
    fn reference(&self) -> &'static str {
        "llvm mlir/lib/Transforms/Canonicalizer.cpp + GreedyPatternRewriteDriver.cpp (the IE fold/canonicalization hooks — see HOOK_GAPS for the unwired surface)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // the registered hooks (the pattern set)
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertConstToAttr));
            // fold + patterns to fixpoint (the greedy driver's outer
            // loop), with the trivially-dead erasure after each round
            for _ in 0..16 {
                let ops = module.walk_block(body);
                let mut changed = false;
                for op in ops {
                    if module.op(op).block.is_none() {
                        continue;
                    }
                    changed |= try_fold(module, op).map_err(|e| PassError {
                        pass: "mlir.canonicalizer",
                        message: e,
                    })?;
                }
                let relevant = collect_ops_for_patterns(module, body, &set);
                changed |= apply_patterns(module, &set, &relevant).map_err(|e| PassError {
                    pass: "mlir.canonicalizer",
                    message: e,
                })?;
                run_local_dce(module, body);
                if !changed {
                    break;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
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

    /// transpose.cpp:120-152 — the const-operand order folds into the
    /// `order` attr, the op replaced with the ".const_to_attr" loc, the
    /// orphaned order const DCE'd.
    #[test]
    fn convert_const_to_attr_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 32, 64]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            // the order const: i64 [0,3,1,2]
            let oc = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    Shape(vec![4]),
                    DimsOrder::from_num_dims(1),
                    ElemType::I64,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx().set_attr(
                oc,
                "content_bytes",
                Attribute::Bytes(
                    [0i64, 3, 1, 2]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                ),
            );
            let ov = b.ctx().op(oc).results[0];
            let tr = b.create(
                OpName::new("IE", "Transpose"),
                vec![arg, ov],
                vec![f16(vec![1, 64, 16, 32])],
                body,
            );
            b.ctx().op_mut(tr).loc = Some("tr0".into());
            let tv = b.ctx().op(tr).results[0];
            b.create(OpName::new("func", "return"), vec![tv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the order const is DCE'd; the Transpose carries the attr now
        assert_eq!(names, vec!["IE.Transpose", "func.return"]);
        let tr = ops[0];
        assert_eq!(
            ctx.get_attr(tr, "order").and_then(|a| a.as_int_array()),
            Some(&[0i64, 3, 1, 2][..])
        );
        assert_eq!(ctx.op(tr).loc.as_deref(), Some("tr0.const_to_attr"));
        assert_eq!(ctx.op(tr).operands.len(), 1);
    }

    /// reshape.cpp:125-127 — an identity Reshape folds away.
    #[test]
    fn identity_reshape_folds() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![2, 8]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let r = b.create(
                OpName::new("IE", "Reshape"),
                vec![arg],
                vec![f16(vec![2, 8])],
                body,
            );
            b.ctx()
                .set_attr(r, "shape", Attribute::IntArray(vec![2, 8]));
            let rv = b.ctx().op(r).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(names, vec!["func.return"]);
    }

    /// reorder.cpp:74-76 — an identity Reorder folds away.
    #[test]
    fn identity_reorder_folds() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 4, 8, 8]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ro = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![f16(vec![1, 4, 8, 8])],
                body,
            );
            let rv = b.ctx().op(ro).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(names, vec!["func.return"]);
    }
}
