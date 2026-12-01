//! SwapOperationsPass — 1:1 (corpus-scoped) from
//! `dialect/IE/transforms/rewriters/swap_operations.cpp`
//! (IE pipeline member 136, between the member-129 canonicalizer chain
//! and FuseScale/139 — NPU40XX/dialect/IE/transforms/pipelines.cpp).
//!
//! THE CORPUS CARRIER (dump-pinned, the full-pass refdump
//! zattn-gqa-rot.BEFORE.ir at ".*"): zattn-gqa-rot's seqlens chain.
//! ConvertShapeTo4D (member 128) 4D-ifies the past_seqlen Add with the
//! seqlens_k BLOCK-ARG target materialization at the BLOCK BEGIN (mlir
//! DialectConversion.cpp:62-69 computeInsertPoint — block args insert at
//! `insertBlock->begin()`), giving
//! `AffineReshape(seqlens_k)->[1,1,1,1] @ block-top; Add([1,1,1,1]x[1,1,1,1])`.
//! SwapWithBias<IE::AddOp> then swaps the single-value bias through the
//! AffineReshape (member 136):
//!   From: x -> AffineReshape -> Add(AR(x), const)
//!   To:   x -> Add(x, const') -> AffineReshape
//! so the [1] Add takes seqlens_k DIRECTLY (the member-139/232 dump
//! form: `Subtract_462_2 = Add(seqlens_k, const[1]) [1]` +
//! `Subtract_462_3 = AffineReshape -> [1,1,1,1]` AFTER it — the
//! wrap-entry op order's pastlen group).
//!
//! Scoped out with citations (no corpus reach — each a loud record):
//! - SwapWithActivation<Clamp> / SwapGeluExpand (:1251-1252): no
//!   Clamp/Gelu on the corpus at member 136;
//! - SwapWithBias<IE::ScaleShiftOp> (:1254): no ScaleShift (isValidBiasOp
//!   requires weights==nullptr — the corpus scaleshifts carry weights);
//! - SwapTanhSlice/SwapTanhShapeCast/SwapExpandQuantizeCast/
//!   SwapGatherQuantizeCast/SwapDequantMemPermute/
//!   SwapBatchedMemPermuteSlice/SwapAffineReshapeFakeQuantize
//!   (:1256-1262): no Tanh/Expand/Gather-quantize/MemPermute-slice/
//!   FakeQuantize chains on the corpus;
//! - the Concat-parent arm of SwapWithBias (:346-350): no corpus Add has
//!   a Concat activation parent.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::DimsOrder;
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// `IE::getConstParentOp` (dialect/IE/utils/const_attributes.cpp:52-61):
/// walk up through FakeQuantize/Transpose/Negative/Reshape/Broadcast/
/// AffineReshape definers; the terminal must be a const.Declare.
fn get_const_parent_op(ctx: &IrContext, input: ValueId) -> Option<OpId> {
    let mut parent = ctx.defining_op(input);
    while let Some(op) = parent {
        let name = ctx.op(op).name.clone();
        if matches!(
            (name.dialect.as_str(), name.op.as_str()),
            (
                "IE",
                "FakeQuantize"
                    | "Transpose"
                    | "Negative"
                    | "Reshape"
                    | "Broadcast"
                    | "AffineReshape"
            )
        ) {
            let next = ctx.op(op).operands.first().copied();
            parent = next.and_then(|v| ctx.defining_op(v));
        } else if name.dialect == "const" && name.op == "Declare" {
            return Some(op);
        } else {
            return None;
        }
    }
    None
}

/// `isSingleValueBias` (swap_operations.cpp:189-201): the bias input's
/// DIRECT definer is a const.Declare and its shape has no non-trivial
/// dim.
fn is_single_value_bias(ctx: &IrContext, input: ValueId) -> bool {
    let Some(def) = ctx.defining_op(input) else {
        return false;
    };
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return false;
    }
    !ctx.value(input).ty.shape.raw().iter().any(|&d| d != 1)
}

/// `reshapeSingleValueConstant` (swap_operations.cpp:203-216):
/// createOrFold<IE::ReshapeOp>(constInput, [1 x numDims]) + the Reorder
/// when the orders differ.
fn reshape_single_value_constant(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    num_dims: usize,
    input: ValueId,
) -> Result<ValueId, String> {
    let shape = vec![1i64; num_dims];
    let reshaped = ie::create_or_fold_reshape(ctx, pos, loc, input, shape);
    // :212-215 — same DimsOrder (rank-1 all-trivial shapes share the
    // trivial order on this substrate; the corpus carrier is [1] <->
    // [1,1,1,1]) → no Reorder
    Ok(reshaped)
}

/// `SwapWithBias<IE::AddOp>` (swap_operations.cpp:269-417).
struct SwapAddWithBias;

impl RewritePattern for SwapAddWithBias {
    fn name(&self) -> &'static str {
        "SwapWithBias<Add>"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/swap_operations.cpp:269-417"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // isValidBiasOp(IE::AddOp) (:258-260) — always true.
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() != 2 {
            return Ok(false);
        }
        // getActivationInput/getBiasInput (:234-245): the lhs is the
        // activation when it is NOT const-parented.
        let lhs_is_activation = get_const_parent_op(rw.ctx, operands[0]).is_none();
        let (activation, bias) = if lhs_is_activation {
            (operands[0], operands[1])
        } else {
            (operands[1], operands[0])
        };
        // :297-301 — don't swap eltwise (both inputs const-parented).
        if get_const_parent_op(rw.ctx, bias).is_none() {
            return Ok(false);
        }
        let Some(parent) = rw.ctx.defining_op(activation) else {
            return Ok(false);
        };
        let parent_name = rw.ctx.op(parent).name.clone();
        // :329-350 — only AffineReshape/Reshape/Transpose parents (the
        // Concat + single-value-bias arm has no corpus reach).
        if !matches!(
            (parent_name.dialect.as_str(), parent_name.op.as_str()),
            ("IE", "AffineReshape" | "Reshape" | "Transpose")
        ) {
            return Ok(false);
        }
        // :318-323 — one use (ElemTypeInfoOpInterface is the AR/Reshape/
        // Transpose view set on this substrate).
        if rw.ctx.users(activation).len() != 1 {
            return Ok(false);
        }
        let parent_input = rw.ctx.op(parent).operands[0];
        let single_value_bias = is_single_value_bias(rw.ctx, bias);
        // :357-373 — the non-single-value path needs parent rank 4 +
        // checkOrderCompatible; the corpus carrier is a single-value
        // bias, the other arm is loud.
        if !single_value_bias {
            return Err(
                "SwapWithBias: the non-single-value bias arm (alignConstant, \
                 swap_operations.cpp:86-186) is not translated — no corpus carrier"
                    .into(),
            );
        }
        // rewriter.setInsertionPointAfter(origOp) (:375) — the new ops
        // land right AFTER the swapped Add, stacking FORWARD (mlir's
        // insertion point is a fixed iterator; each create inserts at
        // it, after the previous one). Chained After-anchors give the
        // same order on this substrate.
        let add_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let parent_loc = rw.ctx.op(parent).loc.clone().unwrap_or_default();
        // Create the new Add for the parent's (single) input operand
        // (:376-397 — the loop over parentOp operands; the view parents
        // carry one).
        let operand_shape = rw.ctx.value(parent_input).ty.shape.raw().to_vec();
        let new_const = reshape_single_value_constant(
            rw.ctx,
            InsertPos::After(op),
            &ie::take_op_loc(rw.ctx, op, "reshape_in_0"),
            operand_shape.len(),
            bias,
        )?;
        // the reshaped const may have folded into its producer (no new
        // op) — the Add stacks after whichever op now defines it
        let const_anchor = rw.ctx.defining_op(new_const).unwrap_or(op);
        let new_add = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("IE", "Add"),
            vec![parent_input, new_const],
            vec![rw.ctx.value(parent_input).ty.clone()],
            Some(ie::take_op_loc(rw.ctx, op, "add_0")),
            InsertPos::After(const_anchor),
        );
        rw.ctx.set_attr(
            new_add,
            "auto_broadcast",
            crate::vpux::ir::Attribute::Opaque("NUMPY".into()),
        );
        let new_add_out = rw.ctx.op(new_add).results[0];
        // Clone the parent view op over the new Add (:399-409 — the
        // element type / DimsOrder juggling is identity on the corpus
        // carrier: same elem type, rank-1 <-> rank-4 trivial orders).
        let out_ty = rw.ctx.value(activation).ty.clone();
        let cloned = crate::vpux::ir::create_op_at(
            rw.ctx,
            parent_name.clone(),
            vec![new_add_out],
            vec![out_ty],
            Some(parent_loc),
            InsertPos::After(new_add),
        );
        // carry the view op's shape payload (shape_value / order)
        for key in ["shape", "shape_value", "dim_mapping", "order"] {
            if let Some(a) = rw.ctx.get_attr(parent, key).cloned() {
                rw.ctx.set_attr(cloned, key, a);
            }
        }
        let _ = add_loc;
        let cloned_out = rw.ctx.op(cloned).results[0];
        // replaceOp(origOp, newParentOp) — the old Add and (dead) parent
        // view die.
        let old_out = rw.ctx.op(op).results[0];
        rw.ctx.replace_all_uses_with(old_out, cloned_out);
        rw.erase_op(op);
        Ok(true)
    }
}

/// SwapOperationsPass (swap_operations.cpp:1244-1266): the greedy
/// pattern set — SwapWithBias<Add> plus AffineReshapeOp's
/// canonicalization patterns (appended at :1263; the substrate runs
/// them as the canonicalizer's own set — the greedy driver's fold
/// surface applies try_fold).
pub struct SwapOperationsPass;

impl Pass for SwapOperationsPass {
    fn name(&self) -> &'static str {
        "IE.swap-operations"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/swap_operations.cpp:1244-1266 (via NPU40XX/dialect/IE/transforms/pipelines.cpp:136)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(SwapAddWithBias));
            apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.swap-operations",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder};

    fn si32(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::I32,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn const_si32(
        ctx: &mut IrContext,
        block: crate::vpux::ir::BlockId,
        shape: Vec<i64>,
        value: i32,
    ) -> ValueId {
        let mut b = OpBuilder::new(ctx);
        let bytes = value.to_le_bytes().to_vec();
        let c = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![si32(shape)],
            block,
        );
        b.ctx()
            .set_attr(c, "content_bytes", Attribute::Bytes(bytes));
        b.ctx().op(c).results[0]
    }

    /// The corpus carrier: Add(AffineReshape(block-arg), single-value
    /// const) swaps to Add(block-arg, reshaped const) + the AR after
    /// (swap_operations.cpp:329-417).
    #[test]
    fn swap_add_with_bias_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, si32(vec![1]));
        let cst = const_si32(&mut ctx, body, vec![1, 1, 1, 1], -3);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ar = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![arg],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 1, 1, 1]));
            b.ctx()
                .set_attr(ar, "dim_mapping", Attribute::Opaque("[[0,1,2,3]]".into()));
            let arv = b.ctx().op(ar).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![arv, cst],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            let addv = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![addv], vec![], body);
        }
        SwapOperationsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // [const', Add(arg, const'), AffineReshape, return] — the old
        // Add + the const-side reshaped const replace the AR-first form
        assert_eq!(
            names,
            vec!["const.Declare", "IE.Add", "IE.AffineReshape", "func.return"]
        );
        // the new Add takes the BLOCK ARG directly at [1]
        let add = ops[1];
        assert_eq!(ctx.op(add).operands.len(), 2);
        let in0 = ctx.op(add).operands[0];
        assert!(matches!(
            ctx.defining_op(in0),
            None // the block arg has no defining op
        ));
        assert_eq!(ctx.value(ctx.op(add).results[0]).ty.shape.raw(), &[1]);
        // the cloned AR follows with the [1,1,1,1] type
        assert_eq!(
            ctx.value(ctx.op(ops[2]).results[0]).ty.shape.raw(),
            &[1, 1, 1, 1]
        );
    }

    /// :318-323 — a parent view with more than one use declines.
    #[test]
    fn swap_declines_multi_use_parent() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, si32(vec![1]));
        let cst = const_si32(&mut ctx, body, vec![1, 1, 1, 1], -3);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ar = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![arg],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 1, 1, 1]));
            let arv = b.ctx().op(ar).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![arv, cst],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            // a SECOND user of the AR (non-identity order — the greedy
            // driver's fold surface removes identity transposes)
            let t = b.create(
                OpName::new("IE", "Transpose"),
                vec![arv],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(t, "order", Attribute::IntArray(vec![0, 2, 1, 3]));
            let addv = b.ctx().op(add).results[0];
            let tv = b.ctx().op(t).results[0];
            b.create(OpName::new("func", "return"), vec![addv, tv], vec![], body);
        }
        SwapOperationsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "const.Declare",
                "IE.AffineReshape",
                "IE.Add",
                "IE.Transpose",
                "func.return"
            ]
        );
    }
}
