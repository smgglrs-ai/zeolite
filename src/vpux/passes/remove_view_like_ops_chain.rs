//! RemoveViewLikeOpsChain — 1:1 from
//! `dialect/IE/transforms/passes/remove_view_like_ops_chain.cpp`
//! (the IE `optimize-view-like-ops` block's FIRST member,
//! dialect/IE/transforms/pipelines.cpp:25 — before the CSE and
//! uniquify-similar-ops that complete the block).
//!
//! `ViewLikeOpsChainRewriter` (cpp:26-103): a single-use pure-view op
//! whose chain of single-use pure-view users returns to the ORIGINAL
//! input type is a layout roundtrip — the whole sub-chain is bypassed
//! (the last view's uses take the first view's input):
//!
//! ```text
//! LayerOp -> ViewLikeOp1 -> ... -> ViewLikeOpX -> LayerOp
//! becomes   LayerOp -> ... (the type-returning sub-chain drops)
//! ```
//!
//! THE MILE-9 SCOPE: this is the late-tail AR/PermuteCast consumer —
//! the exit census's IE.AffineReshape +1932 / IE.PermuteCast +3385
//! rows are the un-bypassed roundtrips this member removes (the
//! reference's own AR count falls 6620 -> 599 across the late tail).
//!
//! `IE::isPureViewOp` (IR/ops_interfaces.cpp:512-514) = the
//! IE::ViewLikeOpInterface op set (tblgen): QuantizeCast,
//! AffineReshape, Reshape, ShapeCast, Squeeze, Unsqueeze, LayoutCast,
//! PermuteCast. The driver is the reference's own
//! collectOpsAndApplyPatterns (walk_utils).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// IR/ops_interfaces.cpp:512-514 `IE::isPureViewOp` — the
/// IE::ViewLikeOpInterface op set (the tblgen trait attachments).
pub(crate) fn is_view_like(name: &OpName) -> bool {
    if name.dialect != "IE" {
        return false;
    }
    matches!(
        name.op.as_str(),
        "QuantizeCast"
            | "AffineReshape"
            | "Reshape"
            | "ShapeCast"
            | "Squeeze"
            | "Unsqueeze"
            | "LayoutCast"
            | "PermuteCast"
    )
}

/// NDTypeInterface equality on the semantic fields (shape, order,
/// element type, memory kind, quant) — the substrate's `strides`
/// cache is not part of the reference's type identity.
fn same_type(ctx: &IrContext, a: ValueId, b: ValueId) -> bool {
    let ta = &ctx.value(a).ty;
    let tb = &ctx.value(b).ty;
    ta.shape.raw() == tb.shape.raw()
        && ta.order == tb.order
        && ta.elem_type == tb.elem_type
        && ta.mem_kind == tb.mem_kind
        && ta.quant == tb.quant
}

/// cpp:26-103 `ViewLikeOpsChainRewriter`.
struct ViewLikeOpsChainRewriter {
    root: OpName,
}

impl RewritePattern for ViewLikeOpsChainRewriter {
    fn name(&self) -> &'static str {
        "ViewLikeOpsChainRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/remove_view_like_ops_chain.cpp:26-103"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root || !is_view_like(&rw.ctx.op(op).name) {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() != 1 {
            return Ok(false);
        }
        let chain_input = od.operands[0];
        if !single_use(rw.ctx, od.results[0]) {
            return Ok(false);
        }

        // :72-90 — walk the single-use pure-view chain forward to the
        // longest sub-chain whose output type returns to the input's
        let mut chain: Vec<OpId> = vec![op];
        let mut current = *rw.ctx.users(od.results[0]).first().unwrap();
        while is_view_like(&rw.ctx.op(current).name)
            && rw.ctx.op(current).operands.len() == 1
            && single_use(rw.ctx, rw.ctx.op(current).results[0])
        {
            chain.push(current);
            if same_type(rw.ctx, chain_input, rw.ctx.op(current).results[0]) {
                break;
            }
            let users = rw.ctx.users(rw.ctx.op(current).results[0]);
            if users.len() != 1 {
                break;
            }
            current = users[0];
        }

        let last = *chain.last().unwrap();
        if !same_type(rw.ctx, chain_input, rw.ctx.op(last).results[0]) {
            return Ok(false);
        }
        // :97-99 — replaceAllOpUsesWith(lastViewLikeOp, input)
        let last_result = rw.ctx.op(last).results[0];
        rw.ctx.replace_all_uses_with(last_result, chain_input);
        Ok(true)
    }
}

fn single_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.users(v).len() == 1
}

pub struct RemoveViewLikeOpsChainPass;

impl Pass for RemoveViewLikeOpsChainPass {
    fn name(&self) -> &'static str {
        "IE.remove-view-like-ops-chain"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/remove_view_like_ops_chain.cpp:107-129 (the optimize-view-like-ops block head, pipelines.cpp:25)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            // the interface pattern visits every ViewLike op class —
            // one registration per root on this substrate
            for op in [
                "QuantizeCast",
                "AffineReshape",
                "Reshape",
                "ShapeCast",
                "Squeeze",
                "Unsqueeze",
                "LayoutCast",
                "PermuteCast",
            ] {
                set.add(Box::new(ViewLikeOpsChainRewriter {
                    root: OpName::new("IE", op),
                }));
            }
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
    use crate::vpux::ir::{create_op_at, InsertPos};

    fn f16(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// The worked case: AR -> ShapeCast -> AR returning to the input
    /// type — the whole chain bypasses.
    #[test]
    fn bypasses_the_type_returning_chain() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let input = ctx.add_block_arg(blk, f16(vec![1, 64, 1, 1]));
        // AR -> [64, 1, 1, 1]
        let ar1 = create_op_at(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![f16(vec![64, 1, 1, 1])],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(
            ar1,
            "dim_mapping",
            crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0], vec![1], vec![2], vec![3]]),
        );
        ctx.set_attr(
            ar1,
            "shape_value",
            crate::vpux::ir::Attribute::IntArray(vec![64, 1, 1, 1]),
        );
        // ShapeCast -> [1, 64, 1, 1] (same elem)
        let ar1_out = ctx.op(ar1).results[0];
        let sc = create_op_at(
            &mut ctx,
            OpName::new("IE", "ShapeCast"),
            vec![ar1_out],
            vec![f16(vec![64, 1, 1, 1])],
            None,
            InsertPos::BlockEnd(blk),
        );
        // AR -> [1, 64, 1, 1] (returns to the input type)
        let sc_out = ctx.op(sc).results[0];
        let ar2 = create_op_at(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![sc_out],
            vec![f16(vec![1, 64, 1, 1])],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(
            ar2,
            "dim_mapping",
            crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0], vec![1], vec![2], vec![3]]),
        );
        ctx.set_attr(
            ar2,
            "shape_value",
            crate::vpux::ir::Attribute::IntArray(vec![1, 64, 1, 1]),
        );
        // a consumer
        let ar2_out = ctx.op(ar2).results[0];
        let user = create_op_at(
            &mut ctx,
            OpName::new("IE", "Add"),
            vec![ar2_out, input],
            vec![f16(vec![1, 64, 1, 1])],
            None,
            InsertPos::BlockEnd(blk),
        );
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = ViewLikeOpsChainRewriter {
            root: OpName::new("IE", "AffineReshape"),
        };
        assert!(pattern.match_and_rewrite(ar1, &mut rw).unwrap());
        // the consumer reads the ORIGINAL input; the chain tail is
        // detached (the dead chain ops ride the driver's local DCE,
        // as in the reference)
        assert_eq!(ctx.op(user).operands[0], input);
        assert!(ctx.users(ctx.op(ar2).results[0]).is_empty());
    }

    /// A chain that does NOT return to the input type is preserved.
    #[test]
    fn keeps_the_type_changing_chain() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let input = ctx.add_block_arg(blk, f16(vec![1, 64, 1, 1]));
        let ar1 = create_op_at(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![f16(vec![64, 1, 1, 1])],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(
            ar1,
            "dim_mapping",
            crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0], vec![1], vec![2], vec![3]]),
        );
        ctx.set_attr(
            ar1,
            "shape_value",
            crate::vpux::ir::Attribute::IntArray(vec![64, 1, 1, 1]),
        );
        let ar1_out = ctx.op(ar1).results[0];
        let _user = create_op_at(
            &mut ctx,
            OpName::new("IE", "Add"),
            vec![ar1_out, input],
            vec![f16(vec![64, 1, 1, 1])],
            None,
            InsertPos::BlockEnd(blk),
        );
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = ViewLikeOpsChainRewriter {
            root: OpName::new("IE", "AffineReshape"),
        };
        assert!(!pattern.match_and_rewrite(ar1, &mut rw).unwrap());
    }
}
