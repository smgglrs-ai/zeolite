//! VPU.EfficientIROrder — dialect/VPU/transforms/passes/
//! efficient_ir_order.cpp (518 l), 1:1 (corpus-scoped).
//!
//! THE SESSION RESULT (stage28-mnist): mnist-12 crosses the tiling
//! family (dump-proven no-ops, tiling_strategy_assignment.rs) and
//! stops HERE — five NCE compute ops trip the old no-op-or-gap form.
//! The pass is now translated as the POSITIONAL-EFFECT check: every
//! arm either provably declines or provably does not move anything on
//! the corpus IR; an op that WOULD move errors loudly (the honest
//! untranslated surface — the move itself is a pure reordering, but
//! the substrate's emission order is the blob's task order, so a
//! silent misorder would corrupt the byte gate).
//!
//! # The arms (safeRunOnFunc :475-512) under the golden config
//!
//! 1. **hasVFBlock** (:478-496) — the VF-block reorder +
//!    SDPA-producer moves. The substrate never creates
//!    VPU.VerticalFusion ops (WrapVerticalFusionRegion's wrap is not
//!    modeled — its NET effect is the dump-proven identity: the
//!    reference wraps every isVFSupported single-result op
//!    (wrap_vf_rewriter.cpp:13-42), merges nothing (the
//!    VFPatternMatcher's three patterns — DynamicDequantConv /
//!    SDPAMatMul / SDPA, vf_pattern_matcher.cpp:31-34 — have no
//!    corpus root), and UnrollUnusedVerticalFusionRegion unwraps every
//!    unmerged region; the IR entering VfTiling is byte-identical to
//!    the IR entering TilingStrategyAssignment on ALL FIVE entries).
//!    A VerticalFusion op in the substrate errors loudly.
//! 2. **reorderConcatBranches** — `enableReorderConcatBranches` =
//!    false (dialect passes.hpp:139-142 cl::init(false)); the arm is
//!    dead at the golden config.
//! 3. **reorderOperations(NCE ops)** (reorder_ir_utils.cpp:31-108,
//!    the reversed walk):
//!    - the EltwiseOp multi-input arm (:38-53): moveAfter(last
//!      parent) — checked: the op must ALREADY sit immediately after
//!      its last parent;
//!    - the general arm (:55-70): moveBefore(first user) — checked:
//!      the op must ALREADY sit immediately before its first user
//!      (a dead op has no user and never moves);
//!    - the Dequant-weights pull (:72-104): a VPU.Dequantize producer
//!      on the weights operand would be moved — no corpus producer
//!      exists (the weights are const/GroupSparseTensor forms);
//!      present → loud.
//! 4. **reordeNCEOpAsWeightScaleTable** (:420-461): requires a
//!    weightTableScale operand whose producer chain bottom is an
//!    NCEMaxPool/NCEEltwise BEFORE the consumer — the corpus NCE ops
//!    carry no scale operand (the 3-operand input/filter/weightsTable
//!    form, the dump's own); a >3-operand NCE op errors loudly
//!    (unclassified operand surface).
//!
//! The dump evidence: the IR is byte-identical from Before-
//! TilingStrategyAssignment to Before-VfTiling on all five entries
//! (the EfficientIROrder slot is inside that window) — the positional
//! identity is the reference's own behavior, not an assumption.

use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.EfficientIROrder";

fn is_nce_op(name: &OpName) -> bool {
    name.dialect == "VPU" && NCE_INTERFACE_OPS.contains(&name.op.as_str())
}

/// The pass — the positional-effect check over every func body.
pub struct EfficientIROrderPass;

impl Pass for EfficientIROrderPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/efficient_ir_order.cpp:475-512 + dialect/VPU/utils/reorder_ir_utils.cpp:31-108"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            let order = ctx.walk_block(body);
            // arm 1: no VF blocks in the substrate (the wrap is
            // unmodeled; its net is the dump-proven identity)
            for &op in &order {
                if ctx.op(op).name == OpName::new("VPU", "VerticalFusion") {
                    return Err(PassError {
                        pass: PASS,
                        message: "a VPU.VerticalFusion op in the substrate — the \
                                  VF-block reorder arm (:478-496) is not translated \
                                  (the wrap/unroll net is the modeled identity)"
                            .to_string(),
                    });
                }
            }
            // arm 3: reorderOperations over the NCE ops (the reversed
            // walk's per-op moves — checked positionally)
            for &op in &order {
                let name = ctx.op(op).name.clone();
                if !is_nce_op(&name) {
                    continue;
                }
                let operands = ctx.op(op).operands.clone();
                let results = ctx.op(op).results.clone();
                // the Dequant-weights pull (:72-104)
                if operands.len() > 1 {
                    if let Some(def) = ctx.defining_op(operands[1]) {
                        if ctx.op(def).name == OpName::new("VPU", "Dequantize") {
                            return Err(PassError {
                                pass: PASS,
                                message: format!(
                                    "VPU.{} at {:?} has a Dequantize weights \
                                     producer — the dequant-pull move (:72-104) is \
                                     not translated; no corpus producer exists",
                                    name.op,
                                    ctx.op(op).loc
                                ),
                            });
                        }
                    }
                }
                // the weight-scale-table arm (:420-461): the corpus NCE
                // form is the 3-operand input/filter/weightsTable
                if operands.len() > 3 {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "VPU.{} at {:?} carries {} operands — the \
                             weightTableScale arm (:420-461) surface is not \
                             classified (the corpus form is 3 operands)",
                            name.op,
                            ctx.op(op).loc,
                            operands.len()
                        ),
                    });
                }
                // the Eltwise multi-input arm vs the general arm
                let is_eltwise = name.op == "NCEEltwise";
                let compute_parent_count = operands
                    .iter()
                    .filter(|&&v| {
                        ctx.defining_op(v)
                            .map(|d| is_nce_op(&ctx.op(d).name))
                            .unwrap_or(false)
                    })
                    .count();
                if is_eltwise && compute_parent_count > 1 {
                    // moveAfter(last parent): the op must already sit
                    // immediately after its last operand-producing op
                    let mut parent_pos = Vec::new();
                    for &v in &operands {
                        if let Some(d) = ctx.defining_op(v) {
                            if let Some(p) = order.iter().position(|&o| o == d) {
                                parent_pos.push(p);
                            }
                        }
                    }
                    let last = parent_pos.iter().max().copied();
                    let my_pos = order.iter().position(|&o| o == op);
                    if let (Some(last), Some(me)) = (last, my_pos) {
                        if me != last + 1 {
                            return Err(PassError {
                                pass: PASS,
                                message: format!(
                                    "VPU.{} at {:?} would MOVE (the eltwise \
                                     arm moves it after its last parent, \
                                     reorder_ir_utils.cpp:38-53) — the \
                                     positional reorder is not translated; no \
                                     corpus eltwise moves",
                                    name.op,
                                    ctx.op(op).loc
                                ),
                            });
                        }
                    }
                    continue;
                }
                // the general arm: moveBefore(first user) — the op
                // must already sit immediately before its first user
                let mut user_pos: Vec<usize> = Vec::new();
                for &r in &results {
                    for u in &ctx.values[r.0 as usize].uses {
                        if let Some(p) = order.iter().position(|&o| o == u.op) {
                            user_pos.push(p);
                        }
                    }
                }
                if let Some(first) = user_pos.iter().min().copied() {
                    let me = order.iter().position(|&o| o == op).unwrap();
                    if me + 1 != first {
                        return Err(PassError {
                            pass: PASS,
                            message: format!(
                                "VPU.{} at {:?} would MOVE (the general arm \
                                 moves it before its first user, \
                                 reorder_ir_utils.cpp:55-70) — the positional \
                                 reorder is not translated; on the corpus every \
                                 NCE op already sits at its first user",
                                name.op,
                                ctx.op(op).loc
                            ),
                        });
                    }
                }
                // no user → dead op → never moves
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, InsertPos, OpBuilder};

    fn ty(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// a linear conv→pool chain (the mnist form): every op sits at its
    /// first user — the pass no-ops.
    #[test]
    fn linear_chain_does_not_move() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let in_val = ctx.add_block_arg(body, ty(vec![1, 16, 28, 28]));
        let f_val = ctx.add_block_arg(body, ty(vec![16, 16, 5, 5]));
        let w_val = ctx.add_block_arg(body, ty(vec![16, 1, 1, 4]));
        let conv = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCEConvolution"),
            vec![in_val, f_val, w_val],
            vec![ty(vec![1, 16, 28, 28])],
            Some("conv".into()),
            InsertPos::Before(ret),
        );
        let conv_out = ctx.op(conv).results[0];
        let pool = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCEMaxPool"),
            vec![conv_out],
            vec![ty(vec![1, 16, 14, 14])],
            Some("pool".into()),
            InsertPos::Before(ret),
        );
        ctx.op_mut(ret).operands = vec![ctx.op(pool).results[0]];
        EfficientIROrderPass
            .run(&mut ctx, &PassContext::default())
            .expect("the linear chain is already in efficient order");
    }

    /// an op separated from its user by an unrelated op WOULD move —
    /// the loud error.
    #[test]
    fn displaced_op_errors_loudly() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let in_val = ctx.add_block_arg(body, ty(vec![1, 16, 28, 28]));
        let f_val = ctx.add_block_arg(body, ty(vec![16, 16, 5, 5]));
        let w_val = ctx.add_block_arg(body, ty(vec![16, 1, 1, 4]));
        let conv = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCEConvolution"),
            vec![in_val, f_val, w_val],
            vec![ty(vec![1, 16, 28, 28])],
            Some("conv".into()),
            InsertPos::Before(ret),
        );
        let other = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCEConvolution"),
            vec![in_val, f_val, w_val],
            vec![ty(vec![1, 16, 28, 28])],
            Some("other".into()),
            InsertPos::Before(ret),
        );
        let _ = other;
        let conv_out = ctx.op(conv).results[0];
        let pool = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCEMaxPool"),
            vec![conv_out],
            vec![ty(vec![1, 16, 14, 14])],
            Some("pool".into()),
            InsertPos::Before(ret),
        );
        ctx.op_mut(ret).operands = vec![ctx.op(pool).results[0]];
        let err = EfficientIROrderPass
            .run(&mut ctx, &PassContext::default())
            .expect_err("the displaced conv must error");
        assert_eq!(err.pass, PASS);
        assert!(err.message.contains("MOVE"), "{}", err.message);
    }
}
