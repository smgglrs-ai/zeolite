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
//!    NCE.MaxPool/NCE.Eltwise BEFORE the consumer — the corpus NCE ops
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

/// The op's LIVE position in its own block (isBeforeInBlock's numeric
/// form — recomputed after every move, exactly as the C++ reads the
/// block order live during the reversed walk).
fn live_pos(ctx: &IrContext, op: OpId) -> usize {
    let block = match ctx.op(op).block {
        Some(b) => b,
        None => return usize::MAX,
    };
    ctx.block(block)
        .ops
        .iter()
        .position(|&o| o == op)
        .unwrap_or(usize::MAX)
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
            // arm 1: hasVFBlock — safeRunOnFunc's first gate (:478-487:
            // blocks exist → reorderOperationsInVFBlock +
            // collectVfOpsToMoveBeforeSDPA, then RETURN — the
            // concat/reorder arms never run at that position).
            //
            // QWEN ROUND-15 ATTRIBUTION (the staging-MIRROR root, f.17
            // (A) — NOT yet a landed fix; see docs (f.18)): the
            // reference's own LOG_TRACE pins the control flow on this
            // graph (scripts/q15-efficient-probe.sh):
            //  - the STRATEGY-position invocation (pipelines.cpp:193,
            //    pre-wrap) runs BOTH the concat-branches arm
            //    (enableReorderConcatBranches = TRUE for NPU40XX,
            //    NPU40XX/core/pipelines_options.hpp:37-40 — "Reordering
            //    70 branch(es) in execution order before ConcatOp" per
            //    down_proj band, q15-efficient.log:1-343) and the
            //    main-block reorder (:505-507, "Reordering 4240
            //    operation(s)", :344-345);
            //  - the In-VF-pipeline invocation (:308, post-wrap) takes
            //    the VF arm and returns ("Function contains
            //    VerticalFusion block(s)" :4586) — the wrap rewriter
            //    has wrapped all 4586 VF-interface ops into single-op
            //    VPU.VerticalFusion regions (q15-vfwrap: 3688
            //    NCE.Convolution, 224 NCE.AveragePool, 215 NCE.Eltwise,
            //    119 Convert, 85 Multiply, 57 RMS, 56 NCE.MatMul, 29
            //    NCE.DepthConvolution, 28×{Swish, SoftMax, MaxPool,
            //    RoPE}, 1 Sin) and UnrollUnusedVerticalFusionRegion
            //    restores them position-identically afterwards.
            // OURS runs only the In-VF position member with the
            // main-block reorder arms (no VF ops exist in our IR — the
            // wrap family is the recorded modeled-identity noop), so
            // ours moves the 70-part down band (patrs sharing ONE
            // Concat user) matmul_69-first = the staging MIRROR. The
            // fix is NOT this member alone: replicating the reference
            // requires the strategy-position member with the
            // concat-branches arm, WHICH on our upstream state (the
            // MatMulslice_N group runs ASC where the reference runs
            // DESC — the q15-efforder BEFORE-dump: slice offsets
            // 8832..0, :7731-7745) produces the band DESC, and with no
            // strategy member at all FeasibleAllocation's aliases
            // analysis panics on the unvisited-region edge (r15f) —
            // the band-ASC downstream is not reachable until the
            // UPSTREAM SLICE-ORDER root lands. ROUND-16 entry #1.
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
            // walk's per-op moves — reorder_ir_utils.cpp:31-108).
            // GQA/ZDEC2 RECONCILE (zdec13): the stage28 positional-
            // identity proof is REFUTED on zdec2 — the reference's own
            // EfficientIROrder BEFORE/AFTER dumps pin the move (the qk
            // NCE.Convolution lands immediately before its first user,
            // the softmax, AFTER the pv MaxPool chain — both layers).
            // The moves are now TRANSLATED (the earlier corpus entries
            // are no-ops by the stage28 proof: every op already sat at
            // its first user / last parent there).
            for &op in order.iter().rev() {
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
                // :38-53 — the EltwiseOp multi-input arm: moveAfter the
                // LAST parent (all operand definers, block-position
                // order)
                let is_eltwise = name.op == "NCE.Eltwise";
                if is_eltwise && operands.len() > 1 {
                    let mut parents: Vec<OpId> = operands
                        .iter()
                        .filter_map(|&v| ctx.defining_op(v))
                        .collect();
                    parents.sort_by_key(|&p| live_pos(ctx, p));
                    if let Some(&last) = parents.last() {
                        if last != op {
                            ctx.move_after(op, last);
                        }
                    }
                    continue;
                }
                // :55-70 — the general arm: moveBefore the FIRST user
                // (the earliest direct user across all results, the
                // live block position)
                let mut first_user: Option<(usize, OpId)> = None;
                let my_block = ctx.op(op).block;
                for &r in &results {
                    for u in &ctx.values[r.0 as usize].uses {
                        // getFirstUser orders only same-block users
                        // (analysis.cpp:24-27)
                        if ctx.op(u.op).block != my_block {
                            continue;
                        }
                        let p = live_pos(ctx, u.op);
                        if let Some((best, _)) = first_user {
                            if p < best {
                                first_user = Some((p, u.op));
                            }
                        } else {
                            first_user = Some((p, u.op));
                        }
                    }
                }
                if let Some((_, user)) = first_user {
                    if user != op {
                        ctx.move_before(op, user);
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
            OpName::new("VPU", "NCE.Convolution"),
            vec![in_val, f_val, w_val],
            vec![ty(vec![1, 16, 28, 28])],
            Some("conv".into()),
            InsertPos::Before(ret),
        );
        let conv_out = ctx.op(conv).results[0];
        let pool = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCE.MaxPool"),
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

    /// GQA/ZDEC2 RECONCILE (zdec13): the positional moves are now
    /// TRANSLATED (the stage28 loud-error placeholder is gone — zdec2's
    /// own dumps pin the reference moving the qk conv to its first
    /// user). The displaced conv now MOVES to immediately before its
    /// first user (the pool), jumping the unrelated `other` conv.
    #[test]
    fn displaced_op_moves_before_its_first_user() {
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
            OpName::new("VPU", "NCE.Convolution"),
            vec![in_val, f_val, w_val],
            vec![ty(vec![1, 16, 28, 28])],
            Some("conv".into()),
            InsertPos::Before(ret),
        );
        let other = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCE.Convolution"),
            vec![in_val, f_val, w_val],
            vec![ty(vec![1, 16, 28, 28])],
            Some("other".into()),
            InsertPos::Before(ret),
        );
        let _ = other;
        let conv_out = ctx.op(conv).results[0];
        let pool = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCE.MaxPool"),
            vec![conv_out],
            vec![ty(vec![1, 16, 14, 14])],
            Some("pool".into()),
            InsertPos::Before(ret),
        );
        ctx.op_mut(ret).operands = vec![ctx.op(pool).results[0]];
        EfficientIROrderPass
            .run(&mut ctx, &PassContext::default())
            .expect("the reorder runs");
        // the conv must now sit IMMEDIATELY before its first user (the
        // pool), having jumped the unrelated `other` conv
        let ops: Vec<OpId> = ctx.block(body).ops.clone();
        let pos = |o: OpId| ops.iter().position(|&x| x == o).unwrap();
        let (p_conv, p_pool) = (pos(conv), pos(pool));
        assert_eq!(
            p_pool,
            p_conv + 1,
            "the conv must precede its user directly"
        );
        assert!(
            pos(other) < p_conv,
            "the unrelated conv must have been jumped (other={}, conv={})",
            pos(other),
            p_conv
        );
    }
}
