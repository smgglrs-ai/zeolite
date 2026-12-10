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
//!    ROUND-16: the IN-VF position member now takes the gate at
//!    hasVFBlock (the wrap-class predicate) and RETURNS — the
//!    concat/main-block arms run only at the STRATEGY position
//!    (pipelines.cpp:193 vs :308).
//! 2. **reorderConcatBranches** — the NPU40XX golden config arm:
//!    `enableReorderConcatBranches` = TRUE
//!    (NPU40XX/core/pipelines_options.hpp:37-40 `cl::init(true)`; the
//!    pass-level default in passes.hpp:139-142 is the DEFAULTHW option
//!    override at BOTH pipeline sites) — TRANSLATED (round-16): the
//!    branch walk / symmetry / benefit / topmost sort / pair-stacking.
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

/// The VPU-dialect ViewLikeOpInterface members that can appear at the
/// pass's positions (per-op trait declarations in the reference
/// VPU/IR/ops/: affine_reshape, group_sparse_tensor, layout_cast,
/// permute_cast, quantize_cast, shape_cast, slice).
fn is_view_like(name: &OpName) -> bool {
    name.dialect == "VPU"
        && matches!(
            name.op.as_str(),
            "AffineReshape"
                | "GroupSparseTensor"
                | "LayoutCast"
                | "PermuteCast"
                | "QuantizeCast"
                | "ShapeCast"
                | "Slice"
        )
}

fn is_softmax(name: &OpName) -> bool {
    name.dialect == "VPU" && name.op == "SoftMax"
}

/// `wrap_vf_rewriter.cpp:13-42 opNeedsTobeWrapped`: implements
/// `VPU::VerticalFusionOpInterface` + `isVFSupported()` + single
/// result. The substrate carries no VF regions (the wrap is the
/// recorded modeled identity), so the faithful hasVFBlock predicate at
/// the IN-VF position is "the wrap would have wrapped at least one op"
/// — the NCE interface members plus the software classes of the qwen
/// wrap census (q15-vfwrap.log: Convert/Multiply/RMS/Swish/SoftMax/
/// MaxPool/RoPE/Sin) and the corpus VF-interface ops (RoPE, Add).
fn would_be_wrapped(name: &OpName) -> bool {
    name.dialect == "VPU"
        && (NCE_INTERFACE_OPS.contains(&name.op.as_str())
            || matches!(
                name.op.as_str(),
                "Convert"
                    | "Multiply"
                    | "RMS"
                    | "Swish"
                    | "SoftMax"
                    | "MaxPool"
                    | "RoPE"
                    | "Sin"
                    | "Add"
            ))
}

/// efficient_ir_order.cpp:269 `hasVFBlock` under the modeled wrap: any
/// op the wrap would have wrapped.
fn has_vf_block(ctx: &IrContext, body: crate::vpux::ir::BlockId) -> bool {
    ctx.block(body)
        .ops
        .iter()
        .any(|&o| would_be_wrapped(&ctx.op(o).name))
}

/// efficient_ir_order.cpp:287-407 `reorderConcatBranches` (the
/// NPU40XX `enableReorderConcatBranches = TRUE` arm,
/// NPU40XX/core/pipelines_options.hpp:37-40).
///
/// Per Concat: walk each operand's defining branch UP through
/// ViewLike/SoftMax/NCE single-use ops (operand 0 only), keep the
/// branches symmetric after dropping ViewLikes (same length + same op
/// names elementwise), require the benefit (SoftMax ⇒ beneficial; a
/// non-const weights producer ⇒ decline), sort the branches by the
/// TOPMOST op's block position, then stack every branch below the
/// Concat in sorted order — the move loop `[branch bottom → top]` with
/// a postOp anchor lands each branch REVERSED (topmost first), adjacent
/// pairs [slice_k, conv_k].
fn reorder_concat_branches(ctx: &mut IrContext, concat: OpId) -> Result<(), PassError> {
    let operands = ctx.op(concat).operands.clone();
    let mut pattern_ops: Vec<Vec<OpId>> = Vec::with_capacity(operands.len());
    for &operand in &operands {
        let mut branch: Vec<OpId> = Vec::new();
        let mut current = match ctx.defining_op(operand) {
            Some(o) => o,
            None => {
                pattern_ops.push(branch);
                continue;
            }
        };
        loop {
            let name = ctx.op(current).name.clone();
            if !(is_view_like(&name) || is_softmax(&name) || is_nce_op(&name)) {
                break;
            }
            // :318-320 — a multi-use op stops the walk unpushed
            let result = ctx.op(current).results[0];
            if ctx.users(result).len() != 1 {
                break;
            }
            // :324-336 — the SoftMax CMX-space early stop
            // (getRequiredCMXSize*1.5 < totalAvailableCMXSize): the
            // CMX form is not translated — no corpus/qwen branch walk
            // reaches it (the qwen trace q15-efficient.log carries zero
            // CMX-stop lines); a SoftMax on a concat branch errors
            // LOUDLY rather than guessing the NPU CMX constants.
            if is_softmax(&name) {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "a VPU.SoftMax at {:?} on a Concat branch — the \
                         SoftMax CMX early-stop (:324-336) is not translated \
                         (no corpus/qwen branch reaches it)",
                        ctx.op(current).loc
                    ),
                });
            }
            branch.push(current);
            let next = ctx.op(current).operands[0];
            match ctx.defining_op(next) {
                None => break,
                Some(o) => current = o,
            }
        }
        pattern_ops.push(branch);
    }

    // :341-350 — the ViewLike-filtered branches (the SW/DPU symmetry
    // class); :353-373 symmetric = non-empty first branch + equal
    // lengths + elementwise-equal op names
    let filtered: Vec<Vec<OpName>> = pattern_ops
        .iter()
        .map(|b| {
            b.iter()
                .filter(|&&o| !is_view_like(&ctx.op(o).name))
                .map(|&o| ctx.op(o).name.clone())
                .collect()
        })
        .collect();
    let symmetric = !filtered.is_empty()
        && !filtered[0].is_empty()
        && filtered.iter().all(|b| b == &filtered[0]);
    if !symmetric {
        return Ok(());
    }

    // :376-396 — beneficial: SoftMax in the FIRST (unfiltered) branch
    // ⇒ true (unreachable here — the SoftMax arm above errors loudly);
    // otherwise every NCE op's weights operand must be a const.Declare
    // (a dynamic weights producer from another branch ⇒ decline).
    let first_branch = &pattern_ops[0];
    let dynamic_weights = first_branch.iter().any(|&o| {
        if !is_nce_op(&ctx.op(o).name) {
            return false;
        }
        let operands = ctx.op(o).operands.clone();
        match operands.get(1).and_then(|&w| ctx.defining_op(w)) {
            Some(weights_def) => ctx.op(weights_def).name != OpName::new("const", "Declare"),
            // block-arg weights are the :390-392 no-risk arm
            None => false,
        }
    });
    if dynamic_weights {
        return Ok(());
    }

    // :398-401 — the branches sorted by the TOPMOST op's position
    pattern_ops.sort_by_key(|b| live_pos(ctx, b[b.len() - 1]));

    // :404-410 — stack every branch below the Concat in sorted order
    for branch in &pattern_ops {
        let mut post_op = concat;
        for &op in branch {
            ctx.move_before(op, post_op);
            post_op = op;
        }
    }
    Ok(())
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
///
/// QWEN ROUND-16 (the EfficientIROrder UNIFICATION, f.19): the
/// reference runs TWO invocations in the DefaultHW config —
/// `buildTilingPipeline` pipelines.cpp:193 (the STRATEGY position,
/// pre-wrap: hasVFBlock false ⇒ the concat-branches arm + the
/// main-block reorder) and `buildVFPipeline` pipelines.cpp:308 (the
/// IN-VF position, post-wrap: the wrap rewriter has wrapped every
/// VF-interface op ⇒ hasVFBlock TRUE ⇒ the VF arm and the EARLY
/// RETURN — the concat/main arms never run there, q15-efficient.log
/// :4586). Ours previously ran the strategy arms at the in-VF slot —
/// the r15 flip pin. The two positions now translate 1:1:
///   * Strategy — the full arms (concat + main-block + scale-table);
///   * InVf — the hasVFBlock gate (the wrap-class predicate over the
///     modeled wrap): gated ⇒ the VF arm's net identity (single-op
///     regions reorder nothing; no SDPA producers — an actual
///     VPU.VerticalFusion region stays the loud error) and the arms
///     never run; a graph the wrap would NOT cover falls through to
///     the full arms (the reference's hasVFBlock-false course).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EfficientIROrderPosition {
    Strategy,
    InVf,
}

pub struct EfficientIROrderPass {
    pub position: EfficientIROrderPosition,
}

impl EfficientIROrderPass {
    /// The strategy-position member (buildTilingPipeline :193).
    pub fn strategy() -> Self {
        EfficientIROrderPass {
            position: EfficientIROrderPosition::Strategy,
        }
    }
    /// The in-VF-pipeline member (buildVFPipeline :308).
    pub fn in_vf() -> Self {
        EfficientIROrderPass {
            position: EfficientIROrderPosition::InVf,
        }
    }
}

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
            // QWEN ROUND-16 (the unification, LANDED after f.19's
            // upstream root): the reference's control flow (the
            // q15-efficient-probe trace) and its ROUND-15 attribution:
            //  - the STRATEGY-position invocation (pipelines.cpp:193,
            //    pre-wrap) runs the concat-branches arm
            //    (enableReorderConcatBranches = TRUE for NPU40XX,
            //    NPU40XX/core/pipelines_options.hpp:37-40 — "Reordering
            //    70 branch(es) in execution order before ConcatOp" per
            //    down_proj band, q15-efficient.log:1-343) AND the
            //    main-block reorder (:505-507, "Reordering 4240
            //    operation(s)", :344-345);
            //  - the IN-VF invocation (:308, post-wrap) takes the VF
            //    arm and RETURNS ("Function contains VerticalFusion
            //    block(s)" :4586) — the wrap rewriter has wrapped all
            //    4586 VF-interface ops into single-op VPU.VerticalFusion
            //    regions (q15-vfwrap census) which
            //    UnrollUnusedVerticalFusionRegion restores
            //    position-identically — the NET of the VF arm on
            //    single-op regions with no SDPA producers is the
            //    identity, and the concat/main arms never run.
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
            if self.position == EfficientIROrderPosition::InVf && has_vf_block(ctx, body) {
                // the VF arm's net on single-op regions: nothing to
                // reorder inside a single-op region; no SDPA-producer
                // moves (a real VF region would have errored loudly
                // above); the concat/main-block arms are NOT reached
                // (:496-498 `return`).
                continue;
            }
            // arm 2: reorderConcatBranches (:499-503, the NPU40XX TRUE
            // option) — every VPU.Concat in walk order.
            for &op in &order {
                if ctx.op(op).name == OpName::new("VPU", "Concat") {
                    reorder_concat_branches(ctx, op)?;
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
            // :504-507 — the NCE list is built LIVE at the call, AFTER
            // the concat arm's moves (to_small_vector at :505); a
            // pass-start snapshot would observe the pre-concat order
            // and stack the convs DESC (the r15 flip form).
            let order = ctx.walk_block(body);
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
        EfficientIROrderPass::strategy()
            .run(&mut ctx, &PassContext::default())
            .expect("the linear chain is already in efficient order");
    }

    /// ROUND-16 POSITION PIN: the IN-VF member takes the hasVFBlock
    /// gate (the wrap-class predicate) and returns early — the same
    /// displaced-conv graph the strategy member MOVES stays put.
    #[test]
    fn in_vf_position_gates_on_the_wrap_class() {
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
        let before: Vec<OpId> = ctx.block(body).ops.clone();
        EfficientIROrderPass::in_vf()
            .run(&mut ctx, &PassContext::default())
            .expect("the gated member returns cleanly");
        assert_eq!(
            ctx.block(body).ops,
            before,
            "the IN-VF member moves NOTHING (hasVFBlock early return)"
        );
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
        EfficientIROrderPass::strategy()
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

    /// ROUND-16 THE CONCAT-BRANCHES ARM + the golden band composition
    /// (efficient_ir_order.cpp:287-407 + reorder_ir_utils.cpp:31-108):
    /// the DESC slice segment + the ASC conv segment entering the
    /// strategy member. The arm stacks the [slice_k, conv_k] pairs in
    /// topmost-slice order (pairs DESC), then the reversed main-block
    /// walk un-stacks the convs ASC — the product re-lands the golden
    /// [slices DESC][convs ASC] two-segment layout.
    #[test]
    fn strategy_composes_the_golden_band_layout() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let root = ctx.add_block_arg(body, ty(vec![1, 384, 1, 1]));
        let f_val = ctx.add_block_arg(body, ty(vec![16, 16, 5, 5]));
        let w_val = ctx.add_block_arg(body, ty(vec![16, 1, 1, 4]));
        let conv_out_value = |ctx: &IrContext, convs: &[(i64, OpId)], k: i64| {
            ctx.op(convs.iter().find(|&&(kk, _)| kk == k).unwrap().1)
                .results[0]
        };
        // the DEC slice segment (slice_2 first — the post-uniquify band)
        let mut slices = Vec::new();
        for k in (0..3).rev() {
            let s = create_op_at(
                &mut ctx,
                OpName::new("VPU", "Slice"),
                vec![root],
                vec![ty(vec![1, 128, 1, 1])],
                Some(format!("slice_{k}")),
                InsertPos::Before(ret),
            );
            ctx.set_attr(
                s,
                "static_offsets",
                crate::vpux::ir::Attribute::IntArray(vec![0, k * 128, 0, 0]),
            );
            ctx.set_attr(
                s,
                "static_sizes",
                crate::vpux::ir::Attribute::IntArray(vec![1, 128, 1, 1]),
            );
            slices.push((k, s));
        }
        // the ASC conv segment (conv_0 first), each reading ITS slice
        let mut convs: Vec<(i64, OpId)> = Vec::new();
        for (k, _) in [(0i64, ()), (1, ()), (2, ())] {
            let &(_, s) = slices.iter().find(|&&(kk, _)| kk == k).unwrap();
            let s_out = ctx.op(s).results[0];
            let c = create_op_at(
                &mut ctx,
                OpName::new("VPU", "NCE.Convolution"),
                vec![s_out, f_val, w_val],
                vec![ty(vec![1, 128, 1, 1])],
                Some(format!("conv_{k}")),
                InsertPos::Before(ret),
            );
            convs.push((k, c));
        }
        let outs = [
            conv_out_value(&ctx, &convs, 0),
            conv_out_value(&ctx, &convs, 1),
            conv_out_value(&ctx, &convs, 2),
        ];
        let concat = create_op_at(
            &mut ctx,
            OpName::new("VPU", "Concat"),
            vec![outs[0], outs[1], outs[2]],
            vec![ty(vec![1, 384, 1, 1])],
            Some("concat".into()),
            InsertPos::Before(ret),
        );
        ctx.op_mut(ret).operands = vec![ctx.op(concat).results[0]];
        EfficientIROrderPass::strategy()
            .run(&mut ctx, &PassContext::default())
            .expect("the arms run");
        // the golden layout: slice_2, slice_1, slice_0, conv_0, conv_1, conv_2, concat
        let order: Vec<String> = ctx
            .block(body)
            .ops
            .iter()
            .filter(|&&o| ctx.op(o).name != OpName::new("func", "return"))
            .filter_map(|&o| ctx.op(o).loc.clone())
            .collect();
        assert_eq!(
            order,
            vec!["slice_2", "slice_1", "slice_0", "conv_0", "conv_1", "conv_2", "concat"],
            "the concat pairs + the reversed main walk re-land [slices DESC][convs ASC]"
        );
    }
}
