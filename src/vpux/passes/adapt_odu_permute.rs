//! IE.adapt-odu-permute — dialect/IE/transforms/passes/
//! adapt_odu_permute.cpp 1:1 (NPU40XX/dialect/IE/transforms/pipelines.
//! cpp:121-140 — buildFinalTransformationPipeline's FIRST member, right
//! before ConvertIEToVPUNCE).
//!
//! THE ODU-THROUGHPUT ADAPTOR (the pass's own td doc, passes.td:5275-
//! 5303): the DPU's ODU reads a different element count per clock
//! depending on the output layout — NHWC/NWHC 32-64, NWCH/NCWH 16,
//! NHCW/NCHW 4 — so an op whose output carries a size-1 dim can be
//! re-stamped to a "better" order (the 1-dim hoisted outward) with a
//! PermuteCast restoring the original order for the consumers:
//!
//!```text
//!     Input [NHWC] -> IE.MaxPool [NCHW]
//! becomes
//!     Input [NHWC] -> IE.MaxPool [NWCH] -> IE.PermuteCast [NCHW]
//!```
//!
//! THE LFM FIRING SURFACE (round 37): the 20 conv-state MaxPools
//! (`conv/aten::cat/Concat.reorder_output.reorder_out.to_maxpool`, 2
//! per conv layer × 10) — input NHWC [1,2048,3,1], output NCHW with
//! W=1: returnBestDimOrder moves W to memory position 1 → NWCH, the
//! byte-equivalent order (N=1, W=1 — the physical layout is unchanged,
//! only the stamped order differs) that lands in the DPU record's
//! odu_cfg configurePermuteMode bits (ours NCHW=5 vs the golden NWCH=2
//! — the round-36 residue class (a)). The SDPA MaxPools decline at the
//! 1-dims gate ([1,64,8,1152] has none), the AvgPools/Adds/convs at
//! inOrder == outOrder.
//!
//! THE INTERFACE SET (NPU40XX/interfaces_registry.cpp:45-46 reuses the
//! arch37xx table, NPU37XX/dialect/VPU/IR/layer_permute_ie.cpp:45-54):
//! Convolution, GroupConvolution, TransposedConvolution, MaxPool,
//! AvgPool, Add, Interpolate — every op that carries an ODU.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder, ElemType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::mem_permute_processing::{
    infer_new_type_with_mem_perm, try_to_find_permutation_for_permute_cast,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The LayerWithPermuteInterface op table
/// (NPU37XX/dialect/VPU/IR/layer_permute_ie.cpp:45-54 — the 40XX
/// registry reuses it).
const LAYER_WITH_PERMUTE_OPS: &[&str] = &[
    "Convolution",
    "GroupConvolution",
    "TransposedConvolution",
    "MaxPool",
    "AvgPool",
    "Add",
    "Interpolate",
];

/// reshape_utils.cpp:317-366 `returnBestDimOrder` — the ODU-benefit
/// order move: the (single) non-batch 1-dim is hoisted out of the
/// innermost positions (C → pushed last; W → memory position 1; H →
/// position 1 or last), keeping the initial order when the move cannot
/// improve the ODU read width (rank ≠ 4, multiple 1-dims → NHWC, C
/// innermost, N not outermost, the NCWH/NHWC W-at-[2] form, the 32-bit
/// non-W-innermost form).
fn return_best_dim_order(
    initial_dim_order: &DimsOrder,
    non_batch_one_dims: &[Dim],
    is_32bit: bool,
) -> DimsOrder {
    // :319-322 — no 1-dims (or N itself is 1) → keep
    if non_batch_one_dims.is_empty() || non_batch_one_dims.contains(&Dim(0)) {
        return *initial_dim_order;
    }
    let mut input_code_order = initial_dim_order.to_permutation();
    // :324-326 — rank 4 only
    if input_code_order.len() != 4 {
        return *initial_dim_order;
    }
    // :328-329 — two or more 1-dims: NHWC is the best reachable
    if non_batch_one_dims.len() > 1 {
        return DimsOrder::NHWC;
    }
    // :331-333 — C innermost: moving it cannot help
    if input_code_order[3] == Dim(1) {
        return *initial_dim_order;
    }
    // :335-337 — N must stay outermost
    if input_code_order[0] != Dim(0) {
        return *initial_dim_order;
    }
    // :339-341 — 32-bit elements need W innermost to benefit
    if is_32bit && input_code_order[3] != Dim(3) {
        return *initial_dim_order;
    }
    let one_dim = non_batch_one_dims[0];
    // :350-353 — NCWH/NHWC already carry W at position 2: keep (the
    // move to NWCH/NWHC does not improve the ODU read)
    if one_dim == Dim(3) && input_code_order[2] == one_dim {
        return *initial_dim_order;
    }
    let pos = input_code_order
        .iter()
        .position(|&d| d == one_dim)
        .expect("one-dim in the permutation");
    input_code_order.remove(pos);
    // :355-365 — the hoist: C → last, W → position 1, H → position 1
    // (or last when W sits at the post-erase [2])
    if one_dim == Dim(1) {
        input_code_order.push(one_dim);
    } else if one_dim == Dim(3) {
        input_code_order.insert(1, one_dim);
    } else if input_code_order[2] == Dim(3) {
        input_code_order.push(one_dim);
    } else {
        input_code_order.insert(1, one_dim);
    }
    DimsOrder::from_permutation(&input_code_order).unwrap_or(*initial_dim_order)
}

/// IE::tryToFindPermuteCastOp (dialect/IE/utils/permute_utils.cpp:15-31)
/// — tryToFindPermutationForPermuteCast + the PermuteCast creation; the
/// result type is inferred through the mem perm (the same
/// inferNewTypeWithMemPerm the mem-permute conversion uses).
fn try_to_find_permute_cast_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: String,
    input: crate::vpux::ir::ValueId,
    out_order: &DimsOrder,
    out_shape: &[i64],
) -> Option<OpId> {
    let in_ty = rw.ctx.value(input).ty.clone();
    let mem_perm = try_to_find_permutation_for_permute_cast(&in_ty, out_order, out_shape)?;
    let ty = infer_new_type_with_mem_perm(&in_ty, &mem_perm, out_order);
    let o = rw.create_before(anchor, ie::PERMUTE_CAST(), vec![input], vec![ty]);
    rw.ctx.op_mut(o).loc = Some(loc);
    rw.ctx.set_attr(
        o,
        "dst_order",
        Attribute::Opaque(ie::order_attr_str(out_order)),
    );
    rw.ctx.set_attr(
        o,
        "mem_perm",
        Attribute::Opaque(ie::order_attr_str(&mem_perm)),
    );
    Some(o)
}

/// adapt_odu_permute.cpp:52-233 `AdaptODUPermuteRewriter` — the
/// OpInterfaceRewritePattern<IE::LayerWithPermuteInterface> (the
/// interface dispatch becomes the name filter here).
struct AdaptODUPermuteRewriter;

impl RewritePattern for AdaptODUPermuteRewriter {
    fn name(&self) -> &'static str {
        "AdaptODUPermuteRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adapt_odu_permute.cpp:52-233"
    }
    fn root_op(&self) -> Option<OpName> {
        // the interface pattern — the LAYER_WITH_PERMUTE_OPS filter is
        // the dispatch (root_op None = every op gets tried)
        None
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let op_name = rw.ctx.op(op).name.clone();
        if op_name.dialect != "IE" || !LAYER_WITH_PERMUTE_OPS.contains(&op_name.op.as_str()) {
            return Ok(false);
        }

        let od = rw.ctx.op(op);
        if od.operands.is_empty() || od.results.is_empty() {
            return Ok(false);
        }
        let input = od.operands[0];
        let output = od.results[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let out_ty = rw.ctx.value(output).ty.clone();
        let in_order = in_ty.order;
        let out_order = out_ty.order;
        // :67-70 — no ODU permutation to adapt
        if in_order == out_order {
            return Ok(false);
        }
        // :72-85 getOneDimsNonBatch — the non-batch 1-dims of the
        // OUTPUT logical shape
        let out_shape = out_ty.shape.raw().to_vec();
        let one_dims: Vec<Dim> = (1..out_shape.len())
            .filter(|&i| out_shape[i] == 1)
            .map(|i| Dim(i as i64))
            .collect();
        if one_dims.is_empty() {
            return Ok(false);
        }
        // :90 — 32-bit elements (f32 / 32-bit integers)
        let is_32bit = matches!(
            in_ty.elem_type,
            ElemType::F32 | ElemType::I32 | ElemType::U32
        );
        // :92 — the ODU-benefit order
        let new_dim_order = return_best_dim_order(&out_order, &one_dims, is_32bit);
        if new_dim_order == out_order {
            return Ok(false);
        }
        // :98-100 — the innermost memory dim of the new order, and the
        // input-permute gate: only when the input's H is the new
        // innermost AND is 1 (the H/W swap arm), never on Add /
        // Convolution
        let last_dim = *new_dim_order.to_permutation().last().unwrap();
        let in_shape = in_ty.shape.raw().to_vec();
        let need_permute_cast_on_input = in_shape.get(last_dim.0 as usize) == Some(&1)
            && last_dim == Dim(2)
            && op_name.op != "Add"
            && op_name.op != "Convolution";

        // THE NEED-PERMUTE-CAST-ON-INPUT ARM (:103-168 — the per-input
        // H/W-swap ShapeCast chain + the strides/kernel/pads/dilations
        // X/Y re-stamps + the transposed-conv output_shape const) is
        // the recorded scoped gap: it needs a shape-1 H on the input of
        // an op whose new order ends in H — PROVEN UNREACHABLE on
        // every gated graph (the compiler-followups round's probe
        // census, ZEOLITE_DEBUG_ODU over the LFM/qwen/DS walks: ZERO
        // arm-reached firings; the corpus chains never run this member
        // — their pinned stage lists end at convert-mem-permute-to-op).
        // The structural why: the arm needs the ODU-benefit move to
        // hoist the output's single 1-dim to an order ENDING in H
        // (the W==1 NCHW->NWCH move, or the H-hoist's push-last arm)
        // AND the input's LOGICAL H to be 1 — the LFM's 20 firing
        // maxpools carry input H=3 ([1,2048,3,1], the W==1 class, so
        // the new order NWCH does end in H but in_shape[H]=3 declines
        // the arm); every other gated op declines at the earlier
        // in==out / 1-dims / best-order gates. The loud decline keeps
        // the reachability OBSERVABLE for any future graph that does
        // reach it.
        if need_permute_cast_on_input {
            if std::env::var("ZEOLITE_DEBUG_ODU").is_ok() {
                eprintln!(
                    "adapt-odu-permute: the input-permute arm reached at '{:?}' \
                     (the recorded scoped gap — the H/W-swap chain)",
                    rw.ctx.op(op).loc
                );
            }
            return Ok(false);
        }
        // :170-171 — the clone with the adapted output order
        let mut new_ty = out_ty.clone();
        new_ty.order = new_dim_order;
        let operands = rw.ctx.op(op).operands.clone();
        let new_op = rw.create_before(op, op_name.clone(), operands, vec![new_ty]);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_op, &k, v);
        }
        // extendOpLoc(newOp, "adapt_odu_permute")
        let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new_op).loc = Some(format!("{base_loc}.adapt_odu_permute"));
        // :219-224 — the output PermuteCast restoring the op's own
        // order for the consumers (takeOpLoc(origOp, "permute_out"))
        let out_pc = try_to_find_permute_cast_op(
            rw,
            op,
            format!("{base_loc}.permute_out"),
            rw.ctx.op(new_op).results[0],
            &out_order,
            &out_shape,
        );
        let Some(out_pc) = out_pc else {
            // :225-228 — cancelOpModification: erase the clone, decline
            rw.erase_op(new_op);
            return Ok(false);
        };
        let pc_result = rw.ctx.op(out_pc).results[0];
        rw.replace_op(op, &[pc_result]);
        Ok(true)
    }
}

/// adapt_odu_permute.cpp:236-260 `AdaptODUPermutePass` — one pattern,
/// applyPatternsGreedily.
pub struct AdaptODUPermutePass;

impl Pass for AdaptODUPermutePass {
    fn name(&self) -> &'static str {
        "IE.adapt-odu-permute"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adapt_odu_permute.cpp:236-260"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in crate::vpux::passes::ie::func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(AdaptODUPermuteRewriter));
            crate::vpux::passes::drivers::apply_patterns_greedily(module, body, set, 10).map_err(
                |e| PassError {
                    pass: self.name(),
                    message: e,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{MemoryKind, NdType, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder, ValueId};
    use crate::vpux::passes::{Pass, PassContext};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn block_arg(ctx: &mut IrContext, body: BlockId, ty: NdType) -> ValueId {
        ctx.add_block_arg(body, ty)
    }

    fn ie_op_count(ctx: &IrContext, body: BlockId) -> usize {
        ctx.walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "IE")
            .count()
    }

    /// The LFM firing form (the conv-state maxpool class): NHWC input,
    /// NCHW output with W==1 → NWCH + the restoring PermuteCast — the
    /// byte-equivalent order pair (N=1, W=1) whose stamp lands in the
    /// DPU record's odu_cfg configurePermuteMode bits.
    #[test]
    fn the_lfm_conv_state_maxpool_form_adapts_to_nwch() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let input = block_arg(&mut ctx, body, f16(vec![1, 2048, 3, 1], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let pool = b.create(
                OpName::new("IE", "MaxPool"),
                vec![input],
                vec![f16(vec![1, 2048, 3, 1], DimsOrder::NCHW)],
                body,
            );
            for (k, v) in [
                ("kernel_size", Attribute::IntArray(vec![1, 1])),
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
            ] {
                b.ctx().set_attr(pool, k, v);
            }
            b.ctx().op_mut(pool).loc =
                Some("conv/aten::cat/Concat.reorder_output.reorder_out.to_maxpool".into());
            let sv = b.ctx().op(pool).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }

        AdaptODUPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the pass products: MaxPool(NWCH) -> PermuteCast(NCHW)
        let ops: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| {
                let n = &ctx.op(o).name;
                n.dialect == "IE" && (n.op == "MaxPool" || n.op == "PermuteCast")
            })
            .collect();
        assert_eq!(ops.len(), 2, "the maxpool + the out PermuteCast");
        let (pool, pc_op) = if ctx.op(ops[0]).name.op == "MaxPool" {
            (ops[0], ops[1])
        } else {
            (ops[1], ops[0])
        };
        assert_eq!(
            ctx.value(ctx.op(pool).results[0]).ty.order,
            DimsOrder::NWCH,
            "the adapted output order"
        );
        assert_eq!(
            ctx.op(pool).loc.as_deref(),
            Some("conv/aten::cat/Concat.reorder_output.reorder_out.to_maxpool.adapt_odu_permute")
        );
        // the attrs ride the clone
        assert_eq!(
            ctx.get_attr(pool, "kernel_size")
                .and_then(|a| a.as_int_array()),
            Some(&[1, 1][..])
        );
        assert_eq!(
            ctx.value(ctx.op(pc_op).results[0]).ty.order,
            DimsOrder::NCHW,
            "the restored consumer order"
        );
        assert_eq!(
            ctx.op(pc_op).loc.as_deref(),
            Some("conv/aten::cat/Concat.reorder_output.reorder_out.to_maxpool.permute_out")
        );
        // the NWCH/NCHW pair describes the same physical layout
        // (N=1, W=1): the PC's mem perm is the form the reference's own
        // ie-exit dump carries (mem_perm NHWC)
        assert_eq!(
            ctx.get_attr(pc_op, "mem_perm"),
            Some(&Attribute::Opaque("NHWC".into()))
        );
    }

    /// The fixpoint: the adapted NWCH form declines on re-application
    /// (returnBestDimOrder(NWCH, [W]) == NWCH).
    #[test]
    fn the_adapted_form_is_the_fixpoint() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let input = block_arg(&mut ctx, body, f16(vec![1, 2048, 3, 1], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let pool = b.create(
                OpName::new("IE", "MaxPool"),
                vec![input],
                vec![f16(vec![1, 2048, 3, 1], DimsOrder::NWCH)],
                body,
            );
            b.ctx()
                .set_attr(pool, "kernel_size", Attribute::IntArray(vec![1, 1]));
            let sv = b.ctx().op(pool).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }

        AdaptODUPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ie_op_count(&ctx, body), 1, "no rewrite on the adapted form");
    }

    /// The 1-dims gate: no non-batch 1-dim → decline (the SDPA
    /// maxpool class [1,64,8,1152], NHWC -> NHCW).
    #[test]
    fn ops_without_one_dims_decline() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let input = block_arg(&mut ctx, body, f16(vec![1, 64, 8, 1152], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let pool = b.create(
                OpName::new("IE", "MaxPool"),
                vec![input],
                vec![f16(vec![1, 64, 8, 1152], DimsOrder::NHCW)],
                body,
            );
            b.ctx()
                .set_attr(pool, "kernel_size", Attribute::IntArray(vec![1, 1]));
            let sv = b.ctx().op(pool).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }

        AdaptODUPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ie_op_count(&ctx, body), 1);
    }

    /// The in==out gate (the AvgPool class).
    #[test]
    fn same_order_ops_decline() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let input = block_arg(&mut ctx, body, f16(vec![1, 16, 1, 384], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let pool = b.create(
                OpName::new("IE", "AvgPool"),
                vec![input],
                vec![f16(vec![1, 16, 1, 384], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(pool, "kernel", Attribute::IntArray(vec![8, 1]));
            let sv = b.ctx().op(pool).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }

        AdaptODUPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ie_op_count(&ctx, body), 1);
    }

    /// The mnist pool2 class — NCHW output, no 1-dims → decline (the
    /// corpus byte gate's own form).
    #[test]
    fn the_mnist_pool2_class_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let input = block_arg(&mut ctx, body, f16(vec![1, 16, 4, 4], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let pool = b.create(
                OpName::new("IE", "MaxPool"),
                vec![input],
                vec![f16(vec![1, 16, 4, 4], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(pool, "kernel_size", Attribute::IntArray(vec![2, 2]));
            let sv = b.ctx().op(pool).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }

        AdaptODUPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ie_op_count(&ctx, body), 1);
    }

    /// The two-1-dims form returns NHWC (the [1,1,128,1] class: NHCW
    /// output with C and W both 1 → NHWC).
    #[test]
    fn two_one_dims_adapt_to_nhwc() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let input = block_arg(&mut ctx, body, f16(vec![1, 1, 128, 1], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let pool = b.create(
                OpName::new("IE", "MaxPool"),
                vec![input],
                vec![f16(vec![1, 1, 128, 1], DimsOrder::NHCW)],
                body,
            );
            b.ctx()
                .set_attr(pool, "kernel_size", Attribute::IntArray(vec![1, 1]));
            let sv = b.ctx().op(pool).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }

        AdaptODUPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| {
                let n = &ctx.op(o).name;
                n.dialect == "IE" && (n.op == "MaxPool" || n.op == "PermuteCast")
            })
            .collect();
        assert_eq!(ops.len(), 2, "the two-1-dims form adapts (NHWC)");
        let pool = ops
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "MaxPool")
            .unwrap();
        assert_eq!(ctx.value(ctx.op(pool).results[0]).ty.order, DimsOrder::NHWC);
    }

    /// Non-interface ops never match (the dispatch filter).
    #[test]
    fn non_layer_ops_never_match() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let input = block_arg(&mut ctx, body, f16(vec![1, 2048, 3, 1], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let sm = b.create(
                OpName::new("IE", "SoftMax"),
                vec![input],
                vec![f16(vec![1, 2048, 3, 1], DimsOrder::NCHW)],
                body,
            );
            let sv = b.ctx().op(sm).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }

        AdaptODUPermutePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the softmax untouched
        assert_eq!(ie_op_count(&ctx, body), 1);
    }

    /// returnBestDimOrder's own table — the keep-gates and the moves.
    #[test]
    fn return_best_dim_order_gates() {
        let nchw = DimsOrder::NCHW;
        let nhwc = DimsOrder::NHWC;
        let ncwh = DimsOrder::NCWH;
        let nwch = DimsOrder::NWCH;
        // multiple 1-dims → NHWC
        assert_eq!(return_best_dim_order(&nchw, &[Dim(1), Dim(3)], false), nhwc);
        // the C-innermost keep
        assert_eq!(return_best_dim_order(&nhwc, &[Dim(1)], false), nhwc);
        // N not outermost → keep
        let cnhw = DimsOrder::from_permutation(&[Dim(1), Dim(0), Dim(2), Dim(3)]).unwrap();
        assert_eq!(return_best_dim_order(&cnhw, &[Dim(2)], false), cnhw);
        // the W-at-[2] keep (NCWH/NHWC)
        assert_eq!(return_best_dim_order(&ncwh, &[Dim(3)], false), ncwh);
        assert_eq!(return_best_dim_order(&nhwc, &[Dim(3)], false), nhwc);
        // 32-bit + W not innermost → keep (NCHW has W innermost — it
        // still adapts; NCWH ends in H → the 32-bit keep)
        assert_eq!(return_best_dim_order(&ncwh, &[Dim(3)], true), ncwh);
        // the LFM firing move: NCHW + [W] → NWCH
        assert_eq!(return_best_dim_order(&nchw, &[Dim(3)], false), nwch);
        // H as the 1-dim: NCHW + [H] → NCWH (the erase + push_back arm)
        assert_eq!(return_best_dim_order(&nchw, &[Dim(2)], false), ncwh);
        // C as the 1-dim: NWCH + [C] → NWHC (push_back C appends it last)
        let nwhc = DimsOrder::NWHC;
        assert_eq!(return_best_dim_order(&nwch, &[Dim(1)], false), nwhc);
    }
}
