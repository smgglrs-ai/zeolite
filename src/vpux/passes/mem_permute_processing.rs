//! The MemPermuteProcessing pipeline 1:1 (the trace's members 291-295,
//! the round-5 head items):
//!
//!   291 MemPermuteProcessingPipelineRewriterExecutor
//!      (passes/mem_permute_processing_pipeline_rewriter_executor.cpp:59-74
//!      + factories/mem_permute_processing_pipeline_strategy_getter.cpp:12-27)
//!   292 ConvertMemPermuteToOpPass
//!      (passes/convert_mem_permute_to_op.cpp:562-589)
//!   293 Canonicalizer + 294 CSE + 295 UniquifySimilarOps (295 and the
//!      whole 296-320 tail are dump-proven no-ops on zdec2 — the
//!      IE_NPU_IR_PRINT_TO_FILE_TREE per-pass pair at
//!      docs/data/zdec2-MemPermuteProcessing-*: every member from 296
//!      to ConvertIEToVPUNCE carries an identical IR)
//!
//! THE EXECUTOR (291): `RewriterExecutorInterface::executeRewriters`
//! (dynamic_rewriter/dynamic_rewriter_factory.cpp:199-229) with no
//! `rewriterName` option set defaults to "all" (:235-242) — ALL
//! rewriters the strategy registers go into ONE RewritePatternSet and
//! ONE `applyPatternsGreedily`. The strategy registers 8 families
//! (benefit levels 0..9): SwapMemPermuteAndExpand(0),
//! PropagateMemPermuteBeforeOp(1), OptimizeConcatWithConv(2),
//! AdjustConvolutionShape(3 — enableAdjustConvShapePass defaults TRUE
//! on DefaultHW, passes.hpp:502-504), SwapOperations(5),
//! InsertIdentityPoolBeforeOp(8), OptimizeInnermostConcat(9),
//! FuseMemPermute(9).
//!
//! THE ZDEC2 FIRING SET (the live pair
//! docs/data/zdec2-MemPermuteProcessing-{BEFORE,AFTER}.ir — MP 6->4,
//! AR 47->43, SC 9->11, only the 2 pv chains touched; the created ops'
//! loc fingerprints pin the rewriters): per pv chain,
//!
//!   1. FuseMemPermuteThroughViewOps (rewriters/fuse-mem-permute.cpp:211-424):
//!      the tail MemPermute (Transpose_32-class, mem_perm (0,2,1,3))
//!      separated from the pv 1x1 conv by 3 pure view ops (AR, PC, AR)
//!      that preserve the innermost memory dim — the conv input gets
//!      the H/W rebalance ShapeCast at the "in_reshape" loc
//!      ((1,16,4,4)->(1,16,2,8)), the conv is cloned at the new output
//!      shape (1,64,2,8), and a new MemPermute follows it;
//!   2. MemPermuteRewriter (fuse-mem-permute.cpp:52-153): the new MP
//!      directly after the conv is fused into the conv's ODU — the conv
//!      output order is retyped IN PLACE to (0,3,2,1) (the conv's loc
//!      unchanged in the dump) and the MP is replaced by the identity
//!      PermuteCast (the dump's Transpose_32 PC {dst id, mem_perm id}).
//!
//! Everything else the strategy registers is a dump-proven no-op on the
//! corpus at this position (the recorded scoped gaps below).
//!
//! CONVERTMEMPERMUTETOOP (292, convert_mem_permute_to_op.cpp): two
//! greedy waves — the PermuteQuantize-first wave (:567-572, corpus PQ 0
//! = no-op) then the pool-conversion wave (:579-588) with benefits
//! WithPermuteCast(0) > WithShapeCast(1) > WithExpand(2) >
//! ToMaxPool(3). The zdec2 firing cascade on the 2 pv filter MPs
//! (mem_perm (3,1,2,0), (64,8,1,1)#(1,2,3,0)->(64,8,1,1)#(0,2,3,1)),
//! verified op-by-op against the member-292 AFTER dump:
//!
//!   1. ConvertMemPermuteWithPermuteCast (:183-241): the direct pool
//!      check fails (mem_perm moves DimN), so the MP is wrapped —
//!      PC{dst (1,2,3,0), mem_perm (1,0,2,3)} -> MP{(0,3,2,1)} ->
//!      PC{mem_perm (1,0,2,3)} — the new MP IS pool-legal;
//!   2. ConvertMemPermuteToMaxPool (:69-152): the inPermuteCast to
//!      NHWC (the identity-mem_perm PC), the identity MaxPool (kernel
//!      1x1, FLOOR) at the NWHC target order, the outPermuteCast, and
//!      the createOrFold ShapeCast (same shape — never materializes).
//!
//! = MP 4->2, PC +8, MaxPool +2; the member-293 canonicalizer then
//! fuses the two PC pairs (PC 41->37) — the exit form MP 2 / PC 37 /
//! MaxPool 2.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::canonicalizer::{
    infer_affine_reshape_output_layout, is_trivial_permute, FuseMemPermuteAndPermuteQuantize,
    FuseMemPermutes, FusePermCastAndMemPerm, MemPermuteConvertToPermuteCast,
};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::propagate_mem_permute_before_op::{
    OptimizeMemPermute, PropagatePermuteQuantize,
};
use crate::vpux::passes::propagate_mem_permute_through_softmax::{
    apply_perm_mem_shape, apply_permutation, create_mem_permute, mem_permute_dst_order,
    mem_permute_mem_perm, parse_order_attr,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The recorded scoped gaps — the strategy's registered families whose
/// forms do not exist on the corpus at member 291 (the live BEFORE dump
/// is the instrument: the only MP-adjacent forms are the 2 qk MPs over
/// RoPE, the 2 pv tail MP chains the two translated rewriters take, and
/// the 2 pv filter MP-over-const chains ConvertMemPermuteToOp takes).
pub const MEM_PERMUTE_PROCESSING_GAPS: &[&str] = &[
    "SwapMemPermuteAndExpand (rewriters/swap_mem_permute_and_expand.cpp:117 l — no Expand->MemPermute forms at member 291)",
    "OptimizeConcatWithConv (rewriters/optimize_concat_with_conv.cpp:516 l — the 2 corpus Concats are channel-axis filters feeding convs, not the H-axis/2-input forms)",
    "AdjustConvolutionShape (rewriters/adjust_convolution_shape.cpp:656 l — every corpus conv is 1x1 with IC/OC already 16-aligned; getAdjustConvShapeParameters declines at adjust_layouts_utils.cpp:213-217; the standalone member-272 pass is the same dump-proven no-op)",
    "SwapOperations (rewriters/swap_operations.cpp:1326 l — no bias-swap/activation-swap forms: the corpus Adds take non-const activations, no Clamp/Gelu/Tanh/LeakyRelu exist at this position; the standalone member-289 pass is dump-proven identical-in/out)",
    "InsertIdentityPoolBeforeOp (rewriters/insert_identity_pool_before_op.cpp:173 l — no DDR-source forms)",
    "OptimizeInnermostConcat (rewriters/optimize_innermost_concat.cpp:197 l — the 2 corpus Concats have a non-const input)",
    "FusePermuteQuantizeThroughViewOps (rewriters/fuse-mem-permute.cpp:498-681 — PQ 0 at member 291)",
];

pub const CONVERT_MEM_PERMUTE_TO_OP_GAPS: &[&str] = &[
    "ConvertMemPermuteWithShapeCast (:272-325) and ConvertMemPermuteWithExpand (:361-436) rewrite bodies — both decline on the corpus at their leading already-legal/per-axis gates after WithPermuteCast wraps the 2 pv MPs (the dump-proven route); their deep arms (the PermuteDMA benefit check :306-311, the NCWH/NWCH expand heuristics :383-405) are unreached",
];

// ---------------------------------------------------------------------------
// utils/permute_utils.cpp shared helpers
// ---------------------------------------------------------------------------

/// :156-163 `moveD0ToTheFront` — CNHW -> NCHW-class normalization.
fn move_d0_to_the_front(order: &DimsOrder) -> DimsOrder {
    let mut perm = vec![Dim(0)];
    for d in order.to_permutation() {
        if d != Dim(0) {
            perm.push(d);
        }
    }
    DimsOrder::from_permutation(&perm).expect("moveD0ToTheFront")
}

/// :133-143 `getPermutationFromOrders(inOrder, outOrder)` — the memory
/// permutation that takes `in_order` layouts to `out_order`.
fn get_permutation_from_orders(in_order: &DimsOrder, out_order: &DimsOrder) -> DimsOrder {
    let in_perm = in_order.to_permutation();
    let out_perm = out_order.to_permutation();
    let mut mem_perm = vec![Dim(0); in_perm.len()];
    for (i, p) in out_perm.iter().enumerate() {
        mem_perm[i] = Dim(in_order.dim_pos(*p).unwrap() as i64);
    }
    DimsOrder::from_permutation(&mem_perm).expect("getPermutationFromOrders")
}

/// VPU::isSupportedPermutation
/// (dialect/VPU/interfaces/common_utils/layer_permute_ie.cpp:29-100) —
/// the NPU40XX ODU gate behind IE::ConvolutionOp's
/// LayerWithPermuteInterface (the 37XX external model the 40XX
/// interfaces_registry.cpp:46 registers): the corpus-relevant gates —
/// the HW compilation mode, the NCE-support of the layer, the >= 8-bit
/// element, the six N-major ODU orders, the moveD0ToTheFront trivial
/// fallback and the unit batch.
pub fn vpu_is_supported_permutation(ctx: &IrContext, nce_op: OpId, permute_op: OpId) -> bool {
    // :31-33 — ReferenceSW mode declines (the compilation is DefaultHW)
    // :36-38 — NCEInvariant::isSupported(nceOp): the corpus NCE layers
    // at this position are the 1x1 f16 Convolutions
    if !matches!(
        ctx.op(nce_op).name.op.as_str(),
        // MaxPool8: the substrate frontend's name for the IE.MaxPool
        // pool (the OV opset-v8 layer)
        "Convolution" | "GroupConvolution" | "MaxPool" | "MaxPool8" | "AvgPool" | "Add"
    ) {
        return false;
    }
    // :46-49 — sub-byte elements decline (corpus is f16)
    let elem_bits = ctx
        .value(ctx.op(permute_op).results[0])
        .ty
        .elem_type
        .bit_width();
    if elem_bits < 8 {
        return false;
    }
    // :57-63 — the six N-major ODU orders
    let supported = [
        DimsOrder::NCHW,
        DimsOrder::NCWH,
        DimsOrder::NHCW,
        DimsOrder::NHWC,
        DimsOrder::NWCH,
        DimsOrder::NWHC,
    ];
    // getTargetOrder (:13-19): applyPermutation(inOrder, memPerm)
    let input = ctx.op(permute_op).operands[0];
    let in_order = ctx.value(input).ty.order;
    let Some(mem_perm) = mem_permute_mem_perm(ctx, permute_op) else {
        return false;
    };
    let target_order = apply_permutation(&in_order, &mem_perm);
    let adjust_order = move_d0_to_the_front(&target_order);
    if adjust_order != target_order {
        // :75-80 — the moved-dim form must be a trivial permute
        let in_shape = ctx.value(input).ty.shape.raw();
        let in_mem: Vec<i64> = ctx.value(input).ty.mem_shape().to_vec();
        let affine = get_permutation_from_orders(&adjust_order, &target_order);
        let perm: Vec<i64> = (0..affine.num_dims())
            .map(|i| affine.dim_at(i).unwrap().0)
            .collect();
        let _ = in_shape;
        if !is_trivial_permute(&in_mem, &perm) {
            return false;
        }
    }
    if !supported.contains(&adjust_order) {
        return false;
    }
    // :91-95 — SUPPORTED_BATCH_SIZE == 1 (nce_invariant.hpp:31)
    let out_shape = ctx.value(ctx.op(nce_op).results[0]).ty.shape.raw();
    out_shape.first() == Some(&1)
}

/// IE::getFusableLayerWithPermuteInterface (IE utils/permute_utils.cpp:30-40)
/// — the MP's input op when it is one of the LayerWithPermute-attached
/// classes (convolution.cpp attach list,
/// NPU37XX/dialect/VPU/IR/layer_permute_ie.cpp:45-56 — the registration
/// the NPU40XX registry reuses).
fn get_fusable_layer_with_permute(ctx: &IrContext, mp: OpId) -> Option<OpId> {
    let input = ctx.op(mp).operands[0];
    let input_op = ctx.defining_op(input)?;
    if matches!(
        ctx.op(input_op).name.op.as_str(),
        "Convolution"
            | "GroupConvolution"
            | "TransposedConvolution"
            // the substrate frontend's name for the IE.MaxPool pool
            // (the OV opset-v8 layer; the reference prints it MaxPool)
            | "MaxPool"
            | "MaxPool8"
            | "AvgPool"
            | "Add"
            | "Interpolate"
    ) {
        Some(input_op)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// MemPermuteRewriter (fuse-mem-permute.cpp:52-153)
// ---------------------------------------------------------------------------

/// :52-153 — a MemPermute DIRECTLY after an NCE layer is fused into the
/// layer's ODU: the layer's output order is retyped in place to the
/// target order (d0 moved front) and the MP is replaced by a
/// PermuteCast with the residual (trivial) mem_perm — or, when the
/// target order brings DimN to position 1 and the reassociation
/// validates, by an AffineReshape.
pub struct MemPermuteRewriter;

impl RewritePattern for MemPermuteRewriter {
    fn name(&self) -> &'static str {
        "MemPermuteRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/fuse-mem-permute.cpp:52-153"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let in_mem: Vec<i64> = in_ty.mem_shape().to_vec();
        let mem_perm = mem_permute_mem_perm(rw.ctx, op).ok_or("MemPermuteRewriter: no mem_perm")?;
        let perm_vec: Vec<i64> = (0..mem_perm.num_dims())
            .map(|i| mem_perm.dim_at(i).unwrap().0)
            .collect();
        // :73-75 — an actually-trivial permute is a PermuteCast (the
        // canonicalizer's own pattern owns that; decline here)
        if is_trivial_permute(&in_mem, &perm_vec) {
            return Ok(false);
        }
        // :77-90 — the NCE layer + the ODU gate
        let Some(layer) = get_fusable_layer_with_permute(rw.ctx, op) else {
            return Ok(false);
        };
        if !vpu_is_supported_permutation(rw.ctx, layer, op) {
            return Ok(false);
        }
        if rw.ctx.value(rw.ctx.op(layer).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        // :102-105 — the layer's output retyped IN PLACE
        let target_order = apply_permutation(&in_ty.order, &mem_perm);
        let adjusted_order = move_d0_to_the_front(&target_order);
        let layer_out = rw.ctx.op(layer).results[0];
        ie::change_dims_order(rw.ctx, layer_out, adjusted_order);
        // :108-109 — the residual trivial mem_perm
        let trivial_mem_perm = get_permutation_from_orders(&adjusted_order, &target_order);
        // :111-142 — the AR arm when DimN lands at position 1 and the
        // reassociation validates; else the PermuteCast arm
        let mp_out = rw.ctx.op(op).results[0];
        let out_shape: Vec<i64> = rw.ctx.value(mp_out).ty.shape.raw().to_vec();
        let layer_out_shape: Vec<i64> = rw.ctx.value(layer_out).ty.shape.raw().to_vec();
        let mut new_output = None;
        if target_order.to_permutation()[1] == Dim(0) {
            let layer_out_mem: Vec<i64> = rw.ctx.value(layer_out).ty.mem_shape().to_vec();
            let out_mem: Vec<i64> = rw.ctx.value(mp_out).ty.mem_shape().to_vec();
            if let Some(reassoc) = crate::vpux::passes::canonicalizer::create_reassociation_map(
                &layer_out_mem,
                &out_mem,
            ) {
                if let Some(out_layout) = infer_affine_reshape_output_layout(
                    &rw.ctx.value(layer_out).ty.order.to_permutation(),
                    &reassoc,
                ) {
                    if out_layout == rw.ctx.value(mp_out).ty.order {
                        let ar = rw.create_before(
                            op,
                            OpName::new("IE", "AffineReshape"),
                            vec![layer_out],
                            vec![rw.ctx.value(mp_out).ty.clone()],
                        );
                        rw.ctx.set_attr(
                            ar,
                            "dim_mapping",
                            Attribute::StrArray(
                                reassoc
                                    .iter()
                                    .map(|g| {
                                        g.iter()
                                            .map(|d| d.to_string())
                                            .collect::<Vec<_>>()
                                            .join(",")
                                    })
                                    .collect(),
                            ),
                        );
                        rw.ctx
                            .set_attr(ar, "shape_value", Attribute::IntArray(out_shape));
                        new_output = Some(rw.ctx.op(ar).results[0]);
                    }
                }
            }
        }
        let new_output = match new_output {
            Some(v) => v,
            None => {
                // :140-141 — the PermuteCast arm
                let dst_order =
                    mem_permute_dst_order(rw.ctx, op).ok_or("MemPermuteRewriter: no dst_order")?;
                let pc = rw.create_before(
                    op,
                    ie::PERMUTE_CAST(),
                    vec![layer_out],
                    vec![rw.ctx.value(mp_out).ty.clone()],
                );
                rw.ctx.set_attr(
                    pc,
                    "dst_order",
                    Attribute::Opaque(ie::order_attr_str(&dst_order)),
                );
                rw.ctx.set_attr(
                    pc,
                    "mem_perm",
                    Attribute::Opaque(ie::order_attr_str(&trivial_mem_perm)),
                );
                let _ = layer_out_shape;
                rw.ctx.op(pc).results[0]
            }
        };
        rw.replace_op(op, &[new_output]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// FuseMemPermuteThroughViewOps (fuse-mem-permute.cpp:211-424)
// ---------------------------------------------------------------------------

struct ConvOpResult {
    conv_op: OpId,
    slice_op: Option<OpId>,
    view_ops_count: i64,
}

/// :32-39 `innermostNonTrivialMemDimSize`.
fn innermost_non_trivial_mem_dim_size(ty: &NdType) -> Option<i64> {
    let shape = ty.shape.raw();
    let mem: Vec<i64> = ty.mem_shape().to_vec();
    for pos in (0..mem.len()).rev() {
        if mem[pos] != 1 {
            let d = ty
                .order
                .to_dim(crate::vpux::ir::types::MemDim(pos as i64))
                .unwrap();
            return Some(shape[d.0 as usize]);
        }
    }
    None
}

/// :230-269 `retrieveConvOpThroughViewOps` — walk up through single-use
/// pure view ops (QuantizeCast excluded) that preserve the innermost
/// non-trivial memory dim, until a Convolution (optionally behind a
/// C-axis Slice).
#[allow(unused_assignments)]
fn retrieve_conv_op_through_view_ops(ctx: &IrContext, mp: OpId) -> Option<ConvOpResult> {
    let mut slice_op = None;
    let mut view_ops_cnt = 0i64;
    let mut parent = ctx.defining_op(ctx.op(mp).operands[0]);
    while let Some(p) = parent {
        if ctx.value(ctx.op(p).results[0]).uses.len() != 1 {
            return None;
        }
        if ctx.op(p).name == OpName::new("IE", "Slice") {
            let source = ctx.op(p).operands[0];
            let conv = ctx.defining_op(source)?;
            if ctx.op(conv).name != OpName::new("IE", "Convolution")
                || ctx.value(ctx.op(conv).results[0]).uses.len() != 1
            {
                return None;
            }
            slice_op = Some(p);
            return Some(ConvOpResult {
                conv_op: conv,
                slice_op,
                view_ops_count: view_ops_cnt,
            });
        }
        if ctx.op(p).name == OpName::new("IE", "Convolution") {
            return Some(ConvOpResult {
                conv_op: p,
                slice_op: None,
                view_ops_count: view_ops_cnt,
            });
        }
        if crate::vpux::passes::adjust_convolution_input_shape::is_pure_view_op(&ctx.op(p).name)
            && ctx.op(p).name != OpName::new("IE", "QuantizeCast")
        {
            let size_in = innermost_non_trivial_mem_dim_size(&ctx.value(ctx.op(p).operands[0]).ty);
            let size_out = innermost_non_trivial_mem_dim_size(&ctx.value(ctx.op(p).results[0]).ty);
            match (size_in, size_out) {
                (Some(a), Some(b)) if a == b => {}
                _ => return None,
            }
            parent = ctx.defining_op(ctx.op(p).operands[0]);
            view_ops_cnt += 1;
        } else {
            return None;
        }
    }
    None
}

/// :271-283 `isValidMemPermuteOp`.
fn is_valid_mem_permute_op(ctx: &IrContext, mp: OpId) -> bool {
    let in_mem: Vec<i64> = ctx.value(ctx.op(mp).operands[0]).ty.mem_shape().to_vec();
    let Some(mem_perm) = mem_permute_mem_perm(ctx, mp) else {
        return false;
    };
    let perm: Vec<i64> = (0..mem_perm.num_dims())
        .map(|i| mem_perm.dim_at(i).unwrap().0)
        .collect();
    if is_trivial_permute(&in_mem, &perm) {
        return false;
    }
    in_mem.len() == 4 && in_mem.first() == Some(&1)
}

/// :285-317 `isValidConvOp` — the 1x1/stride-1/no-pad/no-bias NHWC conv.
fn is_valid_conv_op(ctx: &IrContext, conv: OpId) -> bool {
    let od = ctx.op(conv);
    if od.operands.len() > 2 {
        // TODO(upstream): Convolution with Bias — the corpus convs are
        // bias-free at this position
        return false;
    }
    let in_shape = ctx.value(od.operands[0]).ty.shape.raw();
    let f_shape = ctx.value(od.operands[1]).ty.shape.raw();
    if in_shape.len() != 4 || f_shape.len() != 4 {
        return false;
    }
    // :300-302 — 1x1 kernel
    if f_shape[2] != 1 || f_shape[3] != 1 {
        return false;
    }
    // :304-311 — strides 1, pads 0
    for key in ["strides", "pads_begin", "pads_end", "dilations"] {
        if let Some(Attribute::IntArray(v)) = ctx.get_attr(conv, key) {
            let want = if key == "strides" || key == "dilations" {
                1
            } else {
                0
            };
            if v.iter().any(|&x| x != want) {
                return false;
            }
        }
    }
    // :313-316 — the NHWC output order
    ctx.value(od.results[0]).ty.order == DimsOrder::NHWC
}

/// :319-424 — the MP <- viewOps <- conv lift: the conv input H/W is
/// rebalanced so the conv output memory matches the MP input memory,
/// the conv is cloned at the new shape, and the MP is re-anchored right
/// after it (where MemPermuteRewriter then fuses it into the ODU).
pub struct FuseMemPermuteThroughViewOps;

impl RewritePattern for FuseMemPermuteThroughViewOps {
    fn name(&self) -> &'static str {
        "FuseMemPermuteThroughViewOps"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/fuse-mem-permute.cpp:211-424"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        if !is_valid_mem_permute_op(rw.ctx, op) {
            return Ok(false);
        }
        let Some(result) = retrieve_conv_op_through_view_ops(rw.ctx, op) else {
            return Ok(false);
        };
        if result.view_ops_count == 0 {
            return Ok(false);
        }
        let conv = result.conv_op;
        if !is_valid_conv_op(rw.ctx, conv) {
            return Ok(false);
        }
        let slice_op = result.slice_op;
        if let Some(sl) = slice_op {
            // :355-366 — the Slice must cut the C axis only
            let sizes = rw
                .ctx
                .get_attr(sl, "static_sizes")
                .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
                .unwrap_or_default();
            let src_shape = rw
                .ctx
                .value(rw.ctx.op(sl).operands[0])
                .ty
                .shape
                .raw()
                .to_vec();
            let cut: Vec<usize> = sizes
                .iter()
                .zip(src_shape.iter())
                .enumerate()
                .filter(|(_, (&s, &d))| s != d)
                .map(|(i, _)| i)
                .collect();
            if cut.len() != 1 || cut[0] != 1 {
                return Ok(false);
            }
        }
        // :368-375 — the ODU gate on the conv
        if !vpu_is_supported_permutation(rw.ctx, conv, op) {
            return Ok(false);
        }
        // :379-388 — the new conv shapes: the MP input memory read in
        // the conv's output order, with C restored to the conv's own
        let conv_out_order = rw.ctx.value(rw.ctx.op(conv).results[0]).ty.order;
        let permute_in_mem: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).operands[0])
            .ty
            .mem_shape()
            .to_vec();
        let mut new_conv_out_shape = conv_out_order.to_logical_order(&permute_in_mem).0;
        let conv_out_shape = rw
            .ctx
            .value(rw.ctx.op(conv).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        new_conv_out_shape[1] = conv_out_shape[1];
        let mut new_conv_in_shape = new_conv_out_shape.clone();
        let conv_in_shape = rw
            .ctx
            .value(rw.ctx.op(conv).operands[0])
            .ty
            .shape
            .raw()
            .to_vec();
        new_conv_in_shape[1] = conv_in_shape[1];
        // :390-393 — the input ShapeCast at the "in_reshape" loc
        let conv_input = rw.ctx.op(conv).operands[0];
        let mut in_ty = rw.ctx.value(conv_input).ty.clone();
        in_ty.shape = Shape(new_conv_in_shape.clone());
        let in_shape_cast = {
            let o = rw.create_before(
                conv,
                OpName::new("IE", "ShapeCast"),
                vec![conv_input],
                vec![in_ty],
            );
            rw.ctx
                .set_attr(o, "shape", Attribute::IntArray(new_conv_in_shape));
            let base = rw.ctx.op(conv).loc.clone().unwrap_or_default();
            rw.ctx.op_mut(o).loc = Some(format!("{base}.in_reshape"));
            rw.ctx.op(o).results[0]
        };
        // :395-397 — the conv clone at the new output shape
        // (cloneConvolutionOp keeps every attribute)
        let mut conv_ty = rw.ctx.value(rw.ctx.op(conv).results[0]).ty.clone();
        conv_ty.shape = Shape(new_conv_out_shape);
        let new_conv = {
            let filter = rw.ctx.op(conv).operands[1];
            let o = rw.create_before(
                conv,
                OpName::new("IE", "Convolution"),
                vec![in_shape_cast, filter],
                vec![conv_ty],
            );
            for (k, v) in rw.ctx.op(conv).attrs.clone() {
                rw.ctx.set_attr(o, &k, v);
            }
            rw.ctx.op_mut(o).loc = rw.ctx.op(conv).loc.clone();
            o
        };
        // :399-400 — the re-anchored MemPermute (same attrs)
        let dst_order = mem_permute_dst_order(rw.ctx, op)
            .ok_or("FuseMemPermuteThroughViewOps: no dst_order")?;
        let mem_perm =
            mem_permute_mem_perm(rw.ctx, op).ok_or("FuseMemPermuteThroughViewOps: no mem_perm")?;
        let new_permute = create_mem_permute(
            rw,
            op,
            &rw.ctx.op(op).loc.clone().unwrap_or_default(),
            rw.ctx.op(new_conv).results[0],
            &dst_order,
            &mem_perm,
        );
        let new_permute_out = rw.ctx.op(new_permute).results[0];
        match slice_op {
            None => {
                // :402-403
                rw.replace_op(op, &[new_permute_out]);
                Ok(true)
            }
            Some(sl) => {
                // :405-421 — the C-axis slice re-anchored after the new
                // MP, its axis re-derived through the permutation
                let new_slice_axis =
                    infer_dim_after_permutation(Dim(1), &conv_out_order, &dst_order, &mem_perm);
                let offsets = rw
                    .ctx
                    .get_attr(sl, "static_offsets")
                    .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
                    .unwrap_or_default();
                let orig_sizes = rw
                    .ctx
                    .get_attr(sl, "static_sizes")
                    .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
                    .unwrap_or_default();
                let mut new_sizes = rw.ctx.value(new_permute_out).ty.shape.raw().to_vec();
                new_sizes[new_slice_axis.0 as usize] = orig_sizes[1];
                let new_slice = {
                    let ty = rw.ctx.value(rw.ctx.op(sl).results[0]).ty.clone();
                    let o = rw.create_before(
                        sl,
                        OpName::new("IE", "Slice"),
                        vec![new_permute_out],
                        vec![ty],
                    );
                    rw.ctx
                        .set_attr(o, "static_offsets", Attribute::IntArray(offsets));
                    rw.ctx
                        .set_attr(o, "static_sizes", Attribute::IntArray(new_sizes));
                    o
                };
                let res = rw.ctx.op(new_slice).results[0];
                rw.replace_op(op, &[res]);
                Ok(true)
            }
        }
    }
}

/// :409 `inferDimAfterPermutation(dim, inOrder, dstOrder, perm)` — the
/// logical axis `dim` takes after the mem permutation and the dst
/// order.
fn infer_dim_after_permutation(
    dim: Dim,
    in_order: &DimsOrder,
    dst_order: &DimsOrder,
    mem_perm: &DimsOrder,
) -> Dim {
    // the dim's memory position in the input, moved by the perm, then
    // read through the dst order
    let mem_pos = in_order.to_mem_dim(dim).unwrap();
    let permmed = mem_perm
        .to_dim(crate::vpux::ir::types::MemDim(mem_pos.0))
        .unwrap();
    dst_order
        .to_dim(crate::vpux::ir::types::MemDim(permmed.0))
        .unwrap()
}

// ---------------------------------------------------------------------------
// The executor pass (member 291)
// ---------------------------------------------------------------------------

pub struct MemPermuteProcessingPipelineRewriterExecutorPass;

impl Pass for MemPermuteProcessingPipelineRewriterExecutorPass {
    fn name(&self) -> &'static str {
        "IE.run-mem-permute-processing-rewriters"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/mem_permute_processing_pipeline_rewriter_executor.cpp:59-74 + factories/mem_permute_processing_pipeline_strategy_getter.cpp:12-27 + dynamic_rewriter/dynamic_rewriter_factory.cpp:199-242"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // the strategy's registered rewriters, "all" into one greedy
            // apply (see the module doc). The translated corpus-fired
            // set: the FuseMemPermute family + the
            // PropagateMemPermuteBeforeOp family (whose rewriters the
            // strategy registers at level 1) + the MemPermuteOp
            // canonicalization patterns (registerMemPermuteOpRewriters,
            // pulled in by the PMBfO set registration,
            // propagate_mem_permute_before_op.cpp:1732).
            let mut set = PatternSet::new();
            set.add(Box::new(MemPermuteRewriter));
            set.add(Box::new(FuseMemPermuteThroughViewOps));
            set.add(Box::new(OptimizeMemPermute));
            set.add(Box::new(PropagatePermuteQuantize));
            set.add(Box::new(FuseMemPermutes));
            set.add(Box::new(FusePermCastAndMemPerm));
            set.add(Box::new(FuseMemPermuteAndPermuteQuantize));
            set.add(Box::new(MemPermuteConvertToPermuteCast));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ConvertMemPermuteToOp (member 292) — the pool machinery
// ---------------------------------------------------------------------------

/// permute_to_pool_utils.cpp:32-49 `getNHWCOutputLayout`.
fn get_nhwc_output_layout(mem_permute: &DimsOrder) -> DimsOrder {
    // the code of a DimsOrder names the dim at each memory position
    let code = mem_permute.code();
    let order_of = |s: &str| parse_order_attr(&Attribute::Opaque(s.into())).unwrap();
    match code {
        c if c == DimsOrder::NCWH.code() => order_of("NHCW"),
        c if c == DimsOrder::NHWC.code() => order_of("NWCH"),
        c if c == DimsOrder::NHCW.code() => order_of("NWHC"),
        c if c == DimsOrder::NWHC.code() => order_of("NCWH"),
        c if c == DimsOrder::NWCH.code() => order_of("NCHW"),
        _ => DimsOrder::NCHW,
    }
}

/// utils/permute_utils.cpp:286-301 `inferNewTypeWithMemPerm` (the
/// non-quant arm — the corpus is f16).
pub(crate) fn infer_new_type_with_mem_perm(
    old: &NdType,
    mem_perm: &DimsOrder,
    dst_order: &DimsOrder,
) -> NdType {
    let old_mem = old.mem_shape();
    let new_mem = apply_perm_mem_shape(&old_mem, mem_perm);
    let new_shape = dst_order.to_logical_order(&new_mem);
    NdType::new(new_shape, *dst_order, old.elem_type, old.mem_kind)
}

/// utils/permute_utils.cpp:305-360 `tryToFindPermutationForPermuteCast`
/// — a mem permutation P with applyPerm(inMem, P) == outMem, matching
/// dims by size (unique sizes; equal sizes keep their relative order).
pub(crate) fn try_to_find_permutation_for_permute_cast(
    in_ty: &NdType,
    out_order: &DimsOrder,
    out_shape: &[i64],
) -> Option<DimsOrder> {
    let in_mem: Vec<i64> = in_ty.mem_shape().to_vec();
    let out_mem: Vec<i64> = out_order.to_memory_order(&Shape(out_shape.to_vec()));
    // :311-327 — the same multiset of dim sizes
    let mut a = in_mem.clone();
    let mut b = out_mem.clone();
    a.sort();
    b.sort();
    if a != b {
        return None;
    }
    // :334-360 — for each input mem position, find the output position
    // with the same size
    let mut perm = vec![0u64; in_mem.len()];
    let mut used = vec![false; out_mem.len()];
    for (i, &s) in in_mem.iter().enumerate() {
        let mut candidates: Vec<usize> = (0..out_mem.len())
            .filter(|&j| !used[j] && out_mem[j] == s)
            .collect();
        if candidates.is_empty() {
            return None;
        }
        // equal sizes keep relative order (the stable-match form)
        candidates.sort_by_key(|j| out_mem[..*j].iter().filter(|&&x| x == s).count());
        let j = candidates[0];
        used[j] = true;
        perm[j] = i as u64;
    }
    let dims: Vec<Dim> = perm.iter().map(|&x| Dim(x as i64)).collect();
    DimsOrder::from_permutation(&dims).ok()
}

/// utils/permute_utils.cpp:181-249 `getMergedPermutationAndShape` — the
/// perm/shape with unit dims dropped and adjacent-before-and-after
/// dims merged (the non-extending arm: the result rank < target).
pub(crate) fn get_merged_permutation_and_shape(
    input_ty: &NdType,
    permutation: &DimsOrder,
) -> (Vec<u64>, Vec<i64>) {
    let mem: Vec<i64> = input_ty.mem_shape().to_vec();
    let orig_perm = permutation.to_permutation();
    let mut perm_vec: Vec<u64> = Vec::new();
    for d in &orig_perm {
        if mem[d.0 as usize] != 1 {
            perm_vec.push(d.0 as u64);
        }
    }
    let mut shape_vec: Vec<i64> = Vec::new();
    for &s in &mem {
        if s != 1 {
            shape_vec.push(s);
        }
    }
    // normalizePermutation (:167-179)
    let normalize = |vec: &mut Vec<u64>| {
        let mut sorted = vec.clone();
        sorted.sort();
        let rank: Vec<u64> = sorted.iter().enumerate().map(|(i, _)| i as u64).collect();
        let map: std::collections::HashMap<u64, u64> = sorted.iter().cloned().zip(rank).collect();
        for v in vec.iter_mut() {
            *v = map[v];
        }
    };
    normalize(&mut perm_vec);
    (perm_vec, shape_vec)
}

/// utils/permute_utils.cpp:251-284 `extendPermutationAndShape` — the
/// rank-4 extension (the 2D special form [0,3,2,1] / [1,s0,1,s1], else
/// the leading-ones pad).
pub(crate) fn extend_permutation_and_shape(
    permutation: &mut Vec<u64>,
    shape: &mut Vec<i64>,
    target_rank: i64,
) {
    let pad_size = target_rank - permutation.len() as i64;
    if target_rank == 4 && shape.len() == 2 {
        *permutation = vec![0, 3, 2, 1];
        *shape = vec![1, shape[0], 1, shape[1]];
    } else if pad_size > 0 {
        let mut padded_perm = vec![0u64; target_rank as usize];
        let mut padded_shape = vec![0i64; target_rank as usize];
        for i in 0..target_rank as usize {
            if (i as i64) < pad_size {
                padded_perm[i] = i as u64;
                padded_shape[i] = 1;
            } else {
                padded_perm[i] = permutation[i - pad_size as usize] + pad_size as u64;
                padded_shape[i] = shape[i - pad_size as usize];
            }
        }
        *permutation = padded_perm;
        *shape = padded_shape;
    }
}

/// pooling_utils.cpp:53-63 `IE::createIdentityMaxPool` — the 1x1 FLOOR
/// MaxPool at the input's loc + ".to_maxpool".
fn create_identity_max_pool(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    out_ty: &NdType,
) -> OpId {
    let o = rw.create_before(
        anchor,
        OpName::new("IE", "MaxPool"),
        vec![input],
        vec![out_ty.clone()],
    );
    for (k, v) in [
        ("kernel_size", Attribute::IntArray(vec![1, 1])),
        ("strides", Attribute::IntArray(vec![1, 1])),
        ("pads_begin", Attribute::IntArray(vec![0, 0])),
        ("pads_end", Attribute::IntArray(vec![0, 0])),
    ] {
        rw.ctx.set_attr(o, k, v);
    }
    rw.ctx
        .set_attr(o, "rounding_type", Attribute::Opaque("FLOOR".into()));
    let base = rw
        .ctx
        .defining_op(input)
        .and_then(|d| rw.ctx.op(d).loc.clone())
        .unwrap_or_default();
    rw.ctx.op_mut(o).loc = Some(format!("{base}.to_maxpool"));
    o
}

/// permute_to_pool_utils.cpp:129-268 `isLegalConvertToPool` — the
/// corpus surface (f16, static, N-first mem_perm, the NHCW-benefit
/// gate, the aligned-IC arm; the quantized/sub-byte/Expand-parent/
/// Attention-Slice arms are vacuous on this corpus — no quant types,
/// no Expand/Attention parents).
fn is_legal_convert_to_pool(in_ty: &NdType, out_ty: &NdType, mem_perm: &DimsOrder) -> bool {
    let in_mem: Vec<i64> = in_ty.mem_shape().to_vec();
    let perm: Vec<i64> = (0..mem_perm.num_dims())
        .map(|i| mem_perm.dim_at(i).unwrap().0)
        .collect();
    // :171-174 — a trivial permute is a PermuteCast, not a pool
    if is_trivial_permute(&in_mem, &perm) {
        return false;
    }
    // :176-180 — DimN must keep its position
    if mem_perm.dim_at(0).unwrap() != Dim(0) {
        return false;
    }
    // :161-170 — the element gates (f16 passes; signed/unsigned ints
    // and non-16-bit floats decline)
    match out_ty.elem_type {
        crate::vpux::ir::types::ElemType::F16 => {}
        _ => return false,
    }
    // :203-211 — the NHCW-benefit gate: an NHCW mem_perm below the
    // PERMUTE_TO_POOLING_THRESHOLD (permute_to_pool_utils.hpp:19,
    // 32*16*224) stays on the DMA route. LANDED with the zdec2 pv-chain
    // round: the rope_q MemPermutes ([1,8,2,64], 1024 elems) are
    // NHCW-class and the reference keeps them MemPermutes — the old
    // "vacuous on this corpus" note pre-dated the AR layout model (the
    // pv flip exposed them to this gate).
    if *mem_perm == DimsOrder::NHCW {
        const PERMUTE_TO_POOLING_THRESHOLD: i64 = 32 * 16 * 224;
        let total: i64 = in_ty.shape.raw().iter().product();
        if total < PERMUTE_TO_POOLING_THRESHOLD {
            return false;
        }
    }
    // :213-226 — the pool input under NHWC: N must be 1
    let target_order = get_nhwc_output_layout(mem_perm);
    let pool_in = infer_new_type_with_mem_perm(in_ty, &DimsOrder::NCHW, &DimsOrder::NHWC);
    if pool_in.shape.raw()[0] != 1 {
        return false;
    }
    // :228-261 — the IC alignment arm
    let ic = pool_in.shape.raw()[1];
    let aligned = 16; // VPU::NCEInvariant::getAlignment(f16)
    if ic % aligned != 0 {
        // the calculateConversions path — the corpus MPs are
        // IC-aligned (64 % 16 == 0), the unaligned arm is the recorded
        // scoped gap
        return false;
    }
    // :263-266 — VPUIP::satisfiesOptimizedMemPermute (f16 declines,
    // convert_to_dma_utils.cpp:143-161)
    let _ = target_order;
    true
}

/// convert_mem_permute_to_op.cpp:183-241 `ConvertMemPermuteWithPermuteCast`
/// — wrap a non-pool-legal MP in PermuteCasts so the wrapped MP becomes
/// pool-legal (the corpus's 2 pv filter MPs take exactly this route).
struct ConvertMemPermuteWithPermuteCast;

impl RewritePattern for ConvertMemPermuteWithPermuteCast {
    fn name(&self) -> &'static str {
        "ConvertMemPermuteWithPermuteCast"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_mem_permute_to_op.cpp:183-241"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let mem_perm = mem_permute_mem_perm(rw.ctx, op)
            .ok_or("ConvertMemPermuteWithPermuteCast: no mem_perm")?;
        // :196-199 — already pool-legal: decline (a later pattern owns it)
        if is_legal_convert_to_pool(&in_ty, &out_ty, &mem_perm) {
            return Ok(false);
        }
        // :200-206 — the merged perm/shape and the rank-4 extension
        let (mut perm_vec, mut shape_vec) = get_merged_permutation_and_shape(&in_ty, &mem_perm);
        extend_permutation_and_shape(&mut perm_vec, &mut shape_vec, 4);
        let new_mem_perm = DimsOrder::from_permutation(
            &perm_vec.iter().map(|&x| Dim(x as i64)).collect::<Vec<_>>(),
        )
        .map_err(|e| e.to_string())?;
        let merged_logic_shape = in_ty.order.to_logical_order(&shape_vec);
        if merged_logic_shape.raw() == in_ty.shape.raw() && &mem_perm == &new_mem_perm {
            return Ok(false); // :204-206 — no need to permute cast
        }
        // :207-211 — the in PermuteCast
        let Some(in_perm) = try_to_find_permutation_for_permute_cast(
            &in_ty,
            &in_ty.order,
            merged_logic_shape.raw(),
        ) else {
            return Ok(false);
        };
        // :212-219 — the wrapped MP must be pool-legal
        let new_in = infer_new_type_with_mem_perm(&in_ty, &in_perm, &in_ty.order);
        let new_out = infer_new_type_with_mem_perm(&new_in, &new_mem_perm, &out_ty.order);
        if !is_legal_convert_to_pool(&new_in, &new_out, &new_mem_perm) {
            return Ok(false);
        }
        // :220-224 — the out PermuteCast
        let Some(out_perm) =
            try_to_find_permutation_for_permute_cast(&new_out, &out_ty.order, out_ty.shape.raw())
        else {
            return Ok(false);
        };
        // :226-238 — build PC -> MP -> PC
        let orig_loc = rw.ctx.op(op).loc.clone();
        let in_pc = {
            let o = rw.create_before(op, ie::PERMUTE_CAST(), vec![input], vec![new_in.clone()]);
            rw.ctx.op_mut(o).loc = orig_loc.clone();
            rw.ctx.set_attr(
                o,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&in_ty.order)),
            );
            rw.ctx.set_attr(
                o,
                "mem_perm",
                Attribute::Opaque(ie::order_attr_str(&in_perm)),
            );
            rw.ctx.op(o).results[0]
        };
        let new_mp = create_mem_permute(
            rw,
            op,
            &rw.ctx.op(op).loc.clone().unwrap_or_default(),
            in_pc,
            &out_ty.order,
            &new_mem_perm,
        );
        let out_pc = {
            let o = rw.create_before(
                op,
                ie::PERMUTE_CAST(),
                vec![rw.ctx.op(new_mp).results[0]],
                vec![out_ty.clone()],
            );
            rw.ctx.op_mut(o).loc = orig_loc.clone();
            rw.ctx.set_attr(
                o,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&out_ty.order)),
            );
            rw.ctx.set_attr(
                o,
                "mem_perm",
                Attribute::Opaque(ie::order_attr_str(&out_perm)),
            );
            rw.ctx.op(o).results[0]
        };
        rw.replace_op(op, &[out_pc]);
        Ok(true)
    }
}

/// convert_mem_permute_to_op.cpp:69-152 `ConvertMemPermuteToMaxPool` —
/// the identity-MaxPool conversion: inPermuteCast(NHWC) -> MaxPool ->
/// outPermuteCast -> (createOrFold) ShapeCast.
struct ConvertMemPermuteToMaxPool;

impl RewritePattern for ConvertMemPermuteToMaxPool {
    fn name(&self) -> &'static str {
        "ConvertMemPermuteToMaxPool"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_mem_permute_to_op.cpp:69-152"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let mem_perm =
            mem_permute_mem_perm(rw.ctx, op).ok_or("ConvertMemPermuteToMaxPool: no mem_perm")?;
        if !is_legal_convert_to_pool(&in_ty, &out_ty, &mem_perm) {
            return Ok(false);
        }
        // :69-71 — origOp.getLoc() stamps every product (the in/out
        // PermuteCasts :97-98/:141-142, the ShapeCast :146-147); the
        // MaxPool composes appendLoc(input.getLoc(), "to_maxpool")
        // (pooling_utils.cpp:59) over the stamped inPermuteCast.
        let orig_loc = rw.ctx.op(op).loc.clone();
        // :83-90 — the target input shape in NCHW order of dims
        let in_mem: Vec<i64> = in_ty.mem_shape().to_vec();
        // :94-98 — the inPermuteCast to NHWC with the identity mem_perm
        let in_pc = {
            let ty = infer_new_type_with_mem_perm(&in_ty, &DimsOrder::NCHW, &DimsOrder::NHWC);
            let o = rw.create_before(op, ie::PERMUTE_CAST(), vec![input], vec![ty]);
            rw.ctx.op_mut(o).loc = orig_loc.clone();
            rw.ctx.set_attr(
                o,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&DimsOrder::NHWC)),
            );
            let identity = DimsOrder::from_num_dims(4);
            rw.ctx.set_attr(
                o,
                "mem_perm",
                Attribute::Opaque(ie::order_attr_str(&identity)),
            );
            rw.ctx.op(o).results[0]
        };
        // :100-107 — the pool input logical shape under NHWC
        let target_order = get_nhwc_output_layout(&mem_perm);
        let pool_in_shape: Vec<i64> = DimsOrder::NHWC.to_logical_order(&in_mem).0;
        let ic = pool_in_shape[1];
        let aligned = 16;
        // :114-120 — the IC-aligned arm (the corpus route; the
        // calculateConversions loop is the recorded scoped gap)
        if ic % aligned != 0 {
            return Ok(false);
        }
        let latest_pooling = {
            // maxPoolOutType = the inPermuteCast result, order changed
            // to the target order (:115-117)
            let mut ty = rw.ctx.value(in_pc).ty.clone();
            ty.order = target_order;
            create_identity_max_pool(rw, op, in_pc, &ty)
        };
        // :140-147 — the outPermuteCast to the MP's own dst order
        let dst_order = out_ty.order;
        let out_pc = {
            let ty = infer_new_type_with_mem_perm(
                &rw.ctx.value(rw.ctx.op(latest_pooling).results[0]).ty,
                &DimsOrder::from_num_dims(4),
                &dst_order,
            );
            let o = rw.create_before(
                op,
                ie::PERMUTE_CAST(),
                vec![rw.ctx.op(latest_pooling).results[0]],
                vec![ty],
            );
            rw.ctx.op_mut(o).loc = orig_loc.clone();
            rw.ctx.set_attr(
                o,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&dst_order)),
            );
            let identity = DimsOrder::from_num_dims(4);
            rw.ctx.set_attr(
                o,
                "mem_perm",
                Attribute::Opaque(ie::order_attr_str(&identity)),
            );
            rw.ctx.op(o).results[0]
        };
        // :145-147 — the createOrFold ShapeCast back to the MP's output
        // shape (folds away when the shapes match — the corpus form)
        let final_value = if rw.ctx.value(out_pc).ty.shape.raw() == out_ty.shape.raw() {
            out_pc
        } else {
            let o = rw.create_before(
                op,
                OpName::new("IE", "ShapeCast"),
                vec![out_pc],
                vec![out_ty.clone()],
            );
            rw.ctx.op_mut(o).loc = orig_loc.clone();
            rw.ctx
                .set_attr(o, "shape", Attribute::IntArray(out_ty.shape.raw().to_vec()));
            rw.ctx.op(o).results[0]
        };
        rw.replace_op(op, &[final_value]);
        Ok(true)
    }
}

/// convert_mem_permute_to_op.cpp:433-540
/// `ConvertMemPermuteToPermuteQuantize` — the wave-1 pattern: a
/// Reorder-like MemPermute (NCHW->NHWC, NHWC mem_perm, identical
/// H*W-aligned shapes) becomes a PermuteQuantize, with the optional
/// CNHW->NCHW in-PermuteCast and the NHWC-retype out-PermuteCast the
/// canConvertToNCHWInOrderWithPermuteCast arm requires.
struct ConvertMemPermuteToPermuteQuantize;

impl RewritePattern for ConvertMemPermuteToPermuteQuantize {
    fn name(&self) -> &'static str {
        "ConvertMemPermuteToPermuteQuantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_mem_permute_to_op.cpp:433-540"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let mut in_ty = rw.ctx.value(input).ty.clone();
        let mut out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let in_order = in_ty.order;
        // origOp.getMemPerm()
        let orig_mem_perm = mem_permute_mem_perm(rw.ctx, op)
            .ok_or("ConvertMemPermuteToPermuteQuantize: no mem_perm")?;
        let mut mem_perm = orig_mem_perm;
        let mut in_permute_cast_required = false;
        let mut out_permute_cast_required = false;
        // :447-460 — the CNHW-input + CHWN-perm special case: retype the
        // input to NCHW, the perm to the canonical NCHW->NHWC one, and
        // maybe the output to NHWC at the input's shape
        if crate::vpux::passes::convert_reorder_to_permute_quantize::can_convert_to_nchw_in_order_with_permute_cast(
            &in_ty,
            &ie::get_permutation_from_orders(&DimsOrder::from_num_dims(4), &mem_perm),
        ) {
            in_ty.order = DimsOrder::NCHW;
            mem_perm = DimsOrder::NHWC;
            in_permute_cast_required = true;
            if out_ty.order.canonical_name() != "NHWC" {
                out_ty.order = DimsOrder::NHWC;
                out_ty.shape = crate::vpux::ir::types::Shape(in_ty.shape.raw().to_vec());
                out_permute_cast_required = true;
            }
        }
        // :462-489 — isLegalReorderOp
        let alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&in_ty.elem_type);
        let legal = crate::vpux::passes::convert_reorder_to_permute_quantize::is_legal_reorder_like_to_permute_quantize(
            &in_ty, &out_ty,
        ) && mem_perm.canonical_name() == "NHWC"
            && in_ty.shape.raw() == out_ty.shape.raw()
            && in_ty.shape.raw()[2] * in_ty.shape.raw()[3] % alignment == 0;
        if !legal {
            return Ok(false);
        }
        // :491-507 — the optional input PermuteCast to NCHW
        let mut cur_input = input;
        if in_permute_cast_required {
            let in_mem_perm = ie::get_permutation_from_orders(&in_order, &DimsOrder::NCHW);
            let perm_dims: Vec<crate::vpux::ir::types::Dim> = in_mem_perm
                .iter()
                .map(|&n| crate::vpux::ir::types::Dim(n))
                .collect();
            let pc = ie::create_permute_cast(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &ie::append_loc(rw.ctx, op, "PermuteCast"),
                input,
                DimsOrder::NCHW,
                DimsOrder::from_permutation(&perm_dims).unwrap_or(DimsOrder::from_num_dims(4)),
            )
            .map_err(|e| e)?;
            cur_input = rw.ctx.op(pc).results[0];
        }
        // :509-516 — the PermuteQuantize at the (possibly retyped)
        // output form
        let pq_loc = ie::take_op_loc(rw.ctx, op, "PermuteQuantize");
        let pq = rw.create_before(
            op,
            OpName::new("IE", "PermuteQuantize"),
            vec![cur_input],
            vec![out_ty.clone()],
        );
        rw.ctx.op_mut(pq).loc = Some(pq_loc);
        rw.ctx.set_attr(
            pq,
            "dst_order",
            Attribute::Opaque(ie::order_attr_str(&DimsOrder::NHWC)),
        );
        rw.ctx.set_attr(
            pq,
            "mem_perm",
            Attribute::Opaque(format!(
                "[{}]",
                mem_perm
                    .to_permutation()
                    .iter()
                    .map(|d| d.0.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        );
        rw.ctx.set_attr(
            pq,
            "dst_elem_type",
            Attribute::Str(out_ty.elem_type.name().to_string()),
        );
        let zeros = vec![0i64; out_ty.shape.raw().len()];
        rw.ctx
            .set_attr(pq, "pads_begin", Attribute::IntArray(zeros.clone()));
        rw.ctx.set_attr(pq, "pads_end", Attribute::IntArray(zeros));
        // :518-533 — the optional output PermuteCast back to the
        // MemPermute's own dst order
        if out_permute_cast_required {
            let dst_order = mem_permute_dst_order(rw.ctx, op)
                .ok_or("ConvertMemPermuteToPermuteQuantize: no dst_order")?;
            let out_pc = {
                let ty = {
                    let mut t = out_ty.clone();
                    t.order = dst_order;
                    t
                };
                let o = rw.create_before(
                    op,
                    ie::PERMUTE_CAST(),
                    vec![rw.ctx.op(pq).results[0]],
                    vec![ty],
                );
                rw.ctx.op_mut(o).loc = rw.ctx.op(op).loc.clone();
                rw.ctx.set_attr(
                    o,
                    "dst_order",
                    Attribute::Opaque(ie::order_attr_str(&dst_order)),
                );
                rw.ctx.set_attr(
                    o,
                    "mem_perm",
                    Attribute::Opaque(ie::order_attr_str(&DimsOrder::from_num_dims(4))),
                );
                rw.ctx.op(o).results[0]
            };
            rw.replace_op(op, &[out_pc]);
        } else {
            rw.replace_op(op, &[rw.ctx.op(pq).results[0]]);
        }
        Ok(true)
    }
}

/// convert_mem_permute_to_op.cpp:562-589 — the pass: the
/// PermuteQuantize-first wave, then the pool wave with the reference's
/// benefit order (WithPermuteCast > WithShapeCast > WithExpand >
/// ToMaxPool; the two middle arms decline on the corpus at their
/// already-legal gates once WithPermuteCast has wrapped the MPs — their
/// deep arms are the recorded scoped gaps, see
/// CONVERT_MEM_PERMUTE_TO_OP_GAPS).
pub struct ConvertMemPermuteToOpPass;

impl Pass for ConvertMemPermuteToOpPass {
    fn name(&self) -> &'static str {
        "IE.convert-mem-permute-to-op"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_mem_permute_to_op.cpp:562-589"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // :568-573 — the PermuteQuantize wave first ("As a priority")
            let mut pq_set = PatternSet::new();
            pq_set.add(Box::new(ConvertMemPermuteToPermuteQuantize));
            drivers::apply_patterns_greedily(module, body, pq_set, 10).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
            // :580-589 — the pool wave (the benefit order)
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertMemPermuteWithPermuteCast));
            set.add(Box::new(ConvertMemPermuteToMaxPool));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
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
    use crate::vpux::ir::types::{ElemType, MemoryKind};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn ty(shape: Vec<i64>, order: &str) -> NdType {
        f16(
            shape,
            parse_order_attr(&Attribute::Opaque(order.into())).unwrap(),
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn set_strides_pads(b: &mut OpBuilder, conv: OpId) {
        for (k, v) in [
            ("strides", vec![1i64, 1]),
            ("pads_begin", vec![0i64, 0]),
            ("pads_end", vec![0i64, 0]),
            ("dilations", vec![1i64, 1]),
        ] {
            b.ctx().set_attr(conv, k, Attribute::IntArray(v));
        }
    }

    /// The zdec2 pv_0 chain, verbatim from the executor-BEFORE dump
    /// (docs/data/zdec2-MemPermuteProcessing-BEFORE.ir): softmax ->
    /// conv(1x16x4x4) -> AR -> PC -> AR -> MP(0,2,1,3) must collapse to
    /// ShapeCast(in_reshape) -> conv(1,64,2,8)#(0,3,2,1) ->
    /// PC{id, id} — the executor-AFTER form.
    #[test]
    fn executor_collapses_the_pv_tail_mp() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let softmax = ctx.add_block_arg(body, ty(vec![1, 16, 4, 4], "NHWC"));
        let filter = ctx.add_block_arg(body, ty(vec![64, 16, 1, 1], "NHWC"));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![softmax, filter],
                vec![ty(vec![1, 64, 4, 4], "NHWC")],
                body,
            );
            set_strides_pads(&mut b, conv);
            b.ctx().op_mut(conv).loc = Some("pv_0_22".into());
            let convv = b.ctx().op(conv).results[0];
            let ar1 = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![convv],
                vec![ty(vec![1, 64, 16, 1], "NHWC")],
                body,
            );
            b.ctx().set_attr(
                ar1,
                "dim_mapping",
                Attribute::StrArray(vec!["0".into(), "1".into(), "2".into(), "2,3".into()]),
            );
            b.ctx()
                .set_attr(ar1, "shape_value", Attribute::IntArray(vec![1, 64, 16, 1]));
            let ar1v = b.ctx().op(ar1).results[0];
            let pc = b.create(
                ie::PERMUTE_CAST(),
                vec![ar1v],
                vec![ty(vec![16, 64, 1, 1], "NCHW")],
                body,
            );
            b.ctx()
                .set_attr(pc, "dst_order", Attribute::Opaque("NCHW".into()));
            b.ctx()
                .set_attr(pc, "mem_perm", Attribute::Opaque("[1, 3, 0, 2]".into()));
            let pcv = b.ctx().op(pc).results[0];
            let ar2 = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![pcv],
                vec![ty(vec![1, 2, 8, 64], "NCHW")],
                body,
            );
            b.ctx().set_attr(
                ar2,
                "dim_mapping",
                Attribute::StrArray(vec!["0,1,2".into(), "3".into(), "3".into(), "3".into()]),
            );
            b.ctx()
                .set_attr(ar2, "shape_value", Attribute::IntArray(vec![1, 2, 8, 64]));
            let ar2v = b.ctx().op(ar2).results[0];
            let mp = b.create(
                OpName::new("IE", "MemPermute"),
                vec![ar2v],
                vec![ty(vec![1, 8, 2, 64], "NCHW")],
                body,
            );
            b.ctx()
                .set_attr(mp, "dst_order", Attribute::Opaque("NCHW".into()));
            b.ctx()
                .set_attr(mp, "mem_perm", Attribute::Opaque("[0, 2, 1, 3]".into()));
            b.ctx().op_mut(mp).loc = Some("Transpose_32".into());
            let mpv = b.ctx().op(mp).results[0];
            b.create(OpName::new("func", "return"), vec![mpv], vec![], body);
        }
        MemPermuteProcessingPipelineRewriterExecutorPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.ShapeCast",
                "IE.Convolution",
                "IE.PermuteCast",
                "func.return"
            ],
            "the pv tail chain must take the executor-AFTER form"
        );
        // the ShapeCast: [1,16,2,8], the "in_reshape" loc
        let sc = ops[0];
        assert_eq!(
            ctx.get_attr(sc, "shape").and_then(|a| a.as_int_array()),
            Some(&[1i64, 16, 2, 8][..])
        );
        assert_eq!(ctx.op(sc).loc.as_deref(), Some("pv_0_22.in_reshape"));
        // the conv: output (1,64,2,8) at the (0,3,2,1) order — the ODU
        // fusion retyped it in place
        let conv = ops[1];
        let conv_ty = &ctx.value(ctx.op(conv).results[0]).ty;
        assert_eq!(conv_ty.shape.raw(), &[1, 64, 2, 8]);
        assert_eq!(
            (0..4)
                .map(|i| conv_ty.order.dim_at(i).unwrap().0)
                .collect::<Vec<_>>(),
            vec![0, 3, 2, 1]
        );
        assert_eq!(ctx.op(conv).loc.as_deref(), Some("pv_0_22"));
        // the trailing PC: identity mem_perm, identity dst_order
        let pc = ops[2];
        let mp = mem_permute_mem_perm(&ctx, pc).unwrap();
        let perm: Vec<i64> = (0..4).map(|i| mp.dim_at(i).unwrap().0).collect();
        assert_eq!(perm, vec![0, 1, 2, 3]);
        assert_eq!(
            ctx.value(ctx.op(pc).results[0]).ty.shape.raw(),
            &[1, 8, 2, 64]
        );
    }

    /// The zdec2 pv_0 filter MP (the member-292 BEFORE form):
    /// MP{(3,1,2,0)} (64,8,1,1)#(1,2,3,0) -> (64,8,1,1)#(0,2,3,1) takes
    /// the WithPermuteCast -> ToMaxPool cascade — the member-292 AFTER +
    /// member-293 canon form: PC{(1,0,2,3)} -> MaxPool(1x64x8,1) ->
    /// PC{(1,0,2,3)} (the dump's PC 41->37 exit composition).
    #[test]
    fn convert_mem_permute_to_op_takes_the_pv_filter_route() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        // the dump order (1,2,3,0) = CHWN
        let src = ctx.add_block_arg(body, ty(vec![64, 8, 1, 1], "CHWN"));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mp = b.create(
                OpName::new("IE", "MemPermute"),
                vec![src],
                vec![ty(vec![64, 8, 1, 1], "NHWC")],
                body,
            );
            b.ctx()
                .set_attr(mp, "dst_order", Attribute::Opaque("[0, 2, 3, 1]".into()));
            b.ctx()
                .set_attr(mp, "mem_perm", Attribute::Opaque("[3, 1, 2, 0]".into()));
            b.ctx().op_mut(mp).loc = Some("pv_0_20".into());
            let mpv = b.ctx().op(mp).results[0];
            b.create(OpName::new("func", "return"), vec![mpv], vec![], body);
        }
        ConvertMemPermuteToOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // WithPermuteCast wraps (PC -> MP -> PC), then ToMaxPool expands
        // the wrapped MP (PC -> MaxPool -> PC) and the trailing
        // createOrFold ShapeCast folds
        assert_eq!(
            names,
            vec![
                "IE.PermuteCast",
                "IE.PermuteCast",
                "IE.MaxPool",
                "IE.PermuteCast",
                "IE.PermuteCast",
                "func.return"
            ],
            "the pv filter MP must take the wrapped pool route: {names:?}"
        );
        // the MaxPool: identity 1x1 kernel, FLOOR, (1,64,8,1) at the
        // NWHC target order (the dump's pv_0_21/pv_0_22)
        let pool = ops[2];
        assert_eq!(
            ctx.get_attr(pool, "kernel_size")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1][..])
        );
        assert_eq!(
            ctx.get_attr(pool, "rounding_type"),
            Some(&Attribute::Opaque("FLOOR".into()))
        );
        let pool_ty = &ctx.value(ctx.op(pool).results[0]).ty;
        assert_eq!(pool_ty.shape.raw(), &[1, 64, 8, 1]);
        // the in-PC of the wrap: dst (1,2,3,0), mem_perm (1,0,2,3) —
        // the dump's pv_0_20
        let in_pc = ops[0];
        let dst = mem_permute_dst_order(&ctx, in_pc).unwrap();
        assert_eq!(
            (0..4).map(|i| dst.dim_at(i).unwrap().0).collect::<Vec<_>>(),
            vec![1, 2, 3, 0]
        );
        let mp = mem_permute_mem_perm(&ctx, in_pc).unwrap();
        assert_eq!(
            (0..4).map(|i| mp.dim_at(i).unwrap().0).collect::<Vec<_>>(),
            vec![1, 0, 2, 3]
        );
        // the chain's output type round-trips to the MP's output
        let last = ops[4];
        assert_eq!(
            ctx.value(ctx.op(last).results[0]).ty.shape.raw(),
            &[64, 8, 1, 1]
        );
    }

    /// The LFM prefill lm_head sibling form (round 20): a
    /// [1,2048,4,4] NCHW->NHWC MemPermute (the ReduceSum input reorder)
    /// converts to a PermuteQuantize in the wave-1 sweep — the
    /// duplicated-PQ class the :342 CSE then folds.
    #[test]
    fn reorder_like_mem_permute_becomes_permute_quantize() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let mp = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![ty(vec![1, 2048, 4, 4], "NCHW")],
                body,
            );
            b.ctx()
                .set_attr(x, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            let xv = b.ctx().op(x).results[0];
            let mp = b.create(
                OpName::new("IE", "MemPermute"),
                vec![xv],
                vec![ty(vec![1, 2048, 4, 4], "NHWC")],
                body,
            );
            b.ctx()
                .set_attr(mp, "dst_order", Attribute::Opaque("NHWC".into()));
            b.ctx()
                .set_attr(mp, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
            let mv = b.ctx().op(mp).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
            mp
        };
        let _ = mp;
        let mut pass = ConvertMemPermuteToOpPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // the MemPermute is gone; a PermuteQuantize carries the band
        let mut saw_mp = false;
        let mut saw_pq = false;
        for op in ctx.walk_block(body) {
            if ctx.op(op).name == OpName::new("IE", "MemPermute") {
                saw_mp = true;
            }
        }
        assert!(!saw_mp, "the MemPermute is consumed");
        for op in ctx.walk_block(body) {
            if ctx.op(op).name == OpName::new("IE", "PermuteQuantize") {
                saw_pq = true;
                assert_eq!(
                    ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec(),
                    vec![1, 2048, 4, 4]
                );
                assert_eq!(
                    ctx.value(ctx.op(op).results[0]).ty.order.to_permutation()[3],
                    crate::vpux::ir::types::Dim(1)
                );
                assert_eq!(
                    ctx.get_attr(op, "mem_perm"),
                    Some(&Attribute::Opaque("[0, 2, 3, 1]".into())),
                    "the mem_perm keeps the array spelling the [227]-created PQs carry"
                );
            }
        }
        assert!(saw_pq);
    }
}
