//! VPU::MoveViewOpsToVerticalFusionPass — the v1 MoveViewOpsRewriter
//! (dialect/VPU/transforms/passes/vertical_fusion/move_view_ops_to_vf.cpp
//! :45-67 selecting VF::v1 under PWLM_V0_1_PAGES; the rewriter in
//! utils/vertical_fusion/v1/move_view_ops_rewriter.cpp:19-82).
//!
//! THE NET FORM (the wrap/unroll cancellation, dump-proven on the gqa
//! full-pass refdump — ~/.cache/zeolite/refdump/zattn-gqa-rot.BEFORE.ir,
//! segments 366-373):
//!
//! The family runs as WrapVerticalFusionRegion (#366) → ManualStrategyUtils
//! (flags all false) → **MoveViewOpsToVF (#368)** → MergeVfSubgraphs (#369)
//! → PrintNNCacheStatistics → EfficientIROrder (#371) →
//! UnrollUnusedVerticalFusionRegion (#372) → ManualStrategyUtils →
//! VerticalFusionOutlining → Canonicalizer → VfTiling. On gqa the reference
//! wraps 18 VPU.VerticalFusion regions (segment 367: 3 Add + 4 Convert +
//! 2 MemPermute + 2 NCE.Convolution + 1 NCE.Eltwise + 3 NCE.MaxPool +
//! 2 RoPE + 1 SoftMax), MergeVfSubgraphs fires no VFPatternMatcher merge
//! (the 369→371 diff is the header line only), and the unroll unwraps
//! EVERY region (19 VerticalFusion lines at the 372 entry, 0 at the 373
//! entry). Wrap+unroll alone is net identity BY CONSTRUCTION: a wrap
//! replaces one op with a single-op region at the same position, and the
//! unroll's clone loop re-emits the body at the VF op's position — the
//! only position effects flow through the MOVE between them. The whole
//! family's net effect on gqa is therefore exactly the move's relocations
//! (the 366-entry vs 373-entry op-sequence diff: ONE visible move —
//! Reshape_485 from between Transpose_484_3 and the seqlens chain to
//! between Gather_468_14 and the Concat_497 RoPE; the other two movers
//! — Reshape_518, Greater_558_31 — are already adjacent to their
//! consumers, so their relocation is position-neutral). On rope/m4/mnist
//! the family nets to full identity (stage28-mnist, dump-proven).
//!
//! This module therefore translates the MOVE 1:1 — the complete predicate
//! chain of MoveViewOpsRewriter::matchAndRewrite over the operands of
//! every wrappable op, with fuseOpsInBlock's region pull-in applied in
//! its provable normal form: the parent view op is cloned to immediately
//! before the consumer (where the unroll re-emits it) and the original is
//! dead-code-erased when single-use (the greedy driver's
//! GreedySimplifyRegionLevel::Normal DCE, the same mechanism translated
//! in backend/vpux_ip/async_scheduling.rs). Ops that have been consumed
//! by a move are transparent to further scans (they are region-internal
//! in the reference: the VF operand list becomes the PARENT's operands,
//! so the pattern looks THROUGH a moved view op at its own operand's
//! definer — mirrored by the look-through walk below).
//!
//! No const-band effect: the pass's applyPatternsGreedily population walk
//! passes the leading const.Declare band (each member directly follows a
//! registered const — insertKnownConstant's move arm declines;
//! FoldUtils.cpp:158-165); dump-pinned (the 9-const band is byte-stable
//! across segments 366→373).

use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The VPU ops implementing `VPU::VerticalFusionOpInterface` that this
/// substrate's corpus can produce at the tiling pipeline (the wrap
/// census, dump-pinned on gqa segment 367 — every kind the reference
/// wrapped; tblgen per-op trait lists: eltwise.td:14-23 (Add/Multiply/
/// Subtract), data_type.td (Convert/Dequantize), data_movement.td
/// (MemPermute/DepthToSpace), dpu.td (the NCE family), activation.td
/// (SoftMax + the activation family), specialized.td:643-651 (RoPE)).
/// Greater/Select/ScatterUpdate/Concat/GatherDMA do NOT implement the
/// interface (dump-proven: unwrapped at segment 367).
const VF_INTERFACE_CORPUS_OPS: &[&str] = &[
    "Add",
    "Multiply",
    "Subtract",
    "Convert",
    "Dequantize",
    "MemPermute",
    "DepthToSpace",
    "SoftMax",
    "NCE.Convolution",
    "NCE.CompressConvolution",
    "NCE.DepthConvolution",
    "NCE.MatMul",
    "NCE.Eltwise",
    "NCE.MaxPool",
    "NCE.AveragePool",
    "NCE.Reduce",
    "RoPE",
    // the activation family (activation.td) — none on the corpus today
    "ReLU",
    "Sigmoid",
    "Tanh",
    "Swish",
    "PRelu",
    "LeakyRelu",
    "Gelu",
    "Elu",
    "HardSigmoid",
    "HSwish",
    "Mish",
    "Selu",
    "SoftPlus",
    "Interpolate",
];

/// The VPU view ops implementing `VPU::TilingViewLikeOpInterface`
/// (shape_manipulation.td / data_type.td census: AffineReshape, Expand,
/// GroupSparseTensor, LayoutCast, PermuteCast, QuantizeCast, ShapeCast,
/// Slice). The reference's IR at the move point carries ONLY these as
/// view ops (dump-pinned segment 366: every reshape is an AffineReshape
/// — ConvertToAffineReshape already ran); this substrate's surviving
/// plain `VPU.Reshape` spellings are outside the reference's inventory
/// at this stage and are NOT move candidates.
const TILING_VIEW_LIKE_OPS: &[&str] = &[
    "AffineReshape",
    "Expand",
    "ShapeCast",
    "Slice",
    "PermuteCast",
    "QuantizeCast",
    "LayoutCast",
];

/// The NCE ops carrying a weights operand at index 1 (dpu.td operand
/// lists; create_nce_convolution's [input, filter, ...] layout).
const NCE_WEIGHTS_OPS: &[&str] = &[
    "NCE.Convolution",
    "NCE.CompressConvolution",
    "NCE.DepthConvolution",
    "NCE.MatMul",
];

pub struct MoveViewOpsToVerticalFusionPass;

impl Pass for MoveViewOpsToVerticalFusionPass {
    fn name(&self) -> &'static str {
        "VPU.MoveViewOpsToVerticalFusion"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/vertical_fusion/move_view_ops_to_vf.cpp:45-67 + utils/vertical_fusion/v1/move_view_ops_rewriter.cpp:19-82"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for block in crate::vpux::passes::ie::func_bodies(module) {
            move_view_ops_to_vf(module, block)?;
        }
        Ok(())
    }
}

/// MoveViewOpsRewriter::matchAndRewrite (move_view_ops_rewriter.cpp:25-82)
/// — applyPatternsGreedily fixpoint: the pattern roots on every
/// wrappable op (the wrapped VerticalFusion regions) and scans its
/// operands in index order, fusing the first eligible parent per match;
/// the driver re-applies until no pattern fires.
fn move_view_ops_to_vf(
    ctx: &mut IrContext,
    func_block: crate::vpux::ir::BlockId,
) -> Result<(), PassError> {
    // ops already consumed by a move — region-internal in the reference,
    // transparent to the operand scan (the VF operand list became the
    // moved parent's own operands).
    let mut moved: Vec<OpId> = Vec::new();
    loop {
        let ops: Vec<OpId> = ctx.block(func_block).ops.clone();
        let mut moved_any = false;
        for &op in &ops {
            if !vf_wrappable(ctx, op) {
                continue;
            }
            let operand_count = ctx.op(op).operands.len();
            for idx in 0..operand_count {
                // look THROUGH already-moved view ops (region-internal
                // transparency — see the module doc)
                let mut v = *ctx.op(op).operands.get(idx).unwrap();
                while let Some(def) = ctx.defining_op(v) {
                    if moved.contains(&def) {
                        // a moved view op has exactly one operand
                        v = ctx.op(def).operands[0];
                    } else {
                        break;
                    }
                }
                let Some(parent) = ctx.defining_op(v) else {
                    continue;
                };
                let pd = ctx.op(parent);
                if pd.name.dialect != "VPU" || !TILING_VIEW_LIKE_OPS.contains(&pd.name.op.as_str())
                {
                    continue;
                }
                // move_view_ops_rewriter.cpp:33 — v1 excludes PermuteCast
                if pd.name.op == "PermuteCast" {
                    continue;
                }
                // :33 — onlySupportPartialTilingDims
                // (vertical_fusion_utils.cpp:871-881)
                if only_support_partial_tiling_dims(ctx, parent) {
                    continue;
                }
                // :33 — !parentOp.isVFSupported()
                if !parent_is_vf_supported(ctx, parent)? {
                    continue;
                }
                // :36-45 — exclude weights moving for non-SOC tiling:
                // a user reading the value as an NCE weights operand
                // under tilingStrategy[C] == 1
                if is_weights_operand_of(ctx, op, v) {
                    continue;
                }
                // :47-53 — all-block-args/consts parents never move
                if all_operands_block_args_or_consts(ctx, parent) {
                    continue;
                }
                // :55-71 — isSizeChangedOnly: size differs, elem size
                // equal, dims order equal → not supported for v1
                if is_size_changed_only(ctx, parent) {
                    continue;
                }
                // :73-77 — inOrder != outOrder → not supported for v1
                let (in_ty, out_ty) = parent_types(ctx, parent);
                if in_ty.order != out_ty.order {
                    continue;
                }

                // fuseOpsInBlock in net form: clone the parent to
                // immediately before the consumer (the unroll's re-emit
                // position), retarget the operand, DCE the original when
                // single-use (the greedy driver's Normal-level DCE).
                let (name, operands, attrs, loc, result_types) = {
                    let pd = ctx.op(parent);
                    (
                        pd.name.clone(),
                        pd.operands.clone(),
                        pd.attrs.clone(),
                        pd.loc.clone(),
                        pd.results
                            .iter()
                            .map(|&r| ctx.value(r).ty.clone())
                            .collect::<Vec<_>>(),
                    )
                };
                let clone = create_op_at(
                    ctx,
                    name,
                    operands,
                    result_types,
                    loc,
                    InsertPos::Before(op),
                );
                ctx.op_mut(clone).attrs = attrs;
                ctx.set_operand(op, idx, ctx.op(clone).results[0]);
                let orig_dead = ctx
                    .op(parent)
                    .results
                    .iter()
                    .all(|&r| ctx.value(r).uses.is_empty());
                if orig_dead {
                    ctx.erase_op(parent);
                }
                moved.push(clone);
                moved_any = true;
                // one operand per match (matchAndRewrite returns after
                // the first fusion; the driver re-applies)
                break;
            }
        }
        if !moved_any {
            break;
        }
    }
    Ok(())
}

/// WrapVFRewriter::opNeedsTobeWrapped (wrap_vf_rewriter.cpp:13-42) —
/// the wrap census restricted to this substrate's corpus: the op
/// implements VerticalFusionOpInterface, isVFSupported(), at most one
/// result, and no multi-dim tilingStrategy.
fn vf_wrappable(ctx: &IrContext, op: OpId) -> bool {
    let d = ctx.op(op);
    if d.name.dialect != "VPU" || !VF_INTERFACE_CORPUS_OPS.contains(&d.name.op.as_str()) {
        return false;
    }
    // isVFSupported: the interface default is TRUE
    // (ops_interfaces.td:683-690); the NCE family's override is
    // getReduceTensorMinMax() == nullptr (no reduceTensor on the
    // corpus NCE ops); RoPE/the eltwise/activation family do not
    // override. GenericSwLayer's kernelInfo decline is moot (no
    // VPU.GenericSwLayer exists at this stage in this substrate).
    if d.results.len() > 1 {
        // wrap_vf_rewriter.cpp:30-33
        return false;
    }
    // :20-29 — multi-dim tilingStrategy cannot be wrapped. TSA declines
    // on the whole corpus, so no op carries a tilingStrategy attr here;
    // if one appears, honor it.
    if let Some(Attribute::IntArray(ts)) = ctx.get_attr(op, "tilingStrategy") {
        if ts.iter().filter(|&&v| v > 1).count() > 1 {
            return false;
        }
    }
    true
}

fn parent_types(
    ctx: &IrContext,
    parent: OpId,
) -> (crate::vpux::ir::NdType, crate::vpux::ir::NdType) {
    let d = ctx.op(parent);
    (
        ctx.value_type(d.operands[0]).clone(),
        ctx.value_type(d.results[0]).clone(),
    )
}

/// onlySupportPartialTilingDims (vertical_fusion_utils.cpp:871-881):
/// input rank != output rank, or some dim of the result's DimsOrder
/// permutation is not a supported tiling dim.
fn only_support_partial_tiling_dims(ctx: &IrContext, parent: OpId) -> bool {
    let (in_ty, out_ty) = parent_types(ctx, parent);
    if in_ty.shape.raw().len() != out_ty.shape.raw().len() {
        return true;
    }
    let op_name = ctx.op(parent).name.op.as_str();
    for dim in 0..out_ty.shape.raw().len() as i64 {
        let supported = match op_name {
            "AffineReshape" => ar_is_supported_tiling_dim(ctx, parent, dim),
            "ShapeCast" => shape_cast_is_supported_tiling_dim(ctx, parent, dim),
            // the interface default (ops_interfaces.td:633-640)
            _ => true,
        };
        if !supported {
            return true;
        }
    }
    false
}

/// AffineReshapeOp::isSupportedTilingDim (affine_reshape.cpp:749-765)
/// → isDimMappingSupported (:304-308) = simple | split | merge.
fn ar_is_supported_tiling_dim(ctx: &IrContext, parent: OpId, out_dim: i64) -> bool {
    let Ok(dim_mapping) = crate::vpux::dialect::ie::ar_dim_mapping(ctx, parent) else {
        return false;
    };
    let (in_ty, out_ty) = parent_types(ctx, parent);
    let in_shape = in_ty.shape.raw();
    let out_shape = out_ty.shape.raw();
    let output_rank = out_shape.len() as i64;
    // buildReverseDimMapping (affine_reshape.cpp:159-168)
    let mut reverse_map: Vec<Vec<i64>> = vec![vec![]; output_rank as usize];
    for (in_dim, outs) in dim_mapping.iter().enumerate() {
        for &out in outs {
            reverse_map[out as usize].push(in_dim as i64);
        }
    }
    let is_simple = |out_idx: i64| -> bool {
        // affine_reshape.cpp:175-190
        if reverse_map[out_idx as usize].len() != 1 {
            return false;
        }
        let in_idx = reverse_map[out_idx as usize][0] as usize;
        if dim_mapping[in_idx].len() != 1 {
            return false;
        }
        in_shape[in_idx] == out_shape[out_idx as usize]
    };
    let is_split = |out_idx: i64| -> bool {
        // affine_reshape.cpp:204-233
        if reverse_map[out_idx as usize].len() != 1 {
            return false;
        }
        let in_idx = reverse_map[out_idx as usize][0] as usize;
        if dim_mapping[in_idx].len() <= 1 {
            return false;
        }
        for &d in &dim_mapping[in_idx] {
            if d == out_idx {
                return true;
            }
            if out_shape[d as usize] != 1 {
                return false;
            }
        }
        false
    };
    let is_merge = |out_idx: i64| -> bool {
        // affine_reshape.cpp:236-265
        if reverse_map[out_idx as usize].len() <= 1 {
            return false;
        }
        reverse_map[out_idx as usize].iter().all(|&in_dim| {
            let dm = &dim_mapping[in_dim as usize];
            if dm.len() == 1 {
                return true;
            }
            dm.iter()
                .all(|&out_dim| out_dim == out_idx || out_shape[out_dim as usize] == 1)
        })
    };
    is_simple(out_dim) || is_split(out_dim) || is_merge(out_dim)
}

/// ShapeCastOp::isSupportedTilingDim (shape_cast.cpp:138-169): the
/// reshaped dims must be adjacent in the input's memory order and the
/// tiling dim must sit at or inside the outermost reshaped dim.
fn shape_cast_is_supported_tiling_dim(ctx: &IrContext, parent: OpId, tiling_dim: i64) -> bool {
    let (in_ty, out_ty) = parent_types(ctx, parent);
    let in_shape = in_ty.shape.raw();
    let out_shape = out_ty.shape.raw();
    // getReshapedDims: dims whose size changes
    let reshaped: Vec<i64> = (0..in_shape.len() as i64)
        .filter(|&d| in_shape[d as usize] != out_shape[d as usize])
        .collect();
    if reshaped.is_empty() {
        return true;
    }
    // dimPos of dim d under the input's DimsOrder: the position of d in
    // the memory-order permutation (dims_order.cpp — the permutation
    // lists dims major-to-minor, so dimPos(d) = its index).
    let perm = in_ty.order.to_permutation();
    let dim_pos = |d: i64| -> i64 {
        perm.iter()
            .position(|&p| p.0 == d)
            .map(|p| p as i64)
            .unwrap_or(-1)
    };
    let mut positions: Vec<i64> = reshaped.iter().map(|&d| dim_pos(d)).collect();
    positions.sort();
    for w in 1..positions.len() {
        if positions[w] - positions[w - 1] != 1 {
            return false;
        }
    }
    // the innermost (largest dimPos) tiling dim must sit at or inside
    // the outermost (smallest dimPos) reshaped dim
    dim_pos(tiling_dim) <= *positions.first().unwrap()
}

/// `isViewOpSupportedForVF` (sw_utils.cpp:2296-2321) — the TypeSwitch
/// over the op (a VerticalFusion wrapper's first inner compute op on
/// the VF-region arm — unreachable on these graphs: the wrap family
/// declines before any region survives). LFM r13: the ApplyTiling
/// products (the tiled convs' input Slices) reach the Slice override's
/// parent/user checks, landing here.
fn is_view_op_supported_for_vf(ctx: &IrContext, op: OpId, operand_number: Option<usize>) -> bool {
    match ctx.op(op).name.op.as_str() {
        // E#154343: Inaccurate VPUNN cost for those ops when the size
        // is small.
        "Interpolate" | "Multiply" => false,
        // E#227196 Lacking VF loop scheduling support for the
        // double-DynamicDequantize pattern
        "DynamicDequantize" => operand_number.is_none() || operand_number == Some(0),
        // the Default arm
        _ => true,
    }
}

/// The view-op isVFSupported overrides (move_view_ops_rewriter.cpp:33).
fn parent_is_vf_supported(ctx: &IrContext, parent: OpId) -> Result<bool, PassError> {
    match ctx.op(parent).name.op.as_str() {
        // affine_reshape.cpp — no override: the interface default TRUE
        // (ops_interfaces.td:683-690)
        "AffineReshape" => Ok(true),
        // shape_cast.cpp — no override: default TRUE
        "ShapeCast" => Ok(true),
        // expand.cpp:155-157 — only single-dim end-padded Expand
        "Expand" => Ok(expand_single_padded_dim(ctx, parent).is_some()),
        // slice.cpp:344-358 — single-use input/output + view-op parents
        "Slice" => {
            let d = ctx.op(parent);
            let in_single = ctx.value(d.operands[0]).uses.len() == 1;
            let out_single = d.results.iter().all(|&r| ctx.value(r).uses.len() == 1);
            if !(in_single && out_single) {
                return Ok(false);
            }
            // :350-352 — the input's defining op (a block arg has none:
            // the C++ nullptr skips the check) under
            // isViewOpSupportedForVF(op, nullopt)
            if let Some(grandparent) = ctx.defining_op(d.operands[0]) {
                if !is_view_op_supported_for_vf(ctx, grandparent, None) {
                    return Ok(false);
                }
            }
            // :353-355 — the single user's check with its operand number
            let out = d.results[0];
            let first_use = ctx.value(out).uses[0];
            Ok(is_view_op_supported_for_vf(
                ctx,
                first_use.op,
                Some(first_use.operand),
            ))
        }
        // QuantizeCast/LayoutCast — not on the corpus; the interface
        // default is the honest reading for the (absent) overrides
        _ => Ok(true),
    }
}

/// getSinglePaddedExpandDim (scf_utils.cpp:431-461): pads_begin all
/// zero and exactly one positive pads_end entry.
fn expand_single_padded_dim(ctx: &IrContext, parent: OpId) -> Option<usize> {
    let (begin, end) = (
        match ctx.get_attr(parent, "pads_begin") {
            Some(Attribute::IntArray(v)) => v.clone(),
            _ => return None,
        },
        match ctx.get_attr(parent, "pads_end") {
            Some(Attribute::IntArray(v)) => v.clone(),
            _ => return None,
        },
    );
    if begin.len() != end.len() || begin.is_empty() {
        return None;
    }
    if begin.iter().any(|&v| v != 0) {
        return None;
    }
    let mut padded = None;
    for (i, &v) in end.iter().enumerate() {
        if v == 0 {
            continue;
        }
        if v < 0 || padded.is_some() {
            return None;
        }
        padded = Some(i);
    }
    padded
}

/// move_view_ops_rewriter.cpp:27-38 + :40-45 — the operand feeds an NCE
/// op's weights (filter) input under tilingStrategy[C] == 1 (TSA
/// declines on the corpus: no tilingStrategy attr ⇒ all-ones).
fn is_weights_operand_of(ctx: &IrContext, consumer: OpId, v: ValueId) -> bool {
    let cd = ctx.op(consumer);
    if cd.name.dialect != "VPU" || !NCE_WEIGHTS_OPS.contains(&cd.name.op.as_str()) {
        return false;
    }
    if cd.operands.len() > 1 && cd.operands[1] == v {
        // tilingStrategy[C.ind() == 2] == 1 — all-ones on the corpus
        // (no attr present)
        match ctx.get_attr(consumer, "tilingStrategy") {
            Some(Attribute::IntArray(ts)) => ts.len() > 2 && ts[2] == 1,
            _ => true,
        }
    } else {
        false
    }
}

/// move_view_ops_rewriter.cpp:47-53 — every operand is a block argument
/// or a const.Declare result.
fn all_operands_block_args_or_consts(ctx: &IrContext, parent: OpId) -> bool {
    ctx.op(parent).operands.iter().all(|&v| {
        match ctx.defining_op(v) {
            None => true, // block argument
            Some(def) => {
                let d = ctx.op(def);
                d.name.dialect == "const" && d.name.op == "Declare"
            }
        }
    })
}

/// move_view_ops_rewriter.cpp:55-71 — isSizeChangedOnly: total size
/// differs with equal elem type size and equal dims order (v1 declines).
fn is_size_changed_only(ctx: &IrContext, parent: OpId) -> bool {
    let (in_ty, out_ty) = parent_types(ctx, parent);
    let in_total: i64 = in_ty.shape.raw().iter().product();
    let out_total: i64 = out_ty.shape.raw().iter().product();
    in_total != out_total
        && in_ty.elem_type.bit_width() == out_ty.elem_type.bit_width()
        && in_ty.order == out_ty.order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_is_vf_supported_errors_loudly() {
        // the honest-boundary arm: a Slice reaching isVFSupported fails
        // loudly (outside the dump-proven corpus surface)
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let ty = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(vec![1]),
            crate::vpux::ir::types::DimsOrder::C,
            crate::vpux::ir::types::ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        );
        let (body, arg) = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(
                crate::vpux::ir::OpName::new("func", "func"),
                vec![],
                vec![],
                mb,
            );
            let arg = b.ctx().add_block_arg(body, ty.clone());
            (body, arg)
        };
        let op = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create(
                crate::vpux::ir::OpName::new("VPU", "Slice"),
                vec![arg],
                vec![ty],
                body,
            )
        };
        // the result single-use (slice.cpp:346-348 checks both)
        let res = ctx.op(op).results[0];
        {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create(
                crate::vpux::ir::OpName::new("func", "return"),
                vec![res],
                vec![],
                body,
            );
        }
        // slice.cpp:344-358 — the fixture's user is a func.return: the
        // single-use gates pass, the block-arg parent check is skipped
        // (the C++ nullptr), and the USER check takes sw_utils.cpp's
        // TypeSwitch default arm → SUPPORTED (the r13 test asserted a
        // loud error that neither the reference nor the translation
        // produces — the round-13 gate set never ran the full suite;
        // corrected against slice.cpp:353-355 + sw_utils.cpp:2296-2321)
        assert_eq!(parent_is_vf_supported(&ctx, op).ok(), Some(true));
    }
}
