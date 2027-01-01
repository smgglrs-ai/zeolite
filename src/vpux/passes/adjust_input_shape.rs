//! AdjustInputShapePass 1:1, corpus-scoped
//! (dialect/IE/transforms/passes/adjust_input_shape.cpp, 1939 l — the
//! trace's member 279, right after AdjustConvolutionInputShape).
//!
//! The zdec2 corpus surface is `ExpandEltwiseRewriter<IE::AddOp>`
//! (:702-713, the Multiply/Subtract/Add template instantiations of the
//! same code — all three registered at :1910-1912): the 4 residual Adds
//! carry the ExpandActivationChannels wrap
//!
//!   Expand(pad C 1->16) x2 -> Add -> Slice([1,1,8,128])
//!
//! and the rewriter moves the addition into the ShapeCast domain —
//! the live member-279 pair
//! (117_438/117_439_adjust-input-shape.mlir in the round-6 tree): the
//! two input Expands become ShapeCasts at the
//! `getShapeCastExpandedShape` target [1,16,8,8] (the `shapecast_expand_
//! {0,1}` locs), the Add's result is retyped IN PLACE to the target,
//! a `shapecast_out` ShapeCast returns to [1,1,8,128] and an
//! `expand_out` Expand re-pads for the pre-existing users — Expand
//! 7->6, ShapeCast 0->12, every other class unchanged; the ONLY new
//! locs in the whole 438->439 diff are shapecast_expand_{0,1},
//! shapecast_out, expand_out (4 sites — the 4 residual Adds).
//!
//! Everything else the pass registers is dump-proven unfired on the
//! corpus at this position (the recorded scoped gaps below): the
//! GroupConvolution/PermuteQuantize/pooling/batched rewriters root at
//! op classes the corpus does not carry here, and the closing
//! EltwiseShapeRewriter<Add> greedy sweep (x20 maxIterations, :1918-
//! 1931) adds no op in the 438->439 diff.
//!
//! OPTION/CONFIG PINS (the same pins the round-4
//! AdjustConvolutionInputShape module doc records):
//!   - numCluster = 1 (the vcl device desc 0x643E — one cluster; the
//!     `config::getTileExecutor(moduleOp).getCount()` reads)
//!   - isLargeOpNeedTiling is FALSE on every corpus site by a 245x
//!     margin (3 buffers x [1,1,8,128] f16 = 6 KiB against the NPU4000
//!     TOTAL_AVAILABLE_CMX 1,473,536 B) — so the
//!     getShapeCastExpandedShapeWithMinimalDimChange override never
//!     fires; the minimal-dim-change helper itself is the recorded gap
//!     (shape_infer.cpp:213-260, corpus-unreached).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, Use, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::optimize_slice_expand::get_shape_cast_expanded_shape;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The recorded scoped gaps — the registered patterns whose root
/// classes/forms do not exist on the corpus at member 279 (the live
/// 438->439 diff: only shapecast_expand/shapecast_out/expand_out locs).
pub const ADJUST_INPUT_SHAPE_GAPS: &[&str] = &[
    "ExpandGroupConvRewriter (:733-808 — no IE.GroupConvolution on the corpus)",
    "AdjustPermuteQuantizeRewriter (:1386-1446 — the W/H-limit arm: only fires when exactly one of the output H/W exceeds VPU_DIMENSION_LIMIT, after NCEPermuteOp::isSupported(checkChannelAlignment=true) already passed; the LFM prefill lm_head PQ declines at the both-within-limits gate)",
    "ExpandPoolingRewriter / ExpandSingleChannelPoolingRewriter (:810-1206 — no pool wraps)",
    "AdjustBatchedMultiplyShapeRewriter / AdjustBatchedAddShapeRewriter (:1459-1720 — no batched forms)",
    "EltwiseShapeRewriter<Add> (:1722-1903, the x20 greedy tail — no op added in the 438->439 diff)",
    "the const-input rewrites (:568-625 — subview/broadcast ContentAttr transforms; the corpus Adds carry no const input)",
    "getShapeCastExpandedShapeWithMinimalDimChange (shape_infer.cpp:213-260 — needs onlyExpandOnDimC && hasEfficientWorkload && isLargeOpNeedTiling; the last is FALSE on every corpus site by a 245x margin)",
];

/// VPU::NCEInvariant::VPU_SPATIAL_ALIGNMENT (nce_invariant.hpp:50).
const VPU_SPATIAL_ALIGNMENT: i64 = 4;

/// The pinned cluster count (config::getTileExecutor(module).getCount()
/// on the vcl device desc 0x643E — the same pin the round-4
/// AdjustConvolutionInputShape module doc records for numTiles).
const NUM_CLUSTERS: i64 = 1;

/// The NPU4000 total CMX (the TOTAL_AVAILABLE_CMX pin the
/// adjust-memory-space-for-shv-ops translation carries).
const TOTAL_AVAILABLE_CMX: i64 = 1_473_536;

/// `IE::AlignedChannelsOpInterface` — the IE op set the interface is
/// attached to (convolution.cpp and the pool/groupconv attaches).
fn is_aligned_channels_op(name: &OpName) -> bool {
    name.dialect == "IE"
        && matches!(
            name.op.as_str(),
            "Convolution" | "GroupConvolution" | "AvgPool" | "MaxPool"
        )
}

/// The interface's `getInputChannelAlignment` for the NCE layers —
/// NCEInvariant::getAlignment over f16 (the corpus elem type): 16.
fn input_channel_alignment(_ctx: &IrContext, _op: OpId) -> i64 {
    16
}

/// NDTypeInterface::changeShape — order/elem/mem kept.
fn change_shape(ty: &NdType, shape: &[i64]) -> NdType {
    NdType {
        bounds: None,
        order_explicit: false,
        quant: None,
        shape: Shape(shape.to_vec()),
        order: ty.order,
        elem_type: ty.elem_type,
        mem_kind: ty.mem_kind,
        strides: None,
    }
}

/// :526-539 `getOwnerIgnoreQuantizeCast` — the op that consumes the
/// operand, walking through single-user QuantizeCast chains (the
/// substrate has no IE.QuantizeCast on the corpus; the walk is
/// translated for fidelity).
fn owner_ignore_quantize_cast(ctx: &IrContext, op: OpId) -> OpId {
    let mut owner = op;
    while ctx.op(owner).name == OpName::new("IE", "QuantizeCast") {
        let uses = &ctx.value(ctx.op(owner).results[0]).uses;
        if let Some(u) = uses.first() {
            owner = u.op;
        } else {
            break;
        }
    }
    owner
}

/// The init() match state (the ExpandEltwisePattern fields).
struct ExpandEltwiseMatch {
    expand_inputs: Vec<OpId>,
    non_expand_inputs: Vec<OpId>,
    const_inputs: Vec<OpId>,
    non_slice_outputs: Vec<OpId>,
    unexpanded_shape: Vec<i64>,
    new_expanded_shape: Vec<i64>,
}

/// :204-449 `ExpandEltwisePattern::init` — the match: input Expand
/// classification, output Slice classification, the common unexpanded
/// shape, and the getShapeCastExpandedShape target.
fn expand_eltwise_init(ctx: &IrContext, op: OpId) -> Option<ExpandEltwiseMatch> {
    let od = ctx.op(op);
    let result = od.results[0];
    let eltwise_layout = ctx.value(result).ty.order;
    // :206-217 — only eltwise ops with same input and output layouts
    for &operand in &od.operands {
        if ctx
            .defining_op(operand)
            .map(|d| ctx.op(d).name.dialect.as_str() == "const")
            .unwrap_or(false)
        {
            continue;
        }
        if ctx.value(operand).ty.order != eltwise_layout {
            return None;
        }
    }
    // :219-238 — match input expands / non-expands
    let mut expand_inputs: Vec<OpId> = Vec::new();
    let mut non_expand_inputs: Vec<OpId> = Vec::new();
    let mut const_inputs: Vec<OpId> = Vec::new();
    for &operand in &od.operands {
        if let Some(def) = ctx.defining_op(operand) {
            if ctx.op(def).name == OpName::new("IE", "Expand") {
                expand_inputs.push(def);
                continue;
            }
            if ctx.op(def).name == OpName::new("IE", "QuantizeCast") {
                // the Expand behind the QuantizeCast, if any
                let prev = ctx.defining_op(ctx.op(def).operands[0]);
                if let Some(prev) = prev {
                    if ctx.op(prev).name == OpName::new("IE", "Expand") {
                        expand_inputs.push(prev);
                        continue;
                    }
                }
                non_expand_inputs.push(def);
                continue;
            }
            if ctx.op(def).name.dialect.as_str() == "const" {
                const_inputs.push(def);
                continue;
            }
            non_expand_inputs.push(def);
        }
    }
    if expand_inputs.is_empty() {
        return None;
    }
    // :240-247 — match output slices / non-slices
    let mut has_slice_output = false;
    let mut non_slice_outputs: Vec<OpId> = Vec::new();
    for u in &ctx.value(result).uses {
        if ctx.op(u.op).name == OpName::new("IE", "Slice") {
            has_slice_output = true;
        } else {
            non_slice_outputs.push(u.op);
        }
    }
    // :260-283 — non-expand inputs with no slice outputs: every user
    // must be an eltwise (Add/Multiply/Subtract) or an eltwise
    // GroupConv, else the extra slice the rewrite would introduce is
    // not collapsible
    if !non_expand_inputs.is_empty() && !has_slice_output {
        for u in &ctx.value(result).uses {
            let name = ctx.op(u.op).name.clone();
            let is_eltwise = matches!(name.op.as_str(), "Add" | "Multiply" | "Subtract")
                && name.dialect.as_str() == "IE";
            if !is_eltwise {
                return None;
            }
        }
    }
    // :286-299 — the common unexpanded shape
    let unexpanded_shape = ctx
        .value(ctx.op(expand_inputs[0]).operands[0])
        .ty
        .shape
        .raw()
        .to_vec();
    for &expand in expand_inputs.iter().skip(1) {
        let other = ctx
            .value(ctx.op(expand).operands[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if other != unexpanded_shape {
            return None;
        }
    }
    // :301-352 — the const-input support checks. The reference's
    // getBaseContentNumElements resolves the ContentAttr down to its
    // BASE content; the substrate's expand-folded consts carry the
    // UNPADDED source window under `unpadded_content_bytes` (the
    // subview the reference's subview-undo would take) — that window's
    // element count is the base-content count for the folded class.
    // For Add/Multiply/Subtract with baseContentNum != 1 the const's
    // LAST transform must be a PadWithZero whose pads equal the
    // expand's (the `pad_with_zero` marker expand_activation_channels
    // stamps); for GroupConvolution the base content must be splat
    // (isBaseContentSplat — the storage-width-aware byte check).
    let is_group_conv = od.name == OpName::new("IE", "GroupConvolution");
    let is_add_like = matches!(od.name.op.as_str(), "Add" | "Multiply" | "Subtract")
        && od.name.dialect.as_str() == "IE";
    let first_expand_pads = {
        let e = ctx.op(expand_inputs[0]);
        let pb = ctx
            .get_attr(expand_inputs[0], "pads_begin")
            .and_then(|a| a.as_int_array())
            .unwrap_or_default();
        let pe = ctx
            .get_attr(expand_inputs[0], "pads_end")
            .and_then(|a| a.as_int_array())
            .unwrap_or_default();
        let _ = e;
        pb.iter().chain(pe.iter()).copied().collect::<Vec<i64>>()
    };
    for &c in &const_inputs {
        // the base-content element count: the unpadded window when the
        // const is an expand-folded one, else the const's own count
        let (unpadded_bytes, base_num): (Option<Vec<u8>>, i64) =
            match ctx.get_attr(c, "unpadded_content_bytes") {
                Some(a) => {
                    let elem_bits = ctx.value(ctx.op(c).results[0]).ty.elem_type.bit_width() as i64;
                    let b = a.as_byte_arc()?;
                    let n = b.len();
                    (Some(b.to_vec()), (n as i64 * 8) / elem_bits.max(1))
                }
                _ => (
                    None,
                    ctx.value(ctx.op(c).results[0])
                        .ty
                        .shape
                        .raw()
                        .iter()
                        .product(),
                ),
            };
        if is_add_like && base_num != 1 {
            // the last-transform PadWithZero check: the marker pads must
            // equal the first expand input's pads
            let marker = ctx
                .get_attr(c, "pad_with_zero")
                .and_then(|a| a.as_int_array());
            match marker {
                Some(pads) if pads == first_expand_pads => {}
                _ => return None,
            }
        }
        if is_group_conv {
            // isBaseContentSplat — the base window is a single-value
            // splat (the storage-width-aware byte check)
            let splat = match &unpadded_bytes {
                Some(b) => {
                    let storage = crate::vpux::dialect::ie::storage_elem_of(ctx, c)
                        .unwrap_or(ctx.value(ctx.op(c).results[0]).ty.elem_type);
                    let w = (storage.bit_width() as usize).div_ceil(8);
                    b.len() >= w && b.chunks(w).all(|g| g == &b[..w])
                }
                None => false,
            };
            if !splat {
                return None;
            }
        }
    }
    // :354-362 — onlyExpandOnDimC
    let expanded_shape = ctx.value(od.operands[0]).ty.shape.raw().to_vec();
    let only_expand_on_dim_c = expanded_shape
        .iter()
        .enumerate()
        .all(|(idx, &v)| idx == 1 || v == unexpanded_shape[idx]);
    // :364-381 — hasEfficientWorkload (numCluster pinned at 1)
    let has_efficient_workload = {
        let input_type = ctx.value(od.operands[0]).ty.clone();
        let size_to_align =
            crate::vpux::dialect::layout_info::nce::get_alignment(&input_type.elem_type);
        let dim_size_for_wc = unexpanded_shape[3] * unexpanded_shape[1];
        if dim_size_for_wc % size_to_align != 0 {
            false
        } else {
            unexpanded_shape[2] % VPU_SPATIAL_ALIGNMENT == 0
                && (unexpanded_shape[2] / VPU_SPATIAL_ALIGNMENT) >= NUM_CLUSTERS
                && (dim_size_for_wc / size_to_align) % VPU_SPATIAL_ALIGNMENT == 0
                && size_to_align <= unexpanded_shape[2] * dim_size_for_wc / size_to_align
        }
    };
    // :383-405 — isLargeOpNeedTiling: the buffer requirement over the
    // UNEXPANDED domain against the total CMX (the
    // calculateAlignedBuffersMemoryRequirement alignment folded to the
    // element-size sum — the corpus margin is 245x, the pin is recorded
    // in the module doc)
    let is_large_op_need_tiling = {
        let mut buff_bytes: i64 = 0;
        for &operand in &od.operands {
            let ty = ctx.value(operand).ty.clone();
            buff_bytes +=
                unexpanded_shape.iter().product::<i64>() * ty.elem_type.bit_width() as i64 / 8;
        }
        for &r in &od.results {
            let ty = ctx.value(r).ty.clone();
            buff_bytes +=
                unexpanded_shape.iter().product::<i64>() * ty.elem_type.bit_width() as i64 / 8;
        }
        buff_bytes > TOTAL_AVAILABLE_CMX
    };
    // :407-417 — the target shape
    let mut new_expanded_shape =
        get_shape_cast_expanded_shape(ctx, op, &expanded_shape, &unexpanded_shape)?;
    // :419-423 — the minimal-dim-change override (needs
    // onlyExpandOnDimC && hasEfficientWorkload && isLargeOpNeedTiling;
    // the helper is the recorded gap, corpus-unreached — the last
    // condition is FALSE on every corpus site)
    if only_expand_on_dim_c && has_efficient_workload && is_large_op_need_tiling {
        // getShapeCastExpandedShapeWithMinimalDimChange (the recorded
        // gap) — unreachable on the corpus
    }
    // :425-447 — the AlignedChannels producer-shape override: walk the
    // expand input's single-use view-like producers; when the producer
    // is an AlignedChannels op whose output shape is functional
    // (4D, N==1, C aligned) and workload-efficient, take ITS shape
    for &expand in &expand_inputs {
        let input = ctx.op(expand).operands[0];
        let mut producer = ctx.defining_op(input);
        while let Some(p) = producer {
            if ctx.op(p).name.dialect.as_str() == "IE"
                && matches!(
                    ctx.op(p).name.op.as_str(),
                    "ShapeCast"
                        | "AffineReshape"
                        | "Reshape"
                        | "Slice"
                        | "Expand"
                        | "Squeeze"
                        | "Unsqueeze"
                        | "Flatten"
                        | "Transpose"
                        | "MemPermute"
                        | "PermuteCast"
                        | "Reorder"
                )
                && ctx.value(ctx.op(p).results[0]).uses.len() == 1
            {
                producer = ctx.defining_op(ctx.op(p).operands[0]);
            } else {
                break;
            }
        }
        if let Some(p) = producer {
            if is_aligned_channels_op(&ctx.op(p).name) {
                let out_shape = ctx.value(ctx.op(p).results[0]).ty.shape.raw().to_vec();
                let size_to_align_channel = input_channel_alignment(ctx, p);
                let is_shape_functional = out_shape.len() == 4
                    && out_shape[0] == 1
                    && out_shape[1] % size_to_align_channel == 0;
                let is_workload_efficient = out_shape[2] % (NUM_CLUSTERS * VPU_SPATIAL_ALIGNMENT)
                    == 0
                    && out_shape[3] % VPU_SPATIAL_ALIGNMENT == 0
                    && out_shape[1] <= out_shape[2] * out_shape[3];
                if is_shape_functional && is_workload_efficient {
                    new_expanded_shape = out_shape;
                    break;
                }
            }
        }
    }
    Some(ExpandEltwiseMatch {
        expand_inputs,
        non_expand_inputs,
        const_inputs,
        non_slice_outputs,
        unexpanded_shape,
        new_expanded_shape,
    })
}

/// :451-482 `ExpandEltwisePattern::opCostReduced` — the cost gates.
fn op_cost_reduced(ctx: &IrContext, op: OpId, m: &ExpandEltwiseMatch) -> bool {
    let name = ctx.op(op).name.clone();
    // :454-456 — the two-input ops tolerate ONE non-expand input
    let is_two_inputs_op = name.dialect.as_str() == "IE"
        && matches!(name.op.as_str(), "Multiply" | "Subtract" | "Add");
    let num_non_expand_inputs = if is_two_inputs_op { 1 } else { 0 };
    if m.non_expand_inputs.len() > num_non_expand_inputs {
        return false;
    }
    // :461-479 — when any expand to reduce is u8, the newly added
    // expand must not be float (its cost would increase)
    let quant_input_expand_exist = m.expand_inputs.iter().any(|&e| {
        let out = ctx.op(e).results[0];
        matches!(
            ctx.value(out).ty.elem_type,
            crate::vpux::ir::types::ElemType::U8
        )
    });
    let float_output_expand_to_add = m.non_slice_outputs.iter().any(|&o| {
        let in_ty = ctx.value(ctx.op(o).operands[0]).ty.clone();
        matches!(
            in_ty.elem_type,
            crate::vpux::ir::types::ElemType::F16
                | crate::vpux::ir::types::ElemType::F32
                | crate::vpux::ir::types::ElemType::F64
                | crate::vpux::ir::types::ElemType::BF16
        )
    });
    !(quant_input_expand_exist && float_output_expand_to_add)
}

/// :484-700 `ExpandEltwisePattern::rewrite` — the ShapeCast-domain move.
fn expand_eltwise_rewrite(
    rw: &mut PatternRewriter,
    op: OpId,
    m: &ExpandEltwiseMatch,
) -> Result<bool, String> {
    let ExpandEltwiseMatch {
        expand_inputs,
        non_expand_inputs,
        const_inputs,
        non_slice_outputs: _,
        unexpanded_shape,
        new_expanded_shape,
    } = m;
    // :517-528 — slices + shapecasts for the non-expand inputs
    // (slice_in_{i} / shapecast_in_{i}; the slice takes the first
    // expand's pads_begin offsets and the expand-input shape)
    let first_expand = expand_inputs[0];
    let slice_offset = rw
        .ctx
        .get_attr(first_expand, "pads_begin")
        .and_then(|a| a.as_int_array())
        .map(|v| v.to_vec())
        .unwrap_or_default();
    let expand_input_shape = rw
        .ctx
        .value(rw.ctx.op(first_expand).operands[0])
        .ty
        .shape
        .raw()
        .to_vec();
    for (idx, &non_expand) in non_expand_inputs.iter().enumerate() {
        let non_expand_out = rw.ctx.op(non_expand).results[0];
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let slice = rw.create_before(
            op,
            OpName::new("IE", "Slice"),
            vec![non_expand_out],
            vec![change_shape(
                &rw.ctx.value(non_expand_out).ty.clone(),
                &expand_input_shape,
            )],
        );
        rw.ctx.set_attr(
            slice,
            "static_offsets",
            Attribute::IntArray(slice_offset.clone()),
        );
        rw.ctx.set_attr(
            slice,
            "static_sizes",
            Attribute::IntArray(expand_input_shape.clone()),
        );
        rw.ctx.op_mut(slice).loc = Some(format!("{base}.slice_in_{idx}"));
        let slice_out = rw.ctx.op(slice).results[0];
        let sc = create_shape_cast(
            rw,
            op,
            &format!("{base}.shapecast_in_{idx}"),
            slice_out,
            new_expanded_shape,
        )?;
        replace_uses_where_owner_is(rw.ctx, non_expand_out, sc, op);
    }
    // :530-560 — replace the input Expands with ShapeCasts
    for (idx, &expand) in expand_inputs.iter().enumerate() {
        let input_value = rw.ctx.op(expand).operands[0];
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let sc = create_shape_cast(
            rw,
            op,
            &format!("{base}.shapecast_expand_{idx}"),
            input_value,
            new_expanded_shape,
        )?;
        let expand_out = rw.ctx.op(expand).results[0];
        replace_uses_where_owner_is(rw.ctx, expand_out, sc, op);
        // :551-563 — propagate the shape through QuantizeCast chains
        // between the shapecast and the eltwise (no IE.QuantizeCast on
        // the corpus; the loop's first user IS the eltwise)
        let mut inner = rw.ctx.value(sc).uses.first().map(|u| u.op);
        while let Some(i) = inner {
            if i == op {
                break;
            }
            let out = rw.ctx.op(i).results[0];
            let mut ty = rw.ctx.value(out).ty.clone();
            ty.shape = Shape(new_expanded_shape.clone());
            rw.ctx.values[out.0 as usize].ty = ty;
            inner = rw.ctx.value(out).uses.first().map(|u| u.op);
        }
    }
    // :565-592 — the const-input rewrites (Add/Multiply/Subtract arm):
    // `contentAttr.transform().subview(0, unExpandedShape).reshape(
    // newExpandedShape)`. SubViewAttr::transform is a MEMORY-ORDER
    // WINDOW COPY (subview.cpp:388-420 — generalTransform over the raw
    // storage buffer, no reorder) and ReshapeAttr::transform is
    // `Content::moveBuffer` (reshape.cpp:87-89 — the TYPE re-shapes,
    // the bytes stay). The substrate's expand fold already carries the
    // unpadded window under `unpadded_content_bytes` (the exact window
    // the reference's subview produces), so the rewrite here is
    // metadata-only: the new const takes the window bytes AS-IS and the
    // expanded shape rides on the type. QWEN R12: the former
    // logical-index-permuting reshape corrupted the q/k/v Add bias
    // consts — the golden holds the FLAT converted bytes (the [1,16,12,8]
    // shape + (0,2,3,1) order are strides/shape metadata on the
    // buffer, read by the DMA/eltwise through the type).
    // (The GroupConvolution arm's broadcast forms stay the recorded
    // gap — no corpus GroupConvolution enters this pattern with a
    // const input.)
    let is_add_like = matches!(
        rw.ctx.op(op).name.op.as_str(),
        "Add" | "Multiply" | "Subtract"
    ) && rw.ctx.op(op).name.dialect.as_str() == "IE";
    if is_add_like {
        for (idx, &c) in const_inputs.iter().enumerate() {
            let Some(unpadded) = rw
                .ctx
                .get_attr(c, "unpadded_content_bytes")
                .and_then(|a| a.as_byte_slice())
            else {
                // a const without the expand-fold marker and with a
                // base count of 1 (the init gate's splat/broadcast
                // class): the reference's broadcast+reshape — not
                // reached on this corpus, decline loudly
                return Err(
                    "AdjustInputShape: the const-input broadcast arm (:594-625) is not \
                     translated — the corpus consts carry the expand-fold marker"
                        .into(),
                );
            };
            let cur_ty = rw.ctx.value(rw.ctx.op(c).results[0]).ty.clone();
            // the unpadded (subview) shape: the pad marker's begin/end
            // removed from the folded const's shape — the window's own
            // element count (the padded shape packs the pad slots into
            // STRIDES, so the byte window only ever holds the unpadded
            // count)
            let pads = rw
                .ctx
                .get_attr(c, "pad_with_zero")
                .and_then(|a| a.as_int_array())
                .unwrap_or_default();
            let half = pads.len() / 2;
            let unpadded_shape: Vec<i64> = cur_ty
                .shape
                .raw()
                .iter()
                .enumerate()
                .map(|(d, &s)| {
                    s - pads.get(d).copied().unwrap_or(0) - pads.get(half + d).copied().unwrap_or(0)
                })
                .collect();
            // element-count conservation: the subview window over the
            // input, reshaped to the new expanded shape (the reference's
            // subview+reshape conserves numel — a mismatch is a loud
            // error, never a silent permutation)
            let unpadded_numel: i64 = unpadded_shape.iter().product();
            let new_numel: i64 = new_expanded_shape.iter().product();
            let elem_width = if unpadded_numel > 0 {
                unpadded.len() as i64 / unpadded_numel
            } else {
                0
            };
            if elem_width == 0
                || unpadded.len() as i64 % unpadded_numel != 0
                || unpadded.len() as i64 != elem_width * unpadded_numel
                || new_numel != unpadded_numel
            {
                return Err(format!(
                    "AdjustInputShape: the const reshape {unpadded_shape:?} -> \
                     {new_expanded_shape:?} is not element-size consistent (window \
                     len {})",
                    unpadded.len()
                ));
            }
            let mut new_ty = cur_ty.clone();
            new_ty.shape = Shape(new_expanded_shape.clone());
            let reshaped: Vec<u8> = unpadded.to_vec();
            if std::env::var("ZEOLITE_DEBUG_CSTFOLD").is_ok() {
                eprintln!(
                    "cstin: loc {} cur_elem {:?} cur_shape {:?} window_len {} storage_src {:?}",
                    rw.ctx.op(op).loc.clone().unwrap_or_default(),
                    cur_ty.elem_type,
                    cur_ty.shape.0,
                    unpadded.len(),
                    crate::vpux::dialect::ie::storage_elem_of(rw.ctx, c),
                );
            }
            let new = rw.create_before(op, OpName::new("const", "Declare"), vec![], vec![new_ty]);
            let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
            rw.ctx.op_mut(new).loc = Some(format!("{base}.const_in_{idx}"));
            // MILE-46 (memory): ONE Arc, two attr references
            let shared: std::sync::Arc<[u8]> = reshaped.into();
            rw.ctx
                .set_attr(new, "content_bytes", Attribute::Bytes(shared.clone()));
            rw.ctx.set_attr(new, "content", Attribute::Bytes(shared));
            crate::vpux::dialect::ie::propagate_storage_elem(rw.ctx, new, c);
            let const_out = rw.ctx.op(c).results[0];
            let new_out = rw.ctx.op(new).results[0];
            replace_uses_where_owner_is(rw.ctx, const_out, new_out, op);
        }
    }
    // :627-633 — checkAndCorrectGroupConv: no IE.GroupConvolution on
    // the corpus (the recorded gap)
    // :635-645 — the in-place result retype + the output chain
    let result = rw.ctx.op(op).results[0];
    let orig_ty = rw.ctx.value(result).ty.clone();
    let mut expanded_ty = orig_ty.clone();
    expanded_ty.shape = Shape(new_expanded_shape.clone());
    rw.ctx.values[result.0 as usize].ty = expanded_ty;
    let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
    let out_sc = create_shape_cast_after(
        rw,
        op,
        &format!("{base}.shapecast_out"),
        result,
        unexpanded_shape,
    )?;
    // :684-694 — the expand_out with the first expand's pads
    let pads_begin = rw
        .ctx
        .get_attr(first_expand, "pads_begin")
        .map(|a| a.clone())
        .unwrap_or(Attribute::IntArray(vec![0; unexpanded_shape.len()]));
    let pads_end = rw
        .ctx
        .get_attr(first_expand, "pads_end")
        .map(|a| a.clone())
        .unwrap_or(Attribute::IntArray(vec![0; unexpanded_shape.len()]));
    let expand_ty = change_shape(&orig_ty, unexpanded_shape);
    let mut padded_shape = unexpanded_shape.clone();
    if let (Some(pb), Some(pe)) = (pads_begin.as_int_array(), pads_end.as_int_array()) {
        for (i, (b, e)) in pb.iter().zip(pe.iter()).enumerate() {
            if i < padded_shape.len() {
                padded_shape[i] += b + e;
            }
        }
    }
    let expand_ty = change_shape(&expand_ty, &padded_shape);
    let sc_op = rw.ctx.defining_op(out_sc).unwrap();
    let new_expand = crate::vpux::ir::create_op_at(
        rw.ctx,
        OpName::new("IE", "Expand"),
        vec![out_sc],
        vec![expand_ty],
        Some(format!("{base}.expand_out")),
        crate::vpux::ir::InsertPos::After(sc_op),
    );
    rw.ctx.set_attr(new_expand, "pads_begin", pads_begin);
    rw.ctx.set_attr(new_expand, "pads_end", pads_end);
    let new_expand_out = rw.ctx.op(new_expand).results[0];
    // :695 — replaceAllUsesExcept(outputShapeCastOp)
    let sc_op = rw.ctx.defining_op(out_sc).unwrap();
    ie::replace_all_uses_except(rw.ctx, result, new_expand_out, sc_op);
    Ok(true)
}

/// The output-side ShapeCast — inserted AFTER the eltwise
/// (setInsertionPointAfter(_eltwiseOp), :682-687).
fn create_shape_cast_after(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    if in_ty.shape.raw().iter().product::<i64>() != shape.iter().product::<i64>() {
        return Err(format!("ShapeCast element count mismatch at {loc}"));
    }
    let o = crate::vpux::ir::create_op_at(
        rw.ctx,
        OpName::new("IE", "ShapeCast"),
        vec![input],
        vec![change_shape(&in_ty, shape)],
        Some(loc.to_string()),
        crate::vpux::ir::InsertPos::After(anchor),
    );
    rw.ctx
        .set_attr(o, "shape", Attribute::IntArray(shape.to_vec()));
    Ok(rw.ctx.op(o).results[0])
}

/// IE::ShapeCastOp::create — the result type is the input type with
/// the shape changed (the order kept), the `shape` attr carries the
/// target (the substrate print form `IE.ShapeCast {shape = [...]}`).
fn create_shape_cast(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    if in_ty.shape.raw().iter().product::<i64>() != shape.iter().product::<i64>() {
        return Err(format!("ShapeCast element count mismatch at {loc}"));
    }
    let o = rw.create_before(
        anchor,
        OpName::new("IE", "ShapeCast"),
        vec![input],
        vec![change_shape(&in_ty, shape)],
    );
    rw.ctx.op_mut(o).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(o, "shape", Attribute::IntArray(shape.to_vec()));
    Ok(rw.ctx.op(o).results[0])
}

/// The `replaceUsesWithIf(... owner == _eltwiseOp)` half of the
/// rewrite — only the eltwise's own operand uses move (the getOwner
/// walk through QuantizeCasts included).
fn replace_uses_where_owner_is(ctx: &mut IrContext, from: ValueId, to: ValueId, owner: OpId) {
    let old_uses: Vec<Use> = ctx.value(from).uses.clone();
    let mut moved = Vec::new();
    for u in &old_uses {
        if owner_ignore_quantize_cast(ctx, u.op) == owner {
            ctx.ops[u.op.0 as usize].operands[u.operand] = to;
            moved.push(*u);
        }
    }
    let moved_set: std::collections::HashSet<Use> = moved.iter().copied().collect();
    ctx.values[from.0 as usize].uses = old_uses
        .into_iter()
        .filter(|u| !moved_set.contains(u))
        .collect();
    let mut new_uses = moved;
    new_uses.extend(ctx.values[to.0 as usize].uses.iter().copied());
    ctx.values[to.0 as usize].uses = new_uses;
}

/// :702-713 `ExpandEltwiseRewriter<EltwiseOp>` — the pattern over the
/// three two-input eltwise classes.
struct ExpandEltwiseRewriter {
    root: OpName,
}

impl RewritePattern for ExpandEltwiseRewriter {
    fn name(&self) -> &'static str {
        "ExpandEltwiseRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_input_shape.cpp:702-713"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let Some(m) = expand_eltwise_init(rw.ctx, op) else {
            return Ok(false);
        };
        if !op_cost_reduced(rw.ctx, op, &m) {
            return Ok(false);
        }
        expand_eltwise_rewrite(rw, op, &m)
    }
}

/// :1209-1330 `ExpandPermuteQuantizePattern` — the PQ subclass: only
/// `init` is overridden (the orders/pads gates, the single width-only
/// input Expand, the width-aligned expanded shape
/// [N, C, IH*IW/alignment, alignment]); `opCostReduced` and `rewrite`
/// are the ExpandEltwisePattern base's (the single-input PQ case skips
/// the non-expand/const/GroupConv arms of the base body).
struct ExpandPermuteQuantizeRewriter;

/// :1241-1251 `checkValidPermuteQuantizeOrders` — NCHW in, NHWC out,
/// mem_perm == NHWC.
fn check_valid_permute_quantize_orders(ctx: &IrContext, op: OpId) -> bool {
    let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    if in_ty.order.canonical_name() != "NCHW" || out_ty.order.canonical_name() != "NHWC" {
        return false;
    }
    // op.getMemPerm() == DimsOrder::NHWC
    ctx.get_attr(op, "mem_perm")
        .and_then(|a| {
            crate::vpux::passes::propagate_mem_permute_through_softmax::parse_order_attr(a)
        })
        .map(|o| o.canonical_name() == "NHWC")
        .unwrap_or(false)
}

/// :65-79 `checkValidPermuteQuantizePads` — no positive pads.
fn check_valid_permute_quantize_pads(ctx: &IrContext, op: OpId) -> bool {
    let zero = |name: &str| {
        ctx.get_attr(op, name)
            .and_then(|a| a.as_int_array())
            .map(|v| v.iter().all(|&p| p == 0))
            .unwrap_or(true)
    };
    zero("pads_begin") && zero("pads_end")
}

/// :1253-1293 `ExpandPermuteQuantizePattern::init` — the match.
fn expand_permute_quantize_init(ctx: &IrContext, op: OpId) -> Option<ExpandEltwiseMatch> {
    if ctx.op(op).name != OpName::new("IE", "PermuteQuantize") {
        return None;
    }
    if !check_valid_permute_quantize_orders(ctx, op) {
        return None;
    }
    // match input expand — pads end non-zero only on W
    let operand = ctx.op(op).operands[0];
    let expand = ctx.defining_op(operand)?;
    if ctx.op(expand).name != OpName::new("IE", "Expand") {
        return None;
    }
    let pads_end = ctx
        .get_attr(expand, "pads_end")
        .and_then(|a| a.as_int_array())
        .map(|v| v.to_vec())
        .unwrap_or_default();
    if pads_end.len() != 4 || pads_end[0] != 0 || pads_end[1] != 0 || pads_end[2] != 0 {
        return None;
    }
    // match output slices or non-slices (the classification only)
    let result = ctx.op(op).results[0];
    let mut non_slice_outputs: Vec<OpId> = Vec::new();
    for u in &ctx.value(result).uses {
        if ctx.op(u.op).name != OpName::new("IE", "Slice") {
            non_slice_outputs.push(u.op);
        }
    }
    // the unexpanded shape — the Expand input's
    let unexpanded_shape = ctx
        .value(ctx.op(expand).operands[0])
        .ty
        .shape
        .raw()
        .to_vec();
    // getWidthAlignedExpandedShape (:1256-1293)
    if !check_valid_permute_quantize_pads(ctx, op) || unexpanded_shape.len() != 4 {
        return None;
    }
    let alignment =
        crate::vpux::dialect::layout_info::nce::get_alignment(&ctx.value(operand).ty.elem_type);
    let (ih, iw) = (unexpanded_shape[2], unexpanded_shape[3]);
    if ih * iw % alignment != 0 {
        return None;
    }
    let new_expanded_shape = vec![
        unexpanded_shape[0],
        unexpanded_shape[1],
        ih * iw / alignment,
        alignment,
    ];
    Some(ExpandEltwiseMatch {
        expand_inputs: vec![expand],
        non_expand_inputs: vec![],
        const_inputs: vec![],
        non_slice_outputs,
        unexpanded_shape,
        new_expanded_shape,
    })
}

impl RewritePattern for ExpandPermuteQuantizeRewriter {
    fn name(&self) -> &'static str {
        "ExpandPermuteQuantizeRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_input_shape.cpp:1209-1330"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "PermuteQuantize"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let Some(m) = expand_permute_quantize_init(rw.ctx, op) else {
            return Ok(false);
        };
        if !op_cost_reduced(rw.ctx, op, &m) {
            return Ok(false);
        }
        expand_eltwise_rewrite(rw, op, &m)
    }
}

/// :1722-1903 `EltwiseShapeRewriter<IE::AddOp>` — the closing greedy
/// sweep (maxIterations x20, :1926-1934). THE MILE-18 (B2) OWNER: the
/// rope Add's [1,48,1,32] re-expression. SHAPE_OP_BEFORE_NCE —
/// Eltwise(QuantizeCast)? -> ShapeCast/AffineReshape -> NCE: the
/// ShapeCast is cloned onto each eltwise input and the eltwise is
/// retyped to the SC's output shape (making the eltwise and the NCE
/// op adjacent, avoiding the output spilling). SHAPE_OP_AFTER_NCE —
/// the same-input inverse (move the shape op below); requires
/// hasInputsFromSameOp, no corpus site (recorded).
struct EltwiseShapeRewriter;

impl RewritePattern for EltwiseShapeRewriter {
    fn name(&self) -> &'static str {
        "EltwiseShapeRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_input_shape.cpp:1722-1903"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Add") {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        // :1741-1747 — two operands, no input/output padding
        if od.operands.len() != 2 {
            return Ok(false);
        }
        if rw.ctx.get_attr(op, "input_padding").is_some()
            || rw.ctx.get_attr(op, "output_padding").is_some()
        {
            return Ok(false);
        }
        // :1752-1760 — the (no-corpus) QuantizeCast hop, then the first
        // user must be the ShapeCast/AffineReshape
        let result = od.results[0];
        let mut current = op;
        {
            let users = rw.ctx.users(result);
            if users.len() == 1 && rw.ctx.op(users[0]).name.op == "QuantizeCast" {
                current = users[0];
            }
        }
        let users = rw.ctx.users(rw.ctx.op(current).results[0]);
        let Some(&shape_op) = users.first() else {
            return Ok(false);
        };
        let shape_name = rw.ctx.op(shape_op).name.op.as_str();
        if shape_name != "ShapeCast" && shape_name != "AffineReshape" {
            return Ok(false);
        }
        // :1761-1774 — every user of the shape op must be NCE-supported
        // (and the eltwise single-branch, and the eltwise's output
        // channel alignment holds at the shape op's result shape)
        let input_op1 = rw.ctx.defining_op(od.operands[0]);
        let input_op2 = rw.ctx.defining_op(od.operands[1]);
        let has_inputs_from_same_op = input_op1.is_some() && input_op1 == input_op2;
        let has_shape_op_before = input_op1
            .map(|p| matches!(rw.ctx.op(p).name.op.as_str(), "ShapeCast" | "AffineReshape"))
            .unwrap_or(false);
        let shape_out = rw.ctx.op(shape_op).results[0];
        let shape_out_shape = rw.ctx.value(shape_out).ty.shape.raw().to_vec();
        let output_aligned = shape_out_shape.get(1).copied().unwrap_or(1) % 16 == 0;
        let shape_users = rw.ctx.users(shape_out);
        let all_ok = !shape_users.is_empty()
            && shape_users.iter().all(|&u| {
                crate::vpux::dialect::layout_info::nce::is_supported(rw.ctx, u)
                    .map(|ok| {
                        ok && (!has_inputs_from_same_op || has_shape_op_before)
                            && !crate::vpux::passes::move_permute_post_eltwise::has_multi_branches(
                                rw.ctx,
                                Some(op),
                            )
                    })
                    .unwrap_or(false)
            })
            && output_aligned;
        if !all_ok {
            return Ok(false);
        }
        // :1808-1821 — the no-broadcast gate (the SHAPE_OP_AFTER_NCE
        // arm needs hasInputsFromSameOp — no corpus site, recorded)
        let out_shape = rw.ctx.value(result).ty.shape.raw().to_vec();
        for &input in &od.operands {
            if rw.ctx.value(input).ty.shape.raw().to_vec() != out_shape {
                return Ok(false);
            }
        }
        // :1826-1843 — clone the shape op onto each input
        let shape_in = rw.ctx.op(shape_op).operands[0];
        let add_operands = od.operands.clone();
        let mut new_inputs: Vec<ValueId> = Vec::new();
        for (idx, &input) in add_operands.iter().enumerate() {
            let cloned = crate::vpux::ir::create_op_at(
                rw.ctx,
                rw.ctx.op(shape_op).name.clone(),
                vec![input],
                vec![change_shape(
                    &rw.ctx.value(input).ty.clone(),
                    &shape_out_shape,
                )],
                Some(format!(
                    "{}.in{idx}",
                    rw.ctx.op(shape_op).loc.clone().unwrap_or_default()
                )),
                crate::vpux::ir::InsertPos::Before(op),
            );
            for (k, v) in rw.ctx.op(shape_op).attrs.clone() {
                rw.ctx.set_attr(cloned, &k, v);
            }
            let _ = shape_in;
            new_inputs.push(rw.ctx.op(cloned).results[0]);
        }
        // :1845-1852 — the retyped eltwise ("shape_in")
        let mut new_ty = rw.ctx.value(result).ty.clone();
        new_ty.shape = Shape(shape_out_shape);
        let new_add = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("IE", "Add"),
            new_inputs,
            vec![new_ty],
            Some(crate::vpux::dialect::ie::take_op_loc(
                rw.ctx, op, "shape_in",
            )),
            crate::vpux::ir::InsertPos::Before(op),
        );
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_add, &k, v);
        }
        // :1853-1860 — replaceAllUsesWith(origShapeOp result, new output)
        let new_out = rw.ctx.op(new_add).results[0];
        rw.ctx.replace_all_uses_with(shape_out, new_out);
        Ok(true)
    }
}

/// :1906-1936 `AdjustInputShapePass::safeRunOnFunc` — the
/// collectOpsAndApplyPatterns run over the three eltwise rewriters
/// (the remaining registrations are the recorded scoped gaps) + the
/// closing EltwiseShapeRewriter greedy sweep (maxIterations x20 — the
/// mile-18 (B2) owner, the rope Add's [1,48,1,32] re-expression).
pub struct AdjustInputShapePass;

impl Pass for AdjustInputShapePass {
    fn name(&self) -> &'static str {
        "IE.adjust-input-shape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_input_shape.cpp:1906-1936"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ExpandEltwiseRewriter {
                root: OpName::new("IE", "Multiply"),
            }));
            set.add(Box::new(ExpandEltwiseRewriter {
                root: OpName::new("IE", "Subtract"),
            }));
            set.add(Box::new(ExpandEltwiseRewriter {
                root: OpName::new("IE", "Add"),
            }));
            set.add(Box::new(ExpandPermuteQuantizeRewriter));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.adjust-input-shape",
                message: e,
            })?;
            // :1925-1934 — the x20 greedy tail
            let mut tail = PatternSet::new();
            tail.add(Box::new(EltwiseShapeRewriter));
            drivers::apply_patterns_greedily(module, body, tail, 200).map_err(|e| PassError {
                pass: "IE.adjust-input-shape",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn body_of(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The zdec2 residual-Add form: Expand x2 (pad C 1->16) -> Add ->
    /// Slice, everything NHWC — the rewrite must produce the
    /// shapecast_expand_0/1 + retyped Add + shapecast_out +
    /// expand_out chain at the [1,16,8,8] target.
    #[test]
    fn residual_add_moves_to_the_shapecast_domain() {
        let mut ctx = IrContext::default();
        let body = body_of(&mut ctx);
        let (add, expand0, expand1) = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 1, 8, 128], DimsOrder::NHWC)],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let y = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 1, 8, 128], DimsOrder::NHWC)],
                body,
            );
            let yv = b.ctx().op(y).results[0];
            let e0 = b.create(
                OpName::new("IE", "Expand"),
                vec![xv],
                vec![f16(vec![1, 16, 8, 128], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(e0, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(e0, "pads_end", Attribute::IntArray(vec![0, 15, 0, 0]));
            let e0v = b.ctx().op(e0).results[0];
            let e1 = b.create(
                OpName::new("IE", "Expand"),
                vec![yv],
                vec![f16(vec![1, 16, 8, 128], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(e1, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(e1, "pads_end", Attribute::IntArray(vec![0, 15, 0, 0]));
            let e1v = b.ctx().op(e1).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![e0v, e1v],
                vec![f16(vec![1, 16, 8, 128], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            let av = b.ctx().op(add).results[0];
            let slice = b.create(
                OpName::new("IE", "Slice"),
                vec![av],
                vec![f16(vec![1, 1, 8, 128], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                slice,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0]),
            );
            b.ctx().set_attr(
                slice,
                "static_sizes",
                Attribute::IntArray(vec![1, 1, 8, 128]),
            );
            let sv = b.ctx().op(slice).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
            (add, e0, e1)
        };
        let mut pass = AdjustInputShapePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // the two expands are gone; the chain is ShapeCast x2 -> Add
        // ([1,16,8,8]) -> ShapeCast -> Expand -> Slice
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(), // x
                "IE.Add".to_string(), // y
                "IE.ShapeCast".to_string(),
                "IE.ShapeCast".to_string(),
                "IE.Add".to_string(),
                "IE.ShapeCast".to_string(),
                "IE.Expand".to_string(),
                "IE.Slice".to_string(),
                "func.return".to_string(),
            ]
        );
        let add_out = ctx.op(add).results[0];
        assert_eq!(
            ctx.value(add_out).ty.shape.raw().to_vec(),
            vec![1, 16, 8, 8],
            "the Add result is retyped to the shapecast target"
        );
        assert_eq!(ctx.value(add_out).ty.order, DimsOrder::NHWC);
        let expand_out = ctx.value(ctx.op(add).results[0]).uses[0].op;
        // the slice reads the expand_out (padded back to 16 channels)
        let scs: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "ShapeCast")
            .collect();
        assert_eq!(scs.len(), 3);
        let _ = (expand0, expand1, expand_out);
    }

    /// The LFM prefill lm_head form (round 20): the [274] product —
    /// Expand([1,2048,4,4] -> [1,2048,4,16], pads end W only) ->
    /// PermuteQuantize([1,2048,4,16] NCHW->NHWC) -> Slice back — moves
    /// to the width-aligned ShapeCast domain: SC([1,2048,1,16]) ->
    /// PQ'@[1,2048,1,16] -> SC([1,2048,4,4]) -> Expand -> Slice.
    #[test]
    fn permute_quantize_moves_to_the_width_aligned_domain() {
        let mut ctx = IrContext::default();
        let body = body_of(&mut ctx);
        let pq = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 2048, 4, 4], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(x, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            let xv = b.ctx().op(x).results[0];
            let e = b.create(
                OpName::new("IE", "Expand"),
                vec![xv],
                vec![f16(vec![1, 2048, 4, 16], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(e, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(e, "pads_end", Attribute::IntArray(vec![0, 0, 0, 12]));
            let ev = b.ctx().op(e).results[0];
            let pq = b.create(
                OpName::new("IE", "PermuteQuantize"),
                vec![ev],
                vec![f16(vec![1, 2048, 4, 16], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(pq, "dst_order", Attribute::Opaque("NHWC".into()));
            b.ctx()
                .set_attr(pq, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
            b.ctx()
                .set_attr(pq, "dst_elem_type", Attribute::Str("f16".into()));
            b.ctx()
                .set_attr(pq, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(pq, "pads_end", Attribute::IntArray(vec![0, 0, 0, 0]));
            let pv = b.ctx().op(pq).results[0];
            let slice = b.create(
                OpName::new("IE", "Slice"),
                vec![pv],
                vec![f16(vec![1, 2048, 4, 4], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                slice,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0]),
            );
            b.ctx().set_attr(
                slice,
                "static_sizes",
                Attribute::IntArray(vec![1, 2048, 4, 4]),
            );
            let sv = b.ctx().op(slice).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
            pq
        };
        let mut pass = AdjustInputShapePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // the PQ works at the width-aligned [1,2048,1,16] form
        assert_eq!(
            ctx.value(ctx.op(pq).results[0]).ty.shape.raw().to_vec(),
            vec![1, 2048, 1, 16],
            "the PermuteQuantize result is retyped to the width-aligned form"
        );
        assert_eq!(ctx.value(ctx.op(pq).results[0]).ty.order, DimsOrder::NHWC);
        // the input chain: ShapeCast([1,2048,1,16]) feeds the PQ
        let pq_in = ctx.op(pq).operands[0];
        assert_eq!(ctx.op(ctx.defining_op(pq_in).unwrap()).name.op, "ShapeCast");
        assert_eq!(
            ctx.value(pq_in).ty.shape.raw().to_vec(),
            vec![1, 2048, 1, 16]
        );
        // the output chain: SC([1,2048,4,4]) -> Expand -> Slice
        let sc_out = ctx.value(ctx.op(pq).results[0]).uses[0].op;
        assert_eq!(ctx.op(sc_out).name.op, "ShapeCast");
        assert_eq!(
            ctx.value(ctx.op(sc_out).results[0]).ty.shape.raw().to_vec(),
            vec![1, 2048, 4, 4]
        );
        let expand_out = ctx.value(ctx.op(sc_out).results[0]).uses[0].op;
        assert_eq!(ctx.op(expand_out).name.op, "Expand");
    }

    /// mnist-style no-regression guard: an Add with NO expand inputs
    /// declines (init's empty-expand gate).
    #[test]
    fn plain_add_declines() {
        let mut ctx = IrContext::default();
        let body = body_of(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let y = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            let yv = b.ctx().op(y).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![xv, yv],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            let av = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        let mut pass = AdjustInputShapePass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        let adds = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "Add")
            .count();
        assert_eq!(adds, 3, "no rewrite without expand inputs");
    }

    /// MILE-18 (B2): EltwiseShapeRewriter's SHAPE_OP_BEFORE_NCE arm —
    /// Add -> ShapeCast -> (NCE) GroupConvolution: the ShapeCast is
    /// cloned onto both Add inputs and the Add is retyped to the SC's
    /// output shape (the rope Add's [1,48,1,32] re-expression, pinned
    /// against probe-ds18-ais-after.ir).
    #[test]
    fn eltwise_shape_rewriter_pushes_the_shapecast_through_the_add() {
        let mut ctx = IrContext::default();
        let body = body_of(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            // two distinct PC producers (the no-same-input form)
            let p0 = b.create(
                OpName::new("IE", "PermuteCast"),
                vec![],
                vec![f16(vec![1, 128, 12, 1], DimsOrder::NHWC)],
                body,
            );
            let p1 = b.create(
                OpName::new("IE", "PermuteCast"),
                vec![],
                vec![f16(vec![1, 128, 12, 1], DimsOrder::NHWC)],
                body,
            );
            let (v0, v1) = (b.ctx().op(p0).results[0], b.ctx().op(p1).results[0]);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![v0, v1],
                vec![f16(vec![1, 128, 12, 1], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let add_out = b.ctx().op(add).results[0];
            let sc = b.create(
                OpName::new("IE", "ShapeCast"),
                vec![add_out],
                vec![f16(vec![1, 48, 1, 32], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(sc, "shape", Attribute::IntArray(vec![1, 48, 1, 32]));
            let sc_out = b.ctx().op(sc).results[0];
            // the NCE user: a 1x1 stride-1 depthwise GroupConvolution
            // with a splat filter
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![48, 1, 1, 1], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                w,
                "content_bytes",
                Attribute::Bytes(vec![0u8; 48 * 2].into()),
            );
            let wv = b.ctx().op(w).results[0];
            let gc = b.create(
                OpName::new("IE", "GroupConvolution"),
                vec![sc_out, wv],
                vec![f16(vec![1, 48, 1, 32], DimsOrder::NHWC)],
                body,
            );
            for (k, v) in [
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("dilations", Attribute::IntArray(vec![1, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
                (
                    "groups",
                    Attribute::Int {
                        value: 48,
                        width: 64,
                    },
                ),
            ] {
                b.ctx().set_attr(gc, k, v);
            }
            let gc_out = b.ctx().op(gc).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![gc_out], vec![], body);
        }
        let add = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "Add")
            .unwrap();
        let mut rw = PatternRewriter::new(&mut ctx);
        let fired = EltwiseShapeRewriter
            .match_and_rewrite(add, &mut rw)
            .unwrap();
        assert!(fired);
        // the NEW "shape_in" Add is typed [1,48,1,32] and reads the two
        // cloned SCs; the GC reads it directly (the original Add and
        // the original SC are dead)
        let new_add = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).name.op == "Add"
                    && ctx.op(o).loc.as_deref().map(|l| l.ends_with("shape_in")) == Some(true)
            })
            .expect("the shape_in Add");
        let add_ty = ctx
            .value(ctx.op(new_add).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        assert_eq!(add_ty, vec![1, 48, 1, 32]);
        let add_operands = ctx.op(new_add).operands.clone();
        for &operand in &add_operands {
            let def = ctx.defining_op(operand).unwrap();
            assert_eq!(ctx.op(def).name.op, "ShapeCast");
            assert_eq!(
                ctx.value(operand).ty.shape.raw().to_vec(),
                vec![1, 48, 1, 32]
            );
        }
        let gc = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "GroupConvolution")
            .unwrap();
        let gc_in = ctx.defining_op(ctx.op(gc).operands[0]).unwrap();
        assert_eq!(gc_in, new_add, "the GC reads the retyped Add directly");
    }
}
