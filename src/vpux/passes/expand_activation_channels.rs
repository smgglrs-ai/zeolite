//! IE.expand-activation-channels —
//! dialect/IE/transforms/passes/expand_activation_channels.cpp (845 l),
//! THE channel-alignment expansion (the mnist NCE unlock): every op
//! whose `AlignedChannelsOpInterface::verifyChannels()` FAILS while
//! being NCE-capable gets its input/output channels padded to the
//! alignment (IE.Expand on the input, a padded clone of the op, an
//! IE.Slice extracting the meaningful output).
//!
//! The legality model, 1:1:
//! - `AlignedChannelsOpModel` (the arch37xx external model NPU40XX
//!   registers, NPU37XX/dialect/IE/interfaces/aligned_channels_ops.cpp):
//!   verifyChannels = canBeExecutedOnNCE(op) || isAlignmentBeneficial(op)
//!   → VPUIP::NCEInvariant::verifyChannels(op); the MatMul escape
//!   (VPU::MatMulOp::isSupported → the empty-config always-false check,
//!   wave 4) skips the expansion for MatMuls the SW path wants.
//! - `VPUIP::NCEInvariant::verifyChannels` per-op overloads
//!   (dialect/VPUIP/interfaces/nce_invariant.cpp: conv :27-64, pools
//!   :98-118, eltwise :161-210, softmax :304-326, matmul :446-480).
//! - `canBeExecutedOnNCE` = VPU::NCEInvariant::isSupported (the BASIC
//!   invariant, layout/alignment checks OFF — nce_invariant.cpp:343+)
//!   on the DefaultHW mode (not ReferenceSW).
//!
//! The rewriters (expand_activation_channels.cpp): generalRewrite (:41-90)
//! + Convolution (:130-191), MaxPool (:96-127), Eltwise<Add>
//! (expand_activation_channels.hpp:98-144), SoftMax (:542-560), MatMul
//! (:211-343). The corpus-irrelevant rewriters (GroupConvolution,
//! AvgPool, Interpolate, TransposedConvolution, Pad, Attention,
//! FlashSDPA — gated on ops the f16 corpus never carries at this
//! position) are recorded gaps that fail LOUDLY if an illegal op of
//! their class appears (applyFullConversion semantics: no silent
//! skips).
//!
//! Helpers from dialect/IE/utils/expand_utils.cpp: calcPadsEnd (:42-59),
//! extractMeaningfulOutput (:66-83), expandWithOffset (:85-113),
//! paddingChannel (:106-118), paddingFilter (:119-131), padConvFilter
//! (:196-250). The `createOrFold<IE::ExpandOp>` const fold (the
//! reference's Const::ContentAttr expand transform) materializes the
//! padded content window here — the same class of byte-level
//! materialization the reorder fold carries (canonicalizer.rs).

use crate::vpux::dialect::vpu::is_supported as vpu_is;
use crate::vpux::ir::rewriter::PatternRewriter;
use crate::vpux::ir::types::{DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

fn ie_name(name: &str) -> OpName {
    OpName::new("IE", name)
}

fn is_name(ctx: &IrContext, op: OpId, name: &str) -> bool {
    ctx.op(op).name == ie_name(name)
}

// ---------------------------------------------------------------------------
// The legality model
// ---------------------------------------------------------------------------

/// numeric.hpp alignValUp.
fn align_val_up(v: i64, a: i64) -> i64 {
    if a == 0 {
        return v;
    }
    (v + a - 1) / a * a
}

/// The model's canBeExecutedOnNCE (DefaultHW mode; the isSupported
/// dispatch with checkLayout=false, checkChannelAlignment=false —
/// nce_invariant.cpp:343-390). Unmodeled op classes answer false (the
/// model's alignment getters return 1 → verifyChannels succeeds → the
/// op is legal, matching the reference for SW-only classes).
fn can_be_executed_on_nce(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    match od.name.to_string().as_str() {
        "IE.Convolution" | "IE.GroupConvolution" => {
            vpu_is::nce_convolution_is_supported_ie(ctx, op, false, false).unwrap_or(false)
        }
        "IE.MaxPool8" => {
            vpu_is::nce_max_pool_is_supported_ie(ctx, op, false, false).unwrap_or(false)
        }
        "IE.AvgPool" => {
            vpu_is::nce_average_pool_is_supported_ie(ctx, op, false, false).unwrap_or(false)
        }
        "IE.Add" | "IE.Subtract" => {
            // allowDifferentScales/Zp=true (isSupported's eltwise leg)
            vpu_is::nce_eltwise_is_supported_ie(ctx, op, true, true, false, false).unwrap_or(false)
        }
        "IE.MatMul" => vpu_is::nce_matmul_is_supported_ie(ctx, op, 1, false).unwrap_or(false),
        _ => false,
    }
}

/// VPU::NCEInvariant::isParentOptimalForAlignment (nce_invariant.cpp
/// :619-632): the SoftMax-alignment parent gate — skip one IE.Slice
/// view to its source definer, then the parent must itself be
/// isSupported (the "NCE + SoftMax pattern only" guard).
fn is_parent_optimal_for_alignment(ctx: &IrContext, parent: Option<OpId>) -> bool {
    let mut parent = match parent {
        Some(p) => p,
        None => return false,
    };
    if is_name(ctx, parent, "Slice") {
        let src = ctx.op(parent).operands[0];
        match ctx.defining_op(src) {
            Some(d) => parent = d,
            None => return false,
        }
    }
    can_be_executed_on_nce(ctx, parent)
}

/// VPU::NCEInvariant::isAlignmentBeneficial (nce_invariant.cpp:634-659):
/// true only for SoftMax with the axis on C and IC > 256 under an
/// optimal parent (E#164667), IE.Attention and IE.FlashSDPA; every
/// other op answers false.
fn is_alignment_beneficial(ctx: &IrContext, op: OpId) -> bool {
    if is_name(ctx, op, "SoftMax") {
        if !is_parent_optimal_for_alignment(ctx, ctx.defining_op(ctx.op(op).operands[0])) {
            return false;
        }
        let input_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
        if input_ty.shape.rank() != 4 {
            return false;
        }
        let ic = input_ty.shape.raw()[1];
        let axis = ctx
            .get_attr(op, "axisInd")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        return axis == 3 && ic > 256;
    }
    matches!(
        ctx.op(op).name.to_string().as_str(),
        "IE.Attention" | "IE.FlashSDPA"
    )
}

/// The model's getInputChannelAlignment (:40-78): 1 when not NCE-capable
/// and alignment not beneficial; the NCHW-conv collapse; else the
/// element alignment.
pub(crate) fn input_channel_alignment(ctx: &IrContext, op: OpId) -> i64 {
    if !can_be_executed_on_nce(ctx, op) && !is_alignment_beneficial(ctx, op) {
        return 1;
    }
    let input_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    if is_name(ctx, op, "Convolution") && input_ty.order == DimsOrder::NCHW {
        return 1;
    }
    crate::vpux::dialect::layout_info::nce::get_alignment(&input_ty.elem_type)
}

/// The model's getOutputChannelAlignment (:80-87).
fn output_channel_alignment(ctx: &IrContext, op: OpId) -> i64 {
    if !can_be_executed_on_nce(ctx, op) && !is_alignment_beneficial(ctx, op) {
        return 1;
    }
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    crate::vpux::dialect::layout_info::nce::get_alignment(&output_ty.elem_type)
}

/// expand_utils.cpp:53-59 calcPadsEnd(type, channelAlignment): the
/// C-dim pad to alignment (rank-4 activations; C = logical dim 1).
fn calc_pads_end_c(ty: &NdType, alignment: i64) -> i64 {
    let c = ty.shape.raw()[1];
    align_val_up(c, alignment) - c
}

/// VPUIP::NCEInvariant::verifyChannels — the per-op overloads. Err is
/// the loud form for op classes the translation does not model.
fn verify_channels(ctx: &IrContext, op: OpId) -> Result<bool, String> {
    // AlignedChannelsOpModel::verifyChannels (aligned_channels_ops.cpp
    // :27-31): alignment is only required when the op can run on NCE
    // or it is beneficial — an SW-fallback op (e.g. the rank-1 si32
    // seqlens Add) is LEGAL as-is and must not be expanded.
    if !can_be_executed_on_nce(ctx, op) && !is_alignment_beneficial(ctx, op) {
        return Ok(true);
    }
    let od = ctx.op(op);
    let name = od.name.to_string();
    let in_ty = ctx.value(od.operands[0]).ty.clone();
    let out_ty = ctx.value(od.results[0]).ty.clone();
    match name.as_str() {
        "IE.Convolution" => {
            // nce_invariant.cpp:27-64
            let filter_ty = ctx.value(od.operands[1]).ty.clone();
            if filter_ty.shape.rank() != 4 {
                return Ok(false);
            }
            let oc = filter_ty.shape.raw()[0];
            if oc % output_channel_alignment(ctx, op) != 0 {
                return Ok(false);
            }
            if in_ty.order == DimsOrder::NHWC {
                let ic = filter_ty.shape.raw()[1];
                if ic % input_channel_alignment(ctx, op) != 0 {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        "IE.GroupConvolution" => {
            // the AlignedChannelsOpModel<IE::GroupConvolutionOp> external
            // model (arch37xx aligned_channels_ops.cpp:27-38, re-used for
            // 40XX per interfaces_registry.cpp:37-38) — the SAME
            // VPUIP::NCEInvariant::verifyChannels as Convolution
            let filter_ty = ctx.value(od.operands[1]).ty.clone();
            if filter_ty.shape.rank() != 4 {
                return Ok(false);
            }
            let oc = filter_ty.shape.raw()[0];
            if oc % output_channel_alignment(ctx, op) != 0 {
                return Ok(false);
            }
            if in_ty.order == DimsOrder::NHWC {
                let ic = filter_ty.shape.raw()[1];
                if ic % input_channel_alignment(ctx, op) != 0 {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        "IE.MaxPool8" | "IE.AvgPool" => {
            // verifyPoolChannels :98-118
            if in_ty.shape.rank() != 4 {
                return Ok(false);
            }
            let ic = in_ty.shape.raw()[1];
            Ok(ic % input_channel_alignment(ctx, op) == 0)
        }
        "IE.Add" | "IE.Multiply" | "IE.Subtract" => {
            // verifyEltwiseChannels :161-186
            let t1 = in_ty.clone();
            let t2 = ctx.value(od.operands[1]).ty.clone();
            if t1.shape.rank() != 4 || t2.shape.rank() != 4 {
                return Ok(false);
            }
            let a1 = crate::vpux::dialect::layout_info::nce::get_alignment(&t1.elem_type);
            let a2 = crate::vpux::dialect::layout_info::nce::get_alignment(&t2.elem_type);
            Ok(t1.shape.raw()[1] % a1 == 0 && t2.shape.raw()[1] % a2 == 0)
        }
        "IE.SoftMax" => {
            // :304-326 — IC/OC against the alignments
            let ic = in_ty.shape.raw()[1];
            let oc = out_ty.shape.raw()[1];
            Ok(ic % input_channel_alignment(ctx, op) == 0
                && oc % output_channel_alignment(ctx, op) == 0)
        }
        "IE.MatMul" => {
            // :446-480
            if in_ty.shape.rank() != 4 || out_ty.shape.rank() != 4 {
                return Ok(false);
            }
            let oc = *out_ty.shape.raw().last().unwrap();
            if oc % output_channel_alignment(ctx, op) != 0 {
                return Ok(false);
            }
            let ta = ctx
                .get_attr(op, "transpose_a")
                .and_then(|a| match a {
                    Attribute::Bool(b) => Some(*b),
                    _ => None,
                })
                .unwrap_or(false);
            if ta {
                return Err("MatMul with transposeA is not supported".into());
            }
            let ic = *in_ty.shape.raw().last().unwrap();
            Ok(ic % input_channel_alignment(ctx, op) == 0)
        }
        _ => Ok(true), // not an AlignedChannels iface op → legal
    }
}

// ---------------------------------------------------------------------------
// expand_utils.cpp — the shared builders
// ---------------------------------------------------------------------------

/// The byte-level const fold of `createOrFold<IE::ExpandOp>`: pads the
/// logical dims begin/end with zero elements (the Const::ContentAttr
/// expand transform — the same materialization class the reorder fold
/// carries).
// GQA/ZDEC2 RECONCILE (zdec13): pub(crate) for the optimize-slice-expand
// chain pattern's const zero-pad arm (optimize_slice_expand.cpp:743-766
// padConstOnExpandAxis) — same byte-level PadWithZero semantics.
pub(crate) fn expand_content_bytes(
    in_ty: &NdType,
    pads_begin: &[i64],
    pads_end: &[i64],
    bytes: &[u8],
) -> Option<Vec<u8>> {
    let elem_bytes = (in_ty.elem_type.bit_width() / 8) as usize;
    if elem_bytes == 0 || bytes.len() % elem_bytes != 0 {
        return None;
    }
    let shape = in_ty.shape.raw();
    let out_shape: Vec<i64> = shape
        .iter()
        .zip(pads_begin.iter().zip(pads_end.iter()))
        .map(|(&s, (&b, &e))| s + b + e)
        .collect();
    let in_perm = in_ty.order.to_permutation();
    let in_strides = mem_strides(&in_ty.order, &in_ty.shape);
    // the output keeps the input's order (Expand pads, never permutes)
    let out_strides = mem_strides(&in_ty.order, &Shape(out_shape.clone()));
    let rank = out_shape.len();
    let total: i64 = out_shape.iter().product();
    let mut out = vec![0u8; total as usize * elem_bytes];
    let mut idx = vec![0i64; rank];
    for _ in 0..total {
        // map the output logical index back to the input index
        let mut in_idx = vec![0i64; rank];
        let mut inside = true;
        for d in 0..rank {
            let b = pads_begin[d];
            if idx[d] < b || idx[d] >= b + shape[d] {
                inside = false;
                break;
            }
            in_idx[d] = idx[d] - b;
        }
        if inside {
            let mut off = 0i64;
            for (p, &dm) in in_perm.iter().enumerate() {
                off += in_idx[dm.0 as usize] * in_strides[p];
            }
            let mut ooff = 0i64;
            for (p, &dm) in in_perm.iter().enumerate() {
                ooff += idx[dm.0 as usize] * out_strides[p];
            }
            let (s, t) = (off as usize * elem_bytes, ooff as usize * elem_bytes);
            // MILE-16: an inconsistent const window (bytes materialized
            // at a width the storage stamp no longer matches — the
            // eager-materialization wound the reference's symbolic
            // ContentAttr chains never hit) DECLINES the fold; the
            // caller materializes an Expand op instead
            if s + elem_bytes > bytes.len() {
                return None;
            }
            out[t..t + elem_bytes].copy_from_slice(&bytes[s..s + elem_bytes]);
        }
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Some(out)
}

/// Element strides per memory position for one order.
fn mem_strides(order: &DimsOrder, shape: &Shape) -> Vec<i64> {
    let mem = order.to_memory_order(shape);
    let mut s = vec![1i64; mem.len()];
    for i in (0..mem.len() - 1).rev() {
        s[i] = s[i + 1] * mem[i + 1];
    }
    s
}

/// createOrFold<IE::ExpandOp>(loc, input, padsBegin, padsEnd) — the
/// create form (pads attrs) + the const fold (a padded const.Declare).
pub fn create_or_fold_expand(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    pads_begin: Vec<i64>,
    pads_end: Vec<i64>,
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_shape: Vec<i64> = in_ty
        .shape
        .raw()
        .iter()
        .zip(pads_begin.iter().zip(pads_end.iter()))
        .map(|(&s, (&b, &e))| s + b + e)
        .collect();
    let mut out_ty = in_ty.clone();
    out_ty.shape = Shape(out_shape);
    if let Some(def) = rw.ctx.defining_op(input) {
        if rw.ctx.op(def).name == OpName::new("const", "Declare") {
            // PadWithZeroAttr::transform pads the STORAGE bytes
            // (transformations.cpp: memPermute/pad allocate at
            // input.getStorageElemType()) — the folded-cast consts carry
            // their source-element storage (see ie::create_or_fold_
            // convert); the element stride and the propagated storage
            // attr follow it.
            let storage_elem = crate::vpux::dialect::ie::storage_elem_of(rw.ctx, def);
            // MILE-18 (B1): a folded const can carry a STALE storage_elem
            // stamp — the byte window already materialized at the FINAL
            // element width (512 B under a [1,1,1,256]f16 type with an
            // F32 stamp) while the moveBuffer stamp survived the fold
            // chain. The reference never hits this (its ContentAttr
            // chains stay symbolic; ExpandOp::fold pads at
            // getStorageElemType). The honest substrate equivalent:
            // validate the stamp against the byte count
            // (numel x storage width == bytes.len()) and fall back to
            // the DECLARED width when inconsistent — the QKV bias
            // consts' own form (the reference's base content is bf16,
            // 2 B/elem, 512 B — dump-pinned).
            let const_byte_len = ["content_bytes", "content"]
                .iter()
                .find_map(|k| rw.ctx.get_attr(def, k).and_then(|a| a.byte_len()));
            let numel: i64 = in_ty.shape.raw().iter().product();
            let storage_elem = storage_elem.filter(|e| {
                let w = ((e.bit_width() as i64) + 7) / 8;
                match const_byte_len {
                    Some(n) => w > 0 && numel * w == n as i64,
                    None => false,
                }
            });
            let expand_ty = match storage_elem {
                Some(e) => {
                    let mut t = in_ty.clone();
                    t.elem_type = e;
                    t
                }
                None => in_ty.clone(),
            };
            if let Some(b) = rw
                .ctx
                .get_attr(def, "content_bytes")
                .and_then(|a| a.as_byte_arc())
            {
                if let Some(padded) = expand_content_bytes(&expand_ty, &pads_begin, &pads_end, &b) {
                    let new = rw.create_before(
                        anchor,
                        OpName::new("const", "Declare"),
                        vec![],
                        vec![out_ty],
                    );
                    rw.ctx.op_mut(new).loc = Some(loc.to_string());
                    // the pass-materialized-const convention: the padded
                    // payload rides as Bytes under both attr spellings
                    // (see create_tensor_from_table_data)
                    rw.ctx.set_attr(
                        new,
                        "content_bytes",
                        Attribute::Bytes(padded.clone().into()),
                    );
                    rw.ctx
                        .set_attr(new, "content", Attribute::Bytes(padded.into()));
                    if let Some(e) = storage_elem {
                        rw.ctx
                            .set_attr(new, "storage_elem", Attribute::Str(e.name().to_string()));
                    }
                    // MILE-18 (B1): the reference keeps the folded expand
                    // SYMBOLIC — #const.PadWithZero<[pb], [pe]> as the
                    // LAST transform over the base content (expand.cpp
                    // :70-78). adjust-input-shape's const-input arm
                    // (:301-352) gates on exactly that last-transform
                    // form and its rewrite (:583-587) undoes the pad
                    // (subview) before reshaping. The substrate
                    // materializes the pad eagerly, so the marker rides
                    // as attrs: the pad itself + the UNPADDED source
                    // window (the subview the reference would take).
                    rw.ctx.set_attr(
                        new,
                        "pad_with_zero",
                        Attribute::IntArray(
                            pads_begin.iter().chain(pads_end.iter()).copied().collect(),
                        ),
                    );
                    rw.ctx
                        .set_attr(new, "unpadded_content_bytes", Attribute::Bytes(b.clone()));
                    return rw.ctx.op(new).results[0];
                }
                if std::env::var("ZEOLITE_DSIE_EAC_AUDIT").is_ok() {
                    eprintln!(
                        "EAC_AUDIT: expand-decline cb loc={loc} def_loc={} in_ty={:?} \
                         storage={:?} bytes={} pads_begin={pads_begin:?} pads_end={pads_end:?}",
                        rw.ctx.op(def).loc.clone().unwrap_or_default(),
                        in_ty.shape.raw(),
                        storage_elem,
                        b.len(),
                    );
                }
            } else if let Some(b) = rw
                .ctx
                .get_attr(def, "content")
                .and_then(|a| a.as_byte_arc())
            {
                if let Some(padded) = expand_content_bytes(&expand_ty, &pads_begin, &pads_end, &b) {
                    let new = rw.create_before(
                        anchor,
                        OpName::new("const", "Declare"),
                        vec![],
                        vec![out_ty],
                    );
                    rw.ctx.op_mut(new).loc = Some(loc.to_string());
                    rw.ctx.set_attr(
                        new,
                        "content_bytes",
                        Attribute::Bytes(padded.clone().into()),
                    );
                    rw.ctx
                        .set_attr(new, "content", Attribute::Bytes(padded.into()));
                    if let Some(e) = storage_elem {
                        rw.ctx
                            .set_attr(new, "storage_elem", Attribute::Str(e.name().to_string()));
                    }
                    rw.ctx.set_attr(
                        new,
                        "pad_with_zero",
                        Attribute::IntArray(
                            pads_begin.iter().chain(pads_end.iter()).copied().collect(),
                        ),
                    );
                    rw.ctx
                        .set_attr(new, "unpadded_content_bytes", Attribute::Bytes(b.clone()));
                    return rw.ctx.op(new).results[0];
                }
            }
        }
    }
    let new = rw.create_before(anchor, ie_name("Expand"), vec![input], vec![out_ty]);
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(new, "pads_begin", Attribute::IntArray(pads_begin));
    rw.ctx
        .set_attr(new, "pads_end", Attribute::IntArray(pads_end));
    rw.ctx.op(new).results[0]
}

/// expand_utils.cpp:66-83 extractMeaningfulOutput — the output slice
/// offsets: zeros, unless the op's input comes from a Slice whose
/// channel offset is below the pad (then that offset).
fn extract_meaningful_output(ctx: &IrContext, op: OpId, out_pads_end: &[i64]) -> Vec<i64> {
    let mut offsets = vec![0i64; out_pads_end.len()];
    let input = ctx.op(op).operands[0];
    if let Some(def) = ctx.defining_op(input) {
        if ctx.op(def).name == ie_name("Slice") {
            if let Some(Attribute::IntArray(so)) = ctx.get_attr(def, "static_offsets") {
                let slice_channel_offset = so.get(1).copied().unwrap_or(0);
                if slice_channel_offset < out_pads_end[1] {
                    offsets[1] = slice_channel_offset;
                } else {
                    offsets[1] = out_pads_end[1];
                }
            }
        }
    }
    offsets
}

/// IE.SliceOp::create (rewriter builder form).
fn create_slice(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    out_ty: NdType,
) -> ValueId {
    let new = rw.create_before(anchor, ie_name("Slice"), vec![input], vec![out_ty]);
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(new, "static_offsets", Attribute::IntArray(offsets));
    rw.ctx
        .set_attr(new, "static_sizes", Attribute::IntArray(sizes));
    rw.ctx.op(new).results[0]
}

/// expand_utils.cpp:106-118 paddingChannel — the input expansion (the
/// plain ExpandOp form; the Slice-parent case rides expandWithOffset).
fn padding_channel(
    rw: &mut PatternRewriter,
    op: OpId,
    input: ValueId,
    pads_end: Vec<i64>,
    suffix: &str,
) -> ValueId {
    let loc = format!("{}.{suffix}", rw.ctx.op(op).loc.clone().unwrap_or_default());
    create_or_fold_expand(rw, op, &loc, input, vec![0; pads_end.len()], pads_end)
}

/// expand_utils.cpp:119-131 paddingFilter — the const-filter expansion
/// (ExpandOp over both OC and IC ends; the const fold materializes the
/// zero-padded filter content).
fn padding_filter(
    rw: &mut PatternRewriter,
    op: OpId,
    filter: ValueId,
    pads_end: Vec<i64>,
) -> ValueId {
    let loc = format!(
        "{}.pad_filter",
        rw.ctx.op(op).loc.clone().unwrap_or_default()
    );
    create_or_fold_expand(rw, op, &loc, filter, vec![0; pads_end.len()], pads_end)
}

/// expand_utils.cpp:133-163 `generateZeroConst` — a zero-filled
/// const.Declare of the pad shape (the substrate records the content as
/// the zeroed byte window under BOTH content attr spellings — the
/// pass-materialized-const convention).
fn generate_zero_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    filter_ty: &crate::vpux::ir::types::NdType,
    pad_shape: Vec<i64>,
) -> ValueId {
    let _rank = pad_shape.len();
    // inType.changeShape(ShapeRef(padShape)) — the order/elem/mem of
    // the filter type are KEPT (expand_utils.cpp:135; the round-7
    // finding: the rank-canonical NCHW here re-typed the EAC-padded
    // pv filters OIYX where the reference keeps OYXI, and the two pv
    // convs then failed ConvertIEToVPUNCE's OYXI layout check — the
    // 15-vs-17 NCE.Convolution delta)
    let ty = crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(pad_shape),
        filter_ty.order,
        filter_ty.elem_type,
        filter_ty.mem_kind,
    );
    let byte_len = ((ty.num_elements().max(0) as u64)
        * (filter_ty.elem_type.bit_width() as u64).div_ceil(8)) as usize;
    let zero_bytes = vec![0u8; byte_len];
    let new = rw.create_before(anchor, OpName::new("const", "Declare"), vec![], vec![ty]);
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(new, "content", Attribute::Bytes(zero_bytes.clone().into()));
    rw.ctx
        .set_attr(new, "content_bytes", Attribute::Bytes(zero_bytes.into()));
    rw.ctx.op(new).results[0]
}

/// expand_utils.cpp:164-193 `concatWithZeroConst` — the non-const
/// filter's IC pad as zero consts concatenated around it (the pad
/// BEFORE the filter = the conv input Slice's channel offset).
fn concat_with_zero_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    filter: ValueId,
    total_ic_pad: i64,
    slice_channel_offset: i64,
) -> ValueId {
    let filter_ty = rw.ctx.value(filter).ty.clone();
    let filter_shape = filter_ty.shape.raw().to_vec();
    // :174-186 — the pad split at the slice offset
    let (first_ic, second_ic) = if slice_channel_offset <= total_ic_pad {
        (slice_channel_offset, total_ic_pad - slice_channel_offset)
    } else {
        (total_ic_pad, 0)
    };
    let loc = rw.ctx.op(anchor).loc.clone().unwrap_or_default();
    let mut concat_inputs: Vec<ValueId> = Vec::new();
    if first_ic > 0 {
        let mut shape = filter_shape.clone();
        shape[1] = first_ic;
        concat_inputs.push(generate_zero_const(rw, anchor, &loc, &filter_ty, shape));
    }
    concat_inputs.push(filter);
    if second_ic != 0 {
        let mut shape = filter_shape.clone();
        shape[1] = second_ic;
        concat_inputs.push(generate_zero_const(rw, anchor, &loc, &filter_ty, shape));
    }
    // IE::ConcatOp::create(loc, inputs, Dims4D::Filter::IC) — the axis-1
    // concat (the substrate's per_axis form)
    let mut out_shape = filter_shape;
    out_shape[1] = concat_inputs
        .iter()
        .map(|&v| rw.ctx.value(v).ty.shape.raw()[1])
        .sum();
    // IE::ConcatOp::create's inferReturnTypeComponents — the operands
    // agree on the order (the filter + the changeShape zero consts),
    // so the concat result keeps it (the same round-7 OYXI finding)
    let out_ty = crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(out_shape),
        filter_ty.order,
        filter_ty.elem_type,
        filter_ty.mem_kind,
    );
    let concat = rw.create_before(
        anchor,
        OpName::new("IE", "Concat"),
        concat_inputs,
        vec![out_ty],
    );
    rw.ctx.op_mut(concat).loc = Some(loc);
    rw.ctx.set_attr(
        concat,
        "per_axis",
        Attribute::Int {
            value: 1,
            width: 64,
        },
    );
    rw.ctx.op(concat).results[0]
}

/// expand_utils.cpp:196-250 padConvFilter — the conv filter padding.
/// The corpus path (a const filter, or OC-only padding) is
/// paddingFilter; the non-const IC paths build IE.Concat with zero
/// consts (concatWithZeroConst :164-193) — TRANSLATED (round 4): the
/// 232 un-batching lands the non-const qk/pv filters on this path (the
/// round-2 IC-pad blocker).
fn pad_conv_filter(
    rw: &mut PatternRewriter,
    op: OpId,
    in_chan_pad_end: i64,
    out_chan_pad_end: i64,
) -> Result<ValueId, String> {
    let filter = rw.ctx.op(op).operands[1];
    if in_chan_pad_end == 0 && out_chan_pad_end == 0 {
        return Ok(filter);
    }
    let filter_ty = rw.ctx.value(filter).ty.clone();
    let mut pads_end = vec![0i64; filter_ty.shape.rank()];
    pads_end[0] = out_chan_pad_end; // Filter::OC
    pads_end[1] = in_chan_pad_end; // Filter::IC
    let def = rw.ctx.defining_op(filter);
    let is_const = def
        .map(|d| rw.ctx.op(d).name == OpName::new("const", "Declare"))
        .unwrap_or(false);
    // :229-234 — the conv input's defining Slice carries the channel
    // offset the zero pads must align to
    let slice_channel_offset = {
        let input = rw.ctx.op(op).operands[0];
        match rw.ctx.defining_op(input) {
            Some(d) if rw.ctx.op(d).name == OpName::new("IE", "Slice") => rw
                .ctx
                .get_attr(d, "static_offsets")
                .and_then(|a| a.as_int_array())
                .map(|v| v[1])
                .unwrap_or(0),
            _ => 0,
        }
    };
    if !is_const && in_chan_pad_end != 0 && out_chan_pad_end == 0 {
        // :234-237 — the 1-dim expand for a non-const filter
        return Ok(concat_with_zero_const(
            rw,
            op,
            filter,
            in_chan_pad_end,
            slice_channel_offset,
        ));
    }
    if !is_const && in_chan_pad_end != 0 && out_chan_pad_end != 0 {
        // :238-252 — the 2-dim expand: the IC concat, then the OC expand
        let padded1 = concat_with_zero_const(rw, op, filter, in_chan_pad_end, slice_channel_offset);
        let mut pads_oc = vec![0i64; filter_ty.shape.rank()];
        pads_oc[0] = out_chan_pad_end;
        let loc = format!(
            "{}.pad_filter",
            rw.ctx.op(op).loc.clone().unwrap_or_default()
        );
        return Ok(create_or_fold_expand(
            rw,
            op,
            &loc,
            padded1,
            vec![0; pads_oc.len()],
            pads_oc,
        ));
    }
    Ok(padding_filter(rw, op, filter, pads_end))
}

// ---------------------------------------------------------------------------
// generalRewrite (expand_activation_channels.cpp:41-90)
// ---------------------------------------------------------------------------

/// The shared expansion: pad the input channels, run `op_creator` for
/// the padded op, slice the meaningful output back out.
fn general_rewrite(
    rw: &mut PatternRewriter,
    op: OpId,
    op_creator: impl Fn(&mut PatternRewriter, ValueId, i64, i64) -> Result<OpId, String>,
    calc_output_slice_offset: impl Fn(&IrContext, OpId, &[i64]) -> Vec<i64>,
) -> Result<bool, String> {
    let input = rw.ctx.op(op).operands[0];
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
    let rank = in_ty.shape.rank();

    let in_pad = calc_pads_end_c(&in_ty, input_channel_alignment(rw.ctx, op));
    let out_pad = calc_pads_end_c(&out_ty, output_channel_alignment(rw.ctx, op));

    let padded_input = if in_pad == 0 {
        input
    } else {
        let mut pads_end = vec![0i64; rank];
        pads_end[1] = in_pad;
        padding_channel(rw, op, input, pads_end, "expand_input")
    };

    let new_op = op_creator(rw, padded_input, in_pad, out_pad)?;
    // extendOpLoc(newOp, "expand_act_channels")
    let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new_op).loc = Some(format!("{base}.expand_act_channels"));

    if out_pad == 0 {
        let res = rw.ctx.op(new_op).results[0];
        replace_first_result(rw, op, res);
        return Ok(true);
    }
    // the meaningful-output slice
    let mut out_pads_end = vec![0i64; rank];
    out_pads_end[1] = out_pad;
    let offsets = calc_output_slice_offset(rw.ctx, op, &out_pads_end);
    let sizes = out_ty.shape.raw().to_vec();
    let slice_loc = format!("{base}.slice_out");
    let new_val = rw.ctx.op(new_op).results[0];
    let slice = create_slice(rw, op, &slice_loc, new_val, offsets, sizes, out_ty);
    replace_first_result(rw, op, slice);
    Ok(true)
}

/// replaceOpWithNewOp on a possibly multi-result op (IE.MaxPool8's
/// opset8 form carries the unused indices output): the FIRST result is
/// replaced by the new value, the extras must be unused (the reference's
/// IE op has one result — the importer's extra indices output is dead).
fn replace_first_result(rw: &mut PatternRewriter, op: OpId, new_val: ValueId) {
    let results = rw.ctx.op(op).results.clone();
    rw.ctx.replace_all_uses_with(results[0], new_val);
    for &extra in &results[1..] {
        let uses = rw.ctx.users(extra);
        assert!(
            uses.is_empty(),
            "expand-activation-channels: an op with a USED extra result cannot be rewritten"
        );
    }
    rw.erase_op(op);
}

/// Clone `op` with a new input and result type, carrying every attr
/// (the reference clones the op and patches operands/type).
fn clone_with(
    rw: &mut PatternRewriter,
    anchor: OpId,
    op: OpId,
    operands: Vec<ValueId>,
    out_ty: NdType,
) -> OpId {
    let name = rw.ctx.op(op).name.clone();
    let new = rw.create_before(anchor, name, operands, vec![out_ty]);
    for (k, v) in rw.ctx.op(op).attrs.clone() {
        rw.ctx.set_attr(new, &k, v);
    }
    rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
    new
}

/// NDTypeInterface::pad on the C dim (both ends zero except C_end).
fn pad_type_c(ty: &NdType, c_end: i64) -> NdType {
    let mut out = ty.clone();
    let mut shape = ty.shape.raw().to_vec();
    shape[1] += c_end;
    out.shape = Shape(shape);
    out.strides = None;
    out
}

// ---------------------------------------------------------------------------
// The rewriters
// ---------------------------------------------------------------------------

/// ConvolutionRewriter (:130-191).
fn rewrite_convolution(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let op_creator = |rw: &mut PatternRewriter,
                      expanded_input: ValueId,
                      in_pad: i64,
                      out_pad: i64|
     -> Result<OpId, String> {
        let padded_filter = pad_conv_filter(rw, op, in_pad, out_pad)?;
        // bias/scale expansion: the corpus convs carry no bias operand
        let mut operands = vec![expanded_input, padded_filter];
        if rw.ctx.op(op).operands.len() > 2 {
            // IE::ExpandOp on the bias' C end (the N-dim padsEnd form of
            // the reference — a [OC] 1D bias pads its only dim)
            let bias = rw.ctx.op(op).operands[2];
            let bias_val = if out_pad == 0 {
                bias
            } else {
                // expand_activation_channels.cpp:167-176 — the bias pads
                // are rank-matched with the C dim (index 1) carrying the
                // pad (a [1,OC,1,1] bias pads to [1,OC+pad,1,1]; the
                // stage-2a form `vec![out_pad]` covered only the 1D
                // [OC] bias — the FC convs carry the 4D form)
                let bias_ty = rw.ctx.value(bias).ty.clone();
                let mut bias_pads_end = vec![0i64; bias_ty.shape.rank()];
                bias_pads_end[1] = out_pad;
                let loc = format!(
                    "{}.expand_bias",
                    rw.ctx.op(op).loc.clone().unwrap_or_default()
                );
                create_or_fold_expand(
                    rw,
                    op,
                    &loc,
                    bias,
                    vec![0; bias_ty.shape.rank()],
                    bias_pads_end,
                )
            };
            operands.push(bias_val);
        }
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_out = pad_type_c(&out_ty, out_pad);
        Ok(clone_with(rw, op, op, operands, new_out))
    };
    let calc = |_ctx: &IrContext, _op: OpId, pads: &[i64]| vec![0i64; pads.len()];
    general_rewrite(rw, op, op_creator, calc)
}

/// GroupConvolutionRewriter (:343-396) — the OC-only filter pad (the
/// DW form's per-group channel; `groups` becomes the PADDED output C),
/// the bias C pad, and the NCE input/output padding attrs
/// (getPaddingAttributes :94-105 — hasAutoPadding is off on this
/// config, the same recorded judgment as the Convolution rewriter).
fn rewrite_group_convolution(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let op_creator = |rw: &mut PatternRewriter,
                      expanded_input: ValueId,
                      _in_pad: i64,
                      out_pad: i64|
     -> Result<OpId, String> {
        let filter = rw.ctx.op(op).operands[1];
        let filter_ty = rw.ctx.value(filter).ty.clone();
        let padded_filter = if out_pad == 0 {
            filter
        } else {
            let mut filter_pads_end = vec![0i64; filter_ty.shape.rank()];
            filter_pads_end[0] = out_pad; // Dims4D::Filter::OC
            let loc = format!(
                "{}.expand_filter",
                rw.ctx.op(op).loc.clone().unwrap_or_default()
            );
            create_or_fold_expand(
                rw,
                op,
                &loc,
                filter,
                vec![0; filter_pads_end.len()],
                filter_pads_end,
            )
        };
        let mut operands = vec![expanded_input, padded_filter];
        if rw.ctx.op(op).operands.len() > 2 {
            let bias = rw.ctx.op(op).operands[2];
            let bias_ty = rw.ctx.value(bias).ty.clone();
            let padded_bias = if out_pad == 0 {
                bias
            } else {
                let mut bias_pads_end = vec![0i64; bias_ty.shape.rank()];
                bias_pads_end[1] = out_pad; // Dims4D::Act::C
                let loc = format!(
                    "{}.expand_bias",
                    rw.ctx.op(op).loc.clone().unwrap_or_default()
                );
                create_or_fold_expand(
                    rw,
                    op,
                    &loc,
                    bias,
                    vec![0; bias_pads_end.len()],
                    bias_pads_end,
                )
            };
            operands.push(padded_bias);
        }
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_out = pad_type_c(&out_ty, out_pad);
        let new_groups = new_out.shape.raw()[1];
        let new = clone_with(rw, op, op, operands, new_out);
        // getIntAttr(getContext(), newConvOutShape[C]) — the DW groups
        // grow with the padded output channels
        rw.ctx.set_attr(
            new,
            "groups",
            Attribute::Int {
                value: new_groups,
                width: 64,
            },
        );
        Ok(new)
    };
    general_rewrite(rw, op, op_creator, extract_meaningful_output)
}

/// MaxPoolRewriter (:96-127) — the MaxPool8 form.
fn rewrite_max_pool(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let op_creator = |rw: &mut PatternRewriter,
                      expanded_input: ValueId,
                      _in_pad: i64,
                      out_pad: i64|
     -> Result<OpId, String> {
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_out = pad_type_c(&out_ty, out_pad);
        Ok(clone_with(rw, op, op, vec![expanded_input], new_out))
    };
    general_rewrite(rw, op, op_creator, extract_meaningful_output)
}

/// EltwiseRewriter<IE::AddOp> (expand_activation_channels.hpp:98-144).
fn rewrite_add(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let op_creator = |rw: &mut PatternRewriter,
                      expanded_input1: ValueId,
                      _in_pad: i64,
                      out_pad: i64|
     -> Result<OpId, String> {
        let input1 = rw.ctx.op(op).operands[0];
        let input2 = rw.ctx.op(op).operands[1];
        let expanded_input2 = if input1 == input2 {
            expanded_input1
        } else if out_pad == 0 {
            input2
        } else {
            // calcPadsEnd(origShape, extendedShape) on the second input
            let orig = rw.ctx.value(input2).ty.clone();
            let extended = rw.ctx.value(expanded_input1).ty.clone();
            let pads_end: Vec<i64> = orig
                .shape
                .raw()
                .iter()
                .zip(extended.shape.raw().iter())
                .map(|(&a, &b)| b - a)
                .collect();
            let loc = format!(
                "{}.expand_input2",
                rw.ctx.op(op).loc.clone().unwrap_or_default()
            );
            create_or_fold_expand(rw, op, &loc, input2, vec![0; pads_end.len()], pads_end)
        };
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_out = pad_type_c(&out_ty, out_pad);
        Ok(clone_with(
            rw,
            op,
            op,
            vec![expanded_input1, expanded_input2],
            new_out,
        ))
    };
    general_rewrite(rw, op, op_creator, extract_meaningful_output)
}

/// SoftMaxRewriter (:542-560): the clone carries pad_size = inChanPadEnd.
fn rewrite_softmax(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let op_creator = |rw: &mut PatternRewriter,
                      expanded_input: ValueId,
                      in_pad: i64,
                      _out_pad: i64|
     -> Result<OpId, String> {
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = clone_with(rw, op, op, vec![expanded_input], out_ty);
        rw.ctx.set_attr(
            new,
            "pad_size",
            Attribute::Int {
                value: in_pad,
                width: 64,
            },
        );
        Ok(new)
    };
    general_rewrite(rw, op, op_creator, extract_meaningful_output)
}

/// MatMulRewriter (:211-343): the filter dims map input2 [.., IC, OC]
/// (transpose_b) — expansions on input1's IC dim, input2's IC + OC.
fn rewrite_matmul(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let (input1, input2, out_val) = {
        let od = rw.ctx.op(op);
        (od.operands[0], od.operands[1], od.results[0])
    };
    let tb = rw
        .ctx
        .get_attr(op, "transpose_b")
        .and_then(|a| match a {
            Attribute::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    let t2 = rw.ctx.value(input2).ty.clone();
    let t2_rank = t2.shape.rank();
    if t2_rank < 2 {
        return Ok(false);
    }
    let t2_dims = t2.shape.raw();
    let ic_dim = if tb { t2_rank - 1 } else { t2_rank - 2 };
    let oc_dim = if tb { t2_rank - 2 } else { t2_rank - 1 };
    let in_align = input_channel_alignment(rw.ctx, op);
    let out_align = output_channel_alignment(rw.ctx, op);
    let ic_pad = align_val_up(t2_dims[ic_dim], in_align) - t2_dims[ic_dim];
    let oc_pad = align_val_up(t2_dims[oc_dim], out_align) - t2_dims[oc_dim];

    let t1 = rw.ctx.value(input1).ty.clone();
    let t1_rank = t1.shape.rank();
    let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
    let mut expanded_input1 = input1;
    let mut expanded_input2 = input2;
    if ic_pad != 0 {
        // expandDimension(input1, transposeA ? rank-2 : rank-1)
        let d = t1_rank - 1;
        let mut pe = vec![0i64; t1_rank];
        pe[d] = ic_pad;
        expanded_input1 = create_or_fold_expand(
            rw,
            op,
            &format!("{loc}.expand_in1"),
            input1,
            vec![0; t1_rank],
            pe,
        );
        let mut pe2 = vec![0i64; t2_rank];
        pe2[ic_dim] = ic_pad;
        expanded_input2 = create_or_fold_expand(
            rw,
            op,
            &format!("{loc}.expand_in2_ic"),
            input2,
            vec![0; t2_rank],
            pe2,
        );
    }
    if oc_pad != 0 {
        let mut pe2 = vec![0i64; t2_rank];
        pe2[oc_dim] = oc_pad;
        expanded_input2 = create_or_fold_expand(
            rw,
            op,
            &format!("{loc}.expand_in2_oc"),
            expanded_input2,
            vec![0; t2_rank],
            pe2,
        );
    }

    let out_ty = rw.ctx.value(out_val).ty.clone();
    let mut new_out = out_ty.clone();
    let mut shape = out_ty.shape.raw().to_vec();
    let last = shape.len() - 1;
    shape[last] += oc_pad;
    new_out.shape = Shape(shape);
    new_out.strides = None;

    let new_op = clone_with(
        rw,
        op,
        op,
        vec![expanded_input1, expanded_input2],
        new_out.clone(),
    );
    let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new_op).loc = Some(format!("{base}.expanded"));

    if oc_pad == 0 {
        let res = rw.ctx.op(new_op).results[0];
        rw.replace_op(op, &[res]);
    } else {
        let offsets = vec![0i64; out_ty.shape.rank()];
        let sizes = out_ty.shape.raw().to_vec();
        let slice = create_slice(
            rw,
            op,
            &format!("{base}.matmul_slice_out"),
            rw.ctx.op(new_op).results[0],
            offsets,
            sizes,
            out_ty,
        );
        rw.replace_op(op, &[slice]);
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// The pass (safeRunOnFunc :822-837 — applyFullConversion semantics)
// ---------------------------------------------------------------------------

pub struct ExpandActivationChannelsPass;

impl Pass for ExpandActivationChannelsPass {
    fn name(&self) -> &'static str {
        "IE.expand-activation-channels"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/expand_activation_channels.cpp:810-837"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        const MODELED: [&str; 6] = [
            "IE.Convolution",
            "IE.GroupConvolution",
            "IE.MaxPool8",
            "IE.AvgPool",
            "IE.Add",
            "IE.MatMul",
        ];
        const REWRITERS: [&str; 5] = [
            "IE.Convolution",
            "IE.MaxPool8",
            "IE.AvgPool",
            "IE.Add",
            "IE.MatMul",
        ];
        for body in crate::vpux::passes::ie::func_bodies(ctx) {
            // the conversion-target walk: illegal MODELED ops must be
            // rewritten by their pattern or the pass fails loudly
            // (applyFullConversion — no silent skips)
            let ops: Vec<OpId> = ctx.walk_block(body);
            for op in ops {
                if !op_is_live(ctx, op) {
                    continue;
                }
                let name = ctx.op(op).name.to_string();
                if !MODELED.contains(&name.as_str()) {
                    continue;
                }
                if name == "IE.GroupConvolution" {
                    // MILE-13: the GroupConvolutionRewriter (:343-396) —
                    // the 28 DW convs from ConvertScaleShiftToDW reach
                    // the expansion (C=12 vs the 16 alignment)
                    if !verify_channels(ctx, op).unwrap_or(false) {
                        let mut rw = PatternRewriter::new(ctx);
                        rewrite_group_convolution(&mut rw, op).map_err(|e| PassError {
                            pass: "IE.expand-activation-channels",
                            message: e,
                        })?;
                    }
                    continue;
                }
                if !verify_channels(ctx, op).unwrap_or(false) {
                    if !REWRITERS.contains(&name.as_str()) {
                        return Err(PassError {
                            pass: "IE.expand-activation-channels",
                            message: format!("{name} is illegal but has no translated rewriter"),
                        });
                    }
                    // SoftMax expansion rides the same driver (the
                    // softmax rewriter is registered in the same set)
                    let mut rw = PatternRewriter::new(ctx);
                    let fired = match name.as_str() {
                        "IE.Convolution" => rewrite_convolution(&mut rw, op),
                        "IE.MaxPool8" | "IE.AvgPool" => rewrite_max_pool(&mut rw, op),
                        "IE.Add" => rewrite_add(&mut rw, op),
                        "IE.MatMul" => rewrite_matmul(&mut rw, op),
                        "IE.SoftMax" => rewrite_softmax(&mut rw, op),
                        _ => Ok(false),
                    }
                    .map_err(|e| PassError {
                        pass: "IE.expand-activation-channels",
                        message: e,
                    })?;
                    if !fired {
                        return Err(PassError {
                            pass: "IE.expand-activation-channels",
                            message: format!("{name} was illegal but its rewriter did not fire"),
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// The live-op check the conversion walk needs (ops may be replaced by
/// an earlier rewrite in the same walk).
fn op_is_live(ctx: &IrContext, op: OpId) -> bool {
    ctx.blocks.iter().any(|b| b.ops.contains(&op))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::types::{MemoryKind, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The mnist conv1 form: [1,1,28,28] NHWC input, [8,1,5,5] const
    /// filter, output [1,8,28,28] — IC 1 and OC 8 both misaligned vs 16:
    /// the expansion pads the input C to 16, the filter OC to 16 + IC to
    /// 16 (const-folded zero-padded content), the conv output to 16, and
    /// slices the meaningful [1,8,28,28] back out.
    #[test]
    fn conv_expands_channels() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 1, 28, 28], DimsOrder::NHWC));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mut bytes = Vec::new();
            for i in 0..200u16 {
                bytes.extend_from_slice(&i.to_le_bytes());
            }
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![8, 1, 5, 5], DimsOrder::OYXI)],
                body,
            );
            b.ctx()
                .set_attr(w, "content_bytes", Attribute::Bytes(bytes.into()));
            let wv = b.ctx().op(w).results[0];
            let conv = b.create(
                ie_name("Convolution"),
                vec![arg, wv],
                vec![f16(vec![1, 8, 28, 28], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(conv, "strides", Attribute::IntArray(vec![1, 1]));
            b.ctx()
                .set_attr(conv, "pads_begin", Attribute::IntArray(vec![2, 2]));
            b.ctx()
                .set_attr(conv, "pads_end", Attribute::IntArray(vec![2, 2]));
            b.ctx()
                .set_attr(conv, "dilations", Attribute::IntArray(vec![1, 1]));
            b.ctx().op_mut(conv).loc = Some("conv0".into());
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        ExpandActivationChannelsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the input is a block arg: an IE.Expand materializes; the
        // filter is a const: the padded filter FOLDS into a padded
        // const.Declare (createOrFold — the reference's Const expand
        // transform); the original const stays for the later DCE
        assert_eq!(
            names,
            vec![
                "const.Declare",
                "IE.Expand",
                "const.Declare",
                "IE.Convolution",
                "IE.Slice",
                "func.return"
            ]
        );
        let (expand, w, conv, slice) = (ops[1], ops[2], ops[3], ops[4]);
        // the input Expand pads C by 15
        assert_eq!(
            ctx.get_attr(expand, "pads_end")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 15, 0, 0][..])
        );
        // the padded filter const: [8+8 OC, 1+15 IC, 5, 5]
        assert_eq!(
            ctx.value(ctx.op(w).results[0]).ty.shape.raw(),
            vec![16, 16, 5, 5]
        );
        // the padded filter content: 16*16*25 elements, the original
        // bytes at their old positions, zeros in the padded regions
        if let Some(b) = ctx
            .get_attr(w, "content_bytes")
            .and_then(|a| a.as_byte_slice())
        {
            assert_eq!(b.len(), 16 * 16 * 25 * 2);
            // the [0,0,0,0] filter element is preserved
            assert_eq!(&b[0..4], &0u16.to_le_bytes().repeat(2));
            // the [7,0,4,4] element (value 199, the last original) at
            // its MEMORY-order offset in the padded OYXI tensor
            // (mem [O,Y,X,I] = [16,5,5,16]: o*400 + y*80 + x*16 + i)
            let off = (7 * 400 + 4 * 80 + 4 * 16 + 0) * 2;
            assert_eq!(&b[off..off + 2], &199u16.to_le_bytes());
            // the IC pad region (element [0,1,0,0], mem offset 1) is zero
            assert_eq!(&b[1 * 2..1 * 2 + 2], &0u16.to_le_bytes());
        } else {
            panic!("padded filter const has no content");
        }
        // the new conv: padded output type [1,16,28,28], the padded
        // operands, attrs carried
        assert_eq!(
            ctx.value(ctx.op(conv).results[0]).ty.shape.raw(),
            vec![1, 16, 28, 28]
        );
        assert_eq!(
            ctx.get_attr(conv, "strides").and_then(|a| a.as_int_array()),
            Some(&[1i64, 1][..])
        );
        // the output slice: offsets 0, sizes [1,8,28,28]
        assert_eq!(
            ctx.get_attr(slice, "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 8, 28, 28][..])
        );
    }

    /// An already-aligned conv (IC=OC=16): legal, untouched.
    #[test]
    fn aligned_conv_is_legal() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NHWC));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![16, 16, 1, 1], DimsOrder::OYXI)],
                body,
            );
            let wv = b.ctx().op(w).results[0];
            let conv = b.create(
                ie_name("Convolution"),
                vec![arg, wv],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(conv, "strides", Attribute::IntArray(vec![1, 1]));
            b.ctx()
                .set_attr(conv, "pads_begin", Attribute::IntArray(vec![0, 0]));
            b.ctx()
                .set_attr(conv, "pads_end", Attribute::IntArray(vec![0, 0]));
            b.ctx()
                .set_attr(conv, "dilations", Attribute::IntArray(vec![1, 1]));
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        ExpandActivationChannelsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec!["const.Declare", "IE.Convolution", "func.return"]
        );
    }

    /// The zdec2-Add form: [1,1,8,128] NHWC (logical C=1) — both inputs
    /// expanded to C=16, the Add cloned with the padded output + sliced.
    #[test]
    fn add_expands_channels() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let a1 = ctx.add_block_arg(body, f16(vec![1, 1, 8, 128], DimsOrder::NHWC));
        let a2 = ctx.add_block_arg(body, f16(vec![1, 1, 8, 128], DimsOrder::NHWC));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                ie_name("Add"),
                vec![a1, a2],
                vec![f16(vec![1, 1, 8, 128], DimsOrder::NHWC)],
                body,
            );
            b.ctx().op_mut(add).loc = Some("add0".into());
            let av = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        ExpandActivationChannelsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Expand",
                "IE.Expand",
                "IE.Add",
                "IE.Slice",
                "func.return"
            ]
        );
        // both inputs padded C 1 -> 16 (pads_end [0,15,0,0])
        for &e in &[ops[0], ops[1]] {
            assert_eq!(
                ctx.get_attr(e, "pads_end").and_then(|a| a.as_int_array()),
                Some(&[0i64, 15, 0, 0][..])
            );
        }
        // the new Add's output [1,16,8,128], sliced back to [1,1,8,128]
        assert_eq!(
            ctx.value(ctx.op(ops[2]).results[0]).ty.shape.raw(),
            vec![1, 16, 8, 128]
        );
        assert_eq!(
            ctx.get_attr(ops[3], "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1, 8, 128][..])
        );
    }

    /// The m4 MatMul form: [4,128]x[128,8] (batched to 4D by the earlier
    /// stages) — OC 8 pads to 16 on input2's OC dim + the output slice.
    #[test]
    fn matmul_expands_output_channels() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let i1 = ctx.add_block_arg(body, f16(vec![1, 1, 4, 128], DimsOrder::NHWC));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mut bytes = Vec::new();
            for i in 0..1024u16 {
                bytes.extend_from_slice(&i.to_le_bytes());
            }
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 1, 128, 8], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(w, "content_bytes", Attribute::Bytes(bytes.into()));
            let wv = b.ctx().op(w).results[0];
            let mm = b.create(
                ie_name("MatMul"),
                vec![i1, wv],
                vec![f16(vec![1, 1, 4, 8], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(mm, "transpose_a", Attribute::Bool(false));
            b.ctx().set_attr(mm, "transpose_b", Attribute::Bool(false));
            b.ctx().op_mut(mm).loc = Some("mm0".into());
            let mv = b.ctx().op(mm).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        ExpandActivationChannelsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // IC 128 is aligned; OC 8 pads to 16: the input2 expansion FOLDS
        // into a padded const ([1,1,128,16], zeros in the pad tail) +
        // matmul + the output slice
        assert_eq!(
            names,
            vec![
                "const.Declare",
                "const.Declare",
                "IE.MatMul",
                "IE.Slice",
                "func.return"
            ]
        );
        let padded_w = ops[1];
        assert_eq!(
            ctx.value(ctx.op(padded_w).results[0]).ty.shape.raw(),
            vec![1, 1, 128, 16]
        );
        if let Some(b) = ctx
            .get_attr(padded_w, "content_bytes")
            .and_then(|a| a.as_byte_slice())
        {
            assert_eq!(b.len(), 128 * 16 * 2);
            // the pad tail (element [0,0,0,8]) is zero
            assert_eq!(&b[8 * 2..8 * 2 + 2], &0u16.to_le_bytes());
            // the original [0,0,0,7] element survives
            assert_eq!(&b[7 * 2..7 * 2 + 2], &7u16.to_le_bytes());
        } else {
            panic!("padded matmul const has no content");
        }
        assert_eq!(
            ctx.value(ctx.op(ops[2]).results[0]).ty.shape.raw(),
            vec![1, 1, 4, 16]
        );
        assert_eq!(
            ctx.get_attr(ops[3], "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1, 4, 8][..])
        );
    }
}
