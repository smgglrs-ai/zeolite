//! VPU.ConvertOpToDMAForPerformantExecution — dialect/VPU/transforms/
//! passes/convert_op_to_dma_for_performant_execution.cpp (685 l), 1:1.
//!
//! The performant-DMA conversion of `VPU.GatherOp`: four
//! `walkAndApplyPatterns` rounds (safeRunOnFunc :655-675) —
//! ExpandIndices (the big-element chunk-granular re-derivation),
//! TileGatherElement + TileGatherIndices (the adaption tiling round),
//! MoveToDMAGather (THE corpus-firing rewrite: a GatherDMA-legal
//! Gather becomes Gather + i64 indices + `VPU.GatherDMAOp`), and
//! ConvertGatherDMATo4D (the SplitOverBatch-eligible 4D reshape).
//!
//! # The corpus firing surface (dump-derived, live evidence)
//!
//! `scripts/vpux-refdump.sh` at this pass, BEFORE/AFTER:
//! - **zattn-gqa-rot** (2 Gathers, `tensor<1x1x8x64xf16>` inputs, axis
//!   2, indices `[4]xi32` dynamic): MoveToDMAGather fires on BOTH —
//!   per Gather: `Reshape(indices → [1,1,4,1])` + `Convert(→ i64)` +
//!   `GatherDMA {axis_value=2, batch_dims=0, addressing_mode=1}` +
//!   the identity output `Reshape` (the reference's own AFTER form;
//!   the identity reshape SURVIVES — walkAndApplyPatterns does not
//!   fold, and `VPU::ReshapeOp::fold` only folds const-fed inputs).
//!   addressing_mode = INDEXED because axis 2 == C and the new 4D
//!   indices pass `GatherDMAOp::checkStrategyCompatibility(SOH, 1)`.
//! - **zdec2** (1 Gather, `tensor<96x128xf16>`, axis 0, indices
//!   `[8]xi32` dynamic): the same chain with indices reshaped to
//!   `[8,1]` and NO addressing_mode attr (axis 0 is neither C nor H).
//! - ExpandIndices / TileGatherElement / TileGatherIndices never fire
//!   on the corpus Gathers (both fail `isLegalConvertToGatherDMA`
//!   under the element/indices tiling flags — the per-index element
//!   size is 256/512 B, far under the 40XX 4096 B limit, and the
//!   index counts 4/8 are far under the 65536 list limit); their
//!   rewrite bodies (fillDividedTiles/applyTileStrategy — the same
//!   tiling machinery `VPU.TilingStrategyAssignment` needs) are the
//!   recorded loud gap: the match gates are 1:1, a gather that PASSES
//!   one errors loudly naming the machinery.
//! - ConvertGatherDMATo4D never fires on the corpus GatherDMAs
//!   (`isOutermostGatherDMAWithLowBit` requires ≤8-bit elements; the
//!   corpus data is f16). The body IS translated (the plain
//!   reshape-pair rewrite).

use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.ConvertOpToDMAForPerformantExecution";

/// gather_dma_constants.hpp:19-22 — `VPU::arch40xx::
/// DMA_MAX_INDICES_LIST_LENGTH` (the scatter-gather list limit on
/// NPU4).
const DMA_MAX_INDICES_LIST_LENGTH: i64 = 65_536;
/// gather_dma_constants.hpp:21 — `VPU::arch40xx::
/// GATHER_DMA_MAX_ELEMENT_SIZE` (BYTES per gathered index).
const GATHER_DMA_MAX_ELEMENT_SIZE: i64 = 4096;

/// `VPU::GatherAddressingMode` (attributes.td:1050-1058): ABSOLUTE=0,
/// INDEXED=1, SIGNED_INDEX=2.
const GATHER_ADDRESSING_INDEXED: i64 = 1;

fn gather_axis_value(ctx: &IrContext, op: OpId) -> i64 {
    // getAxisValue(): the axis_value attr (the importer folds the axis
    // constant into it). The substrate's IE-side import spells the
    // folded attr "axis" (frontend/ie.rs parse_gather) and the DRR
    // rename carries it verbatim — the two spellings of the same
    // folded IntAttr (recorded judgment, same as the split-axis
    // resolution in one_shot_bufferize.rs).
    ctx.get_attr(op, "axis_value")
        .and_then(|a| a.as_int())
        .or_else(|| ctx.get_attr(op, "axis").and_then(|a| a.as_int()))
        .unwrap_or(0)
}

fn gather_batch_dims(ctx: &IrContext, op: OpId) -> i64 {
    ctx.get_attr(op, "batch_dims")
        .and_then(|a| a.as_int())
        .unwrap_or(0)
}

fn total_size(ty: &NdType) -> i64 {
    ty.shape.raw().iter().product::<i64>()
}

/// `VPU::isLegalConvertToGatherDMA` (gather_dma_utils.cpp:12-57) —
/// the shared legality gate. `check_dims_before_axis` is the
/// ExpandIndices>1 arm's extra flag (default true).
fn is_legal_convert_to_gather_dma(
    ctx: &IrContext,
    op: OpId,
    is_element_tile: bool,
    is_indices_tile: bool,
    check_dims_before_axis: bool,
) -> bool {
    let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
    let in_ty = ctx.value_type(ctx.op(op).operands[0]).clone();
    let indices_ty = ctx.value_type(ctx.op(op).operands[1]).clone();

    // For GatherDMA all dimensions before axis dimension must be 1
    let axis = gather_axis_value(ctx, op) as usize;
    let mut dims_before_axis = 1i64;
    for i in 0..axis {
        dims_before_axis *= in_ty.shape.raw()[i];
    }
    if check_dims_before_axis && dims_before_axis != 1 {
        return false;
    }

    let number_of_indices = total_size(&indices_ty);
    if number_of_indices > DMA_MAX_INDICES_LIST_LENGTH {
        return is_indices_tile;
    }

    // (outElems / (numIndices * dimsBeforeAxis)) * elemBits
    let elem_out_bits = out_ty.elem_type.bit_width() as i64;
    let dma_element_size_in_bit =
        (total_size(&out_ty) / (number_of_indices * dims_before_axis)) * elem_out_bits;
    if dma_element_size_in_bit > GATHER_DMA_MAX_ELEMENT_SIZE * 8 {
        return is_element_tile;
    }

    !is_element_tile && !is_indices_tile
}

/// gather_dma_utils.cpp:124-146 — axis==0 && batch_dims==0 && elem
/// bits ≤ 8 (the only SplitOverBatch-eligible sub-class).
fn is_outermost_gather_dma_with_low_bit(ctx: &IrContext, op: OpId) -> bool {
    let has = |n: &str| ctx.get_attr(op, n).and_then(|a| a.as_int()).is_some();
    if !has("axis_value") || !has("batch_dims") {
        return false;
    }
    if gather_axis_value(ctx, op) != 0 || gather_batch_dims(ctx, op) != 0 {
        return false;
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    (out_ty.elem_type.bit_width() as i64) <= 8
}

/// `VPU::shouldConvertUseMultiShaves` (sw_utils.cpp:2350-2368) — i64
/// input always true; a widening convert to i64 uses the 2048
/// threshold; otherwise 8192 (TILING_THRESHOLD_FOR_CONVERT, sw_utils
/// :40).
fn should_convert_use_multi_shaves(input_ty: &NdType, output_ty: &NdType) -> bool {
    if input_ty.elem_type == ElemType::I64 {
        return true;
    }
    let total = total_size(input_ty);
    if output_ty.elem_type == ElemType::I64 {
        return total >= 2048;
    }
    total >= 8192
}

/// `handleNegativeIndices` (:493-520) — GatherDMA indices only support
/// positive values; a CONST-fed index list with negatives is
/// re-materialized with the negatives normalized by the axis size (and
/// the storage widened to i64). Dynamic indices return unchanged (the
/// reference's own TODO E#149660).
fn handle_negative_indices(
    ctx: &mut IrContext,
    indices: ValueId,
    data_shape: &[i64],
    axis: usize,
    anchor: OpId,
) -> ValueId {
    let Some(decl) = ctx.defining_op(indices) else {
        return indices;
    };
    if ctx.op(decl).name != OpName::new("const", "Declare") {
        return indices;
    }
    let content: Option<Vec<u8>> = match ctx.get_attr(decl, "content_bytes") {
        Some(crate::vpux::ir::Attribute::Bytes(b)) => Some(b.clone()),
        _ => match ctx.get_attr(decl, "content") {
            Some(crate::vpux::ir::Attribute::Bytes(b)) => Some(b.clone()),
            _ => None,
        },
    };
    let Some(bytes) = content else {
        return indices;
    };
    // getValues<int64_t>: the corpus index consts are SI32 storage —
    // read as 4-byte LE words (the substrate const form)
    if bytes.len() % 4 != 0 {
        return indices;
    }
    let mut values: Vec<i64> = bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
        .collect();
    if !values.iter().any(|&v| v < 0) {
        return indices;
    }
    for v in values.iter_mut() {
        if *v < 0 {
            *v += data_shape[axis];
        }
    }
    let in_ty = ctx.value_type(indices).clone();
    let storage_ty = NdType::new(
        in_ty.shape.clone(),
        in_ty.order,
        ElemType::I64,
        in_ty.mem_kind,
    );
    let new_bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| (*v as i64).to_le_bytes())
        .collect();
    let loc = ctx.op(decl).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![storage_ty],
        Some(loc),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(
        new,
        "content_bytes",
        crate::vpux::ir::Attribute::Bytes(new_bytes),
    );
    ctx.op(new).results[0]
}

/// `hasTilingDoneToBenefitAbsAddressing` (:523-537) — the Gather's
/// single user must be a Concat tiling exactly the axis+1 dim (a
/// non-Concat user passes: the dyn_cast fails and the checks skip).
fn has_tiling_done_to_benefit_abs_addressing(ctx: &IrContext, op: OpId) -> bool {
    let gather_axis = gather_axis_value(ctx, op);
    let out = ctx.op(op).results[0];
    // `if (auto concatOp = dyn_cast_or_null<VPU::ConcatOp>(*users.begin()))`
    // — a non-Concat first user skips the concat-axis checks entirely
    // (return true). The Concat arm requires the single-axis
    // axis+1 tiling check (getConcatAxes); the corpus Gather users are
    // RoPE/AffineReshape (NOT Concat), so the arm is unreachable on
    // the corpus — a Concat user conservatively FAILS the check (a
    // false negative only skips the addressing-mode attr, never
    // produces a wrong one).
    if ctx
        .value(out)
        .uses
        .iter()
        .next()
        .map(|u| ctx.op(u.op).name == OpName::new("VPU", "Concat"))
        .unwrap_or(false)
    {
        return false;
    }
    let _ = gather_axis;
    true
}

/// `GatherDMAOp::checkStrategyCompatibility` (gather_dma.cpp:137-157).
fn gather_dma_check_strategy_compatibility(
    indices_ty: &NdType,
    output_ty: &NdType,
    strategy_soh: bool,
    num_tiles: i64,
) -> bool {
    // indicesShape.size() != 4 -> false
    if indices_ty.shape.raw().len() != 4 {
        return false;
    }
    let is = indices_ty.shape.raw();
    let os = output_ty.shape.raw();
    if strategy_soh {
        // SplitOverHeight: indices[H]==1 && output[H] >= numTiles
        // (Dims4D::Act::H = 2)
        return is[2] == 1 && os[2] >= num_tiles;
    }
    // SplitOverWidth: indices[W]==1 && output[W] >= numTiles
    is[3] == 1 && os[3] >= num_tiles
}

/// `canHaveMulticlusteringToBenefitAbsAddressing` (:540-555) — the
/// oracle device configures ONE tile (numTile = 1).
fn can_have_multiclustering_to_benefit_abs_addressing(
    gather_axis: i64,
    indices_ty: &NdType,
    output_ty: &NdType,
) -> bool {
    // Dims4D::Act (NCHW): N=0, C=1, H=2, W=3
    const ACT_C: i64 = 1;
    const ACT_H: i64 = 2;
    if gather_axis == ACT_C
        && gather_dma_check_strategy_compatibility(indices_ty, output_ty, true, 1)
    {
        return true;
    }
    if gather_axis == ACT_H
        && gather_dma_check_strategy_compatibility(indices_ty, output_ty, false, 1)
    {
        return true;
    }
    false
}

/// `takeOpLoc` — the rewriter's suffixed location.
fn loc_of(ctx: &IrContext, op: OpId, suffix: &str) -> String {
    crate::vpux::dialect::ie::take_op_loc(ctx, op, suffix)
}

/// `builder.createOrFold<VPU::ReshapeOp>` — the REAL createOrFold
/// semantics (mile-22, the LLM-graph divergence owner): a const-fed
/// Reshape FOLDS (`VPU::ReshapeOp::fold`, reshape.cpp:39-46 —
/// `ContentAttr.transform().reshape(...)`), materializing a NEW
/// const.Declare whose type carries the new shape; the single-use
/// source const is cleaned up with it (the dump-pinned form:
/// ds22-afol-entry.ir's folded indices const REPLACES the source
/// `index2FAdd` const, net const count 0). Dynamic-input reshapes
/// are plain creates (the reference's own output form keeps even the
/// IDENTITY output reshape).
fn create_vpu_reshape(
    ctx: &mut IrContext,
    anchor: OpId,
    input: ValueId,
    new_shape: &[i64],
    suffix: &str,
) -> ValueId {
    if let Some(v) = try_fold_const_reshape(ctx, anchor, input, new_shape) {
        return v;
    }
    let in_ty = ctx.value_type(input).clone();
    let out_ty = NdType::new(
        Shape(new_shape.to_vec()),
        DimsOrder::from_num_dims(new_shape.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let loc = loc_of(ctx, anchor, suffix);
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPU", "Reshape"),
        vec![input],
        vec![out_ty],
        Some(loc),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(
        op,
        "shape_value",
        crate::vpux::ir::Attribute::IntArray(new_shape.to_vec()),
    );
    ctx.op(op).results[0]
}

/// The folded arm of `createOrFold<VPU::ReshapeOp>` — a reshape of
/// const content is pure metadata (the byte window is unchanged;
/// ContentAttr's Reshape transform).
fn try_fold_const_reshape(
    ctx: &mut IrContext,
    anchor: OpId,
    input: ValueId,
    new_shape: &[i64],
) -> Option<ValueId> {
    let (decl, bytes) = const_decl_content(ctx, input)?;
    let in_ty = ctx.value_type(input).clone();
    let out_ty = NdType::new(
        Shape(new_shape.to_vec()),
        DimsOrder::from_num_dims(new_shape.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    Some(materialize_folded_const(ctx, anchor, decl, out_ty, bytes))
}

/// `builder.createOrFold<VPU::ConvertOp>` — the dstElemType carrier
/// with the const-fold arm (`VPU::ConvertOp::fold`, convert.cpp:16-26
/// — `attr.transform().castElemType(dst)`): a const-fed Convert
/// re-encodes the content bytes at the destination element class and
/// materializes a NEW const.Declare (the LLM graph's i64 indices
/// const — the dump's `[#const.CastElemType<i64>]` form). Dynamic
/// operands take the real op.
fn create_vpu_convert(
    ctx: &mut IrContext,
    anchor: OpId,
    input: ValueId,
    dst: ElemType,
    suffix: &str,
) -> ValueId {
    if let Some(v) = try_fold_const_convert(ctx, anchor, input, dst) {
        return v;
    }
    let in_ty = ctx.value_type(input).clone();
    let out_ty = NdType::new(in_ty.shape.clone(), in_ty.order, dst, in_ty.mem_kind);
    let loc = if suffix.is_empty() {
        ctx.op(anchor).loc.clone().unwrap_or_default()
    } else {
        loc_of(ctx, anchor, suffix)
    };
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPU", "Convert"),
        vec![input],
        vec![out_ty],
        Some(loc),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(
        op,
        "dst_elem_type",
        crate::vpux::ir::Attribute::Str(dst.name().to_string()),
    );
    ctx.op(op).results[0]
}

/// The folded arm of `createOrFold<VPU::ConvertOp>` — the byte-level
/// CastElemType. Integer classes re-encode through i64 values, f32
/// and f64 through f64; the byte-exact classes and the forms this
/// substrate cannot re-encode (sub-byte packed, f16/bf16) fall back
/// to the real Convert op (a recorded divergence — no such form fires
/// today: the corpus indices are dynamic, the LLM graph's are si32).
fn try_fold_const_convert(
    ctx: &mut IrContext,
    anchor: OpId,
    input: ValueId,
    dst: ElemType,
) -> Option<ValueId> {
    let (decl, bytes) = const_decl_content(ctx, input)?;
    let in_ty = ctx.value_type(input).clone();
    let src = in_ty.elem_type;
    let new_bytes = reencode_const_bytes(&bytes, src, dst)?;
    let out_ty = NdType::new(in_ty.shape.clone(), in_ty.order, dst, in_ty.mem_kind);
    Some(materialize_folded_const(ctx, anchor, decl, out_ty, new_bytes))
}

/// The const operand of a fold: a const.Declare with readable content
/// bytes (the substrate's `content_bytes` window — the storage-class
/// bytes of the result type).
fn const_decl_content(ctx: &IrContext, input: ValueId) -> Option<(OpId, Vec<u8>)> {
    let decl = ctx.defining_op(input)?;
    if ctx.op(decl).name != OpName::new("const", "Declare") {
        return None;
    }
    let bytes = match ctx.get_attr(decl, "content_bytes") {
        Some(crate::vpux::ir::Attribute::Bytes(b)) => b.clone(),
        _ => match ctx.get_attr(decl, "content") {
            Some(crate::vpux::ir::Attribute::Bytes(b)) => b.clone(),
            _ => return None,
        },
    };
    Some((decl, bytes))
}

/// Materialize the folded constant: the new const.Declare takes the
/// transformed type + bytes. Both the source and the product join the
/// pass's fold chain — the pass-end sweep erases the members with no
/// remaining use (the dump-pinned form: ds22-afol-entry.ir's folded
/// indices const REPLACES the single-use source `index2FAdd` const
/// and every intermediate fold product, net const count 0; the
/// reference's own createOrFold chain nets the same IR — the exact
/// internal erase path is not recoverable black-box, the AFTER dump
/// is the contract).
fn materialize_folded_const(
    ctx: &mut IrContext,
    anchor: OpId,
    source: OpId,
    ty: NdType,
    bytes: Vec<u8>,
) -> ValueId {
    let loc = ctx.op(source).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        Some(loc),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(
        new,
        "content_bytes",
        crate::vpux::ir::Attribute::Bytes(bytes),
    );
    FOLD_CHAIN.with(|c| c.borrow_mut().extend([source, new]));
    ctx.op(new).results[0]
}

thread_local! {
    /// The consts touched by this pass's createOrFold chain (sources
    /// + products) — the pass-end sweep's candidate set.
    static FOLD_CHAIN: std::cell::RefCell<Vec<OpId>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The pass-end fold-chain sweep: erase every chain const whose
/// result has no remaining use (the rewritten gather released the
/// source; the superseded intermediates released each other).
fn sweep_dead_fold_consts(ctx: &mut IrContext) {
    let chain = FOLD_CHAIN.with(|c| std::mem::take(&mut *c.borrow_mut()));
    for op in chain {
        if ctx.op(op).block.is_none() {
            continue; // already erased
        }
        let dead = ctx
            .op(op)
            .results
            .iter()
            .all(|&r| ctx.value(r).uses.is_empty());
        if dead {
            ctx.erase_op(op);
        }
    }
}

/// The byte-level CastElemType: read every element at the source
/// class, write it at the destination class.
fn reencode_const_bytes(bytes: &[u8], src: ElemType, dst: ElemType) -> Option<Vec<u8>> {
    if src == dst {
        return Some(bytes.to_vec());
    }
    if src.is_integer() && dst.is_integer() {
        let src_w = (src.bit_width() / 8) as usize;
        let dst_w = (dst.bit_width() / 8) as usize;
        if src_w == 0 || dst_w == 0 || bytes.len() % src_w != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(bytes.len() / src_w * dst_w);
        for chunk in bytes.chunks_exact(src_w) {
            let v = read_int_word(chunk, src)?;
            out.extend_from_slice(&write_int_word(v, dst)?);
        }
        return Some(out);
    }
    if src.is_float() && dst.is_float() {
        let (src_w, dst_w) = (
            (src.bit_width() / 8) as usize,
            (dst.bit_width() / 8) as usize,
        );
        if src_w == 0 || dst_w == 0 || bytes.len() % src_w != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(bytes.len() / src_w * dst_w);
        for chunk in bytes.chunks_exact(src_w) {
            let v = match (src, src_w) {
                (ElemType::F32, 4) => {
                    f32::from_le_bytes(chunk.try_into().ok()?) as f64
                }
                (ElemType::F64, 8) => f64::from_le_bytes(chunk.try_into().ok()?),
                _ => return None,
            };
            match (dst, dst_w) {
                (ElemType::F32, 4) => out.extend_from_slice(&(v as f32).to_le_bytes()),
                (ElemType::F64, 8) => out.extend_from_slice(&v.to_le_bytes()),
                _ => return None,
            }
        }
        return Some(out);
    }
    None
}

fn read_int_word(chunk: &[u8], ty: ElemType) -> Option<i64> {
    let raw = match ty.bit_width() {
        8 => chunk[0] as u64,
        16 => u16::from_le_bytes(chunk.try_into().ok()?) as u64,
        32 => u32::from_le_bytes(chunk.try_into().ok()?) as u64,
        64 => u64::from_le_bytes(chunk.try_into().ok()?),
        _ => return None,
    };
    Some(raw as i64)
}

fn write_int_word(v: i64, ty: ElemType) -> Option<Vec<u8>> {
    match ty.bit_width() {
        8 => Some(vec![v as u8]),
        16 => Some((v as u16).to_le_bytes().to_vec()),
        32 => Some((v as u32).to_le_bytes().to_vec()),
        64 => Some(v.to_le_bytes().to_vec()),
        _ => None,
    }
}

/// `VPU::GatherDMAOp::create` — input, i64 indices, axis_value,
/// batch_dims (+ addressing_mode when the ABS-addressing benefit
/// checks pass).
fn create_gather_dma(
    ctx: &mut IrContext,
    anchor: OpId,
    input: ValueId,
    indices: ValueId,
    axis_value: i64,
    batch_dims: i64,
    addressing_mode: Option<i64>,
    suffix: &str,
) -> OpId {
    let in_ty = ctx.value_type(input).clone();
    let indices_count = total_size(ctx.value_type(indices));
    let out_shape: Vec<i64> = {
        // the GatherDMA output: the input shape with the axis dim
        // replaced by the index count (the gather semantics)
        let mut s = in_ty.shape.raw().to_vec();
        s[axis_value as usize] = indices_count;
        s
    };
    let out_ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(in_ty.shape.raw().len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let loc = loc_of(ctx, anchor, suffix);
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPU", "GatherDMA"),
        vec![input, indices],
        vec![out_ty],
        Some(loc),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(
        op,
        "axis_value",
        crate::vpux::ir::Attribute::Int {
            value: axis_value,
            width: 64,
        },
    );
    ctx.set_attr(
        op,
        "batch_dims",
        crate::vpux::ir::Attribute::Int {
            value: batch_dims,
            width: 64,
        },
    );
    if let Some(mode) = addressing_mode {
        ctx.set_attr(
            op,
            "addressing_mode",
            crate::vpux::ir::Attribute::Int {
                value: mode,
                width: 64,
            },
        );
    }
    op
}

// ---------------------------------------------------------------------------
// The patterns
// ---------------------------------------------------------------------------

/// `ExpandIndices` (:90-241) — the big-element Gather re-derivation
/// (chunk-granular sub-indices). THE MATCH GATES ARE 1:1; the rewrite
/// body (the eltwise index arithmetic + the chunked Gather) is
/// chained behind the same applyTileStrategy machinery
/// TilingStrategyAssignment needs — a gather passing the gates errors
/// loudly (no corpus form: both corpus Gathers fail
/// isLegalConvertToGatherDMA under the element-tile flag — their
/// per-index element size is 256/512 B against the 4096 B limit).
struct ExpandIndices;

impl RewritePattern for ExpandIndices {
    fn name(&self) -> &'static str {
        "ExpandIndices"
    }
    fn reference(&self) -> &'static str {
        "convert_op_to_dma_for_performant_execution.cpp:90-241"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Gather"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &*rw.ctx;
        if ctx.op(op).name != OpName::new("VPU", "Gather") {
            return Ok(false);
        }
        // :107-114 — a const index list with negatives bails (the
        // index arithmetic would defeat the normalization)
        let indices = ctx.op(op).operands[1];
        if let Some(decl) = ctx.defining_op(indices) {
            if ctx.op(decl).name == OpName::new("const", "Declare") {
                if let Some(crate::vpux::ir::Attribute::Bytes(b)) = ctx
                    .get_attr(decl, "content_bytes")
                    .or_else(|| ctx.get_attr(decl, "content"))
                {
                    if b.chunks_exact(4)
                        .any(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) < 0)
                    {
                        return Ok(false);
                    }
                }
            }
        }
        let axis = gather_axis_value(ctx, op) as usize;
        let in_ty = ctx.value_type(ctx.op(op).operands[0]).clone();
        let mut dims_before_axis = 1i64;
        for i in 0..axis {
            dims_before_axis *= in_ty.shape.raw()[i];
        }
        let legal = if dims_before_axis == 1 {
            is_legal_convert_to_gather_dma(ctx, op, true, false, true)
                && gather_batch_dims(ctx, op) == 0
        } else {
            is_legal_convert_to_gather_dma(ctx, op, false, false, false)
        };
        if !legal {
            return Ok(false);
        }
        Err(format!(
            "ExpandIndices matched 'VPU.Gather' at {:?} — the chunk-granular rewrite \
             (convert_op_to_dma_for_performant_execution.cpp:168-240) needs the \
             applyTileStrategy/eltwise index machinery that is not translated \
             (the VPU.TilingStrategyAssignment gap owner); no corpus gather \
             reaches here (the corpus element sizes are 256/512 B against the \
             4096 B GATHER_DMA_MAX_ELEMENT_SIZE)",
            ctx.op(op).loc
        ))
    }
}

/// `TileGatherElement` (:247-316) / `TileGatherIndices`
/// (:322-383) — the adaption tiling round. Same treatment: the gates
/// are 1:1 (isLegalConvertToGatherDMA under the respective tiling
/// flag), the body is applyTileStrategy.
struct TileGather {
    element_tile: bool,
    indices_tile: bool,
}

impl RewritePattern for TileGather {
    fn name(&self) -> &'static str {
        if self.element_tile {
            "TileGatherElement"
        } else {
            "TileGatherIndices"
        }
    }
    fn reference(&self) -> &'static str {
        if self.element_tile {
            "convert_op_to_dma_for_performant_execution.cpp:247-316"
        } else {
            "convert_op_to_dma_for_performant_execution.cpp:322-383"
        }
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Gather"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &*rw.ctx;
        if ctx.op(op).name != OpName::new("VPU", "Gather") {
            return Ok(false);
        }
        if !is_legal_convert_to_gather_dma(ctx, op, self.element_tile, self.indices_tile, true) {
            return Ok(false);
        }
        Err(format!(
            "{} matched 'VPU.Gather' at {:?} — the adaption tiling \
             (fillDividedTiles + applyTileStrategy) is not translated (the \
             VPU.TilingStrategyAssignment gap owner); no corpus gather \
             reaches here (the corpus index counts are 4/8 against the \
             65536 DMA_MAX_INDICES_LIST_LENGTH)",
            self.name(),
            ctx.op(op).loc
        ))
    }
}

/// `MoveToDMAGather` (:478-638) — THE corpus-firing rewrite.
struct MoveToDMAGather;

impl RewritePattern for MoveToDMAGather {
    fn name(&self) -> &'static str {
        "MoveToDMAGather"
    }
    fn reference(&self) -> &'static str {
        "convert_op_to_dma_for_performant_execution.cpp:478-638"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Gather"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        if ctx.op(op).name != OpName::new("VPU", "Gather") {
            return Ok(false);
        }
        if !is_legal_convert_to_gather_dma(ctx, op, false, false, true) {
            return Ok(false);
        }
        let input = ctx.op(op).operands[0];
        let indices = ctx.op(op).operands[1];
        let output = ctx.op(op).results[0];
        let input_ty = ctx.value_type(input).clone();
        let output_ty = ctx.value_type(output).clone();
        let axis = gather_axis_value(ctx, op) as usize;
        let batch_dims = gather_batch_dims(ctx, op);

        // :567 — normalize const-fed negative indices
        let indices = handle_negative_indices(ctx, indices, input_ty.shape.raw(), axis, op);

        // :574-587 — fuse the indices into one dim aligned with the
        // axis dim of the input, fill the rest with 1s
        let rank = input_ty.shape.raw().len();
        let mut new_indices_shape = vec![1i64; rank];
        new_indices_shape[axis] = total_size(ctx.value_type(indices));
        let reshape_indices =
            create_vpu_reshape(ctx, op, indices, &new_indices_shape, "reshape_indices");

        // :589-617 — HW requirement: each list entry must be 64 bits;
        // non-4D indices get the reshape-to-4d round trip only when
        // the multi-shave benefit says so
        let reshape_indices_ty = ctx.value_type(reshape_indices).clone();
        let should_convert_to_4d = reshape_indices_ty.shape.raw().len() != 4 && {
            let widened = NdType::new(
                reshape_indices_ty.shape.clone(),
                reshape_indices_ty.order,
                ElemType::I64,
                reshape_indices_ty.mem_kind,
            );
            should_convert_use_multi_shaves(&reshape_indices_ty, &widened)
        };
        let convert_indices = if should_convert_to_4d {
            let total = total_size(&reshape_indices_ty);
            let to4d =
                create_vpu_reshape(ctx, op, reshape_indices, &[1, total, 1, 1], "reshape_to_4d");
            let converted = create_vpu_convert(ctx, op, to4d, ElemType::I64, "");
            create_vpu_reshape(
                ctx,
                op,
                converted,
                reshape_indices_ty.shape.raw(),
                "reshape_from_4d",
            )
        } else {
            create_vpu_convert(ctx, op, reshape_indices, ElemType::I64, "")
        };

        // :619-630 — the GatherDMA + the INDEXED addressing-mode
        // decision (E#175972: ABSOLUTE stays disabled; the tiling +
        // multicluster benefit checks gate INDEXED)
        let gather_dma = create_gather_dma(
            ctx,
            op,
            input,
            convert_indices,
            axis as i64,
            batch_dims,
            None,
            "chunked",
        );
        let converted_indices_ty = ctx.value_type(convert_indices).clone();
        let gather_axis = axis as i64;
        if has_tiling_done_to_benefit_abs_addressing(ctx, op)
            && can_have_multiclustering_to_benefit_abs_addressing(
                gather_axis,
                &converted_indices_ty,
                &output_ty,
            )
        {
            ctx.set_attr(
                gather_dma,
                "addressing_mode",
                crate::vpux::ir::Attribute::Int {
                    value: GATHER_ADDRESSING_INDEXED,
                    width: 64,
                },
            );
        }

        // :631-635 — the output reshape back to the original shape
        // (kept even when identity — the reference's own AFTER form)
        let dma_out = ctx.op(gather_dma).results[0];
        let reshape_out =
            create_vpu_reshape(ctx, op, dma_out, output_ty.shape.raw(), "reshape_output");

        // origOp.getOutput().replaceAllUsesWith(reshapeOutOp); erase
        ctx.replace_all_uses_with(output, reshape_out);
        ctx.erase_op(op);
        Ok(true)
    }
}

/// `ConvertGatherDMATo4D` (:399-472) — reshape a non-4D
/// SplitOverBatch-eligible GatherDMA to 4D.
struct ConvertGatherDMATo4D;

impl RewritePattern for ConvertGatherDMATo4D {
    fn name(&self) -> &'static str {
        "ConvertGatherDMATo4D"
    }
    fn reference(&self) -> &'static str {
        "convert_op_to_dma_for_performant_execution.cpp:399-472"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "GatherDMA"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        if ctx.op(op).name != OpName::new("VPU", "GatherDMA") {
            return Ok(false);
        }
        // :417-419 — only the outermost low-bit sub-class
        if !is_outermost_gather_dma_with_low_bit(ctx, op) {
            return Ok(false);
        }
        let input = ctx.op(op).operands[0];
        let indices = ctx.op(op).operands[1];
        let output = ctx.op(op).results[0];
        let input_ty = ctx.value_type(input).clone();
        let output_ty = ctx.value_type(output).clone();
        if input_ty.shape.raw().len() == 4 {
            return Ok(false); // already 4D
        }
        // :436-444 — fold all after-axis dims into one (axis==0 here)
        let mut after_axis_elems = 1i64;
        for &d in input_ty.shape.raw().iter().skip(1) {
            after_axis_elems *= d;
        }
        let axis_size = input_ty.shape.raw()[0];
        let total_indices = total_size(ctx.value_type(indices));
        if total_indices != output_ty.shape.raw()[0] {
            return Ok(false);
        }
        // :448-470
        let new_input = create_vpu_reshape(
            ctx,
            op,
            input,
            &[axis_size, 1, after_axis_elems, 1],
            "reshape_input_to_4d",
        );
        let new_indices = create_vpu_reshape(
            ctx,
            op,
            indices,
            &[total_indices, 1, 1, 1],
            "reshape_indices_to_4d",
        );
        let new_dma = create_gather_dma(
            ctx,
            op,
            new_input,
            new_indices,
            gather_axis_value(ctx, op),
            gather_batch_dims(ctx, op),
            ctx.get_attr(op, "addressing_mode").and_then(|a| a.as_int()),
            "chunked",
        );
        let new_out = ctx.op(new_dma).results[0];
        let reshaped_out = create_vpu_reshape(
            ctx,
            op,
            new_out,
            output_ty.shape.raw(),
            "reshape_output_from_4d",
        );
        ctx.replace_all_uses_with(output, reshaped_out);
        ctx.erase_op(op);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

/// `ConvertOpToDMAForPerformantExecutionPass::safeRunOnFunc`
/// (:655-675) — four walkAndApplyPatterns rounds in the pinned order.
pub struct ConvertOpToDMAForPerformantExecutionPass;

impl Pass for ConvertOpToDMAForPerformantExecutionPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/convert_op_to_dma_for_performant_execution.cpp:655-675"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            FOLD_CHAIN.with(|c| c.borrow_mut().clear());
            // round 1: splitPatterns — ExpandIndices
            let mut split = crate::vpux::ir::rewriter::PatternSet::new();
            split.add(Box::new(ExpandIndices));
            walk_and_apply_patterns(ctx, body, split).map_err(|m| PassError {
                pass: PASS,
                message: m,
            })?;
            // round 2: adaptionPatterns — TileGatherElement,
            // TileGatherIndices
            let mut adaption = crate::vpux::ir::rewriter::PatternSet::new();
            adaption.add(Box::new(TileGather {
                element_tile: true,
                indices_tile: false,
            }));
            adaption.add(Box::new(TileGather {
                element_tile: false,
                indices_tile: true,
            }));
            walk_and_apply_patterns(ctx, body, adaption).map_err(|m| PassError {
                pass: PASS,
                message: m,
            })?;
            // round 3: patterns — MoveToDMAGather
            let mut patterns = crate::vpux::ir::rewriter::PatternSet::new();
            patterns.add(Box::new(MoveToDMAGather));
            walk_and_apply_patterns(ctx, body, patterns).map_err(|m| PassError {
                pass: PASS,
                message: m,
            })?;
            // round 4: to4DPatterns — ConvertGatherDMATo4D
            let mut to4d = crate::vpux::ir::rewriter::PatternSet::new();
            to4d.add(Box::new(ConvertGatherDMATo4D));
            walk_and_apply_patterns(ctx, body, to4d).map_err(|m| PassError {
                pass: PASS,
                message: m,
            })?;
            // the fold-chain sweep — the dead sources/intermediates of
            // the createOrFold chain (the dump-pinned cleanup)
            sweep_dead_fold_consts(ctx);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::OpBuilder;

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }
    use crate::vpux::ir::types::MemoryKind;

    /// one function with a single VPU.Gather (a block-arg input, a
    /// dynamic indices producer, the gather, a return) — the shapes
    /// parameterized per corpus form.
    fn gather_module(
        input_shape: Vec<i64>,
        indices_shape: Vec<i64>,
        axis: i64,
        out_shape: Vec<i64>,
    ) -> (IrContext, OpId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, indices, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let idx = b.create(
                OpName::new("VPU", "Placeholder"),
                vec![],
                vec![ty(indices_shape, ElemType::I32)],
                body,
            );
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, idx, ret)
        };
        let idx_val = ctx.op(indices).results[0];
        let input_val = ctx.add_block_arg(body, ty(input_shape, ElemType::F16));
        let gather = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPU", "Gather"),
            vec![input_val, idx_val],
            vec![ty(out_shape, ElemType::F16)],
            Some("Gather_test".to_string()),
            crate::vpux::ir::InsertPos::Before(ret),
        );
        ctx.set_attr(
            gather,
            "axis_value",
            crate::vpux::ir::Attribute::Int {
                value: axis,
                width: 64,
            },
        );
        ctx.set_attr(
            gather,
            "batch_dims",
            crate::vpux::ir::Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        let out = ctx.op(gather).results[0];
        ctx.op_mut(ret).operands = vec![out];
        ctx.values[out.0 as usize].uses.push(crate::vpux::ir::Use {
            op: ret,
            operand: 0,
        });
        (ctx, gather)
    }

    fn names(ctx: &IrContext, body: crate::vpux::ir::BlockId) -> Vec<String> {
        ctx.block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect()
    }

    /// THE ZDEC2 FORM (the live reference dump's shapes): input
    /// [96,128]f16, indices [8]si32 dynamic, axis 0 → the dump's AFTER
    /// chain Reshape([8,1]) + Convert(i64) + GatherDMA (NO
    /// addressing_mode) + Reshape([8,128]).
    #[test]
    fn zdec2_form_gather_becomes_gather_dma() {
        let (mut ctx, _g) = gather_module(vec![96, 128], vec![8], 0, vec![8, 128]);
        ConvertOpToDMAForPerformantExecutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let body = ctx.exec_body_block(ctx.get_ops_by_name(ctx.module_block(), "func", "func")[0]);
        let ops = names(&ctx, body);
        assert_eq!(
            ops,
            vec![
                "VPU.Placeholder",
                "VPU.Reshape",
                "VPU.Convert",
                "VPU.GatherDMA",
                "VPU.Reshape",
                "func.return",
            ],
            "the dump's AFTER chain (zdec2: embedding Reshape[8,1] + \
             Convert i64 + GatherDMA + the identity output Reshape)"
        );
        // the indices reshape is [8,1] (input rank 2, axis 0)
        let reshape = ctx.block(body).ops[1];
        assert_eq!(
            ctx.get_attr(reshape, "shape_value").unwrap().as_int_array(),
            Some(&[8, 1][..])
        );
        // the Convert widens to i64
        let convert = ctx.block(body).ops[2];
        assert_eq!(
            ctx.get_attr(convert, "dst_elem_type").unwrap().as_str(),
            Some("i64")
        );
        // the GatherDMA: axis 0, batch 0, NO addressing_mode (axis 0 is
        // neither C nor H — canHaveMulticlusteringToBenefitAbsAddressing
        // fails on the rank-2 indices)
        let dma = ctx.block(body).ops[3];
        assert_eq!(ctx.get_attr(dma, "axis_value").unwrap().as_int(), Some(0));
        assert!(ctx.get_attr(dma, "addressing_mode").is_none());
        // the output reshape restores [8,128] (identity, KEPT — the
        // reference's own form)
        let out_reshape = ctx.block(body).ops[4];
        assert_eq!(
            ctx.get_attr(out_reshape, "shape_value")
                .unwrap()
                .as_int_array(),
            Some(&[8, 128][..])
        );
    }

    /// THE GQA-ROT FORM: input [1,1,8,64]f16, indices [4]si32, axis 2
    /// → Reshape([1,1,4,1]) + Convert + GatherDMA WITH
    /// addressing_mode = INDEXED (axis 2 == C and the 4D indices pass
    /// the SOH compatibility at 1 tile) + the identity output Reshape.
    #[test]
    fn gqa_rot_form_gather_dma_gets_indexed_addressing() {
        let (mut ctx, _g) = gather_module(vec![1, 1, 8, 64], vec![4], 2, vec![1, 1, 4, 64]);
        ConvertOpToDMAForPerformantExecutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let body = ctx.exec_body_block(ctx.get_ops_by_name(ctx.module_block(), "func", "func")[0]);
        let ops = names(&ctx, body);
        assert_eq!(
            ops,
            vec![
                "VPU.Placeholder",
                "VPU.Reshape",
                "VPU.Convert",
                "VPU.GatherDMA",
                "VPU.Reshape",
                "func.return",
            ]
        );
        let reshape = ctx.block(body).ops[1];
        assert_eq!(
            ctx.get_attr(reshape, "shape_value").unwrap().as_int_array(),
            Some(&[1, 1, 4, 1][..])
        );
        let dma = ctx.block(body).ops[3];
        assert_eq!(ctx.get_attr(dma, "axis_value").unwrap().as_int(), Some(2));
        // the live dump's addressing_mode = 1 (INDEXED)
        assert_eq!(
            ctx.get_attr(dma, "addressing_mode").unwrap().as_int(),
            Some(GATHER_ADDRESSING_INDEXED)
        );
        // the GatherDMA output shape: the axis dim replaced by 4
        let dma_out = ctx.op(dma).results[0];
        assert_eq!(ctx.value_type(dma_out).shape.raw(), &[1, 1, 4, 64][..]);
    }

    /// a big-element gather (per-index 8192 B > 4096) FAILS
    /// MoveToDMAGather's legality — the element-tile gate returns
    /// isElementTile=true there, so TileGatherElement MATCHES and the
    /// loud machinery error fires (the honest gap form).
    #[test]
    fn big_element_gather_errors_loudly_at_the_tiling_machinery() {
        let (mut ctx, _g) = gather_module(vec![4, 8192], vec![2], 0, vec![2, 8192]);
        let err = ConvertOpToDMAForPerformantExecutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, PASS);
        assert!(
            err.message.contains("TileGatherElement") || err.message.contains("ExpandIndices"),
            "the loud form names the tiling machinery gap: {}",
            err.message
        );
    }

    /// a too-many-indices gather (count > 65536) fails the list-limit
    /// gate → TileGatherIndices matches → the loud error.
    #[test]
    fn many_indices_gather_errors_loudly_at_the_tiling_machinery() {
        let (mut ctx, _g) = gather_module(vec![4, 2], vec![70000], 0, vec![70000, 2]);
        let err = ConvertOpToDMAForPerformantExecutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, PASS);
        assert!(
            err.message.contains("TileGatherIndices"),
            "the loud form: {}",
            err.message
        );
    }

    /// a gather ExpandIndices bails on (const-fed NEGATIVE indices,
    /// :107-114) with dims before the axis != 1 (MoveToDMAGather's
    /// checkDimsBeforeAxis fails, elem/indices within limits so the
    /// tiling gates decline) — the Gather is LEFT ALONE by the whole
    /// pass.
    #[test]
    fn negative_const_pre_axis_gather_is_left_alone() {        let (mut ctx, _g) = gather_module(vec![2, 4, 8], vec![3], 1, vec![2, 3, 8]);
        // replace the dynamic indices producer with a const carrying
        // a negative index
        let body = ctx.exec_body_block(ctx.get_ops_by_name(ctx.module_block(), "func", "func")[0]);
        let gather = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("VPU", "Gather"))
            .unwrap();
        let placeholder = ctx.defining_op(ctx.op(gather).operands[1]).unwrap();
        let indices_ty = ctx.value(ctx.op(placeholder).results[0]).ty.clone();
        let cst = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            vec![indices_ty],
            Some("idx_cst".to_string()),
            crate::vpux::ir::InsertPos::Before(gather),
        );
        ctx.set_attr(
            cst,
            "content_bytes",
            crate::vpux::ir::Attribute::Bytes((-1i32).to_le_bytes().to_vec()),
        );
        let cst_val = ctx.op(cst).results[0];
        crate::vpux::dialect::ie::set_operand(&mut ctx, gather, 1, cst_val);
        ConvertOpToDMAForPerformantExecutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(names(&ctx, body)[2], "VPU.Gather");
    }
    /// THE LLM-FORM (mile-22, the DeepSeek index gather): input
    /// [1152,1]i8, CONST si32 indices [1,1,1,1152], axis 0, output
    /// [1,1,1,1152,1] — the reference's ds22-afol-entry.ir chain:
    /// MoveToDMAGather's const-fed indices Reshape + i64 Convert FOLD
    /// into a new const.Declare (the dead single-use source const is
    /// cleaned), then ConvertGatherDMATo4D reshapes input and output
    /// for real: Reshape([1152,1,1,1]) + const i64 + GatherDMA +
    /// Reshape([1152,1]) + Reshape([1,1,1,1152,1]).
    #[test]
    fn llm_const_indices_gather_folds_the_convert_chain() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, gather) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) =
                b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            // the const si32 indices [1,1,1,1152] — 1152 non-negative
            // values (4-byte LE words)
            let idx_ty = ty(vec![1, 1, 1, 1152], ElemType::I32);
            let cst = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![idx_ty],
                body,
            );
            b.ctx().set_attr(
                cst,
                "content_bytes",
                crate::vpux::ir::Attribute::Bytes(
                    (0..1152i32).flat_map(|v| v.to_le_bytes()).collect(),
                ),
            );
            let cst_val = b.ctx().op(cst).results[0];
            // the i8 input producer (dynamic — an AffineReshape stand-in)
            let input_val = b
                .ctx()
                .add_block_arg(body, ty(vec![1152, 1], ElemType::I8));
            let gather = crate::vpux::ir::create_op_at(
                b.ctx(),
                OpName::new("VPU", "Gather"),
                vec![input_val, cst_val],
                vec![ty(vec![1, 1, 1, 1152, 1], ElemType::I8)],
                Some("index_gather".to_string()),
                crate::vpux::ir::InsertPos::BlockEnd(body),
            );
            b.ctx().set_attr(
                gather,
                "axis_value",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            b.ctx().set_attr(
                gather,
                "batch_dims",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            (body, gather)
        };
        ConvertOpToDMAForPerformantExecutionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = names(&ctx, body);
        assert_eq!(
            ops,
            vec![
                "VPU.Reshape",   // ConvertGatherDMATo4D input -> [1152,1,1,1]
                "const.Declare", // the FOLDED i64 indices const
                "VPU.GatherDMA",
                "VPU.Reshape",   // 4D output -> [1152,1]
                "VPU.Reshape",   // -> the original [1,1,1,1152,1]
            ],
            "the dump's AFTER chain (ds22-afol-entry.ir:6200-6204) — NO              runtime Convert (the const-fed chain folds), the SOURCE const              replaced by the folded one"
        );
        // the folded const: [1152,1,1,1] i64, content re-encoded to
        // 8-byte words
        let folded = ctx.block(body).ops[1];
        assert_eq!(
            ctx.value_type(ctx.op(folded).results[0]).shape.raw(),
            &[1152, 1, 1, 1][..]
        );
        assert_eq!(
            ctx.value_type(ctx.op(folded).results[0]).elem_type,
            ElemType::I64
        );
        match ctx.get_attr(folded, "content_bytes") {
            Some(crate::vpux::ir::Attribute::Bytes(b)) => {
                assert_eq!(b.len(), 1152 * 8);
                assert_eq!(
                    i64::from_le_bytes(b[0..8].try_into().unwrap()),
                    0
                );
                assert_eq!(
                    i64::from_le_bytes(b[8..16].try_into().unwrap()),
                    1
                );
            }
            other => panic!("the folded const carries content bytes: {other:?}"),
        }
        // and the ORIGINAL si32 const is gone (the single-use source
        // cleaned with the fold — net const count 1)
        assert_eq!(
            ctx.block(body)
                .ops
                .iter()
                .filter(|&&o| ctx.op(o).name == OpName::new("const", "Declare"))
                .count(),
            1
        );
        let _ = gather;
    }
}
