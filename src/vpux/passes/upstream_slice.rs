//! IE.upstream-slice — 1:1 from
//! `dialect/IE/transforms/passes/upstream_slice.cpp` (392 l). Pipeline
//! position: buildBatchTransformationPipeline (pipelines.cpp:72),
//! between unroll-batch and convert-branches-concat-to-conv — IE
//! member 205 in the census numbering.
//!
//! safeRunOnFunc (:380-390) applies, over one
//! collectOpsAndApplyPatterns sweep:
//! - `GenericSliceUpstreaming` (:42-236) — an
//!   OpInterfaceRewritePattern<IE::LayerOpInterface> matching a
//!   Slice/StridedSlice whose input has ONE use and is defined by an
//!   IE::EltwiseOp-trait op (the 76-op tblgen set — `Convert` IS a
//!   member, data_type.td:26): the slice is cloned ABOVE the producer
//!   on every activation operand (all-same → ONE clone feeding all
//!   operands; else one clone per operand, extendOpLoc "{0}" with the
//!   operand number), the producer re-infers its (window) shape and
//!   the original slice dies;
//! - `SliceUpstreamWithAffineReshape` (:248-378) — the LFM firing
//!   pattern (round 16's mask-window marshalling root): a Slice
//!   reading [QuantizeCast →] AffineReshape → EltwiseOp (all
//!   single-use, the eltwise unary-with-equal-operands) moves UP
//!   through the pair — the slice re-roots at the eltwise's INPUT
//!   (the raw-parameter side), and the eltwise + ARs are rebuilt
//!   BELOW it at the slice's window shape (getReassociationMap
//!   drives both rebuild ARs, getDiffInOutSizeDims the single sliced
//!   axis);
//! - the seeded IE::SliceOp::getCanonicalizationPatterns
//!   (ProcessNegativeOffset, ComposeSlice) +
//!   IE::StridedSliceOp::getCanonicalizationPatterns (the round-14
//!   strided set) — the same registrations the canonicalizer carries
//!   (slice.cpp:170-173 / strided_slice.cpp:328-336).
//!
//! THE LFM CARRIER (r16-us-probe, the reference's own UpstreamSlice
//! BEFORE/AFTER): the attention-mask window chain enters member 205 as
//! `%Slice_10158 = IE.Slice %attention_mask_1744 [0,1151]` over the
//! [69] UseUserPrecision restore (`AR(%attention_mask) →
//! Convert{si32} → AR`) — the CSE-merged single window all 10 conv
//! layers share. `SliceUpstreamWithAffineReshape` fires (the restore
//! IS the eltwise — Convert's trait membership), and the AFTER section
//! carries the exact rebuild: `%attention_mask_1747 =
//! AR(%attention_mask_1742) → %Slice_10158 → %Slice_10158_1748 =
//! AR{[[0,1,2],[3]]} → %attention_mask_1749 = Convert{si32} →
//! %Slice_10158_1750 = AR → (the old AR + the f16 tail)`. The
//! trailing canonicalizer then composes the AR pairs to the identity
//! (the AffineReshapeOp::fold no-op) and fuses the restore into the
//! conv-mul Convert (FuseConverts' fused loc) — the reference's IE-exit
//! chain `Slice %attention_mask [0,1151] → AR → Convert{f16}`, the EIO
//! bracket's inline form. OUR walk lacked the member (a recorded
//! gap): the restore stayed between the parameter and the slice,
//! member 210's MoveThroughSlice then 4-D-ified the slice over the
//! far-away restore (the [1,1,1,1152] I32 SW-convert), and the
//! backend's async family surfaced the order as the BT-42
//! SSA-dominance violation (round 15's stop).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{ElemType, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::canonicalizer::{
    create_reassociation_map, infer_affine_reshape_output_layout, ComposeSlice,
    ProcessNegativeOffset, StridedSliceComposeStridedSlice, StridedSliceConvertConstToAttr,
    StridedSliceConvertNegStride2Reverse,
};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::propagate_transpose::ELTWISE_TRAIT_OPS;
use crate::vpux::passes::{Pass, PassContext, PassError};

const SLICE: fn() -> OpName = || OpName::new("IE", "Slice");
const STRIDED_SLICE: fn() -> OpName = || OpName::new("IE", "StridedSlice");
const AFFINE_RESHAPE: fn() -> OpName = || OpName::new("IE", "AffineReshape");
const QUANTIZE_CAST: fn() -> OpName = || OpName::new("IE", "QuantizeCast");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");

const PASS: &str = "IE.upstream-slice";

fn int_array(ctx: &IrContext, op: OpId, key: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

fn dim_mapping(ctx: &IrContext, op: OpId) -> Option<Vec<Vec<i64>>> {
    crate::vpux::dialect::ie::ar_dim_mapping(ctx, op).ok()
}

fn single_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.users(v).len() == 1
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

/// upstream_slice.cpp:70-78 — the StridedSlice elem-type bar (the op
/// "does not support datatypes generically", so the upstreaming must
/// not retype it).
fn same_elem(ctx: &IrContext, a: ValueId, b: ValueId) -> bool {
    ctx.value(a).ty.elem_type == ctx.value(b).ty.elem_type
}

/// quantization.cpp:526-561 `IE::getFQAxisIndex` — the single >1 dim
/// of the input_low (then output_low) shape (nullopt on multi-axis or
/// all-1 shapes; both lows must agree — the reference asserts, the
/// mismatch declines here).
fn get_fq_axis_index(ctx: &IrContext, fq: OpId) -> Option<usize> {
    let extract_axis = |v: ValueId| -> Option<usize> {
        let shape = shape_of(ctx, v);
        if shape.iter().filter(|&&d| d > 1).count() > 1 {
            return None;
        }
        shape.iter().position(|&d| d > 1)
    };
    let od = ctx.op(fq);
    let input_axis = od.operands.get(1).copied().and_then(extract_axis);
    let output_axis = od.operands.get(3).copied().and_then(extract_axis);
    match (input_axis, output_axis) {
        (None, None) => None,
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (Some(a), Some(b)) if a == b => Some(a),
        (Some(_), Some(_)) => None,
    }
}

/// quantization.cpp:561-577 `IE::getQuantAxisIndex` — the FQ arm and
/// the Dequantize/Quantize per-axis quantized-dimension arm.
fn get_quant_axis_index(ctx: &IrContext, op: OpId) -> Option<usize> {
    let name = ctx.op(op).name.clone();
    if name == FAKE_QUANTIZE() {
        return get_fq_axis_index(ctx, op);
    }
    if name == OpName::new("IE", "Dequantize") || name == OpName::new("IE", "Quantize") {
        // getPerAxisQType → getQuantizedDimension (:561-577)
        let per_axis_axis = |v: ValueId| -> Option<usize> {
            match &**ctx.value(v).ty.quant.as_ref()? {
                crate::vpux::ir::types::QuantizedType::UniformPerAxis { quantized_dim, .. } => {
                    Some(*quantized_dim as usize)
                }
                _ => None,
            }
        };
        if let Some(a) = ctx.op(op).operands.first().copied().and_then(per_axis_axis) {
            return Some(a);
        }
        if let Some(a) = ctx.op(op).results.first().copied().and_then(per_axis_axis) {
            return Some(a);
        }
    }
    None
}

/// upstream_slice.cpp:66-145 `isUpstreamPossible` — the
/// GenericSliceUpstreaming gate set.
fn is_upstream_possible(ctx: &IrContext, slice_op: OpId, tensor: ValueId) -> bool {
    // a block argument has nothing to upstream through
    let Some(parent) = ctx.defining_op(tensor) else {
        return false;
    };
    let pname = ctx.op(parent).name.clone();
    if pname.dialect != "IE" || !ELTWISE_TRAIT_OPS.contains(&pname.op.as_str()) {
        return false;
    }
    if ctx.op(parent).results.len() > 1 {
        return false;
    }
    // dynamic slice results have no static shape to rebuild at
    if ctx
        .value(ctx.op(slice_op).results[0])
        .ty
        .shape
        .raw()
        .iter()
        .any(|&d| d < 0)
    {
        return false;
    }
    if ctx.op(slice_op).name == STRIDED_SLICE() {
        // StridedSlice keeps its element type (:70-78)
        let Some(p0) = ctx.op(parent).operands.first().copied() else {
            return false;
        };
        if !same_elem(ctx, tensor, p0) {
            return false;
        }
    }
    let operands: Vec<ValueId> = ctx.op(parent).operands.clone();
    if pname != FAKE_QUANTIZE() && operands.len() > 1 {
        // adjacent_find over the operand SHAPES — all must match
        // (:98-104)
        let shapes: Vec<Vec<i64>> = operands.iter().map(|&v| shape_of(ctx, v)).collect();
        if shapes.windows(2).any(|w| w[0] != w[1]) {
            return false;
        }
    }
    let input_shape = shape_of(ctx, ctx.op(slice_op).operands[0]);
    let output_shape = shape_of(ctx, ctx.op(slice_op).results[0]);
    // "Can't reason yet with generic shape dimensions" (:108-110)
    if input_shape.len() != 4 || output_shape.len() != 4 {
        return false;
    }
    if pname == FAKE_QUANTIZE() {
        // per-tensor FQ upstreams freely (:113-115)
        if get_fq_axis_index(ctx, parent).is_none() {
            return true;
        }
        // per-axis FQ: the sliced axis must not touch the quant axis
        // (:117-138)
        let fq_input_low = shape_of(ctx, ctx.op(parent).operands[1]);
        let fq_output_low = shape_of(ctx, ctx.op(parent).operands[3]);
        for s in [&fq_input_low, &fq_output_low] {
            for (i, &d) in s.iter().enumerate() {
                if d == 1 {
                    continue;
                }
                if input_shape.get(i) != output_shape.get(i) {
                    return false;
                }
            }
        }
    } else if let Some(quant_axis) = get_quant_axis_index(ctx, parent) {
        if input_shape.get(quant_axis) != output_shape.get(quant_axis) {
            return false;
        }
    }
    true
}

/// mlir's `op->getOpOperand(i).set(value)` — swap one operand (the
/// use list follows).
fn set_op_operand(ctx: &mut IrContext, op: OpId, idx: usize, new_value: ValueId) {
    let old = ctx.op(op).operands[idx];
    ctx.values[old.0 as usize].uses.retain(|u| u.op != op);
    ctx.values[new_value.0 as usize]
        .uses
        .insert(0, crate::vpux::ir::Use { op, operand: idx });
    ctx.op_mut(op).operands[idx] = new_value;
}

/// extendOpLoc(newSlice, "{0}", operandNumber) — the appendLoc with
/// the operand-number suffix (utils/rewriter.cpp:450-459).
fn extend_loc(ctx: &mut IrContext, op: OpId, suffix: &str) {
    let base = ctx.op(op).loc.clone().unwrap_or_default();
    let extended = crate::vpux::dialect::ie::append_loc_str(&base, suffix);
    ctx.op_mut(op).loc = Some(extended);
}

/// rewriter.clone(*origOp) with operand-0 replaced — attrs and loc
/// carried. inferReturnTypes(newSlice, ALL): the eltwise producer is
/// shape-preserving (the multi-operand gate demands equal operand
/// shapes), so the window over the producer's operand IS the original
/// slice's result — the type rides unchanged.
fn clone_slice_at_operand0(
    rw: &mut PatternRewriter,
    orig: OpId,
    new_operand0: ValueId,
    anchor: OpId,
) -> OpId {
    let (name, attrs, loc) = {
        let od = rw.ctx.op(orig);
        (od.name.clone(), od.attrs.clone(), od.loc.clone())
    };
    let out_ty = rw.ctx.value(rw.ctx.op(orig).results[0]).ty.clone();
    let new = crate::vpux::ir::create_op_at(
        rw.ctx,
        name,
        vec![new_operand0],
        vec![out_ty],
        loc,
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    for (k, v) in attrs {
        rw.ctx.set_attr(new, &k, v);
    }
    new
}

/// upstream_slice.cpp:42-236 `GenericSliceUpstreaming`.
struct GenericSliceUpstreaming {
    root: OpName,
}

impl RewritePattern for GenericSliceUpstreaming {
    fn name(&self) -> &'static str {
        "UpstreamSlicePass::GenericSliceUpstreaming"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/upstream_slice.cpp:42-236"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let name = rw.ctx.op(op).name.clone();
        if name != SLICE() && name != STRIDED_SLICE() {
            return Ok(false);
        }
        let orig_input = rw.ctx.op(op).operands[0];
        if !single_use(rw.ctx, orig_input) {
            return Ok(false);
        }
        if !is_upstream_possible(rw.ctx, op, orig_input) {
            return Ok(false);
        }
        let parent = rw.ctx.defining_op(orig_input).unwrap();
        // rewriter.setInsertionPoint(parentOp) — the clones land
        // immediately BEFORE the producer (:159-160)
        let operands: Vec<ValueId> = rw.ctx.op(parent).operands.clone();
        let all_same = operands.windows(2).all(|w| w[0] == w[1]);
        if all_same {
            // ONE clone feeds every operand (:161-170)
            let new_slice = clone_slice_at_operand0(rw, op, operands[0], parent);
            extend_loc(rw.ctx, new_slice, "0");
            let res = rw.ctx.op(new_slice).results[0];
            for slot in 0..operands.len() {
                set_op_operand(rw.ctx, parent, slot, res);
            }
        } else {
            let is_fq = rw.ctx.op(parent).name == FAKE_QUANTIZE();
            for (slot, &v) in operands.iter().enumerate() {
                let new_slice = clone_slice_at_operand0(rw, op, v, parent);
                extend_loc(rw.ctx, new_slice, &slot.to_string());
                let res = rw.ctx.op(new_slice).results[0];
                set_op_operand(rw.ctx, parent, slot, res);
                // FQ: only the activation input is upstreamed
                // (:182-185)
                if is_fq {
                    break;
                }
            }
        }
        // inferReturnTypes(parentOp, SHAPE) + replaceOp(origOp,
        // parentOp->getResults()) (:222-235): the producer now computes
        // at the slice's window — its result takes the window shape,
        // keeping its own element/order/quant (the SHAPE-only
        // infer mode).
        let window_shape = rw.ctx.value(rw.ctx.op(op).results[0]).ty.shape.clone();
        let parent_res = rw.ctx.op(parent).results[0];
        let mut new_ty = rw.ctx.value(parent_res).ty.clone();
        new_ty.shape = window_shape;
        new_ty.strides = None;
        rw.ctx.values[parent_res.0 as usize].ty = new_ty;
        rw.replace_op(op, &[parent_res]);
        Ok(true)
    }
}

/// upstream_slice.cpp:248-378 `SliceUpstreamWithAffineReshape` — the
/// LFM firing pattern.
struct SliceUpstreamWithAffineReshape;

impl RewritePattern for SliceUpstreamWithAffineReshape {
    fn name(&self) -> &'static str {
        "UpstreamSlicePass::SliceUpstreamWithAffineReshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/upstream_slice.cpp:248-378"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != SLICE() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(mut next_parent) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if !single_use(rw.ctx, input) {
            return Ok(false);
        }
        let output = rw.ctx.op(op).results[0];

        // [QuantizeCast] → [AffineReshape] → EltwiseOp, all single-use
        // (:263-272)
        let quant_cast = if rw.ctx.op(next_parent).name == QUANTIZE_CAST() {
            let qc = next_parent;
            if !single_use(rw.ctx, rw.ctx.op(qc).results[0]) {
                return Ok(false);
            }
            next_parent = rw
                .ctx
                .defining_op(rw.ctx.op(qc).operands[0])
                .ok_or("QuantizeCast input has no defining op")?;
            Some(qc)
        } else {
            None
        };
        let affine_reshape = if rw.ctx.op(next_parent).name == AFFINE_RESHAPE() {
            let ar = next_parent;
            if !single_use(rw.ctx, rw.ctx.op(ar).results[0]) {
                return Ok(false);
            }
            next_parent = rw
                .ctx
                .defining_op(rw.ctx.op(ar).operands[0])
                .ok_or("AffineReshape input has no defining op")?;
            Some(ar)
        } else {
            None
        };
        let eltwise = next_parent;
        let ename = rw.ctx.op(eltwise).name.clone();
        if ename.dialect != "IE" || !ELTWISE_TRAIT_OPS.contains(&ename.op.as_str()) {
            return Ok(false);
        }
        if !single_use(rw.ctx, rw.ctx.op(eltwise).results[0]) {
            return Ok(false);
        }
        // all the eltwise's operands must be the same value (:276-280)
        let lhs = rw.ctx.op(eltwise).operands[0];
        if rw.ctx.op(eltwise).operands.iter().any(|&v| v != lhs) {
            return Ok(false);
        }

        let orig_eltwise_shape = shape_of(rw.ctx, rw.ctx.op(eltwise).results[0]);
        let slice_in_shape = shape_of(rw.ctx, input);
        let slice_out_shape = shape_of(rw.ctx, output);
        // getReassociationMap(sliceInShape, origEltwiseShape)
        // (:285-288) — the reshape-back's dim mapping
        let Some(reshape_back_dim) = create_reassociation_map(&slice_in_shape, &orig_eltwise_shape)
        else {
            return Ok(false);
        };
        // getDiffInOutSizeDims — exactly one sliced axis (:290-294)
        let mut slice_axes = Vec::new();
        for (i, (a, b)) in slice_in_shape
            .iter()
            .zip(slice_out_shape.iter())
            .enumerate()
        {
            if a != b {
                slice_axes.push(i);
            }
        }
        if slice_axes.is_empty() || slice_axes.len() != 1 {
            return Ok(false);
        }
        let slice_axis = slice_axes[0];
        let Some(dst_axis) = reshape_back_dim.get(slice_axis) else {
            return Ok(false);
        };
        if dst_axis.len() != 1 {
            return Ok(false);
        }
        let dst = dst_axis[0] as usize;
        // newAddShapeOnDstAxis = origEltwiseShapeOnDstAxis /
        // (sliceInShapeOnAxis / sliceOutShapeOnAxis) (:296-305)
        let slice_in_on_axis = slice_in_shape[slice_axis];
        let slice_out_on_axis = slice_out_shape[slice_axis];
        let orig_eltwise_on_dst = orig_eltwise_shape[dst];
        let new_add_shape_on_dst_axis =
            orig_eltwise_on_dst / (slice_in_on_axis / slice_out_on_axis);
        let mut new_out_shape = orig_eltwise_shape.clone();
        new_out_shape[dst] = new_add_shape_on_dst_axis;
        // getReassociationMap(newOutShape, sliceOutShape) — the last
        // AR's dim mapping (:307-310)
        let Some(new_last_ar_dim) = create_reassociation_map(&new_out_shape, &slice_out_shape)
        else {
            return Ok(false);
        };

        // The rebuild (:314-363) — currentValue walks lhs → [AR] →
        // Slice → [AR back] → eltwise clone → [QuantizeCast] → [last
        // AR], every op at its reference loc, every op inserted before
        // the original slice (the erased chain sits upstream).
        let ar_loc = affine_reshape
            .map(|ar| rw.ctx.op(ar).loc.clone().unwrap_or_default())
            .unwrap_or_default();
        let qc_loc = quant_cast
            .map(|qc| rw.ctx.op(qc).loc.clone().unwrap_or_default())
            .unwrap_or_default();
        let slice_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();

        let mut current = lhs;
        if let Some(ar) = affine_reshape {
            let dm = dim_mapping(rw.ctx, ar).unwrap_or_default();
            let sv = int_array(rw.ctx, ar, "shape_value").unwrap_or_default();
            let lhs_reshape = create_ar(rw, lhs, &dm, &sv, &ar_loc, op)?;
            current = rw.ctx.op(lhs_reshape).results[0];
        }
        // lhsSlice — the original window over the upstream side
        // (:324-327), at the slice's own loc
        let offsets = int_array(rw.ctx, op, "static_offsets").unwrap_or_default();
        let sizes = int_array(rw.ctx, op, "static_sizes").unwrap_or_default();
        let lhs_slice = {
            let elem = rw.ctx.value(current).ty.elem_type;
            let order = rw.ctx.value(current).ty.order;
            let mem = rw.ctx.value(current).ty.mem_kind;
            let quant = rw.ctx.value(current).ty.quant.clone();
            let mut ty = NdType::new(Shape(sizes.clone()), order, elem, mem);
            ty.quant = quant;
            rw.create_before(op, SLICE(), vec![current], vec![ty])
        };
        rw.ctx
            .set_attr(lhs_slice, "static_offsets", Attribute::IntArray(offsets));
        rw.ctx
            .set_attr(lhs_slice, "static_sizes", Attribute::IntArray(sizes));
        rw.ctx.op_mut(lhs_slice).loc = Some(slice_loc.clone());
        current = rw.ctx.op(lhs_slice).results[0];
        if affine_reshape.is_some() {
            let lhs_reshape_back = create_ar(
                rw,
                current,
                &reshape_back_dim,
                &new_out_shape,
                &slice_loc,
                op,
            )?;
            current = rw.ctx.op(lhs_reshape_back).results[0];
        }

        // the eltwise clone at the sliced window (:336-343) — attrs
        // and loc carried, every operand set to the sliced input,
        // inferReturnTypes(SHAPE) retypes the result to the window
        // (keeping the eltwise's own element type — a Convert keeps
        // its dst).
        let new_eltwise = {
            let (ename, attrs, eloc) = {
                let od = rw.ctx.op(eltwise);
                (od.name.clone(), od.attrs.clone(), od.loc.clone())
            };
            let n_operands = rw.ctx.op(eltwise).operands.len();
            let out_ty = {
                let orig = rw.ctx.value(rw.ctx.op(eltwise).results[0]).ty.clone();
                let in_ty = rw.ctx.value(current).ty.clone();
                NdType {
                    bounds: None,
                    order_explicit: false,
                    shape: in_ty.shape.clone(),
                    order: orig.order,
                    elem_type: orig.elem_type,
                    mem_kind: orig.mem_kind,
                    strides: None,
                    quant: orig.quant.clone(),
                }
            };
            let new = crate::vpux::ir::create_op_at(
                rw.ctx,
                ename,
                vec![current; n_operands],
                vec![out_ty],
                eloc,
                crate::vpux::ir::InsertPos::Before(op),
            );
            for (k, v) in attrs {
                rw.ctx.set_attr(new, &k, v);
            }
            new
        };
        current = rw.ctx.op(new_eltwise).results[0];

        if let Some(qc) = quant_cast {
            // QuantizeCast at the new shape, same dst elem (:344-353)
            let dst_elem_attr = rw
                .ctx
                .get_attr(qc, "dst_elem_type")
                .cloned()
                .unwrap_or(Attribute::Str("f16".into()));
            let mut qc_ty = {
                let cur = rw.ctx.value(current).ty.clone();
                let orig = rw.ctx.value(rw.ctx.op(qc).results[0]).ty.clone();
                NdType {
                    bounds: None,
                    order_explicit: false,
                    shape: cur.shape.clone(),
                    order: orig.order,
                    elem_type: orig.elem_type,
                    mem_kind: orig.mem_kind,
                    strides: None,
                    quant: orig.quant.clone(),
                }
            };
            if let Attribute::Str(s) = &dst_elem_attr {
                if let Some(e) = ElemType::from_name(s) {
                    qc_ty.elem_type = e;
                }
            }
            let new_qc = crate::vpux::ir::create_op_at(
                rw.ctx,
                QUANTIZE_CAST(),
                vec![current],
                vec![qc_ty],
                Some(qc_loc),
                crate::vpux::ir::InsertPos::Before(op),
            );
            rw.ctx.set_attr(new_qc, "dst_elem_type", dst_elem_attr);
            current = rw.ctx.op(new_qc).results[0];
        }
        if affine_reshape.is_some() {
            let last_ar = create_ar(
                rw,
                current,
                &new_last_ar_dim,
                &slice_out_shape,
                &slice_loc,
                op,
            )?;
            current = rw.ctx.op(last_ar).results[0];
        }

        // replaceOp(origOp, currentValue) + the erases (:365-372) —
        // the local DCE would take the orphans, the pattern erases
        // them itself (the reference's explicit eraseOp calls).
        rw.replace_op(op, &[current]);
        if let Some(qc) = quant_cast {
            rw.erase_op(qc);
        }
        if let Some(ar) = affine_reshape {
            rw.erase_op(ar);
        }
        rw.erase_op(eltwise);
        Ok(true)
    }
}

/// IE::AffineReshapeOp::create — the layout inference
/// (Const::inferAffineReshapeOutputLayout) drives the result order.
fn create_ar(
    rw: &mut PatternRewriter,
    input: ValueId,
    dim_mapping: &[Vec<i64>],
    out_shape: &[i64],
    loc: &str,
    anchor: OpId,
) -> Result<OpId, String> {
    let in_order = rw.ctx.value(input).ty.order;
    let out_order = infer_affine_reshape_output_layout(&in_order.to_permutation(), dim_mapping)
        .ok_or_else(|| {
            format!("AffineReshape layout inference failed over mapping {dim_mapping:?} at '{loc}'")
        })?;
    Ok(crate::vpux::dialect::ie::create_affine_reshape(
        rw.ctx,
        crate::vpux::ir::InsertPos::Before(anchor),
        loc,
        input,
        dim_mapping,
        out_shape,
        out_order,
    ))
}

pub struct UpstreamSlicePass;

impl Pass for UpstreamSlicePass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/upstream_slice.cpp:42-390 (pipelines.cpp:72)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let bodies = func_bodies(module);
        for body in bodies {
            // safeRunOnFunc (:380-390) — the pattern set carries the
            // two upstreaming patterns plus the seeded Slice/
            // StridedSlice canonicalization sets
            let mut set = PatternSet::new();
            set.add(Box::new(GenericSliceUpstreaming { root: SLICE() }));
            set.add(Box::new(GenericSliceUpstreaming {
                root: STRIDED_SLICE(),
            }));
            set.add(Box::new(SliceUpstreamWithAffineReshape));
            set.add(Box::new(ProcessNegativeOffset));
            set.add(Box::new(ComposeSlice));
            set.add(Box::new(StridedSliceConvertNegStride2Reverse));
            set.add(Box::new(StridedSliceConvertConstToAttr));
            set.add(Box::new(StridedSliceComposeStridedSlice));
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: PASS,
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
    use crate::vpux::ir::{InsertPos, OpBuilder, OpName as N};
    use crate::vpux::passes::Pass;

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn set_stamped_elem(ctx: &mut IrContext, op: OpId, elem: ElemType) {
        ctx.set_attr(op, "dst_elem_type", Attribute::Str(elem.name().to_string()));
    }

    /// THE LFM FORM (r16-us-probe): the mask window chain
    /// `arg si64 → AR [1,1,1,1152] → Convert{si32} (the [69] restore)
    /// → AR [1,1152] → Slice [0,1151] → AR → Convert{f16}` — the
    /// SliceUpstreamWithAffineReshape rebuild moves the slice to the
    /// raw-parameter side and re-creates the restore BELOW it, at the
    /// window's shape, wrapped in the two re-association ARs.
    #[test]
    fn lfm_mask_window_moves_upstream() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, ty(vec![1, 1152], ElemType::I64));
        let mk = |ctx: &mut IrContext, name: &N, ins: Vec<ValueId>, outs: Vec<NdType>| -> OpId {
            crate::vpux::ir::create_op_at(
                ctx,
                name.clone(),
                ins,
                outs,
                None,
                InsertPos::BlockEnd(body),
            )
        };
        // AR [1,1152] -> [1,1,1,1152]
        let old_ar_in = crate::vpux::dialect::ie::create_affine_reshape(
            &mut ctx,
            InsertPos::BlockEnd(body),
            "",
            arg,
            &[vec![0, 1, 2], vec![3]],
            &[1, 1, 1, 1152],
            DimsOrder::from_num_dims(4),
        );
        // the [69] restore: Convert si64 -> si32
        let restore_in = ctx.op(old_ar_in).results[0];
        let old_restore = mk(
            &mut ctx,
            &N::new("IE", "Convert"),
            vec![restore_in],
            vec![ty(vec![1, 1, 1, 1152], ElemType::I32)],
        );
        set_stamped_elem(&mut ctx, old_restore, ElemType::I32);
        let restore_out = ctx.op(old_restore).results[0];
        // AR [1,1,1,1152] -> [1,1152]
        let old_ar_mid = crate::vpux::dialect::ie::create_affine_reshape(
            &mut ctx,
            InsertPos::BlockEnd(body),
            "",
            restore_out,
            &[vec![0], vec![0], vec![0], vec![1]],
            &[1, 1152],
            DimsOrder::from_num_dims(2),
        );
        // the window slice [1151,1152)
        let mid_out = ctx.op(old_ar_mid).results[0];
        let orig_slice = mk(
            &mut ctx,
            &N::new("IE", "Slice"),
            vec![mid_out],
            vec![ty(vec![1, 1], ElemType::I32)],
        );
        ctx.set_attr(
            orig_slice,
            "static_offsets",
            Attribute::IntArray(vec![0, 1151]),
        );
        ctx.set_attr(orig_slice, "static_sizes", Attribute::IntArray(vec![1, 1]));
        let slice_out = ctx.op(orig_slice).results[0];
        // AR [1,1] -> [1,1,1,1] + the f16 tail
        let tail_ar = crate::vpux::dialect::ie::create_affine_reshape(
            &mut ctx,
            InsertPos::BlockEnd(body),
            "",
            slice_out,
            &[vec![0], vec![1, 2, 3]],
            &[1, 1, 1, 1],
            DimsOrder::from_num_dims(4),
        );
        let tail_in = ctx.op(tail_ar).results[0];
        let tail = mk(
            &mut ctx,
            &N::new("IE", "Convert"),
            vec![tail_in],
            vec![ty(vec![1, 1, 1, 1], ElemType::F16)],
        );
        set_stamped_elem(&mut ctx, tail, ElemType::F16);
        let tail_out = ctx.op(tail).results[0];
        mk(&mut ctx, &N::new("func", "return"), vec![tail_out], vec![]);
        UpstreamSlicePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the slice now reads the raw-parameter side (through the
        // rebuilt lhsReshape) — NOT the restore; its result is si64
        let ops = ctx.walk_block(body);
        let slice = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == N::new("IE", "Slice"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(slice).results[0]).ty.elem_type,
            ElemType::I64,
            "the upstreamed slice carries the ORIGINAL parameter elem"
        );
        let slice_src = ctx.op(slice).operands[0];
        let slice_src_def = ctx.defining_op(slice_src).unwrap();
        assert_eq!(
            ctx.op(slice_src_def).name,
            N::new("IE", "AffineReshape"),
            "the lhsReshape (the AR_B-mapping clone) feeds the slice"
        );
        // ...and that AR reads the ORIGINAL input AR (the arg side)
        let lhs_reshape_in = ctx.op(slice_src_def).operands[0];
        assert_eq!(
            ctx.defining_op(lhs_reshape_in),
            Some(old_ar_in),
            "the rebuild chain roots at the [106] AR of the raw parameter"
        );

        // the restore clone sits BELOW the slice: a si32 Convert whose
        // input is an si64 window through the reshape-back AR
        let mut convert_below = None;
        for &o in &ops {
            let od = ctx.op(o);
            if od.name == N::new("IE", "Convert")
                && ctx.value(od.results[0]).ty.elem_type == ElemType::I32
            {
                convert_below = Some(o);
            }
        }
        let restore = convert_below.expect("the restore clone below the slice");
        assert_eq!(
            ctx.value(ctx.op(restore).operands[0]).ty.elem_type,
            ElemType::I64,
            "the restore clone reads the si64 window (the reshape-back AR)"
        );
        // the window shape: [1,1,1,1] at the restore (the LFM
        // newOutShape — the eltwise shape adjusted by the slice ratio)
        assert_eq!(
            ctx.value(ctx.op(restore).results[0])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![1, 1, 1, 1]
        );
        // the old restore + mid AR died (the pattern's eraseOp calls —
        // walk_block no longer carries them)
        assert!(!ops.contains(&old_restore));
        assert!(!ops.contains(&old_ar_mid));
    }

    /// The reference's decline (the swap probe's trace, line 1-3): a
    /// slice reading a BLOCK ARGUMENT — the GenericSliceUpstreaming
    /// path declines (a block arg has no defining eltwise) and the AR
    /// pattern declines (no AR between).
    #[test]
    fn plain_arg_slice_is_untouched() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, ty(vec![1, 8], ElemType::F16));
        let sl = crate::vpux::ir::create_op_at(
            &mut ctx,
            N::new("IE", "Slice"),
            vec![arg],
            vec![ty(vec![1, 4], ElemType::F16)],
            None,
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(sl, "static_offsets", Attribute::IntArray(vec![0, 2]));
        ctx.set_attr(sl, "static_sizes", Attribute::IntArray(vec![1, 4]));
        let sl_out = ctx.op(sl).results[0];
        crate::vpux::ir::create_op_at(
            &mut ctx,
            N::new("func", "return"),
            vec![sl_out],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );
        let before = ctx.walk_block(body).len();
        UpstreamSlicePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // both patterns decline (a block arg has no defining eltwise)
        assert_eq!(ctx.walk_block(body).len(), before);
    }
}
