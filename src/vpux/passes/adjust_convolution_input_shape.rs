//! AdjustConvolutionInputShapePass 1:1
//! (dialect/IE/transforms/passes/adjust_convolution_input_shape.cpp,
//! 1547 l — the trace's member 278, the second zdec2-fired pass the
//! round-3 dump chain identified).
//!
//! The zdec2 corpus surface is `ReshapeConvInput<IE::ConvolutionOp>`
//! (:431-791, registered with favorLargeHeight=TRUE and
//! preferredSpatialAlignment = VPU_SPATIAL_ALIGNMENT = 4 — the
//! `config::getPreferredSpatialAlignment` fallback, config_option_utils
//! .cpp:127-146: SetTargetIndependentPassOptions runs in the VPU
//! pipeline, AFTER the IE position this pass sits at, so the module
//! option is absent at member 278 and the platform default 4 applies;
//! only NPU5010/6010 would carry 8): every 1x1, stride-1 conv whose
//! input has one spatial dim == 1 and the other > 4 with quotient >= 2
//! gets the H/W-balancing wrap —
//!
//!   in:  IE.AffineReshape dim_mapping [[0],[1],[2,3],[3]]
//!        (alignOnH=false) / [[0],[1],[2],[2,3]] (alignOnH=true),
//!        shape [N, C, newH, newW] with newH = max(4, dim/4),
//!        newW = dim/newH (favorLargerHeight)
//!   conv: the clone over the reshaped input, output retyped
//!        [N, OC, newH, newW]
//!   out: IE.AffineReshape dim_mapping [[0],[1],[2],[2,3]] /
//!        [[0],[1],[2,3],[3]], shape = the original output shape
//!
//! The live before/after pair at the exact position
//! (docs/data/zdec2-AdjustConvolutionInputShape-{BEFORE,AFTER}.ir):
//! ALL 17 convs wrap ([1,128,8,1]→AR[1,128,4,2]→conv→AR back, the qk
//! [1,64,16,1]→[1,64,4,4] forms) — AffineReshape 27→61, every other
//! class unchanged; mnist-12 is a live-dump-proven no-op (round 3).
//!
//! OPTION-GATED ARMS THAT DO NOT RUN at this position (the honest
//! scoping, with the dump evidence): the softmax-user/producer search
//! (:583-623) only runs when preferredSpatialAlignment > 4 — at member
//! 278 it is 4, so the softmax machinery the round-2 residual list
//! attributed to this pass is NOT the owner of zdec2's softmax forms
//! (they pre-exist at the member-278 BEFORE dump, created upstream);
//! the tile-divisibility candidate search (:731-752) needs numTiles > 1
//! — the compilation targets ONE tile (vcl device desc 0x643E); the
//! DIMENSION_LIMIT arm (:625-634) needs a spatial dim > 8192.
//!
//! The remaining registered patterns (ReshapeSingleConstDWConvInput
//! :147-247, ReshapeAddInput :253-426, ReshapeExpandDWConvInput
//! :1310-1485, the halo rewriters :806-1305) root at op classes/forms
//! the corpus does not carry at this position (no GroupConvolution; the
//! Adds are [1,1,8,128] — H >= 4 declines; no K>1 1D convs; no
//! Expand-DW) — the recorded scoped gaps below.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// NPU40XX DefaultHW at the member-278 position (the option fallback —
/// see the module doc).
pub const PREFERRED_SPATIAL_ALIGNMENT: i64 = 4;

/// VPU::NCEInvariant::VPU_SPATIAL_ALIGNMENT (nce_invariant.hpp:50).
pub const VPU_SPATIAL_ALIGNMENT: i64 = 4;

/// VPU::NCEInvariant::VPU_DIMENSION_LIMIT (nce_invariant.hpp:41).
pub const VPU_DIMENSION_LIMIT: i64 = 8192;

/// :44 THRESHOLD_FOR_BENEFICIAL.
const THRESHOLD_FOR_BENEFICIAL: i64 = 3072;

/// The remaining registered patterns that stay scoped gaps (root
/// classes/forms absent on the corpus; the GroupConvolution
/// instantiation of ReshapeConvInput is now TRANSLATED — the LFM
/// SDPA scale_multiply convs fire it).
pub const ADJUST_CONVOLUTION_INPUT_SHAPE_GAPS: &[&str] = &[
    "ReshapeSingleConstDWConvInput (adjust_convolution_input_shape.cpp:147-247 — the [1,C,1,1]-style single-const DW convs; the LFM gating convs carry K=1 but non-const-shaped filters)",
    "ReshapeAddInput (:253-426 — the same-input/const-input Adds)",
    "ReshapeExpandDWConvInput (:1310-1485 — no Expand-DW GroupConv chains)",
    "ReshapeConv1DInputWithHalo / ReshapeTransposedConv1DInputWithHalo (:806-1305 — no K>1 one-spatial-dim convs)",
    "the softmax-connected preferred-alignment override (:583-623 — option-gated: preferredSpatialAlignment == 4 at this position, the dump-proven value)",
    "the tile-divisibility candidate search (:731-752 — numTiles == 1 on the compilation's device desc)",
];

/// `IE::isPureViewOp` (dialect/IE/utils/shape_utils.hpp) — the view-like
/// op set (ShapeCast/AffineReshape/Reshape/Slice/Expand/Squeeze/
/// Unsqueeze/Flatten/Transpose/MemPermute/PermuteCast/Reorder...).
pub fn is_pure_view_op(name: &OpName) -> bool {
    if name.dialect != "IE" {
        return false;
    }
    matches!(
        name.op.as_str(),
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
            | "PermuteQuantize"
    )
}

/// NDTypeInterface::changeShape — the shape-only change: the order,
/// elem type and mem space of `ty` are preserved (the reference's
/// rewrites retype via changeShape on the op's OWN output type, never
/// through a rank-canonical fresh type — the round-6 order-annotation
/// divergence root: ie::retyped forced NCHW here, losing the NHWC the
/// conv carried since AdjustLayouts/OptimizeReorders).
fn change_shape(ty: &NdType, shape: Vec<i64>) -> NdType {
    NdType {
        bounds: None,
        order_explicit: false,
        quant: None,
        shape: crate::vpux::ir::types::Shape(shape),
        order: ty.order,
        elem_type: ty.elem_type,
        mem_kind: ty.mem_kind,
        strides: None,
    }
}

/// IE::AffineReshapeOp::create's inferred result type
/// (dialect/IE/IR/ops/affine_reshape.cpp:34-64
/// inferReturnTypeComponents): the shape from the `shape_value` attr,
/// the layout from Const::inferAffineReshapeOutputLayout over the
/// INPUT's order + the dim_mapping, the elem type + mem space carried
/// from the input.
fn affine_reshape_out_type(
    ctx: &crate::vpux::ir::IrContext,
    input: ValueId,
    dim_mapping: &[Vec<i64>],
    out_shape: &[i64],
) -> Result<NdType, String> {
    let in_ty = ctx.value(input).ty.clone();
    let out_order = crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
        &in_ty.order.to_permutation(),
        dim_mapping,
    )
    .ok_or_else(|| "AffineReshape layout inference failed".to_string())?;
    Ok(NdType {
        bounds: None,
        order_explicit: false,
        shape: crate::vpux::ir::types::Shape(out_shape.to_vec()),
        order: out_order,
        elem_type: in_ty.elem_type,
        mem_kind: in_ty.mem_kind,
        strides: None,
        // the reference's shape-only re-type keeps the element type
        // (a quantized element type rides along)
        quant: in_ty.quant.clone(),
    })
}

/// :450-454 `buildCustomOp` for the Convolution instantiation — the
/// clone with the new input and the retyped output.
fn clone_convolution(rw: &mut PatternRewriter, op: OpId, input: ValueId, out_ty: NdType) -> OpId {
    let mut operands = rw.ctx.op(op).operands.clone();
    operands[0] = input;
    let new = rw.create_before(op, ie::CONVOLUTION(), operands, vec![out_ty]);
    for (k, v) in rw.ctx.op(op).attrs.clone() {
        rw.ctx.set_attr(new, &k, v);
    }
    let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new).loc = Some(format!("{base}.aligned"));
    new
}

/// The GroupConvolution main-arm clone — `rewriter.clone(*convOp,
/// mapper)` (:766-767) keeps the op's OWN name, attrs and loc (no
/// `.aligned` — only `buildCustomOp`, the expandDimToReshape arm,
/// composes that suffix; the main arm is a plain clone).
fn clone_group_convolution(
    rw: &mut PatternRewriter,
    op: OpId,
    input: ValueId,
    out_ty: NdType,
) -> OpId {
    clone_group_convolution_impl(rw, op, input, out_ty, false)
}

/// buildCustomOp(IE::GroupConvolutionOp) (:466-470) — the
/// expandDimToReshape clone composes ".aligned".
fn clone_group_convolution_aligned(
    rw: &mut PatternRewriter,
    op: OpId,
    input: ValueId,
    out_ty: NdType,
) -> OpId {
    clone_group_convolution_impl(rw, op, input, out_ty, true)
}

fn clone_group_convolution_impl(
    rw: &mut PatternRewriter,
    op: OpId,
    input: ValueId,
    out_ty: NdType,
    aligned: bool,
) -> OpId {
    let mut operands = rw.ctx.op(op).operands.clone();
    operands[0] = input;
    let name = rw.ctx.op(op).name.clone();
    let new = rw.create_before(op, name, operands, vec![out_ty]);
    for (k, v) in rw.ctx.op(op).attrs.clone() {
        rw.ctx.set_attr(new, &k, v);
    }
    if aligned {
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new).loc = Some(format!("{base}.aligned"));
    } else {
        let loc = rw.ctx.op(op).loc.clone();
        rw.ctx.op_mut(new).loc = loc;
    }
    new
}

/// :464-495 `expandDimToReshape` — Expand → conv → Slice when no factor
/// divides the dim (the expand pads the dim up to a multiple).
fn expand_dim_to_reshape(
    rw: &mut PatternRewriter,
    op: OpId,
    dim_to_expand: usize,
    divide: i64,
    group: bool,
) -> OpId {
    let input = rw.ctx.op(op).operands[0];
    let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let out_shape = rw
        .ctx
        .value(rw.ctx.op(op).results[0])
        .ty
        .shape
        .raw()
        .to_vec();
    let new_size = (in_shape[dim_to_expand] + divide - 1) / divide * divide;
    let mut pad_end = vec![0i64; in_shape.len()];
    pad_end[dim_to_expand] = new_size - in_shape[dim_to_expand];
    // IE::ExpandOp::create — pads_begin/pads_end IntArrays; the output
    // type is inferred from the input (changeShape, the order kept)
    let expand_ty = change_shape(&rw.ctx.value(input).ty.clone(), {
        let mut s = in_shape.clone();
        s[dim_to_expand] = new_size;
        s
    });
    let expand = rw.create_before(
        op,
        OpName::new("IE", "Expand"),
        vec![input],
        vec![expand_ty],
    );
    rw.ctx.set_attr(
        expand,
        "pads_begin",
        Attribute::IntArray(vec![0; pad_end.len()]),
    );
    rw.ctx
        .set_attr(expand, "pads_end", Attribute::IntArray(pad_end));
    let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(expand).loc = Some(format!("{base}.expand"));
    let expand_out = rw.ctx.op(expand).results[0];
    // the conv over the expanded input, output retyped to the padded H/W
    // (:489-491 targetOutType = op.getOutput().getType().changeShape —
    // the order preserved); buildCustomOp for the GroupConvolution
    // instantiation appends ".aligned" (:467-470)
    let mut target_out = out_shape.clone();
    target_out[dim_to_expand] = new_size;
    let conv = if group {
        clone_group_convolution_aligned(
            rw,
            op,
            expand_out,
            change_shape(
                &rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone(),
                target_out,
            ),
        )
    } else {
        clone_convolution(
            rw,
            op,
            expand_out,
            change_shape(
                &rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone(),
                target_out,
            ),
        )
    };
    // IE::SliceOp::create — offsets 0, sizes = the ORIGINAL output shape;
    // the result type inferred from the new conv's output
    let conv_out = rw.ctx.op(conv).results[0];
    let slice = rw.create_before(
        op,
        OpName::new("IE", "Slice"),
        vec![conv_out],
        vec![change_shape(
            &rw.ctx.value(conv_out).ty.clone(),
            out_shape.clone(),
        )],
    );
    rw.ctx.set_attr(
        slice,
        "static_offsets",
        Attribute::IntArray(vec![0; out_shape.len()]),
    );
    rw.ctx
        .set_attr(slice, "static_sizes", Attribute::IntArray(out_shape));
    rw.ctx.op_mut(slice).loc = Some(format!("{base}.slice"));
    let slice_out = rw.ctx.op(slice).results[0];
    rw.replace_op(op, &[slice_out]);
    conv
}

/// :498-791 `ReshapeConvInput<ConcreteOp>` — TWO registrations
/// (:1513-1517): the Convolution instantiation (favorLargerHeight =
/// TRUE) and the GroupConvolution instantiation (favorLargerHeight =
/// FALSE — "Disabling reshape with large height for GroupConv",
/// E147489: [1, C, 1, W] → [1, C, 4, W/4] with alignment = 4, the
/// reference's SDPA scale_multiply [1,32,1,1152] → [1,32,4,288]
/// window form; the Convolution form keeps the corpus-validated
/// max(4, dim/4) height).
struct ReshapeConvInput {
    favor_larger_height: bool,
    group: bool,
}

impl RewritePattern for ReshapeConvInput {
    fn name(&self) -> &'static str {
        if self.group {
            "ReshapeConvInput (GroupConvolution)"
        } else {
            "ReshapeConvInput (Convolution)"
        }
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_convolution_input_shape.cpp:431-791"
    }
    fn root_op(&self) -> Option<OpName> {
        if self.group {
            Some(OpName::new("IE", "GroupConvolution"))
        } else {
            Some(ie::CONVOLUTION())
        }
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // the root-op dispatch (the C++ OpRewritePattern<ConcreteOp>
        // match — the driver applies every pattern to every collected
        // op, so the instance guards its own root)
        if rw.ctx.op(op).name != self.root_op().unwrap() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let filter = rw.ctx.op(op).operands[1];
        let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let filter_shape = rw.ctx.value(filter).ty.shape.raw().to_vec();
        // :531-538 — dynamic tensors / non-4D decline
        if rw.ctx.value(input).ty.shape.is_dynamic()
            || in_shape.len() != 4
            || filter_shape.len() != 4
        {
            return Ok(false);
        }
        // :543-547 — the 1x1 conv with one spatial dim == 1
        if (in_shape[3] != 1 && in_shape[2] != 1) || filter_shape[3] != 1 || filter_shape[2] != 1 {
            return Ok(false);
        }
        // :549-555 — strides all 1
        let strides = rw
            .ctx
            .get_attr(op, "strides")
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .unwrap_or_default();
        if !strides.iter().all(|&s| s == 1) {
            return Ok(false);
        }
        // :557-563 — the alignOnH benefit gate
        let align_on_h = in_shape[2] == 1;
        if align_on_h
            && (in_shape[3] == VPU_SPATIAL_ALIGNMENT
                || in_shape.iter().product::<i64>() < THRESHOLD_FOR_BENEFICIAL)
        {
            return Ok(false);
        }
        let input_shape_to_align = if align_on_h { in_shape[3] } else { in_shape[2] };
        // :569-573 — the too-small gate
        if input_shape_to_align <= VPU_SPATIAL_ALIGNMENT
            || input_shape_to_align / VPU_SPATIAL_ALIGNMENT < 2
        {
            return Ok(false);
        }
        // :579-623 — the preferred-alignment override: only when
        // _preferredSpatialAlignment > 4; at member 278 it IS 4 (the
        // option fallback — the module doc), so the softmax search is
        // skipped (the recorded option-gated arm)
        let mut alignment = VPU_SPATIAL_ALIGNMENT;
        // :625-634 — the DIMENSION_LIMIT arm
        if input_shape_to_align > VPU_DIMENSION_LIMIT {
            alignment = input_shape_to_align / VPU_DIMENSION_LIMIT;
            alignment = (alignment + VPU_SPATIAL_ALIGNMENT - 1) / VPU_SPATIAL_ALIGNMENT
                * VPU_SPATIAL_ALIGNMENT;
            if alignment > VPU_DIMENSION_LIMIT {
                alignment = VPU_DIMENSION_LIMIT;
            }
        }
        // :637-660 — find another factor when the dim is not divisible
        let mut conv_op = op;
        if input_shape_to_align % alignment != 0 {
            let val = input_shape_to_align;
            let mut factor = (val as f64).sqrt() as i64;
            while factor > 1 && val % factor != 0 {
                factor -= 1;
            }
            if factor == 1 {
                let min_size = rw
                    .ctx
                    .value(rw.ctx.op(op).results[0])
                    .ty
                    .shape
                    .total_size()
                    .unwrap_or(i64::MAX)
                    .min(in_shape.iter().product::<i64>());
                if min_size < THRESHOLD_FOR_BENEFICIAL {
                    return Ok(false);
                }
                conv_op = expand_dim_to_reshape(
                    rw,
                    op,
                    if align_on_h { 3 } else { 2 },
                    alignment,
                    self.group,
                );
            } else {
                alignment = factor;
            }
        }
        // :662-663 — re-read the (possibly replaced) conv's input
        let input = rw.ctx.op(conv_op).operands[0];
        let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let base = rw.ctx.op(conv_op).loc.clone().unwrap_or_default();
        // :666-674 — the out dim mappings
        let out_dim_mapping: Vec<Vec<i64>> = if align_on_h {
            vec![vec![0], vec![1], vec![2, 3], vec![3]]
        } else {
            vec![vec![0], vec![1], vec![2], vec![2, 3]]
        };
        // :676-709 — the ShapeCast-producer reuse arm: op1 → ShapeCast
        // (single use) → conv becomes op1 → conv → AR when the
        // producer is legal and the reshape input has H > 4, W > 4,
        // same C and N
        let maybe_reshape = rw.ctx.defining_op(input);
        let is_shape_cast = maybe_reshape
            .map(|d| rw.ctx.op(d).name == OpName::new("IE", "ShapeCast"))
            .unwrap_or(false);
        if is_shape_cast {
            let reshape_op = maybe_reshape.unwrap();
            let reshape_uses = rw.ctx.value(rw.ctx.op(reshape_op).results[0]).uses.len();
            if reshape_uses == 1 {
                let reshape_input = rw.ctx.op(reshape_op).operands[0];
                let producer = rw.ctx.defining_op(reshape_input);
                let is_producer_legal = producer
                    .map(|p| {
                        rw.ctx.value(reshape_input).uses.len() == 1
                            && !is_pure_view_op(&rw.ctx.op(p).name)
                    })
                    .unwrap_or(false);
                let conv_uses = rw.ctx.value(rw.ctx.op(conv_op).results[0]).uses.clone();
                let user_is_legal = conv_uses.len() != 1
                    || conv_uses
                        .iter()
                        .all(|u| is_pure_view_op(&rw.ctx.op(u.op).name));
                if is_producer_legal && user_is_legal {
                    let ri_shape = rw.ctx.value(reshape_input).ty.shape.raw().to_vec();
                    if ri_shape.len() == 4
                        && ri_shape[2] > VPU_SPATIAL_ALIGNMENT
                        && ri_shape[3] > VPU_SPATIAL_ALIGNMENT
                        && ri_shape[1] == in_shape[1]
                        && ri_shape[0] == in_shape[0]
                    {
                        // clone over the reshape's input, infer the
                        // shape (inferReturnTypes SHAPE mode — the
                        // layout components of the ORIGINAL conv output
                        // are kept, :702), AR back with the out mapping
                        let orig_out_ty = rw.ctx.value(rw.ctx.op(conv_op).results[0]).ty.clone();
                        let oc = rw.ctx.value(rw.ctx.op(conv_op).operands[1]).ty.shape.raw()[0];
                        let new_conv = if self.group {
                            clone_group_convolution(
                                rw,
                                conv_op,
                                reshape_input,
                                change_shape(
                                    &orig_out_ty,
                                    vec![ri_shape[0], oc, ri_shape[2], ri_shape[3]],
                                ),
                            )
                        } else {
                            clone_convolution(
                                rw,
                                conv_op,
                                reshape_input,
                                change_shape(
                                    &orig_out_ty,
                                    vec![ri_shape[0], oc, ri_shape[2], ri_shape[3]],
                                ),
                            )
                        };
                        let new_out = rw.ctx.op(new_conv).results[0];
                        let orig_out_shape = orig_out_ty.shape.raw().to_vec();
                        let ar = rw.create_before(
                            conv_op,
                            OpName::new("IE", "AffineReshape"),
                            vec![new_out],
                            vec![affine_reshape_out_type(
                                rw.ctx,
                                new_out,
                                &out_dim_mapping,
                                &orig_out_shape,
                            )?],
                        );
                        rw.ctx.set_attr(
                            ar,
                            "dim_mapping",
                            Attribute::StrArray(
                                out_dim_mapping.iter().map(|g| join_group(g)).collect(),
                            ),
                        );
                        rw.ctx
                            .set_attr(ar, "shape_value", Attribute::IntArray(orig_out_shape));
                        let ar_out = rw.ctx.op(ar).results[0];
                        rw.replace_op(conv_op, &[ar_out]);
                        return Ok(true);
                    }
                }
            }
        }
        // :711-727 — getNewHeightAndWidth: the favorLargerHeight=TRUE
        // form (the Convolution registration) vs the FALSE form (the
        // GroupConvolution registration — E147489)
        let (new_height, new_width) = if self.favor_larger_height {
            if align_on_h {
                let height = alignment.max(in_shape[3] / alignment);
                (height, in_shape[3] / height)
            } else {
                let height = alignment.max(in_shape[2] / alignment);
                (height, in_shape[2] / height)
            }
        } else if align_on_h {
            (alignment, in_shape[3] / alignment)
        } else {
            (in_shape[2] / alignment, alignment)
        };
        // :731-752 — the tile-divisibility search: numTiles == 1 on
        // this compilation (the module doc) — skipped
        // :754-771 — the input AffineReshape (IE::AffineReshapeOp::create
        // — the result type INFERRED from the input: the layout via
        // Const::inferAffineReshapeOutputLayout, IE/IR/ops/
        // affine_reshape.cpp:34-64; the round-6 fix — this was
        // rank-canonical NCHW, the order-annotation divergence root)
        let new_in_shape = vec![in_shape[0], in_shape[1], new_height, new_width];
        let in_dim_mapping: Vec<Vec<i64>> = if align_on_h {
            vec![vec![0], vec![1], vec![2], vec![2, 3]]
        } else {
            vec![vec![0], vec![1], vec![2, 3], vec![3]]
        };
        let in_ar_out_ty = affine_reshape_out_type(rw.ctx, input, &in_dim_mapping, &new_in_shape)?;
        let in_ar = rw.create_before(
            conv_op,
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![in_ar_out_ty],
        );
        rw.ctx.set_attr(
            in_ar,
            "dim_mapping",
            Attribute::StrArray(in_dim_mapping.iter().map(|g| join_group(g)).collect()),
        );
        rw.ctx
            .set_attr(in_ar, "shape_value", Attribute::IntArray(new_in_shape));
        rw.ctx.op_mut(in_ar).loc = Some(format!("{base}.balance_reshape_in"));
        let in_ar_out = rw.ctx.op(in_ar).results[0];
        // :772-782 — the clone over the reshaped input, output retyped
        // [N, OC, newH, newW] via changeShape on the ORIGINAL conv
        // output type (the order kept — :778-782)
        let orig_out_ty = rw.ctx.value(rw.ctx.op(conv_op).results[0]).ty.clone();
        let out_shape = orig_out_ty.shape.raw().to_vec();
        let oc = rw.ctx.value(rw.ctx.op(conv_op).operands[1]).ty.shape.raw()[0];
        let new_conv = if self.group {
            clone_group_convolution(
                rw,
                conv_op,
                in_ar_out,
                change_shape(&orig_out_ty, vec![out_shape[0], oc, new_height, new_width]),
            )
        } else {
            clone_convolution(
                rw,
                conv_op,
                in_ar_out,
                change_shape(&orig_out_ty, vec![out_shape[0], oc, new_height, new_width]),
            )
        };
        let new_out = rw.ctx.op(new_conv).results[0];
        // :783-787 — the output AffineReshape back to the original
        // shape (the type inferred from the new conv's output)
        let ar = rw.create_before(
            conv_op,
            OpName::new("IE", "AffineReshape"),
            vec![new_out],
            vec![affine_reshape_out_type(
                rw.ctx,
                new_out,
                &out_dim_mapping,
                &out_shape,
            )?],
        );
        rw.ctx.set_attr(
            ar,
            "dim_mapping",
            Attribute::StrArray(out_dim_mapping.iter().map(|g| join_group(g)).collect()),
        );
        rw.ctx
            .set_attr(ar, "shape_value", Attribute::IntArray(out_shape));
        let ar_out = rw.ctx.op(ar).results[0];
        rw.replace_op(conv_op, &[ar_out]);
        Ok(true)
    }
}

/// getIntArrayOfArray — the dim_mapping group joined (the substrate's
/// StrArray encoding of array-of-arrays).
fn join_group(g: &[i64]) -> String {
    g.iter()
        .map(|&v| v.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// :1502-1538 `safeRunOnFunc` — collectOpsAndApplyPatterns with the
/// pattern set (the corpus-relevant registration; the remaining
/// patterns are the recorded scoped gaps).
pub struct AdjustConvolutionInputShapePass;

impl Pass for AdjustConvolutionInputShapePass {
    fn name(&self) -> &'static str {
        "IE.adjust-convolution-input-shape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_convolution_input_shape.cpp:1491-1538"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            // (:1513-1517) the two ReshapeConvInput registrations:
            // Convolution with favorLargeHeight=TRUE, GroupConvolution
            // with favorLargeHeight=FALSE (E147489)
            set.add(Box::new(ReshapeConvInput {
                favor_larger_height: true,
                group: false,
            }));
            set.add(Box::new(ReshapeConvInput {
                favor_larger_height: false,
                group: true,
            }));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.adjust-convolution-input-shape",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn conv(
        ctx: &mut IrContext,
        body: BlockId,
        in_ty: NdType,
        filter_ty: NdType,
        out_ty: NdType,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let input = b.create(OpName::new("IE", "Add"), vec![], vec![in_ty], body);
        let filter = b.create(OpName::new("IE", "Add"), vec![], vec![filter_ty], body);
        let iv = b.ctx().op(input).results[0];
        let fv = b.ctx().op(filter).results[0];
        let conv = b.create(
            OpName::new("IE", "Convolution"),
            vec![iv, fv],
            vec![out_ty],
            body,
        );
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
        ] {
            b.ctx().set_attr(conv, k, v);
        }
        let cv = b.ctx().op(conv).results[0];
        b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        conv
    }

    /// The zdec2 q_0 form: [1,128,8,1] x [128,128,1,1] -> the
    /// AR[1,128,4,2] -> conv -> AR wrap (the AFTER dump's chain).
    #[test]
    fn conv_hw_wrap_fires() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        conv(
            &mut ctx,
            body,
            f16(vec![1, 128, 8, 1]),
            f16(vec![128, 128, 1, 1]),
            f16(vec![1, 128, 8, 1]),
        );
        AdjustConvolutionInputShapePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        assert_eq!(
            names,
            &[
                "Add",
                "Add",
                "AffineReshape",
                "Convolution",
                "AffineReshape",
                "return"
            ]
        );
        let in_ar = ops[2];
        // the in mapping [[0],[1],[2,3],[3]] + shape [1,128,4,2]
        assert_eq!(
            ctx.get_attr(in_ar, "shape_value")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 128, 4, 2].as_slice())
        );
        assert_eq!(
            ctx.get_attr(in_ar, "dim_mapping"),
            Some(&Attribute::StrArray(vec![
                "0".into(),
                "1".into(),
                "2,3".into(),
                "3".into()
            ]))
        );
        // the conv reads the AR, result [1,128,4,2]; the out AR maps
        // [[0],[1],[2],[2,3]] back to [1,128,8,1]
        let new_conv = ops[3];
        assert_eq!(
            ctx.value(ctx.op(new_conv).results[0]).ty.shape.raw(),
            &[1, 128, 4, 2]
        );
        let out_ar = ops[4];
        assert_eq!(
            ctx.value(ctx.op(out_ar).results[0]).ty.shape.raw(),
            &[1, 128, 8, 1]
        );
        assert_eq!(
            ctx.get_attr(out_ar, "dim_mapping"),
            Some(&Attribute::StrArray(vec![
                "0".into(),
                "1".into(),
                "2".into(),
                "2,3".into()
            ]))
        );
    }

    /// The qk form: [1,64,16,1] -> [1,64,4,4] (newH = max(4, 16/4)).
    #[test]
    fn conv_hw_wrap_16() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        conv(
            &mut ctx,
            body,
            f16(vec![1, 64, 16, 1]),
            f16(vec![16, 64, 1, 1]),
            f16(vec![1, 16, 16, 1]),
        );
        AdjustConvolutionInputShapePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let in_ar = ops[2];
        assert_eq!(
            ctx.get_attr(in_ar, "shape_value")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 64, 4, 4].as_slice())
        );
        let new_conv = ops[3];
        assert_eq!(
            ctx.value(ctx.op(new_conv).results[0]).ty.shape.raw(),
            &[1, 16, 4, 4]
        );
    }

    /// The too-small gate: H=4 declines ([1,320,4,1] — the reference's
    /// own doc comment example).
    #[test]
    fn too_small_declines() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        conv(
            &mut ctx,
            body,
            f16(vec![1, 320, 4, 1]),
            f16(vec![64, 320, 1, 1]),
            f16(vec![1, 64, 4, 1]),
        );
        let before: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        AdjustConvolutionInputShapePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let after: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(before, after);
    }

    /// H and W both > 1 declines (:543).
    #[test]
    fn both_spatial_dims_set_declines() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        conv(
            &mut ctx,
            body,
            f16(vec![1, 8, 16, 8]),
            f16(vec![4, 8, 1, 1]),
            f16(vec![1, 4, 16, 8]),
        );
        AdjustConvolutionInputShapePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ars = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "AffineReshape")
            .count();
        assert_eq!(ars, 0, "no wrap when both H and W > 1");
    }

    /// The GroupConvolution instantiation (favorLargerHeight = FALSE,
    /// E147489): the LFM SDPA scale_multiply form — [1,32,1,1152] x
    /// [32,1,1,1] (groups=32) -> in AR [1,32,4,288] with the W->H
    /// fold mapping [[0],[1],[2],[2,3]], the conv at [1,32,4,288],
    /// the out AR back to [1,32,1,1152] with [[0],[1],[2,3],[3]] —
    /// the reference's lfm-ie-exit chain 2416/2417 exactly.
    #[test]
    fn groupconv_wrap_fires_flat_window() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let mut b = OpBuilder::new(&mut ctx);
        let input = b.create(
            OpName::new("IE", "Add"),
            vec![],
            vec![f16(vec![1, 32, 1, 1152])],
            body,
        );
        let filter = b.create(
            OpName::new("IE", "Add"),
            vec![],
            vec![f16(vec![32, 1, 1, 1])],
            body,
        );
        let iv = b.ctx().op(input).results[0];
        let fv = b.ctx().op(filter).results[0];
        let gc = b.create(
            OpName::new("IE", "GroupConvolution"),
            vec![iv, fv],
            vec![f16(vec![1, 32, 1, 1152])],
            body,
        );
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
            (
                "groups",
                Attribute::Int {
                    value: 32,
                    width: 64,
                },
            ),
        ] {
            b.ctx().set_attr(gc, k, v);
        }
        let gcv = b.ctx().op(gc).results[0];
        b.create(OpName::new("func", "return"), vec![gcv], vec![], body);

        AdjustConvolutionInputShapePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        assert_eq!(
            names,
            &[
                "Add",
                "Add",
                "AffineReshape",
                "GroupConvolution",
                "AffineReshape",
                "return"
            ]
        );
        let in_ar = ops[2];
        assert_eq!(
            ctx.get_attr(in_ar, "shape_value")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 32, 4, 288].as_slice())
        );
        // alignOnH: the W dim folds into H — [[0],[1],[2],[2,3]]
        assert_eq!(
            ctx.get_attr(in_ar, "dim_mapping"),
            Some(&Attribute::StrArray(vec![
                "0".into(),
                "1".into(),
                "2".into(),
                "2,3".into()
            ]))
        );
        let new_conv = ops[3];
        assert_eq!(
            ctx.value(ctx.op(new_conv).results[0]).ty.shape.raw(),
            &[1, 32, 4, 288]
        );
        // the groups attr survives the clone
        assert_eq!(
            ctx.get_attr(new_conv, "groups").and_then(|a| a.as_int()),
            Some(32)
        );
        let out_ar = ops[4];
        assert_eq!(
            ctx.value(ctx.op(out_ar).results[0]).ty.shape.raw(),
            &[1, 32, 1, 1152]
        );
        assert_eq!(
            ctx.get_attr(out_ar, "dim_mapping"),
            Some(&Attribute::StrArray(vec![
                "0".into(),
                "1".into(),
                "2,3".into(),
                "3".into()
            ]))
        );
    }
}
