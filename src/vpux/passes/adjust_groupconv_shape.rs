//! `IE::AdjustGroupConvShapePass` — dialect/IE/transforms/passes/
//! adjust_groupconv_shape.cpp (431 l), 1:1 on the corpus-relevant
//! pattern.
//!
//! THE MILE-13 [1,48,1,32] RESTRUCTURE OWNER (dump-first pinned,
//! probe-ds13-eac: the reference enters ExpandActivationChannels with
//! the 28 DW GroupConvs ALREADY at `tensor<1x48x1x32> {groups = 48}` —
//! C=48 aligned, so the expansion never fires there; without this pass
//! our walk expands C 12->16 with 28 IE.Expand ops instead).
//! ReshapeGroupConvInput's KeepDimC arm: lcm(12, 16) = 48, W*C =
//! 128*12 = 1536 % 48 == 0 -> the ShapeCast view [1, 48, H=1, 32] with
//! the OC-broadcast splat weights [48,1,1,1] and groups = 48, the
//! output ShapeCast returning to [1,12,1,128].
//!
//! SliceGroupConvInput (the pass' step-1 pattern, :240-385: the
//! channel<4 Reorder->GroupConv->Reorder unroll into per-group slices)
//! declines on this graph (C = 12 >= 4) — translated as the gate
//! decline with the arm loud.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};

/// adjust_groupconv_shape.cpp:46-57 `isConstAndSameAsGroup` — a const
/// filter with exactly `groups` elements (the 1x1 depthwise form).
fn is_const_and_same_as_group(ctx: &IrContext, value: ValueId, groups: i64) -> bool {
    match ctx.defining_op(value) {
        Some(c) if ctx.op(c).name == OpName::new("const", "Declare") => {
            ctx.value(value).ty.shape.raw().iter().product::<i64>() == groups
        }
        _ => false,
    }
}

/// shape_infer.cpp:240-273 `getShapeCastExpandedShapeKeepDimC` — the
/// lcm(C, alignment) channel with the W*borrow.
fn get_shape_cast_expanded_shape_keep_dim_c(
    ctx: &IrContext,
    op: OpId,
    origin_shape: &[i64],
) -> Option<Vec<i64>> {
    let input_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
    let size_to_align =
        crate::vpux::dialect::layout_info::nce::get_alignment(&input_ty.elem_type) as i64;
    let channel_size = origin_shape[1];
    // Least Common Multiple
    let new_channel_size = num_lcm(channel_size, size_to_align);
    let total_size: i64 = input_ty.shape.raw().iter().product();
    let wc_size = origin_shape[3] * channel_size;
    // borrowing from W alone keeps H untouched
    if wc_size % new_channel_size == 0 {
        return Some(vec![
            origin_shape[0],
            new_channel_size,
            origin_shape[2],
            wc_size / new_channel_size,
        ]);
    }
    if total_size % new_channel_size == 0 {
        let factors = crate::vpux::passes::optimize_slice_expand::get_factors_pub(
            total_size / new_channel_size,
            2,
        )?;
        return Some(vec![
            origin_shape[0],
            new_channel_size,
            factors[0],
            factors[1],
        ]);
    }
    None
}

fn num_lcm(a: i64, b: i64) -> i64 {
    a * b / num_gcd(a, b)
}

fn num_gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// VPU::NCEInvariant::VPU_DIMENSION_LIMIT (nce_invariant.hpp:41).
const VPU_DIMENSION_LIMIT: i64 = 8192;

/// shape_infer.cpp:121-138 `getFactors` — `total` split into `num`
/// factors (num == 2: the larger first, H ≥ W; num > 2 fails; the
/// sqrt walk breaks ties at the first divisor from sqrt down).
fn get_factors(total: i64, num: usize) -> Option<Vec<i64>> {
    if total < 0 {
        return None;
    }
    if num == 1 {
        return Some(vec![total]);
    }
    if num > 2 {
        return None;
    }
    let mut i = (total as f64).sqrt() as i64;
    while i >= 1 {
        if total % i == 0 {
            return Some(vec![total / i, i]);
        }
        i -= 1;
    }
    None
}

/// shape_infer.cpp:213-237 `getShapeCastExpandedShapeInDimC` — the
/// elementwise fallback: N hardcoded to 1, C the alignment value, H/W
/// the even factor split of the remainder (H ≥ W).
fn get_shape_cast_expanded_shape_in_dim_c(
    ctx: &IrContext,
    op: OpId,
    origin_shape: &[i64],
) -> Option<Vec<i64>> {
    if origin_shape.is_empty() {
        return None;
    }
    let elem = ctx.value(ctx.op(op).operands[0]).ty.elem_type;
    let size_to_align = crate::vpux::dialect::layout_info::nce::get_alignment(&elem);
    let total_size: i64 = origin_shape.iter().product();
    if total_size % size_to_align != 0 {
        return None;
    }
    let remaining = total_size / size_to_align;
    let factors = get_factors(remaining, origin_shape.len() - 2)?;
    Some(vec![1, size_to_align, factors[0], factors[1]])
}

/// shape_infer.cpp:275-344 `getShapeCastExpandedShapeCanNotAlign` —
/// the not-divisible case: prime-factor the total (utils/factors.cpp
/// :54-63 getPrimeFactors — ascending, the residual prime last), then
/// walk the HW/C split — W the prime at shapeBegin, H the next, C the
/// product of the rest, bounded by VPU_DIMENSION_LIMIT.
fn get_shape_cast_expanded_shape_can_not_align(
    ctx: &IrContext,
    op: OpId,
    input_shape: &[i64],
) -> Option<Vec<i64>> {
    if input_shape.is_empty() {
        return None;
    }
    let elem = ctx.value(ctx.op(op).operands[0]).ty.elem_type;
    let size_to_align = crate::vpux::dialect::layout_info::nce::get_alignment(&elem);
    let total_size: i64 = input_shape.iter().product();
    if total_size % size_to_align == 0 {
        // :291-294 — the shape can be C-aligned: not this arm's case
        return None;
    }
    // getPrimeFactors — the factors.empty() check at :299-301 is dead
    // (the loop always pushes the residual)
    let mut n = total_size;
    let mut factors: Vec<i64> = Vec::new();
    let mut i = 2i64;
    while i < n {
        if n % i == 0 {
            factors.push(i);
            n /= i;
        } else {
            i += 1;
        }
    }
    factors.push(n);
    // Shape(inputShape.size(), 1) — the NHWC gate guarantees rank 4
    let mut new_shape = vec![1i64; input_shape.len()];
    match factors.len() {
        1 => new_shape[1] = factors[0],
        2 => {
            new_shape[1] = factors[1];
            new_shape[2] = factors[0];
        }
        _ => {
            // :327-341 — the while-walk: fold the small primes into C
            // until W*C >= 16, then trim C under the DIMENSION_LIMIT
            let mut sb = 0usize;
            let limit = factors.len() - 3;
            while sb != limit && factors[sb] * factors[sb + 2] < 16 {
                factors[sb + 2] *= factors[sb];
                sb += 1;
            }
            let mut pre_channel: i64 = factors[sb + 2..].iter().product();
            while sb != limit && pre_channel > VPU_DIMENSION_LIMIT {
                pre_channel /= factors[sb + 2];
                factors[sb + 2] *= factors[sb];
                sb += 1;
            }
            new_shape[3] = factors[sb];
            new_shape[2] = factors[sb + 1];
            new_shape[1] = pre_channel;
        }
    }
    if new_shape == input_shape {
        // :341-344 — not needing a reshape is this arm's decline
        return None;
    }
    Some(new_shape)
}

/// adjust_groupconv_shape.cpp:132-139 `isElementWised` — a splat
/// filter (+ a splat bias when present). The splat-ness: every element
/// window of the const's materialized content equal (the reference
/// reads ContentAttr::isSplat; the substrate's pass-created consts
/// carry materialized bytes).
fn is_element_wised(ctx: &IrContext, filter: ValueId, bias: Option<ValueId>) -> bool {
    let is_splat = |v: ValueId| -> bool {
        let Some(def) = ctx.defining_op(v) else {
            return false;
        };
        if ctx.op(def).name != OpName::new("const", "Declare") {
            return false;
        }
        let Some(bytes) = ctx
            .get_attr(def, "content_bytes")
            .and_then(|a| a.as_byte_arc())
        else {
            return false;
        };
        let per = (ctx.value(v).ty.elem_type.bit_width() / 8).max(1) as usize;
        if bytes.is_empty() || bytes.len() % per != 0 {
            return false;
        }
        let first = &bytes[..per];
        bytes.chunks(per).all(|w| w == first)
    };
    is_splat(filter) && bias.map(|b| is_splat(b)).unwrap_or(true)
}

/// adjust_groupconv_shape.cpp:59-98 `ReshapeGroupConvInput::
/// broadcastConst` — the splat filter re-declared at the broadcast
/// weight shape (the substrate materializes the storage-element window
/// repeated, keeping the storage_elem stamp — the same convention as
/// the mile-13 broadcast const in convert_to_scale_shift).
fn broadcast_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    activation: ValueId,
    dim_val: i64,
    on_dim: usize,
) -> Result<ValueId, String> {
    let _orig_in_shape = rw.ctx.value(activation).ty.shape.raw().to_vec();
    let (ic, oc) = if on_dim == 1 {
        (dim_val, 1)
    } else {
        (1, dim_val)
    };
    // Dims4D::Filter: {OC, IC, KY, KX} with KY = KX = 1
    let weight_shape = vec![oc, ic, 1, 1];
    let decl = rw
        .ctx
        .defining_op(activation)
        .filter(|&d| rw.ctx.op(d).name == OpName::new("const", "Declare"))
        .ok_or_else(|| "broadcastConst: the filter is not a constant".to_string())?;
    let src_ty = rw.ctx.value(activation).ty.clone();
    let storage = ie::storage_elem_of(rw.ctx, decl);
    let per = match storage.unwrap_or(src_ty.elem_type) {
        crate::vpux::ir::types::ElemType::F16 => 2usize,
        crate::vpux::ir::types::ElemType::F32 => 4usize,
        other => return Err(format!("broadcastConst: {other:?} filter const")),
    };
    let bytes = rw
        .ctx
        .get_attr(decl, "content_bytes")
        .and_then(|a| a.as_byte_arc())
        .ok_or("broadcastConst: the filter const has no content")?;
    if bytes.is_empty() || bytes.len() % per != 0 {
        return Err("broadcastConst: the filter const content is malformed".into());
    }
    // the SPLAT arm (:66-84): the base content reshaped to all-1s then
    // broadcast — every element window must be equal (the non-splat
    // arm's full transformation copy :85-92 is not reached: a
    // same-as-group DW filter carries one value)
    let first = &bytes[..per];
    if !bytes.chunks(per).all(|w| w == first) {
        return Err(
            "broadcastConst: the non-splat transformation-copy arm (adjust_groupconv_shape.             cpp:85-92) is not translated — no corpus path reaches it"
                .into(),
        );
    }
    let total: usize = weight_shape.iter().product::<i64>() as usize;
    let mut new_bytes = Vec::with_capacity(per * total);
    for _ in 0..total {
        new_bytes.extend_from_slice(first);
    }
    let ty = NdType::new(
        crate::vpux::ir::types::Shape(weight_shape),
        src_ty.order,
        src_ty.elem_type,
        src_ty.mem_kind,
    );
    let new = rw.create_before(anchor, OpName::new("const", "Declare"), vec![], vec![ty]);
    rw.ctx.op_mut(new).loc = rw.ctx.op(decl).loc.clone();
    rw.ctx.set_attr(
        new,
        "content",
        Attribute::Opaque(format!("Content(Content({} bytes @ 0))", new_bytes.len())),
    );
    rw.ctx
        .set_attr(new, "content_bytes", Attribute::Bytes(new_bytes.into()));
    ie::propagate_storage_elem(rw.ctx, new, decl);
    Ok(rw.ctx.op(new).results[0])
}

/// adjust_groupconv_shape.cpp:100-110 `reshapeOutput` — the output
/// ShapeCast back to the original shape (buildShapeCast).
fn reshape_output(
    rw: &mut PatternRewriter,
    anchor: OpId,
    orig_op: OpId,
    conv_output: ValueId,
) -> Result<ValueId, String> {
    let target_shape = rw
        .ctx
        .value(rw.ctx.op(orig_op).results[0])
        .ty
        .shape
        .raw()
        .to_vec();
    let in_ty = rw.ctx.value(conv_output).ty.clone();
    if in_ty.shape.raw().iter().product::<i64>() != target_shape.iter().product::<i64>() {
        return Err("reshapeOutput: element count mismatch".into());
    }
    let o = crate::vpux::ir::create_op_at(
        rw.ctx,
        OpName::new("IE", "ShapeCast"),
        vec![conv_output],
        vec![change_shape(&in_ty, &target_shape)],
        Some(ie::append_loc_str(
            &rw.ctx.op(orig_op).loc.clone().unwrap_or_default(),
            "output_reshape",
        )),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    rw.ctx
        .set_attr(o, "shape", Attribute::IntArray(target_shape));
    Ok(rw.ctx.op(o).results[0])
}

fn change_shape(ty: &NdType, shape: &[i64]) -> NdType {
    let mut out = ty.clone();
    out.shape = crate::vpux::ir::types::Shape(shape.to_vec());
    out.strides = None;
    out
}

/// adjust_groupconv_shape.cpp:61-229 `ReshapeGroupConvInput` (benefit
/// level 1, the pass' step 2).
struct ReshapeGroupConvInput;

impl RewritePattern for ReshapeGroupConvInput {
    fn name(&self) -> &'static str {
        "AdjustGroupConvShapePass::ReshapeGroupConvInput"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_groupconv_shape.cpp:61-229"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "GroupConvolution"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "GroupConvolution") {
            return Ok(false);
        }
        // VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT
        const ALIGNED_CHANNEL: i64 = 16;
        let (op_input, op_filter, op_bias) = {
            let od = rw.ctx.op(op);
            (od.operands[0], od.operands[1], od.operands.get(2).copied())
        };
        let groups = rw
            .ctx
            .get_attr(op, "groups")
            .and_then(|a| a.as_int())
            .ok_or("ReshapeGroupConvInput: GroupConvolution without groups")?;
        let in_ty = rw.ctx.value(op_input).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        // :132-135 — NHWC input only
        if in_ty.order != DimsOrder::NHWC {
            return Ok(false);
        }
        // :154-176 — the supportedGroupConv gate
        if in_ty.order != out_ty.order || in_ty.elem_type != out_ty.elem_type {
            return Ok(false);
        }
        let strides = rw
            .ctx
            .get_attr(op, "strides")
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .unwrap_or_default();
        if !strides.iter().all(|&v| v == 1) {
            return Ok(false);
        }
        // already aligned -> decline
        if groups % ALIGNED_CHANNEL == 0 {
            return Ok(false);
        }
        if !is_const_and_same_as_group(rw.ctx, op_filter, groups) {
            return Ok(false);
        }
        if let Some(bias) = op_bias {
            if !is_const_and_same_as_group(rw.ctx, bias, groups) {
                return Ok(false);
            }
        }
        // the PermuteQuantize-input arm (:178-183) — no PermuteQuantize
        // feeds the corpus GroupConvs (recorded)
        // :185-209 — the shape search: KeepDimC first, then the
        // elementwise InDimC / CanNotAlign fallbacks
        let in_shape = in_ty.shape.raw().to_vec();
        let new_input_shape = match get_shape_cast_expanded_shape_keep_dim_c(rw.ctx, op, &in_shape)
        {
            Some(s) => s,
            None => {
                // :190-193 — the fallbacks are elementwise-only
                // (a splat filter + splat/absent bias)
                if !is_element_wised(rw.ctx, op_filter, op_bias) {
                    return Ok(false);
                }
                // :193-195 — InDimC, then CanNotAlign
                match get_shape_cast_expanded_shape_in_dim_c(rw.ctx, op, &in_shape)
                    .or_else(|| get_shape_cast_expanded_shape_can_not_align(rw.ctx, op, &in_shape))
                {
                    Some(s) => s,
                    // :196-198 — both failed: the decline
                    None => return Ok(false),
                }
            }
        };
        // :212-222 — the ShapeCast'd input, the OC-broadcast weights,
        // the new GroupConv (groups = new C), the output ShapeCast
        let input = shape_cast_before(rw, op, op_input, &new_input_shape)?;
        let weights = broadcast_const(rw, op, op_filter, new_input_shape[1], 0)?;
        let mut operands = vec![input, weights];
        if let Some(bias) = op_bias {
            let bias = broadcast_const(rw, op, bias, new_input_shape[1], 1)?;
            operands.push(bias);
        }
        let new_out = change_shape(&out_ty, &new_input_shape);
        let new = rw.create_before(
            op,
            OpName::new("IE", "GroupConvolution"),
            operands,
            vec![new_out],
        );
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        for k in ["strides", "pads_begin", "pads_end", "dilations"] {
            if let Some(v) = rw.ctx.get_attr(op, k).cloned() {
                rw.ctx.set_attr(new, k, v);
            }
        }
        rw.ctx.set_attr(
            new,
            "groups",
            Attribute::Int {
                value: new_input_shape[1],
                width: 64,
            },
        );
        let new_conv_out = rw.ctx.op(new).results[0];
        let output = reshape_output(rw, op, op, new_conv_out)?;
        rw.replace_op(op, &[output]);
        Ok(true)
    }
}

/// vpux::IE::buildShapeCast — the ShapeCast view at `shape` (same
/// element count, order kept).
fn shape_cast_before(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    shape: &[i64],
) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    if in_ty.shape.raw().iter().product::<i64>() != shape.iter().product::<i64>() {
        return Err("buildShapeCast: element count mismatch".into());
    }
    let o = crate::vpux::ir::create_op_at(
        rw.ctx,
        OpName::new("IE", "ShapeCast"),
        vec![input],
        vec![change_shape(&in_ty, shape)],
        Some(rw.ctx.op(anchor).loc.clone().unwrap_or_default()),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    rw.ctx
        .set_attr(o, "shape", Attribute::IntArray(shape.to_vec()));
    Ok(rw.ctx.op(o).results[0])
}

/// adjust_groupconv_shape.cpp:232-385 `SliceGroupConvInput` (benefit
/// level 0, the pass' step 1) — the channel<4 per-group unroll. The
/// full gate chain translated 1:1 (:252-324); the unroll itself
/// (:325-385) stays LOUD — no gated graph reaches it (the C<4
/// candidates decline at groups==1 / the const-shape gate).
struct SliceGroupConvInput;

impl RewritePattern for SliceGroupConvInput {
    fn name(&self) -> &'static str {
        "AdjustGroupConvShapePass::SliceGroupConvInput"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_groupconv_shape.cpp:232-385"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "GroupConvolution"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "GroupConvolution") {
            return Ok(false);
        }
        // :256 — getGroups().value(): the canonicalizer's GroupsToAttr
        // stamps the attr at the first canonicalizer member; a
        // groups-less conv here is the reference's own UB (unreachable
        // on any post-[8] graph)
        let Some(groups) = rw.ctx.get_attr(op, "groups").and_then(|a| a.as_int()) else {
            return Ok(false);
        };
        let in_ty = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        // :267-269 — NHWC
        if in_ty.order != DimsOrder::NHWC {
            return Ok(false);
        }
        // :271-273 — in/out orders equal
        if in_ty.order != out_ty.order {
            return Ok(false);
        }
        // :275-277 — element types equal
        if in_ty.elem_type != out_ty.elem_type {
            return Ok(false);
        }
        // :279-285 — strides all 1
        let strides_all_one = rw
            .ctx
            .get_attr(op, "strides")
            .and_then(|a| a.as_int_array())
            .map(|s| s.iter().all(|&v| v == 1))
            .unwrap_or(false);
        if !strides_all_one {
            return Ok(false);
        }
        // :287-289 — channel < 4
        let channel = in_ty.shape.raw()[1];
        if channel >= 4 {
            return Ok(false);
        }
        // :291-293 — groups != 1 (the C=1 DW scaleshift products
        // decline here — the [243] walk-stop class)
        if groups == 1 {
            return Ok(false);
        }
        // :295-298 — the filter const's element count == groups
        if !is_const_and_same_as_group(rw.ctx, rw.ctx.op(op).operands[1], groups) {
            return Ok(false);
        }
        // :300-305 — the bias (when present) likewise
        if let Some(&bias) = rw.ctx.op(op).operands.get(2) {
            if !is_const_and_same_as_group(rw.ctx, bias, groups) {
                return Ok(false);
            }
        }
        // :307-310 — the input's defining Reorder, single use
        let input = rw.ctx.op(op).operands[0];
        let Some(pre_reorder) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(pre_reorder).name != OpName::new("IE", "Reorder") {
            return Ok(false);
        }
        if rw.ctx.value(rw.ctx.op(pre_reorder).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        // :312-316 — the first user is an NCHW-output Reorder, the conv
        // single-use
        if rw.ctx.value(rw.ctx.op(op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        let Some(post_use) = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .uses
            .first()
            .map(|u| u.op)
        else {
            return Ok(false);
        };
        if rw.ctx.op(post_use).name != OpName::new("IE", "Reorder") {
            return Ok(false);
        }
        if rw.ctx.value(rw.ctx.op(post_use).results[0]).ty.order != DimsOrder::NCHW {
            return Ok(false);
        }
        // :325-385 — the per-group unroll (the Slice/PermuteCast/weights
        // slice chain) — LOUD: no gated graph passes the chain above
        return Err(
            "AdjustGroupConvShape: the SliceGroupConvInput unroll (adjust_groupconv_shape.\
             cpp:325-385, the per-group Reorder->GroupConv->Reorder slices) is not \
             translated — no gated graph passes the gate chain"
                .into(),
        );
    }
}

/// adjust_groupconv_shape.cpp:396-424 `safeRunOnFunc` — step 1
/// (SliceGroupConvInput) then step 2 (ReshapeGroupConvInput).
pub struct AdjustGroupConvShapePass;

impl Pass for AdjustGroupConvShapePass {
    fn name(&self) -> &'static str {
        "IE.adjust-group-conv-shape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_groupconv_shape.cpp:396-424"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(SliceGroupConvInput));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.adjust-group-conv-shape",
                message: e,
            })?;
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(ReshapeGroupConvInput));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.adjust-group-conv-shape",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn nhwc_f16(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::NHWC,
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The corpus fire: the DW GroupConv [1,12,1,128]@NHWC groups=12
    /// with the [12,1,1,1] splat filter becomes the [1,48,1,32]
    /// ShapeCast view + groups=48 + the [48,1,1,1] weights + the
    /// output ShapeCast back.
    #[test]
    fn keep_dim_c_borrows_from_w() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let gc;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let act = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![nhwc_f16(vec![1, 12, 1, 128])],
                body,
            );
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![12, 1, 1, 1])],
                body,
            );
            let bits = crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(0.5);
            b.ctx().set_attr(
                w,
                "content_bytes",
                Attribute::Bytes(vec![bits.to_le_bytes(); 12].concat().into()),
            );
            let (av, wv) = (b.ctx().op(act).results[0], b.ctx().op(w).results[0]);
            gc = b.create(
                OpName::new("IE", "GroupConvolution"),
                vec![av, wv],
                vec![nhwc_f16(vec![1, 12, 1, 128])],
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
                        value: 12,
                        width: 64,
                    },
                ),
            ] {
                b.ctx().set_attr(gc, k, v);
            }
            let out = b.ctx().op(gc).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(ReshapeGroupConvInput
            .match_and_rewrite(gc, &mut rw)
            .unwrap());
        let new_gc = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(new_gc, "groups").and_then(|a| a.as_int()),
            Some(48)
        );
        assert_eq!(
            ctx.value(ctx.op(new_gc).operands[0])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![1, 48, 1, 32]
        );
        assert_eq!(
            ctx.value(ctx.op(new_gc).operands[1])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![48, 1, 1, 1]
        );
        // the output ShapeCast returns to [1,12,1,128]
        let ret = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        let ret_in = ctx.op(ret).operands[0];
        assert_eq!(
            ctx.value(ret_in).ty.shape.raw().to_vec(),
            vec![1, 12, 1, 128]
        );
        assert_eq!(
            ctx.op(ctx.defining_op(ret_in).unwrap()).name,
            OpName::new("IE", "ShapeCast")
        );
    }

    /// shape_infer.cpp:121-138 `getFactors` — the sqrt-walk split
    /// (num==2: larger first) and the num>2 decline.
    #[test]
    fn get_factors_reference_forms() {
        // 72 = 8*9: sqrt(72)=8.48 -> i=8: 72%8==0 -> [9, 8]
        assert_eq!(get_factors(72, 2), Some(vec![9, 8]));
        // num==1: [total]
        assert_eq!(get_factors(72, 1), Some(vec![72]));
        // num>2 declines
        assert_eq!(get_factors(72, 3), None);
        // negative declines
        assert_eq!(get_factors(-4, 2), None);
        // the prime case: sqrt(7)=2 -> i=2: 7%2!=0 -> i=1: [7, 1]
        assert_eq!(get_factors(7, 2), Some(vec![7, 1]));
    }

    /// shape_infer.cpp:275-344 `getShapeCastExpandedShapeCanNotAlign`
    /// — the reference's own examples: [1, 1, 289, 289] (total 83521,
    /// not divisible by 16; primes [17, 17, 17, 17] -> the HW walk
    /// folds W*C under 16) and the [1, 1, 1384, 27] form.
    #[test]
    fn can_not_align_reference_examples() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) =
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let input = ctx.add_block_arg(body, nhwc_f16(vec![1, 1, 289, 289]));
        let mut b = OpBuilder::new(&mut ctx);
        let gc = b.create(
            OpName::new("IE", "GroupConvolution"),
            vec![input],
            vec![nhwc_f16(vec![1, 1, 289, 289])],
            body,
        );
        // [1, 1, 289, 289]: total 83521 = 17^4, % 16 != 0 -> this arm's
        // case; primes [17, 17, 17, 17]: the walk folds
        // factors[0]*factors[2] = 289 >= 16 immediately -> W=17, H=17,
        // C=17*17=289
        assert_eq!(
            get_shape_cast_expanded_shape_can_not_align(&ctx, gc, &[1, 1, 289, 289]),
            Some(vec![1, 289, 17, 17]),
            "the reference doc example (:279-280)"
        );
        // [1, 1, 16, 16]: total 256 % 16 == 0 -> the arm declines (the
        // C-alignable case)
        assert_eq!(
            get_shape_cast_expanded_shape_can_not_align(&ctx, gc, &[1, 1, 16, 16]),
            None
        );
    }

    /// shape_infer.cpp:213-237 `getShapeCastExpandedShapeInDimC` — the
    /// elementwise fallback: N=1, C=the alignment (f16 -> 16), H/W the
    /// even split. [1, 3, 512, 512]: total 786432 / 16 = 49152 =
    /// 256*192 -> [1, 16, 256, 192].
    #[test]
    fn in_dim_c_reference_example() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) =
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let input = ctx.add_block_arg(body, nhwc_f16(vec![1, 3, 512, 512]));
        let mut b = OpBuilder::new(&mut ctx);
        let gc = b.create(
            OpName::new("IE", "GroupConvolution"),
            vec![input],
            vec![nhwc_f16(vec![1, 3, 512, 512])],
            body,
        );
        assert_eq!(
            get_shape_cast_expanded_shape_in_dim_c(&ctx, gc, &[1, 3, 512, 512]),
            Some(vec![1, 16, 256, 192]),
            "shape_infer.cpp's own doc example (:168-169)"
        );
        // a total not divisible by 16 declines
        assert_eq!(
            get_shape_cast_expanded_shape_in_dim_c(&ctx, gc, &[1, 1, 7, 1]),
            None
        );
    }
}
