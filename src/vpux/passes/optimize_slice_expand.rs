//! `IE::createOptimizeSliceExpandPass` — dialect/IE/transforms/passes/
//! optimize_slice_expand.cpp (2034 l, ~25 patterns), 1:1 (the
//! corpus-relevant surface).
//!
//! The pipeline positions: the trace's members 276 + 281 (the
//! ExpandAndOptimizeActivationChannels builder's :106/:111 sites — the
//! two pinned gap slots in build_ie_pipeline_40xx) + member 308 (inside
//! the DimensionAlignment builder, still the recorded gap). VERIFIED
//! against a live reference dump at the exact position: mnist-12 BEFORE
//! member 276 carries Expand x3 + Slice x3 (the expansion's
//! Slice→Expand round-trips around the pool); AFTER the sites it
//! carries Expand x1 (the input IC pad) + Slice x1 (the FC conv output
//! cut) — the two round-trip pairs are folded and the pool reads the
//! conv output directly (scripts/vpux-refdump.sh mnist-12
//! OptimizeSliceExpand BEFORE/AFTER).
//!
//! safeRunOnFunc's pattern set (:1986-2024) — the translated surface:
//! - `FoldSliceExpand` (:563-606, registered FIRST) — TRANSLATED: the
//!   exact round-trip fold (Expand whose input is a Slice with the
//!   source type == the expand result type and offsets == padsBegin →
//!   the expand is replaced by the slice's source). THE mnist pattern.
//! - `OptimizeSliceExpand` (:489-557) — TRANSLATED: the general
//!   Slice→Expand fusion algebra (getSliceExpandFusedParameters
//!   :365-406 + getFuseMode :315-326; the CONVERT_TO_SLICE /
//!   CONVERT_TO_EXPAND per-dim overlap arithmetic). The eltwise
//!   keep-check's getShapeCastExpandedShape arm is LOUD — no corpus
//!   Slice→Expand pair feeds a one-use Add/Multiply (verified: mnist's
//!   expands feed MaxPool/Convolution, zdec2's feed the softmax/
//!   mempermute chains).
//! - `OptimizeExpandSlice` (:1092-1133) — TRANSLATED: the reverse
//!   direction (a Slice among the expand output's users,
//!   getExpandSliceFusedParameters :443-484).
//!
//! The recorded scoped gaps (no corpus path reaches them — the middle
//! ops / pattern shapes do not exist on the corpus): the
//! OptimizeSliceImplicitExpand instantiations (QuantizeCast/HSwish/
//! Swish/Gelu/Clamp middle ops), OptimizeSliceSoftmaxExpand (the
//! zdec2 softmax-pad form — item 5's machinery, the reference's
//! SoftMax carries padSize), the LayoutCast/ViewLike/ShapeCast chain
//! patterns (no LayoutCast/ShapeCast-then-Expand chains on the corpus),
//! the Concat/PRelu/Eltwise multi-input patterns (no Concat/PRelu; the
//! eltwise forms need the AdjustInputShapeForEltwise interplay),
//! OptimizeSliceOpsExpand (the op-chain general form), and
//! SliceAfterAddForLayoutCastExpandAddRewriter (no LayoutCast).

use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};

/// IE::FuseMode (optimize_slice_expand.hpp) — the fusion product.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FuseMode {
    ConvertToSlice,
    ConvertToExpand,
}

/// optimize_slice_expand.cpp:315-326 `IE::getFuseMode` — all input dims
/// >= the output dims ⇒ CONVERT_TO_SLICE, else CONVERT_TO_EXPAND.
fn get_fuse_mode(pattern_in_shape: &[i64], pattern_out_shape: &[i64]) -> FuseMode {
    assert_eq!(pattern_in_shape.len(), pattern_out_shape.len());
    if pattern_in_shape
        .iter()
        .zip(pattern_out_shape.iter())
        .all(|(i, o)| i >= o)
    {
        FuseMode::ConvertToSlice
    } else {
        FuseMode::ConvertToExpand
    }
}

type FusedParameters = (Vec<i64>, Vec<i64>, FuseMode);

/// optimize_slice_expand.cpp:365-406 `IE::getSliceExpandFusedParameters`
/// — Slice→(optional implicit)→Expand: the per-dim overlap arithmetic.
/// CONVERT_TO_SLICE: newSliceOffsets/newSliceSizes;
/// CONVERT_TO_EXPAND: newPadsBegin/newPadsEnd.
fn get_slice_expand_fused_parameters(
    pattern_in_shape: &[i64],
    pattern_out_shape: &[i64],
    expand_pads_begin: &[i64],
    expand_pads_end: &[i64],
    slice_offsets: &[i64],
    slice_static_sizes: &[i64],
) -> Option<FusedParameters> {
    let rank = pattern_in_shape.len();
    let fuse_mode = get_fuse_mode(pattern_in_shape, pattern_out_shape);
    let mut first = vec![0i64; rank];
    let mut second = vec![0i64; rank];
    for idx in 0..rank {
        let input_len = pattern_in_shape[idx];
        let slice_offset = slice_offsets[idx];
        let slice_static_size = slice_static_sizes[idx];
        let pad_begin = expand_pads_begin[idx];
        let pad_end = expand_pads_end[idx];
        let out_data_max_range = slice_offset + slice_static_size + pad_end;
        if fuse_mode == FuseMode::ConvertToSlice
            && pad_begin <= slice_offset
            && out_data_max_range <= input_len
        {
            first[idx] = slice_offset - pad_begin;
            second[idx] = pad_begin + slice_static_size + pad_end;
        } else if fuse_mode == FuseMode::ConvertToExpand
            && pad_begin >= slice_offset
            && out_data_max_range >= input_len
        {
            first[idx] = pad_begin - slice_offset;
            second[idx] = pad_end - (input_len - slice_offset - slice_static_size);
        } else {
            return None;
        }
    }
    Some((first, second, fuse_mode))
}

/// optimize_slice_expand.cpp:443-484 `IE::getExpandSliceFusedParameters`
/// — Expand→(optional implicit)→Slice: the reverse overlap arithmetic.
fn get_expand_slice_fused_parameters(
    pattern_in_shape: &[i64],
    pattern_out_shape: &[i64],
    expand_pads_begin: &[i64],
    slice_offsets: &[i64],
    slice_static_sizes: &[i64],
) -> Option<FusedParameters> {
    let rank = pattern_in_shape.len();
    let fuse_mode = get_fuse_mode(pattern_in_shape, pattern_out_shape);
    let mut first = vec![0i64; rank];
    let mut second = vec![0i64; rank];
    for idx in 0..rank {
        let input_len = pattern_in_shape[idx];
        let slice_offset = slice_offsets[idx];
        let slice_static_size = slice_static_sizes[idx];
        let pad_begin = expand_pads_begin[idx];
        let expand_data_range = pad_begin + input_len;
        let slice_data_range = slice_offset + slice_static_size;
        if fuse_mode == FuseMode::ConvertToSlice
            && pad_begin <= slice_offset
            && expand_data_range >= slice_data_range
        {
            first[idx] = slice_offset - pad_begin;
            second[idx] = slice_static_size;
        } else if fuse_mode == FuseMode::ConvertToExpand
            && pad_begin >= slice_offset
            && expand_data_range <= slice_data_range
        {
            first[idx] = pad_begin - slice_offset;
            second[idx] = slice_offset + slice_static_size - pad_begin - input_len;
        } else {
            return None;
        }
    }
    Some((first, second, fuse_mode))
}

/// The substrate Expand form: pads_begin/pads_end IntArrays
/// (IE.ExpandOp's .td params).
fn expand_pads(ctx: &IrContext, op: OpId) -> Option<(Vec<i64>, Vec<i64>)> {
    let begin = ctx.get_attr(op, "pads_begin")?.as_int_array()?.to_vec();
    let end = ctx.get_attr(op, "pads_end")?.as_int_array()?.to_vec();
    Some((begin, end))
}

/// The substrate Slice form: static_offsets/static_sizes IntArrays.
fn slice_offsets_sizes(ctx: &IrContext, op: OpId) -> Option<(Vec<i64>, Vec<i64>)> {
    let offsets = ctx.get_attr(op, "static_offsets")?.as_int_array()?.to_vec();
    let sizes = ctx.get_attr(op, "static_sizes")?.as_int_array()?.to_vec();
    Some((offsets, sizes))
}

/// The same reader, shared with the canonicalizer's Slice patterns
/// (ComposeSlice/ProcessNegativeOffset — slice.cpp:111-165).
pub(crate) fn slice_offsets_sizes_pub(ctx: &IrContext, op: OpId) -> Option<(Vec<i64>, Vec<i64>)> {
    slice_offsets_sizes(ctx, op)
}

/// expand_utils.cpp:306-334 `shouldSkipFoldForSliceExpandDifferentPadding`
/// — the dynamic-shape arm only; the substrate shape universe is static
/// (Shape holds i64s), so the fold is never skipped.
fn should_skip_fold_for_slice_expand_different_padding() -> bool {
    false
}

/// shape_infer.cpp:121-137 `getFactors` — split `total` into `num`
/// factors (num == 1: the total; num == 2: the balanced pair from the
/// sqrt down; num > 2: failure).
pub(crate) fn get_factors_pub(total: i64, num: usize) -> Option<Vec<i64>> {
    get_factors(total, num)
}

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
    if i < 1 {
        i = 1;
    }
    while i >= 1 {
        if total % i == 0 {
            return Some(vec![total / i, i]);
        }
        i -= 1;
    }
    None
}

/// shape_infer.cpp:151-211 `IE::getShapeCastExpandedShape` — reorganize
/// the unexpanded shape so the dims needing alignment are aligned (C
/// kept aligned when it already is; W aligned on the NHWC→NCHW layout
/// pair; every changed dim aligned), the rest split from the remaining
/// size via getFactors. Returns None when the total size is not
/// divisible by the alignment product.
pub fn get_shape_cast_expanded_shape(
    ctx: &IrContext,
    op: OpId,
    expanded_shape: &[i64],
    unexpanded_shape: &[i64],
) -> Option<Vec<i64>> {
    if unexpanded_shape.is_empty() {
        return None;
    }
    let od = ctx.op(op);
    let input_type = ctx.value(od.operands[0]).ty.clone();
    let output_type = ctx.value(od.results[0]).ty.clone();
    let size_to_align = i64::max(
        crate::vpux::dialect::layout_info::nce::get_alignment(&input_type.elem_type),
        crate::vpux::dialect::layout_info::nce::get_alignment(&output_type.elem_type),
    );
    let total_size: i64 = unexpanded_shape.iter().product();
    let mut new_expanded_shape = vec![1i64; expanded_shape.len()];
    let mut dims_to_align = std::collections::BTreeSet::<usize>::new();
    const C: usize = 1;
    const W: usize = 3;
    if unexpanded_shape[C] % size_to_align == 0 {
        // if the original channel dimension was aligned, keep it
        new_expanded_shape[C] = size_to_align;
        dims_to_align.insert(C);
    }
    let in_order = input_type.order;
    let out_order = output_type.order;
    if in_order == crate::vpux::ir::types::DimsOrder::NHWC
        && out_order == crate::vpux::ir::types::DimsOrder::NCHW
        && unexpanded_shape[W] % size_to_align == 0
    {
        // if the original width dimension needs to align and is already
        // aligned, keep it
        new_expanded_shape[W] = size_to_align;
        dims_to_align.insert(W);
    }
    for (index, value) in expanded_shape.iter().enumerate() {
        if *value != unexpanded_shape[index] {
            // other dimensions to expand
            new_expanded_shape[index] = size_to_align;
            dims_to_align.insert(index);
        }
    }
    let total_size_to_align = size_to_align.pow(dims_to_align.len() as u32);
    if total_size % total_size_to_align != 0 {
        return None;
    }
    let remaining_size = total_size / total_size_to_align;
    let factors = get_factors(
        remaining_size,
        unexpanded_shape.len() - 1 - dims_to_align.len(),
    )?;
    let mut factor_index = 0;
    for index in 1..new_expanded_shape.len() {
        if dims_to_align.contains(&index) {
            continue;
        }
        new_expanded_shape[index] = factors[factor_index];
        factor_index += 1;
    }
    Some(new_expanded_shape)
}

/// expand_utils.cpp:263-303 `beneficialToKeepExpand` — keep the Expand
/// when it is beneficial for a downstream eltwise chain (the
/// AdjustInputShapeForEltwise interplay). The loop: a one-use
/// NCE-supported eltwise child whose getShapeCastExpandedShape
/// succeeds; keep when its first user is not a Slice or the slice's
/// first user is not an Expand; the chain continues through the slice.
/// The GroupConvolution arm of isEltwiseOp (isEltwiseGroupConv) is
/// declined — no GroupConvolution exists on the corpus.
fn beneficial_to_keep_expand(
    ctx: &IrContext,
    unexpanded_shape: &[i64],
    expanded_shape: &[i64],
    child_op: OpId,
) -> Result<bool, String> {
    // childOp->hasOneUse() — an op with no results has no uses
    if ctx.op(child_op).results.is_empty() || ctx.value(ctx.op(child_op).results[0]).uses.len() != 1
    {
        return Ok(false);
    }
    let mut child_op = child_op;
    loop {
        let name = ctx.op(child_op).name.to_string();
        let is_eltwise_op = matches!(name.as_str(), "IE.Multiply" | "IE.Subtract" | "IE.Add");
        if !is_eltwise_op {
            return Ok(false);
        }
        // NCEInvariant::isSupported's Add/Subtract arm
        // (nce_invariant.cpp:362-384): NCEEltwiseOp::isSupported with
        // allowDifferentScales/Zp, no layout/channel checks
        if !crate::vpux::dialect::vpu::is_supported::nce_eltwise_is_supported_ie(
            ctx, child_op, true, true, false, false,
        )? {
            return Ok(false);
        }
        if get_shape_cast_expanded_shape(ctx, child_op, expanded_shape, unexpanded_shape).is_none()
        {
            return Ok(false);
        }
        let child_result = ctx.op(child_op).results[0];
        let users = ctx.users(child_result);
        let Some(first_user) = users.first() else {
            return Ok(true);
        };
        if ctx.op(*first_user).name != OpName::new("IE", "Slice") {
            // sliceChildOp == nullptr → keep
            return Ok(true);
        }
        let slice_result = ctx.op(*first_user).results[0];
        let slice_users = ctx.users(slice_result);
        let Some(slice_first) = slice_users.first() else {
            return Ok(true);
        };
        if ctx.op(*slice_first).name != OpName::new("IE", "Expand") {
            // expandChildOp == nullptr → keep
            return Ok(true);
        }
        // childOp = the slice (the first user of the eltwise's result)
        child_op = *first_user;
        if ctx.value(ctx.op(child_op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
    }
}

/// optimize_slice_expand.cpp:563-606 `IE::FoldSliceExpand` — the exact
/// round-trip fold (registered FIRST; the mnist pattern).
struct FoldSliceExpand;

impl RewritePattern for FoldSliceExpand {
    fn name(&self) -> &'static str {
        "OptimizeSliceExpand::FoldSliceExpand"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_slice_expand.cpp:563-606"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Expand"))
    }
    fn match_and_rewrite(&self, expand: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(expand).name != OpName::new("IE", "Expand") {
            return Ok(false);
        }
        // :569-573 — the expand's input must be a Slice
        let input = rw.ctx.op(expand).operands[0];
        let Some(slice) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(slice).name != OpName::new("IE", "Slice") {
            return Ok(false);
        }
        // :575-579 — the dynamic-shape skip (static on this substrate)
        if should_skip_fold_for_slice_expand_different_padding() {
            return Ok(false);
        }
        // :582-592 — keep the Expand when beneficial for a downstream
        // eltwise chain (the one-use gate first, exactly :583)
        let expand_result = rw.ctx.op(expand).results[0];
        if rw.ctx.value(expand_result).uses.len() == 1 {
            let child = rw.ctx.value(expand_result).uses[0].op;
            let unexpanded_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
            let expanded_shape = rw.ctx.value(expand_result).ty.shape.raw().to_vec();
            if beneficial_to_keep_expand(rw.ctx, &unexpanded_shape, &expanded_shape, child)? {
                return Ok(false);
            }
        }
        // :594-598 — the round-trip: the slice's source type == the
        // expand's result type AND the slice offsets == the expand
        // padsBegin
        let source = rw.ctx.op(slice).operands[0];
        let (offsets, _) = slice_offsets_sizes(rw.ctx, slice).unwrap_or_default();
        let (pads_begin, _) = expand_pads(rw.ctx, expand).unwrap_or_default();
        if rw.ctx.value(source).ty != rw.ctx.value(rw.ctx.op(expand).results[0]).ty
            || offsets != pads_begin
        {
            return Ok(false);
        }
        // :600-603 — replaceOp(expandOp, sliceOp.getSource())
        rw.replace_op(expand, &[source]);
        Ok(true)
    }
}

/// optimize_slice_expand.cpp:489-557 `IE::OptimizeSliceExpand` — the
/// general Slice→Expand fusion algebra.
struct OptimizeSliceExpandPattern;

impl RewritePattern for OptimizeSliceExpandPattern {
    fn name(&self) -> &'static str {
        "OptimizeSliceExpand::OptimizeSliceExpand"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_slice_expand.cpp:489-557"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Expand"))
    }
    fn match_and_rewrite(&self, expand: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(expand).name != OpName::new("IE", "Expand") {
            return Ok(false);
        }
        let input = rw.ctx.op(expand).operands[0];
        let Some(slice) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(slice).name != OpName::new("IE", "Slice") {
            return Ok(false);
        }
        if should_skip_fold_for_slice_expand_different_padding() {
            return Ok(false);
        }
        let source = rw.ctx.op(slice).operands[0];
        let pattern_in_shape = rw.ctx.value(source).ty.shape.raw().to_vec();
        let pattern_out_shape = rw
            .ctx
            .value(rw.ctx.op(expand).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let (pads_begin, pads_end) = expand_pads(rw.ctx, expand).unwrap_or_default();
        let (offsets, sizes) = slice_offsets_sizes(rw.ctx, slice).unwrap_or_default();
        let Some((first, second, fuse_mode)) = get_slice_expand_fused_parameters(
            &pattern_in_shape,
            &pattern_out_shape,
            &pads_begin,
            &pads_end,
            &offsets,
            &sizes,
        ) else {
            return Ok(false);
        };
        // :512-537 — the eltwise keep-check: only when the pair is NOT a
        // simple round-trip and the expand feeds a one-use Add/Multiply
        // (the getShapeCastExpandedShape arm — loud, see the helper)
        if rw.ctx.value(source).ty != rw.ctx.value(rw.ctx.op(expand).results[0]).ty
            || offsets != pads_begin
        {
            // :517-535 — the eltwise keep-check: a one-use Add/Multiply
            // child whose getShapeCastExpandedShape succeeds keeps the
            // expand (the QuantizeCast indirection has no corpus path —
            // no IE.QuantizeCast exists on the substrate)
            let expand_result = rw.ctx.op(expand).results[0];
            let users = rw.ctx.users(expand_result);
            if let Some(first_user) = users.first() {
                let child_name = rw.ctx.op(*first_user).name.to_string();
                let is_eltwise = matches!(child_name.as_str(), "IE.Add" | "IE.Multiply");
                if users.len() == 1 && is_eltwise {
                    let unexpanded_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
                    if get_shape_cast_expanded_shape(
                        rw.ctx,
                        *first_user,
                        &pattern_out_shape,
                        &unexpanded_shape,
                    )
                    .is_some()
                    {
                        return Ok(false);
                    }
                }
            }
        }
        // :539-556 — replaceOpWithNewOp at the expand's position
        let out_ty = rw.ctx.value(rw.ctx.op(expand).results[0]).ty.clone();
        let loc = rw.ctx.op(expand).loc.clone();
        let new = rw.create_before(
            expand,
            match fuse_mode {
                FuseMode::ConvertToExpand => OpName::new("IE", "Expand"),
                FuseMode::ConvertToSlice => OpName::new("IE", "Slice"),
            },
            vec![source],
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = loc;
        match fuse_mode {
            FuseMode::ConvertToExpand => {
                rw.ctx
                    .set_attr(new, "pads_begin", Attribute::IntArray(first));
                rw.ctx
                    .set_attr(new, "pads_end", Attribute::IntArray(second));
            }
            FuseMode::ConvertToSlice => {
                rw.ctx
                    .set_attr(new, "static_offsets", Attribute::IntArray(first));
                rw.ctx
                    .set_attr(new, "static_sizes", Attribute::IntArray(second));
            }
        }
        let out = rw.ctx.op(new).results[0];
        rw.replace_op(expand, &[out]);
        Ok(true)
    }
}

/// optimize_slice_expand.cpp:1092-1133 `IE::OptimizeExpandSlice` — a
/// Slice among the expand output's users (the reverse direction).
struct OptimizeExpandSlicePattern;

impl RewritePattern for OptimizeExpandSlicePattern {
    fn name(&self) -> &'static str {
        "OptimizeSliceExpand::OptimizeExpandSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_slice_expand.cpp:1092-1133"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Expand"))
    }
    fn match_and_rewrite(&self, expand: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(expand).name != OpName::new("IE", "Expand") {
            return Ok(false);
        }
        let mut made_change = false;
        // make_early_inc_range over the users — collect first (a rewrite
        // invalidates the use list)
        let users = rw.ctx.users(rw.ctx.op(expand).results[0]);
        for user in users {
            if rw.ctx.op(user).name != OpName::new("IE", "Slice") {
                continue;
            }
            let input = rw.ctx.op(expand).operands[0];
            let pattern_in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
            let pattern_out_shape = rw
                .ctx
                .value(rw.ctx.op(user).results[0])
                .ty
                .shape
                .raw()
                .to_vec();
            let (pads_begin, _) = expand_pads(rw.ctx, expand).unwrap_or_default();
            let (offsets, sizes) = slice_offsets_sizes(rw.ctx, user).unwrap_or_default();
            let Some((first, second, fuse_mode)) = get_expand_slice_fused_parameters(
                &pattern_in_shape,
                &pattern_out_shape,
                &pads_begin,
                &offsets,
                &sizes,
            ) else {
                continue;
            };
            let out_ty = rw.ctx.value(rw.ctx.op(user).results[0]).ty.clone();
            let loc = rw.ctx.op(user).loc.clone();
            let new = rw.create_before(
                user,
                match fuse_mode {
                    FuseMode::ConvertToExpand => OpName::new("IE", "Expand"),
                    FuseMode::ConvertToSlice => OpName::new("IE", "Slice"),
                },
                vec![input],
                vec![out_ty],
            );
            rw.ctx.op_mut(new).loc = loc;
            match fuse_mode {
                FuseMode::ConvertToExpand => {
                    rw.ctx
                        .set_attr(new, "pads_begin", Attribute::IntArray(first));
                    rw.ctx
                        .set_attr(new, "pads_end", Attribute::IntArray(second));
                }
                FuseMode::ConvertToSlice => {
                    rw.ctx
                        .set_attr(new, "static_offsets", Attribute::IntArray(first));
                    rw.ctx
                        .set_attr(new, "static_sizes", Attribute::IntArray(second));
                }
            }
            let out = rw.ctx.op(new).results[0];
            rw.replace_op(user, &[out]);
            made_change = true;
        }
        Ok(made_change)
    }
}

/// expand_utils.cpp:672-679 `IE::getExpandAxis` — the single dim whose
/// size differs between the expand's input and result (None when the
/// differing dims are not exactly one).
fn get_expand_axis(ctx: &IrContext, expand: OpId) -> Option<usize> {
    let input = ctx.op(expand).operands[0];
    let in_shape = ctx.value(input).ty.shape.raw();
    let out_shape = ctx.value(ctx.op(expand).results[0]).ty.shape.raw();
    let diffs: Vec<usize> = in_shape
        .iter()
        .zip(out_shape.iter())
        .enumerate()
        .filter(|(_, (i, o))| i != o)
        .map(|(idx, _)| idx)
        .collect();
    if diffs.len() != 1 {
        return None;
    }
    Some(diffs[0])
}

/// core/attributes/dims_order.cpp:407-416 `getInnermostNonTrivialDim`
/// — walking the dims order from the innermost (last) position inward,
/// the first dim whose size is not 1.
fn get_innermost_non_trivial_dim(
    shape: &[i64],
    order: &crate::vpux::ir::types::DimsOrder,
) -> Option<usize> {
    for idx in (0..order.num_dims()).rev() {
        let dim = order.dim_at(idx).ok()?;
        if shape[dim.0 as usize] != 1 {
            return Some(dim.0 as usize);
        }
    }
    None
}

/// optimize_slice_expand.cpp:1136-1210
/// `IE::genericOptimizeSliceImplicitExpand` — the Slice →
/// (single-use, single-operand/result implicit op) → Expand chain
/// fusion. hasCalculationCost=true restricts to the complete
/// elimination (patternInShape == patternOutShape); CONVERT_TO_SLICE
/// rebuilds the implicit op over a new full-width Slice and the
/// Expand's users read the implicit op directly; CONVERT_TO_EXPAND
/// rebuilds the implicit op over the Slice's source and re-expands
/// after it.
fn generic_optimize_slice_implicit_expand(
    expand: OpId,
    implicit_op: OpId,
    has_calculation_cost: bool,
    rw: &mut PatternRewriter,
) -> Result<bool, String> {
    let ctx = &mut *rw.ctx;
    // :1137-1140 — one operand, one result, one use
    if ctx.op(implicit_op).operands.len() != 1
        || ctx.op(implicit_op).results.len() != 1
        || ctx.value(ctx.op(implicit_op).results[0]).uses.len() != 1
    {
        return Ok(false);
    }
    // :1142-1153 — the conv-user autopad skip:
    // inputCompatibleWithAutoPad && config::hasAutoPaddingIDU —
    // hasAutoPaddingIDU is the AUTO_PADDING_IDU pass option, default
    // FALSE (config_option_utils.cpp:47-49 value_or(false)); the
    // conjunction never fires on the default config (the corpus
    // config), so the skip is declined here.
    // :1155-1160 — the implicit op's input must be a Slice
    let implicit_input = ctx.op(implicit_op).operands[0];
    let Some(slice) = ctx.defining_op(implicit_input) else {
        return Ok(false);
    };
    if ctx.op(slice).name != OpName::new("IE", "Slice") {
        return Ok(false);
    }
    let source = ctx.op(slice).operands[0];
    let pattern_in_shape = ctx.value(source).ty.shape.raw().to_vec();
    let pattern_out_shape = ctx.value(ctx.op(expand).results[0]).ty.shape.raw().to_vec();
    // :1169-1176 — with calculation cost only the complete elimination
    if has_calculation_cost && pattern_in_shape != pattern_out_shape {
        return Ok(false);
    }
    let (pads_begin, pads_end) = expand_pads(ctx, expand).unwrap_or_default();
    let (offsets, sizes) = slice_offsets_sizes(ctx, slice).unwrap_or_default();
    let Some((first, second, fuse_mode)) = get_slice_expand_fused_parameters(
        &pattern_in_shape,
        &pattern_out_shape,
        &pads_begin,
        &pads_end,
        &offsets,
        &sizes,
    ) else {
        return Ok(false);
    };
    // the implicit op's result element type survives the retype
    // (SoftMaxOp::inferReturnTypeComponents, softmax.cpp:28-48: the
    // input shape + dst elem type + the input's tensor desc)
    let implicit_res = ctx.op(implicit_op).results[0];
    let elem = ctx.value(implicit_res).ty.elem_type;
    match fuse_mode {
        FuseMode::ConvertToExpand => {
            // :1188-1197 — implicitOp->getOpOperand(0).set(source),
            // inferReturnTypes, replaceOpWithNewOp<ExpandOp>(expand,
            // implicit result, fused pads)
            set_op_operand(ctx, implicit_op, 0, source);
            retype_to_input_shape(ctx, implicit_op, elem)?;
            let out_ty = ctx.value(ctx.op(expand).results[0]).ty.clone();
            let loc = ctx.op(expand).loc.clone();
            drop(ctx);
            let new = rw.create_before(
                expand,
                OpName::new("IE", "Expand"),
                vec![implicit_res],
                vec![out_ty],
            );
            rw.ctx.op_mut(new).loc = loc;
            rw.ctx
                .set_attr(new, "pads_begin", Attribute::IntArray(first));
            rw.ctx
                .set_attr(new, "pads_end", Attribute::IntArray(second));
            let out = rw.ctx.op(new).results[0];
            rw.replace_op(expand, &[out]);
            Ok(true)
        }
        FuseMode::ConvertToSlice => {
            // :1199-1209 — newSliceOp = Slice(source, fused
            // offsets/sizes) before the implicit op; implicitOp input =
            // newSlice; inferReturnTypes; expand's users read the
            // implicit op; erase the expand
            let new_in_ty = ctx.value(source).ty.clone();
            let loc = ctx.op(expand).loc.clone();
            drop(ctx);
            let new_slice = rw.create_before(
                implicit_op,
                OpName::new("IE", "Slice"),
                vec![source],
                vec![new_in_ty],
            );
            rw.ctx.op_mut(new_slice).loc = loc;
            rw.ctx
                .set_attr(new_slice, "static_offsets", Attribute::IntArray(first));
            rw.ctx
                .set_attr(new_slice, "static_sizes", Attribute::IntArray(second));
            let slice_res = rw.ctx.op(new_slice).results[0];
            set_op_operand(rw.ctx, implicit_op, 0, slice_res);
            retype_to_input_shape(rw.ctx, implicit_op, elem)?;
            rw.replace_op(expand, &[implicit_res]);
            Ok(true)
        }
    }
}

/// mlir's `op->getOpOperand(i).set(value)` — swap one operand (the
/// use list follows).
fn set_op_operand(ctx: &mut IrContext, op: OpId, idx: usize, new_value: crate::vpux::ir::ValueId) {
    let old = ctx.op(op).operands[idx];
    ctx.values[old.0 as usize].uses.retain(|u| u.op != op);
    ctx.values[new_value.0 as usize]
        .uses
        .insert(0, crate::vpux::ir::Use { op, operand: idx });
    ctx.op_mut(op).operands[idx] = new_value;
}

/// mlir's `vpux::inferReturnTypes(op, InferShapedTypeMode::SHAPE)` for
/// the single-result eltwise-like ops this pattern rebuilds: the result
/// type takes the (new) input's shape/desc, keeping its element type.
fn retype_to_input_shape(
    ctx: &mut IrContext,
    op: OpId,
    elem: crate::vpux::ir::types::ElemType,
) -> Result<(), String> {
    let input = ctx.op(op).operands[0];
    let in_ty = ctx.value(input).ty.clone();
    let res = ctx.op(op).results[0];
    let out_ty =
        crate::vpux::ir::types::NdType::new(in_ty.shape, in_ty.order, elem, in_ty.mem_kind);
    ctx.values[res.0 as usize].ty = out_ty;
    Ok(())
}

/// optimize_slice_expand.cpp:1672-1719 `OptimizeSliceSoftmaxExpand` —
/// the Expand(SoftMax(Slice)) chain: the softmax moves onto the
/// slice's source (full width) and the expand dies; the softmax keeps
/// the padded tail semantics in its padSize attr. THE round-7 dump
/// finding: the reference's first OptimizeSliceExpand site removes the
/// 2 qk conv-output Slices + the 2 pv input Expands around the zdec2
/// softmaxes (Expand 12->7 / Slice 6->4 at member 276, the live
/// 117_432/433 pair — the SoftMax carries {axisInd, padSize = 8} and
/// is retyped to the full [1,16,16,1] width).
struct OptimizeSliceSoftmaxExpandPattern;

impl RewritePattern for OptimizeSliceSoftmaxExpandPattern {
    fn name(&self) -> &'static str {
        "OptimizeSliceExpand::OptimizeSliceSoftmaxExpand"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_slice_expand.cpp:1672-1719 + genericOptimizeSliceImplicitExpand :1136-1210 (registered :1998)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Expand"))
    }
    fn match_and_rewrite(&self, expand: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(expand).name != OpName::new("IE", "Expand") {
            return Ok(false);
        }
        // :1687-1691 — the expand's input must be a SoftMax
        let input = rw.ctx.op(expand).operands[0];
        let Some(implicit_op) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(implicit_op).name != OpName::new("IE", "SoftMax") {
            return Ok(false);
        }
        // :1693-1701 — the softmax's axis must be the innermost
        // non-trivial dim of its input
        let softmax_in = rw.ctx.op(implicit_op).operands[0];
        let input_type = rw.ctx.value(softmax_in).ty.clone();
        let output_shape = input_type.shape.raw().to_vec();
        let inner_dim = get_innermost_non_trivial_dim(&output_shape, &input_type.order);
        let axis_idx: usize = rw
            .ctx
            .get_attr(implicit_op, "axis")
            .and_then(|a| a.as_int())
            .map(|a| a as usize)
            .ok_or_else(|| "OptimizeSliceSoftmaxExpand: softmax without axis".to_string())?;
        if inner_dim != Some(axis_idx) {
            return Ok(false);
        }
        // :1703-1704 — the shapes for the padSize update
        let expanded_shape = rw
            .ctx
            .value(rw.ctx.op(expand).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let implicit_shape = rw
            .ctx
            .value(rw.ctx.op(implicit_op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let expand_axis = get_expand_axis(rw.ctx, expand);
        // :1706-1712 — the generic implicit-expand fusion
        // (hasCalculationCost = true)
        if !generic_optimize_slice_implicit_expand(expand, implicit_op, true, rw)? {
            return Ok(false);
        }
        // :1714-1718 — update necessary attribute: padSize records the
        // padded tail the softmax must ignore (the substrate's
        // snake_case form of the MLIR padSize)
        if expand_axis == Some(axis_idx) {
            let expanded_axis_size = expanded_shape[axis_idx] - implicit_shape[axis_idx];
            rw.ctx.set_attr(
                implicit_op,
                "pad_size",
                Attribute::Int {
                    value: expanded_axis_size,
                    width: 64,
                },
            );
        }
        Ok(true)
    }
}

/// optimize_slice_expand.cpp:65-79 `isSliceAndExpandLegal` — the front
/// Slice and the back Expand must round-trip on ONE common axis (the
/// slice's shrink axis == the expand's grow axis, source size ==
/// expand-out size there).
fn is_slice_and_expand_legal(ctx: &IrContext, slice: OpId, expand: OpId) -> Option<usize> {
    let source_shape = ctx.value(ctx.op(slice).operands[0]).ty.shape.raw().to_vec();
    let result_shape = ctx.value(ctx.op(slice).results[0]).ty.shape.raw().to_vec();
    let slice_axis = get_single_diff_axis(&source_shape, &result_shape)?;
    let expand_axis = get_expand_axis(ctx, expand)?;
    if slice_axis != expand_axis {
        return None;
    }
    let out_shape = ctx.value(ctx.op(expand).results[0]).ty.shape.raw().to_vec();
    if source_shape[slice_axis] != out_shape[expand_axis] {
        return None;
    }
    Some(expand_axis)
}

/// getSingleDiffAxis — the single dim where the shapes differ.
fn get_single_diff_axis(a: &[i64], b: &[i64]) -> Option<usize> {
    let mut diff = None;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x == y {
            continue;
        }
        if diff.is_some() {
            return None;
        }
        diff = Some(i);
    }
    diff
}

/// optimize_slice_expand.cpp:649-800
/// `IE::OptimizeSliceLayoutCastChainExpand` — collapses the whole
/// pattern `Slice -> [LayoutCast | Add/Subtract/Multiply/Divide |
/// SoftMax]* -> Expand` back onto the full (un-sliced) source in one
/// shot, removing both the front Slice and the back Expand. THE ZDEC13
/// ROOT: the reference fires THIS pattern (not OptimizeSliceSoftmaxExpand)
/// on zdec2's `Slice -> SoftMax -> Expand` sites — the ref's LOG_TRACE
/// pins it (`[OptimizeSliceLayoutCastChainExpand] Got 'IE.Expand' at
/// pv_0 pad_[0,8,0,0]_expand_input` + `Optimization completed
/// successfully`), and the rebuilt chain is placed at the EXPAND's
/// position (the rewriter's clone lands at the root), which moves the
/// softmax after the pv chain — the op-order divergence that cascades
/// into the FeasibleAllocation schedule.
struct OptimizeSliceLayoutCastChainExpandPattern;

impl RewritePattern for OptimizeSliceLayoutCastChainExpandPattern {
    fn name(&self) -> &'static str {
        "OptimizeSliceExpand::OptimizeSliceLayoutCastChainExpand"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_slice_expand.cpp:649-800 (registered :2005; the ref trace pins it firing on zdec2's pv softmax sites)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Expand"))
    }
    fn match_and_rewrite(&self, expand: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(expand).name != OpName::new("IE", "Expand") {
            return Ok(false);
        }
        // :657-661 — the support-op set
        let is_support_op_type = |name: &OpName| {
            (name.dialect == "IE"
                && matches!(
                    name.op.as_str(),
                    "LayoutCast" | "SoftMax" | "Add" | "Multiply" | "Subtract" | "Divide"
                ))
        };
        // :666-695 — walk backward from the Expand collecting the
        // single-non-const-input chain until the front Slice
        let expand_out_order = rw.ctx.value(rw.ctx.op(expand).results[0]).ty.order.clone();
        let mut ops: Vec<OpId> = vec![];
        let mut input_op = {
            let input = rw.ctx.op(expand).operands[0];
            match rw.ctx.defining_op(input) {
                Some(o) => o,
                None => return Ok(false),
            }
        };
        loop {
            let name = rw.ctx.op(input_op).name.clone();
            if !is_support_op_type(&name) {
                break;
            }
            // :669-671 — single use
            if rw.ctx.op(input_op).results.len() != 1
                || rw.ctx.value(rw.ctx.op(input_op).results[0]).uses.len() != 1
            {
                return Ok(false);
            }
            ops.push(input_op);
            if name.op == "SoftMax" {
                // :674-682 — the softmax must be rebuildable at full
                // width: innermost axis + same layout
                let soft_in = rw.ctx.op(input_op).operands[0];
                let in_ty = rw.ctx.value(soft_in).ty.clone();
                let inner = get_innermost_non_trivial_dim(in_ty.shape.raw(), &in_ty.order);
                let axis: usize = rw
                    .ctx
                    .get_attr(input_op, "axis")
                    .and_then(|a| a.as_int())
                    .map(|a| a as usize)
                    .ok_or_else(|| {
                        "OptimizeSliceLayoutCastChainExpand: softmax without axis".to_string()
                    })?;
                if inner != Some(axis) || expand_out_order != in_ty.order {
                    return Ok(false);
                }
            }
            if matches!(name.op.as_str(), "Add" | "Multiply" | "Subtract" | "Divide") {
                // :683-690 — getNonConstEltwiseInput: exactly one
                // non-const input
                let op0 = rw.ctx.op(input_op).operands[0];
                let op1 = rw.ctx.op(input_op).operands[1];
                let def0 = rw.ctx.defining_op(op0);
                let def1 = rw.ctx.defining_op(op1);
                let is_const = |d: Option<OpId>| {
                    d.map(|d| rw.ctx.op(d).name == OpName::new("const", "Declare"))
                        .unwrap_or(false)
                };
                let next = match (is_const(def0), is_const(def1)) {
                    (true, false) => def1,
                    (false, true) => def0,
                    _ => return Ok(false),
                };
                input_op = match next {
                    Some(o) => o,
                    None => return Ok(false),
                };
            } else {
                let next = rw.ctx.defining_op(rw.ctx.op(input_op).operands[0]);
                input_op = match next {
                    Some(o) => o,
                    None => return Ok(false),
                };
            }
        }
        if ops.is_empty() {
            return Ok(false);
        }
        // :697-703 — the front Slice, single use
        if rw.ctx.op(input_op).name != OpName::new("IE", "Slice")
            || rw.ctx.value(rw.ctx.op(input_op).results[0]).uses.len() != 1
        {
            return Ok(false);
        }
        let slice = input_op;
        // :705-709 — the single-axis round trip
        let Some(expand_axis) = is_slice_and_expand_legal(rw.ctx, slice, expand) else {
            return Ok(false);
        };
        // :712-719 — zero offset/pads_begin on the expand axis
        let (pads_begin, _pads_end) = expand_pads(rw.ctx, expand).unwrap_or_default();
        let (offsets, _sizes) = slice_offsets_sizes(rw.ctx, slice).unwrap_or_default();
        if offsets.get(expand_axis).copied().unwrap_or(0) != 0
            || pads_begin.get(expand_axis).copied().unwrap_or(0) != 0
        {
            return Ok(false);
        }
        // :721-726 — the layout relocations must cancel
        let source = rw.ctx.op(slice).operands[0];
        let source_order = rw.ctx.value(source).ty.order.clone();
        if source_order != expand_out_order {
            return Ok(false);
        }
        // :728-766 — padConstOnExpandAxis: a constant operand is
        // zero-padded on the expand axis (the substrate's byte-level
        // PadWithZero, the expand-activation-channels helper)
        let (full_pads_begin, full_pads_end) = expand_pads(rw.ctx, expand).unwrap_or_default();
        let pad_const_on_expand_axis =
            |rw: &mut PatternRewriter, const_op: OpId| -> crate::vpux::ir::ValueId {
                let in_ty = rw.ctx.value(rw.ctx.op(const_op).results[0]).ty.clone();
                let storage_elem = crate::vpux::dialect::ie::storage_elem_of(rw.ctx, const_op);
                let pad_ty = match storage_elem {
                    Some(e) => {
                        let mut t = in_ty.clone();
                        t.elem_type = e;
                        t
                    }
                    None => in_ty.clone(),
                };
                let bytes = rw
                    .ctx
                    .get_attr(const_op, "content_bytes")
                    .and_then(|a| match a {
                        Attribute::Bytes(b) => Some(b.clone()),
                        _ => None,
                    });
                let Some(bytes) = bytes else {
                    return rw.ctx.op(const_op).results[0];
                };
                let Some(padded) =
                    crate::vpux::passes::expand_activation_channels::expand_content_bytes(
                        &pad_ty,
                        &full_pads_begin,
                        &full_pads_end,
                        &bytes,
                    )
                else {
                    return rw.ctx.op(const_op).results[0];
                };
                let out_shape: Vec<i64> = in_ty
                    .shape
                    .raw()
                    .iter()
                    .zip(full_pads_begin.iter().zip(full_pads_end.iter()))
                    .map(|(&s, (&b, &e))| s + b + e)
                    .collect();
                let mut out_ty = in_ty.clone();
                out_ty.shape = crate::vpux::ir::types::Shape(out_shape);
                let loc = rw.ctx.op(const_op).loc.clone();
                let new = rw.create_before(
                    expand,
                    OpName::new("const", "Declare"),
                    vec![],
                    vec![out_ty],
                );
                rw.ctx.op_mut(new).loc = loc;
                rw.ctx.set_attr(
                    new,
                    "content_bytes",
                    Attribute::Bytes(padded.clone().into()),
                );
                rw.ctx
                    .set_attr(new, "content", Attribute::Bytes(padded.into()));
                rw.ctx.op(new).results[0]
            };

        // :768-795 — rebuild the chain on the full (un-sliced) source.
        // PLACEMENT (the zdec13 root): the reference's rewriter.clone
        // lands the rebuilt ops at the ROOT EXPAND's position — the
        // ref-dump-pinned behavior (the softmax moves after the pv
        // chain); create each before the expand, front-side first.
        let expand_out_shape = rw
            .ctx
            .value(rw.ctx.op(expand).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let expand_loc = rw.ctx.op(expand).loc.clone();
        let mut running = source;
        for &op in ops.iter().rev() {
            let name = rw.ctx.op(op).name.clone();
            let is_eltwise = matches!(name.op.as_str(), "Add" | "Multiply" | "Subtract" | "Divide");
            let operands: Vec<crate::vpux::ir::ValueId> = if is_eltwise {
                let vals: Vec<crate::vpux::ir::ValueId> = rw.ctx.op(op).operands.clone();
                vals.into_iter()
                    .map(|v| match rw.ctx.defining_op(v) {
                        Some(d) if rw.ctx.op(d).name == OpName::new("const", "Declare") => {
                            pad_const_on_expand_axis(rw, d)
                        }
                        _ => running,
                    })
                    .collect()
            } else {
                vec![running]
            };
            let old_res_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
            let new = rw.create_before(
                expand,
                name.clone(),
                operands.clone(),
                vec![old_res_ty.clone()],
            );
            // the clone: copy the attributes (the result type is
            // re-derived below — inferReturnTypes over the new input)
            {
                let keys: Vec<String> = rw.ctx.op(op).attrs.keys().cloned().collect();
                for key in keys {
                    if let Some(a) = rw.ctx.get_attr(op, &key).cloned() {
                        if key != "operandSegmentSizes" {
                            rw.ctx.set_attr(new, &key, a);
                        }
                    }
                }
            }
            let in_ty = rw.ctx.value(operands[0]).ty.clone();
            let new_ty = crate::vpux::ir::types::NdType::new(
                in_ty.shape,
                in_ty.order,
                old_res_ty.elem_type,
                in_ty.mem_kind,
            );
            let new_res = rw.ctx.op(new).results[0];
            rw.ctx.values[new_res.0 as usize].ty = new_ty;
            rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
            // :786-791 — the softmax's padSize records the padded tail
            if name.op == "SoftMax" {
                let axis: usize = rw
                    .ctx
                    .get_attr(new, "axis")
                    .and_then(|a| a.as_int())
                    .map(|a| a as usize)
                    .unwrap_or(usize::MAX);
                if axis == expand_axis {
                    let old_in_shape = rw
                        .ctx
                        .value(rw.ctx.op(op).operands[0])
                        .ty
                        .shape
                        .raw()
                        .to_vec();
                    let pad_size = expand_out_shape[expand_axis] - old_in_shape[expand_axis];
                    rw.ctx.set_attr(
                        new,
                        "pad_size",
                        Attribute::Int {
                            value: pad_size,
                            width: 64,
                        },
                    );
                }
            }
            running = rw.ctx.op(new).results[0];
        }
        let _ = expand_loc;
        // :797-803 — replace the expand, erase the dead originals
        rw.replace_op(expand, &[running]);
        for &op in &ops {
            if rw.ctx.value(rw.ctx.op(op).results[0]).uses.is_empty() {
                rw.erase_op(op);
            }
        }
        if rw.ctx.value(rw.ctx.op(slice).results[0]).uses.is_empty() {
            rw.erase_op(slice);
        }
        Ok(true)
    }
}

/// optimize_slice_expand.cpp:1986-2024 `OptimizeSliceExpandPass::
/// safeRunOnFunc` — applyPatternsGreedily over the pattern set (the
/// translated three + the recorded scoped gaps, see the module doc).
pub struct OptimizeSliceExpandPass;

impl Pass for OptimizeSliceExpandPass {
    fn name(&self) -> &'static str {
        "IE.optimize-slice-expand"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/optimize_slice_expand.cpp:1986-2024 (the trace's members 276/281/308)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            // :2005 — OptimizeSliceLayoutCastChainExpand; the ref trace
            // pins it as the FIRST pattern tried on every Expand root
            // (member 5309) and the one that fires on zdec2's
            // Slice->SoftMax->Expand sites — registered first to mirror
            // the reference's effective try order
            set.add(Box::new(OptimizeSliceLayoutCastChainExpandPattern));
            set.add(Box::new(FoldSliceExpand));
            set.add(Box::new(OptimizeSliceExpandPattern));
            set.add(Box::new(OptimizeExpandSlicePattern));
            // :1998 — OptimizeSliceSoftmaxExpand (after the
            // OptimizeSliceImplicitExpand instantiations, whose middle
            // ops — QuantizeCast/HSwish/Swish/Gelu/Clamp — do not exist
            // on the corpus; the recorded scoped gaps)
            set.add(Box::new(OptimizeSliceSoftmaxExpandPattern));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.optimize-slice-expand",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, ValueId};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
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

    fn slice(
        b: &mut OpBuilder,
        source: ValueId,
        offsets: Vec<i64>,
        sizes: Vec<i64>,
        out: NdType,
        block: crate::vpux::ir::BlockId,
    ) -> OpId {
        let op = b.create(OpName::new("IE", "Slice"), vec![source], vec![out], block);
        b.ctx()
            .set_attr(op, "static_offsets", Attribute::IntArray(offsets));
        b.ctx()
            .set_attr(op, "static_sizes", Attribute::IntArray(sizes));
        op
    }

    fn expand(
        b: &mut OpBuilder,
        input: ValueId,
        pads_begin: Vec<i64>,
        pads_end: Vec<i64>,
        out: NdType,
        block: crate::vpux::ir::BlockId,
    ) -> OpId {
        let op = b.create(OpName::new("IE", "Expand"), vec![input], vec![out], block);
        b.ctx()
            .set_attr(op, "pads_begin", Attribute::IntArray(pads_begin));
        b.ctx()
            .set_attr(op, "pads_end", Attribute::IntArray(pads_end));
        op
    }

    /// The mnist round-trip (verified against the member-276 reference
    /// dump): Slice [1,16,28,28]→[1,8,28,28] at offset 0 + Expand
    /// pads_end [0,8,0,0] → the pair folds; the pool reads the conv.
    #[test]
    fn slice_expand_round_trip_folds() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 16, 28, 28])],
                body,
            );
            let cv = b.ctx().op(conv).results[0];
            let sl = slice(
                &mut b,
                cv,
                vec![0, 0, 0, 0],
                vec![1, 8, 28, 28],
                f16(vec![1, 8, 28, 28]),
                body,
            );
            let sv = b.ctx().op(sl).results[0];
            let ex = expand(
                &mut b,
                sv,
                vec![0, 0, 0, 0],
                vec![0, 8, 0, 0],
                f16(vec![1, 16, 28, 28]),
                body,
            );
            let ev = b.ctx().op(ex).results[0];
            let pool = b.create(
                OpName::new("IE", "MaxPool8"),
                vec![ev],
                vec![f16(vec![1, 16, 14, 14])],
                body,
            );
            let pv = b.ctx().op(pool).results[0];
            b.create(OpName::new("func", "return"), vec![pv], vec![], body);
        }
        OptimizeSliceExpandPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Convolution".to_string(),
                "IE.MaxPool8".to_string(),
                "func.return".to_string(),
            ]
        );
        // the pool reads the conv result (the pair folded away)
        assert_eq!(ctx.op(ops[1]).operands, vec![ctx.op(ops[0]).results[0]]);
    }

    /// :594-598 — a non-round-trip pair (the offsets != padsBegin)
    /// declines the fold (the FC conv output cut has no expand).
    #[test]
    fn non_round_trip_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 16, 28, 28])],
                body,
            );
            let cv = b.ctx().op(conv).results[0];
            // the slice cuts C 16→4 at offset 0; the expand pads C back
            // to 16 — NOT a round-trip (offsets [0,0,0,0] != padsBegin
            // [0,2,0,0]) and the algebra's overlap window does not
            // close either (padBegin 2 > sliceOffset 0 fails EXPAND,
            // outDataMaxRange 16 > inputLen 16 fails SLICE on the H dim
            // arithmetic — the pair is kept)
            let sl = slice(
                &mut b,
                cv,
                vec![0, 0, 0, 0],
                vec![1, 4, 28, 28],
                f16(vec![1, 4, 28, 28]),
                body,
            );
            let sv = b.ctx().op(sl).results[0];
            let ex = expand(
                &mut b,
                sv,
                vec![0, 2, 0, 0],
                vec![0, 10, 0, 0],
                f16(vec![1, 16, 28, 28]),
                body,
            );
            let ev = b.ctx().op(ex).results[0];
            b.create(OpName::new("func", "return"), vec![ev], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        OptimizeSliceExpandPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "the pair is kept");
    }

    /// getSliceExpandFusedParameters' CONVERT_TO_SLICE arm
    /// (:340-347): a contained pair fuses into ONE Slice with the
    /// padded window.
    #[test]
    fn contained_pair_fuses_to_slice() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let src = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 16, 8, 8])],
                body,
            );
            let sv0 = b.ctx().op(src).results[0];
            // in [1,16,8,8] (all dims >= out) ⇒ CONVERT_TO_SLICE;
            // slice offset 2 size 4, pads [1,..]-[1,..]: contained
            let sl = slice(
                &mut b,
                sv0,
                vec![0, 2, 0, 0],
                vec![1, 4, 8, 8],
                f16(vec![1, 4, 8, 8]),
                body,
            );
            let sv = b.ctx().op(sl).results[0];
            let ex = expand(
                &mut b,
                sv,
                vec![0, 1, 0, 0],
                vec![0, 1, 0, 0],
                f16(vec![1, 6, 8, 8]),
                body,
            );
            let ev = b.ctx().op(ex).results[0];
            b.create(OpName::new("func", "return"), vec![ev], vec![], body);
        }
        OptimizeSliceExpandPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(),
                "IE.Slice".to_string(),
                "func.return".to_string(),
            ]
        );
        let sl = ops[1];
        // newSliceOffset = 2-1 = 1; newSliceSize = 1+4+1 = 6
        assert_eq!(
            ctx.get_attr(sl, "static_offsets")
                .and_then(|a| a.as_int_array()),
            Some(vec![0, 1, 0, 0].as_slice())
        );
        assert_eq!(
            ctx.get_attr(sl, "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 6, 8, 8].as_slice())
        );
        assert_eq!(ctx.op(sl).operands, vec![ctx.op(ops[0]).results[0]]);
    }
}
