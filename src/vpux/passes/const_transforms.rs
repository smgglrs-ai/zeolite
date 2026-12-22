//! The ContentAttr transform-chain compose engine — the 1:1 model of
//! the reference's default LazyFolding optimization stack
//! (const/attributes/content.cpp:684-710 `addTransformation` +
//! const/utils/transformations.cpp) over the substrate's textual
//! `lit_transforms` chain model.
//!
//! The reference composes const transforms by APPENDING and then
//! running the optimization list at the insertion position until
//! fixpoint — `getDefaultOptimizations`
//! (const/constant_transformations_control.cpp:33-52):
//! {fuseConsecutiveTransformations, foldTransformation,
//! moveSubViewBefore, moveReshapeBefore,
//! moveTransformationIntoFuse}. Modeled here:
//!  - fuseConsecutiveTransformations (:553-625): the SubView+SubView
//!    offset merge and the Reshape+Reshape collapse (the second
//!    wins). The Add/Rescale/Clamp/Cast/Reorder/MemPermute fuses ride
//!    kinds the substrate's textual chain carries as `Other` — they
//!    decline (cited per arm).
//!  - moveSubViewBefore (:717-854): the SubView swapping LEFT past a
//!    Reshape (prepareReshapeSwap :117-137 — the subview translated
//!    into the reshape's input space through `sliceInputShape`
//!    :48-77), past an AffineReshape (prepareAffineReshapeSwap
//!    :185-207 — Const::swapAffineReshapeAndSubView, the
//!    canonicalizer's `swap_ar_subview::swap` twin), and past a
//!    PadWithZero (preparePadWithZeroSwap :363-409 + the redundant
//!    SubView/Pad cleanup :805-837). The plain-swap kinds (Add,
//!    Dequantize, Reorder, Clamp, splat Rescale, CastElemType,
//!    ConvertElemType, Transpose, MemPermute, ChangeShape,
//!    RelocateWeightsTable) and moveSubViewIntoConcat ride `Other` /
//!    Concat chains this engine never composes — they decline.
//!  - moveReshapeBefore (:880-932): only plain swaps over Other kinds
//!    — declines.
//!  - foldTransformation (:668-690) only fires for Reorder/MemPermute/
//!    Transpose identity forms — never for the kinds modeled here.
//!    moveTransformationIntoFuse (fuse_weights_transform.cpp) applies
//!    to the weights-separation pipelines — not modeled.
//!
//! Every transform the engine does not recognize parses as
//! `Other(text)` and round-trips VERBATIM; any optimization that needs
//! its semantics declines, so a composed chain is either exactly the
//! reference's optimization or the plain append — never a silent
//! miscomposition.

use crate::vpux::ir::{Attribute, IrContext, OpId};

/// One parsed ContentAttr transform (`#const.<Kind><args>`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Transform {
    /// #const.SubView<[offsets], [shape]>
    SubView { offset: Vec<i64>, shape: Vec<i64> },
    /// #const.Reshape<[shape]>
    Reshape(Vec<i64>),
    /// #const.AffineReshape<[[mapping]], [shape]>
    AffineReshape {
        mapping: Vec<Vec<i64>>,
        shape: Vec<i64>,
    },
    /// #const.PadWithZero<[padBefore], [padAfter]>
    PadWithZero {
        pad_before: Vec<i64>,
        pad_after: Vec<i64>,
    },
    /// Any other transform, carried verbatim.
    Other(String),
}

/// Parse one `#const.<Kind><args>` spelling.
pub(crate) fn parse_transform(text: &str) -> Transform {
    let t = text.trim();
    if let Some(rest) = t
        .strip_prefix("#const.SubView<")
        .and_then(|r| r.strip_suffix('>'))
    {
        if let Some((off, shape)) = split_two_lists(rest) {
            return Transform::SubView { offset: off, shape };
        }
    }
    if let Some(rest) = t
        .strip_prefix("#const.Reshape<")
        .and_then(|r| r.strip_suffix('>'))
    {
        if let Some(shape) = parse_int_list(rest) {
            return Transform::Reshape(shape);
        }
    }
    if let Some(rest) = t
        .strip_prefix("#const.AffineReshape<")
        .and_then(|r| r.strip_suffix('>'))
    {
        // <[[g0], [g1], ...], [shape]>
        if let Some((mapping_text, shape_text)) = rest.split_once("], [") {
            if let (Some(mapping), Some(shape)) = (
                parse_mapping(&format!("{mapping_text}]")),
                parse_int_list(shape_text),
            ) {
                return Transform::AffineReshape { mapping, shape };
            }
        }
    }
    if let Some(rest) = t
        .strip_prefix("#const.PadWithZero<")
        .and_then(|r| r.strip_suffix('>'))
    {
        if let Some((before, after)) = split_two_lists(rest) {
            return Transform::PadWithZero {
                pad_before: before,
                pad_after: after,
            };
        }
    }
    Transform::Other(t.to_string())
}

/// Print one transform back in the reference's spelling.
pub(crate) fn print_transform(t: &Transform) -> String {
    let fmt = |v: &[i64]| int_list_text(v);
    match t {
        Transform::SubView { offset, shape } => {
            format!("#const.SubView<{}, {}>", fmt(offset), fmt(shape))
        }
        Transform::Reshape(shape) => format!("#const.Reshape<{}>", fmt(shape)),
        Transform::AffineReshape { mapping, shape } => {
            let m = mapping
                .iter()
                .map(|g| int_list_text(g))
                .collect::<Vec<_>>()
                .join(", ");
            format!("#const.AffineReshape<[{m}], {}>", fmt(shape))
        }
        Transform::PadWithZero {
            pad_before,
            pad_after,
        } => format!(
            "#const.PadWithZero<{}, {}>",
            fmt(pad_before),
            fmt(pad_after)
        ),
        Transform::Other(text) => text.clone(),
    }
}

fn int_list_text(vals: &[i64]) -> String {
    format!(
        "[{}]",
        vals.iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Parse a transform chain body (`#const.A<..>, #const.B<..>`) — the
/// bracketed list form the `lit_transforms` attr carries.
pub(crate) fn parse_chain(text: &str) -> Vec<Transform> {
    let t = text.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .unwrap_or(t);
    split_top_level(inner)
        .into_iter()
        .map(|p| parse_transform(p))
        .collect()
}

/// Print a chain back to the bracketed list form.
pub(crate) fn print_chain(chain: &[Transform]) -> String {
    format!(
        "[{}]",
        chain
            .iter()
            .map(print_transform)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Split a transform chain body at top-level commas.
fn split_top_level(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, c) in text.char_indices() {
        match c {
            '<' | '[' | '(' => depth += 1,
            '>' | ']' | ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&text[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if !text[start..].trim().is_empty() {
        out.push(&text[start..]);
    }
    out
}

/// `<[a, b], [c, d]>`-style two-list args.
fn split_two_lists(text: &str) -> Option<(Vec<i64>, Vec<i64>)> {
    let (a, b) = text.split_once("], [")?;
    Some((
        parse_int_list(a.trim_start_matches('['))?,
        parse_int_list(b)?,
    ))
}

/// `[[0], [0, 1], [2]]` -> the dim mapping groups.
fn parse_mapping(text: &str) -> Option<Vec<Vec<i64>>> {
    let inner = text.trim().strip_prefix('[')?.strip_suffix(']')?;
    let mut out = Vec::new();
    for g in split_top_level(inner) {
        let g = g.trim().strip_prefix('[')?.strip_suffix(']')?;
        out.push(
            g.split(',')
                .filter_map(|e| e.trim().parse::<i64>().ok())
                .collect(),
        );
    }
    Some(out)
}

fn parse_int_list(text: &str) -> Option<Vec<i64>> {
    let t = text.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    for e in t.split(',') {
        let e = e.trim();
        if e.is_empty() {
            continue;
        }
        out.push(e.parse::<i64>().ok()?);
    }
    Some(out)
}

/// The output shape of a chain applied to a base shape — the
/// shape-carrying walk (inferFinalType over the parsed kinds; an
/// `Other` transform's semantics are unknown, so the walk declines).
pub(crate) fn infer_output_shape(base_shape: &[i64], chain: &[Transform]) -> Option<Vec<i64>> {
    let mut shape = base_shape.to_vec();
    for t in chain {
        match t {
            Transform::SubView { shape: s, .. } => shape = s.clone(),
            Transform::Reshape(s) | Transform::AffineReshape { shape: s, .. } => shape = s.clone(),
            Transform::PadWithZero {
                pad_before,
                pad_after,
            } => {
                if shape.len() != pad_before.len() || shape.len() != pad_after.len() {
                    return None;
                }
                for d in 0..shape.len() {
                    shape[d] += pad_before[d] + pad_after[d];
                }
            }
            Transform::Other(_) => return None,
        }
    }
    Some(shape)
}

/// `sliceInputShape` (const/utils/transformations.cpp:48-77): the
/// SubView's (offset, shape) in the RESHAPE'S OUTPUT space translated
/// to its INPUT space. Walks output dims from the minor end, matching
/// each sliced output dim to the input dim covering the same lower-dim
/// volume.
fn slice_input_shape(
    reshape_input: &[i64],
    reshape_output: &[i64],
    sub_offset: &[i64],
    sub_shape: &[i64],
) -> Option<(Vec<i64>, Vec<i64>)> {
    let mut new_offset = vec![0i64; reshape_input.len()];
    let mut new_shape = reshape_input.to_vec();
    let mut input_lower_dims_size = 1i64;
    let mut output_lower_dims_size = 1i64;
    let mut input_dim = reshape_input.len() as i64 - 1;
    for output_dim in (0..reshape_output.len() as i64).rev() {
        let od = output_dim as usize;
        let is_dim_sliced = sub_offset[od] > 0 || sub_shape[od] < reshape_output[od];
        if !is_dim_sliced {
            output_lower_dims_size *= reshape_output[od];
            continue;
        }
        while input_dim >= 0 {
            if reshape_input[input_dim as usize] == reshape_output[od]
                && input_lower_dims_size == output_lower_dims_size
            {
                break;
            }
            input_lower_dims_size *= reshape_input[input_dim as usize];
            input_dim -= 1;
        }
        if input_dim < 0
            || reshape_input[input_dim as usize] != reshape_output[od]
            || input_lower_dims_size != output_lower_dims_size
        {
            return None;
        }
        new_offset[input_dim as usize] = sub_offset[od];
        new_shape[input_dim as usize] = sub_shape[od];
        output_lower_dims_size *= reshape_output[od];
    }
    Some((new_offset, new_shape))
}

/// `preparePadWithZeroSwap` (transformations.cpp:363-409): the SubView
/// translated into the pad's input space, and the pad re-based on the
/// subview's data region.
fn prepare_pad_with_zero_swap(
    input_shape: &[i64],
    sub_offset: &[i64],
    sub_shape: &[i64],
    pad_before: &[i64],
    pad_after: &[i64],
) -> Option<(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>)> {
    let mut new_offset = vec![0i64; sub_offset.len()];
    let mut new_shape = sub_shape.to_vec();
    let mut new_pad_before = pad_before.to_vec();
    let mut new_pad_after = pad_after.to_vec();
    for idx in 0..sub_shape.len() {
        let subview_upper_bound = sub_offset[idx] + sub_shape[idx];
        let subview_lower_bound = sub_offset[idx];
        let padded_shape = pad_before[idx] + input_shape[idx] + pad_after[idx];
        // check if subview is only to the zero-padded region, fail in that case
        if subview_lower_bound >= pad_before[idx] + input_shape[idx]
            || subview_upper_bound <= pad_before[idx]
        {
            return None;
        }
        new_pad_after[idx] = pad_after[idx];
        new_pad_before[idx] = pad_before[idx];
        if subview_lower_bound < pad_before[idx] {
            new_pad_before[idx] -= sub_offset[idx];
            new_offset[idx] = 0;
        } else {
            new_offset[idx] = sub_offset[idx] - pad_before[idx];
            new_pad_before[idx] = 0;
        }
        if subview_upper_bound > pad_before[idx] + input_shape[idx] {
            new_pad_after[idx] -= padded_shape - subview_upper_bound;
        } else {
            new_pad_after[idx] = 0;
        }
        new_shape[idx] = sub_shape[idx] - new_pad_before[idx] - new_pad_after[idx];
    }
    Some((new_offset, new_shape, new_pad_before, new_pad_after))
}

/// `fuseConsecutiveTransformations` (:553-625) — the modeled arms:
/// SubView+SubView (the offset merge) and Reshape+Reshape (the second
/// wins). Returns the new position of the fused transform on success.
fn fuse_consecutive(chain: &mut Vec<Transform>, pos: usize) -> Option<usize> {
    if pos == 0 || pos >= chain.len() {
        return None;
    }
    let fired = match (&chain[pos - 1], &chain[pos]) {
        (
            Transform::SubView {
                offset: first_offset,
                ..
            },
            Transform::SubView {
                offset: ref second_offset,
                shape: ref second_shape,
            },
        ) => {
            let mut new_offset = second_offset.clone();
            for (i, o) in new_offset.iter_mut().enumerate() {
                *o += first_offset[i];
            }
            chain[pos - 1] = Transform::SubView {
                offset: new_offset,
                shape: second_shape.clone(),
            };
            true
        }
        (Transform::Reshape(_), Transform::Reshape(ref curr)) => {
            let curr = curr.clone();
            chain[pos - 1] = Transform::Reshape(curr);
            true
        }
        // The Add/Rescale/Clamp/Cast/Reorder/MemPermute fuses ride
        // Other-carried kinds — declined (the arms never fire on the
        // chains this engine composes).
        _ => false,
    };
    if fired {
        chain.remove(pos);
        Some(pos - 1)
    } else {
        None
    }
}

/// `moveSubViewBefore` (:717-854) — the SubView swapping left past the
/// prepared kinds. Returns the SubView's new position on success.
fn move_subview_before(
    chain: &mut Vec<Transform>,
    pos: usize,
    base_shape: &[i64],
) -> Option<usize> {
    if pos == 0 || pos >= chain.len() {
        return None;
    }
    let Transform::SubView { offset, shape } = chain[pos].clone() else {
        return None;
    };
    let prev_input_shape = infer_output_shape(base_shape, &chain[..pos - 1])?;
    // the prev transform is cloned out before the mutations (the
    // prepare steps write BOTH slots)
    let prev = chain[pos - 1].clone();
    let fired = match &prev {
        // prepareReshapeSwap :117-137 — the subview translated into
        // the reshape's input space; the reshape re-shaped to the
        // subview's (old) output shape; then the swap.
        Transform::Reshape(reshape_out) => {
            let (new_offset, new_shape) =
                slice_input_shape(&prev_input_shape, reshape_out, &offset, &shape)?;
            chain[pos - 1] = Transform::SubView {
                offset: new_offset,
                shape: new_shape,
            };
            chain[pos] = Transform::Reshape(shape.clone());
            true
        }
        // prepareAffineReshapeSwap :185-207 — Const::
        // swapAffineReshapeAndSubView (affine_reshape.cpp:576-625),
        // the canonicalizer's swap_ar_subview::swap twin.
        Transform::AffineReshape {
            mapping,
            shape: ar_out,
        } => {
            let (new_offset, new_shape) =
                crate::vpux::passes::canonicalizer::swap_ar_subview::swap(
                    &prev_input_shape,
                    ar_out,
                    mapping,
                    &offset,
                    &shape,
                )?;
            chain[pos - 1] = Transform::SubView {
                offset: new_offset,
                shape: new_shape,
            };
            chain[pos] = Transform::AffineReshape {
                mapping: mapping.clone(),
                shape: shape.clone(),
            };
            true
        }
        // preparePadWithZeroSwap :363-409 + the redundant-transform
        // cleanup :805-837
        Transform::PadWithZero {
            pad_before,
            pad_after,
        } => {
            let (new_offset, new_shape, new_pad_before, new_pad_after) =
                prepare_pad_with_zero_swap(
                    &prev_input_shape,
                    &offset,
                    &shape,
                    pad_before,
                    pad_after,
                )?;
            // the swap: SubView(new params) takes the pad's slot, the
            // re-based pad takes the subview's
            chain[pos - 1] = Transform::SubView {
                offset: new_offset.clone(),
                shape: new_shape.clone(),
            };
            chain[pos] = Transform::PadWithZero {
                pad_before: new_pad_before,
                pad_after: new_pad_after,
            };
            // When SubView is swapped with PadWithZero it is possible
            // that PadWithZero has all pad dimensions set to 0 and
            // SubView is covering entire input constant — the
            // redundant transformations are removed from the list.
            let mut sub_view_folded = false;
            let sub_view_out = infer_output_shape(&prev_input_shape, &chain[pos - 1..=pos - 1])?;
            if sub_view_out == prev_input_shape {
                chain.remove(pos - 1);
                sub_view_folded = true;
            }
            // the pad's input type is prev_input_shape in both arms
            // (the C++ only retypes it inside the folded branch, where
            // the equality makes the two identical)
            let pad_pos = if sub_view_folded { pos - 1 } else { pos };
            let pad_out = infer_output_shape(&prev_input_shape, &chain[pad_pos..=pad_pos])?;
            if pad_out == prev_input_shape {
                chain.remove(pad_pos);
            }
            if sub_view_folded {
                // the reference returns end() — every later optimizer
                // declines at that position
                return Some(chain.len());
            }
            // `{padWithZeroPos - 1, true}` — the SubView's slot, one
            // left of the pad
            return Some(pos - 1);
        }
        // The plain-swap kinds (Add/Dequantize/Reorder/Clamp/splat
        // Rescale/CastElemType/ConvertElemType/Transpose/MemPermute/
        // ChangeShapeAndElemType/RelocateWeightsTable,
        // transformations.cpp:728-735) and moveSubViewIntoConcat ride
        // Other-carried kinds — declined.
        Transform::Other(_) | Transform::SubView { .. } => false,
    };
    if fired {
        Some(pos - 1)
    } else {
        None
    }
}

/// `moveReshapeBefore` (:880-932) — only plain swaps over Other kinds
/// (Add/Rescale/CastElemType/ConvertElemType/Dequantize/Clamp);
/// declined (none of the composed chains carry them before a
/// Reshape).
fn move_reshape_before(
    _chain: &mut Vec<Transform>,
    _pos: usize,
    _base_shape: &[i64],
) -> Option<usize> {
    None
}

/// `addTransformation` (content.cpp:684-710): append (every modeled
/// kind's position requirement is NONE — the default interface
/// implementation; only Sparsify/GetSparsityMap/SwizzleConstant
/// override it) and run the optimization list at the insertion
/// position until fixpoint.
pub(crate) fn compose(
    base_shape: &[i64],
    mut chain: Vec<Transform>,
    added: Transform,
) -> Vec<Transform> {
    chain.push(added);
    let mut pos = chain.len() - 1;
    loop {
        if let Some(p) = fuse_consecutive(&mut chain, pos) {
            pos = p;
            continue;
        }
        // foldTransformation only fires for the Reorder/MemPermute/
        // Transpose identity forms — never for the modeled kinds.
        if let Some(p) = move_subview_before(&mut chain, pos, base_shape) {
            pos = p;
            continue;
        }
        if let Some(p) = move_reshape_before(&mut chain, pos, base_shape) {
            pos = p;
            continue;
        }
        break;
    }
    chain
}

/// The const's base shape: the `lit_base_type` window the print shows.
pub(crate) fn base_shape_of(ctx: &IrContext, base: OpId) -> Option<Vec<i64>> {
    let base_ty_text = match ctx.get_attr(base, "lit_base_type") {
        Some(Attribute::Opaque(s)) => s.clone(),
        _ => crate::vpux::lit::mlir::print_type(&ctx.value(ctx.op(base).results[0]).ty),
    };
    crate::vpux::lit::mlir::parse_type(&base_ty_text)
        .ok()
        .map(|t| t.shape.raw().to_vec())
}

/// Stamp the COMPOSED ContentAttr print metadata on a const clone of
/// `base` carrying `chain`, and return the clone's post-transform
/// shape (the result type the caller stamps).
///
/// Mirrors the substrate's parsed-const convention: `content_bytes`
/// stays the BASE window, the transforms stay symbolic in
/// `lit_transforms` (every lit consumer reads the print form; the
/// corpus carries no chain-bearing const into this path — the blob
/// gates' value-neutrality record).
pub(crate) fn stamp_chain(
    ctx: &mut IrContext,
    new: OpId,
    base: OpId,
    chain: &[Transform],
) -> Option<Vec<i64>> {
    let base_shape = base_shape_of(ctx, base)?;
    let out_shape = infer_output_shape(&base_shape, chain)?;
    // the print window rides lit_base_bytes (the pre-transform
    // window) — carried from the base's own metadata or its content
    let base_window = match ctx.get_attr(base, "lit_base_bytes") {
        Some(w) => Some(w.clone()),
        _ => ctx.get_attr(base, "content_bytes").cloned(),
    };
    if let Some(w) = base_window {
        ctx.set_attr(new, "lit_base_bytes", w);
    }
    let base_ty = ctx
        .get_attr(base, "lit_base_type")
        .cloned()
        .unwrap_or_else(|| {
            Attribute::Opaque(crate::vpux::lit::mlir::print_type(
                &ctx.value(ctx.op(base).results[0]).ty,
            ))
        });
    ctx.set_attr(new, "lit_base_type", base_ty);
    ctx.set_attr(new, "lit_transforms", Attribute::Opaque(print_chain(chain)));
    Some(out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(offset: &[i64], shape: &[i64]) -> Transform {
        Transform::SubView {
            offset: offset.to_vec(),
            shape: shape.to_vec(),
        }
    }

    /// The AsymmetricalWeights composition (:308-354 + the
    /// moveSubViewBefore Reshape swap): the appended 4D SubView swaps
    /// back through the trailing Reshape (translated to the 3D
    /// intermediate space) and DECLINES at the base Reshape — the
    /// reference's own [R, SubView, R, Pad] chain.
    #[test]
    fn subview_swaps_once_through_reshape_chain() {
        let base_shape = vec![2, 4, 8, 3];
        let chain = parse_chain("[#const.Reshape<[8, 8, 3]>, #const.Reshape<[8, 8, 1, 3]>]");
        let chain = compose(&base_shape, chain, sv(&[0, 0, 0, 0], &[4, 8, 1, 3]));
        assert_eq!(
            print_transform(&chain[1]),
            "#const.SubView<[0, 0, 0], [4, 8, 3]>",
            "the subview translated into the 3D space"
        );
        assert_eq!(
            print_transform(&chain[2]),
            "#const.Reshape<[4, 8, 1, 3]>",
            "the reshape re-shaped to the subview's output shape"
        );
        let chain = compose(
            &base_shape,
            chain,
            Transform::PadWithZero {
                pad_before: vec![0, 0, 0, 0],
                pad_after: vec![0, 8, 0, 0],
            },
        );
        assert_eq!(
            print_transform(&chain[3]),
            "#const.PadWithZero<[0, 0, 0, 0], [0, 8, 0, 0]>",
            "the pad stays last"
        );
        assert_eq!(
            infer_output_shape(&base_shape, &chain),
            Some(vec![4, 16, 1, 3])
        );
    }

    /// The OutChannelEqualGroupPerAxis composition: the AR producer's
    /// reshape composed ahead of the subview, then swapped — the
    /// subview's OC slice lands on the input dim that produces it
    /// ([1, 0, 0, 0] in the reshaped frame -> [0, 1, 0, 0] before it).
    #[test]
    fn subview_swap_translates_offset_across_dims() {
        let base_shape = vec![1, 2, 5, 1];
        let chain = Vec::new();
        let chain = compose(&base_shape, chain, Transform::Reshape(vec![2, 1, 5, 1]));
        let chain = compose(&base_shape, chain, sv(&[1, 0, 0, 0], &[1, 1, 5, 1]));
        assert_eq!(
            print_chain(&chain),
            "[#const.SubView<[0, 1, 0, 0], [1, 1, 5, 1]>, #const.Reshape<[1, 1, 5, 1]>]"
        );
    }

    /// fuseConsecutiveTransformations: two adjacent SubViews merge
    /// their offsets; two adjacent Reshapes collapse to the second.
    #[test]
    fn consecutive_transforms_fuse() {
        let base_shape = vec![8, 8];
        let chain = parse_chain("[#const.SubView<[2, 0], [4, 8]>]");
        let chain = compose(&base_shape, chain, sv(&[1, 1], &[2, 4]));
        assert_eq!(print_chain(&chain), "[#const.SubView<[3, 1], [2, 4]>]");
        let chain = parse_chain("[#const.Reshape<[8, 8]>]");
        let chain = compose(&base_shape, chain, Transform::Reshape(vec![16, 4]));
        assert_eq!(print_chain(&chain), "[#const.Reshape<[16, 4]>]");
    }

    /// The PadWithZero swap (:805-837): a subview over the pad's data
    /// region is re-based; an all-zero pad + full subview collapses.
    #[test]
    fn pad_with_zero_swap_and_cleanup() {
        // a subview strictly inside the data region: the pads fold
        // away entirely
        let base_shape = vec![4, 8];
        let chain = parse_chain("[#const.PadWithZero<[1, 2], [1, 2]>]");
        let chain = compose(&base_shape, chain, sv(&[2, 4], &[2, 2]));
        assert_eq!(
            print_chain(&chain),
            "[#const.SubView<[1, 2], [2, 2]>]",
            "the redundant pad removed, the subview re-based"
        );
    }
}
