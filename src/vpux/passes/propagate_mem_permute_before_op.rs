//! PropagateMemPermuteBeforeOpPass 1:1
//! (dialect/IE/transforms/rewriters/propagate_mem_permute_before_op.cpp,
//! 1734 l — the trace's member 265, the round-5 head item).
//!
//! THE PQ-ELIMINATION ROUTE (the round-4 STAGE-FAILED owner): the pass's
//! `PropagatePermuteQuantize` pattern catches the 2 zdec2 qk chains
//!
//!   IE.MemPermute {mem_perm (3,0,2,1)}   (rope_q -> 64x1x2x8)
//!   IE.AffineReshape [[0,1],[2],[2],[2,3]] [1,64,16,1]
//!   IE.PermuteQuantize {dstElemType f16, dst_order (0,2,3,1), pads 0}
//!
//! and — because the AR's input is the MemPermute — rewrites them through
//! `replaceWithNewSubGraph` (:130-196) into
//!
//!   IE.MemPermute {mem_perm (0,2,1,3)}   (rope_q -> 1x2x8x64, the
//!          FUSED old-MP o PC(id) o MP_new — the composed form the
//!          MemPermuteOp canonicalization patterns then collapse)
//!   IE.AffineReshape [[0],[1],[1],[2,3]] [1,16,1,64]
//!   IE.PermuteCast {dst_order (0,2,3,1), mem_perm identity}
//!
//! — the PermuteQuantizes are GONE before ConvertIEToVPUNCE (the live
//! pair docs/data/zdec2-PropagateMemPermuteBeforeOp-{BEFORE,AFTER}.ir:
//! PC 31 -> 33, PQ 2 -> 0, only the 2 qk chains touched — every other
//! class identical). That dissolves the PermuteQuantizeToNCEPermute
//! STAGE-FAILED: the reference reaches the conversion with PQ 0.
//!
//! The pass (safeRunOnFunc :1658-1686) is ONE
//! `applyPatternsGreedily` over its pattern set — the two translated
//! rewriters below + `IE::ReshapeOp::getCanonicalizationPatterns` +
//! `IE::MemPermuteOp::getCanonicalizationPatterns` (:1680-1681, the
//! fusion that composes old-MP o PC(id) o MP_new into the single exit
//! MemPermute — the round-4 canonicalizer patterns, registered here as
//! the reference registers them).
//!
//! THE RECORDED SCOPED GAPS (the registered rewriters whose forms do
//! not exist on the corpus at this position — the member-265 live dump
//! pair shows ONLY the 2 qk chains rewritten): the whole
//! `MoveThroughOpBase` family — MoveMemPermuteThroughOp<MVN/Gelu/Sqrt/
//! QuantizeCast/Concat/Slice/StridedSlice/Multiply> and
//! MovePermuteQuantizeThroughOp<Multiply> (:621-1171, the Op -> MP swap
//! with the Concat/Slice stride-DMA benefit gates :642-841 and the
//! Multiply VAU gate :843-878), PropagatePermuteThroughConcatSlice
//! (:1208-1433), MoveThroughShapeCast (:1454-1538),
//! MoveMemPermuteThroughReshape (:1554-1641) and
//! MoveMemPermuteThroughUpsampling (:949-1089) — no MP on the corpus at
//! member 265 has one of these ops as its single user (the 2 qk MPs
//! feed AffineReshapes handled by PropagatePermuteQuantize; the 2 pv
//! tail MPs feed AffineReshapes that PropagatePermuteQuantize declines
//! — non-integrated split axes — and that OptimizeMemPermute declines
//! the same way; the 2 pv filter MPs feed Concats whose inputs are not
//! all-MemPermute). MNIST-12: no MemPermute at all at this position.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::canonicalizer::{
    infer_affine_reshape_output_layout, is_trivial_permute, FuseMemPermuteAndPermuteQuantize,
    FuseMemPermutes, FusePermCastAndMemPerm, MemPermuteConvertToPermuteCast,
};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::propagate_mem_permute_through_softmax::{
    create_mem_permute, mem_permute_dst_order, mem_permute_mem_perm,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The recorded scoped gaps (see the module doc — the corpus evidence).
pub const PROPAGATE_MEM_PERMUTE_BEFORE_OP_GAPS: &[&str] = &[
    "MoveMemPermuteThroughOp<MVN/Gelu/Sqrt/QuantizeCast/Concat/Slice/StridedSlice/Multiply> + MovePermuteQuantizeThroughOp<Multiply> (propagate_mem_permute_before_op.cpp:621-1171 — no corpus MP has these single users at member 265)",
    "PropagatePermuteThroughConcatSlice (:1208-1433 — no Concat-of-Slices->Permute forms)",
    "MoveMemPermuteThroughReshape (:1554-1641 — no Reshape->MP forms)",
    "MoveMemPermuteThroughUpsampling (:949-1089 — no Upsampling ops)",
    "PropagatePermuteQuantize's movePermuteQuantize arm (:341-393 — the non-MemPermute AR->PQ lift; both corpus PQs take the memPermute arm)",
];

// ---------------------------------------------------------------------------
// The dim-mapping algebra (:39-112)
// ---------------------------------------------------------------------------

/// :39-52 `deduceInAxis` — the input axes of `dim_mapping` whose mapped
/// group contains `out_axis`.
fn deduce_in_axis(dim_mapping: &[Vec<i64>], out_axis: i64) -> Vec<i64> {
    let mut in_axis = Vec::new();
    for (in_idx, mapped) in dim_mapping.iter().enumerate() {
        if mapped.contains(&out_axis) {
            in_axis.push(in_idx as i64);
        }
    }
    in_axis
}

/// :54-68 `isSplitOutAxis` — some input axis with a SPLIT mapping
/// (group size > 1) covers `out_axis`.
fn is_split_out_axis(dim_mapping: &[Vec<i64>], out_axis: i64) -> bool {
    dim_mapping
        .iter()
        .any(|m| m.len() > 1 && m.contains(&out_axis))
}

/// :70-112 `calculateNewPermutation` — the mem-space permutation that,
/// applied BEFORE the AffineReshape, reproduces the original
/// reshape-then-permute: for each original perm entry, map the output
/// axis back through the AR's dim mapping to its input axes (dropping
/// entries that only cover a unit split dim), then read the saved input
/// axes back as memory positions.
fn calculate_new_permutation(
    dim_mapping: &[Vec<i64>],
    orig_perm_vec: &[i64],
    ar_in_order: &DimsOrder,
    ar_out_order: &DimsOrder,
    in_mem_shape: &[i64],
    out_mem_shape: &[i64],
) -> Result<DimsOrder, String> {
    let mut in_axes_vec: Vec<i64> = Vec::new();
    // the input LOGICAL shape (memory order read through the input order)
    let in_shape: Vec<i64> = (0..in_mem_shape.len())
        .map(|i| {
            let d = ar_in_order
                .to_dim(crate::vpux::ir::types::MemDim(i as i64))
                .unwrap();
            in_mem_shape[ar_in_order.to_mem_dim(d).unwrap().0 as usize]
        })
        .collect();
    for &orig in orig_perm_vec {
        // Step 1.1: the original permutation axis is a memory position —
        // the output dim it names under the AR output order
        let out_idx = ar_out_order
            .to_dim(crate::vpux::ir::types::MemDim(orig))
            .unwrap()
            .0;
        // Step 1.2: the input axes covering that output axis
        let in_idx = deduce_in_axis(dim_mapping, out_idx);
        if in_idx.is_empty() {
            return Err(format!(
                "calculateNewPermutation: unexpected dimMapping {dim_mapping:?} / out dim {out_idx}"
            ));
        }
        // Step 1.3: drop the dim when the split-axis entry covers a unit
        // output dim but a non-unit input dim
        if is_split_out_axis(dim_mapping, out_idx)
            && out_mem_shape[orig as usize] == 1
            && in_shape[in_idx[0] as usize] != 1
        {
            continue;
        }
        for idx in in_idx {
            if !in_axes_vec.contains(&idx) {
                in_axes_vec.push(idx);
            }
        }
    }
    // Step 2: the saved input logical axes back as memory positions
    let new_perm_vec: Vec<Dim> = in_axes_vec
        .iter()
        .map(|&idx| ar_in_order.to_mem_dim(Dim(idx)).unwrap())
        .map(|m| Dim(m.0))
        .collect();
    if new_perm_vec.len() != ar_in_order.num_dims() {
        return Err(format!(
            "calculateNewPermutation: new permutation {new_perm_vec:?} does not cover {} dims",
            ar_in_order.num_dims()
        ));
    }
    DimsOrder::from_permutation(&new_perm_vec)
}

/// utils/permute_utils.cpp:42-64 `areReshapedAxesPermutedIntegratedly` —
/// every split dim-mapping group whose output axes are more than one
/// non-trivial memory dim must appear as a contiguous run in the perm.
fn are_reshaped_axes_permuted_integratedly(
    dim_mapping: &[Vec<i64>],
    perm_axis: &[i64],
    perm_in_order: &DimsOrder,
    mem_shape: &[i64],
) -> bool {
    for mapped in dim_mapping {
        if mapped.len() <= 1 {
            continue;
        }
        let split_axes: Vec<i64> = mapped
            .iter()
            .map(|&out_dim| perm_in_order.to_mem_dim(Dim(out_dim)).unwrap().0)
            .collect();
        let non_trivial = split_axes
            .iter()
            .filter(|&&m| mem_shape[m as usize] > 1)
            .count();
        if non_trivial > 1 && !contains_subslice(perm_axis, &split_axes) {
            return false;
        }
    }
    true
}

fn contains_subslice(hay: &[i64], needle: &[i64]) -> bool {
    if needle.is_empty() || hay.len() < needle.len() {
        return false;
    }
    hay.windows(needle.len()).any(|w| w == needle)
}

// ---------------------------------------------------------------------------
// :114-196 replaceWithNewSubGraph
// ---------------------------------------------------------------------------

/// :130-196 `replaceWithNewSubGraph` —
///
/// ```text
///      PermuteCastOp(id)            (over the AR's input)
///            |
///      MemPermuteOp(newPerm)
///            |
///      AffineReshapeOp (reassoc to the permute op's output memshape)
///            |
///      PermuteCastOp(dstOrder)
/// ```
///
/// replaces AR -> permute. The input PermuteCast is created
/// identity/identity; the MemPermuteOp canonicalization patterns in the
/// same pattern set then compose it (and a preceding MemPermute) away.
fn replace_with_new_sub_graph(
    rw: &mut PatternRewriter,
    ar_out: ValueId,
    permute_out: ValueId,
    new_perm: &DimsOrder,
) -> Result<bool, String> {
    let ar_op = rw
        .ctx
        .defining_op(ar_out)
        .ok_or("replaceWithNewSubGraph: the AR output has no defining op")?;
    if rw.ctx.op(ar_op).name != OpName::new("IE", "AffineReshape") {
        return Err("replaceWithNewSubGraph: not an AffineReshape".into());
    }
    let permute_op = rw
        .ctx
        .defining_op(permute_out)
        .ok_or("replaceWithNewSubGraph: the permute output has no defining op")?;
    let permute_name = rw.ctx.op(permute_op).name.clone();
    if !matches!(permute_name.op.as_str(), "MemPermute" | "PermuteQuantize") {
        return Err("replaceWithNewSubGraph: not a MemPermute/PermuteQuantize".into());
    }
    let ar_input = rw.ctx.op(ar_op).operands[0];
    let rank = rw.ctx.value(ar_input).ty.shape.rank();

    // Cast to canonical order for convenience (:143-145)
    let identity = DimsOrder::from_num_dims(rank);
    let input_cast = {
        let ty = rw.ctx.value(ar_input).ty.clone();
        let o = rw.create_before(ar_op, ie::PERMUTE_CAST(), vec![ar_input], vec![ty]);
        rw.ctx.set_attr(
            o,
            "dst_order",
            Attribute::Opaque(ie::order_attr_str(&identity)),
        );
        rw.ctx.set_attr(
            o,
            "mem_perm",
            Attribute::Opaque(ie::order_attr_str(&identity)),
        );
        rw.ctx.op(o).results[0]
    };

    // The new permute over the cast (:151-153)
    let new_permute = create_mem_permute(
        rw,
        ar_op,
        &format!(
            "{}.memperm_{}",
            rw.ctx.op(permute_op).loc.clone().unwrap_or_default(),
            new_perm.code()
        ),
        input_cast,
        &identity,
        new_perm,
    );

    // Reshape to the permute op's output MEM shape (:155-172) — the
    // reassociation map from the new permute's output mem shape
    let new_permute_out = rw.ctx.op(new_permute).results[0];
    let out_mem: Vec<i64> = rw.ctx.value(permute_out).ty.mem_shape().to_vec();
    let new_out_mem: Vec<i64> = rw.ctx.value(new_permute_out).ty.mem_shape().to_vec();
    let Some(reassoc) =
        crate::vpux::passes::canonicalizer::create_reassociation_map(&new_out_mem, &out_mem)
    else {
        // :161-168 — getReassociationMap failure unwinds the subgraph
        return Ok(false);
    };
    let output_reshape = {
        // the AR's result: the permute op's output MEM shape as the
        // shape_value (:156-158 `outputShape = outputType.getMemShape()`)
        // with the layout Const::inferAffineReshapeOutputLayout infers
        // (inferReturnTypes, ELEM_TYPE-only on the reference)
        let out_order = crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
            &rw.ctx.value(new_permute_out).ty.order.to_permutation(),
            &reassoc,
        )
        .unwrap_or_else(|| DimsOrder::from_num_dims(out_mem.len()));
        let out_ty = NdType::new(
            crate::vpux::ir::types::Shape(out_mem.clone()),
            out_order,
            rw.ctx.value(permute_out).ty.elem_type,
            rw.ctx.value(permute_out).ty.mem_kind,
        );
        let o = rw.create_before(
            ar_op,
            OpName::new("IE", "AffineReshape"),
            vec![new_permute_out],
            vec![out_ty],
        );
        rw.ctx.set_attr(
            o,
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
            .set_attr(o, "shape_value", Attribute::IntArray(out_mem.clone()));
        rw.ctx.op(o).results[0]
    };

    // Set the destination order (:175-189) — the permute op's dst_order
    let dst_order = mem_permute_dst_order(rw.ctx, permute_op)
        .ok_or("replaceWithNewSubGraph: the permute op has no dst_order")?;
    let new_permute_cast = {
        let out_ty = rw.ctx.value(permute_out).ty.clone();
        let o = rw.create_before(
            ar_op,
            ie::PERMUTE_CAST(),
            vec![output_reshape],
            vec![out_ty],
        );
        rw.ctx.set_attr(
            o,
            "dst_order",
            Attribute::Opaque(ie::order_attr_str(&dst_order)),
        );
        let identity = DimsOrder::from_num_dims(out_mem.len());
        rw.ctx.set_attr(
            o,
            "mem_perm",
            Attribute::Opaque(ie::order_attr_str(&identity)),
        );
        o
    };
    let res = rw.ctx.op(new_permute_cast).results[0];
    rw.replace_op(permute_op, &[res]);
    rw.erase_op(ar_op);
    Ok(true)
}

// ---------------------------------------------------------------------------
// OptimizeMemPermute (:202-307)
// ---------------------------------------------------------------------------

/// :216-244 — move a MemPermute whose input is a single-use
/// AffineReshape to BEFORE the reshape (the new subgraph), when the
/// permutation does not break the reshape's split axes.
pub struct OptimizeMemPermute;

impl RewritePattern for OptimizeMemPermute {
    fn name(&self) -> &'static str {
        "OptimizeMemPermute"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/propagate_mem_permute_before_op.cpp:202-307"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(ar).name != OpName::new("IE", "AffineReshape")
            || rw.ctx.value(rw.ctx.op(ar).results[0]).uses.len() != 1
        {
            return Ok(false);
        }
        // :255-262 — both sides of the AR must be rank 4
        let ar_input = rw.ctx.op(ar).operands[0];
        let in_ty = rw.ctx.value(ar_input).ty.clone();
        let out_ty = rw.ctx.value(input).ty.clone();
        if in_ty.shape.rank() != 4 || out_ty.shape.rank() != 4 {
            return Ok(false);
        }
        let mut dim_mapping = parse_dim_mapping(rw.ctx.get_attr(ar, "dim_mapping"));
        let mem_perm = mem_permute_mem_perm(rw.ctx, op).ok_or("OptimizeMemPermute: no mem_perm")?;
        let orig_perm_vec: Vec<i64> = (0..mem_perm.num_dims())
            .map(|i| mem_perm.dim_at(i).unwrap().0)
            .collect();
        let in_mem_shape: Vec<i64> = in_ty.mem_shape().to_vec();
        let out_mem_shape: Vec<i64> = out_ty.mem_shape().to_vec();
        // :275-289 — the integrated-split gate, with the extended
        // reassociation fallback
        if !are_reshaped_axes_permuted_integratedly(
            &dim_mapping,
            &orig_perm_vec,
            &out_ty.order,
            &out_mem_shape,
        ) {
            let Some(extend) = crate::vpux::passes::canonicalizer::create_reassociation_map(
                in_ty.shape.raw(),
                out_ty.shape.raw(),
            ) else {
                return Ok(false);
            };
            if !are_reshaped_axes_permuted_integratedly(
                &extend,
                &orig_perm_vec,
                &out_ty.order,
                &out_mem_shape,
            ) {
                return Ok(false);
            }
            dim_mapping = extend;
        }
        let new_perm = calculate_new_permutation(
            &dim_mapping,
            &orig_perm_vec,
            &in_ty.order,
            &out_ty.order,
            &in_mem_shape,
            &out_mem_shape,
        )?;
        let ar_out = rw.ctx.op(ar).results[0];
        let mp_out = rw.ctx.op(op).results[0];
        replace_with_new_sub_graph(rw, ar_out, mp_out, &new_perm)
    }
}

// ---------------------------------------------------------------------------
// PropagatePermuteQuantize (:325-473)
// ---------------------------------------------------------------------------

/// :312-322 — the MemPermute -> AffineReshape -> PermuteQuantize lift
/// that ELIMINATES the PermuteQuantize (the round-5 PQ route): when the
/// AR's input is a single-use MemPermute, the whole chain becomes
/// PC(id) -> MP(newPerm) -> AR -> PC and the canonicalizer composes the
/// two permutes into one.
pub struct PropagatePermuteQuantize;

impl RewritePattern for PropagatePermuteQuantize {
    fn name(&self) -> &'static str {
        "PropagatePermuteQuantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/propagate_mem_permute_before_op.cpp:325-473"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "PermuteQuantize"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "PermuteQuantize") {
            return Ok(false);
        }
        // :399-405 — pure permutation only (in == out elem type)
        let pq_in_elem = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.elem_type;
        let pq_out_elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        if pq_in_elem != pq_out_elem {
            return Ok(false);
        }
        // :407-419 — no pads
        for key in ["pads_begin", "pads_end"] {
            if let Some(Attribute::IntArray(v)) = rw.ctx.get_attr(op, key) {
                if v.iter().any(|&p| p > 0) {
                    return Ok(false);
                }
            }
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(ar) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(ar).name != OpName::new("IE", "AffineReshape")
            || rw.ctx.value(rw.ctx.op(ar).results[0]).uses.len() != 1
        {
            return Ok(false);
        }
        // :426-434 — rank 4 both sides
        let ar_input = rw.ctx.op(ar).operands[0];
        let in_ty = rw.ctx.value(ar_input).ty.clone();
        let out_ty = rw.ctx.value(input).ty.clone();
        if in_ty.shape.rank() != 4 || out_ty.shape.rank() != 4 {
            return Ok(false);
        }
        let dim_mapping = parse_dim_mapping(rw.ctx.get_attr(ar, "dim_mapping"));
        let mem_perm =
            mem_permute_mem_perm(rw.ctx, op).ok_or("PropagatePermuteQuantize: no mem_perm")?;
        let orig_perm_vec: Vec<i64> = (0..mem_perm.num_dims())
            .map(|i| mem_perm.dim_at(i).unwrap().0)
            .collect();
        let in_mem_shape: Vec<i64> = in_ty.mem_shape().to_vec();
        let out_mem_shape: Vec<i64> = out_ty.mem_shape().to_vec();
        // :446-448 — the split axes must stay integrated (no extension
        // fallback on this arm)
        if !are_reshaped_axes_permuted_integratedly(
            &dim_mapping,
            &orig_perm_vec,
            &out_ty.order,
            &out_mem_shape,
        ) {
            return Ok(false);
        }
        let new_perm = calculate_new_permutation(
            &dim_mapping,
            &orig_perm_vec,
            &in_ty.order,
            &out_ty.order,
            &in_mem_shape,
            &out_mem_shape,
        )?;
        // :455-459 — the MemPermute arm: the AR's input is a single-use
        // MemPermute -> the fused subgraph (both corpus PQs take this)
        let ar_in_def = rw.ctx.defining_op(ar_input);
        if let Some(mp) = ar_in_def {
            if rw.ctx.op(mp).name == OpName::new("IE", "MemPermute")
                && rw.ctx.value(rw.ctx.op(mp).results[0]).uses.len() == 1
            {
                let ar_out = rw.ctx.op(ar).results[0];
                let pq_out = rw.ctx.op(op).results[0];
                return replace_with_new_sub_graph(rw, ar_out, pq_out, &new_perm);
            }
        }
        // :461-472 — the non-MemPermute arm (movePermuteQuantize,
        // :341-393): corpus-unfired (both PQs carry the MemPermute) —
        // the recorded scoped gap, declined loudly rather than
        // half-translated
        Ok(false)
    }
}

/// The "[[0, 1], [2], [2], [2, 3]]" dim_mapping attr (StrArray of
/// comma-joined groups — the substrate print form).
fn parse_dim_mapping(a: Option<&Attribute>) -> Vec<Vec<i64>> {
    let Some(Attribute::StrArray(groups)) = a else {
        return Vec::new();
    };
    groups
        .iter()
        .map(|g| g.split(',').filter_map(|p| p.trim().parse().ok()).collect())
        .collect()
}

// ---------------------------------------------------------------------------
// MoveThroughShapeCast (:1454-1538)
// ---------------------------------------------------------------------------

/// :1454-1538 `MoveThroughShapeCast` — a single-use ShapeCast whose only
/// user is a MemPermute becomes
///
/// ```text
///      PermuteCast(id)          (over the ShapeCast's input)
///            |
///      MemPermute(newPerm)      (dst_order identity)
///            |
///      ShapeCast                (to the ORIGINAL MemPermute's output
///            |                   mem shape)
///      PermuteCast(dstOrder)    (the MemPermute's dst_order, identity
///                               mem_perm; createOrFold)
/// ```
///
/// The reassociation/integration algebra runs on the MEM shapes
/// (`getReassociationMap(origReshapeInMemShape, origReshapeOutMemShape)`,
/// `areReshapedAxesPermutedIntegratedly(..., DimsOrder::NCHW, ...)`) and
/// `calculateNewPermutation` is called with NCHW/NCHW — the reference's
/// comment: ShapeCast's reshaped axes must be continuous in memory
/// shape, so the dim mapping is deduced there. GQA16: this pattern is
/// the SDPA-output as_fc window's owner — the pv filter chain
/// [PC transpose_in -> ShapeCast shapecast_in -> MemPermute reorder_in_1]
/// (the reference's ScaledDotProductAttention_562_39/37/35 at the
/// member-265 rung, refdump 20025) takes it, and the in-pass MemPermute
/// canonicalization set then composes the products down to
/// [MemPermute(scatter) -> PermuteCast] (the refdump 20388 exit form).
/// NOTE: the reference's setDebugName says "MoveThroughSlice" — an
/// upstream copy/paste; the class is MoveThroughShapeCast.
pub struct MoveThroughShapeCast;

impl RewritePattern for MoveThroughShapeCast {
    fn name(&self) -> &'static str {
        "MoveThroughShapeCast"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/propagate_mem_permute_before_op.cpp:1454-1538"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ShapeCast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ShapeCast") {
            return Ok(false);
        }
        // :1469-1471 — hasOneUse
        let sc_out = rw.ctx.op(op).results[0];
        let uses = rw.ctx.value(sc_out).uses.clone();
        if uses.len() != 1 {
            return Ok(false);
        }
        // :1473-1477 — the single user is a MemPermute
        let mp = uses[0].op;
        if rw.ctx.op(mp).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let sc_in = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(sc_in).ty.clone();
        let out_ty = rw.ctx.value(sc_out).ty.clone();
        // :1490-1496 — rank 4 on both sides of the ShapeCast
        if in_ty.shape.rank() != 4 || out_ty.shape.rank() != 4 {
            return Ok(false);
        }
        let mem_perm =
            mem_permute_mem_perm(rw.ctx, mp).ok_or("MoveThroughShapeCast: no mem_perm")?;
        let orig_perm_vec: Vec<i64> = (0..mem_perm.num_dims())
            .map(|i| mem_perm.dim_at(i).unwrap().0)
            .collect();
        let in_mem_shape: Vec<i64> = in_ty.mem_shape().to_vec();
        let out_mem_shape: Vec<i64> = out_ty.mem_shape().to_vec();
        // :1498-1510 — the mem-shape reassociation map
        let Some(mem_dim_mapping) = crate::vpux::passes::canonicalizer::create_reassociation_map(
            &in_mem_shape,
            &out_mem_shape,
        ) else {
            return Ok(false);
        };
        // :1511-1515 — the integrated-split gate (NCHW: mem shapes)
        let nchw = DimsOrder::NCHW;
        if !are_reshaped_axes_permuted_integratedly(
            &mem_dim_mapping,
            &orig_perm_vec,
            &nchw,
            &out_mem_shape,
        ) {
            return Ok(false);
        }
        // :1518-1521 — the identity input cast
        let identity = DimsOrder::from_num_dims(in_ty.shape.rank());
        let input_cast = {
            let o = rw.create_before(op, ie::PERMUTE_CAST(), vec![sc_in], vec![in_ty.clone()]);
            rw.ctx.set_attr(
                o,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&identity)),
            );
            rw.ctx.set_attr(
                o,
                "mem_perm",
                Attribute::Opaque(ie::order_attr_str(&identity)),
            );
            rw.ctx.op(o).results[0]
        };
        // :1523-1526 — the new MemPermute (dst identity, mem_perm newPerm)
        let new_perm = calculate_new_permutation(
            &mem_dim_mapping,
            &orig_perm_vec,
            &nchw,
            &nchw,
            &in_mem_shape,
            &out_mem_shape,
        )?;
        let new_mem_permute = create_mem_permute(
            rw,
            op,
            &ie::take_op_loc(rw.ctx, op, "mempermute"),
            input_cast,
            &identity,
            &new_perm,
        );
        // :1528-1531 — the ShapeCast to the ORIGINAL MemPermute's output
        // mem shape
        let mp_out_mem: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(mp).results[0])
            .ty
            .mem_shape()
            .to_vec();
        let new_shape_cast = {
            let sc_in_ty = rw
                .ctx
                .value(rw.ctx.op(new_mem_permute).results[0])
                .ty
                .clone();
            let out_ty = NdType::new(
                crate::vpux::ir::types::Shape(mp_out_mem.clone()),
                sc_in_ty.order,
                sc_in_ty.elem_type,
                sc_in_ty.mem_kind,
            );
            let o = rw.create_before(
                op,
                OpName::new("IE", "ShapeCast"),
                vec![rw.ctx.op(new_mem_permute).results[0]],
                vec![out_ty],
            );
            rw.ctx.set_attr(o, "shape", Attribute::IntArray(mp_out_mem));
            rw.ctx.op(o).results[0]
        };
        // :1533-1537 — the trailing PermuteCast (the MemPermute's
        // dst_order, identity mem_perm; createOrFold)
        let dst_order = mem_permute_dst_order(rw.ctx, mp)
            .ok_or("MoveThroughShapeCast: the MemPermute has no dst_order")?;
        let new_permute_cast = ie::create_permute_cast(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &rw.ctx.op(op).loc.clone().unwrap_or_default(),
            new_shape_cast,
            dst_order,
            DimsOrder::from_num_dims(out_ty.shape.rank()),
        )?;
        let res = rw.ctx.op(new_permute_cast).results[0];
        // rewriter.replaceOp(memPermuteOp, newPermuteCast) — the original
        // ShapeCast goes dead (zero uses) and is erased by the greedy
        // driver's DCE
        rw.replace_op(mp, &[res]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass (:1647-1686)
// ---------------------------------------------------------------------------

pub struct PropagateMemPermuteBeforeOpPass;

impl Pass for PropagateMemPermuteBeforeOpPass {
    fn name(&self) -> &'static str {
        "IE.propagate-mem-permute-before-op"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/propagate_mem_permute_before_op.cpp:1647-1686"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // safeRunOnFunc :1662-1685 — the pattern set is the two
            // rewriters + the Reshape/MemPermute canonicalization
            // patterns (:1680-1681), applied greedily to fixpoint
            let mut set = PatternSet::new();
            set.add(Box::new(OptimizeMemPermute));
            set.add(Box::new(PropagatePermuteQuantize));
            // ZDEC2 RECONCILE / GQA16: MoveThroughShapeCast (:1454-1538)
            // + ConvertShapeCastToPermuteCast (mem_permute.cpp:362-401,
            // part of IE::MemPermuteOp::getCanonicalizationPatterns
            // :711) translated — the gqa pv filter chain fires BOTH
            // (the SDPA-output as_fc window owner); zdec2/mnist carry no
            // ShapeCast->MemPermute form at this position (the gap
            // audit re-verified: their member-265 forms are unchanged)
            set.add(Box::new(MoveThroughShapeCast));
            set.add(Box::new(
                crate::vpux::passes::canonicalizer::ConvertShapeCastToPermuteCast,
            ));
            // IE.ReshapeOp::getCanonicalizationPatterns + IE.MemPermuteOp
            // ::getCanonicalizationPatterns (mem_permute.cpp:706-712) —
            // the round-4 canonicalizer patterns, registered here as the
            // reference registers them into THIS pass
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn ty(shape: Vec<i64>, order_code: &str) -> NdType {
        let order = crate::vpux::passes::propagate_mem_permute_through_softmax::parse_order_attr(
            &Attribute::Opaque(order_code.into()),
        )
        .unwrap();
        f16(shape, order)
    }

    /// The zdec2 qk_0 chain, verbatim from
    /// docs/data/zdec2-PropagateMemPermuteBeforeOp-BEFORE.ir:34-36 —
    /// MP(3,0,2,1) -> AR [[0,1],[2],[2],[2,3]] [1,64,16,1] -> PQ
    /// (0,2,3,1) must become the AFTER form :34-36: MP(0,2,1,3) ->
    /// AR [[0],[1],[1],[2,3]] [1,16,1,64] -> PC(dst (0,2,3,1), id).
    #[test]
    fn propagate_permute_quantize_eliminates_the_qk_pq() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, ty(vec![1, 8, 2, 64], "NCHW"));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mp = b.create(
                OpName::new("IE", "MemPermute"),
                vec![arg],
                vec![ty(vec![64, 1, 2, 8], "NCHW")],
                body,
            );
            b.ctx()
                .set_attr(mp, "dst_order", Attribute::Opaque("NCHW".into()));
            b.ctx()
                .set_attr(mp, "mem_perm", Attribute::Opaque("[3, 0, 2, 1]".into()));
            b.ctx().op_mut(mp).loc = Some("qk_0_9".into());
            let mpv = b.ctx().op(mp).results[0];
            let ar = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![mpv],
                vec![ty(vec![1, 64, 16, 1], "NCHW")],
                body,
            );
            b.ctx().set_attr(
                ar,
                "dim_mapping",
                Attribute::StrArray(vec!["0,1".into(), "2".into(), "2".into(), "2,3".into()]),
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 64, 16, 1]));
            let arv = b.ctx().op(ar).results[0];
            let pq = b.create(
                OpName::new("IE", "PermuteQuantize"),
                vec![arv],
                vec![ty(vec![1, 64, 16, 1], "NHWC")],
                body,
            );
            b.ctx()
                .set_attr(pq, "dst_order", Attribute::Opaque("[0, 2, 3, 1]".into()));
            b.ctx()
                .set_attr(pq, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
            b.ctx()
                .set_attr(pq, "dstElemType", Attribute::Opaque("f16".into()));
            b.ctx()
                .set_attr(pq, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(pq, "pads_end", Attribute::IntArray(vec![0, 0, 0, 0]));
            let pqv = b.ctx().op(pq).results[0];
            b.create(OpName::new("func", "return"), vec![pqv], vec![], body);
        }
        PropagateMemPermuteBeforeOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the PQ is GONE; the exit form is MP -> AR -> PC (the input
        // PermuteCast of replaceWithNewSubGraph folds into the fused
        // MemPermute via the canonicalizer patterns in the same pass)
        assert_eq!(
            names,
            vec![
                "IE.MemPermute",
                "IE.AffineReshape",
                "IE.PermuteCast",
                "func.return"
            ],
            "the qk chain must take the AFTER form"
        );
        let mp = ops[0];
        // the fused mem_perm: old-MP (3,0,2,1) o MP_new (1,2,3,0) = (0,2,1,3)
        let mem_perm =
            crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_mem_perm(
                &ctx, mp,
            )
            .unwrap();
        let perm: Vec<i64> = (0..4).map(|i| mem_perm.dim_at(i).unwrap().0).collect();
        assert_eq!(perm, vec![0, 2, 1, 3]);
        // the MP reads the ORIGINAL rope input
        assert_eq!(ctx.op(mp).operands, vec![arg]);
        // the output shape 1x2x8x64
        assert_eq!(
            ctx.value(ctx.op(mp).results[0]).ty.shape.raw(),
            &[1, 2, 8, 64]
        );
        // the AR: [[0],[1],[1],[2,3]] [1,16,1,64]
        let ar = ops[1];
        assert_eq!(
            ctx.get_attr(ar, "dim_mapping"),
            Some(&Attribute::StrArray(vec![
                "0".into(),
                "1".into(),
                "1".into(),
                "2,3".into()
            ]))
        );
        assert_eq!(
            ctx.get_attr(ar, "shape_value")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 16, 1, 64][..])
        );
        // the PC: dst_order (0,2,3,1), identity mem_perm
        let pc = ops[2];
        assert_eq!(
            crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_dst_order(
                &ctx, pc
            )
            .map(|o| (0..4).map(|i| o.dim_at(i).unwrap().0).collect::<Vec<_>>()),
            Some(vec![0, 2, 3, 1])
        );
    }

    /// The pv tail chain (AR -> MP with broken split axes) is DECLINED
    /// by both patterns — the dump shows it surviving member 265.
    #[test]
    fn broken_split_axes_are_declined() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, ty(vec![64, 8, 1, 1], "NCHW"));
        {
            let mut b = OpBuilder::new(&mut ctx);
            // AR [[0],[1],[2],[2,3]] (1,64,4,4) -> (1,64,16,1)
            let ar = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![arg],
                vec![ty(vec![1, 64, 16, 1], "NCHW")],
                body,
            );
            b.ctx().set_attr(
                ar,
                "dim_mapping",
                Attribute::StrArray(vec!["0".into(), "1".into(), "2".into(), "2,3".into()]),
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 64, 16, 1]));
            let arv = b.ctx().op(ar).results[0];
            let mp = b.create(
                OpName::new("IE", "MemPermute"),
                vec![arv],
                vec![ty(vec![16, 64, 1, 1], "NCHW")],
                body,
            );
            b.ctx()
                .set_attr(mp, "dst_order", Attribute::Opaque("NCHW".into()));
            // mem_perm (1,3,0,2) — the pv_0_24 form
            b.ctx()
                .set_attr(mp, "mem_perm", Attribute::Opaque("[1, 3, 0, 2]".into()));
            let mpv = b.ctx().op(mp).results[0];
            b.create(OpName::new("func", "return"), vec![mpv], vec![], body);
        }
        PropagateMemPermuteBeforeOpPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        // the AR -> MP itself is NOT lifted (the split axes are broken
        // by the perm) — the MP survives as the MemPermute the later
        // canonicalizer then turns into the pv_0_24 PermuteCast of the
        // executor-BEFORE dump (mem_perm (1,3,0,2) is trivial on
        // (1,64,16,1) after the unit dims drop)
        assert!(
            names.len() == 3
                && names[0] == "IE.AffineReshape"
                && matches!(names[1].as_str(), "IE.MemPermute" | "IE.PermuteCast"),
            "the AR->MP lift must not fire: {names:?}"
        );
        // the permute still reads the AR output (not the block arg)
        let mid = ctx.walk_block(body)[1];
        assert_eq!(
            ctx.op(mid).operands,
            vec![ctx.op(ctx.walk_block(body)[0]).results[0]]
        );
    }
}
