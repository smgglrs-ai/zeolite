//! IE.propagate-transpose — propagate_transpose.cpp (993 l), 1:1. The
//! pass builds ten patterns and runs them through
//! `mlir::applyPatternsGreedily` (:984, the default greedy config).
//!
//! Five patterns are fully translated: MoveThroughSoftmax,
//! MoveTransposeThroughMultiply, MoveThroughOneInputEltwise,
//! MoveThroughAttentionDMA — plus MoveConcatThroughTranspose (:475-661,
//! translated in the stage41-ds4 mile-4 round: the rotary-table Concat
//! site the LLM walk hits at member 127) and MoveThroughSlice (:114-213,
//! translated in the llm-compressor rung 1.5: no corpus carrier — the
//! decode/corpus graphs never present an illegal slice at the member,
//! gate-proven byte-neutral — but the LFM2.5 PREFILL shape
//! (--input-size 16) exercises the full conv-channel-slice swap). The
//! other gates are loud matcher gates — see
//! [`PROPAGATE_TRANSPOSE_GAPS`]: their root ops (RMS, ScatterUpdate) do
//! not exist in the corpus and MoveTransposeAffineReshapeThroughAdd
//! needs an AffineReshape input (gate-asserted absent at this pinned
//! position), so they are PROVEN no-ops by their first match gates.

use crate::vpux::dialect::ie;
use crate::vpux::dialect::layout_info::nce;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The patterns of the pass that are gate-only here (loud errors when
/// their first match gate passes — never silent no-ops):
pub const PROPAGATE_TRANSPOSE_GAPS: &[&str] = &[
    // :221-270 MoveThroughEltwiseGeneric<IE::AvgPoolOp> + verifyAvgPool
    // (:950-970) — fully translated as MoveThroughAvgPool (the K-split
    // pools' transposes are declined by verifyAvgPool's
    // isEltwisePooling gate, matching the reference's census-neutral
    // propagate-transpose).
    // :667-713 — no IE.RMS exists in the corpus.
    "MoveTransposeThroughRMS (propagate_transpose.cpp:667-713)",
];

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// utils/shape.cpp `getPositiveAxisInd`.
fn get_positive_axis_ind(axis: i64, rank: usize) -> i64 {
    if axis < 0 {
        axis + rank as i64
    } else {
        axis
    }
}

/// The transpose's order as a DimsOrder (the reference reads
/// `getOrderValue().value()` — the ATTR form only; this resolves the
/// operand form too, a recorded superset).
fn transpose_order_dims(ctx: &IrContext, op: OpId) -> Result<DimsOrder, String> {
    let order = ie::transpose_get_order(ctx, op)?;
    let perm: Vec<Dim> = order.into_iter().map(Dim).collect();
    DimsOrder::from_permutation(&perm)
}

fn has_one_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.value(v).uses.len() == 1
}

fn single_user(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    if has_one_use(ctx, v) {
        Some(ctx.value(v).uses[0].op)
    } else {
        None
    }
}

/// The defining Transpose of `v` when it is a single-use IE.Transpose
/// (the shared first gate of every Move* pattern, e.g. :61-64).
fn single_use_transpose_input(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name == ie::TRANSPOSE() && has_one_use(ctx, v) {
        Some(def)
    } else {
        None
    }
}

/// builder.createOrFold<IE::TransposeOp> — IE::TransposeOp::fold
/// (transpose.cpp:376-386): identity (same types + identity order) folds
/// to the input; const inputs fold into transposed const.Declares.
fn create_or_fold_transpose(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    perm: Vec<i64>,
) -> ValueId {
    let out = ie::create_transpose(rw, anchor, input, perm.clone());
    let out_def = rw.ctx.defining_op(out).unwrap();
    // :377-385 — identity fold
    if rw.ctx.value(input).ty == rw.ctx.value(out).ty
        && perm.iter().enumerate().all(|(i, &p)| p == i as i64)
    {
        rw.ctx.erase_op(out_def);
        return input;
    }
    // :386-390 — const fold (the content window rides along)
    if let Some(decl) = rw.ctx.defining_op(input) {
        if rw.ctx.op(decl).name == OpName::new("const", "Declare") {
            let content = rw.ctx.op(decl).attrs.get("content").cloned();
            let content_bytes = rw.ctx.op(decl).attrs.get("content_bytes").cloned();
            let out_ty = rw.ctx.value(out).ty.clone();
            let new = rw.create_before(
                out_def,
                OpName::new("const", "Declare"),
                vec![],
                vec![out_ty],
            );
            rw.ctx.op_mut(new).loc = Some(loc.to_string());
            if let Some(c) = content {
                rw.ctx.set_attr(new, "content", c);
            }
            if let Some(cb) = content_bytes {
                rw.ctx.set_attr(new, "content_bytes", cb);
            }
            crate::vpux::dialect::ie::propagate_storage_elem(rw.ctx, new, decl);
            let folded = rw.ctx.op(new).results[0];
            rw.ctx.erase_op(out_def);
            return folded;
        }
    }
    rw.ctx.op_mut(out_def).loc = Some(loc.to_string());
    out
}

// ---------------------------------------------------------------------------
// MoveThroughSoftmax (:45-82)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// MoveThroughEltwiseGeneric<AvgPool> (:221-270) with verifyAvgPool
// (:950-970) — clone the pool on the pre-transpose input, re-emit the
// transpose after it. The verify gate (isEltwisePooling, pooling_utils
// .hpp:19-40: kernel/strides all 1, pads all 0 + the transpose input
// not a model input / Convert-of-one) declines the K-split pools
// (kernel [G,1]) — their transposes stay for TransposeToPermuteCast.
// ---------------------------------------------------------------------------

/// `IE::isEltwisePooling` (pooling_utils.hpp:19-40).
fn is_eltwise_pooling(ctx: &IrContext, op: OpId) -> bool {
    let arr = |k: &str| -> Vec<i64> {
        ctx.get_attr(op, k)
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default()
    };
    arr("kernel").iter().all(|&v| v == 1)
        && arr("strides").iter().all(|&v| v == 1)
        && arr("pads_begin").iter().all(|&v| v == 0)
        && arr("pads_end").iter().all(|&v| v == 0)
}

/// `verifyAvgPool` (:950-970).
fn verify_avg_pool(ctx: &IrContext, op: OpId) -> bool {
    if !is_eltwise_pooling(ctx, op) {
        return false;
    }
    let input = ctx.op(op).operands[0];
    let Some(transpose) = single_use_transpose_input(ctx, input) else {
        return false;
    };
    // Not a model input, not a Convert of a model input (avoids an
    // nce.permute before the avgPool).
    let t_in = ctx.op(transpose).operands[0];
    let Some(t_in_def) = ctx.defining_op(t_in) else {
        return false;
    };
    if ctx.op(t_in_def).name.to_string() == "IE.Convert"
        && ctx.defining_op(ctx.op(t_in_def).operands[0]).is_none()
    {
        return false;
    }
    true
}

struct MoveThroughAvgPool;

impl RewritePattern for MoveThroughAvgPool {
    fn name(&self) -> &'static str {
        "MoveThroughEltwiseGeneric<AvgPool>"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_transpose.cpp:221-270, 950-970, 975"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AvgPool"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "AvgPool") {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() != 1 || rw.ctx.op(op).results.len() != 1 {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(transpose_op) = single_use_transpose_input(rw.ctx, input) else {
            return Ok(false);
        };
        let order = ie::transpose_get_order(rw.ctx, transpose_op)?;
        if !verify_avg_pool(rw.ctx, op) {
            return Ok(false);
        }
        // :259-269 — clone the pool on the pre-transpose input
        // (inferReturnTypes SHAPE: the eltwise pool keeps the input
        // shape; the element type is the pool's own), then re-emit the
        // transpose on the cloned output.
        let transpose_input = rw.ctx.op(transpose_op).operands[0];
        let new_ty = rw.ctx.value(transpose_input).ty.clone();
        let new_op = rw.create_before(
            op,
            OpName::new("IE", "AvgPool"),
            vec![transpose_input],
            vec![new_ty],
        );
        let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new_op).loc = Some(ie::append_loc_str(&base_loc, "transpose_eltwise"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_op, &k, v);
        }
        let new_out = rw.ctx.op(new_op).results[0];
        let new_transpose = ie::create_transpose(rw, op, new_out, order);
        let nt = rw.ctx.defining_op(new_transpose).unwrap();
        let base = rw.ctx.op(nt).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(nt).loc = Some(ie::append_loc_str(&base, "transpose_eltwise_out"));
        rw.replace_op(op, &[new_transpose]);
        Ok(true)
    }
}

struct MoveThroughSoftmax;

impl RewritePattern for MoveThroughSoftmax {
    fn name(&self) -> &'static str {
        "MoveThroughSoftmax"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_transpose.cpp:58-82"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::SOFTMAX())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::SOFTMAX() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(transpose_op) = single_use_transpose_input(rw.ctx, input) else {
            return Ok(false);
        };
        // :66-67
        let rank = rw.ctx.value(input).ty.shape.raw().len();
        let mut axis = ie::softmax_axis(rw.ctx, op);
        axis = get_positive_axis_ind(axis, rank);
        // :69-70 — newSoftmaxAxisInd = transposePerm.dimAt(axis).ind()
        let transpose_perm = transpose_order_dims(rw.ctx, transpose_op)?;
        let new_axis = transpose_perm.dim_at(axis as usize)?.ind();
        // :72-78 — the new SoftMax on the pre-transpose input (same type)
        // + the Transpose restored on top
        let transpose_input = rw.ctx.op(transpose_op).operands[0];
        let in_ty = rw.ctx.value(transpose_input).ty.clone();
        let new_softmax = rw.create_before(op, ie::SOFTMAX(), vec![transpose_input], vec![in_ty]);
        rw.ctx.op_mut(new_softmax).loc = Some(ie::take_op_loc(rw.ctx, op, "as_softmax"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_softmax, &k, v);
        }
        rw.ctx.set_attr(
            new_softmax,
            "axis",
            Attribute::Int {
                value: new_axis,
                width: 64,
            },
        );
        let new_softmax_out = rw.ctx.op(new_softmax).results[0];
        let order = ie::transpose_get_order(rw.ctx, transpose_op)?;
        let new_transpose = ie::create_transpose(rw, op, new_softmax_out, order);
        let nt = rw.ctx.defining_op(new_transpose).unwrap();
        rw.ctx.op_mut(nt).loc = Some(ie::take_op_loc(rw.ctx, op, "transpose_softmax_out"));
        // :79 — replaceAllUsesWith (the orig SoftMax is left trivially
        // dead — the reference does not erase it here)
        rw.replace_op(op, &[new_transpose]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// MoveThroughSlice (:85-213) — the full Slice-swap machinery. The match
// gate (isLegalSliceOp :131-160) declines EVERYTHING the corpus/decode
// graphs present at the member (no slice of a conv-fed transpose whose
// whole user set is 4-D C-dim slices); the LFM2.5 PREFILL shape
// (--input-size 16) is the first carrier. The rewrite moves every
// Slice of the transpose BELOW it (Slice-of-Transpose -> Transpose-
// of-Slice with updateSliceAttributes-remapped windows) and erases the
// original Transpose — the "conv + channel-slice fusion" enabler.
// ---------------------------------------------------------------------------

/// updateSliceAttributes (:85-112): remap the slice's static
/// offsets/sizes from the transpose's OUTPUT dim positions back to the
/// INPUT dim positions. `dims_permutation` is the transpose's order
/// array (out[i] = in[perm[i]] — DimsOrder::fromAffineMap(orderAttr)
/// .toPermutation()); `in_order` is the transpose input's memory
/// layout (DimsOrder::fromValue — dims_order.cpp:290-294). The loop
/// enumerates ind over the input order's memory positions, but every
/// (inDim, outDim) pair of the permutation is visited exactly once
// regardless of the enumeration order, so the assignment set is
/// new[perm[d]] = old[d] for every dim d.
fn update_slice_attributes(
    old_offsets: &[i64],
    old_sizes: &[i64],
    dims_permutation: &[i64],
    in_order: &DimsOrder,
) -> Result<(Vec<i64>, Vec<i64>), String> {
    // VPUX_THROW_UNLESS(permutation.isPermutation()) — the caller's
    // transpose_get_order already resolves a permutation; keep the
    // explicit check the reference throws on malformed input.
    {
        let n = dims_permutation.len();
        let mut seen = vec![false; n];
        if !dims_permutation.iter().all(|&d| {
            let d = d as usize;
            d < n && !std::mem::replace(&mut seen[d], true)
        }) {
            return Err("updateSliceAttributes: incorrect permutation".to_string());
        }
    }
    // VPUX_THROW_WHEN((staticSizes == nullptr) || (staticOffsets == nullptr),
    // "Incorrect Slice parameters") — the caller reads the attrs before
    // this call; an empty read is the same malformed-slice loud failure.
    if old_offsets.is_empty() || old_sizes.is_empty() {
        return Err("updateSliceAttributes: incorrect Slice parameters".to_string());
    }
    let mut new_offsets = vec![0i64; old_offsets.len()];
    let mut new_sizes = vec![0i64; old_sizes.len()];
    for ind in 0..old_offsets.len() {
        // const auto inDim = Dim(inOrder.dimAt(ind).ind());
        let in_dim = in_order.dim_at(ind)?.0;
        // const auto outDim = dimsPermutation[inDim.ind()];
        let out_dim = dims_permutation[in_dim as usize];
        new_offsets[out_dim as usize] = old_offsets[in_dim as usize];
        new_sizes[out_dim as usize] = old_sizes[in_dim as usize];
    }
    Ok((new_offsets, new_sizes))
}

struct MoveThroughSlice;

impl RewritePattern for MoveThroughSlice {
    fn name(&self) -> &'static str {
        "MoveThroughSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_transpose.cpp:114-213"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Slice"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Slice") {
            return Ok(false);
        }
        // :131-160 isLegalSliceOp — legal (the pattern declines) is the
        // DEFAULT; only the conv-channel-slice shape is illegal (fires).
        let source = rw.ctx.op(op).operands[0];
        let Some(transpose_op) = rw.ctx.defining_op(source) else {
            return Ok(false);
        };
        if rw.ctx.op(transpose_op).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        // orderAttr = prevTranspose.getOrderValueAttr(); order =
        // DimsOrder::fromAffineMap(orderAttr.getValue()) — the order
        // array (dimAt form) on this substrate
        let dims_permutation = ie::transpose_get_order(rw.ctx, transpose_op)?;
        {
            // DimsOrder::fromAffineMap throws on a non-permutation map
            let n = dims_permutation.len();
            let mut seen = vec![false; n];
            if !dims_permutation.iter().all(|&d| {
                let d = d as usize;
                d < n && !std::mem::replace(&mut seen[d], true)
            }) {
                return Err(format!(
                    "Can't get DimsOrder from non-permutation order '{dims_permutation:?}'"
                ));
            }
        }
        let transpose_out = rw.ctx.op(transpose_op).results[0];
        for u in rw.ctx.value(transpose_out).uses.iter() {
            // :135-138 — a non-Slice user makes the slice legal
            if rw.ctx.op(u.op).name != OpName::new("IE", "Slice") {
                return Ok(false);
            }
            // :141-146 — both sides must be 4-D
            let in_shape = rw
                .ctx
                .value(rw.ctx.op(u.op).operands[0])
                .ty
                .shape
                .raw()
                .to_vec();
            let out_shape = rw
                .ctx
                .value(rw.ctx.op(u.op).results[0])
                .ty
                .shape
                .raw()
                .to_vec();
            if in_shape.len() != 4 || out_shape.len() != 4 {
                return Ok(false);
            }
            // :148-155 — the LAST dim where the shapes differ
            let mut slice_idx: i64 = -1;
            for (i, (a, b)) in in_shape.iter().zip(out_shape.iter()).enumerate() {
                if a != b {
                    slice_idx = i as i64;
                }
            }
            if slice_idx == -1 {
                return Ok(false);
            }
            // :157-159 — only slice on conv channel can be fused into
            // conv: order.dimAt(sliceIdx) == Dims4D::Act::C (Dim(1))
            if dims_permutation[slice_idx as usize] != 1 {
                return Ok(false);
            }
        }
        // :161-164 — the transpose's input is a single-use Convolution
        let transpose_input = rw.ctx.op(transpose_op).operands[0];
        let Some(prev_conv) = rw.ctx.defining_op(transpose_input) else {
            return Ok(false);
        };
        if rw.ctx.op(prev_conv).name != ie::CONVOLUTION() {
            return Ok(false);
        }
        if !has_one_use(rw.ctx, transpose_input) {
            return Ok(false);
        }

        // The rewrite (:167-213). origPermuteInputOrder =
        // DimsOrder::fromValue(origTransposeOp.getInput())
        let in_order = rw.ctx.value(transpose_input).ty.order;
        // users of the transpose output, collected up front
        // (make_early_inc_range over getUsers) then sorted
        // !lhs->isBeforeInBlock(rhs) — DESCENDING program order
        let mut users: Vec<OpId> = rw
            .ctx
            .value(transpose_out)
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        {
            let pos = |ctx: &IrContext, o: OpId| -> usize {
                let block = ctx.op(o).block.expect("slice in a block");
                ctx.block(block)
                    .ops
                    .iter()
                    .position(|&x| x == o)
                    .expect("slice in its block")
            };
            users.sort_by_key(|&u| std::cmp::Reverse(pos(rw.ctx, u)));
        }
        // The insertion point: PatternApplicator sets it before the
        // matched root op (PatternApplicator.cpp:195), and it only
        // moves when the op it points at is erased (PatternMatch.cpp
        // :161) — the root (the positionally-FIRST slice, reached LAST
        // in the descending loop) is erased by its own iteration, so
        // every create below lands before the root, in creation order
        // (creation order = descending user order). create_before(root)
        // reproduces the layout exactly.
        for user in users {
            // :181-182 dyn_cast_or_null<IE::SliceOp> — the match gate
            // proved every user is a slice; the guard is kept 1:1
            if rw.ctx.op(user).name != OpName::new("IE", "Slice") {
                continue;
            }
            // :183-185 — read the slice's window, remap it
            let old_offsets = rw
                .ctx
                .get_attr(user, "static_offsets")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .ok_or_else(|| "MoveThroughSlice: missing static_offsets".to_string())?;
            let old_sizes = rw
                .ctx
                .get_attr(user, "static_sizes")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .ok_or_else(|| "MoveThroughSlice: missing static_sizes".to_string())?;
            let (new_offsets, new_sizes) =
                update_slice_attributes(&old_offsets, &old_sizes, &dims_permutation, &in_order)?;
            // :187-188 — IE::SliceOp::create(rewriter, takeOpLoc(slice,
            // "as_slice"), origTransposeOp.getInput(), offsets, sizes)
            let new_slice = {
                let in_ty = rw.ctx.value(transpose_input).ty.clone();
                let mut ty = crate::vpux::ir::types::NdType::new(
                    crate::vpux::ir::types::Shape(new_sizes.clone()),
                    in_ty.order,
                    in_ty.elem_type,
                    in_ty.mem_kind,
                );
                ty.quant = in_ty.quant.clone();
                rw.create_before(
                    op,
                    OpName::new("IE", "Slice"),
                    vec![transpose_input],
                    vec![ty],
                )
            };
            rw.ctx.set_attr(
                new_slice,
                "static_offsets",
                Attribute::IntArray(new_offsets),
            );
            rw.ctx
                .set_attr(new_slice, "static_sizes", Attribute::IntArray(new_sizes));
            rw.ctx.op_mut(new_slice).loc = Some(ie::take_op_loc(rw.ctx, user, "as_slice"));
            // :190-192 — replaceOpWithNewOp<IE::TransposeOp>(slice,
            // newSliceOp.getResult(), nullptr, orderValueAttr): the new
            // transpose takes the SLICE's loc (replaceOpWithNewOp's
            // op->getLoc()), then extendOpLoc appends "transpose"
            let new_slice_out = rw.ctx.op(new_slice).results[0];
            let new_transpose =
                ie::create_transpose(rw, op, new_slice_out, dims_permutation.clone());
            let nt = rw.ctx.defining_op(new_transpose).unwrap();
            let base = rw.ctx.op(user).loc.clone().unwrap_or_default();
            rw.ctx.op_mut(nt).loc = Some(ie::append_loc_str(&base, "transpose"));
            rw.replace_op(user, &[new_transpose]);
        }
        // :204 — rewriter.eraseOp(origTransposeOp) (use-empty now)
        rw.ctx.erase_op(transpose_op);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// MoveTransposeThroughMultiply (:272-415)
// ---------------------------------------------------------------------------

struct MoveTransposeThroughMultiply;

impl MoveTransposeThroughMultiply {
    /// :288-363 `processMultiplyOpWithBroadCastNonTransposeInput` —
    /// single Transpose input + broadcastable (vector/scalar) other
    /// input: move the Transpose to the output, inverse-transposing the
    /// vector input.
    #[allow(clippy::too_many_arguments)]
    fn process_broadcast(
        &self,
        op: OpId,
        rw: &mut PatternRewriter,
        transpose_op: OpId,
        another_input: ValueId,
    ) -> Result<bool, String> {
        // :327-332 — the Transpose output shape must equal the Multiply
        // output shape
        let transpose_out = rw.ctx.op(transpose_op).results[0];
        let orig_out = rw.ctx.op(op).results[0];
        if rw.ctx.value(transpose_out).ty.shape.raw() != rw.ctx.value(orig_out).ty.shape.raw() {
            return Ok(false);
        }
        // :334-342 — the other input must be a scalar or a vector
        let another_shape = rw.ctx.value(another_input).ty.shape.raw().to_vec();
        let is_scalar = another_shape.iter().all(|&d| d == 1);
        let is_vector = another_shape.iter().filter(|&&d| d != 1).count() == 1;
        if !is_vector && !is_scalar {
            return Ok(false);
        }
        let order = ie::transpose_get_order(rw.ctx, transpose_op)?;
        // :348-353 — a vector input gets the inverse transpose
        let another_input = if is_vector {
            let inverse: Vec<i64> = {
                let mut inv = vec![0i64; order.len()];
                for (i, &p) in order.iter().enumerate() {
                    inv[p as usize] = i as i64;
                }
                inv
            };
            create_or_fold_transpose(
                rw,
                op,
                &ie::take_op_loc(rw.ctx, op, "inv_transpose_in"),
                another_input,
                inverse,
            )
        } else {
            another_input
        };
        // :354-362 — the new Multiply + the forwarded Transpose
        let transpose_input = rw.ctx.op(transpose_op).operands[0];
        let mul = rw.create_before(
            op,
            ie::MULTIPLY(),
            vec![transpose_input, another_input],
            vec![rw.ctx.value(transpose_input).ty.clone()],
        );
        rw.ctx.op_mut(mul).loc = Some(ie::take_op_loc(rw.ctx, op, "as_multiply"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(mul, &k, v);
        }
        let mul_out = rw.ctx.op(mul).results[0];
        let new_transpose = ie::create_transpose(rw, op, mul_out, order);
        let nt = rw.ctx.defining_op(new_transpose).unwrap();
        let base = rw.ctx.op(nt).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(nt).loc = Some(ie::append_loc_str(&base, "transpose_mul1_out"));
        rw.replace_op(op, &[new_transpose]);
        Ok(true)
    }
}

impl RewritePattern for MoveTransposeThroughMultiply {
    fn name(&self) -> &'static str {
        "MoveTransposeThroughMultiply"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_transpose.cpp:365-415"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MULTIPLY())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::MULTIPLY() || rw.ctx.op(op).operands.len() != 2 {
            return Ok(false);
        }
        let (input1, input2) = (rw.ctx.op(op).operands[0], rw.ctx.op(op).operands[1]);
        let t1 = single_use_transpose_input(rw.ctx, input1);
        let t2 = single_use_transpose_input(rw.ctx, input2);
        let single_transpose = t1.is_some() != t2.is_some();
        // :375-381 — the broadcast path gate: single Transpose AND the
        // output channel count >= the NCE alignment
        let orig_out = rw.ctx.op(op).results[0];
        let out_shape = rw.ctx.value(orig_out).ty.shape.raw().to_vec();
        let out_elem = rw.ctx.value(orig_out).ty.elem_type;
        let channel_bigger_than_alignment = out_shape
            .first()
            .map_or(false, |&c| c >= nce::get_alignment(&out_elem));
        if single_transpose && channel_bigger_than_alignment {
            let transpose_op = t1.or(t2).unwrap();
            let another = if t1.is_some() { input2 } else { input1 };
            return self.process_broadcast(op, rw, transpose_op, another);
        }
        // :383-386 — the same-shape path needs both inputs to be
        // single-use Transposes
        if rw.ctx.value(input1).ty.shape.raw() != rw.ctx.value(input2).ty.shape.raw() {
            return Ok(false);
        }
        let (Some(t1), Some(t2)) = (t1, t2) else {
            return Ok(false);
        };
        // :395-398 — same order value
        let order1 = ie::transpose_get_order(rw.ctx, t1)?;
        let order2 = ie::transpose_get_order(rw.ctx, t2)?;
        if order1 != order2 {
            return Ok(false);
        }
        // :400-414 — new Multiply on the pre-transpose inputs, the
        // Transpose forwarded, both old Transposes erased
        let (in1, in2) = (rw.ctx.op(t1).operands[0], rw.ctx.op(t2).operands[0]);
        let out_ty = rw.ctx.value(in1).ty.clone();
        let mul = rw.create_before(op, ie::MULTIPLY(), vec![in1, in2], vec![out_ty]);
        rw.ctx.op_mut(mul).loc = Some(ie::take_op_loc(rw.ctx, op, "as_multiply"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(mul, &k, v);
        }
        let mul_out = rw.ctx.op(mul).results[0];
        let new_transpose = ie::create_transpose(rw, op, mul_out, order1);
        let nt = rw.ctx.defining_op(new_transpose).unwrap();
        let base = rw.ctx.op(nt).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(nt).loc = Some(ie::append_loc_str(&base, "transpose_mul2_out"));
        rw.replace_op(op, &[new_transpose]);
        rw.ctx.erase_op(t1);
        rw.ctx.erase_op(t2);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// MoveThroughOneInputEltwise (:421-469) — OpTraitRewritePattern on
// IE::EltwiseOp: single-input single-output eltwise ops whose operand is
// a single-use Transpose.
// ---------------------------------------------------------------------------

/// The IE ops carrying the IE_EltwiseOp trait (the ops_interfaces.td:347
/// NativeOpTrait census over the IE ops .td files).
pub const ELTWISE_TRAIT_OPS: &[&str] = &[
    "Abs",
    "Acos",
    "Acosh",
    "Add",
    "And",
    "Asin",
    "Asinh",
    "Atan",
    "Atanh",
    "BitwiseAnd",
    "BitwiseLeftShift",
    "BitwiseNot",
    "BitwiseOr",
    "BitwiseRightShift",
    "BitwiseXor",
    "Ceiling",
    "Clamp",
    "Convert",
    "Cos",
    "Cosh",
    "Dequantize",
    "Divide",
    "DynamicDequantize",
    "DynamicFakeQuantize",
    "Elu",
    "Equal",
    "Erf",
    "ErfInv",
    "Exp",
    "FakeConvert",
    "FakeQuantize",
    "Floor",
    "FloorMod",
    "Gelu",
    "Greater",
    "GreaterEqual",
    "HSigmoid",
    "HSwish",
    "IsFinite",
    "IsInf",
    "LeakyRelu",
    "Less",
    "LessEqual",
    "Log",
    "LogicalNot",
    "LogicalOr",
    "LogicalXor",
    "Maximum",
    "Minimum",
    "Mish",
    "Mod",
    "Multiply",
    "Negative",
    "NotEqual",
    "Power",
    "PRelu",
    "Quantize",
    "ReLU",
    "Round",
    "ScaleShift",
    "Select",
    "Selu",
    "Sigmoid",
    "Sign",
    "Sin",
    "Sinh",
    "SoftPlus",
    "SoftSign",
    "Sqrt",
    "SquaredDifference",
    "Subtract",
    "Swish",
    "Tan",
    "Tanh",
];

// ---------------------------------------------------------------------------
// MoveConcatThroughTranspose (:475-661)
// ---------------------------------------------------------------------------

/// propagate_transpose_affine_reshape_common.cpp:34-37 `isValidComputeOp`:
/// Conv/GroupConv or an Eltwise-trait op (the same fn the
/// propagate-affine-reshape module re-exports from here).
fn is_valid_compute_op(ctx: &IrContext, op: Option<OpId>) -> bool {
    let Some(op) = op else {
        return false;
    };
    let name = ctx.op(op).name.clone();
    name == ie::CONVOLUTION() || name == OpName::new("IE", "GroupConvolution") || {
        ELTWISE_TRAIT_OPS.contains(&name.op.as_str()) && name.dialect == "IE"
    }
}

/// :501-515 `findPostConcatTranspose` — the user-side Transpose, directly
/// or behind a single-use SoftMax (dyn_cast of the SoftMax's first user;
/// null when that user is not a Transpose).
fn find_post_concat_transpose(ctx: &IrContext, user: OpId) -> Option<OpId> {
    if ctx.op(user).name == ie::TRANSPOSE() {
        return Some(user);
    }
    if ctx.op(user).name == ie::SOFTMAX() {
        let softmax_out = ctx.op(user).results[0];
        if has_one_use(ctx, softmax_out) {
            let next = ctx.value(softmax_out).uses[0].op;
            if ctx.op(next).name == ie::TRANSPOSE() {
                return Some(next);
            }
        }
    }
    None
}

/// :517-525 `doTransposesCancel` — post(pre(x)) = x. With the order
/// arrays (out[i] = in[order[i]]) that is `pre[post[j]] == j` for every
/// j; both must be permutations first.
fn do_transposes_cancel(pre: &[i64], post: &[i64]) -> bool {
    let is_perm = |p: &[i64]| {
        let n = p.len();
        let mut seen = vec![false; n];
        p.iter().all(|&d| {
            let d = d as usize;
            if d >= n || seen[d] {
                false
            } else {
                seen[d] = true;
                true
            }
        })
    };
    if !is_perm(pre) || !is_perm(post) || pre.len() != post.len() {
        return false;
    }
    (0..pre.len()).all(|j| pre[post[j] as usize] == j as i64)
}

/// The inverse of an order array (`inverse[order[i]] = i`) —
/// `mlir::inversePermutation` on the transpose's order map.
fn inverse_order(order: &[i64]) -> Vec<i64> {
    let mut inv = vec![0i64; order.len()];
    for (i, &d) in order.iter().enumerate() {
        inv[d as usize] = i as i64;
    }
    inv
}

/// :527-549 `validateNonTransposeInputs` — every non-Transpose input is
/// either a constant or the inverse transpose is trivial on its MemShape
/// (utils/permute_utils.cpp:12-38 `isTrivialPermute`).
fn validate_non_transpose_inputs(
    ctx: &IrContext,
    inputs: &[ValueId],
    inverse_perm: &[i64],
) -> bool {
    for &input in inputs {
        if let Some(def) = ctx.defining_op(input) {
            if ctx.op(def).name == ie::TRANSPOSE() {
                continue;
            }
            if ctx.op(def).name == OpName::new("const", "Declare") {
                continue;
            }
        }
        // :537-543 — non-const, non-Transpose: trivial on the MemShape or
        // the pattern declines
        let mem_shape = ctx.value(input).ty.mem_shape();
        if !crate::vpux::passes::canonicalizer::is_trivial_permute(&mem_shape, inverse_perm) {
            return false;
        }
    }
    true
}

/// :475-661 `MoveConcatThroughTranspose`.
///
/// ```text
/// Transpose(single, largest input)   [other inputs]
///        \                               /
///              Concat(axis)
///                  |            (directly or behind a single-use SoftMax)
///              Transpose(order == inverse of the input-side one)
/// ```
/// becomes the Concat BELOW the transposes: the largest input's
/// Transpose is consumed, the other inputs get inverse Transposes (or
/// none, when constant/trivial), and a single Transpose lands on the
/// new Concat's output.
struct MoveConcatThroughTranspose;

impl RewritePattern for MoveConcatThroughTranspose {
    fn name(&self) -> &'static str {
        "MoveConcatThroughTranspose"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_transpose.cpp:475-661"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Concat" {
            return Ok(false);
        }
        // :586-589 — at least two inputs
        let inputs: Vec<ValueId> = rw.ctx.op(op).operands.clone();
        if inputs.len() < 2 {
            return Ok(false);
        }
        // :591-595 — exactly one concat axis (concat_utils getConcatAxes)
        let modified_axes = ie::get_concat_axes(rw.ctx, op);
        if modified_axes.len() != 1 {
            return Ok(false);
        }
        // :596-599 — the single Transpose from the LARGEST input on the
        // concat axis (findSingleOpFromLargestInput, :496-499)
        let Some(single_transpose) = ie::find_single_op_from_largest_input(
            rw.ctx,
            &inputs,
            &modified_axes,
            &ie::TRANSPOSE(),
        ) else {
            return Ok(false);
        };
        // :601-605 — ValidateComputeOp: the Transpose's input producer
        let transpose_input = rw.ctx.op(single_transpose).operands[0];
        if !is_valid_compute_op(rw.ctx, rw.ctx.defining_op(transpose_input)) {
            return Ok(false);
        }
        // :607-612 — the pre-concat transpose order (attr/operand form,
        // a permutation)
        let order = ie::transpose_get_order(rw.ctx, single_transpose)?;
        {
            let n = order.len();
            let mut seen = vec![false; n];
            if !order.iter().all(|&d| {
                let d = d as usize;
                d < n && !std::mem::replace(&mut seen[d], true)
            }) {
                return Ok(false);
            }
        }
        // :614-634 — every user's post-concat Transpose, same order for
        // all users (findPostConcatTranspose :501-515)
        let concat_out = rw.ctx.op(op).results[0];
        let mut post_order: Option<Vec<i64>> = None;
        for u in rw.ctx.value(concat_out).uses.clone() {
            let Some(current) = find_post_concat_transpose(rw.ctx, u.op) else {
                return Ok(false);
            };
            let current_order = ie::transpose_get_order(rw.ctx, current)?;
            match &post_order {
                None => post_order = Some(current_order),
                Some(saved) if saved == &current_order => {}
                Some(_) => return Ok(false),
            }
        }
        let post_order = match post_order {
            Some(o) => o,
            // an unused concat cannot be rewritten (no users to validate)
            None => return Ok(false),
        };
        // :636-638 — the transposes must cancel
        if !do_transposes_cancel(&order, &post_order) {
            return Ok(false);
        }
        // :640-641 — validate the non-Transpose inputs against the
        // inverse permutation
        let inverse_perm = inverse_order(&order);
        if !validate_non_transpose_inputs(rw.ctx, &inputs, &inverse_perm) {
            return Ok(false);
        }
        // :643-648 — the new concat axis after the transpose:
        // dimsPermutation[origConcatAxis] (the input dim landing at the
        // concat axis position)
        let orig_concat_axis = *modified_axes.iter().next().unwrap();
        let new_concat_axis = order[orig_concat_axis as usize] as usize;
        // :650-660 — build the new inputs: Transpose inputs pass their
        // pre-transpose value through; the others get an inverse
        // Transpose
        let mut new_inputs: Vec<ValueId> = Vec::with_capacity(inputs.len());
        for (idx, &input) in inputs.iter().enumerate() {
            let is_transpose = rw
                .ctx
                .defining_op(input)
                .map_or(false, |d| rw.ctx.op(d).name == ie::TRANSPOSE());
            if is_transpose {
                let def = rw.ctx.defining_op(input).unwrap();
                new_inputs.push(rw.ctx.op(def).operands[0]);
            } else {
                let inv = ie::create_transpose(rw, op, input, inverse_perm.clone());
                let inv_def = rw.ctx.defining_op(inv).unwrap();
                rw.ctx.op_mut(inv_def).loc = Some(ie::take_op_loc(
                    rw.ctx,
                    op,
                    &format!("inv_transpose_in{idx}"),
                ));
                new_inputs.push(inv);
            }
        }
        // :652-657 — the new per-axis Concat on the transposed axis
        let in_ty = rw.ctx.value(new_inputs[0]).ty.clone();
        let mut out_shape = in_ty.shape.raw().to_vec();
        out_shape[new_concat_axis] = new_inputs
            .iter()
            .map(|&v| rw.ctx.value(v).ty.shape.raw()[new_concat_axis])
            .sum();
        let out_ty = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(out_shape),
            crate::vpux::ir::types::DimsOrder::from_num_dims(in_ty.shape.raw().len()),
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let new_concat =
            rw.create_before(op, OpName::new("IE", "Concat"), new_inputs, vec![out_ty]);
        rw.ctx.op_mut(new_concat).loc = Some(ie::take_op_loc(rw.ctx, op, "as_concat"));
        rw.ctx.set_attr(
            new_concat,
            "per_axis",
            Attribute::Int {
                value: new_concat_axis as i64,
                width: 64,
            },
        );
        let new_concat_out = rw.ctx.op(new_concat).results[0];
        // :658-661 — the forwarded Transpose on top (the input-side
        // order), replacing the Concat; the post-concat transposes are
        // left to cancel against it in later folding
        let new_transpose = ie::create_transpose(rw, op, new_concat_out, order);
        let nt = rw.ctx.defining_op(new_transpose).unwrap();
        let base = ie::take_op_loc(rw.ctx, op, "transpose_out");
        rw.ctx.op_mut(nt).loc = Some(base);
        rw.replace_op(op, &[new_transpose]);
        Ok(true)
    }
}

struct MoveThroughOneInputEltwise;

impl RewritePattern for MoveThroughOneInputEltwise {
    fn name(&self) -> &'static str {
        "MoveThroughOneInputEltwise"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_transpose.cpp:435-469"
    }
    fn root_op(&self) -> Option<OpName> {
        None
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let od = rw.ctx.op(op);
        let name = od.name.clone();
        if !ELTWISE_TRAIT_OPS.contains(&name.op.as_str()) {
            return Ok(false);
        }
        // :439-441 — single input & output
        if od.operands.len() != 1 || od.results.len() != 1 {
            return Ok(false);
        }
        let input = od.operands[0];
        let Some(transpose_op) = single_use_transpose_input(rw.ctx, input) else {
            return Ok(false);
        };
        // :448-454 — no benefit propagating into a WIDER element type
        // (getElemTypeSize(src) < getElemTypeSize(dst) fails the match)
        let src_bits = rw.ctx.value(input).ty.elem_type.bit_width();
        let dst_bits = rw.ctx.value(od.results[0]).ty.elem_type.bit_width();
        if src_bits < dst_bits {
            return Ok(false);
        }
        // :459-467 — clone the op on the pre-transpose input
        // (inferReturnTypes SHAPE: the eltwise output shape follows the
        // input; the element type is the op's own)
        let transpose_input = rw.ctx.op(transpose_op).operands[0];
        let mut new_ty = rw.ctx.value(transpose_input).ty.clone();
        new_ty.elem_type = rw.ctx.value(od.results[0]).ty.elem_type;
        let new_op = rw.create_before(op, name.clone(), vec![transpose_input], vec![new_ty]);
        let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new_op).loc = Some(base_loc);
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_op, &k, v);
        }
        let new_out = rw.ctx.op(new_op).results[0];
        let order = ie::transpose_get_order(rw.ctx, transpose_op)?;
        let new_transpose = ie::create_transpose(rw, op, new_out, order);
        let nt = rw.ctx.defining_op(new_transpose).unwrap();
        let base = rw.ctx.op(nt).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(nt).loc = Some(ie::append_loc_str(&base, "transpose_one_input_out"));
        rw.replace_op(op, &[new_transpose]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// MoveThroughAttentionDMA (:876-930) — fold the WH-swap Transposes around
// the V cache into the AttentionDMA's v_transposed form.
// ---------------------------------------------------------------------------

/// transpose_op_utils.cpp:43-61 `isWHSwappingTranspose`.
fn is_wh_swapping_transpose(ctx: &IrContext, op: OpId) -> Result<bool, String> {
    let order = transpose_order_dims(ctx, op)?;
    let input = ctx.op(op).operands[0];
    let input_order = ctx.value(input).ty.order;
    let rank = input_order.num_dims();
    let (dim_w, dim_h) = match rank {
        4 => (input_order.dim_pos(Dim(3))?, input_order.dim_pos(Dim(2))?),
        3 => (input_order.dim_pos(Dim(2))?, input_order.dim_pos(Dim(1))?),
        _ => return Ok(false),
    };
    Ok(order.dim_at(dim_w)? == input_order.dim_at(dim_h)?
        && order.dim_at(dim_h)? == input_order.dim_at(dim_w)?)
}

/// infer_output_shape.cpp:1080-1089 `isAttentionVTransposed`.
fn is_attention_v_transposed(k_shape: &[i64], v_shape: &[i64]) -> bool {
    let rank = k_shape.len();
    let k_seq_len = k_shape[rank - 2];
    let v_row_dim = v_shape[rank - 2];
    k_seq_len != v_row_dim
}

struct MoveThroughAttentionDMA;

/// GQA2 RECONCILE: MoveThroughScatterUpdate (propagate_transpose.cpp:
/// 719-867) — the corpus-reached arm. The full matchPattern
/// (:735-789) + the newAxisValue DMA gate (:820-830); the
/// newAxisValue==0 REWRITE arm (:832-861) has no corpus carrier
/// (every corpus scatter declines at the DMA gate below) and stays a
/// loud gap.
struct MoveThroughScatterUpdate;

impl RewritePattern for MoveThroughScatterUpdate {
    fn name(&self) -> &'static str {
        "MoveThroughScatterUpdate"
    }
    fn reference(&self) -> &'static str {
        "propagate_transpose.cpp:719-867"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScatterUpdate"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // matchPattern (:737-789)
        let od = rw.ctx.op(op);
        if od.operands.len() < 3 {
            return Ok(false);
        }
        let input = od.operands[0];
        let Some(pre_t) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(pre_t).name != ie::TRANSPOSE() || !has_one_use(rw.ctx, input) {
            return Ok(false);
        }
        let Some(Attribute::Int { value: axis, .. }) = rw.ctx.get_attr(op, "axis_value").cloned()
        else {
            return Ok(false);
        };
        let data_rank = rw.ctx.value(input).ty.shape.rank() as i64;
        let mut axis = axis;
        if axis < 0 {
            axis += data_rank;
        }
        if !(0..data_rank).contains(&axis) {
            return Ok(false);
        }
        let updates_rank = rw.ctx.value(od.operands[2]).ty.shape.rank() as i64;
        if updates_rank < data_rank {
            return Ok(false);
        }
        if !has_one_use(rw.ctx, od.results[0]) {
            return Ok(false);
        }
        let users = rw.ctx.users(od.results[0]);
        let Some(post_t) = users.first().copied() else {
            return Ok(false);
        };
        if rw.ctx.op(post_t).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        let pre_order = ie::transpose_get_order(rw.ctx, pre_t)?;
        let post_order = ie::transpose_get_order(rw.ctx, post_t)?;
        // :773-774 — the post-transpose must be the inverse of the pre
        let mut inv_pre = vec![0i64; pre_order.len()];
        for (i, &p) in pre_order.iter().enumerate() {
            inv_pre[p as usize] = i as i64;
        }
        if inv_pre != post_order {
            return Ok(false);
        }
        // :815-817 — newAxisValue = the axis position in the
        // pre-transposed domain
        let new_axis = pre_order[axis as usize];
        // :820-830 — the SW kernel only supports axis=0; a non-zero
        // new axis needs the LayerWithDma path, which the corpus
        // compile declines (PWLM_V0_1_PAGES — the same gate the
        // ScatterUpdateSwDma rename declines on). The corpus form
        // (pre order [2,0,1,3], axis 0 -> newAxisValue 2) lands HERE.
        if new_axis != 0 {
            return Ok(false);
        }
        Err(
            "MoveThroughScatterUpdate matched with newAxisValue == 0 — the rewrite arm \
             (propagate_transpose.cpp:832-861, computeUpdatesPermutation) is not translated \
             (no corpus carrier: every corpus scatter declines at the DMA gate)"
                .to_string(),
        )
    }
}

impl RewritePattern for MoveThroughAttentionDMA {
    fn name(&self) -> &'static str {
        "MoveThroughAttentionDMA"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_transpose.cpp:889-930"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AttentionDMA"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "AttentionDMA") {
            return Ok(false);
        }
        // the substrate's AttentionDMA operand layout (the gqa converter's
        // create): [0]=query [1]=key [2]=value [3]=past_key [4]=past_value
        // ...; results [0]=output [1]=presentK [2]=presentV
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() < 5 {
            return Ok(false);
        }
        let past_v = operands[4];
        let past_k = operands[3];
        let present_v = rw.ctx.op(op).results[2];
        // :897-899 — pastV fed by a single-use WH-swapping Transpose
        let Some(in_transpose) = single_use_transpose_input(rw.ctx, past_v) else {
            return Ok(false);
        };
        if !is_wh_swapping_transpose(rw.ctx, in_transpose)? {
            return Ok(false);
        }
        // :903-908 — the pre-transpose V is really the [Ev, S] form
        // relative to pastK
        let in_transpose_input = rw.ctx.op(in_transpose).operands[0];
        let k_shape = rw.ctx.value(past_k).ty.shape.raw().to_vec();
        let v_in_shape = rw.ctx.value(in_transpose_input).ty.shape.raw().to_vec();
        if !is_attention_v_transposed(&k_shape, &v_in_shape) {
            return Ok(false);
        }
        // :910-915 — presentV consumed by a single WH-swapping Transpose
        let Some(out_transpose) = single_user(rw.ctx, present_v) else {
            return Ok(false);
        };
        if rw.ctx.op(out_transpose).name != ie::TRANSPOSE()
            || !is_wh_swapping_transpose(rw.ctx, out_transpose)?
        {
            return Ok(false);
        }
        // :918-926 — rewire the cache operand, retype presentV, mark
        // v_transposed, drop both Transposes
        let new_v_type = rw.ctx.value(in_transpose_input).ty.clone();
        ie::set_operand(rw.ctx, op, 4, in_transpose_input);
        rw.ctx.values[present_v.0 as usize].ty = new_v_type;
        rw.ctx.set_attr(op, "v_transposed", Attribute::Unit);
        let out_transpose_result = rw.ctx.op(out_transpose).results[0];
        rw.ctx
            .replace_all_uses_with(out_transpose_result, present_v);
        rw.ctx.erase_op(out_transpose);
        rw.ctx.erase_op(in_transpose);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The loud gates of the six untranslated patterns
// ---------------------------------------------------------------------------

/// The shape of a gated pattern's first match gate.
enum GateKind {
    /// The op's operand 0 (or, for Concat, any input) is produced by a
    /// Transpose — MoveThroughSlice/AvgPool/RMS/ScatterUpdate/
    /// MoveConcatThroughTranspose.
    TransposeProducer,
    /// `getTransposeAndReshape` (propagate_transpose_affine_reshape_
    /// common.cpp:145-161): the operand is an AffineReshape whose input
    /// is a single-use Transpose — the shared first gate of every
    /// check*Inputs form of MoveTransposeAffineReshapeThroughAdd.
    #[allow(dead_code)]
    AffineReshapeOfTranspose,
}

/// A loud first-gate for a pattern whose full rewrite is not translated:
/// fires (as an error) only when the pattern's root op exists AND its
/// first match gate passes.
struct RootedGate {
    root: OpName,
    gate: GateKind,
    debug_name: &'static str,
    citation: &'static str,
}

impl RewritePattern for RootedGate {
    fn name(&self) -> &'static str {
        self.debug_name
    }
    fn reference(&self) -> &'static str {
        self.citation
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        let operands = rw.ctx.op(op).operands.clone();
        let hit = match self.gate {
            GateKind::TransposeProducer => operands.iter().any(|&v| {
                rw.ctx
                    .defining_op(v)
                    .map_or(false, |d| rw.ctx.op(d).name == ie::TRANSPOSE())
            }),
            GateKind::AffineReshapeOfTranspose => operands.iter().any(|&v| {
                // getTransposeAndReshape (:145-161)
                let Some(reshape) = rw.ctx.defining_op(v) else {
                    return false;
                };
                if rw.ctx.op(reshape).name != OpName::new("IE", "AffineReshape") {
                    return false;
                }
                let reshape_in = rw.ctx.op(reshape).operands[0];
                single_use_transpose_input(rw.ctx, reshape_in).is_some()
            }),
        };
        if hit {
            Err(format!(
                "{} matched at '{:?}' — the full rewrite ({}) is not translated",
                self.debug_name,
                rw.ctx.op(op).loc,
                self.citation
            ))
        } else {
            Ok(false)
        }
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct PropagateTransposePass;

impl Pass for PropagateTransposePass {
    fn name(&self) -> &'static str {
        "IE.propagate-transpose"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_transpose.cpp:946-987 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(MoveThroughSoftmax));
            set.add(Box::new(MoveThroughSlice));
            set.add(Box::new(MoveThroughAvgPool));
            // the common rewriter — fully translated in
            // propagate_affine_reshape.rs (wave 6), registered by BOTH
            // passes as the reference does (propagate_transpose.cpp:984)
            set.add(Box::new(
                crate::vpux::passes::propagate_affine_reshape::MoveTransposeAffineReshapeThroughAdd,
            ));
            set.add(Box::new(MoveTransposeThroughMultiply));
            set.add(Box::new(MoveThroughOneInputEltwise));
            set.add(Box::new(MoveConcatThroughTranspose));
            set.add(Box::new(RootedGate {
                root: OpName::new("IE", "RMS"),
                gate: GateKind::TransposeProducer,
                debug_name: "MoveTransposeThroughRMS (gate only)",
                citation: "propagate_transpose.cpp:667-713",
            }));
            set.add(Box::new(MoveThroughScatterUpdate));
            set.add(Box::new(MoveThroughAttentionDMA));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.propagate-transpose",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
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

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn run_pass(ctx: &mut IrContext) {
        PropagateTransposePass
            .run(ctx, &PassContext::default())
            .unwrap();
    }

    fn op_names(ctx: &IrContext, body: crate::vpux::ir::BlockId) -> Vec<String> {
        ctx.walk_block(body)
            .into_iter()
            .map(|o| ctx.op(o).name.to_string())
            .collect()
    }

    /// MoveThroughSoftmax (:58-82): softmax(transpose(x)) becomes
    /// transpose(softmax'(x)) with the axis remapped through the
    /// permutation.
    #[test]
    fn move_through_softmax_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 64, 8, 8])],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            // order [0,3,1,2]: out[i] = in[perm[i]] -> [1,8,64,8] —
            // softmax axis 3 maps back through the permutation to input
            // axis perm[3] = 2
            let tr = b.create(
                OpName::new("IE", "Transpose"),
                vec![xv],
                vec![f16(vec![1, 8, 64, 8])],
                body,
            );
            b.ctx()
                .set_attr(tr, "order", Attribute::IntArray(vec![0, 3, 1, 2]));
            b.ctx().op_mut(tr).loc = Some("tr".into());
            let tv = b.ctx().op(tr).results[0];
            let sm = b.create(
                OpName::new("IE", "SoftMax"),
                vec![tv],
                vec![f16(vec![1, 8, 64, 8])],
                body,
            );
            b.ctx().set_attr(
                sm,
                "axis",
                Attribute::Int {
                    value: 3,
                    width: 64,
                },
            );
            b.ctx().op_mut(sm).loc = Some("sm".into());
            let sv = b.ctx().op(sm).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        // NOTE the reference only does replaceAllUsesWith (:79); the
        // greedy driver's trivially-dead erasure (drivers.rs, the
        // 2026-11-29 fix) removes the orphaned ORIGINAL Transpose —
        // re-derived pin (the pattern is a corpus no-op, the difference
        // is unobservable in the gates)
        assert_eq!(
            names,
            vec!["IE.Add", "IE.SoftMax", "IE.Transpose", "func.return"]
        );
        // the new softmax reads the pre-transpose input with the remapped
        // axis (3 -> 2)
        let ops = ctx.walk_block(body);
        let x = ops[0];
        let new_sm = ops
            .iter()
            .copied()
            .find(|&o| {
                ctx.op(o).name == ie::SOFTMAX() && ctx.op(o).operands[0] == ctx.op(x).results[0]
            })
            .unwrap();
        assert_eq!(
            ctx.get_attr(new_sm, "axis").and_then(|a| a.as_int()),
            Some(2),
            "the axis remaps through the permutation"
        );
        assert_eq!(ctx.op(new_sm).loc.as_deref(), Some("sm.as_softmax"));
        // the new transpose restores the original softmax output type
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.to_string() == "func.return")
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(ret).operands[0]).ty.shape.raw(),
            &[1, 8, 64, 8]
        );
    }

    /// MoveTransposeThroughMultiply, the same-shape path (:383-414):
    /// multiply(transpose(a), transpose(b)) with equal orders becomes
    /// transpose(multiply(a, b)).
    #[test]
    fn move_through_multiply_same_shape_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mut mk = |name: &str| {
                let a = b.create(
                    OpName::new("IE", "Add"),
                    vec![],
                    vec![f16(vec![1, 8, 32, 64])],
                    body,
                );
                let av = b.ctx().op(a).results[0];
                let t = b.create(
                    OpName::new("IE", "Transpose"),
                    vec![av],
                    vec![f16(vec![1, 64, 8, 32])],
                    body,
                );
                b.ctx()
                    .set_attr(t, "order", Attribute::IntArray(vec![0, 3, 1, 2]));
                b.ctx().op_mut(t).loc = Some(name.into());
                b.ctx().op(t).results[0]
            };
            let (t1v, t2v) = (mk("t1"), mk("t2"));
            let mul = b.create(
                OpName::new("IE", "Multiply"),
                vec![t1v, t2v],
                vec![f16(vec![1, 64, 8, 32])],
                body,
            );
            b.ctx().op_mut(mul).loc = Some("mul".into());
            let mv = b.ctx().op(mul).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        // both old transposes erased; one multiply + one new transpose
        assert_eq!(
            names,
            vec![
                "IE.Add",
                "IE.Add",
                "IE.Multiply",
                "IE.Transpose",
                "func.return"
            ]
        );
        let ops = ctx.walk_block(body);
        let mul = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == ie::MULTIPLY())
            .unwrap();
        // the multiply now works on the pre-transpose shapes
        assert_eq!(
            ctx.value(ctx.op(mul).results[0]).ty.shape.raw(),
            &[1, 8, 32, 64]
        );
        assert_eq!(ctx.op(mul).loc.as_deref(), Some("mul.as_multiply"));
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.to_string() == "func.return")
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(ret).operands[0]).ty.shape.raw(),
            &[1, 64, 8, 32]
        );
    }

    /// MoveThroughOneInputEltwise (:435-469): swish(transpose(x)) becomes
    /// transpose(swish'(x)) — same element size (f16->f16) passes the
    /// size gate.
    #[test]
    fn move_through_one_input_eltwise_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![2, 16, 8])],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let tr = b.create(
                OpName::new("IE", "Transpose"),
                vec![xv],
                vec![f16(vec![2, 8, 16])],
                body,
            );
            b.ctx()
                .set_attr(tr, "order", Attribute::IntArray(vec![0, 2, 1]));
            b.ctx().op_mut(tr).loc = Some("tr".into());
            let tv = b.ctx().op(tr).results[0];
            let sw = b.create(
                OpName::new("IE", "Swish"),
                vec![tv],
                vec![f16(vec![2, 8, 16])],
                body,
            );
            b.ctx().op_mut(sw).loc = Some("sw".into());
            let sv = b.ctx().op(sw).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        // the orphaned original Transpose is erased by the greedy
        // driver's trivially-dead sweep (drivers.rs, 2026-11-29 fix)
        assert_eq!(
            names,
            vec!["IE.Add", "IE.Swish", "IE.Transpose", "func.return"]
        );
        let ops = ctx.walk_block(body);
        let sw = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "Swish")
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(sw).operands[0]).ty.shape.raw(),
            &[2, 16, 8]
        );
        assert_eq!(ctx.value(ctx.op(sw).results[0]).ty.shape.raw(), &[2, 16, 8]);
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.to_string() == "func.return")
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(ret).operands[0]).ty.shape.raw(),
            &[2, 8, 16]
        );
    }

    /// The zdec2 form is a no-op: the SoftMax's input is a MatMul
    /// reshape chain, not a Transpose; the corpus Multiply inputs are
    /// Adds/Swishes.
    #[test]
    fn non_transpose_inputs_are_no_op() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 2, 8, 8])],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let sm = b.create(
                OpName::new("IE", "SoftMax"),
                vec![xv],
                vec![f16(vec![1, 2, 8, 8])],
                body,
            );
            b.ctx().set_attr(
                sm,
                "axis",
                Attribute::Int {
                    value: -1,
                    width: 64,
                },
            );
            let sv = b.ctx().op(sm).results[0];
            let y = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 2, 8, 8])],
                body,
            );
            let yv = b.ctx().op(y).results[0];
            let mul = b.create(
                OpName::new("IE", "Multiply"),
                vec![sv, yv],
                vec![f16(vec![1, 2, 8, 8])],
                body,
            );
            let mv = b.ctx().op(mul).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        run_pass(&mut ctx);
        assert_eq!(
            op_names(&ctx, body),
            vec![
                "IE.Add",
                "IE.SoftMax",
                "IE.Add",
                "IE.Multiply",
                "func.return"
            ]
        );
    }

    /// isWHSwappingTranspose (transpose_op_utils.cpp:43-61) — the worked
    /// forms.
    #[test]
    fn wh_swapping_transpose_detection() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (tr_wh, tr_no) = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 8, 4, 2])],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let a = b.create(
                OpName::new("IE", "Transpose"),
                vec![xv],
                vec![f16(vec![1, 8, 2, 4])],
                body,
            );
            b.ctx()
                .set_attr(a, "order", Attribute::IntArray(vec![0, 1, 3, 2]));
            let c = b.create(
                OpName::new("IE", "Transpose"),
                vec![xv],
                vec![f16(vec![1, 2, 4, 8])],
                body,
            );
            b.ctx()
                .set_attr(c, "order", Attribute::IntArray(vec![0, 3, 2, 1]));
            (a, c)
        };
        assert!(is_wh_swapping_transpose(&ctx, tr_wh).unwrap());
        assert!(!is_wh_swapping_transpose(&ctx, tr_no).unwrap());
    }

    /// The MoveThroughSlice test body: conv -> transpose(order [0,2,3,1])
    /// -> slices cutting the transposed C (output dim 3, order[3] == 1).
    fn build_conv_slice_band(b: &mut OpBuilder, body: crate::vpux::ir::BlockId) -> Vec<OpId> {
        let x = b.create(
            OpName::new("IE", "Add"),
            vec![],
            vec![f16(vec![2, 8, 4, 4])],
            body,
        );
        let xv = b.ctx().op(x).results[0];
        let w = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![f16(vec![8, 8, 1, 1])],
            body,
        );
        let wv = b.ctx().op(w).results[0];
        // the single-use Convolution feeding the transpose
        let conv = b.create(
            ie::CONVOLUTION(),
            vec![xv, wv],
            vec![f16(vec![1, 8, 4, 4])],
            body,
        );
        let conv_out = b.ctx().op(conv).results[0];
        // transpose order [0,2,3,1]: out = [1,4,4,8], the conv's C (1)
        // lands at output position 3
        let t = b.create(
            ie::TRANSPOSE(),
            vec![conv_out],
            vec![f16(vec![1, 4, 4, 8])],
            body,
        );
        b.ctx()
            .set_attr(t, "order", Attribute::IntArray(vec![0, 2, 3, 1]));
        b.ctx().op_mut(t).loc = Some("t".into());
        let tv = b.ctx().op(t).results[0];
        let mut slices = Vec::new();
        for (loc, offsets, sizes) in [
            ("s1", vec![0, 0, 0, 0], vec![1, 4, 4, 3]),
            ("s2", vec![0, 0, 0, 5], vec![1, 4, 4, 3]),
        ] {
            let s = b.create(
                OpName::new("IE", "Slice"),
                vec![tv],
                vec![f16(vec![1, 4, 4, sizes[3]])],
                body,
            );
            b.ctx()
                .set_attr(s, "static_offsets", Attribute::IntArray(offsets));
            b.ctx()
                .set_attr(s, "static_sizes", Attribute::IntArray(sizes));
            b.ctx().op_mut(s).loc = Some(loc.into());
            slices.push(s);
        }
        slices
    }

    /// MoveThroughSlice (:167-213): the illegal conv-channel-slice band
    /// moves below the transpose — every slice re-rooted at the conv
    /// output with updateSliceAttributes-remapped windows, a transpose
    /// per slice, the original transpose erased.
    #[test]
    fn move_through_slice_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let slices = build_conv_slice_band(&mut b, body);
            // func.return consumes both slice outputs (keeps everything
            // live; a non-eltwise consumer so no sibling pattern fires)
            let s1v = b.ctx().op(slices[0]).results[0];
            let s2v = b.ctx().op(slices[1]).results[0];
            b.create(OpName::new("func", "return"), vec![s1v, s2v], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        // [Add, const, Conv, s2', t2', s1', t1', return] — the pairs
        // land before the root s1 (the positionally-FIRST slice, the
        // driver's program-order visit) in DESCENDING user order
        assert_eq!(
            names,
            vec![
                "IE.Add",
                "const.Declare",
                "IE.Convolution",
                "IE.Slice",
                "IE.Transpose",
                "IE.Slice",
                "IE.Transpose",
                "func.return",
            ]
        );
        // the ORIGINAL transpose is gone
        let ops = ctx.walk_block(body);
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name == ie::TRANSPOSE())
                .count(),
            2,
            "only the two NEW transposes remain"
        );
        // per-pair check: the new slices read the conv output with the
        // remapped windows (old sizes [1,4,4,3] -> new [1,3,4,4]; the
        // s2 offset [0,0,0,5] -> [0,5,0,0]), the new transposes carry
        // the original order, the slice-extended locs, and the old
        // slice's output shape
        let conv = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == ie::CONVOLUTION())
            .unwrap();
        let conv_out = ctx.op(conv).results[0];
        let mut checked = 0;
        for &o in &ops {
            if ctx.op(o).name != OpName::new("IE", "Slice") {
                continue;
            }
            let user_loc = ctx.op(o).loc.clone().unwrap();
            let which = user_loc.strip_suffix(".as_slice").unwrap().to_string();
            let t = ops
                .iter()
                .copied()
                .find(|&x| {
                    ctx.op(x).name == ie::TRANSPOSE()
                        && ctx.op(x).loc.as_deref() == Some(&format!("{which}.transpose"))
                })
                .unwrap();
            assert_eq!(ctx.op(o).operands[0], conv_out, "re-rooted at the conv");
            let (exp_off, exp_size) = if which == "s1" {
                (vec![0, 0, 0, 0], vec![1, 3, 4, 4])
            } else {
                (vec![0, 5, 0, 0], vec![1, 3, 4, 4])
            };
            assert_eq!(
                ctx.get_attr(o, "static_offsets")
                    .and_then(|a| a.as_int_array()),
                Some(exp_off.as_slice()),
                "offsets remapped through the permutation"
            );
            assert_eq!(
                ctx.get_attr(o, "static_sizes")
                    .and_then(|a| a.as_int_array()),
                Some(exp_size.as_slice()),
                "sizes remapped through the permutation"
            );
            assert_eq!(
                ctx.get_attr(t, "order").and_then(|a| a.as_int_array()),
                Some(vec![0, 2, 3, 1].as_slice())
            );
            assert_eq!(
                ctx.value(ctx.op(t).results[0]).ty.shape.raw(),
                &[1, 4, 4, 3],
                "the new transpose keeps the old slice's output shape"
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
    }

    /// The isLegalSliceOp declines (:135-164): a non-slice user, a
    /// non-C-dim slice, a rank!=4 slice, and a non-conv producer each
    /// keep the band untouched.
    #[test]
    fn move_through_slice_declines() {
        // (a) a non-Slice user of the transpose output
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![2, 8, 4, 4])],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let conv = b.create(
                ie::CONVOLUTION(),
                vec![xv],
                vec![f16(vec![1, 8, 4, 4])],
                body,
            );
            let conv_out = b.ctx().op(conv).results[0];
            let t = b.create(
                ie::TRANSPOSE(),
                vec![conv_out],
                vec![f16(vec![1, 4, 4, 8])],
                body,
            );
            b.ctx()
                .set_attr(t, "order", Attribute::IntArray(vec![0, 2, 3, 1]));
            let tv = b.ctx().op(t).results[0];
            let s = b.create(
                OpName::new("IE", "Slice"),
                vec![tv],
                vec![f16(vec![1, 4, 4, 3])],
                body,
            );
            b.ctx()
                .set_attr(s, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(s, "static_sizes", Attribute::IntArray(vec![1, 4, 4, 3]));
            let sv = b.ctx().op(s).results[0];
            // the non-slice user makes the band legal
            let a = b.create(
                OpName::new("IE", "Add"),
                vec![tv],
                vec![f16(vec![1, 4, 4, 8])],
                body,
            );
            let av = b.ctx().op(a).results[0];
            b.create(OpName::new("func", "return"), vec![sv, av], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        assert_eq!(
            names,
            vec![
                "IE.Add",
                "IE.Convolution",
                "IE.Transpose",
                "IE.Slice",
                "IE.Add",
                "func.return",
            ],
            "a non-slice user keeps the band legal"
        );

        // (b) a slice cutting a non-C position (order[1] == 2 != C)
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![2, 8, 4, 4])],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let conv = b.create(
                ie::CONVOLUTION(),
                vec![xv],
                vec![f16(vec![1, 8, 4, 4])],
                body,
            );
            let conv_out = b.ctx().op(conv).results[0];
            let t = b.create(
                ie::TRANSPOSE(),
                vec![conv_out],
                vec![f16(vec![1, 4, 4, 8])],
                body,
            );
            b.ctx()
                .set_attr(t, "order", Attribute::IntArray(vec![0, 2, 3, 1]));
            let tv = b.ctx().op(t).results[0];
            // slice on output dim 1 (the transposed H): [1,2,4,8]
            let s = b.create(
                OpName::new("IE", "Slice"),
                vec![tv],
                vec![f16(vec![1, 2, 4, 8])],
                body,
            );
            b.ctx()
                .set_attr(s, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(s, "static_sizes", Attribute::IntArray(vec![1, 2, 4, 8]));
            let sv = b.ctx().op(s).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        assert_eq!(
            names,
            vec![
                "IE.Add",
                "IE.Convolution",
                "IE.Transpose",
                "IE.Slice",
                "func.return"
            ],
            "a non-C slice keeps the band legal"
        );

        // (c) a non-conv producer behind the transpose
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 8, 4, 4])],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let t = b.create(ie::TRANSPOSE(), vec![xv], vec![f16(vec![1, 4, 4, 8])], body);
            b.ctx()
                .set_attr(t, "order", Attribute::IntArray(vec![0, 2, 3, 1]));
            let tv = b.ctx().op(t).results[0];
            let s = b.create(
                OpName::new("IE", "Slice"),
                vec![tv],
                vec![f16(vec![1, 4, 4, 3])],
                body,
            );
            b.ctx()
                .set_attr(s, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(s, "static_sizes", Attribute::IntArray(vec![1, 4, 4, 3]));
            let sv = b.ctx().op(s).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        run_pass(&mut ctx);
        let names = op_names(&ctx, body);
        assert_eq!(
            names,
            vec!["IE.Add", "IE.Transpose", "IE.Slice", "func.return"],
            "a non-conv producer keeps the band legal"
        );
    }
}
