//! `IE::createConvertSplitConcatToAffineReshapePass` — dialect/IE/
//! transforms/passes/convert_split_concat_to_affinereshape.cpp
//! (135 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block A): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:488, between IE.swap-transpose-concat and
//! IE.convert-branches-concat-to-conv), lit-arbitrated VERBATIM (the
//! reference's own single-case file, 1/1 Pass), and the wave4
//! translated pin flipped 146 -> 147.
//!
//! THE PATTERN (SplitConcatRewriter, :38-98) — the
//! Split-then-Concat round trip that only re-associates dims:
//!
//! ```text
//!            |
//!         SplitOp
//!           | |                                    |
//!         ConcatOp          ->              AffineReshapeOp
//!            |                                     |
//! ```
//!
//! The gates, in the reference's own order:
//!  - the concat's FIRST operand is produced by an IE.Split (:53-56);
//!  - getConcatOpConsumer<IE::ConvolutionOp>(splitOp, false, false)
//!    (:58-61; concat_utils.hpp:31-84 at the both-flags-false
//!    instantiation — every user of the split is the SAME concat);
//!  - the split's output count equals the concat's input count
//!    (:66-68);
//!  - getSplitDimToShape1 (split_utils.cpp:14-27) — the split axis
//!    size IS numSplits (:70-74);
//!  - getConcatDimWithShape1(origOp, true) (concat_utils.cpp:141-180)
//!    — exactly one concat dim, adjustable to an adjacent shape-1 dim
//!    (:76-81);
//!  - getReassociationMap (reshape_utils.cpp:188-193 ->
//!    createReassociationMap :86-165) — the per-input-dim mapping of
//!    input dims onto output dims (:83-88).
//!
//! The product (IE::AffineReshapeOp::create, :90-93): the split's
//! INPUT at the "reshape_in" loc, dim_mapping = the reassociation
//! groups (I64ArrayOfArraysAttr), shape_value = the concat's output
//! shape.
//!
//! THE REASSOCIATION ALGORITHM (createReassociationMap) is the
//! load-bearing translation here — the reference's MinDimension holds
//! a `std::size_t& shapeIdx` that BINDS the loop's inIdx/outIdx, so
//! the do-loop advances the loop index through the struct; the
//! side-enum models the reference. Traced on the lit shape pair
//! ([1,2,120,96,49] -> [1,1,240,96,49]): the both-1 head pairs in
//! dim 0 onto output dims {0,1}, the input-smaller arm consumes in
//! dims {1,2} into out dim 2 (largeDimQuotient 240 -> 120 -> 1, the
//! two [2] groups), then the equal dims pair one-to-one — the
//! CHECKed [[0, 1], [2], [2], [3], [4]].
//!
//! The driver: mlir::applyPatternsGreedily at
//! getDefaultGreedyRewriteConfig (maxIterations=10) — the
//! substrate's drivers::apply_patterns_greedily.

use crate::vpux::dialect::ie::take_op_loc;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");
const SPLIT: fn() -> OpName = || OpName::new("IE", "Split");

/// reshape_utils.cpp:86-165 `createReassociationMap` at the
/// getReassociationMap (:188-193) call site — isExtension=false. The
/// mapping is per-INPUT-dim: group[i] lists the OUTPUT dims that input
/// dim i feeds. `MinDimension::shapeIdx` is a `std::size_t&` binding
/// the caller's inIdx (input-smaller arm) or outIdx (output-smaller
/// arm) — the do-loop's `++shapeIdx` advances the BOUND LOOP INDEX,
/// modeled by the write-back at the increment.
pub(crate) fn get_reassociation_map(in_shape: &[i64], out_shape: &[i64]) -> Option<Vec<Vec<i64>>> {
    /// which loop index MinDimension::shapeIdx binds
    #[derive(Clone, Copy)]
    enum Side {
        In,
        Out,
    }
    let (in_size, out_size) = (in_shape.len(), out_shape.len());
    // mlir::ShapedType::isDynamic — the kDynamic sentinels (< 0)
    let is_dynamic = |d: i64| d < 0;
    // (:47-50) nextDimIsOne
    let next_dim_is_one =
        |shape: &[i64], index: usize| index + 1 < shape.len() && shape[index + 1] == 1;
    // (:52-58) remainDimAreOnes
    let remain_dim_are_ones = |shape: &[i64], index: usize| {
        if index + 1 > shape.len() {
            return false;
        }
        shape[index..].iter().all(|&d| d == 1)
    };
    // (:62-64) isSmallerDim — a dynamic extent ranks above every
    // static one
    let is_smaller_dim = |lhs: i64, rhs: i64| !is_dynamic(lhs) && (is_dynamic(rhs) || lhs < rhs);
    // (:67-77) divideDim — a dynamic extent is divisible only by 1 or
    // another dynamic extent
    let divide_dim = |quotient: i64, dim: i64| -> Option<i64> {
        if dim == 1 {
            return Some(quotient);
        }
        if is_dynamic(dim) {
            return if is_dynamic(quotient) { Some(1) } else { None };
        }
        if is_dynamic(quotient) || quotient % dim != 0 {
            return None;
        }
        Some(quotient / dim)
    };
    // (:22-47) handleConsecutiveOnes — the both-1 run pairing
    fn handle_consecutive_ones(
        in_shape: &[i64],
        out_shape: &[i64],
        start_in: &mut usize,
        start_out: &mut usize,
        vec: &mut [Vec<i64>],
    ) {
        let mut end_in = *start_in;
        while end_in < in_shape.len() && in_shape[end_in] == 1 {
            end_in += 1;
        }
        let mut end_out = *start_out;
        while end_out < out_shape.len() && out_shape[end_out] == 1 {
            end_out += 1;
        }
        while *start_in < end_in && *start_out < end_out {
            vec[*start_in].push(*start_out as i64);
            *start_in += 1;
            *start_out += 1;
        }
        while *start_in < end_in {
            vec[*start_in].push((*start_out - 1) as i64);
            *start_in += 1;
        }
        while *start_out < end_out {
            vec[*start_in - 1].push(*start_out as i64);
            *start_out += 1;
        }
    }
    // (:91-92) — reassociationVec(inSize), the in/out cursors
    let mut vec: Vec<Vec<i64>> = vec![Vec::new(); in_size];
    let (mut in_idx, mut out_idx) = (0usize, 0usize);
    // (:93) — for (; inIdx < inSize && outIdx < outSize; ++inIdx, ++outIdx)
    while in_idx < in_size && out_idx < out_size {
        // (:94-105) — the both-1 pairing (isExtension=false arm)
        if in_shape[in_idx] == 1 && out_shape[out_idx] == 1 {
            handle_consecutive_ones(in_shape, out_shape, &mut in_idx, &mut out_idx, &mut vec);
            if in_idx >= in_size || out_idx >= out_size {
                break;
            }
        }
        // (:113-116) — isInputSmallerDim: the smaller side wins, with
        // an equal dim preferring the side whose NEXT dim is 1
        let is_input_smaller = is_smaller_dim(in_shape[in_idx], out_shape[out_idx])
            || (in_shape[in_idx] == out_shape[out_idx] && next_dim_is_one(in_shape, in_idx));
        // (:118-119) — MinDimension: the SMALLER shape + its bound
        // index; largeDimQuotient = the larger side's dim
        let (smaller_shape, side) = if is_input_smaller {
            (in_shape, Side::In)
        } else {
            (out_shape, Side::Out)
        };
        let mut shape_idx = if is_input_smaller { in_idx } else { out_idx };
        let mut large_dim_quotient = if is_input_smaller {
            out_shape[out_idx]
        } else {
            in_shape[in_idx]
        };
        // (:121-144) — the do-loop
        loop {
            // (:123-126)
            let Some(quotient) = divide_dim(large_dim_quotient, smaller_shape[shape_idx]) else {
                return None;
            };
            // (:128) — reassociationVec[inIdx].push_back(outIdx)
            vec[in_idx].push(out_idx as i64);
            large_dim_quotient = quotient;
            // (:130-142) — the ==1 exit (isExtension=false): exit when
            // the next smaller-shape dim isn't 1, or both next dims
            // are 1
            if large_dim_quotient == 1
                && (!next_dim_is_one(smaller_shape, shape_idx)
                    || (next_dim_is_one(in_shape, in_idx) && next_dim_is_one(out_shape, out_idx)))
            {
                break;
            }
            // (:144) — ++shapeIdx through the bound reference
            shape_idx += 1;
            match side {
                Side::In => in_idx = shape_idx,
                Side::Out => out_idx = shape_idx,
            }
            // (:145) — while (shapeIdx < shape.size())
            if shape_idx >= smaller_shape.len() {
                break;
            }
        }
        // (:93) — the for-increment
        in_idx += 1;
        out_idx += 1;
    }
    // (:126-129) — the scalar-input decline (a rank-0 input keeps the
    // Reshape form; AffineReshape would break AdjustLayouts)
    if in_size == 0 {
        return None;
    }
    // (:131-138) — the trailing output-1s fold into the last input group
    if in_idx == in_size && remain_dim_are_ones(out_shape, out_idx) {
        for out_gap in out_idx..out_size {
            vec[in_size - 1].push(out_gap as i64);
        }
        return Some(vec);
    }
    // (:140-143) — one shape has trailing 1s the other cannot decompose
    if in_idx < in_size || out_idx < out_size {
        return None;
    }
    Some(vec)
}

/// concat_utils.hpp:31-84 `getConcatOpConsumer` at the pass's
/// `<IE::ConvolutionOp>, false, false` instantiation: the
/// requireAffineReshape/requireConvolution arms are compile-time dead,
/// so the gate reduces to "every user of `op` is the SAME IE.Concat".
fn get_concat_op_consumer(ctx: &IrContext, op: OpId) -> Option<OpId> {
    let mut users: Vec<OpId> = Vec::new();
    for &r in &ctx.op(op).results {
        for u in &ctx.value(r).uses {
            users.push(u.op);
        }
    }
    if users.is_empty() {
        return None;
    }
    let mut concat: Option<OpId> = None;
    for u in users {
        if ctx.op(u).name != CONCAT() {
            return None;
        }
        match concat {
            None => concat = Some(u),
            Some(c) if c != u => return None,
            _ => {}
        }
    }
    concat
}

/// split_utils.cpp:14-27 `getSplitDimToShape1` — the split axis dim
/// whose post-split size is 1 (the input dim size equals numSplits).
fn get_split_dim_to_shape1(ctx: &IrContext, split_op: OpId) -> Option<i64> {
    let input_shape = ctx
        .value(ctx.op(split_op).operands[0])
        .ty
        .shape
        .raw()
        .to_vec();
    let axis = ctx
        .get_attr(split_op, "axis_value")
        .and_then(|a| a.as_int())?;
    let num_splits = ctx
        .get_attr(split_op, "num_splits")
        .and_then(|a| a.as_int())?;
    if input_shape.get(axis as usize) != Some(&num_splits) {
        return None;
    }
    Some(axis)
}

/// concat_utils.cpp:141-180 `getConcatDimWithShape1` — exactly one
/// differing dim between the first input and the output, adjustable to
/// an adjacent shape-1 dim of every input. The offset-rows check reads
/// the substrate's FLATTENED static_offsets (the parse-side storage
/// form — one row per input at the input rank).
fn get_concat_dim_with_shape1(
    ctx: &IrContext,
    concat_op: OpId,
    support_adjacent_dims: bool,
) -> Option<Vec<usize>> {
    let inputs = ctx.op(concat_op).operands.clone();
    if inputs.is_empty() {
        return None;
    }
    let in_shape = ctx.value(inputs[0]).ty.shape.raw().to_vec();
    let rank = in_shape.len();
    let flat = ctx
        .get_attr(concat_op, "static_offsets")
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))?;
    // (:143-144) — one offset row per input
    if flat.len() != inputs.len() * rank || rank == 0 {
        return None;
    }
    let out_shape = ctx
        .value(ctx.op(concat_op).results[0])
        .ty
        .shape
        .raw()
        .to_vec();
    // (:150-153) — equal ranks
    if in_shape.len() != out_shape.len() {
        return None;
    }
    // (:155-160) — the differing dims
    let mut concat_dims: Vec<usize> = (0..in_shape.len())
        .filter(|&i| in_shape[i] != out_shape[i])
        .collect();
    if concat_dims.is_empty() || concat_dims.len() > 1 {
        return None;
    }
    // (:162-178) — the adjacent-dim adjustment
    for &input in &inputs {
        let input_shape = ctx.value(input).ty.shape.raw();
        if support_adjacent_dims {
            let mut adjust_dims: Vec<usize> = Vec::new();
            if concat_dims[0] as i64 - 1 > 0 {
                adjust_dims.push(concat_dims[0] - 1);
            }
            if concat_dims[0] + 1 < in_shape.len() {
                adjust_dims.push(concat_dims[0] + 1);
            }
            for dim in adjust_dims {
                if input_shape[dim] == 1 {
                    concat_dims[0] = dim;
                    break;
                }
            }
            if input_shape[concat_dims[0]] != 1 {
                return None;
            }
        }
    }
    Some(concat_dims)
}

/// SplitConcatRewriter (:38-98).
struct SplitConcatRewriter;

impl RewritePattern for SplitConcatRewriter {
    fn name(&self) -> &'static str {
        "ConvertSplitConcatToAffineReshapePass::SplitConcatRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_split_concat_to_affinereshape.cpp:38-98"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONCAT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != CONCAT() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.is_empty() {
            return Ok(false);
        }
        // (:53-56) — the first operand's producer is the Split
        let Some(split_op) = rw
            .ctx
            .defining_op(operands[0])
            .filter(|&d| rw.ctx.op(d).name == SPLIT())
        else {
            return Ok(false);
        };
        // (:58-64) — the consumer gate (every split user is THIS concat;
        // the returned op is a Concat by construction at the
        // both-flags-false instantiation — the reference's own
        // VPUX_THROW_WHEN is the defensive re-check)
        if get_concat_op_consumer(rw.ctx, split_op).is_none() {
            return Ok(false);
        }
        // (:66-68) — the split output count matches the concat input count
        let split_input = rw.ctx.op(split_op).operands[0];
        if rw.ctx.op(split_op).results.len() != operands.len() {
            return Ok(false);
        }
        // (:70-74) — the split dim must split to shape 1
        if get_split_dim_to_shape1(rw.ctx, split_op).is_none() {
            return Ok(false);
        }
        // (:76-81) — the concat dim (or an adjacent shape-1 dim)
        if get_concat_dim_with_shape1(rw.ctx, op, true).is_none() {
            return Ok(false);
        }
        // (:83-88) — the reassociation map
        let orig_output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let in_shape = rw.ctx.value(split_input).ty.shape.raw().to_vec();
        let Some(reassociation_map) = get_reassociation_map(&in_shape, &orig_output_shape) else {
            return Ok(false);
        };
        // (:90-93) — the AffineReshape over the split's INPUT
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let affine_reshape = rw.create_before(
            op,
            OpName::new("IE", "AffineReshape"),
            vec![split_input],
            vec![out_ty],
        );
        rw.ctx.op_mut(affine_reshape).loc = Some(take_op_loc(rw.ctx, op, "reshape_in"));
        // I64ArrayOfArraysAttr — the comma-joined group storage form
        // (the printer re-expands to [[..], [..]])
        rw.ctx.set_attr(
            affine_reshape,
            "dim_mapping",
            Attribute::StrArray(
                reassociation_map
                    .iter()
                    .map(|g| {
                        g.iter()
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .collect(),
            ),
        );
        rw.ctx.set_attr(
            affine_reshape,
            "shape_value",
            Attribute::IntArray(orig_output_shape),
        );
        let affine_reshape_out = rw.ctx.op(affine_reshape).results[0];
        rw.replace_op(op, &[affine_reshape_out]);
        Ok(true)
    }
}

/// ConvertSplitConcatToAffineReshapePass (:104-125).
pub struct ConvertSplitConcatToAffineReshapePass;

impl Pass for ConvertSplitConcatToAffineReshapePass {
    fn name(&self) -> &'static str {
        "IE.convert-split-concat-to-affinereshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_split_concat_to_affinereshape.cpp:104-135 + pipelines.cpp:488"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(SplitConcatRewriter));
            // (:122) — mlir::applyPatternsGreedily at
            // getDefaultGreedyRewriteConfig (maxIterations=10)
            apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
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
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder, ValueId};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build_val(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        body: BlockId,
    ) -> ValueId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(name, operands, vec![t], body);
        ctx.op(op).results[0]
    }

    /// The lit shape pair traced in the module doc: the mapping the
    /// reference CHECKs — [[0, 1], [2], [2], [3], [4]].
    #[test]
    fn reassociation_map_lit_shapes() {
        let map = get_reassociation_map(&[1, 2, 120, 96, 49], &[1, 1, 240, 96, 49]).unwrap();
        assert_eq!(map, vec![vec![0, 1], vec![2], vec![2], vec![3], vec![4]]);
    }

    /// The trailing-1s fold (:131-138): the output's trailing 1s fold
    /// into the LAST input group (the reference's own
    /// [[0], [1], [2]] -> [[0], [1], [2, 3]] case shape).
    #[test]
    fn reassociation_map_trailing_ones() {
        let map = get_reassociation_map(&[2, 2], &[4, 1, 1]).unwrap();
        assert_eq!(map, vec![vec![0], vec![0, 1, 2]]);
        // the 1 absorbed mid-walk (out [6, 4, 1]): the last input dim
        // feeds BOTH the 4 and the trailing 1
        let map = get_reassociation_map(&[2, 3, 4], &[6, 4, 1]).unwrap();
        assert_eq!(map, vec![vec![0], vec![0], vec![1, 2]]);
    }

    /// The indivisible decline (:123-126).
    #[test]
    fn reassociation_map_indivisible() {
        assert!(get_reassociation_map(&[2, 5], &[3, 10]).is_none());
    }

    /// @ConvertSplitConcatToAffineReshape — the full conversion: the
    /// Concat becomes an AffineReshape over the split's input, the
    /// split/concat pair dies.
    #[test]
    fn test_convert() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 2, 120, 96, 49], ElemType::F16),
            body,
        );
        let split = {
            let mut b = OpBuilder::new(&mut ctx);
            let split = b.create(
                SPLIT(),
                vec![input],
                vec![
                    ty(vec![1, 1, 120, 96, 49], ElemType::F16),
                    ty(vec![1, 1, 120, 96, 49], ElemType::F16),
                ],
                body,
            );
            ctx.set_attr(
                split,
                "axis_value",
                Attribute::Int {
                    value: 1,
                    width: 64,
                },
            );
            ctx.set_attr(
                split,
                "num_splits",
                Attribute::Int {
                    value: 2,
                    width: 64,
                },
            );
            split
        };
        let (s0, s1) = (ctx.op(split).results[0], ctx.op(split).results[1]);
        let concat = {
            let mut b = OpBuilder::new(&mut ctx);
            let concat = b.create(
                CONCAT(),
                vec![s0, s1],
                vec![ty(vec![1, 1, 240, 96, 49], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![
                    0, 0, 0, 0, 0, // row 0
                    0, 0, 120, 0, 0, // row 1
                ]),
            );
            concat
        };
        let out = ctx.op(concat).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSplitConcatToAffineReshapePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == CONCAT()));
        assert!(!ops.iter().any(|&o| ctx.op(o).name == SPLIT()));
        let ars: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "AffineReshape"))
            .collect();
        assert_eq!(ars.len(), 1);
        // the AR reads the split's INPUT
        assert_eq!(ctx.op(ars[0]).operands, vec![input]);
        // dim_mapping + shape_value
        assert_eq!(
            ctx.get_attr(ars[0], "dim_mapping"),
            Some(&Attribute::StrArray(vec![
                "0,1".to_string(),
                "2".to_string(),
                "2".to_string(),
                "3".to_string(),
                "4".to_string(),
            ]))
        );
        assert_eq!(
            ctx.get_attr(ars[0], "shape_value"),
            Some(&Attribute::IntArray(vec![1, 1, 240, 96, 49]))
        );
        // the AR feeds the return
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(ret).operands, vec![ctx.op(ars[0]).results[0]]);
    }

    /// A split consumed by TWO different ops declines (the
    /// getConcatOpConsumer gate).
    #[test]
    fn test_decline_multi_user_split() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 2, 4, 4, 4], ElemType::F16),
            body,
        );
        let split = {
            let mut b = OpBuilder::new(&mut ctx);
            let split = b.create(
                SPLIT(),
                vec![input],
                vec![
                    ty(vec![1, 1, 4, 4, 4], ElemType::F16),
                    ty(vec![1, 1, 4, 4, 4], ElemType::F16),
                ],
                body,
            );
            ctx.set_attr(
                split,
                "axis_value",
                Attribute::Int {
                    value: 1,
                    width: 64,
                },
            );
            ctx.set_attr(
                split,
                "num_splits",
                Attribute::Int {
                    value: 2,
                    width: 64,
                },
            );
            split
        };
        let (s0, s1) = (ctx.op(split).results[0], ctx.op(split).results[1]);
        let concat = {
            let mut b = OpBuilder::new(&mut ctx);
            let concat = b.create(
                CONCAT(),
                vec![s0, s1],
                vec![ty(vec![1, 1, 8, 4, 4], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 0, 0, 0, 4, 0, 0]),
            );
            concat
        };
        // the second user: the split's first output also feeds a ReLU
        let extra = build_val(
            &mut ctx,
            OpName::new("IE", "ReLU"),
            vec![s0],
            ty(vec![1, 1, 4, 4, 4], ElemType::F16),
            body,
        );
        let out = ctx.op(concat).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(
            OpName::new("func", "return"),
            vec![out, extra],
            vec![],
            body,
        );
        ConvertSplitConcatToAffineReshapePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == concat));
    }

    /// A split whose axis does NOT split to shape 1 declines.
    #[test]
    fn test_decline_non_shape1_split() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 4, 4, 4, 4], ElemType::F16),
            body,
        );
        let split = {
            let mut b = OpBuilder::new(&mut ctx);
            let split = b.create(
                SPLIT(),
                vec![input],
                vec![
                    ty(vec![1, 2, 4, 4, 4], ElemType::F16),
                    ty(vec![1, 2, 4, 4, 4], ElemType::F16),
                ],
                body,
            );
            // axis 1 size 4 != numSplits 2
            ctx.set_attr(
                split,
                "axis_value",
                Attribute::Int {
                    value: 1,
                    width: 64,
                },
            );
            ctx.set_attr(
                split,
                "num_splits",
                Attribute::Int {
                    value: 2,
                    width: 64,
                },
            );
            split
        };
        let (s0, s1) = (ctx.op(split).results[0], ctx.op(split).results[1]);
        let concat = {
            let mut b = OpBuilder::new(&mut ctx);
            let concat = b.create(
                CONCAT(),
                vec![s0, s1],
                vec![ty(vec![1, 4, 4, 4, 4], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 0, 0, 2, 0, 0, 0]),
            );
            concat
        };
        let out = ctx.op(concat).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSplitConcatToAffineReshapePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == concat));
    }
}
