//! IE.swap-convert-with-reshape-kind-ops —
//! `dialect/IE/transforms/passes/swap_convert_with_reshape_kind_ops.cpp`
//! (478 l), 1:1. Pipeline position: the LowPrecision head
//! (NPU40XX/dialect/IE/transforms/pipelines.cpp:31), right after
//! swap-fake-quant-with-reshape-and-strided-slice and before
//! align-scales/adjust-non-zero-fake-quant (both option-gated off in
//! the default config).
//!
//! safeRunOnFunc (:459-472) applies three IE.ConvertOp-rooted rewriters
//! greedily (getDefaultGreedyRewriteConfig — maxIterations 10):
//! - `OpSwapConverter` (:104-149) — swaps a one-use Convert with the
//!   reshape-kind op reading it when the convert feeds the network
//!   boundary (u8 dst into a func.return) or reads a block argument;
//! - `PropagateConvertToFuseConverter` (:152-345) — a one-use Convert
//!   whose consumer chain runs through reshape-kind ops AND Gather
//!   (`canPropagateThroughOp`, :57-62) to a second Convert is fused
//!   with it: the middle chain is RETYPED in place to the smaller end's
//!   element type and one of the two converts is rebuilt
//!   (`decidePropagationDirection` :201-224 picks the end with the
//!   smallest element width — `propagateConvertForward` :226-262 keeps
//!   the LAST convert's output type at the FIRST convert's input,
//!   `propagateConvertBackward` :264-298 keeps the FIRST convert's
//!   input type through the chain and rebuilds the tail convert);
//! - `EliminateConvertRoundTripThroughReshapeAndSlice` (:359-457,
//!   benefit 2) — a Convert -> reshape-kind -> Slice+ -> Convert
//!   round-trip collapses: the leading convert and all trailing
//!   converts die, the reshape and slices retype to the original
//!   element.
//!
//! THE DEEPSEEK CARRIER (dump-pinned, ~/.cache/zeolite/refdump/ds-ie/
//! ds51-probe1-BEFORE_AFTER.ir): the attention-mask chain enters this
//! pass as AffineReshape@to/Convert(si64) -> Convert(si64->f16) ->
//! AffineReshape[1,1,1152,1] -> Convert(f16->i8)@pre_gather ->
//! AffineReshape[1152,1] -> Gather; `PropagateConvertToFuseConverter`
//! fires FORWARD (64/16/8 bit — min at the last convert's output),
//! producing the single `Convert(si64->i8)@to/Convert.forward` head and
//! retyping the reshape pair + Gather to i8 — the reference's own
//! IE-exit mask chain (deepseek-genai.ConvertIEToVPUNCE.BEFORE.ir
//! :3124,3222-3226). The pass's other two patterns decline on that
//! chain by construction (the head convert's input is an AffineReshape
//! result, not a block argument; the reshape's user is a Convert, not a
//! Slice).

use crate::vpux::dialect::ie::append_loc_str;
use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::ElemType;
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONVERT: fn() -> OpName = || OpName::new("IE", "Convert");
const GATHER: fn() -> OpName = || OpName::new("IE", "Gather");

/// isReshapeKindOp (:47-53).
fn is_reshape_kind_op(ctx: &IrContext, op: OpId) -> bool {
    let name = &ctx.op(op).name;
    (name.dialect == "IE")
        && matches!(
            name.op.as_str(),
            "AffineReshape" | "DepthToSpace" | "Reshape" | "Squeeze" | "Transpose" | "Unsqueeze"
        )
}

/// canPropagateThroughOp (:57-62) — the reshape-kind set plus Gather.
fn can_propagate_through_op(ctx: &IrContext, op: OpId) -> bool {
    is_reshape_kind_op(ctx, op) || ctx.op(op).name == GATHER()
}

/// The op's single result's single user, if exactly one
/// (mlir Value::hasOneUse + users().begin()).
fn the_one_user(ctx: &IrContext, op: OpId) -> Option<OpId> {
    let result = ctx.op(op).results[0];
    let uses = &ctx.value(result).uses;
    if uses.len() == 1 {
        Some(uses[0].op)
    } else {
        None
    }
}

/// canBeSwapped (:73-76): the convert feeds the network boundary as u8
/// through the swap op, or reads a function argument.
fn can_be_swapped(ctx: &IrContext, orig: OpId, swap_op: OpId) -> bool {
    let dst_u8 = match ctx.get_attr(orig, "dst_elem_type") {
        Some(crate::vpux::ir::Attribute::Str(s)) => s == "u8",
        _ => false,
    };
    let swap_res = ctx.op(swap_op).results[0];
    let feeds_return = ctx
        .value(swap_res)
        .uses
        .first()
        .map(|u| ctx.op(u.op).name == OpName::new("func", "return"))
        .unwrap_or(false);
    let input = ctx.op(orig).operands[0];
    let input_is_arg = matches!(
        ctx.value(input).def,
        crate::vpux::ir::ValueDef::BlockArg { .. }
    );
    (dst_u8 && feeds_return) || input_is_arg
}

/// swapOps (:78-93) — move `orig` (a Convert) below `swap_op`: the new
/// convert reads the swap op's result with orig's dst, the swap op's
/// result retypes to orig's INPUT element, orig's uses rewire onto its
/// own input and orig dies.
fn swap_ops(ctx: &mut IrContext, orig: OpId, swap_op: OpId) {
    let orig_input = ctx.op(orig).operands[0];
    let orig_in_elem = ctx.value(orig_input).ty.elem_type;
    let dst_elem = dst_elem_type(ctx, orig);
    let swap_res = ctx.op(swap_op).results[0];
    // ConvertOp::create at the insertion point AFTER swapOp — the
    // result type is the swap op's result type with the dst element.
    let mut new_ty = ctx.value(swap_res).ty.clone();
    new_ty.elem_type = dst_elem;
    let new_convert = crate::vpux::ir::create_op_at(
        ctx,
        CONVERT(),
        vec![swap_res],
        vec![new_ty],
        ctx.op(orig).loc.clone(),
        crate::vpux::ir::InsertPos::After(swap_op),
    );
    ctx.set_attr(
        new_convert,
        "dst_elem_type",
        crate::vpux::ir::Attribute::Str(dst_elem.name().to_string()),
    );
    let new_res = ctx.op(new_convert).results[0];
    // swapOp->getResult(0).replaceAllUsesExcept(newConvert.getOutput(),
    // {newConvert})
    let users: Vec<OpId> = ctx.value(swap_res).uses.iter().map(|u| u.op).collect();
    for user in users {
        if user == new_convert {
            continue;
        }
        let idx = ctx
            .op(user)
            .operands
            .iter()
            .position(|&v| v == swap_res)
            .unwrap_or(usize::MAX);
        if idx != usize::MAX {
            ctx.set_operand(user, idx, new_res);
        }
    }
    // origOp->replaceAllUsesWith(origOp.getInput()) then the retype +
    // erase
    let orig_res = ctx.op(orig).results[0];
    ctx.replace_all_uses_with(orig_res, orig_input);
    let mut swap_ty = ctx.value(swap_res).ty.clone();
    swap_ty.elem_type = orig_in_elem;
    ctx.values[swap_res.0 as usize].ty = swap_ty;
    ctx.erase_op(orig);
}

/// The ConvertOp's dstElemType attr as the substrate ElemType (the
/// plain-element universe; a quantized dst fails loudly — the
/// propagate/swap patterns read the attr through
/// getElemTypeSize/changeElemType, which the quant dst would need the
/// quant substrate for).
fn dst_elem_type(ctx: &IrContext, op: OpId) -> ElemType {
    match ctx.get_attr(op, "dst_elem_type") {
        Some(crate::vpux::ir::Attribute::Str(s)) => {
            ElemType::from_name(s).unwrap_or_else(|| panic!("IE.Convert dst_elem_type '{s}'"))
        }
        _ => panic!("IE.Convert without dst_elem_type"),
    }
}

/// findLastReshapeKindOp (:95-101) — follow the first user while it
/// stays reshape-kind.
fn find_last_reshape_kind_op(ctx: &IrContext, mut swap_op: OpId) -> OpId {
    while let Some(user) = ctx
        .value(ctx.op(swap_op).results[0])
        .uses
        .first()
        .map(|u| u.op)
    {
        if !is_reshape_kind_op(ctx, user) {
            break;
        }
        swap_op = user;
    }
    swap_op
}

// ---------------------------------------------------------------------------
// OpSwapConverter (:104-149)
// ---------------------------------------------------------------------------

struct OpSwapConverter;

impl RewritePattern for OpSwapConverter {
    fn name(&self) -> &'static str {
        "SwapConvertWithReshapeKindOps::OpSwapConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_convert_with_reshape_kind_ops.cpp:104-149"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONVERT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let Some(swap_op) = the_one_user(rw.ctx, op) else {
            return Ok(false);
        };
        if !is_reshape_kind_op(rw.ctx, swap_op) {
            return Ok(false);
        }
        if can_be_swapped(rw.ctx, op, swap_op) {
            swap_ops(rw.ctx, op, swap_op);
            return Ok(true);
        }
        // Handle intermediate reshape kind ops (:126-136): the chain of
        // reshape-kind ops must end at the func.return.
        let swap_op_loop = swap_op;
        let last = find_last_reshape_kind_op(rw.ctx, swap_op);
        let ends_at_return = rw
            .ctx
            .value(rw.ctx.op(last).results[0])
            .uses
            .first()
            .map(|u| rw.ctx.op(u.op).name == OpName::new("func", "return"))
            .unwrap_or(false);
        if !ends_at_return {
            return Ok(false);
        }
        // Process swap Convert loop for reshape kind ops (:138-143) —
        // the reference's loop body returns on the first iteration.
        if is_reshape_kind_op(rw.ctx, swap_op_loop) {
            swap_ops(rw.ctx, op, swap_op_loop);
            return Ok(true);
        }
        Ok(false)
    }
}

// ---------------------------------------------------------------------------
// PropagateConvertToFuseConverter (:152-345)
// ---------------------------------------------------------------------------

struct PropagateConvertToFuseConverter;

/// The propagation direction (:55, :201-224).
#[derive(PartialEq, Eq)]
enum PropagationDecision {
    NoPropagate,
    PropagateForward,
    PropagateBackward,
}

impl PropagateConvertToFuseConverter {
    /// findPropagationTarget (:176-199) — walk the one-use chain through
    /// the propagatable ops until a Convert shows up.
    fn find_propagation_target(ctx: &IrContext, start: OpId) -> Option<OpId> {
        let mut current = start;
        loop {
            let Some(user) = the_one_user(ctx, current) else {
                return None;
            };
            if can_propagate_through_op(ctx, user) {
                if ctx.op(user).name == GATHER()
                    && ctx.op(user).operands[0] != ctx.op(current).results[0]
                {
                    // No propagation if the current op is not Gather's
                    // data input.
                    return None;
                }
                current = user;
            } else if ctx.op(user).name == CONVERT() {
                return Some(user);
            } else {
                return None;
            }
        }
    }

    /// decidePropagationDirection (:201-224) — the end with the
    /// smallest element width wins (forward keeps the last convert's
    /// output type; backward keeps the first convert's input type).
    fn decide_propagation_direction(
        ctx: &IrContext,
        first: OpId,
        last: OpId,
    ) -> PropagationDecision {
        let first_input_size = ctx
            .value(ctx.op(first).operands[0])
            .ty
            .elem_type
            .bit_width();
        let middle_type_size = ctx.value(ctx.op(first).results[0]).ty.elem_type.bit_width();
        let last_output_size = ctx.value(ctx.op(last).results[0]).ty.elem_type.bit_width();
        if first_input_size == 0 || middle_type_size == 0 || last_output_size == 0 {
            return PropagationDecision::NoPropagate;
        }
        let min = first_input_size.min(middle_type_size).min(last_output_size);
        if min == last_output_size {
            PropagationDecision::PropagateForward
        } else if min == first_input_size {
            PropagationDecision::PropagateBackward
        } else {
            PropagationDecision::NoPropagate
        }
    }

    /// propagateConvertForward (:226-262) — a new convert with the
    /// LAST convert's output element reads the FIRST convert's input,
    /// the middle chain retypes in place, both old converts die.
    fn propagate_forward(ctx: &mut IrContext, first: OpId, last: OpId) {
        // The chain of operations between first and last convert.
        let mut chain: Vec<OpId> = Vec::new();
        let mut current = the_one_user(ctx, first).expect("one-use checked by the caller");
        while current != last {
            chain.push(current);
            current = the_one_user(ctx, current).expect("propagation chain is one-use");
        }
        let target_elem = ctx.value(ctx.op(last).results[0]).ty.elem_type;
        let first_input = ctx.op(first).operands[0];
        // newConvert: firstConvert's loc + ".forward", reading
        // firstConvert's input; the result type is the input type with
        // the target element.
        let mut new_ty = ctx.value(first_input).ty.clone();
        new_ty.elem_type = target_elem;
        let first_loc = ctx.op(first).loc.clone().unwrap_or_default();
        let new_convert = crate::vpux::ir::create_op_at(
            ctx,
            CONVERT(),
            vec![first_input],
            vec![new_ty],
            Some(append_loc_str(&first_loc, "forward")),
            crate::vpux::ir::InsertPos::After(first),
        );
        ctx.set_attr(
            new_convert,
            "dst_elem_type",
            crate::vpux::ir::Attribute::Str(target_elem.name().to_string()),
        );
        let new_res = ctx.op(new_convert).results[0];
        // rewriter.replaceOp(firstConvert, newConvertOp.getOutput())
        let first_res = ctx.op(first).results[0];
        ctx.replace_all_uses_with(first_res, new_res);
        ctx.erase_op(first);
        // Update all intermediate operations.
        let mut current_value = new_res;
        for op in &chain {
            let result = ctx.op(*op).results[0];
            let mut new_ty = ctx.value(result).ty.clone();
            new_ty.elem_type = target_elem;
            ctx.values[result.0 as usize].ty = new_ty;
            ctx.set_operand(*op, 0, current_value);
            current_value = result;
        }
        // rewriter.replaceOp(lastConvert, currentValue)
        let last_res = ctx.op(last).results[0];
        ctx.replace_all_uses_with(last_res, current_value);
        ctx.erase_op(last);
    }

    /// propagateConvertBackward (:264-298) — the middle chain retypes
    /// to the FIRST convert's input element, the first convert is
    /// bypassed, and a new convert with the FIRST convert's dst is
    /// inserted before the last one.
    fn propagate_backward(ctx: &mut IrContext, first: OpId, last: OpId) {
        let mut chain: Vec<OpId> = Vec::new();
        let mut current = the_one_user(ctx, first).expect("one-use checked by the caller");
        while current != last {
            chain.push(current);
            current = the_one_user(ctx, current).expect("propagation chain is one-use");
        }
        let original_elem = ctx.value(ctx.op(first).operands[0]).ty.elem_type;
        // Update all intermediate operations (in-place retypes only).
        for op in &chain {
            let result = ctx.op(*op).results[0];
            let mut new_ty = ctx.value(result).ty.clone();
            new_ty.elem_type = original_elem;
            ctx.values[result.0 as usize].ty = new_ty;
        }
        // newConvert after the last chain op, with firstConvert's dst.
        let last_op = *chain.last().expect("backward needs a middle chain");
        let dst_elem = dst_elem_type(ctx, first);
        let last_op_res = ctx.op(last_op).results[0];
        let mut new_ty = ctx.value(last_op_res).ty.clone();
        new_ty.elem_type = dst_elem;
        let first_loc = ctx.op(first).loc.clone().unwrap_or_default();
        let new_convert = crate::vpux::ir::create_op_at(
            ctx,
            CONVERT(),
            vec![last_op_res],
            vec![new_ty],
            Some(append_loc_str(&first_loc, "backward")),
            crate::vpux::ir::InsertPos::After(last_op),
        );
        ctx.set_attr(
            new_convert,
            "dst_elem_type",
            crate::vpux::ir::Attribute::Str(dst_elem.name().to_string()),
        );
        let new_res = ctx.op(new_convert).results[0];
        // rewriter.replaceOp(firstConvert, firstConvert.getInput())
        let first_res = ctx.op(first).results[0];
        let first_input = ctx.op(first).operands[0];
        ctx.replace_all_uses_with(first_res, first_input);
        ctx.erase_op(first);
        // lastConvert->setOperand(0, newConvertOp.getOutput())
        ctx.set_operand(last, 0, new_res);
    }
}

impl RewritePattern for PropagateConvertToFuseConverter {
    fn name(&self) -> &'static str {
        "SwapConvertWithReshapeKindOps::PropagateConvertToFuseConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_convert_with_reshape_kind_ops.cpp:152-345"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONVERT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let Some(first_user) = the_one_user(rw.ctx, op) else {
            return Ok(false);
        };
        if !can_propagate_through_op(rw.ctx, first_user) {
            return Ok(false);
        }
        if rw.ctx.op(first_user).name == GATHER()
            && rw.ctx.op(first_user).operands[0] != rw.ctx.op(op).results[0]
        {
            return Ok(false);
        }
        let Some(target) = Self::find_propagation_target(rw.ctx, first_user) else {
            return Ok(false);
        };
        if rw.ctx.op(target).name != CONVERT() {
            return Ok(false);
        }
        let last = target;
        match Self::decide_propagation_direction(rw.ctx, op, last) {
            PropagationDecision::PropagateForward => Self::propagate_forward(rw.ctx, op, last),
            PropagationDecision::PropagateBackward => Self::propagate_backward(rw.ctx, op, last),
            PropagationDecision::NoPropagate => return Ok(false),
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// EliminateConvertRoundTripThroughReshapeAndSlice (:359-457, benefit 2)
// ---------------------------------------------------------------------------

struct EliminateConvertRoundTrip;

impl RewritePattern for EliminateConvertRoundTrip {
    fn name(&self) -> &'static str {
        "SwapConvertWithReshapeKindOps::EliminateConvertRoundTripThroughReshapeAndSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_convert_with_reshape_kind_ops.cpp:359-457"
    }
    fn benefit(&self) -> u32 {
        2
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONVERT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // Leading Convert must have exactly one user.
        let Some(reshape_op) = the_one_user(rw.ctx, op) else {
            return Ok(false);
        };
        if !is_reshape_kind_op(rw.ctx, reshape_op) {
            return Ok(false);
        }
        // All users of the reshape-kind op must be SliceOps.
        let reshape_res = rw.ctx.op(reshape_op).results[0];
        let mut slice_ops: Vec<OpId> = Vec::new();
        for u in &rw.ctx.value(reshape_res).uses.clone() {
            if rw.ctx.op(u.op).name != OpName::new("IE", "Slice") {
                return Ok(false);
            }
            slice_ops.push(u.op);
        }
        if slice_ops.is_empty() {
            return Ok(false);
        }
        // Each Slice must have exactly one user: a Convert back to the
        // original type.
        let original_elem = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.elem_type;
        let middle_elem = rw.ctx.value(rw.ctx.op(op).results[0]).ty.elem_type;
        let mut trailing_converts: Vec<OpId> = Vec::new();
        for &slice_op in &slice_ops {
            let slice_res = rw.ctx.op(slice_op).results[0];
            let uses = rw.ctx.value(slice_res).uses.clone();
            if uses.len() != 1 {
                return Ok(false);
            }
            let tail = uses[0].op;
            if rw.ctx.op(tail).name != CONVERT() {
                return Ok(false);
            }
            if dst_elem_type(rw.ctx, tail) != original_elem {
                return Ok(false);
            }
            if rw.ctx.value(rw.ctx.op(tail).operands[0]).ty.elem_type != middle_elem {
                return Ok(false);
            }
            trailing_converts.push(tail);
        }
        // Step 1 & 2: bypass the leading Convert — the reshape reads
        // the convert's input and retypes to the original element.
        let lead_input = rw.ctx.op(op).operands[0];
        rw.ctx.set_operand(reshape_op, 0, lead_input);
        let mut new_ty = rw.ctx.value(reshape_res).ty.clone();
        new_ty.elem_type = original_elem;
        rw.ctx.values[reshape_res.0 as usize].ty = new_ty;
        // Step 3 & 4: each slice retypes to the original element and
        // its trailing convert is replaced by the slice.
        for (i, &slice_op) in slice_ops.iter().enumerate() {
            let slice_res = rw.ctx.op(slice_op).results[0];
            let mut new_ty = rw.ctx.value(slice_res).ty.clone();
            new_ty.elem_type = original_elem;
            rw.ctx.values[slice_res.0 as usize].ty = new_ty;
            let tail = trailing_converts[i];
            let tail_res = rw.ctx.op(tail).results[0];
            rw.ctx.replace_all_uses_with(tail_res, slice_res);
            rw.erase_op(tail);
        }
        // Step 5: erase the now-unused leading Convert.
        rw.erase_op(op);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct SwapConvertWithReshapeKindOpsPass;

impl Pass for SwapConvertWithReshapeKindOpsPass {
    fn name(&self) -> &'static str {
        "IE.swap-convert-with-reshape-kind-ops"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_convert_with_reshape_kind_ops.cpp:28-478 (safeRunOnFunc :459-472)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(OpSwapConverter));
            set.add(Box::new(PropagateConvertToFuseConverter));
            set.add(Box::new(EliminateConvertRoundTrip));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.swap-convert-with-reshape-kind-ops",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const AFFINE_RESHAPE: fn() -> OpName = || OpName::new("IE", "AffineReshape");
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, ValueId};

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
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn convert(
        b: &mut OpBuilder,
        input: ValueId,
        dst: ElemType,
        loc: &str,
        body: crate::vpux::ir::BlockId,
    ) -> OpId {
        let op = b.create(CONVERT(), vec![input], vec![ty(vec![1, 4], dst)], body);
        b.ctx()
            .set_attr(op, "dst_elem_type", Attribute::Str(dst.name().into()));
        b.ctx().op_mut(op).loc = Some(loc.into());
        op
    }

    /// THE DEEPSEEK FORM (ds51-probe1-BEFORE_AFTER.ir, the member
    /// entering swap-convert-with-reshape-kind-ops): the mask chain
    /// Convert(si64->f16) -> AffineReshape -> Convert(f16->i8) fuses
    /// FORWARD — one si64->i8 convert at the ".forward" loc, the
    /// reshape retyped i8 in place.
    #[test]
    fn deepseek_mask_chain_fuses_forward() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (arg, head_ar, c1, _ar, c2) = {
            let arg = ctx.add_block_arg(body, ty(vec![1, 4], ElemType::I64));
            let mut b = OpBuilder::new(&mut ctx);
            // the convert-shape-to-4d product above the head convert (the
            // real member-142 shape: the convert reads the reshape, not
            // the argument — OpSwapConverter's block-argument arm must
            // decline)
            let head_ar = b.create(
                AFFINE_RESHAPE(),
                vec![arg],
                vec![ty(vec![1, 1, 4], ElemType::I64)],
                body,
            );
            b.ctx().set_attr(
                head_ar,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1, 2], vec![3]]),
            );
            b.ctx()
                .set_attr(head_ar, "shape_value", Attribute::IntArray(vec![1, 1, 4]));
            b.ctx().op_mut(head_ar).loc = Some("to/Convert.converted_to_f16.target".into());
            let head_arv = b.ctx().op(head_ar).results[0];
            let c1 = convert(
                &mut b,
                head_arv,
                ElemType::F16,
                "to/Convert.converted_to_f16",
                body,
            );
            let c1v = b.ctx().op(c1).results[0];
            let ar = b.create(
                AFFINE_RESHAPE(),
                vec![c1v],
                vec![ty(vec![4, 1], ElemType::F16)],
                body,
            );
            b.ctx().set_attr(
                ar,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1]]),
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![4, 1]));
            b.ctx().op_mut(ar).loc = Some("index/Reshape_12".into());
            let arv = b.ctx().op(ar).results[0];
            let c2 = convert(
                &mut b,
                arv,
                ElemType::I8,
                "index/Reshape_12.pre_gather",
                body,
            );
            (arg, head_ar, c1, ar, c2)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let c2v = b.ctx().op(c2).results[0];
            let and = b.create(
                OpName::new("IE", "BitwiseAnd"),
                vec![c2v, c2v],
                vec![ty(vec![4, 1], ElemType::I8)],
                body,
            );
            b.ctx()
                .set_attr(and, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let av = b.ctx().op(and).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        SwapConvertWithReshapeKindOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // one convert survives: si64->i8 at the ".forward" loc
        let converts: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == CONVERT())
            .collect();
        assert_eq!(converts.len(), 1);
        let c = converts[0];
        assert_eq!(dst_elem_type(&ctx, c), ElemType::I8);
        assert_eq!(ctx.op(c).operands[0], ctx.op(head_ar).results[0]);
        assert_eq!(
            ctx.op(c).loc.as_deref(),
            Some("to/Convert.converted_to_f16.forward")
        );
        // the middle reshape survived, retyped i8, reading the new
        // convert; the head reshape stays si64
        let ars: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == AFFINE_RESHAPE())
            .collect();
        assert_eq!(ars.len(), 2);
        let mid_ar = ars.into_iter().find(|&o| o != head_ar).unwrap();
        assert_eq!(
            ctx.value(ctx.op(mid_ar).results[0]).ty.elem_type,
            ElemType::I8
        );
        assert_eq!(ctx.op(mid_ar).operands[0], ctx.op(c).results[0]);
        assert_eq!(
            ctx.value(ctx.op(head_ar).results[0]).ty.elem_type,
            ElemType::I64
        );
        assert!(!ctx.op(c1).block.is_some());
        assert!(!ctx.op(c2).block.is_some());
    }

    /// The backward direction (the FIRST convert's input is the
    /// smallest): the chain retypes to the input element and a new
    /// convert appears before the last one.
    #[test]
    fn backward_when_input_is_smallest() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (_arg, head_ar, c1, tr, c2) = {
            let arg = ctx.add_block_arg(body, ty(vec![1, 4], ElemType::I8));
            let mut b = OpBuilder::new(&mut ctx);
            let head_ar = b.create(
                AFFINE_RESHAPE(),
                vec![arg],
                vec![ty(vec![4, 1], ElemType::I8)],
                body,
            );
            b.ctx().set_attr(
                head_ar,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1]]),
            );
            b.ctx()
                .set_attr(head_ar, "shape_value", Attribute::IntArray(vec![4, 1]));
            let head_arv = b.ctx().op(head_ar).results[0];
            let c1 = convert(&mut b, head_arv, ElemType::F32, "head", body);
            let c1v = b.ctx().op(c1).results[0];
            let tr = b.create(
                OpName::new("IE", "Transpose"),
                vec![c1v],
                vec![ty(vec![4, 1], ElemType::F32)],
                body,
            );
            b.ctx().op_mut(tr).loc = Some("mid".into());
            let trv = b.ctx().op(tr).results[0];
            let c2 = convert(&mut b, trv, ElemType::F16, "tail", body);
            (arg, head_ar, c1, tr, c2)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let c2v = b.ctx().op(c2).results[0];
            b.create(OpName::new("func", "return"), vec![c2v], vec![], body);
        }
        SwapConvertWithReshapeKindOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // c1 is bypassed (the transpose reads the head reshape,
        // retyped i8); a new convert with c1's dst sits before the
        // tail convert.
        assert!(!ctx.op(c1).block.is_some());
        assert_eq!(ctx.op(tr).operands[0], ctx.op(head_ar).results[0]);
        assert_eq!(ctx.value(ctx.op(tr).results[0]).ty.elem_type, ElemType::I8);
        // the rebuilt tail convert is ADJACENT to the tail convert
        // (the chain is one Transpose hop), so the driver's shared fold
        // table (the FuseConverts chain fold) collapses them into the
        // single i8->f16 convert at the tail convert's loc.
        let converts: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == CONVERT())
            .collect();
        assert_eq!(converts.len(), 1);
        assert_eq!(dst_elem_type(&ctx, converts[0]), ElemType::F16);
        assert_eq!(ctx.op(converts[0]).operands[0], ctx.op(tr).results[0]);
        let ret = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(ret).operands[0], ctx.op(converts[0]).results[0]);
    }

    /// The Gather hop: Convert(si64->f16) -> AffineReshape -> Gather ->
    /// AffineReshape -> Convert(f16->i8) also fuses forward (Gather is
    /// in canPropagateThroughOp) — the pre-swap-operations pipeline
    /// form.
    #[test]
    fn gather_is_a_propagation_hop() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (arg, head_ar, c1, ar1, g, ar2, c2) = {
            let arg = ctx.add_block_arg(body, ty(vec![1, 4], ElemType::I64));
            let mut b = OpBuilder::new(&mut ctx);
            let head_ar = b.create(
                AFFINE_RESHAPE(),
                vec![arg],
                vec![ty(vec![1, 1, 4], ElemType::I64)],
                body,
            );
            b.ctx().set_attr(
                head_ar,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1, 2], vec![3]]),
            );
            b.ctx()
                .set_attr(head_ar, "shape_value", Attribute::IntArray(vec![1, 1, 4]));
            let head_arv = b.ctx().op(head_ar).results[0];
            let c1 = convert(&mut b, head_arv, ElemType::F16, "head", body);
            let c1v = b.ctx().op(c1).results[0];
            let ar1 = b.create(
                AFFINE_RESHAPE(),
                vec![c1v],
                vec![ty(vec![4, 1], ElemType::F16)],
                body,
            );
            b.ctx().set_attr(
                ar1,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1]]),
            );
            b.ctx()
                .set_attr(ar1, "shape_value", Attribute::IntArray(vec![4, 1]));
            let ar1v = b.ctx().op(ar1).results[0];
            let idx = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![ty(vec![1, 1, 4, 1], ElemType::I32)],
                body,
            );
            let idxv = b.ctx().op(idx).results[0];
            let g = b.create(
                GATHER(),
                vec![ar1v, idxv],
                vec![ty(vec![1, 1, 4, 1], ElemType::F16)],
                body,
            );
            b.ctx().set_attr(
                g,
                "axis_value",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            b.ctx().set_attr(
                g,
                "batch_dims",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            b.ctx().set_attr(
                g,
                "indices_rank",
                Attribute::Int {
                    value: 4,
                    width: 64,
                },
            );
            let gv = b.ctx().op(g).results[0];
            let ar2 = b.create(
                AFFINE_RESHAPE(),
                vec![gv],
                vec![ty(vec![4], ElemType::F16)],
                body,
            );
            b.ctx().set_attr(
                ar2,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1, 2, 3]]),
            );
            b.ctx()
                .set_attr(ar2, "shape_value", Attribute::IntArray(vec![4]));
            let ar2v = b.ctx().op(ar2).results[0];
            let c2 = convert(&mut b, ar2v, ElemType::I8, "tail", body);
            (arg, head_ar, c1, ar1, g, ar2, c2)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let c2v = b.ctx().op(c2).results[0];
            b.create(OpName::new("func", "return"), vec![c2v], vec![], body);
        }
        SwapConvertWithReshapeKindOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let converts: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == CONVERT())
            .collect();
        assert_eq!(converts.len(), 1, "the pair must fuse through the Gather");
        assert_eq!(dst_elem_type(&ctx, converts[0]), ElemType::I8);
        assert_eq!(ctx.op(converts[0]).operands[0], ctx.op(head_ar).results[0]);
        // the whole middle chain retyped i8 in place
        for op in [ar1, g, ar2] {
            assert_eq!(ctx.value(ctx.op(op).results[0]).ty.elem_type, ElemType::I8);
        }
        assert!(!ctx.op(c1).block.is_some());
        assert!(!ctx.op(c2).block.is_some());
    }

    /// The u8-into-return swap (OpSwapConverter's canBeSwapped arm): a
    /// one-use u8 convert feeding a reshape whose result hits the
    /// return moves below the reshape.
    #[test]
    fn u8_convert_into_return_swaps_below_reshape() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (x, c) = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![ty(vec![1, 4], ElemType::F32)],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let c = convert(&mut b, xv, ElemType::U8, "cvt", body);
            let cv = b.ctx().op(c).results[0];
            let ar = b.create(
                AFFINE_RESHAPE(),
                vec![cv],
                vec![ty(vec![4], ElemType::U8)],
                body,
            );
            b.ctx().set_attr(
                ar,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1]]),
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![4]));
            let arv = b.ctx().op(ar).results[0];
            b.create(OpName::new("func", "return"), vec![arv], vec![], body);
            (x, c)
        };
        SwapConvertWithReshapeKindOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the convert moved below the reshape; the reshape retyped to
        // the convert's INPUT element
        let converts: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == CONVERT())
            .collect();
        assert_eq!(converts.len(), 1);
        let ars: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == AFFINE_RESHAPE())
            .collect();
        assert_eq!(ars.len(), 1);
        // the reshape reads x directly and is f32; the convert reads
        // the reshape's result
        assert_eq!(ctx.op(ars[0]).operands[0], ctx.op(x).results[0]);
        assert_eq!(
            ctx.value(ctx.op(ars[0]).results[0]).ty.elem_type,
            ElemType::F32
        );
        assert_eq!(ctx.op(converts[0]).operands[0], ctx.op(ars[0]).results[0]);
        assert!(!ctx.op(c).block.is_some());
    }

    /// The round-trip elimination: Convert(f16->f32) -> reshape ->
    /// Slices -> Convert(f32->f16) each — the leading convert and all
    /// trailing converts die, everything retypes f16.
    #[test]
    fn round_trip_through_reshape_and_slice_dies() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (c, ar, s1, s2, t1, t2) = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![ty(vec![4], ElemType::F16)],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let c = convert(&mut b, xv, ElemType::F32, "lead", body);
            let cv = b.ctx().op(c).results[0];
            let ar = b.create(
                AFFINE_RESHAPE(),
                vec![cv],
                vec![ty(vec![2, 2], ElemType::F32)],
                body,
            );
            b.ctx().set_attr(
                ar,
                "dim_mapping",
                crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![0, 1]]),
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![2, 2]));
            let arv = b.ctx().op(ar).results[0];
            let mk_slice = |b: &mut OpBuilder, off: i64| {
                let s = b.create(
                    OpName::new("IE", "Slice"),
                    vec![arv],
                    vec![ty(vec![1, 2], ElemType::F32)],
                    body,
                );
                b.ctx()
                    .set_attr(s, "static_starts", Attribute::IntArray(vec![off, 0]));
                b.ctx()
                    .set_attr(s, "static_ends", Attribute::IntArray(vec![off + 1, 2]));
                b.ctx()
                    .set_attr(s, "static_strides", Attribute::IntArray(vec![1, 1]));
                s
            };
            let s1 = mk_slice(&mut b, 0);
            let s2 = mk_slice(&mut b, 1);
            let s1v = b.ctx().op(s1).results[0];
            let s2v = b.ctx().op(s2).results[0];
            let t1 = convert(&mut b, s1v, ElemType::F16, "t1", body);
            let t2 = convert(&mut b, s2v, ElemType::F16, "t2", body);
            let t1v = b.ctx().op(t1).results[0];
            let t2v = b.ctx().op(t2).results[0];
            let cat = b.create(
                OpName::new("IE", "Concat"),
                vec![t1v, t2v],
                vec![ty(vec![2, 2], ElemType::F16)],
                body,
            );
            b.ctx().set_attr(
                cat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 1, 0, 1, 2]),
            );
            let catv = b.ctx().op(cat).results[0];
            b.create(OpName::new("func", "return"), vec![catv], vec![], body);
            (c, ar, s1, s2, t1, t2)
        };
        SwapConvertWithReshapeKindOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(!ctx.op(c).block.is_some());
        assert!(!ctx.op(t1).block.is_some());
        assert!(!ctx.op(t2).block.is_some());
        assert_eq!(ctx.value(ctx.op(ar).results[0]).ty.elem_type, ElemType::F16);
        for s in [s1, s2] {
            assert_eq!(ctx.value(ctx.op(s).results[0]).ty.elem_type, ElemType::F16);
        }
        let converts: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == CONVERT())
            .collect();
        assert!(converts.is_empty());
    }
}
