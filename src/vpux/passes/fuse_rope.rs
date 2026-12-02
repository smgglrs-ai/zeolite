//! FuseRoPEPass — 1:1 (corpus-scoped) from
//! `dialect/IE/transforms/passes/fuse_rope.cpp` (member 62 of the
//! DefaultHW IE tail, between ReshapeMatMulInputs:49 and :63).
//!
//! STAGE28-GQA: the decomposed graph's RoPE eltwise chains
//! (deinterleave → [Slice×cos, Slice×sin, −, +, Concat] → reinterleave)
//! RE-FUSE into `IE.RoPE` — the member-132 dump's
//! `IE.RoPE(%Reshape_485, %Unsqueeze_471, %Unsqueeze_472) {PAIRWISE}`
//! form (the golden blob's `builtin_RoPE` SHAVE task). The OUTER
//! deinterleave/reinterleave chains survive (the RoPE operates on the
//! deinterleaved layout — the reference's own form).
//!
//! The corpus arm is `fuseRoPEPairwisePattern` (:321-486, the
//! FuseRoPEConcatPattern): Concat(Subtract(mul, mul), Add(mul, mul))
//! where each mul is (data-slice × trig), the swapped/direct operand
//! orders match, both data slices share the rank-4 parent, and the
//! cos/sin widths are inputW/2 → `IE.RoPE{PAIRWISE}` replaces the
//! Concat. The `fuseRoPEPattern` (:137-287, the FuseRoPEAddPattern —
//! the SPLIT_HALF single-Add form) and the interleaved
//! trailing-reshapes arm are loud on reach (the corpus slices are
//! contiguous halves: strides all 1, so `isInterleavedStridedSlice`
//! (:62-91) declines and the mode is PAIRWISE, exactly the dump).

use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

fn ty_from(ctx: &IrContext, v: ValueId) -> NdType {
    ctx.value(v).ty.clone()
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn elem_of(ctx: &IrContext, v: ValueId) -> ElemType {
    ctx.value(v).ty.elem_type
}

fn is_slice_or_strided_slice(ctx: &IrContext, op: Option<OpId>) -> Option<OpId> {
    let op = op?;
    let n = ctx.op(op).name.to_string();
    if n == "IE.Slice" || n == "IE.StridedSlice" {
        Some(op)
    } else {
        None
    }
}

/// isInterleavedStridedSlice (:62-91): both are StridedSlices with
/// equal strides, stride-2 on the last dim, and last-dim begins {0,1}.
fn is_interleaved_strided_slice(ctx: &IrContext, lhs: OpId, rhs: OpId) -> bool {
    if ctx.op(lhs).name.to_string() != "IE.StridedSlice"
        || ctx.op(rhs).name.to_string() != "IE.StridedSlice"
    {
        return false;
    }
    let arr = |op: OpId, k: &str| -> Option<Vec<i64>> {
        ctx.get_attr(op, k)
            .and_then(|a| a.as_int_array())
            .map(|s| s.to_vec())
    };
    let (Some(lb), Some(rb), Some(ls), Some(rs)) = (
        arr(lhs, "begins"),
        arr(rhs, "begins"),
        arr(lhs, "strides"),
        arr(rhs, "strides"),
    ) else {
        return false;
    };
    if lb.len() != rb.len() || ls.len() != rs.len() || lb.len() != ls.len() || lb.is_empty() {
        return false;
    }
    if ls != rs {
        return false;
    }
    if !ls[..ls.len() - 1].iter().all(|&s| s == 1) {
        return false;
    }
    if ls.last() != Some(&2) {
        return false;
    }
    if lb[..lb.len() - 1] != rb[..rb.len() - 1] {
        return false;
    }
    let (l, r) = (*lb.last().unwrap(), *rb.last().unwrap());
    (l == 0 && r == 1) || (l == 1 && r == 0)
}

/// skipReshapeIfPresent (:125-133): through a single-use
/// Reshape/AffineReshape producer.
fn skip_reshape_if_present(ctx: &IrContext, val: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(val)?;
    let n = ctx.op(def).name.to_string();
    if n != "IE.Reshape" && n != "IE.AffineReshape" {
        return Some(def);
    }
    if ctx.value(val).uses.len() != 1 {
        return None;
    }
    ctx.defining_op(ctx.op(def).operands[0])
}

/// extractMulDataAndTrig (:107-120): the data operand is the one whose
/// producer is a Slice/StridedSlice.
fn extract_mul_data_and_trig(ctx: &IrContext, mul: OpId) -> Option<(ValueId, ValueId)> {
    let (lhs, rhs) = (ctx.op(mul).operands[0], ctx.op(mul).operands[1]);
    let lhs_is_data = is_slice_or_strided_slice(ctx, ctx.defining_op(lhs)).is_some();
    let rhs_is_data = is_slice_or_strided_slice(ctx, ctx.defining_op(rhs)).is_some();
    if lhs_is_data == rhs_is_data {
        return None;
    }
    if lhs_is_data {
        Some((lhs, rhs))
    } else {
        Some((rhs, lhs))
    }
}

/// fuseRoPEPairwisePattern (:321-486) — the corpus arm.
fn fuse_rope_pairwise_pattern(ctx: &mut IrContext, concat: OpId) -> Result<bool, String> {
    let operands = ctx.op(concat).operands.clone();
    if operands.len() != 2 {
        return Ok(false);
    }
    let loc = ctx.op(concat).loc.clone().unwrap_or_default();

    let sub_op = match skip_reshape_if_present(ctx, operands[0]) {
        Some(o) if ctx.op(o).name == OpName::new("IE", "Subtract") => o,
        _ => return Ok(false),
    };
    let add_op = match skip_reshape_if_present(ctx, operands[1]) {
        Some(o) if ctx.op(o).name == OpName::new("IE", "Add") => o,
        _ => return Ok(false),
    };

    let mul_through = |ctx: &IrContext, v: ValueId| -> Option<OpId> {
        let def = skip_reshape_if_present(ctx, v)?;
        if ctx.op(def).name == OpName::new("IE", "Multiply") {
            Some(def)
        } else {
            None
        }
    };
    let (Some(sub_mul_lhs), Some(sub_mul_rhs), Some(add_mul_lhs), Some(add_mul_rhs)) = (
        mul_through(ctx, ctx.op(sub_op).operands[0]),
        mul_through(ctx, ctx.op(sub_op).operands[1]),
        mul_through(ctx, ctx.op(add_op).operands[0]),
        mul_through(ctx, ctx.op(add_op).operands[1]),
    ) else {
        return Ok(false);
    };

    let (Some(sub_lhs), Some(sub_rhs), Some(add_lhs), Some(add_rhs)) = (
        extract_mul_data_and_trig(ctx, sub_mul_lhs),
        extract_mul_data_and_trig(ctx, sub_mul_rhs),
        extract_mul_data_and_trig(ctx, add_mul_lhs),
        extract_mul_data_and_trig(ctx, add_mul_rhs),
    ) else {
        return Ok(false);
    };

    // first = data0*cos - data1*sin; second = data0*sin + data1*cos
    // (:362-366)
    let direct_order = add_lhs.0 == sub_lhs.0
        && add_lhs.1 == sub_rhs.1
        && add_rhs.0 == sub_rhs.0
        && add_rhs.1 == sub_lhs.1;
    let swapped_add_order = add_rhs.0 == sub_lhs.0
        && add_rhs.1 == sub_rhs.1
        && add_lhs.0 == sub_rhs.0
        && add_lhs.1 == sub_lhs.1;
    if !direct_order && !swapped_add_order {
        return Ok(false);
    }

    let lhs_data_def = match is_slice_or_strided_slice(ctx, ctx.defining_op(sub_lhs.0)) {
        Some(o) => o,
        None => return Ok(false),
    };
    let rhs_data_def = match is_slice_or_strided_slice(ctx, ctx.defining_op(sub_rhs.0)) {
        Some(o) => o,
        None => return Ok(false),
    };
    let input = ctx.op(lhs_data_def).operands[0];
    if ctx.op(rhs_data_def).operands[0] != input {
        return Ok(false);
    }
    if shape_of(ctx, input).len() != 4 {
        return Ok(false);
    }

    let is_interleaved = is_interleaved_strided_slice(ctx, lhs_data_def, rhs_data_def);
    if is_interleaved {
        return Err(format!(
            "FuseRoPE at '{loc}': the PAIRWISE_INTERLEAVED arm (the trailing-reshapes \
             rewrite, fuse_rope.cpp:386-401/:476-481) is not translated"
        ));
    }

    // the slice-merge arm (:426-452) — only when the concat type differs
    // from the input type (the slices cut channels too); the corpus
    // halves are width-only (the types match)
    if ty_from(ctx, ctx.op(concat).results[0]) != ty_from(ctx, input) {
        return Err(format!(
            "FuseRoPE at '{loc}': the adjacent-slice merge (tryMergeAdjacentSlices, \
             fuse_rope.cpp:291-318) is not translated"
        ));
    }

    // the H==1 legalRoPEConfigs gate (:239-253) — the corpus input is
    // [1,1,4,128] (H=4): the gate does not apply; H==1 is loud
    let input_shape = shape_of(ctx, input);
    if input_shape[2] == 1 {
        return Err(format!(
            "FuseRoPE at '{loc}': the H==1 legalRoPEConfigs gate (fuse_rope.cpp:239-253, \
             config::getNPUConstraints) is not translated"
        ));
    }

    let input_cos = sub_lhs.1;
    let input_sin = sub_rhs.1;
    let cos_shape = shape_of(ctx, input_cos);
    let sin_shape = shape_of(ctx, input_sin);

    // sin/cos width = inputW/2 (:404-412)
    let input_width = input_shape[3];
    if cos_shape.last() != Some(&(input_width / 2)) || sin_shape.last() != Some(&(input_width / 2))
    {
        return Ok(false);
    }

    // the cos/sin reshape when the shapes differ (:415-420) — the corpus
    // shapes are equal; a mismatch is loud
    if cos_shape != sin_shape {
        return Err(format!(
            "FuseRoPE at '{loc}': the cos_reshape build (fuse_rope.cpp:415-420) is not translated"
        ));
    }

    // IE.RoPE{PAIRWISE} replaces the Concat (:473-486)
    let before = InsertPos::Before(concat);
    let rope = create_op_at(
        ctx,
        OpName::new("IE", "RoPE"),
        vec![input, input_cos, input_sin],
        vec![ty_from(ctx, input)],
        Some(crate::vpux::dialect::ie::append_loc_str(&loc, "rope")),
        before,
    );
    ctx.set_attr(rope, "mode", Attribute::Opaque("Enum(\"PAIRWISE\")".into()));
    let rope_out = ctx.op(rope).results[0];
    let old = ctx.op(concat).results[0];
    ctx.replace_all_uses_with(old, rope_out);
    ctx.erase_op(concat);
    Ok(true)
}

/// getSliceOrStridedSliceOp (:42-51): Slice/StridedSlice pass through;
/// Split marks the interleaved form.
fn get_slice_or_strided_slice_op(
    ctx: &IrContext,
    op: Option<OpId>,
    is_interleaved: &mut bool,
) -> Option<OpId> {
    let op = op?;
    let n = ctx.op(op).name.to_string();
    if n == "IE.Slice" || n == "IE.StridedSlice" {
        return Some(op);
    }
    if n == "IE.Split" {
        *is_interleaved = true;
        return Some(op);
    }
    None
}

/// getRootTensor (:128-135): walk the Slice/StridedSlice chain to the
/// base tensor.
fn get_root_tensor(ctx: &IrContext, mut val: ValueId) -> ValueId {
    while let Some(def) = ctx.defining_op(val) {
        let n = ctx.op(def).name.to_string();
        if (n != "IE.Slice" && n != "IE.StridedSlice") || ctx.op(def).operands.is_empty() {
            break;
        }
        val = ctx.op(def).operands[0];
    }
    val
}

/// fuseRoPEPattern — the FuseRoPEAddPattern (:137-290, the SPLIT_HALF
/// single-Add form). MILE-3 DSIE2: the LLM's qwen-style rotate-half
/// rope chain (Add(q·cos, Concat(−x₂, x₁)·sin)) — the IE-exit census's
/// `IE.RoPE 28` owner at member 31.
fn fuse_rope_add_pattern(ctx: &mut IrContext, add: OpId) -> Result<bool, String> {
    let mut is_interleaved = false;
    let operands = ctx.op(add).operands.clone();
    if operands.len() != 2 {
        return Ok(false);
    }
    let loc = ctx.op(add).loc.clone().unwrap_or_default();

    let mul_op1 =
        match skip_reshape_if_present(ctx, operands[0]).map(|o| (o, ctx.op(o).name.to_string())) {
            Some((o, n)) if n == "IE.Multiply" => o,
            _ => return Ok(false),
        };
    let mul_op2 = match ctx
        .defining_op(operands[1])
        .map(|o| (o, ctx.op(o).name.to_string()))
    {
        Some((o, n)) if n == "IE.Multiply" => o,
        _ => return Ok(false),
    };
    let concat = match skip_reshape_if_present(ctx, ctx.op(mul_op2).operands[0])
        .map(|o| (o, ctx.op(o).name.to_string()))
    {
        Some((o, n)) if n == "IE.Concat" => o,
        _ => return Ok(false),
    };
    if ctx.op(concat).operands.len() != 2 {
        return Ok(false);
    }
    let concat_operands = ctx.op(concat).operands.clone();

    let mul_op3 = match skip_reshape_if_present(ctx, concat_operands[0])
        .map(|o| (o, ctx.op(o).name.to_string()))
    {
        Some((o, n)) if n == "IE.Multiply" => o,
        _ => return Ok(false),
    };
    // (:163-172) — skip the reshape on concat operand 1 only when it
    // leads to a StridedSlice/Slice (the stride-2 pattern)
    let mut concat_input1_op = ctx.defining_op(concat_operands[1]);
    if let Some(op1) = concat_input1_op {
        let n = ctx.op(op1).name.to_string();
        if (n == "IE.AffineReshape" || n == "IE.Reshape")
            && ctx.value(ctx.op(op1).results[0]).uses.len() == 1
        {
            if let Some(underlying) = ctx.defining_op(ctx.op(op1).operands[0]) {
                let un = ctx.op(underlying).name.to_string();
                if un == "IE.StridedSlice" || un == "IE.Slice" {
                    concat_input1_op = Some(underlying);
                }
            }
        }
    }
    let Some(strided_slice_op2) =
        get_slice_or_strided_slice_op(ctx, concat_input1_op, &mut is_interleaved)
    else {
        return Ok(false);
    };
    let Some(strided_slice_op1) = get_slice_or_strided_slice_op(
        ctx,
        skip_reshape_if_present(ctx, ctx.op(mul_op3).operands[0]),
        &mut is_interleaved,
    ) else {
        return Ok(false);
    };
    if !is_interleaved {
        is_interleaved = is_interleaved_strided_slice(ctx, strided_slice_op1, strided_slice_op2);
    }

    let mut input_cos = ctx.op(mul_op1).operands[1];
    let mut input_sin = ctx.op(mul_op2).operands[1];
    let cos_width = *shape_of(ctx, input_cos).last().unwrap();
    let sin_width = *shape_of(ctx, input_sin).last().unwrap();

    // (:183-199) — the canonical RoPE input
    let input = if is_interleaved {
        ctx.op(mul_op1).operands[0]
    } else {
        let slice_parent = ctx.op(strided_slice_op1).operands[0];
        let parent_shape = shape_of(ctx, slice_parent);
        if parent_shape.len() == 4 && *parent_shape.last().unwrap() == cos_width {
            slice_parent
        } else {
            ctx.op(mul_op1).operands[0]
        }
    };

    let input_shape = shape_of(ctx, input);
    if input_shape.len() != 4 {
        return Ok(false);
    }
    // (:203-208) — the width agreement (input == cos == sin)
    let input_width = *input_shape.last().unwrap();
    if input_width != cos_width || input_width != sin_width {
        return Ok(false);
    }
    // (:210-226) — the sin-path slices share the input's root
    if !is_interleaved {
        let sin_root = ctx.op(strided_slice_op1).operands[0];
        if sin_root != ctx.op(strided_slice_op2).operands[0] {
            return Ok(false);
        }
        if get_root_tensor(ctx, input) != get_root_tensor(ctx, sin_root) {
            return Ok(false);
        }
    }
    // (:228-238) — floating-point operands only
    let is_float = |v: ValueId| {
        matches!(
            elem_of(ctx, v),
            crate::vpux::ir::types::ElemType::F16
                | crate::vpux::ir::types::ElemType::F32
                | crate::vpux::ir::types::ElemType::BF16
                | crate::vpux::ir::types::ElemType::F64
        )
    };
    if !is_float(input) || !is_float(input_cos) || !is_float(input_sin) {
        return Ok(false);
    }
    // (:240-258) — the H==1 legalRoPEConfigs gate
    // (config::getDefaultLegalRoPEConfigs, constraints.cpp:17-19)
    const LEGAL_ROPE_CONFIGS: &[(i64, i64)] = &[
        (32, 128),
        (1, 128),
        (40, 128),
        (8, 256),
        (1, 256),
        (4, 256),
        (1, 64),
        (64, 64),
        (16, 128),
        (2, 128),
    ];
    if input_shape[2] == 1 {
        let (channel, width) = (input_shape[1], input_shape[3]);
        if !LEGAL_ROPE_CONFIGS
            .iter()
            .any(|&(c, w)| c == channel && w == width)
        {
            return Ok(false);
        }
    }
    // (:260-266) — the output inherits the input type
    if ty_from(ctx, ctx.op(add).results[0]) != ty_from(ctx, input) {
        return Ok(false);
    }

    // (:276-281) — the cos reshape when the shapes differ
    let cos_shape = shape_of(ctx, input_cos);
    let sin_shape = shape_of(ctx, input_sin);
    if cos_shape != sin_shape {
        let sin_ty = ty_from(ctx, input_sin);
        let reshape = create_op_at(
            ctx,
            OpName::new("IE", "Reshape"),
            vec![input_cos],
            vec![sin_ty],
            Some(crate::vpux::dialect::ie::append_loc_str(
                &loc,
                "cos_reshape",
            )),
            InsertPos::Before(add),
        );
        ctx.set_attr(reshape, "shape", Attribute::IntArray(sin_shape));
        input_cos = ctx.op(reshape).results[0];
    }

    // (:283-287) — IE.RoPE{SPLIT_HALF|INTERLEAVED} replaces the Add
    let mode = if is_interleaved {
        "INTERLEAVED"
    } else {
        "SPLIT_HALF"
    };
    let rope = create_op_at(
        ctx,
        OpName::new("IE", "RoPE"),
        vec![input, input_cos, input_sin],
        vec![ty_from(ctx, input)],
        Some(crate::vpux::dialect::ie::append_loc_str(&loc, "rope")),
        InsertPos::Before(add),
    );
    ctx.set_attr(rope, "mode", Attribute::Opaque(format!("Enum(\"{mode}\")")));
    let rope_out = ctx.op(rope).results[0];
    let old = ctx.op(add).results[0];
    ctx.replace_all_uses_with(old, rope_out);
    ctx.erase_op(add);
    Ok(true)
}

/// FuseRoPEPass — safeRunOnFunc (:558-569): the two patterns over the
/// func (the Add pattern is the LLM graph's own arm — the Concat
/// pattern stays for the gqa corpus).
pub struct FuseRoPEPass;

impl Pass for FuseRoPEPass {
    fn name(&self) -> &'static str {
        "IE.fuse-rope"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/fuse_rope.cpp:32-577"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let body = module.module_block();
        let adds: Vec<OpId> = module
            .walk_block(body)
            .into_iter()
            .filter(|&op| module.op(op).name == OpName::new("IE", "Add"))
            .collect();
        for add in adds {
            fuse_rope_add_pattern(module, add).map_err(|e| PassError {
                pass: "IE.fuse-rope",
                message: e,
            })?;
        }
        let concats: Vec<OpId> = module
            .walk_block(body)
            .into_iter()
            .filter(|&op| module.op(op).name == OpName::new("IE", "Concat"))
            .collect();
        for concat in concats {
            fuse_rope_pairwise_pattern(module, concat).map_err(|e| PassError {
                pass: "IE.fuse-rope",
                message: e,
            })?;
        }
        Ok(())
    }
}
