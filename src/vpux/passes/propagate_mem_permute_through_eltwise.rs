//! IE.propagate-mem-permute-through-eltwise 1:1
//! (dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp,
//! 1281 l — MemPermutePositioning:12, pipelines.cpp:322, option default
//! TRUE).
//!
//! THE PATTERNS (safeRunOnFunc :1263-1278 — one greedy apply over eight
//! rewriters + the PermuteCast/MemPermute canonicalization patterns):
//!
//! - `OptimizeEltwise` (:349-505): the tail MemPermute of
//!   MP → [SC] → Add → [SC] → [QC] → MP propagates ABOVE the Add
//!   (both branches get MP → SC → LayoutCast chains; VPU NCE.Eltwise is
//!   layout-agnostic but the DPU needs the NHWC LayoutCasts).
//! - `OptimizeShapeCastedEltwise` (:507-690): the same chain when the
//!   permuted mem shape is CHANNEL-ALIGNED — the ShapeCasts become
//!   PermuteCasts (MP → MP → PC → Add → PC → [QC]).
//! - `OptimizeEltwiseSequence` (:1092-1236): the tail MemPermute
//!   propagates through a whole SEQUENCE of eltwise ops.
//! - `SwapMemPermuteWithSoftmax` (:765-821): MP over SoftMax over an
//!   eltwise-feeding chain swaps above the SoftMax.
//! - `ExtractODUPermuteFromAdd` (:828-877): an Add whose output layout
//!   differs from its input layout extracts the ODU permute as a real
//!   MemPermute.
//! - `ExtractODUPermuteFromEltwiseViewOps` (:879-977): repositions the
//!   output MP of an NHWC eltwise exposed through pure view ops.
//! - `OptimizeIdentityPool<AvgPool/MaxPool>` (:979-1077): the identity
//!   pool between two MemPermutes is bypassed.
//!
//! DSIE WALK STATE: the reference fires here (:322, −28 PC,
//! −26 SC after its own :315 chain); our translation fires the
//! same members (the MPE band's +84 LayoutCast / +56 PC / −56 MP
//! class, pinned on the DS walk). The unit tests pin the semantics
//! from the reference's own lit table (tests/lit/NPU/dialect/IE/
//! passes/propagate_mem_permute_through_eltwise.mlir).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::canonicalizer::{
    FuseMemPermAndPermCast, FuseMemPermutes, FusePermCastAndMemPerm, FusePermuteCasts,
    MemPermuteConvertToPermuteCast,
};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::move_permute_post_eltwise::has_multi_branches;
use crate::vpux::passes::propagate_mem_permute_through_softmax::{
    create_mem_permute, mem_permute_dst_order, mem_permute_mem_perm,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The per-axis quant-gate fidelity note (the compiler-followups
/// round): the pass's five quant declines (:402/:550/:812/:1021/:1186)
/// are PER-AXIS only in the reference (`dyn_cast<
/// UniformQuantizedPerAxisType>`) — the per-tensor `Uniform` form
/// passes (the lit table's @ConvertPermuteAddWithQuantizeCast fires on
/// a per-tensor !qElemType output). The gates here match that
/// (`NdType::is_per_axis_quantized`); every gated graph carries only
/// per-axis-quantized or unquantized eltwise outputs at this member,
/// so the narrowing is blob-neutral on all of them.
pub const PROPAGATE_MEM_PERMUTE_THROUGH_ELTWISE_GAPS: &[&str] = &[
    "OptimizeEltwiseSequence's createOrFold identity PermuteCasts fold AT CREATION in the reference (:1191-1197); this substrate creates them and the driver's fold sweep removes them — the end states converge, the mid-round intermediate differs (recorded)",
];

// ---------------------------------------------------------------------------
// The shared chain walkers (:39-137)
// ---------------------------------------------------------------------------

/// :39-70 `getSourcePermuteLikeOp` — the MemPermute/PermuteQuantize
/// dominating `add_input`, through single-branch ShapeCast/PermuteCast/
/// QuantizeCast chains.
fn get_source_permute_like_op(ctx: &IrContext, add_input: ValueId) -> Option<OpId> {
    let mut parent_op = ctx.defining_op(add_input);
    while let Some(parent) = parent_op {
        let name = ctx.op(parent).name.op.as_str();
        if name == "MemPermute" || name == "PermuteQuantize" {
            return Some(parent);
        } else if name == "ShapeCast" {
            if has_multi_branches(ctx, Some(parent)) {
                return None;
            }
            parent_op = ctx.defining_op(ctx.op(parent).operands[0]);
        } else if name == "PermuteCast" {
            if has_multi_branches(ctx, Some(parent)) {
                return None;
            }
            parent_op = ctx.defining_op(ctx.op(parent).operands[0]);
        } else if name == "QuantizeCast" {
            if has_multi_branches(ctx, Some(parent)) {
                return None;
            }
            parent_op = ctx.defining_op(ctx.op(parent).operands[0]);
        } else {
            return None;
        }
    }
    None
}

/// :72-88 `isPermuteLikeDirectlyReachable` — the PermuteLike is reached
/// through ShapeCast ops only (no PermuteCast/QuantizeCast between).
fn is_permute_like_directly_reachable(
    ctx: &IrContext,
    add_input: ValueId,
    perm_like_op: OpId,
) -> bool {
    let mut parent_op = ctx.defining_op(add_input);
    while let Some(parent) = parent_op {
        if parent == perm_like_op {
            return true;
        }
        if ctx.op(parent).name.op == "ShapeCast" {
            parent_op = ctx.defining_op(ctx.op(parent).operands[0]);
            continue;
        }
        return false;
    }
    false
}

/// :90-92 `isNceEltwiseOp`.
fn is_nce_eltwise_op(ctx: &IrContext, op: OpId) -> bool {
    matches!(ctx.op(op).name.op.as_str(), "Add" | "Multiply" | "Subtract")
}

/// :94-121 `getEltwiseOp` — the eltwise above the MemPermute's input,
/// through single-branch QuantizeCast/ShapeCast chains.
fn get_eltwise_op(ctx: &IrContext, permute_input: ValueId) -> Option<OpId> {
    let mut parent_op = ctx.defining_op(permute_input);
    while let Some(parent) = parent_op {
        if is_nce_eltwise_op(ctx, parent) {
            return Some(parent);
        }
        let name = ctx.op(parent).name.op.as_str();
        if name == "QuantizeCast" || name == "ShapeCast" {
            if has_multi_branches(ctx, Some(parent)) {
                return None;
            }
            parent_op = ctx.defining_op(ctx.op(parent).operands[0]);
        } else {
            return None;
        }
    }
    None
}

/// :123-139 `isEltwiseOpWithLegalShapeCastNumber` — all three
/// (input1, input2, output) ShapeCasts or none.
fn is_eltwise_op_with_legal_shape_cast_number(ctx: &IrContext, eltwise_op: OpId) -> bool {
    let od = ctx.op(eltwise_op);
    let mut shape_cast_numb = 0;
    for &input in &od.operands {
        if let Some(def) = ctx.defining_op(input) {
            if ctx.op(def).name.op == "ShapeCast" {
                shape_cast_numb += 1;
            }
        }
    }
    let out = od.results[0];
    if let Some(&first_user) = ctx.users(out).first() {
        if ctx.op(first_user).name.op == "ShapeCast" {
            shape_cast_numb += 1;
        }
    }
    shape_cast_numb == 0 || shape_cast_numb == 3
}

/// :141-153 `hasInputWithMultiUseMemPermute`.
fn has_input_with_multi_use_mem_permute(ctx: &IrContext, eltwise_op: OpId) -> bool {
    for &input in &ctx.op(eltwise_op).operands {
        if let Some(def) = ctx.defining_op(input) {
            if ctx.op(def).name.op == "MemPermute" && ctx.users(input).len() != 1 {
                return true;
            }
        }
    }
    false
}

/// :155-164 `createNewEltwiseOp` — the cloned eltwise over the new
/// inputs, loc extended "new_eltwise".
fn create_new_eltwise_op(
    rw: &mut PatternRewriter,
    input1: ValueId,
    input2: ValueId,
    eltwise_op: OpId,
) -> ValueId {
    let od = rw.ctx.op(eltwise_op);
    let name = od.name.clone();
    let attrs = od.attrs.clone();
    let loc = format!("{}.new_eltwise", od.loc.clone().unwrap_or_default());
    // vpux::inferReturnTypes(SHAPE): the eltwise result shape is the
    // broadcast of the two inputs (the eltwise ops' own inferType)
    let in1 = rw.ctx.value(input1).ty.clone();
    let in2 = rw.ctx.value(input2).ty.clone();
    let out_shape = broadcast_shape(in1.shape.raw(), in2.shape.raw())
        .unwrap_or_else(|| in1.shape.raw().to_vec());
    let mut out_ty = rw.ctx.value(rw.ctx.op(eltwise_op).results[0]).ty.clone();
    out_ty.shape = crate::vpux::ir::types::Shape(out_shape);
    let new = rw.create_before(eltwise_op, name, vec![input1, input2], vec![out_ty]);
    rw.ctx.op_mut(new).loc = Some(loc);
    for (k, v) in attrs {
        rw.ctx.set_attr(new, &k, v);
    }
    rw.ctx.op(new).results[0]
}

/// IE::broadcastEltwiseShape's NUMPY arm (shape_infer.cpp:26-57) — the
/// right-aligned numpy broadcast (the NONE arm's callers pre-check
/// equality).
fn broadcast_shape(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let da = if i >= rank - a.len() {
            a[i - (rank - a.len())]
        } else {
            1
        };
        let db = if i >= rank - b.len() {
            b[i - (rank - b.len())]
        } else {
            1
        };
        if da == db {
            out.push(da);
        } else if da == 1 {
            out.push(db);
        } else if db == 1 {
            out.push(da);
        } else {
            return None;
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// The PermuteQuantize fold gates (:166-197)
// ---------------------------------------------------------------------------

/// :166-185 `canBeFolded`.
#[allow(dead_code)]
fn can_be_folded(
    ctx: &IrContext,
    permute_quantize_op: OpId,
    mem_perm: &DimsOrder,
    permute_output_type: &NdType,
) -> bool {
    let out_ty = ctx.value(ctx.op(permute_quantize_op).results[0]).ty.clone();
    if out_ty.is_quantized() {
        return false;
    }
    let Some(prev_mem_perm) = mem_permute_mem_perm(ctx, permute_quantize_op) else {
        return false;
    };
    let new_mem_perm = compose_perms(mem_perm, &prev_mem_perm);
    if !new_mem_perm.is_identity() {
        return false;
    }
    let in_ty = ctx
        .value(ctx.op(permute_quantize_op).operands[0])
        .ty
        .clone();
    // inType == permuteOutputType.changeElemType(inElemType)
    let mut expected = permute_output_type.clone();
    expected.elem_type = in_ty.elem_type;
    in_ty == expected
}

/// :187-197 `canBeFusedIntoPermuteCast`.
fn can_be_fused_into_permute_cast(
    ctx: &IrContext,
    permute_quantize_op: OpId,
    mem_perm: &DimsOrder,
) -> bool {
    let input = ctx.op(permute_quantize_op).operands[0];
    let in_ty = ctx.value(input).ty.clone();
    let in_mem_shape = in_ty.mem_shape();
    let Some(prev_mem_perm) = mem_permute_mem_perm(ctx, permute_quantize_op) else {
        return false;
    };
    let composed = compose_perms(mem_perm, &prev_mem_perm);
    let perm: Vec<i64> = (0..composed.num_dims())
        .map(|i| composed.dim_at(i).unwrap().0)
        .collect();
    crate::vpux::passes::canonicalizer::is_trivial_permute(&in_mem_shape, &perm)
}

/// :199-210 `BranchInfo` + `classifyBranch`.
struct BranchInfo {
    in_permutation_op: Option<OpId>,
    directly_reachable: bool,
}

fn classify_branch(ctx: &IrContext, branch_input: ValueId) -> BranchInfo {
    let op = get_source_permute_like_op(ctx, branch_input);
    BranchInfo {
        directly_reachable: op.is_some()
            && is_permute_like_directly_reachable(ctx, branch_input, op.unwrap()),
        in_permutation_op: op,
    }
}

/// :212-249 `isSupportedMemPermute` (the map form).
fn is_supported_mem_permute(
    ctx: &IrContext,
    mem_perm: &DimsOrder,
    permute_out_type: &NdType,
    eltwise_op: OpId,
) -> bool {
    let mut count_in_permutation_op = 0i64;
    for &add_input in &ctx.op(eltwise_op).operands {
        let info = classify_branch(ctx, add_input);
        if let Some(in_perm) = info.in_permutation_op {
            if info.directly_reachable && ctx.op(in_perm).name.op == "PermuteQuantize" {
                if !can_be_folded(ctx, in_perm, mem_perm, permute_out_type)
                    && !can_be_fused_into_permute_cast(ctx, in_perm, mem_perm)
                {
                    return false;
                }
            }
            count_in_permutation_op += 1;
        }
    }
    count_in_permutation_op >= 1
}

/// :251-259 `isSupportedMemPermute` (the op form) — the eltwise result
/// must be single-use.
fn is_supported_mem_permute_op(ctx: &IrContext, mem_permute_op: OpId, eltwise_op: OpId) -> bool {
    let out = ctx.op(mem_permute_op).results[0];
    if ctx.users(out).len() != 1 {
        return false;
    }
    let mem_perm = mem_permute_mem_perm(ctx, mem_permute_op).expect("mem_perm");
    let ty = ctx.value(out).ty.clone();
    is_supported_mem_permute(ctx, &mem_perm, &ty, eltwise_op)
}

/// :261-299 `getNewAlignedShapeForPermuteCast` — the permuted mem
/// shapes the eltwise would run in, when every input's last mem dim and
/// the output's are channel-aligned.
fn get_new_aligned_shape_for_permute_cast(
    ctx: &IrContext,
    eltwise_op: OpId,
    mem_perm: &DimsOrder,
    mem_perm_out_type: &NdType,
) -> Option<Vec<Vec<i64>>> {
    let mut alignment = 1i64;
    if let Some(a) = ctx.get_attr(eltwise_op, "input_channel_alignment") {
        if let Some(v) = a.as_int() {
            alignment = v;
        }
    } else {
        // the AlignedChannelsOpInterface model (the f16 NCE eltwise 16)
        let elem = ctx.value(ctx.op(eltwise_op).results[0]).ty.elem_type;
        alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&elem);
    }
    let mut new_aligned_shape = Vec::new();
    for &operand in &ctx.op(eltwise_op).operands {
        let shape_cast_op = ctx
            .defining_op(operand)
            .filter(|&d| ctx.op(d).name.op == "ShapeCast");
        let mem_permute_input = match shape_cast_op {
            Some(sc) => ctx.op(sc).operands[0],
            None => operand,
        };
        let out_ty = ctx.value(mem_permute_input).ty.clone();
        let mem_shape = out_ty.mem_shape();
        let new_in_eltwise_mem_shape = apply_perm(&mem_shape, mem_perm);
        if new_in_eltwise_mem_shape.last().copied().unwrap_or(1) % alignment != 0 {
            return None;
        }
        new_aligned_shape.push(
            out_ty
                .order
                .to_logical_order(&new_in_eltwise_mem_shape)
                .raw()
                .to_vec(),
        );
    }
    let mem_perm_out_mem_shape = mem_perm_out_type.mem_shape();
    if mem_perm_out_mem_shape.last().copied().unwrap_or(1) % alignment != 0 {
        return None;
    }
    let out_order = ctx.value(ctx.op(eltwise_op).results[0]).ty.order;
    new_aligned_shape.push(
        out_order
            .to_logical_order(&mem_perm_out_mem_shape)
            .raw()
            .to_vec(),
    );
    Some(new_aligned_shape)
}

/// applyPerm(memShape, memPerm) — utils/permute_utils.hpp:16-31.
fn apply_perm(mem_shape: &[i64], mem_perm: &DimsOrder) -> Vec<i64> {
    (0..mem_shape.len())
        .map(|i| mem_shape[mem_perm.dim_at(i).unwrap().0 as usize])
        .collect()
}

/// :301-352 `processNonPermuteBranch` — the branch without a directly
/// reachable PermuteLike gets the MemPermute CLONED onto it.
fn process_non_permute_branch(
    rw: &mut PatternRewriter,
    mem_permute_op: OpId,
    input: ValueId,
    idx: usize,
    new_aligned_shape: Option<&Vec<Vec<i64>>>,
) -> ValueId {
    let add_in_order = rw.ctx.value(input).ty.order;
    let shape_cast_op = rw
        .ctx
        .defining_op(input)
        .filter(|&d| rw.ctx.op(d).name.op == "ShapeCast");
    let mem_permute_input = match shape_cast_op {
        Some(sc) => rw.ctx.op(sc).operands[0],
        None => input,
    };
    let base_loc = rw.ctx.op(mem_permute_op).loc.clone().unwrap_or_default();
    let dst_order = mem_permute_dst_order(rw.ctx, mem_permute_op).expect("dst_order");
    let mem_perm = mem_permute_mem_perm(rw.ctx, mem_permute_op).expect("mem_perm");
    let new_mp = create_mem_permute(
        rw,
        mem_permute_op,
        &format!("{base_loc}.mem_permute_{idx}"),
        mem_permute_input,
        &dst_order,
        &mem_perm,
    );
    let new_mp_out = rw.ctx.op(new_mp).results[0];
    if new_aligned_shape.is_some() {
        // the aligned form: a PermuteCast with the IDENTITY mem_perm
        // back to the add's input order
        let dim_order = rw.ctx.value(input).ty.order;
        let pc = create_permute_cast_op(
            rw,
            mem_permute_op,
            &format!("{base_loc}.permute_cast_{idx}"),
            new_mp_out,
            &dim_order,
            &DimsOrder::from_num_dims(dim_order.num_dims()),
        );
        return rw.ctx.op(pc).results[0];
    }
    // the unaligned form: LayoutCast to the add's input order, then the
    // ShapeCast back to the add's input shape
    let lcast = create_layout_cast_op(
        rw,
        mem_permute_op,
        &format!("{base_loc}.in_layout_cast_{idx}"),
        new_mp_out,
        &add_in_order,
    );
    let lcast_out = rw.ctx.op(lcast).results[0];
    let add_in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let sc = create_shape_cast_op(
        rw,
        mem_permute_op,
        &format!("{base_loc}.in_shape_cast_{idx}"),
        lcast_out,
        &add_in_shape,
    );
    sc
}

/// :354-374 `canFuseAfterInsertion` + `validateBranchFusion`.
fn can_fuse_after_insertion(ctx: &IrContext, upstream_op: OpId) -> bool {
    if ctx.op(upstream_op).name.op != "MemPermute" {
        return true;
    }
    let out = ctx.op(upstream_op).results[0];
    if ctx.users(out).len() <= 1 {
        return true;
    }
    ctx.users(out)
        .iter()
        .all(|&u| ctx.op(u).name.op == "MemPermute")
}

// ---------------------------------------------------------------------------
// The small op builders (substrate forms)
// ---------------------------------------------------------------------------

fn compose_perms(outer: &DimsOrder, inner: &DimsOrder) -> DimsOrder {
    let total: Vec<Dim> = (0..outer.num_dims())
        .map(|i| inner.dim_at(outer.dim_at(i).unwrap().0 as usize).unwrap())
        .collect();
    DimsOrder::from_permutation(&total).expect("compose")
}

fn perm_attr_string(order: &DimsOrder) -> String {
    format!(
        "[{}]",
        order
            .to_permutation()
            .iter()
            .map(|d| d.0.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// IE::MemPermuteOp::create (already shared) — see the softmax module.

/// IE::PermuteCastOp::create before `anchor`.
fn create_permute_cast_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: &DimsOrder,
    mem_perm: &DimsOrder,
) -> OpId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_mem = apply_perm(&in_ty.mem_shape(), mem_perm);
    let out_shape = dst_order.to_logical_order(&out_mem);
    let mut out_ty = in_ty;
    out_ty.shape = out_shape;
    out_ty.order = *dst_order;
    let new = rw.create_before(anchor, ie::PERMUTE_CAST(), vec![input], vec![out_ty]);
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        new,
        "dst_order",
        Attribute::Opaque(ie::order_attr_str(dst_order)),
    );
    rw.ctx.set_attr(
        new,
        "mem_perm",
        Attribute::Opaque(perm_attr_string(mem_perm)),
    );
    new
}

/// IE::LayoutCastOp::create before `anchor`.
fn create_layout_cast_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: &DimsOrder,
) -> OpId {
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.order = *dst_order;
    let new = rw.create_before(
        anchor,
        OpName::new("IE", "LayoutCast"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        new,
        "dst_order",
        Attribute::Opaque(ie::order_attr_str(dst_order)),
    );
    new
}

/// IE::ShapeCastOp::create before `anchor`.
fn create_shape_cast_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let mut out_ty = in_ty.clone();
    out_ty.shape = crate::vpux::ir::types::Shape(shape.to_vec());
    let new = rw.create_before(
        anchor,
        OpName::new("IE", "ShapeCast"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(new, "shape", Attribute::IntArray(shape.to_vec()));
    rw.ctx.op(new).results[0]
}

/// IE::QuantizeCastOp::create before `anchor`.
fn create_quantize_cast_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_elem_type: &Attribute,
) -> OpId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let mut out_ty = in_ty.clone();
    if let Attribute::Str(s) = dst_elem_type {
        if let Ok(q) = crate::vpux::ir::types::parse_quantized_type(s) {
            out_ty = in_ty.with_quant(std::rc::Rc::new(q));
        }
    }
    let new = rw.create_before(
        anchor,
        OpName::new("IE", "QuantizeCast"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx.set_attr(new, "dst_elem_type", dst_elem_type.clone());
    new
}

// ---------------------------------------------------------------------------
// OptimizeEltwise (:349-505)
// ---------------------------------------------------------------------------

struct OptimizeEltwise;

impl RewritePattern for OptimizeEltwise {
    fn name(&self) -> &'static str {
        "OptimizeEltwise"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp:349-505"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let mp_input = rw.ctx.op(op).operands[0];
        let quantize_cast_op = rw
            .ctx
            .defining_op(mp_input)
            .filter(|&d| rw.ctx.op(d).name.op == "QuantizeCast");
        let Some(eltwise_op) = get_eltwise_op(rw.ctx, mp_input) else {
            return Ok(false);
        };
        // :397-403 — the PER-AXIS quant decline only (dyn_cast<
        // UniformQuantizedPerAxisType>; the per-tensor Uniform form
        // passes — the lit table's @ConvertPermuteAddWithQuantizeCast
        // class fires on a per-tensor !qElemType output)
        let out_ty = rw.ctx.value(rw.ctx.op(eltwise_op).results[0]).ty.clone();
        if out_ty.is_per_axis_quantized() {
            return Ok(false);
        }
        if !is_eltwise_op_with_legal_shape_cast_number(rw.ctx, eltwise_op) {
            return Ok(false);
        }
        if !is_supported_mem_permute_op(rw.ctx, op, eltwise_op) {
            return Ok(false);
        }
        // :427-433 — the aligned form belongs to
        // OptimizeShapeCastedEltwise
        if get_new_aligned_shape_for_permute_cast_op(rw.ctx, eltwise_op, op).is_some() {
            return Ok(false);
        }
        let branches: Vec<ValueId> = rw.ctx.op(eltwise_op).operands.clone();
        let branch_infos: Vec<BranchInfo> = branches
            .iter()
            .map(|&b| classify_branch(rw.ctx, b))
            .collect();
        if !branch_infos.iter().all(|info| {
            info.in_permutation_op
                .map(|p| can_fuse_after_insertion(rw.ctx, p))
                .unwrap_or(true)
        }) {
            return Ok(false);
        }
        let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let dst_order = mem_permute_dst_order(rw.ctx, op).expect("dst_order");
        let mem_perm = mem_permute_mem_perm(rw.ctx, op).expect("mem_perm");
        let mut new_add_inputs = Vec::new();
        for (input_idx, &branch_input) in branches.iter().enumerate() {
            let info = &branch_infos[input_idx];
            if !info.directly_reachable {
                let new_output = process_non_permute_branch(rw, op, branch_input, input_idx, None);
                new_add_inputs.push(new_output);
                continue;
            }
            let in_perm = info.in_permutation_op.unwrap();
            let in_perm_out = rw.ctx.op(in_perm).results[0];
            let new_mp = create_mem_permute(
                rw,
                op,
                &format!("{base_loc}.mem_permute_{input_idx}"),
                in_perm_out,
                &dst_order,
                &mem_perm,
            );
            let new_mp_out = rw.ctx.op(new_mp).results[0];
            // ShapeCast back to the add's input shape
            let add_in_shape = rw.ctx.value(branch_input).ty.shape.raw().to_vec();
            let sc = create_shape_cast_op(
                rw,
                op,
                &format!("{base_loc}.shape_cast_{input_idx}"),
                new_mp_out,
                &add_in_shape,
            );
            // LayoutCast to the add's input order
            let add_in_order = rw.ctx.value(branch_input).ty.order;
            let lcast = create_layout_cast_op(
                rw,
                op,
                &format!("{base_loc}.in_layout_cast_{input_idx}"),
                sc,
                &add_in_order,
            );
            new_add_inputs.push(rw.ctx.op(lcast).results[0]);
        }
        let new_eltwise =
            create_new_eltwise_op(rw, new_add_inputs[0], new_add_inputs[1], eltwise_op);
        // the out LayoutCast at the MP's output order
        let nce_out_layout = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        let out_lcast = create_layout_cast_op(
            rw,
            op,
            &format!("{base_loc}.out_layout_cast"),
            new_eltwise,
            &nce_out_layout,
        );
        let out_lcast_v = rw.ctx.op(out_lcast).results[0];
        // the out ShapeCast at the MP's output type/shape
        let target_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let new_out_sc = create_shape_cast_op(
            rw,
            op,
            &format!("{base_loc}.out_shape_cast"),
            out_lcast_v,
            &target_shape,
        );
        match quantize_cast_op {
            Some(qc) => {
                // the QuantizeCast is re-created AFTER the out
                // ShapeCast, at the QC's own input elem type
                let new_qc = create_quantize_cast_op(
                    rw,
                    op,
                    &format!(
                        "{}.quantize_out",
                        rw.ctx.op(qc).loc.clone().unwrap_or_default()
                    ),
                    new_out_sc,
                    &rw.ctx
                        .get_attr(qc, "dst_elem_type")
                        .cloned()
                        .unwrap_or(Attribute::Str("f16".into())),
                );
                let v = rw.ctx.op(new_qc).results[0];
                rw.replace_op(op, &[v]);
            }
            None => {
                rw.replace_op(op, &[new_out_sc]);
            }
        }
        Ok(true)
    }
}

/// the op-form binding of getNewAlignedShapeForPermuteCast
fn get_new_aligned_shape_for_permute_cast_op(
    ctx: &IrContext,
    eltwise_op: OpId,
    mem_permute_op: OpId,
) -> Option<Vec<Vec<i64>>> {
    let mem_perm = mem_permute_mem_perm(ctx, mem_permute_op)?;
    let ty = ctx.value(ctx.op(mem_permute_op).results[0]).ty.clone();
    get_new_aligned_shape_for_permute_cast(ctx, eltwise_op, &mem_perm, &ty)
}

// ---------------------------------------------------------------------------
// OptimizeShapeCastedEltwise (:507-690)
// ---------------------------------------------------------------------------

struct OptimizeShapeCastedEltwise;

impl RewritePattern for OptimizeShapeCastedEltwise {
    fn name(&self) -> &'static str {
        "OptimizeShapeCastedEltwise"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp:507-690"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let mp_input = rw.ctx.op(op).operands[0];
        let Some(eltwise_op) = get_eltwise_op(rw.ctx, mp_input) else {
            return Ok(false);
        };
        let out_ty = rw.ctx.value(rw.ctx.op(eltwise_op).results[0]).ty.clone();
        // :548-553 — the per-axis quant decline only (the per-tensor
        // Uniform form passes)
        if out_ty.is_per_axis_quantized() {
            return Ok(false);
        }
        if !is_eltwise_op_with_legal_shape_cast_number(rw.ctx, eltwise_op) {
            return Ok(false);
        }
        if !is_supported_mem_permute_op(rw.ctx, op, eltwise_op) {
            return Ok(false);
        }
        if has_input_with_multi_use_mem_permute(rw.ctx, eltwise_op) {
            return Ok(false);
        }
        let branches: Vec<ValueId> = rw.ctx.op(eltwise_op).operands.clone();
        let branch_infos: Vec<BranchInfo> = branches
            .iter()
            .map(|&b| classify_branch(rw.ctx, b))
            .collect();
        if !branch_infos.iter().all(|info| {
            info.in_permutation_op
                .map(|p| can_fuse_after_insertion(rw.ctx, p))
                .unwrap_or(true)
        }) {
            return Ok(false);
        }
        let Some(new_aligned_shape) =
            get_new_aligned_shape_for_permute_cast_op(rw.ctx, eltwise_op, op)
        else {
            return Ok(false);
        };
        // :555-570 — the broadcast pre-checks (NONE_OR_EXPLICIT needs
        // equal shapes; the corpus Add carries numpy)
        let auto_broadcast_numpy = rw
            .ctx
            .get_attr(eltwise_op, "auto_broadcast")
            .map(|a| !matches!(a, Attribute::Opaque(s) if s.contains("none")))
            .unwrap_or(true);
        if !auto_broadcast_numpy && new_aligned_shape[0] != new_aligned_shape[1] {
            return Ok(false);
        }
        let Some(inferred) = broadcast_shape(&new_aligned_shape[0], &new_aligned_shape[1]) else {
            return Ok(false);
        };
        // :572-597 — the N-merge shape-cast shapes
        let mut new_shape_cast_shape = new_aligned_shape.clone();
        let left_shape = &new_aligned_shape[0];
        let right_shape = &new_aligned_shape[1];
        let left_n = left_shape[0];
        let right_n = right_shape[0];
        if left_n != 1 && right_n != 1 {
            new_shape_cast_shape[0][0] = 1;
            new_shape_cast_shape[1][0] = 1;
            let dim_order = rw.ctx.value(branches[0]).ty.order;
            let l2 = new_shape_cast_shape[0][dim_order.dim_at(1).unwrap().0 as usize];
            let r2 = new_shape_cast_shape[1][dim_order.dim_at(1).unwrap().0 as usize];
            if l2 == 1 && r2 == 1 {
                new_shape_cast_shape[0][dim_order.dim_at(1).unwrap().0 as usize] = left_n;
                new_shape_cast_shape[1][dim_order.dim_at(1).unwrap().0 as usize] = right_n;
            } else {
                let mut is_broadcasted = false;
                for i in 1..left_shape.len() {
                    let left_mul = left_shape[i] * left_shape[0];
                    let right_mul = right_shape[i] * right_shape[0];
                    if left_mul == right_mul && !is_broadcasted {
                        new_shape_cast_shape[0][i] = left_mul;
                        new_shape_cast_shape[1][i] = right_mul;
                        is_broadcasted = true;
                    }
                }
            }
        }
        let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let dst_order = mem_permute_dst_order(rw.ctx, op).expect("dst_order");
        let mem_perm = mem_permute_mem_perm(rw.ctx, op).expect("mem_perm");
        let mut new_add_inputs = Vec::new();
        for (input_idx, &branch_input) in branches.iter().enumerate() {
            let info = &branch_infos[input_idx];
            let mut new_input: ValueId;
            if !info.directly_reachable {
                new_input = process_non_permute_branch(
                    rw,
                    op,
                    branch_input,
                    input_idx,
                    Some(&new_aligned_shape),
                );
            } else {
                let in_perm = info.in_permutation_op.unwrap();
                let in_perm_out = rw.ctx.op(in_perm).results[0];
                let new_mp = create_mem_permute(
                    rw,
                    op,
                    &format!("{base_loc}.mem_permute_{input_idx}"),
                    in_perm_out,
                    &dst_order,
                    &mem_perm,
                );
                let new_mp_out = rw.ctx.op(new_mp).results[0];
                // createNewInputWithAlignedShape: the identity
                // PermuteCast to the eltwise's input order
                let dim_order = rw.ctx.value(branches[0]).ty.order;
                let pc = create_permute_cast_op(
                    rw,
                    op,
                    &format!("{base_loc}.permute_cast_{input_idx}"),
                    new_mp_out,
                    &dim_order,
                    &DimsOrder::from_num_dims(dim_order.num_dims()),
                );
                new_input = rw.ctx.op(pc).results[0];
            }
            if new_aligned_shape[input_idx][0] != 1 {
                new_input = create_shape_cast_op(
                    rw,
                    op,
                    &format!("{base_loc}.shape_cast_{input_idx}"),
                    new_input,
                    &new_shape_cast_shape[input_idx],
                );
            }
            new_add_inputs.push(new_input);
        }
        // createNewOutputWithAlignedShape (:672-690)
        let mut new_elt_out =
            create_new_eltwise_op(rw, new_add_inputs[0], new_add_inputs[1], eltwise_op);
        let out_aligned = new_aligned_shape.last().unwrap();
        if out_aligned[0] != 1 {
            new_elt_out = create_shape_cast_op(
                rw,
                op,
                &format!("{base_loc}.out_shape_cast"),
                new_elt_out,
                out_aligned,
            );
        }
        // the out PermuteCast at the MP's dst_order with identity
        // mem_perm
        let out_pc = create_permute_cast_op(
            rw,
            op,
            &format!("{base_loc}.out_permute_cast"),
            new_elt_out,
            &dst_order,
            &DimsOrder::from_num_dims(dst_order.num_dims()),
        );
        let out_pc_v = rw.ctx.op(out_pc).results[0];
        let quantize_cast_op = rw
            .ctx
            .defining_op(mp_input)
            .filter(|&d| rw.ctx.op(d).name.op == "QuantizeCast");
        match quantize_cast_op {
            Some(qc) => {
                let new_qc = create_quantize_cast_op(
                    rw,
                    op,
                    &format!(
                        "{}.quantize_out",
                        rw.ctx.op(qc).loc.clone().unwrap_or_default()
                    ),
                    out_pc_v,
                    &rw.ctx
                        .get_attr(qc, "dst_elem_type")
                        .cloned()
                        .unwrap_or(Attribute::Str("f16".into())),
                );
                let v = rw.ctx.op(new_qc).results[0];
                rw.replace_op(op, &[v]);
            }
            None => {
                rw.replace_op(op, &[out_pc_v]);
            }
        }
        let _ = inferred;
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// SwapMemPermuteWithSoftmax (:765-821)
// ---------------------------------------------------------------------------

struct SwapMemPermuteWithSoftmax;

impl RewritePattern for SwapMemPermuteWithSoftmax {
    fn name(&self) -> &'static str {
        "SwapMemPermuteWithSoftmax"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp:765-821"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let mp_input = rw.ctx.op(op).operands[0];
        let Some(softmax_op) = rw
            .ctx
            .defining_op(mp_input)
            .filter(|&d| rw.ctx.op(d).name.op == "SoftMax")
        else {
            return Ok(false);
        };
        if rw.ctx.users(mp_input).len() != 1 {
            return Ok(false);
        }
        let softmax_input = rw.ctx.op(softmax_op).operands[0];
        let Some(eltwise_op) = get_eltwise_op(rw.ctx, softmax_input) else {
            return Ok(false);
        };
        if !is_supported_mem_permute_op(rw.ctx, op, eltwise_op) {
            return Ok(false);
        }
        // the new axis: the softmax axis mem dim mapped through the
        // mem_perm, read in the MP's output order
        let Some(axis) = rw.ctx.get_attr(softmax_op, "axis").and_then(|a| a.as_int()) else {
            return Ok(false);
        };
        let mem_perm = mem_permute_mem_perm(rw.ctx, op).expect("mem_perm");
        let softmax_order = rw.ctx.value(softmax_input).ty.order;
        let permute_out_order = rw.ctx.value(rw.ctx.op(op).results[0]).ty.order;
        let softmax_axis_mem_dim = softmax_order
            .to_mem_dim(Dim(axis))
            .map(|d| d.0 as usize)
            .map_err(|e| format!("axis mem dim: {e}"))?;
        let new_softmax_axis_mem_dim = mem_perm
            .dim_pos(Dim(softmax_axis_mem_dim as i64))
            .map(|p| p as i64)
            .map_err(|e| format!("dim_pos: {e}"))?;
        let new_axis = permute_out_order
            .to_dim(crate::vpux::ir::types::MemDim(new_softmax_axis_mem_dim))
            .map(|d| d.0)
            .map_err(|e| format!("to_dim: {e}"))?;
        // the swap: MP below the softmax, the softmax re-typed at the
        // new axis
        let dst_order = mem_permute_dst_order(rw.ctx, op).expect("dst_order");
        let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let new_mp = create_mem_permute(
            rw,
            softmax_op,
            &format!("{base_loc}.swap_in"),
            softmax_input,
            &dst_order,
            &mem_perm,
        );
        let new_mp_out = rw.ctx.op(new_mp).results[0];
        // clone the softmax over the new MP with the mapped axis
        let sm_attrs = rw.ctx.op(softmax_op).attrs.clone();
        let sm_out_ty = {
            let mut t = rw.ctx.value(rw.ctx.op(softmax_op).results[0]).ty.clone();
            t.shape = rw.ctx.value(new_mp_out).ty.shape.clone();
            t
        };
        let new_sm = rw.create_before(
            op,
            OpName::new("IE", "SoftMax"),
            vec![new_mp_out],
            vec![sm_out_ty],
        );
        rw.ctx.op_mut(new_sm).loc = Some(format!(
            "{}.swap_out",
            rw.ctx.op(softmax_op).loc.clone().unwrap_or_default()
        ));
        for (k, v) in sm_attrs {
            rw.ctx.set_attr(new_sm, &k, v);
        }
        rw.ctx.set_attr(
            new_sm,
            "axis",
            Attribute::Int {
                value: new_axis,
                width: 64,
            },
        );
        let v = rw.ctx.op(new_sm).results[0];
        rw.replace_op(op, &[v]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// ExtractODUPermuteFromAdd (:828-877)
// ---------------------------------------------------------------------------

struct ExtractODUPermuteFromAdd;

impl RewritePattern for ExtractODUPermuteFromAdd {
    fn name(&self) -> &'static str {
        "ExtractODUPermuteFromAdd"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp:828-877"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Add") {
            return Ok(false);
        }
        let result = rw.ctx.op(op).results[0];
        let out_ty = rw.ctx.value(result).ty.clone();
        // :810-815 — the per-axis quant decline only (the per-tensor
        // Uniform form passes)
        if out_ty.is_per_axis_quantized() {
            return Ok(false);
        }
        let out_dim_order = out_ty.order;
        if out_dim_order.num_dims() != 4 || out_dim_order == DimsOrder::NHWC {
            return Ok(false);
        }
        let has_input_shape_cast = rw.ctx.op(op).operands.iter().any(|&i| {
            rw.ctx
                .defining_op(i)
                .map(|d| rw.ctx.op(d).name.op == "ShapeCast")
                .unwrap_or(false)
        });
        if has_input_shape_cast {
            return Ok(false);
        }
        let in_dim_order = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.order;
        // getPermutationFromOrders(inOrder, outDimOrder)
        let mem_perm = {
            let in_perm = in_dim_order.to_permutation();
            let out_perm = out_dim_order.to_permutation();
            let mut mp = vec![Dim(0); in_perm.len()];
            for (i, p) in out_perm.iter().enumerate() {
                mp[i] = Dim(in_dim_order.dim_pos(*p).unwrap() as i64);
            }
            DimsOrder::from_permutation(&mp).map_err(|e| e.to_string())?
        };
        if mem_perm.is_identity() {
            return Ok(false);
        }
        if !is_supported_mem_permute(rw.ctx, &mem_perm, &out_ty, op) {
            return Ok(false);
        }
        let new_aligned = get_new_aligned_shape_for_permute_cast(rw.ctx, op, &mem_perm, &out_ty);
        if new_aligned.is_some() && has_input_with_multi_use_mem_permute(rw.ctx, op) {
            return Ok(false);
        }
        // the Add result re-typed at the input order, the MemPermute
        // created after
        let mut new_type = out_ty.clone();
        new_type.order = in_dim_order;
        rw.ctx.values[result.0 as usize].ty = new_type;
        let loc = format!(
            "{}.as_mem_permute",
            rw.ctx.op(op).loc.clone().unwrap_or_default()
        );
        let new_mp = create_mem_permute_after(rw, op, &loc, result, &out_dim_order, &mem_perm);
        let new_v = rw.ctx.op(new_mp).results[0];
        // replaceAllUsesExcept(memPermuteOp) — the MP itself reads the
        // Add; its own use stays
        replace_all_uses_except_op(rw.ctx, result, new_v, new_mp);
        Ok(true)
    }
}

/// IE::MemPermuteOp::create AFTER `anchor`.
fn create_mem_permute_after(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: &DimsOrder,
    mem_perm: &DimsOrder,
) -> OpId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_mem = apply_perm(&in_ty.mem_shape(), mem_perm);
    let out_shape = dst_order.to_logical_order(&out_mem);
    let out_ty = NdType::new(out_shape, *dst_order, in_ty.elem_type, in_ty.mem_kind);
    let new = crate::vpux::ir::create_op_at(
        rw.ctx,
        OpName::new("IE", "MemPermute"),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        crate::vpux::ir::InsertPos::After(anchor),
    );
    rw.ctx.set_attr(
        new,
        "dst_order",
        Attribute::Opaque(ie::order_attr_str(dst_order)),
    );
    rw.ctx.set_attr(
        new,
        "mem_perm",
        Attribute::Opaque(perm_attr_string(mem_perm)),
    );
    new
}

/// rewriter.replaceAllUsesExcept(from, to, exceptOp).
fn replace_all_uses_except_op(ctx: &mut IrContext, from: ValueId, to: ValueId, except_op: OpId) {
    let old_uses: Vec<crate::vpux::ir::Use> = ctx.value(from).uses.clone();
    let mut moved = Vec::new();
    for u in &old_uses {
        if u.op != except_op {
            // LFM r31 USE-LIST FIX: the direct operand write (the
            // ie::set_operand + prepend double — see
            // move_permute_post_eltwise.rs's twin fix)
            ctx.ops[u.op.0 as usize].operands[u.operand] = to;
            moved.push(*u);
        }
    }
    let moved_set: std::collections::HashSet<crate::vpux::ir::Use> =
        moved.iter().copied().collect();
    ctx.values[from.0 as usize].uses = old_uses
        .into_iter()
        .filter(|u| !moved_set.contains(u))
        .collect();
    let mut new_uses = moved;
    new_uses.extend(ctx.values[to.0 as usize].uses.iter().copied());
    ctx.values[to.0 as usize].uses = new_uses;
}

// ---------------------------------------------------------------------------
// ExtractODUPermuteFromEltwiseViewOps (:879-977)
// ---------------------------------------------------------------------------

struct ExtractODUPermuteFromEltwiseViewOps;

impl RewritePattern for ExtractODUPermuteFromEltwiseViewOps {
    fn name(&self) -> &'static str {
        "ExtractODUPermuteFromEltwiseViewOps"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp:879-977"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        // :897-903 — the single-use pure-view chain between the MP and
        // the eltwise
        let mut view_ops = Vec::new();
        let mut current_op = rw.ctx.defining_op(rw.ctx.op(op).operands[0]);
        while let Some(cur) = current_op {
            let name = rw.ctx.op(cur).name.op.as_str();
            if rw.ctx.users(rw.ctx.op(cur).results[0]).len() != 1 {
                break;
            }
            if !matches!(name, "PermuteCast" | "ShapeCast" | "Reshape") {
                break;
            }
            view_ops.push(cur);
            current_op = rw.ctx.defining_op(rw.ctx.op(cur).operands[0]);
        }
        if view_ops.is_empty() {
            return Ok(false);
        }
        let Some(eltwise_op) = current_op else {
            return Ok(false);
        };
        if !is_nce_eltwise_op(rw.ctx, eltwise_op)
            || rw.ctx.users(rw.ctx.op(eltwise_op).results[0]).len() != 1
        {
            return Ok(false);
        }
        // :909-915 — every eltwise input is a pure view op
        for &input in &rw.ctx.op(eltwise_op).operands {
            if let Some(pre) = rw.ctx.defining_op(input) {
                if !matches!(
                    rw.ctx.op(pre).name.op.as_str(),
                    "QuantizeCast"
                        | "AffineReshape"
                        | "Reshape"
                        | "ShapeCast"
                        | "Squeeze"
                        | "Unsqueeze"
                        | "LayoutCast"
                        | "PermuteCast"
                ) {
                    return Ok(false);
                }
            }
        }
        let input1_type = rw.ctx.value(rw.ctx.op(eltwise_op).operands[0]).ty.clone();
        let input2_type = rw.ctx.value(rw.ctx.op(eltwise_op).operands[1]).ty.clone();
        let output_type = rw.ctx.value(rw.ctx.op(eltwise_op).results[0]).ty.clone();
        if input1_type.shape.raw() != output_type.shape.raw()
            || input2_type.shape.raw() != output_type.shape.raw()
        {
            return Ok(false);
        }
        if output_type.order != DimsOrder::NHWC {
            return Ok(false);
        }
        let permute_input_mem_shape = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.mem_shape();
        if permute_input_mem_shape.len() != output_type.order.num_dims() {
            return Ok(false);
        }
        let new_eltwise_shape = output_type.order.to_logical_order(&permute_input_mem_shape);
        // VPU::isNCEEltwiseSupported (the aligned NHWC form) — the
        // substrate gate: the channel dim alignment
        let alignment =
            crate::vpux::dialect::layout_info::nce::get_alignment(&output_type.elem_type);
        if new_eltwise_shape.get(Dim(1)) % alignment != 0 {
            return Ok(false);
        }
        // the LayerWithPermute ODU gate
        if !crate::vpux::passes::mem_permute_processing::vpu_is_supported_permutation(
            rw.ctx, eltwise_op, op,
        ) {
            return Ok(false);
        }
        // the rewrite: ShapeCast both inputs, clone the eltwise, the MP
        // directly on it, the view chain + the old eltwise erased
        let base_loc = rw.ctx.op(eltwise_op).loc.clone().unwrap_or_default();
        let new_input1 = create_shape_cast_op(
            rw,
            eltwise_op,
            &format!("{base_loc}.input_1_reshape"),
            rw.ctx.op(eltwise_op).operands[0],
            new_eltwise_shape.raw(),
        );
        let new_input2 = create_shape_cast_op(
            rw,
            eltwise_op,
            &format!("{base_loc}.input_2_reshape"),
            rw.ctx.op(eltwise_op).operands[1],
            new_eltwise_shape.raw(),
        );
        let new_elt_out = create_new_eltwise_op(rw, new_input1, new_input2, eltwise_op);
        let dst_order = mem_permute_dst_order(rw.ctx, op).expect("dst_order");
        let mem_perm = mem_permute_mem_perm(rw.ctx, op).expect("mem_perm");
        let mp_loc = format!(
            "{}.as_mem_permute",
            rw.ctx.op(op).loc.clone().unwrap_or_default()
        );
        let new_mp = create_mem_permute(rw, op, &mp_loc, new_elt_out, &dst_order, &mem_perm);
        let v = rw.ctx.op(new_mp).results[0];
        rw.replace_op(op, &[v]);
        for &view_op in &view_ops {
            let dead = view_ops.iter().any(|&d| d == view_op);
            let _ = dead;
            rw.erase_op(view_op);
        }
        rw.erase_op(eltwise_op);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// OptimizeIdentityPool<AvgPool/MaxPool> (:979-1077)
// ---------------------------------------------------------------------------

struct OptimizeIdentityPool {
    pool: &'static str,
}

/// pooling_utils.hpp:42-60 `isIdentityPooling` — kernel/strides 1, pads
/// 0, no post-op/clamp.
fn is_identity_pooling(ctx: &IrContext, op: OpId) -> bool {
    let all = |key: &str, f: &dyn Fn(i64) -> bool| match ctx.get_attr(op, key) {
        Some(Attribute::IntArray(v)) => v.iter().all(|&x| f(x)),
        _ => false,
    };
    all("kernel", &|x| x == 1)
        && all("strides", &|x| x == 1)
        && all("pads_begin", &|x| x == 0)
        && all("pads_end", &|x| x == 0)
        && ctx.get_attr(op, "post_op").is_none()
        && ctx.get_attr(op, "clamp").is_none()
}

impl RewritePattern for OptimizeIdentityPool {
    fn name(&self) -> &'static str {
        "OptimizeIdentityPool"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp:979-1077"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", self.pool))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", self.pool) {
            return Ok(false);
        }
        if !is_identity_pooling(rw.ctx, op) || rw.ctx.users(rw.ctx.op(op).results[0]).len() != 1 {
            return Ok(false);
        }
        let in_ty = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        if in_ty.order != out_ty.order {
            return Ok(false);
        }
        let pool_out = rw.ctx.op(op).results[0];
        let Some(&mem_permute_op) = rw.ctx.users(pool_out).first() else {
            return Ok(false);
        };
        if rw.ctx.op(mem_permute_op).name.op != "MemPermute" {
            return Ok(false);
        }
        // :1019-1023 — the per-axis quant decline only (the per-tensor
        // Uniform form passes)
        if out_ty.is_per_axis_quantized() {
            return Ok(false);
        }
        if !is_supported_mem_permute_op(rw.ctx, mem_permute_op, op) {
            return Ok(false);
        }
        let pool_input = rw.ctx.op(op).operands[0];
        let info = classify_branch(rw.ctx, pool_input);
        let Some(in_perm) = info.in_permutation_op else {
            return Ok(false);
        };
        if !info.directly_reachable {
            return Ok(false);
        }
        let base_loc = rw.ctx.op(mem_permute_op).loc.clone().unwrap_or_default();
        let dst_order = mem_permute_dst_order(rw.ctx, mem_permute_op).expect("dst_order");
        let mem_perm = mem_permute_mem_perm(rw.ctx, mem_permute_op).expect("mem_perm");
        let in_perm_out = rw.ctx.op(in_perm).results[0];
        let new_mp = create_mem_permute(
            rw,
            mem_permute_op,
            &format!("{base_loc}.mem_permute"),
            in_perm_out,
            &dst_order,
            &mem_perm,
        );
        let new_mp_out = rw.ctx.op(new_mp).results[0];
        let in_shape_cast = create_shape_cast_op(
            rw,
            mem_permute_op,
            &format!("{base_loc}.in_shape_cast"),
            new_mp_out,
            out_ty.shape.raw(),
        );
        let pool_in_order = rw.ctx.value(pool_input).ty.order;
        let in_layout_cast = create_layout_cast_op(
            rw,
            mem_permute_op,
            &format!("{base_loc}.in_layout_cast"),
            in_shape_cast,
            &pool_in_order,
        );
        // clone the pool over the cast chain
        let pool_attrs = rw.ctx.op(op).attrs.clone();
        let pool_clone_out_ty = {
            let mut t = out_ty.clone();
            t.shape = rw
                .ctx
                .value(rw.ctx.op(in_layout_cast).results[0])
                .ty
                .shape
                .clone();
            t
        };
        let new_pool = rw.create_before(
            mem_permute_op,
            OpName::new("IE", self.pool),
            vec![rw.ctx.op(in_layout_cast).results[0]],
            vec![pool_clone_out_ty],
        );
        rw.ctx.op_mut(new_pool).loc = Some(format!(
            "{}.identity_pool",
            rw.ctx.op(op).loc.clone().unwrap_or_default()
        ));
        for (k, v) in pool_attrs {
            rw.ctx.set_attr(new_pool, &k, v);
        }
        let new_pool_out = rw.ctx.op(new_pool).results[0];
        let mp_out_order = rw.ctx.value(rw.ctx.op(mem_permute_op).results[0]).ty.order;
        let out_layout_cast = create_layout_cast_op(
            rw,
            mem_permute_op,
            &format!("{base_loc}.out_layout_cast"),
            new_pool_out,
            &mp_out_order,
        );
        let target_shape = rw
            .ctx
            .value(rw.ctx.op(mem_permute_op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_shape_cast = create_shape_cast_op(
            rw,
            mem_permute_op,
            &format!("{base_loc}.out_shape_cast"),
            rw.ctx.op(out_layout_cast).results[0],
            &target_shape,
        );
        rw.replace_op(mem_permute_op, &[out_shape_cast]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// OptimizeEltwiseSequence (:1092-1236)
// ---------------------------------------------------------------------------

struct OptimizeEltwiseSequence;

impl RewritePattern for OptimizeEltwiseSequence {
    fn name(&self) -> &'static str {
        "OptimizeEltwiseSequence"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp:1092-1236"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        // :1126-1152 getEltwiseOpSeq — the single-use eltwise chain
        // whose every op has a const-or-permute second input
        let mp_out = rw.ctx.op(op).results[0];
        if rw.ctx.users(mp_out).len() != 1 {
            return Ok(false);
        }
        let is_const_or_permute = |ctx: &IrContext, input: ValueId| {
            ctx.defining_op(input)
                .map(|d| {
                    let n = ctx.op(d).name.to_string();
                    n == "const.Declare" || ctx.op(d).name.op == "MemPermute"
                })
                .unwrap_or(false)
        };
        let mut eltwise_ops = Vec::new();
        let mut child = *rw.ctx.users(mp_out).first().unwrap();
        loop {
            if !is_nce_eltwise_op(rw.ctx, child) {
                break;
            }
            let child_out = rw.ctx.op(child).results[0];
            if rw.ctx.users(child_out).len() != 1
                || !rw
                    .ctx
                    .op(child)
                    .operands
                    .iter()
                    .any(|&i| is_const_or_permute(rw.ctx, i))
            {
                break;
            }
            eltwise_ops.push(child);
            let next = *rw.ctx.users(child_out).first().unwrap();
            if next == child {
                break;
            }
            child = next;
        }
        if eltwise_ops.len() < 2 {
            return Ok(false);
        }
        let tail = *eltwise_ops.last().unwrap();
        let tail_out = rw.ctx.op(tail).results[0];
        let Some(&out_mp) = rw.ctx.users(tail_out).first() else {
            return Ok(false);
        };
        if rw.ctx.op(out_mp).name.op != "MemPermute" {
            return Ok(false);
        }
        // :1183-1187 — the per-axis quant decline only (the per-tensor
        // Uniform form passes)
        if rw.ctx.value(tail_out).ty.is_per_axis_quantized() {
            return Ok(false);
        }
        let output_order = mem_permute_dst_order(rw.ctx, out_mp).expect("dst_order");
        let out_mem_perm = mem_permute_mem_perm(rw.ctx, out_mp).expect("mem_perm");
        let mut pre_eltwise_op = eltwise_ops[0];
        let mut new_output = rw.ctx.op(pre_eltwise_op).results[0];
        for (eltwise_idx, &eltwise_op) in eltwise_ops.iter().enumerate() {
            let mut new_eltwise_inputs = Vec::new();
            let elt_operands = rw.ctx.op(eltwise_op).operands.clone();
            for (input_idx, &input) in elt_operands.iter().enumerate() {
                let new_input = if rw.ctx.defining_op(input) == Some(pre_eltwise_op) {
                    new_output
                } else {
                    let loc = format!(
                        "{}.as_mem_permute_{}_{input_idx}",
                        rw.ctx.op(eltwise_op).loc.clone().unwrap_or_default(),
                        eltwise_idx
                    );
                    let mp = create_mem_permute(
                        rw,
                        eltwise_op,
                        &loc,
                        input,
                        &output_order,
                        &out_mem_perm,
                    );
                    rw.ctx.op(mp).results[0]
                };
                // createPermuteCast at the input's own order (identity
                // mem_perm)
                let in_order = rw.ctx.value(input).ty.order;
                let pc = create_permute_cast_op(
                    rw,
                    eltwise_op,
                    &format!(
                        "{}.permute_cast_in_{input_idx}",
                        rw.ctx.op(eltwise_op).loc.clone().unwrap_or_default()
                    ),
                    new_input,
                    &in_order,
                    &DimsOrder::from_num_dims(in_order.num_dims()),
                );
                new_eltwise_inputs.push(rw.ctx.op(pc).results[0]);
            }
            pre_eltwise_op = eltwise_op;
            let mut new_elt_out =
                create_new_eltwise_op(rw, new_eltwise_inputs[0], new_eltwise_inputs[1], eltwise_op);
            // permute_cast_out at the eltwise's own output order
            let elt_out_order = rw.ctx.value(rw.ctx.op(eltwise_op).results[0]).ty.order;
            let pc_out = create_permute_cast_op(
                rw,
                eltwise_op,
                &format!(
                    "{}.permute_cast_out",
                    rw.ctx.op(eltwise_op).loc.clone().unwrap_or_default()
                ),
                new_elt_out,
                &elt_out_order,
                &DimsOrder::from_num_dims(elt_out_order.num_dims()),
            );
            new_output = rw.ctx.op(pc_out).results[0];
            let _ = &mut new_elt_out;
        }
        // the out PermuteCast at the output order
        let out_pc = create_permute_cast_op(
            rw,
            out_mp,
            &rw.ctx.op(out_mp).loc.clone().unwrap_or_default(),
            new_output,
            &output_order,
            &DimsOrder::from_num_dims(output_order.num_dims()),
        );
        let v = rw.ctx.op(out_pc).results[0];
        rw.replace_op(out_mp, &[v]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct PropagateMemPermuteThroughEltwisePass;

impl Pass for PropagateMemPermuteThroughEltwisePass {
    fn name(&self) -> &'static str {
        "IE.propagate-mem-permute-through-eltwise"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_eltwise.cpp:1240-1278"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // safeRunOnFunc :1263-1276 — the eight rewriters + the
            // PermuteCast/MemPermute canonicalization patterns
            // (:1273-1274), applied greedily with the default config
            let mut set = PatternSet::new();
            set.add(Box::new(OptimizeEltwise));
            set.add(Box::new(OptimizeShapeCastedEltwise));
            set.add(Box::new(OptimizeEltwiseSequence));
            set.add(Box::new(SwapMemPermuteWithSoftmax));
            set.add(Box::new(ExtractODUPermuteFromAdd));
            set.add(Box::new(ExtractODUPermuteFromEltwiseViewOps));
            set.add(Box::new(OptimizeIdentityPool { pool: "AvgPool" }));
            set.add(Box::new(OptimizeIdentityPool { pool: "MaxPool" }));
            // IE::PermuteCastOp::getCanonicalizationPatterns +
            // IE::MemPermuteOp::getCanonicalizationPatterns
            // (permute_cast.cpp:90-93 + mem_permute.cpp:706-712)
            set.add(Box::new(FusePermuteCasts));
            set.add(Box::new(FuseMemPermAndPermCast));
            set.add(Box::new(FuseMemPermutes));
            set.add(Box::new(FusePermCastAndMemPerm));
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
    use crate::vpux::ir::types::{ElemType, MemoryKind, QuantStorage, QuantizedType, Shape};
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

    /// The reference lit table's @OptimizeEltwise-chain head: the tail
    /// MemPermute propagates ABOVE a two-Add chain (an eltwise
    /// SEQUENCE whose inner ops carry const second inputs).
    #[test]
    fn optimize_eltwise_sequence_moves_the_tail_mp() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            // MP(0,2,3,1) -> Add(x, const) -> Multiply(., const) -> MP
            let mp1 = {
                let out_ty = f16(vec![1, 8, 8, 16], DimsOrder::NHWC);
                let mp = b.create(
                    OpName::new("IE", "MemPermute"),
                    vec![arg],
                    vec![out_ty],
                    body,
                );
                b.ctx()
                    .set_attr(mp, "dst_order", Attribute::Opaque("NHWC".into()));
                b.ctx()
                    .set_attr(mp, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
                mp
            };
            let cst = {
                let c = b.create(
                    OpName::new("const", "Declare"),
                    vec![],
                    vec![f16(vec![1, 8, 8, 16], DimsOrder::NHWC)],
                    body,
                );
                b.ctx()
                    .set_attr(c, "content_bytes", Attribute::Bytes(vec![0u8; 2].into()));
                c
            };
            let mp1_out = b.ctx().op(mp1).results[0];
            let cst_out = b.ctx().op(cst).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![mp1_out, cst_out],
                vec![f16(vec![1, 8, 8, 16], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let add_out = b.ctx().op(add).results[0];
            let mul = b.create(
                OpName::new("IE", "Multiply"),
                vec![add_out, cst_out],
                vec![f16(vec![1, 8, 8, 16], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(mul, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let mul_out = b.ctx().op(mul).results[0];
            let mp2 = b.create(
                OpName::new("IE", "MemPermute"),
                vec![mul_out],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(mp2, "dst_order", Attribute::Opaque("NCHW".into()));
            b.ctx()
                .set_attr(mp2, "mem_perm", Attribute::Opaque("[0, 3, 1, 2]".into()));
            let mp2_out = b.ctx().op(mp2).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![mp2_out], vec![], body);
        }
        let mut pass = PropagateMemPermuteThroughEltwisePass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        // the tail MemPermute is REPLACED by a PermuteCast (the
        // sequence rewiring); the head MP stays at the chain entry
        let mp_count = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "MemPermute")
            .count();
        let pc_count = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "PermuteCast")
            .count();
        assert!(mp_count >= 1, "the head MP");
        assert!(pc_count >= 1, "the sequence's PermuteCasts");
    }

    /// OptimizeEltwise's decline: the eltwise result is not single-use.
    #[test]
    fn multi_use_eltwise_result_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mp1 = {
                let out_ty = f16(vec![1, 8, 8, 16], DimsOrder::NHWC);
                let mp = b.create(
                    OpName::new("IE", "MemPermute"),
                    vec![arg],
                    vec![out_ty],
                    body,
                );
                b.ctx()
                    .set_attr(mp, "dst_order", Attribute::Opaque("NHWC".into()));
                b.ctx()
                    .set_attr(mp, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
                mp
            };
            let mp1_out = b.ctx().op(mp1).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![mp1_out, mp1_out],
                vec![f16(vec![1, 8, 8, 16], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let add_out = b.ctx().op(add).results[0];
            let mp2 = b.create(
                OpName::new("IE", "MemPermute"),
                vec![add_out],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(mp2, "dst_order", Attribute::Opaque("NCHW".into()));
            b.ctx()
                .set_attr(mp2, "mem_perm", Attribute::Opaque("[0, 3, 1, 2]".into()));
            let mp2_out = b.ctx().op(mp2).results[0];
            // the second Add consumer: the eltwise result is NOT
            // single-use
            let add2 = b.create(
                OpName::new("IE", "Add"),
                vec![add_out, mp2_out],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            let add2_out = b.ctx().op(add2).results[0];
            // BOTH results returned: the second consumer stays ALIVE
            // (a dead consumer would be DCE'd first and un-block the
            // pattern — the reference's driver does the same)
            let _ret = b.create(
                OpName::new("func", "return"),
                vec![mp2_out, add2_out],
                vec![],
                body,
            );
        }
        let mut pass = PropagateMemPermuteThroughEltwisePass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        // MP2 still reads the Add directly (no propagation)
        let names: Vec<String> = ctx
            .walk_block(body)
            .into_iter()
            .map(|o| ctx.op(o).name.to_string())
            .collect();
        assert!(
            names.contains(&"IE.MemPermute".to_string()),
            "the MP must survive: {names:?}"
        );
        // the TAIL MP (the one reading the Add) still reads it directly
        let mp2 = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).name.op == "MemPermute"
                    && ctx
                        .defining_op(ctx.op(o).operands[0])
                        .map(|d| ctx.op(d).name.op == "Add")
                        .unwrap_or(false)
            })
            .expect("the tail MP reading the Add");
        let in0 = ctx.op(mp2).operands[0];
        let def = ctx.defining_op(in0).unwrap();
        assert_eq!(ctx.op(def).name.op, "Add");
    }

    /// The lit table's @ConvertPermuteAddWithQuantizeCast class: a
    /// PER-TENSOR quantized eltwise output (the u8:f16 0.0814:128 form)
    /// under a tail MemPermute PASSES the :402 gate (the C++ declines
    /// only UniformQuantizedPerAxisType) — the propagation FIRES.
    #[test]
    fn per_tensor_quantized_eltwise_output_fires() {
        let quant = QuantizedType::Uniform {
            flags: 0,
            storage: QuantStorage::Elem(ElemType::U8),
            expressed: ElemType::F16,
            scale: 0.081444568260043274,
            zero_point: 128,
            storage_min: 0,
            storage_max: 255,
        };
        quant.verify().expect("the lit table's !qElemType");
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mp1 = {
                let out_ty = f16(vec![1, 8, 8, 16], DimsOrder::NHWC);
                let mp = b.create(
                    OpName::new("IE", "MemPermute"),
                    vec![arg],
                    vec![out_ty],
                    body,
                );
                b.ctx()
                    .set_attr(mp, "dst_order", Attribute::Opaque("NHWC".into()));
                b.ctx()
                    .set_attr(mp, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
                mp
            };
            let cst = {
                let c = b.create(
                    OpName::new("const", "Declare"),
                    vec![],
                    vec![f16(vec![1, 8, 8, 16], DimsOrder::NHWC)],
                    body,
                );
                b.ctx()
                    .set_attr(c, "content_bytes", Attribute::Bytes(vec![0u8; 2].into()));
                c
            };
            let mp1_out = b.ctx().op(mp1).results[0];
            let cst_out = b.ctx().op(cst).results[0];
            let add_ty =
                f16(vec![1, 8, 8, 16], DimsOrder::NHWC).with_quant(std::rc::Rc::new(quant));
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![mp1_out, cst_out],
                vec![add_ty],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let add_out = b.ctx().op(add).results[0];
            let mp2 = b.create(
                OpName::new("IE", "MemPermute"),
                vec![add_out],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(mp2, "dst_order", Attribute::Opaque("NCHW".into()));
            b.ctx()
                .set_attr(mp2, "mem_perm", Attribute::Opaque("[0, 3, 1, 2]".into()));
            let mp2_out = b.ctx().op(mp2).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![mp2_out], vec![], body);
        }
        let mut pass = PropagateMemPermuteThroughEltwisePass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        // the OptimizeEltwise signature: the branch LayoutCasts exist
        // and no MemPermute reads the Add directly any more (the tail
        // MP was replaced by the out ShapeCast chain)
        let layout_casts = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "LayoutCast")
            .count();
        assert!(layout_casts >= 1, "the propagation fired: no LayoutCast");
        let direct = ctx.walk_block(body).iter().any(|&o| {
            ctx.op(o).name.op == "MemPermute"
                && ctx
                    .defining_op(ctx.op(o).operands[0])
                    .map(|d| ctx.op(d).name.op == "Add")
                    .unwrap_or(false)
        });
        assert!(!direct, "the tail MP must be replaced");
    }

    /// The PER-AXIS form of the same chain declines at the :402 gate
    /// (dyn_cast<UniformQuantizedPerAxisType> matches): the tail MP
    /// keeps reading the Add directly.
    #[test]
    fn per_axis_quantized_eltwise_output_declines() {
        let quant = QuantizedType::UniformPerAxis {
            flags: 0,
            storage: QuantStorage::Elem(ElemType::U8),
            expressed: ElemType::F16,
            scales: vec![0.08; 8],
            zero_points: vec![128; 8],
            quantized_dim: 1,
            storage_min: 0,
            storage_max: 255,
        };
        quant.verify().expect("the per-axis form");
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 8, 8], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mp1 = {
                let out_ty = f16(vec![1, 8, 8, 16], DimsOrder::NHWC);
                let mp = b.create(
                    OpName::new("IE", "MemPermute"),
                    vec![arg],
                    vec![out_ty],
                    body,
                );
                b.ctx()
                    .set_attr(mp, "dst_order", Attribute::Opaque("NHWC".into()));
                b.ctx()
                    .set_attr(mp, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
                mp
            };
            let cst = {
                let c = b.create(
                    OpName::new("const", "Declare"),
                    vec![],
                    vec![f16(vec![1, 8, 8, 16], DimsOrder::NHWC)],
                    body,
                );
                b.ctx()
                    .set_attr(c, "content_bytes", Attribute::Bytes(vec![0u8; 2].into()));
                c
            };
            let mp1_out = b.ctx().op(mp1).results[0];
            let cst_out = b.ctx().op(cst).results[0];
            let add_ty =
                f16(vec![1, 8, 8, 16], DimsOrder::NHWC).with_quant(std::rc::Rc::new(quant));
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![mp1_out, cst_out],
                vec![add_ty],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let add_out = b.ctx().op(add).results[0];
            let mp2 = b.create(
                OpName::new("IE", "MemPermute"),
                vec![add_out],
                vec![f16(vec![1, 16, 8, 8], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(mp2, "dst_order", Attribute::Opaque("NCHW".into()));
            b.ctx()
                .set_attr(mp2, "mem_perm", Attribute::Opaque("[0, 3, 1, 2]".into()));
            let mp2_out = b.ctx().op(mp2).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![mp2_out], vec![], body);
        }
        let mut pass = PropagateMemPermuteThroughEltwisePass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        let mp2 = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| {
                ctx.op(o).name.op == "MemPermute"
                    && ctx
                        .defining_op(ctx.op(o).operands[0])
                        .map(|d| ctx.op(d).name.op == "Add")
                        .unwrap_or(false)
            })
            .expect("the tail MP reading the Add (the per-axis decline)");
    }
}
