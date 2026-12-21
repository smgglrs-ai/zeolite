//! OptimizeSubviewCopies — translated 1:1
//! (dialect/VPUIP/transforms/passes/optimize_subview_copies.cpp, 405 l;
//! the optimize-copies sub-pipeline member at pipelines.cpp:76, tail
//! slot BT18).
//!
//! THE PATTERN (safeRunOnFunc :334-395): the channel-slicing SubView
//! (1xCx1x1 -> 1xcx1x1, the attention q/k/v head slicing the LLM
//! exercises) moves AFTER the Copy into CMX — each slice becomes a
//! CMX subview feeding the conv directly, the child Copy(subview ->
//! CMX) dies, and the parent Copy (CMX -> DDR) optimizes out when its
//! only users are the subviews. THE LLM ARBITER (the reference's own
//! member-boundary dumps): entering the member
//! (ds31-opc-after.ir — AFTER OptimizeParallelCopies) Copy 16384 /
//! SubView-in-DDR 5672 / SubView-in-CMX 4234 / memref.alloc 17314;
//! AFTER (ds31-osc-after.ir) Copy 16020 (**-364 = 336 child copies +
//! 28 parent copies, the 28 source groups x 12 head slices**),
//! SubView-in-DDR 5336 / in-CMX 4570 (**336 moved, total unchanged —
//! the pass is subview-for-subview**), memref.alloc UNCHANGED (every
//! moved group's source was already the parent copy's CMX input —
//! zero `top_buf` allocs, the createNewCopyOp DDR arm never fires on
//! this graph).
//!
//! Corpus judgment: the member is a NO-OP on every corpus entry (the
//! (j.28) wave-6 census — no corpus chain carries the
//! SubView-with-Copy-consumers root; the corpus byte gates arbitrate
//! the no-op). The distributed arms (the
//! `DistributedTypeInterface` checks :150-163/:304-313, the
//! `AllocDistributed`/`DistributedCastOp` creation :211-214/:259-260,
//! `getNonOverlappedDistributedAttr` :232-236) are unreachable on the
//! substrate — no value is distributed (the 1-tile oracle descriptor,
//! the LLM dumps carry zero DistributedCast/AllocDistributed) — the
//! `hasDistributedConsumers`/`hasNonDistributedConsumers` pair
//! resolves to (false, true) whenever the subview has users.

use crate::vpux::ir::types::{MemoryKind, NdType};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.OptimizeSubviewCopies";

/// `VPU::getTotalCMXSize` (VPU/IR/attributes.cpp:147-156 =
/// getAvailableMemory(CMX_NN).size() - getReservedMemorySize) — the
/// trace-pinned effective CMX on the golden NPU40XX config (the same
/// constant cmx_concat.rs / tiling_strategy_assignment resolve
/// against; 0x17FC00 available - the reserved shave-stack section).
const TOTAL_CMX_SIZE: i64 = 1_471_472;

/// nce_invariant.hpp:41 `VPU_DIMENSION_LIMIT`.
const VPU_DIMENSION_LIMIT: i64 = 8192;

/// NCETaskType::CONV (nce_cluster_task.rs TASK_CONV — the enum value
/// the corpus-validated serializer writes).
const TASK_CONV: i64 = 0;

pub struct OptimizeSubviewCopiesPass;

/// SubviewSubgraphInfo (:39-48) — one source value's subview group.
struct SubviewSubgraphInfo {
    max_required_cmx: i64,
    subviews: Vec<OpId>,
}

impl Pass for OptimizeSubviewCopiesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_subview_copies.cpp:69-124 (isOptimizableSubview) + :126-200 (areSubviewConsumersCompatible) + :202-237 (createNewCopyOp/getNewCMXType) + :239-279 (moveSubviewsAfterCopy) + :281-328 (isParentCopyOptimizable) + :334-395 (safeRunOnFunc)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // :338 — cmxSize = VPU::getTotalCMXSize(module)
        let cmx_size = TOTAL_CMX_SIZE;
        // SubviewConsumersMap (:50) — keyed by the subview SOURCE
        // value; insertion order = the walk order (the rewrites are
        // per-group independent, the order does not affect the result)
        let mut source_to_subviews: Vec<(ValueId, SubviewSubgraphInfo)> = Vec::new();
        let subviews: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "SubView"))
            .collect();
        for sv in subviews {
            // :346 — isOptimizableSubview
            if !is_optimizable_subview(ctx, sv, cmx_size) {
                continue;
            }
            // :351 — areSubviewConsumersCompatible
            let Some(max_required_cmx) = are_subview_consumers_compatible(ctx, sv, cmx_size) else {
                continue;
            };
            // :359-369 — group by the subview's input value
            let subview_input = ctx.op(sv).operands[0];
            match source_to_subviews
                .iter_mut()
                .find(|(src, _)| *src == subview_input)
            {
                None => source_to_subviews.push((
                    subview_input,
                    SubviewSubgraphInfo {
                        max_required_cmx,
                        subviews: vec![sv],
                    },
                )),
                Some((_, info)) => {
                    info.subviews.push(sv);
                    if info.max_required_cmx < max_required_cmx {
                        info.max_required_cmx = max_required_cmx;
                    }
                }
            }
        }
        // :372-394 — rewrite each subgraph
        for (subview_input, info) in source_to_subviews {
            let mut subview_input = subview_input;
            // :377-383 — the producer Copy optimizes out when its only
            // users are the group's subviews and its input is CMX
            let producer_copy = match ctx.defining_op(subview_input) {
                Some(op) if ctx.op(op).name == OpName::new("VPUIP", "Copy") => Some(op),
                _ => None,
            };
            let can_optimize_producer_copy = match producer_copy {
                Some(pc) => is_parent_copy_optimizable(ctx, pc, &info, cmx_size)?,
                None => false,
            };
            if can_optimize_producer_copy {
                let pc = producer_copy.expect("checked above");
                subview_input = ctx.op(pc).operands[0];
            }
            move_subviews_after_copy(ctx, subview_input, &info.subviews)?;
            // :387-393 — the old subviews (their child copies were
            // erased inside the move) and the producer copy die
            for &sv in &info.subviews {
                ctx.erase_op(sv);
            }
            if can_optimize_producer_copy {
                ctx.erase_op(producer_copy.expect("checked above"));
            }
        }
        Ok(())
    }
}

/// `isOptimizableSubview` (:69-124).
fn is_optimizable_subview(ctx: &IrContext, sv: OpId, cmx_size: i64) -> bool {
    let input = ctx.op(sv).operands[0];
    let in_ty = ctx.value_type(input).clone();
    let out_ty = ctx.value(ctx.op(sv).results[0]).ty.clone();
    // :74-77 — the subview's input must NOT already be in CMX
    if in_ty.mem_kind == MemoryKind::CMX_NN {
        return false;
    }
    // :79-82 — both 4D
    if in_ty.shape.rank() != 4 || out_ty.shape.rank() != 4 {
        return false;
    }
    let in_shape = in_ty.shape.raw();
    // :84-88 — data only on the channel dimension (N=H=W=1; the
    // logical-order dims 0/2/3)
    if in_shape[2] != 1 || in_shape[3] != 1 || in_shape[0] != 1 {
        return false;
    }
    // :90-94 — VPU_DIMENSION_LIMIT
    if in_shape[1] > VPU_DIMENSION_LIMIT {
        return false;
    }
    // :96-99 — the subview must actually slice the channel dim
    if in_shape[1] == out_ty.shape.raw()[1] {
        return false;
    }
    // :101-104 — VPU::getRequiredCMXSize({subviewInput}) — the
    // ArrayRef form (tile_utils.cpp:1213-1219): the sum of the
    // operand's total alloc size
    if in_ty.total_alloc_size() as i64 > cmx_size {
        return false;
    }
    // :106-121 — the RMS-clustering exclusion (E#-142502): a parent
    // Copy whose input chain (through PermuteCast/GenericReshape)
    // leads to a builtin_RMS SwKernel is NOT optimizable
    if let Some(parent_copy) = ctx.defining_op(input) {
        if ctx.op(parent_copy).name == OpName::new("VPUIP", "Copy") {
            let mut potential = ctx.defining_op(ctx.op(parent_copy).operands[0]);
            while let Some(op) = potential {
                let n = ctx.op(op).name.clone();
                if n == OpName::new("VPUIP", "PermuteCast")
                    || n == OpName::new("VPUIP", "GenericReshape")
                {
                    potential = ctx.defining_op(ctx.op(op).operands[0]);
                } else {
                    if n == OpName::new("VPUIP", "SW.Kernel") {
                        // getKernelFunction().getLeafReference() ==
                        // "builtin_RMS" — the substrate's
                        // kernel_function Str ("@VPU.SW::@builtin_RMS")
                        if let Some(Attribute::Str(kernel)) = ctx.get_attr(op, "kernel_function") {
                            let leaf = kernel.rsplit("::@").next().unwrap_or("");
                            if leaf == "builtin_RMS" {
                                return false;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    true
}

/// `areSubviewConsumersCompatible` (:126-200) — Some(maxRequiredCMX)
/// on success.
fn are_subview_consumers_compatible(ctx: &IrContext, sv: OpId, cmx_size: i64) -> Option<i64> {
    let sv_result = ctx.op(sv).results[0];
    // the substrate carries no distributed types (the module doc's
    // judgment) — hasDistributedConsumers stays false
    let mut has_non_distributed_consumers = false;
    let mut max_required_cmx: i64 = 0;
    let users = ctx.users(sv_result);
    if users.is_empty() {
        // :194-197 — no users at all: both flags false -> the mix
        // check fails
        return None;
    }
    for &child in &users {
        // :137-140 — every child must be a CopyOp
        if ctx.op(child).name != OpName::new("VPUIP", "Copy") {
            return None;
        }
        let copy_out = ctx.op(child).results[0];
        let copy_out_ty = ctx.value_type(copy_out).clone();
        // :145-148 — the copy must be to NNCMX
        if copy_out_ty.mem_kind != MemoryKind::CMX_NN {
            return None;
        }
        // :150-163 — the distributed-consumer classification: no
        // distributed types on the substrate -> the non-distributed
        // arm only
        has_non_distributed_consumers = true;
        for &grandchild in &ctx.users(copy_out) {
            // :166-170 — every grandchild must be a CONV NCEClusterTask
            if ctx.op(grandchild).name != OpName::new("VPUIP", "NCEClusterTask") {
                return None;
            }
            if ctx
                .get_attr(grandchild, "nce_task_type")
                .and_then(|a| a.as_int())
                != Some(TASK_CONV)
            {
                return None;
            }
            // :172-177 — skip topbuf -> Slice -> Copy -> NCE(weights):
            // the copy's result must be the task's INPUT activation
            // (operand 0)
            if ctx.op(grandchild).operands[0] != copy_out {
                return None;
            }
            // :179-190 — the CMX fit with the subview's top buffer:
            // getRequiredCMXSize(convOp) - copyOut + subview source
            let mut required = get_required_cmx_size(ctx, grandchild);
            required -= ctx.value_type(copy_out).total_alloc_size() as i64;
            required += ctx.value_type(ctx.op(sv).operands[0]).total_alloc_size() as i64;
            if required > cmx_size {
                return None;
            }
            if required > max_required_cmx {
                max_required_cmx = required;
            }
        }
    }
    // :194-197 — a mix of distributed and non-distributed consumers
    // (the distributed arm is unreachable on the substrate; the
    // empty-users case returned above)
    if !has_non_distributed_consumers {
        return None;
    }
    Some(max_required_cmx)
}

/// `VPUIP::getRequiredCMXSize(Operation*)` (utils/utils.cpp:2359-2385)
/// — the NCEClusterTask arm: the CMX operands, deduplicated, each
/// mapped through `returnNonViewLikeType` (the ViewLikeOpInterface
/// source chain), summed as total alloc sizes.
fn get_required_cmx_size(ctx: &IrContext, op: OpId) -> i64 {
    let mut counted: Vec<ValueId> = Vec::new();
    let mut total: i64 = 0;
    for &operand in &ctx.op(op).operands.clone() {
        if ctx.value_type(operand).mem_kind != MemoryKind::CMX_NN {
            continue;
        }
        if counted.contains(&operand) {
            continue;
        }
        counted.push(operand);
        total += non_view_like_type(ctx, operand).total_alloc_size() as i64;
    }
    total
}

/// `returnNonViewLikeType` (utils/utils.cpp:2345-2355) — walk the
/// ViewLikeOpInterface defining chain to the source type.
fn non_view_like_type(ctx: &IrContext, v: ValueId) -> NdType {
    let mut ty = ctx.value_type(v).clone();
    let mut cur = ctx.defining_op(v);
    while let Some(op) = cur {
        let n = ctx.op(op).name.clone();
        let is_view = n.dialect == "VPUIP"
            && crate::vpux::backend::vpux_ip::ops::PURE_VIEW_OPS.contains(&n.op.as_str());
        if !is_view {
            break;
        }
        ty = ctx.value_type(ctx.op(op).operands[0]).clone();
        cur = ctx.defining_op(ctx.op(op).operands[0]);
    }
    ty
}

/// `isParentCopyOptimizable` (:281-328).
fn is_parent_copy_optimizable(
    ctx: &IrContext,
    copy_parent: OpId,
    info: &SubviewSubgraphInfo,
    cmx_size: i64,
) -> Result<bool, PassError> {
    let copy_output = ctx.op(copy_parent).results[0];
    // :289-295 — the copy's users must be EXACTLY the group's
    // subviews (VPUX_THROW_WHEN on the malformed pattern)
    let copy_num_users = ctx.users(copy_output).len();
    if copy_num_users < info.subviews.len() {
        return Err(PassError {
            pass: PASS,
            message: "Copy op is not parent to all the subviews; malformed \
                      pattern. (optimize_subview_copies.cpp:291)"
                .into(),
        });
    }
    if copy_num_users > info.subviews.len() {
        return Ok(false);
    }
    // :297-302 — the parent copy must be FROM NNCMX
    let copy_input = ctx.op(copy_parent).operands[0];
    let copy_in_ty = ctx.value_type(copy_input).clone();
    if copy_in_ty.mem_kind != MemoryKind::CMX_NN {
        return Ok(false);
    }
    // :304-313 — the distributed check: no distributed types on the
    // substrate (the module doc's judgment) — the DUPLICATED gate is
    // vacuously passed
    // :315-325 — the CMX fit when the input is larger than the output
    let copy_input_size = copy_in_ty.total_alloc_size() as i64;
    let copy_output_size = ctx.value_type(copy_output).total_alloc_size() as i64;
    if copy_input_size > copy_output_size {
        let required = info.max_required_cmx + copy_input_size - copy_output_size;
        if required > cmx_size {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `getNewCMXType` (:217-237) — the non-distributed arm
/// (`changeShape(inputShape)`); the distributed arm is unreachable on
/// the substrate.
fn get_new_cmx_type(input: ValueId, copy_type: &NdType, ctx: &IrContext) -> NdType {
    let input_shape = ctx.value_type(input).shape.raw().to_vec();
    NdType {
        bounds: None,
        order_explicit: false,
        shape: crate::vpux::ir::types::Shape(input_shape),
        ..copy_type.clone()
    }
}

/// `createNewCopyOp` (:202-215) — the non-distributed arm: a
/// memref::alloc of the new type + Copy(input -> alloc), loc
/// appendLoc(copyLoc, "top_buf").
fn create_new_copy_op(
    ctx: &mut IrContext,
    input: ValueId,
    new_output_type: &NdType,
    anchor: OpId,
    copy_loc: &str,
) -> OpId {
    let new_cmx_buff = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![new_output_type.clone()],
        Some(format!("{copy_loc}top_buf")),
        InsertPos::Before(anchor),
    );
    let buff = ctx.op(new_cmx_buff).results[0];
    crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "Copy"),
        vec![input, buff],
        vec![new_output_type.clone()],
        Some(copy_loc.to_string()),
        InsertPos::After(new_cmx_buff),
    )
}

/// `moveSubviewsAfterCopy` (:239-279).
#[allow(unused_assignments)]
fn move_subviews_after_copy(
    ctx: &mut IrContext,
    input: ValueId,
    subviews: &[OpId],
) -> Result<(), PassError> {
    // :243-244 — the copy type of the first user Copy
    let first_user = ctx
        .users(ctx.op(subviews[0]).results[0])
        .into_iter()
        .next()
        .ok_or_else(|| PassError {
            pass: PASS,
            message: "moveSubviewsAfterCopy: the first subview has no Copy \
                      users (areSubviewConsumersCompatible's invariant)"
                .into(),
        })?;
    let copy_type = ctx.value_type(ctx.op(first_user).results[0]).clone();
    let mut new_type = get_new_cmx_type(input, &copy_type, ctx);
    let anchor = subviews[0];
    let loc = ctx.op(anchor).loc.clone().unwrap_or_default();

    let mut subview_input = input;
    let input_ty = ctx.value_type(input).clone();
    if input_ty.mem_kind != MemoryKind::CMX_NN {
        // :248-253 — a NEW Copy into a fresh CMX buffer (the top_buf)
        let new_copy_op = create_new_copy_op(ctx, input, &new_type, anchor, &loc);
        subview_input = ctx.op(new_copy_op).results[0];
    } else {
        // :254-261 — the input is already CMX: the new type takes the
        // input's strides (the DistributedCast arm is unreachable on
        // the substrate)
        new_type = NdType {
            bounds: None,
            order_explicit: false,
            strides: Some(input_ty.get_strides()),
            ..new_type
        };
    }
    // :265-276 — one CMX subview per old subview, the child copies die
    for &sv in subviews {
        let old_result = ctx.op(sv).results[0];
        let old_ty = ctx.value_type(old_result).clone();
        let offsets = ctx
            .get_attr(sv, "static_offsets")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let sizes = ctx
            .get_attr(sv, "static_sizes")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let strides_attr = ctx.get_attr(sv, "static_strides").cloned();
        // SubViewOp::create over subviewInput — the window KEEPS the
        // source's strides (the substrate's SubView convention, the
        // bufferize's own createSubviewOp), the memory space follows
        // the source
        let src_ty = ctx.value_type(subview_input).clone();
        let cmx_sv_ty = NdType {
            bounds: None,
            order_explicit: false,
            strides: Some(src_ty.get_strides()),
            mem_kind: src_ty.mem_kind,
            ..old_ty
        };
        let cmx_subview = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![subview_input],
            vec![cmx_sv_ty],
            Some(format!(
                "{}cmxsubview",
                ctx.op(sv).loc.clone().unwrap_or_default()
            )),
            InsertPos::Before(anchor),
        );
        ctx.set_attr(cmx_subview, "static_offsets", Attribute::IntArray(offsets));
        ctx.set_attr(cmx_subview, "static_sizes", Attribute::IntArray(sizes));
        if let Some(s) = strides_attr {
            ctx.set_attr(cmx_subview, "static_strides", s);
        }
        let cmx_result = ctx.op(cmx_subview).results[0];
        // :272-275 — replace the child Copy outputs with the subview
        // output, erase the copies (early-inc over a snapshot)
        for &copy_op in &ctx.users(old_result) {
            ctx.replace_all_uses_with(ctx.op(copy_op).results[0], cmx_result);
            ctx.erase_op(copy_op);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, Shape};
    use crate::vpux::passes::PassContext;

    /// The substrate builder helpers shared by the vpux_ip pass tests:
    /// a module-block func body, an alloc, a Copy, a SubView with the
    /// static attrs.
    fn ddr_cmx_pair(ctx: &mut IrContext, c: i64, c_slice: i64) -> (OpId, OpId, OpId) {
        let mb = ctx.module_block();
        let mk = |shape: &[i64], mem: MemoryKind| NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(shape.to_vec()),
            order: DimsOrder::from_num_dims(4),
            elem_type: ElemType::F16,
            mem_kind: mem,
            strides: None,
            quant: None,
        };
        let parent_in = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![mk(&[1, c, 1, 1], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(mb),
        );
        let parent_buff = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![mk(&[1, c, 1, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(mb),
        );
        let parent_copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ctx.op(parent_in).results[0], ctx.op(parent_buff).results[0]],
            vec![mk(&[1, c, 1, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(mb),
        );
        let sv = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![ctx.op(parent_copy).results[0]],
            vec![mk(&[1, c_slice, 1, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(mb),
        );
        ctx.set_attr(sv, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
        ctx.set_attr(
            sv,
            "static_sizes",
            Attribute::IntArray(vec![1, c_slice, 1, 1]),
        );
        (parent_copy, sv, parent_in)
    }

    fn child_copy_and_conv(ctx: &mut IrContext, sv: OpId, c_slice: i64) -> (OpId, OpId) {
        let mb = ctx.module_block();
        let mk = |shape: &[i64], mem: MemoryKind| NdType {
            bounds: None,
            order_explicit: false,
            shape: Shape(shape.to_vec()),
            order: DimsOrder::from_num_dims(4),
            elem_type: ElemType::F16,
            mem_kind: mem,
            strides: None,
            quant: None,
        };
        let cmx_buff = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![mk(&[1, c_slice, 1, 1], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(mb),
        );
        let child = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ctx.op(sv).results[0], ctx.op(cmx_buff).results[0]],
            vec![mk(&[1, c_slice, 1, 1], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(mb),
        );
        let conv = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "NCEClusterTask"),
            vec![ctx.op(child).results[0]],
            vec![mk(&[1, c_slice, 1, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(mb),
        );
        ctx.set_attr(
            conv,
            "nce_task_type",
            Attribute::Int {
                value: TASK_CONV,
                width: 64,
            },
        );
        (child, conv)
    }

    #[test]
    fn subview_moves_into_cmx_and_copies_die() {
        let mut ctx = IrContext::default();
        let _mb = ctx.module_block();
        // 1x1536x1x1 -> 1x128x1x1 (the LLM's q/k/v head slice)
        let (parent_copy, sv, _parent_in) = ddr_cmx_pair(&mut ctx, 1536, 128);
        let (child, _conv) = child_copy_and_conv(&mut ctx, sv, 128);
        let pc = PassContext::default();
        OptimizeSubviewCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        // the parent copy, the child copy, and the old subview are ALL
        // gone; one new CMX subview remains
        let names: Vec<String> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .map(|o| format!("{}.{}", ctx.op(o).name.dialect, ctx.op(o).name.op))
            .collect();
        assert!(!names.contains(&"VPUIP.Copy".to_string()), "{names:?}");
        let sv_count = names.iter().filter(|n| *n == "VPUIP.SubView").count();
        assert_eq!(sv_count, 1, "{names:?}");
        // the new subview's result is CMX
        let new_sv = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|o| ctx.op(*o).name == OpName::new("VPUIP", "SubView"))
            .unwrap();
        assert_eq!(
            ctx.value_type(ctx.op(new_sv).results[0]).mem_kind,
            MemoryKind::CMX_NN
        );
        // the conv's operand 0 now reads the CMX subview
        let conv = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|o| ctx.op(*o).name == OpName::new("VPUIP", "NCEClusterTask"))
            .unwrap();
        assert_eq!(ctx.op(conv).operands[0], ctx.op(new_sv).results[0]);
        // the erased ids are tombstoned
        assert!(ctx.op(parent_copy).block.is_none());
        assert!(ctx.op(child).block.is_none());
    }

    #[test]
    fn rms_parent_is_excluded() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (parent_copy, sv, _parent_in) = ddr_cmx_pair(&mut ctx, 1536, 128);
        let _ = child_copy_and_conv(&mut ctx, sv, 128);
        // the parent copy's input becomes a builtin_RMS SwKernel result
        // (retarget the copy's operand 0 — the exclusion walks
        // parentCopy->getOperand(0).getDefiningOp())
        let rms_ty = NdType::new(
            Shape(vec![1, 1536, 1, 1]),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::CMX_NN,
        );
        let rms = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "SW.Kernel"),
            vec![],
            vec![rms_ty],
            None,
            InsertPos::BlockEnd(mb),
        );
        ctx.set_attr(
            rms,
            "kernel_function",
            Attribute::Str("@VPU.SW::@builtin_RMS".into()),
        );
        ctx.op_mut(parent_copy).operands[0] = ctx.op(rms).results[0];
        let pc = PassContext::default();
        OptimizeSubviewCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        // nothing moved: the copies stay
        let copy_count = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|o| ctx.op(*o).name == OpName::new("VPUIP", "Copy"))
            .count();
        assert_eq!(copy_count, 2, "the RMS parent must be excluded");
    }

    #[test]
    fn non_conv_consumer_blocks_the_move() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_parent_copy, sv, _parent_in) = ddr_cmx_pair(&mut ctx, 1536, 128);
        let (child, _conv) = child_copy_and_conv(&mut ctx, sv, 128);
        // a second grandchild on the child copy's result: another
        // NCEClusterTask (not operand 0) — retype it as a non-CONV task
        let mk = NdType::new(
            Shape(vec![1, 128, 1, 1]),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::DDR,
        );
        let child_out = ctx.op(child).results[0];
        let other = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "NCEClusterTask"),
            vec![child_out],
            vec![mk],
            None,
            InsertPos::BlockEnd(mb),
        );
        ctx.set_attr(
            other,
            "nce_task_type",
            Attribute::Int {
                value: 2, // MAXPOOL — not CONV
                width: 64,
            },
        );
        let pc = PassContext::default();
        OptimizeSubviewCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        let copy_count = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|o| ctx.op(*o).name == OpName::new("VPUIP", "Copy"))
            .count();
        assert_eq!(copy_count, 2, "the non-CONV consumer must block the move");
    }

    #[test]
    fn extra_parent_user_blocks_parent_removal_but_moves_subviews() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (parent_copy, sv, _parent_in) = ddr_cmx_pair(&mut ctx, 1536, 128);
        let (child, _conv) = child_copy_and_conv(&mut ctx, sv, 128);
        // an extra consumer of the parent copy's result (a second
        // subview NOT in a valid pattern — e.g. a 2D subview)
        let mk = NdType::new(
            Shape(vec![128]),
            DimsOrder::from_num_dims(1),
            ElemType::F16,
            MemoryKind::DDR,
        );
        let parent_out = ctx.op(parent_copy).results[0];
        let sv2 = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "SubView"),
            vec![parent_out],
            vec![mk],
            None,
            InsertPos::BlockEnd(mb),
        );
        ctx.set_attr(sv2, "static_offsets", Attribute::IntArray(vec![0]));
        ctx.set_attr(sv2, "static_sizes", Attribute::IntArray(vec![128]));
        let pc = PassContext::default();
        OptimizeSubviewCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        // the parent copy SURVIVES (copyNumUsers 2 > subviews 1), the
        // child copy dies, the valid subview moved to CMX
        assert!(ctx.op(parent_copy).block.is_some());
        assert!(ctx.op(child).block.is_none());
        let cmx_sv = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|o| {
                ctx.op(*o).name == OpName::new("VPUIP", "SubView")
                    && ctx.value_type(ctx.op(*o).results[0]).mem_kind == MemoryKind::CMX_NN
            })
            .count();
        assert_eq!(cmx_sv, 1);
    }

    #[test]
    fn ddr_source_creates_the_top_buf_copy() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        // a source that is a plain DDR value (no parent copy): the
        // createNewCopyOp arm — a new alloc + Copy into CMX
        let mk = |shape: &[i64], mem: MemoryKind| {
            NdType::new(
                Shape(shape.to_vec()),
                DimsOrder::from_num_dims(4),
                ElemType::F16,
                mem,
            )
        };
        let ddr_src = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![mk(&[1, 1536, 1, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(mb),
        );
        let ddr_src_v = ctx.op(ddr_src).results[0];
        let sv = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "SubView"),
            vec![ddr_src_v],
            vec![mk(&[1, 128, 1, 1], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(mb),
        );
        ctx.set_attr(sv, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
        ctx.set_attr(sv, "static_sizes", Attribute::IntArray(vec![1, 128, 1, 1]));
        let (child, _conv) = child_copy_and_conv(&mut ctx, sv, 128);
        let pc = PassContext::default();
        OptimizeSubviewCopiesPass
            .run(&mut ctx, &pc)
            .expect("the pass runs");
        // the old child copy dies; ONE new Copy (the top_buf copy)
        // remains, feeding the CMX subview
        assert!(ctx.op(child).block.is_none());
        let copies: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|o| ctx.op(*o).name == OpName::new("VPUIP", "Copy"))
            .collect();
        assert_eq!(copies.len(), 1);
        assert_eq!(
            ctx.value_type(ctx.op(copies[0]).results[0]).mem_kind,
            MemoryKind::CMX_NN
        );
    }
}
