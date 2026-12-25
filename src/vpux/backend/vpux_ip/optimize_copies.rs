//! OptimizeCopies — translated 1:1
//! (dialect/VPUIP/transforms/passes/optimize_copies.cpp, 4034 l; the
//! first member of the optimize-copies sub-pipeline,
//! dialect/VPUIP/transforms/pipelines.cpp:72). This module carries the
//! patterns the result chains exercise:
//!
//! - `CopyOpSequence` (:401-578): a Copy whose input is another
//!   Copy's result (the parent's output buffer an allocation) folds to
//!   ONE Copy(grandparent input → this Copy's output buffer) — the
//!   non-distributed `reduce()` (:532-538:
//!   `replaceOpWithNewOp<CopyOp>(copyOp, parentCopyOp.getInput(),
//!   copyOp.getOutputBuff())` + the dead parent's erasure). On the m4
//!   result chain this collapses the scratch-copy ladder the view
//!   moves leave behind (Copy(CMX-cast-chain → DDR scratch) +
//!   Copy(scratch → the net output) → ONE Copy(CMX → the net output)
//!   — the golden's single result DMA).
//! - `RemoveUnusedCopyOp` (:341-399): a Copy whose result has no uses
//!   and whose output buffer is a private allocation dies with its
//!   alloc.
//! - `DDRToDDRCopy` (:1210-1786, MILE-48): the DDR2DDR copy family —
//!   `isDDR2DDRCopyInput`/`removeDDR2DDRCopyInput` and
//!   `isDDR2DDRConcatInput`/`removeDDR2DDRConcatInput` (benefit [2],
//!   between CMXToCMXCopy and ConcatViewWithCopy). THE LLM ROOT: the
//!   rotary pad_filter cluster's Expand input-copy — without it,
//!   ConcatViewWithCopy fires on the Expand's outer ConcatView and
//!   the cluster's DMA decomposition diverges from the reference (the
//!   scheduler head rotation). The distributed arms
//!   (isDDR2DDROutput/isParallelDDR2DDROutput) decline on this
//!   substrate (no distributed operand).
//!
//! The remaining patterns (the distributed fuse family,
//! FuseCopyThroughReshape, SubViewWithCopy,
//! CopyOpSequenceWithSubview, GatherDMAWithSubview) are LOUD gaps —
//! no corpus chain carries their root forms (the wave-6 corpus
//! census; each cites its match root below). ConcatViewWithCopy
//! (:2121-2276) carries BOTH the no-PermuteCast arm (the corpus
//! form) and the PermuteCast arm (:2131-2137/:2148-2271 — the LFM
//! conv-gating scaleshift class, round 28: ConcatView ->
//! PermuteCast -> Copy(DDR->CMX), the staging buffer retyped to the
//! PermuteCast input's form, the halves re-targeted into its
//! SubViews, the staging Copy replaced by a NEW PermuteCast over the
//! new CMX concat).

use crate::vpux::backend::vpux_ip::ops::{get_required_cmx_size, is_pure_view_op};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.OptimizeCopies";

/// `VPU::getTotalCMXSize` (dialect/VPU/IR/attributes.cpp:147-160) —
/// the effective CMX on the golden NPU40XX config for this graph:
/// availableMemory(CMX_NN) − reservedCMX. TRACE-PINNED at 1,471,472 B
/// (the same value the tiling thresholds and CMXConcat resolve against
/// — see tiling_strategy_assignment.rs; the reference's own LFM
/// tiling trace confirms cmxThreshold = ceil(CMX × 0.25) = 367,868).
const TOTAL_CMX_SIZE: i64 = 1_471_472;

pub struct OptimizeCopiesPass;

impl Pass for OptimizeCopiesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/optimize_copies.cpp:341-399 (RemoveUnusedCopyOp) + :401-726 (CopyOpSequence, the non-distributed reduce arm :532-538) + :970-1179 (CMXToCMXCopy: isInputCompatible :1028-1066 over VPUIP::getRequiredCMXSize utils.cpp:2359-2385 + VPU::getTotalCMXSize attributes.cpp:147-160, the simple no-SubView arm :1163-1175) + :1210-1786 (DDRToDDRCopy: isDDR2DDRCopyInput :1222-1263 / removeDDR2DDRCopyInput :1505-1519 + isDDR2DDRConcatInput :1427-1517 / removeDDR2DDRConcatInput :1704-1753) + :2121-2276 (ConcatViewWithCopy: isLegalConcatViewPattern :2089-2110 / hasLegalCopyUser :1927-1945, the no-PermuteCast arm + the PermuteCast arm :2131-2137/:2148-2271 over getPermuteCastInputBufferType :1817-1840 + hasLayerOutputUser :1867-1895 — the LFM conv-gating scaleshift class, round 28)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // the greedy fixpoint (applyPatternsAndFoldGreedily)
        loop {
            let mut changed = false;
            // a snapshot entry may be erased by an earlier sweep — the
            // tombstone guard (the arena drops a detached op's
            // operands/results; the stale-read the old leak masked was
            // a latent bug: a later sweep could rewrite an ERASED copy)
            let live = |ctx: &IrContext, o: OpId| {
                let (idx, len) = (o.0 as usize, ctx.ops.len());
                idx < len && ctx.ops[idx].block.is_some()
            };
            let copies: Vec<OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "Copy"))
                .collect();
            for &c in &copies {
                if !live(ctx, c) {
                    continue;
                }
                changed |= remove_unused_copy_op(ctx, c);
            }
            for &c in &copies {
                if !live(ctx, c) {
                    continue;
                }
                changed |= copy_op_sequence(ctx, c)?;
            }
            for &c in &copies {
                if !live(ctx, c) {
                    continue;
                }
                changed |= cmx_to_cmx_copy(ctx, c)?;
            }
            // DDRToDDRCopy — benefit [2], between CMXToCMXCopy [1] and
            // ConcatViewWithCopy [3] (safeRunOnFunc :3963-3980): the
            // priority that shapes the rotary pad_filter cluster
            for &c in &copies {
                if !live(ctx, c) {
                    continue;
                }
                changed |= ddr_to_ddr_copy(ctx, c)?;
            }
            let concats: Vec<OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "ConcatView"))
                .collect();
            for &cv in &concats {
                if !live(ctx, cv) {
                    continue;
                }
                changed |= concat_view_with_copy(ctx, cv)?;
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }
}

/// getLayerOutputs (ops_interfaces.cpp:244-251) — the trailing
/// output-buffer operand range (outNum = the result count).
fn layer_outputs(ctx: &IrContext, layer: OpId) -> Vec<ValueId> {
    let operands = ctx.op(layer).operands.clone();
    let out_num = ctx.op(layer).results.len();
    assert!(
        operands.len() >= out_num,
        "Operands are expected to include output buffers"
    );
    operands[operands.len() - out_num..].to_vec()
}

/// mlir Value::setType.
fn set_value_type(ctx: &mut IrContext, v: ValueId, ty: NdType) {
    ctx.values[v.0 as usize].ty = ty;
}

/// isExcludedUser (:801-816): the ConcatView direct user (and the
/// DistributedCast feeding one) keeps its form.
fn is_excluded_user(ctx: &IrContext, op: OpId) -> bool {
    if ctx.op(op).name == OpName::new("VPUIP", "ConcatView") {
        return true;
    }
    if ctx.op(op).name == OpName::new("VPUIP", "DistributedCast") {
        let r = ctx.op(op).results[0];
        let users = ctx.users(r);
        if users.len() == 1 && ctx.op(users[0]).name == OpName::new("VPUIP", "ConcatView") {
            return true;
        }
    }
    false
}

/// `CMXToCMXCopy` (:970-1179), the isInputCompatible arm (:1028-1066)
/// + the SIMPLE no-SubView arm (:1163-1175):/// a CMX→CMX Copy with EQUAL input/output types and a compatible input
/// is removed — every user of the copy's output reads the input
/// directly (`replaceAllUsesWith(copyOp.getOutput(), copyOp.getInput())`
/// + erase). isInputCompatible (:1028-1066, the LFM round-15
/// translation): a SubView input runs the CMX-OOM check — the per-user
/// `VPUIP::getRequiredCMXSize` (utils.cpp:2359-2385, the
/// returnNonViewLikeType walk) minus the copy input's size plus the
/// SubView SOURCE's size vs `VPU::getTotalCMXSize` (attributes.cpp:
/// 147-160, the trace-pinned 1,471,472 B); a dynamic_tile SW-kernel
/// user keeps the copy (the runtime-shaped-tile class,
/// sw_utils.cpp:457-461). The SubView-output concat arm (:1086-1161)
/// and the distributed arms are LOUD (no corpus member carries them).
/// MNIST2 RECONCILE: this lands with the CopyOpSequence reduce — the
/// inter-task CMX→DDR→CMX bounce folds to ONE CMX→CMX copy which this
/// arm then eliminates (the reference's final direct task-to-task
/// buffer form).
fn cmx_to_cmx_copy(ctx: &mut IrContext, copy: OpId) -> Result<bool, PassError> {
    use crate::vpux::ir::types::MemoryKind;
    let input = ctx.op(copy).operands[0];
    let out_buff = ctx.op(copy).operands[1];
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = ctx.value(out_buff).ty.clone();
    // :1010-1013 — only redundant CMX2CMX copies
    if !(in_ty.mem_kind == MemoryKind::CMX_NN && out_ty.mem_kind == MemoryKind::CMX_NN) {
        return Ok(false);
    }
    // (no DistributedCast producer exists on this substrate — the
    // :1017 distributedCast is null; the distributed
    // isDistributedInOutCompatible arm :1067-1068 stays unreachable,
    // hasDistributedOperand false throughout)
    //
    // isInputCompatible (:1028-1066) — the non-distributed arm: the
    // SubView-input CMX-OOM check + the dynamic_tile SW-kernel-user
    // gate. If the copy folds, every user of its output reads the
    // SubView result instead — the SubView's SOURCE buffer stays
    // resident in CMX, so each user's demand must still fit
    let mut is_input_compatible = true;
    if let Some(def) = ctx.defining_op(input) {
        if ctx.op(def).name == OpName::new("VPUIP", "SubView") {
            // :1036-1039 — newInputCmxSize = the SubView SOURCE type's
            // total alloc size (the full backing buffer, NOT the window)
            let new_input_cmx_size = ctx
                .value(ctx.op(def).operands[0])
                .ty
                .total_alloc_size_span() as i64;
            for u in ctx.users(ctx.op(copy).results[0]) {
                let mut required_cmx = get_required_cmx_size(ctx, u);
                required_cmx -= in_ty.total_alloc_size_span() as i64;
                required_cmx += new_input_cmx_size;
                if required_cmx > TOTAL_CMX_SIZE {
                    is_input_compatible = false;
                    break;
                }
            }
        }
    }
    // :1053-1064 — TileOp's required CMX is always bigger than
    // CopyOp's; a dynamic_tile SW-kernel user keeps the copy (the
    // runtime-shaped-tile class — compile-time shapes coincide, the
    // runtime ones do not)
    'tile: for &r in &ctx.op(copy).results.clone() {
        for u in ctx.users(r) {
            if ctx.op(u).name == OpName::new("VPUIP", "SW.Kernel") {
                // getSwKernelEntryName(swKernelOp) == "dynamic_tile"
                // (sw_utils.cpp:457-461) — the substrate's
                // kernel_function Str form is "@VPU.SW::@dynamic_tile"
                if let Some(sym) = ctx.get_attr(u, "kernel_function").and_then(|a| a.as_str()) {
                    if sym.contains("dynamic_tile") {
                        is_input_compatible = false;
                        break 'tile;
                    }
                }
            }
        }
    }
    // the copySubView arm (:1086-1186) — the CMX Concat case: the
    // copy's output_buff is a SubView of the concat master buffer;
    // the parent NCE writes the window directly and the Copy
    // disappears (the non-distributed form — the LLM graph's; the
    // distributed arms stay loud)
    if let Some(copy_sub_view) = ctx.defining_op(out_buff) {
        if ctx.op(copy_sub_view).name == OpName::new("VPUIP", "SubView") {
            return cmx_to_cmx_copy_sub_view(ctx, copy, copy_sub_view);
        }
    }
    // :1163-1165 — the equal-type + compatible gate
    if in_ty != out_ty || !is_input_compatible {
        return Ok(false);
    }
    // replaceAllUsesWith(output, input) + erase (:1166-1168)
    let old_result = ctx.op(copy).results[0];
    ctx.replace_all_uses_with(old_result, input);
    ctx.erase_op(copy);
    Ok(true)
}

/// The copySubView arm of `CMXToCMXCopy` (:1086-1186, the
/// NON-DISTRIBUTED form — the LLM graph's CMX-Concat case; the
/// distributed/DistributedCast arms stay unmodelled):
///
/// ```text
///     Copy(DDR2CMX)                Copy(DDR2CMX)  SubView
///          |                                \     /
///        NCEOp           SubView   =>        NCEOp
///           \         /
///          Copy(CMX2CMX)
/// ```
///
/// the parent NCE's output buffer becomes the SubView window (its
/// result retyped to the window's type), every user of the replaced
/// output-buffer value reads the SubView result, the Copy's users
/// read the NCE's result directly, the master buffer hoists, and the
/// Copy dies. `handleStrideForOtherUsers` (:943-958) then either
/// inserts the DDR-bounce Copy pair (a non-Copy/non-excluded user of
/// the now-strided result) or propagates the strides through
/// QuantizeCast chains.
fn cmx_to_cmx_copy_sub_view(
    ctx: &mut IrContext,
    copy: OpId,
    copy_sub_view: OpId,
) -> Result<bool, PassError> {
    let input = ctx.op(copy).operands[0];
    // :1101-1104 — parentNCE = the copy input's defining op (no
    // DistributedCast on this substrate)
    let Some(parent_nce) = ctx.defining_op(input) else {
        return Ok(false);
    };
    // :1106-1109 — non-distributed: the input's producer must be an
    // NCEClusterTask
    if ctx.op(parent_nce).name != OpName::new("VPUIP", "NCEClusterTask") {
        return Ok(false);
    }
    // getRootAlloc<memref::AllocOp> (utils.hpp:127-141) over the
    // SubView's source — the plain-alloc root, or the GroupSparseBuffer
    // whose data (+ sparsity map) are plain allocs
    let copy_sub_view_input = ctx.op(copy_sub_view).operands[0];
    let is_plain_alloc = |v: ValueId| {
        ctx.defining_op(v)
            .map(|d| ctx.op(d).name == OpName::new("memref", "alloc"))
            .unwrap_or(false)
    };
    let master_buffer = match ctx.defining_op(copy_sub_view_input) {
        Some(g) if ctx.op(g).name == OpName::new("VPUIP", "GroupSparseBuffer") => {
            if !is_plain_alloc(ctx.op(g).operands[0]) {
                return Ok(false);
            }
            if ctx.op(g).operands.len() > 1 && !is_plain_alloc(ctx.op(g).operands[1]) {
                return Ok(false);
            }
            g
        }
        Some(a) if ctx.op(a).name == OpName::new("memref", "alloc") => a,
        _ => return Ok(false), // "source isn't master buffer"
    };
    // :1122-1124 — moveRootAllocBefore(copySubView, parentNCE): the
    // SubView moves before the parent NCE (the grouped-operand hoist
    // arm is for GroupSparseBuffer ROOTS — copySubView never is one)
    ctx.move_before(copy_sub_view, parent_nce);
    // findMatchingResultIndex (:963-968) — the copy input's position
    // among the parent NCE's results
    let output_buff_index = ctx
        .op(parent_nce)
        .results
        .iter()
        .position(|&r| r == input)
        .expect("the copy input is a parent NCE result");
    let orig_type = ctx
        .value(ctx.op(parent_nce).results[output_buff_index])
        .ty
        .clone();
    let outs = layer_outputs(ctx, parent_nce);
    let out_val = outs[output_buff_index];
    // :1136-1145 — at most one NCEClusterTask user may WRITE this
    // buffer via its own output_buff
    let mut unique_nce_users = 0;
    for &u in &ctx.users(out_val) {
        if ctx.op(u).name == OpName::new("VPUIP", "NCEClusterTask")
            && layer_outputs(ctx, u).contains(&out_val)
        {
            unique_nce_users += 1;
        }
    }
    if unique_nce_users > 1 {
        return Ok(false);
    }
    // updateParentNCEOp (:1126-1133, :1159-1160): the result retyped
    // to the SubView's type; the output-buffer value's users (the
    // parent's own operand slot included — mlir RAUW semantics) read
    // the SubView result
    let sv_result = ctx.op(copy_sub_view).results[0];
    let sv_ty = ctx.value(sv_result).ty.clone();
    let nce_result = ctx.op(parent_nce).results[output_buff_index];
    set_value_type(ctx, nce_result, sv_ty.clone());
    ctx.replace_all_uses_with(out_val, sv_result);
    // :1163-1165 — the Copy's users read the NCE result; the Copy dies
    let copy_result = ctx.op(copy).results[0];
    ctx.replace_all_uses_with(copy_result, nce_result);
    ctx.erase_op(copy);
    // rearrangeOperations(masterBuffer, copySubView, false) (:133-151):
    // a plain alloc root hoists to the front of ITS FUNCTION's entry
    // block (getParentOfType<func::FuncOp>.getBody().front() — the ops
    // live inside the net func, NOT the module block); otherwise the
    // master moves before the SubView when the SubView precedes it
    let master_block = ctx
        .parent_block_of_value(ctx.op(master_buffer).results[0])
        .expect("the master buffer's block");
    let first_op = ctx.block(master_block).ops[0];
    if ctx.op(master_buffer).name == OpName::new("memref", "alloc") {
        ctx.move_before(master_buffer, first_op);
    } else {
        // isBeforeInBlock(copySubView, masterBuffer) — the SubView was
        // just moved before the parent NCE; the master (a
        // GroupSparseBuffer) hoists before it when it now follows
        ctx.move_before(master_buffer, copy_sub_view);
        for &g in &ctx.op(master_buffer).operands.clone() {
            if let Some(d) = ctx.defining_op(g) {
                if ctx.op(d).name == OpName::new("memref", "alloc") {
                    ctx.move_before(d, master_buffer);
                }
            }
        }
    }
    // handleStrideForOtherUsers (:943-958) over the retyped result
    handle_stride_for_other_users(ctx, parent_nce, output_buff_index, orig_type)?;
    Ok(true)
}

/// `handleStrideForOtherUsers` (:943-958) — the non-distributed arm:
/// needInsertCopies decides between the DDR-bounce Copy pair and the
/// stride propagation through QuantizeCast chains.
fn handle_stride_for_other_users(
    ctx: &mut IrContext,
    parent: OpId,
    result_index: usize,
    orig_type: NdType,
) -> Result<(), PassError> {
    let result = ctx.op(parent).results[result_index];
    if need_insert_copies(ctx, result) {
        // insertCopiesAfterNCETask (:898-917) — NCE result -> DDR ->
        // CMX, every non-excluded user retargeted to the final Copy
        use crate::vpux::ir::{create_op_at, InsertPos};
        let ddr_ty = NdType {
            bounds: None,
            order_explicit: false,
            mem_kind: crate::vpux::ir::types::MemoryKind::DDR,
            ..orig_type.clone()
        };
        let ddr_alloc = create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ddr_ty.clone()],
            Some(format!(
                "{}new_DDR_buffer",
                ctx.op(parent).loc.clone().unwrap_or_default()
            )),
            InsertPos::After(parent),
        );
        let copy_to_ddr = create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![result, ctx.op(ddr_alloc).results[0]],
            vec![ddr_ty.clone()],
            Some(format!(
                "{}stride_to_compact",
                ctx.op(parent).loc.clone().unwrap_or_default()
            )),
            InsertPos::After(ddr_alloc),
        );
        let cmx_alloc = create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![orig_type.clone()],
            Some(format!(
                "{}new_CMX_buffer",
                ctx.op(parent).loc.clone().unwrap_or_default()
            )),
            InsertPos::After(copy_to_ddr),
        );
        let copy_to_cmx = create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ctx.op(copy_to_ddr).results[0], ctx.op(cmx_alloc).results[0]],
            vec![orig_type.clone()],
            ctx.op(parent).loc.clone(),
            InsertPos::After(cmx_alloc),
        );
        // replaceUsesWithIf(result, copyToCMX result): every user but
        // the first Copy and the excluded users
        let new_res = ctx.op(copy_to_cmx).results[0];
        let users: Vec<OpId> = ctx.users(result);
        for u in users {
            if u == copy_to_ddr || is_excluded_user(ctx, u) {
                continue;
            }
            // swap this user's operand occurrences of `result`
            let slots: Vec<usize> = ctx
                .op(u)
                .operands
                .iter()
                .enumerate()
                .filter(|(_, &v)| v == result)
                .map(|(i, _)| i)
                .collect();
            for i in slots {
                ctx.set_operand(u, i, new_res);
            }
        }
    } else {
        // propagateStrideInfo (:840-894) — the compact-strides exit
        let ty = ctx.value(result).ty.clone();
        let mut compact = ty.clone();
        compact.strides = None;
        let is_compact = match &ty.strides {
            Some(st) => *st == compact.get_strides(),
            None => true,
        };
        if !is_compact {
            let parent_strides = ty.get_strides();
            let users: Vec<OpId> = ctx.users(result);
            for u in users {
                if is_excluded_user(ctx, u) {
                    continue;
                }
                if ctx.op(u).name == OpName::new("VPUIP", "Copy") {
                    continue;
                }
                if ctx.op(u).name == OpName::new("VPUIP", "QuantizeCast") {
                    let new_ty = NdType {
                        bounds: None,
                        order_explicit: false,
                        strides: Some(parent_strides.clone()),
                        ..ctx.value(ctx.op(u).results[0]).ty.clone()
                    };
                    set_value_type(ctx, ctx.op(u).results[0], new_ty);
                    propagate_stride_info(ctx, u, 0)?;
                    continue;
                }
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "propagateStrideInfo: unsupported user {} of the retyped NCE result \
                         (optimize_copies.cpp:890)",
                        ctx.op(u).name
                    ),
                });
            }
        }
    }
    Ok(())
}

/// `propagateStrideInfo` (:840-894) — the recursive QuantizeCast-arm
/// body (the top-level dispatch lives in handle_stride_for_other_users).
fn propagate_stride_info(
    ctx: &mut IrContext,
    parent: OpId,
    result_index: usize,
) -> Result<(), PassError> {
    let result = ctx.op(parent).results[result_index];
    let ty = ctx.value(result).ty.clone();
    let mut compact = ty.clone();
    compact.strides = None;
    let is_compact = match &ty.strides {
        Some(st) => *st == compact.get_strides(),
        None => true,
    };
    if is_compact {
        return Ok(());
    }
    let parent_strides = ty.get_strides();
    let users: Vec<OpId> = ctx.users(result);
    for u in users {
        if is_excluded_user(ctx, u) {
            continue;
        }
        if ctx.op(u).name == OpName::new("VPUIP", "Copy") {
            continue;
        }
        if ctx.op(u).name == OpName::new("VPUIP", "QuantizeCast") {
            let new_ty = NdType {
                bounds: None,
                order_explicit: false,
                strides: Some(parent_strides.clone()),
                ..ctx.value(ctx.op(u).results[0]).ty.clone()
            };
            set_value_type(ctx, ctx.op(u).results[0], new_ty);
            propagate_stride_info(ctx, u, 0)?;
            continue;
        }
        return Err(PassError {
            pass: PASS,
            message: format!(
                "propagateStrideInfo: unsupported user {} (optimize_copies.cpp:890)",
                ctx.op(u).name
            ),
        });
    }
    Ok(())
}

/// `needInsertCopies` (:823-838): a non-Copy, non-excluded user of the
/// (view-op-recursive) result forces the Copy pair.
fn need_insert_copies(ctx: &IrContext, result: ValueId) -> bool {
    if ctx.users(result).is_empty() {
        return false;
    }
    for u in ctx.users(result) {
        if is_pure_view_op(ctx, u) {
            if is_excluded_user(ctx, u) {
                continue;
            }
            // QuantizeCast recurses (the stride passes through)
            if ctx.op(u).name == OpName::new("VPUIP", "QuantizeCast") {
                if need_insert_copies(ctx, ctx.op(u).results[0]) {
                    return true;
                }
                continue;
            }
            return true;
        }
        if ctx.op(u).name != OpName::new("VPUIP", "Copy") {
            return true;
        }
    }
    false
}

/// `DDRToDDRCopy` (:1210-1208, matchAndRewrite :1746-1786) — the
/// DDR2DDR copy family, benefit [2] (safeRunOnFunc :3963-3980: between
/// CMXToCMXCopy [1] and ConcatViewWithCopy [3] — the priority that
/// decides the rotary pad_filter cluster's shape). THE MILE-48 ROOT:
/// without this pattern, `ConcatViewWithCopy` fires on the Expand's
/// outer ConcatView (each input copy retargeted onto a SubView of the
/// NCE-input CMX buffer — the zeros straight into CMX, the inner
/// concat DMA'd separately), where the reference runs
/// `isDDR2DDRConcatInput` + `removeDDR2DDRConcatInput` FIRST (the
/// concat's own buffer dies, the concat writes the expanded buffer's
/// window, the outer DDR→CMX Copy survives as ONE DMA) — the
/// one-op head rotation the whole barrier cascade inherits.
///
/// The two distributed arms (`isDDR2DDROutput` :1354-1371,
/// `isParallelDDR2DDROutput` :1373-1400) require the input's producer
/// to carry a distributed operand — nothing is distributed on this
/// substrate (the 1-tile oracle descriptor), both decline (recorded).
fn ddr_to_ddr_copy(ctx: &mut IrContext, copy: OpId) -> Result<bool, PassError> {
    use crate::vpux::ir::types::MemoryKind;
    // hasDistributedOperand(copyOp) (:1748-1750) — no distributed
    // operand exists on this substrate
    let input = ctx.op(copy).operands[0];
    let out_buff = ctx.op(copy).operands[1];
    if ctx.value(input).ty.mem_kind != MemoryKind::DDR
        || ctx.value(out_buff).ty.mem_kind != MemoryKind::DDR
    {
        return Ok(false);
    }
    if is_ddr2ddr_copy_input(ctx, copy) {
        return remove_ddr2ddr_copy_input(ctx, copy);
    }
    // isDDR2DDROutput / isParallelDDR2DDROutput (:1768-1772): both
    // gate on the input producer being a DISTRIBUTED copy —
    // structurally dead here (cited above)
    if let Some((parent_concat, child_concat)) = is_ddr2ddr_concat_input(ctx, copy) {
        return remove_ddr2ddr_concat_input(ctx, copy, parent_concat, child_concat);
    }
    Ok(false)
}

/// `isStridedCopy` (:1402-1424) — the output buffer's actual strides
/// vs the compact strides of its own shape+order, dims 1.. (logical).
fn is_strided_copy(ctx: &IrContext, copy: OpId) -> bool {
    let out_ty = ctx.value(ctx.op(copy).operands[1]).ty.clone();
    let actual = out_ty.get_strides();
    let mut compact_ty = out_ty.clone();
    compact_ty.strides = None;
    let compact = compact_ty.get_strides();
    for i in 1..actual.len() {
        if actual[i] != compact[i] {
            return true;
        }
    }
    false
}

/// `getRootConst` (utils.cpp:1739-1750) — the value's defining op is
/// a const.Declare (the GroupSparseBuffer arm has no substrate
/// member).
fn get_root_const(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name == OpName::new("const", "Declare") {
        Some(def)
    } else {
        None
    }
}

/// `getRootAlloc<memref::AllocOp>` (utils.hpp:127-141) — walk the
/// SubView chain up to the plain memref.alloc root.
fn get_root_alloc(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let mut cur = v;
    loop {
        let def = ctx.defining_op(cur)?;
        if ctx.op(def).name == OpName::new("memref", "alloc") {
            return Some(def);
        }
        if ctx.op(def).name == OpName::new("VPUIP", "SubView") {
            cur = ctx.op(def).operands[0];
            continue;
        }
        return None;
    }
}

/// `isDDR2DDRCopyInput` (:1222-1263) — every user of the copy's
/// output is a DDR2CMX copy, directly or through one
/// ShapeCast/SubView whose own users are all DDR2CMX copies.
fn is_ddr2ddr_copy_input(ctx: &IrContext, copy: OpId) -> bool {
    use crate::vpux::ir::types::MemoryKind;
    let output = ctx.op(copy).results[0];
    let users = ctx.users(output);
    if users.is_empty() {
        return false;
    }
    let input = ctx.op(copy).operands[0];
    let is_ddr2cmx_copy = |op: OpId| {
        if ctx.op(op).name != OpName::new("VPUIP", "Copy") {
            return false;
        }
        let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
        let out_ty = ctx.value(ctx.op(op).operands[1]).ty.clone();
        in_ty.mem_kind == MemoryKind::DDR && out_ty.mem_kind != MemoryKind::DDR
    };
    for &u in &users {
        let name = &ctx.op(u).name;
        if name.dialect == "VPUIP" && (name.op == "ShapeCast" || name.op == "SubView") {
            // isLegalUpdateViewLikeInType (:1235-1245): the view's
            // result type must re-infer against the copy's input —
            // the rank match (the copy is shape-preserving; the
            // SubView's sizes rank must equal the input's rank)
            if ctx.value(input).ty.shape.rank() != ctx.value(ctx.op(u).operands[0]).ty.shape.rank()
            {
                return false;
            }
            for &vu in &ctx.users(ctx.op(u).results[0]) {
                if !is_ddr2cmx_copy(vu) {
                    return false;
                }
            }
        } else if !is_ddr2cmx_copy(u) {
            return false;
        }
    }
    true
}

/// `removeDDR2DDRCopyInput` (:1505-1519) — the output reads the input
/// directly; the copy dies; the input's ShapeCast/SubView users
/// re-infer their result types.
fn remove_ddr2ddr_copy_input(ctx: &mut IrContext, copy: OpId) -> Result<bool, PassError> {
    let input = ctx.op(copy).operands[0];
    let output = ctx.op(copy).results[0];
    ctx.replace_all_uses_with(output, input);
    // the view-like users of the (now shared) input re-infer
    // (:1510-1517) — only the SubView form is carried (a ShapeCast
    // re-rank against a new source is not a substrate form)
    let users = ctx.users(input);
    for u in users {
        let name = ctx.op(u).name.clone();
        if name.dialect == "VPUIP" && name.op == "SubView" {
            reinfer_sub_view(ctx, u);
        }
    }
    ctx.erase_op(copy);
    Ok(true)
}

/// A SubView's inferred result type (slice.cpp semantics — the window
/// keeps the source's strides, order/elem/mem verbatim).
fn reinfer_sub_view(ctx: &mut IrContext, sv: OpId) {
    let source = ctx.op(sv).operands[0];
    let src_ty = ctx.value(source).ty.clone();
    let sizes = ctx
        .get_attr(sv, "static_sizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let sub_ty = NdType {
        strides: Some(src_ty.get_strides()),
        ..NdType::new(
            crate::vpux::ir::types::Shape::new(sizes),
            src_ty.order,
            src_ty.elem_type,
            src_ty.mem_kind,
        )
    };
    set_value_type(ctx, ctx.op(sv).results[0], sub_ty);
}

/// `isDDR2DDRConcatInput` (:1427-1517) — the copy's input is a
/// ConcatView (the parent), its single-use output feeds another
/// ConcatView (the child) whose every input is a Copy either tracing
/// back to the parent concat (directly or through a one-use
/// SubView-of-the-concat) or const-rooted, and the non-const child
/// inputs cover the parent's users. Returns the (parent, child)
/// pair.
fn is_ddr2ddr_concat_input(ctx: &IrContext, copy: OpId) -> Option<(OpId, OpId)> {
    let input = ctx.op(copy).operands[0];
    let parent_concat = ctx.defining_op(input)?;
    if ctx.op(parent_concat).name != OpName::new("VPUIP", "ConcatView") {
        return None;
    }
    let output = ctx.op(copy).results[0];
    let users = ctx.users(output);
    if users.len() != 1 {
        return None;
    }
    let child_concat = users[0];
    if ctx.op(child_concat).name != OpName::new("VPUIP", "ConcatView") {
        return None;
    }
    let child_operands = ctx.op(child_concat).operands.clone();
    let child_inputs = &child_operands[..child_operands.len() - 1];
    let mut const_copy_cnt = 0usize;
    for &op in child_inputs {
        let copy_def = ctx.defining_op(op)?;
        if ctx.op(copy_def).name != OpName::new("VPUIP", "Copy") || is_strided_copy(ctx, copy_def) {
            return None;
        }
        // hasDistributedOperand(copy) — none on this substrate
        let copy_in = ctx.op(copy_def).operands[0];
        let mut concat = ctx
            .defining_op(copy_in)
            .filter(|&d| ctx.op(d).name == OpName::new("VPUIP", "ConcatView"));
        if concat.is_none() {
            let sub_view = ctx
                .defining_op(copy_in)
                .filter(|&d| ctx.op(d).name == OpName::new("VPUIP", "SubView"));
            match sub_view {
                None => {
                    if get_root_const(ctx, copy_in).is_some() {
                        const_copy_cnt += 1;
                        continue;
                    }
                    return None;
                }
                Some(sv) => {
                    if ctx.users(ctx.op(sv).results[0]).len() != 1 {
                        return None;
                    }
                    concat = ctx
                        .defining_op(ctx.op(sv).operands[0])
                        .filter(|&d| ctx.op(d).name == OpName::new("VPUIP", "ConcatView"));
                }
            }
        }
        if concat != Some(parent_concat) {
            return None;
        }
    }
    let parent_users = ctx.users(ctx.op(parent_concat).results[0]).len();
    if child_inputs.len() - const_copy_cnt == parent_users {
        Some((parent_concat, child_concat))
    } else {
        None
    }
}

/// `checkOpsSupportInferType` (:1646-1663) — every op strictly between
/// the two anchors (IR order) must re-infer its type: the alloc skip +
/// the SubView/Copy/ConcatView re-inference rules below. The ref's
/// InferTypeOpInterface also covers the GenericReshape/PermuteCast/
/// ShapeCast/View/QuantizeCast view family — a member of that family
/// inside the range declines here (not the LLM/corpus form: the
/// between-range carries only SubView/Copy/ConcatView/alloc).
fn check_ops_support_infer_type(ctx: &IrContext, start: OpId, end: OpId) -> bool {
    let block = block_of_op(ctx, start).expect("the op lives in a block");
    let ops = ctx.block(block).ops.clone();
    let mut it = ops.iter().skip_while(|&&o| o != start);
    it.next(); // skip the start anchor
    for &o in it {
        if o == end {
            return true;
        }
        let name = ctx.op(o).name.clone();
        let ok = (name.dialect == "memref" && name.op == "alloc")
            || (name.dialect == "VPUIP"
                && matches!(name.op.as_str(), "SubView" | "Copy" | "ConcatView"));
        if !ok {
            return false;
        }
    }
    false
}

/// `removeDDR2DDRConcatInput` (:1704-1753) — the parent concat's
/// buffer dies in favor of a fresh SubView at the matched copy's own
/// window of the CHILD buffer (the concat chain writes the expanded
/// buffer's window), the between ops re-infer, and the matched copy's
/// output reads its input (the parent concat's result) — so the child
/// concat's first input is no longer a Copy and
/// `ConcatViewWithCopy`'s isLegalConcatViewPattern declines on it
/// (the outer DDR→CMX Copy survives as ONE DMA — the reference's
/// rotary-cluster form).
fn remove_ddr2ddr_concat_input(
    ctx: &mut IrContext,
    copy: OpId,
    parent_concat: OpId,
    child_concat: OpId,
) -> Result<bool, PassError> {
    // the two buffers must be plain alloc roots (:1705-1717)
    let parent_out_buff = *ctx.op(parent_concat).operands.last().unwrap();
    let parent_mem_alloc = match get_root_alloc(ctx, parent_out_buff) {
        Some(a) => a,
        None => return Ok(false), // "parentConcatOp output isn't master buffer"
    };
    let child_out_buff = *ctx.op(child_concat).operands.last().unwrap();
    let child_mem_alloc = match get_root_alloc(ctx, child_out_buff) {
        Some(a) => a,
        None => return Ok(false), // "childConcatOp output isn't master buffer"
    };
    // :1719-1725 — the child buffer must be strictly larger
    let parent_size = ctx
        .value(ctx.op(parent_mem_alloc).results[0])
        .ty
        .total_alloc_size();
    let child_size = ctx
        .value(ctx.op(child_mem_alloc).results[0])
        .ty
        .total_alloc_size();
    if child_size <= parent_size {
        return Ok(false);
    }
    // checkOpsSupportInferType(parentMemAlloc, childConcatOp) (:1727-1730)
    if !check_ops_support_infer_type(ctx, parent_mem_alloc, child_concat) {
        return Ok(false);
    }
    // childCopySubview = copyOp.getOutputBuff().getDefiningOp<SubViewOp>
    // (:1733-1734) — the matched copy's window into the child buffer
    let out_buff = ctx.op(copy).operands[1];
    let child_copy_subview = match ctx.defining_op(out_buff) {
        Some(d) if ctx.op(d).name == OpName::new("VPUIP", "SubView") => d,
        _ => return Ok(false),
    };
    // SubViewOp::create(parentMemAlloc->getLoc(), childCopySubview
    // .getSource(), offsets, sizes) (:1736-1738) — a FRESH SubView at
    // the same window, at the parent alloc's loc
    let source = ctx.op(child_copy_subview).operands[0];
    let offsets = ctx
        .get_attr(child_copy_subview, "static_offsets")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let sizes = ctx
        .get_attr(child_copy_subview, "static_sizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let new_sub_view = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SubView"),
        vec![source],
        vec![ctx.value(out_buff).ty.clone()],
        ctx.op(parent_mem_alloc).loc.clone(),
        crate::vpux::ir::InsertPos::Before(copy),
    );
    ctx.set_attr(
        new_sub_view,
        "static_offsets",
        crate::vpux::ir::Attribute::IntArray(offsets),
    );
    ctx.set_attr(
        new_sub_view,
        "static_sizes",
        crate::vpux::ir::Attribute::IntArray(sizes),
    );
    // the two ordering fixups (:1740-1747): the new SubView hoists
    // before the parent alloc, then the child alloc hoists before the
    // new SubView (dominance: the SubView reads the child buffer)
    if is_before_in_block(ctx, parent_mem_alloc, new_sub_view) {
        ctx.move_before(new_sub_view, parent_mem_alloc);
    }
    if is_before_in_block(ctx, new_sub_view, child_mem_alloc) {
        ctx.move_before(child_mem_alloc, new_sub_view);
    }
    // replaceAllUsesWith(parentMemAlloc, newSubView) + the erase
    // (:1749-1751) — the parent concat's chain now writes the window
    ctx.replace_all_uses_with(
        ctx.op(parent_mem_alloc).results[0],
        ctx.op(new_sub_view).results[0],
    );
    ctx.erase_op(parent_mem_alloc);
    // inferOpsTypeBetween(newSubViewOp, childConcatOp) (:1753) — the
    // between ops re-infer (SubView from source+attrs, Copy/
    // ConcatView from their output buffer)
    reinfer_ops_between(ctx, new_sub_view, child_concat);
    // replaceAllUsesWith(copyOp.getOutput(), copyOp.getInput()) +
    // erase (:1755-1756)
    ctx.replace_all_uses_with(ctx.op(copy).results[0], ctx.op(copy).operands[0]);
    ctx.erase_op(copy);
    // the matched copy's output window (childCopySubview) is now
    // use-free — the ref's greedy driver folds the pure op away
    // (tryToFold on a side-effect-free op with no users); erase it here
    if ctx.users(ctx.op(child_copy_subview).results[0]).is_empty() {
        ctx.erase_op(child_copy_subview);
    }
    Ok(true)
}

/// mlir Operation::getBlock — the block holding the op (its first
/// result's block; ops with no results live in the block whose op
/// list contains them).
fn block_of_op(ctx: &IrContext, op: OpId) -> Option<crate::vpux::ir::BlockId> {
    if let Some(&r) = ctx.op(op).results.first() {
        return ctx.parent_block_of_value(r);
    }
    // a resultless op: find the block whose op list contains it
    for bi in 0..ctx.blocks.len() {
        if ctx.blocks[bi].ops.contains(&op) {
            return Some(crate::vpux::ir::BlockId(bi as u32));
        }
    }
    None
}

/// mlir Operation::isBeforeInBlock over the shared parent block.
fn is_before_in_block(ctx: &IrContext, a: OpId, b: OpId) -> bool {
    let block = block_of_op(ctx, a).expect("the op lives in a block");
    let ops = ctx.block(block).ops.clone();
    let pa = ops.iter().position(|&o| o == a);
    let pb = ops.iter().position(|&o| o == b);
    match (pa, pb) {
        (Some(pa), Some(pb)) => pa < pb,
        _ => false,
    }
}

/// `inferOpsTypeBetween` (:1665-1694) — walk the ops from `start`
/// (inclusive) to `end` (exclusive) in IR order, re-inferring each:
/// allocs skip, SubViews from source+attrs, Copy/ConcatView from
/// their output-buffer operand.
fn reinfer_ops_between(ctx: &mut IrContext, start: OpId, end: OpId) {
    let block = block_of_op(ctx, start).expect("the op lives in a block");
    let ops = ctx.block(block).ops.clone();
    for o in ops.iter().skip_while(|&&o| o != start).copied() {
        if o == end {
            break;
        }
        let name = ctx.op(o).name.clone();
        if name.dialect == "memref" && name.op == "alloc" {
            continue;
        }
        if name.dialect == "VPUIP" && name.op == "SubView" {
            reinfer_sub_view(ctx, o);
        } else if name.dialect == "VPUIP" && (name.op == "Copy" || name.op == "ConcatView") {
            let out_buff = *ctx.op(o).operands.last().unwrap();
            let ty = ctx.value(out_buff).ty.clone();
            set_value_type(ctx, ctx.op(o).results[0], ty);
        }
    }
}

/// `ConcatViewWithCopy` (:1788-2286), the NON-DISTRIBUTED no-PermuteCast
/// arm — the MNIST2 input chain's owner:
///
/// ```text
///  Copy (DDR -> DDR)  ...  Copy (DDR -> DDR)
///                 \               /
///                 Concat View (DDR)
///                         |
///                 Copy (DDR -> CMX)
/// ```
/// becomes the concat writing the CMX buffer directly (each input copy
/// retargeted onto a SubView of the user copy's output buffer at the
/// input copy's own SubView offsets/sizes; the user Copy replaced by
/// the new ConcatView's result). The PermuteCast arm (:1913-1931, the
/// adapted buffer type) and the distributed arms are LOUD (no corpus
/// member).
fn concat_view_with_copy(ctx: &mut IrContext, cv: OpId) -> Result<bool, PassError> {
    use crate::vpux::ir::types::MemoryKind;
    let operands = ctx.op(cv).operands.clone();
    if operands.len() < 3 {
        return Ok(false);
    }
    let inputs = operands[..operands.len() - 1].to_vec();
    // isLegalConcatViewPattern (:2082-2110): every input is a
    // single-use Copy to DDR (from DDR — the non-distributed corpus
    // form), and every input copy's output buffer is a SubView
    // (the ConvertExpand product's window)
    let mut input_copies = Vec::new();
    for &i in &inputs {
        let Some(def) = ctx.defining_op(i) else {
            return Ok(false);
        };
        if ctx.op(def).name != OpName::new("VPUIP", "Copy") {
            return Ok(false);
        }
        if ctx.users(i).len() != 1 {
            return Ok(false);
        }
        let copy_out = ctx.op(def).operands[1];
        let copy_in_ty = ctx.value(ctx.op(def).operands[0]).ty.clone();
        let copy_out_ty = ctx.value(copy_out).ty.clone();
        if copy_in_ty.mem_kind != MemoryKind::DDR || copy_out_ty.mem_kind != MemoryKind::DDR {
            return Ok(false);
        }
        match ctx.defining_op(copy_out) {
            Some(d) if ctx.op(d).name == OpName::new("VPUIP", "SubView") => {}
            _ => return Ok(false),
        }
        input_copies.push(def);
    }
    // hasLegalCopyUser (:1927-1945): the concat output's single user is
    // a Copy from DDR (not to DDR, not strided), possibly through ONE
    // single-use PermuteCast (:2131-2137) — the LFM conv-gating class
    // (ConcatView -> PermuteCast -> Copy(DDR->CMX)) takes the arm
    // below; the corpus's direct-copy form keeps this arm
    let cv_result = ctx.op(cv).results[0];
    let users = ctx.users(cv_result);
    if users.len() != 1 {
        return Ok(false);
    }
    if ctx.op(users[0]).name == OpName::new("VPUIP", "PermuteCast") {
        return concat_view_with_copy_permute_cast(ctx, cv, users[0], &input_copies);
    }
    let user_copy = users[0];
    if ctx.op(user_copy).name != OpName::new("VPUIP", "Copy") {
        return Ok(false);
    }
    let user_in_ty = ctx.value(ctx.op(user_copy).operands[0]).ty.clone();
    let user_out_buff = ctx.op(user_copy).operands[1];
    let user_out_ty = ctx.value(user_out_buff).ty.clone();
    if user_in_ty.mem_kind != MemoryKind::DDR || user_out_ty.mem_kind != MemoryKind::CMX_NN {
        return Ok(false);
    }
    // not strided: the input type's strides compact
    let mut compact_check = user_in_ty.clone();
    compact_check.strides = None;
    if let Some(st) = &user_in_ty.strides {
        if *st != compact_check.get_strides() {
            return Ok(false);
        }
    }
    // the rewrite (:2148-2208, the non-distributed no-PermuteCast arm)
    let mut new_inputs = Vec::new();
    for &ic in &input_copies {
        let ic_in = ctx.op(ic).operands[0];
        let ic_out_buff = ctx.op(ic).operands[1];
        let ic_sv = ctx.defining_op(ic_out_buff).unwrap();
        let offsets = ctx
            .get_attr(ic_sv, "static_offsets")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let sizes = ctx
            .get_attr(ic_sv, "static_sizes")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        // SubViewOp::create(outBuffer, offsets, sizes) — the window
        // keeps the out buffer's strides
        let src_ty = ctx.value(user_out_buff).ty.clone();
        let sv_ty = NdType {
            bounds: None,
            order_explicit: false,
            strides: Some(src_ty.get_strides()),
            mem_kind: src_ty.mem_kind,
            ..ctx.value(ic_out_buff).ty.clone()
        };
        let new_sv = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![user_out_buff],
            vec![sv_ty.clone()],
            ctx.op(ic).loc.clone(),
            crate::vpux::ir::InsertPos::Before(user_copy),
        );
        ctx.set_attr(
            new_sv,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(offsets),
        );
        ctx.set_attr(
            new_sv,
            "static_sizes",
            crate::vpux::ir::Attribute::IntArray(sizes),
        );
        // replaceOpWithNewOp<CopyOp>(copyOp, copyOp.getInput(),
        // newSubView) — the copy now writes the CMX window; the result
        // type is the NEW SubView's (the CopyOp infers from the output
        // buffer), NOT the old DDR window's
        let new_copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ic_in, ctx.op(new_sv).results[0]],
            vec![sv_ty],
            ctx.op(ic).loc.clone(),
            crate::vpux::ir::InsertPos::Before(user_copy),
        );
        new_inputs.push(ctx.op(new_copy).results[0]);
    }
    // ConcatViewOp::create(concatInputs, outBuffer) at firstCopyOp's
    // loc (:2181-2182)
    let mut cv_operands = new_inputs.clone();
    cv_operands.push(user_out_buff);
    let new_concat = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "ConcatView"),
        cv_operands,
        vec![user_out_ty.clone()],
        ctx.op(input_copies[0]).loc.clone(),
        crate::vpux::ir::InsertPos::Before(user_copy),
    );
    // the user Copy replaced by the new concat's result (:2210-2214)
    let user_result = ctx.op(user_copy).results[0];
    let new_result = ctx.op(new_concat).results[0];
    ctx.replace_all_uses_with(user_result, new_result);
    ctx.erase_op(user_copy);
    // the old concat + its input copies + their SubViews die; the old
    // concat's DDR alloc dies when use-free (the greedy driver's
    // dead-code elimination — same end state)
    let old_alloc = ctx.defining_op(operands[operands.len() - 1]);
    ctx.erase_op(cv);
    for &ic in &input_copies {
        let ic_sv = ctx.defining_op(ctx.op(ic).operands[1]);
        ctx.erase_op(ic);
        if let Some(sv) = ic_sv {
            ctx.erase_op(sv);
        }
    }
    if let Some(alloc) = old_alloc {
        if ctx.op(alloc).name == OpName::new("memref", "alloc")
            && ctx
                .op(alloc)
                .results
                .iter()
                .all(|&r| ctx.users(r).is_empty())
        {
            ctx.erase_op(alloc);
        }
    }
    Ok(true)
}

/// The `ConcatViewWithCopy` PermuteCast arm (:2131-2137 + :2148-2271):
/// ConcatView -> PermuteCast -> Copy(DDR->CMX). The staging Copy's
/// output buffer is retyped to the PermuteCast INPUT's form
/// (getPermuteCastInputBufferType :1817-1840: the master-alloc gate +
/// changeDimsOrder + changeShape), the concat's input copies
/// re-targeted into SubViews of it, and the staging Copy replaced by a
/// NEW PermuteCast over the new concat — the LFM conv-gating scaleshift
/// class (the [2048,16,1,1] whole-tensor staging DMA dies; the conv
/// reads the CMX ConcatView directly, the reference's own BT14 boundary
/// form). The distributed arms (:2195-2225, :2266-2272's real
/// DistributedCast) are unreachable on the substrate (no value is
/// distributed — the createOrFold folds to the new PermuteCast's
/// result).
fn concat_view_with_copy_permute_cast(
    ctx: &mut IrContext,
    cv: OpId,
    pc: OpId,
    input_copies: &[OpId],
) -> Result<bool, PassError> {
    use crate::vpux::ir::types::MemoryKind;
    // (:2133-2136) the PermuteCast's single user is the staging Copy
    let pc_users = ctx.users(ctx.op(pc).results[0]);
    if pc_users.len() != 1 {
        return Ok(false);
    }
    let user_copy = pc_users[0];
    if ctx.op(user_copy).name != OpName::new("VPUIP", "Copy") {
        return Ok(false);
    }
    // (:1941-1944) the Copy: from DDR, not to DDR
    let user_in_ty = ctx.value(ctx.op(user_copy).operands[0]).ty.clone();
    let user_res_ty = ctx.value(ctx.op(user_copy).results[0]).ty.clone();
    if user_in_ty.mem_kind != MemoryKind::DDR || user_res_ty.mem_kind == MemoryKind::DDR {
        return Ok(false);
    }
    // isCopyWithStaticStrides (utils.cpp:2081-2097): the output_buff
    // SubView's static strides (any > 1)
    if let Some(sv) = ctx
        .defining_op(ctx.op(user_copy).operands[1])
        .filter(|&d| ctx.op(d).name == OpName::new("VPUIP", "SubView"))
    {
        if let Some(a) = ctx
            .get_attr(sv, "static_strides")
            .and_then(|a| a.as_int_array())
        {
            if a.iter().any(|&s| s > 1) {
                return Ok(false);
            }
        }
    }
    // (:2149-2156) the 32_KB decline rides on getUniqueDistributed
    // InputCopy — vacuous on the substrate (no distributed operand
    // exists, so the guard's first conjunct never holds)
    // (:2150-2153) the ORIGINAL staging-buffer type — saved before the
    // in-place retype; the new PermuteCast's result type
    let out_buff = ctx.op(user_copy).operands[1];
    let orig_buffer_ty = ctx.value(out_buff).ty.clone();
    // getPermuteCastInputBufferType (:1817-1840): the master-alloc
    // gate + the adapted type (the PermuteCast INPUT's dims order +
    // shape over the buffer's elem type / mem kind — a compact type,
    // the memref print carries no strides)
    let root_alloc = ctx
        .defining_op(out_buff)
        .filter(|&d| ctx.op(d).name == OpName::new("memref", "alloc"));
    let Some(root_alloc) = root_alloc else {
        return Ok(false);
    };
    let pc_in_ty = ctx.value(ctx.op(pc).operands[0]).ty.clone();
    let adapted = NdType {
        shape: pc_in_ty.shape.clone(),
        order: pc_in_ty.order,
        strides: None,
        bounds: None,
        order_explicit: false,
        ..orig_buffer_ty.clone()
    };
    // (:2167-2180 hasLayerOutputUser :1867-1895) — the in-place retype
    // when the buffer feeds nothing else; the dedicated clone
    // otherwise (the original keeps its type, the clone the adapted
    // layout, and the original RAUW'd to the new PermuteCast at the
    // end)
    let replace_original = has_layer_output_user(ctx, out_buff, user_copy);
    let new_buff = if replace_original {
        let clone = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![adapted.clone()],
            ctx.op(root_alloc).loc.clone(),
            crate::vpux::ir::InsertPos::Before(root_alloc),
        );
        ctx.op(clone).results[0]
    } else {
        set_value_type(ctx, out_buff, adapted.clone());
        out_buff
    };
    // (:2183-2205) the input copies re-targeted: new SubViews of the
    // (retyped) buffer at the old windows, the copies re-created
    // writing them (replaceOpWithNewOp — the type inferred from the
    // NEW SubView)
    let mut new_inputs = Vec::new();
    for &ic in input_copies {
        let ic_in = ctx.op(ic).operands[0];
        let ic_sv = ctx.defining_op(ctx.op(ic).operands[1]).unwrap();
        let offsets = ctx
            .get_attr(ic_sv, "static_offsets")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let sizes = ctx
            .get_attr(ic_sv, "static_sizes")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let sv_ty = NdType {
            shape: crate::vpux::ir::types::Shape(sizes.clone()),
            strides: Some(adapted.get_strides()),
            ..adapted.clone()
        };
        let new_sv = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![new_buff],
            vec![sv_ty.clone()],
            ctx.op(ic).loc.clone(),
            crate::vpux::ir::InsertPos::Before(user_copy),
        );
        ctx.set_attr(
            new_sv,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(offsets),
        );
        ctx.set_attr(
            new_sv,
            "static_sizes",
            crate::vpux::ir::Attribute::IntArray(sizes),
        );
        let new_copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![ic_in, ctx.op(new_sv).results[0]],
            vec![sv_ty],
            ctx.op(ic).loc.clone(),
            crate::vpux::ir::InsertPos::Before(user_copy),
        );
        new_inputs.push(ctx.op(new_copy).results[0]);
    }
    // (:2207-2209) the new ConcatView over the re-targeted copies,
    // writing the (retyped) buffer — inserted after firstCopyOp, which
    // the erasure below removes (the same net position as Before)
    let mut cv_operands = new_inputs.clone();
    cv_operands.push(new_buff);
    let new_concat = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "ConcatView"),
        cv_operands,
        vec![adapted.clone()],
        ctx.op(user_copy).loc.clone(),
        crate::vpux::ir::InsertPos::Before(user_copy),
    );
    // (:2211-2220 / :2258-2262) the new PermuteCast over the new
    // concat: output type = the ORIGINAL staging-buffer type, the
    // dst_order / mem_perm carried over. The createOrFold
    // DistributedCast (:2264-2266) folds to this result (the types are
    // equal — no distributed operand exists)
    let new_pc = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "PermuteCast"),
        vec![ctx.op(new_concat).results[0]],
        vec![orig_buffer_ty.clone()],
        ctx.op(pc).loc.clone(),
        crate::vpux::ir::InsertPos::Before(user_copy),
    );
    for key in ["dst_order", "mem_perm"] {
        if let Some(a) = ctx.get_attr(pc, key) {
            let a = a.clone();
            ctx.set_attr(new_pc, key, a);
        }
    }
    // (:2268-2270) every user of the OLD PermuteCast — the staging
    // Copy — reads the new PermuteCast's result
    let new_pc_res = ctx.op(new_pc).results[0];
    let user_result = ctx.op(user_copy).results[0];
    ctx.replace_all_uses_with(user_result, new_pc_res);
    ctx.erase_op(user_copy);
    // the old chain dies (the C++ leaves it to the greedy driver's
    // region simplification — the same end state)
    let cv_out_buff = ctx.op(cv).operands.last().copied();
    ctx.erase_op(pc);
    ctx.erase_op(cv);
    for &ic in input_copies {
        let ic_sv = ctx.defining_op(ctx.op(ic).operands[1]);
        ctx.erase_op(ic);
        if let Some(sv) = ic_sv {
            ctx.erase_op(sv);
        }
    }
    // the old concat's DDR buffer dies when use-free
    if let Some(alloc) = cv_out_buff.and_then(|v| ctx.defining_op(v)) {
        if ctx.op(alloc).name == OpName::new("memref", "alloc")
            && ctx
                .op(alloc)
                .results
                .iter()
                .all(|&r| ctx.users(r).is_empty())
        {
            ctx.erase_op(alloc);
        }
    }
    // (:2272-2277) the clone case: the ORIGINAL buffer RAUW'd to the
    // new PermuteCast, its defining op erased when use-free
    if replace_original {
        ctx.replace_all_uses_with(out_buff, new_pc_res);
        if ctx
            .op(root_alloc)
            .results
            .iter()
            .all(|&r| ctx.users(r).is_empty())
        {
            ctx.erase_op(root_alloc);
        }
    }
    Ok(true)
}

/// `hasLayerOutputUser` (:1867-1895): whether the buffer feeds, besides
/// the ignored user, any `VPUIP::LayerOpInterface` member holding it as
/// a layer input/output (Copy/Timestamp/Expand/Upsampling + the
/// VPUIP_TaskOp DMA family — ops.td:51/:1867/:1910/:2280/:2613; the
/// containment reads the interface's getInputs/getOutputs
/// ops_interfaces.td:40-56 — the [inputs.., output_buffs..] operand
/// ranges), any pure view op (walked through), or any OTHER user
/// (func returns, NCEClusterTask/SW.Kernel — MultiView, not
/// Layer/ViewLike — retain the buffer type).
fn has_layer_output_user(ctx: &IrContext, root: ValueId, ignored: OpId) -> bool {
    const LAYER_MEMBERS: &[&str] = &[
        "Copy",
        "Timestamp",
        "Expand",
        "Upsampling",
        "NNDMA",
        "PermuteDMA",
        "GatherDMA",
        "ConvertDMA",
        "DecompressDMA",
        "CompressDMA",
        "SyncDMA",
        "ReadOnlyDMA",
        "SpaceToDepthDMA",
        "PerAxisTileDMA",
        "DepthToSpaceDMA",
        "ExpandDMA",
        "UpsamplingDMA",
        "BarProgDMA",
        "FetchDMA",
        "EnqueueDMA",
        "SkipDMA",
    ];
    let mut pending = vec![root];
    let mut visited: Vec<ValueId> = Vec::new();
    while let Some(v) = pending.pop() {
        if visited.contains(&v) {
            continue;
        }
        visited.push(v);
        for &user in &ctx.users(v) {
            if user == ignored {
                continue;
            }
            let n = ctx.op(user).name.clone();
            if n.dialect == "VPUIP" && LAYER_MEMBERS.contains(&n.op.as_str()) {
                // getInputs/getOutputs — the layer operand ranges (the
                // task-op layouts carry every buffer operand in them)
                if ctx.op(user).operands.contains(&v) {
                    return true;
                }
                continue;
            }
            if is_pure_view_op(ctx, user) {
                pending.extend(ctx.op(user).results.iter().copied());
                continue;
            }
            // Non-view users retain the original buffer type
            return true;
        }
    }
    false
}

/// `isBufAllocOp` (utils/analysis.cpp:52-69).
fn is_buf_alloc_or_decl(ctx: &IrContext, v: ValueId) -> bool {
    match ctx.defining_op(v) {
        Some(op) => {
            let n = &ctx.op(op).name;
            (n.dialect == "memref" && n.op == "alloc")
                || (n.dialect == "VPURT" && n.op == "DeclareBuffer")
        }
        None => false,
    }
}

/// `RemoveUnusedCopyOp` (:341-399): a use-free Copy over a private
/// allocation dies with its alloc.
fn remove_unused_copy_op(ctx: &mut IrContext, copy: OpId) -> bool {
    let result = ctx.op(copy).results[0];
    if !ctx.users(result).is_empty() {
        return false;
    }
    let out_buff = ctx.op(copy).operands[1];
    let alloc = ctx.defining_op(out_buff);
    ctx.erase_op(copy);
    // the alloc dies when its remaining results are use-free
    if let Some(a) = alloc {
        if ctx.op(a).name == OpName::new("memref", "alloc")
            && ctx.op(a).results.iter().all(|&r| ctx.users(r).is_empty())
        {
            ctx.erase_op(a);
        }
    }
    true
}

/// `CopyOpSequence` (:401-578) on one Copy.
fn copy_op_sequence(ctx: &mut IrContext, copy: OpId) -> Result<bool, PassError> {
    // :413-416 — the input must be an op result (not a block arg)
    let input = ctx.op(copy).operands[0];
    let Some(parent_copy) = ctx.defining_op(input) else {
        return Ok(false);
    };
    // :425-431 — the parent must be a Copy
    if ctx.op(parent_copy).name != OpName::new("VPUIP", "Copy") {
        return Ok(false);
    }
    // :433-441 — the parent's output buffer must be an allocation (a
    // block-arg output does not fold — the net-result buffer is not
    // private)
    let parent_out_buff = ctx.op(parent_copy).operands[1];
    if !is_buf_alloc_or_decl(ctx, parent_out_buff) {
        return Ok(false);
    }
    // :443-455 — no intermediate SubView users of the parent's result
    // (accuracy loss, TODO E#35612)
    for u in ctx.users(ctx.op(parent_copy).results[0]) {
        if ctx.op(u).name == OpName::new("VPUIP", "SubView") {
            return Ok(false);
        }
    }
    // :470-497 + :527-726 — the non-distributed reduce: the reference's
    // CopyOpSequence ALWAYS falls through to reduce() for a
    // non-distributed pair that passes the alloc/no-subview gates
    // (the CMX2CMX branches only add the eltwise-inplace handling,
    // then "Fallback optimization" → reduce; MNIST2 RECONCILE: the old
    // cmx2cmx type-mismatch decline was wrong — the mnist inter-task
    // bounce pairs are CMX→DDR→CMX with equal compact types)
    let _ = (
        ctx.value(ctx.op(parent_copy).operands[0]).ty.clone(),
        ctx.value(ctx.op(copy).operands[1]).ty.clone(),
    );
    // reduce() :532-538 — replaceOpWithNewOp<CopyOp>(copyOp,
    // parentCopyOp.getInput(), copyOp.getOutputBuff())
    let out_buff = ctx.op(copy).operands[1];
    let out_ty = ctx.value(out_buff).ty.clone();
    let new_copy = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "Copy"),
        vec![ctx.op(parent_copy).operands[0], out_buff],
        vec![out_ty],
        ctx.op(copy).loc.clone(),
        crate::vpux::ir::InsertPos::Before(copy),
    );
    let old_result = ctx.op(copy).results[0];
    ctx.replace_all_uses_with(old_result, ctx.op(new_copy).results[0]);
    ctx.erase_op(copy);
    // the parent dies when use-free (:535-538)
    if ctx.users(ctx.op(parent_copy).results[0]).is_empty() {
        let parent_alloc = ctx.defining_op(parent_out_buff);
        ctx.erase_op(parent_copy);
        if let Some(a) = parent_alloc {
            if ctx.op(a).name == OpName::new("memref", "alloc")
                && ctx.op(a).results.iter().all(|&r| ctx.users(r).is_empty())
            {
                ctx.erase_op(a);
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{create_op_at, Attribute, InsertPos};

    /// A tiny hand-built CMX-Concat chain: alloc(master), an NCE
    /// writing a plain CMX alloc, SubView(master) as the Copy's
    /// output_buff — the copySubView arm must fold the Copy, retype
    /// the NCE result to the SubView's type, and hoist the master
    /// alloc to the block front (optimize_copies.cpp:1086-1186).
    #[test]
    fn cmx_to_cmx_copy_sub_view_folds_the_concat_window_copy() {
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let ty =
            |kind: MemoryKind| NdType::new(Shape(vec![8, 4]), DimsOrder::C, ElemType::F16, kind);
        let cmx = ty(MemoryKind::CMX_NN);
        let mk = |ctx: &mut IrContext, name: (&str, &str), ops: Vec<ValueId>, res: Vec<NdType>| {
            create_op_at(
                ctx,
                OpName::new(name.0, name.1),
                ops,
                res,
                None,
                InsertPos::BlockEnd(block),
            )
        };
        let master = mk(&mut ctx, ("memref", "alloc"), vec![], vec![cmx.clone()]);
        let master_res = ctx.op(master).results[0];
        let nce_out_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![cmx.clone()]);
        let nce_out_buff = ctx.op(nce_out_alloc).results[0];
        // NCEClusterTask: one output buffer (the trailing-operand
        // convention), one result per output buffer
        let nce = mk(
            &mut ctx,
            ("VPUIP", "NCEClusterTask"),
            vec![nce_out_buff],
            vec![cmx.clone()],
        );
        let nce_result = ctx.op(nce).results[0];
        let sv = mk(
            &mut ctx,
            ("VPUIP", "SubView"),
            vec![master_res],
            vec![cmx.clone()],
        );
        ctx.set_attr(sv, "static_offsets", Attribute::IntArray(vec![0, 0]));
        ctx.set_attr(sv, "static_sizes", Attribute::IntArray(vec![8, 4]));
        let sv_res = ctx.op(sv).results[0];
        let copy = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![nce_result, sv_res],
            vec![cmx.clone()],
        );
        let copy_res = ctx.op(copy).results[0];
        // a user of the copy's result (the concat consumer class)
        let user = mk(
            &mut ctx,
            ("VPUIP", "ConcatView"),
            vec![copy_res, master_res],
            vec![cmx.clone()],
        );
        let folded = cmx_to_cmx_copy_sub_view(&mut ctx, copy, sv).expect("the arm fires");
        assert!(folded);
        // the Copy is gone; its user reads the NCE result, retyped to
        // the SubView's type; the SubView precedes the NCE; the master
        // alloc sits at the block front
        assert_eq!(ctx.op(user).operands[0], nce_result);
        assert_eq!(ctx.value(nce_result).ty.shape.raw().to_vec(), vec![8, 4]);
        let ops = ctx.block(block).ops.clone();
        assert_eq!(ctx.op(ops[0]).name, OpName::new("memref", "alloc"));
        let sv_pos = ops.iter().position(|&o| o == sv).unwrap();
        let nce_pos = ops.iter().position(|&o| o == nce).unwrap();
        assert!(sv_pos < nce_pos, "the SubView must precede the parent NCE");
        assert!(!ops.contains(&copy));
    }

    #[test]
    fn is_a_named_pass() {
        assert_eq!(OptimizeCopiesPass.name(), PASS);
    }

    /// MemRefNDTypeInterface::getTotalAllocSize (type_interfaces.cpp:
    /// 588-655) — the STRIDE-SPAN reach: a strided window counts its
    /// full span, not the compact product; a 0 major-most stride (a
    /// broadcast view) is size 0.
    #[test]
    fn total_alloc_size_span_counts_the_stride_reach() {
        use crate::vpux::ir::types::Strides;
        let compact = NdType::new(
            Shape(vec![2, 2]),
            DimsOrder::from_num_dims(2),
            ElemType::F16,
            MemoryKind::CMX_NN,
        );
        // compact: 2x2 F16 = 8 B; span == compact on compact strides
        assert_eq!(compact.total_alloc_size(), 8);
        assert_eq!(compact.total_alloc_size_span(), 8);
        // strided: the window [2,2] rides a [4,2] backing buffer
        // (logical strides in bits: [4*16, 16]) — the reach is
        // 16 + 1*64 + 1*16 = 96 bits = 12 B
        let strided = NdType {
            strides: Some(Strides::from(vec![4 * 16, 16])),
            ..compact.clone()
        };
        assert_eq!(strided.total_alloc_size(), 8);
        assert_eq!(strided.total_alloc_size_span(), 12);
        // broadcast major dim: the major-most stride is 0 -> size 0
        let broadcast = NdType {
            strides: Some(Strides::from(vec![0, 16])),
            ..compact.clone()
        };
        assert_eq!(broadcast.total_alloc_size_span(), 0);
    }

    /// The ViewLikeOpInterface view-source dispatch (ops.td + the
    /// per-op getViewSource implementations): the plain views read
    /// operand 0; Copy/ConcatView (the LayerOp members) read their
    /// OUTPUT-SIDE operand; a non-member reads None.
    #[test]
    fn view_like_view_source_dispatches_per_class() {
        use crate::vpux::backend::vpux_ip::ops::view_like_view_source;
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let ty = NdType::new(
            Shape(vec![4, 4]),
            DimsOrder::C,
            ElemType::F16,
            MemoryKind::CMX_NN,
        );
        let mk = |ctx: &mut IrContext, name: (&str, &str), ops: Vec<ValueId>| {
            let op = create_op_at(
                ctx,
                OpName::new(name.0, name.1),
                ops,
                vec![ty.clone()],
                None,
                InsertPos::BlockEnd(block),
            );
            ctx.op(op).results[0]
        };
        let a = mk(&mut ctx, ("memref", "alloc"), vec![]);
        let b = mk(&mut ctx, ("memref", "alloc"), vec![]);
        // SubView: operand 0
        let sv = mk(&mut ctx, ("VPUIP", "SubView"), vec![a]);
        let sv_op = ctx.defining_op(sv).unwrap();
        assert_eq!(view_like_view_source(&ctx, sv_op), Some(a));
        // Copy: the OUTPUT-SIDE operand (getLayerViewSource,
        // ops_interfaces.cpp:266-274) — operand 1, the output_buff
        let copy = mk(&mut ctx, ("VPUIP", "Copy"), vec![sv, b]);
        let copy_op = ctx.defining_op(copy).unwrap();
        assert_eq!(view_like_view_source(&ctx, copy_op), Some(b));
        // ConcatView: getOutputBuff() (ops.td:1684-1687) — the LAST
        // operand
        let cv = mk(&mut ctx, ("VPUIP", "ConcatView"), vec![copy, a]);
        let cv_op = ctx.defining_op(cv).unwrap();
        assert_eq!(view_like_view_source(&ctx, cv_op), Some(a));
        // a non-member (the MultiView NCEClusterTask / a plain alloc):
        // None — the walk stops
        let nce = mk(&mut ctx, ("VPUIP", "NCEClusterTask"), vec![cv, b]);
        let nce_op = ctx.defining_op(nce).unwrap();
        assert_eq!(view_like_view_source(&ctx, nce_op), None);
    }

    /// The isInputCompatible SubView-input CMX-OOM check
    /// (optimize_copies.cpp:1028-1051) over the walk's own firing
    /// form: ConcatView(CMX) -> SubView([1] window) -> Copy(CMX2CMX,
    /// the output buffer carrying the SAME strided window type) ->
    /// SW.Kernel user. The demand (the kernel's CMX operands, the
    /// Copy walked to its output buffer) minus the window's size plus
    /// the SubView SOURCE's size fits the total CMX — the copy folds
    /// and the kernel reads the SubView result.
    #[test]
    fn cmx_to_cmx_copy_subview_input_folds_when_demand_fits() {
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let mk4 = |n: i64, kind: MemoryKind| {
            NdType::new(
                Shape(vec![1, 1, 1, n]),
                DimsOrder::NCHW,
                ElemType::I32,
                kind,
            )
        };
        let cmx1152 = mk4(1152, MemoryKind::CMX_NN);
        // the [1,1,1,1] window type RIDING the [1,1,1,1152] buffer —
        // the strides the SubView keeps from its source (the equal-type
        // gate compares the whole type; a compact output buffer would
        // decline there, the copySubView arm's NCE gate never reaching
        // this arm's fold)
        let src_strides = cmx1152.get_strides();
        let cmx1_strided = NdType {
            strides: Some(src_strides.clone()),
            ..mk4(1, MemoryKind::CMX_NN)
        };
        let f16cmx1 = NdType::new(
            Shape(vec![1, 1, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::CMX_NN,
        );
        let mk = |ctx: &mut IrContext, name: (&str, &str), ops: Vec<ValueId>, res: Vec<NdType>| {
            create_op_at(
                ctx,
                OpName::new(name.0, name.1),
                ops,
                res,
                None,
                InsertPos::BlockEnd(block),
            )
        };
        // the source concat's output buffer + the window over it
        let src_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![cmx1152.clone()]);
        let src_buff = ctx.op(src_alloc).results[0];
        let cv = mk(
            &mut ctx,
            ("VPUIP", "ConcatView"),
            vec![src_buff],
            vec![cmx1152.clone()],
        );
        let cv_res = ctx.op(cv).results[0];
        let sv = mk(
            &mut ctx,
            ("VPUIP", "SubView"),
            vec![cv_res],
            vec![cmx1_strided.clone()],
        );
        ctx.set_attr(
            sv,
            "static_offsets",
            Attribute::IntArray(vec![0, 0, 0, 1151]),
        );
        ctx.set_attr(sv, "static_sizes", Attribute::IntArray(vec![1, 1, 1, 1]));
        let sv_res = ctx.op(sv).results[0];
        // the CMX2CMX copy: input = the SubView result, output_buff =
        // a [1,1,1,1] CMX buffer of the SAME strided type
        let out_alloc = mk(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![cmx1_strided.clone()],
        );
        let out_buff = ctx.op(out_alloc).results[0];
        let copy = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![sv_res, out_buff],
            vec![cmx1_strided.clone()],
        );
        let copy_res = ctx.op(copy).results[0];
        // the user: an SW.Kernel reading the copy result (both CMX)
        let k_out_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![f16cmx1.clone()]);
        let k_out = ctx.op(k_out_alloc).results[0];
        let kernel = mk(
            &mut ctx,
            ("VPUIP", "SW.Kernel"),
            vec![copy_res, k_out],
            vec![f16cmx1.clone()],
        );
        let changed = cmx_to_cmx_copy(&mut ctx, copy).expect("the arm runs");
        assert!(changed, "the demand fits — the copy folds");
        // the kernel now reads the SubView result; the copy is gone
        assert_eq!(ctx.op(kernel).operands[0], sv_res);
        assert!(ctx.users(sv_res).contains(&kernel));
        let ops = ctx.block(block).ops.clone();
        assert!(!ops.contains(&copy));
    }

    /// The OOM side of the same check: a SubView source LARGER than
    /// the total CMX makes the post-fold demand exceed
    /// VPU::getTotalCMXSize — the copy is kept (isInputCompatible
    /// false, :1043-1048).
    #[test]
    fn cmx_to_cmx_copy_subview_input_keeps_copy_when_demand_exceeds() {
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        // [1,1,1,2,000,000] I32 = 8,000,000 B > the 1,471,472-B CMX
        let mk4 = |n: i64, kind: MemoryKind| {
            NdType::new(
                Shape(vec![1, 1, 1, n]),
                DimsOrder::NCHW,
                ElemType::I32,
                kind,
            )
        };
        let cmx_big = mk4(2_000_000, MemoryKind::CMX_NN);
        let cmx1 = mk4(1, MemoryKind::CMX_NN);
        let f16cmx1 = NdType::new(
            Shape(vec![1, 1, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::CMX_NN,
        );
        let mk = |ctx: &mut IrContext, name: (&str, &str), ops: Vec<ValueId>, res: Vec<NdType>| {
            create_op_at(
                ctx,
                OpName::new(name.0, name.1),
                ops,
                res,
                None,
                InsertPos::BlockEnd(block),
            )
        };
        let src_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![cmx_big.clone()]);
        let src_buff = ctx.op(src_alloc).results[0];
        let sv = mk(
            &mut ctx,
            ("VPUIP", "SubView"),
            vec![src_buff],
            vec![cmx1.clone()],
        );
        let sv_res = ctx.op(sv).results[0];
        let out_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![cmx1.clone()]);
        let out_buff = ctx.op(out_alloc).results[0];
        let copy = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![sv_res, out_buff],
            vec![cmx1.clone()],
        );
        let copy_res = ctx.op(copy).results[0];
        let k_out_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![f16cmx1.clone()]);
        let k_out = ctx.op(k_out_alloc).results[0];
        let kernel = mk(
            &mut ctx,
            ("VPUIP", "SW.Kernel"),
            vec![copy_res, k_out],
            vec![f16cmx1.clone()],
        );
        let changed = cmx_to_cmx_copy(&mut ctx, copy).expect("the arm runs");
        assert!(
            !changed,
            "the demand exceeds the total CMX — the copy stays"
        );
        // the kernel still reads the copy's result
        assert_eq!(ctx.op(kernel).operands[0], copy_res);
        let ops = ctx.block(block).ops.clone();
        assert!(ops.contains(&copy));
    }

    /// The dynamic_tile gate (:1053-1064): an SW.Kernel user whose
    /// entry is dynamic_tile keeps the copy even when the demand fits
    /// (the runtime-shaped-tile class).
    #[test]
    fn cmx_to_cmx_copy_dynamic_tile_user_keeps_copy() {
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let cmx1 = NdType::new(
            Shape(vec![1, 1, 1, 1]),
            DimsOrder::NCHW,
            ElemType::I32,
            MemoryKind::CMX_NN,
        );
        let f16cmx1 = NdType::new(
            Shape(vec![1, 1, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::CMX_NN,
        );
        let mk = |ctx: &mut IrContext, name: (&str, &str), ops: Vec<ValueId>, res: Vec<NdType>| {
            create_op_at(
                ctx,
                OpName::new(name.0, name.1),
                ops,
                res,
                None,
                InsertPos::BlockEnd(block),
            )
        };
        let a = mk(&mut ctx, ("memref", "alloc"), vec![], vec![cmx1.clone()]);
        let a_res = ctx.op(a).results[0];
        let copy = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![a_res, a_res],
            vec![cmx1.clone()],
        );
        let copy_res = ctx.op(copy).results[0];
        let k_out_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![f16cmx1.clone()]);
        let k_out = ctx.op(k_out_alloc).results[0];
        let kernel = mk(
            &mut ctx,
            ("VPUIP", "SW.Kernel"),
            vec![copy_res, k_out],
            vec![f16cmx1.clone()],
        );
        ctx.set_attr(
            kernel,
            "kernel_function",
            crate::vpux::ir::Attribute::Str("@VPU.SW::@dynamic_tile".into()),
        );
        let changed = cmx_to_cmx_copy(&mut ctx, copy).expect("the arm runs");
        assert!(!changed, "a dynamic_tile user keeps the copy");
        assert_eq!(ctx.op(kernel).operands[0], copy_res);
    }

    /// The MILE-48 root form (the rotary pad_filter cluster's Expand
    /// input-copy, 2-D analog): the parent concat's own buffer dies in
    /// favor of a fresh SubView at the matched copy's window of the
    /// child buffer, the matched Copy disappears (the child concat's
    /// first input becomes the parent concat's result — blocking
    /// ConcatViewWithCopy on it), and the outer DDR→CMX Copy survives
    /// (optimize_copies.cpp:1704-1753).
    #[test]
    /// THE LFM CONV-GATING SCALESHIFT CLASS (:2121-2276, the
    /// PermuteCast arm): ConcatView -> PermuteCast -> Copy(DDR->CMX).
    /// The staging buffer is retyped to the PermuteCast INPUT's form,
    /// the halves re-targeted into SubViews of it, and the staging
    /// Copy replaced by a NEW PermuteCast over the new CMX concat —
    /// the [2048,16,1,1] whole-tensor staging DMA dies (the reference's
    /// own BT14-exit form).
    #[test]
    fn concat_view_with_copy_permute_cast_retypes_the_staging_buffer() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
        let nchw = DimsOrder::NCHW;
        let nhwc = DimsOrder::NHWC;
        let mk_ty = |shape: Vec<i64>, order: DimsOrder, kind: MemoryKind| {
            NdType::new(Shape(shape), order, ElemType::F16, kind)
        };
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let mk = |ctx: &mut IrContext, name: (&str, &str), ops: Vec<ValueId>, res: Vec<NdType>| {
            create_op_at(
                ctx,
                OpName::new(name.0, name.1),
                ops,
                res,
                None,
                InsertPos::BlockEnd(block),
            )
        };
        let sv_at =
            |ctx: &mut IrContext, src: ValueId, off: Vec<i64>, size: Vec<i64>, ty: &NdType| {
                let sv = mk(ctx, ("VPUIP", "SubView"), vec![src], vec![ty.clone()]);
                ctx.set_attr(sv, "static_offsets", Attribute::IntArray(off));
                ctx.set_attr(sv, "static_sizes", Attribute::IntArray(size));
                ctx.op(sv).results[0]
            };
        // the scale/pad consts + the old DDR concat buffer
        let ddr_scale = mk_ty(vec![2048, 1, 1, 1], nchw, MemoryKind::DDR);
        let ddr_pad = mk_ty(vec![2048, 15, 1, 1], nchw, MemoryKind::DDR);
        let ddr_concat = mk_ty(vec![2048, 16, 1, 1], nchw, MemoryKind::DDR);
        let cmx_stage_nhwc = mk_ty(vec![2048, 16, 1, 1], nhwc, MemoryKind::CMX_NN);
        let decl1 = mk(
            &mut ctx,
            ("const", "Declare"),
            vec![],
            vec![ddr_scale.clone()],
        );
        let decl2 = mk(
            &mut ctx,
            ("const", "Declare"),
            vec![],
            vec![ddr_pad.clone()],
        );
        let old_buf = mk(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![ddr_concat.clone()],
        );
        let (decl1_res, decl2_res, old_buf_res) = (
            ctx.op(decl1).results[0],
            ctx.op(decl2).results[0],
            ctx.op(old_buf).results[0],
        );
        let sv1 = sv_at(
            &mut ctx,
            old_buf_res,
            vec![0, 0, 0, 0],
            vec![2048, 1, 1, 1],
            &ddr_scale,
        );
        let c1 = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![decl1_res, sv1],
            vec![ddr_scale.clone()],
        );
        let sv2 = sv_at(
            &mut ctx,
            old_buf_res,
            vec![0, 1, 0, 0],
            vec![2048, 15, 1, 1],
            &ddr_pad,
        );
        let c2 = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![decl2_res, sv2],
            vec![ddr_pad.clone()],
        );
        let (c1_res, c2_res) = (ctx.op(c1).results[0], ctx.op(c2).results[0]);
        let cv = mk(
            &mut ctx,
            ("VPUIP", "ConcatView"),
            vec![c1_res, c2_res, old_buf_res],
            vec![ddr_concat.clone()],
        );
        let cv_res = ctx.op(cv).results[0];
        // the PermuteCast + the whole-tensor staging Copy
        let pc = mk(
            &mut ctx,
            ("VPUIP", "PermuteCast"),
            vec![cv_res],
            vec![mk_ty(vec![2048, 16, 1, 1], nhwc, MemoryKind::DDR)],
        );
        ctx.set_attr(pc, "dst_order", Attribute::Opaque("NHWC".into()));
        ctx.set_attr(pc, "mem_perm", Attribute::Opaque("NHWC".into()));
        let pc_res = ctx.op(pc).results[0];
        let stage_buf = mk(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![cmx_stage_nhwc.clone()],
        );
        let stage_buf_res = ctx.op(stage_buf).results[0];
        let staging = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![pc_res, stage_buf_res],
            vec![cmx_stage_nhwc.clone()],
        );
        let staging_res = ctx.op(staging).results[0];
        // the conv reading the staging copy's result
        let nce_out = mk(
            &mut ctx,
            ("memref", "alloc"),
            vec![],
            vec![mk_ty(vec![1, 2048, 1, 1], nhwc, MemoryKind::CMX_NN)],
        );
        let nce_out_res = ctx.op(nce_out).results[0];
        let nce = mk(
            &mut ctx,
            ("VPUIP", "NCEClusterTask"),
            vec![staging_res, nce_out_res],
            vec![mk_ty(vec![1, 2048, 1, 1], nhwc, MemoryKind::CMX_NN)],
        );
        let stage_buf_final = stage_buf_res;
        // run the pass
        let pctx = crate::vpux::passes::PassContext::default();
        OptimizeCopiesPass
            .run(&mut ctx, &pctx)
            .expect("the pass runs");
        // the old chain is gone
        assert!(ctx.op(staging).block.is_none(), "the staging Copy dies");
        assert!(ctx.op(cv).block.is_none(), "the old ConcatView dies");
        assert!(ctx.op(c1).block.is_none() && ctx.op(c2).block.is_none());
        assert!(ctx.op(old_buf).block.is_none(), "the old DDR buffer dies");
        // the staging buffer is RETYPED to the PermuteCast input's form
        assert_eq!(ctx.value(stage_buf_final).ty.order, nchw);
        assert_eq!(ctx.value(stage_buf_final).ty.mem_kind, MemoryKind::CMX_NN);
        // the conv reads a NEW PermuteCast over a ConcatView over the
        // retyped buffer — result type the ORIGINAL staging type
        let new_weights = ctx.op(nce).operands[0];
        let new_pc = ctx.defining_op(new_weights).expect("a defining op");
        assert_eq!(ctx.op(new_pc).name, OpName::new("VPUIP", "PermuteCast"));
        assert_eq!(ctx.value(new_weights).ty, cmx_stage_nhwc);
        let new_pc_src = ctx.op(new_pc).operands[0];
        let new_cv = ctx.defining_op(new_pc_src).expect("a defining op");
        assert_eq!(ctx.op(new_cv).name, OpName::new("VPUIP", "ConcatView"));
        assert_eq!(
            ctx.op(new_cv).operands.last().copied(),
            Some(stage_buf_final)
        );
        // the dst_order / mem_perm carried over
        assert_eq!(
            ctx.get_attr(new_pc, "dst_order"),
            Some(&Attribute::Opaque("NHWC".into()))
        );
    }

    fn ddr2ddr_concat_input_moves_the_concat_into_the_child_buffer() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
        let mk_ty = |n: i64, kind: MemoryKind| {
            NdType::new(
                Shape(vec![n]),
                DimsOrder::from_num_dims(1),
                ElemType::F16,
                kind,
            )
        };
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let mk = |ctx: &mut IrContext, name: (&str, &str), ops: Vec<ValueId>, res: Vec<NdType>| {
            create_op_at(
                ctx,
                OpName::new(name.0, name.1),
                ops,
                res,
                None,
                InsertPos::BlockEnd(block),
            )
        };
        let sv_at = |ctx: &mut IrContext, src: ValueId, off: i64, size: i64, ty: &NdType| {
            let sv = mk(ctx, ("VPUIP", "SubView"), vec![src], vec![ty.clone()]);
            ctx.set_attr(sv, "static_offsets", Attribute::IntArray(vec![off]));
            ctx.set_attr(sv, "static_sizes", Attribute::IntArray(vec![size]));
            ctx.op(sv).results[0]
        };
        let ddr16 = mk_ty(16, MemoryKind::DDR);
        let ddr256 = mk_ty(256, MemoryKind::DDR);
        let ddr240 = mk_ty(240, MemoryKind::DDR);
        let ddr1 = mk_ty(1, MemoryKind::DDR);
        let ddr15 = mk_ty(15, MemoryKind::DDR);
        let cmx256 = mk_ty(256, MemoryKind::CMX_NN);
        // the consts sit at the func top in the real graph (outside
        // the between-range checkOpsSupportInferType walks)
        let decl1 = mk(&mut ctx, ("const", "Declare"), vec![], vec![ddr1.clone()]);
        let decl15 = mk(&mut ctx, ("const", "Declare"), vec![], vec![ddr15.clone()]);
        let decl240 = mk(&mut ctx, ("const", "Declare"), vec![], vec![ddr240.clone()]);
        let decl1_res = ctx.op(decl1).results[0];
        let decl15_res = ctx.op(decl15).results[0];
        let decl240_res = ctx.op(decl240).results[0];
        // the parent concat's own buffer + its two staged inputs
        let a1 = mk(&mut ctx, ("memref", "alloc"), vec![], vec![ddr16.clone()]);
        let a1_res = ctx.op(a1).results[0];
        let sv1 = sv_at(&mut ctx, a1_res, 0, 1, &ddr1);
        let c1 = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![decl1_res, sv1],
            vec![ddr1.clone()],
        );
        let sv2 = sv_at(&mut ctx, a1_res, 1, 15, &ddr15);
        let c2 = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![decl15_res, sv2],
            vec![ddr15.clone()],
        );
        let c1_res = ctx.op(c1).results[0];
        let c2_res = ctx.op(c2).results[0];
        // the parent concat over its own buffer
        let cv1 = mk(
            &mut ctx,
            ("VPUIP", "ConcatView"),
            vec![c1_res, c2_res, a1_res],
            vec![ddr16.clone()],
        );
        let cv1_res = ctx.op(cv1).results[0];
        // the child (expanded) buffer + the matched DDR2DDR copy
        let a2 = mk(&mut ctx, ("memref", "alloc"), vec![], vec![ddr256.clone()]);
        let a2_res = ctx.op(a2).results[0];
        let sv3 = sv_at(&mut ctx, a2_res, 0, 16, &ddr16);
        let c3 = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![cv1_res, sv3],
            vec![ddr16.clone()],
        );
        // the const-rooted zeros pad copy
        let sv4 = sv_at(&mut ctx, a2_res, 16, 240, &ddr240);
        let c4 = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![decl240_res, sv4],
            vec![ddr240.clone()],
        );
        let c3_res = ctx.op(c3).results[0];
        let c4_res = ctx.op(c4).results[0];
        // the child concat + the outer DDR->CMX copy
        let cv2 = mk(
            &mut ctx,
            ("VPUIP", "ConcatView"),
            vec![c3_res, c4_res, a2_res],
            vec![ddr256.clone()],
        );
        let cv2_res = ctx.op(cv2).results[0];
        let cmx_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![cmx256.clone()]);
        let cmx_alloc_res = ctx.op(cmx_alloc).results[0];
        let outer = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![cv2_res, cmx_alloc_res],
            vec![cmx256],
        );
        let fired = ddr_to_ddr_copy(&mut ctx, c3).expect("the pattern runs");
        assert!(fired);
        // the matched Copy is gone; the child concat's first input is
        // the parent concat's result (NOT a Copy)
        let ops = ctx.block(block).ops.clone();
        assert!(!ops.contains(&c3));
        assert_eq!(ctx.op(cv2).operands[0], cv1_res);
        assert!(
            ctx.defining_op(ctx.op(cv2).operands[0])
                .map(|d| ctx.op(d).name == OpName::new("VPUIP", "ConcatView"))
                == Some(true)
        );
        // the parent alloc is gone; a fresh SubView of the child
        // buffer at the copy's window replaced it
        assert!(!ops.contains(&a1));
        let new_svs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| {
                ctx.op(o).name == OpName::new("VPUIP", "SubView")
                    && ctx.op(o).operands.first() == Some(&a2_res)
                    && ctx
                        .get_attr(o, "static_sizes")
                        .and_then(|a| a.as_int_array())
                        .map(|s| s.to_vec() == vec![16])
                        .unwrap_or(false)
            })
            .collect();
        assert_eq!(new_svs.len(), 1, "exactly one fresh [16] SubView of A2");
        let new_sv_res = ctx.op(new_svs[0]).results[0];
        // the parent concat now writes the window (its output buffer
        // operand), and the staged SubViews read it
        assert_eq!(*ctx.op(cv1).operands.last().unwrap(), new_sv_res);
        for sv_res in [sv1, sv2] {
            let sv_op = ctx.defining_op(sv_res).unwrap();
            assert_eq!(ctx.op(sv_op).operands[0], new_sv_res);
        }
        // the outer DDR->CMX copy survives unchanged
        assert!(ops.contains(&outer));
        assert_eq!(ctx.op(outer).operands[0], cv2_res);
    }

    /// `isDDR2DDRCopyInput` (:1222-1263 + :1505-1519) — a DDR2DDR
    /// copy whose output feeds a DDR2CMX copy dies; the CMX copy
    /// reads the DDR value directly.
    #[test]
    fn ddr2ddr_copy_input_removed() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
        let mk_ty = |n: i64, kind: MemoryKind| {
            NdType::new(
                Shape(vec![n]),
                DimsOrder::from_num_dims(1),
                ElemType::F16,
                kind,
            )
        };
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let mk = |ctx: &mut IrContext, name: (&str, &str), ops: Vec<ValueId>, res: Vec<NdType>| {
            create_op_at(
                ctx,
                OpName::new(name.0, name.1),
                ops,
                res,
                None,
                InsertPos::BlockEnd(block),
            )
        };
        let ddr = mk_ty(8, MemoryKind::DDR);
        let cmx = mk_ty(8, MemoryKind::CMX_NN);
        let decl = mk(&mut ctx, ("const", "Declare"), vec![], vec![ddr.clone()]);
        let decl_res = ctx.op(decl).results[0];
        let mid_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![ddr.clone()]);
        let mid_alloc_res = ctx.op(mid_alloc).results[0];
        let mid = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![decl_res, mid_alloc_res],
            vec![ddr.clone()],
        );
        let cmx_alloc = mk(&mut ctx, ("memref", "alloc"), vec![], vec![cmx.clone()]);
        let mid_res = ctx.op(mid).results[0];
        let cmx_alloc_res = ctx.op(cmx_alloc).results[0];
        let cmx_copy = mk(
            &mut ctx,
            ("VPUIP", "Copy"),
            vec![mid_res, cmx_alloc_res],
            vec![cmx],
        );
        let fired = ddr_to_ddr_copy(&mut ctx, mid).expect("the pattern runs");
        assert!(fired);
        // the DDR2DDR copy is gone; the CMX copy reads the const
        assert!(!ctx.block(block).ops.contains(&mid));
        assert_eq!(ctx.op(cmx_copy).operands[0], decl_res);
    }
}
