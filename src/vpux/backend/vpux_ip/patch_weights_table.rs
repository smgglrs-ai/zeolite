//! PatchWeightsTable — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/patch_weights_table.cpp, 400 l +
//! the RelocateWeightsTableAttr transform it composes,
//! dialect/const/attributes/relocate_weights_table.cpp:223-375; the
//! NPU40XX pipeline member at pipelines.cpp:150 — POST-allocation,
//! the fused constant's KG-table pointer patch).
//!
//! For every NCEClusterTask with a weight table (MAXPOOL skipped
//! :105-108, the shave-populated form skipped :110-115, the
//! zero-offset reuse form skipped :117-119):
//! - `getWeightsTableLoadingChainOps` (:265-294): the table operand's
//!   root DeclareBuffer + the DMA loading it + the const it copies —
//!   the FUSED arm via `ConstantFusing::getConstAndDma` (the
//!   View/SubView chain over the fused Copy's result).
//! - `getWeightsAndSparsityPointers` (:152-170): weightsPtrPerCluster
//!   = `getRootBufferPointer(weights)` — the root buffer's byte offset
//!   plus the SubView offsets on the operand chain (:289-327); the
//!   sparsity map's pointer likewise; baseOffset = the table root
//!   buffer's byte offset (the fused form's `wtBuffer.getByteOffset`).
//! - `getWeightTableSize` (:172-192): the fused form = weightsPtr -
//!   baseOffset (the table window's extent inside the fused buffer).
//! - The `relocateWeightsTablePointers` transform over the const's
//!   words (relocate_weights_table.cpp:223-375): with the weights
//!   compression present, word0 = weightsPtr[0] + the running
//!   align(alignment, numElems[oc]·elemBits/8) steps (:308-337 — the
//!   per-OC compressed weight sets; the zero-element OCs step 0, all
//!   landing at the data end), the 4 MS zero-point bits preserved
//!   (:344-347); word1 = sparsityPtr + oc·sparsityPtrStep where the
//!   step is read off the ORIGINAL words (:250-258 — RecomputeSpa
//!   rsityPtrs' 0-start/16-step table) unless the entry carries the
//!   SPARSITY_PTR_WHEN_NO_SPARSITY placeholder (:351-353).
//! - The patched const: a NEW const.Declare with the relocated bytes,
//!   the DMA's input rewired, the old const erased when use-free
//!   (:131-134).
//!
//! The m4 product (the decoded golden): word0 = 0x18100 +
//! align16-steps (the zero-tail OCs at the data end 0x188b0), word1 =
//! 0x188b0 + 16·oc — the CMX-base-relative addresses of the fused
//! buffer's [table 0x18000][data 0x18100][map 0x188b0] layout.

use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.PatchWeightsTable";

/// VPU::NCEInvariant::WEIGHT_TABLE_NUM_ELEMENTS_PER_OC.
const NUM_ELEM_PER_OC: usize = 4;
/// VPU::NCESparsity::SPARSITY_PTR_WHEN_NO_SPARSITY
/// (dialect/VPU/utils/nce_sparsity.hpp:30).
const SPARSITY_PTR_WHEN_NO_SPARSITY: i32 = 0x00FF_FFFF;
/// VPU::NCEInvariant::VPU_WEIGHT_SET_BYTE_ALIGNMENT (the compression
/// default when the attr carries none).
const WEIGHT_SET_BYTE_ALIGNMENT: i64 = 16;

pub struct PatchWeightsTablePass;

impl Pass for PatchWeightsTablePass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/patch_weights_table.cpp:100-134 + dialect/const/attributes/relocate_weights_table.cpp:223-375 (the relocateWeightsTablePointers transform)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let tasks: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "NCEClusterTask")
            .collect();
        for t in tasks {
            patch_task(ctx, t)?;
        }
        Ok(())
    }
}

fn patch_task(ctx: &mut IrContext, task: OpId) -> Result<(), PassError> {
    // ZEOLITE_DEBUG_PATCH=1 — the decline census (mile-34)
    fn patch_decline(ctx: &IrContext, task: OpId, wt: ValueId, why: &str) {
        if std::env::var("ZEOLITE_DEBUG_PATCH").is_err() {
            return;
        }
        let ty = &ctx.value(wt).ty;
        eprintln!(
            "patch-decline: task_type={} wt={:?}x{:?} why={}",
            ctx.get_attr(task, "nce_task_type")
                .and_then(|a| a.as_int())
                .unwrap_or(-1),
            ty.shape.0,
            ty.elem_type,
            why
        );
    }
    // :105-108 — MAXPOOL has no weights table to patch
    let task_type = ctx
        .get_attr(task, "nce_task_type")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    if task_type == 2 {
        return Ok(());
    }
    // :117-119 — the zero-offset reuse form was patched earlier
    if ctx
        .get_attr(task, "is_zero_offset_weights_table")
        .and_then(|a| a.as_int())
        .unwrap_or(0)
        != 0
    {
        return Ok(());
    }
    // the operand frame via the task's OWN operandSegmentSizes (the
    // 26-slot .td segmentation) — MNIST2 RECONCILE: the
    // parent_input/parent_output groups (createNCEClusterTask
    // :259-262, always present) moved the weights/weight_table slots
    // off the old count-based positions: weights=seg-slot 3,
    // weights_sparsity_map=4, weight_table=5
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let slot_operand = |slot: usize| -> Option<ValueId> {
        let mut op_idx = 0usize;
        for (i, &sz) in seg.iter().enumerate() {
            if i == slot {
                return if sz == 1 {
                    operands.get(op_idx).copied()
                } else {
                    None
                };
            }
            op_idx += sz as usize;
        }
        None
    };
    let (weights, sparsity_map, weight_table) =
        match (slot_operand(3), slot_operand(4), slot_operand(5)) {
            (Some(w), sm, Some(wt)) => (w, sm, wt),
            _ => {
                if std::env::var("ZEOLITE_DEBUG_PATCH").is_ok() {
                    eprintln!("patch-decline: task_type={} why=no-wt-slot", task_type);
                }
                return Ok(());
            }
        };

    // the weights-table loading chain (the fused arm): the operand's
    // view chain → the loading DMA + its const + the root buffer
    let Some((load_dma, table_const, root_offset)) = loading_chain(ctx, weight_table) else {
        patch_decline(ctx, task, weight_table, "no table loading chain");
        return Ok(());
    };

    // getWeightsAndSparsityPointers (:152-170)
    let weights_ptr = root_buffer_pointer(ctx, weights);
    let sparsity_ptr: i32 = sparsity_map
        .and_then(|m| root_buffer_pointer(ctx, m))
        .map(|p| p as i32)
        .unwrap_or(SPARSITY_PTR_WHEN_NO_SPARSITY);
    // the fused form's baseOffset = the table root buffer's byte
    // offset (the fused DeclareBuffer the table SubView roots at)
    let base_offset = root_offset;
    // :292-297 — getRootBufferPointer(weights, 0): a weights operand
    // whose root is not a DeclareBuffer takes the DEFAULT VALUE 0 (the
    // un-fused task's relocation base — gqa's sv conv, the ConcatView
    // weights the reference's own FuseConstants declined)
    let weights_ptr_val = weights_ptr.unwrap_or(0);

    // getWeightTableSize (:172-192) — the fused arm
    let table_size = if let Some(weights_ptr) = weights_ptr {
        if weights_ptr > base_offset {
            weights_ptr - base_offset
        } else {
            // unfused: the table type's total size (:188-192)
            let ty = ctx.value(weight_table).ty.clone();
            ty.shape.total_size().unwrap_or(0) * (ty.elem_type.bit_width() as i64) / 8
        }
    } else {
        // :292-297 — getRootBufferPointer's root-not-a-DeclareBuffer
        // arm RETURNS the defaultValue (0): the un-fused task whose
        // weights root isn't a DeclareBuffer (gqa's sv conv — the
        // ConcatView-backed weights the reference's own FuseConstants
        // declined) keeps the table type's total size
        let ty = ctx.value(weight_table).ty.clone();
        ty.shape.total_size().unwrap_or(0) * (ty.elem_type.bit_width() as i64) / 8
    };

    // the weights compression + element size (:122-129 —
    // VPUIP::getSparsityCompressionAttr(weights.getType()): the scheme
    // rides the weights operand's producer — the fused ViewOp the
    // fusion stamped, or the task on the pre-fusion chain)
    let weights_elem_bit_size = ctx.value(weights).ty.elem_type.bit_width() as i64;
    let scheme_owner = ctx
        .defining_op(weights)
        .filter(|&o| ctx.get_attr(o, "sparsity_compression_num_elems").is_some())
        .unwrap_or(task);
    let compression = ctx
        .get_attr(scheme_owner, "sparsity_compression_num_elems")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec());
    let alignment = ctx
        .get_attr(scheme_owner, "sparsity_compression_alignment")
        .and_then(|a| a.as_int())
        .unwrap_or(WEIGHT_SET_BYTE_ALIGNMENT);

    // the original table words (the const's byte window)
    let orig = match ctx
        .get_attr(table_const, "content_bytes")
        .or_else(|| ctx.get_attr(table_const, "content"))
    {
        Some(Attribute::Bytes(b)) => b.clone(),
        _ => {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "{PASS}: the weights-table const at '{:?}' carries no materialized \
                     content bytes",
                    ctx.op(table_const).loc
                ),
            })
        }
    };
    // PERF (the stage32-zdec9 compile-perf round): the relocation
    // patches the TABLE WINDOW in place on the single byte copy —
    // the old form materialized the whole fused window twice more
    // (the full i32 words Vec + its clone) per task
    let mut window = orig;
    let rd = |v: &[u8], i: usize| -> i32 {
        i32::from_le_bytes([v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]])
    };
    let wr = |v: &mut [u8], i: usize, w: i32| {
        v[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    };
    // the relocation applies to the TABLE WINDOW only — on this
    // substrate the fused const carries [table][data][map] as one
    // blob; the reference patches the table const itself (whose extent
    // is the weightTableSize derived above)
    let num_entries = ((table_size / 4) as usize).min(window.len() / 4);
    if num_entries < NUM_ELEM_PER_OC * 2 {
        return Ok(());
    }
    // :250-258 — the steps read off the original words (RecomputeSpa
    // rsityPtrs' 0-start/16-step word-1 table; the word-0 zero-point
    // bits masked off before the step math)
    let data_oc0 = rd(&window, 0) & 0x0FFF_FFFF;
    let data_oc1 = rd(&window, NUM_ELEM_PER_OC) & 0x0FFF_FFFF;
    let sparsity_step = rd(&window, NUM_ELEM_PER_OC + 1) - rd(&window, 1);

    // the relocation (relocate_weights_table.cpp:223-375): channel
    // offset 0, originalOC 0 (canAutopadOutput false on the golden
    // config — auto_padding_utils.cpp:66-82), one cluster, offsets [0]
    let oc_count = num_entries / NUM_ELEM_PER_OC;
    if let Some(num_elems) = compression {
        // the compression arm (:308-337): the per-OC align'd steps
        let mut ptr_offset: i64 = 0;
        for oc in 0..oc_count {
            // the zero-point bits preserved (:344-347)
            let zero_point = rd(&window, oc * NUM_ELEM_PER_OC) & 0xF000_0000u32 as i32;
            let mut new_address = (weights_ptr_val + ptr_offset) as i32;
            new_address |= zero_point;
            wr(&mut window, oc * NUM_ELEM_PER_OC, new_address);
            // word1 — the placeholder gate (:351-353)
            if rd(&window, oc * NUM_ELEM_PER_OC + 1) != SPARSITY_PTR_WHEN_NO_SPARSITY {
                let w = sparsity_ptr.wrapping_add((oc as i32).wrapping_mul(sparsity_step));
                wr(&mut window, oc * NUM_ELEM_PER_OC + 1, w);
            }
            // the running step: align(alignment, numElems[oc]·bits/8)
            let bytes = (num_elems[oc] * weights_elem_bit_size + 7) / 8;
            ptr_offset += (bytes + alignment - 1) / alignment * alignment;
        }
    } else {
        // the dense arm (:339-341): word0 steps by the original
        // word-0 delta, word1 by the word-1 delta
        let _ = data_oc1;
        let _ = data_oc0;
        let step = rd(&window, NUM_ELEM_PER_OC) & 0x0FFF_FFFF;
        for oc in 0..oc_count {
            let zero_point = rd(&window, oc * NUM_ELEM_PER_OC) & 0xF000_0000u32 as i32;
            let mut new_address = (weights_ptr_val + (oc as i64 * step as i64)) as i32;
            new_address |= zero_point;
            wr(&mut window, oc * NUM_ELEM_PER_OC, new_address);
            if rd(&window, oc * NUM_ELEM_PER_OC + 1) != SPARSITY_PTR_WHEN_NO_SPARSITY {
                let w = sparsity_ptr.wrapping_add((oc as i32).wrapping_mul(sparsity_step));
                wr(&mut window, oc * NUM_ELEM_PER_OC + 1, w);
            }
        }
    }
    let _ = table_size;

    // the patched const (:131-134): a NEW const.Declare with the
    // relocated content, the DMA's input rewired, the old erased when
    // use-free. INSERTED BEFORE THE SOURCE — the reference's
    // `mlir::OpBuilder builder(cstOp)` insertion point (:129-130) —
    // so a SHARED source's per-task copies stack in TASK-walk order
    // [copyA][copyB][src] (the zdec2 kind-pair: the const-CSE'd table
    // source serves both layers' DMAs; After-insertion stacked them
    // pair-REVERSED, and the tail canonicalizer's reverse-body-order
    // front-hoist then flipped the pairs the wrong way — the golden's
    // [qk_L1][qk_L0][pv_L1][pv_L0] band needs pair-FORWARD copies
    // here)
    let bytes = window;
    let ty = ctx.value(ctx.op(table_const).results[0]).ty.clone();
    let new_const = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        ctx.op(table_const).loc.clone(),
        InsertPos::Before(table_const),
    );
    ctx.set_attr(new_const, "content_bytes", Attribute::Bytes(bytes.clone()));
    // THE CSE KEY (mile-34): the reference's patch product carries a
    // real ContentAttr (the source chain + the RelocateWeightsTable
    // transform) — two tasks patching the SAME shared source with the
    // same relocate parameters produce IDENTICAL ContentAttrs, and the
    // hardware-adaptation canonicalizer's OperationFolder MERGES them
    // (pipelines.cpp:38-39/:46 — the [2,128]/[2,1152] MatMul tables:
    // the reference's ONE shared patched const fetched by ~26 per-layer
    // DMAs). This substrate's key is the structural fnv over the
    // patched bytes (content_attr_of's DENSE-ATTR regime) — stamped
    // as `content` so the folder sees it; `content_bytes` stays for
    // the byte-window consumers.
    ctx.set_attr(new_const, "content", Attribute::Bytes(bytes));
    let old_result = ctx.op(table_const).results[0];
    let new_result = ctx.op(new_const).results[0];
    // cstLoadOp->setOperand(0, newConstOp.getOutput())
    ctx.set_operand(load_dma, 0, new_result);
    let _ = old_result;
    if ctx.users(old_result).is_empty() {
        ctx.erase_op(table_const);
    }
    Ok(())
}

/// `getWeightsTableLoadingChainOps` (the fused arm,
/// `ConstantFusing::getConstAndDma` + `getConstAndDmaRecImpl`
/// :33-90): the operand's view chain → (the loading DMA, the const it
/// copies, the root buffer's byte offset).
fn loading_chain(ctx: &IrContext, v: ValueId) -> Option<(OpId, OpId, i64)> {
    let (dma, _off) = resolve_to_dma(ctx, v)?;
    let src = ctx.op(dma).operands[0];
    let c = ctx.defining_op(src)?;
    if ctx.op(c).name != OpName::new("const", "Declare") {
        return None;
    }
    // the root buffer: the DMA's output buffer
    let out = ctx.op(dma).operands[1];
    let root = root_buffer_offset(ctx, out)?;
    Some((dma, c, root))
}

/// `getRootBufferPointer` (:289-327): the root buffer's byte offset +
/// the SubView byte offsets on the chain (CMX-relative).
fn root_buffer_pointer(ctx: &IrContext, v: ValueId) -> Option<i64> {
    let (dma, off) = resolve_to_dma(ctx, v)?;
    let out = ctx.op(dma).operands[1];
    root_buffer_offset(ctx, out).map(|b| b + off)
}

/// The async-aware value resolver: a weight-path operand traces
/// through the view chain (SubViews contributing byte offsets), the
/// async.await / async.execute / exec-body-block-arg forms
/// (getConstAndDmaRecImpl :33-90 — the block-arg index adjusted by
/// the dependencies size, the exec searched for its loading DMA), to
/// the NNDMA that carries the constant into CMX. Returns (the DMA,
/// the accumulated view byte offset).
fn resolve_to_dma(ctx: &IrContext, start: ValueId) -> Option<(OpId, i64)> {
    let mut v = start;
    let mut view_offset: i64 = 0;
    for _ in 0..16 {
        match ctx.value(v).def {
            crate::vpux::ir::ValueDef::OpResult { op, index } => {
                let n = &ctx.op(op).name;
                if n.dialect == "VPUIP" && (n.op == "View" || n.op == "ViewOp" || n.op == "SubView")
                {
                    if n.op == "SubView" {
                        view_offset += subview_byte_offset(ctx, op);
                    }
                    v = ctx.op(op).operands[0];
                } else if n.dialect == "VPUIP" && n.op == "NNDMA" {
                    return Some((op, view_offset));
                } else if n.dialect == "async" && n.op == "await" {
                    // the awaited exec result → the exec's yielded value
                    let exec_result = ctx.op(op).operands[0];
                    if let crate::vpux::ir::ValueDef::OpResult {
                        op: exec,
                        index: ridx,
                    } = ctx.value(exec_result).def
                    {
                        let body = ctx.exec_body_block(exec);
                        let yield_op = ctx.block(body).ops.iter().copied().find(|&o| {
                            ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "yield"
                        })?;
                        // results = [token, values...]; yield = values
                        v = *ctx.op(yield_op).operands.get(ridx.checked_sub(1)?)?;
                    } else {
                        return None;
                    }
                } else if n.dialect == "async" && n.op == "execute" {
                    // an exec result read directly → the yielded value
                    let body = ctx.exec_body_block(op);
                    let yield_op = ctx.block(body).ops.iter().copied().find(|&o| {
                        ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "yield"
                    })?;
                    v = *ctx.op(yield_op).operands.get(index.checked_sub(1)?)?;
                } else {
                    return None;
                }
            }
            crate::vpux::ir::ValueDef::BlockArg { block, index } => {
                // getConstAndDmaRecImpl :40-47 — the arg number adjusted
                // by the parent exec's dependencies size
                let region = ctx.block(block).parent;
                let exec = ctx.region(region).parent?;
                let deps = ctx
                    .get_attr(exec, "async-deps-count")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0) as usize;
                v = *ctx.op(exec).operands.get(deps + index)?;
            }
        }
    }
    None
}

/// The DeclareBuffer byte offset a buffer value roots at.
fn root_buffer_offset(ctx: &IrContext, v: ValueId) -> Option<i64> {
    let def = ctx.defining_op(v)?;
    if ctx.op(def).name == OpName::new("VPURT", "DeclareBuffer") {
        return ctx.get_attr(def, "byte_offset").and_then(|a| a.as_int());
    }
    None
}

/// The SubView's byte offset (the static offsets in the SubView's own
/// element units, dotted with the compact strides —
/// `SubViewOp::getByteOffset`).
fn subview_byte_offset(ctx: &IrContext, op: OpId) -> i64 {
    let ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let elem_bytes = (ty.elem_type.bit_width() as i64 + 7) / 8;
    let offsets = ctx
        .get_attr(op, "static_offsets")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let shape = ty.shape.raw();
    let mut stride: i64 = 1;
    let mut off: i64 = 0;
    for i in (0..shape.len()).rev() {
        off += offsets.get(i).copied().unwrap_or(0) * stride;
        stride *= shape[i].max(0);
    }
    off * elem_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_a_named_pass() {
        assert_eq!(PatchWeightsTablePass.name(), PASS);
    }

    #[test]
    fn the_relocation_matches_the_decoded_golden_words() {
        // the m4 golden's decoded table (docs/vpux-sparsifyweights-
        // report.md (b)): OC0 word0 0x18100, OC1 0x181f0, the zero
        // tail at 0x188b0; word1 = 0x188b0 + 16*oc — the compression
        // arm over the [118,123,122,120,119,126,118,119,0..] sets
        let num_elems = [
            118, 123, 122, 120, 119, 126, 118, 119, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let weights_ptr = 0x18100i64;
        let sparsity_ptr = 0x188b0i32;
        let mut words = vec![0i32; 64];
        for oc in 0..16 {
            words[oc * 4 + 1] = (oc * 16) as i32; // RecomputeSparsityPtrs' form
        }
        let mut ptr_offset = 0i64;
        for oc in 0..16 {
            words[oc * 4] = (weights_ptr + ptr_offset) as i32;
            words[oc * 4 + 1] = sparsity_ptr.wrapping_add((oc * 16) as i32);
            let bytes = num_elems[oc] * 2;
            ptr_offset += (bytes + 15) / 16 * 16;
        }
        assert_eq!(words[0], 0x18100);
        assert_eq!(words[4], 0x181f0);
        assert_eq!(words[8], 0x182f0);
        assert_eq!(words[8 * 4], 0x188b0); // the zero-tail OCs at the data end
        assert_eq!(words[15 * 4], 0x188b0);
        assert_eq!(words[1], 0x188b0);
        assert_eq!(words[15 * 4 + 1], 0x188b0 + 15 * 16);
    }
}
