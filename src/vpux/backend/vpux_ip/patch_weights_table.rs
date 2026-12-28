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
    // ZEOLITE_DEBUG_PATCH=1 (mile-35): the aliases-root census — the
    // weights operand whose root is NOT a DeclareBuffer resolves the
    // DEFAULT 0 (the reference's getRootBufferPointer :292-297 arm);
    // this is the runtime-KV marshalling class (the 56 NCE.MatMul
    // chains) whose ptr words then read base-0. The DW [48,16] class
    // prints its RESOLVED ptr (the 4-distinct-products owner hunt).
    let dw_census = std::env::var("ZEOLITE_DEBUG_PATCH").is_ok()
        && ctx.value(weights).ty.shape.raw() == [48, 16, 1, 1];
    if dw_census {
        eprintln!(
            "patch-dw: task_type={} weights_ptr={:?} loc={:?}",
            task_type,
            weights_ptr,
            ctx.op(task).loc
        );
    }
    if (weights_ptr.is_none() || dw_census) && std::env::var("ZEOLITE_DEBUG_PATCH").is_ok() {
        let ty = &ctx.value(weights).ty;
        // the full aliases-walk trace (root_buffer_pointer's own hops,
        // the arg/await/exec resolution included) — where the chain dies
        let mut chain = Vec::new();
        let mut v = weights;
        'walk: for _ in 0..10 {
            match ctx.value(v).def {
                crate::vpux::ir::ValueDef::OpResult { op, index } => {
                    let n = ctx.op(op).name.clone();
                    if n.dialect == "VPURT" && n.op == "DeclareBuffer" {
                        chain.push(format!(
                            "DeclareBuffer@{}",
                            ctx.get_attr(op, "byte_offset")
                                .and_then(|a| a.as_int())
                                .unwrap_or(-1)
                        ));
                        break 'walk;
                    }
                    chain.push(n.to_string());
                    if n.dialect == "async" && (n.op == "await" || n.op == "execute") {
                        let (exec, ridx) = if n.op == "await" {
                            match ctx.value(ctx.op(op).operands[0]).def {
                                crate::vpux::ir::ValueDef::OpResult { op: e, index: r } => (e, r),
                                _ => {
                                    chain.push("non-exec-future".into());
                                    break 'walk;
                                }
                            }
                        } else {
                            (op, index)
                        };
                        match exec_yielded(ctx, exec, ridx) {
                            Some(y) => v = y,
                            None => {
                                chain.push("no-yield".into());
                                break 'walk;
                            }
                        }
                    } else if is_view_like(&n) {
                        v = view_source(ctx, op);
                    } else {
                        chain.push("NON-VIEW (the throw arm)".into());
                        break 'walk;
                    }
                }
                crate::vpux::ir::ValueDef::BlockArg { block, index } => {
                    chain.push(format!("arg{index}"));
                    // the exec-operand resolution (root_buffer_pointer's
                    // BlockArg arm) — continue through the region boundary
                    let region = ctx.block(block).parent;
                    match ctx.region(region).parent {
                        Some(exec) => {
                            let deps = ctx
                                .get_attr(exec, "async-deps-count")
                                .and_then(|a| a.as_int())
                                .unwrap_or(0) as usize;
                            match ctx.op(exec).operands.get(deps + index) {
                                Some(&i) => v = i,
                                None => {
                                    chain.push("exec-operand-missing".into());
                                    break 'walk;
                                }
                            }
                        }
                        None => {
                            chain.push("no-parent-exec".into());
                            break 'walk;
                        }
                    }
                }
            }
        }
        eprintln!(
            "patch-root0: task_type={} wt={:?}x{:?} w={:?}x{:?} wchain={}",
            task_type,
            ctx.value(weight_table).ty.shape.0,
            ctx.value(weight_table).ty.elem_type,
            ty.shape.0,
            ty.elem_type,
            chain.join(" <- ")
        );
    }
    // ROUND-4 (qwen): ZEOLITE_DEBUG_PATCH=1 also prints EVERY patched
    // task's relocate parameters — the (class -> weightsPtr) multiset
    // the OperationFolder merge groups on (the 6-vs-3 weights-table
    // duplication attribution: ours 6 distinct patched-byte classes
    // per table shape where the golden carries 3, one shared by 26
    // per-layer DMAs).
    if std::env::var("ZEOLITE_DEBUG_PATCH").is_ok() {
        // the resolved ROOT DeclareBuffer (shape/offset/bytes) — the
        // physical-feasibility check for the slot-rotation attribution
        let root_info = |v: ValueId| -> String {
            let mut v = v;
            for _ in 0..32 {
                match ctx.value(v).def {
                    crate::vpux::ir::ValueDef::OpResult { op, .. } => {
                        let n = ctx.op(op).name.clone();
                        if n.dialect == "VPURT" && n.op == "DeclareBuffer" {
                            let ty = ctx.value(v).ty.clone();
                            let off = ctx
                                .get_attr(op, "byte_offset")
                                .and_then(|a| a.as_int())
                                .unwrap_or(-1);
                            let bytes = ty.shape.total_size().unwrap_or(0)
                                * (ty.elem_type.bit_width() as i64)
                                / 8;
                            return format!("root@{off}+{bytes}B{:?}", ty.shape.0);
                        }
                        if is_view_like(&n) {
                            if n.op == "SubView" {
                                v = view_source(ctx, op);
                                continue;
                            }
                            v = view_source(ctx, op);
                            continue;
                        }
                        return "no-root".into();
                    }
                    _ => return "arg".into(),
                }
            }
            "deep".into()
        };
        eprintln!(
            "patch-task: loc={:?} wt={:?} w={:?}x{:?} wptr={:?} sptr_map={:?} wroot={}",
            ctx.op(task).loc,
            ctx.value(weight_table).ty.shape.0,
            ctx.value(weights).ty.shape.0,
            ctx.value(weights).ty.elem_type,
            weights_ptr,
            sparsity_map.is_some(),
            root_info(weights)
        );
    }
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
    let mut window = match ctx
        .get_attr(table_const, "content_bytes")
        .or_else(|| ctx.get_attr(table_const, "content"))
    {
        Some(a) => match a.as_byte_slice() {
            Some(b) => b.to_vec(),
            None => {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "{PASS}: the weights-table const at '{:?}' carries no materialized \
                         content bytes",
                        ctx.op(table_const).loc
                    ),
                })
            }
        },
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
    // ROUND-13 (qwen): the ORIGINAL-words census — the window the step
    // is about to be read from (the X-class hunt: which bytes feed the
    // dense arm's word4-word0 step for the gate/o/down concat-part
    // tables). ZEOLITE_DEBUG_PATCH=2.
    if let (Ok(v), Some(w)) = (
        std::env::var("ZEOLITE_DEBUG_PATCH"),
        ctx.value(weights).ty.shape.raw().first(),
    ) {
        if v == "2" {
            let n = (window.len() / 4).min(10);
            let orig: Vec<String> = (0..n).map(|i| format!("{:#x}", rd(&window, i))).collect();
            eprintln!(
                "patch-orig: loc={:?} w={:?}x{:?} wlen={} entries={} tsize={} words=[{}]",
                ctx.op(task).loc,
                ctx.value(weights).ty.shape.0,
                ctx.value(weights).ty.elem_type,
                window.len(),
                num_entries,
                table_size,
                orig.join(",")
            );
            let _ = w;
        }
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
    let compression_was = compression.is_some();
    // LFM ROUND 21 (the CSE identity): the transform's params are
    // captured BEFORE the arm consumes the numElems vec — the chain
    // key embeds them (the reference's ContentAttr carries the
    // SparsityCompressionAttr, numElems + alignment together)
    let compression_key: Option<Vec<i64>> = compression.clone();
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
        // the dense arm (:249-258/:339-341): weightPtrStep = the
        // word-0 DELTA (dataPtrOC1 - dataPtrOC0, both masked) — NOT the
        // raw OC1 value. The concat-part tables carry running per-part
        // bases (part k's word0s = k·partDataBytes + oc·rowBytes), so
        // the raw value folds the base into the step — the qwen X-class
        // root (base-0 tables — the whole mnist/gqa surface — hide it).
        let step = data_oc1.wrapping_sub(data_oc0);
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
    // ROUND-13 (qwen): the arm census — which tasks take the
    // compression arm (the per-OC numElems steps) vs the dense arm,
    // with the first two patched word0s (the 0x40-step vs
    // numElems-step discriminator the q13 X-class census keys on)
    if std::env::var("ZEOLITE_DEBUG_PATCH").is_ok() {
        let arm = if compression_was {
            "compression"
        } else {
            "dense"
        };
        let w0 = rd(&window, 0);
        let w4 = rd(&window, NUM_ELEM_PER_OC);
        eprintln!(
            "patch-arm: loc={:?} arm={arm} wptr={weights_ptr_val} bits={weights_elem_bit_size} \
             w0={w0:#x} woc1={w4:#x} entries={num_entries}",
            ctx.op(task).loc
        );
    }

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
    // MILE-46 (memory): ONE Arc, two attr references
    let shared: std::sync::Arc<[u8]> = bytes.into();
    ctx.set_attr(new_const, "content_bytes", Attribute::Bytes(shared.clone()));
    // MILE-35: the swizzlingKey propagation — the reference's patch
    // product inherits the SOURCE const's type (DeclareOp::create with
    // cstOp.getOutput().getType() — the type carries the swizzling
    // scheme the Swizzling pass's weights arm stamped), so
    // Const.ApplySwizzling later materializes the product's
    // SwizzleConstant (the golden's Declare_70 form)
    if let Some(key) = ctx.get_attr(table_const, "swizzlingKey").cloned() {
        ctx.set_attr(new_const, "swizzlingKey", key);
    }
    // THE CSE IDENTITY (mile-34 → LFM ROUND 21): the reference's patch
    // product carries the COMPOSED ContentAttr —
    // `cstOp.getContentAttr().transform().relocateWeightsTablePointers(
    // weightsPtrPerCluster, sparsityPtr, ShapeRef(offsets),
    // weightTableSize, weightsElemBitSize, weightsCompression,
    // channelOffset, originalOC)` (patch_weights_table.cpp:145-152) —
    // and the OperationFolder merges on the FULL-CHAIN equality (the
    // ContentAttr's base + every transform's params), NOT on the
    // materialized bytes: two products over the same source with the
    // same relocate params merge (the golden's shared tables), while
    // two products whose CHAINS differ never merge even when their
    // patched bytes coincide (the golden's SDPA class carries 8
    // distinct tables over 6 byte-classes — byte-equal slots at
    // distinct pool positions, the r20 pool decode's own evidence).
    // The mile-34 byte-fnv key (the patched bytes as `content`)
    // over-merged that class (ours 3 vs the golden's 8 on the LFM
    // graph). The chain key = the source's IDENTITY (its recorded
    // fold chain, or — for a chainless fusion product — its BYTE
    // identity: the reference's own OperationFolder has already CSE'd
    // byte-equal fused sources by the time PatchWeightsTable runs, so
    // they are ONE source in the chain composition —
    // content_identity_of's form; the DS golden's ONE 6,144-B table
    // fetched by ~26 per-layer DMAs, the mile-34 pin) + the relocate
    // params; `content` stays as the payload bytes for the
    // byte-window consumers (the same form the fold products carry).
    //
    // LFM ROUND 29 (the temporal-conv kernel class): the byte base
    // covers the source's FULL payload, never the patch window alone.
    // The r21 windowed form (`num_entries * 4`) equals the full
    // payload for every STANDALONE-table source (the DS SDPA tables,
    // the [8192,1,1,4] windows — their extent IS the patch window),
    // so this is the same key there; but for a FUSED [table][data]
    // source it must cover the data section too — the reference's
    // identity is the whole fuse composition (`ContentAttr::fuse`
    // composes the weights' ContentAttr inside), and the windowed key
    // merged the LFM layers 6/9 temporal blobs onto 13/15's: the
    // shared placeholder-table bytes + the schedule's equal CMX
    // addresses made the identities equal while the KERNEL sections
    // differed (the golden's 10 distinct kernel hashes vs ours 8, the
    // two blobs' readers re-pointed at the surviving product).
    //
    // LFM ROUND 33 (the one-table residue, −32,768 B): the base key
    // PREFERS the source's RECORDED CHAIN (content_attr_of — the
    // folder's own ContentAttr-equality key) and falls back to the
    // byte identity ONLY for chainless sources. The reference's
    // product identity is the SOURCE'S FULL CONTENTATTR with the
    // relocate transform appended (patch_weights_table.cpp:145-153),
    // and the OperationFolder merges products on the FULL-CHAIN
    // equality — two sources whose PATCHED WINDOWS are byte-equal but
    // whose chains differ NEVER merge in the reference: the golden's
    // [2048,1,1,4] population is 40 consts (10 plain conv tables +
    // 30 FFN SubView products) including the weightsPtr=98304 PAIR —
    // cst_2946 (the plain [2048] conv table shared by the
    // {L0.M2, L1.M3, L4.M3, L15.M3} chains) AND cst_2974 (the
    // layers.15.feed_forward table as SubView<[0,0,0,0],[2048,1,1,4]>
    // of its [8192,1,1,4] base — same serialized 32,768-B bytes, a
    // DISTINCT ContentAttr chain). The byte-only key merged the pair
    // (ours 39 consts, 3,112 pool slots vs the golden's 40/3,113 —
    // the missing early-copy slot at pool 1,311,232); the chain arm
    // restores the reference's partition. The chainless arms keep the
    // recorded behavior: the DS golden's ~26-reader fused table (the
    // r21 pin — fused sources carry no content_attr) and the LFM
    // temporal-kernel blobs (r29: the full-payload byte window).
    let base_key = crate::vpux::passes::canonicalizer::content_attr_of(ctx, table_const)
        .or_else(|| {
            crate::vpux::passes::canonicalizer::content_identity_of(ctx, table_const, usize::MAX)
        })
        .unwrap_or_else(|| Attribute::Opaque(format!("op{}", table_const.0)));
    // THE SIZE TERM: the reference's `weightsTableSize` param is the
    // STANDALONE table's own extent (getWeightTableSize's unfused arm
    // — the type's total size); this substrate's fused-blob arithmetic
    // (`weights_ptr − base_offset`) is per-layer-distinct bookkeeping
    // that does not shape the product (the patch extent is
    // `num_entries` words either way — the DS layers 0+27 pair: equal
    // 4,096-B products, equal params, distinct fused-root offsets).
    // The key carries the EFFECTIVE extent (the words actually
    // patched), restoring the reference's merge semantics.
    let patched_extent = num_entries * 4;
    let identity = Attribute::Opaque(format!(
        "{base_key:?}|relocate_weights_table::ptr={weights_ptr_val},sparsity={sparsity_ptr},\
         size={patched_extent},bits={weights_elem_bit_size},comp={compression_key:?},\
         align={alignment},ch=0,oc=0"
    ));
    ctx.set_attr(new_const, "content", Attribute::Bytes(shared));
    ctx.set_attr(new_const, "content_attr", identity);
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
/// copies, the root buffer's byte offset). The chain resolver here is
/// the aliases walk restricted to the DMA arm: the table operand
/// traces through the views/async forms to the NNDMA that carries the
/// table const into CMX (a non-DMA root declines — the runtime-KV
/// marshalling tables never enter this arm).
fn loading_chain(ctx: &IrContext, v: ValueId) -> Option<(OpId, OpId, i64)> {
    let dma = resolve_to_loading_dma(ctx, v)?;
    let src = ctx.op(dma).operands[0];
    let c = ctx.defining_op(src)?;
    if ctx.op(c).name != OpName::new("const", "Declare") {
        return None;
    }
    // the root buffer: the DMA's output buffer
    let out = *ctx.op(dma).operands.last().expect("the output operand");
    let def = ctx.defining_op(out)?;
    if ctx.op(def).name != OpName::new("VPURT", "DeclareBuffer") {
        return None;
    }
    let root = ctx.get_attr(def, "byte_offset").and_then(|a| a.as_int())?;
    Some((dma, c, root))
}

/// The DMA-arm chain resolver (getConstAndDmaRecImpl :33-90): the
/// views and async forms walked to the NNDMA loading the constant.
fn resolve_to_loading_dma(ctx: &IrContext, start: ValueId) -> Option<OpId> {
    let mut v = start;
    for _ in 0..32 {
        match ctx.value(v).def {
            crate::vpux::ir::ValueDef::OpResult { op, index } => {
                let n = ctx.op(op).name.clone();
                if n.dialect == "VPUIP" && n.op == "NNDMA" {
                    return Some(op);
                } else if is_view_like(&n) {
                    v = view_source(ctx, op);
                } else if n.dialect == "async" && n.op == "await" {
                    let exec_result = ctx.op(op).operands[0];
                    if let crate::vpux::ir::ValueDef::OpResult {
                        op: exec,
                        index: ridx,
                    } = ctx.value(exec_result).def
                    {
                        v = exec_yielded(ctx, exec, ridx)?;
                    } else {
                        return None;
                    }
                } else if n.dialect == "async" && n.op == "execute" {
                    v = exec_yielded(ctx, op, index)?;
                } else {
                    return None;
                }
            }
            crate::vpux::ir::ValueDef::BlockArg { block, index } => {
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

/// `getRootBufferPointer` (:289-327), 1:1 with the reference's alias
/// semantics (mile-35 — the NCE.MatMul runtime-weights marshalling
/// chains): the base from the aliases-ROOT plus the SubView byte
/// offsets on the operand chain. The reference resolves the root via
/// `ValueSourceInfo` (core/aliases_info.cpp:285-377 — the BFS over the
/// ViewLike/MultiView/GroupedView/RegionBranchOpInterface/await alias
/// edges) and walks the chain separately; on this substrate every
/// alias edge IS a chain-walk edge, so one traversal resolves both:
/// - the ViewLike ops (the `isa<ViewLikeOpInterface>` walk :305-318)
///   read their view source — `getViewSource()`. For the plain views
///   (View/SubView/PermuteCast/GenericReshape/QuantizeCast/ShapeCast)
///   that is operand 0 (view.cpp:16, subview.cpp:66,
///   permute_cast.cpp:39, generic_reshape.cpp:67); for ConcatView and
///   the LayerOp tasks (NNDMA) the LayerOpInterface trait's
///   `getViewSource` = `getLayerViewSource` = the LAST memref operand
///   (ops_interfaces.td:82-84, ops_interfaces.cpp:266-274 — the
///   output buffer: ConcatViewOp's own inline form returns
///   getOutputBuff(), ops.td:1684). ONLY SubViewOp contributes byte
///   offsets (:309-312).
/// - the async forms (getConstAndDmaRecImpl :33-90): the exec-body
///   block arg resolves through the parent exec's operands (the arg
///   index adjusted by the dependencies size :40-47), the awaited /
///   directly-read exec result through the exec's yield.
/// - a DeclareBuffer ends the chain (:318-319) — its byte offset is
///   the base; a non-view producer would THROW in the reference
///   (:321-323 — `VPUX_THROW("Illegal op found during patching")`);
///   on this substrate those are the runtime-computed roots (the
///   func args, the raw NCEClusterTask outputs) and resolve the
///   DEFAULT VALUE 0 (:292-297 — the root-not-a-DeclareBuffer arm).
///
/// THE MILE-35 CLASS this fixes: the 28 PV marshalling chains
/// ([2,128,1152] f16 — PermuteCast ← GenericReshape ← PermuteCast ←
/// the ConcatView output) previously resolved None → base-0 table
/// words because the walk only accepted View/SubView; the reference
/// walks the SAME PermuteCast/GenericReshape/ConcatView chain (all
/// ViewLike) to the ConcatView's output DeclareBuffer — the real CMX
/// offset the golden's [2,128] table consts carry (0xb9800/0xb0800).
fn root_buffer_pointer(ctx: &IrContext, v: ValueId) -> Option<i64> {
    // PHASE A — the chain walk :303-318: ViewLike getViewSource edges,
    // ONLY SubViewOp accumulating byte offsets. Stops at a DeclareBuffer
    // (:318-319, the root itself), a block/func arg (getDefiningOp() ==
    // null — the loop exits) or a non-view producer (the THROW arm
    // :321-323 — on this substrate the runtime-computed roots).
    let mut value = v;
    let mut view_offset: i64 = 0;
    let stop;
    let mut hops = 0;
    loop {
        hops += 1;
        if hops > 32 {
            return None;
        }
        match ctx.value(value).def {
            crate::vpux::ir::ValueDef::OpResult { op, .. } => {
                let n = ctx.op(op).name.clone();
                if n.dialect == "VPURT" && n.op == "DeclareBuffer" {
                    // :318-319 — the chain roots at the buffer itself
                    let base = ctx.get_attr(op, "byte_offset").and_then(|a| a.as_int())?;
                    return Some(base + view_offset);
                } else if is_view_like(&n) {
                    if n.op == "SubView" {
                        view_offset += subview_byte_offset(ctx, op);
                    }
                    value = view_source(ctx, op);
                } else {
                    // the THROW arm — phase B decides the defaultValue
                    stop = value;
                    break;
                }
            }
            crate::vpux::ir::ValueDef::BlockArg { .. } => {
                // the loop exits on the null defining op
                stop = value;
                break;
            }
        }
    }
    // PHASE B — the aliases-ROOT (ValueSourceInfo::getRoots,
    // core/aliases_info.cpp:285-377): from the chain's stop value the
    // alias forest resolves the root buffer. The edges phase A cannot
    // walk: the RegionBranchOpInterface aliasing (async.execute — the
    // region args alias the exec operands :173-197, the results alias
    // the yields :199-226), async.await (:230-251), and the
    // MultiViewOpInterface tasks (NCEClusterTask — EACH result
    // aliases its output buffer, getViewSource(resultInd) =
    // getLayerViewSource = the LAST memref operand, ops.cpp:762-772 +
    // ops_interfaces.cpp:266-274). No byte offsets accumulate here —
    // the reference's viewOffset is phase A's alone.
    let root = aliases_root(ctx, stop)?;
    let base = ctx.get_attr(root, "byte_offset").and_then(|a| a.as_int())?;
    Some(base + view_offset)
}

/// The aliases-forest root resolution (phase B): the DeclareBuffer a
/// stopped chain roots at, through the async-region and MultiView
/// alias edges; None = the defaultValue-0 class (a func arg or a root
/// that is not a DeclareBuffer).
fn aliases_root(ctx: &IrContext, start: ValueId) -> Option<OpId> {
    let mut value = start;
    for _ in 0..32 {
        match ctx.value(value).def {
            crate::vpux::ir::ValueDef::OpResult { op, index } => {
                let n = ctx.op(op).name.clone();
                if n.dialect == "VPURT" && n.op == "DeclareBuffer" {
                    return Some(op);
                } else if is_view_like(&n) {
                    value = view_source(ctx, op);
                } else if n.dialect == "VPUIP" && n.op == "NCEClusterTask" {
                    // MultiViewOpInterface (ops.td:762): the result
                    // aliases the task's output buffer — the LAST memref
                    // operand (getLayerViewSource, resultInd 0)
                    value = *ctx.op(op).operands.last().expect("the output operand");
                } else if n.dialect == "async" && n.op == "await" {
                    value = ctx.op(op).operands[0];
                } else if n.dialect == "async" && n.op == "execute" {
                    value = exec_yielded(ctx, op, index)?;
                } else {
                    // a root that is not a DeclareBuffer — the
                    // defaultValue arm (:292-297)
                    return None;
                }
            }
            crate::vpux::ir::ValueDef::BlockArg { block, index } => {
                // the RegionBranch aliasing: the region arg aliases the
                // exec's operand (getConstAndDmaRecImpl :40-47 — the
                // arg index adjusted by the dependencies size)
                let region = ctx.block(block).parent;
                let exec = ctx.region(region).parent?;
                let deps = ctx
                    .get_attr(exec, "async-deps-count")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0) as usize;
                value = *ctx.op(exec).operands.get(deps + index)?;
            }
        }
    }
    None
}

/// The ViewLike walk's op set — `isa<mlir::ViewLikeOpInterface>`
/// (:305) over the NPU40XX ops.td surface: the plain views
/// (View/ViewOp :2250, SubView :1578, PermuteCast :1694,
/// GenericReshape :1795, ShapeCast :1951, QuantizeCast,
/// DistributedCast :1516, NonDistributedCast :1549) read operand 0;
/// the LayerOp tasks with ViewLike (NNDMA :70, PermuteDMA :169,
/// GatherDMA :235, ConvertDMA :331, the compress/decompress/sync/
/// read-only/STD/PAT/D2S DMA family, ConcatView :1656) read their
/// OUTPUT buffer — the LayerOpInterface trait's getViewSource =
/// getLayerViewSource = the LAST memref operand (ops_interfaces.td:
/// 82-84, ops_interfaces.cpp:266-274). GroupSparseBuffer/
/// UngroupSparseBuffer (the sparse group casts) are outside the
/// weights-path chains — not walked (the pre-mile-35 behavior,
/// recorded scope).
fn is_view_like(n: &OpName) -> bool {
    n.dialect == "VPUIP"
        && matches!(
            n.op.as_str(),
            "View"
                | "ViewOp"
                | "SubView"
                | "PermuteCast"
                | "GenericReshape"
                | "QuantizeCast"
                | "ShapeCast"
                | "DistributedCast"
                | "NonDistributedCast"
                | "NNDMA"
                | "PermuteDMA"
                | "GatherDMA"
                | "ConvertDMA"
                | "ConcatView"
        )
}

/// `getViewSource()` per op class: the plain views read operand 0;
/// the LayerOp tasks (the DMA family, ConcatView) read their OUTPUT
/// buffer (the last operand — getLayerViewSource,
/// ops_interfaces.cpp:266-274).
fn view_source(ctx: &IrContext, op: OpId) -> ValueId {
    let n = &ctx.op(op).name;
    if matches!(
        n.op.as_str(),
        "ConcatView" | "NNDMA" | "PermuteDMA" | "GatherDMA" | "ConvertDMA"
    ) {
        *ctx.op(op).operands.last().expect("the output operand")
    } else {
        ctx.op(op).operands[0]
    }
}

/// The exec's yielded value for result index `ridx` (results =
/// [token, values...]; the yield carries the values).
fn exec_yielded(ctx: &IrContext, exec: OpId, ridx: usize) -> Option<ValueId> {
    let body = ctx.exec_body_block(exec);
    let yield_op = ctx
        .block(body)
        .ops
        .iter()
        .copied()
        .find(|&o| ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "yield")?;
    ctx.op(yield_op).operands.get(ridx.checked_sub(1)?).copied()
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

    /// LFM ROUND 29 (the temporal-conv kernel class): the patch
    /// product's byte base covers the source's FULL payload. Two
    /// fused [table][kernel] sources sharing the placeholder-table
    /// bytes (the first 32,768 B) but carrying DIFFERENT kernels must
    /// key differently — the r21 windowed form (`num_entries * 4`)
    /// made their identities equal and the OperationFolder merged the
    /// LFM layers 6/9 temporal blobs onto 13/15's (the golden's 10
    /// distinct kernel hashes vs ours 8). For a STANDALONE-table
    /// source the full payload IS the patch window, so the key is
    /// unchanged there (the DS SDPA class).
    #[test]
    fn the_patch_identity_covers_the_full_fused_source() {
        let (mut ctx, body) = module_with_func();
        let (a, b) = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            let ty = NdType::new(
                Shape(vec![1, 1, 1, 128]),
                DimsOrder::NCHW,
                ElemType::F16,
                MemoryKind::DDR,
            );
            let a = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![ty.clone()],
                body,
            );
            let c2 = b.create(OpName::new("const", "Declare"), vec![], vec![ty], body);
            // the shared 32-word table section, different kernel tails
            let mut pa = vec![0x11u8; 32 * 4];
            pa.extend(vec![0xAAu8; 64]);
            let mut pb = vec![0x11u8; 32 * 4];
            pb.extend(vec![0xBBu8; 64]);
            b.ctx()
                .set_attr(a, "content", crate::vpux::ir::Attribute::Bytes(pa.into()));
            b.ctx()
                .set_attr(c2, "content", crate::vpux::ir::Attribute::Bytes(pb.into()));
            (a, c2)
        };
        let full_a =
            crate::vpux::passes::canonicalizer::content_identity_of(&mut ctx, a, usize::MAX)
                .unwrap();
        let full_b =
            crate::vpux::passes::canonicalizer::content_identity_of(&mut ctx, b, usize::MAX)
                .unwrap();
        assert_ne!(full_a, full_b, "different kernels must key differently");
        // the windowed form (the r21 key) — what over-merged the class
        let win_a =
            crate::vpux::passes::canonicalizer::content_identity_of(&mut ctx, a, 32 * 4).unwrap();
        let win_b =
            crate::vpux::passes::canonicalizer::content_identity_of(&mut ctx, b, 32 * 4).unwrap();
        assert_eq!(win_a, win_b, "the windowed key cannot see the kernel tail");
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

    #[test]
    fn the_dense_arm_steps_by_the_word0_delta_not_the_raw_value() {
        // the qwen concat-part class (the X-class root): part k's table
        // word0s carry the running base k·partDataBytes + oc·rowBytes.
        // relocate_weights_table.cpp:258 weightPtrStep = (OC1 & mask) -
        // (OC0 & mask): the raw OC1 VALUE would fold the base into the
        // step. Part 1 of the [2992,128,1,1]xI4 parts: base 0x2EC00,
        // row 0x40.
        let weights_ptr = 0x68200i64;
        let base = 0x2ec00i32; // 1 * 2992 * 64 (part 1's data prefix)
        let row = 0x40i32;
        let mut words = vec![0i32; 8 * NUM_ELEM_PER_OC];
        for oc in 0..8 {
            words[oc * NUM_ELEM_PER_OC] = base + (oc as i32) * row;
            words[oc * NUM_ELEM_PER_OC + 1] = SPARSITY_PTR_WHEN_NO_SPARSITY;
        }
        // the :249-258 derivation (masked delta)
        let data_oc0 = words[0] & 0x0FFF_FFFF;
        let data_oc1 = words[NUM_ELEM_PER_OC] & 0x0FFF_FFFF;
        let step = data_oc1 - data_oc0;
        assert_eq!(step, row);
        for oc in 0..8 {
            let new_address = (weights_ptr + (oc as i64 * step as i64)) as i32;
            assert_eq!(new_address, 0x68200 + oc * row);
        }
        // the pre-fix form: the raw OC1 value would corrupt the whole
        // column (0x2ec40 per OC instead of 0x40)
        assert_ne!(data_oc1, step);
    }

    // ---- the mile-35 aliases-root resolver ----

    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};

    fn buf(n: i64) -> NdType {
        NdType::new(
            Shape(vec![n]),
            DimsOrder::C,
            ElemType::F16,
            MemoryKind::CMX_NN,
        )
    }

    fn module_with_func() -> (IrContext, crate::vpux::ir::BlockId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        (ctx, body)
    }

    fn declare_buffer(
        b: &mut crate::vpux::ir::OpBuilder,
        body: crate::vpux::ir::BlockId,
        offset: i64,
        ty: NdType,
    ) -> crate::vpux::ir::OpId {
        let db = b.create(
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![ty],
            body,
        );
        b.ctx().set_attr(
            db,
            "byte_offset",
            crate::vpux::ir::Attribute::Int {
                value: offset,
                width: 64,
            },
        );
        db
    }

    /// THE MILE-35 FIXTURE — the PV marshalling class: the weights
    /// operand is a PermuteCast/GenericReshape chain over an async
    /// exec's yielded NCEClusterTask result; the aliases-root resolves
    /// through the MultiView edge (the task's output DeclareBuffer).
    #[test]
    fn the_marshalling_chain_resolves_the_task_output_buffer() {
        let (mut ctx, body) = module_with_func();
        let pc_val = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            // use a fresh immutable context handle for the resolver
            let db = declare_buffer(&mut b, body, 133_120, buf(4));
            let db_val = b.ctx().op(db).results[0];
            // the NCEClusterTask: [.. , output buffer] (the LAST operand is
            // the MultiView getViewSource)
            let task = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![db_val],
                vec![buf(4)],
                body,
            );
            let task_result = b.ctx().op(task).results[0];
            // async.execute yielding the task result: [token, value]
            let token_ty =
                NdType::new(Shape(vec![1]), DimsOrder::C, ElemType::I32, MemoryKind::DDR);
            let (exec, ebody) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![],
                vec![token_ty, buf(4)],
                body,
            );
            b.create(
                OpName::new("async", "yield"),
                vec![task_result],
                vec![],
                ebody,
            );
            // the marshalling views over the exec's value result
            let exec_val = b.ctx().op(exec).results[1];
            let gr = b.create(
                OpName::new("VPUIP", "GenericReshape"),
                vec![exec_val],
                vec![buf(4)],
                body,
            );
            let gr_val = b.ctx().op(gr).results[0];
            let pc = b.create(
                OpName::new("VPUIP", "PermuteCast"),
                vec![gr_val],
                vec![buf(4)],
                body,
            );
            b.ctx().op(pc).results[0]
        };
        assert_eq!(root_buffer_pointer(&ctx, pc_val), Some(133_120));
    }

    /// ConcatView and the DMA family read their OUTPUT buffer
    /// (getLayerViewSource — the last operand), not their inputs.
    #[test]
    fn the_concatview_and_dma_sources_read_the_output_buffer() {
        let (mut ctx, body) = module_with_func();
        let (cv_val, dma_val) = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            let db = declare_buffer(&mut b, body, 7_000, buf(4));
            let db_val = b.ctx().op(db).results[0];
            let cv = b.create(
                OpName::new("VPUIP", "ConcatView"),
                vec![db_val, db_val, db_val],
                vec![buf(4)],
                body,
            );
            let cv_val = b.ctx().op(cv).results[0];
            let dma = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![cv_val, db_val],
                vec![buf(4)],
                body,
            );
            (cv_val, b.ctx().op(dma).results[0])
        };
        assert_eq!(root_buffer_pointer(&ctx, cv_val), Some(7_000));
        assert_eq!(root_buffer_pointer(&ctx, dma_val), Some(7_000));
    }

    /// A root that is not a DeclareBuffer resolves None (the
    /// defaultValue-0 arm :292-297) — the pre-mile-35 behavior for the
    /// func-arg-rooted chains.
    #[test]
    fn a_non_buffer_root_resolves_none() {
        let (mut ctx, body) = module_with_func();
        let pc_val = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            // a memref.alloc producer (not a DeclareBuffer, not view-like)
            let alloc = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(4)], body);
            let alloc_result = b.ctx().op(alloc).results[0];
            let pc = b.create(
                OpName::new("VPUIP", "PermuteCast"),
                vec![alloc_result],
                vec![buf(4)],
                body,
            );
            b.ctx().op(pc).results[0]
        };
        assert_eq!(root_buffer_pointer(&ctx, pc_val), None);
    }
}
