//! AddPlaceholderFetchDMAsPWLM — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/add_placeholder_fetch_dmas_pwlm.cpp,
//! 481 l).
//!
//! THE WAVE-12 NAMED RESIDUAL: the golden blobs' DMA list heads carry
//! 2 placeholder FetchDMAs per compute execution group — the compute
//! task-section descriptor-group fetches (rope: widths 40/96 = the
//! task.shave.range + invocation lists; m4: 352/224 = the DPU
//! invariant/variant lists), src rela'd to the task sections, dst =
//! the CMX task locations, no barrier masks. Their presence ALSO
//! flips the SyncDMA's ord bit (3rd on the queue → out-of-order).
//!
//! What this pass translates (the corpus path — every arm cited):
//! - `safeRunOnFunc` :381-478 — the queue scan, the
//!   ExecutionGroupAnalysis groups, the per-queue planning, the
//!   insertion, the finalize (orderExecutionTasksAndBarriers +
//!   postProcessBarrierOps are no-ops on the inserted form: the fetch
//!   tasks carry no barrier operands, so the barrier graph is
//!   untouched — the corpus arm of finalizeBarrierInfo :101-108).
//! - `planFetchDMAAndBarriersInsertionPerQueue` :136-243 (DPU) and
//!   `planFetchDMAAndBarriersInsertionPerQueueWithCommonSHVList`
//!   :245-378 (SHV) — the FIRST-2-GROUPS arm :139-149 / :247-257:
//!   `for groupIdx in 0..min(2, groups)`: one placeholder FetchDMA per
//!   (queue, group), inserted BEFORE the first task on the DDR DMA
//!   queue (firstTaskOp :369-377 — "Ensure fetch DMAs for first 2
//!   groups are always first in the list", realizePlannedInsertions
//!   :169-173), with NO wait/update barriers (consumes/producesIn stay
//!   empty — the golden's fetch descriptors carry no barrier masks).
//!   The ≥3-groups barrier-wiring arms (the grand-parent/parent
//!   dependency construction :151-243 / :259-378) are LOUD gaps: the
//!   corpus networks pack every queue into ONE execution group (the
//!   budget is 32 SW kernels / 32 invariants per group,
//!   execution_group_analysis.cpp :52-95 — rope 1, zdec2 21, gqa 6).
//! - `createFetchDma` :66-70 → `VPURT::createFetchDMA`
//!   (wlm_legalization_utils.cpp:198-211): a VPURT.Task wrapping
//!   VPUIP.FetchDMA(dummy DDR in, dummy CMX_NN out, port 0,
//!   isOutOfOrder=false, the FetchDMAAttr), len 0 — "a DMA which
//!   copies 0 len data from DDR to CMX" (the placeholder form the
//!   later WLM machinery replaces; the FINAL fetch descriptors with
//!   the real widths/addresses are composed at serialization —
//!   ConvertFetchDmasToFetchTaskOps + UnrollFetchTaskOps, see
//!   elf_out/task_sections.rs).
//! - `realizePlannedInsertions` :113-167 — the dummy buffer pair
//!   (VPUIP::createDummyBuffer, in = DDR, out = CMX_NN :115-116) and
//!   the task creation at the queue head.
//!
//! The FetchDMAAttr corpus form (getFetchDMAAttr,
//! wlm_legalization_utils.cpp:227-258): FetchType::DescriptorGroup,
//! executor = the target queue's kind (DPU → DPUInvariant, SHAVE_ACT
//! → ActKernelRange — convertTargetToTaskType,
//! convert_fetch_dmas_to_fetch_task_ops.cpp:82-99), execGroupIdx =
//! the group index. Carried as the substrate attrs `fetch_executor` +
//! `exec_group_idx`.
//!
//! THE SERIALIZATION CONTRACT (the emitter side, cited here as the
//! pass's downstream): ConvertFetchDmasToFetchTaskOps groups the
//! placeholders per (tile, list, group, taskType) and creates one
//! VPURegMapped::FetchTaskOp per group carrying the group's primary +
//! secondary list start/end indexes (convert_fetch_dmas_to_fetch_task_
//! ops.cpp:113-151); UnrollFetchTaskOps rewrites each FetchTaskOp into
//! TWO NNDMAs — the primary list fetch and the secondary list fetch —
//! with `is_out_of_order` hardcoded TRUE (unroll_fetch_task_ops.cpp:
//! 105-137: `true, true, false, // is_out_of_order and is_critical`)
//! and the byte width = entryCount × binaryTaskSize (the
//! memref<count, size> views :64-78). That is why the golden's fetch
//! descriptors are out-of-order even at the queue head — the wave-12
//! "the fetch-task composer differs from dma_composer" note, now
//! owned.

use crate::vpux::core::barrier_info::{get_task_op_queues, BarrierInfo};
use crate::vpux::core::execution_group_analysis::ExecutionGroupAnalysis;
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.AddPlaceholderFetchDMAsPWLM";

pub struct AddPlaceholderFetchDMAsPWLMPass;

impl Pass for AddPlaceholderFetchDMAsPWLMPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/add_placeholder_fetch_dmas_pwlm.cpp (481 l) — the compute task-section descriptor-group fetches (the wave-12 named residual)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let func_block = module.region(module.op(func).regions[0]).blocks[0];
            let has_tasks =
                module.block(func_block).ops.iter().any(|&o| {
                    module.op(o).name.dialect == "VPURT" && module.op(o).name.op == "Task"
                });
            if !has_tasks {
                continue;
            }
            run_on_func(module, func, func_block)?;
        }
        Ok(())
    }
}

fn run_on_func(
    module: &mut IrContext,
    func: OpId,
    func_block: crate::vpux::ir::BlockId,
) -> Result<(), PassError> {
    // :384-396 — the analyses (BarrierInfo for the queues,
    // ExecutionGroupAnalysis for the groups)
    let mut barrier_info = BarrierInfo::new(module, func);
    barrier_info.build_task_queue_type_map(module);
    let queues = get_task_op_queues(module, func_block, 1, None);
    let groups = ExecutionGroupAnalysis::new_ir(module, func, &mut barrier_info);

    // :369-377 — firstTaskOp: the first task on the DMA_NN DDR queue,
    // or the first task op ("If we don't have any DMAs on supported
    // port and channel we can just place FetchDMA before first
    // TaskOp")
    let dma_p0_ddr = crate::vpux::core::barrier_info::TaskQueueType {
        exec_kind: crate::vpux::core::execution_group_analysis::ExecutorKind::DMA_NN,
        id: crate::vpux::core::barrier_info::get_dma_queue_id_encoding(
            0,
            crate::vpux::core::barrier_info::DmaChannelType::DDR,
        ),
    };
    let first_task = match queues.get(&dma_p0_ddr) {
        Some(v) if !v.is_empty() => barrier_info.get_task_op_at_index(module, v[0] as usize),
        _ => *module
            .block(func_block)
            .ops
            .iter()
            .find(|&&o| module.op(o).name.dialect == "VPURT" && module.op(o).name.op == "Task")
            .ok_or_else(|| PassError {
                pass: PASS,
                message: "Can not find TaskOp (add_placeholder_fetch_dmas_pwlm.cpp:371)".into(),
            })?,
    };

    // :398-404 — the DPU then SHV group lists; :139-149/:247-257 — the
    // FIRST-2-GROUPS arm over each queue
    let mut planned: Vec<(&'static str, usize)> = Vec::new(); // (executor, group idx)
    for (executor, map) in [
        ("DPU", groups.get_dpu_execution_groups()),
        ("SHAVE_ACT", groups.get_act_shv_execution_groups()),
    ] {
        for (_queue, queue_groups) in map.iter() {
            if queue_groups.len() > 2 {
                // the ≥3-groups barrier-wiring arms
                // (:151-243 DPU / :259-378 SHV) — LOUD gaps
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "{PASS}: a queue with {} execution groups needs the \
                         grand-parent/parent barrier-wiring arm (:151-243/:259-378) — \
                         an untranslated gap (the corpus queues pack into ONE group)",
                        queue_groups.len()
                    ),
                });
            }
            for group_idx in 0..queue_groups.len() {
                planned.push((executor, group_idx));
            }
        }
    }
    if planned.is_empty() {
        // :411-414 — "No FetchDMAs to insert"
        return Ok(());
    }

    // realizePlannedInsertions :113-167 — the dummy buffer pair
    // (createDummyBuffer: in = DDR, out = CMX_NN) at the func top
    let dummy_ty = crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(vec![0, 0, 0, 0]),
        crate::vpux::ir::types::DimsOrder::from_num_dims(4),
        crate::vpux::ir::types::ElemType::I32,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    let mut dummy = |module: &mut IrContext, section: &str| {
        let op = create_op_at(
            module,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![dummy_ty.clone()],
            None,
            InsertPos::BlockStart(func_block),
        );
        module.set_attr(op, "section", Attribute::Str(section.to_string()));
        module.set_attr(
            op,
            "byte_offset",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        module.op(op).results[0]
    };
    let in_val = dummy(module, "DDR");
    // the out dummy is CMX_NN (realizePlannedInsertions :116-117) —
    // the type's mem kind carries it
    let mut out_ty = dummy_ty.clone();
    out_ty.mem_kind = crate::vpux::ir::types::MemoryKind::CMX_NN;
    let out_buffer = create_op_at(
        module,
        OpName::new("VPURT", "DeclareBuffer"),
        vec![],
        vec![out_ty],
        None,
        InsertPos::BlockStart(func_block),
    );
    module.set_attr(out_buffer, "section", Attribute::Str("CMX_NN".to_string()));
    module.set_attr(
        out_buffer,
        "byte_offset",
        Attribute::Int {
            value: 0,
            width: 64,
        },
    );
    let out_val = module.op(out_buffer).results[0];

    // :169-173 — "Ensure fetch DMAs for first 2 groups are always
    // first in the list": setInsertionPoint(insertionPointOp) — BEFORE
    // the first task. Created in order, each lands before `first_task`
    // (the earlier insertion stays ahead: insert before the anchor in
    // planning order).
    for (i, &(executor, group_idx)) in planned.iter().enumerate() {
        let (task, _body) = create_fetch_dma_task(module, in_val, out_val);
        module.set_attr(task, "fetch_executor", Attribute::Str(executor.to_string()));
        module.set_attr(
            task,
            "exec_group_idx",
            Attribute::Int {
                value: group_idx as i64,
                width: 64,
            },
        );
        module.op_mut(task).loc = Some(format!("placeholder_fetch_dma_{i}"));
        // before the first task; planned order preserved (each new
        // fetch lands after the previously-inserted fetches, before
        // the real queue head — move_task_before(anchor=first_task))
        move_before(module, task, first_task);
    }
    Ok(())
}

/// VPURT::createFetchDMA (wlm_legalization_utils.cpp:198-211): the
/// task wrapper around VPUIP.FetchDMA(input, output_buff, port=0,
/// isOutOfOrder=false, fetch_dma attr) with NO wait/update barriers.
fn create_fetch_dma_task(
    module: &mut IrContext,
    input: ValueId,
    output: ValueId,
) -> (OpId, crate::vpux::ir::BlockId) {
    let ty = module.value(output).ty.clone();
    let anchor_block = module.module_block();
    let (task, body) = crate::vpux::ir::OpBuilder::new(module).create_with_body(
        OpName::new("VPURT", "Task"),
        vec![],
        vec![],
        anchor_block,
    );
    let fetch = crate::vpux::ir::OpBuilder::new(module).create(
        OpName::new("VPUIP", "FetchDMA"),
        vec![input, output],
        vec![ty],
        body,
    );
    module.set_attr(
        fetch,
        "port",
        Attribute::Int {
            value: 0,
            width: 32,
        },
    );
    module.set_attr(task, "operandSegmentSizes", Attribute::IntArray(vec![0, 0]));
    (task, body)
}

/// setInsertionPoint(anchor) — land the task right before the anchor
/// (the pass's "always first in the list" guarantee; consecutive
/// insertions preserve their planning order ahead of the anchor).
fn move_before(module: &mut IrContext, task: OpId, anchor: OpId) {
    let block = module.op(anchor).block.expect("anchor in block");
    if let Some(cur) = module.op(task).block {
        module.blocks[cur.0 as usize].ops.retain(|&o| o != task);
    }
    module.append_to_block(task, block);
    let ops = &mut module.blocks[block.0 as usize].ops;
    let appended = ops.len() - 1;
    let p = ops.iter().position(|&o| o == anchor).unwrap();
    let o = ops.remove(appended);
    ops.insert(p, o);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fetch_task_lands_before_the_queue_head() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        // one DMA task as the queue head
        let ddr = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(vec![4]),
            crate::vpux::ir::types::DimsOrder::C,
            crate::vpux::ir::types::ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        );
        let (task, tbody) = crate::vpux::ir::OpBuilder::new(&mut ctx).create_with_body(
            OpName::new("VPURT", "Task"),
            vec![],
            vec![],
            body,
        );
        let arg = ctx.add_block_arg(body, ddr.clone());
        crate::vpux::ir::OpBuilder::new(&mut ctx).create(
            OpName::new("VPUIP", "NNDMA"),
            vec![arg, arg],
            vec![ddr],
            tbody,
        );
        ctx.set_attr(task, "operandSegmentSizes", Attribute::IntArray(vec![0, 0]));
        // move the task after creation (create_with_body anchors at
        // the given block already)
        let (fetch, fbody) = create_fetch_dma_task(&mut ctx, arg, arg);
        let _ = fbody;
        move_before(&mut ctx, fetch, task);
        let ops = ctx.block(body).ops.clone();
        let fp = ops.iter().position(|&o| o == fetch).unwrap();
        let tp = ops.iter().position(|&o| o == task).unwrap();
        assert!(fp < tp, "the fetch placeholder must precede the queue head");
        // the inner op is the FetchDMA form
        let inner = ctx.block(fbody).ops[0];
        assert_eq!(ctx.op(inner).name.op, "FetchDMA");
    }
}
