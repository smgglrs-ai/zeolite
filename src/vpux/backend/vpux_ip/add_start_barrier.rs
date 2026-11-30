//! AddStartBarrier — translated 1:1 (corpus-scoped) from
//! npu_compiler `src/vpux_compiler/src/dialect/VPUIP/transforms/passes/
//! add_start_barrier.cpp` (287 l).
//!
//! The start barrier is the earliest barrier-programming point: it
//! must be produced by a DMA on P0/DDR (so the runtime can insert
//! service DMAs before it), consumed only by DMA tasks, and depend on
//! no DPU/SHV task. Two arms: REUSE an existing qualifying barrier, or
//! SYNTHESIZE one plus the SyncDMAs that produce/consume it.
//!
//! WIRING DECISION (RESOLVED by the golden-byte evidence, wave 11):
//! the pass IS wired at its pinned tail position (:273, before
//! WlmSplitGraphToPages) and takes the SYNTHESIZE arm on the m4/rope
//! form — the golden blobs PROVE it. The evidence (the golden's
//! task.dma descriptor lists + the shave invocation barrier masks,
//! decoded through the 1:1 reader):
//!
//! - zattn-rope task.dma.0.0[2] is a WIDTH-0 DMA whose prod mask is
//!   real id 3 — a no-transfer SyncDMA producing the start barrier,
//!   exactly `createSyncDMA(..., "start_barrier_sync_dma")` (:265-278);
//! - task.dma.0.0[3] (the first input copy) carries cons mask real 3 —
//!   `firstDma.getWaitBarriersMutable().append(startBarrier)` (:278-279);
//! - the SHAVE invocation waits real 2 (the input-region barrier), NOT
//!   the start barrier — the compute task does not descriptor-wait the
//!   start barrier; it is ENQUEUED there later
//!   (FindWlmEnqueueBarrierWithPages: managedBarrier[0].work_item_idx=2,
//!   enqueue_count=1);
//! - the total barrier count stays 4 ([start, input-region,
//!   kernel-exec, finishing]) because the net-result exec's
//!   DeclareVirtualBarrier — Pure (VPURT ops.td:128-135) and unused
//!   (the exec token has no users in the reference either) — is
//!   erased by the canonicalizer that runs immediately after
//!   ConvertAsyncOpsToTasks (buildHardwareAdaptationPipeline :43),
//!   BEFORE AddFinalBarrier's CREATE arm and the pid assignment.
//!
//! The wave-10 hypothesis ("the reference reused an existing barrier
//! because the enqueue consumption is not a descriptor wait") is
//! CORRECTED by this evidence: the enqueue form is created LATE
//! (FindWlmEnqueueBarrierWithPages at :316), after AddStartBarrier —
//! at :273 the compute task still descriptor-waits the input barrier,
//! filter #2 removes every candidate, and the reference synthesized.

use crate::vpux::core::barrier_info::{get_task_op_queues, BarrierInfo};
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.AddStartBarrier";

/// The Task wait/update barrier operand segments.
fn task_barrier_segments(ctx: &IrContext, task: OpId) -> (Vec<ValueId>, Vec<ValueId>) {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0, ctx.op(task).operands.len() as i64]);
    let operands = ctx.op(task).operands.clone();
    let wait = operands[..seg[0] as usize].to_vec();
    let update = operands[seg[0] as usize..seg[0] as usize + seg[1] as usize].to_vec();
    (wait, update)
}

/// Rewrite a task's (wait, update) barrier operand segments WITH the
/// arena use-list maintenance (the wave-9 fidelity discipline: a direct
/// `operands` write desyncs the use lists every barrier analysis walks
/// — barrier_info.rs:1213 reads `value.uses`).
fn set_task_barrier_operands(
    ctx: &mut IrContext,
    task: OpId,
    wait: &[ValueId],
    update: &[ValueId],
) {
    for &v in &ctx.op(task).operands.clone() {
        ctx.values[v.0 as usize].uses.retain(|u| u.op != task);
    }
    let mut operands = wait.to_vec();
    operands.extend(update.iter().copied());
    for (i, &v) in operands.iter().enumerate() {
        let u = crate::vpux::ir::Use {
            op: task,
            operand: i,
        };
        if !ctx.values[v.0 as usize].uses.contains(&u) {
            ctx.values[v.0 as usize].uses.push(u);
        }
    }
    ctx.op_mut(task).operands = operands;
    ctx.set_attr(
        task,
        "operandSegmentSizes",
        crate::vpux::ir::Attribute::IntArray(vec![wait.len() as i64, update.len() as i64]),
    );
}

/// task.cpp:43-49 getExecutorKind.
fn task_executor_kind(ctx: &IrContext, task: OpId) -> &'static str {
    let body = ctx.exec_body_block(task);
    let inner = ctx.block(body).ops[0];
    match ctx.op(inner).name.op.as_str() {
        "NCEClusterTask" => "DPU",
        "SW.Kernel" => "SHAVE_ACT",
        _ => "DMA_NN",
    }
}

/// getInsertionPointAndFirstNonFetchDMAIdx (:54-72).
fn get_insertion_point_and_first_non_fetch_dma_idx(
    ctx: &IrContext,
    dma_task_indices: &[u32],
    barrier_info: &BarrierInfo,
) -> (Option<u32>, Option<u32>) {
    let mut result = (None, None);
    for &dma_idx in dma_task_indices {
        let task_op = barrier_info.get_task_op_at_index(ctx, dma_idx as usize);
        let inner = ctx.block(ctx.exec_body_block(task_op)).ops[0];
        if ctx.op(inner).name.op != "FetchDMA" {
            result.1 = Some(dma_idx);
            return result;
        }
        result.0 = Some(dma_idx);
    }
    result
}

/// getInsertionPointFirstDmaAndStartBarrierCandidate (:96-231) — the
/// four-filter candidate search. Returns (insert_after, first_dma,
/// candidate): the candidate is Some only when an existing barrier
/// qualifies (the reuse arm).
#[allow(clippy::type_complexity)]
fn find_start_barrier(
    ctx: &IrContext,
    barrier_info: &mut BarrierInfo,
    task_queue_type_map: &std::collections::BTreeMap<
        crate::vpux::core::execution_group_analysis::TaskQueueType,
        Vec<u32>,
    >,
) -> Result<(Option<u32>, Option<u32>, Option<usize>), PassError> {
    // the DMA P0/DDR queue (getDMAQueueIdEncoding(0, DDR))
    let dma_p0_ddr = crate::vpux::core::barrier_info::TaskQueueType {
        exec_kind: crate::vpux::core::execution_group_analysis::ExecutorKind::DMA_NN,
        id: crate::vpux::core::barrier_info::get_dma_queue_id_encoding(
            0,
            crate::vpux::core::barrier_info::DmaChannelType::DDR,
        ),
    };
    let dma_task_indices = match task_queue_type_map.get(&dma_p0_ddr) {
        Some(v) => v.clone(),
        None => return Ok((None, None, None)),
    };

    let (insert_after, first_non_fetch) =
        get_insertion_point_and_first_non_fetch_dma_idx(ctx, &dma_task_indices, barrier_info);
    let first_dma = match first_non_fetch {
        Some(d) => d,
        None => return Ok((insert_after, None, None)), // no first DMA found
    };

    // the first P0/DDR DMA that updates a barrier (:118-128)
    let first_updating = match dma_task_indices
        .iter()
        .copied()
        .find(|&idx| !barrier_info.get_update_barriers(idx as usize).is_empty())
    {
        Some(d) => d,
        None => return Ok((insert_after, Some(first_dma), None)),
    };

    let mut candidates: Vec<usize> = barrier_info
        .get_update_barriers(first_updating as usize)
        .iter()
        .copied()
        .collect();

    // filter 2 (:134-157): remove candidates consumed by non-DMA tasks
    candidates.retain(|&barrier_idx| {
        barrier_info
            .get_barrier_consumers(barrier_idx)
            .iter()
            .all(|&consumer_idx| {
                task_executor_kind(ctx, barrier_info.get_task_op_at_index(ctx, consumer_idx))
                    == "DMA_NN"
            })
    });
    if candidates.is_empty() {
        return Ok((insert_after, Some(first_dma), None));
    }

    // filter 3 (:166-204): no dependency on the first task of a
    // non-DMA queue (the producer/consumer dependency walk over the
    // first control-graph block's task control map — the substrate's
    // lazily-rebuilt control-map cache form)
    let mut cache: Option<(
        usize,
        Vec<crate::vpux::core::barrier_info::BitVector>,
        usize,
    )> = None;
    for (queue_type, task_vec) in task_queue_type_map {
        if queue_type.exec_kind == crate::vpux::core::execution_group_analysis::ExecutorKind::DMA_NN
            || task_vec.is_empty()
        {
            continue;
        }
        let first_task_on_queue_idx = task_vec[0] as usize;
        if barrier_info.get_control_graph_block_index(first_task_on_queue_idx) > 0 {
            continue;
        }
        let mut kept: Vec<usize> = Vec::new();
        for &barrier_idx in &candidates {
            let producer_dep = barrier_info.is_dep_from_task_to_barrier(
                ctx,
                first_task_on_queue_idx,
                barrier_idx,
                &mut cache,
            );
            let consumers: Vec<usize> = barrier_info
                .get_barrier_consumers(barrier_idx)
                .iter()
                .copied()
                .collect();
            let mut consumer_dep = false;
            for consumer_idx in consumers {
                if barrier_info.is_dep_from_task_a_to_task_b(
                    ctx,
                    first_task_on_queue_idx,
                    consumer_idx,
                    &mut cache,
                ) {
                    consumer_dep = true;
                    break;
                }
            }
            if !producer_dep && !consumer_dep {
                kept.push(barrier_idx);
            }
        }
        candidates = kept;
    }
    if candidates.is_empty() {
        return Ok((insert_after, Some(first_dma), None));
    }

    // filter 4 (:207-225): produced only by the first DMA
    let first_dma_op = barrier_info.get_task_op_at_index(ctx, first_updating as usize);
    candidates.retain(|&barrier_idx| {
        barrier_info
            .get_barrier_producers(barrier_idx)
            .iter()
            .all(|&producer_idx| {
                barrier_info.get_task_op_at_index(ctx, producer_idx) == first_dma_op
            })
    });
    if candidates.is_empty() {
        return Ok((insert_after, Some(first_dma), None));
    }

    // pick the candidate with the smaller index (:227-229)
    let candidate = *candidates.iter().min().unwrap();
    Ok((insert_after, Some(first_updating), Some(candidate)))
}

pub struct AddStartBarrierPass;

impl Pass for AddStartBarrierPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/add_start_barrier.cpp (translated + WIRED, wave 11 — the synthesize arm is the golden-proven form; see the module doc)"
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
            let mut barrier_info = BarrierInfo::new(module, func);
            barrier_info.build_task_queue_type_map(module);
            let queues = get_task_op_queues(module, func_block, 1, None);

            let (insert_after, first_dma, candidate) =
                find_start_barrier(module, &mut barrier_info, &queues)?;
            let _ = insert_after;

            // the barrier OP the rest of the pass works with — the
            // REUSE arm's candidate or the SYNTHESIZE arm's fresh
            // declaration
            let barrier_op = match candidate {
                Some(barrier_idx) => {
                    // the reuse arm (:259-263): mark + loc
                    let barrier_op = barrier_info.get_barrier_op_at_index(barrier_idx);
                    module.op_mut(barrier_op).loc = Some("start_barrier".to_string());
                    module.set_attr(
                        barrier_op,
                        "isStartBarrier",
                        crate::vpux::ir::Attribute::Unit,
                    );
                    barrier_op
                }
                None => {
                    // THE SYNTHESIZE ARM (:245-278) — proven taken by the
                    // golden blobs (the module doc): a fresh start
                    // barrier at the top of the IR + the dummy-buffer
                    // SyncDMAs + the first-DMA wait append.
                    let start_barrier_op = crate::vpux::ir::create_op_at(
                        module,
                        OpName::new("VPURT", "DeclareVirtualBarrier"),
                        vec![],
                        vec![crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()],
                        None,
                        // :246 — topOfIrInsertPoint = the front of the
                        // func body's front block
                        crate::vpux::ir::InsertPos::BlockStart(func_block),
                    );
                    let start_barrier_val = module.op(start_barrier_op).results[0];

                    // :250-253 — the dummy buffers (createDummyBuffer,
                    // utils.cpp:2591-2613: a [0,0,0,0] i32 NCHW
                    // DeclareBuffer in the DDR section, byte offset 0).
                    // The reference anchors them at the first
                    // DeclareBufferOp; this substrate's chain carries
                    // StaticAlloc instead (ConvertAllocationsToDeclarations
                    // is a loud gap) — both are created at the func top
                    // (the builder's fallback insertion), recorded.
                    let dummy_ty = crate::vpux::ir::types::NdType::new(
                        crate::vpux::ir::types::Shape(vec![0, 0, 0, 0]),
                        crate::vpux::ir::types::DimsOrder::from_num_dims(4),
                        crate::vpux::ir::types::ElemType::I32,
                        crate::vpux::ir::types::MemoryKind::DDR,
                    );
                    let in_buffer = crate::vpux::ir::create_op_at(
                        module,
                        OpName::new("VPURT", "DeclareBuffer"),
                        vec![],
                        vec![dummy_ty.clone()],
                        None,
                        crate::vpux::ir::InsertPos::BlockStart(func_block),
                    );
                    module.set_attr(
                        in_buffer,
                        "section",
                        crate::vpux::ir::Attribute::Str("DDR".to_string()),
                    );
                    module.set_attr(
                        in_buffer,
                        "byte_offset",
                        crate::vpux::ir::Attribute::Int {
                            value: 0,
                            width: 64,
                        },
                    );
                    let out_buffer = crate::vpux::ir::create_op_at(
                        module,
                        OpName::new("VPURT", "DeclareBuffer"),
                        vec![],
                        vec![dummy_ty],
                        None,
                        crate::vpux::ir::InsertPos::BlockStart(func_block),
                    );
                    module.set_attr(
                        out_buffer,
                        "section",
                        crate::vpux::ir::Attribute::Str("DDR".to_string()),
                    );
                    module.set_attr(
                        out_buffer,
                        "byte_offset",
                        crate::vpux::ir::Attribute::Int {
                            value: 0,
                            width: 64,
                        },
                    );
                    let in_val = module.op(in_buffer).results[0];
                    let out_val = module.op(out_buffer).results[0];

                    // :255-263 — the consuming SyncDMA: only when there
                    // is no first DMA or it already waits something. The
                    // corpus form has a first DMA with empty waits — NOT
                    // taken (the golden's dma lists hold exactly ONE
                    // width-0 descriptor).
                    let first_dma_op = first_dma
                        .map(|idx| barrier_info.get_task_op_at_index(module, idx as usize));
                    let needs_consumer_sync = match first_dma_op {
                        None => true,
                        Some(op) => task_barrier_segments(module, op).0.len() > 0,
                    };
                    let mut anchor_task = first_dma_op;
                    if needs_consumer_sync {
                        // insert after the last leading FetchDMA
                        // (syncDmaInsertionPoint) or as the first task
                        let anchor = match insert_after {
                            Some(idx) => barrier_info.get_task_op_at_index(module, idx as usize),
                            None => *module
                                .block(func_block)
                                .ops
                                .iter()
                                .find(|&&o| {
                                    module.op(o).name.dialect == "VPURT"
                                        && module.op(o).name.op == "Task"
                                })
                                .ok_or_else(|| PassError {
                                    pass: PASS,
                                    message: "can not find a TaskOp to anchor the SyncDMA".into(),
                                })?,
                        };
                        let (task, _body) = create_sync_dma_task(
                            module,
                            in_val,
                            out_val,
                            vec![start_barrier_val],
                            vec![],
                            "start_barrier_consuming_sync_dma",
                        );
                        // insert AFTER the anchor (setInsertionPointAfter)
                        move_task_before(module, task, anchor, true);
                        anchor_task = Some(task);
                    }

                    // :265-278 — the producing SyncDMA, inserted BEFORE
                    // firstDma, updating the start barrier
                    let before = anchor_task.ok_or_else(|| PassError {
                        pass: PASS,
                        message: "no first DMA to anchor the start-barrier SyncDMA \
                                  (add_start_barrier.cpp:265-278)"
                            .into(),
                    })?;
                    let (sync_task, _body) = create_sync_dma_task(
                        module,
                        in_val,
                        out_val,
                        vec![],
                        vec![start_barrier_val],
                        "start_barrier_sync_dma",
                    );
                    move_task_before(module, sync_task, before, false);

                    // :278-279 — firstDma waits the start barrier
                    // (getWaitBarriersMutable().append)
                    let (wait, update) = task_barrier_segments(module, before);
                    let mut new_wait = wait;
                    new_wait.push(start_barrier_val);
                    set_task_barrier_operands(module, before, &new_wait, &update);

                    // :282-284 — the loc + isStartBarrier mark on the new
                    // barrier (barrierInfo.addNewBarrier only refreshes
                    // the analysis's own vector; every later consumer
                    // rebuilds from IR)
                    module.op_mut(start_barrier_op).loc = Some("start_barrier".to_string());
                    module.set_attr(
                        start_barrier_op,
                        "isStartBarrier",
                        crate::vpux::ir::Attribute::Unit,
                    );
                    start_barrier_op
                }
            };

            // addExplicitDependencyBetweenDmaListsAndStartBarrier
            // (:234-263): the first task of every OTHER DMA queue waits
            // the start barrier (the compiler-barrier-programming guard)
            {
                let start_barrier_val = module.op(barrier_op).results[0];
                let dma_port_num = 1; // the QueueConfig default
                let channels = [
                    crate::vpux::core::barrier_info::DmaChannelType::DDR,
                    crate::vpux::core::barrier_info::DmaChannelType::CMX,
                ];
                for port in 0..dma_port_num {
                    for &channel in &channels {
                        if port == 0
                            && channel == crate::vpux::core::barrier_info::DmaChannelType::DDR
                        {
                            continue; // the start-barrier queue itself
                        }
                        let queue = crate::vpux::core::barrier_info::TaskQueueType {
                            exec_kind:
                                crate::vpux::core::execution_group_analysis::ExecutorKind::DMA_NN,
                            id: crate::vpux::core::barrier_info::get_dma_queue_id_encoding(
                                port, channel,
                            ),
                        };
                        if let Some(task_vec) = queues.get(&queue) {
                            if let Some(&first) = task_vec.first() {
                                let task_op =
                                    barrier_info.get_task_op_at_index(module, first as usize);
                                let (wait, update) = task_barrier_segments(module, task_op);
                                if wait.is_empty() {
                                    // waitBarriers.append(startBarrier)
                                    let new_wait = vec![start_barrier_val];
                                    set_task_barrier_operands(module, task_op, &new_wait, &update);
                                }
                            }
                        }
                    }
                }
            }

            barrier_info.clear_attributes(module);
        }
        Ok(())
    }
}

/// createSyncDMA (dialect/VPUIP/utils/utils.cpp:2614-2635) — a
/// VPURT.Task wrapping a VPUIP.SyncDMA between the dummy buffers at
/// `port`, isOutOfOrder/isCritical false, no profiling/HWP attrs. The
/// opName lands as the task's loc (NameLoc).
fn create_sync_dma_task(
    module: &mut IrContext,
    input: ValueId,
    output: ValueId,
    wait: Vec<ValueId>,
    update: Vec<ValueId>,
    op_name: &str,
) -> (OpId, crate::vpux::ir::BlockId) {
    let ty = module.value(output).ty.clone();
    let mut operands = wait.clone();
    operands.extend(update.iter().copied());
    let anchor_block = module.module_block();
    let (task, body) = crate::vpux::ir::OpBuilder::new(module).create_with_body(
        OpName::new("VPURT", "Task"),
        operands,
        vec![],
        // the builder's block at creation time is replaced by the
        // caller's move (move_task_before); anchor at the module block
        // temporarily
        anchor_block,
    );
    let sync = crate::vpux::ir::OpBuilder::new(module).create(
        OpName::new("VPUIP", "SyncDMA"),
        vec![input, output],
        vec![ty],
        body,
    );
    module.set_attr(
        sync,
        "port",
        crate::vpux::ir::Attribute::Int {
            value: 0,
            width: 32,
        },
    );
    module.set_attr(
        task,
        "operandSegmentSizes",
        crate::vpux::ir::Attribute::IntArray(vec![wait.len() as i64, update.len() as i64]),
    );
    module.op_mut(task).loc = Some(op_name.to_string());
    (task, body)
}

/// setInsertionPoint(After(anchor)) / setInsertionPoint(anchor) for a
/// task created elsewhere: splice it out of its current block position
/// and land it relative to the anchor.
fn move_task_before(module: &mut IrContext, task: OpId, anchor: OpId, after: bool) {
    let block = module.op(anchor).block.expect("anchor in block");
    // detach from the current position (created at the module block)
    if let Some(cur) = module.op(task).block {
        module.blocks[cur.0 as usize].ops.retain(|&o| o != task);
    }
    module.append_to_block(task, block);
    let ops = &mut module.blocks[block.0 as usize].ops;
    let appended = ops.len() - 1;
    let p = ops.iter().position(|&o| o == anchor).unwrap();
    let o = ops.remove(appended);
    ops.insert(if after { p + 1 } else { p }, o);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The REUSE arm on the reference-shaped graph: the first DMA's
    /// barrier is consumed only by another DMA (the compute task is
    /// enqueued, not waiting) — the barrier gets the start attr.
    #[test]
    fn the_reuse_arm_marks_the_first_dma_barrier() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let b0 = {
            let mut b = OpBuilder::new(&mut ctx);
            let net_input = b.ctx().add_block_arg(body, buf(512));
            let net_result = b.ctx().add_block_arg(body, buf(32));
            let b0 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b1 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b0v = b.ctx().op(b0).results[0];
            let b1v = b.ctx().op(b1).results[0];

            // the first P0/DDR DMA: updates b0
            let (t0, t0b) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b0v], vec![], body);
            let dma0 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_input, net_input],
                vec![buf(512)],
                t0b,
            );
            b.ctx().set_attr(
                dma0,
                "port",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            b.ctx()
                .set_attr(t0, "operandSegmentSizes", Attribute::IntArray(vec![0, 1]));

            // the second DMA: waits b0 (a DMA consumer — the enqueue-form
            // chain), updates nothing
            let (t1, t1b) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b0v], vec![], body);
            let dma1 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_input, net_input],
                vec![buf(512)],
                t1b,
            );
            b.ctx().set_attr(
                dma1,
                "port",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            b.ctx()
                .set_attr(t1, "operandSegmentSizes", Attribute::IntArray(vec![1, 0]));

            // a third DMA produces b1 (independent of the b0 chain)
            let (t3, t3b) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b1v], vec![], body);
            let dma2 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_input, net_input],
                vec![buf(512)],
                t3b,
            );
            b.ctx().set_attr(
                dma2,
                "port",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            b.ctx()
                .set_attr(t3, "operandSegmentSizes", Attribute::IntArray(vec![0, 1]));

            // the compute task: waits b1 (NOT b0 — the enqueue form; no
            // dependency on b0's consumer either)
            let (t2, t2b) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b1v], vec![], body);
            b.create(OpName::new("VPUIP", "SW.Kernel"), vec![], vec![], t2b);
            b.ctx()
                .set_attr(t2, "operandSegmentSizes", Attribute::IntArray(vec![1, 0]));
            b0
        };

        AddStartBarrierPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        assert!(ctx.get_attr(b0, "isStartBarrier").is_some());
        assert_eq!(ctx.op(b0).loc.as_deref(), Some("start_barrier"));
    }
}
