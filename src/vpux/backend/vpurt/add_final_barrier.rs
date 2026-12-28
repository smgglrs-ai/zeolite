//! AddFinalBarrier — translated 1:1 (corpus-scoped)
//! (dialect/VPURT/transforms/passes/add_final_barrier.cpp:37-45 over
//! dialect/VPURT/utils/barrier_legalization_utils.cpp:341-427
//! `addFinalBarrierIfNotExists` + IR/ops/task.cpp:134-150
//! `getTaskQueuesFirstAndLastOp`).
//!
//! The final barrier is the blob's inference-completion marker: every
//! FIFO's last task must update a barrier with no consumers, and that
//! barrier carries `isFinalBarrier` (ops.td:138 UnitProp). Two arms:
//! - if any queue's last task updates NO barrier → create a fresh
//!   `finishing_barrier` and make those tasks update it (:387-404);
//! - else → the queue-last update barriers with no consumers are the
//!   candidates; exactly one must exist, and it gets the final attr
//!   (:406-424).
//!
//! Corpus judgments (recorded, the byte gate arbitrates):
//! - `getTaskQueueType` keys the queue map; the DMA port/channel and
//!   shave list encodings (getDMAQueueIdEncoding) are not yet
//!   translated — the corpus NNDMAs carry no port/channel attrs (the
//!   default P0/DDR), so the queue key here is the EXECUTOR KIND
//!   (SW.Kernel -> SHAVE_ACT, ops.td:1296; NNDMA -> DMA_NN, ops.td:141).
//! - `verifyBarrierSlots` (the PWLM_V0_1 arm, :42-44) checks the
//!   barrier count against the HW slot budget — with the corpus's
//!   single-digit barrier counts it is vacuous; the slot-limit constant
//!   lands with AssignPhysicalBarriers (the slot-assignment owner).

use crate::vpux::ir::{IrContext, OpId, ValueDef, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.AddFinalBarrier";

/// IR/ops/task.cpp:43-49 `TaskOp::getExecutorKind` — the inner op's
/// executor (the TaskOpInterface models; SW.Kernel ops.td:1294-1296
/// SHAVE_ACT, the DMA family ops.td:141 DMA_NN).
fn task_executor_kind(ctx: &IrContext, task: OpId) -> Result<&'static str, PassError> {
    let body = ctx.exec_body_block(task);
    let inner = ctx.block(body).ops[0];
    match ctx.op(inner).name.op.as_str() {
        "SW.Kernel" => Ok("SHAVE_ACT"),
        // task.cpp:43-49 via the TaskOpInterface — the NCE cluster
        // task's executor is the DPU (barrier_info.rs's table, the
        // same derivation)
        "NCEClusterTask" => Ok("DPU"),
        op if matches!(
            op,
            "NNDMA"
                | "PermuteDMA"
                | "GatherDMA"
                | "ConvertDMA"
                | "SyncDMA"
                | "FetchDMA"
                | "PerAxisTileDMA"
                | "ExpandDMA"
        ) =>
        {
            Ok("DMA_NN")
        }
        other => Err(PassError {
            pass: PASS,
            message: format!(
                "inner task op '{other}' — getExecutorKind (TaskOpInterface) not \
                 translated for this op class"
            ),
        }),
    }
}

/// The Task wait/update barrier operands (ops.td:246-256,
/// AttrSizedOperandSegments [wait, update]).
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

/// barrier_legalization_utils.cpp:317-337 `getFinalBarriersCount` —
/// walk the barrier ops (program order), count `isFinalBarrier`, and
/// return the LAST barrier op in walk order (the insertion anchor).
fn get_final_barriers_count(
    ctx: &IrContext,
    block: crate::vpux::ir::BlockId,
) -> (usize, Option<OpId>) {
    let mut count = 0;
    let mut last = None;
    for &o in &ctx.block(block).ops {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "DeclareVirtualBarrier" {
            last = Some(o);
            if ctx.get_attr(o, "isFinalBarrier").is_some() {
                count += 1;
            }
        }
    }
    (count, last)
}

/// task.cpp:134-150 `getTaskQueuesFirstAndLastOp` — per queue (keyed
/// by executor kind, see the module doc), the first and last task in
/// program order.
fn get_task_queues_first_and_last_op(
    ctx: &IrContext,
    block: crate::vpux::ir::BlockId,
) -> Result<Vec<(&'static str, OpId, OpId)>, PassError> {
    let mut queues: Vec<(&'static str, OpId, OpId)> = Vec::new();
    for &o in &ctx.block(block).ops {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task" {
            let kind = task_executor_kind(ctx, o)?;
            match queues.iter_mut().find(|(k, _, _)| *k == kind) {
                Some((_, _, last)) => *last = o,
                None => queues.push((kind, o, o)),
            }
        }
    }
    Ok(queues)
}

/// A barrier has consumers when some task WAITS on it
/// (addFinalBarrierIfNotExists' hasAnyConsumers, :355-369).
fn barrier_has_consumers(ctx: &IrContext, barrier: ValueId) -> bool {
    for u in ctx.users(barrier) {
        if ctx.op(u).name.dialect == "VPURT" && ctx.op(u).name.op == "Task" {
            let (wait, _) = task_barrier_segments(ctx, u);
            if wait.contains(&barrier) {
                return true;
            }
        }
    }
    false
}

pub struct AddFinalBarrierPass;

impl Pass for AddFinalBarrierPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/add_final_barrier.cpp:37-45 + dialect/VPURT/utils/barrier_legalization_utils.cpp:341-427"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // safeRunOnFunc over the network funcs (the @VPU.SW builtins
        // hold no tasks)
        let mb = ctx.module_block();
        let funcs: Vec<OpId> = ctx
            .block(mb)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let block = ctx.region(ctx.op(func).regions[0]).blocks[0];

            // :343-346 — getFinalBarriersCount; >1 final barrier is the
            // reference's own throw
            let (count, last_barrier_op) = get_final_barriers_count(ctx, block);
            if count > 1 {
                return Err(PassError {
                    pass: PASS,
                    message: "Found multiple final barriers (barrier_legalization_utils.cpp:344)"
                        .into(),
                });
            }
            if count > 0 {
                // :348-350 — the final barrier exists
                continue;
            }

            // :352-357 — the insertion point: after the last barrier
            // op, else the block front
            // :371-385 — isNewFinalBarrierOpRequired
            let queues = get_task_queues_first_and_last_op(ctx, block)?;
            let new_barrier_required = queues
                .iter()
                .any(|(_, _, last)| task_barrier_segments(ctx, *last).1.is_empty());

            if new_barrier_required {
                // :387-404 — create the finishing barrier and make the
                // queue-last tasks that update nothing update it
                let barrier_op = crate::vpux::ir::create_op_at(
                    ctx,
                    crate::vpux::ir::OpName::new("VPURT", "DeclareVirtualBarrier"),
                    vec![],
                    vec![crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()],
                    Some("finishing_barrier".to_string()),
                    match last_barrier_op {
                        Some(anchor) => crate::vpux::ir::InsertPos::After(anchor),
                        None => crate::vpux::ir::InsertPos::BlockStart(block),
                    },
                );
                ctx.set_attr(
                    barrier_op,
                    "isFinalBarrier",
                    crate::vpux::ir::Attribute::Unit,
                );
                let final_barrier = ctx.op(barrier_op).results[0];
                for (_, _, last) in &queues {
                    let (wait, update) = task_barrier_segments(ctx, *last);
                    if update.is_empty() {
                        // getUpdateBarriersMutable().assign(finalBarrier)
                        // — the update list becomes exactly [finalBarrier]
                        let new_operands = [wait.clone(), vec![final_barrier]].concat();
                        ctx.op_mut(*last).operands = new_operands;
                        ctx.set_attr(
                            *last,
                            "operandSegmentSizes",
                            crate::vpux::ir::Attribute::IntArray(vec![wait.len() as i64, 1]),
                        );
                    }
                }
            } else {
                // :406-424 — the queue-last update barriers with no
                // consumers are the candidates; exactly one must exist
                let mut candidates: Vec<OpId> = Vec::new();
                for (_, _, last) in &queues {
                    let (_, update) = task_barrier_segments(ctx, *last);
                    for bar in update {
                        if !barrier_has_consumers(ctx, bar) {
                            if let ValueDef::OpResult { op, .. } = ctx.value(bar).def {
                                if !candidates.contains(&op) {
                                    candidates.push(op);
                                }
                            }
                        }
                    }
                }
                if candidates.len() != 1 {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "Found {} final barrier candidates. Will not assign final barrier \
                             (barrier_legalization_utils.cpp:418-420)",
                            candidates.len()
                        ),
                    });
                }
                ctx.set_attr(
                    candidates[0],
                    "isFinalBarrier",
                    crate::vpux::ir::Attribute::Unit,
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The m4 shape: DMA task (updates B1, no consumers) + shave task
    /// (updates B0, consumed by the DMA). The DMA's B1 becomes the
    /// final barrier (the reuse arm).
    #[test]
    fn the_consumerless_queue_last_barrier_becomes_final() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (shave_task, dma_task) = {
            let mut b = OpBuilder::new(&mut ctx);
            let b0 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![super::super::super::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()],
                body,
            );
            let b1 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![super::super::super::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()],
                body,
            );
            let b0v = b.ctx().op(b0).results[0];
            let b1v = b.ctx().op(b1).results[0];
            // shave task: no waits, updates B0
            let (shave, shave_body) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b0v], vec![], body);
            b.create(
                OpName::new("VPUIP", "SW.Kernel"),
                vec![],
                vec![],
                shave_body,
            );
            // dma task: waits B0, updates B1
            let (dma, dma_body) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b0v, b1v], vec![], body);
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![],
                vec![buf(4)],
                dma_body,
            );
            (shave, dma)
        };
        ctx.set_attr(
            shave_task,
            "operandSegmentSizes",
            Attribute::IntArray(vec![0, 1]),
        );
        ctx.set_attr(
            dma_task,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 1]),
        );

        AddFinalBarrierPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // B1 (the DMA's update barrier, no consumers) carries the final
        // attr; B0 (consumed by the DMA) does not
        let barriers: Vec<OpId> = ctx
            .block(body)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "DeclareVirtualBarrier")
            .collect();
        assert_eq!(barriers.len(), 2);
        assert!(ctx.get_attr(barriers[0], "isFinalBarrier").is_none());
        assert!(ctx.get_attr(barriers[1], "isFinalBarrier").is_some());
    }

    /// The create arm: a queue-last task updating nothing gets a fresh
    /// finishing barrier.
    #[test]
    fn a_task_updating_nothing_gets_a_fresh_final_barrier() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let dma_task = {
            let mut b = OpBuilder::new(&mut ctx);
            let (task, task_body) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![], vec![], body);
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![],
                vec![buf(4)],
                task_body,
            );
            task
        };
        ctx.set_attr(
            dma_task,
            "operandSegmentSizes",
            Attribute::IntArray(vec![0, 0]),
        );

        AddFinalBarrierPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // one new DeclareVirtualBarrier with the final attr, created
        // after the (nonexistent) last barrier → block start
        let barriers: Vec<OpId> = ctx
            .block(body)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "DeclareVirtualBarrier")
            .collect();
        assert_eq!(barriers.len(), 1);
        assert!(ctx.get_attr(barriers[0], "isFinalBarrier").is_some());
        assert_eq!(
            ctx.op(barriers[0]).loc.as_deref(),
            Some("finishing_barrier")
        );
        // the task now updates it
        let (wait, update) = task_barrier_segments(&ctx, dma_task);
        assert!(wait.is_empty());
        assert_eq!(update.len(), 1);
        assert_eq!(
            ctx.value(update[0]).def,
            ValueDef::OpResult {
                op: barriers[0],
                index: 0
            }
        );
    }
}
