//! FindWlmEnqueueBarrierWithPages — translated 1:1 (corpus-scoped)
//! from npu_compiler
//! `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! find_wlm_enqueue_barrier_with_pages.cpp` (84 l) over the
//! BarrierPagesSplitHandler enqueue core
//! (`dialect/VPURT/interfaces/barrier_pages_split.cpp`).
//!
//! THE WLM-ENQUEUE REMAINDER (the wave-11 serialization session): the
//! pass stamps each task's ENQUEUE barrier — the barrier whose firing
//! makes the runtime enqueue the task's work item, INSTEAD of the task
//! descriptor-waiting it. The golden's `managedBarrier[0]` carries the
//! serialized form (`work_item_idx=2, enqueue_count=1`: the compute
//! work item is enqueued at the start barrier).
//!
//! The corpus scope (the single all-tasks page — WlmSplitGraphToPages'
//! assignment, translated wave 10):
//! - `initializeForEnqueue` (:202-221) reduces to locating the start
//!   barrier (the isStartBarrier walk — :214-220); findShvSubmitSyncDma
//!   Tasks/findShvTasksWithDpuOrDma/initPrevPhysBarrierData feed the
//!   MULTI-PAGE legalization (the `_shvTasksWithDpuPerTile` maps and
//!   the physical-barrier prev data are read only by
//!   `getAndLegalizeEnqueueBarrierData`'s page>=2 arms and the FWLM
//!   skip-DMA machinery — dead on the one-page form, cited per
//!   member).
//! - `getAndLegalizeEnqueueBarrierData` (:3479-3563): the page>=2
//!   enqueue-barrier-per-page vector is EMPTY (pageCount 1); per task
//!   (:3519-3555): `taskPage == 0` → DMA_NN tasks enqueue at BOOTSTRAP
//!   (no barrier — :3538-3540), non-DMA tasks enqueue at the START
//!   barrier (:3541-3543); the prev-task-on-queue monotonic rule
//!   (:3546-3557) can only propagate a barrier to a later None-task on
//!   the SAME queue — every DMA task is None (bootstrap) and the SHAVE
//!   queue holds only the kernel, so no propagation fires on m4/rope.
//! - the enqueue assignment (:60-72): `taskOp.getEnqueueBarrierMutable
//!   ().assign(enqBar)` for every task with a barrier.
//!
//! Substrate representation: the reference's TaskOp carries the
//! enqueue barrier as a dedicated operand slot (AttrSizedOperand
//! Segments' third segment) that does NOT count as a barrier consumer
//! or producer. This substrate records it as the `enqueueBarrierOp`
//! Int attr (the ConfigureBarrier op id) — same information, no
//! operand-segment churn in the barrier analyses; the serialization
//! (elf_out) resolves it. Recorded judgment, byte gate arbitrates.

use crate::vpux::core::barrier_info::{get_executor_kind, get_task_op_queues, BarrierInfo};
use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.FindWlmEnqueueBarrierWithPages";

pub struct FindWlmEnqueueBarrierWithPagesPass;

impl Pass for FindWlmEnqueueBarrierWithPagesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/find_wlm_enqueue_barrier_with_pages.cpp + barrier_pages_split.cpp:202-221/3479-3563 (the enqueue core, corpus-scoped)"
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

            // initializeForEnqueue (:214-220) — locate the start barrier.
            // VPUX_THROW_UNLESS(_startBarrierIndex.has_value()) in the
            // reference: a missing start barrier is a loud failure.
            let mut start_barrier_op: Option<OpId> = None;
            for bar_ind in 0..barrier_info.get_num_of_barrier_ops() {
                let bar_op = barrier_info.get_barrier_op_at_index(bar_ind);
                if module.get_attr(bar_op, "isStartBarrier").is_some() {
                    start_barrier_op = Some(bar_op);
                    break;
                }
            }
            let start_barrier_op = start_barrier_op.ok_or_else(|| PassError {
                pass: PASS,
                message: "Start barrier index is not set (initializeForEnqueue — \
                          barrier_pages_split.cpp:214-220)"
                    .into(),
            })?;
            let start_barrier_idx =
                barrier_info.get_index_of_barrier(module, start_barrier_op) as usize;

            // getAndLegalizeEnqueueBarrierData (:3519-3555) — the
            // single-page form. enqueueBarrierPerTaskVec in task-index
            // order, with the prev-task-per-queue monotonic rule.
            let mut prev_enq_per_queue: std::collections::BTreeMap<
                crate::vpux::core::barrier_info::TaskQueueType,
                Option<usize>,
            > = std::collections::BTreeMap::new();
            let num_tasks = barrier_info.get_num_of_tasks();
            for task_ind in 0..num_tasks {
                let task_op = barrier_info.get_task_op_at_index(module, task_ind);
                let queue_type = barrier_info.get_task_queue_type(task_ind);

                // taskPage == 0 for every task (the single page)
                let mut enq_bar: Option<usize> =
                    if get_executor_kind(module, task_op) == ExecutorKind::DMA_NN {
                        // "DMA task can be enqueued at bootstrap" (:3538-3540)
                        None
                    } else {
                        // "Non-DMA task can be enqueued after start barrier"
                        // (:3541-3543)
                        Some(start_barrier_idx)
                    };

                // the prev-task-on-queue rule (:3546-3557)
                if let Some(Some(prev)) = prev_enq_per_queue.get(&queue_type) {
                    match enq_bar {
                        Some(cur) if cur < *prev => enq_bar = Some(*prev),
                        None => enq_bar = Some(*prev),
                        _ => {}
                    }
                }
                prev_enq_per_queue.insert(queue_type, enq_bar);

                // the assignment (:67-71): taskOp.getEnqueueBarrierMutable
                // ().assign(enqBar) — only for tasks WITH a barrier
                if let Some(bar_idx) = enq_bar {
                    let bar_op = barrier_info.get_barrier_op_at_index(bar_idx);
                    module.set_attr(
                        task_op,
                        crate::vpux::backend::vpurt::TASK_ENQUEUE_BARRIER,
                        crate::vpux::ir::Attribute::Int {
                            value: bar_op.0 as i64,
                            width: 32,
                        },
                    );
                }
            }

            // barrierInfo.updateIR() (:57-58) — the legalization's added
            // consumers exist only in the page>=2 arms (none here);
            // clearAttributes (:74)
            barrier_info.clear_attributes(module);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type;
    use crate::vpux::core::barrier_info::build_task_op;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};
    use crate::vpux::passes::PassContext;

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The m4-shaped single-page form: the start barrier + 3 DMA tasks
    /// + 1 SHAVE task — the kernel gets the start barrier as its
    /// enqueue barrier, the DMAs get none (bootstrap).
    #[test]
    fn the_kernel_enqueues_at_the_start_barrier() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (start_op, kernel_task) = {
            let mut b = OpBuilder::new(&mut ctx);
            let net_input = b.ctx().add_block_arg(body, buf(512));
            let start_op = b.create(
                OpName::new("VPURT", "ConfigureBarrier"),
                vec![],
                vec![placeholder_barrier_type()],
                body,
            );
            b.ctx()
                .set_attr(start_op, "isStartBarrier", Attribute::Unit);
            b.ctx().set_attr(
                start_op,
                "id",
                Attribute::Int {
                    value: 3,
                    width: 32,
                },
            );
            let in_op = b.create(
                OpName::new("VPURT", "ConfigureBarrier"),
                vec![],
                vec![placeholder_barrier_type()],
                body,
            );
            b.ctx().set_attr(
                in_op,
                "id",
                Attribute::Int {
                    value: 2,
                    width: 32,
                },
            );
            let start_val = b.ctx().op(start_op).results[0];
            let in_val = b.ctx().op(in_op).results[0];

            // 3 DMA tasks: the start SyncDMA, the input copy, the result
            let t0 = build_task_op(b.ctx(), body, "NNDMA", vec![], vec![start_val]);
            let t1 = build_task_op(b.ctx(), body, "NNDMA", vec![start_val], vec![in_val]);
            let t2 = build_task_op(b.ctx(), body, "NNDMA", vec![in_val], vec![]);
            let _ = (t0, t2, net_input);

            // the kernel task: waits the input barrier
            let kernel = build_task_op(b.ctx(), body, "SW.Kernel", vec![in_val], vec![]);
            (start_op, kernel)
        };

        FindWlmEnqueueBarrierWithPagesPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the kernel carries the START barrier as its enqueue barrier
        let enq = ctx
            .get_attr(
                kernel_task,
                crate::vpux::backend::vpurt::TASK_ENQUEUE_BARRIER,
            )
            .and_then(|a| a.as_int())
            .expect("the kernel has an enqueue barrier");
        assert_eq!(enq as u32, start_op.0);
        // the start barrier's consumer count is UNCHANGED (the enqueue
        // consumption is not a descriptor wait): still exactly the
        // input-copy task
        let start_val = ctx.op(start_op).results[0];
        let consumers = ctx
            .users(start_val)
            .into_iter()
            .filter(|&u| {
                let seg = ctx
                    .get_attr(u, "operandSegmentSizes")
                    .and_then(|a| a.as_int_array())
                    .map(|s| s.to_vec())
                    .unwrap_or_default();
                if seg.is_empty() {
                    return false;
                }
                let ops = ctx.op(u).operands.clone();
                ops[..seg[0] as usize].contains(&start_val)
            })
            .count();
        assert_eq!(consumers, 1, "the enqueue consumption is not a wait");
    }
}
