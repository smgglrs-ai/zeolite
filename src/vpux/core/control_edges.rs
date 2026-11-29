//! The feasible-memory-scheduler CONTROL-EDGES framework — 1:1 translation
//! of npu_compiler
//! `src/vpux_compiler/src/core/feasible_memory_scheduler_control_edges.cpp`
//! (321 l) + the scheduling data structures from
//! `include/vpux/compiler/core/feasible_memory_scheduler.hpp:27-147`
//! (EOpType / QueueType / HeapElement / ScheduledOpInfo).
//!
//! This is the machinery whose OUTPUT geometry (barrier reuse, enqueue
//! distribution) differs from hand-rolled emitters. The full list-scheduler
//! loop (feasible_memory_scheduler.cpp, 2,683 l) is the recorded next
//! increment; the control-edge insertion algorithms HERE are complete for
//! the paths that do not require AliasesInfo (the alias-aware
//! updateScheduledOpsResourcesForControlEdge variant + ControlEdgeGenerator
//! land with aliases_info / mem_live_range_info — see the report).

use crate::vpux::core::async_deps_info::AsyncDepsInfo;
use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::ir::IrContext;

/// feasible_memory_scheduler.hpp:32-42 EOpType.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EOpType {
    OriginalOp = 0,
    OriginalPrefetchedOp = 1,
    OriginalSpillReadOp = 2,
    OriginalSpillWriteOp = 3,
    ImplicitSpillReadOp = 4,
    ImplicitSpillWriteOp = 5,
    ImplicitSpillWriteFragOp = 6,
    LoopOp = 7,
}

/// feasible_memory_scheduler.hpp:52-56 operationIdxType.
pub type OperationIdxType = usize;

/// feasible_memory_scheduler.hpp:57-70 QueueType — independent execution
/// queue identified by executor kind + abstract FIFO id (e.g. DMA
/// channels).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct QueueType {
    pub exec_kind: ExecutorKind,
    pub id: u8,
}

/// feasible_memory_scheduler.hpp:147-... ScheduledOpInfo — the scheduler
/// OUTPUT struct the control-edge algorithms consume (op index, type,
/// cycle geometry, queue, executor instance mask).
#[derive(Clone, Debug)]
pub struct ScheduledOpInfo {
    pub op: OperationIdxType,
    pub op_type: EOpType,
    pub cycle_begin: u64,
    pub cycle_end: u64,
    /// executorInstanceMask — which instances of the executor kind run it.
    pub executor_instance_mask: Vec<bool>,
    pub queue_type: QueueType,
}

impl ScheduledOpInfo {
    /// :178-186 isOriginalOp — note the CONTROL-EDGES variant of
    /// isOriginalOp includes the ORIGINAL_SPILL_* forms (the
    /// ScheduledOpInfo definition), unlike HeapElement's (:101-105).
    pub fn is_original_op(&self) -> bool {
        matches!(
            self.op_type,
            EOpType::OriginalOp
                | EOpType::OriginalPrefetchedOp
                | EOpType::OriginalSpillWriteOp
                | EOpType::OriginalSpillReadOp
                | EOpType::LoopOp
        )
    }

    pub fn is_loop_op(&self) -> bool {
        self.op_type == EOpType::LoopOp
    }

    pub fn is_prefetched(&self) -> bool {
        self.op_type == EOpType::OriginalPrefetchedOp
    }
}

/// feasible_memory_scheduler.hpp:71-100 HeapElement — the scheduler's
/// internal work element (min-heap payload).
#[derive(Clone, Debug)]
pub struct HeapElement {
    pub op: OperationIdxType,
    pub executor_instance_mask: Vec<bool>,
    pub queue_type: QueueType,
    pub cycle_begin: u64,
    pub cycle_end: u64,
    pub op_type: EOpType,
}

impl HeapElement {
    /// :84-88
    pub fn is_loop_op(&self) -> bool {
        self.op_type == EOpType::LoopOp
    }

    /// :89-93 — the HeapElement form of isOriginalOp.
    pub fn is_original_op(&self) -> bool {
        matches!(
            self.op_type,
            EOpType::OriginalOp | EOpType::OriginalPrefetchedOp | EOpType::LoopOp
        )
    }

    /// :94-96
    pub fn is_prefetched(&self) -> bool {
        self.op_type == EOpType::OriginalPrefetchedOp
    }
}

/// feasible_memory_scheduler_control_edges.hpp: ScheduledOpOneResource —
/// one produced-or-consumed memory range entry. (The alias-aware
/// ResourceView sub-struct lands with AliasesInfo.)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EResRelation {
    Producer,
    Consumer,
}

/// The (opIndex, [addressStart, addressEnd], relation) triple
/// (control-edge generator input).
#[derive(Clone, Debug)]
pub struct ScheduledOpOneResource {
    pub op_index: usize,
    pub address_start: u64,
    pub address_end: u64,
    pub relation: EResRelation,
}

/// feasible_memory_scheduler_control_edges.hpp
/// FeasibleMemorySchedulerControlEdges — inserts token dependencies so the
/// resulting execution is aligned with the list-scheduler order.
pub struct FeasibleMemorySchedulerControlEdges<'a> {
    deps_info: &'a mut AsyncDepsInfo,
}

impl<'a> FeasibleMemorySchedulerControlEdges<'a> {
    pub fn new(deps_info: &'a mut AsyncDepsInfo) -> Self {
        FeasibleMemorySchedulerControlEdges { deps_info }
    }

    /// feasible_memory_scheduler_control_edges.cpp:30-66
    /// insertDependenciesBasic — add token dependencies between all tasks
    /// with start time t and all tasks with time t+1 (the NEXT distinct
    /// start time in the schedule).
    pub fn insert_dependencies_basic(&mut self, scheduled_ops: &[ScheduledOpInfo]) {
        for op_it in scheduled_ops.iter() {
            if !op_it.is_original_op() {
                continue; // :37-39
            }

            let mut next_time_diff: u64 = 0;
            for next_time_op_it in scheduled_ops.iter() {
                if !next_time_op_it.is_original_op() {
                    continue; // :42-44
                } else if next_time_diff == 0 && next_time_op_it.cycle_begin > op_it.cycle_begin {
                    // :45-47 — first later start time found
                    next_time_diff = next_time_op_it.cycle_begin - op_it.cycle_begin;
                }

                if next_time_diff != 0 {
                    if next_time_op_it.cycle_begin == op_it.cycle_begin + next_time_diff {
                        // :50-58 — dependency between op at t and op at t+1
                        self.deps_info
                            .add_dependency_idx(op_it.op, next_time_op_it.op);
                    } else if next_time_op_it.cycle_begin > op_it.cycle_begin + next_time_diff {
                        // :59-61 — past the t+1 band, done for this op
                        break;
                    }
                }
            }
        }
    }

    /// feasible_memory_scheduler_control_edges.cpp:70-133
    /// insertScheduleOrderDepsForExecutor — same as basic, but restricted
    /// to one executor kind/instance and one FIFO (queueType equality at
    /// :97-100).
    pub fn insert_schedule_order_deps_for_executor(
        &mut self,
        scheduled_ops: &[ScheduledOpInfo],
        executor_kind: ExecutorKind,
        executor_instance: u32,
    ) {
        for op_it in scheduled_ops.iter() {
            if !op_it.is_original_op() {
                continue;
            }
            if op_it.queue_type.exec_kind != executor_kind {
                continue; // :81-83
            }
            if executor_instance as usize >= op_it.executor_instance_mask.len()
                || !op_it.executor_instance_mask[executor_instance as usize]
            {
                continue; // :85-87
            }

            let src_op = op_it.op;

            let mut next_time_diff: u64 = 0;
            for next_time_op_it in scheduled_ops.iter() {
                if !next_time_op_it.is_original_op() {
                    continue;
                }
                if next_time_op_it.queue_type.exec_kind != op_it.queue_type.exec_kind
                    || next_time_op_it.queue_type.id != op_it.queue_type.id
                {
                    continue; // :97-100
                }
                if executor_instance as usize >= next_time_op_it.executor_instance_mask.len()
                    || !next_time_op_it.executor_instance_mask[executor_instance as usize]
                {
                    continue; // :102-105
                }

                if next_time_diff == 0 && next_time_op_it.cycle_begin > op_it.cycle_begin {
                    next_time_diff = next_time_op_it.cycle_begin - op_it.cycle_begin;
                }

                if next_time_diff != 0 {
                    if next_time_op_it.cycle_begin == op_it.cycle_begin + next_time_diff {
                        // :112-125 — srcCycleEnd <= dstCycleBegin ordering
                        // assertion lives with the cost model (getAsyncExecute
                        // CycleBegin/End attrs); the dependency itself:
                        self.deps_info
                            .add_dependency_idx(src_op, next_time_op_it.op);
                    } else if next_time_op_it.cycle_begin > op_it.cycle_begin + next_time_diff {
                        break;
                    }
                }
            }
        }
    }

    /// feasible_memory_scheduler_control_edges.cpp:304-307
    /// updateDependenciesInIR — flush the added dependencies into the IR
    /// as explicit token operands.
    pub fn update_dependencies_in_ir(&mut self, ctx: &mut IrContext) {
        self.deps_info.update_token_dependencies(ctx);
    }

    pub fn deps_info(&mut self) -> &AsyncDepsInfo {
        self.deps_info
    }
}

/// feasible_memory_scheduler_control_edges.cpp:138-160
/// updateScheduledOpsResourcesForControlEdgeBasic — record produced/
/// consumed memory ranges (address span per buffer) for the control-edge
/// generator. The alias-aware overload (:167-266) needs AliasesInfo +
/// VPUIP::SubViewOp chains — recorded next increment.
pub fn update_scheduled_ops_resources_for_control_edge_basic(
    scheduled_ops_resources: &mut Vec<ScheduledOpOneResource>,
    op_index: usize,
    input_buffers: &[(u64, u64)], // (address, size) — pre-resolved roots
    output_buffers: &[(u64, u64)],
) {
    let update =
        |resources: &mut Vec<ScheduledOpOneResource>, bufs: &[(u64, u64)], rel: EResRelation| {
            for &(address_start, size) in bufs {
                // isBufAllocOp check happens at the caller (buffer roots only)
                let address_end = address_start + size - 1;
                resources.push(ScheduledOpOneResource {
                    op_index,
                    address_start,
                    address_end,
                    relation: rel,
                });
            }
        };
    update(
        scheduled_ops_resources,
        input_buffers,
        EResRelation::Consumer,
    );
    update(
        scheduled_ops_resources,
        output_buffers,
        EResRelation::Producer,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::core::async_deps_info::AsyncDepsInfo;
    use crate::vpux::ir::{IrContext, OpBuilder, OpName};

    /// Hand-derived from the C++ algorithm: 4 original ops, cycles
    /// [10, 10, 20, 30]. insertDependenciesBasic must add t->t+1 edges
    /// {0->2, 1->2, 2->3} (0 and 1 start at t=10; 2 at t+1=20; 3 at 30
    /// is NOT t+1 for op 0/1 — their next-time-diff is 10, and 30 > 20).
    #[test]
    fn basic_control_edges_hand_derived() {
        // build an IR with 4 independent exec ops
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let func_body = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        for _ in 0..4 {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("async", "execute"), vec![], vec![], func_body);
        }
        AsyncDepsInfo::index_exec_ops(&mut ctx, func_body);
        let mut deps = AsyncDepsInfo::new(&ctx, func_body);

        let scheduled = vec![
            ScheduledOpInfo {
                op: 0,
                op_type: EOpType::OriginalOp,
                cycle_begin: 10,
                cycle_end: 15,
                executor_instance_mask: vec![true],
                queue_type: QueueType {
                    exec_kind: ExecutorKind::DPU,
                    id: 0,
                },
            },
            ScheduledOpInfo {
                op: 1,
                op_type: EOpType::OriginalOp,
                cycle_begin: 10,
                cycle_end: 18,
                executor_instance_mask: vec![true],
                queue_type: QueueType {
                    exec_kind: ExecutorKind::DMA_NN,
                    id: 0,
                },
            },
            ScheduledOpInfo {
                op: 2,
                op_type: EOpType::OriginalOp,
                cycle_begin: 20,
                cycle_end: 25,
                executor_instance_mask: vec![true],
                queue_type: QueueType {
                    exec_kind: ExecutorKind::DPU,
                    id: 0,
                },
            },
            ScheduledOpInfo {
                op: 3,
                op_type: EOpType::OriginalPrefetchedOp,
                cycle_begin: 30,
                cycle_end: 32,
                executor_instance_mask: vec![true],
                queue_type: QueueType {
                    exec_kind: ExecutorKind::DMA_NN,
                    id: 0,
                },
            },
        ];

        let mut ce = FeasibleMemorySchedulerControlEdges::new(&mut deps);
        ce.insert_dependencies_basic(&scheduled);

        // deps map after insertion (hand-derived from the C++ algorithm):
        //  op0 (t=10): next diff = 10; ops at 20 -> edge 0->2; 30 > 20 break
        //  op1 (t=10): same -> edge 1->2
        //  op2 (t=20): next diff = 10; op3 at 30 -> edge 2->3
        //  op3 (t=30): no later ops
        assert_eq!(ce.deps_info().get_op_deps(2), vec![0, 1]);
        assert_eq!(ce.deps_info().get_op_deps(3), vec![2]);
        assert_eq!(ce.deps_info().get_op_deps(0), vec![]);
        assert_eq!(ce.deps_info().get_op_deps(1), vec![]);
        ce.deps_info().verify_acyclic();
    }

    #[test]
    fn executor_scoped_edges_respect_queue() {
        // insertScheduleOrderDepsForExecutor: only same-executor-kind AND
        // same-FIFO-id ops get edges (:97-100); other-kind ops at t+1 do
        // NOT receive dependencies from this pass.
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let func_body = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        for _ in 0..3 {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("async", "execute"), vec![], vec![], func_body);
        }
        AsyncDepsInfo::index_exec_ops(&mut ctx, func_body);
        let mut deps = AsyncDepsInfo::new(&ctx, func_body);

        let scheduled = vec![
            ScheduledOpInfo {
                op: 0,
                op_type: EOpType::OriginalOp,
                cycle_begin: 0,
                cycle_end: 5,
                executor_instance_mask: vec![true],
                queue_type: QueueType {
                    exec_kind: ExecutorKind::DMA_NN,
                    id: 0,
                },
            },
            ScheduledOpInfo {
                op: 1,
                op_type: EOpType::OriginalOp,
                cycle_begin: 10,
                cycle_end: 15,
                executor_instance_mask: vec![true],
                // different FIFO id (DMA channel 1) — must be skipped
                queue_type: QueueType {
                    exec_kind: ExecutorKind::DMA_NN,
                    id: 1,
                },
            },
            ScheduledOpInfo {
                op: 2,
                op_type: EOpType::OriginalOp,
                cycle_begin: 10,
                cycle_end: 15,
                executor_instance_mask: vec![true],
                queue_type: QueueType {
                    exec_kind: ExecutorKind::DMA_NN,
                    id: 0,
                },
            },
        ];

        let mut ce = FeasibleMemorySchedulerControlEdges::new(&mut deps);
        ce.insert_schedule_order_deps_for_executor(&scheduled, ExecutorKind::DMA_NN, 0);
        // only 0 -> 2 (same channel); 1 is on channel 1
        assert_eq!(ce.deps_info().get_op_deps(2), vec![0]);
        assert_eq!(ce.deps_info().get_op_deps(1), vec![]);
    }

    #[test]
    fn resource_ranges() {
        let mut resources = Vec::new();
        update_scheduled_ops_resources_for_control_edge_basic(
            &mut resources,
            7,
            &[(0, 100)],
            &[(256, 50), (512, 8)],
        );
        assert_eq!(resources.len(), 3);
        assert_eq!(resources[0].address_start, 0);
        assert_eq!(resources[0].address_end, 99);
        assert_eq!(resources[0].relation, EResRelation::Consumer);
        assert_eq!(resources[2].address_end, 519);
        assert_eq!(resources[2].relation, EResRelation::Producer);
        assert!(resources.iter().all(|r| r.op_index == 7));
    }
}
