//! The VPURT dialect surface (wave 6): the runtime task/barrier/graph
//! form the blob encodes — the op inventory + the barrier-task relation
//! the NPU40XX finalization (AssignPhysicalBarriers, WLM pages, the
//! register-level config) programs.
//!
//! Reference: `dialect/VPURT/` (11,752 l C++): IR/ops.td (7 op defs),
//! IR/ops/{alloc,alloc_distributed,barrier,buffer,task}.cpp,
//! IR/types.cpp (VPURT_Barrier / VPURT_Buffer types),
//! transforms/passes/ (SplitControlGraph, SimplifySchedule,
//! AssignPhysicalBarriers, OptimizeBarriersSlotsUsage, the WLM page
//! family, AddFinalBarrier, AddStartBarrier, InsertSyncTasks...).

use crate::vpux::ir::{IrContext, OpId};

/// The full VPURT op set (VPURT/ops.td) — seven defs.
pub const VPURT_OPS: &[(&str, &str)] = &[
    // (op name, .td def line)
    ("SWRunTime", "VPURT/ops.td:41 def VPURT_SWRunTimeOp"),
    ("DeclareBuffer", "VPURT/ops.td:69 def VPURT_DeclareBufferOp"),
    (
        "DeclareVirtualBarrier",
        "VPURT/ops.td:128 def VPURT_DeclareVirtualBarrierOp",
    ),
    (
        "ConfigureBarrier",
        "VPURT/ops.td:172 def VPURT_ConfigureBarrierOp",
    ),
    ("Task", "VPURT/ops.td:229 def VPURT_TaskOp"),
    ("Alloc", "VPURT/ops.td:301 def VPURT_Alloc"),
    (
        "AllocDistributed",
        "VPURT/ops.td:329 def VPURT_AllocDistributed",
    ),
];

/// VPURT_TaskOp's barrier operand segments (ops.td:246-256): wait /
/// update variadic VPURT_Barrier lists + optional enqueueBarrier — the
/// attr names the finalization passes read/write.
pub const TASK_WAIT_BARRIERS: &str = "waitBarriers";
pub const TASK_UPDATE_BARRIERS: &str = "updateBarriers";
pub const TASK_ENQUEUE_BARRIER: &str = "enqueueBarrier";

/// The VPURT.Task scheduling attributes (ops.td:258-261):
/// isTrailingSWLayer (default false), wlmPage, taskIndex, start_after,
/// clean_after.
pub const TASK_IS_TRAILING_SW_LAYER: &str = "isTrailingSWLayer";
pub const TASK_WLM_PAGE: &str = "wlmPage";
pub const TASK_INDEX: &str = "taskIndex";

/// isTaskOp — the dispatch predicate the VPURT passes and the ELF
/// serialization use (every blob-level task is a VPURT.Task wrapping one
/// inner VPUIP task op — TaskOp::getInnerTaskOp, IR/ops/task.cpp).
pub fn is_task_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPURT" && n.op == "Task"
}

/// VPURT_TaskOp::getInnerTaskOp (IR/ops/task.cpp): the single op of the
/// task's body region.
pub fn get_inner_task_op(ctx: &IrContext, task: OpId) -> Option<OpId> {
    if !is_task_op(ctx, task) {
        return None;
    }
    let regions = &ctx.op(task).regions;
    let block = ctx.region(regions[0]).blocks.first()?;
    ctx.block(*block).ops.first().copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::{IrContext, OpBuilder, OpName};

    #[test]
    fn vpurt_op_set_is_seven_defs() {
        assert_eq!(VPURT_OPS.len(), 7);
        // the barrier-facing ops the finalization programs
        assert!(VPURT_OPS.contains(&(
            "ConfigureBarrier",
            "VPURT/ops.td:172 def VPURT_ConfigureBarrierOp"
        )));
        assert!(VPURT_OPS.contains(&("Task", "VPURT/ops.td:229 def VPURT_TaskOp")));
    }

    #[test]
    fn inner_task_op_unwraps_the_body() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (task, inner) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (task, body) = b.create_with_body(OpName::new("VPURT", "Task"), vec![], vec![], mb);
            b.create(OpName::new("VPUIP", "NNDMA"), vec![], vec![], body);
            (task, body)
        };
        assert_eq!(
            get_inner_task_op(&ctx, task).unwrap(),
            ctx.block(inner).ops[0]
        );
    }
}

pub mod add_final_barrier;
pub mod assign_physical_barriers;
pub mod find_wlm_enqueue_barrier_with_pages;
pub mod insert_barrier_marking_end_of_descriptor_groups;
pub mod optimize_barriers_slots_usage;
pub mod simplify_schedule;
pub mod split_control_graph;
pub mod wlm_legalize_split_graph_to_pages;
pub mod wlm_split_graph_to_pages;
