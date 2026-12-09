//! InsertBarrierToMarkTheEndOfDescriptorGroup — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! insert_barrier_marking_end_of_descriptor_groups.cpp` plus its two
//! wlm_legalization_utils.cpp helpers (createNewBarrier :136-154,
//! lastTaskInGroupHasMandatoryUpdateBarrier :164-171).
//!
//! THE QWEN ROUND-9 ROOT: this pass was a REGISTERED PIPELINE GAP
//! (assumed no-op — the corpus networks never exercised it). On qwen
//! it FIRES: PWLM_V0_1 (the FWLM_V1_PAGES early-return :246-250 does
//! not apply) and the per-queue execution groups DO have last tasks
//! without update barriers — the pass inserts the per-group-end
//! barrier (producer = the group's last task, consumer = the NEXT
//! group's last task, or the adjacent non-DMA task with barriers when
//! the groups straddle control-graph blocks). WITHOUT those edges the
//! downstream WLM chain diverges: the split-pass entry topology (the
//! round-9 entry-stream diff: 252 tasks missing the shared update
//! edge), the boundary-task classification, the enqueue analysis and
//! the workItem population — the −10,624 round-8 ledger.
//!
//! The inserted barriers are exactly the "descriptor group" barriers
//! AddPlaceholderFetchDMAsPWLM extends ("If such barrier does not
//! exist, the newly created barrier will be consumed by the last task
//! from ParentGroup and by next pass this dependency will be
//! extended" — the pass doc comment) and that
//! verifyBarriersForTaskDescriptorFetch then proves.
//!
//! Scope guards (LOUD): the adjacent-task fallback
//! (getAdjacentTaskWithBarriers :61-104) walks the IR block forward
//! and stops at the first NON-TaskOp node, exactly as the reference;
//! the FWLM_V1_PAGES early-return is dropped (this pipeline pins
//! PWLM_V0_1 — the mode constant this pass would need is not
//! representable here; recorded as the loud no-path arm).

use crate::vpux::core::barrier_info::{get_task_queue_type, BarrierInfo, TaskSet};
use crate::vpux::core::execution_group_analysis::{
    ExecutionGroupAnalysis, ExecutionGroupListMap, ExecutorKind, TaskQueueType,
};
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.InsertBarrierToMarkTheEndOfDescriptorGroup";

/// lastTaskInGroupHasMandatoryUpdateBarrier
/// (wlm_legalization_utils.cpp:164-171) — the group's last task has at
/// least one update barrier.
fn last_task_in_group_has_mandatory_update_barrier(
    execution_group: &[u32],
    barrier_info: &BarrierInfo,
) -> bool {
    let last_task_idx = *execution_group.last().expect("empty execution group") as usize;
    !barrier_info.get_update_barriers(last_task_idx).is_empty()
}

/// getAdjacentTaskWithBarriers (:61-104) — walk the IR forward from
/// `current_task_idx`, stopping at the first node that is NOT a
/// VPURT.Task (the reference's getNextNode + dyn_cast<TaskOp> break);
/// among TaskOp nodes, only the non-DMA tasks on `queue_id` qualify,
/// and the first such task carrying any wait/update barrier is
/// returned (a qualifying task WITHOUT barriers only advances the
/// walk).
fn get_adjacent_task_with_barriers(
    ctx: &IrContext,
    barrier_info: &BarrierInfo,
    current_task_idx: usize,
    queue_id: i64,
) -> Option<usize> {
    let mut current_op = barrier_info.get_task_op_at_index(ctx, current_task_idx);
    loop {
        // nextOrPrevTaskOp = currentTaskOp->getNextNode() — no
        // successor => nullptr => break (:72-76)
        let block = ctx.op(current_op).block?;
        let pos = ctx.block(block).ops.iter().position(|&o| o == current_op)?;
        let next_op = *ctx.block(block).ops.get(pos + 1)?;

        // adjacentTaskOp = dyn_cast<TaskOp> — null => break (:78-81)
        if !(ctx.op(next_op).name.dialect == "VPURT" && ctx.op(next_op).name.op == "Task") {
            return None;
        }

        // isNonDMAOnSpecificTile (:63-74): executor != DMA_NN and the
        // queue id matches
        let queue_type = get_task_queue_type(ctx, next_op, false, 1);
        if queue_type.exec_kind == ExecutorKind::DMA_NN || queue_type.id != queue_id {
            current_op = next_op;
            continue;
        }

        let adjacent_task_idx = barrier_info.get_index_of_task(ctx, next_op) as usize;
        if !barrier_info
            .get_update_barriers(adjacent_task_idx)
            .is_empty()
            || !barrier_info.get_wait_barriers(adjacent_task_idx).is_empty()
        {
            return Some(adjacent_task_idx);
        }
        current_op = next_op;
    }
}

/// insertUpdateBarriersForLastTask (:107-133) — ONE new barrier
/// (inserted at the builder's point = before the first task op, the
/// pass's setInsertionPoint(*taskOps.begin()) :273), producer = the
/// group's last task, consumer = the next group's last task — or, when
/// the two straddle control-graph blocks, the forward-adjacent
/// non-DMA task with barriers on the queue.
#[allow(clippy::too_many_arguments)]
fn insert_update_barriers_for_last_task(
    ctx: &mut IrContext,
    barrier_info: &mut BarrierInfo,
    execution_group_list: &[Vec<u32>],
    execution_group: &[u32],
    group_idx: usize,
    block_range: &[(usize, usize)],
    queue_id: i64,
    first_task_op: OpId,
) {
    let next_execution_group = &execution_group_list[group_idx + 1];
    assert!(
        !next_execution_group.is_empty(),
        "nextExecutionGroup is empty"
    );

    // createNewBarrier(builder, barrierInfo, nullptr, nullptr, nullptr)
    // — the builder point was set before the first task op (:273)
    let new_barrier_idx = barrier_info.add_new_barrier(ctx, Some(first_task_op));

    let producer_task_idx = *execution_group.last().expect("empty group") as usize;
    let mut consumer_task_idx = *next_execution_group.last().expect("empty group") as usize;

    // If we cannot insert dependency between task of consecutive
    // groups use the next available task with barriers (:124-127)
    if !crate::vpux::backend::vpux_ip::add_placeholder_fetch_dmas_pwlm::in_same_task_block(
        producer_task_idx,
        consumer_task_idx,
        block_range,
    ) {
        let next_task_with_update_barriers =
            get_adjacent_task_with_barriers(ctx, barrier_info, producer_task_idx, queue_id)
                .expect("getAdjacentTaskWithBarriers found no task");
        consumer_task_idx = next_task_with_update_barriers;
    }

    barrier_info.add_producer(new_barrier_idx, producer_task_idx);
    barrier_info.add_consumer(new_barrier_idx, consumer_task_idx);
}

/// insertBarriersForQueue (:157-175) — every group but the last whose
/// final task lacks a mandatory update barrier gets the group-end
/// insertion.
#[allow(clippy::too_many_arguments)]
fn insert_barriers_for_queue(
    ctx: &mut IrContext,
    barrier_info: &mut BarrierInfo,
    execution_group_list_map: &ExecutionGroupListMap,
    block_range: &[(usize, usize)],
    num_of_barriers_inserted: &mut usize,
    queue_type: TaskQueueType,
    first_task_op: OpId,
) {
    let Some(execution_group_list) = execution_group_list_map.get(&queue_type) else {
        return;
    };
    for group_idx in 0..execution_group_list.len() {
        let execution_group = &execution_group_list[group_idx];

        // Last Execution group can have last task without update
        // barriers (:166-174)
        let last_task_has_update_barriers =
            last_task_in_group_has_mandatory_update_barrier(execution_group, barrier_info);
        if !last_task_has_update_barriers && group_idx != execution_group_list.len() - 1 {
            *num_of_barriers_inserted += 1;
            insert_update_barriers_for_last_task(
                ctx,
                barrier_info,
                execution_group_list,
                execution_group,
                group_idx,
                block_range,
                queue_type.id,
                first_task_op,
            );
        }
    }
}

/// insertBarrierDependency (:145-155) — the DPU and SHV queues only.
fn insert_barrier_dependency(
    ctx: &mut IrContext,
    barrier_info: &mut BarrierInfo,
    execution_group_list_map: &ExecutionGroupListMap,
    block_range: &[(usize, usize)],
    num_of_barriers_inserted: &mut usize,
    first_task_op: OpId,
) {
    for queue_type in execution_group_list_map.keys() {
        if queue_type.exec_kind != ExecutorKind::SHAVE_ACT
            && queue_type.exec_kind != ExecutorKind::DPU
        {
            continue;
        }
        insert_barriers_for_queue(
            ctx,
            barrier_info,
            execution_group_list_map,
            block_range,
            num_of_barriers_inserted,
            *queue_type,
            first_task_op,
        );
    }
}

pub struct InsertBarrierToMarkTheEndOfDescriptorGroupPass;

impl Pass for InsertBarrierToMarkTheEndOfDescriptorGroupPass {
    fn name(&self) -> &'static str {
        PASS
    }

    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/insert_barrier_marking_end_of_descriptor_groups.cpp \
         (286 l) + wlm_legalization_utils.cpp:136-171"
    }

    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let func_block = ctx.exec_body_block(func);
            let has_tasks = ctx
                .block(func_block)
                .ops
                .iter()
                .any(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task");
            if !has_tasks {
                // "Network has no tasks. Legalization skipped" (:254-256)
                continue;
            }

            let mut barrier_info = BarrierInfo::new(ctx, func);

            // (.safeRunOnFunc :258-264) the control-graph block ranges
            // (blockStart/blockEnd sync points both included)
            let block_range: Vec<(usize, usize)> = (0..barrier_info
                .get_control_graph_block_count())
                .map(|b| barrier_info.get_control_graph_block_task_range(b, true, true))
                .collect();

            // (.safeRunOnFunc :266-267) order, then the queue map
            crate::vpux::backend::vpurt::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                ctx,
                func,
                &mut barrier_info,
                true,
            )?;
            barrier_info.build_task_queue_type_map(ctx);

            // (.safeRunOnFunc :269-271) the execution-group analysis
            let mut analysis_barrier_info = BarrierInfo::new(ctx, func);
            let exec_group_analysis =
                ExecutionGroupAnalysis::new_ir(ctx, func, &mut analysis_barrier_info);

            // (.safeRunOnFunc :273) the builder insertion point: before
            // the FIRST task op (post-order current IR)
            let first_task_op = *ctx
                .block(func_block)
                .ops
                .iter()
                .find(|&&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
                .expect("has_tasks checked");

            // (.safeRunOnFunc :280-288) DPU groups, then SHV groups
            let mut num_for_dpu = 0usize;
            let mut num_for_shv = 0usize;
            {
                let dpu_groups = exec_group_analysis.get_dpu_execution_groups().clone();
                insert_barrier_dependency(
                    ctx,
                    &mut barrier_info,
                    &dpu_groups,
                    &block_range,
                    &mut num_for_dpu,
                    first_task_op,
                );
            }
            {
                let shv_groups = exec_group_analysis.get_act_shv_execution_groups().clone();
                insert_barrier_dependency(
                    ctx,
                    &mut barrier_info,
                    &shv_groups,
                    &block_range,
                    &mut num_for_shv,
                    first_task_op,
                );
            }
            crate::vpux::backend::vpurt::wlm_legalize_split_graph_to_pages::wlml_probe(&format!(
                "  Inserted '{num_for_dpu}' barriers for DPU group and '{num_for_shv}' barriers \
                 for SHV group legalization"
            ));

            // (.safeRunOnFunc :291-293) reorder barriers in production
            // order — the 3-arg call = orderByConsumption DEFAULT false
            // (the by-producer order, the runtime-hang WA E#109198)
            crate::vpux::backend::vpurt::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                ctx,
                func,
                &mut barrier_info,
                false,
            )?;

            // (.safeRunOnFunc :295-301) the fresh analysis + the verify
            // family (the second order call rebuilt barrier_info from
            // the IR — it IS the reference's post-order BarrierInfo).
            // For mode <= PWLM_V0_1_PAGES the reference validates
            // tile-0 groups only
            // (wlm_legalization_utils.cpp:273-283).
            let mut analysis_barrier_info = BarrierInfo::new(ctx, func);
            let exec_group_analysis =
                ExecutionGroupAnalysis::new_ir(ctx, func, &mut analysis_barrier_info);
            assert!(
                barrier_info.verify_control_graph_split(ctx),
                "Encountered split of control graph is incorrect"
            );
            let tile0 = exec_group_analysis.get_execution_groups_for_tile(0);
            assert!(
                barrier_info.verify_barriers_for_task_descriptor_fetch(ctx, &tile0),
                "Encountered execution group without required barrier for task descriptor fetch."
            );

            // (.safeRunOnFunc :303-304)
            barrier_info.clear_attributes(ctx);
            crate::vpux::backend::vpux_ip::barrier_optimization::post_process_barrier_ops(
                ctx, func_block,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};

    fn barrier_type() -> NdType {
        NdType::new(Shape(vec![1]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// build_nce_task — the split_large_invariants test builder shape:
    /// a VPURT.Task wrapping an NCEClusterTask whose variants region
    /// holds `n` DPUTask ops (the DPU weight), waits `waits` and
    /// updates `updates`.
    fn build_nce_task(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        waits: Vec<crate::vpux::ir::ValueId>,
        updates: Vec<crate::vpux::ir::ValueId>,
        n: usize,
    ) -> OpId {
        let mut operands = waits.clone();
        operands.extend(updates.clone());
        let (task, task_body) =
            b.create_with_body(OpName::new("VPURT", "Task"), operands, vec![], body);
        b.ctx().set_attr(
            task,
            "operandSegmentSizes",
            Attribute::IntArray(vec![waits.len() as i64, updates.len() as i64, 0]),
        );
        let nce = b.create(
            OpName::new("VPUIP", "NCEClusterTask"),
            vec![],
            vec![],
            task_body,
        );
        for _ in 0..2 {
            let region = b.ctx().create_region(Some(nce));
            b.ctx().op_mut(nce).regions.push(region);
            let block = b.ctx().create_block(region);
            b.ctx().regions[region.0 as usize].blocks.push(block);
        }
        let variants_region = b.ctx().op(nce).regions[0];
        let variants_block = b.ctx().region(variants_region).blocks[0];
        for _ in 0..n {
            b.create(
                OpName::new("VPUIP", "DPUTask"),
                vec![],
                vec![],
                variants_block,
            );
        }
        task
    }

    /// build_k_groups: k groups of consecutive DPU tasks, each group
    /// front waiting a fresh barrier, NO update barriers anywhere —
    /// returns (task ops, their group-front wait barrier ids).
    fn build_groups(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        per_group: usize,
        k_groups: usize,
        variants: usize,
    ) -> Vec<OpId> {
        let mut tasks = Vec::new();
        for g in 0..k_groups {
            let wait_val = {
                let mut b = OpBuilder::new(ctx);
                let bar = b.create(
                    OpName::new("VPURT", "DeclareVirtualBarrier"),
                    vec![],
                    vec![barrier_type()],
                    body,
                );
                b.ctx().op(bar).results[0]
            };
            for i in 0..per_group {
                let mut b = OpBuilder::new(ctx);
                let waits = if i == 0 { vec![wait_val] } else { vec![] };
                tasks.push(build_nce_task(&mut b, body, waits, vec![], variants));
            }
        }
        tasks
    }

    /// THE PASS DOC'S OWN SHAPE: consecutive DPU groups whose last
    /// tasks carry NO update barriers — the pass must insert one
    /// group-end barrier per group pair (all but the last group),
    /// wiring producer = the group's last task and consumer = the NEXT
    /// group's last task. MUTATION-checked by the sibling test below.
    #[test]
    fn inserts_group_end_barriers_for_groups_with_barrierless_last_task() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        build_groups(&mut ctx, body, 3, 4, 21);
        let ctx = &mut ctx;

        let mut barrier_info = BarrierInfo::new(ctx, func);
        barrier_info.build_task_queue_type_map(ctx);
        let mut analysis_barrier_info = BarrierInfo::new(ctx, func);
        let exec_group_analysis =
            ExecutionGroupAnalysis::new_ir(ctx, func, &mut analysis_barrier_info);
        let dpu_groups = exec_group_analysis.get_dpu_execution_groups().clone();
        let q = *dpu_groups.keys().next().expect("dpu queue");
        let groups = &dpu_groups[&q];
        assert!(
            groups.len() >= 2,
            "the graph packs {k} groups",
            k = groups.len()
        );
        let num_groups = groups.len();

        let before = barrier_info.get_num_of_barrier_ops();
        let first_task_op = barrier_info.get_task_op_at_index(ctx, 0);
        let block_range = vec![(0, barrier_info.get_num_of_tasks() - 1)];
        let mut num = 0usize;
        insert_barrier_dependency(
            ctx,
            &mut barrier_info,
            &dpu_groups,
            &block_range,
            &mut num,
            first_task_op,
        );
        // every group but the last gets one group-end barrier (the
        // last group's final task may stay barrierless)
        assert_eq!(num, num_groups - 1);
        assert_eq!(
            barrier_info.get_num_of_barrier_ops(),
            before + num_groups - 1
        );
        for g in 0..num_groups - 1 {
            let bar = before + g;
            assert_eq!(
                barrier_info
                    .get_barrier_producers(bar)
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                vec![*groups[g].last().unwrap() as usize],
                "group {g}'s last task produces its group-end barrier"
            );
            assert_eq!(
                barrier_info
                    .get_barrier_consumers(bar)
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                vec![*groups[g + 1].last().unwrap() as usize],
                "group {}'s last task consumes it",
                g + 1
            );
        }
    }

    /// MUTATION-CHECK shape: when every group's last task ALREADY
    /// carries an update barrier, the predicate declines and NO
    /// barrier is inserted (lastTaskInGroupHasMandatoryUpdateBarrier
    /// :164-171).
    #[test]
    fn no_insertion_when_group_ends_have_update_barriers() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        // one update barrier per group, produced by the group's LAST
        // task — the group-end predicate declines everywhere
        let k = 3;
        let mut group_update_vals = Vec::new();
        let mut group_wait_vals = Vec::new();
        for _ in 0..2 * k {
            let mut b = OpBuilder::new(&mut ctx);
            let bar = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_type()],
                body,
            );
            let v = b.ctx().op(bar).results[0];
            if group_update_vals.len() < k {
                group_update_vals.push(v);
            } else {
                group_wait_vals.push(v);
            }
        }
        for g in 0..k {
            let mut b = OpBuilder::new(&mut ctx);
            for i in 0..3 {
                let waits = if i == 0 {
                    vec![group_wait_vals[g]]
                } else {
                    vec![]
                };
                let updates = if i == 2 {
                    vec![group_update_vals[g]]
                } else {
                    vec![]
                };
                build_nce_task(&mut b, body, waits, updates, 1);
            }
        }
        let ctx = &mut ctx;

        let mut barrier_info = BarrierInfo::new(ctx, func);
        barrier_info.build_task_queue_type_map(ctx);
        let mut analysis_barrier_info = BarrierInfo::new(ctx, func);
        let exec_group_analysis =
            ExecutionGroupAnalysis::new_ir(ctx, func, &mut analysis_barrier_info);
        let dpu_groups = exec_group_analysis.get_dpu_execution_groups().clone();
        assert!(!dpu_groups.is_empty());
        let before = barrier_info.get_num_of_barrier_ops();
        let first_task_op = barrier_info.get_task_op_at_index(ctx, 0);
        let block_range = vec![(0, barrier_info.get_num_of_tasks() - 1)];
        let mut num = 0usize;
        insert_barrier_dependency(
            ctx,
            &mut barrier_info,
            &dpu_groups,
            &block_range,
            &mut num,
            first_task_op,
        );
        assert_eq!(num, 0);
        assert_eq!(barrier_info.get_num_of_barrier_ops(), before);
    }
}
