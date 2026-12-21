//! ExecutionGroupAnalysis — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/core/execution_group_analysis.cpp`
//! (278 l).
//!
//! Groups FIFO-ordered task indices per queue so the metadata limits
//! (max kernel invocations / ranges per SW FIFO group, max variants /
//! invariants per DPU FIFO group) are not exceeded — this is what drives
//! task-list splitting in the backend.
//!
//! The IR-backed ctor (execution_group_analysis.cpp:15-29) needs
//! BarrierInfo + VPURT::getTaskOpQueues (barrier_info.cpp is a recorded
//! wave-3 next increment); the algorithm itself is fully translated and
//! unit-tested through the TEST constructor the reference itself provides
//! (ExecutionGroupAnalysisTest, :261-276 — "From unit tests we don't have
//! true IR just the task indexes").

use std::collections::BTreeMap;

use crate::vpux::ir::IrContext;

/// config::ExecutorKind — the hardware executor resources enum
/// (tblgen/vpux/compiler/dialect/config/attributes.td:141-157,
/// def Config_ExecutorKind).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
// the .td spellings (DMA_NN/SHAVE_ACT...) kept verbatim
#[allow(non_camel_case_types)]
pub enum ExecutorKind {
    DMA_NN = 0,
    NCE = 1,
    DPU = 2,
    SHAVE_NN = 3,
    SHAVE_ACT = 4,
    UNKNOWN = 6,
}

/// VPURT task.hpp:51-71 TaskQueueType — executor kind + FIFO id (id is
/// unused for all kinds except DMA_NN, where it selects the channel).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TaskQueueType {
    pub exec_kind: ExecutorKind,
    pub id: i64,
}

impl TaskQueueType {
    pub fn new(exec_kind: ExecutorKind, id: i64) -> TaskQueueType {
        TaskQueueType { exec_kind, id }
    }
}

/// execution_group_analysis.hpp: ExecutionGroup — FIFO-ordered task
/// indices.
pub type ExecutionGroup = Vec<u32>;

pub type ExecutionGroupListMap = BTreeMap<TaskQueueType, Vec<ExecutionGroup>>;

/// execution_group_analysis.hpp: ExecutionGroupAnalysis.
pub struct ExecutionGroupAnalysis {
    /// _listOfActShvExecutionGroups.
    list_of_act_shv_execution_groups: ExecutionGroupListMap,
    /// _listOfDPUExecutionGroups.
    list_of_dpu_execution_groups: ExecutionGroupListMap,
    max_kernel_invocation_count: usize,
    max_kernel_range_count: usize,
    max_variant_count: usize,
    max_invariant_count: usize,
    tiles_count: usize,
}

impl ExecutionGroupAnalysis {
    /// ExecutionGroupAnalysisTest (execution_group_analysis.cpp:261-276):
    /// the no-IR construction from task queues + metadata constraints.
    /// `task_queue_maps` is `_taskQueueTypeMap` = per-queue FIFO-ordered
    /// task indices; per-task SW-kernel counts default to 1 (the reference
    /// counts SwKernelOp bodies when BarrierInfo is present — see
    /// [`with_task_weights`]).
    pub fn new_test(
        task_queue_maps: BTreeMap<TaskQueueType, Vec<u32>>,
        max_variant_count: usize,
        max_invariant_count: usize,
        max_act_kernel_invocation_count: usize,
        max_kernel_range_count: usize,
        tiles_count: usize,
    ) -> ExecutionGroupAnalysis {
        let mut a = ExecutionGroupAnalysis {
            list_of_act_shv_execution_groups: ExecutionGroupListMap::new(),
            list_of_dpu_execution_groups: ExecutionGroupListMap::new(),
            max_kernel_invocation_count: max_act_kernel_invocation_count,
            max_kernel_range_count,
            max_variant_count,
            max_invariant_count,
            tiles_count,
        };
        // _taskQueueTypeMap with per-task weights of 1
        let weighted: BTreeMap<TaskQueueType, Vec<(u32, usize)>> = task_queue_maps
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().map(|t| (t, 1usize)).collect()))
            .collect();
        a.create_sw_task_execution_groups(&weighted);
        a.create_dpu_task_execution_groups(&weighted);
        a
    }

    /// The IR-aware variant of the group creation: per-task weights =
    /// SwKernelOp counts (SW) / DPUTask counts per NCEClusterTask (DPU),
    /// exactly what the reference computes through BarrierInfo at
    /// execution_group_analysis.cpp:56-61 and :109-114.
    pub fn with_task_weights(
        task_queue_maps: BTreeMap<TaskQueueType, Vec<u32>>,
        sw_weights: std::collections::HashMap<u32, usize>,
        dpu_weights: std::collections::HashMap<u32, usize>,
        max_variant_count: usize,
        max_invariant_count: usize,
        max_act_kernel_invocation_count: usize,
        max_kernel_range_count: usize,
        tiles_count: usize,
    ) -> ExecutionGroupAnalysis {
        let mut a = ExecutionGroupAnalysis {
            list_of_act_shv_execution_groups: ExecutionGroupListMap::new(),
            list_of_dpu_execution_groups: ExecutionGroupListMap::new(),
            max_kernel_invocation_count: max_act_kernel_invocation_count,
            max_kernel_range_count,
            max_variant_count,
            max_invariant_count,
            tiles_count,
        };
        let sw_weighted: BTreeMap<TaskQueueType, Vec<(u32, usize)>> = task_queue_maps
            .iter()
            .map(|(k, v)| {
                (
                    *k,
                    v.iter()
                        .map(|&t| (t, sw_weights.get(&t).copied().unwrap_or(1)))
                        .collect(),
                )
            })
            .collect();
        let dpu_weighted: BTreeMap<TaskQueueType, Vec<(u32, usize)>> = task_queue_maps
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    v.into_iter()
                        .map(|t| (t, dpu_weights.get(&t).copied().unwrap_or(1)))
                        .collect(),
                )
            })
            .collect();
        a.create_sw_task_execution_groups(&sw_weighted);
        a.create_dpu_task_execution_groups(&dpu_weighted);
        a
    }

    /// ExecutionGroupAnalysis(func) — the IR ctor
    /// (execution_group_analysis.cpp:15-29): builds BarrierInfo, the task
    /// queues (VPURT::getTaskOpQueues,
    /// barrier_legalization_utils.cpp:36-51), the tile count and the
    /// metadata constraints (config::getConstraint(...)/2 — the NPU40XX
    /// task-list capacities from wlm_constraint_utils.cpp:12-16: variant
    /// 128 / invariant 64 / kernel-invo 64 / kernel-range 64, halved),
    /// then creates the SW + DPU groups with the per-task weights read
    /// through BarrierInfo (SwKernelOp counts :54-61, DPUTask counts
    /// :109-121).
    pub fn new_ir(
        ctx: &IrContext,
        func: crate::vpux::ir::OpId,
        barrier_info: &mut crate::vpux::core::barrier_info::BarrierInfo,
    ) -> ExecutionGroupAnalysis {
        let func_body = ctx.exec_body_block(func);
        barrier_info.build_task_queue_type_map(ctx);
        let task_queue_maps = crate::vpux::core::barrier_info::get_task_op_queues(
            ctx,
            func_body,
            barrier_info.queue_config.num_tiles,
            None,
        );

        // per-task weights through BarrierInfo (the IR path)
        let mut sw_weights = std::collections::HashMap::new();
        let mut dpu_weights = std::collections::HashMap::new();
        for tasks in task_queue_maps.values() {
            for &t in tasks {
                let task_op = barrier_info.get_task_op_at_index(ctx, t as usize);
                let body = ctx.exec_body_block(task_op);
                let kind = crate::vpux::core::barrier_info::get_executor_kind(ctx, task_op);
                if kind == ExecutorKind::SHAVE_ACT {
                    // :56-61 — the number of SwKernel ops in the task body
                    let count = ctx.block(body).ops.len().max(1);
                    sw_weights.insert(t, count);
                } else if kind == ExecutorKind::DPU {
                    // :109-121 — the DPUTask count of the inner
                    // NCEClusterTask's variants region
                    let inner = crate::vpux::core::barrier_info::get_inner_task_op(ctx, task_op);
                    let regions = &ctx.op(inner).regions;
                    let count = if regions.is_empty() {
                        1
                    } else {
                        let region = regions[0];
                        let mut n = 0;
                        for &block in &ctx.region(region).blocks {
                            for &op in &ctx.block(block).ops {
                                let name = &ctx.op(op).name;
                                if name.dialect == "VPUIP" && name.op == "DPUTask" {
                                    n += 1;
                                }
                            }
                        }
                        n.max(1)
                    };
                    dpu_weights.insert(t, count);
                }
            }
        }

        let tiles_count = barrier_info.queue_config.dpu_cluster_count;
        ExecutionGroupAnalysis::with_task_weights(
            task_queue_maps,
            sw_weights,
            dpu_weights,
            128 / 2,
            64 / 2,
            64 / 2,
            64 / 2,
            tiles_count,
        )
    }

    /// execution_group_analysis.cpp:42-90 createSWTaskExecutionGroups.
    fn create_sw_task_execution_groups(
        &mut self,
        queues: &BTreeMap<TaskQueueType, Vec<(u32, usize)>>,
    ) {
        for (queue_type, tile_sw_queue) in queues {
            if queue_type.exec_kind != ExecutorKind::SHAVE_ACT {
                continue; // :44-46
            }

            let mut exec_group: ExecutionGroup = Vec::new();
            let mut exec_group_invo_count: u32 = 0;
            let mut exec_group_range_count: u32 = 0;

            for &(task_idx, count) in tile_sw_queue {
                // Initialize to 1 as every SWKernelOp task has at least 1
                // SWKernelRun (:55-56)
                // Update counts with the current task (:63-65)
                exec_group_invo_count += count as u32;
                exec_group_range_count += count as u32;

                // Check if current group exceeds limits (:67-83)
                if exec_group_invo_count as usize > self.max_kernel_invocation_count
                    || exec_group_range_count as usize > self.max_kernel_range_count
                {
                    // push the current group, start a new one with this task
                    self.list_of_act_shv_execution_groups
                        .entry(*queue_type)
                        .or_default()
                        .push(std::mem::take(&mut exec_group));
                    exec_group.push(task_idx);
                    exec_group_invo_count = count as u32;
                    exec_group_range_count = count as u32;
                } else {
                    exec_group.push(task_idx);
                }
            }

            // Push any remaining group (:85-88)
            if !exec_group.is_empty() {
                self.list_of_act_shv_execution_groups
                    .entry(*queue_type)
                    .or_default()
                    .push(exec_group);
            }
        }
    }

    /// execution_group_analysis.cpp:92-142 createDPUTaskExecutionGroups.
    fn create_dpu_task_execution_groups(
        &mut self,
        queues: &BTreeMap<TaskQueueType, Vec<(u32, usize)>>,
    ) {
        for (queue_type, tile_dpu_queue) in queues {
            if queue_type.exec_kind != ExecutorKind::DPU {
                continue; // :93-95
            }

            let mut exec_group: ExecutionGroup = Vec::new();
            let mut exec_group_variant_count: u32 = 0;
            let mut exec_group_in_variant_count: u32 = 0;

            for &(task_idx, dpu_size) in tile_dpu_queue {
                // variant count += DPUTask count of the task; invariant
                // count += 1 per NCEClusterTask (:104-118)
                exec_group_variant_count += dpu_size as u32;
                exec_group_in_variant_count += 1;

                // Check limits (:119-134)
                if exec_group_variant_count as usize > self.max_variant_count
                    || exec_group_in_variant_count as usize > self.max_invariant_count
                {
                    self.list_of_dpu_execution_groups
                        .entry(*queue_type)
                        .or_default()
                        .push(std::mem::take(&mut exec_group));
                    exec_group.push(task_idx);
                    exec_group_variant_count = dpu_size as u32;
                    exec_group_in_variant_count = 1;
                } else {
                    exec_group.push(task_idx);
                }
            }

            if !exec_group.is_empty() {
                self.list_of_dpu_execution_groups
                    .entry(*queue_type)
                    .or_default()
                    .push(exec_group);
            }
        }
    }

    /// execution_group_analysis.cpp:144-148 getExecutionGroups.
    pub fn get_execution_groups(&self) -> ExecutionGroupListMap {
        let mut all = self.list_of_act_shv_execution_groups.clone();
        for (k, v) in &self.list_of_dpu_execution_groups {
            all.insert(*k, v.clone());
        }
        all
    }

    /// execution_group_analysis.cpp:150-158 getExecutionGroupsForTile.
    pub fn get_execution_groups_for_tile(&self, tile_idx: usize) -> ExecutionGroupListMap {
        let mut out = ExecutionGroupListMap::new();
        for (queue, groups) in self.get_execution_groups() {
            if queue.id as usize == tile_idx {
                out.insert(queue, groups);
            }
        }
        out
    }

    /// execution_group_analysis.cpp:160-196 getGroupIndexForTask.
    pub fn get_group_index_for_task(
        &self,
        task_idx: u32,
        queue_type_opt: Option<TaskQueueType>,
    ) -> Option<usize> {
        let search = |groups: &ExecutionGroupListMap| -> Option<usize> {
            for (queue_type, execution_groups) in groups {
                if let Some(q) = &queue_type_opt {
                    if *q != *queue_type {
                        continue;
                    }
                }
                for (group_idx, group) in execution_groups.iter().enumerate() {
                    if group.contains(&task_idx) {
                        return Some(group_idx);
                    }
                }
            }
            None
        };

        if let Some(q) = &queue_type_opt {
            if q.exec_kind == ExecutorKind::DPU {
                return search(&self.list_of_dpu_execution_groups);
            } else {
                return search(&self.list_of_act_shv_execution_groups);
            }
        }

        // Search both SHAVE and DPU groups if no queue type (:186-195)
        if let Some(idx) = search(&self.list_of_act_shv_execution_groups) {
            return Some(idx);
        }
        search(&self.list_of_dpu_execution_groups)
    }

    pub fn tiles_count(&self) -> usize {
        self.tiles_count
    }

    pub fn get_act_shv_execution_groups(&self) -> &ExecutionGroupListMap {
        &self.list_of_act_shv_execution_groups
    }

    pub fn get_dpu_execution_groups(&self) -> &ExecutionGroupListMap {
        &self.list_of_dpu_execution_groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queues(entries: Vec<(TaskQueueType, Vec<u32>)>) -> BTreeMap<TaskQueueType, Vec<u32>> {
        entries.into_iter().collect()
    }

    #[test]
    fn sw_group_split_on_invocation_limit() {
        // execution_group_analysis.cpp:67-83: 10 SHAVE_ACT tasks of weight
        // 1, invocation limit 4 -> groups [0..4), [4..8), [8..10)
        let q = TaskQueueType::new(ExecutorKind::SHAVE_ACT, 0);
        let analysis = ExecutionGroupAnalysis::new_test(
            queues(vec![(q, (0..10).collect())]),
            /* maxVariant */ 100,
            /* maxInvariant */ 100,
            /* maxInvocation */ 4,
            /* maxRange */ 100,
            /* tiles */ 1,
        );
        let groups = &analysis.get_act_shv_execution_groups()[&q];
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0], vec![0, 1, 2, 3]);
        assert_eq!(groups[1], vec![4, 5, 6, 7]);
        assert_eq!(groups[2], vec![8, 9]);
        // getGroupIndexForTask (:160-196)
        assert_eq!(analysis.get_group_index_for_task(5, Some(q)), Some(1));
        assert_eq!(analysis.get_group_index_for_task(9, Some(q)), Some(2));
        assert_eq!(analysis.get_group_index_for_task(100, Some(q)), None);
    }

    #[test]
    fn sw_weights_drive_split() {
        // :56-61 — per-task SwKernelOp counts are the weights
        let q = TaskQueueType::new(ExecutorKind::SHAVE_ACT, 0);
        let mut sw_weights = std::collections::HashMap::new();
        sw_weights.insert(0u32, 3usize);
        sw_weights.insert(1u32, 3usize);
        sw_weights.insert(2u32, 3usize);
        let analysis = ExecutionGroupAnalysis::with_task_weights(
            queues(vec![(q, vec![0, 1, 2])]),
            sw_weights,
            std::collections::HashMap::new(),
            100,
            100,
            8, // two 3-weight tasks fit; the third splits
            100,
            1,
        );
        let groups = &analysis.get_act_shv_execution_groups()[&q];
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0], vec![0, 1]);
        assert_eq!(groups[1], vec![2]);
    }

    #[test]
    fn dpu_group_split_on_variant_and_invariant_limits() {
        // :104-134 — variant count sums DPUTask counts, invariant counts
        // NCEClusterTasks; limits are the METADATA_* constraints / 2
        // (:22-25)
        let q = TaskQueueType::new(ExecutorKind::DPU, 0);
        let mut dpu_weights = std::collections::HashMap::new();
        for t in 0..8u32 {
            dpu_weights.insert(t, 2usize); // 2 variants per task
        }
        let analysis = ExecutionGroupAnalysis::with_task_weights(
            queues(vec![(q, (0..8).collect())]),
            std::collections::HashMap::new(),
            dpu_weights,
            8, // max variants per group
            3, // max invariants per group
            100,
            100,
            1,
        );
        let groups = &analysis.get_dpu_execution_groups()[&q];
        // variants: 2/task -> 4 tasks reach 8; invariants cap at 3 first
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0], vec![0, 1, 2]); // invariant limit 3
        assert_eq!(groups[1], vec![3, 4, 5]);
        assert_eq!(groups[2], vec![6, 7]);
    }

    #[test]
    fn per_tile_filtering() {
        // :150-158 — queue.id selects the tile
        let q0 = TaskQueueType::new(ExecutorKind::DPU, 0);
        let q1 = TaskQueueType::new(ExecutorKind::DPU, 1);
        let analysis = ExecutionGroupAnalysis::new_test(
            queues(vec![(q0, vec![0, 1]), (q1, vec![2, 3])]),
            100,
            100,
            100,
            100,
            2,
        );
        let tile0 = analysis.get_execution_groups_for_tile(0);
        assert_eq!(tile0.len(), 1);
        assert!(tile0.contains_key(&q0));
        let tile1 = analysis.get_execution_groups_for_tile(1);
        assert!(tile1.contains_key(&q1));
    }
}

#[cfg(test)]
mod ir_ctor_tests {
    use super::*;
    use crate::vpux::core::barrier_info::{build_task_op, build_virtual_barrier, BarrierInfo};
    use crate::vpux::ir::{IrContext, OpBuilder, OpName};

    /// The IR ctor (execution_group_analysis.cpp:15-29): 6 SHAVE_ACT
    /// tasks + 2 DMA tasks on a barrier chain — groups keyed by the
    /// queues BarrierInfo built, weights from the task bodies.
    #[test]
    fn ir_ctor_groups_from_barrier_info() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let body = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let b0 = build_virtual_barrier(&mut ctx, body);
        let b1 = build_virtual_barrier(&mut ctx, body);
        task_sw(&mut ctx, body, &[b0]);
        for _ in 0..5 {
            task_sw(&mut ctx, body, &[]);
        }
        task_dma(&mut ctx, body, &[], &[b0]);
        task_dma(&mut ctx, body, &[b0], &[b1]);

        let func = {
            let mb = ctx.module_block();
            ctx.get_ops_by_name(mb, "func", "func")[0]
        };
        let mut bi = BarrierInfo::new(&mut ctx, func);
        let analysis = ExecutionGroupAnalysis::new_ir(&ctx, func, &mut bi);

        let shv_q = TaskQueueType::new(ExecutorKind::SHAVE_ACT, 0);
        let shv_groups = analysis.get_act_shv_execution_groups();
        assert!(shv_groups.contains_key(&shv_q));
        // 6 tasks of weight 1, invocation limit 64/2=32: one group
        assert_eq!(shv_groups[&shv_q].len(), 1);
        assert_eq!(shv_groups[&shv_q][0].len(), 6);

        let dma_q = TaskQueueType::new(ExecutorKind::DMA_NN, 0);
        let dpu_groups = analysis.get_dpu_execution_groups();
        assert!(!dpu_groups.contains_key(&dma_q));
        assert_eq!(analysis.tiles_count(), 1);
    }

    fn task_sw(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        wait: &[crate::vpux::ir::OpId],
    ) {
        let w: Vec<crate::vpux::ir::ValueId> = wait.iter().map(|&b| ctx.op(b).results[0]).collect();
        build_task_op(ctx, body, "SwKernel", w, vec![]);
    }

    fn task_dma(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        wait: &[crate::vpux::ir::OpId],
        update: &[crate::vpux::ir::OpId],
    ) {
        let w: Vec<crate::vpux::ir::ValueId> = wait.iter().map(|&b| ctx.op(b).results[0]).collect();
        let u: Vec<crate::vpux::ir::ValueId> =
            update.iter().map(|&b| ctx.op(b).results[0]).collect();
        let t = build_task_op(ctx, body, "NNDMA", w, u);
        let inner = crate::vpux::core::barrier_info::get_inner_task_op(ctx, t);
        ctx.set_attr(
            inner,
            "channel",
            crate::vpux::ir::Attribute::Int {
                value: 0,
                width: 32,
            },
        );
    }
}
