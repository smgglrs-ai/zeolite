//! SplitControlGraph — translated 1:1 from npu_compiler
//! `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! split_control_graph.cpp` (225 l) over the already-translated
//! `BarrierInfo::splitControlGraphToBlocks` (core/barrier_info.cpp:
//! 980-1409) + `orderExecutionTasksAndBarriers`
//! (barrier_legalization_utils.cpp:163-320, orderByConsumption=false —
//! the pass takes the DEFAULT, unlike WlmSplitGraphToPages's true) +
//! `postProcessBarrierOps` (:113-137).
//!
//! THE LOUD GAP THIS CLOSES (mile-46): the control-graph split runs
//! only when the task count exceeds the block size — every corpus
//! model is under it, so the gap was recorded no-op on the corpora —
//! but the DeepSeek LLM carries ~33,700 tasks > 5000, so the reference
//! splits its control graph into ~7 blocks at sync tasks 4999, 9999,
//! … (adjusted out of the SHV IO-DMA logical-task ranges on NPU40XX),
//! creates the per-sync-point wait/update barriers, rewires the
//! cross-block dependencies through them, re-orders the task/barrier
//! ops, and re-packs the barriers at the block top. That is the
//! barrier-graph structural divergence behind ours 6605 vs the golden
//! 6606 ConfigureBarrier records and the broad prod/cons/real_id/
//! next_same deltas.
//!
//! Config judgments (cited):
//! - CONTROL_GRAPH_SPLIT_BLOCK_SIZE = 5000 (utils/passes.hpp:24) — no
//!   option pin rides the golden `--options ""` invocation.
//! - `getSyncTaskIndices` (:126-143): the initial split is
//!   [blockSize-1, 2*blockSize-1, …] (the last task can never be a
//!   sync point); NPU40XX/NPU50XX then adjust each candidate out of
//!   the SHV IO-DMA logical-task excluded ranges (:44-124) — the
//!   reference's platform branch (:140-143).

use crate::vpux::core::barrier_info::BarrierInfo;
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.SplitControlGraph";

/// utils/passes.hpp:24.
pub const CONTROL_GRAPH_SPLIT_BLOCK_SIZE: usize = 5000;

/// split_control_graph.cpp:57-70 `getInitialSyncTaskIndices`.
fn get_initial_sync_task_indices(tasks_size: usize, block_size: usize) -> Vec<usize> {
    let mut sync_task_indices = Vec::new();
    if tasks_size < 2 || block_size == 0 {
        return sync_task_indices;
    }
    let mut task_idx = block_size - 1;
    while task_idx + 1 < tasks_size {
        sync_task_indices.push(task_idx);
        task_idx += block_size;
    }
    sync_task_indices
}

/// split_control_graph.cpp:38-41 `getLogicalTaskIdxForShvDmaTask` —
/// a SHAVE_ACT task whose inner op is an IO-DMA SwKernel carrying the
/// logical_task attr.
fn get_logical_task_idx_for_shv_dma_task(ctx: &IrContext, task_op: OpId) -> Option<i64> {
    let exec_kind = crate::vpux::core::barrier_simulator::task_executor_kind(ctx, task_op);
    if exec_kind != crate::vpux::core::execution_group_analysis::ExecutorKind::SHAVE_ACT {
        return None;
    }
    let body = ctx.exec_body_block(task_op);
    let sw_kernel = *ctx.block(body).ops.first()?;
    // the substrate op name is "VPUIP.SW.Kernel" (the .td pretty form —
    // SwKernelOp prints "SW.Kernel"; MILE-47: the former "SwKernel"
    // spelling matched NOTHING, the task bodies' first ops are named
    // SW.Kernel on every walk)
    if ctx.op(sw_kernel).name != OpName::new("VPUIP", "SW.Kernel") {
        return None;
    }
    if !crate::vpux::backend::vpux_ip::add_copy_between_swkernels_and_network_io::is_io_dma_sw_kernel(ctx, sw_kernel).unwrap_or(false) {
        return None;
    }
    ctx.get_attr(sw_kernel, "logical_task")
        .and_then(|a| a.as_int())
}

/// split_control_graph.cpp:50-54, 73-95 `getExcludedRange` — the
/// contiguous per-logical-task SHV IO-DMA task index ranges.
fn get_excluded_range(ctx: &IrContext, all_tasks: &[OpId]) -> Vec<(usize, usize)> {
    let mut excluded_ranges: Vec<(usize, usize)> = Vec::new();
    let mut current_logical_task_idx: Option<i64> = None;
    let mut current_range: Option<(usize, usize)> = None;

    for (task_idx, &task_op) in all_tasks.iter().enumerate() {
        let logical_task_idx = match get_logical_task_idx_for_shv_dma_task(ctx, task_op) {
            Some(v) => v,
            None => continue,
        };
        if current_logical_task_idx != Some(logical_task_idx) {
            if let Some(r) = current_range.take() {
                excluded_ranges.push(r);
            }
            current_logical_task_idx = Some(logical_task_idx);
            current_range = Some((task_idx, task_idx));
            continue;
        }
        // extend the current range
        if let Some(r) = current_range.as_mut() {
            r.1 = task_idx;
        }
    }
    if let Some(r) = current_range {
        excluded_ranges.push(r);
    }
    excluded_ranges
}

/// split_control_graph.cpp:98-124 `adjustSyncTaskIndices` — shift each
/// candidate out of the excluded ranges, keeping the points strictly
/// increasing; the last task can never be a sync point.
fn adjust_sync_task_indices(
    sync_task_indices: &[usize],
    excluded_range: &[(usize, usize)],
    tasks_size: usize,
) -> Vec<usize> {
    let adjust_sync_point_outside_excluded_ranges =
        |sync_idx: usize, min_sync_idx: usize| -> usize {
            if tasks_size < 2 {
                return tasks_size;
            }
            let mut adjusted_sync_idx = sync_idx.max(min_sync_idx);
            while adjusted_sync_idx < tasks_size - 1 {
                // the excluded ranges are ordered by start index — once
                // range_begin exceeds the candidate no later range can
                // contain it
                let mut range_end: Option<usize> = None;
                for &(range_begin, current_range_end) in excluded_range {
                    if range_begin > adjusted_sync_idx {
                        break;
                    }
                    if adjusted_sync_idx >= range_begin && adjusted_sync_idx <= current_range_end {
                        range_end = Some(current_range_end);
                        break;
                    }
                }
                let Some(end) = range_end else {
                    return adjusted_sync_idx;
                };
                adjusted_sync_idx = end + 1;
            }
            tasks_size
        };

    let mut adjusted: Vec<usize> = Vec::with_capacity(sync_task_indices.len());
    for &sync_idx in sync_task_indices {
        let min_sync_idx = adjusted.last().map(|&v| v + 1).unwrap_or(0);
        let adjusted_sync_idx = adjust_sync_point_outside_excluded_ranges(sync_idx, min_sync_idx);
        if adjusted_sync_idx >= tasks_size - 1 {
            continue;
        }
        adjusted.push(adjusted_sync_idx);
    }
    adjusted
}

/// split_control_graph.cpp:126-143 `getSyncTaskIndices` — the initial
/// block split + the NPU40XX excluded-range adjustment.
fn get_sync_task_indices(ctx: &IrContext, all_tasks: &[OpId], block_size: usize) -> Vec<usize> {
    let sync_task_indices = get_initial_sync_task_indices(all_tasks.len(), block_size);
    // NPU40XX — needsExcludedRangeAdjust (:140-143)
    let excluded_range = get_excluded_range(ctx, all_tasks);
    if excluded_range.is_empty() {
        return sync_task_indices;
    }
    adjust_sync_task_indices(&sync_task_indices, &excluded_range, all_tasks.len())
}

pub struct SplitControlGraphPass;

impl Pass for SplitControlGraphPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/split_control_graph.cpp (over core/barrier_info.cpp:980-1409 splitControlGraphToBlocks + barrier_legalization_utils.cpp:163-320 orderExecutionTasksAndBarriers + :113-137 postProcessBarrierOps — both translated)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let func_block = module.region(module.op(func).regions[0]).blocks[0];
            let all_tasks: Vec<OpId> = module
                .block(func_block)
                .ops
                .iter()
                .copied()
                .filter(|&o| module.op(o).name == OpName::new("VPURT", "Task"))
                .collect();
            // :191-194 — split not needed
            if all_tasks.len() <= CONTROL_GRAPH_SPLIT_BLOCK_SIZE {
                continue;
            }

            let mut barrier_info = BarrierInfo::new(module, func);
            let sync_point_task_indices =
                get_sync_task_indices(module, &all_tasks, CONTROL_GRAPH_SPLIT_BLOCK_SIZE);
            // :196-199 — no valid sync points computed, skipping split
            if sync_point_task_indices.is_empty() {
                continue;
            }
            // MILE-46 debug (emission-neutral): the chosen sync tasks
            if std::env::var("ZEOLITE_DS46_SC_DEBUG").is_ok() {
                for &i in &sync_point_task_indices {
                    println!(
                        "vpux-dsie: SC split sync task {i} of {} loc [{}]",
                        all_tasks.len(),
                        module.op(all_tasks[i]).loc.clone().unwrap_or_default()
                    );
                }
            }

            barrier_info.split_control_graph_to_blocks(module, &sync_point_task_indices);

            // :204 — orderByConsumption defaults to FALSE here (the
            // WlmSplitGraphToPages call site passes true)
            crate::vpux::backend::vpurt::wlm_split_graph_to_pages::order_execution_tasks_and_barriers(
                module,
                func,
                &mut barrier_info,
                false,
            )?;
            // :205 — VPUX_THROW_UNLESS(verifyControlGraphSplit())
            if !barrier_info.verify_control_graph_split(module) {
                return Err(PassError {
                    pass: PASS,
                    message: "Encountered split of control graph is incorrect".into(),
                });
            }
            barrier_info.clear_attributes(module);

            crate::vpux::backend::vpux_ip::barrier_optimization::post_process_barrier_ops(
                module, func_block,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_sync_indices_are_every_block_size_minus_one() {
        assert_eq!(get_initial_sync_task_indices(10, 0), Vec::<usize>::new());
        assert_eq!(get_initial_sync_task_indices(1, 4), Vec::<usize>::new());
        // the last task can never be a sync point: 11 tasks -> 3 only
        assert_eq!(get_initial_sync_task_indices(11, 4), vec![3, 7]);
        assert_eq!(get_initial_sync_task_indices(13, 4), vec![3, 7, 11]);
    }

    /// split_control_graph.cpp:98-124 — a candidate inside an excluded
    /// range shifts to rangeEnd + 1; the shift keeps the points strictly
    /// increasing; a candidate that lands on the last task is dropped.
    #[test]
    fn sync_indices_shift_out_of_excluded_ranges() {
        // candidate 4 inside [3, 6] -> 7; candidate 9 stays
        assert_eq!(adjust_sync_task_indices(&[4, 9], &[(3, 6)], 12), vec![7, 9]);
        // strictly increasing: the second candidate is pulled forward to
        // the prior adjusted point + 1 (8 is outside the range, so it stays)
        assert_eq!(adjust_sync_task_indices(&[4, 5], &[(3, 6)], 12), vec![7, 8]);
        // a candidate adjusted onto the last task is skipped
        assert_eq!(adjust_sync_task_indices(&[10], &[(8, 10)], 12), vec![]);
        assert_eq!(adjust_sync_task_indices(&[10], &[(8, 10)], 13), vec![11]);
    }
}
