//! BarrierOptimization — translated 1:1 (corpus-scoped) from
//! npu_compiler `src/vpux_compiler/src/dialect/VPUIP/transforms/passes/
//! barrier_optimization.cpp` (239 l).
//!
//! THE ROPE BARRIER-MERGE OWNER (the wave-11 serialization session):
//! the golden zattn-rope blob's managedBarrier table has ONE
//! input-region barrier (produced by the LAST of the 3 io-copy DMAs)
//! while the chain form has one barrier PER copy — `mergeBarriers`
//! (:48-142) merges the per-copy barriers (same lifetime window, the
//! FIFO-implied dependencies make them mergeable), and
//! `removeRedundantBarrierProducersAndConsumers` trims the merged
//! barrier's producers to the last FIFO task — exactly the golden's
//! dma[5]-only prod mask. Under PWLM_V0_1 the optimized executor set
//! is DMA_NN only (`allowOptimizationOfAllQueueTypes` is FWLM_V1-only,
//! :210-215).
//!
//! The corpus scope: `optimizeBarriers` (the BarrierSimulator-based
//! slot optimization) runs with the DMA_NN executor set;
//! `orderExecutionTasksAndBarriers` (translated, wlm_split) with
//! orderByConsumption=true then false; the merge loop over the control
//! blocks; `postProcessBarrierOps` (barrier_legalization_utils.cpp
//! :112-135: erase the unused — the reset/merged-away barriers — and
//! move the rest to the block top).

use crate::vpux::backend::vpurt::wlm_split_graph_to_pages::order_execution_tasks_and_barriers;
use crate::vpux::core::barrier_info::BarrierInfo;
use crate::vpux::core::execution_group_analysis::ExecutorKind;
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.BarrierOptimization";

pub struct BarrierOptimizationPass;

impl Pass for BarrierOptimizationPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/barrier_optimization.cpp (239 l, corpus-scoped over the translated BarrierInfo core)"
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

            // :198 — order with orderByConsumption=true
            order_execution_tasks_and_barriers(module, func, &mut barrier_info, true)?;

            // :210-220 — PWLM_V0_1: the executor set is DMA_NN only
            // (allowOptimizationOfAllQueueTypes is FWLM_V1_PAGES-only)
            let executors = [ExecutorKind::DMA_NN];
            barrier_info.optimize_barriers(module, false, true, &executors);

            // :221 — order with the default orderByConsumption=false
            order_execution_tasks_and_barriers(module, func, &mut barrier_info, false)?;

            // :227-231 — initialize the DMA queues for the producer/
            // consumer pre-optimization before the merge (the
            // reference's own comment: optimizing all queues first can
            // reduce the amount of merging)
            let dma_only: std::collections::BTreeSet<ExecutorKind> =
                [ExecutorKind::DMA_NN].into_iter().collect();
            barrier_info.initialize_task_queue_type_map(&dma_only);
            barrier_info.build_task_queue_type_map(module);

            // :236 — the original wait-barrier map (the merge's
            // transitive-dependency guard)
            let orig_wait_barriers_map = barrier_info.get_wait_barriers_map();

            // :241-243 — the FIFO-implied dependency trim + the
            // explicit-dependency removal + the merge
            barrier_info.remove_redundant_barrier_producers_and_consumers(module, true);
            barrier_info.remove_explicit_dependencies(module);
            merge_barriers(module, &mut barrier_info, &orig_wait_barriers_map)?;

            // :248-256 — the else branch (not FWLM_V1): the second trim
            barrier_info.remove_redundant_barrier_producers_and_consumers(module, true);

            // :257 — the closing order
            order_execution_tasks_and_barriers(module, func, &mut barrier_info, false)?;

            // :268 — verifyControlGraphSplit
            assert!(
                barrier_info.verify_control_graph_split(module),
                "split of control graph is incorrect"
            );
            barrier_info.clear_attributes(module);

            // :270 — postProcessBarrierOps
            post_process_barrier_ops(module, func_block);
        }
        Ok(())
    }
}

/// mergeBarriers (:48-142) — merge barriers whose producer/consumer
/// windows overlap and which canBarriersBeMerged allows, block by
/// control-graph block, barriers pre-sorted by largest producer.
fn merge_barriers(
    ctx: &IrContext,
    barrier_info: &mut BarrierInfo,
    orig_wait_barriers_map: &[crate::vpux::core::barrier_info::TaskSet],
) -> Result<(), PassError> {
    for task_block_index in 0..barrier_info.get_control_graph_block_count() {
        let block_update_barriers =
            barrier_info.get_barriers_for_task_block(task_block_index, true, false, true);
        let num_barriers_in_block = block_update_barriers.len();

        // :70-98 — order the barriers by largest producer (no-producer
        // barriers first, skipped by the merge loop)
        let mut bar_ind_and_max_prod: Vec<(usize, Option<usize>)> = Vec::new();
        let mut num_no_producers = 0;
        for &barrier_ind in &block_update_barriers {
            let producers = barrier_info.get_barrier_producers(barrier_ind).clone();
            let max_producer = if producers.is_empty() {
                num_no_producers += 1;
                None
            } else {
                producers.iter().copied().max()
            };
            bar_ind_and_max_prod.push((barrier_ind, max_producer));
        }
        bar_ind_and_max_prod.sort_by(|(a_idx, a_max), (b_idx, b_max)| match (a_max, b_max) {
            (Some(a), Some(b)) if a != b => a.cmp(&b),
            _ => a_idx.cmp(b_idx),
        });

        // :107-141 — the merge loop
        for ind in num_no_producers..num_barriers_in_block {
            let barrier_ind = bar_ind_and_max_prod[ind].0;
            let mut producers_a = barrier_info.get_barrier_producers(barrier_ind).clone();
            if producers_a.is_empty() {
                continue;
            }
            let mut consumers_a = barrier_info.get_barrier_consumers(barrier_ind).clone();
            if consumers_a.is_empty() {
                continue;
            }
            for next_ind in ind + 1..num_barriers_in_block {
                let next_barrier_ind = bar_ind_and_max_prod[next_ind].0;
                let producers_b = barrier_info.get_barrier_producers(next_barrier_ind).clone();
                if producers_b.is_empty() {
                    continue;
                }
                let consumers_b = barrier_info.get_barrier_consumers(next_barrier_ind).clone();
                if consumers_b.is_empty() {
                    continue;
                }

                // :123-129 — all producers of B after all consumers of A:
                // no lifetime overlap, and (sorted) no later barrier
                // overlaps either
                let max_consumer = consumers_a.iter().copied().max().unwrap();
                let min_producer = producers_b.iter().copied().min().unwrap();
                if min_producer > max_consumer {
                    break;
                }

                if !barrier_info.can_barriers_be_merged(
                    ctx,
                    &producers_a,
                    &consumers_a,
                    &producers_b,
                    &consumers_b,
                    orig_wait_barriers_map,
                ) {
                    continue;
                }

                // :131-136 — merge B into A, reset B
                barrier_info.add_producers(barrier_ind, &producers_b);
                barrier_info.add_consumers(barrier_ind, &consumers_b);
                barrier_info.reset_barrier(next_barrier_ind);
                producers_a.extend(producers_b.iter().copied());
                consumers_a.extend(consumers_b.iter().copied());
            }
        }
    }
    Ok(())
}

/// postProcessBarrierOps (barrier_legalization_utils.cpp:112-135) —
/// erase the unused barriers (the merged-away/reset ones) and move the
/// rest to the top of the block, keeping their relative order.
pub(crate) fn post_process_barrier_ops(ctx: &mut IrContext, func_block: crate::vpux::ir::BlockId) {
    let barrier_ops: Vec<OpId> = ctx
        .block(func_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| {
            ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "DeclareVirtualBarrier"
        })
        .collect();
    let mut prev_barrier: Option<OpId> = None;
    for barrier_op in barrier_ops {
        // remove barriers with no use
        let unused = ctx
            .op(barrier_op)
            .results
            .iter()
            .all(|&r| ctx.value(r).uses.is_empty());
        if unused {
            ctx.erase_op(barrier_op);
            continue;
        }
        // move to the top of the block (after the previous barrier)
        let b = ctx.op(barrier_op).block.expect("barrier in block");
        match prev_barrier {
            Some(prev) => {
                ctx.blocks[b.0 as usize].ops.retain(|&o| o != barrier_op);
                let p = ctx.blocks[b.0 as usize]
                    .ops
                    .iter()
                    .position(|&o| o == prev)
                    .unwrap();
                ctx.blocks[b.0 as usize].ops.insert(p + 1, barrier_op);
            }
            None => {
                ctx.blocks[b.0 as usize].ops.retain(|&o| o != barrier_op);
                ctx.blocks[b.0 as usize].ops.insert(0, barrier_op);
            }
        }
        prev_barrier = Some(barrier_op);
    }
}
