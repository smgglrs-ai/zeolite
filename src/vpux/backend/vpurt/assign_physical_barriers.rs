//! AssignPhysicalBarriers — translated 1:1 (corpus-scoped) from
//! npu_compiler `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! assign_physical_barriers.cpp` (143 l) over the translated
//! `BarrierSimulator` (core/barrier_simulator.rs).
//!
//! THE program.managedBarrier OWNER: every DeclareVirtualBarrier is
//! rewritten into a ConfigureBarrier carrying the PHYSICAL barrier id
//! the simulation assigned. Under the golden config (NPU40XX + the
//! PWLM_V0_1 workload mode) the pass takes
//! `simulateBarriersForWlmPageApproach` with partialWlmEnabled=true —
//! the reversed within-page PID assignment — which reproduces the
//! golden blobs' managedBarrier tables EXACTLY (zattn-m4 and
//! zattn-rope: 4 barriers, real_id 3-2-1-0, bar[0] the enqueue
//! barrier, bar[3] the final; pinned at the wave-10 gate).
//!
//! Config judgments (cited):
//! - `VPUIP::getNumAvailableBarriers` = barriersPerTile(16,
//!   attributes.cpp:53-55 MAX_BARRIERS_PER_TILE_16) x getNumTilesUsed
//!   (1 — the 1-tile oracle descriptor).
//! - `getBarrierMaxSlotCount` = 256 (BARR_MAX_SLOT_COUNT over
//!   arch37xx::PerBarrierSlotConstraint maxBarrierUsersCount).
//! - `getNumberOfIndependentDmaQueues` = 2 x dmaPorts (utils.cpp:139-
//!   153; VPU4+ dedicates a link agent per channel).
//! - the wlmFlag branch: NPU40XX is not VPUX3XXX → wlmFlag = true →
//!   the producer-count checks are SKIPPED (they run only in the
//!   !wlmFlag arm, :112-120) and the WLM page approach is taken.
//! - partialWlmEnabled: workloadManagementMode = PWLM_V0_1 (the
//!   DefaultHW option resolution) != FWLM_V1_PAGES → true.

use crate::vpux::core::barrier_info::QueueConfig;
use crate::vpux::core::barrier_simulator::BarrierSimulator;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.AssignPhysicalBarriers";

/// The number of independent DMA FIFO queues the simulator tracks
/// (utils.cpp:139-153).
pub fn num_independent_dma_queues(config: &QueueConfig) -> usize {
    2 * config.dma_port_num
}

pub struct AssignPhysicalBarriersPass;

impl Pass for AssignPhysicalBarriersPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/assign_physical_barriers.cpp + dialect/VPURT/interfaces/barrier_simulator.cpp (translated: core/barrier_simulator.rs)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let config = QueueConfig::default();
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let func_block = module.region(module.op(func).regions[0]).blocks[0];
            let has_barriers = module.block(func_block).ops.iter().any(|&o| {
                module.op(o).name.dialect == "VPURT"
                    && module.op(o).name.op == "DeclareVirtualBarrier"
            });
            if !has_barriers {
                continue;
            }

            let num_barriers = 16 * config.num_tiles; // getNumAvailableBarriers (16/tile x 1 tile)
            let mut sim = BarrierSimulator::new(
                module,
                func_block,
                num_barriers,
                config.barrier_max_slot_count as i64,
                num_independent_dma_queues(&config),
            );

            // :104-106 — static barriers need no assignment
            if !sim.is_dynamic_barriers() {
                continue;
            }

            // the wlmFlag branch (:108-133): NPU40XX -> the WLM page
            // approach with partial WLM enabled (PWLM_V0_1)
            sim.simulate_barriers_for_wlm_page_approach(num_barriers, true)
                .map_err(|e| PassError {
                    pass: PASS,
                    message: format!("Barrier simulation (with WLM page) failed: {e}"),
                })?;
            sim.link_next_ids();

            // VirtualBarrierRewrite (:43-65): DeclareVirtualBarrier ->
            // ConfigureBarrier(id = realId, isFinalBarrier, isStartBarrier,
            // wlmPage)
            let barrier_ops: Vec<OpId> = module
                .block(func_block)
                .ops
                .iter()
                .copied()
                .filter(|&o| {
                    module.op(o).name.dialect == "VPURT"
                        && module.op(o).name.op == "DeclareVirtualBarrier"
                })
                .collect();
            for (vid, &barrier_op) in barrier_ops.iter().enumerate() {
                let real_id = sim.config_at(vid).real_id;
                let barrier_val = module.op(barrier_op).results[0];
                let ty = module.value_type(barrier_val).clone();
                let configure = crate::vpux::ir::create_op_at(
                    module,
                    OpName::new("VPURT", "ConfigureBarrier"),
                    vec![],
                    vec![ty],
                    module.op(barrier_op).loc.clone(),
                    crate::vpux::ir::InsertPos::Before(barrier_op),
                );
                module.set_attr(
                    configure,
                    "id",
                    Attribute::Int {
                        value: real_id,
                        width: 64,
                    },
                );
                // the UnitProps + the wlmPage attr carry over
                if let Some(attr) = module.get_attr(barrier_op, "isFinalBarrier").cloned() {
                    module.set_attr(configure, "isFinalBarrier", attr);
                }
                if let Some(attr) = module.get_attr(barrier_op, "isStartBarrier").cloned() {
                    module.set_attr(configure, "isStartBarrier", attr);
                }
                if let Some(attr) = module.get_attr(barrier_op, "wlmPage").cloned() {
                    module.set_attr(configure, "wlmPage", attr);
                }
                let new_val = module.op(configure).results[0];
                module.replace_all_uses_with(barrier_val, new_val);
                module.erase_op(barrier_op);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, ValueDef};

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The m4/rope shape (both goldens carry the IDENTICAL
    /// managedBarrier table): 3 tasks, 4 page-0 barriers, the last
    /// final. After the pass: 4 ConfigureBarriers with ids 3-2-1-0 —
    /// the golden's table.
    #[test]
    fn the_barrier_config_matches_the_golden_table() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        {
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
            let b2 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let b3 = b.create(
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            b.ctx().set_attr(b3, "isFinalBarrier", Attribute::Unit);
            for &bar in &[b0, b1, b2, b3] {
                b.ctx().set_attr(
                    bar,
                    "wlmPage",
                    Attribute::Int {
                        value: 0,
                        width: 32,
                    },
                );
            }
            let b0v = b.ctx().op(b0).results[0];
            let b1v = b.ctx().op(b1).results[0];
            let b2v = b.ctx().op(b2).results[0];
            let b3v = b.ctx().op(b3).results[0];

            let (t0, t0b) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![b0v], vec![], body);
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_input, net_input],
                vec![buf(512)],
                t0b,
            );
            b.ctx()
                .set_attr(t0, "operandSegmentSizes", Attribute::IntArray(vec![0, 1]));

            let (t1, t1b) = b.create_with_body(
                OpName::new("VPURT", "Task"),
                vec![b0v, b1v, b2v],
                vec![],
                body,
            );
            b.create(OpName::new("VPUIP", "SW.Kernel"), vec![], vec![], t1b);
            b.ctx()
                .set_attr(t1, "operandSegmentSizes", Attribute::IntArray(vec![1, 2]));

            let (t2, t2b) = b.create_with_body(
                OpName::new("VPURT", "Task"),
                vec![b1v, b2v, b3v],
                vec![],
                body,
            );
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_result, net_result],
                vec![buf(32)],
                t2b,
            );
            b.ctx()
                .set_attr(t2, "operandSegmentSizes", Attribute::IntArray(vec![2, 1]));
        }

        AssignPhysicalBarriersPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // 4 ConfigureBarriers with the golden's ids 3-2-1-0 (VID
        // order), the final attr on the last, the pages carried over
        let configs: Vec<OpId> = ctx
            .block(body)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "ConfigureBarrier")
            .collect();
        assert_eq!(configs.len(), 4);
        let ids: Vec<i64> = configs
            .iter()
            .map(|&o| ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap())
            .collect();
        assert_eq!(ids, vec![3, 2, 1, 0]);
        assert!(ctx.get_attr(configs[3], "isFinalBarrier").is_some());
        for &o in &configs {
            assert_eq!(ctx.get_attr(o, "wlmPage").and_then(|a| a.as_int()), Some(0));
        }
        // the tasks' barrier operands now read the ConfigureBarrier
        // results (the RAUW)
        for op in ctx.walk_block(body) {
            if ctx.op(op).name.op == "Task" {
                for &operand in &ctx.op(op).operands {
                    assert!(matches!(ctx.value(operand).def, ValueDef::OpResult { .. }));
                }
            }
        }
        // no DeclareVirtualBarrier remains
        assert!(ctx
            .block(body)
            .ops
            .iter()
            .all(|&o| ctx.op(o).name.op != "DeclareVirtualBarrier"));
    }
}
