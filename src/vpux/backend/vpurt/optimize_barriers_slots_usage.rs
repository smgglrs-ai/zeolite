//! OptimizeBarriersSlotsUsage — translated 1:1 (corpus-scoped) from
//! npu_compiler `src/vpux_compiler/src/dialect/VPURT/transforms/passes/
//! optimize_barriers_slots_usage.cpp` (58 l).
//!
//! The barrier-config post-pass: drop redundant barrier producers /
//! consumers (the transitive-dependency analysis over the task control
//! map — BarrierInfo::removeRedundantBarrierProducersAndConsumers,
//! translated wave 3/20), write the result back into the IR, and run
//! the two closing verifies.
//!
//! Corpus judgments (cited):
//! - `verifyBarrierSlots` (barrier_legalization_utils.cpp:138-145) =
//!   BarrierSimulator::checkProducerAndConsumerCount over the
//!   POST-rewrite IR — the ConfigureBarrier form parses in the
//!   simulator's static arm.
//! - `countIndependentTaskExecutors` (:147-157) = dmaPorts x channels
//!   + tiles x (dpu + shave executors per tile) — the QueueConfig
//!   numbers for the 1-tile NPU4000 descriptor (1 port, 2 channels,
//!   1 DPU + 2 SHAVE_ACT per tile).

use crate::vpux::core::barrier_info::{BarrierInfo, QueueConfig};
use crate::vpux::core::barrier_simulator::BarrierSimulator;
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPURT.OptimizeBarriersSlotsUsage";

/// ZEOLITE_DEBUG_OBSU — the round-10 probe (read-only, zero
/// behavior): the per-barrier PRE/POST producer+consumer state and
/// the findRedundantDependencies scan evidence (TaskSet iteration
/// order vs the reference's explicit llvm::sort), compared against
/// the reference's own barrier-info LOG_TRACE
/// (q10-ref-obsu.log) by scripts/q10-obsu-trace-diff.py.
pub(crate) fn obsu_probe(line: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("ZEOLITE_DEBUG_OBSU").is_ok()) {
        eprintln!("[obsu] {line}");
    }
}

/// scopes the barrier_info probe lines to THIS pass (the removal
/// helpers are shared with BarrierOptimization — the reference logs
/// both through the same barrier-info logger; ours tags by caller).
thread_local! {
    pub(crate) static OBSU_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn obsu_active() -> bool {
    OBSU_ACTIVE.with(|f| f.get())
}

/// ZEOLITE_DEBUG_OBSU — the shared edge-state dump (PRE/POST + the
/// upstream brackets: the split entry, the legalizer entry).
pub(crate) fn obsu_dump_edges(tag: &str, barrier_info: &BarrierInfo) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("ZEOLITE_DEBUG_OBSU").is_ok()) {
        for b in 0..barrier_info.get_num_of_barrier_ops() {
            let mut p: Vec<usize> = barrier_info
                .get_barrier_producers(b)
                .iter()
                .copied()
                .collect();
            let mut c: Vec<usize> = barrier_info
                .get_barrier_consumers(b)
                .iter()
                .copied()
                .collect();
            p.sort_unstable();
            c.sort_unstable();
            obsu_probe(&format!("{tag} bar {b} P {p:?} C {c:?}"));
        }
    }
}

/// barrier_legalization_utils.cpp:147-157.
pub fn count_independent_task_executors(config: &QueueConfig) -> usize {
    let dma_channels = 2; // getDMAChannelsWithIndependentLinkAgents(NPU40XX) = {DDR, CMX}
    let num_dpu_per_tile = 1;
    let num_shave_per_tile = config.shave_executors_per_tile;
    config.dma_port_num * dma_channels
        + config.num_tiles as usize * (num_dpu_per_tile + num_shave_per_tile)
}

pub struct OptimizeBarriersSlotsUsagePass;

impl Pass for OptimizeBarriersSlotsUsagePass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPURT/transforms/passes/optimize_barriers_slots_usage.cpp (over core/barrier_info.rs removeRedundantBarrierProducersAndConsumers + core/barrier_simulator.rs)"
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
                    && (module.op(o).name.op == "ConfigureBarrier"
                        || module.op(o).name.op == "DeclareVirtualBarrier")
            });
            if !has_barriers {
                continue;
            }

            let mut barrier_info = BarrierInfo::new(module, func);
            barrier_info.build_task_queue_type_map(module);

            // ZEOLITE_DEBUG_OBSU — the PRE state (the OBSU input; the
            // reference's own build trace under the pass marker)
            obsu_dump_edges("PRE", &barrier_info);
            OBSU_ACTIVE.with(|f| f.set(true));

            // :42-44 — the redundant producer/consumer removal (the
            // task FIFO dependency considered)
            barrier_info.remove_redundant_barrier_producers_and_consumers(module, true);

            // ZEOLITE_DEBUG_OBSU — the POST state (the OBSU output;
            // the reference's next build carries it)
            obsu_dump_edges("POST", &barrier_info);
            OBSU_ACTIVE.with(|f| f.set(false));

            barrier_info.update_ir(module);
            barrier_info.clear_attributes(module);

            // :46-47 — verifyBarrierSlots: the producer/consumer count
            // check over the post-rewrite IR
            let sim = BarrierSimulator::new(
                module,
                func_block,
                16 * config.num_tiles,
                config.barrier_max_slot_count as i64,
                2 * config.dma_port_num,
            );
            sim.check_producer_and_consumer_count()
                .map_err(|e| PassError {
                    pass: PASS,
                    message: format!("Barrier slot count check failed: {e}"),
                })?;

            // :48-50 — verifyBarriersUsersCount
            let max_users = count_independent_task_executors(&config);
            if !barrier_info.verify_barriers_users_count(max_users) {
                return Err(PassError {
                    pass: PASS,
                    message: "Encountered unexpected number of barrier users".into(),
                });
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

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The m4 barrier config (post-AssignPhysicalBarriers form): the
    /// pass runs clean — no redundant producers/consumers on the
    /// chain-shaped graph, both verifies pass.
    #[test]
    fn the_m4_config_passes_clean() {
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
            let mk = |b: &mut OpBuilder| {
                let op = b.create(
                    OpName::new("VPURT", "ConfigureBarrier"),
                    vec![],
                    vec![barrier_ty()],
                    body,
                );
                b.ctx().set_attr(
                    op,
                    "wlmPage",
                    Attribute::Int {
                        value: 0,
                        width: 32,
                    },
                );
                op
            };
            let c0 = mk(&mut b);
            let c1 = mk(&mut b);
            let c2 = mk(&mut b);
            let c3 = mk(&mut b);
            for (i, &c) in [c0, c1, c2, c3].iter().enumerate() {
                b.ctx().set_attr(
                    c,
                    "id",
                    Attribute::Int {
                        value: (3 - i as i64),
                        width: 64,
                    },
                );
            }
            b.ctx().set_attr(c3, "isFinalBarrier", Attribute::Unit);
            let c0v = b.ctx().op(c0).results[0];
            let c1v = b.ctx().op(c1).results[0];
            let c2v = b.ctx().op(c2).results[0];
            let c3v = b.ctx().op(c3).results[0];

            let (t0, t0b) =
                b.create_with_body(OpName::new("VPURT", "Task"), vec![c0v], vec![], body);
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
                vec![c0v, c1v, c2v],
                vec![],
                body,
            );
            b.create(OpName::new("VPUIP", "SW.Kernel"), vec![], vec![], t1b);
            b.ctx()
                .set_attr(t1, "operandSegmentSizes", Attribute::IntArray(vec![1, 2]));

            let (t2, t2b) = b.create_with_body(
                OpName::new("VPURT", "Task"),
                vec![c1v, c2v, c3v],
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

        OptimizeBarriersSlotsUsagePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
    }
}
