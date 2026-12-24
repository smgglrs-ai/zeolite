//! The VPUIP pipeline builders, pinned 1:1
//! (dialect/VPUIP/transforms/pipelines.cpp). Every member is a
//! translated pass or a LOUD gap (`UntranslatedPass` — running it fails
//! by name, never a silent no-op).
//!
//! - buildAsyncSchedulingPipeline  :23-28 — TRANSLATED (all four members;
//!   see async_scheduling.rs).
//! - buildHardwareAdaptationPipeline :32-49 — the abstract-runtime
//!   lowering (BreakDataFlow, allocs→declarations, async→VPURT.Task,
//!   func args / view ops → declarations).
//! - buildDMAUnrollingPipeline :52-67 — the per-DMA-kind unrolling family.
//! - buildOptimizeCopiesPipeline :71-85 — the copy-optimization set.

use crate::vpux::backend::vpux_ip::async_scheduling::{
    MoveDeclarationsToTopPass, MoveViewOpsIntoAsyncRegionsPass, MoveWaitResultToAsyncBlockArgsPass,
    WrapIntoAsyncRegionsPass,
};
use crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::ConvertAsyncOpsToTasksPass;
use crate::vpux::backend::BackendEntry;
use crate::vpux::ir::IrContext;
use crate::vpux::passes::canonicalizer::CanonicalizerPass;
use crate::vpux::passes::{Pass, PassContext, PassError, UntranslatedPass};

/// The hardware-adaptation canonicalizer — the substrate CanonicalizerPass
/// plus the mlir trivially-dead erasure for the VPURT Pure declaration ops
/// (pipelines.cpp:41-43's own comment: "run canonicalization ... to ensure
/// IR legality").
///
/// WHY a wrapper (wave-11 fidelity fix): mlir's
/// `Operation::isOpTriviallyDead` erases any op whose results are all
/// unused AND which has no side effects — and VPURT's declarations are
/// `Pure` in the reference (DeclareVirtualBarrierOp, VPURT ops.td:128-135;
/// DeclareBufferOp, :69-76). The substrate's local-DCE driver
/// (passes/drivers.rs) whitelists the IE/VPU/const dialect surface only,
/// so a dead DeclareVirtualBarrier survived — the wave-9/10 "unused
/// net-result-exec barrier" residual. In the reference that barrier is
/// created just as unconditionally (convert_async_ops_to_tasks.cpp:60),
/// dies just as unused (the exec's token has no users when the await is
/// on the yielded value), and is ERASED HERE — before AddFinalBarrier
/// (:259), AddStartBarrier (:273) and AssignPhysicalBarriers (:299),
/// which is what keeps the golden's managedBarrier table at 4 entries
/// with the pid geometry 3-2-1-0.
///
/// ConfigureBarrierOp is NOT Pure (ops.td:172-180 — no Pure trait) and is
/// never erased, matching mlir's effect check.
pub struct HardwareAdaptationCanonicalizerPass;

impl Pass for HardwareAdaptationCanonicalizerPass {
    fn name(&self) -> &'static str {
        "mlir.canonicalizer"
    }
    fn reference(&self) -> &'static str {
        "mlir canonicalizer at pipelines.cpp:41-43/:46 — the substrate CanonicalizerPass + the trivially-dead erasure over the VPURT Pure declarations (DeclareVirtualBarrier/DeclareBuffer, ops.td:69-76/128-135; the wave-11 unused-barrier fix)"
    }
    fn run(&mut self, module: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        CanonicalizerPass.run(module, pc)?;
        // the Pure-declaration DCE — erase dead DeclareVirtualBarrier /
        // DeclareBuffer ops (wouldBeTriviallyDead) to a fixpoint
        loop {
            let mut dead: Vec<crate::vpux::ir::OpId> = Vec::new();
            for o in module.walk_block(module.module_block()) {
                let od = module.op(o);
                let pure_decl = od.name.dialect == "VPURT"
                    && (od.name.op == "DeclareVirtualBarrier" || od.name.op == "DeclareBuffer");
                if pure_decl
                    && od.results.iter().all(|&r| module.value(r).uses.is_empty())
                    && od.block.is_some()
                {
                    dead.push(o);
                }
            }
            if dead.is_empty() {
                break;
            }
            for o in dead {
                module.erase_op(o);
            }
        }
        Ok(())
    }
}

/// pipelines.cpp:23-28 `buildAsyncSchedulingPipeline` — all four members
/// translated (async_scheduling.rs).
pub fn build_async_scheduling_pipeline() -> Vec<BackendEntry> {
    vec![
        BackendEntry::Pass(Box::new(MoveDeclarationsToTopPass)), // :24
        BackendEntry::Pass(Box::new(WrapIntoAsyncRegionsPass)),  // :25
        BackendEntry::Pass(Box::new(MoveViewOpsIntoAsyncRegionsPass)), // :26
        BackendEntry::Pass(Box::new(MoveWaitResultToAsyncBlockArgsPass)), // :27
    ]
}

/// pipelines.cpp:32-49 `buildHardwareAdaptationPipeline` — Level 2
/// (Abstract RunTime): bufferized VPUIP → the declaration/task form the
/// blob encodes.
pub fn build_hardware_adaptation_pipeline() -> Vec<BackendEntry> {
    vec![
        // :34 — MILE-43: TRANSLATED (break_data_flow.rs). The layer-op
        // results → output_buff replacement + the ConcatView erase —
        // the precondition the whole declaration world stands on.
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::break_data_flow::BreakDataFlowPass,
        )),
        // :36 — MILE-43: TRANSLATED
        // (convert_allocations_to_declarations.rs): StaticAlloc →
        // DeclareBuffer (the .td:44/:53 patterns).
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::convert_allocations_to_declarations::ConvertAllocationsToDeclarationsPass,
        )),
        gap(
            "VPUIP.LinearizeCallOps",
            "dialect/VPUIP/transforms/passes/linearize_call_ops.cpp",
            6,
        ),
        // :38-39 — TRANSLATED (wave 6). Wave 9 note: BreakDataFlow and
        // ConvertAllocationsToDeclarations before it are now
        // TRANSLATED too (MILE-43) — the reference's own order.
        BackendEntry::Pass(Box::new(ConvertAsyncOpsToTasksPass)),
        // :41-43 — canonicalize BEFORE the declaration insertion (the
        // boundary casts on function outputs must fold first — the
        // reference's own comment). The WAVE-11 form: the substrate
        // canonicalizer + the trivially-dead erasure over the VPURT Pure
        // declarations — the dead net-result-exec DeclareVirtualBarrier
        // (created unconditionally by convert_async_ops_to_tasks.cpp:60,
        // unused because the exec token has no users) is erased HERE in
        // the reference, before AddFinalBarrier/AddStartBarrier/
        // AssignPhysicalBarriers — the erasure that keeps the golden's
        // managedBarrier table at 4 entries (see the pass's module doc).
        BackendEntry::Pass(Box::new(HardwareAdaptationCanonicalizerPass)),
        // :44 — MILE-43: TRANSLATED
        // (convert_func_args_to_declarations.rs): the net func's block
        // args → NetworkInput/NetworkOutput declarations.
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::convert_func_args_to_declarations::ConvertFuncArgsToDeclarationsPass,
        )),
        // :45 — MILE-43: TRANSLATED
        // (convert_view_ops_to_declarations.rs): THE view→declaration
        // world (the (j.47) root — the reference's post-BT54 graph
        // carries ZERO view ops outside SW kernels).
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::convert_view_ops_to_declarations::ConvertViewOpsToDeclarationsPass,
        )),
        BackendEntry::Pass(Box::new(HardwareAdaptationCanonicalizerPass)),
        BackendEntry::Pass(Box::new(MoveDeclarationsToTopPass)), // Core, :47
    ]
}

/// pipelines.cpp:52-67 `buildDMAUnrollingPipeline`.
pub fn build_dma_unrolling_pipeline() -> Vec<BackendEntry> {
    vec![
        gap(
            "VPUIP.UnrollDMAAnalysis",
            "dialect/VPUIP/transforms/passes/unroll_dma_analysis.cpp",
            6,
        ),
        gap(
            "VPUIP.UnrollDepthToSpaceDMA",
            "dialect/VPUIP/transforms/passes/unroll_depth_to_space_dma.cpp",
            6,
        ),
        gap(
            "VPUIP.UnrollSpaceToDepthDMA",
            "dialect/VPUIP/transforms/passes/unroll_space_to_depth_dma.cpp",
            6,
        ),
        gap(
            "VPUIP.UnrollPermuteDMA",
            "dialect/VPUIP/transforms/passes/unroll_permute_dma.cpp",
            6,
        ),
        gap(
            "VPUIP.UnrollUpsamplingDMA",
            "dialect/VPUIP/transforms/passes/unroll_upsampling_dma.cpp",
            6,
        ),
        // LFM ROUND 21: UnrollExpandDMA TRANSLATED — the ExpandDMA
        // descriptor/port stamping (BT3's product's downstream; the
        // UnrollDMAAnalysis gate + the SingleCluster arm)
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::unroll_expand_dma::UnrollExpandDMAPass,
        )),
        gap(
            "VPUIP.UnrollPerAxisTileDMA",
            "dialect/VPUIP/transforms/passes/unroll_per_axis_tile_dma.cpp",
            6,
        ),
        gap(
            "VPUIP.UnrollGatherDMA",
            "dialect/VPUIP/transforms/passes/unroll_gather_dma.cpp",
            6,
        ),
        gap(
            "VPUIP.InvalidateUnrollDMAAnalysis",
            "dialect/VPUIP/transforms/passes/unroll_dma_analysis.cpp",
            6,
        ),
    ]
}

/// pipelines.cpp:71-85 `buildOptimizeCopiesPipeline`. `enable_ops_as_dma`
/// gates the OptimizeTileOpAsNNDMA member (:82-84); the default is TRUE
/// (DefaultHWOptionsDialectBase.enableOpsAsDMA init(true),
/// include/vpux/compiler/dialect/VPUIP/transforms/passes.hpp:222-225).
pub fn build_optimize_copies_pipeline(enable_ops_as_dma: bool) -> Vec<BackendEntry> {
    let mut v = vec![
        // :72 — OptimizeCopies (TRANSLATED, stage27-m4fin:
        // CopyOpSequence + RemoveUnusedCopyOp, the corpus result-chain
        // patterns — the scratch-copy ladder the view moves leave
        // behind folds to the golden's single result Copy)
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::optimize_copies::OptimizeCopiesPass,
        )),
        // :75 — OptimizeConcatViewCopies (TRANSLATED, LFM round 20 — THE
        // 2→5 WINDOWING: the (j.36b) md5 no-op was the DS graph only;
        // the LFM graph's own LOG_TRACE shows 16 firings, all the
        // OptimizeDDR2DDRCopyInputsOfConcatView SubView-and-Copy-Users
        // arm at the FFN-gating `.as_scaleshift` concats — the
        // [8192,16,1,1] DDR staging rebuilt as the per-tile
        // [2048,16,1,1] CMX concats with the windowed pad consts)
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::optimize_concat_view_copies::OptimizeConcatViewCopiesPass,
        )),
        // pipelines.cpp:77 — FuseDDRCopiesIntoConcats (TRANSLATED, the
        // mile-31 (b) round: the DDR2DDR-copy pair into a concat fuses
        // to one copy reading the inner copy's input; corpus no-op —
        // the byte gates arbitrate; the LLM arbiter is the reference's
        // own two-section member-boundary dump ds31-fdc-sections.ir)
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::fuse_ddr_copies_into_concats::FuseDDRCopiesIntoConcatsPass,
        )),
        // ZDEC10 RECONCILE: TRANSLATED — the
        // parallel-copy sibling fusion (the zdec2 8-vs-2 cos/sin
        // copy owner: the reference's 197_664→665 dump dedups the
        // four RoPE ops' cos/sin DDR→CMX copies to the two shared
        // root buffers; OptimizeDMACopies itself is a no-op there)
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::optimize_parallel_copies::OptimizeParallelCopiesPass,
        )),
        // pipelines.cpp:76 — OptimizeSubviewCopies (TRANSLATED,
        // mile-31: the channel-slicing SubView moves after the
        // Copy into CMX; the LLM arbiter = the reference's own
        // member-boundary dumps — Copy -364 = 336 child copies + 28
        // parent copies, 336 subviews DDR->CMX, alloc/subview totals
        // unchanged; corpus no-op, the byte gates arbitrate)
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::optimize_subview_copies::OptimizeSubviewCopiesPass,
        )),
        // :78 — TRANSLATED (fin): the copy-fusion family
        // member that folds the pre-fusion output chain — the ncebuf
        // +1-barrier owner (the copy-back's output_buff is
        // redirected to the net-result block arg, the last copy and
        // the scratch alloc die before the async/barrier machinery
        // runs later in the tail)
        BackendEntry::Pass(Box::new(
            crate::vpux::backend::vpux_ip::fuse_last_copy::FuseLastCopyPass,
        )),
    ];
    if enable_ops_as_dma {
        v.push(gap(
            "VPUIP.OptimizeTileOpAsNNDMA",
            "dialect/VPUIP/transforms/passes/optimize_tile_op_as_nn_dma.cpp",
            6,
        ));
    }
    v
}

fn gap(id: &'static str, citation: &'static str, wave: u32) -> BackendEntry {
    BackendEntry::Gap(UntranslatedPass { id, citation, wave })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_scheduling_pipeline_is_pinned() {
        // pipelines.cpp:23-28 — exactly these four, in order, translated.
        let names: Vec<&str> = build_async_scheduling_pipeline()
            .iter()
            .map(|e| e.name())
            .collect();
        assert_eq!(
            names,
            vec![
                "Core.MoveDeclarationsToTop",
                "VPUIP.WrapIntoAsyncRegions",
                "VPUIP.MoveViewOpsIntoAsyncRegions",
                "VPUIP.MoveWaitResultToAsyncBlockArgs",
            ]
        );
    }

    #[test]
    fn hardware_adaptation_pipeline_is_pinned() {
        // pipelines.cpp:32-49 — 9 members, canonicalizer at :39 and :46,
        // MoveDeclarationsToTop closing (:47 → Core pass, :23-28 shows the
        // Core namespace).
        let names: Vec<&str> = build_hardware_adaptation_pipeline()
            .iter()
            .map(|e| e.name())
            .collect();
        assert_eq!(
            names,
            vec![
                "VPUIP.BreakDataFlow",
                "VPUIP.ConvertAllocationsToDeclarations",
                "VPUIP.LinearizeCallOps",
                "VPUIP.ConvertAsyncOpsToTasks",
                "mlir.canonicalizer",
                "VPUIP.ConvertFuncArgsToDeclarations",
                "VPUIP.ConvertViewOpsToDeclarations",
                "mlir.canonicalizer",
                "Core.MoveDeclarationsToTop",
            ]
        );
    }

    #[test]
    fn dma_unrolling_pipeline_is_pinned() {
        let names: Vec<&str> = build_dma_unrolling_pipeline()
            .iter()
            .map(|e| e.name())
            .collect();
        assert_eq!(names.len(), 9);
        assert_eq!(names[0], "VPUIP.UnrollDMAAnalysis");
        assert_eq!(*names.last().unwrap(), "VPUIP.InvalidateUnrollDMAAnalysis");
    }

    #[test]
    fn optimize_copies_gates_tile_as_nn_dma_on_the_default() {
        // passes.hpp:222-225 — enableOpsAsDMA defaults TRUE
        assert_eq!(build_optimize_copies_pipeline(true).len(), 7);
        assert_eq!(build_optimize_copies_pipeline(false).len(), 6);
    }
}
