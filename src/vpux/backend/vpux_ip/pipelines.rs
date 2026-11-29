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
use crate::vpux::passes::canonicalizer::CanonicalizerPass;
use crate::vpux::passes::UntranslatedPass;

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
        gap(
            "VPUIP.BreakDataFlow",
            "dialect/VPUIP/transforms/passes/break_data_flow.cpp",
            6,
        ),
        gap(
            "VPUIP.ConvertAllocationsToDeclarations",
            "dialect/VPUIP/transforms/passes/convert_allocations_to_declarations.cpp",
            6,
        ),
        gap(
            "VPUIP.LinearizeCallOps",
            "dialect/VPUIP/transforms/passes/linearize_call_ops.cpp",
            6,
        ),
        // :36 — TRANSLATED (wave 6). Wave 9 note: the two loud members
        // before it (BreakDataFlow, ConvertAllocationsToDeclarations)
        // are SKIPPED by the tail runner — the translated
        // ConvertAsyncOpsToTasks runs on the alloc form, exactly the
        // wave-8 chain's proven shape.
        BackendEntry::Pass(Box::new(ConvertAsyncOpsToTasksPass)),
        // :38-39 — canonicalize BEFORE the declaration insertion (the
        // boundary casts on function outputs must fold first — the
        // reference's own comment)
        BackendEntry::Pass(Box::new(CanonicalizerPass)),
        gap(
            "VPUIP.ConvertFuncArgsToDeclarations",
            "dialect/VPUIP/transforms/passes/convert_func_args_to_declarations.cpp",
            6,
        ),
        gap(
            "VPUIP.ConvertViewOpsToDeclarations",
            "dialect/VPUIP/transforms/passes/convert_view_ops_to_declarations.cpp",
            6,
        ),
        BackendEntry::Pass(Box::new(CanonicalizerPass)),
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
        gap(
            "VPUIP.UnrollExpandDMA",
            "dialect/VPUIP/transforms/passes/unroll_expand_dma.cpp",
            6,
        ),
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
        gap(
            "VPUIP.OptimizeCopies",
            "dialect/VPUIP/transforms/passes/optimize_copies.cpp",
            6,
        ),
        gap(
            "VPUIP.OptimizeConcatViewCopies",
            "dialect/VPUIP/transforms/passes/optimize_concat_view_copies.cpp",
            6,
        ),
        gap(
            "VPUIP.FuseDDRCopiesIntoConcats",
            "dialect/VPUIP/transforms/passes/fuse_ddr_copies_into_concats.cpp",
            6,
        ),
        gap(
            "VPUIP.OptimizeParallelCopies",
            "dialect/VPUIP/transforms/passes/optimize_parallel_copies.cpp",
            6,
        ),
        gap(
            "VPUIP.OptimizeSubviewCopies",
            "dialect/VPUIP/transforms/passes/optimize_subview_copies.cpp",
            6,
        ),
        gap(
            "VPUIP.FuseLastCopy",
            "dialect/VPUIP/transforms/passes/fuse_last_copy.cpp",
            6,
        ),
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
