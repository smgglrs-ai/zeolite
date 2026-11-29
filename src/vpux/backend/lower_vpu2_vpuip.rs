//! `buildLowerVPU2VPUIPPipeline` — pinned 1:1
//! (conversion/pipelines.cpp:38-58). This is the VPU→VPUIP boundary:
//! the bufferization pass set whose type-conversion patterns ARE the
//! VPU→VPUIP op conversions, plus the bounded-buffer/net-result alloc
//! and copy insertion at function boundaries.
//!
//! Pinned order (pipelines.cpp:38-58):
//!   [enableInPlaceBufferization] InPlaceBufferizationAnalyze   — OFF by
//!       default (core/pipelines_options.hpp:276-280 init(false))
//!   1. OneShotBufferizeVPU2VPUIP
//!   2. VPUIP.UngroupBoundedBuffersAsFuncArgs
//!   3. VPUIP.ConvertDynamicMemrefsToBoundedBuffers
//!   4. AddBuffersForNetResults (useMemrefForHostFunctionBufferization
//!      defaults false — core/pipelines_options.hpp:288)
//!   5. mlir.canonicalizer  (the :47-51 comment: memory-effects-based
//!      canonicalization is UB before the output buffers are operands)
//!   6. VPUIP.UngroupBoundedBuffers
//!   7. mlir.canonicalizer
//!
//! THE OP-CONVERSION DECOMPOSITION (the mission's item 1c): the VPU→VPUIP
//! op conversions do NOT live in a ConvertVPU2VPUIP pattern set — they
//! are the bufferization type converters' legality/rewrite interfaces:
//!
//! | VPU op (post wave-5) | VPUIP form | pattern source |
//! |---|---|---|
//! | VPU.NCEConvolution / NCECompressConvolution / NCEMatMul / NCEEltwise / NCEPermute / NCEMaxPool / NCEAveragePool | VPUIP.NCEClusterTask (body: DPUTask variants + PPETask; weight-table + PPE + sparsity attrs) | conversion/passes/VPU2VPUIP/bufferize_vpu_nce_ops_interface.cpp (1,244 l) |
//! | VPU.Copy / VPU.Broadcast / VPU.Expand / VPU.SpatialNdCollection... | VPUIP.Copy / NNDMA / DMA classes | conversion/passes/VPU2VPUIP/bufferize_vpu_ops_interface.cpp (932 l) |
//! | VPU.ShapeCast / Reshape / AffineReshape / SubView / ConcatView / PermuteCast / QuantizeCast / StaticAlloc / View | VPUIP view ops (ShapeCast, GenericReshape, SubView, ConcatView, PermuteCast, QuantizeCast, StaticAlloc, View) | conversion/passes/VPU2VPUIP/bufferize_tensor_slice_ops_interface.cpp (544 l) |
//! | VPU.SW ops (SoftMax, activation, eltwise on SW) | VPUIP.SW.Kernel (SwKernelRun body) | conversion/passes/VPU2VPUIP/bufferize_sw_ops_interface.cpp (558 l) |
//! | func.func / func.return boundaries | memref args/returns + the alloc/copy insertion | conversion/passes/VPU2VPUIP/bufferize_func_and_return.cpp (71 l) + add_buffers_for_net_results.cpp (116 l) |
//!
//! All of it is loud gaps in this session — the bufferization substrate
//! (memref types + the one-shot bufferize driver) is the recorded
//! prerequisite, and none of the corpus entries can REACH this pipeline
//! until the wave-5 arch40xx VPU DefaultHW pipeline (buildVPUPipeline,
//! 50+ members) is translated.

use crate::vpux::backend::BackendEntry;
use crate::vpux::passes::canonicalizer::CanonicalizerPass;
use crate::vpux::passes::UntranslatedPass;

fn gap(id: &'static str, citation: &'static str) -> BackendEntry {
    BackendEntry::Gap(UntranslatedPass {
        id,
        citation,
        wave: 6,
    })
}

/// conversion/pipelines.cpp:38-58, with the option-gated member
/// InPlaceBufferizationAnalyze resolved OFF (the default —
/// core/pipelines_options.hpp:276-280).
pub fn build_lower_vpu2_vpuip_pipeline() -> Vec<BackendEntry> {
    vec![
        gap(
            "OneShotBufferizeVPU2VPUIP",
            "conversion/passes/VPU2VPUIP/one_shot_bufferize_VPU_to_VPUIP.cpp (61 l) + the bufferize_*_interface pattern sets (3,735 l total — see the module ledger)",
        ),
        gap(
            "VPUIP.UngroupBoundedBuffersAsFuncArgs",
            "dialect/VPUIP/transforms/passes/ungroup_bounded_buffers_as_func_args.cpp",
        ),
        gap(
            "VPUIP.ConvertDynamicMemrefsToBoundedBuffers",
            "dialect/VPUIP/transforms/passes/convert_dynamic_memrefs_to_bounded_buffers.cpp",
        ),
        gap(
            "AddBuffersForNetResults",
            "conversion/passes/VPU2VPUIP/add_buffers_for_net_results.cpp (116 l) + bufferize_func_and_return.cpp (71 l — updateFuncBoundariesForNetResults/updateCallsForNetResults)",
        ),
        BackendEntry::Pass(Box::new(CanonicalizerPass)), // :52
        gap(
            "VPUIP.UngroupBoundedBuffers",
            "dialect/VPUIP/transforms/passes/ungroup_bounded_buffers.cpp",
        ),
        BackendEntry::Pass(Box::new(CanonicalizerPass)), // :57
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_vpu2_vpuip_pipeline_is_pinned() {
        let names: Vec<&str> = build_lower_vpu2_vpuip_pipeline()
            .iter()
            .map(|e| e.name())
            .collect();
        assert_eq!(
            names,
            vec![
                "OneShotBufferizeVPU2VPUIP",
                "VPUIP.UngroupBoundedBuffersAsFuncArgs",
                "VPUIP.ConvertDynamicMemrefsToBoundedBuffers",
                "AddBuffersForNetResults",
                "mlir.canonicalizer",
                "VPUIP.UngroupBoundedBuffers",
                "mlir.canonicalizer",
            ]
        );
    }

    #[test]
    fn in_place_bufferization_is_off_by_default() {
        // core/pipelines_options.hpp:276-280 — the option-gated FIRST
        // member is not in the pinned list because the default is false.
        let names: Vec<&str> = build_lower_vpu2_vpuip_pipeline()
            .iter()
            .map(|e| e.name())
            .collect();
        assert!(!names.contains(&"InPlaceBufferizationAnalyze"));
    }

    #[test]
    fn the_op_conversion_decomposition_is_recorded() {
        // the bufferization pattern-set citations exist in the ledger:
        // every entry of build_lower_vpu2_vpuip_pipeline names its file.
        for e in build_lower_vpu2_vpuip_pipeline() {
            if let BackendEntry::Gap(g) = e {
                assert!(g.citation.contains(".cpp"), "{}", g.id);
            }
        }
    }
}
