//! `buildLowerVPU2VPUIPPipeline` — pinned 1:1
//! (conversion/pipelines.cpp:38-58). This is the VPU→VPUIP boundary:
//! the bufferization pass set whose type-conversion patterns ARE the
//! VPU→VPUIP op conversions, plus the bounded-buffer/net-result alloc
//! and copy insertion at function boundaries.
//!
//! Pinned order (pipelines.cpp:38-58):
//!   [enableInPlaceBufferization] InPlaceBufferizationAnalyze   — OFF by
//!       default (core/pipelines_options.hpp:276-280 init(false))
//!   1. OneShotBufferizeVPU2VPUIP          — TRANSLATED (this module)
//!   2. VPUIP.UngroupBoundedBuffersAsFuncArgs — GAP
//!   3. VPUIP.ConvertDynamicMemrefsToBoundedBuffers — GAP
//!   4. AddBuffersForNetResults             — TRANSLATED (this module)
//!   5. mlir.canonicalizer                  — the :47-51 comment slot
//!   6. VPUIP.UngroupBoundedBuffers         — GAP
//!   7. mlir.canonicalizer
//!
//! THE OP-CONVERSION DECOMPOSITION (the wave-6 finding, now landed):
//! the VPU→VPUIP op conversions live INSIDE OneShotBufferizeVPU2VPUIP's
//! bufferizable-op models — [`one_shot_bufferize`] is the driver and
//! the dispatch table; [`sw_kernel`] carries the SW-layer path
//! (VPUIP.SW.Kernel + the @VPU.SW module + SwKernelRun + the corpus
//! kernel-info table).
//!
//! The three bounded-buffer members (2, 3, 6) are DERIVABLE corpus
//! no-ops: UngroupBoundedBuffersAsFuncArgs / UngroupBoundedBuffer
//! rewrite VPUIP.BoundedBufferType values (grouped data+shape pairs)
//! and ConvertDynamicMemrefsToBoundedBuffers rewrites DYNAMIC memrefs —
//! the corpus entries are fully static and carry no bounded buffers at
//! this position (the oracle's 27-… stage line pins the no-op: a
//! bounded buffer or a dynamic dim appearing there re-pins it). They
//! stay loud gaps in the pipeline builder; running them on corpus IR
//! would be a no-op by shape, but the no-stand-in rule keeps them
//! honest.

pub mod add_buffers_for_net_results;
pub mod nce_cluster_task;
pub mod one_shot_bufferize;
pub mod sw_kernel;

pub use add_buffers_for_net_results::AddBuffersForNetResultsPass;
pub use one_shot_bufferize::OneShotBufferizeVPU2VPUIPPass;

use crate::vpux::backend::BackendEntry;
use crate::vpux::passes::canonicalizer::CanonicalizerPass;
use crate::vpux::passes::UntranslatedPass;

fn gap(id: &'static str, citation: &'static str) -> BackendEntry {
    BackendEntry::Gap(UntranslatedPass {
        id,
        citation,
        wave: 8,
    })
}

/// conversion/pipelines.cpp:38-58, with the option-gated member
/// InPlaceBufferizationAnalyze resolved OFF (the default —
/// core/pipelines_options.hpp:276-280).
pub fn build_lower_vpu2_vpuip_pipeline() -> Vec<BackendEntry> {
    vec![
        BackendEntry::Pass(Box::new(OneShotBufferizeVPU2VPUIPPass)),
        gap(
            "VPUIP.UngroupBoundedBuffersAsFuncArgs",
            "dialect/VPUIP/transforms/passes/ungroup_bounded_buffers_as_func_args.cpp — derivable corpus no-op (no bounded buffers on static-shape corpus IR)",
        ),
        gap(
            "VPUIP.ConvertDynamicMemrefsToBoundedBuffers",
            "dialect/VPUIP/transforms/passes/convert_dynamic_memrefs_to_bounded_buffers.cpp — derivable corpus no-op (no dynamic memrefs on corpus IR)",
        ),
        BackendEntry::Pass(Box::new(AddBuffersForNetResultsPass::default())),
        BackendEntry::Pass(Box::new(CanonicalizerPass)), // :52
        gap(
            "VPUIP.UngroupBoundedBuffers",
            "dialect/VPUIP/transforms/passes/ungroup_bounded_buffers.cpp — derivable corpus no-op (no bounded buffers on corpus IR)",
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
    fn the_bufferization_members_are_translated() {
        // the wave-6 loud gaps are now passes at their pinned positions
        for e in build_lower_vpu2_vpuip_pipeline() {
            if e.name() == "OneShotBufferizeVPU2VPUIP" || e.name() == "AddBuffersForNetResults" {
                assert!(matches!(e, BackendEntry::Pass(_)), "{}", e.name());
            }
        }
    }
}
