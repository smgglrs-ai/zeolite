//! The IE→VPU conversion (wave 5): `buildLowerIE2VPUPipeline`
//! (conversion/pipelines.cpp:26-33) and its member passes, 1:1.
//!
//! Pinned order (pipelines.cpp:26-33):
//!   1. ConvertDynamicQuantToVPUNCE   — gap
//!   2. ConvertIEToVPUNCE             — gap (the NCE strategy surface)
//!   3. ConvertLayers2VPU             — translated (corpus patterns)
//!   4. mlir.canonicalizer            — the wave-4 canonicalizer
//!
//! MERGE POINT: this builder is owned by the conversion module (module
//! ownership split — `src/vpux/passes/` belongs to the IE-tail agent).
//! When the pipelines are reconciled, `build_lower_ie2vpu_pipeline`
//! slots between `build_ie_pipeline_40xx` and the VPU-dialect pipeline
//! at exactly the compiler.cpp:1108-1110 call order
//! (buildIEPipeline → buildLowerIE2VPUPipeline → buildVPUPipeline).

pub mod convert_layers_to_vpu;

use crate::vpux::passes::canonicalizer::CanonicalizerPass;
use crate::vpux::passes::{Pass, PassContext, PassError, UntranslatedPass};

/// One LowerIE2VPU pipeline entry — translated pass or loud gap (the
/// wave-4 `IEPipelineEntry` shape, kept parallel so the merged pipeline
/// builder can consume both).
pub enum LowerIe2VpuEntry {
    Pass(Box<dyn Pass>),
    Gap(UntranslatedPass),
}

impl LowerIe2VpuEntry {
    pub fn name(&self) -> &'static str {
        match self {
            LowerIe2VpuEntry::Pass(p) => p.name(),
            LowerIe2VpuEntry::Gap(g) => g.name(),
        }
    }
}

/// conversion/pipelines.cpp:26-33 `buildLowerIE2VPUPipeline`.
pub fn build_lower_ie2vpu_pipeline() -> Vec<LowerIe2VpuEntry> {
    vec![
        // pipelines.cpp:28
        LowerIe2VpuEntry::Gap(UntranslatedPass {
            id: "ConvertDynamicQuantToVPUNCE",
            citation: "conversion/passes/IE2VPU/convert_dynamic_quant_to_vpu_nce.cpp (139 l)",
            wave: 5,
        }),
        // pipelines.cpp:30 — the NCE strategy pass: ConvToNCE /
        // MatMulToNCE / EltwiseToNCE / pool / permute patterns + the
        // weight-table / PPE / sparsity machinery. The dynamic-legality
        // isSupported surface it queries is recorded in
        // dialect/vpu/is_supported.rs (NCE_STRATEGY_IS_SUPPORTED_GAPS).
        LowerIe2VpuEntry::Gap(UntranslatedPass {
            id: "ConvertIEToVPUNCE",
            citation: "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp (879 l) + NPU37XX/conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp:24-86 (shared by NPU40XX)",
            wave: 5,
        }),
        // pipelines.cpp:31
        LowerIe2VpuEntry::Pass(Box::new(
            convert_layers_to_vpu::ConvertLayers2VPUPass,
        )),
        // pipelines.cpp:32 — the default greedy config canonicalizer
        LowerIe2VpuEntry::Pass(Box::new(CanonicalizerPass)),
    ]
}

/// Run the TRANSLATED subset in pinned order (the integration-gate form:
/// gaps skipped by name, never silently — the caller asserts which gaps
/// were skipped).
pub fn run_translated_subset(
    module: &mut crate::vpux::ir::IrContext,
    ctx: &PassContext,
) -> Result<Vec<&'static str>, PassError> {
    let mut skipped = Vec::new();
    for e in build_lower_ie2vpu_pipeline() {
        match e {
            LowerIe2VpuEntry::Pass(mut p) => p.run(module, ctx)?,
            LowerIe2VpuEntry::Gap(g) => skipped.push(g.id),
        }
    }
    Ok(skipped)
}
