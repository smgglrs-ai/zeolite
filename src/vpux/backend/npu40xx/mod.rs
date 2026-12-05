//! The NPU40XX backend (wave 5): the per-arch dialect pipeline strategy
//! and the lowering to VPUMI40XX register-mapped tasks + the ELF emit.
//!
//! Reference tree (npu_compiler/src/vpux_compiler/src/NPU40XX/, 7,385 l
//! C++): `pipelines_register.cpp` (the MLIR PassPipelineRegistrations —
//! reference-sw-mode / default-hw-mode / host-compile / the weight-sharing
//! WS pipelines), `dialect_pipeline_strategy.cpp` (per-arch options
//! setup: 40XX forces `forceAttentionDecomposition = true`, no native
//! SDPA), `conversion/`, `dialect/` (IE/VPU/VPUIP per-arch passes),
//! `passes_register.cpp`, `backend_pipeline_strategy.cpp`. Together with
//! dialect/VPUMI40XX (6,581 l) it owns everything between VPUIP ops and
//! the final ELF sections.
//!
//! The 40XX blob format contract: whatever this backend emits must parse
//! through the 1:1 ElfParser (src/elf_parser.rs) and BlobContainer — the
//! driver-side translation is the READER-side oracle of the compiler's
//! output (the writer, src/elf/, is the 1:1 emit side; see
//! vpux::elf_out).

pub mod pipelines;
pub mod tail;

pub use tail::{
    classify_member, run_default_hw_tail, run_default_hw_tail_with_options, FireClass, TailReport,
};

/// config::Platform::NPU4000 — the Lunar Lake platform id (device_id
/// 0x643E, the value the golden harness passes in vcl_device_desc_t).
pub const PLATFORM_NPU4000: &str = "NPU4000";

/// The NPU40XX-specific option overrides applied before the pipeline
/// runs (dialect_pipeline_strategy.cpp:57-59 setupOptionsCommon):
/// NPU40XX has no native SDPA, so every Attention op is decomposed.
pub const NPU40XX_OPTION_OVERRIDES: &[(&str, &str)] = &[(
    "forceAttentionDecomposition",
    "true (NPU40XX has no native SDPA — every Attention op decomposes)",
)];

#[cfg(test)]
mod tests {
    #[test]
    fn npu40xx_forces_attention_decomposition() {
        // dialect_pipeline_strategy.cpp:57 — pinned so the translation
        // cannot silently drop the arch quirk.
        assert!(super::NPU40XX_OPTION_OVERRIDES
            .iter()
            .any(|(k, v)| *k == "forceAttentionDecomposition" && v.starts_with("true")));
    }
}
