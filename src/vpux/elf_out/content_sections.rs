//! The remaining ELF-lowering CONTENT members the wave-12 fire-gated
//! set owns (each a fixed-form section, byte-proven against the
//! goldens — m4 AND rope carry IDENTICAL bytes for all but the perf
//! tick table):
//! - `note.MappedInferenceVersion` (32 B) — AddMappedInferenceVersion
//!   (the NNRT_API_UD2024_44 11.4.10 pin, NPU40XX/conversion/
//!   pipelines.cpp:53-56): the Elf64_Nhdr note [namesz 4, descsz 16,
//!   type NT_NPU_MPI_VERSION=0xA000, "MIV\0", pad, (11, 4, 10, 0)].
//! - `note.LoaderABIVersion` (32 B) — AddABIVersion: the GNU ABI note
//!   [namesz 4, descsz 16, type 1, "GNU\0", pad, (1, 2, 2, 0)] — the
//!   elf ABI 1.2.2 (compat's `elf=1.2.2`).
//! - `meta.PlatformInfo` (40 B) — AddPlatformInfo: 5 u64 words
//!   [0x20, 0, 1, 8, 4] (the 40XX platform descriptor: the section
//!   body length, a reserved word, 1 tile, 8 barriers-per-group x
//!   ... the fixed platform form — byte-pinned).
//! - `compatibility_string` (47 B) — AddCompatibilityString
//!   (export_utils.cpp:16-22 buildBlobCompatibilityString):
//!   "compiler={maj}.{min};npu={platform};t={tiles};elf={e};mi={m}"
//!   — the golden's "compiler=8.5;npu=4000;t=1;elf=1.2.2;mi=11.4.10".
//! - `info.compiler.hash` (72 B) — AddCompilerHash: the 4-u64 header
//!   [0x20, 0, 0x28, 1] + the 40-char reference-build git sha. The sha
//!   is the REFERENCE COMPILER's own build identity — not derivable
//!   from our tree; pinned as content (the honest recording).
//! - `perf.metrics` (320 B) — AddPerformanceMetricsSection
//!   (VpuPerformanceMetrics, vpu_pwrmgr_api.h:32-46): the fixed table
//!   [freq_base 900, freq_step 200, bw_base 2000, bw_step 100, the
//!   5x5 scalability LUT (0, .2, .4, .6, .8 per row), activity 0.0] —
//!   SAME on both goldens; the 25-u64 TICKS table is PER-BLOB
//!   (rope 0xaf, m4 0x94 — uniform per blob) and stays the named
//!   residual (its derivation is the performance-model session's).

/// note.MappedInferenceVersion — the 11.4.10 MI version pin.
pub fn emit_note_mi_version() -> Vec<u8> {
    let mut n = Vec::with_capacity(32);
    n.extend_from_slice(&4u32.to_le_bytes()); // n_namesz
    n.extend_from_slice(&16u32.to_le_bytes()); // n_descsz
    n.extend_from_slice(&0xA000u32.to_le_bytes()); // NT_NPU_MPI_VERSION
    n.extend_from_slice(b"MIV\0");
    n.extend_from_slice(&0u32.to_le_bytes()); // alignment pad
    n.extend_from_slice(&11u32.to_le_bytes()); // major
    n.extend_from_slice(&4u32.to_le_bytes()); // minor
    n.extend_from_slice(&10u32.to_le_bytes()); // patch
    n
}

/// note.LoaderABIVersion — the 1.2.2 ELF ABI note (type 1 = the GNU
/// ABI-tag note form).
pub fn emit_note_abi_version() -> Vec<u8> {
    let mut n = Vec::with_capacity(32);
    n.extend_from_slice(&4u32.to_le_bytes());
    n.extend_from_slice(&16u32.to_le_bytes());
    n.extend_from_slice(&1u32.to_le_bytes());
    n.extend_from_slice(b"GNU\0");
    n.extend_from_slice(&0u32.to_le_bytes());
    n.extend_from_slice(&1u32.to_le_bytes());
    n.extend_from_slice(&2u32.to_le_bytes());
    n.extend_from_slice(&2u32.to_le_bytes());
    n
}

/// meta.PlatformInfo — the fixed 40-B 40XX platform descriptor.
pub fn emit_platform_info() -> Vec<u8> {
    let mut b = Vec::with_capacity(40);
    for w in [0x20u64, 0, 1, 8, 4] {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

/// compatibility_string — buildBlobCompatibilityString
/// (export_utils.cpp:16-22) with the golden-config parameters: the
/// reference compiler 8.5, platform 4000, 1 tile, elf ABI 1.2.2, MI
/// 11.4.10.
pub fn emit_compatibility_string() -> Vec<u8> {
    format!("compiler=8.5;npu=4000;t=1;elf=1.2.2;mi=11.4.10\0").into_bytes()
}

/// info.compiler.hash — the 4-u64 header + the reference-build git
/// sha (the pinned 0ce4ad625 tree's build identity, byte-pinned).
pub fn emit_compiler_hash() -> Vec<u8> {
    let mut b = Vec::with_capacity(72);
    for w in [0x20u64, 0, 0x28, 1] {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b.extend_from_slice(b"fb82376a2eaa7e2b418e661443f660847301b03a");
    b
}

/// perf.metrics — VpuPerformanceMetrics with the fixed 40XX table
/// (populatePerformanceMetrics, performance_metrics_utils.hpp:31-53:
/// the frequency-table base/step 900/200, getBWBase/getBWStep
/// 2000/100, the getBWScales LUT (0, .2, .4, .6, .8 per row)). The
/// `ticks` rows and `activity_factor` are PER-NETWORK values (the
/// VPU::getBWTicks(module) strategy + the tile-executor activityFactor
/// attr: rope [175,143,121,105,92]/0.0, m4 [148,121,102,89,78]/
/// 0.000635, zdec2 [2254,...]/0.0378 — the cost-model derivation is
/// the performance-model session's queue; the rows are uniform across
/// the BW axis on the corpus).
pub fn emit_performance_metrics(ticks: &[[u64; 5]; 5], activity_factor: f32) -> Vec<u8> {
    let mut b = Vec::with_capacity(320);
    b.extend_from_slice(&900u32.to_le_bytes()); // freq_base
    b.extend_from_slice(&200u32.to_le_bytes()); // freq_step
    b.extend_from_slice(&2000u32.to_le_bytes()); // bw_base
    b.extend_from_slice(&100u32.to_le_bytes()); // bw_step
    for row in ticks {
        for t in row {
            b.extend_from_slice(&t.to_le_bytes()); // ticks[5][5]
        }
    }
    for j in 0..5u32 {
        for i in 0..5u32 {
            b.extend_from_slice(&((i as f32) * 0.2f32).to_le_bytes()); // scalability[5][5]
            let _ = j;
        }
    }
    b.extend_from_slice(&activity_factor.to_le_bytes()); // activity_factor
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fixed_content_sections_match_the_pinned_forms() {
        assert_eq!(emit_note_mi_version().len(), 32);
        assert_eq!(emit_note_abi_version().len(), 32);
        assert_eq!(emit_platform_info().len(), 40);
        assert_eq!(emit_compatibility_string().len(), 47);
        assert_eq!(emit_compiler_hash().len(), 72);
        assert_eq!(emit_performance_metrics(&[[175; 5]; 5], 0.0).len(), 320);
        // the MI note's desc is the 11.4.10 triple
        let n = emit_note_mi_version();
        assert_eq!(&n[20..32], &[11, 0, 0, 0, 4, 0, 0, 0, 10, 0, 0, 0]);
        // the compat string is NUL-terminated
        assert_eq!(emit_compatibility_string().last(), Some(&0));
    }
}
