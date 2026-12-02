//! The DEMAND-side census (stage38-gapcensus) — the machine-derived
//! inventory of what OUR translation covers, phase by phase, entry by
//! entry. `zeolite vpux-census` prints it as TSV; the committed
//! `docs/data/census/demand-passes.tsv` is its output. The diff against
//! `supply-passes.tsv` (scripts/vpux-census-diff.py) classifies every
//! supply-side pipeline member into translated / loud-gap /
//! silently-absent — the census never hand-edits a status.
//!
//! The phases are the ones our wave-4..9 chain assembles (the gate
//! order of tests/vpux_gate_check.rs): IE pipeline → LowerIE2VPU →
//! VPU DefaultHW → LowerVPU2VPUIP → VPUIP DefaultHW tail →
//! LowerVPUIP2ELF. The two reference phases we do not assemble at all
//! (initializePipeline / buildDebatcherPipeline) are intentionally NOT
//! fabricated here — their absence is measured by the diff, not hidden
//! by an empty list.

use crate::vpux::backend::lower_vpu2_vpuip::build_lower_vpu2_vpuip_pipeline;
use crate::vpux::backend::npu40xx::pipelines::{
    build_lower_vpuip2_elf_pipeline_40xx, build_vpuip_default_hw_pipeline_40xx,
    Arch40xxDefaultHwOptions,
};
use crate::vpux::backend::npu40xx::tail;
use crate::vpux::backend::BackendEntry;
use crate::vpux::conversion::build_lower_ie2vpu_pipeline;
use crate::vpux::dialect::vpu::transforms::pipelines::build_vpu_default_hw_pipeline_40xx;
use crate::vpux::passes::ie::{build_ie_pipeline_40xx, IEPipelineEntry, IEPipelineOptions};
use crate::vpux::passes::Pass;

/// One pipeline member as the census sees it. `status` is exactly the
/// registry's own classification — `translated` (a real Pass impl),
/// `noop-proven` (an executable/structural no-op proof carried by the
/// registry itself), or `gap` (the loud UntranslatedPass marker).
#[derive(Debug)]
pub struct CensusRow {
    pub phase: &'static str,
    pub index: usize,
    pub status: &'static str,
    pub name: String,
    pub reference: String,
}

fn reference_of_pass(p: &dyn Pass) -> String {
    p.reference().to_string()
}

/// The full demand-side inventory (all phases, pinned order).
pub fn demand_rows() -> Vec<CensusRow> {
    let mut rows = Vec::new();

    // IE DefaultHW (NPU40XX/dialect/IE/transforms/pipelines.cpp:174-289)
    for (i, e) in build_ie_pipeline_40xx(&IEPipelineOptions::default())
        .iter()
        .enumerate()
    {
        let (status, name, reference) = match e {
            IEPipelineEntry::Pass(p) => (
                "translated",
                p.name().to_string(),
                reference_of_pass(p.as_ref()),
            ),
            IEPipelineEntry::Gap(g) => ("gap", g.id.to_string(), g.citation.to_string()),
        };
        rows.push(CensusRow {
            phase: "IE",
            index: i,
            status,
            name,
            reference,
        });
    }

    // LowerIE2VPU (conversion/pipelines.cpp:26-33)
    for (i, e) in build_lower_ie2vpu_pipeline().iter().enumerate() {
        use crate::vpux::conversion::LowerIe2VpuEntry;
        let (status, name, reference) = match e {
            LowerIe2VpuEntry::Pass(p) => (
                "translated",
                p.name().to_string(),
                reference_of_pass(p.as_ref()),
            ),
            LowerIe2VpuEntry::Gap(g) => ("gap", g.id.to_string(), g.citation.to_string()),
        };
        rows.push(CensusRow {
            phase: "LowerIE2VPU",
            index: i,
            status,
            name,
            reference,
        });
    }

    // VPU DefaultHW (NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186)
    use crate::vpux::dialect::vpu::transforms::pipelines::VpuEntry;
    for (i, e) in build_vpu_default_hw_pipeline_40xx().iter().enumerate() {
        let (status, name, reference) = match e {
            VpuEntry::Pass(p) => (
                "translated",
                p.name().to_string(),
                reference_of_pass(p.as_ref()),
            ),
            VpuEntry::NoOp(n) => ("noop-proven", n.id.to_string(), n.citation.to_string()),
            VpuEntry::Gap(g) => ("gap", g.name().to_string(), g.citation.to_string()),
        };
        rows.push(CensusRow {
            phase: "VPU",
            index: i,
            status,
            name,
            reference,
        });
    }

    // LowerVPU2VPUIP (conversion/pipelines.cpp:39-62)
    for (i, e) in build_lower_vpu2_vpuip_pipeline().iter().enumerate() {
        let (status, name, reference) = match e {
            BackendEntry::Pass(p) => (
                "translated",
                p.name().to_string(),
                reference_of_pass(p.as_ref()),
            ),
            BackendEntry::Gap(g) => ("gap", g.name().to_string(), g.citation.to_string()),
            BackendEntry::Emitter(em) => (
                "translated-emitter",
                em.id.to_string(),
                format!("{} ({})", em.module, em.citation),
            ),
        };
        rows.push(CensusRow {
            phase: "LowerVPU2VPUIP",
            index: i,
            status,
            name,
            reference,
        });
    }

    // VPUIP DefaultHW (NPU40XX/dialect/VPUIP/transforms/pipelines.cpp)
    // — gap entries refined by the tail's static fire-class tables
    // (analysis-only / option-off / root-absent are executable or
    // structural no-op proofs carried next to the member).
    let no_op = tail::static_no_op_members();
    for (i, e) in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default())
        .iter()
        .enumerate()
    {
        let (mut status, name, reference) = match e {
            BackendEntry::Pass(p) => (
                "translated",
                p.name().to_string(),
                reference_of_pass(p.as_ref()),
            ),
            BackendEntry::Emitter(em) => (
                "translated-emitter",
                em.id.to_string(),
                format!("{} ({})", em.module, em.citation),
            ),
            BackendEntry::Gap(g) => ("gap", g.name().to_string(), g.citation.to_string()),
        };
        if status == "gap" {
            if let Some((kind, _reason)) = no_op.iter().find(|(_, n)| *n == name.as_str()) {
                status = match *kind {
                    "analysis" => "noop-analysis",
                    "option-off" => "noop-option-off",
                    "root-absent" => "noop-root-absent",
                    _ => "noop",
                };
            }
        }
        rows.push(CensusRow {
            phase: "VPUIP",
            index: i,
            status,
            name,
            reference,
        });
    }

    // LowerVPUIP2ELF (NPU40XX/dialect/VPUIP/transforms/pipelines.cpp tail)
    for (i, e) in build_lower_vpuip2_elf_pipeline_40xx().iter().enumerate() {
        let (status, name, reference) = match e {
            BackendEntry::Pass(p) => (
                "translated",
                p.name().to_string(),
                reference_of_pass(p.as_ref()),
            ),
            BackendEntry::Emitter(em) => (
                "translated-emitter",
                em.id.to_string(),
                format!("{} ({})", em.module, em.citation),
            ),
            BackendEntry::Gap(g) => ("gap", g.name().to_string(), g.citation.to_string()),
        };
        rows.push(CensusRow {
            phase: "LowerVPUIP2ELF",
            index: i,
            status,
            name,
            reference,
        });
    }

    rows
}

/// The TSV form (the committed docs/data/census/demand-passes.tsv).
pub fn demand_tsv() -> String {
    let mut s = String::from("phase\tindex\tstatus\tname\treference\n");
    for r in demand_rows() {
        s.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            r.phase, r.index, r.status, r.name, r.reference
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn census_rows_exist_for_every_phase() {
        let rows = demand_rows();
        for phase in [
            "IE",
            "LowerIE2VPU",
            "VPU",
            "LowerVPU2VPUIP",
            "VPUIP",
            "LowerVPUIP2ELF",
        ] {
            assert!(
                rows.iter().any(|r| r.phase == phase),
                "census missing phase {phase}"
            );
        }
        // every row has a non-empty name and a citation
        for r in &rows {
            assert!(!r.name.is_empty());
            assert!(!r.reference.is_empty(), "{} lacks a citation", r.name);
        }
    }
}
