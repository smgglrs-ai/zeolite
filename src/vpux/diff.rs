//! `zeolite vpux-diff` — the byte-equivalence gate of the npu_compiler
//! translation (docs/vpux-translation.md §2).
//!
//! STRICT MODE (default): byte-identical required — exit 1 on any
//! difference. Structure awareness: when both sides parse as NPU blob
//! ELFs, the diff is decomposed per section (name, type, flags, size,
//! payload) with the first-divergent offsets, so a failing gate points
//! at the emitting stage instead of a raw hexdump.

use crate::elf::reader::ElfFile;
use crate::elf::types::*;

#[derive(Debug, PartialEq)]
pub enum Verdict {
    Identical,
    Different,
}

pub struct DiffReport {
    pub verdict: Verdict,
    pub a_size: usize,
    pub b_size: usize,
    pub first_divergent_offset: Option<u64>,
    /// Per-section results, in A's section order.
    pub sections: Vec<SectionDiff>,
    /// Sections present in only one of the two blobs (by name).
    pub only_a: Vec<String>,
    pub only_b: Vec<String>,
    pub notes: Vec<String>,
}

pub struct SectionDiff {
    pub index: usize,
    pub name: String,
    pub sh_type: u32,
    pub same: bool,
    pub a_size: u64,
    pub b_size: Option<u64>,
    pub first_divergent_payload_offset: Option<u64>,
    pub header_same: bool,
}

/// First index at which the two byte slices differ.
pub fn first_diff(a: &[u8], b: &[u8]) -> Option<u64> {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return Some(i as u64);
        }
    }
    if a.len() != b.len() {
        Some(n as u64)
    } else {
        None
    }
}

fn section_name_or(ty: u32) -> String {
    match ty {
        SHT_NULL => "SHT_NULL".into(),
        SHT_PROGBITS => "PROGBITS".into(),
        SHT_SYMTAB => "SYMTAB".into(),
        SHT_STRTAB => "STRTAB".into(),
        SHT_RELA => "RELA".into(),
        SHT_NOTE => "NOTE".into(),
        SHT_NOBITS => "NOBITS".into(),
        VPU_SHT_NETDESC => "VPU_SHT_NETDESC".into(),
        VPU_SHT_PROF => "VPU_SHT_PROF".into(),
        VPU_SHT_CMX_METADATA => "VPU_SHT_CMX_METADATA".into(),
        VPU_SHT_CMX_WORKSPACE => "VPU_SHT_CMX_WORKSPACE".into(),
        VPU_SHT_PERF_METRICS => "VPU_SHT_PERF_METRICS".into(),
        VPU_SHT_PLATFORM_INFO => "VPU_SHT_PLATFORM_INFO".into(),
        VPU_SHT_COMPILER_HASH => "VPU_SHT_COMPILER_HASH".into(),
        VPU_SHT_DMA_SYMBOLS => "VPU_SHT_DMA_SYMBOLS".into(),
        VPU_SHT_COMPATIBILITY_STRING => "VPU_SHT_COMPATIBILITY_STRING".into(),
        VPU_SHT_HPI => "VPU_SHT_HPI".into(),
        other => format!("type {other:#x}"),
    }
}

/// Compare two blobs. Falls back to a raw byte diff when either side is
/// not an NPU blob ELF (structure awareness requires both sides parse).
pub fn diff_blobs(a: &[u8], b: &[u8]) -> DiffReport {
    let mut report = DiffReport {
        verdict: Verdict::Identical,
        a_size: a.len(),
        b_size: b.len(),
        first_divergent_offset: first_diff(a, b),
        sections: Vec::new(),
        only_a: Vec::new(),
        only_b: Vec::new(),
        notes: Vec::new(),
    };
    if a == b {
        return report;
    }
    report.verdict = Verdict::Different;

    let (ea, eb) = (ElfFile::parse(a), ElfFile::parse(b));
    match (ea, eb) {
        (Ok(ea), Ok(eb)) => {
            // Ehdr64 is a raw C mirror without PartialEq — compare the
            // fixed 64-byte header images instead.
            let hdr_bytes = |e: &crate::elf::types::Ehdr64| unsafe {
                std::slice::from_raw_parts(e as *const _ as *const u8, 64)
            };
            if hdr_bytes(&ea.ehdr) != hdr_bytes(&eb.ehdr) {
                report.notes.push("ELF header differs".into());
            }
            for sa in ea.sections.iter() {
                match eb
                    .find(&sa.name)
                    .filter(|sb| sb.shdr.sh_type == sa.shdr.sh_type)
                {
                    None => report.only_a.push(sa.name.clone()),
                    Some(sb) => {
                        let header_same = sa.shdr.sh_flags == sb.shdr.sh_flags
                            && sa.shdr.sh_addr == sb.shdr.sh_addr
                            && sa.shdr.sh_addralign == sb.shdr.sh_addralign
                            && sa.shdr.sh_entsize == sb.shdr.sh_entsize
                            && sa.shdr.sh_link == sb.shdr.sh_link
                            && sa.shdr.sh_info == sb.shdr.sh_info;
                        let payload_diff = first_diff(&sa.data, &sb.data);
                        report.sections.push(SectionDiff {
                            index: sa.index,
                            name: sa.name.clone(),
                            sh_type: sa.shdr.sh_type,
                            same: header_same && payload_diff.is_none(),
                            a_size: sa.shdr.sh_size,
                            b_size: Some(sb.shdr.sh_size),
                            first_divergent_payload_offset: payload_diff,
                            header_same,
                        });
                    }
                }
            }
            for sb in eb.sections.iter() {
                if ea
                    .find(&sb.name)
                    .filter(|sa| sa.shdr.sh_type == sb.shdr.sh_type)
                    .is_none()
                {
                    report.only_b.push(sb.name.clone());
                }
            }
        }
        _ => report
            .notes
            .push("raw byte diff (one side is not a parseable NPU blob ELF)".into()),
    }
    report
}

/// Human-readable rendering (the `zeolite vpux-diff` output).
pub fn render_report(r: &DiffReport) -> String {
    let mut out = String::new();
    if r.verdict == Verdict::Identical {
        out.push_str(&format!("IDENTICAL ({} bytes)\n", r.a_size));
        return out;
    }
    out.push_str(&format!(
        "DIFFER: a={} bytes b={} bytes, first divergence at file offset {:?}\n",
        r.a_size, r.b_size, r.first_divergent_offset
    ));
    for n in &r.notes {
        out.push_str(&format!("note: {n}\n"));
    }
    for s in &r.sections {
        let ty = section_name_or(s.sh_type);
        if s.same {
            out.push_str(&format!(
                "  [{:2}] {:32} {:22} OK ({} bytes)\n",
                s.index, s.name, ty, s.a_size
            ));
        } else if let Some(b) = s.b_size {
            out.push_str(&format!(
                "  [{:2}] {:32} {:22} DIFF a={} b={} bytes, header_same={}, first payload divergence at +{:?}\n",
                s.index, s.name, ty, s.a_size, b, s.header_same, s.first_divergent_payload_offset
            ));
        }
    }
    for n in &r.only_a {
        out.push_str(&format!("  only in A: {n}\n"));
    }
    for n in &r.only_b {
        out.push_str(&format!("  only in B: {n}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_blobs() {
        let blob = crate::workload::build_one_dma_blob(&crate::workload::OneDmaConfig {
            byte_len: 64,
            dtype: crate::workload::DTYPE_U8,
            input_name: "input",
            output_name: "output",
        });
        let r = diff_blobs(&blob, &blob);
        assert_eq!(r.verdict, Verdict::Identical);
        assert_eq!(
            render_report(&r).trim(),
            format!("IDENTICAL ({} bytes)", blob.len())
        );
    }

    #[test]
    fn single_byte_change_is_localized() {
        let blob = crate::workload::build_one_dma_blob(&crate::workload::OneDmaConfig {
            byte_len: 64,
            dtype: crate::workload::DTYPE_U8,
            input_name: "input",
            output_name: "output",
        });
        let mut other = blob.clone();
        // Corrupt inside a payload region (past the headers).
        let off = other.len() - 10;
        other[off] ^= 0xff;
        let r = diff_blobs(&blob, &other);
        assert_eq!(r.verdict, Verdict::Different);
        assert_eq!(r.first_divergent_offset, Some(off as u64));
        assert!(r.sections.iter().any(|s| !s.same));
    }
}
