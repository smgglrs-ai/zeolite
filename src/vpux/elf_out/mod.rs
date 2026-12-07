//! The emit-side contract (the wave-0 vertical slice).
//!
//! The npu_compiler's final stage serializes its VPURT/VPUMI40XX graph
//! into the NPU blob ELF (dialect/ELF + backend exportToELFCommon ->
//! vpux_elf Writer). Our 1:1 translation of that writer already exists —
//! src/elf/writer.rs (translated from npu_compiler_elf, Stage 5) — and the
//! reader-side 1:1 (src/elf_parser.rs ElfParser + BlobContainer) is
//! hardware-validated. THE CONTRACT this module pins: whatever the Rust
//! compiler translation eventually emits must byte-match the real
//! compiler's blobs, and those blobs must parse through our ElfParser.
//!
//! [`roundtrip_emit`] proves the emit substrate on REAL compiler output:
//! it parses a golden blob with the 1:1 reader and re-emits it through
//! the 1:1 writer. Byte-identity of the round-trip (gated by
//! `zeolite vpux-emit` + `zeolite vpux-diff`) demonstrates that the writer
//! can reproduce the real compiler's ELF container — section order,
//! header quirks, symbol tables, relocations, DMA symbol tables and
//! payloads — from structured content, which is exactly the capability
//! the backend waves need. It is NOT a compiler: no IR is involved.

use crate::elf::reader::ElfFile;
use crate::elf::types::*;
use crate::elf::writer::{SymbolRef, Writer};

/// Round-trip a compiler blob through reader -> writer.
///
/// Strategy (mirrors the reference export path, ELF/IR/export.cpp:32-127):
/// preserialize the section table (register every section with its
/// original type/flags/alignment/size), serialize symbols and relocations
/// through the writer's structured APIs, then prepareWriter ->
/// generateELF -> appendData the payloads.
pub fn roundtrip_emit(blob: &[u8]) -> Result<Vec<u8>, String> {
    let elf = ElfFile::parse(blob).map_err(|e| format!("parse: {e}"))?;

    // The writer emits exactly this prefix (writer.cpp:28-35): SHT_NULL,
    // .strtab, .symstrtab. Everything after is re-registered in file
    // order, so old section indexes == new section indexes.
    if elf.sections.len() < 3
        || elf.sections[0].shdr.sh_type != SHT_NULL
        || elf.sections[1].name != ".strtab"
        || elf.sections[2].name != ".symstrtab"
    {
        return Err("unexpected section-table prefix (not a writer-shaped blob)".into());
    }

    let mut writer = Writer::new();
    let mut payloads: Vec<(usize, Vec<u8>)> = Vec::new();

    for sec in elf.sections.iter().skip(3) {
        let sh = &sec.shdr;
        match sh.sh_type {
            SHT_STRTAB => {
                // The C++ writer owns exactly two string sections (indexes
                // 1/2). An extra one is unknown territory — fail loudly
                // rather than silently drop content.
                return Err(format!("unexpected extra string section {}", sec.name));
            }
            SHT_SYMTAB => {
                let symtab = writer.add_symbol_section(&sec.name);
                writer.symbol_section_set_info(symtab, sh.sh_info);
                if sh.sh_flags != 0 {
                    writer.section_mut(symtab).set_flags(sh.sh_flags);
                }
                writer.section_mut(symtab).set_addr_align(sh.sh_addralign);
                let syms = elf.symbols(sec);
                for sym in syms.iter().skip(1) {
                    let name = elf.symbol_name(sec, sym);
                    let r = writer.add_symbol_entry(symtab, &name);
                    let s = writer.symbol_mut(r);
                    s.set_value(sym.st_value);
                    s.set_size(sym.st_size.try_into().unwrap_or(usize::MAX));
                    s.set_type(elf64_sym_type(sym.st_info));
                    s.set_binding(elf64_sym_binding(sym.st_info));
                    s.set_visibility((sym.st_other & 0x3) as u8);
                    if u32::from(sym.st_shndx) != SHN_UNDEF
                        && sym.st_shndx != 0
                        && (sym.st_shndx as usize) < elf.sections.len()
                    {
                        writer.symbol_set_related_section(r, sym.st_shndx as usize);
                    }
                }
            }
            SHT_RELA => {
                let rlt = writer.add_relocation_section(&sec.name);
                writer.section_mut(rlt).set_flags(sh.sh_flags);
                writer.section_mut(rlt).set_addr_align(sh.sh_addralign);
                // sh_link -> the symtab it reads, sh_info -> the section it
                // patches (relocation_section.cpp:53-57).
                writer.relocation_set_section_to_patch(rlt, sh.sh_info as usize);
                if sh.sh_link >= 3 {
                    writer.relocation_set_symbol_table(rlt, sh.sh_link as usize);
                }
                for rela in elf.relas(sec) {
                    let e = writer.add_relocation_entry(rlt);
                    writer.relocation_mut(rlt, e).set_offset(rela.r_offset);
                    writer
                        .relocation_mut(rlt, e)
                        .set_type(elf64_r_type(rela.r_info));
                    writer.relocation_mut(rlt, e).set_addend(rela.r_addend);
                    let sym_index = elf64_r_sym(rela.r_info) as usize;
                    if sym_index > 0 {
                        writer.relocation_mut(rlt, e).set_symbol(SymbolRef {
                            section: sh.sh_link as usize,
                            symbol: sym_index,
                        });
                    }
                }
            }
            VPU_SHT_DMA_SYMBOLS => {
                let dsec = writer.add_dma_symbol_section(&sec.name);
                writer.section_mut(dsec).set_flags(sh.sh_flags);
                writer.section_mut(dsec).set_addr_align(sh.sh_addralign);
                for chunk in sec.data.chunks_exact(std::mem::size_of::<DmaSymbolEntry>()) {
                    let entry: DmaSymbolEntry =
                        unsafe { (chunk.as_ptr() as *const DmaSymbolEntry).read_unaligned() };
                    let e = writer.add_dma_symbol_entry(dsec);
                    writer.dma_symbol_mut(dsec, e).set_dma_symbol(entry);
                }
            }
            SHT_NOBITS => {
                let s = writer.add_empty_section(&sec.name);
                writer.section_mut(s).set_flags(sh.sh_flags);
                writer.section_mut(s).set_addr_align(sh.sh_addralign);
                writer.section_mut(s).set_size(sh.sh_size);
            }
            ty => {
                if sh.sh_offset == 0 && sh.sh_size > 0 {
                    // A LOGICAL section (create_logical_section.cpp:56-63):
                    // the reference registers it as an EmptySection (no
                    // file space) then overrides the header type — the
                    // CMX metadata / CMX workspace sections
                    // (VPU_SHT_CMX_METADATA / VPU_SHT_CMX_WORKSPACE,
                    // reader.hpp:76-79: "does not contain data in the
                    // binary file").
                    let s = writer.add_empty_section(&sec.name);
                    writer.section_mut(s).set_type(ty);
                    writer.section_mut(s).set_flags(sh.sh_flags);
                    writer.section_mut(s).set_addr_align(sh.sh_addralign);
                    writer.section_mut(s).set_size(sh.sh_size);
                } else {
                    // BinaryDataSection<uint8> (export.cpp:36-58):
                    // PROGBITS, NOTE and the VPU_SHT_* metadata/data
                    // sections.
                    let s = writer.add_binary_data_section::<u8>(&sec.name, ty);
                    writer.section_mut(s).set_flags(sh.sh_flags);
                    writer.section_mut(s).set_addr_align(sh.sh_addralign);
                    writer.section_mut(s).set_size(sh.sh_size);
                    payloads.push((s, sec.data.clone()));
                }
            }
        }
    }

    // Backend flow (backend::exportToELFCommon): size, allocate, emit.
    writer
        .prepare_writer()
        .map_err(|e| format!("prepareWriter: {e}"))?;
    let mut out = vec![0u8; writer.get_total_size()];
    writer
        .generate_elf(&mut out)
        .map_err(|e| format!("generateELF: {e}"))?;
    writer.set_sections_start_addr(out.as_mut_ptr());
    for (index, data) in payloads {
        writer
            .section_mut(index)
            .append_data_bytes(&data)
            .map_err(|e| format!("appendData[{index}]: {e}"))?;
    }
    Ok(out)
}

/// The ELF64 header helpers the reader side needs (kept local: the writer
/// module owns the write-side encodings).
fn elf64_sym_type(info: u8) -> u32 {
    (info & 0xf) as u32
}
fn elf64_sym_binding(info: u8) -> u32 {
    (info >> 4) as u32
}
fn elf64_r_sym(info: u64) -> u32 {
    (info >> 32) as u32
}
fn elf64_r_type(info: u64) -> u32 {
    (info & 0xffff_ffff) as u32
}

/// Unused import guard removed: the writer API types are re-exported
/// through crate::elf::writer directly where needed.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_of_the_golden_conv_blob_is_identity() {
        // THE VERTICAL-SLICE GATE: the hardware-validated golden blob
        // (model.blob — the real compiler's own output for the golden conv
        // network, incl. its shave sections and DMA symbol tables) must
        // re-emit byte-identically through the 1:1 reader -> writer chain.
        // This proves the emit substrate reproduces the real compiler's
        // ELF container exactly — the contract the backend waves build on.
        let blob = std::fs::read("tests/data/golden-conv.blob").expect("model.blob fixture");
        let out = roundtrip_emit(&blob).expect("roundtrip");
        assert_eq!(blob, out, "golden blob round-trip must be byte-identical");
    }

    #[test]
    fn roundtrip_of_our_own_blob_is_identity() {
        // The baseline one-DMA blob: emitted by the writer, re-emitted
        // through parse -> structured re-registration -> writer. This is
        // the substrate self-check; the GOLDEN gate (a real compiler blob)
        // runs via `zeolite vpux-emit` + `zeolite vpux-diff` because the
        // goldens live outside the repo.
        let blob = crate::workload::build_one_dma_blob(&crate::workload::OneDmaConfig {
            byte_len: 4096,
            dtype: crate::workload::DTYPE_U8,
            input_name: "input",
            output_name: "output",
        });
        let out = roundtrip_emit(&blob).expect("roundtrip");
        assert_eq!(blob.len(), out.len(), "size must match");
        assert_eq!(blob, out, "round-trip must be byte-identical");
    }
}

pub mod blob;
pub mod content_sections;
pub mod metadata_section;
pub mod task_locations;
pub mod task_sections;
pub mod wlm_sections;
pub mod work_items;
