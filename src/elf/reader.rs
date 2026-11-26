//! vpux_elf core reader, 1:1 from npu_compiler_elf/core/include/vpux_elf/
//! reader.hpp (Reader<Elf64>: section walk, getSection/getShdr/getData/
//! getEntriesNum, validateNoSectionsOverlap). The Reader was translated
//! during Stage 4 inside vpux_loader.rs; per translation-plan rule 1 it
//! MOVES here (vpux_loader re-exports it) instead of being duplicated.
//!
//! `ElfFile` is the Rust-side convenience view the rest of zeolite uses
//! (dump_blob, tests); it is a thin owned-copy facade over the translated
//! Reader — all validation comes from the Reader constructor.

use std::mem::size_of;

use crate::elf::accessor::{AccessManager, DdrNeverEmplaceAccessManager};
use crate::elf::types::*;
use crate::elf::utils::{has_memory_footprint, is_power_of_two, normalize_alignment};
use crate::vpux_loader::{err, BufferManager, BufferSpecs, ErrorKind, LoaderError, ManagedBuffer};

pub struct Reader {
    accessor: Box<dyn AccessManager>,
    ehdr: Ehdr64,
    shdrs: Vec<Shdr64>,
    section_names: Vec<u8>,
}

impl Reader {
    /// Reader(BufferManager*, AccessManager*) ctor (reader.hpp:99-166).
    pub fn new(accessor: Box<dyn AccessManager>) -> Result<Reader, LoaderError> {
        let file_size = accessor.size();

        // reader.hpp:103-104: read the ELF header.
        let mut ehdr_buf = vec![0u8; size_of::<Ehdr64>()];
        accessor.read(0, &mut ehdr_buf)?;
        let ehdr: Ehdr64 = unsafe { (ehdr_buf.as_ptr() as *const Ehdr64).read_unaligned() };

        // reader.hpp:106-107
        if ehdr.e_ident[..4] != ELF_MAGIC {
            return Err(err(ErrorKind::Header, "Incorrect ELF magic"));
        }
        // reader.hpp:108-109
        if size_of::<Shdr64>() as u64 != ehdr.e_shentsize as u64 {
            return Err(err(
                ErrorKind::Header,
                "Mismatch between expected and received section header size",
            ));
        }
        // reader.hpp:110-111
        if ehdr.e_shoff < size_of::<Ehdr64>() as u64 {
            return Err(err(ErrorKind::Header, "Section table overlaps ELF header"));
        }
        // reader.hpp:112-113
        if ehdr.e_shnum == 0 {
            return Err(err(
                ErrorKind::Header,
                "No sections detected, ELF blob without sections is unsupported!",
            ));
        }
        // reader.hpp:114-118
        let sh_entry_bytes = size_of::<Shdr64>();
        let sh_table_bytes = sh_entry_bytes * ehdr.e_shnum as usize;
        if ehdr.e_shoff > file_size as u64 || sh_table_bytes > file_size - ehdr.e_shoff as usize {
            return Err(err(
                ErrorKind::Header,
                "Section table exceeds whole ELF file size",
            ));
        }
        // reader.hpp:119-122
        if ehdr.e_shstrndx == SHN_UNDEF as u16 {
            return Err(err(
                ErrorKind::Header,
                "Section name string table index is undefined",
            ));
        }
        if ehdr.e_shstrndx as usize >= ehdr.e_shnum as usize {
            return Err(err(
                ErrorKind::Header,
                "Section name index exceeds section table",
            ));
        }

        // reader.hpp:124-126: read the section header table.
        let mut shdr_buf = vec![0u8; sh_table_bytes];
        accessor.read(ehdr.e_shoff as usize, &mut shdr_buf)?;
        let mut shdrs = Vec::with_capacity(ehdr.e_shnum as usize);
        for i in 0..ehdr.e_shnum as usize {
            let p = unsafe { shdr_buf.as_ptr().add(i * sh_entry_bytes) };
            shdrs.push(unsafe { (p as *const Shdr64).read_unaligned() });
        }

        // reader.hpp:128-166
        let mut section_names = Vec::new();
        let shstrndx = ehdr.e_shstrndx as usize;
        {
            let sec_names_section = &shdrs[shstrndx];
            let sec_name_size = sec_names_section.sh_size as usize;
            let sec_names_offset = sec_names_section.sh_offset as usize;

            // reader.hpp:133-136
            if sec_names_section.sh_type != SHT_STRTAB {
                return Err(err(
                    ErrorKind::Header,
                    "Section name table has invalid type",
                ));
            }
            if sec_name_size < 1 {
                return Err(err(
                    ErrorKind::Header,
                    "Section name table must contain at least a null terminator",
                ));
            }
            // reader.hpp:138-140
            if sec_names_offset > file_size || sec_name_size > file_size - sec_names_offset {
                return Err(err(
                    ErrorKind::Header,
                    "Section name size exceeds buffer size",
                ));
            }

            section_names.resize(sec_name_size, 0);
            accessor.read(sec_names_offset, &mut section_names)?;
            // reader.hpp:145-146
            if section_names.first() != Some(&0) {
                return Err(err(
                    ErrorKind::Header,
                    "Section name table must start with a null terminator",
                ));
            }
        }

        let number_of_sections = ehdr.e_shnum as usize;

        // validateNoSectionsOverlap (reader.hpp:205-247).
        let mut sorted_ranges: Vec<(usize, usize)> = Vec::with_capacity(number_of_sections); // {endOffset, secIdx}
        for i in 0..number_of_sections {
            let sec_header = &shdrs[i];
            let section_alignment = normalize_alignment(sec_header.sh_addralign);
            if !is_power_of_two(section_alignment) {
                return Err(err(
                    ErrorKind::Section,
                    "Section alignment is not a power of 2",
                ));
            }
            // TODO: E#220889 (reader.hpp:217)
            if sec_header.sh_offset == 0 || sec_header.sh_size == 0 {
                continue;
            }
            let section_offset = sec_header.sh_offset as usize;
            let section_size = sec_header.sh_size as usize;
            if section_offset > file_size {
                return Err(err(
                    ErrorKind::Range,
                    "Section offset is greater than the file itself",
                ));
            }
            if section_size > file_size - section_offset {
                return Err(err(
                    ErrorKind::Range,
                    "Section read would go over end of file",
                ));
            }
            sorted_ranges.push((section_offset + section_size, i));
        }
        sorted_ranges.sort();
        for i in 0..sorted_ranges.len().saturating_sub(1) {
            let end_current = sorted_ranges[i].0;
            let next_idx = sorted_ranges[i + 1].1;
            let next_offset = shdrs[next_idx].sh_offset as usize;
            if end_current > next_offset {
                return Err(err(ErrorKind::Range, "Section overlaps next section"));
            }
        }

        // reader.hpp:153-165: per-section name checks.
        for sec_header in &shdrs {
            let name_offset = sec_header.sh_name as usize;
            if name_offset >= section_names.len() {
                return Err(err(
                    ErrorKind::Header,
                    "Section name offset exceeds section name table",
                ));
            }
            let rest = &section_names[name_offset..];
            if !rest.contains(&0) {
                return Err(err(
                    ErrorKind::Header,
                    "Section name is not null-terminated within section name table",
                ));
            }
        }

        Ok(Reader {
            accessor,
            ehdr,
            shdrs,
            section_names,
        })
    }

    /// Reader::getHeader (reader.hpp:169-171).
    pub fn get_header(&self) -> &Ehdr64 {
        &self.ehdr
    }

    /// getSectionsNum (reader.hpp:173-182).
    pub fn get_sections_num(&self) -> usize {
        self.ehdr.e_shnum as usize
    }

    /// Section::getHeader (reader.hpp:40-42) via Reader::getSection
    /// (reader.hpp:184-188, RangeError on bad index).
    pub fn get_shdr(&self, index: usize) -> Result<Shdr64, LoaderError> {
        if index >= self.shdrs.len() {
            return Err(err(ErrorKind::Range, "Section index out of section number"));
        }
        Ok(self.shdrs[index])
    }

    /// Section::getName (reader.hpp:53-55).
    pub fn section_name(&self, index: usize) -> Result<&str, LoaderError> {
        let shdr = self.get_shdr(index)?;
        let name_offset = shdr.sh_name as usize;
        if name_offset >= self.section_names.len() {
            return Ok("");
        }
        let rest = &self.section_names[name_offset..];
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        Ok(std::str::from_utf8(&rest[..end]).unwrap_or(""))
    }

    /// Section::getEntriesNum<T> (reader.hpp:44-51).
    pub fn get_entries_num<T>(&self, index: usize) -> Result<usize, LoaderError> {
        let shdr = self.get_shdr(index)?;
        if shdr.sh_entsize != size_of::<T>() as u64 {
            return Err(err(
                ErrorKind::Section,
                "sh_entsize does not match expected entry type size",
            ));
        }
        if shdr.sh_size % size_of::<T>() as u64 != 0 {
            return Err(err(
                ErrorKind::Section,
                "section size is not divisible by expected entry type size",
            ));
        }
        Ok((shdr.sh_size / size_of::<T>() as u64) as usize)
    }

    /// Section::getData<T> (reader.hpp:60-66): reads the typed entries out of
    /// the section data (owned copies; see the vpux_loader module note).
    pub fn get_data<T: Copy>(&self, index: usize) -> Result<Vec<T>, LoaderError> {
        let shdr = self.get_shdr(index)?;
        if !has_memory_footprint(shdr.sh_type) {
            // reader.hpp:74-79: these carry no data in the file; the C++
            // getData would hand back a nullptr cast.
            return Ok(Vec::new());
        }
        let size = shdr.sh_size as usize;
        let mut buf = vec![0u8; size];
        self.accessor.read(shdr.sh_offset as usize, &mut buf)?;
        Ok(buf
            .chunks_exact(size_of::<T>())
            .map(|c| unsafe { (c.as_ptr() as *const T).read_unaligned() })
            .collect())
    }

    /// Raw section bytes (the Section::getData<uint8_t> shape).
    pub fn get_section_bytes(&self, index: usize) -> Result<Vec<u8>, LoaderError> {
        self.get_data::<u8>(index)
    }

    /// Section::getDataBuffer(cpuOnlyAccess) (reader.hpp:71-87).
    pub fn get_data_buffer(
        &self,
        bm: &dyn BufferManager,
        index: usize,
        cpu_only_access: bool,
    ) -> Result<Option<ManagedBuffer>, LoaderError> {
        let shdr = self.get_shdr(index)?;
        // SHT_NOBITS can have a size greater than the file; CMX_METADATA /
        // CMX_WORKSPACE do not contain data in the binary file.
        if !matches!(
            shdr.sh_type,
            SHT_NOBITS | VPU_SHT_CMX_METADATA | VPU_SHT_CMX_WORKSPACE
        ) {
            let section_alignment = normalize_alignment(shdr.sh_addralign);
            return Ok(Some(self.accessor.read_internal(
                bm,
                shdr.sh_offset as usize,
                &BufferSpecs::new(
                    section_alignment,
                    shdr.sh_size,
                    if cpu_only_access { 0 } else { shdr.sh_flags },
                ),
            )?));
        }
        Ok(None)
    }
}

// --- the convenience facade over the translated Reader ------------------------------

#[derive(Clone)]
pub struct SectionView {
    pub index: usize,
    pub name: String,
    pub shdr: Shdr64,
    pub data: Vec<u8>,
}

pub struct ElfFile {
    pub ehdr: Ehdr64,
    pub sections: Vec<SectionView>,
}

impl ElfFile {
    /// Parse + validate through the 1:1 Reader (DdrNeverEmplace accessor:
    /// owned copies, no emplacement), then materialize owned section views.
    pub fn parse(blob: &[u8]) -> Result<ElfFile, &'static str> {
        let reader = Reader::new(Box::new(DdrNeverEmplaceAccessManager::new(blob.to_vec())))
            .map_err(|_| "invalid ELF file")?;
        let mut sections = Vec::with_capacity(reader.get_sections_num());
        for i in 0..reader.get_sections_num() {
            let shdr = reader.get_shdr(i).map_err(|_| "section header error")?;
            let name = reader.section_name(i).unwrap_or("").to_string();
            let data = reader.get_section_bytes(i).unwrap_or_default();
            sections.push(SectionView {
                index: i,
                name,
                shdr,
                data,
            });
        }
        Ok(ElfFile {
            ehdr: *reader.get_header(),
            sections,
        })
    }

    pub fn find(&self, name: &str) -> Option<&SectionView> {
        self.sections.iter().find(|s| s.name == name)
    }

    pub fn find_by_type(&self, ty: u32) -> Vec<&SectionView> {
        self.sections
            .iter()
            .filter(|s| s.shdr.sh_type == ty)
            .collect()
    }

    pub fn symbols(&self, sec: &SectionView) -> Vec<Sym64> {
        sec.data
            .chunks_exact(size_of::<Sym64>())
            .map(|c| unsafe { (c.as_ptr() as *const Sym64).read_unaligned() })
            .collect()
    }

    pub fn relas(&self, sec: &SectionView) -> Vec<Rela64> {
        sec.data
            .chunks_exact(size_of::<Rela64>())
            .map(|c| unsafe { (c.as_ptr() as *const Rela64).read_unaligned() })
            .collect()
    }

    /// Resolve a symbol's name through the symtab's sh_link string table
    /// (the Reader tests' getSymbolName helper, writer_tests.cpp:45-51).
    pub fn symbol_name(&self, symtab: &SectionView, sym: &Sym64) -> String {
        let strtab = self
            .sections
            .get(symtab.shdr.sh_link as usize)
            .map(|s| s.data.clone())
            .unwrap_or_default();
        if sym.st_name as usize >= strtab.len() {
            return String::new();
        }
        let rest = &strtab[sym.st_name as usize..];
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::writer::Writer;

    #[test]
    fn reader_validation_paths() {
        // Empty / truncated inputs.
        assert!(ElfFile::parse(&[]).is_err());
        assert!(ElfFile::parse(&[0x7f, b'E', b'L', b'F']).is_err());

        // A well-formed tiny ELF.
        let mut writer = Writer::new();
        let sec = writer.add_binary_data_section::<u8>(".data", SHT_PROGBITS);
        writer.section_mut(sec).set_size(16);
        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();
        assert!(ElfFile::parse(&blob).is_ok());

        // Corrupt the magic -> "Incorrect ELF magic" (reader.hpp:106-107).
        let mut bad = blob.clone();
        bad[0] = 0;
        assert!(ElfFile::parse(&bad).is_err());

        // Corrupt e_shentsize -> header error (reader.hpp:108-109).
        let mut bad = blob.clone();
        bad[58] = 32; // e_shentsize
        assert!(ElfFile::parse(&bad).is_err());

        // e_shnum = 0 -> "No sections detected" (reader.hpp:112-113).
        let mut bad = blob.clone();
        bad[60] = 0;
        bad[61] = 0; // e_shnum
        assert!(ElfFile::parse(&bad).is_err());

        // Overlapping sections: make the .strtab sh_size cover the data
        // section's range -> "Section overlaps next section"
        // (reader.hpp:244-245).
        let elf = ElfFile::parse(&blob).unwrap();
        let strtab_idx = elf.ehdr.e_shstrndx as usize;
        let data_idx = elf.find(".data").unwrap().index;
        let mut bad = blob.clone();
        let strtab_off = (64 + strtab_idx * 64 + 32) as usize; // sh_size field
        let end = elf.sections[data_idx].shdr.sh_offset + elf.sections[data_idx].shdr.sh_size;
        bad[strtab_off..strtab_off + 8].copy_from_slice(&end.to_le_bytes());
        assert!(ElfFile::parse(&bad).is_err());

        // Section exceeding the file -> "Section read would go over end of
        // file" (reader.hpp:227-229).
        let mut bad = blob.clone();
        let size_off = (64 + data_idx * 64 + 32) as usize;
        bad[size_off..size_off + 8].copy_from_slice(&100000u64.to_le_bytes());
        assert!(ElfFile::parse(&bad).is_err());

        // Non-power-of-two alignment -> "Section alignment is not a power
        // of 2" (reader.hpp:214-215).
        let mut bad = blob.clone();
        let align_off = (64 + data_idx * 64 + 48) as usize;
        bad[align_off..align_off + 8].copy_from_slice(&3u64.to_le_bytes());
        assert!(ElfFile::parse(&bad).is_err());
    }

    #[test]
    fn entries_num_size_checks() {
        let mut writer = Writer::new();
        let sec = writer.add_binary_data_section::<u32>(".entries", SHT_PROGBITS);
        writer.section_mut(sec).set_size(12); // 3 x u32
        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();

        let reader = Reader::new(Box::new(DdrNeverEmplaceAccessManager::new(blob))).unwrap();
        let idx = (0..reader.get_sections_num())
            .find(|i| reader.section_name(*i).unwrap_or("") == ".entries")
            .unwrap();
        // matching entry size
        assert_eq!(reader.get_entries_num::<u32>(idx).unwrap(), 3);
        // mismatched entry size (reader.hpp:46-47)
        assert!(reader.get_entries_num::<u64>(idx).is_err());
    }
}
