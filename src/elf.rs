//! Minimal ELF64 writer/reader with the VPU extensions.
//!
//! Mirrors npu_compiler_elf/core (libnpu_elf): plain ELF64 LE, ET_REL,
//! EM_NONE (core/src/writer.cpp:161-181), plus the VPU section types/flags/
//! symbol types/relocation types from core/include/vpux_elf/types/
//! vpu_extensions.hpp.

#![allow(dead_code)]

use std::mem::size_of;

// --- standard ELF constants ------------------------------------------------

pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_STRTAB: u32 = 3;
pub const SHT_RELA: u32 = 4;
pub const SHT_NOTE: u32 = 7;

pub const SHF_WRITE: u64 = 0x1;
pub const SHF_ALLOC: u64 = 0x2;
pub const SHF_EXECINSTR: u64 = 0x4;
pub const SHF_INFO_LINK: u64 = 0x40;

pub const ET_REL: u16 = 1;
pub const EM_NONE: u16 = 0;

pub const STB_GLOBAL: u8 = 1;
pub const STT_OBJECT: u8 = 1;
/// VPU entry symbol type = STT_LOOS (vpu_extensions.hpp:203).
pub const VPU_STT_ENTRY: u8 = 10;

// --- VPU extensions (vpu_extensions.hpp) ------------------------------------

pub const VPU_SHT_NETDESC: u32 = 0x8aaaaaaa;
pub const VPU_SHT_PROF: u32 = 0x8aaaaaab;
pub const VPU_SHT_CMX_METADATA: u32 = 0x8aaaaaac;
pub const VPU_SHT_CMX_WORKSPACE: u32 = 0x8aaaaaad;
pub const VPU_SHT_PERF_METRICS: u32 = 0x8aaaaaae;
pub const VPU_SHT_PLATFORM_INFO: u32 = 0x8aaaaaaf;
pub const VPU_SHT_COMPILER_HASH: u32 = 0x8aaaaab0;
pub const VPU_SHT_DMA_SYMBOLS: u32 = 0x8aaaaab1;
pub const VPU_SHT_COMPATIBILITY_STRING: u32 = 0x8aaaaab2;
pub const VPU_SHT_HPI: u32 = 0x8aaaaab3;

pub const VPU_SHF_JIT: u64 = 0x0010_0000;
pub const VPU_SHF_USERINPUT: u64 = 0x0020_0000;
pub const VPU_SHF_USEROUTPUT: u64 = 0x0040_0000;
pub const VPU_SHF_PROFOUTPUT: u64 = 0x0080_0000;
pub const VPU_SHF_PROC_DPU: u64 = 0x1000_0000;
pub const VPU_SHF_PROC_DMA: u64 = 0x2000_0000;
pub const VPU_SHF_PROC_SHAVE: u64 = 0x4000_0000;

/// Dst(u64) = S + A (vpu_extensions.hpp:23).
pub const R_VPU_64: u32 = 0;
/// Note type for the Mapped-Inference version note (vpu_extensions.hpp:260).
pub const NT_NPU_MPI_VERSION: u32 = 0xA000;

/// 64-byte VPU address alignment (vpu_extensions.hpp:256).
pub const VPU_SH_ADDR_ALIGN_FOR_VPU: u64 = 64;

// --- ELF structures -----------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Ehdr64 {
    pub e_ident: [u8; 16],
    pub e_type: u16,
    pub e_machine: u16,
    pub e_version: u32,
    pub e_entry: u64,
    pub e_phoff: u64,
    pub e_shoff: u64,
    pub e_flags: u32,
    pub e_ehsize: u16,
    pub e_phentsize: u16,
    pub e_phnum: u16,
    pub e_shentsize: u16,
    pub e_shnum: u16,
    pub e_shstrndx: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Shdr64 {
    pub sh_name: u32,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub sh_addr: u64,
    pub sh_offset: u64,
    pub sh_size: u64,
    pub sh_link: u32,
    pub sh_info: u32,
    pub sh_addralign: u64,
    pub sh_entsize: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Sym64 {
    pub st_name: u32,
    pub st_info: u8,
    pub st_other: u8,
    pub st_shndx: u16,
    pub st_value: u64,
    pub st_size: u64,
}

impl Sym64 {
    pub fn info(bind: u8, type_: u8) -> u8 {
        (bind << 4) | type_
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Rela64 {
    pub r_offset: u64,
    pub r_info: u64,
    pub r_addend: i64,
}

impl Rela64 {
    pub fn new(offset: u64, sym: u32, rtype: u32, addend: i64) -> Rela64 {
        Rela64 {
            r_offset: offset,
            r_info: ((sym as u64) << 32) | rtype as u64,
            r_addend: addend,
        }
    }
}

pub const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];

// --- writer -------------------------------------------------------------------

pub struct SectionSpec {
    pub name: &'static str,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub sh_align: u64,
    pub sh_entsize: u64,
    pub data: Vec<u8>,
    /// Resolved after all sections are registered: name of the linked section.
    pub link: Option<&'static str>,
    /// Resolved after all sections are registered: name of the sh_info section.
    pub info: Option<&'static str>,
}

impl SectionSpec {
    pub fn new(
        name: &'static str,
        sh_type: u32,
        sh_flags: u64,
        sh_align: u64,
        data: Vec<u8>,
    ) -> SectionSpec {
        SectionSpec {
            name,
            sh_type,
            sh_flags,
            sh_align,
            sh_entsize: 0,
            data,
            link: None,
            info: None,
        }
    }
}

/// Serialize sections into an ELF64 LE image, layout mirroring
/// libnpu_elf's writer: e_ident, section data back to back (each aligned),
/// then the section header table.
pub fn build_elf(sections: Vec<SectionSpec>) -> Vec<u8> {
    // The null section (index 0) is implicit; build the name string table.
    let mut shstrtab: Vec<u8> = vec![0];
    let mut name_offsets = Vec::new();
    for s in &sections {
        name_offsets.push(shstrtab.len() as u32);
        shstrtab.extend_from_slice(s.name.as_bytes());
        shstrtab.push(0);
    }
    // Append the .shstrtab itself.
    let shstrtab_name_off = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");
    let shstrtab_data = shstrtab;

    let n = sections.len();
    let shstrtab_index = (n + 1) as u16; // after null + n sections

    let mut out: Vec<u8> = vec![0; size_of::<Ehdr64>()]; // header placeholder
    let ehsize = size_of::<Ehdr64>() as u64;
    let shentsize = size_of::<Shdr64>() as u64;

    let mut offsets = Vec::with_capacity(n);
    for s in &sections {
        let align = s.sh_align.max(1);
        while out.len() % align as usize != 0 {
            out.push(0);
        }
        offsets.push(out.len() as u64);
        out.extend_from_slice(&s.data);
    }
    let shstrtab_offset = out.len() as u64;
    out.extend_from_slice(&shstrtab_data);

    // Section header table.
    while out.len() % 8 != 0 {
        out.push(0);
    }
    let shoff = out.len() as u64;

    let put_shdr = |out: &mut Vec<u8>, shdr: &Shdr64| {
        let bytes = unsafe {
            std::slice::from_raw_parts(shdr as *const _ as *const u8, size_of::<Shdr64>())
        };
        out.extend_from_slice(bytes);
    };

    // Section 0: SHT_NULL.
    put_shdr(&mut out, &Shdr64::default());

    for (i, s) in sections.iter().enumerate() {
        let link = s
            .link
            .map(|name| section_index(&sections, name) as u32)
            .unwrap_or(0);
        let info = s
            .info
            .map(|name| section_index(&sections, name) as u32)
            .unwrap_or(0);
        put_shdr(
            &mut out,
            &Shdr64 {
                sh_name: name_offsets[i],
                sh_type: s.sh_type,
                sh_flags: s.sh_flags,
                sh_addr: 0,
                sh_offset: offsets[i],
                sh_size: s.data_len(),
                sh_link: link,
                sh_info: info,
                sh_addralign: s.sh_align,
                sh_entsize: s.sh_entsize,
            },
        );
    }

    // .shstrtab header.
    put_shdr(
        &mut out,
        &Shdr64 {
            sh_name: shstrtab_name_off,
            sh_type: SHT_STRTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: shstrtab_offset,
            sh_size: shstrtab_data.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
    );

    // ELF header at the front.
    let mut ehdr = Ehdr64 {
        e_type: ET_REL,
        e_machine: EM_NONE,
        e_version: 0,
        e_entry: 0,
        e_phoff: 0,
        e_shoff: shoff,
        e_flags: 0,
        e_ehsize: ehsize as u16,
        e_phentsize: 0,
        e_phnum: 0,
        e_shentsize: shentsize as u16,
        e_shnum: (n + 2) as u16,
        e_shstrndx: shstrtab_index,
        e_ident: [0; 16],
    };
    ehdr.e_ident[..4].copy_from_slice(&ELF_MAGIC);
    ehdr.e_ident[4] = 2; // ELFCLASS64
    ehdr.e_ident[5] = 1; // ELFDATA2LSB
    ehdr.e_ident[6] = 1; // EV_CURRENT (ident only)
    let eh_bytes =
        unsafe { std::slice::from_raw_parts(&ehdr as *const _ as *const u8, size_of::<Ehdr64>()) };
    out[..size_of::<Ehdr64>()].copy_from_slice(eh_bytes);
    out
}

trait DataLen {
    fn data_len(&self) -> u64;
}
impl DataLen for SectionSpec {
    fn data_len(&self) -> u64 {
        self.data.len() as u64
    }
}

fn section_index(sections: &[SectionSpec], name: &str) -> usize {
    sections
        .iter()
        .position(|s| s.name == name)
        .unwrap_or_else(|| panic!("unknown section {name}"))
        + 1 // +1 for the implicit SHT_NULL at index 0
}

// --- reader -------------------------------------------------------------------

#[derive(Clone)]
pub struct SectionView {
    pub index: usize,
    pub name: String,
    pub shdr: Shdr64,
    pub data: Vec<u8>,
}

pub struct ElfFile {
    pub sections: Vec<SectionView>,
}

impl ElfFile {
    pub fn parse(blob: &[u8]) -> Result<ElfFile, &'static str> {
        if blob.len() < size_of::<Ehdr64>() || blob[..4] != ELF_MAGIC {
            return Err("not an ELF file");
        }
        let ehdr = unsafe { *(blob.as_ptr() as *const Ehdr64) };
        if ehdr.e_ident[4] != 2 || ehdr.e_ident[5] != 1 {
            return Err("not ELF64 LE");
        }
        if ehdr.e_shentsize as usize != size_of::<Shdr64>() {
            return Err("bad shentsize");
        }
        let mut sections = Vec::new();
        let shoff = ehdr.e_shoff as usize;
        for i in 0..ehdr.e_shnum as usize {
            let ho = shoff + i * size_of::<Shdr64>();
            if ho + size_of::<Shdr64>() > blob.len() {
                return Err("section header out of bounds");
            }
            let shdr = unsafe { *(blob.as_ptr().add(ho) as *const Shdr64) };
            let (start, end) = (shdr.sh_offset as usize, (shdr.sh_offset + shdr.sh_size) as usize);
            if shdr.sh_type == SHT_NULL || end > blob.len() || start > end {
                sections.push(SectionView {
                    index: i,
                    name: String::new(),
                    shdr,
                    data: Vec::new(),
                });
                continue;
            }
            sections.push(SectionView {
                index: i,
                name: String::new(),
                shdr,
                data: blob[start..end].to_vec(),
            });
        }
        // Resolve names via e_shstrndx.
        let strndx = ehdr.e_shstrndx as usize;
        if strndx < sections.len() {
            let strtab = sections[strndx].data.clone();
            for s in sections.iter_mut() {
                if s.shdr.sh_name as usize <= strtab.len() {
                    let rest = &strtab[s.shdr.sh_name as usize..];
                    if let Some(nul) = rest.iter().position(|&b| b == 0) {
                        s.name = String::from_utf8_lossy(&rest[..nul]).into_owned();
                    }
                }
            }
        }
        Ok(ElfFile { sections })
    }

    pub fn find(&self, name: &str) -> Option<&SectionView> {
        self.sections.iter().find(|s| s.name == name)
    }

    pub fn find_by_type(&self, ty: u32) -> Vec<&SectionView> {
        self.sections.iter().filter(|s| s.shdr.sh_type == ty).collect()
    }

    pub fn symbols(&self, sec: &SectionView) -> Vec<Sym64> {
        sec.data
            .chunks_exact(size_of::<Sym64>())
            .map(|c| unsafe { *(c.as_ptr() as *const Sym64) })
            .collect()
    }

    pub fn relas(&self, sec: &SectionView) -> Vec<Rela64> {
        sec.data
            .chunks_exact(size_of::<Rela64>())
            .map(|c| unsafe { *(c.as_ptr() as *const Rela64) })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn elf_struct_sizes() {
        assert_eq!(size_of::<Ehdr64>(), 64);
        assert_eq!(size_of::<Shdr64>(), 64);
        assert_eq!(size_of::<Sym64>(), 24);
        assert_eq!(size_of::<Rela64>(), 24);
    }

    #[test]
    fn build_then_parse_roundtrip() {
        let sections = vec![
            SectionSpec::new("data.a", SHT_PROGBITS, SHF_ALLOC, 64, vec![1u8; 64]),
            SectionSpec::new("data.b", SHT_PROGBITS, SHF_ALLOC, 8, vec![2u8; 16]),
        ];
        let blob = build_elf(sections);
        let elf = ElfFile::parse(&blob).unwrap();
        assert_eq!(elf.find("data.a").unwrap().data, vec![1u8; 64]);
        assert_eq!(elf.find("data.b").unwrap().data, vec![2u8; 16]);
        assert_eq!(elf.find(".shstrtab").unwrap().data.len() % 1, 0);
        let a = elf.find("data.a").unwrap();
        assert_eq!(a.shdr.sh_flags, SHF_ALLOC);
        assert_eq!(a.shdr.sh_addralign, 64);
    }
}
