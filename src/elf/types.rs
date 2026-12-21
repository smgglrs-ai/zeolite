//! vpux_elf core types, 1:1 from npu_compiler_elf/core/include/vpux_elf/types/:
//! data_types.hpp, elf_header.hpp, section_header.hpp, symbol_entry.hpp,
//! relocation_entry.hpp, elf_structs.hpp, vpu_extensions.hpp (ALL constants),
//! dma_symbol_entry.hpp.
//!
//! Rust naming: the C++ `using ELFHeader = Elf64_Ehdr` family maps to
//! same-layout structs kept under their historical zeolite names (Ehdr64,
//! Shdr64, Sym64, Rela64) with C++-name aliases below, so the rest of the
//! crate keeps compiling unchanged.

#![allow(dead_code)]
// The Elf_Half/Elf64_Addr typedefs mirror libelf's C spellings
// verbatim (data_types.hpp:12-24).
#![allow(non_camel_case_types)]
#![allow(unused_imports)]

use std::mem::size_of;

// --- data_types.hpp:12-24 -------------------------------------------------------

pub type Elf_Half = u16;
pub type Elf_Sword = i32;
pub type Elf_Word = u32;
pub type Elf_Xword = u64;
pub type Elf_Sxword = i64;
pub type Elf32_Addr = u32;
pub type Elf32_Off = u32;
pub type Elf64_Addr = u64;
pub type Elf64_Off = u64;

// --- elf_header.hpp:19-72 -------------------------------------------------------

// File identification (elf_header.hpp:20-30).
pub const EI_MAG0: u8 = 0;
pub const EI_MAG1: u8 = 1;
pub const EI_MAG2: u8 = 2;
pub const EI_MAG3: u8 = 3;
pub const EI_CLASS: u8 = 4;
pub const EI_DATA: u8 = 5;
pub const EI_VERSION: u8 = 6;
pub const EI_OSABI: u8 = 7;
pub const EI_ABIVERSION: u8 = 8;
pub const EI_PAD: u8 = 9;
pub const EI_NIDENT: usize = 16;

// ELF magic values (elf_header.hpp:32-36).
pub const ELFMAG0: u8 = 0x7f;
pub const ELFMAG1: u8 = b'E';
pub const ELFMAG2: u8 = b'L';
pub const ELFMAG3: u8 = b'F';
pub const ELF_MAGIC: [u8; 4] = [ELFMAG0, ELFMAG1, ELFMAG2, ELFMAG3];

// File class (elf_header.hpp:38-41).
pub const ELFCLASSNONE: u8 = 0;
pub const ELFCLASS32: u8 = 1;
pub const ELFCLASS64: u8 = 2;

// Data encoding (elf_header.hpp:43-46).
pub const ELFDATANONE: u8 = 0;
pub const ELFDATA2LSB: u8 = 1;
pub const ELFDATA2MSB: u8 = 2;

// File types (elf_header.hpp:53-63).
pub const ET_NONE: Elf_Half = 0;
pub const ET_REL: Elf_Half = 1;
pub const ET_EXEC: Elf_Half = 2;
pub const ET_DYN: Elf_Half = 3;
pub const ET_CORE: Elf_Half = 4;
pub const ET_LOSUNW: Elf_Half = 0xfefe;
pub const ET_SUNW_ANCILLARY: Elf_Half = 0xfefe;
pub const ET_HISUNW: Elf_Half = 0xfefd;
pub const ET_LOPROC: Elf_Half = 0xff00;
pub const ET_HIPROC: Elf_Half = 0xffff;

// Machine types (elf_header.hpp:65-70).
pub const EM_NONE: Elf_Half = 0;
pub const EM_SPARC: Elf_Half = 2;
pub const EM_386: Elf_Half = 3;
pub const EM_SPARC32PLUS: Elf_Half = 18;
pub const EM_SPARCV9: Elf_Half = 43;
pub const EM_AMD64: Elf_Half = 62;

pub const EV_NONE: Elf_Word = 0;

/// elf_header.hpp:74-89 (Elf64_Ehdr).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Ehdr64 {
    pub e_ident: [u8; EI_NIDENT],
    pub e_type: Elf_Half,
    pub e_machine: Elf_Half,
    pub e_version: Elf_Word,
    pub e_entry: Elf64_Addr,
    pub e_phoff: Elf64_Off,
    pub e_shoff: Elf64_Off,
    pub e_flags: Elf_Word,
    pub e_ehsize: Elf_Half,
    pub e_phentsize: Elf_Half,
    pub e_phnum: Elf_Half,
    pub e_shentsize: Elf_Half,
    pub e_shnum: Elf_Half,
    pub e_shstrndx: Elf_Half,
}

/// elf_header.hpp:91-106 (Elf32_Ehdr).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Elf32_Ehdr {
    pub e_ident: [u8; EI_NIDENT],
    pub e_type: Elf_Half,
    pub e_machine: Elf_Half,
    pub e_version: Elf_Word,
    pub e_entry: Elf32_Addr,
    pub e_phoff: Elf32_Off,
    pub e_shoff: Elf32_Off,
    pub e_flags: Elf_Word,
    pub e_ehsize: Elf_Half,
    pub e_phentsize: Elf_Half,
    pub e_phnum: Elf_Half,
    pub e_shentsize: Elf_Half,
    pub e_shnum: Elf_Half,
    pub e_shstrndx: Elf_Half,
}

// --- section_header.hpp:19-61 ---------------------------------------------------

// Section types (section_header.hpp:20-35).
pub const SHT_NULL: Elf_Word = 0;
pub const SHT_PROGBITS: Elf_Word = 1;
pub const SHT_SYMTAB: Elf_Word = 2;
pub const SHT_STRTAB: Elf_Word = 3;
pub const SHT_RELA: Elf_Word = 4;
pub const SHT_HASH: Elf_Word = 5;
pub const SHT_DYNAMIC: Elf_Word = 6;
pub const SHT_NOTE: Elf_Word = 7;
pub const SHT_NOBITS: Elf_Word = 8;
pub const SHT_REL: Elf_Word = 9;
pub const SHT_SHLIB: Elf_Word = 10;
pub const SHT_DYNSYM: Elf_Word = 11;
pub const SHT_LOPROC: Elf_Word = 0x70000000;
pub const SHT_HIPROC: Elf_Word = 0x7fffffff;
pub const SHT_LOUSER: Elf_Word = 0x80000000;
pub const SHT_HIUSER: Elf_Word = 0xffffffff;

// Section flags (section_header.hpp:37-49).
pub const SHF_NONE: Elf_Xword = 0x0;
pub const SHF_WRITE: Elf_Xword = 0x1;
pub const SHF_ALLOC: Elf_Xword = 0x2;
pub const SHF_EXECINSTR: Elf_Xword = 0x4;
pub const SHF_INFO_LINK: Elf_Xword = 0x40;
pub const SHF_MASKOS: Elf_Xword = 0xff00000;
pub const SHF_MASKPROC: Elf_Xword = 0xf0000000;

// Special section indexes (section_header.hpp:51-61).
pub const SHN_UNDEF: Elf_Word = 0;
pub const SHN_LORESERVE: Elf_Word = 0xff00;
pub const SHN_LOPROC: Elf_Word = 0xff00;
pub const SHN_HIPROC: Elf_Word = 0xff1f;
pub const SHN_LOOS: Elf_Word = 0xff20;
pub const SHN_HIOS: Elf_Word = 0xff3f;
pub const SHN_ABS: Elf_Word = 0xfff1;
pub const SHN_COMMON: Elf_Word = 0xfff2;
pub const SHN_XINDEX: Elf_Word = 0xffff;
pub const SHN_HIRESERVE: Elf_Word = 0xffff;

/// section_header.hpp:63-74 (Elf64_Shdr).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Shdr64 {
    pub sh_name: Elf_Word,
    pub sh_type: Elf_Word,
    pub sh_flags: Elf_Xword,
    pub sh_addr: Elf64_Addr,
    pub sh_offset: Elf64_Off,
    pub sh_size: Elf_Xword,
    pub sh_link: Elf_Word,
    pub sh_info: Elf_Word,
    pub sh_addralign: Elf_Xword,
    pub sh_entsize: Elf_Xword,
}

/// section_header.hpp:76-87 (Elf32_Shdr).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Elf32_Shdr {
    pub sh_name: Elf_Word,
    pub sh_type: Elf_Word,
    pub sh_flags: Elf_Word,
    pub sh_addr: Elf32_Addr,
    pub sh_offset: Elf32_Off,
    pub sh_size: Elf_Word,
    pub sh_link: Elf_Word,
    pub sh_info: Elf_Word,
    pub sh_addralign: Elf_Word,
    pub sh_entsize: Elf_Word,
}

// --- elf_note (section_header.hpp:91-108) ---------------------------------------

/// Standard GNU format for SHT_NOTE ABI-version sections
/// (section_header.hpp:93-99).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VersionNote {
    pub n_namesz: u32,
    pub n_descz: u32,
    pub n_type: u32,
    pub n_name: [u8; 4],
    pub n_desc: [u32; 4],
}

// Standard values for the n_type field of NOTE sections
// (section_header.hpp:101-106).
pub const NT_GNU_ABI_TAG: u32 = 1;
pub const NT_GNU_HWCAP: u32 = 2;
pub const NT_GNU_BUILD_ID: u32 = 3;
pub const NT_GNU_GOLD_VERSION: u32 = 4;
pub const NT_GNU_PROPERTY_TYPE_0: u32 = 5;

// --- symbol_entry.hpp:19-49 -----------------------------------------------------

// Symbol binding (symbol_entry.hpp:20-26).
pub const STB_LOCAL: u8 = 0;
pub const STB_GLOBAL: u8 = 1;
pub const STB_WEAK: u8 = 2;
pub const STB_LOOS: u8 = 10;
pub const STB_HIOS: u8 = 12;
pub const STB_LOPROC: u8 = 13;
pub const STB_HIPROC: u8 = 15;

// Symbol types (symbol_entry.hpp:28-40).
pub const STT_NOTYPE: u8 = 0;
pub const STT_OBJECT: u8 = 1;
pub const STT_FUNC: u8 = 2;
pub const STT_SECTION: u8 = 3;
pub const STT_FILE: u8 = 4;
pub const STT_COMMON: u8 = 5;
pub const STT_TLS: u8 = 6;
pub const STT_LOOS: u8 = 10;
pub const STT_HIOS: u8 = 12;
pub const STT_LOPROC: u8 = 13;
pub const STT_SPARC_REGISTER: u8 = 13;
pub const STT_HIPROC: u8 = 15;

// Symbol visibility (symbol_entry.hpp:42-49).
pub const STV_DEFAULT: u8 = 0;
pub const STV_INTERNAL: u8 = 1;
pub const STV_HIDDEN: u8 = 2;
pub const STV_PROTECTED: u8 = 3;
pub const STV_EXPORTED: u8 = 4;
pub const STV_SINGLETON: u8 = 5;
pub const STV_ELIMINATE: u8 = 6;

/// symbol_entry.hpp:51-58 (Elf64_Sym).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Sym64 {
    pub st_name: Elf_Word,
    pub st_info: u8,
    pub st_other: u8,
    pub st_shndx: Elf_Half,
    pub st_value: Elf64_Addr,
    pub st_size: Elf_Xword,
}

/// symbol_entry.hpp:60-67 (Elf32_Sym).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Elf32_Sym {
    pub st_name: Elf_Word,
    pub st_value: Elf32_Addr,
    pub st_size: Elf_Word,
    pub st_info: u8,
    pub st_other: u8,
    pub st_shndx: Elf_Half,
}

/// Extract symbol binding attributes from info (symbol_entry.cpp:13-15).
pub fn elf64_st_bind(info: Elf_Xword) -> Elf_Xword {
    info >> 4
}

/// Extract symbol type from info (symbol_entry.cpp:18-20).
pub fn elf64_st_type(info: Elf_Xword) -> Elf_Xword {
    info & 0xf
}

/// Pack symbol binding attributes and symbol type into info
/// (symbol_entry.cpp:23-25).
pub fn elf64_st_info(bind: Elf_Xword, type_: Elf_Xword) -> Elf_Xword {
    (bind << 4) + (type_ & 0xf)
}

/// Zero out all bits of visibility that have no defined meaning
/// (symbol_entry.cpp:28-30).
pub fn elf64_st_visibility(visibility: u8) -> u8 {
    visibility & 0x3
}

// --- relocation_entry.hpp:19-51 --------------------------------------------------

/// relocation_entry.hpp:19-22 (Elf64_Rel).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Rel64 {
    pub r_offset: Elf64_Addr,
    pub r_info: Elf_Xword,
}

/// relocation_entry.hpp:24-28 (Elf64_Rela).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Rela64 {
    pub r_offset: Elf64_Addr,
    pub r_info: Elf_Xword,
    pub r_addend: Elf_Sxword,
}

/// relocation_entry.hpp:30-33 (Elf32_Rel).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Elf32_Rel {
    pub r_offset: Elf32_Addr,
    pub r_info: Elf_Word,
}

/// relocation_entry.hpp:35-39 (Elf32_Rela).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Elf32_Rela {
    pub r_offset: Elf32_Addr,
    pub r_info: Elf_Word,
    pub r_addend: Elf_Sword,
}

/// Extract symbol index from info (relocation_entry.cpp:13-15).
pub fn elf64_r_sym(info: Elf_Xword) -> Elf_Word {
    (info >> 32) as Elf_Word
}

/// Extract relocation type from info (relocation_entry.cpp:18-20).
pub fn elf64_r_type(info: Elf_Xword) -> Elf_Word {
    info as Elf_Word
}

/// Pack relocation type and symbol index into info
/// (relocation_entry.cpp:23-25).
pub fn elf64_r_info(sym: Elf_Word, type_: Elf_Word) -> Elf_Xword {
    ((sym as Elf_Xword) << 32) + type_ as Elf_Xword
}

// --- elf_structs.hpp:18-39 --------------------------------------------------------

/// elf_structs.hpp:18. Only the Elf64 parameterization is used by the core
/// library; Elf32 keeps its C++ name for the pin tests.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ElfBitness {
    Elf32 = 32,
    Elf64 = 64,
}

/// elf_structs.hpp:33-39 (ElfTypes<Elf64>).
pub type ELFHeader = Ehdr64;
pub type SectionHeader = Shdr64;
pub type SymbolEntry = Sym64;
pub type RelocationEntry = Rel64;
pub type RelocationAEntry = Rela64;

// --- vpu_extensions.hpp:14-261 ----------------------------------------------------

// Relocation types (vpu_extensions.hpp:23-197). Formulas in the doc comments
// are the C++ ones; the loader implements them in vpux_loader.rs.

/// Originated from DMA src and dst field; also used for MappedInference
/// fields relocations. Formula: Dst = S + A (vpu_extensions.hpp:23).
pub const R_VPU_64: Elf_Word = 0;
/// DMA link_address relocation, DDR case. Formula: Dst |= S + A
/// (vpu_extensions.hpp:27).
pub const R_VPU_64_OR: Elf_Word = 1;
/// DMA link_address relocation, CMX slot case (vpu_extensions.hpp:29-37).
pub const R_VPU_DISP40_RTM: Elf_Word = 2;
/// Barriers relocation. Formula: Dst <<= S (vpu_extensions.hpp:41).
pub const R_VPU_64_LSHIFT: Elf_Word = 3;
/// R_VPU_64 for a uint32_t* target (vpu_extensions.hpp:44).
pub const R_VPU_32: Elf_Word = 4;
/// invariant_addr field of variant (vpu_extensions.hpp:46-51).
pub const R_VPU_32_RTM: Elf_Word = 5;
/// weight_table_offset field of variant. Formula: Dst += S + A
/// (vpu_extensions.hpp:55).
pub const R_VPU_32_SUM: Elf_Word = 6;
/// pt_base/sp_base fields of invariant (vpu_extensions.hpp:57-59).
pub const R_VPU_32_MULTICAST_BASE: Elf_Word = 7;
/// base_adr field of invariant (vpu_extensions.hpp:61-63).
pub const R_VPU_32_MULTICAST_BASE_SUB: Elf_Word = 8;
/// cast_offset field of invariant (vpu_extensions.hpp:65-74).
pub const R_VPU_DISP28_MULTICAST_OFFSET: Elf_Word = 9;
/// cast_enable field of invariant (vpu_extensions.hpp:76-85).
pub const R_VPU_DISP4_MULTICAST_OFFSET_CMP: Elf_Word = 10;
/// BarriersCountConfig::real_id_ relocation. Formula: Dst += S + A
/// (vpu_extensions.hpp:89).
pub const R_VPU_16_SUM: Elf_Word = 1011;
/// DMA list relocations, DDR case. Formula: Dst *= S (vpu_extensions.hpp:93).
pub const R_VPU_64_MULT: Elf_Word = 1012;
/// Marking the active DMA list. Formula: Dst *= A - S (vpu_extensions.hpp:97).
pub const R_VPU_64_MULT_SUB: Elf_Word = 1013;

// NPU 4000 specific DPU relocs (vpu_extensions.hpp:99-197).
/// act_offset field of DPU invariant (vpu_extensions.hpp:106).
pub const R_VPU_LO_21: Elf_Word = 11;
/// weight_start field of DPU variant (vpu_extensions.hpp:111).
pub const R_VPU_LO_21_SUM: Elf_Word = 12;
/// sp_base field of DPU invariant (vpu_extensions.hpp:116).
pub const R_VPU_LO_21_MULTICAST_BASE: Elf_Word = 13;
/// Variant to Invariant link (vpu_extensions.hpp:121).
pub const R_VPU_16_LSB_21_RSHIFT_5: Elf_Word = 14;
/// weight_start field of DPU Variant (vpu_extensions.hpp:126).
pub const R_VPU_LO_21_RSHIFT_4: Elf_Word = 15;
/// hwp_cmx_mem_addr field of DPU Invariant (vpu_extensions.hpp:131).
pub const R_VPU_CMX_LOCAL_RSHIFT_5: Elf_Word = 16;
/// Tile select relocations (vpu_extensions.hpp:136).
pub const R_VPU_32_BIT_OR_B21_B26_UNSET: Elf_Word = 17;
/// Tile select relocations, 64-bit (vpu_extensions.hpp:141).
pub const R_VPU_64_BIT_OR_B21_B26_UNSET: Elf_Word = 18;
/// Variant to Invariant link, shifted (vpu_extensions.hpp:146).
pub const R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_16: Elf_Word = 19;
/// Preemption workaround (vpu_extensions.hpp:148-152).
pub const R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_CUSTOM: Elf_Word = 20;
/// M2I HWP address high part (vpu_extensions.hpp:156).
pub const R_VPU_32_BIT_OR_B21_B26_UNSET_HIGH_16: Elf_Word = 21;
/// M2I HWP address low part (vpu_extensions.hpp:161).
pub const R_VPU_32_BIT_OR_B21_B26_UNSET_LOW_16: Elf_Word = 22;
/// DMA Accelerator bitmapBaseAddr[30:4] (vpu_extensions.hpp:164-169).
pub const R_VPU_HIGH_27_BIT_OR: Elf_Word = 23;
/// dyn_scale_fetch_addr[18:0] (vpu_extensions.hpp:171-175).
pub const R_VPU_32_OR_LO_19_LSB_21_RSHIFT_2: Elf_Word = 24;
/// All src DMA descriptor fields for dynamic strides
/// (vpu_extensions.hpp:177-184).
pub const R_VPU_DMA_TASK_INPUT: Elf_Word = 25;
/// All dst DMA descriptor fields for dynamic strides
/// (vpu_extensions.hpp:186-193).
pub const R_VPU_DMA_TASK_OUTPUT: Elf_Word = 26;
/// vpu_extensions.hpp:195.
pub const R_VPU_DMA_TASK_INPUT_BIT: Elf_Word = 27;
/// vpu_extensions.hpp:197.
pub const R_VPU_DMA_TASK_OUTPUT_BIT: Elf_Word = 28;

// Symbol types (vpu_extensions.hpp:203).
pub const VPU_STT_ENTRY: u8 = STT_LOOS;

// Section types (vpu_extensions.hpp:209-218).
pub const VPU_SHT_NETDESC: Elf_Word = 0x8aaaaaaa;
pub const VPU_SHT_PROF: Elf_Word = 0x8aaaaaab;
pub const VPU_SHT_CMX_METADATA: Elf_Word = 0x8aaaaaac;
pub const VPU_SHT_CMX_WORKSPACE: Elf_Word = 0x8aaaaaad;
pub const VPU_SHT_PERF_METRICS: Elf_Word = 0x8aaaaaae;
pub const VPU_SHT_PLATFORM_INFO: Elf_Word = 0x8aaaaaaf;
pub const VPU_SHT_COMPILER_HASH: Elf_Word = 0x8aaaaab0;
pub const VPU_SHT_DMA_SYMBOLS: Elf_Word = 0x8aaaaab1;
pub const VPU_SHT_COMPATIBILITY_STRING: Elf_Word = 0x8aaaaab2;
pub const VPU_SHT_HPI: Elf_Word = 0x8aaaaab3;

// Section flags (vpu_extensions.hpp:224-230).
pub const VPU_SHF_JIT: Elf_Xword = 0x100000;
pub const VPU_SHF_USERINPUT: Elf_Xword = 0x200000;
pub const VPU_SHF_USEROUTPUT: Elf_Xword = 0x400000;
pub const VPU_SHF_PROFOUTPUT: Elf_Xword = 0x800000;
pub const VPU_SHF_PROC_DPU: Elf_Xword = 0x10000000;
pub const VPU_SHF_PROC_DMA: Elf_Xword = 0x20000000;
pub const VPU_SHF_PROC_SHAVE: Elf_Xword = 0x40000000;

// Special section indexes (vpu_extensions.hpp:236).
pub const VPU_RT_SYMTAB: Elf_Word = SHN_LOOS;

// Run-time owned symtab indexes (vpu_extensions.hpp:242-249).
pub const VPU_NNRD_SYM_NNCXM_SLICE_BASE_ADDR: Elf_Word = 0;
pub const VPU_NNRD_SYM_RTM_IVAR: Elf_Word = 1;
pub const VPU_NNRD_SYM_RTM_ACT: Elf_Word = 2;
pub const VPU_NNRD_SYM_RTM_DMA0: Elf_Word = 3;
pub const VPU_NNRD_SYM_RTM_DMA1: Elf_Word = 4;
pub const VPU_NNRD_SYM_FIFO_BASE: Elf_Word = 5;
pub const VPU_NNRD_SYM_BARRIERS_START: Elf_Word = 6;
pub const VPU_NNRD_SYM_HW_REGISTER: Elf_Word = 7;

// VPU constants (vpu_extensions.hpp:255-256).
pub const VPU_SH_INFO_FOR_VPU: Elf_Word = 0;
pub const VPU_SH_ADDR_ALIGN_FOR_VPU: Elf_Word = 64;

/// Custom value for the n_type field of SHT_NOTE (vpu_extensions.hpp:260).
pub const NT_NPU_MPI_VERSION: u32 = 0xA000;

// --- dma_symbol_entry.hpp:16-44 ---------------------------------------------------

pub const DMA_SYMBOL_MAX_TENSOR_DIMENSIONS: usize = 6; // dma_symbol_entry.hpp:18

/// DmaSymbolEntry (dma_symbol_entry.hpp:20-31), packed layout, 144 bytes,
/// align 8 (static_asserts at dma_symbol_entry.hpp:33-34).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct DmaSymbolEntry {
    pub io_index: u32,
    /// padding to align the next member to 8 bytes
    pub reserved: [u8; 4],
    pub address: u64,
    pub shapes: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub strides: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub tile_offsets: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub dma_shapes: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    pub dma_strides: [u32; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
    /// Can be interpreted as bit or byte size depending on relocation type.
    pub dma_size: u32,
    /// padding to make the struct size a multiple of 8 bytes
    pub reserved2: [u8; 4],
}

impl Default for DmaSymbolEntry {
    fn default() -> Self {
        DmaSymbolEntry {
            io_index: 0,
            reserved: [0; 4],
            address: 0,
            shapes: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            strides: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            tile_offsets: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            dma_shapes: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            dma_strides: [0; DMA_SYMBOL_MAX_TENSOR_DIMENSIONS],
            dma_size: 0,
            reserved2: [0; 4],
        }
    }
}

impl Rela64 {
    /// Convenience mirroring elf64RInfo for direct entry construction
    /// (relocation_entry.cpp:23-25).
    pub fn new(offset: u64, sym: u32, rtype: u32, addend: i64) -> Rela64 {
        Rela64 {
            r_offset: offset,
            r_info: elf64_r_info(sym, rtype),
            r_addend: addend,
        }
    }
}

impl Sym64 {
    /// Convenience mirroring elf64STInfo (symbol_entry.cpp:23-25).
    pub fn info(bind: u8, type_: u8) -> u8 {
        elf64_st_info(bind as u64, type_ as u64) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Pin every struct the C++ side uses via sizeof (rule 3).
    #[test]
    fn elf_struct_sizes() {
        assert_eq!(size_of::<Ehdr64>(), 64);
        assert_eq!(size_of::<Shdr64>(), 64);
        assert_eq!(size_of::<Sym64>(), 24);
        assert_eq!(size_of::<Rela64>(), 24);
        assert_eq!(size_of::<Rel64>(), 16);
        assert_eq!(size_of::<Elf32_Ehdr>(), 52);
        assert_eq!(size_of::<Elf32_Shdr>(), 40);
        assert_eq!(size_of::<Elf32_Sym>(), 16);
        assert_eq!(size_of::<Elf32_Rela>(), 12);
        assert_eq!(size_of::<VersionNote>(), 32);
    }

    // dma_symbol_entry.hpp:33-42 static_asserts.
    #[test]
    fn dma_symbol_entry_layout() {
        assert_eq!(size_of::<DmaSymbolEntry>(), 144);
        assert_eq!(align_of::<DmaSymbolEntry>(), 8);
        assert_eq!(std::mem::offset_of!(DmaSymbolEntry, io_index) % 4, 0);
        assert_eq!(std::mem::offset_of!(DmaSymbolEntry, address) % 8, 0);
        assert_eq!(std::mem::offset_of!(DmaSymbolEntry, shapes) % 4, 0);
        assert_eq!(std::mem::offset_of!(DmaSymbolEntry, strides) % 4, 0);
        assert_eq!(std::mem::offset_of!(DmaSymbolEntry, tile_offsets) % 4, 0);
        assert_eq!(std::mem::offset_of!(DmaSymbolEntry, dma_shapes) % 4, 0);
        assert_eq!(std::mem::offset_of!(DmaSymbolEntry, dma_strides) % 4, 0);
        assert_eq!(std::mem::offset_of!(DmaSymbolEntry, dma_size) % 4, 0);
    }

    // vpu_extensions.hpp:23-197 — every relocation type value.
    #[test]
    fn vpu_relocation_type_values() {
        assert_eq!(R_VPU_64, 0);
        assert_eq!(R_VPU_64_OR, 1);
        assert_eq!(R_VPU_DISP40_RTM, 2);
        assert_eq!(R_VPU_64_LSHIFT, 3);
        assert_eq!(R_VPU_32, 4);
        assert_eq!(R_VPU_32_RTM, 5);
        assert_eq!(R_VPU_32_SUM, 6);
        assert_eq!(R_VPU_32_MULTICAST_BASE, 7);
        assert_eq!(R_VPU_32_MULTICAST_BASE_SUB, 8);
        assert_eq!(R_VPU_DISP28_MULTICAST_OFFSET, 9);
        assert_eq!(R_VPU_DISP4_MULTICAST_OFFSET_CMP, 10);
        assert_eq!(R_VPU_16_SUM, 1011);
        assert_eq!(R_VPU_64_MULT, 1012);
        assert_eq!(R_VPU_64_MULT_SUB, 1013);
        assert_eq!(R_VPU_LO_21, 11);
        assert_eq!(R_VPU_LO_21_SUM, 12);
        assert_eq!(R_VPU_LO_21_MULTICAST_BASE, 13);
        assert_eq!(R_VPU_16_LSB_21_RSHIFT_5, 14);
        assert_eq!(R_VPU_LO_21_RSHIFT_4, 15);
        assert_eq!(R_VPU_CMX_LOCAL_RSHIFT_5, 16);
        assert_eq!(R_VPU_32_BIT_OR_B21_B26_UNSET, 17);
        assert_eq!(R_VPU_64_BIT_OR_B21_B26_UNSET, 18);
        assert_eq!(R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_16, 19);
        assert_eq!(R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_CUSTOM, 20);
        assert_eq!(R_VPU_32_BIT_OR_B21_B26_UNSET_HIGH_16, 21);
        assert_eq!(R_VPU_32_BIT_OR_B21_B26_UNSET_LOW_16, 22);
        assert_eq!(R_VPU_HIGH_27_BIT_OR, 23);
        assert_eq!(R_VPU_32_OR_LO_19_LSB_21_RSHIFT_2, 24);
        assert_eq!(R_VPU_DMA_TASK_INPUT, 25);
        assert_eq!(R_VPU_DMA_TASK_OUTPUT, 26);
        assert_eq!(R_VPU_DMA_TASK_INPUT_BIT, 27);
        assert_eq!(R_VPU_DMA_TASK_OUTPUT_BIT, 28);
    }

    // vpu_extensions.hpp:203-256 — symbol/section types, flags, symtab
    // indexes, constants.
    #[test]
    fn vpu_extension_values() {
        assert_eq!(VPU_STT_ENTRY, 10);
        assert_eq!(VPU_SHT_NETDESC, 0x8aaaaaaa);
        assert_eq!(VPU_SHT_PROF, 0x8aaaaaab);
        assert_eq!(VPU_SHT_CMX_METADATA, 0x8aaaaaac);
        assert_eq!(VPU_SHT_CMX_WORKSPACE, 0x8aaaaaad);
        assert_eq!(VPU_SHT_PERF_METRICS, 0x8aaaaaae);
        assert_eq!(VPU_SHT_PLATFORM_INFO, 0x8aaaaaaf);
        assert_eq!(VPU_SHT_COMPILER_HASH, 0x8aaaaab0);
        assert_eq!(VPU_SHT_DMA_SYMBOLS, 0x8aaaaab1);
        assert_eq!(VPU_SHT_COMPATIBILITY_STRING, 0x8aaaaab2);
        assert_eq!(VPU_SHT_HPI, 0x8aaaaab3);
        assert_eq!(VPU_SHF_JIT, 0x0010_0000);
        assert_eq!(VPU_SHF_USERINPUT, 0x0020_0000);
        assert_eq!(VPU_SHF_USEROUTPUT, 0x0040_0000);
        assert_eq!(VPU_SHF_PROFOUTPUT, 0x0080_0000);
        assert_eq!(VPU_SHF_PROC_DPU, 0x1000_0000);
        assert_eq!(VPU_SHF_PROC_DMA, 0x2000_0000);
        assert_eq!(VPU_SHF_PROC_SHAVE, 0x4000_0000);
        assert_eq!(VPU_RT_SYMTAB, 0xff20);
        assert_eq!(VPU_NNRD_SYM_NNCXM_SLICE_BASE_ADDR, 0);
        assert_eq!(VPU_NNRD_SYM_RTM_IVAR, 1);
        assert_eq!(VPU_NNRD_SYM_RTM_ACT, 2);
        assert_eq!(VPU_NNRD_SYM_RTM_DMA0, 3);
        assert_eq!(VPU_NNRD_SYM_RTM_DMA1, 4);
        assert_eq!(VPU_NNRD_SYM_FIFO_BASE, 5);
        assert_eq!(VPU_NNRD_SYM_BARRIERS_START, 6);
        assert_eq!(VPU_NNRD_SYM_HW_REGISTER, 7);
        assert_eq!(VPU_SH_INFO_FOR_VPU, 0);
        assert_eq!(VPU_SH_ADDR_ALIGN_FOR_VPU, 64);
        assert_eq!(NT_NPU_MPI_VERSION, 0xA000);
    }

    // section_header.hpp + symbol_entry.hpp standard values.
    #[test]
    fn standard_elf_values() {
        assert_eq!(SHT_NULL, 0);
        assert_eq!(SHT_PROGBITS, 1);
        assert_eq!(SHT_SYMTAB, 2);
        assert_eq!(SHT_STRTAB, 3);
        assert_eq!(SHT_RELA, 4);
        assert_eq!(SHT_NOTE, 7);
        assert_eq!(SHT_NOBITS, 8);
        assert_eq!(SHT_DYNSYM, 11);
        assert_eq!(SHF_WRITE, 0x1);
        assert_eq!(SHF_ALLOC, 0x2);
        assert_eq!(SHF_EXECINSTR, 0x4);
        assert_eq!(SHF_INFO_LINK, 0x40);
        assert_eq!(SHN_UNDEF, 0);
        assert_eq!(SHN_ABS, 0xfff1);
        assert_eq!(STB_LOCAL, 0);
        assert_eq!(STB_GLOBAL, 1);
        assert_eq!(STT_NOTYPE, 0);
        assert_eq!(STT_OBJECT, 1);
        assert_eq!(STT_LOOS, 10);
        assert_eq!(ET_REL, 1);
        assert_eq!(EM_NONE, 0);
        assert_eq!(NT_GNU_BUILD_ID, 3);
    }

    // symbol_entry.cpp:13-30 + relocation_entry.cpp:13-25.
    #[test]
    fn info_pack_unpack() {
        assert_eq!(
            elf64_st_bind(elf64_st_info(STB_GLOBAL as u64, STT_OBJECT as u64)),
            1
        );
        assert_eq!(
            elf64_st_type(elf64_st_info(STB_GLOBAL as u64, STT_OBJECT as u64)),
            1
        );
        assert_eq!(elf64_st_visibility(0xff), 0x3);
        let info = elf64_r_info(7, R_VPU_64);
        assert_eq!(elf64_r_sym(info), 7);
        assert_eq!(elf64_r_type(info), 0);
        assert_eq!(elf64_r_type(elf64_r_info(0x1234_5678, 1011)), 1011);
    }
}

// --- Kani harnesses (verification pass; translation frozen) ------------------------
//
// r_info/st_info packing is the arithmetic every relocation flows through
// (the writer's finalize and the loader's relocation dispatch).

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// elf64_r_info . elf64_r_sym/elf64_r_type is an exact roundtrip for ALL
    /// u32 symbol indexes and relocation types (the fields are disjoint bit
    /// ranges of the u64).
    #[kani::proof]
    fn r_info_roundtrip_all_inputs() {
        let sym: u32 = kani::any();
        let ty: u32 = kani::any();
        let info = elf64_r_info(sym, ty);
        assert_eq!(elf64_r_sym(info), sym);
        assert_eq!(elf64_r_type(info), ty);
    }

    /// elf64_st_info . elf64_st_bind/elf64_st_type roundtrips whenever the
    /// inputs are in the 4-bit encodable range (the ELF ABI domain).
    #[kani::proof]
    fn st_info_roundtrip_4bit() {
        let bind: u64 = kani::any();
        let ty: u64 = kani::any();
        kani::assume(bind <= 0xf);
        kani::assume(ty <= 0xf);
        let info = elf64_st_info(bind, ty);
        assert_eq!(elf64_st_bind(info), bind);
        assert_eq!(elf64_st_type(info), ty);
    }

    /// st_visibility masks to the 2 defined bits for every input byte.
    #[kani::proof]
    fn st_visibility_always_2bit() {
        let v: u8 = kani::any();
        let vis = elf64_st_visibility(v);
        assert!(vis <= 0x3);
    }
}
