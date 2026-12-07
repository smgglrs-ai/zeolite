//! vpux_elf core writer, 1:1 from npu_compiler_elf/core/src/writer.cpp,
//! writer/section.cpp, writer/string_section.cpp, writer/symbol.cpp,
//! writer/symbol_section.cpp, writer/relocation.cpp,
//! writer/relocation_section.cpp, writer/empty_section.cpp,
//! writer/dma_symbol.cpp, writer/dma_symbol_section.cpp and their headers.
//!
//! The C++ class hierarchy (writer::Section + subclasses, downcast via
//! dynamic_cast in Writer::prepareWriter) is flattened into one `Section`
//! struct with a `SectionKind` tag; every method keeps its C++ line
//! citation. Handles are section/vector indices instead of C++ pointers.
//!
//! The blob flow mirrors the npu_compiler serialization
//! (ELF/IR/export.cpp:32-127): register sections (sizes preset via
//! `setSize`), add symbols/relocations, `prepare_writer()`, allocate,
//! `generate_elf()`, `set_sections_start_addr()`, then `append_data` the
//! binary payloads write-through into the final storage.

#![allow(dead_code)]
#![allow(unused_imports)]

use std::mem::size_of;

use crate::elf::types::*;
use crate::elf::utils::{align_up, check_elf_magic_hdr, ElfError, ErrorCode};

// --- writer/symbol.hpp:18-56 ------------------------------------------------------

/// writer::Symbol (symbol.hpp:18-56). `index` is the position assigned at
/// addSymbolEntry time; SymbolSection::finalize's stable_sort does NOT
/// reassign it (symbol_section.cpp:35-39) — 1:1 quirk kept.
pub struct Symbol {
    name: String,
    index: usize,
    entry: Sym64,
    related_section: Option<usize>,
}

impl Symbol {
    /// symbol.cpp:16-23.
    fn new(name: &str) -> Symbol {
        Symbol {
            name: name.to_string(),
            index: 0,
            entry: Sym64 {
                st_name: 0,
                st_info: elf64_st_info(STB_LOCAL as u64, STT_NOTYPE as u64) as u8,
                st_other: elf64_st_visibility(STV_DEFAULT),
                st_shndx: 0,
                st_value: 0,
                st_size: 0,
            },
            related_section: None,
        }
    }

    pub fn get_name(&self) -> &str {
        &self.name
    }
    /// symbol.cpp:29-31.
    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_string();
    }
    /// symbol.cpp:33-35.
    pub fn get_size(&self) -> usize {
        self.entry.st_size as usize
    }
    /// symbol.cpp:37-39.
    pub fn set_size(&mut self, size: usize) {
        self.entry.st_size = size as u64;
    }
    /// symbol.cpp:41-43.
    pub fn get_value(&self) -> u64 {
        self.entry.st_value
    }
    /// symbol.cpp:45-47.
    pub fn set_value(&mut self, value: u64) {
        self.entry.st_value = value;
    }
    /// symbol.cpp:49-51.
    pub fn get_type(&self) -> u32 {
        elf64_st_type(self.entry.st_info as u64) as u32
    }
    /// symbol.cpp:53-55.
    pub fn set_type(&mut self, type_: u32) {
        self.entry.st_info =
            elf64_st_info(elf64_st_bind(self.entry.st_info as u64), type_ as u64) as u8;
    }
    /// symbol.cpp:57-59.
    pub fn get_binding(&self) -> u32 {
        elf64_st_bind(self.entry.st_info as u64) as u32
    }
    /// symbol.cpp:61-63.
    pub fn set_binding(&mut self, bind: u32) {
        self.entry.st_info =
            elf64_st_info(bind as u64, elf64_st_type(self.entry.st_info as u64)) as u8;
    }
    /// symbol.cpp:65-67.
    pub fn get_visibility(&self) -> u8 {
        self.entry.st_other
    }
    /// symbol.cpp:69-71.
    pub fn set_visibility(&mut self, visibility: u8) {
        self.entry.st_other = elf64_st_visibility(visibility);
    }
    /// symbol.cpp:81-83.
    pub fn get_index(&self) -> usize {
        self.index
    }

    fn set_related_section(&mut self, section: usize) {
        self.related_section = Some(section);
    }
    fn set_index(&mut self, index: usize) {
        self.index = index;
    }
}

/// Handle to a symbol inside a Writer (C++ `Symbol*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymbolRef {
    pub section: usize,
    pub symbol: usize,
}

// --- writer/relocation.hpp:18-42 --------------------------------------------------

/// writer::Relocation (relocation.hpp:18-42).
pub struct Relocation {
    entry: Rela64,
    symbol: Option<SymbolRef>,
}

impl Relocation {
    /// relocation.cpp:17-19.
    pub fn get_offset(&self) -> u64 {
        self.entry.r_offset
    }
    /// relocation.cpp:21-23.
    pub fn set_offset(&mut self, offset: u64) {
        self.entry.r_offset = offset;
    }
    /// relocation.cpp:25-27.
    pub fn set_type(&mut self, type_: u32) {
        self.entry.r_info = elf64_r_info(elf64_r_sym(self.entry.r_info), type_);
    }
    /// relocation.cpp:29-31.
    pub fn get_type(&self) -> u32 {
        elf64_r_type(self.entry.r_info)
    }
    /// relocation.cpp:33-35.
    pub fn set_addend(&mut self, addend: i64) {
        self.entry.r_addend = addend;
    }
    /// relocation.cpp:37-39.
    pub fn get_addend(&self) -> i64 {
        self.entry.r_addend
    }
    /// relocation.cpp:41-43.
    pub fn set_symbol(&mut self, symbol: SymbolRef) {
        self.symbol = Some(symbol);
    }
    /// relocation.cpp:45-47.
    pub fn get_symbol(&self) -> Option<SymbolRef> {
        self.symbol
    }
    /// relocation.cpp:49-51.
    pub fn set_special_symbol(&mut self, special_symbol: u32) {
        self.entry.r_info = elf64_r_info(special_symbol, elf64_r_type(self.entry.r_info));
    }
    /// relocation.cpp:53-55.
    pub fn get_special_symbol(&self) -> u32 {
        elf64_r_sym(self.entry.r_info)
    }
}

// --- writer/dma_symbol.hpp:19-33 ---------------------------------------------------

/// writer::DmaSymbol (dma_symbol.hpp:19-33).
pub struct DmaSymbol {
    symbol_index: usize,
    dma_symbol: DmaSymbolEntry,
}

impl DmaSymbol {
    /// dma_symbol.cpp:13-15.
    fn set_index(&mut self, index: usize) {
        self.symbol_index = index;
    }
    /// dma_symbol.cpp:17-19.
    pub fn get_index(&self) -> usize {
        self.symbol_index
    }
    /// dma_symbol.cpp:21-23.
    pub fn set_dma_symbol(&mut self, dma_sym: DmaSymbolEntry) {
        self.dma_symbol = dma_sym;
    }
}

// --- writer/section.hpp:23-82 ------------------------------------------------------

/// The C++ writer::Section subclass family. `Null`-typed sections are
/// `Plain` (writer.cpp:30 constructs a plain Section for the SHT_NULL slot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectionKind {
    /// Section (section.cpp:18-29).
    Plain,
    /// EmptySection (empty_section.cpp:13-15, SHT_NOBITS).
    Empty,
    /// StringSection (string_section.cpp:13-16).
    String,
    /// SymbolSection (symbol_section.cpp:15-23).
    Symbol,
    /// RelocationSection (relocation_section.cpp:13-17).
    Relocation,
    /// DmaSymbolSection (dma_symbol_section.cpp:17-21).
    DmaSymbol,
}

pub struct Section {
    name: String,
    index: usize,
    file_align_requirement: usize,
    header: Shdr64,
    data: Vec<u8>, // m_data — needed for string sections (section.hpp:75)
    start_addr: *mut u8,
    // keep track of offset separately from m_startAddr to check out of
    // bounds issues via section size on writes (section.hpp:77-79)
    current_write_offset: usize,
    kind: SectionKind,

    // SymbolSection state (symbol_section.hpp:38-40).
    symbols: Vec<Symbol>,
    names_section: Option<usize>, // m_namesSection (StringSection index)
    sh_info: u32,

    // RelocationSection state (relocation_section.hpp:40-43).
    relocations: Vec<Relocation>,
    sym_tab: Option<usize>,          // m_symTab (SymbolSection index)
    section_to_patch: Option<usize>, // m_sectionToPatch (Section index)

    // DmaSymbolSection state (dma_symbol_section.hpp:38-39).
    dma_symbols: Vec<DmaSymbol>,
}

impl Section {
    /// section.cpp:18-29.
    fn new(name: &str, kind: SectionKind) -> Section {
        Section {
            name: name.to_string(),
            index: 0,
            file_align_requirement: 1,
            header: Shdr64 {
                sh_name: 0,
                sh_type: SHT_NULL,
                sh_flags: 0,
                sh_addr: 0,
                sh_offset: 0,
                sh_size: 0,
                sh_link: SHN_UNDEF,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
            },
            data: Vec::new(),
            start_addr: std::ptr::null_mut(),
            current_write_offset: 0,
            kind,
            symbols: Vec::new(),
            names_section: None,
            sh_info: 0,
            relocations: Vec::new(),
            sym_tab: None,
            section_to_patch: None,
            dma_symbols: Vec::new(),
        }
    }

    pub fn get_name(&self) -> &str {
        &self.name
    }
    /// section.cpp:35-37.
    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_string();
    }
    /// section.cpp:39-41.
    pub fn get_addr_align(&self) -> u64 {
        self.header.sh_addralign
    }
    /// section.cpp:43-45.
    pub fn set_addr_align(&mut self, addr_align: u64) {
        self.header.sh_addralign = addr_align;
    }
    /// section.cpp:47-49.
    pub fn get_addr(&self) -> u64 {
        self.header.sh_addr
    }
    /// section.cpp:51-53.
    pub fn set_addr(&mut self, addr: u64) {
        self.header.sh_addr = addr;
    }
    /// section.cpp:55-57.
    pub fn get_offset(&self) -> u64 {
        self.header.sh_offset
    }
    /// section.cpp:59-61.
    pub fn get_size(&self) -> u64 {
        self.header.sh_size
    }
    /// section.cpp:63-65.
    pub fn set_size(&mut self, size: u64) {
        self.header.sh_size = size;
    }
    /// section.cpp:67-69.
    pub fn get_flags(&self) -> u64 {
        self.header.sh_flags
    }
    /// section.cpp:71-73.
    pub fn set_flags(&mut self, flags: u64) {
        self.header.sh_flags = flags;
    }
    /// section.cpp:75-77.
    pub fn mask_flags(&mut self, flags: u64) {
        self.header.sh_flags |= flags;
    }
    /// section.cpp:79-81.
    pub fn get_type(&self) -> u32 {
        self.header.sh_type
    }
    /// section.cpp:83-85.
    pub fn set_type(&mut self, type_: u32) {
        self.header.sh_type = type_;
    }
    /// section.cpp:87-89.
    pub fn get_file_align_requirement(&self) -> usize {
        self.file_align_requirement
    }
    /// section.cpp:94-96.
    pub fn get_index(&self) -> usize {
        self.index
    }
    /// section.hpp:50 — subclass identity, used by tests and callers.
    pub fn get_kind(&self) -> SectionKind {
        self.kind
    }

    fn set_index(&mut self, index: usize) {
        self.index = index;
    }
    /// section.cpp:98-100.
    fn set_name_offset(&mut self, offset: usize) {
        self.header.sh_name = offset as u32;
    }

    /// section.cpp:106-108.
    fn get_current_write_addr(&self) -> *mut u8 {
        unsafe { self.start_addr.add(self.current_write_offset) }
    }
    /// section.cpp:110-112.
    fn shift_current_write_addr(&mut self, shift_in_bytes: usize) {
        self.current_write_offset += shift_in_bytes;
    }

    /// section.cpp:114-119.
    fn write_raw_bytes_to_elf_storage_vector(&mut self, source: &[u8]) -> Result<(), ElfError> {
        if self.start_addr.is_null() {
            return Err(ElfError::runtime("Section start address not set"));
        }
        if self.current_write_offset + source.len() > self.get_size() as usize {
            return Err(ElfError::runtime("Write out of bounds"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                source.as_ptr(),
                self.get_current_write_addr(),
                source.len(),
            );
        }
        self.shift_current_write_addr(source.len());
        Ok(())
    }

    /// BinaryDataSection<T>::appendData(obj, sizeInElements)
    /// (binary_data_section.hpp:25-30). The npu_compiler serialization only
    /// instantiates BinaryDataSection<uint8_t>
    /// (create_data_section.cpp:68, create_metadata_section.cpp:39), so the
    /// byte-slice form is the primary entry point.
    pub fn append_data_bytes(&mut self, bytes: &[u8]) -> Result<usize, ElfError> {
        self.write_raw_bytes_to_elf_storage_vector(bytes)?;
        // return value is meaningless with memory consumption optimization
        // E#136375 (binary_data_section.hpp:27-29)
        Ok(0)
    }

    /// BinaryDataSection<T>::appendData(const T&) (binary_data_section.hpp:21-23).
    pub fn append_data<T: Copy>(&mut self, obj: &T) -> Result<usize, ElfError> {
        let bytes =
            unsafe { std::slice::from_raw_parts(obj as *const T as *const u8, size_of::<T>()) };
        self.append_data_bytes(bytes)
    }

    /// BinaryDataSection<T>::getNumEntries (binary_data_section.hpp:38-40).
    pub fn get_num_entries(&self) -> usize {
        self.data.len() / self.header.sh_entsize.max(1) as usize
    }
}

// --- StringSection::addString (string_section.cpp:18-29) ---------------------------

fn string_section_add_string(section: &mut Section, name: &str) -> usize {
    if name.is_empty() {
        return 0;
    }
    let pos = section.data.len();
    section.data.extend_from_slice(name.as_bytes());
    section.data.push(0);
    section.set_size(section.data.len() as u64);
    pos
}

fn struct_bytes<T>(obj: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(obj as *const T as *const u8, size_of::<T>()) }
}

// --- writer.hpp:31-103 --------------------------------------------------------------

pub struct Writer {
    elf_header: Ehdr64, // m_elfHeader
    total_binary_size: usize,
    data_offset: usize,
    section_header_names: usize,  // m_sectionHeaderNames (.strtab index)
    symbol_names: usize,          // m_symbolNames (.symstrtab index)
    sections: Vec<Section>,       // m_sections
    section_headers: Vec<Shdr64>, // m_sectionHeaders
}

impl Default for Writer {
    fn default() -> Self {
        Self::new()
    }
}

impl Writer {
    /// Writer::Writer (writer.cpp:28-35): create the NULL section, then the
    /// section-header-name and symbol-name string sections.
    pub fn new() -> Writer {
        let mut sections: Vec<Section> = Vec::new();
        // Creating NULL section (writer.cpp:29-30)
        sections.push(Section::new("", SectionKind::Plain));

        let section_header_names = Self::add_string_section_inner(&mut sections, ".strtab");
        let symbol_names = Self::add_string_section_inner(&mut sections, ".symstrtab");

        Writer {
            elf_header: Ehdr64::default(),
            total_binary_size: 0,
            data_offset: 0,
            section_header_names,
            symbol_names,
            sections,
            section_headers: Vec::new(),
        }
    }

    /// Writer::addStringSection (writer.cpp:155-159) + StringSection ctor
    /// (string_section.cpp:13-16).
    fn add_string_section_inner(sections: &mut Vec<Section>, name: &str) -> usize {
        let mut s = Section::new(name, SectionKind::String);
        s.header.sh_type = SHT_STRTAB;
        s.data.push(0);
        let index = sections.len();
        s.set_index(index);
        sections.push(s);
        index
    }

    /// Writer::addSection (writer.cpp:125-129) — private in C++.
    fn add_section_inner(&mut self, name: &str) -> usize {
        let index = self.sections.len();
        let mut s = Section::new(name, SectionKind::Plain);
        s.set_index(index);
        self.sections.push(s);
        index
    }

    /// Writer::addRelocationSection (writer.cpp:131-135) + ctor
    /// (relocation_section.cpp:13-17).
    pub fn add_relocation_section(&mut self, name: &str) -> usize {
        let index = self.sections.len();
        let mut s = Section::new(name, SectionKind::Relocation);
        s.header.sh_type = SHT_RELA;
        s.header.sh_entsize = size_of::<Rela64>() as u64;
        s.file_align_requirement = align_of::<Rela64>();
        s.set_index(index);
        self.sections.push(s);
        index
    }

    /// Writer::addSymbolSection (writer.cpp:137-141) + ctor
    /// (symbol_section.cpp:15-23): SHT_SYMTAB, entsize = sizeof(SymbolEntry),
    /// and the mandatory null symbol at index 0.
    pub fn add_symbol_section(&mut self, name: &str) -> usize {
        let index = self.sections.len();
        let mut s = Section::new(name, SectionKind::Symbol);
        s.header.sh_type = SHT_SYMTAB;
        s.header.sh_entsize = size_of::<Sym64>() as u64;
        s.file_align_requirement = align_of::<Sym64>();
        s.names_section = Some(self.symbol_names);
        // m_symbols.push_back(new Symbol); setIndex(size-1) (symbol_section.cpp:21-22)
        s.symbols.push(Symbol::new(""));
        s.set_index(index);
        self.sections.push(s);
        index
    }

    /// Writer::addDmaSymbolSection (writer.cpp:143-147) + ctor
    /// (dma_symbol_section.cpp:17-21).
    pub fn add_dma_symbol_section(&mut self, name: &str) -> usize {
        let index = self.sections.len();
        let mut s = Section::new(name, SectionKind::DmaSymbol);
        s.header.sh_type = VPU_SHT_DMA_SYMBOLS;
        s.header.sh_entsize = size_of::<DmaSymbolEntry>() as u64;
        s.file_align_requirement = align_of::<DmaSymbolEntry>();
        s.set_index(index);
        self.sections.push(s);
        index
    }

    /// Writer::addEmptySection (writer.cpp:149-153) + ctor
    /// (empty_section.cpp:13-15).
    pub fn add_empty_section(&mut self, name: &str) -> usize {
        let index = self.sections.len();
        let mut s = Section::new(name, SectionKind::Empty);
        s.header.sh_type = SHT_NOBITS;
        s.set_index(index);
        self.sections.push(s);
        index
    }

    /// Writer::addBinaryDataSection<T> (writer.hpp:49-56) + ctor
    /// (binary_data_section.hpp:43-47): sh_entsize = sizeof(T).
    pub fn add_binary_data_section<T: Copy>(&mut self, name: &str, section_type: u32) -> usize {
        let index = self.sections.len();
        let mut s = Section::new(name, SectionKind::Plain);
        s.header.sh_type = section_type;
        s.header.sh_entsize = size_of::<T>() as u64;
        s.set_index(index);
        self.sections.push(s);
        index
    }

    pub fn section(&self, index: usize) -> &Section {
        &self.sections[index]
    }

    pub fn section_mut(&mut self, index: usize) -> &mut Section {
        &mut self.sections[index]
    }

    pub fn sections_num(&self) -> usize {
        self.sections.len()
    }

    // --- SymbolSection (symbol_section.hpp:19-43) --------------------------------

    /// SymbolSection::addSymbolEntry (symbol_section.cpp:25-29).
    pub fn add_symbol_entry(&mut self, symbol_section: usize, name: &str) -> SymbolRef {
        let symbols = &mut self.sections[symbol_section].symbols;
        symbols.push(Symbol::new(name));
        let symbol = symbols.len() - 1;
        symbols[symbol].set_index(symbol);
        SymbolRef {
            section: symbol_section,
            symbol,
        }
    }

    pub fn symbol(&self, r: SymbolRef) -> &Symbol {
        &self.sections[r.section].symbols[r.symbol]
    }

    pub fn symbol_mut(&mut self, r: SymbolRef) -> &mut Symbol {
        &mut self.sections[r.section].symbols[r.symbol]
    }

    /// Symbol::setRelatedSection (symbol.cpp:77-79).
    pub fn symbol_set_related_section(&mut self, r: SymbolRef, section: usize) {
        self.sections[r.section].symbols[r.symbol].set_related_section(section);
    }

    /// SymbolSection::setInfo (symbol_section.hpp:24-26).
    pub fn symbol_section_set_info(&mut self, symbol_section: usize, info: u32) {
        self.sections[symbol_section].sh_info = info;
    }

    /// SymbolSection::getInfo (symbol_section.hpp:28-30).
    pub fn symbol_section_get_info(&self, symbol_section: usize) -> u32 {
        self.sections[symbol_section].sh_info
    }

    // --- RelocationSection (relocation_section.hpp:20-32) ------------------------

    /// RelocationSection::setSymbolTable (relocation_section.cpp:23-25).
    pub fn relocation_set_symbol_table(&mut self, reloc_section: usize, sym_tab: usize) {
        self.sections[reloc_section].sym_tab = Some(sym_tab);
    }

    /// RelocationSection::setSpecialSymbolTable (relocation_section.cpp:31-33):
    /// sets sh_link directly (the npu_compiler path —
    /// create_relocation_section.cpp:43).
    pub fn relocation_set_special_symbol_table(&mut self, reloc_section: usize, special: u32) {
        self.sections[reloc_section].header.sh_link = special;
    }

    /// RelocationSection::setSectionToPatch (relocation_section.cpp:39-41).
    pub fn relocation_set_section_to_patch(&mut self, reloc_section: usize, section: usize) {
        self.sections[reloc_section].section_to_patch = Some(section);
    }

    /// RelocationSection::addRelocationEntry (relocation_section.cpp:43-46).
    pub fn add_relocation_entry(&mut self, reloc_section: usize) -> usize {
        let relocs = &mut self.sections[reloc_section].relocations;
        relocs.push(Relocation {
            entry: Rela64::default(),
            symbol: None,
        });
        relocs.len() - 1
    }

    pub fn relocation_mut(&mut self, reloc_section: usize, entry: usize) -> &mut Relocation {
        &mut self.sections[reloc_section].relocations[entry]
    }

    // --- DmaSymbolSection (dma_symbol_section.hpp:19-30) --------------------------

    /// DmaSymbolSection::addDmaSymbolEntry (dma_symbol_section.cpp:23-27).
    pub fn add_dma_symbol_entry(&mut self, dma_section: usize) -> usize {
        let syms = &mut self.sections[dma_section].dma_symbols;
        syms.push(DmaSymbol {
            symbol_index: 0,
            dma_symbol: DmaSymbolEntry::default(),
        });
        let index = syms.len() - 1;
        syms[index].set_index(index);
        index
    }

    pub fn dma_symbol_mut(&mut self, dma_section: usize, entry: usize) -> &mut DmaSymbol {
        &mut self.sections[dma_section].dma_symbols[entry]
    }

    // --- prepareWriter / generateELF (writer.cpp:37-112) ---------------------------

    /// Writer::prepareWriter (writer.cpp:37-80): prepare elf header internals,
    /// register section headers and compute the total size required.
    pub fn prepare_writer(&mut self) -> Result<(), ElfError> {
        self.elf_header = self.generate_elf_header();

        // writer.cpp:40
        self.elf_header.e_shstrndx = self.sections[self.section_header_names].get_index() as u16;

        // writer.cpp:42-45: finalize every section and add its name to
        // .strtab. Symbol names are appended to .symstrtab by the symtab
        // finalize (in section order).
        for i in 0..self.sections.len() {
            self.finalize_section(i)?;
            let name = self.sections[i].name.clone();
            let strtab = self.section_header_names;
            let offset = string_section_add_string(&mut self.sections[strtab], &name);
            self.sections[i].set_name_offset(offset);
        }

        // writer.cpp:47-51
        let mut cur_offset = self.elf_header.e_ehsize as usize;
        if self.elf_header.e_shnum != 0 {
            self.elf_header.e_shoff =
                align_up(cur_offset, self.elf_header.e_shentsize as usize) as u64;
            cur_offset = self.elf_header.e_shoff as usize;
        }

        // writer.cpp:53
        cur_offset += self.elf_header.e_shnum as usize * self.elf_header.e_shentsize as usize;

        self.data_offset = cur_offset;
        self.total_binary_size = cur_offset;

        self.section_headers.clear();
        self.section_headers
            .reserve(self.elf_header.e_shnum as usize);

        for i in 0..self.sections.len() {
            // account for alignment requirement of all sections, including
            // those that don't occupy space in the blob (writer.cpp:61-65,
            // E#136376)
            self.total_binary_size = align_up(
                self.total_binary_size,
                self.sections[i].get_addr_align() as usize,
            );

            // dynamic_cast<EmptySection*> == nullptr (writer.cpp:67)
            let is_not_empty_section = self.sections[i].kind != SectionKind::Empty;
            let has_data = self.sections[i].get_size() != 0;

            if is_not_empty_section && has_data {
                // writer.cpp:70-77
                self.sections[i].header.sh_offset = self.total_binary_size as u64;
                self.total_binary_size += self.sections[i].get_size() as usize;
            }
            let header = self.sections[i].header;
            self.section_headers.push(header);
        }
        Ok(())
    }

    /// The virtual Section::finalize dispatch (section.cpp:91-92 base no-op;
    /// symbol_section.cpp:35-58; relocation_section.cpp:52-74;
    /// dma_symbol_section.cpp:33-47).
    fn finalize_section(&mut self, index: usize) -> Result<(), ElfError> {
        match self.sections[index].kind {
            SectionKind::Symbol => self.finalize_symbol_section(index),
            SectionKind::Relocation => self.finalize_relocation_section(index),
            SectionKind::DmaSymbol => self.finalize_dma_symbol_section(index),
            _ => Ok(()), // Section::finalize / StringSection: base no-op
        }
    }

    /// SymbolSection::finalize (symbol_section.cpp:35-58).
    fn finalize_symbol_section(&mut self, index: usize) -> Result<(), ElfError> {
        // stable_sort by binding (symbol_section.cpp:36-39). NOTE (1:1
        // quirk): the C++ does not reassign m_index after the sort; the
        // indices used by relocations remain the add-time positions.
        let mut symbols = std::mem::take(&mut self.sections[index].symbols);
        symbols.sort_by_key(|s| s.get_binding());

        let sh_info = self.sections[index].sh_info;
        let names_section = self.sections[index]
            .names_section
            .expect("SymbolSection without names section");

        // m_header.sh_info / sh_link (symbol_section.cpp:41-42)
        self.sections[index].header.sh_info = sh_info;
        self.sections[index].header.sh_link = self.sections[names_section].get_index() as u32;

        let mut data: Vec<u8> = Vec::with_capacity(symbols.len() * size_of::<Sym64>());
        for symbol in symbols.iter() {
            let mut symbol_entry = symbol.entry;
            // symbol_section.cpp:46
            symbol_entry.st_name =
                string_section_add_string(&mut self.sections[names_section], &symbol.name) as u32;
            // symbol_section.cpp:47-48
            symbol_entry.st_shndx = symbol
                .related_section
                .map(|s| self.sections[s].get_index() as u16)
                .unwrap_or(0);
            data.extend_from_slice(struct_bytes(&symbol_entry));
        }

        // set size of the section in header (symbol_section.cpp:54-57)
        let size = data.len() as u64;
        self.sections[index].symbols = symbols;
        self.sections[index].data = data;
        self.sections[index].set_size(size);
        Ok(())
    }

    /// RelocationSection::finalize (relocation_section.cpp:52-74).
    fn finalize_relocation_section(&mut self, index: usize) -> Result<(), ElfError> {
        // relocation_section.cpp:53 — the C++ dereferences m_sectionToPatch
        // unconditionally (no null check); we surface it as an error.
        let section_to_patch = self.sections[index]
            .section_to_patch
            .ok_or_else(|| ElfError::runtime("RelocationSection without section to patch"))?;
        self.sections[index].header.sh_info = self.sections[section_to_patch].get_index() as u32;
        // relocation_section.cpp:54
        self.sections[index].mask_flags(SHF_INFO_LINK);
        if let Some(sym_tab) = self.sections[index].sym_tab {
            // relocation_section.cpp:55-57
            self.sections[index].header.sh_link = self.sections[sym_tab].get_index() as u32;
        }

        let mut data: Vec<u8> = Vec::new();
        for i in 0..self.sections[index].relocations.len() {
            let mut relocation_entry = self.sections[index].relocations[i].entry;
            if let Some(sym) = self.sections[index].relocations[i].symbol {
                // relocation_section.cpp:61-64
                let sym_index = self.sections[sym.section].symbols[sym.symbol].get_index();
                relocation_entry.r_info =
                    elf64_r_info(sym_index as u32, elf64_r_type(relocation_entry.r_info));
            }
            data.extend_from_slice(struct_bytes(&relocation_entry));
        }

        // relocation_section.cpp:70-73
        let size = data.len() as u64;
        self.sections[index].data = data;
        self.sections[index].set_size(size);
        Ok(())
    }

    /// DmaSymbolSection::finalize (dma_symbol_section.cpp:33-47).
    fn finalize_dma_symbol_section(&mut self, index: usize) -> Result<(), ElfError> {
        self.sections[index].header.sh_info = self.sections[index].sh_info;

        let mut data: Vec<u8> = Vec::new();
        for dma_symbol in self.sections[index].dma_symbols.iter() {
            data.extend_from_slice(struct_bytes(&dma_symbol.dma_symbol));
        }
        let size = data.len() as u64;
        self.sections[index].data = data;
        self.sections[index].set_size(size);
        Ok(())
    }

    /// Writer::generateELF (writer.cpp:82-112).
    pub fn generate_elf(&mut self, data: &mut [u8]) -> Result<(), ElfError> {
        // writer.cpp:84-87
        if !check_elf_magic_hdr(&self.elf_header) {
            return Err(ElfError::implausible_state(
                "Can't generateELF without previous call to prepareWriter!",
            ));
        }
        if self.total_binary_size == 0 {
            return Err(ElfError::range(
                "Unknown size for blob storage. Check if you called Writer::prepareWriter",
            ));
        }
        let size = self.get_total_size();

        // writer.cpp:90-104: serialize the sections that carry internal
        // state (string sections, symbol tables, relocation sections).
        for i in 0..self.sections.len() {
            if !self.sections[i].data.is_empty() {
                let offset = self.sections[i].header.sh_offset as usize;
                let bytes = self.sections[i].data.clone();
                Self::write_container_to_storage_vector(data, size, offset, &bytes)?;
            }
        }

        // writer.cpp:106
        self.data_offset = Self::write_object_to_storage_vector(data, size, 0, &self.elf_header)?;

        if self.elf_header.e_shoff != 0 {
            // writer.cpp:108-111
            let headers: Vec<u8> = self
                .section_headers
                .iter()
                .flat_map(|h| struct_bytes(h).iter().copied())
                .collect();
            self.data_offset =
                Self::write_container_to_storage_vector(data, size, self.data_offset, &headers)?;
        }
        Ok(())
    }

    /// MILE-46 (memory): generateELF without the storage vector — the
    /// same bytes written directly to a `std::io::Write`, the
    /// caller-owned payloads (the big PROGBITS sections) streamed at
    /// their append positions and DROPPED as written. Byte-identical to
    /// generate_elf + set_sections_start_addr + the appendData loop by
    /// construction: identical offsets, the gaps zero-filled exactly as
    /// the Vec path's `vec![0u8; total]` pre-zeroing.
    pub fn generate_elf_streaming<W: std::io::Write>(
        &mut self,
        payloads: Vec<(usize, Vec<u8>)>,
        w: &mut W,
    ) -> Result<(), ElfError> {
        if !check_elf_magic_hdr(&self.elf_header) {
            return Err(ElfError::implausible_state(
                "Can't generateELF without previous call to prepareWriter!",
            ));
        }
        if self.total_binary_size == 0 {
            return Err(ElfError::range(
                "Unknown size for blob storage. Check if you called Writer::prepareWriter",
            ));
        }
        let _ = self.get_total_size();

        // the write plan: (offset, payload index) — the writer-internal
        // finalized sections (strtab/symtab/rela, the KB-class data
        // generate_elf writes from `sections[i].data`) and the caller
        // payloads at their per-section append positions
        let mut small: Vec<(u64, Vec<u8>)> = Vec::new();
        for i in 0..self.sections.len() {
            if !self.sections[i].data.is_empty() {
                small.push((
                    self.sections[i].header.sh_offset,
                    self.sections[i].data.clone(),
                ));
            }
        }
        // the ELF header at 0 and the section headers at e_shoff ride the
        // same offset-sorted plan (the file order: ehdr, headers block,
        // then the data sections)
        small.push((0u64, struct_bytes(&self.elf_header).to_vec()));
        let headers: Vec<u8> = self
            .section_headers
            .iter()
            .flat_map(|h| struct_bytes(h).iter().copied())
            .collect();
        small.push((self.elf_header.e_shoff, headers));
        let mut running: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
        let mut plan: Vec<(u64, usize)> = Vec::with_capacity(payloads.len());
        for (k, (index, data)) in payloads.iter().enumerate() {
            let base = self.sections[*index].header.sh_offset;
            let off = base + *running.entry(*index).or_insert(0);
            *running.get_mut(index).unwrap() += data.len() as u64;
            plan.push((off, k));
        }
        // ascending offset, stable (the Vec path's writes are
        // order-independent; sorting keeps the gaps explicit)
        plan.sort_by_key(|&(off, _)| off);
        small.sort_by_key(|&(off, _)| off);

        // stream: the ELF header at 0, then the interleaved small/payload
        // writes with zero-filled gaps, then the section headers
        let mut cursor: u64 = 0;
        let mut write_gap = |cursor: &mut u64, target: u64, w: &mut W| -> Result<(), ElfError> {
            if target < *cursor {
                return Err(ElfError::runtime("overlapping blob sections"));
            }
            let gap = (target - *cursor) as usize;
            if gap > 0 {
                const ZEROS: [u8; 4096] = [0u8; 4096];
                let mut left = gap;
                while left > 0 {
                    let n = left.min(ZEROS.len());
                    w.write_all(&ZEROS[..n])
                        .map_err(|e| ElfError::runtime(e.to_string()))?;
                    left -= n;
                }
            }
            *cursor = target;
            Ok(())
        };
        let mut si = 0;
        let mut pi = 0;
        let mut payloads = payloads;
        while si < small.len() || pi < plan.len() {
            let next_small = small.get(si).map(|&(off, _)| off);
            let next_payload = plan.get(pi).map(|&(off, _)| off);
            let take_small = match (next_small, next_payload) {
                (Some(a), Some(b)) => a <= b,
                (Some(_), None) => true,
                (None, _) => false,
            };
            if take_small {
                let (off, data) = &small[si];
                write_gap(&mut cursor, *off, w)?;
                w.write_all(data)
                    .map_err(|e| ElfError::runtime(e.to_string()))?;
                cursor += data.len() as u64;
                si += 1;
            } else {
                let (off, k) = plan[pi];
                write_gap(&mut cursor, off, w)?;
                // take ownership so the payload frees on write
                let data = std::mem::take(&mut payloads[k].1);
                w.write_all(&data)
                    .map_err(|e| ElfError::runtime(e.to_string()))?;
                cursor += data.len() as u64;
                pi += 1;
            }
        }
        // trailing padding to the prepared total (the Vec path's
        // pre-zeroed tail)
        write_gap(&mut cursor, self.get_total_size() as u64, w)?;
        w.flush().map_err(|e| ElfError::runtime(e.to_string()))?;
        Ok(())
    }

    /// Writer::getTotalSize (writer.cpp:114-116).
    pub fn get_total_size(&self) -> usize {
        self.total_binary_size
    }

    /// Writer::setSectionsStartAddr (writer.cpp:118-123).
    pub fn set_sections_start_addr(&mut self, elf_binary_addr: *mut u8) {
        for i in 0..self.sections.len() {
            self.sections[i].start_addr =
                unsafe { elf_binary_addr.add(self.sections[i].header.sh_offset as usize) };
        }
    }

    /// Writer::generateELFHeader (writer.cpp:161-189).
    fn generate_elf_header(&self) -> Ehdr64 {
        let mut file_header: Ehdr64 = Ehdr64::default();

        file_header.e_ident[EI_MAG0 as usize] = ELFMAG0;
        file_header.e_ident[EI_MAG1 as usize] = ELFMAG1;
        file_header.e_ident[EI_MAG2 as usize] = ELFMAG2;
        file_header.e_ident[EI_MAG3 as usize] = ELFMAG3;
        file_header.e_ident[EI_CLASS as usize] = ELFCLASS64;
        file_header.e_ident[EI_DATA as usize] = ELFDATA2LSB;
        file_header.e_ident[EI_VERSION as usize] = EV_NONE as u8;
        file_header.e_ident[EI_OSABI as usize] = 0;
        file_header.e_ident[EI_ABIVERSION as usize] = 0;

        file_header.e_type = ET_REL;
        file_header.e_machine = EM_NONE;
        file_header.e_version = EV_NONE;

        file_header.e_entry = 0;
        file_header.e_flags = 0;
        file_header.e_shstrndx = 0;

        file_header.e_shnum = self.sections.len() as u16;
        file_header.e_shoff = 0;

        file_header.e_ehsize = size_of::<Ehdr64>() as u16;
        file_header.e_shentsize = size_of::<Shdr64>() as u16;

        file_header
    }

    /// Writer::writeRawBytesToStorageVector (writer.cpp:191-205).
    fn write_raw_bytes_to_storage_vector(
        storage_vector: &mut [u8],
        _storage_size: usize,
        storage_offset: usize,
        source_data: &[u8],
    ) -> Result<usize, ElfError> {
        // Check storage offset and size bounds (writer.cpp:199-200)
        if storage_offset >= storage_vector.len() {
            return Err(ElfError::runtime("Write offset out of bounds"));
        }
        if storage_offset + source_data.len() > storage_vector.len() {
            return Err(ElfError::runtime("Write size exceeds bounds"));
        }
        storage_vector[storage_offset..storage_offset + source_data.len()]
            .copy_from_slice(source_data);
        Ok(storage_offset + source_data.len())
    }

    /// Writer::writeContainerToStorageVector (writer.hpp:68-86): accept 0
    /// size writes.
    fn write_container_to_storage_vector(
        storage_vector: &mut [u8],
        storage_size: usize,
        storage_offset: usize,
        source: &[u8],
    ) -> Result<usize, ElfError> {
        if source.is_empty() {
            return Ok(storage_offset);
        }
        Self::write_raw_bytes_to_storage_vector(
            storage_vector,
            storage_size,
            storage_offset,
            source,
        )
    }

    /// Writer::writeObjectToStorageVector (writer.hpp:89-93).
    fn write_object_to_storage_vector<T>(
        storage_vector: &mut [u8],
        storage_size: usize,
        storage_offset: usize,
        source_object: &T,
    ) -> Result<usize, ElfError> {
        Self::write_raw_bytes_to_storage_vector(
            storage_vector,
            storage_size,
            storage_offset,
            struct_bytes(source_object),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::reader::ElfFile;

    /// writer_tests.cpp:73-98 (ELFHeaderForEmptyELFIsCorrect) + the Stage-5
    /// emission-order pins: null section, .strtab/.symstrtab placement,
    /// e_shentsize/e_shnum/e_shstrndx, header table directly after the ELF
    /// header (writer.cpp:47-53).
    #[test]
    fn elf_header_for_empty_elf_is_correct() {
        let mut writer = Writer::new();
        writer.prepare_writer().unwrap();
        // ehdr + 3 shdrs + .strtab (1 + len(".strtab\0") + len(".symstrtab\0")),
        // 4-aligned. NOTE (1:1 quirk): .symstrtab carries one '\0' byte of
        // m_data but sh_size stays 0 until addString is called
        // (string_section.cpp:15 vs 26), so it occupies no blob space — and
        // generateELF's stray 1-byte write at its offset 0 lands under the
        // ELF header, which is written afterwards (writer.cpp:106).
        assert_eq!(writer.get_total_size(), 64 + 3 * 64 + 20);
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();

        let elf = ElfFile::parse(&blob).unwrap();
        let hdr = elf.ehdr;
        assert_eq!(&hdr.e_ident[..4], &ELF_MAGIC);
        assert_eq!(hdr.e_ident[EI_CLASS as usize], ELFCLASS64);
        assert_eq!(hdr.e_ident[EI_DATA as usize], ELFDATA2LSB);
        assert_eq!(hdr.e_ident[EI_VERSION as usize], EV_NONE as u8);
        assert_eq!(hdr.e_ident[EI_OSABI as usize], 0);
        assert_eq!(hdr.e_ident[EI_ABIVERSION as usize], 0);
        assert_eq!(hdr.e_type, ET_REL);
        assert_eq!(hdr.e_machine, EM_NONE);
        assert_eq!(hdr.e_version, EV_NONE);
        assert_eq!(hdr.e_entry, 0);
        assert_eq!(hdr.e_flags, 0);
        assert_eq!(hdr.e_ehsize as usize, size_of::<Ehdr64>());
        assert_eq!(hdr.e_shentsize as usize, size_of::<Shdr64>());
        assert_eq!(hdr.e_shnum, 3);
        // e_shstrndx = .strtab index (writer.cpp:40)
        assert_eq!(hdr.e_shstrndx, 1);
        // section header table right after the ELF header (writer.cpp:47-53)
        assert_eq!(hdr.e_shoff, 64);

        // Section 0: SHT_NULL with the Section ctor defaults
        // (section.cpp:18-29 — sh_addralign 4, sh_link SHN_UNDEF).
        let null_shdr = elf.sections[0].shdr;
        assert_eq!(null_shdr.sh_type, SHT_NULL);
        assert_eq!(null_shdr.sh_name, 0);
        assert_eq!(null_shdr.sh_addralign, 4);
        assert_eq!(null_shdr.sh_link, SHN_UNDEF);
        // .strtab / .symstrtab at indexes 1/2 (writer.cpp:32-34).
        assert_eq!(elf.sections[1].name, ".strtab");
        assert_eq!(elf.sections[1].shdr.sh_type, SHT_STRTAB);
        assert_eq!(elf.sections[2].name, ".symstrtab");
        assert_eq!(elf.sections[2].shdr.sh_type, SHT_STRTAB);
        // string tables start with the null terminator (string_section.cpp:15);
        // .symstrtab's terminator lives in m_data but sh_size is 0 until a
        // name is added (see the size quirk above).
        assert_eq!(elf.sections[1].data[0], 0);
        assert!(elf.sections[2].data.is_empty());
    }

    /// writer_tests.cpp:100-138 (BinaryDataSection), incl. the
    /// preserialize/setSize + setSectionsStartAddr + appendData flow of
    /// export.cpp:84-127.
    #[test]
    fn binary_data_section() {
        let mut writer = Writer::new();
        let sec = writer.add_binary_data_section::<u8>(".test", SHT_PROGBITS);
        writer.section_mut(sec).set_addr_align(64);
        let payload: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        writer.section_mut(sec).set_size(payload.len() as u64);

        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();
        writer.set_sections_start_addr(blob.as_mut_ptr());
        writer.section_mut(sec).append_data_bytes(&payload).unwrap();

        let elf = ElfFile::parse(&blob).unwrap();
        let s = elf.find(".test").unwrap();
        assert_eq!(s.shdr.sh_addralign, 64);
        assert_eq!(s.shdr.sh_entsize, 1); // BinaryDataSection<uint8_t>
        assert_eq!(s.shdr.sh_size, 8);
        assert_eq!(s.data, payload);
        // data lives after the section header table + the string tables,
        // 64-aligned (writer.cpp:53-79)
        assert_eq!(s.shdr.sh_offset, 384);
    }

    /// writer_tests.cpp:140-163 (EmptySection): SHT_NOBITS, size counted,
    /// no offset assigned (writer.cpp:67-77).
    #[test]
    fn empty_section() {
        let mut writer = Writer::new();
        let sec = writer.add_empty_section(".test");
        writer.section_mut(sec).set_flags(SHF_ALLOC);
        writer.section_mut(sec).set_size(42);

        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();

        let elf = ElfFile::parse(&blob).unwrap();
        let s = elf.find(".test").unwrap();
        assert_eq!(s.shdr.sh_type, SHT_NOBITS);
        assert_eq!(s.shdr.sh_size, 42);
        assert_eq!(s.shdr.sh_flags, SHF_ALLOC);
        assert_eq!(s.shdr.sh_offset, 0);
        // NOBITS occupies no space in the blob, but its alignment is still
        // accounted (writer.cpp:61-65, E#136376): 64 + 4*64 (header + shdr
        // table) + 26 (.strtab) = 346, rounded up to the empty section's
        // default align 4.
        assert_eq!(writer.get_total_size(), 348);
    }

    /// writer_tests.cpp:165-205 (SymbolSection): null symbol first, entsize
    /// 24, sh_link -> .symstrtab, names resolved through it.
    #[test]
    fn symbol_section() {
        let mut writer = Writer::new();
        let empty = writer.add_empty_section(".empty");

        let symtab = writer.add_symbol_section(".test");
        let sym = writer.add_symbol_entry(symtab, ".test");
        writer.symbol_mut(sym).set_value(2);
        writer.symbol_mut(sym).set_size(42);
        writer.symbol_mut(sym).set_type(STT_SECTION as u32);
        writer.symbol_set_related_section(sym, empty);
        writer.symbol_section_set_info(symtab, 2);

        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();

        let elf = ElfFile::parse(&blob).unwrap();
        let s = elf.find(".test").unwrap();
        assert_eq!(s.shdr.sh_entsize, 24);
        assert_eq!(s.shdr.sh_size, 48); // null + 1
        assert_eq!(s.shdr.sh_info, 2);
        // sh_link -> .symstrtab (symbol_section.cpp:42)
        assert_eq!(
            s.shdr.sh_link as usize,
            elf.find(".symstrtab").unwrap().index
        );
        let syms = elf.symbols(s);
        assert_eq!(syms.len(), 2);
        // null symbol: all-zero except STB_LOCAL/STT_NOTYPE info
        assert_eq!(syms[0].st_name, 0);
        assert_eq!(syms[0].st_info, 0);
        assert_eq!(syms[0].st_shndx, 0);
        // user symbol
        assert_eq!(syms[1].st_value, 2);
        assert_eq!(syms[1].st_size, 42);
        assert_eq!(
            elf64_st_type(syms[1].st_info as u64) as u32,
            STT_SECTION as u32
        );
        assert_eq!(syms[1].st_shndx as usize, elf.find(".empty").unwrap().index);
        // name resolves through .symstrtab
        assert_eq!(elf.symbol_name(s, &syms[1]), ".test");
    }

    /// writer_tests.cpp:245-292 (SymbolSectionStableSort): many symbols,
    /// stable order preserved (all STB_LOCAL), sh_info = n + 1.
    #[test]
    fn symbol_section_stable_sort() {
        let mut writer = Writer::new();
        let symtab = writer.add_symbol_section(".test");
        for i in 0..31 {
            let sym = writer.add_symbol_entry(symtab, &format!(".test{}", i));
            writer.symbol_mut(sym).set_size(2048);
            writer.symbol_mut(sym).set_type(STT_SECTION as u32);
        }
        writer.symbol_section_set_info(symtab, 32);

        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();

        let elf = ElfFile::parse(&blob).unwrap();
        let s = elf.find(".test").unwrap();
        assert_eq!(s.shdr.sh_size, 24 * 32);
        let syms = elf.symbols(s);
        for (i, sym) in syms.iter().enumerate().skip(1) {
            assert_eq!(elf.symbol_name(s, sym), format!(".test{}", i - 1));
        }
    }

    /// writer_tests.cpp:294-355 (RelocationSection): sh_info -> patched
    /// section, sh_link -> symtab, r_info symbol index, entsize 24.
    #[test]
    fn relocation_section() {
        let mut writer = Writer::new();
        let text = writer.add_binary_data_section::<u64>(".test.BinaryData", SHT_PROGBITS);
        writer.section_mut(text).set_size(size_of::<u64>() as u64);

        let symtab = writer.add_symbol_section(".test.Symbols");
        let sym = writer.add_symbol_entry(symtab, ".test.Symbol");
        writer.symbol_mut(sym).set_type(STT_SECTION as u32);
        writer.symbol_mut(sym).set_size(42);

        let rela = writer.add_relocation_section(".test.Relocation");
        writer.relocation_set_section_to_patch(rela, text);
        writer.relocation_set_special_symbol_table(rela, symtab as u32);
        let entry = writer.add_relocation_entry(rela);
        writer.relocation_mut(rela, entry).set_symbol(sym);
        writer.relocation_mut(rela, entry).set_offset(4);
        writer.relocation_mut(rela, entry).set_addend(0);

        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();
        writer.set_sections_start_addr(blob.as_mut_ptr());
        writer.section_mut(text).append_data(&0u64).unwrap();

        let elf = ElfFile::parse(&blob).unwrap();
        let r = elf.find(".test.Relocation").unwrap();
        assert_eq!(r.shdr.sh_type, SHT_RELA);
        assert_eq!(r.shdr.sh_entsize, 24);
        assert_eq!(r.shdr.sh_flags & SHF_INFO_LINK, SHF_INFO_LINK);
        // sh_info -> patched section (relocation_section.cpp:53)
        assert_eq!(
            r.shdr.sh_info as usize,
            elf.find(".test.BinaryData").unwrap().index
        );
        // sh_link -> symtab (setSpecialSymbolTable, the compiler path)
        assert_eq!(
            r.shdr.sh_link as usize,
            elf.find(".test.Symbols").unwrap().index
        );
        let relas = elf.relas(r);
        assert_eq!(relas.len(), 1);
        assert_eq!(relas[0].r_offset, 4);
        assert_eq!(relas[0].r_addend, 0);
        // r_info packs the symbol index (relocation_section.cpp:61-64)
        assert_eq!(elf64_r_sym(relas[0].r_info), 1);
    }

    /// writer_tests.cpp:207-243 (DmaSymbolSection) + 357-421 (RelocSection
    /// ForDmaSymbols).
    #[test]
    fn dma_symbol_section() {
        let mut writer = Writer::new();
        let text = writer.add_binary_data_section::<u64>(".b", SHT_PROGBITS);
        writer.section_mut(text).set_size(8);

        let dma_sec = writer.add_dma_symbol_section(".dma");
        let entry = writer.add_dma_symbol_entry(dma_sec);
        let mut e = DmaSymbolEntry::default();
        e.io_index = 1;
        e.address = 0xB;
        e.shapes = [1, 1, 1, 1, 1, 1];
        e.strides = [1, 2, 3, 4, 5, 6];
        e.tile_offsets = [0, 0, 1, 0, 0, 0];
        e.dma_shapes = [1, 1, 1, 1, 1, 1];
        e.dma_strides = [1, 2, 3, 4, 5, 6];
        e.dma_size = 4;
        writer.dma_symbol_mut(dma_sec, entry).set_dma_symbol(e);

        let rela = writer.add_relocation_section(".r");
        writer.relocation_set_section_to_patch(rela, text);
        writer.relocation_set_special_symbol_table(rela, dma_sec as u32);
        let r = writer.add_relocation_entry(rela);
        writer.relocation_mut(rela, r).set_special_symbol(0);
        writer.relocation_mut(rela, r).set_offset(0);

        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();

        let elf = ElfFile::parse(&blob).unwrap();
        let s = elf.find(".dma").unwrap();
        assert_eq!(s.shdr.sh_type, VPU_SHT_DMA_SYMBOLS);
        assert_eq!(s.shdr.sh_entsize, 144);
        assert_eq!(s.shdr.sh_size, 144);
        assert_eq!(&s.data[..144], struct_bytes(&e));
        // reloc sh_link -> dma symbol section
        let rr = elf.find(".r").unwrap();
        assert_eq!(rr.shdr.sh_link as usize, s.index);
    }

    /// writer_tests.cpp:423-475 (SpecialSymReloc): VPU_RT_SYMTAB /
    /// VPU_NNRD_SYM_* wiring survives the r_info packing.
    #[test]
    fn special_sym_reloc() {
        let mut writer = Writer::new();
        let text = writer.add_binary_data_section::<u64>(".b", SHT_PROGBITS);
        writer.section_mut(text).set_size(8);

        let rela = writer.add_relocation_section(".r");
        writer.relocation_set_section_to_patch(rela, text);
        writer.relocation_set_special_symbol_table(rela, VPU_RT_SYMTAB);
        let r = writer.add_relocation_entry(rela);
        writer.relocation_mut(rela, r).set_type(R_VPU_64);
        writer
            .relocation_mut(rela, r)
            .set_special_symbol(VPU_NNRD_SYM_RTM_DMA0);
        writer.relocation_mut(rela, r).set_offset(0);

        writer.prepare_writer().unwrap();
        let mut blob = vec![0u8; writer.get_total_size()];
        writer.generate_elf(&mut blob).unwrap();

        let elf = ElfFile::parse(&blob).unwrap();
        let rr = elf.find(".r").unwrap();
        assert_eq!(rr.shdr.sh_link, VPU_RT_SYMTAB);
        let relas = elf.relas(rr);
        assert_eq!(elf64_r_sym(relas[0].r_info), VPU_NNRD_SYM_RTM_DMA0);
        assert_eq!(elf64_r_type(relas[0].r_info), R_VPU_64);
    }

    /// writer_tests.cpp:477-483 (WrongState): generateELF without
    /// prepareWriter throws ImplausibleState.
    #[test]
    fn wrong_state() {
        let mut writer = Writer::new();
        let mut blob = vec![0u8; 256];
        let err = writer.generate_elf(&mut blob).unwrap_err();
        assert_eq!(err.error_code, ErrorCode::ElfErrorImplausibleState);
    }

    /// Bounds checks of writeRawBytesToStorageVector (writer.cpp:199-200).
    #[test]
    fn write_bounds_checks() {
        let mut storage = [0u8; 8];
        assert_eq!(
            Writer::write_raw_bytes_to_storage_vector(&mut storage, 8, 8, &[0])
                .unwrap_err()
                .error_code,
            ErrorCode::ElfErrorUnknown // RuntimeError alias
        );
        assert_eq!(
            Writer::write_raw_bytes_to_storage_vector(&mut storage, 8, 4, &[0; 5])
                .unwrap_err()
                .error_code,
            ErrorCode::ElfErrorUnknown
        );
        assert!(Writer::write_raw_bytes_to_storage_vector(&mut storage, 8, 4, &[0; 4]).is_ok());
    }
}

// --- Kani harnesses (verification pass; translation frozen) ------------------------
//
// The section-layout arithmetic of prepareWriter (writer.cpp:37-80, the
// E#136376 alignment accounting) and the write bounds of
// writeRawBytesToStorageVector (writer.cpp:191-205).

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// writeRawBytesToStorageVector never panics for ANY offset/length pair:
    /// out-of-bounds requests take the Err path, in-bounds ones write exactly
    /// the source bytes (checked by comparing the mutated prefix).
    /// (unwind bound required: the untouched-prefix check loops over the
    /// symbolic offset -- without it CBMC's unrolling diverges.)
    #[kani::proof]
    #[kani::unwind(32)]
    fn write_raw_bytes_bounds_all_inputs() {
        let mut storage = [0u8; 16];
        let source = [1u8, 2, 3, 4];
        let offset: usize = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 4);
        kani::assume(offset <= 16);

        let result =
            Writer::write_raw_bytes_to_storage_vector(&mut storage, 16, offset, &source[..len]);

        // writer.cpp:199-200: ok iff offset < len(storage) AND the write fits
        if offset < 16 && offset + len <= 16 {
            assert!(result.is_ok());
            assert_eq!(result.unwrap(), offset + len);
            assert_eq!(&storage[offset..offset + len], &source[..len]);
            // bytes outside the written range are untouched
            for i in 0..offset {
                assert_eq!(storage[i], 0);
            }
        } else {
            assert!(result.is_err());
        }
    }

    // --- EXTRACTION (writer.cpp:47-79) --------------------------------------
    //
    // prepareWriter/generateELF themselves are NOT directly harnessable:
    // even a fully concrete Writer::new + prepare_writer run exceeds 10 min
    // in Kani 0.67 BMC (the String/Vec heap substrate -- name clones, Vec
    // extend/reserve -- explodes the solver; probe recorded 2026-11-26).
    // Following the mission's extraction rule, the offset-accounting loop is
    // lifted VERBATIM from prepare_writer (same statement order, E#136376
    // alignment accounting included) with the Section struct collapsed to
    // its (kind, size, align) triple. The write bounds of the serialization
    // step ARE directly harnessed above (write_raw_bytes_bounds_all_inputs).

    /// The writer.cpp:53-79 accounting, 1:1 on (kind, size, align) triples.
    /// Returns (data_offset, total_binary_size, assigned sh_offset per
    /// section; None = no offset assigned, the Empty/zero-size quirk).
    fn extracted_prepare_layout(
        sections: &[(bool, u64, u64)], // (is_empty_kind, size, addr_align)
        ehsize: usize,
        shentsize: usize,
    ) -> (usize, usize, Vec<Option<u64>>) {
        let shnum = sections.len();
        let mut cur_offset = ehsize;
        let mut e_shoff = 0usize;
        if shnum != 0 {
            e_shoff = align_up(cur_offset, shentsize);
            cur_offset = e_shoff;
        }
        cur_offset += shnum * shentsize;

        let data_offset = cur_offset;
        let mut total_binary_size = cur_offset;

        let mut offsets = Vec::with_capacity(shnum);
        for i in 0..sections.len() {
            let (_, _, align) = sections[i];
            total_binary_size = align_up(total_binary_size, align as usize);
            let is_not_empty_section = !sections[i].0;
            let has_data = sections[i].1 != 0;
            if is_not_empty_section && has_data {
                offsets.push(Some(total_binary_size as u64));
                total_binary_size += sections[i].1 as usize;
            } else {
                offsets.push(None);
            }
        }
        (data_offset, total_binary_size, offsets)
    }

    /// For EVERY section list (sizes, alignments, kinds) the extracted
    /// accounting satisfies the invariants the reader's
    /// validateNoSectionsOverlap (reader.hpp:205-247) later relies on:
    /// sections fit in the blob, assigned offsets honor alignment, data
    /// ranges are monotonically increasing and non-overlapping, and the
    /// section header table sits fully inside the blob before any data.
    #[kani::proof]
    #[kani::unwind(8)] // N=4 fixed: init/layout/check loops are 0..4 (+1 each)
    fn prepare_layout_invariants_all_inputs() {
        const N: usize = 4;
        let mut sections: [(bool, u64, u64); N] = [(false, 0, 1); N];
        for i in 0..N {
            let size: u64 = kani::any();
            let align: u64 = kani::any();
            let is_empty: bool = kani::any();
            kani::assume(size <= 1024);
            // legal ELF alignments only (0/1 = no constraint, else pow2)
            kani::assume(align <= 1024);
            kani::assume(align == 0 || align == 1 || (align & (align - 1)) == 0);
            // keep align_up's size + alignment - 1 inside u64
            kani::assume(size <= u64::MAX - align);
            sections[i] = (is_empty, size, align);
        }

        let (data_offset, total, offsets) = extracted_prepare_layout(&sections, 64, 64);

        // data starts after ELF header + section header table
        assert!(data_offset == 64 + N * 64);
        assert!(total >= data_offset);

        let mut prev_end = data_offset;
        for i in 0..N {
            let (is_empty, size, align) = sections[i];
            let norm = if align == 0 { 1 } else { align };
            if let Some(off) = offsets[i] {
                // only non-empty sections with data get offsets
                assert!(!is_empty && size > 0);
                assert!(off as usize >= prev_end); // monotonic, non-overlap
                assert!(off as u64 % norm == 0); // alignment honored
                assert!(off as usize + size as usize <= total); // fits
                prev_end = off as usize + size as usize;
            } else {
                // the no-offset quirk: empty kind or zero size
                assert!(is_empty || size == 0);
            }
        }
        // the accounting never loses sections
        assert_eq!(offsets.len(), N);
    }
}
