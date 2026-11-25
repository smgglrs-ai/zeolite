//! vpux_elf core library, 1:1 from npu_compiler_elf/core (src + include).
//! Stage 5 of the translation plan: the emitter side (writer.cpp + the
//! writer/ section family) replaces the former hand-rolled ELF emission in
//! full; the reader/accessor side moved here from vpux_loader.rs (which
//! translated it in Stage 4) per rule 1.
//!
//! Layout:
//!   types.rs    — types/*.hpp (elf_header, section_header, symbol_entry,
//!                 relocation_entry, elf_structs, data_types,
//!                 vpu_extensions, dma_symbol_entry)
//!   utils.rs    — utils/error.hpp, utils.cpp, version.cpp
//!   writer.rs   — writer.cpp + writer/{section,string_section,symbol,
//!                 symbol_section,relocation,relocation_section,
//!                 empty_section,binary_data_section,dma_symbol,
//!                 dma_symbol_section}
//!   reader.rs   — reader.hpp (Reader<Elf64>) + the ElfFile convenience view
//!   accessor.rs — accessor.hpp (AccessManager family, emplace policies,
//!                 buffer factories, FSAccessManager)
//!
//! The pre-Stage-5 flat `elf.rs` public surface is re-exported so the rest
//! of the crate is unchanged.

#![allow(unused_imports)] // facade re-exports

pub mod accessor;
pub mod reader;
pub mod types;
pub mod utils;
pub mod writer;

pub use accessor::{
    AccessManager, DdrAccessManager, DdrAlwaysEmplaceAccessManager, DdrNeverEmplaceAccessManager,
    DdrStandardEmplace, FsAccessManager, get_emplaced_buffer, hybrid_get_allocated_buffer,
};
pub use reader::{ElfFile, Reader, SectionView};
pub use types::*;
pub use utils::{
    align_up, check_elf_magic, check_elf_magic_hdr, has_memory_footprint, has_npu_access,
    is_network_io, is_power_of_two, normalize_alignment, ElfError, ErrorCode, Version,
    VersionType,
};
pub use writer::{
    DmaSymbol, Relocation, Section, SectionKind, Symbol, SymbolRef, Writer,
};
