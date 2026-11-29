//! npu_bytecode_utils, 1:1 from intel-npu-compiler
//! src/npu_bytecode_utils (checkout 0ce4ad625), namespace `intel_npu::vm`.
//!
//! SCOPE NOTE (cross-check finding, 2026-11-29): despite the name,
//! npu_bytecode_utils is NOT the DPU instruction-word / barrier-config
//! encoding library. It is the container format + VM opcode table for the
//! new "managed runtime" bytecode blob (magic 'NPUByte\0'): a sectioned
//! file (function / constant / string / kernel / type / metadata sections)
//! whose function bodies are a register-based VM ISA (add.i64,
//! cmd_list.add_kernel, buffer.create, ...). The DPU field encodings zeolite
//! derived bottom-up (docs/dpu-field-derivation.md, workload_dpu*.rs
//! emitters) live in the vpux_compiler frontend and the SHAVE/DU structures
//! — NOT here. There is therefore no overlap to cross-check against
//! docs/dpu-field-derivation.md; the two must not be conflated. See
//! docs/vpux-leaf-report.md.
//!
//! Module map (one Rust file per C++ file, both hpp+cpp merged):
//!   span.rs                 <- span.hpp
//!   serialization_utils.rs  <- serialization_utils.hpp
//!   except.rs               <- except.hpp + except.cpp
//!   format.rs               <- format.hpp + format.cpp
//!   print_utils.rs          <- print_utils.hpp + print_utils.cpp
//!   logger.rs               <- logger.hpp + logger.cpp (non-developer subset)
//!   managed_vector.rs       <- managed_vector.hpp
//!   magic_number.rs         <- magic_number.hpp + magic_number.cpp
//!   version.rs              <- version.hpp + version.cpp
//!   instructions.rs         <- instructions.hpp + instructions.cpp
//!   section_header_table.rs <- section_header_table.hpp + .cpp
//!   type_section.rs         <- type_section.hpp + type_section.cpp
//!   bytecode_reader.rs      <- bytecode_reader.hpp + bytecode_reader.cpp
//!   network_description.rs  <- network_description.hpp + network_description.cpp
//!
//! Judgment calls (TRANSLATION_PLAN rule 7):
//! - C++ `Span<uint8_t>& buffer` advanced by parseValueFrom becomes a
//!   Copy `Span<'a>` passed `&mut` — same consume-on-success semantics.
//! - C++ memcpy-based (native-endian) value serialization is rendered with
//!   to_le_bytes/from_le_bytes: every NPU target in scope is little-endian
//!   (x86 host, NPU SHAVE), matching C++ on those hosts.
//! - Exceptions (NPU_VM_THROW) become `Result<_, VmError>` where the C++
//!   call can throw; the parseXxx() bool-returning APIs stay bool.
//! - ov::element::Type / ov::PartialShape have no OV dependency here: a
//!   minimal `ElementType` / `PartialShape` mirror is defined in
//!   network_description.rs with the ov semantics the parser relies on
//!   (dynamic dims, type names), cited per use.
//! - print() functions keep stdout as the destination; a `fmt::Write`
//!   variant (`print_to`) is provided for tests.

pub mod bytecode_reader;
pub mod except;
pub mod format;
pub mod instructions;
pub mod logger;
pub mod magic_number;
pub mod managed_vector;
pub mod network_description;
pub mod print_utils;
pub mod section_header_table;
pub mod serialization_utils;
pub mod span;
pub mod type_section;
pub mod version;

pub use bytecode_reader::BytecodeReader;
pub use except::VmError;
pub use magic_number::{MagicNumber, MAGIC_NUMBER, MAGIC_NUMBER_SIZE};
pub use network_description::{
    parse_network_metadata, IODescriptor, MetadataRecordKind, NetworkMetadata,
};
pub use section_header_table::{SectionHeader, SectionHeaderTable, SectionType};
pub use span::Span;
pub use type_section::{
    extract_type_byte_sizes, lookup_type_byte_size, BufferType, FloatType, FloatTypeFormat,
    FunctionType, IntegerType, OpaqueType, Type, TypeCode,
};
pub use version::Version;
