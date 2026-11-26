//! Verus-verified components for zeolite (stage 8 verification pass)
//!
//! Re-declares the pure-integer cores of the frozen translation inside
//! verus!{} blocks and proves properties for ALL inputs (deductive,
//! unbounded), generalizing the bounded Kani harnesses in src/.
//!
//! Proof categories:
//!   - ELF symbol/relocation bit packing (elf_types): mirrors the
//!     src/elf/types.rs Kani harnesses, unbounded.
//!   - ELF layout bounds (elf_layout): align_up/is_power_of_two for all
//!     inputs + the prepareWriter offset-accounting invariants by
//!     induction over the section list (mirrors elf/utils.rs, elf/writer.rs).
//!   - ioctl encode/decode roundtrip (ioctl): the DRM ABI for every valid
//!     (dir, type, nr, size) tuple (mirrors src/uapi.rs).
//!   - SerialDescriptor chain well-formedness (serial_chain): 8-alignment,
//!     data-after-descriptor, and chain termination for ALL chains
//!     satisfying the writer's link invariant (mirrors src/workload.rs).
//!   - struct offsets (struct_offsets): the C static_assert pins for
//!     Ehdr64/Shdr64/Sym64/SerialDescriptor as arithmetic equalities.
//!
//! Drift detection: scripts/run-verus.sh compares these re-declarations
//! against src/ (struct fields, constants) and fails on divergence.

#![no_std]

use vstd::prelude::*;

pub mod elf_types;
pub mod elf_layout;
pub mod ioctl;
pub mod serial_chain;
pub mod struct_offsets;
