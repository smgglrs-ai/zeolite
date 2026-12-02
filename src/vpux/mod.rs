//! The npu_compiler 1:1 translation scaffold (wave 0).
//!
//! Reference: ~/Code/github.com/openvinotoolkit/npu_compiler @ 0ce4ad625
//! ("UD2026.44 RC3") — the Intel NPU compiler (vpux_compiler, ~450k l C++
//! + ~76k l .td, plus vpux_utils / vm_runtime / npu_bytecode_utils /
//! vpux_driver_compiler). The full translation plan, wave decomposition and
//! equivalence-gate definitions live in docs/vpux-translation.md.
//!
//! Module map (each maps to a reference tree; see the plan for the wave in
//! which its 1:1 translation lands):
//!
//! - [`ir`]         — the MLIR-shaped IR substrate: Operation/Region/Block/
//!                    Value/Type + the dialect registry translated from the
//!                    vpux tablegen (.td) definitions. We do NOT translate
//!                    LLVM/MLIR itself (decision + rationale in the plan).
//! - [`passes`]     — the pass-manager skeleton with the REFERENCE pipeline
//!                    order (NPU40XX default-hw-mode); no pass reordering
//!                    vs. the reference (the no-KMD-reordering rule's
//!                    compiler-side analog).
//! - [`frontend`]   — the OV-IR entry: the xml/bin vcl marshalling format
//!                    (xml_deserializer.cpp:76-160) + the IE dialect import.
//! - `backend`      — NPU40XX first (37/50/60XX later): dialect pipeline
//!                    strategy, VPUIP lowering, the ELF emit side.
//! - [`elf_out`]    — the emit-side contract: the 1:1 vpux_elf Writer
//!                    (src/elf, translated from npu_compiler_elf) driven to
//!                    re-emit parsed compiler output; ElfParser (src/
//!                    elf_parser.rs) is the reader-side oracle.
//! - [`vcl`]        — the vcl C ABI driver used by the golden harness
//!                    (`zeolite vpux-golden`): dlopen the REAL compiler
//!                    loader and produce the golden blobs the translation
//!                    must eventually match byte-for-byte.
//! - [`diff`]       — `zeolite vpux-diff`: ELF section-aware blob diff, the
//!                    byte-equivalence gate of the whole project.

pub mod backend;
pub mod census;
pub mod conversion;
pub mod core;
pub mod dialect;
pub mod diff;
pub mod elf_out;
pub mod frontend;
pub mod ir;
pub mod lit;
pub mod passes;
pub mod shave_codegen;
pub mod vcl;
