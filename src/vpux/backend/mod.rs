//! The backend targets. NPU40XX first (Lunar Lake / NPU4000, device_id
//! 0x643E — the golden harness target); NPU37XX/50XX/60XX follow once
//! 40XX equivalence is proven (docs/vpux-translation.md §5, waves 5-6).
//!
//! Wave 6 owns this tree: the VPUIP dialect surface + async scheduling
//! ([`vpux_ip`]), the VPURT dialect surface ([`vpurt`]), and the NPU40XX
//! backend pipelines ([`npu40xx`]) — the LowerVPU2VPUIP bufferization,
//! the arch40xx VPUIP DefaultHW pass order, and the VPUIP→ELF lowering
//! that ends in the blob bytes. `src/vpux/passes/` (the IE tail) stays
//! with the parallel agent; the merge point is the
//! compiler.cpp:1108-1110 phase order recorded in passes/mod.rs.

pub mod lower_vpu2_vpuip;
pub mod npu40xx;
pub mod vpu_pipeline;
pub mod vpurt;
pub mod vpux_ip;

use crate::vpux::ir::IrContext;
use crate::vpux::passes::{Pass, PassContext, PassError, UntranslatedPass};

/// A member whose reference pass is implemented in the blob EMITTER
/// (`src/vpux/elf_out/**` / the backend allocators), not as a pipeline
/// Pass: the reference runs it in the pipeline, our translation
/// performs the same logic at blob-emit time, and the five full-blob
/// byte gates prove the behavior (stage38-regdebt — the
/// implemented-unregistered census class, flipped). `run` is a
/// pipeline-time no-op BY DESIGN — the work happens when
/// `elf_out::blob::emit_blob` walks the finished IR.
pub struct EmitterImplemented {
    pub id: &'static str,
    /// The Rust module implementing the logic (e.g.
    /// `src/vpux/elf_out/work_items.rs`).
    pub module: &'static str,
    pub citation: &'static str,
}

/// One backend pipeline entry — a translated pass, an
/// emitter-implemented member, or a loud gap (the wave-4
/// `IEPipelineEntry` / wave-5 `LowerIe2VpuEntry` shape, kept parallel
/// so the merged pipeline builder consumes all three).
pub enum BackendEntry {
    Pass(Box<dyn Pass>),
    Emitter(EmitterImplemented),
    Gap(UntranslatedPass),
}

impl BackendEntry {
    pub fn name(&self) -> &'static str {
        match self {
            BackendEntry::Pass(p) => p.name(),
            BackendEntry::Emitter(e) => e.id,
            BackendEntry::Gap(g) => g.name(),
        }
    }

    /// Run one entry (the gap errors loudly by name — the wave-6
    /// discipline; the tail runner catches the gap error and records
    /// the skip; the emitter entry is a pipeline-time no-op — its
    /// logic runs at blob-emit time, byte-gated).
    pub fn run(&mut self, ctx: &mut IrContext, pc: &PassContext) -> Result<(), PassError> {
        match self {
            BackendEntry::Pass(p) => p.run(ctx, pc),
            BackendEntry::Emitter(_) => Ok(()),
            BackendEntry::Gap(g) => g.run(ctx, pc),
        }
    }
}
