//! The zeolite Level-Zero driver cdylib (Stage 7a): re-exports the
//! translated L0 DDI ProcAddrTable entry points (src/l0/ddi.rs) so the
//! dynamic symbol table carries them — the beginnings of a drop-in
//! libze_intel_npu.so.1. The graph extension, metric (zet) and sysman
//! (zes) tables are Stage 7b.

pub use zeolite::l0::ddi::*;
