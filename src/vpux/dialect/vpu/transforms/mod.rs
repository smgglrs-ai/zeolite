//! The arch40xx VPU DefaultHW pipeline (wave 7): the ~57-member pass
//! sequence that runs between IE→VPU conversion and LowerVPU2VPUIP —
//! THE divergence-ledger stage 1 (docs/vpux-wave6-report.md).
//!
//! `pipelines` holds the PINNED flattened order with the golden-config
//! option resolution and the three entry kinds (translated pass /
//! self-checking no-op proof / loud gap); `adjust_memory_space` is the
//! first translated member (the NCE CMX-copy insertion).

pub mod adjust_memory_space;
pub mod adjust_memory_space_for_shv_ops;
pub mod pipelines;
