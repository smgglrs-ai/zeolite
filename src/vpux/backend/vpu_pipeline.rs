//! The `buildVPUPipeline` phase (compiler.cpp phase 4 of 7 — the wave-0
//! DEFAULT_HW_PHASES list) resolved for the golden config to the
//! arch40xx VPU DefaultHW pipeline: the wave-7 flattened builder in
//! [`crate::vpux::dialect::vpu::transforms::pipelines`], re-exported
//! here as the backend wiring point (dialect_pipeline_strategy.cpp:166
//! — `VPU::arch40xx::buildDefaultHWPipeline(pm, options)` between
//! buildLowerIE2VPUPipeline and buildLowerVPU2VPUIP).
//!
//! MERGE NOTE: this module is the ONE wiring point this wave adds to
//! `src/vpux/backend/`; `backend/mod.rs` gained only the `pub mod` line.

pub use crate::vpux::dialect::vpu::transforms::pipelines::{
    build_vpu_default_hw_pipeline_40xx, run_until_first_loud_member, run_vpu_default_hw_pipeline,
    VpuEntry,
};
