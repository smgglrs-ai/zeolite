//! Per-arch HwInfo tables.

pub mod vpu37xx;
pub mod vpu40xx;
pub mod vpu50xx;
pub mod vpu60xx;

pub use vpu37xx::get_hw_info37xx;
pub use vpu40xx::get_hw_info40xx;
pub use vpu50xx::get_hw_info50xx;
pub use vpu60xx::get_hw_info60xx;
