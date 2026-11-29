//! The backend targets. NPU40XX first (Lunar Lake / NPU4000, device_id
//! 0x643E — the golden harness target); NPU37XX/50XX/60XX follow once
//! 40XX equivalence is proven (docs/vpux-translation.md §5, waves 5-6).

pub mod npu40xx;
