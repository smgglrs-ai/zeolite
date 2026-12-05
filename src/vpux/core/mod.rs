//! The npu_compiler CORE analysis layer, translated 1:1 from
//! `src/vpux_compiler/src/core/` (+ the two scheduler-facing utils
//! `linear_scan.hpp` / `partitioner.hpp`).
//!
//! Wave-3 scope (honest): the dependency graph (async_deps_info), the
//! linear-scan allocation machinery (partitioner / linear_scan /
//! linear_scan_handler), cycle-cost bookkeeping (cycle_cost_info), the
//! execution-group analysis, and the scheduler CONTROL-EDGES framework.
//! barrier_info (3,781 l), the full feasible_memory_scheduler +
//! concurrent_scheduler, aliases_info / mem_live_range_info / allocation_info,
//! tiling and the cost models are the recorded next increments (see
//! docs/vpux-wave3-report.md).

pub mod aliases_info;
pub mod allocation_info;
pub mod async_deps_info;
pub mod barrier_info;
pub mod barrier_simulator;
pub mod control_edge_generator;
pub mod control_edges;
pub mod cycle_cost_info;
pub mod execution_group_analysis;
pub mod feasible_memory_scheduler;
pub mod feasible_memory_scheduler_spilling;
pub mod linear_scan;
pub mod mem_live_range_info;
pub mod partitioner;
pub mod prefetch_data_ops;
pub mod sched_trace;
