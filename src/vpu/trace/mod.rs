//! Stage 6 of the zeolite translation plan: the tracing/telemetry layer —
//! vpu_driver/source/command/command_buffer_trace.cpp,
//! os_interface/vpu_driver_ioctl_trace.cpp and
//! utilities/trace_perfetto.{hpp,cpp} (~860 lines C++).
//!
//! - command_buffer_trace: the VPUCommandBuffer JSON dump formatters
//!   (methods on VpuCommandBuffer, as in C++).
//! - ioctl_trace: the per-ioctl pretty-printers behind the LOG(IOCTL)
//!   lines in VPUDriverApi::doIoctl (vpu_driver_api.cpp:55, 61).
//! - perfetto: the TRACE_EVENT/TRACE_COUNTER layer and the BO counters,
//!   gated behind the `tracing` cargo feature (the C++ ENABLE_NPU_
//!   PERFETTO_BUILD). Off by default — a perfetto-less build, no-ops at
//!   compile time (trace_perfetto.hpp:48-64).

pub mod command_buffer_trace;
pub mod ioctl_trace;
pub mod perfetto;
