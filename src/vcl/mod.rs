//! The vcl C ABI shell, 1:1 from intel-npu-compiler
//! src/vpux_driver_compiler @ 0ce4ad625:
//!   - include/compatibility/npu_driver_compiler.h (the C ABI decls)
//!   - src/vpux_compiler_l0/vcl_compiler.cpp   (VPUXCompilerL0)
//!   - src/vpux_compiler_l0/vcl_executable.cpp (VPUXExecutableL0)
//!   - src/vpux_compiler_l0/vcl_query_network.cpp (VPUXQueryNetworkL0)
//!   - src/vpux_compiler_l0/vcl_profiling.cpp  (VPUXProfilingL0)
//!   - src/vpux_compiler_l0/vcl_bridge.cpp     (the extern "C" surface)
//!   - include/vcl_logger.hpp                  (VCLLogger)
//!
//! STATUS (honest milestone): the ABI surface, handle lifetime state
//! machine, logger, query-network serialization, profiling raw passthrough
//! and the deviceID->platform / option-table logic are translated 1:1.
//! The COMPILE call itself (importNetwork) requires the vpux_compiler
//! frontend (MLIR passes, later waves) — until that exists,
//! vclExecutableCreate returns VCL_RESULT_ERROR_UNSUPPORTED_FEATURE with
//! the reason in the log handle. Everything else behaves exactly like the
//! C++ shell so the drop-in ABI story is testable now.
//!
//! The `zeolite-vcl` cdylib (tools/zeolite-vcl) exports these symbols with
//! soname libopenvino_intel_npu_compiler.so — the name the OpenVINO plugin
//! dlopens.

pub mod bridge;
pub mod compiler;
pub mod executable;
pub mod logger;
pub mod profiling;
pub mod query_network;
pub mod types;

pub use bridge::*;
pub use compiler::{platform_for_device_id, VpuCompilerL0};
pub use executable::VpuExecutableL0;
pub use logger::VclLogger;
pub use profiling::VpuProfilingL0;
pub use query_network::VpuQueryNetworkL0;
pub use types::*;
