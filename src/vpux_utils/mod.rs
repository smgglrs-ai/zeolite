//! vpux_utils, 1:1 from intel-npu-compiler/src/vpux_utils @ 0ce4ad625,
//! namespace `vpux`.
//!
//! Wave-1 scope: the CORE utilities (the leaf dependencies of everything
//! else) — mem_size, numeric, checked_cast, error, common_string_utils,
//! mask, simple_math, quant_params, env, developer_build_utils,
//! developer_path_utils, memory_usage, simulated_annealing, the float
//! types, and the Logger. The `ov/` (OpenVINO config/options) and
//! `profiling/` (flatbuffers parser + reports) subtrees are DEFERRED to a
//! later wave — they drag in the OV public API and the profiling.fbs
//! schema; see docs/vpux-leaf-report.md. The pure-STL replacement headers
//! (small_vector, string_ref, array_ref, optional, dense_map...) have no
//! Rust translation by design — Rust's std types ARE those shims.
//!
//! Module map (hpp+cpp merged per C++ file):
//!   error.rs                 <- core/error.{hpp,cpp}
//!   numeric.rs               <- core/numeric.hpp
//!   checked_cast.rs          <- core/checked_cast.hpp
//!   mem_size.rs              <- core/mem_size.{hpp,cpp}
//!   common_string_utils.rs   <- core/common_string_utils.{hpp,cpp}
//!   mask.rs                  <- core/mask.{hpp,cpp}
//!   simple_math.rs           <- core/simple_math.{hpp,cpp}
//!   quant_params.rs          <- core/quant_params.hpp
//!   env.rs                   <- core/env.hpp + core/unix/env.cpp
//!   developer_build_utils.rs <- core/developer_build_utils.cpp
//!   developer_path_utils.rs  <- core/developer_path_utils.cpp
//!   memory_usage.rs          <- core/memory_usage.hpp + unix/memory_usage.cpp
//!   simulated_annealing.rs   <- algorithm/simulated_annealing.{hpp,cpp}
//!   logger.rs                <- logger/logger.{hpp,cpp} + common_logger.cpp
//!   types/                   <- core/type/{float16,bfloat16,float8_e4m3,
//!                              float8_e5m2,float8_e8m0,float4_e2m1}

pub mod checked_cast;
pub mod common_string_utils;
pub mod error;
pub mod logger;
pub mod mask;
pub mod mem_size;
pub mod misc; // quant_params + env + developer_* + memory_usage + annealing
pub mod numeric;
pub mod simple_math;
pub mod types;

pub use error::VpuxException;
pub use mask::Mask;
pub use mem_size::{align_mem_size, MemSize, MemType};
pub use misc::{
    concatenate_path, get_env_var, get_env_var_or, get_peak_memory_usage, is_perf_debug_mode,
    QuantizationParam, QuantizationParamMap,
};
pub use simple_math::{IntOrFloat, MathExpression};
