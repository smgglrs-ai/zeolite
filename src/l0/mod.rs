//! The Level-Zero API layer (Stages 7a+7b): api/*.cpp + source/*.cpp +
//! api/ext/* + source/ext/* of umd/level_zero_driver, translated 1:1 on
//! top of the Stage 1-3 vpu_driver stack — the core surface (7a) plus the
//! graph extension, profiling data, DiskCache/vcl compiler, metrics
//! (zet), sysman (zes) and the zex private functions (7b).

// The identifiers mirror the Level Zero C API VERBATIM (ze_result_t
// handle/param spellings — hDevice, pNext, pfnDestroy, ...; the *_t
// typedefs — zet_metric_handle_t, ...); the 1:1 fidelity rule keeps
// them over idiomatic snake_case/UpperCamelCase. The `unsafe { }`
// body wrappers inside the `pub unsafe extern "C" fn`s stay too —
// redundant under edition 2021 (the fn body is already an unsafe
// scope), load-bearing the day the crate moves to edition 2024
// (unsafe_op_in_unsafe_fn).
#![allow(non_snake_case)]
#![allow(non_camel_case_types)]
#![allow(unused_unsafe)]
#![allow(dead_code)]

pub mod cityhash;
pub mod cmdlist;
pub mod cmdqueue;
pub mod compiler;
pub mod context;
pub mod ddi;
pub mod device;
pub mod disk_cache;
pub mod driver;
pub mod event;
pub mod eventpool;
pub mod fence;
pub mod graph;
pub mod handles;
pub mod hash_function;
pub mod memory;
pub mod metric;
pub mod profiling_data;
pub mod timer;
pub mod types;
pub mod zes;
pub mod zet;
pub mod zex;
