//! The Level-Zero API layer (Stages 7a+7b): api/*.cpp + source/*.cpp +
//! api/ext/* + source/ext/* of umd/level_zero_driver, translated 1:1 on
//! top of the Stage 1-3 vpu_driver stack — the core surface (7a) plus the
//! graph extension, profiling data, DiskCache/vcl compiler, metrics
//! (zet), sysman (zes) and the zex private functions (7b).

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
