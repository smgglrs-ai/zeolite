//! The Level-Zero API layer (Stage 7a): api/*.cpp + source/*.cpp of
//! umd/level_zero_driver, translated 1:1 on top of the Stage 1-3
//! vpu_driver stack. The graph extension (source/ext/*), the metric/
//! sysman surfaces (zet_*/zes_*) and the DDI table exports for them are
//! Stage 7b.
//!
//! The full core surface is translated even where a path is unreachable
//! until 7b (e.g. fence/counter-event plumbing), so parts are dead code
//! by design.

#![allow(dead_code)]

pub mod cmdlist;
pub mod cmdqueue;
pub mod context;
pub mod ddi;
pub mod device;
pub mod driver;
pub mod event;
pub mod eventpool;
pub mod fence;
pub mod handles;
pub mod memory;
pub mod timer;
pub mod types;
