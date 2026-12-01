//! ZDEC13 probe (session-private): an env-gated scheduler trace that
//! mirrors the reference compiler's LOG_TRACE output
//! (`feasible-memory-scheduler-allocator` + `prefetch-data-ops` loggers)
//! line-for-line, so our FeasibleAllocation rounds can be diffed
//! against the reference's own trace run member-for-member (the
//! stage30-mnist5 method, extended to zdec2's 76-exec graph).
//!
//! Off by default (`ZDEC13_SCHED_TRACE` unset = zero output, zero
//! behavior change). The file is opened once; every line goes through
//! a mutex. Message text is normalized (no timestamps) — the diffing
//! script strips the reference's `[TRACE] ts [logger]` prefix and all
//! leading indentation before comparing.

use std::fs::OpenOptions;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

fn trace_file() -> Option<&'static Mutex<std::fs::File>> {
    static FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    FILE.get_or_init(|| {
        let path = std::env::var("ZDEC13_SCHED_TRACE").ok()?;
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path)
            .ok()?;
        Some(Mutex::new(f))
    })
    .as_ref()
}

/// One trace line (indentation pre-folded into `msg` by the caller).
pub fn strace(msg: &str) {
    if let Some(f) = trace_file() {
        let _ = writeln!(f.lock().unwrap(), "{msg}");
    }
}

pub fn enabled() -> bool {
    trace_file().is_some()
}

/// The `exec kind` spelling the reference's Aligning-executor-pipeline
/// line uses (`DMA_NN_DDR`, `DPU`, ...).
pub fn pipeline_name(q: &crate::vpux::core::execution_group_analysis::TaskQueueType) -> String {
    use crate::vpux::core::barrier_info::get_dma_channel_from_encoded_id;
    use crate::vpux::core::barrier_info::DmaChannelType;
    use crate::vpux::core::execution_group_analysis::ExecutorKind;
    if q.exec_kind == ExecutorKind::DMA_NN {
        let ch = match get_dma_channel_from_encoded_id(q.id) {
            DmaChannelType::DDR => "DDR",
            DmaChannelType::CMX => "CMX",
            DmaChannelType::NOT_SPECIFIED => "NOT_SPECIFIED",
        };
        format!("DMA_NN_{ch}")
    } else {
        format!("{:?}", q.exec_kind)
    }
}
