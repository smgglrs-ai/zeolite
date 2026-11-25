//! Level-gated logger, translated 1:1 from
//! vpu_driver/source/utilities/log.{hpp,cpp} (107 + 98 lines).
//!
//! The C++ compiles logging out entirely unless ENABLE_NPU_LOGGING is defined
//! (log.hpp:55-86); the runtime default is UMD_LOGLEVEL = QUIET, so nothing
//! prints in a default build. Here the same default holds: the level starts
//! at QUIET and every level above it (ERROR included) is gated off until
//! set_log_level is called.
//!
//! Formatting is printf-style in C++; the Rust `log!` macro writes to stderr
//! with the same [mask]/[tid][file:line] framing using pre-formatted args.

#![allow(dead_code)]

use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

/// log.hpp:17 enum LogLevel { QUIET = 0, ERROR, WARNING, INFO }
pub const QUIET: i32 = 0;
pub const ERROR: i32 = 1;
pub const WARNING: i32 = 2;
pub const INFO: i32 = 3;

// log.hpp:19-42 enum LogMask : uint64_t (BIT(nr) = 1 << nr)
pub const LOGM_CMDLIST: u64 = 1 << 0;
pub const LOGM_CMDQUEUE: u64 = 1 << 1;
pub const LOGM_CONTEXT: u64 = 1 << 2;
pub const LOGM_DEVICE: u64 = 1 << 3;
pub const LOGM_DRIVER: u64 = 1 << 4;
pub const LOGM_EVENT: u64 = 1 << 5;
pub const LOGM_FENCE: u64 = 1 << 6;
pub const LOGM_FSYS: u64 = 1 << 7;
pub const LOGM_GRAPH: u64 = 1 << 8;
pub const LOGM_IOCTL: u64 = 1 << 9;
pub const LOGM_MEMORY: u64 = 1 << 10;
pub const LOGM_METRIC: u64 = 1 << 11;
pub const LOGM_MISC: u64 = 1 << 12;
pub const LOGM_UTEST: u64 = 1 << 13;
pub const LOGM_VPU_CMD: u64 = 1 << 14;
pub const LOGM_VPU_CTX: u64 = 1 << 15;
pub const LOGM_VPU_JOB: u64 = 1 << 16;
pub const LOGM_CACHE: u64 = 1 << 17;
pub const LOGM_API: u64 = 1 << 18;
pub const LOGM_API_DDI: u64 = 1 << 19;
pub const LOGM_API_EXT: u64 = 1 << 20;

/// log.hpp:45-47 — UMD_LOGLEVEL defaults to QUIET.
const UMD_LOGLEVEL: i32 = QUIET;
/// log.hpp:49-53 — UMD_LOGMASK default (all masks except METRIC, UTEST,
/// FSYS, API_DDI).
const UMD_LOGMASK: u64 = LOGM_CMDLIST
    | LOGM_CMDQUEUE
    | LOGM_CONTEXT
    | LOGM_DEVICE
    | LOGM_DRIVER
    | LOGM_EVENT
    | LOGM_FENCE
    | LOGM_GRAPH
    | LOGM_IOCTL
    | LOGM_MEMORY
    | LOGM_MISC
    | LOGM_VPU_CMD
    | LOGM_VPU_CTX
    | LOGM_VPU_JOB
    | LOGM_CACHE
    | LOGM_API
    | LOGM_API_EXT;

// log.cpp:15-16 module-static state.
static LOG_LEVEL: AtomicI32 = AtomicI32::new(UMD_LOGLEVEL);
static LOG_MASK: AtomicU64 = AtomicU64::new(UMD_LOGMASK);

/// log.cpp:18-20 getLogLevel
pub fn get_log_level() -> i32 {
    LOG_LEVEL.load(Ordering::Relaxed)
}

/// log.cpp:22-29 getLogLevelStr (CASE_RETURN_STR for ERROR/WARNING, else "?")
pub fn get_log_level_str(level: i32) -> &'static str {
    match level {
        ERROR => "ERROR",
        WARNING => "WARNING",
        _ => "?",
    }
}

/// log.cpp:31-37 setLogLevel(LogLevel)
pub fn set_log_level(level: i32) {
    if level <= INFO && level >= QUIET {
        LOG_LEVEL.store(level, Ordering::Relaxed);
        return;
    }
    crate::log_w!(
        "Invalid log level({}) keeping current level({})",
        level,
        get_log_level()
    );
}

/// log.cpp:39-51 setLogLevel(std::string_view)
pub fn set_log_level_str(s: &str) {
    if s == "QUIET" || s == "quiet" {
        set_log_level(QUIET);
    } else if s == "ERROR" || s == "error" {
        set_log_level(ERROR);
    } else if s == "WARNING" || s == "warning" {
        set_log_level(WARNING);
    } else if s == "INFO" || s == "info" {
        set_log_level(INFO);
    } else {
        set_log_level(UMD_LOGLEVEL);
    }
}

/// log.cpp:53-55 getLogMask
pub fn get_log_mask() -> u64 {
    LOG_MASK.load(Ordering::Relaxed)
}

/// log.cpp:57-82 getLogMaskStr
pub fn get_log_mask_str(mask: u64) -> &'static str {
    match mask {
        LOGM_CMDLIST => "CMDLIST",
        LOGM_CMDQUEUE => "CMDQUEUE",
        LOGM_CONTEXT => "CONTEXT",
        LOGM_DEVICE => "DEVICE",
        LOGM_DRIVER => "DRIVER",
        LOGM_EVENT => "EVENT",
        LOGM_FENCE => "FENCE",
        LOGM_FSYS => "FSYS",
        LOGM_GRAPH => "GRAPH",
        LOGM_IOCTL => "IOCTL",
        LOGM_MEMORY => "MEMORY",
        LOGM_METRIC => "METRIC",
        LOGM_MISC => "MISC",
        LOGM_UTEST => "UTEST",
        LOGM_VPU_CMD => "VPU_CMD",
        LOGM_VPU_CTX => "VPU_CTX",
        LOGM_VPU_JOB => "VPU_JOB",
        LOGM_CACHE => "CACHE",
        LOGM_API => "API",
        LOGM_API_DDI => "API_DDI",
        _ => "?",
    }
}

/// log.cpp:84-96 setLogMask — parses a C-style numeric string (base 0:
/// 0x hex, 0 octal, else decimal); non-numeric keeps the current mask.
pub fn set_log_mask(s: &str) {
    if !s.is_empty() {
        // strtoul(str, &end, 0): accepts leading whitespace + sign; we mirror
        // the numeric-prefix subset the driver actually uses.
        let parsed = parse_c_uint(s);
        if let Some(tmp_mask) = parsed {
            LOG_MASK.store(tmp_mask, Ordering::Relaxed);
            return;
        }
        crate::log_w!("Invalid log mask keeping current (0x{:x})", get_log_mask());
    }
}

/// strtoul(s, &end, 0) semantics returning Some only when the WHOLE string
/// was consumed (the C++ checks `*end == '\0'`).
fn parse_c_uint(s: &str) -> Option<u64> {
    let t = s.trim_start();
    let (neg, t) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let (radix, digits) = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        (16, h)
    } else if t.len() > 1 && t.starts_with('0') {
        (8, &t[1..])
    } else {
        (10, t)
    };
    if digits.is_empty() {
        return None;
    }
    let mut val: u64 = 0;
    for c in digits.chars() {
        let d = c.to_digit(radix)?;
        val = val.checked_mul(radix as u64)?.checked_add(d as u64)?;
    }
    if neg {
        // strtoul wraps negatives to unsigned; mask consumers only test bits.
        val = val.wrapping_neg();
    }
    Some(val)
}

fn file_name(path: &str) -> &str {
    // log.hpp:56 __FNAME__
    match path.rfind('/') {
        Some(pos) => &path[pos + 1..],
        None => path,
    }
}

/// log.hpp:57-81 _LOG macro body. `level` is ERROR/WARNING/INFO; `mask` is
/// the LogMask bit (only consulted for INFO, i.e. level > WARNING).
pub fn emit(level: i32, mask: u64, file: &str, line: u32, msg: &str) {
    if level > get_log_level() {
        return;
    }
    if level > WARNING && (mask & get_log_mask()) == 0 {
        return;
    }
    let tid = unsafe { libc::gettid() };
    if level > WARNING {
        eprintln!(
            "NPU_LOG: [{}][tid:{}][{}:{}] {}",
            get_log_mask_str(mask),
            tid,
            file_name(file),
            line,
            msg
        );
    } else {
        eprintln!(
            "NPU_LOG: *{}* [tid:{}][{}:{}] {}",
            get_log_level_str(level),
            tid,
            file_name(file),
            line,
            msg
        );
    }
}

/// log.hpp:88 LOG_E -> _LOG(ERROR, DRIVER, ...)
#[macro_export]
macro_rules! log_e {
    ($fmt:literal $(, $arg:expr)* $(,)?) => {
        $crate::vpu::log::emit($crate::vpu::log::ERROR, $crate::vpu::log::LOGM_DRIVER, file!(), line!(), &format!($fmt $(, $arg)*))
    };
}

/// log.hpp:89 LOG_W -> _LOG(WARNING, DRIVER, ...)
#[macro_export]
macro_rules! log_w {
    ($fmt:literal $(, $arg:expr)* $(,)?) => {
        $crate::vpu::log::emit($crate::vpu::log::WARNING, $crate::vpu::log::LOGM_DRIVER, file!(), line!(), &format!($fmt $(, $arg)*))
    };
}

/// log.hpp:90 LOG(MASK, ...) -> _LOG(INFO, MASK, ...)
#[macro_export]
macro_rules! log_m {
    ($mask:expr, $fmt:literal $(, $arg:expr)* $(,)?) => {
        $crate::vpu::log::emit($crate::vpu::log::INFO, $mask, file!(), line!(), &format!($fmt $(, $arg)*))
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    // log.hpp:21-41 mask bit values.
    #[test]
    fn log_mask_bit_values() {
        assert_eq!(LOGM_CMDLIST, 0x1);
        assert_eq!(LOGM_CMDQUEUE, 0x2);
        assert_eq!(LOGM_CONTEXT, 0x4);
        assert_eq!(LOGM_DEVICE, 0x8);
        assert_eq!(LOGM_DRIVER, 0x10);
        assert_eq!(LOGM_EVENT, 0x20);
        assert_eq!(LOGM_FENCE, 0x40);
        assert_eq!(LOGM_FSYS, 0x80);
        assert_eq!(LOGM_GRAPH, 0x100);
        assert_eq!(LOGM_IOCTL, 0x200);
        assert_eq!(LOGM_MEMORY, 0x400);
        assert_eq!(LOGM_METRIC, 0x800);
        assert_eq!(LOGM_MISC, 0x1000);
        assert_eq!(LOGM_UTEST, 0x2000);
        assert_eq!(LOGM_VPU_CMD, 0x4000);
        assert_eq!(LOGM_VPU_CTX, 0x8000);
        assert_eq!(LOGM_VPU_JOB, 0x10000);
        assert_eq!(LOGM_CACHE, 0x20000);
        assert_eq!(LOGM_API, 0x40000);
        assert_eq!(LOGM_API_DDI, 0x80000);
        assert_eq!(LOGM_API_EXT, 0x100000);
    }

    // log.cpp:39-51 string level names.
    #[test]
    fn log_level_str_dispatch() {
        set_log_level_str("info");
        assert_eq!(get_log_level(), INFO);
        set_log_level_str("QUIET");
        assert_eq!(get_log_level(), QUIET);
        set_log_level_str("bogus"); // falls back to UMD_LOGLEVEL (QUIET)
        assert_eq!(get_log_level(), QUIET);
    }

    // log.cpp:84-96 mask parsing.
    #[test]
    fn log_mask_parse() {
        set_log_mask("0x123");
        assert_eq!(get_log_mask(), 0x123);
        set_log_mask("bogus"); // keeps current
        assert_eq!(get_log_mask(), 0x123);
        set_log_mask("");
        assert_eq!(get_log_mask(), 0x123);
    }

    // log.cpp:22-29 level str.
    #[test]
    fn log_level_str() {
        assert_eq!(get_log_level_str(ERROR), "ERROR");
        assert_eq!(get_log_level_str(WARNING), "WARNING");
        assert_eq!(get_log_level_str(QUIET), "?");
    }
}
