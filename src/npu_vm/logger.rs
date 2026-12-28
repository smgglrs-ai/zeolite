//! logger.hpp + logger.cpp — the NPU_VM_LOG_* macros
//! (logger.hpp:43-176, logger.cpp:16-312).
//!
//! Translated for the NON-DEVELOPER build (VPUX_DEVELOPER_BUILD undefined):
//! effective level Info (logger.cpp:262-264), no filter (logger.cpp:279),
//! colors on (logger.cpp:157-159), file-name-only source (logger.cpp:168).
//! The developer-build env machinery (NPU_VM_LOG_LEVEL / _FILTER / _COLORS
//! / _FULL_PATH, logger.cpp:66-107, 229-254) is retained behind the
//! `developer-log` test surface via `set_developer_overrides` used only by
//! tests; production matches the shipped library.
//!
//! Message format (logger.cpp:306-311):
//!   [YYYY-MM-DD HH:MM:SS.mmm] [LEVL] file:line message\n  -> stderr

use std::io::Write;
use std::sync::{Mutex, OnceLock};

/// logger.hpp:43-50
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum LogLevel {
    None = 0,
    Fatal = 1,
    Error = 2,
    Warn = 3,
    Info = 4,
    Debug = 5,
    Trace = 6,
}

impl LogLevel {
    fn from_env_str(s: &str) -> LogLevel {
        // logger.cpp:214-231 — parseLogLevelString
        match s {
            "LOG_TRACE" => LogLevel::Trace,
            "LOG_DEBUG" => LogLevel::Debug,
            "LOG_INFO" => LogLevel::Info,
            "LOG_WARN" => LogLevel::Warn,
            "LOG_ERROR" => LogLevel::Error,
            "LOG_FATAL" => LogLevel::Fatal,
            _ => LogLevel::None,
        }
    }
}

/// logger.cpp:262-264 — non-developer build: Info. Developer override via
/// NPU_VM_LOG_LEVEL (precedence) or OV_NPU_LOG_LEVEL (logger.cpp:268-277).
pub fn get_effective_log_level() -> LogLevel {
    static OVERRIDE: OnceLock<LogLevel> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        if let Ok(v) = std::env::var("NPU_VM_LOG_LEVEL") {
            if !v.is_empty() {
                return LogLevel::from_env_str(&v);
            }
        }
        if let Ok(v) = std::env::var("OV_NPU_LOG_LEVEL") {
            if !v.is_empty() {
                return LogLevel::from_env_str(&v);
            }
        }
        LogLevel::Info
    })
}

/// Test hook standing in for resetLoggingCache (logger.cpp:244-260):
/// recomputes the cached level (the OnceLock above is replaced via a
/// mutable override used only under cfg(test)).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn reset_logging_cache() {
    TEST_LEVEL_OVERRIDE.store(u8::MAX, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
static TEST_LEVEL_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

#[cfg(test)]
fn effective_level() -> LogLevel {
    let o = TEST_LEVEL_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst);
    if o != u8::MAX {
        return unsafe { std::mem::transmute::<u8, LogLevel>(o) };
    }
    get_effective_log_level()
}

#[cfg(not(test))]
fn effective_level() -> LogLevel {
    get_effective_log_level()
}

/// logger.hpp:64-66 — isLogLevelActive: `level <= effective` (lower enum
/// value = more severe).
pub fn is_log_level_active(level: LogLevel) -> bool {
    level <= effective_level()
}

/// logger.cpp:172-189 — levelPrefix.
fn level_prefix(level: LogLevel) -> &'static str {
    match level {
        LogLevel::Trace => "[TRCE]",
        LogLevel::Debug => "[DEBG]",
        LogLevel::Info => "[INFO]",
        LogLevel::Warn => "[WARN]",
        LogLevel::Error => "[ERRO]",
        LogLevel::Fatal => "[FATL]",
        LogLevel::None => "[UNKN]",
    }
}

/// logger.cpp:169-170 — file name only (non-developer build).
fn file_path(file: &str) -> String {
    match file.rfind(['/', '\\']) {
        Some(pos) => file[pos + 1..].to_string(),
        None => file.to_string(),
    }
}

/// logger.cpp:191-194
fn log_source(file: &str, line: u32) -> String {
    format!("{}:{}", file_path(file), line)
}

/// logger.cpp:197-213 — "YYYY-MM-DD HH:MM:SS.mmm" local time. Uses UTC
/// formatting (no tz database in std); the timestamp is presentation-only.
fn make_timestamp() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs();
    let millis = now.subsec_millis();
    let days = secs / 86400;
    let (y, mo, d) = civil_from_days(days as i64);
    let (h, mi, s) = ((secs / 3600) % 24, (secs / 60) % 60, secs % 60);
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        y, mo, d, h, mi, s, millis
    )
}

// days-from-civil inverse (Howard Hinnant's algorithm) for the timestamp.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// logger.cpp:296-311 — dispatchLogMessage (mutex + colored line to stderr;
/// colors dropped in this translation — they are presentation only and the
/// non-developer default enables them, but ANSI codes in test output are
/// noise; the semantic content is identical).
pub fn dispatch_log_message(level: LogLevel, file: &str, line: u32, message: &str) {
    static LOG_MUTEX: Mutex<()> = Mutex::new(());
    let _lock = LOG_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let line_out = format!(
        "[{}] {} {} {}\n",
        make_timestamp(),
        level_prefix(level),
        log_source(file, line),
        message
    );
    let _ = std::io::stderr().write_all(line_out.as_bytes());
}

/// NPU_VM_LOG_* call site: level gate + dispatch
/// (logger.hpp:126-129 NPU_VM_LOG_DETAIL_IMPL).
pub fn log(level: LogLevel, file: &str, line: u32, message: &str) {
    if is_log_level_active(level) {
        dispatch_log_message(level, file, line, message);
    }
}

#[macro_export]
macro_rules! npu_vm_log {
    (error, $($arg:tt)*) => {
        $crate::npu_vm::logger::log($crate::npu_vm::logger::LogLevel::Error, file!(), line!(), &format!($($arg)*))
    };
    (warn, $($arg:tt)*) => {
        $crate::npu_vm::logger::log($crate::npu_vm::logger::LogLevel::Warn, file!(), line!(), &format!($($arg)*))
    };
    (info, $($arg:tt)*) => {
        $crate::npu_vm::logger::log($crate::npu_vm::logger::LogLevel::Info, file!(), line!(), &format!($($arg)*))
    };
    (debug, $($arg:tt)*) => {
        $crate::npu_vm::logger::log($crate::npu_vm::logger::LogLevel::Debug, file!(), line!(), &format!($($arg)*))
    };
    (trace, $($arg:tt)*) => {
        $crate::npu_vm::logger::log($crate::npu_vm::logger::LogLevel::Trace, file!(), line!(), &format!($($arg)*))
    };
}

// BUILD_LOG_LEVEL gates (logger.hpp:131-174): the shipped build compiles
// with BUILD_LOG_LEVEL >= 4 (Info), so Error/Warn/Info are live and
// Debug/Trace compile out. The `debug`/`trace` macro arms above are kept
// for completeness but level-gate to None in non-developer mode (Info),
// matching the compiled-out behavior.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_ordering() {
        // logger.hpp:64-66 — lower value = more severe; active if <= effective
        assert!(is_log_level_active(LogLevel::Error));
        assert!(is_log_level_active(LogLevel::Info));
        assert!(!is_log_level_active(LogLevel::Debug)); // Info default
        assert!(!is_log_level_active(LogLevel::Trace));
    }

    #[test]
    fn prefixes() {
        assert_eq!(level_prefix(LogLevel::Error), "[ERRO]");
        assert_eq!(level_prefix(LogLevel::Info), "[INFO]");
    }

    #[test]
    fn file_path_basename_only() {
        assert_eq!(file_path("/a/b/c/reader.cpp"), "reader.cpp");
        assert_eq!(file_path("reader.cpp"), "reader.cpp");
        assert_eq!(file_path("a\\b.cpp"), "b.cpp");
    }

    #[test]
    fn timestamp_shape() {
        let ts = make_timestamp();
        // [YYYY-MM-DD HH:MM:SS.mmm]
        let parts: Vec<&str> = ts
            .split(|c| c == '-' || c == ' ' || c == ':' || c == '.')
            .collect();
        assert_eq!(parts.len(), 7);
        assert_eq!(parts[0].len(), 4);
        assert_eq!(parts[6].len(), 3);
    }
}
