//! logger/logger.{hpp,cpp} + logger/common_logger.cpp
//! (logger.hpp:42-176, logger.cpp:16-224, common_logger.cpp:11-33).
//!
//! Level-gated pretty logger. The C++ prints via llvm::raw_ostream with
//! optional colors; this translation writes the same level-gated lines to
//! stderr (colors dropped — presentation only). The default level gate
//! (logger.hpp:97-125 + the SHOULD_LOG macro family) compiles out
//! Debug/Trace unless VPUX_DEVELOPER_BUILD; the non-developer build is
//! translated.

use std::io::Write;
use std::sync::Mutex;

/// common_logger.hpp:19-25 — LogLevel (same ordering as the npu_vm logger).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum LogLevel {
    None = 0,
    Fatal = 1,
    Error = 2,
    Warning = 3,
    Info = 4,
    Debug = 5,
    Trace = 6,
}

impl LogLevel {
    /// logger.cpp — the level prefix
    fn prefix(&self) -> &'static str {
        match self {
            LogLevel::Fatal => "F",
            LogLevel::Error => "E",
            LogLevel::Warning => "W",
            LogLevel::Info => "I",
            LogLevel::Debug => "D",
            LogLevel::Trace => "T",
            LogLevel::None => "",
        }
    }
}

/// logger.hpp:42-176 — Logger.
#[derive(Debug, Clone)]
pub struct Logger {
    name: String,
    level: LogLevel,
    nest_level: usize,
}

impl Logger {
    /// logger.cpp — the process-wide logger (level from OV_NPU_LOG_LEVEL
    /// in developer builds, Info otherwise).
    pub fn global() -> Logger {
        static GLOBAL: Mutex<Logger> = Mutex::new(Logger {
            name: String::new(),
            level: LogLevel::Info,
            nest_level: 0,
        });
        let mut g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(v) = std::env::var("OV_NPU_LOG_LEVEL") {
            g.level = parse_log_level(&v);
        }
        g.clone()
    }

    pub fn new(name: &str, level: LogLevel) -> Logger {
        Logger {
            name: name.to_string(),
            level,
            nest_level: 0,
        }
    }

    /// logger.hpp:50 — nest(inc)
    pub fn nest(&self, inc: usize) -> Logger {
        Logger {
            name: self.name.clone(),
            level: self.level,
            nest_level: self.nest_level + inc,
        }
    }

    /// logger.hpp:51 — nest(name, inc)
    pub fn nest_named(&self, name: &str, inc: usize) -> Logger {
        Logger {
            name: name.to_string(),
            level: self.level,
            nest_level: self.nest_level + inc,
        }
    }

    /// logger.hpp:52 — unnest
    pub fn unnest(&self, inc: usize) -> Logger {
        Logger {
            name: self.name.clone(),
            level: self.level,
            nest_level: self.nest_level.saturating_sub(inc),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_string();
    }

    /// logger.hpp:76-78 — setLevel
    pub fn set_level(&mut self, level: LogLevel) -> &mut Self {
        self.level = level;
        self
    }

    pub fn level(&self) -> LogLevel {
        self.level
    }

    /// logger.hpp:81 — isActive: a message at msgLevel prints when the
    /// logger level is at or above it.
    pub fn is_active(&self, msg_level: LogLevel) -> bool {
        self.level >= msg_level
    }

    fn log(&self, level: LogLevel, message: &str) {
        if !self.is_active(level) {
            return;
        }
        static LOG_MUTEX: Mutex<()> = Mutex::new(());
        let _lock = LOG_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let indent = "  ".repeat(self.nest_level);
        let name_part = if self.name.is_empty() {
            String::new()
        } else {
            format!(" {}", self.name)
        };
        let _ = std::io::stderr().write_fmt(format_args!(
            "[{0}]{1} {2}{3}\n",
            level.prefix(),
            name_part,
            indent,
            message
        ));
    }

    /// logger.hpp:97-101 — error (live unless BUILD_LOG_LEVEL < 2)
    pub fn error(&self, message: &str) {
        self.log(LogLevel::Error, message)
    }
    /// logger.hpp:104-108
    pub fn warning(&self, message: &str) {
        self.log(LogLevel::Warning, message)
    }
    /// logger.hpp:111-115
    pub fn info(&self, message: &str) {
        self.log(LogLevel::Info, message)
    }
    /// logger.hpp:118-122 — compiled out in non-developer builds
    /// (VPUX_DEVELOPER_BUILD); level-gated None here mirrors that.
    pub fn debug(&self, message: &str) {
        self.log(LogLevel::Debug, message)
    }
    /// logger.hpp:125-129
    pub fn trace(&self, message: &str) {
        self.log(LogLevel::Trace, message)
    }
}

/// logger.cpp — OV_NPU_LOG_LEVEL string parsing.
fn parse_log_level(s: &str) -> LogLevel {
    match s {
        "LOG_FATAL" => LogLevel::Fatal,
        "LOG_ERROR" => LogLevel::Error,
        "LOG_WARNING" => LogLevel::Warning,
        "LOG_INFO" => LogLevel::Info,
        "LOG_DEBUG" => LogLevel::Debug,
        "LOG_TRACE" => LogLevel::Trace,
        _ => LogLevel::None,
    }
}

/// logger.hpp:33-35 — LogCb: the logging-callback shape used across the
/// compiler (emptyLogCb / globalLogCb).
pub type LogCb<'a> = &'a mut dyn FnMut(&str);

/// logger.cpp — emptyLogCb
pub fn empty_log_cb(_msg: &str) {}

/// logger.cpp — globalLogCb
pub fn global_log_cb(msg: &str) {
    Logger::global().info(msg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_gating() {
        let logger = Logger::new("test", LogLevel::Info);
        assert!(logger.is_active(LogLevel::Error));
        assert!(logger.is_active(LogLevel::Info));
        assert!(!logger.is_active(LogLevel::Debug));
        assert!(!logger.is_active(LogLevel::Trace));
        let debug = Logger::new("test", LogLevel::Debug);
        assert!(debug.is_active(LogLevel::Debug));
    }

    #[test]
    fn nesting() {
        let base = Logger::new("n", LogLevel::Info);
        let nested = base.nest(2);
        assert_eq!(nested.nest(1).nest_level, 3);
        assert_eq!(nested.unnest(5).nest_level, 0); // saturating
        assert_eq!(base.nest_named("child", 1).name(), "child");
    }

    #[test]
    fn log_level_parse() {
        assert_eq!(parse_log_level("LOG_TRACE"), LogLevel::Trace);
        assert_eq!(parse_log_level("nonsense"), LogLevel::None);
    }
}
