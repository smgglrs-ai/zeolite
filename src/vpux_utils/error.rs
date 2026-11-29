//! core/error.{hpp,cpp} — the vpux::Exception + VPUX_THROW macros
//! (error.hpp:21-56, error.cpp:24-44).
//!
//! Rust rendering: `VpuxException` (std::runtime_error subclass ->
//! thiserror-style struct); the VPUX_THROW_WHEN/UNLESS macros become
//! Result-returning helpers. The NDEBUG-build message embeds
//! "<file>:<line> <message>" (error.cpp:38-41); the release build message
//! is the bare message — translated as the release shape.

use std::fmt;

/// error.hpp:24-27 — class Exception : public std::runtime_error.
#[derive(Debug, Clone)]
pub struct VpuxException {
    pub message: String,
}

impl fmt::Display for VpuxException {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for VpuxException {}

impl VpuxException {
    /// error.cpp:24-44 — throwFormat (release shape: bare message).
    pub fn new(message: impl Into<String>) -> Self {
        VpuxException {
            message: message.into(),
        }
    }
}

/// VPUX_THROW (error.hpp:48)
#[macro_export]
macro_rules! vpux_throw {
    ($($arg:tt)*) => {
        return Err($crate::vpux_utils::error::VpuxException::new(format!($($arg)*)))
    };
}

/// VPUX_THROW_UNLESS (error.hpp:52)
#[macro_export]
macro_rules! vpux_throw_unless {
    ($cond:expr, $($arg:tt)*) => {
        if !($cond) {
            return Err($crate::vpux_utils::error::VpuxException::new(format!($($arg)*)));
        }
    };
}

/// VPUX_THROW_WHEN (error.hpp:50)
#[macro_export]
macro_rules! vpux_throw_when {
    ($cond:expr, $($arg:tt)*) => {
        if $cond {
            return Err($crate::vpux_utils::error::VpuxException::new(format!($($arg)*)));
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(x: i64) -> Result<i64, VpuxException> {
        vpux_throw_unless!(x >= 0, "negative {0}", x);
        Ok(x)
    }

    #[test]
    fn throw_unless_message() {
        assert_eq!(f(2).unwrap(), 2);
        assert_eq!(f(-2).unwrap_err().to_string(), "negative -2");
    }
}
