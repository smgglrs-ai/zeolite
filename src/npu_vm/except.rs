//! except.hpp + except.cpp — NPU_VM_THROW / throwRuntimeError
//! (except.hpp:57-92, except.cpp:14-21).
//!
//! C++ throws std::runtime_error (message prefixed with file:line only in
//! VPUX_DEVELOPER_BUILD). Rust equivalent: `VmError` carried in Result at
//! the throw sites (parsePrecision / parseShape / getBitWidth /
//! isTypeSigned throw in the C++).

use std::fmt;

/// except.cpp:14-21 — the std::runtime_error payload. The file:line prefix
/// is compiled out in non-developer builds (VPUX_DEVELOPER_BUILD undef);
/// this translation targets the non-developer build, matching the shipped
/// library.
#[derive(Debug, Clone)]
pub struct VmError(pub String);

impl fmt::Display for VmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for VmError {}

/// NPU_VM_THROW(msg) (except.hpp:57-59) at non-developer builds.
pub fn vm_error(msg: impl Into<String>) -> VmError {
    VmError(msg.into())
}

#[macro_export]
macro_rules! npu_vm_throw {
    ($($arg:tt)*) => {
        return Err($crate::npu_vm::except::vm_error(format!($($arg)*)))
    };
}

#[macro_export]
macro_rules! npu_vm_throw_unless {
    ($cond:expr, $($arg:tt)*) => {
        if !($cond) {
            return Err($crate::npu_vm::except::vm_error(format!($($arg)*)));
        }
    };
}

#[macro_export]
macro_rules! npu_vm_throw_when {
    ($cond:expr, $($arg:tt)*) => {
        if $cond {
            return Err($crate::npu_vm::except::vm_error(format!($($arg)*)));
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(x: i32) -> Result<i32, VmError> {
        npu_vm_throw_unless!(x >= 0, "negative: {}", x);
        Ok(x)
    }

    #[test]
    fn throw_unless() {
        assert_eq!(f(3).unwrap(), 3);
        assert_eq!(f(-1).unwrap_err().to_string(), "negative: -1");
    }
}
