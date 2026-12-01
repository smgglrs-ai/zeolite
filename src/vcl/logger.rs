//! vcl_logger.hpp — VCLLogger (vcl_logger.hpp:31-97).

use crate::vcl::types::*;
use std::sync::Mutex;

/// vcl_logger.hpp:36-62 — stores the error log (when saveErrorLog) or
/// emits it to the terminal via the Logger.
pub struct VclLogger {
    pub name: String,
    pub level: crate::vpux_utils::logger::LogLevel,
    save_error_log: bool,
    state: Mutex<String>,
}

impl VclLogger {
    /// vcl_logger.hpp:44-47
    pub fn new(
        name: &str,
        level: crate::vpux_utils::logger::LogLevel,
        save_error_log: bool,
    ) -> Self {
        VclLogger {
            name: name.to_string(),
            level,
            save_error_log,
            state: Mutex::new(String::new()),
        }
    }

    pub fn set_level(&mut self, level: crate::vpux_utils::logger::LogLevel) {
        self.level = level;
    }

    /// vcl_logger.hpp:49-74 — getString: size-only query when log is null,
    /// copy when *size == len+1.
    pub fn get_string(&self, size: *mut usize, log: *mut core::ffi::c_char) -> vcl_result_t {
        if size.is_null() {
            // vcl_logger.hpp:53-55
            return VCL_RESULT_ERROR_INVALID_ARGUMENT;
        }
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let local_log = &*guard;
        if local_log.is_empty() {
            // No error log (vcl_logger.hpp:60-62)
            unsafe { *size = 0 };
        } else if log.is_null() {
            // Return actual size + 1 for '\0' (vcl_logger.hpp:63-65)
            unsafe { *size = local_log.len() + 1 };
        } else if unsafe { *size } == local_log.len() + 1 {
            // Copy when the size matches exactly (vcl_logger.hpp:66-68).
            // The C++ memcpy's len+1 bytes from c_str() — which is
            // NUL-terminated BY CONSTRUCTION; a Rust String is NOT (the
            // byte at [len] is unspecified heap state — the
            // saved_log_roundtrip test caught it reading garbage). Copy
            // the len bytes and write the NUL explicitly.
            unsafe {
                std::ptr::copy_nonoverlapping(local_log.as_ptr(), log as *mut u8, local_log.len());
                std::ptr::write(log.add(local_log.len()) as *mut u8, 0);
            }
        } else {
            // vcl_logger.hpp:69-72
            return VCL_RESULT_ERROR_INVALID_ARGUMENT;
        }
        VCL_RESULT_SUCCESS
    }

    /// vcl_logger.hpp:77-94 — outputError: append "[name] msg\n" when
    /// saving, else print at error level.
    pub fn output_error(&self, log: &str) {
        if self.save_error_log {
            if log.is_empty() {
                return; // vcl_logger.hpp:81-83
            }
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.push_str(&format!("[{}] {}\n", self.name, log));
        } else {
            let logger = crate::vpux_utils::logger::Logger::new(
                &self.name,
                crate::vpux_utils::logger::LogLevel::Error,
            );
            logger.error(log);
        }
    }

    pub fn warning(&self, msg: &str) {
        let logger = crate::vpux_utils::logger::Logger::new(&self.name, self.level);
        logger.warning(msg);
    }

    pub fn info(&self, msg: &str) {
        let logger = crate::vpux_utils::logger::Logger::new(&self.name, self.level);
        logger.info(msg);
    }

    pub fn debug(&self, msg: &str) {
        let logger = crate::vpux_utils::logger::Logger::new(&self.name, self.level);
        logger.debug(msg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_log_roundtrip() {
        let logger = VclLogger::new("NPU_VCL", crate::vpux_utils::logger::LogLevel::Error, true);
        logger.output_error("boom");
        logger.output_error("bam");

        // size query
        let mut size = 0usize;
        let r = logger.get_string(&mut size, std::ptr::null_mut());
        assert_eq!(r, VCL_RESULT_SUCCESS);
        // "[NPU_VCL] boom\n" + "[NPU_VCL] bam\n" = 15 + 14 = 29, +1 NUL
        assert_eq!(size, 30);

        // exact-size copy
        let mut buf = vec![0u8; size];
        let r = logger.get_string(&mut size, buf.as_mut_ptr() as *mut _);
        assert_eq!(r, VCL_RESULT_SUCCESS);
        let s = std::ffi::CStr::from_bytes_until_nul(&buf)
            .unwrap()
            .to_str()
            .unwrap();
        assert_eq!(s, "[NPU_VCL] boom\n[NPU_VCL] bam\n");
    }

    #[test]
    fn empty_log_and_size_mismatch() {
        let logger = VclLogger::new("NPU_VCL", crate::vpux_utils::logger::LogLevel::Error, true);
        let mut size = 42usize;
        let r = logger.get_string(&mut size, std::ptr::null_mut());
        assert_eq!(r, VCL_RESULT_SUCCESS);
        assert_eq!(size, 0);

        logger.output_error("x");
        let mut wrong = 5usize;
        let mut buf = [0u8; 5];
        let r = logger.get_string(&mut wrong, buf.as_mut_ptr() as *mut _);
        assert_eq!(r, VCL_RESULT_ERROR_INVALID_ARGUMENT); // vcl_logger.hpp:69-72
    }
}
