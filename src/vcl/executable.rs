//! vcl_executable.{hpp,cpp} — VPUXExecutableL0
//! (vcl_executable.hpp:24-76, vcl_executable.cpp:18-80).

use crate::vcl::logger::VclLogger;
use crate::vcl::types::*;
use std::sync::Arc;

/// vcl_executable.hpp:31-73 — holds the compiled blob (or just a
/// compatibility string for the WS one-shot dummy handles).
pub struct VpuExecutableL0 {
    /// The compiled network blob; None for the compatibility-string-only
    /// handle (vcl_executable.hpp:70-71).
    pub(crate) blob: Option<Vec<u8>>,
    compatibility_string: String,
    pub(crate) logger: Arc<VclLogger>,
}

impl VpuExecutableL0 {
    /// vcl_executable.cpp:21-24 — the compile-result ctor.
    pub fn with_network(
        blob: Vec<u8>,
        compatibility_string: String,
        logger: Arc<VclLogger>,
    ) -> Self {
        VpuExecutableL0 {
            blob: Some(blob),
            compatibility_string,
            logger,
        }
    }

    /// vcl_executable.cpp:26-28 — the compatibility-string-only ctor
    /// (used by the WS one-shot paths, vcl_bridge.cpp:104-108).
    pub fn with_compatibility_string(compatibility_string: String, logger: Arc<VclLogger>) -> Self {
        VpuExecutableL0 {
            blob: None,
            compatibility_string,
            logger,
        }
    }

    /// vcl_executable.cpp:30-40 — serializeNetwork (timing only in C++).
    pub fn serialize_network(&self) -> vcl_result_t {
        VCL_RESULT_SUCCESS
    }

    /// vcl_executable.cpp:42-56 — getNetworkSize.
    pub fn get_network_size(&self, blob_size: &mut u64) -> vcl_result_t {
        match &self.blob {
            None => return VCL_RESULT_ERROR_INVALID_NULL_HANDLE, // vcl_executable.cpp:48-50
            Some(blob) => {
                *blob_size = blob.len() as u64;
                if *blob_size == 0 {
                    self.logger
                        .output_error("No blob created! The compiled network is empty!");
                    return VCL_RESULT_ERROR_UNKNOWN; // vcl_executable.cpp:53-55
                }
            }
        }
        VCL_RESULT_SUCCESS
    }

    /// vcl_executable.cpp:58-78 — exportNetwork: exact-size copy.
    pub fn export_network(&self, blob_out: &mut [u8]) -> vcl_result_t {
        let Some(blob) = &self.blob else {
            return VCL_RESULT_ERROR_INVALID_NULL_HANDLE; // vcl_executable.cpp:61-63
        };
        if blob_out.len() != blob.len() {
            self.logger
                .output_error("Invalid argument to export network");
            return VCL_RESULT_ERROR_INVALID_ARGUMENT; // vcl_executable.cpp:65-68
        }
        blob_out.copy_from_slice(blob);
        VCL_RESULT_SUCCESS
    }

    /// vcl_executable.hpp:64-70 — getCompatibilityString.
    pub fn get_compatibility_string(&self) -> &str {
        &self.compatibility_string
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux_utils::logger::LogLevel;

    fn logger() -> Arc<VclLogger> {
        Arc::new(VclLogger::new("NPU_VCL", LogLevel::Error, true))
    }

    #[test]
    fn blob_roundtrip() {
        let exe = VpuExecutableL0::with_network(vec![1, 2, 3, 4], "compat".into(), logger());
        assert_eq!(exe.serialize_network(), VCL_RESULT_SUCCESS);
        let mut size = 0;
        assert_eq!(exe.get_network_size(&mut size), VCL_RESULT_SUCCESS);
        assert_eq!(size, 4);
        let mut out = vec![0u8; 4];
        assert_eq!(exe.export_network(&mut out), VCL_RESULT_SUCCESS);
        assert_eq!(out, vec![1, 2, 3, 4]);
        // wrong size rejected (vcl_executable.cpp:65-68)
        assert_eq!(
            exe.export_network(&mut vec![0u8; 3]),
            VCL_RESULT_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(exe.get_compatibility_string(), "compat");
    }

    #[test]
    fn compat_only_handle() {
        let exe = VpuExecutableL0::with_compatibility_string("c".into(), logger());
        let mut size = 0;
        // no network -> NULL_HANDLE (vcl_executable.cpp:48-50)
        assert_eq!(
            exe.get_network_size(&mut size),
            VCL_RESULT_ERROR_INVALID_NULL_HANDLE
        );
        assert_eq!(
            exe.export_network(&mut vec![0u8; 1]),
            VCL_RESULT_ERROR_INVALID_NULL_HANDLE
        );
        assert_eq!(exe.get_compatibility_string(), "c");
    }

    #[test]
    fn empty_blob_is_unknown_error() {
        let exe = VpuExecutableL0::with_network(vec![], String::new(), logger());
        let mut size = 0;
        assert_eq!(exe.get_network_size(&mut size), VCL_RESULT_ERROR_UNKNOWN);
    }
}
