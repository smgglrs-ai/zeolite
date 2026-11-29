//! vcl_profiling.{hpp,cpp} — VPUXProfilingL0 (vcl_profiling.cpp:12-76).
//!
//! The layer/task decoders live in the compiler frontend (deferred);
//! the RAW passthrough (vcl_profiling.cpp:57-66) is fully translatable
//! and is the path the L0 ext consumes when it forwards raw buffers.

use crate::vcl::logger::VclLogger;
use crate::vcl::types::*;
use std::sync::Arc;

pub struct VpuProfilingL0 {
    logger: Arc<VclLogger>,
    /// vcl_profiling.hpp — the caller keeps prof_data alive until destroy
    /// (the RAW request returns a pointer into it).
    blob_data: Vec<u8>,
    prof_data: *const u8,
    prof_size: u64,
}

unsafe impl Send for VpuProfilingL0 {}
unsafe impl Sync for VpuProfilingL0 {}

impl VpuProfilingL0 {
    /// vcl_profiling.hpp — the ctor copies the blob, keeps the raw
    /// profiling pointer.
    pub fn new(
        profiling_input: &vcl_profiling_input_t,
        logger: Arc<VclLogger>,
    ) -> Result<Self, String> {
        if profiling_input.blob_data.is_null() {
            return Err("blobData is null".into());
        }
        if profiling_input.prof_data.is_null() {
            return Err("profData is null".into());
        }
        let blob = unsafe {
            std::slice::from_raw_parts(
                profiling_input.blob_data,
                profiling_input.blob_size as usize,
            )
            .to_vec()
        };
        Ok(VpuProfilingL0 {
            logger,
            blob_data: blob,
            prof_data: profiling_input.prof_data,
            prof_size: profiling_input.prof_size,
        })
    }

    pub fn logger(&self) -> &Arc<VclLogger> {
        &self.logger
    }

    /// vcl_profiling.cpp:57-66 — getRawInfo: pointer into the caller's
    /// buffer, no copy.
    pub fn get_raw_info(&self, prof_output: &mut vcl_profiling_output_t) -> vcl_result_t {
        prof_output.data = self.prof_data;
        prof_output.size = self.prof_size;
        VCL_RESULT_SUCCESS
    }

    /// vcl_profiling.cpp:39-55 — getLayerInfo: needs the frontend's
    /// getLayerInfo; documented deferral.
    pub fn get_layer_info(&self, _prof_output: &mut vcl_profiling_output_t) -> vcl_result_t {
        self.logger.output_error(
            "zeolite-vcl: layer-level profiling decode requires the vpux_compiler frontend (later wave)",
        );
        VCL_RESULT_ERROR_UNSUPPORTED_FEATURE
    }

    /// vcl_profiling.cpp:15-37 — getTaskInfo: same deferral.
    pub fn get_task_info(&self, _prof_output: &mut vcl_profiling_output_t) -> vcl_result_t {
        self.logger.output_error(
            "zeolite-vcl: task-level profiling decode requires the vpux_compiler frontend (later wave)",
        );
        VCL_RESULT_ERROR_UNSUPPORTED_FEATURE
    }

    /// vcl_profiling.cpp:68-73 — getProperties.
    pub fn get_properties(&self) -> vcl_profiling_properties_t {
        vcl_profiling_properties_t {
            version: vcl_version_info_t {
                major: VCL_PROFILING_VERSION_MAJOR,
                minor: VCL_PROFILING_VERSION_MINOR,
            },
        }
    }

    /// RAW request keeps the caller's buffer alive — expose the blob copy
    /// for tests.
    pub fn blob(&self) -> &[u8] {
        &self.blob_data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux_utils::logger::LogLevel;

    #[test]
    fn raw_passthrough() {
        let blob = vec![0xABu8; 16];
        let prof = vec![0xCDu8; 8];
        let input = vcl_profiling_input_t {
            blob_data: blob.as_ptr(),
            blob_size: blob.len() as u64,
            prof_data: prof.as_ptr(),
            prof_size: prof.len() as u64,
        };
        let p = VpuProfilingL0::new(
            &input,
            Arc::new(VclLogger::new("NPU_VCL", LogLevel::Error, true)),
        )
        .unwrap();
        assert_eq!(p.blob(), &blob); // the blob is copied (ctor)
        let mut out = vcl_profiling_output_t {
            data: std::ptr::null(),
            size: 0,
        };
        assert_eq!(p.get_raw_info(&mut out), VCL_RESULT_SUCCESS);
        // RAW returns the caller's pointer, not a copy (vcl_profiling.cpp:62-63)
        assert_eq!(out.data, prof.as_ptr());
        assert_eq!(out.size, 8);
    }

    #[test]
    fn properties() {
        let blob = vec![0u8; 2];
        let prof = vec![0u8; 2];
        let input = vcl_profiling_input_t {
            blob_data: blob.as_ptr(),
            blob_size: 2,
            prof_data: prof.as_ptr(),
            prof_size: 2,
        };
        let p = VpuProfilingL0::new(
            &input,
            Arc::new(VclLogger::new("NPU_VCL", LogLevel::Error, true)),
        )
        .unwrap();
        let props = p.get_properties();
        assert_eq!(props.version.major, 2); // VCL_PROFILING_VERSION_MAJOR
        assert_eq!(props.version.minor, 0);
    }

    #[test]
    fn null_inputs_rejected() {
        let input = vcl_profiling_input_t {
            blob_data: std::ptr::null(),
            blob_size: 0,
            prof_data: std::ptr::null(),
            prof_size: 0,
        };
        assert!(VpuProfilingL0::new(
            &input,
            Arc::new(VclLogger::new("NPU_VCL", LogLevel::Error, true))
        )
        .is_err());
    }
}
