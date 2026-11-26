//! Ioctl trace formatters, translated 1:1 from
//! vpu_driver/source/os_interface/vpu_driver_ioctl_trace.cpp (330 lines).
//!
//! `driver_ioctl_trace` pretty-prints an ioctl (fd, request, arg-struct
//! contents) for the LOG(IOCTL, ...) lines around VPUDriverApi::doIoctl
//! (vpu_driver_api.cpp:55, 61). `driver_ioctl_request_str` names a request
//! for the TRACE_EVENT slice (vpu_driver_api.cpp:54).
//!
//! Format fidelity notes (the C++ ostringstream stream state is sticky):
//! - `std::hex << std::showbase` prints lowercase hex with a `0x` prefix
//!   even for 0 (`0x0`); Rust's `{:#x}` matches exactly.
//! - Formatters that never touch the stream state print everything in
//!   decimal, including u64 pointer-ish fields (e.g. bo_wait's timeout_ns,
//!   vpu_driver_ioctl_trace.cpp:162-169).
//! - drm_version's name/date/desc are `char *` buffers filled by the
//!   kernel; `oss << (p ? p : "null")` prints the C string or "null"
//!   (vpu_driver_ioctl_trace.cpp:21-25). Before the ioctl runs these
//!   buffers hold whatever the caller initialized them with — the same is
//!   true here (the pointer is read as a C string exactly when non-null).

#![allow(dead_code)]

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_uint, c_void};

use crate::uapi::*;

/// vpu_driver_ioctl_trace.cpp:15-27 struct_drm_version_to_str.
fn struct_drm_version_to_str(version: &DrmVersion) -> String {
    fn cstr_or_null(p: *const c_char) -> &'static str {
        if p.is_null() {
            "null"
        } else {
            unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
        }
    }
    format!(
        "(version_major: {}, version_minor: {}, version_patchlevel: {}, name_len: {}, name: {}, \
         date_len: {}, date: {}, desc_len: {}, desc: {})",
        version.version_major,
        version.version_minor,
        version.version_patchlevel,
        version.name_len,
        cstr_or_null(version.name),
        version.date_len,
        cstr_or_null(version.date),
        version.desc_len,
        cstr_or_null(version.desc),
    )
}

/// vpu_driver_ioctl_trace.cpp:29-34 struct_drm_get_cap_to_str (hex,
/// showbase).
fn struct_drm_get_cap_to_str(get_cap: &DrmGetCap) -> String {
    format!(
        "(capability: {:#x}, value: {:#x})",
        get_cap.capability, get_cap.value
    )
}

/// vpu_driver_ioctl_trace.cpp:36-40 struct_drm_gem_close_to_str.
fn struct_drm_gem_close_to_str(gem_close: &DrmGemClose) -> String {
    format!("(handle: {})", gem_close.handle)
}

/// vpu_driver_ioctl_trace.cpp:42-48 struct_drm_prime_handle_to_str.
fn struct_drm_prime_handle_to_str(prime_handle: &DrmPrimeHandle) -> String {
    format!(
        "(handle: {}, flags: {}, fd: {})",
        prime_handle.handle, prime_handle.flags, prime_handle.fd
    )
}

/// vpu_driver_ioctl_trace.cpp:50-71 struct_param_name.
fn struct_param_name(param: u32) -> &'static str {
    match param {
        DRM_IVPU_PARAM_DEVICE_ID => "DRM_IVPU_PARAM_DEVICE_ID",
        DRM_IVPU_PARAM_DEVICE_REVISION => "DRM_IVPU_PARAM_DEVICE_REVISION",
        DRM_IVPU_PARAM_PLATFORM_TYPE => "DRM_IVPU_PARAM_PLATFORM_TYPE",
        DRM_IVPU_PARAM_CORE_CLOCK_RATE => "DRM_IVPU_PARAM_CORE_CLOCK_RATE",
        DRM_IVPU_PARAM_NUM_CONTEXTS => "DRM_IVPU_PARAM_NUM_CONTEXTS",
        DRM_IVPU_PARAM_CONTEXT_BASE_ADDRESS => "DRM_IVPU_PARAM_CONTEXT_BASE_ADDRESS",
        DRM_IVPU_PARAM_CONTEXT_PRIORITY => "DRM_IVPU_PARAM_CONTEXT_PRIORITY",
        DRM_IVPU_PARAM_CONTEXT_ID => "DRM_IVPU_PARAM_CONTEXT_ID",
        DRM_IVPU_PARAM_FW_API_VERSION => "DRM_IVPU_PARAM_FW_API_VERSION",
        DRM_IVPU_PARAM_ENGINE_HEARTBEAT => "DRM_IVPU_PARAM_ENGINE_HEARTBEAT",
        DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID => "DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID",
        DRM_IVPU_PARAM_TILE_CONFIG => "DRM_IVPU_PARAM_TILE_CONFIG",
        DRM_IVPU_PARAM_SKU => "DRM_IVPU_PARAM_SKU",
        DRM_IVPU_PARAM_CAPABILITIES => "DRM_IVPU_PARAM_CAPABILITIES",
        DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE => "DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE",
        DRM_IVPU_PARAM_CMDQ_PRIORITY => "DRM_IVPU_PARAM_CMDQ_PRIORITY",
        _ => "Unknown",
    }
}

/// vpu_driver_ioctl_trace.cpp:73-83 driver_struct_param_cap_index_str
/// (non-static in C++ — used by vpu_driver_api.cpp's TRACE_EVENT name).
pub fn driver_struct_param_cap_index_str(index: u32) -> &'static str {
    match index {
        DRM_IVPU_CAP_METRIC_STREAMER => "DRM_IVPU_CAP_METRIC_STREAMER",
        DRM_IVPU_CAP_DMA_MEMORY_RANGE => "DRM_IVPU_CAP_DMA_MEMORY_RANGE",
        DRM_IVPU_CAP_MANAGE_CMDQ => "DRM_IVPU_CAP_MANAGE_CMDQ",
        DRM_IVPU_CAP_BO_CREATE_FROM_USERPTR => "DRM_IVPU_CAP_BO_CREATE_FROM_USERPTR",
        DRM_IVPU_CAP_CMDQ_SET_PRIORITY => "DRM_IVPU_CAP_CMDQ_SET_PRIORITY",
        _ => "Unknown",
    }
}

/// vpu_driver_ioctl_trace.cpp:85-96 struct_drm_ivpu_param_to_str.
fn struct_drm_ivpu_param_to_str(param: &DrmIvpuParam) -> String {
    let index_part = if param.param == DRM_IVPU_PARAM_CAPABILITIES {
        format!(
            "index: {} ({}), ",
            driver_struct_param_cap_index_str(param.index),
            param.index
        )
    } else {
        format!("index: {}, ", param.index)
    };
    format!(
        "(param: {} ({}), {}value: {})",
        struct_param_name(param.param),
        param.param,
        index_part,
        param.value
    )
}

/// vpu_driver_ioctl_trace.cpp:98-105 struct_drm_ivpu_bo_create_to_str
/// (hex, showbase).
fn struct_drm_ivpu_bo_create_to_str(bo_create: &DrmIvpuBoCreate) -> String {
    format!(
        "(size: {:#x}, flags: {:#x}, handle: {:#x}, vpu_addr: {:#x})",
        bo_create.size, bo_create.flags, bo_create.handle, bo_create.vpu_addr
    )
}

/// vpu_driver_ioctl_trace.cpp:107-116
/// struct_drm_ivpu_bo_create_from_userptr_to_str (hex, showbase).
fn struct_drm_ivpu_bo_create_from_userptr_to_str(bo: &DrmIvpuBoCreateFromUserptr) -> String {
    format!(
        "(userptr: {:#x}, size: {:#x}, flags: {:#x}, handle: {:#x}, vpu_addr: {:#x})",
        bo.user_ptr, bo.size, bo.flags, bo.handle, bo.vpu_addr
    )
}

/// vpu_driver_ioctl_trace.cpp:118-126 struct_drm_ivpu_bo_info_to_str
/// (handle decimal, the rest hex showbase).
fn struct_drm_ivpu_bo_info_to_str(bo_info: &DrmIvpuBoInfo) -> String {
    format!(
        "(handle: {}, flags: {:#x}, vpu_addr: {:#x}, mmap_offset: {:#x}, size: {:#x})",
        bo_info.handle, bo_info.flags, bo_info.vpu_addr, bo_info.mmap_offset, bo_info.size
    )
}

/// vpu_driver_ioctl_trace.cpp:128-138 struct_drm_ivpu_job_priority_to_str.
fn struct_drm_ivpu_job_priority_to_str(priority: u32) -> &'static str {
    match priority {
        DRM_IVPU_JOB_PRIORITY_DEFAULT => "DRM_IVPU_JOB_PRIORITY_DEFAULT",
        DRM_IVPU_JOB_PRIORITY_IDLE => "DRM_IVPU_JOB_PRIORITY_IDLE",
        DRM_IVPU_JOB_PRIORITY_NORMAL => "DRM_IVPU_JOB_PRIORITY_NORMAL",
        DRM_IVPU_JOB_PRIORITY_FOCUS => "DRM_IVPU_JOB_PRIORITY_FOCUS",
        DRM_IVPU_JOB_PRIORITY_REALTIME => "DRM_IVPU_JOB_PRIORITY_REALTIME",
        _ => "Unknown",
    }
}

/// vpu_driver_ioctl_trace.cpp:140-150 struct_drm_ivpu_submit_to_str
/// (buffers_ptr hex showbase, then decimal).
fn struct_drm_ivpu_submit_to_str(submit: &DrmIvpuSubmit) -> String {
    format!(
        "(buffers_ptr: {:#x}, buffer_count: {}, engine: {}, flags: {}, commands_offset: {}, \
         priority: {} ({}))",
        submit.buffers_ptr,
        submit.buffer_count,
        submit.engine,
        submit.flags,
        submit.commands_offset,
        struct_drm_ivpu_job_priority_to_str(submit.priority),
        submit.priority
    )
}

/// vpu_driver_ioctl_trace.cpp:152-160 struct_drm_ivpu_cmdq_submit_to_str.
fn struct_drm_ivpu_cmdq_submit_to_str(cmdq_submit: &DrmIvpuCmdqSubmit) -> String {
    format!(
        "(buffers_ptr: {:#x}, buffer_count: {}, cmdq_id: {}, flags: {}, commands_offset: {}, \
         preempt_buffer_index: {})",
        cmdq_submit.buffers_ptr,
        cmdq_submit.buffer_count,
        cmdq_submit.cmdq_id,
        cmdq_submit.flags,
        cmdq_submit.commands_offset,
        cmdq_submit.preempt_buffer_index
    )
}

/// vpu_driver_ioctl_trace.cpp:162-169 struct_drm_ivpu_bo_wait_to_str (all
/// decimal — the stream never enters hex mode).
fn struct_drm_ivpu_bo_wait_to_str(bo_wait: &DrmIvpuBoWait) -> String {
    format!(
        "(handle: {}, flags: {}, timeout_ns: {}, job_status: {})",
        bo_wait.handle, bo_wait.flags, bo_wait.timeout_ns, bo_wait.job_status
    )
}

/// vpu_driver_ioctl_trace.cpp:171-180
/// struct_drm_ivpu_metric_streamer_start_to_str.
fn struct_drm_ivpu_metric_streamer_start_to_str(
    metric_start: &DrmIvpuMetricStreamerStart,
) -> String {
    format!(
        "(metric_group_mask: {:#x}, sampling_period_ns: {}, read_period_samples: {}, \
         sample_size: {:#x}, max_data_size: {:#x})",
        metric_start.metric_group_mask,
        metric_start.sampling_period_ns,
        metric_start.read_period_samples,
        metric_start.sample_size,
        metric_start.max_data_size
    )
}

/// vpu_driver_ioctl_trace.cpp:182-191
/// struct_drm_ivpu_metric_streamer_get_data_to_str (hex, showbase).
fn struct_drm_ivpu_metric_streamer_get_data_to_str(
    metric_data: &DrmIvpuMetricStreamerGetData,
) -> String {
    format!(
        "(metric_group_mask: {:#x}, buffer_ptr: {:#x}, buffer_size: {:#x}, data_size: {:#x})",
        metric_data.metric_group_mask,
        metric_data.buffer_ptr,
        metric_data.buffer_size,
        metric_data.data_size
    )
}

/// vpu_driver_ioctl_trace.cpp:193-199 struct_drm_ivpu_cmdq_create_to_str.
fn struct_drm_ivpu_cmdq_create_to_str(cmdq_create: &DrmIvpuCmdqCreate) -> String {
    format!(
        "(cmdq_id: {}, priority: {} ({}), flags: {})",
        cmdq_create.cmdq_id,
        struct_drm_ivpu_job_priority_to_str(cmdq_create.priority),
        cmdq_create.priority,
        cmdq_create.flags
    )
}

/// vpu_driver_ioctl_trace.cpp:201-205 struct_drm_ivpu_cmdq_destroy_to_str.
fn struct_drm_ivpu_cmdq_destroy_to_str(cmdq_destroy: &DrmIvpuCmdqDestroy) -> String {
    format!("(cmdq_id: {})", cmdq_destroy.cmdq_id)
}

/// vpu_driver_ioctl_trace.cpp:207-212
/// struct_drm_ivpu_metric_streamer_stop_to_str (decimal).
fn struct_drm_ivpu_metric_streamer_stop_to_str(metric_stop: &DrmIvpuMetricStreamerStop) -> String {
    format!("(metric_group_mask: {})", metric_stop.metric_group_mask)
}

/// vpu_driver_ioctl_trace.cpp:214-238 driver_ioctl_request_str.
pub fn driver_ioctl_request_str(request: c_uint) -> &'static str {
    match request as u64 {
        IOCTL_DRM_VERSION => "DRM_IOCTL_VERSION",
        IOCTL_DRM_GEM_CLOSE => "DRM_IOCTL_GEM_CLOSE",
        IOCTL_DRM_GET_CAP => "DRM_IOCTL_GET_CAP",
        IOCTL_DRM_PRIME_HANDLE_TO_FD => "DRM_IOCTL_PRIME_HANDLE_TO_FD",
        IOCTL_DRM_PRIME_FD_TO_HANDLE => "DRM_IOCTL_PRIME_FD_TO_HANDLE",
        IOCTL_IVPU_GET_PARAM => "DRM_IOCTL_IVPU_GET_PARAM",
        IOCTL_IVPU_SET_PARAM => "DRM_IOCTL_IVPU_SET_PARAM",
        IOCTL_IVPU_BO_CREATE => "DRM_IOCTL_IVPU_BO_CREATE",
        IOCTL_IVPU_BO_INFO => "DRM_IOCTL_IVPU_BO_INFO",
        IOCTL_IVPU_SUBMIT => "DRM_IOCTL_IVPU_SUBMIT",
        IOCTL_IVPU_BO_WAIT => "DRM_IOCTL_IVPU_BO_WAIT",
        IOCTL_IVPU_METRIC_STREAMER_START => "DRM_IOCTL_IVPU_METRIC_STREAMER_START",
        IOCTL_IVPU_METRIC_STREAMER_STOP => "DRM_IOCTL_IVPU_METRIC_STREAMER_STOP",
        IOCTL_IVPU_METRIC_STREAMER_GET_DATA => "DRM_IOCTL_IVPU_METRIC_STREAMER_GET_DATA",
        IOCTL_IVPU_METRIC_STREAMER_GET_INFO => "DRM_IOCTL_IVPU_METRIC_STREAMER_GET_INFO",
        IOCTL_IVPU_CMDQ_CREATE => "DRM_IOCTL_IVPU_CMDQ_CREATE",
        IOCTL_IVPU_CMDQ_DESTROY => "DRM_IOCTL_IVPU_CMDQ_DESTROY",
        IOCTL_IVPU_CMDQ_SUBMIT => "DRM_IOCTL_IVPU_CMDQ_SUBMIT",
        IOCTL_IVPU_BO_CREATE_FROM_USERPTR => "DRM_IOCTL_IVPU_BO_CREATE_FROM_USERPTR",
        _ => "IOCTL_UNKNOWN",
    }
}

/// vpu_driver_ioctl_trace.cpp:240-330 driver_ioctl_trace — the per-ioctl
/// dispatch. Note the C++ spacing inconsistency preserved verbatim: the
/// first five (DRM core) cases write `"DRM_IOCTL_..., arg:"` with NO space
/// after "arg:" (cpp:245-263), all IVPU cases write `"arg: "` with one
/// (cpp:264-324).
pub fn driver_ioctl_trace(fd: c_int, request: c_uint, arg: *mut c_void) -> String {
    let mut oss = format!("fd: {}, request: ", fd);
    // SAFETY: the caller (VPUDriverApi::doIoctl) passes the same arg
    // pointer the kernel consumes; each arm casts exactly as the C++
    // static_cast does (vpu_driver_ioctl_trace.cpp:246-324).
    unsafe {
        match request as u64 {
            IOCTL_DRM_VERSION => {
                oss.push_str(&format!(
                    "DRM_IOCTL_VERSION, arg:{}",
                    struct_drm_version_to_str(&*(arg as *const DrmVersion))
                ));
            }
            IOCTL_DRM_GEM_CLOSE => {
                oss.push_str(&format!(
                    "DRM_IOCTL_GEM_CLOSE, arg:{}",
                    struct_drm_gem_close_to_str(&*(arg as *const DrmGemClose))
                ));
            }
            IOCTL_DRM_GET_CAP => {
                oss.push_str(&format!(
                    "DRM_IOCTL_GET_CAP, arg:{}",
                    struct_drm_get_cap_to_str(&*(arg as *const DrmGetCap))
                ));
            }
            IOCTL_DRM_PRIME_HANDLE_TO_FD => {
                oss.push_str(&format!(
                    "DRM_IOCTL_PRIME_HANDLE_TO_FD, arg:{}",
                    struct_drm_prime_handle_to_str(&*(arg as *const DrmPrimeHandle))
                ));
            }
            IOCTL_DRM_PRIME_FD_TO_HANDLE => {
                oss.push_str(&format!(
                    "DRM_IOCTL_PRIME_FD_TO_HANDLE, arg:{}",
                    struct_drm_prime_handle_to_str(&*(arg as *const DrmPrimeHandle))
                ));
            }
            IOCTL_IVPU_GET_PARAM => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_GET_PARAM, arg: {}",
                    struct_drm_ivpu_param_to_str(&*(arg as *const DrmIvpuParam))
                ));
            }
            IOCTL_IVPU_SET_PARAM => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_SET_PARAM, arg: {}",
                    struct_drm_ivpu_param_to_str(&*(arg as *const DrmIvpuParam))
                ));
            }
            IOCTL_IVPU_BO_CREATE => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_BO_CREATE, arg: {}",
                    struct_drm_ivpu_bo_create_to_str(&*(arg as *const DrmIvpuBoCreate))
                ));
            }
            IOCTL_IVPU_BO_INFO => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_BO_INFO, arg: {}",
                    struct_drm_ivpu_bo_info_to_str(&*(arg as *const DrmIvpuBoInfo))
                ));
            }
            IOCTL_IVPU_SUBMIT => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_SUBMIT, arg: {}",
                    struct_drm_ivpu_submit_to_str(&*(arg as *const DrmIvpuSubmit))
                ));
            }
            IOCTL_IVPU_BO_WAIT => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_BO_WAIT, arg: {}",
                    struct_drm_ivpu_bo_wait_to_str(&*(arg as *const DrmIvpuBoWait))
                ));
            }
            IOCTL_IVPU_METRIC_STREAMER_START => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_METRIC_STREAMER_START, arg: {}",
                    struct_drm_ivpu_metric_streamer_start_to_str(
                        &*(arg as *const DrmIvpuMetricStreamerStart)
                    )
                ));
            }
            IOCTL_IVPU_METRIC_STREAMER_STOP => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_METRIC_STREAMER_STOP, arg: {}",
                    struct_drm_ivpu_metric_streamer_stop_to_str(
                        &*(arg as *const DrmIvpuMetricStreamerStop)
                    )
                ));
            }
            IOCTL_IVPU_METRIC_STREAMER_GET_DATA => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_METRIC_STREAMER_GET_DATA, arg: {}",
                    struct_drm_ivpu_metric_streamer_get_data_to_str(
                        &*(arg as *const DrmIvpuMetricStreamerGetData)
                    )
                ));
            }
            IOCTL_IVPU_METRIC_STREAMER_GET_INFO => {
                // cpp:303-307 — GET_INFO reuses the get_data formatter
                // with the same struct type.
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_METRIC_STREAMER_GET_INFO, arg: {}",
                    struct_drm_ivpu_metric_streamer_get_data_to_str(
                        &*(arg as *const DrmIvpuMetricStreamerGetData)
                    )
                ));
            }
            IOCTL_IVPU_CMDQ_CREATE => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_CMDQ_CREATE, arg: {}",
                    struct_drm_ivpu_cmdq_create_to_str(&*(arg as *const DrmIvpuCmdqCreate))
                ));
            }
            IOCTL_IVPU_CMDQ_DESTROY => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_CMDQ_DESTROY, arg: {}",
                    struct_drm_ivpu_cmdq_destroy_to_str(&*(arg as *const DrmIvpuCmdqDestroy))
                ));
            }
            IOCTL_IVPU_CMDQ_SUBMIT => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_CMDQ_SUBMIT, arg: {}",
                    struct_drm_ivpu_cmdq_submit_to_str(&*(arg as *const DrmIvpuCmdqSubmit))
                ));
            }
            IOCTL_IVPU_BO_CREATE_FROM_USERPTR => {
                oss.push_str(&format!(
                    "DRM_IOCTL_IVPU_BO_CREATE_FROM_USERPTR, arg: {}",
                    struct_drm_ivpu_bo_create_from_userptr_to_str(
                        &*(arg as *const DrmIvpuBoCreateFromUserptr)
                    )
                ));
            }
            // cpp:325-327 — hex+showbase request, then the raw arg pointer.
            _ => {
                oss.push_str(&format!(
                    "Unknown ({:#x}), arg: {:#x}",
                    request, arg as usize
                ));
            }
        }
    }
    oss
}

#[cfg(test)]
mod tests {
    use super::*;

    // vpu_driver_ioctl_trace.cpp:98-105 — golden string (hex, showbase).
    #[test]
    fn bo_create_format() {
        let s = struct_drm_ivpu_bo_create_to_str(&DrmIvpuBoCreate {
            size: 4096,
            flags: 2,
            handle: 3,
            vpu_addr: 0x1000_0000,
        });
        assert_eq!(
            s,
            "(size: 0x1000, flags: 0x2, handle: 0x3, vpu_addr: 0x10000000)"
        );
    }

    // vpu_driver_ioctl_trace.cpp:118-126 — handle decimal, rest hex.
    #[test]
    fn bo_info_format() {
        let s = struct_drm_ivpu_bo_info_to_str(&DrmIvpuBoInfo {
            handle: 7,
            flags: 0,
            vpu_addr: 0x2000_0000,
            mmap_offset: 0xdead0000,
            size: 0x1000,
        });
        assert_eq!(
            s,
            "(handle: 7, flags: 0x0, vpu_addr: 0x20000000, mmap_offset: 0xdead0000, size: 0x1000)"
        );
    }

    // vpu_driver_ioctl_trace.cpp:162-169 — all decimal.
    #[test]
    fn bo_wait_format() {
        let s = struct_drm_ivpu_bo_wait_to_str(&DrmIvpuBoWait {
            handle: 9,
            flags: 0,
            timeout_ns: 1_000_000_000,
            job_status: 0,
            pad: 0,
        });
        assert_eq!(
            s,
            "(handle: 9, flags: 0, timeout_ns: 1000000000, job_status: 0)"
        );
    }

    // vpu_driver_ioctl_trace.cpp:85-96 — CAPABILITIES gets the named
    // index, other params the plain one.
    #[test]
    fn ivpu_param_format() {
        let s = struct_drm_ivpu_param_to_str(&DrmIvpuParam {
            param: DRM_IVPU_PARAM_CAPABILITIES,
            index: DRM_IVPU_CAP_MANAGE_CMDQ,
            value: 1,
        });
        assert_eq!(
            s,
            "(param: DRM_IVPU_PARAM_CAPABILITIES (13), index: DRM_IVPU_CAP_MANAGE_CMDQ (3), value: 1)"
        );
        let s = struct_drm_ivpu_param_to_str(&DrmIvpuParam {
            param: DRM_IVPU_PARAM_CONTEXT_ID,
            index: 0,
            value: 42,
        });
        assert_eq!(
            s,
            "(param: DRM_IVPU_PARAM_CONTEXT_ID (7), index: 0, value: 42)"
        );
    }

    // vpu_driver_ioctl_trace.cpp:140-150 — submit with the priority name.
    #[test]
    fn submit_format() {
        let s = struct_drm_ivpu_submit_to_str(&DrmIvpuSubmit {
            buffers_ptr: 0x7ffe_0000,
            buffer_count: 4,
            engine: 0,
            flags: 0,
            commands_offset: 128,
            priority: DRM_IVPU_JOB_PRIORITY_NORMAL,
            reserved: 0,
        });
        assert_eq!(
            s,
            "(buffers_ptr: 0x7ffe0000, buffer_count: 4, engine: 0, flags: 0, commands_offset: 128, priority: DRM_IVPU_JOB_PRIORITY_NORMAL (2))"
        );
    }

    // vpu_driver_ioctl_trace.cpp:36-40 / :15-27.
    #[test]
    fn gem_close_and_version_format() {
        assert_eq!(
            struct_drm_gem_close_to_str(&DrmGemClose { handle: 5, pad: 0 }),
            "(handle: 5)"
        );

        let name = b"intel_npu\0";
        let mut v = DrmVersion {
            version_major: 1,
            version_minor: 9,
            version_patchlevel: 0,
            name_len: 9,
            name: name.as_ptr() as *mut c_char,
            date_len: 0,
            date: std::ptr::null_mut(),
            desc_len: 0,
            desc: std::ptr::null_mut(),
        };
        let s = struct_drm_version_to_str(&v);
        assert_eq!(
            s,
            "(version_major: 1, version_minor: 9, version_patchlevel: 0, name_len: 9, name: intel_npu, date_len: 0, date: null, desc_len: 0, desc: null)"
        );
        v.name = std::ptr::null_mut();
        assert!(struct_drm_version_to_str(&v).contains("name: null"));
    }

    // vpu_driver_ioctl_trace.cpp:240-330 — the dispatch prefix and the
    // arg:-spacing inconsistency (no space for DRM core, one space for
    // IVPU) plus the unknown-request fallback.
    #[test]
    fn dispatch_shapes() {
        let bo_create = DrmIvpuBoCreate {
            size: 64,
            flags: 0,
            handle: 1,
            vpu_addr: 0x1000,
        };
        let s = driver_ioctl_trace(
            5,
            IOCTL_IVPU_BO_CREATE as c_uint,
            &bo_create as *const _ as *mut c_void,
        );
        assert_eq!(
            s,
            "fd: 5, request: DRM_IOCTL_IVPU_BO_CREATE, arg: (size: 0x40, flags: 0x0, handle: 0x1, vpu_addr: 0x1000)"
        );

        let gem = DrmGemClose { handle: 8, pad: 0 };
        let s = driver_ioctl_trace(
            5,
            IOCTL_DRM_GEM_CLOSE as c_uint,
            &gem as *const _ as *mut c_void,
        );
        assert_eq!(s, "fd: 5, request: DRM_IOCTL_GEM_CLOSE, arg:(handle: 8)");

        let s = driver_ioctl_trace(5, 0xdead_beef, std::ptr::null_mut());
        assert_eq!(s, "fd: 5, request: Unknown (0xdeadbeef), arg: 0x0");
    }

    // vpu_driver_ioctl_trace.cpp:214-238 / :128-138.
    #[test]
    fn request_and_priority_names() {
        assert_eq!(
            driver_ioctl_request_str(IOCTL_IVPU_SUBMIT as c_uint),
            "DRM_IOCTL_IVPU_SUBMIT"
        );
        assert_eq!(driver_ioctl_request_str(0x1234_5678), "IOCTL_UNKNOWN");
        assert_eq!(
            struct_drm_ivpu_job_priority_to_str(4),
            "DRM_IVPU_JOB_PRIORITY_REALTIME"
        );
        assert_eq!(struct_drm_ivpu_job_priority_to_str(99), "Unknown");
        assert_eq!(
            struct_param_name(DRM_IVPU_PARAM_TILE_CONFIG),
            "DRM_IVPU_PARAM_TILE_CONFIG"
        );
        assert_eq!(struct_param_name(999), "Unknown");
    }

    // vpu_driver_ioctl_trace.cpp:193-199 / :171-180 / :207-212.
    #[test]
    fn cmdq_and_metric_formats() {
        assert_eq!(
            struct_drm_ivpu_cmdq_create_to_str(&DrmIvpuCmdqCreate {
                cmdq_id: 2,
                priority: DRM_IVPU_JOB_PRIORITY_FOCUS,
                flags: 1,
            }),
            "(cmdq_id: 2, priority: DRM_IVPU_JOB_PRIORITY_FOCUS (3), flags: 1)"
        );
        assert_eq!(
            struct_drm_ivpu_metric_streamer_start_to_str(&DrmIvpuMetricStreamerStart {
                metric_group_mask: 1,
                sampling_period_ns: 1000,
                read_period_samples: 10,
                sample_size: 64,
                max_data_size: 4096,
                reserved: 0,
            }),
            "(metric_group_mask: 0x1, sampling_period_ns: 1000, read_period_samples: 10, sample_size: 0x40, max_data_size: 0x1000)"
        );
        assert_eq!(
            struct_drm_ivpu_metric_streamer_stop_to_str(&DrmIvpuMetricStreamerStop {
                metric_group_mask: 3
            }),
            "(metric_group_mask: 3)"
        );
    }
}
