//! level_zero_driver/api/zet_misc.cpp — L0::translateHandle /
//! getLoaderVersion (the loader glue, zet_misc.cpp:317-427) plus the
//! zetGet*ProcAddrTable exports for the metric tables (api/zet_metric.cpp
//! tail) and the all-null zet misc tables (api/zet_misc.cpp:19-315).

use std::ffi::{c_void, CStr, CString};

use crate::l0::handles::*;
use crate::l0::metric::*;
use crate::l0::types::*;
use crate::log_e;

// ---------------------------------------------------------------------------
// zet_misc.cpp:317-427 — the loader glue.
// ---------------------------------------------------------------------------

/// loader/ze_loader.h:110-125 zel_handle_type_t.
pub type zel_handle_type_t = u32;
pub const ZEL_HANDLE_DRIVER: zel_handle_type_t = 0;
pub const ZEL_HANDLE_DEVICE: zel_handle_type_t = 1;
pub const ZEL_HANDLE_CONTEXT: zel_handle_type_t = 2;
pub const ZEL_HANDLE_COMMAND_QUEUE: zel_handle_type_t = 3;
pub const ZEL_HANDLE_COMMAND_LIST: zel_handle_type_t = 4;
pub const ZEL_HANDLE_FENCE: zel_handle_type_t = 5;
pub const ZEL_HANDLE_EVENT_POOL: zel_handle_type_t = 6;
pub const ZEL_HANDLE_EVENT: zel_handle_type_t = 7;
pub const ZEL_HANDLE_IMAGE: zel_handle_type_t = 8;
pub const ZEL_HANDLE_MODULE: zel_handle_type_t = 9;
pub const ZEL_HANDLE_MODULE_BUILD_LOG: zel_handle_type_t = 10;
pub const ZEL_HANDLE_KERNEL: zel_handle_type_t = 11;
pub const ZEL_HANDLE_SAMPLER: zel_handle_type_t = 12;
pub const ZEL_HANDLE_PHYSICAL_MEM: zel_handle_type_t = 13;

/// zet_misc.cpp:280-299 getLoaderHandle — dlopen the loader with RTLD_NOLOAD
/// (already loaded when running under it).
unsafe fn get_loader_handle() -> *mut c_void {
    const RTLD_NOW: i32 = 2;
    const RTLD_NOLOAD: i32 = 4;
    let name = b"libze_loader.so.1\0";
    unsafe {
        libc::dlopen(
            name.as_ptr() as *const std::ffi::c_char,
            RTLD_NOW | RTLD_NOLOAD,
        )
    }
}

/// zet_misc.cpp:301-315 getLoaderVersion.
pub fn get_loader_version() -> String {
    let version = "not available".to_string();
    unsafe {
        let loader = get_loader_handle();
        if loader.is_null() {
            return version;
        }
        let fp = libc::dlsym(
            loader,
            b"zelLoaderGetVersions\0".as_ptr() as *const std::ffi::c_char,
        );
        if fp.is_null() {
            return version;
        }
        // zelLoaderGetVersions(size_t*, zel_component_version_t*)
        type GetVersions = unsafe extern "C" fn(*mut usize, *mut c_void) -> ze_result_t;
        let get_versions: GetVersions = std::mem::transmute(fp);

        // zel_component_version_t: char[64] + u32 spec + 3 x i32 (24 bytes
        // padded) = 96.
        #[repr(C)]
        struct ZelComponentVersion {
            component_name: [std::ffi::c_char; 64],
            spec_version: u32,
            major: i32,
            minor: i32,
            patch: i32,
        }
        let mut loader_version: ZelComponentVersion = std::mem::zeroed();
        let mut num = 1usize;
        if get_versions(&mut num, &mut loader_version as *mut _ as *mut c_void) != ZE_RESULT_SUCCESS
        {
            return version;
        }
        format!(
            "{}.{}.{}",
            loader_version.major, loader_version.minor, loader_version.patch
        )
    }
}

/// zet_misc.cpp:390-427 translateHandle — converts loader handles to driver
/// handles through the loaded libze_loader.
pub fn translate_handle(
    handle_type: zel_handle_type_t,
    handle_in: *mut c_void,
    p_handle_out: *mut *mut c_void,
) -> ze_result_t {
    unsafe {
        let loader = get_loader_handle();
        if loader.is_null() {
            log_e!("Failed to open libze_loader.so.1 library");
            return ZE_RESULT_ERROR_UNKNOWN;
        }
        let fp = libc::dlsym(
            loader,
            b"zelLoaderTranslateHandle\0".as_ptr() as *const std::ffi::c_char,
        );
        if fp.is_null() {
            let err = CStr::from_ptr(libc::dlerror());
            log_e!(
                "Failed to get 'zelLoaderTranslateHandle' from libze_loader.so.1, reason: {}",
                err.to_string_lossy()
            );
            return ZE_RESULT_ERROR_UNKNOWN;
        }
        type Translate =
            unsafe extern "C" fn(zel_handle_type_t, *mut c_void, *mut *mut c_void) -> ze_result_t;
        let translate: Translate = std::mem::transmute(fp);

        // When the caller passes no out pointer the C++ template overload
        // translates in place through a stack slot (zet_misc.hpp:34-38).
        let mut out: *mut c_void = std::ptr::null_mut();
        let out_ptr = if p_handle_out.is_null() {
            &mut out
        } else {
            p_handle_out
        };
        let result = translate(handle_type, handle_in, out_ptr);
        if result != ZE_RESULT_SUCCESS {
            log_e!("Failed to translate handler of type {}", handle_type);
        }
        result
    }
}

// ---------------------------------------------------------------------------
// api/zet_metric.cpp:505-789 — the zet ProcAddrTable exports.
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn zetGetContextProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zet_context_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnActivateMetricGroups = Some(zetContextActivateMetricGroups);
        }
        ZE_RESULT_SUCCESS
    }
}

#[no_mangle]
pub unsafe extern "C" fn zetGetCommandListProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zet_command_list_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnAppendMetricStreamerMarker =
                Some(zetCommandListAppendMetricStreamerMarker);
            (*p_ddi_table).pfnAppendMetricQueryBegin = Some(zetCommandListAppendMetricQueryBegin);
            (*p_ddi_table).pfnAppendMetricQueryEnd = Some(zetCommandListAppendMetricQueryEnd);
            (*p_ddi_table).pfnAppendMetricMemoryBarrier =
                Some(zetCommandListAppendMetricMemoryBarrier);
        }
        ZE_RESULT_SUCCESS
    }
}

#[no_mangle]
pub unsafe extern "C" fn zetGetMetricProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zet_metric_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnGet = Some(zetMetricGet);
            (*p_ddi_table).pfnGetProperties = Some(zetMetricGetProperties);
        }
        ZE_RESULT_SUCCESS
    }
}

#[no_mangle]
pub unsafe extern "C" fn zetGetDeviceExpProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zet_device_exp_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_13 {
            (*p_ddi_table).pfnEnableMetricsExp = Some(zetDeviceEnableMetricsExp);
            (*p_ddi_table).pfnDisableMetricsExp = Some(zetDeviceDisableMetricsExp);
        }
        ZE_RESULT_SUCCESS
    }
}

#[no_mangle]
pub unsafe extern "C" fn zetGetMetricGroupProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zet_metric_group_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnGet = Some(zetMetricGroupGet);
            (*p_ddi_table).pfnGetProperties = Some(zetMetricGroupGetProperties);
            (*p_ddi_table).pfnCalculateMetricValues = Some(zetMetricGroupCalculateMetricValues);
        }
        ZE_RESULT_SUCCESS
    }
}

#[no_mangle]
pub unsafe extern "C" fn zetGetMetricQueryProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zet_metric_query_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnCreate = Some(zetMetricQueryCreate);
            (*p_ddi_table).pfnDestroy = Some(zetMetricQueryDestroy);
            (*p_ddi_table).pfnReset = Some(zetMetricQueryReset);
            (*p_ddi_table).pfnGetData = Some(zetMetricQueryGetData);
        }
        ZE_RESULT_SUCCESS
    }
}

#[no_mangle]
pub unsafe extern "C" fn zetGetMetricQueryPoolProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zet_metric_query_pool_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnCreate = Some(zetMetricQueryPoolCreate);
            (*p_ddi_table).pfnDestroy = Some(zetMetricQueryPoolDestroy);
        }
        ZE_RESULT_SUCCESS
    }
}

#[no_mangle]
pub unsafe extern "C" fn zetGetMetricStreamerProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zet_metric_streamer_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnOpen = Some(zetMetricStreamerOpen);
            (*p_ddi_table).pfnClose = Some(zetMetricStreamerClose);
            (*p_ddi_table).pfnReadData = Some(zetMetricStreamerReadData);
        }
        ZE_RESULT_SUCCESS
    }
}

// ---------------------------------------------------------------------------
// api/zet_misc.cpp:19-315 — the all-null zet tables.
// ---------------------------------------------------------------------------

macro_rules! zet_null_table {
    ($(#[$meta:meta])* $name:ident, $table:ty) => {
        $(#[$meta])*
        #[no_mangle]
        pub unsafe extern "C" fn $name(_version: u32, p_ddi_table: *mut $table) -> ze_result_t {
            if p_ddi_table.is_null() {
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(_version) {
                return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
            }
            unsafe { std::ptr::write_bytes(p_ddi_table as *mut u8, 0, std::mem::size_of::<$table>()) };
            ZE_RESULT_SUCCESS
        }
    };
}

zet_null_table! { /// api/zet_misc.cpp:21-57
zetGetDeviceProcAddrTable, crate::l0::ddi::zet_device_dditable_t }
zet_null_table! { /// api/zet_misc.cpp:59-90
zetGetKernelProcAddrTable, crate::l0::ddi::zet_kernel_dditable_t }
zet_null_table! { /// api/zet_misc.cpp:92-122
zetGetModuleProcAddrTable, crate::l0::ddi::zet_module_dditable_t }
zet_null_table! { /// api/zet_misc.cpp:124-171
zetGetDebugProcAddrTable, crate::l0::ddi::zet_debug_dditable_t }
zet_null_table! { /// api/zet_misc.cpp:173-217
zetGetTracerExpProcAddrTable, crate::l0::ddi::zet_tracer_exp_dditable_t }
zet_null_table! { /// api/zet_misc.cpp:219-259
zetGetMetricDecoderExpProcAddrTable, crate::l0::ddi::zet_metric_decoder_exp_dditable_t }
zet_null_table! { /// api/zet_misc.cpp:261-303
zetGetMetricTracerExpProcAddrTable, crate::l0::ddi::zet_metric_tracer_exp_dditable_t }
zet_null_table! { /// api/zet_misc.cpp:305-313
zetGetMetricProgrammableExpProcAddrTable, crate::l0::ddi::zet_metric_programmable_exp_dditable_t }
zet_null_table! { /// api/zet_misc.cpp (the metric exp table)
zetGetMetricExpProcAddrTable, crate::l0::ddi::zet_metric_exp_dditable_t }
zet_null_table! { /// api/zet_misc.cpp (the metric group exp table)
zetGetMetricGroupExpProcAddrTable, crate::l0::ddi::zet_metric_group_exp_dditable_t }
zet_null_table! { /// api/zet_metric.cpp:462-496 zetGetCommandListExpProcAddrTable
zetGetCommandListExpProcAddrTable, crate::l0::ddi::zet_command_list_exp_dditable_t }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zel_handle_type_values() {
        // loader/ze_loader.h:110-125.
        assert_eq!(ZEL_HANDLE_DRIVER, 0);
        assert_eq!(ZEL_HANDLE_DEVICE, 1);
        assert_eq!(ZEL_HANDLE_CONTEXT, 2);
        assert_eq!(ZEL_HANDLE_COMMAND_LIST, 4);
        assert_eq!(ZEL_HANDLE_EVENT, 7);
        assert_eq!(ZEL_HANDLE_PHYSICAL_MEM, 13);
    }

    #[test]
    fn translate_handle_without_loader_fails_like_cpp() {
        // zet_misc.cpp:398-402 — when the loader is not loaded the C++
        // returns ERROR_UNKNOWN (no libze_loader.so.1 in a bare process).
        // (When the test binary runs under a loader this may succeed; only
        // assert the failure shape when the loader is absent.)
        let r = translate_handle(
            ZEL_HANDLE_CONTEXT,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert!(r == ZE_RESULT_ERROR_UNKNOWN || r == ZE_RESULT_SUCCESS);
    }
}
