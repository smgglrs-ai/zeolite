//! level_zero_driver/api/prv/zex_driver.cpp — the private zex* functions
//! handed out through zeDriverGetExtensionFunctionAddress
//! (ze_driver.cpp:295-306 CHECK_PRIVATE_FUNCTION).

use std::ffi::c_void;

use crate::l0::context::Context;
use crate::l0::graph::get_disk_cache;
use crate::l0::handles::*;
use crate::l0::types::*;
use crate::l0::zet::{translate_handle, ZEL_HANDLE_CONTEXT};

/// zex_driver.cpp:13-18 zexDiskCacheSetSize.
#[no_mangle]
pub unsafe extern "C" fn zexDiskCacheSetSize(size: usize) -> ze_result_t {
    get_disk_cache().lock().unwrap().set_max_size(size);
    ZE_RESULT_SUCCESS
}

/// zex_driver.cpp:20-27 zexDiskCacheGetSize.
#[no_mangle]
pub unsafe extern "C" fn zexDiskCacheGetSize(size: *mut usize) -> ze_result_t {
    if size.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    unsafe { *size = get_disk_cache().lock().unwrap().get_max_size() };
    ZE_RESULT_SUCCESS
}

/// zex_driver.cpp:29-43 zexContextSetIdlePruningTimeout.
#[no_mangle]
pub unsafe extern "C" fn zexContextSetIdlePruningTimeout(
    h_context: ze_context_handle_t,
    timeout_ms: u64,
) -> ze_result_t {
    unsafe {
        if h_context.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = translate_handle(ZEL_HANDLE_CONTEXT, h_context, std::ptr::null_mut());
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Context>(h_context)
            .expect("bad context handle")
            .set_idle_pruning_timeout(timeout_ms);
        ZE_RESULT_SUCCESS
    }
}
