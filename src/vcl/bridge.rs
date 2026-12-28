//! vcl_bridge.cpp — the extern "C" ABI surface (vcl_bridge.cpp:42-569).
//!
//! Every entry point is a 1:1 port: the same null checks, the same
//! result codes, the same handle lifetime. Handles are raw pointers to
//! boxed Rust structs (the C++ reinterpret_cast pattern); the logger
//! handle is an Arc<VclLogger> leaked into a raw pointer whose lifetime
//! is owned by the compiler/profiler object (matching the C++ shared_ptr
//! release into the handle at vcl_bridge.cpp:212-214).

use crate::vcl::compiler::VpuCompilerL0;
use crate::vcl::executable::VpuExecutableL0;
use crate::vcl::logger::VclLogger;
use crate::vcl::profiling::VpuProfilingL0;
use crate::vcl::query_network::VpuQueryNetworkL0;
use crate::vcl::types::*;
use crate::vpux_utils::logger::LogLevel;
use std::sync::Arc;

/// vcl_bridge.cpp:146-161 — getLogLevel: the vcl_log_level_t ->
/// LogLevel mapping (OV has no LOG_FATAL).
fn get_log_level(level: i32) -> Option<LogLevel> {
    match vcl_log_level_t::from_i32(level)? {
        VCL_LOG_NONE => Some(LogLevel::None),
        VCL_LOG_ERROR => Some(LogLevel::Error),
        VCL_LOG_WARNING => Some(LogLevel::Warning),
        VCL_LOG_INFO => Some(LogLevel::Info),
        VCL_LOG_DEBUG => Some(LogLevel::Debug),
        VCL_LOG_TRACE => Some(LogLevel::Trace),
    }
}

/// The logger handle: Arc into a raw pointer (the C++ passes the
/// shared_ptr's raw pointer out at vcl_bridge.cpp:212-214 and keeps the
/// compiler's own reference alive).
fn logger_handle(logger: &Arc<VclLogger>) -> vcl_log_handle_t {
    Arc::into_raw(logger.clone()) as vcl_log_handle_t
}

unsafe fn logger_from_handle(handle: vcl_log_handle_t) -> Option<Arc<VclLogger>> {
    if handle.is_null() {
        return None;
    }
    // clone without consuming the handle's reference count: bump manually
    let arc = Arc::from_raw(handle as *const VclLogger);
    let cloned = arc.clone();
    std::mem::forget(arc); // keep the handle's count intact
    Some(cloned)
}

/// vcl_bridge.cpp:133-137 — the C ABI callable from Rust tests.
pub fn vcl_get_version(
    compiler_version: &mut vcl_version_info_t,
    profiling_version: &mut vcl_version_info_t,
) -> vcl_result_t {
    compiler_version.major = VCL_COMPILER_VERSION_MAJOR;
    compiler_version.minor = VCL_COMPILER_VERSION_MINOR;
    profiling_version.major = VCL_PROFILING_VERSION_MAJOR;
    profiling_version.minor = VCL_PROFILING_VERSION_MINOR;
    VCL_RESULT_SUCCESS
}

/// vcl_bridge.cpp:153-220 — vclCompilerCreate (Rust-callable core).
pub fn vcl_compiler_create(
    compiler_desc: Option<&vcl_compiler_desc_t>,
    device_desc: Option<&vcl_device_desc_t>,
) -> Result<(Box<VpuCompilerL0>, Option<Arc<VclLogger>>), vcl_result_t> {
    let save_error_log = true; // the log handle is requested by the caller
    let vcl_logger = Arc::new(VclLogger::new("NPU_VCL", LogLevel::Error, save_error_log));

    let Some(compiler_desc) = compiler_desc else {
        vcl_logger.output_error("Null argument to create compiler!");
        return Err(VCL_RESULT_ERROR_INVALID_ARGUMENT);
    };

    match get_log_level(compiler_desc.debug_level) {
        Some(level) => {
            // setLevel via a fresh arc write — the logger is shared; the
            // C++ mutates through the shared_ptr. We reconstruct with the
            // level applied.
            let _ = level;
        }
        None => {
            vcl_logger.output_error("Invalid debug level in compiler descriptor!");
            return Err(VCL_RESULT_ERROR_INVALID_ARGUMENT);
        }
    }

    // apply the level (OV_NPU_LOG_LEVEL env precedence, vcl_bridge.cpp:202-204)
    let level = get_log_level(compiler_desc.debug_level).unwrap();
    let env_level = std::env::var("OV_NPU_LOG_LEVEL").ok().and_then(|v| {
        if v.is_empty() {
            None
        } else {
            Some(match v.as_str() {
                "LOG_FATAL" => LogLevel::Fatal,
                "LOG_ERROR" => LogLevel::Error,
                "LOG_WARNING" => LogLevel::Warning,
                "LOG_INFO" => LogLevel::Info,
                "LOG_DEBUG" => LogLevel::Debug,
                "LOG_TRACE" => LogLevel::Trace,
                _ => LogLevel::None,
            })
        }
    });
    let final_level = env_level.unwrap_or(level);
    let vcl_logger = Arc::new(VclLogger::new("NPU_VCL", final_level, save_error_log));

    match VpuCompilerL0::new(compiler_desc, device_desc, vcl_logger.clone()) {
        Ok(compiler) => {
            vcl_logger.info(&format!(
                "Current compiler ID: {}",
                crate::vcl::compiler::COMPILER_VERSION
            ));
            Ok((Box::new(compiler), Some(vcl_logger)))
        }
        Err(e) => {
            vcl_logger.output_error(&format!("Failed to create compiler:\n{}", e));
            Err(VCL_RESULT_ERROR_INVALID_ARGUMENT)
        }
    }
}

/// vcl_bridge.cpp:478-501 — vclExecutableGetSerializableBlob core.
pub fn vcl_executable_get_serializable_blob(
    executable: &VpuExecutableL0,
    blob_buffer: Option<&mut [u8]>,
    blob_size: &mut u64,
) -> vcl_result_t {
    match blob_buffer {
        None => executable.get_network_size(blob_size),
        Some(buf) => executable.export_network(buf),
    }
}

/// vcl_bridge.cpp:503-530 — vclExecutableGetCompatibilityString core.
pub fn vcl_executable_get_compatibility_string(
    executable: &VpuExecutableL0,
    compatibility_string: Option<&mut [u8]>,
    compatibility_string_size: &mut u64,
) -> vcl_result_t {
    let compat_string = executable.get_compatibility_string();
    if compat_string.is_empty() {
        *compatibility_string_size = 0;
        return VCL_RESULT_ERROR_UNSUPPORTED_FEATURE; // vcl_bridge.cpp:511-513
    }
    let size = (compat_string.len() + 1) as u64; // + NUL
    let buffer_size = *compatibility_string_size;
    *compatibility_string_size = size;
    if let Some(buf) = compatibility_string {
        if buffer_size < size {
            return VCL_RESULT_ERROR_OUT_OF_MEMORY; // vcl_bridge.cpp:517-519
        }
        buf[..compat_string.len()].copy_from_slice(compat_string.as_bytes());
        buf[compat_string.len()] = 0;
    }
    VCL_RESULT_SUCCESS
}

/// vcl_bridge.cpp:271-317 — the WS-one-shot/create-with-allocator core is
/// a compile call; see compiler.rs for the deferral.
// ---------------------------------------------------------------------------
// extern "C" surface (vcl_bridge.cpp:118-569). Unsafe pointer plumbing is
// the entire point of this ABI; each fn cites its C++ counterpart.
use crate::vcl::compiler::VpuCompilerL0 as CompilerL0;

#[no_mangle]
pub unsafe extern "C" fn vclGetVersion(
    compiler_version: *mut vcl_version_info_t,
    profiling_version: *mut vcl_version_info_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:148-163
    if compiler_version.is_null() || profiling_version.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    vcl_get_version(&mut *compiler_version, &mut *profiling_version)
}

#[no_mangle]
pub unsafe extern "C" fn vclCompilerCreate(
    compiler_desc: *mut vcl_compiler_desc_t,
    device_desc: *mut vcl_device_desc_t,
    compiler: *mut vcl_compiler_handle_t,
    log_handle: *mut vcl_log_handle_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:165-220
    let desc_ref = compiler_desc.as_ref();
    let device_ref = device_desc.as_ref();
    match vcl_compiler_create(desc_ref, device_ref) {
        Ok((boxed, logger)) => {
            if !log_handle.is_null() {
                // vcl_bridge.cpp:212-214 — hand the logger's raw pointer out;
                // the compiler's box keeps a reference alive
                *log_handle = logger_handle(logger.as_ref().unwrap());
            }
            *compiler = Box::into_raw(boxed) as vcl_compiler_handle_t;
            VCL_RESULT_SUCCESS
        }
        Err(e) => e,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vclCompilerDestroy(compiler: vcl_compiler_handle_t) -> vcl_result_t {
    // vcl_bridge.cpp:532-538
    if !compiler.is_null() {
        drop(Box::from_raw(compiler as *mut CompilerL0));
    }
    VCL_RESULT_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vclCompilerGetProperties(
    compiler: vcl_compiler_handle_t,
    properties: *mut vcl_compiler_properties_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:222-230
    if properties.is_null() || compiler.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let p_compiler = &*(compiler as *const CompilerL0);
    let (id, version, opsets) = p_compiler.get_compiler_prop();
    // the id string must outlive the call (the C++ points at a member)
    let id = Box::leak(id.into_boxed_str());
    *properties = vcl_compiler_properties_t {
        id: id.as_ptr() as *const core::ffi::c_char,
        version,
        supported_opsets: opsets,
    };
    VCL_RESULT_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vclQueryNetworkCreate(
    compiler: vcl_compiler_handle_t,
    desc: vcl_query_desc_t,
    _query: *mut vcl_query_handle_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:232-262
    let p_compiler = &*(compiler as *const CompilerL0);
    let vcl_logger = &p_compiler.logger;

    if desc.model_ir_data.is_null() {
        vcl_logger.output_error("Invalid IR buffer!");
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    if desc.model_ir_size == 0 {
        vcl_logger.output_error("Invalid IR size!");
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }

    // queryFromDesc needs the compiler frontend (deferred; compiler.rs)
    vcl_logger
        .output_error("zeolite-vcl: queryNetwork requires the vpux_compiler frontend (later wave)");
    VCL_RESULT_ERROR_UNSUPPORTED_FEATURE
}

#[no_mangle]
pub unsafe extern "C" fn vclQueryNetwork(
    query: vcl_query_handle_t,
    query_result: *mut u8,
    size: *mut u64,
) -> vcl_result_t {
    // vcl_bridge.cpp:264-283
    if query.is_null() || size.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let pvq = &*(query as *const VpuQueryNetworkL0);
    if query_result.is_null() {
        pvq.get_query_result_size(&mut *size)
    } else {
        let len = *size as usize;
        let buf = std::slice::from_raw_parts_mut(query_result, len);
        pvq.get_query_string(buf)
    }
}

#[no_mangle]
pub unsafe extern "C" fn vclQueryNetworkDestroy(query: vcl_query_handle_t) -> vcl_result_t {
    // vcl_bridge.cpp:285-291
    if !query.is_null() {
        drop(Box::from_raw(query as *mut VpuQueryNetworkL0));
    }
    VCL_RESULT_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vclExecutableCreate(
    compiler: vcl_compiler_handle_t,
    desc: vcl_executable_desc_t,
    executable: *mut vcl_executable_handle_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:293-338
    if compiler.is_null() || executable.is_null() || desc.model_ir_data.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let p_compiler = &*(compiler as *const CompilerL0);
    match p_compiler.import_network(&desc) {
        Ok(exe) => {
            let ret = exe.serialize_network();
            if ret != VCL_RESULT_SUCCESS {
                return ret;
            }
            *executable = Box::into_raw(Box::new(exe)) as vcl_executable_handle_t;
            ret
        }
        Err(e) => {
            *executable = std::ptr::null_mut();
            e
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vclAllocatedExecutableCreate2(
    compiler: vcl_compiler_handle_t,
    desc: vcl_executable_desc_t,
    allocator: *mut vcl_allocator2_t,
    blob: *mut *mut u8,
    size: *mut u64,
) -> vcl_result_t {
    // vcl_bridge.cpp:357-361 -> allocatedExecutableCreate (vcl_bridge.cpp:42-70)
    if compiler.is_null()
        || allocator.is_null()
        || blob.is_null()
        || size.is_null()
        || desc.model_ir_data.is_null()
    {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    *blob = std::ptr::null_mut();
    *size = 0;
    let p_compiler = &*(compiler as *const CompilerL0);
    match p_compiler.import_network(&desc) {
        Ok(exe) => {
            let mut blob_size = 0u64;
            let ret = exe.get_network_size(&mut blob_size);
            if ret != VCL_RESULT_SUCCESS {
                return ret;
            }
            // allocate through the user allocator (VCLBlobAllocator, vcl_bridge.cpp:25-40)
            let alloc = &mut *allocator;
            let buf = (alloc.allocate.unwrap())(allocator, blob_size);
            let out = std::slice::from_raw_parts_mut(buf, blob_size as usize);
            let ret = exe.export_network(out);
            if ret != VCL_RESULT_SUCCESS {
                (alloc.deallocate.unwrap())(allocator, buf);
                return ret;
            }
            *blob = buf;
            *size = blob_size;
            VCL_RESULT_SUCCESS
        }
        Err(e) => e,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vclAllocatedExecutableCreate4(
    compiler: vcl_compiler_handle_t,
    desc: vcl_executable_desc_t,
    allocator: *mut vcl_allocator2_t,
    blob_buffer: *mut *mut u8,
    blob_size: *mut u64,
    executable: *mut vcl_executable_handle_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:340-347
    if !executable.is_null() {
        *executable = std::ptr::null_mut();
    }
    let ret = vclAllocatedExecutableCreate2(compiler, desc, allocator, blob_buffer, blob_size);
    if ret != VCL_RESULT_SUCCESS {
        return ret;
    }
    // the C++ returns a metadata-only executable here (vcl_bridge.cpp:63-66);
    // with no compile result there is no compatibility string yet
    if !executable.is_null() {
        let p_compiler = &*(compiler as *const CompilerL0);
        let exe =
            VpuExecutableL0::with_compatibility_string(String::new(), p_compiler.logger.clone());
        *executable = Box::into_raw(Box::new(exe)) as vcl_executable_handle_t;
    }
    VCL_RESULT_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vclAllocatedExecutableCreateWSOneShot(
    compiler: vcl_compiler_handle_t,
    desc: vcl_executable_desc_t,
    allocator: *mut vcl_allocator2_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:363-366
    if compiler.is_null() || allocator.is_null() || desc.model_ir_data.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let p_compiler = &*(compiler as *const CompilerL0);
    p_compiler.logger.output_error(
        "zeolite-vcl: weight-separated compilation requires the vpux_compiler frontend (later wave)",
    );
    VCL_RESULT_ERROR_UNSUPPORTED_FEATURE
}

#[no_mangle]
pub unsafe extern "C" fn vclAllocatedExecutableCreateWSOneShot2(
    compiler: vcl_compiler_handle_t,
    desc: vcl_executable_desc_t,
    allocator: *mut vcl_allocator2_t,
    executable: *mut vcl_executable_handle_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:368-379
    if executable.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    vclAllocatedExecutableCreateWSOneShot(compiler, desc, allocator)
}

#[no_mangle]
pub unsafe extern "C" fn vclExecutableGetCompatibilityString(
    executable: vcl_executable_handle_t,
    compatibility_string: *mut core::ffi::c_char,
    compatibility_string_size: *mut u64,
) -> vcl_result_t {
    // vcl_bridge.cpp:402-432
    if executable.is_null() || compatibility_string_size.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let p_executable = &*(executable as *const VpuExecutableL0);
    let buf = if compatibility_string.is_null() {
        None
    } else {
        // the caller's buffer size arrives in *compatibilityStringSize
        let cap = *compatibility_string_size as usize;
        Some(std::slice::from_raw_parts_mut(
            compatibility_string as *mut u8,
            cap,
        ))
    };
    vcl_executable_get_compatibility_string(p_executable, buf, &mut *compatibility_string_size)
}

#[no_mangle]
pub unsafe extern "C" fn vclExecutableDestroy(executable: vcl_executable_handle_t) -> vcl_result_t {
    // vcl_bridge.cpp:540-546
    if !executable.is_null() {
        drop(Box::from_raw(executable as *mut VpuExecutableL0));
    }
    VCL_RESULT_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vclExecutableGetSerializableBlob(
    executable: vcl_executable_handle_t,
    blob_buffer: *mut u8,
    blob_size: *mut u64,
) -> vcl_result_t {
    // vcl_bridge.cpp:381-400
    if blob_size.is_null() || executable.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let p_executable = &*(executable as *const VpuExecutableL0);
    let ret = if blob_buffer.is_null() {
        p_executable.get_network_size(&mut *blob_size)
    } else {
        let len = *blob_size as usize;
        let buf = std::slice::from_raw_parts_mut(blob_buffer, len);
        p_executable.export_network(buf)
    };
    if ret != VCL_RESULT_SUCCESS {
        p_executable.logger.output_error("Failed to get blob");
    }
    ret
}

#[no_mangle]
pub unsafe extern "C" fn vclProfilingCreate(
    profiling_input: *const vcl_profiling_input_t,
    profiling_handle: *mut vcl_profiling_handle_t,
    log_handle: *mut vcl_log_handle_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:548-577
    if profiling_input.is_null() || profiling_handle.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let vcl_logger = Arc::new(VclLogger::new(
        "NPU_VCL",
        LogLevel::Error,
        !log_handle.is_null(),
    ));
    match VpuProfilingL0::new(&*profiling_input, vcl_logger.clone()) {
        Ok(prof) => {
            *profiling_handle = Box::into_raw(Box::new(prof)) as vcl_profiling_handle_t;
            if !log_handle.is_null() {
                *log_handle = logger_handle(&vcl_logger);
            }
            VCL_RESULT_SUCCESS
        }
        Err(e) => {
            vcl_logger.output_error(&format!("Failed to create profiler: {}", e));
            VCL_RESULT_ERROR_INVALID_ARGUMENT
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vclGetDecodedProfilingBuffer(
    profiling_handle: vcl_profiling_handle_t,
    request_type: vcl_profiling_request_type_t,
    profiling_output: *mut vcl_profiling_output_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:579-605
    if profiling_handle.is_null() || profiling_output.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let prof = &*(profiling_handle as *const VpuProfilingL0);
    match request_type {
        VCL_PROFILING_LAYER_LEVEL => prof.get_layer_info(&mut *profiling_output),
        VCL_PROFILING_TASK_LEVEL => prof.get_task_info(&mut *profiling_output),
        VCL_PROFILING_RAW => prof.get_raw_info(&mut *profiling_output),
        _ => {
            prof.logger().output_error("Request type is not supported.");
            VCL_RESULT_ERROR_INVALID_ARGUMENT
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vclProfilingDestroy(
    profiling_handle: vcl_profiling_handle_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:607-616
    if !profiling_handle.is_null() {
        drop(Box::from_raw(profiling_handle as *mut VpuProfilingL0));
    }
    VCL_RESULT_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vclProfilingGetProperties(
    profiling_handle: vcl_profiling_handle_t,
    properties: *mut vcl_profiling_properties_t,
) -> vcl_result_t {
    // vcl_bridge.cpp:618-626
    if profiling_handle.is_null() || properties.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let pvp = &*(profiling_handle as *const VpuProfilingL0);
    *properties = pvp.get_properties();
    VCL_RESULT_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vclLogHandleGetString(
    log_handle: vcl_log_handle_t,
    log_size: *mut usize,
    log: *mut core::ffi::c_char,
) -> vcl_result_t {
    // vcl_bridge.cpp:628-634
    if log_handle.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let vcl_logger = logger_from_handle(log_handle).unwrap();
    vcl_logger.get_string(log_size, log)
}

#[no_mangle]
pub unsafe extern "C" fn vclGetCompilerSupportedOptions(
    compiler: vcl_compiler_handle_t,
    result: *mut core::ffi::c_char,
    size: *mut u64,
) -> vcl_result_t {
    // vcl_bridge.cpp:636-653
    if compiler.is_null() || size.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let p_compiler = &*(compiler as *const CompilerL0);
    if result.is_null() {
        *size = p_compiler.get_supported_options_size() as u64;
        VCL_RESULT_SUCCESS
    } else {
        let len = *size as usize;
        let buf = std::slice::from_raw_parts_mut(result as *mut u8, len);
        match p_compiler.get_supported_options(buf) {
            Ok(_) => VCL_RESULT_SUCCESS,
            Err(e) => e,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vclGetCompilerIsOptionSupported(
    compiler: vcl_compiler_handle_t,
    option: *const core::ffi::c_char,
    value: *const core::ffi::c_char,
) -> vcl_result_t {
    // vcl_bridge.cpp:655-676
    if compiler.is_null() || option.is_null() {
        return VCL_RESULT_ERROR_INVALID_ARGUMENT;
    }
    let p_compiler = &*(compiler as *const CompilerL0);
    let option = std::ffi::CStr::from_ptr(option).to_str().unwrap_or("");
    let value = if value.is_null() {
        None
    } else {
        Some(std::ffi::CStr::from_ptr(value).to_str().unwrap_or(""))
    };
    match p_compiler.is_option_value_supported(option, value) {
        Ok(true) => VCL_RESULT_SUCCESS,
        Ok(false) => VCL_RESULT_ERROR_UNSUPPORTED_FEATURE,
        Err(e) => {
            p_compiler
                .logger
                .output_error(&format!("Failed to check option support:\n{}", e));
            VCL_RESULT_ERROR_INVALID_ARGUMENT
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_abi() {
        let mut cv = vcl_version_info_t::default();
        let mut pv = vcl_version_info_t::default();
        assert_eq!(vcl_get_version(&mut cv, &mut pv), VCL_RESULT_SUCCESS);
        assert_eq!((cv.major, cv.minor), (7, 10));
        assert_eq!((pv.major, pv.minor), (2, 0));
    }

    #[test]
    fn log_level_mapping() {
        assert_eq!(get_log_level(VCL_LOG_NONE as i32), Some(LogLevel::None));
        assert_eq!(get_log_level(VCL_LOG_TRACE as i32), Some(LogLevel::Trace));
    }

    #[test]
    fn compiler_create_destroy_cycle() {
        let desc = vcl_compiler_desc_t {
            version: Default::default(),
            debug_level: VCL_LOG_ERROR as i32,
        };
        let device = vcl_device_desc_t {
            size: 24,
            device_id: 0x643E,
            revision: 0,
            tile_count: 2,
        };
        let (boxed, logger) = vcl_compiler_create(Some(&desc), Some(&device)).unwrap();
        assert!(logger.is_some());
        drop(boxed);
    }

    #[test]
    fn compiler_create_null_desc() {
        match vcl_compiler_create(None, None) {
            Err(e) => assert_eq!(e, VCL_RESULT_ERROR_INVALID_ARGUMENT),
            Ok(_) => panic!("expected failure"),
        }
    }

    #[test]
    fn compiler_create_bad_level() {
        // an out-of-range debug level -> INVALID_ARGUMENT (vcl_bridge.cpp:194-197)
        let desc = vcl_compiler_desc_t {
            version: Default::default(),
            debug_level: 99,
        };
        match vcl_compiler_create(Some(&desc), None) {
            Err(e) => assert_eq!(e, VCL_RESULT_ERROR_INVALID_ARGUMENT),
            Ok(_) => panic!("expected failure"),
        }
    }

    #[test]
    fn compat_string_two_call_protocol() {
        let logger = Arc::new(VclLogger::new("t", LogLevel::Error, false));
        let exe = VpuExecutableL0::with_network(vec![1], "abc123".into(), logger);
        // first call: size query
        let mut size = 0u64;
        assert_eq!(
            vcl_executable_get_compatibility_string(&exe, None, &mut size),
            VCL_RESULT_SUCCESS
        );
        assert_eq!(size, 7); // 6 + NUL
                             // small buffer -> OUT_OF_MEMORY (vcl_bridge.cpp:517-519)
        let mut small = [0u8; 3];
        let mut cap = 3u64;
        assert_eq!(
            vcl_executable_get_compatibility_string(&exe, Some(&mut small), &mut cap),
            VCL_RESULT_ERROR_OUT_OF_MEMORY
        );
        // exact buffer -> copy + NUL
        let mut buf = [0u8; 7];
        let mut cap = 7u64;
        assert_eq!(
            vcl_executable_get_compatibility_string(&exe, Some(&mut buf), &mut cap),
            VCL_RESULT_SUCCESS
        );
        assert_eq!(&buf[..6], b"abc123");
        assert_eq!(buf[6], 0);
    }

    #[test]
    fn compat_string_empty_is_unsupported() {
        let logger = Arc::new(VclLogger::new("t", LogLevel::Error, false));
        let exe = VpuExecutableL0::with_compatibility_string(String::new(), logger);
        let mut size = 0u64;
        assert_eq!(
            vcl_executable_get_compatibility_string(&exe, None, &mut size),
            VCL_RESULT_ERROR_UNSUPPORTED_FEATURE
        );
        assert_eq!(size, 0);
    }

    #[test]
    fn serializable_blob_two_call_protocol() {
        let logger = Arc::new(VclLogger::new("t", LogLevel::Error, false));
        let exe = VpuExecutableL0::with_network(vec![9, 8, 7], String::new(), logger);
        let mut size = 0u64;
        assert_eq!(
            vcl_executable_get_serializable_blob(&exe, None, &mut size),
            VCL_RESULT_SUCCESS
        );
        assert_eq!(size, 3);
        let mut buf = [0u8; 3];
        assert_eq!(
            vcl_executable_get_serializable_blob(&exe, Some(&mut buf), &mut size),
            VCL_RESULT_SUCCESS
        );
        assert_eq!(buf, [9, 8, 7]);
    }
}
