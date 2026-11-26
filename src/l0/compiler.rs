//! source/ext/compiler.{cpp,hpp} + vcl_symbols.hpp — the L0::Compiler
//! surface over the dlopen'd vcl compiler library
//! (libopenvino_intel_npu_compiler_loader.so), 1:1 including the dlopen
//! structure: the library is loaded from the directory of THIS shared
//! object (dladdr on a symbol of this crate, vcl_symbols.hpp:82-100
//! getDriverLibDir) and every symbol is resolved through dlsym; when the
//! library is absent the failure path is preserved (sym().ok() == false →
//! ZE_RESULT_ERROR_UNSUPPORTED_FEATURE).

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::{Mutex, OnceLock};

use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::log::LOGM_MISC;

// ---------------------------------------------------------------------------
// npu_driver_compiler.h — the vcl C ABI (compiler/include, 354 l).
// ---------------------------------------------------------------------------

pub type vcl_compiler_handle_t = *mut c_void;
pub type vcl_executable_handle_t = *mut c_void;
pub type vcl_profiling_handle_t = *mut c_void;
pub type vcl_query_handle_t = *mut c_void;
pub type vcl_log_handle_t = *mut c_void;

/// npu_driver_compiler.h:30-33.
pub const VCL_COMPILER_VERSION_MAJOR: u16 = 7;
pub const VCL_COMPILER_VERSION_MINOR: u16 = 10;
pub const VCL_PROFILING_VERSION_MAJOR: u16 = 2;
pub const VCL_PROFILING_VERSION_MINOR: u16 = 0;

/// npu_driver_compiler.h:100-110 vcl_result_t.
pub type vcl_result_t = u32;
pub const VCL_RESULT_SUCCESS: vcl_result_t = 0;
pub const VCL_RESULT_ERROR_OUT_OF_MEMORY: vcl_result_t = 0x7000_0002;
pub const VCL_RESULT_ERROR_UNSUPPORTED_FEATURE: vcl_result_t = 0x7800_0003;
pub const VCL_RESULT_ERROR_INVALID_ARGUMENT: vcl_result_t = 0x7800_0004;
pub const VCL_RESULT_ERROR_INVALID_NULL_HANDLE: vcl_result_t = 0x7800_0005;
pub const VCL_RESULT_ERROR_IO: vcl_result_t = 0x7800_0006;
pub const VCL_RESULT_ERROR_INVALID_IR: vcl_result_t = 0x7800_0007;
pub const VCL_RESULT_ERROR_UNKNOWN: vcl_result_t = 0x7fff_fffe;

/// npu_driver_compiler.h:92-96 vcl_version_info_t.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct vcl_version_info_t {
    pub major: u16,
    pub minor: u16,
}

/// npu_driver_compiler.h:114-119 vcl_compiler_properties_t.
#[repr(C)]
#[derive(Clone)]
pub struct vcl_compiler_properties_t {
    pub id: *const c_char,
    pub version: vcl_version_info_t,
    pub supported_opsets: u32,
}

/// npu_driver_compiler.h:130-138 vcl_log_level_t.
pub type vcl_log_level_t = u32;
pub const VCL_LOG_NONE: vcl_log_level_t = 0;
pub const VCL_LOG_ERROR: vcl_log_level_t = 1;
pub const VCL_LOG_WARNING: vcl_log_level_t = 2;
pub const VCL_LOG_INFO: vcl_log_level_t = 3;
pub const VCL_LOG_DEBUG: vcl_log_level_t = 4;
pub const VCL_LOG_TRACE: vcl_log_level_t = 5;

/// npu_driver_compiler.h:150-155 vcl_device_desc_t.
#[repr(C)]
pub struct vcl_device_desc_t {
    pub size: u64,
    pub device_id: u32,
    pub revision: u16,
    pub tile_count: u32,
}

/// npu_driver_compiler.h:159-162 vcl_compiler_desc_t.
#[repr(C)]
pub struct vcl_compiler_desc_t {
    pub version: vcl_version_info_t,
    pub debug_level: vcl_log_level_t,
}

/// npu_driver_compiler.h:175-180 vcl_executable_desc_t.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vcl_executable_desc_t {
    pub model_ir_data: *const u8,
    pub model_ir_size: u64,
    pub options: *const c_char,
    pub options_size: u64,
}

/// npu_driver_compiler.h:192-197 vcl_query_desc_t.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vcl_query_desc_t {
    pub model_ir_data: *const u8,
    pub model_ir_size: u64,
    pub options: *const c_char,
    pub options_size: u64,
}

/// npu_driver_compiler.h:201-206 vcl_profiling_input_t.
#[repr(C)]
pub struct vcl_profiling_input_t {
    pub blob_data: *const u8,
    pub blob_size: u64,
    pub prof_data: *const u8,
    pub prof_size: u64,
}

/// npu_driver_compiler.h:210-213 vcl_profiling_output_t.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vcl_profiling_output_t {
    pub data: *const u8,
    pub size: u64,
}

/// npu_driver_compiler.h:82-88 vcl_profiling_request_type_t.
pub type vcl_profiling_request_type_t = u32;
pub const VCL_PROFILING_LAYER_LEVEL: vcl_profiling_request_type_t = 0x1;
pub const VCL_PROFILING_TASK_LEVEL: vcl_profiling_request_type_t = 0x2;
pub const VCL_PROFILING_RAW: vcl_profiling_request_type_t = 0x3;

/// npu_driver_compiler.h:255-258 vcl_allocator2_t.
#[repr(C)]
pub struct vcl_allocator2_t {
    pub allocate: Option<unsafe extern "C" fn(*mut vcl_allocator2_t, u64) -> *mut u8>,
    pub deallocate: Option<unsafe extern "C" fn(*mut vcl_allocator2_t, *mut u8)>,
}

// ---------------------------------------------------------------------------
// vcl_symbols.hpp — the dlopen'd symbol table.
// ---------------------------------------------------------------------------

pub type PfnVclCompilerCreate = unsafe extern "C" fn(
    *mut vcl_compiler_desc_t,
    *mut vcl_device_desc_t,
    *mut vcl_compiler_handle_t,
    *mut vcl_log_handle_t,
) -> vcl_result_t;
pub type PfnVclCompilerDestroy = unsafe extern "C" fn(vcl_compiler_handle_t) -> vcl_result_t;
pub type PfnVclCompilerGetProperties =
    unsafe extern "C" fn(vcl_compiler_handle_t, *mut vcl_compiler_properties_t) -> vcl_result_t;
pub type PfnVclQueryNetworkCreate = unsafe extern "C" fn(
    vcl_compiler_handle_t,
    vcl_query_desc_t,
    *mut vcl_query_handle_t,
) -> vcl_result_t;
pub type PfnVclQueryNetworkDestroy = unsafe extern "C" fn(vcl_query_handle_t) -> vcl_result_t;
pub type PfnVclQueryNetwork =
    unsafe extern "C" fn(vcl_query_handle_t, *mut u8, *mut u64) -> vcl_result_t;
pub type PfnVclExecutableCreate = unsafe extern "C" fn(
    vcl_compiler_handle_t,
    vcl_executable_desc_t,
    *mut vcl_executable_handle_t,
) -> vcl_result_t;
pub type PfnVclExecutableDestroy = unsafe extern "C" fn(vcl_executable_handle_t) -> vcl_result_t;
pub type PfnVclExecutableGetSerializableBlob =
    unsafe extern "C" fn(vcl_executable_handle_t, *mut u8, *mut u64) -> vcl_result_t;
pub type PfnVclProfilingCreate = unsafe extern "C" fn(
    *mut vcl_profiling_input_t,
    *mut vcl_profiling_handle_t,
    *mut vcl_log_handle_t,
) -> vcl_result_t;
pub type PfnVclProfilingDestroy = unsafe extern "C" fn(vcl_profiling_handle_t) -> vcl_result_t;
pub type PfnVclProfilingGetProperties =
    unsafe extern "C" fn(vcl_profiling_handle_t, *mut vcl_profiling_output_t) -> vcl_result_t;
pub type PfnVclGetDecodedProfilingBuffer = unsafe extern "C" fn(
    vcl_profiling_handle_t,
    vcl_profiling_request_type_t,
    *mut vcl_profiling_output_t,
) -> vcl_result_t;
pub type PfnVclLogHandleGetString =
    unsafe extern "C" fn(vcl_log_handle_t, *mut usize, *mut c_char) -> vcl_result_t;
pub type PfnVclAllocatedExecutableCreate2 = unsafe extern "C" fn(
    vcl_compiler_handle_t,
    vcl_executable_desc_t,
    *mut vcl_allocator2_t,
    *mut *mut u8,
    *mut u64,
) -> vcl_result_t;
pub type PfnVclGetVersion =
    unsafe extern "C" fn(*mut vcl_version_info_t, *mut vcl_version_info_t) -> vcl_result_t;
pub type PfnVclGetCompilerSupportedOptions =
    unsafe extern "C" fn(vcl_compiler_handle_t, *mut c_char, *mut u64) -> vcl_result_t;
pub type PfnVclGetCompilerIsOptionSupported =
    unsafe extern "C" fn(vcl_compiler_handle_t, *const c_char, *const c_char) -> vcl_result_t;
pub type PfnVclAllocatedExecutableCreate4 = unsafe extern "C" fn(
    vcl_compiler_handle_t,
    vcl_executable_desc_t,
    *mut vcl_allocator2_t,
    *mut *mut u8,
    *mut u64,
    *mut vcl_executable_handle_t,
) -> vcl_result_t;
pub type PfnVclExecutableGetCompatibilityString =
    unsafe extern "C" fn(vcl_executable_handle_t, *mut c_char, *mut u64) -> vcl_result_t;

/// vcl_symbols.hpp:29-124 class Vcl — the process-wide dlopen'd symbol
/// table. `missing_symbol` stands in for getSymbolAddr's missingSymbol
/// fallback (LOG_W + VCL_RESULT_ERROR_UNKNOWN).
pub struct Vcl {
    handle: *mut c_void,
    pub compiler_create: Option<PfnVclCompilerCreate>,
    pub compiler_destroy: Option<PfnVclCompilerDestroy>,
    pub compiler_get_properties: Option<PfnVclCompilerGetProperties>,
    pub query_network_create: Option<PfnVclQueryNetworkCreate>,
    pub query_network_destroy: Option<PfnVclQueryNetworkDestroy>,
    pub query_network: Option<PfnVclQueryNetwork>,
    pub executable_create: Option<PfnVclExecutableCreate>,
    pub executable_destroy: Option<PfnVclExecutableDestroy>,
    pub executable_get_serializable_blob: Option<PfnVclExecutableGetSerializableBlob>,
    pub profiling_create: Option<PfnVclProfilingCreate>,
    pub profiling_destroy: Option<PfnVclProfilingDestroy>,
    pub profiling_get_properties: Option<PfnVclProfilingGetProperties>,
    pub get_decoded_profiling_buffer: Option<PfnVclGetDecodedProfilingBuffer>,
    pub log_handle_get_string: Option<PfnVclLogHandleGetString>,
    pub allocated_executable_create2: Option<PfnVclAllocatedExecutableCreate2>,
    pub get_version: Option<PfnVclGetVersion>,
    // getSymbolAddrOrNullptr fields (vcl_symbols.hpp:129-134).
    pub get_compiler_supported_options: Option<PfnVclGetCompilerSupportedOptions>,
    pub get_compiler_is_option_supported: Option<PfnVclGetCompilerIsOptionSupported>,
    pub allocated_executable_create4: Option<PfnVclAllocatedExecutableCreate4>,
    pub executable_get_compatibility_string: Option<PfnVclExecutableGetCompatibilityString>,
}

unsafe impl Send for Vcl {}
unsafe impl Sync for Vcl {}

impl Vcl {
    /// vcl_symbols.hpp:31-34 sym().
    pub fn sym() -> &'static Vcl {
        static VCL: OnceLock<Vcl> = OnceLock::new();
        VCL.get_or_init(Vcl::new)
    }

    pub fn ok(&self) -> bool {
        !self.handle.is_null()
    }

    /// vcl_symbols.hpp:43-47 getLibPath (dladdr on a symbol of this
    /// library; the Rust crate's own fn stands in for the C++ member fn
    /// pointer).
    pub fn get_lib_path(&self) -> String {
        if self.handle.is_null() {
            return String::new();
        }
        unsafe {
            let mut info: libc::Dl_info = std::mem::zeroed();
            let probe = Vcl::sym as *const () as *mut c_void;
            if libc::dladdr(probe, &mut info) == 0 {
                return String::new();
            }
            if info.dli_fname.is_null() {
                return String::new();
            }
            CStr::from_ptr(info.dli_fname)
                .to_string_lossy()
                .into_owned()
        }
    }

    /// vcl_symbols.hpp:82-100 getDriverLibDir + :102-118 the ctor: dlopen
    /// libopenvino_intel_npu_compiler_loader.so from the directory of this
    /// shared object, RTLD_LAZY | RTLD_LOCAL.
    fn new() -> Vcl {
        const RTLD_LAZY: i32 = 1;
        const RTLD_LOCAL: i32 = 0;
        let lib_dir = unsafe {
            let mut info: libc::Dl_info = std::mem::zeroed();
            let probe = Vcl::sym as *const () as *mut c_void;
            if libc::dladdr(probe, &mut info) != 0 && !info.dli_fname.is_null() {
                let path = CStr::from_ptr(info.dli_fname)
                    .to_string_lossy()
                    .into_owned();
                match std::path::Path::new(&path).parent() {
                    Some(p) => p.to_path_buf(),
                    None => std::path::PathBuf::new(),
                }
            } else {
                log_e!("Failed to get driver library path");
                std::path::PathBuf::new()
            }
        };

        let name = lib_dir.join("libopenvino_intel_npu_compiler_loader.so");
        let c_name = match CString::new(name.to_string_lossy().as_bytes()) {
            Ok(n) => n,
            Err(_) => return Vcl::missing(),
        };
        let handle = unsafe { libc::dlopen(c_name.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe { CStr::from_ptr(libc::dlerror()) };
            log_e!(
                "Failed to load driver compiler:\ndlopen: {}, error: {}",
                name.display(),
                err.to_string_lossy()
            );
            return Vcl::missing();
        }

        unsafe fn get_symbol<T>(handle: *mut c_void, name: &str) -> Option<T> {
            let c = CString::new(name).unwrap();
            let sym = unsafe { libc::dlsym(handle, c.as_ptr()) };
            if sym.is_null() {
                let err = unsafe { CStr::from_ptr(libc::dlerror()) };
                crate::log_w!(
                    "Failed to load {} symbol, error: {}",
                    name,
                    err.to_string_lossy()
                );
                return None;
            }
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
        }

        let v = Vcl {
            handle,
            compiler_create: unsafe {
                get_symbol::<PfnVclCompilerCreate>(handle, "vclCompilerCreate")
            },
            compiler_destroy: unsafe {
                get_symbol::<PfnVclCompilerDestroy>(handle, "vclCompilerDestroy")
            },
            compiler_get_properties: unsafe {
                get_symbol::<PfnVclCompilerGetProperties>(handle, "vclCompilerGetProperties")
            },
            query_network_create: unsafe {
                get_symbol::<PfnVclQueryNetworkCreate>(handle, "vclQueryNetworkCreate")
            },
            query_network_destroy: unsafe {
                get_symbol::<PfnVclQueryNetworkDestroy>(handle, "vclQueryNetworkDestroy")
            },
            query_network: unsafe { get_symbol::<PfnVclQueryNetwork>(handle, "vclQueryNetwork") },
            executable_create: unsafe {
                get_symbol::<PfnVclExecutableCreate>(handle, "vclExecutableCreate")
            },
            executable_destroy: unsafe {
                get_symbol::<PfnVclExecutableDestroy>(handle, "vclExecutableDestroy")
            },
            executable_get_serializable_blob: unsafe {
                get_symbol::<PfnVclExecutableGetSerializableBlob>(
                    handle,
                    "vclExecutableGetSerializableBlob",
                )
            },
            profiling_create: unsafe {
                get_symbol::<PfnVclProfilingCreate>(handle, "vclProfilingCreate")
            },
            profiling_destroy: unsafe {
                get_symbol::<PfnVclProfilingDestroy>(handle, "vclProfilingDestroy")
            },
            profiling_get_properties: unsafe {
                get_symbol::<PfnVclProfilingGetProperties>(handle, "vclProfilingGetProperties")
            },
            get_decoded_profiling_buffer: unsafe {
                get_symbol::<PfnVclGetDecodedProfilingBuffer>(
                    handle,
                    "vclGetDecodedProfilingBuffer",
                )
            },
            log_handle_get_string: unsafe {
                get_symbol::<PfnVclLogHandleGetString>(handle, "vclLogHandleGetString")
            },
            allocated_executable_create2: unsafe {
                get_symbol::<PfnVclAllocatedExecutableCreate2>(
                    handle,
                    "vclAllocatedExecutableCreate2",
                )
            },
            get_version: unsafe { get_symbol::<PfnVclGetVersion>(handle, "vclGetVersion") },
            get_compiler_supported_options: unsafe {
                get_symbol::<PfnVclGetCompilerSupportedOptions>(
                    handle,
                    "vclGetCompilerSupportedOptions",
                )
            },
            get_compiler_is_option_supported: unsafe {
                get_symbol::<PfnVclGetCompilerIsOptionSupported>(
                    handle,
                    "vclGetCompilerIsOptionSupported",
                )
            },
            allocated_executable_create4: unsafe {
                get_symbol::<PfnVclAllocatedExecutableCreate4>(
                    handle,
                    "vclAllocatedExecutableCreate4",
                )
            },
            executable_get_compatibility_string: unsafe {
                get_symbol::<PfnVclExecutableGetCompatibilityString>(
                    handle,
                    "vclExecutableGetCompatibilityString",
                )
            },
        };
        // getSymbolAddr (non-nullptr variant) falls back to missingSymbol on
        // absence; the Rust call sites treat None as the failure result the
        // C++ produces (VCL_RESULT_ERROR_UNKNOWN through the stub).
        v
    }

    fn missing() -> Vcl {
        Vcl {
            handle: std::ptr::null_mut(),
            compiler_create: None,
            compiler_destroy: None,
            compiler_get_properties: None,
            query_network_create: None,
            query_network_destroy: None,
            query_network: None,
            executable_create: None,
            executable_destroy: None,
            executable_get_serializable_blob: None,
            profiling_create: None,
            profiling_destroy: None,
            profiling_get_properties: None,
            get_decoded_profiling_buffer: None,
            log_handle_get_string: None,
            allocated_executable_create2: None,
            get_version: None,
            get_compiler_supported_options: None,
            get_compiler_is_option_supported: None,
            allocated_executable_create4: None,
            executable_get_compatibility_string: None,
        }
    }
}

// ---------------------------------------------------------------------------
// compiler.cpp — the Compiler surface.
// ---------------------------------------------------------------------------

/// compiler.cpp:40 static vcl_compiler_properties_t compilerProperties
/// (the raw `const char* id` makes it !Send; the pointer is only read).
struct CompilerProperties(vcl_compiler_properties_t);
unsafe impl Send for CompilerProperties {}
static COMPILER_PROPERTIES: Mutex<CompilerProperties> =
    Mutex::new(CompilerProperties(vcl_compiler_properties_t {
        id: std::ptr::null(),
        version: vcl_version_info_t { major: 0, minor: 0 },
        supported_opsets: 0,
    }));

/// compiler.cpp:42-44 — the api versions learned from vclGetVersion.
static VCL_COMPILER_API_VERSION: Mutex<vcl_version_info_t> =
    Mutex::new(vcl_version_info_t { major: 0, minor: 0 });
static VCL_PROFILING_API_VERSION: Mutex<vcl_version_info_t> =
    Mutex::new(vcl_version_info_t { major: 0, minor: 0 });

/// compiler.cpp:45 vcl_log_level_t cidLogLevel.
static CID_LOG_LEVEL: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(VCL_LOG_NONE);

/// compiler.cpp:188 static std::mutex compilerInitMutex.
static COMPILER_INIT_MUTEX: Mutex<()> = Mutex::new(());

/// compiler.cpp:47-60 Compiler::setLogLevel.
pub fn set_log_level(level: &str) {
    let v = match level {
        "TRACE" => VCL_LOG_TRACE,
        "DEBUG" => VCL_LOG_DEBUG,
        "INFO" => VCL_LOG_INFO,
        "WARNING" => VCL_LOG_WARNING,
        "ERROR" => VCL_LOG_ERROR,
        _ => VCL_LOG_NONE,
    };
    CID_LOG_LEVEL.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// compiler.cpp:62-81 vclToL0Err.
fn vcl_to_l0_err(vcl_err: vcl_result_t) -> ze_result_t {
    match vcl_err {
        VCL_RESULT_SUCCESS => ZE_RESULT_SUCCESS,
        VCL_RESULT_ERROR_OUT_OF_MEMORY => ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY,
        VCL_RESULT_ERROR_UNSUPPORTED_FEATURE => ZE_RESULT_ERROR_UNSUPPORTED_FEATURE,
        VCL_RESULT_ERROR_INVALID_ARGUMENT => ZE_RESULT_ERROR_INVALID_ARGUMENT,
        VCL_RESULT_ERROR_INVALID_NULL_HANDLE => ZE_RESULT_ERROR_INVALID_NULL_HANDLE,
        VCL_RESULT_ERROR_IO => ZE_RESULT_ERROR_MODULE_BUILD_FAILURE,
        VCL_RESULT_ERROR_INVALID_IR => ZE_RESULT_ERROR_UNSUPPORTED_FEATURE,
        _ => ZE_RESULT_ERROR_UNKNOWN,
    }
}

/// compiler.cpp:83-97 Compiler::isVclCompilerApiCompatible.
pub fn is_vcl_compiler_api_compatible() -> bool {
    let version = *VCL_COMPILER_API_VERSION.lock().unwrap();
    if version.major != VCL_COMPILER_VERSION_MAJOR {
        log_e!(
            "VCL Compiler API version mismatch! Version expected:{}.{}, current:{}.{}",
            VCL_COMPILER_VERSION_MAJOR,
            VCL_COMPILER_VERSION_MINOR,
            version.major,
            version.minor
        );
        return false;
    }
    true
}

/// compiler.cpp:99-110 isVclProfilingApiCompatible.
fn is_vcl_profiling_api_compatible() -> bool {
    let version = *VCL_PROFILING_API_VERSION.lock().unwrap();
    if version.major != VCL_PROFILING_VERSION_MAJOR {
        log_e!(
            "VCL Profiling API version mismatch! Version expected:{}.{}, current:{}.{}",
            VCL_PROFILING_VERSION_MAJOR,
            VCL_PROFILING_VERSION_MINOR,
            version.major,
            version.minor
        );
        return false;
    }
    true
}

/// The VPUHwInfo subset Compiler needs (vpu_driver/source/device/hw_info.hpp).
pub struct CompilerHwInfo {
    pub device_id: u32,
    pub device_revision: u16,
    pub tile_config: u32,
}

/// compiler.cpp:112-134 Compiler::compilerCreate.
pub fn compiler_create(
    hw_info: &CompilerHwInfo,
    compiler: &mut vcl_compiler_handle_t,
    log_handle: &mut vcl_log_handle_t,
) -> ze_result_t {
    if !is_vcl_compiler_api_compatible() {
        return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
    }

    let vcl = Vcl::sym();
    let compiler_create = match (vcl.ok(), vcl.compiler_create) {
        (true, Some(f)) => f,
        _ => return ZE_RESULT_ERROR_UNKNOWN, // missingSymbol stub
    };

    let mut compiler_desc = vcl_compiler_desc_t {
        version: vcl_version_info_t {
            major: VCL_COMPILER_VERSION_MAJOR,
            minor: VCL_COMPILER_VERSION_MINOR,
        },
        debug_level: CID_LOG_LEVEL.load(std::sync::atomic::Ordering::Relaxed),
    };
    let mut device_desc = vcl_device_desc_t {
        size: std::mem::size_of::<vcl_device_desc_t>() as u64,
        device_id: hw_info.device_id,
        revision: hw_info.device_revision,
        tile_count: hw_info.tile_config.count_ones(),
    };
    vcl_to_l0_err(unsafe {
        compiler_create(&mut compiler_desc, &mut device_desc, compiler, log_handle)
    })
}

/// compiler.cpp:136-141 Compiler::compilerDestroy.
pub fn compiler_destroy(compiler: vcl_compiler_handle_t) -> ze_result_t {
    let vcl = Vcl::sym();
    let f = match (vcl.ok(), vcl.compiler_destroy) {
        (true, Some(f)) => f,
        _ => return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE,
    };
    vcl_to_l0_err(unsafe { f(compiler) })
}

/// compiler.cpp:143-187 Compiler::compilerInit (under compilerInitMutex;
/// id != null marks the initialized state).
pub fn compiler_init(hw_info: &CompilerHwInfo) -> ze_result_t {
    let _lock = COMPILER_INIT_MUTEX.lock().unwrap();

    if !COMPILER_PROPERTIES.lock().unwrap().0.id.is_null() {
        return ZE_RESULT_SUCCESS;
    }

    let vcl = Vcl::sym();
    if !vcl.ok() {
        return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    }
    let get_version = vcl.get_version.expect("getSymbolAddr installed");

    let mut compiler_version = vcl_version_info_t::default();
    let mut profiling_version = vcl_version_info_t::default();
    let ret = vcl_to_l0_err(unsafe { get_version(&mut compiler_version, &mut profiling_version) });
    if ret != ZE_RESULT_SUCCESS {
        log_e!("Failed to call vclGetVersion, ret: {:#x}", ret);
        return ret;
    }
    *VCL_COMPILER_API_VERSION.lock().unwrap() = compiler_version;
    *VCL_PROFILING_API_VERSION.lock().unwrap() = profiling_version;

    log_m!(LOGM_MISC, "Loaded compiler library: {}", vcl.get_lib_path());
    log_m!(
        LOGM_MISC,
        "VCL Compiler API version: {}.{}, VCL Profiling API version: {}.{}",
        compiler_version.major,
        compiler_version.minor,
        profiling_version.major,
        profiling_version.minor
    );

    let mut compiler: vcl_compiler_handle_t = std::ptr::null_mut();
    let mut log_handle: vcl_log_handle_t = std::ptr::null_mut();
    let ret = compiler_create(hw_info, &mut compiler, &mut log_handle);
    if ret != ZE_RESULT_SUCCESS {
        log_e!("Failed to create compiler! Result:{:#x}", ret);
        return ret;
    }

    let mut props = vcl_compiler_properties_t {
        id: std::ptr::null(),
        version: vcl_version_info_t::default(),
        supported_opsets: 0,
    };
    let get_props = vcl
        .compiler_get_properties
        .expect("getSymbolAddr installed");
    let ret = vcl_to_l0_err(unsafe { get_props(compiler, &mut props) });
    if ret != ZE_RESULT_SUCCESS {
        log_e!("Failed to get compiler version! Result:{:#x}", ret);
        compiler_destroy(compiler);
        return ret;
    }

    let id = unsafe {
        if props.id.is_null() {
            String::new()
        } else {
            CStr::from_ptr(props.id).to_string_lossy().into_owned()
        }
    };
    log_m!(
        LOGM_MISC,
        "Compiler properties: id={}, version={}.{}, supported opsets={:#x}",
        id,
        props.version.major,
        props.version.minor,
        props.supported_opsets
    );
    {
        let mut guard = COMPILER_PROPERTIES.lock().unwrap();
        guard.0 = props;
    }

    compiler_destroy(compiler);
    ret
}

/// compiler.cpp:189-219 appendCompilerLog.
fn append_compiler_log(log_handle: vcl_log_handle_t, buffer: &mut String) {
    let vcl = Vcl::sym();
    if !vcl.ok() {
        return;
    }
    let get_string = match vcl.log_handle_get_string {
        Some(f) => f,
        None => return,
    };
    if log_handle.is_null() {
        return;
    }

    let mut compiler_log_size = 0usize;
    let log_ret = unsafe { get_string(log_handle, &mut compiler_log_size, std::ptr::null_mut()) };
    if log_ret != VCL_RESULT_SUCCESS {
        log_e!("Failed to get size of error message");
        return;
    }
    if compiler_log_size == 0 {
        return;
    }

    let current_size = buffer.len();
    buffer.push_str(&"\0".repeat(compiler_log_size));
    let log_ret = unsafe {
        get_string(
            log_handle,
            &mut compiler_log_size,
            buffer.as_mut_ptr().add(current_size) as *mut c_char,
        )
    };
    if log_ret != VCL_RESULT_SUCCESS {
        buffer.truncate(current_size);
        buffer.push_str("[NPU_DRV] Failed to get content of log from compiler\n");
        log_e!("Failed to get content of log from compiler");
        return;
    }

    // Remove the zero byte from the end of string to add driver messages.
    if buffer.ends_with('\0') {
        buffer.pop();
    }
    buffer.push('\n');
    crate::log_m!(
        crate::vpu::log::LOGM_GRAPH,
        "Saved compiler message to log buffer, message: {}",
        buffer
    );
}

/// compiler.cpp:221-225 vclAllocate2 (new uint8_t[size] — the allocator the
/// driver hands to the compiler; malloc/free since deallocate has no size).
unsafe extern "C" fn vcl_allocate2(_allocator: *mut vcl_allocator2_t, size: u64) -> *mut u8 {
    unsafe { libc::malloc(size as usize) as *mut u8 }
}
unsafe extern "C" fn vcl_deallocate2(_allocator: *mut vcl_allocator2_t, ptr: *mut u8) {
    unsafe { libc::free(ptr as *mut c_void) };
}

/// compiler.cpp:227-275 getCompatibilityString.
fn get_compatibility_string(
    h_exec: vcl_executable_handle_t,
    comp_str: &mut String,
    log: &mut String,
) -> vcl_result_t {
    let vcl = Vcl::sym();
    let (get_compat, _) = match (
        vcl.allocated_executable_create4,
        vcl.executable_get_compatibility_string,
    ) {
        (Some(a), Some(b)) => (a, b),
        _ => return VCL_RESULT_ERROR_UNSUPPORTED_FEATURE,
    };
    let _ = get_compat;

    let get_string = vcl.executable_get_compatibility_string.unwrap();
    let mut size = 0u64;
    let mut ret = unsafe { get_string(h_exec, std::ptr::null_mut(), &mut size) };
    if ret != VCL_RESULT_SUCCESS {
        log.push_str(&format!(
            "[NPU_DRV] Driver reports a failure from vclExecutableGetCompatibilityString to get string size, return code: {}\n",
            ret
        ));
        log_e!(
            "Failed to get compiler executable compatibility string size! Result:{:#x}",
            ret
        );
        return ret;
    }

    comp_str.reserve(size as usize);
    ret = unsafe { get_string(h_exec, comp_str.as_mut_ptr() as *mut c_char, &mut size) };
    if ret != VCL_RESULT_SUCCESS {
        log.push_str(&format!(
            "[NPU_DRV] Driver reports a failure from vclExecutableGetCompatibilityString to get string, return code: {}\n",
            ret
        ));
        log_e!(
            "Failed to get compiler executable compatibility string! Result:{:#x}",
            ret
        );
        return ret;
    }

    if size > 0 && comp_str.ends_with('\0') {
        comp_str.pop(); // Trim the null terminator if present
    }
    crate::log_m!(
        crate::vpu::log::LOGM_GRAPH,
        "Compiler executable compatibility string: {}",
        comp_str
    );
    VCL_RESULT_SUCCESS
}

/// The blob the compiler produces (owned buffer + compatibility string).
pub struct CompiledBlob {
    pub bytes: Vec<u8>,
    pub compatibility_string: String,
}

/// compiler.cpp:277-365 getCompilerExecutableAllocation.
fn get_compiler_executable_allocation(
    hw_info: &CompilerHwInfo,
    model_ir: &[u8],
    build_flags: &str,
    blob: &mut Option<CompiledBlob>,
    log: &mut String,
) -> ze_result_t {
    let vcl = Vcl::sym();
    if !vcl.ok() {
        return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    }
    let mut compiler: vcl_compiler_handle_t = std::ptr::null_mut();
    let mut log_handle: vcl_log_handle_t = std::ptr::null_mut();
    let ret = compiler_create(hw_info, &mut compiler, &mut log_handle);
    if ret != ZE_RESULT_SUCCESS {
        log.push_str(&format!(
            "[NPU_DRV] Driver reports a failure from vclCompilerCreate, return code: {}\n",
            ret
        ));
        append_compiler_log(log_handle, log);
        log_e!("Failed to create compiler! Result:{:#x}", ret);
        return ret;
    }

    let options = CString::new(build_flags).unwrap_or_default();
    let exe_desc = vcl_executable_desc_t {
        model_ir_data: model_ir.as_ptr(),
        model_ir_size: model_ir.len() as u64,
        options: options.as_ptr(),
        options_size: build_flags.len() as u64,
    };
    crate::log_m!(
        crate::vpu::log::LOGM_GRAPH,
        "Compiler options: {}",
        build_flags
    );

    let mut graph_buffer: *mut u8 = std::ptr::null_mut();
    let mut graph_size: u64 = 0;
    let mut comp_str = String::new();

    let mut allocator = vcl_allocator2_t {
        allocate: Some(vcl_allocate2),
        deallocate: Some(vcl_deallocate2),
    };

    let compiler_version = *VCL_COMPILER_API_VERSION.lock().unwrap();
    let ret = if (compiler_version.major > 7
        || (compiler_version.major == 7 && compiler_version.minor >= 8))
        && vcl.allocated_executable_create4.is_some()
        && vcl.executable_get_compatibility_string.is_some()
    {
        let create4 = vcl.allocated_executable_create4.unwrap();
        let mut h_exec: vcl_executable_handle_t = std::ptr::null_mut();
        let ret = vcl_to_l0_err(unsafe {
            create4(
                compiler,
                exe_desc,
                &mut allocator,
                &mut graph_buffer,
                &mut graph_size,
                &mut h_exec,
            )
        });
        if ret != ZE_RESULT_SUCCESS {
            log.push_str(&format!(
                "[NPU_DRV] Driver reports a failure from vclAllocatedExecutableCreate4, return code: {}\n",
                ret
            ));
            log_e!("Failed to create compiler executable! Result:{:#x}", ret);
            return ret;
        }

        let vcl_ret = get_compatibility_string(h_exec, &mut comp_str, log);
        let exec_destroy = vcl.executable_destroy.unwrap();
        unsafe { exec_destroy(h_exec) };

        if vcl_ret != VCL_RESULT_SUCCESS {
            unsafe { vcl_deallocate2(&mut allocator, graph_buffer) };
            return vcl_to_l0_err(vcl_ret);
        }
        ret
    } else {
        let create2 = vcl.allocated_executable_create2.unwrap();
        let ret = vcl_to_l0_err(unsafe {
            create2(
                compiler,
                exe_desc,
                &mut allocator,
                &mut graph_buffer,
                &mut graph_size,
            )
        });
        if ret != ZE_RESULT_SUCCESS {
            log.push_str(&format!(
                "[NPU_DRV] Driver reports a failure from vclAllocatedExecutableCreate2, return code: {}\n",
                ret
            ));
            log_e!("Failed to create compiler executable! Result:{:#x}", ret);
            return ret;
        }
        ret
    };

    append_compiler_log(log_handle, log);
    compiler_destroy(compiler);

    if ret == ZE_RESULT_SUCCESS {
        let bytes =
            unsafe { std::slice::from_raw_parts(graph_buffer, graph_size as usize) }.to_vec();
        *blob = Some(CompiledBlob {
            bytes,
            compatibility_string: comp_str,
        });
    }
    ret
}

/// compiler.cpp:367-396 Compiler::getCompiledBlob.
pub fn get_compiled_blob(
    hw_info: &CompilerHwInfo,
    model_ir: &[u8],
    build_flags: &str,
    blob: &mut Option<CompiledBlob>,
    log: &mut String,
) -> ze_result_t {
    let ret = compiler_init(hw_info);
    if ret != ZE_RESULT_SUCCESS {
        return ret;
    }

    if !is_vcl_compiler_api_compatible() {
        log.push_str(&format!(
            "[NPU_DRV] Driver reports VCL Compiler API version mismatch. Expected version: {}.{}\n",
            VCL_COMPILER_VERSION_MAJOR, VCL_COMPILER_VERSION_MINOR
        ));
        return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
    }

    get_compiler_executable_allocation(hw_info, model_ir, build_flags, blob, log)
}

/// compiler.cpp:398-408 Compiler::getCompilerProperties.
pub fn get_compiler_properties(
    hw_info: &CompilerHwInfo,
    properties: &mut vcl_compiler_properties_t,
) -> ze_result_t {
    let ret = compiler_init(hw_info);
    if ret != ZE_RESULT_SUCCESS {
        return ret;
    }
    *properties = COMPILER_PROPERTIES.lock().unwrap().0.clone();
    ZE_RESULT_SUCCESS
}

/// compiler.cpp:410-412 Compiler::getVclCompilerApiVersion.
pub fn get_vcl_compiler_api_version() -> vcl_version_info_t {
    *VCL_COMPILER_API_VERSION.lock().unwrap()
}

/// compiler.cpp:414-478 Compiler::getDecodedProfilingBuffer.
pub fn get_decoded_profiling_buffer(
    hw_info: &CompilerHwInfo,
    profiling_type: u32, // ze_graph_profiling_type_t
    blob: &[u8],
    prof_data: *const u8,
    prof_size: u64,
    p_size: &mut u32,
    p_data: *mut u8,
    log_buffer: &mut String,
) -> ze_result_t {
    let ret = compiler_init(hw_info);
    if ret != ZE_RESULT_SUCCESS {
        log_buffer.push_str(&format!(
            "[NPU_DRV] Failed to initialize compiler for profiling data decoding, return code: {}\n",
            ret
        ));
        return ret;
    }

    if !is_vcl_profiling_api_compatible() {
        log_buffer.push_str(&format!(
            "[NPU_DRV] VCL Profiling API version mismatch. Expected version: {}.{}\n",
            VCL_PROFILING_VERSION_MAJOR, VCL_PROFILING_VERSION_MINOR
        ));
        return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
    }

    let vcl = Vcl::sym();
    let profiling_create = match (vcl.ok(), vcl.profiling_create) {
        (true, Some(f)) => f,
        _ => return ZE_RESULT_ERROR_UNKNOWN,
    };

    let mut profiling_input = vcl_profiling_input_t {
        blob_data: blob.as_ptr(),
        blob_size: blob.len() as u64,
        prof_data,
        prof_size,
    };
    let mut prof_handle: vcl_profiling_handle_t = std::ptr::null_mut();
    let mut log_handle: vcl_log_handle_t = std::ptr::null_mut();

    let ret = vcl_to_l0_err(unsafe {
        profiling_create(&mut profiling_input, &mut prof_handle, &mut log_handle)
    });
    if ret != ZE_RESULT_SUCCESS {
        log_buffer.push_str(&format!(
            "[NPU_DRV] Driver reports a failure from vclProfilingCreate, return code: {}\n",
            ret
        ));
        append_compiler_log(log_handle, log_buffer);
        log_e!("Failed to create profiling in compiler");
        return ret;
    }

    let prof_type = if profiling_type == crate::l0::profiling_data::ZE_GRAPH_PROFILING_TASK_LEVEL {
        VCL_PROFILING_TASK_LEVEL
    } else {
        VCL_PROFILING_LAYER_LEVEL
    };

    let mut prof_output = vcl_profiling_output_t {
        data: std::ptr::null(),
        size: 0,
    };
    let get_decoded = vcl.get_decoded_profiling_buffer.unwrap();
    let ret = vcl_to_l0_err(unsafe { get_decoded(prof_handle, prof_type, &mut prof_output) });
    if ret != ZE_RESULT_SUCCESS {
        log_buffer.push_str(&format!(
            "[NPU_DRV] Driver reports a failure from vclGetDecodedProfilingBuffer, return code: {}\n",
            ret
        ));
        append_compiler_log(log_handle, log_buffer);
        log_e!("Failed to get decoded profiling data in compiler");
        let destroy = vcl.profiling_destroy.unwrap();
        unsafe { destroy(prof_handle) };
        return ret;
    }

    if *p_size == 0 || *p_size as u64 > prof_output.size {
        *p_size = prof_output.size as u32;
    }
    if !p_data.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(prof_output.data, p_data, *p_size as usize);
        }
    }

    let destroy = vcl.profiling_destroy.unwrap();
    unsafe { destroy(prof_handle) };
    ZE_RESULT_SUCCESS
}

/// compiler.cpp:480-505 Compiler::queryNetworkCreate — the compiler handle
/// is created by the caller (QueryNetwork::create owns it, query_network.cpp).
pub fn query_network_create(
    compiler: vcl_compiler_handle_t,
    query_desc: &vcl_query_desc_t,
    query: &mut vcl_query_handle_t,
) -> ze_result_t {
    let vcl = Vcl::sym();
    let f = match (vcl.ok(), vcl.query_network_create) {
        (true, Some(f)) => f,
        _ => return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE,
    };
    vcl_to_l0_err(unsafe { f(compiler, *query_desc, query) })
}

/// compiler.cpp:507-513 Compiler::queryNetwork.
pub fn query_network(
    query: vcl_query_handle_t,
    supported_layers: *mut u8,
    p_size: &mut u64,
) -> ze_result_t {
    let vcl = Vcl::sym();
    let f = match (vcl.ok(), vcl.query_network) {
        (true, Some(f)) => f,
        _ => return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE,
    };
    vcl_to_l0_err(unsafe { f(query, supported_layers, p_size as *mut u64) })
}

/// compiler.cpp:515-520 Compiler::queryNetworkDestroy.
pub fn query_network_destroy(query: vcl_query_handle_t) -> ze_result_t {
    let vcl = Vcl::sym();
    let f = match (vcl.ok(), vcl.query_network_destroy) {
        (true, Some(f)) => f,
        _ => return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE,
    };
    vcl_to_l0_err(unsafe { f(query) })
}

/// compiler.cpp:522-554 Compiler::getSupportedOptions.
pub fn get_supported_options(
    hw_info: &CompilerHwInfo,
    p_size: &mut usize,
    supported_options: *mut u8,
) -> ze_result_t {
    let ret = compiler_init(hw_info);
    if ret != ZE_RESULT_SUCCESS {
        return ret;
    }

    let vcl = Vcl::sym();
    let f = match vcl.get_compiler_supported_options {
        Some(f) => f,
        None => return ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE,
    };

    let mut compiler: vcl_compiler_handle_t = std::ptr::null_mut();
    let mut compiler_log: vcl_log_handle_t = std::ptr::null_mut();
    let ret = compiler_create(hw_info, &mut compiler, &mut compiler_log);
    if ret != ZE_RESULT_SUCCESS {
        log_e!("Failed to create compiler! Result:{:#x}", ret);
        return ret;
    }

    let mut size = *p_size as u64;
    let ret = vcl_to_l0_err(unsafe { f(compiler, supported_options as *mut c_char, &mut size) });
    *p_size = size as usize;
    if ret != ZE_RESULT_SUCCESS {
        log_e!(
            "Failed to call vclGetCompilerSupportedOptions, ret: {:#x}",
            ret
        );
    }
    compiler_destroy(compiler);
    ret
}

/// compiler.cpp:556-585 Compiler::isOptionSupported.
pub fn is_option_supported(
    hw_info: &CompilerHwInfo,
    option: &CStr,
    value: *const c_char,
) -> ze_result_t {
    let ret = compiler_init(hw_info);
    if ret != ZE_RESULT_SUCCESS {
        return ret;
    }

    let vcl = Vcl::sym();
    let f = match vcl.get_compiler_is_option_supported {
        Some(f) => f,
        None => return ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE,
    };

    let mut compiler: vcl_compiler_handle_t = std::ptr::null_mut();
    let mut compiler_log: vcl_log_handle_t = std::ptr::null_mut();
    let ret = compiler_create(hw_info, &mut compiler, &mut compiler_log);
    if ret != ZE_RESULT_SUCCESS {
        log_e!("Failed to create compiler! Result:{:#x}", ret);
        return ret;
    }

    let ret = vcl_to_l0_err(unsafe { f(compiler, option.as_ptr(), value) });
    if ret != ZE_RESULT_SUCCESS && ret != ZE_RESULT_ERROR_UNSUPPORTED_FEATURE {
        log_e!(
            "Failed to call vclGetCompilerIsOptionSupported, ret: {:#x}",
            ret
        );
    }
    compiler_destroy(compiler);
    ret
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcl_result_mapping() {
        // compiler.cpp:62-81 vclToL0Err.
        assert_eq!(vcl_to_l0_err(VCL_RESULT_SUCCESS), ZE_RESULT_SUCCESS);
        assert_eq!(
            vcl_to_l0_err(VCL_RESULT_ERROR_OUT_OF_MEMORY),
            ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY
        );
        assert_eq!(
            vcl_to_l0_err(VCL_RESULT_ERROR_IO),
            ZE_RESULT_ERROR_MODULE_BUILD_FAILURE
        );
        assert_eq!(
            vcl_to_l0_err(VCL_RESULT_ERROR_INVALID_IR),
            ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
        );
        assert_eq!(vcl_to_l0_err(0xdead_beef), ZE_RESULT_ERROR_UNKNOWN);
    }

    #[test]
    fn vcl_layout_pins() {
        // npu_driver_compiler.h struct layouts.
        assert_eq!(std::mem::size_of::<vcl_version_info_t>(), 4);
        assert_eq!(std::mem::size_of::<vcl_device_desc_t>(), 24);
        assert_eq!(std::mem::offset_of!(vcl_device_desc_t, device_id), 8);
        assert_eq!(std::mem::offset_of!(vcl_device_desc_t, revision), 12);
        assert_eq!(std::mem::offset_of!(vcl_device_desc_t, tile_count), 16);
        assert_eq!(std::mem::size_of::<vcl_executable_desc_t>(), 32);
        assert_eq!(std::mem::size_of::<vcl_profiling_input_t>(), 32);
        assert_eq!(std::mem::size_of::<vcl_profiling_output_t>(), 16);
        assert_eq!(std::mem::size_of::<vcl_allocator2_t>(), 16);
    }

    #[test]
    fn set_log_level_matches_cpp() {
        set_log_level("TRACE");
        assert_eq!(
            CID_LOG_LEVEL.load(std::sync::atomic::Ordering::Relaxed),
            VCL_LOG_TRACE
        );
        set_log_level("bogus");
        assert_eq!(
            CID_LOG_LEVEL.load(std::sync::atomic::Ordering::Relaxed),
            VCL_LOG_NONE
        );
    }
}
