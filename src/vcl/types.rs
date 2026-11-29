//! npu_driver_compiler.h — the C ABI declarations, C-compatible reprs
//! (npu_driver_compiler.h:37-330). Every struct gets a Rust layout test
//! (TRANSLATION_PLAN rule 3).

#![allow(non_camel_case_types)]

/// npu_driver_compiler.h:31-34
pub const VCL_COMPILER_VERSION_MAJOR: u16 = 7;
pub const VCL_COMPILER_VERSION_MINOR: u16 = 10;
pub const VCL_PROFILING_VERSION_MAJOR: u16 = 2;
pub const VCL_PROFILING_VERSION_MINOR: u16 = 0;

/// npu_driver_compiler.h:67
pub type vcl_compiler_handle_t = *mut core::ffi::c_void;
/// npu_driver_compiler.h:71
pub type vcl_executable_handle_t = *mut core::ffi::c_void;
/// npu_driver_compiler.h:75
pub type vcl_profiling_handle_t = *mut core::ffi::c_void;
/// npu_driver_compiler.h:80
pub type vcl_query_handle_t = *mut core::ffi::c_void;
/// npu_driver_compiler.h:82
pub type vcl_log_handle_t = *mut core::ffi::c_void;

/// npu_driver_compiler.h:89-94
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum vcl_profiling_request_type_t {
    VCL_PROFILING_LAYER_LEVEL = 0x1,
    VCL_PROFILING_TASK_LEVEL = 0x2,
    VCL_PROFILING_RAW = 0x3,
    VCL_PROFILING_FORCE_UINT32 = 0x7fff_ffff,
}

pub use vcl_profiling_request_type_t::*;

/// npu_driver_compiler.h:99-102
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct vcl_version_info_t {
    pub major: u16,
    pub minor: u16,
}

/// npu_driver_compiler.h:107-117
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum vcl_result_t {
    VCL_RESULT_SUCCESS = 0,
    VCL_RESULT_ERROR_OUT_OF_MEMORY = 0x7000_0002,
    VCL_RESULT_ERROR_UNSUPPORTED_FEATURE = 0x7800_0003,
    VCL_RESULT_ERROR_INVALID_ARGUMENT = 0x7800_0004,
    VCL_RESULT_ERROR_INVALID_NULL_HANDLE = 0x7800_0005,
    VCL_RESULT_ERROR_IO = 0x7800_0006,
    VCL_RESULT_ERROR_INVALID_IR = 0x7800_0007,
    VCL_RESULT_ERROR_UNKNOWN = 0x7fff_fffe,
}

pub use vcl_result_t::*;

/// npu_driver_compiler.h:122-126
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_compiler_properties_t {
    pub id: *const core::ffi::c_char,
    pub version: vcl_version_info_t,
    pub supported_opsets: u32,
}

/// npu_driver_compiler.h:131-134
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_profiling_properties_t {
    pub version: vcl_version_info_t,
}

/// npu_driver_compiler.h:143-152. NOTE: over the C ABI an enum is an int
/// and callers CAN pass out-of-range values (the bridge validates); the
/// field type in vcl_compiler_desc_t is therefore the raw i32, with this
/// typed enum + from_i32 for the valid range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum vcl_log_level_t {
    VCL_LOG_NONE = 0,
    VCL_LOG_ERROR = 1,
    VCL_LOG_WARNING = 2,
    VCL_LOG_INFO = 3,
    VCL_LOG_DEBUG = 4,
    VCL_LOG_TRACE = 5,
}

pub use vcl_log_level_t::*;

impl vcl_log_level_t {
    pub fn from_i32(v: i32) -> Option<vcl_log_level_t> {
        match v {
            0 => Some(VCL_LOG_NONE),
            1 => Some(VCL_LOG_ERROR),
            2 => Some(VCL_LOG_WARNING),
            3 => Some(VCL_LOG_INFO),
            4 => Some(VCL_LOG_DEBUG),
            5 => Some(VCL_LOG_TRACE),
            _ => None,
        }
    }
}

/// npu_driver_compiler.h:162-167
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_device_desc_t {
    pub size: u64,
    pub device_id: u32,
    pub revision: u16,
    pub tile_count: u32,
}

/// npu_driver_compiler.h:174-178
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_compiler_desc_t {
    pub version: vcl_version_info_t,
    /// vcl_log_level_t as the raw int (C enums are ints over the ABI)
    pub debug_level: i32,
}

/// npu_driver_compiler.h:191-198
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_executable_desc_t {
    pub model_ir_data: *const u8,
    pub model_ir_size: u64,
    pub options: *const core::ffi::c_char,
    pub options_size: u64,
}

/// npu_driver_compiler.h:210-217
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_query_desc_t {
    pub model_ir_data: *const u8,
    pub model_ir_size: u64,
    pub options: *const core::ffi::c_char,
    pub options_size: u64,
}

/// npu_driver_compiler.h:224-229
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_profiling_input_t {
    pub blob_data: *const u8,
    pub blob_size: u64,
    pub prof_data: *const u8,
    pub prof_size: u64,
}

/// npu_driver_compiler.h:234-237
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_profiling_output_t {
    pub data: *const u8,
    pub size: u64,
}

/// npu_driver_compiler.h:247-250 — the user-provided allocator vtable.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct vcl_allocator2_t {
    pub allocate: Option<unsafe extern "C" fn(*mut vcl_allocator2_t, u64) -> *mut u8>,
    pub deallocate: Option<unsafe extern "C" fn(*mut vcl_allocator2_t, *mut u8)>,
}

/// vcl_compiler.hpp — the C++ BlobAllocator interface (vcl_bridge.cpp:25-40
/// VCLBlobAllocator adapts vcl_allocator2_t onto it).
pub trait BlobAllocator {
    fn allocate(&mut self, size: u64) -> *mut u8;
    fn deallocate(&mut self, ptr: *mut u8);
}

/// vcl_bridge.cpp:25-40
pub struct VclBlobAllocator {
    pub allocator: *mut vcl_allocator2_t,
}

unsafe impl Send for VclBlobAllocator {}

impl BlobAllocator for VclBlobAllocator {
    fn allocate(&mut self, size: u64) -> *mut u8 {
        unsafe { ((*self.allocator).allocate.unwrap())(self.allocator, size) }
    }
    fn deallocate(&mut self, ptr: *mut u8) {
        unsafe { ((*self.allocator).deallocate.unwrap())(self.allocator, ptr) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_layouts() {
        // TRANSLATION_PLAN rule 3: pin every C layout
        assert_eq!(std::mem::size_of::<vcl_version_info_t>(), 4);
        assert_eq!(std::mem::size_of::<vcl_device_desc_t>(), 24); // 8+4+2(+2 pad)+4
        assert_eq!(std::mem::size_of::<vcl_compiler_desc_t>(), 8);
        assert_eq!(std::mem::size_of::<vcl_executable_desc_t>(), 32);
        assert_eq!(std::mem::size_of::<vcl_query_desc_t>(), 32);
        assert_eq!(std::mem::size_of::<vcl_profiling_input_t>(), 32);
        assert_eq!(std::mem::size_of::<vcl_profiling_output_t>(), 16);
        assert_eq!(std::mem::size_of::<vcl_compiler_properties_t>(), 16);
        assert_eq!(std::mem::size_of::<vcl_profiling_properties_t>(), 4);
        assert_eq!(std::mem::size_of::<vcl_allocator2_t>(), 16);
    }

    #[test]
    fn result_codes() {
        assert_eq!(VCL_RESULT_SUCCESS as u32, 0);
        assert_eq!(VCL_RESULT_ERROR_OUT_OF_MEMORY as u32, 0x7000_0002);
        assert_eq!(VCL_RESULT_ERROR_INVALID_IR as u32, 0x7800_0007);
        assert_eq!(VCL_RESULT_ERROR_UNKNOWN as u32, 0x7fff_fffe);
    }

    #[test]
    fn versions() {
        assert_eq!(VCL_COMPILER_VERSION_MAJOR, 7);
        assert_eq!(VCL_COMPILER_VERSION_MINOR, 10);
        assert_eq!(VCL_PROFILING_VERSION_MAJOR, 2);
        assert_eq!(VCL_PROFILING_VERSION_MINOR, 0);
    }
}
