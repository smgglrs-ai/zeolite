//! level_zero_driver/source/memory.cpp + api/ze_memory.cpp +
//! api/ze_context.cpp (+ the context-npu ext api/ext/ze_context.cpp) —
//! the L0 memory surface (1:1).

use std::ffi::c_void;

use crate::l0::context::Context;
use crate::l0::handles::*;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::{BoType, Location};
use crate::vpu::log::LOGM_CONTEXT;

/// api/ze_memory.cpp:31-41 flagToBufferObjectType — the CachedDma default
/// validated on hardware in Stage 3.
pub fn flag_to_buffer_object_type(flag: ze_host_mem_alloc_flags_t) -> BoType {
    match flag {
        ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED => BoType::CACHED_DMA,
        ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED => BoType::UNCACHED_DMA,
        ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED => BoType::WRITE_COMBINE_DMA,
        _ => BoType::CACHED_DMA,
    }
}

/// api/ze_memory.cpp:25-29 — READ_ONLY and BIAS_WRITE_COMBINED are
/// mutually exclusive per spec.
fn is_valid_host_mem_alloc_flags(flags: ze_host_mem_alloc_flags_t) -> bool {
    let mutually_exclusive =
        ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY | ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED;
    (flags & mutually_exclusive) != mutually_exclusive
}

impl Context {
    /// source/memory.cpp:25-59 checkMemInputs.
    pub fn check_mem_inputs(
        &self,
        location: Location,
        size: usize,
        alignment: usize,
        ptr: *mut *mut c_void,
    ) -> ze_result_t {
        match location {
            Location::ExternalHost | Location::ExternalDevice | Location::ExternalShared => {
                // memory.cpp:33-34
                if !self
                    .get_device_context()
                    .get_device_capabilities()
                    .prime_buffers_capability
                {
                    return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
                }
            }
            _ => {}
        }

        if ptr.is_null() {
            log_e!("Invalid pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        if size == 0 {
            log_e!("Invalid size value");
            return ZE_RESULT_ERROR_UNSUPPORTED_SIZE;
        }

        // memory.cpp:50-53 — alignment must be a power of 2 (the value
        // itself is unused by the VPU implementation).
        if alignment & alignment.wrapping_sub(1) != 0 {
            return ZE_RESULT_ERROR_UNSUPPORTED_ALIGNMENT;
        }

        if self.get_driver_handle().is_null() {
            return ZE_RESULT_ERROR_UNINITIALIZED;
        }

        ZE_RESULT_SUCCESS
    }

    /// source/memory.cpp:61-78 allocMemory.
    pub fn alloc_memory(
        &self,
        size: usize,
        alignment: usize,
        ptr: *mut *mut c_void,
        location: Location,
        ty: BoType,
    ) -> ze_result_t {
        let ret = self.check_mem_inputs(location, size, alignment, ptr);
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        unsafe {
            *ptr = self
                .get_device_context()
                .create_mem_alloc(size, ty, location)
        };
        if unsafe { *ptr }.is_null() {
            log_e!("Failed to allocate device memory");
            return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        ZE_RESULT_SUCCESS
    }

    /// source/memory.cpp:80-91 importMemory (prime fd).
    pub fn import_memory(&self, location: Location, fd: i32, ptr: *mut *mut c_void) -> ze_result_t {
        if !self
            .get_device_context()
            .get_device_capabilities()
            .prime_buffers_capability
        {
            return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
        }
        let bo = match self.get_device_context().import_buffer_object(location, fd) {
            Some(bo) => bo,
            None => {
                log_e!("Failed to import buffer");
                return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        };
        unsafe { *ptr = bo.get_base_pointer() as *mut c_void };
        ZE_RESULT_SUCCESS
    }

    /// source/memory.cpp:93-125 importUserPtr.
    pub fn import_user_ptr(
        &self,
        user_ptr: *mut c_void,
        size: usize,
        flags: ze_host_mem_alloc_flags_t,
        ptr: *mut *mut c_void,
    ) -> ze_result_t {
        if user_ptr.is_null() || ptr.is_null() {
            log_e!("Passed nullptr as argument");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if size == 0 {
            log_e!("Invalid size value");
            return ZE_RESULT_ERROR_UNSUPPORTED_SIZE;
        }
        if !self
            .get_device_context()
            .get_device_capabilities()
            .user_ptr_capability
        {
            log_e!("Standard allocation import is not supported");
            return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
        }

        if self
            .get_device_context()
            .find_buffer_object(user_ptr)
            .is_some()
        {
            log_e!("Pointer {:p} has already been imported", user_ptr);
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }

        // memory.cpp:114-116 — BIAS_WRITE_COMBINED is kept as a legacy way
        // to request read-only, for backward compatibility.
        let is_read_only = flags
            & (ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY | ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED)
            != 0;
        let bo = self
            .get_device_context()
            .create_tracked_buffer_object_from_user_ptr(user_ptr, size, is_read_only);
        let bo = match bo {
            Some(bo) => bo,
            None => {
                log_e!("Failed to create buffer object from user pointer");
                return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        };
        let _ = bo;

        unsafe { *ptr = user_ptr };
        ZE_RESULT_SUCCESS
    }

    /// source/memory.cpp:127-132 freeMem.
    pub fn free_mem(&self, ptr: *mut c_void) -> ze_result_t {
        if !self.get_device_context().free_mem_alloc_by_ptr(ptr) {
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        ZE_RESULT_SUCCESS
    }

    /// source/memory.cpp:134-190 getMemAllocProperties.
    pub fn get_mem_alloc_properties(
        &self,
        ptr: *const c_void,
        p_mem_alloc_properties: *mut ze_memory_allocation_properties_t,
        _ph_device: *mut ze_device_handle_t,
    ) -> ze_result_t {
        if ptr.is_null() || p_mem_alloc_properties.is_null() {
            log_e!("Passed nullptr as argument");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        let bo = match self.get_device_context().find_buffer_object(ptr) {
            Some(bo) => bo,
            None => {
                log_m!(
                    LOGM_CONTEXT,
                    "Pointer {:p} has not been allocated by Context",
                    ptr
                );
                return ZE_RESULT_ERROR_NOT_AVAILABLE;
            }
        };

        unsafe {
            let p = &mut *p_mem_alloc_properties;
            p.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;

            // memory.cpp:150-172 location → memory type
            p.type_ = match bo.get_location() {
                Location::Device | Location::ExternalDevice => ZE_MEMORY_TYPE_DEVICE,
                Location::Host | Location::ExternalHost => ZE_MEMORY_TYPE_HOST,
                Location::UserPtr => {
                    // memory.cpp:159-165 — HOST_IMPORTED only for apps
                    // declaring API >= 1.18.
                    if crate::l0::driver::get_instance()
                        .lock()
                        .unwrap()
                        .get_app_api_version_hint()
                        >= ZE_API_VERSION_1_18
                    {
                        ZE_MEMORY_TYPE_HOST_IMPORTED
                    } else {
                        ZE_MEMORY_TYPE_HOST
                    }
                }
                Location::Shared | Location::ExternalShared => ZE_MEMORY_TYPE_SHARED,
                _ => ZE_MEMORY_TYPE_UNKNOWN,
            };

            p.id = bo.get_id();
            p.pageSize = self.get_device_context().get_driver_api().get_page_size() as usize;

            // memory.cpp:177-188 — external-memory export fd in pNext.
            if !p.pNext.is_null()
                && ((p.pNext as usize)
                    & (std::mem::align_of::<ze_external_memory_export_fd_t>() - 1))
                    == 0
            {
                let ext = &mut *(p.pNext as *mut ze_external_memory_export_fd_t);
                if ext.stype == ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD
                    && ext.flags == ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF
                {
                    if !bo.export_to_fd(&mut ext.fd) {
                        return ZE_RESULT_ERROR_NOT_AVAILABLE;
                    }
                }
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// source/memory.cpp:192-213 getMemAddressRange.
    pub fn get_mem_address_range(
        &self,
        ptr: *const c_void,
        base_ptr: *mut *mut c_void,
        p_size: *mut usize,
    ) -> ze_result_t {
        if ptr.is_null() {
            log_e!("Passed nullptr as argument");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        let bo = match self.get_device_context().find_buffer_object(ptr) {
            Some(bo) => bo,
            None => {
                log_m!(
                    LOGM_CONTEXT,
                    "Pointer {:p} has not been allocated by Context",
                    ptr
                );
                return ZE_RESULT_ERROR_ADDRESS_NOT_FOUND;
            }
        };

        if !base_ptr.is_null() {
            // memory.cpp:205 — the VPU address, not the CPU base.
            unsafe { *base_ptr = bo.get_vpu_addr() as *mut c_void };
        }
        if !p_size.is_null() {
            unsafe { *p_size = bo.get_alloc_size() };
        }
        ZE_RESULT_SUCCESS
    }
}

// ---------------------------------------------------------------------------
// api/ze_memory.cpp — the L0 entry points
// ---------------------------------------------------------------------------

/// api/ze_memory.cpp:43-117 zeMemAllocShared.
pub unsafe extern "C" fn ze_mem_alloc_shared(
    h_context: ze_context_handle_t,
    device_desc: *const ze_device_mem_alloc_desc_t,
    host_desc: *const ze_host_mem_alloc_desc_t,
    size: usize,
    alignment: usize,
    _h_device: ze_device_handle_t,
    pptr: *mut *mut c_void,
) -> ze_result_t {
    let mut extended_alloc_type: u32 = ZE_STRUCTURE_TYPE_FORCE_UINT32;

    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if device_desc.is_null()
        || host_desc.is_null()
        || (!(*device_desc).pNext.is_null()
            && ((*device_desc).pNext as usize) & (std::mem::align_of::<u32>() - 1) != 0)
    {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    if !(*device_desc).pNext.is_null() {
        extended_alloc_type = *((*device_desc).pNext as *const u32);
    }

    let context = from_handle::<Context>(h_context).expect("bad context handle");

    match extended_alloc_type {
        ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC => {
            let ext = &*((*device_desc).pNext as *const ze_external_memory_export_desc_t);
            if ext.flags == ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF {
                return context.alloc_memory(
                    size,
                    alignment,
                    pptr,
                    Location::ExternalShared,
                    flag_to_buffer_object_type((*host_desc).flags),
                );
            }
            ZE_RESULT_ERROR_INVALID_ENUMERATION
        }
        ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD => {
            let imp = &*((*device_desc).pNext as *const ze_external_memory_import_fd_t);
            if imp.flags == ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF {
                return context.import_memory(Location::ExternalShared, imp.fd, pptr);
            }
            ZE_RESULT_ERROR_INVALID_ENUMERATION
        }
        _ => context.alloc_memory(
            size,
            alignment,
            pptr,
            Location::Shared,
            flag_to_buffer_object_type((*host_desc).flags),
        ),
    }
}

/// api/ze_memory.cpp:119-192 zeMemAllocDevice.
pub unsafe extern "C" fn ze_mem_alloc_device(
    h_context: ze_context_handle_t,
    device_desc: *const ze_device_mem_alloc_desc_t,
    size: usize,
    alignment: usize,
    _h_device: ze_device_handle_t,
    pptr: *mut *mut c_void,
) -> ze_result_t {
    let mut extended_alloc_type: u32 = ZE_STRUCTURE_TYPE_FORCE_UINT32;

    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if device_desc.is_null()
        || (!(*device_desc).pNext.is_null()
            && ((*device_desc).pNext as usize) & (std::mem::align_of::<u32>() - 1) != 0)
    {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    if !(*device_desc).pNext.is_null() {
        extended_alloc_type = *((*device_desc).pNext as *const u32);
    }

    let context = from_handle::<Context>(h_context).expect("bad context handle");

    match extended_alloc_type {
        ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC => {
            let ext = &*((*device_desc).pNext as *const ze_external_memory_export_desc_t);
            if ext.flags == ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF {
                return context.alloc_memory(
                    size,
                    alignment,
                    pptr,
                    Location::ExternalDevice,
                    BoType::WRITE_COMBINE_DMA,
                );
            }
            ZE_RESULT_ERROR_INVALID_ENUMERATION
        }
        ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD => {
            let imp = &*((*device_desc).pNext as *const ze_external_memory_import_fd_t);
            if imp.flags == ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF {
                return context.import_memory(Location::ExternalDevice, imp.fd, pptr);
            }
            ZE_RESULT_ERROR_INVALID_ENUMERATION
        }
        _ => context.alloc_memory(
            size,
            alignment,
            pptr,
            Location::Device,
            BoType::WRITE_COMBINE_DMA,
        ),
    }
}

/// api/ze_memory.cpp:194-283 zeMemAllocHost.
pub unsafe extern "C" fn ze_mem_alloc_host(
    h_context: ze_context_handle_t,
    host_desc: *const ze_host_mem_alloc_desc_t,
    size: usize,
    alignment: usize,
    pptr: *mut *mut c_void,
) -> ze_result_t {
    let mut extended_alloc_type: u32 = ZE_STRUCTURE_TYPE_FORCE_UINT32;

    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if host_desc.is_null()
        || (!(*host_desc).pNext.is_null()
            && ((*host_desc).pNext as usize) & (std::mem::align_of::<u32>() - 1) != 0)
    {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    if !(*host_desc).pNext.is_null() {
        extended_alloc_type = *((*host_desc).pNext as *const u32);
    }

    let context = from_handle::<Context>(h_context).expect("bad context handle");

    match extended_alloc_type {
        ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC => {
            let ext = &*((*host_desc).pNext as *const ze_external_memory_export_desc_t);
            if ext.flags == ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF {
                return context.alloc_memory(
                    size,
                    alignment,
                    pptr,
                    Location::ExternalHost,
                    flag_to_buffer_object_type((*host_desc).flags),
                );
            }
            ZE_RESULT_ERROR_INVALID_ENUMERATION
        }
        ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD => {
            let imp = &*((*host_desc).pNext as *const ze_external_memory_import_fd_t);
            if imp.flags == ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF {
                return context.import_memory(Location::ExternalHost, imp.fd, pptr);
            }
            ZE_RESULT_ERROR_INVALID_ENUMERATION
        }
        ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC => {
            let imp = &*((*host_desc).pNext as *const ze_external_memmap_sysmem_ext_desc_t);
            if !is_valid_host_mem_alloc_flags((*host_desc).flags) {
                return ZE_RESULT_ERROR_INVALID_ENUMERATION;
            }
            context.import_user_ptr(imp.pSystemMemory, imp.size, (*host_desc).flags, pptr)
        }
        _ => context.alloc_memory(
            size,
            alignment,
            pptr,
            Location::Host,
            flag_to_buffer_object_type((*host_desc).flags),
        ),
    }
}

/// api/ze_memory.cpp:285-298 zeMemFree.
pub unsafe extern "C" fn ze_mem_free(
    h_context: ze_context_handle_t,
    ptr: *mut c_void,
) -> ze_result_t {
    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Context>(h_context)
        .expect("bad context handle")
        .free_mem(ptr)
}

/// api/ze_memory.cpp:300-318 zeMemGetAllocProperties.
pub unsafe extern "C" fn ze_mem_get_alloc_properties(
    h_context: ze_context_handle_t,
    ptr: *const c_void,
    p_mem_alloc_properties: *mut ze_memory_allocation_properties_t,
    ph_device: *mut ze_device_handle_t,
) -> ze_result_t {
    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Context>(h_context)
        .expect("bad context handle")
        .get_mem_alloc_properties(ptr, p_mem_alloc_properties, ph_device)
}

/// api/ze_memory.cpp:320-335 zeMemGetAddressRange.
pub unsafe extern "C" fn ze_mem_get_address_range(
    h_context: ze_context_handle_t,
    ptr: *const c_void,
    p_base: *mut *mut c_void,
    p_size: *mut usize,
) -> ze_result_t {
    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Context>(h_context)
        .expect("bad context handle")
        .get_mem_address_range(ptr, p_base, p_size)
}

/// api/ze_memory.cpp:337-344 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_mem_get_ipc_handle(
    _h_context: ze_context_handle_t,
    _ptr: *const c_void,
    _p_ipc_handle: *mut c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_memory.cpp:346-356 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_mem_open_ipc_handle(
    _h_context: ze_context_handle_t,
    _h_device: ze_device_handle_t,
    _handle: *const c_void,
    _flags: u32,
    _pptr: *mut *mut c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_memory.cpp:358-364 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_mem_close_ipc_handle(
    _h_context: ze_context_handle_t,
    _ptr: *const c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

// ---------------------------------------------------------------------------
// api/ze_context.cpp — the context entry points
// ---------------------------------------------------------------------------

/// api/ze_context.cpp:21-36 zeContextCreate.
pub unsafe extern "C" fn ze_context_create(
    h_driver: ze_driver_handle_t,
    desc: *const ze_context_desc_t,
    ph_context: *mut ze_context_handle_t,
) -> ze_result_t {
    if h_driver.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<crate::l0::driver::DriverHandle>(h_driver)
        .expect("bad driver handle")
        .create_context(desc, ph_context)
}

/// api/ze_context.cpp:38-51 zeContextDestroy — `delete this` (context.cpp:41-45).
pub unsafe extern "C" fn ze_context_destroy(h_context: ze_context_handle_t) -> ze_result_t {
    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    let mut context = Box::from_raw(h_context as *mut Context);
    let ret = context.destroy();
    drop(context);
    ret
}

/// api/ze_context.cpp:53-66 zeContextGetStatus.
pub unsafe extern "C" fn ze_context_get_status(h_context: ze_context_handle_t) -> ze_result_t {
    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Context>(h_context)
        .expect("bad context handle")
        .get_status()
}

/// api/ze_context.cpp:160-166 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_context_system_barrier(
    _h_context: ze_context_handle_t,
    _h_device: ze_device_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_context.cpp:168-188 zeContextMakeMemoryResident.
pub unsafe extern "C" fn ze_context_make_memory_resident(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    ptr: *mut c_void,
    size: usize,
) -> ze_result_t {
    if h_context.is_null() || h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if ptr.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    from_handle::<Context>(h_context)
        .expect("bad context handle")
        .make_memory_resident(ptr, size)
}

/// api/ze_context.cpp:190-210 zeContextEvictMemory.
pub unsafe extern "C" fn ze_context_evict_memory(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    ptr: *mut c_void,
    size: usize,
) -> ze_result_t {
    if h_context.is_null() || h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if ptr.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    from_handle::<Context>(h_context)
        .expect("bad context handle")
        .evict_memory(ptr, size)
}

/// api/ze_context.cpp:212-220 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_context_make_image_resident(
    _h_context: ze_context_handle_t,
    _h_device: ze_device_handle_t,
    _h_image: ze_image_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_context.cpp:222-230 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_context_evict_image(
    _h_context: ze_context_handle_t,
    _h_device: ze_device_handle_t,
    _h_image: ze_image_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

// ---------------------------------------------------------------------------
// api/ze_context.cpp:68-158 — the virtual/physical mem stubs (all
// unsupported in the C++ too)
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn ze_virtual_mem_reserve(
    _h_context: ze_context_handle_t,
    _p_start: *const c_void,
    _size: usize,
    _pptr: *mut *mut c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_virtual_mem_free(
    _h_context: ze_context_handle_t,
    _ptr: *const c_void,
    _size: usize,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_virtual_mem_query_page_size(
    _h_context: ze_context_handle_t,
    _h_device: ze_device_handle_t,
    _size: usize,
    _pagesize: *mut usize,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_physical_mem_create(
    _h_context: ze_context_handle_t,
    _h_device: ze_device_handle_t,
    _desc: *mut c_void,
    _ph_physical_memory: *mut ze_physical_mem_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_physical_mem_destroy(
    _h_context: ze_context_handle_t,
    _h_physical_memory: ze_physical_mem_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_virtual_mem_map(
    _h_context: ze_context_handle_t,
    _ptr: *const c_void,
    _size: usize,
    _h_physical_memory: ze_physical_mem_handle_t,
    _offset: usize,
    _access: u32,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_virtual_mem_unmap(
    _h_context: ze_context_handle_t,
    _ptr: *const c_void,
    _size: usize,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_virtual_mem_set_access_attribute(
    _h_context: ze_context_handle_t,
    _ptr: *const c_void,
    _size: usize,
    _access: u32,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_virtual_mem_get_access_attribute(
    _h_context: ze_context_handle_t,
    _ptr: *const c_void,
    _size: usize,
    _access: *mut u32,
    _out_size: *mut usize,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

// ---------------------------------------------------------------------------
// api/ext/ze_context.cpp — the context-npu extension entry points (the
// loader translateHandle step is loader-side and does not apply when the
// driver is called directly)
// ---------------------------------------------------------------------------

/// api/ext/ze_context.cpp:13-35 zeContextSetProperties.
pub unsafe extern "C" fn ze_context_set_properties(
    h_context: ze_context_handle_t,
    p_context_properties: *mut ze_context_properties_npu_ext_t,
) -> ze_result_t {
    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if p_context_properties.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    from_handle::<Context>(h_context)
        .expect("bad context handle")
        .set_properties(&*p_context_properties)
}

/// api/ext/ze_context.cpp:37-55 zeContextReleaseMemory.
pub unsafe extern "C" fn ze_context_release_memory(h_context: ze_context_handle_t) -> ze_result_t {
    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Context>(h_context)
        .expect("bad context handle")
        .release_memory()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flagToBufferObjectType truth table (ze_memory.cpp:31-41).
    #[test]
    fn flag_to_buffer_object_type_table() {
        assert_eq!(
            flag_to_buffer_object_type(ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED).bits(),
            BoType::CACHED_DMA.bits()
        );
        assert_eq!(
            flag_to_buffer_object_type(ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED).bits(),
            BoType::UNCACHED_DMA.bits()
        );
        assert_eq!(
            flag_to_buffer_object_type(ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED).bits(),
            BoType::WRITE_COMBINE_DMA.bits()
        );
        // The fallthrough default (ze_memory.cpp:40)
        assert_eq!(
            flag_to_buffer_object_type(0).bits(),
            BoType::CACHED_DMA.bits()
        );
        assert_eq!(
            flag_to_buffer_object_type(0xffff_ffff).bits(),
            BoType::CACHED_DMA.bits()
        );
        // ze_memory.cpp:25-29 mutual exclusion
        assert!(is_valid_host_mem_alloc_flags(0));
        assert!(is_valid_host_mem_alloc_flags(
            ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY
        ));
        assert!(is_valid_host_mem_alloc_flags(
            ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED
        ));
        assert!(!is_valid_host_mem_alloc_flags(
            ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY | ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED
        ));
    }
}
