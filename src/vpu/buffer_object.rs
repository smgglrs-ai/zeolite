//! VPUBufferObject, translated 1:1 from
//! vpu_driver/source/memory/vpu_buffer_object.{hpp,cpp} (204 + 273 lines).
//!
//! Ownership: C++ shared_ptr<VPUBufferObject> -> Arc<VpuBufferObject>, and
//! the `const VPUDriverApi &drvApi` member (hpp:193) -> Arc<VpuDriverApi> so
//! Drop can unmap/close exactly like the C++ destructor (cpp:50-64) without
//! lifetime plumbing through the context (Stage 3 owns the context).
//!
//! The npuMemoryBufferCounter / npuMemoryAllocatedByteCounter perfetto
//! metrics (cpp:45-47, 56-59) are tracing hooks (Stage 6) and are not
//! translated yet.

#![allow(dead_code)]

use std::os::raw::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::log_e;
use crate::uapi::*;
use crate::vpu::driver_api::VpuDriverApi;

/// vpu_buffer_object.hpp:21-38 enum class Type — exact DRM_IVPU_BO_* flag
/// combinations; kept as a plain u32 newtype because the driver does
/// bitwise arithmetic on these values (e.g. cpp:157, hpp:175-188).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BoType(pub u32);

impl BoType {
    pub const CACHED_FW: BoType = BoType(DRM_IVPU_BO_CACHED | DRM_IVPU_BO_MAPPABLE);
    pub const CACHED_SHAVE: BoType =
        BoType(DRM_IVPU_BO_CACHED | DRM_IVPU_BO_MAPPABLE | DRM_IVPU_BO_HIGH_MEM);
    pub const CACHED_DMA: BoType =
        BoType(DRM_IVPU_BO_CACHED | DRM_IVPU_BO_MAPPABLE | DRM_IVPU_BO_DMA_MEM);
    pub const CACHED_DMA_UNMAPPABLE: BoType = BoType(DRM_IVPU_BO_CACHED | DRM_IVPU_BO_DMA_MEM);
    pub const CACHED_DMA_UNMAPPABLE_READ_ONLY: BoType =
        BoType(DRM_IVPU_BO_CACHED | DRM_IVPU_BO_DMA_MEM | DRM_IVPU_BO_READ_ONLY);
    pub const UNCACHED_FW: BoType = BoType(DRM_IVPU_BO_UNCACHED);
    pub const UNCACHED_SHAVE: BoType = BoType(DRM_IVPU_BO_UNCACHED | DRM_IVPU_BO_HIGH_MEM);
    pub const UNCACHED_DMA: BoType = BoType(DRM_IVPU_BO_UNCACHED | DRM_IVPU_BO_DMA_MEM);
    pub const WRITE_COMBINE_FW: BoType = BoType(DRM_IVPU_BO_WC | DRM_IVPU_BO_MAPPABLE);
    pub const WRITE_COMBINE_FW_UNMAPPABLE: BoType = BoType(DRM_IVPU_BO_WC);
    pub const WRITE_COMBINE_SHAVE: BoType =
        BoType(DRM_IVPU_BO_WC | DRM_IVPU_BO_MAPPABLE | DRM_IVPU_BO_HIGH_MEM);
    pub const WRITE_COMBINE_SHAVE_UNMAPPABLE: BoType =
        BoType(DRM_IVPU_BO_WC | DRM_IVPU_BO_HIGH_MEM);
    pub const WRITE_COMBINE_DMA: BoType =
        BoType(DRM_IVPU_BO_WC | DRM_IVPU_BO_MAPPABLE | DRM_IVPU_BO_DMA_MEM);
    pub const WRITE_COMBINE_DMA_UNMAPPABLE: BoType = BoType(DRM_IVPU_BO_WC | DRM_IVPU_BO_DMA_MEM);
    pub const IMPORTED_MEMORY: BoType = BoType(0);

    pub fn bits(self) -> u32 {
        self.0
    }
}

impl std::ops::BitOr for BoType {
    type Output = BoType;
    fn bitor(self, rhs: BoType) -> BoType {
        BoType(self.0 | rhs.0)
    }
}

/// vpu_buffer_object.hpp:39 — `const uint32_t externalMemMask = 0x8000;`
pub const EXTERNAL_MEM_MASK: u32 = 0x8000;

/// vpu_buffer_object.hpp:40-49 enum class Location.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Location {
    Internal = 0x1,
    Host = 0x2,
    Device = 0x4,
    Shared = 0x8,
    ExternalHost = 0x8002,
    ExternalDevice = 0x8004,
    ExternalShared = 0x8008,
    UserPtr = 0x10000,
}

impl Location {
    pub fn bits(self) -> u32 {
        self as u32
    }
}

pub struct VpuBufferObject {
    drv_api: Arc<VpuDriverApi>,
    /// Cell because the C++ allowDeleteExternalHandle (hpp:89-103) mutates
    /// the location through a shared_ptr<VPUBufferObject> (called from
    /// vpu_device_context.cpp:118 on a BO the map handed out).
    location: std::cell::Cell<Location>,
    bo_type: BoType,
    base_ptr: *mut u8,
    alloc_size: usize,
    aligned_size: u64,
    vpu_addr: u64,
    handle: u32,
    id: u64,
}

// The BO is a raw-mapping owner; the mapping is only dereferenced through
// the (single-threaded, engine-owned) context. Send+Sync matches the C++
// shared_ptr passing across threads.
unsafe impl Send for VpuBufferObject {}
unsafe impl Sync for VpuBufferObject {}

impl VpuBufferObject {
    /// vpu_buffer_object.cpp:24-48 VPUBufferObject ctor — assigns a
    /// monotonically increasing id.
    #[allow(clippy::too_many_arguments)]
    fn new(
        drv_api: Arc<VpuDriverApi>,
        location: Location,
        bo_type: BoType,
        base_ptr: *mut c_void,
        alloc_size: usize,
        aligned_size: u64,
        handle: u32,
        vpu_addr: u64,
    ) -> VpuBufferObject {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        // vpu_buffer_object.cpp:44-47 — track only non-external memory
        // (isExternalMemory: location & externalMemMask, cpp:66-68).
        if (location.bits() & EXTERNAL_MEM_MASK) == 0 {
            crate::vpu::trace::perfetto::NPU_MEMORY_BUFFER_COUNTER.add(1);
            crate::vpu::trace::perfetto::NPU_MEMORY_ALLOCATED_BYTE_COUNTER
                .add(aligned_size as usize);
        }
        VpuBufferObject {
            drv_api,
            location: std::cell::Cell::new(location),
            bo_type,
            base_ptr: base_ptr as *mut u8,
            alloc_size,
            aligned_size,
            vpu_addr,
            handle,
            id: COUNTER.fetch_add(1, Ordering::Relaxed) + 1,
        }
    }

    /// vpu_buffer_object.cpp:70-106 create — None on any failure (the C++
    /// returns a null shared_ptr).
    pub fn create(
        drv_api: &Arc<VpuDriverApi>,
        location: Location,
        range: BoType,
        size: usize,
    ) -> Option<Arc<VpuBufferObject>> {
        let mut handle: u32 = 0;
        let mut vpu_addr: u64 = 0;
        if drv_api.create_buffer(size, range.bits(), &mut handle, &mut vpu_addr) != 0 {
            log_e!("Failed to allocate memory");
            return None;
        }

        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut offset: u64 = 0;
        let mut aligned_size: u64 = 0;

        if drv_api.get_buffer_info(handle, &mut offset, &mut aligned_size) != 0 {
            log_e!("Failed to get info about buffer");
            drv_api.close_buffer(handle);
            return None;
        }

        // vpu_buffer_object.cpp:89
        if (range.bits() as i32) & (DRM_IVPU_BO_MAPPABLE as i32) != 0 {
            ptr = drv_api.mmap(size, offset as libc::off_t);
            if ptr.is_null() {
                log_e!("Failed to mmap the created buffer");
                drv_api.close_buffer(handle);
                return None;
            }
        }

        Some(Arc::new(VpuBufferObject::new(
            drv_api.clone(),
            location,
            range,
            ptr,
            size,
            aligned_size,
            handle,
            vpu_addr,
        )))
    }

    /// vpu_buffer_object.cpp:108-149 importFromFd
    pub fn import_from_fd(
        drv_api: &Arc<VpuDriverApi>,
        location: Location,
        fd: i32,
    ) -> Option<Arc<VpuBufferObject>> {
        let mut handle: u32 = 0;

        let err = drv_api.import_buffer(fd, 0, &mut handle);
        if err != 0 {
            log_e!("Buffer import failed, system error code = {}", err);
            return None;
        }
        // vpu_buffer_object.cpp:117-123: the kernel doesn't track how many
        // imports were done from a single descriptor — on failure we must
        // NOT close the handle, other instances may use it.
        let mut offset: u64 = 0;
        let mut size: u64 = 0;
        let mut vpu_addr: u64 = 0;
        let mut flags: u32 = 0;

        if drv_api.get_ext_buffer_info(handle, &mut flags, &mut vpu_addr, &mut size, &mut offset)
            != 0
        {
            log_e!("Failed to get info about buffer");
            return None;
        }
        // Flags are ignored, range is set always to Type::ImportedMemory
        // (vpu_buffer_object.cpp:132-133).
        let range = BoType::IMPORTED_MEMORY;

        let ptr = drv_api.mmap(size as usize, offset as libc::off_t);
        if ptr.is_null() {
            log_e!("Failed to mmap the imported buffer");
            return None;
        }

        Some(Arc::new(VpuBufferObject::new(
            drv_api.clone(),
            location,
            range,
            ptr,
            size as usize,
            size,
            handle,
            vpu_addr,
        )))
    }

    /// vpu_buffer_object.cpp:151-179 createFromUserPtr
    pub fn create_from_user_ptr(
        drv_api: &Arc<VpuDriverApi>,
        user_ptr: *mut u8,
        size: usize,
        read_only: bool,
    ) -> Option<Arc<VpuBufferObject>> {
        let mut bo_type = BoType::CACHED_DMA_UNMAPPABLE;
        if read_only {
            bo_type = BoType(bo_type.bits() | DRM_IVPU_BO_READ_ONLY);
        }

        let mut args: DrmIvpuBoCreateFromUserptr = Default::default();
        args.flags = bo_type.bits();
        args.user_ptr = user_ptr as u64;
        args.size = size as u64;

        let err = drv_api.create_buffer_from_user_ptr(&mut args);
        if err != 0 {
            log_e!(
                "Failed to create buffer from user pointer, system error code = {}",
                err
            );
            return None;
        }

        Some(Arc::new(VpuBufferObject::new(
            drv_api.clone(),
            Location::UserPtr,
            bo_type,
            user_ptr as *mut c_void,
            size,
            size as u64,
            args.handle,
            args.vpu_addr,
        )))
    }

    /// vpu_buffer_object.cpp:66-68 isExternalMemory
    pub fn is_external_memory(&self) -> bool {
        (self.location.get().bits() & EXTERNAL_MEM_MASK) != 0
    }

    /// vpu_buffer_object.hpp:82 getLocation
    pub fn get_location(&self) -> Location {
        self.location.get()
    }

    /// vpu_buffer_object.hpp:87 getType
    pub fn get_type(&self) -> BoType {
        self.bo_type
    }

    /// vpu_buffer_object.hpp:89-103 allowDeleteExternalHandle — &self: the
    /// C++ mutates through shared_ptr (vpu_device_context.cpp:118).
    pub fn allow_delete_external_handle(&self) {
        self.location.set(match self.location.get() {
            Location::ExternalHost => Location::Host,
            Location::ExternalDevice => Location::Device,
            Location::ExternalShared => Location::Shared,
            other => other,
        });
    }

    /// vpu_buffer_object.hpp:108 getAllocSize
    pub fn get_alloc_size(&self) -> usize {
        self.alloc_size
    }

    /// vpu_buffer_object.hpp:113 getHandle
    pub fn get_handle(&self) -> u32 {
        self.handle
    }

    /// vpu_buffer_object.hpp:118 getBasePointer
    pub fn get_base_pointer(&self) -> *mut u8 {
        self.base_ptr
    }

    /// vpu_buffer_object.hpp:125-129 isInRange(ptr)
    pub fn is_in_range(&self, ptr: *const c_void) -> bool {
        let upper_bound = unsafe { self.base_ptr.add(self.alloc_size) };
        ptr >= self.base_ptr as *const c_void && (ptr as *const u8) < upper_bound
    }

    /// vpu_buffer_object.hpp:134 getVPUAddr()
    pub fn get_vpu_addr(&self) -> u64 {
        self.vpu_addr
    }

    /// vpu_buffer_object.hpp:139-145 getVPUAddr(ptr) — 0 when out of range.
    pub fn get_vpu_addr_of(&self, ptr: *const c_void) -> u64 {
        if !self.is_in_range(ptr) {
            return 0;
        }
        let offset = (ptr as u64).wrapping_sub(self.base_ptr as u64);
        self.vpu_addr + offset
    }

    /// vpu_buffer_object.cpp:181-200 copyToBuffer
    pub fn copy_to_buffer(&self, data: &[u8], offset: usize) -> bool {
        if self.base_ptr.is_null() {
            log_e!("Base pointer is null");
            return false;
        }

        if offset + data.len() > self.alloc_size {
            log_e!("Copy out of buffer range");
            return false;
        }

        if data.is_empty() {
            log_e!("Invalid arguments. size({})", data.len());
            return false;
        }

        let dst_ptr = unsafe { self.base_ptr.add(offset) };
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, data.len()) };
        true
    }

    /// vpu_buffer_object.cpp:202-216 isInRange(ptr, size)
    pub fn is_in_range_size(&self, ptr: *const c_void, size: usize) -> bool {
        if ptr.is_null() || size == 0 {
            return false;
        }

        let addr = ptr as *const u8;

        if addr < self.base_ptr {
            return false;
        }

        let offset = unsafe { addr.offset_from(self.base_ptr) } as usize;

        offset <= self.alloc_size && size <= self.alloc_size - offset
    }

    /// vpu_buffer_object.cpp:218-256 fillBuffer — pattern of 1, 2 or 4 bytes.
    pub fn fill_buffer(&self, pattern: &[u8]) -> bool {
        if self.base_ptr.is_null() {
            log_e!("Base pointer is null");
            return false;
        }

        if pattern.is_empty() {
            log_e!("Fill pattern undefined");
            return false;
        }

        match pattern.len() {
            4 => {
                let v = u32::from_ne_bytes(pattern.try_into().unwrap());
                let n = self.alloc_size / 4;
                for i in 0..n {
                    unsafe { std::ptr::write(self.base_ptr.add(i * 4) as *mut u32, v) };
                }
            }
            2 => {
                let v = u16::from_ne_bytes(pattern.try_into().unwrap());
                let n = self.alloc_size / 2;
                for i in 0..n {
                    unsafe { std::ptr::write(self.base_ptr.add(i * 2) as *mut u16, v) };
                }
            }
            1 => unsafe {
                std::ptr::write_bytes(self.base_ptr, pattern[0], self.alloc_size);
            },
            _ => {
                log_e!("Unsupported pattern size");
                return false;
            }
        }
        true
    }

    /// vpu_buffer_object.cpp:258-271 exportToFd
    pub fn export_to_fd(&self, fd: &mut i32) -> bool {
        if (self.get_location().bits() & EXTERNAL_MEM_MASK) != EXTERNAL_MEM_MASK {
            log_e!("Buffer should be created as exportable");
            return false;
        }

        let err = self
            .drv_api
            .export_buffer(self.handle, libc::O_RDWR as u32, fd);
        if err != 0 {
            log_e!("Buffer export failed, system error code = {}", err);
            return false;
        }
        true
    }

    /// vpu_buffer_object.hpp:173 getId
    pub fn get_id(&self) -> u64 {
        self.id
    }

    /// vpu_buffer_object.hpp:175-184 convertDmaToShaveRange
    pub fn convert_dma_to_shave_range(bo_type: BoType) -> BoType {
        let mut t = bo_type.bits();
        if (t & DRM_IVPU_BO_DMA_MEM) == 0 {
            return bo_type;
        }

        t &= !DRM_IVPU_BO_DMA_MEM;
        t |= DRM_IVPU_BO_HIGH_MEM;
        BoType(t)
    }

    /// vpu_buffer_object.hpp:186-188 convertToUnmappable
    pub fn convert_to_unmappable(bo_type: BoType) -> BoType {
        BoType(bo_type.bits() & !DRM_IVPU_BO_MAPPABLE)
    }
}

/// vpu_buffer_object.cpp:50-64 ~VPUBufferObject — unmap first, then close
/// the GEM handle (only for non-external memory).
impl Drop for VpuBufferObject {
    fn drop(&mut self) {
        if self.get_location() != Location::UserPtr
            && !self.base_ptr.is_null()
            && self
                .drv_api
                .unmap(self.base_ptr as *mut c_void, self.alloc_size)
                != 0
        {
            log_e!("Failed to unmap handle {}", self.handle);
        }

        // vpu_buffer_object.cpp:56-58 — untrack before closing the handle.
        if !self.is_external_memory() {
            crate::vpu::trace::perfetto::NPU_MEMORY_BUFFER_COUNTER.sub(1);
            crate::vpu::trace::perfetto::NPU_MEMORY_ALLOCATED_BYTE_COUNTER
                .sub(self.aligned_size as usize);

            if self.drv_api.close_buffer(self.handle) != 0 {
                log_e!("Failed to close handle {}", self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // vpu_buffer_object.hpp:21-38 — the Type flag combinations, as raw
    // DRM_IVPU_BO_* values.
    #[test]
    fn bo_type_flag_values() {
        assert_eq!(BoType::CACHED_FW.bits(), 0x0 | 0x2);
        assert_eq!(BoType::CACHED_SHAVE.bits(), 0x0 | 0x2 | 0x1);
        assert_eq!(BoType::CACHED_DMA.bits(), 0x0 | 0x2 | 0x4);
        assert_eq!(BoType::CACHED_DMA_UNMAPPABLE.bits(), 0x4);
        assert_eq!(BoType::CACHED_DMA_UNMAPPABLE_READ_ONLY.bits(), 0x4 | 0x8);
        assert_eq!(BoType::UNCACHED_FW.bits(), 0x1_0000);
        assert_eq!(BoType::UNCACHED_SHAVE.bits(), 0x1_0000 | 0x1);
        assert_eq!(BoType::UNCACHED_DMA.bits(), 0x1_0000 | 0x4);
        assert_eq!(BoType::WRITE_COMBINE_FW.bits(), 0x2_0000 | 0x2);
        assert_eq!(BoType::WRITE_COMBINE_FW_UNMAPPABLE.bits(), 0x2_0000);
        assert_eq!(BoType::WRITE_COMBINE_SHAVE.bits(), 0x2_0000 | 0x2 | 0x1);
        assert_eq!(
            BoType::WRITE_COMBINE_SHAVE_UNMAPPABLE.bits(),
            0x2_0000 | 0x1
        );
        assert_eq!(BoType::WRITE_COMBINE_DMA.bits(), 0x2_0000 | 0x2 | 0x4);
        assert_eq!(BoType::WRITE_COMBINE_DMA_UNMAPPABLE.bits(), 0x2_0000 | 0x4);
        assert_eq!(BoType::IMPORTED_MEMORY.bits(), 0);
    }

    // vpu_buffer_object.hpp:39-49 Location values.
    #[test]
    fn bo_location_values() {
        assert_eq!(Location::Internal.bits(), 0x1);
        assert_eq!(Location::Host.bits(), 0x2);
        assert_eq!(Location::Device.bits(), 0x4);
        assert_eq!(Location::Shared.bits(), 0x8);
        assert_eq!(Location::ExternalHost.bits(), 0x8002);
        assert_eq!(Location::ExternalDevice.bits(), 0x8004);
        assert_eq!(Location::ExternalShared.bits(), 0x8008);
        assert_eq!(Location::UserPtr.bits(), 0x10000);
    }

    // vpu_buffer_object.hpp:175-188 range converters.
    #[test]
    fn bo_range_converters() {
        assert_eq!(
            VpuBufferObject::convert_dma_to_shave_range(BoType::WRITE_COMBINE_DMA).bits(),
            0x2_0000 | 0x2 | 0x1
        );
        assert_eq!(
            VpuBufferObject::convert_dma_to_shave_range(BoType::WRITE_COMBINE_FW).bits(),
            BoType::WRITE_COMBINE_FW.bits()
        );
        assert_eq!(
            VpuBufferObject::convert_to_unmappable(BoType::WRITE_COMBINE_DMA).bits(),
            0x2_0000 | 0x4
        );
    }

    // getVPUAddr(ptr) offset arithmetic (hpp:139-145) — exercised against a
    // fake mapping without a device.
    #[test]
    fn bo_vpu_addr_offset_arithmetic() {
        let mut backing = [0u8; 16];
        let bo = VpuBufferObject {
            drv_api: fake_drv_api(),
            location: std::cell::Cell::new(Location::Internal),
            bo_type: BoType::WRITE_COMBINE_DMA,
            base_ptr: backing.as_mut_ptr(),
            alloc_size: backing.len(),
            aligned_size: 16,
            vpu_addr: 0x1000,
            handle: 1,
            id: 0,
        };
        assert_eq!(bo.get_vpu_addr(), 0x1000);
        assert_eq!(
            bo.get_vpu_addr_of(backing.as_ptr() as *const c_void),
            0x1000
        );
        assert_eq!(
            bo.get_vpu_addr_of(unsafe { backing.as_ptr().add(8) } as *const c_void),
            0x1008
        );
        // one past the end is out of range -> 0
        assert_eq!(
            bo.get_vpu_addr_of(unsafe { backing.as_ptr().add(16) } as *const c_void),
            0
        );
        // isInRange(ptr) upper bound is exclusive (hpp:125-129)
        assert!(bo.is_in_range(backing.as_ptr() as *const c_void));
        assert!(!bo.is_in_range(unsafe { backing.as_ptr().add(16) } as *const c_void));
        // isInRange(ptr, size) containment (cpp:202-216)
        assert!(bo.is_in_range_size(backing.as_ptr() as *const c_void, 16));
        assert!(!bo.is_in_range_size(backing.as_ptr() as *const c_void, 17));
        assert!(bo.is_in_range_size(unsafe { backing.as_ptr().add(15) } as *const c_void, 1));
        assert!(!bo.is_in_range_size(unsafe { backing.as_ptr().add(15) } as *const c_void, 2));
        // UserPtr locations never unmap on drop — validated by construction.
    }

    // A never-opened VpuDriverApi (fd = -1): Drop skips close (fd is not
    // > 0, vpu_driver_api.cpp:36-39), unmap/closeBuffer are no-op failures —
    // no device needed for these layout tests.
    fn fake_drv_api() -> Arc<VpuDriverApi> {
        use crate::vpu::os_interface::OsInterfaceImp;
        Arc::new(VpuDriverApi::new(
            "/dev/accel/accel0".to_string(),
            Arc::new(OsInterfaceImp),
        ))
    }
}
