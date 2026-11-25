//! Buffer objects: create / info / mmap / close.
//!
//! Translated from kmd-test MemoryBuffer (kmd_test.cpp:997-1291) including
//! the usage->flags table at :997-1030.

use std::io;

use crate::device::Device;
use crate::uapi::*;

/// VPU_BUF_USAGE (kmd_test.h:177-201), mapped to BO flags exactly as
/// buf_usage_to_flags (kmd_test.cpp:997-1030) does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoUsage {
    BatchBuffer,
    KernelHeap,
    DescriptorHeap,
    TimestampHeap,
    FenceHeap,
    Scratch,
    InputHigh,
    OutputHigh,
    InputOutputHigh,
    InputLow,
    OutputLow,
    InputOutputLow,
    InputDma,
    OutputDma,
    InputOutputDma,
    PreemptLow,
    PreemptHigh,
}

impl BoUsage {
    pub fn flags(self) -> u32 {
        match self {
            BoUsage::InputLow
            | BoUsage::KernelHeap
            | BoUsage::DescriptorHeap => DRM_IVPU_BO_WC | DRM_IVPU_BO_MAPPABLE,
            BoUsage::InputHigh => DRM_IVPU_BO_WC | DRM_IVPU_BO_HIGH_MEM | DRM_IVPU_BO_MAPPABLE,
            BoUsage::OutputLow
            | BoUsage::InputOutputLow
            | BoUsage::TimestampHeap
            | BoUsage::FenceHeap
            | BoUsage::BatchBuffer => DRM_IVPU_BO_CACHED | DRM_IVPU_BO_MAPPABLE,
            BoUsage::OutputHigh | BoUsage::InputOutputHigh => {
                DRM_IVPU_BO_CACHED | DRM_IVPU_BO_HIGH_MEM | DRM_IVPU_BO_MAPPABLE
            }
            BoUsage::Scratch => {
                DRM_IVPU_BO_WC | DRM_IVPU_BO_HIGH_MEM | DRM_IVPU_BO_MAPPABLE
            }
            BoUsage::InputDma => {
                DRM_IVPU_BO_WC | DRM_IVPU_BO_DMA_MEM | DRM_IVPU_BO_MAPPABLE
            }
            BoUsage::OutputDma | BoUsage::InputOutputDma => {
                DRM_IVPU_BO_CACHED | DRM_IVPU_BO_DMA_MEM | DRM_IVPU_BO_MAPPABLE
            }
            BoUsage::PreemptLow => DRM_IVPU_BO_WC,
            BoUsage::PreemptHigh => DRM_IVPU_BO_WC | DRM_IVPU_BO_DMA_MEM,
        }
    }
}

pub struct Bo {
    pub handle: u32,
    pub vpu_addr: u64,
    pub mmap_offset: u64,
    pub size: usize,
    mapping: Option<Mmap>,
}

struct Mmap {
    ptr: *mut u8,
    len: usize,
}

impl Drop for Mmap {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr as *mut _, self.len) };
    }
}

// The mapping is shared device memory owned by this Bo and not handed out
// across threads; the raw pointer is only dereferformed through `as_slice`.
unsafe impl Send for Mmap {}

impl Bo {
    /// MemoryBuffer::create (kmd_test.cpp:1064-1091): bo_create + bo_info +
    /// optional mmap. `size` is rounded up to PAGE_SIZE by the KMD.
    pub fn create(dev: &Device, size: usize, usage: BoUsage) -> io::Result<Bo> {
        let flags = usage.flags();
        let (handle, _) = dev.bo_create(size as u64, flags)?;
        let info = dev.bo_info(handle)?;
        let mut bo = Bo {
            handle,
            vpu_addr: info.vpu_addr,
            mmap_offset: info.mmap_offset,
            size: info.size as usize,
            mapping: None,
        };
        if flags & DRM_IVPU_BO_MAPPABLE != 0 {
            bo.mmap(dev)?;
        }
        Ok(bo)
    }

    /// MemoryBuffer::mmap (kmd_test.cpp:1204-1219) — mmap on the accel fd
    /// with the offset returned by BO_INFO.
    fn mmap(&mut self, dev: &Device) -> io::Result<()> {
        if self.mapping.is_some() {
            return Err(io::Error::from_raw_os_error(libc::EALREADY));
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                self.size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                dev.fd(),
                self.mmap_offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        self.mapping = Some(Mmap {
            ptr: ptr as *mut u8,
            len: self.size,
        });
        Ok(())
    }

    pub fn is_mapped(&self) -> bool {
        self.mapping.is_some()
    }

    /// Host CPU view of the BO (mmap'd device memory).
    pub fn as_slice(&self) -> &[u8] {
        match &self.mapping {
            Some(m) => unsafe { std::slice::from_raw_parts(m.ptr, m.len) },
            None => &[],
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.mapping {
            Some(m) => unsafe { std::slice::from_raw_parts_mut(m.ptr, m.len) },
            None => &mut [],
        }
    }
}
