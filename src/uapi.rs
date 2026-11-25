//! Rust mirror of the intel_vpu kernel-driver uapi.
//!
//! Translated from linux-npu-driver/linux/include/uapi/drm/ivpu_accel.h
//! (587 lines) plus the DRM ioctl encoding from linux/include/uapi/drm/drm.h.
//! Struct layouts are pinned by `tests` at the bottom of this file against
//! the C sizes; keep them in sync when the uapi changes.

#![allow(dead_code)]

use std::os::raw::{c_char, c_int};

// ---------------------------------------------------------------------------
// DRM ioctl request encoding (asm-generic/ioctl.h semantics)
// ---------------------------------------------------------------------------

const IOC_NR_BITS: u32 = 8;
const IOC_TYPE_BITS: u32 = 8;
const IOC_SIZE_BITS: u32 = 14;
const IOC_DIR_BITS: u32 = 2;

const IOC_NR_SHIFT: u32 = 0;
const IOC_TYPE_SHIFT: u32 = IOC_NR_BITS;
const IOC_SIZE_SHIFT: u32 = IOC_NR_BITS + IOC_TYPE_BITS;
const IOC_DIR_SHIFT: u32 = IOC_NR_BITS + IOC_TYPE_BITS + IOC_SIZE_BITS;

pub const IOC_NONE: u32 = 0;
pub const IOC_WRITE: u32 = 1;
pub const IOC_READ: u32 = 2;

pub const DRM_IOCTL_BASE: u8 = b'd';
/// Driver-private ioctls start here (drm.h: DRM_COMMAND_BASE).
pub const DRM_COMMAND_BASE: u8 = 0x40;

const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> u64 {
    ((dir as u64) << IOC_DIR_SHIFT)
        | ((size as u64) << IOC_SIZE_SHIFT)
        | ((ty as u64) << IOC_TYPE_SHIFT)
        | ((nr as u64) << IOC_NR_SHIFT)
}

pub const fn iow(ty: u8, nr: u8, size: usize) -> u64 {
    ioc(IOC_WRITE, ty, nr, size)
}
pub const fn iowr(ty: u8, nr: u8, size: usize) -> u64 {
    ioc(IOC_WRITE | IOC_READ, ty, nr, size)
}

// ---------------------------------------------------------------------------
// drm_version (drm.h) — used to identify the intel_vpu/intel_npu driver
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct DrmVersion {
    pub version_major: c_int,
    pub version_minor: c_int,
    pub version_patchlevel: c_int,
    pub name_len: usize,
    pub name: *mut c_char,
    pub date_len: usize,
    pub date: *mut c_char,
    pub desc_len: usize,
    pub desc: *mut c_char,
}

// ---------------------------------------------------------------------------
// intel_vpu ioctls (ivpu_accel.h:15-28, 30-75)
// ---------------------------------------------------------------------------

pub const DRM_IVPU_GET_PARAM: u8 = 0x00;
pub const DRM_IVPU_SET_PARAM: u8 = 0x01;
pub const DRM_IVPU_BO_CREATE: u8 = 0x02;
pub const DRM_IVPU_BO_INFO: u8 = 0x03;
pub const DRM_IVPU_SUBMIT: u8 = 0x05;
pub const DRM_IVPU_BO_WAIT: u8 = 0x06;
pub const DRM_IVPU_CMDQ_CREATE: u8 = 0x0b;
pub const DRM_IVPU_CMDQ_DESTROY: u8 = 0x0c;
pub const DRM_IVPU_CMDQ_SUBMIT: u8 = 0x0d;
pub const DRM_IVPU_BO_CREATE_FROM_USERPTR: u8 = 0x0e;

// ---------------------------------------------------------------------------
// drm_ivpu_param (ivpu_accel.h:155-217)
// ---------------------------------------------------------------------------

pub const DRM_IVPU_PARAM_DEVICE_ID: u32 = 0;
pub const DRM_IVPU_PARAM_DEVICE_REVISION: u32 = 1;
pub const DRM_IVPU_PARAM_PLATFORM_TYPE: u32 = 2;
pub const DRM_IVPU_PARAM_CORE_CLOCK_RATE: u32 = 3;
pub const DRM_IVPU_PARAM_NUM_CONTEXTS: u32 = 4;
pub const DRM_IVPU_PARAM_CONTEXT_BASE_ADDRESS: u32 = 5;
pub const DRM_IVPU_PARAM_CONTEXT_PRIORITY: u32 = 6; // Deprecated
pub const DRM_IVPU_PARAM_CONTEXT_ID: u32 = 7;
pub const DRM_IVPU_PARAM_FW_API_VERSION: u32 = 8;
pub const DRM_IVPU_PARAM_ENGINE_HEARTBEAT: u32 = 9;
pub const DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID: u32 = 10;
pub const DRM_IVPU_PARAM_TILE_CONFIG: u32 = 11;
pub const DRM_IVPU_PARAM_SKU: u32 = 12;
pub const DRM_IVPU_PARAM_CAPABILITIES: u32 = 13;
pub const DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE: u32 = 14;
pub const DRM_IVPU_PARAM_CMDQ_PRIORITY: u32 = 15;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuParam {
    pub param: u32,
    pub index: u32,
    pub value: u64,
}

// ---------------------------------------------------------------------------
// Buffer objects (ivpu_accel.h:219-346)
// ---------------------------------------------------------------------------

pub const DRM_IVPU_BO_HIGH_MEM: u32 = 0x0000_0001; // aka SHAVE_MEM
pub const DRM_IVPU_BO_MAPPABLE: u32 = 0x0000_0002;
pub const DRM_IVPU_BO_DMA_MEM: u32 = 0x0000_0004;
pub const DRM_IVPU_BO_READ_ONLY: u32 = 0x0000_0008;

pub const DRM_IVPU_BO_CACHED: u32 = 0x0000_0000;
pub const DRM_IVPU_BO_UNCACHED: u32 = 0x0001_0000;
pub const DRM_IVPU_BO_WC: u32 = 0x0002_0000;
pub const DRM_IVPU_BO_CACHE_MASK: u32 = 0x0003_0000;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuBoCreate {
    pub size: u64,
    pub flags: u32,
    pub handle: u32,
    pub vpu_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuBoInfo {
    pub handle: u32,
    pub flags: u32,
    pub vpu_addr: u64,
    pub mmap_offset: u64,
    pub size: u64,
}

// ---------------------------------------------------------------------------
// Job submission (ivpu_accel.h:348-458)
// ---------------------------------------------------------------------------

pub const DRM_IVPU_ENGINE_COMPUTE: u32 = 0;
pub const DRM_IVPU_ENGINE_COPY: u32 = 1;

pub const DRM_IVPU_JOB_PRIORITY_DEFAULT: u32 = 0;
pub const DRM_IVPU_JOB_PRIORITY_IDLE: u32 = 1;
pub const DRM_IVPU_JOB_PRIORITY_NORMAL: u32 = 2;
pub const DRM_IVPU_JOB_PRIORITY_FOCUS: u32 = 3;
pub const DRM_IVPU_JOB_PRIORITY_REALTIME: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuSubmit {
    pub buffers_ptr: u64,
    pub buffer_count: u32,
    pub engine: u32,
    pub flags: u32,
    pub commands_offset: u32,
    pub priority: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuCmdqSubmit {
    pub buffers_ptr: u64,
    pub buffer_count: u32,
    pub cmdq_id: u32,
    pub flags: u32,
    pub commands_offset: u32,
    pub preempt_buffer_index: u32,
    pub reserved: u32,
}

// ---------------------------------------------------------------------------
// BO wait (ivpu_accel.h:460-491)
// ---------------------------------------------------------------------------

pub const DRM_IVPU_JOB_STATUS_SUCCESS: u32 = 0;
pub const DRM_IVPU_JOB_STATUS_ABORTED: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuBoWait {
    pub handle: u32,
    pub flags: u32,
    pub timeout_ns: i64,
    pub job_status: u32,
    pub pad: u32,
}

// ---------------------------------------------------------------------------
// Command queues (ivpu_accel.h:534-573)
// ---------------------------------------------------------------------------

pub const DRM_IVPU_CMDQ_FLAG_TURBO: u32 = 0x0000_0001;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuCmdqCreate {
    pub cmdq_id: u32,
    pub priority: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuCmdqDestroy {
    pub cmdq_id: u32,
}

// ---------------------------------------------------------------------------
// Capabilities (ivpu_accel.h:116-150)
// ---------------------------------------------------------------------------

pub const DRM_IVPU_CAP_METRIC_STREAMER: u32 = 1;
pub const DRM_IVPU_CAP_DMA_MEMORY_RANGE: u32 = 2;
pub const DRM_IVPU_CAP_MANAGE_CMDQ: u32 = 3;
pub const DRM_IVPU_CAP_BO_CREATE_FROM_USERPTR: u32 = 4;
pub const DRM_IVPU_CAP_CMDQ_SET_PRIORITY: u32 = 5;

// ---------------------------------------------------------------------------
// Ioctl request numbers, matching the DRM_IOW(R) macros in ivpu_accel.h
// ---------------------------------------------------------------------------

use std::mem::size_of;

pub const IOCTL_DRM_VERSION: u64 = iowr(DRM_IOCTL_BASE, 0x00, size_of::<DrmVersion>());
pub const IOCTL_IVPU_GET_PARAM: u64 = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_GET_PARAM, size_of::<DrmIvpuParam>());
pub const IOCTL_IVPU_SET_PARAM: u64 = iow(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_SET_PARAM, size_of::<DrmIvpuParam>());
pub const IOCTL_IVPU_BO_CREATE: u64 = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_BO_CREATE, size_of::<DrmIvpuBoCreate>());
pub const IOCTL_IVPU_BO_INFO: u64 = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_BO_INFO, size_of::<DrmIvpuBoInfo>());
pub const IOCTL_IVPU_SUBMIT: u64 = iow(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_SUBMIT, size_of::<DrmIvpuSubmit>());
pub const IOCTL_IVPU_BO_WAIT: u64 = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_BO_WAIT, size_of::<DrmIvpuBoWait>());
pub const IOCTL_IVPU_CMDQ_CREATE: u64 = iowr(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_CMDQ_CREATE, size_of::<DrmIvpuCmdqCreate>());
pub const IOCTL_IVPU_CMDQ_DESTROY: u64 = iow(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_CMDQ_DESTROY, size_of::<DrmIvpuCmdqDestroy>());
pub const IOCTL_IVPU_CMDQ_SUBMIT: u64 = iow(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_IVPU_CMDQ_SUBMIT, size_of::<DrmIvpuCmdqSubmit>());

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    // C sizes from the header's own structs (x86-64): these are the ABI the
    // kernel checks via the ioctl size bits — a mismatch makes every ioctl
    // fail with EINVAL/ENOTTY, so pin them.
    #[test]
    fn uapi_struct_sizes() {
        assert_eq!(size_of::<DrmVersion>(), 64);
        assert_eq!(size_of::<DrmIvpuParam>(), 16);
        assert_eq!(size_of::<DrmIvpuBoCreate>(), 24);
        assert_eq!(size_of::<DrmIvpuBoInfo>(), 32);
        assert_eq!(size_of::<DrmIvpuSubmit>(), 32);
        assert_eq!(size_of::<DrmIvpuCmdqSubmit>(), 32);
        assert_eq!(size_of::<DrmIvpuBoWait>(), 24);
        assert_eq!(size_of::<DrmIvpuCmdqCreate>(), 12);
        assert_eq!(size_of::<DrmIvpuCmdqDestroy>(), 4);
    }
}
