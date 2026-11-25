//! Rust mirror of the NPU firmware job-command API.
//!
//! Translated from linux-npu-driver/firmware/include/api/vpu_jsm_job_cmd_api.h
//! (MIT, 569 lines). The C header uses `#pragma pack(push, 8)`; every struct
//! here has natural alignment <= 8 so plain #[repr(C)] matches, pinned by the
//! size tests at the bottom.

#![allow(dead_code)]

pub const VPU_JSM_JOB_CMD_API_VER_MAJOR: u32 = 4;
pub const VPU_JSM_JOB_CMD_API_VER_MINOR: u32 = 17;
/// The job-cmd API version reported by THIS machine's firmware via
/// DRM_IVPU_PARAM_FW_API_VERSION index 3 (the vendored header says 4.17;
/// the running LNL firmware is 4.15 — the firmware interprets the batch
/// buffer using this value).
pub const VPU_JSM_JOB_CMD_API_FW_MINOR: u32 = 15;

/// vpu_cmd_type (vpu_jsm_job_cmd_api.h:68-248)
pub const VPU_CMD_UNKNOWN: u16 = 0x0000;
pub const VPU_CMD_NOP: u16 = 0x0001;
pub const VPU_CMD_TIMESTAMP: u16 = 0x0100;
pub const VPU_CMD_FENCE_WAIT: u16 = 0x0101;
pub const VPU_CMD_FENCE_SIGNAL: u16 = 0x0102;
pub const VPU_CMD_BARRIER: u16 = 0x0103;
pub const VPU_CMD_METRIC_QUERY_BEGIN: u16 = 0x0104;
pub const VPU_CMD_METRIC_QUERY_END: u16 = 0x0105;
pub const VPU_CMD_MEMORY_FILL: u16 = 0x0202;
/// Alias of VPU_CMD_COPY (local-to-local); compute engine implements it.
pub const VPU_CMD_COPY: u16 = 0x0302;
pub const VPU_CMD_INFERENCE_EXECUTE: u16 = 0x0306;

/// Command buffer header (vpu_jsm_job_cmd_api.h:340-368).
/// All instances must be 64B aligned.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdBufferHeader {
    pub cmd_buffer_size: u32,
    pub cmd_offset: u32,
    pub api_version: u32,
    pub reserved_0: u32,
    pub descriptor_heap_base_address: u64,
    pub submission_timestamp: u64,
    pub fence_heap_base_address: u64,
    pub context_save_area_address: u64,
}

/// Command header, shared by all commands (:373-382).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdHeader {
    pub type_: u16,
    pub size: u16,
}

/// Copy command (:405-420). Descriptors live in the descriptor heap.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdCopyBuffer {
    pub header: VpuCmdHeader,
    pub reserved_0: u32,
    /// Offset in the descriptor heap where the descriptor array starts
    /// (resulting address 64B aligned).
    pub desc_start_offset: u64,
    pub desc_count: u32,
    pub reserved_1: u32,
}

/// Copy descriptor on NPU 40xx+ (:322-330). Copy is only supported inside
/// NPU DDR memory address range.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdCopyDescriptor40xx {
    pub reserved_0: [u64; 3],
    pub size: u32,
    pub reserved_1: u32,
    pub reserved_2: u64,
    pub src_address: u64,
    pub dst_address: u64,
    pub reserved_3: [u64; 17],
}

/// Copy descriptor on NPU 37xx (:307-313). The DMA HW fetches 80B per
/// 64B descriptor; UMD must keep 16B accessible after each descriptor.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdCopyDescriptor37xx {
    pub reserved_0: [u64; 2],
    pub src_address: u64,
    pub dst_address: u64,
    pub size: u32,
    pub reserved_1: [u32; 7],
}

/// Memory fill command (:427-447). NPU 40xx+: no alignment requirement, max 16 MB.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdMemoryFill {
    pub header: VpuCmdHeader,
    pub reserved_0: u32,
    pub start_address: u64,
    pub size: u64,
    pub fill_pattern: u32,
    pub reserved_1: u32,
}

/// Inference execute command (:454-463) — the real payload once we emit blobs.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdInferenceExecute {
    pub header: VpuCmdHeader,
    pub reserved_0: u32,
    pub inference_id: u64,
    pub host_mapped_inference: VpuCmdResourceDescriptor,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdResourceDescriptor {
    pub address: u64,
    pub width: u32,
    pub reserved_0: u32,
}

/// Fence wait/signal command (:501-526). On 40xx the fence address
/// (heap base + offset) must be 8B aligned.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdFence {
    pub header: VpuCmdHeader,
    pub flags: u32,
    pub offset: u64,
    pub value: u64,
}

/// Barrier command (:533-538).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdBarrier {
    pub header: VpuCmdHeader,
    pub reserved_0: u32,
}

/// Timestamp command (:470-484). Address alignment: 64B on 37xx, 8B on 40xx+.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdTimestamp {
    pub header: VpuCmdHeader,
    /// @see vpu_time_type (VPU_TIME_RAW / VPU_TIME_SYSTIME).
    pub type_: u32,
    pub timestamp_address: u64,
}

/// Metric query command (:546-561). metric_data_address points at the
/// hostAddressArrayMemoryLayout_t table of metric buffer pointers.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdMetricQuery {
    pub header: VpuCmdHeader,
    /// Metric-enabling bitmask (vpu_metric_group_bit indexes).
    pub metric_group_type: u32,
    pub metric_data_address: u64,
}

/// Fence flags (:489-493).
pub const VPU_CMD_FENCE_SIGNAL_INCREMENT_BY_N_MASK: u32 = 1 << 0;

/// Context Save Area size in bytes (:56).
pub const VPU_CONTEXT_SAVE_AREA_SIZE: usize = 64;
/// All command-buffer data must be 64B aligned (kmd_test.h:143).
pub const VPU_CMD_DATA_ALIGNMENT: usize = 64;

pub const VPU_API_VERSION: fn(major: u32, minor: u32) -> u32 =
    |major, minor| (major << 16) | minor;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    // Sizes from the packed C structs; the firmware parses these in place.
    #[test]
    fn fw_struct_sizes() {
        assert_eq!(size_of::<VpuCmdBufferHeader>(), 48);
        assert_eq!(size_of::<VpuCmdHeader>(), 4);
        assert_eq!(size_of::<VpuCmdCopyBuffer>(), 24);
        assert_eq!(size_of::<VpuCmdCopyDescriptor40xx>(), 192);
        assert_eq!(size_of::<VpuCmdCopyDescriptor37xx>(), 64);
        assert_eq!(size_of::<VpuCmdMemoryFill>(), 32);
        assert_eq!(size_of::<VpuCmdInferenceExecute>(), 32);
        assert_eq!(size_of::<VpuCmdFence>(), 24);
        assert_eq!(size_of::<VpuCmdBarrier>(), 8);
        assert_eq!(size_of::<VpuCmdTimestamp>(), 16);
        assert_eq!(size_of::<VpuCmdMetricQuery>(), 16);
        assert_eq!(VPU_CMD_FENCE_SIGNAL_INCREMENT_BY_N_MASK, 0x1);
    }
}
