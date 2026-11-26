//! VPUHwInfo + getHwInfoByDeviceId dispatch, translated 1:1 from
//! vpu_driver/source/device/hw_info.hpp (102 lines).

#![allow(dead_code)]

use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::VpuCmdHeader;
use crate::vpu::command::VpuDescriptor;
use crate::vpu::hw::{get_hw_info37xx, get_hw_info40xx, get_hw_info50xx, get_hw_info60xx};

/// hw_info.hpp:31 `using GetCopyCommand = bool(uint64_t, uint64_t, size_t,
/// VPUDescriptor &);` — filled with the copy_command layer templates
/// (vpu_hw_40xx.cpp:42-43 etc., wired in Stage 2).
pub type GetCopyCommand = fn(u64, u64, usize, &mut VpuDescriptor) -> bool;
/// hw_info.hpp:32 `using PrintCopyDescriptor = void(void *,
/// vpu_cmd_header_t *);`
pub type PrintCopyDescriptor = fn(*mut c_void, *mut VpuCmdHeader);

/// hw_info.hpp:24
pub const INTEL_PCI_VENDOR_ID: u16 = 0x8086;
/// hw_info.hpp:25
pub const PERF_FREQUENCY_DEFAULT_HZ: u64 = 38_400_000;

// PCI device ids (vpu_hw_37xx.hpp:12-13, vpu_hw_40xx.hpp:12,
// vpu_hw_50xx.hpp:14-15, vpu_hw_60xx.hpp:12).
pub const PCI_DEVICE_ID_MTL: u32 = 0x7d1d;
pub const PCI_DEVICE_ID_ARL: u32 = 0xad1d;
pub const PCI_DEVICE_ID_LNL: u32 = 0x643e;
pub const PCI_DEVICE_ID_PTL_P: u32 = 0xb03e;
pub const PCI_DEVICE_ID_WCL: u32 = 0xfd3e;
pub const PCI_DEVICE_ID_NVL: u32 = 0xd71d;

// FW api-version component indices (firmware headers):
//   vpu_nnrt_api_ver.h:123   VPU_NNRT_API_VER_INDEX 7
//   vpu_nnrt_api_37xx.h:36   VPU_NNRT_37XX_API_VER_INDEX 7
//   vpu_jsm_job_cmd_api.h:41 VPU_JSM_JOB_CMD_API_VER_INDEX 3
//   vpu_jsm_api.h:36         VPU_JSM_API_VER_INDEX 4
pub const VPU_NNRT_API_VER_INDEX: u32 = 7;
pub const VPU_NNRT_37XX_API_VER_INDEX: u32 = 7;
pub const VPU_JSM_JOB_CMD_API_VER_INDEX: u32 = 3;
pub const VPU_JSM_API_VER_INDEX: u32 = 4;

// FW api versions baked into the HwInfo tables:
//   vpu_nnrt_api_ver.h:117-120  VPU_NNRT_40XX_API_VER (11 << 16) | 15
//   vpu_nnrt_api_37xx.h:30-33   VPU_NNRT_37XX_API_VER (7 << 16) | 0
pub const VPU_NNRT_40XX_API_VER: u64 = (11 << 16) | 15;
pub const VPU_NNRT_37XX_API_VER: u64 = (7 << 16) | 0;

// vpu_jsm_job_cmd_api.h:273-275 vpu_time_type
pub const VPU_TIME_RAW: u32 = 0;
pub const VPU_TIME_SYSTIME: u32 = 1;

/// hw_info.hpp:29 enum NPUArch
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub enum NpuArch {
    #[default]
    NpuUnknown = 0,
    Npu37xx,
    Npu40xx,
    Npu50xx,
    Npu60xx,
}

/// hw_info.hpp:34-73 struct VPUHwInfo (field defaults from the in-class
/// initializers).
#[derive(Clone, Debug)]
pub struct VpuHwInfo {
    pub device_id: u32,
    /// platformName[32] — host-side string, no ABI.
    pub platform_name: String,
    pub npu_arch: NpuArch,
    pub device_revision: u16,
    pub subdevice_id: u32,
    pub core_clock_rate: u32,
    pub max_hardware_contexts: u32,
    pub max_command_queue_priority: u32,
    pub physical_eu_simd_width: u32,
    pub n_exec_units: u32,
    pub platform_type: u32,
    pub tile_fuse_mask: u32,
    /// Each set bit in tileConfig represents enabled tile (hw_info.hpp:47).
    pub tile_config: u32,
    pub timer_resolution: u64,

    /// name[256] (hw_info.hpp:51).
    pub name: String,

    pub extra_dma_descriptor_size: u32,
    pub fw_mapped_inference_version: u64,
    pub fw_jsm_cmd_api_version: u64,
    pub fw_jsm_api_version: u64,
    pub fw_timestamp_type: u32,
    pub fw_preempt_buf_size: u64,

    pub metric_streamer_capability: bool,
    pub dma_memory_range_capability: bool,
    pub prime_buffers_capability: bool,
    pub cmd_queue_creation_capability: bool,
    pub cmd_queue_set_priority_capability: bool,
    pub user_ptr_capability: bool,

    pub fw_mapped_inference_index: u32,
    pub fw_jsm_cmd_api_ver_index: u32,
    pub fw_jsm_api_ver_index: u32,

    /// hw_info.hpp:67-68 — arch-specific copy descriptor builders, filled
    /// by the hw tables (vpu_hw_37xx.cpp:42-43, vpu_hw_40xx.cpp:42-43,
    /// vpu_hw_50xx.cpp:31-32, vpu_hw_60xx.cpp:30-31).
    pub get_copy_command: Option<GetCopyCommand>,
    pub print_copy_descriptor: Option<PrintCopyDescriptor>,
}

impl Default for VpuHwInfo {
    fn default() -> Self {
        VpuHwInfo {
            device_id: 0,
            platform_name: String::new(),
            npu_arch: NpuArch::NpuUnknown,
            device_revision: u16::MAX,
            subdevice_id: 0,
            core_clock_rate: 0,
            max_hardware_contexts: 1,
            max_command_queue_priority: 2,
            physical_eu_simd_width: 0,
            n_exec_units: 0,
            platform_type: 0,
            tile_fuse_mask: 0,
            tile_config: 0,
            timer_resolution: PERF_FREQUENCY_DEFAULT_HZ,
            name: "Intel(R) AI Boost".to_string(),
            extra_dma_descriptor_size: 0,
            fw_mapped_inference_version: 0,
            fw_jsm_cmd_api_version: 0,
            fw_jsm_api_version: 0,
            fw_timestamp_type: 0,
            fw_preempt_buf_size: 0,
            metric_streamer_capability: false,
            dma_memory_range_capability: false,
            prime_buffers_capability: false,
            cmd_queue_creation_capability: false,
            cmd_queue_set_priority_capability: false,
            user_ptr_capability: false,
            fw_mapped_inference_index: u32::MAX,
            fw_jsm_cmd_api_ver_index: u32::MAX,
            fw_jsm_api_ver_index: u32::MAX,
            get_copy_command: None,
            print_copy_descriptor: None,
        }
    }
}

/// hw_info.hpp:75-89 getHwInfoByDeviceId — throws on unrecognized id, hence
/// Result.
pub fn get_hw_info_by_device_id(device_id: u32) -> Result<VpuHwInfo, String> {
    match device_id {
        PCI_DEVICE_ID_MTL | PCI_DEVICE_ID_ARL => Ok(get_hw_info37xx()),
        PCI_DEVICE_ID_LNL => Ok(get_hw_info40xx()),
        PCI_DEVICE_ID_PTL_P | PCI_DEVICE_ID_WCL => Ok(get_hw_info50xx(device_id)),
        PCI_DEVICE_ID_NVL => Ok(get_hw_info60xx()),
        _ => Err("Unrecognized PCI device ID".to_string()),
    }
}

/// hw_info.hpp:92-95 isJsmCmdApiGreaterThan — refers to the
/// vpu_jsm_job_cmd_api.h FW header.
pub fn is_jsm_cmd_api_greater_than(hw_info: &VpuHwInfo, major: u32, minor: u32) -> bool {
    let version = ((major as u64) << 16) | (minor as u64 & 0xFFFF);
    hw_info.fw_jsm_cmd_api_version > version
}

/// hw_info.hpp:98-101 isJsmApiGreaterOrEqualThan — refers to the
/// vpu_jsm_api.h FW header.
pub fn is_jsm_api_greater_or_equal_than(hw_info: &VpuHwInfo, major: u32, minor: u32) -> bool {
    let version = ((major as u64) << 16) | (minor as u64 & 0xFFFF);
    hw_info.fw_jsm_api_version >= version
}

/// Convenience alias matching how the device layer shares HwInfo
/// (vpu_device.hpp:62 `const VPUHwInfo &getHwInfo()`).
pub type SharedHwInfo = Arc<VpuHwInfo>;

#[cfg(test)]
mod tests {
    use super::*;

    // hw_info.hpp:75-89 + vpu_hw_40xx.cpp:34-46: LNL -> 40xx table.
    #[test]
    fn dispatch_lnl_40xx() {
        let info = get_hw_info_by_device_id(0x643e).unwrap();
        assert_eq!(info.platform_name, "40xx");
        assert_eq!(info.npu_arch, NpuArch::Npu40xx);
        assert_eq!(info.tile_fuse_mask, 0x3F);
        assert_eq!(info.physical_eu_simd_width, 4096);
        assert_eq!(info.n_exec_units, 12288);
        assert_eq!(info.timer_resolution, PERF_FREQUENCY_DEFAULT_HZ / 2);
        assert_eq!(info.fw_mapped_inference_version, VPU_NNRT_40XX_API_VER);
        assert_eq!(info.fw_timestamp_type, VPU_TIME_SYSTIME);
        assert_eq!(info.fw_mapped_inference_index, 7);
        assert_eq!(info.fw_jsm_cmd_api_ver_index, 3);
        assert_eq!(info.fw_jsm_api_ver_index, 4);
        assert_eq!(info.extra_dma_descriptor_size, 0);
    }

    // hw_info.hpp:77-79 + vpu_hw_37xx.cpp:34-46: MTL/ARL -> 37xx table.
    #[test]
    fn dispatch_3720() {
        let info = get_hw_info_by_device_id(PCI_DEVICE_ID_MTL).unwrap();
        assert_eq!(info.platform_name, "37xx");
        assert_eq!(info.npu_arch, NpuArch::Npu37xx);
        assert_eq!(info.tile_fuse_mask, 0x3);
        assert_eq!(info.n_exec_units, 4096);
        assert_eq!(info.extra_dma_descriptor_size, 16);
        assert_eq!(info.fw_mapped_inference_version, VPU_NNRT_37XX_API_VER);
        assert_eq!(info.fw_timestamp_type, VPU_TIME_RAW);
        let arl = get_hw_info_by_device_id(PCI_DEVICE_ID_ARL).unwrap();
        assert_eq!(arl.platform_name, "37xx");
    }

    #[test]
    fn dispatch_unknown_throws() {
        assert!(get_hw_info_by_device_id(0xdead).is_err());
    }

    // 50xx/60xx tile fuse masks (vpu_hw_50xx.cpp / vpu_hw_60xx.cpp).
    #[test]
    fn dispatch_50xx_60xx() {
        assert_eq!(
            get_hw_info_by_device_id(PCI_DEVICE_ID_PTL_P)
                .unwrap()
                .tile_fuse_mask,
            0x7
        );
        assert_eq!(
            get_hw_info_by_device_id(PCI_DEVICE_ID_WCL)
                .unwrap()
                .tile_fuse_mask,
            0x1
        );
        assert_eq!(
            get_hw_info_by_device_id(PCI_DEVICE_ID_NVL)
                .unwrap()
                .tile_fuse_mask,
            0xf
        );
    }

    // vpu_device.cpp:48-49: the KMD param is a fuse-off mask — invert it and
    // AND with the arch tile fuse mask. All tiles enabled (param 0) -> 0x3F.
    #[test]
    fn tile_config_inversion() {
        assert_eq!(!0x0u32 & 0x3F, 0x3F);
        assert_eq!(!0x3Fu32 & 0x3F, 0x0);
        assert_eq!(!0x3u32 & 0x3F, 0x3C);
    }

    // hw_info.hpp:92-101 version comparison helpers.
    #[test]
    fn jsm_version_helpers() {
        let mut info = get_hw_info_by_device_id(PCI_DEVICE_ID_LNL).unwrap();
        info.fw_jsm_cmd_api_version = (1 << 16) | 2;
        assert!(is_jsm_cmd_api_greater_than(&info, 1, 1));
        assert!(!is_jsm_cmd_api_greater_than(&info, 1, 2));
        info.fw_jsm_api_version = (1 << 16) | 2;
        assert!(is_jsm_api_greater_or_equal_than(&info, 1, 2));
        assert!(!is_jsm_api_greater_or_equal_than(&info, 1, 3));
    }
}
