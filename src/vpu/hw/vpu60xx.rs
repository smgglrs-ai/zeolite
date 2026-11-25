//! vpu_hw_60xx.cpp (41 lines), translated 1:1. Not in the Stage 1 file
//! list, but getHwInfoByDeviceId (hw_info.hpp:85-86) and the null-device
//! config (null_interface_imp.cpp:60-63) dispatch into it.

#![allow(dead_code)]

use crate::vpu::hw_info::*;

/// vpu_hw_60xx.cpp:22-41 getHwInfo60xx()
pub fn get_hw_info60xx() -> VpuHwInfo {
    let mut info = VpuHwInfo::default();
    info.platform_name = "60xx".to_string();
    info.npu_arch = NpuArch::Npu60xx;
    info.physical_eu_simd_width = 8192;
    info.n_exec_units = 12288;
    info.tile_fuse_mask = 0xf;
    info.timer_resolution = PERF_FREQUENCY_DEFAULT_HZ / 2;
    info.fw_mapped_inference_version = VPU_NNRT_40XX_API_VER;
    info.fw_timestamp_type = VPU_TIME_SYSTIME;
    info.fw_mapped_inference_index = VPU_NNRT_API_VER_INDEX;
    info.fw_jsm_cmd_api_ver_index = VPU_JSM_JOB_CMD_API_VER_INDEX;
    info.fw_jsm_api_ver_index = VPU_JSM_API_VER_INDEX;
    // vpu_hw_60xx.cpp:30-31 — inherits the 40xx copy descriptor builders.
    let hw40 = crate::vpu::hw::get_hw_info40xx();
    info.get_copy_command = hw40.get_copy_command;
    info.print_copy_descriptor = hw40.print_copy_descriptor;
    info
}
