//! vpu_hw_40xx.cpp (52 lines), translated 1:1.
//!
//! Judgment call: getCopyCommandDescriptor40xx / printCopyDescriptor40xx
//! (vpu_hw_40xx.cpp:22-32) are templates over the copy-command layer
//! (Stage 2); the HwInfo fn-pointer fields they fill are added there.

#![allow(dead_code)]

use crate::vpu::hw_info::*;

/// vpu_hw_40xx.cpp:34-46 struct VPUHwInfo vpuHwInfo40xx
pub fn get_hw_info40xx() -> VpuHwInfo {
    let mut info = VpuHwInfo::default();
    info.platform_name = "40xx".to_string();
    info.npu_arch = NpuArch::Npu40xx;
    info.physical_eu_simd_width = 4096;
    info.n_exec_units = 12288;
    info.tile_fuse_mask = 0x3F;
    info.timer_resolution = PERF_FREQUENCY_DEFAULT_HZ / 2;
    info.fw_mapped_inference_version = VPU_NNRT_40XX_API_VER;
    info.fw_timestamp_type = VPU_TIME_SYSTIME;
    info.fw_mapped_inference_index = VPU_NNRT_API_VER_INDEX;
    info.fw_jsm_cmd_api_ver_index = VPU_JSM_JOB_CMD_API_VER_INDEX;
    info.fw_jsm_api_ver_index = VPU_JSM_API_VER_INDEX;
    info
}
