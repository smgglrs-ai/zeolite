//! vpu_hw_37xx.cpp (51 lines), translated 1:1.
//!
//! Judgment call: getCopyCommandDescriptor37xx / printCopyDescriptor37xx
//! (vpu_hw_37xx.cpp:22-32) are templates over the copy-command layer
//! (Stage 2); the HwInfo fn-pointer fields they fill are added there.

#![allow(dead_code)]

use crate::vpu::hw_info::*;

/// vpu_hw_37xx.cpp:34-46 struct VPUHwInfo vpuHwInfo37xx
pub fn get_hw_info37xx() -> VpuHwInfo {
    let mut info = VpuHwInfo::default();
    info.platform_name = "37xx".to_string();
    info.npu_arch = NpuArch::Npu37xx;
    info.physical_eu_simd_width = 4096;
    info.n_exec_units = 4096;
    info.tile_fuse_mask = 0x3;
    info.extra_dma_descriptor_size = 16;
    info.fw_mapped_inference_version = VPU_NNRT_37XX_API_VER;
    info.fw_timestamp_type = VPU_TIME_RAW;
    info.fw_mapped_inference_index = VPU_NNRT_37XX_API_VER_INDEX;
    info.fw_jsm_cmd_api_ver_index = VPU_JSM_JOB_CMD_API_VER_INDEX;
    info.fw_jsm_api_ver_index = VPU_JSM_API_VER_INDEX;
    info
}
