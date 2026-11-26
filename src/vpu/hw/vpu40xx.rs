//! vpu_hw_40xx.cpp (52 lines), translated 1:1.

#![allow(dead_code)]

use crate::fw::VpuCmdCopyDescriptor40xx;
use crate::vpu::command::command::VpuDescriptor;
use crate::vpu::command::copy_command::{print_copy_descriptor40xx, VpuCopyCommand};
use crate::vpu::hw_info::*;

/// vpu_hw_40xx.cpp:22-27 getCopyCommandDescriptor40xx.
fn get_copy_command_descriptor40xx(
    src_addr: u64,
    dst_addr: u64,
    size: usize,
    desc: &mut VpuDescriptor,
) -> bool {
    VpuCopyCommand::fill_descriptor::<VpuCmdCopyDescriptor40xx>(src_addr, dst_addr, size, desc)
}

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
    info.get_copy_command = Some(get_copy_command_descriptor40xx);
    info.print_copy_descriptor = Some(print_copy_descriptor40xx);
    info.fw_mapped_inference_index = VPU_NNRT_API_VER_INDEX;
    info.fw_jsm_cmd_api_ver_index = VPU_JSM_JOB_CMD_API_VER_INDEX;
    info.fw_jsm_api_ver_index = VPU_JSM_API_VER_INDEX;
    info
}
