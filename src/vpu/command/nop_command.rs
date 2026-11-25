//! VPUNopCommand, translated 1:1 from
//! vpu_driver/source/command/nop_command.{hpp,cpp} (43 + 33 lines).

#![allow(dead_code)]

use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::vpu::command::command::{Command, CommandBase, CommandStorage, ScheduleType};
use crate::vpu::hw_info::{is_jsm_cmd_api_greater_than, VpuHwInfo};

/// nop_command.hpp:24-27 `typedef struct vpu_cmd_nop { vpu_cmd_header_t
/// header; uint32_t reserved_0; } vpu_cmd_nop_t;` — defined locally in the
/// C++ command header (not the fw header).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdNop {
    pub header: VpuCmdHeader,
    pub reserved_0: u32,
}

pub struct VpuNopCommand {
    base: CommandBase,
}

impl VpuNopCommand {
    /// nop_command.cpp:16-24 VPUNopCommand ctor. `size` may exceed
    /// sizeof(vpu_cmd_nop_t): one nop command replaces a sequence of single
    /// NOPs. The bytes past the 8-byte struct are don't-care for the FW
    /// (the C++ reads past its std::any storage; here the body is explicit
    /// zero-fill — see command.rs CommandStorage::Nop).
    pub fn new(hw_info: &VpuHwInfo, size: usize) -> VpuNopCommand {
        let mut cmd = VpuCmdNop::default();

        // The NOP command is available from 4.10 api version; for earlier
        // api BARRIER is used (nop_command.cpp:19-21).
        cmd.header.type_ = if is_jsm_cmd_api_greater_than(hw_info, 4, 9) {
            VPU_CMD_NOP
        } else {
            VPU_CMD_BARRIER
        };
        cmd.header.size = size as u16;

        let body = vec![0u8; size.saturating_sub(std::mem::size_of::<VpuCmdNop>())];
        let base = CommandBase::new(ScheduleType::Generic);
        *base.command.borrow_mut() = CommandStorage::Nop { cmd, body };
        VpuNopCommand { base }
    }

    /// nop_command.cpp:26-32 create.
    pub fn create(hw_info: &VpuHwInfo, size: usize) -> Option<Arc<VpuNopCommand>> {
        if size < std::mem::size_of::<VpuCmdNop>() || size > u16::MAX as usize {
            log_e!("Unsupported NOP command size: {}", size);
            return None;
        }
        Some(Arc::new(VpuNopCommand::new(hw_info, size)))
    }
}

impl Command for VpuNopCommand {
    fn base(&self) -> &CommandBase {
        &self.base
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpu::hw::get_hw_info40xx;

    // nop_command.cpp:20 static_assert(sizeof(vpu_cmd_nop_t) ==
    // sizeof(vpu_cmd_barrier_t)).
    #[test]
    fn nop_size_matches_barrier() {
        assert_eq!(
            std::mem::size_of::<VpuCmdNop>(),
            std::mem::size_of::<VpuCmdBarrier>()
        );
        assert_eq!(std::mem::size_of::<VpuCmdNop>(), 8);
    }

    // nop_command.cpp:16-24 — jsm cmd api > 4.9 selects VPU_CMD_NOP; a
    // larger size lands in header.size and the commit stream covers it.
    #[test]
    fn nop_type_and_size() {
        let mut hw = get_hw_info40xx();
        hw.fw_jsm_cmd_api_version = (4 << 16) | 15;
        let nop = VpuNopCommand::create(&hw, 24).unwrap();
        assert_eq!(nop.get_command_type(), VPU_CMD_NOP);
        assert_eq!(nop.get_commit_size(), 24);
        assert_eq!(nop.get_commit_stream().len(), 24);

        hw.fw_jsm_cmd_api_version = (4 << 16) | 9;
        let barrier_nop = VpuNopCommand::create(&hw, 8).unwrap();
        assert_eq!(barrier_nop.get_command_type(), VPU_CMD_BARRIER);
        assert_eq!(barrier_nop.get_commit_size(), 8);

        // create() rejects undersized/oversized (nop_command.cpp:27-30).
        assert!(VpuNopCommand::create(&hw, 4).is_none());
        assert!(VpuNopCommand::create(&hw, 0x1_0000).is_none());
    }
}
