//! VPUBarrierCommand, translated 1:1 from
//! vpu_driver/source/command/barrier_command.{hpp,cpp} (33 + 25 lines).

#![allow(dead_code)]

use std::sync::Arc;

use crate::fw::*;
use crate::vpu::command::command::{Command, CommandBase, CommandStorage, ScheduleType};

pub struct VpuBarrierCommand {
    base: CommandBase,
}

impl VpuBarrierCommand {
    /// barrier_command.cpp:12-19 ctor.
    pub fn new() -> VpuBarrierCommand {
        let mut cmd = VpuCmdBarrier::default();
        cmd.header.type_ = VPU_CMD_BARRIER;
        cmd.header.size = std::mem::size_of::<VpuCmdBarrier>() as u16;

        let base = CommandBase::new(ScheduleType::Generic);
        *base.command.borrow_mut() = CommandStorage::Barrier(cmd);
        VpuBarrierCommand { base }
    }

    /// barrier_command.cpp:21-23 create.
    pub fn create() -> Arc<VpuBarrierCommand> {
        Arc::new(VpuBarrierCommand::new())
    }
}

impl Default for VpuBarrierCommand {
    fn default() -> Self {
        VpuBarrierCommand::new()
    }
}

impl Command for VpuBarrierCommand {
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

    // barrier_command.cpp:14-18 — type/size of the committed barrier.
    #[test]
    fn barrier_header() {
        let cmd = VpuBarrierCommand::create();
        assert_eq!(cmd.get_command_type(), VPU_CMD_BARRIER);
        assert_eq!(cmd.get_commit_size(), 8);
        assert!(!cmd.is_synchronize_command());
    }
}
