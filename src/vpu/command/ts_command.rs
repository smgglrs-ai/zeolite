//! VPUTimeStampCommand, translated 1:1 from
//! vpu_driver/source/command/ts_command.{hpp,cpp} (33 + 52 lines).

#![allow(dead_code)]

use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::command::{Command, CommandBase, CommandStorage, ScheduleType};
use crate::vpu::log::LOGM_VPU_CMD;

pub struct VpuTimestampCommand {
    base: CommandBase,
}

impl VpuTimestampCommand {
    /// ts_command.cpp:19-35 create.
    pub fn create(
        dst_ptr: *mut u64,
        dst_bo: Arc<VpuBufferObject>,
        type_: u32,
    ) -> Option<Arc<VpuTimestampCommand>> {
        if !dst_bo.is_in_range(dst_ptr as *const c_void) {
            log_e!("Pointer {:p} is not allocated within buffer", dst_ptr);
            return None;
        }

        Some(Arc::new(VpuTimestampCommand::new(
            type_,
            dst_bo.get_vpu_addr_of(dst_ptr as *const c_void),
            dst_bo,
        )))
    }

    /// ts_command.cpp:37-50 ctor.
    pub fn new(type_: u32, dst_vpu_addr: u64, dst_bo: Arc<VpuBufferObject>) -> VpuTimestampCommand {
        let mut cmd = VpuCmdTimestamp::default();
        cmd.header.type_ = VPU_CMD_TIMESTAMP;
        cmd.header.size = std::mem::size_of::<VpuCmdTimestamp>() as u16;
        cmd.timestamp_address = dst_vpu_addr;
        cmd.type_ = type_;

        let base = CommandBase::new(ScheduleType::Generic);
        *base.command.borrow_mut() = CommandStorage::Timestamp(cmd);
        base.append_associate_buffer_object(&dst_bo);
        log_m!(LOGM_VPU_CMD, "Timestamp Command successfully created!");
        VpuTimestampCommand { base }
    }
}

impl Command for VpuTimestampCommand {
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

    // ts_command.cpp:41-48 — committed shape.
    #[test]
    fn timestamp_command_shape() {
        let bo = crate::vpu::command::test_util::make_bo(64);
        let cmd =
            VpuTimestampCommand::create(bo.get_base_pointer() as *mut u64, bo.clone(), 1).unwrap();
        assert_eq!(cmd.get_command_type(), VPU_CMD_TIMESTAMP);
        assert_eq!(cmd.get_commit_size(), 16);
        assert_eq!(cmd.get_associate_buffer_objects().len(), 1);

        // Out-of-range pointer is rejected (ts_command.cpp:28-32).
        let other = crate::vpu::command::test_util::make_bo(64);
        let past_end = unsafe { other.get_base_pointer().add(64) } as *mut u64;
        assert!(VpuTimestampCommand::create(past_end, other, 0).is_none());
    }
}
