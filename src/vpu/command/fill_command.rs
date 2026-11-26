//! VPUFillCommand, translated 1:1 from
//! vpu_driver/source/command/fill_command.{hpp,cpp} (37 + 53 lines).

#![allow(dead_code)]

use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::command::{Command, CommandBase, CommandStorage, ScheduleType};
use crate::vpu::log::LOGM_VPU_CMD;

pub struct VpuFillCommand {
    base: CommandBase,
}

impl VpuFillCommand {
    /// fill_command.cpp:19-34 create.
    pub fn create(
        dst_ptr: *mut c_void,
        dst_bo: Arc<VpuBufferObject>,
        size: u64,
        fill_pattern: u32,
    ) -> Option<Arc<VpuFillCommand>> {
        if !dst_bo.is_in_range(dst_ptr as *const c_void) {
            log_e!("Pointer {:p} is not allocated within buffer", dst_ptr);
            return None;
        }

        if !dst_bo
            .is_in_range(unsafe { (dst_ptr as *const u8).add(size as usize - 1) } as *const c_void)
        {
            log_e!("Requested fill size {} larger than allocated memory", size);
            return None;
        }

        Some(Arc::new(VpuFillCommand::new(
            dst_ptr,
            dst_bo,
            size,
            fill_pattern,
        )))
    }

    /// fill_command.cpp:36-52 ctor.
    pub fn new(
        dst_ptr: *mut c_void,
        dst_bo: Arc<VpuBufferObject>,
        size: u64,
        fill_pattern: u32,
    ) -> VpuFillCommand {
        let mut cmd = VpuCmdMemoryFill::default();
        cmd.header.type_ = VPU_CMD_MEMORY_FILL;
        cmd.header.size = std::mem::size_of::<VpuCmdMemoryFill>() as u16;
        cmd.start_address = dst_bo.get_vpu_addr_of(dst_ptr as *const c_void);
        cmd.size = size;
        cmd.fill_pattern = fill_pattern;

        let base = CommandBase::new(ScheduleType::Generic);
        *base.command.borrow_mut() = CommandStorage::MemoryFill(cmd);
        base.append_associate_buffer_object(&dst_bo);
        log_m!(LOGM_VPU_CMD, "Fill Command successfully created!");
        VpuFillCommand { base }
    }
}

impl Command for VpuFillCommand {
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

    // fill_command.cpp:19-31 — range checks reject out-of-buffer fills.
    #[test]
    fn fill_command_range_checks() {
        let bo = crate::vpu::command::test_util::make_bo(64);
        let ptr = bo.get_base_pointer() as *mut c_void;
        assert!(VpuFillCommand::create(ptr, bo.clone(), 64, 0xAA).is_some());
        assert!(VpuFillCommand::create(unsafe { ptr.add(1) }, bo.clone(), 64, 0xAA).is_none());
        assert!(
            VpuFillCommand::create(bo.get_base_pointer() as *mut c_void, bo, 65, 0xAA).is_none()
        );
    }

    // fill_command.cpp:42-49 — the committed command.
    #[test]
    fn fill_command_header() {
        let bo = crate::vpu::command::test_util::make_bo(64);
        let cmd = VpuFillCommand::new(bo.get_base_pointer() as *mut c_void, bo, 64, 0xAABB_CCDD);
        assert_eq!(cmd.get_command_type(), VPU_CMD_MEMORY_FILL);
        assert_eq!(cmd.get_commit_size(), 32);
        assert_eq!(cmd.get_associate_buffer_objects().len(), 1);
    }
}
