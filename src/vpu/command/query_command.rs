//! VPUQueryCommand (+ Begin/End), translated 1:1 from
//! vpu_driver/source/command/query_command.{hpp,cpp} (69 + 92 lines).

#![allow(dead_code)]

use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::command::{Command, CommandBase, CommandStorage, ScheduleType};
use crate::vpu::log::LOGM_VPU_CMD;

/// query_command.hpp:21-35 class VPUQueryCommand (protected base).
pub struct VpuQueryCommand {
    base: CommandBase,
}

impl VpuQueryCommand {
    /// query_command.cpp:55-80 ctor.
    pub fn new(
        cmd_type: u16,
        group_mask: u32,
        data_address: *mut c_void,
        bo: Arc<VpuBufferObject>,
        metric_data_address: u64,
    ) -> VpuQueryCommand {
        // dataAddress       - table address containing pointers to buffers
        //                      storing metric data
        // metricDataAddress - VPU address of the table containing pointers
        //                      to buffers storing metric data
        log_m!(
            LOGM_VPU_CMD,
            "Query {} command args: \n\tgroupMask: {}, dataAddress: {:p}, metricDataAddress {} ({:#x})",
            Self::get_query_command_str(cmd_type),
            group_mask,
            data_address,
            metric_data_address,
            metric_data_address
        );

        let mut cmd = VpuCmdMetricQuery::default();
        cmd.header.type_ = cmd_type;
        cmd.header.size = std::mem::size_of::<VpuCmdMetricQuery>() as u16;
        cmd.metric_group_type = group_mask;
        cmd.metric_data_address = metric_data_address;

        let base = CommandBase::new(ScheduleType::Generic);
        *base.command.borrow_mut() = CommandStorage::MetricQuery(cmd);
        base.append_associate_buffer_object(&bo);
        VpuQueryCommand { base }
    }

    /// query_command.cpp:82-90 getQueryCommandStr.
    fn get_query_command_str(cmd_type: u16) -> &'static str {
        if cmd_type == VPU_CMD_METRIC_QUERY_BEGIN {
            "Begin"
        } else if cmd_type == VPU_CMD_METRIC_QUERY_END {
            "End"
        } else {
            "Unknown"
        }
    }
}

impl Command for VpuQueryCommand {
    fn base(&self) -> &CommandBase {
        &self.base
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// query_command.hpp:37-51 VPUQueryBeginCommand — the C++ subclasses only
/// pin the command type; here they are constructors on VpuQueryCommand
/// (judgment call: Rust has no non-virtual subclassing; the type pair is
/// (VpuQueryCommand, cmd_type) exactly as the C++ ctor arg encodes).
pub struct VpuQueryBeginCommand;

impl VpuQueryBeginCommand {
    /// query_command.cpp:15-34 create.
    pub fn create(
        group_mask: u32,
        data_address: *mut c_void,
        data_bo: Arc<VpuBufferObject>,
    ) -> Option<Arc<VpuQueryCommand>> {
        if data_address.is_null() {
            log_e!("Failed to initialize VPUQueryBeginCommand dataAddress or dataBo are nullptr");
            return None;
        }

        let metric_data_addr = data_bo.get_vpu_addr_of(data_address);
        if metric_data_addr == 0 {
            log_e!("dataAddress pointer {:p} is in invalid range", data_address);
            return None;
        }

        Some(Arc::new(VpuQueryCommand::new(
            VPU_CMD_METRIC_QUERY_BEGIN,
            group_mask,
            data_address,
            data_bo,
            metric_data_addr,
        )))
    }
}

/// query_command.hpp:53-67 VPUQueryEndCommand.
pub struct VpuQueryEndCommand;

impl VpuQueryEndCommand {
    /// query_command.cpp:36-53 create.
    pub fn create(
        group_mask: u32,
        data_address: *mut c_void,
        data_bo: Arc<VpuBufferObject>,
    ) -> Option<Arc<VpuQueryCommand>> {
        if data_address.is_null() {
            log_e!("Failed to initialize VPUQueryEndCommand dataAddress or dataBo are nullptr");
            return None;
        }
        let metric_data_addr = data_bo.get_vpu_addr_of(data_address);
        if metric_data_addr == 0 {
            log_e!("dataAddress pointer {:p} is in invalid range", data_address);
            return None;
        }
        Some(Arc::new(VpuQueryCommand::new(
            VPU_CMD_METRIC_QUERY_END,
            group_mask,
            data_address,
            data_bo,
            metric_data_addr,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // query_command.cpp:55-80 — begin/end command shape; the committed
    // struct is 16 bytes with the metric table vpu address.
    #[test]
    fn query_command_shape() {
        let bo = crate::vpu::command::test_util::make_bo(64);
        let ptr = bo.get_base_pointer() as *mut c_void;
        let begin = VpuQueryBeginCommand::create(0x3, ptr, bo.clone()).unwrap();
        assert_eq!(begin.get_command_type(), VPU_CMD_METRIC_QUERY_BEGIN);
        assert_eq!(begin.get_commit_size(), 16);

        let end = VpuQueryEndCommand::create(0x3, ptr, bo).unwrap();
        assert_eq!(end.get_command_type(), VPU_CMD_METRIC_QUERY_END);

        // Out-of-range data address -> None (query_command.cpp:24-28).
        let bo2 = crate::vpu::command::test_util::make_bo(64);
        assert!(VpuQueryBeginCommand::create(0x3, std::ptr::null_mut(), bo2).is_none());
    }
}
