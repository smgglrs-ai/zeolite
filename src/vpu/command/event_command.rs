//! VPUEventCommand (+ Signal/Wait/Reset/Counter variants), translated 1:1
//! from vpu_driver/source/command/event_command.{hpp,cpp} (117 + 135
//! lines).
//!
//! Judgment call: VPUEventResetCommand/VPUEventSignalCommand/
//! VPUEventWaitCommand/VPUCounterEventSignalCommand/VPUCounterEventWaitCommand
//! are C++ subclasses that only pin ctor arguments (event_command.hpp:67-116);
//! here they are associated constructors on VpuCommandBuffer's single
//! VpuEventCommand type — the (sType, cmdType, eventState) triples are
//! identical.

#![allow(dead_code)]

use std::os::raw::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::command::{Command, CommandBase, CommandStorage, ScheduleType};
use crate::vpu::log::LOGM_VPU_CMD;

/// event_command.hpp:25 KMDEventDataType.
pub type KmdEventDataType = u64;

/// event_command.hpp:26-33 enum State.
pub const STATE_EVENT_INITIAL: KmdEventDataType = 0;
pub const STATE_DEVICE_RESET: KmdEventDataType = 1;
pub const STATE_HOST_RESET: KmdEventDataType = 2;
pub const STATE_WAIT: KmdEventDataType = 3;
pub const STATE_DEVICE_SIGNAL: KmdEventDataType = 4;
pub const STATE_HOST_SIGNAL: KmdEventDataType = 5;

/// event_command.hpp:35-38 struct JsmEventData.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JsmEventData {
    /// enum KMDEventDataType
    pub event: u64,
    /// Unused
    pub reserved: [u64; 7],
}

pub struct VpuEventCommand {
    base: CommandBase,
}

impl VpuEventCommand {
    /// event_command.cpp:15-34 create — the eventState-variant factory.
    pub fn create(
        s_type: ScheduleType,
        cmd_type: u16,
        event_heap_ptr: *mut KmdEventDataType,
        event_heap_bo: Arc<VpuBufferObject>,
        event_state: KmdEventDataType,
    ) -> Option<Arc<VpuEventCommand>> {
        if event_heap_ptr.is_null() {
            log_e!(
                "Failed to initialize {} Event cmd because eventHeapPtr or eventHeapBo are nullptr",
                Self::get_event_command_str(cmd_type, event_state)
            );
            return None;
        }

        if !event_heap_bo.is_in_range(event_heap_ptr as *const c_void) {
            log_e!(
                "Pointer {:p} is not allocated within buffer",
                event_heap_ptr
            );
            return None;
        }

        log_m!(
            LOGM_VPU_CMD,
            "{} event ptr: {:p}",
            Self::get_event_command_str(cmd_type, event_state),
            event_heap_ptr
        );
        Some(Arc::new(VpuEventCommand::new_event_state(
            s_type,
            cmd_type,
            event_heap_ptr,
            event_heap_bo,
            event_state,
        )))
    }

    /// event_command.cpp:36-51 ctor (eventState variant).
    pub fn new_event_state(
        sch_type: ScheduleType,
        cmd_type: u16,
        event_heap_ptr: *mut KmdEventDataType,
        event_heap_bo: Arc<VpuBufferObject>,
        event_state: KmdEventDataType,
    ) -> VpuEventCommand {
        let mut cmd = VpuCmdFence::default();
        cmd.header.type_ = cmd_type;
        cmd.header.size = std::mem::size_of::<VpuCmdFence>() as u16;
        cmd.value = event_state;
        cmd.flags = 0; // default wait/signal behavior
        cmd.offset = event_heap_bo.get_vpu_addr_of(event_heap_ptr as *const c_void);

        let base = CommandBase::new(sch_type);
        *base.command.borrow_mut() = CommandStorage::Fence(cmd);
        base.append_associate_buffer_object(&event_heap_bo);
        VpuEventCommand { base }
    }

    /// event_command.cpp:53-75 ctor (counterValue variant).
    pub fn new_counter_value(
        sch_type: ScheduleType,
        cmd_type: u16,
        event_heap_ptr: *mut KmdEventDataType,
        event_heap_bo: Arc<VpuBufferObject>,
        counter_value: &AtomicU64,
    ) -> VpuEventCommand {
        let mut cmd = VpuCmdFence::default();
        cmd.header.type_ = cmd_type;
        cmd.header.size = std::mem::size_of::<VpuCmdFence>() as u16;
        if cmd_type == VPU_CMD_FENCE_SIGNAL {
            // increment the counter value for the next wait command
            counter_value.fetch_add(1, Ordering::Relaxed);
            // increment the current fence value by 1 instead of overwriting it
            cmd.value = 0x1;
            cmd.flags = VPU_CMD_FENCE_SIGNAL_INCREMENT_BY_N_MASK;
        } else {
            cmd.value = counter_value.load(Ordering::Relaxed);
        }
        cmd.offset = event_heap_bo.get_vpu_addr_of(event_heap_ptr as *const c_void);

        let base = CommandBase::new(sch_type);
        *base.command.borrow_mut() = CommandStorage::Fence(cmd);
        base.append_associate_buffer_object(&event_heap_bo);
        VpuEventCommand { base }
    }

    /// event_command.cpp:77-90 getEventCommandStr.
    fn get_event_command_str(cmd_type: u16, event_state: KmdEventDataType) -> &'static str {
        if cmd_type == VPU_CMD_FENCE_SIGNAL {
            if event_state == STATE_DEVICE_RESET {
                "Reset"
            } else {
                "Signal"
            }
        } else if cmd_type == VPU_CMD_FENCE_WAIT {
            "Wait"
        } else {
            "Unknown"
        }
    }

    // ------------------------------------------------------------------
    // The C++ subclasses (event_command.hpp:67-116, cpp:92-133).
    // ------------------------------------------------------------------

    /// event_command.hpp:67-77 VPUEventResetCommand::create.
    pub fn create_reset(
        event_heap_ptr: *mut KmdEventDataType,
        event_heap_bo: Arc<VpuBufferObject>,
    ) -> Option<Arc<VpuEventCommand>> {
        VpuEventCommand::create(
            ScheduleType::Generic,
            VPU_CMD_FENCE_SIGNAL,
            event_heap_ptr,
            event_heap_bo,
            STATE_DEVICE_RESET,
        )
    }

    /// event_command.hpp:79-89 VPUEventSignalCommand::create.
    pub fn create_signal(
        event_heap_ptr: *mut KmdEventDataType,
        event_heap_bo: Arc<VpuBufferObject>,
    ) -> Option<Arc<VpuEventCommand>> {
        VpuEventCommand::create(
            ScheduleType::Synchronize,
            VPU_CMD_FENCE_SIGNAL,
            event_heap_ptr,
            event_heap_bo,
            STATE_DEVICE_SIGNAL,
        )
    }

    /// event_command.hpp:91-101 VPUEventWaitCommand::create.
    pub fn create_wait(
        event_heap_ptr: *mut KmdEventDataType,
        event_heap_bo: Arc<VpuBufferObject>,
    ) -> Option<Arc<VpuEventCommand>> {
        VpuEventCommand::create(
            ScheduleType::Generic,
            VPU_CMD_FENCE_WAIT,
            event_heap_ptr,
            event_heap_bo,
            STATE_WAIT,
        )
    }

    /// event_command.cpp:92-112 VPUCounterEventSignalCommand::create.
    pub fn create_counter_signal(
        event_heap_ptr: *mut KmdEventDataType,
        event_heap_bo: Arc<VpuBufferObject>,
        counter_value: &AtomicU64,
    ) -> Option<Arc<VpuEventCommand>> {
        if event_heap_ptr.is_null() {
            log_e!(
                "Failed to initialize {} Event cmd because eventHeapPtr or eventHeapBo are nullptr",
                "VPUCounterEventSignalCommand"
            );
            return None;
        }

        if !event_heap_bo.is_in_range(event_heap_ptr as *const c_void) {
            log_e!(
                "Pointer {:p} is not allocated within buffer",
                event_heap_ptr
            );
            return None;
        }

        Some(Arc::new(VpuEventCommand::new_counter_value(
            ScheduleType::Synchronize,
            VPU_CMD_FENCE_SIGNAL,
            event_heap_ptr,
            event_heap_bo,
            counter_value,
        )))
    }

    /// event_command.cpp:114-133 VPUCounterEventWaitCommand::create.
    pub fn create_counter_wait(
        event_heap_ptr: *mut KmdEventDataType,
        event_heap_bo: Arc<VpuBufferObject>,
        counter_value: &AtomicU64,
    ) -> Option<Arc<VpuEventCommand>> {
        if event_heap_ptr.is_null() {
            log_e!(
                "Failed to initialize {} Event cmd because eventHeapPtr or eventHeapBo are nullptr",
                "VPUCounterEventWaitCommand"
            );
            return None;
        }

        if !event_heap_bo.is_in_range(event_heap_ptr as *const c_void) {
            log_e!(
                "Pointer {:p} is not allocated within buffer",
                event_heap_ptr
            );
            return None;
        }

        Some(Arc::new(VpuEventCommand::new_counter_value(
            ScheduleType::Generic,
            VPU_CMD_FENCE_WAIT,
            event_heap_ptr,
            event_heap_bo,
            counter_value,
        )))
    }
}

impl Command for VpuEventCommand {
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

    // event_command.hpp:39 static_assert(sizeof(JsmEventData) % 64 == 0).
    #[test]
    fn jsm_event_data_size() {
        assert_eq!(std::mem::size_of::<JsmEventData>(), 64);
        assert_eq!(std::mem::size_of::<JsmEventData>() % 64, 0);
    }

    // event_command.hpp:26-33 State values.
    #[test]
    fn event_state_values() {
        assert_eq!(STATE_EVENT_INITIAL, 0);
        assert_eq!(STATE_DEVICE_RESET, 1);
        assert_eq!(STATE_HOST_RESET, 2);
        assert_eq!(STATE_WAIT, 3);
        assert_eq!(STATE_DEVICE_SIGNAL, 4);
        assert_eq!(STATE_HOST_SIGNAL, 5);
    }

    // event_command.cpp:36-51 — signal: Synchronize + FENCE_SIGNAL +
    // STATE_DEVICE_SIGNAL; wait: Generic + FENCE_WAIT + STATE_WAIT.
    #[test]
    fn event_command_variants() {
        let bo = crate::vpu::command::test_util::make_bo(128);
        let ptr = bo.get_base_pointer() as *mut KmdEventDataType;

        let signal = VpuEventCommand::create_signal(ptr, bo.clone()).unwrap();
        assert!(signal.is_synchronize_command());
        assert_eq!(signal.get_command_type(), VPU_CMD_FENCE_SIGNAL);
        assert_eq!(signal.get_commit_size(), 24);

        let wait = VpuEventCommand::create_wait(ptr, bo.clone()).unwrap();
        assert!(!wait.is_synchronize_command());
        assert_eq!(wait.get_command_type(), VPU_CMD_FENCE_WAIT);

        let reset = VpuEventCommand::create_reset(ptr, bo.clone()).unwrap();
        assert_eq!(reset.get_command_type(), VPU_CMD_FENCE_SIGNAL);

        // event_command.cpp:53-75 — counter signal increments the counter,
        // sets value=1 and the INCREMENT_BY_N flag; wait snapshots it.
        let counter = AtomicU64::new(0);
        let cs = VpuEventCommand::create_counter_signal(ptr, bo.clone(), &counter).unwrap();
        assert_eq!(counter.load(Ordering::Relaxed), 1);
        let bytes = cs.get_commit_stream();
        assert_eq!(
            u32::from_ne_bytes(bytes[4..8].try_into().unwrap()),
            VPU_CMD_FENCE_SIGNAL_INCREMENT_BY_N_MASK
        );
        assert_eq!(u64::from_ne_bytes(bytes[16..24].try_into().unwrap()), 1);

        let cw = VpuEventCommand::create_counter_wait(ptr, bo, &counter).unwrap();
        assert_eq!(cw.get_command_type(), VPU_CMD_FENCE_WAIT);
        let bytes = cw.get_commit_stream();
        assert_eq!(u64::from_ne_bytes(bytes[16..24].try_into().unwrap()), 1);
    }
}
