//! VPUJob, translated 1:1 from
//! vpu_driver/source/command/job.{hpp,cpp} (111 + 207 lines).
//!
//! The submit paths themselves live in vpu_command_queue.cpp (Stage 3);
//! this struct carries everything the queues call: getCommandBuffers,
//! updateOnSubmit, makeInOrder/stripInOrder, waitForCompletion.

#![allow(dead_code)]

use std::sync::Arc;

use crate::log_e;
use crate::log_m;
use crate::uapi::DRM_IVPU_JOB_STATUS_SUCCESS;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::command::Command;
use crate::vpu::command::command_buffer::VpuCommandBuffer;
use crate::vpu::command::{CommandSlice, VpuDeviceContext};
use crate::vpu::log::LOGM_VPU_JOB;

pub struct VpuJob {
    ctx: Arc<dyn VpuDeviceContext>,

    cmd_buffers: Vec<Box<VpuCommandBuffer>>,
    commands: Vec<Arc<dyn Command>>,
    closed: bool,
    has_in_order_workload: bool,
}

impl VpuJob {
    /// job.cpp:20-21 ctor.
    pub fn new(ctx: Arc<dyn VpuDeviceContext>) -> VpuJob {
        VpuJob {
            ctx,
            cmd_buffers: Vec::new(),
            commands: Vec::new(),
            closed: false,
            has_in_order_workload: false,
        }
    }

    /// job.cpp:23-31 updateOnSubmit.
    pub fn update_on_submit(&mut self) -> bool {
        for cmd_buffer in &self.cmd_buffers {
            if !cmd_buffer.update_commands() {
                return false;
            }
        }

        true
    }

    /// job.cpp:33-65 closeCommands — allocate VPUCommandBuffers over the
    /// command deque, splitting at synchronize commands.
    pub fn close_commands(&mut self) -> bool {
        if self.is_closed() {
            return true;
        }

        if !self.cmd_buffers.is_empty() {
            log_e!("Failed to close the job because of dirty state");
            return false;
        }

        log_m!(
            LOGM_VPU_JOB,
            "Schedule commands, number of commands {}",
            self.commands.len()
        );

        let mut last_event_bo: Option<Arc<VpuBufferObject>> = None;
        let mut it = 0usize;
        while it < self.commands.len() {
            let next = self.schedule_commands(it);

            log_m!(
                LOGM_VPU_JOB,
                "Passing {} commands to command buffer",
                next - it
            );

            let last = next == self.commands.len();
            if !self.create_command_buffer(it, next, &mut last_event_bo, last) {
                log_e!("Failed to initialize command buffer");
                return false;
            }
            it = next;
        }

        self.closed = true;
        true
    }

    /// job.cpp:67-96 makeInOrder.
    pub fn make_in_order(&mut self, wait_for: &mut Option<Arc<VpuBufferObject>>) -> bool {
        if self.cmd_buffers.is_empty() {
            return false;
        }

        if let Some(wait_bo) = wait_for.clone() {
            if Arc::ptr_eq(&wait_bo, &self.cmd_buffers[0].get_buffer()) {
                if !self.cmd_buffers[0].wait_for_completion(i64::MAX) {
                    return false;
                }
                self.cmd_buffers[0].reset_fence_value();
                *wait_for = None;
            }
        }

        if !self.cmd_buffers[0].add_wait_at_head(wait_for.clone(), true) {
            log_e!("Failed to append synchronization to the first command buffer");
            return false;
        }
        let last = self.cmd_buffers.len() - 1;
        if !self.cmd_buffers[last].add_self_signal_at_tail() {
            log_e!("Failed to append synchronization to the last command buffer");
            return false;
        }

        *wait_for = Some(self.cmd_buffers[last].get_buffer());
        self.has_in_order_workload = true;

        self.cmd_buffers[0].print_command_buffer("InOrder patching(front)");
        if 0 != last {
            self.cmd_buffers[last].print_command_buffer("InOrder patching(back)");
        }

        true
    }

    /// job.cpp:98-106 stripInOrder.
    pub fn strip_in_order(&mut self) -> bool {
        if !self.is_closed() {
            return false;
        }
        self.cmd_buffers.clear();
        self.has_in_order_workload = false;
        self.closed = false;
        self.close_commands()
    }

    /// job.cpp:108-129 createCommandBuffer.
    fn create_command_buffer(
        &mut self,
        begin: usize,
        end: usize,
        last_event_bo: &mut Option<Arc<VpuBufferObject>>,
        last: bool,
    ) -> bool {
        let slice: CommandSlice = &self.commands[begin..end];
        let cmd_buffer = match VpuCommandBuffer::allocate_command_buffer(&self.ctx, slice) {
            Some(cb) => cb,
            None => {
                log_e!("Failed to allocate VPUCommandBuffer");
                return false;
            }
        };

        if let Some(bo) = last_event_bo.clone() {
            cmd_buffer.add_wait_at_head(Some(bo), false);
        }

        if !last {
            *last_event_bo = Some(cmd_buffer.get_buffer());
            cmd_buffer.add_self_signal_at_tail();
        }
        cmd_buffer.print_command_buffer("Create");
        self.cmd_buffers.push(cmd_buffer);
        true
    }

    /// job.cpp:131-138 waitForCompletion — absolute monotonic deadline (ns).
    pub fn wait_for_completion(&self, timeout_abs_ns: i64) -> bool {
        for cmd_buffer in &self.cmd_buffers {
            if !cmd_buffer.wait_for_completion(timeout_abs_ns) {
                return false;
            }
        }

        self.print_result();
        true
    }

    /// job.cpp:140-146 isSuccess.
    pub fn is_success(&self) -> bool {
        for cmd_buffer in &self.cmd_buffers {
            if !cmd_buffer.is_success() {
                return false;
            }
        }

        true
    }

    /// job.cpp:148-155 getStatus.
    pub fn get_status(&self) -> u64 {
        for cmd_buffer in &self.cmd_buffers {
            let status = cmd_buffer.get_result();
            if status != DRM_IVPU_JOB_STATUS_SUCCESS as u64 {
                return status;
            }
        }
        DRM_IVPU_JOB_STATUS_SUCCESS as u64
    }

    /// job.cpp:157-170 printResult.
    pub fn print_result(&self) {
        for cmd_buffer in &self.cmd_buffers {
            if cmd_buffer.get_result() == DRM_IVPU_JOB_STATUS_SUCCESS as u64 {
                log_m!(
                    LOGM_VPU_JOB,
                    "Command buffer ({:p}): execution is completed with success",
                    cmd_buffer
                );
            } else {
                log_e!(
                    "Command buffer ({:p}): execution failed with status {:#x}, command details:\n{}",
                    cmd_buffer,
                    cmd_buffer.get_result(),
                    cmd_buffer.command_buffer_to_json("Job failed")
                );
            }
        }
    }

    /// job.cpp:172-190 appendCommand.
    pub fn append_command(&mut self, cmd: Arc<dyn Command>) -> bool {
        if self.is_closed() {
            log_e!("Job is already closed");
            return false;
        }

        if !self.cmd_buffers.is_empty() {
            log_e!("CommandBuffers are already allocated");
            return false;
        }

        if cmd.get_commit_size() == 0 {
            log_m!(LOGM_VPU_JOB, "Command is empty, skipping it");
            return true;
        }

        self.commands.push(cmd);
        true
    }

    /// job.cpp:192-205 scheduleCommands — returns the index one past the
    /// first synchronize command (inclusive), or the end.
    fn schedule_commands(&self, begin: usize) -> usize {
        let mut it = begin;
        while it < self.commands.len() {
            if self.commands[it].is_synchronize_command() {
                it += 1;
                break;
            }
            it += 1;
        }
        it
    }

    /// job.hpp:57-59 getCommandBuffers.
    pub fn get_command_buffers(&self) -> &[Box<VpuCommandBuffer>] {
        &self.cmd_buffers
    }

    /// job.hpp:69 getNumCommands.
    pub fn get_num_commands(&self) -> usize {
        self.commands.len()
    }

    /// job.hpp:71 getCommands.
    pub fn get_commands(&self) -> &[Arc<dyn Command>] {
        &self.commands
    }

    /// job.hpp:73-82 getCommand.
    pub fn get_command(&self, index: usize) -> Option<&dyn Command> {
        if index >= self.commands.len() {
            log_e!(
                "Invalid command index {} (number of avail commands {})",
                index,
                self.commands.len()
            );
            return None;
        }

        Some(self.commands[index].as_ref())
    }

    /// job.hpp:83 isClosed.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// job.hpp:84 isInOrder.
    pub fn is_in_order(&self) -> bool {
        self.has_in_order_workload
    }

    /// job.hpp:88-92 addPreemptionBuffer.
    pub fn add_preemption_buffer(&mut self, preemption_buffer: &Arc<VpuBufferObject>) {
        for cmd_buffer in &mut self.cmd_buffers {
            cmd_buffer.add_preemption_buffer(preemption_buffer.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpu::command::event_command::VpuEventCommand;
    use crate::vpu::command::test_util::TestContext;

    fn make_job_with_signal() -> (VpuJob, Arc<VpuBufferObject>) {
        let ctx = TestContext::new();
        let heap = crate::vpu::command::test_util::make_bo(128);
        let mut job = VpuJob::new(ctx);
        job.commands =
            vec![
                VpuEventCommand::create_signal(heap.get_base_pointer() as *mut u64, heap.clone())
                    .unwrap(),
            ];
        (job, heap)
    }

    // job.cpp:33-65 + 67-96 — the makeInOrder state transitions:
    // closeCommands (closed=true, one buffer with trailing NOP), makeInOrder
    // (wait at head, self signal at tail, hasInOrderWorkload), stripInOrder
    // (rebuild without in-order machinery).
    #[test]
    fn make_in_order_state_transitions() {
        let (mut job, _heap) = make_job_with_signal();

        // appendCommand gates (job.cpp:172-190).
        assert!(job.is_closed() == false);
        assert!(job.close_commands());
        assert!(job.is_closed());
        assert!(!job.append_command(
            VpuEventCommand::create_wait(_heap.get_base_pointer() as *mut u64, _heap.clone())
                .unwrap()
        ));

        // makeInOrder with nothing to wait for (job.cpp:67-96): wait at
        // head (cmd_offset -> internalSync), self signal at tail.
        let mut wait_for: Option<Arc<VpuBufferObject>> = None;
        assert!(job.make_in_order(&mut wait_for));
        assert!(job.is_in_order());
        let front = &job.get_command_buffers()[0];
        assert!(wait_for.is_some());
        assert!(Arc::ptr_eq(wait_for.as_ref().unwrap(), &front.get_buffer()));
        // last command replaced NOP with FENCE_SIGNAL (job.cpp:82-85 ->
        // command_buffer.cpp:265-292).
        let commands = front.command_deque_snapshot();
        assert_eq!(
            commands.last().unwrap().get_command_type(),
            crate::fw::VPU_CMD_FENCE_SIGNAL
        );

        // stripInOrder (job.cpp:98-106): rebuild, no in-order workload.
        assert!(job.strip_in_order());
        assert!(!job.is_in_order());
        // stripInOrder -> closeCommands re-closes the job (job.cpp:98-106
        // ends with closeCommands(), which sets closed = true again).
        assert!(job.is_closed());
        assert_eq!(job.get_command_buffers().len(), 1);

        // scheduleCommands: the synchronize command terminates a buffer
        // (job.cpp:192-205).
        let ctx2 = TestContext::new();
        let heap2 = crate::vpu::command::test_util::make_bo(128);
        let mut job2 = VpuJob::new(ctx2);
        job2.commands = vec![
            VpuEventCommand::create_wait(heap2.get_base_pointer() as *mut u64, heap2.clone())
                .unwrap(),
            VpuEventCommand::create_signal(heap2.get_base_pointer() as *mut u64, heap2.clone())
                .unwrap(),
            VpuEventCommand::create_wait(heap2.get_base_pointer() as *mut u64, heap2).unwrap(),
        ];
        assert_eq!(job2.schedule_commands(0), 2); // signal at idx 1 included
        assert_eq!(job2.schedule_commands(2), 3);
    }
}
