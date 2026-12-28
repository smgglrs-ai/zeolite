//! Command buffer construction and submission.
//!
//! 1:1 translation of the PRODUCTION UMD command buffer
//! (umd/vpu_driver/source/command/command_buffer.{cpp,hpp}), not the
//! simplified kmd-test layout: the batch buffer uses the CommandHeader
//! layout with the context save area at offset 0, the fence value at 64,
//! the vpu_cmd_buffer_header at 128, internal-sync fences at 176, and the
//! command list at 224 (command_buffer.hpp:178-186). A fence-sized trailing
//! NOP is always appended after the last command (command_buffer.cpp:96-101)
//! and api_version is set (command_buffer.cpp:137).
//!
//! The copy-command builder keeps the kmd-test descriptor-heap approach
//! (kmd_test.cpp:1485-1511) — proven on hardware by Phase A.

use std::io;

use crate::bo::{Bo, BoUsage};
use crate::device::Device;
use crate::fw::*;

/// CommandHeader offsets (command_buffer.hpp:178-186).
pub const OFF_CONTEXT_SAVE_AREA: usize = 0;
pub const OFF_FENCE_VALUE: usize = 64;
pub const OFF_HEADER: usize = 128;
pub const OFF_INTERNAL_SYNC: usize = 176;
pub const OFF_COMMAND_LIST: usize = 224;

/// offsetof(CommandHeader, commandList) - offsetof(CommandHeader, header)
/// (command_buffer.cpp:133).
const BB_CMD_OFFSET: u32 = (OFF_COMMAND_LIST - OFF_HEADER) as u32;

#[allow(dead_code)]
fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

pub struct CmdBuffer {
    pub bo: Bo,
    /// Offset of the next command to append (from BO base).
    end: usize,
    /// Referenced GEM handles; index 0 is this buffer (KMD requirement).
    handles: Vec<u32>,
    preempt_buffer_index: u32,
}

impl CmdBuffer {
    /// VPUCommandBuffer::allocateCommandBuffer — the buffer is zeroed
    /// ("required for backward/forward compatibility with the firmware",
    /// command_buffer.cpp:127) and the command list starts at offset 224.
    pub fn create(dev: &Device, size: usize) -> io::Result<CmdBuffer> {
        let bo = Bo::create(dev, size, BoUsage::BatchBuffer)?; // CachedFw
        let mut cb = CmdBuffer {
            bo,
            end: OFF_COMMAND_LIST,
            handles: Vec::new(),
            preempt_buffer_index: 0,
        };
        cb.bo.as_mut_slice().fill(0);
        cb.handles.push(cb.bo.handle);
        Ok(cb)
    }

    pub fn add_handle(&mut self, handle: u32) -> u32 {
        match self.handles.iter().position(|&h| h == handle) {
            Some(i) => i as u32,
            None => {
                self.handles.push(handle);
                (self.handles.len() - 1) as u32
            }
        }
    }

    pub fn set_preempt_buffer(&mut self, bo: &Bo) {
        self.preempt_buffer_index = self.add_handle(bo.handle);
    }

    fn add_cmd_raw(&mut self, type_: u16, size: u16) -> Option<usize> {
        if self.end + size as usize > self.bo.size {
            return None;
        }
        let off = self.end;
        let slice = self.bo.as_mut_slice();
        slice[off..off + 4].copy_from_slice(&(type_ as u32 | (size as u32) << 16).to_le_bytes());
        self.end += size as usize;
        Some(off)
    }

    fn add_cmd<T>(&mut self, type_: u16) -> Option<usize> {
        self.add_cmd_raw(type_, std::mem::size_of::<T>() as u16)
    }

    fn patch<T>(&mut self, off: usize, f: impl FnOnce(&mut T)) {
        let slice = self.bo.as_mut_slice();
        let cmd = unsafe { &mut *(slice.as_mut_ptr().add(off) as *mut T) };
        f(cmd);
    }

    /// CmdBuffer::add_cmd + copy_desc_fill (kmd_test.cpp:1470-1511), 40xx
    /// descriptor variant. The descriptor lives in a separate heap BO.
    pub fn add_copy_cmd(
        &mut self,
        desc: &mut Bo,
        desc_offset: usize,
        src: &Bo,
        src_offset: u64,
        dst: &Bo,
        dst_offset: u64,
        length: u32,
    ) -> Result<(), &'static str> {
        let off = self
            .add_cmd::<VpuCmdCopyBuffer>(VPU_CMD_COPY)
            .ok_or("command buffer overflow")?;
        let desc_addr = desc.vpu_addr + desc_offset as u64;
        let (src_addr, dst_addr) = (src.vpu_addr + src_offset, dst.vpu_addr + dst_offset);
        self.patch::<VpuCmdCopyBuffer>(off, |cmd| {
            cmd.desc_start_offset = desc_addr;
            cmd.desc_count = 1;
        });
        let dslice = desc.as_mut_slice();
        assert!(
            desc_offset + std::mem::size_of::<VpuCmdCopyDescriptor40xx>() <= dslice.len(),
            "descriptor heap overflow"
        );
        let d = unsafe {
            &mut *(dslice.as_mut_ptr().add(desc_offset) as *mut VpuCmdCopyDescriptor40xx)
        };
        *d = VpuCmdCopyDescriptor40xx {
            src_address: src_addr,
            dst_address: dst_addr,
            size: length,
            ..Default::default()
        };
        self.add_handle(desc.handle);
        self.add_handle(src.handle);
        self.add_handle(dst.handle);
        Ok(())
    }

    pub fn add_fence_signal_cmd(&mut self, fence: &Bo, offset: u64, value: u64) {
        let off = self
            .add_cmd::<VpuCmdFence>(VPU_CMD_FENCE_SIGNAL)
            .expect("command buffer overflow");
        let addr = fence.vpu_addr + offset;
        self.patch::<VpuCmdFence>(off, |cmd| {
            cmd.offset = addr;
            cmd.value = value;
            cmd.flags = 0;
        });
        self.add_handle(fence.handle);
    }

    /// VPUInferenceExecute ctor (inference_execute.cpp:31-48).
    pub fn add_inference_execute_cmd(&mut self, inference_id: u64, hpi_addr: u64, hpi_size: u32) {
        let off = self
            .add_cmd::<VpuCmdInferenceExecute>(VPU_CMD_INFERENCE_EXECUTE)
            .expect("command buffer overflow");
        self.patch::<VpuCmdInferenceExecute>(off, |cmd| {
            cmd.inference_id = inference_id;
            cmd.host_mapped_inference = VpuCmdResourceDescriptor {
                address: hpi_addr,
                width: hpi_size,
                reserved_0: 0,
            };
        });
    }

    /// initHeader + the trailing command (command_buffer.cpp:96-137). The
    /// in-order queue path replaces the fence-sized NOP with a self fence
    /// signal writing STATE_DEVICE_SIGNAL (=4, event_command.hpp:26-33) to
    /// the CommandHeader's fenceValue slot (job.cpp:82-85 addSelfSignalAtTail
    /// -> VPUEventSignalCommand). cmdSize includes it; cmd_buffer_size counts
    /// from the header.
    fn finish(&mut self) {
        // Trailing self-signal: VPU_CMD_FENCE_SIGNAL to fenceValue@64.
        let off = self
            .add_cmd_raw(
                VPU_CMD_FENCE_SIGNAL,
                std::mem::size_of::<VpuCmdFence>() as u16,
            )
            .expect("command buffer overflow");
        let fence_addr = self.bo.vpu_addr + OFF_FENCE_VALUE as u64;
        self.patch::<VpuCmdFence>(off, |cmd| {
            cmd.offset = fence_addr;
            cmd.value = 4; // STATE_DEVICE_SIGNAL
            cmd.flags = 0;
        });

        let cmd_size = self.end - OFF_COMMAND_LIST;
        let vpu_addr = self.bo.vpu_addr;
        let slice = self.bo.as_mut_slice();
        let hdr = unsafe { &mut *(slice.as_mut_ptr().add(OFF_HEADER) as *mut VpuCmdBufferHeader) };
        hdr.cmd_offset = BB_CMD_OFFSET;
        hdr.cmd_buffer_size = BB_CMD_OFFSET + cmd_size as u32;
        hdr.context_save_area_address = vpu_addr + OFF_CONTEXT_SAVE_AREA as u64;
        hdr.api_version = (VPU_JSM_JOB_CMD_API_VER_MAJOR << 16) | VPU_JSM_JOB_CMD_API_VER_MINOR;
    }

    /// Legacy context-based submit (vpu_command_queue.cpp:110-130).
    /// commands_offset = offsetof(CommandHeader, header) = 128.
    pub fn submit(&mut self, dev: &Device, engine: u32, priority: u32) -> io::Result<()> {
        self.finish();
        dev.submit(&self.handles, engine, OFF_HEADER as u32, priority)
    }

    /// Managed command-queue submit (vpu_command_queue.cpp:174-187).
    /// preempt_buffer_index 0 makes the KMD allocate the preemption buffer.
    pub fn cmdq_submit(&mut self, dev: &Device, cmdq_id: u32) -> io::Result<()> {
        self.finish();
        dev.cmdq_submit(
            &self.handles,
            cmdq_id,
            OFF_HEADER as u32,
            self.preempt_buffer_index,
        )
    }

    /// CmdBuffer::wait — BO_WAIT on the command buffer.
    pub fn wait(&self, dev: &Device, timeout_ms: u64) -> io::Result<u32> {
        let deadline = Device::monotonic_ns() + (timeout_ms as i64) * 1_000_000;
        dev.bo_wait(self.bo.handle, deadline)
    }
}
