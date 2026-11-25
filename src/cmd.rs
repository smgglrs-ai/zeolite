//! Command buffer construction and submission.
//!
//! Translated from kmd-test CmdBuffer (kmd_test.cpp:1293-1618): batch-buffer
//! header, command append, referenced-handle tracking, legacy submit,
//! managed-cmdq submit, and BO_WAIT job completion.

use std::io;

use crate::bo::{Bo, BoUsage};
use crate::device::Device;
use crate::fw::*;

pub struct CmdBuffer {
    pub bo: Bo,
    start: usize,
    end: usize,
    handles: Vec<u32>,
    preempt_buffer_index: u32,
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

impl CmdBuffer {
    /// CmdBuffer::create (kmd_test.cpp:1299-1309): batch buffers start zeroed
    /// or the FW may parse garbage (their comment, :1304-1306).
    pub fn create(dev: &Device, size: usize) -> io::Result<CmdBuffer> {
        let bo = Bo::create(dev, size, BoUsage::BatchBuffer)?;
        let mut cb = CmdBuffer {
            bo,
            start: 0,
            end: 0,
            handles: Vec::new(),
            preempt_buffer_index: 0,
        };
        cb.start(0, 0)?;
        Ok(cb)
    }

    /// CmdBuffer::start (kmd_test.cpp:1325-1342): reset to a fresh batch
    /// buffer header; the buffer itself is handle[0].
    pub fn start(&mut self, offset: usize, cmds_offset: u32) -> io::Result<()> {
        self.start = offset;
        let hdr_size = size_of_hdr();
        self.bo
            .as_mut_slice()
            .iter_mut()
            .skip(offset)
            .take(hdr_size)
            .for_each(|b| *b = 0);

        let cmd_offset = if cmds_offset != 0 {
            cmds_offset
        } else {
            hdr_size as u32
        };
        self.write_hdr(|h| h.cmd_offset = cmd_offset);
        self.end = self.start + cmd_offset as usize;
        self.handles.clear();
        self.add_handle(self.bo.handle);
        self.preempt_buffer_index = 0;
        Ok(())
    }

    fn write_hdr(&mut self, f: impl FnOnce(&mut VpuCmdBufferHeader)) {
        let slice = self.bo.as_mut_slice();
        let hdr = unsafe {
            &mut *(slice.as_mut_ptr().add(self.start) as *mut VpuCmdBufferHeader)
        };
        f(hdr);
    }

    fn hdr(&self) -> VpuCmdBufferHeader {
        unsafe { *(self.bo.as_slice().as_ptr().add(self.start) as *const VpuCmdBufferHeader) }
    }

    /// CmdBuffer::add_handle (kmd_test.cpp:1376-1384).
    pub fn add_handle(&mut self, handle: u32) -> u32 {
        match self.handles.iter().position(|&h| h == handle) {
            Some(i) => i as u32,
            None => {
                self.handles.push(handle);
                (self.handles.len() - 1) as u32
            }
        }
    }

    /// CmdBuffer::set_preempt_buffer (kmd_test.cpp:1545-1547).
    pub fn set_preempt_buffer(&mut self, bo: &Bo) {
        self.preempt_buffer_index = self.add_handle(bo.handle);
    }

    /// CmdBuffer::add_cmd (kmd_test.cpp:1357-1370): returns the byte offset of
    /// the freshly appended command (header pre-filled).
    fn add_cmd_raw(&mut self, type_: u16, size: u16) -> Option<usize> {
        // Free space must also cover the context save area (kmd_test.cpp:1386-1389).
        if self.bo.size < VPU_CONTEXT_SAVE_AREA_SIZE + self.end + size as usize {
            return None;
        }
        let off = self.end;
        let slice = self.bo.as_mut_slice();
        slice[off..off + 4].copy_from_slice(&(type_ as u32 | (size as u32) << 16).to_le_bytes());
        self.end += size as usize;
        Some(off)
    }

    fn add_cmd<T>(&mut self, type_: u16) -> Option<usize> {
        self.add_cmd_raw(type_, size_of::<T>() as u16)
    }

    fn patch<T>(&mut self, off: usize, f: impl FnOnce(&mut T)) {
        let slice = self.bo.as_mut_slice();
        let cmd = unsafe { &mut *(slice.as_mut_ptr().add(off) as *mut T) };
        f(cmd);
    }

    /// CmdBuffer::add_copy_cmd + copy_desc_fill (kmd_test.cpp:1470-1511),
    /// 40xx descriptor variant only (Lunar Lake+).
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
        // Fill the 40xx copy descriptor in the descriptor heap.
        let dslice = desc.as_mut_slice();
        assert!(
            desc_offset + size_of::<VpuCmdCopyDescriptor40xx>() <= dslice.len(),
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

    /// CmdBuffer::add_fence_signal_cmd (kmd_test.cpp:1432-1437) with the
    /// absolute-address variant of add_fence_cmd (:1407-1416).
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

    /// CmdBuffer::prepare_bb_hdr (kmd_test.cpp:1513-1532). api_version is left
    /// 0 on purpose (their comment: may break older FW).
    fn prepare_bb_hdr(&mut self) {
        let end = self.end;
        let vpu_addr = self.bo.vpu_addr;
        let start = self.start;
        let size = (end - start) as u32;
        let csa = vpu_addr + align_up(end, VPU_CMD_DATA_ALIGNMENT) as u64;
        self.write_hdr(|h| {
            h.cmd_buffer_size = size;
            h.context_save_area_address = csa;
        });
        let _ = start;
    }

    fn check_space(&self) -> io::Result<()> {
        if align_up(self.end, VPU_CMD_DATA_ALIGNMENT) + VPU_CONTEXT_SAVE_AREA_SIZE
            > self.bo.size
        {
            return Err(io::Error::from_raw_os_error(libc::ENOSPC));
        }
        Ok(())
    }

    /// Legacy context-based submit (kmd_test.cpp:1549-1560). kmd-test forces
    /// the COMPUTE engine (HAS_COPY_ENGINE == 0, :1536-1538).
    pub fn submit(&mut self, dev: &Device, engine: u32, priority: u32) -> io::Result<()> {
        self.check_space()?;
        self.prepare_bb_hdr();
        dev.submit(&self.handles, engine, self.start as u32, priority)
    }

    /// Managed command-queue submit (kmd_test.cpp:1589-1599).
    pub fn cmdq_submit(&mut self, dev: &Device, cmdq_id: u32) -> io::Result<()> {
        self.check_space()?;
        self.prepare_bb_hdr();
        dev.cmdq_submit(
            &self.handles,
            cmdq_id,
            self.start as u32,
            self.preempt_buffer_index,
        )
    }

    /// CmdBuffer::wait (kmd_test.cpp:1601-1618): BO_WAIT on the command
    /// buffer with an absolute monotonic deadline.
    pub fn wait(&self, dev: &Device, timeout_ms: u64) -> io::Result<u32> {
        let deadline = Device::monotonic_ns() + (timeout_ms as i64) * 1_000_000;
        dev.bo_wait(self.bo.handle, deadline)
    }
}

fn size_of_hdr() -> usize {
    std::mem::size_of::<VpuCmdBufferHeader>()
}
