//! VPUCommandBuffer, translated 1:1 from
//! vpu_driver/source/command/command_buffer.{hpp,cpp} (214 + 465 lines),
//! including printCommandBuffer/commandBufferToJson from
//! command_buffer_trace.cpp:109-336 (the dump formatters; the perfetto/io
//! plumbing around them is Stage 6).
//!
//! The CommandHeader layout is load-bearing (verified on hardware):
//! contextSaveArea@0 / fenceValue@64 / reserved@72 / header@128 /
//! internalSync@176 / commandList@224 — pinned by tests below, parallel to
//! the C++ static_asserts (command_buffer.hpp:188-194).

#![allow(dead_code)]
#![allow(unexpected_cfgs)]

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::*;
use crate::log_e;
use crate::log_m;
use crate::log_w;
use crate::uapi::*;
use crate::vpu::buffer_object::{BoType, VpuBufferObject};
use crate::vpu::command::command::Command;
use crate::vpu::command::event_command::{
    KmdEventDataType, STATE_DEVICE_SIGNAL, STATE_HOST_RESET, VpuEventCommand,
};
use crate::vpu::command::inference_execute::VpuInferenceExecute;
use crate::vpu::command::nop_command::VpuNopCommand;
use crate::vpu::command::{get_fw_data_cache_align, CommandSlice, VpuDeviceContext};
use crate::vpu::log::{get_log_level, get_log_mask, INFO, LOGM_VPU_CMD};

/// command_buffer.hpp:177-186 struct CommandHeader — address must be
/// aligned to 64 bytes (FW cache line size).
#[repr(C)]
pub struct CommandHeader {
    pub context_save_area: [u8; VPU_CONTEXT_SAVE_AREA_SIZE],
    pub fence_value: KmdEventDataType,
    pub reserved: [u64; 7],
    pub header: VpuCmdBufferHeader,
    pub internal_sync: [VpuCmdFence; 2],
    pub command_list: [u8; 0],
    /* Last array is descriptors that require address alignment to 64 bytes */
}

// command_buffer.hpp:188-194 — offset static_asserts (also pinned at
// runtime by the tests below).
const _: () = assert!(VPU_CONTEXT_SAVE_AREA_SIZE == 64);
const _: () = assert!(std::mem::size_of::<VpuCmdBufferHeader>() == 48);
const _: () = assert!(std::mem::size_of::<VpuCmdFence>() == 24);

/// offsetof(CommandHeader, ...) — the load-bearing offsets.
pub const OFF_CONTEXT_SAVE_AREA: usize = 0;
pub const OFF_FENCE_VALUE: usize = 64;
pub const OFF_RESERVED: usize = 72;
pub const OFF_HEADER: usize = 128;
pub const OFF_INTERNAL_SYNC: usize = 176;
pub const OFF_COMMAND_LIST: usize = 224;

/// command_buffer.hpp:65-113 struct BufferHandles — a std::set-like
/// container with use counts. Insertion order is preserved with dedup; the
/// KMD does not require ordering (drm_ivpu_submit takes a plain array).
#[derive(Default)]
pub struct BufferHandles {
    handles: Vec<u32>,
    use_count: HashMap<u32, u32>,
}

impl BufferHandles {
    /// command_buffer.hpp:68-74 insert.
    pub fn insert(&mut self, handle: u32) {
        if !self.use_count.contains_key(&handle) {
            self.handles.resize(self.use_count.len() + 1, 0);
            self.handles[self.use_count.len()] = handle;
        }
        *self.use_count.entry(handle).or_insert(0) += 1;
    }

    /// command_buffer.hpp:76-85 insertResidentSet.
    pub fn insert_resident_set(&mut self, resident_set: &HashSet<u32>) {
        self.handles.resize(self.use_count.len() + resident_set.len(), 0);
        let mut it = self.use_count.len();
        for &handle in resident_set {
            if self.use_count.contains_key(&handle) {
                continue;
            }
            self.handles[it] = handle;
            it += 1;
        }
        self.handles.truncate(it);
    }

    /// command_buffer.hpp:87-95 erase.
    pub fn erase(&mut self, handle: u32) {
        if !self.use_count.contains_key(&handle) {
            return;
        }
        let count = self.use_count.get_mut(&handle).unwrap();
        *count -= 1;
        if *count == 0 {
            // useCount still contains `handle` here (value 0), so the C++
            // search range is the full handles vector.
            let end = self.use_count.len().min(self.handles.len());
            if let Some(pos) = self.handles[..end].iter().position(|&h| h == handle) {
                self.handles.remove(pos);
            }
            self.use_count.remove(&handle);
        }
    }

    /// command_buffer.hpp:97-103 position — -1 when absent.
    pub fn position(&self, handle: u32) -> i64 {
        if !self.use_count.contains_key(&handle) {
            return -1;
        }
        let end = self.use_count.len().min(self.handles.len());
        self.handles[..end].iter().position(|&h| h == handle).map(|p| p as i64).unwrap_or(-1)
    }

    /// command_buffer.hpp:105-108 data/size (snapshot; the caller owns the
    /// array for the ioctl duration, like the C++ reference).
    pub fn data(&self) -> &[u32] {
        &self.handles
    }

    pub fn size(&self) -> usize {
        self.handles.len()
    }
}

pub struct VpuCommandBuffer {
    ctx: Arc<dyn VpuDeviceContext>,
    buffer: Arc<VpuBufferObject>,
    job_status: Cell<u32>,
    commands: RefCell<VecDeque<Arc<dyn Command>>>,

    sync_fence_vpu_addr: Cell<u64>,
    buffer_handles: RefCell<BufferHandles>,

    // The inference execute command may require a shared scratch buffer
    // (command_buffer.hpp:205-208).
    inference_scratch_size: RefCell<HashMap<BoType, usize>>,
    inference_scratch_buffers: RefCell<HashMap<BoType, Arc<VpuBufferObject>>>,

    preemption_buffer: RefCell<Option<Arc<VpuBufferObject>>>,
    use_busy_wait_flag: Cell<bool>,
}

impl VpuCommandBuffer {
    /// command_buffer.cpp:35-44 ctor — jobStatus = UINT32_MAX, commands
    /// copied from [begin, end), the buffer's own handle registered.
    fn new(
        ctx: Arc<dyn VpuDeviceContext>,
        buffer_in: Arc<VpuBufferObject>,
        commands: CommandSlice,
    ) -> VpuCommandBuffer {
        let cmd_buffer = VpuCommandBuffer {
            ctx,
            buffer: buffer_in,
            job_status: Cell::new(u32::MAX),
            commands: RefCell::new(commands.iter().cloned().collect()),
            sync_fence_vpu_addr: Cell::new(0),
            buffer_handles: RefCell::new(BufferHandles::default()),
            inference_scratch_size: RefCell::new(HashMap::new()),
            inference_scratch_buffers: RefCell::new(HashMap::new()),
            preemption_buffer: RefCell::new(None),
            use_busy_wait_flag: Cell::new(false),
        };
        cmd_buffer
            .buffer_handles
            .borrow_mut()
            .insert(cmd_buffer.buffer.get_handle());
        cmd_buffer
    }

    /// command_buffer.cpp:46-115 allocateCommandBuffer.
    pub fn allocate_command_buffer(
        ctx: &Arc<dyn VpuDeviceContext>,
        begin_end: CommandSlice,
    ) -> Option<Box<VpuCommandBuffer>> {
        if begin_end.is_empty() {
            log_e!("VPUDeviceContext is nullptr or command list is empty");
            return None;
        }

        let mut cmd_size = 0usize;
        let mut descriptor_size = 0usize;

        for cmd in begin_end {
            cmd_size += cmd.get_commit_size();
            descriptor_size += get_fw_data_cache_align(cmd.get_descriptor_size());
        }

        // The trailing fence-sized NOP (command_buffer.cpp:64).
        cmd_size += std::mem::size_of::<VpuCmdFence>();

        let cmd_offset = OFF_COMMAND_LIST;
        let desc_offset = get_fw_data_cache_align(cmd_offset + cmd_size);
        let cmd_buffer_size = desc_offset + descriptor_size + ctx.get_extra_dma_descriptor_size() as usize;

        let buffer = ctx.create_untracked_buffer_object(cmd_buffer_size, BoType::CACHED_FW);
        let buffer = match buffer {
            Some(b) => b,
            None => {
                log_e!("Failed to allocate buffer object for command buffer");
                return None;
            }
        };

        let cmd_buffer = VpuCommandBuffer::new(ctx.clone(), buffer, begin_end);
        if !cmd_buffer.init_header(cmd_size) {
            log_e!("Failed to initialize VPUCommandBuffer");
            return None;
        }

        let mut cmd_offset = OFF_COMMAND_LIST;
        let mut desc_offset = desc_offset;
        for cmd in begin_end {
            if cmd.is_synchronize_command() && !cmd_buffer.set_sync_fence_addr(cmd.as_ref()) {
                log_e!("Failed to set synchronize fence vpu addresss");
                return None;
            }

            if !cmd_buffer.add_command(cmd.as_ref(), &mut cmd_offset, &mut desc_offset) {
                log_e!("Failed to append command to buffer");
                return None;
            }
        }

        let nop_cmd: Arc<dyn Command> = VpuNopCommand::create(
            &ctx.get_device_capabilities(),
            std::mem::size_of::<VpuCmdFence>(),
        )?;
        if !cmd_buffer.add_command(nop_cmd.as_ref(), &mut cmd_offset, &mut desc_offset) {
            log_e!("Failed to append NOP command to the command buffer");
            return None;
        }
        cmd_buffer.commands.borrow_mut().push_back(nop_cmd);

        if cmd_offset != OFF_COMMAND_LIST + cmd_size {
            log_e!("Invalid size of command list");
            return None;
        }

        if desc_offset != get_fw_data_cache_align(OFF_COMMAND_LIST + cmd_size) + descriptor_size {
            log_e!("Invalid size of descriptor");
            return None;
        }

        Some(Box::new(cmd_buffer))
    }

    /// command_buffer.cpp:117-139 initHeader.
    fn init_header(&self, cmd_size: usize) -> bool {
        // Init memory - required for backward/forward compatibility with
        // the firmware (command_buffer.cpp:126-127).
        unsafe {
            std::ptr::write_bytes(self.buffer.get_base_pointer(), 0, self.buffer.get_alloc_size());
        }

        let mut bb = VpuCmdBufferHeader::default();

        /* By default command offset is set to CommandHeader.commandList where
         * user commands begins; when internal synchronization is used offset
         * is changed to CommandHeader.internalSync where are synchronization
         * commands added by the driver (command_buffer.cpp:129-132). */
        bb.cmd_offset = (OFF_COMMAND_LIST - OFF_HEADER) as u32;
        bb.cmd_buffer_size = bb.cmd_offset + cmd_size as u32;

        bb.context_save_area_address = self.buffer.get_vpu_addr() + OFF_CONTEXT_SAVE_AREA as u64;
        bb.api_version = VPU_JSM_JOB_CMD_API_VER_MAJOR << 16 | VPU_JSM_JOB_CMD_API_VER_MINOR;
        let bytes = unsafe {
            std::slice::from_raw_parts(&bb as *const VpuCmdBufferHeader as *const u8, std::mem::size_of::<VpuCmdBufferHeader>())
        };
        self.buffer.copy_to_buffer(bytes, OFF_HEADER)
    }

    /// command_buffer.cpp:141-143 addUniqueBoHandle.
    fn add_unique_bo_handle(&self, handle: u32) {
        self.buffer_handles.borrow_mut().insert(handle);
    }

    /// command_buffer.cpp:145-194 addCommand.
    fn add_command(&self, cmd: &dyn Command, cmd_offset: &mut usize, desc_offset: &mut usize) -> bool {
        log_m!(
            LOGM_VPU_CMD,
            "Attempting append a command {:#x} (size: {}) to command buffer",
            cmd.get_command_type(),
            cmd.get_commit_size()
        );

        if *desc_offset != 0 && *cmd_offset >= *desc_offset {
            log_e!("Command override the descriptor");
            return false;
        }

        for bo in cmd.get_associate_buffer_objects() {
            self.add_unique_bo_handle(bo.get_handle());
        }

        if *desc_offset != 0 && cmd.get_descriptor_size() > 0 {
            let desc_data = cmd.get_descriptor_data();
            if !self.buffer.copy_to_buffer(&desc_data, *desc_offset) {
                log_e!("Failed to update offset in command");
                return false;
            }

            cmd.patch_descriptor_address(self.buffer.get_vpu_addr() + *desc_offset as u64);
            *desc_offset += get_fw_data_cache_align(cmd.get_descriptor_size());
        }

        let commit_stream = cmd.get_commit_stream();
        if !self.buffer.copy_to_buffer(&commit_stream, *cmd_offset) {
            log_e!("Failed to copy command structure to command buffer");
            return false;
        }

        log_m!(LOGM_VPU_CMD, "Command appended to command buffer: cmdOffset: {}", cmd_offset);

        *cmd_offset += cmd.get_commit_size();

        if cmd.get_command_type() == VPU_CMD_INFERENCE_EXECUTE {
            if let Some(inference) = cmd.as_any().downcast_ref::<VpuInferenceExecute>() {
                for (ty, size) in inference.get_shared_scratch_size() {
                    let mut scratch = self.inference_scratch_size.borrow_mut();
                    let e = scratch.entry(*ty).or_insert(0);
                    *e = (*e).max(*size);
                }
            }
        }

        true
    }

    /// command_buffer.cpp:196-263 addWaitAtHead — patches the in-sync area
    /// (wait + reset/nop at internalSync, cmd_offset moved back).
    pub fn add_wait_at_head(&self, wait_bo: Option<Arc<VpuBufferObject>>, reset_fence: bool) -> bool {
        let cmd_header = self.header_ptr();

        let cmd_offset_default = (OFF_COMMAND_LIST - OFF_HEADER) as u32;
        let cmd_offset_in_sync = (OFF_INTERNAL_SYNC - OFF_HEADER) as u32;

        // Remove previously added wait and reset or nop commands
        // (command_buffer.cpp:205-230).
        if unsafe { (*cmd_header).cmd_offset } == cmd_offset_in_sync {
            if self.commands.borrow().len() < 2 {
                log_e!("Command buffer has unexpected number of commands");
                return false;
            }
            let wait_cmd_type = self.commands.borrow()[0].get_command_type();
            if wait_cmd_type != VPU_CMD_FENCE_WAIT {
                log_e!("Failed to find previously added wait command in the command buffer");
                return false;
            }
            if self.commands.borrow()[0].get_associate_buffer_objects().len() != 1 {
                log_e!("Wait command has unexpected number of associated buffer objects");
                return false;
            }

            // remove wait and reset/nop command
            for _ in 0..2 {
                let front = self.commands.borrow_mut().pop_front().unwrap();
                for bo in front.get_associate_buffer_objects() {
                    self.remove_buffer_handle(bo.get_handle());
                }
            }
            unsafe { (*cmd_header).cmd_offset = cmd_offset_default };
        }

        // Nothing to wait for (command_buffer.cpp:232-235).
        let wait_bo = match wait_bo {
            Some(bo) => bo,
            None => return true,
        };

        // Add wait and reset or nop commands to the head of the command
        // buffer (command_buffer.cpp:237-262).
        let mut cmd_offset = OFF_INTERNAL_SYNC;
        let mut desc_offset = 0usize;
        let wait_fence =
            unsafe { wait_bo.get_base_pointer().add(OFF_FENCE_VALUE) } as *mut KmdEventDataType;
        let wait_cmd = match VpuEventCommand::create_wait(wait_fence, wait_bo.clone()) {
            Some(c) => c,
            None => return false,
        };
        if !self.add_command(wait_cmd.as_ref(), &mut cmd_offset, &mut desc_offset) {
            log_e!("Failed to append synchronization wait command to buffer");
            return false;
        }

        let reset_cmd: Arc<dyn Command> = if reset_fence {
            match VpuEventCommand::create_reset(wait_fence, wait_bo) {
                Some(c) => c,
                None => return false,
            }
        } else {
            match VpuNopCommand::create(
                &self.ctx.get_device_capabilities(),
                std::mem::size_of::<VpuCmdFence>(),
            ) {
                Some(c) => c,
                None => return false,
            }
        };
        if !self.add_command(reset_cmd.as_ref(), &mut cmd_offset, &mut desc_offset) {
            log_e!("Failed to append synchronization reset command to buffer");
            return false;
        }

        let mut commands = self.commands.borrow_mut();
        commands.push_front(reset_cmd);
        commands.push_front(wait_cmd);
        unsafe { (*cmd_header).cmd_offset = cmd_offset_in_sync };
        true
    }

    /// command_buffer.cpp:265-292 addSelfSignalAtTail — replaces the
    /// trailing NOP with a fence signal on this buffer's own fenceValue.
    pub fn add_self_signal_at_tail(&self) -> bool {
        if self.commands.borrow().is_empty() {
            log_e!("Command buffer is empty, cannot add self signal command");
            return false;
        }
        if self.commands.borrow().back().unwrap().get_command_type() == VPU_CMD_FENCE_SIGNAL {
            log_w!("Self signal command is already added to the command buffer");
            return true;
        }
        if self.commands.borrow().back().unwrap().get_command_type() != VPU_CMD_NOP {
            log_e!(
                "Self signal command can be replaced by NOP command, last command type: {:#x}",
                self.commands.borrow().back().unwrap().get_command_type()
            );
            return false;
        }

        let mut cmd_offset = OFF_HEADER
            + unsafe { (*self.header_ptr()).cmd_buffer_size } as usize
            - std::mem::size_of::<VpuCmdFence>();
        let mut desc_offset = 0usize;

        let fence_ptr =
            unsafe { self.buffer.get_base_pointer().add(OFF_FENCE_VALUE) } as *mut KmdEventDataType;
        let signal_cmd = match VpuEventCommand::create_signal(fence_ptr, self.buffer.clone()) {
            Some(c) => c,
            None => return false,
        };
        if !self.add_command(signal_cmd.as_ref(), &mut cmd_offset, &mut desc_offset) {
            log_e!("Failed to append synchronization signal command to buffer");
            return false;
        }
        *self.commands.borrow_mut().back_mut().unwrap() = signal_cmd;
        true
    }

    /// command_buffer.cpp:294-308 setSyncFenceAddr.
    fn set_sync_fence_addr(&self, cmd: &dyn Command) -> bool {
        if self.sync_fence_vpu_addr.get() != 0 {
            log_e!("Synchronize Fence VPU Address is already set");
            return false;
        }

        if cmd.get_command_type() != VPU_CMD_FENCE_SIGNAL {
            log_e!("Not supported command type for synchronize command");
            return false;
        }

        // command_buffer.cpp:305-306 reinterpret_casts the commit stream;
        // only a fence command can be a synchronize command.
        match cmd.base().command.borrow().as_fence() {
            Some(fence) => {
                self.sync_fence_vpu_addr.set(fence.offset);
                true
            }
            None => {
                log_e!("Not supported command type for synchronize command");
                false
            }
        }
    }

    /// command_buffer.cpp:310-316 useBusyWait.
    pub fn use_busy_wait(&self) {
        if !self.add_self_signal_at_tail() {
            return;
        }

        self.reset_fence_value();
        self.use_busy_wait_flag.set(true);
    }

    /// command_buffer.cpp:318-336 waitForCompletion — absolute monotonic
    /// deadline (ns).
    pub fn wait_for_completion(&self, timeout_abs_ns: i64) -> bool {
        if self.use_busy_wait_flag.get() {
            self.busy_wait(timeout_abs_ns, self.ctx.get_cpu_tsc_freq_mhz());
        }

        let result = self.wait(timeout_abs_ns);
        if !result {
            return false;
        }

        self.use_busy_wait_flag.set(false);
        self.inference_scratch_buffers.borrow_mut().clear();

        if let Some(preemption) = self.preemption_buffer.borrow_mut().take() {
            self.buffer_handles.borrow_mut().erase(preemption.get_handle());
        }
        true
    }

    /// command_buffer.cpp:338-351 wait — DRM_IOCTL_IVPU_BO_WAIT with an
    /// absolute monotonic deadline.
    fn wait(&self, timeout_abs_ns: i64) -> bool {
        let mut args = DrmIvpuBoWait {
            handle: self.buffer.get_handle(),
            flags: 0,
            timeout_ns: timeout_abs_ns,
            job_status: u32::MAX,
            pad: 0,
        };

        let ret = self.ctx.get_driver_api().wait(&mut args as *mut DrmIvpuBoWait as *mut c_void);
        log_m!(LOGM_VPU_CMD, "Wait completed: ret = {}", ret);
        if ret != 0 {
            return false;
        }

        self.job_status.set(args.job_status);
        true
    }

    /// command_buffer.cpp:353-383 busyWait — UMONITOR/UMWAIT efficient wait
    /// (max 15 ms, then the normal wait takes over). The x86 waitpkg
    /// instructions are only compiled in when the target feature is
    /// available; otherwise the loop degrades to the same rdtsc-deadline
    /// spin on the fence value.
    fn busy_wait(&self, timeout_abs_ns: i64, tsc_freq_mhz: u32) {
        /* Maximum period of busy waiting is 15ms then we enter normal wait */
        let now = monotonically_ns();
        let timeout_ns = (timeout_abs_ns - now).min(15_000_000);
        if timeout_ns <= 0 {
            return;
        }

        let fence_ptr = unsafe { self.buffer.get_base_pointer().add(OFF_FENCE_VALUE) } as *const u64;
        unsafe {
            if !fence_ptr.is_null() && fence_ptr.read_volatile() != STATE_DEVICE_SIGNAL {
                // Use UMONITOR/UMWAIT to do efficient busy wait
                // (command_buffer.cpp:365-379). The timeout is specified in
                // CPU clock ticks.
                let timeout_time = rdtsc() + ((timeout_ns as u64 * tsc_freq_mhz as u64) / 1_000);
                loop {
                    if rdtsc() >= timeout_time {
                        break;
                    }

                    umonitor_wait(fence_ptr as *const c_void, timeout_time);
                    std::arch::asm!("mfence", options(nostack)); // ensure the read is not moved before the UMWAIT

                    if fence_ptr.read_volatile() == STATE_DEVICE_SIGNAL {
                        break;
                    }
                }
            }
        }
    }

    /// command_buffer.cpp:385-391 resetFenceValue.
    pub fn reset_fence_value(&self) {
        let fence_ptr = unsafe { self.buffer.get_base_pointer().add(OFF_FENCE_VALUE) } as *mut u64;
        unsafe {
            fence_ptr.write_volatile(STATE_HOST_RESET);
        }
    }

    /// command_buffer.cpp:393-396 getBufferHandles — merges the resident
    /// set before returning.
    pub fn get_buffer_handles(&self) -> Vec<u32> {
        let resident = self.ctx.get_resident_set();
        let mut handles = self.buffer_handles.borrow_mut();
        handles.insert_resident_set(&resident);
        handles.data().to_vec()
    }

    /// command_buffer.cpp:398-412 replaceBufferHandles.
    pub fn replace_buffer_handles(&self, old_handles: &[u32], new_handles: &[u32]) -> bool {
        if old_handles.len() != new_handles.len() {
            log_e!("Incorrect number of handles passed to replaceBufferHandles");
            return false;
        }

        for &handle in old_handles {
            self.buffer_handles.borrow_mut().erase(handle);
        }
        for &handle in new_handles {
            self.add_unique_bo_handle(handle);
        }
        true
    }

    /// command_buffer.cpp:414-416 removeBufferHandle.
    pub fn remove_buffer_handle(&self, handle: u32) {
        self.buffer_handles.borrow_mut().erase(handle);
    }

    /// command_buffer.cpp:418-441 updateCommands.
    pub fn update_commands(&self) -> bool {
        for (ty, size) in self.inference_scratch_size.borrow().clone() {
            if size == 0 {
                continue;
            }
            let scratch = self.ctx.scratch_cache_acquire(size, ty);
            match scratch {
                Some(bo) => {
                    self.inference_scratch_buffers.borrow_mut().insert(ty, bo);
                }
                None => {
                    log_e!("Failed to allocate scratch buffer");
                    return false;
                }
            }
        }

        let commands: Vec<Arc<dyn Command>> = self.commands.borrow().iter().cloned().collect();
        for cmd in &commands {
            if cmd.get_command_type() == VPU_CMD_INFERENCE_EXECUTE {
                if let Some(inference) = cmd.as_any().downcast_ref::<VpuInferenceExecute>() {
                    inference.update_scratch_buffer(self, &self.inference_scratch_buffers.borrow());
                }
            }

            if !cmd.update(self) {
                return false;
            }
        }
        true
    }

    /// command_buffer.cpp:443-455 addPreemptionBuffer.
    pub fn add_preemption_buffer(&self, bo: Arc<VpuBufferObject>) {
        if self.preemption_buffer.borrow().is_some() {
            log_w!("Preemption buffer is already set, cannot add another one");
            return;
        }

        self.buffer_handles.borrow_mut().insert(bo.get_handle());
        *self.preemption_buffer.borrow_mut() = Some(bo);
    }

    /// command_buffer.cpp:457-463 getPreemptionBufferIndex.
    pub fn get_preemption_buffer_index(&self) -> u32 {
        let preemption = self.preemption_buffer.borrow().clone();
        match preemption {
            None => 0,
            Some(p) => {
                let dist = self.buffer_handles.borrow().position(p.get_handle());
                if dist > 0 {
                    dist as u32
                } else {
                    0
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // command_buffer.hpp accessors
    // ------------------------------------------------------------------

    /// command_buffer.hpp:61 isSuccess.
    pub fn is_success(&self) -> bool {
        self.job_status.get() == DRM_IVPU_JOB_STATUS_SUCCESS
    }

    /// command_buffer.hpp:63 getResult.
    pub fn get_result(&self) -> u64 {
        self.job_status.get() as u64
    }

    /// command_buffer.hpp:134 getBuffer.
    pub fn get_buffer(&self) -> Arc<VpuBufferObject> {
        self.buffer.clone()
    }

    /// command_buffer.hpp:139 getFenceAddr.
    pub fn get_fence_addr(&self) -> u64 {
        self.sync_fence_vpu_addr.get()
    }

    /// command_buffer.hpp:149 getCommandBufferOffset = offsetof(header).
    pub fn get_command_buffer_offset(&self) -> u32 {
        OFF_HEADER as u32
    }

    /// command_buffer.hpp:123 printCommandBuffer / command_buffer_trace.cpp:331-336.
    pub fn print_command_buffer(&self, description: &str) {
        if get_log_level() < INFO || (LOGM_VPU_CMD & get_log_mask()) == 0 {
            return;
        }

        log_m!(LOGM_VPU_CMD, "Print command buffer: {}", self.command_buffer_to_json(description));
    }

    /// Test access to the command deque (the C++ `commands` member is
    /// private but friended by the dump code).
    #[cfg(test)]
    pub(crate) fn command_deque_snapshot(&self) -> Vec<Arc<dyn Command>> {
        self.commands.borrow().iter().cloned().collect()
    }

    fn header_ptr(&self) -> *mut VpuCmdBufferHeader {
        (unsafe { self.buffer.get_base_pointer().add(OFF_HEADER) }) as *mut VpuCmdBufferHeader
    }

    /// command_buffer_trace.cpp:109-329 commandBufferToJson.
    pub fn command_buffer_to_json(&self, description: &str) -> String {
        use std::fmt::Write;

        let buffer_ptr = self.buffer.get_base_pointer();
        let cmd_header = unsafe { &*self.header_ptr() };
        let mut oss = String::new();

        let _ = writeln!(oss, "{{");
        let _ = writeln!(oss, "  \"description\": \"{}\",", json_escape(description));
        let _ = writeln!(oss, "  \"header_cpu_address\": \"{:p}\",", cmd_header);
        let _ = writeln!(
            oss,
            "  \"header_vpu_address\": \"0x{:x}\",",
            self.buffer.get_vpu_addr_of(cmd_header as *const VpuCmdBufferHeader as *const c_void)
        );
        let _ = writeln!(oss, "  \"header_handle\": {},", self.buffer.get_handle());
        let _ = writeln!(oss, "  \"cmd_buffer_size\": {},", cmd_header.cmd_buffer_size);
        // command_buffer_trace.cpp:123-124 — (api_version >> 16) << "."
        // << (api_version & 0xFFFF).
        let api_version_str = format!("{}.{}", cmd_header.api_version >> 16, cmd_header.api_version & 0xFFFF);
        let _ = writeln!(oss, "  \"api_version\": \"{api_version_str}\",");
        let _ = writeln!(oss, "  \"cmd_offset\": {},", cmd_header.cmd_offset);
        let _ = writeln!(
            oss,
            "  \"context_save_area_address\": \"0x{:x}\",",
            cmd_header.context_save_area_address
        );

        let _ = write!(oss, "  \"preemption_buffer\": ");
        let preemption = self.preemption_buffer.borrow().clone();
        match preemption {
            Some(p) => {
                let _ = write!(
                    oss,
                    "{{\"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": {}}}",
                    p.get_handle(),
                    p.get_vpu_addr(),
                    p.get_alloc_size()
                );
            }
            None => {
                let _ = write!(oss, "null");
            }
        }
        let _ = writeln!(oss, ",");

        let _ = write!(oss, "  \"scratch_buffers\": [");
        let scratch = self.inference_scratch_buffers.borrow().clone();
        let mut first_scratch = true;
        for (ty, scratch_bo) in &scratch {
            let _ = write!(oss, "{}", if first_scratch { "\n" } else { ",\n" });
            first_scratch = false;
            let _ = write!(
                oss,
                "    {{\"type\": \"{}\", \"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": {}}}",
                get_buffer_type_str(*ty),
                scratch_bo.get_handle(),
                scratch_bo.get_vpu_addr(),
                scratch_bo.get_alloc_size()
            );
        }
        if !scratch.is_empty() {
            let _ = write!(oss, "\n  ]");
        } else {
            let _ = write!(oss, "]");
        }
        let _ = writeln!(oss, ",");

        let _ = writeln!(oss, "  \"commands\": [");

        let mut cmd_offset = cmd_header.cmd_offset;
        let commands: Vec<Arc<dyn Command>> = self.commands.borrow().iter().cloned().collect();
        let mut i = 0usize;
        let mut cmd_it = 0usize;
        while cmd_offset < cmd_header.cmd_buffer_size {
            if i > 0 {
                let _ = writeln!(oss, ",");
            }

            if i > commands.len() || cmd_it == commands.len() {
                let _ = writeln!(
                    oss,
                    "    {{\n      \"index\": {},\n      \"error\": \"Command index exceeds the number of commands in the list\"\n    }}",
                    i
                );
                break;
            }

            if cmd_header.cmd_buffer_size < std::mem::size_of::<VpuCmdHeader>() as u32
                || cmd_offset > cmd_header.cmd_buffer_size - std::mem::size_of::<VpuCmdHeader>() as u32
            {
                let _ = writeln!(
                    oss,
                    "    {{\n      \"index\": {},\n      \"error\": \"Command header exceeds command buffer bounds\"\n    }}",
                    i
                );
                break;
            }

            let cmd = unsafe {
                &*(buffer_ptr.add(OFF_HEADER + cmd_offset as usize) as *const VpuCmdHeader)
            };

            if cmd.size < std::mem::size_of::<VpuCmdHeader>() as u16
                || cmd.size as u32 > cmd_header.cmd_buffer_size - cmd_offset
            {
                let _ = writeln!(
                    oss,
                    "    {{\n      \"index\": {},\n      \"error\": \"Invalid command size: {}\"\n    }}",
                    i, cmd.size
                );
                break;
            }

            let _ = write!(
                oss,
                "    {{\n      \"index\": {},\n      \"cmd\": {{\"type\": \"{}\", \"size\": {}",
                i,
                get_cmd_type_str(cmd.type_),
                cmd.size
            );

            let mut early_continue = false;
            match cmd.type_ {
                VPU_CMD_TIMESTAMP => {
                    if cmd.size < std::mem::size_of::<VpuCmdTimestamp>() as u16 {
                        let _ = write!(oss, ", \"error\": \"command too short for VPU_CMD_TIMESTAMP\"}}\n    }}");
                        early_continue = true;
                    } else {
                        let c = unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdTimestamp) };
                        let _ = write!(oss, ",\n        \"timestamp_address\": \"0x{:x}\"\n      }}", c.timestamp_address);
                    }
                }
                VPU_CMD_FENCE_WAIT | VPU_CMD_FENCE_SIGNAL => {
                    if cmd.size < std::mem::size_of::<VpuCmdFence>() as u16 {
                        let _ = write!(oss, ", \"error\": \"command too short for VPU_CMD_FENCE\"}}\n    }}");
                        early_continue = true;
                    } else {
                        let c = unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdFence) };
                        let _ = write!(
                            oss,
                            ",\n        \"offset\": \"0x{:x}\",\n        \"value\": \"0x{:x}\"\n      }}",
                            c.offset, c.value
                        );
                    }
                }
                VPU_CMD_BARRIER | VPU_CMD_NOP => {
                    let _ = write!(oss, "}}");
                }
                VPU_CMD_METRIC_QUERY_BEGIN | VPU_CMD_METRIC_QUERY_END => {
                    if cmd.size < std::mem::size_of::<VpuCmdMetricQuery>() as u16 {
                        let _ = write!(oss, ", \"error\": \"command too short for VPU_CMD_METRIC_QUERY\"}}\n    }}");
                        early_continue = true;
                    } else {
                        let c = unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdMetricQuery) };
                        let _ = write!(
                            oss,
                            ",\n        \"metric_group_type\": {},\n        \"metric_data_address\": \"0x{:x}\"\n      }}",
                            c.metric_group_type, c.metric_data_address
                        );
                    }
                }
                VPU_CMD_COPY => {
                    if cmd.size < std::mem::size_of::<VpuCmdCopyBuffer>() as u16 {
                        let _ = write!(oss, ", \"error\": \"command too short for VPU_CMD_COPY\"}}\n    }}");
                        early_continue = true;
                    } else {
                        let c = unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdCopyBuffer) };
                        let _ = write!(
                            oss,
                            ",\n        \"desc_start_offset\": \"0x{:x}\",\n        \"desc_count\": {}\n      }}",
                            c.desc_start_offset, c.desc_count
                        );
                    }
                }
                VPU_CMD_INFERENCE_EXECUTE => {
                    if cmd.size < std::mem::size_of::<VpuCmdInferenceExecute>() as u16 {
                        let _ = write!(oss, ", \"error\": \"command too short for VPU_CMD_INFERENCE_EXECUTE\"}}\n    }}");
                        early_continue = true;
                    } else {
                        let c = unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdInferenceExecute) };
                        let _ = write!(
                            oss,
                            ",\n        \"inference_id\": {},\n        \"host_mapped_inference_address\": \"0x{:x}\",\n        \"host_mapped_inference_size\": \"0x{:x}\"\n      }}",
                            c.inference_id,
                            c.host_mapped_inference.address,
                            c.host_mapped_inference.width
                        );
                    }
                }
                VPU_CMD_MEMORY_FILL => {
                    if cmd.size < std::mem::size_of::<VpuCmdMemoryFill>() as u16 {
                        let _ = write!(oss, ", \"error\": \"command too short for VPU_CMD_MEMORY_FILL\"}}\n    }}");
                        early_continue = true;
                    } else {
                        let c = unsafe { &*(cmd as *const VpuCmdHeader as *const VpuCmdMemoryFill) };
                        let _ = write!(
                            oss,
                            ",\n        \"fill_pattern\": \"0x{:x}\",\n        \"start_address\": \"0x{:x}\"\n      }}",
                            c.fill_pattern, c.start_address
                        );
                    }
                }
                _ => {
                    let _ = write!(oss, ", \"error\": \"unknown command type\"}}\n    }}");
                    early_continue = true;
                }
            }

            if early_continue {
                // command_buffer_trace.cpp:205 etc. — `cmdOffset =
                // cmdHeader->cmd_buffer_size; continue;`
                cmd_offset = cmd_header.cmd_buffer_size;
                i += 1;
                cmd_it += 1;
                continue;
            }

            let _ = write!(oss, ",\n      \"buffer_objects\": [");
            let assoc = commands[cmd_it].get_associate_buffer_objects();
            if !assoc.is_empty() {
                let mut first_bo = true;
                for bo in &assoc {
                    let _ = write!(oss, "{}", if first_bo { "\n" } else { ",\n" });
                    first_bo = false;
                    let _ = write!(
                        oss,
                        "        {{\"handle\": {}, \"vpu_address\": \"0x{:x}\", \"size\": {}}}",
                        bo.get_handle(),
                        bo.get_vpu_addr(),
                        bo.get_alloc_size()
                    );
                }
                let _ = write!(oss, "\n      ]");
            } else {
                let _ = write!(oss, "]");
            }
            if commands[cmd_it].get_command_type() == VPU_CMD_INFERENCE_EXECUTE {
                if let Some(inference_execute) = commands[cmd_it].as_any().downcast_ref::<VpuInferenceExecute>() {
                    let _ = write!(oss, ",\n      \"blob_name\": \"{}\"", json_escape(inference_execute.get_blob_name()));
                    let _ = write!(oss, ",\n      \"user_arg_handles\": [");
                    let user_arg_handles = inference_execute.get_user_arg_handles();
                    let mut first_handle = true;
                    for &handle in &user_arg_handles {
                        if !first_handle {
                            let _ = write!(oss, ", ");
                        }
                        first_handle = false;
                        let _ = write!(oss, "{}", handle);
                    }
                    let _ = write!(oss, "]");
                }
            }
            let _ = write!(oss, "\n    }}");

            cmd_offset += cmd.size as u32;
            i += 1;
            cmd_it += 1;
        }

        let _ = writeln!(oss, "\n  ]\n}}");
        oss
    }
}

/// command_buffer_trace.cpp:34-53 getCmdTypeStr.
fn get_cmd_type_str(ty: u16) -> &'static str {
    match ty {
        VPU_CMD_TIMESTAMP => "VPU_CMD_TIMESTAMP",
        VPU_CMD_FENCE_WAIT => "VPU_CMD_FENCE_WAIT",
        VPU_CMD_FENCE_SIGNAL => "VPU_CMD_FENCE_SIGNAL",
        VPU_CMD_BARRIER => "VPU_CMD_BARRIER",
        VPU_CMD_METRIC_QUERY_BEGIN => "VPU_CMD_METRIC_QUERY_BEGIN",
        VPU_CMD_METRIC_QUERY_END => "VPU_CMD_METRIC_QUERY_END",
        VPU_CMD_COPY => "VPU_CMD_COPY",
        VPU_CMD_INFERENCE_EXECUTE => "VPU_CMD_INFERENCE_EXECUTE",
        VPU_CMD_MEMORY_FILL => "VPU_CMD_MEMORY_FILL",
        VPU_CMD_NOP => "VPU_CMD_NOP",
        _ => "UNKNOWN",
    }
}

/// command_buffer_trace.cpp:55-84 getBufferTypeStr.
fn get_buffer_type_str(ty: BoType) -> &'static str {
    use crate::vpu::buffer_object::BoType as T;
    if ty == T::CACHED_FW {
        "MAP"
    } else if ty == T::CACHED_SHAVE {
        "SHAVE_MAP"
    } else if ty == T::CACHED_DMA {
        "DMA_MAP"
    } else if ty == T::CACHED_DMA_UNMAPPABLE {
        "DMA"
    } else if ty == T::CACHED_DMA_UNMAPPABLE_READ_ONLY {
        "DMA_RO"
    } else if ty == T::UNCACHED_FW {
        "UC"
    } else if ty == T::UNCACHED_SHAVE {
        "SHAVE_UC"
    } else if ty == T::UNCACHED_DMA {
        "DMA_UC"
    } else if ty == T::WRITE_COMBINE_FW {
        "WC_MAP"
    } else if ty == T::WRITE_COMBINE_FW_UNMAPPABLE {
        "WC"
    } else if ty == T::WRITE_COMBINE_SHAVE {
        "SHAVE_WC_MAP"
    } else if ty == T::WRITE_COMBINE_SHAVE_UNMAPPABLE {
        "SHAVE_WC"
    } else if ty == T::WRITE_COMBINE_DMA {
        "DMA_WC_MAP"
    } else if ty == T::WRITE_COMBINE_DMA_UNMAPPABLE {
        "DMA_WC"
    } else if ty == T::IMPORTED_MEMORY {
        "IMPORTED"
    } else {
        "UNKNOWN"
    }
}

/// command_buffer_trace.cpp:93-106 jsonEscape.
fn json_escape(s: &str) -> String {
    let mut out = String::new();
    for &b in s.as_bytes() {
        if b == b'"' || b == b'\\' || b < 0x20 || b >= 0x7F {
            out.push('_');
        } else {
            out.push(b as char);
        }
    }
    out
}

fn monotonically_ns() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as i64).unwrap_or(0)
}

#[cfg(target_arch = "x86_64")]
fn rdtsc() -> u64 {
    unsafe { std::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
fn rdtsc() -> u64 {
    monotonically_ns() as u64
}

/// UMONITOR+UMWAIT (command_buffer.cpp:376-377). Only emitted when the
/// target has waitpkg; otherwise this is a no-op and the rdtsc deadline
/// check alone paces the loop (judgment call — semantics preserved, the
/// power-saving hint is lost on non-waitpkg builds).
#[cfg(all(target_arch = "x86_64", target_feature = "waitpkg"))]
fn umonitor_wait(addr: *const c_void, timeout_time: u64) {
    unsafe {
        std::arch::x86_64::_umonitor(addr);
        std::arch::x86_64::_umwait(0, timeout_time);
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "waitpkg")))]
fn umonitor_wait(_addr: *const c_void, _timeout_time: u64) {}

#[cfg(test)]
mod tests {
    use super::*;

    // command_buffer.hpp:188-194 — the hardware-validated CommandHeader
    // offsets (the load-bearing layout).
    #[test]
    fn command_header_offsets() {
        let h: CommandHeader = unsafe { std::mem::zeroed() };
        let base = &h as *const CommandHeader as usize;
        let off = |p: *const u8| p as usize - base;
        assert_eq!(off(std::ptr::addr_of!(h.context_save_area) as *const u8), 0);
        assert_eq!(off(std::ptr::addr_of!(h.fence_value) as *const u8), 64);
        assert_eq!(off(std::ptr::addr_of!(h.reserved) as *const u8), 72);
        assert_eq!(off(std::ptr::addr_of!(h.header) as *const u8), 128);
        assert_eq!(off(std::ptr::addr_of!(h.internal_sync) as *const u8), 176);
        assert_eq!(off(std::ptr::addr_of!(h.command_list) as *const u8), 224);
        // alignment static_asserts (command_buffer.hpp:189-194)
        assert_eq!(OFF_HEADER % 64, 0);
        assert_eq!(OFF_CONTEXT_SAVE_AREA % 64, 0);
        assert_eq!(OFF_FENCE_VALUE % 64, 0);
    }

    // command_buffer.hpp:68-103 — BufferHandles insert/dedup/erase/position.
    #[test]
    fn buffer_handles_dedup() {
        let mut bh = BufferHandles::default();
        bh.insert(10);
        bh.insert(10);
        bh.insert(20);
        assert_eq!(bh.data(), &[10, 20]);
        assert_eq!(bh.size(), 2);
        assert_eq!(bh.position(10), 0);
        assert_eq!(bh.position(20), 1);
        assert_eq!(bh.position(99), -1);

        // use-count: one erase of a twice-inserted handle keeps it.
        bh.erase(10);
        assert_eq!(bh.size(), 2);
        assert_eq!(bh.position(10), 0);
        // second erase removes it and compacts.
        bh.erase(10);
        assert_eq!(bh.data(), &[20]);
        assert_eq!(bh.position(10), -1);
        // erasing an absent handle is a no-op.
        bh.erase(10);
        assert_eq!(bh.data(), &[20]);

        // insertResidentSet dedups against the live set
        // (command_buffer.hpp:76-85).
        let mut rs = HashSet::new();
        rs.insert(20);
        rs.insert(30);
        bh.insert_resident_set(&rs);
        assert_eq!(bh.size(), 2);
        assert!(bh.data().contains(&30));
        // insertResidentSet does NOT touch useCount (command_buffer.hpp:76-85),
        // so resident handles are uncounted: position() reports -1 for them.
        assert_eq!(bh.position(30), -1);
    }

    // command_buffer.cpp:46-115 — allocateCommandBuffer over one copy +
    // one signal command: header fields, command placement at 224, the
    // trailing fence-sized NOP at 224+48, and the descriptor at the
    // 64-aligned command-list end.
    #[test]
    fn allocate_command_buffer_layout() {
        use crate::vpu::command::copy_command::VpuCopyCommand;
        use crate::vpu::command::event_command::VpuEventCommand;
        use crate::vpu::command::test_util::TestContext;

        let ctx = TestContext::new();
        let src = crate::vpu::command::test_util::make_bo(64);
        let dst = crate::vpu::command::test_util::make_bo(64);
        let copy = VpuCopyCommand::create(
            ctx.as_ref(),
            src.get_base_pointer() as *const c_void,
            &src,
            dst.get_base_pointer() as *mut c_void,
            &dst,
            64,
        )
        .unwrap();
        let heap = crate::vpu::command::test_util::make_bo(128);
        let signal = VpuEventCommand::create_signal(heap.get_base_pointer() as *mut u64, heap).unwrap();
        assert!(signal.is_synchronize_command());

        let cmds: Vec<Arc<dyn Command>> = vec![copy, signal];
        let cb = VpuCommandBuffer::allocate_command_buffer(&(ctx as Arc<dyn VpuDeviceContext>), &cmds).unwrap();

        let bo = cb.get_buffer();
        let base = bo.get_base_pointer();
        let hdr = unsafe { &*(base.add(OFF_HEADER) as *const VpuCmdBufferHeader) };
        assert_eq!(hdr.cmd_offset, 96);
        // cmdSize = copy(24) + signal(24) + trailing nop(24) = 72
        assert_eq!(hdr.cmd_buffer_size, 96 + 72);
        assert_eq!(hdr.api_version, (VPU_JSM_JOB_CMD_API_VER_MAJOR << 16) | VPU_JSM_JOB_CMD_API_VER_MINOR);
        assert_eq!(hdr.context_save_area_address, bo.get_vpu_addr());

        // zeros through 128 (initHeader memsets the whole BO).
        assert!(unsafe { std::slice::from_raw_parts(base, 128) }.iter().all(|&b| b == 0));

        // commands from 224: copy, signal, trailing fence-sized NOP.
        let copy_hdr = unsafe { &*(base.add(224) as *const VpuCmdHeader) };
        assert_eq!(copy_hdr.type_, VPU_CMD_COPY);
        let sig_hdr = unsafe { &*(base.add(248) as *const VpuCmdHeader) };
        assert_eq!(sig_hdr.type_, VPU_CMD_FENCE_SIGNAL);
        let nop_hdr = unsafe { &*(base.add(272) as *const VpuCmdHeader) };
        assert_eq!(nop_hdr.type_, VPU_CMD_NOP);
        assert_eq!(nop_hdr.size, 24);

        // copy descriptor at 320 (align64(296)) with patched vpu address.
        let desc_off = u64::from_ne_bytes(unsafe { std::slice::from_raw_parts(base.add(224 + 8), 8) }.try_into().unwrap());
        assert_eq!(desc_off, bo.get_vpu_addr() + 320);

        // buffer handles: the command buffer BO itself + src + dst + heap.
        let handles = cb.get_buffer_handles();
        assert_eq!(handles.len(), 4);
        assert!(handles.contains(&bo.get_handle()));

        // the JSON dump parses the same layout back out.
        let json = cb.command_buffer_to_json("test");
        assert!(json.contains("\"cmd_offset\": 96"));
        assert!(json.contains("\"type\": \"VPU_CMD_COPY\""));
        assert!(json.contains("\"type\": \"VPU_CMD_FENCE_SIGNAL\""));
        assert!(json.contains("\"type\": \"VPU_CMD_NOP\""));
    }
}
