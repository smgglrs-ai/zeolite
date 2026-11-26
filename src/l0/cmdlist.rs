//! level_zero_driver/source/cmdlist.{cpp,hpp} +
//! source/immediate_cmdlist.{cpp,hpp} + api/ze_cmdlist.cpp —
//! L0::CommandList / ImmediateCommandList (1:1), incl. the graph append
//! entries (appendGraphInitialize/appendGraphExecute) and the metric-query
//! append pair (Stage 7b).

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::l0::cmdqueue::CommandQueue;
use crate::l0::context::Context;
use crate::l0::device::Device;
use crate::l0::event::Event;
use crate::l0::handles::*;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::{BoType, VpuBufferObject};
use crate::vpu::command::barrier_command::VpuBarrierCommand;
use crate::vpu::command::command::Command;
use crate::vpu::command::copy_command::VpuCopyCommand;
use crate::vpu::command::event_command::VpuEventCommand;
use crate::vpu::command::fill_command::VpuFillCommand;
use crate::vpu::command::job::VpuJob;
use crate::vpu::command::ts_command::VpuTimestampCommand;
use crate::vpu::device_context::VpuDeviceContext;
use crate::vpu::hw_info::NpuArch;
use crate::vpu::log::LOGM_CMDLIST;

/// immediate_cmdlist.hpp — the ImmediateCommandList data (the C++ derives
/// from CommandList and overrides the virtuals; the fields are the queue
/// desc values plus the queue itself).
struct ImmediateData {
    index: u32,
    flags: ze_command_queue_flags_t,
    mode: ze_command_queue_mode_t,
    priority: ze_command_queue_priority_t,
    p_command_queue: *mut CommandQueue,
}

/// cmdlist.hpp:47-205 CommandList : _ze_command_list_handle_t.
pub struct CommandList {
    p_context: *mut Context,
    h_device: ze_device_handle_t,
    ordinal: u32,
    flags: ze_command_list_flags_t,
    is_mutable: bool,
    ctx: Arc<VpuDeviceContext>,
    /// The C++ shared_ptr<VPUJob>; the queue execution path shares it.
    vpu_job: Arc<Mutex<VpuJob>>,
    /// cmdlist.hpp:204 — the graph-execute commands (mutable-command ids).
    inferences: std::cell::RefCell<Vec<*mut c_void>>,
    /// None = a regular CommandList; Some = ImmediateCommandList.
    immediate: Option<ImmediateData>,
}

impl CommandList {
    /// cmdlist.cpp:39-50 CommandList ctor.
    fn new_boxed(
        p_context: *mut Context,
        h_device: ze_device_handle_t,
        ordinal: u32,
        flags: ze_command_list_flags_t,
        is_mutable: bool,
    ) -> Box<CommandList> {
        let ctx = unsafe { (*p_context).get_device_context().clone() };
        let vpu_job = Arc::new(Mutex::new(VpuJob::new(ctx.clone())));
        Box::new(CommandList {
            p_context,
            h_device,
            ordinal,
            flags,
            is_mutable,
            ctx,
            vpu_job,
            inferences: std::cell::RefCell::new(Vec::new()),
            immediate: None,
        })
    }

    /// cmdlist.cpp:52-100 CommandList::create.
    pub fn create(
        h_context: ze_context_handle_t,
        h_device: ze_device_handle_t,
        desc: *const ze_command_list_desc_t,
        ph_command_list: *mut ze_command_list_handle_t,
    ) -> ze_result_t {
        if h_context.is_null() {
            log_e!("Invalid hContext pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if h_device.is_null() {
            log_e!("Invalid hDevice pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if desc.is_null() {
            log_e!("Invalid desc pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ph_command_list.is_null() {
            log_e!("Invalid phCommandList pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        unsafe {
            let p_device = from_handle::<Device>(h_device).expect("bad device handle");
            let flags = p_device.get_command_queue_group_flags((*desc).commandQueueGroupOrdinal);
            if flags == 0 {
                log_e!("Invalid group ordinal");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            let p_context = from_handle::<Context>(h_context).expect("bad context handle");
            // cmdlist.cpp:80-85 — MUTABLE_COMMAND_LIST_EXP_DESC in pNext
            // marks the list mutable.
            let mut is_mutable = false;
            if !(*desc).pNext.is_null() {
                let stype = *((*desc).pNext as *const u32);
                is_mutable = stype == ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC;
            }
            let command_list = CommandList::new_boxed(
                h_context as *mut Context,
                h_device,
                (*desc).commandQueueGroupOrdinal,
                (*desc).flags,
                is_mutable,
            );
            *ph_command_list = to_handle(command_list.as_ref());
            p_context.append_object(*ph_command_list, destroy_command_list);
            Box::leak(command_list);

            log_m!(LOGM_CMDLIST, "CommandList created - {:p}", *ph_command_list);
        }
        ZE_RESULT_SUCCESS
    }

    /// immediate_cmdlist.cpp:27-41 ImmediateCommandList ctor (a CommandList
    /// with the queue desc data and the owning queue).
    fn new_immediate_boxed(
        p_context: *mut Context,
        h_device: ze_device_handle_t,
        ordinal: u32,
        index: u32,
        flags: ze_command_queue_flags_t,
        mode: ze_command_queue_mode_t,
        priority: ze_command_queue_priority_t,
        p_cmd_queue: *mut CommandQueue,
    ) -> Box<CommandList> {
        // immediate_cmdlist.cpp:35-36 — no list creation flags apply.
        let mut list = CommandList::new_boxed(p_context, h_device, ordinal, 0, false);
        list.immediate = Some(ImmediateData {
            index,
            flags,
            mode,
            priority,
            p_command_queue: p_cmd_queue,
        });
        list
    }

    /// immediate_cmdlist.cpp:43-91 ImmediateCommandList::create.
    pub fn create_immediate(
        h_context: ze_context_handle_t,
        h_device: ze_device_handle_t,
        altdesc: *const ze_command_queue_desc_t,
        ph_command_list: *mut ze_command_list_handle_t,
    ) -> ze_result_t {
        if h_context.is_null() {
            log_e!("Invalid context handler ");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if h_device.is_null() {
            log_e!("Invalid device handler");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if altdesc.is_null() {
            log_e!("Invalid command queue pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ph_command_list.is_null() {
            log_e!("Invalid command list pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            let mut h_command_queue: ze_command_queue_handle_t = std::ptr::null_mut();
            // immediate_cmdlist.cpp:66-70
            let result = CommandQueue::create(h_context, h_device, altdesc, &mut h_command_queue);
            if result != ZE_RESULT_SUCCESS {
                log_e!("Creation command queue failed");
                return result;
            }

            let p_context = from_handle::<Context>(h_context).expect("bad context handle");
            let command_list = CommandList::new_immediate_boxed(
                h_context as *mut Context,
                h_device,
                (*altdesc).ordinal,
                (*altdesc).index,
                (*altdesc).flags,
                (*altdesc).mode,
                (*altdesc).priority,
                h_command_queue as *mut CommandQueue,
            );
            *ph_command_list = to_handle(command_list.as_ref());
            p_context.append_object(*ph_command_list, destroy_command_list);
            Box::leak(command_list);

            log_m!(LOGM_CMDLIST, "CommandList created - {:p}", *ph_command_list);
        }
        ZE_RESULT_SUCCESS
    }

    /// immediate_cmdlist.cpp:93-98 destroy — destroys the queue first.
    fn destroy_immediate(&self) -> ze_result_t {
        if let Some(imm) = &self.immediate {
            unsafe { (*imm.p_command_queue).destroy() };
        }
        self.destroy()
    }

    /// cmdlist.cpp:102-109 getDeviceHandle.
    pub fn get_device_handle(&self, ph_device: *mut ze_device_handle_t) -> ze_result_t {
        if ph_device.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *ph_device = self.h_device };
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:111-118 getContextHandle.
    pub fn get_context_handle(&self, ph_context: *mut ze_context_handle_t) -> ze_result_t {
        if ph_context.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *ph_context = self.p_context as ze_context_handle_t };
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:120-127 getOrdinal.
    pub fn get_ordinal(&self, p_ordinal: *mut u32) -> ze_result_t {
        if p_ordinal.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_ordinal = self.ordinal };
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:129-136 getFlags.
    pub fn get_flags(&self, p_flags: *mut ze_command_list_flags_t) -> ze_result_t {
        if p_flags.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_flags = self.flags };
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:138-145 / immediate_cmdlist.cpp:100-107 isImmediate.
    pub fn is_immediate(&self, p_is_immediate: *mut ze_bool_t) -> ze_result_t {
        if p_is_immediate.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_is_immediate = self.immediate.is_some() as ze_bool_t };
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:147-151 destroy.
    pub fn destroy(&self) -> ze_result_t {
        unsafe { (*self.p_context).remove_object(self as *const CommandList as *mut c_void) };
        log_m!(LOGM_CMDLIST, "CommandList destroyed");
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:153-165 close.
    pub fn close(&self) -> ze_result_t {
        if self.is_cmd_list_closed() && !self.is_mutable {
            crate::log_w!("CommandList already closed");
            return ZE_RESULT_SUCCESS;
        }
        if !self.vpu_job.lock().unwrap().close_commands() {
            log_e!("Failed to close VPUJob");
            return ZE_RESULT_ERROR_UNKNOWN;
        }
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:167-170 reset.
    pub fn reset(&self) -> ze_result_t {
        // ImmediateCommandList reset also swaps in a fresh job
        // (immediate_cmdlist.cpp:154-155 / hostSynchronize).
        let ctx = self.ctx.clone();
        *self.vpu_job.lock().unwrap() = VpuJob::new(ctx);
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.hpp:198 isCmdListClosed.
    pub fn is_cmd_list_closed(&self) -> bool {
        self.vpu_job.lock().unwrap().is_closed()
    }

    /// cmdlist.cpp:172-174 getNumCommands.
    pub fn get_num_commands(&self) -> usize {
        self.vpu_job.lock().unwrap().get_num_commands()
    }

    /// cmdlist.hpp:202 getJob.
    pub fn get_job(&self) -> Arc<Mutex<VpuJob>> {
        self.vpu_job.clone()
    }

    /// cmdlist.hpp:163-178 appendCommand<Cmd>.
    fn append_command(&self, cmd: Option<Arc<dyn Command>>) -> ze_result_t {
        let cmd = match cmd {
            Some(c) => c,
            None => {
                log_e!("Command is NULL / failed to be initialized!");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
        };
        let command_type = cmd.get_command_type();
        if !self.vpu_job.lock().unwrap().append_command(cmd) {
            log_e!("Command({:#x}) failed to push to list!", command_type);
            return ZE_RESULT_ERROR_UNKNOWN;
        }
        log_m!(
            LOGM_CMDLIST,
            "Successfully appended the command({:#x}) to CommandList",
            command_type
        );
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.hpp:180-204 appendCommandWithEvents<Cmd> — the
    /// command-prologue/epilogue machinery. `make` plays the role of
    /// Cmd::create(args...).
    fn append_command_with_events<F>(
        &self,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
        make: F,
    ) -> ze_result_t
    where
        F: FnOnce() -> Option<Arc<dyn Command>>,
    {
        let result = self.append_command_prologue(num_wait_events, ph_wait_events);
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let result = self.append_command(make());
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let result = self.append_command_epilogue(h_signal_event);
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        log_m!(
            LOGM_CMDLIST,
            "Successfully appended the command with hSignal({:p}), {} wait events({:p}).",
            h_signal_event,
            num_wait_events,
            ph_wait_events
        );
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:176-184 appendCommandPrologue /
    /// immediate_cmdlist.cpp:145-157 (the immediate override: synchronize
    /// first in non-async mode and reset a closed job).
    fn append_command_prologue(
        &self,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        if let Some(imm) = &self.immediate {
            // immediate_cmdlist.cpp:145-157 (the override — no closed check).
            let mut result = ZE_RESULT_SUCCESS;
            // immediate_cmdlist.cpp:149-151
            if imm.mode != ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS {
                result = unsafe { (*imm.p_command_queue).synchronize(u64::MAX) };
            }
            // immediate_cmdlist.cpp:153-155
            if self.vpu_job.lock().unwrap().is_closed() {
                self.reset();
            }
            if result != ZE_RESULT_SUCCESS {
                return result;
            }
            return self.append_wait_on_events(num_wait_events, ph_wait_events);
        }

        if self.is_cmd_list_closed() {
            // cmdlist.cpp:178-181
            crate::log_w!("CommandList has already been closed");
            return ZE_RESULT_ERROR_NOT_AVAILABLE;
        }

        self.append_wait_on_events(num_wait_events, ph_wait_events)
    }

    /// cmdlist.cpp:185-196 appendCommandEpilogue /
    /// immediate_cmdlist.cpp:235-257 (the immediate override also closes
    /// and submits the job).
    fn append_command_epilogue(&self, h_event: ze_event_handle_t) -> ze_result_t {
        if let Some(imm) = &self.immediate {
            // immediate_cmdlist.cpp:167-195 appendSignalEvent override is
            // inlined by the immediate appendSignalEvent below; the epilogue
            // signals then closes + executes + resets.
            if !h_event.is_null() {
                let result = self.append_signal_event_immediate(h_event);
                if result != ZE_RESULT_SUCCESS {
                    return result;
                }
            }
            // immediate_cmdlist.cpp:241-256
            if !self.vpu_job.lock().unwrap().close_commands() {
                log_e!("Failed to close commands on immediate command list");
                return ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT;
            }
            let mut this_list = to_handle(self);
            let result = unsafe {
                (*imm.p_command_queue).execute_command_lists(
                    1,
                    &mut this_list,
                    std::ptr::null_mut(),
                )
            };
            if result != ZE_RESULT_SUCCESS {
                log_e!("Immediate command list execution failed");
                return result;
            }
            let ctx = self.ctx.clone();
            *self.vpu_job.lock().unwrap() = VpuJob::new(ctx);
            return ZE_RESULT_SUCCESS;
        }

        // cmdlist.cpp:185-196
        if !h_event.is_null() {
            let result = self.append_signal_event(h_event);
            if result != ZE_RESULT_SUCCESS {
                log_e!(
                    "Failed to append signal event command (handle: {:p}, error: {:#x}).",
                    h_event,
                    result
                );
                return result;
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:198-205 appendBarrier.
    pub fn append_barrier(
        &self,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        self.append_command_with_events(h_signal_event, num_wait_events, ph_wait_events, || {
            Some(VpuBarrierCommand::create() as Arc<dyn Command>)
        })
    }

    /// cmdlist.cpp:207-240 appendMemoryCopy.
    pub fn append_memory_copy(
        &self,
        dstptr: *mut c_void,
        srcptr: *const c_void,
        size: usize,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        if dstptr.is_null() || srcptr.is_null() {
            log_e!("Pointer to destination/source memory passed as nullptr");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if size == 0 {
            log_e!("Invalid memory copy size");
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }

        let src_bo = self.ctx.find_buffer_object(srcptr);
        let dst_bo = self.ctx.find_buffer_object(dstptr);
        let (src_bo, dst_bo) = match (src_bo, dst_bo) {
            (Some(s), Some(d)) => (s, d),
            _ => {
                // cmdlist.cpp:226 dereferences the BOs — a missing BO is a
                // null-deref in the C++; return the allocation error.
                log_e!("Memory copy source or destination not allocated by context");
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }
        };

        if !src_bo.is_in_range_size(srcptr, size) || !dst_bo.is_in_range_size(dstptr, size) {
            log_e!("Memory copy range exceeds source or destination allocation");
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }

        self.append_command_with_events(h_signal_event, num_wait_events, ph_wait_events, || {
            VpuCopyCommand::create(self.ctx.as_ref(), srcptr, &src_bo, dstptr, &dst_bo, size)
                .map(|c| c as Arc<dyn Command>)
        })
    }

    /// cmdlist.cpp:242-279 appendMemoryFill.
    pub fn append_memory_fill(
        &self,
        ptr: *mut c_void,
        pattern: *const c_void,
        pattern_size: usize,
        size: usize,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        if ptr.is_null() {
            log_e!("Pointer to memory passed as nullptr");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if pattern.is_null() {
            log_e!("Pointer to value to initialize memory passed as nullptr");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if !(pattern_size == 1 || pattern_size == 2 || pattern_size == 4) {
            log_e!(
                "Invalid pattern size {}. Value should be power of 2. Max = 4.",
                pattern_size
            );
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }

        if self.ctx.get_device_capabilities().npu_arch >= NpuArch::Npu40xx {
            self.append_memory_fill_cmd(
                ptr,
                pattern,
                pattern_size,
                size,
                h_signal_event,
                num_wait_events,
                ph_wait_events,
            )
        } else {
            self.append_memory_fill_as_copy_cmd(
                ptr,
                pattern,
                pattern_size,
                size,
                h_signal_event,
                num_wait_events,
                ph_wait_events,
            )
        }
    }

    /// cmdlist.cpp:281-343 appendMemoryFillCmd.
    fn append_memory_fill_cmd(
        &self,
        ptr: *mut c_void,
        pattern: *const c_void,
        pattern_size: usize,
        size: usize,
        h_signal_event: ze_event_handle_t,
        mut num_wait_events: u32,
        mut ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        let mut fill_pattern: u32 = 0;
        unsafe {
            match pattern_size {
                4 => fill_pattern = *(pattern as *const u32),
                2 => {
                    fill_pattern = *(pattern as *const u16) as u32;
                    fill_pattern |= fill_pattern << 16;
                }
                1 => {
                    fill_pattern = 0;
                    std::ptr::copy_nonoverlapping(
                        pattern,
                        &mut fill_pattern as *mut u32 as *mut c_void,
                        1,
                    );
                }
                _ => {
                    log_e!("Unsupported pattern size");
                    return ZE_RESULT_ERROR_INVALID_SIZE;
                }
            }
        }

        let ptr_bo = match self.ctx.find_buffer_object(ptr) {
            Some(bo) => bo,
            None => {
                log_e!("Buffer object not found");
                return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        };

        // cmdlist.cpp:315-318 — single fill operations are limited to 8 MB.
        const FILL_SIZE_LIMIT: usize = 8 << 20;

        let mut size_left = size;
        let mut offset = 0usize;
        let mut result = ZE_RESULT_SUCCESS;
        while size_left > 0 {
            let fill_size = size_left.min(FILL_SIZE_LIMIT);
            result = self.append_command_with_events(
                if size_left <= FILL_SIZE_LIMIT {
                    h_signal_event
                } else {
                    std::ptr::null_mut()
                },
                num_wait_events,
                ph_wait_events,
                || {
                    VpuFillCommand::create(
                        unsafe { (ptr as *mut u8).add(offset) as *mut c_void },
                        ptr_bo.clone(),
                        fill_size as u64,
                        fill_pattern,
                    )
                    .map(|c| c as Arc<dyn Command>)
                },
            );
            if result != ZE_RESULT_SUCCESS {
                log_e!("Failed to append fill command to list");
                break;
            }
            size_left -= fill_size;
            offset += fill_size;
            num_wait_events = 0;
            ph_wait_events = std::ptr::null_mut();
        }
        result
    }

    /// cmdlist.cpp:345-378 appendMemoryFillAsCopyCmd (pre-NPU40XX).
    fn append_memory_fill_as_copy_cmd(
        &self,
        ptr: *mut c_void,
        pattern: *const c_void,
        pattern_size: usize,
        size: usize,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        let result = self.append_command_prologue(0, std::ptr::null_mut());
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let pattern_bo = self
            .ctx
            .create_untracked_buffer_object(size + pattern_size, BoType::CACHED_DMA);
        let pattern_bo = match pattern_bo {
            Some(bo) => bo,
            None => {
                log_e!("Failed to allocate memory");
                return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        };

        unsafe {
            if !pattern_bo.fill_buffer(std::slice::from_raw_parts(
                pattern as *const u8,
                pattern_size,
            )) {
                log_e!("Failed to fill memory");
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }
        }

        // cmdlist.cpp:367-378 — fill by memory copy from the internal
        // filled buffer to the user buffer.
        let fill_bo = self.ctx.find_buffer_object(ptr);
        let fill_bo = match fill_bo {
            Some(bo) => bo,
            None => {
                log_e!("Buffer object not found");
                return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        };
        self.append_command_with_events(h_signal_event, num_wait_events, ph_wait_events, || {
            VpuCopyCommand::create(
                self.ctx.as_ref(),
                pattern_bo.get_base_pointer() as *const c_void,
                &pattern_bo,
                ptr,
                &fill_bo,
                size,
            )
            .map(|c| c as Arc<dyn Command>)
        })
    }

    /// cmdlist.cpp:380-459 appendMemoryCopyRegion (2D only).
    #[allow(clippy::too_many_arguments)]
    pub fn append_memory_copy_region(
        &self,
        dstptr: *mut c_void,
        dst_region: *const ze_copy_region_t,
        dst_pitch: u32,
        dst_slice_pitch: u32,
        srcptr: *const c_void,
        src_region: *const ze_copy_region_t,
        src_pitch: u32,
        src_slice_pitch: u32,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        if dstptr.is_null() || srcptr.is_null() {
            log_e!("Source or destination pointer is nullptr");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if dst_region.is_null() || src_region.is_null() {
            log_e!("The pointer to the source or destination region is nullptr");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        unsafe {
            let dr = &*dst_region;
            let sr = &*src_region;
            if dr.width != sr.width || dr.height != sr.height || dr.depth != sr.depth {
                log_e!("Incorrect region dimensions");
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }
            if dr.width == 0 {
                log_e!("Invalid value for the region width");
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }
            if dst_pitch < dr.width {
                log_e!("Invalid value for the destination pitch");
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }
            if dst_slice_pitch != 0 || src_slice_pitch != 0 {
                log_e!("Slice pitch value other than 0 is not supported");
                return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
            }
            if dr.depth != 1 || sr.depth != 1 {
                log_e!("The region depth value other than 1 is not supported");
                return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
            }
            if dr.originZ != 0 || sr.originZ != 0 {
                log_e!("The origin z offset other than 0 is not supported");
                return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
            }

            let mut result = ZE_RESULT_SUCCESS;
            for y in 0..dr.height {
                let src_offset = (sr.originX + (sr.originY + y) * src_pitch) as usize;
                let dst_offset = (dr.originX + (dr.originY + y) * dst_pitch) as usize;

                let src = (srcptr as *const u8).add(src_offset) as *const c_void;
                let dst = (dstptr as *mut u8).add(dst_offset) as *mut c_void;
                let src_bo = self.ctx.find_buffer_object(src);
                let dst_bo = self.ctx.find_buffer_object(dst);
                let (src_bo, dst_bo) = match (src_bo, dst_bo) {
                    (Some(s), Some(d)) => (s, d),
                    _ => {
                        log_e!("Memory copy source or destination not allocated by context");
                        return ZE_RESULT_ERROR_INVALID_SIZE;
                    }
                };

                result = self.append_command_with_events(
                    h_signal_event,
                    num_wait_events,
                    ph_wait_events,
                    || {
                        VpuCopyCommand::create(
                            self.ctx.as_ref(),
                            src,
                            &src_bo,
                            dst,
                            &dst_bo,
                            dr.width as usize,
                        )
                        .map(|c| c as Arc<dyn Command>)
                    },
                );
                if result != ZE_RESULT_SUCCESS {
                    log_e!("Failed to append copy command to list");
                    break;
                }
            }
            result
        }
    }

    /// cmdlist.cpp:461-473 appendWriteGlobalTimestamp (BO form, used by
    /// Device::getGlobalTimestamps).
    pub fn append_write_global_timestamp_bo(
        &self,
        timestamp_bo: Arc<VpuBufferObject>,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        let ts_type = self.ctx.get_fw_timestamp_type();
        self.append_command_with_events(h_signal_event, num_wait_events, ph_wait_events, || {
            VpuTimestampCommand::create(
                timestamp_bo.get_base_pointer() as *mut u64,
                timestamp_bo.clone(),
                ts_type,
            )
            .map(|c| c as Arc<dyn Command>)
        })
    }

    /// cmdlist.cpp:475-521 appendWriteGlobalTimestamp (user pointer form).
    pub fn append_write_global_timestamp(
        &self,
        dstptr: *mut u64,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        if dstptr.is_null() {
            log_e!("dstptr is NULL");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        let dst_bo = match self.ctx.find_buffer_object(dstptr as *const c_void) {
            Some(bo) => bo,
            None => {
                log_e!("Buffer object not found");
                return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        };

        let aligned_bo = match self
            .ctx
            .create_untracked_buffer_object(8, BoType::CACHED_FW)
        {
            Some(bo) => bo,
            None => {
                log_e!("Failed to allocate memory");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
        };
        unsafe { std::ptr::write_bytes(aligned_bo.get_base_pointer(), 0, 8) };

        let result = self.append_command_prologue(num_wait_events, ph_wait_events);
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let ts_type = self.ctx.get_fw_timestamp_type();
        let result = self.append_command(
            VpuTimestampCommand::create(
                aligned_bo.get_base_pointer() as *mut u64,
                aligned_bo.clone(),
                ts_type,
            )
            .map(|c| c as Arc<dyn Command>),
        );
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let result = self.append_command(
            VpuCopyCommand::create(
                self.ctx.as_ref(),
                aligned_bo.get_base_pointer() as *const c_void,
                &aligned_bo,
                dstptr as *mut c_void,
                &dst_bo,
                8,
            )
            .map(|c| c as Arc<dyn Command>),
        );
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        self.append_command_epilogue(h_signal_event)
    }

    /// cmdlist.cpp:598-629 appendSignalEvent /
    /// immediate_cmdlist.cpp:167-195 (the immediate override skips the
    /// prologue/epilogue recursion).
    pub fn append_signal_event(&self, h_event: ze_event_handle_t) -> ze_result_t {
        if self.immediate.is_some() {
            return self.append_signal_event_immediate(h_event);
        }
        let result = self.append_command_prologue(0, std::ptr::null_mut());
        if result != ZE_RESULT_SUCCESS {
            return result;
        }
        let result = self.append_signal_event_command(h_event);
        if result != ZE_RESULT_SUCCESS {
            return result;
        }
        self.append_command_epilogue(std::ptr::null_mut())
    }

    fn append_signal_event_immediate(&self, h_event: ze_event_handle_t) -> ze_result_t {
        self.append_signal_event_command(h_event)
    }

    /// The shared signal-command construction (cmdlist.cpp:603-628).
    fn append_signal_event_command(&self, h_event: ze_event_handle_t) -> ze_result_t {
        let event = match unsafe { from_handle::<Event>(h_event) } {
            Some(e) => e,
            None => {
                log_e!("Failed to get event handle");
                return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
            }
        };

        let ev_sync_ptr = event.get_sync_pointer();
        if ev_sync_ptr.is_null() {
            log_e!("Invalid sync pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }

        let result = if event.is_counter_based_event() {
            // cmdlist.cpp:615-619 VPUCounterEventSignalCommand
            crate::vpu::command::event_command::VpuEventCommand::create_counter_signal(
                ev_sync_ptr,
                event.get_associated_bo(),
                event.counter_value_ref(),
            )
            .map(|c| c as Arc<dyn Command>)
        } else {
            // cmdlist.cpp:620 VPUEventSignalCommand
            crate::vpu::command::event_command::VpuEventCommand::create_signal(
                ev_sync_ptr,
                event.get_associated_bo(),
            )
            .map(|c| c as Arc<dyn Command>)
        };
        let result = self.append_command(result);
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        event.associate_job(&self.vpu_job);
        log_m!(
            LOGM_CMDLIST,
            "Successfully appended signal event command to CommandList"
        );
        if self.immediate.is_some() {
            // immediate_cmdlist.cpp:194 — no epilogue recursion
            ZE_RESULT_SUCCESS
        } else {
            self.append_command_epilogue(std::ptr::null_mut())
        }
    }

    /// cmdlist.cpp:631-670 appendWaitOnEvents /
    /// immediate_cmdlist.cpp:197-233 (the immediate override).
    pub fn append_wait_on_events(
        &self,
        num_events: u32,
        ph_event: *mut ze_event_handle_t,
    ) -> ze_result_t {
        // cmdlist.cpp:632-634 — numEvents must be 0 if phWaitEvents is null
        if num_events > 0 && ph_event.is_null() {
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }
        if num_events == 0 {
            return ZE_RESULT_SUCCESS;
        }

        if self.immediate.is_none() {
            // cmdlist.cpp:639-642 — only the base class walks the prologue.
            let result = self.append_command_prologue(0, std::ptr::null_mut());
            if result != ZE_RESULT_SUCCESS {
                return result;
            }
        }

        for i in 0..num_events {
            let event = match unsafe { from_handle::<Event>(*ph_event.add(i as usize)) } {
                Some(e) => e,
                None => {
                    log_e!("Failed to get event handle");
                    return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
                }
            };

            let ev_sync_ptr = event.get_sync_pointer();
            if ev_sync_ptr.is_null() {
                log_e!("Invalid sync pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
            }

            let result = if event.is_counter_based_event() {
                // cmdlist.cpp:656-660 VPUCounterEventWaitCommand
                crate::vpu::command::event_command::VpuEventCommand::create_counter_wait(
                    ev_sync_ptr,
                    event.get_associated_bo(),
                    event.counter_value_ref(),
                )
                .map(|c| c as Arc<dyn Command>)
            } else {
                // cmdlist.cpp:662 VPUEventWaitCommand
                crate::vpu::command::event_command::VpuEventCommand::create_wait(
                    ev_sync_ptr,
                    event.get_associated_bo(),
                )
                .map(|c| c as Arc<dyn Command>)
            };
            let result = self.append_command(result);
            if result != ZE_RESULT_SUCCESS {
                return result;
            }
            log_m!(
                LOGM_CMDLIST,
                "Successfully appended event wait command to CommandList"
            );
        }

        if self.immediate.is_some() {
            // immediate_cmdlist.cpp:232 — no epilogue
            ZE_RESULT_SUCCESS
        } else {
            self.append_command_epilogue(std::ptr::null_mut())
        }
    }

    /// cmdlist.cpp:672-706 appendEventReset.
    pub fn append_event_reset(&self, h_event: ze_event_handle_t) -> ze_result_t {
        let event = match unsafe { from_handle::<Event>(h_event) } {
            Some(e) => e,
            None => {
                log_e!("Failed to get event handle");
                return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
            }
        };

        if event.is_counter_based_event() {
            // cmdlist.cpp:679-681 — CounterBasedEvent cannot be reset
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }

        let result = self.append_command_prologue(0, std::ptr::null_mut());
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let ev_sync_ptr = event.get_sync_pointer();
        if ev_sync_ptr.is_null() {
            log_e!("Invalid sync pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }

        // cmdlist.cpp:693 VPUEventResetCommand::create
        let cmd = crate::vpu::command::event_command::VpuEventCommand::create_reset(
            ev_sync_ptr,
            event.get_associated_bo(),
        )
        .map(|c| c as Arc<dyn Command>);
        let cmd = match cmd {
            Some(c) => c,
            None => {
                log_e!("Failed to initialize reset event Command");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
        };

        let result = self.append_command(Some(cmd));
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        log_m!(
            LOGM_CMDLIST,
            "Successfully appended reset event command to CommandList"
        );
        self.append_command_epilogue(std::ptr::null_mut())
    }

    /// cmdlist.cpp:768-793 getNextCommandId (mutable command ids).
    pub fn get_next_command_id(
        &self,
        desc: *const ze_mutable_command_id_exp_desc_t,
        p_command_id: *mut u64,
    ) -> ze_result_t {
        if !self.is_mutable {
            log_e!("Command list is not mutable. Unable to get the next command id");
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        if self.is_cmd_list_closed() {
            log_e!("Command list is closed. Unable to get the next command id");
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }

        unsafe {
            match (*desc).flags {
                ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED
                | ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS => {
                    *p_command_id = self.inferences.borrow().len() as u64;
                }
                flags => {
                    log_e!(
                        "Unsupported flag ({:#x}) in ze_mutable_command_id_exp_desc_t::flags.",
                        flags
                    );
                    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
                }
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// cmdlist.cpp:523-553 appendGraphInitialize.
    pub fn append_graph_initialize(
        &self,
        h_graph: crate::l0::graph::ze_graph_handle_t,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        let result = self.append_command_prologue(num_wait_events, ph_wait_events);
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let graph = match unsafe { from_handle::<crate::l0::graph::Graph>(h_graph) } {
            Some(g) => g,
            None => {
                log_e!("Graph object is NULL");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
        };

        // graph->allocateGraphInitCommand(ctx) — the elf parser's empty
        // command (elf_parser.cpp:1145-1152) is a job no-op; the Rust port
        // returns the initialize result and no command.
        let cmd = match graph.allocate_graph_init_command() {
            Ok(cmd) => cmd,
            Err(_) => {
                log_e!("Graph-Initialize Command failed to be initialized!");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
        };
        if let Some(cmd) = cmd {
            if !self.vpu_job.lock().unwrap().append_command(cmd) {
                log_e!("Failed to push Graph-Initialize command to list!");
                return ZE_RESULT_ERROR_UNKNOWN;
            }
        }

        let ret = self.append_command_epilogue(h_signal_event);
        if ret == ZE_RESULT_SUCCESS {
            log_m!(
                LOGM_CMDLIST,
                "Successfully appended graph initialize command to CommandList"
            );
        }
        ret
    }

    /// cmdlist.cpp:555-594 appendGraphExecute.
    pub fn append_graph_execute(
        &self,
        h_graph: crate::l0::graph::ze_graph_handle_t,
        h_profiling_query: crate::l0::profiling_data::Handle,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        let result = self.append_command_prologue(num_wait_events, ph_wait_events);
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let graph = match unsafe { from_handle::<crate::l0::graph::Graph>(h_graph) } {
            Some(g) => g,
            None => {
                log_e!("Invalid graph handle");
                return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
            }
        };

        // cmdlist.cpp:568-576 — the profiling query is required when the
        // graph has profiling output.
        let profiling_query = if graph.get_profiling_output_size() != 0 {
            match unsafe {
                from_handle::<crate::l0::profiling_data::GraphProfilingQuery>(h_profiling_query)
            } {
                Some(q) => Some(q),
                None => {
                    log_e!("Invalid profiling query handle");
                    return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
                }
            }
        } else {
            None
        };

        let cmd = match graph.allocate_graph_execute_command(profiling_query) {
            Some(cmd) => cmd,
            None => {
                log_e!("Graph-Execute Command failed to be initialized!");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
        };
        // cmdlist.hpp:204 — the graph-execute commands (mutable-command ids).
        self.inferences
            .borrow_mut()
            .push(Arc::into_raw(cmd.clone()) as *mut c_void);

        let cmd = cmd as Arc<dyn Command>;
        if !self.vpu_job.lock().unwrap().append_command(cmd) {
            log_e!("Failed to push Graph-Execute command to list!");
            return ZE_RESULT_ERROR_UNKNOWN;
        }

        let ret = self.append_command_epilogue(h_signal_event);
        if ret == ZE_RESULT_SUCCESS {
            log_m!(
                LOGM_CMDLIST,
                "Successfully appended graph execute command to CommandList"
            );
        }
        ret
    }

    /// cmdlist.cpp:708-741 appendMetricQueryBegin.
    pub fn append_metric_query_begin(
        &self,
        h_metric_query: crate::l0::metric::zet_metric_query_handle_t,
    ) -> ze_result_t {
        use crate::l0::metric::MetricQuery;
        use crate::vpu::command::query_command::VpuQueryBeginCommand;

        if h_metric_query.is_null() {
            log_e!("MetricQuery handle is NULL");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }

        let result = self.append_command_prologue(0, std::ptr::null_mut());
        if result != ZE_RESULT_SUCCESS {
            return result;
        }

        let metric_query = unsafe { &*(h_metric_query as *mut MetricQuery) };
        if !metric_query.is_group_activated() {
            log_e!("MetricQuery ({:p}) Group is not activated! Please activate metric group before Query Begin command.", metric_query);
            return ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE;
        }

        let cmd = VpuQueryBeginCommand::create(
            metric_query.metric_group_mask(),
            metric_query.get_metric_addr_ptr() as *mut c_void,
            metric_query.get_bo(),
        );
        let cmd = match cmd {
            Some(cmd) => cmd,
            None => {
                log_e!("Failed to initialize metric query begin Command");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
        };

        if !self.vpu_job.lock().unwrap().append_command(cmd) {
            log_e!("Failed to push metric query begin command to list!");
            return ZE_RESULT_ERROR_UNKNOWN;
        }

        log_m!(
            LOGM_CMDLIST,
            "Successfully appended metric query begin command to CommandList"
        );
        self.append_command_epilogue(std::ptr::null_mut())
    }

    /// cmdlist.cpp:743-771 appendMetricQueryEnd.
    pub fn append_metric_query_end(
        &self,
        h_metric_query: crate::l0::metric::zet_metric_query_handle_t,
        h_signal_event: ze_event_handle_t,
        num_wait_events: u32,
        ph_wait_events: *mut ze_event_handle_t,
    ) -> ze_result_t {
        use crate::l0::metric::MetricQuery;
        use crate::vpu::command::query_command::VpuQueryEndCommand;

        if h_metric_query.is_null() {
            log_e!("MetricQuery handle is NULL");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }

        let metric_query = unsafe { &*(h_metric_query as *mut MetricQuery) };
        if !metric_query.is_group_activated() {
            log_e!("MetricQuery ({:p}) Group is not activated! Please activate metric group before Query End command.", metric_query);
            return ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE;
        }

        self.append_command_with_events(h_signal_event, num_wait_events, ph_wait_events, || {
            VpuQueryEndCommand::create(
                metric_query.metric_group_mask(),
                metric_query.get_metric_addr_ptr() as *mut c_void,
                metric_query.get_bo(),
            )
            .map(|c| c as Arc<dyn Command>)
        })
    }

    /// cmdlist.cpp:798-874 getCommandUpdates (the pNext walker body).
    fn get_command_updates(
        p_next: *const c_void,
        updates_map: &mut crate::vpu::command::command::ArgumentUpdatesMap,
        inferences: &[*mut c_void],
        prev_command_id: &mut i64,
        prev_arg_index: &mut i32,
    ) -> Option<*const c_void> {
        unsafe {
            let stype = *(p_next as *const u32);
            match stype {
                ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC
                | ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC_DEPRECATED => {
                    let desc = &*(p_next as *const ze_mutable_graph_argument_exp_desc_t);
                    let command_id = desc.commandId;
                    if command_id as usize >= inferences.len() {
                        log_e!(
                            "Unable to mutate graph argument: invalid commandId {}",
                            command_id
                        );
                        return None;
                    }
                    let arg_index = desc.argIndex;
                    let command = inferences[command_id as usize];

                    let update = updates_map.entry(arg_index).or_default();
                    if update.ptr.is_some() {
                        crate::log_w!(
                            "Argument {} for command {} is being mutated more than once. Verify the values in ze_mutable_graph_argument_exp_desc_t structs",
                            arg_index, command_id
                        );
                    }
                    update.ptr = Some(desc.pArgValue as usize);
                    log_m!(
                        LOGM_CMDLIST,
                        "Mutate GraphArgument[{}] = {:p}",
                        arg_index,
                        desc.pArgValue
                    );

                    *prev_command_id = command_id as i64;
                    *prev_arg_index = arg_index as i32;
                    Some(desc.pNext)
                }
                crate::l0::graph::ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES => {
                    let desc =
                        &*(p_next as *const crate::l0::graph::ze_graph_argument_value_strides_t);

                    if *prev_command_id == -1 || *prev_arg_index == -1 {
                        log_e!("Unable to mutate graph argument strides. ze_mutable_graph_argument_exp_desc_t has to be present before ze_graph_argument_value_strides_t in structure chain");
                        return None;
                    }

                    let command_id = *prev_command_id as usize;
                    if command_id >= inferences.len() {
                        log_e!(
                            "Unable to mutate graph argument's strides: invalid commandId {}",
                            command_id
                        );
                        return None;
                    }
                    let arg_index = *prev_arg_index as u32;
                    let _command = inferences[command_id];

                    let mut strides: crate::vpu::command::command::ArgumentStrides =
                        [0; crate::vpu::command::DEVICE_BUFFER_MAX_STRIDES];
                    for i in 0..strides.len() {
                        strides[i] = desc.userStrides[i];
                    }
                    let update = updates_map.entry(arg_index).or_default();
                    if update.strides.is_some() {
                        crate::log_w!(
                            "Strides for argument {} for command {} are being mutated more than once.",
                            arg_index, command_id
                        );
                    }
                    update.strides = Some(strides);

                    log_m!(
                        LOGM_CMDLIST,
                        "Mutate GraphArgument[{}]'s strides",
                        arg_index
                    );

                    *prev_command_id = -1;
                    *prev_arg_index = -1;
                    Some(desc.pNext as *const c_void)
                }
                _ => {
                    log_e!(
                        "Unsupported descriptor type ({:#x}) to mutate commands.",
                        stype
                    );
                    None
                }
            }
        }
    }

    /// cmdlist.cpp:876-885 gatherCommandUpdates.
    fn gather_command_updates(
        p_next: *const c_void,
        updates_map: &mut crate::vpu::command::command::ArgumentUpdatesMap,
        inferences: &[*mut c_void],
    ) -> bool {
        let mut command_id: i64 = -1;
        let mut arg_index: i32 = -1;
        let mut p = p_next;
        while !p.is_null() {
            match Self::get_command_updates(
                p,
                updates_map,
                inferences,
                &mut command_id,
                &mut arg_index,
            ) {
                Some(next) => p = next,
                None => return false,
            }
        }
        true
    }

    /// cmdlist.cpp:887-921 updateMutableCommands.
    pub fn update_mutable_commands(
        &self,
        desc: *const ze_mutable_commands_exp_desc_t,
    ) -> ze_result_t {
        if !self.is_mutable {
            log_e!("Command list is not mutable. Unable to update mutable commands");
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        unsafe {
            if (*desc).flags != 0 {
                log_e!("ze_mutable_commands_exp_desc_t::flags must be 0");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            let mut updates_map = crate::vpu::command::command::ArgumentUpdatesMap::new();
            let inferences = self.inferences.borrow().clone();
            if !Self::gather_command_updates((*desc).pNext, &mut updates_map, &inferences)
                || updates_map.is_empty()
                || inferences.is_empty()
            {
                log_e!("Unable to gather command updates. Verify the values in ze_mutable_commands_exp_desc_t struct");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            // The updates apply to the inference commands keyed by
            // commandId (the C++ maps VPUCommand* → updates; the Rust maps
            // them onto each inference in order).
            for command_ptr in &inferences {
                let command = &*((*command_ptr
                    as *mut crate::vpu::command::inference_execute::VpuInferenceExecute)
                    .cast::<crate::vpu::command::inference_execute::VpuInferenceExecute>());
                if !command.set_updates(&updates_map) {
                    log_e!(
                        "Unable to set updates for command with type {:#x}",
                        command.get_command_type()
                    );
                    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
                }
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// immediate_cmdlist.cpp:109-116 getIndex.
    pub fn get_index(&self, p_index: *mut u32) -> ze_result_t {
        if p_index.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        match &self.immediate {
            Some(imm) => unsafe { *p_index = imm.index },
            // cmdlist.hpp:80 — the base returns INVALID_ARGUMENT
            None => return ZE_RESULT_ERROR_INVALID_ARGUMENT,
        }
        ZE_RESULT_SUCCESS
    }

    /// immediate_cmdlist.cpp:118-125 getImmediateFlags.
    pub fn get_immediate_flags(&self, p_flags: *mut ze_command_queue_flags_t) -> ze_result_t {
        if p_flags.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        match &self.immediate {
            Some(imm) => unsafe { *p_flags = imm.flags },
            None => return ZE_RESULT_ERROR_INVALID_ARGUMENT,
        }
        ZE_RESULT_SUCCESS
    }

    /// immediate_cmdlist.cpp:127-134 getImmediateMode.
    pub fn get_immediate_mode(&self, p_mode: *mut ze_command_queue_mode_t) -> ze_result_t {
        if p_mode.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        match &self.immediate {
            Some(imm) => unsafe { *p_mode = imm.mode },
            None => return ZE_RESULT_ERROR_INVALID_ARGUMENT,
        }
        ZE_RESULT_SUCCESS
    }

    /// immediate_cmdlist.cpp:136-143 getImmediatePriority.
    pub fn get_immediate_priority(
        &self,
        p_priority: *mut ze_command_queue_priority_t,
    ) -> ze_result_t {
        if p_priority.is_null() {
            log_e!("Invalid data pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        match &self.immediate {
            Some(imm) => unsafe { *p_priority = imm.priority },
            None => return ZE_RESULT_ERROR_INVALID_ARGUMENT,
        }
        ZE_RESULT_SUCCESS
    }

    /// immediate_cmdlist.cpp:159-165 hostSynchronize.
    pub fn host_synchronize(&self, timeout: u64) -> ze_result_t {
        let result = match &self.immediate {
            Some(imm) => unsafe { (*imm.p_command_queue).synchronize(timeout) },
            // cmdlist.hpp:74 — the base returns UNINITIALIZED
            None => return ZE_RESULT_ERROR_UNINITIALIZED,
        };
        if result == ZE_RESULT_SUCCESS {
            self.reset();
        }
        result
    }
}

/// Context-object destructor for CommandList (cmdlist.cpp:147-151 /
/// immediate_cmdlist.cpp:93-98 destroy → removeObject).
pub unsafe fn destroy_command_list(ptr: *mut c_void) {
    let list = Box::from_raw(ptr as *mut CommandList);
    if list.immediate.is_some() {
        // immediate_cmdlist.cpp:93-98 — the queue is destroyed first.
        if let Some(imm) = &list.immediate {
            (*imm.p_command_queue).destroy();
        }
    }
    drop(list);
}

// ---------------------------------------------------------------------------
// api/ze_cmdlist.cpp — the L0 entry points
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn ze_command_list_create(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    desc: *const ze_command_list_desc_t,
    ph_command_list: *mut ze_command_list_handle_t,
) -> ze_result_t {
    CommandList::create(h_context, h_device, desc, ph_command_list)
}

pub unsafe extern "C" fn ze_command_list_create_immediate(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    altdesc: *const ze_command_queue_desc_t,
    ph_command_list: *mut ze_command_list_handle_t,
) -> ze_result_t {
    CommandList::create_immediate(h_context, h_device, altdesc, ph_command_list)
}

pub unsafe extern "C" fn ze_command_list_destroy(
    h_command_list: ze_command_list_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .destroy()
}

pub unsafe extern "C" fn ze_command_list_close(
    h_command_list: ze_command_list_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .close()
}

pub unsafe extern "C" fn ze_command_list_reset(
    h_command_list: ze_command_list_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .reset()
}

pub unsafe extern "C" fn ze_command_list_append_barrier(
    h_command_list: ze_command_list_handle_t,
    h_signal_event: ze_event_handle_t,
    num_wait_events: u32,
    ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .append_barrier(h_signal_event, num_wait_events, ph_wait_events)
}

/// api/ze_cmdlist.cpp:45-70 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_memory_ranges_barrier(
    _h_command_list: ze_command_list_handle_t,
    _num_ranges: u32,
    _p_range_sizes: *const usize,
    _p_ranges: *const *const c_void,
    _h_signal_event: ze_event_handle_t,
    _num_wait_events: u32,
    _ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_command_list_append_memory_copy(
    h_command_list: ze_command_list_handle_t,
    dstptr: *mut c_void,
    srcptr: *const c_void,
    size: usize,
    h_event: ze_event_handle_t,
    num_wait_events: u32,
    ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .append_memory_copy(
            dstptr,
            srcptr,
            size,
            h_event,
            num_wait_events,
            ph_wait_events,
        )
}

pub unsafe extern "C" fn ze_command_list_append_memory_fill(
    h_command_list: ze_command_list_handle_t,
    ptr: *mut c_void,
    pattern: *const c_void,
    pattern_size: usize,
    size: usize,
    h_event: ze_event_handle_t,
    num_wait_events: u32,
    ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .append_memory_fill(
            ptr,
            pattern,
            pattern_size,
            size,
            h_event,
            num_wait_events,
            ph_wait_events,
        )
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ze_command_list_append_memory_copy_region(
    h_command_list: ze_command_list_handle_t,
    dstptr: *mut c_void,
    dst_region: *const ze_copy_region_t,
    dst_pitch: u32,
    dst_slice_pitch: u32,
    srcptr: *const c_void,
    src_region: *const ze_copy_region_t,
    src_pitch: u32,
    src_slice_pitch: u32,
    h_signal_event: ze_event_handle_t,
    num_wait_events: u32,
    ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .append_memory_copy_region(
            dstptr,
            dst_region,
            dst_pitch,
            dst_slice_pitch,
            srcptr,
            src_region,
            src_pitch,
            src_slice_pitch,
            h_signal_event,
            num_wait_events,
            ph_wait_events,
        )
}

/// api/ze_cmdlist.cpp:449-471 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_image_copy(
    _h_command_list: ze_command_list_handle_t,
    _h_dst_image: ze_image_handle_t,
    _h_src_image: ze_image_handle_t,
    _h_event: ze_event_handle_t,
    _num_wait_events: u32,
    _ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_cmdlist.cpp:473-497 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_image_copy_region(
    _h_command_list: ze_command_list_handle_t,
    _h_dst_image: ze_image_handle_t,
    _h_src_image: ze_image_handle_t,
    _p_dst_region: *const c_void,
    _p_src_region: *const c_void,
    _h_event: ze_event_handle_t,
    _num_wait_events: u32,
    _ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_cmdlist.cpp:499-524 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_image_copy_to_memory(
    _h_command_list: ze_command_list_handle_t,
    _dstptr: *mut c_void,
    _h_src_image: ze_image_handle_t,
    _p_src_region: *const c_void,
    _h_event: ze_event_handle_t,
    _num_wait_events: u32,
    _ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_cmdlist.cpp:526-551 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_image_copy_from_memory(
    _h_command_list: ze_command_list_handle_t,
    _h_dst_image: ze_image_handle_t,
    _srcptr: *const c_void,
    _p_dst_region: *const c_void,
    _h_event: ze_event_handle_t,
    _num_wait_events: u32,
    _ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_cmdlist.cpp:553-561 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_memory_prefetch(
    _h_command_list: ze_command_list_handle_t,
    _ptr: *const c_void,
    _size: usize,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_cmdlist.cpp:563-573 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_mem_advise(
    _h_command_list: ze_command_list_handle_t,
    _h_device: ze_device_handle_t,
    _ptr: *const c_void,
    _size: usize,
    _advice: u32,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_cmdlist.cpp:575-603 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_memory_copy_from_context(
    _h_command_list: ze_command_list_handle_t,
    _dstptr: *mut c_void,
    _h_context_src: ze_context_handle_t,
    _srcptr: *const c_void,
    _size: usize,
    _h_signal_event: ze_event_handle_t,
    _num_wait_events: u32,
    _ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_command_list_append_write_global_timestamp(
    h_command_list: ze_command_list_handle_t,
    dstptr: *mut u64,
    h_signal_event: ze_event_handle_t,
    num_wait_events: u32,
    ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .append_write_global_timestamp(dstptr, h_signal_event, num_wait_events, ph_wait_events)
}

/// api/ze_cmdlist.cpp:636-664 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_command_list_append_query_kernel_timestamps(
    _h_command_list: ze_command_list_handle_t,
    _num_events: u32,
    _ph_events: *mut ze_event_handle_t,
    _dstptr: *mut c_void,
    _p_offsets: *const usize,
    _h_signal_event: ze_event_handle_t,
    _num_wait_events: u32,
    _ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_command_list_get_next_command_id_exp(
    h_command_list: ze_command_list_handle_t,
    desc: *const ze_mutable_command_id_exp_desc_t,
    p_command_id: *mut u64,
) -> ze_result_t {
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .get_next_command_id(desc, p_command_id)
}

pub unsafe extern "C" fn ze_command_list_update_mutable_commands_exp(
    h_command_list: ze_command_list_handle_t,
    desc: *const ze_mutable_commands_exp_desc_t,
) -> ze_result_t {
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .update_mutable_commands(desc)
}

pub unsafe extern "C" fn ze_command_list_append_signal_event(
    h_command_list: ze_command_list_handle_t,
    h_event: ze_event_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .append_signal_event(h_event)
}

pub unsafe extern "C" fn ze_command_list_append_wait_on_events(
    h_command_list: ze_command_list_handle_t,
    num_events: u32,
    ph_events: *mut ze_event_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .append_wait_on_events(num_events, ph_events)
}

pub unsafe extern "C" fn ze_command_list_append_event_reset(
    h_command_list: ze_command_list_handle_t,
    h_event: ze_event_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .append_event_reset(h_event)
}

pub unsafe extern "C" fn ze_command_list_host_synchronize(
    h_command_list: ze_command_list_handle_t,
    timeout: u64,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .host_synchronize(timeout)
}

pub unsafe extern "C" fn ze_command_list_get_device_handle(
    h_command_list: ze_command_list_handle_t,
    ph_device: *mut ze_device_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .get_device_handle(ph_device)
}

pub unsafe extern "C" fn ze_command_list_get_context_handle(
    h_command_list: ze_command_list_handle_t,
    ph_context: *mut ze_context_handle_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .get_context_handle(ph_context)
}

pub unsafe extern "C" fn ze_command_list_get_ordinal(
    h_command_list: ze_command_list_handle_t,
    p_ordinal: *mut u32,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .get_ordinal(p_ordinal)
}

pub unsafe extern "C" fn ze_command_list_immediate_get_index(
    h_command_list_immediate: ze_command_list_handle_t,
    p_index: *mut u32,
) -> ze_result_t {
    if h_command_list_immediate.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list_immediate)
        .expect("bad command list handle")
        .get_index(p_index)
}

pub unsafe extern "C" fn ze_command_list_is_immediate(
    h_command_list: ze_command_list_handle_t,
    p_is_immediate: *mut ze_bool_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .is_immediate(p_is_immediate)
}

pub unsafe extern "C" fn ze_command_list_get_flags(
    h_command_list: ze_command_list_handle_t,
    p_flags: *mut ze_command_list_flags_t,
) -> ze_result_t {
    if h_command_list.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list)
        .expect("bad command list handle")
        .get_flags(p_flags)
}

pub unsafe extern "C" fn ze_command_list_immediate_get_flags(
    h_command_list_immediate: ze_command_list_handle_t,
    p_flags: *mut ze_command_queue_flags_t,
) -> ze_result_t {
    if h_command_list_immediate.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list_immediate)
        .expect("bad command list handle")
        .get_immediate_flags(p_flags)
}

pub unsafe extern "C" fn ze_command_list_immediate_get_mode(
    h_command_list_immediate: ze_command_list_handle_t,
    p_mode: *mut ze_command_queue_mode_t,
) -> ze_result_t {
    if h_command_list_immediate.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list_immediate)
        .expect("bad command list handle")
        .get_immediate_mode(p_mode)
}

pub unsafe extern "C" fn ze_command_list_immediate_get_priority(
    h_command_list_immediate: ze_command_list_handle_t,
    p_priority: *mut ze_command_queue_priority_t,
) -> ze_result_t {
    if h_command_list_immediate.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandList>(h_command_list_immediate)
        .expect("bad command list handle")
        .get_immediate_priority(p_priority)
}
