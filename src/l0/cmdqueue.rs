//! level_zero_driver/source/cmdqueue.{cpp,hpp} + api/ze_cmdqueue.cpp +
//! the queue-npu ext api/ext/ze_queue.cpp — L0::CommandQueue (1:1).

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::l0::cmdlist::CommandList;
use crate::l0::context::Context;
use crate::l0::device::{job_status_to_result, Device};
use crate::l0::fence::Fence;
use crate::l0::handles::*;
use crate::l0::timer::get_absolute_time_point_ns;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::command::job::VpuJob;
use crate::vpu::command_queue::{self, Priority, VpuDeviceQueue};
use crate::vpu::log::LOGM_CMDQUEUE;

/// cmdqueue.cpp:34-47 toVPUDevicePriority — the L0 → VPU queue priority
/// mapping.
pub fn to_vpu_device_priority(p: ze_command_queue_priority_t) -> Priority {
    match p {
        ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW => Priority::Idle,
        ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH => Priority::Realtime,
        ZE_COMMAND_QUEUE_PRIORITY_NORMAL => Priority::Normal,
        _ => {
            // cmdqueue.cpp:43-45 — uninitialized priority falls back to NORMAL
            log_e!("Requested conversion from uninialized priority");
            Priority::Normal
        }
    }
}

struct CqState {
    tracked_jobs: Vec<Arc<Mutex<VpuJob>>>,
    fences: std::collections::HashMap<usize, Box<Fence>>,
}

/// cmdqueue.hpp:37-105 CommandQueue : _ze_command_queue_handle_t.
pub struct CommandQueue {
    vpu_queue: Mutex<Box<dyn VpuDeviceQueue>>,
    p_context: *mut Context,
    ordinal: u32,
    index: u32,
    flags: ze_command_queue_flags_t,
    mode: ze_command_queue_mode_t,
    priority: ze_command_queue_priority_t,
    is_synchronous_mode: bool,
    /// cmdqueue.hpp:96-99 — fenceMutex + fences + trackedJobs (the C++
    /// tracks jobs outside the fence mutex; one state lock preserves both
    /// usages).
    state: Mutex<CqState>,
    /// cmdqueue.hpp:101-104 preemptionMutex + preemptionBuffer.
    preemption_mutex: Mutex<Option<Arc<crate::vpu::buffer_object::VpuBufferObject>>>,
}

impl CommandQueue {
    /// cmdqueue.cpp:49-65 CommandQueue ctor.
    fn new(
        context: *mut Context,
        queue: Box<dyn VpuDeviceQueue>,
        ordinal: u32,
        index: u32,
        flags: ze_command_queue_flags_t,
        mode: ze_command_queue_mode_t,
        priority: ze_command_queue_priority_t,
    ) -> CommandQueue {
        // cmdqueue.cpp:64
        unsafe { (*context).get_device_context().preemption_cache_load() };
        CommandQueue {
            vpu_queue: Mutex::new(queue),
            p_context: context,
            ordinal,
            index,
            flags,
            mode,
            priority,
            is_synchronous_mode: mode == ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
            state: Mutex::new(CqState {
                tracked_jobs: Vec::new(),
                fences: std::collections::HashMap::new(),
            }),
            preemption_mutex: Mutex::new(None),
        }
    }

    /// cmdqueue.cpp:79-163 CommandQueue::create.
    pub fn create(
        h_context: ze_context_handle_t,
        h_device: ze_device_handle_t,
        desc: *const ze_command_queue_desc_t,
        ph_command_queue: *mut ze_command_queue_handle_t,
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
        if ph_command_queue.is_null() {
            log_e!("Invalid phCommandQueue pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        unsafe {
            let p_device = from_handle::<Device>(h_device).expect("bad device handle");
            let flags = p_device.get_command_queue_group_flags((*desc).ordinal);
            if flags == 0 {
                log_e!("Invalid group ordinal");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            // cmdqueue.cpp:106-139 — the npu-ext pNext chain.
            let mut queue_creation_mode = command_queue::mode_flags::DEFAULT;
            if !(*desc).pNext.is_null() {
                let descriptor_type = *((*desc).pNext as *const u32);
                match descriptor_type {
                    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT => {
                        let p_next = &*((*desc).pNext as *const ze_command_queue_desc_npu_ext_t);
                        if p_next.turbo {
                            queue_creation_mode |= command_queue::mode_flags::TURBO;
                        }
                    }
                    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2 => {
                        let p_next = &*((*desc).pNext as *const ze_command_queue_desc_npu_ext_2_t);
                        if (*desc).mode == ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS
                            && p_next.options & ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC != 0
                        {
                            log_e!("Unsupported queue configuration, requested both SYNCHRONOUS and DEVICE SYNC mode");
                            return ZE_RESULT_ERROR_INVALID_ENUMERATION;
                        }
                        if p_next.options & ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC != 0 {
                            queue_creation_mode |= command_queue::mode_flags::IN_ORDER;
                        }
                        // cmdqueue.cpp:129-134 — device sync and turbo share
                        // the fence object; turbo is disabled with DEVICE_SYNC.
                        if p_next.options & ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC == 0
                            && p_next.options & ZE_NPU_COMMAND_QUEUE_OPTION_TURBO != 0
                        {
                            queue_creation_mode |= command_queue::mode_flags::TURBO;
                        }
                    }
                    _ => {}
                }
            }

            let p_context = from_handle::<Context>(h_context).expect("bad context handle");
            // cmdqueue.cpp:142-147 VPUDeviceQueue::create
            let vpu_queue = command_queue::create(
                p_context.get_device_context().as_ref(),
                to_vpu_device_priority((*desc).priority),
                queue_creation_mode,
            );
            let vpu_queue = match vpu_queue {
                Some(q) => q,
                None => {
                    log_e!("VPU Command queue creation failed.");
                    return ZE_RESULT_ERROR_UNINITIALIZED;
                }
            };

            let cmd_queue = Box::new(CommandQueue::new(
                h_context as *mut Context,
                vpu_queue,
                (*desc).ordinal,
                (*desc).index,
                (*desc).flags,
                (*desc).mode,
                (*desc).priority,
            ));
            *ph_command_queue = to_handle(cmd_queue.as_ref());
            // context.hpp:118-121 appendObject
            p_context.append_object(*ph_command_queue, destroy_command_queue);
            Box::leak(cmd_queue);
            log_m!(
                LOGM_CMDQUEUE,
                "CommandQueue created - {:p}",
                *ph_command_queue
            );
        }
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:165-169 destroy.
    pub fn destroy(&self) -> ze_result_t {
        unsafe { (*self.p_context).remove_object(self as *const CommandQueue as *mut c_void) };
        log_m!(
            LOGM_CMDQUEUE,
            "CommandQueue destroyed - {:p}",
            self as *const CommandQueue
        );
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:171-178 getOrdinal.
    pub fn get_ordinal(&self, p_ordinal: *mut u32) -> ze_result_t {
        if p_ordinal.is_null() {
            log_e!("Invalid pOrdinal pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_ordinal = self.ordinal };
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:180-187 getIndex.
    pub fn get_index(&self, p_index: *mut u32) -> ze_result_t {
        if p_index.is_null() {
            log_e!("Invalid pIndex pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_index = self.index };
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:189-196 getFlags.
    pub fn get_flags(&self, p_flags: *mut ze_command_queue_flags_t) -> ze_result_t {
        if p_flags.is_null() {
            log_e!("Invalid pFlags pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_flags = self.flags };
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:198-205 getMode.
    pub fn get_mode(&self, p_mode: *mut ze_command_queue_mode_t) -> ze_result_t {
        if p_mode.is_null() {
            log_e!("Invalid pMode pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_mode = self.mode };
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:207-214 getPriority.
    pub fn get_priority(&self, p_priority: *mut ze_command_queue_priority_t) -> ze_result_t {
        if p_priority.is_null() {
            log_e!("Invalid pPriority pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_priority = self.priority };
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:216-227 setPriorityExt.
    pub fn set_priority_ext(&mut self, new_priority: ze_command_queue_priority_t) -> ze_result_t {
        if new_priority > ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH {
            log_e!("Invalid priority value: {}", new_priority);
            return ZE_RESULT_ERROR_INVALID_ENUMERATION;
        }
        if !self
            .vpu_queue
            .lock()
            .unwrap()
            .set_priority(to_vpu_device_priority(new_priority))
        {
            return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
        }
        self.priority = new_priority;
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:229-257 createFence.
    pub fn create_fence(
        &self,
        desc: *const ze_fence_desc_t,
        ph_fence: *mut ze_fence_handle_t,
    ) -> ze_result_t {
        if desc.is_null() {
            log_e!("Invalid desc pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ph_fence.is_null() {
            log_e!("Invalid phFence pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            if (*desc).stype != ZE_STRUCTURE_TYPE_FENCE_DESC {
                log_e!("Invalid descriptor type ({})", (*desc).stype);
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
        }

        let fence = Box::new(Fence::new(
            self as *const CommandQueue as *mut CommandQueue,
            unsafe { &*desc },
        ));
        let handle = to_handle(fence.as_ref());
        unsafe { *ph_fence = handle };

        let mut state = self.state.lock().unwrap();
        state.fences.insert(handle as usize, fence);

        log_m!(LOGM_CMDQUEUE, "Fence created - {:p}", unsafe { *ph_fence });
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:259-262 destroyFence — erases (drops) the fence.
    pub fn destroy_fence(&self, p_fence: *mut Fence) {
        let mut state = self.state.lock().unwrap();
        state.fences.remove(&(p_fence as usize));
    }

    /// cmdqueue.cpp:264-363 executeCommandLists.
    pub fn execute_command_lists(
        &self,
        n_command_lists: u32,
        ph_command_lists: *mut ze_command_list_handle_t,
        h_fence: ze_fence_handle_t,
    ) -> ze_result_t {
        if ph_command_lists.is_null() {
            log_e!("Invalid pointer to phCommandLists");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if n_command_lists == 0 {
            log_e!("Invalid number of command lists");
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }

        // cmdqueue.cpp:277-288 — validate every list is closed.
        for i in 0..n_command_lists as usize {
            let cmd_list = unsafe { *(ph_command_lists.add(i)) as *mut CommandList };
            if cmd_list.is_null() {
                log_e!("Received nullptr from phCommandList[{}]", i);
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if !unsafe { (*cmd_list).is_cmd_list_closed() } {
                log_e!(
                    "Commands are not closed in phCommandList[{}]: {:p}",
                    i,
                    cmd_list
                );
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
        }

        // cmdqueue.cpp:290-301 — acquire (and pin for this submission) the
        // preemption buffer.
        let mut submission_preemption_buffer: Option<
            Arc<crate::vpu::buffer_object::VpuBufferObject>,
        > = None;
        let p_ctx = unsafe { &*self.p_context };
        if p_ctx.get_device_context().is_preemption_buffer_supported() {
            let mut preemption = self.preemption_mutex.lock().unwrap();
            if preemption.is_none() {
                *preemption = p_ctx.get_device_context().preemption_cache_acquire();
            }
            submission_preemption_buffer = preemption.clone();
        }

        let mut jobs: Vec<Arc<Mutex<VpuJob>>> = Vec::with_capacity(n_command_lists as usize);

        for i in 0..n_command_lists as usize {
            let cmd_list = unsafe { &*(*ph_command_lists.add(i) as *mut CommandList) };

            // cmdqueue.cpp:313-316 — skip empty lists.
            if cmd_list.get_num_commands() == 0 {
                log_m!(
                    LOGM_CMDQUEUE,
                    "Skipping submission of empty phCommandList[{}]: {:p}",
                    i,
                    cmd_list
                );
                continue;
            }

            let job = cmd_list.get_job();
            {
                let mut job_guard = job.lock().unwrap();
                // cmdqueue.cpp:324-327
                if !job_guard.update_on_submit() {
                    log_e!("Failed to update job on submit");
                    return ZE_RESULT_ERROR_UNKNOWN;
                }
                if let Some(preempt) = &submission_preemption_buffer {
                    job_guard.add_preemption_buffer(preempt);
                }
                // cmdqueue.cpp:333-338
                if !self.vpu_queue.lock().unwrap().submit(&mut *job_guard) {
                    log_e!(
                        "Failed to submit VPUJob({:p}) from phCommandList[{}]",
                        &*job_guard,
                        i
                    );
                    if std::io::Error::last_os_error().raw_os_error() == Some(-libc::EBADFD) {
                        return ZE_RESULT_ERROR_DEVICE_LOST;
                    }
                    return ZE_RESULT_ERROR_UNKNOWN;
                }
            }
            log_m!(LOGM_CMDQUEUE, "VPUJob submitted from phCommandList[{}]", i);
            jobs.push(job);
        }

        drop(submission_preemption_buffer);

        if !h_fence.is_null() {
            // cmdqueue.cpp:346-354
            let mut state = self.state.lock().unwrap();
            if !state.fences.contains_key(&(h_fence as usize)) {
                log_e!(
                    "Fence {:p} is not from this command queue {:p}",
                    h_fence,
                    self
                );
                return ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT;
            }
            let fence = state.fences.get_mut(&(h_fence as usize)).unwrap();
            fence.set_tracked_jobs(jobs);
        } else {
            // cmdqueue.cpp:356
            let mut state = self.state.lock().unwrap();
            state.tracked_jobs.extend(jobs);
        }

        if self.is_synchronous_mode {
            return self.synchronize(u64::MAX);
        }
        ZE_RESULT_SUCCESS
    }

    /// cmdqueue.cpp:365-388 synchronize.
    pub fn synchronize(&self, timeout: u64) -> ze_result_t {
        log_m!(LOGM_CMDQUEUE, "CommandQueue synchronize - {:p}", self);
        let abs_tp = get_absolute_time_point_ns(timeout);

        {
            let mut state = self.state.lock().unwrap();
            if state.tracked_jobs.is_empty() && state.fences.is_empty() {
                log_m!(LOGM_CMDQUEUE, "No CommandList submitted");
                return ZE_RESULT_SUCCESS;
            }
            // cmdqueue.cpp:376-380 — wait on every fence's jobs.
            for fence in state.fences.values_mut() {
                // Fence::waitForJobs (fence.cpp:55) calls back into
                // CommandQueue::waitFor_jobs below, which does not take the
                // state lock — same lock discipline as the C++ shared lock.
                let result = fence.wait_for_jobs_external(abs_tp);
                if result != ZE_RESULT_SUCCESS {
                    return result;
                }
            }
        }

        let tracked_jobs = self.state.lock().unwrap().tracked_jobs.clone();
        let result = self.wait_for_jobs(abs_tp, &tracked_jobs);
        if result != ZE_RESULT_NOT_READY {
            self.state.lock().unwrap().tracked_jobs.clear();
        }
        result
    }

    /// cmdqueue.cpp:390-410 waitForJobs.
    pub fn wait_for_jobs(&self, abs_time_point: i64, jobs: &[Arc<Mutex<VpuJob>>]) -> ze_result_t {
        for job in jobs {
            if !job.lock().unwrap().wait_for_completion(abs_time_point) {
                return ZE_RESULT_NOT_READY;
            }
        }

        // cmdqueue.cpp:398-405 — put the preemption buffer back once no
        // submission is using it (use_count == 2: map + our reference).
        let p_ctx = unsafe { &*self.p_context };
        if p_ctx.get_device_context().is_preemption_buffer_supported() {
            let mut preemption = self.preemption_mutex.lock().unwrap();
            if let Some(buf) = preemption.as_ref() {
                if Arc::strong_count(buf) == 2 {
                    *preemption = None;
                }
            }
        }

        // cmdqueue.cpp:407
        p_ctx.set_idle();

        job_status_to_result(jobs)
    }

    /// cmdqueue.cpp:412-426 setWorkloadType (ZE_extension_command_queue_npu).
    pub fn set_workload_type(
        &mut self,
        workload_type: ze_command_queue_workload_type_t,
    ) -> ze_result_t {
        match workload_type {
            ZE_WORKLOAD_TYPE_DEFAULT => {
                if !self.vpu_queue.lock().unwrap().to_default_priority() {
                    return ZE_RESULT_ERROR_UNKNOWN;
                }
            }
            ZE_WORKLOAD_TYPE_BACKGROUND => {
                if !self.vpu_queue.lock().unwrap().to_background_priority() {
                    return ZE_RESULT_ERROR_UNKNOWN;
                }
            }
            _ => return ZE_RESULT_ERROR_INVALID_ENUMERATION,
        }
        ZE_RESULT_SUCCESS
    }
}

impl Drop for CommandQueue {
    /// cmdqueue.cpp:67-77 ~CommandQueue — the WA to drop all jobs before
    /// preemption cache pruning.
    fn drop(&mut self) {
        let _ = self.synchronize(0);
        *self.preemption_mutex.lock().unwrap() = None;
        unsafe {
            (*self.p_context)
                .get_device_context()
                .preemption_cache_prune()
        };
        log_m!(LOGM_CMDQUEUE, "CommandQueue destroyed - {:p}", self);
    }
}

/// Context-object destructor for CommandQueue (cmdqueue.cpp:165-169
/// destroy → removeObject → unique_ptr dtor = ~CommandQueue).
pub unsafe fn destroy_command_queue(ptr: *mut c_void) {
    drop(Box::from_raw(ptr as *mut CommandQueue));
}

// ---------------------------------------------------------------------------
// api/ze_cmdqueue.cpp — the L0 entry points
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn ze_command_queue_create(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    desc: *const ze_command_queue_desc_t,
    ph_command_queue: *mut ze_command_queue_handle_t,
) -> ze_result_t {
    CommandQueue::create(h_context, h_device, desc, ph_command_queue)
}

pub unsafe extern "C" fn ze_command_queue_destroy(
    h_command_queue: ze_command_queue_handle_t,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .destroy()
}

pub unsafe extern "C" fn ze_command_queue_execute_command_lists(
    h_command_queue: ze_command_queue_handle_t,
    num_command_lists: u32,
    ph_command_lists: *mut ze_command_list_handle_t,
    h_fence: ze_fence_handle_t,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .execute_command_lists(num_command_lists, ph_command_lists, h_fence)
}

pub unsafe extern "C" fn ze_command_queue_synchronize(
    h_command_queue: ze_command_queue_handle_t,
    timeout: u64,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .synchronize(timeout)
}

pub unsafe extern "C" fn ze_command_queue_get_ordinal(
    h_command_queue: ze_command_queue_handle_t,
    p_ordinal: *mut u32,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .get_ordinal(p_ordinal)
}

pub unsafe extern "C" fn ze_command_queue_get_index(
    h_command_queue: ze_command_queue_handle_t,
    p_index: *mut u32,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .get_index(p_index)
}

pub unsafe extern "C" fn ze_command_queue_get_flags(
    h_command_queue: ze_command_queue_handle_t,
    p_flags: *mut ze_command_queue_flags_t,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .get_flags(p_flags)
}

pub unsafe extern "C" fn ze_command_queue_get_mode(
    h_command_queue: ze_command_queue_handle_t,
    p_mode: *mut ze_command_queue_mode_t,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .get_mode(p_mode)
}

pub unsafe extern "C" fn ze_command_queue_get_priority(
    h_command_queue: ze_command_queue_handle_t,
    p_priority: *mut ze_command_queue_priority_t,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .get_priority(p_priority)
}

pub unsafe extern "C" fn ze_command_queue_set_priority_ext(
    h_command_queue: ze_command_queue_handle_t,
    priority: ze_command_queue_priority_t,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle_mut::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .set_priority_ext(priority)
}

/// api/ext/ze_queue.cpp:13-32 zeCommandQueueSetWorkloadType.
pub unsafe extern "C" fn ze_command_queue_set_workload_type(
    h_command_queue: ze_command_queue_handle_t,
    workload_type: ze_command_queue_workload_type_t,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle_mut::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .set_workload_type(workload_type)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The L0 → VPU priority mapping (cmdqueue.cpp:34-47).
    #[test]
    fn priority_mapping() {
        assert_eq!(
            to_vpu_device_priority(ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW),
            Priority::Idle
        );
        assert_eq!(
            to_vpu_device_priority(ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH),
            Priority::Realtime
        );
        assert_eq!(
            to_vpu_device_priority(ZE_COMMAND_QUEUE_PRIORITY_NORMAL),
            Priority::Normal
        );
        // FORCE_UINT32 / garbage → NORMAL (cmdqueue.cpp:43-45)
        assert_eq!(to_vpu_device_priority(0x7fff_ffff), Priority::Normal);
        // uapi pins: DRM_IVPU_JOB_PRIORITY_*
        assert_eq!(
            Priority::Idle.as_u32(),
            crate::uapi::DRM_IVPU_JOB_PRIORITY_IDLE
        );
        assert_eq!(
            Priority::Normal.as_u32(),
            crate::uapi::DRM_IVPU_JOB_PRIORITY_NORMAL
        );
        assert_eq!(
            Priority::Realtime.as_u32(),
            crate::uapi::DRM_IVPU_JOB_PRIORITY_REALTIME
        );
    }
}
