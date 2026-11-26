//! level_zero_driver/source/fence.{cpp,hpp} + api/ze_fence.cpp — L0::Fence.

use std::sync::{Arc, Mutex};

use crate::l0::cmdqueue::CommandQueue;
use crate::l0::handles::*;
use crate::l0::timer::get_absolute_time_point_ns;
use crate::l0::types::*;
use crate::log_m;
use crate::vpu::command::job::VpuJob;
use crate::vpu::log::LOGM_FENCE;

/// fence.hpp:32 Fence : _ze_fence_handle_t. Owned by the creating
/// CommandQueue's fence map (cmdqueue.hpp:100).
pub struct Fence {
    p_cmd_queue: *mut CommandQueue,
    signaled: bool,
    tracked_jobs: Vec<Arc<Mutex<VpuJob>>>,
}

impl Fence {
    /// fence.cpp:19-23 Fence(CommandQueue*, desc).
    pub fn new(p_cmd_queue: *mut CommandQueue, desc: &ze_fence_desc_t) -> Fence {
        let signaled = desc.flags & ZE_FENCE_FLAG_SIGNALED != 0;
        Fence {
            p_cmd_queue,
            signaled,
            tracked_jobs: Vec::new(),
        }
    }

    /// fence.cpp:25-29 destroy — the queue erases (and drops) the fence.
    pub fn destroy(&self) -> ze_result_t {
        log_m!(LOGM_FENCE, "Fence destroy - {:p}", self.p_cmd_queue);
        unsafe { (*self.p_cmd_queue).destroy_fence(self as *const Fence as *mut Fence) };
        ZE_RESULT_SUCCESS
    }

    /// fence.cpp:31-41 synchronize.
    pub fn synchronize(&mut self, timeout: u64) -> ze_result_t {
        log_m!(LOGM_FENCE, "Fence synchronize - {:p}", self.p_cmd_queue);
        if self.signaled {
            return ZE_RESULT_SUCCESS;
        }
        if self.tracked_jobs.is_empty() {
            return ZE_RESULT_NOT_READY;
        }
        let abs_tp = get_absolute_time_point_ns(timeout);
        self.wait_for_jobs(abs_tp)
    }

    /// fence.cpp:43-47 reset.
    pub fn reset(&mut self) -> ze_result_t {
        log_m!(LOGM_FENCE, "Fence reset - {:p}", self.p_cmd_queue);
        self.signaled = false;
        ZE_RESULT_SUCCESS
    }

    /// fence.cpp:49-53 setTrackedJobs.
    pub fn set_tracked_jobs(&mut self, jobs: Vec<Arc<Mutex<VpuJob>>>) {
        if jobs.is_empty() {
            self.signaled = true;
        }
        self.tracked_jobs = jobs;
    }

    /// fence.cpp:55-67 waitForJobs.
    fn wait_for_jobs(&mut self, abs_time_point: i64) -> ze_result_t {
        if self.tracked_jobs.is_empty() {
            return ZE_RESULT_SUCCESS;
        }
        let result =
            unsafe { (*self.p_cmd_queue).wait_for_jobs(abs_time_point, &self.tracked_jobs) };
        if result == ZE_RESULT_NOT_READY {
            return result;
        }
        self.tracked_jobs.clear();
        self.signaled = true;
        result
    }

    /// Called by CommandQueue::synchronize while it holds the queue state
    /// lock (the C++ calls waitForJobs under the shared fenceMutex).
    pub fn wait_for_jobs_external(&mut self, abs_time_point: i64) -> ze_result_t {
        self.wait_for_jobs(abs_time_point)
    }
}

// ---------------------------------------------------------------------------
// api/ze_fence.cpp — the L0 entry points
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn ze_fence_create(
    h_command_queue: ze_command_queue_handle_t,
    desc: *const ze_fence_desc_t,
    ph_fence: *mut ze_fence_handle_t,
) -> ze_result_t {
    if h_command_queue.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<CommandQueue>(h_command_queue)
        .expect("bad command queue handle")
        .create_fence(desc, ph_fence)
}

pub unsafe extern "C" fn ze_fence_destroy(h_fence: ze_fence_handle_t) -> ze_result_t {
    if h_fence.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Fence>(h_fence)
        .expect("bad fence handle")
        .destroy()
}

pub unsafe extern "C" fn ze_fence_host_synchronize(
    h_fence: ze_fence_handle_t,
    timeout: u64,
) -> ze_result_t {
    if h_fence.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle_mut::<Fence>(h_fence)
        .expect("bad fence handle")
        .synchronize(timeout)
}

pub unsafe extern "C" fn ze_fence_query_status(h_fence: ze_fence_handle_t) -> ze_result_t {
    if h_fence.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle_mut::<Fence>(h_fence)
        .expect("bad fence handle")
        .synchronize(0)
}

pub unsafe extern "C" fn ze_fence_reset(h_fence: ze_fence_handle_t) -> ze_result_t {
    if h_fence.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle_mut::<Fence>(h_fence)
        .expect("bad fence handle")
        .reset()
}
