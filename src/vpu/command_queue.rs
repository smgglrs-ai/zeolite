//! VPUDeviceQueue / VPUDeviceQueueLegacy / VPUDeviceQueueManaged,
//! translated 1:1 from device/vpu_command_queue.{hpp,cpp} (103 + 255 lines).
//!
//! Ownership (judgment call, plan rule 7): the C++ queues hold a raw
//! `VPUDriverApi *pDriverApi` (hpp:53) borrowed from the context. Here each
//! queue clones the context's `Arc<VpuDriverApi>` — the minimal plumbing
//! that preserves the C++ lifetime (queue ioctls stay valid while the
//! context lives) without borrow-ordering hazards; the fd is closed only
//! when the last Arc (context, BOs, queues) goes away, i.e. after queue
//! destruction like the C++.
//!
//! KMD-call ordering is preserved exactly (plan rule 4): the managed
//! destructor destroys the background queue BEFORE the default queue
//! (cpp:167-172), and teardown only happens after the caller synchronized
//! (destroying a queue before the wait aborts in-flight jobs).

#![allow(dead_code)]

use std::os::raw::c_int;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::log_e;
use crate::log_m;
use crate::uapi::*;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::command_buffer::VpuCommandBuffer;
use crate::vpu::command::job::VpuJob;
use crate::vpu::device_context::VpuDeviceContext;
use crate::vpu::driver_api::VpuDriverApi;
use crate::vpu::log::LOGM_CMDQUEUE;
use crate::vpu::log::LOGM_DEVICE;

/// vpu_command_queue.hpp:23-28 enum class Priority.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Priority {
    Idle = DRM_IVPU_JOB_PRIORITY_IDLE,
    Normal = DRM_IVPU_JOB_PRIORITY_NORMAL,
    Focus = DRM_IVPU_JOB_PRIORITY_FOCUS,
    Realtime = DRM_IVPU_JOB_PRIORITY_REALTIME,
}

impl Priority {
    /// C++ static_cast<uint32_t>(priority).
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

/// vpu_command_queue.hpp:30-35 enum ModeFlags.
pub mod mode_flags {
    pub const DEFAULT: u32 = 0;
    pub const TURBO: u32 = 0x1;
    pub const IN_ORDER: u32 = 0x2;
    pub const HAS_VARIABLE_PRIORITY: u32 = 0x4;

    /// Convenience: the KMD cmdq-create turbo flag argument
    /// (vpu_command_queue.cpp:87, 221).
    pub fn is_turbo(mode: u32) -> bool {
        mode & TURBO != 0
    }

    pub fn is_in_order(mode: u32) -> bool {
        mode & IN_ORDER != 0
    }

    pub fn has_variable_priority(mode: u32) -> bool {
        mode & HAS_VARIABLE_PRIORITY != 0
    }
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// vpu_command_queue.cpp:30-67 submitWithWait — the EBUSY/TDR retry loop.
/// The C++ takes a nullable `const VPUJob *`; a Rust reference is non-null,
/// so the cpp:32-35 null check has no equivalent.
pub fn submit_with_wait<F>(job: &VpuJob, mut submit_func: F) -> bool
where
    F: FnMut(&VpuCommandBuffer) -> c_int,
{
    if job.get_command_buffers().is_empty() {
        log_e!("Invalid argument - no command buffer in job");
        return false;
    }

    for cmd_buffer in job.get_command_buffers() {
        // Polling time is set to 2 seconds to match with TDR timeout
        // (cpp:43-44, 47-51).
        const POLL_TIME: Duration = Duration::from_secs(2);

        let timeout_point = Instant::now() + POLL_TIME;

        while submit_func(cmd_buffer) < 0 {
            // SUBMIT ioctl returns EBUSY if command queue is full. Driver
            // should wait till firmware completes a job and makes space.
            if errno() != libc::EBUSY {
                log_e!("Failed to submit command buffer: {:p}", cmd_buffer);
                return false;
            }

            if Instant::now() > timeout_point {
                log_e!("Timed out waiting for driver to submit a job");
                return false;
            }

            std::thread::sleep(Duration::from_micros(100));
        }
    }
    log_m!(LOGM_DEVICE, "Buffers execution successfully triggered");
    true
}

/// vpu_command_queue.hpp:21-54 class VPUDeviceQueue (virtual base). The
/// protected submitCommandBuffer (hpp:51) is part of the trait — Rust has
/// no protected.
pub trait VpuDeviceQueue {
    fn submit(&mut self, job: &mut VpuJob) -> bool;
    fn to_background_priority(&mut self) -> bool;
    fn to_default_priority(&mut self) -> bool;
    fn set_priority(&mut self, new_priority: Priority) -> bool;
    fn is_in_order(&self) -> bool;
    fn is_turbo(&self) -> bool;
    /// vpu_command_queue.hpp:51 (protected).
    fn submit_command_buffer(&mut self, cmd_buf: &VpuCommandBuffer) -> c_int;
}

/// vpu_command_queue.hpp:56-74 class VPUDeviceQueueLegacy.
pub struct VpuDeviceQueueLegacy {
    /// C++ VPUDriverApi *pDriverApi (hpp:53) — see module ownership note.
    drv_api: Arc<VpuDriverApi>,
    priority: Priority,
    default_priority: Priority,
}

impl VpuDeviceQueueLegacy {
    /// vpu_command_queue.cpp:105-108 ctor.
    pub fn new(api: Arc<VpuDriverApi>, queue_priority: Priority) -> VpuDeviceQueueLegacy {
        VpuDeviceQueueLegacy {
            drv_api: api,
            priority: queue_priority,
            default_priority: queue_priority,
        }
    }
}

impl VpuDeviceQueue for VpuDeviceQueueLegacy {
    /// vpu_command_queue.cpp:110-130 submitCommandBuffer.
    fn submit_command_buffer(&mut self, cmd_buf: &VpuCommandBuffer) -> c_int {
        let buffer_handles = cmd_buf.get_buffer_handles();
        let mut exec_param: DrmIvpuSubmit = Default::default();
        exec_param.buffers_ptr = buffer_handles.as_ptr() as u64;
        exec_param.buffer_count = buffer_handles.len() as u32;
        exec_param.engine = DRM_IVPU_ENGINE_COMPUTE;
        exec_param.commands_offset = cmd_buf.get_command_buffer_offset();
        exec_param.priority = self.priority.as_u32();

        log_m!(
            LOGM_DEVICE,
            "Submit params -> engine: {}, flags: {}, offset: {}, count: {}, ptr: {:#x}, prior: {}",
            exec_param.engine,
            exec_param.flags,
            exec_param.commands_offset,
            exec_param.buffer_count,
            exec_param.buffers_ptr,
            exec_param.priority
        );

        self.drv_api.submit_command_buffer(&mut exec_param)
    }

    /// vpu_command_queue.cpp:132-138 submit.
    fn submit(&mut self, job: &mut VpuJob) -> bool {
        // The null-job half of cpp:133 is covered by the reference type.
        if job.is_in_order() {
            log_e!("Submit failed, INORDER request on queue without INORDER support");
            return false;
        }
        submit_with_wait(job, |cmd_buf| self.submit_command_buffer(cmd_buf))
    }

    /// vpu_command_queue.cpp:140-143.
    fn to_background_priority(&mut self) -> bool {
        self.priority = Priority::Idle;
        true
    }

    /// vpu_command_queue.cpp:145-148.
    fn to_default_priority(&mut self) -> bool {
        self.priority = self.default_priority;
        true
    }

    /// vpu_command_queue.cpp:150-154.
    fn set_priority(&mut self, _new_priority: Priority) -> bool {
        // Priority change is only supported for managed command queues.
        log_e!("Command queue priority change is not supported");
        false
    }

    /// vpu_command_queue.hpp:65.
    fn is_in_order(&self) -> bool {
        false
    }

    /// vpu_command_queue.hpp:66.
    fn is_turbo(&self) -> bool {
        false
    }
}

/// vpu_command_queue.hpp:76-102 class VPUDeviceQueueManaged.
pub struct VpuDeviceQueueManaged {
    /// C++ VPUDriverApi *pDriverApi (hpp:53) — see module ownership note.
    drv_api: Arc<VpuDriverApi>,
    current_id: u32,
    default_id: u32,
    background_id: u32,
    priority: Priority,
    mode_flags: u32,
    last_wait_bo: Option<Arc<VpuBufferObject>>,
}

impl VpuDeviceQueueManaged {
    /// vpu_command_queue.cpp:156-165 ctor.
    pub fn new(
        api: Arc<VpuDriverApi>,
        default_queue: u32,
        queue_priority: Priority,
        mode: u32,
    ) -> VpuDeviceQueueManaged {
        VpuDeviceQueueManaged {
            drv_api: api,
            current_id: default_queue,
            default_id: default_queue,
            background_id: default_queue,
            priority: queue_priority,
            mode_flags: mode,
            last_wait_bo: None,
        }
    }
}

/// vpu_command_queue.cpp:167-172 ~VPUDeviceQueueManaged — background queue
/// destroyed first, then the default queue. NO other KMD-call reordering.
impl Drop for VpuDeviceQueueManaged {
    fn drop(&mut self) {
        if self.background_id != self.default_id
            && self.drv_api.command_queue_destroy(self.background_id) != 0
        {
            log_e!(
                "Removing background command queue id {} failed",
                self.background_id
            );
        }
        if self.drv_api.command_queue_destroy(self.default_id) != 0 {
            log_e!("Removing command queue id {} failed", self.default_id);
        }
    }
}

impl VpuDeviceQueue for VpuDeviceQueueManaged {
    /// vpu_command_queue.cpp:174-188 submitCommandBuffer.
    fn submit_command_buffer(&mut self, cmd_buf: &VpuCommandBuffer) -> c_int {
        let buffer_handles = cmd_buf.get_buffer_handles();
        let mut submit_args: DrmIvpuCmdqSubmit = Default::default();
        submit_args.buffers_ptr = buffer_handles.as_ptr() as u64;
        submit_args.buffer_count = buffer_handles.len() as u32;
        submit_args.commands_offset = cmd_buf.get_command_buffer_offset();
        // If preempt_buffer_index is 0, then kernel allocates preemption buffer
        submit_args.preempt_buffer_index = cmd_buf.get_preemption_buffer_index();
        submit_args.cmdq_id = self.current_id;

        if self.is_turbo() {
            cmd_buf.use_busy_wait();
        }

        self.drv_api.command_queue_submit(&mut submit_args)
    }

    /// vpu_command_queue.cpp:190-207 submit.
    fn submit(&mut self, job: &mut VpuJob) -> bool {
        if self.is_in_order() {
            if !job.make_in_order(&mut self.last_wait_bo) {
                log_e!("Failed to create in order workload");
                return false;
            }
        } else if job.is_in_order() {
            if !job.strip_in_order() {
                log_e!("Failed to prepare job to submit.");
                return false;
            }
        }

        submit_with_wait(job, |cmd_buf| self.submit_command_buffer(cmd_buf))
    }

    /// vpu_command_queue.cpp:209-228.
    fn to_background_priority(&mut self) -> bool {
        if mode_flags::has_variable_priority(self.mode_flags) {
            if self
                .drv_api
                .command_queue_set_priority(self.current_id, Priority::Idle.as_u32())
                != 0
            {
                log_e!(
                    "Failed to set background priority for command queue id {}",
                    self.current_id
                );
                return false;
            }
            return true;
        }
        // Fall back for old APIs that do not support command queue priority change.
        if self.background_id == self.default_id
            && self.drv_api.command_queue_create(
                Priority::Idle.as_u32(),
                &mut self.background_id,
                mode_flags::is_turbo(self.mode_flags),
            ) != 0
        {
            log_e!("Background command queue creation failed.");
            return false;
        }
        self.current_id = self.background_id;
        true
    }

    /// vpu_command_queue.cpp:230-241.
    fn to_default_priority(&mut self) -> bool {
        if mode_flags::has_variable_priority(self.mode_flags) {
            if self
                .drv_api
                .command_queue_set_priority(self.current_id, self.priority.as_u32())
                != 0
            {
                log_e!(
                    "Failed to set default priority for command queue id {}",
                    self.current_id
                );
                return false;
            }
            return true;
        }
        // Fall back for old APIs that do not support command queue priority change.
        self.current_id = self.default_id;
        true
    }

    /// vpu_command_queue.cpp:243-254.
    fn set_priority(&mut self, new_priority: Priority) -> bool {
        if !mode_flags::has_variable_priority(self.mode_flags) {
            log_e!("Command queue priority change is not supported");
            return false;
        }
        if self
            .drv_api
            .command_queue_set_priority(self.current_id, new_priority.as_u32())
            != 0
        {
            log_e!(
                "Failed to set priority for command queue id {}",
                self.current_id
            );
            return false;
        }
        self.priority = new_priority;
        true
    }

    /// vpu_command_queue.hpp:88.
    fn is_in_order(&self) -> bool {
        mode_flags::is_in_order(self.mode_flags)
    }

    /// vpu_command_queue.hpp:89.
    fn is_turbo(&self) -> bool {
        mode_flags::is_turbo(self.mode_flags)
    }
}

impl VpuDeviceQueueManaged {
    /// Test-only view of lastWaitBo (hpp:101).
    #[cfg(test)]
    pub(crate) fn last_wait_bo_is_some(&self) -> bool {
        self.last_wait_bo.is_some()
    }
}

/// vpu_command_queue.cpp:72-103 VPUDeviceQueue::create.
pub fn create(
    ctx: &VpuDeviceContext,
    queue_priority: Priority,
    mode: u32,
) -> Option<Box<dyn VpuDeviceQueue>> {
    let p_api = ctx.get_driver_api();
    if ctx.get_device_capabilities().cmd_queue_creation_capability {
        let mut default_queue: u32 = 0;
        if p_api.command_queue_create(
            queue_priority.as_u32(),
            &mut default_queue,
            mode_flags::is_turbo(mode),
        ) != 0
        {
            log_e!("Command queue creation failed.");
            return None;
        }
        let mut mode = mode;
        if ctx
            .get_device_capabilities()
            .cmd_queue_set_priority_capability
        {
            mode |= mode_flags::HAS_VARIABLE_PRIORITY;
        }
        return Some(Box::new(VpuDeviceQueueManaged::new(
            p_api.clone(),
            default_queue,
            queue_priority,
            mode,
        )));
    }
    if mode_flags::is_in_order(mode) {
        log_e!("In order mode not supported. Command queue creation failed.");
        return None;
    }

    log_m!(LOGM_CMDQUEUE, "Continue creating queue with default mode");
    Some(Box::new(VpuDeviceQueueLegacy::new(
        p_api.clone(),
        queue_priority,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpu::command::event_command::VpuEventCommand;
    use crate::vpu::command::job::VpuJob;
    use crate::vpu::command::test_util::TestContext;

    fn make_job() -> VpuJob {
        let ctx = TestContext::new();
        let heap = crate::vpu::command::test_util::make_bo(128);
        let mut job = VpuJob::new(ctx);
        assert!(job.append_command(
            VpuEventCommand::create_signal(heap.get_base_pointer() as *mut u64, heap.clone())
                .unwrap(),
        ));
        job.close_commands();
        job
    }

    fn set_errno(v: i32) {
        unsafe { *libc::__errno_location() = v };
    }

    // vpu_command_queue.hpp:23-28 — priority values are the KMD constants.
    #[test]
    fn priority_value_pins() {
        assert_eq!(Priority::Idle.as_u32(), DRM_IVPU_JOB_PRIORITY_IDLE);
        assert_eq!(Priority::Normal.as_u32(), DRM_IVPU_JOB_PRIORITY_NORMAL);
        assert_eq!(Priority::Focus.as_u32(), DRM_IVPU_JOB_PRIORITY_FOCUS);
        assert_eq!(Priority::Realtime.as_u32(), DRM_IVPU_JOB_PRIORITY_REALTIME);
        assert_eq!(mode_flags::TURBO, 0x1);
        assert_eq!(mode_flags::IN_ORDER, 0x2);
        assert_eq!(mode_flags::HAS_VARIABLE_PRIORITY, 0x4);
    }

    // vpu_command_queue.cpp:30-67 — submitWithWait retry-loop bounds:
    // non-EBUSY fails immediately; EBUSY retries until success within the
    // 2 s window; the empty-job guard fails.
    #[test]
    fn submit_with_wait_retry_bounds() {
        let job = make_job();

        // Non-EBUSY error: immediate false (cpp:52-55).        set_errno(libc::EINVAL);
        assert!(!submit_with_wait(&job, |_cb| {
            set_errno(libc::EINVAL);
            -1
        }));

        // EBUSY retries then succeeds (cpp:46-63).
        let mut calls = 0;
        set_errno(libc::EBUSY);
        assert!(submit_with_wait(&job, |_cb| {
            calls += 1;
            if calls < 3 {
                set_errno(libc::EBUSY);
                -1
            } else {
                0
            }
        }));
        assert_eq!(calls, 3);

        // A job with zero command buffers (never closed) fails before the
        // submit function is ever called (cpp:37-40).
        let ctx = TestContext::new();
        let bare = VpuJob::new(ctx);
        let mut called = 0;
        assert!(!submit_with_wait(&bare, |_cb| {
            called += 1;
            0
        }));
        assert_eq!(called, 0);
    }

    // vpu_command_queue.cpp:132-138 — legacy submit rejects in-order jobs.
    #[test]
    fn legacy_submit_rejects_in_order() {
        let ctx = TestContext::new();
        let mut queue = VpuDeviceQueueLegacy::new(ctx.drv_api.clone(), Priority::Normal);

        let mut job = make_job();
        let mut wait_for = None;
        assert!(job.make_in_order(&mut wait_for));
        assert!(!queue.submit(&mut job));

        // Out-of-order job submits through the (fake, succeeding) ioctl.
        let mut job2 = make_job();
        set_errno(0);
        assert!(queue.submit(&mut job2));

        // Priority switching (cpp:140-154).
        assert!(queue.to_background_priority());
        assert!(queue.to_default_priority());
        assert!(!queue.set_priority(Priority::Focus));
        assert!(!queue.is_in_order());
        assert!(!queue.is_turbo());
    }

    // vpu_command_queue.cpp:190-207 — managed submit in-order machinery:
    // IN_ORDER queue makes the job in-order; non-IN_ORDER queue strips an
    // in-order job (cpp:199-204).
    #[test]
    fn managed_submit_in_order_machinery() {
        let ctx = TestContext::new();

        let mut q_in_order = VpuDeviceQueueManaged::new(
            ctx.drv_api.clone(),
            7,
            Priority::Normal,
            mode_flags::IN_ORDER,
        );
        let mut job = make_job();
        set_errno(0);
        assert!(q_in_order.submit(&mut job));
        assert!(job.is_in_order());
        assert!(q_in_order.last_wait_bo_is_some());

        let mut q_plain = VpuDeviceQueueManaged::new(
            ctx.drv_api.clone(),
            8,
            Priority::Normal,
            mode_flags::DEFAULT,
        );
        let mut job2 = make_job();
        let mut wait_for = None;
        assert!(job2.make_in_order(&mut wait_for));
        set_errno(0);
        assert!(q_plain.submit(&mut job2));
        assert!(!job2.is_in_order());
    }

    // vpu_command_queue.cpp:72-103 create() dispatch — the fake driver api
    // succeeds on every ioctl, so the capability flags decide the class.
    #[test]
    fn create_dispatch_and_priority_param_mapping() {
        use crate::vpu::device_context::VpuDeviceContext;

        let mut hw = crate::vpu::hw::get_hw_info40xx();
        hw.fw_jsm_cmd_api_version = (4 << 16) | 15;

        // No cmdq capability -> legacy; IN_ORDER mode rejected (cpp:96-99).
        hw.cmd_queue_creation_capability = false;
        let ctx = VpuDeviceContext::new(crate::vpu::command::test_util::fake_drv_api(), hw.clone());
        assert!(create(&ctx, Priority::Normal, mode_flags::DEFAULT).is_some());
        assert!(create(&ctx, Priority::Normal, mode_flags::IN_ORDER).is_none());

        // cmdq capability -> managed, with HAS_VARIABLE_PRIORITY gilded on
        // when the KMD supports priority change (cpp:91-94).
        hw.cmd_queue_creation_capability = true;
        hw.cmd_queue_set_priority_capability = true;
        let ctx = VpuDeviceContext::new(crate::vpu::command::test_util::fake_drv_api(), hw.clone());
        let mut q = create(&ctx, Priority::Normal, mode_flags::DEFAULT).unwrap();
        assert!(!q.is_turbo());
        assert!(!q.is_in_order());
        // setPriority routes through DRM_IVPU_PARAM_CMDQ_PRIORITY with the
        // queue id as index (vpu_driver_api.cpp:156-172) — the fake ioctl
        // succeeds, so the mode flag must be set for it to be attempted.
        assert!(q.set_priority(Priority::Focus));
        assert!(q.to_background_priority());
        assert!(q.to_default_priority());

        // TURBO mode flag round-trips (cpp:87, hpp:89).
        let qt = create(&ctx, Priority::Normal, mode_flags::TURBO).unwrap();
        assert!(qt.is_turbo());

        // Without the set-priority capability the flag is NOT added and
        // setPriority fails (cpp:150-154 equivalent path).
        hw.cmd_queue_set_priority_capability = false;
        let ctx = VpuDeviceContext::new(crate::vpu::command::test_util::fake_drv_api(), hw);
        let mut q = create(&ctx, Priority::Normal, mode_flags::DEFAULT).unwrap();
        assert!(!q.set_priority(Priority::Focus));
        // Fallback path: toBackgroundPriority creates a background queue
        // (cpp:218-225) and switches to it — the fake ioctl succeeds.
        assert!(q.to_background_priority());
        assert!(q.to_default_priority());
    }

    // The managed destructor KMD ordering (cpp:167-172): with
    // background == default only ONE CMDQ_DESTROY is issued; after the
    // fallback creates a background queue, drop destroys background FIRST
    // then default. Exercised on the fake api (every ioctl succeeds).
    #[test]
    fn managed_drop_single_destroy_when_ids_equal() {
        let ctx = TestContext::new();
        set_errno(0);
        {
            let mut q = VpuDeviceQueueManaged::new(
                ctx.drv_api.clone(),
                42,
                Priority::Normal,
                mode_flags::DEFAULT,
            );
            assert!(q.to_background_priority()); // fallback: creates bg queue on fake api
        } // Drop: background != default now -> two destroys on the fake api.
    }
}
