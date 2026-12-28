//! level_zero_driver/source/event.{cpp,hpp} + api/ze_event.cpp (event
//! half) — L0::Event / CounterBasedEvent (1:1), incl. the metric-tracking
//! helpers (trackMetricData / setMetricTrackData) used by the metric
//! streamer surface (l0/metric.rs).

use std::ffi::c_void;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::l0::context::Context;
use crate::l0::handles::*;
use crate::l0::timer::get_absolute_timeout_nanoseconds;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::{BoType, VpuBufferObject};
use crate::vpu::command::event_command::{
    KmdEventDataType, STATE_DEVICE_RESET, STATE_DEVICE_SIGNAL, STATE_EVENT_INITIAL,
    STATE_HOST_RESET, STATE_HOST_SIGNAL,
};
use crate::vpu::command::job::VpuJob;
use crate::vpu::device_context::VpuDeviceContext;
use crate::vpu::hw_info::is_jsm_cmd_api_greater_than;
use crate::vpu::log::LOGM_EVENT;

/// The C++ Event destroy callback (event.hpp:38 std::function<void()>):
/// pool events reset their slot; counter events remove themselves from
/// the context object map (event.cpp:246-250).
#[derive(Clone, Copy)]
pub enum DestroyAction {
    /// eventpool.cpp:120-122 — events[index].reset()
    PoolEvent { pool: *mut c_void, index: u32 },
    /// event.cpp:247 — pContext->removeObject(this)
    ContextObject { context: *mut c_void },
}

/// event.hpp:61 Event : _ze_event_handle_t.
pub struct Event {
    p_dev_ctx: Arc<VpuDeviceContext>,
    associated_jobs: Mutex<Vec<Weak<Mutex<VpuJob>>>>,
    event_state: *mut KmdEventDataType,
    event_base: Arc<VpuBufferObject>,
    event_vpu_addr: u64,
    destroy_action: Mutex<Option<DestroyAction>>,
    /// Metric streamer tracking (event.hpp:78-79; set through a shared
    /// reference by MetricStreamer, so atomics).
    ms_expected_data_size: std::sync::atomic::AtomicUsize,
    ms_group_mask: std::sync::atomic::AtomicU64,
    /// CounterBasedEvent state (event.hpp:151-171); None = plain Event.
    counter: Option<CounterState>,
    self_handle: ze_event_handle_t,
}

pub struct CounterState {
    pub p_context: *mut Context,
    pub counter_value: std::sync::atomic::AtomicU64,
    pub creation_flags: ze_event_counter_based_flags_t,
}

impl Event {
    /// event.cpp:34-45 Event(ctx, ptr, eventBaseBo, vpuAddr, destroyCb).
    fn new(
        ctx: &Arc<VpuDeviceContext>,
        ptr: *mut KmdEventDataType,
        event_base_bo: Arc<VpuBufferObject>,
        vpu_addr: u64,
        destroy_action: Option<DestroyAction>,
    ) -> Event {
        let e = Event {
            p_dev_ctx: ctx.clone(),
            associated_jobs: Mutex::new(Vec::new()),
            event_state: ptr,
            event_base: event_base_bo,
            event_vpu_addr: vpu_addr,
            destroy_action: Mutex::new(destroy_action),
            ms_expected_data_size: std::sync::atomic::AtomicUsize::new(0),
            ms_group_mask: std::sync::atomic::AtomicU64::new(0),
            counter: None,
            self_handle: std::ptr::null_mut(),
        };
        e.set_event_state(STATE_EVENT_INITIAL);
        e
    }

    /// eventpool.cpp:119-123 pool-event construction with the
    /// slot-resetting destroy callback.
    pub fn new_pool_event(
        ctx: &Arc<VpuDeviceContext>,
        ptr: *mut KmdEventDataType,
        event_base_bo: Arc<VpuBufferObject>,
        vpu_addr: u64,
        pool: *mut crate::l0::eventpool::EventPool,
        index: u32,
    ) -> Event {
        Event::new(
            ctx,
            ptr,
            event_base_bo,
            vpu_addr,
            Some(DestroyAction::PoolEvent {
                pool: pool as *mut c_void,
                index,
            }),
        )
    }

    /// event.cpp:153-172 CounterBasedEvent ctor.
    fn new_counter_based(
        context: *mut Context,
        ptr: *mut KmdEventDataType,
        event_base_bo: Arc<VpuBufferObject>,
        vpu_addr: u64,
        creation_flags: ze_event_counter_based_flags_t,
    ) -> Event {
        let mut e = Event::new(
            unsafe { (*context).get_device_context() },
            ptr,
            event_base_bo,
            vpu_addr,
            Some(DestroyAction::ContextObject {
                context: context as *mut c_void,
            }),
        );
        e.counter = Some(CounterState {
            p_context: context,
            counter_value: std::sync::atomic::AtomicU64::new(0),
            creation_flags,
        });
        // event.cpp:161-171 — for npuArch > NPU40XX the counter event is
        // created in the STATE_DEVICE_RESET state, otherwise INITIAL.
        if e.p_dev_ctx.get_device_capabilities().npu_arch > crate::vpu::hw_info::NpuArch::Npu40xx {
            e.set_event_state(STATE_DEVICE_RESET);
        } else {
            e.set_event_state(STATE_EVENT_INITIAL);
        }
        e
    }

    pub fn set_handle(&mut self, handle: ze_event_handle_t) {
        self.self_handle = handle;
    }

    /// event.cpp:47-51 destroy — runs the destroy callback, which drops
    /// the object (the caller must not touch it afterwards).
    pub fn destroy(&self) -> ze_result_t {
        let action = *self.destroy_action.lock().unwrap();
        if let Some(action) = action {
            match action {
                DestroyAction::PoolEvent { pool, index } => {
                    // event.cpp:49 destroyCb() → eventpool events[index].reset()
                    unsafe { (*(pool as *mut crate::l0::eventpool::EventPool)).free_event(index) };
                }
                DestroyAction::ContextObject { context } => {
                    // event.cpp:247 pContext->removeObject(this)
                    unsafe { (*(context as *mut Context)).remove_object(self.self_handle) };
                }
            }
        }
        log_m!(LOGM_EVENT, "Event destroyed - {:p}", self.self_handle);
        ZE_RESULT_SUCCESS
    }

    /// event.cpp:53-56 hostSignal.
    pub fn host_signal(&self) -> ze_result_t {
        // event.cpp:53-56 (CounterBasedEvent override returns NOT_AVAILABLE)
        if self.counter.is_some() {
            return ZE_RESULT_ERROR_NOT_AVAILABLE;
        }
        self.set_event_state(STATE_HOST_SIGNAL);
        ZE_RESULT_SUCCESS
    }

    /// event.cpp:84-109 hostSynchronize.
    pub fn host_synchronize(&self, timeout: u64) -> ze_result_t {
        let absolute_timeout = get_absolute_timeout_nanoseconds(timeout);

        // event.cpp:87-91 — remove dangling weak pointers.
        self.associated_jobs
            .lock()
            .unwrap()
            .retain(|w| w.strong_count() > 0);

        log_m!(
            LOGM_EVENT,
            "Waiting for fence in VPUAddr: {:#x}",
            self.event_vpu_addr
        );

        for job_weak in self.associated_jobs.lock().unwrap().iter() {
            if let Some(job) = job_weak.upgrade() {
                for cmd_buffer in job.lock().unwrap().get_command_buffers() {
                    if cmd_buffer.get_fence_addr() == self.event_vpu_addr {
                        // event.cpp:99-103
                        if !cmd_buffer.wait_for_completion(absolute_timeout) {
                            log_e!("Associated command buffer is still in execution!");
                        }
                    }
                }
            }
        }

        self.query_status(absolute_timeout)
    }

    /// event.hpp:61-65 setMetricTrackData — returns Err for the
    /// CounterBasedEvent override (event.hpp:106-109 throws).
    pub fn set_metric_track_data(
        &self,
        group_mask: u64,
        data_size: usize,
    ) -> Result<(), ze_result_t> {
        if self.counter.is_some() {
            // CounterBasedEvent cannot track metric data.
            return Err(ZE_RESULT_ERROR_INVALID_ARGUMENT);
        }
        self.ms_group_mask
            .store(group_mask, std::sync::atomic::Ordering::SeqCst);
        self.ms_expected_data_size
            .store(data_size, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// event.cpp:58-84 trackMetricData — polls the metric streamer until
    /// the expected data size is available, then host-signals.
    fn track_metric_data(&self, timeout_ns: i64) {
        let time_out = Instant::now() + Duration::from_nanos(timeout_ns.max(0) as u64);

        let expected = self
            .ms_expected_data_size
            .load(std::sync::atomic::Ordering::SeqCst);
        let group_mask = self.ms_group_mask.load(std::sync::atomic::Ordering::SeqCst);
        if expected == 0 || group_mask == 0 {
            return;
        }

        loop {
            let mut data_size = 0usize;
            if unsafe { *self.event_state } >= STATE_HOST_SIGNAL {
                break;
            }
            if crate::l0::metric::MetricStreamer::get_data(
                self.p_dev_ctx.get_driver_api().as_ref(),
                group_mask,
                &mut data_size,
                std::ptr::null_mut(),
            ) == ZE_RESULT_SUCCESS
            {
                if data_size >= expected {
                    let _ = self.host_signal();
                    break;
                }
            } else {
                crate::log_w!("Metric data not available");
                break;
            }
            std::thread::sleep(Duration::from_nanos(
                crate::l0::metric::MIN_SAMPLING_RATE_NS as u64 / 2,
            ));
            if Instant::now() >= time_out {
                break;
            }
        }
    }

    /// event.cpp:111-135 queryStatus (default timeout 0 — the C++ default
    /// argument).
    pub fn query_status(&self, timeout: i64) -> ze_result_t {
        // event.cpp:112-113 metric tracking.
        if self
            .ms_expected_data_size
            .load(std::sync::atomic::Ordering::SeqCst)
            != 0
            && unsafe { *self.event_state } < STATE_DEVICE_SIGNAL
        {
            self.track_metric_data(timeout);
        }

        // event.cpp:260-271 CounterBasedEvent::queryStatus override.
        if let Some(counter) = &self.counter {
            let state = unsafe { *self.event_state };
            let counter_value = counter
                .counter_value
                .load(std::sync::atomic::Ordering::Acquire);
            let done = if self.p_dev_ctx.get_device_capabilities().npu_arch
                > crate::vpu::hw_info::NpuArch::Npu40xx
            {
                state > counter_value
            } else {
                state >= counter_value
            };
            return if done {
                ZE_RESULT_SUCCESS
            } else {
                ZE_RESULT_NOT_READY
            };
        }

        match unsafe { *self.event_state } {
            STATE_EVENT_INITIAL => {
                log_m!(
                    LOGM_EVENT,
                    "Sync point {:p} is still in initial state.",
                    self.event_state
                );
                ZE_RESULT_NOT_READY
            }
            STATE_HOST_RESET => {
                log_m!(
                    LOGM_EVENT,
                    "Sync point {:p} has been resetted by host.",
                    self.event_state
                );
                ZE_RESULT_NOT_READY
            }
            STATE_DEVICE_RESET => {
                log_m!(
                    LOGM_EVENT,
                    "Sync point {:p} has ben resetted by device.",
                    self.event_state
                );
                ZE_RESULT_NOT_READY
            }
            STATE_HOST_SIGNAL => {
                log_m!(
                    LOGM_EVENT,
                    "Sync point {:p} has been signaled by host.",
                    self.event_state
                );
                ZE_RESULT_SUCCESS
            }
            STATE_DEVICE_SIGNAL => {
                log_m!(
                    LOGM_EVENT,
                    "Sync point {:p} has been signaled by device.",
                    self.event_state
                );
                ZE_RESULT_SUCCESS
            }
            v => {
                log_e!("Unexpected sync value. ({:x})", v);
                ZE_RESULT_ERROR_UNINITIALIZED
            }
        }
    }

    /// event.cpp:137-140 reset (CounterBasedEvent override: NOT_AVAILABLE).
    pub fn reset(&self) -> ze_result_t {
        if self.counter.is_some() {
            return ZE_RESULT_ERROR_NOT_AVAILABLE;
        }
        self.set_event_state(STATE_HOST_RESET);
        ZE_RESULT_SUCCESS
    }

    /// event.cpp:142-145 setEventState.
    fn set_event_state(&self, state: KmdEventDataType) {
        unsafe { *self.event_state = state };
        log_m!(LOGM_EVENT, "Event state set to: {:#x}", state);
    }

    /// event.hpp:92 getSyncPointer.
    pub fn get_sync_pointer(&self) -> *mut KmdEventDataType {
        self.event_state
    }

    /// event.cpp:147-149 getAssociatedBo.
    pub fn get_associated_bo(&self) -> Arc<VpuBufferObject> {
        self.event_base.clone()
    }

    /// event.hpp:95 associateJob.
    pub fn associate_job(&self, job: &Arc<Mutex<VpuJob>>) {
        self.associated_jobs
            .lock()
            .unwrap()
            .push(Arc::downgrade(job));
    }

    pub fn is_counter_based_event(&self) -> bool {
        self.counter.is_some()
    }

    /// event.cpp:252-254 getDeviceAddress (counter events).
    pub fn get_device_address(&self) -> u64 {
        self.event_base.get_vpu_addr()
    }

    /// event.cpp:256-258 getCompletionValue (counter events).
    pub fn get_completion_value(&self) -> u64 {
        unsafe { *(self.event_base.get_base_pointer() as *const u64) }
    }

    /// event.hpp:167 — the counter the counter-event commands read at
    /// command-build time (passed by reference into
    /// VPUCounterEventSignal/WaitCommand::create).
    pub fn counter_value_ref(&self) -> &std::sync::atomic::AtomicU64 {
        &self.counter.as_ref().expect("counter event").counter_value
    }

    pub fn get_creation_flags(&self) -> ze_event_counter_based_flags_t {
        self.counter.as_ref().map(|c| c.creation_flags).unwrap_or(0)
    }

    /// event.cpp:174-179 CounterBasedEvent::isSupported — JSM CMD API
    /// version > 4.16.
    pub fn counter_based_supported(h_device: ze_device_handle_t) -> bool {
        let device = unsafe { &*(h_device as *mut crate::l0::device::Device) };
        let hw_info = device.get_vpu_device().unwrap().get_hw_info();
        is_jsm_cmd_api_greater_than(hw_info, 4, 16)
    }

    /// event.cpp:181-244 CounterBasedEvent::create.
    pub fn counter_based_create(
        h_context: ze_context_handle_t,
        desc: *const ze_event_counter_based_desc_t,
        h_device: ze_device_handle_t,
        ph_event: *mut ze_event_handle_t,
    ) -> ze_result_t {
        if h_context.is_null() {
            log_e!("Invalid hContext handler");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if desc.is_null() {
            log_e!("Invalid desc pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if h_device.is_null() {
            log_e!("Invalid hDevice handler");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if ph_event.is_null() {
            log_e!("Invalid phEvent pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        if !Self::counter_based_supported(h_device) {
            log_e!("Counter-based events are not supported on this JSM API version");
            return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
        }

        unsafe {
            let supported_flags = ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE
                | ZE_EVENT_COUNTER_BASED_FLAG_IMMEDIATE
                | ZE_EVENT_COUNTER_BASED_FLAG_NON_IMMEDIATE;
            if (*desc).flags & !supported_flags != 0 {
                crate::log_w!("Unsupported flags in event descriptor: {:x}", (*desc).flags);
                return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
            }

            let context = &*(h_context as *mut Context);
            let counter_event_bo = context
                .get_device_context()
                .create_untracked_buffer_object(8, BoType::CACHED_FW);
            let counter_event_bo = match counter_event_bo {
                Some(bo) => bo,
                None => {
                    log_e!("Failed to create buffer object for counter based event");
                    return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
                }
            };
            let counter_event_value = counter_event_bo.get_base_pointer() as *mut KmdEventDataType;
            let mut counter_event = Box::new(Event::new_counter_based(
                h_context as *mut Context,
                counter_event_value,
                counter_event_bo.clone(),
                counter_event_bo.get_vpu_addr(),
                (*desc).flags,
            ));
            let handle = to_handle(counter_event.as_ref());
            counter_event.set_handle(handle);
            *ph_event = handle;
            // context.hpp:118-121 appendObject (the ContextObject
            // destructor removes it from the map again).
            context.append_object(handle, destroy_counter_event);
            // The counter event is owned by the context map; leak the Box.
            Box::leak(counter_event);

            log_m!(LOGM_EVENT, "CounterBasedEvent created - {:p}", handle);
        }
        ZE_RESULT_SUCCESS
    }
}

/// Context-object destructor for CounterBasedEvent (event.cpp:246-250).
pub unsafe fn destroy_counter_event(ptr: *mut c_void) {
    drop(Box::from_raw(ptr as *mut Event));
}

// ---------------------------------------------------------------------------
// api/ze_event.cpp — the L0 entry points
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn ze_event_destroy(h_event: ze_event_handle_t) -> ze_result_t {
    if h_event.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Event>(h_event)
        .expect("bad event handle")
        .destroy()
}

pub unsafe extern "C" fn ze_event_host_signal(h_event: ze_event_handle_t) -> ze_result_t {
    if h_event.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Event>(h_event)
        .expect("bad event handle")
        .host_signal()
}

pub unsafe extern "C" fn ze_event_host_synchronize(
    h_event: ze_event_handle_t,
    timeout: u64,
) -> ze_result_t {
    if h_event.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Event>(h_event)
        .expect("bad event handle")
        .host_synchronize(timeout)
}

pub unsafe extern "C" fn ze_event_query_status(h_event: ze_event_handle_t) -> ze_result_t {
    if h_event.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Event>(h_event)
        .expect("bad event handle")
        .query_status(0)
}

pub unsafe extern "C" fn ze_event_host_reset(h_event: ze_event_handle_t) -> ze_result_t {
    if h_event.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Event>(h_event)
        .expect("bad event handle")
        .reset()
}

/// api/ze_event.cpp:173-180 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_event_query_kernel_timestamp(
    _h_event: ze_event_handle_t,
    _timestamp_type: *mut c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_event.cpp:182-194 zeEventCounterBasedCreate.
pub unsafe extern "C" fn ze_event_counter_based_create(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    desc: *const ze_event_counter_based_desc_t,
    ph_event: *mut ze_event_handle_t,
) -> ze_result_t {
    Event::counter_based_create(h_context, desc, h_device, ph_event)
}

/// api/ze_event.cpp:196-204 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_event_counter_based_get_ipc_handle(
    _h_event: ze_event_handle_t,
    _ph_ipc: *mut c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_event.cpp:206-215 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_event_counter_based_open_ipc_handle(
    _h_context: ze_context_handle_t,
    _h_ipc: *const c_void,
    _ph_event: *mut ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_event.cpp:217-224 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_event_counter_based_close_ipc_handle(
    _h_event: ze_event_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_event.cpp:226-255 zeEventCounterBasedGetDeviceAddress.
pub unsafe extern "C" fn ze_event_counter_based_get_device_address(
    h_event: ze_event_handle_t,
    completion_value: *mut u64,
    device_address: *mut u64,
) -> ze_result_t {
    if h_event.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if device_address.is_null() || completion_value.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    let event = from_handle::<Event>(h_event).expect("bad event handle");
    if !event.is_counter_based_event() {
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    *completion_value = event.get_completion_value();
    *device_address = event.get_device_address();
    ZE_RESULT_SUCCESS
}

/// api/ze_event.cpp:257-284 zeEventGetCounterBasedFlags.
pub unsafe extern "C" fn ze_event_get_counter_based_flags(
    h_event: ze_event_handle_t,
    flags: *mut ze_event_counter_based_flags_t,
) -> ze_result_t {
    if h_event.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if flags.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    let event = from_handle::<Event>(h_event).expect("bad event handle");
    *flags = if event.is_counter_based_event() {
        event.get_creation_flags()
    } else {
        0
    };
    ZE_RESULT_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l0::timer::monotonic_ns;
    use crate::vpu::command::event_command::JsmEventData;

    #[test]
    fn event_state_values() {
        // event_command.hpp:26-33
        assert_eq!(STATE_EVENT_INITIAL, 0);
        assert_eq!(STATE_DEVICE_RESET, 1);
        assert_eq!(STATE_HOST_RESET, 2);
        assert_eq!(STATE_DEVICE_SIGNAL, 4);
        assert_eq!(STATE_HOST_SIGNAL, 5);
        assert_eq!(std::mem::size_of::<JsmEventData>(), 64);
        let _ = monotonic_ns();
    }
}
