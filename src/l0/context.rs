//! level_zero_driver/source/context.{cpp,hpp} — L0::Context (1:1).
//! Also carries the ResourceCleaner idle-pruning thread (context.cpp:270-312).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::l0::timer::monotonic_ns;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::device_context::VpuDeviceContext;
use crate::vpu::hw_info::NpuArch;

/// context.hpp:39-60 ResourceCleaner::Action
#[derive(Clone, Copy, PartialEq, Eq)]
enum CleanerAction {
    Nop,
    PruneAfterTimeout,
    Break,
}

/// context.hpp:39-60 + context.cpp:270-312 ResourceCleaner.
/// Ownership (plan rule 7): the C++ thread captures `this` and shares the
/// mutex/condvar members; here the shared state is an Arc the worker and
/// the owner both hold — identical synchronization behavior, and the raw
/// Context pointer stays valid until ~ResourceCleaner joins the thread
/// inside ~Context, exactly the C++ lifetime.
pub struct ResourceCleaner {
    state: Arc<(Mutex<CleanerAction>, Condvar)>,
    idle_timeout: Arc<Mutex<Duration>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// The worker's raw Context pointer (`this` in the C++ closure capture,
/// context.cpp:273) — Send by construction: the pointer is only
/// dereferenced while the Context is alive, and Drop joins the thread
/// inside ~Context before the memory goes away.
struct SendPtr(*mut Context);
unsafe impl Send for SendPtr {}

impl ResourceCleaner {
    /// context.cpp:270-290 constructor.
    pub fn new(ctx: *mut Context, timeout: Duration) -> ResourceCleaner {
        let ctx = SendPtr(ctx);
        let state = Arc::new((Mutex::new(CleanerAction::Nop), Condvar::new()));
        let idle_timeout = Arc::new(Mutex::new(timeout));
        let st = state.clone();
        let idl = idle_timeout.clone();
        let thread = std::thread::spawn(move || {
            // Capture the whole SendPtr (edition-2021 disjoint capture
            // would otherwise grab the raw `ctx.0` field, which is !Send).
            let ctx = ctx;
            let no_timeout = Duration::MAX;
            let mut timeout = no_timeout;
            let (lock, cv) = &*st;
            let mut guard = lock.lock().unwrap();
            loop {
                if *guard == CleanerAction::Break {
                    break;
                }
                if timeout == no_timeout {
                    guard = cv.wait(guard).unwrap();
                } else {
                    let (g, hit) = cv.wait_timeout(guard, timeout).unwrap();
                    guard = g;
                    if hit.timed_out() {
                        // context.cpp:282 ctx->releaseMemory()
                        if !ctx.0.is_null() {
                            unsafe { (*ctx.0).release_memory() };
                        }
                        timeout = no_timeout;
                        continue;
                    }
                }
                if *guard == CleanerAction::PruneAfterTimeout {
                    // context.cpp:286
                    timeout = Duration::from_nanos(monotonic_ns() as u64) + *idl.lock().unwrap();
                }
            }
        });
        ResourceCleaner {
            state,
            idle_timeout,
            thread: Some(thread),
        }
    }

    /// context.cpp:301-307 setIdle.
    pub fn set_idle(&self) {
        *self.state.0.lock().unwrap() = CleanerAction::PruneAfterTimeout;
        self.state.1.notify_one();
    }

    /// context.cpp:309-312 setIdleTimeout.
    pub fn set_idle_timeout(&self, timeout: Duration) {
        *self.idle_timeout.lock().unwrap() = timeout;
        self.state.1.notify_one();
    }
}

impl Drop for ResourceCleaner {
    /// context.cpp:292-299 ~ResourceCleaner.
    fn drop(&mut self) {
        *self.state.0.lock().unwrap() = CleanerAction::Break;
        self.state.1.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// context.hpp:33 struct _ze_context_handle_t; Context : _ze_context_handle_t.
/// The handle IS the object pointer (handles.rs).
pub struct Context {
    driver_handle: *mut c_void, // *mut DriverHandle
    ctx: Arc<VpuDeviceContext>,
    objects: Mutex<HashMap<usize, ContextObjectEntry>>,
    cleaner_mutex: Mutex<()>,
    resource_cleaner: Mutex<Option<ResourceCleaner>>,
    idle_timeout: Mutex<Duration>,
}

/// The context object map entry: C++ unique_ptr<IContextObject> whose
/// virtual destructor is the object's real destructor. The map is keyed by
/// the object pointer (context.hpp:139 unordered_map<void*, ...>).
pub struct ContextObjectEntry {
    pub ptr: *mut c_void,
    pub drop_fn: unsafe fn(*mut c_void),
}

impl ContextObjectEntry {
    pub unsafe fn drop_object(&self) {
        unsafe { (self.drop_fn)(self.ptr) }
    }
}

impl Context {
    /// context.cpp:33-39 Context(DriverHandle*, unique_ptr<VPUDeviceContext>).
    /// The object must be Box'ed immediately (DriverHandle::createContext);
    /// the cleaner thread's raw Context pointer requires a stable address,
    /// which the Box provides (the C++ `new Context` gives the same).
    pub fn new_boxed(driver_handle: *mut c_void, ctx: Arc<VpuDeviceContext>) -> Box<Context> {
        let mut c = Box::new(Context {
            driver_handle,
            ctx,
            objects: Mutex::new(HashMap::new()),
            cleaner_mutex: Mutex::new(()),
            resource_cleaner: Mutex::new(None),
            idle_timeout: Mutex::new(Duration::from_secs(30)),
        });
        if c.ctx.get_device_capabilities().npu_arch >= NpuArch::Npu40xx {
            let timeout = *c.idle_timeout.lock().unwrap();
            *c.resource_cleaner.lock().unwrap() =
                Some(ResourceCleaner::new(&mut *c as *mut Context, timeout));
        }
        c
    }

    /// context.hpp:116 getDeviceContext.
    pub fn get_device_context(&self) -> &Arc<VpuDeviceContext> {
        &self.ctx
    }

    /// context.hpp:47-49 getDriverHandle.
    pub fn get_driver_handle(&self) -> *mut c_void {
        self.driver_handle
    }

    /// context.cpp:41-45 destroy — `delete this`; the api layer drops the
    /// Box (whose Drop releases every remaining context object, the C++
    /// unordered_map<unique_ptr<IContextObject>> teardown).
    pub fn destroy(&mut self) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }

    /// context.cpp:51-65 getStatus.
    pub fn get_status(&self) -> ze_result_t {
        let driver_handle =
            unsafe { &*(self.driver_handle as *mut crate::l0::driver::DriverHandle) };
        let device = match driver_handle.get_primary_device() {
            Some(d) => d,
            None => {
                log_e!("Driver handle failed to retrieve primary device");
                return ZE_RESULT_ERROR_DEVICE_LOST;
            }
        };
        match device.get_vpu_device() {
            Some(v) if v.is_connected() => ZE_RESULT_SUCCESS,
            _ => {
                log_e!("VPU device failed to be retrieved");
                ZE_RESULT_ERROR_DEVICE_LOST
            }
        }
    }

    /// context.cpp:216-233 setProperties (ZE_extension_context_npu).
    pub fn set_properties(&self, props: &ze_context_properties_npu_ext_t) -> ze_result_t {
        let enable_idle_optimizations =
            (props.options & ZE_NPU_CONTEXT_OPTION_IDLE_OPTIMIZATIONS) != 0;
        if enable_idle_optimizations {
            // context.cpp:220-221
            if self.ctx.get_device_capabilities().npu_arch < NpuArch::Npu40xx {
                return ZE_RESULT_SUCCESS;
            }
            let _lock = self.cleaner_mutex.lock().unwrap();
            if self.resource_cleaner.lock().unwrap().is_none() {
                let timeout = *self.idle_timeout.lock().unwrap();
                *self.resource_cleaner.lock().unwrap() = Some(ResourceCleaner::new(
                    self as *const Context as *mut Context,
                    timeout,
                ));
            }
        } else {
            let _lock = self.cleaner_mutex.lock().unwrap();
            *self.resource_cleaner.lock().unwrap() = None;
        }
        ZE_RESULT_SUCCESS
    }

    /// context.cpp:235-239 releaseMemory.
    pub fn release_memory(&self) -> ze_result_t {
        self.ctx.preemption_cache_prune();
        self.ctx.scratch_cache_prune(usize::MAX);
        ZE_RESULT_SUCCESS
    }

    /// context.cpp:241-246 makeMemoryResident.
    pub fn make_memory_resident(&self, ptr: *mut c_void, size: usize) -> ze_result_t {
        if size == 0 || !self.ctx.make_buffer_resident(ptr, size) {
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        ZE_RESULT_SUCCESS
    }

    /// context.cpp:248-253 evictMemory.
    pub fn evict_memory(&self, ptr: *mut c_void, size: usize) -> ze_result_t {
        if size == 0 || !self.ctx.evict_buffer(ptr, size) {
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        ZE_RESULT_SUCCESS
    }

    /// context.cpp:255-259 setIdle.
    pub fn set_idle(&self) {
        let _lock = self.cleaner_mutex.lock().unwrap();
        if let Some(cleaner) = self.resource_cleaner.lock().unwrap().as_ref() {
            cleaner.set_idle();
        }
    }

    /// context.cpp:262-268 setIdlePruningTimeout.
    pub fn set_idle_pruning_timeout(&self, timeout_ms: u64) {
        *self.idle_timeout.lock().unwrap() = Duration::from_millis(timeout_ms);
        let _lock = self.cleaner_mutex.lock().unwrap();
        if let Some(cleaner) = self.resource_cleaner.lock().unwrap().as_ref() {
            cleaner.set_idle_timeout(Duration::from_millis(timeout_ms));
        }
    }

    /// context.hpp:118-121 appendObject — owns the object until removed.
    pub fn append_object(&self, ptr: *mut c_void, drop_fn: unsafe fn(*mut c_void)) {
        let mut objects = self.objects.lock().unwrap();
        objects.insert(ptr as usize, ContextObjectEntry { ptr, drop_fn });
    }

    /// context.hpp:123-127 removeObject — runs the object's destructor.
    pub fn remove_object(&self, ptr: *mut c_void) {
        self.ctx.remove_expired_internal_buffers();
        let mut objects = self.objects.lock().unwrap();
        if let Some(entry) = objects.remove(&(ptr as usize)) {
            unsafe { entry.drop_object() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_cleaner_starts_and_breaks() {
        // The cleaner thread must wake on setIdle and terminate on drop
        // (~ResourceCleaner join, context.cpp:292-299). Null ctx is never
        // dereferenced: the 60 s timeout cannot fire before Drop joins.
        let cleaner = ResourceCleaner::new(std::ptr::null_mut(), Duration::from_secs(60));
        cleaner.set_idle();
        cleaner.set_idle_timeout(Duration::from_secs(120));
        drop(cleaner);
    }
}

// ---------------------------------------------------------------------------
// Stage 7b: the metric + graph-memory context entries
// (context.cpp:67-253, source/ext graph plumbing).
// ---------------------------------------------------------------------------

impl Context {
    /// context.cpp:67-78 activateMetricGroups.
    pub fn activate_metric_groups(
        &self,
        h_device: ze_device_handle_t,
        count: u32,
        ph_metric_groups: *mut crate::l0::metric::zet_metric_group_handle_t,
    ) -> ze_result_t {
        if h_device.is_null() {
            log_e!("Device handle is NULL");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let device = unsafe { &*(h_device as *mut crate::l0::device::Device) };
        device.activate_metric_groups(self.ctx.get_fd(), count, ph_metric_groups)
    }

    /// context.cpp:80-129 createMetricQueryPool.
    pub fn create_metric_query_pool(
        &self,
        h_device: ze_device_handle_t,
        h_metric_group: crate::l0::metric::zet_metric_group_handle_t,
        desc: *const crate::l0::metric::zet_metric_query_pool_desc_t,
        ph_metric_query_pool: *mut crate::l0::metric::zet_metric_query_pool_handle_t,
    ) -> ze_result_t {
        use crate::l0::metric::MetricQueryPool;

        unsafe {
            if h_device.is_null() || h_metric_group.is_null() {
                log_e!(
                    "Device({:p}) / MetricGroup({:p}) handle is NULL.",
                    h_device,
                    h_metric_group
                );
                return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
            }
            if desc.is_null() || ph_metric_query_pool.is_null() {
                log_e!(
                    "Desc({:p}) / MetricQueryPool({:p}) handle is NULL.",
                    desc,
                    ph_metric_query_pool
                );
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if (*desc).type_ > crate::l0::metric::ZET_METRIC_QUERY_POOL_TYPE_EXECUTION {
                log_e!("Desc type value invalid: {:x}", (*desc).type_);
                return ZE_RESULT_ERROR_INVALID_ENUMERATION;
            }
            if (*desc).count == 0 {
                log_e!("Desc count value invalid: {}", (*desc).count);
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }

            let device = &*(h_device as *mut crate::l0::device::Device);
            if !device.is_metrics_loaded() {
                log_e!("Device metrics is not initialized");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }

            let metric_group = &*(h_metric_group as *mut crate::l0::metric::MetricGroup);
            if !metric_group.is_activated() {
                log_e!("MetricGroup ({:p}) is not activated! Please activate metric group before QueryPool creation.", h_metric_group);
                return ZE_RESULT_NOT_READY;
            }

            let pool = MetricQueryPool::new_boxed(
                self as *const Context as *mut Context,
                h_metric_group as *mut crate::l0::metric::MetricGroup,
                (*desc).count as usize,
            );
            let pool = match pool {
                Ok(p) => p,
                Err(e) => return e,
            };
            *ph_metric_query_pool =
                pool.as_ref() as *const MetricQueryPool as *mut std::ffi::c_void;
            self.append_object(
                pool.as_ref() as *const MetricQueryPool as *mut std::ffi::c_void,
                crate::l0::graph::drop_box_object::<MetricQueryPool>,
            );
            std::mem::forget(pool);
            log_m!(
                crate::vpu::log::LOGM_CONTEXT,
                "MetricQueryPool created - {:p}",
                *ph_metric_query_pool
            );
        }
        ZE_RESULT_SUCCESS
    }

    /// context.cpp:131-186 metricStreamerOpen.
    pub fn metric_streamer_open(
        &self,
        h_device: ze_device_handle_t,
        h_metric_group: crate::l0::metric::zet_metric_group_handle_t,
        desc: *mut crate::l0::metric::zet_metric_streamer_desc_t,
        h_notification_event: ze_event_handle_t,
        ph_metric_streamer: *mut crate::l0::metric::zet_metric_streamer_handle_t,
    ) -> ze_result_t {
        use crate::l0::metric::MetricStreamer;

        unsafe {
            if h_device.is_null() {
                log_e!("Invalid hDevice pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
            }
            if h_metric_group.is_null() {
                log_e!("Invalid hMetricGroup pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
            }
            if desc.is_null() {
                log_e!("Invalid desc pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if ph_metric_streamer.is_null() {
                log_e!("Invalid phMetricStreamer pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            let device = &*(h_device as *mut crate::l0::device::Device);
            if !device.is_metrics_loaded() {
                log_e!("Device metrics is not initialized");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }

            let metric_group = &*(h_metric_group as *mut crate::l0::metric::MetricGroup);
            if !metric_group.is_activated() {
                log_e!("MetricGroup ({:p}) is not activated.", h_metric_group);
                return ZE_RESULT_NOT_READY;
            }

            if (*desc).samplingPeriod < crate::l0::metric::MIN_SAMPLING_RATE_NS {
                log_e!("Sampling rate is too low");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            let streamer = MetricStreamer::new_boxed(
                self as *const Context as *mut Context,
                h_metric_group as *mut crate::l0::metric::MetricGroup,
                desc,
                h_notification_event,
            );
            let streamer = match streamer {
                Ok(s) => s,
                Err(e) => return e,
            };
            *ph_metric_streamer =
                streamer.as_ref() as *const MetricStreamer as *mut std::ffi::c_void;
            self.append_object(
                streamer.as_ref() as *const MetricStreamer as *mut std::ffi::c_void,
                crate::l0::graph::drop_box_object::<MetricStreamer>,
            );
            std::mem::forget(streamer);
            log_m!(
                crate::vpu::log::LOGM_CONTEXT,
                "MetricStreamer created - {:p}",
                *ph_metric_streamer
            );
        }
        ZE_RESULT_SUCCESS
    }

    /// context.cpp:188-212 queryContextMemory (graph extension).
    pub fn query_context_memory(
        &self,
        type_: u32,
        query: *mut crate::l0::graph::ze_graph_memory_query_t,
    ) -> ze_result_t {
        use crate::l0::graph::*;
        unsafe {
            match type_ {
                ZE_GRAPH_QUERY_MEMORY_DDR => {
                    // struct sysinfo (sysinfo(2)).
                    let mut info: libc::sysinfo = std::mem::zeroed();
                    if libc::sysinfo(&mut info) < 0 {
                        log_e!(
                            "Failed to get total ram using sysinfo, errno: {}, str: {}",
                            std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
                            std::io::Error::last_os_error()
                        );
                    } else {
                        (*query).total = info.totalram as u64 * info.mem_unit as u64;
                    }
                    (*query).allocated = self.ctx.get_allocated_size() as u64;
                }
                ZE_GRAPH_QUERY_MEMORY_DRIVER_CACHE | ZE_GRAPH_QUERY_MEMORY_PROGRAM_CACHE => {
                    let cache = get_disk_cache().lock().unwrap();
                    (*query).allocated = cache.get_cache_size() as u64;
                    (*query).total = cache.get_max_size() as u64;
                }
                _ => {
                    log_e!("Unsupported type");
                    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
                }
            }
        }
        ZE_RESULT_SUCCESS
    }
}
