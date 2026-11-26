//! VPUDeviceContext + ScratchCacheFactory + PreemptionCacheFactory,
//! translated 1:1 from device/vpu_device_context.{hpp,cpp} (268 + 491 lines).
//!
//! Ownership (judgment calls, plan rule 7):
//! - C++ `std::unique_ptr<VPUDriverApi> drvApi` (hpp:255) -> `Arc<VpuDriverApi>`:
//!   every VPUBufferObject holds a `const VPUDriverApi &` (translated as an
//!   Arc clone), so the driver fd outlives every BO exactly like the C++
//!   context-owned reference, without borrow-ordering hazards.
//! - C++ `VPUHwInfo *hwInfo` (hpp:256) is a non-owning pointer to the
//!   VPUDevice-owned table. Here the context owns a clone of the device's
//!   initialized VpuHwInfo (plain data + capability flags; VpuDevice::init
//!   fills it before the context is constructed).
//! - C++ `std::shared_ptr<VPUBufferObject>` -> `Arc<VpuBufferObject>`;
//!   `std::weak_ptr` -> `Weak`.
//! - Tracked buffers: C++ `std::map<const void *, shared_ptr, std::greater>`
//!   (hpp:258-259) — descending key order, so `lower_bound(ptr)` yields the
//!   GREATEST base pointer <= ptr. Rust `BTreeMap<usize, _>` is ascending;
//!   the equivalent lookup is `range(..=ptr).next_back()`. Semantics are
//!   identical (pinned by tests below).
//! - Field drop order matches the C++ destructor's reverse-declaration
//!   destruction (registries drop their BOs, then the caches, then the
//!   driver api Arc is released last — hpp:255-265 destroyed in reverse:
//!   residentSet, preemptionCache, scratchCache, mtx, untrackedBuffers,
//!   trackedBuffers, drvApi).
//!
//! The scratchCacheBufferCounter / scratchCacheByteCounter /
//! preemptionCache*Counter perfetto `Metric` sinks (cpp:360-361, 388-389,
//! 450-451, 480-481) are Stage 6 tracing; the counter arithmetic is kept
//! (atomics), only the sink is absent.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashSet};
use std::os::raw::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::fw::VpuCmdHeader;
use crate::log_e;
use crate::log_m;
use crate::uapi::DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID;
use crate::vpu::buffer_object::{BoType, Location, VpuBufferObject};
use crate::vpu::command::command::VpuDescriptor;
use crate::vpu::command::{create_untracked_bo, VpuDeviceContext as CommandCtxTrait};
use crate::vpu::driver_api::VpuDriverApi;
use crate::vpu::hw_info::VpuHwInfo;
use crate::vpu::log::LOGM_CONTEXT;
use crate::vpu::log::LOGM_DEVICE;

/// vpu_device_context.hpp:33-46 class ScratchCacheFactory.
pub struct ScratchCacheFactory {
    /// C++ std::unordered_map<Type, vector<shared_ptr>> (hpp:43-44).
    buffers: Mutex<std::collections::HashMap<BoType, Vec<Arc<VpuBufferObject>>>>,
    /// scratchCacheBufferCounter / scratchCacheByteCounter (cpp:360-361).
    buffer_counter: AtomicU64,
    byte_counter: AtomicU64,
}

impl Default for ScratchCacheFactory {
    fn default() -> Self {
        ScratchCacheFactory {
            buffers: Mutex::new(std::collections::HashMap::new()),
            buffer_counter: AtomicU64::new(0),
            byte_counter: AtomicU64::new(0),
        }
    }
}

impl ScratchCacheFactory {
    /// vpu_device_context.cpp:315-370 acquire.
    pub fn acquire(
        &self,
        ctx: &VpuDeviceContext,
        size: usize,
        ty: BoType,
    ) -> Option<Arc<VpuBufferObject>> {
        if size == 0 {
            return None;
        }

        let mut buffers = self.buffers.lock().unwrap();
        let mut hit: Option<Arc<VpuBufferObject>> = None;
        if let Some(list) = buffers.get(&ty) {
            for bo in list {
                // C++ bo.use_count() != 1: the cache's own shared_ptr is the
                // only holder (cpp:324).
                if Arc::strong_count(bo) != 1 {
                    continue;
                }

                if bo.get_alloc_size() == size {
                    hit = Some(bo.clone());
                    break;
                }

                if bo.get_alloc_size() > size {
                    if let Some(h) = &hit {
                        if h.get_alloc_size() < bo.get_alloc_size() {
                            continue;
                        }
                    }

                    hit = Some(bo.clone());
                    continue;
                }
            }
        }

        if let Some(hit) = hit {
            log_m!(
                LOGM_CONTEXT,
                "Reusing scratch buffer: handle {}, size: {}, requested size: {}",
                hit.get_handle(),
                hit.get_alloc_size(),
                size
            );
            return Some(hit);
        }

        let bo = ctx.create_untracked_buffer_object(size, ty);
        let bo = match bo {
            Some(b) => b,
            None => {
                log_e!("Failed to allocate scratch buffer of size {}", size);
                return None;
            }
        };

        buffers.entry(ty).or_default().push(bo.clone());

        self.buffer_counter.fetch_add(1, Ordering::Relaxed);
        self.byte_counter
            .fetch_add(bo.get_alloc_size() as u64, Ordering::Relaxed);
        // vpu_device_context.cpp:360-361.
        crate::vpu::trace::perfetto::SCRATCH_CACHE_BUFFER_COUNTER.add(1);
        crate::vpu::trace::perfetto::SCRATCH_CACHE_BYTE_COUNTER.add(bo.get_alloc_size());

        log_m!(
            LOGM_CONTEXT,
            "Allocated scratch buffer: handle {}, size: {}, requested size: {}",
            bo.get_handle(),
            bo.get_alloc_size(),
            size
        );

        Some(bo)
    }

    /// vpu_device_context.cpp:372-396 prune(size).
    pub fn prune(&self, size: usize) {
        if size == 0 {
            return;
        }

        let mut buffers = self.buffers.lock().unwrap();
        for list in buffers.values_mut() {
            list.retain(|bo| {
                let remove = Arc::strong_count(bo) == 1 && bo.get_alloc_size() <= size;
                if remove {
                    self.buffer_counter.fetch_sub(1, Ordering::Relaxed);
                    self.byte_counter
                        .fetch_sub(bo.get_alloc_size() as u64, Ordering::Relaxed);
                    // vpu_device_context.cpp:388-389.
                    crate::vpu::trace::perfetto::SCRATCH_CACHE_BUFFER_COUNTER.sub(1);
                    crate::vpu::trace::perfetto::SCRATCH_CACHE_BYTE_COUNTER
                        .sub(bo.get_alloc_size());
                }
                !remove
            });
        }
    }

    /// vpu_device_context.cpp:398-421 prune(size, type).
    pub fn prune_type(&self, size: usize, ty: BoType) {
        if size == 0 {
            return;
        }

        let mut buffers = self.buffers.lock().unwrap();
        if let Some(list) = buffers.get_mut(&ty) {
            list.retain(|bo| {
                let remove = Arc::strong_count(bo) == 1 && bo.get_alloc_size() <= size;
                if remove {
                    self.buffer_counter.fetch_sub(1, Ordering::Relaxed);
                    self.byte_counter
                        .fetch_sub(bo.get_alloc_size() as u64, Ordering::Relaxed);
                    // vpu_device_context.cpp:414-415.
                    crate::vpu::trace::perfetto::SCRATCH_CACHE_BUFFER_COUNTER.sub(1);
                    crate::vpu::trace::perfetto::SCRATCH_CACHE_BYTE_COUNTER
                        .sub(bo.get_alloc_size());
                }
                !remove
            });
        }
    }

    /// Diagnostic (Stage-3 ctx-dump gate): live buffer/byte counters.
    pub fn counters(&self) -> (u64, u64) {
        (
            self.buffer_counter.load(Ordering::Relaxed),
            self.byte_counter.load(Ordering::Relaxed),
        )
    }

    /// Diagnostic: per-type live entry counts (keyed as the C++ map).
    pub fn type_counts(&self) -> Vec<(BoType, usize)> {
        let buffers = self.buffers.lock().unwrap();
        let mut v: Vec<_> = buffers.iter().map(|(k, l)| (*k, l.len())).collect();
        v.sort_by_key(|(t, _)| t.bits());
        v
    }
}

/// vpu_device_context.hpp:48-63 class PreemptionCacheFactory.
pub struct PreemptionCacheFactory {
    num_queues: Mutex<usize>,
    preemption_buffers: Mutex<Vec<Arc<VpuBufferObject>>>,
    /// preemptionCacheBufferCounter / preemptionCacheByteCounter
    /// (cpp:450-451, 480-481).
    buffer_counter: AtomicU64,
    byte_counter: AtomicU64,
}

impl Default for PreemptionCacheFactory {
    fn default() -> Self {
        PreemptionCacheFactory {
            num_queues: Mutex::new(0),
            preemption_buffers: Mutex::new(Vec::new()),
            buffer_counter: AtomicU64::new(0),
            byte_counter: AtomicU64::new(0),
        }
    }
}

impl PreemptionCacheFactory {
    /// vpu_device_context.cpp:423-458 acquire.
    pub fn acquire(&self, ctx: &VpuDeviceContext) -> Option<Arc<VpuBufferObject>> {
        let size = ctx.get_device_capabilities().fw_preempt_buf_size;
        if size == 0 {
            log_e!("Preemption buffer size is zero, cannot acquire preemption buffer");
            return None;
        }

        let mut buffers = self.preemption_buffers.lock().unwrap();
        for bo in buffers.iter() {
            if Arc::strong_count(bo) == 1 {
                log_m!(
                    LOGM_CONTEXT,
                    "Reusing preemption buffer: handle {}, size: {}",
                    bo.get_handle(),
                    bo.get_alloc_size()
                );
                return Some(bo.clone());
            }
        }

        let bo =
            ctx.create_untracked_buffer_object(size as usize, BoType::WRITE_COMBINE_FW_UNMAPPABLE);
        let bo = match bo {
            Some(b) => b,
            None => {
                log_e!("Failed to create new preemption buffer of size {}", size);
                return None;
            }
        };

        buffers.push(bo.clone());

        self.buffer_counter.fetch_add(1, Ordering::Relaxed);
        self.byte_counter
            .fetch_add(bo.get_alloc_size() as u64, Ordering::Relaxed);
        // vpu_device_context.cpp:450-451.
        crate::vpu::trace::perfetto::PREEMPTION_CACHE_BUFFER_COUNTER.add(1);
        crate::vpu::trace::perfetto::PREEMPTION_CACHE_BYTE_COUNTER.add(bo.get_alloc_size());

        log_m!(
            LOGM_CONTEXT,
            "Returning new preemption buffer: handle {}, size: {}",
            bo.get_handle(),
            bo.get_alloc_size()
        );
        Some(bo)
    }

    /// vpu_device_context.cpp:460-489 prune.
    pub fn prune(&self) {
        let mut num_queues = self.num_queues.lock().unwrap();
        if *num_queues > 0 {
            *num_queues -= 1;
        }

        let mut buffers = self.preemption_buffers.lock().unwrap();
        let mut num_queues_to_remove = if buffers.len() > *num_queues {
            buffers.len() - *num_queues
        } else {
            buffers.len()
        };

        buffers.retain(|bo| {
            let remove = num_queues_to_remove > 0 && Arc::strong_count(bo) == 1;
            if remove {
                num_queues_to_remove -= 1;
                self.buffer_counter.fetch_sub(1, Ordering::Relaxed);
                self.byte_counter
                    .fetch_sub(bo.get_alloc_size() as u64, Ordering::Relaxed);
                // vpu_device_context.cpp:480-481.
                crate::vpu::trace::perfetto::PREEMPTION_CACHE_BUFFER_COUNTER.sub(1);
                crate::vpu::trace::perfetto::PREEMPTION_CACHE_BYTE_COUNTER.sub(bo.get_alloc_size());
            }
            !remove
        });

        log_m!(
            LOGM_CONTEXT,
            "Pruned preemption buffers, remaining count: {}",
            buffers.len()
        );
    }

    /// vpu_device_context.hpp:54-58 load.
    pub fn load(&self) {
        let mut num_queues = self.num_queues.lock().unwrap();
        *num_queues += 1;
    }

    /// Diagnostic (Stage-3 ctx-dump gate).
    pub fn counters(&self) -> (u64, u64) {
        (
            self.buffer_counter.load(Ordering::Relaxed),
            self.byte_counter.load(Ordering::Relaxed),
        )
    }
}

struct ContextInner {
    /// C++ std::map<const void *, shared_ptr, std::greater<const void *>>
    /// (hpp:258-259) — keys are CPU base pointers. BTreeMap ascending; the
    /// greater-ordered lower_bound is range(..=ptr).next_back().
    tracked_buffers: BTreeMap<usize, Arc<VpuBufferObject>>,
    /// C++ std::vector<std::weak_ptr<VPUBufferObject>> (hpp:260).
    untracked_buffers: Vec<Weak<VpuBufferObject>>,
    /// C++ std::unordered_set<uint32_t> residentSet (hpp:265).
    resident_set: HashSet<u32>,
}

/// vpu_device_context.hpp:65-266 class VPUDeviceContext.
pub struct VpuDeviceContext {
    /// Declared so Rust's declaration-order drop matches the C++ destructor
    /// order: registries (BOs unmap/close) -> caches -> driver api released
    /// last.
    inner: Mutex<ContextInner>,
    scratch_cache: ScratchCacheFactory,
    preemption_cache: PreemptionCacheFactory,
    drv_api: Arc<VpuDriverApi>,
    hw_info: VpuHwInfo,
}

impl VpuDeviceContext {
    /// vpu_device_context.cpp:28-32 ctor.
    pub fn new(drv_api: Arc<VpuDriverApi>, hw_info: VpuHwInfo) -> VpuDeviceContext {
        log_m!(LOGM_DEVICE, "VPUDeviceContext is created");
        VpuDeviceContext {
            inner: Mutex::new(ContextInner {
                tracked_buffers: BTreeMap::new(),
                untracked_buffers: Vec::new(),
                resident_set: HashSet::new(),
            }),
            scratch_cache: ScratchCacheFactory::default(),
            preemption_cache: PreemptionCacheFactory::default(),
            drv_api,
            hw_info,
        }
    }

    /// vpu_device_context.cpp:34-54 getCpuTscFreqMHz — static in C++; the
    /// calibration is cached in a function-local static exactly like the
    /// C++ `static uint32_t cpuTscFreqMHz`.
    pub fn get_cpu_tsc_freq_mhz() -> u32 {
        static CPU_TSC_FREQ_MHZ: OnceLock<u32> = OnceLock::new();

        *CPU_TSC_FREQ_MHZ.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            {
                // Estimate TSC frequency using RDTSC and steady clock
                let hw_timer_start_point = unsafe { std::arch::x86_64::_rdtsc() };
                let os_timer_start_point = std::time::Instant::now();

                for _ in 0..200 {
                    std::hint::spin_loop();
                }
                let delta_hw = unsafe { std::arch::x86_64::_rdtsc() } - hw_timer_start_point;
                let delta_os = os_timer_start_point.elapsed().as_nanos();

                let mhz = ((delta_hw as f64 / delta_os as f64) * 1000.0) as u32;
                log_m!(LOGM_DEVICE, "Estimated TSC frequency: {} MHz", mhz);
                mhz
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                1000
            }
        })
    }

    /// vpu_device_context.cpp:57-74 importBufferObject.
    pub fn import_buffer_object(
        &self,
        location: Location,
        fd: i32,
    ) -> Option<Arc<VpuBufferObject>> {
        let bo = VpuBufferObject::import_from_fd(&self.drv_api, location, fd);
        let bo = match bo {
            Some(b) => b,
            None => {
                log_e!("Failed to import VPUBufferObject from file descriptor");
                return None;
            }
        };
        let ptr = bo.get_base_pointer();

        let mut inner = self.inner.lock().unwrap();
        // C++ map::emplace fails when the key is already present (cpp:67-71).
        if inner.tracked_buffers.contains_key(&(ptr as usize)) {
            log_e!("Failed to add buffer object to trackedBuffers");
            return None;
        }
        inner.tracked_buffers.insert(ptr as usize, bo.clone());
        log_m!(
            LOGM_DEVICE,
            "Buffer object {:p} successfully imported and added to trackedBuffers",
            bo.as_ref() as *const _
        );
        Some(bo)
    }

    /// vpu_device_context.cpp:76-103 createBufferObject (private in C++).
    pub fn create_buffer_object(
        &self,
        size: usize,
        mut ty: BoType,
        loc: Location,
    ) -> Option<Arc<VpuBufferObject>> {
        if !self.hw_info.dma_memory_range_capability
            && (ty.bits() & crate::uapi::DRM_IVPU_BO_DMA_MEM) != 0
        {
            ty = VpuBufferObject::convert_dma_to_shave_range(ty);
        }

        let bo = VpuBufferObject::create(&self.drv_api, loc, ty, size);
        let bo = match bo {
            Some(b) => b,
            None => {
                log_e!("Failed to create VPUBufferObject");
                return None;
            }
        };

        log_m!(
            LOGM_DEVICE,
            "Create BO: {:p}, cpu: {:p}, vpu: {:#x}",
            bo.as_ref() as *const _,
            bo.get_base_pointer(),
            bo.get_vpu_addr()
        );
        let ptr = bo.get_base_pointer();

        let mut inner = self.inner.lock().unwrap();
        if inner.tracked_buffers.contains_key(&(ptr as usize)) {
            log_e!("Failed to add buffer object to trackedBuffers");
            return None;
        }
        inner.tracked_buffers.insert(ptr as usize, bo.clone());
        Some(bo)
    }

    /// vpu_device_context.hpp:73-79 createMemAlloc (inline).
    pub fn create_mem_alloc(&self, size: usize, ty: BoType, loc: Location) -> *mut c_void {
        match self.create_buffer_object(size, ty, loc) {
            Some(bo) => bo.get_base_pointer() as *mut c_void,
            None => std::ptr::null_mut(),
        }
    }

    /// vpu_device_context.cpp:105-121 freeMemAlloc(void *ptr).
    pub fn free_mem_alloc_by_ptr(&self, ptr: *mut c_void) -> bool {
        if ptr.is_null() {
            log_e!("Pointer is nullptr");
            return false;
        }

        let bo = self.find_buffer_object(ptr);
        match &bo {
            Some(bo)
                if bo.get_base_pointer() as *mut c_void == ptr
                    || bo.get_location() == Location::UserPtr => {}
            _ => {
                log_e!("Pointer is not tracked or not a based pointer is passed");
                return false;
            }
        }

        bo.as_ref().unwrap().allow_delete_external_handle();

        self.free_mem_alloc(bo)
    }

    /// vpu_device_context.cpp:123-144 freeMemAlloc(shared_ptr).
    pub fn free_mem_alloc(&self, bo: Option<Arc<VpuBufferObject>>) -> bool {
        let bo = match bo {
            Some(b) => b,
            None => {
                log_e!("VPUBufferObject is nullptr");
                return false;
            }
        };

        log_m!(
            LOGM_DEVICE,
            "Free BO: {:p}, cpu: {:p}, vpu: {:#x}",
            bo.as_ref() as *const _,
            bo.get_base_pointer(),
            bo.get_vpu_addr()
        );

        let mut inner = self.inner.lock().unwrap();
        if inner
            .tracked_buffers
            .remove(&(bo.get_base_pointer() as usize))
            .is_none()
        {
            log_e!("Failed to remove VPUBufferObject from trackedBuffers!");
            return false;
        }

        // evictBufferLocked (hpp:232-234).
        inner.resident_set.remove(&bo.get_handle());

        true
    }

    /// vpu_device_context.cpp:146-149 findBufferObject.
    pub fn find_buffer_object(&self, ptr: *const c_void) -> Option<Arc<VpuBufferObject>> {
        let inner = self.inner.lock().unwrap();
        self.find_buffer_object_locked(&inner, ptr)
    }

    /// vpu_device_context.cpp:151-170 findBufferObjectLocked — the
    /// greater-ordered lower_bound lookup.
    fn find_buffer_object_locked(
        &self,
        inner: &ContextInner,
        ptr: *const c_void,
    ) -> Option<Arc<VpuBufferObject>> {
        if ptr.is_null() {
            log_e!("ptr passed is nullptr!");
            return None;
        }

        // C++: trackedBuffers.lower_bound(ptr) on the greater-ordered map —
        // the first key <= ptr in descending iteration, i.e. the GREATEST
        // base pointer <= ptr. If none exists, lower_bound == end().
        let it = inner.tracked_buffers.range(..=(ptr as usize)).next_back();
        let (_, bo) = match it {
            Some(kv) => kv,
            None => {
                log_m!(
                    LOGM_DEVICE,
                    "Could not find a pointer {:p} in VPUDeviceContext {:p}",
                    ptr,
                    self as *const _
                );
                return None;
            }
        };

        if !bo.is_in_range(ptr) {
            log_m!(
                LOGM_DEVICE,
                "Pointer {:p} is not in the allocation size in VPUDeviceContext {:p}",
                ptr,
                self as *const _
            );
            return None;
        }

        Some(bo.clone())
    }

    /// vpu_device_context.cpp:172-194 createUntrackedBufferObject.
    pub fn create_untracked_buffer_object(
        &self,
        size: usize,
        range: BoType,
    ) -> Option<Arc<VpuBufferObject>> {
        let bo = create_untracked_bo(&self.drv_api, &self.hw_info, size, range)?;
        let mut inner = self.inner.lock().unwrap();
        inner.untracked_buffers.push(Arc::downgrade(&bo));
        Some(bo)
    }

    /// vpu_device_context.cpp:196-234 createBufferObjectFromUserPtr (private).
    fn create_buffer_object_from_user_ptr(
        &self,
        user_ptr: *mut c_void,
        size: usize,
        read_only: bool,
    ) -> Option<Arc<VpuBufferObject>> {
        if user_ptr.is_null() {
            log_e!("User pointer is nullptr");
            return None;
        }
        if size == 0 {
            log_e!("Invalid size - {}", size);
            return None;
        }
        if !self.hw_info.user_ptr_capability {
            log_m!(LOGM_CONTEXT, "User pointer memory type is not supported");
            return None;
        }

        let mut align_size = self.get_page_aligned_size(size);
        let mut align_ptr = user_ptr as usize;
        if self.get_page_aligned_size(align_ptr) != align_ptr {
            align_ptr =
                self.get_page_aligned_size(align_ptr.wrapping_sub(self.drv_api.get_page_size()));
            if align_size < size + (user_ptr as usize).wrapping_sub(align_ptr) {
                align_size += self.drv_api.get_page_size();
            }

            log_m!(
                LOGM_CONTEXT,
                "Aligned userPtr ({:p}) to {:p}, aligned user size ({}) to {}",
                user_ptr,
                align_ptr as *mut c_void,
                size,
                align_size
            );
        }
        VpuBufferObject::create_from_user_ptr(
            &self.drv_api,
            align_ptr as *mut u8,
            align_size,
            read_only,
        )
    }

    /// vpu_device_context.cpp:236-252 createTrackedBufferObjectFromUserPtr.
    pub fn create_tracked_buffer_object_from_user_ptr(
        &self,
        user_ptr: *mut c_void,
        size: usize,
        read_only: bool,
    ) -> Option<Arc<VpuBufferObject>> {
        let bo = self.create_buffer_object_from_user_ptr(user_ptr, size, read_only)?;

        let ptr = bo.get_base_pointer();
        let mut inner = self.inner.lock().unwrap();
        if inner.tracked_buffers.contains_key(&(ptr as usize)) {
            log_e!("Failed to add buffer object to trackedBuffers");
            return None;
        }
        inner.tracked_buffers.insert(ptr as usize, bo.clone());
        Some(bo)
    }

    /// vpu_device_context.cpp:254-277 createUntrackedBufferObjectFromUserPtr.
    pub fn create_untracked_buffer_object_from_user_ptr(
        &self,
        user_ptr: *mut c_void,
        size: usize,
        read_only: bool,
    ) -> Option<Arc<VpuBufferObject>> {
        let bo = self.find_buffer_object(user_ptr);
        if let Some(bo) = bo {
            log_e!(
                "UserPtr {:p} has already been imported, req size: {}, bo: {:p}, bo size: {}",
                user_ptr,
                size,
                bo.as_ref() as *const _,
                bo.get_alloc_size()
            );
            return None;
        }

        let bo = self.create_buffer_object_from_user_ptr(user_ptr, size, read_only)?;

        let mut inner = self.inner.lock().unwrap();
        inner.untracked_buffers.push(Arc::downgrade(&bo));
        Some(bo)
    }

    /// vpu_device_context.cpp:279-282 getPageAlignedSize — ALIGN(reqSize, pageSize).
    pub fn get_page_aligned_size(&self, req_size: usize) -> usize {
        let page_size = self.drv_api.get_page_size();
        req_size.div_ceil(page_size) * page_size
    }

    /// vpu_device_context.cpp:284-294 getCopyCommandDescriptor.
    pub fn get_copy_command_descriptor(
        &self,
        src_addr: u64,
        dst_addr: u64,
        size: usize,
        desc: &mut VpuDescriptor,
    ) -> bool {
        match self.hw_info.get_copy_command {
            Some(f) => f(src_addr, dst_addr, size, desc),
            None => {
                log_e!("Failed to get copy descriptor");
                false
            }
        }
    }

    /// vpu_device_context.cpp:296-303 printCopyDescriptor.
    pub fn print_copy_descriptor(&self, desc: *mut c_void, cmd: *mut VpuCmdHeader) {
        match self.hw_info.print_copy_descriptor {
            Some(f) => f(desc, cmd),
            None => {
                crate::log_w!("Failed to print copy descriptor");
            }
        }
    }

    /// vpu_device_context.cpp:305-313 getUniqueInferenceId.
    pub fn get_unique_inference_id(&self, inference_id: &mut u64) -> bool {
        match self
            .drv_api
            .get_device_param(DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID, 0)
        {
            Ok(v) => {
                *inference_id = v;
                true
            }
            Err(err) => {
                log_e!("Failed to get unique inference id, error: {}", err);
                false
            }
        }
    }

    /// vpu_device_context.hpp:104 getFd.
    pub fn get_fd(&self) -> std::os::raw::c_int {
        self.drv_api.get_fd()
    }

    /// vpu_device_context.hpp:109 getDriverApi.
    pub fn get_driver_api(&self) -> &Arc<VpuDriverApi> {
        &self.drv_api
    }

    /// vpu_device_context.hpp:110 getDeviceCapabilities.
    pub fn get_device_capabilities(&self) -> &VpuHwInfo {
        &self.hw_info
    }

    /// vpu_device_context.hpp:114 getPciDevId.
    pub fn get_pci_dev_id(&self) -> u32 {
        self.hw_info.device_id
    }

    /// vpu_device_context.hpp:116 getDeviceRevision.
    pub fn get_device_revision(&self) -> u16 {
        self.hw_info.device_revision
    }

    /// vpu_device_context.hpp:118-120 getNumSlices — popcount(tileConfig).
    pub fn get_num_slices(&self) -> u32 {
        self.hw_info.tile_config.count_ones()
    }

    /// vpu_device_context.hpp:122 getExtraDmaDescriptorSize.
    pub fn get_extra_dma_descriptor_size(&self) -> u32 {
        self.hw_info.extra_dma_descriptor_size
    }

    /// vpu_device_context.hpp:124 getFwMappedInferenceVersion.
    pub fn get_fw_mapped_inference_version(&self) -> u64 {
        self.hw_info.fw_mapped_inference_version
    }

    /// vpu_device_context.hpp:126 getFwTimestampType.
    pub fn get_fw_timestamp_type(&self) -> u32 {
        self.hw_info.fw_timestamp_type
    }

    /// vpu_device_context.hpp:131-139 getBuffersCount.
    pub fn get_buffers_count(&self) -> usize {
        let inner = self.inner.lock().unwrap();
        let untracked_count = inner
            .untracked_buffers
            .iter()
            .filter(|w| w.upgrade().is_some())
            .count();
        inner.tracked_buffers.len() + untracked_count
    }

    /// vpu_device_context.hpp:144-157 getAllocatedSize.
    pub fn get_allocated_size(&self) -> usize {
        let inner = self.inner.lock().unwrap();
        let mut size = 0;
        for obj in &inner.untracked_buffers {
            if let Some(bo) = obj.upgrade() {
                size += bo.get_alloc_size();
            }
        }
        for bo in inner.tracked_buffers.values() {
            size += bo.get_alloc_size();
        }
        size
    }

    /// vpu_device_context.hpp:162-168 removeExpiredInternalBuffers.
    pub fn remove_expired_internal_buffers(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.untracked_buffers.retain(|w| w.upgrade().is_some());
    }

    // -------------------------------------------------------------------
    // Scratch cache management (vpu_device_context.hpp:179-193)
    // -------------------------------------------------------------------

    /// hpp:180-182 scratchCacheAcquire.
    pub fn scratch_cache_acquire(&self, size: usize, ty: BoType) -> Option<Arc<VpuBufferObject>> {
        self.scratch_cache.acquire(self, size, ty)
    }

    /// hpp:183 scratchCachePrune(size).
    pub fn scratch_cache_prune(&self, size: usize) {
        self.scratch_cache.prune(size);
    }

    /// hpp:184-186 scratchCachePrune(size, type).
    pub fn scratch_cache_prune_type(&self, size: usize, ty: BoType) {
        self.scratch_cache.prune_type(size, ty);
    }

    /// hpp:187-193 scratchCachePreload.
    pub fn scratch_cache_preload(&self, size: usize, ty: BoType) {
        if size == 0 {
            return;
        }
        self.scratch_cache_prune_type(size - 1, ty);
        self.scratch_cache_acquire(size, ty);
    }

    // -------------------------------------------------------------------
    // Preemption cache (vpu_device_context.hpp:195-204)
    // -------------------------------------------------------------------

    /// hpp:195-197 preemptionCacheAcquire.
    pub fn preemption_cache_acquire(&self) -> Option<Arc<VpuBufferObject>> {
        self.preemption_cache.acquire(self)
    }

    /// hpp:199 preemptionCachePrune.
    pub fn preemption_cache_prune(&self) {
        self.preemption_cache.prune();
    }

    /// hpp:200 preemptionCacheLoad.
    pub fn preemption_cache_load(&self) {
        self.preemption_cache.load();
    }

    /// hpp:202-204 isPreemptionBufferSupported.
    pub fn is_preemption_buffer_supported(&self) -> bool {
        self.hw_info.fw_preempt_buf_size > 0 && self.hw_info.cmd_queue_creation_capability
    }

    // -------------------------------------------------------------------
    // Residency (vpu_device_context.hpp:212-239)
    // -------------------------------------------------------------------

    /// hpp:212-220 makeBufferResident.
    pub fn make_buffer_resident(&self, ptr: *mut c_void, size: usize) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let bo = self.find_buffer_object_locked(&inner, ptr);
        match &bo {
            Some(bo) if bo.get_alloc_size() >= size => {
                inner.resident_set.insert(bo.get_handle());
                true
            }
            _ => false,
        }
    }

    /// hpp:222-230 evictBuffer.
    pub fn evict_buffer(&self, ptr: *mut c_void, size: usize) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let bo = self.find_buffer_object_locked(&inner, ptr);
        match &bo {
            Some(bo) if bo.get_alloc_size() >= size => {
                inner.resident_set.remove(&bo.get_handle());
                true
            }
            _ => false,
        }
    }

    /// hpp:236-239 getResidentSet.
    pub fn get_resident_set(&self) -> HashSet<u32> {
        self.inner.lock().unwrap().resident_set.clone()
    }

    // -------------------------------------------------------------------
    // Stage-3 diagnostics (ctx-dump gate)
    // -------------------------------------------------------------------

    pub fn tracked_buffers_count(&self) -> usize {
        self.inner.lock().unwrap().tracked_buffers.len()
    }

    pub fn untracked_buffers_count(&self) -> usize {
        self.inner.lock().unwrap().untracked_buffers.len()
    }

    pub fn scratch_cache_state(&self) -> ((u64, u64), Vec<(BoType, usize)>) {
        (
            self.scratch_cache.counters(),
            self.scratch_cache.type_counts(),
        )
    }

    pub fn preemption_cache_state(&self) -> (u64, u64) {
        self.preemption_cache.counters()
    }
}

/// The Stage-2 command-layer trait boundary (command/mod.rs:55) implemented
/// by the real context — the Copy2Context shim in main.rs is deleted.
impl CommandCtxTrait for VpuDeviceContext {
    /// vpu_device_context.cpp:146-170.
    fn find_buffer_object(&self, ptr: *const c_void) -> Option<Arc<VpuBufferObject>> {
        VpuDeviceContext::find_buffer_object(self, ptr)
    }

    /// vpu_device_context.cpp:284-294.
    fn get_copy_command_descriptor(
        &self,
        src_addr: u64,
        dst_addr: u64,
        size: usize,
        desc: &mut VpuDescriptor,
    ) -> bool {
        VpuDeviceContext::get_copy_command_descriptor(self, src_addr, dst_addr, size, desc)
    }

    /// vpu_device_context.cpp:296-303.
    fn print_copy_descriptor(&self, desc: *mut c_void, cmd: *mut VpuCmdHeader) {
        VpuDeviceContext::print_copy_descriptor(self, desc, cmd)
    }

    /// vpu_device_context.cpp:172-194.
    fn create_untracked_buffer_object(
        &self,
        size: usize,
        range: BoType,
    ) -> Option<Arc<VpuBufferObject>> {
        VpuDeviceContext::create_untracked_buffer_object(self, size, range)
    }

    /// vpu_device_context.hpp:110.
    fn get_device_capabilities(&self) -> VpuHwInfo {
        self.hw_info.clone()
    }

    /// vpu_device_context.hpp:122.
    fn get_extra_dma_descriptor_size(&self) -> u32 {
        VpuDeviceContext::get_extra_dma_descriptor_size(self)
    }

    /// vpu_device_context.hpp:236-239.
    fn get_resident_set(&self) -> HashSet<u32> {
        VpuDeviceContext::get_resident_set(self)
    }

    /// vpu_device_context.hpp:180-182.
    fn scratch_cache_acquire(&self, size: usize, ty: BoType) -> Option<Arc<VpuBufferObject>> {
        VpuDeviceContext::scratch_cache_acquire(self, size, ty)
    }

    /// vpu_device_context.hpp:109.
    fn get_driver_api(&self) -> &Arc<VpuDriverApi> {
        VpuDeviceContext::get_driver_api(self)
    }

    /// vpu_device_context.cpp:34-54 (static).
    fn get_cpu_tsc_freq_mhz(&self) -> u32 {
        VpuDeviceContext::get_cpu_tsc_freq_mhz()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpu::command::test_util::{fake_drv_api, TestContext};

    fn test_context() -> VpuDeviceContext {
        let mut hw_info = crate::vpu::hw::get_hw_info40xx();
        hw_info.fw_jsm_cmd_api_version = (4 << 16) | 15;
        VpuDeviceContext::new(fake_drv_api(), hw_info)
    }

    // vpu_device_context.cpp:76-103 + 146-170 — the tracked-buffer map
    // semantics: insert keyed by base pointer, greater-ordered lookup
    // (greatest base <= ptr, then isInRange), erase by base pointer.
    // Mirrors DeviceContextTest.bufferBoundaryShouldProperlyCheckedByDeviceContext
    // (device_context_test.cpp:420-436).
    #[test]
    fn tracked_buffer_map_semantics() {
        let ctx = test_context();

        let bo1 = ctx
            .create_buffer_object(4096, BoType::CACHED_FW, Location::Internal)
            .unwrap();
        let bo2 = ctx
            .create_buffer_object(8192, BoType::CACHED_FW, Location::Internal)
            .unwrap();
        assert_eq!(ctx.tracked_buffers_count(), 2);

        let base1 = bo1.get_base_pointer();
        // pointer at 0 offset
        assert!(ctx.find_buffer_object(base1 as *const c_void).is_some());
        // pointer within the range
        assert!(ctx
            .find_buffer_object(unsafe { base1.add(10) } as *const c_void)
            .is_some());
        // one past the range (upper bound exclusive, hpp:125-129)
        assert!(ctx
            .find_buffer_object(unsafe { base1.add(4096) } as *const c_void)
            .is_none());
        // a pointer BELOW every tracked base: lower_bound == end()
        assert!(ctx.find_buffer_object(4usize as *const c_void).is_none());
        // nullptr
        assert!(ctx.find_buffer_object(std::ptr::null()).is_none());

        // erase: free by base pointer removes exactly that entry
        assert!(ctx.free_mem_alloc_by_ptr(bo1.get_base_pointer() as *mut c_void));
        assert!(ctx.find_buffer_object(base1 as *const c_void).is_none());
        assert_eq!(ctx.tracked_buffers_count(), 1);

        // double free fails (cpp:136-139)
        assert!(!ctx.free_mem_alloc_by_ptr(base1 as *mut c_void));
        // interior pointer is not "a based pointer" (cpp:112-115)
        assert!(!ctx.free_mem_alloc_by_ptr(unsafe { bo2.get_base_pointer().add(8) } as *mut c_void));

        assert!(ctx.free_mem_alloc(Some(bo2)));
        assert_eq!(ctx.tracked_buffers_count(), 0);
    }

    // The greater-ordered lower_bound must find the GREATEST base <= ptr,
    // not just any covering range: with overlapping-looking pointers the
    // candidate chosen is the highest base, and isInRange decides.
    #[test]
    fn tracked_buffer_lookup_picks_greatest_base() {
        let ctx = test_context();
        // Two BOs; regardless of malloc ordering, a pointer inside bo_low
        // but below bo_high's base must resolve to bo_low (the greatest
        // base <= ptr), never to bo_high (whose range check would fail).
        let bo_a = ctx
            .create_buffer_object(4096, BoType::CACHED_FW, Location::Internal)
            .unwrap();
        let bo_b = ctx
            .create_buffer_object(4096, BoType::CACHED_FW, Location::Internal)
            .unwrap();
        let (low, high) = if bo_a.get_base_pointer() < bo_b.get_base_pointer() {
            (bo_a.clone(), bo_b.clone())
        } else {
            (bo_b.clone(), bo_a.clone())
        };

        let interior = unsafe { low.get_base_pointer().add(2048) };
        let found = ctx.find_buffer_object(interior as *const c_void).unwrap();
        assert!(Arc::ptr_eq(&found, &low));

        // A pointer between the two bases resolves to the higher BO only if
        // in range; a pointer in the gap between low end and high base finds
        // candidate `low` (greatest base <= ptr) and fails its range check.
        let gap = unsafe { low.get_base_pointer().add(4096) };
        if (gap as usize) < high.get_base_pointer() as usize {
            assert!(ctx.find_buffer_object(gap as *const c_void).is_none());
        }
    }

    // vpu_device_context.cpp:172-194 — untracked BOs land in the weak list;
    // getBuffersCount counts only live ones (hpp:131-139).
    #[test]
    fn untracked_buffer_registry() {
        let ctx = test_context();
        assert_eq!(ctx.get_buffers_count(), 0);

        let bo = ctx
            .create_untracked_buffer_object(4096, BoType::CACHED_FW)
            .unwrap();
        assert_eq!(ctx.get_buffers_count(), 1);
        assert_eq!(ctx.get_allocated_size(), 4096);

        drop(bo);
        // expired weak ref still in the vector until pruned
        assert_eq!(ctx.untracked_buffers_count(), 1);
        assert_eq!(ctx.get_buffers_count(), 0);
        ctx.remove_expired_internal_buffers();
        assert_eq!(ctx.untracked_buffers_count(), 0);
    }

    // vpu_device_context.cpp:315-370 + 372-421 — scratch cache reuse and
    // prune conditions (use_count==1 -> Arc::strong_count==1).
    #[test]
    fn scratch_cache_reuse_and_prune() {
        let ctx = test_context();
        let allocated = |ctx: &VpuDeviceContext| ctx.scratch_cache_state().0 .0;

        let a = ctx.scratch_cache_acquire(4096, BoType::CACHED_FW).unwrap();
        // Released back (only the cache holds it) -> exact-size reuse.
        drop(a);
        let b = ctx.scratch_cache_acquire(4096, BoType::CACHED_FW).unwrap();
        assert_eq!(allocated(&ctx), 1); // one buffer allocated total
        drop(b);

        // Held Arc (use_count != 1) is not reusable -> a second allocation.
        let held = ctx.scratch_cache_acquire(4096, BoType::CACHED_FW).unwrap();
        let other = ctx.scratch_cache_acquire(4096, BoType::CACHED_FW).unwrap();
        assert_eq!(allocated(&ctx), 2);
        // A smaller request reuses a strictly larger free buffer (cpp:333-339).
        drop(held);
        let smaller = ctx.scratch_cache_acquire(2048, BoType::CACHED_FW).unwrap();
        assert_eq!(smaller.get_alloc_size(), 4096);
        drop(smaller);
        drop(other);

        // prune(size): removes free (strong_count==1) buffers with
        // alloc_size <= size (cpp:379-392).
        ctx.scratch_cache_prune(8192);
        assert_eq!(allocated(&ctx), 0);

        // size 0 prunes nothing (cpp:373-375).
        let c = ctx.scratch_cache_acquire(4096, BoType::CACHED_FW).unwrap();
        drop(c);
        ctx.scratch_cache_prune(0);
        assert_eq!(allocated(&ctx), 1);
        ctx.scratch_cache_prune_type(4096, BoType::CACHED_FW);
        assert_eq!(allocated(&ctx), 0);

        // preload (hpp:187-193): prune(size-1) then acquire(size).
        ctx.scratch_cache_preload(4096, BoType::CACHED_FW);
        assert_eq!(allocated(&ctx), 1);
    }

    // vpu_device_context.cpp:279-282 getPageAlignedSize
    // (DeviceContextTest.memoryMangerReturnsPageAlignedSize).
    #[test]
    fn page_aligned_size() {
        let ctx = test_context();
        assert_eq!(ctx.get_page_aligned_size(0), 0);
        assert_eq!(ctx.get_page_aligned_size(1), 4096);
        assert_eq!(ctx.get_page_aligned_size(4096), 4096);
        assert_eq!(ctx.get_page_aligned_size(4097), 8192);
    }

    // vpu_device_context.hpp:212-239 residency.
    #[test]
    fn resident_set_roundtrip() {
        let ctx = test_context();
        let bo = ctx
            .create_buffer_object(4096, BoType::CACHED_FW, Location::Internal)
            .unwrap();
        assert!(!ctx.make_buffer_resident(std::ptr::null_mut(), 8));
        assert!(ctx.make_buffer_resident(bo.get_base_pointer() as *mut c_void, 4096));
        assert!(!ctx.make_buffer_resident(bo.get_base_pointer() as *mut c_void, 4097));
        assert!(ctx.get_resident_set().contains(&bo.get_handle()));

        // freeMemAlloc evicts (evictBufferLocked, cpp:141).
        assert!(ctx.free_mem_alloc(Some(bo)));
        assert!(ctx.get_resident_set().is_empty());
    }

    // The Stage-2 trait is object-safe on the real context and the command
    // layer's shared helpers route through it (a TestContext job still
    // works alongside — no duplication of the create path).
    #[test]
    fn command_trait_object_over_real_context() {
        let ctx: Arc<dyn CommandCtxTrait> = Arc::new(test_context());
        let bo = ctx
            .create_untracked_buffer_object(4096, BoType::CACHED_FW)
            .unwrap();
        assert!(bo.get_alloc_size() >= 4096);
        assert!(ctx.get_cpu_tsc_freq_mhz() > 0);
    }

    // TestContext (command layer) and the real context must agree on the
    // untracked-create capability degradations — same shared helper.
    #[test]
    fn untracked_create_matches_shared_helper() {
        let tc = TestContext::new();
        let ctx = test_context();
        let a = tc
            .create_untracked_buffer_object(4096, BoType::CACHED_FW)
            .unwrap();
        let b = ctx
            .create_untracked_buffer_object(4096, BoType::CACHED_FW)
            .unwrap();
        assert_eq!(a.get_type(), b.get_type());
        assert_eq!(a.get_alloc_size(), b.get_alloc_size());
    }
}
