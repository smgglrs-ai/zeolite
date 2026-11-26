//! level_zero_driver/source/eventpool.{cpp,hpp} + api/ze_event.cpp (pool
//! half) — L0::EventPool (1:1).

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::l0::context::Context;
use crate::l0::event::Event;
use crate::l0::handles::*;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::{BoType, VpuBufferObject};
use crate::vpu::command::event_command::{JsmEventData, KmdEventDataType};
use crate::vpu::device_context::VpuDeviceContext;
use crate::vpu::log::LOGM_EVENT;

/// eventpool.hpp:33 struct _ze_event_pool_handle_t; EventPool.
pub struct EventPool {
    p_context: *mut Context,
    ctx: Arc<VpuDeviceContext>,
    p_event_pool: Arc<VpuBufferObject>,
    /// eventpool.cpp:77 events(desc->count) — the pool owns its events.
    events: Mutex<Vec<Option<Box<Event>>>>,
}

impl EventPool {
    /// eventpool.cpp:73-84 EventPool(Context*, desc).
    fn new_boxed(
        context: *mut Context,
        desc: &ze_event_pool_desc_t,
    ) -> Result<Box<EventPool>, ze_result_t> {
        let ctx = unsafe { (*context).get_device_context().clone() };
        let count = desc.count as usize;
        let pool = ctx.create_untracked_buffer_object(
            std::mem::size_of::<JsmEventData>() * count,
            BoType::CACHED_FW,
        );
        match pool {
            Some(p) => Ok(Box::new(EventPool {
                p_context: context,
                ctx,
                p_event_pool: p,
                events: Mutex::new((0..count).map(|_| None).collect()),
            })),
            None => {
                log_e!("Failed to allocate buffer object for event pool");
                Err(ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY)
            }
        }
    }

    /// eventpool.cpp:86-90 getEventCpuAddress.
    fn get_event_cpu_address(&self, index: u32) -> *mut KmdEventDataType {
        let base = self.p_event_pool.get_base_pointer() as *mut JsmEventData;
        unsafe { base.add(index as usize) as *mut KmdEventDataType }
    }

    /// eventpool.hpp:75 getEventBase.
    fn get_event_base(&self) -> Arc<VpuBufferObject> {
        self.p_event_pool.clone()
    }

    /// eventpool.cpp:92-131 createEvent.
    pub fn create_event(
        &self,
        desc: *const ze_event_desc_t,
        ph_event: *mut ze_event_handle_t,
    ) -> ze_result_t {
        if desc.is_null() {
            log_e!("Invalid desc pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ph_event.is_null() {
            log_e!("Invalid phEvent pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        unsafe {
            let index = (*desc).index as usize;
            let mut events = self.events.lock().unwrap();
            if index >= events.len() {
                log_e!("Index is out of bound");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            if events[index].is_some() {
                log_e!("Event from index {} is already in use", index);
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            let event_ptr = self.get_event_cpu_address(index as u32);
            // eventpool.cpp:114 getVPUAddr(cpu ptr)
            let vpu_addr = self
                .p_event_pool
                .get_vpu_addr_of(event_ptr as *const c_void);
            if vpu_addr == 0 {
                log_e!("Failed to get VPU address from cpu pointer");
                return ZE_RESULT_ERROR_UNKNOWN;
            }

            let mut event = Box::new(Event::new_pool_event(
                &self.ctx,
                event_ptr,
                self.get_event_base(),
                vpu_addr,
                self as *const EventPool as *mut EventPool,
                index as u32,
            ));
            let handle = to_handle(event.as_ref());
            event.set_handle(handle);
            events[index] = Some(event);
            *ph_event = handle;
            log_m!(LOGM_EVENT, "Event created - {:p}", handle);
        }
        ZE_RESULT_SUCCESS
    }

    /// eventpool.hpp:77 freeEvent — the C++ events[index].reset() inside
    /// the Event destroy callback (event.cpp:120-122).
    pub fn free_event(&self, index: u32) {
        let mut events = self.events.lock().unwrap();
        if (index as usize) < events.len() {
            events[index as usize] = None;
        }
    }
}

/// eventpool.cpp:23-65 EventPool::create.
pub fn event_pool_create(
    h_context: ze_context_handle_t,
    desc: *const ze_event_pool_desc_t,
    num_devices: u32,
    ph_devices: *const ze_device_handle_t,
    ph_event_pool: *mut ze_event_pool_handle_t,
) -> ze_result_t {
    if h_context.is_null() {
        log_e!("Invalid hContext pointer");
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    if desc.is_null() {
        log_e!("Invalid desc pointer");
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    if num_devices > 0 && ph_devices.is_null() {
        log_e!("Invalid number of devices");
        return ZE_RESULT_ERROR_INVALID_SIZE;
    }
    if ph_event_pool.is_null() {
        log_e!("Invalid phEventPool pointer");
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    unsafe {
        if (*desc).count == 0 {
            log_e!("Invalid descriptor count");
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }
        if (*desc).flags & ZE_EVENT_POOL_FLAG_HOST_VISIBLE == 0 {
            crate::log_w!("Missed ZE_EVENT_POOL_FLAG_HOST_VISIBLE flag in event pool descriptor");
        }
    }

    let boxed = match EventPool::new_boxed(h_context as *mut Context, unsafe { &*desc }) {
        Ok(b) => b,
        Err(e) => return e,
    };
    let handle = to_handle(boxed.as_ref());
    // context.hpp:118-121 appendObject — the context map owns the pool
    // (destroy_event_pool drops the Box on removeObject).
    let context = unsafe { &*(h_context as *mut Context) };
    context.append_object(handle, destroy_event_pool);
    unsafe { *ph_event_pool = handle };
    Box::leak(boxed);
    log_m!(LOGM_EVENT, "EventPool created - {:p}", handle);

    ZE_RESULT_SUCCESS
}

/// The context-object destructor for EventPool (eventpool.cpp:67-71
/// destroy → removeObject → unique_ptr dtor).
pub unsafe fn destroy_event_pool(ptr: *mut c_void) {
    drop(Box::from_raw(ptr as *mut EventPool));
}

/// api/ze_event.cpp:20-37 zeEventPoolCreate.
pub unsafe extern "C" fn ze_event_pool_create(
    h_context: ze_context_handle_t,
    desc: *const ze_event_pool_desc_t,
    num_devices: u32,
    ph_devices: *const ze_device_handle_t,
    ph_event_pool: *mut ze_event_pool_handle_t,
) -> ze_result_t {
    if h_context.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    event_pool_create(h_context, desc, num_devices, ph_devices, ph_event_pool)
}

/// api/ze_event.cpp:39-52 zeEventPoolDestroy.
pub unsafe extern "C" fn ze_event_pool_destroy(
    h_event_pool: ze_event_pool_handle_t,
) -> ze_result_t {
    if h_event_pool.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    let pool = from_handle::<EventPool>(h_event_pool).expect("bad event pool handle");
    // eventpool.cpp:67-71 destroy — remaining events drop with the pool.
    (*pool.p_context).remove_object(h_event_pool);
    log_m!(LOGM_EVENT, "EventPool destroyed - {:p}", h_event_pool);
    ZE_RESULT_SUCCESS
}

/// api/ze_event.cpp:54-69 zeEventCreate.
pub unsafe extern "C" fn ze_event_create(
    h_event_pool: ze_event_pool_handle_t,
    desc: *const ze_event_desc_t,
    ph_event: *mut ze_event_handle_t,
) -> ze_result_t {
    if h_event_pool.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<EventPool>(h_event_pool)
        .expect("bad event pool handle")
        .create_event(desc, ph_event)
}

/// api/ze_event.cpp:71-78 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_event_pool_get_ipc_handle(
    _h_event_pool: ze_event_pool_handle_t,
    _ph_ipc_handle: *mut c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_event.cpp:80-88 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_event_pool_open_ipc_handle(
    _h_context: ze_context_handle_t,
    _h_ipc_handle: *const c_void,
    _ph_event_pool: *mut ze_event_pool_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/ze_event.cpp:90-96 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_event_pool_close_ipc_handle(
    _h_event_pool: ze_event_pool_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

// NOTE (api/ze_event.cpp:286-293): the C++ event-pool ddi table leaves
// pfnPutIpcHandle / pfnGetContextHandle / pfnGetFlags null.
