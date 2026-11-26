//! level_zero_driver/source/ext/profiling_data.{cpp,hpp} —
//! L0::GraphProfilingPool / GraphProfilingQuery (1:1) + the
//! ze_graph_profiling_ext.h C ABI. The api entry points live in
//! api/ext/ze_graph.cpp (translated in graph.rs; the pool/query plumbing
//! functions are here, next to the objects, mirroring the C++ dispatch).
//!
//! Judgment call (ownership): the C++ pool/query destroy callbacks are
//! self-referential std::function closures (queries[index].reset() /
//! profilingPools.erase); the Rust api-level destroy functions perform the
//! same removal directly (same lifetimes: a query outlives its pool slot,
//! a pool outlives its graph map entry).

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::elf_parser::BlobContainer;
use crate::l0::compiler::{self, CompilerHwInfo};
use crate::l0::graph::Graph;
use crate::l0::handles::from_handle;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::VpuBufferObject;
use crate::vpu::command::get_fw_data_cache_align;
use crate::vpu::device_context::VpuDeviceContext;
use crate::vpu::log::LOGM_GRAPH;

// ---------------------------------------------------------------------------
// ze_graph_profiling_ext.h — the profiling-data C ABI.
// ---------------------------------------------------------------------------

pub type Handle = *mut c_void; // ze_graph_profiling_{pool,query}_handle_t

/// ze_graph_profiling_ext.h:28-34 — CURRENT = 1.0.
pub const ZE_PROFILING_DATA_EXT_VERSION_CURRENT: u32 = 0x1_0000;

/// ze_graph_profiling_ext.h:38-42.
pub const ZE_STRUCTURE_TYPE_DEVICE_PROFILING_DATA_PROPERTIES: u32 = 0x1;

/// ze_graph_profiling_ext.h:46-54 ze_graph_profiling_type_t.
pub const ZE_GRAPH_PROFILING_LAYER_LEVEL: u32 = 0x1;
pub const ZE_GRAPH_PROFILING_TASK_LEVEL: u32 = 0x2;
pub const ZE_GRAPH_PROFILING_RAW: u32 = 0x4;

#[repr(C)]
pub struct ze_device_profiling_data_properties_t {
    pub stype: u32,
    pub pNext: *mut c_void,
    pub extensionVersion: u32,
}

// ---------------------------------------------------------------------------
// profiling_data.hpp:30-56 GraphProfilingQuery.
// ---------------------------------------------------------------------------

pub struct GraphProfilingQuery {
    ctx: Arc<VpuDeviceContext>,
    size: u32,
    data: usize, // void* — the query slot inside the pool buffer
    blob: Arc<BlobContainer>,
    profiling_bo: Arc<VpuBufferObject>,
    /// The owning pool slot (profiling_data.cpp:139-145 destroyCb).
    pool: *mut GraphProfilingPool,
    index: u32,
    log_buffer: Mutex<String>,
}

impl GraphProfilingQuery {
    /// profiling_data.hpp:41-44 accessors.
    pub fn get_query_ptr(&self) -> usize {
        self.data
    }
    pub fn get_bo(&self) -> Option<Arc<VpuBufferObject>> {
        Some(self.profiling_bo.clone())
    }
    pub fn get_size(&self) -> u64 {
        self.size as u64
    }

    /// profiling_data.cpp:106-142 getData.
    pub fn get_data(&self, profiling_type: u32, p_size: *mut u32, p_data: *mut u8) -> ze_result_t {
        unsafe {
            if p_size.is_null() {
                log_e!("Invalid pSize pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            if profiling_type == ZE_GRAPH_PROFILING_LAYER_LEVEL
                || profiling_type == ZE_GRAPH_PROFILING_TASK_LEVEL
            {
                let caps = self.ctx.get_device_capabilities();
                let hw_info = CompilerHwInfo {
                    device_id: caps.device_id,
                    device_revision: caps.device_revision,
                    tile_config: caps.tile_config,
                };
                let mut log = self.log_buffer.lock().unwrap();
                return compiler::get_decoded_profiling_buffer(
                    &hw_info,
                    profiling_type,
                    self.blob.bytes(),
                    self.data as *const u8,
                    self.size as u64,
                    &mut *p_size,
                    p_data,
                    &mut log,
                );
            }

            if profiling_type != ZE_GRAPH_PROFILING_RAW {
                log_e!("Invalid profiling type");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            if *p_size == 0 || *p_size > self.size {
                *p_size = self.size;
            }
            if !p_data.is_null() {
                std::ptr::copy_nonoverlapping(self.data as *const u8, p_data, *p_size as usize);
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// profiling_data.cpp:164-190 getLogString.
    pub fn get_log_string(
        &self,
        p_size: *mut u32,
        p_profiling_log: *mut std::ffi::c_char,
    ) -> ze_result_t {
        unsafe {
            if p_size.is_null() {
                log_e!("Invalid pSize pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            let log = self.log_buffer.lock().unwrap();
            let required_size = log.len() as u32 + 1;

            if *p_size == 0 {
                *p_size = required_size;
                return ZE_RESULT_SUCCESS;
            }

            if p_profiling_log.is_null() {
                log_e!("Invalid pProfilingLog pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            let requested_size = *p_size;
            if requested_size < required_size {
                std::ptr::copy_nonoverlapping(
                    log.as_ptr(),
                    p_profiling_log as *mut u8,
                    requested_size as usize - 1,
                );
                *p_profiling_log.add(requested_size as usize - 1) = 0;
                *p_size = requested_size;
                return ZE_RESULT_SUCCESS;
            }

            std::ptr::copy_nonoverlapping(
                log.as_ptr(),
                p_profiling_log as *mut u8,
                required_size as usize,
            );
            *p_size = required_size;
            // Clear the log after successful full retrieval.
            drop(log);
            self.log_buffer.lock().unwrap().clear();
            ZE_RESULT_SUCCESS
        }
    }
}

// ---------------------------------------------------------------------------
// profiling_data.hpp:60-89 GraphProfilingPool.
// ---------------------------------------------------------------------------

pub struct GraphProfilingPool {
    ctx: Arc<VpuDeviceContext>,
    query_size: u32,
    pool_buffer: Arc<VpuBufferObject>,
    blob: Arc<BlobContainer>,
    queries: Mutex<Vec<Option<Box<GraphProfilingQuery>>>>,
    graph: *mut Graph,
}

impl GraphProfilingPool {
    /// profiling_data.cpp:22-38 — L0_THROW_WHENs become the Err results.
    pub fn new(
        size: u32,
        count: u32,
        ctx: Arc<VpuDeviceContext>,
        blob: Arc<BlobContainer>,
        profiling_memory: Arc<VpuBufferObject>,
        graph: *mut Graph,
    ) -> Result<Box<GraphProfilingPool>, ze_result_t> {
        let alloc_size = profiling_memory.get_alloc_size();
        if get_fw_data_cache_align(size as usize) * count as usize > alloc_size {
            log_e!("Buffer object for profiling pool too small");
            return Err(ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY);
        }
        unsafe {
            std::ptr::write_bytes(
                profiling_memory.get_base_pointer() as *mut u8,
                0,
                alloc_size,
            );
        }
        Ok(Box::new(GraphProfilingPool {
            ctx,
            query_size: size,
            pool_buffer: profiling_memory,
            blob,
            queries: Mutex::new((0..count).map(|_| None).collect()),
            graph,
        }))
    }

    /// profiling_data.cpp:56-104 createProfilingQuery.
    pub fn create_profiling_query(
        &self,
        index: u32,
        ph_profiling_query: *mut Handle,
    ) -> ze_result_t {
        let mut queries = self.queries.lock().unwrap();
        if index as usize >= queries.len() {
            log_e!(
                "Index {} is greater than pool size {}",
                index,
                queries.len()
            );
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        unsafe {
            if ph_profiling_query.is_null() {
                log_e!("Invalid phProfilingQuery pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
        }
        if queries[index as usize].is_some() {
            log_e!("Index {} is occupied by GraphProfilingQuery", index);
            return ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE;
        }

        let base = self.pool_buffer.get_base_pointer() as usize;
        let data_ptr = base + index as usize * get_fw_data_cache_align(self.query_size as usize);
        let query = Box::new(GraphProfilingQuery {
            ctx: self.ctx.clone(),
            size: self.query_size,
            data: data_ptr,
            blob: self.blob.clone(),
            profiling_bo: self.pool_buffer.clone(),
            pool: self as *const GraphProfilingPool as *mut GraphProfilingPool,
            index,
            log_buffer: Mutex::new(String::new()),
        });
        let handle = query.as_ref() as *const GraphProfilingQuery as *mut c_void;
        queries[index as usize] = Some(query);
        unsafe { *ph_profiling_query = handle };
        log_m!(LOGM_GRAPH, "GraphProfilingQuery created - {:p}", handle);
        ZE_RESULT_SUCCESS
    }

    /// profiling_data.cpp:150-163 destroy — queries must all be released.
    pub fn destroy(this: *mut GraphProfilingPool) -> ze_result_t {
        unsafe {
            let graph = (*this).graph;
            {
                let queries = (*this).queries.lock().unwrap();
                for (i, q) in queries.iter().enumerate() {
                    if let Some(q) = q {
                        log_e!(
                            "GraphProfilingQuery object ({:p}) at index ({}) has not been destroyed",
                            q.as_ref() as *const GraphProfilingQuery as *const c_void, i
                        );
                        return ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE;
                    }
                }
            }
            // destroyCb(this) → profilingPools.erase (graph.cpp:528).
            if !graph.is_null() {
                (*graph).remove_profiling_pool(this as usize);
            }
            log_m!(LOGM_GRAPH, "GraphProfilingPool destroyed - {:p}", this);
        }
        ZE_RESULT_SUCCESS
    }
}

// ---------------------------------------------------------------------------
// The api-level plumbing (entry points in graph.rs, bodies here — the
// ze_graph.cpp dispatch table calls these same paths).
// ---------------------------------------------------------------------------

/// api/ext/ze_graph.cpp:889-904 zeGraphProfilingPoolDestroy body.
pub fn pool_destroy(h_profiling_pool: Handle) -> ze_result_t {
    if h_profiling_pool.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    GraphProfilingPool::destroy(h_profiling_pool as *mut GraphProfilingPool)
}

/// api/ext/ze_graph.cpp:906-925 zeGraphProfilingQueryCreate body.
pub fn pool_create_query(
    h_profiling_pool: Handle,
    index: u32,
    ph_profiling_query: *mut Handle,
) -> ze_result_t {
    unsafe {
        from_handle::<GraphProfilingPool>(h_profiling_pool)
            .expect("bad profiling pool handle")
            .create_profiling_query(index, ph_profiling_query)
    }
}

/// api/ext/ze_graph.cpp:927-942 zeGraphProfilingQueryDestroy body —
/// destroyCb() → queries[index].reset() (profiling_data.cpp:139-145).
pub fn query_destroy(h_profiling_query: Handle) -> ze_result_t {
    if h_profiling_query.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    unsafe {
        // Read the owning slot first, then drop the Box outside the borrow.
        let q = from_handle::<GraphProfilingQuery>(h_profiling_query).unwrap();
        let pool = q.pool;
        let index = q.index;
        let mut queries = (*pool).queries.lock().unwrap();
        let boxed = queries[index as usize].take();
        drop(queries);
        drop(boxed);
        log_m!(
            LOGM_GRAPH,
            "GraphProfilingQuery destroyed - {:p}",
            h_profiling_query
        );
    }
    ZE_RESULT_SUCCESS
}

/// api/ext/ze_graph.cpp:944-964 zeGraphProfilingQueryGetData body.
pub fn query_get_data(
    h_profiling_query: Handle,
    type_: u32,
    p_size: *mut u32,
    p_data: *mut u8,
) -> ze_result_t {
    unsafe {
        from_handle::<GraphProfilingQuery>(h_profiling_query)
            .expect("bad profiling query handle")
            .get_data(type_, p_size, p_data)
    }
}

/// api/ext/ze_graph.cpp:1008-1027 zeGraphProfilingLogGetString body.
pub fn query_get_log_string(
    h_profiling_query: Handle,
    p_size: *mut u32,
    p_profiling_log: *mut std::ffi::c_char,
) -> ze_result_t {
    unsafe {
        from_handle::<GraphProfilingQuery>(h_profiling_query)
            .expect("bad profiling query handle")
            .get_log_string(p_size, p_profiling_log)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiling_ext_layout_pins() {
        // ze_graph_profiling_ext.h:122-128.
        assert_eq!(
            std::mem::size_of::<ze_device_profiling_data_properties_t>(),
            24
        );
        assert_eq!(
            std::mem::offset_of!(ze_device_profiling_data_properties_t, extensionVersion),
            16
        );
        // Enum pins.
        assert_eq!(ZE_GRAPH_PROFILING_LAYER_LEVEL, 0x1);
        assert_eq!(ZE_GRAPH_PROFILING_TASK_LEVEL, 0x2);
        assert_eq!(ZE_GRAPH_PROFILING_RAW, 0x4);
        assert_eq!(ZE_PROFILING_DATA_EXT_VERSION_CURRENT, 0x1_0000);
    }
}
