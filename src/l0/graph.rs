//! level_zero_driver/source/ext/graph.{cpp,hpp} + api/ext/ze_graph.cpp —
//! L0::Graph / GraphBuildLog / QueryNetwork (query_network.cpp) and the
//! graph-extension entry points (1:1). The blob pipeline below the Graph
//! (ElfParser / HostParsedInference / VPUInferenceExecute) is the Stage-4/5
//! translation in elf_parser.rs; this file is the L0 object layer the C++
//! puts around it.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::{Arc, Mutex};

use crate::elf_parser::{
    BlobContainer, ElfParser, ElfParserError, GraphArgumentProperties, HostParsedInferenceFactory,
    ZeGraphArgumentMetadata, ZeGraphArgumentType,
};
use crate::l0::cmdlist::CommandList;
use crate::l0::compiler::{self, CompilerHwInfo};
use crate::l0::context::Context;
use crate::l0::device::Device;
use crate::l0::disk_cache::DiskCache;
use crate::l0::driver::get_instance;
use crate::l0::handles::*;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::BoType;
use crate::vpu::command::get_fw_data_cache_align;
use crate::vpu::command::inference_execute::GraphProfilingQuery as CmdGraphProfilingQuery;
use crate::vpu::device_context::VpuDeviceContext;
use crate::vpu::log::LOGM_GRAPH;
use crate::vpu::os_interface::OsInterface;
use crate::vpux_hpi;

// ---------------------------------------------------------------------------
// ze_graph_ext.h — the graph-extension C ABI (layouts pinned in tests).
// ---------------------------------------------------------------------------

pub type ze_graph_handle_t = *mut c_void;
pub type ze_graph_build_log_handle_t = *mut c_void;
pub type ze_graph_query_network_handle_t = *mut c_void;

/// ze_graph_ext.h:31-58 — CURRENT = 1.21 (matches the npu-extensions
/// header and the 7a extension list).
pub const ZE_GRAPH_EXT_VERSION_CURRENT: u32 = 0x1_0015;

/// ze_graph_ext.h:62-68 ze_graph_format_t.
pub type ze_graph_format_t = u32;
pub const ZE_GRAPH_FORMAT_NATIVE: ze_graph_format_t = 0x1;
pub const ZE_GRAPH_FORMAT_NGRAPH_LITE: ze_graph_format_t = 0x2;

/// ze_graph_ext.h:81-110 ze_structure_type_graph_ext_t.
pub type ze_structure_type_graph_ext_t = u32;
pub const ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES: ze_structure_type_graph_ext_t = 0x1;
pub const ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES_2: ze_structure_type_graph_ext_t = 0xF;
pub const ZE_STRUCTURE_TYPE_GRAPH_DESC: ze_structure_type_graph_ext_t = 0x2;
pub const ZE_STRUCTURE_TYPE_GRAPH_DESC_2: ze_structure_type_graph_ext_t = 0xE;
pub const ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES: ze_structure_type_graph_ext_t = 0x3;
pub const ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2: ze_structure_type_graph_ext_t = 0x10;
pub const ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_3: ze_structure_type_graph_ext_t = 0x11;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES: ze_structure_type_graph_ext_t = 0x4;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_2: ze_structure_type_graph_ext_t = 0xC;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3: ze_structure_type_graph_ext_t = 0xD;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4: ze_structure_type_graph_ext_t = 0x12;
pub const ZE_STRUCTURE_TYPE_GRAPH_ACTIVATION_KERNEL: ze_structure_type_graph_ext_t = 0x5;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA: ze_structure_type_graph_ext_t = 0x6;
pub const ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH: ze_structure_type_graph_ext_t = 0x8;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES: ze_structure_type_graph_ext_t = 0x9;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_TENSOR: ze_structure_type_graph_ext_t = 0xA;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES: ze_structure_type_graph_ext_t = 0xB;
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_SIZE: ze_structure_type_graph_ext_t = 0x13;

/// ze_graph_ext.h:250-255.
pub const ZE_MAX_GRAPH_ARGUMENT_NAME: usize = 256;
pub const ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE: usize = 5;
pub const ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8: usize = 8;
pub const ZE_MAX_GRAPH_TENSOR_NAMES_SIZE: usize = 32;
pub const ZE_MAX_GRAPH_TENSOR_REF_DIMS: usize = 8;

/// ze_graph_ext.h:529-544 ze_graph_flags_t.
pub type ze_graph_flags_t = u32;
pub const ZE_GRAPH_FLAG_DISABLE_CACHING: ze_graph_flags_t = 1 << 0;
pub const ZE_GRAPH_FLAG_ENABLE_PROFILING: ze_graph_flags_t = 1 << 1;
pub const ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT: ze_graph_flags_t = 1 << 2;
pub const ZE_GRAPH_FLAG_SECURE_COMPILE: ze_graph_flags_t = 1 << 3;
pub const ZE_GRAPH_FLAG_OPTIMIZE_FOR_DYNAMIC_SHAPES: ze_graph_flags_t = 1 << 4;

/// ze_graph_ext.h:762-771 ze_graph_properties_flag_t.
pub const ZE_GRAPH_PROPERTIES_FLAG_LOADED_FROM_CACHE: u32 = 1 << 0;
pub const ZE_GRAPH_PROPERTIES_FLAG_COMPILED: u32 = 1 << 1;
pub const ZE_GRAPH_PROPERTIES_FLAG_PRE_COMPILED: u32 = 1 << 2;
pub const ZE_GRAPH_PROPERTIES_FLAG_NO_STANDARD_ALLOCATION: u32 = 1 << 3;
pub const ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED: u32 = 1 << 4;

/// ze_graph_ext.h:894-901 ze_graph_argument_name_type_t.
pub type ze_graph_argument_name_type_t = u32;
pub const ZE_GRAPH_ARGUMENT_NAME: ze_graph_argument_name_type_t = 0x01;
pub const ZE_GRAPH_ARGUMENT_DEBUG_FRIENDLY_NAME: ze_graph_argument_name_type_t = 0x02;
pub const ZE_GRAPH_ARGUMENT_ASSOCIATED_TENSOR_NAMES: ze_graph_argument_name_type_t = 0x03;

/// ze_graph_ext.h:660-666 ze_graph_init_stage_t.
pub const ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE: u32 = 0x1;
pub const ZE_GRAPH_STAGE_INITIALIZE: u32 = 0x2;

/// ze_graph_ext.h:585-593 ze_graph_memory_query_type_t.
pub const ZE_GRAPH_QUERY_MEMORY_DDR: u32 = 0x01;
pub const ZE_GRAPH_QUERY_MEMORY_DRIVER_CACHE: u32 = 0x02;
pub const ZE_GRAPH_QUERY_MEMORY_PROGRAM_CACHE: u32 = 0x03;

/// ze_graph_ext.h:704-711 ze_npu_options_type_t.
pub const ZE_NPU_COMPILER_OPTIONS: u32 = 0x1;
pub const ZE_NPU_DRIVER_OPTIONS: u32 = 0x2;

/// ze_device_compiler_info_t (ze_api.h 1.18:17810-17820) — shared constants
/// in types.rs; the values the driver switches on.
use crate::l0::types::{
    ZE_DEVICE_COMPILER_INFO_COMPILER_OPTIONS, ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS,
    ZE_DEVICE_COMPILER_INFO_SPIRV_CAPABILITIES,
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_graph_compiler_version_info_t {
    pub major: u16,
    pub minor: u16,
}

#[repr(C)]
pub struct ze_graph_desc_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub format: ze_graph_format_t,
    pub inputSize: usize,
    pub pInput: *const u8,
    pub pBuildFlags: *const c_char,
}

#[repr(C)]
pub struct ze_graph_desc_2_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub format: ze_graph_format_t,
    pub inputSize: usize,
    pub pInput: *const u8,
    pub pBuildFlags: *const c_char,
    pub flags: ze_graph_flags_t,
}

#[repr(C)]
pub struct ze_graph_properties_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub numGraphArgs: u32,
}

#[repr(C)]
pub struct ze_graph_properties_2_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub numGraphArgs: u32,
    pub initStageRequired: u32,
}

#[repr(C)]
pub struct ze_graph_properties_3_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub numGraphArgs: u32,
    pub initStageRequired: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct ze_graph_argument_properties_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub name: [c_char; ZE_MAX_GRAPH_ARGUMENT_NAME],
    pub type_: u32,
    pub dims: [u32; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE],
    pub networkPrecision: u32,
    pub networkLayout: u32,
    pub devicePrecision: u32,
    pub deviceLayout: u32,
}

#[repr(C)]
pub struct ze_graph_argument_properties_2_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub name: [c_char; ZE_MAX_GRAPH_ARGUMENT_NAME],
    pub type_: u32,
    pub dims: [u32; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE],
    pub networkPrecision: u32,
    pub networkLayout: u32,
    pub devicePrecision: u32,
    pub deviceLayout: u32,
    pub quantReverseScale: f32,
    pub quantZeroPoint: u8,
}

#[repr(C)]
pub struct ze_graph_argument_properties_3_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub name: [c_char; ZE_MAX_GRAPH_ARGUMENT_NAME],
    pub type_: u32,
    pub dims: [u32; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE],
    pub networkPrecision: u32,
    pub networkLayout: u32,
    pub devicePrecision: u32,
    pub deviceLayout: u32,
    pub quantReverseScale: f32,
    pub quantZeroPoint: u8,
    pub dims_count: u32,
    pub debug_friendly_name: [c_char; ZE_MAX_GRAPH_ARGUMENT_NAME],
    pub associated_tensor_names:
        [[c_char; ZE_MAX_GRAPH_ARGUMENT_NAME]; ZE_MAX_GRAPH_TENSOR_NAMES_SIZE],
    pub associated_tensor_names_count: u32,
}

#[repr(C)]
pub struct ze_graph_argument_properties_4_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub type_: u32,
    pub precision: u32,
    pub layout: u32,
    pub dims: [u32; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8],
}

#[repr(C)]
pub struct ze_graph_argument_metadata_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub type_: u32,
    pub friendly_name: [c_char; ZE_MAX_GRAPH_ARGUMENT_NAME],
    pub data_type: u32,
    pub shape: [u64; ZE_MAX_GRAPH_TENSOR_REF_DIMS],
    pub shape_size: u32,
    pub tensor_names: [[c_char; ZE_MAX_GRAPH_ARGUMENT_NAME]; ZE_MAX_GRAPH_TENSOR_NAMES_SIZE],
    pub tensor_names_count: u32,
    pub input_name: [c_char; ZE_MAX_GRAPH_ARGUMENT_NAME],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_graph_input_hash_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub hash: u64,
}

#[repr(C)]
pub struct ze_graph_argument_property_strides_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub supportsDynamicStrides: bool,
}

#[repr(C)]
pub struct ze_graph_argument_value_tensor_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub pTensor: *const c_void,
}

#[repr(C)]
pub struct ze_graph_argument_value_strides_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub userStrides: [u32; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE],
}

#[repr(C)]
pub struct ze_graph_memory_query_t {
    pub total: u64,
    pub allocated: u64,
}

#[repr(C)]
pub struct ze_device_graph_properties_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub graphExtensionVersion: u32,
    pub compilerVersion: ze_graph_compiler_version_info_t,
    pub graphFormatsSupported: ze_graph_format_t,
    pub maxOVOpsetVersionSupported: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_graph_version_info_t {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

#[repr(C)]
pub struct ze_device_graph_properties_2_t {
    pub stype: ze_structure_type_graph_ext_t,
    pub pNext: *mut c_void,
    pub graphExtensionVersion: u32,
    pub compilerVersion: ze_graph_compiler_version_info_t,
    pub graphFormatsSupported: ze_graph_format_t,
    pub maxOVOpsetVersionSupported: u32,
    pub elfVersion: ze_graph_version_info_t,
    pub runtimeVersion: ze_graph_version_info_t,
}

// ---------------------------------------------------------------------------
// graph.cpp:48-54 — the per-thread last-fail-log.
// ---------------------------------------------------------------------------

thread_local! {
    static LAST_FAIL_LOG: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

fn with_last_fail_log<R>(f: impl FnOnce(&mut String) -> R) -> R {
    LAST_FAIL_LOG.with(|l| f(&mut l.borrow_mut()))
}

/// graph.cpp:51-54 getLastFailLog (exposed for zeGraphBuildLogGetString).
pub fn get_last_fail_log<R>(f: impl FnOnce(&mut String) -> R) -> R {
    with_last_fail_log(f)
}

// ---------------------------------------------------------------------------
// graph.hpp:41-55 GraphBuildLog.
// ---------------------------------------------------------------------------

pub struct GraphBuildLog {
    p_context: *mut Context,
    log: Mutex<String>,
}

impl GraphBuildLog {
    /// graph.cpp:56-57.
    pub fn new_boxed(p_context: *mut Context) -> Box<GraphBuildLog> {
        Box::new(GraphBuildLog {
            p_context,
            log: Mutex::new(String::new()),
        })
    }

    pub fn get_buffer(&self) -> &Mutex<String> {
        &self.log
    }

    /// graph.cpp:59-72 getLogString.
    pub fn get_log_string(&self, p_size: *mut u32, p_build_log: *mut c_char) -> ze_result_t {
        unsafe {
            if p_size.is_null() {
                log_e!("Input size pointer is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            let log = self.log.lock().unwrap();
            if p_build_log.is_null() {
                *p_size = log.len() as u32 + 1;
                return ZE_RESULT_SUCCESS;
            }
            *p_size = (*p_size).min(log.len() as u32 + 1);
            std::ptr::copy_nonoverlapping(log.as_ptr(), p_build_log as *mut u8, *p_size as usize);
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:74-77 destroy — the context object map drops the Box.
    pub fn destroy(&mut self) -> ze_result_t {
        unsafe { (*self.p_context).remove_object(self as *mut _ as *mut c_void) };
        ZE_RESULT_SUCCESS
    }
}

// ---------------------------------------------------------------------------
// graph.hpp:74-179 Graph.
// ---------------------------------------------------------------------------

/// graph.hpp:169 ArgumentStridesMap (shared with the command layer).
pub use crate::vpu::command::command::ArgumentStridesMap;

pub struct Graph {
    p_context: *mut Context,
    ctx: Arc<VpuDeviceContext>,
    desc: ze_graph_desc_2_t,
    build_flags: String,
    blob: Option<Arc<BlobContainer>>,
    prop_flags: u32,

    input_args: Vec<usize>,
    output_args: Vec<usize>,
    input_strides: ArgumentStridesMap,
    output_strides: ArgumentStridesMap,

    argument_properties: Vec<GraphArgumentProperties>,
    argument_metadata: Vec<ZeGraphArgumentMetadata>,
    profiling_output_size: u32,

    parser: Option<Arc<ElfParser>>,
    profiling_pools: Mutex<HashMap<usize, Box<crate::l0::profiling_data::GraphProfilingPool>>>,
}

/// elf_parser.cpp:144-152 toVersion<ze_graph_version_info_t>.
fn to_graph_version_info(ver: u64) -> ze_graph_version_info_t {
    ze_graph_version_info_t {
        major: ((ver >> 16) & 0xffff) as u32,
        minor: (ver & 0xffff) as u32,
        patch: 0,
    }
}

/// The ElfParserError → ze_result_t mapping for the L0_THROW_WHEN sites
/// (the C++ throws DriverError(result); the Rust parse path returns
/// ElfParserError).
fn elf_err_result(err: &ElfParserError) -> ze_result_t {
    use crate::elf_parser::ElfParserErrorKind::*;
    use crate::elf_parser::ZeResult as Z;
    match err.kind {
        Ze(Z::Success) => ZE_RESULT_SUCCESS,
        Ze(Z::ErrorUnknown) => ZE_RESULT_ERROR_UNKNOWN,
        Ze(Z::ErrorInvalidSize) => ZE_RESULT_ERROR_INVALID_SIZE,
        Ze(Z::ErrorInvalidNullPointer) => ZE_RESULT_ERROR_INVALID_NULL_POINTER,
        Ze(Z::ErrorInvalidArgument) => ZE_RESULT_ERROR_INVALID_ARGUMENT,
        Ze(Z::ErrorInvalidNativeBinary) => ZE_RESULT_ERROR_INVALID_NATIVE_BINARY,
        Ze(Z::ErrorOutOfHostMemory) => ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY,
        Alloc => ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY,
        Access | Compatibility => ZE_RESULT_ERROR_INVALID_NATIVE_BINARY,
        Runtime | Logic | Reloc => ZE_RESULT_ERROR_UNKNOWN,
    }
}

impl Graph {
    /// graph.cpp:79-88 — the constructor runs initialize().
    unsafe fn new_boxed(
        p_context: *mut Context,
        vpu_device: &crate::vpu::device::VpuDevice,
        desc: *const ze_graph_desc_2_t,
        log: &mut String,
    ) -> Result<Box<Graph>, ze_result_t> {
        let desc = unsafe { std::ptr::read(desc) };
        let build_flags = unsafe {
            if desc.pBuildFlags.is_null() {
                String::new()
            } else {
                CStr::from_ptr(desc.pBuildFlags)
                    .to_string_lossy()
                    .into_owned()
            }
        };
        let ctx = unsafe { (*p_context).get_device_context().clone() };
        let mut graph = Box::new(Graph {
            p_context,
            ctx,
            desc,
            build_flags,
            blob: None,
            prop_flags: 0,
            input_args: Vec::new(),
            output_args: Vec::new(),
            input_strides: ArgumentStridesMap::new(),
            output_strides: ArgumentStridesMap::new(),
            argument_properties: Vec::new(),
            argument_metadata: Vec::new(),
            profiling_output_size: 0,
            parser: None,
            profiling_pools: Mutex::new(HashMap::new()),
        });
        graph.initialize(vpu_device, log)?;
        Ok(graph)
    }

    /// graph.cpp:90-132 Graph::create.
    pub unsafe fn create(
        h_context: ze_context_handle_t,
        h_device: ze_device_handle_t,
        p_desc: *const ze_graph_desc_2_t,
        ph_graph: *mut ze_graph_handle_t,
        ph_graph_build_log: *mut ze_graph_build_log_handle_t,
    ) -> ze_result_t {
        unsafe {
            if p_desc.is_null() {
                log_e!("Invalid graph descriptor");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if ph_graph.is_null() {
                log_e!("Invalid graph pointer to handle");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            let context = match from_handle::<Context>(h_context) {
                Some(c) => c,
                None => {
                    log_e!("Device Context failed to be retrieved");
                    return ZE_RESULT_ERROR_UNINITIALIZED;
                }
            };

            // graph.cpp:110-117 — the shared log buffer (the Graph ctor and
            // the compiler append into the same object the user may hold).
            with_last_fail_log(|l| l.clear());
            let log_object = GraphBuildLog::new_boxed(h_context as *mut Context);
            let log_buffer: *const Mutex<String> = log_object.get_buffer();
            let handed_to_user = !ph_graph_build_log.is_null();
            if handed_to_user {
                *ph_graph_build_log = to_handle(log_object.as_ref());
                context.append_object(
                    to_handle(log_object.as_ref()),
                    drop_box_object::<GraphBuildLog>,
                );
                std::mem::forget(log_object); // owned by the context map
            }

            let device = from_handle::<Device>(h_device).expect("bad device handle");
            let vpu_device = match device.get_vpu_device() {
                Some(v) => v,
                None => return ZE_RESULT_ERROR_DEVICE_LOST,
            };

            // graph.cpp:118-130 — the ctor runs initialize(); on
            // DriverError lastFailLog = logBuffer.
            let mut log = String::new();
            let result =
                match Graph::new_boxed(h_context as *mut Context, vpu_device, p_desc, &mut log) {
                    Ok(graph) => {
                        *ph_graph = to_handle(graph.as_ref());
                        context.append_object(to_handle(graph.as_ref()), drop_box_object::<Graph>);
                        std::mem::forget(graph);
                        log_m!(LOGM_GRAPH, "Graph created - {:p}", *ph_graph);
                        ZE_RESULT_SUCCESS
                    }
                    Err(result) => result,
                };

            if handed_to_user {
                (*log_buffer).lock().unwrap().push_str(&log);
            }
            if result != ZE_RESULT_SUCCESS {
                with_last_fail_log(|l| *l = log);
            }
            result
        }
    }

    /// graph.cpp:134-138 destroy — the context object map drops the Box.
    pub fn destroy(&mut self) -> ze_result_t {
        unsafe { (*self.p_context).remove_object(self as *mut _ as *mut c_void) };
        log_m!(
            LOGM_GRAPH,
            "Graph destroyed - {:p}",
            self as *const Graph as *mut c_void
        );
        ZE_RESULT_SUCCESS
    }

    /// graph.cpp:140-159 getNativeBinary.
    pub fn get_native_binary(
        &self,
        p_size: *mut usize,
        p_graph_native_binary: *mut u8,
    ) -> ze_result_t {
        unsafe {
            if p_size.is_null() {
                log_e!("Input size pointer is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            let blob = match &self.blob {
                Some(b) if b.size() > 0 => b,
                _ => {
                    log_e!("Native binary does not exist for Graph");
                    return ZE_RESULT_ERROR_UNINITIALIZED;
                }
            };
            if *p_size == 0 || *p_size > blob.size() {
                *p_size = blob.size();
            }
            if !p_graph_native_binary.is_null() {
                std::ptr::copy_nonoverlapping(
                    blob.ptr() as *const u8,
                    p_graph_native_binary,
                    *p_size,
                );
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:161-166 getNativeBinary2.
    pub fn get_native_binary2(
        &self,
        p_size: *mut usize,
        p_graph_native_binary: *mut *const u8,
    ) -> ze_result_t {
        let blob = self.blob.as_ref().expect("blob");
        unsafe {
            *p_size = blob.size();
            *p_graph_native_binary = blob.ptr() as *const u8;
        }
        ZE_RESULT_SUCCESS
    }

    /// graph.cpp:168-184 setArgumentValue.
    pub fn set_argument_value(
        &mut self,
        arg_index: u32,
        p_arg_value: *const c_void,
    ) -> ze_result_t {
        if p_arg_value.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if arg_index as usize >= self.argument_properties.len() {
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        if (arg_index as usize) < self.input_args.len() {
            self.input_args[arg_index as usize] = p_arg_value as usize;
            self.input_strides.remove(&arg_index);
        } else {
            let idx = arg_index as usize - self.input_args.len();
            self.output_args[idx] = p_arg_value as usize;
            self.output_strides.remove(&(idx as u32));
        }
        ZE_RESULT_SUCCESS
    }

    /// graph.cpp:186-221 gatherArgumentValues (the pNext walker body).
    fn gather_argument_values(
        graph: &mut Graph,
        p_next: *const c_void,
        arg_index: usize,
    ) -> Option<*const c_void> {
        unsafe {
            let stype = *(p_next as *const u32);
            match stype {
                ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_TENSOR => {
                    let value = &*(p_next as *const ze_graph_argument_value_tensor_t);
                    let num_inputs = graph.input_args.len();
                    if arg_index < num_inputs {
                        graph.input_args[arg_index] = value.pTensor as usize;
                    } else {
                        graph.output_args[arg_index - num_inputs] = value.pTensor as usize;
                    }
                    Some(value.pNext)
                }
                ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES => {
                    if !graph.argument_properties[arg_index].supports_dynamic_strides {
                        log_e!("Argument {} doesn't support dynamic strides", arg_index);
                        return None;
                    }
                    let value = &*(p_next as *const ze_graph_argument_value_strides_t);
                    let num_inputs = graph.input_args.len();
                    let (map, key) = if arg_index < num_inputs {
                        (&mut graph.input_strides, arg_index as u32)
                    } else {
                        (&mut graph.output_strides, (arg_index - num_inputs) as u32)
                    };
                    let mut strides = map
                        .get(&key)
                        .copied()
                        .unwrap_or([0; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE]);
                    for i in 0..strides.len() {
                        strides[i] = value.userStrides[i];
                    }
                    map.insert(key, strides);
                    Some(value.pNext)
                }
                _ => {
                    log_e!(
                        "Invalid structure type ({:#x}) for zeGraphSetArgumentValue2",
                        stype
                    );
                    None
                }
            }
        }
    }

    /// graph.cpp:223-241 setArgumentValue2.
    pub fn set_argument_value2(
        &mut self,
        arg_index: u32,
        p_arg_value: *const c_void,
    ) -> ze_result_t {
        if p_arg_value.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if arg_index as usize >= self.argument_properties.len() {
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        let num_inputs = self.input_args.len();
        if (arg_index as usize) < num_inputs {
            self.input_strides.remove(&arg_index);
        } else {
            self.output_strides
                .remove(&((arg_index as usize - num_inputs) as u32));
        }

        // handleNestedStructs(pArgValue, gatherArgumentValues, ...)
        // (nested_structs_handler.hpp walks starting at the node itself —
        // the C++ passes pArgValue, whose stype is not checked, only the
        // chain from it; here the first node IS the first chain entry).
        let mut p_next = p_arg_value;
        loop {
            if p_next.is_null() {
                break;
            }
            match Graph::gather_argument_values(self, p_next, arg_index as usize) {
                Some(next) => p_next = next,
                None => return ZE_RESULT_ERROR_INVALID_ARGUMENT,
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// graph.cpp:243-251 getProperties.
    pub fn get_properties(&self, p: *mut ze_graph_properties_t) -> ze_result_t {
        unsafe { (*p).numGraphArgs = self.argument_properties.len() as u32 };
        ZE_RESULT_SUCCESS
    }

    /// graph.cpp:253-258 getProperties2.
    pub fn get_properties2(&self, p: *mut ze_graph_properties_2_t) -> ze_result_t {
        unsafe {
            (*p).numGraphArgs = self.argument_properties.len() as u32;
            (*p).initStageRequired = ZE_GRAPH_STAGE_INITIALIZE;
        }
        ZE_RESULT_SUCCESS
    }

    /// graph.cpp:260-265 getProperties3.
    pub fn get_properties3(&self, p: *mut ze_graph_properties_3_t) -> ze_result_t {
        unsafe {
            (*p).numGraphArgs = self.argument_properties.len() as u32;
            (*p).initStageRequired = ZE_GRAPH_STAGE_INITIALIZE;
            (*p).flags = self.prop_flags;
        }
        ZE_RESULT_SUCCESS
    }

    /// graph.cpp:267-283 gatherArgumentProperties (the pNext walker body).
    fn gather_argument_properties(
        graph: &Graph,
        p_next: *mut c_void,
        arg_index: usize,
    ) -> Option<*mut c_void> {
        unsafe {
            let stype = *(p_next as *const u32);
            match stype {
                ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES => {
                    let prop = &mut *(p_next as *mut ze_graph_argument_property_strides_t);
                    prop.supportsDynamicStrides =
                        graph.argument_properties[arg_index].supports_dynamic_strides;
                    Some(prop.pNext)
                }
                _ => {
                    log_e!(
                        "Invalid structure type ({:#x}) for zeGraphGetArgumentProperties",
                        stype
                    );
                    None
                }
            }
        }
    }

    fn fill_common_arg_props(
        props: &GraphArgumentProperties,
        out_name: &mut [c_char; ZE_MAX_GRAPH_ARGUMENT_NAME],
        out_type: &mut u32,
        out_dims: &mut [u32; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE],
        out_np: &mut u32,
        out_nl: &mut u32,
        out_dp: &mut u32,
        out_dl: &mut u32,
    ) {
        for (d, s) in out_name.iter_mut().zip(props.name.iter()) {
            *d = *s as c_char;
        }
        *out_type = props.type_ as u32;
        out_dims.copy_from_slice(&props.dims[..ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE]);
        *out_np = props.network_precision.to_wire();
        *out_nl = props.network_layout.to_wire();
        *out_dp = props.device_precision.to_wire();
        *out_dl = props.device_layout.to_wire();
    }

    /// graph.cpp:285-314 getArgumentProperties.
    pub fn get_argument_properties(
        &self,
        arg_index: u32,
        p: *mut ze_graph_argument_properties_t,
    ) -> ze_result_t {
        unsafe {
            if p.is_null() {
                log_e!("Invalid pointer for argument properties");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if arg_index as usize >= self.argument_properties.len() {
                log_e!(
                    "Invalid index (idx ({}) >= size ({}))",
                    arg_index,
                    self.argument_properties.len()
                );
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            let props = &self.argument_properties[arg_index as usize];
            Self::fill_common_arg_props(
                props,
                &mut (*p).name,
                &mut (*p).type_,
                &mut (*p).dims,
                &mut (*p).networkPrecision,
                &mut (*p).networkLayout,
                &mut (*p).devicePrecision,
                &mut (*p).deviceLayout,
            );

            if (*p).stype == ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES {
                if !self.walk_arg_props_chain((*p).pNext, arg_index as usize) {
                    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
                }
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:316-347 getArgumentProperties2.
    pub fn get_argument_properties2(
        &self,
        arg_index: u32,
        p: *mut ze_graph_argument_properties_2_t,
    ) -> ze_result_t {
        unsafe {
            if p.is_null() {
                log_e!("Invalid pointer for argument properties");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if arg_index as usize >= self.argument_properties.len() {
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            let props = &self.argument_properties[arg_index as usize];
            Self::fill_common_arg_props(
                props,
                &mut (*p).name,
                &mut (*p).type_,
                &mut (*p).dims,
                &mut (*p).networkPrecision,
                &mut (*p).networkLayout,
                &mut (*p).devicePrecision,
                &mut (*p).deviceLayout,
            );
            (*p).quantReverseScale = props.quant_reverse_scale;
            (*p).quantZeroPoint = props.quant_zero_point;

            if (*p).stype == ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_2 {
                if !self.walk_arg_props_chain((*p).pNext, arg_index as usize) {
                    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
                }
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:349-389 getArgumentProperties3.
    pub fn get_argument_properties3(
        &self,
        arg_index: u32,
        p: *mut ze_graph_argument_properties_3_t,
    ) -> ze_result_t {
        unsafe {
            if p.is_null() {
                log_e!("Invalid pointer for argument properties");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if arg_index as usize >= self.argument_properties.len() {
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            let props = &self.argument_properties[arg_index as usize];
            Self::fill_common_arg_props(
                props,
                &mut (*p).name,
                &mut (*p).type_,
                &mut (*p).dims,
                &mut (*p).networkPrecision,
                &mut (*p).networkLayout,
                &mut (*p).devicePrecision,
                &mut (*p).deviceLayout,
            );
            (*p).quantReverseScale = props.quant_reverse_scale;
            (*p).quantZeroPoint = props.quant_zero_point;
            (*p).dims_count = props
                .dims_count
                .min(ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE as u32);
            (*p).debug_friendly_name
                .clone_from_slice(&props.debug_friendly_name.map(|b| b as c_char));
            for (d, s) in (*p)
                .associated_tensor_names
                .iter_mut()
                .zip(props.associated_tensor_names.iter())
            {
                *d = s.map(|b| b as c_char);
            }
            (*p).associated_tensor_names_count = props.associated_tensor_names_count;

            if (*p).stype == ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3 {
                if !self.walk_arg_props_chain((*p).pNext, arg_index as usize) {
                    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
                }
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:391-417 getArgumentProperties4.
    pub fn get_argument_properties4(
        &self,
        arg_index: u32,
        p: *mut ze_graph_argument_properties_4_t,
    ) -> ze_result_t {
        unsafe {
            if p.is_null() {
                log_e!("Invalid pointer for argument properties");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if arg_index as usize >= self.argument_properties.len() {
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            let props = &self.argument_properties[arg_index as usize];
            (*p).type_ = props.type_ as u32;
            (*p).precision = props.network_precision.to_wire();
            (*p).layout = props.network_layout.to_wire();
            (*p).dims.copy_from_slice(&props.dims);

            if (*p).stype == ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4 {
                if !self.walk_arg_props_chain((*p).pNext, arg_index as usize) {
                    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
                }
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// The getArgumentProperties{,2,3,4} pNext walk (graph.cpp:308-311 etc.).
    fn walk_arg_props_chain(&self, p_next: *mut c_void, arg_index: usize) -> bool {
        let this = self as *const Graph as *mut Graph;
        let mut p = p_next;
        unsafe {
            while !p.is_null() {
                match Graph::gather_argument_properties(&*this, p, arg_index) {
                    Some(next) => p = next,
                    None => return false,
                }
            }
        }
        true
    }

    /// graph.cpp:419-466 getArgumentNames.
    pub fn get_argument_names(
        &self,
        arg_index: u32,
        name_type: ze_graph_argument_name_type_t,
        p_size: *mut usize,
        p_names: *mut c_char,
    ) -> ze_result_t {
        if arg_index as usize >= self.argument_properties.len() {
            log_e!(
                "Invalid index (idx ({}) >= size ({}))",
                arg_index,
                self.argument_properties.len()
            );
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        unsafe {
            if p_size.is_null() {
                log_e!("Input size pointer is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            let props = &self.argument_properties[arg_index as usize];
            let (name, size): (*const u8, usize) = match name_type {
                ZE_GRAPH_ARGUMENT_NAME => {
                    let len = props
                        .name
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(props.name.len());
                    (props.name.as_ptr(), len + 1)
                }
                ZE_GRAPH_ARGUMENT_DEBUG_FRIENDLY_NAME => {
                    let len = props
                        .debug_friendly_name
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(props.debug_friendly_name.len());
                    (props.debug_friendly_name.as_ptr(), len + 1)
                }
                ZE_GRAPH_ARGUMENT_ASSOCIATED_TENSOR_NAMES => (
                    props.associated_tensor_names.as_ptr() as *const u8,
                    std::mem::size_of_val(&props.associated_tensor_names),
                ),
                _ => {
                    log_e!("Invalid name type ({:x})", name_type);
                    return ZE_RESULT_ERROR_INVALID_ENUMERATION;
                }
            };

            if p_names.is_null() {
                *p_size = size;
                return ZE_RESULT_SUCCESS;
            }
            *p_size = (*p_size).min(size);
            std::ptr::copy_nonoverlapping(name, p_names as *mut u8, *p_size);
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:468-489 getArgumentMetadata — the caller's stype/pNext are
    /// preserved across the struct copy (graph.cpp:482-487).
    pub fn get_argument_metadata(
        &self,
        arg_index: u32,
        p: *mut ze_graph_argument_metadata_t,
    ) -> ze_result_t {
        unsafe {
            if p.is_null() {
                log_e!("Invalid pointer for argument properties");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if arg_index as usize >= self.argument_metadata.len() {
                log_e!(
                    "Invalid index (idx ({}) >= size ({}))",
                    arg_index,
                    self.argument_metadata.len()
                );
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            let stype = (*p).stype;
            let p_next = (*p).pNext;
            let m = &self.argument_metadata[arg_index as usize];
            (*p).stype = stype;
            (*p).pNext = p_next;
            (*p).type_ = m.type_ as u32;
            (*p).friendly_name = m.friendly_name.map(|b| b as c_char);
            (*p).data_type = m.data_type as u32;
            (*p).shape = m.shape;
            (*p).shape_size = m.shape_size;
            for (d, sr) in (*p).tensor_names.iter_mut().zip(m.tensor_names.iter()) {
                *d = sr.map(|b| b as c_char);
            }
            (*p).tensor_names_count = m.tensor_names_count;
            (*p).input_name = m.input_name.map(|b| b as c_char);
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:491-541 createProfilingPool.
    pub fn create_profiling_pool(
        &self,
        count: u32,
        ph_profiling_pool: *mut crate::l0::profiling_data::Handle,
    ) -> ze_result_t {
        use crate::l0::profiling_data::{GraphProfilingPool, Handle};
        if self.parser.is_none() {
            log_e!("Graph object is not properly initialized!");
            return ZE_RESULT_ERROR_DEVICE_LOST;
        }
        if self.profiling_output_size == 0 {
            log_m!(
                LOGM_GRAPH,
                "GraphProfiling is not available for this inference"
            );
            return ZE_RESULT_ERROR_NOT_AVAILABLE;
        }
        if count == 0 {
            log_e!("Invalid count value: {}", count);
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }
        unsafe {
            if ph_profiling_pool.is_null() {
                log_e!("ProfilingPool({:p}) handle is NULL", ph_profiling_pool);
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
        }

        let profiling_memory = match self.ctx.create_untracked_buffer_object(
            get_fw_data_cache_align(self.profiling_output_size as usize) * count as usize,
            BoType::CACHED_DMA,
        ) {
            Some(bo) => bo,
            None => {
                log_e!("Failed to create buffer object for profiling pool");
                return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        };

        let mut pools = self.profiling_pools.lock().unwrap();
        let pool = GraphProfilingPool::new(
            self.profiling_output_size,
            count,
            self.ctx.clone(),
            self.blob.as_ref().expect("blob").clone(),
            profiling_memory,
            self as *const Graph as *mut Graph,
        );
        let pool = match pool {
            Ok(p) => p,
            Err(e) => return e,
        };
        let key = pool.as_ref() as *const GraphProfilingPool as usize;
        pools.insert(key, pool);
        unsafe { *ph_profiling_pool = key as Handle };
        log_m!(
            LOGM_GRAPH,
            "GraphProfilingPool created - {:p}",
            key as *const c_void
        );
        ZE_RESULT_SUCCESS
    }

    /// graph.cpp:543-553 getProfilingDataProperties (static).
    pub fn get_profiling_data_properties(
        p: *mut crate::l0::profiling_data::ze_device_profiling_data_properties_t,
    ) -> ze_result_t {
        unsafe {
            if p.is_null() {
                log_e!("Invalid profiling data properties pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            (*p).extensionVersion =
                crate::l0::profiling_data::ZE_PROFILING_DATA_EXT_VERSION_CURRENT;
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:555-578 getDeviceGraphProperties (static).
    pub unsafe fn get_device_graph_properties(
        h_device: ze_device_handle_t,
        p: *mut ze_device_graph_properties_t,
    ) -> ze_result_t {
        unsafe {
            if p.is_null() {
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            (*p).graphExtensionVersion = ZE_GRAPH_EXT_VERSION_CURRENT;
            (*p).graphFormatsSupported = ZE_GRAPH_FORMAT_NATIVE;

            let device = from_handle::<Device>(h_device).expect("bad device handle");
            let vdev = match device.get_vpu_device() {
                Some(v) => v,
                None => return ZE_RESULT_ERROR_DEVICE_LOST,
            };

            let hw_info = CompilerHwInfo {
                device_id: vdev.get_hw_info().device_id,
                device_revision: vdev.get_hw_info().device_revision,
                tile_config: vdev.get_hw_info().tile_config,
            };
            let mut vcl_prop = compiler::vcl_compiler_properties_t {
                id: std::ptr::null(),
                version: Default::default(),
                supported_opsets: 0,
            };
            if compiler::get_compiler_properties(&hw_info, &mut vcl_prop) == ZE_RESULT_SUCCESS {
                (*p).compilerVersion.major = vcl_prop.version.major;
                (*p).compilerVersion.minor = vcl_prop.version.minor;
                (*p).graphFormatsSupported = ZE_GRAPH_FORMAT_NGRAPH_LITE;
                (*p).maxOVOpsetVersionSupported = vcl_prop.supported_opsets;
            } else {
                crate::log_w!("Failed to get compiler properties!");
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:580-605 getDeviceGraphProperties2 (static).
    pub unsafe fn get_device_graph_properties2(
        h_device: ze_device_handle_t,
        p: *mut ze_device_graph_properties_2_t,
    ) -> ze_result_t {
        unsafe {
            if p.is_null() {
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            // getDeviceGraphProperties over the shared prefix (graph.cpp:
            // 587-589 reinterpret_cast — the layouts share the first fields).
            Self::get_device_graph_properties(h_device, p as *mut ze_device_graph_properties_t);

            let device = from_handle::<Device>(h_device).expect("bad device handle");
            let vdev = match device.get_vpu_device() {
                Some(v) => v,
                None => return ZE_RESULT_ERROR_DEVICE_LOST,
            };
            let hw_info = vdev.get_hw_info();

            let runtime_ver = hw_info.fw_mapped_inference_version as u32;
            (*p).runtimeVersion = to_graph_version_info(runtime_ver as u64);

            // ElfParser::getElfVer (elf_parser.cpp:535-538).
            let arch = crate::vpux_hpi::arch_from_device_id(hw_info.device_id);
            let elf_ver = crate::vpux_hpi::VersionsProvider::new(arch)
                .map(|vp| vp.get_library_elf_version())
                .unwrap_or(crate::vpux_hpi::Version::new(0, 0, 0));
            (*p).elfVersion = ze_graph_version_info_t {
                major: elf_ver.get_major(),
                minor: elf_ver.get_minor(),
                patch: elf_ver.get_patch(),
            };
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.hpp:148 getCompatibilityString.
    pub fn get_compatibility_string(&self) -> String {
        self.blob
            .as_ref()
            .map(|b| b.compatibility_string.clone())
            .unwrap_or_default()
    }

    pub fn get_profiling_output_size(&self) -> u32 {
        self.profiling_output_size
    }

    /// graph.cpp:607-614 addOptionToBuildFlags (file-static).
    fn add_option_to_build_flags(key: &str, value: &str, build_flags: &mut String) {
        if !build_flags.contains("--config") {
            build_flags.push_str(" --config");
        }
        build_flags.push_str(&format!(" {}=\"{}\"", key, value));
    }

    /// graph.cpp:616-693 setUpFlagsFromEnvVariable (file-static).
    fn set_up_flags_from_env_variable(graph_build_flags: &mut String) {
        let build_flags = graph_build_flags.clone();

        let env = match std::env::var("ZE_INTEL_NPU_COMPILER_EXTRA_BUILD_FLAGS") {
            Ok(v) => v,
            Err(_) => return,
        };

        let get_key = |options: &mut String| -> String {
            match options.find('=') {
                Some(key_end) => {
                    let key = options[..key_end].to_string();
                    options.replace_range(..key_end + 1, "");
                    key.replace(' ', "")
                }
                None => String::new(),
            }
        };
        let get_value = |options: &mut String| -> String {
            let value_start = match options.find('"') {
                Some(i) => i,
                None => return String::new(),
            };
            let value_end = match options[value_start + 1..].find('"') {
                Some(i) => value_start + 1 + i,
                None => return String::new(),
            };
            let value = options[value_start + 1..value_end].to_string();
            options.replace_range(..value_end + 1, "");
            value.replace(' ', "")
        };

        let mut options: std::collections::BTreeMap<String, String> = Default::default();
        let config_start = build_flags.find("--config");
        let mut flags_string = match config_start {
            Some(i) => build_flags[..i].to_string(),
            None => build_flags.clone(),
        };
        let mut config_string = match config_start {
            Some(i) => build_flags[i + "--config".len()..].to_string(),
            None => String::new(),
        };

        loop {
            let key = get_key(&mut config_string);
            if key.is_empty() {
                break;
            }
            let value = get_value(&mut config_string);
            options.insert(key, value);
        }

        let mut options_from_env = env;
        loop {
            let key = get_key(&mut options_from_env);
            if key.is_empty() {
                break;
            }
            let value = get_value(&mut options_from_env);
            match options.get(&key) {
                None => {
                    crate::log_w!(
                        "Compilation option added from environment variable {} = {}",
                        key,
                        value
                    );
                    options.insert(key, value);
                }
                Some(old) => {
                    crate::log_w!(
                        "Compilation option {} will be overridden by environment variable, from value {} to {}",
                        key, old, value
                    );
                    options.insert(key, value);
                }
            }
        }

        flags_string.push_str(" --config ");
        for (key, value) in &options {
            flags_string.push_str(&format!("{}=\"{}\" ", key, value));
        }

        *graph_build_flags = flags_string;
        crate::log_w!("Compilation options were modified by environment settings. Configuration string passed to compiler:");
        crate::log_w!("{}", graph_build_flags);
    }

    /// graph.cpp:695-700 addDeviceConfigToBuildFlags.
    fn add_device_config_to_build_flags(&mut self) {
        if self.desc.flags & ZE_GRAPH_FLAG_ENABLE_PROFILING != 0 {
            Self::add_option_to_build_flags("PERF_COUNT", "YES", &mut self.build_flags);
        }
        Self::set_up_flags_from_env_variable(&mut self.build_flags);
    }

    /// graph.cpp:702-737 getBlobContainerNative.
    fn get_blob_container_native(&mut self) -> Arc<BlobContainer> {
        self.prop_flags |= ZE_GRAPH_PROPERTIES_FLAG_PRE_COMPILED;
        unsafe {
            if self.desc.flags & ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT != 0 {
                // Check if buffer is allocated in NPU address space (:705-715).
                if let Some(bo) = self
                    .ctx
                    .find_buffer_object(self.desc.pInput as *const c_void)
                {
                    log_m!(LOGM_GRAPH,
                        "Got native blob, buffer imported by user, cpu va: {:p}, npu va: {:#x}, size: {}",
                        self.desc.pInput as *const c_void, bo.get_vpu_addr(), bo.get_alloc_size());
                    return Arc::new(BlobContainer::with_npu_buffer(
                        self.input_bytes().to_vec(),
                        bo,
                    ));
                }
                // Try to create buffer from user ptr (:716-727).
                if let Some(bo) = self.ctx.create_untracked_buffer_object_from_user_ptr(
                    self.desc.pInput as *mut c_void,
                    self.desc.inputSize,
                    true,
                ) {
                    log_m!(LOGM_GRAPH,
                        "Got native blob, buffer imported by driver, cpuva: {:p}, npuva: {:#x}, size: {}",
                        self.desc.pInput as *const c_void, bo.get_vpu_addr(), bo.get_alloc_size());
                    return Arc::new(BlobContainer::with_npu_buffer(
                        self.input_bytes().to_vec(),
                        bo,
                    ));
                }
            }
        }
        // Fallback to copy of blob to NPU allocated memory (:728-737). The
        // C++ borrows the user pointer; the Rust BlobContainer owns a copy
        // (the Stage-4 ownership model — same hasBackingStore semantics:
        // false).
        log_m!(
            LOGM_GRAPH,
            "Got native blob, buffer not imported, cpu va: {:p}, size: {}",
            self.desc.pInput as *const c_void,
            self.desc.inputSize
        );
        Arc::new(BlobContainer::new_borrowed(self.input_bytes().to_vec()))
    }

    fn input_bytes(&self) -> &'static [u8] {
        unsafe { std::slice::from_raw_parts(self.desc.pInput, self.desc.inputSize) }
    }

    /// graph.cpp:739-754 addImportedBufferFromBlob (file-static).
    fn add_imported_buffer_from_blob(ctx: &Arc<VpuDeviceContext>, blob: &Arc<BlobContainer>) {
        unsafe {
            if let Some(bo) = ctx.create_untracked_buffer_object_from_user_ptr(
                blob.ptr() as *mut c_void,
                blob.size(),
                true,
            ) {
                log_m!(LOGM_GRAPH,
                    "Got NGraph blob, buffer imported by driver, cpuva: {:p}, npuva: {:#x}, size: {}",
                    blob.ptr() as *mut c_void, bo.get_vpu_addr(), bo.get_alloc_size());
                // setNpuBuffer on the shared container (interior mutability
                // via the Arc — the C++ mutates through the raw pointer).
                let blob_mut = Arc::as_ptr(blob) as *mut BlobContainer;
                (*blob_mut).set_npu_buffer(bo);
            } else {
                log_m!(
                    LOGM_GRAPH,
                    "Got NGraph blob, buffer not imported, cpu va: {:p}, size: {}",
                    blob.ptr() as *const c_void,
                    blob.size()
                );
            }
        }
    }

    /// graph.cpp:756-801 getBlobContainerNGraphLite.
    fn get_blob_container_ngraph_lite(
        &mut self,
        vpu_device: &crate::vpu::device::VpuDevice,
        log: &mut String,
    ) -> Result<Arc<BlobContainer>, ze_result_t> {
        let disk_cache = get_disk_cache();
        let cache_disabled =
            self.desc.flags & (ZE_GRAPH_FLAG_DISABLE_CACHING | ZE_GRAPH_FLAG_SECURE_COMPILE) != 0;

        self.add_device_config_to_build_flags();
        // desc.pBuildFlags = buildFlags.c_str() (:765) — the compiler surface
        // takes the owned String directly.

        let hw_info = CompilerHwInfo {
            device_id: vpu_device.get_hw_info().device_id,
            device_revision: vpu_device.get_hw_info().device_revision,
            tile_config: vpu_device.get_hw_info().tile_config,
        };

        let mut key = String::new();
        if !cache_disabled {
            let mut vcl_prop = compiler::vcl_compiler_properties_t {
                id: std::ptr::null(),
                version: Default::default(),
                supported_opsets: 0,
            };
            let ret = compiler::get_compiler_properties(&hw_info, &mut vcl_prop);
            key = disk_cache.lock().unwrap().compute_key(
                &self.desc,
                if ret == ZE_RESULT_SUCCESS {
                    Some(&vcl_prop)
                } else {
                    None
                },
            );
            if let Some(blob) = disk_cache.lock().unwrap().get_blob(&key) {
                log.push_str("ZE DynamicCaching cache_status_t: cache_status_t::found\n");
                with_last_fail_log(|l| {
                    *l = "ZE DynamicCaching cache_status_t: cache_status_t::found\n".to_string()
                });
                self.prop_flags |= ZE_GRAPH_PROPERTIES_FLAG_LOADED_FROM_CACHE;
                Self::add_imported_buffer_from_blob(&self.ctx, &blob);
                return Ok(blob);
            }
        }

        let mut compiled: Option<compiler::CompiledBlob> = None;
        let ret = compiler::get_compiled_blob(
            &hw_info,
            self.input_bytes(),
            &self.build_flags,
            &mut compiled,
            log,
        );
        let compiled = match (ret, compiled) {
            (ZE_RESULT_SUCCESS, Some(b)) => b,
            (ret, _) => {
                log_e!("Failed to get compiled blob! Result:{:#x}", ret);
                return Err(ret);
            }
        };

        let mut blob = Arc::new(BlobContainer::with_backing_store(compiled.bytes));
        Arc::get_mut(&mut blob).unwrap().compatibility_string = compiled.compatibility_string;

        if !cache_disabled {
            blob = disk_cache.lock().unwrap().set_blob(&key, blob);
            log.push_str("ZE DynamicCaching cache_status_t: cache_status_t::stored\n");
            with_last_fail_log(|l| {
                *l = "ZE DynamicCaching cache_status_t: cache_status_t::stored\n".to_string()
            });
        }

        Self::add_imported_buffer_from_blob(&self.ctx, &blob);
        self.prop_flags |= ZE_GRAPH_PROPERTIES_FLAG_COMPILED;
        Ok(blob)
    }

    /// graph.cpp:803-858 initialize.
    fn initialize(
        &mut self,
        vpu_device: &crate::vpu::device::VpuDevice,
        log: &mut String,
    ) -> Result<(), ze_result_t> {
        unsafe {
            if self.desc.pInput.is_null() {
                log_e!("Invalid input pointer");
                return Err(ZE_RESULT_ERROR_INVALID_NULL_POINTER);
            }
            if self.desc.inputSize == 0 {
                log_e!("Invalid size");
                return Err(ZE_RESULT_ERROR_INVALID_SIZE);
            }
        }

        log_m!(LOGM_GRAPH,
            "ze_graph_desc_2_t = format: {:#x}, pInput: {:p}, inputSize: {}, flags: {:#x}, pBuildFlags: {}",
            self.desc.format, self.desc.pInput as *const c_void, self.desc.inputSize, self.desc.flags, self.build_flags);

        match self.desc.format {
            ZE_GRAPH_FORMAT_NATIVE => {
                self.blob = Some(self.get_blob_container_native());
            }
            ZE_GRAPH_FORMAT_NGRAPH_LITE => {
                self.blob = Some(self.get_blob_container_ngraph_lite(vpu_device, log)?);
            }
            _ => {
                log_e!("Graph desc (ze_graph_desc_2_t) format invalid.");
                log.push_str("[NPU_DRV] Graph desc (ze_graph_desc_2_t) format invalid.\n");
                return Err(ZE_RESULT_ERROR_INVALID_ARGUMENT);
            }
        }

        let blob = self.blob.as_ref().unwrap();
        if !ElfParser::check_magic(Some(blob)) {
            log_e!("Failed to recognize blob format");
            log.push_str("[NPU_DRV] Failed to recognize native binary format\n");
            return Err(ZE_RESULT_ERROR_INVALID_NATIVE_BINARY);
        }

        if !blob.has_backing_store() {
            self.prop_flags |= ZE_GRAPH_PROPERTIES_FLAG_NO_STANDARD_ALLOCATION;
        }

        let factory: HostParsedInferenceFactory = vpux_hpi::hpi_factory;
        let parser = ElfParser::get_elf_parser(&self.ctx, blob, log, &factory).map_err(|e| {
            log_e!("Failed to get parser");
            elf_err_result(&e)
        })?;

        let mut parser = parser;
        let (props, metadata, profiling_output_size) = parser.parse().map_err(|e| {
            log_e!("Failed to parse blob");
            elf_err_result(&e)
        })?;
        self.argument_properties = props;
        self.argument_metadata = metadata;
        self.profiling_output_size = profiling_output_size;

        for prop in &self.argument_properties {
            if prop.type_ == ZeGraphArgumentType::Input {
                self.input_args.push(0);
            } else {
                self.output_args.push(0);
            }
        }

        if self.profiling_output_size > 0 {
            self.prop_flags |= ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED;
        }
        self.parser = Some(Arc::new(parser));
        Ok(())
    }

    /// graph.cpp:860-862 parserInitialize.
    pub fn parser_initialize(&self) -> ze_result_t {
        match self.parser.as_ref().expect("parser").initialize() {
            Ok(()) => ZE_RESULT_SUCCESS,
            Err(e) => elf_err_result(&e),
        }
    }

    /// graph.cpp:864-866 allocateGraphInitCommand — the elf parser has no
    /// initialize command (elf_parser.cpp:1145-1152 returns an empty
    /// VPUCommand the job ignores); the Rust returns the initialize result
    /// and no command (judgment call: identical command-buffer bytes).
    pub fn allocate_graph_init_command(
        &self,
    ) -> Result<Option<Arc<dyn crate::vpu::command::command::Command>>, ze_result_t> {
        self.parser
            .as_ref()
            .expect("parser")
            .allocate_init_command()
            .map_err(|e| elf_err_result(&e))?;
        Ok(None)
    }

    /// graph.cpp:868-877 allocateGraphExecuteCommand.
    pub fn allocate_graph_execute_command(
        &self,
        profiling_query: Option<&crate::l0::profiling_data::GraphProfilingQuery>,
    ) -> Option<Arc<crate::vpu::command::inference_execute::VpuInferenceExecute>> {
        let cmd_query = profiling_query.map(|q| CmdGraphProfilingQuery {
            bo: q.get_bo(),
            query_ptr: q.get_query_ptr(),
            size: q.get_size(),
        });
        self.parser
            .as_ref()
            .expect("parser")
            .create_inference_execute_command(
                &self.input_args,
                &self.output_args,
                &self.input_strides,
                &self.output_strides,
                cmd_query.as_ref(),
                self.desc.flags & ZE_GRAPH_FLAG_OPTIMIZE_FOR_DYNAMIC_SHAPES != 0,
            )
    }

    /// graph.cpp:879-895 getLogString (static — the last-fail log).
    pub fn get_log_string(p_size: *mut u32, p_build_log: *mut c_char) -> ze_result_t {
        unsafe {
            if p_size.is_null() {
                log_e!("Input size pointer is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            let size = with_last_fail_log(|l| l.len() as u32 + 1);
            if p_build_log.is_null() {
                *p_size = size;
                return ZE_RESULT_SUCCESS;
            }
            *p_size = (*p_size).min(size);
            with_last_fail_log(|l| {
                std::ptr::copy_nonoverlapping(l.as_ptr(), p_build_log as *mut u8, *p_size as usize)
            });
            ZE_RESULT_SUCCESS
        }
    }

    /// graph.cpp:897-903 getDriverOptions (file-static).
    fn get_driver_options(h_device: ze_device_handle_t) -> String {
        let mut driver_options = String::from("OPTIMIZED_DYNAMIC_STRIDES");
        if crate::l0::event::Event::counter_based_supported(h_device) {
            driver_options.push_str(" COUNTER_BASED_EVENTS");
        }
        driver_options
    }

    /// graph.cpp:905-954 getSupportedOptions (compiler-info variant).
    #[allow(unused_assignments)]
    pub unsafe fn get_supported_options(
        h_device: ze_device_handle_t,
        type_: u32,
        p_size: *mut usize,
        p_supported_options: *mut c_char,
    ) -> ze_result_t {
        unsafe {
            if !(ZE_DEVICE_COMPILER_INFO_SPIRV_CAPABILITIES
                ..=ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS)
                .contains(&type_)
            {
                log_e!("Invalid compiler info type: {:#x}", type_);
                return ZE_RESULT_ERROR_INVALID_ENUMERATION;
            }
            if p_size.is_null() {
                log_e!("Input size is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            let mut required_size = 0usize;
            let mut driver_options = String::new();
            let mut hw_info: Option<CompilerHwInfo> = None;

            match type_ {
                ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS => {
                    driver_options = Self::get_driver_options(h_device);
                    required_size = driver_options.len() + 1;
                }
                ZE_DEVICE_COMPILER_INFO_COMPILER_OPTIONS => {
                    let device = from_handle::<Device>(h_device).expect("bad device handle");
                    let vdev = device.get_vpu_device();
                    let vdev = match vdev {
                        Some(v) => v,
                        None => return ZE_RESULT_ERROR_DEVICE_LOST,
                    };
                    hw_info = Some(CompilerHwInfo {
                        device_id: vdev.get_hw_info().device_id,
                        device_revision: vdev.get_hw_info().device_revision,
                        tile_config: vdev.get_hw_info().tile_config,
                    });
                    let mut size = 0usize;
                    let ret = compiler::get_supported_options(
                        hw_info.as_ref().unwrap(),
                        &mut size,
                        std::ptr::null_mut(),
                    );
                    if ret != ZE_RESULT_SUCCESS {
                        return ret;
                    }
                    required_size = size;
                }
                _ => return ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION,
            }

            // Only the size is requested or the provided buffer is too small.
            if p_supported_options.is_null() || *p_size < required_size {
                *p_size = required_size;
                return ZE_RESULT_SUCCESS;
            }

            *p_size = required_size;
            if type_ == ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS {
                let bytes = CString::new(driver_options).unwrap();
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), p_supported_options, required_size);
                return ZE_RESULT_SUCCESS;
            }

            compiler::get_supported_options(
                hw_info.as_ref().unwrap(),
                &mut *p_size,
                p_supported_options as *mut u8,
            )
        }
    }

    /// graph.cpp:956-968 getSupportedOptions (npu-options variant).
    pub unsafe fn get_supported_options_npu(
        h_device: ze_device_handle_t,
        type_: u32,
        p_size: *mut usize,
        p_supported_options: *mut c_char,
    ) -> ze_result_t {
        let param_name: u32 = if type_ == ZE_NPU_COMPILER_OPTIONS {
            ZE_DEVICE_COMPILER_INFO_COMPILER_OPTIONS
        } else if type_ == ZE_NPU_DRIVER_OPTIONS {
            ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS
        } else {
            0x7fff_ffff // ZE_DEVICE_COMPILER_INFO_FORCE_UINT32
        };
        Self::get_supported_options(h_device, param_name, p_size, p_supported_options)
    }

    /// graph.cpp:970-989 isOptionSupported.
    pub unsafe fn is_option_supported(
        h_device: ze_device_handle_t,
        type_: u32,
        p_option: *const c_char,
        p_value: *const c_char,
    ) -> ze_result_t {
        unsafe {
            if type_ == ZE_NPU_DRIVER_OPTIONS {
                let options = Self::get_driver_options(h_device);
                let option = CStr::from_ptr(p_option).to_string_lossy();
                if options.contains(option.as_ref()) {
                    return ZE_RESULT_SUCCESS;
                }
                return ZE_RESULT_ERROR_INVALID_ENUMERATION;
            }

            if type_ == ZE_NPU_COMPILER_OPTIONS {
                let device = from_handle::<Device>(h_device).expect("bad device handle");
                let vdev = match device.get_vpu_device() {
                    Some(v) => v,
                    None => return ZE_RESULT_ERROR_DEVICE_LOST,
                };
                let hw_info = CompilerHwInfo {
                    device_id: vdev.get_hw_info().device_id,
                    device_revision: vdev.get_hw_info().device_revision,
                    tile_config: vdev.get_hw_info().tile_config,
                };
                return compiler::is_option_supported(&hw_info, CStr::from_ptr(p_option), p_value);
            }

            ZE_RESULT_ERROR_INVALID_ENUMERATION
        }
    }

    /// GraphProfilingPool self-removal (graph.cpp:528 profilingPools.erase).
    pub(crate) fn remove_profiling_pool(&self, key: usize) {
        let mut pools = self.profiling_pools.lock().unwrap();
        pools.remove(&key);
    }

    pub fn context(&self) -> *mut Context {
        self.p_context
    }
}

/// The Driver-owned DiskCache (driver.cpp:121 — Driver::getDiskCache).
/// The C++ Driver owns one; the Rust singleton guards it behind the Driver
/// mutex's own lock via a separate Mutex.
static DISK_CACHE: std::sync::OnceLock<Mutex<Arc<DiskCache>>> = std::sync::OnceLock::new();

pub fn get_disk_cache() -> &'static Mutex<Arc<DiskCache>> {
    DISK_CACHE.get_or_init(|| {
        // driver.cpp:35-59: the Driver ctor creates the OsInterfaceImp and
        // constructs the DiskCache over it (driver.cpp:121).
        let osi: Arc<dyn OsInterface> = Arc::new(crate::vpu::os_interface::OsInterfaceImp);
        Mutex::new(Arc::new(DiskCache::new(osi)))
    })
}

/// Drop a context-object Box through the type-erased drop_fn
/// (context.hpp:118-127).
pub unsafe fn drop_box_object<T>(ptr: *mut c_void) {
    unsafe {
        drop(Box::from_raw(ptr as *mut T));
    }
}

// ---------------------------------------------------------------------------
// query_network.cpp:24-96 — L0::QueryNetwork.
// ---------------------------------------------------------------------------

pub struct QueryNetwork {
    compiler: compiler::vcl_compiler_handle_t,
    query: compiler::vcl_query_handle_t,
    context: *mut Context,
}

impl QueryNetwork {
    /// query_network.cpp:18-66 QueryNetwork::create.
    pub unsafe fn create(
        h_context: ze_context_handle_t,
        _h_device: ze_device_handle_t,
        desc: *const ze_graph_desc_2_t,
        ph_graph_query_network: *mut ze_graph_query_network_handle_t,
    ) -> ze_result_t {
        unsafe {
            let desc = &*desc;
            if desc.format != ZE_GRAPH_FORMAT_NGRAPH_LITE {
                log_e!("Query Network only supports NGraph format");
                return ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
            }
            if !compiler::is_vcl_compiler_api_compatible() {
                return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
            }

            let context = match from_handle::<Context>(h_context) {
                Some(c) => c,
                None => {
                    log_e!("Device Context failed to be retrieved");
                    return ZE_RESULT_ERROR_UNINITIALIZED;
                }
            };
            let p_ctx = context.get_device_context();

            let hw_info = {
                // The device handle is unused by the C++ here; the hw info
                // comes from the context's device.
                let caps = p_ctx.get_device_capabilities();
                CompilerHwInfo {
                    device_id: caps.device_id,
                    device_revision: caps.device_revision,
                    tile_config: caps.tile_config,
                }
            };

            let mut compiler_handle: compiler::vcl_compiler_handle_t = std::ptr::null_mut();
            let mut log_handle: compiler::vcl_log_handle_t = std::ptr::null_mut();
            let ret = compiler::compiler_create(&hw_info, &mut compiler_handle, &mut log_handle);
            if ret != ZE_RESULT_SUCCESS {
                log_e!("Failed to create compiler! Result:{:#x}", ret);
                return ret;
            }

            let build_flags = if desc.pBuildFlags.is_null() {
                String::new()
            } else {
                CStr::from_ptr(desc.pBuildFlags)
                    .to_string_lossy()
                    .into_owned()
            };
            let options = CString::new(build_flags.clone()).unwrap_or_default();
            let query_desc = compiler::vcl_query_desc_t {
                model_ir_data: desc.pInput,
                model_ir_size: desc.inputSize as u64,
                options: options.as_ptr(),
                options_size: build_flags.len() as u64,
            };
            let mut query: compiler::vcl_query_handle_t = std::ptr::null_mut();
            let ret = compiler::query_network_create(compiler_handle, &query_desc, &mut query);
            if ret != ZE_RESULT_SUCCESS {
                log_e!("Failed to create query network! Result:{:#x}", ret);
                compiler::compiler_destroy(compiler_handle);
                return ret;
            }

            let query_network = Box::new(QueryNetwork {
                compiler: compiler_handle,
                query,
                context: h_context as *mut Context,
            });
            *ph_graph_query_network = to_handle(query_network.as_ref());
            context.append_object(
                to_handle(query_network.as_ref()),
                drop_box_object::<QueryNetwork>,
            );
            Box::leak(query_network);
            ZE_RESULT_SUCCESS
        }
    }

    /// query_network.cpp:68-73 ~QueryNetwork.
    fn destroy_handles(&mut self) {
        compiler::query_network_destroy(self.query);
        compiler::compiler_destroy(self.compiler);
    }

    /// query_network.cpp:75-80 destroy.
    pub fn destroy(&mut self) -> ze_result_t {
        self.destroy_handles();
        unsafe { (*self.context).remove_object(self as *mut _ as *mut c_void) };
        ZE_RESULT_SUCCESS
    }

    /// query_network.cpp:82-89 getSupportedLayers.
    pub fn get_supported_layers(
        &self,
        p_size: *mut usize,
        p_supported_layers: *mut c_char,
    ) -> ze_result_t {
        let mut size = unsafe { *p_size } as u64;
        let ret = compiler::query_network(self.query, p_supported_layers as *mut u8, &mut size);
        unsafe { *p_size = size as usize };
        if ret != ZE_RESULT_SUCCESS {
            log_e!("Failed to execute vclQueryNetwork, ret: {:#x}", ret);
        }
        ret
    }
}

// ---------------------------------------------------------------------------
// api/ext/ze_graph.cpp — the graph-extension entry points.
// ---------------------------------------------------------------------------

/// api/ext/ze_graph.cpp:108-137 validateGraphStructure (the pNext chain is
/// validated only when ZE_ENABLE_VALIDATION_LAYER +
/// ZE_ENABLE_PARAMETER_VALIDATION are on, driver.cpp:50-58).
unsafe fn validate_graph_structure(
    stype: *const u32,
    p_next: *mut c_void,
    expected_stype: u32,
    valid_p_next: &[u32],
) -> ze_result_t {
    unsafe {
        if stype.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if !get_instance()
            .lock()
            .unwrap()
            .get_env_variables()
            .extension_validation
        {
            return ZE_RESULT_SUCCESS;
        }
        if *stype != expected_stype {
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        let mut p = p_next;
        while !p.is_null() {
            let s = *(p as *const u32);
            if !valid_p_next.contains(&s) {
                log_e!("Unsupported {:x} structure in pNext chain", s);
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            p = *(p.add(8) as *const *mut c_void);
        }
        ZE_RESULT_SUCCESS
    }
}

/// api/ext/ze_graph.cpp:139-175 zeGraphCreate.
#[no_mangle]
pub unsafe extern "C" fn zeGraphCreate(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    p_desc: *const ze_graph_desc_t,
    ph_graph: *mut ze_graph_handle_t,
) -> ze_result_t {
    unsafe {
        let ret = validate_graph_structure(
            &(*p_desc).stype,
            (*p_desc).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_DESC,
            &[ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_CONTEXT,
            h_context,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        let mut desc: ze_graph_desc_2_t = std::mem::zeroed();
        desc.stype = (*p_desc).stype;
        desc.pNext = (*p_desc).pNext;
        desc.format = (*p_desc).format;
        desc.inputSize = (*p_desc).inputSize;
        desc.pInput = (*p_desc).pInput;
        desc.pBuildFlags = (*p_desc).pBuildFlags;
        desc.flags = 0;

        Graph::create(h_context, h_device, &desc, ph_graph, std::ptr::null_mut())
    }
}

fn null_mut_out() -> *mut *mut c_void {
    std::ptr::null_mut()
}

/// api/ext/ze_graph.cpp:177-191 zeGraphDestroy.
#[no_mangle]
pub unsafe extern "C" fn zeGraphDestroy(h_graph: ze_graph_handle_t) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle_mut::<Graph>(h_graph)
            .expect("bad graph handle")
            .destroy()
    }
}

/// api/ext/ze_graph.cpp:193-213 zeGraphGetProperties.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetProperties(
    h_graph: ze_graph_handle_t,
    p_graph_properties: *mut ze_graph_properties_t,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_graph_properties).stype,
            (*p_graph_properties).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES,
            &[],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_properties(p_graph_properties)
    }
}

/// api/ext/ze_graph.cpp:215-235 zeGraphGetProperties2.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetProperties2(
    h_graph: ze_graph_handle_t,
    p_graph_properties: *mut ze_graph_properties_2_t,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_graph_properties).stype,
            (*p_graph_properties).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2,
            &[],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_properties2(p_graph_properties)
    }
}

/// api/ext/ze_graph.cpp:1157-1177 zeGraphGetProperties3.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetProperties3(
    h_graph: ze_graph_handle_t,
    p_graph_properties: *mut ze_graph_properties_3_t,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_graph_properties).stype,
            (*p_graph_properties).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_3,
            &[],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_properties3(p_graph_properties)
    }
}

/// api/ext/ze_graph.cpp:237-262 zeGraphGetArgumentProperties.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetArgumentProperties(
    h_graph: ze_graph_handle_t,
    arg_index: u32,
    p_graph_argument_properties: *mut ze_graph_argument_properties_t,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_graph_argument_properties).stype,
            (*p_graph_argument_properties).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES,
            &[ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_argument_properties(arg_index, p_graph_argument_properties)
    }
}

/// api/ext/ze_graph.cpp:264-280 zeGraphSetArgumentValue.
#[no_mangle]
pub unsafe extern "C" fn zeGraphSetArgumentValue(
    h_graph: ze_graph_handle_t,
    arg_index: u32,
    p_arg_value: *const c_void,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle_mut::<Graph>(h_graph)
            .expect("bad graph handle")
            .set_argument_value(arg_index, p_arg_value)
    }
}

/// api/ext/ze_graph.cpp:282-298 zeGraphSetArgumentValue2.
#[no_mangle]
pub unsafe extern "C" fn zeGraphSetArgumentValue2(
    h_graph: ze_graph_handle_t,
    arg_index: u32,
    p_arg_value: *const c_void,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle_mut::<Graph>(h_graph)
            .expect("bad graph handle")
            .set_argument_value2(arg_index, p_arg_value)
    }
}

/// api/ext/ze_graph.cpp:300-360 zeAppendGraphInitialize (the static helper
/// + the entry).
#[no_mangle]
pub unsafe extern "C" fn zeAppendGraphInitialize(
    h_command_list: ze_command_list_handle_t,
    h_graph: ze_graph_handle_t,
    h_signal_event: ze_event_handle_t,
    num_wait_events: u32,
    ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    unsafe {
        if h_command_list.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_COMMAND_LIST,
            h_command_list,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        if !h_signal_event.is_null() {
            let ret = crate::l0::zet::translate_handle(
                crate::l0::zet::ZEL_HANDLE_EVENT,
                h_signal_event,
                null_mut_out(),
            );
            if ret != ZE_RESULT_SUCCESS {
                return ret;
            }
        }
        if num_wait_events > 0 && ph_wait_events.is_null() {
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }
        for i in 0..num_wait_events as usize {
            let ret = crate::l0::zet::translate_handle(
                crate::l0::zet::ZEL_HANDLE_EVENT,
                *ph_wait_events.add(i),
                null_mut_out(),
            );
            if ret != ZE_RESULT_SUCCESS {
                return ret;
            }
        }
        from_handle::<CommandList>(h_command_list)
            .expect("bad command list handle")
            .append_graph_initialize(h_graph, h_signal_event, num_wait_events, ph_wait_events)
    }
}

/// api/ext/ze_graph.cpp:362-376 zeGraphInitialize.
#[no_mangle]
pub unsafe extern "C" fn zeGraphInitialize(h_graph: ze_graph_handle_t) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .parser_initialize()
    }
}

/// api/ext/ze_graph.cpp:378-454 zeAppendGraphExecute.
#[no_mangle]
pub unsafe extern "C" fn zeAppendGraphExecute(
    h_command_list: ze_command_list_handle_t,
    h_graph: ze_graph_handle_t,
    h_profiling_query: crate::l0::profiling_data::Handle,
    h_signal_event: ze_event_handle_t,
    num_wait_events: u32,
    ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    unsafe {
        if h_command_list.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_COMMAND_LIST,
            h_command_list,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        if !h_signal_event.is_null() {
            let ret = crate::l0::zet::translate_handle(
                crate::l0::zet::ZEL_HANDLE_EVENT,
                h_signal_event,
                null_mut_out(),
            );
            if ret != ZE_RESULT_SUCCESS {
                return ret;
            }
        }
        if num_wait_events > 0 && ph_wait_events.is_null() {
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }
        for i in 0..num_wait_events as usize {
            let ret = crate::l0::zet::translate_handle(
                crate::l0::zet::ZEL_HANDLE_EVENT,
                *ph_wait_events.add(i),
                null_mut_out(),
            );
            if ret != ZE_RESULT_SUCCESS {
                return ret;
            }
        }
        from_handle::<CommandList>(h_command_list)
            .expect("bad command list handle")
            .append_graph_execute(
                h_graph,
                h_profiling_query,
                h_signal_event,
                num_wait_events,
                ph_wait_events,
            )
    }
}

/// api/ext/ze_graph.cpp:456-473 zeGraphGetNativeBinary.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetNativeBinary(
    h_graph: ze_graph_handle_t,
    p_size: *mut usize,
    p_graph_native_binary: *mut u8,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_native_binary(p_size, p_graph_native_binary)
    }
}

/// api/ext/ze_graph.cpp:475-502 zeGraphGetNativeBinary2.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetNativeBinary2(
    h_graph: ze_graph_handle_t,
    p_size: *mut usize,
    p_graph_native_binary: *mut *const u8,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if p_size.is_null() || p_graph_native_binary.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_native_binary2(p_size, p_graph_native_binary)
    }
}

/// api/ext/ze_graph.cpp:504-530 zeDeviceGetGraphProperties.
#[no_mangle]
pub unsafe extern "C" fn zeDeviceGetGraphProperties(
    h_device: ze_device_handle_t,
    p_device_graph_properties: *mut ze_device_graph_properties_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = validate_graph_structure(
            &(*p_device_graph_properties).stype,
            (*p_device_graph_properties).pNext,
            ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES,
            &[],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        Graph::get_device_graph_properties(h_device, p_device_graph_properties)
    }
}

/// api/ext/ze_graph.cpp:532-559 zeDeviceGetGraphProperties2.
#[no_mangle]
pub unsafe extern "C" fn zeDeviceGetGraphProperties2(
    h_device: ze_device_handle_t,
    p_device_graph_properties_2: *mut ze_device_graph_properties_2_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_device_graph_properties_2).stype,
            (*p_device_graph_properties_2).pNext,
            ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES_2,
            &[],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        Graph::get_device_graph_properties2(h_device, p_device_graph_properties_2)
    }
}

/// api/ext/ze_graph.cpp:561-585 zeGraphGetArgumentMetadata.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetArgumentMetadata(
    h_graph: ze_graph_handle_t,
    arg_index: u32,
    p_graph_argument_metadata: *mut ze_graph_argument_metadata_t,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_graph_argument_metadata).stype,
            (*p_graph_argument_metadata).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA,
            &[],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_argument_metadata(arg_index, p_graph_argument_metadata)
    }
}

/// api/ext/ze_graph.cpp:587-612 zeGraphGetArgumentProperties2.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetArgumentProperties2(
    h_graph: ze_graph_handle_t,
    arg_index: u32,
    p_graph_argument_properties: *mut ze_graph_argument_properties_2_t,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_graph_argument_properties).stype,
            (*p_graph_argument_properties).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_2,
            &[ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_argument_properties2(arg_index, p_graph_argument_properties)
    }
}

/// api/ext/ze_graph.cpp:614-639 zeGraphGetArgumentProperties3.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetArgumentProperties3(
    h_graph: ze_graph_handle_t,
    arg_index: u32,
    p_graph_argument_properties: *mut ze_graph_argument_properties_3_t,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_graph_argument_properties).stype,
            (*p_graph_argument_properties).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3,
            &[ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_argument_properties3(arg_index, p_graph_argument_properties)
    }
}

/// api/ext/ze_graph.cpp:641-666 zeGraphGetArgumentProperties4.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetArgumentProperties4(
    h_graph: ze_graph_handle_t,
    arg_index: u32,
    p_graph_argument_properties: *mut ze_graph_argument_properties_4_t,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*p_graph_argument_properties).stype,
            (*p_graph_argument_properties).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4,
            &[ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_argument_properties4(arg_index, p_graph_argument_properties)
    }
}

/// api/ext/ze_graph.cpp:668-688 zeGraphGetArgumentNames.
#[no_mangle]
pub unsafe extern "C" fn zeGraphGetArgumentNames(
    h_graph: ze_graph_handle_t,
    arg_index: u32,
    name_type: ze_graph_argument_name_type_t,
    p_size: *mut usize,
    p_names: *mut c_char,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .get_argument_names(arg_index, name_type, p_size, p_names)
    }
}

/// api/ext/ze_graph.cpp:690-717 zeGraphQueryNetworkCreate.
#[no_mangle]
pub unsafe extern "C" fn zeGraphQueryNetworkCreate(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    p_desc: *const ze_graph_desc_t,
    ph_graph_query_network: *mut ze_graph_query_network_handle_t,
) -> ze_result_t {
    unsafe {
        let ret = validate_graph_structure(
            &(*p_desc).stype,
            (*p_desc).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_DESC,
            &[ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        let mut desc: ze_graph_desc_2_t = std::mem::zeroed();
        desc.stype = (*p_desc).stype;
        desc.pNext = (*p_desc).pNext;
        desc.format = (*p_desc).format;
        desc.inputSize = (*p_desc).inputSize;
        desc.pInput = (*p_desc).pInput;
        desc.pBuildFlags = (*p_desc).pBuildFlags;
        desc.flags = 0;

        zeGraphQueryNetworkCreate2(h_context, h_device, &desc, ph_graph_query_network)
    }
}

/// api/ext/ze_graph.cpp:719-734 zeGraphQueryNetworkDestroy.
#[no_mangle]
pub unsafe extern "C" fn zeGraphQueryNetworkDestroy(
    h_graph_query_network: ze_graph_query_network_handle_t,
) -> ze_result_t {
    unsafe {
        if h_graph_query_network.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle_mut::<QueryNetwork>(h_graph_query_network)
            .expect("bad query network handle")
            .destroy()
    }
}

/// api/ext/ze_graph.cpp:736-755 zeGraphQueryNetworkGetSupportedLayers.
#[no_mangle]
pub unsafe extern "C" fn zeGraphQueryNetworkGetSupportedLayers(
    h_graph_query_network: ze_graph_query_network_handle_t,
    p_size: *mut usize,
    p_supported_layers: *mut c_char,
) -> ze_result_t {
    unsafe {
        if h_graph_query_network.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<QueryNetwork>(h_graph_query_network)
            .expect("bad query network handle")
            .get_supported_layers(p_size, p_supported_layers)
    }
}

/// api/ext/ze_graph.cpp:757-774 zeGraphBuildLogGetString — the hGraph!=null
/// case is the success path (no logs from compiler).
#[no_mangle]
pub unsafe extern "C" fn zeGraphBuildLogGetString(
    h_graph: ze_graph_handle_t,
    p_size: *mut u32,
    p_build_log: *mut c_char,
) -> ze_result_t {
    unsafe {
        if !h_graph.is_null() {
            // Case when the graph creation was successful, no logs from compiler
            return ZE_RESULT_SUCCESS;
        }
        Graph::get_log_string(p_size, p_build_log)
    }
}

/// api/ext/ze_graph.cpp:776-808 zeGraphCreate2.
#[no_mangle]
pub unsafe extern "C" fn zeGraphCreate2(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    desc: *const ze_graph_desc_2_t,
    ph_graph: *mut ze_graph_handle_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() || h_context.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*desc).stype,
            (*desc).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_DESC_2,
            &[ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_CONTEXT,
            h_context,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        Graph::create(h_context, h_device, desc, ph_graph, std::ptr::null_mut())
    }
}

/// api/ext/ze_graph.cpp:810-844 zeGraphQueryNetworkCreate2.
#[no_mangle]
pub unsafe extern "C" fn zeGraphQueryNetworkCreate2(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    desc: *const ze_graph_desc_2_t,
    ph_graph_query_network: *mut ze_graph_query_network_handle_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() || h_context.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*desc).stype,
            (*desc).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_DESC_2,
            &[ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_CONTEXT,
            h_context,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        QueryNetwork::create(h_context, h_device, desc, ph_graph_query_network)
    }
}

/// api/ext/ze_graph.cpp:846-867 zeGraphQueryContextMemory.
#[no_mangle]
pub unsafe extern "C" fn zeGraphQueryContextMemory(
    h_context: ze_context_handle_t,
    type_: u32,
    query: *mut ze_graph_memory_query_t,
) -> ze_result_t {
    unsafe {
        if h_context.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_CONTEXT,
            h_context,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        from_handle::<Context>(h_context)
            .expect("bad context handle")
            .query_context_memory(type_, query)
    }
}

/// api/ext/ze_graph.cpp:869-887 zeGraphProfilingPoolCreate.
#[no_mangle]
pub unsafe extern "C" fn zeGraphProfilingPoolCreate(
    h_graph: ze_graph_handle_t,
    count: u32,
    ph_profiling_pool: *mut crate::l0::profiling_data::Handle,
) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Graph>(h_graph)
            .expect("bad graph handle")
            .create_profiling_pool(count, ph_profiling_pool)
    }
}

/// api/ext/ze_graph.cpp:889-904 zeGraphProfilingPoolDestroy.
#[no_mangle]
pub unsafe extern "C" fn zeGraphProfilingPoolDestroy(
    h_profiling_pool: crate::l0::profiling_data::Handle,
) -> ze_result_t {
    crate::l0::profiling_data::pool_destroy(h_profiling_pool)
}

/// api/ext/ze_graph.cpp:906-925 zeGraphProfilingQueryCreate.
#[no_mangle]
pub unsafe extern "C" fn zeGraphProfilingQueryCreate(
    h_profiling_pool: crate::l0::profiling_data::Handle,
    index: u32,
    ph_profiling_query: *mut crate::l0::profiling_data::Handle,
) -> ze_result_t {
    unsafe {
        if h_profiling_pool.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        crate::l0::profiling_data::pool_create_query(h_profiling_pool, index, ph_profiling_query)
    }
}

/// api/ext/ze_graph.cpp:927-942 zeGraphProfilingQueryDestroy.
#[no_mangle]
pub unsafe extern "C" fn zeGraphProfilingQueryDestroy(
    h_profiling_query: crate::l0::profiling_data::Handle,
) -> ze_result_t {
    crate::l0::profiling_data::query_destroy(h_profiling_query)
}

/// api/ext/ze_graph.cpp:944-964 zeGraphProfilingQueryGetData.
#[no_mangle]
pub unsafe extern "C" fn zeGraphProfilingQueryGetData(
    h_profiling_query: crate::l0::profiling_data::Handle,
    type_: u32,
    p_size: *mut u32,
    p_data: *mut u8,
) -> ze_result_t {
    unsafe {
        if h_profiling_query.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        crate::l0::profiling_data::query_get_data(h_profiling_query, type_, p_size, p_data)
    }
}

/// api/ext/ze_graph.cpp:966-1006 zeDeviceGetProfilingDataProperties.
#[no_mangle]
pub unsafe extern "C" fn zeDeviceGetProfilingDataProperties(
    h_device: ze_device_handle_t,
    p_device_profiling_data_properties: *mut crate::l0::profiling_data::ze_device_profiling_data_properties_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if p_device_profiling_data_properties.is_null() {
            log_e!("Invalid device profiling data properties pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if get_instance()
            .lock()
            .unwrap()
            .get_env_variables()
            .extension_validation
        {
            if (*p_device_profiling_data_properties).stype
                != crate::l0::profiling_data::ZE_STRUCTURE_TYPE_DEVICE_PROFILING_DATA_PROPERTIES
            {
                log_e!("Invalid device profiling data properties stype");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            if !(*p_device_profiling_data_properties).pNext.is_null() {
                log_e!("pNext in device profiling data properties not supported");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        Graph::get_profiling_data_properties(p_device_profiling_data_properties)
    }
}

/// api/ext/ze_graph.cpp:1008-1027 zeGraphProfilingLogGetString.
#[no_mangle]
pub unsafe extern "C" fn zeGraphProfilingLogGetString(
    h_profiling_query: crate::l0::profiling_data::Handle,
    p_size: *mut u32,
    p_profiling_log: *mut c_char,
) -> ze_result_t {
    unsafe {
        if h_profiling_query.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        crate::l0::profiling_data::query_get_log_string(h_profiling_query, p_size, p_profiling_log)
    }
}

/// api/ext/ze_graph.cpp:1029-1055 zeGraphCompilerGetSupportedOptions.
#[no_mangle]
pub unsafe extern "C" fn zeGraphCompilerGetSupportedOptions(
    h_device: ze_device_handle_t,
    type_: u32,
    p_size: *mut usize,
    p_supported_options: *mut c_char,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if p_size.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        Graph::get_supported_options_npu(h_device, type_, p_size, p_supported_options)
    }
}

/// api/ext/ze_graph.cpp:1057-1083 zeGraphCompilerIsOptionSupported.
#[no_mangle]
pub unsafe extern "C" fn zeGraphCompilerIsOptionSupported(
    h_device: ze_device_handle_t,
    type_: u32,
    p_option: *const c_char,
    p_value: *const c_char,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if p_option.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        Graph::is_option_supported(h_device, type_, p_option, p_value)
    }
}

/// api/ext/ze_graph.cpp:1085-1119 zeGraphCreate3.
#[no_mangle]
pub unsafe extern "C" fn zeGraphCreate3(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    desc: *const ze_graph_desc_2_t,
    ph_graph: *mut ze_graph_handle_t,
    ph_graph_build_log: *mut ze_graph_build_log_handle_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() || h_context.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        let ret = validate_graph_structure(
            &(*desc).stype,
            (*desc).pNext,
            ZE_STRUCTURE_TYPE_GRAPH_DESC_2,
            &[ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH],
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_CONTEXT,
            h_context,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DEVICE,
            h_device,
            null_mut_out(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        Graph::create(h_context, h_device, desc, ph_graph, ph_graph_build_log)
    }
}

/// api/ext/ze_graph.cpp:1121-1139 zeGraphBuildLogGetString2.
#[no_mangle]
pub unsafe extern "C" fn zeGraphBuildLogGetString2(
    h_graph_build_log: ze_graph_build_log_handle_t,
    p_size: *mut u32,
    p_build_log: *mut c_char,
) -> ze_result_t {
    unsafe {
        if h_graph_build_log.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<GraphBuildLog>(h_graph_build_log)
            .expect("bad build log handle")
            .get_log_string(p_size, p_build_log)
    }
}

/// api/ext/ze_graph.cpp:1141-1155 zeGraphBuildLogDestroy.
#[no_mangle]
pub unsafe extern "C" fn zeGraphBuildLogDestroy(
    h_graph_build_log: ze_graph_build_log_handle_t,
) -> ze_result_t {
    unsafe {
        if h_graph_build_log.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle_mut::<GraphBuildLog>(h_graph_build_log)
            .expect("bad build log handle")
            .destroy()
    }
}

/// api/ext/ze_graph.cpp:1179-1193 zeGraphEvict — NOP (lack of kernel module
/// driver support for memory eviction).
#[no_mangle]
pub unsafe extern "C" fn zeGraphEvict(h_graph: ze_graph_handle_t) -> ze_result_t {
    unsafe {
        if h_graph.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        ZE_RESULT_SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// ze_graph_ext.h layout pins (the l0diff harness reads these through
    /// the real loader ABI).
    #[test]
    fn graph_ext_layout_pins() {
        assert_eq!(size_of::<ze_graph_desc_t>(), 48);
        assert_eq!(size_of::<ze_graph_desc_2_t>(), 56);
        assert_eq!(offset_of!(ze_graph_desc_2_t, format), 16);
        assert_eq!(offset_of!(ze_graph_desc_2_t, inputSize), 24);
        assert_eq!(offset_of!(ze_graph_desc_2_t, pInput), 32);
        assert_eq!(offset_of!(ze_graph_desc_2_t, pBuildFlags), 40);
        assert_eq!(offset_of!(ze_graph_desc_2_t, flags), 48);

        assert_eq!(size_of::<ze_graph_properties_t>(), 24);
        assert_eq!(size_of::<ze_graph_properties_2_t>(), 24);
        assert_eq!(size_of::<ze_graph_properties_3_t>(), 32);
        assert_eq!(offset_of!(ze_graph_properties_3_t, flags), 24);

        // l0diff prints name/type/netPrec/netLayout/devPrec/dims[4].
        assert_eq!(size_of::<ze_graph_argument_properties_t>(), 312);
        assert_eq!(offset_of!(ze_graph_argument_properties_t, name), 16);
        assert_eq!(offset_of!(ze_graph_argument_properties_t, type_), 272);
        assert_eq!(offset_of!(ze_graph_argument_properties_t, dims), 276);
        assert_eq!(
            offset_of!(ze_graph_argument_properties_t, networkPrecision),
            296
        );
        assert_eq!(
            offset_of!(ze_graph_argument_properties_t, networkLayout),
            300
        );
        assert_eq!(
            offset_of!(ze_graph_argument_properties_t, devicePrecision),
            304
        );
        assert_eq!(
            offset_of!(ze_graph_argument_properties_t, deviceLayout),
            308
        );

        assert_eq!(size_of::<ze_graph_argument_properties_2_t>(), 320);
        assert_eq!(
            offset_of!(ze_graph_argument_properties_2_t, quantReverseScale),
            312
        );
        assert_eq!(
            offset_of!(ze_graph_argument_properties_2_t, quantZeroPoint),
            316
        );
        // props_3: name(256) type(4) dims(20) prec/layout(16) quant(4+1 pad 3)
        // dims_count @ 336, debug_friendly_name @ 340, tensor names @ 596,
        // count @ 8788 → 8792.
        assert_eq!(size_of::<ze_graph_argument_properties_3_t>(), 8776);
        assert_eq!(
            offset_of!(ze_graph_argument_properties_3_t, dims_count),
            320
        );
        assert_eq!(
            offset_of!(ze_graph_argument_properties_3_t, debug_friendly_name),
            324
        );
        assert_eq!(
            offset_of!(ze_graph_argument_properties_3_t, associated_tensor_names),
            580
        );
        assert_eq!(
            offset_of!(
                ze_graph_argument_properties_3_t,
                associated_tensor_names_count
            ),
            8772
        );
        assert_eq!(size_of::<ze_graph_argument_properties_4_t>(), 64);
        assert_eq!(offset_of!(ze_graph_argument_properties_4_t, dims), 28);

        assert_eq!(size_of::<ze_device_graph_properties_t>(), 32);
        assert_eq!(size_of::<ze_device_graph_properties_2_t>(), 56);
        assert_eq!(offset_of!(ze_device_graph_properties_2_t, elfVersion), 32);
        assert_eq!(
            offset_of!(ze_device_graph_properties_2_t, runtimeVersion),
            44
        );

        assert_eq!(size_of::<ze_graph_input_hash_t>(), 24);
        assert_eq!(offset_of!(ze_graph_input_hash_t, hash), 16);
        assert_eq!(size_of::<ze_graph_argument_value_strides_t>(), 40);
        assert_eq!(size_of::<ze_graph_memory_query_t>(), 16);
    }

    /// Enum/flag value pins against ze_graph_ext.h.
    #[test]
    fn graph_ext_value_pins() {
        assert_eq!(ZE_GRAPH_FORMAT_NATIVE, 0x1);
        assert_eq!(ZE_GRAPH_FORMAT_NGRAPH_LITE, 0x2);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_DESC, 0x2);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_DESC_2, 0xE);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES, 0x3);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2, 0x10);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_3, 0x11);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES, 0x4);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_2, 0xC);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3, 0xD);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4, 0x12);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH, 0x8);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES, 0x9);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_TENSOR, 0xA);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES, 0xB);
        assert_eq!(ZE_GRAPH_FLAG_ENABLE_PROFILING, 1 << 1);
        assert_eq!(ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT, 1 << 2);
        assert_eq!(ZE_GRAPH_PROPERTIES_FLAG_PRE_COMPILED, 1 << 2);
        assert_eq!(ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED, 1 << 4);
        assert_eq!(ZE_GRAPH_EXT_VERSION_CURRENT, 0x1_0015); // 1.21
                                                            // elf_parser.cpp:144-152 toVersion.
        let v = to_graph_version_info(0x0001_0002_0003_0004);
        assert_eq!(v.major, 0x0003); // bits 16-31
        assert_eq!(v.minor, 0x0004);
        assert_eq!(v.patch, 0);
    }

    /// graph.cpp:607-693 build-flags manipulation.
    #[test]
    fn build_flags_config_rules() {
        let mut flags = String::new();
        Graph::add_option_to_build_flags("PERF_COUNT", "YES", &mut flags);
        assert_eq!(flags, " --config PERF_COUNT=\"YES\"");
        Graph::add_option_to_build_flags("X", "2", &mut flags);
        assert_eq!(flags, " --config PERF_COUNT=\"YES\" X=\"2\"");

        // set_up_flags_from_env is env-gated; with no env var it is a NOP.
        std::env::remove_var("ZE_INTEL_NPU_COMPILER_EXTRA_BUILD_FLAGS");
        let mut f2 = flags.clone();
        Graph::set_up_flags_from_env_variable(&mut f2);
        assert_eq!(f2, flags);
    }
}
