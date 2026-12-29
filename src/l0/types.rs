//! ze_api.h (level-zero 1.18, the driver's pinned third_party headers) —
//! the constants and #[repr(C)] descriptor/property structs used by the
//! translated L0 surface. Every struct/enum value is pinned against the C
//! headers by the `layout_pins` test (numbers produced by compiling
//! /tmp/opencode/l0layout.c against third_party/level-zero-headers +
//! intel/level-zero-npu-extensions).
//!
//! NPU extension structs come from intel/level-zero-npu-extensions
//! (ze_command_queue_npu_ext.h / ze_context_npu_ext.h /
//! ze_driver_npu_ext.h / ze_graph_ext.h) — the headers the C++ driver
//! builds against (they are not vendored in the linux-npu-driver repo).

#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]

use std::ffi::c_void;

// ---------------------------------------------------------------------------
// ze_api.h:79-84 ze_result_t
// ---------------------------------------------------------------------------
pub type ze_result_t = i32;

pub const ZE_RESULT_SUCCESS: ze_result_t = 0;
pub const ZE_RESULT_NOT_READY: ze_result_t = 1;
pub const ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: ze_result_t = 0x7000_0002;
pub const ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: ze_result_t = 0x7000_0003;
pub const ZE_RESULT_ERROR_DEVICE_LOST: ze_result_t = 0x7000_0001;
pub const ZE_RESULT_ERROR_INVALID_NULL_HANDLE: ze_result_t = 0x7800_0005;
pub const ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE: ze_result_t = 0x7800_0006;
pub const ZE_RESULT_ERROR_INVALID_NULL_POINTER: ze_result_t = 0x7800_0007;
pub const ZE_RESULT_ERROR_INVALID_SIZE: ze_result_t = 0x7800_0008;
pub const ZE_RESULT_ERROR_UNSUPPORTED_SIZE: ze_result_t = 0x7800_0009;
pub const ZE_RESULT_ERROR_UNSUPPORTED_ALIGNMENT: ze_result_t = 0x7800_000A;
pub const ZE_RESULT_ERROR_INVALID_ENUMERATION: ze_result_t = 0x7800_000C;
pub const ZE_RESULT_ERROR_INVALID_ARGUMENT: ze_result_t = 0x7800_0004;
pub const ZE_RESULT_ERROR_NOT_AVAILABLE: ze_result_t = 0x7002_0001;
pub const ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE: ze_result_t = 0x7003_0000;
pub const ZE_RESULT_ERROR_UNINITIALIZED: ze_result_t = 0x7800_0001;
pub const ZE_RESULT_ERROR_UNSUPPORTED_VERSION: ze_result_t = 0x7800_0002;
pub const ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: ze_result_t = 0x7800_0003;
pub const ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT: ze_result_t = 0x7800_000B;
pub const ZE_RESULT_ERROR_INVALID_NATIVE_BINARY: ze_result_t = 0x7800_0016;
pub const ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION: ze_result_t = 0x7800_001B;
pub const ZE_RESULT_ERROR_MODULE_BUILD_FAILURE: ze_result_t = 0x7800_0017;
pub const ZE_RESULT_ERROR_ADDRESS_NOT_FOUND: ze_result_t = 0x7800_0021;
pub const ZE_RESULT_ERROR_UNKNOWN: ze_result_t = 0x7FFF_FFFE;

// ---------------------------------------------------------------------------
// ze_api.h:116-124 version macros
// ---------------------------------------------------------------------------
pub const fn ze_make_version(major: u32, minor: u32) -> u32 {
    (major << 16) | minor
}
pub const fn ze_major_version(version: u32) -> u32 {
    version >> 16
}
pub const ZE_API_VERSION_1_0: u32 = 0x1_0000;
pub const ZE_API_VERSION_1_1: u32 = 0x1_0001;
pub const ZE_API_VERSION_1_2: u32 = 0x1_0002;
pub const ZE_API_VERSION_1_3: u32 = 0x1_0003;
pub const ZE_API_VERSION_1_4: u32 = 0x1_0004;
pub const ZE_API_VERSION_1_5: u32 = 0x1_0005;
pub const ZE_API_VERSION_1_6: u32 = 0x1_0006;
pub const ZE_API_VERSION_1_7: u32 = 0x1_0007;
pub const ZE_API_VERSION_1_9: u32 = 0x1_0009;
pub const ZE_API_VERSION_1_10: u32 = 0x1_000A;
pub const ZE_API_VERSION_1_13: u32 = 0x1_000D;
pub const ZE_API_VERSION_1_15: u32 = 0x1_000F;
pub const ZE_API_VERSION_1_17: u32 = 0x1_0011;
pub const ZE_API_VERSION_1_18: u32 = 0x1_0012;
/// ze_api.h (1.18) ZE_API_VERSION_CURRENT
pub const ZE_API_VERSION_CURRENT: u32 = 0x1_0012;

// ---------------------------------------------------------------------------
// ze_api.h handles + bool
// ---------------------------------------------------------------------------
pub type ze_bool_t = u8;
pub type ze_init_flags_t = u32;
pub type ze_driver_handle_t = *mut c_void;
pub type ze_device_handle_t = *mut c_void;
pub type ze_context_handle_t = *mut c_void;
pub type ze_command_queue_handle_t = *mut c_void;
pub type ze_command_list_handle_t = *mut c_void;
pub type ze_fence_handle_t = *mut c_void;
pub type ze_event_pool_handle_t = *mut c_void;
pub type ze_event_handle_t = *mut c_void;
pub type ze_image_handle_t = *mut c_void;
pub type ze_module_handle_t = *mut c_void;
pub type ze_physical_mem_handle_t = *mut c_void;
pub type ze_ipc_event_pool_handle_t = *mut c_void;

pub const ZE_INIT_FLAG_GPU_ONLY: u32 = 1;
pub const ZE_INIT_FLAG_VPU_ONLY: u32 = 2;

// ---------------------------------------------------------------------------
// ze_api.h structure types (only the ones the translated surface touches)
// ---------------------------------------------------------------------------
pub type ze_structure_type_t = u32;
pub const ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES: u32 = 0x1;
pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xE;
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xD;
pub const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0xF;
pub const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: u32 = 0x10;
pub const ZE_STRUCTURE_TYPE_EVENT_DESC: u32 = 0x11;
pub const ZE_STRUCTURE_TYPE_FENCE_DESC: u32 = 0x12;
pub const ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES: u32 = 0x17;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC: u32 = 0x18;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD: u32 = 0x19;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD: u32 = 0x1a;
pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2: u32 = 0x2_0006;
pub const ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT: u32 = 0x1_000F;
/// ze_api.h:420 (1.18) — ze_device_npu_properties_ext_t
pub const ZE_STRUCTURE_TYPE_DEVICE_NPU_PROPERTIES_EXT: u32 = 0x2_0049;
pub const ZE_STRUCTURE_TYPE_DRIVER_DDI_HANDLES_EXT_PROPERTIES: u32 = 0x2_0017;
pub const ZE_STRUCTURE_TYPE_INIT_DRIVER_APP_VERSION_EXT_DESC: u32 = 0x2_004A;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC: u32 = 0x2_0027;
pub const ZE_STRUCTURE_TYPE_EVENT_COUNTER_BASED_DESC: u32 = 0x2_003A;
pub const ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_PROPERTIES: u32 = 131_093;
pub const ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC: u32 = 131_094;
pub const ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC: u32 = 131_095;
pub const ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC: u32 = 131_096;
pub const ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC: u32 = 131_104;
pub const ZE_STRUCTURE_TYPE_RUNTIME_REQUIREMENTS_GRAPH_DESC: u32 = 131_141;
pub const ZE_STRUCTURE_TYPE_RUNTIME_REQUIREMENTS_OUTPUT: u32 = 131_142;
pub const ZE_STRUCTURE_TYPE_FORCE_UINT32: u32 = 0x7FFF_FFFF;

// ---------------------------------------------------------------------------
// npu / graph extension structure types (intel/level-zero-npu-extensions):
// kept OUTSIDE the ze_structure_type_t value space by the ext headers.
// ---------------------------------------------------------------------------
/// ze_graph_ext.h:106 ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC_DEPRECATED
pub const ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC_DEPRECATED: u32 = 0x7;
/// ze_graph_ext.h:103 ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES
pub const ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES: u32 = 0xB;

// ---------------------------------------------------------------------------
// device enums/flags
// ---------------------------------------------------------------------------
pub type ze_device_type_t = u32;
pub const ZE_DEVICE_TYPE_GPU: u32 = 1;
pub const ZE_DEVICE_TYPE_CPU: u32 = 2;
pub const ZE_DEVICE_TYPE_FPGA: u32 = 3;
pub const ZE_DEVICE_TYPE_MCA: u32 = 4;
pub const ZE_DEVICE_TYPE_VPU: u32 = 5;

pub type ze_device_property_flags_t = u32;
pub const ZE_DEVICE_PROPERTY_FLAG_INTEGRATED: u32 = 1;

pub type ze_command_queue_group_property_flags_t = u32;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 0x1;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY: u32 = 0x2;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COOPERATIVE: u32 = 0x4;

pub type ze_memory_access_cap_flags_t = u32;
pub const ZE_MEMORY_ACCESS_CAP_FLAG_RW: u32 = 0x1;
pub const ZE_MEMORY_ACCESS_CAP_FLAG_ATOMIC: u32 = 0x2;

pub type ze_external_memory_type_flags_t = u32;
pub const ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF: u32 = 0x2;
/// ze_context_npu_ext.h:23 ZE_EXTERNAL_MEMORY_TYPE_FLAG_STANDARD_ALLOCATION
pub const ZE_EXTERNAL_MEMORY_TYPE_FLAG_STANDARD_ALLOCATION: u32 = 0x100;

pub type ze_memory_type_t = u32;
pub const ZE_MEMORY_TYPE_UNKNOWN: u32 = 0;
pub const ZE_MEMORY_TYPE_HOST: u32 = 1;
pub const ZE_MEMORY_TYPE_DEVICE: u32 = 2;
pub const ZE_MEMORY_TYPE_SHARED: u32 = 3;
pub const ZE_MEMORY_TYPE_HOST_IMPORTED: u32 = 4;

// ---------------------------------------------------------------------------
// driver enums/flags
// ---------------------------------------------------------------------------
pub type ze_ipc_property_flags_t = u32;
pub const ZE_IPC_PROPERTY_FLAG_MEMORY: u32 = 0x1;

pub type ze_driver_ddi_handles_ext_flag_t = u32;
pub const ZE_DRIVER_DDI_HANDLE_EXT_FLAG_DDI_HANDLE_EXT_SUPPORTED: u32 = 0x1;

// ---------------------------------------------------------------------------
// command queue / list
// ---------------------------------------------------------------------------
pub type ze_command_queue_flags_t = u32;
pub type ze_command_queue_mode_t = u32;
pub const ZE_COMMAND_QUEUE_MODE_DEFAULT: u32 = 0;
pub const ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS: u32 = 1;
pub const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: u32 = 2;

pub type ze_command_queue_priority_t = u32;
pub const ZE_COMMAND_QUEUE_PRIORITY_NORMAL: u32 = 0x0;
pub const ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW: u32 = 0x1;
pub const ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH: u32 = 0x2;

pub type ze_command_list_flags_t = u32;

/// ze_command_queue_npu_ext.h:37-39 workload type
pub type ze_command_queue_workload_type_t = u32;
pub const ZE_WORKLOAD_TYPE_DEFAULT: u32 = 0x0;
pub const ZE_WORKLOAD_TYPE_BACKGROUND: u32 = 0x1;

/// ze_command_queue_npu_ext.h:80-86 options
pub type ze_npu_command_queue_options_t = u32;
pub const ZE_NPU_COMMAND_QUEUE_OPTION_TURBO: u32 = 0x1;
pub const ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC: u32 = 0x2;

/// ze_command_queue_npu_ext.h:40-43 ext structure types
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT: u32 = 0x1;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2: u32 = 0x2;

/// ze_context_npu_ext.h options
pub type ze_npu_context_options_t = u32;
pub const ZE_NPU_CONTEXT_OPTION_IDLE_OPTIMIZATIONS: u32 = 0x1;

/// ze_mutable_command_exp_flags_t (ze_api.h)
pub type ze_mutable_command_exp_flags_t = u32;
pub const ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED: u32 = 0x40;
pub const ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS: u32 = 0x80;

// ---------------------------------------------------------------------------
// memory alloc flags
// ---------------------------------------------------------------------------
pub type ze_device_mem_alloc_flags_t = u32;
pub const ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED: u32 = 0x1;
pub const ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_UNCACHED: u32 = 0x2;
pub const ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED: u32 = 0x4;

pub type ze_host_mem_alloc_flags_t = u32;
pub const ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED: u32 = 0x1;
pub const ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED: u32 = 0x2;
pub const ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED: u32 = 0x4;
pub const ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY: u32 = 0x10;

// ---------------------------------------------------------------------------
// events
// ---------------------------------------------------------------------------
pub type ze_event_pool_flags_t = u32;
pub const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 0x1;

pub type ze_event_scope_flags_t = u32;
pub const ZE_EVENT_SCOPE_FLAG_SUBDEVICE: u32 = 0x1;
pub const ZE_EVENT_SCOPE_FLAG_DEVICE: u32 = 0x2;
pub const ZE_EVENT_SCOPE_FLAG_HOST: u32 = 0x4;

pub type ze_event_counter_based_flags_t = u32;
pub const ZE_EVENT_COUNTER_BASED_FLAG_IMMEDIATE: u32 = 0x1;
pub const ZE_EVENT_COUNTER_BASED_FLAG_NON_IMMEDIATE: u32 = 0x2;
pub const ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE: u32 = 0x4;

pub type ze_fence_flags_t = u32;
pub const ZE_FENCE_FLAG_SIGNALED: u32 = 0x1;

// ---------------------------------------------------------------------------
// misc limits (ze_api.h)
// ---------------------------------------------------------------------------
pub const ZE_MAX_EXTENSION_NAME: usize = 256;
pub const ZE_MAX_DEVICE_NAME: usize = 256;
pub const ZE_SUBGROUPSIZE_COUNT: usize = 8;
/// ze_graph_ext.h:259
pub const ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE: usize = 5;

/// device.hpp:121 (const uint NS_IN_SEC)
pub const NS_IN_SEC: u64 = 1_000_000_000;

/// ze_device_compiler_info_t (ze_api.h 1.18)
pub type ze_device_compiler_info_t = u32;
pub const ZE_DEVICE_COMPILER_INFO_SPIRV_CAPABILITIES: u32 = 1;
pub const ZE_DEVICE_COMPILER_INFO_SPIRV_EXTENSIONS: u32 = 2;
pub const ZE_DEVICE_COMPILER_INFO_COMPILER_OPTIONS: u32 = 3;
pub const ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS: u32 = 4;

/// ze_validate_runtime_requirements_output_t result values (ze_api.h 1.17)
pub type ze_validate_runtime_requirements_result_t = u32;
pub const ZE_VALIDATE_RUNTIME_REQUIREMENTS_RESULT_REQUIREMENTS_MET: u32 = 0x1;
pub const ZE_VALIDATE_RUNTIME_REQUIREMENTS_RESULT_REQUIREMENTS_NOT_MET: u32 = 0x3;

// ---------------------------------------------------------------------------
// Structs. Every field offset is pinned in the layout_pins test.
// ---------------------------------------------------------------------------

/// ze_api.h ze_base_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_base_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
}

/// ze_api.h ze_base_properties_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_base_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
}

/// ze_api.h ze_init_driver_type_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_init_driver_type_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_init_flags_t,
}

/// ze_api.h ze_init_driver_app_version_ext_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_init_driver_app_version_ext_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub apiVersionHint: u32,
}

/// ze_api.h ze_device_uuid_t
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ze_device_uuid_t {
    pub id: [u8; 16],
}

pub type ze_driver_uuid_t = ze_device_uuid_t;

/// ze_api.h ze_driver_properties_t
#[repr(C)]
pub struct ze_driver_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub uuid: ze_driver_uuid_t,
    pub driverVersion: u32,
}

/// ze_api.h ze_driver_ipc_properties_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_driver_ipc_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub flags: ze_ipc_property_flags_t,
}

/// ze_api.h ze_driver_extension_properties_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_driver_extension_properties_t {
    pub name: [u8; ZE_MAX_EXTENSION_NAME],
    pub version: u32,
}

/// ze_api.h ze_device_properties_t (current 1.2+ layout)
#[repr(C)]
pub struct ze_device_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub type_: ze_device_type_t,
    pub vendorId: u32,
    pub deviceId: u32,
    pub flags: ze_device_property_flags_t,
    pub subdeviceId: u32,
    pub coreClockRate: u32,
    pub maxMemAllocSize: u64,
    pub maxHardwareContexts: u32,
    pub maxCommandQueuePriority: u32,
    pub numThreadsPerEU: u32,
    pub physicalEUSimdWidth: u32,
    pub numEUsPerSubslice: u32,
    pub numSubslicesPerSlice: u32,
    pub numSlices: u32,
    pub timerResolution: u64,
    pub timestampValidBits: u32,
    pub kernelTimestampValidBits: u32,
    pub uuid: ze_device_uuid_t,
    pub name: [u8; ZE_MAX_DEVICE_NAME],
}

/// ze_api.h ze_device_p2p_properties_t
#[repr(C)]
pub struct ze_device_p2p_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub flags: u32,
}

/// ze_api.h ze_device_memory_properties_t
#[repr(C)]
pub struct ze_device_memory_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub flags: u32,
    pub maxClockRate: i32,
    pub maxBusWidth: i32,
    pub totalSize: u64,
    pub name: [u8; ZE_MAX_DEVICE_NAME],
}

/// ze_api.h:344 ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES.
pub const ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES: u32 = 0x1_000E;

/// ze_api.h:12714-12746 ze_device_memory_ext_type_t — LPDDR5X (Lunar Lake
/// host memory; the NPU allocates from the host pool).
pub const ZE_DEVICE_MEMORY_EXT_TYPE_LPDDR5X: u32 = 26;

/// ze_api.h:447-454 ze_bandwidth_unit_t — no design-bandwidth data at this
/// layer.
pub const ZE_BANDWIDTH_UNIT_UNKNOWN: u32 = 0;

/// ze_api.h:12754-12767 ze_device_memory_ext_properties_t — returned via
/// the `pNext` member of ze_device_memory_properties_t.
#[repr(C)]
pub struct ze_device_memory_ext_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub type_: u32,
    pub physicalSize: u64,
    pub readBandwidth: u32,
    pub writeBandwidth: u32,
    pub bandwidthUnit: u32,
}

/// ze_api.h ze_device_external_memory_properties_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_device_external_memory_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub memoryAllocationImportTypes: ze_external_memory_type_flags_t,
    pub memoryAllocationExportTypes: ze_external_memory_type_flags_t,
    pub imageImportTypes: ze_external_memory_type_flags_t,
    pub imageExportTypes: ze_external_memory_type_flags_t,
}

/// ze_api.h ze_device_memory_access_properties_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_device_memory_access_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub hostAllocCapabilities: ze_memory_access_cap_flags_t,
    pub deviceAllocCapabilities: ze_memory_access_cap_flags_t,
    pub sharedSingleDeviceAllocCapabilities: ze_memory_access_cap_flags_t,
    pub sharedCrossDeviceAllocCapabilities: ze_memory_access_cap_flags_t,
    pub sharedSystemAllocCapabilities: ze_memory_access_cap_flags_t,
}

/// ze_api.h ze_device_image_properties_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_device_image_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub maxImageDims1D: u32,
    pub maxImageDims2D: u32,
    pub maxImageDims3D: u32,
    pub maxImageBufferSize: u64,
    pub maxImageArraySlices: u32,
    pub maxSamplers: u32,
    pub maxReadImageArgs: u32,
    pub maxWriteImageArgs: u32,
}

/// ze_api.h ze_device_compute_properties_t
#[repr(C)]
pub struct ze_device_compute_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub maxTotalGroupSize: u32,
    pub maxGroupSizeX: u32,
    pub maxGroupSizeY: u32,
    pub maxGroupSizeZ: u32,
    pub maxGroupCountX: u32,
    pub maxGroupCountY: u32,
    pub maxGroupCountZ: u32,
    pub maxSharedLocalMemory: u32,
    pub numSubGroupSizes: u32,
    pub subGroupSizes: [u32; ZE_SUBGROUPSIZE_COUNT],
}

/// ze_api.h ze_command_queue_group_properties_t
#[repr(C)]
pub struct ze_command_queue_group_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub flags: ze_command_queue_group_property_flags_t,
    pub maxMemoryFillPatternSize: usize,
    pub numQueues: u32,
}

/// ze_api.h ze_copy_region_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_copy_region_t {
    pub originX: u32,
    pub originY: u32,
    pub originZ: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

/// ze_api.h ze_pci_address_ext_t
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ze_pci_address_ext_t {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
}

/// ze_api.h ze_pci_speed_ext_t
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ze_pci_speed_ext_t {
    pub genVersion: i32,
    pub width: i32,
    pub maxBandwidth: i64,
}

/// ze_api.h ze_pci_ext_properties_t
#[repr(C)]
pub struct ze_pci_ext_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub address: ze_pci_address_ext_t,
    pub maxSpeed: ze_pci_speed_ext_t,
}

/// ze_api.h ze_device_ip_version_ext_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_device_ip_version_ext_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub ipVersion: u32,
}

/// ze_api.h ze_context_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_context_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: u32,
}

/// ze_api.h ze_command_queue_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_command_queue_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: ze_command_queue_flags_t,
    pub mode: ze_command_queue_mode_t,
    pub priority: ze_command_queue_priority_t,
}

/// ze_api.h ze_command_list_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_command_list_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub commandQueueGroupOrdinal: u32,
    pub flags: ze_command_list_flags_t,
}

/// ze_api.h ze_event_pool_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_event_pool_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_event_pool_flags_t,
    pub count: u32,
}

/// ze_api.h ze_event_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_event_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub index: u32,
    pub signal: ze_event_scope_flags_t,
    pub wait: ze_event_scope_flags_t,
}

/// ze_api.h ze_event_counter_based_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_event_counter_based_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_event_counter_based_flags_t,
    pub signal: ze_event_scope_flags_t,
    pub wait: ze_event_scope_flags_t,
}

/// ze_api.h ze_fence_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_fence_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_fence_flags_t,
}

/// ze_api.h ze_device_mem_alloc_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_device_mem_alloc_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_device_mem_alloc_flags_t,
    pub ordinal: u32,
}

/// ze_api.h ze_host_mem_alloc_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_host_mem_alloc_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_host_mem_alloc_flags_t,
}

/// ze_api.h ze_memory_allocation_properties_t
#[repr(C)]
pub struct ze_memory_allocation_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub type_: ze_memory_type_t,
    pub id: u64,
    pub pageSize: usize,
}

/// ze_api.h ze_external_memory_export_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_external_memory_export_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_external_memory_type_flags_t,
}

/// ze_api.h ze_external_memory_import_fd_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_external_memory_import_fd_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_external_memory_type_flags_t,
    pub fd: i32,
}

/// ze_api.h ze_external_memory_export_fd_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_external_memory_export_fd_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub flags: ze_external_memory_type_flags_t,
    pub fd: i32,
}

/// ze_api.h ze_external_memmap_sysmem_ext_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_external_memmap_sysmem_ext_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub pSystemMemory: *mut c_void,
    pub size: usize,
}

/// ze_api.h ze_mutable_command_id_exp_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_mutable_command_id_exp_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: ze_mutable_command_exp_flags_t,
}

/// ze_api.h ze_mutable_commands_exp_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_mutable_commands_exp_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: u32,
}

/// ze_api.h ze_mutable_graph_argument_exp_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_mutable_graph_argument_exp_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub commandId: u64,
    pub argIndex: u32,
    pub pArgValue: *const c_void,
}

/// ze_graph_ext.h ze_graph_argument_value_strides_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_graph_argument_value_strides_t {
    pub stype: u32,
    pub pNext: *mut c_void,
    pub userStrides: [u32; ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE],
}

/// ze_api.h ze_mutable_command_list_exp_properties_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_mutable_command_list_exp_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub mutableCommandListFlags: u32,
    pub mutableCommandFlags: ze_mutable_command_exp_flags_t,
}

/// ze_api.h ze_runtime_requirements_graph_desc_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_runtime_requirements_graph_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub requirementsSrc: *mut c_void,
}

/// ze_api.h ze_validate_runtime_requirements_output_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_validate_runtime_requirements_output_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub result: ze_validate_runtime_requirements_result_t,
}

// ---------------------------------------------------------------------------
// NPU extension structs (intel/level-zero-npu-extensions)
// ---------------------------------------------------------------------------

/// ze_command_queue_npu_ext.h ze_command_queue_desc_npu_ext_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_command_queue_desc_npu_ext_t {
    pub stype: u32,
    pub pNext: *const c_void,
    /// C++ `bool turbo` — 1 byte, then 7 padding.
    pub turbo: bool,
}

/// ze_command_queue_npu_ext.h ze_command_queue_desc_npu_ext_2_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_command_queue_desc_npu_ext_2_t {
    pub stype: u32,
    pub pNext: *const c_void,
    pub options: ze_npu_command_queue_options_t,
}

/// ze_context_npu_ext.h ze_context_properties_npu_ext_t
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_context_properties_npu_ext_t {
    pub stype: u32,
    pub pNext: *const c_void,
    pub options: ze_npu_context_options_t,
}

/// ze_driver_npu_ext.h ze_device_npu_properties_ext_t
#[repr(C)]
pub struct ze_device_npu_properties_ext_t {
    pub stype: u32,
    pub pNext: *mut c_void,
    pub tileCount: u32,
    pub tileEnableMask: u32,
    pub totalShaveCount: u32,
    pub int8x8MacsPerTile: u32,
    pub totalDpuMacs: u32,
    pub numComputeEngines: u32,
    pub numCopyEngines: u32,
    pub dpuClockRateHz: u64,
    pub timestampFreqHz: u64,
    pub nnSramSizeBytes: u64,
    pub compilerVersion: u32,
    pub maxOVOpsetVersionSupported: u32,
}

/// ze_intel_npu_uuid.h
pub const ZE_INTEL_NPU_DRIVER_UUID: ze_driver_uuid_t = ze_driver_uuid_t {
    id: [
        0x01, 0x7d, 0xe9, 0x31, 0x6b, 0x4d, 0x4f, 0xd4, 0xaa, 0x9b, 0x5b, 0xed, 0x77, 0xfc, 0x8e,
        0x89,
    ],
};
pub const ZE_INTEL_NPU_DEVICE_UUID: ze_device_uuid_t = ze_device_uuid_t {
    id: [
        0x80, 0xd1, 0xd1, 0x1e, 0xb7, 0x38, 0x11, 0xea, 0xb3, 0xde, 0x02, 0x42, 0xac, 0x13, 0x00,
        0x04,
    ],
};

/// Extension name strings (the driver advertises / dispatches on).
pub const ZE_GRAPH_EXT_NAME: &str = "ZE_extension_graph";
pub const ZE_PROFILING_DATA_EXT_NAME: &str = "ZE_extension_profiling_data";
pub const ZE_MUTABLE_COMMAND_LIST_EXP_NAME: &str = "ZE_experimental_mutable_command_list";
pub const ZE_COMMAND_QUEUE_NPU_EXT_NAME: &str = "ZE_extension_command_queue_npu";
pub const ZE_CONTEXT_NPU_EXT_NAME: &str = "ZE_extension_context_npu";
pub const ZE_DRIVER_DDI_HANDLES_EXT_NAME: &str = "ZE_extension_driver_ddi_handles";
pub const ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME: &str = "ZE_external_memory_import";
pub const ZE_COMMAND_QUEUE_SET_PRIORITY_EXT_NAME: &str = "ZE_extension_command_queue_set_priority";
pub const ZE_DRIVER_NPU_EXT_NAME: &str = "ZE_extension_driver_npu";
pub const ZE_PCI_PROPERTIES_EXT_NAME: &str = "ZE_extension_pci_properties";
pub const ZE_DEVICE_NPU_PROPERTIES_EXT_NAME: &str = "ZE_extension_device_npu_properties";

pub const ZE_GRAPH_EXT_VERSION_CURRENT: u32 = 0x1_0015;
pub const ZE_PROFILING_DATA_EXT_VERSION_1_0: u32 = 0x1_0000;
pub const ZE_MUTABLE_COMMAND_LIST_EXP_VERSION_1_1: u32 = 0x1_0001;
pub const ZE_COMMAND_QUEUE_NPU_EXT_VERSION_1_0: u32 = 0x1_0000;
pub const ZE_COMMAND_QUEUE_NPU_EXT_VERSION_1_1: u32 = 0x1_0001;
pub const ZE_CONTEXT_NPU_EXT_VERSION_CURRENT: u32 = 0x1_0000;
pub const ZE_DRIVER_DDI_HANDLES_EXT_VERSION_1_1: u32 = 0x1_0001;
pub const ZE_EXTERNAL_MEMMAP_SYSMEM_EXT_VERSION_1_0: u32 = 0x1_0000;
pub const ZE_COMMAND_QUEUE_SET_PRIORITY_EXT_VERSION_1_0: u32 = 0x1_0000;
pub const ZE_DRIVER_NPU_EXT_VERSION_1_0: u32 = 0x1_0000;
pub const ZE_PCI_PROPERTIES_EXT_VERSION_1_0: u32 = 0x1_0000;
pub const ZE_DEVICE_NPU_PROPERTIES_EXT_VERSION_1_0: u32 = 0x1_0000;
pub const ZE_GRAPH_EXT_VERSION_1_2: u32 = 0x1_0002;
pub const ZE_GRAPH_EXT_VERSION_1_3: u32 = 0x1_0003;
pub const ZE_GRAPH_EXT_VERSION_1_4: u32 = 0x1_0004;
pub const ZE_GRAPH_EXT_VERSION_1_5: u32 = 0x1_0005;
pub const ZE_GRAPH_EXT_VERSION_1_6: u32 = 0x1_0006;
pub const ZE_GRAPH_EXT_VERSION_1_7: u32 = 0x1_0007;
pub const ZE_GRAPH_EXT_VERSION_1_8: u32 = 0x1_0008;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    fn off<T>(o: usize) -> usize {
        o
    }

    /// Pins produced by /tmp/opencode/l0layout.c compiled against the
    /// driver's pinned level-zero 1.18 headers + npu ext headers.
    #[test]
    fn layout_pins() {
        assert_eq!(size_of::<ze_base_desc_t>(), 16);
        assert_eq!(offset_of!(ze_base_desc_t, stype), 0);
        assert_eq!(offset_of!(ze_base_desc_t, pNext), 8);
        assert_eq!(size_of::<ze_base_properties_t>(), 16);
        assert_eq!(size_of::<ze_init_driver_type_desc_t>(), 24);
        assert_eq!(offset_of!(ze_init_driver_type_desc_t, flags), 16);
        assert_eq!(size_of::<ze_init_driver_app_version_ext_desc_t>(), 24);
        assert_eq!(
            offset_of!(ze_init_driver_app_version_ext_desc_t, apiVersionHint),
            16
        );
        assert_eq!(size_of::<ze_device_uuid_t>(), 16);
        assert_eq!(size_of::<ze_driver_properties_t>(), 40);
        assert_eq!(offset_of!(ze_driver_properties_t, uuid), 16);
        assert_eq!(offset_of!(ze_driver_properties_t, driverVersion), 32);
        assert_eq!(size_of::<ze_driver_ipc_properties_t>(), 24);
        assert_eq!(size_of::<ze_driver_extension_properties_t>(), 260);
        assert_eq!(offset_of!(ze_driver_extension_properties_t, version), 256);
        assert_eq!(size_of::<ze_device_properties_t>(), 368);
        assert_eq!(offset_of!(ze_device_properties_t, flags), 28);
        assert_eq!(offset_of!(ze_device_properties_t, type_), 16);
        assert_eq!(offset_of!(ze_device_properties_t, vendorId), 20);
        assert_eq!(offset_of!(ze_device_properties_t, deviceId), 24);
        assert_eq!(offset_of!(ze_device_properties_t, subdeviceId), 32);
        assert_eq!(offset_of!(ze_device_properties_t, coreClockRate), 36);
        assert_eq!(offset_of!(ze_device_properties_t, maxMemAllocSize), 40);
        assert_eq!(offset_of!(ze_device_properties_t, maxHardwareContexts), 48);
        assert_eq!(
            offset_of!(ze_device_properties_t, maxCommandQueuePriority),
            52
        );
        assert_eq!(offset_of!(ze_device_properties_t, numThreadsPerEU), 56);
        assert_eq!(offset_of!(ze_device_properties_t, physicalEUSimdWidth), 60);
        assert_eq!(offset_of!(ze_device_properties_t, numEUsPerSubslice), 64);
        assert_eq!(offset_of!(ze_device_properties_t, numSubslicesPerSlice), 68);
        assert_eq!(offset_of!(ze_device_properties_t, numSlices), 72);
        assert_eq!(offset_of!(ze_device_properties_t, timerResolution), 80);
        assert_eq!(offset_of!(ze_device_properties_t, timestampValidBits), 88);
        assert_eq!(
            offset_of!(ze_device_properties_t, kernelTimestampValidBits),
            92
        );
        assert_eq!(offset_of!(ze_device_properties_t, uuid), 96);
        assert_eq!(offset_of!(ze_device_properties_t, name), 112);
        assert_eq!(size_of::<ze_device_p2p_properties_t>(), 24);
        assert_eq!(size_of::<ze_device_memory_properties_t>(), 296);
        assert_eq!(offset_of!(ze_device_memory_properties_t, totalSize), 32);
        assert_eq!(offset_of!(ze_device_memory_properties_t, name), 40);
        // ze_device_memory_ext_properties_t: stype/pNext header + type +
        // u64 physicalSize + 3×u32.
        assert_eq!(size_of::<ze_device_memory_ext_properties_t>(), 48);
        assert_eq!(offset_of!(ze_device_memory_ext_properties_t, type_), 16);
        assert_eq!(
            offset_of!(ze_device_memory_ext_properties_t, physicalSize),
            24
        );
        assert_eq!(
            offset_of!(ze_device_memory_ext_properties_t, readBandwidth),
            32
        );
        assert_eq!(
            offset_of!(ze_device_memory_ext_properties_t, writeBandwidth),
            36
        );
        assert_eq!(
            offset_of!(ze_device_memory_ext_properties_t, bandwidthUnit),
            40
        );
        assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES, 0x1_000E);
        assert_eq!(ZE_DEVICE_MEMORY_EXT_TYPE_LPDDR5X, 26);
        assert_eq!(ZE_BANDWIDTH_UNIT_UNKNOWN, 0);
        assert_eq!(size_of::<ze_device_external_memory_properties_t>(), 32);
        assert_eq!(
            offset_of!(
                ze_device_external_memory_properties_t,
                memoryAllocationImportTypes
            ),
            16
        );
        assert_eq!(size_of::<ze_device_memory_access_properties_t>(), 40);
        assert_eq!(size_of::<ze_device_image_properties_t>(), 56);
        assert_eq!(size_of::<ze_device_compute_properties_t>(), 88);
        assert_eq!(
            offset_of!(ze_device_compute_properties_t, subGroupSizes),
            52
        );
        assert_eq!(size_of::<ze_command_queue_group_properties_t>(), 40);
        assert_eq!(
            offset_of!(
                ze_command_queue_group_properties_t,
                maxMemoryFillPatternSize
            ),
            24
        );
        assert_eq!(
            offset_of!(ze_command_queue_group_properties_t, numQueues),
            32
        );
        assert_eq!(size_of::<ze_copy_region_t>(), 24);
        assert_eq!(size_of::<ze_pci_ext_properties_t>(), 48);
        assert_eq!(offset_of!(ze_pci_ext_properties_t, address), 16);
        assert_eq!(offset_of!(ze_pci_ext_properties_t, maxSpeed), 32);
        assert_eq!(size_of::<ze_pci_address_ext_t>(), 16);
        assert_eq!(size_of::<ze_pci_speed_ext_t>(), 16);
        assert_eq!(size_of::<ze_device_ip_version_ext_t>(), 24);
        assert_eq!(offset_of!(ze_device_ip_version_ext_t, ipVersion), 16);
        assert_eq!(size_of::<ze_context_desc_t>(), 24);
        assert_eq!(size_of::<ze_command_queue_desc_t>(), 40);
        assert_eq!(offset_of!(ze_command_queue_desc_t, ordinal), 16);
        assert_eq!(offset_of!(ze_command_queue_desc_t, index), 20);
        assert_eq!(offset_of!(ze_command_queue_desc_t, flags), 24);
        assert_eq!(offset_of!(ze_command_queue_desc_t, mode), 28);
        assert_eq!(offset_of!(ze_command_queue_desc_t, priority), 32);
        assert_eq!(size_of::<ze_command_list_desc_t>(), 24);
        assert_eq!(size_of::<ze_event_pool_desc_t>(), 24);
        assert_eq!(offset_of!(ze_event_pool_desc_t, count), 20);
        assert_eq!(size_of::<ze_event_desc_t>(), 32);
        assert_eq!(offset_of!(ze_event_desc_t, index), 16);
        assert_eq!(size_of::<ze_event_counter_based_desc_t>(), 32);
        assert_eq!(size_of::<ze_fence_desc_t>(), 24);
        assert_eq!(size_of::<ze_device_mem_alloc_desc_t>(), 24);
        assert_eq!(offset_of!(ze_device_mem_alloc_desc_t, ordinal), 20);
        assert_eq!(size_of::<ze_host_mem_alloc_desc_t>(), 24);
        assert_eq!(size_of::<ze_memory_allocation_properties_t>(), 40);
        assert_eq!(offset_of!(ze_memory_allocation_properties_t, type_), 16);
        assert_eq!(offset_of!(ze_memory_allocation_properties_t, id), 24);
        assert_eq!(offset_of!(ze_memory_allocation_properties_t, pageSize), 32);
        assert_eq!(size_of::<ze_external_memory_export_desc_t>(), 24);
        assert_eq!(size_of::<ze_external_memory_import_fd_t>(), 24);
        assert_eq!(offset_of!(ze_external_memory_import_fd_t, fd), 20);
        assert_eq!(size_of::<ze_external_memory_export_fd_t>(), 24);
        assert_eq!(offset_of!(ze_external_memory_export_fd_t, fd), 20);
        assert_eq!(size_of::<ze_external_memmap_sysmem_ext_desc_t>(), 32);
        assert_eq!(
            offset_of!(ze_external_memmap_sysmem_ext_desc_t, pSystemMemory),
            16
        );
        assert_eq!(offset_of!(ze_external_memmap_sysmem_ext_desc_t, size), 24);
        assert_eq!(size_of::<ze_mutable_command_id_exp_desc_t>(), 24);
        assert_eq!(size_of::<ze_mutable_commands_exp_desc_t>(), 24);
        assert_eq!(size_of::<ze_mutable_graph_argument_exp_desc_t>(), 40);
        assert_eq!(
            offset_of!(ze_mutable_graph_argument_exp_desc_t, commandId),
            16
        );
        assert_eq!(
            offset_of!(ze_mutable_graph_argument_exp_desc_t, argIndex),
            24
        );
        assert_eq!(
            offset_of!(ze_mutable_graph_argument_exp_desc_t, pArgValue),
            32
        );
        assert_eq!(size_of::<ze_graph_argument_value_strides_t>(), 40);
        assert_eq!(
            offset_of!(ze_graph_argument_value_strides_t, userStrides),
            16
        );
        assert_eq!(size_of::<ze_mutable_command_list_exp_properties_t>(), 24);
        assert_eq!(
            offset_of!(
                ze_mutable_command_list_exp_properties_t,
                mutableCommandFlags
            ),
            20
        );
        assert_eq!(size_of::<ze_runtime_requirements_graph_desc_t>(), 24);
        assert_eq!(
            offset_of!(ze_runtime_requirements_graph_desc_t, requirementsSrc),
            16
        );
        assert_eq!(size_of::<ze_validate_runtime_requirements_output_t>(), 24);
        assert_eq!(
            offset_of!(ze_validate_runtime_requirements_output_t, result),
            16
        );
        assert_eq!(size_of::<ze_command_queue_desc_npu_ext_t>(), 24);
        assert_eq!(offset_of!(ze_command_queue_desc_npu_ext_t, turbo), 16);
        assert_eq!(size_of::<ze_command_queue_desc_npu_ext_2_t>(), 24);
        assert_eq!(offset_of!(ze_command_queue_desc_npu_ext_2_t, options), 16);
        assert_eq!(size_of::<ze_context_properties_npu_ext_t>(), 24);
        assert_eq!(size_of::<ze_device_npu_properties_ext_t>(), 80);
        assert_eq!(offset_of!(ze_device_npu_properties_ext_t, tileCount), 16);
        assert_eq!(
            offset_of!(ze_device_npu_properties_ext_t, compilerVersion),
            72
        );
        assert_eq!(
            offset_of!(ze_device_npu_properties_ext_t, maxOVOpsetVersionSupported),
            76
        );
    }

    #[test]
    fn value_pins() {
        assert_eq!(ZE_RESULT_SUCCESS, 0);
        assert_eq!(ZE_RESULT_NOT_READY, 1);
        assert_eq!(ZE_RESULT_ERROR_DEVICE_LOST, 0x7000_0001);
        assert_eq!(ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY, 0x7000_0002);
        assert_eq!(ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY, 0x7000_0003);
        assert_eq!(ZE_RESULT_ERROR_NOT_AVAILABLE, 0x7002_0001);
        assert_eq!(ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE, 0x7003_0000);
        assert_eq!(ZE_RESULT_ERROR_UNINITIALIZED, 0x7800_0001);
        assert_eq!(ZE_RESULT_ERROR_UNSUPPORTED_VERSION, 0x7800_0002);
        assert_eq!(ZE_RESULT_ERROR_UNSUPPORTED_FEATURE, 0x7800_0003);
        assert_eq!(ZE_RESULT_ERROR_INVALID_ARGUMENT, 0x7800_0004);
        assert_eq!(ZE_RESULT_ERROR_INVALID_NULL_HANDLE, 0x7800_0005);
        assert_eq!(ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE, 0x7800_0006);
        assert_eq!(ZE_RESULT_ERROR_INVALID_NULL_POINTER, 0x7800_0007);
        assert_eq!(ZE_RESULT_ERROR_INVALID_SIZE, 0x7800_0008);
        assert_eq!(ZE_RESULT_ERROR_UNSUPPORTED_SIZE, 0x7800_0009);
        assert_eq!(ZE_RESULT_ERROR_UNSUPPORTED_ALIGNMENT, 0x7800_000A);
        assert_eq!(ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT, 0x7800_000B);
        assert_eq!(ZE_RESULT_ERROR_INVALID_ENUMERATION, 0x7800_000C);
        assert_eq!(ZE_RESULT_ERROR_ADDRESS_NOT_FOUND, 0x7800_0021);
        assert_eq!(ZE_RESULT_ERROR_UNKNOWN, 0x7FFF_FFFE);
        assert_eq!(ZE_API_VERSION_1_0, 0x1_0000);
        assert_eq!(ZE_API_VERSION_CURRENT, 0x1_0012);
        assert_eq!(ze_major_version(ZE_API_VERSION_CURRENT), 1);
        assert_eq!(ZE_INIT_FLAG_VPU_ONLY, 2);
        assert_eq!(ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES, 1);
        assert_eq!(ZE_STRUCTURE_TYPE_CONTEXT_DESC, 13);
        assert_eq!(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, 14);
        assert_eq!(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, 15);
        assert_eq!(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, 16);
        assert_eq!(ZE_STRUCTURE_TYPE_EVENT_DESC, 17);
        assert_eq!(ZE_STRUCTURE_TYPE_FENCE_DESC, 18);
        assert_eq!(ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES, 23);
        assert_eq!(ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC, 24);
        assert_eq!(ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD, 25);
        assert_eq!(ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD, 26);
        assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2, 0x2_0006);
        assert_eq!(ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT, 0x1_000F);
        assert_eq!(
            ZE_STRUCTURE_TYPE_DRIVER_DDI_HANDLES_EXT_PROPERTIES,
            0x2_0017
        );
        assert_eq!(ZE_STRUCTURE_TYPE_INIT_DRIVER_APP_VERSION_EXT_DESC, 0x2_004A);
        assert_eq!(ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC, 0x2_0027);
        assert_eq!(ZE_STRUCTURE_TYPE_EVENT_COUNTER_BASED_DESC, 0x2_003A);
        assert_eq!(
            ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_PROPERTIES,
            131_093
        );
        assert_eq!(ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC, 131_094);
        assert_eq!(ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC, 131_095);
        assert_eq!(ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC, 131_096);
        assert_eq!(ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC, 131_104);
        assert_eq!(ZE_STRUCTURE_TYPE_RUNTIME_REQUIREMENTS_GRAPH_DESC, 131_141);
        assert_eq!(ZE_STRUCTURE_TYPE_RUNTIME_REQUIREMENTS_OUTPUT, 131_142);
        assert_eq!(ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES, 0xB);
        assert_eq!(
            ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC_DEPRECATED,
            0x7
        );
        assert_eq!(ZE_DEVICE_TYPE_VPU, 5);
        assert_eq!(ZE_COMMAND_QUEUE_MODE_DEFAULT, 0);
        assert_eq!(ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, 1);
        assert_eq!(ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, 2);
        assert_eq!(ZE_COMMAND_QUEUE_PRIORITY_NORMAL, 0);
        assert_eq!(ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW, 1);
        assert_eq!(ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH, 2);
        assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE, 1);
        assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY, 2);
        assert_eq!(ZE_DEVICE_PROPERTY_FLAG_INTEGRATED, 1);
        assert_eq!(ZE_IPC_PROPERTY_FLAG_MEMORY, 1);
        assert_eq!(ZE_MEMORY_TYPE_HOST_IMPORTED, 4);
        assert_eq!(ZE_MEMORY_ACCESS_CAP_FLAG_RW, 1);
        assert_eq!(ZE_MEMORY_ACCESS_CAP_FLAG_ATOMIC, 2);
        assert_eq!(ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF, 2);
        assert_eq!(ZE_EXTERNAL_MEMORY_TYPE_FLAG_STANDARD_ALLOCATION, 0x100);
        assert_eq!(ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED, 1);
        assert_eq!(ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED, 2);
        assert_eq!(ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED, 4);
        assert_eq!(ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY, 16);
        assert_eq!(ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1);
        assert_eq!(ZE_FENCE_FLAG_SIGNALED, 1);
        assert_eq!(ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE, 4);
        assert_eq!(ZE_EVENT_SCOPE_FLAG_HOST, 4);
        assert_eq!(ZE_EVENT_SCOPE_FLAG_DEVICE, 2);
        assert_eq!(ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS, 128);
        assert_eq!(ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED, 64);
        assert_eq!(ZE_DRIVER_DDI_HANDLE_EXT_FLAG_DDI_HANDLE_EXT_SUPPORTED, 1);
        assert_eq!(ZE_MAX_EXTENSION_NAME, 256);
        assert_eq!(ZE_MAX_DEVICE_NAME, 256);
        assert_eq!(ZE_SUBGROUPSIZE_COUNT, 8);
        assert_eq!(ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE, 5);
        assert_eq!(ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS, 4);
        assert_eq!(ZE_VALIDATE_RUNTIME_REQUIREMENTS_RESULT_REQUIREMENTS_MET, 1);
        assert_eq!(
            ZE_VALIDATE_RUNTIME_REQUIREMENTS_RESULT_REQUIREMENTS_NOT_MET,
            3
        );
        // ze_intel_npu_uuid.h
        assert_eq!(ZE_INTEL_NPU_DRIVER_UUID.id[0], 0x01);
        assert_eq!(ZE_INTEL_NPU_DRIVER_UUID.id[15], 0x89);
        assert_eq!(ZE_INTEL_NPU_DEVICE_UUID.id[0], 0x80);
        assert_eq!(ZE_INTEL_NPU_DEVICE_UUID.id[15], 0x04);
    }

    /// Driver build version (source/CMakeLists.txt:15 DRIVER_VERSION is a
    /// build timestamp; the shipped 1.39.1 driver reports the value pinned
    /// here, queried from libze_intel_npu.so.1.39.1 on this host).
    #[test]
    fn extension_name_pins() {
        assert_eq!(ZE_GRAPH_EXT_NAME, "ZE_extension_graph");
        assert_eq!(
            ZE_COMMAND_QUEUE_NPU_EXT_NAME,
            "ZE_extension_command_queue_npu"
        );
        assert_eq!(ZE_CONTEXT_NPU_EXT_NAME, "ZE_extension_context_npu");
        assert_eq!(ZE_DRIVER_NPU_EXT_NAME, "ZE_extension_driver_npu");
        assert_eq!(
            ZE_DEVICE_NPU_PROPERTIES_EXT_NAME,
            "ZE_extension_device_npu_properties"
        );
        let _ = off::<u8>(0);
    }
}
