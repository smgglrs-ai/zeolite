//! api/ze_ddi_tables.cpp + the zeGet*ProcAddrTable exports from
//! api/ze_{driver,device,context,cmdqueue,cmdlist,memory,event,fence}.cpp
//! and api/ze_misc.cpp (1:1). The tables are #[repr(C)] structs of
//! function pointers matching ze_ddi.h's dditable layouts exactly; sizes
//! are pinned against ze_ddi.h (l0layout probe).
//!
//! zet*/zes* (metric/sysman) ProcAddrTables are Stage 7b.

use std::ffi::c_void;

use crate::l0::types::*;

/// An opaque fn-pointer field: every dditable field is one pointer wide,
/// so the null-only misc tables (ze_misc.cpp) use this for fields the
/// driver never fills.
type Pfn = Option<unsafe extern "C" fn()>;

// ---------------------------------------------------------------------------
// Table struct declarations (ze_ddi.h field order). The core tables type
// the fields the driver installs; the rest use the opaque pointer.
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct ze_global_dditable_t {
    pub pfnInit: Option<unsafe extern "C" fn(flags: ze_init_flags_t) -> ze_result_t>,
    pub pfnInitDrivers: Option<
        unsafe extern "C" fn(
            pCount: *mut u32,
            phDrivers: *mut ze_driver_handle_t,
            desc: *mut ze_init_driver_type_desc_t,
        ) -> ze_result_t,
    >,
}

#[repr(C)]
pub struct ze_driver_dditable_t {
    pub pfnGet: Option<
        unsafe extern "C" fn(pCount: *mut u32, phDrivers: *mut ze_driver_handle_t) -> ze_result_t,
    >,
    pub pfnGetApiVersion:
        Option<unsafe extern "C" fn(hDriver: ze_driver_handle_t, version: *mut u32) -> ze_result_t>,
    pub pfnGetProperties: Option<
        unsafe extern "C" fn(
            hDriver: ze_driver_handle_t,
            pProperties: *mut ze_driver_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetIpcProperties: Option<
        unsafe extern "C" fn(
            hDriver: ze_driver_handle_t,
            pIPCProperties: *mut ze_driver_ipc_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetExtensionProperties: Option<
        unsafe extern "C" fn(
            hDriver: ze_driver_handle_t,
            pCount: *mut u32,
            pExtensionProperties: *mut ze_driver_extension_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetExtensionFunctionAddress: Option<
        unsafe extern "C" fn(
            hDriver: ze_driver_handle_t,
            name: *const std::ffi::c_char,
            ppFunctionAddress: *mut *mut c_void,
        ) -> ze_result_t,
    >,
    pub pfnGetLastErrorDescription: Pfn,
    pub pfnRTASFormatCompatibilityCheckExt: Pfn,
    pub pfnGetDefaultContext: Pfn,
}

#[repr(C)]
pub struct ze_device_dditable_t {
    pub pfnGet: Option<
        unsafe extern "C" fn(
            hDriver: ze_driver_handle_t,
            pCount: *mut u32,
            phDevices: *mut ze_device_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnGetSubDevices: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pCount: *mut u32,
            phSubdevices: *mut ze_device_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnGetProperties: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pDeviceProperties: *mut ze_device_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetComputeProperties: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pComputeProperties: *mut ze_device_compute_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetModuleProperties: Pfn,
    pub pfnGetCommandQueueGroupProperties: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pCount: *mut u32,
            pCommandQueueGroupProperties: *mut ze_command_queue_group_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetMemoryProperties: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pCount: *mut u32,
            pMemProperties: *mut ze_device_memory_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetMemoryAccessProperties: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pMemAccessProperties: *mut ze_device_memory_access_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetCacheProperties: Pfn,
    pub pfnGetImageProperties: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pImageProperties: *mut ze_device_image_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetExternalMemoryProperties: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pExternalMemoryProperties: *mut ze_device_external_memory_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetP2PProperties: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            hPeerDevice: ze_device_handle_t,
            pP2PProperties: *mut ze_device_p2p_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnCanAccessPeer: Pfn,
    pub pfnGetStatus: Option<unsafe extern "C" fn(hDevice: ze_device_handle_t) -> ze_result_t>,
    pub pfnGetGlobalTimestamps: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            hostTimestamp: *mut u64,
            deviceTimestamp: *mut u64,
        ) -> ze_result_t,
    >,
    pub pfnReserveCacheExt: Pfn,
    pub pfnSetCacheAdviceExt: Pfn,
    pub pfnPciGetPropertiesExt: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pPciProperties: *mut ze_pci_ext_properties_t,
        ) -> ze_result_t,
    >,
    pub pfnGetRootDevice: Pfn,
    pub pfnImportExternalSemaphoreExt: Pfn,
    pub pfnReleaseExternalSemaphoreExt: Pfn,
    pub pfnGetVectorWidthPropertiesExt: Pfn,
    pub pfnSynchronize: Pfn,
    pub pfnGetAggregatedCopyOffloadIncrementValue: Pfn,
    pub pfnGetRuntimeRequirements: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pObjDesc: *const c_void,
            pSize: *mut usize,
            pRequirements: *mut u8,
        ) -> ze_result_t,
    >,
    pub pfnGetRuntimeRequirementsKey: Option<
        unsafe extern "C" fn(hDevice: ze_device_handle_t, pKey: *mut *const u8) -> ze_result_t,
    >,
    pub pfnValidateRuntimeRequirements: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            pRequirements: *const u8,
            pOut: *mut ze_validate_runtime_requirements_output_t,
        ) -> ze_result_t,
    >,
    pub pfnGetCounterBasedEventMaxValue: Pfn,
    pub pfnGetCompilerInfo: Option<
        unsafe extern "C" fn(
            hDevice: ze_device_handle_t,
            paramName: u32,
            pNext: *const c_void,
            pSize: *mut usize,
            pData: *mut c_void,
        ) -> ze_result_t,
    >,
}

#[repr(C)]
pub struct ze_context_dditable_t {
    pub pfnCreate: Option<
        unsafe extern "C" fn(
            hDriver: ze_driver_handle_t,
            desc: *const ze_context_desc_t,
            phContext: *mut ze_context_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnDestroy: Option<unsafe extern "C" fn(hContext: ze_context_handle_t) -> ze_result_t>,
    pub pfnGetStatus: Option<unsafe extern "C" fn(hContext: ze_context_handle_t) -> ze_result_t>,
    pub pfnSystemBarrier: Option<
        unsafe extern "C" fn(hContext: ze_context_handle_t, hDevice: ze_device_handle_t) -> ze_result_t,
    >,
    pub pfnMakeMemoryResident: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hDevice: ze_device_handle_t,
            ptr: *mut c_void,
            size: usize,
        ) -> ze_result_t,
    >,
    pub pfnEvictMemory: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hDevice: ze_device_handle_t,
            ptr: *mut c_void,
            size: usize,
        ) -> ze_result_t,
    >,
    pub pfnMakeImageResident: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hDevice: ze_device_handle_t,
            hImage: ze_image_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnEvictImage: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hDevice: ze_device_handle_t,
            hImage: ze_image_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnCreateEx: Pfn,
}

#[repr(C)]
pub struct ze_command_queue_dditable_t {
    pub pfnCreate: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hDevice: ze_device_handle_t,
            desc: *const ze_command_queue_desc_t,
            phCommandQueue: *mut ze_command_queue_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnDestroy:
        Option<unsafe extern "C" fn(hCommandQueue: ze_command_queue_handle_t) -> ze_result_t>,
    pub pfnExecuteCommandLists: Option<
        unsafe extern "C" fn(
            hCommandQueue: ze_command_queue_handle_t,
            numCommandLists: u32,
            phCommandLists: *mut ze_command_list_handle_t,
            hFence: ze_fence_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnSynchronize: Option<
        unsafe extern "C" fn(hCommandQueue: ze_command_queue_handle_t, timeout: u64) -> ze_result_t,
    >,
    pub pfnGetOrdinal: Option<
        unsafe extern "C" fn(hCommandQueue: ze_command_queue_handle_t, pOrdinal: *mut u32) -> ze_result_t,
    >,
    pub pfnGetIndex: Option<
        unsafe extern "C" fn(hCommandQueue: ze_command_queue_handle_t, pIndex: *mut u32) -> ze_result_t,
    >,
    pub pfnGetFlags: Option<
        unsafe extern "C" fn(
            hCommandQueue: ze_command_queue_handle_t,
            pFlags: *mut ze_command_queue_flags_t,
        ) -> ze_result_t,
    >,
    pub pfnGetMode: Option<
        unsafe extern "C" fn(
            hCommandQueue: ze_command_queue_handle_t,
            pMode: *mut ze_command_queue_mode_t,
        ) -> ze_result_t,
    >,
    pub pfnGetPriority: Option<
        unsafe extern "C" fn(
            hCommandQueue: ze_command_queue_handle_t,
            pPriority: *mut ze_command_queue_priority_t,
        ) -> ze_result_t,
    >,
    pub pfnSetPriorityExt: Option<
        unsafe extern "C" fn(
            hCommandQueue: ze_command_queue_handle_t,
            priority: ze_command_queue_priority_t,
        ) -> ze_result_t,
    >,
}

#[repr(C)]
pub struct ze_command_list_dditable_t {
    pub pfnCreate: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hDevice: ze_device_handle_t,
            desc: *const ze_command_list_desc_t,
            phCommandList: *mut ze_command_list_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnCreateImmediate: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hDevice: ze_device_handle_t,
            altdesc: *const ze_command_queue_desc_t,
            phCommandList: *mut ze_command_list_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnDestroy:
        Option<unsafe extern "C" fn(hCommandList: ze_command_list_handle_t) -> ze_result_t>,
    pub pfnClose: Option<unsafe extern "C" fn(hCommandList: ze_command_list_handle_t) -> ze_result_t>,
    pub pfnReset: Option<unsafe extern "C" fn(hCommandList: ze_command_list_handle_t) -> ze_result_t>,
    pub pfnAppendWriteGlobalTimestamp: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            dstptr: *mut u64,
            hSignalEvent: ze_event_handle_t,
            numWaitEvents: u32,
            phWaitEvents: *mut ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendBarrier: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            hSignalEvent: ze_event_handle_t,
            numWaitEvents: u32,
            phWaitEvents: *mut ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendMemoryRangesBarrier: Pfn,
    pub pfnAppendMemoryCopy: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            dstptr: *mut c_void,
            srcptr: *const c_void,
            size: usize,
            hEvent: ze_event_handle_t,
            numWaitEvents: u32,
            phWaitEvents: *mut ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendMemoryFill: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            ptr: *mut c_void,
            pattern: *const c_void,
            patternSize: usize,
            size: usize,
            hEvent: ze_event_handle_t,
            numWaitEvents: u32,
            phWaitEvents: *mut ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendMemoryCopyRegion: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            dstptr: *mut c_void,
            dstRegion: *const ze_copy_region_t,
            dstPitch: u32,
            dstSlicePitch: u32,
            srcptr: *const c_void,
            srcRegion: *const ze_copy_region_t,
            srcPitch: u32,
            srcSlicePitch: u32,
            hSignalEvent: ze_event_handle_t,
            numWaitEvents: u32,
            phWaitEvents: *mut ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendMemoryCopyFromContext: Pfn,
    pub pfnAppendImageCopy: Pfn,
    pub pfnAppendImageCopyRegion: Pfn,
    pub pfnAppendImageCopyToMemory: Pfn,
    pub pfnAppendImageCopyFromMemory: Pfn,
    pub pfnAppendMemoryPrefetch: Pfn,
    pub pfnAppendMemAdvise: Pfn,
    pub pfnAppendSignalEvent: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            hEvent: ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendWaitOnEvents: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            numEvents: u32,
            phEvents: *mut ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendEventReset: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            hEvent: ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendQueryKernelTimestamps: Pfn,
    pub pfnAppendLaunchKernel: Pfn,
    pub pfnAppendLaunchCooperativeKernel: Pfn,
    pub pfnAppendLaunchKernelIndirect: Pfn,
    pub pfnAppendLaunchMultipleKernelsIndirect: Pfn,
    pub pfnAppendImageCopyToMemoryExt: Pfn,
    pub pfnAppendImageCopyFromMemoryExt: Pfn,
    pub pfnHostSynchronize: Option<
        unsafe extern "C" fn(hCommandList: ze_command_list_handle_t, timeout: u64) -> ze_result_t,
    >,
    pub pfnGetDeviceHandle: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            phDevice: *mut ze_device_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnGetContextHandle: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            phContext: *mut ze_context_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnGetOrdinal: Option<
        unsafe extern "C" fn(hCommandList: ze_command_list_handle_t, pOrdinal: *mut u32) -> ze_result_t,
    >,
    pub pfnImmediateGetIndex: Option<
        unsafe extern "C" fn(
            hCommandListImmediate: ze_command_list_handle_t,
            pIndex: *mut u32,
        ) -> ze_result_t,
    >,
    pub pfnIsImmediate: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            pIsImmediate: *mut ze_bool_t,
        ) -> ze_result_t,
    >,
    pub pfnAppendSignalExternalSemaphoreExt: Pfn,
    pub pfnAppendWaitExternalSemaphoreExt: Pfn,
    pub pfnAppendLaunchKernelWithParameters: Pfn,
    pub pfnAppendLaunchKernelWithArguments: Pfn,
    pub pfnAppendMemoryCopyWithParameters: Pfn,
    pub pfnAppendMemoryFillWithParameters: Pfn,
    pub pfnImmediateAppendCommandListsWithParameters: Pfn,
    pub pfnGetFlags: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            pFlags: *mut ze_command_list_flags_t,
        ) -> ze_result_t,
    >,
    pub pfnImmediateGetFlags: Option<
        unsafe extern "C" fn(
            hCommandListImmediate: ze_command_list_handle_t,
            pFlags: *mut ze_command_queue_flags_t,
        ) -> ze_result_t,
    >,
    pub pfnImmediateGetMode: Option<
        unsafe extern "C" fn(
            hCommandListImmediate: ze_command_list_handle_t,
            pMode: *mut ze_command_queue_mode_t,
        ) -> ze_result_t,
    >,
    pub pfnImmediateGetPriority: Option<
        unsafe extern "C" fn(
            hCommandListImmediate: ze_command_list_handle_t,
            pPriority: *mut ze_command_queue_priority_t,
        ) -> ze_result_t,
    >,
    pub pfnBeginGraphCaptureExt: Pfn,
    pub pfnBeginCaptureIntoGraphExt: Pfn,
    pub pfnIsGraphCaptureEnabledExt: Pfn,
    pub pfnEndGraphCaptureExt: Pfn,
    pub pfnGetGraphExt: Pfn,
    pub pfnAppendGraphExt: Pfn,
    pub pfnAppendHostFunction: Pfn,
    pub pfnAppendSignalEventWithParameters: Pfn,
    pub pfnAppendWaitOnEventsWithParameters: Pfn,
}

#[repr(C)]
pub struct ze_command_list_exp_dditable_t {
    pub pfnCreateCloneExp: Pfn,
    pub pfnImmediateAppendCommandListsExp: Pfn,
    pub pfnGetNextCommandIdExp: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            desc: *const ze_mutable_command_id_exp_desc_t,
            pCommandId: *mut u64,
        ) -> ze_result_t,
    >,
    pub pfnUpdateMutableCommandsExp: Option<
        unsafe extern "C" fn(
            hCommandList: ze_command_list_handle_t,
            desc: *const ze_mutable_commands_exp_desc_t,
        ) -> ze_result_t,
    >,
    pub pfnUpdateMutableCommandSignalEventExp: Pfn,
    pub pfnUpdateMutableCommandWaitEventsExp: Pfn,
    pub pfnGetNextCommandIdWithKernelsExp: Pfn,
    pub pfnUpdateMutableCommandKernelsExp: Pfn,
    pub pfnIsMutableExp: Pfn,
}

#[repr(C)]
pub struct ze_mem_dditable_t {
    pub pfnAllocShared: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            deviceDesc: *const ze_device_mem_alloc_desc_t,
            hostDesc: *const ze_host_mem_alloc_desc_t,
            size: usize,
            alignment: usize,
            hDevice: ze_device_handle_t,
            pptr: *mut *mut c_void,
        ) -> ze_result_t,
    >,
    pub pfnAllocDevice: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            deviceDesc: *const ze_device_mem_alloc_desc_t,
            size: usize,
            alignment: usize,
            hDevice: ze_device_handle_t,
            pptr: *mut *mut c_void,
        ) -> ze_result_t,
    >,
    pub pfnAllocHost: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hostDesc: *const ze_host_mem_alloc_desc_t,
            size: usize,
            alignment: usize,
            pptr: *mut *mut c_void,
        ) -> ze_result_t,
    >,
    pub pfnFree: Option<
        unsafe extern "C" fn(hContext: ze_context_handle_t, ptr: *mut c_void) -> ze_result_t,
    >,
    pub pfnGetAllocProperties: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            ptr: *const c_void,
            pMemAllocProperties: *mut ze_memory_allocation_properties_t,
            phDevice: *mut ze_device_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnGetAddressRange: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            ptr: *const c_void,
            pBase: *mut *mut c_void,
            pSize: *mut usize,
        ) -> ze_result_t,
    >,
    pub pfnGetIpcHandle: Pfn,
    pub pfnOpenIpcHandle: Pfn,
    pub pfnCloseIpcHandle: Pfn,
    pub pfnFreeExt: Pfn,
    pub pfnPutIpcHandle: Pfn,
    pub pfnGetPitchFor2dImage: Pfn,
    pub pfnGetIpcHandleWithProperties: Pfn,
}

#[repr(C)]
pub struct ze_fence_dditable_t {
    pub pfnCreate: Option<
        unsafe extern "C" fn(
            hCommandQueue: ze_command_queue_handle_t,
            desc: *const ze_fence_desc_t,
            phFence: *mut ze_fence_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnDestroy: Option<unsafe extern "C" fn(hFence: ze_fence_handle_t) -> ze_result_t>,
    pub pfnHostSynchronize:
        Option<unsafe extern "C" fn(hFence: ze_fence_handle_t, timeout: u64) -> ze_result_t>,
    pub pfnQueryStatus: Option<unsafe extern "C" fn(hFence: ze_fence_handle_t) -> ze_result_t>,
    pub pfnReset: Option<unsafe extern "C" fn(hFence: ze_fence_handle_t) -> ze_result_t>,
}

#[repr(C)]
pub struct ze_event_pool_dditable_t {
    pub pfnCreate: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            desc: *const ze_event_pool_desc_t,
            numDevices: u32,
            phDevices: *const ze_device_handle_t,
            phEventPool: *mut ze_event_pool_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnDestroy:
        Option<unsafe extern "C" fn(hEventPool: ze_event_pool_handle_t) -> ze_result_t>,
    pub pfnGetIpcHandle: Pfn,
    pub pfnOpenIpcHandle: Pfn,
    pub pfnCloseIpcHandle: Pfn,
    pub pfnPutIpcHandle: Pfn,
    pub pfnGetContextHandle: Pfn,
    pub pfnGetFlags: Pfn,
}

#[repr(C)]
pub struct ze_event_dditable_t {
    pub pfnCreate: Option<
        unsafe extern "C" fn(
            hEventPool: ze_event_pool_handle_t,
            desc: *const ze_event_desc_t,
            phEvent: *mut ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnDestroy: Option<unsafe extern "C" fn(hEvent: ze_event_handle_t) -> ze_result_t>,
    pub pfnHostSignal: Option<unsafe extern "C" fn(hEvent: ze_event_handle_t) -> ze_result_t>,
    pub pfnHostSynchronize:
        Option<unsafe extern "C" fn(hEvent: ze_event_handle_t, timeout: u64) -> ze_result_t>,
    pub pfnQueryStatus: Option<unsafe extern "C" fn(hEvent: ze_event_handle_t) -> ze_result_t>,
    pub pfnHostReset: Option<unsafe extern "C" fn(hEvent: ze_event_handle_t) -> ze_result_t>,
    pub pfnQueryKernelTimestamp: Pfn,
    pub pfnQueryKernelTimestampsExt: Pfn,
    pub pfnGetEventPool: Pfn,
    pub pfnGetSignalScope: Pfn,
    pub pfnGetWaitScope: Pfn,
    pub pfnCounterBasedCreate: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            hDevice: ze_device_handle_t,
            desc: *const ze_event_counter_based_desc_t,
            phEvent: *mut ze_event_handle_t,
        ) -> ze_result_t,
    >,
    pub pfnCounterBasedGetIpcHandle: Pfn,
    pub pfnCounterBasedOpenIpcHandle: Pfn,
    pub pfnCounterBasedCloseIpcHandle: Pfn,
    pub pfnCounterBasedGetDeviceAddress: Option<
        unsafe extern "C" fn(
            hEvent: ze_event_handle_t,
            completionValue: *mut u64,
            deviceAddress: *mut u64,
        ) -> ze_result_t,
    >,
    pub pfnGetCounterBasedFlags: Option<
        unsafe extern "C" fn(
            hEvent: ze_event_handle_t,
            flags: *mut ze_event_counter_based_flags_t,
        ) -> ze_result_t,
    >,
}

#[repr(C)]
pub struct ze_physical_mem_dditable_t {
    pub pfnCreate: PfnPhysicalMemCreate,
    pub pfnDestroy: PfnPhysicalMemDestroy,
    pub pfnGetProperties: Pfn,
}

pub type PfnPhysicalMemCreate = Option<
    unsafe extern "C" fn(
        hContext: ze_context_handle_t,
        hDevice: ze_device_handle_t,
        desc: *mut c_void,
        phPhysicalMemory: *mut ze_physical_mem_handle_t,
    ) -> ze_result_t,
>;

pub type PfnPhysicalMemDestroy = Option<
    unsafe extern "C" fn(
        hContext: ze_context_handle_t,
        hPhysicalMemory: ze_physical_mem_handle_t,
    ) -> ze_result_t,
>;

#[repr(C)]
pub struct ze_virtual_mem_dditable_t {
    pub pfnReserve: PfnVirtualMemReserve,
    pub pfnFree: PfnVirtualMemFree,
    pub pfnQueryPageSize: PfnVirtualMemQueryPageSize,
    pub pfnMap: PfnVirtualMemMap,
    pub pfnUnmap: PfnVirtualMemUnmap,
    pub pfnSetAccessAttribute: PfnVirtualMemSetAccessAttribute,
    pub pfnGetAccessAttribute: PfnVirtualMemGetAccessAttribute,
}

pub type PfnVirtualMemReserve = Option<
    unsafe extern "C" fn(
        hContext: ze_context_handle_t,
        pStart: *const c_void,
        size: usize,
        pptr: *mut *mut c_void,
    ) -> ze_result_t,
>;
pub type PfnVirtualMemFree = Option<
    unsafe extern "C" fn(hContext: ze_context_handle_t, ptr: *const c_void, size: usize) -> ze_result_t,
>;
pub type PfnVirtualMemQueryPageSize = Option<
    unsafe extern "C" fn(
        hContext: ze_context_handle_t,
        hDevice: ze_device_handle_t,
        size: usize,
        pagesize: *mut usize,
    ) -> ze_result_t,
>;
pub type PfnVirtualMemMap = Option<
    unsafe extern "C" fn(
        hContext: ze_context_handle_t,
        ptr: *const c_void,
        size: usize,
        hPhysicalMemory: ze_physical_mem_handle_t,
        offset: usize,
        access: u32,
    ) -> ze_result_t,
>;
pub type PfnVirtualMemUnmap =
    Option<unsafe extern "C" fn(hContext: ze_context_handle_t, ptr: *const c_void, size: usize) -> ze_result_t>;
pub type PfnVirtualMemSetAccessAttribute = Option<
    unsafe extern "C" fn(hContext: ze_context_handle_t, ptr: *const c_void, size: usize, access: u32) -> ze_result_t,
>;
pub type PfnVirtualMemGetAccessAttribute = Option<
    unsafe extern "C" fn(
        hContext: ze_context_handle_t,
        ptr: *const c_void,
        size: usize,
        access: *mut u32,
        outSize: *mut usize,
    ) -> ze_result_t,
>;

// Null-only misc tables (api/ze_misc.cpp): field counts pinned via the
// l0layout probe sizes (each field is one pointer).
#[repr(C)]
pub struct ze_image_dditable_t {
    pub f: [Pfn; 5],
}
#[repr(C)]
pub struct ze_image_exp_dditable_t {
    pub f: [Pfn; 3],
}
#[repr(C)]
pub struct ze_module_dditable_t {
    pub f: [Pfn; 10],
}
#[repr(C)]
pub struct ze_module_build_log_dditable_t {
    pub f: [Pfn; 2],
}
#[repr(C)]
pub struct ze_kernel_dditable_t {
    pub f: [Pfn; 13],
}
#[repr(C)]
pub struct ze_kernel_exp_dditable_t {
    pub f: [Pfn; 4],
}
#[repr(C)]
pub struct ze_sampler_dditable_t {
    pub f: [Pfn; 2],
}
#[repr(C)]
pub struct ze_rtas_builder_dditable_t {
    pub f: [Pfn; 5],
}
#[repr(C)]
pub struct ze_rtas_builder_exp_dditable_t {
    pub f: [Pfn; 4],
}
#[repr(C)]
pub struct ze_rtas_parallel_operation_dditable_t {
    pub f: [Pfn; 4],
}
#[repr(C)]
pub struct ze_rtas_parallel_operation_exp_dditable_t {
    pub f: [Pfn; 4],
}
#[repr(C)]
pub struct ze_driver_exp_dditable_t {
    pub f: [Pfn; 1],
}
#[repr(C)]
pub struct ze_device_exp_dditable_t {
    pub f: [Pfn; 1],
}
#[repr(C)]
pub struct ze_event_exp_dditable_t {
    pub f: [Pfn; 1],
}
#[repr(C)]
pub struct ze_mem_exp_dditable_t {
    pub f: [Pfn; 4],
}
#[repr(C)]
pub struct ze_fabric_edge_exp_dditable_t {
    pub f: [Pfn; 3],
}
#[repr(C)]
pub struct ze_fabric_vertex_exp_dditable_t {
    pub f: [Pfn; 4],
}

// NPU extension tables (ze_command_queue_npu_ext.h / ze_context_npu_ext.h
// / ze_driver_npu_ext.h ddi table layouts).
#[repr(C)]
pub struct ZeCommandQueueNpuDdiTableExt {
    pub pfnSetWorkloadType: Option<
        unsafe extern "C" fn(
            hCommandQueue: ze_command_queue_handle_t,
            workloadType: ze_command_queue_workload_type_t,
        ) -> ze_result_t,
    >,
}

#[repr(C)]
pub struct ZeContextNpuDdiTableExt {
    pub pfnSetProperties: Option<
        unsafe extern "C" fn(
            hContext: ze_context_handle_t,
            pContextProperties: *mut ze_context_properties_npu_ext_t,
        ) -> ze_result_t,
    >,
    pub pfnReleaseMemory: Option<unsafe extern "C" fn(hContext: ze_context_handle_t) -> ze_result_t>,
}

#[repr(C)]
pub struct ZeDriverNpuDdiTableExt {
    pub pfnGetExtension: Pfn,
}

// ---------------------------------------------------------------------------
// api/ze_driver.cpp:315-329 etc. — the namespace-level table instances.
// ---------------------------------------------------------------------------

use crate::l0::cmdlist as cl;
use crate::l0::cmdqueue as cq;
use crate::l0::device as dev;
use crate::l0::driver as drv;
use crate::l0::event as ev;
use crate::l0::eventpool as ep;
use crate::l0::fence as fe;
use crate::l0::memory as mem;

pub fn global_ddi_table() -> ze_global_dditable_t {
    // ze_driver.cpp:315-318
    ze_global_dditable_t {
        pfnInit: Some(drv::ze_init),
        pfnInitDrivers: Some(drv::ze_init_drivers),
    }
}

pub fn driver_ddi_table() -> ze_driver_dditable_t {
    // ze_driver.cpp:320-329
    ze_driver_dditable_t {
        pfnGet: Some(drv::ze_driver_get),
        pfnGetApiVersion: Some(drv::ze_driver_get_api_version),
        pfnGetProperties: Some(drv::ze_driver_get_properties),
        pfnGetIpcProperties: Some(drv::ze_driver_get_ipc_properties),
        pfnGetExtensionProperties: Some(drv::ze_driver_get_extension_properties),
        pfnGetExtensionFunctionAddress: Some(drv::ze_driver_get_extension_function_address),
        pfnGetLastErrorDescription: None,
        pfnRTASFormatCompatibilityCheckExt: None,
        pfnGetDefaultContext: None,
    }
}

pub fn device_ddi_table() -> ze_device_dditable_t {
    // ze_device.cpp:378-407
    ze_device_dditable_t {
        pfnGet: Some(dev::ze_device_get),
        pfnGetSubDevices: Some(dev::ze_device_get_sub_devices),
        pfnGetProperties: Some(dev::ze_device_get_properties),
        pfnGetComputeProperties: Some(dev::ze_device_get_compute_properties),
        pfnGetModuleProperties: None,
        pfnGetCommandQueueGroupProperties: Some(dev::ze_device_get_command_queue_group_properties),
        pfnGetMemoryProperties: Some(dev::ze_device_get_memory_properties),
        pfnGetMemoryAccessProperties: Some(dev::ze_device_get_memory_access_properties),
        pfnGetCacheProperties: None,
        pfnGetImageProperties: Some(dev::ze_device_get_image_properties),
        pfnGetExternalMemoryProperties: Some(dev::ze_device_get_external_memory_properties),
        pfnGetP2PProperties: Some(dev::ze_device_get_p2p_properties),
        pfnCanAccessPeer: None,
        pfnGetStatus: Some(dev::ze_device_get_status),
        pfnGetGlobalTimestamps: Some(dev::ze_device_get_global_timestamps),
        pfnReserveCacheExt: None,
        pfnSetCacheAdviceExt: None,
        pfnPciGetPropertiesExt: Some(dev::ze_device_pci_get_properties_ext),
        pfnGetRootDevice: None,
        pfnImportExternalSemaphoreExt: None,
        pfnReleaseExternalSemaphoreExt: None,
        pfnGetVectorWidthPropertiesExt: None,
        pfnSynchronize: None,
        pfnGetAggregatedCopyOffloadIncrementValue: None,
        pfnGetRuntimeRequirements: Some(dev::ze_device_get_runtime_requirements),
        pfnGetRuntimeRequirementsKey: Some(dev::ze_device_get_runtime_requirements_key),
        pfnValidateRuntimeRequirements: Some(dev::ze_device_validate_runtime_requirements),
        pfnGetCounterBasedEventMaxValue: None,
        pfnGetCompilerInfo: Some(dev::ze_device_get_compiler_info),
    }
}

pub fn context_ddi_table() -> ze_context_dditable_t {
    // ze_context.cpp:232-240
    ze_context_dditable_t {
        pfnCreate: Some(mem::ze_context_create),
        pfnDestroy: Some(mem::ze_context_destroy),
        pfnGetStatus: Some(mem::ze_context_get_status),
        pfnSystemBarrier: Some(mem::ze_context_system_barrier),
        pfnMakeMemoryResident: Some(mem::ze_context_make_memory_resident),
        pfnEvictMemory: Some(mem::ze_context_evict_memory),
        pfnMakeImageResident: Some(mem::ze_context_make_image_resident),
        pfnEvictImage: Some(mem::ze_context_evict_image),
        pfnCreateEx: None,
    }
}

pub fn command_queue_ddi_table() -> ze_command_queue_dditable_t {
    // ze_cmdqueue.cpp:182-192
    ze_command_queue_dditable_t {
        pfnCreate: Some(cq::ze_command_queue_create),
        pfnDestroy: Some(cq::ze_command_queue_destroy),
        pfnExecuteCommandLists: Some(cq::ze_command_queue_execute_command_lists),
        pfnSynchronize: Some(cq::ze_command_queue_synchronize),
        pfnGetOrdinal: Some(cq::ze_command_queue_get_ordinal),
        pfnGetIndex: Some(cq::ze_command_queue_get_index),
        pfnGetFlags: Some(cq::ze_command_queue_get_flags),
        pfnGetMode: Some(cq::ze_command_queue_get_mode),
        pfnGetPriority: Some(cq::ze_command_queue_get_priority),
        pfnSetPriorityExt: Some(cq::ze_command_queue_set_priority_ext),
    }
}

pub fn command_list_ddi_table() -> ze_command_list_dditable_t {
    // ze_cmdlist.cpp:743-797
    ze_command_list_dditable_t {
        pfnCreate: Some(cl::ze_command_list_create),
        pfnCreateImmediate: Some(cl::ze_command_list_create_immediate),
        pfnDestroy: Some(cl::ze_command_list_destroy),
        pfnClose: Some(cl::ze_command_list_close),
        pfnReset: Some(cl::ze_command_list_reset),
        pfnAppendWriteGlobalTimestamp: Some(cl::ze_command_list_append_write_global_timestamp),
        pfnAppendBarrier: Some(cl::ze_command_list_append_barrier),
        pfnAppendMemoryRangesBarrier: None,
        pfnAppendMemoryCopy: Some(cl::ze_command_list_append_memory_copy),
        pfnAppendMemoryFill: Some(cl::ze_command_list_append_memory_fill),
        pfnAppendMemoryCopyRegion: Some(cl::ze_command_list_append_memory_copy_region),
        pfnAppendMemoryCopyFromContext: None,
        pfnAppendImageCopy: None,
        pfnAppendImageCopyRegion: None,
        pfnAppendImageCopyToMemory: None,
        pfnAppendImageCopyFromMemory: None,
        pfnAppendMemoryPrefetch: None,
        pfnAppendMemAdvise: None,
        pfnAppendSignalEvent: Some(cl::ze_command_list_append_signal_event),
        pfnAppendWaitOnEvents: Some(cl::ze_command_list_append_wait_on_events),
        pfnAppendEventReset: Some(cl::ze_command_list_append_event_reset),
        pfnAppendQueryKernelTimestamps: None,
        pfnAppendLaunchKernel: None,
        pfnAppendLaunchCooperativeKernel: None,
        pfnAppendLaunchKernelIndirect: None,
        pfnAppendLaunchMultipleKernelsIndirect: None,
        pfnAppendImageCopyToMemoryExt: None,
        pfnAppendImageCopyFromMemoryExt: None,
        pfnHostSynchronize: Some(cl::ze_command_list_host_synchronize),
        pfnGetDeviceHandle: Some(cl::ze_command_list_get_device_handle),
        pfnGetContextHandle: Some(cl::ze_command_list_get_context_handle),
        pfnGetOrdinal: Some(cl::ze_command_list_get_ordinal),
        pfnImmediateGetIndex: Some(cl::ze_command_list_immediate_get_index),
        pfnIsImmediate: Some(cl::ze_command_list_is_immediate),
        pfnAppendSignalExternalSemaphoreExt: None,
        pfnAppendWaitExternalSemaphoreExt: None,
        pfnAppendLaunchKernelWithParameters: None,
        pfnAppendLaunchKernelWithArguments: None,
        pfnAppendMemoryCopyWithParameters: None,
        pfnAppendMemoryFillWithParameters: None,
        pfnImmediateAppendCommandListsWithParameters: None,
        pfnGetFlags: Some(cl::ze_command_list_get_flags),
        pfnImmediateGetFlags: Some(cl::ze_command_list_immediate_get_flags),
        pfnImmediateGetMode: Some(cl::ze_command_list_immediate_get_mode),
        pfnImmediateGetPriority: Some(cl::ze_command_list_immediate_get_priority),
        pfnBeginGraphCaptureExt: None,
        pfnBeginCaptureIntoGraphExt: None,
        pfnIsGraphCaptureEnabledExt: None,
        pfnEndGraphCaptureExt: None,
        pfnGetGraphExt: None,
        pfnAppendGraphExt: None,
        pfnAppendHostFunction: None,
        pfnAppendSignalEventWithParameters: None,
        pfnAppendWaitOnEventsWithParameters: None,
    }
}

pub fn command_list_exp_ddi_table() -> ze_command_list_exp_dditable_t {
    // ze_cmdlist.cpp:799-808
    ze_command_list_exp_dditable_t {
        pfnCreateCloneExp: None,
        pfnImmediateAppendCommandListsExp: None,
        pfnGetNextCommandIdExp: Some(cl::ze_command_list_get_next_command_id_exp),
        pfnUpdateMutableCommandsExp: Some(cl::ze_command_list_update_mutable_commands_exp),
        pfnUpdateMutableCommandSignalEventExp: None,
        pfnUpdateMutableCommandWaitEventsExp: None,
        pfnGetNextCommandIdWithKernelsExp: None,
        pfnUpdateMutableCommandKernelsExp: None,
        pfnIsMutableExp: None,
    }
}

pub fn mem_ddi_table() -> ze_mem_dditable_t {
    // ze_memory.cpp:366-378
    ze_mem_dditable_t {
        pfnAllocShared: Some(mem::ze_mem_alloc_shared),
        pfnAllocDevice: Some(mem::ze_mem_alloc_device),
        pfnAllocHost: Some(mem::ze_mem_alloc_host),
        pfnFree: Some(mem::ze_mem_free),
        pfnGetAllocProperties: Some(mem::ze_mem_get_alloc_properties),
        pfnGetAddressRange: Some(mem::ze_mem_get_address_range),
        pfnGetIpcHandle: None,
        pfnOpenIpcHandle: None,
        pfnCloseIpcHandle: None,
        pfnFreeExt: None,
        pfnPutIpcHandle: None,
        pfnGetPitchFor2dImage: None,
        pfnGetIpcHandleWithProperties: None,
    }
}

pub fn fence_ddi_table() -> ze_fence_dditable_t {
    // api/ze_fence.cpp
    ze_fence_dditable_t {
        pfnCreate: Some(fe::ze_fence_create),
        pfnDestroy: Some(fe::ze_fence_destroy),
        pfnHostSynchronize: Some(fe::ze_fence_host_synchronize),
        pfnQueryStatus: Some(fe::ze_fence_query_status),
        pfnReset: Some(fe::ze_fence_reset),
    }
}

pub fn event_pool_ddi_table() -> ze_event_pool_dditable_t {
    // ze_event.cpp:286-293
    ze_event_pool_dditable_t {
        pfnCreate: Some(ep::ze_event_pool_create),
        pfnDestroy: Some(ep::ze_event_pool_destroy),
        pfnGetIpcHandle: None,
        pfnOpenIpcHandle: None,
        pfnCloseIpcHandle: None,
        pfnPutIpcHandle: None,
        pfnGetContextHandle: None,
        pfnGetFlags: None,
    }
}

pub fn event_ddi_table() -> ze_event_dditable_t {
    // ze_event.cpp:295-313
    ze_event_dditable_t {
        pfnCreate: Some(ep::ze_event_create),
        pfnDestroy: Some(ev::ze_event_destroy),
        pfnHostSignal: Some(ev::ze_event_host_signal),
        pfnHostSynchronize: Some(ev::ze_event_host_synchronize),
        pfnQueryStatus: Some(ev::ze_event_query_status),
        pfnHostReset: Some(ev::ze_event_host_reset),
        pfnQueryKernelTimestamp: None,
        pfnQueryKernelTimestampsExt: None,
        pfnGetEventPool: None,
        pfnGetSignalScope: None,
        pfnGetWaitScope: None,
        pfnCounterBasedCreate: Some(ev::ze_event_counter_based_create),
        pfnCounterBasedGetIpcHandle: None,
        pfnCounterBasedOpenIpcHandle: None,
        pfnCounterBasedCloseIpcHandle: None,
        pfnCounterBasedGetDeviceAddress: Some(ev::ze_event_counter_based_get_device_address),
        pfnGetCounterBasedFlags: Some(ev::ze_event_get_counter_based_flags),
    }
}

pub fn physical_mem_ddi_table() -> ze_physical_mem_dditable_t {
    // ze_context.cpp:242-244
    ze_physical_mem_dditable_t {
        pfnCreate: Some(mem::ze_physical_mem_create),
        pfnDestroy: Some(mem::ze_physical_mem_destroy),
        pfnGetProperties: None,
    }
}

pub fn virtual_mem_ddi_table() -> ze_virtual_mem_dditable_t {
    // ze_context.cpp:246-253
    ze_virtual_mem_dditable_t {
        pfnReserve: Some(mem::ze_virtual_mem_reserve),
        pfnFree: Some(mem::ze_virtual_mem_free),
        pfnQueryPageSize: Some(mem::ze_virtual_mem_query_page_size),
        pfnMap: Some(mem::ze_virtual_mem_map),
        pfnUnmap: Some(mem::ze_virtual_mem_unmap),
        pfnSetAccessAttribute: Some(mem::ze_virtual_mem_set_access_attribute),
        pfnGetAccessAttribute: Some(mem::ze_virtual_mem_get_access_attribute),
    }
}

// NPU ext table factories (api/ze_driver.cpp:203-222)
pub fn command_queue_npu_ddi_table_ext() -> ZeCommandQueueNpuDdiTableExt {
    ZeCommandQueueNpuDdiTableExt {
        pfnSetWorkloadType: Some(cq::ze_command_queue_set_workload_type),
    }
}

pub fn context_npu_ddi_table_ext() -> ZeContextNpuDdiTableExt {
    ZeContextNpuDdiTableExt {
        pfnSetProperties: Some(mem::ze_context_set_properties),
        pfnReleaseMemory: Some(mem::ze_context_release_memory),
    }
}

// ---------------------------------------------------------------------------
// The exported ProcAddrTable functions. Each follows the shared shape:
// null-check → major-version check → version-gated field assignment
// (api/ze_driver.cpp:334-397).
// ---------------------------------------------------------------------------

macro_rules! proc_addr_table {
    ($(#[$meta:meta])* $name:ident, $table:ty, |$version:ident| $fill:expr) => {
        $(#[$meta])*
        #[no_mangle]
        pub unsafe extern "C" fn $name($version: u32, p_ddi_table: *mut $table) -> ze_result_t {
            if p_ddi_table.is_null() {
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version($version) {
                return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
            }
            // The C++ fills only the version-gated fields into the
            // caller's (possibly uninitialized) struct; the Rust tables
            // are built complete and copied over — identical for any
            // caller-initialized-as-garbage table because every field the
            // C++ leaves untouched is null in this driver's tables.
            *p_ddi_table = $fill;
            ZE_RESULT_SUCCESS
        }
    };
}

proc_addr_table! {
    /// api/ze_driver.cpp:334-362
    zeGetGlobalProcAddrTable, ze_global_dditable_t, |version| {
        let mut t = ze_global_dditable_t { pfnInit: None, pfnInitDrivers: None };
        if version >= ZE_API_VERSION_1_0 {
            t.pfnInit = Some(drv::ze_init);
        }
        if version >= ZE_API_VERSION_1_10 {
            t.pfnInitDrivers = Some(drv::ze_init_drivers);
        }
        t
    }
}

proc_addr_table! {
    /// api/ze_driver.cpp:364-397
    zeGetDriverProcAddrTable, ze_driver_dditable_t, |version| {
        let mut t = driver_ddi_table();
        if version < ZE_API_VERSION_1_1 {
            // ze_driver.cpp:387-389 — GetExtensionFunctionAddress is 1.1+
            t.pfnGetExtensionFunctionAddress = None;
        }
        t
    }
}

proc_addr_table! {
    /// api/ze_device.cpp:412-468
    zeGetDeviceProcAddrTable, ze_device_dditable_t, |version| {
        let mut t = device_ddi_table();
        if version < ZE_API_VERSION_1_1 {
            t.pfnGetGlobalTimestamps = None;
        }
        if version < ZE_API_VERSION_1_3 {
            t.pfnPciGetPropertiesExt = None;
        }
        if version < ZE_API_VERSION_1_17 {
            t.pfnGetRuntimeRequirements = None;
            t.pfnGetRuntimeRequirementsKey = None;
            t.pfnValidateRuntimeRequirements = None;
        }
        if version < ZE_API_VERSION_1_18 {
            t.pfnGetCompilerInfo = None;
        }
        t
    }
}

proc_addr_table! {
    /// api/ze_context.cpp:257-288
    zeGetContextProcAddrTable, ze_context_dditable_t, |version| context_ddi_table()
}

proc_addr_table! {
    /// api/ze_context.cpp:290-318
    zeGetPhysicalMemProcAddrTable, ze_physical_mem_dditable_t, |version| physical_mem_ddi_table()
}

proc_addr_table! {
    /// api/ze_context.cpp:320-350
    zeGetVirtualMemProcAddrTable, ze_virtual_mem_dditable_t, |version| virtual_mem_ddi_table()
}

proc_addr_table! {
    /// api/ze_cmdqueue.cpp:196-233
    zeGetCommandQueueProcAddrTable, ze_command_queue_dditable_t, |version| {
        let mut t = command_queue_ddi_table();
        if version < ZE_API_VERSION_1_18 {
            t.pfnSetPriorityExt = None;
        }
        t
    }
}

proc_addr_table! {
    /// api/ze_cmdlist.cpp:812-872
    zeGetCommandListProcAddrTable, ze_command_list_dditable_t, |version| {
        let mut t = command_list_ddi_table();
        if version < ZE_API_VERSION_1_6 {
            t.pfnHostSynchronize = None;
        }
        if version < ZE_API_VERSION_1_9 {
            t.pfnImmediateGetIndex = None;
            t.pfnIsImmediate = None;
        }
        t
    }
}

proc_addr_table! {
    /// api/ze_cmdlist.cpp:874-901
    zeGetCommandListExpProcAddrTable, ze_command_list_exp_dditable_t, |version| {
        let mut t = command_list_exp_ddi_table();
        if version < ZE_API_VERSION_1_9 {
            t.pfnGetNextCommandIdExp = None;
            t.pfnUpdateMutableCommandsExp = None;
        }
        t
    }
}

proc_addr_table! {
    /// api/ze_memory.cpp:382-415
    zeGetMemProcAddrTable, ze_mem_dditable_t, |version| mem_ddi_table()
}

proc_addr_table! {
    /// api/ze_fence.cpp
    zeGetFenceProcAddrTable, ze_fence_dditable_t, |version| fence_ddi_table()
}

proc_addr_table! {
    /// api/ze_event.cpp (event pool table)
    zeGetEventPoolProcAddrTable, ze_event_pool_dditable_t, |version| event_pool_ddi_table()
}

proc_addr_table! {
    /// api/ze_event.cpp:346+
    zeGetEventProcAddrTable, ze_event_dditable_t, |version| event_ddi_table()
}

// The all-null tables from api/ze_misc.cpp — each nulls the fields the C++
// nulls for its version gate; zeroing the whole table is identical (every
// field is null in this driver).

macro_rules! null_proc_addr_table {
    ($(#[$meta:meta])* $name:ident, $table:ty) => {
        $(#[$meta])*
        #[no_mangle]
        pub unsafe extern "C" fn $name(_version: u32, p_ddi_table: *mut $table) -> ze_result_t {
            if p_ddi_table.is_null() {
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(_version) {
                return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
            }
            unsafe { std::ptr::write_bytes(p_ddi_table as *mut u8, 0, std::mem::size_of::<$table>()) };
            ZE_RESULT_SUCCESS
        }
    };
}

null_proc_addr_table! { /// api/ze_misc.cpp:14-40
    zeGetImageProcAddrTable, ze_image_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:42-74
    zeGetModuleProcAddrTable, ze_module_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:75-101
    zeGetModuleBuildLogProcAddrTable, ze_module_build_log_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:103-138
    zeGetKernelProcAddrTable, ze_kernel_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:140-165
    zeGetSamplerProcAddrTable, ze_sampler_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:167-195
    zeGetRTASBuilderExpProcAddrTable, ze_rtas_builder_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:197-225
    zeGetRTASBuilderProcAddrTable, ze_rtas_builder_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:227-255
    zeGetRTASParallelOperationExpProcAddrTable, ze_rtas_parallel_operation_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:257-285
    zeGetRTASParallelOperationProcAddrTable, ze_rtas_parallel_operation_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:287-311
    zeGetDriverExpProcAddrTable, ze_driver_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:313-337
    zeGetDeviceExpProcAddrTable, ze_device_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:339-363
    zeGetEventExpProcAddrTable, ze_event_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:365-394
    zeGetImageExpProcAddrTable, ze_image_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:396-424
    zeGetKernelExpProcAddrTable, ze_kernel_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:426-456
    zeGetMemExpProcAddrTable, ze_mem_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:458-485
    zeGetFabricEdgeExpProcAddrTable, ze_fabric_edge_exp_dditable_t }
null_proc_addr_table! { /// api/ze_misc.cpp:487-516
    zeGetFabricVertexExpProcAddrTable, ze_fabric_vertex_exp_dditable_t }

/// api/zes_driver.cpp — zesGetGlobalProcAddrTable hands out zesInit.
/// The sysman surface is Stage 7b; the table entry stays null here
/// (zesInit untranslated).
#[no_mangle]
pub unsafe extern "C" fn zesGetGlobalProcAddrTable(
    version: u32,
    p_ddi_table: *mut zes_global_dditable_t,
) -> ze_result_t {
    if p_ddi_table.is_null() {
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
        return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
    }
    // zes_driver.cpp: version >= ZE_API_VERSION_1_5 → pfnInit = zesInit
    // (Stage 7b); the field stays null.
    (*p_ddi_table).pfnInit = None;
    ZE_RESULT_SUCCESS
}

/// zes_ddi.h zes_global_dditable_t (single pfnInit field).
#[repr(C)]
pub struct zes_global_dditable_t {
    pub pfnInit: Pfn,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    /// DDI table size pins against ze_ddi.h (l0layout probe).
    #[test]
    fn ddi_table_size_pins() {
        assert_eq!(size_of::<ze_global_dditable_t>(), 16);
        assert_eq!(size_of::<ze_driver_dditable_t>(), 72);
        assert_eq!(size_of::<ze_device_dditable_t>(), 232);
        assert_eq!(size_of::<ze_context_dditable_t>(), 72);
        assert_eq!(size_of::<ze_command_queue_dditable_t>(), 80);
        assert_eq!(size_of::<ze_command_list_dditable_t>(), 432);
        assert_eq!(size_of::<ze_command_list_exp_dditable_t>(), 72);
        assert_eq!(size_of::<ze_mem_dditable_t>(), 104);
        assert_eq!(size_of::<ze_fence_dditable_t>(), 40);
        assert_eq!(size_of::<ze_event_pool_dditable_t>(), 64);
        assert_eq!(size_of::<ze_event_dditable_t>(), 136);
        assert_eq!(size_of::<ze_physical_mem_dditable_t>(), 24);
        assert_eq!(size_of::<ze_virtual_mem_dditable_t>(), 56);
        assert_eq!(size_of::<ze_image_dditable_t>(), 40);
        assert_eq!(size_of::<ze_image_exp_dditable_t>(), 24);
        assert_eq!(size_of::<ze_module_dditable_t>(), 80);
        assert_eq!(size_of::<ze_module_build_log_dditable_t>(), 16);
        assert_eq!(size_of::<ze_kernel_dditable_t>(), 104);
        assert_eq!(size_of::<ze_kernel_exp_dditable_t>(), 32);
        assert_eq!(size_of::<ze_sampler_dditable_t>(), 16);
        assert_eq!(size_of::<ze_rtas_builder_dditable_t>(), 40);
        assert_eq!(size_of::<ze_rtas_builder_exp_dditable_t>(), 32);
        assert_eq!(size_of::<ze_rtas_parallel_operation_dditable_t>(), 32);
        assert_eq!(size_of::<ze_rtas_parallel_operation_exp_dditable_t>(), 32);
        assert_eq!(size_of::<ze_driver_exp_dditable_t>(), 8);
        assert_eq!(size_of::<ze_device_exp_dditable_t>(), 8);
        assert_eq!(size_of::<ze_event_exp_dditable_t>(), 8);
        assert_eq!(size_of::<ze_mem_exp_dditable_t>(), 32);
        assert_eq!(size_of::<ze_fabric_edge_exp_dditable_t>(), 24);
        assert_eq!(size_of::<ze_fabric_vertex_exp_dditable_t>(), 32);
        assert_eq!(size_of::<ZeCommandQueueNpuDdiTableExt>(), 8);
        assert_eq!(size_of::<ZeContextNpuDdiTableExt>(), 16);
        assert_eq!(size_of::<ZeDriverNpuDdiTableExt>(), 8);
    }

    #[test]
    fn proc_addr_tables_fill() {
        // The exported tables must install the entry points.
        let mut t: ze_global_dditable_t = unsafe { std::mem::zeroed() };
        let r = unsafe { zeGetGlobalProcAddrTable(ZE_API_VERSION_1_0, &mut t) };
        assert_eq!(r, ZE_RESULT_SUCCESS);
        assert!(t.pfnInit.is_some());
        assert!(t.pfnInitDrivers.is_none()); // 1.0 < 1.10

        let r = unsafe { zeGetGlobalProcAddrTable(ZE_API_VERSION_CURRENT, &mut t) };
        assert_eq!(r, ZE_RESULT_SUCCESS);
        assert!(t.pfnInitDrivers.is_some());

        // Version mismatch → UNSUPPORTED_VERSION
        let r = unsafe { zeGetGlobalProcAddrTable(0x2_0000, &mut t) };
        assert_eq!(r, ZE_RESULT_ERROR_UNSUPPORTED_VERSION);
        // Null table → INVALID_ARGUMENT
        let r = unsafe { zeGetGlobalProcAddrTable(ZE_API_VERSION_1_0, std::ptr::null_mut()) };
        assert_eq!(r, ZE_RESULT_ERROR_INVALID_ARGUMENT);

        let mut t: ze_mem_dditable_t = unsafe { std::mem::zeroed() };
        let r = unsafe { zeGetMemProcAddrTable(ZE_API_VERSION_1_0, &mut t) };
        assert_eq!(r, ZE_RESULT_SUCCESS);
        assert!(t.pfnAllocShared.is_some());
        assert!(t.pfnGetIpcHandle.is_none());

        let mut t: ze_device_dditable_t = unsafe { std::mem::zeroed() };
        let r = unsafe { zeGetDeviceProcAddrTable(ZE_API_VERSION_1_0, &mut t) };
        assert_eq!(r, ZE_RESULT_SUCCESS);
        assert!(t.pfnGetProperties.is_some());
        assert!(t.pfnGetGlobalTimestamps.is_none()); // 1.0 < 1.1
        assert!(t.pfnGetCompilerInfo.is_none()); // 1.0 < 1.18
    }
}
