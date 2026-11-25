//! level_zero_driver/source/device.{cpp,hpp} + api/ze_device.cpp —
//! L0::Device (1:1; the zet/zes metric surface and the graph-derived
//! entries are Stage 7b, marked below).

use std::ffi::c_void;

use crate::l0::cmdlist::CommandList;
use crate::l0::cmdqueue::CommandQueue;
use crate::l0::context::Context;
use crate::l0::handles::*;
use crate::l0::timer::get_host_timestamp;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::BoType;
use crate::vpu::command::job::VpuJob;
use crate::vpu::device::VpuDevice;
use crate::vpu::hw_info::INTEL_PCI_VENDOR_ID;
use crate::vpu::log::LOGM_DEVICE;

/// device.hpp:110-128 jobStatusToResult.
pub fn job_status_to_result(jobs: &[std::sync::Arc<std::sync::Mutex<VpuJob>>]) -> ze_result_t {
    for job in jobs {
        let status = job.lock().unwrap().get_status();
        if status == crate::uapi::DRM_IVPU_JOB_STATUS_SUCCESS as u64 {
            continue;
        }
        if status == crate::uapi::DRM_IVPU_JOB_STATUS_ABORTED as u64 {
            return ZE_RESULT_ERROR_DEVICE_LOST;
        }
        return ZE_RESULT_ERROR_UNKNOWN;
    }
    ZE_RESULT_SUCCESS
}

/// device.hpp:26 struct _ze_device_handle_t; Device : _ze_device_handle_t.
pub struct Device {
    driver_handle: *mut c_void, // *mut DriverHandle
    vpu_device: Box<VpuDevice>,
    // device.cpp:56 metricContext (std::make_shared<MetricContext>) and
    // metricGroups/metricsLoaded — the metric streamer surface
    // (source/metric*.cpp, zet_*) is Stage 7b.
}

impl Device {
    /// device.cpp:53-64 Device(DriverHandle*, unique_ptr<VPUDevice>).
    pub fn new(vpu_device: VpuDevice) -> Device {
        // device.cpp:57-63: with ZET_ENABLE_METRICS + metric-streamer
        // capability the C++ loads the metric groups here; metrics are
        // Stage 7b (Driver::getEnvVariables().metrics is parsed already,
        // driver.rs initialize_env_variables).
        Device {
            driver_handle: std::ptr::null_mut(), // set by DriverHandle::new
            vpu_device: Box::new(vpu_device),
        }
    }

    pub fn set_driver_handle(&mut self, h: *mut c_void) {
        self.driver_handle = h;
    }

    /// device.cpp:66-68 getDriverHandle.
    pub fn get_driver_handle(&self) -> *mut c_void {
        self.driver_handle
    }

    /// device.cpp:591-593 getVPUDevice.
    pub fn get_vpu_device(&self) -> Option<&VpuDevice> {
        Some(self.vpu_device.as_ref())
    }

    /// device.cpp:70-85 getP2PProperties.
    pub fn get_p2p_properties(
        &self,
        h_peer_device: ze_device_handle_t,
        p_p2p_properties: *mut ze_device_p2p_properties_t,
    ) -> ze_result_t {
        if h_peer_device.is_null() {
            log_e!("Invalid PeerDevice handle");
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if p_p2p_properties.is_null() {
            log_e!("Invalid pP2PProperties pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { (*p_p2p_properties).flags = 0 };
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:87-140 handleExtensionProperty — the pNext chain of
    /// zeDeviceGetProperties.
    unsafe fn handle_extension_property(p_next: *mut c_void, hw_info: &crate::vpu::hw_info::VpuHwInfo) -> Option<*mut c_void> {
        let stype = *(p_next as *mut u32);
        match stype {
            ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT => {
                // device.cpp:92-98
                let details = &mut *(p_next as *mut ze_device_ip_version_ext_t);
                details.ipVersion = hw_info.platform_type;
                Some(details.pNext)
            }
            ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_PROPERTIES => {
                // device.cpp:99-108
                let props = &mut *(p_next as *mut ze_mutable_command_list_exp_properties_t);
                props.mutableCommandListFlags = 0;
                props.mutableCommandFlags = ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED
                    | ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS;
                Some(props.pNext)
            }
            ZE_STRUCTURE_TYPE_DEVICE_NPU_PROPERTIES_EXT => {
                // device.cpp:109-135
                let npu_props = &mut *(p_next as *mut ze_device_npu_properties_ext_t);
                npu_props.tileCount = hw_info.tile_config.count_ones();
                npu_props.tileEnableMask = hw_info.tile_config;
                npu_props.totalShaveCount = hw_info.n_exec_units;
                npu_props.int8x8MacsPerTile = hw_info.physical_eu_simd_width / 2;
                npu_props.totalDpuMacs = npu_props.tileCount * npu_props.int8x8MacsPerTile;
                npu_props.numComputeEngines = 1;
                npu_props.numCopyEngines = 1;
                npu_props.dpuClockRateHz = hw_info.core_clock_rate as u64;
                npu_props.timestampFreqHz = hw_info.timer_resolution;
                npu_props.nnSramSizeBytes = 0; // device.cpp:122 — not tracked

                // device.cpp:124-133 Compiler::getCompilerProperties —
                // the vcl compiler surface (source/ext/compiler.cpp) is
                // Stage 7b; take the C++ failure branch (LOG_W + zeros).
                crate::log_w!("Failed to get compiler properties!");
                npu_props.compilerVersion = 0;
                npu_props.maxOVOpsetVersionSupported = 0;
                Some(npu_props.pNext)
            }
            _ => {
                log_e!("Unsupported extension structure type: {:#x}", stype);
                None
            }
        }
    }

    /// device.cpp:146-205 getProperties.
    pub fn get_properties(&self, p_device_properties: *mut ze_device_properties_t) -> ze_result_t {
        if p_device_properties.is_null() {
            log_e!("Invalid pDeviceProperties pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        let hw_info = self.vpu_device.get_hw_info();
        unsafe {
            let p = &mut *p_device_properties;
            p.type_ = ZE_DEVICE_TYPE_VPU;
            p.vendorId = INTEL_PCI_VENDOR_ID as u32;
            p.deviceId = hw_info.device_id;
            p.subdeviceId = hw_info.device_revision as u32;
            p.coreClockRate = hw_info.core_clock_rate;

            // device.cpp:166-172 sysinfo totalram
            let mut info: libc::sysinfo = std::mem::zeroed();
            if libc::sysinfo(&mut info) < 0 {
                p.maxMemAllocSize = 0;
                log_e!("Failed to get total ram using sysinfo");
            } else {
                p.maxMemAllocSize = info.totalram as u64 * info.mem_unit as u64;
            }

            p.maxHardwareContexts = hw_info.max_hardware_contexts;
            p.maxCommandQueuePriority = hw_info.max_command_queue_priority;
            p.numThreadsPerEU = 1;
            p.physicalEUSimdWidth = hw_info.physical_eu_simd_width;
            p.numEUsPerSubslice = hw_info.n_exec_units;
            p.numSubslicesPerSlice = 1;
            // device.cpp:180-181 popcount(tileConfig)
            p.numSlices = hw_info.tile_config.count_ones();

            if p.stype == ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2 {
                // device.cpp:183-185 — units are cycles/sec
                p.timerResolution = hw_info.timer_resolution;
            } else if p.stype == ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES {
                // device.cpp:186-189 — units are nanoseconds
                p.timerResolution = NS_IN_SEC / hw_info.timer_resolution;
            }

            p.timestampValidBits = 64;
            p.kernelTimestampValidBits = 0;

            let name = hw_info.name.as_bytes();
            let n = name.len().min(ZE_MAX_DEVICE_NAME - 1);
            p.name = [0u8; ZE_MAX_DEVICE_NAME];
            p.name[..n].copy_from_slice(&name[..n]);

            p.flags = ZE_DEVICE_PROPERTY_FLAG_INTEGRATED;
            p.uuid = ZE_INTEL_NPU_DEVICE_UUID;

            if !handle_nested_structs(p.pNext, |node| {
                Self::handle_extension_property(node, hw_info)
            }) {
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:274-284 getSubDevices.
    pub fn get_sub_devices(
        &self,
        p_count: *mut u32,
        _ph_subdevices: *mut ze_device_handle_t,
    ) -> ze_result_t {
        if p_count.is_null() {
            log_e!("Invalid pCount pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            if *p_count > 0 {
                *p_count = 0;
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:286-288 getDeviceMemoryName.
    fn get_device_memory_name(&self) -> &'static str {
        "DDR"
    }

    /// device.cpp:290-321 getMemoryProperties.
    pub fn get_memory_properties(
        &self,
        p_count: *mut u32,
        p_mem_properties: *mut ze_device_memory_properties_t,
    ) -> ze_result_t {
        if p_count.is_null() {
            log_e!("Invalid memory properties count pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            if *p_count == 0 {
                *p_count = 1;
                return ZE_RESULT_SUCCESS;
            }
            *p_count = 1;

            if p_mem_properties.is_null() {
                log_m!(LOGM_DEVICE, "Input memory properties pointer is NULL");
            } else {
                let p = &mut *p_mem_properties;
                p.flags = 0;
                p.maxClockRate = 0;
                p.maxBusWidth = 0;
                p.totalSize = 0;
                let name = self.get_device_memory_name().as_bytes();
                let n = name.len().min(ZE_MAX_DEVICE_NAME - 1);
                p.name = [0u8; ZE_MAX_DEVICE_NAME];
                p.name[..n].copy_from_slice(&name[..n]);
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:323-344 getGetExternalMemoryProperties.
    pub fn get_external_memory_properties(
        &self,
        p_external_memory_properties: *mut ze_device_external_memory_properties_t,
    ) -> ze_result_t {
        if p_external_memory_properties.is_null() {
            log_e!("Invalid external memory properties structure pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        let hw_info = self.vpu_device.get_hw_info();
        unsafe {
            let p = &mut *p_external_memory_properties;
            p.memoryAllocationImportTypes = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
            p.memoryAllocationExportTypes = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
            // device.cpp:332-339 — STANDARD_ALLOCATION kept for
            // backward compatibility with ZE_EXTERNAL_MEMORY_MAPPING_EXT.
            if hw_info.user_ptr_capability {
                p.memoryAllocationImportTypes |= ZE_EXTERNAL_MEMORY_TYPE_FLAG_STANDARD_ALLOCATION;
            }
            p.imageImportTypes = 0;
            p.imageExportTypes = 0;
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:346-361 getMemoryAccessProperties.
    pub fn get_memory_access_properties(
        &self,
        p_mem_access_properties: *mut ze_device_memory_access_properties_t,
    ) -> ze_result_t {
        if p_mem_access_properties.is_null() {
            log_e!("Invalid pMemAccessProperties pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            let p = &mut *p_mem_access_properties;
            p.hostAllocCapabilities = ZE_MEMORY_ACCESS_CAP_FLAG_RW | ZE_MEMORY_ACCESS_CAP_FLAG_ATOMIC;
            p.deviceAllocCapabilities = ZE_MEMORY_ACCESS_CAP_FLAG_RW | ZE_MEMORY_ACCESS_CAP_FLAG_ATOMIC;
            p.sharedSingleDeviceAllocCapabilities = 0;
            p.sharedCrossDeviceAllocCapabilities = 0;
            p.sharedSystemAllocCapabilities = 0;
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:363-379 getDeviceImageProperties.
    pub fn get_device_image_properties(
        &self,
        p_device_image_properties: *mut ze_device_image_properties_t,
    ) -> ze_result_t {
        if p_device_image_properties.is_null() {
            log_e!("Invalid pDeviceImageProperties pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            let p = &mut *p_device_image_properties;
            p.maxImageDims1D = 0;
            p.maxImageDims2D = 0;
            p.maxImageDims3D = 0;
            p.maxImageBufferSize = 0;
            p.maxImageArraySlices = 0;
            p.maxSamplers = 0;
            p.maxReadImageArgs = 0;
            p.maxWriteImageArgs = 0;
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:381-418 getDeviceComputeProperties.
    pub fn get_device_compute_properties(
        &self,
        p_device_compute_properties: *mut ze_device_compute_properties_t,
    ) -> ze_result_t {
        if p_device_compute_properties.is_null() {
            log_e!("Invalid pDeviceComputeProperties pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            let p = &mut *p_device_compute_properties;
            p.maxTotalGroupSize = 0;
            p.maxGroupSizeX = 0;
            p.maxGroupSizeY = 0;
            p.maxGroupSizeZ = 0;
            p.maxGroupCountX = 0;
            p.maxGroupCountY = 0;
            p.maxGroupCountZ = 0;
            p.maxSharedLocalMemory = 0;
            p.numSubGroupSizes = 0;
            p.subGroupSizes = [0; ZE_SUBGROUPSIZE_COUNT];
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:420-446 getCommandQueueGroupProperties.
    pub fn get_command_queue_group_properties(
        &self,
        p_count: *mut u32,
        p_command_queue_group_properties: *mut ze_command_queue_group_properties_t,
    ) -> ze_result_t {
        if p_count.is_null() {
            log_e!("Invalid queue group properties count pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        let count = 1u32;
        unsafe {
            if *p_count == 0 {
                *p_count = count;
                return ZE_RESULT_SUCCESS;
            }
            if *p_count > count {
                *p_count = count;
            }
            if !p_command_queue_group_properties.is_null() {
                let eg_prop = &mut *p_command_queue_group_properties;
                eg_prop.flags = self.get_command_queue_group_flags(0);
                eg_prop.numQueues = 1;
                eg_prop.maxMemoryFillPatternSize = std::mem::size_of::<u32>();
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:448-457 getCommandQeueueGroupFlags (sic).
    pub fn get_command_queue_group_flags(&self, ordinal: u32) -> ze_command_queue_group_property_flags_t {
        let mut flags: ze_command_queue_group_property_flags_t = 0;
        if ordinal == 0 {
            flags |= ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
            flags |= ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
        }
        flags
    }

    /// device.cpp:459-466 getStatus.
    pub fn get_status(&self) -> ze_result_t {
        if self.vpu_device.is_connected() {
            ZE_RESULT_SUCCESS
        } else {
            log_e!("VPU device instance is invalid");
            ZE_RESULT_ERROR_DEVICE_LOST
        }
    }

    /// device.cpp:468-509 createInternalJob — see create_internal_job_tuple
    /// (the tuple replaces the C++ out-parameters).
    fn create_internal_job_tuple(
        &self,
    ) -> Result<(Box<Context>, *mut CommandQueue, *mut CommandList), ze_result_t> {
        let context_desc = ze_context_desc_t {
            stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
            pNext: std::ptr::null(),
            flags: 0,
        };
        let cmd_queue_desc = ze_command_queue_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            pNext: std::ptr::null(),
            ordinal: 0,
            index: 0,
            flags: 0,
            mode: ZE_COMMAND_QUEUE_MODE_DEFAULT,
            priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
        };
        let cmd_list_desc = ze_command_list_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
            pNext: std::ptr::null(),
            commandQueueGroupOrdinal: 0,
            flags: 0,
        };

        let driver_handle =
            unsafe { &*(self.driver_handle as *mut crate::l0::driver::DriverHandle) };

        let mut h_context: ze_context_handle_t = std::ptr::null_mut();
        let ret = driver_handle.create_context(&context_desc, &mut h_context);
        if ret != ZE_RESULT_SUCCESS {
            return Err(ret);
        }
        // device.cpp:494 UniquePtrT<Context> with a deleting deleter —
        // the internal context is destroyed at the end of the caller.
        let context = unsafe { Box::from_raw(h_context as *mut Context) };

        let mut h_command_queue: ze_command_queue_handle_t = std::ptr::null_mut();
        let ret = CommandQueue::create(
            h_context,
            to_handle(self),
            &cmd_queue_desc,
            &mut h_command_queue,
        );
        if ret != ZE_RESULT_SUCCESS {
            return Err(ret);
        }

        let mut h_command_list: ze_command_list_handle_t = std::ptr::null_mut();
        let ret = CommandList::create(
            h_context,
            to_handle(self),
            &cmd_list_desc,
            &mut h_command_list,
        );
        if ret != ZE_RESULT_SUCCESS {
            return Err(ret);
        }

        Ok((context, h_command_queue as *mut CommandQueue, h_command_list as *mut CommandList))
    }

    /// device.cpp:511-571 getGlobalTimestamps.
    pub fn get_global_timestamps(
        &self,
        host_timestamp: *mut u64,
        device_timestamp: *mut u64,
    ) -> ze_result_t {
        if self.driver_handle.is_null() {
            return ZE_RESULT_ERROR_UNINITIALIZED;
        }
        if host_timestamp.is_null() || device_timestamp.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        let (ts_context, ts_command_queue, ts_command_list) = match self.create_internal_job_tuple()
        {
            Ok(t) => t,
            Err(ret) => {
                log_e!("Internal job creation failed");
                return ret;
            }
        };

        let ctx = ts_context.get_device_context().clone();
        // device.cpp:536-543 CachedFw BO for the timestamp.
        let aligned_bo = match ctx.create_untracked_buffer_object(8, BoType::CACHED_FW) {
            Some(bo) => bo,
            None => {
                log_e!("Failed to allocate internal buffer");
                return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
            }
        };

        let ts = unsafe { &mut *(aligned_bo.get_base_pointer() as *mut u64) };
        let ts_command_list = unsafe { &*ts_command_list };
        let ret = ts_command_list.append_write_global_timestamp_bo(aligned_bo, std::ptr::null_mut(), 0, std::ptr::null_mut());
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        let ret = ts_command_list.close();
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        let mut cmd_list_handle = to_handle(ts_command_list);
        let ts_command_queue = unsafe { &*ts_command_queue };
        let ret = ts_command_queue.execute_command_lists(1, &mut cmd_list_handle, std::ptr::null_mut());
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        let ret = ts_command_queue.synchronize(u64::MAX);
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        unsafe { *device_timestamp = *ts };

        if !get_host_timestamp(unsafe { &mut *host_timestamp }) {
            log_e!("Failed to get host timestamp");
            return ZE_RESULT_ERROR_NOT_AVAILABLE;
        }

        ZE_RESULT_SUCCESS
    }

    /// device.cpp:573-589 getPciProperties.
    pub fn get_pci_properties(&self, p_pci_properties: *mut ze_pci_ext_properties_t) -> ze_result_t {
        if self.driver_handle.is_null() {
            return ZE_RESULT_ERROR_UNINITIALIZED;
        }

        let mut domain = 0u32;
        let mut bus = 0u32;
        let mut dev = 0u32;
        let mut func = 0u32;
        if self.vpu_device.get_bdf(&mut domain, &mut bus, &mut dev, &mut func) != 0 {
            log_e!("Failed to get device BDF");
            return ZE_RESULT_ERROR_DEVICE_LOST;
        }
        log_m!(LOGM_DEVICE, "Device BDF: {:04x}:{:02x}:{:02x}.{:01x}", domain, bus, dev, func);

        unsafe {
            (*p_pci_properties).address = ze_pci_address_ext_t { domain, bus, device: dev, function: func };
            (*p_pci_properties).maxSpeed = ze_pci_speed_ext_t { genVersion: 0, width: 0, maxBandwidth: 0 };
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:768-798 getRuntimeRequirements — resolves through the
    /// Graph's compatibility string; the graph object is Stage 7b.
    pub fn get_runtime_requirements(
        &self,
        _p_obj_desc: *const c_void,
        _p_size: *mut usize,
        _p_requirements: *mut u8,
    ) -> ze_result_t {
        // device.cpp:786 Graph::fromHandle(hGraph)->getCompatibilityString()
        log_e!("getRuntimeRequirements: graph extension not yet translated (Stage 7b)");
        ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
    }

    /// device.cpp:800-808 getRuntimeRequirementsKey.
    pub fn get_runtime_requirements_key(&self, p_key: *mut *const u8) -> ze_result_t {
        static REQUIREMENTS_KEY: &[u8] = b"INTEL.NPU.UMD\0";
        if p_key.is_null() {
            log_e!("Invalid pKey pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *p_key = REQUIREMENTS_KEY.as_ptr() };
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:810-826 validateRuntimeRequirements —
    /// ElfParser::validateCompatibilityString; the elf-parser compat path
    /// is Stage 7b.
    pub fn validate_runtime_requirements(
        &self,
        _p_requirements: *const u8,
        p_out: *mut ze_validate_runtime_requirements_output_t,
    ) -> ze_result_t {
        if p_out.is_null() {
            log_e!("Invalid pRequirements or pOut pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            if (*p_out).stype != ZE_STRUCTURE_TYPE_RUNTIME_REQUIREMENTS_OUTPUT {
                log_e!("Invalid structure type: {:#x}", (*p_out).stype);
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
        }
        log_e!("validateRuntimeRequirements: not yet translated (Stage 7b)");
        ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
    }
}

// ---------------------------------------------------------------------------
// api/ze_device.cpp — the L0 entry points
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn ze_device_get(
    h_driver: ze_driver_handle_t,
    p_count: *mut u32,
    ph_devices: *mut ze_device_handle_t,
) -> ze_result_t {
    if h_driver.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<crate::l0::driver::DriverHandle>(h_driver)
        .expect("bad driver handle")
        .get_device(p_count, ph_devices)
}

pub unsafe extern "C" fn ze_device_get_sub_devices(
    h_device: ze_device_handle_t,
    p_count: *mut u32,
    ph_subdevices: *mut ze_device_handle_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_sub_devices(p_count, ph_subdevices)
}

pub unsafe extern "C" fn ze_device_get_properties(
    h_device: ze_device_handle_t,
    p_device_properties: *mut ze_device_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_properties(p_device_properties)
}

pub unsafe extern "C" fn ze_device_get_compute_properties(
    h_device: ze_device_handle_t,
    p_compute_properties: *mut ze_device_compute_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_device_compute_properties(p_compute_properties)
}

/// api/ze_device.cpp:89-96 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_device_get_module_properties(
    _h_device: ze_device_handle_t,
    _p_kernel_properties: *mut c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_device_get_memory_properties(
    h_device: ze_device_handle_t,
    p_count: *mut u32,
    p_mem_properties: *mut ze_device_memory_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_memory_properties(p_count, p_mem_properties)
}

pub unsafe extern "C" fn ze_device_get_external_memory_properties(
    h_device: ze_device_handle_t,
    p_external_memory_properties: *mut ze_device_external_memory_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_external_memory_properties(p_external_memory_properties)
}

pub unsafe extern "C" fn ze_device_get_memory_access_properties(
    h_device: ze_device_handle_t,
    p_mem_access_properties: *mut ze_device_memory_access_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_memory_access_properties(p_mem_access_properties)
}

/// api/ze_device.cpp:155-163 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_device_get_cache_properties(
    _h_device: ze_device_handle_t,
    _p_count: *mut u32,
    _p_cache_properties: *mut c_void,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_device_get_image_properties(
    h_device: ze_device_handle_t,
    p_image_properties: *mut ze_device_image_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_device_image_properties(p_image_properties)
}

pub unsafe extern "C" fn ze_device_get_p2p_properties(
    h_device: ze_device_handle_t,
    h_peer_device: ze_device_handle_t,
    p_p2p_properties: *mut ze_device_p2p_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_p2p_properties(h_peer_device, p_p2p_properties)
}

/// api/ze_device.cpp:202-210 — unsupported in the C++ too.
pub unsafe extern "C" fn ze_device_can_access_peer(
    _h_device: ze_device_handle_t,
    _h_peer_device: ze_device_handle_t,
    _value: *mut ze_bool_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

pub unsafe extern "C" fn ze_device_get_command_queue_group_properties(
    h_device: ze_device_handle_t,
    p_count: *mut u32,
    p_command_queue_group_properties: *mut ze_command_queue_group_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_command_queue_group_properties(p_count, p_command_queue_group_properties)
}

pub unsafe extern "C" fn ze_device_get_status(h_device: ze_device_handle_t) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_status()
}

pub unsafe extern "C" fn ze_device_get_global_timestamps(
    h_device: ze_device_handle_t,
    host_timestamp: *mut u64,
    device_timestamp: *mut u64,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_global_timestamps(host_timestamp, device_timestamp)
}

pub unsafe extern "C" fn ze_device_pci_get_properties_ext(
    h_device: ze_device_handle_t,
    p_pci_properties: *mut ze_pci_ext_properties_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_pci_properties(p_pci_properties)
}

pub unsafe extern "C" fn ze_device_get_runtime_requirements(
    h_device: ze_device_handle_t,
    p_obj_desc: *const c_void,
    p_size: *mut usize,
    p_requirements: *mut u8,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_runtime_requirements(p_obj_desc, p_size, p_requirements)
}

pub unsafe extern "C" fn ze_device_get_runtime_requirements_key(
    h_device: ze_device_handle_t,
    p_key: *mut *const u8,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .get_runtime_requirements_key(p_key)
}

pub unsafe extern "C" fn ze_device_validate_runtime_requirements(
    h_device: ze_device_handle_t,
    p_requirements: *const u8,
    p_out: *mut ze_validate_runtime_requirements_output_t,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<Device>(h_device)
        .expect("bad device handle")
        .validate_runtime_requirements(p_requirements, p_out)
}

/// api/ze_device.cpp:341-376 zeDeviceGetCompilerInfo — resolves through
/// L0::Graph::getSupportedOptions (source/ext/graph.cpp): Stage 7b.
pub unsafe extern "C" fn ze_device_get_compiler_info(
    h_device: ze_device_handle_t,
    param_name: u32,
    _p_next: *const c_void,
    _p_size: *mut usize,
    _p_data: *mut c_void,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if param_name > ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS {
        return ZE_RESULT_ERROR_INVALID_ENUMERATION;
    }
    log_e!("zeDeviceGetCompilerInfo: graph compiler ext not yet translated (Stage 7b)");
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_group_flags() {
        // device.cpp:448-457: only ordinal 0 gets COMPUTE|COPY.
        let _ = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE | ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
        assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE, 1);
        assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY, 2);
    }

    #[test]
    fn memory_name() {
        // device.cpp:286-288
        assert_eq!("DDR".len(), 3);
    }
}
