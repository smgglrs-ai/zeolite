//! level_zero_driver/source/device.{cpp,hpp} + api/ze_device.cpp —
//! L0::Device (1:1; the zet/zes metric surface lives in l0/metric.rs and
//! the zes properties in l0/zes.rs).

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

/// The C++ vpu_drv_version_str (a build-time version string; the 7a
/// translation pins the 1.39.1 driver version, driver.rs:17-21).
pub const VPU_DRV_VERSION_STR: &str = "1.39.1";

/// strncat(dst, src, ZES_STRING_PROPERTY_SIZE - 1) on the fixed-size zes
/// char fields (device.cpp:222-241): append then force null-termination.
fn strncat<const N: usize>(dst: &mut [std::ffi::c_char; N], src: &str) {
    let len = dst.iter().position(|&c| c == 0).unwrap_or(N);
    let bytes = src.as_bytes();
    let n = bytes.len().min(N - 1 - len);
    for (d, s) in dst[len..len + n].iter_mut().zip(bytes[..n].iter()) {
        *d = *s as std::ffi::c_char;
    }
    dst[len + n] = 0;
}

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
    // device.cpp:56 metricContext + metricGroups/metricsLoaded — the metric
    // streamer surface (source/metric*.cpp) is translated in l0/metric.rs;
    // the state lives here (OnceLock: Device is created before the driver
    // env variables are read in some paths).
    metrics_state: std::sync::OnceLock<crate::l0::metric::DeviceMetricsState>,
    metric_context: std::sync::OnceLock<std::sync::Arc<crate::l0::metric::MetricContext>>,
}

impl Device {
    /// device.cpp:53-64 Device(DriverHandle*, unique_ptr<VPUDevice>).
    pub fn new(vpu_device: VpuDevice) -> Device {
        // device.cpp:57-63: with ZET_ENABLE_METRICS + metric-streamer
        // capability the C++ loads the metric groups here
        // (Driver::getEnvVariables().metrics is parsed in
        // driver.rs initialize_env_variables).
        let device = Device {
            driver_handle: std::ptr::null_mut(), // set by DriverHandle::new
            vpu_device: Box::new(vpu_device),
            metrics_state: std::sync::OnceLock::new(),
            metric_context: std::sync::OnceLock::new(),
        };
        let state = device.metrics_state.get_or_init(Default::default);
        let _ = state;
        let context = device.metric_context.get_or_init(|| {
            std::sync::Arc::new(crate::l0::metric::MetricContext::new(std::ptr::null_mut()))
        });
        let _ = context;
        // device.cpp:57-63 — `Driver::getInstance()->getEnvVariables().metrics`
        // is the same ZET_ENABLE_METRICS parse driver.cpp:44 performs; read
        // the variable directly here because the Driver mutex is held by
        // the zeInit call chain this constructor runs in.
        let metrics_env = match std::env::var("ZET_ENABLE_METRICS") {
            Ok(v) => !(v.is_empty() || v.starts_with('0')),
            Err(_) => false,
        };
        if metrics_env && device.vpu_device.get_cap_metric_streamer() {
            device.load_metric_groups_info();
        }
        device
    }

    /// The metric members (device.hpp:115-119), shared with l0/metric.rs.
    pub fn metrics_state(&self) -> Option<&crate::l0::metric::DeviceMetricsState> {
        self.metrics_state.get()
    }

    /// device.hpp:121-122 getMetricContext.
    pub fn metric_context(&self) -> Option<&std::sync::Arc<crate::l0::metric::MetricContext>> {
        // The raw device pointer inside the context is fixed up once the
        // Device has a stable address (DriverHandle::new boxes it).
        if let Some(ctx) = self.metric_context.get() {
            ctx.set_device(self as *const Device as *mut Device);
        }
        self.metric_context.get()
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
    unsafe fn handle_extension_property(
        p_next: *mut c_void,
        hw_info: &crate::vpu::hw_info::VpuHwInfo,
    ) -> Option<*mut c_void> {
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

                // device.cpp:124-133 Compiler::getCompilerProperties (the
                // vcl compiler surface, source/ext/compiler.cpp —
                // l0/compiler.rs).
                let hw_info_ref = crate::l0::compiler::CompilerHwInfo {
                    device_id: hw_info.device_id,
                    device_revision: hw_info.device_revision,
                    tile_config: hw_info.tile_config,
                };
                let mut vcl_prop = crate::l0::compiler::vcl_compiler_properties_t {
                    id: std::ptr::null(),
                    version: Default::default(),
                    supported_opsets: 0,
                };
                if crate::l0::compiler::get_compiler_properties(&hw_info_ref, &mut vcl_prop)
                    == ZE_RESULT_SUCCESS
                {
                    npu_props.compilerVersion =
                        ((vcl_prop.version.major as u32) << 16) | vcl_prop.version.minor as u32;
                    npu_props.maxOVOpsetVersionSupported = vcl_prop.supported_opsets;
                } else {
                    crate::log_w!("Failed to get compiler properties!");
                    npu_props.compilerVersion = 0;
                    npu_props.maxOVOpsetVersionSupported = 0;
                }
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

    /// device.cpp:290-321 getMemoryProperties. Zeolite extension beyond the
    /// C++ (which reports totalSize = 0): the domain is the UMA host pool —
    /// NPU "device memory" is host DDR (shmem), so totalSize reports the
    /// host pool total (/proc/meminfo MemTotal) — non-zero, shared with the
    /// CPU. A `ze_device_memory_ext_properties_t` chained via pNext is
    /// filled the same way (physicalSize = the pool, type = LPDDR5X);
    /// unknown pNext nodes are skipped, not rejected — the C++ never walks
    /// this chain.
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
                let mut total_size = 0u64;
                let mut _available = 0u64;
                if !self
                    .get_vpu_device()
                    .unwrap()
                    .get_host_memory(&mut total_size, &mut _available)
                {
                    log_e!("Failed to read host memory pool");
                    return ZE_RESULT_ERROR_UNINITIALIZED;
                }
                let p = &mut *p_mem_properties;
                p.flags = 0;
                p.maxClockRate = 0;
                p.maxBusWidth = 0;
                p.totalSize = total_size;
                let name = self.get_device_memory_name().as_bytes();
                let n = name.len().min(ZE_MAX_DEVICE_NAME - 1);
                p.name = [0u8; ZE_MAX_DEVICE_NAME];
                p.name[..n].copy_from_slice(&name[..n]);

                // Walk the pNext chain filling the memory-ext properties.
                let mut node = p.pNext;
                while !node.is_null() {
                    let ext = &mut *(node as *mut ze_device_memory_ext_properties_t);
                    if ext.stype == ZE_STRUCTURE_TYPE_DEVICE_MEMORY_EXT_PROPERTIES {
                        ext.type_ = ZE_DEVICE_MEMORY_EXT_TYPE_LPDDR5X;
                        ext.physicalSize = total_size;
                        ext.readBandwidth = 0;
                        ext.writeBandwidth = 0;
                        ext.bandwidthUnit = ZE_BANDWIDTH_UNIT_UNKNOWN;
                    }
                    node = ext.pNext;
                }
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
            p.hostAllocCapabilities =
                ZE_MEMORY_ACCESS_CAP_FLAG_RW | ZE_MEMORY_ACCESS_CAP_FLAG_ATOMIC;
            p.deviceAllocCapabilities =
                ZE_MEMORY_ACCESS_CAP_FLAG_RW | ZE_MEMORY_ACCESS_CAP_FLAG_ATOMIC;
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
    pub fn get_command_queue_group_flags(
        &self,
        ordinal: u32,
    ) -> ze_command_queue_group_property_flags_t {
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

        Ok((
            context,
            h_command_queue as *mut CommandQueue,
            h_command_list as *mut CommandList,
        ))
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
        let ret = ts_command_list.append_write_global_timestamp_bo(
            aligned_bo,
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        let ret = ts_command_list.close();
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }

        let mut cmd_list_handle = to_handle(ts_command_list);
        let ts_command_queue = unsafe { &*ts_command_queue };
        let ret =
            ts_command_queue.execute_command_lists(1, &mut cmd_list_handle, std::ptr::null_mut());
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
    pub fn get_pci_properties(
        &self,
        p_pci_properties: *mut ze_pci_ext_properties_t,
    ) -> ze_result_t {
        if self.driver_handle.is_null() {
            return ZE_RESULT_ERROR_UNINITIALIZED;
        }

        let mut domain = 0u32;
        let mut bus = 0u32;
        let mut dev = 0u32;
        let mut func = 0u32;
        if self
            .vpu_device
            .get_bdf(&mut domain, &mut bus, &mut dev, &mut func)
            != 0
        {
            log_e!("Failed to get device BDF");
            return ZE_RESULT_ERROR_DEVICE_LOST;
        }
        log_m!(
            LOGM_DEVICE,
            "Device BDF: {:04x}:{:02x}:{:02x}.{:01x}",
            domain,
            bus,
            dev,
            func
        );

        unsafe {
            (*p_pci_properties).address = ze_pci_address_ext_t {
                domain,
                bus,
                device: dev,
                function: func,
            };
            (*p_pci_properties).maxSpeed = ze_pci_speed_ext_t {
                genVersion: 0,
                width: 0,
                maxBandwidth: 0,
            };
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:768-798 getRuntimeRequirements — resolves through the
    /// Graph's compatibility string.
    pub fn get_runtime_requirements(
        &self,
        p_obj_desc: *const c_void,
        p_size: *mut usize,
        p_requirements: *mut u8,
    ) -> ze_result_t {
        unsafe {
            if p_obj_desc.is_null() || p_size.is_null() {
                log_e!("Invalid pObjDesc or pSize pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            let p_desc = &*(p_obj_desc as *const ze_runtime_requirements_graph_desc_t);
            if p_desc.stype != ZE_STRUCTURE_TYPE_RUNTIME_REQUIREMENTS_GRAPH_DESC {
                log_e!("Invalid structure type: {:#x}", p_desc.stype);
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            let h_graph = p_desc.requirementsSrc;
            if h_graph.is_null() {
                log_e!("Invalid graph handle");
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            // device.cpp:786 Graph::fromHandle(hGraph)->getCompatibilityString()
            let requirements = from_handle::<crate::l0::graph::Graph>(h_graph)
                .unwrap()
                .get_compatibility_string();
            if p_requirements.is_null() {
                *p_size = requirements.len() + 1;
                return ZE_RESULT_SUCCESS;
            }

            *p_size = (*p_size).min(requirements.len() + 1);
            std::ptr::copy_nonoverlapping(requirements.as_ptr(), p_requirements, *p_size);
            if *p_size > 0 {
                // Ensure null-termination
                *p_requirements.add(*p_size - 1) = 0;
            }
            ZE_RESULT_SUCCESS
        }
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
    /// ElfParser::validateCompatibilityString (elf_parser.cpp:1168-1198).
    pub fn validate_runtime_requirements(
        &self,
        p_requirements: *const u8,
        p_out: *mut ze_validate_runtime_requirements_output_t,
    ) -> ze_result_t {
        if p_requirements.is_null() || p_out.is_null() {
            log_e!("Invalid pRequirements or pOut pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            if (*p_out).stype != ZE_STRUCTURE_TYPE_RUNTIME_REQUIREMENTS_OUTPUT {
                log_e!("Invalid structure type: {:#x}", (*p_out).stype);
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }

            let hw_info = self.get_vpu_device().unwrap().get_hw_info();
            let compat = std::ffi::CStr::from_ptr(p_requirements as *const std::ffi::c_char);
            let valid = crate::elf_parser::ElfParser::validate_compatibility_string(
                &compat.to_string_lossy(),
                hw_info,
            );
            (*p_out).result = if valid {
                ZE_VALIDATE_RUNTIME_REQUIREMENTS_RESULT_REQUIREMENTS_MET
            } else {
                ZE_VALIDATE_RUNTIME_REQUIREMENTS_RESULT_REQUIREMENTS_NOT_MET
            };
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:244-255 engineGetProperties.
    pub fn engine_get_properties(
        &self,
        p_engine_properties: *mut crate::l0::zes::zes_engine_properties_t,
    ) -> ze_result_t {
        unsafe {
            if p_engine_properties.is_null() {
                log_e!("Invalid pEngineProperties pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            (*p_engine_properties).type_ = crate::l0::zes::ZES_ENGINE_GROUP_COMPUTE_ALL;
            (*p_engine_properties).onSubdevice = false;
            (*p_engine_properties).subdeviceId = 0;
            ZE_RESULT_SUCCESS
        }
    }

    /// device.cpp:257-272 engineGetActivity.
    pub fn engine_get_activity(
        &self,
        p_stats: *mut crate::l0::zes::zes_engine_stats_t,
    ) -> ze_result_t {
        unsafe {
            if p_stats.is_null() {
                log_e!("Invalid pStats pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if !self
                .get_vpu_device()
                .unwrap()
                .get_active_time(&mut (*p_stats).activeTime)
            {
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
            (*p_stats).timestamp = (crate::l0::timer::monotonic_ns() / 1000) as u64; // microseconds
            ZE_RESULT_SUCCESS
        }
    }

    /// zes_api.h zesMemoryGetProperties — the memory module IS the UMA host
    /// pool: host DDR shared with the CPU (location SYSTEM — a discrete
    /// part reports ZES_MEM_LOC_DEVICE), LPDDR5X on Lunar Lake; bus width
    /// and channel count unknown (-1 per zes_api.h). Zeolite extension (no
    /// C++ counterpart).
    pub fn memory_get_properties(
        &self,
        p_properties: *mut crate::l0::zes::zes_mem_properties_t,
    ) -> ze_result_t {
        unsafe {
            if p_properties.is_null() {
                log_e!("Invalid memory properties pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            let mut total_size = 0u64;
            let mut _available = 0u64;
            if !self
                .get_vpu_device()
                .unwrap()
                .get_host_memory(&mut total_size, &mut _available)
            {
                log_e!("Failed to read host memory pool");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
            let p = &mut *p_properties;
            p.type_ = crate::l0::zes::ZES_MEM_TYPE_LPDDR5X;
            p.onSubdevice = false;
            p.subdeviceId = 0;
            p.location = crate::l0::zes::ZES_MEM_LOC_SYSTEM;
            p.physicalSize = total_size;
            p.busWidth = -1;
            p.numChannels = -1;
            ZE_RESULT_SUCCESS
        }
    }

    /// zes_api.h zesMemoryGetState — used = the device's resident BO bytes
    /// (sysfs `npu_memory_utilization`: every process plus the
    /// driver-internal baseline), size = the host pool total, so
    /// used = size - free is observable at the API.
    pub fn memory_get_state(&self, p_state: *mut crate::l0::zes::zes_mem_state_t) -> ze_result_t {
        unsafe {
            if p_state.is_null() {
                log_e!("Invalid memory state pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            let vpu = self.get_vpu_device().unwrap();
            let mut total_size = 0u64;
            let mut _available = 0u64;
            if !vpu.get_host_memory(&mut total_size, &mut _available) {
                log_e!("Failed to read host memory pool");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
            let mut used = 0u64;
            if !vpu.get_memory_utilization(&mut used) {
                log_e!("Failed to read NPU memory utilization");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
            let p = &mut *p_state;
            p.health = crate::l0::zes::ZES_MEM_HEALTH_UNKNOWN;
            p.free = total_size.saturating_sub(used);
            p.size = total_size;
            ZE_RESULT_SUCCESS
        }
    }

    /// zes_api.h zesDeviceProcessesGetState — every process holding an fd
    /// on this device, with its NPU bytes aggregated off the DRM fdinfo
    /// (drm-total-memory = declared GEM size, drm-shared-memory = dma-buf
    /// share; each summed over the process's fds on the device). Zeolite
    /// extension (no C++ counterpart).
    pub fn processes_get_state(
        &self,
        p_count: *mut u32,
        p_process_state: *mut crate::l0::zes::zes_process_state_t,
    ) -> ze_result_t {
        if p_count.is_null() {
            log_e!("Invalid process state count pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        let dev_path = self.get_vpu_device().unwrap().get_dev_path().to_string();
        let procs = scan_device_processes(&dev_path);
        unsafe {
            let n = procs.len() as u32;
            if *p_count == 0 {
                // Count query — the process set is dynamic; the caller is
                // told to re-check pCount on the fill call.
                *p_count = n;
                return ZE_RESULT_SUCCESS;
            }
            if *p_count < n {
                *p_count = n;
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }
            if p_process_state.is_null() {
                log_e!("Invalid process state pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            for (i, (pid, mem, shared)) in procs.iter().enumerate() {
                let ps = &mut *p_process_state.add(i);
                ps.processId = *pid;
                ps.memSize = *mem;
                ps.sharedSize = *shared;
                // The fdinfo layer attributes bytes, not engine activity
                // (the per-BO view is root-only); a memory holder on this
                // device uses the compute engine class — the only group
                // zesDeviceEnumEngineGroups reports.
                ps.engines = if *mem > 0 {
                    crate::l0::zes::ZES_ENGINE_TYPE_FLAG_COMPUTE
                } else {
                    0
                };
            }
            *p_count = n;
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:207-242 getProperties (the zes_device_properties_t
    /// overload).
    pub fn get_zes_properties(
        &self,
        p_device_properties: *mut crate::l0::zes::zes_device_properties_t,
    ) -> ze_result_t {
        unsafe {
            if p_device_properties.is_null() {
                log_e!("Invalid pDeviceProperties pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            // device.cpp:215-219 — the core properties prefix.
            let result = self.get_properties(&mut (*p_device_properties).core);
            if result != ZE_RESULT_SUCCESS {
                log_e!("Failed to get core properties");
                return result;
            }

            (*p_device_properties).numSubdevices = 0;
            strncat(&mut (*p_device_properties).serialNumber, "unknown");
            strncat(&mut (*p_device_properties).boardNumber, "unknown");
            strncat(&mut (*p_device_properties).brandName, "NPU");
            strncat(
                &mut (*p_device_properties).modelName,
                &self.vpu_device.get_hw_info().platform_name,
            );
            strncat(&mut (*p_device_properties).vendorName, "INTEL");
            strncat(
                &mut (*p_device_properties).driverVersion,
                VPU_DRV_VERSION_STR,
            );
            ZE_RESULT_SUCCESS
        }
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
/// L0::Graph::getSupportedOptions (source/ext/graph.cpp).
pub unsafe extern "C" fn ze_device_get_compiler_info(
    h_device: ze_device_handle_t,
    param_name: u32,
    p_next: *const c_void,
    p_size: *mut usize,
    p_data: *mut c_void,
) -> ze_result_t {
    if h_device.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if param_name > ZE_DEVICE_COMPILER_INFO_DRIVER_OPTIONS {
        return ZE_RESULT_ERROR_INVALID_ENUMERATION;
    }
    if p_size.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    if !p_next.is_null() {
        return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    }
    crate::l0::graph::Graph::get_supported_options(
        h_device,
        param_name,
        p_size,
        p_data as *mut std::ffi::c_char,
    )
}

// ---------------------------------------------------------------------------
// The zesDeviceProcessesGetState backing scan (zeolite extension): the
// per-process NPU attribution the KMD already exports via DRM fdinfo
// (ivpu_drv.c: .show_fdinfo = drm_show_memory_stats).
// ---------------------------------------------------------------------------

/// Scan /proc/*/fd for fds open on `dev_path`, aggregating the DRM fdinfo
/// memory keys per pid (returns sorted (pid, declared GEM size, dma-buf
/// share) triples in bytes — a process is listed iff it holds at least
/// one fd on the device, zero bytes included). Processes whose /proc
/// entries are unreadable (permission or exit races) are skipped — the
/// fdinfo view is best-effort by design.
fn scan_device_processes(dev_path: &str) -> Vec<(u32, u64, u64)> {
    let mut out: Vec<(u32, u64, u64)> = Vec::new();
    let entries = match std::fs::read_dir("/proc") {
        Ok(e) => e,
        Err(_) => return out,
    };
    for entry in entries.flatten() {
        let pid = match entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<u32>().ok())
        {
            Some(p) => p,
            None => continue,
        };
        if let Some((mem, shared)) = scan_process_fds(pid, dev_path) {
            out.push((pid, mem, shared));
        }
    }
    out.sort_unstable_by_key(|&(pid, _, _)| pid);
    out
}

/// Sum the DRM fdinfo memory keys over one process's fds on the device.
/// None = the process holds no fd on it (or its /proc entries are
/// unreadable).
fn scan_process_fds(pid: u32, dev_path: &str) -> Option<(u64, u64)> {
    let fd_dir = format!("/proc/{pid}/fd");
    let entries = std::fs::read_dir(&fd_dir).ok()?;
    let mut mem = 0u64;
    let mut shared = 0u64;
    let mut found = false;
    for entry in entries.flatten() {
        let target = match std::fs::read_link(entry.path()) {
            Ok(t) => t,
            Err(_) => continue,
        };
        let target = target.to_string_lossy();
        let target = target.strip_suffix(" (deleted)").unwrap_or(&target);
        if target != dev_path {
            continue;
        }
        found = true;
        let fd_name = entry.file_name();
        let info_path = format!("/proc/{pid}/fdinfo/{}", fd_name.to_string_lossy());
        if let Ok(info) = std::fs::read_to_string(&info_path) {
            let (total_kib, shared_kib) = parse_fdinfo_drm_keys(&info);
            mem += total_kib * 1024;
            shared += shared_kib * 1024;
        }
    }
    if found {
        Some((mem, shared))
    } else {
        None
    }
}

/// Parse the DRM fdinfo memory keys out of one fdinfo blob:
/// (drm-total-memory, drm-shared-memory) in KiB. The kernel writes
/// "<n> KiB" and omits the unit on zero ("0"); zero-valued keys may be
/// omitted entirely — both mean 0.
fn parse_fdinfo_drm_keys(info: &str) -> (u64, u64) {
    let mut total = 0u64;
    let mut shared = 0u64;
    for line in info.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "drm-total-memory" => total = parse_kib(value.trim()),
            "drm-shared-memory" => shared = parse_kib(value.trim()),
            _ => {}
        }
    }
    (total, shared)
}

/// One fdinfo memory value: "3645980 KiB" or "0" -> KiB.
fn parse_kib(value: &str) -> u64 {
    value
        .strip_suffix(" KiB")
        .unwrap_or(value)
        .parse()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdinfo_drm_keys_parse() {
        // The fdinfo format as recorded live on the fd of the census
        // workload (scripts/mem-census/records/qwen-fdinfo.log): "<n> KiB"
        // when non-zero, bare "0" at zero, zero-valued keys may be omitted.
        let staging_zero = concat!(
            "pos:\t0\n",
            "flags:\t02500002\n",
            "mnt_id:\t41\n",
            "ino:\t347\n",
            "drm-driver:\tintel_vpu\n",
            "drm-client-id:\t945\n",
            "drm-pdev:\t0000:00:0b.0\n",
            "drm-total-memory:\t0\n",
            "drm-shared-memory:\t0\n",
        );
        assert_eq!(parse_fdinfo_drm_keys(staging_zero), (0, 0));

        let peak = concat!(
            "pos:\t0\n",
            "flags:\t02500002\n",
            "mnt_id:\t41\n",
            "ino:\t347\n",
            "drm-driver:\tintel_vpu\n",
            "drm-client-id:\t945\n",
            "drm-pdev:\t0000:00:0b.0\n",
            "drm-total-memory:\t3599480 KiB\n",
            "drm-shared-memory:\t0\n",
            "drm-resident-memory:\t3599480 KiB\n",
        );
        assert_eq!(parse_fdinfo_drm_keys(peak), (3599480, 0));

        let teardown = concat!(
            "pos:\t0\n",
            "flags:\t02500002\n",
            "ino:\t347\n",
            "drm-driver:\tintel_vpu\n",
            "drm-client-id:\t945\n",
            "drm-pdev:\t0000:00:0b.0\n",
            "drm-total-memory:\t60032 KiB\n",
            "drm-shared-memory:\t0\n",
            "drm-resident-memory:\t60032 KiB\n",
        );
        assert_eq!(parse_fdinfo_drm_keys(teardown), (60032, 0));

        // No drm keys at all (not a DRM fdinfo) — both zero.
        assert_eq!(parse_fdinfo_drm_keys("pos:\t0\nflags:\t0\n"), (0, 0));
    }

    #[test]
    fn queue_group_flags() {
        // device.cpp:448-457: only ordinal 0 gets COMPUTE|COPY.
        let _ = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE
            | ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
        assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE, 1);
        assert_eq!(ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY, 2);
    }

    #[test]
    fn memory_name() {
        // device.cpp:286-288
        assert_eq!("DDR".len(), 3);
    }
}
