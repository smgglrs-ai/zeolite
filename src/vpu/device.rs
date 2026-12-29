//! VPUDevice, translated 1:1 from
//! vpu_driver/source/device/vpu_device.{hpp,cpp} (70 + 448 lines) plus
//! metric_info.hpp (81 lines).
//!
//! Judgment calls:
//! - createDeviceContext (vpu_device.cpp:375-383) constructs a
//!   VPUDeviceContext — Stage 3. Omitted here, not stubbed.
//! - The `GetCopyCommand *getCopyCommand` / `PrintCopyDescriptor` fn
//!   pointers on HwInfo belong to the command layer (Stage 2).
//! - C++ VPUDevice keeps `OsInterface &osInfc` (vpu_device.hpp:60) — here
//!   Arc<dyn OsInterface>, shared with each transient VPUDriverApi it opens
//!   (vpu_device.cpp:98/334/360/376/386/428 open the driver api fresh per
//!   call, exactly as translated).

#![allow(dead_code)]

use std::cell::RefCell;
use std::sync::Arc;

use crate::log_e;
use crate::log_m;
use crate::uapi::*;
use crate::vpu::driver_api::VpuDriverApi;
use crate::vpu::hw_info::{get_hw_info_by_device_id, NpuArch, VpuHwInfo};
use crate::vpu::log::LOGM_DEVICE;
use crate::vpu::log::LOGM_METRIC;
use crate::vpu::os_interface::OsInterface;

/// metric_info.hpp:16-46 struct CounterInfo
#[derive(Clone, Debug, Default)]
pub struct CounterInfo {
    pub tier: u32,
    pub metric_type: u32,
    pub value_type: u32,
    pub metric_name: String,
    pub component: String,
    pub metric_description: String,
    pub units: String,
}

/// metric_info.hpp:48-58 struct GroupInfo
#[derive(Clone, Debug, Default)]
pub struct GroupInfo {
    pub group_index: u32,
    pub metric_group_name: String,
    pub metric_group_description: String,
    pub domain: u32,
    pub metric_count: u32,
    pub sampling_type: u32,
    pub counter_info: Vec<CounterInfo>,
}

// ---------------------------------------------------------------------------
// vpu_jsm_metric_group_descriptor (vpu_jsm_api.h:1584-1628) and
// vpu_jsm_metric_counter_descriptor (vpu_jsm_api.h:1632-1668) — read as
// little-endian u32s from the metric-groups buffer the KMD copies out.
// ---------------------------------------------------------------------------

const GROUP_DESC_SIZE: usize = 40;
const COUNTER_DESC_SIZE: usize = 48;

struct MetricGroupDesc<'a> {
    buf: &'a [u8],
}

impl<'a> MetricGroupDesc<'a> {
    fn u32_at(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.buf[off..off + 4].try_into().unwrap())
    }
    /// vpu_jsm_api.h:1589 next_metric_group_info_offset
    fn next_metric_group_info_offset(&self) -> u32 {
        self.u32_at(0)
    }
    /// vpu_jsm_api.h:1596 next_metric_counter_info_offset
    fn next_metric_counter_info_offset(&self) -> u32 {
        self.u32_at(4)
    }
    /// vpu_jsm_api.h:1599 group_id
    fn group_id(&self) -> u32 {
        self.u32_at(8)
    }
    /// vpu_jsm_api.h:1601 num_counters
    fn num_counters(&self) -> u32 {
        self.u32_at(12)
    }
    /// vpu_jsm_api.h:1603 metric_group_data_size
    #[allow(dead_code)]
    fn metric_group_data_size(&self) -> u32 {
        self.u32_at(16)
    }
    /// vpu_jsm_api.h:1607 domain
    fn domain(&self) -> u32 {
        self.u32_at(20)
    }
    /// vpu_jsm_api.h:1617 name_string_size
    fn name_string_size(&self) -> u32 {
        self.u32_at(24)
    }
    /// vpu_jsm_api.h:1619 description_string_size
    fn description_string_size(&self) -> u32 {
        self.u32_at(28)
    }
    /// vpu_jsm_api.h:1622 sampling_type
    fn sampling_type(&self) -> u32 {
        self.u32_at(32)
    }
}

struct MetricCounterDesc<'a> {
    buf: &'a [u8],
}

impl<'a> MetricCounterDesc<'a> {
    fn u32_at(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.buf[off..off + 4].try_into().unwrap())
    }
    /// vpu_jsm_api.h:1637 next_metric_counter_info_offset
    fn next_metric_counter_info_offset(&self) -> u32 {
        self.u32_at(0)
    }
    /// vpu_jsm_api.h:1646 tier
    fn tier(&self) -> u32 {
        self.u32_at(12)
    }
    /// vpu_jsm_api.h:1648 metric_type
    fn metric_type(&self) -> u32 {
        self.u32_at(16)
    }
    /// vpu_jsm_api.h:1650 metric_value_type
    fn metric_value_type(&self) -> u32 {
        self.u32_at(20)
    }
    /// vpu_jsm_api.h:1658 name_string_size
    fn name_string_size(&self) -> u32 {
        self.u32_at(24)
    }
    /// vpu_jsm_api.h:1660 description_string_size
    fn description_string_size(&self) -> u32 {
        self.u32_at(28)
    }
    /// vpu_jsm_api.h:1662 component_string_size
    fn component_string_size(&self) -> u32 {
        self.u32_at(32)
    }
    /// vpu_jsm_api.h:1664 units_string_size
    fn units_string_size(&self) -> u32 {
        self.u32_at(36)
    }
}

/// vpu_device.cpp:80-87 assignDescriptorString
fn assign_descriptor_string(src: &[u8]) -> String {
    let s = String::from_utf8_lossy(src).into_owned();
    match s.find('\0') {
        Some(pos) => s[..pos].to_string(),
        None => s,
    }
}

/// vpu_device.hpp:34-59 class VPUDevice
pub struct VpuDevice {
    hw_info: VpuHwInfo,
    groups_info: RefCell<Vec<GroupInfo>>,
    dev_path: String,
    os_infc: Arc<dyn OsInterface>,

    /// vpu_device.hpp:56-58 version strings.
    pub jsm_api_version: String,
    pub jsm_cmd_api_version: String,
    pub mapped_inference_version: String,
}

impl VpuDevice {
    /// vpu_device.cpp:27-29 VPUDevice(devPath, osInfc)
    pub fn new(dev_path: String, os_infc: Arc<dyn OsInterface>) -> VpuDevice {
        VpuDevice {
            hw_info: VpuHwInfo::default(),
            groups_info: RefCell::new(Vec::new()),
            dev_path,
            os_infc,
            jsm_api_version: String::new(),
            jsm_cmd_api_version: String::new(),
            mapped_inference_version: String::new(),
        }
    }

    /// vpu_device.cpp:375-383 createDeviceContext — every L0 Context gets
    /// its own VPUDriverApi + VPUDeviceContext over this device's node.
    pub fn create_device_context(
        &self,
    ) -> Option<std::sync::Arc<crate::vpu::device_context::VpuDeviceContext>> {
        let drv_api = VpuDriverApi::open_driver_api(self.dev_path.clone(), self.os_infc.clone())?;
        Some(std::sync::Arc::new(
            crate::vpu::device_context::VpuDeviceContext::new(drv_api, self.hw_info.clone()),
        ))
    }

    /// vpu_device.cpp:328-345 init — open the driver api, check it is an
    /// intel_vpu/intel_npu device, initialize caps.
    pub fn init(&mut self) -> bool {
        if self.dev_path.is_empty() {
            crate::log_w!("Device node is null");
            return false;
        }

        let drv_api = VpuDriverApi::open_driver_api(self.dev_path.clone(), self.os_infc.clone());
        match drv_api {
            Some(api) if api.is_vpu_device() => {
                if !self.initialize_caps(&api) {
                    crate::log_w!("Failed to initialize VPU device capabilities");
                    return false;
                }
            }
            _ => return false,
        }

        log_m!(
            LOGM_DEVICE,
            "VPU device initialized successfully ({})",
            self.dev_path
        );
        true
    }

    /// vpu_device.cpp:31-78 initializeCaps — the whole getDeviceParam
    /// sequence. NOTE line 48-49: tileConfig = ~param & tileFuseMask (the
    /// KMD param is a fuse-OFF mask; invert then mask).
    fn initialize_caps(&mut self, drv_api: &Arc<VpuDriverApi>) -> bool {
        let device_id = match drv_api.get_device_param_u32(DRM_IVPU_PARAM_DEVICE_ID, 0) {
            Ok(v) => v,
            Err(_) => {
                log_e!("Failed to initialize hardware info");
                return false;
            }
        };

        let mut hw_info = match get_hw_info_by_device_id(device_id) {
            Ok(h) => h,
            Err(_) => {
                log_e!("Failed to initialize hardware info");
                return false;
            }
        };
        hw_info.device_id = device_id;

        // vpu_device.cpp:38-52 — each getDeviceParam throw aborts init
        // (the C++ wraps the whole block in one try/catch).
        macro_rules! param {
            ($t:ident, $p:expr, $i:expr) => {
                match drv_api.$t($p, $i) {
                    Ok(v) => v,
                    Err(_) => {
                        log_e!("Failed to initialize hardware info");
                        return false;
                    }
                }
            };
        }
        hw_info.device_revision = param!(get_device_param_u16, DRM_IVPU_PARAM_DEVICE_REVISION, 0);
        hw_info.max_hardware_contexts =
            param!(get_device_param_u32, DRM_IVPU_PARAM_NUM_CONTEXTS, 0);
        hw_info.core_clock_rate = param!(get_device_param_u32, DRM_IVPU_PARAM_CORE_CLOCK_RATE, 0);
        hw_info.platform_type = param!(get_device_param_u32, DRM_IVPU_PARAM_PLATFORM_TYPE, 0);
        hw_info.fw_mapped_inference_version = param!(
            get_device_param,
            DRM_IVPU_PARAM_FW_API_VERSION,
            hw_info.fw_mapped_inference_index
        );
        hw_info.fw_jsm_cmd_api_version = param!(
            get_device_param,
            DRM_IVPU_PARAM_FW_API_VERSION,
            hw_info.fw_jsm_cmd_api_ver_index
        );
        hw_info.fw_jsm_api_version = param!(
            get_device_param,
            DRM_IVPU_PARAM_FW_API_VERSION,
            hw_info.fw_jsm_api_ver_index
        );
        let tile_config_param = param!(get_device_param_u32, DRM_IVPU_PARAM_TILE_CONFIG, 0);
        hw_info.tile_config = !tile_config_param & hw_info.tile_fuse_mask;

        // vpu_device.cpp:51-52 — ignoreError = true
        hw_info.fw_preempt_buf_size =
            drv_api.get_device_param_or_default(DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE, 0, 0);

        if drv_api.check_prime_buffers_capability() {
            hw_info.prime_buffers_capability = true;
        }
        if drv_api.check_device_capability(DRM_IVPU_CAP_METRIC_STREAMER) {
            hw_info.metric_streamer_capability = true;
        }
        if drv_api.check_device_capability(DRM_IVPU_CAP_DMA_MEMORY_RANGE) {
            hw_info.dma_memory_range_capability = true;
        }
        if drv_api.check_device_capability(DRM_IVPU_CAP_MANAGE_CMDQ) {
            hw_info.cmd_queue_creation_capability = true;
        }
        if drv_api.check_device_capability(DRM_IVPU_CAP_CMDQ_SET_PRIORITY) {
            hw_info.cmd_queue_set_priority_capability = true;
        }
        // Disable userptr for NPU37XX to avoid performance degradation
        // (vpu_device.cpp:68-71).
        if hw_info.npu_arch > NpuArch::Npu37xx
            && drv_api.check_device_capability(DRM_IVPU_CAP_BO_CREATE_FROM_USERPTR)
        {
            hw_info.user_ptr_capability = true;
        }

        self.jsm_api_version = drv_api.get_fw_component_version(hw_info.fw_jsm_api_ver_index);
        self.jsm_cmd_api_version =
            drv_api.get_fw_component_version(hw_info.fw_jsm_cmd_api_ver_index);
        self.mapped_inference_version =
            drv_api.get_fw_component_version(hw_info.fw_mapped_inference_index);

        self.hw_info = hw_info;
        true
    }

    /// vpu_device.cpp:347-349 getHwInfo
    pub fn get_hw_info(&self) -> &VpuHwInfo {
        &self.hw_info
    }

    /// vpu_device.cpp:351-353 getCapMetricStreamer
    pub fn get_cap_metric_streamer(&self) -> bool {
        self.hw_info.metric_streamer_capability
    }

    /// vpu_device.cpp:355-357 getCapCmdQueueCreation
    pub fn get_cap_cmd_queue_creation(&self) -> bool {
        self.hw_info.cmd_queue_creation_capability
    }

    /// vpu_device.cpp:89-326 getMetricGroupsInfo — cached; walks the FW
    /// group/counter descriptor chain with all the bounds checks.
    pub fn get_metric_groups_info(&self) -> std::cell::Ref<'_, Vec<GroupInfo>> {
        let metric_group_mask: u64 = !0u64;

        if !self.groups_info.borrow().is_empty() {
            return self.groups_info.borrow();
        }

        let drv_api =
            match VpuDriverApi::open_driver_api(self.dev_path.clone(), self.os_infc.clone()) {
                Some(api) => api,
                None => return self.groups_info.borrow(),
            };

        // to obtain all metric groups (vpu_device.cpp:102-106)
        let mut get_info_params: DrmIvpuMetricStreamerGetData = Default::default();
        get_info_params.metric_group_mask = metric_group_mask;
        get_info_params.buffer_ptr = 0;
        get_info_params.buffer_size = 0;

        if drv_api.metric_streamer_get_info(&mut get_info_params) != 0 {
            crate::log_w!(
                "Failed to call metric_streamer_get_info ioctl. Size information not obtained."
            );
            return self.groups_info.borrow();
        }

        let metric_groups_info_size = get_info_params.data_size as usize;

        if metric_groups_info_size == 0 {
            crate::log_w!("No metric groups received");
            return self.groups_info.borrow();
        }

        let metric_groups_info = vec![0u8; metric_groups_info_size];

        let mut get_info_params: DrmIvpuMetricStreamerGetData = Default::default();
        get_info_params.metric_group_mask = metric_group_mask;
        get_info_params.buffer_ptr = metric_groups_info.as_ptr() as u64;
        get_info_params.buffer_size = metric_groups_info_size as u64;

        if drv_api.metric_streamer_get_info(&mut get_info_params) != 0 {
            log_e!("Failed to call metric_streamer_get_info ioctl. No data obtained.");
            return self.groups_info.borrow();
        }

        // vpu_device.cpp:136-141 — the descriptor walk.
        let mut group_offset: usize = 0;

        loop {
            if group_offset + GROUP_DESC_SIZE > metric_groups_info.len() {
                log_e!("Next metric group descriptor pointer is out of buffer bounds");
                return self.groups_info.borrow();
            }
            let group_desc = MetricGroupDesc {
                buf: &metric_groups_info[group_offset..],
            };

            let mut group_info = GroupInfo::default();

            let first_metric_offset = group_desc.next_metric_counter_info_offset() as usize;
            group_info.group_index = group_desc.group_id();
            group_info.metric_count = group_desc.num_counters();
            group_info.domain = group_desc.domain();
            group_info.sampling_type = group_desc.sampling_type();
            let group_name_string_size = group_desc.name_string_size() as usize;
            let group_description_string_size = group_desc.description_string_size() as usize;

            let mut counter_offset = group_offset + first_metric_offset;

            let buffer_end = metric_groups_info.len();

            if counter_offset + COUNTER_DESC_SIZE > buffer_end {
                log_e!("Counter descriptor is out of buffer bounds");
                return self.groups_info.borrow();
            }

            let max_possible_counters = (buffer_end - counter_offset) / COUNTER_DESC_SIZE;

            if group_info.metric_count as usize > max_possible_counters {
                log_e!(
                    "num_counters value {} exceeds maximum counters that can fit in buffer ({})",
                    group_info.metric_count,
                    max_possible_counters
                );
                return self.groups_info.borrow();
            }

            // vpu_device.cpp:177-199 — group name/description follow the
            // group descriptor.
            let group_base = group_offset;
            let group_name_ptr = group_base + GROUP_DESC_SIZE;
            let group_description_ptr = group_name_ptr + group_name_string_size;

            if group_name_string_size != 0 {
                if group_name_ptr + group_name_string_size > buffer_end {
                    log_e!("Metric group name is out of buffer bounds");
                    return self.groups_info.borrow();
                }
                group_info.metric_group_name = assign_descriptor_string(
                    &metric_groups_info[group_name_ptr..group_name_ptr + group_name_string_size],
                );
            }

            if group_description_string_size != 0 {
                if group_description_ptr + group_description_string_size > buffer_end {
                    log_e!("Metric group description is out of buffer bounds");
                    return self.groups_info.borrow();
                }
                group_info.metric_group_description = assign_descriptor_string(
                    &metric_groups_info[group_description_ptr
                        ..group_description_ptr + group_description_string_size],
                );
            }

            log_m!(LOGM_METRIC, "========================================");
            log_m!(
                LOGM_METRIC,
                "next_metric_group_info_offset: {}",
                group_desc.next_metric_group_info_offset()
            );
            log_m!(
                LOGM_METRIC,
                "next_metric_counter_info_offset: {}",
                first_metric_offset
            );
            log_m!(LOGM_METRIC, "group_id: {}", group_info.group_index);
            log_m!(LOGM_METRIC, "num_counters: {}", group_info.metric_count);
            log_m!(LOGM_METRIC, "domain: {}", group_info.domain);
            log_m!(LOGM_METRIC, "sampling_type: {}", group_info.sampling_type);

            // vpu_device.cpp:216-306 — the counter chain.
            for i in 0..group_info.metric_count {
                if counter_offset + COUNTER_DESC_SIZE > buffer_end {
                    log_e!("Counter descriptor is out of buffer bounds");
                    return self.groups_info.borrow();
                }
                let counter_desc = MetricCounterDesc {
                    buf: &metric_groups_info[counter_offset..],
                };

                let mut counter_info = CounterInfo::default();

                counter_info.tier = counter_desc.tier();
                counter_info.metric_type = counter_desc.metric_type();
                counter_info.value_type = counter_desc.metric_value_type();
                let name_string_size = counter_desc.name_string_size() as usize;
                let description_string_size = counter_desc.description_string_size() as usize;
                let component_string_size = counter_desc.component_string_size() as usize;
                let units_string_size = counter_desc.units_string_size() as usize;

                let counter_base = counter_offset;
                let name_ptr = counter_base + COUNTER_DESC_SIZE;
                let description_ptr = name_ptr + name_string_size;
                let component_ptr = description_ptr + description_string_size;
                let units_ptr = component_ptr + component_string_size;

                if name_string_size != 0 {
                    if name_ptr + name_string_size > buffer_end {
                        log_e!("Metric counter name is out of buffer bounds");
                        return self.groups_info.borrow();
                    }
                    counter_info.metric_name = assign_descriptor_string(
                        &metric_groups_info[name_ptr..name_ptr + name_string_size],
                    );
                }

                if description_string_size != 0 {
                    if description_ptr + description_string_size > buffer_end {
                        log_e!("Metric counter description is out of buffer bounds");
                        return self.groups_info.borrow();
                    }
                    counter_info.metric_description = assign_descriptor_string(
                        &metric_groups_info
                            [description_ptr..description_ptr + description_string_size],
                    );
                }

                if component_string_size != 0 {
                    if component_ptr + component_string_size > buffer_end {
                        log_e!("Metric counter component is out of buffer bounds");
                        return self.groups_info.borrow();
                    }
                    counter_info.component = assign_descriptor_string(
                        &metric_groups_info[component_ptr..component_ptr + component_string_size],
                    );
                }

                if units_string_size != 0 {
                    if units_ptr + units_string_size > buffer_end {
                        log_e!("Metric counter units are out of buffer bounds");
                        return self.groups_info.borrow();
                    }
                    counter_info.units = assign_descriptor_string(
                        &metric_groups_info[units_ptr..units_ptr + units_string_size],
                    );
                }

                group_info.counter_info.push(counter_info);

                if i + 1 < group_info.metric_count {
                    let next =
                        counter_offset + counter_desc.next_metric_counter_info_offset() as usize;
                    if next + COUNTER_DESC_SIZE > buffer_end {
                        log_e!("Next counter descriptor pointer is out of buffer bounds");
                        return self.groups_info.borrow();
                    }
                    counter_offset = next;
                }
            }

            self.groups_info.borrow_mut().push(group_info);

            // vpu_device.cpp:310-322 — advance to the next group or stop.
            let next_group_offset = group_desc.next_metric_group_info_offset();
            if next_group_offset != 0 {
                let next = group_offset + next_group_offset as usize;
                if next + GROUP_DESC_SIZE > buffer_end {
                    log_e!("Next metric group descriptor pointer is out of buffer bounds");
                    return self.groups_info.borrow();
                }
                group_offset = next;
            } else {
                break;
            }
        }

        self.groups_info.borrow()
    }

    /// vpu_device.cpp:359-373 isConnected — heartbeat param read.
    pub fn is_connected(&self) -> bool {
        let drv_api = VpuDriverApi::open_driver_api(self.dev_path.clone(), self.os_infc.clone());
        match drv_api {
            Some(api) if api.is_vpu_device() => {
                if api
                    .get_device_param(DRM_IVPU_PARAM_ENGINE_HEARTBEAT, 0)
                    .is_ok()
                {
                    log_m!(LOGM_DEVICE, "Device connected");
                    true
                } else {
                    log_e!("Device not connected");
                    false
                }
            }
            _ => false,
        }
    }

    /// vpu_device.cpp:385-425 getBDF — parse domain/bus/dev/func out of the
    /// /sys device link. Returns 0 on success, -1 on failure.
    pub fn get_bdf(&self, domain: &mut u32, bus: &mut u32, dev: &mut u32, func: &mut u32) -> i32 {
        let drv_api =
            match VpuDriverApi::open_driver_api(self.dev_path.clone(), self.os_infc.clone()) {
                Some(api) => api,
                None => {
                    log_e!("Failed to open openDriverApi");
                    return -1;
                }
            };

        let dev_link = drv_api.get_device_link();
        if dev_link.is_empty() {
            log_e!("Failed to find deviec link path");
            return -1;
        }

        // Expect devLink = '../../devices/pci0000:00/0000:00:0b.0/accel/accel0'
        // (vpu_device.cpp:398-400).
        let pos = match dev_link.find("accel") {
            Some(p) if p >= 13 && p < dev_link.len() => p,
            _ => {
                log_e!("Failed to find 'accel' in device link path");
                return -1;
            }
        };

        let bytes = dev_link.as_bytes();
        // std::from_chars with base 16 (vpu_device.cpp:407-421).
        let hx = |from: usize, to: usize| -> Option<u32> {
            u32::from_str_radix(std::str::from_utf8(&bytes[from..to]).ok()?, 16).ok()
        };

        *domain = hx(pos - 13, pos - 9).unwrap_or(*domain);
        *bus = hx(pos - 8, pos - 6).unwrap_or(*bus);
        *dev = hx(pos - 5, pos - 3).unwrap_or(*dev);
        *func = hx(pos - 2, pos - 1).unwrap_or(*func);

        0
    }

    /// vpu_device.cpp:427-447 getActiveTime — npu_busy_time_us from sysfs.
    pub fn get_active_time(&self, active_time_us: &mut u64) -> bool {
        let drv_api =
            match VpuDriverApi::open_driver_api(self.dev_path.clone(), self.os_infc.clone()) {
                Some(api) => api,
                None => {
                    log_e!("Failed to open openDriverApi");
                    return false;
                }
            };
        let dev_sys_path = drv_api.get_sys_device_absolute_path();

        let active_time = self.os_infc.osi_read_file(
            std::path::Path::new(&(dev_sys_path + "npu_busy_time_us")),
            255,
        );
        if active_time.is_empty() {
            return false;
        }

        match active_time.trim_end_matches('\0').trim().parse::<u64>() {
            Ok(v) => {
                *active_time_us = v;
                true
            }
            Err(_) => {
                log_e!("Failed to read active driver time");
                false
            }
        }
    }

    /// getNpuMemoryUtilization — `npu_memory_utilization` from sysfs: the
    /// sum of every resident BO's size across ALL processes plus the
    /// driver's own internal BOs (ivpu_sysfs.c, pages-allocated lifetime —
    /// `ivpu_bo_is_resident` = `!!bo->base.pages`, not MMU-bound). No C++
    /// counterpart: this counter feeds the zes memory tables (zes_api.h
    /// zesMemoryGetState).
    pub fn get_memory_utilization(&self, mem_bytes: &mut u64) -> bool {
        let drv_api =
            match VpuDriverApi::open_driver_api(self.dev_path.clone(), self.os_infc.clone()) {
                Some(api) => api,
                None => {
                    log_e!("Failed to open openDriverApi");
                    return false;
                }
            };
        let dev_sys_path = drv_api.get_sys_device_absolute_path();

        let mem = self.os_infc.osi_read_file(
            std::path::Path::new(&(dev_sys_path + "npu_memory_utilization")),
            255,
        );
        if mem.is_empty() {
            return false;
        }

        match mem.trim_end_matches('\0').trim().parse::<u64>() {
            Ok(v) => {
                *mem_bytes = v;
                true
            }
            Err(_) => {
                log_e!("Failed to read NPU memory utilization");
                false
            }
        }
    }

    /// Host-pool sizes: MemTotal/MemAvailable from /proc/meminfo, KiB ->
    /// bytes. NPU "device memory" is host DDR (shmem pages — the UMA
    /// property; there is no separate device pool), so the pool the device
    /// allocates from is the host pool. No C++ counterpart: these feed the
    /// zes memory tables (zes_api.h zesMemoryGet{Properties,State}) and
    /// zeDeviceGetMemoryProperties.
    pub fn get_host_memory(&self, total_bytes: &mut u64, available_bytes: &mut u64) -> bool {
        let meminfo = self
            .os_infc
            .osi_read_file(std::path::Path::new("/proc/meminfo"), 4096);
        if meminfo.is_empty() {
            log_e!("Failed to read /proc/meminfo");
            return false;
        }

        let mut have_total = false;
        let mut have_available = false;
        for line in meminfo.lines() {
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some("MemTotal:") => {
                    if let Some(kib) = parts.next().and_then(|v| v.parse::<u64>().ok()) {
                        *total_bytes = kib * 1024;
                        have_total = true;
                    }
                }
                Some("MemAvailable:") => {
                    if let Some(kib) = parts.next().and_then(|v| v.parse::<u64>().ok()) {
                        *available_bytes = kib * 1024;
                        have_available = true;
                    }
                }
                _ => {}
            }
            if have_total && have_available {
                return true;
            }
        }
        log_e!("MemTotal/MemAvailable missing from /proc/meminfo");
        false
    }

    /// The `/dev/accel/accel<N>` path this device opened — the match key
    /// for attributing /proc/<pid>/fd entries to this device (the fdinfo
    /// per-process scan behind zesDeviceProcessesGetState).
    pub fn get_dev_path(&self) -> &str {
        &self.dev_path
    }
}
