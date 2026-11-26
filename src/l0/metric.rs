//! level_zero_driver/source/metric.{cpp,hpp} + metric_query.cpp +
//! metric_streamer.cpp + api/zet_metric.cpp — the L0 metric surface (1:1):
//! Metric / MetricGroup / MetricContext / MetricQueryPool / MetricQuery /
//! MetricStreamer and the zet* entry points.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::l0::context::Context;
use crate::l0::device::Device;
use crate::l0::event::Event;
use crate::l0::handles::*;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::buffer_object::BoType;
use crate::vpu::command::get_fw_data_cache_align;
use crate::vpu::command::query_command::VpuQueryCommand;
use crate::vpu::device::CounterInfo;
use crate::vpu::log::{LOGM_DEVICE, LOGM_METRIC};

// ---------------------------------------------------------------------------
// zet_api.h — the metric C ABI (layouts pinned in tests).
// ---------------------------------------------------------------------------

pub type zet_metric_handle_t = *mut c_void;
pub type zet_metric_group_handle_t = *mut c_void;
pub type zet_metric_streamer_handle_t = *mut c_void;
pub type zet_metric_query_pool_handle_t = *mut c_void;
pub type zet_metric_query_handle_t = *mut c_void;

pub const ZET_MAX_METRIC_GROUP_NAME: usize = 256;
pub const ZET_MAX_METRIC_GROUP_DESCRIPTION: usize = 256;
pub const ZET_MAX_METRIC_NAME: usize = 256;
pub const ZET_MAX_METRIC_DESCRIPTION: usize = 256;
pub const ZET_MAX_METRIC_COMPONENT: usize = 256;
pub const ZET_MAX_METRIC_RESULT_UNITS: usize = 256;

/// zet_api.h:84-99 zet_structure_type_t (metric members).
pub const ZET_STRUCTURE_TYPE_METRIC_GROUP_PROPERTIES: u32 = 0x1;
pub const ZET_STRUCTURE_TYPE_METRIC_PROPERTIES: u32 = 0x2;
pub const ZET_STRUCTURE_TYPE_METRIC_STREAMER_DESC: u32 = 0x3;
pub const ZET_STRUCTURE_TYPE_METRIC_QUERY_POOL_DESC: u32 = 0x4;

/// zet_api.h:134-141 zet_value_type_t.
pub type zet_value_type_t = u32;
pub const ZET_VALUE_TYPE_UINT32: zet_value_type_t = 0;
pub const ZET_VALUE_TYPE_UINT64: zet_value_type_t = 1;
pub const ZET_VALUE_TYPE_FLOAT32: zet_value_type_t = 2;
pub const ZET_VALUE_TYPE_FLOAT64: zet_value_type_t = 3;
pub const ZET_VALUE_TYPE_BOOL8: zet_value_type_t = 4;
pub const ZET_VALUE_TYPE_STRING: zet_value_type_t = 5;
pub const ZET_VALUE_TYPE_UINT8: zet_value_type_t = 6;
pub const ZET_VALUE_TYPE_UINT16: zet_value_type_t = 7;

/// zet_api.h:1133-1151 zet_metric_type_t.
pub type zet_metric_type_t = u32;
pub const ZET_METRIC_TYPE_DURATION: zet_metric_type_t = 0;
pub const ZET_METRIC_TYPE_EVENT: zet_metric_type_t = 1;
pub const ZET_METRIC_TYPE_EVENT_WITH_RANGE: zet_metric_type_t = 2;
pub const ZET_METRIC_TYPE_THROUGHPUT: zet_metric_type_t = 3;
pub const ZET_METRIC_TYPE_TIMESTAMP: zet_metric_type_t = 4;
pub const ZET_METRIC_TYPE_FLAG: zet_metric_type_t = 5;
pub const ZET_METRIC_TYPE_RATIO: zet_metric_type_t = 6;
pub const ZET_METRIC_TYPE_RAW: zet_metric_type_t = 7;

/// zet_api.h:1073-1078 zet_metric_group_sampling_type_flag_t.
pub const ZET_METRIC_GROUP_SAMPLING_TYPE_FLAG_EVENT_BASED: u32 = 1 << 0;
pub const ZET_METRIC_GROUP_SAMPLING_TYPE_FLAG_TIME_BASED: u32 = 1 << 1;

/// zet_api.h:1196-1206 zet_metric_group_calculation_type_t.
pub const ZET_METRIC_GROUP_CALCULATION_TYPE_METRIC_VALUES: u32 = 0;
pub const ZET_METRIC_GROUP_CALCULATION_TYPE_MAX_METRIC_VALUES: u32 = 1;

/// zet_api.h:1230-1241 zet_metric_query_pool_type_t.
pub const ZET_METRIC_QUERY_POOL_TYPE_PERFORMANCE: u32 = 0;
pub const ZET_METRIC_QUERY_POOL_TYPE_EXECUTION: u32 = 1;

/// zet_api.h union zet_value_t (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub union zet_value_t {
    pub ui32: u32,
    pub ui64: u64,
    pub fp32: f32,
    pub fp64: f64,
    pub b8: u8,
}

/// zet_api.h struct zet_typed_value_t.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct zet_typed_value_t {
    pub type_: zet_value_type_t,
    pub value: zet_value_t,
}

#[repr(C)]
pub struct zet_metric_group_properties_t {
    pub stype: u32,
    pub pNext: *mut c_void,
    pub name: [std::ffi::c_char; ZET_MAX_METRIC_GROUP_NAME],
    pub description: [std::ffi::c_char; ZET_MAX_METRIC_GROUP_DESCRIPTION],
    pub samplingType: u32,
    pub domain: u32,
    pub metricCount: u32,
}

#[repr(C)]
pub struct zet_metric_properties_t {
    pub stype: u32,
    pub pNext: *mut c_void,
    pub name: [std::ffi::c_char; ZET_MAX_METRIC_NAME],
    pub description: [std::ffi::c_char; ZET_MAX_METRIC_DESCRIPTION],
    pub component: [std::ffi::c_char; ZET_MAX_METRIC_COMPONENT],
    pub tierNumber: u32,
    pub metricType: zet_metric_type_t,
    pub resultType: zet_value_type_t,
    pub resultUnits: [std::ffi::c_char; ZET_MAX_METRIC_RESULT_UNITS],
}

#[repr(C)]
pub struct zet_metric_streamer_desc_t {
    pub stype: u32,
    pub pNext: *const c_void,
    pub notifyEveryNReports: u32,
    pub samplingPeriod: u32,
}

#[repr(C)]
pub struct zet_metric_query_pool_desc_t {
    pub stype: u32,
    pub pNext: *const c_void,
    pub type_: u32,
    pub count: u32,
}

// ---------------------------------------------------------------------------
// source/metric.cpp — Metric / MetricGroup / MetricContext.
// ---------------------------------------------------------------------------

/// metric.hpp:49-66 Metric : _zet_metric_handle_t. Owned by its MetricGroup
/// (Arc); the handle is the Arc raw pointer.
pub struct Metric {
    properties: zet_metric_properties_t,
}

impl Metric {
    /// metric.cpp:20-21.
    fn new(properties: zet_metric_properties_t) -> Arc<Metric> {
        Arc::new(Metric { properties })
    }

    /// metric.cpp:23-44 getMetricType — the CounterInfo::MetricType →
    /// zet_metric_type_t table.
    fn get_metric_type(metric_type_input: u32) -> zet_metric_type_t {
        // metric_info.hpp:24-34 — METRIC_TYPE_DURATION..RAW, the same order
        // as ZET_METRIC_TYPE_* (zet_api.h:1133-1140).
        const METRIC_MAP: [(u32, zet_metric_type_t); 8] = [
            (0, ZET_METRIC_TYPE_DURATION),
            (1, ZET_METRIC_TYPE_EVENT),
            (2, ZET_METRIC_TYPE_EVENT_WITH_RANGE),
            (3, ZET_METRIC_TYPE_THROUGHPUT),
            (4, ZET_METRIC_TYPE_TIMESTAMP),
            (5, ZET_METRIC_TYPE_FLAG),
            (6, ZET_METRIC_TYPE_RATIO),
            (7, ZET_METRIC_TYPE_RAW),
        ];
        for (input, output) in METRIC_MAP {
            if input == metric_type_input {
                return output;
            }
        }
        crate::log_w!("Unsupported metric type provided: {}", metric_type_input);
        0x7fff_ffff // ZET_METRIC_TYPE_FORCE_UINT32
    }

    /// metric.cpp:46-61 getValueType.
    fn get_value_type(value_type_input: u32) -> zet_value_type_t {
        // metric_info.hpp:36-42 — VALUE_TYPE_UINT32..BOOL8.
        const VALUE_MAP: [(u32, zet_value_type_t); 5] = [
            (0, ZET_VALUE_TYPE_UINT32),
            (1, ZET_VALUE_TYPE_UINT64),
            (2, ZET_VALUE_TYPE_FLOAT32),
            (3, ZET_VALUE_TYPE_FLOAT64),
            (4, ZET_VALUE_TYPE_BOOL8),
        ];
        for (input, output) in VALUE_MAP {
            if input == value_type_input {
                return output;
            }
        }
        crate::log_w!("Unsupported value type provided: {}", value_type_input);
        0x7fff_ffff // ZET_VALUE_TYPE_FORCE_UINT32
    }

    /// metric.cpp:63-78 getMetricValueSize.
    fn get_metric_value_size(value_type_input: u32) -> usize {
        match value_type_input {
            0 | 2 => 4, // UINT32 | FLOAT32
            1 | 3 => 8, // UINT64 | FLOAT64
            4 => 1,     // BOOL8
            _ => 0,
        }
    }

    /// metric.cpp:80-91 getProperties.
    pub fn get_properties(&self, p_properties: *mut zet_metric_properties_t) -> ze_result_t {
        unsafe {
            if p_properties.is_null() {
                log_e!("Metric properties pointer passed is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            std::ptr::write(p_properties, read_fields(&self.properties));
            log_m!(LOGM_METRIC, "Metric properties retrieved successfully");
            ZE_RESULT_SUCCESS
        }
    }
}

/// The zet_* structs contain raw c_char arrays; the Rust struct is not Copy
/// (the union is), so copy field-wise through a raw byte copy.
fn read_fields<T>(src: &T) -> T {
    unsafe { std::ptr::read(src as *const T) }
}

/// metric.hpp:68-105 MetricGroup : _zet_metric_group_handle_t.
pub struct MetricGroup {
    activated: AtomicBool,
    properties: zet_metric_group_properties_t,
    allocation_size: usize,
    metrics: Vec<Arc<Metric>>,
    group_index: u32,
    number_of_metric_groups: usize,
}

impl MetricGroup {
    /// metric.cpp:93-102.
    fn new(
        properties: zet_metric_group_properties_t,
        allocation_size: usize,
        metrics: Vec<Arc<Metric>>,
        group_index: u32,
        number_of_metric_groups: usize,
    ) -> MetricGroup {
        MetricGroup {
            activated: AtomicBool::new(false),
            properties,
            allocation_size,
            metrics,
            group_index,
            number_of_metric_groups,
        }
    }

    /// metric.cpp:104-115 getProperties.
    pub fn get_properties(&self, p_properties: *mut zet_metric_group_properties_t) -> ze_result_t {
        unsafe {
            if p_properties.is_null() {
                log_e!("MetricGroup properties pointer passed is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            std::ptr::write(p_properties, read_fields(&self.properties));
            log_m!(LOGM_METRIC, "MetricGroup properties retrieved successfully");
            ZE_RESULT_SUCCESS
        }
    }

    /// metric.cpp:117-141 getMetric.
    pub fn get_metric(
        &self,
        p_count: *mut u32,
        ph_metrics: *mut zet_metric_handle_t,
    ) -> ze_result_t {
        unsafe {
            if p_count.is_null() {
                log_e!("Invalid pCount pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if *p_count == 0 {
                *p_count = self.metrics.len() as u32;
                return ZE_RESULT_SUCCESS;
            }
            if *p_count as usize > self.metrics.len() {
                *p_count = self.metrics.len() as u32;
            }
            if !ph_metrics.is_null() {
                for i in 0..*p_count as usize {
                    *ph_metrics.add(i) = Arc::as_ptr(&self.metrics[i]) as *mut c_void;
                }
            } else {
                log_m!(LOGM_METRIC, "Input metric handle pointer is NULL");
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// metric.cpp:143-171 calculateMetricValues (dispatcher).
    pub fn calculate_metric_values(
        &self,
        type_: u32,
        raw_data_size: usize,
        p_raw_data: *const u8,
        p_metric_value_count: *mut u32,
        p_metric_values: *mut zet_typed_value_t,
    ) -> ze_result_t {
        if p_raw_data.is_null() {
            log_e!("Invalid pRawData pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if p_metric_value_count.is_null() {
            log_e!("Invalid pMetricValueCount pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if type_ > ZET_METRIC_GROUP_CALCULATION_TYPE_MAX_METRIC_VALUES {
            log_e!("Invalid metric group calculation type");
            return ZE_RESULT_ERROR_INVALID_ENUMERATION;
        }

        match type_ {
            ZET_METRIC_GROUP_CALCULATION_TYPE_METRIC_VALUES => self.calculate_metric_values_impl(
                raw_data_size,
                p_raw_data,
                p_metric_value_count,
                p_metric_values,
            ),
            ZET_METRIC_GROUP_CALCULATION_TYPE_MAX_METRIC_VALUES => self
                .calculate_max_metric_values(
                    raw_data_size,
                    p_raw_data,
                    p_metric_value_count,
                    p_metric_values,
                ),
            _ => ZE_RESULT_ERROR_INVALID_ARGUMENT,
        }
    }

    /// metric.cpp:173-209 calculateMetricValues (worker).
    fn calculate_metric_values_impl(
        &self,
        raw_data_size: usize,
        p_raw_data: *const u8,
        p_metric_value_count: *mut u32,
        p_metric_values: *mut zet_typed_value_t,
    ) -> ze_result_t {
        unsafe {
            let sample_count = raw_data_size / self.allocation_size;
            let metric_count = self.metrics.len() as u32;
            let metric_value_count = sample_count as u32 * metric_count;

            if *p_metric_value_count == 0 {
                *p_metric_value_count = metric_value_count;
                return ZE_RESULT_SUCCESS;
            }
            *p_metric_value_count = (*p_metric_value_count).min(metric_value_count);

            let mut p_raw = p_raw_data;
            for i in 0..*p_metric_value_count as usize {
                let properties = read_fields(&self.metrics[i % metric_count as usize].properties);
                let out = &mut *p_metric_values.add(i);
                out.type_ = properties.resultType;
                match properties.resultType {
                    ZET_VALUE_TYPE_UINT32 => out.value.ui32 = *(p_raw as *const u32),
                    ZET_VALUE_TYPE_UINT64 => out.value.ui64 = *(p_raw as *const u64),
                    ZET_VALUE_TYPE_FLOAT32 => out.value.fp32 = *(p_raw as *const f32),
                    ZET_VALUE_TYPE_FLOAT64 => out.value.fp64 = *(p_raw as *const f64),
                    ZET_VALUE_TYPE_BOOL8 => out.value.b8 = *p_raw,
                    _ => {}
                }
                p_raw = p_raw.add(self.allocation_size / self.metrics.len());
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// metric.cpp:211-260 calculateMaxMetricValues.
    fn calculate_max_metric_values(
        &self,
        raw_data_size: usize,
        p_raw_data: *const u8,
        p_metric_value_count: *mut u32,
        p_metric_values: *mut zet_typed_value_t,
    ) -> ze_result_t {
        unsafe {
            let metric_count = self.metrics.len() as u32;
            if *p_metric_value_count == 0 {
                *p_metric_value_count = metric_count;
                return ZE_RESULT_SUCCESS;
            }
            if *p_metric_value_count != metric_count {
                log_e!("The *pMetricValueCount should be equal to the number of metrics from a given group");
                return ZE_RESULT_ERROR_INVALID_SIZE;
            }

            let mut count = 0u32;
            self.calculate_metric_values_impl(
                raw_data_size,
                p_raw_data,
                &mut count,
                std::ptr::null_mut(),
            );

            let mut metric_values: Vec<zet_typed_value_t> = Vec::with_capacity(count as usize);
            metric_values.set_len(count as usize);
            self.calculate_metric_values_impl(
                raw_data_size,
                p_raw_data,
                &mut count,
                metric_values.as_mut_ptr(),
            );

            for i in 0..count as usize {
                let properties = read_fields(&self.metrics[i % metric_count as usize].properties);
                let out = &mut *p_metric_values.add(i % metric_count as usize);
                out.type_ = properties.resultType;
                let src = &metric_values[i];
                match properties.resultType {
                    ZET_VALUE_TYPE_UINT32 => {
                        out.value.ui32 = out.value.ui32.max(src.value.ui32);
                    }
                    ZET_VALUE_TYPE_UINT64 => {
                        out.value.ui64 = out.value.ui64.max(src.value.ui64);
                    }
                    ZET_VALUE_TYPE_FLOAT32 => {
                        out.value.fp32 = out.value.fp32.max(src.value.fp32);
                    }
                    ZET_VALUE_TYPE_FLOAT64 => {
                        out.value.fp64 = out.value.fp64.max(src.value.fp64);
                    }
                    ZET_VALUE_TYPE_BOOL8 => {
                        out.value.b8 = out.value.b8.max(src.value.b8);
                    }
                    _ => {}
                }
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// metric.hpp:91-94 activation status.
    pub fn set_activation_status(&self, activation_status: bool) {
        self.activated.store(activation_status, Ordering::SeqCst);
    }
    pub fn is_activated(&self) -> bool {
        self.activated.load(Ordering::SeqCst)
    }
    pub fn get_allocation_size(&self) -> usize {
        self.allocation_size
    }
    pub fn get_group_index(&self) -> u32 {
        self.group_index
    }
    pub fn get_number_of_metric_groups(&self) -> usize {
        self.number_of_metric_groups
    }
    pub fn get_metric_group_mask(&self) -> u32 {
        0x1 << self.group_index
    }
}

/// metric.hpp:107-125 MetricContext — the per-device activated-group tracker
/// (<domain, (MetricGroup*, vpuFd)>).
pub struct MetricContext {
    device: std::sync::atomic::AtomicPtr<Device>,
    activated_metric_groups: Mutex<Vec<(u32, (*mut MetricGroup, std::os::raw::c_int))>>,
}

/// metric.hpp:123 MIN_SAMPLING_RATE_NS.
pub const MIN_SAMPLING_RATE_NS: u32 = 1_000_000;

/// device.hpp:115-119 — the Device metric members
/// (metricGroups/metricsLoaded), shared with l0/device.rs.
pub struct DeviceMetricsState {
    pub loaded: AtomicBool,
    pub groups: Mutex<Option<Vec<Arc<MetricGroup>>>>,
}

impl Default for DeviceMetricsState {
    fn default() -> Self {
        DeviceMetricsState {
            loaded: AtomicBool::new(false),
            groups: Mutex::new(None),
        }
    }
}

impl MetricContext {
    /// metric.hpp:113-115 (the device pointer is fixed up once the Device
    /// has its stable Box address, Device::metric_context).
    pub fn new(device: *mut Device) -> MetricContext {
        MetricContext {
            device: std::sync::atomic::AtomicPtr::new(device),
            activated_metric_groups: Mutex::new(Vec::new()),
        }
    }

    pub fn set_device(&self, device: *mut Device) {
        self.device.store(device, Ordering::SeqCst);
    }

    fn device(&self) -> *mut Device {
        self.device.load(Ordering::SeqCst)
    }

    /// metric.cpp:262-278 deactivateMetricGroups.
    fn deactivate_metric_groups(&self, vpu_fd: std::os::raw::c_int) {
        let mut groups = self.activated_metric_groups.lock().unwrap();
        groups.retain(|x| {
            if x.1 .1 == vpu_fd {
                unsafe { (*x.1 .0).set_activation_status(false) };
                return false;
            }
            true
        });
        log_m!(
            LOGM_METRIC,
            "All Metric Groups activated by context with file descriptor {} have been deactivated!",
            vpu_fd
        );
    }

    /// metric.cpp:280-322 activateMetricGroup.
    fn activate_metric_group(
        &self,
        vpu_fd: std::os::raw::c_int,
        h_metric_group: zet_metric_group_handle_t,
    ) -> bool {
        let metric_group = unsafe { &*(h_metric_group as *const MetricGroup as *mut MetricGroup) };

        // Check metric group is available on device metricGroups list.
        if !unsafe {
            (*self.device())
                .is_metric_group_available(metric_group as *const MetricGroup as *mut MetricGroup)
        } {
            log_e!(
                "Metric Group input ({:p}) is not associated with device ({:p})",
                metric_group,
                self.device()
            );
            return false;
        }

        // Check if metric group is being held (was activated) by another context.
        if metric_group.is_activated() {
            log_e!("MetricGroup is currently activated by another context");
            return false;
        }

        let mut properties: zet_metric_group_properties_t = unsafe { std::mem::zeroed() };
        properties.stype = ZET_STRUCTURE_TYPE_METRIC_GROUP_PROPERTIES;
        metric_group.get_properties(&mut properties);

        let domain = properties.domain;
        let groups = self.activated_metric_groups.lock().unwrap();
        for (d, (group, fd)) in groups.iter() {
            if *d == domain {
                if *group == metric_group as *const MetricGroup as *mut MetricGroup && *fd == vpu_fd
                {
                    log_m!(
                        LOGM_METRIC,
                        "Metric Group ({:p}) already activated beforehand.",
                        metric_group
                    );
                    return true;
                }
                log_e!("Another Metric Group with the same domain is currently activated! Please select Metric Groups from different domains");
                return false;
            }
        }
        drop(groups);

        metric_group.set_activation_status(true);
        self.activated_metric_groups.lock().unwrap().push((
            domain,
            (
                metric_group as *const MetricGroup as *mut MetricGroup,
                vpu_fd,
            ),
        ));

        log_m!(
            LOGM_METRIC,
            "Metric Group ({:p}) from domain ({}) has been activated by context with file descriptor {}!",
            metric_group, domain, vpu_fd
        );
        true
    }

    /// metric.cpp:324-355 activateMetricGroups.
    pub fn activate_metric_groups(
        &self,
        vpu_fd: std::os::raw::c_int,
        count: u32,
        ph_metric_groups: *mut zet_metric_group_handle_t,
    ) -> ze_result_t {
        if !unsafe { (*self.device()).is_metrics_loaded() } {
            log_e!("Device is uninitialized");
            return ZE_RESULT_ERROR_UNINITIALIZED;
        }
        if count > 0 && ph_metric_groups.is_null() {
            log_e!(
                "Invalid size option passed in. count: {} when phMetricGroups is NULL",
                count
            );
            return ZE_RESULT_ERROR_INVALID_SIZE;
        }

        let mut result = ZE_RESULT_SUCCESS;
        // Deactivate all metric groups first and re-activate those passed in.
        self.deactivate_metric_groups(vpu_fd);
        for i in 0..count as usize {
            unsafe {
                if !self.activate_metric_group(vpu_fd, *ph_metric_groups.add(i)) {
                    log_e!("Activation failed for Metric Group with index {}.", i);
                    result = ZE_RESULT_ERROR_INVALID_ARGUMENT;
                }
            }
        }
        result
    }
}

// ---------------------------------------------------------------------------
// metric_query.cpp — MetricQueryPool / MetricQuery.
// ---------------------------------------------------------------------------

/// metric_query.cpp:30-40 — the firmware address-table layout:
/// struct { uint64_t addressTable[metricCount]; uint64_t data[metricCount]; }
fn get_metric_query_addr_table_offset(index: usize, group: &MetricGroup) -> usize {
    let metric_address_table_size =
        get_fw_data_cache_align(std::mem::size_of::<u64>() * group.get_number_of_metric_groups());
    index * get_fw_data_cache_align(metric_address_table_size + group.get_allocation_size())
}

fn get_metric_query_data_offset(index: usize, group: &MetricGroup) -> usize {
    let metric_address_table_size =
        get_fw_data_cache_align(std::mem::size_of::<u64>() * group.get_number_of_metric_groups());
    get_metric_query_addr_table_offset(index, group) + metric_address_table_size
}

/// metric_query.hpp:34-63 MetricQueryPool : IContextObject.
pub struct MetricQueryPool {
    p_context: *mut Context,
    ctx: Arc<crate::vpu::device_context::VpuDeviceContext>,
    metric_group: *mut MetricGroup,
    p_query_pool_buffer: Arc<crate::vpu::buffer_object::VpuBufferObject>,
    metric_queries: Mutex<Vec<Option<Box<MetricQuery>>>>,
}

impl MetricQueryPool {
    /// metric_query.cpp:42-56.
    pub fn new_boxed(
        p_context: *mut Context,
        metric_group: *mut MetricGroup,
        pool_size: usize,
    ) -> Result<Box<MetricQueryPool>, ze_result_t> {
        let ctx = unsafe { (*p_context).get_device_context().clone() };
        let buffer_size = get_metric_query_addr_table_offset(pool_size, unsafe { &*metric_group });
        let p_query_pool_buffer =
            ctx.create_untracked_buffer_object(buffer_size, BoType::CACHED_FW);
        let p_query_pool_buffer = match p_query_pool_buffer {
            Some(bo) => bo,
            None => {
                log_e!("Failed to allocate buffer object for metric query pool");
                return Err(ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY);
            }
        };
        unsafe {
            std::ptr::write_bytes(
                p_query_pool_buffer.get_base_pointer() as *mut u8,
                0,
                buffer_size,
            );
        }
        Ok(Box::new(MetricQueryPool {
            p_context,
            ctx,
            metric_group,
            p_query_pool_buffer,
            metric_queries: Mutex::new((0..pool_size).map(|_| None).collect()),
        }))
    }

    /// metric_query.cpp:58-103 createMetricQuery.
    pub fn create_metric_query(
        &self,
        index: u32,
        ph_metric_query: *mut zet_metric_query_handle_t,
    ) -> ze_result_t {
        unsafe {
            if ph_metric_query.is_null() {
                log_e!("MetricQuery handle is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            let group = &*self.metric_group;
            if !group.is_activated() {
                log_e!(
                    "MetricGroup ({:p}) is not activated! Please activate metric group first",
                    self.metric_group
                );
                return ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE;
            }
            let mut queries = self.metric_queries.lock().unwrap();
            if index as usize >= queries.len() {
                log_e!(
                    "Index ({}) passed in is incorrect. Pool size ({})",
                    index,
                    queries.len()
                );
                return ZE_RESULT_ERROR_INVALID_ARGUMENT;
            }
            if queries[index as usize].is_some() {
                log_e!("Index ({}) is occupied by MetricQuery", index);
                return ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE;
            }

            let base = self.p_query_pool_buffer.get_base_pointer() as usize;
            let address_table_ptr =
                (base + get_metric_query_addr_table_offset(index as usize, group)) as *mut u64;
            let data_ptr = (base + get_metric_query_data_offset(index as usize, group)) as *mut u64;
            *address_table_ptr.add(group.get_group_index() as usize) = self
                .p_query_pool_buffer
                .get_vpu_addr_of(data_ptr as *const c_void);

            let query = Box::new(MetricQuery {
                metric_group: self.metric_group,
                addr_table_ptr: address_table_ptr,
                data_ptr,
                metric_pool_bo: self.p_query_pool_buffer.clone(),
                destroy: (
                    self as *const MetricQueryPool as *mut MetricQueryPool,
                    index,
                ),
            });
            log_m!(
                LOGM_METRIC,
                "MetricQuery -> group mask: {:#x}, cpu address table: {:p}, group index: {}, cpu data address: {:p}, vpu data address: {:#x}",
                query.metric_group_mask(),
                query.addr_table_ptr,
                group.get_group_index(),
                query.data_ptr,
                *query.addr_table_ptr.add(group.get_group_index() as usize)
            );

            *ph_metric_query = query.as_ref() as *const MetricQuery as *mut c_void;
            queries[index as usize] = Some(query);
            log_m!(LOGM_METRIC, "MetricQuery created - {:p}", *ph_metric_query);
        }
        ZE_RESULT_SUCCESS
    }

    /// metric_query.cpp:161-179 destroy.
    pub fn destroy(&self) -> ze_result_t {
        {
            let queries = self.metric_queries.lock().unwrap();
            for (i, q) in queries.iter().enumerate() {
                if let Some(q) = q {
                    log_e!(
                        "MetricQuery object ({:p}) at index ({}) has not been destroyed",
                        q.as_ref() as *const MetricQuery as *const c_void,
                        i
                    );
                    return ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE;
                }
            }
        }
        unsafe { (*self.p_context).remove_object(self as *const MetricQueryPool as *mut c_void) };
        log_m!(
            LOGM_METRIC,
            "MetricQueryPool destroyed - {:p}",
            self as *const MetricQueryPool as *const c_void
        );
        ZE_RESULT_SUCCESS
    }
}

/// metric_query.hpp:21-31 MetricQuery.
pub struct MetricQuery {
    metric_group: *mut MetricGroup,
    addr_table_ptr: *mut u64,
    data_ptr: *mut u64,
    metric_pool_bo: Arc<crate::vpu::buffer_object::VpuBufferObject>,
    /// destroyCb state (metric_query.cpp:98-99): the owning pool + slot.
    destroy: (*mut MetricQueryPool, u32),
}

impl MetricQuery {
    pub fn metric_group_mask(&self) -> u32 {
        unsafe { (*self.metric_group).get_metric_group_mask() }
    }
    pub fn is_group_activated(&self) -> bool {
        unsafe { (*self.metric_group).is_activated() }
    }

    /// metric_query.hpp:41-43 accessors (used by the cmdlist appends).
    pub fn get_metric_addr_ptr(&self) -> *mut u64 {
        self.addr_table_ptr
    }
    pub fn get_bo(&self) -> Arc<crate::vpu::buffer_object::VpuBufferObject> {
        self.metric_pool_bo.clone()
    }

    /// metric_query.cpp:105-120 destroy (destroyCb → queries[index].reset()).
    pub fn destroy_handle(h_metric_query: zet_metric_query_handle_t) -> ze_result_t {
        unsafe {
            let q = &*(h_metric_query as *mut MetricQuery);
            let (pool, index) = q.destroy;
            let mut queries = (*pool).metric_queries.lock().unwrap();
            let boxed = queries[index as usize].take();
            drop(queries);
            drop(boxed);
            log_m!(LOGM_METRIC, "MetricQuery destroyed - {:p}", h_metric_query);
        }
        ZE_RESULT_SUCCESS
    }

    /// metric_query.cpp:122-149 getData.
    pub fn get_data(&self, p_raw_data_size: *mut usize, p_raw_data: *mut u8) -> ze_result_t {
        unsafe {
            if p_raw_data_size.is_null() {
                log_e!("Invalid pRawDataSize pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            let data_size = (*self.metric_group).get_allocation_size();
            if *p_raw_data_size == 0 {
                *p_raw_data_size = data_size;
                return ZE_RESULT_SUCCESS;
            } else if *p_raw_data_size > data_size {
                *p_raw_data_size = data_size;
            }
            if !p_raw_data.is_null() {
                if data_size > *p_raw_data_size {
                    log_e!("Failed to copy data. dataSize exceeds *pRawDataSize");
                    return ZE_RESULT_ERROR_UNKNOWN;
                }
                std::ptr::copy_nonoverlapping(
                    self.data_ptr as *const u8,
                    p_raw_data,
                    *p_raw_data_size,
                );
            } else {
                crate::log_w!("Input raw data pointer is NULL");
            }
            ZE_RESULT_SUCCESS
        }
    }

    /// metric_query.cpp:151-160 reset.
    pub fn reset(&self) -> ze_result_t {
        let data_size = unsafe { (*self.metric_group).get_allocation_size() };
        unsafe {
            std::ptr::write_bytes(self.data_ptr as *mut u8, 0, data_size);
        }
        log_m!(LOGM_METRIC, "MetricQuery has been reset successfully");
        ZE_RESULT_SUCCESS
    }
}

// ---------------------------------------------------------------------------
// metric_streamer.cpp — MetricStreamer.
// ---------------------------------------------------------------------------

/// metric_streamer.hpp:25-47 MetricStreamer : IContextObject.
pub struct MetricStreamer {
    p_context: *mut Context,
    metric_group: *mut MetricGroup,
    ctx: Arc<crate::vpu::device_context::VpuDeviceContext>,
    sample_size: u32,
    actual_buffer_size: usize,
}

impl MetricStreamer {
    /// metric_streamer.cpp:17-55.
    pub fn new_boxed(
        p_context: *mut Context,
        metric_group: *mut MetricGroup,
        desc: *mut zet_metric_streamer_desc_t,
        notify_handle: ze_event_handle_t,
    ) -> Result<Box<MetricStreamer>, ze_result_t> {
        let ctx = unsafe { (*p_context).get_device_context().clone() };
        unsafe {
            let group = &*metric_group;
            let mut start_data: crate::uapi::DrmIvpuMetricStreamerStart = std::mem::zeroed();
            start_data.metric_group_mask = 0x1 << group.get_group_index() as u64;
            // Sampling rate expressed in nanoseconds.
            start_data.sampling_period_ns = (*desc).samplingPeriod as u64;

            const MIN_STREAMER_NOTIFY_FREQUENCY: u32 = 1024;
            start_data.read_period_samples = (*desc)
                .notifyEveryNReports
                .max(MIN_STREAMER_NOTIFY_FREQUENCY);

            if ctx.get_driver_api().metric_streamer_start(&mut start_data) < 0 {
                log_e!("Failed to start metric streamer");
                return Err(
                    if std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOMEM) {
                        ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY
                    } else {
                        ZE_RESULT_ERROR_UNKNOWN
                    },
                );
            }

            let sample_size = start_data.sample_size;

            if !notify_handle.is_null() && (*desc).notifyEveryNReports != 0 {
                let notify_event = from_handle::<Event>(notify_handle).expect("bad event handle");
                match notify_event.set_metric_track_data(
                    0x1u64 << group.get_group_index(),
                    sample_size as usize * (*desc).notifyEveryNReports as usize,
                ) {
                    Ok(()) => {}
                    Err(e) => {
                        // metric_streamer.cpp:48-53 — stop the streamer and
                        // rethrow.
                        let mut stop_data: crate::uapi::DrmIvpuMetricStreamerStop =
                            std::mem::zeroed();
                        stop_data.metric_group_mask = start_data.metric_group_mask;
                        let _ = ctx.get_driver_api().metric_streamer_stop(&mut stop_data);
                        return Err(e);
                    }
                }
            }

            Ok(Box::new(MetricStreamer {
                p_context,
                metric_group,
                ctx,
                sample_size,
                actual_buffer_size: 0,
            }))
        }
    }

    /// metric_streamer.cpp:70-76 close.
    pub fn close(&self) -> ze_result_t {
        unsafe { (*self.p_context).remove_object(self as *const MetricStreamer as *mut c_void) };
        log_m!(
            LOGM_METRIC,
            "MetricStreamer destroyed - {:p}",
            self as *const MetricStreamer as *const c_void
        );
        ZE_RESULT_SUCCESS
    }

    /// metric_streamer.cpp:78-94 getData (static — also used by
    /// Event::trackMetricData).
    pub fn get_data(
        drv_api: &crate::vpu::driver_api::VpuDriverApi,
        group_mask: u64,
        raw_data_size: &mut usize,
        p_raw_data: *mut u8,
    ) -> ze_result_t {
        let mut data: crate::uapi::DrmIvpuMetricStreamerGetData = unsafe { std::mem::zeroed() };
        data.metric_group_mask = group_mask;
        data.buffer_ptr = p_raw_data as u64;
        data.buffer_size = *raw_data_size as u64;

        if drv_api.metric_streamer_get_data(&mut data) < 0 {
            log_e!("Failed to get metric streamer data");
            return ZE_RESULT_ERROR_UNKNOWN;
        }
        *raw_data_size = data.data_size as usize;
        ZE_RESULT_SUCCESS
    }

    /// metric_streamer.cpp:96-131 readData.
    pub fn read_data(
        &mut self,
        max_report_count: u32,
        p_raw_data_size: *mut usize,
        p_raw_data: *mut u8,
    ) -> ze_result_t {
        unsafe {
            if p_raw_data_size.is_null() {
                log_e!("Invalid pRawDataSize pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }

            let drv_api = self.ctx.get_driver_api().clone();
            if *p_raw_data_size == 0 {
                let mut data_size = 0usize;
                if MetricStreamer::get_data(
                    &drv_api,
                    0x1u64 << (*self.metric_group).get_group_index(),
                    &mut data_size,
                    std::ptr::null_mut(),
                ) != ZE_RESULT_SUCCESS
                {
                    return ZE_RESULT_ERROR_UNKNOWN;
                }
                self.actual_buffer_size = data_size;
                *p_raw_data_size = self.actual_buffer_size;
                return ZE_RESULT_SUCCESS;
            }

            if *p_raw_data_size > self.actual_buffer_size {
                crate::log_w!(
                    "Size requested ({}) is larger than actual data buffer size: {}",
                    *p_raw_data_size,
                    self.actual_buffer_size
                );
                *p_raw_data_size = self.actual_buffer_size;
            }

            *p_raw_data_size =
                (*p_raw_data_size).min(max_report_count as usize * self.sample_size as usize);
            if !p_raw_data.is_null() {
                return MetricStreamer::get_data(
                    &drv_api,
                    0x1u64 << (*self.metric_group).get_group_index(),
                    &mut *p_raw_data_size,
                    p_raw_data,
                );
            } else {
                crate::log_w!("Input raw data pointer is NULL");
            }
            ZE_RESULT_SUCCESS
        }
    }
}

impl Drop for MetricStreamer {
    /// metric_streamer.cpp:57-68 ~MetricStreamer.
    fn drop(&mut self) {
        let mut stop_data: crate::uapi::DrmIvpuMetricStreamerStop = unsafe { std::mem::zeroed() };
        stop_data.metric_group_mask =
            0x1 << unsafe { (*self.metric_group).get_group_index() } as u64;
        if self
            .ctx
            .get_driver_api()
            .metric_streamer_stop(&mut stop_data)
            < 0
        {
            crate::log_w!("Failed to stop metric streamer");
        }
    }
}

// ---------------------------------------------------------------------------
// api/zet_metric.cpp — the zet entry points.
// ---------------------------------------------------------------------------

/// api/zet_metric.cpp:36-47 zetDeviceEnableMetricsExp.
#[no_mangle]
pub unsafe extern "C" fn zetDeviceEnableMetricsExp(h_device: ze_device_handle_t) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_device)
            .expect("bad device handle")
            .enable_metrics()
    }
}

/// api/zet_metric.cpp:49-60 zetDeviceDisableMetricsExp.
#[no_mangle]
pub unsafe extern "C" fn zetDeviceDisableMetricsExp(h_device: ze_device_handle_t) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_device)
            .expect("bad device handle")
            .disable_metrics()
    }
}

/// api/zet_metric.cpp:62-82 zetMetricGroupGet.
#[no_mangle]
pub unsafe extern "C" fn zetMetricGroupGet(
    h_device: ze_device_handle_t,
    p_count: *mut u32,
    ph_metric_groups: *mut zet_metric_group_handle_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_device)
            .expect("bad device handle")
            .metric_group_get(p_count, ph_metric_groups)
    }
}

/// api/zet_metric.cpp:84-103 zetMetricGroupGetProperties.
#[no_mangle]
pub unsafe extern "C" fn zetMetricGroupGetProperties(
    h_metric_group: zet_metric_group_handle_t,
    p_properties: *mut zet_metric_group_properties_t,
) -> ze_result_t {
    unsafe {
        if h_metric_group.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_group as *const MetricGroup as *mut MetricGroup)).get_properties(p_properties)
    }
}

/// api/zet_metric.cpp:105-124 zetMetricGet.
#[no_mangle]
pub unsafe extern "C" fn zetMetricGet(
    h_metric_group: zet_metric_group_handle_t,
    p_count: *mut u32,
    ph_metrics: *mut zet_metric_handle_t,
) -> ze_result_t {
    unsafe {
        if h_metric_group.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_group as *const MetricGroup as *mut MetricGroup))
            .get_metric(p_count, ph_metrics)
    }
}

/// api/zet_metric.cpp:126-145 zetMetricGetProperties.
#[no_mangle]
pub unsafe extern "C" fn zetMetricGetProperties(
    h_metric: zet_metric_handle_t,
    p_properties: *mut zet_metric_properties_t,
) -> ze_result_t {
    unsafe {
        if h_metric.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric as *mut Metric)).get_properties(p_properties)
    }
}

/// api/zet_metric.cpp:147-189 zetMetricGroupCalculateMetricValues.
#[no_mangle]
pub unsafe extern "C" fn zetMetricGroupCalculateMetricValues(
    h_metric_group: zet_metric_group_handle_t,
    type_: u32,
    raw_data_size: usize,
    p_raw_data: *const u8,
    p_metric_value_count: *mut u32,
    p_metric_values: *mut zet_typed_value_t,
) -> ze_result_t {
    unsafe {
        if h_metric_group.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_group as *const MetricGroup as *mut MetricGroup)).calculate_metric_values(
            type_,
            raw_data_size,
            p_raw_data,
            p_metric_value_count,
            p_metric_values,
        )
    }
}

/// api/zet_metric.cpp:191-211 zetContextActivateMetricGroups.
#[no_mangle]
pub unsafe extern "C" fn zetContextActivateMetricGroups(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    count: u32,
    ph_metric_groups: *mut zet_metric_group_handle_t,
) -> ze_result_t {
    unsafe {
        if h_context.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Context>(h_context)
            .expect("bad context handle")
            .activate_metric_groups(h_device, count, ph_metric_groups)
    }
}

/// api/zet_metric.cpp:213-256 zetMetricStreamerOpen.
#[no_mangle]
pub unsafe extern "C" fn zetMetricStreamerOpen(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    h_metric_group: zet_metric_group_handle_t,
    p_desc: *mut zet_metric_streamer_desc_t,
    h_notification_event: ze_event_handle_t,
    ph_metric_streamer: *mut zet_metric_streamer_handle_t,
) -> ze_result_t {
    unsafe {
        if h_context.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Context>(h_context)
            .expect("bad context handle")
            .metric_streamer_open(
                h_device,
                h_metric_group,
                p_desc,
                h_notification_event,
                ph_metric_streamer,
            )
    }
}

/// api/zet_metric.cpp:258-268 zetCommandListAppendMetricStreamerMarker.
#[no_mangle]
pub unsafe extern "C" fn zetCommandListAppendMetricStreamerMarker(
    _h_command_list: ze_command_list_handle_t,
    _h_metric_streamer: zet_metric_streamer_handle_t,
    _value: u32,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/zet_metric.cpp:270-286 zetMetricStreamerClose.
#[no_mangle]
pub unsafe extern "C" fn zetMetricStreamerClose(
    h_metric_streamer: zet_metric_streamer_handle_t,
) -> ze_result_t {
    unsafe {
        if h_metric_streamer.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_streamer as *mut MetricStreamer)).close()
    }
}

/// api/zet_metric.cpp:288-317 zetMetricStreamerReadData.
#[no_mangle]
pub unsafe extern "C" fn zetMetricStreamerReadData(
    h_metric_streamer: zet_metric_streamer_handle_t,
    max_report_count: u32,
    p_raw_data_size: *mut usize,
    p_raw_data: *mut u8,
) -> ze_result_t {
    unsafe {
        if h_metric_streamer.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_streamer as *mut MetricStreamer)).read_data(
            max_report_count,
            p_raw_data_size,
            p_raw_data,
        )
    }
}

/// api/zet_metric.cpp:319-351 zetMetricQueryPoolCreate.
#[no_mangle]
pub unsafe extern "C" fn zetMetricQueryPoolCreate(
    h_context: ze_context_handle_t,
    h_device: ze_device_handle_t,
    h_metric_group: zet_metric_group_handle_t,
    desc: *const zet_metric_query_pool_desc_t,
    ph_metric_query_pool: *mut zet_metric_query_pool_handle_t,
) -> ze_result_t {
    unsafe {
        if h_context.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Context>(h_context)
            .expect("bad context handle")
            .create_metric_query_pool(h_device, h_metric_group, desc, ph_metric_query_pool)
    }
}

/// api/zet_metric.cpp:353-368 zetMetricQueryPoolDestroy.
#[no_mangle]
pub unsafe extern "C" fn zetMetricQueryPoolDestroy(
    h_metric_query_pool: zet_metric_query_pool_handle_t,
) -> ze_result_t {
    unsafe {
        if h_metric_query_pool.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_query_pool as *mut MetricQueryPool)).destroy()
    }
}

/// api/zet_metric.cpp:370-390 zetMetricQueryCreate.
#[no_mangle]
pub unsafe extern "C" fn zetMetricQueryCreate(
    h_metric_query_pool: zet_metric_query_pool_handle_t,
    index: u32,
    ph_metric_query: *mut zet_metric_query_handle_t,
) -> ze_result_t {
    unsafe {
        if h_metric_query_pool.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_query_pool as *mut MetricQueryPool)).create_metric_query(index, ph_metric_query)
    }
}

/// api/zet_metric.cpp:392-407 zetMetricQueryDestroy.
#[no_mangle]
pub unsafe extern "C" fn zetMetricQueryDestroy(
    h_metric_query: zet_metric_query_handle_t,
) -> ze_result_t {
    unsafe {
        if h_metric_query.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        MetricQuery::destroy_handle(h_metric_query)
    }
}

/// api/zet_metric.cpp:409-424 zetMetricQueryReset.
#[no_mangle]
pub unsafe extern "C" fn zetMetricQueryReset(
    h_metric_query: zet_metric_query_handle_t,
) -> ze_result_t {
    unsafe {
        if h_metric_query.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_query as *mut MetricQuery)).reset()
    }
}

/// api/zet_metric.cpp:426-445 zetCommandListAppendMetricQueryBegin.
#[no_mangle]
pub unsafe extern "C" fn zetCommandListAppendMetricQueryBegin(
    h_command_list: ze_command_list_handle_t,
    h_metric_query: zet_metric_query_handle_t,
) -> ze_result_t {
    unsafe {
        if h_command_list.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<crate::l0::cmdlist::CommandList>(h_command_list)
            .expect("bad command list handle")
            .append_metric_query_begin(h_metric_query)
    }
}

/// api/zet_metric.cpp:447-491 zetCommandListAppendMetricQueryEnd.
#[no_mangle]
pub unsafe extern "C" fn zetCommandListAppendMetricQueryEnd(
    h_command_list: ze_command_list_handle_t,
    h_metric_query: zet_metric_query_handle_t,
    h_signal_event: ze_event_handle_t,
    num_wait_events: u32,
    ph_wait_events: *mut ze_event_handle_t,
) -> ze_result_t {
    unsafe {
        if h_command_list.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<crate::l0::cmdlist::CommandList>(h_command_list)
            .expect("bad command list handle")
            .append_metric_query_end(
                h_metric_query,
                h_signal_event,
                num_wait_events,
                ph_wait_events,
            )
    }
}

/// api/zet_metric.cpp:493-500 zetCommandListAppendMetricMemoryBarrier.
#[no_mangle]
pub unsafe extern "C" fn zetCommandListAppendMetricMemoryBarrier(
    _h_command_list: ze_command_list_handle_t,
) -> ze_result_t {
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE
}

/// api/zet_metric.cpp:502-521 zetMetricQueryGetData.
#[no_mangle]
pub unsafe extern "C" fn zetMetricQueryGetData(
    h_metric_query: zet_metric_query_handle_t,
    p_raw_data_size: *mut usize,
    p_raw_data: *mut u8,
) -> ze_result_t {
    unsafe {
        if h_metric_query.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        (*(h_metric_query as *mut MetricQuery)).get_data(p_raw_data_size, p_raw_data)
    }
}

// ---------------------------------------------------------------------------
// device.cpp:576-660 — the Device metric members (loadMetricGroupsInfo /
// enableMetrics / disableMetrics / metricGroupGet).
// ---------------------------------------------------------------------------

impl Device {
    /// device.cpp:580-581 isMetricsLoaded.
    pub fn is_metrics_loaded(&self) -> bool {
        self.metrics_state()
            .map(|s| s.loaded.load(Ordering::SeqCst))
            .unwrap_or(false)
    }

    /// device.cpp:584-588 isMetricGroupAvailable.
    pub fn is_metric_group_available(&self, metric_group: *mut MetricGroup) -> bool {
        let groups = match self
            .metrics_state()
            .and_then(|s| s.groups.lock().unwrap().clone())
        {
            Some(g) => g,
            None => return false,
        };
        for group in groups {
            if Arc::as_ptr(&group) as *mut MetricGroup
                == metric_group as *const MetricGroup as *mut MetricGroup
            {
                log_m!(LOGM_DEVICE, "MetricGroup is available on device");
                return true;
            }
        }
        false
    }

    /// device.cpp:590-672 loadMetricGroupsInfo (the C++ runs it in the
    /// Device ctor when ZET_ENABLE_METRICS is set).
    pub fn load_metric_groups_info(&self) {
        let metric_groups_info = self.get_vpu_device().unwrap().get_metric_groups_info();
        let number_of_metric_groups = metric_groups_info.len();
        let mut groups: Vec<Arc<MetricGroup>> = Vec::with_capacity(number_of_metric_groups);

        for metric_group_info in metric_groups_info.iter() {
            let mut group_properties: zet_metric_group_properties_t = unsafe { std::mem::zeroed() };
            group_properties.stype = ZET_STRUCTURE_TYPE_METRIC_GROUP_PROPERTIES;
            copy_str(
                &mut group_properties.name,
                &metric_group_info.metric_group_name,
            );
            copy_str(
                &mut group_properties.description,
                &metric_group_info.metric_group_description,
            );

            if crate::vpu::hw_info::is_jsm_cmd_api_greater_than(
                self.get_vpu_device().unwrap().get_hw_info(),
                3,
                35,
            ) {
                group_properties.samplingType = metric_group_info.sampling_type;
            } else {
                group_properties.samplingType = ZET_METRIC_GROUP_SAMPLING_TYPE_FLAG_EVENT_BASED
                    | ZET_METRIC_GROUP_SAMPLING_TYPE_FLAG_TIME_BASED;
            }

            group_properties.domain = metric_group_info.domain;
            group_properties.metricCount = metric_group_info.metric_count;

            let mut metrics: Vec<Arc<Metric>> =
                Vec::with_capacity(metric_group_info.metric_count as usize);
            let mut allocation_size = 0usize;

            for counter in &metric_group_info.counter_info {
                let mut properties: zet_metric_properties_t = unsafe { std::mem::zeroed() };
                properties.stype = ZET_STRUCTURE_TYPE_METRIC_PROPERTIES;
                copy_str(&mut properties.name, &counter.metric_name);
                copy_str(&mut properties.description, &counter.metric_description);
                copy_str(&mut properties.component, &counter.component);
                properties.metricType = Metric::get_metric_type(counter.metric_type);
                properties.resultType = Metric::get_value_type(counter.value_type);
                copy_str(&mut properties.resultUnits, &counter.units);

                allocation_size += Metric::get_metric_value_size(counter.value_type);
                metrics.push(Metric::new(properties));
            }

            groups.push(Arc::new(MetricGroup::new(
                group_properties,
                allocation_size,
                metrics,
                metric_group_info.group_index,
                number_of_metric_groups,
            )));
        }

        if let Some(state) = self.metrics_state() {
            *state.groups.lock().unwrap() = Some(groups);
            state.loaded.store(true, Ordering::SeqCst);
        }
    }

    /// device.cpp:674-692 enableMetrics.
    pub fn enable_metrics(&self) -> ze_result_t {
        match self.get_vpu_device() {
            Some(v) if v.get_cap_metric_streamer() => {}
            _ => {
                crate::log_w!("Metrics are not supported");
                return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
            }
        }
        if self.is_metrics_loaded() {
            // Metrics already initialized, according spec NOP return
            return ZE_RESULT_SUCCESS;
        }

        if self
            .get_vpu_device()
            .unwrap()
            .get_metric_groups_info()
            .is_empty()
        {
            log_e!("Failed to initialize metric groups");
            return ZE_RESULT_ERROR_UNINITIALIZED;
        }
        self.load_metric_groups_info();

        if self.is_metrics_loaded() {
            ZE_RESULT_SUCCESS
        } else {
            ZE_RESULT_ERROR_UNINITIALIZED
        }
    }

    /// device.cpp:694-717 disableMetrics.
    pub fn disable_metrics(&self) -> ze_result_t {
        match self.get_vpu_device() {
            Some(v) if v.get_cap_metric_streamer() => {}
            _ => {
                crate::log_w!("Metrics are not supported");
                return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
            }
        }
        // driver.cpp:44 ZET_ENABLE_METRICS (read directly — the Driver
        // mutex may be held by an init-path caller).
        let metrics_env = match std::env::var("ZET_ENABLE_METRICS") {
            Ok(v) => !(v.is_empty() || v.starts_with('0')),
            Err(_) => false,
        };
        if metrics_env {
            crate::log_w!("Metrics environment variable is enabled, metrics cannot be disabled");
            return ZE_RESULT_ERROR_NOT_AVAILABLE;
        }
        if !self.is_metrics_loaded() {
            return ZE_RESULT_SUCCESS;
        }
        if let Some(state) = self.metrics_state() {
            let groups = state.groups.lock().unwrap();
            if let Some(groups) = groups.as_ref() {
                for group in groups {
                    if group.is_activated() {
                        return ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE;
                    }
                }
            }
        }
        if let Some(state) = self.metrics_state() {
            *state.groups.lock().unwrap() = None;
            state.loaded.store(false, Ordering::SeqCst);
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:719-752 metricGroupGet.
    pub fn metric_group_get(
        &self,
        p_count: *mut u32,
        ph_metric_groups: *mut zet_metric_group_handle_t,
    ) -> ze_result_t {
        match self.get_vpu_device() {
            Some(v) if v.get_cap_metric_streamer() => {}
            _ => {
                log_e!("Metrics are not supported");
                return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
            }
        }
        if !self.is_metrics_loaded() {
            log_e!(
                "Metrics data not loaded for device ({:p})",
                self as *const Device as *const c_void
            );
            return ZE_RESULT_ERROR_UNINITIALIZED;
        }
        unsafe {
            if p_count.is_null() {
                log_e!("pCount is NULL");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            let groups = self
                .metrics_state()
                .and_then(|s| s.groups.lock().unwrap().clone())
                .unwrap_or_default();
            if *p_count == 0 {
                *p_count = groups.len() as u32;
                return ZE_RESULT_SUCCESS;
            } else if *p_count as usize > groups.len() {
                *p_count = groups.len() as u32;
            }
            if !ph_metric_groups.is_null() {
                for i in 0..*p_count as usize {
                    *ph_metric_groups.add(i) = Arc::as_ptr(&groups[i]) as *mut c_void;
                }
            } else {
                log_m!(LOGM_DEVICE, "Input metric group handle pointer is NULL");
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// device.cpp:754-762 activateMetricGroups.
    pub fn activate_metric_groups(
        &self,
        vpu_fd: std::os::raw::c_int,
        count: u32,
        ph_metric_groups: *mut zet_metric_group_handle_t,
    ) -> ze_result_t {
        let metric_context = match self.metric_context() {
            Some(c) => c,
            None => {
                log_e!("MetricContext not initialized");
                return ZE_RESULT_ERROR_UNINITIALIZED;
            }
        };
        metric_context.activate_metric_groups(vpu_fd, count, ph_metric_groups)
    }
}

fn copy_str<const N: usize>(dst: &mut [std::ffi::c_char; N], src: &str) {
    let bytes = src.as_bytes();
    let n = bytes.len().min(N - 1);
    for (d, s) in dst.iter_mut().zip(bytes[..n].iter()) {
        *d = *s as std::ffi::c_char;
    }
    dst[n] = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zet_layout_pins() {
        // zet_api.h struct layouts.
        assert_eq!(std::mem::size_of::<zet_typed_value_t>(), 16);
        assert_eq!(std::mem::offset_of!(zet_typed_value_t, value), 8);
        assert_eq!(std::mem::size_of::<zet_value_t>(), 8);
        assert_eq!(std::mem::size_of::<zet_metric_group_properties_t>(), 544);
        assert_eq!(std::mem::size_of::<zet_metric_properties_t>(), 1056);
        assert_eq!(std::mem::size_of::<zet_metric_streamer_desc_t>(), 24);
        assert_eq!(std::mem::size_of::<zet_metric_query_pool_desc_t>(), 24);
        // Enum pins.
        assert_eq!(ZET_METRIC_TYPE_RAW, 7);
        assert_eq!(ZET_VALUE_TYPE_BOOL8, 4);
        assert_eq!(ZET_METRIC_QUERY_POOL_TYPE_EXECUTION, 1);
        assert_eq!(MIN_SAMPLING_RATE_NS, 1_000_000);
    }

    #[test]
    fn metric_type_mapping() {
        // metric.cpp:23-44 / :46-61 — identity for the valid values.
        assert_eq!(Metric::get_metric_type(0), ZET_METRIC_TYPE_DURATION);
        assert_eq!(Metric::get_metric_type(7), ZET_METRIC_TYPE_RAW);
        assert_eq!(Metric::get_metric_type(99), 0x7fff_ffff);
        assert_eq!(Metric::get_value_type(0), ZET_VALUE_TYPE_UINT32);
        assert_eq!(Metric::get_value_type(4), ZET_VALUE_TYPE_BOOL8);
        assert_eq!(Metric::get_value_type(9), 0x7fff_ffff);
        // metric.cpp:63-78 sizes.
        assert_eq!(Metric::get_metric_value_size(0), 4);
        assert_eq!(Metric::get_metric_value_size(1), 8);
        assert_eq!(Metric::get_metric_value_size(2), 4);
        assert_eq!(Metric::get_metric_value_size(3), 8);
        assert_eq!(Metric::get_metric_value_size(4), 1);
        assert_eq!(Metric::get_metric_value_size(5), 0);
    }

    #[test]
    fn copy_str_truncates_with_nul() {
        let mut name = [0 as std::ffi::c_char; 8];
        copy_str(&mut name, "abcdefgh");
        assert_eq!(
            &name[..7],
            b"abcdefg"
                .iter()
                .map(|&b| b as std::ffi::c_char)
                .collect::<Vec<_>>()
        );
        assert_eq!(name[7], 0);
        copy_str(&mut name, "x");
        assert_eq!(name[0], b'x' as std::ffi::c_char);
        assert_eq!(name[1], 0);
    }
}
