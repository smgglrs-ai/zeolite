//! level_zero_driver/api/zes_misc.cpp + zes_driver.cpp + zes_device.cpp +
//! zes_engine.cpp — the sysman (zes) surface the C++ implements (1:1):
//! zesInit/zesDriverGet/zesDeviceGet{,Properties}/zesDeviceEnumEngineGroups/
//! zesEngineGet{Properties,Activity}, plus the all-null zes misc tables.
//! The memory surface is a zeolite extension beyond the C++ (which nulls
//! it in full): zesDeviceEnumMemoryModules/zesMemoryGetProperties/
//! zesMemoryGetState/zesDeviceProcessesGetState are implemented over the
//! KMD's live counters — sysfs `npu_memory_utilization` (device-wide,
//! ivpu_sysfs.c), DRM fdinfo `drm-total/shared-memory` (per-process,
//! ivpu_drv.c) and /proc/meminfo (the UMA host pool). Everything else in
//! zes_ddi.h stays a null table, as in the C++.

use std::ffi::c_void;

use crate::l0::device::Device;
use crate::l0::driver::DriverHandle;
use crate::l0::driver::{driver_handle_get, init};
use crate::l0::handles::*;
use crate::l0::types::*;

// ---------------------------------------------------------------------------
// zes_api.h — the sysman C ABI subset the driver touches.
// ---------------------------------------------------------------------------

/// zes_api.h:861 ZES_STRING_PROPERTY_SIZE.
pub const ZES_STRING_PROPERTY_SIZE: usize = 64;

/// zes_api.h:108 zes_structure_type_t (the members we write).
pub const ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x1;
pub const ZES_STRUCTURE_TYPE_ENGINE_PROPERTIES: u32 = 0x5;
/// zes_api.h:118 zes_structure_type_t ZES_STRUCTURE_TYPE_MEM_PROPERTIES.
pub const ZES_STRUCTURE_TYPE_MEM_PROPERTIES: u32 = 0xb;
/// zes_api.h:129 ZES_STRUCTURE_TYPE_PROCESS_STATE.
pub const ZES_STRUCTURE_TYPE_PROCESS_STATE: u32 = 0x16;
/// zes_api.h:137 ZES_STRUCTURE_TYPE_MEM_STATE.
pub const ZES_STRUCTURE_TYPE_MEM_STATE: u32 = 0x1e;

/// zes_api.h:5206-5235 zes_mem_type_t — LPDDR5X (Lunar Lake host memory;
/// the NPU's "device memory" is host DDR).
pub const ZES_MEM_TYPE_LPDDR5X: u32 = 20;

/// zes_api.h zes_mem_loc_t — SYSTEM: the module is host system memory, the
/// UMA fact (a discrete part would report ZES_MEM_LOC_DEVICE).
pub const ZES_MEM_LOC_SYSTEM: u32 = 0;
/// zes_api.h zes_mem_loc_t ZES_MEM_LOC_DEVICE.
pub const ZES_MEM_LOC_DEVICE: u32 = 1;

/// zes_api.h zes_mem_health_t — no memory-health signal exists at this
/// layer (the KMD exposes none).
pub const ZES_MEM_HEALTH_UNKNOWN: u32 = 0;

/// zes_api.h:875-881 zes_engine_type_flags_t ZES_ENGINE_TYPE_FLAG_COMPUTE
/// (ZE_BIT(1)) — the engine class every NPU-memory holder uses (the device
/// exposes one COMPUTE_ALL group).
pub const ZES_ENGINE_TYPE_FLAG_COMPUTE: u32 = 0x2;

/// zes_api.h:2701-2720 zes_engine_group_t.
pub type zes_engine_group_t = u32;
pub const ZES_ENGINE_GROUP_COMPUTE_ALL: zes_engine_group_t = 1;

/// zes_api.h zes_engine_properties_t.
#[repr(C)]
pub struct zes_engine_properties_t {
    pub stype: u32,
    pub pNext: *mut c_void,
    pub type_: zes_engine_group_t,
    pub onSubdevice: bool,
    pub subdeviceId: u32,
}

/// zes_api.h zes_engine_stats_t.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct zes_engine_stats_t {
    pub activeTime: u64,
    pub timestamp: u64,
}

/// zes_api.h:5270-5289 zes_mem_properties_t — one memory module. This
/// device reports a single module: the host DDR pool it allocates from.
#[repr(C)]
pub struct zes_mem_properties_t {
    pub stype: u32,
    pub pNext: *mut c_void,
    pub type_: u32,
    pub onSubdevice: bool,
    pub subdeviceId: u32,
    pub location: u32,
    pub physicalSize: u64,
    pub busWidth: i32,
    pub numChannels: i32,
}

/// zes_api.h:5295-5312 zes_mem_state_t. free/size are derived per the UMA
/// pool: size = the host pool total, free = size - the device's resident
/// BO bytes, so used = size - free is the sysfs `npu_memory_utilization`
/// reading (all processes + the driver-internal baseline).
#[repr(C)]
pub struct zes_mem_state_t {
    pub stype: u32,
    pub pNext: *const c_void,
    pub health: u32,
    pub free: u64,
    pub size: u64,
}

/// zes_api.h:5325-5342 zes_mem_bandwidth_t (declared for the DDI table;
/// this device carries no memory-bandwidth counter, so the entry point
/// stays null).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct zes_mem_bandwidth_t {
    pub readCounter: u64,
    pub writeCounter: u64,
    pub maxBandwidth: u64,
    pub timestamp: u64,
}

/// zes_api.h:1184-1196 zes_process_state_t — one process holding the
/// device open. memSize is the declared GEM size (fdinfo
/// `drm-total-memory`, "may not necessarily be resident"), sharedSize the
/// dma-buf share (`drm-shared-memory`), each summed over the process's
/// accel fds.
#[repr(C)]
pub struct zes_process_state_t {
    pub stype: u32,
    pub pNext: *const c_void,
    pub processId: u32,
    pub memSize: u64,
    pub sharedSize: u64,
    pub engines: u32,
}

/// zes_api.h zes_device_properties_t.
#[repr(C)]
pub struct zes_device_properties_t {
    pub stype: u32,
    pub pNext: *mut c_void,
    pub core: ze_device_properties_t,
    pub numSubdevices: u32,
    pub serialNumber: [std::ffi::c_char; ZES_STRING_PROPERTY_SIZE],
    pub boardNumber: [std::ffi::c_char; ZES_STRING_PROPERTY_SIZE],
    pub brandName: [std::ffi::c_char; ZES_STRING_PROPERTY_SIZE],
    pub modelName: [std::ffi::c_char; ZES_STRING_PROPERTY_SIZE],
    pub vendorName: [std::ffi::c_char; ZES_STRING_PROPERTY_SIZE],
    pub driverVersion: [std::ffi::c_char; ZES_STRING_PROPERTY_SIZE],
}

pub type zes_driver_handle_t = *mut c_void;
pub type zes_device_handle_t = *mut c_void;
pub type zes_engine_handle_t = *mut c_void;
pub type zes_mem_handle_t = *mut c_void;

// ---------------------------------------------------------------------------
// api/zes_driver.cpp — zesInit / zesDriverGet + the global/driver tables.
// ---------------------------------------------------------------------------

/// api/zes_driver.cpp:17-28 zesInit.
#[no_mangle]
pub unsafe extern "C" fn zesInit(flags: u32) -> ze_result_t {
    init(flags)
}

/// api/zes_driver.cpp:30-46 zesDriverGet.
#[no_mangle]
pub unsafe extern "C" fn zesDriverGet(
    p_count: *mut u32,
    ph_drivers: *mut zes_driver_handle_t,
) -> ze_result_t {
    if p_count.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    driver_handle_get(p_count, ph_drivers as *mut ze_driver_handle_t)
}

/// api/zes_driver.cpp:64-100 zesGetGlobalProcAddrTable (pfnInit at >= 1.5).
#[no_mangle]
pub unsafe extern "C" fn zesGetGlobalProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zes_global_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_5 {
            (*p_ddi_table).pfnInit = Some(zesInit);
        }
        ZE_RESULT_SUCCESS
    }
}

/// api/zes_driver.cpp:102-159 zesGetDriverProcAddrTable (pfnGet at >= 1.5;
/// the listen entries stay null).
#[no_mangle]
pub unsafe extern "C" fn zesGetDriverProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zes_driver_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_5 {
            (*p_ddi_table).pfnGet = Some(zesDriverGet);
        }
        ZE_RESULT_SUCCESS
    }
}

// ---------------------------------------------------------------------------
// api/zes_device.cpp — zesDeviceGet / GetProperties / EnumEngineGroups.
// ---------------------------------------------------------------------------

/// api/zes_device.cpp:21-38 zesDeviceGet.
#[no_mangle]
pub unsafe extern "C" fn zesDeviceGet(
    h_driver: zes_driver_handle_t,
    p_count: *mut u32,
    ph_devices: *mut zes_device_handle_t,
) -> ze_result_t {
    unsafe {
        if h_driver.is_null() || p_count.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<DriverHandle>(h_driver)
            .expect("bad driver handle")
            .get_device(p_count, ph_devices as *mut ze_device_handle_t)
    }
}

/// api/zes_device.cpp:40-61 zesDeviceGetProperties.
#[no_mangle]
pub unsafe extern "C" fn zesDeviceGetProperties(
    h_device: zes_device_handle_t,
    p_properties: *mut zes_device_properties_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_device)
            .expect("bad device handle")
            .get_zes_properties(p_properties)
    }
}

/// api/zes_device.cpp:63-88 zesDeviceEnumEngineGroups — the engine handle IS
/// the device handle.
#[no_mangle]
pub unsafe extern "C" fn zesDeviceEnumEngineGroups(
    h_device: zes_device_handle_t,
    p_count: *mut u32,
    ph_engine: *mut zes_engine_handle_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() || p_count.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if *p_count == 0 {
            *p_count = 1;
            return ZE_RESULT_SUCCESS;
        } else if ph_engine.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        *p_count = 1;
        *ph_engine = h_device as zes_engine_handle_t;
        ZE_RESULT_SUCCESS
    }
}

/// zes_api.h zesDeviceEnumMemoryModules — the memory-module handle IS the
/// device handle (like zesDeviceEnumEngineGroups): this device reports one
/// module, the UMA host pool. Zeolite extension: the C++ table leaves the
/// entry point null.
#[no_mangle]
pub unsafe extern "C" fn zesDeviceEnumMemoryModules(
    h_device: zes_device_handle_t,
    p_count: *mut u32,
    ph_mem: *mut zes_mem_handle_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() || p_count.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if *p_count == 0 {
            *p_count = 1;
            return ZE_RESULT_SUCCESS;
        } else if ph_mem.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        *p_count = 1;
        *ph_mem = h_device as zes_mem_handle_t;
        ZE_RESULT_SUCCESS
    }
}

/// zes_api.h zesDeviceProcessesGetState — every process holding an fd on
/// this device, with its NPU bytes off the DRM fdinfo. Zeolite extension:
/// the C++ table leaves the entry point null.
#[no_mangle]
pub unsafe extern "C" fn zesDeviceProcessesGetState(
    h_device: zes_device_handle_t,
    p_count: *mut u32,
    p_process_state: *mut zes_process_state_t,
) -> ze_result_t {
    unsafe {
        if h_device.is_null() || p_count.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_device)
            .expect("bad device handle")
            .processes_get_state(p_count, p_process_state)
    }
}

/// zes_api.h zesMemoryGetProperties — the memory-module properties: the
/// host DDR pool (location SYSTEM — the UMA fact; a discrete part reports
/// ZES_MEM_LOC_DEVICE). Zeolite extension: the C++ table leaves the entry
/// point null.
#[no_mangle]
pub unsafe extern "C" fn zesMemoryGetProperties(
    h_memory: zes_mem_handle_t,
    p_properties: *mut zes_mem_properties_t,
) -> ze_result_t {
    unsafe {
        if h_memory.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_memory as ze_device_handle_t)
            .expect("bad memory handle")
            .memory_get_properties(p_properties)
    }
}

/// zes_api.h zesMemoryGetState — the module's free/size over the UMA pool:
/// used = sysfs `npu_memory_utilization` (resident BO bytes, all
/// processes + the driver-internal baseline), total = the host pool.
/// Zeolite extension: the C++ table leaves the entry point null.
#[no_mangle]
pub unsafe extern "C" fn zesMemoryGetState(
    h_memory: zes_mem_handle_t,
    p_state: *mut zes_mem_state_t,
) -> ze_result_t {
    unsafe {
        if h_memory.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_memory as ze_device_handle_t)
            .expect("bad memory handle")
            .memory_get_state(p_state)
    }
}

/// api/zes_device.cpp:90-190 zesGetDeviceProcAddrTable (the fields the C++
/// installs; the rest stay null — identical to zeroing).
#[no_mangle]
pub unsafe extern "C" fn zesGetDeviceProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zes_device_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnGetProperties = Some(zesDeviceGetProperties);
            (*p_ddi_table).pfnEnumEngineGroups = Some(zesDeviceEnumEngineGroups);
            // zeolite extension (the C++ table leaves both null): the
            // memory-module and per-process views over the KMD counters.
            (*p_ddi_table).pfnProcessesGetState = Some(zesDeviceProcessesGetState);
            (*p_ddi_table).pfnEnumMemoryModules = Some(zesDeviceEnumMemoryModules);
        }
        if version >= ZE_API_VERSION_1_5 {
            (*p_ddi_table).pfnGet = Some(zesDeviceGet);
        }
        ZE_RESULT_SUCCESS
    }
}

// ---------------------------------------------------------------------------
// api/zes_engine.cpp — zesEngineGetProperties / zesEngineGetActivity.
// ---------------------------------------------------------------------------

/// api/zes_engine.cpp:17-36 zesEngineGetProperties.
#[no_mangle]
pub unsafe extern "C" fn zesEngineGetProperties(
    h_engine: zes_engine_handle_t,
    p_properties: *mut zes_engine_properties_t,
) -> ze_result_t {
    unsafe {
        if h_engine.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_engine as ze_device_handle_t)
            .expect("bad engine handle")
            .engine_get_properties(p_properties)
    }
}

/// api/zes_engine.cpp:38-57 zesEngineGetActivity.
#[no_mangle]
pub unsafe extern "C" fn zesEngineGetActivity(
    h_engine: zes_engine_handle_t,
    p_stats: *mut zes_engine_stats_t,
) -> ze_result_t {
    unsafe {
        if h_engine.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        from_handle::<Device>(h_engine as ze_device_handle_t)
            .expect("bad engine handle")
            .engine_get_activity(p_stats)
    }
}

/// api/zes_engine.cpp:59-100 zesGetEngineProcAddrTable.
#[no_mangle]
pub unsafe extern "C" fn zesGetEngineProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zes_engine_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnGetProperties = Some(zesEngineGetProperties);
        }
        if version >= ZE_API_VERSION_1_7 {
            (*p_ddi_table).pfnGetActivity = Some(zesEngineGetActivity);
            (*p_ddi_table).pfnGetActivityExt = None;
        }
        ZE_RESULT_SUCCESS
    }
}

// ---------------------------------------------------------------------------
// api/zes_misc.cpp — the all-null zes tables (zeroing the whole table is
// identical: every field is null in this driver). The memory table is the
// one zeolite exception — implemented below over the KMD counters.
// ---------------------------------------------------------------------------

macro_rules! zes_null_table {
    ($(#[$meta:meta])* $name:ident, $table:ty) => {
        $(#[$meta])*
        #[no_mangle]
        pub unsafe extern "C" fn $name(_version: u32, p_ddi_table: *mut $table) -> ze_result_t {
            if p_ddi_table.is_null() {
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(_version) {
                return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
            }
            unsafe { std::ptr::write_bytes(p_ddi_table as *mut u8, 0, std::mem::size_of::<$table>()) };
            ZE_RESULT_SUCCESS
        }
    };
}

zes_null_table! { /// api/zes_misc.cpp:22-58
zesGetDiagnosticsProcAddrTable, crate::l0::ddi::zes_diagnostics_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:60-99
zesGetFabricPortProcAddrTable, crate::l0::ddi::zes_fabric_port_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:101-140
zesGetFanProcAddrTable, crate::l0::ddi::zes_fan_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:142-176
zesGetFirmwareProcAddrTable, crate::l0::ddi::zes_firmware_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:178-228
zesGetFrequencyProcAddrTable, crate::l0::ddi::zes_frequency_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:230-267
zesGetLedProcAddrTable, crate::l0::ddi::zes_led_dditable_t }
/// api/zes_misc.cpp:269-305 — zeolite implements this one (the C++ nulls
/// all three entries): GetProperties/GetState are installed; GetBandwidth
/// stays null — the device carries no memory-bandwidth counter.
#[no_mangle]
pub unsafe extern "C" fn zesGetMemoryProcAddrTable(
    version: u32,
    p_ddi_table: *mut crate::l0::ddi::zes_memory_dditable_t,
) -> ze_result_t {
    unsafe {
        if p_ddi_table.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if ze_major_version(ZE_API_VERSION_CURRENT) != ze_major_version(version) {
            return ZE_RESULT_ERROR_UNSUPPORTED_VERSION;
        }
        if version >= ZE_API_VERSION_1_0 {
            (*p_ddi_table).pfnGetProperties = Some(zesMemoryGetProperties);
            (*p_ddi_table).pfnGetState = Some(zesMemoryGetState);
            (*p_ddi_table).pfnGetBandwidth = None;
        }
        ZE_RESULT_SUCCESS
    }
}
zes_null_table! { /// api/zes_misc.cpp:307-344
zesGetPerformanceFactorProcAddrTable, crate::l0::ddi::zes_performance_factor_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:346-385
zesGetPowerProcAddrTable, crate::l0::ddi::zes_power_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:387-422
zesGetPsuProcAddrTable, crate::l0::ddi::zes_psu_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:424-461
zesGetRasProcAddrTable, crate::l0::ddi::zes_ras_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:463-504
zesGetSchedulerProcAddrTable, crate::l0::ddi::zes_scheduler_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:506-542
zesGetStandbyProcAddrTable, crate::l0::ddi::zes_standby_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:544-577
zesGetTemperatureProcAddrTable, crate::l0::ddi::zes_temperature_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:580-604
zesGetDeviceExpProcAddrTable, crate::l0::ddi::zes_device_exp_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:606-632
zesGetDriverExpProcAddrTable, crate::l0::ddi::zes_driver_exp_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:634-655 (unsupported before 1.9)
zesGetFirmwareExpProcAddrTable, crate::l0::ddi::zes_firmware_exp_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:659-682
zesGetRasExpProcAddrTable, crate::l0::ddi::zes_ras_exp_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:684-723
zesGetVFManagementExpProcAddrTable, crate::l0::ddi::zes_vf_management_exp_dditable_t }
zes_null_table! { /// api/zes_misc.cpp:725-756
zesGetOverclockProcAddrTable, crate::l0::ddi::zes_overclock_dditable_t }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zes_layout_pins() {
        assert_eq!(ZES_STRING_PROPERTY_SIZE, 64);
        assert_eq!(std::mem::size_of::<zes_engine_properties_t>(), 32);
        assert_eq!(std::mem::offset_of!(zes_engine_properties_t, type_), 16);
        assert_eq!(
            std::mem::offset_of!(zes_engine_properties_t, onSubdevice),
            20
        );
        assert_eq!(std::mem::size_of::<zes_engine_stats_t>(), 16);
        // 16 (stype/pNext) + 368 (core) + 4 + pad + 6*64.
        assert_eq!(std::mem::size_of::<ze_device_properties_t>(), 368);
        assert_eq!(std::mem::size_of::<zes_device_properties_t>(), 776);
        assert_eq!(ZES_ENGINE_GROUP_COMPUTE_ALL, 1);
        // zes_mem_properties_t: stype/pNext header + type + onSubdevice +
        // subdeviceId + location + u64 physicalSize + 2×i32.
        assert_eq!(std::mem::size_of::<zes_mem_properties_t>(), 48);
        assert_eq!(std::mem::offset_of!(zes_mem_properties_t, type_), 16);
        assert_eq!(std::mem::offset_of!(zes_mem_properties_t, onSubdevice), 20);
        assert_eq!(std::mem::offset_of!(zes_mem_properties_t, subdeviceId), 24);
        assert_eq!(std::mem::offset_of!(zes_mem_properties_t, location), 28);
        assert_eq!(std::mem::offset_of!(zes_mem_properties_t, physicalSize), 32);
        assert_eq!(std::mem::offset_of!(zes_mem_properties_t, busWidth), 40);
        assert_eq!(std::mem::offset_of!(zes_mem_properties_t, numChannels), 44);
        // zes_mem_state_t: header + health + pad + free + size.
        assert_eq!(std::mem::size_of::<zes_mem_state_t>(), 40);
        assert_eq!(std::mem::offset_of!(zes_mem_state_t, health), 16);
        assert_eq!(std::mem::offset_of!(zes_mem_state_t, free), 24);
        assert_eq!(std::mem::offset_of!(zes_mem_state_t, size), 32);
        // zes_mem_bandwidth_t: 4×u64, no header.
        assert_eq!(std::mem::size_of::<zes_mem_bandwidth_t>(), 32);
        // zes_process_state_t: header + processId + pad + memSize +
        // sharedSize + engines.
        assert_eq!(std::mem::size_of::<zes_process_state_t>(), 48);
        assert_eq!(std::mem::offset_of!(zes_process_state_t, processId), 16);
        assert_eq!(std::mem::offset_of!(zes_process_state_t, memSize), 24);
        assert_eq!(std::mem::offset_of!(zes_process_state_t, sharedSize), 32);
        assert_eq!(std::mem::offset_of!(zes_process_state_t, engines), 40);
        assert_eq!(ZES_STRUCTURE_TYPE_MEM_PROPERTIES, 0xb);
        assert_eq!(ZES_STRUCTURE_TYPE_PROCESS_STATE, 0x16);
        assert_eq!(ZES_STRUCTURE_TYPE_MEM_STATE, 0x1e);
        assert_eq!(ZES_MEM_TYPE_LPDDR5X, 20);
        assert_eq!(ZES_MEM_LOC_SYSTEM, 0);
        assert_eq!(ZES_MEM_LOC_DEVICE, 1);
        assert_eq!(ZES_MEM_HEALTH_UNKNOWN, 0);
        assert_eq!(ZES_ENGINE_TYPE_FLAG_COMPUTE, 0x2);
    }
}
