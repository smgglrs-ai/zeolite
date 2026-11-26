//! level_zero_driver/api/zes_misc.cpp + zes_driver.cpp + zes_device.cpp +
//! zes_engine.cpp — the sysman (zes) surface the C++ implements (1:1):
//! zesInit/zesDriverGet/zesDeviceGet{,Properties}/zesDeviceEnumEngineGroups/
//! zesEngineGet{Properties,Activity}, plus the all-null zes misc tables.
//! Everything else in zes_ddi.h is a null table in the C++ too.

use std::ffi::c_void;

use crate::l0::device::Device;
use crate::l0::driver::{driver_handle_get, init};
use crate::l0::driver::DriverHandle;
use crate::l0::handles::*;
use crate::l0::types::*;
use crate::log_e;

// ---------------------------------------------------------------------------
// zes_api.h — the sysman C ABI subset the driver touches.
// ---------------------------------------------------------------------------

/// zes_api.h:861 ZES_STRING_PROPERTY_SIZE.
pub const ZES_STRING_PROPERTY_SIZE: usize = 64;

/// zes_api.h:108 zes_structure_type_t (the members we write).
pub const ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x1;
pub const ZES_STRUCTURE_TYPE_ENGINE_PROPERTIES: u32 = 0x5;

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
pub unsafe extern "C" fn zesDriverGet(p_count: *mut u32, ph_drivers: *mut zes_driver_handle_t) -> ze_result_t {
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
// identical: every field is null in this driver).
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
zes_null_table! { /// api/zes_misc.cpp:269-305
    zesGetMemoryProcAddrTable, crate::l0::ddi::zes_memory_dditable_t }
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
        assert_eq!(std::mem::offset_of!(zes_engine_properties_t, onSubdevice), 20);
        assert_eq!(std::mem::size_of::<zes_engine_stats_t>(), 16);
        // 16 (stype/pNext) + 368 (core) + 4 + pad + 6*64.
        assert_eq!(std::mem::size_of::<ze_device_properties_t>(), 368);
        assert_eq!(std::mem::size_of::<zes_device_properties_t>(), 776);
        assert_eq!(ZES_ENGINE_GROUP_COMPUTE_ALL, 1);
    }
}
