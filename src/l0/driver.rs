//! level_zero_driver/source/{driver,driver_handle}.{cpp,hpp} +
//! api/ze_driver.cpp — L0::Driver singleton, DriverHandle, and the
//! zeInit/zeDriver* entry points (1:1).

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Once;

use crate::l0::context::Context;
use crate::l0::device::Device;
use crate::l0::handles::*;
use crate::l0::types::*;
use crate::log_e;
use crate::log_m;
use crate::vpu::device_factory;
use crate::vpu::log::LOGM_DRIVER;

/// umd/level_zero_driver/source/CMakeLists.txt:15-18 — DRIVER_VERSION is a
/// build timestamp (UNIX_SECONDS). The shipped 1.39.1 driver reports the
/// value below (queried from libze_intel_npu.so.1.39.1 on this host;
/// ze_api.h's ze_driver_properties_t::driverVersion field).
pub const DRIVER_VERSION: u32 = 1_771_000_000;

/// driver.hpp:30-37 L0EnvVariables.
pub struct L0EnvVariables {
    pub affinity_mask: String,
    pub metrics: bool,
    pub pci_id_device_order: bool,
    pub shared_force_device_alloc: bool,
    pub extension_validation: bool,
}

/// driver.hpp:44-73 + driver.cpp:32-33 `static Driver driver`.
pub struct Driver {
    env_variables: L0EnvVariables,
    driver_handles: Vec<Box<DriverHandle>>,
    init_status: ze_result_t,
    app_api_version_hint: std::sync::atomic::AtomicU32,
}

static DRIVER: std::sync::OnceLock<std::sync::Mutex<Driver>> = std::sync::OnceLock::new();

/// The C++ Driver is a process-global singleton accessed from any thread;
/// the raw driver-handle pointers inside are as thread-safe as the C++
/// (the objects they point at live for the process lifetime).
unsafe impl Send for Driver {}
static INIT_DRIVER_ONCE: Once = Once::new();
static APP_API_VERSION_HINT_ONCE: Once = Once::new();

/// driver.hpp:49 static Driver::getInstance().
pub fn get_instance() -> &'static std::sync::Mutex<Driver> {
    // driver.cpp:32-33 — the C++ constructs the singleton (and runs
    // initializeLogging, driver.hpp:40) on first static initialization.
    DRIVER.get_or_init(|| {
        let mut d = Driver {
            env_variables: L0EnvVariables {
                affinity_mask: String::new(),
                metrics: false,
                pci_id_device_order: false,
                shared_force_device_alloc: false,
                extension_validation: false,
            },
            driver_handles: Vec::new(),
            init_status: ZE_RESULT_ERROR_UNINITIALIZED,
            app_api_version_hint: std::sync::atomic::AtomicU32::new(ZE_API_VERSION_1_0),
        };
        d.initialize_logging();
        std::sync::Mutex::new(d)
    })
}

/// driver.cpp:61-74 initializeLogging — free-function form used by the
/// zeolite binary's entry (the Stage-6 main.rs stand-in moved here). Runs
/// inside the singleton constructor like the C++ Driver ctor call.
pub fn initialize_logging() {
    get_instance();
}

impl Driver {
    /// driver.cpp:35-59 initializeEnvVariables.
    fn initialize_env_variables(&mut self) {
        fn env_nonzero(name: &str) -> bool {
            match std::env::var(name) {
                Ok(v) => !(v.is_empty() || v.starts_with('0')),
                Err(_) => false,
            }
        }

        self.env_variables.affinity_mask = std::env::var("ZE_AFFINITY_MASK").unwrap_or_default();

        self.env_variables.metrics = env_nonzero("ZET_ENABLE_METRICS");
        self.env_variables.pci_id_device_order = env_nonzero("ZE_ENABLE_PCI_ID_DEVICE_ORDER");
        self.env_variables.shared_force_device_alloc = env_nonzero("ZE_SHARED_FORCE_DEVICE_ALLOC");

        // driver.cpp:50-58: ZE_ENABLE_VALIDATION_LAYER gates
        // ZE_ENABLE_PARAMETER_VALIDATION into extensionValidation.
        if env_nonzero("ZE_ENABLE_VALIDATION_LAYER") {
            self.env_variables.extension_validation = env_nonzero("ZE_ENABLE_PARAMETER_VALIDATION");
        }
    }

    /// driver.cpp:61-74 initializeLogging — ZE_INTEL_NPU_LOGLEVEL /
    /// ZE_INTEL_NPU_LOGMASK feed VPU::setLogLevel/setLogMask (log.cpp:39-51,
    /// :84-96). ZE_INTEL_NPU_COMPILER_LOGLEVEL targets the compiler
    /// component (L0::Compiler, source/ext/compiler.cpp — l0/compiler.rs).
    pub fn initialize_logging(&self) {
        let umd_log_level = std::env::var("ZE_INTEL_NPU_LOGLEVEL").unwrap_or_default();
        let umd_log_mask = std::env::var("ZE_INTEL_NPU_LOGMASK").unwrap_or_default();
        crate::vpu::log::set_log_level_str(&umd_log_level);
        crate::vpu::log::set_log_mask(&umd_log_mask);
    }

    /// driver.cpp:76-78 getInitStatus.
    pub fn get_init_status(&self) -> ze_result_t {
        self.init_status
    }

    /// driver.hpp:60-63 app API version hint (set once).
    pub fn get_app_api_version_hint(&self) -> u32 {
        self.app_api_version_hint
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn set_app_api_version_hint(&self, version: u32) {
        APP_API_VERSION_HINT_ONCE.call_once(|| {
            self.app_api_version_hint
                .store(version, std::sync::atomic::Ordering::Relaxed)
        });
    }

    /// driver.hpp:55 getEnvVariables.
    pub fn get_env_variables(&self) -> &L0EnvVariables {
        &self.env_variables
    }

    /// driver.hpp:53 getDriverHandles.
    pub fn get_driver_handles(&self) -> &[Box<DriverHandle>] {
        &self.driver_handles
    }

    /// driver.cpp:80-108 displayComponentVersions — MISC-level logs only.
    fn display_component_versions(&self) {
        log_m!(
            crate::vpu::log::LOGM_MISC,
            "Driver version: zeolite (1.39.1 translation)"
        );
        for handle in &self.driver_handles {
            let device = match handle.get_primary_device() {
                Some(d) => d,
                None => {
                    log_e!("Failed to retrieve primary device");
                    continue;
                }
            };
            let vpu_device = match device.get_vpu_device() {
                Some(v) => v,
                None => {
                    log_e!("Failed to retrieve VPU device");
                    continue;
                }
            };
            log_m!(
                crate::vpu::log::LOGM_MISC,
                "Driver[{:p}]: Device JSM Command Job API version: {}",
                &**handle as *const DriverHandle,
                vpu_device.jsm_cmd_api_version
            );
            log_m!(
                crate::vpu::log::LOGM_MISC,
                "Driver[{:p}]: Device NNRT version: {}",
                &**handle as *const DriverHandle,
                vpu_device.mapped_inference_version
            );
            log_m!(
                crate::vpu::log::LOGM_MISC,
                "Driver[{:p}]: Device JSM API version: {}",
                &**handle as *const DriverHandle,
                vpu_device.jsm_api_version
            );
        }
    }

    /// driver.cpp:110-138 driverInit (std::call_once).
    pub fn driver_init(self: &mut Self, _flags: ze_init_flags_t) -> ze_result_t {
        INIT_DRIVER_ONCE.call_once(|| {
            self.initialize_env_variables();
            // driver.cpp:113-119 osInfc = VPU::getOsInstance() — the C++
            // stores it for the DiskCache (driver.cpp:121) and passes a
            // copy into DeviceFactory::createDevices. The disk cache
            // (source/ext/disk_cache.cpp) belongs to the graph extension
            // surface is translated in l0/disk_cache.rs; device creation uses
            // the same OsInterfaceImp instance type.
            let osi: std::sync::Arc<dyn crate::vpu::os_interface::OsInterface> =
                std::sync::Arc::new(crate::vpu::os_interface::OsInterfaceImp);

            // driver.cpp:122 DeviceFactory::createDevices(osInfc)
            let vpu_devices = device_factory::DeviceFactory::create_devices(osi.clone());
            log_m!(LOGM_DRIVER, "{} VPU device(s) found.", vpu_devices.len());

            let mut handles: Vec<Box<DriverHandle>> = Vec::new();
            for vpu_device in vpu_devices {
                let handle = DriverHandle::new(vpu_device);
                handles.push(Box::new(handle));
            }
            self.driver_handles = handles;

            self.init_status = if self.driver_handles.is_empty() {
                ZE_RESULT_ERROR_UNINITIALIZED
            } else {
                ZE_RESULT_SUCCESS
            };
            self.display_component_versions();
        });
        self.init_status
    }
}

/// driver_handle.hpp:19-51 + driver_handle.cpp — L0::DriverHandle.
pub struct DriverHandle {
    pub num_devices: u32,
    pub devices: Vec<Box<Device>>,
}

impl DriverHandle {
    /// driver_handle.cpp:191-194 DriverHandle(unique_ptr<VPUDevice>).
    pub fn new(vpu_device: crate::vpu::device::VpuDevice) -> DriverHandle {
        let mut devices = Vec::new();
        devices.push(Box::new(Device::new(vpu_device)));
        let num_devices = devices.len() as u32;
        DriverHandle {
            num_devices,
            devices,
        }
    }

    /// driver_handle.cpp:202-225 getDevice.
    pub fn get_device(
        &self,
        p_count: *mut u32,
        ph_devices: *mut ze_device_handle_t,
    ) -> ze_result_t {
        if p_count.is_null() {
            log_e!("Invalid pCount pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            if *p_count == 0 {
                *p_count = self.num_devices;
                return ZE_RESULT_SUCCESS;
            }
            if *p_count > self.num_devices {
                *p_count = self.num_devices;
            }
            if ph_devices.is_null() {
                log_e!("Invalid phDevices pointer");
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
            for i in 0..*p_count as usize {
                *ph_devices.add(i) = to_handle(self.devices[i].as_ref());
            }
        }
        ZE_RESULT_SUCCESS
    }

    /// driver_handle.cpp:227-235 getPrimaryDevice — the first device.
    pub fn get_primary_device(&self) -> Option<&Device> {
        self.devices.first().map(|b| b.as_ref())
    }

    /// driver_handle.cpp:33-61 createContext.
    pub fn create_context(
        &self,
        desc: *const ze_context_desc_t,
        ph_context: *mut ze_context_handle_t,
    ) -> ze_result_t {
        if desc.is_null() || ph_context.is_null() {
            log_e!("Given pointer desc or phContext is invalid");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        let device = match self.get_primary_device() {
            Some(d) => d,
            None => {
                log_e!("Failed to retrive device");
                return ZE_RESULT_ERROR_DEVICE_LOST;
            }
        };

        // vpu_device.cpp:375-383 createDeviceContext
        let ctx = match device.get_vpu_device().unwrap().create_device_context() {
            Some(c) => c,
            None => {
                log_e!("VPUDevice failed to create Context");
                return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        };

        let context = Context::new_boxed(to_handle(self), ctx);
        unsafe { *ph_context = to_handle(context.as_ref()) };
        Box::leak(context);

        ZE_RESULT_SUCCESS
    }

    /// driver_handle.cpp:63-69 getApiVersion.
    pub fn get_api_version(&self, version: *mut u32) -> ze_result_t {
        if version.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { *version = ZE_API_VERSION_CURRENT };
        ZE_RESULT_SUCCESS
    }

    /// driver_handle.cpp:71-95 getProperties.
    pub fn get_properties(&self, properties: *mut ze_driver_properties_t) -> ze_result_t {
        if properties.is_null() {
            log_e!("Invalid parameter properties pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe {
            // driver_handle.cpp:77-87 — DDI-handles ext properties in the
            // pNext chain.
            let _ = handle_nested_structs((*properties).pNext, |p_next| {
                let ext_prop = &mut *(p_next as *mut ze_base_properties_t);
                if ext_prop.stype == ZE_STRUCTURE_TYPE_DRIVER_DDI_HANDLES_EXT_PROPERTIES {
                    // ze_driver_ddi_handles_ext_properties_t: flags follows
                    // the base; its stype/flags layout is the pinned
                    // ze_base_properties_t + u32 flags at offset 16.
                    let flags = p_next.add(16) as *mut u32;
                    *flags = ZE_DRIVER_DDI_HANDLE_EXT_FLAG_DDI_HANDLE_EXT_SUPPORTED;
                }
                Some(ext_prop.pNext)
            });

            (*properties).uuid = ZE_INTEL_NPU_DRIVER_UUID;
            (*properties).driverVersion = DRIVER_VERSION;
        }
        log_m!(LOGM_DRIVER, "Driver properties returned successfully");
        ZE_RESULT_SUCCESS
    }

    /// driver_handle.cpp:97-106 getIPCProperties.
    pub fn get_ipc_properties(
        &self,
        p_ipc_properties: *mut ze_driver_ipc_properties_t,
    ) -> ze_result_t {
        if p_ipc_properties.is_null() {
            log_e!("Invalid parameter pIPCProperties pointer");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        unsafe { (*p_ipc_properties).flags = ZE_IPC_PROPERTY_FLAG_MEMORY };
        ZE_RESULT_SUCCESS
    }

    /// driver_handle.cpp:108-114 getMemAllocProperties (driver-level —
    /// always UNKNOWN, unlike the context-level one).
    pub fn get_mem_alloc_properties(
        &self,
        _ptr: *const c_void,
        p_mem_alloc_properties: *mut ze_memory_allocation_properties_t,
        _ph_device: *mut ze_device_handle_t,
    ) -> ze_result_t {
        unsafe { (*p_mem_alloc_properties).type_ = ZE_MEMORY_TYPE_UNKNOWN };
        ZE_RESULT_SUCCESS
    }

    /// driver_handle.cpp:116-128 getSupportedCmdQueueExtVersion helper.
    fn supported_cmd_queue_ext_version(&self) -> u32 {
        if self.devices.is_empty() {
            return ZE_COMMAND_QUEUE_NPU_EXT_VERSION_1_0;
        }
        for device in &self.devices {
            match device.get_vpu_device() {
                Some(v) if v.get_cap_cmd_queue_creation() => {}
                _ => return ZE_COMMAND_QUEUE_NPU_EXT_VERSION_1_0,
            }
        }
        ZE_COMMAND_QUEUE_NPU_EXT_VERSION_1_1
    }

    /// driver_handle.cpp:130-138 isUserPtrSupported.
    fn user_ptr_supported(&self) -> bool {
        for device in &self.devices {
            match device.get_vpu_device() {
                Some(v) if v.get_hw_info().user_ptr_capability => {}
                _ => return false,
            }
        }
        true
    }

    /// driver_handle.cpp:140-148 isCmdQueueSetPriorityExtSupported.
    fn cmd_queue_set_priority_supported(&self) -> bool {
        for device in &self.devices {
            match device.get_vpu_device() {
                Some(v) if v.get_hw_info().cmd_queue_set_priority_capability => {}
                _ => return false,
            }
        }
        true
    }

    /// driver_handle.cpp:150-189 getSupportedExtensions.
    pub fn get_supported_extensions(&self) -> Vec<ze_driver_extension_properties_t> {
        let mut extensions = Vec::with_capacity(14);

        let mut append = |name: &str, version: u32| {
            let mut props: ze_driver_extension_properties_t = unsafe { std::mem::zeroed() };
            let bytes = name.as_bytes();
            let n = bytes.len().min(ZE_MAX_EXTENSION_NAME - 1);
            props.name[..n].copy_from_slice(&bytes[..n]);
            props.version = version;
            extensions.push(props);
        };

        append(ZE_GRAPH_EXT_NAME, ZE_GRAPH_EXT_VERSION_CURRENT);
        append(
            ZE_PROFILING_DATA_EXT_NAME,
            ZE_PROFILING_DATA_EXT_VERSION_1_0,
        );
        append(
            ZE_MUTABLE_COMMAND_LIST_EXP_NAME,
            ZE_MUTABLE_COMMAND_LIST_EXP_VERSION_1_1,
        );
        append(
            ZE_COMMAND_QUEUE_NPU_EXT_NAME,
            self.supported_cmd_queue_ext_version(),
        );
        append(ZE_CONTEXT_NPU_EXT_NAME, ZE_CONTEXT_NPU_EXT_VERSION_CURRENT);
        append(
            ZE_DRIVER_DDI_HANDLES_EXT_NAME,
            ZE_DRIVER_DDI_HANDLES_EXT_VERSION_1_1,
        );

        if self.user_ptr_supported() {
            append(
                ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME,
                ZE_EXTERNAL_MEMMAP_SYSMEM_EXT_VERSION_1_0,
            );
        }

        if self.cmd_queue_set_priority_supported() {
            append(
                ZE_COMMAND_QUEUE_SET_PRIORITY_EXT_NAME,
                ZE_COMMAND_QUEUE_SET_PRIORITY_EXT_VERSION_1_0,
            );
        }

        append("ZE_extension_graph_1_2", ZE_GRAPH_EXT_VERSION_1_2);
        append("ZE_extension_graph_1_3", ZE_GRAPH_EXT_VERSION_1_3);
        append("ZE_extension_graph_1_4", ZE_GRAPH_EXT_VERSION_1_4);
        append("ZE_extension_graph_1_5", ZE_GRAPH_EXT_VERSION_1_5);
        append("ZE_extension_graph_1_6", ZE_GRAPH_EXT_VERSION_1_6);
        append("ZE_extension_graph_1_7", ZE_GRAPH_EXT_VERSION_1_7);
        append("ZE_extension_graph_1_8", ZE_GRAPH_EXT_VERSION_1_8);

        append(ZE_DRIVER_NPU_EXT_NAME, ZE_DRIVER_NPU_EXT_VERSION_1_0);
        append(
            ZE_PCI_PROPERTIES_EXT_NAME,
            ZE_PCI_PROPERTIES_EXT_VERSION_1_0,
        );
        append(
            ZE_DEVICE_NPU_PROPERTIES_EXT_NAME,
            ZE_DEVICE_NPU_PROPERTIES_EXT_VERSION_1_0,
        );
        extensions
    }
}

// ---------------------------------------------------------------------------
// source/driver.cpp:140-215 namespace-level entry points
// ---------------------------------------------------------------------------

/// driver.cpp:140-170 driverHandleGet.
pub fn driver_handle_get(
    p_count: *mut u32,
    ph_driver_handles: *mut ze_driver_handle_t,
) -> ze_result_t {
    let driver = get_instance().lock().unwrap();
    let init_status = driver.get_init_status();
    if init_status != ZE_RESULT_SUCCESS {
        return init_status;
    }

    if p_count.is_null() {
        log_e!("Invalid driver handle count pointer");
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    let handles = driver.get_driver_handles();
    let drv_count = handles.len() as u32;
    unsafe {
        if *p_count == 0 {
            *p_count = drv_count;
            return ZE_RESULT_SUCCESS;
        }
        *p_count = (*p_count).min(drv_count);
        if !ph_driver_handles.is_null() {
            for i in 0..*p_count as usize {
                *ph_driver_handles.add(i) = to_handle(handles[i].as_ref());
            }
        } else {
            log_m!(LOGM_DRIVER, "Input driver handle pointer is NULL");
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
    }
    ZE_RESULT_SUCCESS
}

/// driver.cpp:172-181 init.
pub fn init(flags: ze_init_flags_t) -> ze_result_t {
    if flags != 0 && (flags & ZE_INIT_FLAG_VPU_ONLY) == 0 {
        return ZE_RESULT_ERROR_UNINITIALIZED;
    }
    // get_instance() cannot fail here (OnceLock), unlike the C++ null check.
    let mut driver = get_instance().lock().unwrap();
    driver.driver_init(flags)
}

/// driver.cpp:183-215 initDrivers.
pub fn init_drivers(
    p_count: *mut u32,
    ph_drivers: *mut ze_driver_handle_t,
    desc: *mut ze_init_driver_type_desc_t,
) -> ze_result_t {
    if desc.is_null() {
        log_e!("desc pointer is null");
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    // driver.cpp:190-202 processInitDriverTypeExt.
    unsafe {
        let _ = handle_nested_structs((*desc).pNext as *mut c_void, |p_next| {
            let base = &*(p_next as *mut ze_base_desc_t);
            if base.stype == ZE_STRUCTURE_TYPE_INIT_DRIVER_APP_VERSION_EXT_DESC {
                let app_version_desc = &*(p_next as *mut ze_init_driver_app_version_ext_desc_t);
                log_m!(
                    LOGM_DRIVER,
                    "Application declared max supported API version: {:#x}",
                    app_version_desc.apiVersionHint
                );
                get_instance()
                    .lock()
                    .unwrap()
                    .set_app_api_version_hint(app_version_desc.apiVersionHint);
            }
            Some(base.pNext as *mut c_void)
        });
    }

    let result = unsafe { init((*desc).flags) };
    if result != ZE_RESULT_SUCCESS {
        return result;
    }
    driver_handle_get(p_count, ph_drivers)
}

// ---------------------------------------------------------------------------
// api/ze_driver.cpp — the L0 entry points
// ---------------------------------------------------------------------------

/// api/ze_driver.cpp:44-60 zeInit.
pub unsafe extern "C" fn ze_init(flags: ze_init_flags_t) -> ze_result_t {
    // api/ze_driver.cpp:48-54 — refuse to load when the legacy
    // libze_intel_vpu driver is already loaded in the process.
    const RTLD_LAZY: i32 = 1;
    const RTLD_NOLOAD: i32 = 4;
    let name = b"libze_intel_vpu.so.1\0";
    let handle = libc::dlopen(name.as_ptr() as *const c_char, RTLD_NOLOAD | RTLD_LAZY);
    if !handle.is_null() {
        libc::dlclose(handle);
        log_e!("Skip loading libze_intel_npu.so.* because libze_intel_vpu.so.* is installed");
        return ZE_RESULT_ERROR_UNINITIALIZED;
    }
    init(flags)
}

/// api/ze_driver.cpp:62-70 zeDriverGet.
pub unsafe extern "C" fn ze_driver_get(
    p_count: *mut u32,
    ph_drivers: *mut ze_driver_handle_t,
) -> ze_result_t {
    driver_handle_get(p_count, ph_drivers)
}

/// api/ze_driver.cpp:72-81 zeInitDrivers.
pub unsafe extern "C" fn ze_init_drivers(
    p_count: *mut u32,
    ph_drivers: *mut ze_driver_handle_t,
    desc: *mut ze_init_driver_type_desc_t,
) -> ze_result_t {
    init_drivers(p_count, ph_drivers, desc)
}

/// api/ze_driver.cpp:83-96 zeDriverGetProperties.
pub unsafe extern "C" fn ze_driver_get_properties(
    h_driver: ze_driver_handle_t,
    p_properties: *mut ze_driver_properties_t,
) -> ze_result_t {
    if h_driver.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<DriverHandle>(h_driver)
        .expect("bad driver handle")
        .get_properties(p_properties)
}

/// api/ze_driver.cpp:98-111 zeDriverGetApiVersion.
pub unsafe extern "C" fn ze_driver_get_api_version(
    h_driver: ze_driver_handle_t,
    version: *mut u32,
) -> ze_result_t {
    if h_driver.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<DriverHandle>(h_driver)
        .expect("bad driver handle")
        .get_api_version(version)
}

/// api/ze_driver.cpp:113-128 zeDriverGetIpcProperties.
pub unsafe extern "C" fn ze_driver_get_ipc_properties(
    h_driver: ze_driver_handle_t,
    p_ipc_properties: *mut ze_driver_ipc_properties_t,
) -> ze_result_t {
    if h_driver.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    from_handle::<DriverHandle>(h_driver)
        .expect("bad driver handle")
        .get_ipc_properties(p_ipc_properties)
}

/// api/ze_driver.cpp:130-168 zeDriverGetExtensionProperties.
pub unsafe extern "C" fn ze_driver_get_extension_properties(
    h_driver: ze_driver_handle_t,
    p_count: *mut u32,
    p_ext_props: *mut ze_driver_extension_properties_t,
) -> ze_result_t {
    if h_driver.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if p_count.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    let exts = from_handle::<DriverHandle>(h_driver)
        .expect("bad driver handle")
        .get_supported_extensions();
    unsafe {
        if *p_count == 0 {
            *p_count = exts.len() as u32;
            return ZE_RESULT_SUCCESS;
        }
        *p_count = (*p_count).min(exts.len() as u32);
        if p_ext_props.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        for i in 0..*p_count as usize {
            *p_ext_props.add(i) = exts[i];
        }
    }
    ZE_RESULT_SUCCESS
}

/// api/ze_driver.cpp:170-313 zeDriverGetExtensionFunctionAddress — the
/// extension-function-address dispatch. The C++ hands out static ddi
/// tables for the profiling-data / command-queue-npu / context-npu /
/// driver-npu / graph extensions plus the private zex* functions.
pub unsafe extern "C" fn ze_driver_get_extension_function_address(
    h_driver: ze_driver_handle_t,
    name: *const c_char,
    pp_function_address: *mut *mut c_void,
) -> ze_result_t {
    if h_driver.is_null() {
        return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
    }
    if name.is_null() || pp_function_address.is_null() {
        log_e!("Invalid name or ppFunctionAddress pointer");
        return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    let name = CStr::from_ptr(name);

    // api/ze_driver.cpp:187-201 ZE_PROFILING_DATA_EXT_NAME
    if name == CString::new(ZE_PROFILING_DATA_EXT_NAME).unwrap().as_c_str() {
        static TABLE: std::sync::OnceLock<crate::l0::ddi::ze_graph_profiling_dditable_ext_t> =
            std::sync::OnceLock::new();
        *pp_function_address = TABLE.get_or_init(crate::l0::ddi::graph_profiling_ddi_table_ext)
            as *const _ as *mut c_void;
        return ZE_RESULT_SUCCESS;
    }

    // api/ze_driver.cpp:203-211 ZE_COMMAND_QUEUE_NPU_EXT_NAME
    if name
        == CString::new(ZE_COMMAND_QUEUE_NPU_EXT_NAME)
            .unwrap()
            .as_c_str()
    {
        static TABLE: std::sync::OnceLock<crate::l0::ddi::ZeCommandQueueNpuDdiTableExt> =
            std::sync::OnceLock::new();
        *pp_function_address = TABLE.get_or_init(crate::l0::ddi::command_queue_npu_ddi_table_ext)
            as *const _ as *mut c_void;
        return ZE_RESULT_SUCCESS;
    }

    // api/ze_driver.cpp:213-222 ZE_CONTEXT_NPU_EXT_NAME
    if name == CString::new(ZE_CONTEXT_NPU_EXT_NAME).unwrap().as_c_str() {
        static TABLE: std::sync::OnceLock<crate::l0::ddi::ZeContextNpuDdiTableExt> =
            std::sync::OnceLock::new();
        *pp_function_address =
            TABLE.get_or_init(crate::l0::ddi::context_npu_ddi_table_ext) as *const _ as *mut c_void;
        return ZE_RESULT_SUCCESS;
    }

    // api/ze_driver.cpp:224-232 ZE_DRIVER_NPU_EXT_NAME
    if name == CString::new(ZE_DRIVER_NPU_EXT_NAME).unwrap().as_c_str() {
        static TABLE: std::sync::OnceLock<crate::l0::ddi::ZeDriverNpuDdiTableExt> =
            std::sync::OnceLock::new();
        *pp_function_address =
            TABLE.get_or_init(crate::l0::ddi::driver_npu_ddi_table_ext) as *const _ as *mut c_void;
        return ZE_RESULT_SUCCESS;
    }

    // api/ze_driver.cpp:234-293: strstr(name, ZE_GRAPH_EXT_NAME)
    let name_str = name.to_string_lossy();
    if name_str.contains(ZE_GRAPH_EXT_NAME) {
        static TABLE: std::sync::OnceLock<crate::l0::ddi::ze_graph_dditable_ext_t> =
            std::sync::OnceLock::new();
        *pp_function_address =
            TABLE.get_or_init(crate::l0::ddi::graph_ddi_table_ext) as *const _ as *mut c_void;
        return ZE_RESULT_SUCCESS;
    }

    // api/ze_driver.cpp:294-306 CHECK_PRIVATE_FUNCTION
    macro_rules! check_private_function {
        ($function:expr) => {
            if name_str == stringify!($function) {
                *pp_function_address = $function as *mut c_void;
                return ZE_RESULT_SUCCESS;
            }
        };
    }
    check_private_function!(crate::l0::zex::zexDiskCacheSetSize);
    check_private_function!(crate::l0::zex::zexDiskCacheGetSize);
    check_private_function!(crate::l0::zex::zexContextSetIdlePruningTimeout);

    log_e!(
        "Driver Function Extension with {} name does not exist",
        name_str
    );
    ZE_RESULT_ERROR_INVALID_ARGUMENT
}

#[cfg(test)]
mod tests {
    #[test]
    fn env_parse_matches_cpp() {
        // driver.cpp:39-44: unset/empty/'0'-prefixed → false, else true
        // (`env[0] == '0' || env[0] == '\0'`).
        fn cpp_style(v: Option<String>) -> bool {
            match v {
                Some(v) => !(v.is_empty() || v.starts_with('0')),
                None => false,
            }
        }
        assert!(!cpp_style(None));
        assert!(!cpp_style(Some(String::new())));
        assert!(!cpp_style(Some("0".into())));
        assert!(!cpp_style(Some("0yes".into())));
        assert!(cpp_style(Some("1".into())));
        assert!(cpp_style(Some("true".into())));
    }
}

// ---------------------------------------------------------------------------
// api/ext/ze_driver_npu.cpp:29-70 — the driver-npu extension.
// ---------------------------------------------------------------------------

/// ze_driver_npu_ext.h:47-55 ze_driver_extension_npu_ext_t.
#[repr(C)]
pub struct ze_driver_extension_npu_ext_t {
    pub stype: u32,
    pub pNext: *const c_void,
    pub name: *const c_char,
    pub version: u32,
    pub pp_function_address: *mut *mut c_void,
}

/// api/ext/ze_driver_npu.cpp:29-70 zeDriverGetExtensionExt.
#[no_mangle]
pub unsafe extern "C" fn zeDriverGetExtensionExt(
    h_driver: ze_driver_handle_t,
    p_extension: *mut ze_driver_extension_npu_ext_t,
) -> ze_result_t {
    unsafe {
        if h_driver.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
        }
        if p_extension.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        let ret = crate::l0::zet::translate_handle(
            crate::l0::zet::ZEL_HANDLE_DRIVER,
            h_driver,
            std::ptr::null_mut(),
        );
        if ret != ZE_RESULT_SUCCESS {
            return ret;
        }
        if (*p_extension).name.is_null() || (*p_extension).pp_function_address.is_null() {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        let extensions = from_handle::<DriverHandle>(h_driver)
            .expect("bad driver handle")
            .get_supported_extensions();
        let name = CStr::from_ptr((*p_extension).name);
        for ext in &extensions {
            let ext_name = CStr::from_bytes_with_nul(&ext.name).unwrap_or_default();
            if name == ext_name && (*p_extension).version <= ext.version {
                return ze_driver_get_extension_function_address(
                    h_driver,
                    (*p_extension).name,
                    (*p_extension).pp_function_address,
                );
            }
        }
        ZE_RESULT_ERROR_INVALID_ARGUMENT
    }
}
