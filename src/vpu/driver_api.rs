//! VPUDriverApi, translated 1:1 from
//! vpu_driver/source/os_interface/vpu_driver_api.{hpp,cpp} (112 + 428 lines).
//!
//! Error conventions (each preserved exactly, per call site):
//! - doIoctl (vpu_driver_api.cpp:48-66) returns the raw ioctl(2) return:
//!   -1 on failure with errno set, 0 on success. Callers test `ret != 0`.
//!   The C++ retry loop tests `errno == -EAGAIN || errno == -EINTR` — errno
//!   is positive, so the condition is never true and the loop never retries.
//!   The translation preserves this behavior verbatim.
//! - openDevice (vpu_driver_api.cpp:78-84) returns bool; the underlying
//!   osiOpen returns -1 on failure (NOT -errno).
//! - getDeviceParam<T> (vpu_driver_api.hpp:78-94) throws std::runtime_error
//!   on ioctl failure unless ignoreError (then returns T{}). Here:
//!   get_device_param -> Result<u64, errno>, get_device_param_or_default
//!   covers the ignoreError/default shapes.
//!
//! Ownership: C++ holds `OsInterface &osInfc` (hpp:109) and is itself held
//! by unique_ptr / moved into VPUDeviceContext. VPUBufferObject holds a
//! `const VPUDriverApi &` that outlives it (guaranteed by the context).
//! In Rust the driver api is Arc-shared: Arc<dyn OsInterface> here and
//! Arc<VpuDriverApi> in the buffer objects — the same lifetimes without
//! the borrow-ordering hazards.

#![allow(dead_code)]

use std::io;
use std::os::raw::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

use crate::log_e;
use crate::log_m;
use crate::trace_event;
use crate::uapi::*;
use crate::vpu::log::LOGM_DEVICE;
use crate::vpu::log::LOGM_FSYS;
use crate::vpu::log::LOGM_IOCTL;
use crate::vpu::log::LOGM_MISC;
use crate::vpu::os_interface::OsInterface;

/// vpu_driver_api.hpp:103
const UMD_IOCTL_VERSION_MAJOR: i32 = 1;
/// vpu_driver_api.hpp:104
const UMD_IOCTL_VERSION_MINOR: i32 = 0;
/// vpu_driver_api.hpp:105
const UMD_IOCTL_DEVICE_NAME1: &str = "intel_vpu";
/// vpu_driver_api.hpp:106
const UMD_IOCTL_DEVICE_NAME2: &str = "intel_npu";

pub struct VpuDriverApi {
    dev_path: String,
    os_infc: Arc<dyn OsInterface>,
    vpu_fd: AtomicI32,
}

impl VpuDriverApi {
    /// vpu_driver_api.cpp:31-34 VPUDriverApi(devPath, osInfc) — the raw
    /// constructor leaves vpuFd = -1; openDriverApi is the usual entry.
    pub fn new(dev_path: String, os_infc: Arc<dyn OsInterface>) -> VpuDriverApi {
        VpuDriverApi {
            dev_path,
            os_infc,
            vpu_fd: AtomicI32::new(-1),
        }
    }

    /// vpu_driver_api.cpp:68-76 openDriverApi — construct + openDevice;
    /// None on failure to open.
    pub fn open_driver_api(
        dev_path: String,
        os_infc: Arc<dyn OsInterface>,
    ) -> Option<Arc<VpuDriverApi>> {
        let driver_api = Arc::new(VpuDriverApi::new(dev_path, os_infc));
        if !driver_api.open_device() {
            return None;
        }
        Some(driver_api)
    }

    /// vpu_driver_api.cpp:78-84 openDevice — O_RDWR|O_CLOEXEC|O_NOFOLLOW.
    fn open_device(&self) -> bool {
        // vpu_driver_api.cpp:79 TRACE_EVENT("SYS", "open").
        trace_event!("SYS", "open", {
            self.vpu_fd.store(
                self.os_infc.osi_open(
                    &self.dev_path,
                    libc::O_RDWR | libc::O_CLOEXEC | libc::O_NOFOLLOW,
                    0,
                ),
                Ordering::Relaxed,
            );
            if self.vpu_fd.load(Ordering::Relaxed) < 0 {
                log_m!(LOGM_FSYS, "Failed to open '{}'", self.dev_path);
            }
            self.vpu_fd.load(Ordering::Relaxed) >= 0
        })
    }

    /// vpu_driver_api.cpp:86-97 closeDevice
    pub fn close_device(&self) -> bool {
        // vpu_driver_api.cpp:88 TRACE_EVENT("SYS", "close").
        trace_event!("SYS", "close", {
            let mut ret = 0;
            let fd = self.vpu_fd.load(Ordering::Relaxed);
            if fd > 0 {
                ret = self.os_infc.osi_close(fd);
            }
            if ret != 0 {
                log_e!("Failed to close '{}' fd", fd);
            }
            self.vpu_fd.store(-1, Ordering::Relaxed);
            ret == 0
        })
    }

    /// vpu_driver_api.hpp:42 getFd
    pub fn get_fd(&self) -> c_int {
        self.vpu_fd.load(Ordering::Relaxed)
    }

    /// vpu_driver_api.cpp:48-66 doIoctl — raw ioctl return value
    /// (-1 + errno on failure). The EINTR/EAGAIN retry loop is preserved
    /// from the C++ including its (never-true) errno sign comparison.
    pub fn do_ioctl(&self, request: c_uint, arg: *mut c_void) -> c_int {
        let fd = self.vpu_fd.load(Ordering::Relaxed);
        if fd < 0 || arg.is_null() {
            log_e!("Invalid arguments (vpuFd:{}, arg:{:p})", fd, arg);
            return -(libc::EINVAL);
        }

        // vpu_driver_api.cpp:54-55 — TRACE_EVENT("SYS", request name) +
        // the pre-ioctl dump of the argument struct.
        trace_event!(
            "SYS",
            crate::vpu::trace::ioctl_trace::driver_ioctl_request_str(request),
            {
                log_m!(
                    LOGM_IOCTL,
                    "ioctl({})..",
                    crate::vpu::trace::ioctl_trace::driver_ioctl_trace(fd, request, arg)
                );
                let mut ret;
                loop {
                    ret = self.os_infc.osi_ioctl(fd, request, arg);
                    // vpu_driver_api.cpp:59 — errno is positive on Linux, so this
                    // condition is false exactly as in the C++; the loop runs once.
                    if ret != -1 {
                        break;
                    }
                    let err = errno();
                    if err == -(libc::EAGAIN) || err == -(libc::EINTR) {
                        continue;
                    }
                    break;
                }

                // vpu_driver_api.cpp:61 — the post-ioctl dump (arg structs the
                // kernel fills are printed with their output values).
                log_m!(
                    LOGM_IOCTL,
                    "ioctl({}) = {}",
                    crate::vpu::trace::ioctl_trace::driver_ioctl_trace(fd, request, arg),
                    ret
                );
                // vpu_driver_api.cpp:62-63.
                if ret != 0 {
                    log_m!(
                        LOGM_IOCTL,
                        "ioctl -> errno:{}, strerror:{:?}",
                        errno(),
                        io::Error::from_raw_os_error(errno())
                    );
                }
                ret
            }
        )
    }

    /// vpu_driver_api.cpp:99-137 isVpuDevice — DRM_IOCTL_VERSION major must
    /// be 1 and the driver name "intel_vpu" or "intel_npu".
    pub fn is_vpu_device(&self) -> bool {
        let mut version: DrmVersion = unsafe { std::mem::zeroed() };
        let mut ret = self.do_ioctl(
            IOCTL_DRM_VERSION as c_uint,
            &mut version as *mut DrmVersion as *mut c_void,
        );
        if ret < 0 {
            log_m!(LOGM_MISC, "Failed to get API version ioctl(ret: {}).", ret);
            return false;
        }

        if UMD_IOCTL_VERSION_MAJOR != version.version_major {
            log_m!(
                LOGM_MISC,
                "IOCTL version doesn't match! (UMD: {}.{}, KMD: {}.{})",
                UMD_IOCTL_VERSION_MAJOR,
                UMD_IOCTL_VERSION_MINOR,
                version.version_major,
                version.version_minor
            );
            return false;
        }

        let mut kmd_version = vec![0u8; version.name_len];
        version.name = kmd_version.as_mut_ptr() as *mut std::os::raw::c_char;
        version.date_len = 0;
        version.desc_len = 0;

        ret = self.do_ioctl(
            IOCTL_DRM_VERSION as c_uint,
            &mut version as *mut DrmVersion as *mut c_void,
        );
        if ret < 0 {
            log_m!(LOGM_MISC, "Failed to get API version ioctl(ret: {}).", ret);
            return false;
        }

        let name_len = kmd_version
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(kmd_version.len());
        let kmd_name = String::from_utf8_lossy(&kmd_version[..name_len]).into_owned();
        if kmd_name != UMD_IOCTL_DEVICE_NAME1 && kmd_name != UMD_IOCTL_DEVICE_NAME2 {
            log_e!(
                "IOCTL device name doesn't match(UMD: {} or {}, KMD: {})",
                UMD_IOCTL_DEVICE_NAME1,
                UMD_IOCTL_DEVICE_NAME2,
                kmd_name
            );
            return false;
        }

        true
    }

    /// vpu_driver_api.cpp:139-154 commandQueueCreate — 0 on success, the
    /// doIoctl return otherwise.
    pub fn command_queue_create(
        &self,
        priority: u32,
        queue_id: &mut u32,
        is_turbo_mode: bool,
    ) -> c_int {
        let mut create_args: DrmIvpuCmdqCreate = Default::default();

        create_args.priority = priority;
        if is_turbo_mode {
            create_args.flags = DRM_IVPU_CMDQ_FLAG_TURBO;
        }
        let ret = self.do_ioctl(
            IOCTL_IVPU_CMDQ_CREATE as c_uint,
            &mut create_args as *mut DrmIvpuCmdqCreate as *mut c_void,
        );
        if ret != 0 {
            log_e!("DRM_IOCTL_IVPU_CMDQ_CREATE failed, error {}", ret);
            return ret;
        }
        *queue_id = create_args.cmdq_id;

        0
    }

    /// vpu_driver_api.cpp:156-172 commandQueueSetPriority
    pub fn command_queue_set_priority(&self, queue_id: u32, priority: u32) -> c_int {
        let mut arg: DrmIvpuParam = Default::default();
        arg.param = DRM_IVPU_PARAM_CMDQ_PRIORITY;
        arg.index = queue_id;
        arg.value = priority as u64;

        let ret = self.do_ioctl(
            IOCTL_IVPU_SET_PARAM as c_uint,
            &mut arg as *mut DrmIvpuParam as *mut c_void,
        );
        if ret != 0 {
            log_e!(
                "Set command queue priority failed, queue: {}, priority: {}, errno: {}",
                queue_id,
                priority,
                errno()
            );
            return ret;
        }

        0
    }

    /// vpu_driver_api.cpp:174-187 commandQueueGetPriority
    pub fn command_queue_get_priority(&self, queue_id: u32, priority: &mut u32) -> c_int {
        let mut arg: DrmIvpuParam = Default::default();
        arg.param = DRM_IVPU_PARAM_CMDQ_PRIORITY;
        arg.index = queue_id;

        let ret = self.do_ioctl(
            IOCTL_IVPU_GET_PARAM as c_uint,
            &mut arg as *mut DrmIvpuParam as *mut c_void,
        );
        if ret != 0 {
            log_e!(
                "Get command queue priority failed, queue: {}, errno: {}",
                queue_id,
                errno()
            );
            return ret;
        }

        *priority = arg.value as u32;
        0
    }

    /// vpu_driver_api.cpp:189-194 commandQueueSubmit
    pub fn command_queue_submit(&self, arg: &mut DrmIvpuCmdqSubmit) -> c_int {
        let ret = self.do_ioctl(
            IOCTL_IVPU_CMDQ_SUBMIT as c_uint,
            arg as *mut DrmIvpuCmdqSubmit as *mut c_void,
        );
        if ret != 0 && errno() != libc::EBUSY {
            log_e!(
                "DRM_IOCTL_IVPU_CMDQ_SUBMIT failed, error {}({})",
                ret,
                errno()
            );
        }
        ret
    }

    /// vpu_driver_api.cpp:196-203 commandQueueDestroy
    pub fn command_queue_destroy(&self, queue_id: u32) -> c_int {
        let destroy_args = DrmIvpuCmdqDestroy { cmdq_id: queue_id };

        let ret = self.do_ioctl(
            IOCTL_IVPU_CMDQ_DESTROY as c_uint,
            &destroy_args as *const DrmIvpuCmdqDestroy as *mut c_void,
        );
        if ret != 0 {
            log_e!("DRM_IOCTL_IVPU_CMDQ_DESTROY failed, error {}", ret);
        }
        ret
    }

    /// vpu_driver_api.cpp:205-207 submitCommandBuffer (legacy submit)
    pub fn submit_command_buffer(&self, arg: &mut DrmIvpuSubmit) -> c_int {
        self.do_ioctl(
            IOCTL_IVPU_SUBMIT as c_uint,
            arg as *mut DrmIvpuSubmit as *mut c_void,
        )
    }

    /// vpu_driver_api.cpp:209-235 checkDeviceCapability
    pub fn check_device_capability(&self, index: u32) -> bool {
        let mut arg: DrmIvpuParam = Default::default();
        arg.param = DRM_IVPU_PARAM_CAPABILITIES;
        arg.index = index;
        if self.do_ioctl(
            IOCTL_IVPU_GET_PARAM as c_uint,
            &mut arg as *mut DrmIvpuParam as *mut c_void,
        ) != 0
        {
            log_m!(
                LOGM_MISC,
                "Capability does not exist, index: ({:#x}), errno: {}",
                index,
                errno()
            );
            return false;
        }

        if arg.value == 0 {
            log_m!(
                LOGM_MISC,
                "Capability from index: ({:#x}) is not set",
                index
            );
            return false;
        }

        log_m!(LOGM_MISC, "Capability from index: ({:#x}) is set", index);
        true
    }

    /// vpu_driver_api.cpp:237-247 checkPrimeBuffersCapability
    pub fn check_prime_buffers_capability(&self) -> bool {
        let mut args = DrmGetCap {
            capability: DRM_CAP_PRIME,
            value: 0,
        };

        let ret = self.do_ioctl(
            IOCTL_DRM_GET_CAP as c_uint,
            &mut args as *mut DrmGetCap as *mut c_void,
        );
        if ret != 0 {
            log_e!("Failed to call DRM_IOCTL_GET_CAP");
            return false;
        }
        let prime_mask = DRM_PRIME_CAP_IMPORT | DRM_PRIME_CAP_EXPORT;
        (args.value & prime_mask) == prime_mask
    }

    /// vpu_driver_api.cpp:249-251 getPageSize
    pub fn get_page_size(&self) -> usize {
        self.os_infc.osi_get_system_page_size()
    }

    /// vpu_driver_api.cpp:253-255 wait (DRM_IOCTL_IVPU_BO_WAIT)
    pub fn wait(&self, args: *mut c_void) -> c_int {
        self.do_ioctl(IOCTL_IVPU_BO_WAIT as c_uint, args)
    }

    /// vpu_driver_api.cpp:257-260 closeBuffer
    pub fn close_buffer(&self, handle: u32) -> c_int {
        let args = DrmGemClose { handle, pad: 0 };
        self.do_ioctl(
            IOCTL_DRM_GEM_CLOSE as c_uint,
            &args as *const DrmGemClose as *mut c_void,
        )
    }

    /// vpu_driver_api.cpp:262-283 createBuffer — handle/vpu_addr are out
    /// params; returns the doIoctl value (0 on success).
    pub fn create_buffer(
        &self,
        size: usize,
        flags: u32,
        handle: &mut u32,
        vpu_addr: &mut u64,
    ) -> c_int {
        let mut args: DrmIvpuBoCreate = Default::default();
        args.size = size as u64;
        args.flags = flags;

        let ret = self.do_ioctl(
            IOCTL_IVPU_BO_CREATE as c_uint,
            &mut args as *mut DrmIvpuBoCreate as *mut c_void,
        );
        if ret != 0 {
            if errno() == libc::ENOSPC {
                log_e!("Buffer size is too big");
            }

            log_e!("Failed to call DRM_IOCTL_IVPU_BO_CREATE");
            return ret;
        }

        *handle = args.handle;
        *vpu_addr = args.vpu_addr;
        ret
    }

    /// vpu_driver_api.cpp:285-300 getBufferInfo — returns the GEM object
    /// size aligned to PAGE_SIZE for the given handle.
    pub fn get_buffer_info(&self, handle: u32, mmap_offset: &mut u64, size: &mut u64) -> c_int {
        let mut args: DrmIvpuBoInfo = Default::default();
        args.handle = handle;

        let ret = self.do_ioctl(
            IOCTL_IVPU_BO_INFO as c_uint,
            &mut args as *mut DrmIvpuBoInfo as *mut c_void,
        );
        if ret != 0 {
            log_e!("Failed to call DRM_IOCTL_IVPU_BO_INFO");
            return ret;
        }

        *mmap_offset = args.mmap_offset;
        *size = args.size;

        ret
    }

    /// vpu_driver_api.cpp:302-321 getExtBufferInfo
    pub fn get_ext_buffer_info(
        &self,
        handle: u32,
        flags: &mut u32,
        vpu_address: &mut u64,
        size: &mut u64,
        mmap_offset: &mut u64,
    ) -> c_int {
        let mut args: DrmIvpuBoInfo = Default::default();
        args.handle = handle;

        let ret = self.do_ioctl(
            IOCTL_IVPU_BO_INFO as c_uint,
            &mut args as *mut DrmIvpuBoInfo as *mut c_void,
        );
        if ret != 0 {
            log_e!("Failed to call DRM_IOCTL_IVPU_BO_INFO");
            return ret;
        }

        *flags = args.flags;
        *vpu_address = args.vpu_addr;
        *size = args.size;
        *mmap_offset = args.mmap_offset;
        ret
    }

    /// vpu_driver_api.cpp:323-333 getFWComponentVersion — "major.minor" or
    /// "not available" when the param read fails.
    pub fn get_fw_component_version(&self, component_ver_index: u32) -> String {
        match self.get_device_param(DRM_IVPU_PARAM_FW_API_VERSION, component_ver_index) {
            Ok(rev) => format!("{}.{}", rev >> 16, rev & 0xFFFF),
            Err(_) => "not available".to_string(),
        }
    }

    /// vpu_driver_api.cpp:335-346 exportBuffer
    pub fn export_buffer(&self, handle: u32, flags: u32, fd: &mut i32) -> c_int {
        let mut args = DrmPrimeHandle {
            handle,
            flags,
            fd: -1,
        };

        let ret = self.do_ioctl(
            IOCTL_DRM_PRIME_HANDLE_TO_FD as c_uint,
            &mut args as *mut DrmPrimeHandle as *mut c_void,
        );
        if ret != 0 {
            log_e!("Failed to call DRM_IOCTL_PRIME_HANDLE_TO_FD");
            return ret;
        }

        *fd = args.fd;
        ret
    }

    /// vpu_driver_api.cpp:348-359 importBuffer
    pub fn import_buffer(&self, fd: i32, flags: u32, handle: &mut u32) -> c_int {
        let mut args = DrmPrimeHandle {
            handle: 0,
            flags,
            fd,
        };

        let ret = self.do_ioctl(
            IOCTL_DRM_PRIME_FD_TO_HANDLE as c_uint,
            &mut args as *mut DrmPrimeHandle as *mut c_void,
        );
        if ret != 0 {
            log_e!("Failed to call DRM_IOCTL_PRIME_FD_TO_HANDLE");
            return ret;
        }

        *handle = args.handle;
        ret
    }

    /// vpu_driver_api.cpp:361-370 mmap — nullptr on MAP_FAILED.
    pub fn mmap(&self, size: usize, offset: libc::off_t) -> *mut c_void {
        // vpu_driver_api.cpp:362 TRACE_EVENT("SYS", "mmap"). (The failure
        // `return` is kept outside the traced block so the end event is
        // still emitted with the feature on.)
        let ptr = trace_event!("SYS", "mmap", {
            let ptr = self.os_infc.osi_mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.vpu_fd.load(Ordering::Relaxed),
                offset,
            );
            if ptr as usize == libc::MAP_FAILED as usize {
                std::ptr::null_mut()
            } else {
                ptr
            }
        });
        if ptr.is_null() {
            log_e!("Failed to mmap the memory using offset received from KMD");
            return std::ptr::null_mut();
        }

        ptr
    }

    /// vpu_driver_api.cpp:372-375 unmap
    pub fn unmap(&self, ptr: *mut c_void, size: usize) -> c_int {
        // vpu_driver_api.cpp:373 TRACE_EVENT("SYS", "munmap").
        trace_event!("SYS", "munmap", { self.os_infc.osi_munmap(ptr, size) })
    }

    /// vpu_driver_api.cpp:377-379 metricStreamerStart
    pub fn metric_streamer_start(&self, start_data: &mut DrmIvpuMetricStreamerStart) -> c_int {
        self.do_ioctl(
            IOCTL_IVPU_METRIC_STREAMER_START as c_uint,
            start_data as *mut DrmIvpuMetricStreamerStart as *mut c_void,
        )
    }

    /// vpu_driver_api.cpp:381-383 metricStreamerStop
    pub fn metric_streamer_stop(&self, stop_data: &mut DrmIvpuMetricStreamerStop) -> c_int {
        self.do_ioctl(
            IOCTL_IVPU_METRIC_STREAMER_STOP as c_uint,
            stop_data as *mut DrmIvpuMetricStreamerStop as *mut c_void,
        )
    }

    /// vpu_driver_api.cpp:385-387 metricStreamerGetData
    pub fn metric_streamer_get_data(&self, data: &mut DrmIvpuMetricStreamerGetData) -> c_int {
        self.do_ioctl(
            IOCTL_IVPU_METRIC_STREAMER_GET_DATA as c_uint,
            data as *mut DrmIvpuMetricStreamerGetData as *mut c_void,
        )
    }

    /// vpu_driver_api.cpp:389-391 metricStreamerGetInfo
    pub fn metric_streamer_get_info(&self, data: &mut DrmIvpuMetricStreamerGetData) -> c_int {
        self.do_ioctl(
            IOCTL_IVPU_METRIC_STREAMER_GET_INFO as c_uint,
            data as *mut DrmIvpuMetricStreamerGetData as *mut c_void,
        )
    }

    /// vpu_driver_api.cpp:393-417 getDeviceLink — the /sys/dev/char
    /// readlink target, "" on failure.
    pub fn get_device_link(&self) -> String {
        const LEN: usize = 256;

        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(self.vpu_fd.load(Ordering::Relaxed), &mut st) } != 0 {
            log_e!("Failed to ::fstat");
            return String::new();
        }

        let dev_char = format!(
            "/sys/dev/char/{}:{}",
            libc::major(st.st_rdev),
            libc::minor(st.st_rdev)
        );

        let c_char_path = match std::ffi::CString::new(dev_char.clone()) {
            Ok(p) => p,
            Err(_) => return String::new(),
        };
        let mut dev_link = vec![0u8; LEN];
        let read_len = unsafe {
            libc::readlink(
                c_char_path.as_ptr(),
                dev_link.as_mut_ptr() as *mut std::os::raw::c_char,
                LEN,
            )
        };
        if read_len < 0 {
            log_e!("Failed to ::readlink");
            return String::new();
        }

        log_m!(LOGM_DEVICE, "Device path: {}", dev_char);
        let link = String::from_utf8_lossy(&dev_link[..read_len as usize]).into_owned();
        log_m!(LOGM_DEVICE, "Device path link: {}", link);

        link
    }

    /// vpu_driver_api.cpp:419-422 getSysDeviceAbsolutePath
    pub fn get_sys_device_absolute_path(&self) -> String {
        format!("/sys/dev/char/{}/../../", self.get_device_link())
    }

    /// vpu_driver_api.cpp:424-426 createBufferFromUserPtr
    pub fn create_buffer_from_user_ptr(&self, arg: &mut DrmIvpuBoCreateFromUserptr) -> c_int {
        self.do_ioctl(
            IOCTL_IVPU_BO_CREATE_FROM_USERPTR as c_uint,
            arg as *mut DrmIvpuBoCreateFromUserptr as *mut c_void,
        )
    }

    // -----------------------------------------------------------------------
    // vpu_driver_api.hpp:78-94 template <typename T> T getDeviceParam(...)
    // -----------------------------------------------------------------------

    /// The throwing getDeviceParam<uint64_t>: Err carries errno.
    pub fn get_device_param(&self, param: u32, index: u32) -> Result<u64, i32> {
        let mut arg: DrmIvpuParam = Default::default();
        arg.param = param;
        arg.index = index;
        if self.do_ioctl(
            IOCTL_IVPU_GET_PARAM as c_uint,
            &mut arg as *mut DrmIvpuParam as *mut c_void,
        ) != 0
        {
            log_e!(
                "Failed to read device param, param: {:#x}, errno: {}",
                param,
                errno()
            );
            return Err(errno());
        }
        Ok(arg.value)
    }

    /// getDeviceParam<T>(param, index, ignoreError = true) — T{} on error.
    pub fn get_device_param_or_default(&self, param: u32, index: u32, default: u64) -> u64 {
        match self.get_device_param(param, index) {
            Ok(v) => v,
            Err(_) => {
                log_m!(
                    LOGM_DEVICE,
                    "Ignore error from read param: {:#x}, errno: {}",
                    param,
                    errno()
                );
                default
            }
        }
    }

    /// getDeviceParam<uint32_t> — safe_cast fails (Err) when the value does
    /// not fit, like the C++ throw.
    pub fn get_device_param_u32(&self, param: u32, index: u32) -> Result<u32, i32> {
        self.get_device_param(param, index)
            .and_then(|v| u32::try_from(v).map_err(|_| -(libc::ERANGE)))
    }

    /// getDeviceParam<uint16_t>
    pub fn get_device_param_u16(&self, param: u32, index: u32) -> Result<u16, i32> {
        self.get_device_param(param, index)
            .and_then(|v| u16::try_from(v).map_err(|_| -(libc::ERANGE)))
    }
}

/// vpu_driver_api.cpp:36-39 ~VPUDriverApi — closes the device when fd > 0.
impl Drop for VpuDriverApi {
    fn drop(&mut self) {
        if self.vpu_fd.load(Ordering::Relaxed) > 0 {
            self.close_device();
        }
    }
}

fn errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(0)
}
