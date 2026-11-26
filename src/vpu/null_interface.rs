//! NullOsInterfaceImp, translated 1:1 from
//! vpu_driver/source/os_interface/null_interface_imp.cpp (329 lines) — the
//! null-device emulation backend (ZE_INTEL_NPU_PLATFORM_OVERRIDE=INPU_LNL
//! and friends).
//!
//! Judgment call (ownership/state): the C++ is a mutable singleton whose
//! osi* methods are non-const; in Rust the OsInterface methods take `&self`,
//! so the mutable state (nullHwInfo, deviceAddress, unique_id) lives in a
//! RefCell. C++ getInstance() (null_interface_imp.cpp:33-37) returns the
//! singleton only when configureNullDevice() succeeds — mirrored by
//! `get_instance()` returning Option<&'static NullOsInterfaceImp>.

#![allow(dead_code)]

use std::os::raw::{c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

use crate::log_e;
use crate::log_w;
use crate::uapi::*;
use crate::vpu::hw_info::*;
use crate::vpu::os_interface::{OsFile, OsInterface, DEV_ACCEL_PATH_};

struct NullState {
    /// null_interface_imp.cpp:39-162 configureNullDevice result.
    null_hw_info: VpuHwInfo,
    /// null_interface_imp.cpp:73
    device_address: u64,
    /// null_interface_imp.cpp:210
    unique_id: u64,
}

pub struct NullOsInterfaceImp {
    state: Mutex<NullState>,
}

impl NullOsInterfaceImp {
    /// null_interface_imp.cpp:33-37 getInstance — the singleton exists only
    /// when configureNullDevice() succeeds.
    pub fn get_instance() -> Option<&'static NullOsInterfaceImp> {
        static INSTANCE: std::sync::OnceLock<Option<NullOsInterfaceImp>> =
            std::sync::OnceLock::new();
        INSTANCE
            .get_or_init(|| {
                let imp = NullOsInterfaceImp {
                    state: Mutex::new(NullState {
                        null_hw_info: VpuHwInfo::default(),
                        device_address: 0,
                        unique_id: 0,
                    }),
                };
                if imp.configure() {
                    Some(imp)
                } else {
                    None
                }
            })
            .as_ref()
    }

    /// null_interface_imp.cpp:39-162 configureNullDevice
    fn configure(&self) -> bool {
        let env = std::env::var("ZE_INTEL_NPU_PLATFORM_OVERRIDE").ok();
        let env = match env {
            Some(e) => e,
            None => return false,
        };

        let mut null_hw_info;
        if env == "INPU_MTL" || env == "METEORLAKE" {
            null_hw_info = get_hw_info_by_device_id(PCI_DEVICE_ID_MTL).unwrap();
            null_hw_info.device_id = PCI_DEVICE_ID_MTL;
            log_w!("MTL({:#x}) null device is set.", null_hw_info.device_id);
        } else if env == "INPU_LNL" || env == "LUNARLAKE" {
            null_hw_info = get_hw_info_by_device_id(PCI_DEVICE_ID_LNL).unwrap();
            null_hw_info.device_id = PCI_DEVICE_ID_LNL;
            log_w!("LNL({:#x}) null device is set.", null_hw_info.device_id);
        } else if env == "INPU_PTL" || env == "PANTHERLAKE" {
            null_hw_info = get_hw_info_by_device_id(PCI_DEVICE_ID_PTL_P).unwrap();
            null_hw_info.device_id = PCI_DEVICE_ID_PTL_P;
            log_w!("PTL({:#x}) null device is set.", null_hw_info.device_id);
        } else if env == "INPU_WCL" || env == "WILDCATLAKE" {
            null_hw_info = get_hw_info_by_device_id(PCI_DEVICE_ID_WCL).unwrap();
            null_hw_info.device_id = PCI_DEVICE_ID_WCL;
            log_w!("WCL({:#x}) null device is set.", null_hw_info.device_id);
        } else if env == "INPU_NVL" || env == "NOVALAKE" {
            null_hw_info = get_hw_info_by_device_id(PCI_DEVICE_ID_NVL).unwrap();
            null_hw_info.device_id = PCI_DEVICE_ID_NVL;
            log_w!("NVL({:#x}) null device is set.", null_hw_info.device_id);
        } else if env == "ARROWLAKE" {
            null_hw_info = get_hw_info_by_device_id(PCI_DEVICE_ID_ARL).unwrap();
            null_hw_info.device_id = PCI_DEVICE_ID_ARL;
            log_w!("ARL({:#x}) null device is set.", null_hw_info.device_id);
        } else {
            log_e!(
                "Null device({}) requested but configured device is not supported.",
                env
            );
            return false;
        }

        // Revision can be provided in formats: oct, dec, hex
        // (null_interface_imp.cpp:75-93).
        if let Ok(rev_string) = std::env::var("ZE_INTEL_NPU_REVISION_OVERRIDE") {
            match parse_c_uint(&rev_string) {
                Some(v) if v <= u16::MAX as u64 => null_hw_info.device_revision = v as u16,
                _ => {
                    log_e!("Null device revision can not be parsed: {}", rev_string);
                    return false;
                }
            }
        }

        // Disabled tile mask can be provided in formats: bin, dec, oct, hex
        // (null_interface_imp.cpp:95-122).
        if let Ok(tiles_mask) = std::env::var("ZE_INTEL_NPU_DISABLED_TILE_OVERRIDE") {
            // In null device each bit in tile config is interpreted as
            // disabled tile (null_interface_imp.cpp:101-107).
            let parsed = if let Some(rest) = tiles_mask.strip_prefix('b') {
                parse_uint_radix(rest, 2)
            } else {
                parse_c_uint(&tiles_mask)
            };
            match parsed {
                Some(v) if v <= u32::MAX as u64 => null_hw_info.tile_config = v as u32,
                _ => {
                    log_e!(
                        "Null device tile configuration can not be parsed: {}",
                        tiles_mask
                    );
                    return false;
                }
            }
        }

        // Tile count can be provided in formats: oct, dec, hex
        // (null_interface_imp.cpp:124-156).
        if let Ok(tiles_count) = std::env::var("ZE_INTEL_NPU_TILE_COUNT_OVERRIDE") {
            let enabled_tiles = match parse_c_uint(&tiles_count) {
                Some(v) => v as usize,
                None => {
                    log_e!(
                        "Null device tile configuration can not be parsed: {}",
                        tiles_count
                    );
                    return false;
                }
            };

            if enabled_tiles == 0 {
                log_e!("Null device configuration disables all tiles.");
                return false;
            }
            let max_tiles = null_hw_info.tile_fuse_mask.count_ones() as usize;
            if enabled_tiles > max_tiles {
                log_e!(
                    "Null device tile count above limit, set: {} supported: {}",
                    enabled_tiles,
                    max_tiles
                );
                return false;
            }
            let disabled_tiles = max_tiles - enabled_tiles;

            // tilesConfig represents disabled tiles
            if disabled_tiles != 0 {
                null_hw_info.tile_config = (1u32 << disabled_tiles) - 1;
            }
        }

        {
            let mut st = self.state.lock().unwrap();
            st.null_hw_info = null_hw_info;
            st.device_address = 0xc000_0000;
            st.unique_id = 0;
        }
        true
    }

    /// null_interface_imp.cpp:186-227 getParamValue — mutates the param
    /// value in place; -1 + errno=EINVAL on unsupported param.
    fn get_param_value(&self, p: &mut DrmIvpuParam) -> c_int {
        let mut st = self.state.lock().unwrap();
        match p.param {
            DRM_IVPU_PARAM_DEVICE_ID => p.value = st.null_hw_info.device_id as u64,
            DRM_IVPU_PARAM_DEVICE_REVISION => p.value = st.null_hw_info.device_revision as u64,
            DRM_IVPU_PARAM_CORE_CLOCK_RATE => p.value = 0,
            DRM_IVPU_PARAM_NUM_CONTEXTS => p.value = 64,
            DRM_IVPU_PARAM_CAPABILITIES => {
                if p.index == DRM_IVPU_CAP_METRIC_STREAMER {
                    p.value = 0;
                } else if p.index == DRM_IVPU_CAP_DMA_MEMORY_RANGE {
                    p.value = 1;
                } else {
                    p.value = 0;
                }
            }
            DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID => {
                p.value = st.unique_id;
                st.unique_id += 1;
            }
            DRM_IVPU_PARAM_FW_API_VERSION => {
                if p.index == st.null_hw_info.fw_mapped_inference_index {
                    p.value = st.null_hw_info.fw_mapped_inference_version;
                }
            }
            DRM_IVPU_PARAM_PLATFORM_TYPE => p.value = 0, /* silicon */
            DRM_IVPU_PARAM_TILE_CONFIG => p.value = st.null_hw_info.tile_config as u64,
            _ => {
                drop(st);
                set_errno(libc::EINVAL);
                return -1;
            }
        }
        0
    }
}

impl OsInterface for NullOsInterfaceImp {
    // null_interface_imp.cpp:164-176 osiOpen — only DEV_ACCEL_PATH(0), then
    // /dev/null.
    fn osi_open(&self, pathname: &str, _flags: c_int, _mode: libc::mode_t) -> c_int {
        let expected = format!("{}0", DEV_ACCEL_PATH_);
        if expected != pathname {
            return -1;
        }

        let fd = unsafe {
            libc::open(
                b"/dev/null\0".as_ptr() as *const std::os::raw::c_char,
                libc::O_RDWR,
            )
        };
        if fd == -1 {
            return -1;
        }
        fd
    }

    // null_interface_imp.cpp:178-180
    fn osi_close(&self, fd: c_int) -> c_int {
        unsafe { libc::close(fd) }
    }

    // null_interface_imp.cpp:182-184
    fn osi_fcntl(&self, _fd: c_int, _cmd: c_int) -> c_int {
        0
    }

    // null_interface_imp.cpp:229-283 osiIoctl
    fn osi_ioctl(&self, _fd: c_int, request: c_uint, arg: *mut c_void) -> c_int {
        if arg.is_null() {
            set_errno(libc::EINVAL);
            return -1;
        }

        let request = request as u64;
        if request == IOCTL_DRM_VERSION {
            let uapi_version = arg as *mut DrmVersion;
            unsafe {
                (*uapi_version).version_major = 1;
                (*uapi_version).version_minor = 0;
                let name_len = (*uapi_version).name_len;
                if name_len < "intel_npu".len() {
                    (*uapi_version).name_len = "intel_npu".len();
                } else {
                    // strncpy(name, "intel_npu", name_len): copies exactly
                    // name_len bytes, NUL-padded.
                    let src = b"intel_npu\0";
                    for i in 0..name_len {
                        (*(*uapi_version).name.add(i)) =
                            *src.get(i).unwrap_or(&0) as std::os::raw::c_char;
                    }
                }
            }
        } else if request == IOCTL_IVPU_GET_PARAM {
            return self.get_param_value(unsafe { &mut *(arg as *mut DrmIvpuParam) });
        } else if request == IOCTL_IVPU_BO_CREATE {
            let bo_create = unsafe { &mut *(arg as *mut DrmIvpuBoCreate) };
            let mut st = self.state.lock().unwrap();
            bo_create.vpu_addr = st.device_address;
            let page_size = self.osi_get_system_page_size();
            st.device_address += align_up(bo_create.size, page_size);
        } else if request == IOCTL_IVPU_BO_INFO {
            let bo_info = unsafe { &mut *(arg as *mut DrmIvpuBoInfo) };
            bo_info.mmap_offset = 100;
        } else if request == IOCTL_IVPU_BO_WAIT {
            let bo_wait = unsafe { &mut *(arg as *mut DrmIvpuBoWait) };
            bo_wait.job_status = DRM_IVPU_JOB_STATUS_SUCCESS;
        } else if request == IOCTL_IVPU_SET_PARAM
            || request == IOCTL_IVPU_SUBMIT
            || request == IOCTL_IVPU_METRIC_STREAMER_START
            || request == IOCTL_IVPU_METRIC_STREAMER_STOP
            || request == IOCTL_IVPU_METRIC_STREAMER_GET_DATA
            || request == IOCTL_IVPU_METRIC_STREAMER_GET_INFO
            || request == IOCTL_DRM_GEM_CLOSE
            || request == IOCTL_DRM_PRIME_HANDLE_TO_FD
            || request == IOCTL_DRM_PRIME_FD_TO_HANDLE
        {
            // no-op success (null_interface_imp.cpp:268-277)
        } else {
            set_errno(libc::EINVAL);
            return -1;
        }
        0
    }

    // null_interface_imp.cpp:285-287
    fn osi_get_system_page_size(&self) -> usize {
        4096
    }

    // null_interface_imp.cpp:289-291
    fn osi_read_file(&self, _path: &Path, _max_read_size: usize) -> String {
        String::new()
    }

    // null_interface_imp.cpp:293-300
    fn osi_mmap(
        &self,
        _addr: *mut c_void,
        size: usize,
        _prot: c_int,
        _flags: c_int,
        _fd: c_int,
        _offset: libc::off_t,
    ) -> *mut c_void {
        let mut ptr: *mut c_void = ptr::null_mut();
        let page_size = self.osi_get_system_page_size();
        let ret = unsafe { libc::posix_memalign(&mut ptr, page_size, size) };
        if ret != 0 {
            return ptr::null_mut();
        }
        ptr
    }

    // null_interface_imp.cpp:302-305
    fn osi_munmap(&self, addr: *mut c_void, _size: usize) -> c_int {
        unsafe { libc::free(addr) };
        0
    }

    // null_interface_imp.cpp:307-309
    fn osi_create_directories(&self, _path: &Path) -> bool {
        false
    }

    // null_interface_imp.cpp:311-314
    fn osi_open_with_exclusive_lock(
        &self,
        _path: &Path,
        _write_access: bool,
    ) -> Option<Box<dyn OsFile>> {
        None
    }

    // null_interface_imp.cpp:316-319
    fn osi_open_with_shared_lock(
        &self,
        _path: &Path,
        _write_access: bool,
    ) -> Option<Box<dyn OsFile>> {
        None
    }

    // null_interface_imp.cpp:321-324
    fn osi_scan_dir(&self, _path: &Path, _f: &mut dyn FnMut(&str, &libc::stat)) {}

    // null_interface_imp.cpp:326-328
    fn osi_file_remove(&self, _path: &Path) -> bool {
        true
    }
}

/// ALIGN(x, y) from umd_common.hpp (round up).
fn align_up(v: u64, align: usize) -> u64 {
    if align == 0 {
        return v;
    }
    v.div_ceil(align as u64) * align as u64
}

/// std::stoul(s, &charsParsed, 0) with the whole-string check.
fn parse_c_uint(s: &str) -> Option<u64> {
    let t = s.trim_start();
    let t = t.strip_prefix('+').unwrap_or(t);
    let (radix, digits) = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        (16, h)
    } else if t.len() > 1 && t.starts_with('0') {
        (8, &t[1..])
    } else {
        (10, t)
    };
    parse_uint_radix(digits, radix)
}

fn parse_uint_radix(s: &str, radix: u32) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    let mut val: u64 = 0;
    for c in s.chars() {
        let d = c.to_digit(radix)?;
        val = val.checked_mul(radix as u64)?.checked_add(d as u64)?;
    }
    Some(val)
}

fn set_errno(v: i32) {
    // errno is thread-local in libc; the only portable Rust setter is
    // writing through libc::__errno_location.
    unsafe {
        *libc::__errno_location() = v;
    }
}
