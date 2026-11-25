//! Device-level access to the intel_vpu kernel driver over /dev/accel.
//!
//! Translated from linux-npu-driver/validation/test-app-lib/drm_helpers.cpp
//! (device scan + driver-name check) and validation/kmd-test/kmd_test.cpp
//! KmdContext (get_param/bo_create/bo_info/create_cmdq/submit/wait,
//! lines 90-260).

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;

use crate::uapi::*;

pub const ACCEL_MAX_MINORS: u32 = 64;

/// FW API version as returned by DRM_IVPU_PARAM_FW_API_VERSION (kmd_test.h:167-175).
#[derive(Debug, Clone, Copy)]
pub struct FwApiVersion {
    pub minor: u16,
    pub major: u16,
}

pub struct Device {
    file: File,
    pub minor: u32,
    pub driver_name: String,
    pub driver_version: (i32, i32),
}

fn ioctl_arg<T>(fd: i32, req: u64, arg: &mut T) -> io::Result<()> {
    let ret = unsafe { libc::ioctl(fd, req, arg as *mut T as *mut libc::c_void) };
    if ret < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

impl Device {
    /// Scan /dev/accel/accel0..63 and open the first intel_vpu/intel_npu device
    /// (drm_helpers.cpp:113-134 find_minor/open_intel_vpu).
    pub fn open(instance: u32) -> io::Result<Device> {
        let mut instance = instance;
        for minor in 0..ACCEL_MAX_MINORS {
            let path = format!("/dev/accel/accel{minor}");
            let Ok(file) = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_CLOEXEC)
                .open(&path)
            else {
                continue;
            };
            let mut version = DrmVersion {
                version_major: 0,
                version_minor: 0,
                version_patchlevel: 0,
                name_len: 0,
                name: std::ptr::null_mut(),
                date_len: 0,
                date: std::ptr::null_mut(),
                desc_len: 0,
                desc: std::ptr::null_mut(),
            };
            if ioctl_arg(file.as_raw_fd(), IOCTL_DRM_VERSION, &mut version).is_err() {
                continue;
            }
            // Single-pass name read: 63 bytes is plenty for "intel_vpu"/"intel_npu".
            let mut name = [0u8; 64];
            version.name_len = name.len() as usize - 1;
            version.name = name.as_mut_ptr() as *mut _;
            if ioctl_arg(file.as_raw_fd(), IOCTL_DRM_VERSION, &mut version).is_err() {
                continue;
            }
            let len = name.iter().position(|&b| b == 0).unwrap_or(name.len());
            let name_str = String::from_utf8_lossy(&name[..len]).into_owned();
            if name_str == "intel_vpu" || name_str == "intel_npu" {
                if instance == 0 {
                    return Ok(Device {
                        driver_version: (version.version_major, version.version_minor),
                        driver_name: name_str,
                        file,
                        minor,
                    });
                }
                instance -= 1;
            }
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no intel_vpu/intel_npu accel device found",
        ))
    }

    pub fn fd(&self) -> i32 {
        self.file.as_raw_fd()
    }

    pub fn ioctl<T>(&self, req: u64, arg: &mut T) -> io::Result<()> {
        ioctl_arg(self.fd(), req, arg)
    }

    /// KmdContext::get_param (kmd_test.cpp:90).
    pub fn get_param(&self, param: u32, index: u32) -> io::Result<u64> {
        let mut args = DrmIvpuParam {
            param,
            index,
            value: 0,
        };
        self.ioctl(IOCTL_IVPU_GET_PARAM, &mut args)?;
        Ok(args.value)
    }

    pub fn try_get_param(&self, param: u32, index: u32) -> Option<u64> {
        self.get_param(param, index).ok()
    }

    /// KmdTest::get_fw_api_version (kmd_test.cpp:533-543).
    pub fn fw_api_version(&self, index: u32) -> io::Result<FwApiVersion> {
        let raw = self.get_param(DRM_IVPU_PARAM_FW_API_VERSION, index)?;
        Ok(FwApiVersion {
            minor: (raw & 0xffff) as u16,
            major: ((raw >> 16) & 0xffff) as u16,
        })
    }

    /// KmdContext::bo_create (kmd_test.cpp:111).
    pub fn bo_create(&self, size: u64, flags: u32) -> io::Result<(u32, u64)> {
        let mut args = DrmIvpuBoCreate {
            size,
            flags,
            handle: 0,
            vpu_addr: 0,
        };
        self.ioctl(IOCTL_IVPU_BO_CREATE, &mut args)?;
        if args.handle == 0 {
            return Err(io::Error::other("KMD returned handle 0"));
        }
        Ok((args.handle, args.vpu_addr))
    }

    /// KmdContext::bo_info (kmd_test.cpp via MemoryBuffer::init_info, :1168-1184).
    pub fn bo_info(&self, handle: u32) -> io::Result<DrmIvpuBoInfo> {
        let mut args = DrmIvpuBoInfo {
            handle,
            flags: 0,
            vpu_addr: 0,
            mmap_offset: 0,
            size: 0,
        };
        self.ioctl(IOCTL_IVPU_BO_INFO, &mut args)?;
        Ok(args)
    }

    /// KmdContext::create_cmdq (kmd_test.cpp:215).
    pub fn create_cmdq(&self, priority: u32, flags: u32) -> io::Result<u32> {
        let mut args = DrmIvpuCmdqCreate {
            cmdq_id: 0,
            priority,
            flags,
        };
        self.ioctl(IOCTL_IVPU_CMDQ_CREATE, &mut args)?;
        Ok(args.cmdq_id)
    }

    pub fn destroy_cmdq(&self, cmdq_id: u32) -> io::Result<()> {
        let mut args = DrmIvpuCmdqDestroy { cmdq_id };
        self.ioctl(IOCTL_IVPU_CMDQ_DESTROY, &mut args)
    }

    /// CmdBuffer::submit / prepare_params (kmd_test.cpp:1534-1559).
    pub fn submit(
        &self,
        handles: &[u32],
        engine: u32,
        commands_offset: u32,
        priority: u32,
    ) -> io::Result<()> {
        let mut args = DrmIvpuSubmit {
            buffers_ptr: handles.as_ptr() as u64,
            buffer_count: handles.len() as u32,
            engine,
            flags: 0,
            commands_offset,
            priority,
            reserved: 0,
        };
        self.ioctl(IOCTL_IVPU_SUBMIT, &mut args)
    }

    /// CmdBuffer::cmdq_submit / prepare_cmdq_params (kmd_test.cpp:1581-1599).
    pub fn cmdq_submit(
        &self,
        handles: &[u32],
        cmdq_id: u32,
        commands_offset: u32,
        preempt_buffer_index: u32,
    ) -> io::Result<()> {
        let mut args = DrmIvpuCmdqSubmit {
            buffers_ptr: handles.as_ptr() as u64,
            buffer_count: handles.len() as u32,
            cmdq_id,
            flags: 0,
            commands_offset,
            preempt_buffer_index,
            reserved: 0,
        };
        self.ioctl(IOCTL_IVPU_CMDQ_SUBMIT, &mut args)
    }

    /// CmdBuffer::wait (kmd_test.cpp:1601-1618). Returns the job status on
    /// completion; the absolute timeout is in nanoseconds on CLOCK_MONOTONIC.
    pub fn bo_wait(&self, handle: u32, timeout_ns: i64) -> io::Result<u32> {
        let mut args = DrmIvpuBoWait {
            handle,
            flags: 0,
            timeout_ns,
            job_status: u32::MAX,
            pad: 0,
        };
        self.ioctl(IOCTL_IVPU_BO_WAIT, &mut args)?;
        Ok(args.job_status)
    }

    /// CLOCK_MONOTONIC in ns (drm::time_ns()).
    pub fn monotonic_ns() -> i64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec * 1_000_000_000 + ts.tv_nsec
    }

    /// True when DRM_IVPU_CAP_MANAGE_CMDQ is set (CmdQueue::detect_capabilities,
    /// kmd_test.cpp:1641-1654) — the explicit command-queue path, default on 40xx.
    pub fn has_managed_cmdq(&self) -> bool {
        self.try_get_param(DRM_IVPU_PARAM_CAPABILITIES, DRM_IVPU_CAP_MANAGE_CMDQ)
            .map(|v| v != 0)
            .unwrap_or(false)
    }
}
