//! Stage 2 of the zeolite translation plan: the VPU command layer
//! (command, command_buffer, job), translated 1:1 from
//! linux-npu-driver/umd/vpu_driver/source/command/* (everything except the
//! perfetto/iobuf plumbing of command_buffer_trace.cpp, whose formatters are
//! translated with VPUCommandBuffer).
//!
//! TRAIT BOUNDARIES (Stage 3/4 wire the real implementations):
//! - `VpuDeviceContext` — the C++ VPUDeviceContext (Stage 3) is passed as a
//!   raw pointer through the whole command layer (command.cpp:24-45,
//!   command_buffer.cpp:35-115, job.cpp:20). Here it is the trait below with
//!   exactly the methods the command layer calls; Stage 3's concrete
//!   VPUDeviceContext implements it.
//! - `ElfParser` / `GraphProfilingQuery` (inference_execute.rs) — the C++
//!   holds shared_ptr<L0::ElfParser> and L0::GraphProfilingQuery* from the
//!   Level-Zero layer (inference_execute.hpp:28-30, 38-48).

#![allow(dead_code)]

pub mod barrier_command;
pub mod command;
pub mod command_buffer;
pub mod copy_command;
pub mod event_command;
pub mod fill_command;
pub mod inference_execute;
pub mod job;
pub mod nop_command;
pub mod query_command;
pub mod ts_command;

use std::collections::HashSet;
use std::os::raw::c_void;
use std::sync::Arc;

use crate::fw::VpuCmdHeader;
use crate::uapi::DRM_IVPU_BO_DMA_MEM;
use crate::vpu::buffer_object::{BoType, Location, VpuBufferObject};
pub use crate::vpu::command::command::{Command, VpuDescriptor};
use crate::vpu::driver_api::VpuDriverApi;
use crate::vpu::hw_info::VpuHwInfo;

/// umd_common.hpp:75 `using ArgumentStrides = std::array<uint32_t,
/// elf::DeviceBufferMaxStrides>;` — DeviceBufferMaxStrides = 5
/// (device_buffer.hpp:23).
pub const DEVICE_BUFFER_MAX_STRIDES: usize = 5;

/// umd_common.hpp:72-74 getFwDataCacheAlign — align up to the FW cache line.
pub fn get_fw_data_cache_align(a: usize) -> usize {
    a.div_ceil(64) * 64
}

/// VPUDeviceContext trait boundary — the subset of
/// vpu_device_context.{hpp,cpp} the command layer calls. Citations are on
/// each method; Stage 3's VpuDeviceContext implements this trait.
pub trait VpuDeviceContext {
    /// vpu_device_context.cpp:146-170 findBufferObject — greater-ordered map
    /// lookup (tracked buffers).
    fn find_buffer_object(&self, ptr: *const c_void) -> Option<Arc<VpuBufferObject>>;

    /// vpu_device_context.cpp:284-294 getCopyCommandDescriptor.
    fn get_copy_command_descriptor(
        &self,
        src_addr: u64,
        dst_addr: u64,
        size: usize,
        desc: &mut VpuDescriptor,
    ) -> bool;

    /// vpu_device_context.cpp:296-303 printCopyDescriptor.
    fn print_copy_descriptor(&self, desc: *mut c_void, cmd: *mut VpuCmdHeader);

    /// vpu_device_context.cpp:172-193 createUntrackedBufferObject.
    fn create_untracked_buffer_object(
        &self,
        size: usize,
        range: BoType,
    ) -> Option<Arc<VpuBufferObject>>;

    /// vpu_device_context.hpp:110 getDeviceCapabilities.
    fn get_device_capabilities(&self) -> VpuHwInfo;

    /// vpu_device_context.hpp:122 getExtraDmaDescriptorSize.
    fn get_extra_dma_descriptor_size(&self) -> u32;

    /// vpu_device_context.hpp:236-239 getResidentSet.
    fn get_resident_set(&self) -> HashSet<u32>;

    /// vpu_device_context.hpp:180-182 scratchCacheAcquire.
    fn scratch_cache_acquire(&self, size: usize, ty: BoType) -> Option<Arc<VpuBufferObject>>;

    /// vpu_device_context.hpp:109 getDriverApi.
    fn get_driver_api(&self) -> &Arc<VpuDriverApi>;

    /// vpu_device_context.cpp:34-54 getCpuTscFreqMHz — static in C++; a
    /// method here so it can ride the trait object.
    fn get_cpu_tsc_freq_mhz(&self) -> u32;
}

/// Shared slice-of-commands type used where the C++ passes
/// vector<shared_ptr<VPUCommand>>::iterator pairs
/// (command_buffer.hpp:34-51, job.hpp:95-101).
pub type CommandSlice<'a> = &'a [Arc<dyn Command>];

/// vpu_device_context.cpp:172-193 createUntrackedBufferObject body — shared
/// by the real context (Stage 3) and test/driver-api contexts: without the
/// DMA memory range capability, DMA ranges degrade to SHAVE ranges.
pub fn create_untracked_bo(
    drv_api: &Arc<VpuDriverApi>,
    hw_info: &VpuHwInfo,
    size: usize,
    mut range: BoType,
) -> Option<Arc<VpuBufferObject>> {
    if size == 0 {
        crate::log_e!("Invalid size - {}", size);
        return None;
    }

    if !hw_info.dma_memory_range_capability && (range.bits() & DRM_IVPU_BO_DMA_MEM) != 0 {
        range = VpuBufferObject::convert_dma_to_shave_range(range);
    }

    let bo = VpuBufferObject::create(drv_api, Location::Internal, range, size);
    if bo.is_none() {
        crate::log_e!(
            "Failed to allocate shared memory, size = {}, type = {}",
            size,
            range.bits()
        );
    }
    bo
}

/// In-process test support: a fake OsInterface whose ioctls "succeed" and
/// whose mmap returns real malloc'd memory, so VpuBufferObject::create works
/// without a device (the same construction path the hardware takes).
#[cfg(test)]
pub(crate) mod test_util {
    use super::*;
    pub use crate::vpu::command::command::VpuDescriptor;
    use crate::vpu::os_interface::{OsFile, OsInterface};
    use std::collections::HashSet;
    use std::path::Path;
    use std::sync::Mutex;

    pub struct FakeOsInterface {
        /// handle -> (vpu_addr, size) handed out by the fake BO_CREATE /
        /// BO_INFO ioctls (the real KMD assigns these).
        bos: std::sync::Mutex<std::collections::HashMap<u32, (u64, u64)>>,
        next_addr: std::sync::atomic::AtomicU64,
        next_handle: std::sync::atomic::AtomicU32,
    }

    impl FakeOsInterface {
        pub fn new() -> FakeOsInterface {
            FakeOsInterface {
                bos: std::sync::Mutex::new(std::collections::HashMap::new()),
                next_addr: std::sync::atomic::AtomicU64::new(0x1000_0000),
                next_handle: std::sync::atomic::AtomicU32::new(1),
            }
        }
    }

    impl Default for FakeOsInterface {
        fn default() -> Self {
            Self::new()
        }
    }

    impl OsInterface for FakeOsInterface {
        fn osi_open(
            &self,
            _pathname: &str,
            _flags: std::os::raw::c_int,
            _mode: libc::mode_t,
        ) -> std::os::raw::c_int {
            42
        }
        fn osi_close(&self, _fd: std::os::raw::c_int) -> std::os::raw::c_int {
            0
        }
        fn osi_fcntl(
            &self,
            _fd: std::os::raw::c_int,
            _cmd: std::os::raw::c_int,
        ) -> std::os::raw::c_int {
            0
        }
        fn osi_ioctl(
            &self,
            _fd: std::os::raw::c_int,
            request: std::os::raw::c_uint,
            arg: *mut c_void,
        ) -> std::os::raw::c_int {
            use crate::uapi::*;
            if request as u64 == IOCTL_IVPU_BO_CREATE {
                let args = unsafe { &mut *(arg as *mut DrmIvpuBoCreate) };
                args.handle = self
                    .next_handle
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let addr = self
                    .next_addr
                    .fetch_add(0x10_0000, std::sync::atomic::Ordering::Relaxed);
                self.bos
                    .lock()
                    .unwrap()
                    .insert(args.handle, (addr, args.size));
                args.vpu_addr = addr;
            } else if request as u64 == IOCTL_IVPU_BO_INFO {
                let args = unsafe { &mut *(arg as *mut DrmIvpuBoInfo) };
                if let Some(&(addr, size)) = self.bos.lock().unwrap().get(&args.handle) {
                    args.vpu_addr = addr;
                    args.size = size;
                    args.mmap_offset = 0xdead_0000 + addr;
                    args.flags = 0;
                }
            }
            0
        }
        fn osi_get_system_page_size(&self) -> usize {
            4096
        }
        fn osi_mmap(
            &self,
            _addr: *mut c_void,
            size: usize,
            _prot: std::os::raw::c_int,
            _flags: std::os::raw::c_int,
            _fd: std::os::raw::c_int,
            _offset: libc::off_t,
        ) -> *mut c_void {
            unsafe { libc::malloc(size) as *mut c_void }
        }
        fn osi_munmap(&self, _addr: *mut c_void, _size: usize) -> std::os::raw::c_int {
            // The pointer came from malloc; the real munmap would fail with
            // EINVAL, which the BO dtor only logs. Report success and let
            // the allocation leak for the life of the test binary.
            0
        }
        fn osi_read_file(&self, _path: &Path, _max_read_size: usize) -> String {
            String::new()
        }
        fn osi_create_directories(&self, _path: &Path) -> bool {
            false
        }
        fn osi_open_with_exclusive_lock(
            &self,
            _path: &Path,
            _write_access: bool,
        ) -> Option<Box<dyn OsFile>> {
            None
        }
        fn osi_open_with_shared_lock(
            &self,
            _path: &Path,
            _write_access: bool,
        ) -> Option<Box<dyn OsFile>> {
            None
        }
        fn osi_scan_dir(&self, _path: &Path, _f: &mut dyn FnMut(&str, &libc::stat)) {}
        fn osi_file_remove(&self, _path: &Path) -> bool {
            false
        }
    }

    /// One shared fake OS interface across all fake driver apis (the C++
    /// context owns a single driver api; per-instance fakes would hand out
    /// colliding BO handles).
    fn fake_osi() -> Arc<FakeOsInterface> {
        static S: std::sync::OnceLock<Arc<FakeOsInterface>> = std::sync::OnceLock::new();
        S.get_or_init(|| Arc::new(FakeOsInterface::new())).clone()
    }

    pub fn fake_drv_api() -> Arc<VpuDriverApi> {
        VpuDriverApi::open_driver_api("/dev/accel/accel0".to_string(), fake_osi())
            .expect("fake driver api open failed")
    }

    /// A real VpuBufferObject over malloc'd memory with a fake (always
    /// succeeding) driver api — no device needed.
    pub fn make_bo(size: usize) -> Arc<VpuBufferObject> {
        VpuBufferObject::create(&fake_drv_api(), Location::Internal, BoType::CACHED_FW, size)
            .expect("fake BO creation failed")
    }

    /// TestContext: VpuDeviceContext over the fake driver api + the 40xx
    /// HwInfo table (so getCopyCommandDescriptor works — it is pure
    /// arithmetic).
    pub struct TestContext {
        pub drv_api: Arc<VpuDriverApi>,
        pub hw_info: VpuHwInfo,
        pub resident: Mutex<HashSet<u32>>,
    }

    impl TestContext {
        pub fn new() -> Arc<TestContext> {
            let mut hw_info = crate::vpu::hw::get_hw_info40xx();
            // initializeCaps (vpu_device.cpp:250-252) fills the FW api
            // versions from the device; mirror a 4.15 JSM cmd api so the
            // NOP-vs-BARRIER selection (nop_command.cpp:21) behaves like
            // real hardware.
            hw_info.fw_jsm_cmd_api_version = (4 << 16) | 15;
            Arc::new(TestContext {
                drv_api: fake_drv_api(),
                hw_info,
                resident: Mutex::new(HashSet::new()),
            })
        }
    }

    impl VpuDeviceContext for TestContext {
        fn find_buffer_object(&self, _ptr: *const c_void) -> Option<Arc<VpuBufferObject>> {
            None
        }
        fn get_copy_command_descriptor(
            &self,
            src: u64,
            dst: u64,
            size: usize,
            desc: &mut VpuDescriptor,
        ) -> bool {
            match self.hw_info.get_copy_command {
                Some(f) => f(src, dst, size, desc),
                None => {
                    crate::log_e!("Failed to get copy descriptor");
                    false
                }
            }
        }
        fn print_copy_descriptor(&self, desc: *mut c_void, cmd: *mut crate::fw::VpuCmdHeader) {
            if let Some(f) = self.hw_info.print_copy_descriptor {
                f(desc, cmd);
            } else {
                crate::log_w!("Failed to print copy descriptor");
            }
        }
        fn create_untracked_buffer_object(
            &self,
            size: usize,
            range: BoType,
        ) -> Option<Arc<VpuBufferObject>> {
            create_untracked_bo(&self.drv_api, &self.hw_info, size, range)
        }
        fn get_device_capabilities(&self) -> VpuHwInfo {
            self.hw_info.clone()
        }
        fn get_extra_dma_descriptor_size(&self) -> u32 {
            self.hw_info.extra_dma_descriptor_size
        }
        fn get_resident_set(&self) -> HashSet<u32> {
            self.resident.lock().unwrap().clone()
        }
        fn scratch_cache_acquire(&self, _size: usize, _ty: BoType) -> Option<Arc<VpuBufferObject>> {
            None
        }
        fn get_driver_api(&self) -> &Arc<VpuDriverApi> {
            &self.drv_api
        }
        fn get_cpu_tsc_freq_mhz(&self) -> u32 {
            1000
        }
    }
}
