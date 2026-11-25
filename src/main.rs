//! zeolite Phase A spike: pure-Rust submission to the Intel NPU over the
//! intel_vpu kernel driver (/dev/accel), translated from the linux-npu-driver
//! validation/kmd-test suite. No OpenVINO, no Level Zero, no C linked beyond
//! libc.
//!
//!  1. Enumerate the device and dump its params (device id, tiles, FW API).
//!  2. Legacy-submit a batch buffer containing one VPU_CMD_COPY (compute
//!     engine) plus a VPU_CMD_FENCE_SIGNAL; verify the copied bytes and the
//!     fence value written by the NPU.
//!  3. Managed-command-queue submit (CMDQ_CREATE + CMDQ_SUBMIT) of the same
//!     copy, with a dedicated preemption buffer, if the KMD supports it.

// Complete API mirrors intentionally carry unexercised items.
#![allow(dead_code)]

mod bo;
mod cmd;
mod device;
mod elf;
mod elf_parser;
mod fw;
mod loader;
mod uapi;
mod vpu;
mod vpux_hpi;
mod vpux_loader;
mod workload;

use bo::{Bo, BoUsage};
use cmd::CmdBuffer;
use device::Device;
use uapi::*;
use workload::{build_one_dma_blob, DTYPE_U8, OneDmaConfig};

const COPY_SIZE: usize = 4096;
const PATTERN: u8 = 0xCD;
const TIMEOUT_MS: u64 = 60_000;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    match mode {
        "info" => {
            let dev = Device::open(0).expect("failed to open intel_vpu device");
            dump_device_info(&dev);
        }
        "info2" => {
            // Stage-1 gate: the same device dump through the 1:1 translated
            // vpu_driver leaf layer (factory + VPUDevice::init +
            // initializeCaps + fresh VPUDriverApi param reads, exactly the
            // C++ per-call pattern in vpu_device.cpp).
            use std::sync::Arc;
            let osi: Arc<dyn vpu::os_interface::OsInterface> = Arc::new(vpu::os_interface::OsInterfaceImp);
            let mut devices = vpu::device_factory::DeviceFactory::create_devices(osi.clone());
            if devices.is_empty() {
                eprintln!("info2: no VPU device found");
                std::process::exit(1);
            }
            let dev = &mut devices[0];
            println!(
                "  device node    {} (platform {}, arch {:?})",
                "/dev/accel/accel0",
                dev.get_hw_info().platform_name,
                dev.get_hw_info().npu_arch
            );
            dump_device_info_vpu(dev);
        }
        "copy" => {
            let dev = Device::open(0).expect("failed to open intel_vpu device");
            let ok = legacy_copy_and_fence(&dev);
            let ok2 = managed_cmdq_copy(&dev);
            println!("copy: legacy={} cmdq={}", ok_str(ok), ok_str(ok2));
            if !ok {
                std::process::exit(1);
            }
        }
        "copy2" => {
            // Stage-2 gate (rewired in Stage 3 onto the real context and
            // VPUDeviceQueueLegacy): the Phase A copy+fence test through the
            // 1:1 translated command layer (VPUJob -> VPUCommandBuffer ->
            // VPUCopyCommand + VPUEventSignalCommand -> closeCommands),
            // submitted through the translated legacy queue
            // (vpu_command_queue.cpp:105-138).
            let ok = catch_bool(|| run_copy2(false));
            println!("copy2: {}", ok_str(ok));
            if !ok {
                std::process::exit(1);
            }
        }
        "copy3" => {
            // Stage-3 gate: the Phase A copy+fence test through the real
            // VPUDeviceContext + VPUDeviceQueueManaged (VPUDeviceQueue::
            // create -> cmdq create/submit, L0 submission flow:
            // cmdqueue.cpp:290-333).
            let ok = catch_bool(|| run_copy3(false));
            println!("copy3: {}", ok_str(ok));
            if !ok {
                std::process::exit(1);
            }
        }
        "ctx-dump" => {
            // Stage-3 gate: run the copy3 workload, then print the context's
            // tracked/untracked buffer counts and scratch-cache state.
            let ok = catch_bool(|| run_copy3(true));
            println!("ctx-dump: {}", ok_str(ok));
            if !ok {
                std::process::exit(1);
            }
        }
        "cmdbuf-dump" => {
            // Stage-2 gate: dump the copy2 command buffer and verify the
            // hardware-validated CommandHeader layout.
            let ok = catch_bool(|| run_copy2(true));
            println!("cmdbuf-dump: {}", ok_str(ok));
            if !ok {
                std::process::exit(1);
            }
        }
        "blob" => {
            let path = args
                .get(2)
                .cloned()
                .unwrap_or_else(|| "one-dma.blob".into());
            let blob = build_one_dma_blob(&OneDmaConfig {
                byte_len: COPY_SIZE as u32,
                dtype: DTYPE_U8,
                input_name: "input",
                output_name: "output",
            });
            std::fs::write(&path, &blob).expect("write blob");
            println!("wrote {path} ({} bytes)", blob.len());
        }
        "dump" => {
            let path = args.get(2).cloned().unwrap_or_else(|| "one-dma.blob".into());
            let blob = std::fs::read(&path).expect("read blob");
            dump_blob(&blob);
        }
        "exec" => {
            let path = args
                .get(2)
                .cloned()
                .unwrap_or_else(|| "one-dma.blob".into());
            let blob = std::fs::read(&path).expect("read blob");
            let dev = Device::open(0).expect("failed to open intel_vpu device");
            let ok = run_blob(&dev, &blob);
            println!("run-blob: {}", ok_str(ok));
            if !ok {
                std::process::exit(1);
            }
        }
        "run" => {
            let path = args
                .get(2)
                .cloned()
                .unwrap_or_else(|| "one-dma.blob".into());
            let blob = std::fs::read(&path).expect("read blob");
            let dev = Device::open(0).expect("failed to open intel_vpu device");

            // Gate check with the 1:1 translated HostParsedInference ctor.
            let device_id = dev.get_param(DRM_IVPU_PARAM_DEVICE_ID, 0).unwrap_or(0) as u32;
            let revision = dev.get_param(DRM_IVPU_PARAM_DEVICE_REVISION, 0).unwrap_or(0) as u16;
            let tile_config = dev.get_param(DRM_IVPU_PARAM_TILE_CONFIG, 0).unwrap_or(0);
            // vpu_device.cpp:48-49: the KMD param is a fuse-off mask — invert
            // and mask with the 40xx tile fuse mask (vpu_hw_40xx.cpp: 0x3F).
            let hw_tiles = (!tile_config & 0x3f).count_ones();
            let dd = vpux_hpi::DeviceDescriptor {
                size: std::mem::size_of::<vpux_hpi::DeviceDescriptor>() as u64,
                device_id,
                revision,
                tile_count: hw_tiles,
            };
            let configs = vpux_hpi::HpiConfigs {
                // Driver's compiled-in fw MI version (vpu_nnrt_api_ver.h 11.15.2).
                nn_version: vpux_hpi::Version::new(11, 15, 2),
                arch_kind: vpux_hpi::arch_from_device_id(device_id),
            };
            println!(
                "translated gates: device_id 0x{device_id:x} arch {:?} tiles {} (cfg 0x{tile_config:x})",
                configs.arch_kind, dd.tile_count
            );
            match vpux_hpi::HostParsedInference::new(&dev, &blob, configs, Some(&dd)) {
                Ok(mut hpi) => {
                    println!("translated gates: ctor PASS");
                    match hpi.load() {
                        Ok(()) => println!(
                            "translated load: PASS, parsed inference at {:?}, {} allocated buffers",
                            hpi.get_parsed_inference().ok(),
                            hpi.get_allocated_buffers().len()
                        ),
                        Err(e) => println!("translated load: FAIL {e}"),
                    }
                }
                Err(e) => println!("translated gates: ctor FAIL {e}"),
            }

            // Full 1:1 VPUXLoader with a device-backed BufferManager — the
            // exact section-dispatch/relocation path the real driver runs.
            full_loader_check(&dev, &blob);

            let ok = run_blob(&dev, &blob);
            println!("run-blob: {}", ok_str(ok));
            if !ok {
                std::process::exit(1);
            }
        }
        _ => {
            let dev = Device::open(0).expect("failed to open intel_vpu device");
            println!(
                "opened /dev/accel/accel{} (driver {}, version {}.{})",
                dev.minor, dev.driver_name, dev.driver_version.0, dev.driver_version.1
            );
            dump_device_info(&dev);

            let fence_ok = legacy_copy_and_fence(&dev);
            println!("legacy submit (DRM_IOCTL_IVPU_SUBMIT): {}", ok_str(fence_ok));

            let cmdq_ok = managed_cmdq_copy(&dev);
            println!("managed cmdq submit (CMDQ_SUBMIT):     {}", ok_str(cmdq_ok));

            let blob = build_one_dma_blob(&OneDmaConfig {
                byte_len: COPY_SIZE as u32,
                dtype: DTYPE_U8,
                input_name: "input",
                output_name: "output",
            });
            let blob_ok = run_blob(&dev, &blob);
            println!("own-emitted blob (INFERENCE_EXECUTE): {}", ok_str(blob_ok));

            if fence_ok && cmdq_ok && blob_ok {
                println!("\nSPIKE PASS: NPU DMA copy + fence + own-blob inference, zero C beyond libc.");
            } else if fence_ok {
                println!("\nSPIKE PARTIAL: see failures above.");
            } else {
                println!("\nSPIKE FAIL");
                std::process::exit(1);
            }
        }
    }
}

fn ok_str(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

/// info2 dump: the same fields as `dump_device_info`, read through the
/// Stage-1 vpu_driver translation (VPUDevice::initializeCaps results plus
/// fresh VPUDriverApi param reads, mirroring vpu_device.cpp:31-78 and the
/// per-call openDriverApi pattern).
fn dump_device_info_vpu(dev: &vpu::device::VpuDevice) {
    use std::sync::Arc;
    let hw = dev.get_hw_info();
    let drv_api = vpu::driver_api::VpuDriverApi::open_driver_api(
        "/dev/accel/accel0".to_string(),
        Arc::new(vpu::os_interface::OsInterfaceImp) as Arc<dyn vpu::os_interface::OsInterface>,
    )
    .expect("open driver api");

    println!(
        "  device_id      0x{:04x} ({})",
        hw.device_id,
        if hw.device_id == 0x643e { "Lunar Lake NPU 4000" } else { "unknown" }
    );
    println!("  revision       {}", hw.device_revision);
    println!("  core clock     {} MHz", hw.core_clock_rate / 1_000_000);
    println!(
        "  context id     {} / {} contexts",
        drv_api
            .get_device_param_or_default(DRM_IVPU_PARAM_CONTEXT_ID, 0, 0),
        hw.max_hardware_contexts
    );
    let tile_config = drv_api.get_device_param_or_default(DRM_IVPU_PARAM_TILE_CONFIG, 0, 0) as u32;
    println!(
        "  tile config    raw 0x{tile_config:x} -> {} tiles enabled (fuse-off mask inverted, vpu_device.cpp:48)",
        hw.tile_config.count_ones()
    );
    println!(
        "  sku            {}",
        drv_api.get_device_param_or_default(DRM_IVPU_PARAM_SKU, 0, 0)
    );
    println!(
        "  capabilities   metric_streamer={} dma_range={} manage_cmdq={} cmdq_priority={} userptr={} prime={}",
        hw.metric_streamer_capability,
        hw.dma_memory_range_capability,
        hw.cmd_queue_creation_capability,
        hw.cmd_queue_set_priority_capability,
        hw.user_ptr_capability,
        hw.prime_buffers_capability
    );
    println!("  preempt buf    {} bytes", hw.fw_preempt_buf_size);
    for idx in 0..4u32 {
        println!("  fw api[{idx}]       {}", drv_api.get_fw_component_version(idx));
    }
    println!(
        "  fw versions    jsm={} jsm_cmd={} mapped_inference={}",
        dev.jsm_api_version, dev.jsm_cmd_api_version, dev.mapped_inference_version
    );
}

fn dump_device_info(dev: &Device) {
    let device_id = dev.get_param(DRM_IVPU_PARAM_DEVICE_ID, 0).unwrap_or(0);
    let tile_config = dev.get_param(DRM_IVPU_PARAM_TILE_CONFIG, 0).unwrap_or(0);
    let caps = dev.get_param(DRM_IVPU_PARAM_CAPABILITIES, 0).unwrap_or(0);

    println!(
        "  device_id      0x{device_id:04x} ({})",
        if device_id == 0x643e { "Lunar Lake NPU 4000" } else { "unknown" }
    );
    println!(
        "  revision       {}",
        dev.get_param(DRM_IVPU_PARAM_DEVICE_REVISION, 0).unwrap_or(0)
    );
    println!(
        "  core clock     {} MHz",
        dev.get_param(DRM_IVPU_PARAM_CORE_CLOCK_RATE, 0).unwrap_or(0) / 1_000_000
    );
    println!(
        "  context id     {} / {} contexts",
        dev.get_param(DRM_IVPU_PARAM_CONTEXT_ID, 0).unwrap_or(0),
        dev.get_param(DRM_IVPU_PARAM_NUM_CONTEXTS, 0).unwrap_or(0)
    );
    println!(
        "  tile config    raw 0x{tile_config:x} -> {hw_tiles} tiles enabled (fuse-off mask inverted, vpu_device.cpp:48)",
        hw_tiles = (!tile_config & 0x3f).count_ones()
    );
    println!("  sku            {}", dev.get_param(DRM_IVPU_PARAM_SKU, 0).unwrap_or(0));
    println!("  capabilities   0x{caps:x} (MANAGE_CMDQ={})", dev.has_managed_cmdq());
    println!(
        "  preempt buf    {} bytes",
        dev.get_param(DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE, 0).unwrap_or(0)
    );
    for idx in 0..4 {
        if let Ok(v) = dev.fw_api_version(idx) {
            println!("  fw api[{idx}]       {}.{}", v.major, v.minor);
        }
    }
}

/// test_copy.cpp CopySystem2Local2System / Pattern(VPU_CMD_COPY) + fence:
/// one batch buffer = [header, COPY, FENCE_SIGNAL], submitted on the compute
/// engine via the legacy context ioctl.
fn legacy_copy_and_fence(dev: &Device) -> bool {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut src = Bo::create(dev, COPY_SIZE, BoUsage::InputLow).unwrap();
        let mut dst = Bo::create(dev, COPY_SIZE, BoUsage::OutputLow).unwrap();
        let mut desc = Bo::create(dev, 4096, BoUsage::DescriptorHeap).unwrap();
        let mut fence = Bo::create(dev, 4096, BoUsage::FenceHeap).unwrap();
        let mut cb = CmdBuffer::create(dev, 4096).unwrap();

        src.as_mut_slice()[..COPY_SIZE].fill(PATTERN);
        dst.as_mut_slice()[..COPY_SIZE].fill(0);
        fence.as_mut_slice()[..16].fill(0);

        cb.add_copy_cmd(
            &mut desc, 0, &src, 0, &dst, 0, COPY_SIZE as u32,
        )
        .unwrap();
        cb.add_fence_signal_cmd(&fence, 0, 1);

        let t0 = std::time::Instant::now();
        cb.submit(dev, DRM_IVPU_ENGINE_COMPUTE, DRM_IVPU_JOB_PRIORITY_DEFAULT)
            .expect("IVPU_SUBMIT failed");
        let status = cb.wait(dev, TIMEOUT_MS).expect("BO_WAIT failed");
        let dt = t0.elapsed();
        assert_eq!(status, DRM_IVPU_JOB_STATUS_SUCCESS, "job status {status}");

        assert_eq!(
            &src.as_slice()[..COPY_SIZE],
            &dst.as_slice()[..COPY_SIZE],
            "copy mismatch"
        );
        let fence_val = u64::from_le_bytes(
            fence.as_slice()[..8].try_into().unwrap(),
        );
        assert_eq!(fence_val, 1, "fence not signalled: {fence_val}");
        println!(
            "  copy+fence: {COPY_SIZE} B, {dt:?} end-to-end, fence=0x{fence_val:x}"
        );
        true
    }));
    match result {
        Ok(true) => true,
        Ok(false) | Err(_) => false,
    }
}

/// CmdQueue path (kmd_test.cpp:1620-1726): explicit CMDQ_CREATE +
/// CMDQ_SUBMIT with a dedicated preemption buffer (PREEMPT_LOW), as the UMD
/// does. Uses a fresh command buffer with only the copy.
fn managed_cmdq_copy(dev: &Device) -> bool {
    if !dev.has_managed_cmdq() {
        println!("  (skipped: KMD lacks DRM_IVPU_CAP_MANAGE_CMDQ)");
        return false;
    }
    let preempt_size = dev
        .get_param(DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE, 0)
        .unwrap_or(0) as usize;
    if preempt_size == 0 {
        println!("  (skipped: PREEMPT_BUFFER_SIZE == 0)");
        return false;
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let cmdq_id = dev
            .create_cmdq(DRM_IVPU_JOB_PRIORITY_DEFAULT, 0)
            .expect("CMDQ_CREATE failed");

        let mut src = Bo::create(dev, COPY_SIZE, BoUsage::InputLow).unwrap();
        let mut dst = Bo::create(dev, COPY_SIZE, BoUsage::OutputLow).unwrap();
        let mut desc = Bo::create(dev, 4096, BoUsage::DescriptorHeap).unwrap();
        let preempt = Bo::create(dev, preempt_size, BoUsage::PreemptLow).unwrap();
        let mut cb = CmdBuffer::create(dev, 4096).unwrap();

        src.as_mut_slice()[..COPY_SIZE].fill(PATTERN ^ 0xff);
        dst.as_mut_slice()[..COPY_SIZE].fill(0);

        cb.set_preempt_buffer(&preempt);
        cb.add_copy_cmd(&mut desc, 0, &src, 0, &dst, 0, COPY_SIZE as u32)
            .unwrap();

        cb.cmdq_submit(dev, cmdq_id).expect("CMDQ_SUBMIT failed");
        let status = cb.wait(dev, TIMEOUT_MS).expect("BO_WAIT failed");
        dev.destroy_cmdq(cmdq_id).ok();
        assert_eq!(status, DRM_IVPU_JOB_STATUS_SUCCESS, "job status {status}");
        assert_eq!(&src.as_slice()[..COPY_SIZE], &dst.as_slice()[..COPY_SIZE]);
        true
    }));
    match result {
        Ok(true) => true,
        Ok(false) | Err(_) => false,
    }
}

/// Structured dump of a workload blob: sections, notes, mapped inference,
/// first DMA task, metadata chain.
fn dump_blob(blob: &[u8]) {
    let elf = elf::ElfFile::parse(blob).expect("parse");
    println!("sections ({}):", elf.sections.len());
    for s in &elf.sections {
        println!(
            "  [{:2}] {:28} type 0x{:08x} flags 0x{:x} align {:3} size {}",
            s.index,
            s.name,
            s.shdr.sh_type,
            s.shdr.sh_flags,
            s.shdr.sh_addralign,
            s.data.len()
        );
    }
    for s in elf.sections.iter().filter(|s| s.shdr.sh_type == crate::elf::SHT_NOTE) {
        let v = loader_note_version(&s.data);
        println!(
            "note {}: type 0x{:x} version {:?}",
            s.name,
            u32::from_le_bytes(s.data[8..12].try_into().unwrap()),
            v
        );
    }
    if let Some(mi) = elf.find(".text.mappedInference").or_else(|| {
        elf.sections
            .iter()
            .find(|s| s.name.contains("mapped_inference"))
    }) {
        let d = &mi.data;
        if d.len() >= 1728 {
            println!("mapped inference '{}':", mi.name);
            println!("  api_ver 0x{:x}", u32::from_le_bytes(d[0..4].try_into().unwrap()));
            println!("  logaddr_dma_hwp 0x{:x}", u64::from_le_bytes(d[16..24].try_into().unwrap()));
            let counts: [u32; 9] = std::array::from_fn(|i| u32::from_le_bytes(d[24 + i * 4..28 + i * 4].try_into().unwrap()));
            println!(
                "  task_counts dma_ddr={} dma_cmx={} inv={} var={} range={} invo={} media={}",
                counts[2], counts[3], counts[4], counts[5], counts[6], counts[7], counts[8]
            );
            println!("  task_storage_size {}", u32::from_le_bytes(d[60..64].try_into().unwrap()));
            for tile in 0..6 {
                let base = 64 + tile * 40;
                let addr = u64::from_le_bytes(d[base + 24..base + 32].try_into().unwrap());
                let cnt = u64::from_le_bytes(d[base + 32..base + 40].try_into().unwrap());
                if addr != 0 || cnt != 0 {
                    println!("  dma_tasks_ddr[{tile}] addr 0x{addr:x} count {cnt}");
                }
            }
            let bb = 1544; // barrier_configs
            println!(
                "  barrier_configs addr 0x{:x} count {}",
                u64::from_le_bytes(d[bb + 24..bb + 32].try_into().unwrap()),
                u64::from_le_bytes(d[bb + 32..bb + 40].try_into().unwrap())
            );
            println!(
                "  shv_rt_configs[0..16] {:x?}",
                &d[1584..1600]
            );
        }
    }
    for s in elf.sections.iter().filter(|s| s.name.contains("task.dma") && !s.data.is_empty()) {
        let d = &s.data;
        if d.len() < 224 {
            continue;
        }
        println!("dma task '{}':", s.name);
        println!("  cfg 0x{:016x}", u64::from_le_bytes(d[16..24].try_into().unwrap()));
        println!(
            "  width src {} dst {}",
            u32::from_le_bytes(d[24..28].try_into().unwrap()),
            u32::from_le_bytes(d[28..32].try_into().unwrap())
        );
        println!("  src 0x{:x} dst 0x{:x}", u64::from_le_bytes(d[40..48].try_into().unwrap()), u64::from_le_bytes(d[48..56].try_into().unwrap()));
        println!(
            "  dim_size_1 src {} dst {}  stride_1 src {} dst {}",
            u32::from_le_bytes(d[96..100].try_into().unwrap()),
            u32::from_le_bytes(d[100..104].try_into().unwrap()),
            u32::from_le_bytes(d[104..108].try_into().unwrap()),
            u32::from_le_bytes(d[108..112].try_into().unwrap())
        );
        println!(
            "  barriers_sched {} {}",
            u32::from_le_bytes(d[192..196].try_into().unwrap()),
            u32::from_le_bytes(d[196..200].try_into().unwrap())
        );
    }
}

fn loader_note_version(data: &[u8]) -> Option<(u32, u32, u32)> {
    if data.len() != 32 {
        return None;
    }
    Some((
        u32::from_le_bytes(data[20..24].try_into().ok()?),
        u32::from_le_bytes(data[24..28].try_into().ok()?),
        u32::from_le_bytes(data[28..32].try_into().ok()?),
    ))
}

/// Full 1:1 VPUXLoader diagnostic with a device-backed BufferManager —
/// the exact section-dispatch/relocation path the real driver runs.
fn full_loader_check(dev: &Device, blob: &[u8]) {
    let bm = DevBufferManager::new(dev);
    let mut loader = match vpux_loader::VpuxLoader::from_blob(blob.to_vec(), &bm) {
        Ok(l) => l,
        Err(e) => {
            println!("full 1:1 loader: ctor FAIL {e}");
            return;
        }
    };
    let arch_hpi = vpux_hpi::HostParsedInference4000::new(vpux_hpi::ArchKind::Npu4000);
    let symtab = arch_hpi.get_symbol_table(0);
    let section_types = arch_hpi.get_symbol_section_types();
    match loader.load(&symtab, true, &section_types, true) {
        Ok(()) => {
            let entry = loader.get_entry().ok();
            println!(
                "full 1:1 loader: PASS, entry {:?}, {} in / {} out descriptors",
                entry.map(|e| (e.vpu_addr(), e.size())),
                loader.get_input_buffers().len(),
                loader.get_output_buffers().len()
            );
        }
        Err(e) => println!("full 1:1 loader: FAIL {e}"),
    }
}

/// Device-backed elf::BufferManager for the full translated VPUXLoader —
/// the counterpart of the driver's DriverBufferManager (elf_parser.cpp:68+),
/// keyed by vpu_addr so DeviceBuffer values can map back to live Bos.
struct DevBufferManager<'d> {
    dev: &'d Device,
    bos: std::cell::RefCell<std::collections::BTreeMap<u64, Bo>>,
}

impl<'d> DevBufferManager<'d> {
    fn new(dev: &'d Device) -> DevBufferManager<'d> {
        DevBufferManager {
            dev,
            bos: std::cell::RefCell::new(std::collections::BTreeMap::new()),
        }
    }
}

impl vpux_loader::BufferManager for DevBufferManager<'_> {
    fn allocate(
        &self,
        specs: &vpux_loader::BufferSpecs,
    ) -> Result<vpux_loader::DeviceBuffer, vpux_loader::LoaderError> {
        // getBufferType (elf_parser.cpp:73-84).
        let usage = if specs.proc_flags & crate::elf::SHF_EXECINSTR != 0 {
            BoUsage::InputLow // WriteCombineFw
        } else if specs.proc_flags & crate::elf::VPU_SHF_PROC_SHAVE != 0 {
            BoUsage::InputHigh // WriteCombineShave
        } else {
            BoUsage::InputDma // WriteCombineDma
        };
        let size = specs.size.max(1) as usize;
        let mut bo = Bo::create(self.dev, size, usage).map_err(|e| vpux_loader::LoaderError {
            kind: vpux_loader::ErrorKind::Alloc,
            message: e.to_string(),
        })?;
        let db = vpux_loader::DeviceBuffer::new(
            bo.as_mut_slice().as_mut_ptr(),
            bo.vpu_addr,
            bo.size,
        );
        self.bos.borrow_mut().insert(bo.vpu_addr, bo);
        Ok(db)
    }

    fn deallocate(&self, dev_address: &mut vpux_loader::DeviceBuffer) {
        self.bos.borrow_mut().remove(&dev_address.vpu_addr());
    }

    fn lock(&self, _dev_address: &vpux_loader::DeviceBuffer) {}
    fn unlock(&self, _dev_address: &vpux_loader::DeviceBuffer) {}

    fn copy(
        &self,
        to: &mut vpux_loader::DeviceBuffer,
        from: &[u8],
    ) -> Result<usize, vpux_loader::LoaderError> {
        let n = from.len().min(to.size());
        unsafe {
            std::ptr::copy_nonoverlapping(from.as_ptr(), to.cpu_addr(), n);
        }
        Ok(n)
    }
}

/// Phase B+C gate: emit a one-DMA blob, load it with the 1:1 translated
/// HostParsedInference stack, execute it via VPU_CMD_INFERENCE_EXECUTE, and
/// verify the NPU copied the input pattern to the output buffer.
fn run_blob(dev: &Device, blob: &[u8]) -> bool {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let device_id = dev.get_param(DRM_IVPU_PARAM_DEVICE_ID, 0).unwrap_or(0) as u32;
        let tile_config = dev.get_param(DRM_IVPU_PARAM_TILE_CONFIG, 0).unwrap_or(0);
        let dd = vpux_hpi::DeviceDescriptor {
            size: std::mem::size_of::<vpux_hpi::DeviceDescriptor>() as u64,
            device_id,
            revision: dev.get_param(DRM_IVPU_PARAM_DEVICE_REVISION, 0).unwrap_or(0) as u16,
            tile_count: (!tile_config & 0x3f).count_ones(),
        };
        let configs = vpux_hpi::HpiConfigs {
            nn_version: vpux_hpi::Version::new(11, 15, 2),
            arch_kind: vpux_hpi::arch_from_device_id(device_id),
        };
        // User IO buffers must be CachedDma (CACHED | MAPPABLE | DMA_MEM) —
        // zeMemAllocShared's default (ze_memory.cpp:30-41). The DMA engine
        // can only access the separate DMA memory range
        // (DRM_IVPU_CAP_DMA_MEMORY_RANGE); non-DMA_MEM buffers fault the job.
        // Allocated BEFORE the graph sections (the real driver's flow: the
        // sections load lazily at graph initialize, after allocShared) so
        // they land at the bottom of the DMA window like the traced run.
        let mut input = Bo::create(dev, COPY_SIZE, BoUsage::InputOutputDma).unwrap();
        let mut output = Bo::create(dev, COPY_SIZE, BoUsage::InputOutputDma).unwrap();

        let mut hpi = vpux_hpi::HostParsedInference::new(dev, blob, configs, Some(&dd))
            .expect("translated ctor gates failed");
        hpi.load().expect("translated load failed");
        let (hpi_addr, _hpi_alloc_size) = hpi.get_parsed_inference().expect("no parsed inference");
        // VPUInferenceExecute ctor: width = the HPI's requested size
        // (alignUp(sizeof(VpuHostParsedInference)=384, 64)), NOT the
        // page-rounded BO size (inference_execute.cpp:44).
        let hpi_width = 384u32;
        println!("  blob: loaded via translated stack, HPI at 0x{hpi_addr:x}");

        input.as_mut_slice()[..COPY_SIZE].fill(PATTERN ^ 0x5a);
        output.as_mut_slice()[..COPY_SIZE].fill(0);

        // applyInputOutputs -> applyJitRelocations (vpux_hpi.cpp:486-493).
        hpi.apply_input_output(&[input.vpu_addr], &[output.vpu_addr], &[])
            .expect("apply_input_output failed");

        // Debug: the patched DMA task and mapped inference.
        if let Some(dma) = hpi.debug_section_bytes(".text.dmaTasks") {
            let src = u64::from_le_bytes(dma[40..48].try_into().unwrap());
            let dst = u64::from_le_bytes(dma[48..56].try_into().unwrap());
            let cfg = u64::from_le_bytes(dma[16..24].try_into().unwrap());
            let width = u32::from_le_bytes(dma[24..28].try_into().unwrap());
            println!(
                "  dma task: cfg 0x{cfg:016x} width {width} src 0x{src:x} dst 0x{dst:x} (input 0x{:x} output 0x{:x})",
                input.vpu_addr, output.vpu_addr
            );
        }
        if let Some(mi) = hpi.debug_section_bytes(".text.mappedInference") {
            let list_addr = u64::from_le_bytes(mi[88..96].try_into().unwrap());
            let list_cnt = u64::from_le_bytes(mi[96..104].try_into().unwrap());
            println!("  mapped inference: dma_tasks_ddr[0] addr 0x{list_addr:x} count {list_cnt}");
            let barr = u64::from_le_bytes(mi[1568..1576].try_into().unwrap());
            let barr_c = u64::from_le_bytes(mi[1576..1584].try_into().unwrap());
            let mmi_a = u64::from_le_bytes(mi[1712..1720].try_into().unwrap());
            let mmi_c = u64::from_le_bytes(mi[1720..1728].try_into().unwrap());
            println!("  barrier_configs 0x{barr:x} ({barr_c}), managed_inference 0x{mmi_a:x} ({mmi_c})");
            // MMI fields (MMI at +1728).
            let m = &mi[1728..];
            let rd = |o: usize| u64::from_le_bytes(m[o..o + 8].try_into().unwrap());
            println!(
                "  MMI: final_barrier {} work_items 0x{:x}/{} task_configs 0x{:x}/{} init_barriers 0x{:x}/{} nnrt 0x{:x}/{}",
                u32::from_le_bytes(m[4..8].try_into().unwrap()),
                rd(32), rd(40), rd(72), rd(80), rd(352), rd(360), rd(392), rd(400)
            );
        }
        if let Some(wi) = hpi.debug_section_bytes(".text.workItems") {
            let desc = u64::from_le_bytes(wi[0..8].try_into().unwrap());
            println!("  work item[0]: desc 0x{desc:x} type {} unit {} sub {}", wi[8], wi[9], wi[10]);
        }

        let cmdq_id = if dev.has_managed_cmdq() {
            dev.create_cmdq(DRM_IVPU_JOB_PRIORITY_DEFAULT, 0).ok()
        } else {
            None
        };
        // The real driver submits with a REAL preemption buffer BO
        // (drm_ivpu_cmdq_submit preempt_buffer_index = 10 in the traced
        // run); wire the same here (BoUsage::PreemptLow = WC, untracked).
        let preempt_size = dev
            .get_param(DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE, 0)
            .unwrap_or(0) as usize;
        let preempt = if preempt_size > 0 {
            Some(Bo::create(dev, preempt_size, BoUsage::PreemptLow).unwrap())
        } else {
            None
        };
        let mut cb = CmdBuffer::create(dev, 4096).unwrap();
        if let Some(p) = &preempt {
            cb.set_preempt_buffer(p);
        }

        let inference_id = dev
            .try_get_param(DRM_IVPU_PARAM_UNIQUE_INFERENCE_ID, 0)
            .unwrap_or(1);
        cb.add_inference_execute_cmd(inference_id, hpi_addr, hpi_width);
        for handle in hpi.allocated_bo_handles() {
            cb.add_handle(handle);
        }
        cb.add_handle(input.handle);
        cb.add_handle(output.handle);

        let t0 = std::time::Instant::now();
        match cmdq_id {
            Some(id) => cb.cmdq_submit(dev, id),
            None => cb.submit(dev, DRM_IVPU_ENGINE_COMPUTE, DRM_IVPU_JOB_PRIORITY_DEFAULT),
        }
        .expect("inference execute failed");
        let dt = t0.elapsed();
        // BO_WAIT FIRST — destroying the command queue with an in-flight job
        // makes the KMD abort it (the real driver destroys queues only at
        // teardown; our ioctl trace showed SUBMIT -> DESTROY -> WAIT).
        let status = cb.wait(dev, 60_000).expect("BO_WAIT failed");
        if let Some(id) = cmdq_id {
            dev.destroy_cmdq(id).ok();
        }
        let copied = input.as_slice()[..COPY_SIZE] == output.as_slice()[..COPY_SIZE];
        println!(
            "  inference: {COPY_SIZE} B DMA via own blob, {dt:?} end-to-end, status {status}, copied={copied}"
        );
        assert_eq!(status, DRM_IVPU_JOB_STATUS_SUCCESS, "job status {status}");
        assert!(copied, "blob copy mismatch");
        true
    }));
    match result {
        Ok(true) => true,
        Ok(false) | Err(_) => false,
    }
}

// ---------------------------------------------------------------------------
// Stage 2: the command layer end-to-end (copy2 / cmdbuf-dump)
// ---------------------------------------------------------------------------

fn catch_bool<F: FnOnce() -> bool + std::panic::UnwindSafe>(f: F) -> bool {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(true) => true,
        Ok(false) | Err(_) => false,
    }
}

fn monotonic_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// copy2: the Phase A copy+fence workload through the translated
/// VPUJob/VPUCommandBuffer/VPUCopyCommand/VPUEventSignalCommand stack,
/// submitted through the translated VPUDeviceQueueLegacy
/// (DRM_IOCTL_IVPU_SUBMIT, COMPUTE engine). Stage 3 replaced the former
/// Copy2Context shim and the inlined submit loop with the real
/// VPUDeviceContext and VPUDeviceQueueLegacy (rule 1: no stand-ins).
fn run_copy2(dump: bool) -> bool {
    use std::os::raw::c_void;
    use std::sync::Arc;

    use vpu::command::copy_command::VpuCopyCommand;
    use vpu::command::event_command::{VpuEventCommand, STATE_DEVICE_SIGNAL, STATE_EVENT_INITIAL};
    use vpu::command::job::VpuJob;
    use vpu::command_queue::{Priority, VpuDeviceQueue, VpuDeviceQueueLegacy};

    // Stage-1 device enumeration (the same entry info2 uses).
    let osi: Arc<dyn vpu::os_interface::OsInterface> = Arc::new(vpu::os_interface::OsInterfaceImp);
    let devices = vpu::device_factory::DeviceFactory::create_devices(osi.clone());
    if devices.is_empty() {
        eprintln!("copy2: no VPU device found");
        return false;
    }
    let hw_info = devices[0].get_hw_info().clone();
    let drv_api = vpu::driver_api::VpuDriverApi::open_driver_api("/dev/accel/accel0".to_string(), osi)
        .expect("copy2: open driver api");
    // The real context (Stage 3): tracked/untracked registries, scratch and
    // preemption caches, the Stage-2 command-layer trait implemented.
    let ctx = Arc::new(vpu::device_context::VpuDeviceContext::new(drv_api.clone(), hw_info));

    // BOs with the Phase A flag shapes: src WC|mappable (InputLow), dst and
    // the fence heap cached|mappable (OutputLow / FenceHeap).
    let src = vpu::buffer_object::VpuBufferObject::create(
        &drv_api,
        vpu::buffer_object::Location::Internal,
        vpu::buffer_object::BoType::WRITE_COMBINE_FW,
        COPY_SIZE,
    )
    .expect("copy2: src alloc");
    let dst = vpu::buffer_object::VpuBufferObject::create(
        &drv_api,
        vpu::buffer_object::Location::Internal,
        vpu::buffer_object::BoType::CACHED_FW,
        COPY_SIZE,
    )
    .expect("copy2: dst alloc");
    let event_bo = vpu::buffer_object::VpuBufferObject::create(
        &drv_api,
        vpu::buffer_object::Location::Internal,
        vpu::buffer_object::BoType::CACHED_FW,
        4096,
    )
    .expect("copy2: event heap alloc");
    let event_heap_ptr = event_bo.get_base_pointer() as *mut u64;

    unsafe {
        std::ptr::write_bytes(src.get_base_pointer(), PATTERN, COPY_SIZE);
        std::ptr::write_bytes(dst.get_base_pointer(), 0, COPY_SIZE);
        std::ptr::write_bytes(event_bo.get_base_pointer(), 0, 4096);
    }
    let _ = STATE_EVENT_INITIAL;

    // The UMD shape: job with [copy, event-signal], closeCommands.
    let copy_cmd = VpuCopyCommand::create(
        ctx.as_ref(),
        src.get_base_pointer() as *const c_void,
        &src,
        dst.get_base_pointer() as *mut c_void,
        &dst,
        COPY_SIZE,
    )
    .expect("copy2: VPUCopyCommand::create");
    let signal_cmd = VpuEventCommand::create_signal(event_heap_ptr, event_bo.clone())
        .expect("copy2: VPUEventSignalCommand::create");

    let mut job = VpuJob::new(ctx.clone());
    assert!(job.append_command(copy_cmd));
    assert!(job.append_command(signal_cmd));
    assert!(job.close_commands());
    assert_eq!(job.get_command_buffers().len(), 1);

    if dump {
        dump_command_buffer(job.get_command_buffers()[0].get_buffer().as_ref(), &src, &dst, &event_bo);
    }

    // VPUDeviceQueueLegacy (vpu_command_queue.cpp:105-138): the ctor is
    // public in C++, so the legacy path constructs it directly (the
    // Stage-2 inline of submitCommandBuffer + submitWithWait is deleted).
    // NORMAL is what the L0 driver maps ZE_COMMAND_QUEUE_PRIORITY_NORMAL
    // to (cmdqueue.cpp:41).
    let mut queue = VpuDeviceQueueLegacy::new(drv_api.clone(), Priority::Normal);
    if !queue.submit(&mut job) {
        eprintln!("copy2: VPUDeviceQueueLegacy::submit failed");
        return false;
    }

    let t0 = std::time::Instant::now();
    let deadline = monotonic_ns() + (TIMEOUT_MS as i64) * 1_000_000;
    assert!(job.wait_for_completion(deadline), "copy2: waitForCompletion failed");
    let dt = t0.elapsed();
    assert!(job.is_success(), "copy2: job status {}", job.get_status());

    // Pattern + fence verification (Phase A semantics).
    let copied = unsafe {
        std::slice::from_raw_parts(src.get_base_pointer(), COPY_SIZE)
            == std::slice::from_raw_parts(dst.get_base_pointer(), COPY_SIZE)
    };
    let fence_val = unsafe { event_heap_ptr.read_volatile() };
    assert!(copied, "copy2: copy mismatch");
    assert_eq!(fence_val, STATE_DEVICE_SIGNAL, "copy2: fence not signalled: {fence_val}");
    println!(
        "  copy2: {COPY_SIZE} B via VPUJob/VPUCommandBuffer, {dt:?} end-to-end, fence=0x{fence_val:x}, handles={}",
        job.get_command_buffers()[0].get_buffer_handles().len()
    );
    true
}

/// copy3: the Phase A copy+fence workload through the real
/// VPUDeviceContext + VPUDeviceQueueManaged, following the L0
/// commandqueueExecuteCommandLists submission flow
/// (level_zero_driver/source/cmdqueue.cpp:290-333): acquire a preemption
/// buffer from the context cache when supported, updateOnSubmit,
/// addPreemptionBuffer, VPUDeviceQueue::create + submit, synchronize.
fn run_copy3(dump_ctx: bool) -> bool {
    use std::os::raw::c_void;
    use std::sync::Arc;

    use vpu::command::copy_command::VpuCopyCommand;
    use vpu::command::event_command::{VpuEventCommand, STATE_DEVICE_SIGNAL};
    use vpu::command::job::VpuJob;
    use vpu::command_queue::{self, Priority};

    let osi: Arc<dyn vpu::os_interface::OsInterface> = Arc::new(vpu::os_interface::OsInterfaceImp);
    let devices = vpu::device_factory::DeviceFactory::create_devices(osi.clone());
    if devices.is_empty() {
        eprintln!("copy3: no VPU device found");
        return false;
    }
    let hw_info = devices[0].get_hw_info().clone();
    let drv_api = vpu::driver_api::VpuDriverApi::open_driver_api("/dev/accel/accel0".to_string(), osi)
        .expect("copy3: open driver api");
    let ctx = Arc::new(vpu::device_context::VpuDeviceContext::new(drv_api.clone(), hw_info));

    // Tracked BOs through the context (createMemAlloc,
    // vpu_device_context.hpp:73-79): src WC|mappable, dst + event heap
    // cached|mappable — the Phase A flag shapes.
    let src = ctx
        .create_buffer_object(COPY_SIZE, vpu::buffer_object::BoType::WRITE_COMBINE_FW, vpu::buffer_object::Location::Internal)
        .expect("copy3: src alloc");
    let dst = ctx
        .create_buffer_object(COPY_SIZE, vpu::buffer_object::BoType::CACHED_FW, vpu::buffer_object::Location::Internal)
        .expect("copy3: dst alloc");
    let event_bo = ctx
        .create_buffer_object(4096, vpu::buffer_object::BoType::CACHED_FW, vpu::buffer_object::Location::Internal)
        .expect("copy3: event heap alloc");
    let event_heap_ptr = event_bo.get_base_pointer() as *mut u64;

    unsafe {
        std::ptr::write_bytes(src.get_base_pointer(), PATTERN ^ 0x5a, COPY_SIZE);
        std::ptr::write_bytes(dst.get_base_pointer(), 0, COPY_SIZE);
        std::ptr::write_bytes(event_bo.get_base_pointer(), 0, 4096);
    }

    let copy_cmd = VpuCopyCommand::create(
        ctx.as_ref(),
        src.get_base_pointer() as *const c_void,
        &src,
        dst.get_base_pointer() as *mut c_void,
        &dst,
        COPY_SIZE,
    )
    .expect("copy3: VPUCopyCommand::create");
    let signal_cmd = VpuEventCommand::create_signal(event_heap_ptr, event_bo.clone())
        .expect("copy3: VPUEventSignalCommand::create");

    let mut job = VpuJob::new(ctx.clone());
    assert!(job.append_command(copy_cmd));
    assert!(job.append_command(signal_cmd));
    assert!(job.close_commands());

    // VPUDeviceQueue::create (vpu_command_queue.cpp:72-103): on a
    // MANAGE_CMDQ-capable KMD this creates the managed queue via
    // DRM_IOCTL_IVPU_CMDQ_CREATE.
    let mut queue = command_queue::create(ctx.as_ref(), Priority::Normal, command_queue::mode_flags::DEFAULT)
        .expect("copy3: VPUDeviceQueue::create failed");
    let queue_is_managed = ctx.get_device_capabilities().cmd_queue_creation_capability;

    // L0 submission flow (cmdqueue.cpp:290-331): preemption buffer from the
    // context cache when supported, updateOnSubmit, addPreemptionBuffer.
    let preemption_buffer = if ctx.is_preemption_buffer_supported() {
        ctx.preemption_cache_acquire()
    } else {
        None
    };
    assert!(job.update_on_submit());
    if let Some(preempt) = &preemption_buffer {
        job.add_preemption_buffer(preempt);
    }

    let t0 = std::time::Instant::now();
    if !queue.submit(&mut job) {
        eprintln!("copy3: queue submit failed");
        return false;
    }

    // Synchronize FIRST — queue teardown with an in-flight job makes the
    // KMD abort it (the destroy-before-wait lesson; the C++ destroys queues
    // only at L0 context teardown, cmdqueue.cpp:75).
    let deadline = monotonic_ns() + (TIMEOUT_MS as i64) * 1_000_000;
    assert!(job.wait_for_completion(deadline), "copy3: waitForCompletion failed");
    let dt = t0.elapsed();
    assert!(job.is_success(), "copy3: job status {}", job.get_status());

    let copied = unsafe {
        std::slice::from_raw_parts(src.get_base_pointer(), COPY_SIZE)
            == std::slice::from_raw_parts(dst.get_base_pointer(), COPY_SIZE)
    };
    let fence_val = unsafe { event_heap_ptr.read_volatile() };
    assert!(copied, "copy3: copy mismatch");
    assert_eq!(fence_val, STATE_DEVICE_SIGNAL, "copy3: fence not signalled: {fence_val}");
    println!(
        "  copy3: {COPY_SIZE} B via context + {} queue, {dt:?} end-to-end, fence=0x{fence_val:x}, preemption buffer={}",
        if queue_is_managed { "managed" } else { "legacy" },
        preemption_buffer.is_some()
    );

    if dump_ctx {
        let ((scratch_buffers, scratch_bytes), per_type) = ctx.scratch_cache_state();
        let (preempt_buffers, preempt_bytes) = ctx.preemption_cache_state();
        println!("  ctx-dump: context state after copy3:");
        println!(
            "    tracked buffers:   {} (src, dst, event heap)",
            ctx.tracked_buffers_count()
        );
        println!(
            "    untracked buffers: {} live / {} registered (command buffer BO, weak refs)",
            ctx.get_buffers_count() - ctx.tracked_buffers_count(),
            ctx.untracked_buffers_count()
        );
        println!("    allocated size:    {} bytes", ctx.get_allocated_size());
        println!(
            "    scratch cache:     {} buffers / {} bytes (per-type {:?})",
            scratch_buffers, scratch_bytes, per_type
        );
        println!(
            "    preemption cache:  {} buffers / {} bytes",
            preempt_buffers, preempt_bytes
        );
        println!("    resident set:      {} handles", ctx.get_resident_set().len());
    }

    // Free the tracked BOs through the context (freeMemAlloc) — the same
    // teardown the C++ test suites perform.
    assert!(ctx.free_mem_alloc_by_ptr(src.get_base_pointer() as *mut c_void));
    assert!(ctx.free_mem_alloc_by_ptr(dst.get_base_pointer() as *mut c_void));
    assert!(ctx.free_mem_alloc_by_ptr(event_bo.get_base_pointer() as *mut c_void));

    true
}

/// cmdbuf-dump gate: hex-dump the first 512 bytes of the command-buffer BO
/// and assert the hardware-validated layout (zeros through 128, header at
/// 128 with cmd_offset=96 / cmd_buffer_size=96+cmdsize / api_version
/// (4<<16)|17 / csa=bo+0, commands from 224, trailing fence-sized NOP).
fn dump_command_buffer(
    bo: &vpu::buffer_object::VpuBufferObject,
    src: &vpu::buffer_object::VpuBufferObject,
    dst: &vpu::buffer_object::VpuBufferObject,
    event_bo: &vpu::buffer_object::VpuBufferObject,
) {
    use vpu::command::command_buffer::{CommandHeader, OFF_COMMAND_LIST, OFF_FENCE_VALUE, OFF_HEADER};

    let base = bo.get_base_pointer();
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(base, 512) };

    for row in (0..512).step_by(16) {
        let hex: String = bytes[row..row + 16]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ");
        println!("{row:04x}: {hex}");
    }

    let mut pass = true;
    let mut check = |name: &str, ok: bool| {
        println!("  [{}] {name}", if ok { "PASS" } else { "FAIL" });
        pass &= ok;
    };

    // zeros through 128 (csa + fenceValue + reserved; initHeader memsets).
    check(
        "bytes 0..128 are zero",
        bytes[..OFF_HEADER].iter().all(|&b| b == 0),
    );

    let hdr = unsafe { &*(base.add(OFF_HEADER) as *const fw::VpuCmdBufferHeader) };
    check("header@128 cmd_offset == 96", hdr.cmd_offset == 96);
    // cmdSize = copy(24) + signal(24) + trailing nop(24) = 72
    check("header@128 cmd_buffer_size == 96 + 72", hdr.cmd_buffer_size == 96 + 72);
    check(
        "header@128 api_version == (4<<16)|17",
        hdr.api_version == (fw::VPU_JSM_JOB_CMD_API_VER_MAJOR << 16) | fw::VPU_JSM_JOB_CMD_API_VER_MINOR,
    );
    check(
        "header@128 csa == bo vpu addr + 0",
        hdr.context_save_area_address == bo.get_vpu_addr(),
    );

    let cmd16 = |off: usize| u16::from_ne_bytes(bytes[off..off + 2].try_into().unwrap());
    check(
        "command@224 is VPU_CMD_COPY (0x0302)",
        cmd16(OFF_COMMAND_LIST) == fw::VPU_CMD_COPY,
    );
    check(
        "command@248 is VPU_CMD_FENCE_SIGNAL (0x0102)",
        cmd16(OFF_COMMAND_LIST + 24) == fw::VPU_CMD_FENCE_SIGNAL,
    );
    check(
        "trailing NOP@272 is VPU_CMD_NOP (0x0001), fence-sized (24)",
        cmd16(OFF_COMMAND_LIST + 48) == fw::VPU_CMD_NOP
            && u16::from_ne_bytes(bytes[OFF_COMMAND_LIST + 50..OFF_COMMAND_LIST + 52].try_into().unwrap()) == 24,
    );
    // the copy descriptor landed at the 64-aligned command-list end (320)
    // and patchDescriptorAddress wrote the BO vpu address into the command.
    let desc_off = u64::from_ne_bytes(
        bytes[OFF_COMMAND_LIST + 8..OFF_COMMAND_LIST + 16].try_into().unwrap(),
    );
    check(
        "copy desc_start_offset == bo vpu addr + 320",
        desc_off == bo.get_vpu_addr() + 320,
    );
    let d = unsafe { &*(base.add(320) as *const fw::VpuCmdCopyDescriptor40xx) };
    check(
        "descriptor@320 src/dst point at the src/dst BOs",
        d.src_address == src.get_vpu_addr() && d.dst_address == dst.get_vpu_addr() && d.size as usize == COPY_SIZE,
    );
    // the fence signal command targets the event heap.
    let sig = unsafe { &*(base.add(OFF_COMMAND_LIST + 24) as *const fw::VpuCmdFence) };
    check(
        "signal fence offset == event heap vpu addr",
        sig.offset == event_bo.get_vpu_addr() && sig.value == 4,
    );
    let _ = OFF_FENCE_VALUE;
    let _ = std::mem::size_of::<CommandHeader>();

    assert!(pass, "cmdbuf-dump: layout verification FAILED");
    println!("  cmdbuf-dump: all layout checks PASS");
}

