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
        "copy" => {
            let dev = Device::open(0).expect("failed to open intel_vpu device");
            let ok = legacy_copy_and_fence(&dev);
            let ok2 = managed_cmdq_copy(&dev);
            println!("copy: legacy={} cmdq={}", ok_str(ok), ok_str(ok2));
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
        "run" => {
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

fn dump_device_info(dev: &Device) {
    let device_id = dev.get_param(DRM_IVPU_PARAM_DEVICE_ID, 0).unwrap_or(0);
    let tile_config = dev.get_param(DRM_IVPU_PARAM_TILE_CONFIG, 0).unwrap_or(0);
    let caps = dev.get_param(DRM_IVPU_PARAM_CAPABILITIES, 0).unwrap_or(0);
    let tiles = tile_config.count_ones();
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
    println!("  tile config    0x{tile_config:x} ({tiles} tiles)");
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

/// Phase B+C gate: emit a one-DMA blob, load it with our mini-loader,
/// execute it via VPU_CMD_INFERENCE_EXECUTE, and verify the NPU copied the
/// input pattern to the output buffer.
fn run_blob(dev: &Device, blob: &[u8]) -> bool {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut graph = loader::LoadedGraph::load(dev, blob).expect("blob load failed");
        println!(
            "  blob: input '{}' ({} B), output '{}' ({} B)",
            graph.input_name, graph.input_size, graph.output_name, graph.output_size
        );

        let mut input = Bo::create(dev, COPY_SIZE, BoUsage::InputLow).unwrap();
        let mut output = Bo::create(dev, COPY_SIZE, BoUsage::OutputLow).unwrap();
        input.as_mut_slice()[..COPY_SIZE].fill(PATTERN ^ 0x5a);
        output.as_mut_slice()[..COPY_SIZE].fill(0);

        let cmdq_id = if dev.has_managed_cmdq() {
            dev.create_cmdq(DRM_IVPU_JOB_PRIORITY_DEFAULT, 0).ok()
        } else {
            None
        };
        let mut cb = CmdBuffer::create(dev, 4096).unwrap();

        let t0 = std::time::Instant::now();
        let status = graph
            .execute(dev, &input, &output, &mut cb, cmdq_id)
            .expect("inference execute failed");
        let dt = t0.elapsed();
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
