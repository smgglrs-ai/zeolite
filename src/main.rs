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
mod fw;
mod uapi;

use bo::{Bo, BoUsage};
use cmd::CmdBuffer;
use device::Device;
use uapi::*;

const COPY_SIZE: usize = 4096;
const PATTERN: u8 = 0xCD;
const TIMEOUT_MS: u64 = 60_000;

fn main() {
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

    if fence_ok && cmdq_ok {
        println!("\nSPIKE PASS: NPU DMA copy + fence round-trip, zero C beyond libc.");
    } else if fence_ok {
        println!("\nSPIKE PARTIAL: legacy path PASS, cmdq path failed (see above).");
    } else {
        println!("\nSPIKE FAIL");
        std::process::exit(1);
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
