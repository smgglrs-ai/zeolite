//! zeolite bench: quantitative characterization of the zeolite stack and the
//! Lunar Lake NPU 4000 behind /dev/accel/accel0 — the data for the
//! "is this NPU useful for LLM inference" question (tempura's prospective
//! npu-intel backend). Results and methodology: docs/benchmarks.md.
//!
//! Suites (sequential measurements only — the tempura never-concurrent-
//! instances rule; all jobs here go through ONE process):
//!   dma      — one-DMA-copy bandwidth vs transfer size, warm + cold
//!              (autosuspend wake), fixed-overhead extrapolation
//!   dpu      — repeated execution of the exec-dpu conv (fixed shape; the
//!              emitter supports no batch dimension), per-exec latency
//!   latency  — submit->complete on our path at 4 KB, warm + cold; the KMD
//!              legacy (DRM_IOCTL_IVPU_SUBMIT) vs managed (CMDQ_SUBMIT)
//!              queue paths through the translated command layer
//!   memory   — BO allocation cost, DMA_MEM window probe, KMD params
//!   scaling  — k jobs on k queues vs k jobs on one queue: does the NPU
//!              serialize?
//!
//! Every suite prints a human table and appends the same numbers as JSON
//! (to stdout after the table, and to a file when --json <path> is given).

use std::os::raw::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::uapi::*;
use crate::vpu::command::inference_execute::VpuInferenceExecute;
use crate::vpu::command::job::VpuJob;
use crate::vpu::command_queue::{self, Priority};
use crate::vpu::device_context::VpuDeviceContext;
use crate::workload::{build_one_dma_blob, OneDmaConfig, DTYPE_U8};

const TIMEOUT_MS: u64 = 60_000;
const IDLE_FOR_AUTOSUSPEND: Duration = Duration::from_secs(3);

// ---------------------------------------------------------------------------
// small stats + JSON plumbing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Stats {
    n: usize,
    mean_ms: f64,
    p50_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

fn stats(mut samples: Vec<f64>) -> Stats {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / n as f64;
    Stats {
        n,
        mean_ms: mean,
        p50_ms: samples[n / 2],
        min_ms: samples[0],
        max_ms: samples[n - 1],
    }
}

/// One bench run's collected JSON fragments (hand-rolled; every string here
/// is generated, so no escaping is needed).
#[derive(Default)]
struct JsonLog {
    fragments: Vec<String>,
}

impl JsonLog {
    fn add(&mut self, s: String) {
        self.fragments.push(s);
    }
    fn render(&self) -> String {
        let mut out = String::from("{\n");
        for (i, f) in self.fragments.iter().enumerate() {
            out.push_str("  ");
            out.push_str(f);
            if i + 1 < self.fragments.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("}\n");
        out
    }
}

fn fmt_kb(bytes: usize) -> String {
    if bytes >= 1 << 20 {
        format!("{:.1} MB", bytes as f64 / (1u64 << 20) as f64)
    } else if bytes >= 1 << 10 {
        format!("{:.1} KB", bytes as f64 / (1u64 << 10) as f64)
    } else {
        format!("{bytes} B")
    }
}

// ---------------------------------------------------------------------------
// shared execution harness
// ---------------------------------------------------------------------------

/// A loaded one-shot graph (one-DMA copy or DPU conv): user buffers
/// allocated through the context as CachedDma, sections loaded, one
/// VpuInferenceExecute command ready to be appended to fresh VpuJobs.
struct ExecGraph {
    ctx: Arc<VpuDeviceContext>,
    #[allow(dead_code)]
    graph: crate::elf_parser::Graph,
    cmd: Arc<VpuInferenceExecute>,
    preempt: Option<Arc<crate::vpu::buffer_object::VpuBufferObject>>,
    input_ptr: *mut c_void,
    output_ptr: *mut c_void,
    size: usize,
}

impl ExecGraph {
    /// The run_blob/run_dpu_blob sequence minus the one-shot submit:
    /// alloc -> Graph::initialize -> set args -> parserInitialize ->
    /// allocate_graph_execute_command.
    fn new(ctx: &Arc<VpuDeviceContext>, blob: &[u8], in_size: usize, out_size: usize) -> ExecGraph {
        let input_ptr = ctx.create_mem_alloc(
            in_size,
            crate::vpu::buffer_object::BoType::CACHED_DMA,
            crate::vpu::buffer_object::Location::Internal,
        );
        let output_ptr = ctx.create_mem_alloc(
            out_size,
            crate::vpu::buffer_object::BoType::CACHED_DMA,
            crate::vpu::buffer_object::Location::Internal,
        );
        assert!(
            !input_ptr.is_null() && !output_ptr.is_null(),
            "bench: user buffer alloc failed"
        );

        let mut graph = crate::elf_parser::Graph::new(
            ctx.clone(),
            crate::elf_parser::GraphDesc {
                format: crate::elf_parser::ZeGraphFormat::Native,
                flags: 0,
                input: blob.to_vec(),
            },
        );
        let factory: crate::elf_parser::HostParsedInferenceFactory = crate::vpux_hpi::hpi_factory;
        let mut log = String::new();
        graph
            .initialize(&mut log, &factory)
            .expect("bench: graph initialize failed");

        let arg_ptrs: Vec<usize> = graph
            .argument_properties()
            .iter()
            .map(|prop| {
                if prop.type_ == crate::elf_parser::ZeGraphArgumentType::Input {
                    input_ptr as usize
                } else {
                    output_ptr as usize
                }
            })
            .collect();
        for (i, ptr) in arg_ptrs.iter().enumerate() {
            graph.set_argument_property(i as u32, *ptr);
        }
        graph
            .parser_initialize()
            .expect("bench: parser initialize failed");

        let cmd: Arc<VpuInferenceExecute> = graph
            .allocate_graph_execute_command(None)
            .expect("bench: createInferenceExecuteCommand failed");

        let preempt = if ctx.is_preemption_buffer_supported() {
            ctx.preemption_cache_acquire()
        } else {
            None
        };

        ExecGraph {
            ctx: ctx.clone(),
            graph,
            cmd,
            preempt,
            input_ptr,
            output_ptr,
            size: in_size,
        }
    }

    /// One submit->complete cycle on a fresh VpuJob re-using the command
    /// (the L0 pattern: one command list, executed many times). Returns the
    /// wall-clock duration of submit..wait.
    fn exec_once(&self, queue: &mut dyn crate::vpu::command_queue::VpuDeviceQueue) -> Duration {
        let mut job = VpuJob::new(self.ctx.clone());
        assert!(job.append_command(self.cmd.clone()));
        assert!(job.close_commands());
        assert!(job.update_on_submit());
        if let Some(preempt) = &self.preempt {
            job.add_preemption_buffer(preempt);
        }
        let t0 = Instant::now();
        assert!(queue.submit(&mut job), "bench: queue submit failed");
        let deadline = monotonic_ns() + (TIMEOUT_MS as i64) * 1_000_000;
        assert!(
            job.wait_for_completion(deadline),
            "bench: waitForCompletion failed"
        );
        let dt = t0.elapsed();
        assert!(job.is_success(), "bench: job status {}", job.get_status());
        dt
    }

    /// Same, but returns the job un-waited (for the scaling suite): submit
    /// then wait are separated by the caller.
    fn submit_job(&self, queue: &mut dyn crate::vpu::command_queue::VpuDeviceQueue) -> VpuJob {
        let mut job = VpuJob::new(self.ctx.clone());
        assert!(job.append_command(self.cmd.clone()));
        assert!(job.close_commands());
        assert!(job.update_on_submit());
        if let Some(preempt) = &self.preempt {
            job.add_preemption_buffer(preempt);
        }
        assert!(queue.submit(&mut job), "bench: queue submit failed");
        job
    }

    fn output_matches_input(&self) -> bool {
        unsafe {
            std::slice::from_raw_parts(self.input_ptr as *const u8, self.size)
                == std::slice::from_raw_parts(self.output_ptr as *const u8, self.size)
        }
    }
}

fn monotonic_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

fn open_ctx() -> (
    Arc<VpuDeviceContext>,
    Arc<crate::vpu::driver_api::VpuDriverApi>,
) {
    let osi: Arc<dyn crate::vpu::os_interface::OsInterface> =
        Arc::new(crate::vpu::os_interface::OsInterfaceImp);
    let devices = crate::vpu::device_factory::DeviceFactory::create_devices(osi.clone());
    if devices.is_empty() {
        eprintln!("bench: no VPU device found");
        std::process::exit(1);
    }
    let hw_info = devices[0].get_hw_info().clone();
    let drv_api =
        crate::vpu::driver_api::VpuDriverApi::open_driver_api("/dev/accel/accel0".to_string(), osi)
            .expect("bench: open driver api");
    (
        Arc::new(VpuDeviceContext::new(drv_api.clone(), hw_info)),
        drv_api,
    )
}

fn make_queue(ctx: &Arc<VpuDeviceContext>) -> Box<dyn crate::vpu::command_queue::VpuDeviceQueue> {
    command_queue::create(
        ctx.as_ref(),
        Priority::Normal,
        command_queue::mode_flags::DEFAULT,
    )
    .expect("bench: VPUDeviceQueue::create failed")
}

// ---------------------------------------------------------------------------
// suite: dma
// ---------------------------------------------------------------------------

fn bench_dma(ctx: &Arc<VpuDeviceContext>, json: &mut JsonLog) {
    println!("== bench dma: NPU DMA-engine copy bandwidth vs size ==");
    println!("   payload = one-DMA blob input->output copy inside the DMA_MEM window;");
    println!("   traffic = 2x payload (engine reads src + writes dst)");
    println!("   warm = back-to-back submits on one managed queue; cold = after {}s idle (autosuspend wake)\n",
        IDLE_FOR_AUTOSUSPEND.as_secs());
    println!(
        "{:>10} {:>5} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "size", "N", "cold ms", "warm p50", "warm mean", "warm min", "GB/s pay", "GB/s traf"
    );

    let mut queue = make_queue(ctx);
    let mut sizes: Vec<usize> = (12..=24).map(|p| 1usize << p).collect(); // 4 KB .. 16 MB
    sizes.push(96 * 1024); // interesting point between the powers of two
    sizes.push(3 * 1 << 20); // 3 MB
    sizes.sort();

    let mut rows_json: Vec<String> = Vec::new();
    let mut warm_pairs: Vec<(f64, f64)> = Vec::new(); // (ms, bytes) for the overhead fit

    for &size in &sizes {
        let blob = build_one_dma_blob(&OneDmaConfig {
            byte_len: size as u32,
            dtype: DTYPE_U8,
            input_name: "input",
            output_name: "output",
        });
        let eg = ExecGraph::new(ctx, &blob, size, size);
        unsafe {
            std::ptr::write_bytes(eg.input_ptr as *mut u8, 0x5a ^ (size as u8), size);
            std::ptr::write_bytes(eg.output_ptr as *mut u8, 0, size);
        }

        // cold: first submission after graph setup + section loads (the
        // graph loads themselves already touched the device, so this is
        // "cold-ish"; the true autosuspend number is the idle arm below)
        let cold = eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3;
        assert!(
            eg.output_matches_input(),
            "bench dma: copy mismatch at {size}"
        );

        let iters = if size <= 64 * 1024 {
            300
        } else if size <= 1 << 20 {
            100
        } else {
            30
        };
        let mut warm = Vec::with_capacity(iters);
        for _ in 0..iters {
            warm.push(eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3);
        }
        assert!(
            eg.output_matches_input(),
            "bench dma: copy mismatch at {size}"
        );
        let st = stats(warm);
        warm_pairs.push((st.p50_ms, size as f64));

        let gbs = |bytes: f64, ms: f64| bytes / (ms * 1e6);
        println!(
            "{:>10} {:>5} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3}",
            fmt_kb(size),
            st.n,
            cold,
            st.p50_ms,
            st.mean_ms,
            st.min_ms,
            gbs(size as f64, st.p50_ms),
            gbs(2.0 * size as f64, st.p50_ms),
        );
        rows_json.push(format!(
            "\"{}\": {{\"cold_ms\": {:.4}, \"warm_n\": {}, \"warm_mean_ms\": {:.4}, \"warm_p50_ms\": {:.4}, \"warm_min_ms\": {:.4}, \"warm_max_ms\": {:.4}, \"gbps_payload\": {:.4}, \"gbps_traffic\": {:.4}}}",
            size,
            cold,
            st.n,
            st.mean_ms,
            st.p50_ms,
            st.min_ms,
            st.max_ms,
            gbs(size as f64, st.p50_ms),
            gbs(2.0 * size as f64, st.p50_ms),
        ));
    }

    // fixed per-job overhead: least-squares fit  t = a + bytes / BW  over
    // the linear region (>= 256 KB, where transfer dominates)
    let fit_points: Vec<(f64, f64)> = warm_pairs
        .iter()
        .filter(|(ms, b)| *b >= 256.0 * 1024.0 && *ms > 0.0)
        .map(|(ms, b)| (*b, *ms))
        .collect();
    let (overhead_us, bw_gbs) = fit_overhead(&fit_points);
    println!(
        "\n  fit over {} points >= 256 KB: fixed per-job overhead ~{:.1} us, asymptotic payload bandwidth ~{:.2} GB/s (~{:.2} GB/s engine traffic, copy = read+write)",
        fit_points.len(),
        overhead_us,
        bw_gbs,
        2.0 * bw_gbs
    );

    // autosuspend arm: idle 3 s, then one submission (the NPU runtime-PM
    // autosuspends; the first submit pays the wake). 3 samples at 4 KB + 1 MB.
    let mut cold_json: Vec<String> = Vec::new();
    for size in [4 * 1024usize, 1 << 20] {
        let blob = build_one_dma_blob(&OneDmaConfig {
            byte_len: size as u32,
            dtype: DTYPE_U8,
            input_name: "input",
            output_name: "output",
        });
        let eg = ExecGraph::new(ctx, &blob, size, size);
        let mut samples = Vec::new();
        for _ in 0..3 {
            std::thread::sleep(IDLE_FOR_AUTOSUSPEND);
            samples.push(eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3);
        }
        let st = stats(samples);
        println!(
        "  after {}s idle @ {}: first-submit p50 {:.3} ms (min {:.3} max {:.3}) — the autosuspend wake cost",
        IDLE_FOR_AUTOSUSPEND.as_secs(),
        fmt_kb(size),
        st.p50_ms, st.min_ms, st.max_ms
    );
        cold_json.push(format!(
            "\"{}\": {{\"idle_s\": {}, \"n\": {}, \"p50_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4}}}",
            size, IDLE_FOR_AUTOSUSPEND.as_secs(), st.n, st.p50_ms, st.min_ms, st.max_ms
        ));
    }

    json.add(format!(
        "\"dma\": {{\"rows\": {{{}}}, \"fit\": {{\"fixed_overhead_us\": {:.3}, \"payload_bandwidth_gbps\": {:.4}, \"traffic_bandwidth_gbps\": {:.4}}}, \"cold_after_idle\": {{{}}}}}",
        rows_json.join(", "),
        overhead_us,
        bw_gbs,
        2.0 * bw_gbs,
        cold_json.join(", ")
    ));
}

/// least squares t = a + b*x  ->  (a in us, 1/b in GB/s traffic terms where
/// x is the payload byte count and t ms; bandwidth reported as payload/x
/// since the copy moves payload bytes each way)
fn fit_overhead(points: &[(f64, f64)]) -> (f64, f64) {
    let n = points.len() as f64;
    if n < 2.0 {
        return (f64::NAN, f64::NAN);
    }
    let sx: f64 = points.iter().map(|p| p.0).sum();
    let sy: f64 = points.iter().map(|p| p.1).sum();
    let sxx: f64 = points.iter().map(|p| p.0 * p.0).sum();
    let sxy: f64 = points.iter().map(|p| p.0 * p.1).sum();
    let denom = n * sxx - sx * sx;
    if denom == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let b = (n * sxy - sx * sy) / denom; // ms per byte
    let a = (sy - b * sx) / n; // ms
    let bytes_per_ms = 1.0 / b;
    let gbs = bytes_per_ms / 1e6; // bytes/ms -> GB/s (x1000 ms/s / 1e9)
    (a * 1e3, gbs)
}

// ---------------------------------------------------------------------------
// suite: dpu
// ---------------------------------------------------------------------------

fn bench_dpu(ctx: &Arc<VpuDeviceContext>, json: &mut JsonLog) {
    println!("== bench dpu: repeated exec-dpu conv (NCE compute) ==");
    println!("   fixed shape (the emitter supports no batch knob): eltwise reorder [1,4,2,2] f16");
    println!("   + 2x2 f16 conv -> [1,4,1,1]; 64 MACs = 128 FLOPs of DPU work per exec\n");

    let blob = crate::workload_dpu::build_dpu_blob(&crate::workload_dpu::DpuConfig {
        input_name: "result.1",
        output_name: "Conv_0",
    });
    let eg = ExecGraph::new(
        ctx,
        &blob,
        crate::workload_dpu::DPU_INPUT_BYTES,
        crate::workload_dpu::DPU_OUTPUT_BYTES,
    );
    // sequential input pattern, same as exec-dpu's default
    let mut input_f16 = [0u16; 16];
    for (k, v) in input_f16.iter_mut().enumerate() {
        *v = crate::workload_dpu::f32_to_f16_bits_pub((k + 1) as f32);
    }
    let expected = crate::workload_dpu::conv_reference(&input_f16);
    unsafe {
        let in_view = std::slice::from_raw_parts_mut(eg.input_ptr as *mut u8, eg.size);
        for (k, v) in input_f16.iter().enumerate() {
            in_view[2 * k..2 * k + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    let mut queue = make_queue(ctx);
    let cold = eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3;
    // verify the conv result once before timing (bit-exactness is exec-dpu's gate)
    let out_ok = unsafe {
        let out_view = std::slice::from_raw_parts(
            eg.output_ptr as *const u8,
            crate::workload_dpu::DPU_OUTPUT_BYTES,
        );
        (0..4).all(|o| {
            u16::from_le_bytes(out_view[2 * o..2 * o + 2].try_into().unwrap()) == expected[o]
        })
    };
    assert!(out_ok, "bench dpu: conv output mismatch");

    let iters = 1000;
    let mut warm = Vec::with_capacity(iters);
    for _ in 0..iters {
        warm.push(eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3);
    }
    let st = stats(warm);

    let flops = 128.0;
    let execs_per_s = 1e3 / st.p50_ms;
    let tops = flops * execs_per_s / 1e12;
    // Lunar Lake NPU 4000 rated peak: 40 TOPS (INT8, NPU 4 / 40xx, 6 NCE
    // tiles at ~... per Intel LNL specs; f16 ~ half of the INT8 rate).
    let rated_tops = 40.0;

    println!(
        "{:>8} {:>10} {:>10} {:>10} {:>10} {:>12}",
        "N", "cold ms", "p50 ms", "mean ms", "min ms", "execs/s"
    );
    println!(
        "{:>8} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>12.1}",
        st.n, cold, st.p50_ms, st.mean_ms, st.min_ms, execs_per_s
    );
    println!(
        "\n  per-exec FLOPs {flops:.0} -> {:.4e} FLOP/s = {:.6} TOPS effective",
        flops * execs_per_s,
        tops
    );
    println!(
        "  vs rated {} TOPS (INT8 peak): utilization {:.3e} — the fixed tiny shape measures",
        rated_tops,
        tops / rated_tops
    );
    println!("  job dispatch overhead, not engine throughput (see docs/benchmarks.md)");

    // cold arm
    let mut samples = Vec::new();
    for _ in 0..3 {
        std::thread::sleep(IDLE_FOR_AUTOSUSPEND);
        samples.push(eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3);
    }
    let cs = stats(samples);
    println!(
        "  after {}s idle: p50 {:.3} ms (min {:.3} max {:.3})",
        IDLE_FOR_AUTOSUSPEND.as_secs(),
        cs.p50_ms,
        cs.min_ms,
        cs.max_ms
    );

    json.add(format!(
        "\"dpu\": {{\"shape\": \"eltwise+2x2conv f16 [1,4,2,2]->[1,4,1,1]\", \"flops_per_exec\": 128, \"cold_ms\": {:.4}, \"warm_n\": {}, \"warm_mean_ms\": {:.4}, \"warm_p50_ms\": {:.4}, \"warm_min_ms\": {:.4}, \"warm_max_ms\": {:.4}, \"execs_per_s\": {:.2}, \"effective_tops\": {:.3e}, \"rated_tops_int8\": 40.0, \"cold_after_idle_p50_ms\": {:.4}}}",
        cold, st.n, st.mean_ms, st.p50_ms, st.min_ms, st.max_ms, execs_per_s, tops, cs.p50_ms
    ));
}

// ---------------------------------------------------------------------------
// suite: latency
// ---------------------------------------------------------------------------

/// The copy2 pattern (translated command layer, legacy
/// DRM_IOCTL_IVPU_SUBMIT) looped: command created once, fresh job per
/// iteration, submit -> wait timed.
fn bench_latency_legacy(
    ctx: &Arc<VpuDeviceContext>,
    drv_api: &Arc<crate::vpu::driver_api::VpuDriverApi>,
    n: usize,
) -> Stats {
    use crate::vpu::buffer_object::{BoType, Location};
    use crate::vpu::command::copy_command::VpuCopyCommand;
    use crate::vpu::command::event_command::VpuEventCommand;
    use crate::vpu::command_queue::VpuDeviceQueueLegacy;

    let size = 4096usize;
    // The context's own driver API: the command BOs below are allocated
    // through this drm_file, and the legacy IVPU_SUBMIT must go out the
    // same one (BO handles are per-fd; run_copy2 shares them the same way).
    let drv_api = drv_api.clone();
    let src = crate::vpu::buffer_object::VpuBufferObject::create(
        &drv_api,
        Location::Internal,
        BoType::WRITE_COMBINE_FW,
        size,
    )
    .expect("bench: legacy src alloc");
    let dst = crate::vpu::buffer_object::VpuBufferObject::create(
        &drv_api,
        Location::Internal,
        BoType::CACHED_FW,
        size,
    )
    .expect("bench: legacy dst alloc");
    let event_bo = crate::vpu::buffer_object::VpuBufferObject::create(
        &drv_api,
        Location::Internal,
        BoType::CACHED_FW,
        4096,
    )
    .expect("bench: legacy event alloc");
    let event_heap_ptr = event_bo.get_base_pointer() as *mut u64;
    unsafe {
        std::ptr::write_bytes(src.get_base_pointer(), 0xCD, size);
        std::ptr::write_bytes(dst.get_base_pointer(), 0, size);
        std::ptr::write_bytes(event_bo.get_base_pointer(), 0, 4096);
    }
    let copy_cmd = VpuCopyCommand::create(
        ctx.as_ref(),
        src.get_base_pointer() as *const c_void,
        &src,
        dst.get_base_pointer() as *mut c_void,
        &dst,
        size,
    )
    .expect("bench: VPUCopyCommand::create");
    let signal_cmd = VpuEventCommand::create_signal(event_heap_ptr, event_bo.clone())
        .expect("bench: VPUEventSignalCommand::create");

    let mut queue = VpuDeviceQueueLegacy::new(drv_api.clone(), Priority::Normal);
    use crate::vpu::command_queue::VpuDeviceQueue as _;
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        let mut job = VpuJob::new(ctx.clone());
        assert!(job.append_command(copy_cmd.clone()));
        assert!(job.append_command(signal_cmd.clone()));
        assert!(job.close_commands());
        let t0 = Instant::now();
        assert!(queue.submit(&mut job), "bench: legacy submit failed");
        let deadline = monotonic_ns() + (TIMEOUT_MS as i64) * 1_000_000;
        assert!(
            job.wait_for_completion(deadline),
            "bench: legacy wait failed"
        );
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
        assert!(
            job.is_success(),
            "bench: legacy job status {}",
            job.get_status()
        );
    }
    assert_eq!(
        unsafe { event_heap_ptr.read_volatile() },
        crate::vpu::command::event_command::STATE_DEVICE_SIGNAL,
        "bench: legacy fence not signalled"
    );
    stats(samples)
}

/// The copy3 pattern (VPUDeviceContext + managed CMDQ_SUBMIT) looped the
/// same way.
fn bench_latency_managed(ctx: &Arc<VpuDeviceContext>, n: usize) -> Stats {
    use crate::vpu::buffer_object::{BoType, Location};
    use crate::vpu::command::copy_command::VpuCopyCommand;
    use crate::vpu::command::event_command::VpuEventCommand;

    let size = 4096usize;
    let src = ctx
        .create_buffer_object(size, BoType::WRITE_COMBINE_FW, Location::Internal)
        .expect("bench: managed src alloc");
    let dst = ctx
        .create_buffer_object(size, BoType::CACHED_FW, Location::Internal)
        .expect("bench: managed dst alloc");
    let event_bo = ctx
        .create_buffer_object(4096, BoType::CACHED_FW, Location::Internal)
        .expect("bench: managed event alloc");
    let event_heap_ptr = event_bo.get_base_pointer() as *mut u64;
    unsafe {
        std::ptr::write_bytes(src.get_base_pointer(), 0x97, size);
        std::ptr::write_bytes(dst.get_base_pointer(), 0, size);
        std::ptr::write_bytes(event_bo.get_base_pointer(), 0, 4096);
    }
    let copy_cmd = VpuCopyCommand::create(
        ctx.as_ref(),
        src.get_base_pointer() as *const c_void,
        &src,
        dst.get_base_pointer() as *mut c_void,
        &dst,
        size,
    )
    .expect("bench: VPUCopyCommand::create");
    let signal_cmd = VpuEventCommand::create_signal(event_heap_ptr, event_bo.clone())
        .expect("bench: VPUEventSignalCommand::create");

    let mut queue = make_queue(ctx);
    let preempt = if ctx.is_preemption_buffer_supported() {
        ctx.preemption_cache_acquire()
    } else {
        None
    };
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        let mut job = VpuJob::new(ctx.clone());
        assert!(job.append_command(copy_cmd.clone()));
        assert!(job.append_command(signal_cmd.clone()));
        assert!(job.close_commands());
        assert!(job.update_on_submit());
        if let Some(p) = &preempt {
            job.add_preemption_buffer(p);
        }
        let t0 = Instant::now();
        assert!(queue.submit(&mut job), "bench: managed submit failed");
        let deadline = monotonic_ns() + (TIMEOUT_MS as i64) * 1_000_000;
        assert!(
            job.wait_for_completion(deadline),
            "bench: managed wait failed"
        );
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
        assert!(
            job.is_success(),
            "bench: managed job status {}",
            job.get_status()
        );
    }
    assert_eq!(
        unsafe { event_heap_ptr.read_volatile() },
        crate::vpu::command::event_command::STATE_DEVICE_SIGNAL,
        "bench: managed fence not signalled"
    );
    stats(samples)
}

fn bench_latency(
    ctx: &Arc<VpuDeviceContext>,
    drv_api: &Arc<crate::vpu::driver_api::VpuDriverApi>,
    json: &mut JsonLog,
) {
    println!("== bench latency: submit->complete wall clock ==");
    println!("   our path = the full Graph->ElfParser->HPI->VPUInferenceExecute->managed queue");
    println!("   flow on the 4 KB one-DMA blob; legacy/managed = the copy+fence command layer\n");

    let blob = build_one_dma_blob(&OneDmaConfig {
        byte_len: 4096,
        dtype: DTYPE_U8,
        input_name: "input",
        output_name: "output",
    });
    let t_setup = Instant::now();
    let eg = ExecGraph::new(ctx, &blob, 4096, 4096);
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1e3;
    unsafe {
        std::ptr::write_bytes(eg.input_ptr as *mut u8, 0xA5, 4096);
        std::ptr::write_bytes(eg.output_ptr as *mut u8, 0, 4096);
    }
    let mut queue = make_queue(ctx);
    let cold = eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3;

    let n = 1000;
    let mut warm = Vec::with_capacity(n);
    for _ in 0..n {
        warm.push(eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3);
    }
    assert!(eg.output_matches_input(), "bench latency: copy mismatch");
    let ours = stats(warm);

    // cold arm: after idle
    let mut cold_samples = Vec::new();
    for _ in 0..5 {
        std::thread::sleep(IDLE_FOR_AUTOSUSPEND);
        cold_samples.push(eg.exec_once(queue.as_mut()).as_secs_f64() * 1e3);
    }
    let ours_cold = stats(cold_samples);

    let legacy = bench_latency_legacy(ctx, drv_api, 500);
    let managed = bench_latency_managed(ctx, 500);

    println!(
        "  graph setup (parse + HPI + section load + cmd alloc): {:.3} ms (real-driver equivalent, l0bench: ~1 ms)",
        setup_ms
    );
    println!(
        "{:>26} {:>7} {:>9} {:>9} {:>9} {:>9}",
        "path", "N", "cold ms", "p50 ms", "mean ms", "min ms"
    );
    println!(
        "{:>26} {:>7} {:>9.3} {:>9.3} {:>9.3} {:>9.3}",
        "ours (exec, 4 KB DMA)", ours.n, cold, ours.p50_ms, ours.mean_ms, ours.min_ms
    );
    println!(
        "{:>26} {:>7} {:>9} {:>9.3} {:>9.3} {:>9.3}",
        "ours, after 3 s idle",
        ours_cold.n,
        "-",
        ours_cold.p50_ms,
        ours_cold.mean_ms,
        ours_cold.min_ms
    );
    println!(
        "{:>26} {:>7} {:>9} {:>9.3} {:>9.3} {:>9.3}",
        "legacy submit (copy+fence)", legacy.n, "-", legacy.p50_ms, legacy.mean_ms, legacy.min_ms
    );
    println!(
        "{:>26} {:>7} {:>9} {:>9.3} {:>9.3} {:>9.3}",
        "managed cmdq (copy+fence)",
        managed.n,
        "-",
        managed.p50_ms,
        managed.mean_ms,
        managed.min_ms
    );
    println!(
        "\n  KMD queue-path delta (managed - legacy, p50): {:+.3} ms",
        managed.p50_ms - legacy.p50_ms
    );

    json.add(format!(
        "\"latency\": {{\"graph_setup_ms\": {:.3}, \"ours_exec_4kb\": {{\"cold_ms\": {:.4}, \"warm_n\": {}, \"warm_p50_ms\": {:.4}, \"warm_mean_ms\": {:.4}, \"warm_min_ms\": {:.4}}}, \"ours_after_idle\": {{\"n\": {}, \"p50_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4}}}, \"legacy_copy_fence\": {{\"n\": {}, \"p50_ms\": {:.4}, \"mean_ms\": {:.4}, \"min_ms\": {:.4}}}, \"managed_copy_fence\": {{\"n\": {}, \"p50_ms\": {:.4}, \"mean_ms\": {:.4}, \"min_ms\": {:.4}}}, \"real_driver_l0bench\": {{\"warm_p50_ms\": 0.132, \"cold_first_ms\": 0.104, \"after_idle_p50_ms\": 1.476}}}}",
        setup_ms,
        cold, ours.n, ours.p50_ms, ours.mean_ms, ours.min_ms,
        ours_cold.n, ours_cold.p50_ms, ours_cold.min_ms, ours_cold.max_ms,
        legacy.n, legacy.p50_ms, legacy.mean_ms, legacy.min_ms,
        managed.n, managed.p50_ms, managed.mean_ms, managed.min_ms
    ));
}

// ---------------------------------------------------------------------------
// suite: memory
// ---------------------------------------------------------------------------

fn bench_memory(
    ctx: &Arc<VpuDeviceContext>,
    drv_api: &Arc<crate::vpu::driver_api::VpuDriverApi>,
    json: &mut JsonLog,
) {
    println!("== bench memory: BO allocation cost + DMA_MEM window ==");
    let caps = ctx.get_device_capabilities();
    println!(
        "\n  KMD params: core clock {} MHz, contexts {}, context base 0x{:x}, preempt buf {} B, SKU {}, tiles {} (fuse mask inverted)",
        drv_api.get_device_param_or_default(DRM_IVPU_PARAM_CORE_CLOCK_RATE, 0, 0) / 1_000_000,
        drv_api.get_device_param_or_default(DRM_IVPU_PARAM_NUM_CONTEXTS, 0, 0),
        drv_api.get_device_param_or_default(DRM_IVPU_PARAM_CONTEXT_BASE_ADDRESS, 0, 0),
        drv_api.get_device_param_or_default(DRM_IVPU_PARAM_PREEMPT_BUFFER_SIZE, 0, 0),
        drv_api.get_device_param_or_default(DRM_IVPU_PARAM_SKU, 0, 0),
        (drv_api.get_device_param_or_default(DRM_IVPU_PARAM_TILE_CONFIG, 0, 0) as u32 ^ 0x3f).count_ones(),
    );
    println!(
        "  capabilities: dma_range={} manage_cmdq={}",
        caps.dma_memory_range_capability, caps.cmd_queue_creation_capability
    );

    // alloc/free cost split: CachedDma (the user-IO path). Free dominates:
    // the BO drop unmaps the cached mapping and closes the handle.
    println!(
        "\n{:>10} {:>8} {:>12} {:>12} {:>12}",
        "size", "N", "alloc p50", "free p50", "first alloc"
    );
    let mut rows = Vec::new();
    for &size in &[4096usize, 64 * 1024, 1 << 20, 16 << 20] {
        let n = 50;
        let first = Instant::now();
        let p0 = ctx.create_mem_alloc(
            size,
            crate::vpu::buffer_object::BoType::CACHED_DMA,
            crate::vpu::buffer_object::Location::Internal,
        );
        let first_us = first.elapsed().as_secs_f64() * 1e6;
        assert!(!p0.is_null());
        assert!(ctx.free_mem_alloc_by_ptr(p0));
        let mut alloc_s = Vec::with_capacity(n);
        let mut free_s = Vec::with_capacity(n);
        for _ in 0..n {
            let t0 = Instant::now();
            let p = ctx.create_mem_alloc(
                size,
                crate::vpu::buffer_object::BoType::CACHED_DMA,
                crate::vpu::buffer_object::Location::Internal,
            );
            assert!(!p.is_null());
            let t1 = Instant::now();
            let ok = ctx.free_mem_alloc_by_ptr(p);
            let t2 = Instant::now();
            assert!(ok);
            alloc_s.push((t1 - t0).as_secs_f64() * 1e6);
            free_s.push((t2 - t1).as_secs_f64() * 1e6);
        }
        let a = stats(alloc_s);
        let f = stats(free_s);
        println!(
            "{:>10} {:>8} {:>9.1} us {:>9.1} us {:>9.1} us",
            fmt_kb(size),
            a.n,
            a.p50_ms * 1e3,
            f.p50_ms * 1e3,
            first_us
        );
        rows.push(format!(
            "\"{}\": {{\"first_alloc_us\": {:.2}, \"n\": {}, \"alloc_p50_us\": {:.2}, \"free_p50_us\": {:.2}}}",
            size, first_us, a.n, a.p50_ms * 1e3, f.p50_ms * 1e3
        ));
    }

    // phase attribution: which of the three BO-create steps carries the
    // steady-state cost (ioctl CREATE / ioctl INFO / mmap), and unmap+close
    // on the free side — raw driver calls, no context registries.
    println!("\n  BO phase attribution (raw driver calls, 1 MB + 16 MB CachedDma):");
    for &size in &[1 << 20, 16 << 20] {
        let n = 10;
        let (mut t_create, mut t_info, mut t_mmap, mut t_unmap, mut t_close) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let mut handle = 0u32;
            let mut vpu_addr = 0u64;
            let t0 = Instant::now();
            assert_eq!(
                drv_api.create_buffer(
                    size,
                    crate::vpu::buffer_object::BoType::CACHED_DMA.bits(),
                    &mut handle,
                    &mut vpu_addr
                ),
                0
            );
            let t1 = Instant::now();
            let mut offset = 0u64;
            let mut aligned = 0u64;
            assert_eq!(
                drv_api.get_buffer_info(handle, &mut offset, &mut aligned),
                0
            );
            let t2 = Instant::now();
            let ptr = drv_api.mmap(size, offset as libc::off_t);
            assert!(!ptr.is_null());
            let t3 = Instant::now();
            assert_eq!(drv_api.unmap(ptr, size), 0);
            let t4 = Instant::now();
            assert_eq!(drv_api.close_buffer(handle), 0);
            let t5 = Instant::now();
            t_create.push((t1 - t0).as_secs_f64() * 1e6);
            t_info.push((t2 - t1).as_secs_f64() * 1e6);
            t_mmap.push((t3 - t2).as_secs_f64() * 1e6);
            t_unmap.push((t4 - t3).as_secs_f64() * 1e6);
            t_close.push((t5 - t4).as_secs_f64() * 1e6);
        }
        let s = |v: &Vec<f64>| stats(v.clone()).p50_ms * 1e3;
        println!(
            "    {:>9}: create ioctl {:>9.1} us, info ioctl {:>7.1} us, mmap {:>9.1} us, unmap {:>9.1} us, close {:>7.1} us",
            fmt_kb(size), s(&t_create), s(&t_info), s(&t_mmap), s(&t_unmap), s(&t_close)
        );
        rows.push(format!(
            "\"phases_{}\": {{\"create_ioctl_us\": {:.1}, \"info_ioctl_us\": {:.1}, \"mmap_us\": {:.1}, \"unmap_us\": {:.1}, \"close_ioctl_us\": {:.1}}}",
            size, s(&t_create), s(&t_info), s(&t_mmap), s(&t_unmap), s(&t_close)
        ));
    }

    // DMA_MEM window probe: allocate 1 MB CachedDma BOs until the KMD
    // refuses; the DMA engine can only address this window
    println!("\n  DMA_MEM window probe (1 MB CachedDma BOs until failure):");
    let chunk = 1 << 20;
    let mut ptrs = Vec::new();
    let mut lo = u64::MAX;
    let mut hi = 0u64;
    let mut fail_after = 0usize;
    for i in 0..4096 {
        let p = ctx.create_mem_alloc(
            chunk,
            crate::vpu::buffer_object::BoType::CACHED_DMA,
            crate::vpu::buffer_object::Location::Internal,
        );
        if p.is_null() {
            fail_after = i;
            break;
        }
        if let Some(bo) = ctx.find_buffer_object(p) {
            let a = bo.get_vpu_addr_of(p);
            lo = lo.min(a);
            hi = hi.max(a + chunk as u64);
        }
        ptrs.push(p);
    }
    let total = ptrs.len() * chunk;
    println!(
        "    {} x 1 MB allocated = {} MB; vpu_addr span 0x{:x}..0x{:x} ({} MB)",
        ptrs.len(),
        total >> 20,
        lo,
        hi,
        (hi - lo) >> 20
    );
    if fail_after > 0 && fail_after < 4096 {
        println!(
            "    allocation refused after {} MB (window / carveout exhausted)",
            fail_after
        );
    }
    let alloc_count = ptrs.len();
    for p in &ptrs {
        assert!(ctx.free_mem_alloc_by_ptr(*p));
    }

    json.add(format!(
        "\"memory\": {{\"alloc_cost_cached_dma\": {{{}}}, \"dma_window_probe\": {{\"chunk_bytes\": {}, \"allocated\": {}, \"total_bytes\": {}, \"addr_lo\": {}, \"addr_hi\": {}, \"failed_after_mb\": {}}}}}",
        rows.join(", "),
        chunk,
        alloc_count,
        total,
        lo,
        hi,
        fail_after
    ));
}

// ---------------------------------------------------------------------------
// suite: scaling
// ---------------------------------------------------------------------------

fn bench_scaling(ctx: &Arc<VpuDeviceContext>, json: &mut JsonLog) {
    println!("== bench scaling: concurrent jobs on multiple command queues ==");
    println!("   k independent 4 KB one-DMA graphs, each on its own managed queue;");
    println!("   all k submitted, then all k waited; wall clock vs k x single\n");

    let blob_proto = || {
        build_one_dma_blob(&OneDmaConfig {
            byte_len: 4096,
            dtype: DTYPE_U8,
            input_name: "input",
            output_name: "output",
        })
    };

    let mut rows = Vec::new();
    for k in [1usize, 2, 4] {
        // k graphs (own buffers + commands) + k queues
        let mut graphs = Vec::new();
        let mut queues = Vec::new();
        for _ in 0..k {
            let blob = blob_proto();
            let eg = ExecGraph::new(ctx, &blob, 4096, 4096);
            unsafe {
                std::ptr::write_bytes(eg.input_ptr as *mut u8, 0x3c, 4096);
                std::ptr::write_bytes(eg.output_ptr as *mut u8, 0, 4096);
            }
            graphs.push(eg);
            queues.push(make_queue(ctx));
        }
        // warm up each queue once
        for (eg, q) in graphs.iter().zip(queues.iter_mut()) {
            eg.exec_once(q.as_mut());
        }
        let reps = 30;
        let mut wall = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            let mut jobs = Vec::new();
            for (eg, q) in graphs.iter().zip(queues.iter_mut()) {
                jobs.push(eg.submit_job(q.as_mut()));
            }
            let deadline = monotonic_ns() + (TIMEOUT_MS as i64) * 1_000_000;
            for job in &jobs {
                assert!(
                    job.wait_for_completion(deadline),
                    "bench scaling: wait failed"
                );
                assert!(
                    job.is_success(),
                    "bench scaling: job status {}",
                    job.get_status()
                );
            }
            wall.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        for eg in &graphs {
            assert!(eg.output_matches_input(), "bench scaling: copy mismatch");
        }
        let st = stats(wall);
        println!(
            "  k={} queues: wall p50 {:.3} ms ({:.1} jobs/ms); per-job {:.3} ms",
            k,
            st.p50_ms,
            k as f64 / (st.p50_ms / 1e3) / 1e3,
            st.p50_ms / k as f64
        );
        rows.push(format!(
            "\"{}\": {{\"n\": {}, \"wall_p50_ms\": {:.4}, \"wall_mean_ms\": {:.4}, \"per_job_ms\": {:.4}}}",
            k, st.n, st.p50_ms, st.mean_ms, st.p50_ms / k as f64
        ));
    }

    // single queue, k pending jobs (pipelining within one queue)
    let mut oneq_rows = Vec::new();
    for k in [2usize, 4] {
        let mut graphs = Vec::new();
        for _ in 0..k {
            let blob = blob_proto();
            let eg = ExecGraph::new(ctx, &blob, 4096, 4096);
            unsafe {
                std::ptr::write_bytes(eg.input_ptr as *mut u8, 0x55, 4096);
                std::ptr::write_bytes(eg.output_ptr as *mut u8, 0, 4096);
            }
            graphs.push(eg);
        }
        let mut queue = make_queue(ctx);
        for eg in &graphs {
            eg.exec_once(queue.as_mut());
        }
        let reps = 30;
        let mut wall = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            let jobs: Vec<VpuJob> = graphs
                .iter()
                .map(|eg| eg.submit_job(queue.as_mut()))
                .collect();
            let deadline = monotonic_ns() + (TIMEOUT_MS as i64) * 1_000_000;
            for job in &jobs {
                assert!(
                    job.wait_for_completion(deadline),
                    "bench scaling: wait failed"
                );
            }
            wall.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        for eg in &graphs {
            assert!(eg.output_matches_input(), "bench scaling: copy mismatch");
        }
        let st = stats(wall);
        println!(
            "  k={} jobs on ONE queue: wall p50 {:.3} ms; per-job {:.3} ms",
            k,
            st.p50_ms,
            st.p50_ms / k as f64
        );
        oneq_rows.push(format!(
            "\"{}\": {{\"n\": {}, \"wall_p50_ms\": {:.4}, \"per_job_ms\": {:.4}}}",
            k,
            st.n,
            st.p50_ms,
            st.p50_ms / k as f64
        ));
    }

    json.add(format!(
        "\"scaling\": {{\"multi_queue\": {{{}}}, \"single_queue\": {{{}}}}}",
        rows.join(", "),
        oneq_rows.join(", ")
    ));
}

// ---------------------------------------------------------------------------
// entry
// ---------------------------------------------------------------------------

pub fn run(suite: &str, json_path: Option<&str>) -> bool {
    let (ctx, drv_api) = open_ctx();
    let mut json = JsonLog::default();

    let suites: Vec<&str> = if suite == "all" {
        vec!["dma", "dpu", "latency", "memory", "scaling"]
    } else {
        vec![suite]
    };
    for s in &suites {
        match *s {
            "dma" => bench_dma(&ctx, &mut json),
            "dpu" => bench_dpu(&ctx, &mut json),
            "latency" => bench_latency(&ctx, &drv_api, &mut json),
            "memory" => bench_memory(&ctx, &drv_api, &mut json),
            "scaling" => bench_scaling(&ctx, &mut json),
            other => {
                eprintln!(
                    "unknown bench suite '{other}' (dma | dpu | latency | memory | scaling | all)"
                );
                return false;
            }
        }
    }
    let rendered = json.render();
    if let Some(path) = json_path {
        std::fs::write(path, &rendered).expect("bench: write json");
        println!("\njson written to {path}");
    } else {
        println!("\n{}", rendered);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_orders_and_summarizes() {
        let st = stats(vec![5.0, 1.0, 3.0, 2.0, 4.0]);
        assert_eq!(st.n, 5);
        assert_eq!(st.min_ms, 1.0);
        assert_eq!(st.max_ms, 5.0);
        assert_eq!(st.p50_ms, 3.0);
        assert!((st.mean_ms - 3.0).abs() < 1e-12);
    }

    #[test]
    fn fit_overhead_recovers_line() {
        // t[ms] = 0.2 + bytes / 30 GB/s payload -> bytes/1e6*... construct:
        // 30 GB/s = 30e9 B/s = 30e6 B/ms -> t = 0.2 + bytes / 30e6
        let points: Vec<(f64, f64)> = [256.0, 512.0, 1024.0, 4096.0, 16384.0]
            .iter()
            .map(|&kb| {
                let bytes = kb * 1024.0;
                (bytes, 0.2 + bytes / 30e6)
            })
            .collect();
        let (overhead_us, gbs) = fit_overhead(&points);
        assert!((overhead_us - 200.0).abs() < 1.0, "overhead {overhead_us}");
        assert!((gbs - 30.0).abs() < 0.1, "gbs {gbs}");
    }

    #[test]
    fn fit_overhead_degenerate() {
        let (a, b) = fit_overhead(&[(1.0, 1.0)]);
        assert!(a.is_nan() && b.is_nan());
        let (a, b) = fit_overhead(&[]);
        assert!(a.is_nan() && b.is_nan());
    }

    #[test]
    fn json_log_renders_comma_separated_objects() {
        let mut j = JsonLog::default();
        j.add("\"a\": 1".into());
        j.add("\"b\": 2".into());
        let r = j.render();
        assert!(r.starts_with("{\n  \"a\": 1,\n  \"b\": 2\n}\n"));
    }

    #[test]
    fn fmt_kb_units() {
        assert_eq!(fmt_kb(512), "512 B");
        assert_eq!(fmt_kb(4096), "4.0 KB");
        assert_eq!(fmt_kb(1 << 20), "1.0 MB");
    }
}
