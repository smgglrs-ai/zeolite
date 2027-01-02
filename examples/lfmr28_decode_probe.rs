//! lfmr28-decode-probe — the DECODE blob's single-step runner (the r28
//! wave-4 probe's arm 1, the decode per-position immunity test,
//! zeolite#1 next-decision item 1a).
//!
//! THE PROBE: the r27 bracket decoded the shared defect as the
//! embedding dequant's constant-128 zero-point substitution — but the
//! recorded "decode immunity" verdicts were stream-level (argmax-stable
//! greedy parity), and token 1 (zp 77, dz −51) WAS in the r15/r26
//! decode prompts. This runner stages ONE decode step on the FROZEN
//! decode blob (1cc0c07a…, read-only execution — the r26 protocol's
//! own artifact): input_ids [1,1] = the chosen token, position_ids
//! [1,1] = the chosen absolute position, the right-anchored
//! mask_for(pos+1), ZERO state — and dumps EVERY output buffer. The
//! first decode step's present-K row at the current slot is a direct
//! linear function of the token's embedding row (through layer 0's
//! conv band and the attention projections): if the zp substitution
//! fires in the decode graph, token 1's K row decorrelates from the
//! CPU truth exactly as the prefill's row 0 did (the 0.20-class
//! fingerprint); if the decode graph is genuinely immune, the row
//! computes clean. The control: a low-dz token (810, zp 127, dz −1)
//! computes clean in either world.
//!
//! The BlobRuntime is the lfmr26_band_probe.rs form verbatim (the same
//! pub zeolite exec surface), trimmed to the decode contract.
//!
//! Usage:
//!   cargo run --release --example lfmr28_decode_probe -- \
//!       --blob <decode.blob> --token <T> [--pos <P>] --out <dump-dir>
//!
//! Staging (the r15 two-blob probe's decode_step contract):
//!   - input_ids: the single token;
//!   - position_ids: the absolute position (default 0);
//!   - attention_mask: right-anchored mask_for(pos + 1) over the
//!     1152-slot window;
//!   - the 12 past-KV + 10 conv-state inputs: ZEROED (the loader's
//!     alloc-zeroing — the fresh-context first step).
//!
//! Output: every Output-typed argument buffer written to
//! <out>/arg{idx}_<sanitized-name>.f32 (raw device bytes) plus
//! <out>/manifest.tsv (idx, name, dims, precision, bytes) and a
//! stdout JSON summary.

use std::os::raw::c_void;
use std::sync::Arc;

use zeolite::elf_parser::{
    Graph, GraphDesc, ZeGraphArgumentPrecision, ZeGraphArgumentType, ZeGraphFormat,
};
use zeolite::vpu::buffer_object::{BoType, Location};
use zeolite::vpu::command::inference_execute::VpuInferenceExecute;
use zeolite::vpu::command::job::VpuJob;
use zeolite::vpu::command_queue::{self, Priority, VpuDeviceQueue};
use zeolite::vpu::device_context::VpuDeviceContext;
use zeolite::vpu::device_factory::DeviceFactory;
use zeolite::vpu::driver_api::VpuDriverApi;
use zeolite::vpu::os_interface::{OsInterface, OsInterfaceImp};
use zeolite::vpux_hpi;

const TIMEOUT_MS: u64 = 120_000;

fn cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn prec_size(p: ZeGraphArgumentPrecision) -> usize {
    use ZeGraphArgumentPrecision::*;
    match p {
        Int64 => 8,
        Fp32 | Uint32 | Int32 => 4,
        Fp16 | Bf16 | Uint16 | Int16 => 2,
        Uint8 | Int8 => 1,
        other => panic!("unsupported device precision {other:?}"),
    }
}

fn elem_count(dims: &[u32], n: usize) -> u64 {
    let mut elems: u64 = 1;
    for &d in &dims[..n] {
        elems *= d as u64;
    }
    elems
}

/// One loaded blob + its IO buffers + the exec machinery (the
/// lfmr26_band_probe.rs BlobRuntime, verbatim).
struct BlobRuntime {
    ctx: Arc<VpuDeviceContext>,
    graph: Graph,
    queue: Box<dyn VpuDeviceQueue>,
    bufs: Vec<*mut c_void>,
    sizes: Vec<usize>,
    prec: Vec<ZeGraphArgumentPrecision>,
    names: Vec<String>,
    kinds: Vec<ZeGraphArgumentType>,
    dims: Vec<(u32, [u32; 8])>,
}

impl BlobRuntime {
    fn load(ctx: &Arc<VpuDeviceContext>, blob_path: &str) -> Result<BlobRuntime, String> {
        let blob_bytes =
            std::fs::read(blob_path).map_err(|e| format!("read blob '{blob_path}': {e}"))?;
        let mut log = String::new();
        let mut graph = Graph::new(
            ctx.clone(),
            GraphDesc {
                format: ZeGraphFormat::Native,
                flags: 0,
                input: blob_bytes,
            },
        );
        let factory: zeolite::elf_parser::HostParsedInferenceFactory = vpux_hpi::hpi_factory;
        graph
            .initialize(&mut log, &factory)
            .map_err(|e| format!("graph initialize failed: {e:?} (log: {log})"))?;
        let props = graph.argument_properties().to_vec();
        let mut bufs = Vec::with_capacity(props.len());
        let mut sizes = Vec::with_capacity(props.len());
        let mut prec = Vec::with_capacity(props.len());
        let mut names = Vec::with_capacity(props.len());
        let mut kinds = Vec::with_capacity(props.len());
        let mut dims = Vec::with_capacity(props.len());
        for prop in &props {
            let elems = elem_count(&prop.dims, prop.dims_count as usize);
            let psz = prec_size(prop.device_precision);
            let bytes = (elems as usize) * psz;
            let ptr = ctx.create_mem_alloc(bytes, BoType::CACHED_DMA, Location::Internal);
            if ptr.is_null() {
                return Err("user buffer alloc failed".into());
            }
            unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, bytes) };
            bufs.push(ptr);
            sizes.push(bytes);
            prec.push(prop.device_precision);
            names.push(cstr(&prop.name));
            kinds.push(prop.type_);
            dims.push((prop.dims_count, prop.dims));
        }
        let queue = command_queue::create(
            ctx.as_ref(),
            Priority::Normal,
            command_queue::mode_flags::DEFAULT,
        )
        .ok_or("VPUDeviceQueue::create failed")?;
        // bind the user pointers BEFORE parser_initialize (the
        // exec-graph order: the sections land in NPU memory against
        // the registered buffers)
        for (i, &ptr) in bufs.iter().enumerate() {
            graph.set_argument_property(i as u32, ptr as usize);
        }
        graph
            .parser_initialize()
            .map_err(|e| format!("parser initialize failed: {e:?}"))?;
        Ok(BlobRuntime {
            ctx: ctx.clone(),
            graph,
            queue,
            bufs,
            sizes,
            prec,
            names,
            kinds,
            dims,
        })
    }

    fn idx(&self, name: &str) -> Result<usize, String> {
        self.names
            .iter()
            .position(|a| a == name)
            .ok_or_else(|| format!("no argument '{name}' in the blob"))
    }

    fn write_i64(&mut self, idx: usize, values: &[i64]) {
        assert_eq!(self.prec[idx], ZeGraphArgumentPrecision::Int64);
        assert!(self.sizes[idx] >= values.len() * 8, "i64 buffer overflow");
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.bufs[idx] as *mut i64,
                values.len(),
            );
        }
    }

    fn exec(&mut self) -> Result<(), String> {
        let cmd: Arc<VpuInferenceExecute> = self
            .graph
            .allocate_graph_execute_command(None)
            .ok_or("createInferenceExecuteCommand failed")?;
        let mut job = VpuJob::new(self.ctx.clone());
        if !job.append_command(cmd) {
            return Err("append command failed".into());
        }
        if !job.close_commands() {
            return Err("close commands failed".into());
        }
        let preemption = if self.ctx.is_preemption_buffer_supported() {
            self.ctx.preemption_cache_acquire()
        } else {
            None
        };
        if !job.update_on_submit() {
            return Err("update on submit failed".into());
        }
        if let Some(preempt) = &preemption {
            job.add_preemption_buffer(preempt);
        }
        if !self.queue.submit(&mut job) {
            return Err("queue submit failed".into());
        }
        let deadline = monotonic_deadline_ns(TIMEOUT_MS);
        if !job.wait_for_completion(deadline) {
            return Err("waitForCompletion failed (deadline)".into());
        }
        if !job.is_success() {
            return Err(format!("job status {}", job.get_status()));
        }
        Ok(())
    }
}

fn monotonic_deadline_ns(timeout_ms: u64) -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec + (timeout_ms as i64) * 1_000_000
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    fn opt(args: &mut Vec<String>, name: &str) -> Option<String> {
        let pos = args.iter().position(|a| a == name)?;
        let v = args.remove(pos + 1);
        args.remove(pos);
        Some(v)
    }
    let blob = opt(&mut args, "--blob").expect("--blob <path>");
    let token: u32 = opt(&mut args, "--token")
        .expect("--token <T>")
        .parse()
        .expect("--token");
    let pos: usize = opt(&mut args, "--pos")
        .map(|v| v.parse().expect("--pos"))
        .unwrap_or(0);
    let out_dir = opt(&mut args, "--out").expect("--out <dir>");
    let window = 1152usize;

    // open the device (the lfmr26_band_probe main() pattern)
    let osi: Arc<dyn OsInterface> = Arc::new(OsInterfaceImp);
    let devices = DeviceFactory::create_devices(osi.clone());
    if devices.is_empty() {
        eprintln!("no VPU device found (need /dev/accel/accel0)");
        std::process::exit(1);
    }
    let hw_info = devices[0].get_hw_info().clone();
    let drv_api = VpuDriverApi::open_driver_api("/dev/accel/accel0".to_string(), osi)
        .expect("open driver api failed");
    let ctx: Arc<VpuDeviceContext> = Arc::new(VpuDeviceContext::new(drv_api, hw_info));
    let mut rt = BlobRuntime::load(&ctx, &blob).expect("load the blob");

    // the staging: ONE token at the absolute position, the
    // right-anchored mask_for(pos + 1), zero state (the loader's
    // alloc-zeroing)
    rt.write_i64(rt.idx("input_ids").expect("input_ids"), &[token as i64]);
    rt.write_i64(rt.idx("position_ids").expect("position_ids"), &[pos as i64]);
    let n_valid = pos + 1;
    let mask: Vec<i64> = (0..window)
        .map(|j| if j + n_valid >= window { 1 } else { 0 })
        .collect();
    rt.write_i64(rt.idx("attention_mask").expect("attention_mask"), &mask);

    // exec + dump EVERY output buffer
    rt.exec().expect("exec the decode step");
    std::fs::create_dir_all(&out_dir).unwrap();
    let mut manifest = String::from("# idx\ttype\tprecision\tdims\tbytes\tname\n");
    let mut dumped = 0usize;
    for i in 0..rt.names.len() {
        if rt.kinds[i] != ZeGraphArgumentType::Output {
            continue;
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(rt.bufs[i] as *const u8, rt.sizes[i]) }.to_vec();
        let (dc, dims) = rt.dims[i];
        let dim_str = dims[..dc as usize]
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("x");
        let path = format!("{out_dir}/arg{i}_{}.f32", sanitize(&rt.names[i]));
        std::fs::write(&path, &bytes).unwrap();
        manifest.push_str(&format!(
            "{}\t{:?}\t{:?}\t{}\t{}\t{}\n",
            i, rt.kinds[i], rt.prec[i], dim_str, rt.sizes[i], rt.names[i]
        ));
        dumped += 1;
    }
    std::fs::write(format!("{out_dir}/manifest.tsv"), manifest).unwrap();
    println!(
        "{{\"blob\": \"{blob}\", \"token\": {token}, \"pos\": {pos}, \"mask_sum\": {}, \"outputs_dumped\": {dumped}, \"out\": \"{out_dir}\"}}",
        mask.iter().sum::<i64>()
    );
}
