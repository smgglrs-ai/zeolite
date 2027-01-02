//! lfmr26-band-probe — the conv band's INTERMEDIATE-EXPOSURE runner
//! (the r26 wave-2 probe's step 6, the shared conv-path defect hunt).
//!
//! THE PROBE: the band-exposure patch (scripts/lfmr26-bandx-patch.py)
//! adds three Results to the genai-pf16 export — the pre-conv gate's
//! output (conv_in [1,2048,16]), the Concat (state ‖ conv_in
//! [1,2048,19]) and the depthwise GroupConvolution's output
//! ([1,2048,17]) — so the band's intermediates become graph outputs a
//! compiled blob must materialize. This runner executes ONE such
//! patched blob on the NPU with the r26 two-carrier protocol's own
//! staging (the lfmr15_two_blob probe's form, one full 16-token chunk)
//! and dumps EVERY output buffer to .f32 files — the main outputs
//! (the continuity check: the L0-K per-row fingerprint must reproduce
//! the recorded corruption) plus the three band exposures (the
//! measurement: blob-vs-CPU per stage).
//!
//! The BlobRuntime here is the lfmr15_two_blob.rs form (the same pub
//! zeolite exec surface), trimmed to the probe's single-graph need:
//! load, stage, exec, dump. Nothing is read from the band's outputs
//! in-process — the analysis is scripts/lfmr26-bandx-diff.py's, over
//! the dumped files.
//!
//! Usage:
//!   cargo run --release --example lfmr26_band_probe -- \
//!       --blob <bandx.blob> --tokens <16-token file> --base <N> \
//!       [--mask <1152-slot file>] [--seed <seed-dir>] --out <dump-dir>
//!
//! Staging (the seedgen/two-carrier contract):
//!   - input_ids: the 16 tokens verbatim in the chunk's rows (a full
//!     chunk — all 16 rows real), zero-padded head rows never occur;
//!   - position_ids: base..base+16 (absolute positions);
//!   - attention_mask: --mask verbatim when given (the zs-c2 two-band
//!     form), else the right-anchored mask_for(base+16);
//!   - the 12 past-KV + 10 conv-state inputs: ZEROED (the zs stagings)
//!     or overwritten from --seed's past_k{n}.f32 / past_v{n}.f32 /
//!     conv{n}.f32 (the rolled-past layout, the r15 --seed-state form).
//!
//! Output: every Output-typed argument buffer written to
//! <out>/arg{idx}_<sanitized-name>.f32 (raw device bytes) plus
//! <out>/manifest.tsv (idx, name, dims, precision, bytes) and a
//! stdout JSON summary.

use std::io::Read;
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
/// lfmr15_two_blob.rs BlobRuntime, single-graph form).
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

    fn copy_in(&mut self, idx: usize, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.sizes[idx], "buffer size mismatch on seed");
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.bufs[idx] as *mut u8, bytes.len());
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

fn read_tokens_file(path: &str) -> Result<Vec<u32>, String> {
    let mut s = String::new();
    std::fs::File::open(path)
        .map_err(|e| format!("open '{path}': {e}"))?
        .read_to_string(&mut s)
        .map_err(|e| format!("read '{path}': {e}"))?;
    s.split_whitespace()
        .map(|t| t.parse().map_err(|e| format!("token '{t}': {e}")))
        .collect()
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
    let tokens_path = opt(&mut args, "--tokens").expect("--tokens <file>");
    let base: usize = opt(&mut args, "--base")
        .map(|v| v.parse().expect("--base"))
        .unwrap_or(0);
    let mask_path = opt(&mut args, "--mask");
    let seed_dir = opt(&mut args, "--seed");
    let out_dir = opt(&mut args, "--out").expect("--out <dir>");
    let chunk = 16usize;
    let window = 1152usize;

    // open the device (the lfmr15_two_blob main() pattern)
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

    // the staging (the seedgen/two-carrier contract): a FULL chunk
    let tokens = read_tokens_file(&tokens_path).expect("read --tokens");
    assert_eq!(
        tokens.len(),
        chunk,
        "the band probe stages a full 16-token chunk"
    );
    let ids: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
    let positions: Vec<i64> = (base..base + chunk).map(|p| p as i64).collect();
    let mask: Vec<i64> = match &mask_path {
        Some(p) => {
            let m: Vec<i64> = std::fs::read_to_string(p)
                .expect("read --mask")
                .split_whitespace()
                .map(|t| t.parse().expect("--mask token"))
                .collect();
            assert_eq!(m.len(), window, "--mask must be window-sized");
            m
        }
        None => {
            // the right-anchored mask_for(base + chunk)
            let n_valid = base + chunk;
            (0..window)
                .map(|j| if j + n_valid >= window { 1 } else { 0 })
                .collect()
        }
    };
    rt.write_i64(rt.idx("input_ids").expect("input_ids"), &ids);
    rt.write_i64(rt.idx("position_ids").expect("position_ids"), &positions);
    rt.write_i64(rt.idx("attention_mask").expect("attention_mask"), &mask);
    // the state inputs are ZERO (the loader's alloc-zeroing); --seed
    // overwrites them with the deposited layout
    let mut seeded = 0usize;
    if let Some(dir) = &seed_dir {
        for n in 0..6 {
            let k = rt.idx(&format!("past_key_values.{n}.key")).unwrap();
            let bytes = std::fs::read(format!("{dir}/past_k{n}.f32"))
                .unwrap_or_else(|e| panic!("read '{dir}/past_k{n}.f32': {e}"));
            rt.copy_in(k, &bytes);
            let v = rt.idx(&format!("past_key_values.{n}.value")).unwrap();
            let bytes = std::fs::read(format!("{dir}/past_v{n}.f32"))
                .unwrap_or_else(|e| panic!("read '{dir}/past_v{n}.f32': {e}"));
            rt.copy_in(v, &bytes);
            seeded += 2;
        }
        for n in 0..10 {
            let c = rt.idx(&format!("cache_params.past.conv.{n}")).unwrap();
            let bytes = std::fs::read(format!("{dir}/conv{n}.f32"))
                .unwrap_or_else(|e| panic!("read '{dir}/conv{n}.f32': {e}"));
            rt.copy_in(c, &bytes);
            seeded += 1;
        }
    }

    // exec + dump EVERY output buffer
    rt.exec().expect("exec the chunk");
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
        "{{\"blob\": \"{blob}\", \"tokens\": {tokens:?}, \"base\": {base}, \"mask_sum\": {}, \"seeded\": {seeded}, \"outputs_dumped\": {dumped}, \"out\": \"{out_dir}\"}}",
        mask.iter().sum::<i64>()
    );
}
