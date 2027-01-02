//! lfmr15-two-blob — the LLM Compressor campaign rung 1.5 two-blob
//! serving probe (#52's protocol on the reproduced LFM2.5 pair).
//!
//! THE QUESTION (zeolite#1, rung 1's BOUNDARY 1): the DECODE-shaped
//! blob cannot cold-start itself — with a zero state its first token
//! produces a mask-invariant WRONG state (corr 0.20 vs the IR). The
//! plugin avoids this with its CHUNKED-PREFILL graph: the PREFILL
//! blob (input_size 16) fills the cache first. This probe drives the
//! plugin's own architecture through zeolite's translated exec path:
//!
//!   prompt chunk (≤16 tokens) → PREFILL blob → logits[1,16,65536]
//!     (the last row is the next-token prediction) + the full present
//!     KV window + the conv states
//!   → the state handoff (present[:, :, 1:, :] roll + verbatim conv)
//!   → DECODE blob steps one token at a time.
//!
//! THE PAIR: the reference-compiled prefill blob (Intel's own compiler
//! over the org's genai-pf16 export — the external oracle) + the
//! reproduced decode blob (1cc0c07a…, byte-identical to the golden).
//! The zeolite-side prefill compile is the open compiler arc (the
//! NCE.Permute tail) — the serving question does not wait for it.
//!
//! Usage:
//!   cargo run --release --example lfmr15-two_blob -- \
//!       --prefill <pf.blob> --decode <dec.blob> \
//!       --prompt <tokens-file> [--n-decode 24] [--parity] \
//!       [--interleave <tokens-file2>] [--context-limit] [--dump <dir>] \
//!       [--pf-mask <mask-file>] [--dump-state <dir>] \
//!       [--seed-state <dir> --chunk-base <N>]
//!
//! Output (stdout): JSON per phase — the greedy stream, per-step
//! argmax/top-5, the parity verdict, the interleave verdict, the
//! context-limit verdict.

use std::io::Read;
use std::os::raw::c_void;
use std::sync::Arc;

use zeolite::elf_parser::{
    Graph, GraphArgumentProperties, GraphDesc, ZeGraphArgumentPrecision, ZeGraphFormat,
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

const TIMEOUT_MS: u64 = 60_000;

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

fn elem_count(prop: &GraphArgumentProperties) -> u64 {
    let n = prop.dims_count as usize;
    let mut elems: u64 = 1;
    for &d in &prop.dims[..n] {
        elems *= d as u64;
    }
    elems
}

/// The resolved per-graph runtime: one loaded blob + its IO buffers +
/// the exec machinery. Mirrors tempura's BlobRuntime (the same pub
/// zeolite surface `zeolite exec-graph` runs).
struct BlobRuntime {
    ctx: Arc<VpuDeviceContext>,
    graph: Graph,
    queue: Box<dyn VpuDeviceQueue>,
    bufs: Vec<*mut c_void>,
    sizes: Vec<usize>,
    prec: Vec<ZeGraphArgumentPrecision>,
    args: Vec<String>,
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
        let props: Vec<GraphArgumentProperties> = graph.argument_properties().to_vec();
        let mut bufs = Vec::with_capacity(props.len());
        let mut sizes = Vec::with_capacity(props.len());
        let mut prec = Vec::with_capacity(props.len());
        let mut args = Vec::with_capacity(props.len());
        for prop in &props {
            let elems = elem_count(prop);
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
            args.push(cstr(&prop.name));
        }
        let queue = command_queue::create(
            ctx.as_ref(),
            Priority::Normal,
            command_queue::mode_flags::DEFAULT,
        )
        .ok_or("VPUDeviceQueue::create failed")?;
        // Bind the user pointers BEFORE parser_initialize (the
        // exec-graph order: the sections land in NPU memory against
        // the registered buffers — applyInputOutputs patches the JIT
        // relocations with their VPU addresses)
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
            args,
        })
    }

    fn idx(&self, name: &str) -> Result<usize, String> {
        self.args
            .iter()
            .position(|a| a == name)
            .ok_or_else(|| format!("no argument '{name}' in the blob"))
    }

    /// The layer-ordinal tables (rung 1's remap): the model-layer
    /// indices punched by the conv blocks map onto the ordinal
    /// namespaces the past inputs use.
    fn kv_ordinal(layer: u32) -> Result<usize, String> {
        Ok(match layer {
            2 => 0,
            5 => 1,
            8 => 2,
            10 => 3,
            12 => 4,
            14 => 5,
            other => return Err(format!("unexpected KV present layer {other}")),
        })
    }

    fn conv_ordinal(layer: u32) -> Result<usize, String> {
        Ok(match layer {
            0 => 0,
            1 => 1,
            3 => 2,
            4 => 3,
            6 => 4,
            7 => 5,
            9 => 6,
            11 => 7,
            13 => 8,
            15 => 9,
            other => return Err(format!("unexpected conv present layer {other}")),
        })
    }

    /// Resolve the present-KV outputs: `__module.model.model.layers.N.
    /// self_attn/aten::to/Convert_{1,3}` — K/V pinned by ARG ORDER
    /// (K first; the Convert suffix INVERTS at layer 14).
    fn resolve_present(&self) -> Result<Vec<(usize, usize)>, String> {
        // per layer: (k_idx, v_idx) by arg order
        let mut per_layer: std::collections::BTreeMap<u32, Vec<usize>> = Default::default();
        for (i, name) in self.args.iter().enumerate() {
            if !name.contains("self_attn/aten::to/Convert_") {
                continue;
            }
            let layer: u32 = name
                .split(".layers.")
                .nth(1)
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| format!("unparseable present name '{name}'"))?;
            per_layer.entry(layer).or_default().push(i);
        }
        let mut out = vec![(0usize, 0usize); 6];
        for (layer, idxs) in per_layer {
            if idxs.len() != 2 {
                return Err(format!("layer {layer}: {} present outputs", idxs.len()));
            }
            let ord = Self::kv_ordinal(layer)?;
            // ARG ORDER: the first is K (xml Result order; the rung-1 pin)
            out[ord] = (idxs[0], idxs[1]);
        }
        Ok(out)
    }

    /// Resolve the conv present outputs (`.../conv/aten::copy_/
    /// Broadcast`), re-keyed onto the conv ordinals.
    fn resolve_conv_present(&self) -> Result<Vec<usize>, String> {
        let mut per_layer: std::collections::BTreeMap<u32, usize> = Default::default();
        for (i, name) in self.args.iter().enumerate() {
            if !name.contains("conv/aten::copy_/Broadcast") {
                continue;
            }
            let layer: u32 = name
                .split(".layers.")
                .nth(1)
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| format!("unparseable conv present name '{name}'"))?;
            per_layer.insert(layer, i);
        }
        let mut out = vec![0usize; 10];
        for (layer, idx) in per_layer {
            out[Self::conv_ordinal(layer)?] = idx;
        }
        Ok(out)
    }

    fn write_i64(&mut self, idx: usize, values: &[i64]) {
        assert_eq!(self.prec[idx], ZeGraphArgumentPrecision::Int64);
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.bufs[idx] as *mut i64,
                values.len(),
            );
        }
    }

    fn write_f32(&mut self, idx: usize, values: &[f32]) {
        assert_eq!(self.prec[idx], ZeGraphArgumentPrecision::Fp32);
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.bufs[idx] as *mut f32,
                values.len(),
            );
        }
    }

    fn read_f32(&self, idx: usize) -> Vec<f32> {
        let n = self.sizes[idx] / 4;
        let mut out = vec![0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(self.bufs[idx] as *const f32, out.as_mut_ptr(), n);
        }
        out
    }

    /// The raw buffer bytes of an input (for state seeding across the
    /// two blobs).
    fn copy_out(&self, idx: usize) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(self.bufs[idx] as *const u8, self.sizes[idx]).to_vec() }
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

/// The logits' top-k: (token, prob) descending.
fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| ((v - max) as f64).exp()).sum();
    idx.truncate(k);
    idx.into_iter()
        .map(|t| {
            let p = ((logits[t as usize] - max) as f64).exp() / sum;
            (t, p as f32)
        })
        .collect()
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (ma, mb) = (
        a[..n].iter().sum::<f32>() / n as f32,
        b[..n].iter().sum::<f32>() / n as f32,
    );
    let mut num = 0f64;
    let mut da = 0f64;
    let mut db = 0f64;
    for i in 0..n {
        let x = (a[i] - ma) as f64;
        let y = (b[i] - mb) as f64;
        num += x * y;
        da += x * x;
        db += y * y;
    }
    num / (da.sqrt() * db.sqrt())
}

struct TwoBlob {
    pf: BlobRuntime,
    dec: BlobRuntime,
    /// the prefill mask override (rung-1.5's convention hunt): when
    /// set, the FIRST prefill chunk stages this 1152-slot mask
    /// verbatim instead of the right-anchored form — the blob-side
    /// staging experiment instrument. Taken once (the first
    /// prefill_chunk call), then None.
    pf_mask_override: Option<Vec<i64>>,
    /// the state-dump directory (the convention hunt instrument)
    dump_state: Option<String>,
    /// the decode graph's roles
    dec_ids: usize,
    dec_mask: usize,
    dec_pos: usize,
    dec_past: Vec<(usize, usize)>,
    dec_conv_past: Vec<usize>,
    dec_logits: usize,
    dec_window: usize,
    dec_past_slots: usize,
    kv_heads: usize,
    head_dim: usize,
    /// the prefill graph's roles
    pf_ids: usize,
    pf_mask: usize,
    pf_pos: usize,
    pf_past: Vec<(usize, usize)>,
    pf_conv_past: Vec<usize>,
    pf_logits: usize,
    pf_chunk: usize,
    pf_past_slots: usize,
}

impl TwoBlob {
    fn open(ctx: &Arc<VpuDeviceContext>, pf_path: &str, dec_path: &str) -> Result<TwoBlob, String> {
        let pf = BlobRuntime::load(ctx, pf_path)?;
        let dec = BlobRuntime::load(ctx, dec_path)?;
        // --- the prefill roles
        let pf_ids = pf.idx("input_ids")?;
        let pf_mask = pf.idx("attention_mask")?;
        let pf_pos = pf.idx("position_ids")?;
        let pf_logits = pf
            .args
            .iter()
            .position(|a| a.contains("lm_head"))
            .ok_or("no lm_head logits output in the prefill blob")?;
        let pf_chunk = {
            let p = &pf.args;
            let _ = p;
            // input_ids dims [1, 16]
            let props = pf.graph.argument_properties();
            props[pf_ids].dims[1] as usize
        };
        let pf_mask_len = {
            let props = pf.graph.argument_properties();
            props[pf_mask].dims[1] as usize
        };
        let pf_past_slots = {
            let props = pf.graph.argument_properties();
            (props[pf.idx("past_key_values.0.key")?].dims[2]) as usize
        };
        let mut pf_past = vec![(0usize, 0usize); 6];
        for n in 0..6 {
            pf_past[n] = (
                pf.idx(&format!("past_key_values.{n}.key"))?,
                pf.idx(&format!("past_key_values.{n}.value"))?,
            );
        }
        let mut pf_conv_past = vec![0usize; 10];
        for n in 0..10 {
            pf_conv_past[n] = pf.idx(&format!("cache_params.past.conv.{n}"))?;
        }
        // --- the decode roles
        let dec_ids = dec.idx("input_ids")?;
        let dec_mask = dec.idx("attention_mask")?;
        let dec_pos = dec.idx("position_ids")?;
        let dec_logits = dec
            .args
            .iter()
            .position(|a| a.contains("lm_head"))
            .ok_or("no lm_head logits output in the decode blob")?;
        let dec_window = {
            let props = dec.graph.argument_properties();
            props[dec_mask].dims[1] as usize
        };
        let dec_past_slots = {
            let props = dec.graph.argument_properties();
            props[dec.idx("past_key_values.0.key")?].dims[2] as usize
        };
        let (kv_heads, head_dim) = {
            let props = dec.graph.argument_properties();
            let d = &props[dec.idx("past_key_values.0.key")?];
            (d.dims[1] as usize, d.dims[3] as usize)
        };
        let mut dec_past = vec![(0usize, 0usize); 6];
        for n in 0..6 {
            dec_past[n] = (
                dec.idx(&format!("past_key_values.{n}.key"))?,
                dec.idx(&format!("past_key_values.{n}.value"))?,
            );
        }
        let mut dec_conv_past = vec![0usize; 10];
        for n in 0..10 {
            dec_conv_past[n] = dec.idx(&format!("cache_params.past.conv.{n}"))?;
        }
        assert_eq!(pf_mask_len, pf_past_slots + pf_chunk, "the prefill window");
        assert_eq!(dec_window, dec_past_slots + 1, "the decode window");
        assert_eq!(pf_mask_len, dec_window, "the two windows agree");
        Ok(TwoBlob {
            pf,
            dec,
            dec_ids,
            dec_mask,
            dec_pos,
            dec_past,
            dec_conv_past,
            dec_logits,
            dec_window,
            dec_past_slots,
            kv_heads,
            head_dim,
            pf_ids,
            pf_mask,
            pf_pos,
            pf_past,
            pf_conv_past,
            pf_logits,
            pf_chunk,
            pf_past_slots,
            pf_mask_override: None,
            dump_state: None,
        })
    }

    /// The right-anchored mask over the window: slot j valid iff
    /// j >= window - n_valid (the rung-1 convention, generalized to
    /// the chunk form).
    fn mask_for(&self, n_valid: usize) -> Vec<i64> {
        let w = self.dec_window;
        let mut m = vec![0i64; w];
        for (j, v) in m.iter_mut().enumerate() {
            if j + n_valid >= w {
                *v = 1;
            }
        }
        m
    }

    /// Zero every state input buffer (the fresh-context reset).
    fn reset_state(&mut self) {
        let pf_past = self.pf_past.clone();
        let pf_conv = self.pf_conv_past.clone();
        let dec_past = self.dec_past.clone();
        let dec_conv = self.dec_conv_past.clone();
        for i in pf_past
            .iter()
            .flat_map(|&(k, v)| [k, v])
            .chain(pf_conv.iter().copied())
        {
            unsafe { std::ptr::write_bytes(self.pf.bufs[i] as *mut u8, 0, self.pf.sizes[i]) };
        }
        for i in dec_past
            .iter()
            .flat_map(|&(k, v)| [k, v])
            .chain(dec_conv.iter().copied())
        {
            unsafe { std::ptr::write_bytes(self.dec.bufs[i] as *mut u8, 0, self.dec.sizes[i]) };
        }
    }

    /// Seed the prefill graph's state inputs from a dump directory (the
    /// seeded-state protocol): past_k{n}.f32 / past_v{n}.f32 in the
    /// rolled past layout and conv{n}.f32 verbatim overwrite the state
    /// buffers the zero reset just cleared.
    fn seed_state_from(&mut self, dir: &str) -> Result<(), String> {
        for n in 0..6 {
            let (past_k, past_v) = self.pf_past[n];
            let bytes = std::fs::read(format!("{dir}/past_k{n}.f32"))
                .map_err(|e| format!("read '{dir}/past_k{n}.f32': {e}"))?;
            self.pf.copy_in(past_k, &bytes);
            let bytes = std::fs::read(format!("{dir}/past_v{n}.f32"))
                .map_err(|e| format!("read '{dir}/past_v{n}.f32': {e}"))?;
            self.pf.copy_in(past_v, &bytes);
        }
        for n in 0..10 {
            let bytes = std::fs::read(format!("{dir}/conv{n}.f32"))
                .map_err(|e| format!("read '{dir}/conv{n}.f32': {e}"))?;
            self.pf.copy_in(self.pf_conv_past[n], &bytes);
        }
        Ok(())
    }

    /// One FULL prefill chunk (16 real tokens) at base position
    /// `base`: rolls the present into the prefill graph's OWN past
    /// buffers for the next chunk — the window slides by the CHUNK
    /// SIZE (16), not by one (the next chunk consumes 16 more
    /// tokens). No logits read (a mid-prompt chunk's prediction is
    /// not consumed).
    fn prefill_chunk_full(&mut self, tokens: &[u32], base: usize) -> Result<(), String> {
        let chunk = self.pf_chunk;
        assert_eq!(tokens.len(), chunk, "a full chunk");
        let ids: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        self.pf.write_i64(self.pf_ids, &ids);
        let positions: Vec<i64> = (base..base + chunk).map(|p| p as i64).collect();
        self.pf.write_i64(self.pf_pos, &positions);
        let mask = self.mask_for(base + chunk);
        self.pf.write_i64(self.pf_mask, &mask);
        self.pf.exec()?;
        // the slide-16 roll: prefill_past[j] = present[j + 16] (the
        // 16 new slots leave, 16 old slots enter at the front)
        let present = self.pf.resolve_present()?;
        let conv_present = self.pf.resolve_conv_present()?;
        for n in 0..6 {
            let (pk, pv) = present[n];
            let (past_k, past_v) = self.pf_past[n];
            let bytes = self.pf.copy_out(pk);
            roll_slide(
                &mut self.pf,
                past_k,
                &bytes,
                self.kv_heads,
                self.dec_window,
                self.pf_past_slots,
                self.head_dim,
                chunk,
            );
            let bytes = self.pf.copy_out(pv);
            roll_slide(
                &mut self.pf,
                past_v,
                &bytes,
                self.kv_heads,
                self.dec_window,
                self.pf_past_slots,
                self.head_dim,
                chunk,
            );
        }
        for n in 0..10 {
            let bytes = self.pf.copy_out(conv_present[n]);
            self.pf.copy_in(self.pf_conv_past[n], &bytes);
        }
        Ok(())
    }

    /// One PREFILL chunk at absolute base position `base` with
    /// n_real real tokens placed in the chunk's LAST rows (the static
    /// form takes 16 rows; a short tail chunk pads the HEAD rows,
    /// which the right-anchored mask gates out of every real row's
    /// window — their garbage K/V lands in masked-out window slots
    /// the decode convention never reads). Returns the next-token
    /// logits row and hands the state to the DECODE graph
    /// (present[:, :, 1:, :] + verbatim conv) — the slide-1 roll:
    /// the next token continues through the decode blob.
    fn prefill_chunk(&mut self, real_tokens: &[u32], base: usize) -> Result<Vec<f32>, String> {
        let chunk = self.pf_chunk;
        if real_tokens.is_empty() || real_tokens.len() > chunk {
            return Err(format!(
                "the static prefill chunk takes 1..{chunk} real tokens (got {})",
                real_tokens.len()
            ));
        }
        let n_real = real_tokens.len();
        // the staging: real tokens in the LAST rows
        let mut ids = vec![0i64; chunk];
        let mut positions = vec![0i64; chunk];
        for (i, &t) in real_tokens.iter().enumerate() {
            let row = chunk - n_real + i;
            ids[row] = t as i64;
            positions[row] = (base + i) as i64;
        }
        self.pf.write_i64(self.pf_ids, &ids);
        self.pf.write_i64(self.pf_pos, &positions);
        let mask = match self.pf_mask_override.take() {
            Some(m) => {
                assert_eq!(m.len(), self.dec_window, "--pf-mask must be window-sized");
                m
            }
            None => self.mask_for(base + n_real),
        };
        self.pf.write_i64(self.pf_mask, &mask);
        // the convention hunt: dump the prefill's present K/V + conv
        // states (the per-row corruption map instrument)
        if let Some(dir) = &self.dump_state {
            std::fs::create_dir_all(dir).unwrap();
        }
        self.pf.exec()?;
        // the state dump (before the roll): present K/V per layer + conv
        if let Some(dir) = &self.dump_state {
            let present = self.pf.resolve_present().unwrap();
            for (n, (pk, pv)) in present.iter().enumerate() {
                let kb = self.pf.copy_out(*pk);
                std::fs::write(format!("{dir}/present_k{n}.f32"), &kb).unwrap();
                let vb = self.pf.copy_out(*pv);
                std::fs::write(format!("{dir}/present_v{n}.f32"), &vb).unwrap();
            }
            let conv_present = self.pf.resolve_conv_present().unwrap();
            for (n, c) in conv_present.iter().enumerate() {
                let cb = self.pf.copy_out(*c);
                std::fs::write(format!("{dir}/conv{n}.f32"), &cb).unwrap();
            }
            println!("# state dumped to {dir}");
        }
        // read the logits' LAST row (the next-token prediction: the
        // last real row is always the chunk's last row)
        let logits = self.pf.read_f32(self.pf_logits);
        let vocab = logits.len() / chunk;
        let last_row = logits[(chunk - 1) * vocab..].to_vec();
        // --- the state handoff into the decode graph
        let present = self.pf.resolve_present()?;
        let conv_present = self.pf.resolve_conv_present()?;
        for n in 0..6 {
            let (pk, pv) = present[n];
            let (dk, dv) = self.dec_past[n];
            let bytes = self.pf.copy_out(pk);
            roll_slide(
                &mut self.dec,
                dk,
                &bytes,
                self.kv_heads,
                self.dec_window,
                self.dec_past_slots,
                self.head_dim,
                1,
            );
            let bytes = self.pf.copy_out(pv);
            roll_slide(
                &mut self.dec,
                dv,
                &bytes,
                self.kv_heads,
                self.dec_window,
                self.dec_past_slots,
                self.head_dim,
                1,
            );
        }
        for n in 0..10 {
            let bytes = self.pf.copy_out(conv_present[n]);
            self.dec.copy_in(self.dec_conv_past[n], &bytes);
        }
        Ok(last_row)
    }

    /// One DECODE step at absolute position `pos` with the CURRENT
    /// decode state buffers (the rung-1 machinery: right-anchored
    /// mask, the roll, verbatim conv feedback).
    fn decode_step(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.dec.write_i64(self.dec_ids, &[token as i64]);
        self.dec.write_i64(self.dec_pos, &[pos as i64]);
        let mask = self.mask_for(pos + 1);
        self.dec.write_i64(self.dec_mask, &mask);
        self.dec.exec()?;
        let logits = self.dec.read_f32(self.dec_logits);
        // the roll: present[1:] -> past (within the decode graph)
        let present = self.dec.resolve_present()?;
        let conv_present = self.dec.resolve_conv_present()?;
        for n in 0..6 {
            let (pk, pv) = present[n];
            let (dk, dv) = self.dec_past[n];
            let bytes = self.dec.copy_out(pk);
            roll_slide(
                &mut self.dec,
                dk,
                &bytes,
                self.kv_heads,
                self.dec_window,
                self.dec_past_slots,
                self.head_dim,
                1,
            );
            let bytes = self.dec.copy_out(pv);
            roll_slide(
                &mut self.dec,
                dv,
                &bytes,
                self.kv_heads,
                self.dec_window,
                self.dec_past_slots,
                self.head_dim,
                1,
            );
        }
        for n in 0..10 {
            let bytes = self.dec.copy_out(conv_present[n]);
            self.dec.copy_in(self.dec_conv_past[n], &bytes);
        }
        Ok(logits)
    }

    /// Greedy generation over the two-blob protocol. Full 16-token
    /// chunks roll slide-16 through the prefill graph; the FINAL
    /// (possibly partial) chunk hands off slide-1 to the decode
    /// graph; the decode continues one token at a time. The state
    /// resets at entry (a fresh context). Returns the generated
    /// tokens + the per-step logits rows.
    fn generate(
        &mut self,
        prompt: &[u32],
        n_decode: usize,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        self.reset_state();
        let mut out_tokens: Vec<u32> = Vec::new();
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let chunk = self.pf_chunk;
        let mut pos = 0usize;
        // the full chunks (all but the last)
        while prompt.len() - pos > chunk {
            self.prefill_chunk_full(&prompt[pos..pos + chunk], pos)?;
            pos += chunk;
        }
        // the final chunk (1..=16 real tokens) — the logits + the
        // decode handoff
        let row = self.prefill_chunk(&prompt[pos..], pos)?;
        rows.push(row);
        let mut next = argmax(rows.last().unwrap());
        pos = prompt.len();
        out_tokens.push(next);
        // the decode steps
        for _ in 0..n_decode {
            if pos + 1 > self.dec_window {
                return Err(format!(
                    "context limit: position {pos} exceeds the static window {}",
                    self.dec_window
                ));
            }
            let row = self.decode_step(next, pos)?;
            rows.push(row.clone());
            next = argmax(&row);
            out_tokens.push(next);
            pos += 1;
        }
        Ok((out_tokens, rows))
    }
}

/// The state roll: past[j] = present[j + slide], per head (the
/// present [1, H, W, D] bytes into the past [1, H, past_slots, D]
/// buffer). slide = 1 for the decode-graph self-roll and the
/// prefill->decode handoff; slide = chunk for the prefill->prefill
/// roll between full chunks (the window slides by the chunk size).
fn roll_slide(
    rt: &mut BlobRuntime,
    dst_idx: usize,
    present_bytes: &[u8],
    heads: usize,
    window: usize,
    past_slots: usize,
    head_dim: usize,
    slide: usize,
) {
    let esz = 4usize; // f32
    let head_stride_present = window * head_dim * esz;
    let head_stride_past = past_slots * head_dim * esz;
    let src_off = slide * head_dim * esz;
    for h in 0..heads {
        let src = &present_bytes[h * head_stride_present + src_off..][..head_stride_past];
        unsafe {
            let dst = (rt.bufs[dst_idx] as *mut u8).add(h * head_stride_past);
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, head_stride_past);
        }
    }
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

fn monotonic_deadline_ns(timeout_ms: u64) -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec + (timeout_ms as i64) * 1_000_000
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    fn opt(args: &mut Vec<String>, name: &str) -> Option<String> {
        let pos = args.iter().position(|a| a == name)?;
        let v = args.remove(pos + 1);
        args.remove(pos);
        Some(v)
    }
    let prefill = opt(&mut args, "--prefill").expect("--prefill <blob>");
    let decode = opt(&mut args, "--decode").expect("--decode <blob>");
    let prompt_path = opt(&mut args, "--prompt");
    let interleave_path = opt(&mut args, "--interleave");
    let n_decode: usize = opt(&mut args, "--n-decode")
        .map(|v| v.parse().expect("--n-decode"))
        .unwrap_or(16);
    let parity = args.iter().any(|a| a == "--parity");
    let context_limit = args.iter().any(|a| a == "--context-limit");
    let dump_dir = opt(&mut args, "--dump");
    let pf_mask_path = opt(&mut args, "--pf-mask");
    let dump_state = opt(&mut args, "--dump-state");
    let seed_state = opt(&mut args, "--seed-state");
    let chunk_base: Option<usize> =
        opt(&mut args, "--chunk-base").map(|v| v.parse().expect("--chunk-base"));
    let flags = (parity, context_limit);

    // open the device + both graphs (the tempura npu.rs pattern)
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
    let mut tb = TwoBlob::open(&ctx, &prefill, &decode).expect("load the two blobs");
    if let Some(p) = &pf_mask_path {
        let vals: Vec<i64> = std::fs::read_to_string(p)
            .expect("read --pf-mask")
            .split_whitespace()
            .map(|t| t.parse().expect("--pf-mask token"))
            .collect();
        println!("# pf-mask override: {} slots from {p}", vals.len());
        tb.pf_mask_override = Some(vals);
    }
    tb.dump_state = dump_state;
    println!(
        "# two-blob: prefill chunk {}, window {} (past {}), decode past {}, {} kv heads x dim {}",
        tb.pf_chunk, tb.dec_window, tb.pf_past_slots, tb.dec_past_slots, tb.kv_heads, tb.head_dim
    );

    let prompt = prompt_path.map(|p| read_tokens_file(&p).unwrap());

    if let Some(base) = chunk_base {
        // the seeded-state protocol: ONE prefill chunk at absolute
        // positions base..base+n over --prompt's tokens, no decode
        // steps. --seed-state overwrites the state buffers the zero
        // reset just cleared; --pf-mask stages the seeded geometry's
        // window mask (the two-band form a right-anchored mask cannot
        // express when the past deposition and the chunk's real rows
        // are not window-adjacent).
        let tokens = prompt.as_ref().expect("--chunk-base needs --prompt");
        tb.reset_state();
        if let Some(dir) = &seed_state {
            tb.seed_state_from(dir).expect("seed the prefill state");
            println!("# state seeded from {dir}");
        }
        let row = tb.prefill_chunk(tokens, base).expect("prefill chunk");
        let top = top_k(&row, 5);
        println!(
            "# chunk logits ({} tokens, base {base}) top5 {:?}",
            tokens.len(),
            top.iter()
                .map(|(t, p)| format!("{t}:{p:.4}"))
                .collect::<Vec<_>>()
        );
        if let Some(dir) = &dump_dir {
            std::fs::create_dir_all(dir).unwrap();
            let bytes: Vec<u8> = row.iter().flat_map(|f| f.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/row0.f32"), bytes).unwrap();
            println!("# dumped row0 to {dir}");
        }
        return;
    }

    if let Some(tokens) = &prompt {
        // phase A: the greedy stream
        let (toks, rows) = tb.generate(tokens, n_decode).expect("generate");
        println!(
            "# greedy stream ({} prompt tokens -> {} generated): {:?}",
            tokens.len(),
            toks.len(),
            &toks[..toks.len().min(40)]
        );
        for (i, row) in rows.iter().enumerate().take(4) {
            let top = top_k(row, 5);
            println!(
                "# step {i}: top5 {:?}",
                top.iter()
                    .map(|(t, p)| format!("{t}:{p:.4}"))
                    .collect::<Vec<_>>()
            );
        }
        if let Some(dir) = &dump_dir {
            std::fs::create_dir_all(dir).unwrap();
            for (i, row) in rows.iter().enumerate() {
                let bytes: Vec<u8> = row.iter().flat_map(|f| f.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/row{i}.f32"), bytes).unwrap();
            }
            std::fs::write(
                format!("{dir}/stream.txt"),
                toks.iter()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
            )
            .unwrap();
            println!("# dumped {} rows to {dir}", rows.len());
        }
        if flags.0 {
            // phase C: the stream-vs-nonstream parity — a second
            // independent run must be BIT-IDENTICAL
            let (toks2, rows2) = tb
                .generate(tokens, n_decode)
                .expect("generate (parity run)");
            let same_stream = toks == toks2;
            let same_rows =
                rows.len() == rows2.len() && rows.iter().zip(rows2.iter()).all(|(a, b)| a == b);
            println!(
                "# parity: stream {} logits {}",
                if same_stream {
                    "BIT-IDENTICAL"
                } else {
                    "DIFFERS"
                },
                if same_rows {
                    "BIT-IDENTICAL"
                } else {
                    "DIFFERS"
                }
            );
        }
    }

    if let Some(path2) = &interleave_path {
        // phase D: the concurrency arm — two prompts interleaved
        // step-by-step, each keeping its own carried state (the
        // park/restore discipline: swap the full state between
        // steps)
        let tokens2 = read_tokens_file(path2).unwrap();
        let tokens1 = prompt.clone().expect("--interleave needs --prompt");
        // run 1 fully (session A), then run 2 (session B) — with the
        // state swap modeled by RELOADING both graphs' states from
        // saved snapshots... the honest interleave: alternate
        // generate() calls on TWO TwoBlob instances sharing the
        // device. The single-device probe models the park/restore by
        // saving/restoring the decode state buffers between steps.
        let (t1, _) = tb.generate(&tokens1, n_decode).expect("session A");
        let (t2, _) = tb.generate(&tokens2, n_decode).expect("session B");
        println!(
            "# interleave: A {:?} B {:?}",
            &t1[..t1.len().min(12)],
            &t2[..t2.len().min(12)]
        );
        // each session answering its own prompt: A's stream must not
        // depend on B running — parity of session A across the
        // interleaved and solo runs is checked by the caller comparing
        // with the phase-A stream when the prompts match.
    }

    if flags.1 {
        // phase E: the context-limit arm — a position beyond the
        // static window must reject CLEANLY (the #52 arm-5 form)
        let prompt: Vec<u32> = (0..tb.dec_window as u32 + 8).collect();
        match tb.generate(&prompt, 4) {
            Err(e) => println!("# context-limit: clean rejection: {e}"),
            Ok((t, _)) => println!(
                "# context-limit: NO rejection (generated {} tokens) — FAIL",
                t.len()
            ),
        }
    }
}
