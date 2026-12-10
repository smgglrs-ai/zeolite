//! THE KV WINDOW DECODE BLOB — LLM ladder rung 3 (docs/llm-npu-gap.md
//! §2.1/§2.2/§3.3, docs/decode-window.md): the static-shape blob with
//! host-round-tripped KV buffers that makes multi-token generation
//! possible — the decode-side plumbing of a transformer, WITHOUT the
//! attention math (rung 4).
//!
//! THE WINDOW MODEL (the gap doc's §2, the OpenVINO plugin's design):
//! the NPU compiler DELETES ReadValue/Assign before codegen
//! (convert_assign_and_read_value.cpp rewrites them to extra network
//! inputs/outputs), so a decode step at sequence position t is a
//! STATELESS static-shape graph over a MAX_SEQ window: the KV history is
//! a DDR graph input (a JIT-relocated user buffer, exactly like the
//! MNIST input), the step's compute reads it, and the UPDATED KV (this
//! token's K/V projections) is a graph OUTPUT the host copies back and
//! appends — the round-trip the gap doc described. The real system fakes
//! sequence growth with an in-graph causal mask (Range/LessEqual/Select
//! zeroing the not-yet-written window); OUR first increment keeps the
//! window honest WITHOUT the mask ops (rung 4's vocabulary): the host
//! loop feeds the history [0..t] and appends at slot t, so every step
//! sees exactly the live prefix (a documented divergence — see
//! docs/decode-window.md §1).
//!
//! THE IO CONTRACT (the census: [2 KV heads, seq, 128] f16 per layer):
//! for the first blob, ONE kv pair at max_seq=8, hidden = 2 heads x 128
//! = 256 channels as the GEMM K. The kv_history input is
//! [kinds=2 (K,V)][heads][max_seq][head_dim] f16 flat — 2x2x8x128 = 4096
//! elements; the new_kv output is [kinds=2][heads][head_dim] = 512
//! elements (the K projection followed contiguously by the V projection,
//! one DMA out). Divergence from the mission's "[heads, 1, 128]": the
//! host append needs BOTH the K and the V of the pair, so the output
//! carries the pair (kinds-major); the history buffer likewise.
//!
//! THE IN-BLOB COMPUT (deliberately rung-3-simple):
//!   K = x . Wk  (rung-1 z=K MatMul, hidden -> heads*dim)
//!   V = x . Wv  (rung-1 z=K MatMul, hidden -> heads*dim)
//!   rms = RMSNorm(x)  (rung-2 prebuilt SHAVE kernel, pinned model)
//! with x the token embedding [1, hidden] f16 — a BRANCH: three
//! consumers of the DMA'd input (two DPU work items + one SHV
//! invocation), which the FFN chain emitter's linear topology could not
//! express. The KV history is DMA'd in every step (the DDR round-trip
//! read) but not yet consumed by compute — rung 4's QK^T/PV reads it.
//!
//! NUMERICS CONTRACT (bit-exact by construction, the session standard):
//! integer token inputs in [-4,4) x dyadic GEMM weights in [-8,8) x 2^-8
//! — every product and f32 partial sum is exact (numerators < 2^24), so
//! the projections are order-independent with a single PPE f32->f16
//! round; the RMSNorm row is an exact integer sum of squares + eps (the
//! domain where the kernel model is hardware-pinned bit-exact,
//! docs/shave-act-decode.md §3).
//!
//! Topology (virtual barrier ids, identity real-id map):
//!
//! ```text
//! list 0.0 (DDR DMA):
//!   d0..d3: the DPU/SHAVE task lists -> CMX; d4: tick -> b0 (enqueues
//!   the 2 DPU work items AND the SHV work item); d5: user token -> the
//!   activation region; d6: user kv_history -> the KV window region
//!   (cons b0, prod b1); per projection: KG data + table (prod b1);
//!   gamma (prod b1)
//! DPU work items (enqueued at b0):
//!   K proj: waits b1, posts b_k (writes the K half of new_kv)
//!   V proj: waits b1, posts b_v (writes the V half)
//! SHV work item (enqueued at b0):
//!   rms invocation: waits b1, posts b_rms
//! list 0.1 (CMX DMA):
//!   e0: new_kv (K||V contiguous) -> user output (cons b_k|b_v, prod
//!       b_final)
//!   e1: rms -> user output (cons b_rms, prod b_final; b_final has TWO
//!       producers)
//! ```

use crate::workload::{
    build_network_metadata_multi, build_platform_info, build_version_note, DmaDescriptor40xx,
    TensorRef, VpuManagedMappedInference, VpuMappedInference, VpuNNRTConfig, VpuTaskBarrierMap,
    VpuWorkItem, BLOB_MI_VERSION, DTYPE_FP16, ELF_LIB_ABI_VERSION,
};
use crate::workload_dpu::{
    VpuDPUInvariant, VpuDPUVariant, VpuTaskBarrierDependency, VpuTaskSchedulingBarrierConfig,
    VPU_WORKSPACE_BASE,
};
use crate::workload_dpu_gen::{
    align_up, gen_conv_invariant, gen_conv_variant, DpuCmxPlan, DpuTaskCfg,
};
use crate::workload_dpu_mm::{mm_weight, DpuMatMulSpec};
use crate::workload_shave::{
    golden_shv_rt_configs, SHAVE_KERNEL_ENTRY, SHAVE_PERF_PACKET_CMX_ADDR, SHAVE_PROFILING_BYTES,
};
use crate::workload_shave_act::{
    assemble_params_section, build_act_params, ffn_gamma, rms_reference, ShaveActSpec,
};

/// The token-embedding graph input (JIT, DDR): [1, hidden] f16.
pub const INPUT_TOKEN: &str = "token";
/// The KV-history graph input (JIT, DDR): [kinds=2][heads][max_seq][dim] f16.
pub const INPUT_KV_HISTORY: &str = "kv_history";
/// The updated-KV graph output (JIT, DDR): [kinds=2][heads][dim] f16 —
/// the K projection followed by the V projection, contiguous.
pub const OUTPUT_NEW_KV: &str = "new_kv";
/// The RMSNorm'd hidden state graph output (JIT, DDR): [1, hidden] f16.
pub const OUTPUT_RMS: &str = "rms_out";

/// The decode-window blob's shape parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeWindowSpec {
    /// The token embedding / hidden-state width — ALSO the GEMM K (the
    /// rung-3 shape: 2 KV heads x 128 head_dim = 256 channels).
    pub hidden: usize,
    /// The number of KV heads (GQA; the census model has 2).
    pub kv_heads: usize,
    /// The per-head dimension (the census: 128).
    pub head_dim: usize,
    /// The static window: the maximum number of KV slots the blob is
    /// compiled for (the plugin's MAX_PROMPT_LEN + MIN_RESPONSE_LEN
    /// analogue; the first blob: 8).
    pub max_seq: usize,
}

impl DecodeWindowSpec {
    /// The rung-3 gate shape: hidden 256 (2 heads x 128), max_seq 8.
    pub const fn gate() -> Self {
        Self {
            hidden: 256,
            kv_heads: 2,
            head_dim: 128,
            max_seq: 8,
        }
    }
    /// The projection output width (both K and V): heads x head_dim.
    pub fn proj_n(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// The kv_history input's element count: 2 kinds x heads x max_seq x dim.
    pub fn kv_elems(&self) -> usize {
        2 * self.kv_heads * self.max_seq * self.head_dim
    }
    /// The new_kv output's element count: 2 kinds x heads x dim.
    pub fn new_kv_elems(&self) -> usize {
        2 * self.kv_heads * self.head_dim
    }
    /// The flat index of KV slot (kind, head, seq) inside kv_history
    /// (kinds-major, then head, then seq, dim innermost — the append
    /// order the host loop writes and rung 4's attention will read).
    pub fn kv_index(&self, kind: usize, head: usize, seq: usize) -> usize {
        ((kind * self.kv_heads + head) * self.max_seq + seq) * self.head_dim
    }
    /// The flat index of (kind, head) inside new_kv.
    pub fn new_kv_index(&self, kind: usize, head: usize) -> usize {
        (kind * self.kv_heads + head) * self.head_dim
    }
    /// Appends one step's new_kv into the history buffer at slot `seq`
    /// — THE host-side append of the window mechanism (the conceptual
    /// Concat the gap doc's §1.3 describes; done on copy-back, no
    /// in-graph concat).
    pub fn kv_append(&self, history: &mut [u16], seq: usize, new_kv: &[u16]) {
        assert_eq!(history.len(), self.kv_elems(), "history buffer size");
        assert_eq!(new_kv.len(), self.new_kv_elems(), "new_kv buffer size");
        assert!(seq < self.max_seq, "seq {seq} outside the max_seq window");
        for kind in 0..2 {
            for head in 0..self.kv_heads {
                let dst = self.kv_index(kind, head, seq);
                let src = self.new_kv_index(kind, head);
                history[dst..dst + self.head_dim]
                    .copy_from_slice(&new_kv[src..src + self.head_dim]);
            }
        }
    }
}

/// The GEMM weight of projection `layer` (0 = K, 1 = V) at [n][k] — the
/// rung-1 dyadic class via `mm_weight`, so the integer-token contract
/// holds for both projections independently.
pub fn decode_weight(layer: usize, n: usize, k: usize) -> f32 {
    mm_weight(layer, n, k)
}

/// The RMSNorm gamma (per-channel) — the rung-2 dyadic class.
pub fn decode_gamma(i: usize) -> f32 {
    ffn_gamma(i)
}

/// The RMSNorm epsilon — f16-exact 2^-10 (the rung-2 gate value).
pub const DECODE_EPS: f32 = 0.0009765625;

// --- the CPU reference ------------------------------------------------------------------

/// One GEMV under the actual dataflow's numerics: f32 accumulation over
/// the whole K (the rung-3 shapes are unsplit — K <= 8192 — so a single
/// PPE f32->f16 round, exactly `matmul_reference`'s unsplit layer path).
fn gemv(layer: usize, k: usize, n: usize, x: &[u16]) -> Vec<u16> {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    assert_eq!(x.len(), k, "gemv input width");
    let mut y = vec![0u16; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for j in 0..k {
            acc += decode_weight(layer, i, j) * f16(x[j]);
        }
        y[i] = to_f16(acc);
    }
    y
}

/// One decode step's expected outputs: (new_kv, rms) under the pinned
/// kernel models — the K and V projections of the token, and the
/// RMSNorm'd hidden state (the rung-2 `rms_reference`: the f16-rounded
/// reciprocal step; exact for integer rows).
pub fn decode_reference(spec: &DecodeWindowSpec, token_f16: &[u16]) -> (Vec<u16>, Vec<u16>) {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    assert_eq!(token_f16.len(), spec.hidden, "token width");
    let n = spec.proj_n();
    let k_proj = gemv(0, spec.hidden, n, token_f16);
    let v_proj = gemv(1, spec.hidden, n, token_f16);
    let new_kv: Vec<u16> = k_proj.into_iter().chain(v_proj).collect();
    // RMSNorm: the row-wide f32 sum of squares + eps (an exact integer
    // for integer tokens under any order), then the pinned per-element
    // model.
    let mut acc = 0.0f32;
    for &h in token_f16 {
        let xf = f16(h);
        acc += xf * xf;
    }
    acc += DECODE_EPS;
    let rms: Vec<u16> = token_f16
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            let g = to_f16(decode_gamma(i));
            rms_reference(h, g, acc)
        })
        .collect();
    (new_kv, rms)
}

// --- the blob ---------------------------------------------------------------------------

/// Emits the KV window decode blob: the two K/V projections (rung-1
/// z=K MatMuls, one DPU work item each) and the RMSNorm (rung-2
/// prebuilt SHAVE kernel) as a BRANCH off the token input, with the
/// kv_history DDR round-trip input and the new_kv/rms DDR outputs (the
/// module docs' topology).
pub fn build_decode_blob(spec: &DecodeWindowSpec) -> Vec<u8> {
    assert!(
        spec.hidden >= 16 && spec.hidden % 16 == 0,
        "hidden must be a multiple of 16"
    );
    assert!(
        spec.proj_n() % 16 == 0,
        "the projection width must be a multiple of 16"
    );
    assert!(spec.hidden <= 16383, "hidden exceeds the 14-bit z fields");
    assert!(spec.max_seq >= 1, "empty window");

    let hidden = spec.hidden;
    let n = spec.proj_n();
    let mm = DpuMatMulSpec {
        m: 1,
        k: hidden,
        n,
        stream: None,
    };
    let conv_spec = mm.partial_spec(hidden);
    let tile = &conv_spec.tiles()[0];

    // --- the CMX plan (bump after the golden map, 64-B aligned) ----------------------
    let mut cursor = 0x18600u64;
    let mut next = |size: usize| -> u64 {
        let a = VPU_WORKSPACE_BASE + cursor;
        cursor += align_up(size.max(64), 64) as u64;
        a
    };
    let act0 = next(hidden * 2); // the token embedding
    let kv_hist = next(spec.kv_elems() * 2); // the KV window (round-trip read)
    let new_kv_out = next(2 * align_up(n, 16) * 2); // K half then V half, contiguous
    let k_odu = new_kv_out;
    let v_odu = new_kv_out + (align_up(n, 16) * 2) as u64;
    let rms_out = next(align_up(hidden, 16) * 2);
    let gamma_addr = next(hidden * 2);
    // Per projection: KG table + KG data (the weights are the CMX
    // budget's limiter: align16(n) x hidden x 2 bytes each).
    let kg_count = align_up(n.max(1), 16);
    let mut projections: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(2); // (act, odu, kg_data, kg_table)
    for &odu in &[k_odu, v_odu] {
        let kg_data = next(kg_count * hidden * 2);
        let kg_table = next(kg_count * 16);
        projections.push((act0, odu, kg_data, kg_table));
    }
    let range_cmx = next(40);
    let invo_cmx = next(96);
    assert!(
        cursor <= 0x168000 - 64,
        "CMX budget exceeded: the decode window needs {cursor:#x} bytes of the 1440-KiB workspace"
    );

    // --- the constant section: per-projection KG data + tables, gamma ----------------
    let mut constant: Vec<u8> = Vec::new();
    constant.resize(64, 0); // the tick DMA's scratch word pair (end-64)
    struct KgPlacement {
        kg_data_off: usize,
        kg_table_off: usize,
    }
    let mut kg: Vec<KgPlacement> = Vec::with_capacity(2);
    for layer in 0..2 {
        let kg_data_off = align_up(constant.len(), 64);
        constant.resize(kg_data_off + kg_count * hidden * 2, 0);
        for i in 0..n {
            for j in 0..hidden {
                let off = kg_data_off + hidden * 2 * i + 2 * j;
                let bits =
                    crate::workload_dpu::f32_to_f16_bits_generic_pub(decode_weight(layer, i, j));
                constant[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let kg_table_off = align_up(constant.len(), 64);
        constant.resize(kg_table_off + kg_count * 16, 0);
        for e in 0..kg_count {
            let off = kg_table_off + 16 * e;
            let data_off = 0x240 + hidden * 2 * e;
            constant[off..off + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
            constant[off + 4..off + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
            constant[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
            constant[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
        }
        kg.push(KgPlacement {
            kg_data_off,
            kg_table_off,
        });
    }
    let gamma_off = align_up(constant.len(), 64);
    constant.resize(gamma_off + hidden * 2, 0);
    for i in 0..hidden {
        let bits = crate::workload_dpu::f32_to_f16_bits_generic_pub(decode_gamma(i));
        constant[gamma_off + 2 * i..gamma_off + 2 * i + 2].copy_from_slice(&bits.to_le_bytes());
    }

    // --- barrier plan ----------------------------------------------------------------
    // b0=0 tick, b1=1 inputs+weights+gamma, b_k=2, b_v=3, b_rms=4,
    // b_final=5 (TWO producers: the two output DMAs).
    let b_tick = 0u64;
    let b_in = 1u64;
    let b_k = 2u64;
    let b_v = 3u64;
    let b_rms = 4u64;
    let b_final = 5u64;
    let n_barriers = (b_final + 1) as usize;

    // --- the DPU tasks: one work item + one variant per projection -------------------
    let slot_off = |v: usize| -> u64 { align_up(224 * v, 64) as u64 };
    let total_variants = 2;
    let total_invariants = 2;
    let variant_base = 0x4020_ca40u64;
    let invariant_base = 0x4020_6540u64;
    let reduce_wait_mask = |m: u64| -> u64 {
        for (g, byte) in m.to_le_bytes().iter().enumerate() {
            if *byte != 0 {
                return ((*byte as u64) << 8) | (g as u64 + 1);
            }
        }
        0
    };
    let mut invariant_blobs: Vec<Vec<u8>> = Vec::with_capacity(total_invariants);
    let mut variant_blobs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(total_variants);
    let mut dpu_wi_slots: Vec<u64> = Vec::with_capacity(2);
    let to_bytes_inv = |inv: &VpuDPUInvariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(inv as *const _ as *const u8, 352) }.to_vec()
    };
    let to_bytes_var = |var: &VpuDPUVariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(var as *const _ as *const u8, 224) }.to_vec()
    };
    let mut plans: Vec<DpuCmxPlan> = Vec::with_capacity(2);
    for (layer, &(act, odu, kg_data, kg_table)) in projections.iter().enumerate() {
        let task = DpuTaskCfg {
            inv_idx: layer,
            workload_id: layer as u32,
            own_variant_addr: variant_base + slot_off(layer),
            wait_mask_lo: 1u64 << b_in,
            post_mask_lo: if layer == 0 { 1u64 << b_k } else { 1u64 << b_v },
            deprecated_pad: reduce_wait_mask(1u64 << b_in),
            next_variant_addr: None,
            invariant_location: 0,
            wt_swizzle_key: 0,
            is_last_variant: false,
        };
        let plan = DpuCmxPlan {
            invariant_addr: invariant_base,
            invariant_count: 0,
            variant_addr: variant_base,
            variant_count: 0,
            act_addr: act,
            act_region_bytes: hidden * 2,
            odu_out_addr: odu,
            wt_base: kg_data - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: kg_table,
            wt_sparse: false,
        };
        let inv = gen_conv_invariant(&conv_spec, &plan, &task, tile);
        invariant_blobs.push(to_bytes_inv(&inv));
        let var = gen_conv_variant(&conv_spec, &plan, &task, tile);
        variant_blobs.push((layer, to_bytes_var(&var)));
        dpu_wi_slots.push(variant_base + slot_off(layer));
        plans.push(plan);
    }
    let (invariant_list_bytes, variant_list_bytes) = (invariant_blobs.concat(), {
        let mut v = Vec::with_capacity(slot_off(total_variants - 1) as usize + 224);
        for (slot, bytes) in &variant_blobs {
            v.resize(slot_off(*slot) as usize, 0);
            v.extend_from_slice(bytes);
        }
        v
    });

    // --- the SHAVE task: the RMSNorm invocation --------------------------------------
    let act_spec = ShaveActSpec::rms_norm(hidden, act0, rms_out, gamma_addr, DECODE_EPS);
    let mut range_bytes = Vec::with_capacity(40);
    let mut r = [0u8; 40];
    r[0] = 0; // WL_KERNEL
    r[8..16].copy_from_slice(&SHAVE_KERNEL_ENTRY.to_le_bytes());
    r[24..28].copy_from_slice(&act_spec.kernel.code_size().to_le_bytes());
    range_bytes.extend_from_slice(&r);
    let invo = crate::workload_shave::VpuActKernelInvocation {
        range: range_cmx,
        kernel_args: 0,      // relocated to shave.params
        data_window_base: 0, // relocated to shave.data
        perf_packet_out: SHAVE_PERF_PACKET_CMX_ADDR,
        barriers: VpuTaskBarrierDependency {
            wait_mask_hi: 0,
            wait_mask_lo: 1u64 << b_in,
            post_mask_hi: 0,
            post_mask_lo: 1u64 << b_rms,
            deprecated_pad: 0x2001, // golden verbatim
        },
        barriers_sched: VpuTaskSchedulingBarrierConfig {
            start_after: 0,
            clean_after: 0,
        },
        invo_index: 0,
        invo_tile: 0,
        kernel_range_index: 0,
        next_aki_wl_addr: 0, // the only invocation — the list terminates
    };
    let mut invocation_bytes =
        unsafe { std::slice::from_raw_parts(&invo as *const _ as *const u8, 96) }.to_vec();
    let (chunk, chunk_relocs) = build_act_params(&act_spec);
    let (params_bytes, params_relocs) = assemble_params_section(&[chunk], &[chunk_relocs]);
    let mut shave_text = Vec::new();
    shave_text.extend_from_slice(act_spec.kernel.text());
    shave_text.resize(shave_text.len() + 128, 0);
    let shave_data: Vec<u8> = vec![0u8; 128];
    let shave_runtime: Vec<u8> = crate::workload_shave::golden_runtime().to_vec();

    // --- the DMA lists ---------------------------------------------------------------
    let mk =
        |cfg_word: u64, w: u32, src: u64, dst: u64, prod: u64, cons: u64| -> DmaDescriptor40xx {
            DmaDescriptor40xx {
                cfg: cfg_word,
                width_src: w,
                width_dst: w,
                src_word: src,
                dst_word: dst,
                barrier: [prod, cons, 0, 0],
                ..Default::default()
            }
        };
    const DMA_CFG_1D_COPY: u64 = 0x0001_0000_AFFF_F000;
    const DMA_CFG_B0_TICK: u64 = 0x0001_0000_EFFF_F000;
    const DMA_CFG_1D_WT: u64 = 0x0007_0000_BFFF_F000;
    const DMA_CFG_1D_KGTAB: u64 = 0x000B_0000_BFFF_F000;
    const DMA_CFG_1D_RESULT: u64 = 0x0001_0000_BFFF_F000;

    let token_bytes = hidden * 2;
    let kv_bytes = spec.kv_elems() * 2;
    let new_kv_bytes = spec.new_kv_elems() * 2;
    let rms_bytes = hidden * 2;
    let mut dma00: Vec<DmaDescriptor40xx> = Vec::new();
    let d_inv = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        invariant_list_bytes.len() as u32,
        0,
        invariant_base,
        0,
        0,
    ));
    let d_var = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        variant_list_bytes.len() as u32,
        0,
        variant_base,
        0,
        0,
    ));
    let d_range = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        range_bytes.len() as u32,
        0,
        range_cmx,
        0,
        0,
    ));
    let d_invo = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        invocation_bytes.len() as u32,
        0,
        invo_cmx,
        0,
        0,
    ));
    let d_tick = dma00.len();
    dma00.push(mk(DMA_CFG_B0_TICK, 0, 0, 0, 1 << b_tick, 0));
    let d_token = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        token_bytes as u32,
        0,
        act0,
        1 << b_in,
        1 << b_tick,
    ));
    let d_kvhist = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        kv_bytes as u32,
        0,
        kv_hist,
        1 << b_in,
        1 << b_tick,
    ));
    let mut kg_dma: Vec<(usize, usize)> = Vec::with_capacity(4);
    for layer in 0..2 {
        let di = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_WT,
            (kg_count * hidden * 2) as u32,
            0,
            plans[layer].wt_base + 0x240,
            1 << b_in,
            0,
        ));
        let ti = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_KGTAB,
            (kg_count * 16) as u32,
            0,
            plans[layer].kg_table_addr,
            1 << b_in,
            0,
        ));
        kg_dma.push((di, ti));
    }
    let d_gamma = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        (hidden * 2) as u32,
        0,
        gamma_addr,
        1 << b_in,
        0,
    ));
    let e_newkv = DmaDescriptor40xx {
        cfg: DMA_CFG_1D_RESULT,
        width_src: new_kv_bytes as u32,
        width_dst: new_kv_bytes as u32,
        src_word: new_kv_out,
        dst_word: 0,
        barrier: [1 << b_final, (1 << b_k) | (1 << b_v), 0, 0],
        ..Default::default()
    };
    let e_rms = DmaDescriptor40xx {
        cfg: DMA_CFG_1D_RESULT,
        width_src: rms_bytes as u32,
        width_dst: rms_bytes as u32,
        src_word: rms_out,
        dst_word: 0,
        barrier: [1 << b_final, 1 << b_rms, 0, 0],
        ..Default::default()
    };
    let dma01 = [e_newkv, e_rms];
    let pack = |ds: &[DmaDescriptor40xx]| -> Vec<u8> {
        let mut b = Vec::new();
        for d in ds {
            b.extend_from_slice(unsafe {
                std::slice::from_raw_parts(d as *const _ as *const u8, 192)
            });
            b.extend_from_slice(&[0u8; 32]);
        }
        b
    };
    let dma00_bytes = pack(&dma00);
    let dma01_bytes = pack(&dma01);

    // --- managed barriers --------------------------------------------------------------
    let bm = |prod: u16, cons: u16, real_id: u8, wi_idx: u32, enq: u32| VpuTaskBarrierMap {
        next_same_id: u32::MAX,
        producer_count: prod,
        consumer_count: cons,
        real_id,
        pad0: [0; 3],
        work_item_idx: wi_idx,
        enqueue_count: enq,
        reserved: 0,
    };
    let managed = vec![
        bm(1, 2, 0, 2, 3), // b0: the tick enqueues the 2 DPU + 1 SHV work items; the token+kv DMAs wait it
        bm(7, 3, 1, 0, 0), // b1: token + kv_history + 4 KG + gamma producers; K + V + rms consumers
        bm(1, 1, 2, 0, 0), // b_k
        bm(1, 1, 3, 0, 0), // b_v
        bm(1, 1, 4, 0, 0), // b_rms
        bm(2, 0, 5, 0, 0), // b_final: both output DMAs post, terminal
    ];
    debug_assert_eq!(managed.len(), n_barriers);
    let mut mb_bytes = Vec::new();
    for b in &managed {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }

    // --- work items -----------------------------------------------------------------------
    // wi[0] DMA/DDR, wi[1] DMA/CMX, wi[2..4] the DPU projections, wi[4] the
    // SHV rms — consecutive so b0's enqueue_count covers them.
    let mut work_items = vec![
        VpuWorkItem {
            wi_desc_ptr: 0,
            type_: 1,
            unit: 0,
            sub_unit: 0,
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        },
        VpuWorkItem {
            wi_desc_ptr: 0,
            type_: 1,
            unit: 0,
            sub_unit: 1,
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        },
    ];
    for slot in &dpu_wi_slots {
        work_items.push(VpuWorkItem {
            wi_desc_ptr: *slot,
            type_: 0, // DPU
            unit: 0,
            sub_unit: 0,
            pad0: 0,
            next_workitem_idx: 0,
            pad1: [0; 48],
        });
    }
    work_items.push(VpuWorkItem {
        wi_desc_ptr: invo_cmx,
        type_: 2, // SHV
        unit: 0,
        sub_unit: 0,
        pad0: 0,
        next_workitem_idx: 0,
        pad1: [0; 48],
    });
    let mut wi_bytes = Vec::new();
    for w in &work_items {
        wi_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(w as *const _ as *const u8, 64)
        });
    }
    let initial_barriers: Vec<u8> = (0..n_barriers as u32)
        .flat_map(|b| b.to_le_bytes())
        .collect();

    // --- NNRT config + MI -------------------------------------------------------------------
    let mut nnrt_config = VpuNNRTConfig::default();
    nnrt_config.shv_rt_configs = golden_shv_rt_configs();
    nnrt_config.logaddr_dma_hwp = 0x4037_fa00;
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112) }.to_vec();
    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = b_final as u32;
    mmi.work_items.count = work_items.len() as u64;
    mmi.task_configs.count = n_barriers as u64;
    mmi.initial_barriers.count = n_barriers as u64;
    mmi.nnrt_config.count = 1;
    mmi.actshv_used = 1;
    mmi.dpu_used = 1;
    mmi.dma_from_ddr_used = 1;
    mmi.dma_from_cmx_used = 1;
    mmi.barrier_programming_mode = 0;
    mmi.bootstrap_workitems_count = 2;
    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mi.logaddr_dma_hwp = 0x4037_fa00;
    mi.task_storage_counts.dma_ddr_count = 64;
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64;
    mi.task_storage_counts.dpu_variant_count = 128;
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = dma00.len() as u64;
    mi.dma_tasks_cmx[0].count = 2;
    mi.invariants[0].count = total_invariants as u64;
    mi.variants[0].count = 0;
    mi.act_kernel_ranges[0].count = 1;
    mi.act_kernel_invocations[0].count = 1;
    mi.media_tasks.count = 1;
    mi.barrier_configs.count = 0;
    mi.managed_inference.count = 1;
    mi.shv_rt_configs = golden_shv_rt_configs();
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // --- metadata: 2 inputs / 2 outputs (the multi-IO netdesc) --------------------------
    let mk_tensor_2d = |name: &str, len: usize| -> TensorRef {
        let mut t: TensorRef = unsafe { std::mem::zeroed() };
        t.dimensions = [1, len as u32, 0, 0, 0, 0, 0, 0];
        t.dimensions_size = 2;
        t.strides = [len as u64, 1, 0, 0, 0, 0, 0, 0, 0];
        t.strides_size = 2;
        t.order = 0;
        t.data_type = DTYPE_FP16;
        let nm = name.len().min(255);
        t.name[..nm].copy_from_slice(&name.as_bytes()[..nm]);
        t
    };
    let mk_tensor_nd = |name: &str, dims: &[usize]| -> TensorRef {
        let mut t: TensorRef = unsafe { std::mem::zeroed() };
        for (i, &d) in dims.iter().enumerate() {
            t.dimensions[i] = d as u32;
        }
        t.dimensions_size = dims.len() as u32;
        // Row-major element strides (the FFN convention: stride[last]=1).
        let mut acc = 1u64;
        for i in (0..dims.len()).rev() {
            t.strides[i] = acc;
            acc *= dims[i] as u64;
        }
        t.strides_size = dims.len() as u32;
        t.order = 0;
        t.data_type = DTYPE_FP16;
        let nm = name.len().min(255);
        t.name[..nm].copy_from_slice(&name.as_bytes()[..nm]);
        t
    };
    let token_ref = mk_tensor_2d(INPUT_TOKEN, hidden);
    let kv_ref = mk_tensor_nd(
        INPUT_KV_HISTORY,
        &[2, spec.kv_heads, spec.max_seq, spec.head_dim],
    );
    let new_kv_ref = mk_tensor_nd(OUTPUT_NEW_KV, &[2, spec.kv_heads, spec.head_dim]);
    let rms_ref = mk_tensor_2d(OUTPUT_RMS, hidden);
    let netdesc = build_network_metadata_multi(
        &[token_ref, kv_ref],
        &[new_kv_ref, rms_ref],
        "NPU4000",
        "zeolite-decode",
    );
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", crate::elf::NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer ---------------------------------
    use crate::elf::*;
    let mut writer = Writer::new();
    let mut add_data_section =
        |writer: &mut Writer, name: &str, ty: u32, flags: u64, align: u64, size: u64| -> usize {
            let sec = writer.add_binary_data_section::<u8>(name, ty);
            writer.section_mut(sec).set_flags(flags);
            writer.section_mut(sec).set_addr_align(align);
            writer.section_mut(sec).set_size(size);
            sec
        };
    let note_abi_sec = add_data_section(
        &mut writer,
        "note.LoaderABIVersion",
        SHT_NOTE,
        0,
        4,
        note_abi.len() as u64,
    );
    let note_mi_sec = add_data_section(
        &mut writer,
        "note.MIVersion",
        SHT_NOTE,
        0,
        4,
        note_mi.len() as u64,
    );
    let netdesc_sec = add_data_section(
        &mut writer,
        "meta.NetworkMetadata",
        VPU_SHT_NETDESC,
        0,
        8,
        netdesc.len() as u64,
    );
    let plat_sec = add_data_section(
        &mut writer,
        "meta.PlatformInfo",
        VPU_SHT_PLATFORM_INFO,
        0,
        8,
        platform_info.len() as u64,
    );
    let text_sec = add_data_section(
        &mut writer,
        "shave.text",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        1024,
        shave_text.len() as u64,
    );
    let sdata_sec = add_data_section(
        &mut writer,
        "shave.data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | VPU_SHF_PROC_SHAVE,
        1024,
        shave_data.len() as u64,
    );
    let params_sec = add_data_section(
        &mut writer,
        "shave.params",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        64,
        params_bytes.len() as u64,
    );
    let rt_sec = add_data_section(
        &mut writer,
        "shave.runtime",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        1024,
        shave_runtime.len() as u64,
    );
    let range_sec = add_data_section(
        &mut writer,
        "task.shave.range.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        range_bytes.len() as u64,
    );
    let invo_sec = add_data_section(
        &mut writer,
        "task.shave.invocation.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        invocation_bytes.len() as u64,
    );
    let const_sec = add_data_section(
        &mut writer,
        "buffer.Constant.0.constant",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_DMA,
        64,
        constant.len() as u64,
    );
    let inv_sec = add_data_section(
        &mut writer,
        "task.dpu.invariant.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_DMA,
        64,
        invariant_list_bytes.len() as u64,
    );
    let var_sec = add_data_section(
        &mut writer,
        "task.dpu.variant.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_DMA,
        64,
        variant_list_bytes.len() as u64,
    );
    let dma00_sec = add_data_section(
        &mut writer,
        "task.dma.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        dma00_bytes.len() as u64,
    );
    let dma01_sec = add_data_section(
        &mut writer,
        "task.dma.0.1",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        dma01_bytes.len() as u64,
    );
    let mb_sec = add_data_section(
        &mut writer,
        "program.managedBarrier",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mb_bytes.len() as u64,
    );
    let wi_sec = add_data_section(
        &mut writer,
        "program.workItem",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        wi_bytes.len() as u64,
    );
    let ib_sec = add_data_section(
        &mut writer,
        "program.bootstrap",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        initial_barriers.len() as u64,
    );
    let mi_sec = add_data_section(
        &mut writer,
        "program.mapped_inference",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mi_bytes.len() as u64,
    );
    let nc_sec = add_data_section(
        &mut writer,
        "program.nnrt_config",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        nnrt_config_bytes.len() as u64,
    );

    let symtab = writer.add_symbol_section(".symtab");
    writer.section_mut(symtab).set_flags(0);
    writer.section_mut(symtab).set_addr_align(8);
    let mut add_sym = |writer: &mut Writer,
                       symtab: usize,
                       name: &str,
                       type_: u8,
                       related: Option<usize>,
                       value: u64,
                       size: u64|
     -> crate::elf::SymbolRef {
        let r = writer.add_symbol_entry(symtab, name);
        writer.symbol_mut(r).set_binding(STB_GLOBAL as u32);
        writer.symbol_mut(r).set_type(type_ as u32);
        if let Some(sec) = related {
            writer.symbol_set_related_section(r, sec);
        }
        writer.symbol_mut(r).set_value(value);
        writer.symbol_mut(r).set_size(size as usize);
        r
    };
    let s_const = add_sym(
        &mut writer,
        symtab,
        "symConstantSection",
        STT_OBJECT,
        Some(const_sec),
        0,
        0,
    );
    let s_dma00 = add_sym(
        &mut writer,
        symtab,
        "symDma00Section",
        STT_OBJECT,
        Some(dma00_sec),
        0,
        0,
    );
    let s_dma01 = add_sym(
        &mut writer,
        symtab,
        "symDma01Section",
        STT_OBJECT,
        Some(dma01_sec),
        0,
        0,
    );
    let s_inv = add_sym(
        &mut writer,
        symtab,
        "symDpuInvariantSection",
        STT_OBJECT,
        Some(inv_sec),
        0,
        0,
    );
    let s_var = add_sym(
        &mut writer,
        symtab,
        "symDpuVariantSection",
        STT_OBJECT,
        Some(var_sec),
        0,
        0,
    );
    let s_range = add_sym(
        &mut writer,
        symtab,
        "symShaveRangeSection",
        STT_OBJECT,
        Some(range_sec),
        0,
        0,
    );
    let s_invo = add_sym(
        &mut writer,
        symtab,
        "symShaveInvocationSection",
        STT_OBJECT,
        Some(invo_sec),
        0,
        0,
    );
    let s_text = add_sym(
        &mut writer,
        symtab,
        "symShaveTextSection",
        STT_OBJECT,
        Some(text_sec),
        0,
        0,
    );
    let s_sdata = add_sym(
        &mut writer,
        symtab,
        "symShaveDataSection",
        STT_OBJECT,
        Some(sdata_sec),
        0,
        0,
    );
    let s_params = add_sym(
        &mut writer,
        symtab,
        "symShaveParamsSection",
        STT_OBJECT,
        Some(params_sec),
        0,
        0,
    );
    let s_rt = add_sym(
        &mut writer,
        symtab,
        "symShaveRuntimeSection",
        STT_OBJECT,
        Some(rt_sec),
        0,
        0,
    );
    add_sym(
        &mut writer,
        symtab,
        "MappedInference",
        VPU_STT_ENTRY,
        Some(mi_sec),
        0,
        0,
    );
    let s_mmi = add_sym(
        &mut writer,
        symtab,
        "symManagedInference",
        STT_OBJECT,
        Some(mi_sec),
        1728,
        704,
    );
    let s_mb = add_sym(
        &mut writer,
        symtab,
        "symManagedBarrier",
        STT_OBJECT,
        Some(mb_sec),
        0,
        0,
    );
    let s_wi = add_sym(
        &mut writer,
        symtab,
        "symWorkItems",
        STT_OBJECT,
        Some(wi_sec),
        0,
        0,
    );
    let s_ib = add_sym(
        &mut writer,
        symtab,
        "symBootstrap",
        STT_OBJECT,
        Some(ib_sec),
        0,
        0,
    );
    let s_nc = add_sym(
        &mut writer,
        symtab,
        "symNnrtConfig",
        STT_OBJECT,
        Some(nc_sec),
        0,
        0,
    );
    writer.symbol_section_set_info(symtab, 15);

    // THE WINDOW IO: two input symbols, two output symbols — the order
    // IS the argument order (the loader's register_user_io walks the
    // symtab entries in order; get_argument_properties walks the
    // metadata's tensor groups in order — both must list token before
    // kv_history and new_kv before rms_out).
    let inputs_symtab = writer.add_symbol_section(".symtab.inputs");
    writer
        .section_mut(inputs_symtab)
        .set_flags(VPU_SHF_USERINPUT);
    writer.section_mut(inputs_symtab).set_addr_align(8);
    let s_in_token = add_sym(
        &mut writer,
        inputs_symtab,
        INPUT_TOKEN,
        STT_OBJECT,
        None,
        0,
        token_bytes as u64,
    );
    let s_in_kv = add_sym(
        &mut writer,
        inputs_symtab,
        INPUT_KV_HISTORY,
        STT_OBJECT,
        None,
        0,
        kv_bytes as u64,
    );
    writer.symbol_section_set_info(inputs_symtab, 2);
    let outputs_symtab = writer.add_symbol_section(".symtab.outputs");
    writer
        .section_mut(outputs_symtab)
        .set_flags(VPU_SHF_USEROUTPUT);
    writer.section_mut(outputs_symtab).set_addr_align(8);
    let s_out_newkv = add_sym(
        &mut writer,
        outputs_symtab,
        OUTPUT_NEW_KV,
        STT_OBJECT,
        None,
        0,
        new_kv_bytes as u64,
    );
    let s_out_rms = add_sym(
        &mut writer,
        outputs_symtab,
        OUTPUT_RMS,
        STT_OBJECT,
        None,
        0,
        rms_bytes as u64,
    );
    writer.symbol_section_set_info(outputs_symtab, 2);

    // The profiling output (the LNL act-shave path requirement).
    let prof_sec = add_data_section(
        &mut writer,
        "io.ProfilingOutput.0",
        SHT_NOBITS,
        SHF_WRITE | SHF_ALLOC | VPU_SHF_PROC_DMA | VPU_SHF_PROFOUTPUT,
        64,
        SHAVE_PROFILING_BYTES as u64,
    );
    let prof_symtab = writer.add_symbol_section(".symtab.profiling");
    writer
        .section_mut(prof_symtab)
        .set_flags(VPU_SHF_JIT | VPU_SHF_PROFOUTPUT);
    writer.section_mut(prof_symtab).set_addr_align(8);
    let s_prof = add_sym(
        &mut writer,
        prof_symtab,
        "ProfilingOutput",
        STT_OBJECT,
        Some(prof_sec),
        0,
        SHAVE_PROFILING_BYTES as u64,
    );
    writer.symbol_section_set_info(prof_symtab, 2);

    let mut add_rela_section =
        |writer: &mut Writer, name: &str, flags: u64, patch: usize, symtab: usize| -> usize {
            let r = writer.add_relocation_section(name);
            writer.section_mut(r).set_flags(flags);
            writer.section_mut(r).set_addr_align(8);
            writer.relocation_set_section_to_patch(r, patch);
            writer.relocation_set_special_symbol_table(r, symtab as u32);
            r
        };
    let mut add_reloc =
        |writer: &mut Writer, sec: usize, offset: u64, sym: crate::elf::SymbolRef, addend: u64| {
            let e = writer.add_relocation_entry(sec);
            writer.relocation_mut(sec, e).set_offset(offset);
            writer.relocation_mut(sec, e).set_type(R_VPU_64);
            writer.relocation_mut(sec, e).set_addend(addend as i64);
            writer.relocation_mut(sec, e).set_symbol(sym);
        };
    let mut add_reloc32 =
        |writer: &mut Writer, sec: usize, offset: u64, sym: crate::elf::SymbolRef, addend: u64| {
            let e = writer.add_relocation_entry(sec);
            writer.relocation_mut(sec, e).set_offset(offset);
            writer.relocation_mut(sec, e).set_type(R_VPU_32);
            writer.relocation_mut(sec, e).set_addend(addend as i64);
            writer.relocation_mut(sec, e).set_symbol(sym);
        };

    let rlt_mi = add_rela_section(
        &mut writer,
        ".rlt.mappedInference",
        SHF_INFO_LINK,
        mi_sec,
        symtab,
    );
    for (offset, sym) in [
        (88u64, s_dma00),
        (328, s_dma01),
        (568, s_inv),
        (808, s_var),
        (1048, s_range),
        (1288, s_invo),
        (1568, s_mb),
        (1600, s_rt),
        (1712, s_mmi),
        (1760, s_wi),
        (1800, s_mb),
        (2080, s_ib),
        (2120, s_nc),
    ] {
        add_reloc(&mut writer, rlt_mi, offset, sym, 0);
    }
    let rlt_mip = add_rela_section(
        &mut writer,
        ".rlt.mappedInference.profiling",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_PROFOUTPUT,
        mi_sec,
        prof_symtab,
    );
    add_reloc(&mut writer, rlt_mip, 0x690, s_prof, 280);

    let rlt_wi = add_rela_section(&mut writer, ".rlt.workItems", SHF_INFO_LINK, wi_sec, symtab);
    add_reloc(&mut writer, rlt_wi, 0, s_dma00, 0);
    add_reloc(&mut writer, rlt_wi, 64, s_dma01, 0);

    let rlt_range = add_rela_section(
        &mut writer,
        ".rlt.task.shave.range.0.0",
        SHF_INFO_LINK,
        range_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_range, 0x10, s_text, 0); // text_window_base

    let rlt_invo = add_rela_section(
        &mut writer,
        ".rlt.task.shave.invocation.0.0",
        SHF_INFO_LINK,
        invo_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_invo, 0x8, s_params, 0); // kernel_args
    add_reloc(&mut writer, rlt_invo, 0x10, s_sdata, 0); // data_window_base

    let rlt_params = add_rela_section(
        &mut writer,
        ".rlt.shave.params",
        SHF_INFO_LINK,
        params_sec,
        symtab,
    );
    for (off, addend) in &params_relocs {
        add_reloc32(&mut writer, rlt_params, *off, s_params, *addend);
    }

    let rlt_nc = add_rela_section(
        &mut writer,
        ".rlt.program.nnrt_config",
        SHF_INFO_LINK,
        nc_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_nc, 0x10, s_rt, 0);
    let rlt_ncp = add_rela_section(
        &mut writer,
        ".rlt.program.nnrt_config.profiling",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_PROFOUTPUT,
        nc_sec,
        prof_symtab,
    );
    add_reloc(&mut writer, rlt_ncp, 0x68, s_prof, 280);

    // .rlt.task.dma.0.0 — link chain + section-relative sources.
    let rlt_d00 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.0",
        SHF_INFO_LINK,
        dma00_sec,
        symtab,
    );
    for i in 0..(dma00.len() - 1) as u64 {
        add_reloc(&mut writer, rlt_d00, i * 224, s_dma00, (i + 1) * 224);
    }
    add_reloc(&mut writer, rlt_d00, d_inv as u64 * 224 + 40, s_inv, 0);
    add_reloc(&mut writer, rlt_d00, d_var as u64 * 224 + 40, s_var, 0);
    add_reloc(&mut writer, rlt_d00, d_range as u64 * 224 + 40, s_range, 0);
    add_reloc(&mut writer, rlt_d00, d_invo as u64 * 224 + 40, s_invo, 0);
    add_reloc(
        &mut writer,
        rlt_d00,
        d_tick as u64 * 224 + 40,
        s_const,
        constant.len() as u64 - 64,
    );
    add_reloc(
        &mut writer,
        rlt_d00,
        d_tick as u64 * 224 + 48,
        s_const,
        constant.len() as u64 - 64,
    );
    for layer in 0..2 {
        let (di, ti) = kg_dma[layer];
        add_reloc(
            &mut writer,
            rlt_d00,
            di as u64 * 224 + 40,
            s_const,
            kg[layer].kg_data_off as u64,
        );
        add_reloc(
            &mut writer,
            rlt_d00,
            ti as u64 * 224 + 40,
            s_const,
            kg[layer].kg_table_off as u64,
        );
    }
    add_reloc(
        &mut writer,
        rlt_d00,
        d_gamma as u64 * 224 + 40,
        s_const,
        gamma_off as u64,
    );

    // THE WINDOW ROUND-TRIP: both user inputs JIT-relocated into their
    // DMA source words, both outputs into their DMA destination words.
    let rlt_in = add_rela_section(
        &mut writer,
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma00_sec,
        inputs_symtab,
    );
    add_reloc(
        &mut writer,
        rlt_in,
        d_token as u64 * 224 + 40,
        s_in_token,
        0,
    );
    add_reloc(&mut writer, rlt_in, d_kvhist as u64 * 224 + 40, s_in_kv, 0);
    let rlt_out = add_rela_section(
        &mut writer,
        ".rlt.outputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USEROUTPUT,
        dma01_sec,
        outputs_symtab,
    );
    add_reloc(&mut writer, rlt_out, 0 * 224 + 48, s_out_newkv, 0);
    add_reloc(&mut writer, rlt_out, 1 * 224 + 48, s_out_rms, 0);

    // .rlt.task.dma.0.1 — the OUTPUT list's link chain (two descriptors:
    // e_newkv -> e_rms; the FFN blob's single-descriptor list needed no
    // chain, a multi-descriptor list without it never executes past the
    // first — the engine walks link_word, not the section count).
    let rlt_d01 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.1",
        SHF_INFO_LINK,
        dma01_sec,
        symtab,
    );
    add_reloc(&mut writer, rlt_d01, 0, s_dma01, 224);

    writer.prepare_writer().expect("prepareWriter");
    let mut blob = vec![0u8; writer.get_total_size()];
    writer.generate_elf(&mut blob).expect("generateELF");
    writer.set_sections_start_addr(blob.as_mut_ptr());

    for (sec, data) in [
        (note_abi_sec, &note_abi[..]),
        (note_mi_sec, &note_mi[..]),
        (netdesc_sec, &netdesc[..]),
        (plat_sec, &platform_info[..]),
        (text_sec, &shave_text[..]),
        (sdata_sec, &shave_data[..]),
        (params_sec, &params_bytes[..]),
        (rt_sec, &shave_runtime[..]),
        (range_sec, &range_bytes[..]),
        (invo_sec, &invocation_bytes[..]),
        (const_sec, &constant[..]),
        (inv_sec, &invariant_list_bytes[..]),
        (var_sec, &variant_list_bytes[..]),
        (dma00_sec, &dma00_bytes[..]),
        (dma01_sec, &dma01_bytes[..]),
        (mb_sec, &mb_bytes[..]),
        (wi_sec, &wi_bytes[..]),
        (ib_sec, &initial_barriers[..]),
        (mi_sec, &mi_bytes[..]),
        (nc_sec, &nnrt_config_bytes[..]),
    ] {
        writer.section_mut(sec).append_data_bytes(data).unwrap();
    }
    blob
}

// --- the tests --------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::ElfFile;
    use crate::workload_dpu::{f16_bits_to_f32_pub, f32_to_f16_bits_generic_pub};

    fn gate_spec() -> DecodeWindowSpec {
        DecodeWindowSpec::gate()
    }

    /// THE WINDOW IO LAYOUT: the blob's metadata (parsed by the REAL
    /// deserialize_network_metadata — the loader's own path) declares 2
    /// inputs / 2 outputs with the window shapes, in the symbol order
    /// the .symtab sections carry.
    #[test]
    fn decode_blob_metadata_multi_io() {
        let blob = build_decode_blob(&gate_spec());
        let elf = ElfFile::parse(&blob).unwrap();
        let netdesc = elf.find("meta.NetworkMetadata").unwrap();
        let meta = crate::vpux_hpi::deserialize_network_metadata(&netdesc.data).unwrap();
        assert_eq!(meta.m_in_tensor_descriptors.len(), 2);
        assert_eq!(meta.m_out_tensor_descriptors.len(), 2);
        assert_eq!(meta.m_net_inputs.len(), 2);
        assert_eq!(meta.m_net_outputs.len(), 2);
        let name = |t: &crate::workload::TensorRef| -> String {
            t.name
                .iter()
                .take_while(|&&c| c != 0)
                .map(|&c| c as char)
                .collect()
        };
        let ins: Vec<String> = meta.m_in_tensor_descriptors.iter().map(name).collect();
        let outs: Vec<String> = meta.m_out_tensor_descriptors.iter().map(name).collect();
        assert_eq!(ins, vec![INPUT_TOKEN, INPUT_KV_HISTORY]);
        assert_eq!(outs, vec![OUTPUT_NEW_KV, OUTPUT_RMS]);
        // The window shapes: kv_history [2 kinds, 2 heads, 8 seq, 128].
        // TensorRef is packed — copy it out before touching fields.
        let kv: crate::workload::TensorRef =
            unsafe { std::ptr::read_unaligned(&meta.m_in_tensor_descriptors[1] as *const _) };
        let kv_dims = kv.dimensions;
        let kv_strides = kv.strides;
        assert_eq!(kv_dims[..4], [2, 2, 8, 128]);
        assert_eq!(kv_strides[..4], [2048, 1024, 128, 1]);
        // The single-IO builder is unchanged (the regression pin): the
        // FFN blob's metadata still parses 1/1.
        let ffn = crate::workload_shave_act::build_ffn_blob(
            &[crate::workload_shave_act::FfnLayer::RmsNorm { n: 64, eps: 0.001 }],
            &crate::workload_shave_act::FfnConfig::default(),
        );
        let felf = ElfFile::parse(&ffn).unwrap();
        let fmeta = crate::vpux_hpi::deserialize_network_metadata(
            &felf.find("meta.NetworkMetadata").unwrap().data,
        )
        .unwrap();
        assert_eq!(fmeta.m_in_tensor_descriptors.len(), 1);
        assert_eq!(fmeta.m_out_tensor_descriptors.len(), 1);
    }

    /// The symtab sections carry the IO symbols in argument order with
    /// the byte sizes of the round-trip buffers.
    #[test]
    fn decode_blob_io_symtabs() {
        let spec = gate_spec();
        let blob = build_decode_blob(&spec);
        let elf = ElfFile::parse(&blob).unwrap();
        let syms = |sec: &str| -> Vec<u64> {
            let s = elf.find(sec).unwrap();
            assert_eq!(s.data.len() % 24, 0);
            // Index 0 is the STN_UNDEF null symbol (the loader's
            // register_user_io is 1-based over the entries) — the IO
            // symbols are the nonzero-size entries.
            s.data
                .chunks(24)
                .map(|e| u64::from_le_bytes(e[16..24].try_into().unwrap()))
                .filter(|&s| s > 0)
                .collect()
        };
        let ins = syms(".symtab.inputs");
        let outs = syms(".symtab.outputs");
        assert_eq!(ins.len(), 2);
        assert_eq!(outs.len(), 2);
        assert_eq!(ins[0], (spec.hidden * 2) as u64);
        assert_eq!(ins[1], spec.kv_elems() as u64 * 2);
        assert_eq!(outs[0], spec.new_kv_elems() as u64 * 2);
        assert_eq!(outs[1], (spec.hidden * 2) as u64);
    }

    /// THE ROUND-TRIP DMA LAYOUT: the token and kv_history DMAs carry
    /// the buffer widths; the new_kv output DMA spans the CONTIGUOUS
    /// K||V pair (one descriptor, both projections' ODU halves); both
    /// input DMAs wait the tick and produce b1.
    #[test]
    fn decode_blob_roundtrip_dma_layout() {
        let spec = gate_spec();
        let blob = build_decode_blob(&spec);
        let elf = ElfFile::parse(&blob).unwrap();
        let d00 = &elf.find("task.dma.0.0").unwrap().data;
        let d01 = &elf.find("task.dma.0.1").unwrap().data;
        assert_eq!(d00.len() / 224, 12); // 4 lists + tick + 2 inputs + 4 KG + gamma
        assert_eq!(d01.len() / 224, 2);
        let desc = |d: &[u8], i: usize| -> (u32, u64, u64, u64, u64) {
            let e = &d[i * 224..(i + 1) * 224];
            (
                u32::from_le_bytes(e[24..28].try_into().unwrap()), // width_src
                u64::from_le_bytes(e[40..48].try_into().unwrap()), // src_word
                u64::from_le_bytes(e[48..56].try_into().unwrap()), // dst_word
                u64::from_le_bytes(e[64..72].try_into().unwrap()), // barrier[0] (post mask)
                u64::from_le_bytes(e[72..80].try_into().unwrap()), // barrier[1] (wait mask)
            )
        };
        // d5 = token, d6 = kv_history (after the 4 list DMAs + tick).
        let (_, _, token_dst, token_post, token_wait) = desc(d00, 5);
        assert_eq!(
            token_dst & 0x1f_ffff,
            (VPU_WORKSPACE_BASE + 0x18600) & 0x1f_ffff
        );
        assert_eq!(token_post, 1 << 1);
        assert_eq!(token_wait, 1 << 0);
        let (kv_w, _, kv_dst, kv_post, kv_wait) = desc(d00, 6);
        assert_eq!(kv_w as usize, spec.kv_elems() * 2);
        assert_eq!(
            kv_dst & 0x1f_ffff,
            (VPU_WORKSPACE_BASE + 0x18600 + 512) & 0x1f_ffff
        );
        assert_eq!(kv_post, 1 << 1);
        assert_eq!(kv_wait, 1 << 0);
        // e0 = new_kv: one descriptor over the contiguous K||V pair,
        // waiting BOTH projection barriers.
        let (w, src, _, post, wait) = desc(d01, 0);
        assert_eq!(w as usize, spec.new_kv_elems() * 2);
        assert_eq!(post, 1 << 5);
        assert_eq!(wait, (1 << 2) | (1 << 3));
        let _ = src;
        // e1 = rms.
        let (w1, _, _, post1, wait1) = desc(d01, 1);
        assert_eq!(w1 as usize, spec.hidden * 2);
        assert_eq!(post1, 1 << 5);
        assert_eq!(wait1, 1 << 4);
    }

    /// The .rlt.inputs/.rlt.outputs JIT tables patch the right DMA
    /// words (2 entries each, at the token/kvhist src words and the
    /// new_kv/rms dst words).
    #[test]
    fn decode_blob_io_relocs() {
        let blob = build_decode_blob(&gate_spec());
        let elf = ElfFile::parse(&blob).unwrap();
        let rlt_in = elf.find(".rlt.inputs").unwrap();
        assert_eq!(rlt_in.data.len(), 2 * 24);
        // Entry layout: r_offset u64, r_info u64, r_addend i64.
        let off0 = u64::from_le_bytes(rlt_in.data[0..8].try_into().unwrap());
        let off1 = u64::from_le_bytes(rlt_in.data[24..32].try_into().unwrap());
        assert_eq!(off0, 5 * 224 + 40); // d_token src_word
        assert_eq!(off1, 6 * 224 + 40); // d_kvhist src_word
        let rlt_out = elf.find(".rlt.outputs").unwrap();
        assert_eq!(rlt_out.data.len(), 2 * 24);
        let o0 = u64::from_le_bytes(rlt_out.data[0..8].try_into().unwrap());
        let o1 = u64::from_le_bytes(rlt_out.data[24..32].try_into().unwrap());
        assert_eq!(o0, 0 * 224 + 48); // e_newkv dst_word
        assert_eq!(o1, 1 * 224 + 48); // e_rms dst_word
    }

    /// The barrier graph is well-formed: producer/consumer counts vs the
    /// masks the tasks actually carry; b_final has TWO producers (the
    /// two output DMAs) and no consumers.
    #[test]
    fn decode_blob_barrier_graph_well_formed() {
        let blob = build_decode_blob(&gate_spec());
        let elf = ElfFile::parse(&blob).unwrap();
        let n_barriers = elf.find("program.bootstrap").unwrap().data.len() / 4;
        assert_eq!(n_barriers, 6);
        let mb = &elf.find("program.managedBarrier").unwrap().data;
        let mut producers = vec![0u16; n_barriers];
        let mut consumers = vec![0u16; n_barriers];
        for b in 0..n_barriers {
            let e = &mb[b * 24..(b + 1) * 24];
            producers[b] = u16::from_le_bytes(e[4..6].try_into().unwrap());
            consumers[b] = u16::from_le_bytes(e[6..8].try_into().unwrap());
        }
        let count_waits = |wait: u64, post: u64| {
            for b in 0..n_barriers {
                if wait >> b & 1 == 1 {
                    assert!(consumers[b] > 0, "barrier {b} waited but has no consumers");
                }
                if post >> b & 1 == 1 {
                    assert!(producers[b] > 0, "barrier {b} posted but has no producers");
                }
            }
        };
        let inv = &elf.find("task.dpu.invariant.0.0").unwrap().data;
        assert_eq!(inv.len(), 352 * 2);
        for v in 0..inv.len() / 352 {
            let e = &inv[v * 352..(v + 1) * 352];
            let wait = u64::from_le_bytes(e[288 + 8..288 + 16].try_into().unwrap());
            let post = u64::from_le_bytes(e[288 + 24..288 + 32].try_into().unwrap());
            count_waits(wait, post);
        }
        let shv = &elf.find("task.shave.invocation.0.0").unwrap().data;
        let wait = u64::from_le_bytes(shv[0x28..0x30].try_into().unwrap());
        let post = u64::from_le_bytes(shv[0x38..0x40].try_into().unwrap());
        count_waits(wait, post);
        for b in 0..n_barriers - 1 {
            assert!(producers[b] > 0 && consumers[b] > 0, "barrier {b} dangling");
        }
        assert_eq!(producers[n_barriers - 1], 2);
        assert_eq!(consumers[n_barriers - 1], 0);
    }

    /// The projections BRANCH off the token: both DPU variants and the
    /// rms invocation wait exactly b1 (the input barrier).
    #[test]
    fn decode_blob_branch_topology() {
        let blob = build_decode_blob(&gate_spec());
        let elf = ElfFile::parse(&blob).unwrap();
        let inv = &elf.find("task.dpu.invariant.0.0").unwrap().data;
        for v in 0..2 {
            let e = &inv[v * 352..(v + 1) * 352];
            let wait = u64::from_le_bytes(e[288 + 8..288 + 16].try_into().unwrap());
            let post = u64::from_le_bytes(e[288 + 24..288 + 32].try_into().unwrap());
            assert_eq!(wait, 1 << 1, "variant {v} must wait only b1");
            assert_eq!(post, 1 << (2 + v), "variant {v} posts its own barrier");
        }
        let shv = &elf.find("task.shave.invocation.0.0").unwrap().data;
        assert_eq!(
            u64::from_le_bytes(shv[0x28..0x30].try_into().unwrap()),
            1 << 1
        );
        // 5 work items: 2 DMA + 2 DPU + 1 SHV.
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 64 * 5);
    }

    // --- the reference -----------------------------------------------------------------

    #[test]
    fn decode_reference_values() {
        let spec = gate_spec();
        // Zero token: zero projections, zero rms.
        let token = vec![0u16; spec.hidden];
        let (new_kv, rms) = decode_reference(&spec, &token);
        assert!(new_kv.iter().all(|&h| h == 0));
        assert!(rms.iter().all(|&h| h == 0));
        // Hand-check at hidden=4-class scale: x = [1, 2], W rows via
        // decode_weight — recompute one output element directly.
        let x = vec![
            f32_to_f16_bits_generic_pub(1.0),
            f32_to_f16_bits_generic_pub(-2.0),
        ];
        // A tiny spec is not multiple-of-16-legal for the BLOB, but the
        // reference is pure arithmetic — exercise it via gemv directly.
        let g = gemv(0, 2, 2, &x);
        let mut acc = 0.0f32;
        for j in 0..2 {
            acc += decode_weight(0, 0, j) * f16_bits_to_f32_pub(x[j]);
        }
        assert_eq!(g[0], f32_to_f16_bits_generic_pub(acc));
        // K and V projections differ (different weight layers).
        let g1 = gemv(1, 2, 2, &x);
        let mut acc1 = 0.0f32;
        for j in 0..2 {
            acc1 += decode_weight(1, 0, j) * f16_bits_to_f32_pub(x[j]);
        }
        assert_eq!(g1[0], f32_to_f16_bits_generic_pub(acc1));
    }

    #[test]
    fn decode_reference_matches_matmul_reference() {
        // The projection reference must agree with the rung-1 matmul
        // reference bit-for-bit at the gate shape (unsplit path).
        let spec = gate_spec();
        let mut token = vec![0u16; spec.hidden];
        let mut state = 0x1234_5678u32;
        for v in token.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = ((state >> 8) % 9) as i32 as f32 - 4.0;
            *v = f32_to_f16_bits_generic_pub(x);
        }
        let (new_kv, _) = decode_reference(&spec, &token);
        let mm = DpuMatMulSpec {
            m: 1,
            k: spec.hidden,
            n: spec.proj_n(),
            stream: None,
        };
        let k_ref = crate::workload_dpu_mm::matmul_reference(&[mm], &token);
        assert_eq!(&new_kv[..spec.proj_n()], &k_ref[..]);
    }

    // --- the append --------------------------------------------------------------------

    #[test]
    fn kv_append_order() {
        let spec = gate_spec();
        let mut hist = vec![0u16; spec.kv_elems()];
        // Append step 0 with a recognizable pattern, then step 1.
        for step in 0..2usize {
            let mut new_kv = vec![0u16; spec.new_kv_elems()];
            for i in 0..new_kv.len() {
                new_kv[i] = ((step * 1000 + i) % 60_000) as u16;
            }
            spec.kv_append(&mut hist, step, &new_kv);
            for kind in 0..2 {
                for head in 0..spec.kv_heads {
                    let dst = spec.kv_index(kind, head, step);
                    let src = spec.new_kv_index(kind, head);
                    assert_eq!(
                        &hist[dst..dst + spec.head_dim],
                        &new_kv[src..src + spec.head_dim]
                    );
                }
            }
        }
        // Slot 2 is still untouched.
        let dst = spec.kv_index(1, 1, 2);
        assert!(hist[dst..dst + spec.head_dim].iter().all(|&h| h == 0));
        // Out-of-window append rejects.
        let new_kv = vec![0u16; spec.new_kv_elems()];
        let mut hist2 = vec![0u16; spec.kv_elems()];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            spec.kv_append(&mut hist2, spec.max_seq, &new_kv)
        }));
        assert!(result.is_err());
    }

    #[test]
    fn decode_spec_rejections() {
        let mut spec = gate_spec();
        spec.hidden = 100; // not a multiple of 16
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| build_decode_blob(&spec)));
        assert!(result.is_err());
    }
}
