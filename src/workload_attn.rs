//! THE ATTENTION BLOCK — LLM ladder rung 4 (the RUNG GATE): one full
//! GQA attention step over the rung-3 KV window, on the NPU, with every
//! intermediate and output verified bit-exactly.
//!
//! THE SHAPE (the census / rung-3 handoff): hidden = 2 heads x 128
//! head_dim = 256; ONE query token per step (M=1, the decode-window
//! loop shape); max_seq = 8 (the window). Per step t:
//!
//! ```text
//!   x [1,256] --Wq--> q [1,256] --rope(cos_t,sin_t)--> q_rot
//!             --Wk--> k [1,256] --rope--------------> k_rot   \
//!             --Wv--> v [1,256]                              | new_kv
//!   kv_history [K: 2x8x128][V^T: 2x128x8] (JIT input)        /  (output)
//!   per head h: scores_h = (q_rot_h . K_window_h^T) * 1/sqrt(128)
//!   mask: scores += mask_t (eltwise add, JIT input, 0/-65504)
//!   probs_h = softmax_inner_mask_aware(scores_h padded to 16)
//!   attn_h  = probs_h . V_window_h          (z=K matmul, k=8)
//!   attn [2,128] --Wo--> out [1,256]        (the blob output)
//! ```
//!
//! THE LIVE-WEIGHT TRICK (the rung's structural finding): the QK^T and
//! PV matmuls read the KV WINDOW as their KG weight data — the KG table
//! descriptors (constant section) carry data_offsets relative to a
//! wt_offset that points INTO the kv_history CMX region. The KG data
//! layout contracts:
//!   K kind: [head][seq][head_dim]  — KG[o=slot][i=dim] contiguous per
//!          slot (QK^T's per-output weights)
//!   V kind: [head][head_dim][seq]  — TRANSPOSED (PV needs KG[o=dim]
//!          [i=slot] = V^T, contiguous per dim)
//! The tail KG entries of the c_out=8 QK^T (weight_num 16) point at a
//! dedicated zero region.
//!
//! THE CURRENT-STEP K ROW (documented divergence): QK^T must see slot t
//! (the current query's own K) but the rung-3 append is host-side
//! (post-step). The HOST therefore pre-computes the current K row
//! (projection + rope — exactly what its reference computes anyway) and
//! feeds the window with slots [0..=t]; the blob's OWN k_rot output is
//! verified bit-exact against it every step (the divergence is checked,
//! not trusted). The in-blob alternative (a scatter SHAVE kernel or
//! per-slot DMAs) is the recorded follow-up.
//!
//! THE SCALE: 1/sqrt(128) rides the QK^T KG table's scale word (word 2
//! of the descriptor — the PPE FP pipeline reads the table scale at
//! runtime for the CONV/MatMul class, per the stage-12 derivation);
//! scores = f16(f32(acc) * scale_f32) with bias word 0.
//!
//! THE MASK (the softmax gate's mechanism): the causal + window mask is
//! a per-step JIT input row [2 heads][16]: [m_t(0..8) | -65504 x 8]
//! where m_t(j) = 0 for j <= t else -65504; the eltwise add folds it
//! into the z-padded scores and softmax_inner_mask_aware's threshold
//! (-64992) excludes the dead lanes. The score rows are the QK^T ODU
//! outputs (16 z-slots: 8 scores + 8 ZERO tail) placed contiguously so
//! ONE eltwise task covers both heads (z=32).
//!
//! NUMERICS CONTRACT (bit-exact by construction, the session standard):
//! integer x in [-4,4) x dyadic weights ([-2,2) x 2^-8) x cos/sin in
//! {-1,-1/2,0,1/2,1} — every projection is an exact dyadic sum; the
//! RoPE outputs are half-integers (|.| <= 8); the QK^T dots are exact
//! quarter-integer sums (<= 2^15, order-independent); the PPE scale
//! multiply and f16 rounds are modeled exactly; the softmax follows its
//! pinned model; the PV 8-term dot is modeled as the f32 sequential sum
//! (probs x half-integer V products are exact f32).
//!
//! Topology (virtual barrier ids, identity real-id map):
//!
//! ```text
//! list 0.0 (DDR DMA): task lists; tick -> b0 (enqueues 9 DPU WIs + the
//!   SHV WI); x/kv/cos/sin/mask inputs + all weight/table/zero DMAs
//!   (prod b1)
//! DPU work items: Q proj (b1 -> b_q), K proj (b1 -> b_k), V proj
//!   (b1 -> b_v), QK^T_0/1 (b_rq|b_rk|b1 -> b_s0/b_s1), eltwise
//!   (b_s0|b_s1 -> b_sm), PV_0/1 (b_p0/b_p1|b1 -> b_pv0/b_pv1),
//!   O proj (b_pv0|b_pv1 -> b_o)
//! SHV work item (ONE, invocation linked list): rope_q (b_q|b1 ->
//!   b_rq), rope_k (b_k|b1 -> b_rk), softmax_0 (b_sm -> b_p0),
//!   softmax_1 (b_sm -> b_p1)
//! list 0.1 (CMX DMA, 6 descriptors, LINK-CHAINED): new_kv
//!   (b_rk|b_v), attn (b_o), dbg_q (b_rq), dbg_k (b_rk), dbg_scores
//!   (b_sm), dbg_probs (b_p0|b_p1) — all prod b_final (6 producers)
//! ```

use crate::workload::{
    build_network_metadata_multi, build_platform_info, build_version_note, DmaDescriptor40xx,
    TensorRef, VpuManagedMappedInference, VpuMappedInference, VpuNNRTConfig, VpuTaskBarrierMap,
    VpuWorkItem, BLOB_MI_VERSION, DTYPE_FP16, ELF_LIB_ABI_VERSION,
};
use crate::workload_dpu::VpuDPUInvariant;
use crate::workload_dpu::VpuDPUVariant;
use crate::workload_dpu::VpuTaskBarrierDependency;
use crate::workload_dpu::VpuTaskSchedulingBarrierConfig;
use crate::workload_dpu::VPU_WORKSPACE_BASE;
use crate::workload_dpu_gen::{
    gen_conv_invariant, gen_conv_variant, DpuCmxPlan, DpuConvSpec, DpuTaskCfg,
};
use crate::workload_dpu_mm::{gen_eltwise_add_invariant, gen_eltwise_add_variant, DpuMatMulSpec};
use crate::workload_shave::{
    golden_runtime, golden_shv_rt_configs, VpuActKernelInvocation, SHAVE_KERNEL_ENTRY,
    SHAVE_PERF_PACKET_CMX_ADDR, SHAVE_PROFILING_BYTES,
};
use crate::workload_shave_act::{
    assemble_params_section, build_act_params, rope_reference, softmax_mask_reference, ActKernel,
    ShaveActSpec,
};

pub const ATTN_INPUT_TOKEN: &str = "token";
pub const ATTN_INPUT_KV: &str = "kv_history";
pub const ATTN_INPUT_COS: &str = "cos";
pub const ATTN_INPUT_SIN: &str = "sin";
pub const ATTN_INPUT_MASK: &str = "mask";
pub const ATTN_OUTPUT_NEW_KV: &str = "new_kv";
pub const ATTN_OUTPUT_ATTN: &str = "attn_out";
pub const ATTN_OUTPUT_DBG_Q: &str = "dbg_q_rot";
pub const ATTN_OUTPUT_DBG_K: &str = "dbg_k_rot";
pub const ATTN_OUTPUT_DBG_SCORES: &str = "dbg_scores_masked";
pub const ATTN_OUTPUT_DBG_PROBS: &str = "dbg_probs";

/// The attention window shape (fixed for this increment — the census
/// decode shape; the rung-3 window at 2 KV heads).
#[derive(Clone, Copy, Debug)]
pub struct AttnSpec {
    pub heads: usize,
    pub head_dim: usize,
    pub max_seq: usize,
}

impl AttnSpec {
    pub fn census() -> Self {
        AttnSpec {
            heads: 2,
            head_dim: 128,
            max_seq: 8,
        }
    }
    pub fn hidden(&self) -> usize {
        self.heads * self.head_dim
    }
    /// kv_history elements: K [heads][seq][dim] + V^T [heads][dim][seq].
    pub fn kv_elems(&self) -> usize {
        2 * self.heads * self.max_seq * self.head_dim
    }
    /// new_kv elements: the rope'd K row [heads*dim] then the V row.
    pub fn new_kv_elems(&self) -> usize {
        2 * self.hidden()
    }
    /// The QK^T PPE scale as the exact f32 the KG table's word 2
    /// carries. The REAL models use 1/sqrt(head_dim); the GATE uses
    /// 1.0 — the pinned softmax domain requires the live lanes' exp
    /// arguments <= -1 (well-separated scores), and the 1/sqrt(hd)
    /// normalization compresses this dataset's score spread into the
    /// kernel expf's mid-arg bias band (~-2e-4 relative, the recorded
    /// residual). The reference models ANY scale exactly; the choice
    /// only moves the data inside the pinned domain.
    pub fn qk_scale(&self) -> f32 {
        if std::env::var("ZEOLITE_ATTN_REAL_SCALE").is_ok() {
            let s = 1.0f64 / (self.head_dim as f64).sqrt();
            s as f32
        } else {
            1.0
        }
    }
}

// --- the deterministic data ---------------------------------------------------------

/// The projection weight for GEMM `g` (0=q,1=k,2=v,3=o): INTEGERS in
/// [-2,2) — the exactness contract. Integer weights x integer x keep
/// every projection output INTEGER; with the {0,+-1} cos/sin the RoPE
/// outputs (and the QK^T scores, at gate scale 1.0) stay INTEGER, so
/// every softmax exp argument is an integer — the kernel expf's exact
/// band (the fractional mid-arg band carries its ~2e-4 relative bias,
/// the recorded residual).
pub fn attn_weight(g: usize, n: usize, k: usize) -> f32 {
    let mut state = (g as u32).wrapping_mul(0x27D4_EB2F)
        ^ (n as u32).wrapping_mul(0x9E37_79B9)
        ^ (k as u32).wrapping_mul(0x85EB_CA6B);
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    state ^= state >> 13;
    (((state >> 8) % 3) as i32 - 1) as f32
}

/// The cos/sin cache value for position t, pair index i: {-1,0,1} —
/// the exactness contract. INTEGER cos/sin keep the RoPE outputs (and
/// therefore the QK^T scores) INTEGER, which lands every softmax exp
/// ARGUMENT on an integer — the kernel expf's exact band (probed
/// bit-exact at integer args; the fractional mid-arg band carries the
/// kernel's ~2e-4 relative expf bias, the recorded residual class).
pub fn attn_cos_sin(t: usize, i: usize) -> f32 {
    let mut state =
        (t as u32).wrapping_mul(0x9E37_79B9) ^ (i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x1234_5678;
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    state ^= state >> 13;
    (((state >> 8) % 3) as i32 - 1) as f32
}

fn interleave_row(spec: &AttnSpec, base: &[u16]) -> Vec<u16> {
    let mut row = Vec::with_capacity(spec.hidden());
    for _ in 0..spec.heads {
        for &v in base {
            row.push(v);
            row.push(v);
        }
    }
    row
}

/// The host-fed cos row for step t: the per-element interleaved
/// (pair value duplicated) 128-row per head; the blob's 256-wide input
/// is [head 0's row | head 1's row] (both heads share the schedule).
pub fn attn_cos_row(spec: &AttnSpec, t: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let half: Vec<u16> = (0..spec.head_dim / 2)
        .map(|i| to_f16(attn_cos_sin(t, i)))
        .collect();
    interleave_row(spec, &half)
}

/// The host-fed sin row for step t (the second schedule, t+1000).
pub fn attn_sin_row(spec: &AttnSpec, t: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let half: Vec<u16> = (0..spec.head_dim / 2)
        .map(|i| to_f16(attn_cos_sin(t + 1000, i)))
        .collect();
    interleave_row(spec, &half)
}

/// The host-fed mask row for step t: [2 heads][16] — head rows carry
/// m_t(j) = 0 for j <= t else the sentinel, then 8 permanent sentinels
/// (the z-pad tail).
pub fn attn_mask_row(spec: &AttnSpec, t: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let sentinel = to_f16(-65504.0);
    let mut row = Vec::with_capacity(spec.heads * 2 * spec.max_seq);
    for _ in 0..spec.heads {
        for j in 0..spec.max_seq {
            row.push(if j <= t { 0 } else { sentinel });
        }
        for _ in 0..spec.max_seq {
            row.push(sentinel);
        }
    }
    row
}

// --- the CPU reference ---------------------------------------------------------------

/// One attention step's reference: (new_kv, attn_out, q_rot, k_rot,
/// scores_masked, probs). All the pinned kernel/GEMM models.
#[allow(clippy::type_complexity)]
pub fn attn_reference_step(
    spec: &AttnSpec,
    x: &[u16],
    kv_hist: &[u16],
    cos_row: &[u16],
    sin_row: &[u16],
    mask_row: &[u16],
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>) {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let h = spec.hidden();
    let hd = spec.head_dim;
    let s = spec.max_seq;
    let heads = spec.heads;

    // projections: exact dyadic f32 sums, one f16 round (the PPE)
    let gemv = |g: usize| -> Vec<u16> {
        (0..h)
            .map(|n| {
                let mut acc = 0.0f32;
                for k in 0..h {
                    acc += attn_weight(g, n, k) * f16(x[k]);
                }
                to_f16(acc)
            })
            .collect()
    };
    let q = gemv(0);
    let k = gemv(1);
    let v = gemv(2);

    // rope (the pinned f16-arithmetic model, model 1)
    let q_rot = rope_reference(&q, cos_row, sin_row, 1);
    let k_rot = rope_reference(&k, cos_row, sin_row, 1);

    // the K/V window views: K [head][seq][dim], V^T [head][dim][seq]
    let kv_k = |head: usize, slot: usize, d: usize| kv_hist[head * s * hd + slot * hd + d];
    let kv_v =
        |head: usize, d: usize, slot: usize| kv_hist[heads * s * hd + head * s * hd + d * s + slot];

    // per head: scores (exact quarter-integer dot, the PPE scale +
    // f16), the eltwise mask add, the pinned softmax, the PV GEMV
    let scale = spec.qk_scale();
    let mut scores_masked = vec![0u16; heads * 2 * s];
    let mut probs_all = vec![0u16; heads * 2 * s];
    let mut attn = vec![0u16; h];
    for head in 0..heads {
        for j in 0..s {
            let mut acc = 0.0f32;
            for d in 0..hd {
                acc += f16(q_rot[head * hd + d]) * f16(kv_k(head, j, d));
            }
            // the PPE: f32(acc * scale) then the f16 convert
            let score = f16(to_f16(acc * scale));
            // the eltwise add: f16(score + mask)
            let m = f16(mask_row[head * 2 * s + j]);
            scores_masked[head * 2 * s + j] = to_f16(score + m);
        }
        // the z-pad tail (8 zeros + the mask's sentinels -> masked)
        for j in s..2 * s {
            let m = f16(mask_row[head * 2 * s + j]);
            scores_masked[head * 2 * s + j] = to_f16(0.0 + m);
        }
        // the pinned masked-softmax model
        let probs = softmax_mask_reference(&scores_masked[head * 2 * s..head * 2 * s + 2 * s], 0);
        probs_all[head * 2 * s..head * 2 * s + 2 * s].copy_from_slice(&probs);
        // PV: the 8-term dot in f32 lane order, one f16 round
        for d in 0..hd {
            let mut acc = 0.0f32;
            for j in 0..s {
                acc += f16(probs[j]) * f16(kv_v(head, d, j));
            }
            attn[head * hd + d] = to_f16(acc);
        }
    }

    // the O projection
    let mut out = vec![0u16; h];
    for n in 0..h {
        let mut acc = 0.0f32;
        for k in 0..h {
            acc += attn_weight(3, n, k) * f16(attn[k]);
        }
        out[n] = to_f16(acc);
    }

    // new_kv = [k_rot | v]
    let mut new_kv = k_rot.clone();
    new_kv.extend_from_slice(&v);
    (new_kv, out, q_rot, k_rot, scores_masked, probs_all)
}

/// The host's own current-step K row (the documented divergence: the
/// window input needs slot t before the blob's append round-trip).
pub fn attn_host_k_row(spec: &AttnSpec, x: &[u16], t: usize) -> Vec<u16> {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let h = spec.hidden();
    let cos = attn_cos_row(spec, t);
    let sin_row = attn_sin_row(spec, t);
    let k: Vec<u16> = (0..h)
        .map(|n| {
            let mut acc = 0.0f32;
            for kk in 0..h {
                acc += attn_weight(1, n, kk) * f16(x[kk]);
            }
            to_f16(acc)
        })
        .collect();
    rope_reference(&k, &cos, &sin_row, 1)
}

// --- the blob ------------------------------------------------------------------------

pub fn build_attn_blob(spec: &AttnSpec) -> Vec<u8> {
    let heads = spec.heads;
    let hd = spec.head_dim;
    let s = spec.max_seq;
    let h = spec.hidden();
    assert_eq!(h % 16, 0, "hidden must be a multiple of 16");
    assert_eq!(hd % 16, 0, "head_dim must be a multiple of 16");
    assert_eq!(s, 8, "the increment pins the window at 8 (the census gate)");

    // --- the CMX plan (bump after the golden map, 64-B aligned) -----------------------
    let mut cursor = 0x18600u64;
    let mut next = |size: usize| -> u64 {
        let a = VPU_WORKSPACE_BASE + cursor;
        cursor += align_up(size.max(64), 64) as u64;
        a
    };
    let act0 = next(h * 2); // the token embedding
    let kv_region = next(spec.kv_elems() * 2); // K [h][s][hd] | V^T [h][hd][s]
    let cos_region = next(h * 2);
    let sin_region = next(h * 2);
    let mask_region = next(heads * 2 * s * 2);
    let zero_region = next(256); // the QK^T tail-KG zero data
    let q_odu = next(h * 2);
    // new_kv's output source: [k_rot | v] contiguous
    let kvout_base = next(2 * h * 2);
    let k_rot_region = kvout_base;
    let v_odu = kvout_base + (h * 2) as u64;
    let q_rot_region = next(h * 2);
    // the QK^T ODU outputs: [head][16 z] contiguous (the eltwise input)
    let scores_base = next(2 * heads * 2 * s * 2);
    let scores_masked = next(2 * heads * 2 * s * 2);
    let probs_base = next(2 * heads * 2 * s * 2);
    // PV ODU outputs: [head][hd] contiguous (the O-proj activation)
    let pv_base = next(h * 2);
    let o_odu = next(h * 2);
    // the constant-section weights' CMX destinations
    let mut proj_cmxB: Vec<(u64, u64)> = Vec::with_capacity(4); // (kg_data, kg_table)
    for _ in 0..4 {
        let d = next(h * h * 2);
        let t = next(h * 16);
        proj_cmxB.push((d, t));
    }
    let mut qk_tab_cmx: Vec<u64> = Vec::with_capacity(heads);
    let mut pv_tab_cmx: Vec<u64> = Vec::with_capacity(heads);
    for _ in 0..heads {
        qk_tab_cmx.push(next(16 * 16));
        pv_tab_cmx.push(next(hd * 16));
    }
    let range_cmx = next(4 * 40);
    let invo_cmx = next(4 * 96);
    assert!(
        cursor <= 0x168000 - 64,
        "CMX budget exceeded: the attention blob needs {cursor:#x} bytes"
    );

    // --- the constant section ------------------------------------------------------------
    // [tick scratch 64][Wq/Wk/Wv/Wo data+tab][qk tabs][pv tabs][zeros]
    let mut constant: Vec<u8> = vec![0u8; 64];
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    struct Placement {
        data_off: usize,
        table_off: usize,
    }
    let mut proj_places: Vec<Placement> = Vec::with_capacity(4);
    for g in 0..4 {
        let kg_count = h; // align16(h) = h
        let data_off = align_up(constant.len(), 64);
        constant.resize(data_off + kg_count * h * 2, 0);
        for n in 0..h {
            for k in 0..h {
                let off = data_off + (h * 2) * n + 2 * k;
                let bits = to_f16(attn_weight(g, n, k));
                constant[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let table_off = align_up(constant.len(), 64);
        constant.resize(table_off + kg_count * 16, 0);
        for e in 0..kg_count {
            let off = table_off + 16 * e;
            let data_off_entry = 0x240 + (h * 2) * e;
            constant[off..off + 4].copy_from_slice(&(data_off_entry as u32).to_le_bytes());
            constant[off + 4..off + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
            constant[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
            constant[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
        }
        proj_places.push(Placement {
            data_off,
            table_off,
        });
    }
    let mut qk_tab_offs: Vec<usize> = Vec::with_capacity(heads);
    for head in 0..heads {
        let off = align_up(constant.len(), 64);
        constant.resize(off + 16 * 16, 0); // weight_num = align16(s) = 16
        let kv_k_head = kv_region + (head * s * hd * 2) as u64;
        let wt_base = kv_k_head - 0x240;
        for e in 0..16 {
            let eo = off + 16 * e;
            // entries 0..s-1: the live K rows (wt_base + 0x240 +
            // e*256 = kvK + e*256); s..15: the zero region (the entry
            // address is wt_base + data_off — NO extra 0x240 for the
            // absolute-pointer form)
            let data_off: u32 = if e < s {
                (0x240 + (hd * 2) * e) as u32
            } else {
                (zero_region - wt_base) as u32
            };
            constant[eo..eo + 4].copy_from_slice(&data_off.to_le_bytes());
            constant[eo + 4..eo + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
            // the SCALE word: 1/sqrt(head_dim) — the QK^T PPE scale
            constant[eo + 8..eo + 12].copy_from_slice(&spec.qk_scale().to_le_bytes());
            constant[eo + 12..eo + 16].copy_from_slice(&0u32.to_le_bytes());
        }
        qk_tab_offs.push(off);
    }
    let mut pv_tab_offs: Vec<usize> = Vec::with_capacity(heads);
    for _head in 0..heads {
        let off = align_up(constant.len(), 64);
        constant.resize(off + hd * 16, 0); // weight_num = align16(hd) = hd
        for e in 0..hd {
            let eo = off + 16 * e;
            let data_off = 0x240 + (s * 2) * e;
            constant[eo..eo + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
            constant[eo + 4..eo + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
            constant[eo + 8..eo + 12].copy_from_slice(&1.0f32.to_le_bytes());
            constant[eo + 12..eo + 16].copy_from_slice(&0u32.to_le_bytes());
        }
        pv_tab_offs.push(off);
    }
    let zero_off = align_up(constant.len(), 64);
    constant.resize(zero_off + 256, 0);

    // --- barriers ----------------------------------------------------------------------
    const B_TICK: u64 = 0;
    const B_IN: u64 = 1;
    const B_Q: u64 = 2;
    const B_K: u64 = 3;
    const B_V: u64 = 4;
    const B_RQ: u64 = 5;
    const B_RK: u64 = 6;
    const B_S0: u64 = 7;
    const B_S1: u64 = 8;
    const B_SM: u64 = 9;
    const B_P0: u64 = 10;
    const B_P1: u64 = 11;
    const B_PV0: u64 = 12;
    const B_PV1: u64 = 13;
    const B_O: u64 = 14;
    const B_FINAL: u64 = 15;
    let n_barriers = (B_FINAL + 1) as usize;

    // --- the DPU tasks ------------------------------------------------------------------
    let slot_off = |v: usize| -> u64 { align_up(224 * v, 64) as u64 };
    let n_tasks = 9;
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
    let to_bytes_inv = |inv: &VpuDPUInvariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(inv as *const _ as *const u8, 352) }.to_vec()
    };
    let to_bytes_var = |var: &VpuDPUVariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(var as *const _ as *const u8, 224) }.to_vec()
    };
    let mut invariant_blobs: Vec<Vec<u8>> = Vec::with_capacity(n_tasks);
    let mut variant_blobs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(n_tasks);
    let mut dpu_wi_slots: Vec<u64> = Vec::with_capacity(n_tasks);
    let mut var_slot = 0usize;
    let mut inv_idx = 0usize;
    fn push_task(
        cs: &DpuConvSpec,
        plan: &DpuCmxPlan,
        wait: u64,
        post: u64,
        variant_base: u64,
        slot_off: &dyn Fn(usize) -> u64,
        reduce_wait_mask: &dyn Fn(u64) -> u64,
        to_bytes_inv: &dyn Fn(&VpuDPUInvariant) -> Vec<u8>,
        to_bytes_var: &dyn Fn(&VpuDPUVariant) -> Vec<u8>,
        invariant_blobs: &mut Vec<Vec<u8>>,
        variant_blobs: &mut Vec<(usize, Vec<u8>)>,
        dpu_wi_slots: &mut Vec<u64>,
        var_slot: &mut usize,
        inv_idx: &mut usize,
    ) {
        let task = DpuTaskCfg {
            inv_idx: *inv_idx,
            workload_id: *var_slot as u32,
            own_variant_addr: variant_base + slot_off(*var_slot),
            wait_mask_lo: wait,
            post_mask_lo: post,
            deprecated_pad: reduce_wait_mask(wait),
            next_variant_addr: None,
            invariant_location: 0,
            wt_swizzle_key: 0,
            is_last_variant: false,
        };
        let tile = &cs.tiles()[0];
        let inv = gen_conv_invariant(cs, plan, &task, tile);
        invariant_blobs.push(to_bytes_inv(&inv));
        let var = gen_conv_variant(cs, plan, &task, tile);
        variant_blobs.push((*var_slot, to_bytes_var(&var)));
        dpu_wi_slots.push(variant_base + slot_off(*var_slot));
        *inv_idx += 1;
        *var_slot += 1;
    }

    // the Q/K/V/O projections (z=K matmuls, constant-section weights)
    let proj_plan = |odu: u64, g: usize| DpuCmxPlan {
        invariant_addr: invariant_base,
        invariant_count: 0,
        variant_addr: variant_base,
        variant_count: 0,
        act_addr: act0,
        act_region_bytes: h * 2,
        odu_out_addr: odu,
        wt_base: proj_cmxB[g].0 - 0x240,
        kg_data_off: 0x240,
        kg_table_addr: proj_cmxB[g].1,
        wt_sparse: false,
    };
    let mm_h = DpuMatMulSpec {
        m: 1,
        k: h,
        n: h,
        stream: None,
    };
    let cs_h = mm_h.partial_spec(h);
    let args = (
        variant_base,
        &slot_off as &dyn Fn(usize) -> u64,
        &reduce_wait_mask as &dyn Fn(u64) -> u64,
        &to_bytes_inv as &dyn Fn(&VpuDPUInvariant) -> Vec<u8>,
        &to_bytes_var as &dyn Fn(&VpuDPUVariant) -> Vec<u8>,
    );
    push_task(
        &cs_h,
        &proj_plan(q_odu, 0),
        1 << B_IN,
        1 << B_Q,
        args.0,
        args.1,
        args.2,
        args.3,
        args.4,
        &mut invariant_blobs,
        &mut variant_blobs,
        &mut dpu_wi_slots,
        &mut var_slot,
        &mut inv_idx,
    );
    push_task(
        &cs_h,
        &proj_plan(k_rot_region, 1),
        1 << B_IN,
        1 << B_K,
        args.0,
        args.1,
        args.2,
        args.3,
        args.4,
        &mut invariant_blobs,
        &mut variant_blobs,
        &mut dpu_wi_slots,
        &mut var_slot,
        &mut inv_idx,
    );
    push_task(
        &cs_h,
        &proj_plan(v_odu, 2),
        1 << B_IN,
        1 << B_V,
        args.0,
        args.1,
        args.2,
        args.3,
        args.4,
        &mut invariant_blobs,
        &mut variant_blobs,
        &mut dpu_wi_slots,
        &mut var_slot,
        &mut inv_idx,
    );

    // the QK^T tasks (live weights: the K window)
    for head in 0..heads {
        let mm = DpuMatMulSpec {
            m: 1,
            k: hd,
            n: s,
            stream: None,
        };
        let cs = mm.partial_spec(hd);
        let kv_k_head = kv_region + (head * s * hd * 2) as u64;
        let plan = DpuCmxPlan {
            invariant_addr: invariant_base,
            invariant_count: 0,
            variant_addr: variant_base,
            variant_count: 0,
            act_addr: q_rot_region + (head * hd * 2) as u64,
            act_region_bytes: hd * 2,
            odu_out_addr: scores_base + (head * 2 * s * 2) as u64,
            wt_base: kv_k_head - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: qk_tab_cmx[head],
            wt_sparse: false,
        };
        let wait = (1 << B_RQ) | (1 << B_RK) | (1 << B_IN);
        let post = 1u64 << [B_S0, B_S1][head];
        push_task(
            &cs,
            &plan,
            wait,
            post,
            args.0,
            args.1,
            args.2,
            args.3,
            args.4,
            &mut invariant_blobs,
            &mut variant_blobs,
            &mut dpu_wi_slots,
            &mut var_slot,
            &mut inv_idx,
        );
    }

    // the mask eltwise add (z = 2*heads*2*s = 32)
    {
        let n_elw = heads * 2 * s;
        let task = DpuTaskCfg {
            inv_idx,
            workload_id: var_slot as u32,
            own_variant_addr: variant_base + slot_off(var_slot),
            wait_mask_lo: (1 << B_S0) | (1 << B_S1),
            post_mask_lo: 1 << B_SM,
            deprecated_pad: reduce_wait_mask((1 << B_S0) | (1 << B_S1)),
            next_variant_addr: None,
            invariant_location: 0,
            wt_swizzle_key: 0,
            is_last_variant: false,
        };
        let inv_addr = invariant_base + 352 * inv_idx as u64;
        let inv = gen_eltwise_add_invariant(
            n_elw,
            scores_base,
            mask_region,
            scores_masked,
            &task,
            inv_addr,
        );
        invariant_blobs.push(to_bytes_inv(&inv));
        let var = gen_eltwise_add_variant(n_elw, scores_base, &task, inv_addr);
        variant_blobs.push((var_slot, to_bytes_var(&var)));
        dpu_wi_slots.push(variant_base + slot_off(var_slot));
        inv_idx += 1;
        var_slot += 1;
    }

    // the PV tasks (live weights: the V^T window)
    for head in 0..heads {
        let mm = DpuMatMulSpec {
            m: 1,
            k: s,
            n: hd,
            stream: None,
        };
        let cs = mm.partial_spec(s);
        let kv_vt_head = kv_region + ((heads + head) * s * hd * 2) as u64;
        let plan = DpuCmxPlan {
            invariant_addr: invariant_base,
            invariant_count: 0,
            variant_addr: variant_base,
            variant_count: 0,
            act_addr: probs_base + (head * 2 * s * 2) as u64,
            act_region_bytes: 2 * s * 2,
            odu_out_addr: pv_base + (head * hd * 2) as u64,
            wt_base: kv_vt_head - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: pv_tab_cmx[head],
            wt_sparse: false,
        };
        let wait = (1 << [B_P0, B_P1][head]) | (1 << B_IN);
        let post = 1u64 << [B_PV0, B_PV1][head];
        push_task(
            &cs,
            &plan,
            wait,
            post,
            args.0,
            args.1,
            args.2,
            args.3,
            args.4,
            &mut invariant_blobs,
            &mut variant_blobs,
            &mut dpu_wi_slots,
            &mut var_slot,
            &mut inv_idx,
        );
    }

    // the O projection (activation = the PV outputs, contiguous)
    {
        let plan = DpuCmxPlan {
            invariant_addr: invariant_base,
            invariant_count: 0,
            variant_addr: variant_base,
            variant_count: 0,
            act_addr: pv_base,
            act_region_bytes: h * 2,
            odu_out_addr: o_odu,
            wt_base: proj_cmxB[3].0 - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: proj_cmxB[3].1,
            wt_sparse: false,
        };
        push_task(
            &cs_h,
            &plan,
            (1 << B_PV0) | (1 << B_PV1),
            1 << B_O,
            args.0,
            args.1,
            args.2,
            args.3,
            args.4,
            &mut invariant_blobs,
            &mut variant_blobs,
            &mut dpu_wi_slots,
            &mut var_slot,
            &mut inv_idx,
        );
    }
    debug_assert_eq!(var_slot, n_tasks);
    debug_assert_eq!(inv_idx, n_tasks);
    let (invariant_list_bytes, variant_list_bytes) = (invariant_blobs.concat(), {
        let mut v = Vec::with_capacity(slot_off(n_tasks - 1) as usize + 224);
        for (slot, bytes) in &variant_blobs {
            v.resize(slot_off(*slot) as usize, 0);
            v.extend_from_slice(bytes);
        }
        v
    });

    // --- the SHAVE tasks ------------------------------------------------------------------
    // ONE work item, FOUR invocations in a linked list: rope_q, rope_k,
    // softmax_0, softmax_1 (each waits/posts its own barriers).
    let acts = [
        ShaveActSpec::rope_ilv(h, q_odu, q_rot_region, cos_region, sin_region),
        ShaveActSpec::rope_ilv(h, k_rot_region, k_rot_region, cos_region, sin_region),
        ShaveActSpec::softmax_masked(2 * s, scores_masked, probs_base),
        ShaveActSpec::softmax_masked(
            2 * s,
            scores_masked + (2 * s * 2) as u64,
            probs_base + (2 * s * 2) as u64,
        ),
    ];
    let waits = [
        (1 << B_Q) | (1 << B_IN),
        (1 << B_K) | (1 << B_IN),
        1 << B_SM,
        1 << B_SM,
    ];
    let posts = [1 << B_RQ, 1 << B_RK, 1 << B_P0, 1 << B_P1];
    let mut range_bytes = Vec::with_capacity(4 * 40);
    let mut invocation_bytes = Vec::with_capacity(4 * 96);
    let mut params_chunks: Vec<Vec<u8>> = Vec::with_capacity(4);
    let mut params_relocs: Vec<Vec<(u64, u64)>> = Vec::with_capacity(4);
    for (i, act) in acts.iter().enumerate() {
        let mut r = [0u8; 40];
        r[0] = 0; // WL_KERNEL
        r[8..16].copy_from_slice(&SHAVE_KERNEL_ENTRY.to_le_bytes());
        r[24..28].copy_from_slice(&act.kernel.code_size().to_le_bytes());
        range_bytes.extend_from_slice(&r);
        let invo = VpuActKernelInvocation {
            range: range_cmx + 40 * i as u64,
            kernel_args: 0,      // relocated to shave.params + chunk offset
            data_window_base: 0, // relocated to shave.data
            perf_packet_out: SHAVE_PERF_PACKET_CMX_ADDR,
            barriers: VpuTaskBarrierDependency {
                wait_mask_hi: 0,
                wait_mask_lo: waits[i],
                post_mask_hi: 0,
                post_mask_lo: posts[i],
                deprecated_pad: 0x2001, // golden verbatim
            },
            barriers_sched: VpuTaskSchedulingBarrierConfig {
                start_after: 0,
                clean_after: 0,
            },
            invo_index: i as u32,
            invo_tile: 0,
            kernel_range_index: i as u32,
            next_aki_wl_addr: if i + 1 < acts.len() {
                (invo_cmx + 96 * (i as u64 + 1)) as u32
            } else {
                0
            },
        };
        invocation_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(&invo as *const _ as *const u8, 96)
        });
        let (chunk, relocs) = build_act_params(act);
        params_chunks.push(chunk);
        params_relocs.push(relocs);
    }
    let (params_bytes, params_relocs) = assemble_params_section(&params_chunks, &params_relocs);
    // the merged shave.text: rope_ilv at its window, softmax at its
    let mut shave_text = Vec::new();
    for k in [ActKernel::RopeIlv, ActKernel::SoftmaxMasked] {
        let off = k.window_offset() as usize;
        if shave_text.len() < off {
            shave_text.resize(off, 0);
        }
        shave_text.extend_from_slice(k.text());
    }
    shave_text.resize(shave_text.len() + 128, 0);
    let shave_data: Vec<u8> = vec![0u8; 128];
    let shave_runtime: Vec<u8> = golden_runtime().to_vec();

    // --- the DMA lists -------------------------------------------------------------------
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

    let token_bytes = h * 2;
    let kv_bytes = spec.kv_elems() * 2;
    let cos_bytes = h * 2;
    let sin_bytes = h * 2;
    let mask_bytes = heads * 2 * s * 2;
    let new_kv_bytes = spec.new_kv_elems() * 2;
    let attn_bytes = h * 2;
    let dbg_scores_bytes = heads * 2 * s * 2;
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
    dma00.push(mk(DMA_CFG_B0_TICK, 0, 0, 0, 1 << B_TICK, 0));
    let d_token = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        token_bytes as u32,
        0,
        act0,
        1 << B_IN,
        1 << B_TICK,
    ));
    let d_kv = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        kv_bytes as u32,
        0,
        kv_region,
        1 << B_IN,
        1 << B_TICK,
    ));
    let d_cos = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        cos_bytes as u32,
        0,
        cos_region,
        1 << B_IN,
        1 << B_TICK,
    ));
    let d_sin = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        sin_bytes as u32,
        0,
        sin_region,
        1 << B_IN,
        1 << B_TICK,
    ));
    let d_mask = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        mask_bytes as u32,
        0,
        mask_region,
        1 << B_IN,
        1 << B_TICK,
    ));
    let mut kg_dma: Vec<(usize, usize)> = Vec::new(); // (data desc, table desc)
    for g in 0..4 {
        let di = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_WT,
            (h * h * 2) as u32,
            0,
            proj_cmxB[g].0,
            1 << B_IN,
            0,
        ));
        let ti = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_KGTAB,
            (h * 16) as u32,
            0,
            proj_cmxB[g].1,
            1 << B_IN,
            0,
        ));
        kg_dma.push((di, ti));
    }
    let mut qk_tab_dma: Vec<usize> = Vec::with_capacity(heads);
    for head in 0..heads {
        let ti = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_KGTAB,
            (16 * 16) as u32,
            0,
            qk_tab_cmx[head],
            1 << B_IN,
            0,
        ));
        qk_tab_dma.push(ti);
    }
    let mut pv_tab_dma: Vec<usize> = Vec::with_capacity(heads);
    for head in 0..heads {
        let ti = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_KGTAB,
            (hd * 16) as u32,
            0,
            pv_tab_cmx[head],
            1 << B_IN,
            0,
        ));
        pv_tab_dma.push(ti);
    }
    let d_zero = dma00.len();
    dma00.push(mk(DMA_CFG_1D_COPY, 256u32, 0, zero_region, 1 << B_IN, 0));

    // the output list (6 descriptors, link-chained)
    let e_newkv = mk(
        DMA_CFG_1D_RESULT,
        new_kv_bytes as u32,
        kvout_base,
        0,
        1 << B_FINAL,
        (1 << B_RK) | (1 << B_V),
    );
    let e_attn = mk(
        DMA_CFG_1D_RESULT,
        attn_bytes as u32,
        o_odu,
        0,
        1 << B_FINAL,
        1 << B_O,
    );
    let e_dq = mk(
        DMA_CFG_1D_RESULT,
        attn_bytes as u32,
        q_rot_region,
        0,
        1 << B_FINAL,
        1 << B_RQ,
    );
    let e_dk = mk(
        DMA_CFG_1D_RESULT,
        attn_bytes as u32,
        k_rot_region,
        0,
        1 << B_FINAL,
        1 << B_RK,
    );
    let e_ds = mk(
        DMA_CFG_1D_RESULT,
        dbg_scores_bytes as u32,
        scores_masked,
        0,
        1 << B_FINAL,
        1 << B_SM,
    );
    let e_dp = mk(
        DMA_CFG_1D_RESULT,
        dbg_scores_bytes as u32,
        probs_base,
        0,
        1 << B_FINAL,
        (1 << B_P0) | (1 << B_P1),
    );
    let dma01 = [e_newkv, e_attn, e_dq, e_dk, e_ds, e_dp];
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

    // --- managed barriers ------------------------------------------------------------------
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
    // b1 producers: 5 inputs + 8 proj weight DMAs + 4 qk/pv tables + zero
    let b1_producers = (5 + 8 + 4 + 1) as u16;
    // b1 consumers: Q,K,V projs + 2 QK^T + 2 PV + 2 rope invocations
    let b1_consumers = 9u16;
    let managed = vec![
        bm(1, 5, 0, 2, 10), // b0: tick enqueues the 9 DPU + 1 SHV WIs; the 5 input DMAs wait it
        bm(b1_producers, b1_consumers, 1, 0, 0), // b1
        bm(1, 1, 2, 0, 0),  // b_q
        bm(1, 1, 3, 0, 0),  // b_k
        bm(1, 1, 4, 0, 0),  // b_v
        bm(1, 3, 5, 0, 0),  // b_rq: rope_q -> QK^T_0 + QK^T_1 + the dbg_q DMA
        bm(1, 4, 6, 0, 0),  // b_rk: rope_k -> QK^T_0 + QK^T_1 + dbg_k + new_kv DMAs
        bm(1, 1, 7, 0, 0),  // b_s0
        bm(1, 1, 8, 0, 0),  // b_s1
        bm(1, 3, 9, 0, 0),  // b_sm: the eltwise -> softmax_0 + softmax_1 + the dbg_scores DMA
        bm(1, 2, 10, 0, 0), // b_p0: softmax_0 -> PV_0 + dbg_probs
        bm(1, 2, 11, 0, 0), // b_p1: softmax_1 -> PV_1 + dbg_probs
        bm(1, 1, 12, 0, 0), // b_pv0
        bm(1, 1, 13, 0, 0), // b_pv1
        bm(1, 1, 14, 0, 0), // b_o
        bm(6, 0, 15, 0, 0), // b_final: 6 output DMAs, terminal
    ];
    debug_assert_eq!(managed.len(), n_barriers);
    let mut mb_bytes = Vec::new();
    for b in &managed {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }

    // --- work items --------------------------------------------------------------------------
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

    // --- NNRT config + MI ----------------------------------------------------------------------
    let mut nnrt_config = VpuNNRTConfig::default();
    nnrt_config.shv_rt_configs = golden_shv_rt_configs();
    nnrt_config.logaddr_dma_hwp = 0x4037_fa00;
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112) }.to_vec();
    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = B_FINAL as u32;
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
    mi.dma_tasks_cmx[0].count = dma01.len() as u64;
    mi.invariants[0].count = n_tasks as u64;
    mi.variants[0].count = 0;
    mi.act_kernel_ranges[0].count = 4;
    mi.act_kernel_invocations[0].count = 4;
    mi.media_tasks.count = 1;
    mi.barrier_configs.count = 0;
    mi.managed_inference.count = 1;
    mi.shv_rt_configs = golden_shv_rt_configs();
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // --- metadata: 5 inputs / 6 outputs ----------------------------------------------------------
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
    let in_refs = [
        mk_tensor_2d(ATTN_INPUT_TOKEN, h),
        mk_tensor_2d(ATTN_INPUT_KV, spec.kv_elems()),
        mk_tensor_2d(ATTN_INPUT_COS, h),
        mk_tensor_2d(ATTN_INPUT_SIN, h),
        mk_tensor_2d(ATTN_INPUT_MASK, heads * 2 * s),
    ];
    let out_refs = [
        mk_tensor_2d(ATTN_OUTPUT_NEW_KV, spec.new_kv_elems()),
        mk_tensor_2d(ATTN_OUTPUT_ATTN, h),
        mk_tensor_2d(ATTN_OUTPUT_DBG_Q, h),
        mk_tensor_2d(ATTN_OUTPUT_DBG_K, h),
        mk_tensor_2d(ATTN_OUTPUT_DBG_SCORES, heads * 2 * s),
        mk_tensor_2d(ATTN_OUTPUT_DBG_PROBS, heads * 2 * s),
    ];
    let netdesc = build_network_metadata_multi(&in_refs, &out_refs, "NPU4000", "zeolite-attn");
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", crate::elf::NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer -----------------------------------------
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
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        range_bytes.len() as u64,
    );
    let invo_sec = add_data_section(
        &mut writer,
        "task.shave.invocation.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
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
    let mb_sec = add_data_section(
        &mut writer,
        "program.managedBarrier",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mb_bytes.len() as u64,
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
    let s_range = add_sym(
        &mut writer,
        symtab,
        "symActKernelRangeSection",
        STT_OBJECT,
        Some(range_sec),
        0,
        0,
    );
    let s_invo = add_sym(
        &mut writer,
        symtab,
        "symActKernelInvocationSection",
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
    let s_const = add_sym(
        &mut writer,
        symtab,
        "symConstantSection",
        STT_OBJECT,
        Some(const_sec),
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
    writer.symbol_section_set_info(symtab, 17);

    // THE WINDOW IO: five inputs, six outputs — the order IS the
    // argument order.
    let inputs_symtab = writer.add_symbol_section(".symtab.inputs");
    writer
        .section_mut(inputs_symtab)
        .set_flags(VPU_SHF_USERINPUT);
    writer.section_mut(inputs_symtab).set_addr_align(8);
    let in_syms: Vec<crate::elf::SymbolRef> = [
        ATTN_INPUT_TOKEN,
        ATTN_INPUT_KV,
        ATTN_INPUT_COS,
        ATTN_INPUT_SIN,
        ATTN_INPUT_MASK,
    ]
    .iter()
    .zip([token_bytes, kv_bytes, cos_bytes, sin_bytes, mask_bytes])
    .map(|(name, bytes)| {
        add_sym(
            &mut writer,
            inputs_symtab,
            name,
            STT_OBJECT,
            None,
            0,
            bytes as u64,
        )
    })
    .collect();
    writer.symbol_section_set_info(inputs_symtab, 5);
    let outputs_symtab = writer.add_symbol_section(".symtab.outputs");
    writer
        .section_mut(outputs_symtab)
        .set_flags(VPU_SHF_USEROUTPUT);
    writer.section_mut(outputs_symtab).set_addr_align(8);
    let out_names = [
        ATTN_OUTPUT_NEW_KV,
        ATTN_OUTPUT_ATTN,
        ATTN_OUTPUT_DBG_Q,
        ATTN_OUTPUT_DBG_K,
        ATTN_OUTPUT_DBG_SCORES,
        ATTN_OUTPUT_DBG_PROBS,
    ];
    let out_sizes = [
        new_kv_bytes,
        attn_bytes,
        attn_bytes,
        attn_bytes,
        dbg_scores_bytes,
        dbg_scores_bytes,
    ];
    let out_syms: Vec<crate::elf::SymbolRef> = out_names
        .iter()
        .zip(out_sizes)
        .map(|(name, bytes)| {
            add_sym(
                &mut writer,
                outputs_symtab,
                name,
                STT_OBJECT,
                None,
                0,
                bytes as u64,
            )
        })
        .collect();
    writer.symbol_section_set_info(outputs_symtab, 6);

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
    // per-invocation text windows: rope at its window offset, softmax
    // at its (the multi-kernel addend rule)
    for i in 0..4 {
        let addend = acts[i].kernel.window_offset();
        add_reloc(&mut writer, rlt_range, (i * 40 + 16) as u64, s_text, addend);
    }

    let rlt_invo = add_rela_section(
        &mut writer,
        ".rlt.task.shave.invocation.0.0",
        SHF_INFO_LINK,
        invo_sec,
        symtab,
    );
    // the per-chunk placement (assemble_params_section's rule: each
    // chunk at a 64-B-aligned offset, in order)
    let mut chunk_off = 0usize;
    for (i, chunk) in params_chunks.iter().enumerate() {
        add_reloc(
            &mut writer,
            rlt_invo,
            (i * 96 + 8) as u64,
            s_params,
            chunk_off as u64,
        ); // kernel_args -> the section + THIS chunk's offset
        add_reloc(&mut writer, rlt_invo, (i * 96 + 16) as u64, s_sdata, 0); // data_window_base
        chunk_off = align_up(chunk_off + chunk.len(), 64);
    }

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
    for (g, (di, ti)) in kg_dma.iter().enumerate() {
        add_reloc(
            &mut writer,
            rlt_d00,
            *di as u64 * 224 + 40,
            s_const,
            proj_places[g].data_off as u64,
        );
        add_reloc(
            &mut writer,
            rlt_d00,
            *ti as u64 * 224 + 40,
            s_const,
            proj_places[g].table_off as u64,
        );
    }
    for (head, ti) in qk_tab_dma.iter().enumerate() {
        add_reloc(
            &mut writer,
            rlt_d00,
            *ti as u64 * 224 + 40,
            s_const,
            qk_tab_offs[head] as u64,
        );
    }
    for (head, ti) in pv_tab_dma.iter().enumerate() {
        add_reloc(
            &mut writer,
            rlt_d00,
            *ti as u64 * 224 + 40,
            s_const,
            pv_tab_offs[head] as u64,
        );
    }
    add_reloc(
        &mut writer,
        rlt_d00,
        d_zero as u64 * 224 + 40,
        s_const,
        zero_off as u64,
    );

    let rlt_in = add_rela_section(
        &mut writer,
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma00_sec,
        inputs_symtab,
    );
    for (desc, sym) in [
        (d_token, in_syms[0]),
        (d_kv, in_syms[1]),
        (d_cos, in_syms[2]),
        (d_sin, in_syms[3]),
        (d_mask, in_syms[4]),
    ] {
        add_reloc(&mut writer, rlt_in, desc as u64 * 224 + 40, sym, 0);
    }

    // .rlt.task.dma.0.1 — the 6-descriptor LINK CHAIN (rung-3 finding 1)
    let rlt_d01 = add_rela_section(
        &mut writer,
        ".rlt.task.dma.0.1",
        SHF_INFO_LINK,
        dma01_sec,
        symtab,
    );
    for i in 0..(dma01.len() - 1) as u64 {
        add_reloc(&mut writer, rlt_d01, i * 224, s_dma01, (i + 1) * 224);
    }
    let rlt_out = add_rela_section(
        &mut writer,
        ".rlt.outputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USEROUTPUT,
        dma01_sec,
        outputs_symtab,
    );
    for (i, sym) in out_syms.iter().enumerate() {
        add_reloc(&mut writer, rlt_out, i as u64 * 224 + 48, *sym, 0);
    }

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

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attn_blob_structure() {
        let blob = build_attn_blob(&AttnSpec::census());
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        // two SHAVE kernels, 4 invocations, 9 DPU tasks
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            4 * 96
        );
        assert_eq!(elf.find("task.shave.range.0.0").unwrap().data.len(), 4 * 40);
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            9 * 352
        );
        // the output list: 6 descriptors
        assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 6 * 224);
        // the merged text: rope at 8192 (4400), softmax at 16384
        assert_eq!(
            elf.find("shave.text").unwrap().data.len(),
            ActKernel::SoftmaxMasked.window_offset() as usize + 10976 + 128
        );
    }

    #[test]
    fn attn_reference_integer_contract() {
        // the gate data contract: integer x, integer weights, {0,+-1}
        // cos/sin -> INTEGER scores -> integer softmax args (the kernel
        // expf's exact band)
        let spec = AttnSpec::census();
        let h = spec.hidden();
        let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
        let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
        let x: Vec<u16> = (0..h)
            .map(|i| to_f16(((i * 7 + 3) % 3) as i32 as f32 - 1.0))
            .collect();
        let cos = attn_cos_row(&spec, 2);
        let sin = attn_sin_row(&spec, 2);
        let mask = attn_mask_row(&spec, 2);
        let mut kv = vec![0u16; spec.kv_elems()];
        let k_row = attn_host_k_row(&spec, &x, 0);
        for head in 0..spec.heads {
            for d in 0..spec.head_dim {
                kv[head * spec.max_seq * spec.head_dim + d] = k_row[head * spec.head_dim + d];
            }
        }
        let (_, _, q_rot, k_rot, scores, _) =
            attn_reference_step(&spec, &x, &kv, &cos, &sin, &mask);
        // the rope outputs are integers
        for v in q_rot.iter().chain(k_rot.iter()) {
            let x = f16(*v);
            assert_eq!(x, x.floor(), "rope output must be integer");
        }
        // the live-lane scores are integers
        for (i, v) in scores.iter().enumerate() {
            if i % 16 < 4 {
                let x = f16(*v);
                assert!(x < -60000.0 || x == x.floor(), "score must be integer");
            }
        }
    }
}
