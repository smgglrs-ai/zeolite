//! THE TRANSFORMER LAYER — LLM ladder rung 5 (the RUNG GATE): one full
//! Qwen-class decoder layer assembled from the rungs 1-4 primitives, on
//! the NPU, every output verified bit-exactly. `src/workload_layer.rs`
//! + the `zeolite layer --steps N` host loop.
//!
//! ## 1. The layer, as emitted
//!
//! The REAL model (DeepSeek-R1-Distill-Qwen-1.5B, config.json in
//! ~/.cache/zeolite/deepseek-r1-1.5b): hidden 1536, 12 Q / 2 KV heads
//! (GQA ratio 6), head_dim 128, intermediate 8960, 28 layers. The GATE
//! runs the SAME TOPOLOGY at reduced dims — the CMX budget is the hard
//! constraint (the full 8960-wide FFN needs 27.5 MB/GEMM of weights,
//! 20x the 1.36 MiB workspace; rung-1b weight streaming is the recorded
//! follow-up, not tonight's gate):
//!
//! ```text
//! QwenLayerSpec::scaled(): hidden 256 = 4 Q heads x 64 head_dim,
//!   2 KV heads (GQA ratio 2 — the real grouping mechanism, each KV
//!   head serving 2 Q heads), intermediate 448 (the rung-2 max-FFN
//!   class), window 8.
//! ```
//!
//! The chain (every mechanism the real layer has):
//!
//! ```text
//! x [1,256] --RMSNorm(gamma1)--> xn1
//! xn1 --Wq [256x256]--> q   \
//!     --Wk [256x128]--> k    | the rung-3 branch topology
//!     --Wv [256x128]--> v   /
//! q,k --rope(cos_t,sin_t)--> q_rot [256], k_rot [128]
//! per Q head h (group g = h/2):
//!   scores_h = (q_rot_h . K_window_g^T) * scale      [live weights]
//!   scores += mask_t            [eltwise add, JIT input 0/-65504]
//!   probs_h = softmax_inner_mask_aware(scores_h padded to 16)
//!   attn_h  = probs_h . V_window_g^T                  [z=K, k=8]
//! attn [4x64 = 256] --Wo [256x256]--> attn_out        (the O proj's
//!                                K dimension carries the head concat)
//! res1 = x + attn_out          [eltwise add — the residual primitive]
//! res1 --RMSNorm(gamma2)--> xn2
//! xn2 --Wup [256x448]--> up --swish--> act --Wdown [448x256]--> down
//! res2 = res1 + down           [eltwise add]
//! layer_out = res2             (the blob output)
//! ```
//!
//! 17 DPU work items (3 proj + 4 QK^T + mask eltwise + 4 PV + O proj
//! + res1 eltwise + up + down + res2 eltwise), ONE SHV work item with
//! a 9-invocation linked list (rms1, rope_q, rope_k, softmax x4, rms2,
//! swish — all FOUR prebuilt kernels: rms_norm, rope_ilv,
//! softmax_inner_mask_aware, activation_swish), 29 managed barriers,
//! 6 link-chained output DMAs, 5 JIT inputs (token, kv window, cos,
//! sin, mask). All intermediates CMX-resident; only the graph IO and
//! the weights touch DDR.
//!
//! ## 2. The numerics contract (bit-exact by construction)
//!
//! Every act kernel sits in its hardware-pinned domain and every GEMM
//! in an exact (order-independent) f32 class:
//!
//! - **x = +-16 dense** (the host's "embedding" rows). Both RMS rows
//!   are then EXACTLY 65536 = 4^8: the row f32 sum of squares of 256
//!   values of magnitude 16 is order-free exact, + eps 1e-6 is
//!   f32-invisible at 2^16 — so `ir = f16(1/sqrt(65536)) = 1/256`
//!   EXACTLY, an exact dyadic. gamma1 = 256 uniform returns xn1 = x
//!   (f16(f16(+-16/256)*256) = +-16, exact); gamma2 in {16,32} makes
//!   xn2 = +-{1,2} — INTEGER rows into the up-proj.
//! - **Wq/Wk are signed permutations** (per group, over the group's
//!   half of x): q_h = k_g as vectors, so the QK^T diagonal
//!   q_rot_t . k_rot_t = q_t . k_t (any {0,+-1} cos/sin pair map is a
//!   signed-scaled orthogonal transform — the dot is invariant up to
//!   the per-pair (c^2+s^2) scale, which multiplies diagonal and
//!   off-diagonal alike). The diagonal is ~2^14, the off-diagonals
//!   ~+-500: the softmax is EXACTLY ONE-HOT at slot t (every other
//!   live lane's exp argument <= -12 -> f16-subnormal -> FTZ 0; the
//!   rung-4 pin). The gate asserts the gap (>= 12) and the host
//!   regenerates x on the rare miss.
//! - **All scores, projections and residuals are INTEGERS** (the
//!   f32-exact, order-free class; the swish/expf pinned band).
//! - **The GQA rank contract, made explicit**: at ratio 2 the V path
//!   carries only 128 of the 256 residual channels — the attention
//!   output is a rank-128 perturbation. The gate's Wo returns it as
//!   -2*x on channels [0,128) and 0 on [128,256): res1 = [-x0 | x1],
//!   still +-16 dense (the second perfect-square row). This is the
//!   honest structure of GQA at ratio 2 — the attention CANNOT
//!   reconstruct the full residual stream, and the gate's weights say
//!   so algebraically rather than hiding it.
//! - **Wup rows carry <= 8 nonzeros in {-1,0,1}**: |up_out| <= 16,
//!   inside the swish kernel's probed integer band [-32,31].
//! - **Wdown is the rung-2 one-hot dyadic class** (single exact f32
//!   product per row — order-independent on the fractional swish
//!   output).
//! - The QK scale is 1.0 at the gate (ZEOLITE_LAYER_REAL_SCALE=1
//!   restores 1/sqrt(head_dim); the reference models any scale — the
//!   choice only moves the data inside the pinned expf domain).
//!
//! Documented divergences (each checked, not trusted):
//! - the CURRENT-step K/V rows are host-precomputed and pre-appended
//!   into the window (the rung-4 divergence: the blob's own k_rot/v
//!   outputs are verified bit-exact against them every step);
//! - the two Q heads of a GQA group COINCIDE (the Wq head blocks of a
//!   group equal its Wk block — the diagonal-dominance contract); the
//!   per-head task structure (4 QK^T, 4 PV, the 4-block concat) is
//!   fully exercised.
//!
//! Topology (virtual barrier ids, identity real-id map):
//!
//! ```text
//! list 0.0 (DDR DMA): task lists; tick -> b0 (enqueues the 17 DPU WIs
//!   + the SHV WI); x/kv/cos/sin/mask inputs, all weight/table/gamma
//!   DMAs (prod b1)
//! DPU: Q (b1|b_rms1 -> b_q), K (-> b_k), V (-> b_v), QK^T_h
//!   (b_rq|b_rk|b1 -> b_s_h), eltwise mask (b_s0..3 -> b_sm), PV_h
//!   (b_p_h|b1 -> b_pv_h), O (b_pv0..3 -> b_o), res1 add (b_o|b1 ->
//!   b_res1), up (b_rms2|b1 -> b_up), down (b_sw|b1 -> b_down), res2
//!   add (b_down|b_res1 -> b_res2)
//! SHV (ONE work item, 9-invocation linked list): rms1 (b1 -> b_rms1),
//!   rope_q (b_q|b1 -> b_rq), rope_k (b_k|b1 -> b_rk), softmax_h
//!   (b_sm -> b_p_h) x4, rms2 (b_res1|b1 -> b_rms2), swish (b_up ->
//!   b_sw)
//! list 0.1 (CMX DMA, 6 descriptors, LINK-CHAINED): new_kv
//!   (b_rk|b_v), layer_out (b_res2), attn_out (b_o), res1 (b_res1),
//!   dbg_scores (b_sm), dbg_probs (b_p0..3) — all prod b_final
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
    assemble_params_section, build_act_params, rms_reference, rope_reference,
    softmax_mask_reference, swish_reference, ActKernel, ShaveActSpec,
};

pub const LAYER_INPUT_TOKEN: &str = "token";
pub const LAYER_INPUT_KV: &str = "kv_history";
pub const LAYER_INPUT_COS: &str = "cos";
pub const LAYER_INPUT_SIN: &str = "sin";
pub const LAYER_INPUT_MASK: &str = "mask";
pub const LAYER_OUTPUT_NEW_KV: &str = "new_kv";
pub const LAYER_OUTPUT_LAYER: &str = "layer_out";
pub const LAYER_OUTPUT_ATTN: &str = "attn_out";
pub const LAYER_OUTPUT_RES1: &str = "res1";
pub const LAYER_OUTPUT_DBG_SCORES: &str = "dbg_scores_masked";
pub const LAYER_OUTPUT_DBG_PROBS: &str = "dbg_probs";

/// The RMS epsilon — the REAL Qwen value. At the gate's row sums
/// (65536 = 2^16) the f32 add of 1e-6 is below half an ulp: acc stays
/// exactly 65536.0 and ir stays the exact dyadic 1/256.
pub const LAYER_EPS: f32 = 1e-6;

/// The scaled Qwen decoder-layer shape (see the module doc §1).
#[derive(Clone, Copy, Debug)]
pub struct QwenLayerSpec {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub max_seq: usize,
}

impl QwenLayerSpec {
    /// The gate shape: hidden 256 = 4 Q x 64, GQA ratio 2,
    /// intermediate 448, window 8.
    pub fn scaled() -> Self {
        QwenLayerSpec {
            q_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            intermediate: 448,
            max_seq: 8,
        }
    }
    /// hidden = q_heads x head_dim (the real Qwen relationship:
    /// 1536 = 12 x 128).
    pub fn hidden(&self) -> usize {
        self.q_heads * self.head_dim
    }
    /// The KV projection width = kv_heads x head_dim (the real 256).
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// The GQA group of Q head h.
    pub fn group_of(&self, q_head: usize) -> usize {
        q_head * self.kv_heads / self.q_heads
    }
    /// kv_history elements: K [kv_heads][seq][hd] | V^T [kv_heads][hd][seq].
    pub fn kv_elems(&self) -> usize {
        2 * self.kv_heads * self.max_seq * self.head_dim
    }
    /// new_kv elements: the roped K row [kv_width] then the V row.
    pub fn new_kv_elems(&self) -> usize {
        2 * self.kv_width()
    }
    /// The QK^T PPE scale (rung-4 convention: 1.0 at the gate,
    /// ZEOLITE_LAYER_REAL_SCALE=1 restores 1/sqrt(head_dim)).
    pub fn qk_scale(&self) -> f32 {
        if std::env::var("ZEOLITE_LAYER_REAL_SCALE").is_ok() {
            let s = 1.0f64 / (self.head_dim as f64).sqrt();
            s as f32
        } else {
            1.0
        }
    }
}

// --- the weights (shared by the blob builder and the CPU reference) ------------------

/// A small deterministic mixer (the session's LCG shape).
fn mix3(a: u32, b: u32, c: u32) -> u32 {
    let mut state =
        a.wrapping_mul(0x27D4_EB2F) ^ b.wrapping_mul(0x9E37_79B9) ^ c.wrapping_mul(0x85EB_CA6B);
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    state ^= state >> 13;
    state
}

/// The Wq/Wk shared signed permutation: group g's block maps head-row
/// r to x column 128g + qk_perm(g, r) — injective (odd affine mod 128).
fn qk_perm(g: usize, r: usize) -> usize {
    (r * 61 + g * 37 + 5) % 128
}
fn qk_sgn(g: usize, r: usize) -> i32 {
    if (mix3(g as u32, r as u32, 0xA5A5_0000) >> 8) % 2 == 0 {
        1
    } else {
        -1
    }
}

/// The Wv signed permutation over x's HALF 0 (the rank-128 contract):
/// bijective [0,128) -> [0,128).
fn wv_perm(r: usize) -> usize {
    (r * 53 + 11) % 128
}
fn wv_sgn(r: usize) -> i32 {
    if (mix3(0xDEAD_BEEF, r as u32, 1) >> 8) % 2 == 0 {
        1
    } else {
        -1
    }
}
/// The inverse of wv_perm (wv_perm(r) == col).
fn wv_inv(col: usize) -> usize {
    (0..128)
        .find(|&r| wv_perm(r) == col)
        .expect("wv_perm bijective")
}

/// Wq [hidden x hidden]: head h's block = group g's signed permutation.
pub fn layer_wq(n: usize, k: usize) -> f32 {
    let head = n / 64;
    let g = head / 2;
    let r = n % 64;
    let col = 128 * g + qk_perm(g, r);
    if k == col {
        qk_sgn(g, r) as f32
    } else {
        0.0
    }
}

/// Wk [kv_width x hidden]: group g's block (IDENTICAL to the Wq head
/// blocks of its group — the diagonal-dominance contract).
pub fn layer_wk(n: usize, k: usize) -> f32 {
    let g = n / 64;
    let r = n % 64;
    let col = 128 * g + qk_perm(g, r);
    if k == col {
        qk_sgn(g, r) as f32
    } else {
        0.0
    }
}

/// Wv [kv_width x hidden]: the signed permutation of x's half 0.
pub fn layer_wv(n: usize, k: usize) -> f32 {
    let r = n % 128;
    if k == wv_perm(r) {
        wv_sgn(r) as f32
    } else {
        0.0
    }
}

/// Wo [hidden x q_width] over attn = [v_0 | v_0 | v_1 | v_1]: returns
/// -2*x on channels [0,128) (the rank-128 GQA contract — see the
/// module doc §2), 0 on [128,256).
pub fn layer_wo(n: usize, c: usize) -> f32 {
    if n >= 128 {
        return 0.0;
    }
    let r = wv_inv(n);
    let col = if r < 64 { r } else { r + 64 };
    if c == col {
        -2.0 * wv_sgn(r) as f32
    } else {
        0.0
    }
}

/// Wup [intermediate x hidden]: <= 8 nonzeros in {-1,0,1} per row —
/// |up_out| <= 8*|xn2| <= 16, inside the swish pinned integer band.
pub fn layer_wup(n: usize, k: usize) -> f32 {
    let mut w = 0i32;
    for i in 0..8 {
        let h = mix3(n as u32, i as u32, 0x5A5A_0000);
        let pos = (h % 256) as usize;
        if k == pos {
            w += ((h >> 8) % 3) as i32 - 1;
        }
    }
    w as f32
}

/// Wdown [hidden x intermediate]: the rung-2 one-hot dyadic class.
pub fn layer_wdown(n: usize, k: usize) -> f32 {
    let h = mix3(n as u32, 0xC0DE_0000, 7);
    let hot = (h % 448) as usize;
    if k != hot {
        return 0.0;
    }
    let mut num = ((h >> 8) % 16) as i32 - 8;
    if num == 0 {
        num = 1;
    }
    num as f32 / 256.0
}

/// gamma1: 256 uniform — the contract that returns xn1 = x (see §2).
pub fn layer_gamma1(_i: usize) -> f32 {
    256.0
}

/// gamma2: {16, 32} dyadic — xn2 = +-{1,2}.
pub fn layer_gamma2(i: usize) -> f32 {
    if i % 5 < 2 {
        32.0
    } else {
        16.0
    }
}

// --- the deterministic data ----------------------------------------------------------

/// The token "embedding" row: +-16 dense (the perfect-square RMS
/// contract — see the module doc §2).
pub fn layer_token(seed: u32, step: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let h = QwenLayerSpec::scaled().hidden();
    let mut state = seed ^ (step as u32).wrapping_mul(0x9E37_79B9);
    (0..h)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = if (state >> 8) % 2 == 0 { 16.0 } else { -16.0 };
            to_f16(v)
        })
        .collect()
}

/// The cos/sin cache value for position t, group g, pair i: {-1,0,1}
/// (the rung-4 exactness contract — the pair map is a signed-scaled
/// orthogonal transform).
fn layer_cs(t: usize, g: usize, i: usize, salt: u32) -> f32 {
    let h = mix3(
        (t as u32).wrapping_add(salt),
        g as u32,
        i as u32 ^ 0x1234_5678,
    );
    (((h >> 8) % 3) as i32 - 1) as f32
}

/// The host-fed cos row (384 elements): [R0 | R1 | R0 | R0 | R1 | R1]
/// where Rg is group g's 64-element interleaved head row — the K rope
/// reads [R0 | R1] at offset 0, the Q rope reads [R0 | R0 | R1 | R1]
/// at element offset 64 (heads 2g, 2g+1 share their KV group's
/// schedule — the dominance contract).
pub fn layer_cos_row(spec: &QwenLayerSpec, t: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let head_row = |g: usize| -> Vec<u16> {
        (0..spec.head_dim / 2)
            .flat_map(|i| {
                let v = to_f16(layer_cs(t, g, i, 0));
                vec![v, v]
            })
            .collect::<Vec<u16>>()
    };
    let r0 = head_row(0);
    let r1 = head_row(1);
    let mut row = Vec::with_capacity(6 * spec.head_dim);
    row.extend_from_slice(&r0);
    row.extend_from_slice(&r1);
    row.extend_from_slice(&r0);
    row.extend_from_slice(&r0);
    row.extend_from_slice(&r1);
    row.extend_from_slice(&r1);
    row
}

/// The host-fed sin row (the second schedule, salted).
pub fn layer_sin_row(spec: &QwenLayerSpec, t: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let head_row = |g: usize| -> Vec<u16> {
        (0..spec.head_dim / 2)
            .flat_map(|i| {
                let v = to_f16(layer_cs(t, g, i, 1000));
                vec![v, v]
            })
            .collect::<Vec<u16>>()
    };
    let r0 = head_row(0);
    let r1 = head_row(1);
    let mut row = Vec::with_capacity(6 * spec.head_dim);
    row.extend_from_slice(&r0);
    row.extend_from_slice(&r1);
    row.extend_from_slice(&r0);
    row.extend_from_slice(&r0);
    row.extend_from_slice(&r1);
    row.extend_from_slice(&r1);
    row
}

/// The host-fed mask row: [q_heads][16] — head rows carry m_t(j) = 0
/// for j <= t else the sentinel, then 8 permanent sentinels.
pub fn layer_mask_row(spec: &QwenLayerSpec, t: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let sentinel = to_f16(-65504.0);
    let mut row = Vec::with_capacity(spec.q_heads * 2 * spec.max_seq);
    for _ in 0..spec.q_heads {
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

/// The one-hot gap contract: for every head, the live-lane argmax is
/// slot t and the top-2 gap is >= 12 (every other exp argument
/// f16-FTZs to zero — the rung-4 pin). The host regenerates x on miss.
pub fn layer_gap_ok(scores_masked: &[u16], t: usize, q_heads: usize, s: usize) -> bool {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    for head in 0..q_heads {
        let row = &scores_masked[head * 2 * s..head * 2 * s + s];
        let live: Vec<f32> = row[..=t].iter().map(|&h| f16(h)).collect();
        if std::env::var("ZEOLITE_LAYER_GAP_DEBUG").is_ok() {
            eprintln!("gap_debug head {head} t {t}: {live:?}");
        }
        let max = live[t];
        if live.iter().any(|&v| v > max) {
            return false;
        }
        let second = live[..t].iter().cloned().fold(f32::MIN, f32::max);
        if t > 0 && max - second < 12.0 {
            return false;
        }
    }
    true
}

/// One full layer step's reference. Appends the current K/V into
/// `kv_hist` at slot t (the rung-4 host-divergence values — the blob
/// is fed the same window). Returns (new_kv, layer_out, attn_out,
/// res1, scores_masked, probs).
///
/// `strict` gates the ONE-HOT-dependent contract asserts (res1 = ±16
/// dense, the integer up_out): they hold only when the softmax is
/// one-hot at slot t, which the CALLER checks via `layer_gap_ok` — a
/// trial token that fails the gap runs non-strict first, and the
/// accepted token is re-run strict (the reference is deterministic).
#[allow(clippy::type_complexity)]
pub fn layer_reference_step(
    spec: &QwenLayerSpec,
    t: usize,
    x: &[u16],
    kv_hist: &mut [u16],
    cos_row: &[u16],
    sin_row: &[u16],
    mask_row: &[u16],
    strict: bool,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>) {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let h = spec.hidden();
    let kv = spec.kv_width();
    let hd = spec.head_dim;
    let s = spec.max_seq;
    let qh = spec.q_heads;
    let kvh = spec.kv_heads;
    assert_eq!(x.len(), h);
    assert_eq!(kv_hist.len(), spec.kv_elems());

    // --- RMSNorm 1 (the pinned model; the +-16 row makes acc exactly
    // 65536 and ir the exact dyadic 1/256)
    let mut acc1 = 0.0f32;
    for &xi in x.iter() {
        acc1 += f16(xi) * f16(xi);
    }
    acc1 += LAYER_EPS;
    let xn1: Vec<u16> = (0..h)
        .map(|i| rms_reference(x[i], to_f16(layer_gamma1(i)), acc1))
        .collect();
    for (i, &v) in xn1.iter().enumerate() {
        let xf = f16(v);
        assert_eq!(xf.abs(), 16.0, "xn1 must be +-16 (gamma1 = 256 contract)");
        let _ = i;
    }

    // --- the Q/K/V projections (exact integer GEMVs)
    let gemv = |w: &dyn Fn(usize, usize) -> f32, n: usize| -> Vec<u16> {
        (0..n)
            .map(|nn| {
                let mut acc = 0.0f32;
                for k in 0..h {
                    acc += w(nn, k) * f16(xn1[k]);
                }
                to_f16(acc)
            })
            .collect()
    };
    let q = gemv(&layer_wq, h);
    let k = gemv(&layer_wk, kv);
    let v = gemv(&layer_wv, kv);

    // --- RoPE (the pinned f16-arithmetic model): the Q row over the
    // [R0|R0|R1|R1] slice (element offset kv = after the K layout
    // [R0|R1]), the K row over [R0|R1]
    let cos_q = &cos_row[kv..kv + h];
    let sin_q = &sin_row[kv..kv + h];
    let cos_k = &cos_row[..kv];
    let sin_k = &sin_row[..kv];
    let q_rot = rope_reference(&q, cos_q, sin_q, 1);
    let k_rot = rope_reference(&k, cos_k, sin_k, 1);

    // --- the KV append (the host-divergence values; the blob's own
    // new_kv output is checked against these)
    for g in 0..kvh {
        for d in 0..hd {
            kv_hist[g * s * hd + t * hd + d] = k_rot[g * hd + d];
            kv_hist[kvh * s * hd + g * s * hd + d * s + t] = v[g * hd + d];
        }
    }
    let kv_k = |g: usize, slot: usize, d: usize| kv_hist[g * s * hd + slot * hd + d];
    let kv_v = |g: usize, d: usize, slot: usize| kv_hist[kvh * s * hd + g * s * hd + d * s + slot];

    // --- the attention per Q head
    let scale = spec.qk_scale();
    let mut scores_masked = vec![0u16; qh * 2 * s];
    let mut probs_all = vec![0u16; qh * 2 * s];
    let mut attn = vec![0u16; h];
    for head in 0..qh {
        let g = spec.group_of(head);
        for j in 0..s {
            let mut acc = 0.0f32;
            for d in 0..hd {
                acc += f16(q_rot[head * hd + d]) * f16(kv_k(g, j, d));
            }
            let score = f16(to_f16(acc * scale));
            let m = f16(mask_row[head * 2 * s + j]);
            scores_masked[head * 2 * s + j] = to_f16(score + m);
        }
        for j in s..2 * s {
            let m = f16(mask_row[head * 2 * s + j]);
            scores_masked[head * 2 * s + j] = to_f16(0.0 + m);
        }
        // the live-lane integer contract (the expf's exact band)
        for j in 0..=t {
            let sc = f16(scores_masked[head * 2 * s + j]);
            assert_eq!(sc, sc.floor(), "score must be integer");
        }
        let probs = softmax_mask_reference(&scores_masked[head * 2 * s..head * 2 * s + 2 * s], 0);
        probs_all[head * 2 * s..head * 2 * s + 2 * s].copy_from_slice(&probs);
        // PV: the 8-term f32 dot, one f16 round
        for d in 0..hd {
            let mut acc = 0.0f32;
            for j in 0..s {
                acc += f16(probs[j]) * f16(kv_v(g, d, j));
            }
            attn[head * hd + d] = to_f16(acc);
        }
    }

    // --- the O projection (exact integer GEMV over the head concat)
    let attn_out: Vec<u16> = (0..h)
        .map(|n| {
            let mut acc = 0.0f32;
            for c in 0..h {
                acc += layer_wo(n, c) * f16(attn[c]);
            }
            to_f16(acc)
        })
        .collect();

    // --- residual 1: the eltwise f16 add (the DPU PPE model)
    let res1: Vec<u16> = (0..h)
        .map(|i| to_f16(f16(x[i]) + f16(attn_out[i])))
        .collect();
    if strict {
        // (holds when the softmax is one-hot: attn = the current v row
        // and attn_out = -2 xn1 = -2x on half 0)
        for &r in res1.iter() {
            assert_eq!(
                f16(r) * f16(r),
                256.0,
                "res1 must be +-16 dense (the acc2 contract)"
            );
        }
    }

    // --- RMSNorm 2 (res1 is +-16 dense -> acc2 = 65536 exactly)
    let mut acc2 = 0.0f32;
    for &r in res1.iter() {
        acc2 += f16(r) * f16(r);
    }
    acc2 += LAYER_EPS;
    let xn2: Vec<u16> = (0..h)
        .map(|i| rms_reference(res1[i], to_f16(layer_gamma2(i)), acc2))
        .collect();

    // --- the Swish-gated FFN: up -> swish -> down
    let up: Vec<u16> = (0..spec.intermediate)
        .map(|n| {
            let mut acc = 0.0f32;
            for k in 0..h {
                acc += layer_wup(n, k) * f16(xn2[k]);
            }
            assert!(
                acc.abs() <= 31.0,
                "up_out[{n}] = {acc} — outside the swish pinned integer band"
            );
            if strict {
                // (integer only under the one-hot contract: xn2 integer
                // needs acc2 = 65536 exactly)
                assert_eq!(acc.fract(), 0.0, "up_out[{n}] = {acc} — not integer");
            }
            to_f16(acc)
        })
        .collect();
    let act: Vec<u16> = up.iter().map(|&u| swish_reference(u, 1.0)).collect();
    let down: Vec<u16> = (0..h)
        .map(|n| {
            let mut acc = 0.0f32;
            for k in 0..spec.intermediate {
                acc += layer_wdown(n, k) * f16(act[k]);
            }
            to_f16(acc)
        })
        .collect();

    // --- residual 2
    let res2: Vec<u16> = (0..h)
        .map(|i| to_f16(f16(res1[i]) + f16(down[i])))
        .collect();

    // new_kv = [k_rot | v]
    let mut new_kv = k_rot.clone();
    new_kv.extend_from_slice(&v);
    (new_kv, res2, attn_out, res1, scores_masked, probs_all)
}

// --- the blob ------------------------------------------------------------------------

/// Emits the full layer as one blob (see the module doc for the
/// topology and the numerics contract).
pub fn build_layer_blob(spec: &QwenLayerSpec) -> Vec<u8> {
    let h = spec.hidden();
    let kv = spec.kv_width();
    let hd = spec.head_dim;
    let s = spec.max_seq;
    let qh = spec.q_heads;
    let kvh = spec.kv_heads;
    let inter = spec.intermediate;
    assert_eq!(h % 16, 0, "hidden must be a multiple of 16");
    assert_eq!(kv % 16, 0, "kv_width must be a multiple of 16");
    assert_eq!(inter % 16, 0, "intermediate must be a multiple of 16");
    assert_eq!(s, 8, "the increment pins the window at 8 (the census gate)");
    assert_eq!(qh % kvh, 0, "GQA: q_heads must be a multiple of kv_heads");

    // --- the CMX plan (bump after the golden map, 64-B aligned) -----------------------
    let mut cursor = 0x18600u64;
    let mut next = |size: usize| -> u64 {
        let a = VPU_WORKSPACE_BASE + cursor;
        cursor += align_up(size.max(64), 64) as u64;
        a
    };
    let act0 = next(h * 2); // x (the token embedding)
    let xn1 = next(h * 2);
    let kv_region = next(spec.kv_elems() * 2); // K [g][s][hd] | V^T [g][hd][s]
    let cos_region = next(6 * hd * 2); // [R0|R1|R0|R0|R1|R1]
    let sin_region = next(6 * hd * 2);
    let mask_region = next(qh * 2 * s * 2);
    let zero_region = next(256); // the QK^T tail-KG zero data
    let q_odu = next(h * 2);
    // new_kv's output source: [k_rot | v] contiguous
    let kvout_base = next(2 * kv * 2);
    let k_rot_region = kvout_base;
    let v_odu = kvout_base + (kv * 2) as u64;
    let q_rot_region = next(h * 2);
    let scores_base = next(qh * 2 * s * 2); // [head][16 z] contiguous
    let scores_masked = next(qh * 2 * s * 2);
    let probs_base = next(qh * 2 * s * 2);
    let pv_base = next(h * 2); // the O-proj activation (the head concat)
    let o_odu = next(h * 2);
    let res1_region = next(h * 2);
    let xn2 = next(h * 2);
    let up_odu = next(inter * 2);
    let swish_out = next(inter * 2);
    let down_odu = next(h * 2);
    let res2_region = next(h * 2);
    let gamma1_cmx = next(h * 2);
    let gamma2_cmx = next(h * 2);
    // the six projection weights: (gemm index, rows, cols)
    // 0=Wq, 1=Wk, 2=Wv, 3=Wo, 4=Wup, 5=Wdown
    let proj_dims = [(h, h), (kv, h), (kv, h), (h, h), (inter, h), (h, inter)];
    let mut proj_cmxB: Vec<(u64, u64)> = Vec::with_capacity(6);
    for &(rows, cols) in proj_dims.iter() {
        let d = next(rows * cols * 2);
        let t = next(align_up(rows, 16) * 16);
        proj_cmxB.push((d, t));
    }
    let mut qk_tab_cmx: Vec<u64> = Vec::with_capacity(qh);
    let mut pv_tab_cmx: Vec<u64> = Vec::with_capacity(qh);
    for _ in 0..qh {
        qk_tab_cmx.push(next(16 * 16));
        pv_tab_cmx.push(next(hd * 16));
    }
    let n_shv_invos = 2 + qh + 3; // rms1, rope_q, rope_k, softmax x qh, rms2, swish
    let range_cmx = next(n_shv_invos * 40);
    let invo_cmx = next(n_shv_invos * 96);
    assert!(
        cursor <= 0x168000 - 64,
        "CMX budget exceeded: the layer blob needs {cursor:#x} bytes"
    );

    // --- the constant section ------------------------------------------------------------
    // [tick scratch 64][Wq/Wk/Wv/Wo/Wup/Wdown data+tab][qk tabs][pv
    // tabs][gamma1][gamma2][zeros]
    let mut constant: Vec<u8> = vec![0u8; 64];
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let weight_fns: [&dyn Fn(usize, usize) -> f32; 6] = [
        &layer_wq,
        &layer_wk,
        &layer_wv,
        &layer_wo,
        &layer_wup,
        &layer_wdown,
    ];
    struct Placement {
        data_off: usize,
        table_off: usize,
    }
    let mut proj_places: Vec<Placement> = Vec::with_capacity(6);
    for (g, &(rows, cols)) in proj_dims.iter().enumerate() {
        let kg_count = align_up(rows, 16);
        let kg_stride = cols * 2;
        let data_off = align_up(constant.len(), 64);
        constant.resize(data_off + kg_count * kg_stride, 0);
        for n in 0..rows {
            for k in 0..cols {
                let off = data_off + kg_stride * n + 2 * k;
                let bits = to_f16(weight_fns[g](n, k));
                constant[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let table_off = align_up(constant.len(), 64);
        constant.resize(table_off + kg_count * 16, 0);
        for e in 0..kg_count {
            let off = table_off + 16 * e;
            let data_off_entry = 0x240 + kg_stride * e;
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
    let mut qk_tab_offs: Vec<usize> = Vec::with_capacity(qh);
    for _head in 0..qh {
        let off = align_up(constant.len(), 64);
        constant.resize(off + 16 * 16, 0); // weight_num = align16(s) = 16
        qk_tab_offs.push(off);
    }
    let mut pv_tab_offs: Vec<usize> = Vec::with_capacity(qh);
    for _head in 0..qh {
        let off = align_up(constant.len(), 64);
        constant.resize(off + hd * 16, 0); // weight_num = align16(hd) = hd
        pv_tab_offs.push(off);
    }
    let gamma1_off = align_up(constant.len(), 64);
    constant.resize(gamma1_off + h * 2, 0);
    for i in 0..h {
        let bits = to_f16(layer_gamma1(i));
        constant[gamma1_off + 2 * i..gamma1_off + 2 * i + 2].copy_from_slice(&bits.to_le_bytes());
    }
    let gamma2_off = align_up(constant.len(), 64);
    constant.resize(gamma2_off + h * 2, 0);
    for i in 0..h {
        let bits = to_f16(layer_gamma2(i));
        constant[gamma2_off + 2 * i..gamma2_off + 2 * i + 2].copy_from_slice(&bits.to_le_bytes());
    }
    let zero_off = align_up(constant.len(), 64);
    constant.resize(zero_off + 256, 0);

    // the QK^T tab entries (live weights: the K window rows + the
    // zero tail; the scale word carries the QK scale)
    for head in 0..qh {
        let g = spec.group_of(head);
        let off = qk_tab_offs[head];
        let kv_k_head = kv_region + (g * s * hd * 2) as u64;
        let wt_base = kv_k_head - 0x240;
        for e in 0..16 {
            let eo = off + 16 * e;
            let data_off: u32 = if e < s {
                (0x240 + (hd * 2) * e) as u32
            } else {
                (zero_region - wt_base) as u32
            };
            constant[eo..eo + 4].copy_from_slice(&data_off.to_le_bytes());
            constant[eo + 4..eo + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
            constant[eo + 8..eo + 12].copy_from_slice(&spec.qk_scale().to_le_bytes());
            constant[eo + 12..eo + 16].copy_from_slice(&0u32.to_le_bytes());
        }
    }
    // the PV tab entries (live weights: the V^T window rows)
    for head in 0..qh {
        let g = spec.group_of(head);
        let _ = g;
        let off = pv_tab_offs[head];
        for e in 0..hd {
            let eo = off + 16 * e;
            let data_off = 0x240 + (s * 2) * e;
            constant[eo..eo + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
            constant[eo + 4..eo + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
            constant[eo + 8..eo + 12].copy_from_slice(&1.0f32.to_le_bytes());
            constant[eo + 12..eo + 16].copy_from_slice(&0u32.to_le_bytes());
        }
    }

    // --- barriers ----------------------------------------------------------------------
    const B_TICK: u64 = 0;
    const B_IN: u64 = 1;
    const B_RMS1: u64 = 2;
    const B_Q: u64 = 3;
    const B_K: u64 = 4;
    const B_V: u64 = 5;
    const B_RQ: u64 = 6;
    const B_RK: u64 = 7;
    const B_S0: u64 = 8;
    const B_S1: u64 = 9;
    const B_S2: u64 = 10;
    const B_S3: u64 = 11;
    const B_SM: u64 = 12;
    const B_P0: u64 = 13;
    const B_P1: u64 = 14;
    const B_P2: u64 = 15;
    const B_P3: u64 = 16;
    const B_PV0: u64 = 17;
    const B_PV1: u64 = 18;
    const B_PV2: u64 = 19;
    const B_PV3: u64 = 20;
    const B_O: u64 = 21;
    const B_RES1: u64 = 22;
    const B_RMS2: u64 = 23;
    const B_UP: u64 = 24;
    const B_SW: u64 = 25;
    const B_DOWN: u64 = 26;
    const B_RES2: u64 = 27;
    const B_FINAL: u64 = 28;
    let n_barriers = (B_FINAL + 1) as usize;
    let b_s = [B_S0, B_S1, B_S2, B_S3];
    let b_p = [B_P0, B_P1, B_P2, B_P3];
    let b_pv = [B_PV0, B_PV1, B_PV2, B_PV3];
    let n_tasks = 17usize; // DPU tasks

    // --- the DPU tasks ------------------------------------------------------------------
    let slot_off = |v: usize| -> u64 { align_up(224 * v, 64) as u64 };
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
    struct TaskEmitter {
        variant_base: u64,
        invariant_base: u64,
        invariant_blobs: Vec<Vec<u8>>,
        variant_blobs: Vec<(usize, Vec<u8>)>,
        dpu_wi_slots: Vec<u64>,
        var_slot: usize,
        inv_idx: usize,
    }
    impl TaskEmitter {
        fn cfg(&self, wait: u64, post: u64, reduce: &dyn Fn(u64) -> u64) -> DpuTaskCfg {
            DpuTaskCfg {
                inv_idx: self.inv_idx,
                workload_id: self.var_slot as u32,
                own_variant_addr: self.variant_base + align_up(224 * self.var_slot, 64) as u64,
                wait_mask_lo: wait,
                post_mask_lo: post,
                deprecated_pad: reduce(wait),
                next_variant_addr: None,
            }
        }
        fn push_conv(
            &mut self,
            cs: &DpuConvSpec,
            plan: &DpuCmxPlan,
            wait: u64,
            post: u64,
            reduce: &dyn Fn(u64) -> u64,
            to_bytes_inv: &dyn Fn(&VpuDPUInvariant) -> Vec<u8>,
            to_bytes_var: &dyn Fn(&VpuDPUVariant) -> Vec<u8>,
        ) {
            let task = self.cfg(wait, post, reduce);
            let tile = &cs.tiles()[0];
            let inv = gen_conv_invariant(cs, plan, &task, tile);
            self.invariant_blobs.push(to_bytes_inv(&inv));
            let var = gen_conv_variant(cs, plan, &task, tile);
            self.variant_blobs.push((self.var_slot, to_bytes_var(&var)));
            self.dpu_wi_slots
                .push(self.variant_base + align_up(224 * self.var_slot, 64) as u64);
            self.inv_idx += 1;
            self.var_slot += 1;
        }
        fn push_eltwise(
            &mut self,
            n: usize,
            a: u64,
            b: u64,
            out: u64,
            wait: u64,
            post: u64,
            reduce: &dyn Fn(u64) -> u64,
            to_bytes_inv: &dyn Fn(&VpuDPUInvariant) -> Vec<u8>,
            to_bytes_var: &dyn Fn(&VpuDPUVariant) -> Vec<u8>,
        ) {
            let task = self.cfg(wait, post, reduce);
            let inv_addr = self.invariant_base + 352 * self.inv_idx as u64;
            let inv = gen_eltwise_add_invariant(n, a, b, out, &task, inv_addr);
            self.invariant_blobs.push(to_bytes_inv(&inv));
            let var = gen_eltwise_add_variant(n, a, &task, inv_addr);
            self.variant_blobs.push((self.var_slot, to_bytes_var(&var)));
            self.dpu_wi_slots
                .push(self.variant_base + align_up(224 * self.var_slot, 64) as u64);
            self.inv_idx += 1;
            self.var_slot += 1;
        }
    }
    let mut em = TaskEmitter {
        variant_base,
        invariant_base,
        invariant_blobs: Vec::with_capacity(n_tasks),
        variant_blobs: Vec::with_capacity(n_tasks),
        dpu_wi_slots: Vec::with_capacity(n_tasks),
        var_slot: 0,
        inv_idx: 0,
    };

    // the Q/K/V projections (z=K matmuls, constant-section weights)
    let proj_plan = |odu: u64, g: usize| DpuCmxPlan {
        invariant_addr: invariant_base,
        invariant_count: 0,
        variant_addr: variant_base,
        variant_count: 0,
        act_addr: xn1,
        act_region_bytes: h * 2,
        odu_out_addr: odu,
        wt_base: proj_cmxB[g].0 - 0x240,
        kg_data_off: 0x240,
        kg_table_addr: proj_cmxB[g].1,
    };
    let mm_h = DpuMatMulSpec {
        m: 1,
        k: h,
        n: h,
        stream: None,
    };
    let cs_h = mm_h.partial_spec(h);
    let mm_kv = DpuMatMulSpec {
        m: 1,
        k: h,
        n: kv,
        stream: None,
    };
    let cs_kv = mm_kv.partial_spec(h);
    em.push_conv(
        &cs_h,
        &proj_plan(q_odu, 0),
        (1 << B_IN) | (1 << B_RMS1),
        1 << B_Q,
        &reduce_wait_mask,
        &to_bytes_inv,
        &to_bytes_var,
    );
    em.push_conv(
        &cs_kv,
        &proj_plan(k_rot_region, 1),
        (1 << B_IN) | (1 << B_RMS1),
        1 << B_K,
        &reduce_wait_mask,
        &to_bytes_inv,
        &to_bytes_var,
    );
    em.push_conv(
        &cs_kv,
        &proj_plan(v_odu, 2),
        (1 << B_IN) | (1 << B_RMS1),
        1 << B_V,
        &reduce_wait_mask,
        &to_bytes_inv,
        &to_bytes_var,
    );

    // the QK^T tasks (live weights: the K window)
    for head in 0..qh {
        let g = spec.group_of(head);
        let mm = DpuMatMulSpec {
            m: 1,
            k: hd,
            n: s,
            stream: None,
        };
        let cs = mm.partial_spec(hd);
        let kv_k_head = kv_region + (g * s * hd * 2) as u64;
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
        };
        em.push_conv(
            &cs,
            &plan,
            (1 << B_RQ) | (1 << B_RK) | (1 << B_IN),
            1 << b_s[head],
            &reduce_wait_mask,
            &to_bytes_inv,
            &to_bytes_var,
        );
    }

    // the mask eltwise add (z = q_heads * 2 * s = 64)
    em.push_eltwise(
        qh * 2 * s,
        scores_base,
        mask_region,
        scores_masked,
        (1 << B_S0) | (1 << B_S1) | (1 << B_S2) | (1 << B_S3),
        1 << B_SM,
        &reduce_wait_mask,
        &to_bytes_inv,
        &to_bytes_var,
    );

    // the PV tasks (live weights: the V^T window)
    for head in 0..qh {
        let g = spec.group_of(head);
        let mm = DpuMatMulSpec {
            m: 1,
            k: s,
            n: hd,
            stream: None,
        };
        let cs = mm.partial_spec(s);
        let kv_vt_head = kv_region + ((kvh + g) * s * hd * 2) as u64;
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
        };
        em.push_conv(
            &cs,
            &plan,
            (1 << b_p[head]) | (1 << B_IN),
            1 << b_pv[head],
            &reduce_wait_mask,
            &to_bytes_inv,
            &to_bytes_var,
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
        };
        em.push_conv(
            &cs_h,
            &plan,
            (1 << B_PV0) | (1 << B_PV1) | (1 << B_PV2) | (1 << B_PV3),
            1 << B_O,
            &reduce_wait_mask,
            &to_bytes_inv,
            &to_bytes_var,
        );
    }

    // residual 1: x + attn_out (the residual primitive)
    em.push_eltwise(
        h,
        act0,
        o_odu,
        res1_region,
        (1 << B_O) | (1 << B_IN),
        1 << B_RES1,
        &reduce_wait_mask,
        &to_bytes_inv,
        &to_bytes_var,
    );

    // the up projection
    {
        let mm = DpuMatMulSpec {
            m: 1,
            k: h,
            n: inter,
            stream: None,
        };
        let cs = mm.partial_spec(h);
        let plan = DpuCmxPlan {
            invariant_addr: invariant_base,
            invariant_count: 0,
            variant_addr: variant_base,
            variant_count: 0,
            act_addr: xn2,
            act_region_bytes: h * 2,
            odu_out_addr: up_odu,
            wt_base: proj_cmxB[4].0 - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: proj_cmxB[4].1,
        };
        em.push_conv(
            &cs,
            &plan,
            (1 << B_RMS2) | (1 << B_IN),
            1 << B_UP,
            &reduce_wait_mask,
            &to_bytes_inv,
            &to_bytes_var,
        );
    }

    // the down projection
    {
        let mm = DpuMatMulSpec {
            m: 1,
            k: inter,
            n: h,
            stream: None,
        };
        let cs = mm.partial_spec(inter);
        let plan = DpuCmxPlan {
            invariant_addr: invariant_base,
            invariant_count: 0,
            variant_addr: variant_base,
            variant_count: 0,
            act_addr: swish_out,
            act_region_bytes: inter * 2,
            odu_out_addr: down_odu,
            wt_base: proj_cmxB[5].0 - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: proj_cmxB[5].1,
        };
        em.push_conv(
            &cs,
            &plan,
            (1 << B_SW) | (1 << B_IN),
            1 << B_DOWN,
            &reduce_wait_mask,
            &to_bytes_inv,
            &to_bytes_var,
        );
    }

    // residual 2: res1 + down
    em.push_eltwise(
        h,
        res1_region,
        down_odu,
        res2_region,
        (1 << B_DOWN) | (1 << B_RES1),
        1 << B_RES2,
        &reduce_wait_mask,
        &to_bytes_inv,
        &to_bytes_var,
    );

    debug_assert_eq!(em.var_slot, n_tasks);
    debug_assert_eq!(em.inv_idx, n_tasks);
    let (invariant_list_bytes, variant_list_bytes) = (em.invariant_blobs.concat(), {
        let mut v = Vec::with_capacity(slot_off(n_tasks - 1) as usize + 224);
        for (slot, bytes) in &em.variant_blobs {
            v.resize(slot_off(*slot) as usize, 0);
            v.extend_from_slice(bytes);
        }
        v
    });

    // --- the SHAVE tasks ------------------------------------------------------------------
    // ONE work item, NINE invocations in a linked list (dataflow order):
    // rms1, rope_q, rope_k, softmax x4, rms2, swish.
    let acts: Vec<ShaveActSpec> = {
        let mut a = vec![
            ShaveActSpec::rms_norm(h, act0, xn1, gamma1_cmx, LAYER_EPS),
            ShaveActSpec::rope_ilv(
                h,
                q_odu,
                q_rot_region,
                cos_region + (kv * 2) as u64,
                sin_region + (kv * 2) as u64,
            ),
            ShaveActSpec::rope_ilv(kv, k_rot_region, k_rot_region, cos_region, sin_region),
        ];
        for head in 0..qh {
            a.push(ShaveActSpec::softmax_masked(
                2 * s,
                scores_masked + (head * 2 * s * 2) as u64,
                probs_base + (head * 2 * s * 2) as u64,
            ));
        }
        a.push(ShaveActSpec::rms_norm(
            h,
            res1_region,
            xn2,
            gamma2_cmx,
            LAYER_EPS,
        ));
        a.push(ShaveActSpec::swish(inter, up_odu, swish_out));
        a
    };
    let waits: Vec<u64> = {
        let mut w = vec![
            1 << B_IN,
            (1 << B_Q) | (1 << B_IN),
            (1 << B_K) | (1 << B_IN),
        ];
        for head in 0..qh {
            w.push(1 << B_SM);
        }
        w.push((1 << B_RES1) | (1 << B_IN));
        w.push(1 << B_UP);
        w
    };
    let posts: Vec<u64> = {
        let mut p = vec![1 << B_RMS1, 1 << B_RQ, 1 << B_RK];
        for head in 0..qh {
            p.push(1 << b_p[head]);
        }
        p.push(1 << B_RMS2);
        p.push(1 << B_SW);
        p
    };
    assert_eq!(acts.len(), n_shv_invos);
    let mut range_bytes = Vec::with_capacity(n_shv_invos * 40);
    let mut invocation_bytes = Vec::with_capacity(n_shv_invos * 96);
    let mut params_chunks: Vec<Vec<u8>> = Vec::with_capacity(n_shv_invos);
    let mut params_relocs: Vec<Vec<(u64, u64)>> = Vec::with_capacity(n_shv_invos);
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
    // the merged shave.text: each DISTINCT kernel at its 4-KiB window
    // (slot order — the ffn builder's rule), +128-B tail
    let mut kernels: Vec<ActKernel> = Vec::new();
    for act in &acts {
        if !kernels.contains(&act.kernel) {
            kernels.push(act.kernel);
        }
    }
    kernels.sort_by_key(|k| k.window_offset());
    let mut shave_text = Vec::new();
    for k in &kernels {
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
    let cos_bytes = 6 * hd * 2;
    let sin_bytes = 6 * hd * 2;
    let mask_bytes = qh * 2 * s * 2;
    let new_kv_bytes = spec.new_kv_elems() * 2;
    let layer_bytes = h * 2;
    let dbg_scores_bytes = qh * 2 * s * 2;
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
    for (g, &(rows, cols)) in proj_dims.iter().enumerate() {
        let di = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_WT,
            (align_up(rows, 16) * cols * 2) as u32,
            0,
            proj_cmxB[g].0,
            1 << B_IN,
            0,
        ));
        let ti = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_KGTAB,
            (align_up(rows, 16) * 16) as u32,
            0,
            proj_cmxB[g].1,
            1 << B_IN,
            0,
        ));
        kg_dma.push((di, ti));
    }
    let mut qk_tab_dma: Vec<usize> = Vec::with_capacity(qh);
    for head in 0..qh {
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
    let mut pv_tab_dma: Vec<usize> = Vec::with_capacity(qh);
    for head in 0..qh {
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
    let d_gamma1 = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        (h * 2) as u32,
        0,
        gamma1_cmx,
        1 << B_IN,
        0,
    ));
    let d_gamma2 = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        (h * 2) as u32,
        0,
        gamma2_cmx,
        1 << B_IN,
        0,
    ));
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
    let e_layer = mk(
        DMA_CFG_1D_RESULT,
        layer_bytes as u32,
        res2_region,
        0,
        1 << B_FINAL,
        1 << B_RES2,
    );
    let e_attn = mk(
        DMA_CFG_1D_RESULT,
        layer_bytes as u32,
        o_odu,
        0,
        1 << B_FINAL,
        1 << B_O,
    );
    let e_res1 = mk(
        DMA_CFG_1D_RESULT,
        layer_bytes as u32,
        res1_region,
        0,
        1 << B_FINAL,
        1 << B_RES1,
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
        (1 << B_P0) | (1 << B_P1) | (1 << B_P2) | (1 << B_P3),
    );
    let dma01 = [e_newkv, e_layer, e_attn, e_res1, e_ds, e_dp];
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
    let n_dpu_wis = n_tasks;
    let b1_producers = (5 + 12 + 2 * qh + 3) as u16; // inputs + proj weights + qk/pv tabs + zero/gammas
    let b1_consumers = (1 + 3 + 2 + qh + qh + 1 + 1 + 1 + 1) as u16; // rms1, QKV, ropes, QK^T, PV, res1, rms2, up, down
    let mut managed = vec![
        bm(1, 5, 0, 2, (n_dpu_wis + 1) as u32), // b0: tick enqueues the 17 DPU + 1 SHV WIs
        bm(b1_producers, b1_consumers, 1, 0, 0), // b1
        bm(1, 3, 2, 0, 0),                      // b_rms1: rms1 -> Q, K, V
        bm(1, 1, 3, 0, 0),                      // b_q
        bm(1, 1, 4, 0, 0),                      // b_k
        bm(1, 1, 5, 0, 0),                      // b_v: V -> new_kv DMA
        bm(1, qh as u16, 6, 0, 0),              // b_rq: rope_q -> the QK^T tasks
        bm(1, (qh + 1) as u16, 7, 0, 0),        // b_rk: rope_k -> QK^T + new_kv DMA
        bm(1, 1, 8, 0, 0),                      // b_s0
        bm(1, 1, 9, 0, 0),                      // b_s1
        bm(1, 1, 10, 0, 0),                     // b_s2
        bm(1, 1, 11, 0, 0),                     // b_s3
        bm(1, (qh + 1) as u16, 12, 0, 0),       // b_sm: eltwise -> softmax x4 + dbg_scores
        bm(1, 2, 13, 0, 0),                     // b_p0
        bm(1, 2, 14, 0, 0),                     // b_p1
        bm(1, 2, 15, 0, 0),                     // b_p2
        bm(1, 2, 16, 0, 0),                     // b_p3: softmax_h -> PV_h + dbg_probs
        bm(1, 1, 17, 0, 0),                     // b_pv0
        bm(1, 1, 18, 0, 0),                     // b_pv1
        bm(1, 1, 19, 0, 0),                     // b_pv2
        bm(1, 1, 20, 0, 0),                     // b_pv3: PV_h -> O proj
        bm(1, 2, 21, 0, 0),                     // b_o: O -> res1 eltwise + attn_out DMA
        bm(1, 3, 22, 0, 0),                     // b_res1: res1 -> rms2 + res2 + DMA
        bm(1, 1, 23, 0, 0),                     // b_rms2
        bm(1, 1, 24, 0, 0),                     // b_up
        bm(1, 1, 25, 0, 0),                     // b_sw
        bm(1, 1, 26, 0, 0),                     // b_down
        bm(1, 1, 27, 0, 0),                     // b_res2: res2 -> layer_out DMA
        bm(6, 0, 28, 0, 0),                     // b_final: 6 output DMAs, terminal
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
    for slot in &em.dpu_wi_slots {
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
    mi.act_kernel_ranges[0].count = n_shv_invos as u64;
    mi.act_kernel_invocations[0].count = n_shv_invos as u64;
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
        mk_tensor_2d(LAYER_INPUT_TOKEN, h),
        mk_tensor_2d(LAYER_INPUT_KV, spec.kv_elems()),
        mk_tensor_2d(LAYER_INPUT_COS, 6 * hd),
        mk_tensor_2d(LAYER_INPUT_SIN, 6 * hd),
        mk_tensor_2d(LAYER_INPUT_MASK, qh * 2 * s),
    ];
    let out_refs = [
        mk_tensor_2d(LAYER_OUTPUT_NEW_KV, spec.new_kv_elems()),
        mk_tensor_2d(LAYER_OUTPUT_LAYER, h),
        mk_tensor_2d(LAYER_OUTPUT_ATTN, h),
        mk_tensor_2d(LAYER_OUTPUT_RES1, h),
        mk_tensor_2d(LAYER_OUTPUT_DBG_SCORES, qh * 2 * s),
        mk_tensor_2d(LAYER_OUTPUT_DBG_PROBS, qh * 2 * s),
    ];
    let netdesc = build_network_metadata_multi(&in_refs, &out_refs, "NPU4000", "zeolite-layer");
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
        LAYER_INPUT_TOKEN,
        LAYER_INPUT_KV,
        LAYER_INPUT_COS,
        LAYER_INPUT_SIN,
        LAYER_INPUT_MASK,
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
        LAYER_OUTPUT_NEW_KV,
        LAYER_OUTPUT_LAYER,
        LAYER_OUTPUT_ATTN,
        LAYER_OUTPUT_RES1,
        LAYER_OUTPUT_DBG_SCORES,
        LAYER_OUTPUT_DBG_PROBS,
    ];
    let out_sizes = [
        new_kv_bytes,
        layer_bytes,
        layer_bytes,
        layer_bytes,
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
    // per-invocation text windows: each kernel at its window offset
    for i in 0..n_shv_invos {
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
        d_gamma1 as u64 * 224 + 40,
        s_const,
        gamma1_off as u64,
    );
    add_reloc(
        &mut writer,
        rlt_d00,
        d_gamma2 as u64 * 224 + 40,
        s_const,
        gamma2_off as u64,
    );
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
    fn layer_blob_structure() {
        let blob = build_layer_blob(&QwenLayerSpec::scaled());
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        // FOUR distinct SHAVE kernels, 9 invocations, 17 DPU tasks
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            9 * 96
        );
        assert_eq!(elf.find("task.shave.range.0.0").unwrap().data.len(), 9 * 40);
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            17 * 352
        );
        // the output list: 6 descriptors
        assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 6 * 224);
        // the merged text: swish@0, rms@4096, rope@8192, softmax@16384
        assert_eq!(
            elf.find("shave.text").unwrap().data.len(),
            ActKernel::SoftmaxMasked.window_offset() as usize + 10976 + 128
        );
        // 29 managed barriers, 20 work items (2 bootstrap + 17 DPU + 1 SHV)
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            29 * 24
        );
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 20 * 64);
        // 33 DDR DMA descriptors (4 lists + tick + 5 inputs + 12 weights
        // + 8 tabs + 2 gammas + zero)
        assert_eq!(elf.find("task.dma.0.0").unwrap().data.len(), 33 * 224);
    }

    #[test]
    fn layer_weights_gqa_composite() {
        // The rank-128 GQA contract: Wo . repeat(Wv . x) = -2x on
        // channels [0,128), 0 on [128,256) — for EVERY x (algebraic).
        let spec = QwenLayerSpec::scaled();
        let h = spec.hidden();
        let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
        let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
        for seed in [0u32, 7, 0xCAFEBABE] {
            let x = layer_token(seed, 3);
            // v = xn1 . Wv (xn1 = x — gamma1 = 256)
            let v: Vec<f32> = (0..spec.kv_width())
                .map(|n| {
                    let mut acc = 0.0f32;
                    for k in 0..h {
                        acc += layer_wv(n, k) * f16(x[k]);
                    }
                    acc
                })
                .collect();
            // attn = [v_0 | v_0 | v_1 | v_1]: head c/64, group (c/64)/2
            let attn: Vec<f32> = (0..h).map(|c| v[64 * (c / 128) + c % 64]).collect();
            let attn_out: Vec<f32> = (0..h)
                .map(|n| {
                    let mut acc = 0.0f32;
                    for c in 0..h {
                        acc += layer_wo(n, c) * attn[c];
                    }
                    acc
                })
                .collect();
            for (j, &o) in attn_out.iter().enumerate() {
                let want = if j < 128 { -2.0 * f16(x[j]) } else { 0.0 };
                assert_eq!(o, want, "seed {seed} channel {j}");
            }
        }
    }

    #[test]
    fn layer_reference_perfect_square_chain() {
        // The +-16 dense rows make BOTH RMS row-sums exactly 65536
        // (f32, order-free) and both irs the exact dyadic 1/256: the
        // whole layer stays inside the pinned kernel domains.
        let spec = QwenLayerSpec::scaled();
        let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
        let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
        let x = layer_token(0x1234_5678, 0);
        for &xi in x.iter() {
            let xf = f16(xi);
            assert_eq!(xf * xf, 256.0, "x must be +-16 dense");
        }
        let mut acc = 0.0f32;
        for &xi in x.iter() {
            acc += f16(xi) * f16(xi);
        }
        acc += LAYER_EPS;
        assert_eq!(acc, 65536.0);
        let ir = to_f16(1.0 / acc.sqrt());
        assert_eq!(f16(ir), 1.0 / 256.0);
    }

    #[test]
    fn layer_reference_step_contracts() {
        // The full multi-step decode loop in simulation: every step's
        // reference must satisfy its contracts (the same retry loop
        // the host harness runs).
        let spec = QwenLayerSpec::scaled();
        let s = spec.max_seq;
        let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
        let mut kv_hist = vec![0u16; spec.kv_elems()];
        for t in 0..s {
            let (x, out) = {
                let mut tries = 0usize;
                loop {
                    let x = layer_token(
                        0xABCD_1234u32
                            .wrapping_add(t as u32)
                            .wrapping_add((tries as u32).wrapping_mul(0x9E37_79B9)),
                        t,
                    );
                    let kv_base = kv_hist.clone();
                    let cos = layer_cos_row(&spec, t);
                    let sin = layer_sin_row(&spec, t);
                    let mask = layer_mask_row(&spec, t);
                    let out =
                        layer_reference_step(&spec, t, &x, &mut kv_hist, &cos, &sin, &mask, false);
                    if layer_gap_ok(&out.4, t, spec.q_heads, s) {
                        // the accepted token, re-run with the contract
                        // asserts armed (the reference is deterministic)
                        let out = layer_reference_step(
                            &spec,
                            t,
                            &x,
                            &mut kv_hist,
                            &cos,
                            &sin,
                            &mask,
                            true,
                        );
                        break (x, out);
                    }
                    tries += 1;
                    assert!(tries < 64, "step {t}: no gap-ok token in 64 tries");
                    kv_hist.copy_from_slice(&kv_base);
                }
            };
            let (new_kv, layer_out, attn_out, res1, scores, probs) = out;
            // new_kv = [k_rot | v]: integer, and the K row's group
            // slices are x-half permutations
            for &v in new_kv.iter() {
                assert_eq!(f16(v), f16(v).floor());
            }
            // attn_out = -2x on [0,128), 0 above (the rank-128 contract)
            for (j, &a) in attn_out.iter().enumerate() {
                let want = if j < 128 { -2.0 * f16(x[j]) } else { 0.0 };
                assert_eq!(f16(a), want);
            }
            // res1 = [-x0 | x1]: +-16 dense
            for (j, &r) in res1.iter().enumerate() {
                assert_eq!(f16(r) * f16(r), 256.0, "step {t} channel {j}");
            }
            // the softmax is one-hot at slot t (the FTZ pin)
            for head in 0..spec.q_heads {
                for j in 0..2 * s {
                    let p = f16(probs[head * 2 * s + j]);
                    if j == t {
                        assert_eq!(p, 1.0, "step {t} head {head}");
                    } else {
                        assert_eq!(p, 0.0, "step {t} head {head} lane {j}");
                    }
                }
            }
            // scores integer on the live lanes
            for head in 0..spec.q_heads {
                for j in 0..=t {
                    let sc = f16(scores[head * 2 * s + j]);
                    assert_eq!(sc, sc.floor());
                }
            }
            // the layer output is the residual composition — the FFN
            // must contribute (down is not identically zero)
            assert!(
                layer_out.iter().zip(res1.iter()).any(|(&a, &b)| a != b),
                "step {t}: the FFN must contribute to the layer output"
            );
        }
    }
}
