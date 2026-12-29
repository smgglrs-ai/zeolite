//! THE TRANSFORMER LAYER — LLM ladder rung 5 (the RUNG GATE): one full
//! Qwen-class decoder layer assembled from the rungs 1-4 primitives, on
//! the NPU, every output verified bit-exactly. `src/workload_layer.rs`
//! + the `zeolite layer --steps N` host loop. Stage 16 chains L of
//! these into a MODEL (`zeolite model --layers L`): the spec's `salt`
//! field gives every layer its own weights (see the salt notes on
//! `QwenLayerSpec`); docs/layer.md §9 is the multi-layer report.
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
//! ## 3. The in-blob KV append (the post-rung-5 follow-up)
//!
//! The rung-4/5 divergence — the HOST pre-computes the current K/V rows
//! and pre-appends them into the window before every submit — is gone:
//! the blob itself appends. Mechanism (all hardware-proven):
//!
//! - The K/V projections' outputs (k_rot post-rope, v) are written by
//!   CMX→DDR DMA descriptors DIRECTLY INTO the kv_history input buffer
//!   at slots [t0..t0+m) — the destination is a JIT-relocated per-step
//!   pointer: TWO extra graph inputs `kv_slot_k`/`kv_slot_v` whose host
//!   pointers advance to `kv + t0*hd*2` / `kv + V_off + t0*2` each
//!   step. The relocations are re-applied on EVERY execute-command
//!   allocation (elf_parser.cpp:1052-1104 → applyInputOutputs →
//!   vpux_hpi.cpp:486-493), exactly how the JIT tensor addresses work —
//!   this is the real system's own "write-in-place" KV design
//!   (docs/llm-npu-gap.md §2.1: "host writes new K/V into the KV buffer
//!   slot, graph only reads") with the write moved IN-GRAPH.
//! - K append: per KV group, ONE 1-D (m=1) / 2-D gather (m>1) copy of
//!   the m roped K rows into the K section's slots [t0..t0+m).
//! - V append: per (group, slot), ONE 2-D scatter (the golden
//!   dma0.0[7] ACT_SWIZZLE class) — the contiguous v row scattered as
//!   **2-B lanes** (hardware-proven at m=1 and m=4) into the V^T
//!   section's column; the V window is stored TRANSPOSED (the PV
//!   live-weight KG contract), so the append is a column write: hd 2-B
//!   lanes at the s*2 row stride.
//! - The window REFRESH: after the appends (barrier b_app), ONE 1-D
//!   DDR→CMX DMA re-copies the full updated window into the CMX
//!   kv_region (barrier b_win) — QK^T/PV wait b_win instead of the
//!   tick-time copy. The host NEVER touches kv_history between steps
//!   (it only seeds the initial state); the blob maintains the window.
//!   HARDWARE FINDING: the refresh MUST trail the weight/tab DMAs in
//!   list 0.0 — the DMA lists execute IN ORDER, and a b_app-waiting
//!   descriptor ahead of the bootstrap weight traffic deadlocks the
//!   job into a firmware ABORT (status 256).
//!
//! ## 4. The M>1 chunk (prefill)
//!
//! `build_layer_blob(spec, m)` emits the SAME layer at chunk width m
//! (m=1 is decode): the projections/QK^T/PV/O are M-GEMMs (M rides the
//! conv framing's Y axis — the rung-4 oracle form), the row kernels
//! (rms, rope, softmax, swish) get m invocations (one per row; the
//! ropes run PER HEAD/GROUP SLICE so the roped q blocks land packed per
//! head — the QK^T activation contract), and the CAUSAL structure
//! rides the rung-4 threshold mask, now PER-ROW: the mask JIT input is
//! [q_heads][m][2*max_seq] — row c lane j carries 0 for j <= t0+c else
//! the sentinel, so each row's softmax sees exactly its own live
//! prefix (slots [0..t0+c]).
//!
//! THE M>1 CAUSAL RULES (hardware- and reference-proven):
//! - **The sentinel is f16 −inf, not −65504.** The rung-4 threshold
//!   mask's dead band is only ±512 wide (threshold −64992); the
//!   chunk's FUTURE slots hold REAL K rows (scores up to ±2048), so
//!   any finite sentinel lets `score + sentinel` escape the dead band
//!   and the softmax counts future lanes as live. −inf pins every
//!   masked lane dead unconditionally (finite + −inf = −inf). The
//!   softmax kernel excludes −inf lanes exactly like the rung-4
//!   sentinels (hardware-verified: probs bit-exact).
//! - NEGATIVE RESULT (probed): the eltwise PPE's ppe_scale_lclamp
//!   does NOT apply on this path — masked lanes read −inf even with
//!   lclamp set to the threshold. (−inf is dead either way; the clamp
//!   is unused.)
//! - **Sub-z-line K: the M-position stride is align16(k)*2, not k*2.**
//!   PV's k = s = 8 is half a z-line; each M-position occupies one
//!   full 32-B z-line (the IDU's addressing atom). The softmax's OWN
//!   [m][2s] row block IS the PV M-GEMM activation (probs + the zero
//!   pad lanes) — a packed [m][8] activation misreads positions
//!   (hardware-found at m=4: 2 of 4 attention rows garbage).
//! - The PV head outputs [head][m][hd] are scattered into the
//!   [m][hidden] O-proj activation concat by 2-D scatter DMAs per head
//!   (the golden d3 class; m=1 skips it — the single row IS the
//!   concat).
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
/// The per-step KV-append destination anchors (the in-blob append, §3):
/// the host points kv_slot_k at `kv + t0*hd*2` and kv_slot_v at
/// `kv + V_off*2 + t0*2` each step; the append DMA descriptors' dst
/// words are JIT-relocated against these symbols (with per-group/per-
/// slot addends). Their tensor DATA is never read.
pub const LAYER_INPUT_KV_SLOT_K: &str = "kv_slot_k";
pub const LAYER_INPUT_KV_SLOT_V: &str = "kv_slot_v";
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
    /// The LAYER INDEX salt (stage 16 — the multi-layer model): the
    /// deterministic weight generators below mix this into their
    /// hashes so every layer of a chain carries its OWN weights while
    /// keeping the same algebraic contracts (signed permutations, the
    /// <=8-nonzero sparse class, the one-hot dyadic class — all
    /// salt-invariant). salt = 0 is BIT-IDENTICAL to the single-layer
    /// emitters (lkey(0) = 0), so every prior blob and gate is
    /// unchanged.
    pub salt: u32,
}

/// The resident-weight CMX ceiling: a projection whose KG data+
/// table exceed this streams (rung 1b). The scaled gate's largest
/// projection (Wup, 448x256x2 = 229,376 B) stays under it.
pub const LAYER_RESIDENT_LIMIT: usize = 256 * 1024;
/// The streamed KG data slot budget (one chunk's weights): picked so
/// the double-buffered pair (2 x slot) leaves room for the layer's
/// activations + task lists inside the 1440-KiB workspace (the max
/// chunk lands at Wup's 176 x 1536 x 2 = 540,672 B at the maximum
/// legal in-layer FFN width).
pub const LAYER_SLOT_BUDGET: usize = 545 * 1024;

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
            salt: 0,
        }
    }
    /// THE REAL 1.5B DIMENSIONS (DeepSeek-R1-Distill-Qwen-1.5B): hidden
    /// 1536 = 12 Q x 128 hd, 2 KV heads (GQA ratio 6), intermediate
    /// 8960, window 8. Every projection except none fits resident —
    /// Wq/Wo (4.7 MB) and the FFN pair (27.5 MB each) stream through
    /// the rung-1b machinery (see `proj_stream`).
    pub fn full_width() -> Self {
        QwenLayerSpec {
            q_heads: 12,
            kv_heads: 2,
            head_dim: 128,
            intermediate: 8960,
            max_seq: 8,
            salt: 0,
        }
    }
    /// hidden = q_heads x head_dim (the real Qwen relationship:
    /// 1536 = 12 x 128).
    pub fn hidden(&self) -> usize {
        self.q_heads * self.head_dim
    }
    /// Q heads per KV group (the GQA ratio: 2 scaled, 6 full width).
    pub fn heads_per_group(&self) -> usize {
        self.q_heads / self.kv_heads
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
    /// The V^T section base (in ELEMENTS) inside kv_history: after the
    /// K section [kv_heads][max_seq][head_dim].
    pub fn kv_v_off(&self) -> usize {
        self.kv_heads * self.max_seq * self.head_dim
    }
    /// new_kv elements: the roped K row [kv_width] then the V row.
    pub fn new_kv_elems(&self) -> usize {
        2 * self.kv_width()
    }
    /// The projection table: (rows, cols) per GEMM index — 0=Wq, 1=Wk,
    /// 2=Wv, 3=Wo, 4=Wup, 5=Wdown.
    pub fn proj_dims(&self) -> [(usize, usize); 6] {
        let h = self.hidden();
        let kv = self.kv_width();
        let inter = self.intermediate;
        [(h, h), (kv, h), (kv, h), (h, h), (inter, h), (h, inter)]
    }
    /// RUNG 1b — the per-projection weight-streaming chunk (None =
    /// resident, the rung-1/5 emission): a projection streams when its
    /// resident KG bytes exceed `LAYER_RESIDENT_LIMIT`, at the largest
    /// 16-multiple chunk that divides N and keeps ONE chunk's KG data
    /// (chunk x max_k_chunk x 2, the K-split-aware bound) inside
    /// `LAYER_SLOT_BUDGET`. Full width: Wq/Wo @128 (12 chunks), Wk/Wv
    /// @128 (2), Wup @160 (56, 2 te panes), Wdown @48 (2x32 across the
    /// K-split). Scaled: every projection resident.
    pub fn proj_stream(&self, g: usize) -> Option<usize> {
        // ZEOLITE_LAYER_STREAM=<chunk> or "c0,c1,...,c5": the bisect
        // hook — force per-projection stream chunks (0 = resident; the
        // scaled-dims streaming probe)
        if let Ok(v) = std::env::var("ZEOLITE_LAYER_STREAM") {
            let parts: Vec<&str> = v.split(',').collect();
            if parts.len() == 6 {
                let c: usize = parts[g].parse().expect("ZEOLITE_LAYER_STREAM chunk");
                return if c == 0 { None } else { Some(c) };
            }
            return Some(v.parse().expect("ZEOLITE_LAYER_STREAM"));
        }
        let (rows, cols) = self.proj_dims()[g];
        if align_up(rows, 16) * cols * 2 <= LAYER_RESIDENT_LIMIT {
            return None;
        }
        // the K-split bound: the largest K chunk this GEMM's partials
        // carry (8960 -> 4480; everything else unsplit)
        let max_k = k_split_of(cols).iter().copied().max().unwrap();
        // the te-pane rule: N > 8192 splits into <=8192-wide panes and
        // the chunk must tile the pane exactly (N=8960 -> 2 x 4480)
        let n_panes = (rows + 8191) / 8192;
        let pane_w = rows / n_panes;
        let mut chunk = 16;
        let mut d = 16;
        while d <= rows && d * max_k * 2 <= LAYER_SLOT_BUDGET {
            if rows % d == 0 && pane_w % d == 0 {
                chunk = d;
            }
            d += 16;
        }
        Some(chunk)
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

/// A small deterministic LCG mixer.
fn mix3(a: u32, b: u32, c: u32) -> u32 {
    let mut state =
        a.wrapping_mul(0x27D4_EB2F) ^ b.wrapping_mul(0x9E37_79B9) ^ c.wrapping_mul(0x85EB_CA6B);
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    state ^= state >> 13;
    state
}

/// The per-layer weight salt key: 0 at salt 0 (XOR-identity — the
/// single-layer emitters are bit-unchanged), a distinct odd multiple
/// per layer index otherwise.
fn lkey(salt: u32) -> u32 {
    salt.wrapping_mul(0x9E37_79B9)
}

/// The K-split of a GEMM's reduction axis — `DpuMatMulSpec::k_chunks`'
/// rule (the 8192 NCE policy cap, two 16-aligned partials above it;
/// 8960 -> [4480, 4480], the oracle's own split).
pub fn k_split_of(k: usize) -> Vec<usize> {
    if k <= 8192 {
        return vec![k];
    }
    let n = (k + 8191) / 8192;
    let chunk = align_up((k + n - 1) / n, 16);
    let mut chunks = Vec::new();
    let mut left = k;
    while left > 0 {
        let c = chunk.min(left);
        chunks.push(c);
        left -= c;
    }
    chunks
}

/// The Wq/Wk shared signed permutation: group g's block maps head-row
/// r to x column (g x heads_per_group x hd) + qk_perm(g, r) —
/// injective (61 is coprime to every power-of-two head_dim). The salt
/// shifts the permutation by a constant per layer (still bijective in
/// r) — Wq's head block and Wk's group block read the SAME function,
/// so the diagonal-dominance contract is salt-invariant.
fn qk_perm(salt: u32, g: usize, r: usize, hd: usize) -> usize {
    (r * 61 + g * 37 + 5 + (salt as usize) * 104_729) % hd
}
fn qk_sgn(salt: u32, g: usize, r: usize) -> i32 {
    if (mix3(lkey(salt) ^ g as u32, r as u32, 0xA5A5_0000) >> 8) % 2 == 0 {
        1
    } else {
        -1
    }
}

/// The Wv per-row sign (the signed-identity class: v = +-xn1 on x's
/// first kv_width channels).
fn wv_sgn(salt: u32, r: usize) -> i32 {
    if (mix3(lkey(salt) ^ 0xDEAD_BEEF, r as u32, 1) >> 8) % 2 == 0 {
        1
    } else {
        -1
    }
}

/// Wq [hidden x hidden]: head h's block = group g's signed permutation
/// over the group's x-slice (every Q head of a group carries its KV
/// group's block — the diagonal-dominance contract).
pub fn layer_wq(spec: &QwenLayerSpec, n: usize, k: usize) -> f32 {
    let hd = spec.head_dim;
    let hpg = spec.heads_per_group();
    let head = n / hd;
    let g = spec.group_of(head);
    let r = n % hd;
    let col = g * hpg * hd + qk_perm(spec.salt, g, r, hd);
    if k == col {
        qk_sgn(spec.salt, g, r) as f32
    } else {
        0.0
    }
}

/// Wk [kv_width x hidden]: group g's block (IDENTICAL to the Wq head
/// blocks of its group — the diagonal-dominance contract).
pub fn layer_wk(spec: &QwenLayerSpec, n: usize, k: usize) -> f32 {
    let hd = spec.head_dim;
    let hpg = spec.heads_per_group();
    let g = n / hd;
    let r = n % hd;
    let col = g * hpg * hd + qk_perm(spec.salt, g, r, hd);
    if k == col {
        qk_sgn(spec.salt, g, r) as f32
    } else {
        0.0
    }
}

/// Wv [kv_width x hidden]: the signed identity on x's first kv_width
/// channels (v[m] = +-xn1[m]).
pub fn layer_wv(spec: &QwenLayerSpec, n: usize, k: usize) -> f32 {
    if k == n {
        wv_sgn(spec.salt, n) as f32
    } else {
        0.0
    }
}

/// Wo [hidden x hidden] over the head concat: returns -2*xn1 on
/// channels [0, kv_width) (the rank-kv_width GQA contract — the
/// attention output is a rank-kv_width perturbation of the residual
/// stream, stated in the weights), 0 above. Row n's single nonzero
/// sits at the FIRST Q head of group n/hd, lane n%hd — the concat
/// position that carries v[n].
pub fn layer_wo(spec: &QwenLayerSpec, n: usize, k: usize) -> f32 {
    let kv_w = spec.kv_width();
    let hd = spec.head_dim;
    let hpg = spec.heads_per_group();
    if n >= kv_w {
        return 0.0;
    }
    let g = n / hd;
    let off = n % hd;
    let col = g * hpg * hd + off;
    if k == col {
        -2.0 * wv_sgn(spec.salt, n) as f32
    } else {
        0.0
    }
}

/// Wup [intermediate x hidden]: <= 8 nonzeros in {-1,0,1} per row —
/// the sparse integer class (order-free exact f32 rows at any width;
/// the swish table pins the kernel on the full f16 domain).
pub fn layer_wup(spec: &QwenLayerSpec, n: usize, k: usize) -> f32 {
    let h = spec.hidden();
    let mut w = 0i32;
    for i in 0..8 {
        let hh = mix3(lkey(spec.salt) ^ n as u32, i as u32, 0x5A5A_0000);
        let pos = (hh % h as u32) as usize;
        if k == pos {
            w += ((hh >> 8) % 3) as i32 - 1;
        }
    }
    w as f32
}

/// Wdown [hidden x intermediate]: the one-hot dyadic class (a single
/// exact product per row — order-independent on the fractional swish
/// output, and split-invariant: each K-split partial carries 0 or 1
/// terms).
pub fn layer_wdown(spec: &QwenLayerSpec, n: usize, k: usize) -> f32 {
    let inter = spec.intermediate;
    let hh = mix3(lkey(spec.salt) ^ n as u32, 0xC0DE_0000, 7);
    let hot = (hh % inter as u32) as usize;
    if k != hot {
        return 0.0;
    }
    let mut num = ((hh >> 8) % 16) as i32 - 8;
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
/// contract at the scaled width — see the module doc §2; the
/// full-width --random gate feeds fractional f16 rows instead, exact
/// through the pinned kernel models).
pub fn layer_token(hidden: usize, seed: u32, step: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let mut state = seed ^ (step as u32).wrapping_mul(0x9E37_79B9);
    (0..hidden)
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

/// The host-fed cos row ((kvh + qh) x hd elements): [group rows |
/// Q-head rows] where Q head h carries its KV group's schedule — the
/// K rope reads group g's row at offset g*hd, the Q rope reads head
/// h's row at offset (kvh + h)*hd (heads of a group share their
/// group's schedule — the dominance contract).
pub fn layer_cos_row(spec: &QwenLayerSpec, t: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let hd = spec.head_dim;
    let head_row = |g: usize| -> Vec<u16> {
        (0..hd / 2)
            .flat_map(|i| {
                let v = to_f16(layer_cs(t, g, i, 0));
                vec![v, v]
            })
            .collect::<Vec<u16>>()
    };
    let groups: Vec<Vec<u16>> = (0..spec.kv_heads).map(head_row).collect();
    let mut row = Vec::with_capacity((spec.kv_heads + spec.q_heads) * hd);
    for g in &groups {
        row.extend_from_slice(g);
    }
    for h in 0..spec.q_heads {
        row.extend_from_slice(&groups[spec.group_of(h)]);
    }
    row
}

/// The host-fed sin row (the second schedule, salted).
pub fn layer_sin_row(spec: &QwenLayerSpec, t: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let hd = spec.head_dim;
    let head_row = |g: usize| -> Vec<u16> {
        (0..hd / 2)
            .flat_map(|i| {
                let v = to_f16(layer_cs(t, g, i, 1000));
                vec![v, v]
            })
            .collect::<Vec<u16>>()
    };
    let groups: Vec<Vec<u16>> = (0..spec.kv_heads).map(head_row).collect();
    let mut row = Vec::with_capacity((spec.kv_heads + spec.q_heads) * hd);
    for g in &groups {
        row.extend_from_slice(g);
    }
    for h in 0..spec.q_heads {
        row.extend_from_slice(&groups[spec.group_of(h)]);
    }
    row
}

/// The host-fed mask row: [q_heads][16] — head rows carry m_t(j) = 0
/// for j <= t else the sentinel, then 8 permanent sentinels.
pub fn layer_mask_row(spec: &QwenLayerSpec, t: usize) -> Vec<u16> {
    layer_mask_rows(spec, t, 1)
}

/// The host-fed mask block for an m-row chunk at base position t0
/// (§4): FLAT [q_heads][m][2*max_seq] — the scores block layout (the
/// QK^T ODU writes m z-padded rows per head, heads contiguous). Row c
/// of every head carries m(j) = 0 for j <= t0+c (the row's OWN causal
/// prefix) else the sentinel, then max_seq permanent sentinels (the
/// z-pad lanes). ONE eltwise add folds the causal + window + z-pad
/// masking; the softmax threshold does the rest — PER ROW (each
/// softmax row reads its own masked scores row).
pub fn layer_mask_rows(spec: &QwenLayerSpec, t0: usize, m: usize) -> Vec<u16> {
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    // THE M>1 SENTINEL: f16 -inf (0xFC00). The rung-4 decode used
    // -65504 (future slots held ZEROS, so masked sums stayed exactly
    // -65504); the chunk's future slots hold REAL K rows — scores up
    // to +-2048 — and any finite sentinel escapes the softmax's dead
    // band (threshold -64992 + 512). -inf pins every masked lane dead
    // unconditionally; the mask add's PPE clamp then lands them at
    // exactly -64992 (finite, deterministic).
    let sentinel = to_f16(f32::NEG_INFINITY);
    let s = spec.max_seq;
    let mut block = Vec::with_capacity(spec.q_heads * m * 2 * s);
    for _head in 0..spec.q_heads {
        for c in 0..m {
            let t = t0 + c;
            for j in 0..s {
                block.push(if j <= t { 0 } else { sentinel });
            }
            for _ in s..2 * s {
                block.push(sentinel);
            }
        }
    }
    block
}

// --- the CPU reference ---------------------------------------------------------------

/// The one-hot gap contract: for every head, the live-lane argmax is
/// slot t and the top-2 gap is >= 12 (every other exp argument
/// f16-FTZs to zero — the rung-4 pin). The host regenerates x on miss.
pub fn layer_gap_ok(scores_masked: &[u16], t: usize, q_heads: usize, s: usize) -> bool {
    layer_gap_ok_chunk(scores_masked, t, 1, q_heads, s)
}

/// The chunk form: scores_masked is [q_heads][m][2s]; row c's live
/// prefix is [0..=t0+c] and its argmax must sit AT slot t0+c.
pub fn layer_gap_ok_chunk(
    scores_masked: &[u16],
    t0: usize,
    m: usize,
    q_heads: usize,
    s: usize,
) -> bool {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    for head in 0..q_heads {
        for c in 0..m {
            let t = t0 + c;
            let base = (head * m + c) * 2 * s;
            let row = &scores_masked[base..base + 2 * s];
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
    }
    true
}

/// One full layer step's reference (the m=1 decode case — see
/// `layer_reference_chunk`).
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
    layer_reference_chunk(
        spec,
        t,
        1,
        &[x.to_vec()],
        kv_hist,
        &[cos_row.to_vec()],
        &[sin_row.to_vec()],
        mask_row,
        strict,
    )
}

/// The REAL-WEIGHT form (stage 17): identical semantics, the weight
/// source switched to the dequanted OV IR matrices (`ov_model::
/// RealLayerWeights` — Wq/Wk rope-permuted, FFN truncated; the gammas
/// real). `None` is the pseudorandom generators, bit-identical to
/// `layer_reference_step`.
pub fn layer_reference_step_w(
    spec: &QwenLayerSpec,
    t: usize,
    x: &[u16],
    kv_hist: &mut [u16],
    cos_row: &[u16],
    sin_row: &[u16],
    mask_row: &[u16],
    strict: bool,
    rw: Option<&crate::ov_model::RealLayerWeights>,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>) {
    layer_reference_chunk_w(
        spec,
        t,
        1,
        &[x.to_vec()],
        kv_hist,
        &[cos_row.to_vec()],
        &[sin_row.to_vec()],
        mask_row,
        strict,
        rw,
    )
}

/// One full layer CHUNK's reference — m rows at base position t0 (the
/// prefill path; m=1 is decode). Appends the chunk's K/V rows into
/// `kv_hist` at slots [t0..t0+m) (the values the blob's in-graph
/// append writes — the blob is fed the PREFIX window and appends
/// itself, so the semantics match by construction), then computes each
/// row's attention over its OWN causal prefix [0..t0+c] via the
/// per-row mask. Returns (new_kv, layer_out, attn_out, res1,
/// scores_masked, probs):
///
/// - new_kv: [m roped-K rows | m V rows] — the blob's kvout layout
///   (the K block then the V block, both [m][kv_width]);
/// - layer_out / attn_out / res1: [m][hidden] flat;
/// - scores_masked / probs: [q_heads][m][2*max_seq] (the scores block
///   layout — head-major, m z-padded rows per head).
///
/// `strict` gates the ONE-HOT-dependent contract asserts (per row).
#[allow(clippy::type_complexity)]
pub fn layer_reference_chunk(
    spec: &QwenLayerSpec,
    t0: usize,
    m: usize,
    x_rows: &[Vec<u16>],
    kv_hist: &mut [u16],
    cos_rows: &[Vec<u16>],
    sin_rows: &[Vec<u16>],
    mask_block: &[u16],
    strict: bool,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>) {
    layer_reference_chunk_w(
        spec, t0, m, x_rows, kv_hist, cos_rows, sin_rows, mask_block, strict, None,
    )
}

/// The REAL-WEIGHT form (stage 17) — see `layer_reference_step_w`.
#[allow(clippy::type_complexity)]
pub fn layer_reference_chunk_w(
    spec: &QwenLayerSpec,
    t0: usize,
    m: usize,
    x_rows: &[Vec<u16>],
    kv_hist: &mut [u16],
    cos_rows: &[Vec<u16>],
    sin_rows: &[Vec<u16>],
    mask_block: &[u16],
    strict: bool,
    rw: Option<&crate::ov_model::RealLayerWeights>,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>) {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let h = spec.hidden();
    let kv = spec.kv_width();
    let hd = spec.head_dim;
    let s = spec.max_seq;
    let qh = spec.q_heads;
    let kvh = spec.kv_heads;
    assert_eq!(x_rows.len(), m);
    assert_eq!(cos_rows.len(), m);
    assert_eq!(sin_rows.len(), m);
    assert_eq!(mask_block.len(), qh * m * 2 * s);
    for x in x_rows {
        assert_eq!(x.len(), h);
    }
    assert_eq!(kv_hist.len(), spec.kv_elems());

    // THE WEIGHT SOURCE (stage 17): the pseudorandom generators, or the
    // dequanted real matrices — one dispatch point, every consumer below.
    let wat = |g: usize, n: usize, k: usize| -> f32 {
        match rw {
            Some(r) => r.wat(g, n, k),
            None => [
                layer_wq,
                layer_wk,
                layer_wv,
                layer_wo,
                layer_wup,
                layer_wdown,
            ][g](spec, n, k),
        }
    };
    let gamma1_at = |i: usize| -> u16 {
        match rw {
            Some(r) => r.gamma1[i],
            None => to_f16(layer_gamma1(i)),
        }
    };
    let gamma2_at = |i: usize| -> u16 {
        match rw {
            Some(r) => r.gamma2[i],
            None => to_f16(layer_gamma2(i)),
        }
    };

    // --- per row: RMSNorm 1, the Q/K/V projections, RoPE
    let mut xn1_all = Vec::with_capacity(m * h);
    let mut q_all = Vec::with_capacity(m * h);
    let mut k_all = Vec::with_capacity(m * kv);
    let mut v_all = Vec::with_capacity(m * kv);
    for c in 0..m {
        let x = &x_rows[c];
        // RMSNorm 1 (the pinned model; the +-16 row makes acc exactly
        // 65536 and ir the exact dyadic 1/256)
        let mut acc1 = 0.0f32;
        for &xi in x.iter() {
            acc1 += f16(xi) * f16(xi);
        }
        acc1 += LAYER_EPS;
        let xn1: Vec<u16> = (0..h)
            .map(|i| rms_reference(x[i], gamma1_at(i), acc1))
            .collect();
        if strict {
            for (i, &v) in xn1.iter().enumerate() {
                let xf = f16(v);
                assert_eq!(xf.abs(), 16.0, "xn1 must be +-16 (gamma1 = 256 contract)");
                let _ = i;
            }
        }
        // THE QKV BIAS (stage22-qkv): the PPE FP pipeline adds the KG
        // word-3 bias to the f32 accumulator BEFORE the f16 convert —
        // out = f16(acc + bias) at scale word 1.0 (the stage-11
        // conv-bias model; the exec-dpu-mm order probe pins
        // bias-before-scale for s != 1). The pseudorandom path
        // (rw = None) adds 0 — the integer contract is untouched.
        let bias_at = |g: usize, n: usize| -> f32 {
            match rw {
                Some(r) if g < 3 => r.biases[g][n],
                _ => 0.0,
            }
        };
        let gemv = |g: usize, w: &dyn Fn(usize, usize) -> f32, n: usize| -> Vec<u16> {
            (0..n)
                .map(|nn| {
                    let mut acc = 0.0f32;
                    for k in 0..h {
                        acc += w(nn, k) * f16(xn1[k]);
                    }
                    to_f16(acc + bias_at(g, nn))
                })
                .collect()
        };
        let q = gemv(0, &|n, k| wat(0, n, k), h);
        let k = gemv(1, &|n, k| wat(1, n, k), kv);
        let v = gemv(2, &|n, k| wat(2, n, k), kv);

        // RoPE (the pinned f16-arithmetic model; per-row schedules at
        // position t0+c — the Q row over the [R0|R0|R1|R1] slice, the
        // K row over [R0|R1])
        let cos_row = &cos_rows[c];
        let sin_row = &sin_rows[c];
        let cos_q = &cos_row[kv..kv + h];
        let sin_q = &sin_row[kv..kv + h];
        let cos_k = &cos_row[..kv];
        let sin_k = &sin_row[..kv];
        let q_rot = rope_reference(&q, cos_q, sin_q, 1);
        let k_rot = rope_reference(&k, cos_k, sin_k, 1);
        xn1_all.extend_from_slice(&xn1);
        q_all.extend_from_slice(&q_rot);
        k_all.extend_from_slice(&k_rot);
        v_all.extend_from_slice(&v);
    }

    // --- the KV append (the values the blob's in-graph append writes;
    // all m rows land in the window BEFORE any attention — the causal
    // structure is carried by the per-row mask, exactly the blob's
    // b_app -> refresh -> QK^T/PV sequencing)
    for c in 0..m {
        let t = t0 + c;
        for g in 0..kvh {
            for d in 0..hd {
                kv_hist[g * s * hd + t * hd + d] = k_all[c * kv + g * hd + d];
                kv_hist[kvh * s * hd + g * s * hd + d * s + t] = v_all[c * kv + g * hd + d];
            }
        }
    }
    let kv_k = |g: usize, slot: usize, d: usize| kv_hist[g * s * hd + slot * hd + d];
    let kv_v = |g: usize, d: usize, slot: usize| kv_hist[kvh * s * hd + g * s * hd + d * s + slot];

    // --- the attention per (Q head, row)
    let scale = spec.qk_scale();
    let mut scores_masked = vec![0u16; qh * m * 2 * s];
    let mut probs_all = vec![0u16; qh * m * 2 * s];
    let mut attn = vec![0u16; m * h];
    for head in 0..qh {
        let g = spec.group_of(head);
        for c in 0..m {
            let t = t0 + c;
            let srow = (head * m + c) * 2 * s;
            for j in 0..s {
                let mut acc = 0.0f32;
                for d in 0..hd {
                    acc += f16(q_all[c * h + head * hd + d]) * f16(kv_k(g, j, d));
                }
                let score = f16(to_f16(acc * scale));
                let msk = f16(mask_block[srow + j]);
                scores_masked[srow + j] = to_f16(score + msk);
            }
            for j in s..2 * s {
                let msk = f16(mask_block[srow + j]);
                scores_masked[srow + j] = to_f16(0.0 + msk);
            }
            // the live-lane integer contract (strict-only: the expf
            // table closes the fractional band)
            if strict {
                for j in 0..=t {
                    let sc = f16(scores_masked[srow + j]);
                    assert_eq!(sc, sc.floor(), "score must be integer");
                }
            }
            let probs = softmax_mask_reference(&scores_masked[srow..srow + 2 * s], 0);
            probs_all[srow..srow + 2 * s].copy_from_slice(&probs);
            // PV: the 8-term f32 dot, one f16 round
            for d in 0..hd {
                let mut acc = 0.0f32;
                for j in 0..s {
                    acc += f16(probs[j]) * f16(kv_v(g, d, j));
                }
                attn[c * h + head * hd + d] = to_f16(acc);
            }
        }
    }

    // --- the O projection (exact integer GEMV per row over the head
    // concat) + residual 1
    let attn_out: Vec<u16> = (0..m * h)
        .map(|idx| {
            let c = idx / h;
            let n = idx % h;
            let mut acc = 0.0f32;
            for col in 0..h {
                acc += wat(3, n, col) * f16(attn[c * h + col]);
            }
            to_f16(acc)
        })
        .collect();
    let res1: Vec<u16> = (0..m * h)
        .map(|idx| {
            let c = idx / h;
            let i = idx % h;
            to_f16(f16(x_rows[c][i]) + f16(attn_out[idx]))
        })
        .collect();
    if strict {
        // (holds when each row's softmax is one-hot: attn = the row's v
        // and attn_out = -2 xn1 = -2x on half 0)
        for &r in res1.iter() {
            assert_eq!(
                f16(r) * f16(r),
                256.0,
                "res1 must be +-16 dense (the acc2 contract)"
            );
        }
    }

    // --- RMSNorm 2 + the Swish-gated FFN, per row
    let mut xn2_all = Vec::with_capacity(m * h);
    for c in 0..m {
        let mut acc2 = 0.0f32;
        for &r in &res1[c * h..(c + 1) * h] {
            acc2 += f16(r) * f16(r);
        }
        acc2 += LAYER_EPS;
        let xn2: Vec<u16> = (0..h)
            .map(|i| rms_reference(res1[c * h + i], gamma2_at(i), acc2))
            .collect();
        xn2_all.extend_from_slice(&xn2);
    }
    let up: Vec<u16> = (0..m * spec.intermediate)
        .map(|idx| {
            let c = idx / spec.intermediate;
            let n = idx % spec.intermediate;
            let mut acc = 0.0f32;
            for k in 0..h {
                acc += wat(4, n, k) * f16(xn2_all[c * h + k]);
            }
            // (the band/integer asserts are STRICT-ONLY: a TRIAL run
            // may miss the one-hot gap contract and overflow res1 to
            // f16-inf — that is precisely why trials are rejected and
            // regenerated)
            if strict {
                assert!(
                    acc.abs() <= 31.0,
                    "up_out[{n}] = {acc} — outside the swish pinned integer band"
                );
                assert_eq!(acc.fract(), 0.0, "up_out[{n}] = {acc} — not integer");
            }
            to_f16(acc)
        })
        .collect();
    let act: Vec<u16> = up.iter().map(|&u| swish_reference(u, 1.0)).collect();
    // The down projection under the ACTUAL dataflow: K > 8192 (the
    // full-width 8960) K-splits into two partials, each PPE-rounded to
    // f16, summed as widened f16 in f32 with ONE final round (the
    // oracle's eltwise combine — `matmul_reference`'s model). The
    // one-hot weight class makes the partials exact, so this equals
    // the single-round value; modeled anyway.
    let down_chunks = k_split_of(spec.intermediate);
    let down: Vec<u16> = (0..m * h)
        .map(|idx| {
            let c = idx / h;
            let n = idx % h;
            let mut partials = Vec::with_capacity(down_chunks.len());
            let mut off = 0usize;
            for &ch in &down_chunks {
                let mut acc = 0.0f32;
                for k in 0..ch {
                    acc += wat(5, n, off + k) * f16(act[c * spec.intermediate + off + k]);
                }
                partials.push(to_f16(acc));
                off += ch;
            }
            let mut acc = 0.0f32;
            for p in &partials {
                acc += f16(*p);
            }
            to_f16(acc)
        })
        .collect();

    // --- residual 2
    let res2: Vec<u16> = (0..m * h)
        .map(|idx| {
            let _c = idx / h;
            let _i = idx % h;
            to_f16(f16(res1[idx]) + f16(down[idx]))
        })
        .collect();

    // new_kv = [m K rows | m V rows] (the blob's kvout block layout)
    let mut new_kv = k_all;
    new_kv.extend_from_slice(&v_all);
    let _ = xn1_all;
    (new_kv, res2, attn_out, res1, scores_masked, probs_all)
}

// --- the blob ------------------------------------------------------------------------

/// Emits the full layer as one blob (see the module doc for the
/// topology and the numerics contract). `m` is the chunk width: 1 is
/// the decode blob, m > 1 the chunk-prefill blob (§4) — the same
/// layer, M-GEMM projections, per-row act-kernel invocations and the
/// per-row causal mask. Both carry the in-blob KV append (§3) unless
/// ZEOLITE_INBLOB_KV=0 (the rung-4/5 host-append bisect).
pub fn build_layer_blob(spec: &QwenLayerSpec, m: usize) -> Vec<u8> {
    build_layer_blob_w(spec, m, None)
}

/// The REAL-WEIGHT form (stage 17): identical emission, the constant
/// section's projection weights and gammas switched to the dequanted
/// OV IR matrices (`ov_model::RealLayerWeights`). `None` is
/// bit-identical to `build_layer_blob` (the delegation), so the
/// pseudorandom blob path and the `zeolite blob` sha256 baseline cannot
/// move.
pub fn build_layer_blob_w(
    spec: &QwenLayerSpec,
    m: usize,
    rw: Option<&crate::ov_model::RealLayerWeights>,
) -> Vec<u8> {
    if let Some(r) = rw {
        // the real matrices must sit at the spec's projection dims (the
        // FFN truncation contract of ov_model::layer_weights)
        for (g, &dim) in r.dims.iter().enumerate() {
            assert_eq!(
                dim,
                spec.proj_dims()[g],
                "real projection {g} dims {dim:?} != spec {:?}",
                spec.proj_dims()[g]
            );
        }
    }
    let h = spec.hidden();
    let kv = spec.kv_width();
    let hd = spec.head_dim;
    let s = spec.max_seq;
    let qh = spec.q_heads;
    let kvh = spec.kv_heads;
    let inter = spec.intermediate;
    // "1"/"kv" (default): both appends in-blob; "k"/"v": ONE kind
    // (the hardware bisect); "0": the rung-4/5 host-append flow.
    let kv_mode = std::env::var("ZEOLITE_INBLOB_KV").unwrap_or_default();
    let in_blob_kv = kv_mode != "0";
    let append_k = matches!(kv_mode.as_str(), "" | "1" | "kv" | "k");
    let append_v = matches!(kv_mode.as_str(), "" | "1" | "kv" | "v");
    let repack = m > 1;
    assert_eq!(h % 16, 0, "hidden must be a multiple of 16");
    assert_eq!(kv % 16, 0, "kv_width must be a multiple of 16");
    assert_eq!(inter % 16, 0, "intermediate must be a multiple of 16");
    assert_eq!(s, 8, "the increment pins the window at 8 (the census gate)");
    assert_eq!(qh % kvh, 0, "GQA: q_heads must be a multiple of kv_heads");
    assert!(
        m >= 1 && m <= s,
        "chunk width m={m} must fit the window {s}"
    );

    // --- RUNG 1b — the streaming graft ----------------------------------------
    // Per-projection weight streaming (the full-width layer): a projection
    // whose resident KG bytes exceed LAYER_RESIDENT_LIMIT streams its N
    // axis through the SHARED double-buffered KG slot pair, one
    // invariant+variant per chunk chained via next_sram_job (the
    // oracle's 14-variant schedule, docs/dpu-field-derivation.md "The
    // streamed z MatMul"). The K axis splits at the 8192 NCE policy cap
    // (Wdown's 8960 -> 2x4480 partials + ONE eltwise add).
    let proj_dims = spec.proj_dims();
    let proj_stream: Vec<Option<usize>> = (0..6).map(|g| spec.proj_stream(g)).collect();
    let any_stream = proj_stream.iter().any(|c| c.is_some());
    if any_stream {
        assert!(
            m == 1,
            "streamed layers are the M=1 decode form (the oracle's schedule has no M>1 example)"
        );
    }
    let proj_kc: Vec<Vec<usize>> = proj_dims
        .iter()
        .map(|&(_, cols)| k_split_of(cols))
        .collect();
    for g in 0..6 {
        if let Some(ch) = proj_stream[g] {
            let (rows, cols) = proj_dims[g];
            assert!(
                cols % 16 == 0,
                "projection {g}: K must be a multiple of 16 (the z-line granularity)"
            );
            assert!(
                proj_kc[g].len() <= 2,
                "projection {g}: >2 K-chunks (the 8192 cap never produces this)"
            );
            let n_panes = (rows + 8191) / 8192;
            let pane_w = rows / n_panes;
            assert!(
                rows % n_panes == 0 && pane_w % ch == 0 && pane_w <= 8192,
                "projection {g}: streamed N={rows} does not split into <=8192-wide te panes \
                 at chunk {ch} (the te z fields are 13-bit)"
            );
        }
    }
    // the flat chunk count per streamed projection (partials x n-chunks)
    let proj_nchunks: Vec<usize> = (0..6)
        .map(|g| match proj_stream[g] {
            Some(ch) => proj_kc[g].len() * (proj_dims[g].0 / ch),
            None => 1,
        })
        .collect();
    // per projection: a streamed layer is one variant per FLAT chunk
    // (+ the K-split eltwise); a resident layer is ONE task
    let n_proj_variants: usize = (0..6)
        .map(|g| match proj_stream[g] {
            Some(_) => proj_nchunks[g] + usize::from(proj_kc[g].len() > 1),
            None => 1,
        })
        .sum();
    // qh QK^T + the mask eltwise + qh PV + res1 + res2
    let n_attn_tasks = 2 * qh + 3;
    let n_dpu_workloads = n_proj_variants + n_attn_tasks;
    let total_variants = n_dpu_workloads;
    let total_invariants = total_variants;

    // --- the CMX plan (bump after the golden map, 64-B aligned) -----------------
    // THE PROFILING-OVERFLOW FLOOR (hardware-probed 2026-11-28, the
    // rung-1b finding): the DPU profiling buffer is 1024 B at CMX
    // 0x40218000 with 32 B written PER WORKLOAD, and the writes CONTINUE
    // PAST the buffer's 32 entries — the bump cursor must start above
    // 0x18000 + align64(32 * workloads) whenever the workload count
    // exceeds the buffer's 32 entries (the fixed 0x18600 head covers
    // every resident chain).
    let cursor0 = (0x18000u64 + align_up(32 * n_dpu_workloads, 64) as u64).max(0x18600);
    let cursor = std::cell::Cell::new(cursor0);
    let next = |size: usize| -> u64 {
        let a = VPU_WORKSPACE_BASE + cursor.get();
        cursor.set(cursor.get() + align_up(size.max(64), 64) as u64);
        a
    };
    let act0 = next(m * h * 2); // the token block [m][hidden]
    let xn1 = next(m * h * 2);
    let kv_region = next(spec.kv_elems() * 2); // K [g][s][hd] | V^T [g][hd][s]
    let cs_bytes = m * (kvh + qh) * hd * 2; // per row: [K groups | Q heads]
    let cos_region = next(cs_bytes);
    let sin_region = next(cs_bytes);
    let mask_region = next(qh * m * 2 * s * 2); // [qh][m][2s]
    let zero_region = next(256); // the QK^T tail-KG zero data
    let q_odu = next(m * h * 2);
    // new_kv's output source: [m k_rot rows | m v rows] contiguous
    let kvout_base = next(2 * m * kv * 2);
    let k_rot_region = kvout_base;
    let v_odu = kvout_base + (m * kv * 2) as u64;
    // the per-head ROPED q blocks [head][m][hd] — the QK^T M-GEMM
    // activation contract (packed [m][hd] per head)
    let q_rot_packed = next(qh * m * hd * 2);
    let scores_base = next(qh * m * 2 * s * 2); // [head][m][16 z] contiguous
    let scores_masked = next(qh * m * 2 * s * 2);
    let probs_base = next(qh * m * 2 * s * 2);
    // the per-head PV outputs [head][m][hd]
    let pv_head = next(qh * m * hd * 2);
    // the O-proj activation: the head CONCAT [m][hidden]
    let pv_cat = next(m * h * 2);
    let o_odu = next(m * h * 2);
    let res1_region = next(m * h * 2);
    let xn2 = next(m * h * 2);
    let up_odu = next(m * align_up(inter, 16) * 2);
    let swish_out = next(m * align_up(inter, 16) * 2);
    let down_odu = next(m * align_up(h, 16) * 2);
    let res2_region = next(m * h * 2);
    let gamma1_cmx = next(h * 2);
    let gamma2_cmx = next(h * 2);
    // the projections' output regions (0=Wq..5=Wdown)
    let proj_out_region = [q_odu, k_rot_region, v_odu, o_odu, up_odu, down_odu];
    // the projections' activation regions
    let proj_act = [
        xn1,
        xn1,
        xn1,
        if repack { pv_cat } else { pv_head },
        xn2,
        swish_out,
    ];
    // the SHARED double-buffered KG slot pair (the oracle's own
    // +0x20000/+0x98000 layout, one pair reused by every chunk of every
    // streamed projection — the barrier chain serializes the layers'
    // slot use: projection j's chunk-0 data fill waits the previous
    // streamed projection's output barrier, the slots are free then).
    let max_data_slot = (0..6)
        .filter_map(|g| proj_stream[g].map(|ch| proj_kc[g].iter().copied().max().unwrap() * ch * 2))
        .max()
        .unwrap_or(0);
    let max_table_slot = (0..6)
        .filter_map(|g| proj_stream[g].map(|ch| align_up(ch, 16) * 16))
        .max()
        .unwrap_or(0);
    let mut data_slots = [0u64; 2];
    let mut table_slots = [0u64; 2];
    if any_stream {
        data_slots = [next(max_data_slot), next(max_data_slot)];
        table_slots = [next(max_table_slot), next(max_table_slot)];
    }
    // per-projection plans
    struct ProjPlan {
        /// Resident: (kg_data, kg_table) CMX placement.
        resident: Option<(u64, u64)>,
        /// Streamed: per-FLAT-chunk plans (partial-major, n-chunk-minor).
        chunks: Vec<DpuCmxPlan>,
        /// The chunk's te z slice within its pane.
        z0: Vec<u32>,
        pane_w: usize,
        /// K-split partials' ODU output regions (the eltwise operands).
        out_p: Vec<u64>,
        has_eltwise: bool,
    }
    let mut proj_plans: Vec<ProjPlan> = Vec::with_capacity(6);
    for g in 0..6 {
        let (rows, cols) = proj_dims[g];
        let act = proj_act[g];
        match proj_stream[g] {
            None => {
                assert!(
                    proj_kc[g].len() == 1,
                    "projection {g}: the resident form is the unsplit emission"
                );
                let kg_count = align_up(rows, 16);
                let kg_data = next(kg_count * cols * 2);
                let kg_table = next(kg_count * 16);
                proj_plans.push(ProjPlan {
                    resident: Some((kg_data, kg_table)),
                    chunks: vec![],
                    z0: vec![],
                    pane_w: 0,
                    out_p: vec![],
                    has_eltwise: false,
                });
            }
            Some(chunk_n) => {
                let kcs = &proj_kc[g];
                let n_panes = (rows + 8191) / 8192;
                let pane_w = rows / n_panes;
                let out_p: Vec<u64> = if kcs.len() > 1 {
                    (0..kcs.len())
                        .map(|_| next(m * align_up(rows, 16) * 2))
                        .collect()
                } else {
                    vec![proj_out_region[g]]
                };
                let mut chunks = Vec::with_capacity(proj_nchunks[g]);
                let mut z0s = Vec::with_capacity(proj_nchunks[g]);
                let mut k_off = 0usize;
                for (p, &kch) in kcs.iter().enumerate() {
                    for c in 0..(rows / chunk_n) {
                        let f = chunks.len();
                        let o = c * chunk_n; // global output offset
                        let pane = o / pane_w;
                        chunks.push(DpuCmxPlan {
                            invariant_addr: 0x4020_6540, // patched below (bump base when streamed)
                            invariant_count: 0,
                            variant_addr: 0x4020_ca40,
                            variant_count: 0,
                            // partial p reads the act at its K offset
                            // (the resident K-split rule)
                            act_addr: act + (k_off * 2) as u64,
                            act_region_bytes: m * kch * 2,
                            // the chunk's ODU target: the partial's out
                            // region + the pane base
                            odu_out_addr: out_p[p] as u64 + (pane * pane_w * 2) as u64,
                            // the double-buffered KG slots
                            wt_base: data_slots[f % 2] - 0x240,
                            kg_data_off: 0x240,
                            kg_table_addr: table_slots[f % 2],
                            wt_sparse: false,
                        });
                        z0s.push((o % pane_w) as u32);
                    }
                    k_off += kch;
                }
                proj_plans.push(ProjPlan {
                    resident: None,
                    chunks,
                    z0: z0s,
                    pane_w,
                    out_p,
                    has_eltwise: kcs.len() > 1,
                });
            }
        }
    }
    let mut qk_tab_cmx: Vec<u64> = Vec::with_capacity(qh);
    let mut pv_tab_cmx: Vec<u64> = Vec::with_capacity(qh);
    for _ in 0..qh {
        qk_tab_cmx.push(next(16 * 16));
        pv_tab_cmx.push(next(hd * 16));
    }
    let n_shv_invos = m * (1 + qh + kvh + qh + 1 + 1); // per row: rms1, rope_q x qh, rope_k x kvh, softmax x qh, rms2, swish
    let range_cmx = next(n_shv_invos * 40);
    let invo_cmx = next(n_shv_invos * 96);
    // the task lists: the golden-map region while every projection is
    // resident (the rung-5 emission); the BUMP region for streamed
    // layers — 190-variant chains overflow the ~26-KB golden region
    // (the rung-1b rule; any CMX address is legal: the work item
    // fetches variants via wi_desc_ptr and invariants via invar_ptr).
    let slot_off = |v: usize| -> u64 { align_up(224 * v, 64) as u64 };
    let (variant_base, invariant_base) = if any_stream {
        let ib = next(352 * total_invariants);
        let vb = next(slot_off(total_variants - 1) as usize + 224);
        (vb, ib)
    } else {
        (0x4020_ca40u64, 0x4020_6540u64)
    };
    if !any_stream {
        assert!(
            variant_base - invariant_base >= 352 * total_invariants as u64,
            "invariant list ({total_invariants}) overflows the golden-map region"
        );
        assert!(
            (VPU_WORKSPACE_BASE + 0x18600) - variant_base >= slot_off(total_variants - 1) + 224,
            "variant list ({total_variants}) overflows the golden-map region"
        );
    }
    // patch the streamed plans' task-list bases (the resident plans
    // carry the golden values verbatim)
    for pp in proj_plans.iter_mut() {
        for c in pp.chunks.iter_mut() {
            if any_stream {
                c.invariant_addr = invariant_base;
                c.variant_addr = variant_base;
            }
        }
    }
    if std::env::var("ZEOLITE_LAYER_CMX_DEBUG").is_ok() {
        eprintln!(
            "cmx: cursor0={:#x} slots={:#x}/{:#x} acts+tabs end={:#x} lists inv={:#x} var={:#x} total={:#x}",
            cursor0,
            max_data_slot,
            max_table_slot,
            VPU_WORKSPACE_BASE + 0, // placeholder
            352 * total_invariants,
            slot_off(total_variants - 1) as usize + 224,
            cursor.get()
        );
    }
    assert!(
        cursor.get() <= 0x168000 - 64,
        "CMX budget exceeded: the layer blob needs {:#x} bytes of the 1440-KiB workspace",
        cursor.get()
    );

    // --- the constant section --------------------------------------------------------
    // [tick scratch 64][per-projection KG data+tab (resident once, or per
    // chunk)][qk tabs][pv tabs][gamma1][gamma2][zeros]
    let mut constant: Vec<u8> = vec![0u8; 64];
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let weight_fns: [&dyn Fn(&QwenLayerSpec, usize, usize) -> f32; 6] = [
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
    // THE QKV BIAS (stage22-qkv): KG word 3 = the f32 bias of the row
    // sitting at PHYSICAL output channel n — the real q/k/v biases
    // (q/k rope-permuted exactly like the weight rows,
    // ov_model::layer_weights). The scale word is 1.0 on this f16 path,
    // so word 3 = the bias VERBATIM (getBiasFunc's isFloat path stores
    // the bias undivided when the weights are not quantized,
    // nce_sparsity.cpp:76-105) and the PPE FP pipeline computes
    // f16(acc + bias) — the stage-11 conv-bias model, hardware-proven
    // bit-exact. The pseudorandom path (rw = None) keeps word 3 = 0, so
    // `zeolite blob`'s sha256 baseline cannot move.
    let bias_word = |g: usize, n: usize| -> f32 {
        match rw {
            Some(r) if g < 3 && n < r.dims[g].0 => r.biases[g][n],
            _ => 0.0,
        }
    };
    let mut proj_places: Vec<Vec<Placement>> = Vec::with_capacity(6);
    for (g, &(rows, cols)) in proj_dims.iter().enumerate() {
        let mut places = Vec::new();
        match proj_stream[g] {
            Some(chunk_n) => {
                // RUNG 1b — the streamed constant layout: one KG data +
                // table pair PER FLAT CHUNK, the chunk's rows = output
                // channels [c*chunk_n, (c+1)*chunk_n) of partial p's
                // K-range (the re-fill DMA fetches exactly this pair
                // into the double-buffered slot).
                let mut k_off = 0usize;
                for &kch in &proj_kc[g] {
                    let kg_stride = kch * 2; // 1x1 kernel: IC_stored = kch
                    for c in 0..(rows / chunk_n) {
                        let kg_count = chunk_n;
                        let data_off = align_up(constant.len(), 64);
                        constant.resize(data_off + kg_count * kg_stride, 0);
                        for e in 0..kg_count {
                            let n = c * chunk_n + e;
                            for k in 0..kch {
                                let off = data_off + kg_stride * e + 2 * k;
                                let bits = match rw {
                                    Some(r) => r.w[g][n * r.dims[g].1 + k_off + k],
                                    None => to_f16(weight_fns[g](spec, n, k_off + k)),
                                };
                                constant[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                            }
                        }
                        let table_off = align_up(constant.len(), 64);
                        constant.resize(table_off + kg_count * 16, 0);
                        for e in 0..kg_count {
                            let off = table_off + 16 * e;
                            let data_off_entry = 0x240 + kg_stride * e;
                            constant[off..off + 4]
                                .copy_from_slice(&(data_off_entry as u32).to_le_bytes());
                            constant[off + 4..off + 8]
                                .copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
                            constant[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
                            constant[off + 12..off + 16]
                                .copy_from_slice(&bias_word(g, c * chunk_n + e).to_le_bytes());
                        }
                        places.push(Placement {
                            data_off,
                            table_off,
                        });
                    }
                    k_off += kch;
                }
            }
            None => {
                let kg_count = align_up(rows, 16);
                let kg_stride = cols * 2;
                let data_off = align_up(constant.len(), 64);
                constant.resize(data_off + kg_count * kg_stride, 0);
                for n in 0..rows {
                    for k in 0..cols {
                        let off = data_off + kg_stride * n + 2 * k;
                        let bits = match rw {
                            Some(r) => r.w[g][n * r.dims[g].1 + k],
                            None => to_f16(weight_fns[g](spec, n, k)),
                        };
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
                    constant[off + 12..off + 16].copy_from_slice(&bias_word(g, e).to_le_bytes());
                }
                places.push(Placement {
                    data_off,
                    table_off,
                });
            }
        }
        proj_places.push(places);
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
        let bits = match rw {
            Some(r) => r.gamma1[i],
            None => to_f16(layer_gamma1(i)),
        };
        constant[gamma1_off + 2 * i..gamma1_off + 2 * i + 2].copy_from_slice(&bits.to_le_bytes());
    }
    let gamma2_off = align_up(constant.len(), 64);
    constant.resize(gamma2_off + h * 2, 0);
    for i in 0..h {
        let bits = match rw {
            Some(r) => r.gamma2[i],
            None => to_f16(layer_gamma2(i)),
        };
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

    // --- barriers ---------------------------------------------------------------------
    // Ids are assigned in FIRING order (the dataflow's own
    // producer-first walk). b_final(2)/b_eout(3) are the DEDICATED early
    // ids (the rung-1b rule: the completion check targets b_final and
    // the last output DMA's wait targets b_eout — both must land on
    // their OWN config at bootstrap registration; a shared real
    // deadlocks the job). The reuse pool is reals 4..95.
    //
    // THE 96-ID BUDGET + MULTI-ROUND REUSE (the full-width layer's third
    // round): the virtual count (204 at full width) far exceeds the 96
    // physical ids, so virtual v >= 96 reuses real 4 + ((v-96) mod 92)
    // — chained via next_same_id stepping 92 IN FIRING ORDER. Because
    // the ids are firing-ordered, a virtual and its +92 namesake are
    // ~92 chain steps apart: every round-1 namesake of a Wdown chunk
    // barrier is an attention/projection barrier that completed before
    // the FFN even started, and the within-Wdown pairs are the
    // rung-1b-proven 92-chunk-apart pattern.
    let mut bids: Vec<&'static str> = Vec::new();
    let bid = |name: &'static str, bids: &mut Vec<&'static str>| -> u64 {
        bids.push(name);
        (bids.len() - 1) as u64
    };
    let b_tick = bid("tick", &mut bids);
    let b_in = bid("in", &mut bids);
    let b_final = bid("final", &mut bids);
    let b_eout = bid("eout", &mut bids);
    // ZEOLITE_LAYER_PAD=N — the id-shift bisect hook (stage 18): N
    // padding barriers right after the dedicated ids, posted by the
    // tick DMA and consumed by the token DMA (prod=1/cons=1 each — the
    // dead-barrier rule). Shifts every later virtual id by N without
    // touching any chunk/fill structure — separates "real-id
    // assignment" from "structure" on the FFN boundary.
    let n_pad = std::env::var("ZEOLITE_LAYER_PAD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let b_pad: Vec<u64> = (0..n_pad).map(|_| bid("pad", &mut bids)).collect();
    let b_rms1 = bid("rms1", &mut bids);
    // the projections' barrier sets: a streamed projection carries b_w
    // (its chunk-0 weight fills) + one b_c per non-final chunk (variant
    // f's post FUSED with chunk f+1's fills — the oracle's real-id
    // fusion); its LAST chunk posts the projection's output barrier
    // directly. A K-split streamed projection (Wdown) gives EVERY chunk
    // a b_c and its eltwise posts the output barrier.
    let mut proj_b_w = vec![0u64; 6];
    let mut proj_b_c: Vec<Vec<u64>> = vec![Vec::new(); 6];
    let mut proj_b_out = vec![0u64; 6];
    let proj_out_names = ["q", "k", "v", "o", "up", "down"];
    // the QKV projections (firing order Wq -> Wk -> Wv: the shared slot
    // pair serializes the streamed chains)
    for g in 0..3 {
        if proj_stream[g].is_some() {
            proj_b_w[g] = bid("w", &mut bids);
            for _f in 0..proj_nchunks[g] - 1 {
                proj_b_c[g].push(bid("c", &mut bids));
            }
        }
        proj_b_out[g] = bid(proj_out_names[g], &mut bids);
    }
    let b_rq = bid("rq", &mut bids);
    let b_rk = bid("rk", &mut bids);
    let b_app = if in_blob_kv {
        Some(bid("app", &mut bids))
    } else {
        None
    };
    let b_win = if in_blob_kv {
        Some(bid("win", &mut bids))
    } else {
        None
    };
    let b_s: Vec<u64> = (0..qh).map(|_| bid("s", &mut bids)).collect();
    let b_sm = bid("sm", &mut bids);
    let b_p: Vec<u64> = (0..qh).map(|_| bid("p", &mut bids)).collect();
    let b_pv: Vec<u64> = (0..qh).map(|_| bid("pv", &mut bids)).collect();
    let mut b_pvh: Option<Vec<u64>> = None;
    if repack {
        b_pvh = Some((0..qh).map(|_| bid("pvh", &mut bids)).collect());
    }
    // the O projection (g=3)
    if proj_stream[3].is_some() {
        proj_b_w[3] = bid("w", &mut bids);
        for _ in 0..proj_nchunks[3] - 1 {
            proj_b_c[3].push(bid("c", &mut bids));
        }
    }
    proj_b_out[3] = bid(proj_out_names[3], &mut bids);
    let b_res1 = bid("res1", &mut bids);
    let b_rms2 = bid("rms2", &mut bids);
    // the up projection (g=4)
    if proj_stream[4].is_some() {
        proj_b_w[4] = bid("w", &mut bids);
        for _ in 0..proj_nchunks[4] - 1 {
            proj_b_c[4].push(bid("c", &mut bids));
        }
    }
    proj_b_out[4] = bid(proj_out_names[4], &mut bids);
    let b_sw = bid("sw", &mut bids);
    // ZEOLITE_LAYER_PAD2=N — pads INSIDE the FFN region (between sw and
    // the down-w barrier): grows the FFN barrier span by N without
    // adding a single chunk — discriminates "FFN chunk sum" from "FFN
    // barrier span / real coverage" (the stage-18 bisect).
    let n_pad2 = std::env::var("ZEOLITE_LAYER_PAD2")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let b_pad2: Vec<u64> = (0..n_pad2).map(|_| bid("pd2", &mut bids)).collect();
    // the down projection (g=5): a K-SPLIT streamed layer gives every
    // chunk a b_c (the eltwise waits the last and posts the output
    // barrier); an unsplit one uses the n-1 scheme like every other
    // projection (the last chunk posts the output barrier directly)
    if proj_stream[5].is_some() {
        proj_b_w[5] = bid("w", &mut bids);
        let n_cb = if proj_kc[5].len() > 1 {
            proj_nchunks[5]
        } else {
            proj_nchunks[5] - 1
        };
        for _ in 0..n_cb {
            proj_b_c[5].push(bid("c", &mut bids));
        }
    }
    proj_b_out[5] = bid(proj_out_names[5], &mut bids);
    let n_barriers = bids.len();
    // THE PHYSICAL ASSIGNMENT — RING DISCIPLINE (stage 21, the §8.4.1
    // crack): the translated BarrierSimulator geometry
    // (barrier_simulator.cpp:421-560) reproduced on our firing-ordered
    // id list. The pool is 64 reals (4..67; 0..3 stay the dedicated
    // tick/in/final/eout configs); virtuals past the 64-entry bootstrap
    // recycle the ring with stride EXACTLY 64 in firing order — every
    // next_same successor sits 64 VIDs ahead, INSIDE the firmware's
    // ~91-entry config-programming reach (the §8.3.1 span law), and
    // chains run as deep as the region needs (4 configs/real at the
    // full-width 204). The old map (96 reals / stride 92 / 2-deep /
    // bootstrap 96) placed every round-2 config exactly PAST the reach
    // — span 91 passed, 92 failed — while the real compiler's
    // 404-barrier blob (64 reals, 64-stride, 7-deep) runs clean on
    // this hardware. ZEOLITE_LAYER_RING=0 bisects back to the old map
    // (where the stage-18 probes below live).
    const N_PHYSICAL_BARRIERS: usize = 96;
    const N_RING_REALS: usize = 64;
    // ZEOLITE_LAYER_RING=pure: the PURE mod-64 ring (bootstrap 68) — the
    // faithful BarrierSimulator geometry, but its round-2 configs in the
    // Wo region install AFTER the DMA engine polls those fills (the
    // early-release hazard, hardware-found 2026-11-29: a parked fill
    // waiting real r is released by the FIRING of whatever config is
    // installed on r at poll time — the pure ring deterministically
    // corrupts the Wo chunks 2+; kept as the recorded probe).
    let ring_mode = std::env::var("ZEOLITE_LAYER_RING").unwrap_or_else(|_| "1".into());
    let ring = ring_mode != "0";
    let mut phys: Vec<usize> = (0..n_barriers).collect();
    let mut next_same: Vec<u32> = vec![u32::MAX; n_barriers];
    if ring {
        // THE HYBRID RING: round-1 stays the identity bootstrap of the
        // first 96 VIDs (every early-polled fill — the QKV/Wo region —
        // waits its OWN config, the proven geometry); round-2+ recycles
        // the 64-real ring 4..67 with stride 64 — the §8.4.1 crack:
        // every next_same successor past the first wrap sits 64 VIDs
        // ahead, inside the firmware's ~91-entry config-programming
        // reach, where the old 92-stride map placed them exactly past
        // it (span 91 passed, 92 failed).
        for v in N_PHYSICAL_BARRIERS..n_barriers {
            phys[v] = 4 + ((v - N_PHYSICAL_BARRIERS) % N_RING_REALS);
        }
        for v in 4..n_barriers {
            next_same[v] = (v + 1..n_barriers)
                .find(|&v2| phys[v2] == phys[v])
                .map(|v2| v2 as u32)
                .unwrap_or(u32::MAX);
        }
        if ring_mode == "pure" {
            for v in 4..n_barriers {
                phys[v] = 4 + ((v - 4) % N_RING_REALS);
            }
            for v in 4..n_barriers {
                next_same[v] = if v + N_RING_REALS < n_barriers {
                    (v + N_RING_REALS) as u32
                } else {
                    u32::MAX
                };
            }
        }
    } else {
        // the stage-18 stock map (96 reals / stride 92 / 2-deep) and
        // its bisect probes — the §8.3.1 forensics, kept verbatim
        for v in 0..n_barriers {
            phys[v] = if v < N_PHYSICAL_BARRIERS {
                v
            } else {
                4 + ((v - N_PHYSICAL_BARRIERS) % 92)
            };
        }
        for v in 4..n_barriers {
            if v + 92 < n_barriers {
                next_same[v] = (v + 92) as u32;
            }
        }
    }
    // ZEOLITE_LAYER_POOLSKIP=<real> (the stage-18 crack probe): remap
    // the round-2+ pool onto the 91 reals 4..95 minus <real> — the
    // FFN region's virtual->real coverage then leaves ONE pool real
    // free (a span of 92 consecutive virtuals otherwise covers every
    // pool real, and the job deterministically corrupts — the
    // 88-chunk boundary's mechanism). next_same is recomputed from
    // the map (same-real successors in virtual order).
    //
    // ZEOLITE_LAYER_STRIDE=S: the reuse STRIDE probe (round-2+ virtuals
    // onto the TOP S pool reals, recycling every S) — S=92 is stock.
    let stride = std::env::var("ZEOLITE_LAYER_STRIDE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(92);
    assert!((8..=92).contains(&stride), "reuse stride must be in 8..=92");
    //
    // THE STAGE-18 CRACK (default for streamed layers): the FFN's ROOT
    // barriers — b_rms2, the streamed Wup/Wdown w barriers and b_sw,
    // the bits of the Wup/Wdown variant-0 and swish two-bit waits —
    // must NEVER have their reals re-programmed (a next_same successor
    // on b_rms2's or b_w(Wup)'s real is the exact discriminator
    // between every passing and failing config probed: FFN span > 91
    // puts the successor there, and the job deterministically aborts —
    // the 88-chunk boundary). The round-2+ pool therefore EXCLUDES the
    // root reals; late roots that are themselves round-2 virtuals (sw,
    // Wdown's w at large n) get next_same_id = MAX. ZEOLITE_LAYER_
    // NOROOT=0 bisects back to the stock 92-stride map. (Stage-18
    // final state: the root-skip did NOT dissolve the boundary — kept
    // as an opt-in probe; the default emission is the stock map.)
    // (all three probes below are STAGE-18 FORENSICS on the old
    // 96/92 map — they require ZEOLITE_LAYER_RING=0 to select it)
    let poolskip = (!ring)
        .then(|| std::env::var("ZEOLITE_LAYER_POOLSKIP").ok())
        .flatten();
    let noroot =
        matches!(std::env::var("ZEOLITE_LAYER_NOROOT").as_deref(), Ok("1")) && any_stream && !ring;
    if noroot {
        // the early roots: round-1 virtuals (< 96) whose reals must
        // never be re-programmed — b_rms2 and the streamed projections'
        // w barriers that sit below v96 (Wup's at full width; Wdown's
        // when the ids allow)
        let mut early_roots: Vec<usize> = vec![b_rms2 as usize];
        for g in 0..6 {
            if proj_stream[g].is_some() && proj_b_w[g] != 0 && (proj_b_w[g] as usize) < 96 {
                early_roots.push(proj_b_w[g] as usize);
            }
        }
        // the late roots: round-2+ virtuals whose reals must not be
        // re-programmed after they lift — b_sw and the streamed w
        // barriers at ids >= 96 (Wdown's at full width)
        let mut late_roots: Vec<usize> = vec![b_sw as usize];
        for g in 0..6 {
            if proj_stream[g].is_some() && (proj_b_w[g] as usize) >= 96 {
                late_roots.push(proj_b_w[g] as usize);
            }
        }
        let pool: Vec<usize> = (4..96).filter(|r| !early_roots.contains(r)).collect();
        for v in 0..n_barriers {
            if v >= 96 {
                phys[v] = pool[(v - 96) % pool.len()];
            }
        }
        for v in 4..n_barriers {
            next_same[v] = (v + 1..n_barriers)
                .find(|&v2| phys[v2] == phys[v])
                .map(|v2| v2 as u32)
                .unwrap_or(u32::MAX);
        }
        for &r in &late_roots {
            // a late root's real carries no successor: the cycle must
            // not have wrapped onto it (asserted — the firing-distance
            // contract would otherwise be violated)
            assert!(
                (r + 1..n_barriers).all(|v2| phys[v2] != phys[r]),
                "late root b{r}'s real {} was reused by a later virtual",
                phys[r]
            );
            next_same[r] = u32::MAX;
        }
    } else if stride != 92 && !ring {
        for v in 0..n_barriers {
            if v >= 96 {
                phys[v] = (96 - stride) + ((v - 96) % stride);
            }
        }
        for v in 4..n_barriers {
            next_same[v] = (v + 1..n_barriers)
                .find(|&v2| phys[v2] == phys[v])
                .map(|v2| v2 as u32)
                .unwrap_or(u32::MAX);
        }
    } else if let Some(skip) = poolskip {
        let skip: usize = skip
            .parse()
            .expect("ZEOLITE_LAYER_POOLSKIP real id (4..95)");
        assert!(
            (4..96).contains(&skip),
            "pool skip must be a reuse-pool real"
        );
        for v in 0..n_barriers {
            if v >= 96 {
                let idx = (v - 96) % 91;
                let mut r = 4 + idx;
                if r >= skip {
                    r += 1;
                }
                phys[v] = r;
            } else if v == skip {
                // the skipped real's round-1 config: no successor —
                // the real goes free after it closes
                next_same[v] = u32::MAX;
            }
        }
        for v in 4..n_barriers {
            // the first later virtual on the SAME real (uniform: the
            // skipped real's round-1 finds none and stays MAX)
            next_same[v] = (v + 1..n_barriers)
                .find(|&v2| phys[v2] == phys[v])
                .map(|v2| v2 as u32)
                .unwrap_or(u32::MAX);
        }
    }
    // ZEOLITE_LAYER_BOOTSTRAP=all (the stage-18 crack probe): list
    // EVERY virtual id in initial_barriers — the runtime pre-programs
    // all configs onto their reals' barrier FIFOs at job start instead
    // of walking next_same_id during the inference (the walk is the
    // span-92 failure's only remaining suspect: the per-real FIFO
    // queues round-1 then round-2 configs, ordered by the list).
    let bootstrap_all = matches!(
        std::env::var("ZEOLITE_LAYER_BOOTSTRAP").as_deref(),
        Ok("all")
    );
    let bootstrap_list: Vec<u32> = if bootstrap_all {
        (0..n_barriers as u32).collect()
    } else {
        // the bootstrap = one config per real, the first configs in
        // firing order: 96 (the hybrid's full real population; the pure
        // ring's 64-entry bootstrap + the 4 dedicated)
        let n_boot = if ring && ring_mode == "pure" {
            4 + N_RING_REALS
        } else {
            N_PHYSICAL_BARRIERS
        };
        (0..n_barriers.min(n_boot)).map(|v| v as u32).collect()
    };
    let pm = |v: u64| -> u128 { 1u128 << phys[v as usize] };
    // the managed-table tally: every emitted wait/post mask is recorded
    // here, so the producer/consumer counts are correct BY CONSTRUCTION
    // (the rung-5 hand-counted table generalized).
    let tally = std::cell::RefCell::new((vec![0u16; n_barriers], vec![0u16; n_barriers]));
    let wait = |vs: &[u64]| -> u128 {
        let mut mk = 0u128;
        let mut t = tally.borrow_mut();
        for &v in vs {
            mk |= pm(v);
            t.1[v as usize] += 1;
        }
        mk
    };
    let post = |vs: &[u64]| -> u128 {
        let mut mk = 0u128;
        let mut t = tally.borrow_mut();
        for &v in vs {
            mk |= pm(v);
            t.0[v as usize] += 1;
        }
        mk
    };
    let reduce_wait_mask = |mk: u128| -> u64 {
        for (g, byte) in mk.to_le_bytes().iter().enumerate() {
            if *byte != 0 {
                return ((*byte as u64) << 8) | (g as u64 + 1);
            }
        }
        0
    };

    // --- the DPU tasks -----------------------------------------------------------------
    let to_bytes_inv = |inv: &VpuDPUInvariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(inv as *const _ as *const u8, 352) }.to_vec()
    };
    let to_bytes_var = |var: &VpuDPUVariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(var as *const _ as *const u8, 224) }.to_vec()
    };
    let mut invariant_blobs: Vec<Vec<u8>> = Vec::with_capacity(total_invariants);
    let mut variant_blobs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(total_variants);
    let mut dpu_wi_slots: Vec<u64> = Vec::new();
    let var_slot = std::cell::Cell::new(0usize);
    let inv_idx = std::cell::Cell::new(0usize);
    // ZEOLITE_LAYER_SCHED_DEBUG: the per-variant (wait, post) PHYSICAL
    // masks in emission order — the bisection instrument (decode via the
    // barrier table dump; never affects emission).
    let sched_masks: std::cell::RefCell<Vec<(u128, u128)>> = std::cell::RefCell::new(Vec::new());
    let mk_task = |wait_mask: u128, post_mask: u128, next_variant: Option<u64>| -> DpuTaskCfg {
        sched_masks.borrow_mut().push((wait_mask, post_mask));
        let t = DpuTaskCfg {
            inv_idx: inv_idx.get(),
            workload_id: var_slot.get() as u32,
            own_variant_addr: variant_base + slot_off(var_slot.get()),
            wait_mask_lo: wait_mask as u64,
            post_mask_lo: post_mask as u64,
            deprecated_pad: reduce_wait_mask(wait_mask),
            next_variant_addr: next_variant,
            invariant_location: 0,
            wt_swizzle_key: 0,
            is_last_variant: false,
        };
        inv_idx.set(inv_idx.get() + 1);
        var_slot.set(var_slot.get() + 1);
        t
    };

    // the six projections. A streamed projection is ONE work item: all
    // chunks + the K-split eltwise chained via next_sram_job (the
    // oracle's 14-variant chain); a resident projection is one task on
    // its own work item (the rung-5 emission).
    let input_barriers: [Vec<u64>; 6] = [
        vec![b_rms1],
        vec![b_rms1],
        vec![b_rms1],
        {
            let mut vs = b_pv.clone();
            if let Some(bp) = &b_pvh {
                vs = bp.clone();
            }
            vs
        },
        vec![b_rms2],
        vec![b_sw],
    ];
    // the projection emission (a macro so the six projections can be
    // interleaved with the attention tasks in the RUNG-5 TASK ORDER —
    // HARDWARE FINDING: emitting the O/up/down projections BEFORE the
    // QK^T/PV tasks (their b_pv/b_sw input producers) deterministically
    // ABORTS the job (status 256), even though every dataflow edge is
    // barrier-mediated and the managed counts tally exactly — the DPU
    // work-item/variant registration order is semantically load-bearing
    // on this firmware; the rung-5 order Q,K,V | QK,mask,PV | O,res1 |
    // up,down | res2 is the proven one)
    macro_rules! emit_proj {
        ($g:expr) => {{
            let g: usize = $g;
            let (rows, _cols) = proj_dims[g];
            let pp = &proj_plans[g];
            match proj_stream[g] {
                Some(chunk_n) => {
                    let flat = pp.chunks.len();
                    let chain_len = flat + usize::from(pp.has_eltwise);
                    for f in 0..flat {
                        let kch = proj_kc[g][f / (rows / chunk_n)];
                        // chunk 0 waits its weight fills + the input
                        // barrier(s); chunk f>0 waits chunk f-1's fused
                        // done+ready barrier
                        let wait_mask = if f == 0 {
                            let mut vs = vec![proj_b_w[g]];
                            vs.extend_from_slice(&input_barriers[g]);
                            wait(&vs)
                        } else {
                            wait(&[proj_b_c[g][f - 1]])
                        };
                        // the last chunk of an unsplit streamed
                        // projection posts the projection's output
                        // barrier directly; every other chunk posts
                        // its fused b_c (a K-split projection's last
                        // chunk included — its eltwise posts the out).
                        // ZEOLITE_LAYER_PAD2: the up projection's last
                        // chunk ALSO posts the mid-FFN pads (correctly
                        // wired probes — posted mid-FFN by a producer,
                        // consumed by the swish invocation; a
                        // tick-posted pad inside the FFN region posts
                        // onto whatever config holds its real at job
                        // start — the round-1 barrier — and corrupts
                        // it: an invalid probe, replaced by this one).
                        let mut post_vs = if f + 1 == flat && !pp.has_eltwise {
                            vec![proj_b_out[g]]
                        } else {
                            vec![proj_b_c[g][f]]
                        };
                        if g == 4 && f + 1 == flat && !pp.has_eltwise && !b_pad2.is_empty() {
                            post_vs.extend_from_slice(&b_pad2);
                        }
                        let post_mask = post(&post_vs);
                        let task = mk_task(
                            wait_mask,
                            post_mask,
                            if f + 1 < chain_len {
                                Some(variant_base + slot_off(var_slot.get() + 1))
                            } else {
                                None
                            },
                        );
                        let cs = DpuConvSpec {
                            task: crate::workload_dpu_gen::DpuTaskType::MatMul,
                            c_in: kch,
                            c_out: chunk_n,
                            kernel_h: 1,
                            kernel_w: 1,
                            stride_y: 1,
                            stride_x: 1,
                            pad_top: 0,
                            pad_bottom: 0,
                            pad_left: 0,
                            pad_right: 0,
                            in_h: 1,
                            in_w: 1,
                            post_op: crate::workload_dpu_gen::DpuPostOp::None,
                            pallet: None,
                            fp_scale: None,
                        };
                        let mut inv = gen_conv_invariant(&cs, &pp.chunks[f], &task, &cs.tiles()[0]);
                        // te_dim z = the pane width - 1 (the pane is the
                        // chunk's output tensor)
                        inv.registers.te_dim0 = ((pp.pane_w - 1) as u32) << 13;
                        inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
                        inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
                        invariant_blobs.push(to_bytes_inv(&inv));
                        let mut var = gen_conv_variant(&cs, &pp.chunks[f], &task, &cs.tiles()[0]);
                        // the chunk's te slice within the pane
                        let z0 = pp.z0[f];
                        var.registers.te_beg0 = z0 << 13;
                        var.registers.te_end0 = (z0 + chunk_n as u32 - 1) << 13;
                        var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
                        var.registers.pbarrier_hi = (post_mask >> 64) as u64;
                        variant_blobs.push((var_slot.get() - 1, to_bytes_var(&var)));
                        if f == 0 {
                            dpu_wi_slots.push(variant_base + slot_off(var_slot.get() - 1));
                        }
                    }
                    // the K-split eltwise (Wdown): sums the partials into
                    // the projection's output region
                    if pp.has_eltwise {
                        let wait_mask = wait(&[proj_b_c[g][flat - 1]]);
                        let post_mask = post(&[proj_b_out[g]]);
                        let task = mk_task(wait_mask, post_mask, None);
                        let inv_addr = invariant_base + 352 * (inv_idx.get() - 1) as u64;
                        let (a_addr, b_addr) = (pp.out_p[0], pp.out_p[1]);
                        let mut inv = gen_eltwise_add_invariant(
                            rows,
                            a_addr,
                            b_addr,
                            proj_out_region[g],
                            &task,
                            inv_addr,
                        );
                        inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
                        inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
                        invariant_blobs.push(to_bytes_inv(&inv));
                        let mut var = gen_eltwise_add_variant(rows, a_addr, &task, inv_addr);
                        var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
                        var.registers.pbarrier_hi = (post_mask >> 64) as u64;
                        variant_blobs.push((var_slot.get() - 1, to_bytes_var(&var)));
                    }
                }
                None => {
                    // the resident form: the input barrier + b_in (the
                    // bootstrap weight arrival; the O projection's input
                    // barrier already postdates the weights — the rung-5
                    // emission)
                    let mut vs = input_barriers[g].clone();
                    if g != 3 {
                        vs.push(b_in);
                    }
                    let wait_mask = wait(&vs);
                    let post_mask = post(&[proj_b_out[g]]);
                    let task = mk_task(wait_mask, post_mask, None);
                    let (rows_n, cols_r) = proj_dims[g];
                    let cs = DpuMatMulSpec {
                        m,
                        k: cols_r,
                        n: rows_n,
                        stream: None,
                    }
                    .partial_spec(cols_r);
                    let plan = DpuCmxPlan {
                        invariant_addr: invariant_base,
                        invariant_count: 0,
                        variant_addr: variant_base,
                        variant_count: 0,
                        act_addr: proj_act[g],
                        act_region_bytes: m * cols_r * 2,
                        odu_out_addr: proj_out_region[g],
                        wt_base: pp.resident.unwrap().0 - 0x240,
                        kg_data_off: 0x240,
                        kg_table_addr: pp.resident.unwrap().1,
                        wt_sparse: false,
                    };
                    let mut inv = gen_conv_invariant(&cs, &plan, &task, &cs.tiles()[0]);
                    inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
                    inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
                    invariant_blobs.push(to_bytes_inv(&inv));
                    let mut var = gen_conv_variant(&cs, &plan, &task, &cs.tiles()[0]);
                    var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
                    var.registers.pbarrier_hi = (post_mask >> 64) as u64;
                    variant_blobs.push((var_slot.get() - 1, to_bytes_var(&var)));
                    dpu_wi_slots.push(variant_base + slot_off(var_slot.get() - 1));
                }
            }
        }};
    }
    emit_proj!(0);
    emit_proj!(1);
    emit_proj!(2);

    // the QK^T tasks (live weights: the K window). The window arrives
    // via b_win (the post-append refresh) in the in-blob flow, b_rk in
    // the host-append bisect.
    let mut qk_wait_vs = vec![b_rq, b_in];
    match (b_win, in_blob_kv) {
        (Some(w), true) => qk_wait_vs.push(w),
        _ => qk_wait_vs.push(b_rk),
    }
    for head in 0..qh {
        let mm = DpuMatMulSpec {
            m,
            k: hd,
            n: s,
            stream: None,
        };
        let cs = mm.partial_spec(hd);
        let plan = DpuCmxPlan {
            invariant_addr: invariant_base,
            invariant_count: 0,
            variant_addr: variant_base,
            variant_count: 0,
            act_addr: q_rot_packed + (head * m * hd * 2) as u64,
            act_region_bytes: m * hd * 2,
            odu_out_addr: scores_base + (head * m * 2 * s * 2) as u64,
            wt_base: kv_region + ((head / (qh / kvh)) * s * hd * 2) as u64 - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: qk_tab_cmx[head],
            wt_sparse: false,
        };
        let post_mask = post(&[b_s[head]]);
        let qk_wait_mask = wait(&qk_wait_vs);
        let task = mk_task(qk_wait_mask, post_mask, None);
        let mut inv = gen_conv_invariant(&cs, &plan, &task, &cs.tiles()[0]);
        inv.barriers.wait_mask_hi = (qk_wait_mask >> 64) as u64;
        inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
        invariant_blobs.push(to_bytes_inv(&inv));
        let mut var = gen_conv_variant(&cs, &plan, &task, &cs.tiles()[0]);
        var.registers.cbarrier_hi = (qk_wait_mask >> 64) as u64;
        var.registers.pbarrier_hi = (post_mask >> 64) as u64;
        variant_blobs.push((var_slot.get() - 1, to_bytes_var(&var)));
        dpu_wi_slots.push(variant_base + slot_off(var_slot.get() - 1));
    }

    // the mask eltwise add (z = q_heads * m * 2 * s) — the PER-ROW
    // causal mask (each row's own prefix) + window + z-pad, ONE add.
    // The -inf sentinel pins every masked lane dead unconditionally.
    {
        let wait_mask = wait(&b_s);
        let post_mask = post(&[b_sm]);
        let task = mk_task(wait_mask, post_mask, None);
        let inv_addr = invariant_base + 352 * (inv_idx.get() - 1) as u64;
        let mut inv = gen_eltwise_add_invariant(
            qh * m * 2 * s,
            scores_base,
            mask_region,
            scores_masked,
            &task,
            inv_addr,
        );
        inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
        inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
        invariant_blobs.push(to_bytes_inv(&inv));
        let mut var = gen_eltwise_add_variant(qh * m * 2 * s, scores_base, &task, inv_addr);
        var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
        var.registers.pbarrier_hi = (post_mask >> 64) as u64;
        variant_blobs.push((var_slot.get() - 1, to_bytes_var(&var)));
        dpu_wi_slots.push(variant_base + slot_off(var_slot.get() - 1));
    }

    // the PV tasks (live weights: the V^T window). The activation is
    // the softmax's OWN [m][2s] row block for EVERY m: k = s = 8 is
    // SUB-Z-LINE, so each M-position occupies one full 32-B z-line
    // (the IDU's addressing atom — the position stride is
    // align16(k)*2, not k*2; hardware-found at m=4: a packed [m][8]
    // activation misreads positions).
    let mut pv_wait_vs = vec![b_in];
    if let (Some(w), true) = (b_win, in_blob_kv) {
        pv_wait_vs.push(w);
    }
    for head in 0..qh {
        let g = spec.group_of(head);
        let mm = DpuMatMulSpec {
            m,
            k: s,
            n: hd,
            stream: None,
        };
        let cs = mm.partial_spec(s);
        let (act, act_bytes) = (probs_base + (head * m * 2 * s * 2) as u64, m * 2 * s * 2);
        let kv_vt_head = kv_region + ((kvh + g) * s * hd * 2) as u64;
        let plan = DpuCmxPlan {
            invariant_addr: invariant_base,
            invariant_count: 0,
            variant_addr: variant_base,
            variant_count: 0,
            act_addr: act,
            act_region_bytes: act_bytes,
            odu_out_addr: pv_head + (head * m * hd * 2) as u64,
            wt_base: kv_vt_head - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: pv_tab_cmx[head],
            wt_sparse: false,
        };
        let mut vs = pv_wait_vs.clone();
        vs.push(b_p[head]);
        let wait_mask = wait(&vs);
        let post_mask = post(&[b_pv[head]]);
        let task = mk_task(wait_mask, post_mask, None);
        let mut inv = gen_conv_invariant(&cs, &plan, &task, &cs.tiles()[0]);
        inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
        inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
        invariant_blobs.push(to_bytes_inv(&inv));
        let mut var = gen_conv_variant(&cs, &plan, &task, &cs.tiles()[0]);
        var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
        var.registers.pbarrier_hi = (post_mask >> 64) as u64;
        variant_blobs.push((var_slot.get() - 1, to_bytes_var(&var)));
        dpu_wi_slots.push(variant_base + slot_off(var_slot.get() - 1));
    }

    emit_proj!(3);

    // residual 1: x + attn_out (the residual primitive, per row)
    {
        let wait_mask = wait(&[proj_b_out[3], b_in]); // b_o
        let post_mask = post(&[b_res1]);
        let task = mk_task(wait_mask, post_mask, None);
        let inv_addr = invariant_base + 352 * (inv_idx.get() - 1) as u64;
        let mut inv = gen_eltwise_add_invariant(m * h, act0, o_odu, res1_region, &task, inv_addr);
        inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
        inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
        invariant_blobs.push(to_bytes_inv(&inv));
        let mut var = gen_eltwise_add_variant(m * h, act0, &task, inv_addr);
        var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
        var.registers.pbarrier_hi = (post_mask >> 64) as u64;
        variant_blobs.push((var_slot.get() - 1, to_bytes_var(&var)));
        dpu_wi_slots.push(variant_base + slot_off(var_slot.get() - 1));
    }

    emit_proj!(4);
    emit_proj!(5);

    // residual 2: res1 + down — the LAST compute task, posting the
    // DEDICATED b_eout (the layer_out DMA's bootstrap-registered wait)
    {
        let wait_mask = wait(&[proj_b_out[5], b_res1]); // b_down | b_res1
        let post_mask = post(&[b_eout]);
        let task = mk_task(wait_mask, post_mask, None);
        let inv_addr = invariant_base + 352 * (inv_idx.get() - 1) as u64;
        let mut inv =
            gen_eltwise_add_invariant(m * h, res1_region, down_odu, res2_region, &task, inv_addr);
        inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
        inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
        invariant_blobs.push(to_bytes_inv(&inv));
        let mut var = gen_eltwise_add_variant(m * h, res1_region, &task, inv_addr);
        var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
        var.registers.pbarrier_hi = (post_mask >> 64) as u64;
        variant_blobs.push((var_slot.get() - 1, to_bytes_var(&var)));
        dpu_wi_slots.push(variant_base + slot_off(var_slot.get() - 1));
    }

    debug_assert_eq!(var_slot.get(), total_variants);
    debug_assert_eq!(inv_idx.get(), total_invariants);
    let n_dpu_wis = dpu_wi_slots.len();
    let (invariant_list_bytes, variant_list_bytes) = (invariant_blobs.concat(), {
        let mut v = Vec::with_capacity(slot_off(total_variants - 1) as usize + 224);
        for (slot, bytes) in &variant_blobs {
            v.resize(slot_off(*slot) as usize, 0);
            v.extend_from_slice(bytes);
        }
        v
    });

    // --- the SHAVE tasks ------------------------------------------------------------------
    // ONE work item, m*(1 + qh + kvh + qh + 1) invocations... per row:
    // rms1, rope_q x qh, rope_k x kvh, softmax x qh, rms2, swish (the
    // ropes run PER HEAD/GROUP SLICE so the roped q blocks land PACKED
    // per head — the QK^T M-GEMM activation contract — and the roped k
    // rows land in the kvout block layout).
    let acts: Vec<ShaveActSpec> = {
        let mut a: Vec<ShaveActSpec> = Vec::with_capacity(n_shv_invos);
        for c in 0..m {
            a.push(ShaveActSpec::rms_norm(
                h,
                act0 + (c * h * 2) as u64,
                xn1 + (c * h * 2) as u64,
                gamma1_cmx,
                LAYER_EPS,
            ));
        }
        for c in 0..m {
            for head in 0..qh {
                a.push(ShaveActSpec::rope_ilv(
                    hd,
                    q_odu + ((c * h + head * hd) * 2) as u64,
                    q_rot_packed + ((head * m + c) * hd * 2) as u64,
                    cos_region + ((c * (kvh + qh) + kvh + head) * hd * 2) as u64,
                    sin_region + ((c * (kvh + qh) + kvh + head) * hd * 2) as u64,
                ));
            }
        }
        for c in 0..m {
            for g in 0..kvh {
                a.push(ShaveActSpec::rope_ilv(
                    hd,
                    k_rot_region + ((c * kv + g * hd) * 2) as u64,
                    k_rot_region + ((c * kv + g * hd) * 2) as u64,
                    cos_region + ((c * (kvh + qh) + g) * hd * 2) as u64,
                    sin_region + ((c * (kvh + qh) + g) * hd * 2) as u64,
                ));
            }
        }
        for head in 0..qh {
            for c in 0..m {
                a.push(ShaveActSpec::softmax_masked(
                    2 * s,
                    scores_masked + ((head * m + c) * 2 * s * 2) as u64,
                    probs_base + ((head * m + c) * 2 * s * 2) as u64,
                ));
            }
        }
        for c in 0..m {
            a.push(ShaveActSpec::rms_norm(
                h,
                res1_region + (c * h * 2) as u64,
                xn2 + (c * h * 2) as u64,
                gamma2_cmx,
                LAYER_EPS,
            ));
        }
        for c in 0..m {
            a.push(ShaveActSpec::swish(
                inter,
                up_odu + (c * inter * 2) as u64,
                swish_out + (c * inter * 2) as u64,
            ));
        }
        a
    };
    let waits: Vec<Vec<u64>> = {
        let mut w: Vec<Vec<u64>> = Vec::with_capacity(n_shv_invos);
        for _ in 0..m {
            w.push(vec![b_in]);
        }
        for _ in 0..m * qh {
            w.push(vec![proj_b_out[0], b_in]); // b_q | b_in
        }
        for _ in 0..m * kvh {
            w.push(vec![proj_b_out[1], b_in]); // b_k | b_in
        }
        for _ in 0..qh * m {
            w.push(vec![b_sm]);
        }
        for _ in 0..m {
            w.push(vec![b_res1, b_in]);
        }
        for _ in 0..m {
            // the swish invocation waits b_up (and the PAD2 probes —
            // correctly-wired mid-FFN pads, posted by Wup's last chunk)
            let mut vs = vec![proj_b_out[4]]; // b_up
            vs.extend_from_slice(&b_pad2);
            w.push(vs);
        }
        w
    };
    let posts: Vec<Vec<u64>> = {
        let mut p: Vec<Vec<u64>> = Vec::with_capacity(n_shv_invos);
        for _ in 0..m {
            p.push(vec![b_rms1]);
        }
        for _ in 0..m * qh {
            p.push(vec![b_rq]);
        }
        for _ in 0..m * kvh {
            p.push(vec![b_rk]);
        }
        for head in 0..qh {
            for _ in 0..m {
                p.push(vec![b_p[head]]);
            }
        }
        for _ in 0..m {
            p.push(vec![b_rms2]);
        }
        for _ in 0..m {
            p.push(vec![b_sw]);
        }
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
        let invo_wait = wait(&waits[i]);
        let invo_post = post(&posts[i]);
        let invo = VpuActKernelInvocation {
            range: range_cmx + 40 * i as u64,
            kernel_args: 0,      // relocated to shave.params + chunk offset
            data_window_base: 0, // relocated to shave.data
            perf_packet_out: SHAVE_PERF_PACKET_CMX_ADDR,
            barriers: VpuTaskBarrierDependency {
                wait_mask_hi: (invo_wait >> 64) as u64,
                wait_mask_lo: invo_wait as u64,
                post_mask_hi: (invo_post >> 64) as u64,
                post_mask_lo: invo_post as u64,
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
    // (slot order), +128-B tail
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
        |cfg_word: u64, w: u32, src: u64, dst: u64, prod: u128, cons: u128| -> DmaDescriptor40xx {
            DmaDescriptor40xx {
                cfg: cfg_word,
                width_src: w,
                width_dst: w,
                src_word: src,
                dst_word: dst,
                // DmaBarrierCfg: prod/cons lower then upper (128-bit masks)
                barrier: [
                    prod as u64,
                    cons as u64,
                    (prod >> 64) as u64,
                    (cons >> 64) as u64,
                ],
                ..Default::default()
            }
        };
    const DMA_CFG_1D_COPY: u64 = 0x0001_0000_AFFF_F000;
    const DMA_CFG_B0_TICK: u64 = 0x0001_0000_EFFF_F000;
    const DMA_CFG_1D_WT: u64 = 0x0007_0000_BFFF_F000;
    const DMA_CFG_1D_KGTAB: u64 = 0x000B_0000_BFFF_F000;
    const DMA_CFG_1D_RESULT: u64 = 0x0001_0000_BFFF_F000;
    const DMA_CFG_2D_ACT_SWIZZLE: u64 = crate::workload_dpu::DMA_CFG_2D_ACT_SWIZZLE;
    const DMA_CFG_2D_REORDER: u64 = crate::workload_dpu::DMA_CFG_2D_REORDER;

    let token_bytes = m * h * 2;
    let kv_bytes = spec.kv_elems() * 2;
    let mask_bytes = qh * m * 2 * s * 2;
    let new_kv_bytes = 2 * m * kv * 2;
    let layer_bytes = m * h * 2;
    let dbg_scores_bytes = qh * m * 2 * s * 2;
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
    let mut tick_prod = post(&[b_tick]);
    let mut token_cons_extra = 0u128;
    for &p in &b_pad {
        tick_prod |= post(&[p]);
        token_cons_extra |= wait(&[p]);
    }
    dma00.push(mk(DMA_CFG_B0_TICK, 0, 0, 0, tick_prod, 0));
    let d_token = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        token_bytes as u32,
        0,
        act0,
        post(&[b_in]),
        wait(&[b_tick]) | token_cons_extra,
    ));
    let d_cos = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        cs_bytes as u32,
        0,
        cos_region,
        post(&[b_in]),
        wait(&[b_tick]),
    ));
    let d_sin = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        cs_bytes as u32,
        0,
        sin_region,
        post(&[b_in]),
        wait(&[b_tick]),
    ));
    let d_mask = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        mask_bytes as u32,
        0,
        mask_region,
        post(&[b_in]),
        wait(&[b_tick]),
    ));
    // the projection weight traffic — TWO passes, ORDER LOAD-BEARING
    // (hardware-found 2026-11-28): the RESIDENT weight DMAs and the
    // tab/gamma/zero traffic (the b_in producers) MUST precede the
    // streamed re-fill descriptors. A chunk f>=2 fill WAITS b_c(f-2) —
    // posted by a DPU variant that transitively needs b_in (rms1 ->
    // the projections) — so a blocked fill ahead of the tab DMAs
    // deadlocks the whole list into a firmware ABORT (the rung-1b FFN
    // blob never hit this: nothing after its fills fed the chain).
    //
    // RESIDENT: one data+table pair per projection (prod b_in).
    // STREAMED (the oracle's re-fill cycle, one descriptor pair per
    // FLAT chunk in list order): chunk 0's fills produce b_w (the
    // FIRST streamed projection's fill waits nothing — the slots are
    // free; a later one's data fill WAITS the previous streamed
    // projection's output barrier — the shared slot pair is only free
    // then); chunk f>=1's DATA AND TABLE fills BOTH produce b_c(f-1)
    // (fused with variant f-1's post — the data fill's completion MUST
    // be a producer of the ready barrier: the DMA engine does not
    // block the list at a barrier-waiting descriptor, hardware-probed
    // 2026-11-28); chunk f>=2's data fill WAITS b_c(f-2) — the slot's
    // previous reader must have completed.
    let mut kg_dma: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 6]; // per (g, chunk)
    for g in 0..6 {
        if proj_stream[g].is_some() {
            continue;
        }
        let (rows, cols) = proj_dims[g];
        let kg_count = align_up(rows, 16);
        let di = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_WT,
            (kg_count * cols * 2) as u32,
            0,
            proj_plans[g].resident.unwrap().0,
            post(&[b_in]),
            0,
        ));
        let ti = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_KGTAB,
            (kg_count * 16) as u32,
            0,
            proj_plans[g].resident.unwrap().1,
            post(&[b_in]),
            0,
        ));
        kg_dma[g].push((di, ti));
    }
    let mut qk_tab_dma: Vec<usize> = Vec::with_capacity(qh);
    for head in 0..qh {
        let ti = dma00.len();
        dma00.push(mk(
            DMA_CFG_1D_KGTAB,
            (16 * 16) as u32,
            0,
            qk_tab_cmx[head],
            post(&[b_in]),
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
            post(&[b_in]),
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
        post(&[b_in]),
        0,
    ));
    let d_gamma2 = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        (h * 2) as u32,
        0,
        gamma2_cmx,
        post(&[b_in]),
        0,
    ));
    let d_zero = dma00.len();
    dma00.push(mk(
        DMA_CFG_1D_COPY,
        256u32,
        0,
        zero_region,
        post(&[b_in]),
        0,
    ));
    // the STREAMED re-fill descriptors, SPLIT AROUND the window
    // refresh (the two-sided deadlock, hardware-found 2026-11-28):
    // the refresh waits b_app <- the appends <- b_rk/b_v <- the K/V
    // PROJECTION chains <- their fills — so the QKV fills (whose
    // chains root at b_rms1, no refresh dependency) MUST precede it;
    // and the Wo/Wup/Wdown chains root at b_pv/b_rms2/b_sw <- b_win —
    // the refresh — so their fills MUST follow it. Either order alone
    // deadlocks one side.
    //
    // Per chunk f: the DATA and TABLE fills both produce b_c(f-1) (the
    // data fill's completion is the weight-arrival guarantee — the DMA
    // engine does not block the list at a barrier-waiting descriptor,
    // hardware-probed 2026-11-28); chunk f>=2's data fill WAITS
    // b_c(f-2) (the slot's previous reader). A later streamed
    // projection's chunk-0 data fill WAITS the previous streamed
    // projection's output barrier (the shared slot pair is only free
    // then).
    // ZEOLITE_LAYER_SCHED_DEBUG: the fill schedule in list order —
    // (list index, g, flat chunk f, slot, data-wait v, data-post v,
    // table-wait v) — the bisection instrument.
    let mut fill_log: Vec<(usize, usize, usize, usize, Vec<u64>, u64, Vec<u64>)> = Vec::new();
    macro_rules! emit_fills {
        ($gs:expr) => {
            let first_streamed = (0..6).find(|&g| proj_stream[g].is_some());
            let mut prev_streamed_out: Option<u64> = None;
            for g in 0..6 {
                let (rows, _cols) = proj_dims[g];
                let chunk_n = match proj_stream[g] {
                    Some(c) => c,
                    None => continue,
                };
                let in_group = $gs.contains(&g);
                let is_first = first_streamed == Some(g);
                let mut flat = 0usize;
                for &kch in &proj_kc[g] {
                    let kg_count = chunk_n;
                    let data_bytes = kg_count * kch * 2;
                    for _c in 0..(rows / chunk_n) {
                        let f = flat;
                        flat += 1;
                        if !in_group {
                            continue;
                        }
                        // THE SLOT-SERIALIZATION WAIT covers chunks 0 AND
                        // 1 (and their table fills): the DMA engine SKIPS
                        // a barrier-waiting descriptor and runs the
                        // following ones — an unwaited chunk-1 fill
                        // would overwrite slot 1 while the previous
                        // streamed layer's chain still reads it
                        // (hardware-found 2026-11-28: at full-width FFN
                        // chunk counts the Wo chain computed chunks 2+
                        // on corrupted slots). The first streamed
                        // layer's slots are initially free — no wait.
                        let dwait = if f <= 1 && !is_first {
                            wait(&[prev_streamed_out.unwrap()])
                        } else if f >= 2 {
                            wait(&[proj_b_c[g][f - 2]])
                        } else {
                            0
                        };
                        let dprod_v = if f == 0 {
                            proj_b_w[g]
                        } else {
                            proj_b_c[g][f - 1]
                        };
                        let di = dma00.len();
                        dma00.push(mk(
                            DMA_CFG_1D_WT,
                            data_bytes as u32,
                            0,
                            data_slots[f % 2],
                            post(&[dprod_v]),
                            dwait,
                        ));
                        // the table fill of chunk f>=2 is gated like its
                        // data fill (an ungated table fill sweeps its
                        // round-2 posts onto live round-1 configs at
                        // engine-sweep time — the corruption behind the
                        // FFN-chunk boundary); chunks 0/1's tables post
                        // identity/early-closed reals — ungated.
                        // ZEOLITE_LAYER_T01=1 (the stage-18 bisect):
                        // ALSO gate chunks 0/1's table fills on the
                        // slot-serialization barrier (their data fills'
                        // wait) — an ungated chunk-0/1 table fill runs
                        // at engine-sweep time, DIRECTLY BEHIND its own
                        // blocked data fill (the engine skips a blocked
                        // data fill and runs the following descriptor —
                        // the rung-1b finding), overwriting the KG
                        // table slot while the PREVIOUS projection's
                        // chain still reads it.
                        let t01_gate = std::env::var("ZEOLITE_LAYER_T01").is_ok();
                        let twait = if f >= 2 {
                            wait(&[proj_b_c[g][f - 2]])
                        } else if f <= 1 && !is_first && t01_gate {
                            wait(&[prev_streamed_out.unwrap()])
                        } else {
                            0
                        };
                        let ti = dma00.len();
                        dma00.push(mk(
                            DMA_CFG_1D_KGTAB,
                            (kg_count * 16) as u32,
                            0,
                            table_slots[f % 2],
                            post(&[dprod_v]),
                            twait,
                        ));
                        kg_dma[g].push((di, ti));
                        fill_log.push((
                            di,
                            g,
                            f,
                            f % 2,
                            if f <= 1 && !is_first {
                                vec![prev_streamed_out.unwrap()]
                            } else if f >= 2 {
                                vec![proj_b_c[g][f - 2]]
                            } else {
                                vec![]
                            },
                            dprod_v,
                            if f >= 2 {
                                vec![proj_b_c[g][f - 2]]
                            } else {
                                vec![]
                            },
                        ));
                    }
                }
                if proj_stream[g].is_some() {
                    prev_streamed_out = Some(proj_b_out[g]);
                }
            }
        };
    }
    emit_fills!(&[0usize, 1, 2]); // the QKV projections — before the refresh
                                  // the window refresh (between the two fill groups — see the two-sided
                                  // (in-blob flow — waits every append, gates QK^T/PV) or the
                                  // rung-3/5 tick-time copy (ZEOLITE_INBLOB_KV=0 bisect). The
                                  // refresh MUST trail the weight/tab DMAs: the lists execute in
                                  // order, and a b_app-waiting descriptor ahead of the bootstrap
                                  // weight traffic deadlocks the job into a firmware ABORT
                                  // (hardware-found, 2026-11-28).
    let d_kv = dma00.len();
    if in_blob_kv {
        dma00.push(mk(
            DMA_CFG_1D_COPY,
            kv_bytes as u32,
            0,
            kv_region,
            post(&[b_win.unwrap()]),
            wait(&[b_app.unwrap()]),
        ));
    } else {
        dma00.push(mk(
            DMA_CFG_1D_COPY,
            kv_bytes as u32,
            0,
            kv_region,
            post(&[b_in]),
            wait(&[b_tick]),
        ));
    }

    // ZEOLITE_LAYER_FILLORDER (the stage-18 bisect): the post-refresh
    // fill-block order. "owd" (default) = O,up,down (the stage-15
    // order); "wdo" = up,down,O (Wo's fills LAST — the corruption
    // position probe); "wod" = up,O,down.
    let fill_order = std::env::var("ZEOLITE_LAYER_FILLORDER").unwrap_or_else(|_| "owd".into());
    match fill_order.as_str() {
        "wdo" => {
            emit_fills!(&[4usize, 5]);
            emit_fills!(&[3usize]);
        }
        "wod" => {
            emit_fills!(&[4usize]);
            emit_fills!(&[3usize]);
            emit_fills!(&[5usize]);
        }
        _ => {
            emit_fills!(&[3usize, 4, 5]); // the O/up/down projections — after the refresh
        }
    }
    // --- the CMX list (0.1): the in-blob KV APPEND, the m>1 repacks,
    // and the 6 output DMAs — ALL link-chained, in-order.
    let mut dma01: Vec<DmaDescriptor40xx> = Vec::new();
    // (descriptor index, addend) per append — the JIT reloc table.
    let mut append_relocs: Vec<(usize, u64, u64)> = Vec::new(); // (desc, which_slot, addend)
    let slot_k_tag = 0u64;
    let slot_v_tag = 1u64;
    if in_blob_kv && append_k {
        // the K appends: the m roped K rows -> the K section's slots
        // [t0..t0+m). m=1: a plain 1-D copy per group; m>1: the 2-D
        // gather (the group slices are strided in the [m][kv] kvout
        // block).
        for g in 0..kvh {
            let d = dma01.len();
            if m == 1 {
                dma01.push(mk(
                    DMA_CFG_1D_RESULT,
                    (hd * 2) as u32,
                    k_rot_region + (g * hd * 2) as u64,
                    0,
                    post(&[b_app.unwrap()]),
                    wait(&[b_rk]),
                ));
            } else {
                let (b_prod, b_cons) = (post(&[b_app.unwrap()]), wait(&[b_rk]));
                dma01.push(DmaDescriptor40xx {
                    cfg: DMA_CFG_2D_REORDER,
                    width_src: (hd * 2) as u32,
                    width_dst: (m * hd * 2) as u32,
                    src_word: k_rot_region + (g * hd * 2) as u64,
                    dst_word: 0,
                    barrier: [
                        b_prod as u64,
                        b_cons as u64,
                        (b_prod >> 64) as u64,
                        (b_cons >> 64) as u64,
                    ],
                    dim_size_1_src: (m - 1) as u32,
                    dim_size_1_dst: 0,
                    stride_src_1: (kv * 2) as u32,
                    stride_dst_1: 0,
                    ..Default::default()
                });
            }
            append_relocs.push((d, slot_k_tag, (g * s * hd * 2) as u64));
        }
        // the V appends: per (group, slot) — the v row scattered as 2-B
        // lanes into the V^T section's column (the transpose store the
        // PV live-weight KG contract requires).
        if append_v {
            for g in 0..kvh {
                for i in 0..m {
                    let d = dma01.len();
                    let (b_prod, b_cons) = (post(&[b_app.unwrap()]), wait(&[proj_b_out[2]]));
                    dma01.push(DmaDescriptor40xx {
                        cfg: DMA_CFG_2D_ACT_SWIZZLE,
                        width_src: (hd * 2) as u32,
                        width_dst: 2,
                        src_word: v_odu + ((i * kv + g * hd) * 2) as u64,
                        dst_word: 0,
                        barrier: [
                            b_prod as u64,
                            b_cons as u64,
                            (b_prod >> 64) as u64,
                            (b_cons >> 64) as u64,
                        ],
                        dim_size_1_src: 0,
                        dim_size_1_dst: (hd - 1) as u32,
                        stride_src_1: 0,
                        stride_dst_1: (s * 2) as u32,
                        ..Default::default()
                    });
                    append_relocs.push((d, slot_v_tag, (g * hd * s * 2 + i * 2) as u64));
                }
            }
        }
    }
    // the m>1 repack: the PV head outputs [head][m][hd] -> the
    // [m][hidden] O-proj activation concat (2-D scatter).
    if repack {
        for head in 0..qh {
            let (b_prod, b_cons) = (post(&[b_pvh.as_ref().unwrap()[head]]), wait(&[b_pv[head]]));
            dma01.push(DmaDescriptor40xx {
                cfg: DMA_CFG_2D_ACT_SWIZZLE,
                width_src: (m * hd * 2) as u32,
                width_dst: (hd * 2) as u32,
                src_word: pv_head + (head * m * hd * 2) as u64,
                dst_word: pv_cat + (head * hd * 2) as u64,
                barrier: [
                    b_prod as u64,
                    b_cons as u64,
                    (b_prod >> 64) as u64,
                    (b_cons >> 64) as u64,
                ],
                dim_size_1_src: 0,
                dim_size_1_dst: (m - 1) as u32,
                stride_src_1: 0,
                stride_dst_1: (h * 2) as u32,
                ..Default::default()
            });
        }
    }
    // the output DMAs (the last 6 descriptors of the list)
    let e_newkv = mk(
        DMA_CFG_1D_RESULT,
        new_kv_bytes as u32,
        kvout_base,
        0,
        post(&[b_final]),
        wait(&[b_rk, proj_b_out[2]]), // b_rk | b_v
    );
    // ZEOLITE_LAYER_EWAIT (the stage-18 forensic): redirect e_layer's
    // wait to a mid-FFN barrier (up|sw|down) — whether layer_out
    // arrives localizes the FFN hang (b_up fired? swish ran? the Wdown
    // chain completed?). The copied res2_region content is garbage for
    // the non-eout variants — a probe, never a gate.
    let ewait_v: Vec<u64> = match std::env::var("ZEOLITE_LAYER_EWAIT").as_deref() {
        Ok("up") => vec![proj_b_out[4]],
        Ok("sw") => vec![b_sw],
        Ok("down") => vec![proj_b_out[5]],
        _ => vec![b_eout],
    };
    let e_layer = mk(
        DMA_CFG_1D_RESULT,
        layer_bytes as u32,
        res2_region,
        0,
        post(&[b_final]),
        wait(&ewait_v),
    );
    let e_attn = mk(
        DMA_CFG_1D_RESULT,
        layer_bytes as u32,
        o_odu,
        0,
        post(&[b_final]),
        wait(&[proj_b_out[3]]), // b_o
    );
    let e_res1 = mk(
        DMA_CFG_1D_RESULT,
        layer_bytes as u32,
        res1_region,
        0,
        post(&[b_final]),
        wait(&[b_res1]),
    );
    let e_ds = mk(
        DMA_CFG_1D_RESULT,
        dbg_scores_bytes as u32,
        scores_masked,
        0,
        post(&[b_final]),
        wait(&[b_sm]),
    );
    let e_dp = mk(
        DMA_CFG_1D_RESULT,
        dbg_scores_bytes as u32,
        probs_base,
        0,
        post(&[b_final]),
        wait(&b_p),
    );
    // THE ORDER IS LOAD-BEARING (the reuse hazard, hardware-found
    // 2026-11-28): the CMX list is link-chained IN ORDER, and a barrier
    // whose config stays live (producer done, consumer pending) is
    // CORRUPTED by a round-2 reuse post on the same real id. With
    // e_layer (waiting b_eout, the LAST compute barrier) first, the
    // e_attn/e_res1/e_ds/e_dp consumers would sit behind it until job
    // end — leaving b_o/b_res1/b_sm/b_p live while the FFN's round-2
    // chunk barriers post onto their reals. e_layer goes LAST; every
    // other output's wait completes mid-graph. (b_eout itself is the
    // dedicated early id 3 — never reused.)
    dma01.extend_from_slice(&[e_newkv, e_attn, e_res1, e_ds, e_dp, e_layer]);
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
    if std::env::var("ZEOLITE_LAYER_CMX_DEBUG").is_ok() {
        eprintln!(
            "counts: dma00={} dma01={} barriers={} variants={}",
            dma00.len(),
            dma01.len(),
            n_barriers,
            total_variants
        );
    }
    let dma00_bytes = pack(&dma00);
    let dma01_bytes = pack(&dma01);

    // --- managed barriers ------------------------------------------------------------------
    // Indexed by VIRTUAL id; producer/consumer counts are the TALLY of
    // every wait/post mask actually emitted (DPU variants + SHV
    // invocations + both DMA lists) — correct by construction.
    let (post_counts, wait_counts) = tally.into_inner();
    let mut managed: Vec<VpuTaskBarrierMap> = Vec::with_capacity(n_barriers);
    for v in 0..n_barriers {
        managed.push(VpuTaskBarrierMap {
            next_same_id: next_same[v],
            producer_count: post_counts[v],
            consumer_count: wait_counts[v],
            real_id: phys[v] as u8,
            pad0: [0; 3],
            work_item_idx: 0,
            enqueue_count: 0,
            reserved: 0,
        });
    }
    // tick: the tick DMA posts it; its config enqueues the compute work
    // items. RING-DISCIPLINE ENQUEUE PACING (§8.4.1, the second half of
    // the geometry): the real blob distributes work_item_idx/
    // enqueue_count across barrier configs instead of one tick-time
    // enqueue of everything (which front-loads the WLM's descriptor
    // fetch). Paced (default): the SHV work item + every DPU work item
    // outside the FFN enqueues at the tick; the three FFN work items
    // (Wup, Wdown, res2 — the last three DPU entries) enqueue when the
    // LAST PV head's barrier fires. That barrier is causally STRICTLY
    // before every barrier the FFN work items wait on (Wup waits
    // b_w[4] — posted by a fill gated on b_o — and b_rms2, both behind
    // the O projection, which waits ALL b_pv; Wdown waits b_w[5]/b_sw;
    // res2 waits b_down/b_res1), so no waited barrier can fire before
    // its consumer is enqueued. The SHV work item must stay at the
    // tick: its FIRST invocation (rms1) waits b_in, whose only
    // strictly-earlier firing barrier is the tick itself. Pacing also
    // moves the SHV work item to index 2 so the two enqueue runs stay
    // consecutive. ZEOLITE_LAYER_PACE=0 bisects back to the single-tick
    // enqueue (and the original DMA,DPU...,SHV work-item order).
    let pace = !matches!(std::env::var("ZEOLITE_LAYER_PACE").as_deref(), Ok("0"));
    const N_FFN_WIS: usize = 3; // Wup, Wdown, res2
    assert!(n_dpu_wis >= N_FFN_WIS);
    if pace && ring {
        managed[b_tick as usize].work_item_idx = 2;
        managed[b_tick as usize].enqueue_count = (1 + n_dpu_wis - N_FFN_WIS) as u32;
        managed[b_pv[qh - 1] as usize].work_item_idx = (2 + 1 + n_dpu_wis - N_FFN_WIS) as u32;
        managed[b_pv[qh - 1] as usize].enqueue_count = N_FFN_WIS as u32;
    } else {
        managed[b_tick as usize].work_item_idx = 2;
        managed[b_tick as usize].enqueue_count = (n_dpu_wis + 1) as u32;
    }
    debug_assert_eq!(managed.len(), n_barriers);
    let mut mb_bytes = Vec::new();
    for b in &managed {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }
    // ZEOLITE_LAYER_SCHED_DEBUG — the full schedule dump (the stage-18
    // bisection instrument; emission-neutral): the barrier table
    // (virtual id, name, real id, prod/cons counts, next_same_id), the
    // fill schedule in list order, and the per-variant wait/post masks
    // with a reconstructed task name (the emission order is
    // deterministic: the projections' chunk chains, the attention
    // tasks, the residuals).
    if std::env::var("ZEOLITE_LAYER_SCHED_DEBUG").is_ok() {
        eprintln!("--- barrier table (v, name, real, prod, cons, next_same)");
        for v in 0..n_barriers {
            eprintln!(
                "b{v:>4} {:>6} real={:>3} prod={:>2} cons={:>2} next={}",
                bids[v],
                phys[v],
                post_counts[v],
                wait_counts[v],
                if next_same[v] == u32::MAX {
                    "-".to_string()
                } else {
                    next_same[v].to_string()
                }
            );
        }
        eprintln!("--- fill schedule (list_idx, proj, chunk, slot, dwait, dpost, twait)");
        for (i, g, f, sl, dw, dp, tw) in &fill_log {
            let nm = |vs: &[u64]| -> String {
                vs.iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join("+")
            };
            eprintln!(
                "dma00[{i:>3}] g{g} f{f:>3} slot{sl} dwait={} dpost=b{dp} twait={}",
                nm(dw),
                nm(tw)
            );
        }
        eprintln!("--- variants (slot, name, wait_phys, post_phys)");
        let masks = sched_masks.into_inner();
        let mut names: Vec<String> = Vec::with_capacity(masks.len());
        let push_proj = |names: &mut Vec<String>, g: usize| {
            if proj_stream[g].is_some() {
                let extra = usize::from(proj_kc[g].len() > 1);
                for f in 0..proj_nchunks[g] + extra {
                    names.push(format!("proj{g}#{f}"));
                }
            } else {
                names.push(format!("proj{g}"));
            }
        };
        push_proj(&mut names, 0);
        push_proj(&mut names, 1);
        push_proj(&mut names, 2);
        for head in 0..qh {
            names.push(format!("qk{head}"));
        }
        names.push("mask".into());
        for head in 0..qh {
            names.push(format!("pv{head}"));
        }
        push_proj(&mut names, 3);
        names.push("res1".into());
        push_proj(&mut names, 4);
        push_proj(&mut names, 5);
        names.push("res2".into());
        for (i, (w, p)) in masks.iter().enumerate() {
            let nm = names.get(i).cloned().unwrap_or_else(|| "?".into());
            eprintln!("v{i:>4} {nm:>10} wait={w:#034x} post={p:#034x}");
        }
    }

    // --- work items --------------------------------------------------------------------------
    // the compute work items. PACED order (default): the SHV work item
    // at index 2 (it enqueues at the tick — see the pacing note at the
    // managed table), then the DPU work items in emission order (the
    // FFN trio last, enqueued by b_pv[qh-1]). Unpaced: the original
    // DMA,DPU...,SHV order (byte-identical to the pre-stage-21
    // emission — the bisect contract).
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
    let shv_wi = VpuWorkItem {
        wi_desc_ptr: invo_cmx,
        type_: 2, // SHV
        unit: 0,
        sub_unit: 0,
        pad0: 0,
        next_workitem_idx: 0,
        pad1: [0; 48],
    };
    if pace && ring {
        work_items.push(shv_wi);
    }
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
    if !(pace && ring) {
        work_items.push(shv_wi);
    }
    let mut wi_bytes = Vec::new();
    for w in &work_items {
        wi_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(w as *const _ as *const u8, 64)
        });
    }
    let initial_barriers: Vec<u8> = bootstrap_list
        .iter()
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
    mmi.final_barrier = b_final as u32; // the VIRTUAL id (the reuse-oracle convention)
    mmi.work_items.count = work_items.len() as u64;
    mmi.task_configs.count = n_barriers as u64;
    mmi.initial_barriers.count = bootstrap_list.len() as u64;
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
    mi.task_storage_counts.dma_ddr_count = 64.max(dma00.len() as u32);
    // raised from the golden's 16: the CMX list carries the appends +
    // the m>1 repacks + the 6 outputs (up to 24 descriptors at m=4)
    mi.task_storage_counts.dma_cmx_count = 64;
    mi.task_storage_counts.dpu_invariant_count = 64.max(total_invariants as u32);
    mi.task_storage_counts.dpu_variant_count = 128.max(total_variants as u32);
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = dma00.len() as u64;
    mi.dma_tasks_cmx[0].count = dma01.len() as u64;
    mi.invariants[0].count = total_invariants as u64;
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
    let mut in_refs = vec![
        mk_tensor_2d(LAYER_INPUT_TOKEN, m * h),
        mk_tensor_2d(LAYER_INPUT_KV, spec.kv_elems()),
        mk_tensor_2d(LAYER_INPUT_COS, m * (kvh + qh) * hd),
        mk_tensor_2d(LAYER_INPUT_SIN, m * (kvh + qh) * hd),
        mk_tensor_2d(LAYER_INPUT_MASK, qh * m * 2 * s),
    ];
    if in_blob_kv {
        // the per-step append destination anchors (§3): the host
        // advances their pointers to the chunk's K/V slots each step;
        // their DATA is never read (relocation anchors only)
        in_refs.push(mk_tensor_2d(LAYER_INPUT_KV_SLOT_K, 2 * s * hd));
        in_refs.push(mk_tensor_2d(LAYER_INPUT_KV_SLOT_V, kvh * hd * s));
    }
    let out_refs = [
        mk_tensor_2d(LAYER_OUTPUT_NEW_KV, 2 * m * kv),
        mk_tensor_2d(LAYER_OUTPUT_LAYER, m * h),
        mk_tensor_2d(LAYER_OUTPUT_ATTN, m * h),
        mk_tensor_2d(LAYER_OUTPUT_RES1, m * h),
        mk_tensor_2d(LAYER_OUTPUT_DBG_SCORES, qh * m * 2 * s),
        mk_tensor_2d(LAYER_OUTPUT_DBG_PROBS, qh * m * 2 * s),
    ];
    let netdesc = build_network_metadata_multi(&in_refs, &out_refs, "NPU4000", "zeolite-layer");
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", crate::elf::NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer -----------------------------------------
    use crate::elf::*;
    let mut writer = Writer::new();
    let add_data_section =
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
    let add_sym = |writer: &mut Writer,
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
    let mut in_names_sizes: Vec<(&str, usize)> = vec![
        (LAYER_INPUT_TOKEN, token_bytes),
        (LAYER_INPUT_KV, kv_bytes),
        (LAYER_INPUT_COS, cs_bytes),
        (LAYER_INPUT_SIN, cs_bytes),
        (LAYER_INPUT_MASK, mask_bytes),
    ];
    if in_blob_kv {
        in_names_sizes.push((LAYER_INPUT_KV_SLOT_K, 2 * s * hd * 2));
        in_names_sizes.push((LAYER_INPUT_KV_SLOT_V, kvh * hd * s * 2));
    }
    let in_syms: Vec<crate::elf::SymbolRef> = in_names_sizes
        .iter()
        .map(|(name, bytes)| {
            add_sym(
                &mut writer,
                inputs_symtab,
                name,
                STT_OBJECT,
                None,
                0,
                *bytes as u64,
            )
        })
        .collect();
    writer.symbol_section_set_info(inputs_symtab, in_syms.len() as u32);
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

    let add_rela_section =
        |writer: &mut Writer, name: &str, flags: u64, patch: usize, symtab: usize| -> usize {
            let r = writer.add_relocation_section(name);
            writer.section_mut(r).set_flags(flags);
            writer.section_mut(r).set_addr_align(8);
            writer.relocation_set_section_to_patch(r, patch);
            writer.relocation_set_special_symbol_table(r, symtab as u32);
            r
        };
    let add_reloc =
        |writer: &mut Writer, sec: usize, offset: u64, sym: crate::elf::SymbolRef, addend: u64| {
            let e = writer.add_relocation_entry(sec);
            writer.relocation_mut(sec, e).set_offset(offset);
            writer.relocation_mut(sec, e).set_type(R_VPU_64);
            writer.relocation_mut(sec, e).set_addend(addend as i64);
            writer.relocation_mut(sec, e).set_symbol(sym);
        };
    let add_reloc32 =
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
    // per-chunk / per-resident-projection KG data + table sources (the
    // flat iteration order matches kg_dma's push order exactly)
    for g in 0..6 {
        for p in 0..proj_places[g].len() {
            let (di, ti) = kg_dma[g][p];
            add_reloc(
                &mut writer,
                rlt_d00,
                di as u64 * 224 + 40,
                s_const,
                proj_places[g][p].data_off as u64,
            );
            add_reloc(
                &mut writer,
                rlt_d00,
                ti as u64 * 224 + 40,
                s_const,
                proj_places[g][p].table_off as u64,
            );
        }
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

    // .rlt.append — the in-blob KV appends' DDR destinations: the
    // descriptor dst words in the CMX list, JIT-relocated against the
    // per-step kv_slot_k/kv_slot_v input symbols (the host advances
    // the pointers to the chunk's slots each step; the relocations
    // re-apply on every execute-command allocation, vpux_hpi.cpp:486-
    // 493). Addends carry the per-group / per-slot window offsets.
    if in_blob_kv {
        let rlt_app = add_rela_section(
            &mut writer,
            ".rlt.append",
            SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
            dma01_sec,
            inputs_symtab,
        );
        for (desc, tag, addend) in &append_relocs {
            let sym = if *tag == slot_k_tag {
                in_syms[5]
            } else {
                in_syms[6]
            };
            add_reloc(&mut writer, rlt_app, *desc as u64 * 224 + 48, sym, *addend);
        }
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
    // the outputs are the LAST 6 descriptors of the CMX list (the
    // appends + the m>1 repacks come first), in the emission order
    // [new_kv, attn, res1, scores, probs, layer_out(e_layer LAST)]
    let out_desc_of = [
        0usize, // new_kv
        5,      // layer_out (e_layer)
        1,      // attn
        2,      // res1
        3,      // dbg_scores
        4,      // dbg_probs
    ];
    for (i, sym) in out_syms.iter().enumerate() {
        let desc = dma01.len() - 6 + out_desc_of[i];
        add_reloc(&mut writer, rlt_out, desc as u64 * 224 + 48, *sym, 0);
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

    /// STAGE 17: the real-weight threading is a pure delegation —
    /// `build_layer_blob_w(_, _, None)` must be BYTE-IDENTICAL to the
    /// pseudorandom emitter (the `zeolite blob` sha256 baseline cannot
    /// move), and the real matrices flow through the SAME constant
    /// layout (the blob builds; the gate compares outputs on hardware).
    #[test]
    fn blob_w_none_is_byte_identical() {
        for m in [1usize, 4] {
            let a = build_layer_blob(&QwenLayerSpec::scaled(), m);
            let b = build_layer_blob_w(&QwenLayerSpec::scaled(), m, None);
            assert_eq!(a, b, "m={m}: the None path must be the delegation");
        }
        // and the full-width streamed form
        let a = build_layer_blob(&QwenLayerSpec::full_width(), 1);
        let b = build_layer_blob_w(&QwenLayerSpec::full_width(), 1, None);
        assert_eq!(a, b);
    }

    #[test]
    fn blob_w_real_weights_builds() {
        let dir = std::env::var("ZEOLITE_OV_DIR")
            .unwrap_or_else(|_| format!("{}/.cache/zeolite/deepseek-r1-1.5b", env!("HOME")));
        if !std::path::Path::new(&dir)
            .join("openvino_model.bin")
            .exists()
        {
            eprintln!("SKIP: the OV IR package is not downloaded");
            return;
        }
        let m = crate::ov_model::OvModel::open(std::path::Path::new(&dir));
        let mut spec = QwenLayerSpec::full_width();
        spec.intermediate = 7040; // the 88-chunk in-layer boundary
        let rw = m.layer_weights(0, &spec);
        let blob = build_layer_blob_w(&spec, 1, Some(&rw));
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert!(
            elf.sections.len() > 4,
            "the real-weight blob parses as an ELF"
        );
        // the blob differs from the pseudorandom one (real bytes in the
        // constant section) but has the SAME section count (same shape)
        let pseudo = build_layer_blob(&spec, 1);
        let pelf = crate::elf::ElfFile::parse(&pseudo).unwrap();
        assert_eq!(elf.sections.len(), pelf.sections.len());
        assert_ne!(blob, pseudo);
    }

    #[test]
    fn layer_blob_structure() {
        // m=1 (decode): 13 SHV invocations (rms1, rope_q x4, rope_k x2,
        // softmax x4, rms2, swish), 17 DPU tasks, 31 managed barriers
        // (the rung-5 table + b_app/b_win), and the CMX list carries
        // the 4 in-blob append descriptors + the 6 outputs.
        let blob = build_layer_blob(&QwenLayerSpec::scaled(), 1);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            13 * 96
        );
        assert_eq!(
            elf.find("task.shave.range.0.0").unwrap().data.len(),
            13 * 40
        );
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            17 * 352
        );
        assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 10 * 224);
        assert_eq!(
            elf.find("shave.text").unwrap().data.len(),
            ActKernel::SoftmaxMasked.window_offset() as usize + 10976 + 128
        );
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            31 * 24
        );
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 20 * 64);
        // 33 DDR DMA descriptors (4 lists + tick + 5 inputs — the
        // window rides the refresh — + 12 weights + 8 tabs + 2 gammas
        // + zero)
        assert_eq!(elf.find("task.dma.0.0").unwrap().data.len(), 33 * 224);
    }

    #[test]
    fn layer_blob_structure_prefill() {
        // m=4 (the prefill chunk): 52 SHV invocations, 35 managed
        // barriers (+ b_pvh), the CMX list carries 2 K-append gathers
        // + 8 V-append scatters + 4 concat scatters + the 6 outputs; 7
        // inputs (the two slot anchors).
        let spec = QwenLayerSpec::scaled();
        let blob = build_layer_blob(&spec, 4);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            52 * 96
        );
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            35 * 24
        );
        assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 20 * 224);
        // the metadata: 7 inputs / 6 outputs through the REAL parser
        let md = crate::vpux_hpi::deserialize_network_metadata(
            &elf.find("meta.NetworkMetadata").unwrap().data,
        )
        .unwrap();
        let name = |t: &crate::workload::TensorRef| -> String {
            t.name
                .iter()
                .take_while(|&c| *c != 0)
                .map(|&c| c as char)
                .collect()
        };
        let names: Vec<String> = md.m_in_tensor_descriptors.iter().map(name).collect();
        assert_eq!(
            names,
            vec![
                "token",
                "kv_history",
                "cos",
                "sin",
                "mask",
                "kv_slot_k",
                "kv_slot_v"
            ]
        );
        // the append reloc table: 10 entries (2 K + 8 V), each patching
        // a dst word (offset%224 == 48) of the CMX list
        let rlt = elf.find(".rlt.append").unwrap();
        assert_eq!(rlt.data.len() / 24, 10);
        for i in 0..10 {
            let off = u64::from_le_bytes(rlt.data[i * 24..i * 24 + 8].try_into().unwrap());
            assert_eq!(off % 224, 48, "append reloc {i} must patch a dst word");
            assert!(off < 20 * 224);
        }
        // the barrier graph: every managed barrier's producer/consumer
        // counts match the post/wait masks actually emitted (DPU
        // variants + SHV invocations + both DMA lists)
        let n_barriers = elf.find("program.managedBarrier").unwrap().data.len() / 24;
        let mut posts = vec![0u16; n_barriers];
        let mut waits = vec![0u16; n_barriers];
        // DPU variants: cbarrier_lo/hi at 32/40, pbarrier_lo/hi at 48/56
        // — the variant LIST is SLOT-ADDRESSED (align_up(224*v, 64)),
        // not dense
        let var_data = elf.find("task.dpu.variant.0.0").unwrap().data.clone();
        for v in 0..17 {
            let base = align_up(224 * v, 64);
            let d = &var_data[base..base + 224];
            let wl = u64::from_le_bytes(d[32..40].try_into().unwrap());
            let wh = u64::from_le_bytes(d[40..48].try_into().unwrap());
            let pl = u64::from_le_bytes(d[48..56].try_into().unwrap());
            let ph = u64::from_le_bytes(d[56..64].try_into().unwrap());
            for b in 0..n_barriers {
                if pl & (1 << b) != 0 || ph & (1u64 << b) != 0 {
                    posts[b] += 1;
                }
                if wl & (1 << b) != 0 || wh & (1u64 << b) != 0 {
                    waits[b] += 1;
                }
            }
        }
        // SHV invocations: the 40-B VpuTaskBarrierDependency at offset
        // 32 — wait_mask_lo at 40, post_mask_lo at 56
        for i in 0..52 {
            let d = &elf.find("task.shave.invocation.0.0").unwrap().data[i * 96..(i + 1) * 96];
            let wl = u128::from(u64::from_le_bytes(d[40..48].try_into().unwrap()))
                | (u128::from(u64::from_le_bytes(d[32..40].try_into().unwrap())) << 64);
            let pl = u128::from(u64::from_le_bytes(d[56..64].try_into().unwrap()))
                | (u128::from(u64::from_le_bytes(d[48..56].try_into().unwrap())) << 64);
            for b in 0..n_barriers {
                if pl & (1 << b) != 0 {
                    posts[b] += 1;
                }
                if wl & (1 << b) != 0 {
                    waits[b] += 1;
                }
            }
        }
        // DMA descriptors (both lists): prod at +64, cons at +72
        for list in ["task.dma.0.0", "task.dma.0.1"] {
            let data = &elf.find(list).unwrap().data;
            for i in 0..data.len() / 224 {
                let d = &data[i * 224..(i + 1) * 224];
                let pl = u64::from_le_bytes(d[64..72].try_into().unwrap()) as u128
                    | ((u64::from_le_bytes(d[80..88].try_into().unwrap()) as u128) << 64);
                let cl = u64::from_le_bytes(d[72..80].try_into().unwrap()) as u128
                    | ((u64::from_le_bytes(d[88..96].try_into().unwrap()) as u128) << 64);
                for b in 0..n_barriers {
                    if pl & (1 << b) != 0 {
                        posts[b] += 1;
                    }
                    if cl & (1 << b) != 0 {
                        waits[b] += 1;
                    }
                }
            }
        }
        let mb = &elf.find("program.managedBarrier").unwrap().data;
        for b in 0..n_barriers {
            let e = &mb[b * 24..(b + 1) * 24];
            let prod = u16::from_le_bytes(e[4..6].try_into().unwrap());
            let cons = u16::from_le_bytes(e[6..8].try_into().unwrap());
            assert_eq!(posts[b], prod, "barrier {b}: producer count");
            assert_eq!(waits[b], cons, "barrier {b}: consumer count");
        }
    }

    #[test]
    fn layer_reference_prefill_causal() {
        // THE M>1 CAUSAL GATE (the mission's gate 2): prefill 4 tokens
        // against a 2-token history — row c's live prefix is exactly
        // [0..=2+c] (token 0 sees 3 slots, token 1 sees 4, ...) and its
        // softmax is one-hot at slot 2+c (the dominance contract).
        let spec = QwenLayerSpec::scaled();
        let h = spec.hidden();
        let s = spec.max_seq;
        let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
        let mut kv_hist = vec![0u16; spec.kv_elems()];
        // the 2-token history (reference steps at t=0,1)
        for t in 0..2 {
            let mut tries = 0usize;
            loop {
                let x = layer_token(
                    h,
                    0x0BADC0DEu32
                        .wrapping_add(t as u32)
                        .wrapping_add(tries as u32),
                    t,
                );
                let cos = layer_cos_row(&spec, t);
                let sin = layer_sin_row(&spec, t);
                let mask = layer_mask_rows(&spec, t, 1);
                let base = kv_hist.clone();
                let out = layer_reference_chunk(
                    &spec,
                    t,
                    1,
                    &[x.clone()],
                    &mut kv_hist,
                    &[cos.clone()],
                    &[sin.clone()],
                    &mask,
                    false,
                );
                if layer_gap_ok_chunk(&out.4, t, 1, spec.q_heads, s) {
                    layer_reference_chunk(
                        &spec,
                        t,
                        1,
                        &[x],
                        &mut kv_hist,
                        &[cos],
                        &[sin],
                        &mask,
                        true,
                    );
                    break;
                }
                tries += 1;
                assert!(tries < 64);
                kv_hist.copy_from_slice(&base);
            }
        }
        // the 4-token prefill chunk at t0=2
        let (_x_rows, out) = {
            let mut tries = 0usize;
            loop {
                let x_rows: Vec<Vec<u16>> = (0..4)
                    .map(|c| {
                        layer_token(
                            h,
                            0x600DF00Du32
                                .wrapping_add(c as u32)
                                .wrapping_add(tries as u32),
                            2 + c,
                        )
                    })
                    .collect();
                let cos: Vec<Vec<u16>> = (0..4).map(|c| layer_cos_row(&spec, 2 + c)).collect();
                let sin: Vec<Vec<u16>> = (0..4).map(|c| layer_sin_row(&spec, 2 + c)).collect();
                let mask = layer_mask_rows(&spec, 2, 4);
                let base = kv_hist.clone();
                let out = layer_reference_chunk(
                    &spec,
                    2,
                    4,
                    &x_rows,
                    &mut kv_hist,
                    &cos,
                    &sin,
                    &mask,
                    false,
                );
                if layer_gap_ok_chunk(&out.4, 2, 4, spec.q_heads, s) {
                    let out = layer_reference_chunk(
                        &spec,
                        2,
                        4,
                        &x_rows,
                        &mut kv_hist,
                        &cos,
                        &sin,
                        &mask,
                        true,
                    );
                    break (x_rows, out);
                }
                tries += 1;
                assert!(tries < 64, "no gap-ok chunk in 64 tries");
                kv_hist.copy_from_slice(&base);
            }
        };
        let (_new_kv, layer_out, _attn, _res1, scores, probs) = out;
        // every row of every head: one-hot at slot 2+c, the live prefix
        // exactly [0..=2+c] (dead lanes zero — the FTZ pin)
        for head in 0..spec.q_heads {
            for c in 0..4 {
                let t = 2 + c;
                let row = (head * 4 + c) * 2 * s;
                for j in 0..2 * s {
                    let p = f16(probs[row + j]);
                    if j == t {
                        assert_eq!(p, 1.0, "head {head} row {c}");
                    } else {
                        assert_eq!(p, 0.0, "head {head} row {c} lane {j}");
                    }
                }
                // the causal mask: lanes (t, 2s) carry the -inf
                // sentinel (finite + -inf = -inf, dead for every score
                // magnitude — the M>1 dead-lane guarantee)
                let neg_inf = f16(crate::workload_dpu::f32_to_f16_bits_generic_pub(
                    f32::NEG_INFINITY,
                ));
                for j in (t + 1)..2 * s {
                    assert_eq!(f16(scores[row + j]), neg_inf);
                }
            }
        }
        // the chunk's rows actually contribute (different tokens ->
        // different outputs)
        assert!(layer_out.iter().any(|&v| v != layer_out[0]));
    }

    #[test]
    fn layer_weights_gqa_composite() {
        // The rank-128 GQA contract: Wo . repeat(Wv . x) = -2x on
        // channels [0,128), 0 on [128,256) — for EVERY x (algebraic).
        let spec = QwenLayerSpec::scaled();
        let h = spec.hidden();
        let _to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
        let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
        for seed in [0u32, 7, 0xCAFEBABE] {
            let x = layer_token(h, seed, 3);
            // v = xn1 . Wv (xn1 = x — gamma1 = 256)
            let v: Vec<f32> = (0..spec.kv_width())
                .map(|n| {
                    let mut acc = 0.0f32;
                    for k in 0..h {
                        acc += layer_wv(&spec, n, k) * f16(x[k]);
                    }
                    acc
                })
                .collect();
            // attn = the head concat: head c/hd, group (c/hd)/hpg
            let hd = spec.head_dim;
            let hpg = spec.heads_per_group();
            let attn: Vec<f32> = (0..h).map(|c| v[(c / (hpg * hd)) * hd + c % hd]).collect();
            let attn_out: Vec<f32> = (0..h)
                .map(|n| {
                    let mut acc = 0.0f32;
                    for c in 0..h {
                        acc += layer_wo(&spec, n, c) * attn[c];
                    }
                    acc
                })
                .collect();
            for (j, &o) in attn_out.iter().enumerate() {
                let want = if j < spec.kv_width() {
                    -2.0 * f16(x[j])
                } else {
                    0.0
                };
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
        let h = spec.hidden();
        let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
        let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
        let x = layer_token(h, 0x1234_5678, 0);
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
        let h = spec.hidden();
        let s = spec.max_seq;
        let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
        let mut kv_hist = vec![0u16; spec.kv_elems()];
        for t in 0..s {
            let (x, out) = {
                let mut tries = 0usize;
                loop {
                    let x = layer_token(
                        h,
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

    #[test]
    fn layer_full_width_blob_structure() {
        // THE FULL-WIDTH LAYER (hidden 1536, 12/2 heads, hd 128,
        // intermediate 8960): every projection streams; the barrier
        // count (~204) exceeds the 96-id pool -> the third reuse round.
        let spec = QwenLayerSpec::full_width();
        let chunks: Vec<Option<usize>> = (0..6).map(|g| spec.proj_stream(g)).collect();
        assert_eq!(
            chunks,
            vec![
                Some(128),
                Some(128),
                Some(128),
                Some(128),
                Some(160),
                Some(48)
            ],
            "the full-width stream chunk table"
        );
        let blob = build_layer_blob(&spec, 1);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        // variants: 12+2+2+12 (QKV/Wo) + 56 (Wup) + 64+1 (Wdown chunks
        // + eltwise) + 12 QK + 1 mask + 12 PV + res1 + res2 = 176
        assert_eq!(
            elf.find("task.dpu.variant.0.0").unwrap().data.len(),
            align_up(224 * 175, 64) + 224
        );
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            176 * 352
        );
        // 29 SHV invocations (rms1, rope_q x12, rope_k x2, softmax x12,
        // rms2, swish)
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            29 * 96
        );
        // the barrier count: 4 dedicated + rms1 + (13+3+3) QKV chains +
        // rq/rk/app/win + 12 s + sm + 12 p + 12 pv + 13 Wo + res1/rms2 +
        // 57 Wup + sw + 66 Wdown = 204
        let mb = &elf.find("program.managedBarrier").unwrap().data;
        let n_barriers = mb.len() / 24;
        assert_eq!(n_barriers, 204);
        // THE HYBRID RING POOL (stage 21, §8.4.2): round-1 stays the
        // identity bootstrap of the first 96 VIDs (every early-polled
        // fill waits its OWN config — the proven geometry); round-2+
        // recycles the 64-real ring 4..67 with stride 64 — every
        // next_same successor past the first wrap 64 VIDs ahead, inside
        // the firmware's ~91-entry config-programming reach (the
        // §8.3.1 span law). This is the emitter-side port of the wave-4
        // geometry gate (tests/vpux_wave4_ffn_gate.rs): the stride band
        // and the deep-chain property our old 2-deep map lacked.
        let mut reals = std::collections::HashSet::new();
        let mut chains: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for v in 0..n_barriers {
            let e = &mb[v * 24..(v + 1) * 24];
            let real = e[8] as usize;
            let expect = if v < 96 { v } else { 4 + ((v - 96) % 64) };
            assert_eq!(real, expect, "virtual {v}");
            let next = u32::from_le_bytes(e[0..4].try_into().unwrap());
            let expect_next = (v + 1..n_barriers)
                .find(|&v2| {
                    if v2 < 96 {
                        v2 == v
                    } else {
                        4 + ((v2 - 96) % 64) == expect
                    }
                })
                .map(|v2| v2 as u32)
                .unwrap_or(u32::MAX);
            assert_eq!(next, expect_next, "ring successor at {v}");
            if v < 96 {
                reals.insert(real);
            }
            chains.entry(real).or_default().push(v);
        }
        assert_eq!(reals.len(), 96, "the bootstrap covers the full pool");
        assert_eq!(elf.find("program.bootstrap").unwrap().data.len(), 96 * 4);
        // the geometry gate (the wave-4 harness's invariants, on the
        // EMITTED map): every reuse stride past the first wrap inside
        // the 63-67 band, chains firing-ordered, and the deep-chain
        // property our old 2-deep map lacked
        for (r, vs) in &chains {
            assert!(
                vs.windows(2).all(|w| w[1] > w[0]),
                "chains are firing-ordered"
            );
            for w in vs.windows(2) {
                let stride = w[1] - w[0];
                if *vs.last().unwrap() >= 160 && w[0] >= 96 {
                    assert!(
                        (63..=67).contains(&stride),
                        "real {r}: reuse stride {stride} outside the ring band"
                    );
                }
            }
        }
        let depth = chains.values().map(|c| c.len()).max().unwrap();
        assert_eq!(
            depth, 3,
            "204 virtuals: round-1 + the 64-ring, 3 configs/real"
        );
        // the barrier graph: producer/consumer counts match the emitted
        // masks exactly (tallied by construction; re-verified here)
        let var_data = elf.find("task.dpu.variant.0.0").unwrap().data.clone();
        let mut posts = vec![0u16; n_barriers];
        let mut waits = vec![0u16; n_barriers];
        for v in 0..176 {
            let base = align_up(224 * v, 64);
            let d = &var_data[base..base + 224];
            let wl = u128::from_le_bytes(d[32..48].try_into().unwrap());
            let pl = u128::from_le_bytes(d[48..64].try_into().unwrap());
            for bit in 0..96 {
                if pl & (1u128 << bit) != 0 {
                    posts[bit] += 1;
                }
                if wl & (1u128 << bit) != 0 {
                    waits[bit] += 1;
                }
            }
        }
        for i in 0..29 {
            let d = &elf.find("task.shave.invocation.0.0").unwrap().data[i * 96..(i + 1) * 96];
            let wl = u128::from(u64::from_le_bytes(d[40..48].try_into().unwrap()))
                | (u128::from(u64::from_le_bytes(d[32..40].try_into().unwrap())) << 64);
            let pl = u128::from(u64::from_le_bytes(d[56..64].try_into().unwrap()))
                | (u128::from(u64::from_le_bytes(d[48..56].try_into().unwrap())) << 64);
            for bit in 0..96 {
                if pl & (1u128 << bit) != 0 {
                    posts[bit] += 1;
                }
                if wl & (1u128 << bit) != 0 {
                    waits[bit] += 1;
                }
            }
        }
        for list in ["task.dma.0.0", "task.dma.0.1"] {
            let data = &elf.find(list).unwrap().data;
            for i in 0..data.len() / 224 {
                let d = &data[i * 224..(i + 1) * 224];
                let pl = u64::from_le_bytes(d[64..72].try_into().unwrap()) as u128
                    | ((u64::from_le_bytes(d[80..88].try_into().unwrap()) as u128) << 64);
                let cl = u64::from_le_bytes(d[72..80].try_into().unwrap()) as u128
                    | ((u64::from_le_bytes(d[88..96].try_into().unwrap()) as u128) << 64);
                for bit in 0..96 {
                    if pl & (1u128 << bit) != 0 {
                        posts[bit] += 1;
                    }
                    if cl & (1u128 << bit) != 0 {
                        waits[bit] += 1;
                    }
                }
            }
        }
        // With reuse active the masks address REAL ids, so a per-virtual
        // count check is not statically decodable — verify the CONSERVED
        // totals instead: every (task, real-bit) post/wait incidence is
        // counted by exactly ONE virtual config.
        let tot_prod: u32 = (0..n_barriers)
            .map(|b| u16::from_le_bytes(mb[b * 24 + 4..b * 24 + 6].try_into().unwrap()) as u32)
            .sum();
        let tot_cons: u32 = (0..n_barriers)
            .map(|b| u16::from_le_bytes(mb[b * 24 + 6..b * 24 + 8].try_into().unwrap()) as u32)
            .sum();
        let mask_prod: u32 = posts.iter().map(|&c| c as u32).sum();
        let mask_cons: u32 = waits.iter().map(|&c| c as u32).sum();
        assert_eq!(mask_prod, tot_prod, "total producer incidences");
        assert_eq!(mask_cons, tot_cons, "total consumer incidences");
        // every mask bit is a legal real id (< 96): the tallies above
        // only count bits < 96 by construction (phys map) — re-verify
        // no task mask sets a bit >= 96
        for list in ["task.dma.0.0", "task.dma.0.1"] {
            let data = &elf.find(list).unwrap().data;
            for i in 0..data.len() / 224 {
                let d = &data[i * 224..(i + 1) * 224];
                // the HI words carry reals 64..95 — bits above 31 would
                // exceed the 96-id pool
                for off in [80usize, 88] {
                    let w = u64::from_le_bytes(d[off..off + 8].try_into().unwrap());
                    assert_eq!(w >> 32, 0, "dma {i} word {off} exceeds the 96-id pool");
                }
            }
        }
    }

    #[test]
    fn dump_layer_blob_tmp() {
        let blob = build_layer_blob(&QwenLayerSpec::scaled(), 1);
        // temp_dir, not a hardcoded /tmp/opencode (OpenOptions/write do
        // not create parent dirs; the first CI run 52541065167 failed
        // this on the runner for lack of that session-local directory).
        let path = std::env::temp_dir().join("zeolite-layer-new.blob");
        std::fs::write(path, &blob).unwrap();
    }

    #[test]
    fn layer_salt_contracts() {
        // STAGE 16 — the per-layer weight salt: salt 0 is the identity
        // (the single-layer emitters bit-unchanged), salt != 0 gives
        // DISTINCT weights that keep every algebraic contract.
        let mut s0 = QwenLayerSpec::scaled();
        s0.salt = 0;
        let mut s1 = QwenLayerSpec::scaled();
        s1.salt = 1;
        let h = s0.hidden();
        // (a) the defaults are unsalted
        assert_eq!(QwenLayerSpec::scaled().salt, 0);
        assert_eq!(QwenLayerSpec::full_width().salt, 0);
        // (b) the weights differ across layers (some entry flips)
        assert!(
            (0..h * h).any(|i| layer_wq(&s0, i / h, i % h) != layer_wq(&s1, i / h, i % h)),
            "salted Wq must differ from salt-0 Wq"
        );
        // (c) Wq/Wk: signed permutations — each row exactly one nonzero
        // in {+-1}, and Wq's head-h block EQUALS Wk's group block (the
        // diagonal-dominance contract is salt-invariant)
        for spec in [&s0, &s1] {
            let hd = spec.head_dim;
            for n in 0..spec.kv_width() {
                let row: Vec<f32> = (0..h).map(|k| layer_wk(spec, n, k)).collect();
                assert_eq!(
                    row.iter().filter(|&&v| v != 0.0).count(),
                    1,
                    "Wk row {n} must be a signed permutation"
                );
                assert_eq!(row.iter().sum::<f32>().abs(), 1.0);
                let g = n / hd;
                let r = n % hd;
                let head = g * spec.heads_per_group(); // first Q head of the group
                let q_row: Vec<f32> = (0..h).map(|k| layer_wq(spec, head * hd + r, k)).collect();
                assert_eq!(row, q_row, "Wk group block == Wq head block (salted)");
            }
            // (d) Wup: <= 8 integer nonzeros per row
            for n in 0..spec.intermediate {
                let row: Vec<f32> = (0..h).map(|k| layer_wup(spec, n, k)).collect();
                assert!(row.iter().filter(|&&v| v != 0.0).count() <= 8);
                assert!(row.iter().all(|v| v.fract() == 0.0 && v.abs() <= 8.0));
            }
            // (e) Wdown: the one-hot dyadic class — exactly one nonzero
            // per row, a multiple of 1/256
            for n in 0..h {
                let row: Vec<f32> = (0..spec.intermediate)
                    .map(|k| layer_wdown(spec, n, k))
                    .collect();
                assert_eq!(row.iter().filter(|&&v| v != 0.0).count(), 1);
                let hot = row.iter().copied().find(|&v| v != 0.0).unwrap();
                assert!((hot * 256.0).fract() == 0.0 && hot.abs() <= 8.0 / 256.0);
            }
        }
    }

    #[test]
    fn layer_blob_salt_structure() {
        // the blob STRUCTURE is salt-invariant (same task/barrier/
        // descriptor counts; only the constant weight bytes differ)
        let mut s0 = QwenLayerSpec::scaled();
        s0.salt = 0;
        let mut s7 = QwenLayerSpec::scaled();
        s7.salt = 7;
        let b0 = build_layer_blob(&s0, 1);
        let b7 = build_layer_blob(&s7, 1);
        assert_ne!(b0, b7, "salted blob bytes must differ");
        let e0 = crate::elf::ElfFile::parse(&b0).unwrap();
        let e7 = crate::elf::ElfFile::parse(&b7).unwrap();
        for sec in [
            "task.dpu.invariant.0.0",
            "task.dpu.variant.0.0",
            "task.shave.invocation.0.0",
            "task.dma.0.0",
            "task.dma.0.1",
            "program.managedBarrier",
            "program.workItem",
        ] {
            assert_eq!(
                e0.find(sec).unwrap().data.len(),
                e7.find(sec).unwrap().data.len(),
                "section {sec} must be salt-invariant"
            );
        }
    }

    #[test]
    fn layer_reference_chain() {
        // STAGE 16 — the CHAINED reference: layer 1's res2 feeds layer
        // 2's token; each layer maintains its OWN window. Random
        // fractional inputs (the expf-pin gate class, strict off).
        let mut s0 = QwenLayerSpec::scaled();
        s0.salt = 0;
        let mut s1 = QwenLayerSpec::scaled();
        s1.salt = 1;
        let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
        let x: Vec<u16> = (0..s0.hidden())
            .map(|i| to_f16(0.5 + (i % 7) as f32 * 0.25))
            .collect();
        let mut kv0 = vec![0u16; s0.kv_elems()];
        let mut kv1 = vec![0u16; s1.kv_elems()];
        let cos = layer_cos_row(&s0, 0);
        let sin = layer_sin_row(&s0, 0);
        let mask = layer_mask_rows(&s0, 0, 1);
        let out0 = layer_reference_chunk(
            &s0,
            0,
            1,
            &[x.clone()],
            &mut kv0,
            &[cos.clone()],
            &[sin.clone()],
            &mask,
            false,
        );
        let out1 = layer_reference_chunk(
            &s1,
            0,
            1,
            &[out0.1.clone()],
            &mut kv1,
            &[cos],
            &[sin],
            &mask,
            false,
        );
        // the two layers computed different transforms on their own
        // inputs; the chain output differs from layer 1's
        assert_ne!(out0.1, out1.1, "salted layers must transform differently");
        assert_ne!(out0.1, out1.1.clone());
        // each window carries its own layer's K/V rows (the salts
        // differ, so at least some rows must differ)
        assert_ne!(kv0, kv1, "per-layer windows are independent");
        assert!(out1.1.iter().zip(out0.1.iter()).any(|(a, b)| a != b));
    }
}
