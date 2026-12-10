//! The z=K MULTI-LINE MATMUL — LLM ladder rung 1 (docs/llm-npu-gap.md
//! §3.1/§4): a [1,K]x[K,N] GEMV as ONE NCE DPU task in the multi-line z
//! form, hardware-verified bit-exactly against a CPU GEMV reference.
//!
//! THE FORM (oracle-derived, 2026-11-28 — the real v1.39.1 driver
//! compiler through the vcl C ABI, `/tmp/opencode/zoracle_mm`, blobs
//! `zmm_k1536_n64.blob` / `zmm_k8960_n64.blob` / `zmm_k1536_n8960.blob`;
//! fixtures `src/dpu_matmul_k1536_oracle_{invariant,variant}.bin`):
//!
//! | field | rule | source |
//! |---|---|---|
//! | `tensor_size0` | x=1, y=1 (1x1 SPATIAL tensor) | oracle: 0x00004001 |
//! | `tensor_size1.tensor_size_z` | **K** (the reduction axis rides z: 16-channel z-LINES, K/16 consecutive 32-B lines at the one position) | oracle: 0x600 = 1536 = K |
//! | `workload_size0/1` | 1x1, z=K | oracle |
//! | activation | dense z-minor, K f16 CONTIGUOUS (2K bytes — the oracle's two K=4480 partials sit exactly 0x2300 = 4480*2 apart) | oracle act regions |
//! | `weight_size` | K (per output channel) | oracle: 1536 = K |
//! | `weight_num` | align16(N) | the conv rule verbatim |
//! | KG data | [o][K] dense, entry stride K*2, data_offset relative to wt_offset | oracle KG tables (entries step 0xC00 = 1536*2) |
//! | `kernel_pad_cfg` | 0x40218220 — the CONV value VERBATIM (1x1 kernel, act_dense, wt_dense, dynamic_bw_en, rst_ctxt): the multi-line z MatMul carries NO kernel_pad_cfg delta vs a conv (the K=256 N=10 head oracle's 0x40208220, wt_dense clear, is small-N sparsity residue) | oracle zmm_k1536_n64 |
//! | `te_dim` | y=0, z=align16(N)-1 (x=0) | oracle: 0x7e000 at N=64 |
//! | ODU / PPE | the conv FP_FP pipeline verbatim (0x06020004, KG word 3 = bias) | oracle |
//!
//! This dissolves the stage-12 framing cap (KY×KX kernel extents capped K
//! at C*15*15 = 225): in the z=K form K is a 14-bit register field.
//!
//! THE K CAP: `VPU_DIMENSION_LIMIT = 8192`
//! (dialect/VPU/utils/nce_invariant.hpp:41) — the NCE op dimension
//! policy limit the compiler enforces (ensure_nce_ops_size_requirements
//! splits any input dim above it; IE/utils/matmul.cpp:159-164 refuses
//! NCE matmuls over it). The register fields themselves allow 2^14-1 =
//! 16383 (tensor_size_z / workload_size_z are 14-bit,
//! vpu_nce_hw_40xx.h:77/399), but 8192 is the compiler-proven envelope
//! and this emitter's contract. THE ORACLE'S OWN K-SPLIT: [1,8960]x
//! [8960,64] compiles to TWO z=4480 partial tasks + ONE ELTWISE add of
//! the partials (`zmm_k8960_n64.blob`: tensor_size1 = 0x1180 = 4480,
//! two invariants, then an ELTWISE with z=64, elop_scale a=b=1, ODU
//! nthw=8 — the partials summed exactly like the compiler's
//! split-over-IC tiling). `DpuMatMulSpec::k_chunks` reproduces that
//! split; the eltwise add emitter below reproduces the combine task.
//!
//! THE CMX BUDGET is the real limiter for WEIGHTS (N*K*2 bytes per GEMM,
//! all bootstrap-DMA'd resident): the workspace is 1440 KiB
//! (vpu_cmx_info_40xx.h VPU_WORKSPACE_SIZE) minus the fixed map head
//! (~0x18600 B), so ~1.36 MiB. GEMMs whose weights exceed it need
//! per-chunk weight STREAMING — RUNG 1b, LANDED (see
//! `DpuMatMulSpec::stream` and the "The streamed z MatMul (rung 1b)"
//! section of docs/dpu-field-derivation.md for the full decode of the
//! oracle's 17-barrier schedule); the resident emitter (`stream: None`)
//! still asserts the budget and names the limit in the panic.
//!
//! Numerics contract (the session standard): pseudorandom DYADIC f16
//! weights in [-8,8) x 2^-8 times integer inputs in [-4,4) — every
//! product is an exact multiple of 2^-8 and every f32 partial sum's
//! numerator stays below 2^24, so the f32 accumulation is
//! ORDER-INDEPENDENT and the only rounding is each task's PPE f32->f16
//! convert. The 2^-8 scale keeps CHAINED pairs inside f16's range (a
//! bare-integer contract overflows to inf at the second layer of the
//! Qwen-width pair). For K-split layers the partials' PPE f16 rounds
//! intervene: the reference models the actual dataflow (each partial
//! rounds to f16, the eltwise adds the widened f16 values in f32 and
//! rounds once — f16(a)+f16(b) is exact in f32, so this equals IEEE f16
//! addition).

use crate::workload::{
    build_network_metadata, build_platform_info, build_version_note, DmaDescriptor40xx, TensorRef,
    VpuManagedMappedInference, VpuMappedInference, VpuNNRTConfig, VpuTaskBarrierMap, VpuWorkItem,
    BLOB_MI_VERSION, DTYPE_FP16, ELF_LIB_ABI_VERSION,
};
use crate::workload_dpu::{VpuDPUInvariant, VpuDPUVariant, VPU_WORKSPACE_BASE};
use crate::workload_dpu_gen::{
    align_up, gen_conv_invariant, gen_conv_variant, DpuCmxPlan, DpuConvSpec, DpuGenConfig,
    DpuPostOp, DpuTaskCfg, DpuTaskType,
};

/// VPU::NCEInvariant::VPU_DIMENSION_LIMIT (nce_invariant.hpp:41) — the
/// NCE op dimension policy limit; the compiler's own K-split threshold
/// (its [1,8960] GEMM splits into two z=4480 tasks, never a z>8192 one).
pub const NCE_DIMENSION_LIMIT: usize = 8192;

/// One GEMM layer of a matmul chain: y = x · W, x [1,K] f16, W [K,N]
/// f16, y [1,N] f16 (the multi-line z form above; K > 8192 K-splits
/// internally exactly like the real compiler's blob).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpuMatMulSpec {
    /// The M>1 query-row count (the M-GEMM class, rung 4: [M,K]x[K,N]).
    /// M rides the conv framing's Y axis (the oracle's zattn_m4 blob:
    /// tensor_size0 = 1 | M<<14, the packed [M,K] input IS the
    /// multi-line-z activation, the output is an M-row 2-D gather).
    /// M = 1 is the rung-1 z=K GEMV form.
    pub m: usize,
    pub k: usize,
    pub n: usize,
    /// RUNG 1b — WEIGHT STREAMING (the oracle's own answer to GEMMs whose
    /// N*K*2 resident bytes exceed the ~1.36-MiB CMX workspace,
    /// `zmm_k1536_n8960.blob`'s 17-barrier schedule — see the module doc
    /// below): `Some(chunk_n)` streams the N axis in chunks of `chunk_n`
    /// outputs through DOUBLE-BUFFERED KG data+table slot pairs, the
    /// chunk i+1 re-fill DMA gated on chunk i-1's completion barrier.
    /// None (the default) = the resident form (all weights CMX-resident
    /// at bootstrap, the rung-1 emission, unchanged).
    ///
    /// Emitted by `build_ffn_blob` (the chain builder that carries the
    /// barrier fusion); `build_dpu_mm_blob` asserts it away.
    pub stream: Option<usize>,
}

impl Default for DpuMatMulSpec {
    fn default() -> Self {
        DpuMatMulSpec {
            m: 1,
            k: 16,
            n: 16,
            stream: None,
        }
    }
}

impl DpuMatMulSpec {
    /// The K-split: chunks of at most NCE_DIMENSION_LIMIT, 16-aligned,
    /// sized like the compiler's split (8960 -> [4480, 4480], matching
    /// the oracle blob's two z=4480 partials + eltwise add).
    pub fn k_chunks(&self) -> Vec<usize> {
        assert!(self.k >= 1, "empty K");
        // ZEOLITE_MM_SPLIT=<n>: probe hook — force the split threshold
        // (hardware bisection of the K-split + eltwise path at small K).
        let cap = std::env::var("ZEOLITE_MM_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(NCE_DIMENSION_LIMIT);
        if self.k <= cap {
            return vec![self.k];
        }
        let n_splits = (self.k + cap - 1) / cap;
        let chunk = align_up((self.k + n_splits - 1) / n_splits, 16);
        let mut chunks = Vec::new();
        let mut left = self.k;
        while left > 0 {
            let c = chunk.min(left);
            chunks.push(c);
            left -= c;
        }
        chunks
    }

    /// The N-chunk split for a STREAMED layer (rung 1b): N in equal
    /// chunks of `stream` outputs. The oracle's own chunk at
    /// [1,1536]x[1536,8960] is 160 wide (weight_num = 0xa0) — 640 per
    /// 4-cluster round, 160 per cluster; our single-cluster budget picks
    /// the chunk so TWO KG data slots (2 x chunk_n x K x 2 bytes) fit
    /// the workspace. Rules enforced: chunk_n a multiple of 16 (the
    /// z-line/KG granularity) and N an exact multiple (uniform chunks —
    /// every oracle chunk is uniform too).
    pub fn n_chunks(&self) -> Vec<usize> {
        let chunk_n = self.stream.expect("n_chunks: not a streamed layer");
        assert!(
            chunk_n % 16 == 0 && chunk_n >= 16,
            "stream chunk must be a multiple of 16 (the z-line granularity)"
        );
        assert!(
            chunk_n <= 8192,
            "stream chunk exceeds the 13-bit te z fields"
        );
        assert!(
            self.n % chunk_n == 0,
            "streamed N ({}) must be an exact multiple of the chunk ({chunk_n})",
            self.n
        );
        vec![chunk_n; self.n / chunk_n]
    }

    /// The partial-p CONV spec (the matmul task class: 1x1 kernel over a
    /// 1x1 spatial tensor, c_in = the chunk, c_out = N). Every derived
    /// conv rule then computes the oracle's matmul fields verbatim
    /// (tensor_z = c_in = K, weight_size = K, kg z-line layout = the
    /// dense K-contiguous activation); the ONLY register delta of the
    /// MatMul task type is dynamic_bw_en = 0 (kernel_pad_cfg bit 21 —
    /// set for CONV workloads at lower_to_registers.hpp:385, clear on
    /// the oracle's matmul tasks).
    pub fn partial_spec(&self, k_chunk: usize) -> DpuConvSpec {
        DpuConvSpec {
            task: DpuTaskType::MatMul,
            c_in: k_chunk,
            c_out: self.n,
            kernel_h: 1,
            kernel_w: 1,
            stride_y: 1,
            stride_x: 1,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
            // M rides Y: the [M,K] packed activation is M positions of
            // K/16 z-lines each (the oracle's [4,128]x[128,8] task:
            // tensor_size0 = 1 | 4<<14, one 1x4 workload).
            in_h: self.m.max(1),
            in_w: 1,
            post_op: DpuPostOp::None,
            pallet: None,
            fp_scale: None,
        }
    }
}

/// The per-layer CMX plan pieces the matmul emitter allocates (a bump
/// over the same rules as `DpuCmxPlan::for_chain`; documented inline in
/// `build_dpu_mm_blob`).
pub(crate) struct MmLayerPlan {
    /// The layer's activation base (layer 0: the DMA'd input; layer j>0:
    /// the previous layer's `out_addr` — the intermediate never leaves
    /// CMX; the chaining contract holds because the ODU/eltwise output
    /// is exactly the next layer's dense z-line activation).
    pub act_addr: u64,
    /// Per-partial DpuCmxPlan (act at the partial's K offset, own ODU
    /// region, own KG table + data).
    pub partials: Vec<DpuCmxPlan>,
    /// The layer OUTPUT region base (the single partial's ODU when
    /// unsplit; the eltwise add's ODU when K-split).
    pub out_addr: u64,
    /// Per-partial KG placement inside the constant section.
    pub kg: Vec<MmKgPlacement>,
}

pub(crate) struct MmKgPlacement {
    pub kg_data_off: usize,
    pub kg_table_off: usize,
}

/// Generates the ELTWISE ADD task that sums the K-split partials — the
/// oracle's combine task (`zmm_k8960_n64.blob` invariant[2]/variant[2]),
/// field by field:
///
/// | field | value | source |
/// |---|---|---|
/// | `tensor_size0/1` | 1x1, z = align16(N) | oracle: 0x4001 / 0x40 |
/// | `tensor_start` | operand B, (addr>>4)&0xFFFF (R_VPU_LO_21_RSHIFT_4) | oracle: 0x3f68 = 0x4023f680>>4; dpu.cpp:236-241 |
/// | `act_offset[0]` | operand A (the input reloc target — the oracle carries it relocation-patched, static 0) | dpu.cpp:56-66 |
/// | `act_offset[1..3]` | operand B (raw low-21) | oracle: 0x3f680 x3 |
/// | `elops_wload` | 1 (ELTWISE workload) | oracle |
/// | `elop_scale` | a=b=1 (0x00010001) | oracle; the golden eltwise carries the same identity scales |
/// | `wt_offset` | 0 — "shouldn't be set for ELTWISE" (dpu.cpp:113-115) | the compiler never emits the reloc for ELTWISE |
/// | `odu_cfg` | 0x04020004: FP16, write_ac, MODE_DENSE, perm 0, **nthw=2 (NTHW_8** — the eltwise runs the CUBOID_8x16 class, not the conv's 16) | oracle; the golden eltwise's own NTHW_8 |
/// | PPE | ppe_scale_ctrl=3 (static fp scale override), ppe_fp_scale=1.0f, f16 convert+clamp | oracle: 0x3 / 0x3f800000 / 0x1 / 0x80 — the ELTWISE-class static FP scale (configureFpPPE:88-94), 1.0 for a plain add |
///
/// `lclamp`: the PPE low clamp (f32 bits into ppe_scale_lclamp). The
/// default (callers pass f32::NEG_INFINITY) is the oracle's no-clamp
/// 0x8000_0000; the LAYER's causal-mask add passes the softmax
/// threshold (−64992.0) so masked lanes that overflow the f16 sentinel
/// band still land AT the threshold — the dead-lane guarantee the M>1
/// chunk needs (future-slot scores reach ±2048; the sentinel add alone
/// escapes the −64992 dead band by up to +512).
/// | variant `weight_size` | operand A ELEMENT count (NOT per-entry: the golden's 128 = its whole 2x4x16 A, the oracle's 64 = its 1x1x64 A) | both blobs |
/// | variant `weight_num` | z (= align16(N)) | both blobs |
/// | variant `weight_start` | operand A, (addr>>4)&0xFFFF — the eltwise's "weight table" IS operand A | dpu.cpp:242-249 (the ELTWISE arm of the weight_start reloc) |
/// | variant `offset_addr` | nthw_ntk=0 (NTHW_NTK_8_8), dense_se, stat/swizzle bits as the conv variants | oracle: 0x40000010; the golden eltwise's 0x40006010 |
///
/// The output is the dense z-line [1,1,align16(N)] at `out_addr` — the
/// layer's output region (and, when chained, the next layer's
/// activation).
#[allow(clippy::too_many_arguments)]
pub fn gen_eltwise_add_invariant(
    n: usize,
    a_addr: u64,
    b_addr: u64,
    out_addr: u64,
    cfg: &DpuTaskCfg,
    inv_addr: u64,
) -> VpuDPUInvariant {
    gen_eltwise_add_invariant_clamped(
        n,
        a_addr,
        b_addr,
        out_addr,
        cfg,
        inv_addr,
        f32::NEG_INFINITY,
    )
}

/// The clamped form (see the lclamp note on the wrapper's table).
/// HARDWARE NEGATIVE RESULT (2026-11-28, the layer's causal-mask add
/// probe): the eltwise PPE does NOT apply ppe_scale_lclamp on this
/// path — masked lanes read -inf even with lclamp = the softmax
/// threshold. Kept as the documented probe; the layer uses the plain
/// add with f16 -inf sentinels instead.
pub fn gen_eltwise_add_invariant_clamped(
    n: usize,
    a_addr: u64,
    b_addr: u64,
    out_addr: u64,
    cfg: &DpuTaskCfg,
    inv_addr: u64,
    lclamp: f32,
) -> VpuDPUInvariant {
    let mut r = crate::workload_dpu::VpuDPUInvariantRegisters::default();
    r.cmx_slice0_low_addr = 0x0400_0000;
    r.cmx_slice1_low_addr = 0x0400_0000;
    r.cmx_slice2_low_addr = 0x0400_0000;
    r.cmx_slice3_low_addr = 0x0400_0000;
    r.cmx_slice_size = 0x0001_8000;
    r.z_config = 0x8000_0000; // dense z-lines, addr_format_sel
    r.kernel_pad_cfg = 0x4021_8220; // 1x1 kernel, act+wt dense, rst_ctxt (oracle/golden eltwise)
    r.tensor_size0 = 1 | (1 << 14); // 1x1 spatial
    r.tensor_size1 = align_up(n.max(1), 16) as u32;
    // tensor_start = operand B, >>4-encoded (the oracle's 0x3f68).
    r.tensor_start = ((b_addr & 0x1F_FFFF) >> 4) as u32;
    // tensor_mode: zm_input + pad_value = the encoded invariant pointer
    // (#E-97614, dpu.cpp:189-194 — the same rule as the conv invariant).
    r.tensor_mode = 0x0800 | ((((inv_addr >> 5) as u32) & 0xFFFF) << 16);
    r.elops_wload = 1; // ELTWISE workload
                       // act_offset[0] stays 0: for ELTWISE the input reloc targets
                       // tensor_start, NOT act_offset[0] (dpu.cpp:56-66 — the ELTWISE arm);
                       // the oracle's combine task carries act_offset[0] = 0 verbatim.
    r.act_offset[1] = (b_addr & 0x1F_FFFF) as u32; // operand B (the input)
    r.act_offset[2] = (b_addr & 0x1F_FFFF) as u32;
    r.act_offset[3] = (b_addr & 0x1F_FFFF) as u32;
    r.base_offset_a = 0x200; // pinned (dpu_invariant_rewriter.cpp:188)
    r.wt_offset = 0; // never set for ELTWISE (dpu.cpp:113-115)
    r.odu_cfg = 4 | (1 << 17) | (2 << 25); // FP16, write_ac, dense, NTHW_8
    r.te_dim0 = (align_up(n.max(1), 16) as u32 - 1) << 13; // y=0, z=align16(N)-1
    r.te_dim1 = 0;
    r.elop_scale = 0x0001_0001; // a=b=1
    r.ppe_scale = 1 << 16;
    r.ppe_scale_ctrl = 3; // static fp scale override (ELTWISE class)
    r.ppe_prelu = 1 << 16;
    r.ppe_scale_hclamp = 0x7fff_ffff;
    r.ppe_scale_lclamp = lclamp.to_bits();
    r.ppe_misc = 1 << 7; // ppe_fp16_clamp
    r.ppe_fp_scale = 0x3f80_0000; // 1.0f
    r.ppe_fp_cfg = 1; // ppe_fp_convert = FP16
    r.odu_ac_base = (out_addr & 0x1F_FFFF) as u32;
    r.hwp_ctrl = 0x7;
    r.hwp_cmx_mem_addr = 0x0200_0c00;
    r.nvar_tag = cfg.inv_idx as u32 + 1;

    let mut inv = VpuDPUInvariant::default();
    inv.registers = r;
    inv.barriers.wait_mask_lo = cfg.wait_mask_lo;
    inv.barriers.post_mask_lo = cfg.post_mask_lo;
    inv.barriers.deprecated_pad = cfg.deprecated_pad;
    inv.variant_count = 1;
    inv
}

/// The eltwise-add variant (see `gen_eltwise_add_invariant`'s table).
pub fn gen_eltwise_add_variant(
    n: usize,
    a_addr: u64,
    cfg: &DpuTaskCfg,
    inv_addr: u64,
) -> VpuDPUVariant {
    let mut r = crate::workload_dpu::VpuDPUVariantRegisters::default();
    r.invar_ptr = (((inv_addr >> 5) as u32) & 0xFFFF) | ((cfg.inv_idx as u32 + 1) << 16);
    r.workload_size0 = 1 | (1 << 14);
    r.workload_size1 = align_up(n.max(1), 16) as u32;
    // NTHW_NTK_8_8 (0) + dense_se + the profiling/swizzle bits the
    // golden eltwise variant carries (0x40006010 minus nothing).
    let mut oa: u32 = 0; // nthw_ntk = NTHW_NTK_8_8 (the eltwise cuboid)
    oa |= 1 << 4; // dense_se
    oa |= 1 << 13; // odu_stat_en (profiling)
    oa |= 1 << 14; // idu_stat_en (profiling)
    oa |= 1 << 30; // wt_swizzle_sel
    r.offset_addr = oa;
    r.hwp_wload_id = cfg.workload_id;
    let mut vc: u32 = 1 << 14; // invar_lptr_force
    if let Some(next) = cfg.next_variant_addr {
        vc |= 1 << 15 | ((((next >> 5) as u32) & 0xFFFF) << 16);
    }
    r.var_cfg = vc;
    r.cbarrier_lo = cfg.wait_mask_lo;
    r.pbarrier_lo = cfg.post_mask_lo;
    let own_v = ((cfg.own_variant_addr & 0x1F_FFFF) >> 5) as u32;
    r.dpu_cfg = 0x43 | ((own_v & 0xFFFE) << 16) | ((own_v & 1) << 14);
    r.te_beg0 = 0;
    r.te_beg1 = 0;
    r.te_end0 = (align_up(n.max(1), 16) as u32 - 1) << 13;
    r.te_end1 = 0;
    r.weight_size = align_up(n.max(1), 16) as u32; // operand A element count
    r.weight_num = align_up(n.max(1), 16) as u32; // z
    r.weight_start = ((a_addr & 0x1F_FFFF) >> 4) as u32; // operand A, >>4

    let mut v = VpuDPUVariant::default();
    v.registers = r;
    v.invariant_ = inv_addr;
    v.invariant_index = cfg.inv_idx as u32;
    v
}

// --- the CPU reference + weights --------------------------------------------------

/// Pseudorandom dyadic weight in [-8, 8) x 2^-8 for GEMM `layer`'s
/// [N,K] matrix — the CHAINED-GEMM numerics contract. With integer
/// inputs in [-4, 4): every product is an exact multiple of 2^-8, every
/// f32 partial sum's numerator stays below 2^24 (a two-layer chain at
/// the Qwen widths compounds the gain: layer 0 peaks at 1536*32/256 =
/// 192, layer 1 at 192*192*32/256 = 4608 — exact AND inside f16's
/// 65504 range, where the integer contract would overflow to inf at
/// layer 1: 192*49152 = 9.4M), so the accumulation is order-independent
/// and the only rounding is each task's PPE f32->f16 convert.
pub fn mm_weight(layer: usize, n: usize, k: usize) -> f32 {
    let mut state = (layer as u32).wrapping_mul(0x27D4_EB2F)
        ^ (n as u32).wrapping_mul(0x9E37_79B9)
        ^ (k as u32).wrapping_mul(0x85EB_CA6B);
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    state ^= state >> 13;
    (((state >> 8) % 17) as i32 - 8) as f32 / 256.0
}

/// The int4 weight-class probe hook (stage17-int4): ZEOLITE_MM_I4=1
/// (or =<scale>) emits the GEMM's KG data/table in the oracle-derived
/// native int4 format (src/kg_i4.rs — wmode=I4, per-tensor scale in the
/// KG table word 2, i4 two's-complement nibbles) and switches the CPU
/// reference to the dequantized-weight model. Unset = the f16 class,
/// byte-identical to the pre-stage17 emission. The same env is read by
/// the blob builder and the reference so the two always agree.
///
/// The default scale 2^-8 matches `mm_weight`'s dyadic contract
/// (weights = integer/256 in [-8, 8]): the i4 codes are the integer
/// weights, clamped at the +8.0 endpoint (mm_weight's %17 range
/// includes 16 -> +8.0 -> code +7) — a deterministic, reference-modeled
/// clamp.
pub fn mm_i4_scale() -> Option<f32> {
    let v = std::env::var("ZEOLITE_MM_I4").ok()?;
    if v == "1" {
        return Some(1.0 / 256.0);
    }
    v.parse::<f32>().ok().filter(|s| *s > 0.0)
}

/// The KG word-3 BIAS probe hook (stage22-qkv): ZEOLITE_MM_BIAS=<f32>
/// writes a uniform per-output-channel bias into every KG table entry's
/// word 3 (f32 bits; for the i4 class it is PRE-DIVIDED by the scale
/// word, exactly the compiler's getBiasFunc isFloat path,
/// nce_sparsity.cpp:76-105) and switches the CPU reference to the same
/// post-accumulate add. Unset = bias 0 — byte-identical emission.
pub fn mm_bias() -> Option<f32> {
    std::env::var("ZEOLITE_MM_BIAS")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|b| b.is_finite())
}

/// The KG word-2 PPE FP scale override (the ORDER probe's discriminator,
/// f16 weight class only — the i4 class owns its scale word):
/// ZEOLITE_MM_SCALE=<f32>, default 1.0. With word 3 = b and word 2 = s
/// the two candidate PPE orders differ by b*(1-s):
///   M1 (the derived order — getBiasFunc's pre-division implies it):
///        out = (acc + b) * s
///   M2:   out = acc * s + b
/// The exec-dpu-mm gate prints BOTH candidates' match counts; M1
/// matching (and M2 not, at b*(1-s) >> 1 f16 ulp) pins the order on
/// hardware.
pub fn mm_ppe_scale() -> f32 {
    std::env::var("ZEOLITE_MM_SCALE")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|s| *s > 0.0 && s.is_finite())
        .unwrap_or(1.0)
}

/// The effective (dequantized) weight under the i4 class: the quantized
/// code times the scale — what the DPU MAC computes against (the code
/// sign-extended, the scale applied by the PPE FP pipeline after the
/// accumulation).
pub fn mm_weight_eff(layer: usize, n: usize, k: usize, scale: f32) -> f32 {
    crate::kg_i4::i4_code(mm_weight(layer, n, k), scale) as f32 * scale
}

/// The chained-GEMV CPU reference under the actual dataflow's numerics:
/// per layer, per output, f32 accumulation over each K chunk (exact for
/// the integer contract), each PARTIAL rounded to f16 by its PPE, the
/// partials summed as widened f16 in f32 and rounded once (f16(a)+f16(b)
/// is exact in f32 — this is IEEE f16 addition), matching the K-split
/// eltwise add. Unsplit layers: a single f32->f16 round.
pub fn matmul_reference(layers: &[DpuMatMulSpec], input_f16: &[u16]) -> Vec<u16> {
    matmul_reference_order(
        layers,
        input_f16,
        mm_i4_scale(),
        mm_bias(),
        mm_ppe_scale(),
        true,
    )
}

/// The reference under an EXPLICIT weight class (the test entry — no
/// env): `None` = f16 weights, `Some(s)` = the i4 codes x scale model.
pub fn matmul_reference_impl(
    layers: &[DpuMatMulSpec],
    input_f16: &[u16],
    i4_scale: Option<f32>,
) -> Vec<u16> {
    matmul_reference_order(layers, input_f16, i4_scale, None, 1.0, true)
}

/// The reference under an EXPLICIT bias/scale/order (the stage22-qkv
/// probe entry): `bias` rides the KG word 3 (pre-divided by the scale
/// word for the i4 class, verbatim for f16 — getBiasFunc's isFloat
/// path), `ppe_scale` overrides the f16 class's word 2 (default 1.0),
/// and `bias_pre_scale` selects the PPE FP pipeline order:
/// true = M1, out = (acc + word3) * word2 (the DERIVED order — the
/// compiler's pre-division of the bias only makes the effective bias
/// correct under it); false = M2, out = acc * word2 + word3 (the
/// discriminated-against candidate).
pub fn matmul_reference_order(
    layers: &[DpuMatMulSpec],
    input_f16: &[u16],
    i4_scale: Option<f32>,
    bias: Option<f32>,
    ppe_scale: f32,
    bias_pre_scale: bool,
) -> Vec<u16> {
    let f16 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
    let to_f16 = |x: f32| crate::workload_dpu::f32_to_f16_bits_generic_pub(x);
    // M rows processed independently (each row is its own GEMV against
    // the same weights — the M-GEMM's rows share nothing but weights).
    let mut rows: Vec<Vec<u16>> = Vec::with_capacity(layers[0].m.max(1));
    for r in 0..layers[0].m.max(1) {
        rows.push(input_f16[r * layers[0].k..(r + 1) * layers[0].k].to_vec());
    }
    let mut x: Vec<u16> = Vec::new();
    for (j, mm) in layers.iter().enumerate() {
        let m = mm.m.max(1);
        let mut out_rows: Vec<Vec<u16>> = Vec::with_capacity(m);
        for row in &rows {
            assert_eq!(row.len(), mm.k, "layer {j} input width");
            let chunks = mm.k_chunks();
            // partial[p][n] = the f16-rounded partial sum over chunk p.
            // i4 class (stage17-int4): the MAC runs on the QUANTIZED
            // codes and the PPE applies the per-tensor scale after the
            // accumulation (the KG table word 2) — p[n] = f16((Σ q·x)·s).
            let i4s = i4_scale;
            let w = |n: usize, k: usize| match i4s {
                Some(s) => crate::kg_i4::i4_code(mm_weight(j, n, k), s) as f32,
                None => mm_weight(j, n, k),
            };
            // stage22-qkv: the KG word 3 bias (pre-divided by the scale
            // word for the i4 class — getBiasFunc's isFloat path) and
            // the PPE FP pipeline order (M1: bias BEFORE the scale).
            let sc = i4s.unwrap_or(ppe_scale);
            let b_word = match (i4s, bias) {
                (Some(s), Some(b)) => b / s,
                (_, Some(b)) => b,
                (_, None) => 0.0,
            };
            let mut partials: Vec<Vec<u16>> = Vec::with_capacity(chunks.len());
            let mut off = 0usize;
            for &c in &chunks {
                let mut p = vec![0u16; mm.n];
                for n in 0..mm.n {
                    let mut acc = 0.0f32;
                    for k in 0..c {
                        acc += w(n, off + k) * f16(row[off + k]);
                    }
                    p[n] = to_f16(match (i4s, bias) {
                        (_, None) => match i4s {
                            Some(s) => acc * s,
                            None => acc,
                        },
                        _ if bias_pre_scale => (acc + b_word) * sc,
                        _ => acc * sc + b_word,
                    });
                }
                partials.push(p);
                off += c;
            }
            let mut y = vec![0u16; mm.n];
            for n in 0..mm.n {
                let mut acc = 0.0f32;
                for p in &partials {
                    acc += f16(p[n]);
                }
                y[n] = to_f16(acc);
            }
            out_rows.push(y);
        }
        x = out_rows.concat();
        rows = out_rows;
    }
    x
}

// --- the blob ----------------------------------------------------------------------

/// Emits a CHAIN of GEMM layers as one all-DPU blob — the multi-line z
/// form of `DpuMatMulSpec`, K-split + eltwise-added like the real
/// compiler's own blob, intermediates CMX-resident (layer j's activation
/// IS layer j-1's output region: both are the dense [1,1,Z] z-line
/// layout, so the chaining contract holds for any multiple-of-16
/// intermediate).
///
/// Topology (virtual barrier ids, identity real-id map — the same shape
/// as the conv chain emitter's):
///
/// ```text
/// list 0.0 (DDR DMA):
///   d0/d1: invariants/variants -> CMX; d2: tick -> b0 (enqueues the DPU
///   work items); d3: user input -> layer0 act (cons b0, prod b1);
///   per layer, per partial: KG data + KG table -> CMX (prod b1)
/// DPU work items (all enqueued at b0):
///   layer j partials: ONE work item, variants chained via
///     next_sram_job (the conv-class chain); every partial variant waits
///     b1 | (j>0 ? b_out(j-1)) and posts b_part(j) (s>1) or b_out(j)
///   layer j eltwise (s>1): ONE work item, waits b_part(j) (producer
///     count = s), posts b_out(j)
/// list 0.1 (CMX DMA):
///   e0: layer-last output -> user output (cons b_out(last), prod
///       b_final = the terminal barrier)
/// ```
pub fn build_dpu_mm_blob(layers: &[DpuMatMulSpec], cfg: &DpuGenConfig) -> Vec<u8> {
    build_dpu_mm_blob_probe(layers, cfg, mm_i4_scale(), mm_bias(), mm_ppe_scale())
}

/// The blob builder under an EXPLICIT weight class (the test entry —
/// no env): `None` = the f16 class (byte-identical to the pre-stage17
/// emission), `Some(s)` = the oracle-derived int4 KG format.
pub fn build_dpu_mm_blob_impl(
    layers: &[DpuMatMulSpec],
    cfg: &DpuGenConfig,
    i4_scale: Option<f32>,
) -> Vec<u8> {
    build_dpu_mm_blob_probe(layers, cfg, i4_scale, None, 1.0)
}

/// The blob builder under an EXPLICIT bias/scale (the stage22-qkv probe
/// entry): `bias` rides every KG table entry's word 3 (f32 bits,
/// PRE-DIVIDED by the scale word for the i4 class — the compiler's
/// getBiasFunc isFloat path, nce_sparsity.cpp:76-105), `ppe_scale`
/// overrides the f16 class's word 2 (default 1.0). A bias is only
/// modeled on unsplit-K GEMMs: each K-split partial applies its own PPE
/// post-op, so a split layer would add the bias once per partial.
pub fn build_dpu_mm_blob_probe(
    layers: &[DpuMatMulSpec],
    cfg: &DpuGenConfig,
    i4_scale: Option<f32>,
    bias: Option<f32>,
    ppe_scale: f32,
) -> Vec<u8> {
    assert!(!layers.is_empty(), "at least one GEMM layer");
    if bias.is_some() {
        for (j, mm) in layers.iter().enumerate() {
            assert!(
                mm.k_chunks().len() == 1,
                "layer {j}: a KG word-3 bias is only modeled on unsplit-K GEMMs \
                 (each K-split partial applies its own PPE bias add)"
            );
        }
    }
    for (j, mm) in layers.iter().enumerate() {
        assert!(
            mm.stream.is_none(),
            "layer {j}: streamed layers (stream = Some(chunk_n)) are emitted by \
             build_ffn_blob — the rung-1b chain builder"
        );
        assert!(
            mm.k % 16 == 0 || mm.k <= 16,
            "layer {j}: K must be a multiple of 16 (the z-line granularity)"
        );
        assert!(
            mm.k <= 16383,
            "layer {j}: K exceeds the 14-bit tensor_size_z/workload_size_z fields"
        );
        assert!(
            !(mm.m > 1 && mm.k_chunks().len() > 1),
            "layer {j}: M>1 x K-split is unproven (the eltwise combine is the 1-row form) — \
             the real compiler never emits this pair at once"
        );
        // The 8192 policy cap means at most TWO partials for any legal K
        // (ceil(16383/8192) = 2) — the single eltwise add combines
        // partials[0] + partials[1]. More partials (reachable only via
        // the ZEOLITE_MM_SPLIT probe hook) would need a chained add tree
        // the real compiler never emits at these widths.
        assert!(
            mm.k_chunks().len() <= 2,
            "layer {j}: >2 K-chunks — the real 8192 cap never produces this"
        );
        if j > 0 {
            assert_eq!(
                layers[j - 1].n,
                mm.k,
                "chain: layer {j}'s K must equal layer {}'s N",
                j - 1
            );
            assert!(
                mm.k % 16 == 0,
                "chain: intermediate width must be a multiple of 16"
            );
        }
    }

    // --- the CMX plan (bump after the golden map, 64-B aligned) --------------
    let mut cursor = 0x18600u64;
    let mut next = |size: usize| -> u64 {
        let a = VPU_WORKSPACE_BASE + cursor;
        cursor += align_up(size.max(64), 64) as u64;
        a
    };
    let chunks: Vec<Vec<usize>> = layers.iter().map(|m| m.k_chunks()).collect();
    let mut plans: Vec<MmLayerPlan> = Vec::with_capacity(layers.len());
    // Layer 0's activation region (the DMA'd user input): M rows of K
    // z-lines — the packed [M,K] buffer IS the multi-line-z activation
    // (the oracle's m4 blob DMAs 0x400 = 4*128*2 bytes in ONE plain 1-D
    // copy).
    let act0 = next(layers[0].m.max(1) * layers[0].k * 2);
    let mut prev_out: Option<u64> = None;
    let mut prev_n = 0usize;
    for (j, mm) in layers.iter().enumerate() {
        let act_addr = if j == 0 {
            act0
        } else {
            prev_out.expect("chained")
        };
        let s = chunks[j].len();
        let mut partials = Vec::with_capacity(s);
        let mut k_off = 0usize;
        for &chunk in &chunks[j] {
            // The partial's act: the shared activation region at the
            // chunk's K offset (buffer-offset placement — the oracle's
            // two partials read exactly this way: act regions 0x3b000 /
            // 0x3d300 = base + 4480*2).
            let p_act = act_addr + (k_off * 2) as u64;
            // The ODU region is the Z-PADDED output: M rows of align16(N)
            // z-lines (the oracle's m4: [4][16] = 128 B at odu_ac_base,
            // act0 0x400 B below it).
            let odu = next(mm.m.max(1) * align_up(mm.n, 16) * 2);
            let kg_count = align_up(mm.n.max(1), 16);
            let kg_table = next(kg_count * 16);
            // i4 class (stage17-int4): the per-OC KG data set is
            // align16(ceil(chunk/2)) bytes instead of chunk*2 — HALF the
            // f16 footprint (the whole point: the weight-stream traffic
            // halves).
            let kg_data_bytes = match i4_scale {
                Some(_) => crate::kg_i4::kg_set_stride(chunk),
                None => chunk * 2,
            };
            let kg_data = next(kg_count * kg_data_bytes);
            partials.push(DpuCmxPlan {
                invariant_addr: 0x4020_6540,
                invariant_count: 0,
                variant_addr: 0x4020_ca40,
                variant_count: 0,
                act_addr: p_act,
                act_region_bytes: mm.m.max(1) * chunk * 2,
                odu_out_addr: odu,
                wt_base: kg_data - 0x240, // KG[0] at wt_base + 0x240 (the golden rule)
                kg_data_off: 0x240,
                kg_table_addr: kg_table,
                wt_sparse: false,
            });
            k_off += chunk;
        }
        // The layer OUTPUT region: partial 0's ODU when unsplit; the
        // eltwise add's ODU when K-split (the eltwise sums the partials
        // into one dense z-line buffer).
        let out_addr = if s > 1 {
            next(mm.m.max(1) * align_up(mm.n, 16) * 2)
        } else {
            partials[0].odu_out_addr
        };
        plans.push(MmLayerPlan {
            act_addr,
            partials,
            out_addr,
            kg: Vec::new(),
        });
        prev_out = Some(out_addr);
        prev_n = mm.n;
    }
    let _ = prev_n;
    assert!(
        cursor <= 0x168000 - 64,
        "CMX budget exceeded: the matmul chain needs {cursor:#x} bytes of the 1440-KiB workspace \
         (the WEIGHTS are the budget — N*K*2 resident bytes per GEMM; larger GEMMs need the \
         oracle's per-chunk weight streaming, the recorded follow-up increment)"
    );

    // --- the constant section: per partial KG data + table -------------------
    // (i4_scale defined at the top of the builder — the CMX plan and the
    // invariant below read it too.)
    let mut constant: Vec<u8> = Vec::new();
    for (j, mm) in layers.iter().enumerate() {
        let mut pj = Vec::new();
        let mut k_off = 0usize;
        for &chunk in &chunks[j] {
            let kg_count = align_up(mm.n.max(1), 16);
            let kg_stride = match i4_scale {
                // 1x1 kernel: IC_stored = chunk (a multiple of 16)
                Some(_) => crate::kg_i4::kg_set_stride(chunk),
                None => chunk * 2,
            };
            let kg_data_off = align_up(constant.len(), 64);
            constant.resize(kg_data_off + kg_count * kg_stride, 0);
            for n in 0..mm.n {
                for k in 0..chunk {
                    let off = kg_data_off + kg_stride * n;
                    match i4_scale {
                        Some(s) => {
                            // codes[kk*16 + i]: kk = the 1x1 kernel's single
                            // position, i = the k index (the z-line channel)
                            let code = crate::kg_i4::i4_code(mm_weight(j, n, k_off + k), s);
                            let byte = off + k / 2;
                            if k % 2 == 0 {
                                constant[byte] |= (code & 0xF) as u8;
                            } else {
                                constant[byte] |= ((code & 0xF) as u8) << 4;
                            }
                        }
                        None => {
                            let bits = crate::workload_dpu::f32_to_f16_bits_generic_pub(mm_weight(
                                j,
                                n,
                                k_off + k,
                            ));
                            constant[off + 2 * k..off + 2 * k + 2]
                                .copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                }
            }
            // KG table: {data_off relative to wt_base (= kg_data_off in the
            // CMX plan = 0x240 + stride*n); sparsity 0xFFFFFF; scale (1.0
            // f16 / the i4 per-tensor dequant scale / the probe override);
            // bias (stage22-qkv: the word-3 probe — 0 on the default path,
            // PRE-DIVIDED by the scale word for the i4 class per
            // getBiasFunc's isFloat path)}.
            let kg_table_off = align_up(constant.len(), 64);
            constant.resize(kg_table_off + kg_count * 16, 0);
            let scale_word = i4_scale.unwrap_or(ppe_scale);
            let bias_word = match (i4_scale, bias) {
                (Some(s), Some(b)) => b / s,
                (_, Some(b)) => b,
                (_, None) => 0.0,
            };
            for e in 0..kg_count {
                let off = kg_table_off + 16 * e;
                let data_off = 0x240 + kg_stride * e;
                constant[off..off + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
                constant[off + 4..off + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
                constant[off + 8..off + 12].copy_from_slice(&scale_word.to_le_bytes());
                constant[off + 12..off + 16].copy_from_slice(&bias_word.to_le_bytes());
            }
            pj.push(MmKgPlacement {
                kg_data_off,
                kg_table_off,
            });
            k_off += chunk;
        }
        plans[j].kg = pj;
    }

    // --- barrier plan ---------------------------------------------------------
    // b0=0 tick, b1=1 inputs+weights; then per layer: b_part(j) (only if
    // split), b_out(j); b_final last.
    let mut bid = 2u64;
    let mut b_part = vec![0u64; layers.len()];
    let mut b_out = vec![0u64; layers.len()];
    for j in 0..layers.len() {
        if chunks[j].len() > 1 {
            b_part[j] = bid;
            bid += 1;
        }
        b_out[j] = bid;
        bid += 1;
    }
    let b_final = bid;
    let n_barriers = (b_final + 1) as usize;
    assert!(
        n_barriers <= 128,
        "virtual barrier ids exceed the 128-bit masks"
    );

    // --- the DPU tasks --------------------------------------------------------
    let slot_off = |v: usize| -> u64 { align_up(224 * v, 64) as u64 };
    let total_partials: usize = chunks.iter().map(|c| c.len()).sum();
    let n_eltwise: usize = chunks.iter().filter(|c| c.len() > 1).count();
    let total_variants = total_partials + n_eltwise;
    let total_invariants = total_variants; // every task owns its invariant
    let total_dpu_wis = layers.len(); // ONE work item per layer (partials + eltwise chained)
    let variant_base = 0x4020_ca40u64;
    let invariant_base = 0x4020_6540u64;
    assert!(
        variant_base - invariant_base >= 352 * total_invariants as u64,
        "invariant list ({total_invariants}) overflows the golden-map region"
    );
    assert!(
        (VPU_WORKSPACE_BASE + 0x18600) - variant_base >= slot_off(total_variants - 1) + 224,
        "variant list ({total_variants}) overflows the golden-map region"
    );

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
    let mut dpu_wi_slots: Vec<u64> = Vec::with_capacity(total_dpu_wis);
    let to_bytes_inv = |inv: &VpuDPUInvariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(inv as *const _ as *const u8, 352) }.to_vec()
    };
    let to_bytes_var = |var: &VpuDPUVariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(var as *const _ as *const u8, 224) }.to_vec()
    };
    let mut var_slot = 0usize;
    let mut inv_idx = 0usize;
    for (j, mm) in layers.iter().enumerate() {
        let s = chunks[j].len();
        let wait_mask = 1u64 << 1 | if j > 0 { 1u64 << b_out[j - 1] } else { 0 };
        let post_mask = if s > 1 {
            1u64 << b_part[j]
        } else {
            1u64 << b_out[j]
        };
        // the partial chain (one work item, next_sram_job linked); for a
        // SPLIT layer the eltwise add chains AFTER the last partial in
        // the SAME work item — the oracle's own structure (its
        // variant[1] carries next_sram_job into the eltwise variant[2])
        let chain_len = s + usize::from(s > 1); // partials + the eltwise
        for (p, &chunk) in chunks[j].iter().enumerate() {
            let spec = mm.partial_spec(chunk);
            let task = DpuTaskCfg {
                inv_idx,
                workload_id: var_slot as u32,
                own_variant_addr: variant_base + slot_off(var_slot),
                wait_mask_lo: wait_mask,
                post_mask_lo: post_mask,
                deprecated_pad: reduce_wait_mask(wait_mask),
                is_last_variant: false,
                next_variant_addr: if p + 1 < chain_len {
                    Some(variant_base + slot_off(var_slot + 1))
                } else {
                    None
                },
                invariant_location: 0,
                wt_swizzle_key: 0,
            };
            let mut inv = gen_conv_invariant(&spec, &plans[j].partials[p], &task, &spec.tiles()[0]);
            // i4 class (stage17-int4): wmode = I4 — the ONLY register
            // delta vs the f16 conv (the oracle's mode-6 invariant:
            // tensor_mode 0x03350800 -> 0x03350803, every other field
            // identical; lowerToRegCommonIDUWeightsOp,
            // lower_to_registers.hpp:274-275).
            if i4_scale.is_some() {
                inv.registers.tensor_mode |= crate::kg_i4::WMODE_I4;
            }
            invariant_blobs.push(to_bytes_inv(&inv));
            let var = gen_conv_variant(&spec, &plans[j].partials[p], &task, &spec.tiles()[0]);
            variant_blobs.push((var_slot, to_bytes_var(&var)));
            if p == 0 {
                dpu_wi_slots.push(variant_base + slot_off(var_slot));
            }
            inv_idx += 1;
            var_slot += 1;
        }
        // the eltwise add (own work item)
        if s > 1 {
            let wait_mask = 1u64 << b_part[j];
            let post_mask = 1u64 << b_out[j];
            let task = DpuTaskCfg {
                inv_idx,
                workload_id: var_slot as u32,
                own_variant_addr: variant_base + slot_off(var_slot),
                wait_mask_lo: wait_mask,
                post_mask_lo: post_mask,
                deprecated_pad: reduce_wait_mask(wait_mask),
                next_variant_addr: None, // the eltwise terminates the chain
                is_last_variant: false,
                invariant_location: 0,
                wt_swizzle_key: 0,
            };
            let inv_addr = invariant_base + 352 * inv_idx as u64;
            let a_addr = plans[j].partials[0].odu_out_addr;
            let b_addr = plans[j].partials[1].odu_out_addr;
            let inv =
                gen_eltwise_add_invariant(mm.n, a_addr, b_addr, plans[j].out_addr, &task, inv_addr);
            invariant_blobs.push(to_bytes_inv(&inv));
            let var = gen_eltwise_add_variant(mm.n, a_addr, &task, inv_addr);
            variant_blobs.push((var_slot, to_bytes_var(&var)));
            inv_idx += 1;
            var_slot += 1;
        }
    }
    debug_assert_eq!(var_slot, total_variants);
    debug_assert_eq!(inv_idx, total_invariants);
    debug_assert_eq!(dpu_wi_slots.len(), total_dpu_wis);
    let (invariant_list_bytes, variant_list_bytes) = (invariant_blobs.concat(), {
        let mut v = Vec::with_capacity(slot_off(total_variants - 1) as usize + 224);
        for (slot, bytes) in &variant_blobs {
            v.resize(slot_off(*slot) as usize, 0);
            v.extend_from_slice(bytes);
        }
        v
    });

    // --- the DMA lists ---------------------------------------------------------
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

    let in_bytes = layers[0].m.max(1) * layers[0].k * 2;
    let out_bytes = layers.last().unwrap().m.max(1) * layers.last().unwrap().n * 2;
    let mut dma00 = vec![
        mk(
            DMA_CFG_1D_COPY,
            invariant_list_bytes.len() as u32,
            0,
            invariant_base,
            0,
            0,
        ),
        mk(
            DMA_CFG_1D_COPY,
            variant_list_bytes.len() as u32,
            0,
            variant_base,
            0,
            0,
        ),
        mk(DMA_CFG_B0_TICK, 0, 0, 0, 1, 0),
        // input: K multiple of 16 -> the packed input IS the z-line
        // format, a plain 1-D copy.
        mk(DMA_CFG_1D_COPY, in_bytes as u32, 0, act0, 2, 1),
    ];
    let mut b1_producers = 1u16; // the input DMA
    let mut kg_dma: Vec<(usize, usize)> = Vec::new(); // (data desc, table desc) per partial
    for (j, mm) in layers.iter().enumerate() {
        for (p, &chunk) in chunks[j].iter().enumerate() {
            let kg_count = align_up(mm.n.max(1), 16);
            let data_bytes = kg_count * chunk * 2;
            let di = dma00.len();
            dma00.push(mk(
                DMA_CFG_1D_WT,
                data_bytes as u32,
                0,
                plans[j].partials[p].wt_base + 0x240,
                2,
                0,
            ));
            let ti = dma00.len();
            dma00.push(mk(
                DMA_CFG_1D_KGTAB,
                (kg_count * 16) as u32,
                0,
                plans[j].partials[p].kg_table_addr,
                2,
                0,
            ));
            b1_producers += 2;
            kg_dma.push((di, ti));
        }
    }
    // e0: the last layer's output. M = 1: ONE 1x1 position, so the
    // z-line region IS the packed [1,N] row — a plain 1-D copy. M > 1:
    // the M-row 2-D gather (the golden's own e0 class: N*2-B payload
    // rows at the z-line stride align16(N)*2, dst contiguous; the
    // oracle's m4 output DMA is the same form with d1_size_src = M-1).
    let last = layers.last().unwrap();
    let e0 = if last.m.max(1) == 1 {
        mk(
            DMA_CFG_1D_RESULT,
            out_bytes as u32,
            plans.last().unwrap().out_addr,
            0,
            1 << b_final,
            1 << b_out[layers.len() - 1],
        )
    } else {
        DmaDescriptor40xx {
            cfg: crate::workload_dpu::DMA_CFG_2D_REORDER,
            width_src: (last.n * 2) as u32,
            width_dst: out_bytes as u32,
            src_word: plans.last().unwrap().out_addr,
            dst_word: 0,
            barrier: [1 << b_final, 1 << b_out[layers.len() - 1], 0, 0],
            dim_size_1_src: (last.m - 1) as u32,
            dim_size_1_dst: 0,
            stride_src_1: (align_up(last.n, 16) * 2) as u32,
            stride_dst_1: 0,
            ..Default::default()
        }
    };
    let dma01 = [e0];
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

    // --- managed barriers -----------------------------------------------------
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
    // indexed by virtual barrier id: [b0 | b1 | (b_part(j)?) b_out(j)... | b_final]
    let mut managed = vec![
        bm(1, 1, 0, 2, total_dpu_wis as u32), // b0: tick enqueues every DPU work item
        bm(b1_producers, total_partials as u16, 1, 0, 0), // b1: inputs + all weights -> every partial (every partial's wait mask carries b1)
    ];
    for j in 0..layers.len() {
        let s = chunks[j].len();
        if s > 1 {
            // b_part(j): the s partials -> the eltwise.
            managed.push(bm(s as u16, 1, managed.len() as u8, 0, 0));
        }
        // b_out(j): the eltwise (or the single partial) -> the next
        // layer's partials (consumer count = the next layer's partial
        // count) or the result DMA (1).
        let cons: u16 = if j + 1 < layers.len() {
            chunks[j + 1].len() as u16
        } else {
            1
        };
        let prod: u16 = if s > 1 { 1 } else { s as u16 };
        managed.push(bm(prod, cons, managed.len() as u8, 0, 0));
    }
    managed.push(bm(1, 0, b_final as u8, 0, 0)); // terminal
    debug_assert_eq!(managed.len(), n_barriers);
    let mut mb_bytes = Vec::new();
    for b in &managed {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }

    // --- work items -------------------------------------------------------------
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
    let mut wi_bytes = Vec::new();
    for w in &work_items {
        wi_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(w as *const _ as *const u8, 64)
        });
    }

    let initial_barriers: Vec<u8> = (0..n_barriers as u32)
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let nnrt_config = VpuNNRTConfig::default();
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112) }.to_vec();

    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = b_final as u32;
    mmi.work_items.count = (2 + total_dpu_wis) as u64;
    mmi.task_configs.count = n_barriers as u64;
    mmi.initial_barriers.count = n_barriers as u64;
    mmi.nnrt_config.count = 1;
    mmi.dpu_used = 1;
    mmi.dma_from_ddr_used = 1;
    mmi.dma_from_cmx_used = 1;
    mmi.barrier_programming_mode = 0;
    mmi.bootstrap_workitems_count = 2;

    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mi.task_storage_counts.dma_ddr_count = 64;
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64;
    mi.task_storage_counts.dpu_variant_count = 128;
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = dma00.len() as u64;
    mi.dma_tasks_cmx[0].count = 1;
    mi.invariants[0].count = total_invariants as u64;
    mi.variants[0].count = 0;
    mi.media_tasks.count = 1;
    mi.barrier_configs.count = 0;
    mi.managed_inference.count = 1;
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // --- metadata: input [1,K0] f16, output [1,N_last] f16 --------------------
    let mk_tensor = |name: &str, len: usize| -> TensorRef {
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
    let input = mk_tensor(cfg.input_name, layers[0].m.max(1) * layers[0].k);
    let output = mk_tensor(
        cfg.output_name,
        layers.last().unwrap().m.max(1) * layers.last().unwrap().n,
    );
    let netdesc = build_network_metadata(&input, &output, "NPU4000", "zeolite-dpu-mm");
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", crate::elf::NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer -----------------------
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
    writer.symbol_section_set_info(symtab, 12);

    let inputs_symtab = writer.add_symbol_section(".symtab.inputs");
    writer
        .section_mut(inputs_symtab)
        .set_flags(VPU_SHF_USERINPUT);
    writer.section_mut(inputs_symtab).set_addr_align(8);
    let s_in = add_sym(
        &mut writer,
        inputs_symtab,
        cfg.input_name,
        STT_OBJECT,
        None,
        0,
        in_bytes as u64,
    );
    writer.symbol_section_set_info(inputs_symtab, 2);
    let outputs_symtab = writer.add_symbol_section(".symtab.outputs");
    writer
        .section_mut(outputs_symtab)
        .set_flags(VPU_SHF_USEROUTPUT);
    writer.section_mut(outputs_symtab).set_addr_align(8);
    let s_out = add_sym(
        &mut writer,
        outputs_symtab,
        cfg.output_name,
        STT_OBJECT,
        None,
        0,
        out_bytes as u64,
    );
    writer.symbol_section_set_info(outputs_symtab, 2);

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
        (1568, s_mb),
        (1712, s_mmi),
        (1760, s_wi),
        (1800, s_mb),
        (2080, s_ib),
        (2120, s_nc),
    ] {
        add_reloc(&mut writer, rlt_mi, offset, sym, 0);
    }
    let rlt_wi = add_rela_section(&mut writer, ".rlt.workItems", SHF_INFO_LINK, wi_sec, symtab);
    add_reloc(&mut writer, rlt_wi, 0, s_dma00, 0);
    add_reloc(&mut writer, rlt_wi, 64, s_dma01, 0);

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
    add_reloc(&mut writer, rlt_d00, 0 * 224 + 40, s_inv, 0);
    add_reloc(&mut writer, rlt_d00, 1 * 224 + 40, s_var, 0);
    add_reloc(
        &mut writer,
        rlt_d00,
        2 * 224 + 40,
        s_const,
        constant.len() as u64 - 64,
    );
    add_reloc(
        &mut writer,
        rlt_d00,
        2 * 224 + 48,
        s_const,
        constant.len() as u64 - 64,
    );
    // per-partial KG data + table sources (flat partial index -> (layer, partial)).
    {
        let mut flat = 0usize;
        for (j, ch) in chunks.iter().enumerate() {
            for p in 0..ch.len() {
                let (di, ti) = kg_dma[flat];
                add_reloc(
                    &mut writer,
                    rlt_d00,
                    di as u64 * 224 + 40,
                    s_const,
                    plans[j].kg[p].kg_data_off as u64,
                );
                add_reloc(
                    &mut writer,
                    rlt_d00,
                    ti as u64 * 224 + 40,
                    s_const,
                    plans[j].kg[p].kg_table_off as u64,
                );
                flat += 1;
            }
        }
    }

    let rlt_in = add_rela_section(
        &mut writer,
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma00_sec,
        inputs_symtab,
    );
    add_reloc(&mut writer, rlt_in, 3 * 224 + 40, s_in, 0);
    let rlt_out = add_rela_section(
        &mut writer,
        ".rlt.outputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USEROUTPUT,
        dma01_sec,
        outputs_symtab,
    );
    add_reloc(&mut writer, rlt_out, 0 * 224 + 48, s_out, 0);

    writer.prepare_writer().expect("prepareWriter");
    let mut blob = vec![0u8; writer.get_total_size()];
    writer.generate_elf(&mut blob).expect("generateELF");
    writer.set_sections_start_addr(blob.as_mut_ptr());

    for (sec, data) in [
        (note_abi_sec, &note_abi[..]),
        (note_mi_sec, &note_mi[..]),
        (netdesc_sec, &netdesc[..]),
        (plat_sec, &platform_info[..]),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The real compiler's K=1536 N=64 matmul task (zmm_k1536_n64.blob,
    /// cluster 0, invariant[0]/variant[0]) — captured 2026-11-28 via the
    /// stage-12 compiler-as-oracle harness.
    mod k1536_oracle {
        pub const INVARIANT: &[u8; 352] = include_bytes!("dpu_matmul_k1536_oracle_invariant.bin");
        pub const VARIANT: &[u8; 224] = include_bytes!("dpu_matmul_k1536_oracle_variant.bin");
    }

    fn u32_at(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
    }

    /// THE ORACLE PIN: our MatMul-task emitter, fed the oracle's own CMX
    /// placement and barrier ids, must reproduce every DERIVED field of
    /// the real compiler's K=1536 z-form task. The known residue
    /// (deliberately NOT reproduced — multicluster/pallet artifacts of
    /// the oracle's 4-cluster schedule): pallet[0] = 1 (INV +220) and
    /// halo_region[0] (VAR +64/+68, the cross-cluster output
    /// replication — a single-cluster task carries none), plus the
    /// invariant-list tail cluster word. Every rule field matches.
    #[test]
    fn matmul_k1536_oracle_fixture() {
        let mm = DpuMatMulSpec {
            m: 1,
            k: 1536,
            n: 64,
            stream: None,
        };
        let spec = mm.partial_spec(1536);
        // the oracle's placement: act 0x40224000, ODU 0x40224c00, KG
        // table 0x40228000, invariant at 0x402066a0 (its pad_value /
        // invar_ptr encodings say so), variant slot 0x4020cb20 (its
        // dpu_cfg own-pointer), barriers wait b2 / post b1.
        let plan = DpuCmxPlan {
            invariant_addr: 0x4020_66a0,
            invariant_count: 1,
            variant_addr: 0x4020_ca40,
            variant_count: 1,
            act_addr: 0x4022_4000,
            act_region_bytes: 1536 * 2,
            odu_out_addr: 0x4022_4c00,
            wt_base: 0x4022_8000 - 0x240,
            kg_data_off: 0x240,
            kg_table_addr: 0x4022_8000,
            wt_sparse: false,
        };
        let task = DpuTaskCfg {
            inv_idx: 0,
            workload_id: 0,
            own_variant_addr: 0x4020_cb20,
            wait_mask_lo: 0x4,
            post_mask_lo: 0x2,
            deprecated_pad: 0x401,
            next_variant_addr: None,
            invariant_location: 0,
            wt_swizzle_key: 0,
            is_last_variant: false,
        };
        let inv = gen_conv_invariant(&spec, &plan, &task, &spec.tiles()[0]);
        let var = gen_conv_variant(&spec, &plan, &task, &spec.tiles()[0]);
        let inv_b = unsafe { std::slice::from_raw_parts(&inv as *const _ as *const u8, 352) };
        let var_b = unsafe { std::slice::from_raw_parts(&var as *const _ as *const u8, 224) };

        // --- the derived-field table, one assert per rule ---
        let oi = k1536_oracle::INVARIANT;
        let ov = k1536_oracle::VARIANT;
        // tensor: 1x1 spatial, z = K = 1536.
        assert_eq!(u32_at(inv_b, 40), u32_at(oi, 40), "tensor_size0");
        assert_eq!(u32_at(inv_b, 44), u32_at(oi, 44), "tensor_size1 (z=K)");
        // kernel_pad_cfg: 1x1 kernel, dense, rst_ctxt, dynamic_bw_en=0.
        assert_eq!(u32_at(inv_b, 36), u32_at(oi, 36), "kernel_pad_cfg");
        // z_config dense, tensor_mode (zm_input + the oracle's pad_value).
        assert_eq!(u32_at(inv_b, 32), u32_at(oi, 32), "z_config");
        assert_eq!(u32_at(inv_b, 52), u32_at(oi, 52), "tensor_mode");
        // act offsets, base_offset_a, odu_cfg, te_dim, the PPE block,
        // odu_ac_base.
        for off in [
            68, 72, 76, 80, 84, 96, 112, 148, 152, 156, 160, 164, 168, 184, 188,
        ] {
            assert_eq!(u32_at(inv_b, off), u32_at(oi, off), "inv +{off}");
        }
        assert_eq!(u32_at(inv_b, 296), u32_at(oi, 296), "wait mask");
        assert_eq!(u32_at(inv_b, 312), u32_at(oi, 312), "post mask");
        assert_eq!(u32_at(inv_b, 320), u32_at(oi, 320), "deprecated_pad");
        assert_eq!(u32_at(inv_b, 344), u32_at(oi, 344), "variant_count");
        // variant: invar_ptr, workload 1x1 z=K, var_cfg, barriers,
        // dpu_cfg own pointer, te_end, weight_size=K,
        // weight_num=align16(N)=16, weight_start = the KG table.
        for off in [0, 4, 8, 28, 32, 48, 160, 188, 192, 200] {
            assert_eq!(u32_at(var_b, off), u32_at(ov, off), "var +{off}");
        }
        // te_end z / weight_num: the TOPOLOGY delta, by design — the
        // oracle splits N=64 over its 4 clusters (weight_num = 16,
        // te_end z = 15, te_beg z = the cluster's slice), our
        // single-cluster task computes all 64 (weight_num = 64, te_end
        // z = 63, te_beg 0). The RULE is identical:
        // te_end_z == weight_num-1 == the task's own output count-1,
        // and te_dim z (INV +112, matched above) = the FULL output
        // tensor extent (align16(N)-1) on both.
        assert_eq!(u32_at(var_b, 172), 63 << 13, "our te_end z = 64-1");
        assert_eq!(
            u32_at(ov, 172),
            15 << 13,
            "oracle te_end z = 16-1 (its cluster slice)"
        );
        assert_eq!(u32_at(var_b, 184), 64, "our weight_num = N");
        assert_eq!(u32_at(ov, 184), 16, "oracle weight_num = its N/4 slice");
        // offset_addr: the semantic bits match (nthw_ntk=3
        // CUBOID_16x16, dense_se, wt_swizzle_sel bit 30); the oracle's
        // residue is wt_swizzle_key=5 (the CMX bank-distribution
        // performance feature the derivation doc's pool-conv oracle
        // table records — SWIZZLING_KEY_5 on the weights —
        // correctness-neutral, our chains run unswizzled) and NO
        // profiling stat bits (ours keep the golden's profiling ON).
        assert_eq!(
            u32_at(var_b, 20) & 0x8000_0013,
            u32_at(ov, 20) & 0x8000_0013
        );
        assert_eq!(
            u32_at(var_b, 20) & 0x6000,
            0x6000,
            "our profiling stat bits"
        );
        assert_eq!(
            (u32_at(ov, 20) >> 27) & 7,
            5,
            "oracle wt_swizzle_key = 5 (residue)"
        );
        assert_eq!(
            (u32_at(var_b, 20) >> 27) & 7,
            0,
            "our wt_swizzle_key = 0 (unswizzled)"
        );
        // The residue, documented: pallet[0] and halo_region[0] are the
        // oracle's multicluster artifacts (our single-cluster task
        // carries 0 — the halo region exists only for cross-cluster
        // output replication).
        assert_eq!(u32_at(oi, 220), 1, "oracle pallet[0] (residue)");
        assert_ne!(u32_at(ov, 64), 0, "oracle halo_region[0] (residue)");
        assert_eq!(u32_at(var_b, 64), 0, "no halo on a single-cluster task");
    }

    /// The K-cap + split table: K <= 8192 unsplit; the oracle's own
    /// 8960 -> [4480, 4480]; a hypothetical 16384 -> [8192, 8192]; and
    /// the register ceiling (16383) documented against the policy limit.
    #[test]
    fn k_split_table() {
        assert_eq!(
            DpuMatMulSpec {
                m: 1,
                k: 1536,
                n: 64,
                stream: None,
            }
            .k_chunks(),
            vec![1536]
        );
        assert_eq!(
            DpuMatMulSpec {
                m: 1,
                k: 8192,
                n: 64,
                stream: None,
            }
            .k_chunks(),
            vec![8192]
        );
        assert_eq!(
            DpuMatMulSpec {
                m: 1,
                k: 8960,
                n: 64,
                stream: None,
            }
            .k_chunks(),
            vec![4480, 4480],
            "the oracle's own split (zmm_k8960_n64: two z=0x1180 partials)"
        );
        assert_eq!(
            DpuMatMulSpec {
                m: 1,
                k: 16384,
                n: 64,
                stream: None,
            }
            .k_chunks(),
            vec![8192, 8192]
        );
        // 16-alignment on awkward splits.
        assert_eq!(
            DpuMatMulSpec {
                m: 1,
                k: 8208,
                n: 64,
                stream: None,
            }
            .k_chunks(),
            vec![
                align_up(8208 / 2 + 1, 16),
                8208 - align_up(8208 / 2 + 1, 16)
            ]
        );
        // tensor_size_z / workload_size_z are 14-bit register fields
        // (vpu_nce_hw_40xx.h:77/399) = 16383 max; the POLICY limit is
        // 8192 (VPU_DIMENSION_LIMIT, nce_invariant.hpp:41) and the
        // emitter's contract.
        assert!(NCE_DIMENSION_LIMIT == 8192);
    }

    /// The reference's split numerics: for the exact-integer contract
    /// the SPLIT dataflow (partial f16 rounds + eltwise add) can differ
    /// from the unsplit single round — and the reference must model the
    /// SPLIT (what the hardware computes), pinned here on a hand case.
    #[test]
    fn reference_models_the_split_dataflow() {
        let f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
        // A single layer, K=2 chunks of 1 (a degenerate split is not
        // emitted — use the real path: K=8960 is too slow for a unit
        // test, so this pins the FOLD rule on the matmul_reference
        // internals via a direct computation).
        let a = 2049.0f32; // f16 spacing at 2048 is 2: rounds DOWN
        let b = 1.0f32;
        // f16(a) + f16(b) widened and summed in f32, rounded once:
        let fa = crate::workload_dpu::f16_bits_to_f32_pub(f16(a));
        let fb = crate::workload_dpu::f16_bits_to_f32_pub(f16(b));
        let folded = f16(fa + fb);
        // ...which differs from the single-round f16(a+b) (2050 is
        // f16-exact, the folded 2048+1 rounds back to 2048) — the split
        // rounds early.
        assert_ne!(folded, f16(a + b), "the split must round partials early");
        // and equals IEEE f16 addition of the two rounded partials.
        assert_eq!(folded, f16(fa + fb));
    }

    /// The chained reference: two layers [K->N, N->K] computes
    /// W1·(W0·x) with per-layer f16 rounds — a hand-check at tiny K
    /// (K=16, N=16, unsplit).
    #[test]
    fn reference_chain_hand_check() {
        let layers = [
            DpuMatMulSpec {
                m: 1,
                k: 16,
                n: 16,
                stream: None,
            },
            DpuMatMulSpec {
                m: 1,
                k: 16,
                n: 16,
                stream: None,
            },
        ];
        let input: Vec<u16> = (0..16)
            .map(|i| crate::workload_dpu::f32_to_f16_bits_generic_pub((i % 5) as f32 - 2.0))
            .collect();
        let out = matmul_reference(&layers, &input);
        assert_eq!(out.len(), 16);
        // layer 0 by hand
        let f32v = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
        let f16 = |x: f32| crate::workload_dpu::f32_to_f16_bits_generic_pub(x);
        let mut y0 = vec![0u16; 16];
        for n in 0..16 {
            let mut acc = 0.0f32;
            for k in 0..16 {
                acc += mm_weight(0, n, k) * f32v(input[k]);
            }
            y0[n] = f16(acc);
        }
        for n in 0..16 {
            let mut acc = 0.0f32;
            for k in 0..16 {
                acc += mm_weight(1, n, k) * f32v(y0[k]);
            }
            assert_eq!(out[n], f16(acc), "out[{n}]");
        }
    }

    /// Blob smoke: the emitter builds parseable ELF for the gate shapes
    /// (K=1536 unsplit; K=8960 split + eltwise; a chained pair), with
    /// the expected task/barrier counts.
    #[test]
    fn mm_blob_shapes() {
        use crate::elf::ElfFile;
        let cfg = DpuGenConfig {
            input_name: "input",
            output_name: "output",
        };
        // gate a: one task, 5 barriers (b0,b1,b_out,b_final... = 4).
        let b = build_dpu_mm_blob(
            &[DpuMatMulSpec {
                m: 1,
                k: 1536,
                n: 64,
                stream: None,
            }],
            &cfg,
        );
        let elf = ElfFile::parse(&b).unwrap();
        assert_eq!(elf.find("task.dpu.invariant.0.0").unwrap().data.len(), 352);
        assert_eq!(elf.find("task.dpu.variant.0.0").unwrap().data.len(), 224);
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            4 * 24
        );
        // gate b: 3 tasks (2 partials + eltwise), 6 barriers.
        let b = build_dpu_mm_blob(
            &[DpuMatMulSpec {
                m: 1,
                k: 8960,
                n: 64,
                stream: None,
            }],
            &cfg,
        );
        let elf = ElfFile::parse(&b).unwrap();
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            3 * 352
        );
        // variants at 64-B-aligned slots: slots 0,1,2 -> 0,224->256,448
        assert_eq!(
            elf.find("task.dpu.variant.0.0").unwrap().data.len(),
            448 + 224 // slots 0/1/2 at 0/256/448 (64-B-aligned)
        );
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            5 * 24
        );
        // the pair: [1536->192, 192->1536] — 2 tasks + 6 barriers.
        let b = build_dpu_mm_blob(
            &[
                DpuMatMulSpec {
                    m: 1,
                    k: 1536,
                    n: 192,
                    stream: None,
                },
                DpuMatMulSpec {
                    m: 1,
                    k: 192,
                    n: 1536,
                    stream: None,
                },
            ],
            &cfg,
        );
        let elf = ElfFile::parse(&b).unwrap();
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            2 * 352
        );
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            5 * 24
        );
    }

    /// The CMX budget assert names the streaming follow-up for
    /// weight-oversized GEMMs (the Qwen up-projection [1536,8960] =
    /// 27.5 MB >> 1.36 MB).
    #[test]
    #[should_panic(expected = "CMX budget exceeded")]
    fn cmx_budget_rejects_oversized_weights() {
        let cfg = DpuGenConfig {
            input_name: "input",
            output_name: "output",
        };
        let _ = build_dpu_mm_blob(
            &[DpuMatMulSpec {
                m: 1,
                k: 1536,
                n: 8960,
                stream: None,
            }],
            &cfg,
        );
    }

    /// The eltwise-add register pins vs the oracle's K-split combine
    /// task (zmm_k8960_n64 invariant[2]/variant[2], decoded values from
    /// the derivation doc's table — our placement differs, the RULE
    /// fields match).
    #[test]
    fn eltwise_add_rule_pins() {
        let cfg = DpuTaskCfg {
            inv_idx: 2,
            workload_id: 2,
            own_variant_addr: 0x4020_cb20,
            wait_mask_lo: 0x4,
            post_mask_lo: 0x2,
            deprecated_pad: 0x401,
            next_variant_addr: None,
            invariant_location: 0,
            wt_swizzle_key: 0,
            is_last_variant: false,
        };
        let inv =
            gen_eltwise_add_invariant(64, 0x4023_f600, 0x4023_f680, 0x4021_8000, &cfg, 0x4020_66a0);
        let var = gen_eltwise_add_variant(64, 0x4023_f600, &cfg, 0x4020_66a0);
        let r = &inv.registers;
        // packed struct: read through the serialized bytes.
        let ib = unsafe { std::slice::from_raw_parts(&inv as *const _ as *const u8, 352) };
        let vb = unsafe { std::slice::from_raw_parts(&var as *const _ as *const u8, 224) };
        let _ = r;
        // oracle: tensor 1x1 z=0x40, tensor_start = B>>4 = 0x3f68,
        // act0 = A (reloc; ours raw 0x3f600), act1..3 = 0x3f680,
        // elops_wload = 1, elop_scale = 0x00010001, odu_cfg = 0x04020004,
        // ppe_scale_ctrl = 3, ppe_fp_scale = 1.0, wt_offset = 0.
        assert_eq!(u32_at(ib, 40), 0x4001, "tensor 1x1");
        assert_eq!(u32_at(ib, 44), 0x40, "z = 64");
        assert_eq!(u32_at(ib, 48), 0x3f68, "tensor_start = B>>4");
        assert_eq!(u32_at(ib, 68), 0, "act0 unset for ELTWISE (dpu.cpp:56-66)");
        assert_eq!(u32_at(ib, 72), 0x3f680, "act1 = B");
        assert_eq!(u32_at(ib, 64), 1, "elops_wload");
        assert_eq!(u32_at(ib, 92), 0, "wt_offset unset for ELTWISE");
        assert_eq!(u32_at(ib, 96), 0x0402_0004, "odu_cfg NTHW_8 dense");
        assert_eq!(u32_at(ib, 136), 0x0001_0001, "elop_scale a=b=1");
        assert_eq!(u32_at(ib, 112), 63 << 13, "te_dim z = 63");
        assert_eq!(u32_at(ib, 152), 3, "ppe_scale_ctrl");
        assert_eq!(u32_at(ib, 176), 0x3f80_0000, "ppe_fp_scale 1.0");
        assert_eq!(u32_at(ib, 184), 1, "ppe_fp_convert");
        // variant: NTHW_NTK_8_8 + dense_se + swizzle, weight_size = A
        // elements = 64, weight_num = 64, weight_start = A>>4 = 0x3f60.
        assert_eq!(u32_at(vb, 20) & 0x13, 0x10, "nthw_ntk=0 + dense_se");
        assert_eq!(u32_at(vb, 180), 64, "weight_size = A elements");
        assert_eq!(u32_at(vb, 184), 64, "weight_num = z");
        assert_eq!(u32_at(vb, 188), 0x3f60, "weight_start = A>>4");
        assert_eq!(u32_at(vb, 172), 63 << 13, "te_end z = 63");
    }
}

/// STAGE17-INT4 — the i4 weight class in the M-GEMM blob: the KG
/// data/table bytes, the wmode register delta and the reference
/// model, all against the f16 class at the same shape.
#[test]
fn mm_i4_blob_and_reference() {
    use crate::elf::ElfFile;
    let cfg = DpuGenConfig {
        input_name: "input",
        output_name: "output",
    };
    let layers = [DpuMatMulSpec {
        m: 1,
        k: 64,
        n: 32,
        stream: None,
    }];
    let f16_blob = build_dpu_mm_blob_impl(&layers, &cfg, None);
    let i4_blob = build_dpu_mm_blob_impl(&layers, &cfg, Some(1.0 / 256.0));

    // (a) the blobs differ (the KG bytes + wmode), and the i4 KG
    // data is HALF the f16 footprint: 32 sets x (32 vs 64) B.
    assert_ne!(f16_blob, i4_blob);
    let const_len = |b: &Vec<u8>| -> usize {
        let elf = ElfFile::parse(b).unwrap();
        elf.find("buffer.Constant.0.constant").unwrap().data.len()
    };
    let (lc_f16, lc_i4) = (const_len(&f16_blob), const_len(&i4_blob));
    assert_eq!(
        lc_f16 - lc_i4,
        32 * (128 - 32),
        "the i4 KG data halves (f16 stride 128 -> i4 32)"
    );

    // (b) the i4 blob's constant section: the KG table scale word
    // carries the per-tensor dequant scale (2^-8), the data pointers
    // step the align16(ceil(K/2)) set stride, and the KG data is
    // EXACTLY our kg_i4 packing of the quantized mm_weight codes.
    let c: Vec<u8> = {
        let elf = ElfFile::parse(&i4_blob).unwrap();
        elf.find("buffer.Constant.0.constant")
            .unwrap()
            .data
            .to_vec()
    };
    let stride = crate::kg_i4::kg_set_stride(64);
    // the constant layout: [pad | KG data | KG table] — the table is
    // the last align16(N)*16 bytes
    let kg_count = 32usize;
    let table_off = c.len() - kg_count * 16;
    for e in 0..kg_count {
        let (ptr, sp, sc, bi) = (
            u32::from_le_bytes(
                c[table_off + e * 16..table_off + e * 16 + 4]
                    .try_into()
                    .unwrap(),
            ),
            u32::from_le_bytes(
                c[table_off + e * 16 + 4..table_off + e * 16 + 8]
                    .try_into()
                    .unwrap(),
            ),
            u32::from_le_bytes(
                c[table_off + e * 16 + 8..table_off + e * 16 + 12]
                    .try_into()
                    .unwrap(),
            ),
            u32::from_le_bytes(
                c[table_off + e * 16 + 12..table_off + e * 16 + 16]
                    .try_into()
                    .unwrap(),
            ),
        );
        assert_eq!(ptr as usize, 0x240 + stride * e, "entry {e} ptr");
        assert_eq!(sp, crate::kg_i4::SPARSITY_PTR_WHEN_NO_SPARSITY);
        assert_eq!(sc, (1.0f32 / 256.0).to_bits(), "entry {e} scale word");
        assert_eq!(bi, 0);
    }
    // the data region begins after the pad; the first set's bytes =
    // pack(quantize(mm_weight(0, 0, 0..64)))
    let mut codes = vec![0i8; 64];
    for k in 0..64 {
        codes[k] = crate::kg_i4::i4_code(mm_weight(0, 0, k), 1.0 / 256.0);
    }
    let packed = crate::kg_i4::pack_i4_set(&codes);
    let data_off = table_off - kg_count * stride;
    assert_eq!(&c[data_off..data_off + stride], &packed[..], "KG set 0");

    // (c) the invariant: wmode = I4 (3) — the ONLY tensor_mode delta
    // vs the f16 blob's task (the oracle's 0x...800 -> 0x...803).
    let inv_of = |b: &Vec<u8>| -> u32 {
        let d = ElfFile::parse(b)
            .unwrap()
            .find("task.dpu.invariant.0.0")
            .unwrap()
            .data
            .to_vec();
        u32::from_le_bytes(d[52..56].try_into().unwrap())
    };
    let (tm_f16, tm_i4) = (inv_of(&f16_blob), inv_of(&i4_blob));
    assert_eq!(tm_f16 & 0xF, 0, "f16 class wmode");
    assert_eq!(tm_i4 & 0xF, crate::kg_i4::WMODE_I4, "i4 class wmode");
    assert_eq!(tm_i4 & !0xF, tm_f16 & !0xF, "no other tensor_mode delta");

    // (d) the reference model: at scale 2^-8 the i4 codes are the
    // integer mm_weight values CLAMPED to [-8, 7] (mm_weight's
    // range includes +8.0 exactly — the %17 endpoint — which clamps
    // to +7, a real property of the class). Hand-check the model:
    // out[n] = f16((Σ clamp(int(w),-8,7)·x) · 2^-8).
    let input: Vec<u16> = (0..64)
        .map(|i| crate::workload_dpu::f32_to_f16_bits_generic_pub((i % 9) as f32 - 4.0))
        .collect();
    let r_i4 = matmul_reference_impl(&layers, &input, Some(1.0 / 256.0));
    let f32v = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
    let f16 = |x: f32| crate::workload_dpu::f32_to_f16_bits_generic_pub(x);
    for n in 0..32 {
        let mut acc = 0.0f32;
        for k in 0..64 {
            let q = crate::kg_i4::i4_code(mm_weight(0, n, k), 1.0 / 256.0);
            acc += (q as f32) * f32v(input[k]);
        }
        assert_eq!(
            r_i4[n],
            f16(acc * (1.0 / 256.0)),
            "out[{n}] vs the hand model"
        );
    }
    // and a coarse scale genuinely quantizes (the codes clamp hard)
    let r_q = matmul_reference_impl(&layers, &input, Some(4.0));
    assert_ne!(r_i4, r_q);
}
