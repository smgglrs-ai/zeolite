//! The SHAVE ACT-KERNEL EMITTER — LLM ladder rung 2 (docs/llm-npu-gap.md
//! §3.2/§4): parameterized invocation of the PREBUILT activation kernels
//! (Swish, RMSNorm) inside zeolite's blobs, composed between the rung-1
//! z=K MatMul layers — the elementwise layer of a transformer.
//!
//! THE PARAMS ABI (oracle-derived 2026-11-28 — the real v1.39.1 driver
//! compiler through the vcl C ABI, `/tmp/opencode/zoracle_shv`, single
//! cluster; blobs `zshv_sc_swish.blob` / `zshv_sc_rms.blob` /
//! `zshv_sc_multi.blob`; fixtures `src/shave_{swish,rms}_oracle_params.bin`).
//! The kernel argument blob (`shave.params`) is the CURRENT
//! sw_params::MemRefData format (common_types.h, 40 B packed:
//! dataAddr u64 @0, isStatic u32 @8, numDims u32 @0xc, dimsAddr u32 @0x10,
//! stridesAddr u32 @0x14, dataType u32 @0x18, dimsOrder u64 @0x1c,
//! location u32 @0x24) laid out per invocation as
//! (sw_kernel_rewriter.cpp createKernelParams + kernel_params.cpp
//! serializeCached):
//!
//! ```text
//! [ MemRefData x n_inputs ][ MemRefData x n_outputs ][ scalar attrs ]
//! [ input dims i32[4] x n_in ][ input strides i64[4]-in-bits x n_in ]
//! [ output dims i32[4] x n_out ][ output strides i64[4] x n_out ]
//! ```
//! with every dimsAddr/stridesAddr patched by an R_VPU_32 self-relative
//! relocation (addend = the array's offset in the section) and the
//! dataAddr fields carrying RAW CMX addresses (the compiler emits no
//! dataAddr reloc for CMX buffers). Each invocation's chunk is placed
//! 64-B aligned inside the merged section; the section ends with the
//! 128-B zero tail (the release-descriptor area; both the golden and the
//! oracle carry it all-zero).
//!
//! Per-kernel ABI (the compiler side: VPUIP/IR/ops/sw_kernel.cpp
//! getKernelInfo — the attrs it attaches per op):
//!
//! | kernel | memrefs | scalar attrs | source |
//! |---|---|---|---|
//! | activation_swish | input, output | f32 beta (4 B) | sw_kernel.cpp:2319-2321 `VPU::SwishOp -> {betaValueAttr}`; oracle chunk: 2x40 + 0000803f (1.0f) then dims @+0x54 |
//! | rms_norm | input, gamma, output | f32 eps (4 B), i64 epsMode (8 B) | sw_kernel.cpp:3196-3207 `VPU::RMSOp -> {epsilonAttr, epsModeAttr}` (IntegerAttr serializes as 8-B SExtValue, FloatAttr as 4-B f32); oracle chunk: 3x40 + eps + epsMode then dims @+0x84 |
//!
//! The dims/strides convention (both oracle blobs): dims = [Z, 1, 1, 1]
//! (the FLAT element count innermost), strides IN BITS = [16, Z*16, Z*16,
//! Z*16], dimsOrder = 0x2431 (NHWC), dataType = 2 (NN_FP16), location = 2
//! (NN_CMX), isStatic = 1 — exactly the [1,1,Z] z-line row the rung-1
//! matmul chain produces and consumes.
//!
//! THE MULTI-KERNEL SECTION LAYOUT (zshv_sc_multi.blob — RMS + Swish in
//! one blob): ONE `shave.text` section; each DISTINCT kernel placed at a
//! 4-KiB boundary (rms @+0, swish @+4096, zero pad between, +128 tail);
//! the per-invocation `task.shave.range.i` VpuActKernelRanges (40 B each,
//! one per invocation, contiguous) carry text_window_base relocations
//! with the WINDOW-OFFSET ADDEND (0 / 4096) into the same section, and
//! kernel_entry stays 0x1d000000 (window-relative offset 0). The task
//! structures themselves are UNCHANGED from the golden decode
//! (docs/shave-golden-decode.md): range 40 B, invocation 96 B — the
//! invocation list is one section of n x 96 B walked by count, ONE SHV
//! work item.
//!
//! THE KERNEL PAYLOADS are the checked-out Apache-2.0 prebuilds VERBATIM
//! (sw_runtime_kernels/kernels/prebuild/act_shave_bin/): the oracle's
//! shave.text for swish is BYTE-IDENTICAL to activation_swish.4000xx.elf
//! .text (2032 B) and rms to rms_norm.4000xx.elf .text (3712 B) — unlike
//! the golden's convert (a different build of a different revision), the
//! current prebuilds match the current compiler bit-for-bit. The bytes
//! are committed as fixtures (act_{swish,rms}_text.bin, FNV-pinned below)
//! and never compiled. The shave.runtime stays the golden blob's
//! nnActEntry build (same runtime_version 0x00010009 as the current
//! prebuild nnActEntry, hardware-proven on our exec path).
//!
//! THE BARRIER PLAN extends the rung-1 chain with ONE wait/post pair per
//! act kernel (the rung-1 handoff): the invocation waits the previous
//! layer's output barrier (and b1, the input+weights barrier) and posts
//! its own barrier; the next MatMul layer's partials wait it. The act
//! kernel consumes `MmLayerPlan::out_addr` DIRECTLY (the ODU/eltwise
//! output region — the dense [1,1,Z] z-line) and writes a fresh CMX
//! region that becomes the next layer's activation.

use crate::workload::{
    build_network_metadata, build_platform_info, build_version_note, DmaDescriptor40xx, TensorRef,
    VpuManagedMappedInference, VpuMappedInference, VpuNNRTConfig, VpuTaskBarrierMap, VpuWorkItem,
    BLOB_MI_VERSION, DTYPE_FP16, ELF_LIB_ABI_VERSION,
};
use crate::workload_dpu::{
    VpuDPUInvariant, VpuDPUVariant, VpuTaskBarrierDependency, VpuTaskSchedulingBarrierConfig,
    VPU_WORKSPACE_BASE,
};
use crate::workload_dpu_gen::{
    align_up, gen_conv_invariant, gen_conv_variant, DpuCmxPlan, DpuConvSpec, DpuPostOp, DpuTaskCfg,
    DpuTaskType,
};
use crate::workload_dpu_mm::{gen_eltwise_add_invariant, gen_eltwise_add_variant, DpuMatMulSpec};
use crate::workload_shave::{
    golden_shv_rt_configs, SHAVE_KERNEL_ENTRY, SHAVE_PERF_PACKET_CMX_ADDR, SHAVE_PROFILING_BYTES,
};

/// One 4-KiB text window per DISTINCT kernel (the multi-kernel oracle's
/// placement: rms @+0, swish @+4096). Every prebuilt act kernel .text
/// here is < 4 KiB.
pub const ACT_TEXT_WINDOW_ALIGN: u64 = 4096;
/// The 128-B zero tail of every shave.params section (the release-
/// descriptor area; golden + oracle carry it all-zero).
pub const ACT_PARAMS_TAIL: usize = 128;
/// sw_params::DataType NN_FP16 (common_types.h).
pub const NN_FP16: u32 = 2;
/// sw_params::DataType NN_FP32 (common_types.h).
pub const NN_F32: u32 = 1;
/// sw_params::Location NN_CMX (common_types.h).
pub const NN_CMX: u32 = 2;
/// DimsOrder NHWC (common_types.h NDFrequentlyUsedOrders).
pub const ORDER_NHWC: u64 = 0x2431;
/// The rms_norm oracle's dimsOrder (0x4321 — the compiler's per-kernel
/// choice; both oracle blobs carry ONE value throughout).
pub const ORDER_RMS: u64 = 0x4321;
/// IE::EpsMode ADD_SUM = 3 (IE/attributes.td:76-81) — the eps-added-to-
/// the-SUM form the primitive chain (ReduceSum -> Add(eps) -> Sqrt)
/// fuses to; the oracle's rms blob carries exactly this mode.
pub const EPS_MODE_ADD_SUM: i64 = 3;
/// IE::RoPEMode INTERLEAVED = 1 (IE/attributes.td:746-750) — the rope_ilv
/// kernel's single i64 attr (sw_kernel.cpp:3285-3292).
pub const ROPE_MODE_INTERLEAVED: i64 = 1;
/// The compiler's default mask-aware softmax threshold: -64992.0
/// (f16 bits 0xfbef), packed into the padSize attr as
/// (f16bits & 0xFFFF) | (pad << 16) | (1 << 24) (sw_kernel.cpp:1355-1364;
/// the GQA oracle chunk carries exactly this word).
pub const SOFTMAX_MASK_THRESHOLD_PACKED: i64 = 0x0100_fbef;
/// The threshold as an f16 value (for the reference's lane test).
pub fn softmax_mask_threshold() -> f32 {
    crate::workload_dpu::f16_bits_to_f32_pub(0xfbef)
}

// --- the prebuilt kernels ------------------------------------------------------------

/// The prebuilt act kernels this emitter can invoke. The enum order is
/// the text-window slot assignment order for multi-kernel blobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActKernel {
    Swish,
    RmsNorm,
    /// rope_ilv — the interleaved rotary-embedding kernel (rung 4; the
    /// oracle blob /tmp/opencode/zattn_rope.blob pins its ABI: 4 memrefs
    /// input/cos/sin/output + ONE i64 attr = IE::RoPEMode, INTERLEAVED=1).
    RopeIlv,
    /// softmax_inner_mask_aware — the masked softmax (rung 4): input
    /// lanes <= the packed f16 threshold are EXCLUDED from the
    /// normalization (the causal-mask/live-prefix mechanism the GQA
    /// oracle blob uses; the threshold rides the padSize attr packed
    /// as (f16bits & 0xFFFF) | (pad << 16) | (1 << 24), sw_kernel.cpp
    /// :1355-1364).
    SoftmaxMasked,
    /// activation_exp — the elementwise exp kernel (the EXPF PROBE:
    /// expf characterization for the softmax reference, docs/expf-pins.md).
    Exp,
    /// softmax_convert_fp32 — the f16-in/f32-OUT softmax (the expf
    /// probe that reveals the softmax family's f32 exp at full
    /// precision, docs/expf-pins.md).
    SoftmaxCfp32,
    /// softmaxFp32 — the f32-in/f32-OUT softmax (the scalar-libm-expf
    /// precision probe, docs/expf-pins.md).
    SoftmaxFp32,
}

impl ActKernel {
    /// The kernel's .text bytes, verbatim from the checked-out prebuilt
    /// act_shave_bin ELF (oracle-pinned byte-identical to what the real
    /// compiler embeds).
    pub fn text(self) -> &'static [u8] {
        match self {
            ActKernel::Swish => kernel_fixture::SWISH_TEXT,
            ActKernel::RmsNorm => kernel_fixture::RMS_TEXT,
            ActKernel::RopeIlv => kernel_fixture::ROPE_ILV_TEXT,
            ActKernel::SoftmaxMasked => kernel_fixture::SOFTMAX_MASK_TEXT,
            ActKernel::Exp => kernel_fixture::EXP_TEXT,
            ActKernel::SoftmaxCfp32 => kernel_fixture::SOFTMAX_CFP32_TEXT,
            ActKernel::SoftmaxFp32 => kernel_fixture::SOFTMAX_FP32_TEXT,
        }
    }
    /// code_size = the prebuilt .text length (the range's code_size field;
    /// oracle: 0x7f0 swish / 0xe80 rms).
    pub fn code_size(self) -> u32 {
        self.text().len() as u32
    }
    /// The kernel's text-window offset inside shave.text (slot index x
    /// 4 KiB — the multi-kernel oracle's placement rule).
    pub fn window_offset(self) -> u64 {
        match self {
            ActKernel::Swish => 0,
            ActKernel::RmsNorm => ACT_TEXT_WINDOW_ALIGN,
            // NOTE: the windows are SIZE-AWARE — rope_ilv's 4400-B text
            // overflows a 4-KiB slot, so softmax starts at the next
            // 4-KiB boundary past its end (16384, not 12288).
            ActKernel::RopeIlv => 2 * ACT_TEXT_WINDOW_ALIGN,
            ActKernel::SoftmaxMasked => 4 * ACT_TEXT_WINDOW_ALIGN,
            // softmax's 10976-B text ends at 27360 -> exp starts at the
            // next 4-KiB boundary (28672 = 7 x 4096); exp's 3840-B text
            // ends at 32512 -> the convert_fp32 softmax at 32768.
            ActKernel::Exp => 7 * ACT_TEXT_WINDOW_ALIGN,
            ActKernel::SoftmaxCfp32 => 8 * ACT_TEXT_WINDOW_ALIGN,
            // cfp32's 13824-B text ends at 46592 -> softmaxFp32 at 49152.
            ActKernel::SoftmaxFp32 => 12 * ACT_TEXT_WINDOW_ALIGN,
        }
    }
    /// The dimsOrder every memref of this kernel's params carries (the
    /// oracle blobs: swish 0x2431, rms_norm 0x4321).
    pub fn dims_order(self) -> u64 {
        match self {
            ActKernel::Swish => ORDER_NHWC,
            ActKernel::RmsNorm => ORDER_RMS,
            // the rope oracle blob carries 0x4321 on every memref
            ActKernel::RopeIlv => ORDER_RMS,
            // the GQA oracle's softmax chunk carries 0x4231
            ActKernel::SoftmaxMasked => 0x4231,
            // the elementwise exp: the swish-class plain map (NHWC)
            ActKernel::Exp => ORDER_NHWC,
            ActKernel::SoftmaxFp32 => 0x4231,
            // the softmax family's dimsOrder (probe-selectable: 0x4231
            // like the mask-aware oracle, or 0x2431 NHWC)
            ActKernel::SoftmaxCfp32 => {
                if std::env::var("ZEOLITE_SM_ORDER2431").is_ok() {
                    0x2431
                } else {
                    0x4231
                }
            }
        }
    }
}

/// The parameters of ONE act-kernel invocation.
#[derive(Clone, Debug)]
pub struct ShaveActSpec {
    pub kernel: ActKernel,
    /// Element count Z (the [Z,1,1,1] flat row).
    pub n: usize,
    /// Input CMX region (the previous layer's output — the dense z-line).
    pub in_addr: u64,
    /// Output CMX region (fresh; becomes the next layer's activation).
    pub out_addr: u64,
    /// Swish: the beta scalar (f32 attr). SiLU = 1.0.
    pub beta: f32,
    /// RmsNorm: the gamma (per-channel weight) CMX region.
    pub gamma_addr: u64,
    /// RmsNorm: epsilon (f32 attr).
    pub eps: f32,
    /// RmsNorm: IE::EpsMode (i64 attr; ADD_SUM = 3).
    pub eps_mode: i64,
    /// RopeIlv: the cos cache row CMX region (n/2 elements).
    pub cos_addr: u64,
    /// RopeIlv: the sin cache row CMX region (n/2 elements).
    pub sin_addr: u64,
    /// SoftmaxMasked: the packed padSize attr ((f16bits & 0xFFFF) |
    /// (pad << 16) | (1 << 24)); default = the compiler's threshold
    /// -64992.0 (f16 0xfbef) with pad 0 -> 0x0100fbef.
    pub softmax_packed: i64,
    /// The ROW count for the row-batched act invocations (default 1 =
    /// the [n,1,1,1] flat row). rows > 1 declares [n, rows, 1, 1] —
    /// the softmax kernel normalizes each n-lane row independently
    /// (the expf-characterization probe path, docs/expf-pins.md).
    pub rows: usize,
}

impl ShaveActSpec {
    pub fn swish(n: usize, in_addr: u64, out_addr: u64) -> Self {
        Self {
            kernel: ActKernel::Swish,
            n,
            in_addr,
            out_addr,
            beta: 1.0,
            gamma_addr: 0,
            eps: 0.0,
            eps_mode: 0,
            cos_addr: 0,
            sin_addr: 0,
            softmax_packed: 0,
            rows: 1,
        }
    }
    pub fn rms_norm(n: usize, in_addr: u64, out_addr: u64, gamma_addr: u64, eps: f32) -> Self {
        Self {
            kernel: ActKernel::RmsNorm,
            n,
            in_addr,
            out_addr,
            beta: 0.0,
            gamma_addr,
            eps,
            eps_mode: EPS_MODE_ADD_SUM,
            cos_addr: 0,
            sin_addr: 0,
            softmax_packed: 0,
            rows: 1,
        }
    }

    /// The interleaved RoPE invocation (rope_ilv): one row of n elements
    /// rotated by the cos/sin row of n/2 (IE::RoPEMode INTERLEAVED = 1).
    pub fn rope_ilv(n: usize, in_addr: u64, out_addr: u64, cos_addr: u64, sin_addr: u64) -> Self {
        Self {
            kernel: ActKernel::RopeIlv,
            n,
            in_addr,
            out_addr,
            beta: 0.0,
            gamma_addr: 0,
            eps: 0.0,
            eps_mode: ROPE_MODE_INTERLEAVED,
            cos_addr,
            sin_addr,
            softmax_packed: 0,
            rows: 1,
        }
    }

    /// The mask-aware softmax invocation (softmax_inner_mask_aware):
    /// ONE row of n elements; lanes <= the threshold are excluded from
    /// the normalization (axis = the innermost, reverse-dim 0).
    pub fn softmax_masked(n: usize, in_addr: u64, out_addr: u64) -> Self {
        Self {
            kernel: ActKernel::SoftmaxMasked,
            n,
            in_addr,
            out_addr,
            beta: 0.0,
            gamma_addr: 0,
            eps: 0.0,
            // attrs: [i64 axis = 0][i64 packed padSize]
            eps_mode: 0,
            cos_addr: 0,
            sin_addr: 0,
            softmax_packed: SOFTMAX_MASK_THRESHOLD_PACKED,
            rows: 1,
        }
    }

    pub fn with_beta(mut self, beta: f32) -> Self {
        self.beta = beta;
        self
    }

    /// The row-batched invocation form ([n, rows, 1, 1]).
    pub fn with_rows(mut self, rows: usize) -> Self {
        self.rows = rows;
        self
    }

    /// The f32-in/f32-OUT softmax invocation (softmaxFp32): n f32
    /// lanes in and out.
    pub fn softmax_fp32(n: usize, in_addr: u64, out_addr: u64) -> Self {
        Self {
            kernel: ActKernel::SoftmaxFp32,
            n,
            in_addr,
            out_addr,
            beta: 0.0,
            gamma_addr: 0,
            eps: 0.0,
            eps_mode: 0,
            cos_addr: 0,
            sin_addr: 0,
            softmax_packed: SOFTMAX_MASK_THRESHOLD_PACKED,
            rows: 1,
        }
    }

    /// The f16-in/f32-OUT softmax invocation (softmax_convert_fp32):
    /// one row of n f16 lanes, n f32 outputs, the softmax attrs.
    pub fn softmax_cfp32(n: usize, in_addr: u64, out_addr: u64) -> Self {
        Self {
            kernel: ActKernel::SoftmaxCfp32,
            n,
            in_addr,
            out_addr,
            beta: 0.0,
            gamma_addr: 0,
            eps: 0.0,
            eps_mode: 0,
            cos_addr: 0,
            sin_addr: 0,
            softmax_packed: SOFTMAX_MASK_THRESHOLD_PACKED,
            rows: 1,
        }
    }

    /// The elementwise exp invocation (activation_exp): one row of n
    /// elements, no scalar attrs.
    pub fn exp(n: usize, in_addr: u64, out_addr: u64) -> Self {
        Self {
            kernel: ActKernel::Exp,
            n,
            in_addr,
            out_addr,
            beta: 0.0,
            gamma_addr: 0,
            eps: 0.0,
            eps_mode: 0,
            cos_addr: 0,
            sin_addr: 0,
            softmax_packed: 0,
            rows: 1,
        }
    }
}

/// The 40-B packed sw_params::MemRefData (common_types.h, #pragma
/// pack(1) — the CURRENT layout, 4 B longer than the golden convert
/// build's; the oracle reloc offsets pin it).
#[repr(C, packed)]
pub struct MemRefData {
    pub data_addr: u64,
    pub is_static: u32,
    pub num_dims: u32,
    pub dims_addr: u32,
    pub strides_addr: u32,
    pub data_type: u32,
    pub dims_order: u64,
    pub location: u32,
}

/// Builds ONE invocation's params chunk: (bytes, self-relative R_VPU_32
/// relocations as (offset, addend) pairs relative to the chunk start).
///
/// Layout per the oracle (see the module table): [memrefs][attrs]
/// [dims/strides arrays per memref, inputs then outputs]. The dims array
/// is [Z,1,1,1] and the strides array is IN BITS [16, Z*16 x3].
pub fn build_act_params(spec: &ShaveActSpec) -> (Vec<u8>, Vec<(u64, u64)>) {
    // dimsOrder is the compiler's PER-KERNEL choice (both oracle blobs
    // carry one value throughout): swish 0x2431, rms_norm 0x4321.
    let order = spec.kernel.dims_order();
    // softmax_convert_fp32: the f16-in/f32-OUT probe softmax — the
    // output memref carries NN_F32 with 32-bit strides (the mixed-dtype
    // path, docs/expf-pins.md). Attrs = the softmax u32 form.
    if let ActKernel::SoftmaxFp32 = spec.kernel {
        let mut attrs: Vec<u8> = Vec::new();
        let form = std::env::var("ZEOLITE_CFP32_ATTRS").unwrap_or_else(|_| "i64".into());
        match form.as_str() {
            "gqa" => {
                for v in [
                    0u32,
                    spec.softmax_packed as u32,
                    2,
                    3,
                    4,
                    4,
                    1,
                    1,
                    2,
                    2,
                    4,
                    4,
                    1,
                    1,
                    8,
                    8,
                ] {
                    attrs.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                attrs.extend_from_slice(&0i64.to_le_bytes());
                attrs.extend_from_slice(&spec.softmax_packed.to_le_bytes());
            }
        }
        return build_act_params_dt_io(
            order,
            spec.rows,
            &[(spec.in_addr, spec.n, 32, NN_F32)],
            &[(spec.out_addr, spec.n, 32, NN_F32)],
            &attrs,
        );
    }
    if let ActKernel::SoftmaxCfp32 = spec.kernel {
        let mut attrs: Vec<u8> = Vec::new();
        // the smNormalizeParams family (softmax.cpp/convert_fp32) reads
        // the serializer's IntegerAttr form — probe-selectable:
        //   i64 (default): [i64 axis][i64 packed]
        //   u32: the mask-aware kernel's form
        //   none: no attrs at all
        let form = std::env::var("ZEOLITE_CFP32_ATTRS").unwrap_or_else(|_| "i64".into());
        match form.as_str() {
            "u32" => {
                attrs.extend_from_slice(&0u32.to_le_bytes());
                attrs.extend_from_slice(&(spec.softmax_packed as u32).to_le_bytes());
                attrs.resize(64, 0);
            }
            "none" => {}
            "gqa" => {
                for v in [
                    0u32,
                    spec.softmax_packed as u32,
                    2,
                    3,
                    4,
                    4,
                    1,
                    1,
                    2,
                    2,
                    4,
                    4,
                    1,
                    1,
                    8,
                    8,
                ] {
                    attrs.extend_from_slice(&v.to_le_bytes());
                }
            }
            // ZEOLITE_CFP32_TAIL="v1,v2,..,v14": the gqa attr block with
            // a custom 14-value tail (the shape-plumbing mutation probe)
            "tail" => {
                attrs.extend_from_slice(&0u32.to_le_bytes());
                attrs.extend_from_slice(&(spec.softmax_packed as u32).to_le_bytes());
                let tail = std::env::var("ZEOLITE_CFP32_TAIL").unwrap_or_default();
                for v in tail.split(',').filter(|s| !s.is_empty()) {
                    attrs.extend_from_slice(&(v.parse::<u32>().expect("tail u32")).to_le_bytes());
                }
                attrs.resize(64, 0);
            }
            _ => {
                let axis: i64 = std::env::var("ZEOLITE_CFP32_AXIS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                attrs.extend_from_slice(&axis.to_le_bytes());
                attrs.extend_from_slice(&spec.softmax_packed.to_le_bytes());
            }
        }
        // The dims permutation is probe-selectable (ZEOLITE_CFP32_DIMS,
        // default "n111" = [n,1,1,1]): the smNormalizeParams family's
        // axis interpretation differs from the mask-aware kernel's.
        let form = std::env::var("ZEOLITE_CFP32_DIMS").unwrap_or_else(|_| "n111".into());
        let n = spec.n as i32;
        let rows = spec.rows.max(1) as i32;
        let dims: Vec<i32> = match form.as_str() {
            "111n" => vec![rows, 1, 1, n],
            "11n1" => vec![rows, 1, n, 1],
            "1n11" => vec![rows, n, 1, 1],
            "n1r1" => vec![n, 1, rows, 1],
            _ => vec![n, rows, 1, 1],
        };
        let total16 = (spec.n * spec.rows.max(1) * 16) as i64;
        let total32 = (spec.n * spec.rows.max(1) * 32) as i64;
        let in_strides: Vec<i64> = match form.as_str() {
            "111n" => vec![total16, total16, total16, 16],
            "11n1" => vec![total16, total16, (spec.n * 16) as i64, (spec.n * 16) as i64],
            "1n11" => vec![total16, (spec.n * 16) as i64, total16, total16],
            "n1r1" => vec![16, total16, total16, total16],
            _ => vec![16, (spec.n * 16) as i64, total16, total16],
        };
        let out_strides: Vec<i64> = in_strides
            .iter()
            .map(|&b| {
                if b == 16 {
                    32
                } else if b == (spec.n * 16) as i64 {
                    (spec.n * 32) as i64
                } else {
                    b * 2
                }
            })
            .collect();
        let _ = total32;
        let mut chunk_attrs = attrs;
        let mut v: Vec<u8> = Vec::new();
        let mut relocs: Vec<(u64, u64)> = Vec::new();
        let memref = |addr: u64, dtype: u32| MemRefData {
            data_addr: addr,
            is_static: 1,
            num_dims: 4,
            dims_addr: 0,
            strides_addr: 0,
            data_type: dtype,
            dims_order: order,
            location: NN_CMX,
        };
        for (addr, dtype) in [(spec.in_addr, NN_FP16), (spec.out_addr, NN_F32)] {
            let r = memref(addr, dtype);
            v.extend_from_slice(unsafe {
                std::slice::from_raw_parts(&r as *const _ as *const u8, 40)
            });
        }
        v.extend_from_slice(&chunk_attrs);
        let mut offs = Vec::new();
        for d in &dims {
            offs.push(v.len() as u64);
            v.extend_from_slice(&d.to_le_bytes());
        }
        chunk_attrs.clear();
        let _ = &mut chunk_attrs;
        let mut offs2 = Vec::new();
        for st in &in_strides {
            offs2.push(v.len() as u64);
            v.extend_from_slice(&st.to_le_bytes());
        }
        let mut offs3 = Vec::new();
        for d in &dims {
            offs3.push(v.len() as u64);
            v.extend_from_slice(&d.to_le_bytes());
        }
        let mut offs4 = Vec::new();
        for st in &out_strides {
            offs4.push(v.len() as u64);
            v.extend_from_slice(&st.to_le_bytes());
        }
        relocs.push((0x10, offs[0]));
        relocs.push((0x14, offs2[0]));
        relocs.push((0x38, offs3[0]));
        relocs.push((0x3c, offs4[0]));
        return (v, relocs);
    }
    // Memrefs in the compiler's operand order: inputs first (rms_norm's
    // gamma is an INPUT — its dims/strides land in the input group),
    // then outputs. Each entry is (CMX address, ELEMENT COUNT) — the
    // rope kernel's cos/sin memrefs are HALF the row width.
    let (ins, outs): (Vec<(u64, usize)>, Vec<(u64, usize)>) = match spec.kernel {
        ActKernel::Swish => (vec![(spec.in_addr, spec.n)], vec![(spec.out_addr, spec.n)]),
        ActKernel::RmsNorm => (
            vec![(spec.in_addr, spec.n), (spec.gamma_addr, spec.n)],
            vec![(spec.out_addr, spec.n)],
        ),
        // cos/sin are PER-OUTPUT-ELEMENT rows (n wide): out[j] uses
        // (cos[j], sin[j]) — hardware-probed (the pair's two outputs
        // read indices 2i and 2i+1). The OV frontend pre-interleaves
        // the caches (each pair's value duplicated) before the kernel;
        // our blobs store the rows pre-interleaved.
        ActKernel::RopeIlv => (
            vec![
                (spec.in_addr, spec.n),
                (spec.cos_addr, spec.n),
                (spec.sin_addr, spec.n),
            ],
            vec![(spec.out_addr, spec.n)],
        ),
        ActKernel::SoftmaxMasked => (vec![(spec.in_addr, spec.n)], vec![(spec.out_addr, spec.n)]),
        // activation_exp: NO scalar attrs (sw_kernel.cpp:1251 —
        // KernelInfo{attrs={}, ...}), input/output memrefs only.
        ActKernel::Exp => (vec![(spec.in_addr, spec.n)], vec![(spec.out_addr, spec.n)]),
        // handled by the early return above (the mixed-dtype path)
        ActKernel::SoftmaxCfp32 | ActKernel::SoftmaxFp32 => unreachable!(),
    };
    // The scalar attrs, in the compiler's KernelInfo order, each in its
    // serialized width (FloatAttr -> 4-B f32, IntegerAttr -> 8-B i64:
    // sw_kernel_rewriter.cpp addBasicAttrToVector).
    let mut attrs: Vec<u8> = Vec::new();
    match spec.kernel {
        ActKernel::Swish => attrs.extend_from_slice(&spec.beta.to_le_bytes()),
        ActKernel::RmsNorm => {
            attrs.extend_from_slice(&spec.eps.to_le_bytes());
            attrs.extend_from_slice(&spec.eps_mode.to_le_bytes());
        }
        // the single i64 RoPEMode attr (the oracle chunk's 0xa0 word)
        ActKernel::RopeIlv => attrs.extend_from_slice(&spec.eps_mode.to_le_bytes()),
        // activation_exp: NO attrs (sw_kernel.cpp:1251)
        ActKernel::Exp => {}
        // handled by the early return above (the mixed-dtype path)
        ActKernel::SoftmaxCfp32 | ActKernel::SoftmaxFp32 => unreachable!(),
        // The softmax attrs region — 64 B in the GQA oracle chunk:
        // [u32 axisParam = 0][u32 packed padSize] then 48 B the GQA
        // blob's dynamic-shape values (2,3,4,4,1,1,2,2,4,4,1,1,8,8).
        // ZEOLITE_SM_ATTRS selects the form (probe hook; u32 = the
        // hardware-probed pin — the kernel reads the two attrs as u32s):
        //   u32 (default): [u32 0][u32 packed] + zero pad to 64 B
        //   i64: [i64 0][i64 packed] (the serializer's IntegerAttr form
        //        — REJECTED on hardware: uniform 0.5 outputs)
        //   gqa: the GQA chunk's 64 B verbatim (also rejected)
        ActKernel::SoftmaxMasked => {
            let form = std::env::var("ZEOLITE_SM_ATTRS").unwrap_or_else(|_| "u32".into());
            match form.as_str() {
                "u32" => {
                    attrs.extend_from_slice(&0u32.to_le_bytes());
                    attrs.extend_from_slice(&(spec.softmax_packed as u32).to_le_bytes());
                    attrs.resize(64, 0);
                }
                "gqa" => {
                    for v in [
                        0u32,
                        spec.softmax_packed as u32,
                        2,
                        3,
                        4,
                        4,
                        1,
                        1,
                        2,
                        2,
                        4,
                        4,
                        1,
                        1,
                        8,
                        8,
                    ] {
                        attrs.extend_from_slice(&v.to_le_bytes());
                    }
                }
                _ => {
                    attrs.extend_from_slice(&0i64.to_le_bytes());
                    attrs.extend_from_slice(&spec.softmax_packed.to_le_bytes());
                }
            }
        }
    }
    build_act_params_io(order, spec.rows, &ins, &outs, &attrs)
}

/// The general params-chunk builder: [memrefs][attrs][ALL input dims
/// arrays][ALL input strides arrays][output dims][output strides]
/// (kernel_params.cpp serializeCached — pinned by the swish/rms/rope
/// oracle blobs: the rope chunk's three input dims land at +0x98/+0xa8/
/// +0xb8 with HALF-width cos/sin, its single i64 attr at +0xa0-slot
/// right after the 4 memrefs).
///
/// `rows` = 1 declares every memref [n,1,1,1] (the flat row every
/// oracle blob carries); rows > 1 declares [n,rows,1,1] — the
/// row-batched softmax probe form (each n-lane row normalized
/// independently, docs/expf-pins.md).
pub fn build_act_params_io(
    order: u64,
    rows: usize,
    ins: &[(u64, usize)],
    outs: &[(u64, usize)],
    attrs: &[u8],
) -> (Vec<u8>, Vec<(u64, u64)>) {
    let ins_dt: Vec<(u64, usize, u32, u32)> =
        ins.iter().map(|&(a, n)| (a, n, 16, NN_FP16)).collect();
    let outs_dt: Vec<(u64, usize, u32, u32)> =
        outs.iter().map(|&(a, n)| (a, n, 16, NN_FP16)).collect();
    build_act_params_dt_io(order, rows, &ins_dt, &outs_dt, attrs)
}

/// The dtype-aware params-chunk builder: each memref carries its own
/// element size in BITS and DataType enum value (the f32-output probe
/// kernels — softmax_convert_fp32, docs/expf-pins.md).
pub fn build_act_params_dt_io(
    order: u64,
    rows: usize,
    ins: &[(u64, usize, u32, u32)],
    outs: &[(u64, usize, u32, u32)],
    attrs: &[u8],
) -> (Vec<u8>, Vec<(u64, u64)>) {
    let mut v = Vec::new();
    let mut relocs = Vec::new();
    let memref = |addr: u64, dtype: u32| MemRefData {
        data_addr: addr,
        is_static: 1,
        num_dims: 4,
        dims_addr: 0, // patched by the R_VPU_32 self-reloc
        strides_addr: 0,
        data_type: dtype,
        dims_order: order,
        location: NN_CMX,
    };
    for &(addr, _, _, dtype) in ins.iter().chain(outs.iter()) {
        let r = memref(addr, dtype);
        v.extend_from_slice(unsafe { std::slice::from_raw_parts(&r as *const _ as *const u8, 40) });
    }
    v.extend_from_slice(attrs);
    let dims_of = |n: usize| -> [i32; 4] {
        if rows > 1 {
            match std::env::var("ZEOLITE_ROWS_DIM").as_deref() {
                Ok("2") => [n as i32, 1, rows as i32, 1],
                Ok("3") => [n as i32, 1, 1, rows as i32],
                _ => [n as i32, rows as i32, 1, 1],
            }
        } else {
            [n as i32, 1, 1, 1]
        }
    };
    let strides_of = |n: usize, bits: u32| -> [i64; 4] {
        let total_bits = (n * rows * bits as usize) as i64;
        if rows > 1 {
            [
                bits as i64,
                (n * bits as usize) as i64,
                total_bits,
                total_bits,
            ]
        } else {
            [
                bits as i64,
                (n * bits as usize) as i64,
                (n * bits as usize) as i64,
                (n * bits as usize) as i64,
            ]
        }
    };
    let mut dims_offs = Vec::new();
    for &(_, n, _, _) in ins {
        dims_offs.push(v.len() as u64);
        for d in dims_of(n) {
            v.extend_from_slice(&d.to_le_bytes());
        }
    }
    let mut strides_offs = Vec::new();
    for &(_, n, bits, _) in ins {
        strides_offs.push(v.len() as u64);
        for s in strides_of(n, bits) {
            v.extend_from_slice(&s.to_le_bytes());
        }
    }
    let mut out_dims_offs = Vec::new();
    for &(_, n, _, _) in outs {
        out_dims_offs.push(v.len() as u64);
        for d in dims_of(n) {
            v.extend_from_slice(&d.to_le_bytes());
        }
    }
    let mut out_strides_offs = Vec::new();
    for &(_, n, bits, _) in outs {
        out_strides_offs.push(v.len() as u64);
        for s in strides_of(n, bits) {
            v.extend_from_slice(&s.to_le_bytes());
        }
    }
    // Relocs in the SAME order (the group order), offsets from the
    // chunk start: in dims (0x10), in strides (0x14), out dims, out
    // strides — one pair per memref at m*40 + 0x10/0x14.
    for (m, &off) in dims_offs.iter().enumerate() {
        relocs.push(((m * 40 + 0x10) as u64, off));
    }
    for (m, &off) in strides_offs.iter().enumerate() {
        relocs.push(((m * 40 + 0x14) as u64, off));
    }
    for (m, &off) in out_dims_offs.iter().enumerate() {
        relocs.push((((ins.len() + m) * 40 + 0x10) as u64, off));
    }
    for (m, &off) in out_strides_offs.iter().enumerate() {
        relocs.push((((ins.len() + m) * 40 + 0x14) as u64, off));
    }
    (v, relocs)
}

/// Assembles the merged shave.params section from per-invocation chunks:
/// each chunk at a 64-B-aligned offset (the oracle's 180-B chunks land at
/// 0 / 192), one 128-B zero tail at the end. Returns (bytes, relocs)
/// with the relocs rebased to section offsets.
pub fn assemble_params_section(
    chunks: &[Vec<u8>],
    relocs: &[Vec<(u64, u64)>],
) -> (Vec<u8>, Vec<(u64, u64)>) {
    let mut section = Vec::new();
    let mut out_relocs = Vec::new();
    let mut placed: Vec<u64> = Vec::with_capacity(chunks.len());
    for c in chunks {
        let off = align_up(section.len(), 64) as u64;
        placed.push(off);
        section.resize(off as usize, 0);
        section.extend_from_slice(c);
    }
    section.resize(section.len() + ACT_PARAMS_TAIL, 0);
    for (c, r) in relocs.iter().enumerate() {
        for (off, addend) in r {
            out_relocs.push((placed[c] + off, placed[c] + addend));
        }
    }
    (section, out_relocs)
}

// --- the FFN chain --------------------------------------------------------------------

/// One layer of the FFN chain: a rung-1 z=K MatMul or a prebuilt act
/// kernel between them.
#[derive(Clone, Copy, Debug)]
pub enum FfnLayer {
    MatMul(DpuMatMulSpec),
    Swish {
        n: usize,
        beta: f32,
    },
    RmsNorm {
        n: usize,
        eps: f32,
    },
    /// activation_exp — the prebuilt elementwise exp kernel (the expf
    /// PROBE layer: no scalar attrs, input/output memrefs only —
    /// sw_kernel.cpp:1251 Case<VPU::ExpOp>). The reference arm is the
    /// host f16(exp) DIAGNOSTIC model; the softmax reference uses the
    /// exhaustively captured kernel table instead (docs/expf-pins.md).
    Exp {
        n: usize,
    },
}

impl FfnLayer {
    /// The layer's output width.
    pub fn n(&self) -> usize {
        match self {
            FfnLayer::MatMul(m) => m.n,
            FfnLayer::Swish { n, .. } | FfnLayer::RmsNorm { n, .. } | FfnLayer::Exp { n } => *n,
        }
    }
    /// The layer's input width.
    pub fn k(&self) -> usize {
        match self {
            FfnLayer::MatMul(m) => m.k,
            FfnLayer::Swish { n, .. } | FfnLayer::RmsNorm { n, .. } | FfnLayer::Exp { n } => *n,
        }
    }
}

/// The chain blob configuration.
pub struct FfnConfig<'a> {
    pub input_name: &'a str,
    pub output_name: &'a str,
    /// false (default): GEMM layers whose INPUT comes from an act kernel
    /// use the ONE-HOT row weight class (a single nonzero dyadic per
    /// row) so the f32 accumulation is one exact product —
    /// order-independent — and the chain is bit-exact vs the CPU
    /// reference by construction (the swish output's 11-bit mantissa x
    /// a 12-bit dyadic numerator is exact in f32; a full random row
    /// would make the 208-term sum order-dependent — the MNIST
    /// real-pixel class, docs/real-models.md §9). true: full random
    /// dyadic rows everywhere (the honest diagnostic — the exec
    /// harness reports the mismatch count, expected 1-ulp class).
    pub random_post_act_weights: bool,
    /// REAL WEIGHTS (the lm_head pane path, stage 22): when set, GEMM
    /// layer j's weight at [n][k] is `real_mm_weights[j][n*K + k]` (f16
    /// bits, row-major [N][K]) — the dequanted real matrix, used
    /// IDENTICALLY by the blob builder and `ffn_reference` (the honest
    /// model: real-fractional rows make the f32 accumulation
    /// order-dependent — the stage-14 GEMV-order class, envelope-gated,
    /// never bit-exact). The act-kernel integer classes do not apply.
    pub real_mm_weights: Option<&'a [Vec<u16>]>,
    /// RUNG 1b (gate c): GEMM layers whose OUTPUT feeds an act kernel
    /// use the SPARSE integer class — <=4 nonzeros in {-1, +1} per row
    /// (hot positions keyed by (j, n)) — so the row sum stays an
    /// integer <= 4*max|x| with K in the thousands. The rung-2 dense
    /// {-1,0,1} class overflows the swish kernel's pinned input band
    /// ([0, +-2048] f16-exact integers; pinned bit-exact only on
    /// [-32, 31]) at LLM widths: a 1536-term dense row of +-1 x
    /// integer inputs reaches the hundreds and the model leaves the
    /// probed domain. The FULL-WIDTH FFN gate (up 1536->8960, swish,
    /// down 8960->1536) sets this — the same class workload_layer.rs's
    /// Wup uses ("Wup rows carry <=8 nonzeros in {-1,0,1}: |up_out| <=
    /// 16 — inside the swish kernel's probed integer band").
    pub sparse_feeds_act: bool,
}

impl<'a> Default for FfnConfig<'a> {
    fn default() -> Self {
        Self {
            input_name: "input",
            output_name: "output",
            random_post_act_weights: false,
            sparse_feeds_act: false,
            real_mm_weights: None,
        }
    }
}

/// The weight of GEMM layer `j` (the FLAT layer index) at [n][k], shared
/// by the blob builder and the CPU reference.
///
/// - A layer whose OUTPUT feeds an act kernel (Swish/RMSNorm) uses the
///   INTEGER class {-1, 0, 1} dense: with the integer chain inputs the
///   row is an EXACT INTEGER — the domain where the swish model is
///   hardware-pinned bit-exact (non-integer dyadic rows hit the
///   kernel-expf 1-ulp class).
/// - A layer whose INPUT comes from an act kernel uses the ONE-HOT row
///   class (a single nonzero dyadic per row) so the f32 accumulation is
///   one exact product — order-independent — UNLESS
///   `random_post_act_weights` (the honest diagnostic).
/// - Every other layer uses the rung-1 dyadic class.
pub fn ffn_weight(layers: &[FfnLayer], j: usize, n: usize, k: usize, cfg: &FfnConfig) -> f32 {
    // REAL WEIGHTS (stage 22): the dequanted f16 matrix — returned as
    // the exact f32 value of the f16 bits (lossless; the emission sites
    // round-trip it back to the SAME bits, the reference multiplies the
    // exact value). Dimension-checked once per call — cheap and catches
    // pad/shape mistakes at build time.
    if let Some(ws) = cfg.real_mm_weights {
        let w = &ws[j];
        assert_eq!(
            w.len(),
            layers[j].n() * layers[j].k(),
            "real weight matrix {j}: {} elements != {}x{} (row-major [N][K] required)",
            w.len(),
            layers[j].n(),
            layers[j].k()
        );
        return crate::workload_dpu::f16_bits_to_f32_pub(w[n * layers[j].k() + k]);
    }
    let feeds_act = layers
        .get(j + 1)
        .map(|l| {
            matches!(
                l,
                FfnLayer::Swish { .. } | FfnLayer::RmsNorm { .. } | FfnLayer::Exp { .. }
            )
        })
        .unwrap_or(false);
    if feeds_act {
        if cfg.sparse_feeds_act {
            // RUNG 1b — the SPARSE integer class: <=4 nonzeros in
            // {-1, +1} per row, hot positions keyed by (j, n) only (the
            // same key discipline as the one-hot class — k must not
            // move the hot slots). |row| <= 4*max|x| for ANY K — the
            // full-width FFN's swish-input band (workload_layer.rs's
            // Wup class).
            let row_len = layers[j].k();
            let mut state =
                (j as u32).wrapping_mul(0x27D4_EB2F) ^ (n as u32).wrapping_mul(0x9E37_79B9);
            let mut w = 0.0f32;
            for _ in 0..4 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state ^= state >> 13;
                let hot = (state as usize) % row_len;
                let val = if (state >> 31) & 1 == 1 { 1.0 } else { -1.0 };
                if hot == k {
                    w += val;
                }
            }
            return w;
        }
        // Dense {-1, 0, 1}: the row is an integer (exact in f16 up to
        // +/-2048; the chain asserts the row bound).
        let mut state = (j as u32).wrapping_mul(0x27D4_EB2F)
            ^ (n as u32).wrapping_mul(0x9E37_79B9)
            ^ (k as u32).wrapping_mul(0x85EB_CA6B);
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state ^= state >> 13;
        return match (state >> 3) % 3 {
            0 => -1.0,
            1 => 1.0,
            _ => 0.0,
        };
    }
    let post_act = j > 0
        && matches!(
            layers[j - 1],
            FfnLayer::Swish { .. } | FfnLayer::RmsNorm { .. } | FfnLayer::Exp { .. }
        );
    if post_act && !cfg.random_post_act_weights {
        // One-hot row: the single nonzero at a per-ROW position (keyed
        // by (j, n) ONLY — k must not move the hot slot), a nonzero
        // dyadic in [-8, 8) x 2^-8.
        let mut state = (j as u32).wrapping_mul(0x27D4_EB2F) ^ (n as u32).wrapping_mul(0x9E37_79B9);
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state ^= state >> 13;
        let hot = (state as usize) % layers[j].k();
        if k != hot {
            return 0.0;
        }
        let mut num = ((state >> 8) % 17) as i32 - 8;
        if num == 0 {
            num = 1;
        }
        return num as f32 / 256.0;
    }
    // The rung-1 dyadic class, keyed by the MATMUL-layer counter.
    let mm_idx = layers[..=j]
        .iter()
        .filter(|l| matches!(l, FfnLayer::MatMul(_)))
        .count()
        - 1;
    crate::workload_dpu_mm::mm_weight(mm_idx, n, k)
}

/// The RMS gamma (per-channel weight), dyadic so gate (b)'s arithmetic
/// is exact up to the kernel's own ops: (256 + 16*(i mod 17)) x 2^-8.
pub fn ffn_gamma(i: usize) -> f32 {
    (256 + 16 * (i % 17)) as f32 / 256.0
}

// --- the CPU references ---------------------------------------------------------------

/// The Swish kernel model, HARDWARE-PINNED (2026-11-28, exec-shave-act
/// probes on /dev/accel/accel0 — see docs/shave-act-decode.md):
/// sigmoid in f32 (1/(1+exp(-x))), the sigmoid ROUNDED TO F16 WITH FTZ
/// (an f16-subnormal sigmoid flushes to signed zero — hw gives -0.0 for
/// x <= -10 where the true swish is ~-4.5e-4), then the product x*s in
/// f32 with ONE RNE round to f16.
///
/// THE EXHAUSTIVE PIN (2026-11-28, docs/expf-pins.md): at beta = 1.0
/// (SiLU — every blob this tree emits) the reference consults the
/// EXHAUSTIVE 65536-entry hardware table (`kernel_fixture::SWISH_F16_TABLE`,
/// captured over the full f16 domain): bit-exact on ALL inputs by
/// construction — including the fractional band where the kernel's
/// expf diverges from the host formula in a 1-2 ulp class (4293
/// inputs) and the output-FTZ class (4090 inputs). The formula model
/// below remains the beta != 1 fallback and agrees with the table on
/// every INTEGER input (the rung-2 pinned band).
pub fn swish_reference(x: u16, beta: f32) -> u16 {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    if beta == 1.0 {
        let i = 2 * x as usize;
        return u16::from_le_bytes([
            kernel_fixture::SWISH_F16_TABLE[i],
            kernel_fixture::SWISH_F16_TABLE[i + 1],
        ]);
    }
    let xf = f16(x);
    let sig = 1.0f32 / (1.0f32 + (-beta * xf).exp());
    let mut s = to_f16(sig);
    if (s >> 10) & 0x1f == 0 && (s & 0x3ff) != 0 {
        s &= 0x8000; // FTZ: f16-subnormal sigmoid -> signed zero
    }
    to_f16(xf * f16(s))
}

/// The rms_norm kernel's FAST RECIPROCAL SQRT (hardware-pinned
/// 2026-11-28, docs/expf-pins.md): the symtab names
/// `fast_rqt_impl<If,i,2/4>` — empirically the CLASSIC bit-hack rsqrt
/// (the 0x5f3759df-class magic, exact value immaterial at f16
/// precision) followed by TWO Newton-Raphson refinements in f32:
/// `y = y*(1.5 - 0.5*x*y*y)`. Fit on 108 (acc, ir) hardware samples
/// (108/108) including the accs where it rounds one f16 ulp off
/// `f16(1/sqrt(acc))` — the residual that broke the rung-5
/// --random layer gate at the rms boundary (the integer-contract rows
/// never left the exact band). The 4-iteration variant fits 106/108 —
/// the kernel's 256-wide rows use the 2-iteration form.
pub fn fast_rqt(x: f32) -> f32 {
    let y = f32::from_bits(0x5f37_59dfu32.wrapping_sub(x.to_bits() >> 1));
    let half_x = 0.5f32 * x;
    let y2 = y * y;
    let y = y * (1.5f32 - half_x * y2);
    let y2 = y * y;
    y * (1.5f32 - half_x * y2)
}

/// The RMSNorm kernel model (epsMode ADD_SUM), HARDWARE-PINNED
/// (2026-11-28, exec-shave-act rms@1536 direct probe, 1536/1536; the
/// multiply ORDER pinned by the rung-3 rms@256 probe — see below):
/// `acc` is the row's f32 sum of squares + eps (exact for integer
/// inputs under any order), r = sqrtf(acc), the kernel rounds the
/// RECIPROCAL 1/r TO F16 — via the kernel's OWN fast_rqt (the
/// bit-hack + 2-Newton rsqrt above, NOT the exact 1/sqrt: they differ
/// by one f16 ulp on a measured ~2% of accs, e.g. acc = 736.4177) —
/// and the product x*(1/r) TO F16 BEFORE the gamma multiply, then
/// out = f16(f16(x*ir) * gamma). The f16
/// reciprocal step is what a plain f32 division misses (85/1536
/// 1-ulp mismatches before the pin); the ORDER pin (f16(x*ir)*g, not
/// x*g*ir — they differ on ~12% of a 256-wide row, 32/256 on the
/// rms@256 probe, 0/256 after) came from the rung-3 decode-window work
/// (docs/decode-window.md §3): at 1536 the two orders coincided on the
/// gate's dataset, which is why the first pin missed it.
pub fn rms_reference(x: u16, gamma: u16, acc: f32) -> u16 {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let xf = f16(x);
    let ir = f16(to_f16(fast_rqt(acc)));
    to_f16(f16(to_f16(xf * ir)) * f16(gamma))
}

/// The interleaved-RoPE reference (rope_ilv), one row: pair (2i, 2i+1)
/// rotated by (cos[i], sin[i]):
///   out[2i]   = x[2i]*cos[i] - x[2i+1]*sin[i]
///   out[2i+1] = x[2i+1]*cos[i] + x[2i]*sin[i]
/// The f16 rounding model is probe-selectable (the rung-2 method):
/// model 1 (the HARDWARE PIN, probed bit-exact 256/256 on finite
/// random f16): TRUE f16 arithmetic — each product rounded to f16,
/// then the add/sub as an IEEE f16 op (exact difference of two f16 in
/// f32, one RNE round). model 0 (f32 products + ONE round) coincides
/// on the integer x dyadic gate dataset but diverges on ~1/3 of
/// arbitrary f16 rows (173/256 on the probe) — it is NOT the kernel.
/// Non-finite inputs are outside the pinned domain (the kernel
/// saturates to +-inf where f32 arithmetic yields NaN).
pub fn rope_reference(x_row: &[u16], cos: &[u16], sin: &[u16], model: u32) -> Vec<u16> {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    // cos/sin are PER-OUTPUT-ELEMENT rows (hardware-probed): out[j]
    // uses (cos[j], sin[j]); pair i's two outputs read 2i and 2i+1.
    assert_eq!(x_row.len(), cos.len());
    assert_eq!(cos.len(), sin.len());
    let mut out = vec![0u16; x_row.len()];
    for i in 0..x_row.len() / 2 {
        let (a, b) = (f16(x_row[2 * i]), f16(x_row[2 * i + 1]));
        let (ce, se) = (f16(cos[2 * i]), f16(sin[2 * i]));
        let (co, so) = (f16(cos[2 * i + 1]), f16(sin[2 * i + 1]));
        let (even, odd) = match model {
            0 => (to_f16(a * ce - b * se), to_f16(b * co + a * so)),
            1 => (
                to_f16(f16(to_f16(a * ce)) - f16(to_f16(b * se))),
                to_f16(f16(to_f16(b * co)) + f16(to_f16(a * so))),
            ),
            _ => panic!("unknown rope model {model}"),
        };
        out[2 * i] = even;
        out[2 * i + 1] = odd;
    }
    out
}

/// The activation_exp kernel's f16 exp, EXHAUSTIVELY captured over the
/// full f16 domain (`kernel_fixture::EXP_F16_TABLE`, docs/expf-pins.md):
/// THE exp the softmax reference must use — the kernel's own expf (not
/// the host's) decides the f16 rounding of every lane's exp, and the
/// pinned softmax model rounds each exp to f16 before the sum, so the
/// table entry IS the lane's contribution. The kernel expf is exact on
/// integer args and carries the recorded ~2e-4 fractional bias class
/// (4416 inputs where it rounds 1 ulp off the host).
pub fn kernel_exp_f16(arg: u16) -> u16 {
    let i = 2 * arg as usize;
    u16::from_le_bytes([
        kernel_fixture::EXP_F16_TABLE[i],
        kernel_fixture::EXP_F16_TABLE[i + 1],
    ])
}

/// The mask-aware softmax reference (softmax_inner_mask_aware), one
/// row: lanes with value <= the threshold (-64992.0) are MASKED —
/// excluded from the max/sum and (per the padSize semantics,
/// "wrote with 0 on output") read as zero on the output. The f16
/// rounding model is probe-selectable:
///   model 0 (the pin candidate): f32 exp, f32 sum in lane order, the
///   quotient in f32, ONE RNE round to f16 per lane.
///   model 1: the exp arguments/sums rounded to f16 at each stage.
pub fn softmax_mask_reference(row: &[u16], model: u32) -> Vec<u16> {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let thr = softmax_mask_threshold();
    let vals: Vec<f32> = row.iter().map(|&h| f16(h)).collect();
    let live: Vec<usize> = (0..row.len()).filter(|&j| vals[j] > thr).collect();
    let mut out = vec![0u16; row.len()];
    if live.is_empty() {
        return out;
    }
    let m = live
        .iter()
        .map(|&j| vals[j])
        .fold(f32::NEG_INFINITY, f32::max);
    // THE PIN (hardware-fitted on three captured rows): the ARGUMENT
    // (x - max) rounds to f16, each exp is the KERNEL'S OWN expf
    // rounded to f16 (the exhaustive activation_exp table — the
    // fractional-arg residual class is closed, docs/expf-pins.md),
    // the sum accumulates the f16 exps in f32 (exact for f16
    // addends — order-independent), the quotient is one f16 round
    // with FTZ on subnormal results. n=8 (the attention window) was
    // bit-exact on every dataset run before the table; the table
    // closes the fractional-arg band on ALL widths.
    let ftz16 = |h: u16| -> u16 {
        if h & 0x7c00 == 0 {
            h & 0x8000
        } else {
            h
        }
    };
    let exps: Vec<u16> = live
        .iter()
        .map(|&j| {
            let arg = to_f16(vals[j] - m);
            // THE EXP PIN (docs/expf-pins.md): the kernel's OWN expf
            // (the activation_exp-class implementation, exhaustively
            // captured in the table), NOT the host exp — the kernel's
            // ~2e-4 fractional bias flips the f16 rounding on 4416
            // args. Subnormal exps are 0 in the table (FTZ).
            ftz16(kernel_exp_f16(arg))
        })
        .collect();
    let sum: f32 = match model {
        0 => {
            let mut s = 0.0f32;
            for e in &exps {
                s += f16(*e);
            }
            s
        }
        // m1: the plain f32 model (kept as the rejected probe variant)
        1 => exps.iter().map(|e| f16(*e)).sum(),
        _ => panic!("unknown softmax model {model}"),
    };
    let ftz = |h: u16| -> u16 {
        if h & 0x7c00 == 0 {
            h & 0x8000
        } else {
            h
        }
    };
    for (k, &j) in live.iter().enumerate() {
        let e = match model {
            0 | 1 => f16(exps[k]),
            _ => unreachable!(),
        };
        out[j] = if sum == 0.0 { 0 } else { ftz(to_f16(e / sum)) };
    }
    out
}

/// The chain CPU reference under the actual dataflow's numerics: MatMul
/// layers via the split-aware exact GEMV (rung 1), act layers via the
/// pinned kernel models.
pub fn ffn_reference(layers: &[FfnLayer], input_f16: &[u16], cfg: &FfnConfig) -> Vec<u16> {
    let f16 = crate::workload_dpu::f16_bits_to_f32_pub;
    let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
    let mut x: Vec<u16> = input_f16.to_vec();
    for (j, layer) in layers.iter().enumerate() {
        match layer {
            FfnLayer::MatMul(mm) => {
                assert_eq!(x.len(), mm.k, "layer {j} input width");
                let chunks = mm.k_chunks();
                let feeds_act = layers
                    .get(j + 1)
                    .map(|l| {
                        matches!(
                            l,
                            FfnLayer::Swish { .. }
                                | FfnLayer::RmsNorm { .. }
                                | FfnLayer::Exp { .. }
                        )
                    })
                    .unwrap_or(false);
                let mut partials: Vec<Vec<u16>> = Vec::with_capacity(chunks.len());
                let mut off = 0usize;
                for &c in &chunks {
                    let mut p = vec![0u16; mm.n];
                    for n in 0..mm.n {
                        let mut acc = 0.0f32;
                        for k in 0..c {
                            acc += ffn_weight(layers, j, n, off + k, cfg) * f16(x[off + k]);
                        }
                        if feeds_act {
                            // The integer-row contract: the act kernel's
                            // model is pinned on INTEGER inputs, and f16
                            // keeps integers exact only to +/-2048.
                            assert!(
                                acc.abs() <= 2048.0 && acc.fract() == 0.0,
                                "row {n} of layer {j} is {acc} — not an f16-exact integer \
                                 (shrink the integer weight class)"
                            );
                        }
                        p[n] = to_f16(acc);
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
                x = y;
            }
            FfnLayer::Swish { beta, .. } => {
                x = x.iter().map(|&h| swish_reference(h, *beta)).collect();
            }
            FfnLayer::RmsNorm { eps, .. } => {
                // The row-wide f32 sum of squares, SEQUENTIAL order,
                // then + eps once.
                let mut acc = 0.0f32;
                for &h in &x {
                    let xf = f16(h);
                    acc += xf * xf;
                }
                acc += eps;
                x = x
                    .iter()
                    .enumerate()
                    .map(|(i, &h)| {
                        let g = to_f16(ffn_gamma(i));
                        rms_reference(h, g, acc)
                    })
                    .collect();
            }
            // The DIAGNOSTIC host model (f16(exp(x)) in f32, one round):
            // the probe harness only needs the dump; the softmax
            // reference uses the captured kernel table.
            FfnLayer::Exp { .. } => {
                x = x
                    .iter()
                    .map(|&h| {
                        let xf = f16(h);
                        to_f16(xf.exp())
                    })
                    .collect();
            }
        }
    }
    x
}

// --- the blob -------------------------------------------------------------------------

/// Emits the FFN chain as one blob: DPU MatMul layers (the rung-1 z=K
/// form, K-split + eltwise like the compiler's own blob) with prebuilt
/// SHAVE act kernels barrier-chained between them, intermediates
/// CMX-resident.
///
/// Topology (virtual barrier ids, identity real-id map):
///
/// ```text
/// list 0.0 (DDR DMA):
///   d0/d1: the SHAVE range/invocation lists -> CMX; d2: tick -> b0
///   (enqueues the DPU work items AND the SHV work item); d3: user input
///   -> layer-0 act (cons b0, prod b1); per partial: KG data + table
///   (prod b1); per rms layer: gamma (prod b1)
/// DPU work items (enqueued at b0, one per MatMul layer):
///   layer j partials chained via next_sram_job; wait b1 | b_prev(j),
///   post b_part(j) (split) or b_out(j)
/// SHV work item (enqueued at b0, invocation list walked by count):
///   act invocation i (dataflow order): wait b1 | b_prev(i), post
///   b_act(i) — in = the previous layer's out region, out = a fresh
///   region (the next layer's activation)
/// list 0.1 (CMX DMA):
///   e0: last layer's output -> user output (cons b_last, prod b_final)
/// ```
pub fn build_ffn_blob(layers: &[FfnLayer], cfg: &FfnConfig) -> Vec<u8> {
    assert!(!layers.is_empty(), "at least one layer");
    for (j, layer) in layers.iter().enumerate() {
        if j > 0 {
            assert_eq!(
                layers[j - 1].n(),
                layer.k(),
                "chain: layer {j}'s K must equal layer {}'s N",
                j - 1
            );
            assert!(
                layer.k() % 16 == 0,
                "chain: intermediate width must be a multiple of 16"
            );
        }
        if let FfnLayer::MatMul(mm) = layer {
            assert!(
                mm.k % 16 == 0 || mm.k <= 16,
                "layer {j}: K must be a multiple of 16"
            );
            assert!(mm.k <= 16383, "layer {j}: K exceeds the 14-bit z fields");
            assert!(mm.k_chunks().len() <= 2, "layer {j}: >2 K-chunks");
        }
    }

    // --- the CMX plan (bump after the golden map, 64-B aligned) ------------------
    // The K-/N-chunk tables first (pure functions of the layers).
    let chunks: Vec<Vec<usize>> = layers
        .iter()
        .map(|l| match l {
            FfnLayer::MatMul(m) => m.k_chunks(),
            _ => vec![],
        })
        .collect();
    // RUNG 1b — the streamed layers' N-chunk tables (DpuMatMulSpec::
    // stream = Some(chunk_n); the resident layers keep n_chunks empty).
    let n_chunks: Vec<Vec<usize>> = layers
        .iter()
        .map(|l| match l {
            FfnLayer::MatMul(m) => m.stream.map(|_| m.n_chunks()).unwrap_or_default(),
            _ => vec![],
        })
        .collect();
    let any_stream = n_chunks.iter().any(|c| !c.is_empty());
    // The bump cursor in a Cell so the budget asserts can read it while
    // the `next` allocator closure is live.
    //
    // THE PROFILING-OVERFLOW FLOOR (hardware-probed 2026-11-28): the DPU
    // profiling buffer is 1024 B at CMX 0x40218000 with 32 B written PER
    // WORKLOAD (VPUIP/utils.hpp:44-45, HW_DPU_PROFILING_BUFFER_SIZE /
    // HW_DPU_PROFILING_SIZE_BYTES_40XX — the constant the compiler's own
    // SplitLargeInvariants threshold derives from), and the writes
    // CONTINUE PAST the buffer's 32 entries: a 50-workload chain
    // corrupts the bump region from 0x18000 + 32*w (a 50-chunk stream's
    // act region at 0x18600 was clobbered by workload 49's entry —
    // chunks 49+ computed on the corrupted activation; the same chain
    // after a leading layer passed because its streamed act was layer
    // 0's ODU region, not the 0x18600 input). The plan must therefore
    // start above the overflow whenever the workload count exceeds the
    // buffer's 32 entries — the fixed map head (0x18600) already covers
    // every resident chain (<= 32 workloads).
    let n_dpu_workloads: usize = layers
        .iter()
        .enumerate()
        .map(|(j, l)| match l {
            FfnLayer::MatMul(_) => {
                let base = if n_chunks[j].is_empty() {
                    chunks[j].len()
                } else {
                    n_chunks[j].len() * chunks[j].len()
                };
                base + usize::from(chunks[j].len() > 1)
            }
            _ => 0,
        })
        .sum();
    let cursor0 = (0x18000u64 + align_up(32 * n_dpu_workloads, 64) as u64).max(0x18600);
    let cursor = std::cell::Cell::new(cursor0);
    let next = |size: usize| -> u64 {
        let a = VPU_WORKSPACE_BASE + cursor.get();
        cursor.set(cursor.get() + align_up(size.max(64), 64) as u64);
        a
    };
    let k0 = layers[0].k();
    let act0 = next(k0 * 2);
    let mut act_regions: Vec<u64> = Vec::with_capacity(layers.len());
    act_regions.push(act0);
    for (j, layer) in layers.iter().enumerate() {
        if let FfnLayer::MatMul(mm) = layer {
            if mm.stream.is_some() {
                assert!(
                    mm.m <= 1,
                    "layer {j}: streamed layers are the M=1 GEMV form (the oracle's \
                     streaming schedule has no M>1 example)"
                );
                let n_panes = mm.n.div_ceil(8192);
                let pane_w = mm.n / n_panes.max(1);
                assert!(
                    mm.n % n_panes == 0 && pane_w % mm.stream.unwrap() == 0 && pane_w <= 8192,
                    "layer {j}: streamed N={} does not split into <=8192-wide te panes \
                     at chunk {} (the te z fields are 13-bit)",
                    mm.n,
                    mm.stream.unwrap()
                );
            }
        }
    }
    // The SHARED double-buffered slot pairs (the oracle's KG data slots
    // at CMX+0x20000/+0x98000 and table slots at +0x110000/+0x118000,
    // one pair reused by every chunk of every streamed layer — sized to
    // the largest chunk x K-chunk product over the chain; the barrier
    // chain serializes the layers' slot use, layer j's first re-fill
    // gated on b_out(j-1)).
    let max_data_slot = layers
        .iter()
        .zip(&chunks)
        .zip(&n_chunks)
        .filter_map(|((l, kchs), nchs)| match l {
            FfnLayer::MatMul(m) if !nchs.is_empty() => {
                // ONE chunk's KG data (the slot is re-filled per chunk —
                // the double-buffered pair holds two chunks at a time).
                Some(kchs.iter().copied().max().unwrap() * m.stream.unwrap() * 2)
            }
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let max_table_slot = n_chunks
        .iter()
        .flatten()
        .map(|c| align_up(*c, 16) * 16)
        .max()
        .unwrap_or(0);
    let mut data_slots = [0u64; 2];
    let mut table_slots = [0u64; 2];
    if any_stream {
        data_slots = [next(max_data_slot), next(max_data_slot)];
        table_slots = [next(max_table_slot), next(max_table_slot)];
    }
    // Per-layer plan pieces.
    struct LayerPlan {
        #[allow(dead_code)]
        act_addr: u64,
        partials: Vec<DpuCmxPlan>,
        out_addr: u64,
        act: Option<ShaveActSpec>,
        gamma_addr: u64,
        /// Streamed layers: the per-chunk te slices (within-pane z0 per
        /// FLAT chunk index = partial-major, n-chunk-minor) + the pane
        /// width (te_dim z = pane_w-1; the pane base is baked into each
        /// chunk's odu_out_addr).
        stream_z0: Vec<u32>,
        pane_w: usize,
        /// Streamed K-split layers: the per-partial ODU output regions
        /// (the eltwise operands).
        out_p: Vec<u64>,
    }
    let mut plans: Vec<LayerPlan> = Vec::with_capacity(layers.len());
    let mut gamma_regions: Vec<Option<(u64, usize)>> = Vec::with_capacity(layers.len()); // (addr, layer)
    for (j, layer) in layers.iter().enumerate() {
        let act_addr = act_regions[j];
        match layer {
            FfnLayer::MatMul(mm) if mm.stream.is_some() => {
                // RUNG 1b — the streamed layer: N chunked through the
                // shared double-buffered KG slot pairs, one
                // invariant+variant per FLAT chunk (partial-major,
                // n-chunk-minor) chained via next_sram_job like the
                // oracle's 14-variant chain. The ODU output lands by te
                // SLICE: each chunk's te_beg/te_end z address its
                // within-pane slice of the (per-partial) output region —
                // the same te_beg-z mechanism the oracle uses for its
                // per-cluster N-slices — with the region split into
                // <=8192-wide PANES because the te z fields are 13-bit
                // (N=8960 = 2 panes x 4480, exactly the oracle's own
                // chunk-buffer width).
                let s = chunks[j].len();
                let nc = n_chunks[j].len();
                let n_panes = mm.n.div_ceil(8192);
                let pane_w = mm.n / n_panes;
                let out_p: Vec<u64> = (0..s).map(|_| next(align_up(mm.n, 16) * 2)).collect();
                let out_addr = if s > 1 {
                    next(align_up(mm.n, 16) * 2)
                } else {
                    out_p[0]
                };
                let mut partials = Vec::with_capacity(s * nc);
                let mut stream_z0 = Vec::with_capacity(s * nc);
                let mut k_off = 0usize;
                for (p, &kch) in chunks[j].iter().enumerate() {
                    for c in 0..nc {
                        let f = partials.len();
                        let o = c * mm.stream.unwrap(); // global output offset
                        let pane = o / pane_w;
                        partials.push(DpuCmxPlan {
                            invariant_addr: 0x4020_6540, // patched below (bump base when streamed)
                            invariant_count: 0,
                            variant_addr: 0x4020_ca40,
                            variant_count: 0,
                            // partial p reads the act at its K offset
                            // (the resident K-split rule).
                            act_addr: act_addr + (k_off * 2) as u64,
                            act_region_bytes: kch * 2,
                            // the chunk's ODU target: the partial's out
                            // region + the pane base.
                            odu_out_addr: out_p[p] + (pane * pane_w * 2) as u64,
                            // the double-buffered KG slots (the oracle's
                            // +0x20000/+0x98000 pair).
                            wt_base: data_slots[f % 2] - 0x240,
                            kg_data_off: 0x240,
                            kg_table_addr: table_slots[f % 2],
                            wt_sparse: false,
                        });
                        stream_z0.push((o % pane_w) as u32);
                    }
                    k_off += kch;
                }
                let _ = k_off;
                plans.push(LayerPlan {
                    act_addr,
                    partials,
                    out_addr,
                    act: None,
                    gamma_addr: 0,
                    stream_z0,
                    pane_w,
                    out_p,
                });
                act_regions.push(out_addr);
            }
            FfnLayer::MatMul(mm) => {
                let s = chunks[j].len();
                let mut partials = Vec::with_capacity(s);
                let mut k_off = 0usize;
                for &chunk in &chunks[j] {
                    let p_act = act_addr + (k_off * 2) as u64;
                    let odu = next(align_up(mm.n, 16) * 2);
                    let kg_count = align_up(mm.n.max(1), 16);
                    let kg_table = next(kg_count * 16);
                    let kg_data = next(kg_count * chunk * 2);
                    partials.push(DpuCmxPlan {
                        invariant_addr: 0x4020_6540,
                        invariant_count: 0,
                        variant_addr: 0x4020_ca40,
                        variant_count: 0,
                        act_addr: p_act,
                        act_region_bytes: chunk * 2,
                        odu_out_addr: odu,
                        wt_base: kg_data - 0x240,
                        kg_data_off: 0x240,
                        kg_table_addr: kg_table,
                        wt_sparse: false,
                    });
                    k_off += chunk;
                }
                let out_addr = if s > 1 {
                    next(align_up(mm.n, 16) * 2)
                } else {
                    partials[0].odu_out_addr
                };
                plans.push(LayerPlan {
                    act_addr,
                    partials,
                    out_addr,
                    act: None,
                    gamma_addr: 0,
                    stream_z0: vec![],
                    pane_w: 0,
                    out_p: vec![],
                });
                act_regions.push(out_addr);
            }
            FfnLayer::Swish { n, beta } => {
                let out = next(align_up(*n, 16) * 2);
                plans.push(LayerPlan {
                    act_addr,
                    partials: vec![],
                    out_addr: out,
                    act: Some(ShaveActSpec::swish(*n, act_addr, out).with_beta(*beta)),
                    gamma_addr: 0,
                    stream_z0: vec![],
                    pane_w: 0,
                    out_p: vec![],
                });
                act_regions.push(out);
            }
            FfnLayer::RmsNorm { n, eps } => {
                // ZEOLITE_FFN_RMS_ROWS: the row-batched rms probe form
                // ([n, rows, 1, 1] — each row normalized independently,
                // one acc per row; the fast_rqt characterization path,
                // docs/expf-pins.md).
                let rms_rows = std::env::var("ZEOLITE_FFN_RMS_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1);
                let out = next(align_up(*n, 16) * rms_rows * 2);
                let gamma = next(*n * 2);
                gamma_regions.push(Some((gamma, j)));
                plans.push(LayerPlan {
                    act_addr,
                    partials: vec![],
                    out_addr: out,
                    act: Some(
                        ShaveActSpec::rms_norm(*n, act_addr, out, gamma, *eps).with_rows(rms_rows),
                    ),
                    gamma_addr: gamma,
                    stream_z0: vec![],
                    pane_w: 0,
                    out_p: vec![],
                });
                act_regions.push(out);
            }
            FfnLayer::Exp { n } => {
                let out = next(align_up(*n, 16) * 2);
                plans.push(LayerPlan {
                    act_addr,
                    partials: vec![],
                    out_addr: out,
                    act: Some(ShaveActSpec::exp(*n, act_addr, out)),
                    gamma_addr: 0,
                    stream_z0: vec![],
                    pane_w: 0,
                    out_p: vec![],
                });
                act_regions.push(out);
            }
        }
    }
    // The SHAVE task-structure CMX copies (after the data regions).
    let n_acts = plans.iter().filter(|p| p.act.is_some()).count();
    let range_cmx = next(40 * n_acts);
    let invo_cmx = next(96 * n_acts);
    assert!(
        cursor.get() <= 0x168000 - 64,
        "CMX budget exceeded: the chain needs {} bytes of the 1440-KiB workspace \
         (the WEIGHTS are the budget — resident GEMMs need N*K*2 bytes; stream them via \
         DpuMatMulSpec::stream, the rung-1b mechanism)",
        cursor.get()
    );

    // --- the constant section: per-partial KG data + tables, gammas ----------------
    let mut constant: Vec<u8> = Vec::new();
    // The tick DMA's scratch word pair lives at constant end-64 (the
    // rung-1 convention) — reserve it even for a pure-act chain (no
    // weights, no gammas).
    constant.resize(64, 0);
    struct KgPlacement {
        kg_data_off: usize,
        kg_table_off: usize,
    }
    let mut kg: Vec<Vec<KgPlacement>> = Vec::with_capacity(layers.len());
    for (j, layer) in layers.iter().enumerate() {
        let mut pj = Vec::new();
        if let FfnLayer::MatMul(mm) = layer {
            if !n_chunks[j].is_empty() {
                // RUNG 1b — the streamed constant layout: one KG data +
                // table pair PER FLAT CHUNK, the chunk's rows = output
                // channels [c*chunk_n, (c+1)*chunk_n) of partial p's
                // K-range (the re-fill DMA fetches exactly this pair
                // into the double-buffered slot).
                let nc = n_chunks[j].len();
                let chunk_n = mm.stream.unwrap();
                let mut k_off = 0usize;
                for &kch in &chunks[j] {
                    for c in 0..nc {
                        let kg_count = chunk_n;
                        let kg_stride = kch * 2;
                        let kg_data_off = align_up(constant.len(), 64);
                        constant.resize(kg_data_off + kg_count * kg_stride, 0);
                        for e in 0..kg_count {
                            let n = c * chunk_n + e;
                            for k in 0..kch {
                                let off = kg_data_off + kg_stride * e + 2 * k;
                                let bits = crate::workload_dpu::f32_to_f16_bits_generic_pub(
                                    ffn_weight(layers, j, n, k_off + k, cfg),
                                );
                                constant[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                            }
                        }
                        let kg_table_off = align_up(constant.len(), 64);
                        constant.resize(kg_table_off + kg_count * 16, 0);
                        for e in 0..kg_count {
                            let off = kg_table_off + 16 * e;
                            let data_off = 0x240 + kg_stride * e;
                            constant[off..off + 4]
                                .copy_from_slice(&(data_off as u32).to_le_bytes());
                            constant[off + 4..off + 8]
                                .copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
                            constant[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
                            constant[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
                        }
                        pj.push(KgPlacement {
                            kg_data_off,
                            kg_table_off,
                        });
                    }
                    k_off += kch;
                }
                let _ = k_off;
                kg.push(pj);
                continue;
            }
            let mut k_off = 0usize;
            for &chunk in &chunks[j] {
                let kg_count = align_up(mm.n.max(1), 16);
                let kg_stride = chunk * 2;
                let kg_data_off = align_up(constant.len(), 64);
                constant.resize(kg_data_off + kg_count * kg_stride, 0);
                for n in 0..mm.n {
                    for k in 0..chunk {
                        let off = kg_data_off + kg_stride * n + 2 * k;
                        let bits = crate::workload_dpu::f32_to_f16_bits_generic_pub(ffn_weight(
                            layers,
                            j,
                            n,
                            k_off + k,
                            cfg,
                        ));
                        constant[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                }
                let kg_table_off = align_up(constant.len(), 64);
                constant.resize(kg_table_off + kg_count * 16, 0);
                for e in 0..kg_count {
                    let off = kg_table_off + 16 * e;
                    let data_off = 0x240 + kg_stride * e;
                    constant[off..off + 4].copy_from_slice(&(data_off as u32).to_le_bytes());
                    constant[off + 4..off + 8].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
                    constant[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
                    constant[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
                }
                pj.push(KgPlacement {
                    kg_data_off,
                    kg_table_off,
                });
                k_off += chunk;
            }
        }
        kg.push(pj);
    }
    let mut gamma_const_offs: Vec<(usize, usize)> = Vec::new(); // (off, layer)
    for (addr, j) in gamma_regions.iter().flatten() {
        let _ = addr;
        let n = layers[*j].n();
        let off = align_up(constant.len(), 64);
        constant.resize(off + n * 2, 0);
        for i in 0..n {
            let bits = crate::workload_dpu::f32_to_f16_bits_generic_pub(ffn_gamma(i));
            constant[off + 2 * i..off + 2 * i + 2].copy_from_slice(&bits.to_le_bytes());
        }
        gamma_const_offs.push((off, *j));
    }

    // --- barrier plan ---------------------------------------------------------------
    // b0=0 tick, b1=1 inputs+weights+gammas; b_final=2 and b_eout=3 are
    // DEDICATED EARLY IDS (see the reuse note below); per layer from 4:
    // b_part(j)?, b_out(j) (matmul) or b_act(j) (act kernel).
    // A STREAMED layer carries the oracle's fused chain: b_w(j) (its
    // chunk-0 weight fills) + one b_c(j,f) per FLAT chunk (variant f's
    // post, FUSED with chunk f+1's fills' posts — the producer count
    // merges them, exactly the oracle's "chunk done == next chunk
    // ready" real-id fusion); b_out(j) is the last chunk's b_c (unsplit,
    // non-last layer) or the eltwise's post (split). The LAST layer's
    // b_out is the dedicated b_eout: its last task posts b_eout DIRECTLY
    // (an unsplit streamed last layer allocates one b_c fewer).
    let mut bid = 4u64;
    const B_FINAL: u64 = 2;
    const B_EOUT: u64 = 3;
    let b_final = B_FINAL;
    let mut b_part = vec![0u64; layers.len()];
    let mut b_out = vec![0u64; layers.len()];
    let mut b_w = vec![0u64; layers.len()];
    let mut b_c: Vec<Vec<u64>> = vec![vec![]; layers.len()];
    for j in 0..layers.len() {
        let is_last = j + 1 == layers.len();
        match &layers[j] {
            FfnLayer::MatMul(m) if m.stream.is_some() => {
                b_w[j] = bid;
                bid += 1;
                // an UNSPLIT LAST streamed layer's last chunk posts
                // b_eout directly — no b_c of its own.
                let n_cb = plans[j].partials.len() - usize::from(is_last && chunks[j].len() <= 1);
                for _ in 0..n_cb {
                    b_c[j].push(bid);
                    bid += 1;
                }
                if chunks[j].len() > 1 {
                    b_out[j] = if is_last { B_EOUT } else { bid };
                    bid += u64::from(!is_last);
                } else if is_last {
                    b_out[j] = B_EOUT;
                } else {
                    b_out[j] = *b_c[j].last().unwrap();
                }
            }
            FfnLayer::MatMul(m) if chunks[j].len() > 1 => {
                b_part[j] = bid;
                bid += 1;
                b_out[j] = if is_last { B_EOUT } else { bid };
                bid += u64::from(!is_last);
                let _ = m;
            }
            _ => {
                b_out[j] = if is_last { B_EOUT } else { bid };
                bid += u64::from(!is_last);
            }
        }
    }
    let n_barriers = bid as usize; // the allocation cursor (b_final is the early dedicated id 2)

    // --- THE PHYSICAL BARRIER ASSIGNMENT (rung 1b barrier REUSE) ------------------
    // The hardware's barrier budget on NPU4000 is 96 physical ids
    // (hardware-probed 2026-11-28: 96 barriers bit-exact, 97 aborts the
    // job with status 12 — and exactly the compiler's own model,
    // barriersPerTile 16 x 6 tiles, VPU::getPlatformCapabilities
    // NPU4000 / VPUIP::getNumAvailableBarriers, utils.cpp:105-113). The
    // 128-bit masks span the id space but the barrier RAM is 96 deep.
    //
    // Chains longer than the budget reuse physical ids via
    // VpuTaskBarrierMap::next_same_id — the mechanism the real compiler
    // emits, decoded from its own >96-barrier blob (the compiler-as-
    // oracle harness, 200 conv+swish stages = 404 virtual barriers on a
    // 64-entry bootstrap, /tmp/opencode/zoracle_barr):
    //
    //   real(v) = v mod BUDGET (the first BUDGET virtuals carry
    //   distinct real ids — the compiler permutes them, identity here);
    //   next_same_id[v] = v + BUDGET (chains in FIRING order — our
    //   streamed chain fires barriers in strictly virtual order, each
    //   b_c(f) consumed by variant f+1 and fill f+2 before b_c(f+1)
    //   can fire, so a virtual and its +BUDGET successor are ~BUDGET
    //   chain steps apart, far beyond any barrier's live window);
    //   the bootstrap list = the FIRST BUDGET virtual ids (the
    //   compiler's add_bootstrap_barriers.cpp — one entry per physical
    //   id, initialized from its first config); final_barrier = the
    //   VIRTUAL id of the terminal.
    //
    // With <= BUDGET virtual barriers this is the identity one-shot map
    // (the resident emission, byte-unchanged).
    const N_PHYSICAL_BARRIERS: usize = 96;
    // the ring crack (stage 21) lifted the 128-virtual cap: the masks
    // address PHYSICAL ids (<= 95, the 96-id RAM budget) and round-2+
    // virtuals recycle the 64-real ring — any virtual count is
    // addressable
    // The dedicated early ids (0..3: tick, b1, b_final, b_eout) are
    // NEVER reused: e0's bootstrap-registered wait targets b_eout and
    // the job-completion check targets b_final — both must land on
    // their OWN config at registration time (hardware-probed: a shared
    // real deadlocks the job — the bootstrap wait consumes the wrong
    // config's consumer slot and the chain never completes). The reuse
    // pool is the 64-REAL RING 4..67 (the stage-21 ring crack, the
    // same hybrid as the layer emitter): round-1 stays the identity
    // bootstrap of the first 96 VIDs, round-2+ recycles the ring with
    // stride 64 — every next_same successor past the first wrap sits
    // 64 VIDs ahead, inside the firmware's ~91-entry config-
    // programming reach (the layer emitter's §8.4.2 crack; the old
    // 92-stride map placed round-2 configs exactly past it).
    let mut phys: Vec<usize> = vec![0; n_barriers];
    let mut next_same: Vec<u32> = vec![u32::MAX; n_barriers];
    let mut bootstrap_list: Vec<u32> = Vec::new();
    const N_RING_REALS: usize = 64;
    for v in 0..n_barriers {
        phys[v] = if v < 96 {
            v
        } else {
            4 + ((v - 96) % N_RING_REALS)
        };
        if v < 96 {
            bootstrap_list.push(v as u32);
        }
    }
    for v in 4..n_barriers {
        next_same[v] = (v + 1..n_barriers)
            .find(|&v2| phys[v2] == phys[v])
            .map(|v2| v2 as u32)
            .unwrap_or(u32::MAX);
    }
    // All mask computations below address PHYSICAL ids.
    let pm = |v: u64| -> u128 { 1u128 << phys[v as usize] };

    // --- the DPU tasks ---------------------------------------------------------------
    let slot_off = |v: usize| -> u64 { align_up(224 * v, 64) as u64 };
    let _total_partials: usize = chunks.iter().map(|c| c.len()).sum();
    // One variant per task: per matmul layer, the FLAT chunk count
    // (resident: the K-split partials; streamed: partials x n-chunks,
    // plans[j].partials.len()) plus the eltwise when K-split.
    let total_variants: usize = (0..layers.len())
        .map(|j| match &layers[j] {
            FfnLayer::MatMul(_) => plans[j].partials.len() + usize::from(chunks[j].len() > 1),
            _ => 0,
        })
        .sum();
    let _n_eltwise: usize = chunks.iter().filter(|c| c.len() > 1).count();
    let total_invariants = total_variants;
    let n_dpu_wis = layers
        .iter()
        .filter(|l| matches!(l, FfnLayer::MatMul(_)))
        .count();
    let n_shv_wis = usize::from(n_acts > 0);
    // The invariant/variant list placement: the golden-map region while
    // every layer is resident (the rung-1/2 emission, byte-unchanged);
    // the BUMP region for streamed chains — the oracle's per-cluster
    // invariant lists (0x4020_54c0 + 352*index) scale with the CHUNK
    // COUNT, and 56-chunk chains overflow the ~26-KB golden region
    // (73 invariants). Any CMX address is legal: the work item fetches
    // variants via wi_desc_ptr (64-B aligned — the bump allocator's
    // alignment) and invariants via invar_ptr (addr>>5).
    let (variant_base, invariant_base, cursor_end) = if any_stream {
        let ib = next(352 * total_invariants);
        let vb = next(slot_off(total_variants.max(1) - 1) as usize + 224);
        (vb, ib, cursor.get())
    } else {
        (0x4020_ca40u64, 0x4020_6540u64, cursor.get())
    };
    if any_stream {
        for plan in &mut plans {
            for p in &mut plan.partials {
                p.invariant_addr = invariant_base;
                p.variant_addr = variant_base;
            }
        }
    }
    if !any_stream {
        assert!(
            variant_base - invariant_base >= 352 * total_invariants as u64,
            "invariant list ({total_invariants}) overflows the golden-map region"
        );
        assert!(
            (VPU_WORKSPACE_BASE + 0x18600) - variant_base
                >= slot_off(total_variants.max(1) - 1) + 224,
            "variant list ({total_variants}) overflows the golden-map region"
        );
    } else {
        // The streamed chains' task lists live in the bump region —
        // re-check the budget with them included.
        assert!(
            cursor_end <= 0x168000 - 64,
            "CMX budget exceeded: the streamed chain's task lists push the plan to \
             {cursor_end:#x} bytes of the 1440-KiB workspace (shrink the stream chunk or \
             the K-split)"
        );
    }

    let reduce_wait_mask = |m: u128| -> u64 {
        for (g, byte) in m.to_le_bytes().iter().enumerate() {
            if *byte != 0 {
                return ((*byte as u64) << 8) | (g as u64 + 1);
            }
        }
        0
    };

    let mut invariant_blobs: Vec<Vec<u8>> = Vec::with_capacity(total_invariants);
    let mut variant_blobs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(total_variants);
    let mut dpu_wi_slots: Vec<u64> = Vec::with_capacity(n_dpu_wis);
    let to_bytes_inv = |inv: &VpuDPUInvariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(inv as *const _ as *const u8, 352) }.to_vec()
    };
    let to_bytes_var = |var: &VpuDPUVariant| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(var as *const _ as *const u8, 224) }.to_vec()
    };
    let mut var_slot = 0usize;
    let mut inv_idx = 0usize;
    for (j, layer) in layers.iter().enumerate() {
        if let FfnLayer::MatMul(mm) = layer {
            if !b_c[j].is_empty() {
                // RUNG 1b — the streamed chunk chain: all FLAT chunks in
                // ONE next_sram_job chain (the oracle's 14-variant
                // work-item), the eltwise (K-split) terminating it.
                // Per-chunk barriers (the oracle's fused real-id scheme):
                // chunk 0 waits b1 (j==0: the input) | b_w(j) (its weight
                // fills); chunk f>0 waits b_c(f-1) — variant f-1's post
                // FUSED with chunk f's table-fill post, one id per chunk.
                let flat = plans[j].partials.len();
                let nc = n_chunks[j].len();
                let chunk_n = mm.stream.unwrap();
                let chain_len = flat + usize::from(chunks[j].len() > 1);
                for f in 0..flat {
                    let (p, _c) = (f / nc, f % nc);
                    let kch = chunks[j][p];
                    // the chunk's task spec: c_out = chunk_n (weight_num
                    // = align16(chunk_n)); the te slices are patched
                    // below (pane-relative, the oracle's per-cluster
                    // N-slice mechanism).
                    let spec = DpuConvSpec {
                        task: DpuTaskType::MatMul,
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
                        post_op: DpuPostOp::None,
                        pallet: None,
                        fp_scale: None,
                    };
                    // The 128-bit barrier masks (ids up to 110 on the
                    // full-width FFN chain — the DpuTaskCfg/gen path
                    // carries the LO word, the HI word is patched into
                    // the generated structs below; VpuTaskBarrierDependency
                    // and the variant registers are 128-bit by design,
                    // vpu_nnrt_common.h:154-161).
                    let wait_mask = if f == 0 {
                        (if j == 0 { pm(1) } else { 0 }) | pm(b_w[j])
                    } else {
                        pm(b_c[j][f - 1])
                    };
                    // the LAST chunk of an UNSPLIT LAST layer posts the
                    // dedicated b_eout (no b_c of its own); every other
                    // chunk posts its fused b_c.
                    let post_mask =
                        if f + 1 == flat && j + 1 == layers.len() && chunks[j].len() <= 1 {
                            pm(B_EOUT)
                        } else {
                            pm(b_c[j][f])
                        };
                    let task = DpuTaskCfg {
                        inv_idx,
                        workload_id: var_slot as u32,
                        own_variant_addr: variant_base + slot_off(var_slot),
                        wait_mask_lo: wait_mask as u64,
                        post_mask_lo: post_mask as u64,
                        deprecated_pad: reduce_wait_mask(wait_mask),
                        is_last_variant: false,
                        next_variant_addr: if f + 1 < chain_len {
                            Some(variant_base + slot_off(var_slot + 1))
                        } else {
                            None
                        },
                        invariant_location: 0,
                        wt_swizzle_key: 0,
                    };
                    let mut inv =
                        gen_conv_invariant(&spec, &plans[j].partials[f], &task, &spec.tiles()[0]);
                    // te_dim z = the pane width - 1 (the pane is the
                    // chunk's output tensor; the shared c_out-scoped
                    // rule would say chunk_n-1).
                    inv.registers.te_dim0 = ((plans[j].pane_w - 1) as u32) << 13;
                    inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
                    inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
                    invariant_blobs.push(to_bytes_inv(&inv));
                    let mut var =
                        gen_conv_variant(&spec, &plans[j].partials[f], &task, &spec.tiles()[0]);
                    // the chunk's te slice within the pane.
                    let z0 = plans[j].stream_z0[f];
                    var.registers.te_beg0 = z0 << 13;
                    var.registers.te_end0 = (z0 + chunk_n as u32 - 1) << 13;
                    var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
                    var.registers.pbarrier_hi = (post_mask >> 64) as u64;
                    variant_blobs.push((var_slot, to_bytes_var(&var)));
                    if f == 0 {
                        dpu_wi_slots.push(variant_base + slot_off(var_slot));
                    }
                    inv_idx += 1;
                    var_slot += 1;
                }
                if chunks[j].len() > 1 {
                    let wait_mask = pm(*b_c[j].last().unwrap());
                    let post_mask = pm(b_out[j]);
                    let task = DpuTaskCfg {
                        inv_idx,
                        workload_id: var_slot as u32,
                        own_variant_addr: variant_base + slot_off(var_slot),
                        wait_mask_lo: wait_mask as u64,
                        post_mask_lo: post_mask as u64,
                        deprecated_pad: reduce_wait_mask(wait_mask),
                        next_variant_addr: None,
                        invariant_location: 0,
                        wt_swizzle_key: 0,
                        is_last_variant: false,
                    };
                    let inv_addr = invariant_base + 352 * inv_idx as u64;
                    let (a_addr, b_addr) = (plans[j].out_p[0], plans[j].out_p[1]);
                    let mut inv = gen_eltwise_add_invariant(
                        mm.n,
                        a_addr,
                        b_addr,
                        plans[j].out_addr,
                        &task,
                        inv_addr,
                    );
                    inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
                    inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
                    invariant_blobs.push(to_bytes_inv(&inv));
                    let mut var = gen_eltwise_add_variant(mm.n, a_addr, &task, inv_addr);
                    var.registers.cbarrier_hi = (wait_mask >> 64) as u64;
                    var.registers.pbarrier_hi = (post_mask >> 64) as u64;
                    variant_blobs.push((var_slot, to_bytes_var(&var)));
                    inv_idx += 1;
                    var_slot += 1;
                }
                continue;
            }
            let s = chunks[j].len();
            let prev_post = if j > 0 { pm(b_out[j - 1]) } else { 0 };
            let wait_mask = pm(1) | prev_post;
            let post_mask = if s > 1 { pm(b_part[j]) } else { pm(b_out[j]) };
            let chain_len = s + usize::from(s > 1);
            for (p, &chunk) in chunks[j].iter().enumerate() {
                let spec = mm.partial_spec(chunk);
                let task = DpuTaskCfg {
                    inv_idx,
                    workload_id: var_slot as u32,
                    own_variant_addr: variant_base + slot_off(var_slot),
                    wait_mask_lo: wait_mask as u64,
                    post_mask_lo: post_mask as u64,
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
                let inv = gen_conv_invariant(&spec, &plans[j].partials[p], &task, &spec.tiles()[0]);
                invariant_blobs.push(to_bytes_inv(&inv));
                let var = gen_conv_variant(&spec, &plans[j].partials[p], &task, &spec.tiles()[0]);
                variant_blobs.push((var_slot, to_bytes_var(&var)));
                if p == 0 {
                    dpu_wi_slots.push(variant_base + slot_off(var_slot));
                }
                inv_idx += 1;
                var_slot += 1;
            }
            if s > 1 {
                let wait_mask = pm(b_part[j]);
                let post_mask = pm(b_out[j]);
                let task = DpuTaskCfg {
                    inv_idx,
                    workload_id: var_slot as u32,
                    own_variant_addr: variant_base + slot_off(var_slot),
                    wait_mask_lo: wait_mask as u64,
                    post_mask_lo: post_mask as u64,
                    deprecated_pad: reduce_wait_mask(wait_mask),
                    next_variant_addr: None,
                    invariant_location: 0,
                    wt_swizzle_key: 0,
                    is_last_variant: false,
                };
                let inv_addr = invariant_base + 352 * inv_idx as u64;
                let a_addr = plans[j].partials[0].odu_out_addr;
                let b_addr = plans[j].partials[1].odu_out_addr;
                let inv = gen_eltwise_add_invariant(
                    mm.n,
                    a_addr,
                    b_addr,
                    plans[j].out_addr,
                    &task,
                    inv_addr,
                );
                invariant_blobs.push(to_bytes_inv(&inv));
                let var = gen_eltwise_add_variant(mm.n, a_addr, &task, inv_addr);
                variant_blobs.push((var_slot, to_bytes_var(&var)));
                inv_idx += 1;
                var_slot += 1;
            }
        }
    }
    debug_assert_eq!(var_slot, total_variants);
    debug_assert_eq!(inv_idx, total_invariants);
    debug_assert_eq!(dpu_wi_slots.len(), n_dpu_wis);
    let (invariant_list_bytes, variant_list_bytes) = (invariant_blobs.concat(), {
        let mut v = Vec::with_capacity(slot_off(total_variants.max(1) - 1) as usize + 224);
        for (slot, bytes) in &variant_blobs {
            v.resize(slot_off(*slot) as usize, 0);
            v.extend_from_slice(bytes);
        }
        v
    });

    // --- the SHAVE tasks ---------------------------------------------------------------
    // One range + one invocation per act kernel, in dataflow order; the
    // invocation list is a LINKED LIST on ONE SHV work item — each
    // invocation's next_aki_wl_addr is the RAW CMX address of its
    // successor, 0 terminates (the zshv_sc_multi oracle: invo[0].next
    // -> invo[2] on wi[3]'s chain — kernel_invo_count stays 0, the
    // 40XX firmware ignores the 37XX field).
    let mut range_bytes = Vec::with_capacity(40 * n_acts);
    let mut invocation_bytes = Vec::with_capacity(96 * n_acts);
    let mut params_chunks: Vec<Vec<u8>> = Vec::with_capacity(n_acts);
    let mut params_relocs: Vec<Vec<(u64, u64)>> = Vec::with_capacity(n_acts);
    let act_plans: Vec<usize> = plans
        .iter()
        .enumerate()
        .filter(|(_, p)| p.act.is_some())
        .map(|(j, _)| j)
        .collect();
    for (j, plan) in plans.iter().enumerate() {
        if let Some(spec) = &plan.act {
            let kernel = spec.kernel;
            // VpuActKernelRange (vpu_nnrt_shavert.h:89-103, 40 B).
            let mut r = [0u8; 40];
            r[0] = 0; // WL_KERNEL
            r[8..16].copy_from_slice(&SHAVE_KERNEL_ENTRY.to_le_bytes());
            // text_window_base: relocated to shave.text + the kernel's
            // window offset (the multi-kernel addend rule).
            r[24..28].copy_from_slice(&kernel.code_size().to_le_bytes());
            range_bytes.extend_from_slice(&r);
            // VpuActKernelInvocation (vpu_nnrt_shavert.h:105-121, 96 B).
            let invo_index = params_chunks.len() as u32;
            let prev_post = if j > 0 { pm(b_out[j - 1]) } else { 0 };
            let wait_mask: u128 = pm(1) | prev_post;
            let post_mask: u128 = pm(b_out[j]);
            let is_last_act = act_plans.last() == Some(&j);
            let invo = crate::workload_shave::VpuActKernelInvocation {
                range: range_cmx + 40 * invo_index as u64,
                kernel_args: 0,      // relocated to shave.params + the chunk offset
                data_window_base: 0, // relocated to shave.data
                perf_packet_out: SHAVE_PERF_PACKET_CMX_ADDR,
                barriers: VpuTaskBarrierDependency {
                    wait_mask_hi: (wait_mask >> 64) as u64,
                    wait_mask_lo: wait_mask as u64,
                    post_mask_hi: (post_mask >> 64) as u64,
                    post_mask_lo: post_mask as u64,
                    deprecated_pad: 0x2001, // golden verbatim
                },
                barriers_sched: VpuTaskSchedulingBarrierConfig {
                    start_after: 0,
                    clean_after: 0,
                },
                invo_index,
                invo_tile: 0,
                kernel_range_index: invo_index,
                next_aki_wl_addr: if is_last_act {
                    0
                } else {
                    (invo_cmx + 96 * (invo_index as u64 + 1)) as u32
                },
            };
            invocation_bytes.extend_from_slice(unsafe {
                std::slice::from_raw_parts(&invo as *const _ as *const u8, 96)
            });
            let (chunk, relocs) = build_act_params(spec);
            params_chunks.push(chunk);
            params_relocs.push(relocs);
        }
    }
    let (params_bytes, params_relocs) = assemble_params_section(&params_chunks, &params_relocs);

    // The merged shave.text: each DISTINCT kernel at its 4-KiB window,
    // +128 tail (the multi-kernel oracle layout).
    // The merged shave.text: each DISTINCT kernel at its 4-KiB window,
    // +128 tail (the multi-kernel oracle layout). Placed in SLOT order
    // (window offset ascending) — the dataflow order would append a
    // later-slot kernel past an earlier window's end and grow the
    // section past its oracle-pinned size.
    let kernels: Vec<ActKernel> = {
        let mut ks: Vec<ActKernel> = Vec::new();
        for p in &plans {
            if let Some(spec) = &p.act {
                if !ks.contains(&spec.kernel) {
                    ks.push(spec.kernel);
                }
            }
        }
        ks.sort_by_key(|k| k.window_offset());
        ks
    };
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
    let shave_runtime: Vec<u8> = crate::workload_shave::golden_runtime().to_vec();

    // --- the DMA lists ---------------------------------------------------------------
    let mk =
        |cfg_word: u64, w: u32, src: u64, dst: u64, prod: u128, cons: u128| -> DmaDescriptor40xx {
            DmaDescriptor40xx {
                cfg: cfg_word,
                width_src: w,
                width_dst: w,
                src_word: src,
                dst_word: dst,
                // DmaBarrierCfg (vpu_dma_hw_40xx.h:214-223):
                // prod_mask_lower, cons_mask_lower, prod_mask_upper,
                // cons_mask_upper — the 128-bit barrier masks.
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

    let in_bytes = k0 * 2;
    let out_bytes = layers.last().unwrap().n() * 2;
    // d0/d1: the DPU task lists -> CMX (the rung-1 pattern; the work
    // items' variant_addr/invariant_addr point at these CMX regions).
    // Skipped when the chain has no MatMul layers.
    let mut dma00: Vec<DmaDescriptor40xx> = Vec::new();
    let d_inv = (total_invariants > 0).then(|| {
        dma00.push(mk(
            DMA_CFG_1D_COPY,
            invariant_list_bytes.len() as u32,
            0,
            invariant_base,
            0,
            0,
        ));
        dma00.len() - 1
    });
    let d_var = (total_variants > 0).then(|| {
        dma00.push(mk(
            DMA_CFG_1D_COPY,
            variant_list_bytes.len() as u32,
            0,
            variant_base,
            0,
            0,
        ));
        dma00.len() - 1
    });
    // The SHAVE task-structure lists -> CMX.
    let d_range = (n_acts > 0).then(|| {
        dma00.push(mk(
            DMA_CFG_1D_COPY,
            range_bytes.len() as u32,
            0,
            range_cmx,
            0,
            0,
        ));
        dma00.len() - 1
    });
    let d_invo = (n_acts > 0).then(|| {
        dma00.push(mk(
            DMA_CFG_1D_COPY,
            invocation_bytes.len() as u32,
            0,
            invo_cmx,
            0,
            0,
        ));
        dma00.len() - 1
    });
    let d_tick = dma00.len();
    dma00.push(mk(DMA_CFG_B0_TICK, 0, 0, 0, 1, 0));
    let d_input = dma00.len();
    dma00.push(mk(DMA_CFG_1D_COPY, in_bytes as u32, 0, act0, pm(1), pm(0)));
    let mut b1_producers = 1u16; // the input DMA
    let mut kg_dma: Vec<(usize, usize)> = Vec::new(); // (data desc, table desc) per partial/chunk
    for (j, layer) in layers.iter().enumerate() {
        if let FfnLayer::MatMul(mm) = layer {
            if !n_chunks[j].is_empty() {
                // RUNG 1b — the streamed re-fill schedule (the oracle's
                // cycle, one descriptor pair per FLAT chunk in list
                // order): chunk 0's fills produce b_w(j) (layer j>0's
                // data fill first WAITS b_out(j-1) — the shared slot
                // pair is only free then); chunk f>=1's DATA AND TABLE
                // fills BOTH produce b_c(f-1) (fused with variant f-1's
                // post) — the data fill's completion MUST be a producer
                // of the ready barrier: the DMA engine does NOT block
                // the list at a barrier-waiting descriptor (hardware
                // probed 2026-11-28: with only the table fill posting,
                // chunk 49+ of a 50-chunk stream computed on an
                // unfilled slot — the engine skipped the blocked data
                // refill and ran the following table fill, firing the
                // ready barrier before the weights landed); chunk f>=2's
                // data fill WAITS b_c(f-2) — the slot's previous reader
                // (variant f-2) must have completed.
                let nc = n_chunks[j].len();
                let chunk_n = mm.stream.unwrap();
                for f in 0..plans[j].partials.len() {
                    let p = f / nc;
                    let kch = chunks[j][p];
                    let kg_count = chunk_n;
                    let data_bytes = kg_count * kch * 2;
                    let dwait = if f == 0 && j > 0 {
                        pm(b_out[j - 1])
                    } else if f >= 2 {
                        pm(b_c[j][f - 2])
                    } else {
                        0
                    };
                    // f == 0: both chunk-0 fills produce b_w(j); f >= 1:
                    // BOTH produce b_c(f-1) (see the comment above).
                    let dprod = if f == 0 {
                        pm(b_w[j])
                    } else {
                        pm(b_c[j][f - 1])
                    };
                    let di = dma00.len();
                    dma00.push(mk(
                        DMA_CFG_1D_WT,
                        data_bytes as u32,
                        0,
                        // wt_base + 0x240 = the slot base (the resident
                        // convention: KG[0] sits at wt_base + 0x240 and
                        // the table's data_offs are wt_offset-relative)
                        data_slots[f % 2],
                        dprod,
                        dwait,
                    ));
                    let tprod = dprod;
                    let ti = dma00.len();
                    dma00.push(mk(
                        DMA_CFG_1D_KGTAB,
                        (kg_count * 16) as u32,
                        0,
                        table_slots[f % 2],
                        tprod,
                        0,
                    ));
                    kg_dma.push((di, ti));
                }
                continue;
            }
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
    }
    let mut gamma_dma: Vec<(usize, usize)> = Vec::new(); // (desc, const off)
    for (off, j) in &gamma_const_offs {
        let di = dma00.len();
        let n = layers[*j].n();
        dma00.push(mk(
            DMA_CFG_1D_COPY,
            (n * 2) as u32,
            0,
            plans[*j].gamma_addr,
            2,
            0,
        ));
        b1_producers += 1;
        gamma_dma.push((di, *off));
    }
    let e0 = mk(
        DMA_CFG_1D_RESULT,
        out_bytes as u32,
        plans.last().unwrap().out_addr,
        0,
        pm(b_final),
        pm(b_out[layers.len() - 1]),
    );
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

    // --- managed barriers ---------------------------------------------------------------
    // The managed table is indexed by VIRTUAL id; each entry carries its
    // PHYSICAL id and the next virtual barrier that reuses it
    // (u32::MAX = one-shot, no reuse).
    let mut bm = |prod: u16, cons: u16, real_id: u8, wi_idx: u32, enq: u32| VpuTaskBarrierMap {
        next_same_id: u32::MAX,
        producer_count: prod,
        consumer_count: cons,
        real_id,
        pad0: [0; 3],
        work_item_idx: wi_idx,
        enqueue_count: enq,
        reserved: 0,
    };
    // b1 consumers: every partial of every RESIDENT matmul layer + the
    // first streamed layer's chunk 0 + every act invo (streamed layers
    // j>0 wait their b_w(j), which transitively covers b1 through the
    // chain — their fills wait b_out(j-1)).
    let mut b1_consumers = 0u16;
    for j in 0..layers.len() {
        if !n_chunks[j].is_empty() {
            if j == 0 {
                b1_consumers += 1;
            }
        } else if matches!(layers[j], FfnLayer::MatMul(_)) {
            b1_consumers += chunks[j].len() as u16;
        }
    }
    b1_consumers += n_acts as u16;
    if b1_consumers == 0 {
        b1_consumers = 1;
    }
    let reuse_active = n_barriers > N_PHYSICAL_BARRIERS;
    let _ = reuse_active;
    // The table is INDEXED BY VIRTUAL ID: [b0=0, b1=1, b_final=2,
    // b_eout=3, then the layer barriers from 4 in allocation order].
    // b_eout (the LAST layer's output barrier) and b_final are the
    // dedicated early ids — e0's bootstrap-registered wait targets
    // b_eout and the completion check targets b_final.
    let mut managed = vec![
        bm(1, 1, 0, 2, (n_dpu_wis + n_shv_wis) as u32), // b0: tick enqueues the DPU + SHV work items
        bm(b1_producers, b1_consumers, 1, 0, 0),        // b1: inputs + weights + gammas
        bm(1, 0, B_FINAL as u8, 0, 0),                  // b_final: e0 posts, terminal
        bm(1, 1, B_EOUT as u8, 0, 0),                   // b_eout: the last task posts, e0 waits
    ];
    let _ = &mut bm;
    for j in 0..layers.len() {
        let s = chunks[j].len();
        let is_last = j + 1 == layers.len();
        let is_act = matches!(layers[j], FfnLayer::Swish { .. } | FfnLayer::RmsNorm { .. });
        // The next consumer count of a layer's b_out: the next layer's
        // FIRST task (streamed: 1 variant; resident: its partial count)
        // or the result DMA (1) — act kernels' b_out consumers are the
        // next layer's first-task count likewise (a streamed successor
        // consumes it in its chunk-0 DATA FILL, 1).
        let next_first_consumers: u16 = if j + 1 < layers.len() {
            if !n_chunks[j + 1].is_empty() {
                1
            } else if matches!(layers[j + 1], FfnLayer::MatMul(_)) {
                chunks[j + 1].len() as u16
            } else {
                1
            }
        } else {
            1
        };
        if !b_c[j].is_empty() {
            // RUNG 1b — the streamed chain's fused barriers:
            // b_w(j): 2 producers (chunk 0's data+table fills), 1
            // consumer (chunk 0's variant).
            managed.push(bm(2, 1, managed.len() as u8, 0, 0));
            // b_c(j,f): producers = variant f + chunk f+1's DATA and
            // TABLE fills (both must complete before variant f+1 runs —
            // the data fill's post is the weight-arrival guarantee, the
            // table fill's is the oracle's fusion); consumers = variant
            // f+1 + chunk f+2's data re-fill (the slot-release wait).
            // The counts use the CHUNK count C (an unsplit LAST layer's
            // final chunk posts b_eout, not a b_c — its fills still
            // post the last b_c and its variant still waits it).
            let nchunks = plans[j].partials.len();
            for f in 0..b_c[j].len() {
                let prod: u16 = 1 + 2 * u16::from(f + 1 < nchunks);
                let mut cons: u16 = u16::from(f + 1 < nchunks) + u16::from(f + 2 < nchunks);
                if f == b_c[j].len() - 1 {
                    if s > 1 {
                        cons += 1; // the eltwise
                    } else if j + 1 < layers.len() {
                        // a NON-LAST unsplit layer's last b_c IS its
                        // b_out — consumed by the next layer's first
                        // task (a streamed successor's chunk-0 data
                        // fill, an act invocation, or the partials).
                        cons += next_first_consumers;
                    }
                }
                managed.push(bm(prod, cons, managed.len() as u8, 0, 0));
            }
            if s > 1 && !is_last {
                // b_out(j): the eltwise's post (the LAST layer's eltwise
                // posts b_eout — already placed at virtual 3).
                managed.push(bm(1, next_first_consumers, managed.len() as u8, 0, 0));
            }
            continue;
        }
        if is_act {
            if !is_last {
                managed.push(bm(1, next_first_consumers, managed.len() as u8, 0, 0));
            }
        } else if s > 1 {
            managed.push(bm(s as u16, 1, managed.len() as u8, 0, 0)); // b_part(j)
            if !is_last {
                managed.push(bm(1, next_first_consumers, managed.len() as u8, 0, 0));
                // b_out(j)
            }
        } else if !is_last {
            managed.push(bm(1, next_first_consumers, managed.len() as u8, 0, 0));
            // b_out(j)
        }
    }
    debug_assert_eq!(managed.len(), n_barriers);
    // Apply the PHYSICAL assignment + reuse chains (identity when the
    // chain fits the 96-id budget — the resident emission's bytes are
    // unchanged).
    for v in 0..n_barriers {
        managed[v].real_id = phys[v] as u8;
        managed[v].next_same_id = next_same[v];
    }

    let mut mb_bytes = Vec::new();
    for b in &managed {
        mb_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(b as *const _ as *const u8, 24)
        });
    }

    // --- work items -----------------------------------------------------------------------
    // wi[0] DMA/DDR, wi[1] DMA/CMX, then the DPU work items (one per
    // MatMul layer), then the SHV work item — all consecutive so b0's
    // managedBarrier[0] enqueue_count covers them.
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
    if n_acts > 0 {
        work_items.push(VpuWorkItem {
            wi_desc_ptr: invo_cmx,
            type_: 2, // SHV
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

    // The bootstrap list: the FIRST config per physical id, in virtual
    // order (add_bootstrap_barriers.cpp — one BootstrapOp per distinct
    // physical id, initialized from its first ConfigureBarrier).
    let initial_barriers: Vec<u8> = bootstrap_list
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();

    // NNRT config + MI: the golden shv_rt_configs in both (the act-shave
    // runtime config the LNL path requires), the profiling hwp address.
    let mut nnrt_config = VpuNNRTConfig::default();
    nnrt_config.shv_rt_configs = golden_shv_rt_configs();
    nnrt_config.logaddr_dma_hwp = 0x4037_fa00;
    let nnrt_config_bytes =
        unsafe { std::slice::from_raw_parts(&nnrt_config as *const _ as *const u8, 112) }.to_vec();

    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = b_final as u32; // the VIRTUAL id (the reuse oracle: final_barrier = 403 = the last virtual)
    mmi.work_items.count = work_items.len() as u64;
    mmi.task_configs.count = n_barriers as u64;
    mmi.initial_barriers.count = bootstrap_list.len() as u64;
    mmi.nnrt_config.count = 1;
    mmi.actshv_used = u8::from(n_acts > 0);
    mmi.dpu_used = u8::from(n_dpu_wis > 0);
    mmi.dma_from_ddr_used = 1;
    mmi.dma_from_cmx_used = 1;
    mmi.barrier_programming_mode = 0;
    mmi.bootstrap_workitems_count = 2;

    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mi.logaddr_dma_hwp = 0x4037_fa00;
    mi.task_storage_counts.dma_ddr_count = 64.max(dma00.len() as u32);
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64.max(total_invariants as u32);
    mi.task_storage_counts.dpu_variant_count = 128.max(total_variants as u32);
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = dma00.len() as u64;
    mi.dma_tasks_cmx[0].count = 1;
    mi.invariants[0].count = total_invariants as u64;
    mi.variants[0].count = 0;
    mi.act_kernel_ranges[0].count = n_acts as u64;
    mi.act_kernel_invocations[0].count = n_acts as u64;
    mi.media_tasks.count = 1;
    mi.barrier_configs.count = 0;
    mi.managed_inference.count = 1;
    mi.shv_rt_configs = golden_shv_rt_configs();
    let mut mi_bytes =
        unsafe { std::slice::from_raw_parts(&mi as *const _ as *const u8, 1728) }.to_vec();
    mi_bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(&mmi as *const _ as *const u8, 704)
    });

    // --- metadata ---------------------------------------------------------------------------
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
    let input = mk_tensor(cfg.input_name, k0);
    let output = mk_tensor(cfg.output_name, layers.last().unwrap().n());
    let netdesc = build_network_metadata(&input, &output, "NPU4000", "zeolite-shave-act");
    let note_abi = build_version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION);
    let note_mi = build_version_note(b"MIV\0", crate::elf::NT_NPU_MPI_VERSION, BLOB_MI_VERSION);
    let platform_info = build_platform_info();

    // --- emission through the translated vpux_elf Writer -----------------------------------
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
    // The shave sections: PROC_SHAVE (the WRITE_COMBINE_SHAVE pool —
    // docs/shave-golden-decode.md's decisive find), 1-kB text/data/
    // runtime alignment, 64-B params.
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

    // The profiling output (the LNL act-shave path requirement —
    // docs/shave-golden-decode.md; io.ProfilingOutput.0 + the two hwp
    // JIT relocs to ProfilingOutput+280).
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

    // .rlt.mappedInference — every TaskReference address + the
    // shv_rt_configs act_rt_window_base (MI offset 0x640, inside the
    // 96-B config at 0x630 — the golden offsets).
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
        (1048, s_range), // MI.act_kernel_ranges[0].address
        (1288, s_invo),  // MI.act_kernel_invocations[0].address
        (1568, s_mb),
        (1600, s_rt), // MI.shv_rt_configs.act_rt_window_base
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

    // .rlt.task.shave.range.0.0 — per-range text_window_base -> shave.text
    // + the kernel's 4-KiB window offset (the multi-kernel oracle rule).
    let rlt_range = add_rela_section(
        &mut writer,
        ".rlt.task.shave.range.0.0",
        SHF_INFO_LINK,
        range_sec,
        symtab,
    );
    for (ri, plan) in plans.iter().filter(|p| p.act.is_some()).enumerate() {
        if let Some(spec) = &plan.act {
            add_reloc(
                &mut writer,
                rlt_range,
                (ri * 40 + 0x10) as u64, // text_window_base of range ri
                s_text,
                spec.kernel.window_offset(),
            );
        }
    }

    // .rlt.task.shave.invocation.0.0 — per-invocation kernel_args ->
    // shave.params + the chunk offset, data_window_base -> shave.data.
    let rlt_invo = add_rela_section(
        &mut writer,
        ".rlt.task.shave.invocation.0.0",
        SHF_INFO_LINK,
        invo_sec,
        symtab,
    );
    for i in 0..n_acts {
        let chunk_off = align_up(
            params_chunks[..i]
                .iter()
                .map(|c| align_up(c.len(), 64))
                .sum::<usize>(),
            64,
        );
        add_reloc(
            &mut writer,
            rlt_invo,
            (i * 96 + 0x8) as u64,
            s_params,
            chunk_off as u64,
        );
        add_reloc(&mut writer, rlt_invo, (i * 96 + 0x10) as u64, s_sdata, 0);
    }

    // .rlt.shave.params — the MemRefData dimsAddr/stridesAddr R_VPU_32
    // self-relative relocations (kernel_params.cpp).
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
    if let Some(i) = d_inv {
        add_reloc(&mut writer, rlt_d00, i as u64 * 224 + 40, s_inv, 0); // <- invariant list
    }
    if let Some(i) = d_var {
        add_reloc(&mut writer, rlt_d00, i as u64 * 224 + 40, s_var, 0); // <- variant list
    }
    if let Some(i) = d_range {
        add_reloc(&mut writer, rlt_d00, i as u64 * 224 + 40, s_range, 0); // <- range list
    }
    if let Some(i) = d_invo {
        add_reloc(&mut writer, rlt_d00, i as u64 * 224 + 40, s_invo, 0); // <- invocation list
    }
    add_reloc(
        &mut writer,
        rlt_d00,
        d_tick as u64 * 224 + 40,
        s_const,
        constant.len() as u64 - 64,
    ); // tick scratch
    add_reloc(
        &mut writer,
        rlt_d00,
        d_tick as u64 * 224 + 48,
        s_const,
        constant.len() as u64 - 64,
    );
    {
        let mut flat = 0usize;
        for (j, ch) in chunks.iter().enumerate() {
            let _ = ch;
            for p in 0..kg[j].len() {
                let (di, ti) = kg_dma[flat];
                add_reloc(
                    &mut writer,
                    rlt_d00,
                    di as u64 * 224 + 40,
                    s_const,
                    kg[j][p].kg_data_off as u64,
                );
                add_reloc(
                    &mut writer,
                    rlt_d00,
                    ti as u64 * 224 + 40,
                    s_const,
                    kg[j][p].kg_table_off as u64,
                );
                flat += 1;
            }
        }
    }
    for (di, off) in &gamma_dma {
        add_reloc(
            &mut writer,
            rlt_d00,
            *di as u64 * 224 + 40,
            s_const,
            *off as u64,
        );
    }

    let rlt_in = add_rela_section(
        &mut writer,
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma00_sec,
        inputs_symtab,
    );
    add_reloc(&mut writer, rlt_in, d_input as u64 * 224 + 40, s_in, 0);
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

// --- the fixtures ----------------------------------------------------------------------

mod kernel_fixture {
    /// activation_swish.4000xx.elf .text (2032 B), verbatim.
    pub const SWISH_TEXT: &[u8; 2032] = include_bytes!("act_swish_text.bin");
    /// rms_norm.4000xx.elf .text (3712 B), verbatim.
    pub const RMS_TEXT: &[u8; 3712] = include_bytes!("act_rms_text.bin");
    /// rope_ilv.4000xx.elf .text (4400 B), verbatim — byte-identical to
    /// the oracle blob's shave.text (the zattn_rope full-match pin).
    pub const ROPE_ILV_TEXT: &[u8; 4400] = include_bytes!("act_rope_ilv_text.bin");
    /// softmax_inner_mask_aware.4000xx.elf .text (10976 B), verbatim —
    /// byte-identical to the GQA oracle blob's ranges 12/13 windows.
    pub const SOFTMAX_MASK_TEXT: &[u8; 10976] = include_bytes!("act_softmax_mask_text.bin");
    /// THE EXHAUSTIVE exp TABLE: the activation_exp.4000xx kernel's
    /// output for EVERY f16 input bit pattern (65536 u16 LE, indexed
    /// by the input bits), captured 2026-11-28 by feeding all 65536
    /// patterns through one `exp@65536` probe blob on
    /// /dev/accel/accel0 (docs/expf-pins.md). The kernel's expf is
    /// EXACT on integer args (0/65536 disagreements with the host)
    /// and rounds 1 ulp off the host f16(exp) on 4416 fractional
    /// inputs (3392 one-ulp + 1023 at the mantissa-1023 rounding
    /// boundary) — the recorded ~2e-4 relative bias class. Subnormal
    /// exps flush to zero (exp(-11) = 0), exp(0) = 1.0 exactly. This
    /// table is the softmax reference's exp: the pinned softmax model
    /// rounds every exp to f16 BEFORE the sum, so the f16-rounded exp
    /// IS the value the kernel contributes to the normalization.
    pub const EXP_F16_TABLE: &[u8; 131072] = include_bytes!("exp_f16_table.bin");
    /// THE EXHAUSTIVE swish TABLE: the activation_swish.4000xx kernel's
    /// output for EVERY f16 input bit pattern (65536 u16 LE, indexed by
    /// the input bits), captured 2026-11-28 by feeding all 65536
    /// patterns through one `swish@65536` probe blob on
    /// /dev/accel/accel0 (see docs/expf-pins.md). Deterministic across
    /// repeat runs and POSITION-INDEPENDENT (a shuffled re-probe
    /// reproduces every entry) — the kernel is a pure per-element map,
    /// so this table IS the specification of swish on the full f16
    /// domain: it closes the recorded 1-ulp expf residual (4293
    /// fractional inputs where the kernel's expf rounds the sigmoid one
    /// f16 ulp off the host formula — 3729 one-ulp, 553 two-ulp) and
    /// pins the OUTPUT FTZ the formula missed (4090 inputs whose true
    /// swish is f16-subnormal read as signed zero). On INTEGER inputs
    /// the table agrees with the formula model 65536/65536 (the pinned
    /// band the rung-2 gates used).
    pub const SWISH_F16_TABLE: &[u8; 131072] = include_bytes!("swish_f16_table.bin");
    /// activation_exp.4000xx.elf .text (3840 B), verbatim — the
    /// elementwise exp kernel (the expf probe: sw_kernel.cpp:1251).
    pub const EXP_TEXT: &[u8; 3840] = include_bytes!("act_exp_text.bin");
    /// softmax_convert_fp32.5000xx.elf .text (13824 B), verbatim — the
    /// f16-in/f32-OUT softmax (sw_kernel.cpp:998): the expf probe that
    /// reveals the softmax family's f32 exp at FULL precision (the f16
    /// softmax can only show 11 bits of it — docs/expf-pins.md).
    pub const SOFTMAX_CFP32_TEXT: &[u8; 13824] = include_bytes!("act_softmax_cfp32_text.bin");
    /// softmaxFp32.4000xx.elf .text (16512 B), verbatim — the f32-in/f32-OUT
    /// softmax (sw_kernel.cpp:1003): contains the SCALAR libm expf — the
    /// expf-precision probe (docs/expf-pins.md).
    pub const SOFTMAX_FP32_TEXT: &[u8; 16512] = include_bytes!("act_softmax_fp32_text.bin");
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::ElfFile;
    use crate::workload_dpu::{f16_bits_to_f32_pub, f32_to_f16_bits_generic_pub};
    use std::mem::size_of;

    /// The REAL compiler's single-cluster swish params section
    /// (zshv_sc_swish.blob, 500 B: 2 tiled invocations of 112 + 96
    /// elements + the 128-B tail) — captured 2026-11-28 via the stage-12
    /// compiler-as-oracle harness (`/tmp/opencode/zoracle_shv`, mode 0,
    /// tile_count=1: Parameter [1,1536] f16 -> MatMul [1536,208] ->
    /// Swish -> Result).
    mod swish_oracle {
        pub const PARAMS: &[u8; 500] = include_bytes!("shave_swish_oracle_params.bin");
    }
    /// The REAL compiler's single-cluster rms_norm params section
    /// (zshv_sc_rms.blob, 404 B: one invocation at [1,1536] + the tail;
    /// mode 2: the RMS-as-primitives chain the model's IR carries,
    /// re-fused by the compiler's FuseRMSNorm pass).
    mod rms_oracle {
        pub const PARAMS: &[u8; 404] = include_bytes!("shave_rms_oracle_params.bin");
    }

    fn fnv(data: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in data {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    // --- the params ABI pins -----------------------------------------------------------

    #[test]
    fn memref_data_layout() {
        // common_types.h #pragma pack(1): 40 B, the CURRENT layout the
        // prebuilt kernels parse (the golden convert build predates it —
        // the oracle reloc offsets pin the delta).
        assert_eq!(size_of::<MemRefData>(), 40);
        let m = MemRefData {
            data_addr: 0x4021_8000,
            is_static: 1,
            num_dims: 4,
            dims_addr: 0x1234,
            strides_addr: 0x5678,
            data_type: NN_FP16,
            dims_order: ORDER_NHWC,
            location: NN_CMX,
        };
        let b = unsafe { std::slice::from_raw_parts(&m as *const _ as *const u8, 40) };
        assert_eq!(u64::from_le_bytes(b[0..8].try_into().unwrap()), 0x4021_8000);
        assert_eq!(u32::from_le_bytes(b[0x8..0xc].try_into().unwrap()), 1); // isStatic
        assert_eq!(u32::from_le_bytes(b[0xc..0x10].try_into().unwrap()), 4); // numDims
        assert_eq!(
            u32::from_le_bytes(b[0x10..0x14].try_into().unwrap()),
            0x1234
        ); // dimsAddr
        assert_eq!(
            u32::from_le_bytes(b[0x14..0x18].try_into().unwrap()),
            0x5678
        ); // stridesAddr
        assert_eq!(
            u32::from_le_bytes(b[0x18..0x1c].try_into().unwrap()),
            NN_FP16
        );
        assert_eq!(
            u64::from_le_bytes(b[0x1c..0x24].try_into().unwrap()),
            ORDER_NHWC
        );
        assert_eq!(
            u32::from_le_bytes(b[0x24..0x28].try_into().unwrap()),
            NN_CMX
        );
    }

    /// THE ORACLE PIN (swish): our params chunk builder, fed the oracle's
    /// own CMX addresses and shape, reproduces the real compiler's
    /// shave.params BYTES — the two 180-B chunks (112- and 96-element
    /// tiles) plus the 128-B tail, byte-for-byte.
    #[test]
    fn swish_params_match_oracle() {
        let (c0, r0) = build_act_params(&ShaveActSpec::swish(112, 0x4021_8000, 0x4021_81c0));
        let (c1, r1) = build_act_params(&ShaveActSpec::swish(96, 0x4021_80e0, 0x4021_82a0));
        assert_eq!(&c0[..], &swish_oracle::PARAMS[..180]);
        assert_eq!(&c1[..], &swish_oracle::PARAMS[192..372]);
        let (section, relocs) = assemble_params_section(&[c0, c1], &[r0, r1]);
        assert_eq!(section.len(), 500);
        assert_eq!(&section[..], &swish_oracle::PARAMS[..]);
        // The oracle's 8 R_VPU_32 self-relocs: per chunk, the two
        // memrefs' dimsAddr/stridesAddr at 0x10/0x14/0x38/0x3c.
        let expect: Vec<(u64, u64)> = [(0x10u64, 84u64), (0x14, 100), (0x38, 132), (0x3c, 148)]
            .iter()
            .chain([(0xd0u64, 276u64), (0xd4, 292), (0xf8, 324), (0xfc, 340)].iter())
            .copied()
            .collect();
        assert_eq!(relocs, expect);
    }

    /// THE ORACLE PIN (rms_norm): 3 memrefs (input, gamma, output) + the
    /// f32 eps + i64 epsMode(ADD_SUM=3) attrs + the dims/strides arrays —
    /// the full 276-B chunk + tail, byte-for-byte vs the real compiler.
    #[test]
    fn rms_params_match_oracle() {
        let spec = ShaveActSpec::rms_norm(
            1536,
            0x4021_8000,
            0x4021_9800,
            0x4021_8c00,
            f32::from_bits(0x3a83_2000), // the oracle's f16-rounded 1e-3
        );
        let (chunk, relocs) = build_act_params(&spec);
        assert_eq!(&chunk[..], &rms_oracle::PARAMS[..276]);
        let (section, srelocs) = assemble_params_section(&[chunk], &[relocs]);
        assert_eq!(section.len(), 404);
        assert_eq!(&section[..], &rms_oracle::PARAMS[..]);
        // The oracle's 6 relocs: dims at +132/+148/+228, strides at
        // +164/+196/+244 (dims arrays first, then strides arrays — the
        // kernel_params.cpp array order).
        let expect: Vec<(u64, u64)> = [
            (0x10u64, 132u64),
            (0x38, 148),
            (0x14, 164),
            (0x3c, 196),
            (0x60, 228),
            (0x64, 244),
        ]
        .to_vec();
        assert_eq!(srelocs, expect);
    }

    // --- the kernel payloads ------------------------------------------------------------

    #[test]
    fn kernel_text_payloads_pinned() {
        // FNV pins so a regenerated fixture cannot silently drift; the
        // origin (oracle byte-equality) is documented in the module docs.
        assert_eq!(fnv(kernel_fixture::SWISH_TEXT), 0x1e68_5d1c_4986_6ecd);
        assert_eq!(fnv(kernel_fixture::RMS_TEXT), 0xa8ba_ecb7_16fa_e9c6);
        assert_eq!(ActKernel::Swish.code_size(), 0x7f0);
        assert_eq!(ActKernel::RmsNorm.code_size(), 0xe80);
        // The multi-kernel text window slots (zshv_sc_multi.blob: rms @+0,
        // swish @+4096 — wait, the ORACLE had rms first; our slot table
        // assigns Swish slot 0. Both are legal window placements; pinned
        // here so the multi-kernel addends stay stable.)
        assert_eq!(ActKernel::Swish.window_offset(), 0);
        assert_eq!(ActKernel::RmsNorm.window_offset(), 4096);
    }

    // --- the blob -----------------------------------------------------------------------

    fn gate_a_layers() -> Vec<FfnLayer> {
        vec![
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 1536,
                n: 208,
                stream: None,
            }),
            FfnLayer::Swish { n: 208, beta: 1.0 },
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 208,
                n: 64,
                stream: None,
            }),
        ]
    }

    #[test]
    fn ffn_blob_gate_a_structure() {
        let blob = build_ffn_blob(&gate_a_layers(), &FfnConfig::default());
        let elf = ElfFile::parse(&blob).unwrap();
        // The shave sections: PROC_SHAVE (the WRITE_COMBINE_SHAVE pool).
        assert_eq!(
            elf.find("shave.text").unwrap().shdr.sh_flags,
            crate::elf::SHF_ALLOC | crate::elf::VPU_SHF_PROC_SHAVE
        );
        assert_eq!(
            elf.find("shave.params").unwrap().shdr.sh_flags,
            crate::elf::SHF_ALLOC | crate::elf::VPU_SHF_PROC_SHAVE
        );
        // ONE kernel (swish): text = 2032 code + 128 tail.
        assert_eq!(elf.find("shave.text").unwrap().data.len(), 2032 + 128);
        assert_eq!(elf.find("shave.runtime").unwrap().data.len(), 9408);
        // ONE invocation, ONE range.
        assert_eq!(elf.find("task.shave.range.0.0").unwrap().data.len(), 40);
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            96
        );
        // The DPU stage: 2 matmul layers unsplit = 2 invariants/variants.
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            352 * 2
        );
        // Variants sit at 64-B-aligned slots (rung-1's slot_off: slot 1
        // at 256, not 224) — 256 + 224 = 480.
        assert_eq!(elf.find("task.dpu.variant.0.0").unwrap().data.len(), 480);
        // The params section: 80 (memrefs) + 4 (beta) + 96 (dims/strides)
        // = 180 + 128 tail.
        assert_eq!(elf.find("shave.params").unwrap().data.len(), 308);
        // The range: kernel entry 0x1d000000, code_size 0x7f0.
        let r = &elf.find("task.shave.range.0.0").unwrap().data;
        assert_eq!(
            u64::from_le_bytes(r[8..16].try_into().unwrap()),
            0x1d00_0000
        );
        assert_eq!(u32::from_le_bytes(r[24..28].try_into().unwrap()), 0x7f0);
        // The invocation's barrier masks: waits b1|b_out(0), posts b_out(1).
        // Barrier ids: b0=0, b1=1, b_final=2, b_eout=3 (the dedicated
        // early ids), b_out(0)=4, b_out(1)=5 (the swish), b_out(2)=b_eout.
        let i = &elf.find("task.shave.invocation.0.0").unwrap().data;
        assert_eq!(
            u64::from_le_bytes(i[0x28..0x30].try_into().unwrap()),
            (1 << 1) | (1 << 4)
        );
        assert_eq!(
            u64::from_le_bytes(i[0x38..0x40].try_into().unwrap()),
            1 << 5
        );
    }

    #[test]
    fn ffn_blob_multi_kernel_text_layout() {
        // RMS -> Swish in one blob: two DISTINCT kernels -> the merged
        // shave.text places each at its 4-KiB window (the zshv_sc_multi
        // oracle layout), one range per invocation with per-range
        // text_window_base addends.
        let layers = vec![
            FfnLayer::RmsNorm { n: 64, eps: 0.001 },
            FfnLayer::Swish { n: 64, beta: 1.0 },
        ];
        let blob = build_ffn_blob(&layers, &FfnConfig::default());
        let elf = ElfFile::parse(&blob).unwrap();
        // Slot table: Swish @0 (2032), RmsNorm @4096 (3712); total =
        // 4096 + 3712 + 128.
        assert_eq!(
            elf.find("shave.text").unwrap().data.len(),
            4096 + 3712 + 128
        );
        let text = &elf.find("shave.text").unwrap().data;
        assert_eq!(&text[..2032], &ActKernel::Swish.text()[..]);
        assert_eq!(&text[4096..4096 + 3712], &ActKernel::RmsNorm.text()[..]);
        // Two ranges; range 0 (rms) text_window_base addend 4096, range 1
        // (swish) addend 0 — pinned via the relocation table (entries are
        // r_offset/r_info/r_addend, 24 B each).
        let rlt = elf.find(".rlt.task.shave.range.0.0").unwrap();
        assert_eq!(rlt.data.len(), 2 * 24);
        assert_eq!(
            u64::from_le_bytes(rlt.data[16..24].try_into().unwrap()),
            4096 // range[0].text_window_base addend
        );
        assert_eq!(
            u64::from_le_bytes(rlt.data[24 + 16..24 + 24].try_into().unwrap()),
            0 // range[1].text_window_base addend
        );
        // Two invocations, one list.
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            192
        );
        // Two params chunks: rms 276 + pad to 320? (align64) then swish
        // 180, + 128 tail = 320 + 180 + 128 = 628.
        assert_eq!(elf.find("shave.params").unwrap().data.len(), 628);
    }

    #[test]
    fn ffn_blob_invocation_chain() {
        // The invocation LIST is a linked list on one SHV work item
        // (the zshv_sc_multi oracle): invo[i].next_aki_wl_addr = the
        // successor's CMX address, 0 terminates. Same kernel twice.
        let layers = vec![
            FfnLayer::Swish { n: 64, beta: 1.0 },
            FfnLayer::Swish { n: 64, beta: 1.0 },
        ];
        let blob = build_ffn_blob(&layers, &FfnConfig::default());
        let elf = ElfFile::parse(&blob).unwrap();
        let inv = &elf.find("task.shave.invocation.0.0").unwrap().data;
        assert_eq!(inv.len(), 192);
        // next_aki_wl_addr at offset 92 of each 96-B invocation; the
        // invocation-list CMX base is the SHV work item's raw desc
        // pointer (program.workItem, type 2).
        let wis = &elf.find("program.workItem").unwrap().data;
        let mut invo_base = 0u64;
        for w in (0..wis.len() / 64).rev() {
            let desc = u64::from_le_bytes(wis[w * 64..w * 64 + 8].try_into().unwrap());
            let typ = u32::from_le_bytes(wis[w * 64 + 8..w * 64 + 12].try_into().unwrap());
            if typ == 2 {
                invo_base = desc;
            }
        }
        assert_ne!(invo_base, 0);
        let next0 = u32::from_le_bytes(inv[92..96].try_into().unwrap()) as u64;
        assert_eq!(next0, invo_base + 96);
        let next1 = u32::from_le_bytes(inv[96 + 92..96 + 96].try_into().unwrap());
        assert_eq!(next1, 0);
    }

    #[test]
    fn ffn_blob_rms_standalone() {
        // Gate (b): RMSNorm alone at [1,1536] — no DPU tasks: the lists
        // are EMPTY (the sections stay, like the golden pure-shave blob's
        // DPU stage, but carry no entries and no work items).
        let layers = vec![FfnLayer::RmsNorm {
            n: 1536,
            eps: 0.0009765625,
        }];
        let blob = build_ffn_blob(&layers, &FfnConfig::default());
        let elf = ElfFile::parse(&blob).unwrap();
        assert_eq!(
            elf.find("task.dpu.invariant.0.0")
                .map_or(0, |s| s.data.len()),
            0
        );
        assert_eq!(
            elf.find("task.dpu.variant.0.0").map_or(0, |s| s.data.len()),
            0
        );
        assert_eq!(
            elf.find("task.shave.invocation.0.0").unwrap().data.len(),
            96
        );
        assert_eq!(elf.find("shave.params").unwrap().data.len(), 276 + 128);
        // The invocation waits only b1 (the input + gamma barrier).
        let i = &elf.find("task.shave.invocation.0.0").unwrap().data;
        assert_eq!(
            u64::from_le_bytes(i[0x28..0x30].try_into().unwrap()),
            1 << 1
        );
    }

    #[test]
    fn ffn_barrier_graph_well_formed() {
        // Producer/consumer counts vs the masks actually carried by the
        // tasks (the stage-11 chain test's method) for the gate-(a) blob.
        let blob = build_ffn_blob(&gate_a_layers(), &FfnConfig::default());
        let elf = ElfFile::parse(&blob).unwrap();
        let n_barriers = elf.find("program.bootstrap").unwrap().data.len() / 4;
        let mut producers = vec![0u16; n_barriers];
        let mut consumers = vec![0u16; n_barriers];
        let mb = &elf.find("program.managedBarrier").unwrap().data;
        for b in 0..n_barriers {
            let e = &mb[b * 24..(b + 1) * 24];
            let prod = u16::from_le_bytes(e[4..6].try_into().unwrap());
            let cons = u16::from_le_bytes(e[6..8].try_into().unwrap());
            producers[b] = prod;
            consumers[b] = cons;
        }
        // Walk every task's masks: DPU invariants (wait/post @288/296...
        // via the registers' barrier block) and the shave invocation.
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
        for v in 0..inv.len() / 352 {
            let e = &inv[v * 352..(v + 1) * 352];
            let wait = u64::from_le_bytes(e[288 + 8..288 + 16].try_into().unwrap());
            let post = u64::from_le_bytes(e[288 + 24..288 + 32].try_into().unwrap());
            count_waits(wait, post);
        }
        let shv = &elf.find("task.shave.invocation.0.0").unwrap().data;
        for v in 0..shv.len() / 96 {
            let e = &shv[v * 96..(v + 1) * 96];
            let wait = u64::from_le_bytes(e[0x28..0x30].try_into().unwrap());
            let post = u64::from_le_bytes(e[0x38..0x40].try_into().unwrap());
            count_waits(wait, post);
        }
        // The terminal barrier (b_final, the dedicated early id) has no
        // consumers; every other barrier has at least one of each.
        let mut terminals = 0;
        for b in 0..n_barriers {
            if consumers[b] == 0 {
                terminals += 1;
                assert!(producers[b] > 0, "barrier {b} dangling");
            } else {
                assert!(producers[b] > 0 && consumers[b] > 0, "barrier {b} dangling");
            }
        }
        assert_eq!(terminals, 1, "exactly one terminal barrier");
    }

    #[test]
    #[should_panic(expected = "CMX budget exceeded")]
    fn ffn_cmx_budget_rejection() {
        // Two 27.5-MB GEMMs — the full Qwen pair far over the 1440-KiB
        // workspace (the rung-1b weight-streaming follow-up).
        let layers = vec![
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 1536,
                n: 8960,
                stream: None,
            }),
            FfnLayer::Swish { n: 8960, beta: 1.0 },
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 8960,
                n: 1536,
                stream: None,
            }),
        ];
        let _ = build_ffn_blob(&layers, &FfnConfig::default());
    }

    #[test]
    #[should_panic(expected = "K must equal")]
    fn ffn_chain_width_rejection() {
        let layers = vec![
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 64,
                n: 32,
                stream: None,
            }),
            FfnLayer::Swish { n: 48, beta: 1.0 },
        ];
        let _ = build_ffn_blob(&layers, &FfnConfig::default());
    }

    // --- the references ----------------------------------------------------------------

    #[test]
    fn onehot_weight_class() {
        let layers = gate_a_layers();
        let cfg = FfnConfig::default();
        // Layer 0 (input from the DMA'd user input): full random dyadic.
        let mut nonzeros = 0;
        for k in 0..1536 {
            if ffn_weight(&layers, 0, 0, k, &cfg) != 0.0 {
                nonzeros += 1;
            }
        }
        assert!(nonzeros > 1000, "layer 0 should be dense, got {nonzeros}");
        // Layer 2 (input from the swish output): ONE nonzero per row.
        for n in 0..64 {
            let mut nonzeros = 0;
            let mut hot = None;
            for k in 0..208 {
                let w = ffn_weight(&layers, 2, n, k, &cfg);
                if w != 0.0 {
                    nonzeros += 1;
                    hot = Some(k);
                }
            }
            assert_eq!(nonzeros, 1, "row {n}");
            let _ = hot;
        }
        // The random mode flips the class.
        let cfg_rand = FfnConfig {
            random_post_act_weights: true,
            ..Default::default()
        };
        let mut nonzeros = 0;
        for k in 0..208 {
            if ffn_weight(&layers, 2, 0, k, &cfg_rand) != 0.0 {
                nonzeros += 1;
            }
        }
        assert!(nonzeros > 190);
    }

    /// STAGE 22 — the REAL-WEIGHT class: `real_mm_weights` overrides
    /// every pseudorandom class; `ffn_weight` returns the exact f32
    /// value of the f16 bits (so the blob's KG data round-trips to the
    /// SAME bits), and `ffn_reference` models the dataflow (k-ascending
    /// f32 accumulation, one PPE f16 round per output — the streamed
    /// single-K-chunk form the lm_head panes use).
    #[test]
    fn ffn_real_weights_reference() {
        use crate::workload_dpu::{f16_bits_to_f32_pub, f32_to_f16_bits_generic_pub};
        let layers = vec![FfnLayer::MatMul(DpuMatMulSpec {
            m: 1,
            k: 64,
            n: 32,
            stream: Some(16),
        })];
        // real-fractional weights (the u8-pc dequant class: f16 values
        // with full mantissas) + a real-fractional input
        let w: Vec<u16> = (0..32 * 64)
            .map(|i| f32_to_f16_bits_generic_pub(((i % 37) as f32 - 18.0) / 7.0))
            .collect();
        let x: Vec<u16> = (0..64)
            .map(|i| f32_to_f16_bits_generic_pub(((i % 11) as f32 - 5.0) / 3.0))
            .collect();
        let cfg = FfnConfig {
            real_mm_weights: Some(&[w.clone()]),
            ..Default::default()
        };
        // ffn_weight consults the real matrix at [n][k]
        for n in [0usize, 5, 31] {
            for k in [0usize, 17, 63] {
                assert_eq!(
                    ffn_weight(&layers, 0, n, k, &cfg),
                    f16_bits_to_f32_pub(w[n * 64 + k])
                );
            }
        }
        // the reference = the dataflow model, hand-computed
        let got = ffn_reference(&layers, &x, &cfg);
        assert_eq!(got.len(), 32);
        for n in 0..32 {
            let mut acc = 0.0f32;
            for k in 0..64 {
                acc += f16_bits_to_f32_pub(w[n * 64 + k]) * f16_bits_to_f32_pub(x[k]);
            }
            assert_eq!(got[n], f32_to_f16_bits_generic_pub(acc), "row {n}");
        }
    }

    #[test]
    fn reference_values() {
        // swish(0) = 0 in every model; swish(large) ~ x.
        assert_eq!(swish_reference(0, 1.0), 0);
        let big = f32_to_f16_bits_generic_pub(100.0);
        let y = f16_bits_to_f32_pub(swish_reference(big, 1.0));
        assert!((y - 100.0).abs() < 0.05, "swish(100) = {y}");
        // beta = 0: sigmoid(0) = 0.5 -> swish = x/2 exactly.
        let x = f32_to_f16_bits_generic_pub(3.0);
        assert_eq!(f16_bits_to_f32_pub(swish_reference(x, 0.0)), 1.5);
        // rms: x = [1, 2], gamma 1: acc = (1 + 4 + eps), out_i = x_i /
        // sqrt(acc) — hand-computed.
        let g = f32_to_f16_bits_generic_pub(1.0);
        let eps = 0.0f32;
        let acc = 1.0f32 * 1.0 + 2.0 * 2.0 + eps;
        let r0 = f16_bits_to_f32_pub(rms_reference(f32_to_f16_bits_generic_pub(1.0), g, acc));
        let r1 = f16_bits_to_f32_pub(rms_reference(f32_to_f16_bits_generic_pub(2.0), g, acc));
        let s = 5.0f32.sqrt();
        assert!((r0 - 1.0 / s).abs() < 1e-3);
        assert!((r1 - 2.0 / s).abs() < 1e-3);
    }

    /// The HARDWARE MODEL PINS (exec-shave-act direct probes,
    /// /dev/accel/accel0, 2026-11-28): the raw f16 bits the prebuilt
    /// kernels produced — see the swish_reference/rms_reference doc
    /// comments for the models and their provenance.
    #[test]
    fn kernel_model_hw_pins() {
        let h = f32_to_f16_bits_generic_pub;
        // swish: the f16-rounded sigmoid + the FTZ flush.
        assert_eq!(swish_reference(h(-6.0), 1.0), 0xa398); // f16-sig step
        assert_eq!(swish_reference(h(-10.0), 1.0), 0x8000); // FTZ: sig subnormal
        assert_eq!(swish_reference(h(2.0), 1.0), 0x3f0c);
        assert_eq!(swish_reference(h(3.0), 1.0), 0x41b7);
        // rms: the f16-rounded reciprocal step.
        assert_eq!(rms_reference(h(2.0), h(1.0), 5.0), 0x3b28);
        assert_eq!(rms_reference(h(1.0), h(1.0), 5.0), 0x3728);
    }

    /// THE EXHAUSTIVE SWISH TABLE (docs/expf-pins.md): the table must
    /// (a) exist for every f16 bit pattern, (b) agree with the formula
    /// model on EVERY f16-representable integer (the rung-2 pinned
    /// band — the no-regression contract that let the integer-row gates
    /// pass), and (c) carry the fractional 1-2-ulp expf class and the
    /// output-FTZ class the formula misses (spot pins from the
    /// 2026-11-28 hardware capture).
    #[test]
    fn swish_f16_table_properties() {
        let f16 = f16_bits_to_f32_pub;
        // (a) every entry is a valid lookup of itself: index == input
        assert_eq!(kernel_fixture::SWISH_F16_TABLE.len(), 65536 * 2);
        // (b) integer agreement: the formula (beta != 1 forces the
        // formula path with beta == the table's capture beta) and the
        // table coincide on every f16 integer in [-2048, 2048].
        let mut ints = 0usize;
        for h in 0..65536usize {
            let x = f16(h as u16);
            if x.fract() == 0.0 && x.abs() <= 2048.0 {
                assert_eq!(
                    swish_reference(h as u16, 1.0),
                    swish_reference(h as u16, 1.0 + f32::EPSILON),
                    "integer input {h} (x = {x}): table vs formula diverge"
                );
                ints += 1;
            }
        }
        assert!(ints > 4000, "expected the f16 integers, got {ints}");
        // (c) the fractional classes (from the hardware capture): the
        // output-FTZ class — x = 0x0401 (6.1e-5, the second-smallest
        // f16 normal): the true swish is the f16-subnormal 0x0200, the
        // kernel reads +0...
        assert_eq!(swish_reference(0x0401, 1.0), 0x0000);
        // ...and the 1-ulp expf class — x = 0x3803 (0.50146484375):
        // the host formula rounds the sigmoid so swish = 0x3500, the
        // kernel's expf rounds it one ulp lower (the recorded residual,
        // captured 2026-11-28).
        assert_eq!(swish_reference(0x3803, 1.0), 0x34ff);
        assert_eq!(swish_reference(0x3803, 1.0 + f32::EPSILON), 0x3500);
        // NaN in -> NaN out; +inf -> +inf; -inf -> NaN (x*sigmoid).
        assert_eq!(swish_reference(0x7e00, 1.0), 0x7e00);
        assert_eq!(swish_reference(0x7c00, 1.0), 0x7c00);
        assert_eq!(swish_reference(0xfc00, 1.0), 0x7e00);
    }

    /// THE fast_rqt PIN (docs/expf-pins.md §4): the rms kernel's
    /// reciprocal sqrt = the bit-hack rsqrt + TWO f32 Newton steps.
    /// These are hardware-captured (acc, ir) pairs — including the two
    /// accs where the result rounds one f16 ulp off the exact 1/sqrt
    /// (the residual that broke the --random layer gate before the
    /// pin) and the layer step-3 acc that exposed it.
    #[test]
    fn fast_rqt_hw_pins() {
        let to_f16 = crate::workload_dpu::f32_to_f16_bits_generic_pub;
        // (acc, hw ir as f16 bits) — captured 2026-11-28 via rms@256
        // [1, a, b, 0...] probes (out[0] with gamma0 = 1.0 = ir).
        let pins: &[(f32, u16)] = &[
            (5.0009765625, 0x3728), // exact band
            (17.0009765625, 0x33c3),
            (736.4177, 0x28b7),  // the layer step-3 acc: 1 ulp BELOW f16(1/sqrt)
            (1029.5166, 0x27fa), // 1 ulp below
            (4106.001, 0x23fd),  // 1 ulp below
        ];
        for &(acc, ir) in pins {
            assert_eq!(to_f16(fast_rqt(acc)), ir, "fast_rqt({acc})");
        }
        // the two ulp-flip cases vs the exact reciprocal, for the record
        assert_eq!(to_f16(fast_rqt(736.4177)), 0x28b7);
        assert_eq!(to_f16(1.0f32 / 736.4177f32.sqrt()), 0x28b8);
    }

    #[test]
    fn ffn_reference_matches_matmul_reference_without_acts() {
        // A pure-GEMM chain: the FFN reference must agree with the rung-1
        // matmul reference bit-for-bit (same weights, same split model).
        let layers = vec![
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 1536,
                n: 208,
                stream: None,
            }),
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 208,
                n: 64,
                stream: None,
            }),
        ];
        let cfg = FfnConfig::default();
        let mut input = vec![0u16; 1536];
        let mut state = 0x1234_5678u32;
        for v in input.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = ((state >> 8) % 9) as i32 as f32 - 4.0;
            *v = f32_to_f16_bits_generic_pub(x);
        }
        let a = ffn_reference(&layers, &input, &cfg);
        let b = crate::workload_dpu_mm::matmul_reference(
            &[
                DpuMatMulSpec {
                    m: 1,
                    k: 1536,
                    n: 208,
                    stream: None,
                },
                DpuMatMulSpec {
                    m: 1,
                    k: 208,
                    n: 64,
                    stream: None,
                },
            ],
            &input,
        );
        assert_eq!(a, b);
    }

    #[test]
    fn ffn_reference_onehot_chain_exactness() {
        // The gate-(a) numerics contract: with the one-hot post-act
        // weight class the final GEMM's accumulation is a single exact
        // product, so the reference is order-independent — demonstrated
        // by recomputing layer 2 with a reversed accumulation order and
        // getting identical bits.
        let layers = gate_a_layers();
        let cfg = FfnConfig::default();
        let mut input = vec![0u16; 1536];
        let mut state = 0x1234_5678u32;
        for v in input.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = ((state >> 8) % 9) as i32 as f32 - 4.0;
            *v = f32_to_f16_bits_generic_pub(x);
        }
        // Forward to the swish output.
        let mut x = input.clone();
        {
            let _mm = DpuMatMulSpec {
                m: 1,
                k: 1536,
                n: 208,
                stream: None,
            };
            let mut y = vec![0u16; 208];
            for n in 0..208 {
                let mut acc = 0.0f32;
                for k in 0..1536 {
                    acc += ffn_weight(&layers, 0, n, k, &cfg) * f16_bits_to_f32_pub(x[k]);
                }
                y[n] = f32_to_f16_bits_generic_pub(acc);
            }
            x = y;
        }
        x = x.iter().map(|&h| swish_reference(h, 1.0)).collect();
        // Layer 2, two orders.
        let mut fwd = vec![0u16; 64];
        let mut rev = vec![0u16; 64];
        for n in 0..64 {
            let mut a = 0.0f32;
            for k in 0..208 {
                a += ffn_weight(&layers, 2, n, k, &cfg) * f16_bits_to_f32_pub(x[k]);
            }
            fwd[n] = f32_to_f16_bits_generic_pub(a);
            let mut b = 0.0f32;
            for k in (0..208).rev() {
                b += ffn_weight(&layers, 2, n, k, &cfg) * f16_bits_to_f32_pub(x[k]);
            }
            rev[n] = f32_to_f16_bits_generic_pub(b);
        }
        assert_eq!(fwd, rev);
    }

    // --- RUNG 1b: the streamed z MatMul (weight streaming) ----------------------------

    fn u64_at(b: &[u8], o: usize) -> u64 {
        u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
    }
    fn u32_at_t(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
    }

    /// The barrier-graph well-formedness check (the stage-11 conv-chain
    /// discipline applied to a STREAMED blob): for every managed
    /// barrier, the producer/consumer counts in the table must equal
    /// the counts derived from the actual masks in the variant list and
    /// the DMA descriptors; every wait/post mask bit must address an
    /// existing barrier; every non-tick non-terminal barrier must have
    /// at least one producer and one consumer.
    fn check_streamed_barrier_graph(blob: &[u8]) -> (usize, usize) {
        use crate::elf::ElfFile;
        let elf = ElfFile::parse(blob).unwrap();
        let mb = &elf.find("program.managedBarrier").unwrap().data;
        let n_barriers = mb.len() / 24;
        let vars = &elf.find("task.dpu.variant.0.0").unwrap().data;
        let dma00 = &elf.find("task.dma.0.0").unwrap().data;
        let dma01 = &elf.find("task.dma.0.1").unwrap().data;
        // collect masks: variants (wait=post = one per 224-B slot)
        let mut producers = vec![0u16; n_barriers];
        let mut consumers = vec![0u16; n_barriers];
        let mut n_slots = 0usize;
        let add_wait = |m: u128, consumers: &mut Vec<u16>| {
            for b in 0..n_barriers {
                if m & (1u128 << b) != 0 {
                    consumers[b] += 1;
                }
            }
        };
        let add_post = |m: u128, producers: &mut Vec<u16>| {
            for b in 0..n_barriers {
                if m & (1u128 << b) != 0 {
                    producers[b] += 1;
                }
            }
        };
        let mut off = 0usize;
        let mut v_i = 0usize;
        while off + 224 <= vars.len() {
            let nonzero = (0..224).step_by(4).any(|o| u32_at_t(vars, off + o) != 0);
            if nonzero {
                n_slots += 1;
                // 128-bit masks: lo | hi << 64 (cbarrier_lo/hi at
                // +32/+40, pbarrier at +48/+56)
                let w = (u64_at(vars, off + 32) as u128) | ((u64_at(vars, off + 40) as u128) << 64);
                let p = (u64_at(vars, off + 48) as u128) | ((u64_at(vars, off + 56) as u128) << 64);
                add_wait(w, &mut consumers);
                add_post(p, &mut producers);
            }
            v_i += 1;
            off = (224 * v_i).div_ceil(64) * 64;
        }
        let mut dmas: Vec<(u128, u128)> = Vec::new();
        for d in [dma00, dma01] {
            let mut i = 0usize;
            while i * 224 + 192 <= d.len() {
                let o = i * 224;
                // include the zero-width tick (it carries the b0 post);
                // 128-bit masks: DmaBarrierCfg [prod_lo, cons_lo,
                // prod_hi, cons_hi] (vpu_dma_hw_40xx.h:214-223)
                if u32_at_t(d, o + 24) != 0
                    || u64_at(d, o + 64) != 0
                    || u64_at(d, o + 72) != 0
                    || u64_at(d, o + 80) != 0
                    || u64_at(d, o + 88) != 0
                {
                    let prod = (u64_at(d, o + 64) as u128) | ((u64_at(d, o + 80) as u128) << 64);
                    let wait = (u64_at(d, o + 72) as u128) | ((u64_at(d, o + 88) as u128) << 64);
                    dmas.push((prod, wait));
                }
                i += 1;
            }
        }
        for (prod, wait) in &dmas {
            add_post(*prod, &mut producers);
            add_wait(*wait, &mut consumers);
        }
        // the SHAVE act invocations (96 B each): wait_mask_lo at +40,
        // post_mask_lo at +56 (VpuTaskBarrierDependency at +32).
        if let Some(inv) = elf.find("task.shave.invocation.0.0") {
            let d = &inv.data;
            let mut i = 0usize;
            while i * 96 + 96 <= d.len() {
                // VpuTaskBarrierDependency: wait_hi(+32), wait_lo(+40),
                // post_hi(+48), post_lo(+56)
                let w = (u64_at(d, i * 96 + 40) as u128) | ((u64_at(d, i * 96 + 32) as u128) << 64);
                let p = (u64_at(d, i * 96 + 56) as u128) | ((u64_at(d, i * 96 + 48) as u128) << 64);
                add_wait(w, &mut consumers);
                add_post(p, &mut producers);
                i += 1;
            }
        }
        // the tick's managed entry also ENQUEUES the DPU/SHV work
        // items (work_item_idx/enqueue_count) — those are scheduling
        // actions, not barrier consumers: the tick's consumers are the
        // DMA descriptors that wait it (the input DMA).
        // the tick (b0) has one producer (the tick DMA counted above);
        // the terminal barrier has no consumers by design.
        for b in 0..n_barriers {
            let m = &mb[b * 24..(b + 1) * 24];
            let prod = u16::from_le_bytes([m[4], m[5]]);
            let cons = u16::from_le_bytes([m[6], m[7]]);
            let is_tick = b == 0;
            // the terminal (b_final, the dedicated early id) carries
            // cons == 0
            let is_terminal = cons == 0;
            if is_tick {
                // consumers: the DMA waits + the enqueued work items
                assert_eq!(producers[b], prod, "barrier {b}: producer count");
                assert_eq!(consumers[b], cons, "barrier {b}: tick consumers");
                continue;
            }
            assert_eq!(
                producers[b], prod,
                "barrier {b}: producer count {} vs derived {}",
                prod, producers[b]
            );
            if !is_terminal {
                assert_eq!(consumers[b], cons, "barrier {b}: consumer count");
            }
            if !is_tick && !is_terminal {
                assert!(prod >= 1 && consumers[b] >= 1, "barrier {b} dangling");
            }
        }
        (n_barriers, n_slots)
    }

    /// The streamed blob's SHAPE: one streamed layer [1,64]x[64,128]
    /// chunk 32 — 4 chunks, ONE DPU work item, the fused barrier chain
    /// (b0 tick, b1, b_w, 4x b_c, b_final = 8), the double-buffered KG
    /// slots (weight_start alternating between two addresses), the te
    /// slices (te_beg z = c*32 inside one 128-wide pane, te_dim z =
    /// 127), and the re-fill DMA schedule (4 data + 4 table fills with
    /// the oracle's wait/post pattern).
    #[test]
    fn streamed_blob_shapes() {
        use crate::elf::ElfFile;
        let cfg = FfnConfig::default();
        let layers = [FfnLayer::MatMul(DpuMatMulSpec {
            m: 1,
            k: 64,
            n: 128,
            stream: Some(32),
        })];
        let b = build_ffn_blob(&layers, &cfg);
        let elf = ElfFile::parse(&b).unwrap();
        // 4 chunk invariants, no eltwise.
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            4 * 352
        );
        // barriers: b0, b1, b_w, b_c x4, b_final = 8.
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            8 * 24
        );
        let (nb, nvars) = check_streamed_barrier_graph(&b);
        assert_eq!((nb, nvars), (8, 4));
        // the variants: te slices + weight_start alternation.
        let vars = &elf.find("task.dpu.variant.0.0").unwrap().data;
        let invs = &elf.find("task.dpu.invariant.0.0").unwrap().data;
        let vslot = |f: usize| (224 * f).div_ceil(64) * 64;
        let mut starts = std::collections::BTreeSet::new();
        for f in 0..4 {
            let v = &vars[vslot(f)..];
            let z0 = u32_at_t(v, 164) >> 13; // te_beg0 z
            let ze = u32_at_t(v, 172) >> 13; // te_end0 z
            assert_eq!(
                (z0, ze),
                ((f * 32) as u32, (f * 32 + 31) as u32),
                "chunk {f} te"
            );
            assert_eq!(u32_at_t(v, 184), 32, "weight_num = chunk_n");
            starts.insert(u32_at_t(v, 188)); // weight_start
        }
        assert_eq!(starts.len(), 2, "the double-buffered KG table slots");
        // te_dim z = pane_w-1 = 127 on every invariant.
        for f in 0..4 {
            assert_eq!(u32_at_t(invs, f * 352 + 112) >> 13, 127);
        }
        // the re-fill schedule: 4 (data, table) pairs after the list
        // head (invariant/variant copies + tick + input = 4 descriptors).
        let dma00 = &elf.find("task.dma.0.0").unwrap().data;
        let mut i = 0usize;
        let mut widths = Vec::new();
        while i * 224 + 192 <= dma00.len() {
            if u32_at_t(dma00, i * 224 + 24) != 0 {
                widths.push(u32_at_t(dma00, i * 224 + 24));
            }
            i += 1;
        }
        // [inv, var, (tick w=0 skipped), input, then (data, table) x 4]
        // — the fills are w = 4096 (chunk_n 32 x K 64 x 2) / 512 (table).
        assert_eq!(widths.len(), 11);
        assert_eq!(widths[2], 64 * 2, "the input DMA");
        assert_eq!(widths[3], 32 * 64 * 2, "chunk data fill bytes");
        assert_eq!(widths[4], 32 * 16, "chunk table fill bytes");
        assert_eq!(widths[7], 32 * 64 * 2);
        assert_eq!(widths[8], 32 * 16);
    }

    /// A streamed K-SPLIT layer (the gate-(b) composition at test
    /// scale): [1,8208]x[8208,64] — K > 8192 splits into [4104, 4104],
    /// N=64 in chunks of 32: 2 partials x 2 n-chunks = 4 flat chunks +
    /// the eltwise, partials writing their OWN out regions by te slice
    /// (the eltwise combines them).
    #[test]
    fn streamed_split_blob_shapes() {
        use crate::elf::ElfFile;
        let cfg = FfnConfig::default();
        let layers = [FfnLayer::MatMul(DpuMatMulSpec {
            m: 1,
            k: 8208,
            n: 64,
            stream: Some(32),
        })];
        let b = build_ffn_blob(&layers, &cfg);
        let elf = ElfFile::parse(&b).unwrap();
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            5 * 352 // 4 chunks + eltwise
        );
        // barriers: b0, b1, b_w, b_c x4, b_out(eltwise), b_final = 9.
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            9 * 24
        );
        let (nb, nvars) = check_streamed_barrier_graph(&b);
        assert_eq!((nb, nvars), (9, 5));
        // the two partials' out regions differ: the eltwise variant's
        // weight_start (operand A) and tensor_start-encoded operand B
        // differ.
        let vars = &elf.find("task.dpu.variant.0.0").unwrap().data;
        let elt = &vars[(224usize * 4).div_ceil(64) * 64..];
        let invs = &elf.find("task.dpu.invariant.0.0").unwrap().data;
        let elt_inv = &invs[4 * 352..];
        let a = u32_at_t(elt, 188); // weight_start = operand A >> 4
        let b_op = u32_at_t(elt_inv, 48); // tensor_start = operand B >> 4
        assert_ne!(a, b_op, "the eltwise's two partial-sum regions");
        // every chunk variant's te slice is within pane 64 (one pane).
        for f in 0usize..4 {
            let v = &vars[(224 * f).div_ceil(64) * 64..];
            let z0 = u32_at_t(v, 164) >> 13;
            assert!(z0 == 0 || z0 == 32, "chunk {f} in-pane z0");
        }
    }

    /// The >8192-output PANE split: [1,64]x[64,8448] chunk 528 — N
    /// splits into 2 panes of 4224; chunks 0..7 slice pane 0, chunks
    /// 8..15 slice pane 1 (odu base = out + 4224*2, te_beg z RESTARTS
    /// at 0 — the 13-bit te z fields are why the panes exist).
    #[test]
    fn streamed_pane_split() {
        use crate::elf::ElfFile;
        let cfg = FfnConfig::default();
        let layers = [FfnLayer::MatMul(DpuMatMulSpec {
            m: 1,
            k: 64,
            n: 8448,
            stream: Some(528),
        })];
        let b = build_ffn_blob(&layers, &cfg);
        let elf = ElfFile::parse(&b).unwrap();
        let vars = &elf.find("task.dpu.variant.0.0").unwrap().data;
        let invs = &elf.find("task.dpu.invariant.0.0").unwrap().data;
        let count_slots = |v: &[u8]| -> usize {
            let mut n = 0;
            let mut slot = 0usize;
            loop {
                let off = (224 * slot).div_ceil(64) * 64;
                if off + 224 > v.len() {
                    break;
                }
                if (0..224).step_by(4).any(|o| u32_at_t(v, off + o) != 0) {
                    n += 1;
                }
                slot += 1;
            }
            n
        };
        assert_eq!(count_slots(vars), 16); // 8448/528 chunks
        let z0 = |f: usize| u32_at_t(&vars[(224 * f).div_ceil(64) * 64..], 164) >> 13;
        assert_eq!(z0(0), 0);
        assert_eq!(z0(7), 7 * 528);
        assert_eq!(z0(8), 0, "pane 1 restarts te_beg z at 0");
        assert_eq!(z0(15), 7 * 528);
        // pane 1's odu base (invariant odu_ac_base) = pane 0's + 4224*2.
        let odu = |f: usize| u32_at_t(&invs[f * 352..], 188);
        assert_eq!(odu(8) - odu(0), (4224 * 2) as u32);
        // te_dim z = 4223 on both panes' invariants.
        assert_eq!(u32_at_t(&invs[8 * 352..], 112) >> 13, 4223);
    }

    /// The full FFN gate's shape at test scale: up (streamed) -> swish
    /// -> down (streamed + K-split) — the gate-(c) topology shrunk to
    /// [1,64]->128->swish->64 with chunk 32. Exercises the swish
    /// invocation's barrier chaining between two streamed layers and
    /// the SHARED slot pair (the down layer's chunk-0 data fill waits
    /// the swish's b_out).
    #[test]
    fn streamed_ffn_gate_shape() {
        let cfg = FfnConfig::default();
        let layers = [
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 64,
                n: 128,
                stream: Some(32),
            }),
            FfnLayer::Swish { n: 128, beta: 1.0 },
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 128,
                n: 64,
                stream: Some(32),
            }),
        ];
        let b = build_ffn_blob(&layers, &cfg);
        let (nb, nvars) = check_streamed_barrier_graph(&b);
        // 4 + 2 + 1(eltwise... no: k=128 <= 8192 unsplit, 2 chunks) = 6
        // variants; barriers: b0,b1, b_w+b_c x4 (up), b_out(swish),
        // b_w+b_c x2 (down), b_final = 12.
        assert_eq!((nb, nvars), (12, 6));
    }

    /// The sparse act-feeding weight class: <=4 nonzeros in {-1,+1} per
    /// row — the swish input band |row| <= 4*4 = 16 at ANY width (the
    /// gate-(c) numerics: dense +-1 rows at K=1536 leave the kernel's
    /// probed domain).
    #[test]
    fn sparse_feeds_act_class() {
        let layers = [
            FfnLayer::MatMul(DpuMatMulSpec {
                m: 1,
                k: 1536,
                n: 8960,
                stream: Some(160),
            }),
            FfnLayer::Swish { n: 8960, beta: 1.0 },
        ];
        let cfg = FfnConfig {
            sparse_feeds_act: true,
            ..Default::default()
        };
        for n in (0..8960).step_by(97) {
            let mut row = vec![f32::from(f16_bits_to_f32_pub(0)); 0];
            row.clear();
            let mut nz = 0usize;
            let mut acc = 0.0f32;
            for k in 0..1536 {
                let w = ffn_weight(&layers, 0, n, k, &cfg);
                if w != 0.0 {
                    nz += 1;
                    assert!(w == 1.0 || w == -1.0, "sparse row value {w}");
                }
                acc += w * 4.0; // worst-case |input| = 4
            }
            assert!(nz <= 4, "row {n} has {nz} nonzeros");
            assert!(acc.abs() <= 16.0 && acc.fract() == 0.0, "row {n} bound");
        }
    }

    #[test]
    fn dump_ffn_blob_tmp() {
        let layers = vec![
            crate::workload_shave_act::FfnLayer::MatMul(crate::workload_dpu_mm::DpuMatMulSpec {
                m: 1,
                k: 256,
                n: 448,
                stream: Some(16),
            }),
            crate::workload_shave_act::FfnLayer::Swish { n: 448, beta: 1.0 },
            crate::workload_shave_act::FfnLayer::MatMul(crate::workload_dpu_mm::DpuMatMulSpec {
                m: 1,
                k: 448,
                n: 256,
                stream: Some(16),
            }),
        ];
        let cfg = crate::workload_shave_act::FfnConfig {
            input_name: "input",
            output_name: "output",
            random_post_act_weights: false,
            sparse_feeds_act: true,
            real_mm_weights: None,
        };
        let blob = crate::workload_shave_act::build_ffn_blob(&layers, &cfg);
        // temp_dir, not a hardcoded /tmp/opencode — the first CI run
        // (52541065167) failed this on the runner (no parent dir).
        let path = std::env::temp_dir().join("zeolite-ffn-many.blob");
        std::fs::write(path, &blob).unwrap();
    }
}
