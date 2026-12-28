//! The ONNX → NPU-blob compiler: `zeolite compile <model.onnx> -o <blob>`.
//! One command from a real ONNX file to an NPU-executed workload — no
//! Intel software anywhere in the loop.
//!
//! Pipeline (each stage consumes the prior agents' APIs verbatim —
//! nothing is re-implemented here):
//!
//!   ONNX bytes
//!     -> `onnx::parse_onnx_model`        (front-end: pb -> proto -> IR;
//!                                         its errors ARE the UX)
//!     -> `lower`                          (THIS module: the supported-
//!                                         family checker + ModelIr ->
//!                                         per-conv DpuConvSpec lowering
//!                                         with chain shape inference)
//!     -> `onnx::weights::build_nce_weight_table`
//!                                        (OIYX -> NCE swizzle + KG
//!                                         descriptors + bias word,
//!                                         per conv)
//!     -> `workload_dpu_gen::build_dpu_blob_gen_data`
//!                                        (the chain emitter: N DPU
//!                                         invariant/variant pairs,
//!                                         CMX-resident intermediates,
//!                                         barrier dataflow + ELF
//!                                         emission)
//!     -> blob bytes
//!
//! The supported-family envelope — every constraint below carries the
//! reason it exists, and a violation produces a rejection that says
//! exactly which constraint failed and what would be supported:
//!
//!   1. f16 CONV (graph input FLOAT16; weights FLOAT16 or FLOAT32 —
//!      f32 weights take the single round-to-nearest-even f16
//!      conversion at table build, the same contract as the codegen
//!      agent's reference).
//!   2. a LINEAR CHAIN of 1..=N Conv nodes (conv j's output is conv
//!      j+1's only input; Identity pass-throughs allowed anywhere; a
//!      Relu DIRECTLY after any Conv is folded into it as a PPE
//!      post-op — the standard Relu fusion, rejected anywhere else),
//!      N=1, NCHW rank 4, single graph input/output.
//!   3. dilations [1,1] — the NCE IDU has no dilation.
//!   4. per conv: C_in in 1..=16 (any count: C_in == 4 runs cm-compressed
//!      packed activations; everything else runs the channel-expanded dense
//!      z-line path — the input DMA scatters the packed user data into
//!      z-padded 32-B lines, hardware-validated for every C_in in 1..=16)
//!      or C_in a multiple of 16 above 16 (dense z-lines).
//!      INTERMEDIATE channels (conv j's C_out for j < last) must
//!      additionally be a multiple of 16: the chaining contract is
//!      that conv j's ODU output (z-padded [H][W][align16(C_out)]
//!      lines, CMX-resident) IS conv j+1's dense activation — no DDR
//!      round-trip, no eltwise reorder.
//!   5. per conv: the output is ONE workload when it fits the
//!      per-workload extent (512 per dim, hardware-proven — the "16x16
//!      tile limit" was a misreading of CUBOID_16x16, which is the
//!      MPE's internal granularity, not a workload extent bound); a
//!      taller output splits over H into 16-aligned slabs (at most
//!      MAX_TILES_PER_LAYER), each slab its own invariant/variant pair
//!      with buffer-offset placement, chained inside one DPU work item
//!      (pools: one work item per slab); W is never split (rejected
//!      above the extent — the compiler never splits it either).
//!   6. per conv: kernel extents <= 15 (4-bit register fields),
//!      pads <= 7 (3-bit IDU pad counts), strides <= 8 (3-bit field).
//!   7. the CHAIN CMX plan (all activations + ODU regions + weight
//!      tables, non-overlapping) must fit the workspace budget.
//!   8. a MaxPool directly after any conv (through its fused Relu) is
//!      compiled as a native NCETaskType::MAXPOOL DPU task — unpadded
//!      windows only (the IDU zero-pad wins the max against negative
//!      data), FLOOR rounding, any geometry within the conv register
//!      envelope. A pool anywhere in the chain is supported: a following
//!      Conv consumes the pool's ODU z-line output directly (bit-exact
//!      on hardware, re-probed 2026-11-28 — see the derivation doc's
//!      "The MAXPOOL -> CONV boundary (RESOLVED)"). Consecutive pools
//!      (pool -> pool) are rejected as a non-required extension (the
//!      ONNX front-end ties every pool to its producing conv).
//!   9. an optional classifier HEAD at the chain tail:
//!      Reshape(flat) -> MatMul(K x N, constant f32 weights) ->
//!      Add(constant bias). The head is applied on the HOST (the
//!      CPU-head hybrid: a single K*N-MAC GEMV, trivially fast; NCE
//!      MatMul is a different MPE mode class, deliberately deferred).
//!      The NPU blob computes the TRUNK only; its DDR output (packed
//!      NHWC, the trunk tail) is the head's input — the Reshape's
//!      NCHW-flat reorder happens in the host head. The weights take
//!      the single RNE f16 conversion (the conv-table contract); the
//!      bias stays f32.
//!
//! The graph input is declared in conv0's NATIVE packed-NHWC layout via
//! METADATA STRIDES (derivation doc section (e) item 2 + "The
//! activation layout"): the blob's input TensorRef carries the NCHW
//! logical dims [1, C, H, W] with the packed strides
//! [C*H*W, 1, W*C, C] (elements) — the user supplies input data in that
//! physical packed order. The input DMA moves it into the conv's CMX
//! activation format: a plain 1-D copy when C_in == 4 (cm-compressed
//! packed) or C_in is a multiple of 16 (the z-line format IS the packed
//! order), else a 2-D scatter into z-padded 32-B lines with a zero-pad
//! tail scatter (the golden dma[7]/[8] forms; no eltwise reorder task
//! is emitted — both declaration modes are hardware-proven bit-exact).
//! Only the graph input (DDR, JIT-relocated) and the graph output
//! (DDR, JIT) cross the CMX boundary — intermediates never touch DDR.

use crate::onnx::infer;
use crate::onnx::ir::{ConvSpec, ElemType, ModelIr};
use crate::onnx::weights::{build_nce_weight_table, NceWeightTable};
use crate::workload_dpu_gen::{
    align_up, build_dpu_blob_gen_data, DpuChainWeights, DpuConvSpec, DpuGenConfig, DpuKgPlacement,
    DpuPostOp, DpuTaskCfg, DpuTaskType,
};

/// The maximum number of workload-split slabs per layer. 16 = the
/// NPU40XX SplitLargeInvariants threshold (split_large_invariants.cpp:
/// 26-33, profiling-buffer-driven; the hardware ceiling itself is 64
/// variants per invariant, dpu_variant_invariant_constraint.hpp:13).
pub const MAX_TILES_PER_LAYER: usize = 16;
/// 4-bit kernel_y/kernel_x register fields (vpu_nce_hw_40xx.h:121-125).
pub const MAX_KERNEL: i64 = 15;
/// 3-bit pad_count_{up,left,down,right} variant fields
/// (vpu_nce_hw_40xx.h:275-277).
pub const MAX_PAD: i64 = 7;
/// 3-bit stride / stride_y fields (vpu_nce_hw_40xx.h:133-134,137).
pub const MAX_STRIDE: i64 = 8;
/// The CMX workspace budget past 0x40200000 for a generated plan (the
/// golden map ends at 0x18600; 4 CMX slices of 0x18000 each).
pub const CMX_BUDGET: u64 = 0x6_0000;

#[derive(Debug)]
pub struct CompileError(pub String);

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

fn err<T>(msg: String) -> Result<T, CompileError> {
    Err(CompileError(msg))
}

/// One conv lowered for the NCE: the codegen spec, the NCE weight table
/// (swizzled data + KG descriptors incl. the bias words) and the bias in
/// f32 (for the CPU reference; the table already carries it, this is the
/// decoded view of the same values).
#[derive(Debug)]
pub struct CompiledConv {
    pub spec: DpuConvSpec,
    /// The MaxPool following this conv (if any), as its own NCE task
    /// (DpuTaskType::MaxPool) — the pool's input is the conv's ODU
    /// output, CMX-resident, channels unchanged.
    pub pool: Option<DpuConvSpec>,
    pub weight_table: NceWeightTable,
    pub bias: Vec<f32>,
}

impl CompiledConv {
    /// The f16 weight bits the blob actually carries, as f32 (widened
    /// exactly) — the reference checks against the table, so blob and
    /// reference can never disagree about the weights.
    pub fn weight_f32(&self, o: usize, i: usize, ky: usize, kx: usize) -> f32 {
        let s = &self.spec;
        let p = (o * self.weight_table.kg_slot_bytes) / 2 + (ky * s.kernel_w + kx) * s.c_in + i;
        let bits = u16::from_le_bytes(
            self.weight_table.swizzled_data[2 * p..2 * p + 2]
                .try_into()
                .unwrap(),
        );
        crate::workload_dpu::f16_bits_to_f32_pub(bits)
    }

    /// CPU reference with bias: packed-NHWC f16 input bits (in[h][w][c])
    /// -> packed-NHWC f16 output bits (out[oh][ow][o]). f32 accumulation,
    /// the per-output-channel bias added in f32, the fused Relu (when the
    /// conv carries one) applied as max(0, x) in f32, a single f32->f16
    /// conversion at the output — the workload_dpu_gen reference-conv
    /// pattern extended with the ONNX Conv + Add(bias) + Relu semantics,
    /// matching the PPE FP pipeline order (bias in f32 -> activation ->
    /// f16 convert; the PPE's LRELU negative slope is -0.0, so negative
    /// data becomes POSITIVE zero — expand_dpu_config_invariant_ppe.cpp:
    /// 448-452 — and the reference's literal 0.0 matches; a numerically
    /// negative -0.0 input passes through on both sides under the x<0
    /// comparator semantics).
    pub fn conv_reference(&self, input_f16: &[u16]) -> Vec<u16> {
        let s = &self.spec;
        let f16 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
        let mut out = vec![0u16; s.out_h() * s.out_w() * s.c_out];
        for oy in 0..s.out_h() {
            for ox in 0..s.out_w() {
                for o in 0..s.c_out {
                    let mut acc = 0.0f32;
                    for ky in 0..s.kernel_h {
                        for kx in 0..s.kernel_w {
                            let iy = (oy * s.stride_y + ky) as isize - s.pad_top as isize;
                            let ix = (ox * s.stride_x + kx) as isize - s.pad_left as isize;
                            if iy < 0 || ix < 0 || iy >= s.in_h as isize || ix >= s.in_w as isize {
                                continue; // zero pad
                            }
                            for i in 0..s.c_in {
                                let v =
                                    f16(input_f16
                                        [((iy as usize) * s.in_w + ix as usize) * s.c_in + i]);
                                acc += self.weight_f32(o, i, ky, kx) * v;
                            }
                        }
                    }
                    let biased = if o < self.bias.len() {
                        acc + self.bias[o]
                    } else {
                        acc
                    };
                    let activated = if s.post_op == DpuPostOp::Relu && biased < 0.0 {
                        0.0
                    } else {
                        biased
                    };
                    out[(oy * s.out_w() + ox) * s.c_out + o] =
                        crate::workload_dpu::f32_to_f16_bits_generic_pub(activated);
                }
            }
        }
        out
    }
}

/// The classifier head, lowered for the HOST: the Reshape is a no-op on
/// the flat buffer, the Add folds into the MatMul bias. The weights take
/// the single RNE f16 conversion (the same contract as the conv weight
/// tables — the reference and the runtime can never disagree about a
/// weight); the bias stays f32. Row-major [out_features][in_features]
/// (transposed from the ONNX [K, N] initializer).
#[derive(Debug)]
pub struct CompiledHead {
    /// f16 bits, [out_features][in_features].
    pub weight_f16: Vec<u16>,
    pub bias: Vec<f32>,
    pub in_features: usize,
    pub out_features: usize,
}

impl CompiledHead {
    /// Weight element as f32 (the f16 bits widened exactly — the fixed
    /// widener, never a round-trip).
    pub fn weight_f32(&self, j: usize, k: usize) -> f32 {
        crate::workload_dpu::f16_bits_to_f32_pub(self.weight_f16[j * self.in_features + k])
    }
}

/// A whole lowered model: the conv chain, the graph I/O shapes/names.
#[derive(Debug)]
pub struct CompiledModel {
    pub convs: Vec<CompiledConv>,
    /// The host-side classifier head (Reshape -> MatMul -> Add at the
    /// chain tail), when the model carries one. The NPU blob computes
    /// the TRUNK only — the head is applied to the trunk's DDR output
    /// on the host (the sanctioned CPU-head hybrid: a single
    /// K*N-MAC GEMV, trivially fast; NCE-MatMul is a different MPE
    /// mode class, deliberately deferred).
    pub head: Option<CompiledHead>,
    /// The head lowered onto the NPU (--npu-head): the classifier GEMV as
    /// ONE more DPU layer at the chain tail — a KY=H x KX=W kernel CONV
    /// over the trunk tail's [H][W][C] activation (C_in = C, C_out = N,
    /// output 1x1, the Add folded into the KG bias word). This is the
    /// REAL compiler's own answer for a head MatMul on NPU4000: the
    /// compiler-as-oracle blob for [1,256]x[256,10]+Add carries NO SHAVE
    /// sections and one extra DPU task per cluster with the 1x1-conv
    /// register signature (CUBOID_16x16 MPE mode, weight_num =
    /// align16(N), weight_size = K, the PPE FP pipeline applying the
    /// KG-table bias) — see docs/dpu-field-derivation.md "The NCE
    /// MatMul". `None` = the host head (the default; the blob is the
    /// trunk only).
    pub npu_head: Option<CompiledConv>,
    /// Logical NCHW dims of the graph input [1, C_in0, H, W].
    pub input_dims: [i64; 4],
    /// Logical NCHW dims of the BLOB's output (the trunk tail):
    /// [1, C_out_last, H, W]. With a head, the ONNX graph's declared
    /// output is [1, out_features] — produced on the host.
    pub output_dims: [i64; 4],
    /// The graph's input tensor name, and the BLOB output's tensor name
    /// (the trunk-tail value — with a head, the head's input).
    pub input_name: String,
    pub output_name: String,
}

impl CompiledModel {
    /// The chained CPU reference: conv0's packed-NHWC f16 input ->
    /// conv N-1's packed-NHWC f16 output, each conv's f16 output bits
    /// fed verbatim into the next — exactly what the hardware does
    /// (every intermediate is a CMX-resident f16 ODU output; when the
    /// intermediate channels are a multiple of 16, the z-line ODU
    /// layout and the packed-NHWC input layout are the same memory).
    pub fn chain_reference(&self, input_f16: &[u16]) -> Vec<u16> {
        let mut cur = input_f16.to_vec();
        for c in &self.convs {
            cur = c.conv_reference(&cur);
            if let Some(pool) = &c.pool {
                cur = crate::workload_dpu_gen::maxpool_reference_gen(pool, &cur);
            }
        }
        cur
    }

    /// The per-layer codegen specs: each conv, followed by its MaxPool
    /// when present (the chain's task order).
    pub fn specs(&self) -> Vec<DpuConvSpec> {
        let mut out = Vec::new();
        for c in &self.convs {
            out.push(c.spec);
            if let Some(pool) = &c.pool {
                out.push(*pool);
            }
        }
        out
    }

    /// The last layer's spec (a pool when the chain ends in one).
    pub fn last_layer(&self) -> &DpuConvSpec {
        let last = self.convs.last().expect("non-empty chain");
        last.pool.as_ref().unwrap_or(&last.spec)
    }

    /// The BLOB's layer list: the trunk layers plus the NPU head layer
    /// when one was lowered (--npu-head). This is what `emit_blob`
    /// compiles and what the blob's output shape derives from.
    pub fn blob_specs(&self) -> Vec<DpuConvSpec> {
        let mut out = self.specs();
        if let Some(h) = &self.npu_head {
            out.push(h.spec);
        }
        out
    }

    /// The blob's last layer (the NPU head when present — its output is
    /// the logits, [1, N, 1, 1] packed = N f16 in DDR).
    pub fn blob_last_layer(&self) -> &DpuConvSpec {
        match &self.npu_head {
            Some(h) => &h.spec,
            None => self.last_layer(),
        }
    }

    /// The NPU-head CPU reference: the head-conv applied to the trunk's
    /// packed-NHWC f16 output bits — the same f32-accumulate + KG-bias +
    /// single-f16-round pipeline `CompiledConv::conv_reference` models,
    /// i.e. exactly what the head DPU task computes. Returns the N logit
    /// f16 bits (the blob's output layout).
    pub fn npu_head_reference(&self, trunk_f16: &[u16]) -> Vec<u16> {
        self.npu_head
            .as_ref()
            .expect("npu head")
            .conv_reference(trunk_f16)
    }

    /// Apply the host head to a trunk output: packed-NHWC f16 bits
    /// [H][W][C] -> 10-class logits (f32). The NCHW-flat reorder (the
    /// Reshape's semantics: the ONNX NCHW trunk value flattened C-order)
    /// happens here — the NPU writes packed NHWC, the head's [K, N]
    /// weight expects [C][H][W]. f32 accumulation, f16 weights widened
    /// exactly, f32 bias (the Add folded in).
    pub fn head_logits(&self, trunk_f16: &[u16]) -> Vec<f32> {
        let head = self.head.as_ref().expect("head");
        let last = self.last_layer();
        let (h, w, c) = (last.out_h(), last.out_w(), last.c_out);
        assert_eq!(trunk_f16.len(), h * w * c, "trunk output size");
        let mut logits = vec![0.0f32; head.out_features];
        for j in 0..head.out_features {
            let mut acc = 0.0f32;
            for k in 0..head.in_features {
                // NCHW-flat index k = (c*H + y)*W + x; the trunk's packed
                // NHWC index is (y*W + x)*C + c.
                let cc = k / (h * w);
                let rem = k % (h * w);
                let y = rem / w;
                let x = rem % w;
                let v = crate::workload_dpu::f16_bits_to_f32_pub(trunk_f16[(y * w + x) * c + cc]);
                acc += head.weight_f32(j, k) * v;
            }
            acc += head.bias[j];
            logits[j] = acc;
        }
        logits
    }

    /// The full CPU reference: packed-NHWC f16 input -> trunk output +
    /// head logits. The head consumes the CHAIN REFERENCE's trunk bits
    /// (bit-identical to what the NPU produces — verified separately).
    pub fn full_reference(&self, input_f16: &[u16]) -> (Vec<u16>, Vec<f32>) {
        let trunk = self.chain_reference(input_f16);
        let logits = self.head_logits(&trunk);
        (trunk, logits)
    }

    /// Argmax over logits (the predicted class). First-max wins ties,
    /// deterministic.
    pub fn argmax(logits: &[f32]) -> usize {
        let mut best = 0usize;
        for (j, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = j;
            }
        }
        best
    }
}

/// The supported-family checker + lowering. Every rejection names the
/// constraint, the offending value, and what would be accepted. Shape
/// inference runs through the chain: conv j's inferred output dims are
/// conv j+1's input dims.
pub fn lower(ir: &ModelIr) -> Result<CompiledModel, CompileError> {
    lower_opt(ir, false)
}

/// `lower` with the head-placement switch: `npu_head = true` lowers the
/// classifier head onto the NPU as one more DPU layer (the oracle's own
/// emission for a head MatMul on NPU4000); `false` keeps the host head
/// (the blob is the trunk only — the default).
pub fn lower_opt(ir: &ModelIr, npu_head: bool) -> Result<CompiledModel, CompileError> {
    if ir.convs.is_empty() {
        return err(format!(
            "graph '{}' has no Conv node — this compiler covers chains of Conv nodes",
            ir.graph_name
        ));
    }
    if ir.inputs.len() != 1 {
        return err(format!(
            "graph must have exactly 1 input, got {} — the NCE workload is single-input",
            ir.inputs.len()
        ));
    }
    if ir.outputs.len() != 1 {
        return err(format!(
            "graph must have exactly 1 output, got {} — the NCE workload is single-output",
            ir.outputs.len()
        ));
    }
    let input = &ir.inputs[0];
    if input.dims.len() != 4 {
        return err(format!(
            "input '{}' must be NCHW rank 4, got rank {}",
            input.name,
            input.dims.len()
        ));
    }
    if input.dims[0] != 1 {
        return err(format!(
            "batch size {} not supported — the NCE workload is single-batch (N=1)",
            input.dims[0]
        ));
    }
    if input.elem != ElemType::F16 {
        return err(format!(
            "input '{}' has element type {:?} — the NCE compute path is f16; declare the \
             graph input as FLOAT16 (ONNX elem type 10)",
            input.name, input.elem
        ));
    }
    if ir.outputs[0].elem != ElemType::F16 {
        return err(format!(
            "output '{}' has element type {:?} — the NCE compute path is f16; declare the \
             graph output as FLOAT16 (ONNX elem type 10)",
            ir.outputs[0].name, ir.outputs[0].elem
        ));
    }

    // --- the chain loop: shape inference + per-conv family checks ----
    let mut dims = input.dims.clone();
    let mut convs = Vec::with_capacity(ir.convs.len());
    for (j, conv) in ir.convs.iter().enumerate() {
        let name = node_name(conv);
        // A Conv consuming a MaxPool's ODU output: RESOLVED 2026-11-28
        // (stage11-poolconv). The recorded "stale bytes at the pool's
        // completion barrier" could NOT be reproduced with the current
        // emitter (the per-layer DPU work items + the pool's wt_offset =
        // its input activation, both landed during the 2026-11-28
        // bisection): conv-relu-pool-conv is bit-exact on hardware for
        // every probed geometry (8x8/12x12/16x16 inputs, 1x1 and 3x3
        // consuming convs — docs/dpu-field-derivation.md "The MAXPOOL ->
        // CONV boundary (RESOLVED)"). The re-probe vehicle's first
        // failure traced to its own CPU reference numbering the
        // consuming conv's weight layer without counting the pool layer
        // — deterministic wrong bytes that mimic the recorded symptom;
        // the recorded probes are best explained by the same class of
        // harness bug on top of the pre-bisection emitter.
        if conv.dilations != [1, 1] {
            return err(format!(
                "conv '{name}': dilations {:?} not supported — the NCE IDU has no \
                 dilation; use [1, 1]",
                conv.dilations
            ));
        }
        for (axis, k) in [("kernel_h", conv.kernel[0]), ("kernel_w", conv.kernel[1])] {
            if k < 1 || k > MAX_KERNEL {
                return err(format!(
                    "conv '{name}': {axis} {k} outside the supported range 1..={MAX_KERNEL} \
                     (4-bit register field)"
                ));
            }
        }
        for (axis, s) in [("stride_h", conv.strides[0]), ("stride_w", conv.strides[1])] {
            if s < 1 || s > MAX_STRIDE {
                return err(format!(
                    "conv '{name}': {axis} {s} outside the supported range 1..={MAX_STRIDE} \
                     (3-bit register field)"
                ));
            }
        }
        // auto_pad resolves to explicit per-side pads (infer::effective_pads)
        // — SAME_UPPER/SAME_LOWER are fine, the IDU takes pad counts.
        let pads = infer::effective_pads(
            [dims[2], dims[3]],
            conv.kernel,
            conv.strides,
            conv.dilations,
            conv.auto_pad,
            conv.pads,
        )
        .map_err(|e| CompileError(format!("conv '{name}': {}", e.0)))?;
        for (axis, side) in [("h", 0usize), ("w", 1usize)] {
            for (_end, v) in [("begin", pads[side][0]), ("end", pads[side][1])] {
                if v > MAX_PAD {
                    return err(format!(
                        "conv '{name}': {} pad {} exceeds the {}-bit IDU pad_count field \
                         (max {}) — reduce the padding or the kernel",
                        axis, v, 3, MAX_PAD
                    ));
                }
            }
        }
        let c_in = conv.in_channels;
        if c_in < 1 {
            return err(format!(
                "conv '{name}': in_channels {c_in} must be >= 1",
                name = name
            ));
        }
        if c_in > 16 && c_in % 16 != 0 {
            return err(format!(
                "conv '{name}': C_in = {c_in} — input channels above 16 must be a multiple of 16 \
                 (dense z-line activations); 1..=16 are all supported (C_in == 4 runs \
                 cm-compressed, the rest run the channel-expanded dense path — see \
                 docs/dpu-field-derivation.md, 'The 4 < C_in < 16 activation format')"
            ));
        }
        // The chaining contract on intermediates (see the module doc,
        // constraint 4): conv j's ODU z-line output is the next layer's
        // dense activation only when the channel count is a multiple of
        // 16 — the next layer is conv j+1 (dense IDU) or the conv's own
        // MaxPool (NCEMaxPoolOp's channel alignment is getAlignment(f16)
        // = 16, aligned_channels_ops.cpp:82 — the pool reads the same
        // z-line format).
        if (j + 1 < ir.convs.len() || conv.pool.is_some()) && conv.out_channels % 16 != 0 {
            return err(format!(
                "conv '{name}': intermediate output '{}' has C_out = {} — chained \
                 intermediates must be a multiple of 16: the conv's ODU writes \
                 z-padded [H][W][align16(C_out)] lines into CMX and the next conv's \
                 dense IDU reads them directly as its activation (no DDR round-trip); \
                 a non-multiple-of-16 intermediate would need a packed cm-compressed \
                 layout (an eltwise reorder task, not compiled yet)",
                conv.output, conv.out_channels
            ));
        }
        // Output shape via the front-end's inference (also validates the
        // kernel fits the padded input and the channels match `dims`).
        let out_shape = infer::conv_output_shape(conv, &dims)
            .map_err(|e| CompileError(format!("conv '{name}': {}", e.0)))?;
        let (out_h, out_w) = (out_shape[2] as usize, out_shape[3] as usize);
        if out_h < 1 || out_w < 1 {
            return err(format!("conv '{name}': empty output {out_h}x{out_w}"));
        }

        let spec = DpuConvSpec {
            task: DpuTaskType::Conv,
            c_in: c_in as usize,
            c_out: conv.out_channels as usize,
            kernel_h: conv.kernel[0] as usize,
            kernel_w: conv.kernel[1] as usize,
            stride_y: conv.strides[0] as usize,
            stride_x: conv.strides[1] as usize,
            pad_top: pads[0][0] as usize,
            pad_bottom: pads[0][1] as usize,
            pad_left: pads[1][0] as usize,
            pad_right: pads[1][1] as usize,
            in_h: dims[2] as usize,
            in_w: dims[3] as usize,
            post_op: if conv.post_relu {
                DpuPostOp::Relu
            } else {
                DpuPostOp::None
            },
            pallet: None,
            fp_scale: None,
        };

        // Workload-split slab count (output tiling): a conv whose output
        // is taller than the single-workload extent splits over H into
        // one slab per tile (DpuConvSpec::tiles — the real compiler's
        // own H-slab split); the slab count must stay inside the
        // per-layer budget.
        let n_tiles = spec.tiles().len();
        if out_w > crate::workload_dpu_gen::MAX_WORKLOAD_DIM {
            return err(format!(
                "conv '{name}': output width {out_w} exceeds the per-workload extent \
                 {} — W is never split (no compiler blob splits it, up to 224 \
                 observed); shrink the input width",
                crate::workload_dpu_gen::MAX_WORKLOAD_DIM
            ));
        }
        if n_tiles > MAX_TILES_PER_LAYER {
            return err(format!(
                "conv '{name}': output {out_h}x{out_w} needs {n_tiles} workload-split \
                 slabs (limit {MAX_TILES_PER_LAYER} per layer — the NPU40XX \
                 SplitLargeInvariants threshold, split_large_invariants.cpp:26-33; \
                 the hardware ceiling is 64 variants per invariant); shrink the \
                 input or raise the stride"
            ));
        }

        // Weights + bias through the front-end's table builder (never
        // re-implemented): f32 weights take the single RNE f16 conversion.
        let w = ir.tensor(&conv.weights).ok_or_else(|| {
            CompileError(format!(
                "conv '{name}': weight initializer '{}' not found",
                conv.weights
            ))
        })?;
        let bias_data = conv
            .bias
            .as_ref()
            .and_then(|nm| ir.tensor(nm).map(|t| &t.data));
        let weight_table = build_nce_weight_table(&w.data, conv, bias_data)
            .map_err(|e| CompileError(format!("conv '{name}': {}", e.0)))?;
        let bias: Vec<f32> = match bias_data {
            None => Vec::new(),
            Some(b) => (0..conv.out_channels as usize)
                .map(|k| b.elem_f32(k))
                .collect(),
        };

        // The conv's MaxPool (if any): its own NCE task consuming the
        // conv's ODU output. Same register-field envelope as conv
        // (NCEMaxPoolOp::isSupported reuses NCEInvariant::
        // isAttrsSupported, nce_max_pool.cpp:104-108).
        let mut pool_spec = None;
        if let Some(pool) = &conv.pool {
            let pname = &pool.output;
            for (axis, k) in [("kernel_h", pool.kernel[0]), ("kernel_w", pool.kernel[1])] {
                if k < 1 || k > MAX_KERNEL {
                    return err(format!(
                        "maxpool '{pname}': {axis} {k} outside the supported range \
                         1..={MAX_KERNEL} (4-bit register field)"
                    ));
                }
            }
            for (axis, s) in [("stride_h", pool.strides[0]), ("stride_w", pool.strides[1])] {
                if s < 1 || s > MAX_STRIDE {
                    return err(format!(
                        "maxpool '{pname}': {axis} {s} outside the supported range \
                         1..={MAX_STRIDE} (3-bit register field)"
                    ));
                }
            }
            let ppads = infer::effective_pads(
                [out_shape[2], out_shape[3]],
                pool.kernel,
                pool.strides,
                [1, 1],
                pool.auto_pad,
                pool.pads,
            )
            .map_err(|e| CompileError(format!("maxpool '{pname}': {}", e.0)))?;
            for (side, v) in [
                ("begin_h", ppads[0][0]),
                ("begin_w", ppads[1][0]),
                ("end_h", ppads[0][1]),
                ("end_w", ppads[1][1]),
            ] {
                if v != 0 {
                    return err(format!(
                        "maxpool '{pname}': {side} pad {v} not supported — the IDU \
                         inserts ZERO pad data and a zero would win the max against \
                         negative data (the npu_compiler's own padded-pool workaround \
                         is a slice+concat edge replication, handle_large_kernels.cpp:\
                         578-611, not compiled here); use an unpadded window \
                         (pads [0,0,0,0], auto_pad NOTSET/VALID)"
                    ));
                }
            }
            let pool_out_h = (out_shape[2] - pool.kernel[0]) / pool.strides[0] + 1;
            let pool_out_w = (out_shape[3] - pool.kernel[1]) / pool.strides[1] + 1;
            if pool_out_h < 1 || pool_out_w < 1 {
                return err(format!(
                    "maxpool '{pname}': empty output {pool_out_h}x{pool_out_w} — the \
                     window {}x{} does not fit the {}x{} input",
                    pool.kernel[0], pool.kernel[1], out_shape[2], out_shape[3]
                ));
            }
            let c = conv.out_channels;
            pool_spec = Some(DpuConvSpec {
                task: DpuTaskType::MaxPool,
                c_in: c as usize,
                c_out: c as usize,
                kernel_h: pool.kernel[0] as usize,
                kernel_w: pool.kernel[1] as usize,
                stride_y: pool.strides[0] as usize,
                stride_x: pool.strides[1] as usize,
                pad_top: 0,
                pad_bottom: 0,
                pad_left: 0,
                pad_right: 0,
                in_h: out_shape[2] as usize,
                in_w: out_shape[3] as usize,
                post_op: DpuPostOp::None,
                pallet: None,
                fp_scale: None,
            });
            dims = vec![1, c, pool_out_h, pool_out_w];

            // Pools tile the same way when their output is taller than
            // the extent (each slab an independent single-variant work
            // item — the chained-DW bug, see the chain emitter).
            let n_tiles = pool_spec.as_ref().unwrap().tiles().len();
            if n_tiles > MAX_TILES_PER_LAYER {
                return err(format!(
                    "maxpool '{pname}': output {pool_out_h}x{pool_out_w} needs {n_tiles} \
                     workload-split slabs (limit {MAX_TILES_PER_LAYER} per layer — the \
                     NPU40XX SplitLargeInvariants threshold); shrink the input or \
                     raise the stride"
                ));
            }
        }

        convs.push(CompiledConv {
            spec,
            pool: pool_spec,
            weight_table,
            bias,
        });
        if conv.pool.is_none() {
            dims = out_shape;
        }
    }

    // The classifier head, when the chain tail runs into one: the head
    // is HOST-side, so the blob's output is the TRUNK tail (the head's
    // input value) and the graph's declared output [1, N] is what the
    // host produces.
    let mut compiled_head = None;
    let mut npu_head_layer = None;
    let blob_output_name;
    if let Some(head) = &ir.head {
        let last = &dims; // [1, C, H, W] of the trunk tail
        let flat = last[1] * last[2] * last[3];
        if flat != head.in_features {
            return err(format!(
                "head MatMul expects K = {} features but the trunk tail '{}' flattens \
                 to {} ({}x{}x{}) — the head does not fit this trunk",
                head.in_features, head.input, flat, last[1], last[2], last[3]
            ));
        }
        let w = ir.tensor(&head.weights).ok_or_else(|| {
            CompileError(format!(
                "head: weight initializer '{}' not found",
                head.weights
            ))
        })?;
        if w.dims != [head.in_features, head.out_features] {
            return err(format!(
                "head: weight initializer '{}' has dims {:?}, expected [{}, {}]",
                w.name, w.dims, head.in_features, head.out_features
            ));
        }
        if w.elem == ElemType::F16 {
            return err(format!(
                "head: weight initializer '{}' is FLOAT16 — f32 head weights only \
                 (the single RNE f16 conversion happens at lowering, the same \
                 contract as the conv weight tables)",
                w.name
            ));
        }
        let b = ir.tensor(&head.bias).ok_or_else(|| {
            CompileError(format!("head: bias initializer '{}' not found", head.bias))
        })?;
        let bn: i64 = b.dims.iter().product();
        if bn != head.out_features {
            return err(format!(
                "head: bias initializer '{}' has {} elements, expected {}",
                b.name, bn, head.out_features
            ));
        }
        // f32 -> f16 (single RNE), transposed to [N][K].
        let mut weight_f16 = vec![0u16; (head.in_features * head.out_features) as usize];
        for k in 0..head.in_features as usize {
            for j in 0..head.out_features as usize {
                weight_f16[j * head.in_features as usize + k] =
                    crate::workload_dpu::f32_to_f16_bits_generic_pub(
                        w.data.elem_f32(k * head.out_features as usize + j),
                    );
            }
        }
        let bias: Vec<f32> = (0..head.out_features as usize)
            .map(|j| b.data.elem_f32(j))
            .collect();
        let declared = &ir.outputs[0].dims;
        if declared.len() != 2 || declared[0] != 1 || declared[1] != head.out_features {
            return err(format!(
                "graph output '{}' declares {:?}, the head computes [1, {}] — fix the \
                 model's output ValueInfo",
                ir.outputs[0].name, declared, head.out_features
            ));
        }
        compiled_head = Some(CompiledHead {
            weight_f16,
            bias,
            in_features: head.in_features as usize,
            out_features: head.out_features as usize,
        });
        if npu_head {
            npu_head_layer = Some(lower_npu_head_layer(
                compiled_head.as_ref().unwrap(),
                last,
                &ir.outputs[0].name,
            )?);
            // The blob's output IS the head's output value (the graph's
            // declared output, [1, N]).
            blob_output_name = ir.outputs[0].name.clone();
        } else {
            blob_output_name = head.input.clone();
        }
    } else {
        blob_output_name = ir.outputs[0].name.clone();
        // The graph output's declared shape must agree with the chain's
        // inferred final shape.
        let declared = &ir.outputs[0].dims;
        if declared.len() != 4
            || declared[0] != 1
            || declared[1] != ir.convs.last().unwrap().out_channels
            || declared[2] != dims[2]
            || declared[3] != dims[3]
        {
            return err(format!(
                "graph output '{}' declares {:?}, the conv chain computes {:?} — fix the \
                 model's output ValueInfo",
                ir.outputs[0].name, declared, dims
            ));
        }
    }

    // CMX budget: the whole chain's plan (activations + ODU regions +
    // weight tables, non-overlapping) must fit the workspace. The layer
    // list interleaves each conv's MaxPool (no KG region, size 0); the
    // NPU head (when lowered) is one more conv layer with its own KG
    // regions.
    let mut layer_specs: Vec<DpuConvSpec> = Vec::new();
    let mut kg_sizes: Vec<usize> = Vec::new();
    for c in &convs {
        let kg = c.weight_table.kg_table.len() / 16 * c.weight_table.kg_slot_bytes;
        layer_specs.push(c.spec);
        kg_sizes.push(kg);
        if let Some(pool) = &c.pool {
            layer_specs.push(*pool);
            kg_sizes.push(0);
        }
    }
    if let Some(h) = &npu_head_layer {
        let kg = h.weight_table.kg_table.len() / 16 * h.weight_table.kg_slot_bytes;
        layer_specs.push(h.spec);
        kg_sizes.push(kg);
    }
    let (_, plan_end) =
        crate::workload_dpu_gen::DpuCmxPlan::for_chain(&layer_specs, &kg_sizes, 0, 0);
    if plan_end > CMX_BUDGET {
        return err(format!(
            "the {}-conv chain needs {plan_end:#x} bytes of CMX workspace (budget \
             {CMX_BUDGET:#x}) — the activations + outputs + weight tables do not fit a \
             single CMX residency; shrink the input or the channel counts",
            convs.len()
        ));
    }

    let output_dims = if npu_head_layer.is_some() {
        // The blob's output is the head's logits: [1, N, 1, 1] (packed
        // NHWC over one position = N f16 contiguous).
        vec![1, compiled_head.as_ref().unwrap().out_features as i64, 1, 1]
    } else {
        dims.clone()
    };

    Ok(CompiledModel {
        convs,
        head: compiled_head,
        npu_head: npu_head_layer,
        input_dims: [input.dims[0], input.dims[1], input.dims[2], input.dims[3]],
        output_dims: output_dims.try_into().unwrap(),
        input_name: input.name.clone(),
        output_name: blob_output_name,
    })
}

#[allow(dead_code)]
fn lower_specs(convs: &[CompiledConv]) -> Vec<DpuConvSpec> {
    let mut out = Vec::new();
    for c in convs {
        out.push(c.spec);
        if let Some(pool) = &c.pool {
            out.push(*pool);
        }
    }
    out
}

/// Lower the classifier head onto the NPU as ONE more DPU layer: the
/// head GEMV y[n] = Σ_k W[n][k]·x[k] + b[n] over the trunk tail
/// [1, C, H, W] (x NCHW-flat, k = c·(H·W) + y·W + x) is EXACTLY a
/// KY=H × KX=W kernel CONV over the trunk's packed-NHWC [H][W][C]
/// activation with C_in = C, C_out = N, pads 0, strides 1, output 1x1:
///
///   conv out[n] = Σ_{i,ky,kx} W'[n][i][ky][kx] · act[ky][kx][i]
///               = Σ_{i,ky,kx} W[n][ i·(H·W) + ky·W + kx ] · v[i][ky][kx]
///
/// with v[i][ky][kx] the semantic NCHW value at the trunk tail = x[k],
/// so W'[n][i][ky][kx] := W[n][ i·(H·W) + ky·W + kx ] — the [K, N]
/// MatMul initializer read as [C, H, W, N] and transposed to OIYX. The
/// Add folds into the KG weight-table bias word (the conv-bias
/// mechanism, stage10-integrate). This is the register signature the
/// REAL compiler emits for the same head (the compiler-as-oracle blob:
/// one extra DPU task per cluster, CUBOID_16x16 MPE mode, weight_num =
/// align16(N), weight_size = K, no SHAVE sections — see
/// docs/dpu-field-derivation.md "The NCE MatMul"); the oracle frames it
/// as a 1x1 kernel over a 1x1 x Z=K tensor, this framing as a HxW
/// kernel over the trunk's own [H][W][C] z-lines — the same KG data
/// extent (K weights per output) through the already-hardware-proven
/// C_in = multiple-of-16 dense path and the pool->conv chaining
/// boundary (stage11-poolconv).
fn lower_npu_head_layer(
    head: &CompiledHead,
    trunk_dims: &[i64],
    output_name: &str,
) -> Result<CompiledConv, CompileError> {
    let [_, c, h, w] = [trunk_dims[0], trunk_dims[1], trunk_dims[2], trunk_dims[3]];
    let (n, k) = (head.out_features, head.in_features);
    if (c as usize) * h as usize * w as usize != k {
        return err(format!(
            "npu-head: the trunk tail {c}x{h}x{w} flattens to {} features but the head \
             MatMul expects K = {k}",
            c as usize * h as usize * w as usize
        ));
    }
    if c % 16 != 0 && c != 4 {
        return err(format!(
            "npu-head: the trunk tail has C = {c} channels — the head GEMV lowers to a \
             {h}x{w}-kernel conv over the tail's z-line activation, which needs C to be \
             a multiple of 16 (or exactly 4); use the host head (drop --npu-head)"
        ));
    }
    if h > MAX_KERNEL || w > MAX_KERNEL {
        return err(format!(
            "npu-head: the trunk tail is {h}x{w} — the head GEMV lowers to a \
             {h}x{w}-kernel conv and kernel extents are limited to \
             1..={MAX_KERNEL} (4-bit register field); use the host head (drop \
             --npu-head)"
        ));
    }
    if n < 1 {
        return err(format!("npu-head: head has {n} output features"));
    }
    // The synthetic OIYX weight: W'[o][i][y][x] = W[o][ i*(H*W) + y*W + x ]
    // (the [N][K] row-major f16 bits, K read as [C][H][W]).
    let mut oiyx = vec![0u16; n * k];
    for o in 0..n {
        for i in 0..c as usize {
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let oi = ((o * c as usize + i) * h as usize + y) * w as usize + x;
                    oiyx[oi] = head.weight_f16[o * k + i * (h * w) as usize + y * w as usize + x];
                }
            }
        }
    }
    let conv_spec = crate::onnx::ir::ConvSpec {
        input: String::new(),
        output: output_name.to_string(),
        weights: String::new(),
        bias: None,
        pads: [0; 4],
        strides: [1, 1],
        dilations: [1, 1],
        group: 1,
        auto_pad: crate::onnx::ir::AutoPad::NotSet,
        in_channels: c,
        out_channels: n as i64,
        kernel: [h, w],
        post_relu: false,
        pool: None,
    };
    let bias = crate::onnx::ir::TensorData::F32(head.bias.clone());
    let weight_table = crate::onnx::weights::build_nce_weight_table(
        &crate::onnx::ir::TensorData::F16(oiyx),
        &conv_spec,
        Some(&bias),
    )
    .map_err(|e| CompileError(format!("npu-head: {}", e.0)))?;
    Ok(CompiledConv {
        spec: DpuConvSpec {
            task: DpuTaskType::Conv,
            c_in: c as usize,
            c_out: n,
            kernel_h: h as usize,
            kernel_w: w as usize,
            stride_y: 1,
            stride_x: 1,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
            in_h: h as usize,
            in_w: w as usize,
            post_op: DpuPostOp::None,
            pallet: None,
            fp_scale: None,
        },
        pool: None,
        weight_table,
        bias: head.bias.clone(),
    })
}

fn node_name(conv: &ConvSpec) -> &str {
    &conv.output
}

/// Assembles the constant section `[conv0 act zero pad | conv0 KG data |
/// conv0 KG table | conv1 KG data | conv1 KG table | ...]` and emits the
/// blob through the chain emitter. The input/output TensorRefs carry the
/// NCHW logical dims from the ONNX with the packed native strides
/// (conv0's input, the last conv's output — see the module doc).
pub fn emit_blob(model: &CompiledModel) -> Vec<u8> {
    let s0 = &model.convs[0].spec;
    let pad_bytes = s0.act_region_bytes() - s0.act_bytes();
    let mut cursor = align_up(pad_bytes, 64);
    // One KG placement per LAYER (conv specs carry their table, pool
    // layers carry a zero placement — no weights). The NPU head (when
    // lowered) is one more conv layer with its own table.
    let mut placements = Vec::with_capacity(model.convs.len() * 2 + 1);
    let mut table_layers: Vec<&crate::onnx::weights::NceWeightTable> = Vec::new();
    for c in &model.convs {
        let t = &c.weight_table;
        let kg_data_off = cursor;
        cursor = align_up(cursor + t.swizzled_data.len(), 64);
        let kg_table_off = cursor;
        cursor = align_up(cursor + t.kg_table.len(), 64);
        placements.push(DpuKgPlacement {
            kg_data_off,
            kg_table_off,
            kg_slot_bytes: t.kg_slot_bytes,
            kg_entry_count: t.kg_table.len() / 16,
        });
        table_layers.push(t);
        if c.pool.is_some() {
            placements.push(DpuKgPlacement {
                kg_data_off: 0,
                kg_table_off: 0,
                kg_slot_bytes: 0,
                kg_entry_count: 0,
            });
        }
    }
    if let Some(h) = &model.npu_head {
        let t = &h.weight_table;
        let kg_data_off = cursor;
        cursor = align_up(cursor + t.swizzled_data.len(), 64);
        let kg_table_off = cursor;
        cursor = align_up(cursor + t.kg_table.len(), 64);
        placements.push(DpuKgPlacement {
            kg_data_off,
            kg_table_off,
            kg_slot_bytes: t.kg_slot_bytes,
            kg_entry_count: t.kg_table.len() / 16,
        });
        table_layers.push(t);
    }
    let mut constant = vec![0u8; cursor];
    // The copy loop pairs each table-carrying layer with ITS placement —
    // the layer list interleaves zero placements for pool layers, so
    // zipping convs with the full layer list would pair a post-pool
    // conv with the pool's zero placement (its weights would land at
    // the section start while the descriptor points at the planned slot
    // — every consuming-conv output NaN; found by the stage11-poolconv
    // oracle differential).
    for (t, p) in table_layers
        .iter()
        .zip(placements.iter().filter(|p| p.kg_entry_count > 0))
    {
        constant[p.kg_data_off..p.kg_data_off + t.swizzled_data.len()]
            .copy_from_slice(&t.swizzled_data);
        constant[p.kg_table_off..p.kg_table_off + t.kg_table.len()].copy_from_slice(&t.kg_table);
    }

    build_dpu_blob_gen_data(
        &model.blob_specs(),
        &DpuGenConfig {
            input_name: &model.input_name,
            output_name: &model.output_name,
        },
        &DpuChainWeights {
            constant_bytes: constant,
            pad_bytes,
            convs: placements,
        },
    )
}

/// ONNX bytes -> blob bytes. The front-end's parse errors surface
/// verbatim (they are the UX).
pub fn compile_model(bytes: &[u8]) -> Result<(CompiledModel, Vec<u8>), CompileError> {
    compile_model_opt(bytes, false)
}

/// `compile_model` with the head-placement switch (`--npu-head`: the
/// classifier head lowers onto the NPU as one more DPU layer; the
/// blob's output is the [1, N] logits instead of the trunk tail).
pub fn compile_model_opt(
    bytes: &[u8],
    npu_head: bool,
) -> Result<(CompiledModel, Vec<u8>), CompileError> {
    let ir = crate::onnx::parse_onnx_model(bytes).map_err(|e| CompileError(format!("{e}")))?;
    let model = lower_opt(&ir, npu_head)?;
    let blob = emit_blob(&model);
    Ok((model, blob))
}

/// The golden reproduction helper used by the tests: the lowered conv's
/// invariant/variant under the golden blob's own CMX placement and
/// dataflow ids must be byte-identical to the golden blob's conv task
/// pair — the full-stack ONNX -> DPU-register reproduction.
pub fn golden_placement_task_pair(model: &CompiledModel) -> (Vec<u8>, Vec<u8>) {
    let plan = crate::workload_dpu_gen::DpuCmxPlan::golden();
    let task = DpuTaskCfg {
        inv_idx: 1, // the conv is invariant[1] (the eltwise is [0])
        workload_id: 1,
        // the golden's variant list uses the 224-B stride (chained via
        // next_sram_job, no per-work-item alignment constraint).
        own_variant_addr: plan.variant_addr + 224,
        wait_mask_lo: 0x4,
        post_mask_lo: 0x10,
        deprecated_pad: 0x401,
        next_variant_addr: None,
        invariant_location: 0,
        wt_swizzle_key: 0,
        is_last_variant: false,
    };
    let spec = &model.convs[0].spec;
    // The golden conv's single workload covers the whole output.
    let tile = &spec.tiles()[0];
    let inv = crate::workload_dpu_gen::gen_conv_invariant(spec, &plan, &task, tile);
    let var = crate::workload_dpu_gen::gen_conv_variant(spec, &plan, &task, tile);
    let inv_bytes =
        unsafe { std::slice::from_raw_parts(&inv as *const _ as *const u8, 352) }.to_vec();
    let var_bytes =
        unsafe { std::slice::from_raw_parts(&var as *const _ as *const u8, 224) }.to_vec();
    (inv_bytes, var_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::ir::Tensor;
    use crate::onnx::ir::TensorData;

    const GOLDEN_CONV: &[u8] = include_bytes!("testdata/golden_conv.onnx");
    const SINGLE_CONV: &[u8] = include_bytes!("testdata/single_conv.onnx");
    const COMPILE_GATE: &[u8] = include_bytes!("testdata/compile_gate.onnx");
    /// The 3-conv chain fixture (see scripts/gen-onnx-fixtures.py).
    const CONV_CHAIN: &[u8] = include_bytes!("testdata/conv_chain.onnx");
    /// The chain+Relu fixture: the same 3-conv chain with a Relu on the
    /// middle conv (Conv_1) — the PPE post-op composes with chaining.
    const CONV_CHAIN_RELU: &[u8] = include_bytes!("testdata/conv_chain_relu.onnx");
    /// MNIST-12 conv1 + its Relu, real trained weights (the same
    /// extraction as mnist_conv1_16x16.onnx plus the Relu node).
    const MNIST_CONV1_RELU: &[u8] = include_bytes!("testdata/mnist_conv1_relu_16x16.onnx");
    const CONV_RELU_POOL: &[u8] = include_bytes!("testdata/conv_relu_pool.onnx");
    const CONV_RELU_POOL_CONV: &[u8] = include_bytes!("testdata/conv_relu_pool_conv.onnx");
    const MNIST_CONV1_RELU_POOL: &[u8] =
        include_bytes!("testdata/mnist_conv1_relu_pool_16x16.onnx");
    /// THE MNIST CONV TRUNK PREFIX (stage11-poolconv): conv1 -> Relu ->
    /// pool1 -> conv2 -> Relu, real trained weights, 16x16 crop (see
    /// scripts/extract-conv-trunk.py).
    const MNIST_CONV_TRUNK: &[u8] = include_bytes!("testdata/mnist_conv_trunk_16x16.onnx");
    /// THE FULL MNIST CONV TRUNK (stage11-poolconv stretch): the trunk
    /// prefix + pool2 (3x3 s3) — conv1 -> relu -> pool1 -> conv2 -> relu
    /// -> pool2, five ops, real weights.
    const MNIST_CONV_TRUNK_FULL: &[u8] =
        include_bytes!("testdata/mnist_conv_trunk_full_16x16.onnx");
    /// THE FULL-SIZE (28x28) MNIST fixtures (stage11-tiling): the same
    /// extractions UNCROPPED — the models agent's 16x16 crops existed
    /// only for the (now-dissolved) single-workload 16x16 tile cap.
    const MNIST_CONV1_RELU_28: &[u8] = include_bytes!("testdata/mnist_conv1_relu_28x28.onnx");
    const MNIST_CONV_TRUNK_FULL_28: &[u8] =
        include_bytes!("testdata/mnist_conv_trunk_full_28x28.onnx");
    /// THE FULL MNIST MODEL (stage11-head): the complete trunk + the
    /// Reshape -> MatMul -> Add classifier head, real trained weights
    /// (see scripts/extract-mnist-full.py).
    const MNIST_FULL_28: &[u8] = include_bytes!("testdata/mnist_full_28x28.onnx");
    /// The golden blob's DPU task sections (the same fixtures
    /// workload_dpu/workload_dpu_gen pin against).
    const GOLDEN_INV: &[u8; 704] = include_bytes!("../dpu_golden_invariant.bin");
    const GOLDEN_VAR: &[u8; 448] = include_bytes!("../dpu_golden_variant.bin");

    fn lower_bytes(bytes: &[u8]) -> Result<CompiledModel, CompileError> {
        lower(&crate::onnx::parse_onnx_model(bytes).unwrap())
    }

    fn lower_npu(bytes: &[u8]) -> Result<CompiledModel, CompileError> {
        lower_opt(&crate::onnx::parse_onnx_model(bytes).unwrap(), true)
    }

    // THE full-stack reproduction: golden_conv.onnx -> IR -> spec -> the
    // golden placement's invariant/variant == the golden blob's conv
    // task pair, byte-exact.
    #[test]
    fn golden_conv_reproduces_golden_task_pair() {
        let model = lower_bytes(GOLDEN_CONV).unwrap();
        let compiled = &model.convs[0];
        assert_eq!(compiled.spec.c_in, 4);
        assert_eq!(compiled.spec.c_out, 4);
        assert_eq!((compiled.spec.in_h, compiled.spec.in_w), (2, 2));
        assert!(compiled.bias.is_empty());
        let (inv, var) = golden_placement_task_pair(&model);
        assert_eq!(inv.as_slice(), &GOLDEN_INV[352..704], "conv invariant");
        assert_eq!(var.as_slice(), &GOLDEN_VAR[224..448], "conv variant");
    }

    // The emitted blob's DPU sections are identical to the codegen
    // agent's own emitter for the same spec (weights live in the
    // constant section, not the task descriptors — so ONNX-sourced and
    // generator-default weights must give the same invariant/variant).
    #[test]
    fn golden_conv_blob_matches_gen_emitter() {
        let model = lower_bytes(GOLDEN_CONV).unwrap();
        let compiled = &model.convs[0];
        let blob = emit_blob(&model);
        let gen_blob = crate::workload_dpu_gen::build_dpu_blob_gen(
            &compiled.spec,
            &DpuGenConfig {
                input_name: "input",
                output_name: "output",
            },
        );
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        let gen_elf = crate::elf::ElfFile::parse(&gen_blob).unwrap();
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data,
            gen_elf.find("task.dpu.invariant.0.0").unwrap().data
        );
        assert_eq!(
            elf.find("task.dpu.variant.0.0").unwrap().data,
            gen_elf.find("task.dpu.variant.0.0").unwrap().data
        );
        assert_eq!(
            elf.find("task.dma.0.0").unwrap().data,
            gen_elf.find("task.dma.0.0").unwrap().data
        );
        // The constant section carries the ONNX weights (NOT the
        // generator's pseudorandom ones): differs from the gen blob.
        assert_ne!(
            elf.find("buffer.Constant.0.constant").unwrap().data,
            gen_elf.find("buffer.Constant.0.constant").unwrap().data
        );
        // ... and the golden's own weights byte-exactly (the weights.rs
        // gate, now through the full pipeline): KG table at +0x100,
        // swizzled data at +0x200 of the golden constant layout.
        let c = elf.find("buffer.Constant.0.constant").unwrap();
        let pad_bytes = compiled.spec.act_region_bytes() - compiled.spec.act_bytes();
        let kg_data_off = align_up(pad_bytes, 64);
        let kg_table_off = align_up(kg_data_off + compiled.weight_table.swizzled_data.len(), 64);
        let golden_const = crate::workload_dpu::build_constant_data();
        assert_eq!(
            &c.data[kg_data_off..kg_data_off + 512],
            &golden_const[0x200..0x400]
        );
        assert_eq!(
            &c.data[kg_table_off..kg_table_off + 256],
            &golden_const[0x100..0x200]
        );
    }

    // The gate model: 16->32ch, 2x2, stride 2, no pad, [1,16,12,12] f16,
    // bias present. Lowers, emits, carries the bias in KG word 3, and
    // the output-gather stride follows align16(32)*2 = 64 B lines.
    #[test]
    fn compile_gate_model() {
        let model = lower_bytes(COMPILE_GATE).unwrap();
        let compiled = &model.convs[0];
        let s = &compiled.spec;
        assert_eq!((s.c_in, s.c_out), (16, 32));
        assert_eq!((s.kernel_h, s.kernel_w), (2, 2));
        assert_eq!((s.stride_y, s.stride_x), (2, 2));
        assert_eq!(
            (s.pad_top, s.pad_bottom, s.pad_left, s.pad_right),
            (0, 0, 0, 0)
        );
        assert_eq!((s.in_h, s.in_w), (12, 12));
        assert_eq!((s.out_h(), s.out_w()), (6, 6));
        assert_eq!(model.input_dims, [1, 16, 12, 12]);
        assert_eq!(model.output_dims, [1, 32, 6, 6]);
        assert_eq!(compiled.bias.len(), 32);
        // KG table: 32 entries (C_out=32, already 16-aligned), each with
        // the bias word = the model's f32 bias.
        let t = &compiled.weight_table;
        assert_eq!(t.kg_table.len(), 32 * 16);
        for k in 0..32usize {
            let w = f32::from_le_bytes(t.kg_table[16 * k + 12..16 * k + 16].try_into().unwrap());
            assert_eq!(w, compiled.bias[k], "KG[{k}] bias");
            let off = u32::from_le_bytes(t.kg_table[16 * k..16 * k + 4].try_into().unwrap());
            assert_eq!(off, 0x240 + (t.kg_slot_bytes * k) as u32, "KG[{k}] offset");
        }
        // KG slots: 16*2*2 f16 = 128 B, 32-B aligned already.
        assert_eq!(t.kg_slot_bytes, 128);

        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert_eq!(elf.find("task.dpu.invariant.0.0").unwrap().data.len(), 352);
        assert_eq!(elf.find("task.dpu.variant.0.0").unwrap().data.len(), 224);
        // The single-conv blob's barrier graph degenerates cleanly from
        // the chain topology (4 barriers, well-formed).
        assert!(barrier_graph_well_formed(&elf, 1));
        // e0 gathers 64 B (32 f16) per output position at 64-B stride
        // (DmaDescriptor40xx: stride_src_1 at byte 104).
        let e01 = elf.find("task.dma.0.1").unwrap();
        let stride = u32::from_le_bytes(e01.data[104..108].try_into().unwrap());
        assert_eq!(stride, 64);
        // The input tensor metadata: NCHW dims, packed strides.
        let netdesc = elf.find("meta.NetworkMetadata").unwrap();
        assert!(netdesc.data.windows(5).any(|w| w == b"input"));
        // The reference runs and is deterministic.
        let input: Vec<u16> = (0..s.in_h * s.in_w * s.c_in)
            .map(|k| {
                crate::workload_dpu::f32_to_f16_bits_generic_pub(
                    ((k as i32 * 7 + 3) % 9) as f32 - 4.0,
                )
            })
            .collect();
        let out = model.chain_reference(&input);
        assert_eq!(out.len(), 6 * 6 * 32);
        let again = model.chain_reference(&input);
        assert_eq!(out, again);
        // Spot-check one output by hand: out(0,0,o) sums the 2x2 window
        // at input (0..2, 0..2) over 16 channels + bias[o].
        let f16 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
        for o in [0usize, 17, 31] {
            let mut acc = 0.0f32;
            for ky in 0..2usize {
                for kx in 0..2usize {
                    for i in 0..16usize {
                        acc += model.convs[0].weight_f32(o, i, ky, kx)
                            * f16(input[(ky * 12 + kx) * 16 + i]);
                    }
                }
            }
            assert_eq!(
                f16(out[o]),
                f16(crate::workload_dpu::f32_to_f16_bits_generic_pub(
                    acc + compiled.bias[o]
                )),
                "out(0,0,{o})"
            );
        }
    }

    // THE chain fixture: 16->32 (3x3, s1, p1, bias) -> 32->16 (1x1,
    // bias) -> 16->8 (2x2, s2, bias), [1,16,12,12] f16 in, [1,8,6,6]
    // out. Shape inference flows through the chain; every conv carries
    // bias; the blob's topology is the N=3 chain (3 invariants/variants,
    // 6 barriers, 11 DDR DMAs, one DPU work item with chained
    // variants).
    #[test]
    fn conv_chain_model() {
        let model = lower_bytes(CONV_CHAIN).unwrap();
        assert_eq!(model.convs.len(), 3);
        let specs = model.specs();
        // conv0: 16->32, 3x3, s1, p1, 12x12 -> 12x12.
        let s0 = &specs[0];
        assert_eq!((s0.c_in, s0.c_out), (16, 32));
        assert_eq!((s0.kernel_h, s0.kernel_w), (3, 3));
        assert_eq!((s0.stride_y, s0.stride_x), (1, 1));
        assert_eq!(
            (s0.pad_top, s0.pad_left, s0.pad_bottom, s0.pad_right),
            (1, 1, 1, 1)
        );
        assert_eq!((s0.in_h, s0.in_w), (12, 12));
        assert_eq!((s0.out_h(), s0.out_w()), (12, 12));
        // conv1: 32->16, 1x1, 12x12 -> 12x12 (input dims = conv0 out).
        let s1 = &specs[1];
        assert_eq!((s1.c_in, s1.c_out), (32, 16));
        assert_eq!((s1.kernel_h, s1.kernel_w), (1, 1));
        assert_eq!((s1.in_h, s1.in_w), (12, 12));
        // conv2: 16->8, 2x2, s2, 12x12 -> 6x6.
        let s2 = &specs[2];
        assert_eq!((s2.c_in, s2.c_out), (16, 8));
        assert_eq!((s2.stride_y, s2.stride_x), (2, 2));
        assert_eq!((s2.in_h, s2.in_w), (12, 12));
        assert_eq!((s2.out_h(), s2.out_w()), (6, 6));
        assert_eq!(model.input_dims, [1, 16, 12, 12]);
        assert_eq!(model.output_dims, [1, 8, 6, 6]);
        // Bias on every conv.
        assert_eq!(model.convs[0].bias.len(), 32);
        assert_eq!(model.convs[1].bias.len(), 16);
        assert_eq!(model.convs[2].bias.len(), 8);

        // The chained reference: each conv's f16 output feeds the next.
        let input: Vec<u16> = (0..12 * 12 * 16)
            .map(|k| {
                crate::workload_dpu::f32_to_f16_bits_generic_pub(
                    ((k as i32 * 11 + 5) % 9) as f32 - 4.0,
                )
            })
            .collect();
        let out = model.chain_reference(&input);
        assert_eq!(out.len(), 6 * 6 * 8);
        // The chain equals folding the per-conv references.
        let folded = model.convs[2]
            .conv_reference(&model.convs[1].conv_reference(&model.convs[0].conv_reference(&input)));
        assert_eq!(out, folded);

        // Blob topology: N=3 sections and barrier table.
        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert_eq!(
            elf.find("task.dpu.invariant.0.0").unwrap().data.len(),
            3 * 352
        );
        assert_eq!(
            // variants at 64-B-aligned slots: slot_off(2) = 448, + 224.
            elf.find("task.dpu.variant.0.0").unwrap().data.len(),
            448 + 224
        );
        assert_eq!(elf.find("task.dma.0.0").unwrap().data.len(), 11 * 224);
        assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 1 * 224);
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            6 * 24
        );
        // 2 bootstrap DMA work items + one DPU work item PER LAYER.
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 5 * 64);
        assert_eq!(elf.find("program.bootstrap").unwrap().data.len(), 6 * 4);

        // The barrier graph is well-formed (see the helper below).
        assert!(barrier_graph_well_formed(&elf, 3));

        // The CMX plan: per-conv regions non-overlapping; conv1/conv2
        // activations ARE the previous ODU outputs (no separate region).
        let kg_sizes: Vec<usize> = model
            .convs
            .iter()
            .map(|c| c.weight_table.kg_table.len() / 16 * c.weight_table.kg_slot_bytes)
            .collect();
        let (plans, end) = crate::workload_dpu_gen::DpuCmxPlan::for_chain(&specs, &kg_sizes, 3, 3);
        assert!(end <= CMX_BUDGET);
        assert_eq!(plans[1].act_addr, plans[0].odu_out_addr);
        assert_eq!(plans[2].act_addr, plans[1].odu_out_addr);
        let mut regions: Vec<(u64, u64)> = Vec::new();
        regions.push((
            plans[0].act_addr,
            plans[0].act_addr + plans[0].act_region_bytes as u64,
        ));
        for (p, s) in plans.iter().zip(&specs) {
            regions.push((p.odu_out_addr, p.odu_out_addr + s.odu_region_bytes() as u64));
            regions.push((
                p.kg_table_addr,
                p.kg_table_addr + (s.kg_count() * 16) as u64,
            ));
        }
        for (j, p) in plans.iter().enumerate() {
            let kg_end = p.wt_base + 0x240 + align_up(kg_sizes[j], 64) as u64;
            // The KG data region (at wt_base+0x240) is what must not
            // overlap the OTHER regions.
            regions.push((p.wt_base + 0x240, kg_end));
        }
        regions.sort();
        for w in regions.windows(2) {
            assert!(
                w[0].1 <= w[1].0,
                "CMX regions overlap: {w:?} (all: {regions:?})"
            );
        }
    }

    // THE chain+relu fixture: the same 3-conv chain with the middle
    // conv's Relu folded — the post-op composes with chaining (the
    // relu'd ODU output is conv2's CMX-resident activation). The blob
    // topology is IDENTICAL to conv_chain.onnx except the middle
    // invariant's two PPE bytes (the post-op lives on the invariant, not
    // the variant — the barrier plan, DMA set and variants are
    // unchanged).
    #[test]
    fn conv_chain_relu_model() {
        let model = lower_bytes(CONV_CHAIN_RELU).unwrap();
        assert_eq!(model.convs.len(), 3);
        assert_eq!(
            model.convs[1].spec.post_op,
            crate::workload_dpu_gen::DpuPostOp::Relu
        );
        assert_eq!(model.input_dims, [1, 16, 12, 12]);
        assert_eq!(model.output_dims, [1, 8, 6, 6]);
        // The reference clamps the middle conv's output: compare against
        // the UNrelu'd chain fixture with a hand-applied middle relu.
        let plain = lower_bytes(CONV_CHAIN).unwrap();
        let input: Vec<u16> = (0..12 * 12 * 16)
            .map(|k| {
                crate::workload_dpu::f32_to_f16_bits_generic_pub(
                    ((k as i32 * 11 + 5) % 9) as f32 - 4.0,
                )
            })
            .collect();
        let relu_out = model.chain_reference(&input);
        let mid = plain.convs[0].conv_reference(&input);
        let mut m1 = plain.convs[1].conv_reference(&mid);
        for h in m1.iter_mut() {
            if crate::workload_dpu::f16_bits_to_f32_pub(*h) < 0.0 {
                *h = 0;
            }
        }
        let hand = plain.convs[2].conv_reference(&m1);
        assert_eq!(relu_out, hand);
        // The clamp actually fires on this input (the middle pre-activation
        // has negative values — the fixtures differ).
        let plain_out = plain.chain_reference(&input);
        assert_ne!(relu_out, plain_out);

        // Blob topology: same section sizes as the plain chain; the ONLY
        // byte difference is inside the middle invariant's PPE words.
        let blob_r = emit_blob(&model);
        let blob_p = emit_blob(&plain);
        assert_eq!(blob_r.len(), blob_p.len());
        let elf_r = crate::elf::ElfFile::parse(&blob_r).unwrap();
        let elf_p = crate::elf::ElfFile::parse(&blob_p).unwrap();
        let inv_r = elf_r.find("task.dpu.invariant.0.0").unwrap();
        let inv_p = elf_p.find("task.dpu.invariant.0.0").unwrap();
        assert_eq!(inv_r.data.len(), inv_p.data.len());
        let diffs: Vec<usize> = (0..inv_r.data.len())
            .filter(|&k| inv_r.data[k] != inv_p.data[k])
            .collect();
        // Middle invariant at byte offset 352; ppe_fp_prelu byte 3 and
        // ppe_fp_cfg byte 0 within it (the LRELU delta).
        assert_eq!(
            diffs,
            vec![352 + 183, 352 + 184],
            "unexpected chain+relu blob delta: {diffs:?}"
        );
        assert!(barrier_graph_well_formed(&elf_r, 3));
    }

    // THE milestone fixture: MNIST-12 conv1 + Relu with REAL trained
    // weights — compiles, carries the post-op, and the Relu'd reference
    // differs from the unrelu'd one on this input (the clamp fires on
    // real pre-activations).
    #[test]
    fn mnist_conv1_relu_model() {
        let model = lower_bytes(MNIST_CONV1_RELU).unwrap();
        let c = &model.convs[0];
        assert_eq!((c.spec.c_in, c.spec.c_out), (4, 8));
        assert_eq!((c.spec.kernel_h, c.spec.kernel_w), (5, 5));
        assert_eq!(c.spec.post_op, crate::workload_dpu_gen::DpuPostOp::Relu);
        assert_eq!(c.bias.len(), 8);
        assert_eq!(model.input_dims, [1, 4, 16, 16]);
        assert_eq!(model.output_dims, [1, 8, 16, 16]);
        // Real weights: channel 0 nonzero, the zero-padded channels 1..3
        // exactly zero (the same pins as the unrelu'd fixture).
        for o in 0..8usize {
            assert_ne!(c.weight_f32(o, 0, 0, 0), 0.0, "out ch {o}");
            assert_eq!(c.weight_f32(o, 1, 0, 0), 0.0);
            assert_eq!(c.weight_f32(o, 2, 0, 0), 0.0);
            assert_eq!(c.weight_f32(o, 3, 0, 0), 0.0);
        }
        // Reference semantics: with all-zero input the output is
        // max(0, bias[o]) per channel — the real MNIST conv1 bias has
        // negative entries, so the Relu must zero them.
        let zero_input = vec![0u16; 16 * 16 * 4];
        let out = model.chain_reference(&zero_input);
        for o in 0..8usize {
            let expected = if c.bias[o] < 0.0 { 0.0 } else { c.bias[o] };
            assert_eq!(
                out[o],
                crate::workload_dpu::f32_to_f16_bits_generic_pub(expected),
                "out(0,0,{o})"
            );
        }
        assert!(
            c.bias.iter().any(|&b| b < 0.0),
            "the real bias must carry negatives for this pin to mean anything"
        );
    }

    // THE STAGE11-MAXPOOL MILESTONE FIXTURE: MNIST-12 conv1 + Relu +
    // pool1 with REAL trained weights (Parameter5 + Plus30 bias + ReLU32
    // + Pooling66, extracted by scripts/extract-conv.py --relu
    // --maxpool 2 2 2 2 --pad-out-channels 16; C_in zero-padded 1->4,
    // C_out zero-padded 8->16 for the pool's z-line chaining contract).
    #[test]
    fn mnist_conv1_relu_pool_model() {
        let model = lower_bytes(MNIST_CONV1_RELU_POOL).unwrap();
        let c = &model.convs[0];
        assert_eq!((c.spec.c_in, c.spec.c_out), (4, 16));
        assert_eq!(c.spec.post_op, crate::workload_dpu_gen::DpuPostOp::Relu);
        let pool = c.pool.as_ref().expect("the trailing MaxPool");
        assert_eq!((pool.kernel_h, pool.kernel_w), (2, 2));
        assert_eq!((pool.stride_y, pool.stride_x), (2, 2));
        assert_eq!((pool.in_h, pool.in_w), (16, 16));
        assert_eq!((pool.c_in, pool.c_out), (16, 16));
        assert_eq!(model.input_dims, [1, 4, 16, 16]);
        assert_eq!(model.output_dims, [1, 16, 8, 8]);
        // Real weights: out channels 0..7 nonzero (the real conv1),
        // 8..15 exactly zero (the pad), in channel 0 nonzero / 1..3 zero.
        for o in 0..16usize {
            let v = c.weight_f32(o, 0, 0, 0);
            if o < 8 {
                assert_ne!(v, 0.0, "out ch {o}");
            } else {
                assert_eq!(v, 0.0, "padded out ch {o}");
            }
            assert_eq!(c.weight_f32(o, 1, 0, 0), 0.0, "padded in ch");
        }
        // The reference composes conv + bias + relu + max-pool: with
        // all-zero input the pooled output = max over each 2x2 window of
        // max(0, bias[o]) = max(0, bias[o]) — and the padded channels
        // 8..15 must pool to exactly zero (their bias is zero).
        let zero_input = vec![0u16; 16 * 16 * 4];
        let out = model.chain_reference(&zero_input);
        assert_eq!(out.len(), 8 * 8 * 16);
        for oy in 0..8 {
            for ox in 0..8 {
                for o in 0..16usize {
                    let expected = if o < 8 && c.bias[o] > 0.0 {
                        c.bias[o]
                    } else {
                        0.0
                    };
                    assert_eq!(
                        out[(oy * 8 + ox) * 16 + o],
                        crate::workload_dpu::f32_to_f16_bits_generic_pub(expected),
                        "out({oy},{ox},{o})"
                    );
                }
            }
        }
    }

    // THE MNIST CONV TRUNK PREFIX (stage11-poolconv): conv1 -> Relu ->
    // pool1 -> conv2 -> Relu with real trained weights — the deepest
    // real-model prefix yet, four ops deep, and the first with a Conv
    // consuming a MaxPool's ODU output (the resolved 2026-11-28
    // blocker). Hardware gate: 'compile --exec' 1024/1024 bit-exact.
    #[test]
    fn mnist_conv_trunk_model() {
        let model = lower_bytes(MNIST_CONV_TRUNK).unwrap();
        assert_eq!(model.convs.len(), 2);
        let c1 = &model.convs[0];
        // conv1: 1->8 real, zero-padded 4->16 (real-models.md §5).
        assert_eq!((c1.spec.c_in, c1.spec.c_out), (4, 16));
        assert_eq!((c1.spec.kernel_h, c1.spec.kernel_w), (5, 5));
        assert_eq!(c1.spec.post_op, crate::workload_dpu_gen::DpuPostOp::Relu);
        let pool1 = c1.pool.as_ref().expect("pool1");
        assert_eq!((pool1.kernel_h, pool1.kernel_w), (2, 2));
        assert_eq!((pool1.stride_y, pool1.stride_x), (2, 2));
        assert_eq!((pool1.in_h, pool1.in_w), (16, 16));
        assert_eq!((pool1.c_in, pool1.c_out), (16, 16));
        let c2 = &model.convs[1];
        // conv2: 8->16 real, input zero-padded to the pooled 16 z-lines.
        assert_eq!((c2.spec.c_in, c2.spec.c_out), (16, 16));
        assert_eq!((c2.spec.kernel_h, c2.spec.kernel_w), (5, 5));
        assert_eq!((c2.spec.in_h, c2.spec.in_w), (8, 8));
        assert_eq!(c2.spec.post_op, crate::workload_dpu_gen::DpuPostOp::Relu);
        assert_eq!(model.input_dims, [1, 4, 16, 16]);
        assert_eq!(model.output_dims, [1, 16, 8, 8]);
        // The layer list: [conv1, pool1, conv2] — the pool mid-chain.
        assert_eq!(model.specs().len(), 3);
        assert_eq!(
            model.specs()[1].task,
            crate::workload_dpu_gen::DpuTaskType::MaxPool
        );
        // Real weights survive: conv2's padded input channels 8..15 are
        // exactly zero, 0..7 nonzero.
        for i in 0..16usize {
            let v = c2.weight_f32(0, i, 0, 0);
            if i < 8 {
                assert_ne!(v, 0.0, "conv2 in ch {i}");
            } else {
                assert_eq!(v, 0.0, "conv2 padded in ch {i}");
            }
        }
        // The reference composes all four ops; with all-zero input the
        // relu'd conv1 output is max(0, bias) per channel, pooled
        // verbatim, and conv2 of a constant input is bias + (sum of the
        // channel's weights) * const.
        let zero = vec![0u16; 16 * 16 * 4];
        let out = model.chain_reference(&zero);
        assert_eq!(out.len(), 8 * 8 * 16);
        let to_f32 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
        for oy in 0..8 {
            for ox in 0..8 {
                for o in 0..16usize {
                    // conv1 of zeros is bias (f32) -> Relu -> the single
                    // f16 conversion per INPUT channel; the pool copies
                    // those bits verbatim (a constant map).
                    let pooled_i = |i: usize| {
                        to_f32(crate::workload_dpu::f32_to_f16_bits_generic_pub(
                            c1.bias[i].max(0.0),
                        ))
                    };
                    let mut acc = c2.bias[o];
                    for ky in 0..5usize {
                        for kx in 0..5usize {
                            // Only the in-bounds taps see the pooled
                            // constant; the IDU's zero pads contribute
                            // nothing.
                            let iy = oy as isize + ky as isize - 2;
                            let ix = ox as isize + kx as isize - 2;
                            if iy < 0 || ix < 0 || iy >= 8 || ix >= 8 {
                                continue;
                            }
                            for i in 0..16usize {
                                acc += c2.weight_f32(o, i, ky, kx) * pooled_i(i);
                            }
                        }
                    }
                    // conv2's fused Relu + the single f16 conversion.
                    let activated = if acc < 0.0 { 0.0 } else { acc };
                    assert_eq!(
                        out[(oy * 8 + ox) * 16 + o],
                        crate::workload_dpu::f32_to_f16_bits_generic_pub(activated),
                        "out({oy},{ox},{o})"
                    );
                }
            }
        }
        // Barrier graph well-formed through the mid-chain pool.
        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert!(
            barrier_graph_well_formed(&elf, model.specs().len()),
            "barrier graph"
        );
    }

    // THE FULL MNIST CONV TRUNK (stage11-poolconv stretch): the trunk
    // prefix + pool2 — conv1 -> relu -> pool1 -> conv2 -> relu -> pool2
    // (3x3 s3, Pooling160), five ops with real trained weights.
    // Hardware gate: 'compile --exec' 64/64 bit-exact ([1,16,2,2]).
    #[test]
    fn mnist_conv_trunk_full_model() {
        let model = lower_bytes(MNIST_CONV_TRUNK_FULL).unwrap();
        assert_eq!(model.convs.len(), 2);
        let pool2 = model.convs[1]
            .pool
            .as_ref()
            .expect("pool2 follows conv2's Relu");
        assert_eq!((pool2.kernel_h, pool2.kernel_w), (3, 3));
        assert_eq!((pool2.stride_y, pool2.stride_x), (3, 3));
        assert_eq!((pool2.in_h, pool2.in_w), (8, 8));
        assert_eq!((pool2.c_in, pool2.c_out), (16, 16));
        assert_eq!(model.output_dims, [1, 16, 2, 2]);
        // The layer list: [conv1, pool1, conv2, pool2].
        assert_eq!(model.specs().len(), 4);
        assert_eq!(
            model.specs()[3].task,
            crate::workload_dpu_gen::DpuTaskType::MaxPool
        );
        // Zero-input reference: pool2 of the constant relu'd-bias map is
        // that constant (max over equal values), so the full trunk of a
        // zero input equals the trunk prefix's value at every position.
        let zero = vec![0u16; 16 * 16 * 4];
        let out = model.chain_reference(&zero);
        let prefix = {
            let m = lower_bytes(MNIST_CONV_TRUNK).unwrap();
            m.chain_reference(&zero)
        };
        for oy in 0..2 {
            for ox in 0..2 {
                for ch in 0..16usize {
                    assert_eq!(
                        out[(oy * 2 + ox) * 16 + ch],
                        prefix[(oy * 2 + ox) * 16 + ch],
                        "out({oy},{ox},{ch})"
                    );
                }
            }
        }
        // Barrier graph well-formed through both pools.
        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert!(
            barrier_graph_well_formed(&elf, model.specs().len()),
            "barrier graph"
        );
    }

    // THE FULL-SIZE MNIST GATES (stage11-tiling): conv1 + Relu at the
    // model's REAL 28x28 input (6272 outputs), and the COMPLETE trunk
    // at 28x28 (256 outputs after pool2) — both single-workload layers
    // (the real compiler's own emission at this size), both
    // hardware-verified bit-exact by `compile --exec`.
    #[test]
    fn mnist_conv1_relu_28x28_model() {
        let model = lower_bytes(MNIST_CONV1_RELU_28).unwrap();
        let c = &model.convs[0];
        assert_eq!((c.spec.in_h, c.spec.in_w), (28, 28));
        assert_eq!((c.spec.out_h(), c.spec.out_w()), (28, 28));
        // 28 <= the per-workload extent: ONE workload, no slabs.
        assert_eq!(c.spec.tiles().len(), 1);
        assert_eq!(model.output_dims, [1, 8, 28, 28]);
        assert_eq!(
            model.convs[0]
                .conv_reference(&vec![0u16; 28 * 28 * 4])
                .len(),
            28 * 28 * 8
        );
        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert!(barrier_graph_well_formed(&elf, model.specs().len()));
    }

    #[test]
    fn mnist_conv_trunk_full_28x28_model() {
        let model = lower_bytes(MNIST_CONV_TRUNK_FULL_28).unwrap();
        assert_eq!(model.convs.len(), 2);
        // conv1 28x28 in/out; pool1 -> 14x14; conv2 14x14 in/out; pool2
        // (3x3 s3) -> 4x4. The model's real geometry.
        assert_eq!(model.convs[0].spec.in_h, 28);
        assert_eq!(model.convs[0].spec.out_h(), 28);
        let pool1 = model.convs[0].pool.as_ref().unwrap();
        assert_eq!(pool1.out_h(), 14);
        assert_eq!(model.convs[1].spec.in_h, 14);
        assert_eq!(model.convs[1].spec.out_h(), 14);
        let pool2 = model.convs[1].pool.as_ref().unwrap();
        assert_eq!(pool2.out_h(), 4);
        assert_eq!(model.output_dims, [1, 16, 4, 4]);
        // Every layer fits the extent: no slabs anywhere.
        assert!(model.specs().iter().all(|s| s.tiles().len() == 1));
        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert!(barrier_graph_well_formed(&elf, model.specs().len()));
        // 2 DMA + 4 layer work items (conv1, pool1, conv2, pool2).
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 6 * 64);
    }

    // A TALL model slabs: a 1x1 conv on [1,16,600,16] emits 2 chained
    // slab variants in ONE DPU work item, with the managed barrier
    // counts carrying the slab counts on both sides.
    #[test]
    fn tall_conv_slabs_and_barriers() {
        let mut m = fixture_model();
        m.convs[0].kernel = [1, 1];
        m.convs[0].in_channels = 16;
        m.convs[0].out_channels = 16;
        m.inputs[0].dims = vec![1, 16, 600, 4];
        m.outputs[0].dims = vec![1, 16, 600, 4];
        for t in m.tensors.iter_mut() {
            if t.name == m.convs[0].weights {
                t.dims = vec![16, 16, 1, 1];
                t.data = TensorData::F16(vec![0u16; 16 * 16]);
            }
        }
        let model = lower(&m).unwrap();
        let tiles = model.convs[0].spec.tiles();
        assert_eq!(tiles.len(), 2, "600 rows -> 2 slabs");
        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        // ONE DPU work item (the slabs chain inside it) + 2 DMA items.
        assert_eq!(elf.find("program.workItem").unwrap().data.len(), 3 * 64);
        // Two variants in the section (slots 0 and 1).
        let var = elf.find("task.dpu.variant.0.0").unwrap();
        assert_eq!(var.data.len(), 256 + 224, "two 64-B-aligned slots");
        // Two invariants.
        let inv = elf.find("task.dpu.invariant.0.0").unwrap();
        assert_eq!(inv.data.len(), 2 * 352);
        // The barrier graph: b1 consumed by BOTH slabs, b2 (conv done)
        // produced by both, consumed by the result DMA.
        assert!(barrier_graph_well_formed(&elf, model.specs().len()));
        let mb = elf.find("program.managedBarrier").unwrap();
        let rd = |k: usize, o: usize| {
            u16::from_le_bytes(mb.data[k * 24 + o..k * 24 + o + 2].try_into().unwrap())
        };
        assert_eq!(
            rd(1, 4),
            4,
            "b1 producers (input + pad + KG data + KG table)"
        );
        assert_eq!(rd(1, 6), 2, "b1 consumers = both slabs");
        assert_eq!(rd(2, 4), 2, "b2 producers = both slabs");
        assert_eq!(rd(2, 6), 1, "b2 consumer = the result DMA");
        // The chain: variant 0 links to variant 1 (next_sram_job_valid).
        let v0 = &var.data[0..224];
        let vc = u32::from_le_bytes(v0[28..32].try_into().unwrap());
        assert_eq!((vc >> 15) & 1, 1, "variant 0 chains");
        let v1 = &var.data[256..256 + 224];
        let vc1 = u32::from_le_bytes(v1[28..32].try_into().unwrap());
        assert_eq!((vc1 >> 15) & 1, 0, "variant 1 terminates");
    }

    // The generic pool gate fixture: Conv -> Relu -> MaxPool 2x2 s2,
    // [1,16,8,8] -> [1,16,4,4].
    #[test]
    fn conv_relu_pool_model() {
        let model = lower_bytes(CONV_RELU_POOL).unwrap();
        let c = &model.convs[0];
        assert!(c.pool.is_some());
        assert_eq!(model.output_dims, [1, 16, 4, 4]);
        // The blob: one DPU work item per layer (conv + pool = 2 DPU
        // work items + 2 bootstrap DMA items).
        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert_eq!(
            elf.find("program.workItem").unwrap().data.len(),
            4 * 64,
            "2 DMA + 2 DPU work items"
        );
        assert_eq!(
            elf.find("program.managedBarrier").unwrap().data.len(),
            5 * 24,
            "b0 tick, b1 inputs, b2 conv, b3 pool, b4 terminal"
        );
        assert!(barrier_graph_well_formed(&elf, 2));
        // The reference composes conv + bias + relu + max-pool; verify it
        // against an independent hand loop: the pooled output at (oy,ox,c)
        // is max over the 2x2 window of the relu'd f16 conv values.
        let f16 = |v: f32| crate::workload_dpu::f32_to_f16_bits_generic_pub(v);
        let to_f32 = crate::workload_dpu::f16_bits_to_f32_pub;
        let input: Vec<u16> = (0..8 * 8 * 16).map(|k| f16((k % 7) as f32 - 3.0)).collect();
        let out = model.chain_reference(&input);
        assert_eq!(out.len(), 4 * 4 * 16);
        let conv = c.conv_reference(&input);
        for oy in 0..4 {
            for ox in 0..4 {
                for ch in 0..16usize {
                    let mut best = f32::MIN;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let v = to_f32(conv[((2 * oy + dy) * 8 + (2 * ox + dx)) * 16 + ch]);
                            best = best.max(v);
                        }
                    }
                    assert_eq!(to_f32(out[(oy * 4 + ox) * 16 + ch]), best);
                }
            }
        }
    }

    // THE POOL->CONV COMPOSITION (the 2026-11-28 blocker, resolved
    // stage11-poolconv): a Conv consuming a MaxPool's ODU output lowers
    // as conv -> pool -> conv (the pool's own NCE task, the consuming
    // conv reading the pooled z-lines), emits a well-formed barrier
    // graph, and the CPU reference composes all four ops.
    #[test]
    fn conv_relu_pool_conv_model() {
        let model = lower_bytes(CONV_RELU_POOL_CONV).unwrap();
        assert_eq!(model.convs.len(), 2);
        let c0 = &model.convs[0];
        assert_eq!((c0.spec.c_in, c0.spec.c_out), (16, 16));
        assert_eq!(c0.spec.post_op, crate::workload_dpu_gen::DpuPostOp::Relu);
        let pool = c0.pool.as_ref().expect("the mid-chain MaxPool");
        assert_eq!((pool.kernel_h, pool.kernel_w), (2, 2));
        assert_eq!((pool.stride_y, pool.stride_x), (2, 2));
        assert_eq!((pool.in_h, pool.in_w), (8, 8));
        let c1 = &model.convs[1];
        assert_eq!((c1.spec.c_in, c1.spec.c_out), (16, 16));
        assert_eq!((c1.spec.kernel_h, c1.spec.kernel_w), (1, 1));
        assert_eq!((c1.spec.in_h, c1.spec.in_w), (4, 4));
        assert!(c1.pool.is_none());
        assert_eq!(model.input_dims, [1, 16, 8, 8]);
        assert_eq!(model.output_dims, [1, 16, 4, 4]);
        // The emitted layer list interleaves the pool: [conv0, pool, conv1].
        assert_eq!(model.specs().len(), 3);
        assert_eq!(
            model.specs()[1].task,
            crate::workload_dpu_gen::DpuTaskType::MaxPool
        );
        // Barrier graph well-formed (the conv_after_pool_rejected pin's
        // positive replacement).
        let blob = emit_blob(&model);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert!(
            barrier_graph_well_formed(&elf, model.specs().len()),
            "barrier graph"
        );
        // The reference: zero input -> relu'd bias -> window max ->
        // conv1(bias) — all integers, exactly representable.
        let zero = vec![0u16; 8 * 8 * 16];
        let out = model.chain_reference(&zero);
        assert_eq!(out.len(), 4 * 4 * 16);
        let to_f32 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
        for oy in 0..4 {
            for ox in 0..4 {
                for ch in 0..16usize {
                    let pooled = |i: usize| (c0.bias[i] + 0.0).max(0.0); // relu'd conv0 of zeros
                    let mut acc = c1.bias[ch];
                    for i in 0..16usize {
                        acc += to_f32(crate::workload_dpu::f32_to_f16_bits_generic_pub(pooled(i)))
                            * c1.weight_f32(ch, i, 0, 0);
                    }
                    assert_eq!(
                        to_f32(out[(oy * 4 + ox) * 16 + ch]),
                        acc,
                        "out({oy},{ox},{ch})"
                    );
                }
            }
        }
    }

    /// Decodes the emitted blob's barrier graph and checks the
    /// well-formedness invariants: every producer/consumer count in the
    /// managedBarrier table matches the number of tasks whose masks
    /// produce/consume that virtual barrier; every consumed barrier is
    /// produced by some task; only the final barrier has zero
    /// consumers; no mask references a barrier outside the table.
    fn barrier_graph_well_formed(elf: &crate::elf::ElfFile, _n_convs: usize) -> bool {
        let mb = elf.find("program.managedBarrier").unwrap();
        let n_barriers = mb.data.len() / 24;
        let d00 = elf.find("task.dma.0.0").unwrap();
        let d01 = elf.find("task.dma.0.1").unwrap();
        let var = elf.find("task.dpu.variant.0.0").unwrap();
        // (prod_mask, cons_mask) per task, from the descriptor barrier
        // words (offset 64) and the variant cbarrier/pbarrier (offsets
        // 24/28 in VpuDPUVariantRegisters — pinned by workload_dpu's
        // field-offset sentinels).
        let mut tasks: Vec<(u64, u64, &str)> = Vec::new();
        for k in 0..d00.data.len() / 224 {
            let b = &d00.data[k * 224..k * 224 + 224];
            tasks.push((
                u64::from_le_bytes(b[64..72].try_into().unwrap()),
                u64::from_le_bytes(b[72..80].try_into().unwrap()),
                "dma00",
            ));
        }
        for k in 0..d01.data.len() / 224 {
            let b = &d01.data[k * 224..k * 224 + 224];
            tasks.push((
                u64::from_le_bytes(b[64..72].try_into().unwrap()),
                u64::from_le_bytes(b[72..80].try_into().unwrap()),
                "dma01",
            ));
        }
        // Variants sit at 64-B-aligned slots (slot_off(v) =
        // align_up(224*v, 64) — see build_dpu_blob_gen_data); a tiled
        // layer contributes one variant PER SLAB, so scan every slot in
        // the section and keep the occupied ones (the layer count no
        // longer equals the variant count).
        let mut v = 0usize;
        while (224 * v + 63) / 64 * 64 + 224 <= var.data.len() {
            let off = (224 * v + 63) / 64 * 64;
            let b = &var.data[off..off + 224];
            if b.iter().any(|x| *x != 0) {
                tasks.push((
                    u64::from_le_bytes(b[48..56].try_into().unwrap()),
                    u64::from_le_bytes(b[32..40].try_into().unwrap()),
                    "variant",
                ));
            }
            v += 1;
        }
        let mut ok = true;
        for b in 0..n_barriers {
            let bit = 1u64 << b;
            let e = &mb.data[b * 24..b * 24 + 24];
            let (prod, cons) = (
                u16::from_le_bytes(e[4..6].try_into().unwrap()),
                u16::from_le_bytes(e[6..8].try_into().unwrap()),
            );
            let real_prod = tasks.iter().filter(|(p, _, _)| p & bit != 0).count();
            let real_cons = tasks.iter().filter(|(_, c, _)| c & bit != 0).count();
            if prod as usize != real_prod {
                eprintln!("barrier {b}: table producers {prod} != mask producers {real_prod}");
                ok = false;
            }
            if cons as usize != real_cons {
                eprintln!("barrier {b}: table consumers {cons} != mask consumers {real_cons}");
                ok = false;
            }
            if real_cons == 0 && b != n_barriers - 1 {
                eprintln!("barrier {b}: dangling (no consumer, not final)");
                ok = false;
            }
            if real_prod == 0 {
                eprintln!("barrier {b}: never produced");
                ok = false;
            }
        }
        // Every mask bit is inside the table.
        for (p, c, t) in &tasks {
            if *p >> n_barriers != 0 || *c >> n_barriers != 0 {
                eprintln!("task {t}: mask references a barrier >= {n_barriers}");
                ok = false;
            }
        }
        ok
    }

    // The fused Relu lowers into the spec's post_op and the reference
    // applies max(0, x) after the bias, before the f16 convert (the PPE
    // FP pipeline order).
    #[test]
    fn post_relu_lowers_and_reference_clamps() {
        let mut m = fixture_model();
        m.convs[0].post_relu = true;
        let c = lower(&m).unwrap();
        assert_eq!(
            c.convs[0].spec.post_op,
            crate::workload_dpu_gen::DpuPostOp::Relu
        );
        // Weights all zero + a NEGATIVE bias: every pre-activation value
        // is negative -> the Relu'd reference is all +0.0 f16 bits.
        m.tensors[0].data = TensorData::F16(vec![0u16; 4 * 4 * 2 * 2]);
        let bias = Tensor {
            name: "b".into(),
            elem: ElemType::F32,
            dims: vec![4],
            data: TensorData::F32(vec![-1.5f32; 4]),
        };
        m.tensors.push(bias);
        m.convs[0].bias = Some("b".into());
        let c = lower(&m).unwrap();
        let input: Vec<u16> = (0..8 * 8 * 4)
            .map(|k| crate::workload_dpu::f32_to_f16_bits_generic_pub(((k % 7) as i32 - 3) as f32))
            .collect();
        let out = c.chain_reference(&input);
        assert!(out.iter().all(|&h| h == 0), "all outputs must be +0.0");
        // Without the Relu the same model produces the negative bias.
        m.convs[0].post_relu = false;
        let c = lower(&m).unwrap();
        let out = c.chain_reference(&input);
        let f16 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
        assert!(out.iter().all(|&h| f16(h) == -1.5), "no relu: bias passes");
    }

    // A folded Relu composes with chaining: the middle conv's relu'd f16
    // output feeds the next conv exactly as the hardware's PPE-activated
    // ODU lines do.
    #[test]
    fn chain_with_relu_composes() {
        let mut m = chain_model_ir();
        m.convs[0].post_relu = true; // 4->16 middle producer
        let c = lower(&m).unwrap();
        assert_eq!(
            c.convs[0].spec.post_op,
            crate::workload_dpu_gen::DpuPostOp::Relu
        );
        assert_eq!(
            c.convs[1].spec.post_op,
            crate::workload_dpu_gen::DpuPostOp::None
        );
        // Hand-fold comparison: relu(conv0 out) then conv1 == chain with
        // the fold (the reference applies it inside conv0's step).
        let plain = chain_model_ir();
        let cplain = lower(&plain).unwrap();
        let input: Vec<u16> = (0..8 * 8 * 4)
            .map(|k| crate::workload_dpu::f32_to_f16_bits_generic_pub(((k % 5) as i32 - 2) as f32))
            .collect();
        let folded = c.chain_reference(&input);
        let mut mid = cplain.convs[0].conv_reference(&input);
        for h in mid.iter_mut() {
            if crate::workload_dpu::f16_bits_to_f32_pub(*h) < 0.0 {
                *h = 0;
            }
        }
        let hand = cplain.convs[1].conv_reference(&mid);
        assert_eq!(folded, hand);
    }

    // Rejection paths — each message must name the constraint.
    #[test]
    fn rejections() {
        // A real fixture: single_conv.onnx is f32 input.
        let e = lower_bytes(SINGLE_CONV).unwrap_err();
        assert!(e.0.contains("f16"), "{e}");
        assert!(e.0.contains("FLOAT16"), "{e}");

        let mut m = fixture_model();
        // f32 output.
        m.outputs[0].elem = ElemType::F32;
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("output"), "{e}");
        m.outputs[0].elem = ElemType::F16;

        // dilation.
        m.convs[0].dilations = [2, 1];
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("dilation"), "{e}");
        m.convs[0].dilations = [1, 1];

        // 4 < C_in < 16: SUPPORTED since the z-group derivation (the
        // channel-expanded dense path) — it must now lower cleanly.
        m.convs[0].in_channels = 8;
        m.inputs[0].dims = vec![1, 8, 8, 8];
        for t in m.tensors.iter_mut() {
            if t.name == m.convs[0].weights {
                t.data = TensorData::F16(vec![0u16; 4 * 8 * 2 * 2]);
            }
        }
        let compiled = lower(&m).expect("C_in = 8 must compile");
        assert_eq!(compiled.convs[0].spec.kg_ic(), 16);
        assert_eq!(compiled.convs[0].spec.kg_stride(), 16 * 2 * 2 * 2);
        m.convs[0].in_channels = 4;
        m.inputs[0].dims = vec![1, 4, 8, 8];
        for t in m.tensors.iter_mut() {
            if t.name == m.convs[0].weights {
                t.data = TensorData::F16(vec![0u16; 4 * 4 * 2 * 2]);
            }
        }

        // C_in > 16 non-multiple-of-16 stays rejected.
        m.convs[0].in_channels = 20;
        m.inputs[0].dims = vec![1, 20, 8, 8];
        for t in m.tensors.iter_mut() {
            if t.name == m.convs[0].weights {
                t.data = TensorData::F16(vec![0u16; 4 * 20 * 2 * 2]);
            }
        }
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("C_in = 20"), "{e}");
        assert!(e.0.contains("multiple of 16"), "{e}");
        m.convs[0].in_channels = 4;
        m.inputs[0].dims = vec![1, 4, 8, 8];
        for t in m.tensors.iter_mut() {
            if t.name == m.convs[0].weights {
                t.data = TensorData::F16(vec![0u16; 4 * 4 * 2 * 2]);
            }
        }

        // output above the old 16x16 envelope is now a SINGLE workload
        // (the real compiler's own emission — its 28x28 single-cluster
        // blob carries one 28x28 workload): 2x2 k, s1 on 20x20 ->
        // 19x19, one tile, accepted.
        m.inputs[0].dims = vec![1, 4, 20, 20];
        m.outputs[0].dims = vec![1, 4, 19, 19];
        let model = lower(&m).unwrap();
        assert_eq!(model.convs[0].spec.tiles().len(), 1);
        m.inputs[0].dims = vec![1, 4, 8, 8];
        m.outputs[0].dims = vec![1, 4, 7, 7];

        // ... but the slab budget is enforced: 1x1 k, s1 on 8200x8 ->
        // 8200 output rows = 17 H-slabs > MAX_TILES_PER_LAYER.
        m.convs[0].kernel = [1, 1];
        m.inputs[0].dims = vec![1, 4, 8200, 8];
        m.outputs[0].dims = vec![1, 4, 8200, 8];
        for t in m.tensors.iter_mut() {
            if t.name == m.convs[0].weights {
                t.data = TensorData::F16(vec![0u16; 4 * 4 * 1 * 1]);
            }
        }
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("workload-split"), "{e}");
        assert!(e.0.contains("slabs"), "{e}");
        m.convs[0].kernel = [2, 2];
        m.inputs[0].dims = vec![1, 4, 8, 8];
        m.outputs[0].dims = vec![1, 4, 7, 7];
        for t in m.tensors.iter_mut() {
            if t.name == m.convs[0].weights {
                t.data = TensorData::F16(vec![0u16; 4 * 4 * 2 * 2]);
            }
        }

        // stride too large.
        m.convs[0].strides = [9, 1];
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("stride_h 9"), "{e}");
        m.convs[0].strides = [1, 1];

        // kernel too large.
        m.convs[0].kernel = [16, 2];
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("kernel_h 16"), "{e}");
        m.convs[0].kernel = [2, 2];

        // pad too large.
        m.convs[0].pads = [8, 0, 0, 0];
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("pad 8"), "{e}");
        m.convs[0].pads = [0, 0, 0, 0];

        // batch.
        m.inputs[0].dims = vec![2, 4, 8, 8];
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("batch"), "{e}");
        m.inputs[0].dims = vec![1, 4, 8, 8];

        // wrong declared output shape.
        m.outputs[0].dims = vec![1, 4, 8, 8];
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("declares"), "{e}");

        // A model with no conv.
        let mut none = m.clone();
        none.convs.clear();
        let e = lower(&none).unwrap_err();
        assert!(e.0.contains("no Conv"), "{e}");
    }

    // Chain-specific rejection paths (hand-built ModelIr: the front-end
    // walk in ir.rs has its own tests; these pin the lowering checks).
    #[test]
    fn chain_rejections() {
        let mut m = chain_model_ir();
        // Intermediate channels not a multiple of 16: conv0 4->8.
        m.convs[0].out_channels = 8;
        m.convs[1].in_channels = 8;
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("C_out = 8"), "{e}");
        assert!(e.0.contains("multiple of 16"), "{e}");
        assert!(e.0.contains("eltwise"), "{e}");
        m.convs[0].out_channels = 16;
        m.convs[1].in_channels = 16;

        // Intermediate channel mismatch (structural).
        m.convs[1].in_channels = 32;
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("channels"), "{e}");
        m.convs[1].in_channels = 16;

        // A middle conv's output above the old envelope is a single
        // workload now: 20x20 input -> conv0 output 19x19 (1 tile),
        // conv1 1x1 -> 19x19 output.
        m.inputs[0].dims = vec![1, 4, 20, 20];
        m.outputs[0].dims = vec![1, 4, 19, 19];
        let c = lower(&m).unwrap();
        assert_eq!(c.convs[0].spec.tiles().len(), 1);
        assert_eq!(c.convs[1].spec.tiles().len(), 1);
        m.inputs[0].dims = vec![1, 4, 8, 8];
        m.outputs[0].dims = vec![1, 4, 7, 7];
    }

    // SAME_UPPER resolves to explicit pads and is accepted.
    #[test]
    fn same_upper_accepted() {
        let mut m = fixture_model();
        m.convs[0].auto_pad = crate::onnx::ir::AutoPad::SameUpper;
        m.convs[0].kernel = [3, 3];
        m.inputs[0].dims = vec![1, 4, 8, 8];
        m.outputs[0].dims = vec![1, 4, 8, 8];
        m.tensors[0].dims = vec![4, 4, 3, 3];
        m.tensors[0].data = TensorData::F16(vec![0u16; 4 * 4 * 3 * 3]);
        let c = lower(&m).unwrap();
        // in=8 s=1 k=3: out=8, needed = 7*1+3-8 = 2, even -> [1,1] per axis.
        assert_eq!(
            (
                c.convs[0].spec.pad_top,
                c.convs[0].spec.pad_bottom,
                c.convs[0].spec.pad_left,
                c.convs[0].spec.pad_right
            ),
            (1, 1, 1, 1)
        );
        assert_eq!((c.convs[0].spec.out_h(), c.convs[0].spec.out_w()), (8, 8));
    }

    // f32 weights are accepted (single RNE f16 conversion at table
    // build) and the reference reads the converted f16 values.
    #[test]
    fn f32_weights_accepted() {
        let mut m = fixture_model();
        m.tensors[0].elem = ElemType::F32;
        m.tensors[0].data = TensorData::F32(vec![0.5f32; 64]);
        let c = lower(&m).unwrap();
        assert_eq!(c.convs[0].weight_f32(0, 0, 0, 0), 0.5); // f16-exact value
        let bits = crate::workload_dpu::f32_to_f16_bits_generic_pub(0.5);
        assert_eq!(
            c.convs[0].weight_table.swizzled_data[0..2],
            bits.to_le_bytes()
        );
    }

    // A hand-built minimal supported model (mutated per rejection test).
    fn fixture_model() -> crate::onnx::ir::ModelIr {
        let mut m = crate::onnx::parse_onnx_model(GOLDEN_CONV).unwrap();
        // Grow to 8x8 input / 7x7 output so shape mutations have room.
        m.inputs[0].dims = vec![1, 4, 8, 8];
        m.outputs[0].dims = vec![1, 4, 7, 7];
        m
    }

    // A hand-built 2-conv chain model (4->16 2x2 s1 -> 16->4 1x1), the
    // base for the chain rejection paths.
    fn chain_model_ir() -> crate::onnx::ir::ModelIr {
        let mut m = fixture_model();
        let c0 = crate::onnx::ir::ConvSpec {
            input: "input".into(),
            output: "mid".into(),
            weights: "w0".into(),
            bias: None,
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            group: 1,
            auto_pad: crate::onnx::ir::AutoPad::NotSet,
            in_channels: 4,
            out_channels: 16,
            kernel: [2, 2],
            post_relu: false,
            pool: None,
        };
        let c1 = crate::onnx::ir::ConvSpec {
            input: "mid".into(),
            output: "output".into(),
            weights: "w1".into(),
            bias: None,
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            group: 1,
            auto_pad: crate::onnx::ir::AutoPad::NotSet,
            in_channels: 16,
            out_channels: 4,
            kernel: [1, 1],
            post_relu: false,
            pool: None,
        };
        m.convs = vec![c0, c1];
        m.tensors = vec![
            Tensor {
                name: "w0".into(),
                elem: ElemType::F16,
                dims: vec![16, 4, 2, 2],
                data: TensorData::F16(vec![0u16; 16 * 4 * 2 * 2]),
            },
            Tensor {
                name: "w1".into(),
                elem: ElemType::F16,
                dims: vec![4, 16, 1, 1],
                data: TensorData::F16(vec![0u16; 4 * 16]),
            },
        ];
        m
    }

    // compile_model end-to-end on the fixtures.
    #[test]
    fn compile_model_end_to_end() {
        let (_, blob) = compile_model(GOLDEN_CONV).unwrap();
        assert!(&blob.starts_with(b"\x7fELF"));
        let (_, blob) = compile_model(COMPILE_GATE).unwrap();
        assert!(&blob.starts_with(b"\x7fELF"));
        let (_, blob) = compile_model(CONV_CHAIN).unwrap();
        assert!(&blob.starts_with(b"\x7fELF"));
        // Parse errors surface verbatim.
        let corrupt = include_bytes!("testdata/corrupt.onnx");
        let e = compile_model(corrupt).unwrap_err();
        assert!(e.0.contains("exceeds remaining buffer"), "{e}");
        let matmul = include_bytes!("testdata/matmul.onnx");
        let e = compile_model(matmul).unwrap_err();
        assert!(e.0.contains("MatMul"), "{e}");
    }

    // --- the classifier head (stage11-head) ---------------------------------

    /// THE FULL MNIST MODEL (stage11-head): the complete conv trunk +
    /// the Reshape -> MatMul -> Add head, real trained weights. The head
    /// lowers to the host-side CompiledHead; the blob is the TRUNK (the
    /// head adds no NPU work — the DPU sections are identical to the
    /// trunk-only fixture's).
    #[test]
    fn mnist_full_model_with_head() {
        let model = lower_bytes(MNIST_FULL_28).unwrap();
        assert_eq!(model.convs.len(), 2);
        assert_eq!(model.input_dims, [1, 4, 28, 28]);
        // The BLOB output is the trunk tail; the ONNX graph output
        // [1, 10] is host-side.
        assert_eq!(model.output_dims, [1, 16, 4, 4]);
        assert_eq!(model.output_name, "pool2_out");
        let h = model.head.as_ref().expect("head");
        assert_eq!((h.in_features, h.out_features), (256, 10));
        assert_eq!(h.weight_f16.len(), 256 * 10);
        assert_eq!(h.bias.len(), 10);
        // The head weights are REAL (nonzero) and the f16 conversion is
        // the single RNE of the f32 initializer (transposed [N][K]).
        let ir = crate::onnx::parse_onnx_model(MNIST_FULL_28).unwrap();
        let w = ir.tensor("head.weight").unwrap();
        let mut nonzero = 0;
        for j in 0..10usize {
            for k in 0..256usize {
                let src = w.data.elem_f32(k * 10 + j);
                if src != 0.0 {
                    nonzero += 1;
                }
                assert_eq!(
                    h.weight_f16[j * 256 + k],
                    crate::workload_dpu::f32_to_f16_bits_generic_pub(src),
                    "w[{j}][{k}]"
                );
                // The widening is exact: f16 bits -> f32 -> the same f16
                // bits (the f32 initializer itself may not be
                // f16-representable — that is the single RNE rounding).
                assert_eq!(
                    h.weight_f32(j, k),
                    crate::workload_dpu::f16_bits_to_f32_pub(
                        crate::workload_dpu::f32_to_f16_bits_generic_pub(src)
                    ),
                    "w[{j}][{k}] widening"
                );
            }
        }
        assert!(
            nonzero > 2000,
            "real trained weights (got {nonzero} nonzero)"
        );
        let b = ir.tensor("head.bias").unwrap();
        for j in 0..10usize {
            assert_eq!(h.bias[j], b.data.elem_f32(j));
        }

        // The head GEMV + the NHWC->NCHW-flat reorder: a positional
        // trunk (value = the NCHW-flat index k) makes the logits
        // hand-computable — logits[j] = sum_k w[j][k] * k + b[j], k
        // ascending, the same f32 order head_logits uses.
        let (hh, ww, cc) = (4usize, 4usize, 16usize);
        let mut trunk = vec![0u16; hh * ww * cc];
        for y in 0..hh {
            for x in 0..ww {
                for c in 0..cc {
                    let k = (c * hh + y) * ww + x;
                    trunk[(y * ww + x) * cc + c] =
                        crate::workload_dpu::f32_to_f16_bits_generic_pub(k as f32);
                }
            }
        }
        let logits = model.head_logits(&trunk);
        assert_eq!(logits.len(), 10);
        for j in 0..10usize {
            let mut acc = 0.0f32;
            for k in 0..256usize {
                acc += h.weight_f32(j, k) * k as f32;
            }
            assert_eq!(logits[j], acc + h.bias[j], "logits[{j}]");
        }
        // Argmax: first-max wins ties, deterministic.
        let am = CompiledModel::argmax(&logits);
        assert_eq!(am, CompiledModel::argmax(&logits));
        assert_eq!(
            logits[am],
            logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        );

        // The full reference is deterministic; the trunk part is the
        // chain reference verbatim.
        let input: Vec<u16> = (0..28 * 28 * 4)
            .map(|k| {
                crate::workload_dpu::f32_to_f16_bits_generic_pub(
                    ((k as i32 * 13 + 7) % 11) as f32 - 5.0,
                )
            })
            .collect();
        let (t1, l1) = model.full_reference(&input);
        let (t2, l2) = model.full_reference(&input);
        assert_eq!(t1, t2);
        assert_eq!(l1, l2);
        assert_eq!(t1, model.chain_reference(&input));
        assert_eq!(l1, model.head_logits(&t1));
        assert_eq!(t1.len(), 256);
        assert_eq!(l1.len(), 10);
    }

    // The head's blob is the trunk: the head adds NO NPU work — the DPU
    // task sections of the full model are byte-identical to the
    // trunk-only fixture's (only the output tensor's metadata name
    // differs).
    #[test]
    fn mnist_full_blob_is_the_trunk() {
        let full = lower_bytes(MNIST_FULL_28).unwrap();
        let trunk = lower_bytes(MNIST_CONV_TRUNK_FULL_28).unwrap();
        let elf_f = crate::elf::ElfFile::parse(&emit_blob(&full)).unwrap();
        let elf_t = crate::elf::ElfFile::parse(&emit_blob(&trunk)).unwrap();
        for sec in [
            "task.dpu.invariant.0.0",
            "task.dpu.variant.0.0",
            "task.dma.0.0",
        ] {
            assert_eq!(
                elf_f.find(sec).unwrap().data,
                elf_t.find(sec).unwrap().data,
                "{sec}"
            );
        }
    }

    // A head whose K does not fit the trunk tail is rejected at lowering
    // with the named mismatch.
    #[test]
    fn head_k_mismatch_rejected() {
        let ir = crate::onnx::parse_onnx_model(MNIST_FULL_28).unwrap();
        let mut ir = ir;
        ir.head.as_mut().unwrap().in_features = 255;
        let e = lower(&ir).unwrap_err();
        assert!(e.0.contains("does not fit this trunk"), "{e}");
    }

    // --- the NPU head (stage12-matmul) ---------------------------------------

    /// THE HEAD ON THE NPU: --npu-head lowers the classifier GEMV to ONE
    /// more DPU layer — a 4x4-kernel CONV over the trunk tail's
    /// [4][4][16] z-lines (C_in=16, C_out=10, output 1x1, the Add in the
    /// KG bias word). The blob's output becomes the [1, 10] logits.
    #[test]
    fn npu_head_lowers_as_conv_layer() {
        let model = lower_npu(MNIST_FULL_28).unwrap();
        assert_eq!(model.convs.len(), 2);
        let h = model.npu_head.as_ref().expect("npu head");
        let s = &h.spec;
        assert_eq!(s.task, DpuTaskType::Conv);
        assert_eq!(s.c_in, 16, "the trunk tail's channels");
        assert_eq!(s.c_out, 10, "the head's out_features");
        assert_eq!((s.kernel_h, s.kernel_w), (4, 4), "the trunk tail's HxW");
        assert_eq!((s.in_h, s.in_w), (4, 4));
        assert_eq!(
            (s.out_h(), s.out_w()),
            (1, 1),
            "a GEMV has one output position"
        );
        assert_eq!(s.pad_top + s.pad_bottom + s.pad_left + s.pad_right, 0);
        // The blob: 4 trunk layers (2 convs + 2 pools) + the head layer;
        // the output is the logits [1, 10, 1, 1] under the graph's own
        // output name.
        assert_eq!(model.blob_specs().len(), 5);
        assert_eq!(model.blob_last_layer().c_out, 10);
        assert_eq!(model.output_dims, [1, 10, 1, 1]);
        assert_eq!(model.output_name, "output");
        assert_eq!(model.blob_last_layer().out_bytes(), 20, "10 f16 logits");
        // The KG table: 16 descriptors (align16(10)), the bias in word 3.
        assert_eq!(h.weight_table.kg_table.len(), 16 * 16);
        for k in 0..10usize {
            let w = f32::from_le_bytes(
                h.weight_table.kg_table[16 * k + 12..16 * k + 16]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(w, model.head.as_ref().unwrap().bias[k], "KG[{k}] bias");
        }
    }

    /// The weight permutation: the head conv's KG data holds exactly the
    /// MatMul's W[n][k] with k read NCHW-flat ([C][H][W]) — KG element
    /// (o, i, ky, kx) = W[o][ i*(H*W) + ky*W + kx ]. Pinned against the
    /// real trained weights of the fixture.
    #[test]
    fn npu_head_weight_permutation() {
        let model = lower_npu(MNIST_FULL_28).unwrap();
        let h = model.npu_head.as_ref().unwrap();
        let host = model.head.as_ref().unwrap();
        for o in 0..10usize {
            for i in 0..16usize {
                for ky in 0..4usize {
                    for kx in 0..4usize {
                        let k = i * 16 + ky * 4 + kx;
                        assert_eq!(
                            h.weight_f32(o, i, ky, kx),
                            host.weight_f32(o, k),
                            "W[{o}][{k}] = KG(o={o},i={i},ky={ky},kx={kx})"
                        );
                    }
                }
            }
        }
    }

    /// The head-conv CPU reference equals the host head's f32 GEMV
    /// rounded once to f16 — the PPE pipeline order (f32 accumulate +
    /// bias, single f16 convert). With the positional trunk (value = the
    /// NCHW-flat index) the arithmetic is exact, so the equality is
    /// bit-level.
    #[test]
    fn npu_head_reference_matches_gemv() {
        let model = lower_npu(MNIST_FULL_28).unwrap();
        let _host = model.head.as_ref().unwrap();
        let mut trunk = vec![0u16; 4 * 4 * 16];
        for y in 0..4usize {
            for x in 0..4usize {
                for c in 0..16usize {
                    let k = (c * 4 + y) * 4 + x;
                    trunk[(y * 4 + x) * 16 + c] =
                        crate::workload_dpu::f32_to_f16_bits_generic_pub(k as f32);
                }
            }
        }
        let bits = model.npu_head_reference(&trunk);
        assert_eq!(bits.len(), 10);
        let logits = model.head_logits(&trunk);
        for j in 0..10usize {
            assert_eq!(
                bits[j],
                crate::workload_dpu::f32_to_f16_bits_generic_pub(logits[j]),
                "logit[{j}]"
            );
        }
        // Argmax over the f16 logits == argmax over the f32 logits (the
        // gate's decision rule).
        let f32s: Vec<f32> = bits
            .iter()
            .map(|&b| crate::workload_dpu::f16_bits_to_f32_pub(b))
            .collect();
        assert_eq!(CompiledModel::argmax(&f32s), CompiledModel::argmax(&logits));
    }

    /// The blob with the NPU head differs from the trunk-only blob (one
    /// more DPU layer + its KG regions), and both derive from the SAME
    /// trunk layers: the first five layers' barrier/variant structure is
    /// untouched (the head layer is appended, nothing re-planned).
    #[test]
    fn npu_head_blob_appends_the_layer() {
        let full = lower_npu(MNIST_FULL_28).unwrap();
        let trunk = lower_bytes(MNIST_CONV_TRUNK_FULL_28).unwrap();
        let elf_f = crate::elf::ElfFile::parse(&emit_blob(&full)).unwrap();
        let elf_t = crate::elf::ElfFile::parse(&emit_blob(&trunk)).unwrap();
        // The head's own task section exists and carries ONE invariant
        // (352 B) — the sixth layer.
        let inv = elf_f.find("task.dpu.invariant.0.0").unwrap();
        let n_inv = inv.data.len() / 352;
        let n_inv_t = elf_t.find("task.dpu.invariant.0.0").unwrap().data.len() / 352;
        assert_eq!(n_inv, n_inv_t + 1, "one more invariant (the head layer)");
        // The KG data extent: 10 slots x (16 ch x 4x4 kernel x 2 B) =
        // 10 x 512 B, then the zero tail to 16 slots.
        let head = full.npu_head.as_ref().unwrap();
        assert_eq!(head.weight_table.kg_slot_bytes, 16 * 16 * 2);
        assert_eq!(head.weight_table.swizzled_data.len(), 16 * 512);
        assert!(head.weight_table.swizzled_data[10 * 512..]
            .iter()
            .all(|&b| b == 0));
    }

    /// Off-contract trunk tails are rejected with named errors: a tail
    /// whose channels are not a multiple of 16 (the z-line chaining
    /// contract) and a tail taller than the 15x15 kernel extent.
    #[test]
    fn npu_head_rejections() {
        let host = lower_bytes(MNIST_FULL_28).unwrap();
        let head = host.head.as_ref().unwrap();
        let e = lower_npu_head_layer(head, &[1, 8, 8, 4], "out").unwrap_err();
        assert!(e.0.contains("multiple of 16"), "{e}");
        let e = lower_npu_head_layer(head, &[1, 8, 4, 4], "out").unwrap_err();
        assert!(e.0.contains("flattens to"), "{e}");
        let e = lower_npu_head_layer(head, &[1, 16, 16, 1], "out").unwrap_err();
        assert!(e.0.contains("kernel extents"), "{e}");
        // The host-head default is untouched: no npu_head without the
        // switch.
        assert!(lower_bytes(MNIST_FULL_28).unwrap().npu_head.is_none());
    }
}
