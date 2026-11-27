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
//!                                         DpuConvSpec lowering)
//!     -> `onnx::weights::build_nce_weight_table`
//!                                        (OIYX -> NCE swizzle + KG
//!                                         descriptors + bias word)
//!     -> `workload_dpu_gen::build_dpu_blob_gen_data`
//!                                        (DPU invariant/variant
//!                                         derivation + DMA/barrier
//!                                         topology + ELF emission)
//!     -> blob bytes
//!
//! The supported-family envelope (docs/dpu-field-derivation.md section
//! (e) "What ONNX integration needs") — every constraint below carries
//! the reason it exists, and a violation produces a rejection that says
//! exactly which constraint failed and what would be supported:
//!
//!   1. f16 CONV (graph input FLOAT16; weights FLOAT16 or FLOAT32 —
//!      f32 weights take the single round-to-nearest-even f16
//!      conversion at table build, the same contract as the codegen
//!      agent's reference).
//!   2. single conv node, N=1, NCHW rank 4.
//!   3. dilations [1,1] — the NCE IDU has no dilation.
//!   4. C_in <= 16 (any count: C_in == 4 runs cm-compressed packed
//!      activations; everything else runs the channel-expanded dense
//!      z-line path — the input DMA scatters the packed user data into
//!      z-padded 32-B lines, hardware-validated for every C_in in 1..=16)
//!      or C_in a multiple of 16 above 16 (dense z-lines).
//!   5. output tile <= 16x16 (single CUBOID_16x16 workload — no tiling).
//!   6. kernel extents <= 15 (4-bit register fields), pads <= 7
//!      (3-bit IDU pad counts), strides <= 8 (3-bit field).
//!   7. the CMX plan must fit the workspace budget.
//!
//! The input is declared in the conv's NATIVE packed-NHWC layout via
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

use crate::onnx::infer;
use crate::onnx::ir::{AutoPad, ConvSpec, ElemType, ModelIr, TensorData};
use crate::onnx::weights::{build_nce_weight_table, NceWeightTable};
use crate::workload_dpu_gen::{
    align_up, build_dpu_blob_gen_data, DpuBlobWeights, DpuCmxPlan, DpuConvSpec, DpuGenConfig,
    DpuTaskCfg,
};

/// The single-workload CUBOID_16x16 output-tile limit (workload_split
/// tiling is not implemented — derivation doc section (e) item 3).
pub const MAX_OUT_TILE: usize = 16;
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
    pub weight_table: NceWeightTable,
    pub bias: Vec<f32>,
    /// Logical NCHW dims of the graph input [1, C, H, W].
    pub input_dims: [i64; 4],
    /// Logical NCHW dims of the graph output [1, C_out, H_out, W_out].
    pub output_dims: [i64; 4],
    /// The graph's input/output tensor names (blob metadata).
    pub input_name: String,
    pub output_name: String,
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
    /// the per-output-channel bias added in f32, a single f32->f16
    /// conversion at the output — the workload_dpu_gen reference-conv
    /// pattern extended with the ONNX Conv + Add(bias) semantics (bias
    /// before any activation), matching the PPE FP pipeline that applies
    /// the KG word-3 bias in f32 before the f16 convert.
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
                    out[(oy * s.out_w() + ox) * s.c_out + o] =
                        crate::workload_dpu::f32_to_f16_bits_generic_pub(biased);
                }
            }
        }
        out
    }
}

/// The supported-family checker + lowering. Every rejection names the
/// constraint, the offending value, and what would be accepted.
pub fn lower(ir: &ModelIr) -> Result<CompiledConv, CompileError> {
    if ir.convs.is_empty() {
        return err(format!(
            "graph '{}' has no Conv node — this compiler covers exactly one Conv",
            ir.graph_name
        ));
    }
    if ir.convs.len() > 1 {
        return err(format!(
            "graph '{}' has {} Conv nodes — multi-conv graphs are not compiled yet \
             (each conv would need its own DPU task chained through CMX buffers)",
            ir.graph_name,
            ir.convs.len()
        ));
    }
    let conv = &ir.convs[0];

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
    if input.name != conv.input {
        return err(format!(
            "conv input '{}' is not the graph input '{}' — ops before the Conv are not compiled",
            conv.input, input.name
        ));
    }
    if ir.outputs[0].name != conv.output {
        return err(format!(
            "conv output '{}' is not the graph output '{}' — ops after the Conv are not compiled",
            conv.output, ir.outputs[0].name
        ));
    }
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
    if conv.dilations != [1, 1] {
        return err(format!(
            "dilations {:?} not supported — the NCE IDU has no dilation; use [1, 1]",
            conv.dilations
        ));
    }
    // auto_pad resolves to explicit per-side pads (infer::effective_pads)
    // — SAME_UPPER/SAME_LOWER are fine, the IDU takes pad counts.
    let pads = infer::effective_pads(
        [input.dims[2], input.dims[3]],
        conv.kernel,
        conv.strides,
        conv.dilations,
        conv.auto_pad,
        conv.pads,
    )
    .map_err(|e| CompileError(format!("conv '{}': {}", node_name(conv), e.0)))?;
    for (axis, side) in [("h", 0usize), ("w", 1usize)] {
        for (end, v) in [("begin", pads[side][0]), ("end", pads[side][1])] {
            if v > MAX_PAD {
                return err(format!(
                    "{} pad {} exceeds the {}-bit IDU pad_count field (max {}) — reduce the \
                     padding or the kernel",
                    axis, v, 3, MAX_PAD
                ));
            }
        }
    }
    for (axis, k) in [("kernel_h", conv.kernel[0]), ("kernel_w", conv.kernel[1])] {
        if k < 1 || k > MAX_KERNEL {
            return err(format!(
                "{axis} {k} outside the supported range 1..={MAX_KERNEL} (4-bit register field)"
            ));
        }
    }
    for (axis, s) in [("stride_h", conv.strides[0]), ("stride_w", conv.strides[1])] {
        if s < 1 || s > MAX_STRIDE {
            return err(format!(
                "{axis} {s} outside the supported range 1..={MAX_STRIDE} (3-bit register field)"
            ));
        }
    }
    let c_in = conv.in_channels;
    if c_in < 1 {
        return err(format!(
            "conv '{}': in_channels {c_in} must be >= 1",
            node_name(conv)
        ));
    }
    if c_in > 16 && c_in % 16 != 0 {
        return err(format!(
            "conv '{}': C_in = {c_in} — input channels above 16 must be a multiple of 16 \
             (dense z-line activations); 1..=16 are all supported (C_in == 4 runs \
             cm-compressed, the rest run the channel-expanded dense path — see \
             docs/dpu-field-derivation.md, 'The 4 < C_in < 16 activation format')",
            node_name(conv)
        ));
    }
    // Output shape via the front-end's inference (also validates the
    // kernel fits the padded input).
    let out_shape = infer::conv_output_shape(conv, &input.dims)
        .map_err(|e| CompileError(format!("conv '{}': {}", node_name(conv), e.0)))?;
    let (out_h, out_w) = (out_shape[2] as usize, out_shape[3] as usize);
    if out_h > MAX_OUT_TILE || out_w > MAX_OUT_TILE {
        return err(format!(
            "output tile {out_h}x{out_w} exceeds the single-workload limit {MAX_OUT_TILE}x{MAX_OUT_TILE} \
             (CONV workloads are forced CUBOID_16x16; output tiling is not compiled yet — \
             shrink the input or raise the stride)"
        ));
    }
    if out_h < 1 || out_w < 1 {
        return err(format!(
            "conv '{}': empty output {out_h}x{out_w}",
            node_name(conv)
        ));
    }

    // The graph output's declared shape must agree with the inferred one.
    let declared = &ir.outputs[0].dims;
    if declared.len() != 4
        || declared[0] != 1
        || declared[1] != conv.out_channels
        || declared[2] != out_shape[2]
        || declared[3] != out_shape[3]
    {
        return err(format!(
            "graph output '{}' declares {:?}, the Conv computes {:?} — fix the model's \
             output ValueInfo",
            ir.outputs[0].name, declared, out_shape
        ));
    }

    let spec = DpuConvSpec {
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
        in_h: input.dims[2] as usize,
        in_w: input.dims[3] as usize,
    };

    // CMX budget: the fresh plan must fit the workspace.
    let kg_slot = align_up(
        spec.kg_ic() * conv.kernel[0] as usize * conv.kernel[1] as usize * 2,
        32,
    );
    let n_kg = crate::workload_dpu_gen::align_up(spec.c_out.max(1), 16);
    let plan_end = 0x18600u64
        + align_up(spec.act_region_bytes().max(64), 64) as u64
        + align_up(spec.out_bytes().max(64), 64) as u64
        + align_up(n_kg * 16, 64) as u64
        + align_up(n_kg * kg_slot, 64) as u64;
    if plan_end > CMX_BUDGET {
        return err(format!(
            "the conv needs {plan_end:#x} bytes of CMX workspace (budget {CMX_BUDGET:#x}) — \
             the activation + output + weight table do not fit a single CMX residency; \
             shrink the input or the channel counts"
        ));
    }

    // Weights + bias through the front-end's table builder (never
    // re-implemented): f32 weights take the single RNE f16 conversion.
    let w = ir.tensor(&conv.weights).ok_or_else(|| {
        CompileError(format!(
            "conv '{}': weight initializer '{}' not found",
            node_name(conv),
            conv.weights
        ))
    })?;
    let bias_data = conv
        .bias
        .as_ref()
        .and_then(|name| ir.tensor(name).map(|t| &t.data));
    let weight_table = build_nce_weight_table(&w.data, conv, bias_data)
        .map_err(|e| CompileError(format!("conv '{}': {}", node_name(conv), e.0)))?;
    let bias: Vec<f32> = match bias_data {
        None => Vec::new(),
        Some(b) => (0..conv.out_channels as usize)
            .map(|k| b.elem_f32(k))
            .collect(),
    };

    Ok(CompiledConv {
        spec,
        weight_table,
        bias,
        input_dims: [input.dims[0], input.dims[1], input.dims[2], input.dims[3]],
        output_dims: out_shape.try_into().unwrap(),
        input_name: input.name.clone(),
        output_name: ir.outputs[0].name.clone(),
    })
}

fn node_name(conv: &ConvSpec) -> &str {
    &conv.output
}

/// Assembles the constant section `[act zero pad | KG data | KG table]`
/// and emits the blob through the codegen agent's parameterized emitter.
/// The input/output TensorRefs inside the emitter carry the NCHW logical
/// dims from the ONNX with the packed native strides (see the module
/// doc — derivation doc section (e) item 2).
pub fn emit_blob(compiled: &CompiledConv) -> Vec<u8> {
    let s = &compiled.spec;
    let t = &compiled.weight_table;
    let pad_bytes = s.act_region_bytes() - s.act_bytes();
    let kg_data_off = align_up(pad_bytes, 64);
    let kg_table_off = align_up(kg_data_off + t.swizzled_data.len(), 64);
    let total = align_up(kg_table_off + t.kg_table.len(), 64);
    let mut constant = vec![0u8; total];
    constant[kg_data_off..kg_data_off + t.swizzled_data.len()].copy_from_slice(&t.swizzled_data);
    constant[kg_table_off..kg_table_off + t.kg_table.len()].copy_from_slice(&t.kg_table);

    build_dpu_blob_gen_data(
        s,
        &DpuGenConfig {
            input_name: &compiled.input_name,
            output_name: &compiled.output_name,
        },
        &DpuBlobWeights {
            constant_bytes: constant,
            kg_data_off,
            kg_table_off,
            pad_bytes,
            kg_slot_bytes: t.kg_slot_bytes,
            kg_entry_count: t.kg_table.len() / 16,
        },
    )
}

/// ONNX bytes -> blob bytes. The front-end's parse errors surface
/// verbatim (they are the UX).
pub fn compile_model(bytes: &[u8]) -> Result<(CompiledConv, Vec<u8>), CompileError> {
    let ir = crate::onnx::parse_onnx_model(bytes).map_err(|e| CompileError(format!("{e}")))?;
    let compiled = lower(&ir)?;
    let blob = emit_blob(&compiled);
    Ok((compiled, blob))
}

/// The golden reproduction helper used by the tests: the lowered conv's
/// invariant/variant under the golden blob's own CMX placement and
/// dataflow ids must be byte-identical to the golden blob's conv task
/// pair — the full-stack ONNX -> DPU-register reproduction.
pub fn golden_placement_task_pair(compiled: &CompiledConv) -> (Vec<u8>, Vec<u8>) {
    let plan = DpuCmxPlan::golden();
    let task = DpuTaskCfg {
        inv_idx: 1, // the conv is invariant[1] (the eltwise is [0])
        workload_id: 1,
        wait_mask_lo: 0x4,
        post_mask_lo: 0x10,
        deprecated_pad: 0x401,
        next_variant_addr: None,
    };
    let inv = crate::workload_dpu_gen::gen_conv_invariant(&compiled.spec, &plan, &task);
    let var = crate::workload_dpu_gen::gen_conv_variant(&compiled.spec, &plan, &task);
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

    const GOLDEN_CONV: &[u8] = include_bytes!("testdata/golden_conv.onnx");
    const SINGLE_CONV: &[u8] = include_bytes!("testdata/single_conv.onnx");
    const COMPILE_GATE: &[u8] = include_bytes!("testdata/compile_gate.onnx");
    /// The golden blob's DPU task sections (the same fixtures
    /// workload_dpu/workload_dpu_gen pin against).
    const GOLDEN_INV: &[u8; 704] = include_bytes!("../dpu_golden_invariant.bin");
    const GOLDEN_VAR: &[u8; 448] = include_bytes!("../dpu_golden_variant.bin");

    fn lower_bytes(bytes: &[u8]) -> Result<CompiledConv, CompileError> {
        lower(&crate::onnx::parse_onnx_model(bytes).unwrap())
    }

    // THE full-stack reproduction: golden_conv.onnx -> IR -> spec -> the
    // golden placement's invariant/variant == the golden blob's conv
    // task pair, byte-exact.
    #[test]
    fn golden_conv_reproduces_golden_task_pair() {
        let compiled = lower_bytes(GOLDEN_CONV).unwrap();
        assert_eq!(compiled.spec.c_in, 4);
        assert_eq!(compiled.spec.c_out, 4);
        assert_eq!((compiled.spec.in_h, compiled.spec.in_w), (2, 2));
        assert!(compiled.bias.is_empty());
        let (inv, var) = golden_placement_task_pair(&compiled);
        assert_eq!(inv.as_slice(), &GOLDEN_INV[352..704], "conv invariant");
        assert_eq!(var.as_slice(), &GOLDEN_VAR[224..448], "conv variant");
    }

    // The emitted blob's DPU sections are identical to the codegen
    // agent's own emitter for the same spec (weights live in the
    // constant section, not the task descriptors — so ONNX-sourced and
    // generator-default weights must give the same invariant/variant).
    #[test]
    fn golden_conv_blob_matches_gen_emitter() {
        let compiled = lower_bytes(GOLDEN_CONV).unwrap();
        let blob = emit_blob(&compiled);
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
        let compiled = lower_bytes(COMPILE_GATE).unwrap();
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
        assert_eq!(compiled.input_dims, [1, 16, 12, 12]);
        assert_eq!(compiled.output_dims, [1, 32, 6, 6]);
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

        let blob = emit_blob(&compiled);
        let elf = crate::elf::ElfFile::parse(&blob).unwrap();
        assert_eq!(elf.find("task.dpu.invariant.0.0").unwrap().data.len(), 352);
        assert_eq!(elf.find("task.dpu.variant.0.0").unwrap().data.len(), 224);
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
        let out = compiled.conv_reference(&input);
        assert_eq!(out.len(), 6 * 6 * 32);
        let again = compiled.conv_reference(&input);
        assert_eq!(out, again);
        // Spot-check one output by hand: out(0,0,o) sums the 2x2 window
        // at input (0..2, 0..2) over 16 channels + bias[o].
        let f16 = |h: u16| crate::workload_dpu::f16_bits_to_f32_pub(h);
        for o in [0usize, 17, 31] {
            let mut acc = 0.0f32;
            for ky in 0..2usize {
                for kx in 0..2usize {
                    for i in 0..16usize {
                        acc +=
                            compiled.weight_f32(o, i, ky, kx) * f16(input[(ky * 12 + kx) * 16 + i]);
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
        assert_eq!(compiled.spec.kg_ic(), 16);
        assert_eq!(compiled.spec.kg_stride(), 16 * 2 * 2 * 2);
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

        // output tile too large: 2x2 k, s1 on 20x20 -> 19x19.
        m.inputs[0].dims = vec![1, 4, 20, 20];
        m.outputs[0].dims = vec![1, 4, 19, 19];
        let e = lower(&m).unwrap_err();
        assert!(e.0.contains("19x19"), "{e}");
        assert!(e.0.contains("CUBOID_16x16"), "{e}");
        m.inputs[0].dims = vec![1, 4, 8, 8];
        m.outputs[0].dims = vec![1, 4, 7, 7];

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

        // two convs.
        let mut two = m.clone();
        two.convs.push(two.convs[0].clone());
        let e = lower(&two).unwrap_err();
        assert!(e.0.contains("2 Conv nodes"), "{e}");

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

    // SAME_UPPER resolves to explicit pads and is accepted.
    #[test]
    fn same_upper_accepted() {
        let mut m = fixture_model();
        m.convs[0].auto_pad = AutoPad::SameUpper;
        m.convs[0].kernel = [3, 3];
        m.inputs[0].dims = vec![1, 4, 8, 8];
        m.outputs[0].dims = vec![1, 4, 8, 8];
        m.tensors[0].dims = vec![4, 4, 3, 3];
        m.tensors[0].data = TensorData::F16(vec![0u16; 4 * 4 * 3 * 3]);
        let c = lower(&m).unwrap();
        // in=8 s=1 k=3: out=8, needed = 7*1+3-8 = 2, even -> [1,1] per axis.
        assert_eq!(
            (
                c.spec.pad_top,
                c.spec.pad_bottom,
                c.spec.pad_left,
                c.spec.pad_right
            ),
            (1, 1, 1, 1)
        );
        assert_eq!((c.spec.out_h(), c.spec.out_w()), (8, 8));
    }

    // f32 weights are accepted (single RNE f16 conversion at table
    // build) and the reference reads the converted f16 values.
    #[test]
    fn f32_weights_accepted() {
        let mut m = fixture_model();
        m.tensors[0].elem = ElemType::F32;
        m.tensors[0].data = TensorData::F32(vec![0.5f32; 64]);
        let c = lower(&m).unwrap();
        assert_eq!(c.weight_f32(0, 0, 0, 0), 0.5); // f16-exact value
        let bits = crate::workload_dpu::f32_to_f16_bits_generic_pub(0.5);
        assert_eq!(c.weight_table.swizzled_data[0..2], bits.to_le_bytes());
    }

    // A hand-built minimal supported model (mutated per rejection test).
    fn fixture_model() -> crate::onnx::ir::ModelIr {
        let mut m = crate::onnx::parse_onnx_model(GOLDEN_CONV).unwrap();
        // Grow to 8x8 input / 7x7 output so shape mutations have room.
        m.inputs[0].dims = vec![1, 4, 8, 8];
        m.outputs[0].dims = vec![1, 4, 7, 7];
        m
    }

    // compile_model end-to-end on the fixtures.
    #[test]
    fn compile_model_end_to_end() {
        let (_, blob) = compile_model(GOLDEN_CONV).unwrap();
        assert!(&blob.starts_with(b"\x7fELF"));
        let (_, blob) = compile_model(COMPILE_GATE).unwrap();
        assert!(&blob.starts_with(b"\x7fELF"));
        // Parse errors surface verbatim.
        let corrupt = include_bytes!("testdata/corrupt.onnx");
        let e = compile_model(corrupt).unwrap_err();
        assert!(e.0.contains("exceeds remaining buffer"), "{e}");
        let matmul = include_bytes!("testdata/matmul.onnx");
        let e = compile_model(matmul).unwrap_err();
        assert!(e.0.contains("MatMul"), "{e}");
    }
}
