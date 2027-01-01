//! The NCE op surface ConvertIEToVPUNCE builds — 1:1 from
//! `tblgen/vpux/compiler/dialect/VPU/ops/dpu.td` (the op defs) +
//! `attributes.td` (PPEMode / EltwiseType / PPEIntAttr) and the arch37xx
//! PPE factory the NPU40XX compilation registers
//! (`NPU40XX/interfaces_registry.cpp:34` →
//! `NPU37XX/dialect/VPU/impl/ppe_factory.cpp` — the 40XX strategy
//! initializer reuses the 37xx factory everywhere:
//! `NPU40XX/dialect/VPU/strategies_initializer.cpp`).
//!
//! # The weight-table format resolution (golden config)
//!
//! `VPU::StrategyFactory40XX::useNewWeightTableFormat` returns FALSE
//! (NPU40XX/dialect/VPU/strategies_initializer.cpp:117-119): the NPU40XX
//! compilation uses the LEGACY weight table — one int32 tensor of
//! OC x 4 words {weightPtr, sparsityPtr, scale, bias}
//! (`NCESparsity::inferWeightsTableShape`). The split format (NPU6:
//! data-pointer / sparsity-pointer / scale / bias / zero-point tables,
//! `NewWeightsTableFormatMapper`) is dead config on this target — its
//! builder surface is NOT translated (a stand-in would violate the plan);
//! the useNewWeightTableFormat=false resolution is cited at every
//! branchpoint that reads it.
//!
//! # The PPE attr substrate form
//!
//! The reference stores ONE `VPU::PPEIntAttr` on the op (`ppe`); the
//! substrate carries its .td parameters as individually named op attrs
//! (`ppe_mode`, `ppe_clamp_low`, ...) — same fields, cited names, the
//! form stage 3 (bufferize_vpu_nce_ops_interface's PPETask bodies)
//! reads back. Neutral defaults per attributes.td:318-326.

use crate::vpux::dialect::vpu::ops::{
    NCE_AVERAGE_POOL, NCE_COMPRESS_CONVOLUTION, NCE_CONVOLUTION, NCE_ELTWISE, NCE_MATMUL,
    NCE_MAX_POOL, NCE_PERMUTE,
};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};

/// `VPU_EltwiseType` (attributes.td:156-185) — the i64 enum the
/// EltwiseTypeAttr stores. The strategy registers ADD only
/// (convert_IE_to_VPU_NCE_strategy.cpp:85).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EltwiseType {
    Add = 0,
    Subtract = 1,
    Multiply = 2,
}

/// `VPU_PPEMode` (attributes.td:248-293) — the i64 enum values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PpeMode {
    Noop = 3,
    /// attributes.td:261 — `I64EnumAttrCase<"ADD", 5>`: the mode the
    /// NCE.Permute bufferizer forces onto the PPE attr
    /// (bufferize_vpu_nce_ops_interface.cpp:1094-1096 — the IPpeAdapterMode
    /// update; no builder ever SETS it — retrievePPEAttribute's builders
    /// are the activation modes only).
    Add = 5,
    Lrelu = 13,
    Lrelux = 14,
    Lprelu = 15,
}

/// `VPU_PPEIntAttr` (attributes.td:313-351) — the legacy-mode PPE
/// attribute the arch37xx factory builds (PpeFactory::AttrBuilder,
/// NPU37XX/dialect/VPU/impl/ppe_factory.hpp:31-46 — the field defaults
/// ARE the .td "Neutral values" list).
#[derive(Clone, PartialEq, Debug)]
pub struct PpeIntAttr {
    pub mode: PpeMode,
    pub clamp_low: i32,
    pub clamp_high: i32,
    pub lrelu_mult: i32,
    pub lrelu_shift: u32,
    pub quant_scale: Option<Vec<f64>>,
    pub quant_mult: Option<Vec<i64>>,
    pub quant_shift: Option<Vec<i64>>,
    pub quant_post_shift: Option<i64>,
    pub in1_quant_mult: Option<Vec<i64>>,
    pub in2_quant_mult: Option<Vec<i64>>,
    pub fp_prelu_alpha: f32,
}

impl Default for PpeIntAttr {
    fn default() -> Self {
        PpeIntAttr {
            mode: PpeMode::Noop,
            clamp_low: i32::MIN,
            clamp_high: i32::MAX,
            lrelu_mult: 1,
            lrelu_shift: 0,
            quant_scale: None,
            quant_mult: None,
            quant_shift: None,
            quant_post_shift: None,
            in1_quant_mult: None,
            in2_quant_mult: None,
            fp_prelu_alpha: 1.0,
        }
    }
}

impl PpeIntAttr {
    /// The substrate attr form: one key per .td parameter.
    pub fn set_on(&self, ctx: &mut IrContext, op: OpId) {
        ctx.set_attr(
            op,
            "ppe_mode",
            Attribute::Int {
                value: self.mode as i64,
                width: 64,
            },
        );
        ctx.set_attr(
            op,
            "ppe_clamp_low",
            Attribute::Int {
                value: self.clamp_low as i64,
                width: 32,
            },
        );
        ctx.set_attr(
            op,
            "ppe_clamp_high",
            Attribute::Int {
                value: self.clamp_high as i64,
                width: 32,
            },
        );
        ctx.set_attr(
            op,
            "ppe_lrelu_mult",
            Attribute::Int {
                value: self.lrelu_mult as i64,
                width: 32,
            },
        );
        ctx.set_attr(
            op,
            "ppe_lrelu_shift",
            Attribute::Int {
                value: self.lrelu_shift as i64,
                width: 32,
            },
        );
        if let Some(qs) = &self.quant_scale {
            ctx.set_attr(op, "ppe_quant_scale", Attribute::FloatArray(qs.clone()));
        }
        if let Some(qm) = &self.quant_mult {
            ctx.set_attr(op, "ppe_quant_mult", Attribute::IntArray(qm.clone()));
        }
        if let Some(qs) = &self.quant_shift {
            ctx.set_attr(op, "ppe_quant_shift", Attribute::IntArray(qs.clone()));
        }
        if let Some(qps) = self.quant_post_shift {
            ctx.set_attr(
                op,
                "ppe_quant_post_shift",
                Attribute::Int {
                    value: qps,
                    width: 64,
                },
            );
        }
        if let Some(m) = &self.in1_quant_mult {
            ctx.set_attr(op, "ppe_in1_quant_mult", Attribute::IntArray(m.clone()));
        }
        if let Some(m) = &self.in2_quant_mult {
            ctx.set_attr(op, "ppe_in2_quant_mult", Attribute::IntArray(m.clone()));
        }
        ctx.set_attr(
            op,
            "ppe_fp_prelu_alpha",
            Attribute::Float(self.fp_prelu_alpha as f64),
        );
    }
}

/// `computeQuantScale` (ppe_utils.cpp:130-141) — input/output scale
/// ratio; both non-quantized (the substrate's f16/f32 universe) ⇒ 1.0.
fn compute_quant_scale(input_quantized: bool, output_quantized: bool) -> Result<f64, String> {
    if input_quantized || output_quantized {
        // extractScalesAndZeroPoints — quantized ElemType is a recorded
        // substrate gap; the branch is unreachable on f16/f32 corpus IR.
        return Err(
            "computeQuantScale on quantized types not translated (no quantized ElemType)".into(),
        );
    }
    Ok(1.0)
}

/// `PpeFactory::retrieveEltwisePPEAttribute`
/// (NPU37XX/dialect/VPU/impl/ppe_factory.cpp) — the Add path: both
/// inputs non-quantized ⇒ `quantScale = {computeQuantScale(nullptr,
/// out)}`; the quantized EltwiseQuantizationApproximation branch is a
/// loud gap (no quantized types on this substrate).
fn retrieve_eltwise_ppe_attribute(
    ctx: &IrContext,
    op: OpId,
    builder: PpeIntAttr,
) -> Result<PpeIntAttr, String> {
    let od = ctx.op(op);
    let input_val1_quantized = is_quantized_elem(ctx.value(od.operands[0]).ty.elem_type);
    let input_val2_quantized = is_quantized_elem(ctx.value(od.operands[1]).ty.elem_type);
    if input_val1_quantized != input_val2_quantized {
        return Err("Not supporting mixed precision on the inputs of eltwise!".into());
    }
    let mut builder = builder;
    // :397-403 — an Add implementing LayerWithPostOp takes its builder
    // from retrieveNonEltwisePPEAttribute (the post-op callback path);
    // the substrate Add carries a post_op attr only when the registered
    // producer set attached one (fuse-activation-ops).
    if let Some(_post_op) = crate::vpux::dialect::ie::PostOpAttr::get(ctx, op) {
        builder = retrieve_non_eltwise_ppe_attribute(ctx, op, builder)?;
    } else {
        // layerWithPostOp == nullptr on the substrate IE ops (no post_op
        // attr is ever built by the importer) — the post-op/clamp
        // callbacks (callback<IE::ReluAttr>/callback<IE::LeakyReluAttr>,
        // :199-261) are unreachable; a clamp attr is a loud gap.
        if ctx.get_attr(op, "clamp").is_some() {
            return Err(
                "PPE clamp attr present — the post-op PPE callbacks are not translated".into(),
            );
        }
    }
    let out_quantized = is_quantized_elem(ctx.value(od.results[0]).ty.elem_type);
    if !input_val1_quantized {
        if input_val2_quantized {
            return Err(
                "Currently not supporting both quantized and non-quantized inputs on the same op"
                    .into(),
            );
        }
        // :394-397
        builder.quant_scale = Some(vec![compute_quant_scale(false, out_quantized)?]);
        return Ok(builder);
    }
    Err("EltwiseQuantizationApproximation not translated (quantized eltwise PPE)".into())
}

/// `PpeFactory::callback<IE::ReluAttr>` (NPU37XX/dialect/VPU/impl/
/// ppe_factory.cpp:199-215) — the non-quantized arm: `builder.mode =
/// PPEMode::LRELU` (the clampLow/clampHigh storage clamping is the
/// quantized-type arm — unreachable on this substrate).
/// `configureAttrForAvgPool` + `calculateFpPReluAlpha` (:95-133): the
/// avg-pool kernel scale rides NewWeightsTableTensors' constScale on
/// non-quantized types and the mixed-precision alpha rescale needs
/// quant types — neither applies (documented in the default builder's
/// path below).
fn post_op_callback_relu(builder: PpeIntAttr) -> Result<PpeIntAttr, String> {
    let mut builder = builder;
    builder.mode = PpeMode::Lrelu;
    Ok(builder)
}

/// `PpeFactory::callback<IE::LeakyReluAttr>` (:217-244) — LOUD: the
/// lReluMult/lReluShift fields need `PReLUApproximation`
/// (utils/quantization.cpp:680-696, the fixed-point slope
/// approximation); no LeakyRelu post-op exists on the corpus.
fn post_op_callback_leaky_relu(_slope: f64) -> Result<PpeIntAttr, String> {
    Err(
        "PPE callback<IE::LeakyReluAttr>: PReLUApproximation (utils/quantization.cpp:680-696) \
         is not translated — no LeakyRelu post-op exists on the corpus"
            .into(),
    )
}

/// `PpeFactory::retrieveNonEltwisePPEAttribute` (:263-301) — the
/// post-op dispatch (the arch37xx LayerWithPostOpModel's products on
/// 40XX). No post-op, no clamp, non-quantized output ⇒ the default
/// builder (the quantized clampLow/clampHigh branch is unreachable on
/// this substrate).
fn retrieve_non_eltwise_ppe_attribute(
    ctx: &IrContext,
    op: OpId,
    mut builder: PpeIntAttr,
) -> Result<PpeIntAttr, String> {
    // layerWithPostOpIfc.getPostOp() — the substrate's PostOpAttr form
    // (dialect/ie.rs); ops outside the LayerWithPostOp set carry no
    // post_op attr by construction (the pass only sets it on the
    // registered producers).
    if let Some(post_op) = crate::vpux::dialect::ie::PostOpAttr::get(ctx, op) {
        builder = match post_op {
            crate::vpux::dialect::ie::PostOpAttr::Relu => post_op_callback_relu(builder)?,
            crate::vpux::dialect::ie::PostOpAttr::LeakyRelu { negative_slope } => {
                post_op_callback_leaky_relu(negative_slope)?
            }
            other => {
                return Err(format!(
                    "Received unknown PPE post-op: {} (the arch37xx isSupportedHWPostOp model \
                     only admits Relu/LeakyRelu — the pass declines the rest)",
                    other.print_form()
                ))
            }
        };
        return Ok(builder);
    }
    if ctx.get_attr(op, "clamp").is_some() {
        return Err(
            "PPE clamp attr present — the clamp-fusion PPE path (calcClampIntersection, \
             ppe_factory.cpp:274-296) is not translated; no IE.Clamp exists on the corpus"
                .into(),
        );
    }
    if is_quantized_elem(ctx.value(ctx.op(op).results[0]).ty.elem_type) {
        return Err("quantized-output PPE clamping not translated (no quantized ElemType)".into());
    }
    // configureAttrForAvgPool (ppe_factory.cpp:70-93) — MILE-47: the
    // IE.AvgPool kernel-scale path. For a NON-QUANTIZED pool,
    // `builder.quantScale = {computeAvgPoolQuantScale(nullptr, out,
    // kernel) * staticScale}` — the avgFactor (1 / prod(kernel)) times
    // the FuseScale-folded static_scale. The earlier corpus-era
    // judgment ("the kernel scale rides NewWeightsTableTensors'
    // constScale instead") misread the arm: getScaleAndBias's
    // constScale path (convert_IE_to_VPU_NCE.cpp:734-757) is
    // new-format-only AND per-axis-gated — the f16 pools take the
    // early return at :711-713 and the ONLY scale the golden's pool
    // records carry IS this quantScale (the DeepSeek decompression
    // chains: [6,1] -> 1/6, [2,1]{static 12.0} -> 6.0 — the 224-record
    // PPE class of the ds45/ds46 ledger). calculateFpPReluAlpha
    // (:95-133) needs quant types — unreachable here (loud below if
    // ever reached).
    configure_attr_for_avg_pool(ctx, op, &mut builder)?;
    let _ = &mut builder;
    Ok(builder)
}

/// `PpeFactory::configureAttrForAvgPool` (NPU37XX/dialect/VPU/impl/
/// ppe_factory.cpp:70-93).
fn configure_attr_for_avg_pool(
    ctx: &IrContext,
    op: OpId,
    builder: &mut PpeIntAttr,
) -> Result<(), String> {
    if ctx.op(op).name != OpName::new("IE", "AvgPool") {
        return Ok(());
    }
    // parseIntArrayAttr<IE.AvgPoolOp::getKernelSizeAttr> — both the
    // convert-reduce-to-pooling spelling ("kernel") and the .td pretty
    // form ("kernel_size") appear on the substrate
    let mut kernel = ctx
        .get_attr(op, "kernel_size")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    if kernel.is_empty() {
        kernel = ctx
            .get_attr(op, "kernel")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
    }
    if kernel.is_empty() {
        return Err("IE.AvgPool without a kernel attr in the PPE retrieval".into());
    }
    let static_scale = match ctx.get_attr(op, "static_scale") {
        Some(Attribute::Float(f)) => *f,
        Some(other) => return Err(format!("static_scale attr of unexpected form: {other:?}")),
        None => 1.0,
    };
    let input_quantized = is_quantized_elem(ctx.value(ctx.op(op).operands[0]).ty.elem_type);
    // computeAvgPoolQuantScale (ppe_utils.cpp:203-210): avgFactor =
    // 1 / prod(kernel), times computeQuantScale (1.0 non-quantized)
    let mut factor = 1.0f64;
    for &k in &kernel {
        factor /= k as f64;
    }
    let scale = compute_quant_scale(input_quantized, false)? * factor * static_scale;
    if input_quantized {
        // the QuantizationApproximation arm (:87-92) — quant types are
        // a recorded substrate gap
        return Err(
            "configureAttrForAvgPool: QuantizationApproximation (the quantized pool PPE) \
             is not translated (no quantized ElemType)"
                .into(),
        );
    }
    builder.quant_scale = Some(vec![scale]);
    Ok(())
}

/// `PpeFactory::applyStaticScale` (:53-70) — Convolution/Add carry an
/// optional static_scale FloatAttr folded into quantScale. MILE-47: the
/// dyn_cast set is Conv/Add ONLY (:53-58) — the AvgPool's staticScale
/// is already inside configureAttrForAvgPool's product, and an
/// ungated multiply would double-count it.
fn apply_static_scale(ctx: &IrContext, op: OpId, builder: &mut PpeIntAttr) -> Result<(), String> {
    let name = ctx.op(op).name.to_string();
    if name != "IE.Convolution" && name != "IE.Add" {
        return Ok(());
    }
    let static_scale = match ctx.get_attr(op, "static_scale") {
        Some(Attribute::Float(f)) => *f,
        Some(_) => return Err("static_scale attr of unexpected form".into()),
        None => 1.0,
    };
    if static_scale == 1.0 {
        return Ok(());
    }
    match &mut builder.quant_scale {
        None => builder.quant_scale = Some(vec![static_scale]),
        Some(scales) => {
            for s in scales.iter_mut() {
                *s *= static_scale;
            }
        }
    }
    Ok(())
}

/// `retrievePermuteQuantizePPEAttribute` (NPU37XX/dialect/VPU/impl/
/// ppe_factory.cpp:292-333) — the PermuteQuantize PPE form. The
/// case-1 arm (input NOT quantized — ALWAYS on this substrate, whose
/// ElemType universe carries no quant::QuantizedType): the NCEPermute
/// only permutes and converts to an AddOp downstream, so its scale is
/// HALVED — quantScale = fpPReluAlpha = computeQuantScale(nullptr,
/// outputElemType) / 2.0. The clamp arm (:300-303) needs a quantized
/// OUTPUT type and the case-2 arm (:316-332) a quantized INPUT — both
/// unreachable here, case-2 kept loud (the EltwiseQuantizationApprox-
/// imation is its own recorded substrate gap).
fn retrieve_permute_quantize_ppe_attribute(
    ctx: &IrContext,
    op: OpId,
    mut builder: PpeIntAttr,
) -> Result<PpeIntAttr, String> {
    let input_quantized = is_quantized_elem(ctx.value(ctx.op(op).operands[0]).ty.elem_type);
    let output_quantized = is_quantized_elem(ctx.value(ctx.op(op).results[0]).ty.elem_type);
    // :300-303 — the quantized-output clamp bounds (never fires here)
    if output_quantized {
        return Err(
            "retrievePermuteQuantizePPEAttribute: the quantized-output clamp arm (:300-303) \
             is not translated (no quantized ElemType)"
                .into(),
        );
    }
    // :307-313 — the halved-scale arm (the plugin's own prefill shape
    // is its first carrier: the 21 IE.PermuteQuantize products of
    // IE.convert-reorder-to-permute-quantize)
    if !input_quantized {
        let scale = compute_quant_scale(false, output_quantized)? / 2.0;
        builder.quant_scale = Some(vec![scale]);
        builder.fp_prelu_alpha = scale as f32;
        return Ok(builder);
    }
    Err(
        "retrievePermuteQuantizePPEAttribute: the quantized-input arm (:316-332, \
         EltwiseQuantizationApproximation 1.0/1.0/2.0) is not translated (no quantized \
         ElemType on this substrate)"
            .into(),
    )
}

/// `PpeFactory::retrievePPEAttribute` (:379-390) — the dispatch the
/// ConvertIEToVPUNCE patterns call (`VPU::getPpeConfig(ctx).
/// retrievePPEAttribute(origOp)`).
pub fn retrieve_ppe_attribute(ctx: &IrContext, op: OpId) -> Result<PpeIntAttr, String> {
    let name = ctx.op(op).name.to_string();
    let mut builder = PpeIntAttr::default();
    if name == "IE.PermuteQuantize" {
        builder = retrieve_permute_quantize_ppe_attribute(ctx, op, builder)?;
    } else if is_eltwise_op(&name) {
        builder = retrieve_eltwise_ppe_attribute(ctx, op, builder)?;
    } else {
        builder = retrieve_non_eltwise_ppe_attribute(ctx, op, builder)?;
    }
    apply_static_scale(ctx, op, &mut builder)?;
    Ok(builder)
}

/// `IE::EltwiseOp` trait — Add/Subtract/Multiply (ops/eltwise.td). The
/// strategy converts Add only.
fn is_eltwise_op(name: &str) -> bool {
    matches!(name, "IE.Add" | "IE.Subtract" | "IE.Multiply")
}

fn is_quantized_elem(_e: crate::vpux::ir::types::ElemType) -> bool {
    // The substrate ElemType universe has no quant::QuantizedType member —
    // every type answers false, making the quantized PPE branches
    // unreachable rather than silently wrong.
    false
}

/// `IE::arch37xx::MPEEngineInfoOpModel::getMPEEngineWithZP`
/// (NPU37XX/dialect/IE/utils/mpe_engine_info_utils.hpp:19-33) — every
/// IE op the strategy converts implements the interface on 40XX
/// (registerMPEEngineInfoOpInterfaces, NPU40XX/interfaces_registry.cpp:34)
/// and the 37xx model answers MPEEngine37XXAttr{SCL, weightZp,
/// activationZp}. The ZPs are per-tensor quant zero-points — null on
/// non-quantized (f16) types. Substrate form: the "mpe_engine" attr.
pub fn set_mpe_engine_attr(ctx: &mut IrContext, op: OpId) {
    // getPerTensorZeroPointAttr — null unless the operand type is a
    // per-tensor UniformQuantizedType (no quantized ElemType here).
    ctx.set_attr(
        op,
        "mpe_engine",
        Attribute::Opaque("MPEEngine37XX<SCL>".to_string()),
    );
}

// ---------------------------------------------------------------------------
// The NCE op builders — VPU::XOp::create at the conversion's insertion
// point. Each mirrors the .td operand list (dpu.td): the optional
// operands the pattern passes null are omitted (the substrate's
// AttrSizedOperandSegments convention: only present operands are built).
// ---------------------------------------------------------------------------

fn create_nce_op(
    ctx: &mut IrContext,
    name: OpName,
    operands: Vec<ValueId>,
    result_tys: Vec<NdType>,
    loc: &str,
    pos: InsertPos,
) -> OpId {
    create_op_at(ctx, name, operands, result_tys, Some(loc.to_string()), pos)
}

/// dpu.td:812 VPU_NCEEltwiseOp — EltwiseToNCE's target
/// (convert_IE_to_VPU_NCE.hpp:214-220).
pub fn create_nce_eltwise(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input1: ValueId,
    input2: ValueId,
    weight_table_scale: Option<ValueId>,
    weight_table_bias: Option<ValueId>,
    eltwise_type: EltwiseType,
    ppe: &PpeIntAttr,
    result_ty: NdType,
) -> OpId {
    let mut operands = vec![input1, input2];
    if let Some(s) = weight_table_scale {
        operands.push(s);
    }
    if let Some(b) = weight_table_bias {
        operands.push(b);
    }
    let op = create_nce_op(ctx, NCE_ELTWISE(), operands, vec![result_ty], loc, pos);
    ctx.set_attr(
        op,
        "op_type",
        Attribute::Int {
            value: eltwise_type as i64,
            width: 64,
        },
    );
    ppe.set_on(ctx, op);
    set_mpe_engine_attr(ctx, op);
    op
}

/// dpu.td:137 VPU_NCEConvolutionOp — ConvToNCE's target
/// (convert_IE_to_VPU_NCE.cpp:307-317).
#[allow(clippy::too_many_arguments)]
pub fn create_nce_convolution(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input: ValueId,
    filter: ValueId,
    weights_table: Option<ValueId>,
    weight_table_scale: Option<ValueId>,
    weight_table_bias: Option<ValueId>,
    weight_zero_points: Option<ValueId>,
    strides: Vec<i64>,
    pad: Vec<i64>,
    raw_filter_shape: Vec<i64>,
    ppe: &PpeIntAttr,
    result_ty: NdType,
) -> OpId {
    let mut operands = vec![input, filter];
    for o in [
        weights_table,
        weight_table_scale,
        weight_table_bias,
        weight_zero_points,
    ] {
        if let Some(v) = o {
            operands.push(v);
        }
    }
    let op = create_nce_op(ctx, NCE_CONVOLUTION(), operands, vec![result_ty], loc, pos);
    ctx.set_attr(op, "strides", Attribute::IntArray(strides));
    ctx.set_attr(op, "pad", Attribute::IntArray(pad));
    ctx.set_attr(
        op,
        "static_raw_filter_shape",
        Attribute::IntArray(raw_filter_shape),
    );
    ppe.set_on(ctx, op);
    set_mpe_engine_attr(ctx, op);
    op
}

/// dpu.td:430 VPU_NCEDepthConvolutionOp — DepthConvToNCE's target
/// (convert_IE_to_VPU_NCE.cpp:601-616: NCEDepthConvolutionOp::create
/// with the null reduce-xy / multi-cluster / s2dd2s extras — the same
/// operand/attr surface as NCE.Convolution, the depthwise table riding
/// the weightsTable slot on the legacy format).
#[allow(clippy::too_many_arguments)]
pub fn create_nce_depth_convolution(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input: ValueId,
    filter: ValueId,
    weights_table: Option<ValueId>,
    strides: Vec<i64>,
    pad: Vec<i64>,
    raw_filter_shape: Vec<i64>,
    ppe: &PpeIntAttr,
    result_ty: NdType,
) -> OpId {
    let mut operands = vec![input, filter];
    if let Some(v) = weights_table {
        operands.push(v);
    }
    let op = create_nce_op(
        ctx,
        crate::vpux::dialect::vpu::ops::NCE_DEPTH_CONVOLUTION(),
        operands,
        vec![result_ty],
        loc,
        pos,
    );
    ctx.set_attr(op, "strides", Attribute::IntArray(strides));
    ctx.set_attr(op, "pad", Attribute::IntArray(pad));
    ctx.set_attr(
        op,
        "static_raw_filter_shape",
        Attribute::IntArray(raw_filter_shape),
    );
    ppe.set_on(ctx, op);
    set_mpe_engine_attr(ctx, op);
    op
}

/// dpu.td NPU_NCECompressConvolutionOp (the compressed-channel conv —
/// ConvToNCE's isCompressConvSupported branch, :233-241).
#[allow(clippy::too_many_arguments)]
pub fn create_nce_compress_convolution(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input: ValueId,
    filter: ValueId,
    weights_table: Option<ValueId>,
    strides: Vec<i64>,
    pad: Vec<i64>,
    raw_filter_shape: Vec<i64>,
    cm_sp_pattern: i64,
    ppe: &PpeIntAttr,
    result_ty: NdType,
) -> OpId {
    let mut operands = vec![input, filter];
    if let Some(v) = weights_table {
        operands.push(v);
    }
    let op = create_nce_op(
        ctx,
        NCE_COMPRESS_CONVOLUTION(),
        operands,
        vec![result_ty],
        loc,
        pos,
    );
    ctx.set_attr(op, "strides", Attribute::IntArray(strides));
    ctx.set_attr(op, "pad", Attribute::IntArray(pad));
    ctx.set_attr(
        op,
        "static_raw_filter_shape",
        Attribute::IntArray(raw_filter_shape),
    );
    ctx.set_attr(
        op,
        "cm_sp_pattern",
        Attribute::Int {
            value: cm_sp_pattern,
            width: 64,
        },
    );
    ppe.set_on(ctx, op);
    set_mpe_engine_attr(ctx, op);
    op
}

/// dpu.td:266 VPU_NCEMatMulOp — MatMulToNCE's target (:479-484).
#[allow(clippy::too_many_arguments)]
pub fn create_nce_matmul(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input: ValueId,
    weights: ValueId,
    weights_table: Option<ValueId>,
    weight_table_scale: Option<ValueId>,
    weight_table_bias: Option<ValueId>,
    weight_zero_points: Option<ValueId>,
    strides: Vec<i64>,
    pad: Vec<i64>,
    raw_filter_shape: Vec<i64>,
    ppe: &PpeIntAttr,
    result_ty: NdType,
) -> OpId {
    let mut operands = vec![input, weights];
    for o in [
        weights_table,
        weight_table_scale,
        weight_table_bias,
        weight_zero_points,
    ] {
        if let Some(v) = o {
            operands.push(v);
        }
    }
    let op = create_nce_op(ctx, NCE_MATMUL(), operands, vec![result_ty], loc, pos);
    ctx.set_attr(op, "strides", Attribute::IntArray(strides));
    ctx.set_attr(op, "pad", Attribute::IntArray(pad));
    ctx.set_attr(
        op,
        "static_raw_filter_shape",
        Attribute::IntArray(raw_filter_shape),
    );
    ppe.set_on(ctx, op);
    set_mpe_engine_attr(ctx, op);
    op
}

/// dpu.td:623 VPU_NCEMaxPoolOp — MaxPoolToNCE's target (:678-684).
#[allow(clippy::too_many_arguments)]
pub fn create_nce_max_pool(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input: ValueId,
    weight_table_scale: Option<ValueId>,
    weight_table_bias: Option<ValueId>,
    kernel: Vec<i64>,
    strides: Vec<i64>,
    pad: Vec<i64>,
    ppe: &PpeIntAttr,
    result_ty: NdType,
) -> OpId {
    let mut operands = vec![input];
    for o in [weight_table_scale, weight_table_bias] {
        if let Some(v) = o {
            operands.push(v);
        }
    }
    let op = create_nce_op(ctx, NCE_MAX_POOL(), operands, vec![result_ty], loc, pos);
    ctx.set_attr(op, "kernel_size", Attribute::IntArray(kernel));
    ctx.set_attr(op, "strides", Attribute::IntArray(strides));
    ctx.set_attr(op, "pad", Attribute::IntArray(pad));
    ppe.set_on(ctx, op);
    set_mpe_engine_attr(ctx, op);
    op
}

/// dpu.td:733 VPU_NCEAveragePoolOp — AveragePoolToNCE's target (:785-788).
#[allow(clippy::too_many_arguments)]
pub fn create_nce_average_pool(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input: ValueId,
    weight_table_scale: Option<ValueId>,
    weight_table_bias: Option<ValueId>,
    kernel: Vec<i64>,
    strides: Vec<i64>,
    pad: Vec<i64>,
    ppe: &PpeIntAttr,
    result_ty: NdType,
) -> OpId {
    let mut operands = vec![input];
    for o in [weight_table_scale, weight_table_bias] {
        if let Some(v) = o {
            operands.push(v);
        }
    }
    let op = create_nce_op(ctx, NCE_AVERAGE_POOL(), operands, vec![result_ty], loc, pos);
    ctx.set_attr(op, "kernel_size", Attribute::IntArray(kernel));
    ctx.set_attr(op, "strides", Attribute::IntArray(strides));
    ctx.set_attr(op, "pad", Attribute::IntArray(pad));
    ppe.set_on(ctx, op);
    set_mpe_engine_attr(ctx, op);
    op
}

/// dpu.td:976 VPU_NCEPermuteOp — PermuteQuantizeToNCEPermute's target
/// (:816-819).
pub fn create_nce_permute(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input: ValueId,
    expanded_channels: i64,
    dst_elem_type: crate::vpux::ir::types::ElemType,
    dst_order: crate::vpux::ir::types::DimsOrder,
    ppe: &PpeIntAttr,
    result_ty: NdType,
) -> OpId {
    let op = create_nce_op(ctx, NCE_PERMUTE(), vec![input], vec![result_ty], loc, pos);
    ctx.set_attr(
        op,
        "expanded_channels",
        Attribute::Int {
            value: expanded_channels,
            width: 64,
        },
    );
    ctx.set_attr(
        op,
        "dst_elem_type",
        Attribute::Str(format!("{dst_elem_type:?}")),
    );
    ctx.set_attr(
        op,
        "dst_order",
        Attribute::Opaque(dst_order.canonical_name().to_string()),
    );
    ppe.set_on(ctx, op);
    set_mpe_engine_attr(ctx, op);
    op
}
