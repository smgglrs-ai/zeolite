//! ConvertIEToVPUNCE — conversion/passes/IE2VPU/
//! convert_IE_to_VPU_NCE.cpp (879 l) + the arch37xx strategy
//! (NPU37XX/conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp:24-86,
//! the strategy NPU40XX registers —
//! NPU40XX/dialect/VPU/strategies_initializer.cpp:126-129), 1:1.
//!
//! # The pass shape
//!
//! `safeRunOnFunc` (:850-870): a PARTIAL conversion — the target
//! legalizes the const/IE/VPU/linalg/math dialects outright and marks
//! the seven strategy ops dynamically legal (legal = NOT
//! NCE-convertible); the pattern set converts exactly the illegal ones.
//! Everything the NCE form does not support stays IE-legal and falls
//! through to ConvertLayers2VPU — THE reference's HW/SW fallback
//! mechanism, now executable on the substrate.
//!
//! # The golden-config resolutions (cited per use)
//!
//! - `useNewWeightTableFormat = false`
//!   (NPU40XX/strategies_initializer.cpp:117-119): the LEGACY KG weight
//!   table (one int32 [OC,1,1,4] tensor); NewWeightsTableTensors
//!   resolves to all-null scale/bias/zp tensors
//!   (const_utils.cpp:173-176 leaves the vectors empty; :207-223 skips
//!   every table).
//! - `NCEInvariant::supportsHWWeightSetPacking = false` for every arch
//!   (nce_invariant.cpp:150-152): ConvToNCE's `maybeAlignedFilter` is
//!   ALWAYS `alignConvWeightsTensor(...)` (convert_IE_to_VPU_NCE.cpp:
//!   143-146).
//! - weights-table reuse DISABLED (WeightsTableReuseMode is set only by
//!   the NPU50XX dynamic-quantization setup,
//!   NPU50XX/dialect_pipeline_strategy.cpp:42-45): MatMulToNCE's
//!   wtGroups = filterShape[G] (:435-436).
//!
//! # Corpus outcome (derived, gate-pinned)
//!
//! - **zdec2**: the 4 residual Adds ([1,1,8,128] NHWC, 128 channels)
//!   are NCE-convertible → VPU.NCE.Eltwise (the only corpus fire — the
//!   success signal that flips the DefaultHW no-op proofs).
//! - **mnist-12**: NOTHING converts — the convs' input channels (1, 8)
//!   are misaligned to 16 (the NHWC AlignedChannels rule), their 5x5
//!   kernels cannot be width-padded (adjust_layouts_utils.cpp:274-279),
//!   NCE.CompressConvolution demands IC == 4, the Adds broadcast (2) or
//!   misalign (10 ch), and the MatMul's C=1 ≠ filter IC=256. The
//!   reference blobs carry mnist/zdec2 DPU tasks (5/23 — the
//!   task.dpu.invariant sections of the goldens), i.e. the REFERENCE's
//!   pre-conversion IR differs from the substrate's (the recorded
//!   IE-tail residual: fuse-add-to-conv-bias, the MemPermute
//!   positioning/processing tail, the 2nd propagate-affine-reshape) —
//!   documented in docs/vpux-wave7-nce-report.md, not papered over.
//! - **zattn-m4/-rope/-gqa-rot**: the MatMuls' input C ≠ filter IC (the
//!   no-broadcast gate, nce_matmul.cpp:187-193) → SW; gqa-rot's Add is
//!   broadcast-shaped.

use crate::vpux::dialect::vpu::is_supported as vpu_is;
use crate::vpux::dialect::vpu::nce::{self, EltwiseType, PpeIntAttr};
use crate::vpux::dialect::vpu::nce_sparsity as wt;
use crate::vpux::ir::types::{DimsOrder, NdType};
use crate::vpux::ir::{Attribute, InsertPos, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, TypeConverter,
};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const IE_MATMUL: fn() -> OpName = || OpName::new("IE", "MatMul");
const IE_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "Convolution");
const IE_GROUP_CONVOLUTION: fn() -> OpName = || OpName::new("IE", "GroupConvolution");
const IE_MAX_POOL: fn() -> OpName = || OpName::new("IE", "MaxPool8");
const IE_AVG_POOL: fn() -> OpName = || OpName::new("IE", "AvgPool");
const IE_ADD: fn() -> OpName = || OpName::new("IE", "Add");
const IE_PERMUTE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "PermuteQuantize");

fn int_array(ctx: &crate::vpux::ir::IrContext, op: crate::vpux::ir::OpId, key: &str) -> Vec<i64> {
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default()
}

/// The const-content f64 read (Const::ContentAttr::fold +
/// getValues<float>) — f16/f32 windows only; anything else is loud.
fn read_const_f64s(
    ctx: &crate::vpux::ir::IrContext,
    v: ValueId,
) -> Result<Option<Vec<f64>>, String> {
    let Some(def) = ctx.defining_op(v) else {
        return Ok(None);
    };
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return Ok(None);
    }
    let ty = ctx.value(v).ty.clone();
    let Some(bytes) = crate::vpux::dialect::ie::const_payload_bytes(ctx, def) else {
        return Ok(None);
    };
    let n = ty.shape.raw().iter().product::<i64>() as usize;
    // getBiasFunc's `bias.fold().getValues<float>`
    // (dialect/VPU/utils/nce_sparsity.cpp:43+88): the values convert
    // from the STORAGE element — a folded-cast const (the f32 bytes
    // re-typed f16 by CastElemTypeAttr::moveBuffer) reads at its FULL
    // source precision here (the golden mnist's KG word-3 bias words
    // carry the un-rounded f32 bits).
    let elem = crate::vpux::dialect::ie::storage_elem_of(ctx, def).unwrap_or(ty.elem_type);
    let width = elem.bit_width() as usize;
    if bytes.len() < n * (width / 8) {
        return Err(format!(
            "const window {} smaller than its shape demands ({n} x {width} bits)",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(n);
    match elem {
        crate::vpux::ir::types::ElemType::F16 => {
            for i in 0..n {
                let b = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                out.push(f16_bits_to_f32(b) as f64);
            }
        }
        crate::vpux::ir::types::ElemType::F32 => {
            for i in 0..n {
                let b = u32::from_le_bytes([
                    bytes[4 * i],
                    bytes[4 * i + 1],
                    bytes[4 * i + 2],
                    bytes[4 * i + 3],
                ]);
                out.push(f32::from_bits(b) as f64);
            }
        }
        _ => {
            return Err(format!(
                "bias content read for elem type {elem:?} not translated (quantized/int bias)"
            ))
        }
    }
    Ok(Some(out))
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        0 => {
            if frac == 0 {
                sign << 31
            } else {
                // subnormal
                let mut e: i32 = -1;
                let mut f = frac as i32;
                while f & 0x400 == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x3ff;
                (sign << 31) | (((127 - 15 + 1 + e) as u32) << 23) | ((f as u32) << 13)
            }
        }
        0x1f => (sign << 31) | (0xff << 23) | (frac << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

// ---------------------------------------------------------------------------
// The strategy targets (convert_IE_to_VPU_NCE_strategy.cpp:24-73)
// ---------------------------------------------------------------------------

/// The legality closures. The substrate LegalityFn answers bool; an
/// untranslatable branch answers `illegal` so the driver routes the op
/// to its pattern, which RE-DERIVES the same check and fails the pass
/// loudly with the op named (each pattern's head check) — an error can
/// never silently legalize or silently convert.
struct StrategyTargets;

impl StrategyTargets {
    fn add_targets(&self, target: &mut ConversionTarget, ctx: &crate::vpux::ir::IrContext) {
        // The dialects the target legalizes outright (:25-29).
        for d in ["const", "IE", "VPU", "linalg", "math"] {
            target.add_legal_dialect(d);
        }
        // :31-37 — IE.MatMul legal = !NCE.MatMul-supported ||
        // VPU.MatMulOp::isSupported (the specialized-Shave escape; the
        // config set is empty on NPU40XX so that leg is always false —
        // matmul.cpp:119-127, translated in is_supported).
        target.add_dynamic_op(
            IE_MATMUL(),
            Box::new(|c, op, _| {
                let nce_ok = vpu_is::nce_matmul_is_supported_ie(c, op, 1, false);
                let matmul_sw = vpu_is::matmul_op_is_supported(c, op);
                match nce_ok {
                    Ok(b) => !b || matmul_sw,
                    Err(e) => {
                        // funneled through the pattern's loud path
                        let _ = e;
                        false
                    }
                }
            }),
        );
        // :39-43 — IE.Convolution
        target.add_dynamic_op(
            IE_CONVOLUTION(),
            Box::new(|c, op, _| {
                let conv = vpu_is::nce_convolution_is_supported_ie(c, op, true, true);
                let compress = vpu_is::nce_compress_convolution_is_supported_ie(c, op, true, true);
                match (conv, compress) {
                    (Ok(a), Ok(b)) => !a && !b,
                    _ => false,
                }
            }),
        );
        // :44-51 — IE.GroupConvolution (dilated convs stay legal)
        target.add_dynamic_op(
            IE_GROUP_CONVOLUTION(),
            Box::new(|c, op, _| {
                if vpu_is::is_dilated_group_conv_pub(c, op) {
                    return true;
                }
                match vpu_is::nce_depth_convolution_is_supported_ie(c, op, true, true) {
                    Ok(b) => !b,
                    Err(_) => false,
                }
            }),
        );
        // :52-59 — the pools (the IE.MaxPool root = the reference's
        // IE::MaxPoolOp; the MaxPool8 twin = the substrate importer's
        // legacy name — see MaxPoolToNCE's registration)
        target.add_dynamic_op(
            IE_MAX_POOL(),
            Box::new(
                |c, op, _| match vpu_is::nce_max_pool_is_supported_ie(c, op, true, true) {
                    Ok(b) => !b,
                    Err(_) => false,
                },
            ),
        );
        // GQA2 RECONCILE: the plain IE.MaxPool root (the reference's
        // own addDynamicallyLegalOp<IE::MaxPoolOp> — the ConvertMemPer
        // muteToOp products on gqa-rot)
        target.add_dynamic_op(
            OpName::new("IE", "MaxPool"),
            Box::new(
                |c, op, _| match vpu_is::nce_max_pool_is_supported_ie(c, op, true, true) {
                    Ok(b) => !b,
                    Err(_) => false,
                },
            ),
        );
        target.add_dynamic_op(
            OpName::new("IE", "MaxPool"),
            Box::new(
                |c, op, _| match vpu_is::nce_max_pool_is_supported_ie(c, op, true, true) {
                    Ok(b) => !b,
                    Err(_) => false,
                },
            ),
        );
        target.add_dynamic_op(
            IE_AVG_POOL(),
            Box::new(|c, op, _| {
                match vpu_is::nce_average_pool_is_supported_ie(c, op, true, true) {
                    Ok(b) => !b,
                    Err(_) => false,
                }
            }),
        );
        // :61-64 — IE.PermuteQuantize
        target.add_dynamic_op(
            IE_PERMUTE_QUANTIZE(),
            Box::new(
                |c, op, _| match vpu_is::nce_permute_is_supported_ie(c, op, true, true) {
                    Ok(b) => !b,
                    Err(_) => false,
                },
            ),
        );
        // :66-72 — IE.Add (allowDifferentScales/Zp = true)
        target.add_dynamic_op(
            IE_ADD(),
            Box::new(|c, op, _| {
                match vpu_is::nce_eltwise_is_supported_ie(c, op, true, true, true, true) {
                    Ok(b) => !b,
                    Err(_) => false,
                }
            }),
        );
        let _ = ctx;
    }
}

// ---------------------------------------------------------------------------
// The patterns (strategy addPatterns :75-86 + convert_IE_to_VPU_NCE.cpp)
// ---------------------------------------------------------------------------

/// `origOp.getStaticScaleAttr()` (the WeightsTableParams constScale
/// source at convert_IE_to_VPU_NCE.cpp:220/:655) — the FloatAttr
/// FuseScale's FuseStaticScaleToPpe* patterns leave on the conv.
fn read_static_scale(
    ctx: &crate::vpux::ir::IrContext,
    op: crate::vpux::ir::OpId,
) -> Result<Option<f64>, String> {
    match ctx.get_attr(op, "static_scale") {
        None => Ok(None),
        Some(crate::vpux::ir::Attribute::Float(f)) => Ok(Some(*f)),
        Some(other) => Err(format!("static_scale attr of unexpected form: {other:?}")),
    }
}

/// `ConvToNCE` (convert_IE_to_VPU_NCE.cpp:92-321).
struct ConvToNCE;

impl ConversionPattern for ConvToNCE {
    fn name(&self) -> &'static str {
        "ConvToNCE"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp:92-321"
    }
    fn is_op_conversion_pattern(&self) -> bool {
        false
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_CONVOLUTION())
    }
    fn match_and_rewrite(
        &self,
        op: crate::vpux::ir::OpId,
        rw: &mut ConversionDriver,
    ) -> Result<bool, String> {
        // the head re-derivation (the loud form of the target's legality
        // answer — an untranslatable branch fails HERE with the op named)
        if !vpu_is::nce_convolution_is_supported_ie(rw.ctx, op, true, true)? {
            return Ok(false);
        }
        let operands = rw.remapped_operands(op)?;
        let ctx = &mut *rw.ctx;
        let (input, weights_const_value) = {
            let od = ctx.op(op);
            (od.operands[0], od.operands[1])
        };
        let filter_ty = ctx.value(weights_const_value).ty.clone();
        let filter_shape = filter_ty.shape.raw().to_vec();
        let oc = filter_shape[0];
        // :101-103 — the compress-conv probe (already answered illegal
        // by the target; the branch here re-derives it for the op form).
        let is_compress_conv_supported =
            vpu_is::nce_compress_convolution_is_supported_ie(ctx, op, true, true)?;
        if is_compress_conv_supported {
            // The compressed-channel leg (weights subview + cmSpPattern,
            // :110-140 + :233-241): IC==4 filters only — unreachable on
            // the f16 corpus; loud rather than a stand-in.
            return Err(
                "ConvToNCE compressed-convolution leg (NCE.CompressConvolution + cmSpPattern) \
                 not translated — no corpus path reaches it (IC must be 4)"
                    .into(),
            );
        }
        // :143-146 — supportsHWWeightSetPacking is false on every arch
        // (nce_invariant.cpp:150-152): always align (the remapped
        // filter operand — const filters remap to themselves).
        let maybe_aligned_filter = wt::align_conv_weights_tensor(
            ctx,
            &loc_of(ctx, op),
            operands[1],
            InsertPos::Before(op),
        )?;
        // :154-189 — the bias operand (optional; const content or the
        // new-format runtime-bias leg — legacy format REJECTS a
        // non-constant bias, :159-163).
        let bias_operand = ctx.op(op).operands.get(2).copied();
        let bias_values: Option<Vec<f64>> = match bias_operand {
            Some(bias_v) => {
                let vals = read_const_f64s(ctx, bias_v)?;
                if vals.is_none() {
                    // isNewWeightTableFormat = false ⇒ matchFailed
                    return Ok(false);
                }
                vals
            }
            None => None,
        };
        // :190-191 — the PPE attr.
        let ppe = nce::retrieve_ppe_attribute(ctx, op)?;
        // :204-220 — the adapted output elem type
        // (adaptTypeForPreluAlphaScaling — identity without a prelu
        // post-op; the PPE retrieval above already rejects post-ops).
        let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
        // :220 — origOp.getStaticScaleAttr() threads into the weights
        // table's constScale (the PPE scale word — the gqa qk conv's
        // 1/sqrt(128) query scale that FuseScale folded into
        // static_scale; retrievePPEAttribute folds the SAME value into
        // the op's PPE quantScale independently).
        let const_scale = read_static_scale(ctx, op)?;
        // :218-229 — the legacy weights table (built over the ALIGNED
        // filter — WeightsTableParams' weights is maybeAlignedFilter,
        // convert_IE_to_VPU_NCE.cpp:217).
        let aligned_filter_ty = ctx.value(maybe_aligned_filter).ty.clone();
        let params = wt::WeightsTableParams {
            in_elem: ctx.value(input).ty.elem_type,
            in_quant: ctx.value(input).ty.quant.clone(),
            out_elem: out_ty.elem_type,
            out_quant: out_ty.quant.clone(),
            weights: Some(&aligned_filter_ty),
            bias: bias_values.as_deref(),
            oc,
            const_scale,
        };
        let weights_table_vec = params.create_weights_table_data()?;
        let wt_shape = wt::infer_weights_table_shape(oc);
        let weights_table = wt::create_tensor_from_table_data(
            ctx,
            &loc_of(ctx, op),
            &weights_table_vec,
            &wt_shape,
            InsertPos::Before(op),
        );
        let weights_table_v = ctx.op(weights_table).results[0];
        // :231 — the pad attr.
        let pads_begin = int_array(ctx, op, "pads_begin");
        let pads_end = int_array(ctx, op, "pads_end");
        let mut pad = pads_begin;
        pad.extend(pads_end);
        let strides = int_array(ctx, op, "strides");
        let new = nce::create_nce_convolution(
            ctx,
            InsertPos::Before(op),
            &loc_of(ctx, op),
            operands[0],
            maybe_aligned_filter,
            Some(weights_table_v),
            None,
            None,
            None,
            strides,
            pad,
            filter_shape,
            &ppe,
            out_ty,
        );
        copy_loop_attributes(ctx, op, new);
        let results = ctx.op(new).results.clone();
        rw.replace_op(op, &results);
        Ok(true)
    }
}

/// `copyLoopAttributes` (layers.hpp — the VPU ops carry the IE op's
/// loop-related attrs, e.g. `loop_dimensions`/`loop_iters` for
/// multi-frame graphs; none exist on the corpus but the carry is 1:1).
fn copy_loop_attributes(
    ctx: &mut crate::vpux::ir::IrContext,
    from: crate::vpux::ir::OpId,
    to: crate::vpux::ir::OpId,
) {
    for key in ["loop_dimensions", "loop_iters"] {
        if let Some(a) = ctx.get_attr(from, key).cloned() {
            ctx.set_attr(to, key, a);
        }
    }
}

fn loc_of(ctx: &crate::vpux::ir::IrContext, op: crate::vpux::ir::OpId) -> String {
    ctx.op(op).loc.clone().unwrap_or_default()
}

/// `EltwiseToNCE<IE::AddOp>` (convert_IE_to_VPU_NCE.hpp:148-224) — the
/// corpus fire (zdec2's 4 Adds).
struct EltwiseToNCE;

impl ConversionPattern for EltwiseToNCE {
    fn name(&self) -> &'static str {
        "EltwiseToNCE"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.hpp:148-224"
    }
    fn is_op_conversion_pattern(&self) -> bool {
        false
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_ADD())
    }
    fn match_and_rewrite(
        &self,
        op: crate::vpux::ir::OpId,
        rw: &mut ConversionDriver,
    ) -> Result<bool, String> {
        // the head re-derivation (the loud legality form)
        if !vpu_is::nce_eltwise_is_supported_ie(rw.ctx, op, true, true, true, true)? {
            return Ok(false);
        }
        let operands = rw.remapped_operands(op)?;
        let ctx = &mut *rw.ctx;
        // :153 — the PPE attr.
        let ppe = nce::retrieve_ppe_attribute(ctx, op)?;
        // :162-202 — getScaleAndBias: the per-axis/new-format leg; f16
        // non-per-axis inputs with no scale operand answer {null, null}
        // (the PPE handles the scaling directly).
        if ctx.op(op).operands.len() > 2 {
            // origOp.getScale() != nullptr — the multiply-with-static-scale
            // chain (:186-199). The corpus Adds carry no scale operand;
            // loud rather than a stand-in.
            return Err(
                "EltwiseToNCE scale-operand leg (the MaxPool-producer multiply chain) \
                 not translated — no corpus Add carries a scale operand"
                    .into(),
            );
        }
        let (scale_tensor, bias_tensor) = (None, None);
        let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
        let new = nce::create_nce_eltwise(
            ctx,
            InsertPos::Before(op),
            &loc_of(ctx, op),
            operands[0],
            operands[1],
            scale_tensor,
            bias_tensor,
            EltwiseType::Add,
            &ppe,
            out_ty,
        );
        let results = ctx.op(new).results.clone();
        rw.replace_op(op, &results);
        Ok(true)
    }
}

/// `MatMulToNCE` (convert_IE_to_VPU_NCE.cpp:328-491) — the 4D→5D
/// transpose chains + NCE.MatMul + 5D→4D back.
struct MatMulToNCE;

impl ConversionPattern for MatMulToNCE {
    fn name(&self) -> &'static str {
        "MatMulToNCE"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp:328-491"
    }
    fn is_op_conversion_pattern(&self) -> bool {
        false
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_MATMUL())
    }
    fn match_and_rewrite(
        &self,
        op: crate::vpux::ir::OpId,
        rw: &mut ConversionDriver,
    ) -> Result<bool, String> {
        // :376-379 — the scale / zero-points / bias decline (they would
        // be silently dropped). NO isSupported re-check here: the
        // conversion target's dynamic legality (StrategyTargets) already
        // decided this op converts; the pattern trusts it — the earlier
        // inverted `nce_ok && !matmul_sw` decline here contradicted the
        // target and stranded every convertible MatMul as an
        // explicitly-illegal survivor (the LLM graph's 56).
        if rw.ctx.op(op).operands.len() > 2 {
            return Ok(false);
        }
        let operands = rw.remapped_operands(op)?;
        let ctx = &mut *rw.ctx;
        // :394-397 — transposeInput x2 (GHNWC / GNHWC mem perms; GHNWC
        // has no alias in the reference either — E#129621 — its code is
        // 0x14253 under the [G,N,C,H,W] logical indexing).
        let input1 = transpose_input(ctx, op, operands[0], DimsOrder::from_code(0x14253)?)
            .map_err(|e| format!("MatMulToNCE input1: {e}"))?;
        let input2 = transpose_input(ctx, op, operands[1], DimsOrder::GNHWC)?;
        // :400-460 — the legacy weights table (reuse DISABLED on 40XX —
        // the mode is set only by the NPU50XX dynamic-quantization
        // setup, NPU50XX/dialect_pipeline_strategy.cpp:42-45; wtGroups =
        // filterShape[G]).
        let ppe = nce::retrieve_ppe_attribute(ctx, op)?;
        // inferNCEMatmulOutputType (nce_matmul_utils.cpp:24-25): the
        // output tensor attr comes from INPUT1's type
        // (createTensorAttrFromType(input1Type)) — its order rides.
        let input1_ty = ctx.value(input1).ty.clone();
        let input2_ty = ctx.value(input2).ty.clone();
        let fs = input2_ty.shape.raw().to_vec();
        // DimsGroups5D::Filter: G=0, OC=1, KY=2, KX=3, IC=4
        let (groups, oc5) = (fs[0], fs[1]);
        let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
        let params = wt::WeightsTableParams {
            in_elem: ctx.value(operands[0]).ty.elem_type,
            in_quant: ctx.value(operands[0]).ty.quant.clone(),
            out_elem: out_ty.elem_type,
            out_quant: out_ty.quant.clone(),
            weights: Some(&input2_ty),
            bias: None,
            oc: groups * oc5,
            const_scale: None,
        };
        let weights_table_vec = params.create_weights_table_data()?;
        let wt_shape = wt::infer_5d_weights_table_shape(oc5, groups);
        let weights_table = wt::create_tensor_from_table_data(
            ctx,
            &loc_of(ctx, op),
            &weights_table_vec,
            &wt_shape,
            InsertPos::Before(op),
        );
        let weights_table_v = ctx.op(weights_table).results[0];
        // :462-470 — trivial 1x1 conv pads/strides.
        // :472-484 — inferNCEMatmulOutputType
        // (nce_matmul_utils.cpp:17-26): [G1, G2, OC, W1, H1] over the
        // 5D input shapes.
        let i1 = ctx.value(input1).ty.shape.raw().to_vec();
        let i2 = ctx.value(input2).ty.shape.raw().to_vec();
        let new_output_shape = vec![i1[0], i1[1], i2[1], i1[3], i1[4]];
        let new_output_ty = NdType::new(
            crate::vpux::ir::types::Shape(new_output_shape),
            input1_ty.order,
            out_ty.elem_type,
            out_ty.mem_kind,
        );
        let new = nce::create_nce_matmul(
            ctx,
            InsertPos::Before(op),
            &loc_of(ctx, op),
            input1,
            input2,
            Some(weights_table_v),
            None,
            None,
            None,
            vec![1, 1],
            vec![0, 0, 0, 0],
            fs.clone(),
            &ppe,
            new_output_ty,
        );
        let nce_out = ctx.op(new).results[0];
        // :487 — transposeOutput back to 4D.
        let reshaped_out = transpose_output(ctx, op, nce_out)?;
        rw.replace_op(op, &[reshaped_out]);
        Ok(true)
    }
}

/// `transposeInput` (:328-351) — IE.AffineReshape (the [C,H,W,1,1]
/// reshape) + IE.PermmuteCast (GNHWC dst + memPerm). The dimMapping
/// groups and the reshape index expressions are transcribed literally
/// (DimsGroups5D::Act G=0,N=1,C=2,H=3,W=4; the 4D input indexed
/// N=0,C=1,H=2,W=3).
fn transpose_input(
    ctx: &mut crate::vpux::ir::IrContext,
    anchor: crate::vpux::ir::OpId,
    input: ValueId,
    mem_perm_order: DimsOrder,
) -> Result<ValueId, String> {
    let input_shape = ctx.value(input).ty.shape.raw().to_vec();
    // :335-339 — {{G},{G},{N},{C,H,W}} = [[0],[0],[1],[2,3,4]]
    let dim_mapping: Vec<i64> = vec![0, 0, 1, 2, 3, 4];
    // :341-343 — reshape = {C, H, W, 1, 1}
    let reshape: Vec<i64> = vec![input_shape[1], input_shape[2], input_shape[3], 1, 1];
    let loc = loc_of(ctx, anchor);
    let in_ty = ctx.value(input).ty.clone();
    let reshape_ty = NdType::new(
        crate::vpux::ir::types::Shape(reshape.clone()),
        DimsOrder::from_num_dims(5),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let reshape_op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "AffineReshape"),
        vec![input],
        vec![reshape_ty.clone()],
        Some(format!("{loc}.reshape")),
        InsertPos::Before(anchor),
    );
    ctx.set_attr(reshape_op, "dim_mapping", Attribute::IntArray(dim_mapping));
    ctx.set_attr(reshape_op, "shape_value", Attribute::IntArray(reshape));
    // :348 — PermuteCast to GNHWC with memPerm. IE::PermuteCastOp::create
    // INFERS the result type (inferPermuteReturnTypes: outMem =
    // applyPerm(inMem, memPerm), outShape = dstOrder.toLogicalOrder) —
    // the shape is PERMUTED, not carried (the MILE-21 fix: the cloned
    // form made the marshalling MemPermute's input non-trivial, so the
    // reference's LowerIE2VPU canonicalizer folded all 56 marshalling
    // MPs to PermuteCasts while ours declined them).
    let permute_ty =
        crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_result_type(
            &reshape_ty,
            &DimsOrder::GNHWC,
            &mem_perm_order,
        );
    let permute_op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "PermuteCast"),
        vec![ctx.op(reshape_op).results[0]],
        vec![permute_ty.clone()],
        Some(format!("{loc}.mem_permute")),
        InsertPos::Before(anchor),
    );
    ctx.set_attr(
        permute_op,
        "dst_order",
        Attribute::Opaque("GNHWC".to_string()),
    );
    ctx.set_attr(
        permute_op,
        "mem_perm",
        Attribute::Opaque(mem_perm_order.canonical_name().to_string()),
    );
    Ok(ctx.op(permute_op).results[0])
}

/// `transposeOutput` (:354-381) — IE.MemPermute (GNCHW dst + the
/// 0x13524 "GCWNH" memPerm) + IE.AffineReshape back to 4D. The
/// dimMapping/reshape index expressions are the reference's own 4D
/// indices applied to the 5D shape (:362-373).
fn transpose_output(
    ctx: &mut crate::vpux::ir::IrContext,
    anchor: crate::vpux::ir::OpId,
    output: ValueId,
) -> Result<ValueId, String> {
    let output_shape = ctx.value(output).ty.shape.raw().to_vec();
    // :362-366 — {{N,C},{H},{W},{W},{W}} (Dims4D N=0,C=1,H=2,W=3)
    let dim_mapping: Vec<i64> = vec![0, 1, 2, 3, 3, 3, 3, 3];
    // :368-373 — reshape = {shape[C], shape[N], shape[W], shape[H]}
    // (the 4D indices reading the 5D shape).
    let reshape: Vec<i64> = vec![
        output_shape[1],
        output_shape[0],
        output_shape[3],
        output_shape[2],
    ];
    let loc = loc_of(ctx, anchor);
    let out_ty = ctx.value(output).ty.clone();
    // :354-381 — IE::MemPermuteOp::create INFERS the result type the
    // same way (inferPermuteReturnTypes over dst GNCHW + memPerm
    // GCWNH/fromCode(0x13524)).
    let gcwnh = DimsOrder::from_code(0x13524)?;
    let permute_ty =
        crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_result_type(
            &out_ty,
            &DimsOrder::GNCHW,
            &gcwnh,
        );
    let mem_permute = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "MemPermute"),
        vec![output],
        vec![permute_ty.clone()],
        Some(format!("{loc}.mem_permute")),
        InsertPos::Before(anchor),
    );
    ctx.set_attr(
        mem_permute,
        "dst_order",
        Attribute::Opaque("GNCHW".to_string()),
    );
    ctx.set_attr(
        mem_permute,
        "mem_perm",
        Attribute::Opaque("GCWNH".to_string()),
    );
    let reshape_ty = NdType::new(
        crate::vpux::ir::types::Shape(reshape.clone()),
        DimsOrder::from_num_dims(4),
        permute_ty.elem_type,
        permute_ty.mem_kind,
    );
    let reshape_op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "AffineReshape"),
        vec![ctx.op(mem_permute).results[0]],
        vec![reshape_ty.clone()],
        Some(format!("{loc}.reshape")),
        InsertPos::Before(anchor),
    );
    ctx.set_attr(reshape_op, "dim_mapping", Attribute::IntArray(dim_mapping));
    ctx.set_attr(reshape_op, "shape_value", Attribute::IntArray(reshape));
    Ok(ctx.op(reshape_op).results[0])
}

// `MaxPoolToNCE` (convert_IE_to_VPU_NCE.cpp:615-688 — the pattern
/// roots IE.MaxPoolOp; this substrate additionally roots the MaxPool8
/// variant the mnist import produces, the same conversion body).
struct MaxPoolToNCE {
    root: OpName,
}

impl ConversionPattern for MaxPoolToNCE {
    fn name(&self) -> &'static str {
        "MaxPoolToNCE"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp:615-688 + NPU37XX/conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp:80,120"
    }
    fn is_op_conversion_pattern(&self) -> bool {
        false
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(
        &self,
        op: crate::vpux::ir::OpId,
        rw: &mut ConversionDriver,
    ) -> Result<bool, String> {
        if !vpu_is::nce_max_pool_is_supported_ie(rw.ctx, op, true, true)? {
            return Ok(false);
        }
        pool_to_nce(self.name(), op, rw, false)
    }
}

/// `AveragePoolToNCE` (:694-792).
struct AveragePoolToNCE;

impl ConversionPattern for AveragePoolToNCE {
    fn name(&self) -> &'static str {
        "AveragePoolToNCE"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp:694-792"
    }
    fn is_op_conversion_pattern(&self) -> bool {
        false
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_AVG_POOL())
    }
    fn match_and_rewrite(
        &self,
        op: crate::vpux::ir::OpId,
        rw: &mut ConversionDriver,
    ) -> Result<bool, String> {
        if !vpu_is::nce_average_pool_is_supported_ie(rw.ctx, op, true, true)? {
            return Ok(false);
        }
        pool_to_nce(self.name(), op, rw, true)
    }
}

/// The shared pool body: PPE + the per-axis scale/bias leg (null on
/// f16) + NCE{Max,Average}Pool.
fn pool_to_nce(
    _name: &str,
    op: crate::vpux::ir::OpId,
    rw: &mut ConversionDriver,
    is_avg: bool,
) -> Result<bool, String> {
    let operands = rw.remapped_operands(op)?;
    let ctx = &mut *rw.ctx;
    let ppe: PpeIntAttr = nce::retrieve_ppe_attribute(ctx, op)?;
    let od = ctx.op(op);
    // :629-632 / :707-710 — the per-axis scale/bias leg: null on
    // non-per-axis (the f16 corpus); the per-axis machinery (weights
    // tables for pools) is quantized-only — loud.
    let input_elem = ctx.value(od.operands[0]).ty.elem_type;
    let output_elem = ctx.value(od.results[0]).ty.elem_type;
    let per_axis = false; // no quantized ElemType on this substrate
    let _ = (input_elem, output_elem);
    let (scale_tensor, bias_tensor) = if per_axis {
        return Err(
            "pool per-axis scale/bias tables not translated (no quantized ElemType)".into(),
        );
    } else {
        (None, None)
    };
    // The AveragePool new-format avgFactor folding (:734-757) is
    // new-format-only — dead on the 40XX legacy resolution.
    let out_ty = ctx.value(od.results[0]).ty.clone();
    // IE.MaxPoolOp carries kernel_size; the MaxPool8 import form
    // carries kernel — both spell the same array
    let mut kernel = int_array(ctx, op, "kernel");
    if kernel.is_empty() {
        kernel = int_array(ctx, op, "kernel_size");
    }
    let strides = int_array(ctx, op, "strides");
    let mut pad = int_array(ctx, op, "pads_begin");
    pad.extend(int_array(ctx, op, "pads_end"));
    let new = if is_avg {
        nce::create_nce_average_pool(
            ctx,
            InsertPos::Before(op),
            &loc_of(ctx, op),
            operands[0],
            scale_tensor,
            bias_tensor,
            kernel,
            strides,
            pad,
            &ppe,
            out_ty,
        )
    } else {
        nce::create_nce_max_pool(
            ctx,
            InsertPos::Before(op),
            &loc_of(ctx, op),
            operands[0],
            scale_tensor,
            bias_tensor,
            kernel,
            strides,
            pad,
            &ppe,
            out_ty,
        )
    };
    let results = ctx.op(new).results.clone();
    // IE.MaxPool8's opset8 form carries the (unused) indices output —
    // the reference's IE::MaxPoolOp has one result; replace the FIRST
    // result and require the extras dead.
    let orig_results = ctx.op(op).results.clone();
    if orig_results.len() == results.len() {
        rw.replace_op(op, &results);
    } else {
        assert_eq!(results.len(), 1, "pool_to_nce: unexpected NCE result count");
        for &extra in &orig_results[1..] {
            assert!(
                ctx.users(extra).is_empty(),
                "pool_to_nce: a used extra pool result cannot be dropped"
            );
        }
        rw.replace_op_first(op, results[0]);
    }
    Ok(true)
}

/// `PermuteQuantizeToNCEPermute` (:798-824).
struct PermuteQuantizeToNCEPermute;

impl ConversionPattern for PermuteQuantizeToNCEPermute {
    fn name(&self) -> &'static str {
        "PermuteQuantizeToNCEPermute"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp:798-824"
    }
    fn is_op_conversion_pattern(&self) -> bool {
        false
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_PERMUTE_QUANTIZE())
    }
    fn match_and_rewrite(
        &self,
        op: crate::vpux::ir::OpId,
        rw: &mut ConversionDriver,
    ) -> Result<bool, String> {
        if !vpu_is::nce_permute_is_supported_ie(rw.ctx, op, true, true)? {
            return Ok(false);
        }
        let operands = rw.remapped_operands(op)?;
        let ctx = &mut *rw.ctx;
        let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
        let expanded_channels = out_ty.shape.raw()[1];
        // :807 — the PPE attr (the PermuteQuantize form — quant-shaped,
        // loud on this substrate).
        let ppe = nce::retrieve_ppe_attribute(ctx, op)?;
        let dst_order = out_ty.order;
        let dst_elem = out_ty.elem_type;
        let new = nce::create_nce_permute(
            ctx,
            InsertPos::Before(op),
            &loc_of(ctx, op),
            operands[0],
            expanded_channels,
            dst_elem,
            dst_order,
            &ppe,
            out_ty,
        );
        let results = ctx.op(new).results.clone();
        rw.replace_op(op, &results);
        Ok(true)
    }
}

/// `DepthConvToNCE` (:497-609).
struct DepthConvToNCE;

impl ConversionPattern for DepthConvToNCE {
    fn name(&self) -> &'static str {
        "DepthConvToNCE"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp:497-609"
    }
    fn is_op_conversion_pattern(&self) -> bool {
        false
    }
    fn root_op(&self) -> Option<OpName> {
        Some(IE_GROUP_CONVOLUTION())
    }
    fn match_and_rewrite(
        &self,
        op: crate::vpux::ir::OpId,
        rw: &mut ConversionDriver,
    ) -> Result<bool, String> {
        if vpu_is::is_dilated_group_conv_pub(rw.ctx, op) {
            return Ok(false);
        }
        if !vpu_is::nce_depth_convolution_is_supported_ie(rw.ctx, op, true, true)? {
            return Ok(false);
        }
        let operands = rw.remapped_operands(op)?;
        let ctx = &mut *rw.ctx;
        let (input_v, filter) = {
            let od = ctx.op(op);
            (od.operands[0], od.operands[1])
        };
        let _ = input_v;
        let filter_ty = ctx.value(filter).ty.clone();
        let oc = filter_ty.shape.raw()[0];
        // :511-546 — the bias operand (const content; the runtime-bias
        // leg is new-format-only — legacy REJECTS, :516-519).
        let bias_operand = ctx.op(op).operands.get(2).copied();
        let bias_values: Option<Vec<f64>> = match bias_operand {
            Some(bias_v) => {
                let vals = read_const_f64s(ctx, bias_v)?;
                if vals.is_none() {
                    return Ok(false);
                }
                vals
            }
            None => None,
        };
        // :548 — alignDepthWiseWeightsTensor.
        let aligned_filter = wt::align_depth_wise_weights_tensor(
            ctx,
            &loc_of(ctx, op),
            filter,
            InsertPos::Before(op),
        )?;
        let ppe = nce::retrieve_ppe_attribute(ctx, op)?;
        let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
        // :655 — origOp.getStaticScaleAttr() (the DepthConv twin of the
        // ConvToNCE :220 threading).
        let const_scale = read_static_scale(ctx, op)?;
        // :583 — the table params take the ALIGNED filter
        // (WeightsTableParams(..., alignedFilter, ...)).
        let aligned_filter_ty = ctx.value(aligned_filter).ty.clone();
        let params = wt::WeightsTableParams {
            in_elem: ctx.value(operands[0]).ty.elem_type,
            in_quant: ctx.value(operands[0]).ty.quant.clone(),
            out_elem: out_ty.elem_type,
            out_quant: out_ty.quant.clone(),
            weights: Some(&aligned_filter_ty),
            bias: bias_values.as_deref(),
            oc,
            const_scale,
        };
        let weights_table_vec = params.create_weights_table_data()?;
        let wt_shape = wt::infer_weights_table_shape(oc);
        let weights_table = wt::create_tensor_from_table_data(
            ctx,
            &loc_of(ctx, op),
            &weights_table_vec,
            &wt_shape,
            InsertPos::Before(op),
        );
        let weights_table_v = ctx.op(weights_table).results[0];
        let mut pad = int_array(ctx, op, "pads_begin");
        pad.extend(int_array(ctx, op, "pads_end"));
        let strides = int_array(ctx, op, "strides");
        let raw_filter_shape = filter_ty.shape.raw().to_vec();
        let new = nce::create_nce_depth_convolution(
            ctx,
            InsertPos::Before(op),
            &loc_of(ctx, op),
            operands[0],
            aligned_filter,
            Some(weights_table_v),
            strides,
            pad,
            raw_filter_shape,
            &ppe,
            out_ty,
        );
        let results = ctx.op(new).results.clone();
        rw.replace_op(op, &results);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct ConvertIEToVPUNCEPass;

impl Pass for ConvertIEToVPUNCEPass {
    fn name(&self) -> &'static str {
        "ConvertIEToVPUNCE"
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp:830-870 + NPU37XX/conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp:24-86"
    }
    fn run(
        &mut self,
        module: &mut crate::vpux::ir::IrContext,
        _ctx: &PassContext,
    ) -> Result<(), PassError> {
        let fail = |message: String| PassError {
            pass: "ConvertIEToVPUNCE",
            message,
        };
        for body in func_bodies(module) {
            let targets = StrategyTargets;
            let mut target = ConversionTarget::new();
            targets.add_targets(&mut target, module);
            let patterns: Vec<Box<dyn ConversionPattern>> = vec![
                // addPatterns :78-85 order
                Box::new(ConvToNCE),
                Box::new(DepthConvToNCE),
                Box::new(MaxPoolToNCE {
                    root: IE_MAX_POOL(),
                }),
                Box::new(MaxPoolToNCE {
                    root: OpName::new("IE", "MaxPool"),
                }),
                Box::new(AveragePoolToNCE),
                Box::new(PermuteQuantizeToNCEPermute),
                Box::new(MatMulToNCE),
                Box::new(EltwiseToNCE),
            ];
            let mut driver = ConversionDriver::new(
                module,
                vec![TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()))],
            );
            driver
                .apply_partial_conversion(body, &target, patterns)
                .map_err(fail)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{IrContext, OpBuilder};

    fn f16_nhwc(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::NHWC,
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// EltwiseToNCE on an ALIGNED Add (the zdec2 class with C=128 —
    /// [1,128,4,4] NHWC): → VPU.NCE.Eltwise with the ADD op_type, the
    /// default PPEIntAttr + quant_scale [1.0], and the SCL MPE engine.
    #[test]
    fn eltwise_add_converts_to_nce() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let a1 = ctx.add_block_arg(body, f16_nhwc(vec![1, 128, 4, 4]));
            let a2 = ctx.add_block_arg(body, f16_nhwc(vec![1, 128, 4, 4]));
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![a1, a2],
                vec![f16_nhwc(vec![1, 128, 4, 4])],
                body,
            );
            let av = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        ConvertIEToVPUNCEPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let nce = ops[0];
        assert_eq!(ctx.op(nce).name.to_string(), "VPU.NCE.Eltwise");
        assert_eq!(
            ctx.op(nce).operands.len(),
            2,
            "no scale/bias operands on f16"
        );
        assert_eq!(
            ctx.get_attr(nce, "op_type"),
            Some(&Attribute::Int {
                value: 0,
                width: 64
            }),
            "EltwiseType::ADD"
        );
        // the PPEIntAttr form (ppe_utils computeQuantScale = 1.0)
        assert_eq!(
            ctx.get_attr(nce, "ppe_mode"),
            Some(&Attribute::Int {
                value: 3,
                width: 64
            }),
            "PPEMode::NOOP"
        );
        assert_eq!(
            ctx.get_attr(nce, "ppe_quant_scale"),
            Some(&Attribute::FloatArray(vec![1.0]))
        );
        assert_eq!(
            ctx.get_attr(nce, "ppe_fp_prelu_alpha"),
            Some(&Attribute::Float(1.0))
        );
        assert_eq!(
            ctx.get_attr(nce, "mpe_engine"),
            Some(&Attribute::Opaque("MPEEngine37XX<SCL>".to_string()))
        );
    }

    /// THE CORPUS DERIVATION (gate-pinned): the zdec2 residual Adds are
    /// [1,1,8,128] NHWC — logical C=1 (the AR chains put the 128
    /// features in W), so the 16-channel alignment rejects them and the
    /// op stays IE (the SW fallback). Same for every other strategy op
    /// on every entry — see docs/vpux-wave7-nce-report.md.
    /// PermuteQuantizeToNCEPermute on the f16→f16 form (the LFM2.5
    /// prefill carrier): → VPU.NCE.Permute with the HALVED-scale PPE
    /// (retrievePermuteQuantizePPEAttribute :307-313 — quantScale =
    /// fpPReluAlpha = computeQuantScale(nullptr, f16)/2.0 = 0.5).
    #[test]
    fn permute_quantize_converts_with_the_halved_scale_ppe() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(
                body,
                NdType::new(
                    Shape(vec![1, 16, 1, 2048]),
                    DimsOrder::NCHW,
                    ElemType::F16,
                    MemoryKind::DDR,
                ),
            );
            let mut b = OpBuilder::new(&mut ctx);
            let pq = b.create(
                OpName::new("IE", "PermuteQuantize"),
                vec![arg],
                vec![NdType::new(
                    Shape(vec![1, 16, 1, 2048]),
                    DimsOrder::NHWC,
                    ElemType::F16,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx()
                .set_attr(pq, "dst_order", Attribute::Opaque("NHWC".to_string()));
            b.ctx().set_attr(
                pq,
                "mem_perm",
                Attribute::Opaque("[0, 2, 3, 1]".to_string()),
            );
            b.ctx()
                .set_attr(pq, "dst_elem_type", Attribute::Str("f16".to_string()));
            b.ctx()
                .set_attr(pq, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(pq, "pads_end", Attribute::IntArray(vec![0, 0, 0, 0]));
            let pqv = b.ctx().op(pq).results[0];
            b.create(OpName::new("func", "return"), vec![pqv], vec![], body);
        }
        ConvertIEToVPUNCEPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        let nce_pos = names
            .iter()
            .position(|n| n == "VPU.NCE.Permute")
            .expect("the permute-quantize must convert");
        let nce = ops[nce_pos];
        // the halved-scale PPE (ppe_factory.cpp:307-313)
        assert_eq!(
            ctx.get_attr(nce, "ppe_quant_scale"),
            Some(&Attribute::FloatArray(vec![0.5])),
            "quantScale = computeQuantScale(nullptr, f16)/2.0"
        );
        assert_eq!(
            ctx.get_attr(nce, "ppe_fp_prelu_alpha"),
            Some(&Attribute::Float(0.5)),
            "fpPReluAlpha = the same halved scale"
        );
        assert_eq!(
            ctx.get_attr(nce, "ppe_mode").and_then(|a| a.as_int()),
            Some(3),
            "PPEMode::NOOP (the AttrBuilder default; the HW encoding)"
        );
    }

    #[test]
    fn zdec2_shaped_add_falls_back_to_sw() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let a1 = ctx.add_block_arg(body, f16_nhwc(vec![1, 1, 8, 128]));
            let a2 = ctx.add_block_arg(body, f16_nhwc(vec![1, 1, 8, 128]));
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![a1, a2],
                vec![f16_nhwc(vec![1, 1, 8, 128])],
                body,
            );
            let av = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![av], vec![], body);
        }
        ConvertIEToVPUNCEPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(ctx.op(ops[0]).name.to_string(), "IE.Add");
    }

    /// The mnist conv derivation: IC=1/8 NHWC convs are NOT
    /// NCE-convertible (the 16-channel alignment) — the op stays IE and
    /// falls through to ConvertLayers2VPU (the SW fallback).
    #[test]
    fn misaligned_conv_falls_back_to_sw() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16_nhwc(vec![1, 1, 28, 28]));
            let mut b = OpBuilder::new(&mut ctx);
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    Shape(vec![8, 1, 5, 5]),
                    DimsOrder::OYXI,
                    ElemType::F16,
                    MemoryKind::DDR,
                )],
                body,
            );
            let wv = b.ctx().op(w).results[0];
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![arg, wv],
                vec![f16_nhwc(vec![1, 8, 28, 28])],
                body,
            );
            b.ctx()
                .set_attr(conv, "strides", Attribute::IntArray(vec![1, 1]));
            b.ctx()
                .set_attr(conv, "pads_begin", Attribute::IntArray(vec![0, 0]));
            b.ctx()
                .set_attr(conv, "pads_end", Attribute::IntArray(vec![0, 0]));
            b.ctx()
                .set_attr(conv, "dilations", Attribute::IntArray(vec![1, 1]));
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        ConvertIEToVPUNCEPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // the conv survives as IE.Convolution (legal = not convertible)
        assert_eq!(ctx.op(ops[1]).name.to_string(), "IE.Convolution");
    }

    /// An aligned conv (IC=16, OC=16) converts: NCE.Convolution + the
    /// aligned const filter + the legacy KG weights table const with
    /// the [OC,1,1,4] SI32 shape and the {0, 0xFFFFFF, scale, bias}
    /// words (the dpu-field-derivation KG entry form).
    #[test]
    fn aligned_conv_converts_with_the_kg_table() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16_nhwc(vec![1, 16, 8, 8]));
            let mut b = OpBuilder::new(&mut ctx);
            // filter [OC=16, IC=16, KY=1, KX=1] OYXI, content = 256 f16
            let mut bytes = Vec::new();
            for i in 0..256u16 {
                bytes.extend_from_slice(&i.to_le_bytes());
            }
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    Shape(vec![16, 16, 1, 1]),
                    DimsOrder::OYXI,
                    ElemType::F16,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx()
                .set_attr(w, "content", Attribute::Bytes(bytes.into()));
            let wv = b.ctx().op(w).results[0];
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![arg, wv],
                vec![f16_nhwc(vec![1, 16, 8, 8])],
                body,
            );
            b.ctx()
                .set_attr(conv, "strides", Attribute::IntArray(vec![1, 1]));
            b.ctx()
                .set_attr(conv, "pads_begin", Attribute::IntArray(vec![0, 0]));
            b.ctx()
                .set_attr(conv, "pads_end", Attribute::IntArray(vec![0, 0]));
            b.ctx()
                .set_attr(conv, "dilations", Attribute::IntArray(vec![1, 1]));
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        ConvertIEToVPUNCEPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        let conv_pos = names
            .iter()
            .position(|n| n == "VPU.NCE.Convolution")
            .expect("the aligned conv must convert");
        let nce = ops[conv_pos];
        // the weights-table operand + the KG words
        assert_eq!(
            ctx.op(nce).operands.len(),
            3,
            "input + filter + weightsTable"
        );
        let wt_v = ctx.op(nce).operands[2];
        let wt_ty = ctx.value(wt_v).ty.clone();
        assert_eq!(wt_ty.shape.raw(), &[16, 1, 1, 4], "inferWeightsTableShape");
        assert_eq!(wt_ty.elem_type, ElemType::I32);
        let wt_def = ctx.defining_op(wt_v).unwrap();
        let bytes = ctx
            .get_attr(wt_def, "content")
            .unwrap()
            .as_byte_slice()
            .unwrap();
        let word = |i: usize| {
            i32::from_le_bytes([
                bytes[4 * i],
                bytes[4 * i + 1],
                bytes[4 * i + 2],
                bytes[4 * i + 3],
            ])
        };
        // KG entry (dpu-field-derivation.md): {data_offset;
        // 0xFFFFFF; f32 scale 1.0; f32 bias 0.0}
        assert_eq!(word(0), 0, "the placeholder data offset starts at 0");
        assert_eq!(word(1), 0x00FF_FFFF, "SPARSITY_PTR_WHEN_NO_SPARSITY");
        assert_eq!(word(2), 0x3F80_0000, "toHex(1.0) — the f16 identity scale");
        assert_eq!(word(3), 0, "toHex(0.0) — no bias");
        // word-0 stepping = IC*KY*KX*eltSize = 16*1*1*2 = 32 bytes
        assert_eq!(word(4), 32, "getWeightPtrStep");
    }
}
