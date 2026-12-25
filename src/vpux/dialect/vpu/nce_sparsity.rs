//! The NCE weight-table builder — 1:1 from
//! `dialect/VPU/utils/nce_sparsity.cpp` (the table generation) +
//! `dialect/VPU/utils/const_utils.cpp` (createWeightsTableData /
//! alignConvWeightsTensor) + the arch37xx PPE/bias converters
//! (`transforms/factories/nce_sparsity_converters.cpp:15-60` →
//! `NPU37XX/dialect/VPU/impl/nce_sparsity_converters.cpp`), all under
//! the NPU40XX golden-config resolution `useNewWeightTableFormat=false`
//! (strategies_initializer.cpp:117-119).
//!
//! # The legacy KG table (the format docs/dpu-field-derivation.md
//! # documents from the emitters' side)
//!
//! One int32 tensor of shape [OC,1,1,4] (inferWeightsTableShape,
//! nce_sparsity.cpp:328-333; WEIGHT_TABLE_NUM_ELEMENTS_PER_OC = 4,
//! nce_invariant.hpp:27). Per output channel the 4 words:
//!
//! | word | content | citation |
//! |---|---|---|
//! | 0 | weight data pointer — placeholder offsets masked & 0x0FFFFFFF; per-channel zero-points patched into the 4 MS bits (only NPU6 consumes them) | getWeightsTable:178-184, 226-233 |
//! | 1 | sparsity pointer — 0xFFFFFF (SPARSITY_PTR_WHEN_NO_SPARSITY) for dense ops | :163, 241-244 |
//! | 2 | PPE scale — arch37xx::getScale: f32 bits (toHex) for float in/out, (shift<<8)\|(mult<<16) for quantized | nce_sparsity_converters.cpp (37xx) |
//! | 3 | PPE bias — arch37xx::getBias: f32 bits (toHex) for float input, round-to-int32 for quantized input | idem |
//!
//! KG data stride (word-0 stepping) = IC*KY*KX*eltSize bytes
//! (getWeightPtrStep:120-140) — the alignment/padding rules live in
//! align_conv_weights_tensor (const_utils.cpp:425-472).
//!
//! # Quantized-type branches
//!
//! The substrate carries mlir::quant on the NdType (`ty.quant`, the
//! types.rs quant substrate — the storage element stays `elem_type`).
//! The quantized branches translated 1:1 (mile-20, the DeepSeek LLM
//! graph's weight forms): `extractScalesOrDefault` + `broadcast` for
//! the per-channel scale words, the per-axis zero-point patch into the
//! 4 MS bits of the weight pointer, and the float-input bias division
//! by the filter's per-channel scales. Still LOUD (Err): the
//! quant-quant `getRescaledBias` rescaling (int32-range gate) and the
//! QuantizationApproximation shift/mult packing — both keyed on a
//! QUANTIZED INPUT type, which the f16-activation LLM graph never
//! reaches (arch37xx::getScale/getBias take the float branches).

use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, QuantizedType, Shape};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, ValueId};

/// vpux::extractScalesAndZeroPoints (utils/quantization.cpp:584-599):
/// per-tensor → ([scale], [zero_point]); per-axis → the scale and
/// zero-point vectors.
fn extract_scales_and_zero_points(q: &QuantizedType) -> (Vec<f64>, Vec<i64>) {
    match q {
        QuantizedType::Uniform {
            scale, zero_point, ..
        } => (vec![*scale], vec![*zero_point]),
        QuantizedType::UniformPerAxis {
            scales,
            zero_points,
            ..
        } => (scales.clone(), zero_points.clone()),
        // the standalone quantile carries no scale/zp pair
        QuantizedType::Quantile { .. } => (Vec::new(), Vec::new()),
    }
}

/// vpux::extractScalesOrDefault (utils/quantization.cpp:601-607) — the
/// single default scale for a non-quantized type, else the extracted
/// scales.
fn extract_scales_or_default(quant: Option<&QuantizedType>) -> Vec<f64> {
    match quant {
        None => vec![1.0],
        Some(q) => extract_scales_and_zero_points(q).0,
    }
}

/// vpux::broadcast (vpux_utils/include/vpux/utils/core/algo.hpp:14-31)
/// — whole-vector replication (NOT per-element tiling): `size` must be
/// a multiple of the current length; grouped ops carry N per-channel
/// values that tile to OC this way.
fn broadcast<T: Clone>(values: &mut Vec<T>, size: usize) -> Result<(), String> {
    if values.len() > size {
        return Err(format!(
            "cannot broadcast {} values to size {size}",
            values.len()
        ));
    }
    if values.len() == size {
        return Ok(());
    }
    if values.is_empty() {
        return Err(format!("cannot broadcast an empty vector to size {size}"));
    }
    if size % values.len() != 0 {
        return Err(format!(
            "cannot broadcast {} values to size {size}: not a multiple",
            values.len()
        ));
    }
    let original = values.clone();
    values.reserve(size);
    for _ in 1..(size / original.len()) {
        values.extend_from_slice(&original);
    }
    Ok(())
}

/// nce_sparsity.hpp:31 — the "no sparsity" sparsity-pointer value.
pub const SPARSITY_PTR_WHEN_NO_SPARSITY: i32 = 0x00FF_FFFF;
/// nce_sparsity.hpp:36 — pointer alignment in elements.
pub const ALIGNMENT_REQUIREMENT_IN_ELEMENTS: i32 = 16;
/// nce_invariant.hpp:27 — the legacy KG words per output channel.
pub const WEIGHT_TABLE_NUM_ELEMENTS_PER_OC: i64 = 4;

/// nce_sparsity.cpp:111-114 `toFixedPoint` — S16.16.
pub fn to_fixed_point(real_val: f64) -> i32 {
    let mult = 1 << 16;
    (real_val * mult as f64).round() as i32
}

/// nce_sparsity.cpp:116-118 `toHex` — the f32 bit pattern.
pub fn to_hex(real_val: f64) -> i32 {
    (real_val as f32).to_bits() as i32
}

/// `VPU::arch37xx::getScale` (NPU37XX/dialect/VPU/impl/
/// nce_sparsity_converters.cpp:19-35) — float in/out stores the IEEE754
/// f32; quantized stores (shift<<8)|(mult<<16).
pub fn arch37xx_get_scale(
    shift: u8,
    mult: i16,
    rescale: f64,
    input_type: &ElemType,
) -> Result<i32, String> {
    if matches!(
        input_type,
        ElemType::F16 | ElemType::F32 | ElemType::BF16 | ElemType::F64
    ) {
        return Ok(to_hex(rescale));
    }
    // The quantized packing — unreachable without a quantized ElemType.
    let _ = (shift, mult);
    Err("arch37xx::getScale quantized packing not translated (no quantized ElemType)".into())
}

/// `VPU::arch37xx::getBias` (:37-52) — float input stores the f32 bits;
/// quantized input rounds to int32.
pub fn arch37xx_get_bias(real_val: f64, input_type: &ElemType) -> Result<i32, String> {
    if matches!(
        input_type,
        ElemType::F16 | ElemType::F32 | ElemType::BF16 | ElemType::F64
    ) {
        return Ok(to_hex(real_val));
    }
    Err("arch37xx::getBias quantized rounding not translated (no quantized ElemType)".into())
}

/// The scale converter the conversion patterns resolve for
/// (ArchKind::NPU40XX, isNewWeightTableFormat=false) —
/// nce_sparsity_converters.cpp:18-21.
pub fn get_ppe_converter_40xx() -> fn(u8, i16, f64, &ElemType) -> Result<i32, String> {
    arch37xx_get_scale
}

/// The bias converter for the same resolution (:43-45).
pub fn get_bias_converter_40xx() -> fn(f64, &ElemType) -> Result<i32, String> {
    arch37xx_get_bias
}

/// nce_sparsity.cpp:120-140 `getWeightPtrStep` — IC*KY*KX*eltSize bytes,
/// with the multiple-of-alignment assertion. The byte count is
/// `Byte(eltSize * IC * KY * KX).count()` — the vpux Bit→Byte conversion
/// THROWS unless the total bit count is a multiple of 8
/// (mem_size.hpp:121-129), so sub-byte storages (the ui4 quantile LUT
/// class) are exact-division, never rounded.
pub fn get_weight_ptr_step(weights: &NdType) -> Result<i32, String> {
    let fs = weights.shape.raw();
    let (ic, ky, kx) = (fs[1], fs[2], fs[3]);
    let conv_alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&weights.elem_type);
    let weights_element_count = ic * ky * kx;
    if weights_element_count % conv_alignment != 0 {
        return Err(format!(
            "Convolution and Depthwise convolution weights size must be a multiple of {conv_alignment}, got {weights_element_count}"
        ));
    }
    let total_bits = weights.elem_type.bit_width() as i64 * weights_element_count;
    if total_bits % 8 != 0 {
        return Err(format!(
            "weight-set size {total_bits} bits is not a whole number of bytes"
        ));
    }
    Ok((total_bits / 8) as i32)
}

/// nce_sparsity.cpp:916-937 `get5DWeightPtrStep` — the same rule on the
/// 5D (GOYXIC) filter shape the NCE.MatMul path builds.
pub fn get_5d_weight_ptr_step(weights: &NdType) -> Result<i32, String> {
    let fs = weights.shape.raw();
    // DimsGroups5D::Filter: G=0, OC=1, KY=2, KX=3, IC=4
    let (ky, kx, ic) = (fs[2], fs[3], fs[4]);
    let conv_alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&weights.elem_type);
    let weights_element_count = ic * ky * kx;
    if weights_element_count % conv_alignment != 0 {
        return Err(format!(
            "NCE.MatMul weights size must be a multiple of {conv_alignment} but got {weights_element_count}"
        ));
    }
    let total_bits = weights.elem_type.bit_width() as i64 * weights_element_count;
    if total_bits % 8 != 0 {
        return Err(format!(
            "weight-set size {total_bits} bits is not a whole number of bytes"
        ));
    }
    Ok((total_bits / 8) as i32)
}

/// nce_sparsity.cpp:142-153 `getExpandedWeightsTable` — pad the table to
/// VPU_CHANNEL_ALIGNMENT (=16) output channels, the tail sets repeating
/// set[0]'s pointers with 0 scale/bias.
pub fn get_expanded_weights_table(weights_table: &[i32], oc: i64) -> Vec<i32> {
    const VPU_CHANNEL_ALIGNMENT: i64 = 16;
    let mut expanded = weights_table.to_vec();
    for _oc in oc..VPU_CHANNEL_ALIGNMENT {
        expanded.push(expanded[0]);
        expanded.push(expanded[1]);
        expanded.push(0);
        expanded.push(0);
    }
    expanded
}

/// `getMultShiftFunc<int32_t>` (nce_sparsity.hpp:73-122) — the per-oc
/// scale-word closure. The rescale is
/// `s_in * s_w * static_scale / s_out` (all 1.0 non-quantized), then the
/// arch converter. `scalesType != nullptr` is the new-format-only path
/// (dead on 40XX — cited, not translated).
pub fn get_mult_shift(
    in_elem: &ElemType,
    in_quant: Option<&QuantizedType>,
    out_elem: &ElemType,
    out_quant: Option<&QuantizedType>,
    weights_ty: Option<&NdType>,
    ppe_converter: fn(u8, i16, f64, &ElemType) -> Result<i32, String>,
    oc: usize,
    const_scale: Option<f64>,
) -> Result<Vec<i32>, String> {
    // hpp:79-85 — the In/Wt mixed-precision gate: a quantized input
    // with a non-quantized weight type throws (the fp8-storage input
    // exception is unreachable on this substrate — no fp8 storage).
    if let (Some(_), Some(w)) = (in_quant, weights_ty) {
        if w.quant.is_none() {
            return Err(
                "Unsupported In/Wt mixed precision (quantized input, non-quantized weights)".into(),
            );
        }
    }
    // extractScalesOrDefault (utils/quantization.cpp:601-607) then
    // broadcast to OC (algo.hpp:14-31 — grouped ops tile N scales).
    let mut in_scales = extract_scales_or_default(in_quant);
    let mut w_scales = extract_scales_or_default(weights_ty.and_then(|w| w.quant.as_deref()));
    let mut out_scales = extract_scales_or_default(out_quant);
    broadcast(&mut in_scales, oc)?;
    broadcast(&mut w_scales, oc)?;
    broadcast(&mut out_scales, oc)?;
    let const_multiply = const_scale.unwrap_or(1.0);
    let mut rescale = Vec::with_capacity(oc);
    for i in 0..oc {
        // hpp:96-104 — s_in * s_w * static_scale / s_out.
        rescale.push(w_scales[i] * in_scales[i] / out_scales[i] * const_multiply);
    }
    // QuantizationApproximation (the shift/mult pair) is only needed for
    // quantized inputs — the float path passes the raw rescale through
    // the converter. hpp:111-119: scalesType==nullptr (the legacy
    // format) ⇒ the approximation branch; for float inputs the converter
    // ignores shift/mult, so 0/1 are the pass-through values.
    let _ = (in_elem, out_elem);
    rescale
        .iter()
        .map(|&r| ppe_converter(0, 1, r, in_elem))
        .collect()
}

/// `getBiasFunc<int32_t>` (nce_sparsity.cpp:33-107) — the per-oc
/// bias-word closure. No bias ⇒ 0.0; the float path divides by the
/// filter's per-channel scales when the filter is quantized (loud here);
/// the quant-quant path rescales by 1/(s_in*s_w) with the int32 range
/// gate (loud here).
pub fn get_bias_words(
    in_elem: &ElemType,
    in_quant: Option<&QuantizedType>,
    _out_elem: &ElemType,
    out_quant: Option<&QuantizedType>,
    weights_ty: Option<&NdType>,
    bias: Option<&[f64]>,
    bias_converter: fn(f64, &ElemType) -> Result<i32, String>,
    oc: usize,
) -> Result<Vec<i32>, String> {
    // nce_sparsity.cpp:50-56 — quantized-ness is a property of the
    // ELEMENT TYPE (the quant decoration on this substrate), not the
    // storage class.
    let is_quant = |q: Option<&QuantizedType>| q.is_some();
    if let Some(b) = bias {
        if b.len() < oc {
            return Err(format!("bias size {} is less than OC {oc}", b.len()));
        }
        let weights_quant = weights_ty.and_then(|w| w.quant.as_deref());
        let in_q = is_quant(in_quant);
        let out_q = is_quant(out_quant);
        let weights_q = is_quant(weights_quant);
        let is_quant_pair = in_q && out_q;
        let is_float_pair = !in_q && !out_q;
        if is_quant_pair || (in_q && !is_float_pair) {
            return Err(
                "getRescaledBias (quant-quant bias rescaling) not translated — needs a quantized INPUT type".into(),
            );
        }
        // isFloat || isFloatInQuantOut — the float-input path
        // (nce_sparsity.cpp:81-101): quantized weights divide the bias
        // by the filter's per-channel scales.
        let mut filter_quant_scales = match weights_quant {
            Some(q) => extract_scales_and_zero_points(q).0,
            None => vec![1.0],
        };
        if filter_quant_scales.len() != 1 {
            broadcast(&mut filter_quant_scales, oc)?;
        }
        let mut out = Vec::with_capacity(oc);
        for oc_i in 0..oc {
            let mut bias_val = b[oc_i];
            if weights_q {
                // cpp:88-96 — per-axis divides by [oc], per-tensor by
                // the single scale.
                if filter_quant_scales.len() != 1 {
                    bias_val /= filter_quant_scales[oc_i];
                } else {
                    bias_val /= filter_quant_scales[0];
                }
            }
            out.push(bias_converter(bias_val, in_elem)?);
        }
        return Ok(out);
    }
    // bias == nullptr — the zero bias (nce_sparsity.cpp:37-41).
    let mut out = Vec::with_capacity(oc);
    for _ in 0..oc {
        out.push(bias_converter(0.0, in_elem)?);
    }
    Ok(out)
}

/// nce_sparsity.cpp:190-253 `getWeightsTable` (the pointers form) — the
/// OC x 4 legacy KG table. The placeholder weight/sparsity pointers are
/// masked & 0x0FFFFFFF (the real addresses are computed at
/// createRelocateWeightTableForReuse after tiling — the comment at
/// :168-177); per-channel zero-point patching into the 4 MS bits is
/// NPU6-consumed and quantized-only (loud).
pub fn get_weights_table(
    in_elem: &ElemType,
    in_quant: Option<&QuantizedType>,
    out_elem: &ElemType,
    out_quant: Option<&QuantizedType>,
    weights_ptr_step: i32,
    weights_ty: Option<&NdType>,
    oc: i64,
    bias: Option<&[f64]>,
    const_scale: Option<f64>,
    ppe_converter: fn(u8, i16, f64, &ElemType) -> Result<i32, String>,
    bias_converter: fn(f64, &ElemType) -> Result<i32, String>,
) -> Result<Vec<i32>, String> {
    // hasPerChannelWeights (getWeightsTable:212-224): per-axis uniform
    // only — "Applicable for quantized types with QuantileType storage
    // as well". The per-channel zero-points are written into the 4 MS
    // bits of the weight pointer (DATA_PTR); consumed only by NPU6, but
    // PATCHED on every arch.
    let weights_quant = weights_ty.and_then(|w| w.quant.as_deref());
    let has_per_channel_weights =
        matches!(weights_quant, Some(QuantizedType::UniformPerAxis { .. }));
    let mut zero_points: Vec<i64> = Vec::new();
    if has_per_channel_weights {
        let Some(QuantizedType::UniformPerAxis {
            zero_points: zps, ..
        }) = weights_quant
        else {
            unreachable!()
        };
        zero_points = zps.clone();
        // Grouped ops carry N per-channel zero-points that broadcast
        // across all G groups; tile them to OC so the per-oc indexing
        // below stays in bounds.
        broadcast(&mut zero_points, oc as usize)?;
    }
    let oc = oc as usize;
    let mut weights_ptr_offset: i32 = 0;
    let mut sparsity_ptr_offset: i32 = SPARSITY_PTR_WHEN_NO_SPARSITY;
    let scales = get_mult_shift(
        in_elem,
        in_quant,
        out_elem,
        out_quant,
        weights_ty,
        ppe_converter,
        oc,
        const_scale,
    )?;
    let bias_words = get_bias_words(
        in_elem,
        in_quant,
        out_elem,
        out_quant,
        weights_ty,
        bias,
        bias_converter,
        oc,
    )?;
    let mut table = Vec::with_capacity(oc * WEIGHT_TABLE_NUM_ELEMENTS_PER_OC as usize);
    for oc_i in 0..oc {
        let weights_ptr = weights_ptr_offset & 0x0FFF_FFFF;
        let sparsity_ptr = sparsity_ptr_offset & 0x0FFF_FFFF;
        // maybePatchWeightPtrWithZeroPoint (:236-242): zp & 0x0F into
        // the 4 MS bits.
        let weights_ptr = if has_per_channel_weights {
            let zp = zero_points[oc_i] as u8;
            weights_ptr | (((zp & 0x0F) as i32) << 28)
        } else {
            weights_ptr
        };
        weights_ptr_offset = weights_ptr_offset.wrapping_add(weights_ptr_step);
        sparsity_ptr_offset = sparsity_ptr_offset.wrapping_add(0);
        table.push(weights_ptr);
        table.push(sparsity_ptr);
        table.push(scales[oc_i]);
        table.push(bias_words[oc_i]);
    }
    Ok(table)
}

/// nce_sparsity.cpp:328-333 `inferWeightsTableShape` (newFormat=false).
pub fn infer_weights_table_shape(oc: i64) -> Shape {
    Shape(vec![oc, 1, 1, WEIGHT_TABLE_NUM_ELEMENTS_PER_OC])
}

/// nce_sparsity.cpp:335-340 `infer5DWeightsTableShape` (newFormat=false).
pub fn infer_5d_weights_table_shape(oc: i64, groups: i64) -> Shape {
    Shape(vec![groups, oc, 1, 1, WEIGHT_TABLE_NUM_ELEMENTS_PER_OC])
}

/// nce_sparsity.cpp:291-326 `patchWeightsTableSparsityPtrs`.
pub fn patch_weights_table_sparsity_ptrs(
    weights_table: &[i32],
    sparsity_ptr_offset: i32,
    sparsity_ptr_step: i32,
    orig_oc: Option<i64>,
) -> Result<Vec<i32>, String> {
    let oc = (weights_table.len() / WEIGHT_TABLE_NUM_ELEMENTS_PER_OC as usize) as i64;
    let mut valid_oc = oc;
    let mut new_table = weights_table.to_vec();
    if sparsity_ptr_offset % ALIGNMENT_REQUIREMENT_IN_ELEMENTS != 0 {
        return Err(format!(
            "sparsityPtrOffset must be aligned to {ALIGNMENT_REQUIREMENT_IN_ELEMENTS}, got {sparsity_ptr_offset}"
        ));
    }
    if sparsity_ptr_step % ALIGNMENT_REQUIREMENT_IN_ELEMENTS != 0 {
        return Err(format!(
            "sparsityPtrStep must be aligned to {ALIGNMENT_REQUIREMENT_IN_ELEMENTS}, got {sparsity_ptr_step}"
        ));
    }
    let mut offset = sparsity_ptr_offset;
    if let Some(o) = orig_oc {
        valid_oc = o;
    }
    for oc_i in 0..valid_oc as usize {
        let wt_ind = oc_i * WEIGHT_TABLE_NUM_ELEMENTS_PER_OC as usize;
        new_table[wt_ind + 1] = offset;
        offset += sparsity_ptr_step;
    }
    for oc_i in valid_oc as usize..oc as usize {
        let wt_ind = oc_i * WEIGHT_TABLE_NUM_ELEMENTS_PER_OC as usize;
        new_table[wt_ind + 1] = weights_table[1];
    }
    Ok(new_table)
}

// ---------------------------------------------------------------------------
// createWeightsTableData (const_utils.cpp:56-78) + the tensor creation
// ---------------------------------------------------------------------------

/// `VPU::WeightsTableParams` (const_utils.hpp:29-82) — the legacy-format
/// fields the corpus paths populate.
pub struct WeightsTableParams<'a> {
    /// params.opInput's element type (the activation feeding the op).
    pub in_elem: ElemType,
    /// the activation's quant decoration (the substrate side of the
    /// reference's inElemType quantized-ness).
    pub in_quant: Option<std::rc::Rc<QuantizedType>>,
    /// params.opOutputElemType (the adapted output element type).
    pub out_elem: ElemType,
    /// the output's quant decoration.
    pub out_quant: Option<std::rc::Rc<QuantizedType>>,
    /// params.weights (None for the pool/eltwise legs).
    pub weights: Option<&'a NdType>,
    /// params.bias — the folded per-channel bias values (None ⇒ no bias).
    pub bias: Option<&'a [f64]>,
    /// params.OC.
    pub oc: i64,
    /// params.constScale (FloatAttr).
    pub const_scale: Option<f64>,
}

impl WeightsTableParams<'_> {
    /// const_utils.cpp:56-78 `createWeightsTableData` (hasAutopad=false —
    /// every ConvertIEToVPUNCE call site passes false).
    pub fn create_weights_table_data(&self) -> Result<Vec<i32>, String> {
        let is_5d = self.weights.map(|w| w.shape.rank() == 5).unwrap_or(false);
        let weight_ptr_step = match self.weights {
            None => 0,
            Some(w) if is_5d => get_5d_weight_ptr_step(w)?,
            Some(w) => get_weight_ptr_step(w)?,
        };
        // ROUND-13 (qwen): the build census — the weights shape/elem
        // each table's placeholder step derives from (the 0x40-step vs
        // 0xBB040-step discriminator of the X-class attribution)
        if std::env::var("ZEOLITE_DEBUG_WTBUILD").is_ok() {
            eprintln!(
                "wt-build: oc={} step={weight_ptr_step:#x} weights={:?}",
                self.oc,
                self.weights.map(|w| (w.shape.0.clone(), w.elem_type))
            );
        }
        get_weights_table(
            &self.in_elem,
            self.in_quant.as_deref(),
            &self.out_elem,
            self.out_quant.as_deref(),
            weight_ptr_step,
            self.weights,
            self.oc,
            self.bias,
            self.const_scale,
            get_ppe_converter_40xx(),
            get_bias_converter_40xx(),
        )
    }
}

/// `createTensorFromTableData<int32_t>` — a const.DeclareOp with the
/// table as little-endian i32 content (the substrate's Attribute::Bytes
/// content window) and the SI32 [OC,1,1,4] type.
pub fn create_tensor_from_table_data(
    ctx: &mut IrContext,
    loc: &str,
    table: &[i32],
    shape: &Shape,
    pos: InsertPos,
) -> OpId {
    let ty = NdType::new(
        shape.clone(),
        DimsOrder::from_num_dims(shape.rank()),
        ElemType::I32,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    let mut bytes = Vec::with_capacity(table.len() * 4);
    for w in table {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let op = create_op_at(
        ctx,
        crate::vpux::ir::OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(op, "content", Attribute::Bytes(bytes.into()));
    op
}

// ---------------------------------------------------------------------------
// alignConvWeightsTensor / alignDepthWiseWeightsTensor (const_utils.cpp)
// ---------------------------------------------------------------------------

/// The const path of `alignConvWeightsTensor` (const_utils.cpp:425-472):
/// the content transform chain `reshape([OC,1,1,IC*KY*KX]) →
/// padWithZero(W_end, alignment remainder) → reorder(NHWC)`, producing a
/// new const.Declare with the [OC,1,1,IC_stored] NHWC type. The filter's
/// content bytes are read in the tensor's DECLARED memory order (the
/// substrate const window contract); a filter whose type order was
/// mutated without a content transform would carry stale-order bytes —
/// see the module doc for the recorded reorder-fold caveat.
///
/// The non-const path (:448-457 — VPU.Reshape + VPU.Expand +
/// VPU.LayoutCast) is built with the same op chain.
pub fn align_conv_weights_tensor(
    ctx: &mut IrContext,
    loc: &str,
    orig_filter: ValueId,
    pos: InsertPos,
) -> Result<ValueId, String> {
    let filter_ty = ctx.value(orig_filter).ty.clone();
    let fs = filter_ty.shape.raw();
    let (oc, ic, ky, kx) = (fs[0], fs[1], fs[2], fs[3]);
    let alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&filter_ty.elem_type);
    let weights_element_count = ic * ky * kx;
    let remainder = weights_element_count % alignment;
    if remainder == 0 {
        // :440-442 — already aligned, the original filter passes through.
        return Ok(orig_filter);
    }
    let padding = alignment - remainder;
    let flat_shape = vec![oc, 1, 1, weights_element_count];
    let aligned_shape = vec![oc, 1, 1, weights_element_count + padding];

    let def = ctx.defining_op(orig_filter);
    let is_const = def
        .map(|d| ctx.op(d).name == crate::vpux::ir::OpName::new("const", "Declare"))
        .unwrap_or(false);
    if !is_const {
        // :448-457 — the non-const chain.
        return Ok(align_conv_weights_tensor_non_const(
            ctx,
            loc,
            orig_filter,
            &flat_shape,
            &aligned_shape,
            padding,
            &filter_ty,
            pos,
        ));
    }
    // The const path (:459-472).
    let Some(def) = def else {
        return Err("no defining op for the filter".into());
    };
    let content = crate::vpux::dialect::ie::const_payload_bytes(ctx, def)
        .ok_or("const filter without a content window — cannot align")?;
    // Sub-byte storages (the ui4 quantile LUT class) need a bit-level
    // repack through the reshape/pad/reorder chain — recorded loud gap
    // (no corpus or LLM-graph filter fires the pad on a sub-byte
    // storage: every quantile filter's IC*KY*KX is already aligned).
    // The byte window is read at the const's STORAGE element (the
    // CastElemTypeAttr::moveBuffer model — a folded filter can carry
    // f32-source bytes under an f16 type; the windows move verbatim and
    // the storage_elem stamp propagates to the aligned const).
    let store_elem =
        crate::vpux::dialect::ie::storage_elem_of(ctx, def).unwrap_or(filter_ty.elem_type);
    if store_elem.bit_width() < 8 {
        return Err(
            "alignConvWeightsTensor on a sub-byte storage filter: the bit-level \
             content repack is not translated (the aligned LLM filters are all \
             already-aligned pass-throughs)"
                .into(),
        );
    }
    // The flat logical layout is [OC][IC*KY*KX] over the filter's
    // LOGICAL dims (reshape is logical-order preserving). Element size:
    let elem_bytes = (store_elem.bit_width() / 8) as usize;
    if content.len() != (oc * ic * ky * kx) as usize * elem_bytes {
        return Err(format!(
            "filter content size {} does not match its shape {fs:?}",
            content.len()
        ));
    }
    // Read elements in the tensor's declared memory order, then index
    // them logically: mem position -> logical dim tuple.
    let mem_shape = filter_ty.order.to_memory_order(&filter_ty.shape);
    let perm = filter_ty.order.to_permutation();
    let elem_at_logical = |l: &[i64]| -> usize {
        // strides of the memory layout in elements
        let mut strides = vec![1i64; mem_shape.len()];
        for i in (0..mem_shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * mem_shape[i + 1];
        }
        let mut m = 0i64;
        for (pos, &d) in perm.iter().enumerate() {
            m += l[d.0 as usize] * strides[pos];
        }
        m as usize
    };
    let read_elem = |o: i64, p: i64| -> Vec<u8> {
        // logical [o][i][y][x] with p = i*(ky*kx) + y*kx + x
        let i = p / (ky * kx);
        let y = (p % (ky * kx)) / kx;
        let x = p % kx;
        let idx = elem_at_logical(&[o, i, y, x]);
        content[idx * elem_bytes..(idx + 1) * elem_bytes].to_vec()
    };
    // flat [OC][K] with K = IC*KY*KX, padded K_end by `padding` zeros,
    // then reordered to NHWC ([OC][1][1][K] with C=OC innermost).
    let k = weights_element_count;
    let mut nhwc_bytes = Vec::with_capacity((oc * (k + padding)) as usize * elem_bytes);
    let mut flat: Vec<Vec<u8>> = Vec::with_capacity((oc * k) as usize);
    for o in 0..oc {
        for p in 0..k {
            flat.push(read_elem(o, p));
        }
    }
    // The NHWC memory order of [OC,1,1,K]: dims N=OC,H=1,W=1,C=K →
    // contiguous [OC][K]; the pad is on the C (innermost) tail.
    for o in 0..oc {
        for p in 0..k {
            nhwc_bytes.extend_from_slice(&flat[(o * k + p) as usize]);
        }
        for _ in 0..padding {
            nhwc_bytes.extend(std::iter::repeat(0u8).take(elem_bytes));
        }
    }
    let mut out_ty = NdType::new(
        Shape(aligned_shape),
        DimsOrder::NHWC,
        filter_ty.elem_type,
        filter_ty.mem_kind,
    );
    out_ty.quant = filter_ty.quant.clone();
    let new_const = create_op_at(
        ctx,
        crate::vpux::ir::OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{loc}.aligned")),
        pos,
    );
    ctx.set_attr(new_const, "content", Attribute::Bytes(nhwc_bytes.into()));
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new_const, def);
    Ok(ctx.op(new_const).results[0])
}

/// The non-const branch of alignConvWeightsTensor — split out of the
/// function above for clarity (const_utils.cpp:448-457: Reshape →
/// Expand(pad W) → LayoutCast(NHWC)).
#[allow(dead_code)]
fn align_conv_weights_tensor_non_const(
    ctx: &mut IrContext,
    loc: &str,
    orig_filter: ValueId,
    flat_shape: &[i64],
    aligned_shape: &[i64],
    padding: i64,
    filter_ty: &NdType,
    pos: InsertPos,
) -> ValueId {
    let reshape =
        crate::vpux::dialect::vpu::ops::create_reshape(ctx, pos, loc, orig_filter, flat_shape);
    let expand_ty = retyped(filter_ty, aligned_shape);
    let expand = create_op_at(
        ctx,
        crate::vpux::ir::OpName::new("VPU", "Expand"),
        vec![ctx.op(reshape).results[0]],
        vec![expand_ty.clone()],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(expand, "pad_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
    ctx.set_attr(
        expand,
        "pad_end",
        Attribute::IntArray(vec![0, 0, 0, padding]),
    );
    let nhwc_ty = retyped_order(&expand_ty, DimsOrder::NHWC);
    let layout_cast = create_op_at(
        ctx,
        crate::vpux::ir::OpName::new("VPU", "LayoutCast"),
        vec![ctx.op(expand).results[0]],
        vec![nhwc_ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(
        layout_cast,
        "dst_order",
        Attribute::Opaque("NHWC".to_string()),
    );
    ctx.op(layout_cast).results[0]
}

/// `alignDepthWiseWeightsTensor` (const_utils.cpp:396-423): the
/// depthwise (fIC==1 per group) filter flattened to
/// [OC, filtersPerInChan*KY*KX, 1, 1], padded to the alignment, NHWC.
/// The const path (getAlignedConstWeights, :288-308) does the
/// reorder(NCHW)→reshape→pad→reorder(NHWC) content chain; the non-const
/// path (:345-392, ShapeCast/PermuteCast/Concat chain) is loud — no
/// corpus depthwise conv carries a non-const filter.
pub fn align_depth_wise_weights_tensor(
    ctx: &mut IrContext,
    loc: &str,
    orig_filter: ValueId,
    pos: InsertPos,
) -> Result<ValueId, String> {
    let filter_ty = ctx.value(orig_filter).ty.clone();
    let fs = filter_ty.shape.raw();
    let (oc, filters_per_in_chan, ky, kx) = (fs[0], fs[1], fs[2], fs[3]);
    let alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&filter_ty.elem_type);
    let remainder = (filters_per_in_chan * ky * kx) % alignment;
    if remainder == 0 {
        // :409-411
        return Ok(orig_filter);
    }
    let padding = alignment - remainder;
    let flat_weight_channels_count = filters_per_in_chan * ky * kx;
    let _flat_shape = vec![oc, flat_weight_channels_count, 1, 1];
    let aligned_shape = vec![oc, flat_weight_channels_count + padding, 1, 1];

    let def = ctx.defining_op(orig_filter);
    let is_const = def
        .map(|d| ctx.op(d).name == crate::vpux::ir::OpName::new("const", "Declare"))
        .unwrap_or(false);
    if !is_const {
        // :345-391 `getAlignedNonConstWeights` — the op chain. The IE
        // stage's adjust-layouts wraps the conv filters in Reorders
        // (the OIYX/OYXI marshalling), so the NCE conversion sees
        // non-const filters; the chain re-flattens, pads, and
        // re-permutes them:
        //   ShapeCast [OC, IC*KY*KX, 1, 1] (orig order)
        //   -> PermuteCast NCHW -> Concat(zero pad [OC, padding, 1, 1],
        //   C) -> PermuteCast NHWC.
        let flat_shape: Vec<i64> = vec![oc, flat_weight_channels_count, 1, 1];
        // Step 1 (:349-353)
        let flat_ty = {
            let mut t = filter_ty.clone();
            t.shape = crate::vpux::ir::types::Shape(flat_shape.clone());
            t.strides = None;
            t
        };
        let shape_cast = crate::vpux::ir::create_op_at(
            ctx,
            crate::vpux::ir::OpName::new("IE", "ShapeCast"),
            vec![orig_filter],
            vec![flat_ty.clone()],
            Some(loc.to_string()),
            pos,
        );
        ctx.set_attr(shape_cast, "shape", Attribute::IntArray(flat_shape.clone()));
        let flat_val = ctx.op(shape_cast).results[0];
        // Step 2 (:355-362): PermuteCast to NCHW
        let perm1 = crate::vpux::dialect::ie::get_permutation_from_orders(
            &filter_ty.order,
            &crate::vpux::ir::types::DimsOrder::NCHW,
        );
        let mem_perm1 = crate::vpux::ir::types::DimsOrder::from_permutation(
            &perm1
                .iter()
                .map(|&p| crate::vpux::ir::types::Dim(p))
                .collect::<Vec<_>>(),
        )
        .map_err(|e| format!("alignDepthWiseWeightsTensor: the NCHW permute: {e}"))?;
        let pc1 = crate::vpux::dialect::ie::create_permute_cast(
            ctx,
            pos,
            loc,
            flat_val,
            crate::vpux::ir::types::DimsOrder::NCHW,
            mem_perm1,
        )?;
        let flat_nchw = ctx.op(pc1).results[0];
        // Step 3 (:364-374): the zero pad const [OC, padding, 1, 1]
        // NCHW (buildPadData :310-343 — the plain-elem arm; the
        // quantized arm's zero-point content is loud, no gated graph
        // reaches it)
        if filter_ty.quant.is_some() {
            return Err(
                "alignDepthWiseWeightsTensor non-const path: the quantized pad-content arm \
                 (const_utils.cpp:314-334, the zero-point bytes) is not translated"
                    .into(),
            );
        }
        let pad_shape = vec![oc, padding, 1, 1];
        let per_byte = ((filter_ty.elem_type.bit_width() + 7) / 8).max(1) as usize;
        let pad_bytes = vec![0u8; (oc * padding) as usize * per_byte];
        let pad_ty = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(pad_shape.clone()),
            crate::vpux::ir::types::DimsOrder::NCHW,
            filter_ty.elem_type,
            filter_ty.mem_kind,
        );
        let pad_const = crate::vpux::ir::create_op_at(
            ctx,
            crate::vpux::ir::OpName::new("const", "Declare"),
            vec![],
            vec![pad_ty],
            Some(loc.to_string()),
            pos,
        );
        // `Const::DeclareOp::create(builder, loc, padType,
        // ContentAttr::get(padAttr))` (:371-372) — a DENSE content attr,
        // not an opaque byte window. Load-bearing for the
        // OperationFolder's constant CSE (GreedyPatternRewriteDriver
        // :845-855 insertKnownConstant — const.Declare is ConstantLike):
        // the folder keys every such const on its content identity, so
        // the per-site [OC, padding, 1, 1] zero pads merge onto ONE per
        // (shape, elem) class at the next canonicalizer — the
        // LowerIE2VPU member-4 canonicalizer (conversion/pipelines.cpp
        // :32) that turns the reference's 36 per-site pads into the
        // shared pair its DHW-2 entry carries (r19-dhw2-bisect: cst_1688
        // [8192x15x1x1] + cst_1720 [2048x15x1x1]). The Opaque print
        // form kept the consts CSE-opaque — 36 surviving pads, the
        // blob's +4.85 MB const-pool excess class.
        ctx.set_attr(pad_const, "content", Attribute::Bytes(pad_bytes.into()));
        let pad_val = ctx.op(pad_const).results[0];
        // Step 4 (:376-378): Concat on C
        let value_range = vec![flat_nchw, pad_val];
        let concat_out = crate::vpux::passes::convert_pad_to_concat::infer_concat_out_type(
            ctx,
            &value_range,
            1,
        )?;
        let concat = crate::vpux::ir::create_op_at(
            ctx,
            crate::vpux::ir::OpName::new("IE", "Concat"),
            value_range,
            vec![concat_out],
            Some(loc.to_string()),
            pos,
        );
        ctx.set_attr(
            concat,
            "per_axis",
            Attribute::Int {
                value: 1,
                width: 64,
            },
        );
        let concat_val = ctx.op(concat).results[0];
        // Step 5 (:380-389): PermuteCast to NHWC
        let perm2 = crate::vpux::dialect::ie::get_permutation_from_orders(
            &crate::vpux::ir::types::DimsOrder::NCHW,
            &crate::vpux::ir::types::DimsOrder::NHWC,
        );
        let mem_perm2 = crate::vpux::ir::types::DimsOrder::from_permutation(
            &perm2
                .iter()
                .map(|&p| crate::vpux::ir::types::Dim(p))
                .collect::<Vec<_>>(),
        )
        .map_err(|e| format!("alignDepthWiseWeightsTensor: the NHWC permute: {e}"))?;
        let pc2 = crate::vpux::dialect::ie::create_permute_cast(
            ctx,
            pos,
            loc,
            concat_val,
            crate::vpux::ir::types::DimsOrder::NHWC,
            mem_perm2,
        )?;
        return Ok(ctx.op(pc2).results[0]);
    }
    let Some(def) = def else {
        return Err("no defining op for the filter".into());
    };
    // LFM ROUND 29: the payload at the filter's EXPRESSED element — the
    // reference composes the ContentAttr chain
    // (`weightsContentAttr.transform().reorder(NCHW).reshape(
    // flatWeightShape).padWithZero(...).reorder(NHWC)`,
    // const_utils.cpp:285-306) over the source's FULL content attr (the
    // dequant casts riding along) and materializes at the expressed
    // element; `const_bytes_at_type` is that chain reader on this
    // substrate (getValues<type.elem> through the const_dequantize
    // stamp — MILE-55). The RAW storage window (the pre-round form,
    // `const_payload_bytes` at `store_elem`'s width) dropped the chain:
    // the LFM temporal-conv kernels ([2048,1,1,3] u8-storage f16-typed,
    // the dequantize stamp) aligned to a 32,768-B u8-width payload
    // under the [2048,16,1,1] f16 type — the fused blobs materialized
    // [table][RAW QUANTIZED KERNEL] = 65,536 B where the golden carries
    // [table][DEQUANTIZED f16 KERNEL] = 98,304 B (the r29 pool decode's
    // ours-only 8 x 65,536 class vs the golden's 10 x 98,304).
    let content = crate::vpux::dialect::ie::const_bytes_at_type(ctx, def)
        .ok_or("const filter without a materializable content — cannot align")?;
    let store_elem =
        crate::vpux::dialect::ie::storage_elem_of(ctx, def).unwrap_or(filter_ty.elem_type);
    if store_elem.bit_width() < 8 && filter_ty.elem_type != store_elem {
        return Err(
            "alignDepthWiseWeightsTensor on a sub-byte storage filter: the bit-level \
             content repack is not translated"
                .into(),
        );
    }
    let elem_bytes = ((filter_ty.elem_type.bit_width() + 7) / 8) as usize;
    let total = (oc * filters_per_in_chan * ky * kx) as usize;
    if content.len() != total * elem_bytes {
        return Err(format!(
            "filter content size {} does not match its shape {fs:?}",
            content.len()
        ));
    }
    let mem_shape = filter_ty.order.to_memory_order(&filter_ty.shape);
    let perm = filter_ty.order.to_permutation();
    let mut strides = vec![1i64; mem_shape.len()];
    for i in (0..mem_shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * mem_shape[i + 1];
    }
    let elem_at_logical = |l: &[i64]| -> usize {
        let mut m = 0i64;
        for (p, &d) in perm.iter().enumerate() {
            m += l[d.0 as usize] * strides[p];
        }
        m as usize
    };
    // The NCHW-reordered flat content: logical [OC][flat IC] with the
    // flat index p = (ky*KX + kx)*filtersPerInChan + fic... the
    // reference's flat index over the filter's IC dim first
    // (dims [OC][IC][KY][KX] flattened on the trailing three).
    let mut nhwc_bytes =
        Vec::with_capacity((oc * (flat_weight_channels_count + padding)) as usize * elem_bytes);
    for o in 0..oc {
        for fic in 0..filters_per_in_chan {
            for y in 0..ky {
                for x in 0..kx {
                    let idx = elem_at_logical(&[o, fic, y, x]);
                    nhwc_bytes
                        .extend_from_slice(&content[idx * elem_bytes..(idx + 1) * elem_bytes]);
                }
            }
        }
        for _ in 0..padding {
            nhwc_bytes.extend(std::iter::repeat(0u8).take(elem_bytes));
        }
    }
    let mut out_ty = NdType::new(
        Shape(aligned_shape),
        DimsOrder::NHWC,
        filter_ty.elem_type,
        filter_ty.mem_kind,
    );
    out_ty.quant = filter_ty.quant.clone();
    let new_const = create_op_at(
        ctx,
        crate::vpux::ir::OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{loc}.aligned")),
        pos,
    );
    // LFM ROUND 29: the payload is the chain-materialized window at the
    // EXPRESSED element (the loops above run over `const_bytes_at_type`
    // bytes; the reference's padWithZero composes AFTER the source's
    // dequant casts, so the pads are true expressed-elem zeros) — the
    // storage/dequantize stamps must NOT ride along, or the downstream
    // chain readers (the emitter's const_bytes_at_type, the
    // FuseConstants concatenation) would materialize a second time.
    // The reference's aligned const carries the composed chain whose
    // materialization IS these bytes; this substrate's eager form.
    ctx.set_attr(new_const, "content", Attribute::Bytes(nhwc_bytes.into()));
    Ok(ctx.op(new_const).results[0])
}

fn retyped(ty: &NdType, shape: &[i64]) -> NdType {
    // The element type (storage class + quant decoration — the
    // reference's content transforms preserve the full element type)
    // carries into every derived tensor type.
    let mut out = NdType::new(
        Shape(shape.to_vec()),
        DimsOrder::from_num_dims(shape.len()),
        ty.elem_type,
        ty.mem_kind,
    );
    out.quant = ty.quant.clone();
    out
}

fn retyped_order(ty: &NdType, order: DimsOrder) -> NdType {
    let mut out = NdType::new(ty.shape.clone(), order, ty.elem_type, ty.mem_kind);
    out.quant = ty.quant.clone();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_nhwc(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::NHWC,
            ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        )
    }

    fn per_axis_quantile_filter(shape: Vec<i64>, zp: i64) -> NdType {
        let mut ty = f16_nhwc(shape);
        ty.elem_type = ElemType::U4;
        ty.quant = Some(std::rc::Rc::new(QuantizedType::UniformPerAxis {
            flags: 0,
            storage: crate::vpux::ir::types::QuantStorage::Quantile(
                crate::vpux::ir::types::QuantileType {
                    storage: ElemType::U4,
                    quantile: ElemType::F16,
                    quantiles: (0..8)
                        .map(|i| i as f64)
                        .chain((-8..0).map(|i| i as f64))
                        .collect(),
                    storage_min: None,
                    storage_max: None,
                },
            ),
            expressed: ElemType::F16,
            scales: vec![0.5, 0.25],
            zero_points: vec![zp, zp],
            quantized_dim: 0,
            storage_min: 0,
            storage_max: 15,
        }));
        ty
    }

    /// vpux::broadcast (algo.hpp:14-31): whole-vector replication to a
    /// multiple; a non-multiple size declines.
    #[test]
    fn broadcast_tiles_whole_vectors() {
        let mut v = vec![1i64, 2];
        broadcast(&mut v, 6).unwrap();
        assert_eq!(v, vec![1, 2, 1, 2, 1, 2]);
        let mut w = vec![0.5f64];
        broadcast(&mut w, 4).unwrap();
        assert_eq!(w, vec![0.5; 4]);
        let mut x = vec![1i64, 2];
        assert!(broadcast(&mut x, 3).is_err());
        let mut y = vec![1i64, 2, 3];
        assert!(broadcast(&mut y, 2).is_err());
    }

    /// ROUND-19 (LFM const-pool): the non-const DW filter pad consts
    /// CSE at the OperationFolder. `getAlignedNonConstWeights`
    /// (const_utils.cpp:371-372) creates each site's [OC, 15, 1, 1]
    /// zero pad as `ContentAttr::get(dense)` — a DENSE content
    /// identity, so the greedy driver's worklist-population CSE
    /// (GreedyPatternRewriteDriver.cpp:845-855 insertKnownConstant —
    /// const.Declare is ConstantLike) merges the per-site pads onto
    /// ONE per (shape, elem) class. Two sites' pads over the same
    /// filter shape must fold to a single const.
    #[test]
    fn dw_pad_consts_cse_at_the_folder() {
        use crate::vpux::ir::{InsertPos, OpBuilder, OpName};
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let body = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        // two non-const DW filters [2048, 1, 1, 1] (NCHW, f16) — e.g.
        // the LFM gating scales unpacked from a network parameter
        let f1 = ctx.add_block_arg(body, f16_nchw(vec![2048, 1, 1, 1]));
        let f2 = ctx.add_block_arg(body, f16_nchw(vec![2048, 1, 1, 1]));
        // the anchors the chain inserts before
        let mut b = OpBuilder::new(&mut ctx);
        let a1 = b.create(
            OpName::new("IE", "GroupConvolution"),
            vec![f1],
            vec![],
            body,
        );
        let a2 = b.create(
            OpName::new("IE", "GroupConvolution"),
            vec![f2],
            vec![],
            body,
        );
        let _ = b.create(OpName::new("func", "return"), vec![], vec![], body);
        align_depth_wise_weights_tensor(&mut ctx, "site_a", f1, InsertPos::Before(a1)).unwrap();
        align_depth_wise_weights_tensor(&mut ctx, "site_b", f2, InsertPos::Before(a2)).unwrap();

        // the two per-site pad consts, both byte-backed and identical
        let pads_before: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| {
                ctx.op(o).name == OpName::new("const", "Declare")
                    && ctx.value(ctx.op(o).results[0]).ty.shape.raw() == &[2048, 15, 1, 1]
            })
            .collect();
        assert_eq!(
            pads_before.len(),
            2,
            "one pad const per site before the CSE"
        );
        for p in &pads_before {
            assert!(
                ctx.op(*p)
                    .attrs
                    .get("content")
                    .and_then(|a| a.as_byte_slice())
                    .is_some(),
                "the pad const's content attr is the byte-backed DENSE form (ContentAttr::get)"
            );
        }

        // the OperationFolder's constant CSE (the canonicalizer's
        // worklist-population walk) merges the pair
        crate::vpux::passes::canonicalizer::folder_insert_known_constants(&mut ctx, body).unwrap();
        let pads_after: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| {
                ctx.op(o).name == OpName::new("const", "Declare")
                    && ctx.value(ctx.op(o).results[0]).ty.shape.raw() == &[2048, 15, 1, 1]
            })
            .collect();
        assert_eq!(
            pads_after.len(),
            1,
            "the per-site pads fold onto ONE shared const"
        );
    }

    fn f16_nchw(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::NCHW,
            ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        )
    }

    /// LFM ROUND 29 (the temporal-conv kernel class): the const-path
    /// alignment materializes the payload at the filter's EXPRESSED
    /// element — the reference composes the ContentAttr chain
    /// (`weightsContentAttr.transform().reorder(NCHW).reshape(
    /// flatWeightShape).padWithZero(...).reorder(NHWC)`,
    /// const_utils.cpp:285-306) over the source's dequant casts and
    /// materializes at getValues<f16>; a u8-storage f16-typed kernel
    /// (the const_dequantize stamp) aligns to the DEQUANTIZED,
    /// padded-to-16 f16 window — [OC,16,1,1] f16 bytes — with no
    /// storage/dequantize stamps riding along (the payload is final).
    /// The pre-round form read the RAW storage window at the storage
    /// width: [table][RAW u8 KERNEL] fused blobs of 65,536 B where the
    /// golden carries [table][DEQUANTIZED f16 KERNEL] = 98,304 B.
    #[test]
    fn dw_const_filter_aligns_at_the_expressed_elem() {
        use crate::vpux::ir::{InsertPos, OpBuilder, OpName};
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let body = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        // the source kernel: [4,1,1,3] f16-typed, u8 storage, the
        // per-OC dequantize stamp (quantized_dim 0, zp 0, scales x1/2/4/8)
        let mut kty = f16_nchw(vec![4, 1, 1, 3]);
        kty.quant = Some(std::rc::Rc::new(QuantizedType::UniformPerAxis {
            flags: 0,
            storage: crate::vpux::ir::types::QuantStorage::Elem(ElemType::U8),
            expressed: ElemType::F16,
            scales: vec![1.0, 2.0, 4.0, 8.0],
            zero_points: vec![0; 4],
            quantized_dim: 0,
            storage_min: 0,
            storage_max: 255,
        }));
        let spelling = kty.quant.as_ref().unwrap().to_mlir_string();
        let (anchor, k, p) = {
            let mut b = OpBuilder::new(&mut ctx);
            let anchor = b.create(OpName::new("IE", "GroupConvolution"), vec![], vec![], body);
            let k = b.create(OpName::new("const", "Declare"), vec![], vec![kty], body);
            // the corpus regression form: a PLAIN f16 const (no stamps)
            let p = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16_nchw(vec![2, 1, 1, 3])],
                body,
            );
            let _ = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (anchor, k, p)
        };
        // every OC carries the taps [1, 2, 3] in u8 storage
        ctx.set_attr(
            k,
            "content_bytes",
            crate::vpux::ir::Attribute::Bytes(vec![1u8, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3].into()),
        );
        ctx.set_attr(
            k,
            "storage_elem",
            crate::vpux::ir::Attribute::Str("U8".into()),
        );
        ctx.set_attr(
            k,
            "const_dequantize",
            crate::vpux::ir::Attribute::Str(spelling),
        );
        ctx.set_attr(
            k,
            "const_dequantize_shape",
            crate::vpux::ir::Attribute::IntArray(vec![4, 1, 1, 3]),
        );
        ctx.set_attr(
            p,
            "content_bytes",
            crate::vpux::ir::Attribute::Bytes(
                vec![0u8, 0x3C, 0, 0x40, 0, 0x42, 0, 0x3C, 0, 0x40, 0, 0x42].into(),
            ),
        );

        let kval = ctx.op(k).results[0];
        let aligned =
            align_depth_wise_weights_tensor(&mut ctx, "site", kval, InsertPos::Before(anchor))
                .unwrap();
        let def = ctx.defining_op(aligned).unwrap();
        let aty = ctx.value(aligned).ty.clone();
        assert_eq!(aty.shape.raw(), &[4, 16, 1, 1], "the aligned shape");
        assert_eq!(aty.elem_type, ElemType::F16);
        // the payload: per OC [tap0, tap1, tap2, 13 x 0.0] as f16
        let bytes = ctx
            .get_attr(def, "content")
            .and_then(|a| a.as_byte_slice())
            .expect("the aligned payload")
            .to_vec();
        assert_eq!(bytes.len(), 4 * 16 * 2, "the expressed-elem byte count");
        let f16_at = |i: usize| u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
        let f32_of = |h: u16| crate::vpux::dialect::ie::f16_bits_to_f32_pub(h);
        // OC0: 1.0 2.0 3.0 (scale 1), OC3: 8.0 16.0 24.0 (scale 8)
        assert!((f32_of(f16_at(0)) - 1.0).abs() < 1e-6);
        assert!((f32_of(f16_at(1)) - 2.0).abs() < 1e-6);
        assert!((f32_of(f16_at(2)) - 3.0).abs() < 1e-6);
        assert!((f32_of(f16_at(48)) - 8.0).abs() < 1e-6);
        assert!((f32_of(f16_at(49)) - 16.0).abs() < 1e-6);
        assert!((f32_of(f16_at(50)) - 24.0).abs() < 1e-6);
        // the 13 per-OC pads are TRUE expressed-elem zeros
        for i in 3..16 {
            assert_eq!(f16_at(i), 0, "OC0 pad {i}");
            assert_eq!(f16_at(48 + i), 0, "OC3 pad {i}");
        }
        // the stamps do NOT ride along — the payload is final (the
        // downstream chain readers must not materialize a second time)
        assert!(
            ctx.get_attr(def, "storage_elem").is_none()
                && ctx.get_attr(def, "const_dequantize").is_none(),
            "no storage/dequantize stamps on the aligned const"
        );
        // the corpus regression form: the PLAIN f16 const (no stamps)
        // aligns to the same window it did before the round — the
        // bytes move verbatim at the f16 width
        let pval = ctx.op(p).results[0];
        let aligned_p =
            align_depth_wise_weights_tensor(&mut ctx, "plain", pval, InsertPos::Before(anchor))
                .unwrap();
        let defp = ctx.defining_op(aligned_p).unwrap();
        let pbytes = ctx
            .get_attr(defp, "content")
            .and_then(|a| a.as_byte_slice())
            .expect("the plain aligned payload")
            .to_vec();
        assert_eq!(pbytes.len(), 2 * 16 * 2);
        assert_eq!(&pbytes[..6], &[0, 0x3C, 0, 0x40, 0, 0x42]);
        assert_eq!(&pbytes[32..38], &[0, 0x3C, 0, 0x40, 0, 0x42]);
    }

    /// extractScalesOrDefault: per-axis scales extracted verbatim,
    /// per-tensor the single scale, non-quantized the default.
    #[test]
    fn extract_scales_forms() {
        let filter = per_axis_quantile_filter(vec![4, 128, 1, 1], 3);
        let q = filter.quant.as_ref().unwrap();
        assert_eq!(extract_scales_or_default(Some(q)), vec![0.5, 0.25]);
        let uniform = QuantizedType::Uniform {
            flags: 0,
            storage: crate::vpux::ir::types::QuantStorage::Elem(ElemType::I8),
            expressed: ElemType::F16,
            scale: 0.125,
            zero_point: 0,
            storage_min: -128,
            storage_max: 127,
        };
        assert_eq!(extract_scales_or_default(Some(&uniform)), vec![0.125]);
        assert_eq!(extract_scales_or_default(None), vec![1.0]);
    }

    /// getWeightPtrStep on a ui4-quantile filter (the LLM graph's
    /// weight class): 128 elements x 4 bits = 64 bytes (the old
    /// bit_width/8 integer division returned 0).
    #[test]
    fn weight_ptr_step_sub_byte() {
        let filter = per_axis_quantile_filter(vec![4, 128, 1, 1], 0);
        assert_eq!(get_weight_ptr_step(&filter).unwrap(), 64);
        // a 6-element ui4 filter: 24 bits is not a whole byte — the
        // vpux Bit->Byte conversion throws (mem_size.hpp:121-129)
        let odd = per_axis_quantile_filter(vec![4, 6, 1, 1], 0);
        assert!(get_weight_ptr_step(&odd).is_err());
    }

    /// The per-axis zero-point patch (getWeightsTable:212-242): zp & 0x0F
    /// lands in the 4 MS bits of the weight pointer; the scale words
    /// carry the per-channel rescale through the f16-input float branch
    /// (arch37xx::getScale = toHex); the 4-entry-per-OC layout.
    #[test]
    fn weights_table_patches_zero_points() {
        let filter = per_axis_quantile_filter(vec![4, 128, 1, 1], 3);
        let in_ty = f16_nhwc(vec![1, 128, 1, 1]);
        let out_ty = f16_nhwc(vec![1, 4, 1, 1]);
        let table = get_weights_table(
            &in_ty.elem_type,
            None,
            &out_ty.elem_type,
            None,
            64,
            Some(&filter),
            4,
            None,
            None,
            get_ppe_converter_40xx(),
            get_bias_converter_40xx(),
        )
        .unwrap();
        assert_eq!(table.len(), 16);
        // oc 0: ptr 0 | (3 << 28); oc 1: ptr 64 | (3 << 28) — the
        // 2-entry zp vector tiles to OC=4 (whole-vector replication).
        assert_eq!(table[0], 3 << 28);
        assert_eq!(table[4], 64 | (3 << 28));
        assert_eq!(table[8], 128 | (3 << 28));
        // scale word: toHex(0.5) then toHex(0.25) tiled
        assert_eq!(table[2], to_hex(0.5));
        assert_eq!(table[6], to_hex(0.25));
        assert_eq!(table[10], to_hex(0.5));
        // no bias: the zero bias word (toHex(0.0) = 0)
        assert_eq!(table[3], 0);
    }

    /// The float-input bias division by the filter's per-channel scales
    /// (nce_sparsity.cpp:88-96): bias[oc] /= scales[oc] per-axis.
    #[test]
    fn bias_words_divide_by_filter_scales() {
        let filter = per_axis_quantile_filter(vec![4, 128, 1, 1], 0);
        let in_ty = f16_nhwc(vec![1, 128, 1, 1]);
        let out_ty = f16_nhwc(vec![1, 4, 1, 1]);
        let bias = [1.0f64, 1.0, 1.0, 1.0];
        let words = get_bias_words(
            &in_ty.elem_type,
            None,
            &out_ty.elem_type,
            None,
            Some(&filter),
            Some(&bias),
            get_bias_converter_40xx(),
            4,
        )
        .unwrap();
        // 1.0/0.5 = 2.0, 1.0/0.25 = 4.0, tiled
        assert_eq!(words[0], to_hex(2.0));
        assert_eq!(words[1], to_hex(4.0));
        assert_eq!(words[2], to_hex(2.0));
    }
}
