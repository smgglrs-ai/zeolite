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
//! The substrate has no quant::QuantizedType; every branch keyed on
//! quantized in/out/weights elem types is LOUD (Err) — the per-axis
//! zero-point patching, the rescaled-bias int32 range gate and the
//! QuantizationApproximation scale packing become reachable only when a
//! quantized ElemType lands.

use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, ValueId};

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
/// with the multiple-of-alignment assertion.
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
    Ok((weights.elem_type.bit_width() as i64 / 8 * weights_element_count) as i32)
}

/// nce_sparsity.cpp:916-937 `get5DWeightPtrStep` — the same rule on the
/// 5D (GOYXIC) filter shape the NCEMatMul path builds.
pub fn get_5d_weight_ptr_step(weights: &NdType) -> Result<i32, String> {
    let fs = weights.shape.raw();
    // DimsGroups5D::Filter: G=0, OC=1, KY=2, KX=3, IC=4
    let (ky, kx, ic) = (fs[2], fs[3], fs[4]);
    let conv_alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&weights.elem_type);
    let weights_element_count = ic * ky * kx;
    if weights_element_count % conv_alignment != 0 {
        return Err(format!(
            "NCEMatMul weights size must be a multiple of {conv_alignment} but got {weights_element_count}"
        ));
    }
    Ok((weights.elem_type.bit_width() as i64 / 8 * weights_element_count) as i32)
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
    out_elem: &ElemType,
    weights_elem: Option<&ElemType>,
    ppe_converter: fn(u8, i16, f64, &ElemType) -> Result<i32, String>,
    oc: usize,
    const_scale: Option<f64>,
) -> Result<Vec<i32>, String> {
    // extractScalesOrDefault — 1.0 for every non-quantized type; the
    // quantized per-axis extraction is loud (below).
    let scale_of = |e: Option<&ElemType>, what: &str| -> Result<f64, String> {
        match e {
            None => Ok(1.0),
            Some(t)
                if matches!(
                    t,
                    ElemType::F16 | ElemType::F32 | ElemType::BF16 | ElemType::F64
                ) =>
            {
                Ok(1.0)
            }
            Some(_) => Err(format!(
                "extractScalesOrDefault on {what}: quantized scales not translated"
            )),
        }
    };
    let in_s = scale_of(Some(in_elem), "inElemType")?;
    let w_s = scale_of(weights_elem, "weightsType")?;
    let out_s = scale_of(Some(out_elem), "outElemType")?;
    let const_multiply = const_scale.unwrap_or(1.0);
    let mut rescale = Vec::with_capacity(oc);
    for _ in 0..oc {
        rescale.push(w_s * in_s / out_s * const_multiply);
    }
    // QuantizationApproximation (the shift/mult pair) is only needed for
    // quantized inputs — the float path passes the raw rescale through
    // the converter. hpp:111-119: scalesType==nullptr (the legacy
    // format) ⇒ the approximation branch; for float inputs the converter
    // ignores shift/mult, so 0/1 are the pass-through values.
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
    out_elem: &ElemType,
    weights_elem: Option<&ElemType>,
    bias: Option<&[f64]>,
    bias_converter: fn(f64, &ElemType) -> Result<i32, String>,
    oc: usize,
) -> Result<Vec<i32>, String> {
    let is_quant = |e: &ElemType| {
        !matches!(
            e,
            ElemType::F16 | ElemType::F32 | ElemType::BF16 | ElemType::F64
        )
    };
    if let Some(b) = bias {
        if b.len() < oc {
            return Err(format!("bias size {} is less than OC {oc}", b.len()));
        }
        let in_q = is_quant(in_elem);
        let out_q = is_quant(out_elem);
        let weights_q = weights_elem.map(is_quant).unwrap_or(false);
        let is_quant_pair = in_q && out_q;
        let is_float_pair = !in_q && !out_q;
        if is_quant_pair || (in_q && !is_float_pair) {
            return Err(
                "getRescaledBias (quant-quant bias rescaling) not translated (no quantized ElemType)".into(),
            );
        }
        // isFloat || isFloatInQuantOut — the float-input path
        // (nce_sparsity.cpp:81-101). Quantized weights with float input
        // divide by the per-channel filter scales — loud.
        if weights_q {
            return Err(
                "per-channel filter-scale bias division not translated (no quantized ElemType)"
                    .into(),
            );
        }
        let mut out = Vec::with_capacity(oc);
        for oc_i in 0..oc {
            out.push(bias_converter(b[oc_i], in_elem)?);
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
    out_elem: &ElemType,
    weights_ptr_step: i32,
    weights_elem: Option<&ElemType>,
    oc: i64,
    bias: Option<&[f64]>,
    const_scale: Option<f64>,
    ppe_converter: fn(u8, i16, f64, &ElemType) -> Result<i32, String>,
    bias_converter: fn(f64, &ElemType) -> Result<i32, String>,
) -> Result<Vec<i32>, String> {
    // hasPerChannelWeights (getWeightsTable:212-224) — quantized
    // per-axis only; loud.
    if let Some(w) = weights_elem {
        if !matches!(
            w,
            ElemType::F16 | ElemType::F32 | ElemType::BF16 | ElemType::F64
        ) {
            return Err(
                "per-channel zero-point patching of the weight pointers not translated (no quantized ElemType)"
                    .into(),
            );
        }
    }
    let oc = oc as usize;
    let mut weights_ptr_offset: i32 = 0;
    let mut sparsity_ptr_offset: i32 = SPARSITY_PTR_WHEN_NO_SPARSITY;
    let scales = get_mult_shift(
        in_elem,
        out_elem,
        weights_elem,
        ppe_converter,
        oc,
        const_scale,
    )?;
    let bias_words = get_bias_words(in_elem, out_elem, weights_elem, bias, bias_converter, oc)?;
    let mut table = Vec::with_capacity(oc * WEIGHT_TABLE_NUM_ELEMENTS_PER_OC as usize);
    for oc_i in 0..oc {
        let weights_ptr = weights_ptr_offset & 0x0FFF_FFFF;
        let sparsity_ptr = sparsity_ptr_offset & 0x0FFF_FFFF;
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
    /// params.opOutputElemType (the adapted output element type).
    pub out_elem: ElemType,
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
        let weights_elem = self.weights.map(|w| &w.elem_type);
        get_weights_table(
            &self.in_elem,
            &self.out_elem,
            weight_ptr_step,
            weights_elem,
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
    ctx.set_attr(op, "content", Attribute::Bytes(bytes));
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
    let content = ctx
        .get_attr(def, "content")
        .and_then(|a| match a {
            Attribute::Bytes(b) => Some(b.clone()),
            _ => None,
        })
        .ok_or("const filter without a content window — cannot align")?;
    // The flat logical layout is [OC][IC*KY*KX] over the filter's
    // LOGICAL dims (reshape is logical-order preserving). Element size:
    let elem_bytes = (filter_ty.elem_type.bit_width() / 8) as usize;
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
    let out_ty = NdType::new(
        Shape(aligned_shape),
        DimsOrder::NHWC,
        filter_ty.elem_type,
        filter_ty.mem_kind,
    );
    let new_const = create_op_at(
        ctx,
        crate::vpux::ir::OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{loc}.aligned")),
        pos,
    );
    ctx.set_attr(new_const, "content", Attribute::Bytes(nhwc_bytes));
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
    let flat_shape = vec![oc, flat_weight_channels_count, 1, 1];
    let aligned_shape = vec![oc, flat_weight_channels_count + padding, 1, 1];

    let def = ctx.defining_op(orig_filter);
    let is_const = def
        .map(|d| ctx.op(d).name == crate::vpux::ir::OpName::new("const", "Declare"))
        .unwrap_or(false);
    if !is_const {
        return Err(
            "alignDepthWiseWeightsTensor non-const path (ShapeCast/PermuteCast/Concat chain) \
             not translated — no corpus depthwise conv has a non-const filter"
                .into(),
        );
    }
    let Some(def) = def else {
        return Err("no defining op for the filter".into());
    };
    let content = ctx
        .get_attr(def, "content")
        .and_then(|a| match a {
            Attribute::Bytes(b) => Some(b.clone()),
            _ => None,
        })
        .ok_or("const filter without a content window — cannot align")?;
    let elem_bytes = (filter_ty.elem_type.bit_width() / 8) as usize;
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
    let out_ty = NdType::new(
        Shape(aligned_shape),
        DimsOrder::NHWC,
        filter_ty.elem_type,
        filter_ty.mem_kind,
    );
    let new_const = create_op_at(
        ctx,
        crate::vpux::ir::OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{loc}.aligned")),
        pos,
    );
    ctx.set_attr(new_const, "content", Attribute::Bytes(nhwc_bytes));
    Ok(ctx.op(new_const).results[0])
}

fn retyped(ty: &NdType, shape: &[i64]) -> NdType {
    NdType::new(
        Shape(shape.to_vec()),
        DimsOrder::from_num_dims(shape.len()),
        ty.elem_type,
        ty.mem_kind,
    )
}

fn retyped_order(ty: &NdType, order: DimsOrder) -> NdType {
    NdType::new(ty.shape.clone(), order, ty.elem_type, ty.mem_kind)
}
