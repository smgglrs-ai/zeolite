//! FuseRMSNormPass — 1:1 (corpus-scoped) from
//! `dialect/IE/transforms/passes/fuse_rms_norm.cpp` (member 22 of the
//! DefaultHW IE pipeline, buildInitialTransformationsPipeline
//! IE/transforms/pipelines.cpp:152).
//!
//! THE MILE-3 OWNER of the IE-exit census's `IE.RMS 57`: the DeepSeek
//! genai quartet (`aten::pow/Power → aten::mean/ReduceMean →
//! aten::add/Add(eps) → aten::rsqrt/Sqrt → aten::rsqrt/Divide(1,·) →
//! aten::mul/Multiply (x·inv) → aten::mul/Multiply_1 (·gamma)` — 57
//! sites: 2 per layer + the final norm) fuses into `IE.RMS` at member
//! 22, BEFORE convert-precision-to-fp (member 55) ever sees the eps
//! Adds — the reference's insertEpsilonClamp has nothing to clamp on
//! this graph's RMS chain (our +57 Clamp delta was the missing-member
//! artifact), and member 89's convert-shape-to-4d never meets a
//! ReduceMean (the walk's member-89 stop was the SAME artifact).
//!
//! Translated arms (the LLM graph's own shapes, cited per block):
//! - getPowerOp (:113-154) — the x² Power and the x·x / mixed-input
//!   Multiply forms;
//! - getSqrtAndDivideOps (:156-188) — the ReLU skip, the Sqrt→Divide
//!   (1/sqrt) and the Power(-0.5) forms;
//! - getEpsilon (:204-289) — the Clamp, Add/Maximum const-splat, the
//!   Select (Equal+Select) and the Multiply(Cst_Scale)+Add arms;
//! - isReduceSumPattern (:350-633) — the ReduceSum-based normalization
//!   form: the gamma-scale/eps-sum algebra (toSumEpsMode :325-334),
//!   the FakeQuantize/DynamicDequantize dequant skip (:461-471), the
//!   DivideOp+AffineReshape in/out-reshape arm (:547-571), and the
//!   scale-Multiply folding (splat / non-splat vector / non-const
//!   gamma, :577-626);
//! - getValidatedGamma (:652-712) incl. the trailing-broadcast arm;
//! - getTransposeRMSNormInfo (:808-907) + the Transpose-arm rewrite
//!   (:1092-1114) — the pre-normalization Transpose (and the optional
//!   AffineReshape over it), with getGammaInfo (:765-784);
//! - the main safeRunOnFunc walk (:944-1191): the reciprocal-Divide
//!   path with the optional trailing gamma Multiply (Multiply_1) and
//!   the Convert-wrapped gamma variant (:1149-1161), the default-gamma
//!   `matchPatternEndsWithDivideOp` arm (:1079-1090).

use crate::vpux::dialect::ie::append_loc_str;
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const POWER: fn() -> OpName = || OpName::new("IE", "Power");
const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");
const REDUCE_MEAN: fn() -> OpName = || OpName::new("IE", "ReduceMean");
const REDUCE_SUM: fn() -> OpName = || OpName::new("IE", "ReduceSum");
const ADD: fn() -> OpName = || OpName::new("IE", "Add");
const SQRT: fn() -> OpName = || OpName::new("IE", "Sqrt");
const DIVIDE: fn() -> OpName = || OpName::new("IE", "Divide");
const CONVERT: fn() -> OpName = || OpName::new("IE", "Convert");
const AFFINE_RESHAPE: fn() -> OpName = || OpName::new("IE", "AffineReshape");
const UNSQUEEZE: fn() -> OpName = || OpName::new("IE", "Unsqueeze");
const RELU: fn() -> OpName = || OpName::new("IE", "ReLU");
const CLAMP: fn() -> OpName = || OpName::new("IE", "Clamp");
const MAXIMUM: fn() -> OpName = || OpName::new("IE", "Maximum");
const SELECT: fn() -> OpName = || OpName::new("IE", "Select");
const EQUAL: fn() -> OpName = || OpName::new("IE", "Equal");
const RESHAPE: fn() -> OpName = || OpName::new("IE", "Reshape");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const RMS: fn() -> OpName = || OpName::new("IE", "RMS");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");

/// std::numeric_limits<type::float16>::smallest_mixed_precision_eps
/// (vpux_utils float16.hpp:243: 0.000000001f) — the default epsilon,
/// carried exactly as the f32 the reference widens into its double.
const SMALLEST_MIXED_PRECISION_EPS: f64 = 1e-9f32 as f64;

/// vpux::isFloatEqual (utils/core/numeric.hpp:56-58).
fn is_float_equal(a: f64, b: f64) -> bool {
    (a - b).abs() <= f32::EPSILON as f64
}

/// getNonOneDim (core/tiling.cpp) — the INDICES of the non-1 dims.
fn non_one_dims(shape: &[i64]) -> Vec<usize> {
    shape
        .iter()
        .enumerate()
        .filter(|(_, &d)| d != 1)
        .map(|(i, _)| i)
        .collect()
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn ty_of(ctx: &IrContext, v: ValueId) -> NdType {
    ctx.value(v).ty.clone()
}

fn is_a(ctx: &IrContext, op: OpId, name: OpName) -> bool {
    ctx.op(op).name == name
}

fn name_str(ctx: &IrContext, op: OpId) -> String {
    ctx.op(op).name.to_string()
}

fn loc_of(ctx: &IrContext, op: OpId) -> String {
    ctx.op(op).loc.clone().unwrap_or_default()
}

/// The op's users in use order (mlir ResultValueUsersRange).
fn users_of(ctx: &IrContext, v: ValueId) -> Vec<OpId> {
    ctx.users(v)
}

fn has_one_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.users(v).len() == 1
}

fn first_user(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    users_of(ctx, v).into_iter().next()
}

/// isDimExpansionOp (:97-105): an AffineReshape whose non-1 dims
/// (VALUES) are unchanged (vpux::isNotDimExpansionReshape,
/// utils/shape_utils.cpp:10-20), or an Unsqueeze.
fn is_dim_expansion_op(ctx: &IrContext, op: OpId) -> bool {
    if is_a(ctx, op, AFFINE_RESHAPE()) {
        let in_shape = shape_of(ctx, ctx.op(op).operands[0]);
        let out_shape = shape_of(ctx, ctx.op(op).results[0]);
        let non_one = |s: &[i64]| -> Vec<i64> { s.iter().copied().filter(|&d| d != 1).collect() };
        return non_one(&in_shape) == non_one(&out_shape);
    }
    is_a(ctx, op, UNSQUEEZE())
}

/// Const::ContentAttr::isSplat + getSplatValue<float> — the byte-window
/// splat read (the substrate judgment mirrors fuse_scale's
/// const_splat_f32: the element width resolves from the byte count vs
/// the type's element count; 4 B/elem reads f32, 2 B/elem reads f16).
fn const_splat_f32(ctx: &IrContext, op: OpId) -> Option<f32> {
    if !is_a(ctx, op, OpName::new("const", "Declare")) {
        return None;
    }
    let bytes = ctx
        .get_attr(op, "content_bytes")
        .and_then(|a| a.as_byte_slice())?;
    let ty = &ctx.value(ctx.op(op).results[0]).ty;
    let elems = ty.shape.total_size().ok()? as usize;
    if elems == 0 || bytes.len() % elems != 0 {
        return None;
    }
    let per = bytes.len() / elems;
    let first = &bytes[..per];
    if !bytes.chunks(per).all(|c| c == first) {
        return None;
    }
    match per {
        4 => Some(f32::from_le_bytes([first[0], first[1], first[2], first[3]])),
        2 => Some(crate::vpux::dialect::ie::f16_bits_to_f32_pub(
            u16::from_le_bytes([first[0], first[1]]),
        )),
        _ => None,
    }
}

/// IE::getExponentSplatVal (dialect/IE/utils/power_utils.cpp:13-29):
/// the Power's exponent operand must be a splat const.
fn get_exponent_splat_val(ctx: &IrContext, power: OpId) -> Option<f32> {
    let exp = ctx.op(power).operands[1];
    let def = ctx.defining_op(exp)?;
    const_splat_f32(ctx, def)
}

/// getPowerOp (:113-154): the x² Power (one use, exponent splat 2.0)
/// or the x·x Multiply (one use, equal operands or one operand through
/// a single-use dim-expansion op equal to the other).
fn get_power_op(ctx: &IrContext, op: OpId) -> Option<OpId> {
    // the x^2 case
    if is_a(ctx, op, POWER()) && has_one_use(ctx, ctx.op(op).results[0]) {
        if let Some(e) = get_exponent_splat_val(ctx, op) {
            if is_float_equal(e as f64, 2.0) {
                return Some(op);
            }
        }
    }
    if !is_a(ctx, op, MULTIPLY()) || !has_one_use(ctx, ctx.op(op).results[0]) {
        return None;
    }
    let (i1, i2) = (ctx.op(op).operands[0], ctx.op(op).operands[1]);
    if i1 == i2 {
        return Some(op);
    }
    // skipDimExpansionParent (:123-131) — the mixed-input form
    let skip_dim_expansion_parent = |v: ValueId| -> Option<ValueId> {
        let def = ctx.defining_op(v)?;
        if is_dim_expansion_op(ctx, def) && has_one_use(ctx, ctx.op(def).results[0]) {
            Some(ctx.op(def).operands[0])
        } else {
            Some(v)
        }
    };
    if let Some(parent) = skip_dim_expansion_parent(i1) {
        if parent == i2 {
            return Some(op);
        }
    }
    if let Some(parent) = skip_dim_expansion_parent(i2) {
        if parent == i1 {
            return Some(op);
        }
    }
    None
}

/// getSqrtAndDivideOps (:156-188): through a single-use ReLU, then
/// either Sqrt→Divide (the 1/sqrt form — the Divide USER of the Sqrt)
/// or Power(-0.5). Returns the "divide" op of the pattern.
fn get_sqrt_and_divide_ops(ctx: &IrContext, op: OpId) -> Result<Option<OpId>, String> {
    // the handle_u16_fake_quantize ReLU skip (:162-167)
    if is_a(ctx, op, RELU()) {
        if !has_one_use(ctx, ctx.op(op).results[0]) {
            return Ok(None);
        }
        if let Some(u) = first_user(ctx, ctx.op(op).results[0]) {
            return get_sqrt_and_divide_ops(ctx, u);
        }
        return Ok(None);
    }
    // the 1/Sqrt(x) case (:170-176)
    if is_a(ctx, op, SQRT()) && has_one_use(ctx, ctx.op(op).results[0]) {
        if let Some(u) = first_user(ctx, ctx.op(op).results[0]) {
            if is_a(ctx, u, DIVIDE()) {
                return Ok(Some(u));
            }
        }
    }
    // the x^(-0.5) case (:179-185)
    if is_a(ctx, op, POWER()) && has_one_use(ctx, ctx.op(op).results[0]) {
        if let Some(e) = get_exponent_splat_val(ctx, op) {
            if is_float_equal(e as f64, -0.5) {
                return Ok(Some(op));
            }
        }
    }
    Ok(None)
}

/// getEpsilon (:204-289) — the epsilon value carried by the
/// prevent-div-by-zero op. All four arms translated: the Clamp
/// single-sided arm, the Add/Maximum const-splat arm, the Select
/// (Equal+Select) arm (:230-259) and the Multiply(Cst_Scale)+Add arm
/// (:260-287). Every arm returns an exactly-f32-widened value (the
/// reference's `float` return widened into the `double` epsilon).
fn get_epsilon(ctx: &IrContext, op: OpId) -> Result<Option<f64>, String> {
    if is_a(ctx, op, CLAMP()) {
        // :205-216 — single-sided with positive low end: the f16 max
        // bound (0.9 * 65504) and min >= 0.
        let min = attr_f64(ctx, op, "min")
            .ok_or_else(|| "FuseRMSNorm: Clamp without a float min attr".to_string())?;
        let max = attr_f64(ctx, op, "max")
            .ok_or_else(|| "FuseRMSNorm: Clamp without a float max attr".to_string())?;
        let almost_max = 0.9 * 65504.0;
        if max < almost_max || min < 0.0 {
            return Ok(None);
        }
        return Ok(Some(min as f32 as f64));
    }
    if is_a(ctx, op, ADD()) || is_a(ctx, op, MAXIMUM()) {
        // :217-229 — one operand is a splat const
        for &operand in &ctx.op(op).operands {
            if let Some(def) = ctx.defining_op(operand) {
                if let Some(v) = const_splat_f32(ctx, def) {
                    return Ok(Some(v as f64));
                }
            }
        }
        return Ok(None);
    }
    if is_a(ctx, op, SELECT()) {
        // :230-259 — Select(Equal(x, 0), epsilon, x): the condition is
        // an Equal, "then" is the epsilon const, "else" is the
        // ReduceMean/ReduceSum output.
        let ops = ctx.op(op).operands.clone();
        let Some(equal) = ctx.defining_op(ops[0]).filter(|&d| is_a(ctx, d, EQUAL())) else {
            return Ok(None);
        };
        debug_assert!(is_a(ctx, equal, EQUAL()));
        let Some(eps_const) = ctx.defining_op(ops[1]) else {
            return Ok(None);
        };
        if !is_a(ctx, eps_const, OpName::new("const", "Declare")) {
            return Ok(None);
        }
        let else_defines_reduce = ctx
            .defining_op(ops[2])
            .map(|d| is_a(ctx, d, REDUCE_MEAN()) || is_a(ctx, d, REDUCE_SUM()))
            .unwrap_or(false);
        if !else_defines_reduce {
            return Ok(None);
        }
        return Ok(const_splat_f32(ctx, eps_const).map(|v| v as f64));
    }
    if is_a(ctx, op, MULTIPLY()) {
        // :260-287 — Multiply(Cst_Scale) with an Add user carrying the
        // epsilon const: eps / scale.
        if !has_one_use(ctx, ctx.op(op).results[0]) {
            return Ok(None);
        }
        let Some(multiply_const) = get_multiply_const_operand(ctx, op) else {
            return Ok(None);
        };
        let Some(scale) = const_splat_f32(ctx, multiply_const) else {
            return Ok(None);
        };
        let Some(user) = first_user(ctx, ctx.op(op).results[0]) else {
            return Ok(None);
        };
        if !is_a(ctx, user, ADD()) {
            return Ok(None);
        }
        for &operand in &ctx.op(user).operands {
            if let Some(def) = ctx.defining_op(operand) {
                if let Some(v) = const_splat_f32(ctx, def) {
                    return Ok(Some((v / scale) as f64));
                }
            }
        }
        return Ok(None);
    }
    Ok(None)
}

/// A float-typed op attr in either substrate form: the parsed
/// `Attribute::Float` or the lit parser's opaque `x : f64`/`x : f32`
/// text (the generic attr-dict parse keeps undecorated floats opaque).
fn attr_f64(ctx: &IrContext, op: OpId, key: &str) -> Option<f64> {
    match ctx.get_attr(op, key) {
        Some(Attribute::Float(f)) => Some(*f),
        Some(Attribute::Opaque(text)) => {
            let num = text
                .trim()
                .strip_suffix(": f64")
                .or_else(|| text.trim().strip_suffix(": f32"))?
                .trim();
            num.parse::<f64>().ok()
        }
        _ => None,
    }
}

/// getMultiplyConstOperand (:107-111): the const.Declare operand of a
/// two-input op (operand 0 preferred).
fn get_multiply_const_operand(ctx: &IrContext, op: OpId) -> Option<OpId> {
    let ops = ctx.op(op).operands.clone();
    for v in ops {
        if let Some(def) = ctx.defining_op(v) {
            if is_a(ctx, def, OpName::new("const", "Declare")) {
                return Some(def);
            }
        }
    }
    None
}

/// getMultiplyScale (:291-308): a single-use Multiply with a splat
/// const operand — the splat value.
fn get_multiply_scale(ctx: &IrContext, op: OpId) -> Option<f32> {
    if !is_a(ctx, op, MULTIPLY()) || !has_one_use(ctx, ctx.op(op).results[0]) {
        return None;
    }
    let const_op = get_multiply_const_operand(ctx, op)?;
    const_splat_f32(ctx, const_op)
}

/// A const.Declare's full f32 element vector (Content::getValues
/// over the materialized window).
fn const_f32_values(ctx: &IrContext, op: OpId) -> Option<Vec<f32>> {
    let bytes = crate::vpux::dialect::ie::const_bytes_at_type(ctx, op)?;
    let ty = &ctx.value(ctx.op(op).results[0]).ty;
    let n = ty.shape.total_size().ok()? as usize;
    if n == 0 || bytes.len() < n * 4 {
        return None;
    }
    Some(
        (0..n)
            .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect(),
    )
}

/// toSumEpsMode (:325-334): the RMS kernel's "_SUM" variants skip the
/// divide-by-N (rsqrt(Sum(x^2)+eps)) — what the ReduceSum pattern
/// needs, since its gamma and eps are not pre-scaled by N.
fn to_sum_eps_mode(mode: &str) -> &'static str {
    match mode {
        "MAX" => "MAX_SUM",
        "CONDITIONAL_EPS" => "CONDITIONAL_EPS_SUM",
        _ => "ADD_SUM",
    }
}

/// getEpsModeFromOp (:311-319).
fn get_eps_mode_from_op(ctx: &IrContext, op: OpId) -> &'static str {
    if is_a(ctx, op, CLAMP()) || is_a(ctx, op, MAXIMUM()) {
        "MAX"
    } else if is_a(ctx, op, SELECT()) {
        "CONDITIONAL_EPS"
    } else {
        "ADD"
    }
}

/// getReducedSize (:190-202): the reduced axes must be the TRAILING
/// axes of the input (axis == rank − naxes + index); their product.
fn get_reduced_size(axes: &[i64], shape: &[i64]) -> Option<i64> {
    let mut size: i64 = 1;
    for (i, &axis) in axes.iter().enumerate() {
        if axis != (shape.len() - axes.len() + i) as i64 {
            return None;
        }
        size *= shape[axis as usize];
    }
    Some(size)
}

/// getSingleDimSize (:956-963): the op's output must have exactly one
/// non-1 dimension — its size (0 when the output is all-1s).
fn get_single_dim_size(ctx: &IrContext, op: OpId) -> i64 {
    let shape = shape_of(ctx, ctx.op(op).results[0]);
    let dims = non_one_dims(&shape);
    if dims.is_empty() {
        0
    } else {
        shape[dims[dims.len() - 1]]
    }
}

/// hasValidReduceMeanUsers (:974-996): 1 user, or exactly the
/// Equal+Select pair.
fn has_valid_reduce_mean_users(ctx: &IrContext, rm: OpId) -> bool {
    let users = users_of(ctx, ctx.op(rm).results[0]);
    if users.len() == 1 {
        return true;
    }
    if users.len() == 2 {
        let has_equal = users.iter().any(|&u| is_a(ctx, u, EQUAL()));
        let has_select = users.iter().any(|&u| is_a(ctx, u, SELECT()));
        return has_equal && has_select;
    }
    false
}

/// findPreventDivByZeroOp (:1008-1019): prefer Select; then
/// Add/Clamp/Maximum/Sqrt; else the first user.
fn find_prevent_div_by_zero_op(ctx: &IrContext, rm: OpId) -> Option<OpId> {
    let users = users_of(ctx, ctx.op(rm).results[0]);
    let mut fallback = None;
    for &u in &users {
        if is_a(ctx, u, SELECT()) {
            return Some(u);
        }
        if is_a(ctx, u, ADD())
            || is_a(ctx, u, CLAMP())
            || is_a(ctx, u, MAXIMUM())
            || is_a(ctx, u, SQRT())
        {
            fallback = Some(u);
        }
    }
    fallback.or(users.into_iter().next())
}

/// matchPatternEndsWithDivideOp (:719-726): the pattern's Divide
/// divides the HEAD op's input (x / sqrt — not the 1/sqrt form).
fn match_pattern_ends_with_divide_op(ctx: &IrContext, last: OpId, head: OpId) -> bool {
    is_a(ctx, last, DIVIDE()) && ctx.op(last).operands[0] == ctx.op(head).operands[0]
}

/// isValidReciprocalDivideOp (:729-742): a Divide whose FIRST input is
/// a splat const 1 (getSplatValue<int64_t> over the float storage —
/// the converted read).
fn is_valid_reciprocal_divide_op(ctx: &IrContext, op: OpId) -> bool {
    if !is_a(ctx, op, DIVIDE()) {
        return true;
    }
    match ctx.defining_op(ctx.op(op).operands[0]) {
        Some(def) => match const_splat_f32(ctx, def) {
            Some(v) => v as i64 == 1,
            None => false,
        },
        None => false,
    }
}

/// isBroadcastable (utils/broadcast_utils.hpp): dims broadcast when
/// equal or either is 1.
fn is_broadcastable(a: i64, b: i64) -> bool {
    a == 1 || b == 1 || a == b
}

/// The pass-materialized const (Const::createConst /
/// createGammaWithShape :635-640): an f32 const.Declare at `loc`.
fn create_const_f32(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    shape: Vec<i64>,
    values: &[f32],
) -> ValueId {
    let ty = NdType::new(
        Shape(shape.clone()),
        DimsOrder::from_num_dims(shape.len()),
        ElemType::F32,
        MemoryKind::DDR,
    );
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let base_ty_text = crate::vpux::lit::mlir::print_type(&ty);
    let op = create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        Some(loc.to_string()),
        pos,
    );
    let n_bytes = bytes.len();
    // ONE Arc, two attr references (the parser's form) — and the
    // byte-valued `content` gives the const STRUCTURAL identity
    // (ContentAttr::get(DenseElementsAttr), what Const::createConst
    // builds): OperationFolder's constant CSE merges two identical
    // pass-created gammas exactly as the reference's canonicalize
    // does (GreedyPatternRewriteDriver.cpp:843-866)
    let shared: std::sync::Arc<[u8]> = bytes.into();
    ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared.clone()));
    ctx.set_attr(op, "content", Attribute::Bytes(shared));
    let _ = n_bytes;
    // print fidelity (the reference's Const::createConst prints the
    // base type + transform list): this const IS its own base
    ctx.set_attr(op, "lit_base_type", Attribute::Opaque(base_ty_text));
    ctx.op(op).results[0]
}

/// createGamma (:337-348) — the splat 1/gammaScale form.
fn create_gamma_splat(
    ctx: &mut IrContext,
    pos: InsertPos,
    base_loc: &str,
    size: i64,
    gamma_scale: f64,
) -> Result<ValueId, String> {
    if gamma_scale == 0.0 {
        return Err("FuseRMSNorm: gammaScale must be non-zero (fuse_rms_norm.cpp:345)".into());
    }
    let weight = (1.0 / gamma_scale) as f32;
    Ok(create_const_f32(
        ctx,
        pos,
        &append_loc_str(base_loc, "const"),
        vec![size],
        &[weight],
    ))
}

/// createRMSOp (:744-758): a rank>1 gamma is reshaped to
/// [layerSize] first; the RMS keeps the head input's type and takes
/// the head op's input operand.
fn create_rms_op(
    ctx: &mut IrContext,
    pos: InsertPos,
    head: OpId,
    gamma: ValueId,
    layer_size: i64,
    epsilon: f64,
    eps_mode: &str,
) -> OpId {
    let mut gamma = gamma;
    if ctx.value(gamma).ty.shape.raw().len() != 1 {
        let ty = NdType::new(
            Shape(vec![layer_size]),
            DimsOrder::from_num_dims(1),
            ctx.value(gamma).ty.elem_type,
            MemoryKind::DDR,
        );
        let reshape = create_op_at(
            ctx,
            RESHAPE(),
            vec![gamma],
            vec![ty],
            Some(value_def_loc(ctx, gamma)),
            pos,
        );
        ctx.set_attr(reshape, "shape", Attribute::IntArray(vec![layer_size]));
        gamma = ctx.op(reshape).results[0];
    }
    let input = ctx.op(head).operands[0];
    let out_ty = ty_of(ctx, input);
    let rms = create_op_at(
        ctx,
        RMS(),
        vec![input, gamma],
        vec![out_ty],
        Some(append_loc_str(&loc_of(ctx, head), "rms")),
        pos,
    );
    ctx.set_attr(rms, "eps", Attribute::Float(epsilon));
    ctx.set_attr(
        rms,
        "eps_mode",
        Attribute::Opaque(format!("#IE.eps_mode<{eps_mode}>")),
    );
    rms
}

/// The value's producing-op location (for the pass-created reshape on
/// a multi-use gamma).
fn value_def_loc(ctx: &IrContext, v: ValueId) -> String {
    match ctx.value(v).def {
        crate::vpux::ir::ValueDef::OpResult { op, .. } => loc_of(ctx, op),
        _ => String::new(),
    }
}

/// getMultiplyGammaInput (:642-650).
fn get_multiply_gamma_input(
    ctx: &IrContext,
    multiply: OpId,
    normalized: ValueId,
) -> Option<ValueId> {
    let ops = ctx.op(multiply).operands.clone();
    if ops[0] == normalized {
        return Some(ops[1]);
    }
    if ops[1] == normalized {
        return Some(ops[0]);
    }
    None
}

fn auto_broadcast_is_numpy(ctx: &IrContext, op: OpId) -> bool {
    matches!(ctx.get_attr(op, "auto_broadcast"),
        Some(Attribute::Opaque(s)) if s.contains("NUMPY"))
}

/// getValidatedGamma (:652-712): the trailing gamma of the
/// normalization Multiply — validated against the reduced axis and the
/// input width; a width-1 const gamma broadcasts to the input width.
fn get_validated_gamma(
    ctx: &mut IrContext,
    pos: InsertPos,
    multiply: OpId,
    normalized: ValueId,
    reduce_size: i64,
    reduce_axis: i64,
    input_width: i64,
) -> Result<Option<ValueId>, String> {
    if !auto_broadcast_is_numpy(ctx, multiply) {
        return Ok(None);
    }
    if ty_of(ctx, ctx.op(multiply).results[0]) != ty_of(ctx, normalized) {
        return Ok(None);
    }
    let Some(gamma) = get_multiply_gamma_input(ctx, multiply, normalized) else {
        return Ok(None);
    };
    // :665-670 — the RMS kernel interprets gamma at the activation type
    if ctx.value(gamma).ty.elem_type != ctx.value(normalized).ty.elem_type {
        return Ok(None);
    }
    let gamma_shape = shape_of(ctx, gamma);
    let non_one = non_one_dims(&gamma_shape);
    let normalized_shape = shape_of(ctx, normalized);
    if gamma_shape.is_empty() || gamma_shape.len() > normalized_shape.len() || non_one.len() > 1 {
        return Ok(None);
    }
    if !non_one.is_empty() {
        if gamma_shape[non_one[0]] != reduce_size {
            return Ok(None);
        }
        let gamma_axis = non_one[0] as i64 + (normalized_shape.len() - gamma_shape.len()) as i64;
        if gamma_axis != reduce_axis {
            return Ok(None);
        }
    }
    let gamma_width = *gamma_shape.last().unwrap();
    if gamma_width == input_width || gamma_shape.iter().product::<i64>() == reduce_size {
        return Ok(Some(gamma));
    }
    if gamma_width != 1 || !is_broadcastable(gamma_width, input_width) {
        return Ok(None);
    }
    // :699-711 — the trailing-broadcast arm: a const gamma broadcast
    // along its last dim to the input width.
    let Some(gamma_const) = ctx.defining_op(gamma) else {
        return Ok(None);
    };
    if !is_a(ctx, gamma_const, OpName::new("const", "Declare")) {
        return Ok(None);
    }
    let Some(bytes) = crate::vpux::dialect::ie::const_bytes_at_type(ctx, gamma_const) else {
        return Ok(None);
    };
    let per = bytes.len() / gamma_shape.iter().product::<i64>().max(1) as usize;
    let mut new_shape = gamma_shape.clone();
    *new_shape.last_mut().unwrap() = input_width;
    let n = input_width as usize;
    let mut broadcast = Vec::with_capacity(bytes.len() / per * n);
    for _ in 0..n {
        broadcast.extend_from_slice(&bytes[..per]);
    }
    let ty = NdType::new(
        Shape(new_shape.clone()),
        DimsOrder::from_num_dims(new_shape.len()),
        ctx.value(gamma).ty.elem_type,
        MemoryKind::DDR,
    );
    let op = create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        Some(append_loc_str(&loc_of(ctx, multiply), "gamma_broadcast")),
        pos,
    );
    // the substrate reads the MATERIALIZED window; the reference's
    // print keeps the fold SYMBOLIC (`transformContentAttr().broadcast(
    // Dim, inputWidth)`, const/attributes/broadcast.cpp) — base shape
    // + window + the #const.Broadcast transform carry the print form
    ctx.set_attr(op, "content_bytes", Attribute::Bytes(broadcast.into()));
    ctx.set_attr(op, "lit_base_bytes", Attribute::Bytes(bytes.into()));
    ctx.set_attr(
        op,
        "lit_base_type",
        Attribute::Opaque(format!(
            "tensor<{}x{}>",
            gamma_shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x"),
            crate::vpux::lit::mlir::print_elem_spelling(ctx.value(gamma).ty.elem_type)
        )),
    );
    ctx.set_attr(
        op,
        "lit_transforms",
        Attribute::Opaque(format!(
            "[#const.Broadcast<{} : i64, {} : i64>]",
            gamma_shape.len() as i64 - 1,
            input_width
        )),
    );
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, op, gamma_const);
    Ok(Some(ctx.op(op).results[0]))
}

/// isReduceSumPattern (:350-633) — the ReduceSum-based normalization
/// form. The RMS kernel's "_SUM" eps modes skip the divide-by-N, so
/// gamma carries the scale algebra directly: a trailing
/// Multiply(Cst_Scale) folds into gamma as Cst_Scale/sqrt(N) (or the
/// plain 1/sqrt(N) when absent); a 1/N scale that already computes
/// the mean keeps the STANDARD modes with eps pre-divided by N.
#[allow(unused_assignments)]
fn is_reduce_sum_pattern(ctx: &mut IrContext, power: OpId, reduce_sum: OpId) -> Result<(), String> {
    // (:359-378) — 1 user, or exactly the Equal+Select pair
    let rs_result = ctx.op(reduce_sum).results[0];
    let users = users_of(ctx, rs_result);
    if users.len() > 2 {
        return Ok(());
    }
    let has_equal = users.iter().any(|&u| is_a(ctx, u, EQUAL()));
    let has_select = users.iter().any(|&u| is_a(ctx, u, SELECT()));
    if users.len() == 2 && !(has_equal && has_select) {
        return Ok(());
    }
    if users.is_empty() {
        return Ok(());
    }

    let power_input = ctx.op(power).operands[0];
    let power_input_shape = shape_of(ctx, power_input);
    let mut epsilon: f64 = SMALLEST_MIXED_PRECISION_EPS;
    let mut eps_mode = "ADD";
    let mut divide_op: Option<OpId> = None;
    let mut multiply_scale: Option<f32> = None;

    // (:388-396) — findReduceSumUser: prefer Select over Equal
    let reduce_sum_user = users
        .iter()
        .copied()
        .find(|&u| is_a(ctx, u, SELECT()))
        .unwrap_or(users[0]);

    // (:399) — both Sqrt->Divide and Power(-0.5) forms
    divide_op = get_sqrt_and_divide_ops(ctx, reduce_sum_user)?;

    // (:402-431) — tryGetSqrtAndDivideOps: through the epsilon op
    // (with dim-expansion skips), then through one more Add
    fn try_get_sqrt_and_divide(
        ctx: &IrContext,
        op: OpId,
        divide_op: &mut Option<OpId>,
    ) -> Result<bool, String> {
        let Some(mut next) = first_user(ctx, ctx.op(op).results[0]) else {
            return Ok(false);
        };
        if is_dim_expansion_op(ctx, next) {
            if !has_one_use(ctx, ctx.op(next).results[0]) {
                return Ok(false);
            }
            let Some(n) = first_user(ctx, ctx.op(next).results[0]) else {
                return Ok(false);
            };
            next = n;
        }
        *divide_op = get_sqrt_and_divide_ops(ctx, next)?;
        if divide_op.is_none() {
            if !is_a(ctx, next, ADD()) || !has_one_use(ctx, ctx.op(next).results[0]) {
                return Ok(false);
            }
            let Some(mut n2) = first_user(ctx, ctx.op(next).results[0]) else {
                return Ok(false);
            };
            if is_dim_expansion_op(ctx, n2) {
                if !has_one_use(ctx, ctx.op(n2).results[0]) {
                    return Ok(false);
                }
                let Some(n3) = first_user(ctx, ctx.op(n2).results[0]) else {
                    return Ok(false);
                };
                n2 = n3;
            }
            *divide_op = get_sqrt_and_divide_ops(ctx, n2)?;
            return Ok(divide_op.is_some());
        }
        Ok(true)
    }

    if divide_op.is_none() {
        let prevent = reduce_sum_user;
        if !has_one_use(ctx, ctx.op(prevent).results[0]) {
            return Ok(());
        }
        let Some(e) = get_epsilon(ctx, prevent)? else {
            return Ok(());
        };
        epsilon = e;
        eps_mode = get_eps_mode_from_op(ctx, prevent);
        if is_a(ctx, prevent, MULTIPLY()) {
            let Some(s) = get_multiply_scale(ctx, prevent) else {
                return Ok(());
            };
            multiply_scale = Some(s);
        }
        if !try_get_sqrt_and_divide(ctx, prevent, &mut divide_op)? {
            return Ok(());
        }
    }
    let Some(divide) = divide_op else {
        return Ok(());
    };

    // (:461-480) — skipDequantOpIfPresent / skipReshapeIfPresent
    let skip_dequant = |ctx: &IrContext, op: OpId| -> Option<OpId> {
        if !is_a(ctx, op, FAKE_QUANTIZE()) && !is_a(ctx, op, DYNAMIC_DEQUANTIZE()) {
            return Some(op);
        }
        if !has_one_use(ctx, ctx.op(op).results[0]) {
            return None;
        }
        let u = first_user(ctx, ctx.op(op).results[0])?;
        if is_a(ctx, u, MULTIPLY()) && get_multiply_const_operand(ctx, u).is_some() {
            Some(u)
        } else {
            None
        }
    };
    let skip_reshape = |ctx: &IrContext, op: OpId| -> Option<OpId> {
        if !is_a(ctx, op, AFFINE_RESHAPE()) {
            return Some(op);
        }
        if !has_one_use(ctx, ctx.op(op).results[0]) {
            return None;
        }
        first_user(ctx, ctx.op(op).results[0])
    };

    // (:482-503) — the reduced size + the gamma/eps algebra
    let axes: Vec<i64> = ctx
        .get_attr(reduce_sum, "axes_value")
        .or_else(|| ctx.get_attr(reduce_sum, "axes"))
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let rs_input = ctx.op(reduce_sum).operands[0];
    let rs_input_shape = shape_of(ctx, rs_input);
    let Some(reduce_size) = get_reduced_size(&axes, &rs_input_shape) else {
        return Ok(());
    };
    let computes_mean = multiply_scale
        .map(|s| is_float_equal((s * reduce_size as f32) as f64, 1.0))
        .unwrap_or(false);
    let (gamma_scale, epsilon_value, eps_mode_value) = if computes_mean {
        (
            1.0f32,
            (epsilon * multiply_scale.unwrap() as f64) as f32,
            eps_mode,
        )
    } else {
        (
            multiply_scale.unwrap_or(1.0).sqrt(),
            epsilon as f32,
            to_sum_eps_mode(eps_mode),
        )
    };

    // (:507-538) — opBeforeScale: the Divide's 1/sqrt form (first
    // input the splat-1 const) and the Power(-0.5) form both continue
    // through their self-normalize Multiply (past one AffineReshape)
    let mut op_before_scale = divide;
    if is_a(ctx, divide, DIVIDE()) {
        if let Some(def) = ctx.defining_op(ctx.op(divide).operands[0]) {
            if is_a(ctx, def, OpName::new("const", "Declare")) {
                if let Some(v) = const_splat_f32(ctx, def) {
                    if v as i64 == 1 {
                        if !has_one_use(ctx, ctx.op(divide).results[0]) {
                            return Ok(());
                        }
                        let Some(u) = first_user(ctx, ctx.op(divide).results[0]) else {
                            return Ok(());
                        };
                        let Some(sk) = skip_reshape(ctx, u) else {
                            return Ok(());
                        };
                        if !is_a(ctx, sk, MULTIPLY()) {
                            return Ok(());
                        }
                        op_before_scale = sk;
                    }
                }
            }
        }
    } else if is_a(ctx, divide, POWER()) {
        if !has_one_use(ctx, ctx.op(divide).results[0]) {
            return Ok(());
        }
        let Some(u) = first_user(ctx, ctx.op(divide).results[0]) else {
            return Ok(());
        };
        let Some(sk) = skip_reshape(ctx, u) else {
            return Ok(());
        };
        if !is_a(ctx, sk, MULTIPLY()) {
            return Ok(());
        }
        op_before_scale = sk;
    }
    if ctx.op(op_before_scale).operands[0] != power_input
        && ctx.op(op_before_scale).operands[1] != power_input
    {
        return Ok(());
    }

    // (:542-545) — the trailing scale Multiply (past a dequant op)
    let scale_multiply_op: Option<OpId> = if has_one_use(ctx, ctx.op(op_before_scale).results[0]) {
        match first_user(ctx, ctx.op(op_before_scale).results[0]) {
            Some(u) => match skip_dequant(ctx, u) {
                Some(m) if is_a(ctx, m, MULTIPLY()) => Some(m),
                _ => None,
            },
            None => None,
        }
    } else {
        None
    };

    // (:547-571) — the "DivideOp + AffineReshape" arm: the Divide's
    // user is an AffineReshape (keep_dims=false form) — reshape the
    // input to [1,1,N,C], RMS, reshape back
    if has_one_use(ctx, ctx.op(divide).results[0]) {
        if let Some(u) = first_user(ctx, ctx.op(divide).results[0]) {
            if is_a(ctx, u, AFFINE_RESHAPE()) && scale_multiply_op.is_none() {
                let pos = InsertPos::Before(op_before_scale);
                let gamma = create_gamma_splat(
                    ctx,
                    pos,
                    &loc_of(ctx, op_before_scale),
                    reduce_size,
                    gamma_scale as f64,
                )?;
                let rs_out_shape = shape_of(ctx, rs_result);
                let new_in_shape = vec![1, 1, *rs_out_shape.last().unwrap(), reduce_size];
                let in_ty = NdType::new(
                    Shape(new_in_shape.clone()),
                    DimsOrder::from_num_dims(4),
                    ty_of(ctx, power_input).elem_type,
                    MemoryKind::DDR,
                );
                let rms_out_ty = in_ty.clone();
                let in_reshape = create_op_at(
                    ctx,
                    RESHAPE(),
                    vec![power_input],
                    vec![in_ty],
                    Some(append_loc_str(&loc_of(ctx, power), "in_reshape")),
                    pos,
                );
                ctx.set_attr(in_reshape, "shape", Attribute::IntArray(new_in_shape));
                let in_reshape_res = ctx.op(in_reshape).results[0];
                let rms = create_op_at(
                    ctx,
                    RMS(),
                    vec![in_reshape_res, gamma],
                    vec![rms_out_ty],
                    Some(append_loc_str(&loc_of(ctx, power), "rms")),
                    pos,
                );
                ctx.set_attr(rms, "eps", Attribute::Float(epsilon_value as f64));
                ctx.set_attr(
                    rms,
                    "eps_mode",
                    Attribute::Opaque(format!("#IE.eps_mode<{eps_mode_value}>")),
                );
                let out_ty = ty_of(ctx, power_input);
                let out_reshape = create_op_at(
                    ctx,
                    RESHAPE(),
                    vec![ctx.op(rms).results[0]],
                    vec![out_ty],
                    Some(append_loc_str(&loc_of(ctx, power), "out_reshape")),
                    pos,
                );
                ctx.set_attr(
                    out_reshape,
                    "shape",
                    Attribute::IntArray(power_input_shape.clone()),
                );
                let old = ctx.op(op_before_scale).results[0];
                let new = ctx.op(out_reshape).results[0];
                ctx.replace_all_uses_with(old, new);
                return Ok(());
            }
        }
    }

    // (:573-575) — the scale-folding arms need a single reduce axis
    if axes.len() > 1 {
        return Ok(());
    }

    // (:577-626) — fold the scale Multiply into gamma
    let mut replace_op = op_before_scale;
    let mut scaled_values: Vec<f32> = Vec::new();
    let mut non_const_gamma: Option<ValueId> = None;
    let mut gamma_scale = gamma_scale;
    if let Some(sm) = scale_multiply_op {
        if let Some(const_op) = get_multiply_const_operand(ctx, sm) {
            let values = const_f32_values(ctx, const_op).unwrap_or_default();
            let splat = const_splat_f32(ctx, const_op);
            let match_splat = splat.map(|v| v != 0.0).unwrap_or(false);
            let n_elems = shape_of(ctx, ctx.op(const_op).results[0])
                .iter()
                .product::<i64>();
            let match_vec = !match_splat && gamma_scale != 0.0 && n_elems == reduce_size;
            if match_splat || match_vec {
                if match_splat {
                    gamma_scale /= splat.unwrap();
                } else {
                    // :590-594 — non-splat vector gamma: each element
                    // scaled by 1/gammaScale
                    scaled_values = values.iter().map(|v| v / gamma_scale).collect();
                }
                replace_op = sm;
            }
        } else if is_float_equal(gamma_scale as f64, 1.0) {
            // :600-621 — a non-constant gamma fuses when the selected
            // mode needs no gamma correction
            let ops = ctx.op(sm).operands.clone();
            let candidate = if ops[0] == ctx.op(op_before_scale).results[0] {
                ops[1]
            } else {
                ops[0]
            };
            let gamma_shape = shape_of(ctx, candidate);
            let non_one = non_one_dims(&gamma_shape);
            let is_trailing_vector = !gamma_shape.is_empty()
                && gamma_shape.len() <= power_input_shape.len()
                && non_one.len() <= 1
                && (non_one.is_empty() || non_one[non_one.len() - 1] == gamma_shape.len() - 1);
            let elem_ok = ctx.value(candidate).ty.elem_type == ty_of(ctx, power_input).elem_type;
            if is_trailing_vector && *gamma_shape.last().unwrap() == reduce_size && elem_ok {
                non_const_gamma = Some(candidate);
                replace_op = sm;
            }
        }
    }

    // (:624-632) — the RMS replaces the pattern endpoint
    let pos = InsertPos::Before(replace_op);
    let gamma = if let Some(g) = non_const_gamma {
        g
    } else if !scaled_values.is_empty() {
        create_const_f32(
            ctx,
            pos,
            &append_loc_str(&loc_of(ctx, replace_op), "const"),
            vec![reduce_size],
            &scaled_values,
        )
    } else {
        create_gamma_splat(
            ctx,
            pos,
            &loc_of(ctx, replace_op),
            reduce_size,
            gamma_scale as f64,
        )?
    };
    let out_ty = ty_of(ctx, power_input);
    let rms = create_op_at(
        ctx,
        RMS(),
        vec![power_input, gamma],
        vec![out_ty],
        Some(append_loc_str(&loc_of(ctx, power), "rms")),
        pos,
    );
    ctx.set_attr(rms, "eps", Attribute::Float(epsilon_value as f64));
    ctx.set_attr(
        rms,
        "eps_mode",
        Attribute::Opaque(format!("#IE.eps_mode<{eps_mode_value}>")),
    );
    let old = ctx.op(replace_op).results[0];
    let new = ctx.op(rms).results[0];
    ctx.replace_all_uses_with(old, new);
    Ok(())
}

/// getTransposeRMSNormInfo (:815-907) — the layout chain that moves the
/// reduction axis to the inner dimension: x -> Transpose ->
/// [AffineReshape] -> square op -> ReduceMean(keep_dims). The reduced
/// output axis must map one-to-one through the reshape and then to the
/// LAST input axis of the Transpose (RMS normalizes the inner dim).
struct TransposeRmsNormInfo {
    transpose: OpId,
    affine_reshape: Option<OpId>,
    reduce_size: i64,
    reduce_axis: i64,
}

/// The Transpose's order perm (out dim j <- in dim perm[j]).
fn transpose_perm(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    match ctx.get_attr(op, "order") {
        Some(Attribute::IntArray(p)) => Some(p.to_vec()),
        _ => None,
    }
}

fn get_transpose_rms_norm_info(
    ctx: &IrContext,
    square: OpId,
    divide: OpId,
    reduce_axes: &[i64],
) -> Option<TransposeRmsNormInfo> {
    if reduce_axes.len() != 1 {
        return None;
    }
    if !is_a(ctx, divide, DIVIDE()) {
        return None;
    }
    // (:826-843) — the square op's operand chain whose Transpose (or
    // AffineReshape-over-Transpose) output IS the Divide's numerator
    let numerator = ctx.op(divide).operands[0];
    let mut transpose: Option<OpId> = None;
    let mut affine: Option<OpId> = None;
    let mut normalized_input: Option<ValueId> = None;
    for &operand in &ctx.op(square).operands {
        let def = ctx.defining_op(operand);
        let (cand_affine, cand_transpose) = match def.filter(|&d| is_a(ctx, d, AFFINE_RESHAPE())) {
            Some(a) => (
                Some(a),
                ctx.defining_op(ctx.op(a).operands[0])
                    .filter(|&t| is_a(ctx, t, TRANSPOSE())),
            ),
            None => (None, def.filter(|&t| is_a(ctx, t, TRANSPOSE()))),
        };
        if let Some(t) = cand_transpose {
            let chain_out = match cand_affine {
                Some(a) => ctx.op(a).results[0],
                None => ctx.op(t).results[0],
            };
            if chain_out == numerator {
                normalized_input = Some(operand);
                transpose = Some(t);
                affine = cand_affine;
                break;
            }
        }
    }
    let transpose = transpose?;
    // (:844-851) — the order must be a permutation
    let perm = transpose_perm(ctx, transpose)?;
    let mut seen = vec![false; perm.len()];
    for &p in &perm {
        if p < 0 || p as usize >= perm.len() || seen[p as usize] {
            return None;
        }
        seen[p as usize] = true;
    }

    let reduce_axis = reduce_axes[0];
    let normalized_input = normalized_input?;
    let normalized_input_shape = shape_of(ctx, normalized_input);
    if reduce_axis < 0 || reduce_axis >= normalized_input_shape.len() as i64 {
        return None;
    }

    // (:859-886) — map the reduced axis through the AffineReshape
    let mut transpose_axis = reduce_axis;
    if let Some(a) = affine {
        let affine_in_shape = shape_of(ctx, ctx.op(a).operands[0]);
        let affine_out_shape = shape_of(ctx, ctx.op(a).results[0]);
        let dim_mapping = crate::vpux::dialect::ie::ar_dim_mapping(ctx, a).ok()?;
        if dim_mapping.len() != affine_in_shape.len()
            || reduce_axis >= affine_out_shape.len() as i64
        {
            return None;
        }
        let modified = [reduce_axis]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        if crate::vpux::dialect::ie::are_modified_axes_split_or_merged(
            &dim_mapping,
            &affine_in_shape,
            &affine_out_shape,
            &modified,
            false,
        ) {
            return None;
        }
        let inverted = crate::vpux::dialect::ie::invert_dim_mapping_with_axes_not_split_or_merged(
            &dim_mapping,
            &affine_in_shape,
            &affine_out_shape,
        );
        if reduce_axis >= inverted.len() as i64 {
            return None;
        }
        transpose_axis = inverted[reduce_axis as usize];
        if transpose_axis < 0
            || transpose_axis >= affine_in_shape.len() as i64
            || dim_mapping[transpose_axis as usize].len() != 1
            || dim_mapping[transpose_axis as usize][0] != reduce_axis
            || affine_in_shape[transpose_axis as usize] != affine_out_shape[reduce_axis as usize]
        {
            return None;
        }
    }

    // (:888-905) — the Transpose must move that axis to the LAST input
    // dim; the reduce size is over the mapped input axis
    let transpose_in_shape = shape_of(ctx, ctx.op(transpose).operands[0]);
    if transpose_axis < 0 || transpose_axis >= perm.len() as i64 {
        return None;
    }
    let mapped_axis = perm[transpose_axis as usize];
    if mapped_axis != transpose_in_shape.len() as i64 - 1 {
        return None;
    }
    let reduce_size = get_reduced_size(&[mapped_axis], &transpose_in_shape)?;
    Some(TransposeRmsNormInfo {
        transpose,
        affine_reshape: affine,
        reduce_size,
        reduce_axis,
    })
}
/// getGammaInfo (:765-784): the Divide's own trailing gamma multiply
/// when single-use, else the synthesized unit gamma.
fn get_gamma_info(
    ctx: &mut IrContext,
    normalized_op: OpId,
    reduce_size: i64,
    reduce_axis: i64,
) -> Result<(ValueId, OpId), String> {
    let default_gamma = |ctx: &mut IrContext| -> Result<(ValueId, OpId), String> {
        let pos = InsertPos::Before(normalized_op);
        let g = create_const_f32(
            ctx,
            pos,
            &append_loc_str(&loc_of(ctx, normalized_op), "const"),
            vec![reduce_size],
            &[1.0],
        );
        Ok((g, normalized_op))
    };
    if !has_one_use(ctx, ctx.op(normalized_op).results[0]) {
        return default_gamma(ctx);
    }
    let Some(user) = first_user(ctx, ctx.op(normalized_op).results[0]) else {
        return default_gamma(ctx);
    };
    if !is_a(ctx, user, MULTIPLY()) {
        return default_gamma(ctx);
    }
    let pos = InsertPos::Before(user);
    match get_validated_gamma(
        ctx,
        pos,
        user,
        ctx.op(normalized_op).results[0],
        reduce_size,
        reduce_axis,
        reduce_size,
    )? {
        Some(g) => Ok((g, user)),
        None => default_gamma(ctx),
    }
}

/// FuseRMSNormPass — safeRunOnFunc (:944-1191): the greedy walk over
/// the func's ops (the Power/Multiply roots of the pattern).
pub struct FuseRMSNormPass;

impl Pass for FuseRMSNormPass {
    fn name(&self) -> &'static str {
        "IE.fuse-rms-norm"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/fuse_rms_norm.cpp:48-1192"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let body = module.module_block();
        // mlir func->walk — post-order over the ops; the candidates are
        // the potential square ops (getPowerOp's domain: Power and
        // Multiply).
        let candidates: Vec<OpId> = module
            .walk_block(body)
            .into_iter()
            .filter(|&op| {
                let n = name_str(module, op);
                n == "IE.Power" || n == "IE.Multiply"
            })
            .collect();
        for op in candidates {
            fuse_rms_norm_site(module, op).map_err(|e| PassError {
                pass: "IE.fuse-rms-norm",
                message: e,
            })?;
        }
        Ok(())
    }
}

/// One walk-callback site (:947-1191). `Err` = a loud reach into an
/// un-translated arm; `Ok(())` = declined or fused.
fn fuse_rms_norm_site(ctx: &mut IrContext, op: OpId) -> Result<(), String> {
    let Some(power) = get_power_op(ctx, op) else {
        return Ok(());
    };
    let layer_size = get_single_dim_size(ctx, power);
    if layer_size == 0 {
        return Ok(());
    }
    let Some(first_user_of_power) = first_user(ctx, ctx.op(power).results[0]) else {
        return Ok(());
    };
    if !is_a(ctx, first_user_of_power, REDUCE_MEAN()) {
        if is_a(ctx, first_user_of_power, REDUCE_SUM()) {
            // (:998-1001) — hasValidReduceMeanUsers failed: the first
            // user is a ReduceSum → the ReduceSum pattern
            return is_reduce_sum_pattern(ctx, power, first_user_of_power);
        }
        return Ok(());
    }
    let reduce_mean = first_user_of_power;
    if !has_valid_reduce_mean_users(ctx, reduce_mean) {
        return Ok(());
    }
    let head = power;
    // :1021-1050 — find the divide op (through the epsilon op)
    let first = find_prevent_div_by_zero_op(ctx, reduce_mean)
        .ok_or_else(|| "FuseRMSNorm: ReduceMean without users".to_string())?;
    let mut divide_op = get_sqrt_and_divide_ops(ctx, first)?;
    // std::numeric_limits<float16>::smallest_mixed_precision_eps
    let mut epsilon: f64 = SMALLEST_MIXED_PRECISION_EPS;
    let eps_mode = get_eps_mode_from_op(ctx, first);
    if divide_op.is_none() {
        let prevent = first;
        if !has_one_use(ctx, ctx.op(prevent).results[0]) {
            return Ok(());
        }
        let Some(e) = get_epsilon(ctx, prevent)? else {
            return Ok(());
        };
        epsilon = e;
        let Some(mut next) = first_user(ctx, ctx.op(prevent).results[0]) else {
            return Ok(());
        };
        // :1039-1044 — skip the dimension expansion op if present
        if is_dim_expansion_op(ctx, next) {
            if !has_one_use(ctx, ctx.op(next).results[0]) {
                return Ok(());
            }
            let Some(n) = first_user(ctx, ctx.op(next).results[0]) else {
                return Ok(());
            };
            next = n;
        }
        divide_op = get_sqrt_and_divide_ops(ctx, next)?;
        if divide_op.is_none() {
            return Ok(());
        }
    }
    let divide = divide_op.unwrap();

    // :1052-1075 — the reduced size (the trailing-axes gate; the
    // non-trailing axis goes through the TransposeRMSNormInfo arm)
    let axes: Vec<i64> = ctx
        .get_attr(reduce_mean, "axes_value")
        .or_else(|| ctx.get_attr(reduce_mean, "axes"))
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let rm_input = ctx.op(reduce_mean).operands[0];
    let rm_input_shape = shape_of(ctx, rm_input);
    let transpose_info = match get_reduced_size(&axes, &rm_input_shape) {
        Some(rs) => {
            if layer_size != rs {
                return Ok(());
            }
            None
        }
        None => {
            // (:1056-1070) — the layout chain must be able to move the
            // axis to the inner dimension, and ReduceMean must keep dims
            let Some(info) = get_transpose_rms_norm_info(ctx, power, divide, &axes) else {
                return Ok(());
            };
            if !matches!(
                ctx.get_attr(reduce_mean, "keep_dims"),
                None | Some(Attribute::Bool(false))
            ) {
                // keep_dims — the unit-attr form prints bare
            } else {
                return Ok(());
            }
            Some(info)
        }
    };
    let reduce_size = match (&transpose_info, get_reduced_size(&axes, &rm_input_shape)) {
        (Some(info), _) => info.reduce_size,
        (None, Some(rs)) => rs,
        (None, None) => return Ok(()),
    };

    // :1092-1114 — the Transpose arm: RMS(transpose_input) ->
    // Transpose -> [AffineReshape] replaces the gamma endpoint
    if let Some(info) = &transpose_info {
        let (gamma, output_op) = get_gamma_info(ctx, divide, info.reduce_size, info.reduce_axis)?;
        let pos = InsertPos::Before(output_op);
        let rms = create_rms_op(
            ctx,
            pos,
            info.transpose,
            gamma,
            info.reduce_size,
            epsilon,
            eps_mode,
        );
        // the output Transpose (the original order)
        let trans_out_ty = ty_of(ctx, ctx.op(info.transpose).results[0]);
        let out_transpose = create_op_at(
            ctx,
            TRANSPOSE(),
            vec![ctx.op(rms).results[0]],
            vec![trans_out_ty],
            Some(append_loc_str(&loc_of(ctx, power), "transpose")),
            pos,
        );
        let perm = transpose_perm(ctx, info.transpose).unwrap_or_default();
        ctx.set_attr(out_transpose, "order", Attribute::IntArray(perm));
        let mut fused_output = ctx.op(out_transpose).results[0];
        // the optional output AffineReshape (the input reshape's
        // mapping + shape)
        if let Some(a) = info.affine_reshape {
            let dim_mapping = crate::vpux::dialect::ie::ar_dim_mapping(ctx, a).map_err(|e| e)?;
            let out_shape = shape_of(ctx, ctx.op(a).results[0]);
            let reshape = crate::vpux::dialect::ie::create_affine_reshape(
                ctx,
                pos,
                &append_loc_str(&loc_of(ctx, power), "reshape"),
                fused_output,
                &dim_mapping,
                &out_shape,
                DimsOrder::from_num_dims(out_shape.len()),
            );
            fused_output = ctx.op(reshape).results[0];
        }
        let old = ctx.op(output_op).results[0];
        ctx.replace_all_uses_with(old, fused_output);
        return Ok(());
    }

    // :1079-1090 — the pattern that ends with the Divide itself
    // (x / sqrt — the default-gamma arm)
    if match_pattern_ends_with_divide_op(ctx, divide, head) {
        let pos = InsertPos::Before(divide);
        let gamma = create_gamma_splat(ctx, pos, &loc_of(ctx, divide), reduce_size, 1.0)?;
        let rms = create_rms_op(ctx, pos, head, gamma, layer_size, epsilon, eps_mode);
        let old = ctx.op(divide).results[0];
        let new = ctx.op(rms).results[0];
        ctx.replace_all_uses_with(old, new);
        return Ok(());
    }

    // :1116-1124 — the reciprocal form: single-use divide, first
    // input the splat-1 const
    if !has_one_use(ctx, ctx.op(divide).results[0]) {
        return Ok(());
    }
    if !is_valid_reciprocal_divide_op(ctx, divide) {
        return Ok(());
    }

    // :1126-1143 — multiplyOp1 (the self-normalize multiply)
    let Some(multiply_op1) = first_user(ctx, ctx.op(divide).results[0]) else {
        return Ok(());
    };
    if !is_a(ctx, multiply_op1, MULTIPLY()) || get_single_dim_size(ctx, multiply_op1) != layer_size
    {
        return Ok(());
    }
    // matchesOrigInput (:1135-1142)
    let orig_inputs = match ctx.defining_op(ctx.op(power).operands[0]) {
        Some(d) if is_a(ctx, d, MULTIPLY()) => {
            let m = ctx.op(d).operands.clone();
            vec![m[0], m[1]]
        }
        _ => vec![ctx.op(power).operands[0]],
    };
    let m1_ops = ctx.op(multiply_op1).operands.clone();
    if !orig_inputs.contains(&m1_ops[0]) && !orig_inputs.contains(&m1_ops[1]) {
        return Ok(());
    }

    // :1147-1163 — the optional trailing gamma multiply (or the
    // Convert-wrapped variant)
    let mut head = head;
    let mut multiply_op2: Option<OpId> = None;
    let mut convert_op2: Option<OpId> = None;
    let convert_op1 = ctx
        .defining_op(ctx.op(power).operands[0])
        .filter(|&d| is_a(ctx, d, CONVERT()));
    if has_one_use(ctx, ctx.op(multiply_op1).results[0]) {
        if let Some(u) = first_user(ctx, ctx.op(multiply_op1).results[0]) {
            if is_a(ctx, u, MULTIPLY()) {
                multiply_op2 = Some(u);
            } else if is_a(ctx, u, CONVERT()) {
                convert_op2 = Some(u);
                if let (Some(c1), Some(c2)) = (convert_op1, convert_op2) {
                    if !users_of(ctx, ctx.op(c2).results[0]).is_empty() {
                        if let Some(u2) = first_user(ctx, ctx.op(c2).results[0]) {
                            if is_a(ctx, u2, MULTIPLY()) {
                                multiply_op2 = Some(u2);
                                head = c1;
                            }
                        }
                    }
                }
            }
        }
    }

    // :1164-1179 — the gamma
    let need_create_gamma = match multiply_op2 {
        None => true,
        Some(m2) => get_single_dim_size(ctx, m2) != layer_size,
    };
    let gamma = if need_create_gamma {
        let gamma_shape = shape_of(ctx, ctx.op(multiply_op1).results[0]);
        let pos = InsertPos::Before(multiply_op1);
        create_const_f32(
            ctx,
            pos,
            &append_loc_str(&loc_of(ctx, multiply_op1), "const"),
            gamma_shape,
            &[1.0],
        )
    } else {
        let m2 = multiply_op2.unwrap();
        let normalized = match convert_op2 {
            Some(c) => ctx.op(c).results[0],
            None => ctx.op(multiply_op1).results[0],
        };
        let input_shape = shape_of(ctx, ctx.op(power).operands[0]);
        let pos = InsertPos::Before(m2);
        match get_validated_gamma(
            ctx,
            pos,
            m2,
            normalized,
            layer_size,
            input_shape.len() as i64 - 1,
            *input_shape.last().unwrap(),
        )? {
            Some(g) => g,
            None => return Ok(()),
        }
    };

    // :1182-1190 — the RMS replaces the pattern endpoint
    let (replace_target, pos) = if need_create_gamma {
        (multiply_op1, InsertPos::Before(multiply_op1))
    } else {
        let m2 = multiply_op2.unwrap();
        (m2, InsertPos::Before(m2))
    };
    let rms = create_rms_op(ctx, pos, head, gamma, layer_size, epsilon, eps_mode);
    let old = ctx.op(replace_target).results[0];
    let new = ctx.op(rms).results[0];
    ctx.replace_all_uses_with(old, new);
    Ok(())
}
