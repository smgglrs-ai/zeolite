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
//! - getEpsilon (:204-289) — the Clamp and the Add/Maximum const-splat
//!   arms (the LLM's `Constant_74402` [1,1,1] f32 eps);
//! - the main safeRunOnFunc walk (:944-1191): the reciprocal-Divide
//!   path with the optional trailing gamma Multiply (Multiply_1) and
//!   the Convert-wrapped gamma variant (:1149-1161), the default-gamma
//!   `matchPatternEndsWithDivideOp` arm (:1079-1090), and
//!   getValidatedGamma (:652-712) incl. the trailing-broadcast arm.
//!
//! LOUD on reach (recorded gaps, the no-silent-skip rule): the
//! ReduceSum pattern (isReduceSumPattern :350-633 — needs the
//! gamma-scale/eps-sum algebra), the TransposeRMSNormInfo arm
//! (:808-907 — the pre-normalization Transpose), the Select/Equal and
//! Multiply+Add epsilon arms (:230-287), and the Clamp epsilon arm's
//! f16-max bound is translated (type::float16 max = 65504).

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
const RMS: fn() -> OpName = || OpName::new("IE", "RMS");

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
    let bytes = match ctx.get_attr(op, "content_bytes") {
        Some(Attribute::Bytes(b)) => b,
        _ => None?,
    };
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
/// prevent-div-by-zero op. Translated: the Clamp single-sided arm and
/// the Add/Maximum const-splat arm (the LLM's own form). The Select
/// (Equal+Select) and Multiply(+Add) arms are loud (not translated).
fn get_epsilon(ctx: &IrContext, op: OpId) -> Result<Option<f64>, String> {
    if is_a(ctx, op, CLAMP()) {
        // :205-216 — single-sided with positive low end: the f16 max
        // bound (0.9 * 65504) and min >= 0.
        let min = ctx
            .get_attr(op, "min")
            .and_then(|a| match a {
                Attribute::Float(f) => Some(*f),
                _ => None,
            })
            .ok_or_else(|| "FuseRMSNorm: Clamp without a float min attr".to_string())?;
        let max = ctx
            .get_attr(op, "max")
            .and_then(|a| match a {
                Attribute::Float(f) => Some(*f),
                _ => None,
            })
            .ok_or_else(|| "FuseRMSNorm: Clamp without a float max attr".to_string())?;
        let almost_max = 0.9 * 65504.0;
        if max < almost_max || min < 0.0 {
            return Ok(None);
        }
        return Ok(Some(min));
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
    if is_a(ctx, op, SELECT()) || is_a(ctx, op, MULTIPLY()) {
        return Err(format!(
            "FuseRMSNorm at '{}': the {} epsilon arm (fuse_rms_norm.cpp:{}-{}) is not translated",
            loc_of(ctx, op),
            name_str(ctx, op),
            if is_a(ctx, op, SELECT()) { 230 } else { 260 },
            if is_a(ctx, op, SELECT()) { 259 } else { 287 }
        ));
    }
    Ok(None)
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
    let op = create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        Some(loc.to_string()),
        pos,
    );
    let n_bytes = bytes.len();
    ctx.set_attr(op, "content_bytes", Attribute::Bytes(bytes.into()));
    ctx.set_attr(
        op,
        "content",
        Attribute::Opaque(format!("Content({n_bytes} bytes)")),
    );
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
    ctx.set_attr(op, "content_bytes", Attribute::Bytes(broadcast.into()));
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, op, gamma_const);
    Ok(Some(ctx.op(op).results[0]))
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
            // isReduceSumPattern (:350-633) — the ReduceSum-based
            // normalization form (the gamma-scale/eps-sum algebra).
            return Err(format!(
                "FuseRMSNorm at '{}': the ReduceSum pattern (isReduceSumPattern, \
                 fuse_rms_norm.cpp:350-633) is not translated",
                loc_of(ctx, power)
            ));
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
    let mut epsilon: f64 = 0.000000001;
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
    // non-trailing TransposeRMSNormInfo arm is loud)
    let axes: Vec<i64> = ctx
        .get_attr(reduce_mean, "axes_value")
        .or_else(|| ctx.get_attr(reduce_mean, "axes"))
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let rm_input = ctx.op(reduce_mean).operands[0];
    let rm_input_shape = shape_of(ctx, rm_input);
    let Some(reduce_size) = get_reduced_size(&axes, &rm_input_shape) else {
        return Err(format!(
            "FuseRMSNorm at '{}': the TransposeRMSNormInfo arm (the non-trailing \
             reduction axis, fuse_rms_norm.cpp:808-907) is not translated",
            loc_of(ctx, power)
        ));
    };
    if layer_size != reduce_size {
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
