//! `IE::createConvertSubtractToAddPass` — dialect/IE/transforms/
//! passes/convert_subtract_to_negative_add.cpp (344 l), 1:1. (The
//! cpp's FILE name is the pass's older identity — the ctor the
//! pipeline site calls is `createConvertSubtractToAddPass`
//! (pipelines.cpp:482) and the td id is `convert-subtract-to-add`
//! (passes.td:2290); the file kept its historical name.)
//!
//! STATUS (pass-coverage round 4, unit-block A): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:482), lit-arbitrated VERBATIM (21 Pass + 1
//! recorded parser finding over the ported 22-case file; the 50XX+
//! sibling does not run at the NPU4000 pin and is not ported), and the
//! wave4 translated pin flipped 151 -> 152.
//!
//! THE PATTERN (ConvertSubtractToDWConvAdd, :123-307) — the four
//! conversion scenarios the file's own diagrams carry:
//!  - Scenario 1/3: the subtract of a tensor and a (possibly-FQ'd)
//!    constant becomes Add(tensor, -const) — the constant RESCALED by
//!    -1.0 on its ContentAttr (the symbolic `#const.Rescale<-1.000000e
//!    +00 : f64>` stamp), re-FQ'd with the NEGATED bounds
//!    (createNewFq :55-71 — the low/high pairs SWAPPED and negated,
//!    `(v == 0) ? 0 : -v` so a zero stays +0.0).
//!  - Scenario 2: a splat/channel-sized constant FIRST input becomes
//!    the DW conv's BIAS (broadcast onto the channel axis when
//!    splat), the second input convolved by the -1.0 identity filter
//!    ([C,1,1,1], groups=C), the conv REPLACING the subtract outright
//!    (bias + (-1 * x) == const - x).
//!  - Scenario 4: a Multiply with a constant input at the second
//!    input keeps its const NEGATED inside the Multiply — Subtract(a,
//!    b*c) == Add(a, b*(-c)).
//!
//! THE GATE (shouldConvertSubtractOp, :73-117): the dynamic-shape
//! decline (E#171091), the integer/fp32 NCE declines, the broadcast
//! requirement (`needsBroadcast` — the type-equality form), the
//! channel-alignment expansion (`VPU::NCEInvariant::getAlignment`),
//! and the `hasMulWithConst` override that forces the conversion
//! through the Scenario-4 arm.
//!
//! THE CANONICALIZER PAIR: the reference RUN line is
//! `--convert-subtract-to-add --canonicalize`; the canonicalizer
//! contributes the OperationFolder const CSE/hoist (the CHECK-DAG
//! const blocks) and mlir's Commutative-trait operand sort
//! (`IE.Add(const, conv)` -> `IE.Add(conv, const)` —
//! SortCommutativeOperands, landed with this pass).
//!
//! THE DRIVER: mlir::walkAndApplyPatterns — the substrate's
//! drivers::walk_and_apply_patterns.
//!
//! THE RECORDED FINDING: @DynamicSubtract uses mlir's
//! `dense_resource` const form (the dialect_resources block) — the
//! substrate's parser declines it (ParseUnsupported); the case's own
//! CHECKs expect the subtract to STAND (the dynamic-shape decline),
//! so the finding is a parser gap, not a pass gap.

use crate::vpux::dialect::ie::append_loc_str;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::Shape;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const SUBTRACT: fn() -> OpName = || OpName::new("IE", "Subtract");
const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const CONST_DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// Dims4D::Act::C.
const ACT_C: usize = 1;

/// VPU::NCEInvariant::getAlignment (nce_invariant.cpp:135-138).
fn nce_alignment(elem: crate::vpux::ir::types::ElemType) -> i64 {
    (128 / i64::from(elem.bit_width())).max(16)
}

/// convert_subtract_to_negative_add.cpp:31-43 `getInputConstantOp` —
/// the constant BEHIND an input: a plain const, or the const feeding
/// an FQ.
fn get_input_constant_op(ctx: &IrContext, input: Option<ValueId>) -> Option<OpId> {
    let input = input?;
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name == FAKE_QUANTIZE() {
        return ctx
            .defining_op(ctx.op(def).operands[0])
            .filter(|&d| ctx.op(d).name == CONST_DECLARE());
    }
    if ctx.op(def).name == CONST_DECLARE() {
        return Some(def);
    }
    None
}

/// The splat value of a plain const window (Content::getSplatValue) —
/// None on a non-splat or a transform-bearing const (the rescale arm
/// only ever meets chain-free consts; a chain-bearing form declines
/// loudly, the recorded scope).
fn const_splat_f64(ctx: &IrContext, def: OpId) -> Option<f64> {
    if matches!(ctx.get_attr(def, "lit_transforms"), Some(_)) {
        return None;
    }
    let bytes = ctx
        .get_attr(def, "content_bytes")
        .and_then(|a| a.as_byte_slice())?;
    let elem = ctx.value(ctx.op(def).results[0]).ty.elem_type;
    let width = (elem.bit_width() / 8).max(1) as usize;
    if width == 0 || bytes.is_empty() || bytes.len() % width != 0 {
        return None;
    }
    if !bytes.chunks(width).all(|w| w == &bytes[..width]) {
        return None;
    }
    crate::vpux::lit::mlir::elem_to_f64(&bytes[..width], elem)
}

/// Const::createFloatConst — a materialized splat const at `shape`'s
/// element count (the full window; the printer's splat collapse prints
/// dense<value>).
fn create_float_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    shape: &[i64],
    elem: crate::vpux::ir::types::ElemType,
    value: f64,
) -> Result<ValueId, String> {
    let res_ty = crate::vpux::ir::types::NdType::new(
        Shape(shape.to_vec()),
        crate::vpux::ir::types::DimsOrder::from_num_dims(shape.len()),
        elem,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    let op = rw.create_before(anchor, CONST_DECLARE(), vec![], vec![res_ty]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    let one = crate::vpux::lit::mlir::f64_to_elem_bytes(value, elem)
        .ok_or_else(|| format!("ConvertSubtractToAdd: no byte form for {elem:?}"))?;
    let total: usize = shape.iter().product::<i64>().max(0) as usize;
    let bytes: Vec<u8> = one.repeat(total);
    let shared: std::sync::Arc<[u8]> = bytes.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    Ok(rw.ctx.op(op).results[0])
}

/// `transform().rescale(-1.0)` — the negated const: the base window
/// kept SYMBOLIC with the `#const.Rescale<-1.000000e+00 : f64>`
/// transform appended (the reference's LazyFolding print form; the
/// materialized content_bytes carries the negated window for the
/// value readers).
fn rescale_const_minus_one(
    rw: &mut PatternRewriter,
    anchor: OpId,
    decl: OpId,
) -> Result<ValueId, String> {
    if matches!(rw.ctx.get_attr(decl, "lit_transforms"), Some(_)) {
        return Err(
            "ConvertSubtractToAdd: rescale over a transform-bearing const is not translated \
             (no lit form reaches it)"
                .into(),
        );
    }
    let ty = rw.ctx.value(rw.ctx.op(decl).results[0]).ty.clone();
    let bytes = rw
        .ctx
        .get_attr(decl, "content_bytes")
        .and_then(|a| a.as_byte_arc())
        .ok_or("ConvertSubtractToAdd: the const has no readable content")?;
    let width = (ty.elem_type.bit_width() / 8).max(1) as usize;
    if width == 0 || bytes.len() % width != 0 {
        return Err("ConvertSubtractToAdd: the const content is malformed".into());
    }
    let mut new_bytes = Vec::with_capacity(bytes.len());
    for w in bytes.chunks(width) {
        let v = crate::vpux::lit::mlir::elem_to_f64(w, ty.elem_type)
            .ok_or("ConvertSubtractToAdd: the const element is unreadable")?;
        let scaled = -1.0 * v;
        let one = crate::vpux::lit::mlir::f64_to_elem_bytes(scaled, ty.elem_type)
            .ok_or("ConvertSubtractToAdd: no byte form for the rescaled element")?;
        new_bytes.extend_from_slice(&one);
    }
    let loc = rw.ctx.op(decl).loc.clone().unwrap_or_default();
    let neg = rw.create_before(anchor, CONST_DECLARE(), vec![], vec![ty]);
    rw.ctx.op_mut(neg).loc = Some(loc);
    let shared: std::sync::Arc<[u8]> = new_bytes.into();
    rw.ctx
        .set_attr(neg, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(neg, "content_bytes", Attribute::Bytes(shared));
    // the print metadata: the BASE window + the symbolic Rescale (the
    // substrate's parsed-const convention — see const_transforms)
    if let Some(w) = rw.ctx.get_attr(decl, "content_bytes").cloned() {
        rw.ctx.set_attr(neg, "lit_base_bytes", w);
    }
    if let Some(t) = rw.ctx.get_attr(decl, "lit_base_type").cloned() {
        rw.ctx.set_attr(neg, "lit_base_type", t);
    } else {
        rw.ctx.set_attr(
            neg,
            "lit_base_type",
            Attribute::Opaque(crate::vpux::lit::mlir::print_type(
                &rw.ctx.value(rw.ctx.op(decl).results[0]).ty,
            )),
        );
    }
    rw.ctx.set_attr(
        neg,
        "lit_transforms",
        Attribute::Opaque("[#const.Rescale<-1.000000e+00 : f64>]".into()),
    );
    // the FOLDER KEY (canonicalizer::content_attr_of reads it first):
    // the derived ContentAttr identity — base + the Rescale chain — so
    // the OperationFolder does not merge the negated const with a
    // value-equal plain const (the reference's ContentAttr keeps the
    // transform; an Attribute compare never equals a chainless one)
    let derived_key = crate::vpux::passes::canonicalizer::derived_content_attr(
        rw.ctx,
        decl,
        "#const.Rescale<-1.000000e+00 : f64>".to_string(),
    );
    rw.ctx.set_attr(neg, "content_attr", derived_key);
    Ok(rw.ctx.op(neg).results[0])
}

/// createNegativeFqVal (:45-53) — one negated FQ bound const: the
/// splat value negated (`(v == 0) ? 0 : -v` — a zero stays +0.0), at
/// the storage type [1,1,1,1].
fn create_negative_fq_val(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    fq_val: ValueId,
    elem: crate::vpux::ir::types::ElemType,
) -> Result<ValueId, String> {
    let val_const = rw
        .ctx
        .defining_op(fq_val)
        .filter(|&d| rw.ctx.op(d).name == CONST_DECLARE())
        .ok_or("ConvertSubtractToAdd: the FQ bound is not a constant")?;
    let in_value = const_splat_f64(rw.ctx, val_const)
        .ok_or("ConvertSubtractToAdd: the FQ bound constant is not splat")?;
    let negative_value = if in_value == 0.0 {
        0.0
    } else {
        -1.0 * in_value
    };
    create_float_const(rw, anchor, loc, &[1, 1, 1, 1], elem, negative_value)
}

/// createNewFq (:55-71) — the FQ over a NEGATED input: every bound
/// pair swapped-and-negated (inLow = -inputHigh, inHigh = -inputLow,
/// outLow = -outputHigh, outHigh = -outputLow).
fn create_new_fq(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    fq_input: ValueId,
    initial_fq_op: OpId,
) -> Result<ValueId, String> {
    let fq_operands = rw.ctx.op(initial_fq_op).operands.clone();
    if fq_operands.len() < 5 {
        return Err("ConvertSubtractToAdd: the FQ is malformed".into());
    }
    let fq_val_type = rw.ctx.value(fq_operands[2]).ty.elem_type;
    let in_low = create_negative_fq_val(
        rw,
        anchor,
        &append_loc_str(loc, "in_low"),
        fq_operands[2],
        fq_val_type,
    )?;
    let in_high = create_negative_fq_val(
        rw,
        anchor,
        &append_loc_str(loc, "in_high"),
        fq_operands[1],
        fq_val_type,
    )?;
    let out_low = create_negative_fq_val(
        rw,
        anchor,
        &append_loc_str(loc, "out_low"),
        fq_operands[4],
        fq_val_type,
    )?;
    let out_high = create_negative_fq_val(
        rw,
        anchor,
        &append_loc_str(loc, "out_high"),
        fq_operands[3],
        fq_val_type,
    )?;
    // IE::FakeQuantizeOp::create(appendLoc(loc, "new_fq"), ...)
    let out_ty = rw.ctx.value(fq_input).ty.clone();
    let fq = rw.create_before(
        anchor,
        FAKE_QUANTIZE(),
        vec![fq_input, in_low, in_high, out_low, out_high],
        vec![out_ty],
    );
    rw.ctx.op_mut(fq).loc = Some(append_loc_str(loc, "new_fq"));
    for key in ["levels_or_low_fp_type", "auto_broadcast"] {
        if let Some(a) = rw.ctx.get_attr(initial_fq_op, key).cloned() {
            rw.ctx.set_attr(fq, key, a);
        }
    }
    Ok(rw.ctx.op(fq).results[0])
}

/// shouldConvertSubtractOp (:73-117).
fn should_convert_subtract_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    if od.operands.len() < 2 {
        return false;
    }
    let (input1, input2) = (od.operands[0], od.operands[1]);
    let input1_type = ctx.value(input1).ty.clone();
    let input2_type = ctx.value(input2).ty.clone();
    let output_type = ctx.value(od.results[0]).ty.clone();

    // (:81-83) — E#171091: the dynamic-output decline
    if output_type.shape.raw().iter().any(|&d| d < 0) {
        return false;
    }
    // (:87-88) — the integer decline (Subtract on integers stays on
    // shave)
    let has_int_input = matches!(
        input1_type.elem_type,
        crate::vpux::ir::types::ElemType::I1
            | crate::vpux::ir::types::ElemType::I4
            | crate::vpux::ir::types::ElemType::U4
            | crate::vpux::ir::types::ElemType::I8
            | crate::vpux::ir::types::ElemType::I16
            | crate::vpux::ir::types::ElemType::I32
            | crate::vpux::ir::types::ElemType::I64
            | crate::vpux::ir::types::ElemType::U8
            | crate::vpux::ir::types::ElemType::U16
            | crate::vpux::ir::types::ElemType::U32
            | crate::vpux::ir::types::ElemType::U64
    ) || matches!(
        input2_type.elem_type,
        crate::vpux::ir::types::ElemType::I1
            | crate::vpux::ir::types::ElemType::I4
            | crate::vpux::ir::types::ElemType::U4
            | crate::vpux::ir::types::ElemType::I8
            | crate::vpux::ir::types::ElemType::I16
            | crate::vpux::ir::types::ElemType::I32
            | crate::vpux::ir::types::ElemType::I64
            | crate::vpux::ir::types::ElemType::U8
            | crate::vpux::ir::types::ElemType::U16
            | crate::vpux::ir::types::ElemType::U32
            | crate::vpux::ir::types::ElemType::U64
    );
    // (:91-92) — the fp32 decline (when the GroupConv form is needed)
    let has_fp32_input = input1_type.elem_type == crate::vpux::ir::types::ElemType::F32
        || input2_type.elem_type == crate::vpux::ir::types::ElemType::F32;
    let convert_group_conv = get_input_constant_op(ctx, Some(input2)).is_none();

    // (:97-99) — the broadcast requirement
    let needs_broadcast = (input1_type != input2_type)
        && ((input1_type != output_type && get_input_constant_op(ctx, Some(input1)).is_none())
            || (input2_type != output_type && get_input_constant_op(ctx, Some(input2)).is_none()));

    // (:103-104) — the channel-alignment expansion
    let alignment = nce_alignment(output_type.elem_type);
    let total: i64 = output_type.shape.raw().iter().product::<i64>();
    let needs_expansion = total % alignment != 0;

    // (:107-112) — the Multiply-with-constant override
    let mut has_mul_with_const = false;
    if let Some(mul_op) = ctx
        .defining_op(input2)
        .filter(|&d| ctx.op(d).name == MULTIPLY())
    {
        let mul_operands = ctx.op(mul_op).operands.clone();
        if mul_operands.len() >= 2
            && (get_input_constant_op(ctx, Some(mul_operands[0])).is_some()
                || get_input_constant_op(ctx, Some(mul_operands[1])).is_some())
        {
            has_mul_with_const = true;
        }
    }

    // (:114-116)
    let is_illegal_for_conversion = !has_mul_with_const
        && (has_int_input
            || needs_broadcast
            || needs_expansion
            || (has_fp32_input && convert_group_conv));
    !is_illegal_for_conversion
}

/// handleConstantInput (:206-223) — the Scenario-4 arm: the constant
/// rescaled by -1 (re-FQ'd when it sat behind an FQ), the Multiply
/// rebuilt over it at the "neg" loc, the Subtract becoming the Add
/// (the "as_add" loc).
#[allow(clippy::too_many_arguments)]
fn handle_constant_input(
    rw: &mut PatternRewriter,
    op: OpId,
    mul_op: OpId,
    input1: ValueId,
    sub_op_loc: &str,
    const_input_op: OpId,
    other_input: ValueId,
    maybe_fq_input: ValueId,
) -> Result<bool, String> {
    let mut negative_input = rescale_const_minus_one(rw, op, const_input_op)?;
    if let Some(fq_input) = rw
        .ctx
        .defining_op(maybe_fq_input)
        .filter(|&d| rw.ctx.op(d).name == FAKE_QUANTIZE())
    {
        negative_input = create_new_fq(
            rw,
            op,
            &rw.ctx.op(fq_input).loc.clone().unwrap_or_default(),
            negative_input,
            fq_input,
        )?;
    }
    // IE::MultiplyOp::create infers the NUMPY broadcast result type
    let negative_mul_out_ty = {
        let t1 = rw.ctx.value(negative_input).ty.clone();
        let t2 = rw.ctx.value(other_input).ty.clone();
        let mut ty = t1.clone();
        let n = t1.shape.rank().max(t2.shape.rank());
        let bc = (0..n)
            .map(|i| {
                let d1 = *t1.shape.raw().get(t1.shape.rank() - n + i).unwrap_or(&1);
                let d2 = *t2.shape.raw().get(t2.shape.rank() - n + i).unwrap_or(&1);
                if d1 == d2 {
                    d1
                } else if d1 == 1 {
                    d2
                } else {
                    d1
                }
            })
            .collect::<Vec<i64>>();
        ty.shape = Shape(bc);
        ty
    };
    let negative_mul = rw.create_before(
        op,
        MULTIPLY(),
        vec![negative_input, other_input],
        vec![negative_mul_out_ty],
    );
    rw.ctx.op_mut(negative_mul).loc =
        Some(crate::vpux::dialect::ie::take_op_loc(rw.ctx, mul_op, "neg"));
    {
        let key = "auto_broadcast";
        if let Some(a) = rw.ctx.get_attr(mul_op, key).cloned() {
            rw.ctx.set_attr(negative_mul, key, a);
        }
    }
    let add_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
    let add = rw.create_before(
        op,
        OpName::new("IE", "Add"),
        vec![input1, rw.ctx.op(negative_mul).results[0]],
        vec![add_ty],
    );
    rw.ctx.op_mut(add).loc = Some(append_loc_str(sub_op_loc, "as_add"));
    {
        let key = "auto_broadcast";
        if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
            rw.ctx.set_attr(add, key, a);
        }
    }
    let add_result = rw.ctx.op(add).results[0];
    rw.replace_op(op, &[add_result]);
    Ok(true)
}

/// ConvertSubtractToDWConvAdd (:123-307).
struct ConvertSubtractToDWConvAdd;

impl RewritePattern for ConvertSubtractToDWConvAdd {
    fn name(&self) -> &'static str {
        "ConvertSubtractToAddPass::ConvertSubtractToDWConvAdd"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_subtract_to_negative_add.cpp:123-307"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SUBTRACT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != SUBTRACT() {
            return Ok(false);
        }
        // (:189-191)
        if !should_convert_subtract_op(rw.ctx, op) {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        if operands.len() < 2 {
            return Ok(false);
        }
        let (input1, input2) = (operands[0], operands[1]);
        let sub_op_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let input1_shape = rw.ctx.value(input1).ty.shape.raw().to_vec();
        let input2_shape = rw.ctx.value(input2).ty.shape.raw().to_vec();
        // (:199-203) — the 4D gate
        if input1_shape.len() != 4 || input2_shape.len() != 4 {
            return Ok(false);
        }
        // (:205-230) — Scenario 4: the Multiply-with-constant arm
        if let Some(mul_op) = rw
            .ctx
            .defining_op(input2)
            .filter(|&d| rw.ctx.op(d).name == MULTIPLY())
        {
            let mul_operands = rw.ctx.op(mul_op).operands.clone();
            if mul_operands.len() >= 2 {
                // handleConstantInput (:206-223): the const rescaled by
                // -1 (re-FQ'd when it sat behind an FQ), the Multiply
                // rebuilt over it, the Subtract becoming the Add
                if let Some(const_input1_op) = get_input_constant_op(rw.ctx, Some(mul_operands[0]))
                {
                    return handle_constant_input(
                        rw,
                        op,
                        mul_op,
                        input1,
                        &sub_op_loc,
                        const_input1_op,
                        mul_operands[1],
                        mul_operands[0],
                    );
                }
                if let Some(const_input2_op) = get_input_constant_op(rw.ctx, Some(mul_operands[1]))
                {
                    return handle_constant_input(
                        rw,
                        op,
                        mul_op,
                        input1,
                        &sub_op_loc,
                        const_input2_op,
                        mul_operands[0],
                        mul_operands[1],
                    );
                }
            }
        }
        // (:232-238) — the bias legality of the FIRST input
        let output_type = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let output_shape = output_type.shape.raw().to_vec();
        let output_channel = output_shape[ACT_C];
        let const_input1_op = get_input_constant_op(rw.ctx, Some(input1));
        let fq_input1 = rw
            .ctx
            .defining_op(input1)
            .filter(|&d| rw.ctx.op(d).name == FAKE_QUANTIZE());
        let input1_total: i64 = input1_shape.iter().product();
        let is_legal_to_convert_constant_input1_to_bias = const_input1_op.is_some()
            && fq_input1.is_none()
            && (input1_total == 1 || input1_total == output_channel);
        // (:240-252) — the bias const (the broadcast onto the channel
        // axis for the splat form; the verbatim clone otherwise)
        let mut bias_input: Option<ValueId> = None;
        if is_legal_to_convert_constant_input1_to_bias {
            let base = const_input1_op.unwrap();
            let mut new_input1_shape = input1_shape.clone();
            new_input1_shape[ACT_C] = output_channel;
            let mut bias_ty = rw.ctx.value(input1).ty.clone();
            bias_ty.shape = Shape(new_input1_shape.clone());
            let bias = rw.create_before(op, CONST_DECLARE(), vec![], vec![bias_ty]);
            rw.ctx.op_mut(bias).loc = Some(sub_op_loc.clone());
            for key in ["content", "content_bytes"] {
                if let Some(a) = rw.ctx.get_attr(base, key).cloned() {
                    rw.ctx.set_attr(bias, key, a);
                }
            }
            // the print metadata: the base window + the composed chain
            // (the total==1 splat gains #const.Broadcast<1, OC>; the
            // channel-sized form keeps its own transforms verbatim)
            if input1_total == 1 {
                if let Some(w) = rw.ctx.get_attr(base, "content_bytes").cloned() {
                    rw.ctx.set_attr(bias, "lit_base_bytes", w);
                }
                if let Some(t) = rw.ctx.get_attr(base, "lit_base_type").cloned() {
                    rw.ctx.set_attr(bias, "lit_base_type", t);
                } else {
                    rw.ctx.set_attr(
                        bias,
                        "lit_base_type",
                        Attribute::Opaque(crate::vpux::lit::mlir::print_type(
                            &rw.ctx.value(rw.ctx.op(base).results[0]).ty,
                        )),
                    );
                }
                let transforms = match rw.ctx.get_attr(base, "lit_transforms") {
                    Some(Attribute::Opaque(t)) if !t.trim().is_empty() => {
                        let inner = t.trim().trim_start_matches('[').trim_end_matches(']');
                        format!("{inner}, ")
                    }
                    _ => String::new(),
                };
                let bcast_text = format!("#const.Broadcast<1 : i64, {output_channel} : i64>");
                rw.ctx.set_attr(
                    bias,
                    "lit_transforms",
                    Attribute::Opaque(format!("[{transforms}{bcast_text}]")),
                );
                // the FOLDER KEY (canonicalizer::content_attr_of reads
                // it first): the derived ContentAttr identity — base +
                // the Broadcast chain — so the OperationFolder does not
                // merge the bias const back into its own base (the
                // reference's ContentAttr carries the transform)
                let derived_key = crate::vpux::passes::canonicalizer::derived_content_attr(
                    rw.ctx, base, bcast_text,
                );
                rw.ctx.set_attr(bias, "content_attr", derived_key);
            } else {
                for key in [
                    "lit_base_bytes",
                    "lit_base_type",
                    "lit_transforms",
                    "lit_splat_count",
                ] {
                    if let Some(a) = rw.ctx.get_attr(base, key).cloned() {
                        rw.ctx.set_attr(bias, key, a);
                    }
                }
            }
            bias_input = Some(rw.ctx.op(bias).results[0]);
        }
        // (:254-295) — the negated second input
        let fq_input2 = rw
            .ctx
            .defining_op(input2)
            .filter(|&d| rw.ctx.op(d).name == FAKE_QUANTIZE());
        let mut negative_input: ValueId;
        if let Some(const_input2) = get_input_constant_op(rw.ctx, Some(input2)) {
            // (:257-261) — the rescaled const at "neg_cst"
            let neg = rescale_const_minus_one(rw, op, const_input2)?;
            rw.ctx.op_mut(rw.ctx.defining_op(neg).unwrap()).loc =
                Some(append_loc_str(&sub_op_loc, "neg_cst"));
            negative_input = neg;
        } else {
            // (:263-294) — the DW identity-filter conv
            let elem_type = output_type.elem_type;
            let input_c = input2_shape[ACT_C];
            let filter_shape = vec![input_c, 1, 1, 1];
            let mut filter = create_float_const(
                rw,
                op,
                &append_loc_str(&sub_op_loc, "conv_filter"),
                &filter_shape,
                elem_type,
                -1.0,
            )?;
            if let Some(fq2) = fq_input2 {
                // (:268-277) — the filter's own FQ ([-1, 0] — the
                // E#145633 note: FQ(-1,-1) triples the GroupConv
                // output)
                let low = create_float_const(rw, op, &sub_op_loc, &[1, 1, 1, 1], elem_type, -1.0)?;
                let high = create_float_const(rw, op, &sub_op_loc, &[1, 1, 1, 1], elem_type, 0.0)?;
                let fq_out_ty = rw.ctx.value(filter).ty.clone();
                let filter_fq = rw.create_before(
                    op,
                    FAKE_QUANTIZE(),
                    vec![filter, low, high, low, high],
                    vec![fq_out_ty],
                );
                rw.ctx.op_mut(filter_fq).loc = Some(sub_op_loc.clone());
                for key in ["levels_or_low_fp_type", "auto_broadcast"] {
                    if let Some(a) = rw.ctx.get_attr(fq2, key).cloned() {
                        rw.ctx.set_attr(filter_fq, key, a);
                    }
                }
                filter = rw.ctx.op(filter_fq).results[0];
            }
            // (:279-290) — the GroupConvolution (groups = C, the
            // identity kernel)
            let mut conv_operands = vec![input2, filter];
            if let Some(b) = bias_input {
                conv_operands.push(b);
            }
            let conv_ty = {
                let mut ty = rw.ctx.value(input2).ty.clone();
                let mut sh = ty.shape.raw().to_vec();
                sh[ACT_C] = input_c;
                ty.shape = Shape(sh);
                ty
            };
            let dw_conv = rw.create_before(
                op,
                OpName::new("IE", "GroupConvolution"),
                conv_operands,
                vec![conv_ty],
            );
            rw.ctx.op_mut(dw_conv).loc = Some(append_loc_str(&sub_op_loc, "as_gconv"));
            for (k, v) in [
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
                ("dilations", Attribute::IntArray(vec![1, 1])),
                (
                    "groups",
                    Attribute::Int {
                        value: input_c,
                        width: 64,
                    },
                ),
            ] {
                rw.ctx.set_attr(dw_conv, k, v);
            }
            negative_input = rw.ctx.op(dw_conv).results[0];
            // (:291-294) — the bias form replaces the subtract
            // outright (const + (-1 * x) == const - x)
            if bias_input.is_some() {
                rw.replace_op(op, &[negative_input]);
                return Ok(true);
            }
        }
        // (:297-299) — the re-FQ over the negated input
        if let Some(fq2) = fq_input2 {
            negative_input = create_new_fq(rw, op, &sub_op_loc, negative_input, fq2)?;
        }
        // (:301-306) — the Add (the post_op/clamp/padding attrs are
        // NOT carried — the reference passes nullptrs)
        let add_ty = output_type.clone();
        let add = rw.create_before(
            op,
            OpName::new("IE", "Add"),
            vec![input1, negative_input],
            vec![add_ty],
        );
        rw.ctx.op_mut(add).loc = Some(append_loc_str(&sub_op_loc, "add_out"));
        {
            let key = "auto_broadcast";
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(add, key, a);
            }
        }
        let add_result = rw.ctx.op(add).results[0];
        rw.replace_op(op, &[add_result]);
        Ok(true)
    }
}

/// ConvertSubtractToAddPass (:313-334).
pub struct ConvertSubtractToAddPass;

impl Pass for ConvertSubtractToAddPass {
    fn name(&self) -> &'static str {
        "IE.convert-subtract-to-add"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_subtract_to_negative_add.cpp:313-344 + pipelines.cpp:482"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertSubtractToDWConvAdd));
            // (:333) — walkAndApplyPatterns
            walk_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build_val(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        body: BlockId,
    ) -> ValueId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(name, operands, vec![t], body);
        ctx.op(op).results[0]
    }

    fn splat_const(ctx: &mut IrContext, shape: Vec<i64>, val: f64, body: BlockId) -> ValueId {
        let t = ty(shape, ElemType::F16);
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![t.clone()],
                body,
            )
        };
        let one = crate::vpux::lit::mlir::f64_to_elem_bytes(val, ElemType::F16).unwrap();
        let total: usize = t.shape.raw().iter().product::<i64>().max(0) as usize;
        let shared: std::sync::Arc<[u8]> = one.repeat(total).into();
        ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
        ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
        ctx.op(op).results[0]
    }

    fn subtract(ctx: &mut IrContext, i1: ValueId, i2: ValueId, out: NdType, body: BlockId) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(SUBTRACT(), vec![i1, i2], vec![out], body);
        ctx.set_attr(
            op,
            "auto_broadcast",
            Attribute::Opaque("#IE.auto_broadcast_type<NUMPY>".into()),
        );
        op
    }

    /// @SubtractWithConstAtSecondInputDiffShapes — Scenario 3: the
    /// const rescaled by -1 (the symbolic Rescale stamp), the Add
    /// over it.
    #[test]
    fn test_const_second_input() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 16, 32, 1], ElemType::F16),
            body,
        );
        let cst = splat_const(&mut ctx, vec![1, 16, 1, 1], 2.0, body);
        let op = subtract(
            &mut ctx,
            input,
            cst,
            ty(vec![1, 16, 32, 1], ElemType::F16),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSubtractToAddPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == SUBTRACT()));
        let add = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Add"))
            .unwrap();
        assert_eq!(ctx.op(add).operands[0], input);
        // the negated const: the Rescale stamp + the base window
        let neg_def = ctx.defining_op(ctx.op(add).operands[1]).unwrap();
        assert_eq!(
            ctx.get_attr(neg_def, "lit_transforms"),
            Some(&Attribute::Opaque(
                "[#const.Rescale<-1.000000e+00 : f64>]".into()
            ))
        );
        assert_eq!(
            ctx.get_attr(neg_def, "lit_base_type"),
            Some(&Attribute::Opaque("tensor<1x16x1x1xf16>".into()))
        );
    }

    /// @SubtractWithSplatConstAtFirstInputConvertToBias — Scenario 2:
    /// the splat first input becomes the conv BIAS (broadcast onto
    /// C), the second input convolved by the -1 identity filter, the
    /// conv replacing the subtract.
    #[test]
    fn test_splat_first_input_to_bias() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 16, 32, 32], ElemType::F16),
            body,
        );
        let cst = splat_const(&mut ctx, vec![1, 1, 1, 1], 2.0, body);
        let op = subtract(
            &mut ctx,
            cst,
            input,
            ty(vec![1, 16, 32, 32], ElemType::F16),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSubtractToAddPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == SUBTRACT()));
        assert!(!ops
            .iter()
            .any(|&o| ctx.op(o).name == OpName::new("IE", "Add")));
        let conv = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .unwrap();
        assert_eq!(ctx.op(conv).operands.len(), 3);
        assert_eq!(ctx.op(conv).operands[0], input);
        // the bias: the broadcast const
        let bias = ctx.op(conv).operands[2];
        assert_eq!(ctx.value(bias).ty.shape.raw(), &[1, 16, 1, 1]);
        let bias_def = ctx.defining_op(bias).unwrap();
        assert_eq!(
            ctx.get_attr(bias_def, "lit_transforms"),
            Some(&Attribute::Opaque(
                "[#const.Broadcast<1 : i64, 16 : i64>]".into()
            ))
        );
        // the filter: [16,1,1,1] at -1.0, groups = 16
        let filter = ctx.op(conv).operands[1];
        assert_eq!(ctx.value(filter).ty.shape.raw(), &[16, 1, 1, 1]);
        assert_eq!(
            ctx.get_attr(conv, "groups").and_then(|a| a.as_int()),
            Some(16)
        );
        // the return reads the conv
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(ret).operands, vec![ctx.op(conv).results[0]]);
    }

    /// @SubtractIntInput — the integer decline.
    #[test]
    fn test_decline_int() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 1, 128, 128], ElemType::I32),
            body,
        );
        let cst = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1, 1, 1, 1], ElemType::I32),
            body,
        );
        let op = subtract(
            &mut ctx,
            cst,
            input,
            ty(vec![1, 1, 128, 128], ElemType::I32),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSubtractToAddPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).contains(&op));
    }

    /// @NotConvertSubtractWithInputNeedsExpansion — the
    /// channel-alignment decline (16 % 16 != 0 fails, 57 does not).
    #[test]
    fn test_decline_expansion() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input1 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 10, 1, 57], ElemType::F16),
            body,
        );
        let input2 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 10, 1, 57], ElemType::F16),
            body,
        );
        let op = subtract(
            &mut ctx,
            input1,
            input2,
            ty(vec![1, 10, 1, 57], ElemType::F16),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSubtractToAddPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).contains(&op));
    }

    /// @ConvertSubtractWithConstantMultiplyInput — Scenario 4: the
    /// const negated INSIDE the multiply, the subtract becoming the
    /// add.
    #[test]
    fn test_mul_with_const() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input0 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 1, 1, 1], ElemType::F16),
            body,
        );
        let input1 = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 1, 1, 1], ElemType::F16),
            body,
        );
        let cst = splat_const(&mut ctx, vec![1, 1, 1, 1], 1.0, body);
        let mul = {
            let mut b = OpBuilder::new(&mut ctx);
            let m = b.create(
                MULTIPLY(),
                vec![input0, cst],
                vec![ty(vec![1, 1, 1, 1], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                m,
                "auto_broadcast",
                Attribute::Opaque("#IE.auto_broadcast_type<NUMPY>".into()),
            );
            m
        };
        let mul_out = ctx.op(mul).results[0];
        let op = subtract(
            &mut ctx,
            input1,
            mul_out,
            ty(vec![1, 1, 1, 1], ElemType::F16),
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSubtractToAddPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == SUBTRACT()));
        let add = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Add"))
            .unwrap();
        assert_eq!(ctx.op(add).operands[0], input1);
        // the rebuilt multiply: the negated const x input0
        let new_mul = ctx.defining_op(ctx.op(add).operands[1]).unwrap();
        assert_eq!(ctx.op(new_mul).name, MULTIPLY());
        let (neg_cst, other) = (ctx.op(new_mul).operands[0], ctx.op(new_mul).operands[1]);
        assert_eq!(other, input0);
        let neg_def = ctx.defining_op(neg_cst).unwrap();
        assert_eq!(
            ctx.get_attr(neg_def, "lit_transforms"),
            Some(&Attribute::Opaque(
                "[#const.Rescale<-1.000000e+00 : f64>]".into()
            ))
        );
    }
}
