//! `IE::createConvertDivideToMultiplyPass` — dialect/IE/transforms/
//! passes/convert_divide_to_multiply.cpp (546 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block B): COMPLETE —
//! registered (mod.rs), wired at the pinned
//! buildConvertToEfficientOps slot (pipelines.cpp:474 — the builder's
//! FIRST member), lit-arbitrated over the ported file, and the wave4
//! translated pin flipped. The corpus carries no IE.Divide (the
//! inventory doc's own record), so the pass is a corpus no-op and the
//! blob gates arbitrate the value-neutrality.
//!
//! THE FOUR PATTERNS (collectOpsAndApplyPatterns, :525-540):
//!  - `ConstDivisorRewriter` (:192-252, root const.Declare): a const
//!    feeding float Divides at the SECOND input is CLONED with its
//!    `transformContentAttr().scalarMultInverse()` chain appended, the
//!    Divide-only uses retargeted, and every such Divide replaced by
//!    Multiply(input1, inverse) at the "as_mul" loc
//!    (replaceUsesWithIf, :238-240 — the non-Divide users keep the
//!    original const).
//!  - `FakeQuantizeDivideRewriter` (:374-448, root IE.FakeQuantize):
//!    an FQ over a const with Divide users becomes a NEW const (the
//!    inverse chain) + a NEW FQ over it — the four bound consts
//!    rebuilt as plain splats at the original bounds' DECLARED types,
//!    the ranges recomputed (replaceWithNewFakeQuantizeOp :92-145:
//!    newIn = [min(0, min(inv)), max(0, max(inv))], newOut through the
//!    quantize-then-invert arithmetic) — with the Divide-only uses
//!    retargeted (createNewFQ :52-76).
//!  - `DequantizeDivideRewriter` (:450-523, root IE.Dequantize): a
//!    const-backed DQ with Divide users becomes the
//!    add(-zp)/cast-f32/inverse/rescale(2^storageBits)/add(newZp)/cast
//!    chain const (replaceWithNewDequantizeOp :147-190 — Uniform i8/u8
//!    quant only, the per-axis/f8/i4 forms decline) + a new DQ over it.
//!  - `NonConstDivisorRewriter` (:266-372, root IE.Divide): a large
//!    (>4096 elements) float Divide whose divisor is NOT a const/DQ
//!    becomes Divide(1, divisor) + Multiply(input1, inverse) — the
//!    arch37xx size-ratio threshold skipped at the NPU4000 pin
//!    (config::getArch <= NPU37XX gate, :282-293).
//!
//! THE VALUE MODEL: the chain-bearing consts (the lit's FQ weights and
//! DQ inputs carry [#const.Reshape/#const.CastElemType/#const.Add]
//! chains) are folded through the substrate's ContentAttr conventions
//! — the base window in content_bytes, the chain symbolic in
//! lit_transforms — with a transform-chain interpreter
//! (`folded_values`) materializing the values at each stage (cast
//! value-rounding for float sources, storage-reinterpret for the
//! quant casts, the f64 add/rescale/inverse arithmetic).

use crate::vpux::dialect::ie::{append_loc_str, take_op_loc};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, QuantizedType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::const_transforms::{parse_chain, Transform};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DIVIDE: fn() -> OpName = || OpName::new("IE", "Divide");
const MULTIPLY: fn() -> OpName = || OpName::new("IE", "Multiply");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");
const DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "Dequantize");
const CONST_DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// isFloatDivision (:39-42) — the Divide's OUTPUT element type.
fn is_float_division(ctx: &IrContext, divide: OpId) -> bool {
    let od = ctx.op(divide);
    od.results
        .first()
        .map(|&r| ctx.value(r).ty.elem_type.is_float())
        .unwrap_or(false)
}

/// isDivideUser (:45-50) — the user is a float Divide whose SECOND
/// input is defined by `orig`.
fn is_divide_user(ctx: &IrContext, orig: OpId, user: OpId) -> bool {
    if ctx.op(user).name != DIVIDE() {
        return false;
    }
    let od = ctx.op(user);
    if od.operands.len() < 2 {
        return false;
    }
    ctx.defining_op(od.operands[1]) == Some(orig) && is_float_division(ctx, user)
}

/// The Divide users of an ORIGINAL value (the noneOfUsersAreDivide
/// gates at :226-230 / :414-419 / :489-494 — replaceUsesWithIf's
/// predicate against the original producer).
fn orig_divide_users(ctx: &IrContext, value: ValueId, orig: OpId) -> Vec<OpId> {
    ctx.value(value)
        .uses
        .iter()
        .map(|u| u.op)
        .filter(|&user| is_divide_user(ctx, orig, user))
        .collect()
}

/// The Divide users of the NEW value (the early-inc loops over
/// newCstOp/newFqOp/newDqOp's users at :242-250 / :437-446 / :512-521 —
/// by construction of replaceUsesWithIf every user IS a Divide whose
/// second input is the new value; the cast is safe there).
fn divide_users_of_new(ctx: &IrContext, new_value: ValueId) -> Vec<OpId> {
    ctx.value(new_value)
        .uses
        .iter()
        .map(|u| u.op)
        .filter(|&user| {
            let od = ctx.op(user);
            od.name == DIVIDE()
                && od.operands.get(1) == Some(&new_value)
                && is_float_division(ctx, user)
        })
        .collect()
}

/// Retarget the uses of `from` that pass isDivideUser to `to`
/// (rewriter.replaceUsesWithIf, :71-73 / :85-87).
fn replace_divide_uses(ctx: &mut IrContext, from: ValueId, to: ValueId, orig: OpId) {
    let uses: Vec<(OpId, usize)> = ctx
        .value(from)
        .uses
        .iter()
        .map(|u| (u.op, u.operand))
        .collect();
    for (user, operand) in uses {
        if is_divide_user(ctx, orig, user) {
            crate::vpux::dialect::ie::set_operand(ctx, user, operand, to);
        }
    }
}

/// The element type a `#const.CastElemType<T>` transform names (None
/// on the quant spellings — the storage-reinterpret form carries no
/// plain elem).
fn cast_target_elem(arg: &str) -> Option<ElemType> {
    let t = arg.trim();
    let t = t.strip_prefix('!').unwrap_or(t);
    match t {
        "f16" => Some(ElemType::F16),
        "f32" => Some(ElemType::F32),
        "f64" => Some(ElemType::F64),
        "bf16" => Some(ElemType::BF16),
        "ui8" | "u8" => Some(ElemType::U8),
        "si8" | "i8" => Some(ElemType::I8),
        "ui4" | "u4" => Some(ElemType::U4),
        "si4" | "i4" => Some(ElemType::I4),
        "si32" | "i32" => Some(ElemType::I32),
        "si64" | "i64" => Some(ElemType::I64),
        "ui16" | "u16" => Some(ElemType::U16),
        "si16" | "i16" => Some(ElemType::I16),
        // everything else — the quant spellings AND their alias
        // references (`#const.CastElemType<!qElemType>`) — is the
        // integer STORAGE-REINTERPRET cast (values unchanged)
        _ => None,
    }
}

/// One element of a cast: the float targets round-trip through the
/// elem form; the integer targets round + clamp; the value stays a
/// f64 carrier.
fn cast_value(v: f64, target: ElemType) -> Option<f64> {
    if target.is_float() {
        // round-trip through the elem form (f16/f32 precision)
        let bytes = crate::vpux::lit::mlir::f64_to_elem_bytes(v, target)?;
        Some(crate::vpux::lit::mlir::elem_to_f64(&bytes, target).unwrap_or(v))
    } else {
        // the integer cast: round + clamp to the storage range
        let r = v.round();
        let (lo, hi) = match target {
            ElemType::U8 => (0f64, 255.0),
            ElemType::I8 => (-128.0, 127.0),
            ElemType::U4 => (0.0, 15.0),
            ElemType::I4 => (-8.0, 7.0),
            ElemType::I32 => (-2147483648.0, 2147483647.0),
            ElemType::U16 => (0.0, 65535.0),
            ElemType::I16 => (-32768.0, 32767.0),
            _ => (f64::MIN, f64::MAX),
        };
        Some(r.clamp(lo, hi))
    }
}

/// The folded VALUES of a const's window: the base bytes walked
/// through the transform chain (the ContentAttr LazyFolding model —
/// cast value-rounding, storage-reinterpret for the quant casts, the
/// f64 add/rescale/inverse arithmetic; SubView/Reshape/AffineReshape
/// are value-neutral for the splat reads this pass does). Returns the
/// per-element f64 values and the FINAL element type.
fn folded_values(ctx: &IrContext, decl: OpId) -> Option<(Vec<f64>, ElemType)> {
    let ty = ctx.value(ctx.op(decl).results[0]).ty.clone();
    let base_ty_text = match ctx.get_attr(decl, "lit_base_type") {
        Some(Attribute::Opaque(s)) => s.clone(),
        _ => crate::vpux::lit::mlir::print_type(&ty),
    };
    let base_ty = crate::vpux::lit::mlir::parse_type(&base_ty_text).ok()?;
    let base_elem = base_ty.elem_type;
    let bytes = ctx
        .get_attr(decl, "content_bytes")
        .and_then(|a| a.as_byte_slice())?;
    let width = (base_elem.bit_width() / 8).max(1) as usize;
    if width == 0 || bytes.is_empty() || bytes.len() % width != 0 {
        return None;
    }
    let mut values = Vec::with_capacity(bytes.len() / width);
    for chunk in bytes.chunks_exact(width) {
        values.push(crate::vpux::lit::mlir::elem_to_f64(chunk, base_elem)?);
    }
    // the symbolic splat: ONE element standing for the count
    let splat_count = ctx
        .get_attr(decl, "lit_splat_count")
        .and_then(|a| a.as_int())
        .unwrap_or(1);
    if values.len() == 1 && splat_count > 1 {
        values = vec![values[0]; splat_count as usize];
    }
    let mut elem = base_elem;
    let transforms = ctx
        .get_attr(decl, "lit_transforms")
        .and_then(|a| match a {
            Attribute::Opaque(t) => Some(parse_chain(t)),
            _ => None,
        })
        .unwrap_or_default();
    for t in transforms {
        match t {
            Transform::Reshape(_) | Transform::AffineReshape { .. } => {}
            Transform::SubView { .. } | Transform::PadWithZero { .. } => {}
            Transform::Other(text) => {
                let t = text.trim();
                if let Some(arg) = t
                    .strip_prefix("#const.CastElemType<")
                    .and_then(|r| r.strip_suffix('>'))
                {
                    // the plain elems cast; the quant spellings and
                    // their alias references are the storage-reinterpret
                    // (values unchanged)
                    if let Some(target) = cast_target_elem(arg) {
                        for v in values.iter_mut() {
                            *v = cast_value(*v, target)?;
                        }
                        elem = target;
                    }
                } else if let Some(arg) = t
                    .strip_prefix("#const.Add<")
                    .and_then(|r| r.strip_suffix('>'))
                {
                    let add: f64 = arg
                        .trim()
                        .strip_suffix(": f64")
                        .unwrap_or(arg.trim())
                        .trim()
                        .parse()
                        .ok()?;
                    for v in values.iter_mut() {
                        *v += add;
                    }
                } else if let Some(arg) = t
                    .strip_prefix("#const.Rescale<")
                    .and_then(|r| r.strip_suffix('>'))
                {
                    let s: f64 = arg
                        .trim()
                        .strip_suffix(": f64")
                        .unwrap_or(arg.trim())
                        .trim()
                        .parse()
                        .ok()?;
                    for v in values.iter_mut() {
                        *v *= s;
                    }
                } else if t == "#const.ScalarMultInverse" {
                    for v in values.iter_mut() {
                        if *v == 0.0 {
                            return None;
                        }
                        *v = 1.0 / *v;
                        // the inverse rounds at the content's element
                        // type (Content::scalarMultInverse stores back
                        // at the window's elem)
                        if elem.is_float() {
                            *v = cast_value(*v, elem)?;
                        }
                    }
                }
                // every other transform kind round-trips verbatim —
                // none reach the fixtures this pass folds
            }
        }
    }
    Some((values, elem))
}

/// Content::getSplatValue<float> — the folded window's value when all
/// elements agree.
fn const_splat_f64_folded(ctx: &IrContext, decl: OpId) -> Option<f64> {
    let (values, _) = folded_values(ctx, decl)?;
    let first = values.first()?;
    values.iter().all(|v| v == first).then_some(*first)
}

/// A plain splat const at `ty` (Const::createConst at the declared
/// type — no chain).
fn create_splat_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    ty: &NdType,
    value: f64,
) -> Result<ValueId, String> {
    let elem = ty.elem_type;
    let one = crate::vpux::lit::mlir::f64_to_elem_bytes(value, elem)
        .ok_or_else(|| format!("ConvertDivideToMultiply: no byte form for {elem:?}"))?;
    let total: usize = ty.shape.raw().iter().product::<i64>().max(0) as usize;
    let bytes: Vec<u8> = one.repeat(total);
    let op = rw.create_before(anchor, CONST_DECLARE(), vec![], vec![ty.clone()]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    let shared: std::sync::Arc<[u8]> = bytes.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    Ok(rw.ctx.op(op).results[0])
}

/// transformContentAttr().scalarMultInverse() over the FOLDED window —
/// the inverse computed at the folded elem type (Content's transform
/// stores back at the window's elem).
fn inverse_values(ctx: &IrContext, decl: OpId) -> Result<(Vec<f64>, ElemType), String> {
    let (values, elem) = folded_values(ctx, decl)
        .ok_or("ConvertDivideToMultiply: the const window is not foldable")?;
    let mut inverse = Vec::with_capacity(values.len());
    for &v in &values {
        if v == 0.0 {
            return Err("Cannot divide by zero (scalarMultInverse)".into());
        }
        let mut inv = 1.0 / v;
        if elem.is_float() {
            inv = cast_value(inv, elem).ok_or("ConvertDivideToMultiply: no inverse byte form")?;
        }
        inverse.push(inv);
    }
    Ok((inverse, elem))
}

/// The INVERSE const clone: the base window + the composed chain kept
/// SYMBOLIC (the reference's LazyFolding print), the MATERIALIZED
/// inverse window in content_bytes for the value readers, and the
/// derived ContentAttr folder key so the OperationFolder does not
/// merge the inverse with a value-equal plain const.
fn create_inverse_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    decl: OpId,
    append_transform: &str,
) -> Result<ValueId, String> {
    let ty = rw.ctx.value(rw.ctx.op(decl).results[0]).ty.clone();
    let (inverse, elem) = inverse_values(rw.ctx, decl)?;
    let width = (elem.bit_width() / 8).max(1) as usize;
    let mut bytes = Vec::with_capacity(inverse.len() * width);
    for &v in &inverse {
        let b = crate::vpux::lit::mlir::f64_to_elem_bytes(v, elem)
            .ok_or("ConvertDivideToMultiply: no inverse byte form")?;
        bytes.extend_from_slice(&b[..width.min(b.len())]);
    }
    let op = rw.create_before(anchor, CONST_DECLARE(), vec![], vec![ty]);
    rw.ctx.op_mut(op).loc = rw.ctx.op(decl).loc.clone();
    let shared: std::sync::Arc<[u8]> = bytes.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    // the print metadata: the BASE (pre-inverse) window + the composed
    // chain — lit_base_bytes when the decl carries one, else its own
    // content_bytes (the parsed consts' base window)
    let base_window = rw
        .ctx
        .get_attr(decl, "lit_base_bytes")
        .cloned()
        .or_else(|| rw.ctx.get_attr(decl, "content_bytes").cloned());
    if let Some(w) = base_window {
        rw.ctx.set_attr(op, "lit_base_bytes", w);
    }
    for key in ["lit_base_type", "lit_splat_count"] {
        if let Some(a) = rw.ctx.get_attr(decl, key).cloned() {
            rw.ctx.set_attr(op, key, a);
        }
    }
    let existing = match rw.ctx.get_attr(decl, "lit_transforms") {
        Some(Attribute::Opaque(t)) if !t.trim().is_empty() => {
            let inner = t.trim().trim_start_matches('[').trim_end_matches(']');
            format!("{inner}, ")
        }
        _ => String::new(),
    };
    let chain_text = format!("[{existing}{append_transform}]");
    rw.ctx
        .set_attr(op, "lit_transforms", Attribute::Opaque(chain_text));
    // the FOLDER KEY: the derived ContentAttr identity
    let derived_key = crate::vpux::passes::canonicalizer::derived_content_attr(
        rw.ctx,
        decl,
        append_transform.to_string(),
    );
    rw.ctx.set_attr(op, "content_attr", derived_key);
    Ok(rw.ctx.op(op).results[0])
}

/// The Multiply replacing a Divide at the "as_mul" loc
/// (IE::MultiplyOp::create with the Divide's auto_broadcast carried).
fn divide_to_multiply(
    rw: &mut PatternRewriter,
    divide: OpId,
    input1: ValueId,
    inverse_value: ValueId,
) -> Result<ValueId, String> {
    let out_ty = rw.ctx.value(rw.ctx.op(divide).results[0]).ty.clone();
    let multiply = rw.create_before(
        divide,
        MULTIPLY(),
        vec![input1, inverse_value],
        vec![out_ty],
    );
    let loc = rw.ctx.op(divide).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(multiply).loc = Some(append_loc_str(&loc, "as_mul"));
    for key in ["auto_broadcast"] {
        if let Some(a) = rw.ctx.get_attr(divide, key).cloned() {
            rw.ctx.set_attr(multiply, key, a);
        }
    }
    Ok(rw.ctx.op(multiply).results[0])
}

/// ConstDivisorRewriter (:192-252).
struct ConstDivisorRewriter;

impl RewritePattern for ConstDivisorRewriter {
    fn name(&self) -> &'static str {
        "ConvertDivideToMultiplyPass::ConstDivisorRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_divide_to_multiply.cpp:192-252"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONST_DECLARE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != CONST_DECLARE() {
            return Ok(false);
        }
        // (:225-232) — at least one Divide user
        let result = rw.ctx.op(op).results[0];
        if orig_divide_users(rw.ctx, result, op).is_empty() {
            return Ok(false);
        }
        // (:235-240) — the inverse const + the Divide-only retarget
        let new_const = create_inverse_const(rw, op, op, "#const.ScalarMultInverse")?;
        replace_divide_uses(rw.ctx, result, new_const, op);
        // (:242-250) — every Divide user of the NEW const becomes a
        // Multiply (early-inc: the retarget may add uses)
        let users = divide_users_of_new(rw.ctx, new_const);
        for divide in users {
            let input1 = rw.ctx.op(divide).operands[0];
            let multiply = divide_to_multiply(rw, divide, input1, new_const)?;
            // replaceAllOpUsesWith — the Divide dies in the local DCE
            rw.replace_op(divide, &[multiply]);
        }
        Ok(true)
    }
}

/// createNewFQ (:52-76) — the new FQ over the INVERSE input: the four
/// bound consts as plain splats at the ORIGINAL bounds' declared
/// types (inLow/inHigh/outLow/outHigh at the inLow/outLow const
/// types), the Divide-only uses retargeted.
#[allow(clippy::too_many_arguments)]
fn create_new_fq(
    rw: &mut PatternRewriter,
    orig_fq: OpId,
    input: ValueId,
    in_low: f64,
    in_high: f64,
    out_low: f64,
    out_high: f64,
) -> Result<ValueId, String> {
    let operands = rw.ctx.op(orig_fq).operands.clone();
    if operands.len() < 5 {
        return Err("ConvertDivideToMultiply: the FQ is malformed".into());
    }
    let bound_types = |v: ValueId| -> Option<NdType> {
        rw.ctx
            .defining_op(v)
            .map(|d| rw.ctx.value(rw.ctx.op(d).results[0]).ty.clone())
    };
    let in_low_ty = bound_types(operands[1]);
    let out_low_ty = bound_types(operands[3]);
    let default_ty = || {
        NdType::new(
            Shape(vec![1, 1, 1, 1]),
            DimsOrder::from_num_dims(4),
            rw.ctx.value(operands[1]).ty.elem_type,
            MemoryKind::DDR,
        )
    };
    let in_low_ty = in_low_ty.unwrap_or_else(default_ty);
    let out_low_ty = out_low_ty.unwrap_or_else(default_ty);
    let loc = rw.ctx.op(orig_fq).loc.clone().unwrap_or_default();
    let new_in_low = create_splat_const(rw, orig_fq, &loc, &in_low_ty, in_low)?;
    let new_in_high = create_splat_const(rw, orig_fq, &loc, &out_low_ty, in_high)?;
    let new_out_low = create_splat_const(rw, orig_fq, &loc, &in_low_ty, out_low)?;
    let new_out_high = create_splat_const(rw, orig_fq, &loc, &out_low_ty, out_high)?;
    // IE::FakeQuantizeOp::create at the FQ's own type
    let out_ty = rw.ctx.value(rw.ctx.op(orig_fq).results[0]).ty.clone();
    let fq = rw.create_before(
        orig_fq,
        FAKE_QUANTIZE(),
        vec![input, new_in_low, new_in_high, new_out_low, new_out_high],
        vec![out_ty],
    );
    rw.ctx.op_mut(fq).loc = Some(loc);
    for key in ["levels_or_low_fp_type", "auto_broadcast"] {
        if let Some(a) = rw.ctx.get_attr(orig_fq, key).cloned() {
            rw.ctx.set_attr(fq, key, a);
        }
    }
    Ok(rw.ctx.op(fq).results[0])
}

/// replaceWithNewFakeQuantizeOp (:92-145) — the recomputed bounds.
/// None = the splat-bounds decline (a matchFailed: non-splat bounds
/// keep the Divide).
fn replace_with_new_fake_quantize_op(
    rw: &mut PatternRewriter,
    const_op: OpId,
    fq: OpId,
) -> Result<Option<ValueId>, String> {
    let operands = rw.ctx.op(fq).operands.clone();
    if operands.len() < 5 {
        return Ok(None);
    }
    // getSplatValue<float> of the four bounds (the folded windows)
    let splat = |v: ValueId| -> Option<f64> {
        let d = rw.ctx.defining_op(v)?;
        if rw.ctx.op(d).name != CONST_DECLARE() {
            return None;
        }
        const_splat_f64_folded(rw.ctx, d)
    };
    let (Some(in_low), Some(in_high), Some(out_low), Some(out_high)) = (
        splat(operands[1]),
        splat(operands[2]),
        splat(operands[3]),
        splat(operands[4]),
    ) else {
        return Ok(None);
    };
    // newCstAttr = transformContentAttr().scalarMultInverse().get()
    // — the insertion point is the ORIGINAL CONST (:110
    // setInsertionPoint(constOp)) — the inverse prints ahead of it
    let new_cst = create_inverse_const(rw, const_op, const_op, "#const.ScalarMultInverse")?;
    // the inverse window's min/max (getValues<float> over the folded
    // inverse — computed directly, no re-read of the created const:
    // its content is already the folded inverse)
    let (inversed, _) = inverse_values(rw.ctx, const_op)?;
    let min_inversed = inversed.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_inversed = inversed.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let new_in_low = 0.0f64.min(min_inversed);
    let new_in_high = 0.0f64.max(max_inversed);
    // getQuantizedMinMaxVal (:133-138): quantize the ORIGINAL value,
    // invert — float32 arithmetic as the C++ `float`
    let get_quantized_min_max_val = |inversed_val: f64| -> Option<f64> {
        let orig_val = 1.0f32 / (inversed_val as f32);
        let quantized_val = (orig_val - in_low as f32) / (in_high as f32 - in_low as f32)
            * (out_high as f32 - out_low as f32)
            + out_low as f32;
        if quantized_val == 0.0 {
            return None;
        }
        Some(f64::from(1.0f32 / quantized_val))
    };
    let (Some(min_q), Some(max_q)) = (
        get_quantized_min_max_val(min_inversed),
        get_quantized_min_max_val(max_inversed),
    ) else {
        return Ok(None);
    };
    let new_out_low = 0.0f64.min(min_q);
    let new_out_high = 0.0f64.max(max_q);
    // createNewFQ + the Divide-only retarget
    let new_fq = create_new_fq(
        rw,
        fq,
        new_cst,
        new_in_low,
        new_in_high,
        new_out_low,
        new_out_high,
    )?;
    let orig_result = rw.ctx.op(fq).results[0];
    replace_divide_uses(rw.ctx, orig_result, new_fq, fq);
    Ok(Some(new_fq))
}

/// FakeQuantizeDivideRewriter (:374-448).
struct FakeQuantizeDivideRewriter;

impl RewritePattern for FakeQuantizeDivideRewriter {
    fn name(&self) -> &'static str {
        "ConvertDivideToMultiplyPass::FakeQuantizeDivideRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_divide_to_multiply.cpp:374-448"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(FAKE_QUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != FAKE_QUANTIZE() {
            return Ok(false);
        }
        // (:414-421) — at least one Divide user
        let result = rw.ctx.op(op).results[0];
        if orig_divide_users(rw.ctx, result, op).is_empty() {
            return Ok(false);
        }
        // (:424-429) — the FQ's input must be a const
        let operands = rw.ctx.op(op).operands.clone();
        let Some(const_op) = rw
            .ctx
            .defining_op(operands[0])
            .filter(|&d| rw.ctx.op(d).name == CONST_DECLARE())
        else {
            return Ok(false);
        };
        // (:430-435) — the new const + FQ (the splat-bounds decline is
        // a matchFailed: non-splat bounds keep the Divide)
        let Some(new_fq) = replace_with_new_fake_quantize_op(rw, const_op, op)? else {
            return Ok(false);
        };
        // (:437-446) — every Divide user of the NEW FQ becomes a
        // Multiply
        let users = divide_users_of_new(rw.ctx, new_fq);
        for divide in users {
            let input1 = rw.ctx.op(divide).operands[0];
            let multiply = divide_to_multiply(rw, divide, input1, new_fq)?;
            rw.replace_op(divide, &[multiply]);
        }
        Ok(true)
    }
}

/// replaceWithNewDequantizeOp (:147-190) — the quantized-divisor
/// chain: add(-zp)/cast-f32/inverse/rescale/add(newZp)/cast-storage,
/// the NEW quant type (newScale, newZP), the new DQ. None = the
/// non-Uniform / non-8-bit storage decline (a matchFailed).
fn replace_with_new_dequantize_op(
    rw: &mut PatternRewriter,
    const_op: OpId,
    dq: OpId,
) -> Result<Option<ValueId>, String> {
    // (:150-155) — the folded type must be a plain UniformQuantizedType
    let ty = rw.ctx.value(rw.ctx.op(const_op).results[0]).ty.clone();
    let quant = ty.quant.clone();
    let (flags, storage, expressed, old_scale, old_zp, storage_min, storage_max) =
        match quant.as_deref() {
            Some(QuantizedType::Uniform {
                flags,
                storage,
                expressed,
                scale,
                zero_point,
                storage_min,
                storage_max,
            }) => (
                *flags,
                storage.clone(),
                *expressed,
                *scale,
                *zero_point,
                *storage_min,
                *storage_max,
            ),
            // the per-axis form (dyn_cast<UniformQuantizedType> fails)
            // and the non-quant const decline
            _ => return Ok(None),
        };
    // (:161-164) — INT8 storage only (isInteger(8): ui8/i8)
    let storage_elem = match storage {
        crate::vpux::ir::types::QuantStorage::Elem(e) => e,
        _ => return Ok(None),
    };
    if storage_elem != ElemType::U8 && storage_elem != ElemType::I8 {
        return Ok(None);
    }
    // (:166) — rescaleFactor = storageTypeMax - storageTypeMin + 1
    let rescale_factor = (storage_max - storage_min + 1) as f64;
    // the composed chain (the print form — transformContentAttr's
    // symbolic composition)
    let fmt = crate::vpux::lit::mlir::fmt_f64;
    let storage_spelling = match storage_elem {
        ElemType::U8 => "ui8",
        _ => "i8",
    };
    // (:168-174) — the first pass: add(-zp).cast(f32).inverse.rescale
    // — the new ZP from the folded window's min
    let (values, _) = folded_values(rw.ctx, const_op)
        .ok_or("ConvertDivideToMultiply: the DQ const is not foldable")?;
    let shifted: Vec<f64> = values.iter().map(|&v| v - old_zp as f64).collect();
    let mut inversed = Vec::with_capacity(shifted.len());
    for &v in &shifted {
        if v == 0.0 {
            return Err("Cannot divide by zero (scalarMultInverse)".into());
        }
        inversed.push((1.0f32 / (v as f32)) as f64 * rescale_factor);
    }
    let min_val = inversed.iter().cloned().fold(f64::INFINITY, f64::min);
    let new_zp = min_val as i64;
    // (:180) — newScale = 1 / (oldScale * rescaleFactor)
    let new_scale = 1.0 / (old_scale * rescale_factor);
    // (:186-188) — the final chain: add(newZp).castElemType(storage)
    let new_quant = QuantizedType::Uniform {
        flags,
        storage: crate::vpux::ir::types::QuantStorage::Elem(storage_elem),
        expressed,
        scale: new_scale,
        zero_point: new_zp,
        storage_min,
        storage_max,
    };
    // the materialized final window (the value readers)
    let width = (storage_elem.bit_width() / 8).max(1) as usize;
    let mut final_bytes = Vec::with_capacity(inversed.len() * width);
    for &v in &inversed {
        let stored = (v + new_zp as f64)
            .round()
            .clamp(storage_min as f64, storage_max as f64);
        final_bytes.extend_from_slice(&((stored as i64).to_le_bytes())[..width]);
    }
    // the new const: the original base + the COMPOSED chain — the
    // insertion point is the ORIGINAL CONST (:187
    // setInsertionPoint(constOp)); the new DQ anchors at the original
    // DQ (createNewDQ's :81)
    let mut new_ty = ty.clone();
    new_ty.quant = Some(std::rc::Rc::new(new_quant));
    let new_const = rw.create_before(const_op, CONST_DECLARE(), vec![], vec![new_ty]);
    rw.ctx.op_mut(new_const).loc = rw.ctx.op(const_op).loc.clone();
    let shared: std::sync::Arc<[u8]> = final_bytes.into();
    rw.ctx
        .set_attr(new_const, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(new_const, "content_bytes", Attribute::Bytes(shared));
    for key in ["lit_base_type", "lit_splat_count"] {
        if let Some(a) = rw.ctx.get_attr(const_op, key).cloned() {
            rw.ctx.set_attr(new_const, key, a);
        }
    }
    // the print window: the BASE (pre-chain) window — lit_base_bytes
    // when the decl carries one, else its own content_bytes
    let base_window = rw
        .ctx
        .get_attr(const_op, "lit_base_bytes")
        .cloned()
        .or_else(|| rw.ctx.get_attr(const_op, "content_bytes").cloned());
    if let Some(w) = base_window {
        rw.ctx.set_attr(new_const, "lit_base_bytes", w);
    }
    let existing = match rw.ctx.get_attr(const_op, "lit_transforms") {
        Some(Attribute::Opaque(t)) if !t.trim().is_empty() => {
            let inner = t.trim().trim_start_matches('[').trim_end_matches(']');
            format!("{inner}, ")
        }
        _ => String::new(),
    };
    let chain_text = format!(
        "[{existing}#const.Add<{v_zp} : f64>, #const.CastElemType<f32>, \
         #const.ScalarMultInverse, #const.Rescale<{v_rf} : f64>, \
         #const.Add<{v_nzp} : f64>, #const.CastElemType<{storage_spelling}>]",
        v_zp = fmt(-(old_zp as f64)),
        v_rf = fmt(rescale_factor),
        v_nzp = fmt(new_zp as f64),
    );
    rw.ctx
        .set_attr(new_const, "lit_transforms", Attribute::Opaque(chain_text));
    // (:189) — createNewDQ: the DQ over the new const
    let out_ty = rw.ctx.value(rw.ctx.op(dq).results[0]).ty.clone();
    let new_dq = rw.create_before(
        dq,
        DEQUANTIZE(),
        vec![rw.ctx.op(new_const).results[0]],
        vec![out_ty],
    );
    rw.ctx.op_mut(new_dq).loc = rw.ctx.op(dq).loc.clone();
    for key in ["dst_elem_type"] {
        if let Some(a) = rw.ctx.get_attr(dq, key).cloned() {
            rw.ctx.set_attr(new_dq, key, a);
        }
    }
    // (:83-87) — replaceUsesWithIf: the Divide users retargeted to the
    // new DQ, the other users keep the original
    let new_dq_value = rw.ctx.op(new_dq).results[0];
    let orig_result = rw.ctx.op(dq).results[0];
    replace_divide_uses(rw.ctx, orig_result, new_dq_value, dq);
    Ok(Some(new_dq_value))
}

/// DequantizeDivideRewriter (:450-523).
struct DequantizeDivideRewriter;

impl RewritePattern for DequantizeDivideRewriter {
    fn name(&self) -> &'static str {
        "ConvertDivideToMultiplyPass::DequantizeDivideRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_divide_to_multiply.cpp:450-523"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DEQUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DEQUANTIZE() {
            return Ok(false);
        }
        // (:489-496) — at least one Divide user
        let result = rw.ctx.op(op).results[0];
        if orig_divide_users(rw.ctx, result, op).is_empty() {
            return Ok(false);
        }
        // (:499-504) — the DQ's input must be a const
        let operands = rw.ctx.op(op).operands.clone();
        let Some(const_op) = rw
            .ctx
            .defining_op(operands[0])
            .filter(|&d| rw.ctx.op(d).name == CONST_DECLARE())
        else {
            return Ok(false);
        };
        // (:505-509) — the new const + DQ (the non-Uniform / non-8-bit
        // storage declines are matchFailed)
        let Some(new_dq) = replace_with_new_dequantize_op(rw, const_op, op)? else {
            return Ok(false);
        };
        // (:512-521) — every Divide user of the NEW DQ becomes a
        // Multiply
        let users = divide_users_of_new(rw.ctx, new_dq);
        for divide in users {
            let input1 = rw.ctx.op(divide).operands[0];
            let multiply = divide_to_multiply(rw, divide, input1, new_dq)?;
            rw.replace_op(divide, &[multiply]);
        }
        Ok(true)
    }
}

/// isNonConstBeneficialConversion (:278-301) — the NPU40XX pin skips
/// the arch37xx size-ratio threshold (config::getArch(op) >
/// NPU37XX); the 4096-element gate applies on every arch.
fn is_non_const_beneficial_conversion(ctx: &IrContext, op: OpId) -> Result<bool, String> {
    let output_num_elements: i64 = ctx
        .value(ctx.op(op).results[0])
        .ty
        .shape
        .raw()
        .iter()
        .try_fold(1i64, |acc, &d| acc.checked_mul(d))
        .ok_or("ConvertDivideToMultiply: the output shape overflows")?;
    const THRESHOLD_FOR_BENEFICIAL_CONVERSION: i64 = 4096;
    Ok(output_num_elements >= THRESHOLD_FOR_BENEFICIAL_CONVERSION)
}

/// NonConstDivisorRewriter (:266-372).
struct NonConstDivisorRewriter;

impl RewritePattern for NonConstDivisorRewriter {
    fn name(&self) -> &'static str {
        "ConvertDivideToMultiplyPass::NonConstDivisorRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_divide_to_multiply.cpp:266-372"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DIVIDE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DIVIDE() {
            return Ok(false);
        }
        // (:307-311) — the DCE-defensive dead check
        if rw.ctx.value(rw.ctx.op(op).results[0]).uses.is_empty() {
            return Ok(false);
        }
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() < 2 {
            return Ok(false);
        }
        let (input1, input2) = (operands[0], operands[1]);
        // (:313-320) — the const/DQ divisors are the other rewriters'
        let def2 = rw.ctx.defining_op(input2);
        if def2.is_some_and(|d| rw.ctx.op(d).name == CONST_DECLARE()) {
            return Ok(false);
        }
        if def2.is_some_and(|d| rw.ctx.op(d).name == DEQUANTIZE()) {
            return Ok(false);
        }
        // (:322-326) — the divisor must be float
        if !rw.ctx.value(input2).ty.elem_type.is_float() {
            return Ok(false);
        }
        // (:328-331)
        if !is_non_const_beneficial_conversion(rw.ctx, op)? {
            return Ok(false);
        }
        // (:333-343) — the same-shape decline (the SW kernel's own
        // optimized form)
        let divisor_shape = rw.ctx.value(input2).ty.shape.raw().to_vec();
        let output_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if divisor_shape == output_shape {
            return Ok(false);
        }
        // (:345-349) — f16/f32 only
        let elem = rw.ctx.value(input2).ty.elem_type;
        if elem != ElemType::F16 && elem != ElemType::F32 {
            return Ok(false);
        }
        // (:351-361) — the 1.0 const at the divisor's shape
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let const_ty = NdType::new(
            Shape(divisor_shape.clone()),
            DimsOrder::from_num_dims(divisor_shape.len()),
            elem,
            MemoryKind::DDR,
        );
        let const_op =
            create_splat_const(rw, op, &append_loc_str(&loc, "inverse"), &const_ty, 1.0)?;
        // (:362-363) — Divide(const, divisor) at the "divide" loc
        let divide_ty = {
            let mut ty = rw.ctx.value(input2).ty.clone();
            ty.shape = Shape(divisor_shape.clone());
            ty
        };
        let new_divide = rw.create_before(op, DIVIDE(), vec![const_op, input2], vec![divide_ty]);
        rw.ctx.op_mut(new_divide).loc = Some(append_loc_str(&loc, "divide"));
        rw.ctx.set_attr(
            new_divide,
            "auto_broadcast",
            Attribute::Opaque("#IE.auto_broadcast_type<NUMPY>".into()),
        );
        let new_divide_result = rw.ctx.op(new_divide).results[0];
        // (:365-367) — Multiply(input1, inverse) at takeOpLoc "multiply"
        let multiply = rw.create_before(
            op,
            MULTIPLY(),
            vec![input1, new_divide_result],
            vec![rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone()],
        );
        rw.ctx.op_mut(multiply).loc = Some(take_op_loc(rw.ctx, op, "multiply"));
        for key in ["auto_broadcast"] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(multiply, key, a);
            }
        }
        let multiply_result = rw.ctx.op(multiply).results[0];
        // (:368) — replaceAllOpUsesWith
        rw.replace_op(op, &[multiply_result]);
        Ok(true)
    }
}

/// ConvertDivideToMultiplyPass (:525-540).
pub struct ConvertDivideToMultiplyPass;

impl Pass for ConvertDivideToMultiplyPass {
    fn name(&self) -> &'static str {
        "IE.convert-divide-to-multiply"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_divide_to_multiply.cpp:525-546 + pipelines.cpp:474"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConstDivisorRewriter));
            set.add(Box::new(FakeQuantizeDivideRewriter));
            set.add(Box::new(DequantizeDivideRewriter));
            set.add(Box::new(NonConstDivisorRewriter));
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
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

    fn splat_const(ctx: &mut IrContext, body: BlockId, shape: Vec<i64>, val: f64) -> ValueId {
        let t = ty(shape, ElemType::F16);
        let total: usize = t.shape.raw().iter().product::<i64>().max(0) as usize;
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(CONST_DECLARE(), vec![], vec![t], body)
        };
        let one = crate::vpux::lit::mlir::f64_to_elem_bytes(val, ElemType::F16).unwrap();
        let shared: std::sync::Arc<[u8]> = one.repeat(total).into();
        ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
        ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
        ctx.op(op).results[0]
    }

    fn divide(ctx: &mut IrContext, body: BlockId, i1: ValueId, i2: ValueId, out: NdType) -> OpId {
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(DIVIDE(), vec![i1, i2], vec![out], body)
        };
        ctx.set_attr(
            op,
            "auto_broadcast",
            Attribute::Opaque("#IE.auto_broadcast_type<NUMPY>".into()),
        );
        op
    }

    /// @ConvertConstDivisor — the inverse const + the Multiply.
    #[test]
    fn test_const_divisor() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let arg = ctx.add_block_arg(body, ty(vec![1, 12, 512, 512], ElemType::F16));
        let cst = splat_const(&mut ctx, body, vec![1, 1, 1, 1], 2.0);
        let op = divide(
            &mut ctx,
            body,
            arg,
            cst,
            ty(vec![1, 12, 512, 512], ElemType::F16),
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDivideToMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == DIVIDE()));
        let mul = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == MULTIPLY())
            .unwrap();
        // the inverse const: the symbolic ScalarMultInverse stamp
        let inv_def = ctx.defining_op(ctx.op(mul).operands[1]).unwrap();
        assert_eq!(
            ctx.get_attr(inv_def, "lit_transforms"),
            Some(&Attribute::Opaque("[#const.ScalarMultInverse]".into()))
        );
        // the materialized inverse window: 1/2
        let bytes = ctx
            .get_attr(inv_def, "content_bytes")
            .and_then(|a| a.as_byte_slice())
            .unwrap();
        let v = crate::vpux::lit::mlir::elem_to_f64(&bytes[..2], ElemType::F16).unwrap();
        assert!((v - 0.5).abs() < 1e-3);
    }

    /// @ConvertMultipleDivideOps_NotSecondInput — the Divide whose
    /// const sits at the FIRST input declines.
    #[test]
    fn test_decline_const_dividend() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let arg = ctx.add_block_arg(body, ty(vec![1, 12, 512, 512], ElemType::F16));
        let cst = splat_const(&mut ctx, body, vec![1, 1, 1, 1], 2.0);
        let op = divide(
            &mut ctx,
            body,
            cst,
            arg,
            ty(vec![1, 12, 512, 512], ElemType::F16),
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDivideToMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// @DoNotConvertIntegerDivide — the integer divide declines.
    #[test]
    fn test_decline_integer() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let arg = ctx.add_block_arg(body, ty(vec![1, 12, 512, 512], ElemType::I32));
        let cst = {
            let t = ty(vec![1, 1, 1, 1], ElemType::I32);
            let op = {
                let mut b = OpBuilder::new(&mut ctx);
                b.create(CONST_DECLARE(), vec![], vec![t], body)
            };
            let shared: std::sync::Arc<[u8]> = vec![2, 0, 0, 0].into();
            ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
            ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
            ctx.op(op).results[0]
        };
        let op = divide(
            &mut ctx,
            body,
            arg,
            cst,
            ty(vec![1, 12, 512, 512], ElemType::I32),
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDivideToMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// @NonConstDivisorConvert — the 1.0 const + Divide + Multiply.
    #[test]
    fn test_non_const_divisor() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let arg0 = ctx.add_block_arg(body, ty(vec![1, 12, 512, 512], ElemType::F32));
        let arg1 = ctx.add_block_arg(body, ty(vec![1, 1, 1, 1], ElemType::F32));
        let op = divide(
            &mut ctx,
            body,
            arg0,
            arg1,
            ty(vec![1, 12, 512, 512], ElemType::F32),
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDivideToMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| o == op), "the original is replaced");
        let divides: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == DIVIDE())
            .collect();
        assert_eq!(divides.len(), 1);
        let mul = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == MULTIPLY())
            .unwrap();
        // the 1.0 const
        let one = ctx.defining_op(ctx.op(divides[0]).operands[0]).unwrap();
        let bytes = ctx
            .get_attr(one, "content_bytes")
            .and_then(|a| a.as_byte_slice())
            .unwrap();
        let v = f32::from_le_bytes(bytes[..4].try_into().unwrap());
        assert!((v - 1.0).abs() < 1e-6);
        // Multiply(arg0, Divide(1, arg1))
        assert_eq!(ctx.op(mul).operands[0], arg0);
    }

    /// @NotConvertForDividendIsSmall — the 4096-element gate.
    #[test]
    fn test_decline_small() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let arg0 = ctx.add_block_arg(body, ty(vec![1, 1, 1, 512], ElemType::F32));
        let arg1 = ctx.add_block_arg(body, ty(vec![1, 1, 1, 1], ElemType::F32));
        let op = divide(
            &mut ctx,
            body,
            arg0,
            arg1,
            ty(vec![1, 1, 1, 512], ElemType::F32),
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDivideToMultiplyPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }
}
