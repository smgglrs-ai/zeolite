//! ConvertPrecisionToFPPass — 1:1 from
//! `dialect/IE/transforms/passes/convert_precision_to_fp.cpp`
//! (`IE::arch40xx::buildDefaultHWPipeline` AdjustPrecision member at
//! NPU40XX/dialect/IE/transforms/pipelines.cpp:226 — runs BEFORE
//! AdjustShape/ConvertToEfficientOps, so the corpus' f32 graphs (mnist)
//! are f16 by the time convert-shape-to-4d fires).
//!
//! The shared machinery lives in IE/utils/convert_op_types.cpp:
//! - `setupConvertPrecision` (:168-186): the elem-type converter + the
//!   IE.Convert materializer (createOrFold, located
//!   `converted_to_<elem>` on the SOURCE value's location);
//! - `runConvertPrecision`/`runConvertOpTypes` (:188-226 +
//!   utils/passes.cpp): applyPartialConversion with the match-any
//!   ConvertOpTypes pattern (benefitHigh=3 — utils/passes.cpp:19) + the
//!   func-signature conversion, followed by the RemoveDuplicatingConvert
//!   greedy cleanup.
//!
//! Scoped out with citations (no corpus reach):
//! - `net::PrecisionSensitiveOps` (rt_info-reading analysis — the corpus
//!   IRs carry no precision-sensitive marks; the substrate does not model
//!   net rt_info yet);
//! - `InterpolateScalesPreserver` (no Interpolate ops in the corpus — a
//!   scales-as-parameter Interpolate fails loudly);
//! - the per-axis-quant expressed-type change and the ContentAttr
//!   Clamp/castElemType value transforms beyond the folded-const type
//!   swap (see [`crate::vpux::dialect::ie::create_or_fold_convert`]);
//! - `insertEpsilonClamp` (no Divide/Power in the corpus — loud on
//!   reach).

use crate::vpux::dialect::ie;
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, MatFn, TypeConverter,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// vpux::benefitHigh = 3 (utils/passes.cpp:19).
const BENEFIT_HIGH: u32 = 3;

// GQA2 RECONCILE: the shared convert_op_types.cpp machinery
// (setupConvertPrecision / ConvertOpTypes / ConvertFuncSignature /
// RemoveDuplicatingConvert / runConvertPrecision) is now pub(crate) —
// convert_precision_to_i32.rs (member 89, the si64->si32 boundary) is
// the second consumer of the same 1:1 translation. No behavior change.

/// IE/utils/convert_op_types.cpp:171-185 — the `convert` materializer
/// both source and target hooks share: createOrFold<IE::ConvertOp> at
/// appendLoc(getValueLocation(input), "converted_to_{dstElem}").
fn convert_materializer() -> MatFn {
    std::rc::Rc::new(
        |ctx: &mut IrContext,
         pos: crate::vpux::ir::InsertPos,
         _loc: &str,
         dst: &NdType,
         input: ValueId,
         _counts: &mut std::collections::HashMap<String, u32>|
         -> Result<ValueId, String> {
            let base = ie::value_location(ctx, input);
            let new_loc =
                ie::append_loc_str(&base, &format!("converted_to_{}", dst.elem_type.name()));
            Ok(ie::create_or_fold_convert(
                ctx,
                pos,
                &new_loc,
                input,
                dst.elem_type,
            ))
        },
    )
}

/// setupConvertPrecision (convert_op_types.cpp:168-170): the type
/// conversion is changeElemType(elemTypeConversionCb(elemType)).
pub(crate) fn setup_convert_precision(
    id: usize,
    elem_cb: impl Fn(ElemType) -> ElemType + 'static,
) -> TypeConverter {
    let mut tc = TypeConverter::new(
        id,
        Box::new(move |ty: &NdType| {
            let mut new = ty.clone();
            new.elem_type = elem_cb(ty.elem_type);
            new
        }),
    );
    let mat = convert_materializer();
    tc.target_mat = Some(mat.clone());
    tc.source_mat = Some(mat);
    tc
}

/// convert_precision_to_fp.cpp:433-442 — the fp16 elem conversion.
fn fp16_elem(elem: ElemType) -> ElemType {
    match elem {
        ElemType::F32 | ElemType::F64 | ElemType::I8 => ElemType::F16,
        // quantized expressed-type change: not modeled (no quant elem
        // types on the corpus)
        other => other,
    }
}

/// ConvertOpTypes (convert_op_types.cpp:24-63) — the match-any
/// clone-and-retype pattern (MatchAnyOpTypeTag, benefitHigh).
pub(crate) struct ConvertOpTypes;

impl ConversionPattern for ConvertOpTypes {
    fn name(&self) -> &'static str {
        "ConvertOpTypes"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/utils/convert_op_types.cpp:24-63"
    }
    fn benefit(&self) -> u32 {
        BENEFIT_HIGH
    }
    // root_op None = MatchAnyOpTypeTag
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        // The preserve-operand hook (InterpolateScalesPreserver) is not
        // exercised by the corpus — nullptr in the reference call.
        let operands = rw.remapped_operands(op)?;
        let result_tys: Vec<NdType> = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.convert_type_current(&rw.ctx.value(r).ty))
            .collect();
        let new = rw.clone_op(op, operands, result_tys);
        let results: Vec<ValueId> = rw.ctx.op(new).results.clone();
        rw.replace_op(op, &results);
        Ok(true)
    }
}

/// ConvertFuncSignature / populateFunctionOpInterfaceTypeConversionPattern
/// (convert_op_types.cpp:66-125): convert the function signature. The
/// substrate's signature IS the entry-block argument list, so the
/// conversion retypes the args in place (the arg ValueIds are stable —
/// the value mapping is the identity, which is what MLIR's new-block
/// mechanics reduce to for a single function with no preserved args; the
/// function RESULT types live on func.return's operands, converted by
/// ConvertOpTypes).
pub(crate) struct ConvertFuncSignature;

impl ConversionPattern for ConvertFuncSignature {
    fn name(&self) -> &'static str {
        "ConvertFuncSignature"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/utils/convert_op_types.cpp:66-125 + mlir FunctionOpInterfaceTypeConversionPattern"
    }
    fn benefit(&self) -> u32 {
        BENEFIT_HIGH
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("func", "func"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let body = rw
            .ctx
            .op(op)
            .regions
            .first()
            .and_then(|&r| rw.ctx.region(r).blocks.first().copied())
            .ok_or("func.func without a body block")?;
        let args: Vec<ValueId> = rw.ctx.block(body).args.clone();
        for arg in args {
            let new_ty = rw.convert_type_current(&rw.ctx.value(arg).ty);
            rw.set_result_type(arg, new_ty);
        }
        Ok(true)
    }
}

/// RemoveDuplicatingConvert (convert_op_types.cpp:134-160) — merge
/// identical (input, output type) Converts, keeping the earliest in the
/// block.
pub(crate) fn remove_duplicating_convert(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
) -> bool {
    let ops = ctx.walk_block(block);
    let mut converts: Vec<OpId> = ops
        .into_iter()
        .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convert"))
        .collect();
    if converts.len() < 2 {
        return false;
    }
    let mut changed = false;
    // order by block position (walk_block is program order already)
    let mut i = 0;
    while i < converts.len() {
        let first = converts[i];
        let (input, out_ty) = {
            let od = ctx.op(first);
            (od.operands[0], ctx.value(od.results[0]).ty.clone())
        };
        let mut j = i + 1;
        while j < converts.len() {
            let other = converts[j];
            let same = ctx.op(other).operands[0] == input
                && ctx.value(ctx.op(other).results[0]).ty == out_ty;
            if same {
                let old = ctx.op(other).results[0];
                let new = ctx.op(first).results[0];
                ctx.replace_all_uses_with(old, new);
                ctx.erase_op(other);
                converts.remove(j);
                changed = true;
            } else {
                j += 1;
            }
        }
        i += 1;
    }
    changed
}

/// runConvertPrecision (convert_op_types.cpp:200-226 + the
/// runConvertOpTypes body): partial conversion over the MODULE with the
/// two patterns, then the greedy dedup cleanup.
pub(crate) fn run_convert_precision(
    module: &mut IrContext,
    converter: TypeConverter,
    target: ConversionTarget,
) -> Result<(), String> {
    let block = module.module_block();
    let mut driver = ConversionDriver::new(module, vec![converter]);
    let patterns: Vec<Box<dyn ConversionPattern>> =
        vec![Box::new(ConvertFuncSignature), Box::new(ConvertOpTypes)];
    driver.apply_partial_conversion(block, &target, patterns)?;
    remove_duplicating_convert(module, block);
    Ok(())
}

/// vpux::type::float16 conversion (round-to-nearest-even) — needed only
/// for the splat-overflow probe of clampF16.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32;
    let mut mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 }; // inf/nan
    }
    exp -= 127;
    if exp > 15 {
        return sign | 0x7c00; // overflow -> inf
    }
    if exp >= -14 {
        // normal
        let half_exp = (exp + 15) as u32;
        let mut half = (half_exp << 10) | (mant >> 13);
        let round_bits = mant & 0x1fff;
        if round_bits > 0x1000 || (round_bits == 0x1000 && (half & 1) != 0) {
            half += 1;
        }
        return sign | half as u16;
    }
    // subnormal or zero
    let mut m = mant | 0x80_0000; // implicit one
    let shift = (-14 - exp + 13) as u32;
    // STAGE28-GQA: f32 0.0 (exp == -127) makes shift >= 126 — the C++
    // `m >> shift` reads 0 there (x86 semantics); Rust's checked shift
    // panics. For shift >= 25 the (24-bit) m is below half the smallest
    // subnormal — round-to-nearest-even gives 0.
    if shift >= 25 {
        return sign;
    }
    let mut half = m >> shift;
    let round_mask = (1u32 << shift) - 1;
    let round_bits = m & round_mask;
    let halfway = 1u32 << (shift - 1);
    if round_bits > halfway || (round_bits == halfway && (half & 1) != 0) {
        half += 1;
    }
    sign | half as u16
}

/// Const::ContentAttr::isSplat — all elements bit-equal (read off the
/// content_bytes window + the result type).
fn is_splat(ctx: &IrContext, op: OpId) -> Option<bool> {
    let bytes = match ctx.get_attr(op, "content_bytes") {
        Some(Attribute::Bytes(b)) => b,
        _ => return None,
    };
    let ty = &ctx.value(ctx.op(op).results[0]).ty;
    let elem_size = (ty.elem_type.bit_width() as usize + 7) / 8;
    if bytes.is_empty() || bytes.len() % elem_size != 0 {
        return Some(bytes.is_empty());
    }
    Some(
        bytes
            .chunks_exact(elem_size)
            .all(|c| c == &bytes[..elem_size]),
    )
}

/// The f32 splat value of a const (little-endian f32 window).
fn splat_f32(ctx: &IrContext, op: OpId) -> Option<f32> {
    let bytes = match ctx.get_attr(op, "content_bytes") {
        Some(Attribute::Bytes(b)) => b,
        _ => return None,
    };
    if bytes.len() < 4 {
        return None;
    }
    Some(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

pub struct ConvertPrecisionToFPPass {
    /// computeLayersWithHigherPrecision (unset in the default-hw config).
    pub compute_layers_with_higher_precision: String,
}

impl Default for ConvertPrecisionToFPPass {
    fn default() -> Self {
        ConvertPrecisionToFPPass {
            compute_layers_with_higher_precision: String::new(),
        }
    }
}

impl Pass for ConvertPrecisionToFPPass {
    fn name(&self) -> &'static str {
        "IE.convert-precision-to-fp"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_precision_to_fp.cpp:430-789 (safeRunOnModule)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let pass = "IE.convert-precision-to-fp";
        let block = module.module_block();

        // InterpolateScalesPreserver guard (:308-321): a
        // scales-as-parameter Interpolate needs the preserver — loud.
        for op in module.walk_block(block) {
            if module.op(op).name == OpName::new("IE", "Interpolate") {
                return Err(PassError {
                    pass,
                    message: "InterpolateScalesPreserver not translated \
                              (convert_precision_to_fp.cpp:203-397)"
                        .to_string(),
                });
            }
        }

        // E#160869 (:591-607): the const clamp walk. Splat f32/f64 consts
        // whose value overflows f16 get #const.Clamp (a ContentAttr
        // transform the substrate does not model — loud on reach);
        // non-splat consts pass through unclamped.
        for op in module.walk_block(block) {
            let od = module.op(op);
            if od.name != OpName::new("const", "Declare") {
                continue;
            }
            let elem = module.value(od.results[0]).ty.elem_type;
            let lowering = matches!(elem, ElemType::F32 | ElemType::F64)
                || (elem.is_float() && elem.bit_width() >= 32);
            if !lowering {
                continue;
            }
            if is_splat(module, op).unwrap_or(false) {
                if let Some(v) = splat_f32(module, op) {
                    if f32_to_f16_bits(v) & 0x7fff > 0x7c00
                        || (f32_to_f16_bits(v) & 0x7fff) == 0x7c00
                    {
                        return Err(PassError {
                            pass,
                            message: "clampF16 splat clamp not translated \
                                      (convert_precision_to_fp.cpp:55-67, ContentAttr transform)"
                                .to_string(),
                        });
                    }
                }
            }
        }

        // The dst-elem-type attr pre-conversion walk (:610-633): none of
        // the op kinds appear in the corpus — loud on reach.
        for op in module.walk_block(block) {
            let name = module.op(op).name.op.as_str();
            if matches!(
                name,
                "Dequantize"
                    | "QuantizeCast"
                    | "Quantize"
                    | "OneHot"
                    | "RandomUniform"
                    | "Eye"
                    | "MVN"
                    | "DynamicDataMask"
            ) {
                return Err(PassError {
                    pass,
                    message: format!(
                        "dst-elem-type attribute conversion for IE.{name} not translated \
                         (convert_precision_to_fp.cpp:609-633)"
                    ),
                });
            }
        }

        // --- 1. The main fp16 conversion (:444-467, 475-515, 642-645) ---
        let converter = setup_convert_precision(0, fp16_elem);
        let mut target = ConversionTarget::new();
        target.add_legal_dialect("const");
        // addDynamicallyLegalDialect<IE::IEDialect>(isLegalOp) — with
        // rtPrecision and the scales/call special cases absent, isLegalOp
        // is the type converter's op legality.
        target.add_dynamically_legal_dialect(
            "IE",
            Box::new(|ctx, op, conv| conv.is_legal_op(ctx, op)),
        );
        for name in ["func.return", "IE.OneHot"] {
            let (d, n) = match name.split_once('.') {
                Some((d, n)) => (d.to_string(), n.to_string()),
                None => ("func".to_string(), name.to_string()),
            };
            target.add_dynamic_op(
                OpName::new(&d, &n),
                Box::new(|ctx, op, conv| conv.is_legal_op(ctx, op)),
            );
        }
        // hasDynamicDequantizeUser special cases (:484-489)
        let has_dyn_deq_user = |ctx: &IrContext, op: OpId| -> bool {
            let out = ctx.op(op).results[0];
            ctx.value(out)
                .uses
                .iter()
                .any(|u| ctx.op(u.op).name == OpName::new("IE", "DynamicDequantize"))
        };
        for name in ["QuantizeCast", "Quantize"] {
            target.add_dynamic_op(
                OpName::new("IE", name),
                Box::new(move |ctx, op, conv| {
                    conv.is_legal_op(ctx, op) || has_dyn_deq_user(ctx, op)
                }),
            );
        }
        // The unconditionally-legal ops (:481-512)
        for name in [
            "DynamicQuantize",
            "DynamicDequantize",
            "If",
            "Yield",
            "LoopSelect",
            "Equal",
            "Less",
            "LessEqual",
            "Greater",
            "GreaterEqual",
            "NotEqual",
            "IsInf",
            "IsFinite",
            "Assign",
            "ReadValue",
            "BitwiseAnd",
            "BitwiseOr",
            "BitwiseXor",
            "BitwiseNot",
            "BitwiseRightShift",
            "BitwiseLeftShift",
            "Range",
            "Inverse",
            "Select",
        ] {
            target.add_legal_op(OpName::new("IE", name));
        }
        target.add_legal_op(OpName::new("builtin", "module"));
        target.add_legal_op(OpName::new("IE", "Convert"));
        // func.func signature legality (:513-515): every block-arg type
        // converts to itself.
        target.add_dynamic_op(
            OpName::new("func", "func"),
            Box::new(|ctx, op, conv| {
                let args = conv_args(ctx, op);
                args.iter()
                    .all(|&a| conv.convert_type(&ctx.value(a).ty) == ctx.value(a).ty)
            }),
        );
        run_convert_precision(module, converter, target)
            .map_err(|e| PassError { pass, message: e })?;

        // --- 2. fp32 follow-up for high-precision ops (:649-669) —
        // computeLayersWithHigherPrecision unset: the target marks every
        // unknown op dynamically legal, so the run is a verified no-op
        // but still runs (walk + patterns over an all-legal IR).
        if !self.compute_layers_with_higher_precision.is_empty() {
            return Err(PassError {
                pass,
                message: "computeLayersWithHigherPrecision fp32 follow-up not translated \
                          (convert_precision_to_fp.cpp:649-669)"
                    .to_string(),
            });
        }
        let fp32_converter = setup_convert_precision(0, |elem| match elem {
            ElemType::F64 => ElemType::F32,
            other => other,
        });
        let mut fp32_target = ConversionTarget::new();
        fp32_target.unknown_dynamically_legal = Some(Box::new(|_, _, _| true));
        fp32_target.add_legal_dialect("const");
        fp32_target.add_legal_op(OpName::new("IE", "Convert"));
        fp32_target.add_dynamically_legal_dialect("IE", Box::new(|_, _, _| true));
        run_convert_precision(module, fp32_converter, fp32_target)
            .map_err(|e| PassError { pass, message: e })?;

        // --- 3. uniquify IE.AndOp (:671-689) ---
        let uniquify_converter = setup_convert_precision(0, |_| ElemType::F16);
        let mut uniquify_target = ConversionTarget::new();
        uniquify_target.unknown_dynamically_legal = Some(Box::new(|_, _, _| true));
        uniquify_target.add_legal_dialect("const");
        uniquify_target.add_legal_op(OpName::new("IE", "Convert"));
        uniquify_target.add_dynamic_op(
            OpName::new("IE", "And"),
            Box::new(|ctx, op, _| {
                // isPrecisionUniquifiedOp (:675-681)
                let od = ctx.op(op);
                if od.operands.is_empty() {
                    return true;
                }
                let first = ctx.value(od.operands[0]).ty.elem_type;
                od.operands[1..]
                    .iter()
                    .all(|&v| ctx.value(v).ty.elem_type == first)
            }),
        );
        run_convert_precision(module, uniquify_converter, uniquify_target)
            .map_err(|e| PassError { pass, message: e })?;

        // --- 4. additional Less/Greater/Clamp (:691-745) ---
        let additional_converter = setup_convert_precision(0, |elem| match elem {
            ElemType::F32 | ElemType::F64 | ElemType::I64 => ElemType::F16,
            other => other,
        });
        let mut additional_target = ConversionTarget::new();
        additional_target.unknown_dynamically_legal = Some(Box::new(|_, _, _| true));
        additional_target.add_legal_dialect("const");
        additional_target.add_legal_op(OpName::new("IE", "Convert"));
        for name in ["Less", "LessEqual", "Greater", "GreaterEqual", "Clamp"] {
            additional_target.add_dynamic_op(
                OpName::new("IE", name),
                Box::new(|ctx, op, conv| conv.is_legal_op(ctx, op)),
            );
        }
        run_convert_precision(module, additional_converter, additional_target)
            .map_err(|e| PassError { pass, message: e })?;

        // --- 5. SelectOp (:747-771) ---
        let select_converter = setup_convert_precision(0, |_| ElemType::F16);
        let mut select_target = ConversionTarget::new();
        select_target.unknown_dynamically_legal = Some(Box::new(|_, _, _| true));
        select_target.add_legal_dialect("const");
        select_target.add_legal_op(OpName::new("IE", "Convert"));
        select_target.add_dynamic_op(
            OpName::new("IE", "Select"),
            Box::new(|ctx, op, conv| {
                // isLegalSelectOp (:753-762)
                let data_elem = ctx.value(ctx.op(op).results[0]).ty.elem_type;
                if data_elem.is_float() {
                    conv.is_legal_op(ctx, op)
                } else {
                    true
                }
            }),
        );
        run_convert_precision(module, select_converter, select_target)
            .map_err(|e| PassError { pass, message: e })?;

        // --- 6. insertEpsilonClamp walks (:773-788) — loud on reach ---
        for op in module.walk_block(block) {
            let name = module.op(op).name.op.as_str();
            if name == "Divide" || name == "Power" {
                return Err(PassError {
                    pass,
                    message: format!(
                        "insertEpsilonClamp for IE.{name} not translated \
                         (convert_precision_to_fp.cpp:91-165)"
                    ),
                });
            }
        }
        Ok(())
    }
}

fn conv_args(ctx: &IrContext, func: OpId) -> Vec<ValueId> {
    ctx.op(func)
        .regions
        .first()
        .and_then(|&r| ctx.region(r).blocks.first())
        .map(|b| ctx.block(*b).args.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::OpBuilder;

    fn f32(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F32,
            MemoryKind::DDR,
        )
    }

    #[test]
    fn f32_graph_converts_to_f16_with_folded_const_casts() {
        // The mnist shape class: a conv-like 4D op reading the f32 arg
        // and an f32 const — the arg retypes in place (signature
        // conversion), the const is LEGAL so its user's target cast
        // materializes through createOrFold<IE::ConvertOp> which FOLDS
        // the const (convert.cpp:63-65) into a new f16 const.Declare.
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let arg = ctx.add_block_arg(body, f32(vec![1, 8, 28, 28]));
        let (conv_op, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let cst = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f32(vec![8, 1, 1])],
                body,
            );
            b.ctx().op_mut(cst).loc = Some("bias".into());
            let cv = b.ctx().op(cst).results[0];
            let conv_op = b.create(
                OpName::new("IE", "Add"),
                vec![arg, cv],
                vec![f32(vec![1, 8, 28, 28])],
                body,
            );
            b.ctx().op_mut(conv_op).loc = Some("plus".into());
            let av = b.ctx().op(conv_op).results[0];
            let ret = b.create(OpName::new("func", "return"), vec![av], vec![], body);
            (conv_op, ret)
        };
        let _ = ret;
        ConvertPrecisionToFPPass::default()
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the arg is f16 now
        assert_eq!(ctx.value(arg).ty.elem_type, ElemType::F16);
        let ops = ctx.walk_block(body);
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        // the old f32 const stays (dead — dialect conversion does not
        // DCE it), the folded f16 const appears, the Add clone reads it.
        assert_eq!(names, vec!["Declare", "Declare", "Add", "return"]);
        let new_const = ops[1];
        assert_eq!(
            ctx.value(ctx.op(new_const).results[0]).ty.elem_type,
            ElemType::F16
        );
        assert_eq!(
            ctx.op(new_const).loc.as_deref(),
            Some("bias.converted_to_f16")
        );
        let new_add = ops[2];
        assert_eq!(
            ctx.op(new_add).operands,
            vec![arg, ctx.op(new_const).results[0]]
        );
        assert_eq!(
            ctx.value(ctx.op(new_add).results[0]).ty.elem_type,
            ElemType::F16
        );
        let _ = conv_op;
    }

    #[test]
    fn f16_graph_is_a_noop() {
        // zdec2-class: everything f16 — the conversion is the identity,
        // all ops legal, no Converts.
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let arg = ctx.add_block_arg(body, f32(vec![8, 128]));
        ctx.values[arg.0 as usize].ty.elem_type = ElemType::F16;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mm = b.create(
                OpName::new("IE", "MatMul"),
                vec![arg, arg],
                vec![f32(vec![8, 8])],
                body,
            );
            let results = b.ctx().op(mm).results.clone();
            for r in results {
                b.ctx().values[r.0 as usize].ty.elem_type = ElemType::F16;
            }
            let mv = b.ctx().op(mm).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        ConvertPrecisionToFPPass::default()
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "f16 must be untouched");
        assert!(ctx
            .walk_block(body)
            .iter()
            .all(|&o| ctx.op(o).name.op != "Convert"));
    }

    #[test]
    fn f16_overflow_bit_check() {
        // the float16 conversion used by the clamp probe
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00); // -> inf
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
    }
}
