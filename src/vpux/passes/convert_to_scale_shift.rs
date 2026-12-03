//! `IE::createConvertToScaleShiftPass` — dialect/IE/transforms/passes/
//! convert_to_scale_shift.cpp (761 l), 1:1 (the corpus-relevant surface).
//!
//! The pipeline position: the trace's member 143 (buildConvertToEfficient-
//! OpsPipeline's post-convert-shape-to-4d tail — right before the member-144
//! Canonicalizer whose ScaleShift canonicalization folds the product into
//! the convs' bias operands).
//!
//! safeRunOnFunc's pattern set (:833-845):
//! - `ConvertBiasToScaleShift<IE::AddOp>` / `<IE::SubtractOp>` (benefit
//!   level 1) — TRANSLATED (the Add arm is the mnist route: the two
//!   conv-bias Adds become ScaleShift; the reference's member-143 dump
//!   carries exactly these). The Subtract-specific arms (the reversed
//!   const-minus-activation scale=-1 form, :441-461, and the Negative/
//!   Subtract bias negation, :429-437) are LOUD — no Subtract exists in
//!   the corpus.
//! - `FoldMultiplyHWSplatWeights` (benefit 0, :684-730) +
//!   `ConvertMultiplyToScaleShift` (benefit 1, :598-663) +
//!   `AdjustMultiplyLayoutToNHWC` (benefit 2, the enableNCEEltwiseMultiply
//!   arm) — the recorded scoped gaps: the reference's own zdec2 dump
//!   carries its 2 gated-FFN Multiplies UNCONVERTED at the pre-conversion
//!   position (the weights operands are computed values — the
//!   getConstParentOp check declines them), so no corpus path reaches
//!   these patterns.
//!
//! `verifyAndBroadcastInput` (:187-285) is translated on the
//! non-broadcast path (the rank-4 [1,C,1,1] bias form with the C dim
//! matching the output — the mnist form). The scalar-broadcast arm
//! (:225-273, the ContentAttr broadcast + the op-chain cloning) and the
//! spatial-transpose arms (:74-133, the H/W-expanded weights) are LOUD —
//! no corpus bias needs them.

use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};

/// const_attributes.cpp:52-64 `IE::getConstParentOp` (the canonicalizer's
/// copy is private; the pass form).
fn get_const_parent(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let mut parent = ctx.defining_op(v)?;
    loop {
        let name = ctx.op(parent).name.to_string();
        if matches!(
            name.as_str(),
            "IE.FakeQuantize"
                | "IE.Transpose"
                | "IE.Negative"
                | "IE.Reshape"
                | "IE.Broadcast"
                | "IE.AffineReshape"
        ) {
            parent = ctx.defining_op(ctx.op(parent).operands[0])?;
        } else {
            break;
        }
    }
    if ctx.op(parent).name == OpName::new("const", "Declare") {
        Some(parent)
    } else {
        None
    }
}

/// scale_shift_utils.cpp:12-24 `isScaleShiftAdaptationSupported` — the
/// bias operand's element type is F16 (the Add/Subtract case).
fn is_scale_shift_adaptation_supported(ctx: &IrContext, op: OpId) -> bool {
    let input2 = ctx.op(op).operands[1];
    matches!(
        ctx.value(input2).ty.elem_type,
        crate::vpux::ir::types::ElemType::F16
    )
}

/// convert_to_scale_shift.cpp:187-285 `verifyAndBroadcastInput` — the
/// non-broadcast path: both shapes rank 4, the input [1, C, 1, 1] with
/// C matching the output's C (or the broadcast arm — loud below).
/// The mlir `success`/`failure` contract: Ok(true) = proceed with the
/// conversion, Ok(false) = the pattern DECLINES (verifyAndBroadcastInput
/// failed — MILE-12: the [1,1,1,1536] W-form bias Adds hit the W != 1
/// decline; returning "proceed" there was the ScaleShift +84 row's bug).
fn verify_and_broadcast_input(
    ctx: &IrContext,
    op: OpId,
    input_shape: &[i64],
    output_shape: &[i64],
) -> Result<bool, String> {
    if input_shape.len() != 4 || output_shape.len() != 4 {
        return Ok(false);
    }
    if input_shape[0] != 1 || input_shape[2] != 1 || input_shape[3] != 1 {
        return Ok(false);
    }
    if input_shape[1] != output_shape[1] && input_shape[1] != 1 {
        return Ok(false);
    }
    if input_shape[1] != output_shape[1] && input_shape[1] == 1 {
        return Err(format!(
            "ConvertToScaleShift: the scalar-broadcast arm (convert_to_scale_shift.cpp:225-273, \
             transformContentAttr().broadcast + checkIfNeedToCloneOpChain) is not translated — \
             the bias at '{:?}' is a [1,1,1,1] scalar needing a C broadcast",
            ctx.op(op).loc
        ));
    }
    Ok(true)
}

/// convert_to_scale_shift.cpp:335-452 `ConvertBiasToScaleShift<BiasTypeOp>`
/// — the Add arm (the Subtract-specific arms are loud).
struct ConvertBiasToScaleShift {
    root: OpName,
}

impl RewritePattern for ConvertBiasToScaleShift {
    fn name(&self) -> &'static str {
        "ConvertToScaleShiftPass::ConvertBiasToScaleShift"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_scale_shift.cpp:335-452"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.root {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() != 2 {
            return Ok(false);
        }
        // :337-341 — ScaleShift supports F16 only
        if !is_scale_shift_adaptation_supported(rw.ctx, op) {
            return Ok(false);
        }
        // :343-347 — the static_scale attribute bars the conversion
        if rw.ctx.get_attr(op, "static_scale").is_some() {
            return Ok(false);
        }
        // :349-352 — the in/out element types must match
        let in_elem = rw.ctx.value(od.operands[1]).ty.elem_type;
        let out_elem = rw.ctx.value(od.results[0]).ty.elem_type;
        if in_elem != out_elem {
            return Ok(false);
        }
        if self.root.op == "Subtract" {
            // MILE-3 DSIE2: the LLM mask chain's Subtracts reach the
            // pass — both arms translated.
            let operands: Vec<ValueId> = rw.ctx.op(op).operands.clone();
            let out_result = od.results[0];
            // (:401-416) — Subtract(const, activation) =>
            // ScaleShift(activation, scale=-1, bias=const); the
            // equal-shape form declines.
            if get_const_parent(rw.ctx, operands[0]).is_some() {
                // (const, activation) — the reversed form below
                let (i1, i2) = (operands[0], operands[1]);
                if rw.ctx.value(i1).ty.shape.raw() == rw.ctx.value(i2).ty.shape.raw() {
                    return Ok(false);
                }
                let mul_out_shape = rw.ctx.value(out_result).ty.shape.raw().to_vec();
                let activation_input = i1;
                let bias_const_val = i2;
                let out_channels = mul_out_shape[1];
                let elem_type = rw.ctx.value(out_result).ty.elem_type;
                let scale_ty = NdType::new(
                    Shape(vec![1, out_channels, 1, 1]),
                    DimsOrder::from_num_dims(4),
                    elem_type,
                    rw.ctx.value(out_result).ty.mem_kind,
                );
                let neg_bytes = splat_bytes(elem_type, -1.0, out_channels as usize);
                let scale_const =
                    rw.create_before(op, OpName::new("const", "Declare"), vec![], vec![scale_ty]);
                rw.ctx.op_mut(scale_const).loc = Some(crate::vpux::dialect::ie::append_loc_str(
                    &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                    "neg_scale",
                ));
                if let Some(bytes) = neg_bytes {
                    rw.ctx
                        .set_attr(scale_const, "content_bytes", Attribute::Bytes(bytes));
                }
                let scale_val = rw.ctx.op(scale_const).results[0];
                let out_ty = rw.ctx.value(out_result).ty.clone();
                let new = rw.create_before(
                    op,
                    OpName::new("IE", "ScaleShift"),
                    vec![activation_input, scale_val, bias_const_val],
                    vec![out_ty],
                );
                rw.ctx.set_attr(
                    new,
                    "operandSegmentSizes",
                    Attribute::IntArray(vec![1, 1, 1]),
                );
                let out = rw.ctx.op(new).results[0];
                rw.replace_op(op, &[out]);
                return Ok(true);
            }
            // (:429-437) — Subtract(activation, const): the bias const
            // is rescaled by -1
            let (activation_input, bias_input) = {
                let (i1, i2) = (operands[0], operands[1]);
                if get_const_parent(rw.ctx, i1).is_none() {
                    (i1, i2)
                } else {
                    (i2, i1)
                }
            };
            if get_const_parent(rw.ctx, bias_input).is_none() {
                return Ok(false);
            }
            let Some(bias_const) = get_const_parent(rw.ctx, bias_input) else {
                return Ok(false);
            };
            let negated = rescale_const(rw.ctx, InsertPos::Before(op), bias_const, -1.0)?;
            let negated_val = rw.ctx.op(negated).results[0];
            let out_ty = rw.ctx.value(out_result).ty.clone();
            let new = rw.create_before(
                op,
                OpName::new("IE", "ScaleShift"),
                vec![activation_input, negated_val],
                vec![out_ty],
            );
            rw.ctx.set_attr(
                new,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 0, 1]),
            );
            let out = rw.ctx.op(new).results[0];
            rw.replace_op(op, &[out]);
            return Ok(true);
        }
        // :354-358 — the activation is the non-const side, the bias the
        // const one
        let (input1, input2) = (od.operands[0], od.operands[1]);
        let lhs_is_activation = get_const_parent(rw.ctx, input1).is_none();
        let (activation_input, bias_input) = if lhs_is_activation {
            (input1, input2)
        } else {
            (input2, input1)
        };
        if get_const_parent(rw.ctx, bias_input).is_none() {
            return Ok(false);
        }
        // :360-376 — verifyAndBroadcastInput (the non-broadcast path; the
        // broadcast/spatial-transpose arms are loud)
        let mul_out_shape = rw.ctx.value(od.results[0]).ty.shape.raw().to_vec();
        let biases_shape = rw.ctx.value(bias_input).ty.shape.raw().to_vec();
        if !verify_and_broadcast_input(rw.ctx, op, &biases_shape, &mul_out_shape)? {
            return Ok(false);
        }
        // :429-437 — the Negative/Subtract bias negation: no corpus path
        if rw
            .ctx
            .defining_op(bias_input)
            .map(|d| rw.ctx.op(d).name.to_string())
            .is_some_and(|n| n == "IE.Negative")
        {
            return Err(
                "ConvertToScaleShift: the Negative-bias negation (convert_to_scale_shift.cpp:\
                 429-437) is not translated — no corpus path reaches it"
                    .into(),
            );
        }
        // :464-465 — replaceOpWithNewOp<IE::ScaleShiftOp>(type, activation,
        // /*weights=*/nullptr, biases)
        let out_ty = rw.ctx.value(od.results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("IE", "ScaleShift"),
            vec![activation_input, bias_input],
            vec![out_ty],
        );
        rw.ctx.set_attr(
            new,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 0, 1]),
        );
        let out = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// Const::createFloatConst — the splat byte window at the element type
/// (f16/f32/f64; bf16 not produced by the corpus paths).
fn splat_bytes(
    elem: crate::vpux::ir::types::ElemType,
    value: f32,
    count: usize,
) -> Option<Vec<u8>> {
    use crate::vpux::ir::types::ElemType;
    let mut out = Vec::new();
    for _ in 0..count {
        match elem {
            ElemType::F16 => out.extend_from_slice(
                &crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(value).to_le_bytes(),
            ),
            ElemType::F32 => out.extend_from_slice(&value.to_le_bytes()),
            ElemType::F64 => out.extend_from_slice(&(value as f64).to_le_bytes()),
            _ => return None,
        }
    }
    Some(out)
}

/// biasConst.transformContentAttr().rescale(-1.0) — a new const with
/// every element negated (the byte window at the final element type).
fn rescale_const(
    ctx: &mut IrContext,
    pos: crate::vpux::ir::InsertPos,
    decl: OpId,
    factor: f32,
) -> Result<OpId, String> {
    let bytes = match ctx.get_attr(decl, "content_bytes") {
        Some(Attribute::Bytes(b)) => b.clone(),
        _ => return Err("ConvertToScaleShift: bias const without content".into()),
    };
    let ty = ctx.value(ctx.op(decl).results[0]).ty.clone();
    let per = match ty.elem_type {
        crate::vpux::ir::types::ElemType::F16 => 2,
        crate::vpux::ir::types::ElemType::F32 => 4,
        crate::vpux::ir::types::ElemType::F64 => 8,
        other => return Err(format!("ConvertToScaleShift: rescale on {other:?} const")),
    };
    let mut new_bytes = Vec::with_capacity(bytes.len());
    for w in bytes.chunks(per) {
        let v = match per {
            2 => {
                let h = u16::from_le_bytes([w[0], w[1]]);
                crate::vpux::dialect::ie::f16_bits_to_f32_pub(h)
            }
            4 => f32::from_le_bytes([w[0], w[1], w[2], w[3]]),
            _ => f64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]) as f32,
        };
        let scaled = v * factor;
        match per {
            2 => new_bytes.extend_from_slice(
                &crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(scaled)
                    .to_le_bytes(),
            ),
            4 => new_bytes.extend_from_slice(&scaled.to_le_bytes()),
            _ => new_bytes.extend_from_slice(&(scaled as f64).to_le_bytes()),
        }
    }
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![ty],
        Some(crate::vpux::dialect::ie::take_op_loc(
            ctx,
            decl_for_loc(ctx, decl),
            "bias_in",
        )),
        pos,
    );
    ctx.set_attr(new, "content_bytes", Attribute::Bytes(new_bytes));
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, decl);
    Ok(new)
}

fn decl_for_loc(_ctx: &IrContext, decl: OpId) -> OpId {
    decl
}

/// convert_to_scale_shift.cpp:833-845 `ConvertToScaleShiftPass::
/// safeRunOnFunc` — applyPatternsGreedily over the pattern set (the
/// Multiply patterns are the recorded scoped gaps, see the module doc).
pub struct ConvertToScaleShiftPass;

impl Pass for ConvertToScaleShiftPass {
    fn name(&self) -> &'static str {
        "IE.convert-to-scale-shift"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_to_scale_shift.cpp:833-845"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(ConvertBiasToScaleShift {
                root: OpName::new("IE", "Add"),
            }));
            // the Subtract instantiation of the same template (loud arms)
            set.add(Box::new(ConvertBiasToScaleShift {
                root: OpName::new("IE", "Subtract"),
            }));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.convert-to-scale-shift",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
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

    /// convert_to_scale_shift.cpp:464 — the mnist form: Add(conv_out
    /// [1,8,28,28], const [1,8,1,1]) becomes ScaleShift with the
    /// operandSegmentSizes [1,0,1] (weights elided).
    #[test]
    fn add_bias_becomes_scale_shift() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let act = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let bias = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 8, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(bias, "content", Attribute::Bytes(vec![0u8; 8 * 2]));
            let (av, bv) = (b.ctx().op(act).results[0], b.ctx().op(bias).results[0]);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, bv],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            b.ctx().op_mut(add).loc = Some("Plus30".into());
            let out = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        ConvertToScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Convolution".to_string(),
                "const.Declare".to_string(),
                "IE.ScaleShift".to_string(),
                "func.return".to_string(),
            ]
        );
        let ss = ops[2];
        assert_eq!(ctx.op(ss).operands.len(), 2);
        assert_eq!(
            ctx.get_attr(ss, "operandSegmentSizes")
                .and_then(|a| a.as_int_array()),
            Some(vec![1, 0, 1].as_slice())
        );
    }

    /// the non-const bias declines (getConstParentOp fails).
    #[test]
    fn non_const_bias_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let c = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 1, 1])],
                body,
            );
            let (av, cv) = (b.ctx().op(a).results[0], b.ctx().op(c).results[0]);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, cv],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let out = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        ConvertToScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "no conversion");
    }

    /// the f32 bias declines (isScaleShiftAdaptationSupported).
    #[test]
    fn f32_bias_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(
                OpName::new("IE", "Convolution"),
                vec![],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let bias = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    Shape(vec![1, 8, 1, 1]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F32,
                    MemoryKind::DDR,
                )],
                body,
            );
            let (av, bv) = (b.ctx().op(a).results[0], b.ctx().op(bias).results[0]);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, bv],
                vec![f16(vec![1, 8, 28, 28])],
                body,
            );
            let out = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        ConvertToScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "no conversion");
    }
}
