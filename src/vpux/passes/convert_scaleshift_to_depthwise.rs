//! The `buildScaleShiftProcessingPipeline` members (IE pipelines.cpp
//! :410-418): `AdjustScaleShiftForDWConv` + `ConvertBroadcastToTile` +
//! `ConvertScaleShiftToDW` + the trailing Canonicalizer.
//!
//! THE MILE-13 GROUPCONV −28 ROW OWNER (dump-first pinned,
//! probe-ds13-css2dw / -css2dw-after): the reference's
//! ConvertScaleShiftToDW fires 28x on the ConvertMultiplyToScaleShift
//! products — `ScaleShift(add, [1,12,1,1])` at [1,12,1,128] becomes
//! `IE.GroupConvolution(add, weights [12,1,1,1]) {groups = 12}` (the
//! 1x1 depthwise form; the weights Reshape folds on the const). The
//! exit dump's `[1,48,1,32] groups=48` form is the LATE BAND's
//! restructure of these same 28 ops (ShapeCast view remaps — not this
//! block).
//!
//! AdjustScaleShiftForDWConv declines on this graph (its N>1 gate —
//! every activation is N=1); ConvertBroadcastToTile is the recorded
//! gap (no IE.Broadcast at the pinned member — the walk census).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};

/// scale_shift_utils.cpp:25-50 `isBeneficialConvertScaleShiftToDW` —
/// the const-biases gate; the NHWC-layout lambda's result is UNUSED
/// (both branches return success — the reference's own dead check,
/// translated 1:1 with the note).
fn is_beneficial_convert_scale_shift_to_dw(ctx: &IrContext, op: OpId) -> Result<bool, String> {
    // the biases operand position: operandSegmentSizes [1, w, b] — the
    // ELIDED-weights form [1, 0, 1] puts the biases at operand 1 (the
    // reference's getBiases() is segment-aware; the qwen round-2's 29th
    // ScaleShift — the model-root mask Add's product — is [1, 0, 1])
    let segments = ctx
        .get_attr(op, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|v| v.to_vec())
        .unwrap_or_else(|| vec![1, 1, 0]);
    if segments.len() == 3 && segments[2] == 1 {
        let biases_idx = 1 + segments[1] as usize;
        if let Some(&biases) = ctx.op(op).operands.get(biases_idx) {
            if super::convert_to_scale_shift::get_const_parent_pub(ctx, biases).is_none() {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// adjust_scale_shift_for_dw_conv.cpp:98-133
/// `AdjustScaleShiftForDWConvPass::ScaleShiftOpConverter` — the N>1
/// merge-NC rewrite's gate (the corpus graph is N=1 everywhere: the
/// gate declines; the mergeNCAndRewrite arm is loud on reach).
struct AdjustScaleShiftForDwConverter;

impl RewritePattern for AdjustScaleShiftForDwConverter {
    fn name(&self) -> &'static str {
        "AdjustScaleShiftForDWConvPass::ScaleShiftOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_scale_shift_for_dw_conv.cpp:98-133"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScaleShift"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ScaleShift") {
            return Ok(false);
        }
        let input_shape = rw
            .ctx
            .value(rw.ctx.op(op).operands[0])
            .ty
            .shape
            .raw()
            .to_vec();
        // :103-106 — rank 4 with N > 1
        if input_shape.len() != 4 || input_shape[0] == 1 {
            return Ok(false);
        }
        if !is_beneficial_convert_scale_shift_to_dw(rw.ctx, op)? {
            return Ok(false);
        }
        Err(
            "AdjustScaleShiftForDWConv: the mergeNCAndRewrite arm (adjust_scale_shift_for_dw_\
             conv.cpp:30-61, the [1, N*C, H, W] restructure) is not translated — no corpus \
             path reaches it (every activation is N=1)"
                .into(),
        )
    }
}

/// adjust_scale_shift_for_dw_conv.cpp:139-148 `safeRunOnFunc`.
pub struct AdjustScaleShiftForDWConvPass;

impl Pass for AdjustScaleShiftForDWConvPass {
    fn name(&self) -> &'static str {
        "IE.adjust-scale-shift-for-dw"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_scale_shift_for_dw_conv.cpp:139-148"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(AdjustScaleShiftForDwConverter));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.adjust-scale-shift-for-dw",
                message: e,
            })?;
        }
        Ok(())
    }
}

/// convert_scaleshift_to_depthwise.cpp:63-142
/// `ConvertScaleShiftToDWPass::ScaleShiftOpConverter`.
struct ScaleShiftToDwConverter;

impl RewritePattern for ScaleShiftToDwConverter {
    fn name(&self) -> &'static str {
        "ConvertScaleShiftToDWPass::ScaleShiftOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_scaleshift_to_depthwise.cpp:63-142"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScaleShift"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ScaleShift") {
            return Ok(false);
        }
        if !is_beneficial_convert_scale_shift_to_dw(rw.ctx, op)? {
            return Ok(false);
        }
        let segments = rw
            .ctx
            .get_attr(op, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .unwrap_or_else(|| vec![1, 1, 0]);
        let has_weights = segments.get(1) == Some(&1);
        let has_biases = segments.get(2) == Some(&1);
        let out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let group = out_shape[1]; // Dims4D::Act::C
        let kernel_size = 1i64;
        let weight_shape = vec![group, 1, kernel_size, kernel_size];

        // :103-123 — the weights arm
        let weights: ValueId = if has_weights {
            let multiply = rw.ctx.op(op).operands[1];
            // rewriter.createOrFold<IE::ReshapeOp>(multiply, [C,1,1,1])
            ie::create_or_fold_reshape(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                multiply,
                weight_shape,
            )
        } else {
            // :107-123 — createConstOp(1.0): the [C,1,1,1] splat-1.0
            // weights (the reference's [1,1,1,1] const with the
            // per-dim ContentAttr broadcasts — realized values on this
            // substrate, the dequantize-const precedent), and the
            // artificial input-FQ wrap when the ScaleShift's input is
            // FakeQuantize-defined (levels 255 / the low-FP type, the
            // input FQ's auto_broadcast — qwen's model-root product is
            // Transpose-defined, the wrap skips)
            let elem = out_ty.elem_type;
            let weight_elems: usize = weight_shape.iter().product::<i64>() as usize;
            let bytes = crate::vpux::passes::convert_to_scale_shift::splat_bytes_pub(
                elem,
                1.0,
                weight_elems,
            )
            .ok_or_else(|| {
                "ConvertScaleShiftToDW: the splat-1.0 weights const needs an \
                     f16/f32/f64 element type"
                    .to_string()
            })?;
            let w_ty = NdType::new(
                crate::vpux::ir::types::Shape(weight_shape.clone()),
                out_ty.order,
                elem,
                out_ty.mem_kind,
            );
            let cst = rw.create_before(op, OpName::new("const", "Declare"), vec![], vec![w_ty]);
            rw.ctx.op_mut(cst).loc = rw.ctx.op(op).loc.clone();
            rw.ctx
                .set_attr(cst, "content_bytes", Attribute::Bytes(bytes.into()));
            let mut weights = rw.ctx.op(cst).results[0];
            let input_fq = rw
                .ctx
                .defining_op(rw.ctx.op(op).operands[0])
                .filter(|&p| rw.ctx.op(p).name == OpName::new("IE", "FakeQuantize"));
            if let Some(fq) = input_fq {
                let fq_out_ty = rw.ctx.value(weights).ty.clone();
                let new_fq = rw.create_before(
                    op,
                    OpName::new("IE", "FakeQuantize"),
                    vec![weights; 5],
                    vec![fq_out_ty],
                );
                rw.ctx.op_mut(new_fq).loc = rw.ctx.op(op).loc.clone();
                for key in ["low_fp_type", "levels", "auto_broadcast"] {
                    if let Some(a) = rw.ctx.get_attr(fq, key).cloned() {
                        rw.ctx.set_attr(new_fq, key, a);
                    }
                }
                if rw.ctx.get_attr(new_fq, "levels").is_none()
                    && rw.ctx.get_attr(new_fq, "low_fp_type").is_none()
                {
                    rw.ctx.set_attr(
                        new_fq,
                        "levels",
                        Attribute::Int {
                            value: 255,
                            width: 32,
                        },
                    );
                }
                weights = rw.ctx.op(new_fq).results[0];
            }
            weights
        };

        // :125-135 — the [1,1,1,1]-bias expansion to output channels
        let mut operands = vec![rw.ctx.op(op).operands[0], weights];
        if has_biases {
            // the ELIDED-weights form [1, 0, 1] puts the biases at
            // operand 1 (getBiases() is segment-aware in the reference)
            let biases_idx = 1 + segments[1] as usize;
            let biases = rw.ctx.op(op).operands[biases_idx];
            let bias_shape = rw.ctx.value(biases).ty.shape.raw().to_vec();
            if bias_shape[1] == 1 {
                let expanded = ie::create_or_fold_reshape(
                    rw.ctx,
                    crate::vpux::ir::InsertPos::Before(op),
                    &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                    biases,
                    vec![1, out_shape[1], kernel_size, kernel_size],
                );
                operands.push(expanded);
            } else {
                operands.push(biases);
            }
        }

        // :137-139 — the GroupConvolution
        let conv_ty = NdType::new(
            crate::vpux::ir::types::Shape(out_shape),
            out_ty.order,
            out_ty.elem_type,
            out_ty.mem_kind,
        );
        let new = rw.create_before(
            op,
            OpName::new("IE", "GroupConvolution"),
            operands,
            vec![conv_ty],
        );
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
            (
                "groups",
                Attribute::Int {
                    value: group,
                    width: 64,
                },
            ),
        ] {
            rw.ctx.set_attr(new, k, v);
        }
        let out = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// convert_scaleshift_to_depthwise.cpp:148-157 `safeRunOnFunc`.
pub struct ConvertScaleShiftToDWPass;

impl Pass for ConvertScaleShiftToDWPass {
    fn name(&self) -> &'static str {
        "IE.convert-scaleshift-to-dw"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_scaleshift_to_depthwise.cpp:148-157"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(ScaleShiftToDwConverter));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.convert-scaleshift-to-dw",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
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

    /// The corpus fire: ScaleShift(add [1,12,1,128], weights
    /// [1,12,1,1]) becomes GroupConvolution groups=12 with the folded
    /// [12,1,1,1] weights const.
    #[test]
    fn scale_shift_becomes_dw_group_conv() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let ss;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let act = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 12, 1, 128])],
                body,
            );
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 12, 1, 1])],
                body,
            );
            let bits = crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(0.25);
            b.ctx().set_attr(
                w,
                "content_bytes",
                Attribute::Bytes(vec![bits.to_le_bytes(); 12].concat().into()),
            );
            let (av, wv) = (b.ctx().op(act).results[0], b.ctx().op(w).results[0]);
            ss = b.create(
                OpName::new("IE", "ScaleShift"),
                vec![av, wv],
                vec![f16(vec![1, 12, 1, 128])],
                body,
            );
            b.ctx().set_attr(
                ss,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 1, 0]),
            );
            let out = b.ctx().op(ss).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(ScaleShiftToDwConverter
            .match_and_rewrite(ss, &mut rw)
            .unwrap());
        let gc = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(gc, "groups").and_then(|a| a.as_int()),
            Some(12)
        );
        assert_eq!(
            ctx.get_attr(gc, "strides").and_then(|a| a.as_int_array()),
            Some(vec![1, 1].as_slice())
        );
        // the weights const folded to [12,1,1,1]
        let weights = ctx.op(gc).operands[1];
        assert_eq!(
            ctx.value(weights).ty.shape.raw().to_vec(),
            vec![12, 1, 1, 1]
        );
    }

    /// AdjustScaleShiftForDWConv declines at N == 1.
    #[test]
    fn adjust_declines_at_n1() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let ss;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let act = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 12, 1, 128])],
                body,
            );
            let (av,) = (b.ctx().op(act).results[0],);
            ss = b.create(
                OpName::new("IE", "ScaleShift"),
                vec![av],
                vec![f16(vec![1, 12, 1, 128])],
                body,
            );
            b.ctx().set_attr(
                ss,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 1, 0]),
            );
            let out = b.ctx().op(ss).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(!AdjustScaleShiftForDwConverter
            .match_and_rewrite(ss, &mut rw)
            .unwrap());
    }

    /// QWEN ROUND-2: the weights-less ScaleShift ([1, 0, 1] segments —
    /// the model-root mask Add's product) becomes the DW GroupConvolution
    /// with the splat-1.0 [C,1,1,1] weights (the 29th).
    #[test]
    fn weights_less_scaleshift_becomes_dw_groupconv() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 1152, 1, 1]));
        let cst = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 1152, 1, 1])],
                body,
            )
        };
        ctx.set_attr(
            cst,
            "content_bytes",
            Attribute::Bytes(vec![0u8; 1152 * 2].into()),
        );
        let cst_v = ctx.op(cst).results[0];
        let ss = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                OpName::new("IE", "ScaleShift"),
                vec![arg, cst_v],
                vec![f16(vec![1, 1152, 1, 1])],
                body,
            )
        };
        ctx.set_attr(
            ss,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 0, 1]),
        );
        let out = ctx.op(ss).results[0];
        {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let mut pass = ConvertScaleShiftToDWPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        let conv = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .expect("the DW GroupConvolution was not created");
        assert_eq!(
            ctx.value(ctx.op(conv).results[0]).ty.shape.raw(),
            &vec![1, 1152, 1, 1][..]
        );
        assert_eq!(
            ctx.get_attr(conv, "groups").and_then(|a| match a {
                Attribute::Int { value, .. } => Some(*value),
                _ => None,
            }),
            Some(1152)
        );
        // the weights operand is the splat-1.0 const [1152,1,1,1]
        let w = ctx.op(conv).operands[1];
        assert_eq!(ctx.value(w).ty.shape.raw(), &vec![1152, 1, 1, 1][..]);
        assert_eq!(
            ctx.defining_op(w).map(|d| ctx.op(d).name.clone()),
            Some(OpName::new("const", "Declare"))
        );
        let _ = ss;
    }
}
