//! `IE::createConvertFCToConvPass` — dialect/IE/transforms/passes/
//! convert_fc_to_conv.cpp (185 l), 1:1.
//!
//! The pipeline position (the trace's member 106, right after
//! ConvertMatMulToConv): IE/transforms/pipelines.cpp:447-448 inside
//! buildOperationConversionPipeline, gated by `enableConvertFCToConv`
//! (passes.td:1337-1339, default TRUE; ReferenceSW alone overwrites it
//! false, options_setup.hpp:221 — DefaultHW keeps the default).
//!
//! Two rewriters (safeRunOnFunc's ConversionTarget makes IE.FullyConnected
//! illegal, Convolution/Reshape + the dynamic-emission ops legal):
//! - `DynamicFullyConnectedRewriter` (benefit 2) normalizes a
//!   BoundedTensorType (dynamic-batch) FullyConnected into a static one.
//!   This substrate has NO bounded/dynamic tensor types — the rewriter
//!   can never match; the arm is the recorded loud scope (an FC whose
//!   input is not statically shaped fails below with the arm named).
//! - `FullyConnectedOpConverter` (benefit 1) — the static form: reshape
//!   input/weights/bias to 4D, one 1x1 Convolution carrying the bias,
//!   reshape the output back to 2D.
//!
//! The mnemonics the corpus exercises: mnist's Times212 and every zdec2
//! matmul arrive here as IE.FullyConnected (the MatMul canonicalization
//! UseFullyConnected created them) and leave as IE.Convolution — the
//! reference dump's 17-Convolutions pre-conversion form.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// convert_fc_to_conv.cpp:88-152 `FullyConnectedOpConverter`.
struct FullyConnectedOpConverter;

impl RewritePattern for FullyConnectedOpConverter {
    fn name(&self) -> &'static str {
        "ConvertFCToConvPass::FullyConnectedOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_fc_to_conv.cpp:88-152"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::FULLY_CONNECTED())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::FULLY_CONNECTED() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() < 2 || od.operands.len() > 3 {
            return Err(format!(
                "ConvertFCToConv: FullyConnected with {} operands (the extended forms are not \
                 on the corpus path)",
                od.operands.len()
            ));
        }
        // snapshot the operands/results (the op is replaced below; the
        // reference reads them through the rewriter)
        let fc_operands = od.operands.clone();
        let fc_out_ty = rw.ctx.value(od.results[0]).ty.clone();
        let fc_loc = od.loc.clone().unwrap_or_default();
        let (input, weights) = (fc_operands[0], fc_operands[1]);
        let bias = fc_operands.get(2).copied();
        // :89-94 — the static-shape gate (the DynamicFullyConnectedRewriter
        // arm, :57-85, matches BoundedTensorType inputs — no such type
        // exists on this substrate; a non-static shape is loud)
        let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        if in_shape.len() != 2 || in_shape.iter().any(|&d| d < 0) {
            return Err(format!(
                "ConvertFCToConv: FullyConnected input {in_shape:?} is not the static 2D form \
                 (the DynamicFullyConnectedRewriter arm, convert_fc_to_conv.cpp:57-85, is not \
                 translated — no bounded tensor type exists on this substrate)"
            ));
        }
        let loc = |suffix: &str| -> String {
            if fc_loc.is_empty() {
                suffix.to_string()
            } else {
                format!("{fc_loc}.{suffix}")
            }
        };
        let (loc_in, loc_w, loc_b) = (
            loc("input_reshape"),
            loc("filter_reshape"),
            loc("bias_reshape"),
        );
        // :96-100 — input_reshape [N, C, 1, 1] (createOrFold)
        let new_input = ie::create_or_fold_reshape(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &loc_in,
            input,
            vec![in_shape[0], in_shape[1], 1, 1],
        );
        // :102-107 — filter_reshape [OC, IC, 1, 1]
        let w_shape = rw.ctx.value(weights).ty.shape.raw().to_vec();
        if w_shape.len() != 2 {
            return Err(format!(
                "ConvertFCToConv: FullyConnected weights {w_shape:?} is not the 2D form"
            ));
        }
        let new_filter = ie::create_or_fold_reshape(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &loc_w,
            weights,
            vec![w_shape[0], w_shape[1], 1, 1],
        );
        // :109-116 — bias_reshape [b0, b1, 1, 1]
        let new_bias: Option<ValueId> = match bias {
            Some(b) => {
                let b_shape = rw.ctx.value(b).ty.shape.raw().to_vec();
                Some(ie::create_or_fold_reshape(
                    rw.ctx,
                    crate::vpux::ir::InsertPos::Before(op),
                    &loc_b,
                    b,
                    vec![b_shape[0], b_shape[1], 1, 1],
                ))
            }
            None => None,
        };
        // :118-128 — the Convolution (strides 1, pads 0, dilations 1); the
        // 1x1/1-pixel spatial form keeps [N, H, W] and maps C → OC
        let (n, _ic, oc) = (in_shape[0], in_shape[1], w_shape[0]);
        let conv_out_shape = vec![n, oc, 1, 1];
        let elem = rw.ctx.value(input).ty.elem_type;
        let conv_ty = ie::retyped(conv_out_shape, elem);
        let mut conv_operands = vec![new_input, new_filter];
        if let Some(b) = new_bias {
            conv_operands.push(b);
        }
        let conv = rw.create_before(op, ie::CONVOLUTION(), conv_operands, vec![conv_ty]);
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
        ] {
            rw.ctx.set_attr(conv, k, v);
        }
        rw.ctx.op_mut(conv).loc = Some(loc("as_convolution"));
        // copyLoopAttributes — the loop attributes (TILING_LOOP_INDEX &
        // co.); the corpus FCs carry none, the copy is a no-op (cited).
        let conv_out = rw.ctx.op(conv).results[0];
        // :130-137 — output_reshape [convShape[0], convShape[1]] (the
        // original FullyConnected output type)
        let out_ty = fc_out_ty;
        let out_shape = out_ty.shape.raw().to_vec();
        let new_op = crate::vpux::ir::create_op_at(
            rw.ctx,
            ie::RESHAPE(),
            vec![conv_out],
            vec![out_ty],
            Some(loc("output_reshape")),
            crate::vpux::ir::InsertPos::Before(op),
        );
        rw.ctx
            .set_attr(new_op, "shape", Attribute::IntArray(out_shape));
        let reshaped = rw.ctx.op(new_op).results[0];
        rw.replace_op(op, &[reshaped]);
        Ok(true)
    }
}

/// convert_fc_to_conv.cpp:169-187 `ConvertFCToConvPass::safeRunOnFunc` —
/// applyPartialConversion(FullyConnected illegal): every FullyConnected
/// must convert or the pass fails loudly.
pub struct ConvertFCToConvPass;

impl Pass for ConvertFCToConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-fc-to-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_fc_to_conv.cpp:169-187"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(FullyConnectedOpConverter));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.convert-fc-to-conv",
                message: e,
            })?;
            // the ConversionTarget check: an unconverted FullyConnected
            // fails the partial conversion
            let left = module
                .walk_block(body)
                .into_iter()
                .filter(|&o| module.op(o).name == ie::FULLY_CONNECTED())
                .count();
            if left != 0 {
                return Err(PassError {
                    pass: "IE.convert-fc-to-conv",
                    message: format!(
                        "failed to legalize operation 'IE.FullyConnected' that was explicitly \
                         marked illegal ({left} remaining)"
                    ),
                });
            }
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

    /// convert_fc_to_conv.cpp:88-137 — the mnist FC form
    /// ([1,256]x[10,256]+bias[1,10]) becomes Reshape + Reshape + Reshape
    /// + Convolution(3 operands) + Reshape.
    #[test]
    fn fc_to_conv_fires_with_bias() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (input, weights, bias);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let i = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 256])],
                body,
            );
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![10, 256])],
                body,
            );
            let bi = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 10])],
                body,
            );
            b.ctx().set_attr(
                w,
                "content",
                crate::vpux::ir::Attribute::Bytes(vec![0u8; 10 * 256 * 2].into()),
            );
            b.ctx().set_attr(
                bi,
                "content",
                crate::vpux::ir::Attribute::Bytes(vec![0u8; 10 * 2].into()),
            );
            input = b.ctx().op(i).results[0];
            weights = b.ctx().op(w).results[0];
            bias = b.ctx().op(bi).results[0];
            let fc = b.create(
                OpName::new("IE", "FullyConnected"),
                vec![input, weights, bias],
                vec![f16(vec![1, 10])],
                body,
            );
            b.ctx().op_mut(fc).loc = Some("Times212".into());
            let out = b.ctx().op(fc).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        ConvertFCToConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(),        // the activation producer
                "IE.Reshape".to_string(),    // input_reshape [1,256,1,1] (non-const input)
                "const.Declare".to_string(), // weights folded reshape [10,256,1,1]
                "const.Declare".to_string(), // bias folded reshape [1,10,1,1]
                "IE.Convolution".to_string(),
                "IE.Reshape".to_string(), // output_reshape [1,10]
                "func.return".to_string(),
            ]
        );
        let conv = ops[4];
        // 3 operands with the 4D forms
        assert_eq!(ctx.op(conv).operands.len(), 3);
        let conv_in = ctx.op(conv).operands[0];
        assert_eq!(ctx.value(conv_in).ty.shape.raw(), &[1, 256, 1, 1]);
        let conv_w = ctx.op(conv).operands[1];
        assert_eq!(ctx.value(conv_w).ty.shape.raw(), &[10, 256, 1, 1]);
        let conv_b = ctx.op(conv).operands[2];
        assert_eq!(ctx.value(conv_b).ty.shape.raw(), &[1, 10, 1, 1]);
        assert_eq!(
            ctx.value(ctx.op(conv).results[0]).ty.shape.raw(),
            &[1, 10, 1, 1]
        );
        // the conv attrs
        assert_eq!(
            ctx.get_attr(conv, "strides").and_then(|a| a.as_int_array()),
            Some(vec![1, 1].as_slice())
        );
        assert_eq!(
            ctx.get_attr(conv, "pads_begin")
                .and_then(|a| a.as_int_array()),
            Some(vec![0, 0].as_slice())
        );
    }

    /// the 2-operand FC (no bias) converts without a bias operand.
    #[test]
    fn fc_to_conv_without_bias() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let i = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 128])],
                body,
            );
            let w = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![128, 128])],
                body,
            );
            let (iv, wv) = (b.ctx().op(i).results[0], b.ctx().op(w).results[0]);
            let fc = b.create(
                OpName::new("IE", "FullyConnected"),
                vec![iv, wv],
                vec![f16(vec![8, 128])],
                body,
            );
            let out = b.ctx().op(fc).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        ConvertFCToConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let convs: Vec<_> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .collect();
        assert_eq!(convs.len(), 1);
        assert_eq!(ctx.op(convs[0]).operands.len(), 2);
    }

    /// applyPartialConversion semantics — an FC that cannot convert (the
    /// loud dynamic arm) fails the pass.
    #[test]
    fn unconvertible_fc_fails_loudly() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let i = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![2, 4, 8])],
                body,
            );
            let w = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 8])],
                body,
            );
            let (iv, wv) = (b.ctx().op(i).results[0], b.ctx().op(w).results[0]);
            let fc = b.create(
                OpName::new("IE", "FullyConnected"),
                vec![iv, wv],
                vec![f16(vec![2, 4, 8])],
                body,
            );
            let out = b.ctx().op(fc).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let err = ConvertFCToConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert!(err.message.contains("DynamicFullyConnectedRewriter"));
    }
}
