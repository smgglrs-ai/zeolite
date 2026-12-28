//! `IE::createConvertDepth2SpaceLayerPass` — dialect/IE/transforms/
//! passes/convert_depth2space.cpp (170 l), 1:1.
//!
//! THE DMA GATE (:53-57): VPUIP::isLegalAndBeneficialConvertToDMA —
//! isLegalConvertToDMA's TypeSwitch marks IE.DepthToSpaceOp
//! unconditionally DMA-able (convert_to_dma_utils.cpp:746-751) and the
//! non-SwKernel arm of the beneficial wrapper (:917) returns that
//! verbatim, so the conversion NEVER fires at the NPU4000 pin (the
//! ReferenceSW compilation-mode decline at :694-696 never runs — the
//! substrate pins DefaultHW, the lit RUN line's own
//! compilation-mode=DefaultHW). The whole ported lit coverage is that
//! decline (@Depth2SpaceConvertToNNDMAs — the op stays for the
//! DepthToSpaceDMA lowering).
//!
//! THE CONVERSION (:79-131): the Reshape(shapeBegin) -> Transpose ->
//! Reshape(shapeEnd) decomposition. BLOCKS_FIRST composes shapeBegin
//! [N, bs, .., bs, C/bs^K, D..] with the order interleaving each
//! block dim ahead of its spatial dim; DEPTH_FIRST puts C first
//! ([N, C/bs^K, bs, .., bs, D..]) and the block dims one further
//! right. The output shape is checked against the op's declared
//! result (VPUX_THROW on mismatch).
//!
//! The driver: mlir::walkAndApplyPatterns — the substrate's
//! drivers::walk_and_apply_patterns.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DEPTH_TO_SPACE: fn() -> OpName = || OpName::new("IE", "DepthToSpace");

/// VPUIP::isLegalAndBeneficialConvertToDMA at the IE::DepthToSpaceOp
/// call site — see the module doc.
fn is_legal_and_beneficial_convert_to_dma() -> bool {
    true
}

/// Depth2SpaceLayerConverter (:47-131).
struct Depth2SpaceLayerConverter;

impl RewritePattern for Depth2SpaceLayerConverter {
    fn name(&self) -> &'static str {
        "ConvertDepth2SpaceLayerPass::Depth2SpaceLayerConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_depth2space.cpp:47-131"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DEPTH_TO_SPACE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DEPTH_TO_SPACE() {
            return Ok(false);
        }
        // (:53-57) — the DMA-able decline
        if is_legal_and_beneficial_convert_to_dma() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        let input = operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        // (:67-70) — VPUX_THROW_UNLESS(inputShape.size() == 4)
        if input_shape.len() != 4 {
            return Err("Input shape must be 4d".to_string());
        }
        let Some(block_size) = rw.ctx.get_attr(op, "block_size").and_then(|a| a.as_int()) else {
            return Ok(false);
        };
        let mode_blocks_first = matches!(
            rw.ctx.get_attr(op, "mode"),
            Some(Attribute::Opaque(t)) if t.contains("BLOCKS_FIRST")
        );
        // (:72-95) — shapeBegin
        let spatial_dims = input_shape.len() - 2;
        let mut c = input_shape[1];
        let mut shape_begin = vec![input_shape[0]];
        for _ in 0..spatial_dims {
            shape_begin.push(block_size);
            c /= block_size;
        }
        match mode_blocks_first {
            // BLOCKS_FIRST: [N, bs, .., bs, C', D..]
            true => shape_begin.push(c),
            // DEPTH_FIRST: [N, C', bs, .., bs, D..]
            false => shape_begin.insert(1, c),
        }
        for i in 0..spatial_dims {
            shape_begin.push(input_shape[2 + i]);
        }
        // (:97-114) — the Transpose order
        let mut order = vec![0i64];
        match mode_blocks_first {
            true => {
                order.push((spatial_dims + 1) as i64);
                for i in 1..=spatial_dims {
                    order.push((spatial_dims + 1 + i) as i64);
                    order.push(i as i64);
                }
            }
            false => {
                order.push(1);
                for i in 1..=spatial_dims {
                    order.push((spatial_dims + 1 + i) as i64);
                    order.push(i as i64 + 1);
                }
            }
        }
        // (:116-121) — shapeEnd
        let mut shape_end = vec![input_shape[0], c];
        for i in 0..spatial_dims {
            shape_end.push(block_size * input_shape[2 + i]);
        }
        // (:122-126) — the output shape check (VPUX_THROW on mismatch)
        let out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if out_shape != shape_end {
            return Err("Replacing failed: output shape mismatched".to_string());
        }
        // (:128-134) — the Reshape -> Transpose -> Reshape chain
        // (takeOpLoc origOp "reshape_in"/"transpose_in"/"reshape_out")
        let reshape_begin = crate::vpux::dialect::ie::create_reshape(rw, op, input, shape_begin);
        let rb_def = rw.ctx.defining_op(reshape_begin).unwrap();
        rw.ctx.op_mut(rb_def).loc = Some(crate::vpux::dialect::ie::take_op_loc(
            rw.ctx,
            op,
            "reshape_in",
        ));
        let transpose = crate::vpux::dialect::ie::create_transpose(rw, op, reshape_begin, order);
        let t_def = rw.ctx.defining_op(transpose).unwrap();
        rw.ctx.op_mut(t_def).loc = Some(crate::vpux::dialect::ie::take_op_loc(
            rw.ctx,
            op,
            "transpose_in",
        ));
        let reshape_end = crate::vpux::dialect::ie::create_reshape(rw, op, transpose, shape_end);
        let re_def = rw.ctx.defining_op(reshape_end).unwrap();
        rw.ctx.op_mut(re_def).loc = Some(crate::vpux::dialect::ie::take_op_loc(
            rw.ctx,
            op,
            "reshape_out",
        ));
        rw.replace_op(op, &[reshape_end]);
        Ok(true)
    }
}

/// ConvertDepth2SpaceLayerPass (:34-45, :137-147).
pub struct ConvertDepth2SpaceLayerPass;

impl Pass for ConvertDepth2SpaceLayerPass {
    fn name(&self) -> &'static str {
        "IE.convert-depthToSpace"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_depth2space.cpp:34-147 + pipelines.cpp:403"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(Depth2SpaceLayerConverter));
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
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            crate::vpux::ir::types::MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// @Depth2SpaceConvertToNNDMAs — the DMA-able decline: the op
    /// stays for the DepthToSpaceDMA lowering at the NPU4000 pin.
    #[test]
    fn test_d2s_dma_decline() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("IE", "Negative"),
                vec![],
                vec![ty(vec![1, 4, 512, 8], ElemType::F16)],
                body,
            );
            ctx.op(op).results[0]
        };
        let op = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                DEPTH_TO_SPACE(),
                vec![input],
                vec![ty(vec![1, 1, 1024, 16], ElemType::F16)],
                body,
            )
        };
        ctx.set_attr(
            op,
            "block_size",
            Attribute::Int {
                value: 2,
                width: 64,
            },
        );
        ctx.set_attr(
            op,
            "mode",
            Attribute::Opaque("#IE.depth_to_space_mode<BLOCKS_FIRST>".into()),
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDepth2SpaceLayerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }
}
