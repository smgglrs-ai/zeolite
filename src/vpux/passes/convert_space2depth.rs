//! `IE::createConvertSpace2DepthLayerPass` — dialect/IE/transforms/
//! passes/convert_space2depth.cpp (156 l), 1:1.
//!
//! THE DMA GATE (:49-53): VPUIP::isLegalAndBeneficialConvertToDMA —
//! isLegalConvertToDMA's IE::SpaceToDepthOp arm
//! (convert_to_dma_utils.cpp:752-767): the NPU37XX batched
//! DEPTH_FIRST decline is N/A at the NPU4000 pin, and the block_size
//! gate against the DMA engine's max num planes (NPU40XX dim-1 size
//! max 0x100000000, utils/dma_limits.cpp:38-60) admits every lit
//! block size (4, 260), so the conversion NEVER fires at the pin —
//! the whole ported lit coverage (@noConvertSpaceToDepth_*) is that
//! decline. The ReferenceSW compilation-mode arm (:694-696) never
//! runs — the substrate pins DefaultHW.
//!
//! THE CONVERSION (:55-121): the Reshape(shapeBegin) -> Transpose ->
//! Reshape(shapeEnd) decomposition. shapeBegin interleaves each
//! spatial dim's data dim with its block dim ([N, C, D/bs, bs, ..]);
//! BLOCKS_FIRST orders [N, block dims, C, data dims], DEPTH_FIRST
//! [N, C, block dims, data dims]. shapeEnd folds the block dims into
//! C: [N, C*bs^K, D/bs, ..].
//!
//! THE LIT-COVERAGE DECISION: the pass's lit coverage lives under two
//! platform variants — convert_space2depth_40XX+.mlir (REQUIRES:
//! NPU4000 || NPU5010 || NPU6010 — runs at the pin, ported VERBATIM)
//! and convert_space2depth_37XX.mlir (REQUIRES: NPU3720 — does NOT
//! run at the pin, not ported; its convert* cases exercise the
//! conversion arithmetic the 37XX DMA limits unlock, bs=260 exceeding
//! the NPU37XX engine's max num planes).
//!
//! The driver: mlir::walkAndApplyPatterns — the substrate's
//! drivers::walk_and_apply_patterns.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const SPACE_TO_DEPTH: fn() -> OpName = || OpName::new("IE", "SpaceToDepthOp");

/// The NPU40XX DMA engine's max num planes (utils/dma_limits.cpp:38-60
/// NPU40XX_ENGINE_LIMITS_DEFAULT dim-1 size max).
const NPU40XX_MAX_NUM_PLANES: i64 = 0x1_0000_0000;

/// VPUIP::isLegalAndBeneficialConvertToDMA at the IE::SpaceToDepthOp
/// call site — see the module doc.
fn is_legal_and_beneficial_convert_to_dma(block_size: i64) -> bool {
    block_size <= NPU40XX_MAX_NUM_PLANES
}

/// Space2DepthLayerConverter (:42-121).
struct Space2DepthLayerConverter;

impl RewritePattern for Space2DepthLayerConverter {
    fn name(&self) -> &'static str {
        "ConvertSpace2DepthLayerPass::Space2DepthLayerConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_space2depth.cpp:42-121"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SPACE_TO_DEPTH())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != SPACE_TO_DEPTH() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let operands = od.operands.clone();
        let input = operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let Some(block_size) = rw.ctx.get_attr(op, "block_size").and_then(|a| a.as_int()) else {
            return Ok(false);
        };
        // (:49-53) — the DMA-able decline
        if is_legal_and_beneficial_convert_to_dma(block_size) {
            return Ok(false);
        }
        // (:58-59) — the malformed block size declines
        if block_size <= 0 {
            return Ok(false);
        }
        let mode_blocks_first = matches!(
            rw.ctx.get_attr(op, "mode"),
            Some(Attribute::Opaque(t)) if t.contains("BLOCKS_FIRST")
        );
        // (:62-70) — shapeBegin: [N, C, D/bs, bs, ...]
        let spatial_dims = input_shape.len() - 2;
        let c = input_shape[1];
        let mut shape_begin = vec![input_shape[0], c];
        for i in 0..spatial_dims {
            shape_begin.push(input_shape[2 + i] / block_size);
            shape_begin.push(block_size);
        }
        // (:72-93) — the Transpose order
        let mut order = vec![0i64];
        // fillBlockOrder: the block dims (the odd successors of each
        // data dim in shapeBegin)
        let block_dims: Vec<i64> = (0..spatial_dims)
            .map(|i| (spatial_dim_index() + 2 * i + 1) as i64)
            .collect();
        // fillSpatialOrder: the data dims
        let data_dims: Vec<i64> = (0..spatial_dims)
            .map(|i| (spatial_dim_index() + 2 * i) as i64)
            .collect();
        match mode_blocks_first {
            // BLOCKS_FIRST: [N, block dims, C, data dims]
            true => {
                order.extend_from_slice(&block_dims);
                order.push(1);
                order.extend_from_slice(&data_dims);
            }
            // DEPTH_FIRST: [N, C, block dims, data dims]
            false => {
                order.push(1);
                order.extend_from_slice(&block_dims);
                order.extend_from_slice(&data_dims);
            }
        }
        // (:95-100) — shapeEnd: [N, C*bs^K, D/bs, ...]
        let mut shape_end = vec![input_shape[0]];
        shape_end.push(c * block_size.pow(spatial_dims as u32));
        for i in 0..spatial_dims {
            shape_end.push(input_shape[2 + i] / block_size);
        }
        // (:102-107) — the output shape check (VPUX_THROW on mismatch)
        let out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if out_shape != shape_end {
            return Err(format!(
                "Replacing failed due to output shape mismatch: original '{out_shape:?}', new '{shape_end:?}'"
            ));
        }
        // (:109-118) — the Reshape -> Transpose -> Reshape chain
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

/// spatialDimIndex (:42).
fn spatial_dim_index() -> usize {
    2
}

/// ConvertSpace2DepthLayerPass (:34-45, :124-134).
pub struct ConvertSpace2DepthLayerPass;

impl Pass for ConvertSpace2DepthLayerPass {
    fn name(&self) -> &'static str {
        "IE.convert-spaceToDepth"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_space2depth.cpp:34-134 + pipelines.cpp:404"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(Space2DepthLayerConverter));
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

    fn s2d(
        ctx: &mut IrContext,
        input: ValueId,
        out_t: NdType,
        block_size: i64,
        body: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(SPACE_TO_DEPTH(), vec![input], vec![out_t], body);
        ctx.set_attr(
            op,
            "block_size",
            Attribute::Int {
                value: block_size,
                width: 64,
            },
        );
        ctx.set_attr(
            op,
            "mode",
            Attribute::Opaque("#IE.space_to_depth_mode<BLOCKS_FIRST>".into()),
        );
        op
    }

    /// @noConvertSpaceToDepth_BLOCKS_FIRST — the DMA-able decline: the
    /// op stays for the SpaceToDepthDMA lowering at the NPU4000 pin.
    #[test]
    fn test_s2d_dma_decline() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("IE", "Negative"),
                vec![],
                vec![ty(vec![1, 3, 512, 512], ElemType::F16)],
                body,
            );
            ctx.op(op).results[0]
        };
        let op = s2d(
            &mut ctx,
            input,
            ty(vec![1, 48, 128, 128], ElemType::F16),
            4,
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSpace2DepthLayerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// @convertSpaceToDepth_BLOCKS_FIRST (the 37XX file's form — the
    /// conversion arithmetic pinned by the unit test since the 37XX
    /// file does not run at the pin): a block size beyond the NPU40XX
    /// engine's max num planes forces the conversion path; the
    /// rank-3 form keeps shapeEnd inside i64 (C*bs^K with K=1).
    #[test]
    fn test_s2d_conversion_arithmetic() {
        let bs = NPU40XX_MAX_NUM_PLANES + 1;
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("IE", "Negative"),
                vec![],
                vec![ty(vec![1, 3, bs], ElemType::F16)],
                body,
            );
            ctx.op(op).results[0]
        };
        let op = s2d(
            &mut ctx,
            input,
            ty(vec![1, 3 * bs, 1], ElemType::F16),
            bs,
            body,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertSpace2DepthLayerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == SPACE_TO_DEPTH()));
        // the R -> T -> R chain
        let reshapes: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Reshape"))
            .collect();
        assert_eq!(reshapes.len(), 2);
        assert_eq!(
            ctx.value(ctx.op(reshapes[0]).results[0]).ty.shape.raw(),
            &[1, 3, 1, bs]
        );
        assert_eq!(
            ctx.value(ctx.op(reshapes[1]).results[0]).ty.shape.raw(),
            &[1, 3 * bs, 1]
        );
        let transposes: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Transpose"))
            .collect();
        assert_eq!(transposes.len(), 1);
        // BLOCKS_FIRST order: [N, block dim, C, data dim]
        assert_eq!(
            ctx.get_attr(transposes[0], "order")
                .and_then(|a| a.as_int_array().map(|v| v.to_vec())),
            Some(vec![0, 3, 1, 2])
        );
    }
}
