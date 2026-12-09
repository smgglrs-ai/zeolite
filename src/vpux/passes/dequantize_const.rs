//! DequantizeConst — 1:1 from
//! `dialect/IE/transforms/passes/dequantize_const.cpp` (IE pipeline
//! member 173, buildLowPrecisionPipeline
//! NPU40XX/dialect/IE/transforms/pipelines.cpp:99 — after the
//! canonicalizer, before optimize-precision-across-function-calls).
//!
//! `IE.Dequantize(const.Declare)` folds into the const: the Dequantize
//! disappears, replaced by a new `const.Declare` at the Dequantize's
//! OUTPUT type with the quant type's EXPRESSED element — the content
//! carrying the reference's `#const.Dequantize` transform. On this
//! substrate (realized values) the transform is PRE-APPLIED to the
//! bytes: the storage values dequantize elementwise
//! (`dequantize_values` — the same Content::dequantize realization
//! split_fake_quant carries) at the expressed element.
//!
//! The runtime-dequantization keep-arm (:86-98 — asymmetric u8 weights
//! whose every user is mixed-precision, over 512 KB) is option-gated on
//! `enableRuntimeDequantization`, default FALSE — not reachable, loud
//! on any future non-default config.
//!
//! THE QWEN FIRE (the campaign's first): the TIED lm_head/embedding
//! weight (`self.model.embed_tokens.weight`, [151936,1536] per-axis
//! u8) is 2-user — the propagate-and-fuse multi-user arm rewires the
//! AffineReshape (lm_head) side, leaving the Gather consuming the
//! residual Dequantize; THIS pass folds it away (the reference's exit
//! const `…fq_weights_0` is exactly this fold's product).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::QuantizedType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::split_fake_quant::{dequantize_values, unpack_storage_values};
use crate::vpux::passes::{Pass, PassContext, PassError};

const DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "Dequantize");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// The pattern (:74-124 `DequantizeConst`).
struct DequantizeConst;

impl RewritePattern for DequantizeConst {
    fn name(&self) -> &'static str {
        "dequantize-const"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/dequantize_const.cpp:74-124"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DEQUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DEQUANTIZE() {
            return Ok(false);
        }
        // :76-79 — the input must be a const.Declare
        let input_val = rw.ctx.op(op).operands[0];
        let Some(in_const) = rw.ctx.defining_op(input_val) else {
            return Ok(false);
        };
        if rw.ctx.op(in_const).name != DECLARE() {
            return Ok(false);
        }
        // :85-86 — qElemType (the substrate's quant decorator on the
        // const's NdType); a non-quantized input declines
        let in_ty = rw.ctx.value(input_val).ty.clone();
        let Some(quant) = in_ty.quant.clone() else {
            return Ok(false);
        };
        // :99-106 — the runtime-dequantization keep-arm is gated on
        // enableRuntimeDequantization (default FALSE) — option-off
        // (:100-105 would keep an asymmetric-u8 all-mixed-precision
        // >512KB weight dequantized at runtime; unreachable here)
        // :108-110 — the new const: the Dequantize's OUTPUT type at the
        // quant type's expressed element
        let deq_out = rw.ctx.op(op).results[0];
        let mut new_ty = rw.ctx.value(deq_out).ty.clone();
        let (expressed, storage_elem) = match quant.as_ref() {
            QuantizedType::Uniform { expressed, .. } => (*expressed, in_ty.elem_type),
            QuantizedType::UniformPerAxis { expressed, .. } => (*expressed, in_ty.elem_type),
            _ => {
                // the quantile standalone spelling — no corpus fire
                return Ok(false);
            }
        };
        new_ty.elem_type = expressed;
        new_ty.quant = None;
        // the realized #const.Dequantize: storage bytes -> values ->
        // (storage - zp) * scale at the expressed element
        let Some(bytes) = rw
            .ctx
            .get_attr(in_const, "content_bytes")
            .and_then(|a| a.as_byte_arc())
        else {
            return Ok(false);
        };
        let Some(storage) = unpack_storage_values(&bytes, storage_elem) else {
            return Ok(false);
        };
        let (scales, zps, qdim) = match quant.as_ref() {
            QuantizedType::Uniform {
                scale, zero_point, ..
            } => (vec![*scale], vec![*zero_point], 0usize),
            QuantizedType::UniformPerAxis {
                scales,
                zero_points,
                quantized_dim,
                ..
            } => (scales.clone(), zero_points.clone(), *quantized_dim as usize),
            _ => unreachable!(),
        };
        let shape: Vec<i64> = new_ty.shape.raw().to_vec();
        let realized = dequantize_values(&storage, &shape, &scales, &zps, qdim, expressed);
        let new_const = rw.create_before(op, DECLARE(), vec![], vec![new_ty]);
        rw.ctx.set_attr(
            new_const,
            "content_bytes",
            Attribute::Bytes(realized.into()),
        );
        // replaceOpWithNewOp ... ->setLoc(inputConst->getLoc())
        rw.ctx.op_mut(new_const).loc = rw.ctx.op(in_const).loc.clone();
        let new_out = rw.ctx.op(new_const).results[0];
        rw.replace_op(op, &[new_out]);
        Ok(true)
    }
}

pub struct DequantizeConstPass;

impl Pass for DequantizeConstPass {
    fn name(&self) -> &'static str {
        "IE.dequantize-const"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/dequantize_const.cpp:126-152 + NPU40XX/dialect/IE/transforms/pipelines.cpp:99"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(DequantizeConst));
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
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, QuantStorage, Shape};

    fn build(ctx: &mut IrContext) -> OpId {
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let mut ty = NdType::new(
            Shape(vec![4, 2]),
            DimsOrder::NC,
            ElemType::U8,
            MemoryKind::DDR,
        );
        ty.quant = Some(std::rc::Rc::new(QuantizedType::Uniform {
            flags: 0,
            storage: QuantStorage::Elem(ElemType::U8),
            expressed: ElemType::F16,
            scale: 0.5,
            zero_point: 1,
            storage_min: 0,
            storage_max: 255,
        }));
        let c = crate::vpux::ir::create_op_at(
            ctx,
            DECLARE(),
            vec![],
            vec![ty],
            None,
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        // storage values [0,1,2,3,4,5,6,7] -> real = (v - 1) * 0.5
        ctx.set_attr(
            c,
            "content_bytes",
            Attribute::Bytes(vec![0, 1, 2, 3, 4, 5, 6, 7].into()),
        );
        let out_ty = NdType::new(
            Shape(vec![4, 2]),
            DimsOrder::NC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let cv = ctx.op(c).results[0];
        let deq = crate::vpux::ir::create_op_at(
            ctx,
            DEQUANTIZE(),
            vec![cv],
            vec![out_ty],
            None,
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(deq, "dst_elem_type", Attribute::Str("f16".into()));
        deq
    }

    #[test]
    fn folds_dequantize_over_const() {
        let mut ctx = IrContext::default();
        let deq = build(&mut ctx);
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(DequantizeConst.match_and_rewrite(deq, &mut rw).unwrap());
        // the Dequantize is gone; the new const carries f16 realized bytes
        let consts: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name == DECLARE())
            .collect();
        assert_eq!(consts.len(), 2); // the storage const + the folded product
        let folded = consts[1];
        assert_eq!(
            ctx.value(ctx.op(folded).results[0]).ty.elem_type,
            ElemType::F16
        );
        assert!(ctx.value(ctx.op(folded).results[0]).ty.quant.is_none());
        let bytes = ctx
            .get_attr(folded, "content_bytes")
            .and_then(|a| a.as_byte_arc())
            .expect("realized bytes");
        assert_eq!(bytes.len(), 8 * 2); // 8 elems at f16
                                        // real[0] = (0-1)*0.5 = -0.5 = 0xB800
        assert_eq!(&bytes[..2], &0xB800u16.to_le_bytes());
        // real[1] = (1-1)*0.5 = 0.0
        assert_eq!(&bytes[2..4], &0x0000u16.to_le_bytes());
        // real[3] = (3-1)*0.5 = 1.0 = 0x3C00
        assert_eq!(&bytes[6..8], &0x3C00u16.to_le_bytes());
    }
}
