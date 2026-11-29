//! ConvertTransferOpsToDMAs — translated 1:1
//! (dialect/VPUIP/transforms/passes/convert_copy_to_DMA.cpp).
//!
//! The abstract-runtime transfer ops become the DMA form the blob's
//! task.dma sections encode: `CopyOpRewrite` (:77-95) replaces every
//! VPUIP.Copy with VPUIP.NNDMA (same input/output operands, same
//! result types). `TimestampRewrite` (:28-71) is NPU37XX-only — on
//! NPU40XX the reference itself VPUX_THROWs ("Unsuported architecture
//! for TimestampRewrite", :59-61); a TimestampOp on this arch is a
//! loud error here too.
//!
//! This is the pass that turns the wave-8 net-result Copy AND the
//! AddCopyBetweenSWKernelsAndNetworkIO io-copies into the NNDMA tasks
//! the golden blob carries as task.dma.0.x.

use crate::vpux::ir::{IrContext, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.ConvertTransferOpsToDMAs";

pub struct ConvertTransferOpsToDMAsPass;

impl Pass for ConvertTransferOpsToDMAsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/convert_copy_to_DMA.cpp:101-142"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // safeRunOnFunc over every network func (the @VPU.SW builtin
        // funcs hold no transfer ops — the walk below naturally skips
        // them; a Copy inside a task body is impossible at this
        // position: the pass runs BEFORE the async wrap,
        // NPU40XX/dialect/VPUIP/transforms/pipelines.cpp:130 vs :134)
        let copies: Vec<_> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| {
                let n = &ctx.op(o).name;
                n.dialect == "VPUIP" && (n.op == "Copy" || n.op == "Timestamp")
            })
            .collect();
        for op in copies {
            if ctx.op(op).name.op == "Timestamp" {
                // TimestampRewrite :53-61 — only NPU37XX has a timer
                // address; the 40XX reference throws on it
                return Err(PassError {
                    pass: PASS,
                    message: "VPUIP.Timestamp at this position: Unsuported architecture \
                              for TimestampRewrite (convert_copy_to_DMA.cpp:59-61)"
                        .into(),
                });
            }
            // CopyOpRewrite :89-95 — replaceOpWithNewOp<NNDMAOp>(input,
            // outputBuff): identical operands, the results mirror the
            // output buffs (the Copy's own result types). create BEFORE
            // + RAUW + erase = the substrate's replaceOpWithNewOp.
            let operands = ctx.op(op).operands.clone();
            let results = ctx.op(op).results.clone();
            let loc = ctx.op(op).loc.clone();
            let dma = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "NNDMA"),
                operands,
                results.iter().map(|&r| ctx.value(r).ty.clone()).collect(),
                loc,
                crate::vpux::ir::InsertPos::Before(op),
            );
            for (i, &old) in results.iter().enumerate() {
                let new = ctx.op(dma).results[i];
                ctx.replace_all_uses_with(old, new);
            }
            ctx.erase_op(op);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    #[test]
    fn copy_becomes_nndma_with_the_same_operands_and_results() {
        // convert_copy_to_DMA.cpp:92 — replaceOpWithNewOp<NNDMAOp>(origOp,
        // input, outputBuff)
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (src, dst) = {
            let mut b = OpBuilder::new(&mut ctx);
            let alloc1 = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(4)], body);
            let alloc2 = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(4)], body);
            let v1 = b.ctx().op(alloc1).results[0];
            let v2 = b.ctx().op(alloc2).results[0];
            b.create(
                OpName::new("VPUIP", "Copy"),
                vec![v1, v2],
                vec![buf(4)],
                body,
            );
            (v1, v2)
        };
        ConvertTransferOpsToDMAsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(names, vec!["memref.alloc", "memref.alloc", "VPUIP.NNDMA"]);
        let dma = ctx.block(body).ops[2];
        assert_eq!(ctx.op(dma).operands, vec![src, dst]);
    }

    #[test]
    fn timestamp_is_a_loud_error_on_40xx() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let alloc = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(1)], body);
            let v = b.ctx().op(alloc).results[0];
            b.create(
                OpName::new("VPUIP", "Timestamp"),
                vec![v],
                vec![buf(1)],
                body,
            );
        }
        let err = ConvertTransferOpsToDMAsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert!(err.message.contains("TimestampRewrite"));
    }
}
