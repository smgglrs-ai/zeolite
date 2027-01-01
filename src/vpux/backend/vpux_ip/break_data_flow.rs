//! VPUIP.BreakDataFlow — dialect/VPUIP/transforms/passes/
//! break_data_flow.cpp (90 l), 1:1.
//!
//! THE PASS (`BreakDataFlowPass::safeRunOnFunc` :40-88) — the first
//! hardware-adaptation member (pipelines.cpp:34): the layer-op results
//! are replaced by their OUTPUT BUFFERS, breaking the value dataflow
//! so the task-conversion world (ConvertAsyncOpsToTasks) and the
//! view→declaration world (ConvertViewOpsToDeclarations, BT54) see
//! consumers referencing BUFFERS, not task results — the precondition
//! BatchMatMulToMatMul's `deadTasks->erase()` and the reference's own
//! post-BT54 "zero view ops" census stand on (j.47: the reference's
//! graph carries 5675 NCE tasks pre-NNDMATiling because the unrolled
//! tasks' originals die HERE first).
//!
//! Two walks (:40-56, :58-88):
//! 1. every `VPUIP::LayerOpInterface` op: `res.replaceAllUsesWith(
//!    op.getOutputs()[ind])` per result — the task family's results
//!    become unused, the output_buff operands carry the dataflow.
//! 2. every `VPUIP::ConcatViewOp`: single-use `async.await` inputs are
//!    dropped+erased, the result is replaced by the output_buff (the
//!    LAST operand — inputs ++ output_buff, ops.td:1656), the op is
//!    erased. The pass's own comment (:62-86): the ConcatView logic
//!    lives HERE, not in ConvertViewOpsToDeclarations (which leaves
//!    ConcatView illegal as a sanity check).
//!
//! MILE-43: this member was a loud-skipped gap (BT48) — the (j.47)
//! root-cause: without it our graph keeps ConcatViews and task-result
//! consumers past BT51, which is exactly what arms the
//! BatchMatMulToMatMul decline and the view-world divergence.

use crate::vpux::backend::vpux_ip::ops::ASYNC_LAYER_OPS;
use crate::vpux::ir::{IrContext, OpId, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.BreakDataFlow";

/// `VPUIP::LayerOpInterface::getOutputs()` — the output-buffer operand
/// per result, by op class (the ODS `outs` frame each task op
/// declares; the same mapping the blob emitter's address resolver and
/// `AliasesInfo`'s DMA/MultiView arms carry):
/// - the (input, output_buff) single-output family — Copy (the
///   ops.cpp:749 redirect), NNDMA/ConvertDMA/SyncDMA/ReadOnlyDMA/
///   DecompressDMA/CompressDMA (ops.td:68/329/553/602/392/480) and
///   the tiled DMA kinds (SpaceToDepth/DepthToSpace/PerAxisTile/
///   Upsampling, ops.td:1319/1445/1382/2380): operands[1];
/// - PermuteDMA (ops.td:167): (input, output_buff) → operands[1];
/// - GatherDMA (ops.td:232): (input, indices, output_buff) →
///   operands[2] (bufferize_vpu_ops_interface.cpp:646);
/// - SW.Kernel (ops.td:1135) and NCEClusterTask (ops.td:758): the
///   LAST n_results operands (output_buffs, AttrSizedOperandSegments).
///
/// Returns None for non-layer ops; errors loudly when a layer op's
/// frame does not cover its results (the reference's getOutputs()[ind]
/// would be an OOB/THROW there — never a silent skip).
fn layer_outputs(ctx: &IrContext, op: OpId) -> Result<Option<Vec<ValueId>>, PassError> {
    let n = &ctx.op(op).name;
    if n.dialect != "VPUIP" || !ASYNC_LAYER_OPS.contains(&n.op.as_str()) {
        return Ok(None);
    }
    let operands = ctx.op(op).operands.clone();
    let results = ctx.op(op).results.clone();
    if results.is_empty() {
        return Ok(None);
    }
    let outputs: Vec<ValueId> = match n.op.as_str() {
        "GatherDMA" => vec![operands[2]],
        "SW.Kernel" | "NCEClusterTask" => operands[operands.len() - results.len()..].to_vec(),
        // Timestamp carries no buffer result on this substrate's frame
        // (a marker op) — nothing to break
        "Timestamp" => return Ok(None),
        _ => vec![operands[1]],
    };
    if outputs.len() != results.len() {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "layer op '{}' carries {} results but a {}-entry output frame",
                n,
                results.len(),
                outputs.len()
            ),
        });
    }
    Ok(Some(outputs))
}

pub struct BreakDataFlowPass;

impl Pass for BreakDataFlowPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/break_data_flow.cpp:40-88"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let region = module.op(func).regions[0];
            let func_block = module.region(region).blocks[0];
            break_data_flow(module, func_block)?;
        }
        Ok(())
    }
}

/// safeRunOnFunc :40-88.
pub fn break_data_flow(
    ctx: &mut IrContext,
    func_block: crate::vpux::ir::BlockId,
) -> Result<(), PassError> {
    // :40-56 — funcOp.walk(LayerOpInterface): every result is replaced
    // by the matching output buffer. Pre-order walk over the whole
    // function (regions included); the RAUW never creates or erases
    // ops, so the snapshot stays valid.
    for op in ctx.walk_block(func_block) {
        if let Some(outputs) = layer_outputs(ctx, op)? {
            let results = ctx.op(op).results.clone();
            for (ind, &res) in results.iter().enumerate() {
                let res_buf = outputs[ind];
                ctx.replace_all_uses_with(res, res_buf);
            }
        }
    }

    // :58-88 — the ConcatView walk: (inputs..., output_buff)
    let concat_views: Vec<OpId> = ctx
        .walk_block(func_block)
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "ConcatView")
        .collect();
    for op in concat_views {
        // :69-75 — drop single-use async.await inputs (none survive
        // MoveWaitResultToAsyncBlockArgs on this walk — the arm is
        // translated anyway, guarded by the use count)
        let operands = ctx.op(op).operands.clone();
        let mut dead_waits: Vec<OpId> = Vec::new();
        for &input in &operands[..operands.len() - 1] {
            if let Some(wait) = ctx.defining_op(input) {
                if ctx.op(wait).name.dialect == "async" && ctx.op(wait).name.op == "await" {
                    let result = ctx.op(wait).results[0];
                    if ctx.users(result).len() == 1 {
                        dead_waits.push(wait);
                    }
                }
            }
        }
        // :77-78 — res.replaceAllUsesWith(op.getOutputBuff())
        let output_buff = *operands.last().expect("ConcatView with no output_buff");
        let res = ctx.op(op).results[0];
        ctx.replace_all_uses_with(res, output_buff);
        // :79 — op->erase() (drops the operand uses)
        ctx.erase_op(op);
        for wait in dead_waits {
            ctx.erase_op(wait);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, InsertPos, OpName};

    fn buf(n: i64, mem: MemoryKind) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, mem)
    }

    fn module_with_func() -> (IrContext, crate::vpux::ir::BlockId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        (ctx, body)
    }

    /// A layer op's result uses are replaced by its output buffer; a
    /// ConcatView is erased with its result replaced by the output_buff.
    #[test]
    fn layer_results_and_concat_views_break() {
        let (mut ctx, body) = module_with_func();
        let inb = create_op_at(
            &mut ctx,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![buf(16, MemoryKind::DDR)],
            Some("in".into()),
            InsertPos::BlockEnd(body),
        );
        let outb = create_op_at(
            &mut ctx,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![buf(16, MemoryKind::DDR)],
            Some("out".into()),
            InsertPos::BlockEnd(body),
        );
        let inval = ctx.op(inb).results[0];
        let outval = ctx.op(outb).results[0];
        // NNDMA (input, output_buff) — the result feeds a view
        let dma = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "NNDMA"),
            vec![inval, outval],
            vec![buf(16, MemoryKind::DDR)],
            Some("dma".into()),
            InsertPos::BlockEnd(body),
        );
        let dma_res = ctx.op(dma).results[0];
        let view = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ViewOp"),
            vec![dma_res],
            vec![buf(16, MemoryKind::DDR)],
            Some("v".into()),
            InsertPos::BlockEnd(body),
        );
        // ConcatView (input, output_buff)
        let view_res = ctx.op(view).results[0];
        let cat = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ConcatView"),
            vec![view_res, outval],
            vec![buf(32, MemoryKind::DDR)],
            Some("cat".into()),
            InsertPos::BlockEnd(body),
        );
        let cat_res = ctx.op(cat).results[0];
        let ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![cat_res],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );

        break_data_flow(&mut ctx, body).unwrap();

        // the NNDMA result is unused; the view now reads the output
        // buffer; the ConcatView is GONE and the return reads the
        // output buffer
        assert!(ctx.value(dma_res).uses.is_empty());
        assert_eq!(ctx.op(view).operands[0], outval);
        assert_eq!(ctx.op(ret).operands[0], outval);
        assert!(ctx.walk_block(body).into_iter().all(|o| o != cat));
    }

    /// GatherDMA's output frame is operands[2]; SW.Kernel's is the
    /// last n_results operands.
    #[test]
    fn multi_output_frames_map() {
        let (mut ctx, body) = module_with_func();
        let inb = create_op_at(
            &mut ctx,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![buf(8, MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(body),
        );
        let inval = ctx.op(inb).results[0];
        let g = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "GatherDMA"),
            vec![inval, inval, inval],
            vec![buf(8, MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(body),
        );
        let sw_out = create_op_at(
            &mut ctx,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![buf(8, MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(body),
        );
        let sw_outval = ctx.op(sw_out).results[0];
        let sw = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "SW.Kernel"),
            vec![inval, inval, sw_outval],
            vec![buf(8, MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(body),
        );
        let g_res = ctx.op(g).results[0];
        let sw_res = ctx.op(sw).results[0];
        let ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![g_res, sw_res],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );

        break_data_flow(&mut ctx, body).unwrap();

        // GatherDMA output_buff = operands[2] = inval; SW.Kernel's
        // single output = the last operand
        assert_eq!(ctx.op(ret).operands[0], inval);
        assert_eq!(ctx.op(ret).operands[1], sw_outval);
    }
}
