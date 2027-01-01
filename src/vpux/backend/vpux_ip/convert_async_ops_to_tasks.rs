//! ConvertAsyncOpsToTasks — translated 1:1
//! (dialect/VPUIP/transforms/passes/convert_async_ops_to_tasks.cpp:19-231).
//!
//! THE BRIDGE from the async form (built by the translated async
//! scheduling family) to the blob-facing VPURT form:
//! - InlineAsyncRegion (:31-118): each async.execute becomes a
//!   VPURT.DeclareVirtualBarrier + one VPURT.Task per non-view body op
//!   (wait = the exec's dependency tokens, update = the new barrier if
//!   the exec's token has users); pure view ops and VPURT.DeclareBuffer
//!   ops hoist OUT of the region before the exec; the exec's results are
//!   replaced by [barrier, ...yielded values].
//! - RemoveWait (:168-204): each async.await is erased (result unused)
//!   or replaced by its operand — allowed because the operand is the
//!   task-region-defined yielded value and the leaf consumer must be a
//!   func.return (the traversePureViewOps single-user chain, :139-160).
//!
//! Substrate modeling notes:
//! - mlir::async::ExecuteOp operand SEGMENTS (dependencies vs body
//!   operands) are the "async-deps-count" prefix convention (see
//!   AsyncDepsInfo::update_token_dependencies).
//! - VPURT.Task's AttrSizedOperandSegments (wait/update/enqueue) is the
//!   flat operand list + the "operandSegmentSizes" IntArray attr.
//! - The VPURT.Barrier value type has no arena NdType form yet — the
//!   barrier results carry a placeholder i32 type (the byte gate owns
//!   the real form; recorded).

use crate::vpux::backend::vpux_ip::ops::is_pure_view_op;
use crate::vpux::ir::types::{DimsOrder, ElemType};
use crate::vpux::ir::{
    Attribute, BlockId, InsertPos, IrContext, MemoryKind, NdType, OpId, OpName, Shape, ValueId,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// convert_async_ops_to_tasks.cpp:33-40 + 206-224: the pass.
pub struct ConvertAsyncOpsToTasksPass;

impl Pass for ConvertAsyncOpsToTasksPass {
    fn name(&self) -> &'static str {
        "VPUIP.ConvertAsyncOpsToTasks"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/convert_async_ops_to_tasks.cpp:19-231"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let region = module.op(func).regions[0];
            let func_block = module.region(region).blocks[0];
            convert_async_ops_to_tasks(module, func_block)?;
        }
        Ok(())
    }
}

pub fn placeholder_barrier_type() -> NdType {
    // modeling note: VPURT.Barrier — placeholder until the byte gate
    NdType::new(Shape(vec![]), DimsOrder::C, ElemType::I32, MemoryKind::DDR)
}

/// The exec op's dependency segment (ExecuteOp::getDependencies).
fn exec_dependencies(ctx: &IrContext, exec: OpId) -> Vec<ValueId> {
    let n = match ctx.get_attr(exec, "async-deps-count") {
        Some(Attribute::Int { value, .. }) => *value as usize,
        _ => 0,
    };
    ctx.op(exec).operands[..n].to_vec()
}

/// The exec op's body-operand segment (ExecuteOp::getBodyOperands).
fn exec_body_operands(ctx: &IrContext, exec: OpId) -> Vec<ValueId> {
    let n = match ctx.get_attr(exec, "async-deps-count") {
        Some(Attribute::Int { value, .. }) => *value as usize,
        _ => 0,
    };
    ctx.op(exec).operands[n..].to_vec()
}

/// InlineAsyncRegion (:44-118) + RemoveWait (:120-204) — the pass body.
pub fn convert_async_ops_to_tasks(
    ctx: &mut IrContext,
    func_block: BlockId,
) -> Result<(), PassError> {
    let pass = "VPUIP.ConvertAsyncOpsToTasks";

    // execs in program order (applyFullConversion reaches a fixpoint; a
    // single program-order sweep converts each exec exactly once because
    // the rewrite never creates new async ops)
    let exec_ops: Vec<OpId> = ctx
        .block(func_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "execute")
        .collect();
    for exec in exec_ops {
        inline_async_region(ctx, exec, pass)?;
    }

    // awaits in program order (early-inc: erased/moved inside)
    let wait_ops: Vec<OpId> = ctx
        .block(func_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "await")
        .collect();
    for wait in wait_ops {
        remove_wait(ctx, wait, pass)?;
    }
    Ok(())
}

/// :44-118.
fn inline_async_region(
    ctx: &mut IrContext,
    exec: OpId,
    pass: &'static str,
) -> Result<(), PassError> {
    let body = ctx.exec_body_block(exec);
    // the body terminator (async.yield)
    let yield_op = *ctx.block(body).ops.last().ok_or_else(|| PassError {
        pass,
        message: "'async.execute' body doesn't have corresponding terminator".into(),
    })?;
    if ctx.op(yield_op).name.op != "yield" {
        return Err(PassError {
            pass,
            message: "'async.execute' body doesn't have corresponding terminator".into(),
        });
    }

    // VPURT::DeclareVirtualBarrierOp::create before the exec
    let barrier_op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPURT", "DeclareVirtualBarrier"),
        vec![],
        vec![placeholder_barrier_type()],
        ctx.op(exec).loc.clone(),
        InsertPos::Before(exec),
    );
    let barrier = ctx.op(barrier_op).results[0];

    let block_args = ctx.block(body).args.clone();
    let body_operands = exec_body_operands(ctx, exec);
    let deps = exec_dependencies(ctx, exec);
    // execOp.getToken().use_empty() — result 0 is the token
    let token_used = !ctx.value(ctx.op(exec).results[0]).uses.is_empty();

    // llvm::make_early_inc_range(body.without_terminator()) — snapshot
    // (ops are MOVED out of the body inside the loop)
    let body_ops: Vec<OpId> = ctx.block(body).ops[..ctx.block(body).ops.len() - 1].to_vec();
    for op in body_ops {
        if is_pure_view_op(ctx, op) {
            reassign_block_args(ctx, op, &block_args, &body_operands);
            ctx.move_before(op, exec);
            continue;
        }
        if ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "DeclareBuffer" {
            ctx.move_before(op, exec);
            continue;
        }

        // wait = the exec's dependency tokens; update = the barrier (only
        // when the token has users)
        let wait_barriers = deps.clone();
        let update_barriers: Vec<ValueId> = if token_used { vec![barrier] } else { vec![] };

        // VPURT::TaskOp::create(rewriter, loc, waitBarriers, updateBarriers)
        let task = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPURT", "Task"),
            [wait_barriers.clone(), update_barriers.clone()].concat(),
            vec![],
            ctx.op(exec).loc.clone(),
            InsertPos::Before(exec),
        );
        ctx.set_attr(
            task,
            "operandSegmentSizes",
            Attribute::IntArray(vec![
                wait_barriers.len() as i64,
                update_barriers.len() as i64,
                0,
            ]),
        );
        // taskOp.getBody().emplaceBlock()
        let region = ctx.create_region(Some(task));
        ctx.op_mut(task).regions.push(region);
        let task_block = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(task_block);

        reassign_block_args(ctx, op, &block_args, &body_operands);
        // op.moveBefore(&block, block.end())
        if let Some(b) = ctx.op(op).block {
            ctx.blocks[b.0 as usize].ops.retain(|&x| x != op);
        }
        ctx.ops[op.0 as usize].block = Some(task_block);
        ctx.blocks[task_block.0 as usize].ops.push(op);
    }

    // yield operand reassignment
    reassign_block_args(ctx, yield_op, &block_args, &body_operands);

    // rewriter.replaceOp(execOp, [barrier, ...yieldOperands])
    let mut new_results = vec![barrier];
    new_results.extend(ctx.op(yield_op).operands.iter().copied());
    let old_results = ctx.op(exec).results.clone();
    for (i, &old) in old_results.iter().enumerate() {
        ctx.replace_all_uses_with(old, new_results[i]);
    }
    ctx.erase_op(exec);
    Ok(())
}

/// :65-77 — replace body-block-arg operands with the exec's corresponding
/// body operand.
fn reassign_block_args(
    ctx: &mut IrContext,
    op: OpId,
    block_args: &[ValueId],
    body_operands: &[ValueId],
) {
    for idx in 0..ctx.op(op).operands.len() {
        let input = ctx.op(op).operands[idx];
        if let Some(arg_no) = block_args.iter().position(|&a| a == input) {
            let new_val = body_operands[arg_no];
            ctx.values[input.0 as usize]
                .uses
                .retain(|u| !(u.op == op && u.operand == idx));
            ctx.op_mut(op).operands[idx] = new_val;
            ctx.values[new_val.0 as usize]
                .uses
                .insert(0, crate::vpux::ir::Use { op, operand: idx });
        }
    }
}

/// :139-160 traversePureViewOps — walk the single-user pure-view chain.
fn traverse_pure_view_ops(ctx: &IrContext, start: OpId) -> OpId {
    let mut cur = start;
    loop {
        // hasSingleSuitablePureViewOp: exactly one user, which is a
        // view-like PURE view op
        let result = ctx.op(cur).results[0];
        let users = ctx.users(result);
        if users.len() != 1 {
            return cur;
        }
        let user = users[0];
        if !is_pure_view_op(ctx, user) {
            return cur;
        }
        cur = user;
    }
}

/// :120-137 + :162-204 RemoveWait.
fn remove_wait(ctx: &mut IrContext, wait_op: OpId, pass: &'static str) -> Result<(), PassError> {
    if ctx.op(wait_op).results.is_empty() {
        return Err(PassError {
            pass,
            message: "'async.await' Operation without result is not supported".into(),
        });
    }
    let result = ctx.op(wait_op).results[0];
    if ctx.value(result).uses.is_empty() {
        ctx.erase_op(wait_op);
        return Ok(());
    }

    let leaf = traverse_pure_view_ops(ctx, wait_op);
    let leaf_result = ctx.op(leaf).results[0];
    if ctx.value(leaf_result).uses.len() != 1 {
        return Err(PassError {
            pass,
            message: format!(
                "'async.await' doesn't have only one consumer (await at '{}', leaf {} at \
                 '{}', {} users)",
                ctx.op(wait_op).loc.clone().unwrap_or_default(),
                ctx.op(leaf).name,
                ctx.op(leaf).loc.clone().unwrap_or_default(),
                ctx.value(leaf_result).uses.len()
            ),
        });
    }
    let consumer = ctx.users(leaf_result)[0];
    if !(ctx.op(consumer).name.dialect == "func" && ctx.op(consumer).name.op == "return") {
        return Err(PassError {
            pass,
            message: format!(
                "'async.await' has non 'return' consumer: await at '{}' -> leaf {} at '{}' \
                 consumed by {} at '{}'",
                ctx.op(wait_op).loc.clone().unwrap_or_default(),
                ctx.op(leaf).name,
                ctx.op(leaf).loc.clone().unwrap_or_default(),
                ctx.op(consumer).name,
                ctx.op(consumer).loc.clone().unwrap_or_default()
            ),
        });
    }

    // rewriter.replaceOp(waitOp, newArgs.getOperand())
    let operand = ctx.op(wait_op).operands[0];
    ctx.replace_all_uses_with(result, operand);
    ctx.erase_op(wait_op);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::backend::vpux_ip::async_scheduling::run_async_scheduling_pipeline;
    use crate::vpux::ir::OpBuilder;

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    fn module_with_func() -> (IrContext, BlockId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        (ctx, body)
    }

    /// The full chain fixture: [decl, SubView, NNDMA] → async scheduling →
    /// ConvertAsyncOpsToTasks → the VPURT form: [decl, SubView,
    /// DeclareVirtualBarrier, VPURT.Task(NNDMA)].
    #[test]
    fn async_region_inlines_into_vpurt_task() {
        let (mut ctx, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let decl = b.create(OpName::new("const", "Declare"), vec![], vec![buf(4)], body);
            let decl_result = b.ctx().op(decl).results[0];
            let sv = b.create(
                OpName::new("VPUIP", "SubView"),
                vec![decl_result],
                vec![buf(4)],
                body,
            );
            let sv_result = b.ctx().op(sv).results[0];
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![sv_result],
                vec![buf(4)],
                body,
            );
        }
        run_async_scheduling_pipeline(&mut ctx, &PassContext::default()).unwrap();
        ConvertAsyncOpsToTasksPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // no async ops remain (applyFullConversion: async dialect illegal)
        assert!(ctx
            .block(body)
            .ops
            .iter()
            .all(|&o| ctx.op(o).name.dialect != "async"));

        let names: Vec<String> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(
            names,
            vec![
                "const.Declare",
                "VPURT.DeclareVirtualBarrier",
                "VPUIP.SubView", // the hoisted body clone (:97-99)
                "VPURT.Task",
            ]
        );

        // the task body holds the NNDMA clone
        let task = ctx.block(body).ops[3];
        let task_body = ctx.exec_body_block(task);
        assert_eq!(ctx.block(task_body).ops.len(), 1);
        assert_eq!(ctx.op(ctx.block(task_body).ops[0]).name.op, "NNDMA");
        // the task has NO wait barriers (no deps in this fixture) and the
        // update barrier = the declared one (the exec token had the await
        // as user... the await was erased earlier for having no users —
        // so the token is unused and update is EMPTY)
        let segs = ctx.get_attr(task, "operandSegmentSizes").unwrap();
        assert_eq!(segs.as_int_array().unwrap(), &[0, 0, 0]);
    }

    #[test]
    fn token_users_get_the_update_barrier() {
        // two chained DMAs: dma2 consumes the await of dma1's exec —
        // after conversion, task2 WAITS on barrier1 and task1 UPDATES
        // barrier1.
        let (mut ctx, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let dma1 = b.create(OpName::new("VPUIP", "NNDMA"), vec![], vec![buf(4)], body);
            let dma1_result = b.ctx().op(dma1).results[0];
            let dma2 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![dma1_result],
                vec![buf(4)],
                body,
            );
            let _ = dma2;
        }
        run_async_scheduling_pipeline(&mut ctx, &PassContext::default()).unwrap();
        ConvertAsyncOpsToTasksPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let names: Vec<String> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(
            names,
            vec![
                "VPURT.DeclareVirtualBarrier",
                "VPURT.Task",
                "VPURT.DeclareVirtualBarrier",
                "VPURT.Task",
            ]
        );
        let barrier1 = ctx.op(ctx.block(body).ops[0]).results[0];
        let task1 = ctx.block(body).ops[1];
        let task2 = ctx.block(body).ops[3];
        // task1 updates barrier1 (its token — exec result 0 — was used by
        // the await feeding the second exec's body)
        let t1_segs = ctx.get_attr(task1, "operandSegmentSizes").unwrap();
        assert_eq!(t1_segs.as_int_array().unwrap(), &[0, 1, 0]);
        assert_eq!(ctx.op(task1).operands, vec![barrier1]);
        // task2 waits on barrier1 (the token dep became the barrier via
        // the exec result replacement)
        let t2_segs = ctx.get_attr(task2, "operandSegmentSizes").unwrap();
        assert_eq!(t2_segs.as_int_array().unwrap(), &[1, 0, 0]);
        assert_eq!(ctx.op(task2).operands, vec![barrier1]);
        // and task2's NNDMA consumes the FIRST task's yielded value (the
        // await was replaced by its operand = the task-1-region result)
        let t2_body = ctx.exec_body_block(task2);
        let nndma2 = ctx.block(t2_body).ops[0];
        let t1_body = ctx.exec_body_block(task1);
        let nndma1_result = ctx.op(ctx.block(t1_body).ops[0]).results[0];
        assert_eq!(ctx.op(nndma2).operands, vec![nndma1_result]);
    }

    #[test]
    fn await_with_return_consumer_is_removed() {
        // [NNDMA, return(NNDMA.result)] — the wrap creates the await; the
        // return consumes it; RemoveWait replaces the await by its operand
        // (the task-region value feeds return). (A manually-authored await
        // consuming a layer result would, after the wrap's
        // replaceAllUsesWith, wait on ANOTHER await — the reference's
        // MoveWaitResults throws on that form too; fixture uses the
        // pipeline-created await.)
        let (mut ctx, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let dma = b.create(OpName::new("VPUIP", "NNDMA"), vec![], vec![buf(4)], body);
            let dma_result = b.ctx().op(dma).results[0];
            b.create(
                OpName::new("func", "return"),
                vec![dma_result],
                vec![],
                body,
            );
        }
        run_async_scheduling_pipeline(&mut ctx, &PassContext::default()).unwrap();
        // the async scheduling erased the ORIGINAL await (no uses) but
        // kept... the return uses the await result, so it survives; the
        // exec token is used by the await → update barrier present.
        ConvertAsyncOpsToTasksPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let names: Vec<String> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(
            names,
            vec!["VPURT.DeclareVirtualBarrier", "VPURT.Task", "func.return",]
        );
        // the return consumes the task-region NNDMA result directly
        let ret = ctx.block(body).ops[2];
        let task_body = ctx.exec_body_block(ctx.block(body).ops[1]);
        let nndma_result = ctx.op(ctx.block(task_body).ops[0]).results[0];
        assert_eq!(ctx.op(ret).operands, vec![nndma_result]);
        // the task has NO update barrier: the await consumes the exec's
        // FUTURE (result 1), not its token (result 0) — the token is
        // unused in this fixture
        let segs = ctx
            .get_attr(ctx.block(body).ops[1], "operandSegmentSizes")
            .unwrap();
        assert_eq!(segs.as_int_array().unwrap(), &[0, 0, 0]);
    }
}
