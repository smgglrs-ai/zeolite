//! The async scheduling pipeline passes, translated 1:1
//! (dialect/VPUIP/transforms/passes/async_scheduling/ + the Core
//! move-declarations-to-top it opens with).
//!
//! Pinned order (VPUIP/transforms/pipelines.cpp:23-28
//! `buildAsyncSchedulingPipeline`):
//!   1. Core::MoveDeclarationsToTop      — translated here
//!   2. VPUIP::WrapIntoAsyncRegions      — translated here
//!   3. VPUIP::MoveViewOpsIntoAsyncRegions — translated here
//!   4. VPUIP::MoveWaitResultToAsyncBlockArgs — translated here
//!
//! Substrate modeling notes (recorded judgments):
//! - `mlir::async::ExecuteOp` result types are `!async.value<T>` futures
//!   plus a leading `!async.token`; this arena carries the future VALUE
//!   slots with the underlying types (result 0 = the token slot the
//!   schedulers read — async_deps_info.cpp:309 `getToken()`), which
//!   preserves every operand/index relationship the downstream passes
//!   observe. The future-type check in moveWaitResults is therefore
//!   vacuous here.
//! - MLIR's `walk` visits newly created ops? No — ops created during a
//!   walk are not revisited; the wrap pass snapshots the walked op list
//!   first (same effect).

use crate::vpux::backend::vpux_ip::ops::{
    is_async_layer_op, is_declaration_op, is_pure_view_op, set_executor, task_op_executor_symbol,
    EXECUTOR_ATTR_NAME,
};
use crate::vpux::ir::{Attribute, BlockId, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The `func.func` body block a safeRunOnFunc pass operates on: the first
/// block of the op's first region. On this substrate the module-level
/// pipeline passes hand the NETWORK FUNCTION's body (the wave-3/4 drivers
/// locate it by name); the entry helper keeps the passes testable on any
/// block.
fn func_entry_block(ctx: &IrContext, func: OpId) -> BlockId {
    let region = ctx.op(func).regions[0];
    ctx.region(region).blocks[0]
}

/// Core::MoveDeclarationsToTopPass
/// (dialect/core/transforms/passes/move_declarations_to_top.cpp:33-40 →
/// core/utils/declaration_utils.cpp:12-32 `moveDeclarationsToTop`).
pub struct MoveDeclarationsToTopPass;

impl Pass for MoveDeclarationsToTopPass {
    fn name(&self) -> &'static str {
        "Core.MoveDeclarationsToTop"
    }
    fn reference(&self) -> &'static str {
        "dialect/core/transforms/passes/move_declarations_to_top.cpp:33-40 + core/utils/declaration_utils.cpp:12-32"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        // safeRunOnFunc runs per func.func; the module-level driver form
        // processes every func.func in the module (the corpus networks
        // have exactly one).
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            move_declarations_to_top(module, func_entry_block(module, func));
        }
        Ok(())
    }
}

/// declaration_utils.cpp:12-32.
fn move_declarations_to_top(ctx: &mut IrContext, block: BlockId) {
    let all_decl_ops: Vec<OpId> = ctx
        .block(block)
        .ops
        .iter()
        .copied()
        .filter(|&o| is_declaration_op(ctx, o))
        .collect();
    if all_decl_ops.is_empty() {
        return;
    }
    // firstDeclOp->moveBefore(&block, block.begin()) then each next
    // moveAfter the previous — net: the decl ops keep their relative
    // order and land at the top of the block.
    for &o in &all_decl_ops {
        ctx.blocks[block.0 as usize].ops.retain(|&x| x != o);
    }
    for (i, &o) in all_decl_ops.iter().enumerate() {
        ctx.ops[o.0 as usize].block = Some(block);
        ctx.blocks[block.0 as usize].ops.insert(i, o);
    }
}

/// VPUIP::WrapIntoAsyncRegionsPass
/// (dialect/VPUIP/transforms/passes/async_scheduling/
/// wrap_into_async_regions.cpp:34-103).
pub struct WrapIntoAsyncRegionsPass;

impl Pass for WrapIntoAsyncRegionsPass {
    fn name(&self) -> &'static str {
        "VPUIP.WrapIntoAsyncRegions"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/async_scheduling/wrap_into_async_regions.cpp:34-103"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            wrap_into_async_regions(module, func_entry_block(module, func));
        }
        Ok(())
    }
}

/// wrap_into_async_regions.cpp:52-66 `warpIntoAsyncRegion` + the
/// safeRunOnFunc walk (:88-100).
fn wrap_into_async_regions(ctx: &mut IrContext, func_block: BlockId) {
    // getOperation().walk(callback) — snapshot first (newly created ops
    // are not revisited in MLIR's walk).
    let all_ops = ctx.walk_block(func_block);
    for op in all_ops {
        if !is_async_layer_op(ctx, op) {
            continue;
        }
        // the walk callback: skip ops wrapped in OTHER ops — i.e. whose
        // PARENT op is an AsyncLayerOpInterface (nested task regions)
        if let Some(block) = ctx.op(op).block {
            let region = ctx.block(block).parent;
            if let Some(parent_op) = ctx.region(region).parent {
                if is_async_layer_op(ctx, parent_op) {
                    continue;
                }
            }
        }
        // warpIntoAsyncRegion: already inside an async.execute — skip
        if ctx.parent_of_type(op, "async", "execute").is_some() {
            continue;
        }
        wrap_one_into_async_region(ctx, op);
    }
}

/// wrap_into_async_regions.cpp:52-66.
fn wrap_one_into_async_region(ctx: &mut IrContext, op: OpId) {
    // warpIntoAsyncRegion (:38-40): `op.getExecutor()` — the
    // AsyncLayerOpInterface method. On this substrate it is
    // getTaskOpExecutor (ops_interfaces.cpp:313-321): the layer op's
    // kind constant, not a stored attr; the attr read stays as the
    // override surface (tests use it).
    let executor = ctx
        .get_attr(op, EXECUTOR_ATTR_NAME)
        .cloned()
        .or_else(|| task_op_executor_symbol(ctx, op).map(|s| Attribute::Str(s.to_string())));
    let result_types: Vec<_> = ctx
        .op(op)
        .results
        .iter()
        .map(|&v| ctx.value(v).ty.clone())
        .collect();
    let anchor_block = ctx.op(op).block.expect("layer op in block");

    // mlir::async::ExecuteOp::create at the op's position, empty
    // dependencies/operands, bodyBuilder cloning the op + async.yield.
    // ExecuteOp's results are [!async.token, !async.value<T>...] — the
    // leading TOKEN slot (async dialect ExecuteOp: one token plus one
    // future per body result; getToken() = result 0 —
    // async_deps_info.cpp:309). Placeholder i32 for both type forms on
    // this substrate (modeling note; the byte gate owns the real forms).
    let token_ty =
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type();
    let mut exec_result_types = vec![token_ty];
    exec_result_types.extend(result_types.iter().cloned());
    let exec = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("async", "execute"),
        vec![],
        exec_result_types,
        ctx.op(op).loc.clone(),
        InsertPos::Before(op),
    );
    let region = ctx.create_region(Some(exec));
    ctx.op_mut(exec).regions.push(region);
    let body = ctx.create_block(region);
    ctx.regions[region.0 as usize].blocks.push(body);

    // builder.clone(*op) into the body — same name/operands/attrs/loc.
    // WAVE-8 FIDELITY FIX: mlir's OpBuilder::clone carries REGIONS
    // (with an IRMapping over results and block args); the wave-6 form
    // dropped them — immaterial for the regionless fixture ops, LIVE
    // the moment SW.Kernel (body: SwKernelRun) gets wrapped.
    let clone = clone_op_into_block(ctx, op, body);
    // mlir::async::YieldOp::create — yields the clone's results
    let yield_op = ctx.create_op(OpName::new("async", "yield"), vec![], vec![]);
    {
        let clone_results = ctx.op(clone).results.clone();
        ctx.op_mut(yield_op).operands = clone_results.clone();
        for (i, &v) in clone_results.iter().enumerate() {
            ctx.values[v.0 as usize].uses.insert(
                0,
                crate::vpux::ir::Use {
                    op: yield_op,
                    operand: i,
                },
            );
        }
        ctx.append_to_block(yield_op, body);
    }

    if let Some(e) = executor {
        set_executor(ctx, exec, e);
    }

    // one async.await per original result, at the op's position
    let mut new_results: Vec<ValueId> = Vec::with_capacity(ctx.op(op).results.len());
    let n_results = ctx.op(op).results.len();
    for i in 0..n_results {
        // execOp.getBodyResults()[i] — the FUTURE results start at index 1
        // (result 0 is the token)
        let exec_result = ctx.op(exec).results[i + 1];
        let ty = ctx.value(exec_result).ty.clone();
        let wait = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("async", "await"),
            vec![exec_result],
            vec![ty],
            ctx.op(op).loc.clone(),
            InsertPos::Before(op),
        );
        new_results.push(ctx.op(wait).results[0]);
    }

    // replaceAllUsesWith(newResults); erase
    for (i, &old) in ctx.op(op).results.clone().iter().enumerate() {
        ctx.replace_all_uses_with(old, new_results[i]);
    }
    ctx.erase_op(op);
    let _ = anchor_block;
}

/// mlir OpBuilder::clone — deep clone with an IRMapping over results
/// and region block args. The TOP-level clone keeps outer operands
/// (this substrate's async-capture convention, recorded in the module
/// doc); nested ops remap through `vmap`.
fn clone_op_into_block(ctx: &mut IrContext, op: OpId, target: BlockId) -> OpId {
    let mut vmap = std::collections::HashMap::new();
    clone_op_deep(ctx, op, target, &mut vmap)
}

/// The spilling pass's builder.clone surface (feasible_memory_
/// scheduler_spilling.cpp) — pub re-export.
pub fn clone_op_into_block_pub(
    ctx: &mut IrContext,
    op: OpId,
    target: BlockId,
    vmap: &mut std::collections::HashMap<ValueId, ValueId>,
) -> OpId {
    clone_op_deep(ctx, op, target, vmap)
}

/// The insertion-point-aware form — the spilling pass's view-chain
/// injection (`builder.setInsertionPointToStart(body)`,
/// feasible_memory_scheduler_spilling.cpp:1722-1723): the clones land
/// at the BLOCK START, ahead of the body ops and its terminator (the
/// BlockEnd form puts them after the async.yield — the malformed
/// bodies BT 51's terminator check rejects).
pub fn clone_op_into_block_at(
    ctx: &mut IrContext,
    op: OpId,
    pos: crate::vpux::ir::InsertPos,
    vmap: &mut std::collections::HashMap<ValueId, ValueId>,
) -> OpId {
    let (name, attrs, loc, result_tys, old_regions) = {
        let od = ctx.op(op);
        (
            od.name.clone(),
            od.attrs.clone(),
            od.loc.clone(),
            od.results
                .iter()
                .map(|&v| ctx.value(v).ty.clone())
                .collect::<Vec<_>>(),
            od.regions.clone(),
        )
    };
    let operands: Vec<ValueId> = ctx
        .op(op)
        .operands
        .iter()
        .map(|&v| *vmap.get(&v).unwrap_or(&v))
        .collect();
    let id = crate::vpux::ir::create_op_at(ctx, name, operands, result_tys, loc, pos);
    ctx.op_mut(id).attrs = attrs;
    for (&old, &new) in ctx.op(op).results.iter().zip(ctx.op(id).results.iter()) {
        vmap.insert(old, new);
    }
    for &r in &old_regions {
        let nr = ctx.create_region(Some(id));
        ctx.op_mut(id).regions.push(nr);
        let old_blocks = ctx.region(r).blocks.clone();
        for &b in &old_blocks {
            let nb = ctx.create_block(nr);
            ctx.regions[nr.0 as usize].blocks.push(nb);
            let old_args = ctx.block(b).args.clone();
            for &a in &old_args {
                let ty = ctx.value(a).ty.clone();
                let na = ctx.add_block_arg(nb, ty);
                vmap.insert(a, na);
            }
            let old_ops = ctx.block(b).ops.clone();
            for &o in &old_ops {
                clone_op_deep(ctx, o, nb, vmap);
            }
        }
    }
    id
}

fn clone_op_deep(
    ctx: &mut IrContext,
    op: OpId,
    target: BlockId,
    vmap: &mut std::collections::HashMap<ValueId, ValueId>,
) -> OpId {
    let (name, attrs, loc, result_tys, old_regions) = {
        let od = ctx.op(op);
        (
            od.name.clone(),
            od.attrs.clone(),
            od.loc.clone(),
            od.results
                .iter()
                .map(|&v| ctx.value(v).ty.clone())
                .collect::<Vec<_>>(),
            od.regions.clone(),
        )
    };
    // remap the operands through the mapping (nested clones reference
    // cloned block args / cloned results)
    let operands: Vec<ValueId> = ctx
        .op(op)
        .operands
        .iter()
        .map(|&v| *vmap.get(&v).unwrap_or(&v))
        .collect();
    let id = ctx.create_op(name, operands, result_tys);
    ctx.op_mut(id).attrs = attrs;
    ctx.op_mut(id).loc = loc;
    ctx.append_to_block(id, target);
    // IRMapping: old results -> cloned results
    for (&old, &new) in ctx.op(op).results.iter().zip(ctx.op(id).results.iter()) {
        vmap.insert(old, new);
    }
    // regions: clone blocks (args first — they extend the mapping),
    // then the ops in order
    for &r in &old_regions {
        let nr = ctx.create_region(Some(id));
        ctx.op_mut(id).regions.push(nr);
        let old_blocks = ctx.region(r).blocks.clone();
        for &b in &old_blocks {
            let nb = ctx.create_block(nr);
            ctx.regions[nr.0 as usize].blocks.push(nb);
            let old_args = ctx.block(b).args.clone();
            for &a in &old_args {
                let ty = ctx.value(a).ty.clone();
                let na = ctx.add_block_arg(nb, ty);
                vmap.insert(a, na);
            }
            let old_ops = ctx.block(b).ops.clone();
            for &o in &old_ops {
                clone_op_deep(ctx, o, nb, vmap);
            }
        }
    }
    id
}

/// VPUIP::MoveViewOpsIntoAsyncRegionsPass
/// (dialect/VPUIP/transforms/passes/async_scheduling/
/// move_view_ops_into_async_regions.cpp:20-95).
pub struct MoveViewOpsIntoAsyncRegionsPass;

impl Pass for MoveViewOpsIntoAsyncRegionsPass {
    fn name(&self) -> &'static str {
        "VPUIP.MoveViewOpsIntoAsyncRegions"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/async_scheduling/move_view_ops_into_async_regions.cpp:20-95"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            move_view_ops_into_async_regions(module, func_entry_block(module, func));
        }
        Ok(())
    }
}

/// move_view_ops_into_async_regions.cpp:28-38 `getOuterViewLikeDeps` +
/// the AsyncRegionRewriter (:40-64).
fn move_view_ops_into_async_regions(ctx: &mut IrContext, func_block: BlockId) {
    // applyPatternsGreedily over async.execute ops — the per-exec
    // chain fixpoint below drives the convergence (a cloned view's own
    // producers are outer deps of the clone).
    let exec_ops: Vec<OpId> = ctx
        .block(func_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "execute")
        .collect();
    for exec in exec_ops {
        let body_block = ctx.exec_body_block(exec);
        // getOuterViewLikeDeps: producers of body-op operands that live
        // OUTSIDE the body block and are pure view ops; dedup
        // (SmallPtrSet) + sorted by isBeforeInBlock (program order).
        // CHAIN FIXPOINT (stage27-m4fin): the reference's
        // applyPatternsGreedily converges over the view CHAINS — a
        // cloned view's own operands (the SubView under a ViewOp) are
        // outer deps of the CLONE, so the scan repeats until no outer
        // pure-view dep remains (the fused-constant SubView/View chain
        // over the NCE task's region — the single-round form left the
        // SubViews outside, and the multi-consumer await broke
        // ConvertAsyncOpsToTasks' RemoveWait).
        loop {
            let mut outer_deps: Vec<OpId> = Vec::new();
            for &body_op in &ctx.block(body_block).ops {
                for &arg in &ctx.op(body_op).operands {
                    if let Some(producer) = ctx.defining_op(arg) {
                        let producer_block = ctx.op(producer).block;
                        if producer_block != Some(body_block)
                            && is_pure_view_op(ctx, producer)
                            && !outer_deps.contains(&producer)
                        {
                            outer_deps.push(producer);
                        }
                    }
                }
            }
            if outer_deps.is_empty() {
                break;
            }
            outer_deps.sort_by_key(|&o| ctx.op_index_in_block(o));

            // clone each producer at the body start; replace its uses
            // WITHIN the body block with the clone's results
            for orig in outer_deps {
                let (name, operands, attrs, loc, result_types) = {
                    let od = ctx.op(orig);
                    (
                        od.name.clone(),
                        od.operands.clone(),
                        od.attrs.clone(),
                        od.loc.clone(),
                        od.results
                            .iter()
                            .map(|&v| ctx.value(v).ty.clone())
                            .collect::<Vec<_>>(),
                    )
                };
                let new_op = crate::vpux::ir::create_op_at(
                    ctx,
                    name,
                    operands,
                    result_types,
                    loc,
                    InsertPos::BlockStart(body_block),
                );
                ctx.op_mut(new_op).attrs = attrs;
                for (i, &old) in ctx.op(orig).results.clone().iter().enumerate() {
                    ctx.replace_uses_within_block(old, ctx.op(new_op).results[i], body_block);
                }
            }
        }
    }

    // WAVE-8 FIDELITY FIX: the reference drives AsyncRegionRewriter with
    // applyPatternsGreedily + getDefaultGreedyRewriteConfig
    // (move_view_ops_into_async_regions.cpp:108-111), whose
    // GreedySimplifyRegionLevel::Normal (rewriter.cpp:428-434) runs the
    // driver's dead-code elimination — an outer view op whose uses were
    // all redirected into the region is ERASED. Without this, the dead
    // outer view stays as the sole user of its async.await and
    // ConvertAsyncOpsToTasks' RemoveWait fails on it (the reference
    // would too). Mirrored as a fixpoint DCE over the side-effect-free
    // pure-view ops in the func block.
    loop {
        let mut erased = false;
        let candidates: Vec<OpId> = ctx
            .block(func_block)
            .ops
            .iter()
            .copied()
            .filter(|&o| {
                is_pure_view_op(ctx, o)
                    && ctx
                        .op(o)
                        .results
                        .iter()
                        .all(|&r| ctx.value(r).uses.is_empty())
            })
            .collect();
        for o in candidates {
            ctx.erase_op(o);
            erased = true;
        }
        if !erased {
            break;
        }
    }
}

/// VPUIP::MoveWaitResultToAsyncBlockArgsPass
/// (dialect/VPUIP/transforms/passes/async_scheduling/
/// move_wait_result_to_async_block_args.cpp:19-108).
pub struct MoveWaitResultToAsyncBlockArgsPass;

impl Pass for MoveWaitResultToAsyncBlockArgsPass {
    fn name(&self) -> &'static str {
        "VPUIP.MoveWaitResultToAsyncBlockArgs"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/async_scheduling/move_wait_result_to_async_block_args.cpp:19-108"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            move_wait_result_to_async_block_args(module, func_entry_block(module, func))?;
        }
        Ok(())
    }
}

fn move_wait_result_to_async_block_args(
    ctx: &mut IrContext,
    func_block: BlockId,
) -> Result<(), PassError> {
    // func.getOps<mlir::async::AwaitOp>() — DIRECT ops of the func body
    let all_wait_ops: Vec<OpId> = ctx
        .block(func_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "await")
        .collect();
    // make_early_inc_range: ops may be erased/moved inside the loop —
    // the arena ids stay valid, only liveness changes.
    for wait_op in all_wait_ops {
        // `if (waitOp.getResult() == nullptr) return;` — an await with no
        // result ENDS the pass (the C++ returns, not continues).
        if ctx.op(wait_op).results.is_empty() {
            return Ok(());
        }
        move_wait_results(ctx, wait_op)?;

        let result = ctx.op(wait_op).results[0];
        if ctx.value(result).uses.is_empty() {
            ctx.erase_op(wait_op);
        } else if let Some(first_user) = get_first_user(ctx, result) {
            ctx.move_before(wait_op, first_user);
        }
    }

    // getAnalysis<AsyncDepsInfo>().updateTokenDependencies() — the
    // analysis is (re)built from the post-move IR here, then the token
    // dependencies are written back as explicit exec operands.
    crate::vpux::core::async_deps_info::AsyncDepsInfo::index_exec_ops(ctx, func_block);
    let mut deps_info = crate::vpux::core::async_deps_info::AsyncDepsInfo::new(ctx, func_block);
    deps_info.update_token_dependencies(ctx);
    Ok(())
}

/// move_wait_result_to_async_block_args.cpp:21-56 `moveWaitResults`.
fn move_wait_results(ctx: &mut IrContext, wait_op: OpId) -> Result<(), PassError> {
    let future_val = ctx.op(wait_op).operands[0];
    let producer_exec_op = ctx
        .defining_op(future_val)
        .filter(|&o| ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "execute");
    let _producer_exec_op = producer_exec_op.ok_or_else(|| PassError {
        pass: "VPUIP.MoveWaitResultToAsyncBlockArgs",
        message: "'async.await' operand is produced by unsupported operation".to_string(),
    })?;
    // futureType check — vacuous on this substrate (modeling note in the
    // module doc).

    // collect uses inside async.execute regions, grouped per exec op
    // (ExecutorToAsyncUsesMap, DenseMap iteration order — the C++ map
    // order is unspecified; the operations are per-exec independent so
    // any order gives the same IR. BTreeMap for determinism.)
    let result = ctx.op(wait_op).results[0];
    let mut all_async_uses: std::collections::BTreeMap<OpId, Vec<crate::vpux::ir::Use>> =
        std::collections::BTreeMap::new();
    for u in ctx.value(result).uses.clone() {
        if let Some(user_exec) = ctx.parent_of_type(u.op, "async", "execute") {
            all_async_uses.entry(user_exec).or_default().push(u);
        }
    }

    for (user_exec_op, uses) in all_async_uses {
        // userExecOp.getBodyOperandsMutable().append(futureVal)
        let use_entry = crate::vpux::ir::Use {
            op: user_exec_op,
            operand: ctx.op(user_exec_op).operands.len(),
        };
        ctx.op_mut(user_exec_op).operands.push(future_val);
        ctx.values[future_val.0 as usize].uses.insert(0, use_entry);
        // addArgument on the body block
        let body = ctx.exec_body_block(user_exec_op);
        let inner_arg = ctx.add_block_arg(body, ctx.value(future_val).ty.clone());
        for u in uses {
            ctx.op_mut(u.op).operands[u.operand] = inner_arg;
            // use->set — the use entry moves to the new value's list
            let from_list = &mut ctx.values[result.0 as usize].uses;
            from_list.retain(|x| x.op != u.op || x.operand != u.operand);
            ctx.values[inner_arg.0 as usize].uses.insert(0, u);
        }
    }
    Ok(())
}

/// utils/analysis.cpp:18-30 `getFirstUser` — the earliest user in program
/// order (min over users; isBeforeInBlock within the same block; the
/// cross-block case is not ordered by the C++ either — min_element keeps
/// the first under the partial order).
fn get_first_user(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let users = ctx.users(v);
    let mut first: Option<OpId> = None;
    for u in users {
        first = Some(match first {
            None => u,
            Some(f) => {
                if ctx.op(u).block == ctx.op(f).block
                    && ctx.op_index_in_block(u) < ctx.op_index_in_block(f)
                {
                    u
                } else {
                    f
                }
            }
        });
    }
    first
}

/// The pinned async-scheduling pipeline (pipelines.cpp:23-28) as a pass
/// list — all four members translated.
pub fn build_async_scheduling_pipeline() -> Vec<Box<dyn Pass>> {
    vec![
        Box::new(MoveDeclarationsToTopPass),
        Box::new(WrapIntoAsyncRegionsPass),
        Box::new(MoveViewOpsIntoAsyncRegionsPass),
        Box::new(MoveWaitResultToAsyncBlockArgsPass),
    ]
}

/// Run the pipeline over `ctx` in pinned order.
pub fn run_async_scheduling_pipeline(
    ctx: &mut IrContext,
    pass_ctx: &PassContext,
) -> Result<(), PassError> {
    for mut p in build_async_scheduling_pipeline() {
        p.run(ctx, pass_ctx)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType};
    use crate::vpux::ir::{MemoryKind, NdType, OpBuilder, Shape};

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    fn module_with_func() -> (IrContext, OpId, BlockId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        (ctx, func, body)
    }

    fn op_count(ctx: &IrContext, block: BlockId, dialect: &str, op: &str) -> usize {
        ctx.block(block)
            .ops
            .iter()
            .filter(|&&o| ctx.op(o).name.dialect == dialect && ctx.op(o).name.op == op)
            .count()
    }

    #[test]
    fn move_declarations_to_top_reorders() {
        // declaration_utils.cpp:12-32: const.Declare + VPURT.Alloc move
        // above the layers, relative order kept.
        let (mut ctx, _func, body) = module_with_func();
        let (decl, layer, alloc) = {
            let mut b = OpBuilder::new(&mut ctx);
            let layer = b.create(OpName::new("VPUIP", "NNDMA"), vec![], vec![buf(4)], body);
            let decl = b.create(OpName::new("const", "Declare"), vec![], vec![buf(4)], body);
            let alloc = b.create(OpName::new("VPURT", "Alloc"), vec![], vec![buf(4)], body);
            (decl, layer, alloc)
        };
        MoveDeclarationsToTopPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = &ctx.block(body).ops;
        assert_eq!(ops[0], decl);
        assert_eq!(ops[1], alloc);
        assert_eq!(ops[2], layer);
    }

    #[test]
    fn wrap_wraps_task_ops_with_execute_and_awaits() {
        // wrap_into_async_regions.cpp: an NNDMA becomes async.execute
        // (body: clone + async.yield) + one async.await per result; the
        // original is erased; the executor attr carries over.
        let (mut ctx, _func, body) = module_with_func();
        let dma = {
            let mut b = OpBuilder::new(&mut ctx);
            let dma = b.create(OpName::new("VPUIP", "NNDMA"), vec![], vec![buf(4)], body);
            b.create(OpName::new("VPUIP", "NNDMA"), vec![], vec![buf(4)], body);
            dma
        };
        ctx.set_attr(dma, EXECUTOR_ATTR_NAME, Attribute::Str("DMA_NN".into()));
        WrapIntoAsyncRegionsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        assert_eq!(op_count(&ctx, body, "async", "execute"), 2);
        assert_eq!(op_count(&ctx, body, "VPUIP", "NNDMA"), 0);
        assert_eq!(op_count(&ctx, body, "async", "await"), 2);

        let exec = ctx.block(body).ops[0];
        assert_eq!(ctx.op(exec).name.op, "execute");
        // executor copied onto the exec op (dialect.cpp:85-89)
        assert_eq!(
            ctx.get_attr(exec, EXECUTOR_ATTR_NAME).unwrap().as_str(),
            Some("DMA_NN")
        );
        // body: clone + yield
        let body_block = ctx.exec_body_block(exec);
        let body_ops = &ctx.block(body_block).ops;
        assert_eq!(body_ops.len(), 2);
        assert_eq!(ctx.op(body_ops[0]).name.op, "NNDMA");
        assert_eq!(ctx.op(body_ops[1]).name.op, "yield");
        // the await waits on the exec's FUTURE result (index 1 — result
        // 0 is the token slot)
        let await_op = ctx.block(body).ops[1];
        assert_eq!(ctx.op(await_op).operands, vec![ctx.op(exec).results[1]]);
    }

    #[test]
    fn wrap_skips_already_wrapped_and_nested_task_ops() {
        let (mut ctx, _func, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let (exec, inner) =
                b.create_with_body(OpName::new("async", "execute"), vec![], vec![], body);
            // a DPUTask nested inside an NCEClusterTask region — but here
            // directly in the exec body: not an interface op, untouched
            b.create(OpName::new("VPUIP", "DPUTask"), vec![], vec![], inner);
            let _ = exec;
        }
        WrapIntoAsyncRegionsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // DPUTask is not wrapped (not a TaskOp-class member)
        let exec = ctx.block(body).ops[0];
        let inner = ctx.exec_body_block(exec);
        assert_eq!(op_count(&ctx, inner, "async", "execute"), 0);
        assert_eq!(op_count(&ctx, inner, "VPUIP", "DPUTask"), 1);
    }

    #[test]
    fn move_view_ops_clones_outer_deps_into_body() {
        // move_view_ops_into_async_regions.cpp: a VPUIP.SubView defined
        // OUTSIDE the exec body that a body op consumes is cloned at the
        // body start; uses within the block are redirected.
        let (mut ctx, _func, body) = module_with_func();
        let (sub_view, exec) = {
            let mut b = OpBuilder::new(&mut ctx);
            let sub_view = b.create(OpName::new("VPUIP", "SubView"), vec![], vec![buf(4)], body);
            let (exec, inner) =
                b.create_with_body(OpName::new("async", "execute"), vec![], vec![buf(4)], body);
            let sv_result = b.ctx().op(sub_view).results[0];
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![sv_result],
                vec![buf(4)],
                inner,
            );
            (sub_view, exec)
        };
        MoveViewOpsIntoAsyncRegionsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let inner = ctx.exec_body_block(exec);
        let inner_ops = ctx.block(inner).ops.clone();
        assert_eq!(inner_ops.len(), 2);
        // the clone is at the body START
        assert_eq!(ctx.op(inner_ops[0]).name.op, "SubView");
        assert_ne!(inner_ops[0], sub_view);
        // the NNDMA now consumes the clone's result
        let dma = inner_ops[1];
        let clone_result = ctx.op(inner_ops[0]).results[0];
        assert_eq!(ctx.op(dma).operands, vec![clone_result]);
        // WAVE-8 RE-PIN: the original SubView had NO other uses, so the
        // greedy driver's region DCE (applyPatternsGreedily +
        // GreedySimplifyRegionLevel::Normal → simplifyRegions →
        // runRegionDCE, RegionUtils.cpp:1080-1094) ERASED it. With
        // other uses outside the block it survives (replaceOpUsesWithinBlock)
        assert!(ctx.op(sub_view).block.is_none());
    }

    #[test]
    fn move_wait_result_turns_cross_region_uses_into_block_args() {
        // move_wait_result_to_async_block_args.cpp: an await result used
        // inside another exec's body becomes a body operand + block arg;
        // the await with no uses left is erased; token deps updated.
        let (mut ctx, _func, body) = module_with_func();
        let (producer, consumer, await_op) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (producer, _inner1) =
                b.create_with_body(OpName::new("async", "execute"), vec![], vec![buf(4)], body);
            let future = b.ctx().op(producer).results[0];
            let await_op = b.create(
                OpName::new("async", "await"),
                vec![future],
                vec![buf(4)],
                body,
            );
            let (consumer, inner2) =
                b.create_with_body(OpName::new("async", "execute"), vec![], vec![], body);
            let awaited = b.ctx().op(await_op).results[0];
            b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![awaited],
                vec![buf(4)],
                inner2,
            );
            (producer, consumer, await_op)
        };
        MoveWaitResultToAsyncBlockArgsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the await is gone (its only use moved into the region)
        assert!(ctx.op(await_op).block.is_none());
        // the consumer exec gained the future as a body operand
        assert!(ctx
            .op(consumer)
            .operands
            .contains(&ctx.op(producer).results[0]));
        // and a body arg; the inner NNDMA consumes the arg
        let inner2 = ctx.exec_body_block(consumer);
        assert_eq!(ctx.block(inner2).args.len(), 1);
        let dma = ctx.block(inner2).ops[0];
        assert_eq!(ctx.op(dma).operands, ctx.block(inner2).args.to_vec());
        // token dependencies written: both execs indexed
        for e in [producer, consumer] {
            assert!(ctx.get_attr(e, "async-deps-index").is_some());
        }
    }

    #[test]
    fn pipeline_runs_in_pinned_order() {
        // pipelines.cpp:23-28 — the four members in order, end to end on
        // a wrapped-graph fixture.
        let (mut ctx, _func, body) = module_with_func();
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
            let dma = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![sv_result],
                vec![buf(4)],
                body,
            );
            let _ = dma;
        }
        run_async_scheduling_pipeline(&mut ctx, &PassContext::default()).unwrap();
        // post-pipeline shape: [const.Declare, async.execute] — the
        // outer SubView's only use was the (cloned) NNDMA, so the
        // driver's region DCE erased it (wave-8 re-pin; the await was
        // erased by MoveWaitResultToAsyncBlockArgs — use_empty, the C++
        // path at move_wait_result...cpp:97-99)
        let ops = ctx.block(body).ops.clone();
        assert_eq!(ctx.op(ops[0]).name.op, "Declare");
        assert_eq!(ctx.op(ops[1]).name.op, "execute");
        assert_eq!(ops.len(), 2);
        // the exec body: [SubView clone, NNDMA clone, yield]
        let inner = ctx.exec_body_block(ops[1]);
        let inner_ops = ctx.block(inner).ops.clone();
        assert_eq!(inner_ops.len(), 3);
        assert_eq!(ctx.op(inner_ops[0]).name.op, "SubView");
        assert_eq!(ctx.op(inner_ops[1]).name.op, "NNDMA");
        assert_eq!(ctx.op(inner_ops[2]).name.op, "yield");
    }
}

// GQA/ZDEC2 RECONCILE: the pub wrapper below is the stage30-mnist5
// addition (the FeasibleAllocation driver calls the same helper the
// pass uses — additive, no behavior change to the pass itself).
/// The pub form of the helper for in-pass drivers.
pub fn move_declarations_to_top_pub(ctx: &mut IrContext, block: BlockId) {
    move_declarations_to_top(ctx, block)
}
