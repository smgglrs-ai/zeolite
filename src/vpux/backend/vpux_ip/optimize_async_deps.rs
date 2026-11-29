//! OptimizeAsyncDeps — translated 1:1
//! (dialect/VPUIP/transforms/passes/async_scheduling/
//! optimize_async_deps.cpp:34-41).
//!
//! safeRunOnFunc = the two AsyncDepsInfo calls (both already translated,
//! core/async_deps_info.rs): optimizeDepsMap (the transitive-closure
//! reduction) + updateTokenDependencies (write the token deps back).

use crate::vpux::core::async_deps_info::AsyncDepsInfo;
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

pub struct OptimizeAsyncDepsPass;

impl Pass for OptimizeAsyncDepsPass {
    fn name(&self) -> &'static str {
        "VPUIP.OptimizeAsyncDeps"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/async_scheduling/optimize_async_deps.cpp:34-41"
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
            // getAnalysis<AsyncDepsInfo>() — rebuilt from the current IR
            AsyncDepsInfo::index_exec_ops(module, func_block);
            let mut deps_info = AsyncDepsInfo::new(module, func_block);
            deps_info.optimize_deps_map();
            deps_info.update_token_dependencies(module);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::backend::vpux_ip::async_scheduling::run_async_scheduling_pipeline;
    use crate::vpux::ir::types::{DimsOrder, ElemType};
    use crate::vpux::ir::{MemoryKind, NdType, OpBuilder, OpName, Shape};

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    #[test]
    fn optimize_writes_the_reduced_token_deps() {
        // three chained DMAs: 0 -> 1 -> 2. After OptimizeAsyncDeps, exec2's
        // dep set is REDUCED to [1] (0 is implicit through 1 —
        // async_deps_info.cpp:232-236) and its operand list is exactly
        // [exec1's token] (the deps segment).
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            let dma0 = b.create(OpName::new("VPUIP", "NNDMA"), vec![], vec![buf(4)], body);
            let r0 = b.ctx().op(dma0).results[0];
            let dma1 = b.create(OpName::new("VPUIP", "NNDMA"), vec![r0], vec![buf(4)], body);
            let r1 = b.ctx().op(dma1).results[0];
            b.create(OpName::new("VPUIP", "NNDMA"), vec![r1], vec![buf(4)], body);
        }
        run_async_scheduling_pipeline(&mut ctx, &PassContext::default()).unwrap();
        OptimizeAsyncDepsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // MoveWaitResultToAsyncBlockArgs erased both awaits (their uses
        // moved into the exec bodies as block args) — the block is the
        // three execs
        let names: Vec<String> = ctx
            .block(body)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(
            names,
            vec!["async.execute", "async.execute", "async.execute"]
        );
        // exec2 (ops[2]) depends only on exec1 (ops[1]) — 0 is implicit
        // through 1. Operand SEGMENTS: deps prefix = [exec1's token];
        // the body operand (exec1's future, appended by MoveWaitResult)
        // survives the token rewrite — MLIR's getDependenciesMutable
        // never touches the body-operand segment.
        let exec1 = ctx.block(body).ops[1];
        let exec2 = ctx.block(body).ops[2];
        let deps_count = ctx
            .get_attr(exec2, "async-deps-count")
            .unwrap()
            .as_int()
            .unwrap();
        assert_eq!(deps_count, 1);
        assert_eq!(
            ctx.op(exec2).operands[..deps_count as usize],
            vec![ctx.op(exec1).results[0]]
        );
        assert_eq!(
            ctx.op(exec2).operands[deps_count as usize..],
            vec![ctx.op(exec1).results[1]]
        );
    }
}
