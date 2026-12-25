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
        // LFM r23: ZEOLITE_DEBUG_ADEPS=<path> — dump the per-exec deps rows
        // before/after the reduction (the ~550-class root instrument: the
        // reference's post-reduce rows cap at 4 edges; ours kept 16-65).
        let dbg_path = std::env::var("ZEOLITE_DEBUG_ADEPS").ok();
        for func in funcs {
            let region = module.op(func).regions[0];
            let func_block = module.region(region).blocks[0];
            // getAnalysis<AsyncDepsInfo>() — rebuilt from the current IR
            AsyncDepsInfo::index_exec_ops(module, func_block);
            let mut deps_info = AsyncDepsInfo::new(module, func_block);
            if dbg_path.is_some() {
                deps_info.debug_dump_rows(module, "in");
            }
            deps_info.optimize_deps_map();
            if dbg_path.is_some() {
                deps_info.debug_dump_rows(module, "out");
            }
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

    /// async_deps_info.cpp:231-280 — the transitive reduction on a mixed
    /// graph (the LFM round-23 instrument: the real graph's rows reduce
    /// EXACTLY like the C++ transcript — the ~550-class root is the INPUT
    /// wiring, not the reduce; this test pins the C++'s erase semantics —
    /// erase dep iff ANOTHER dep in the row transitively implies it, the
    /// implied BODY-producer edges included):
    ///   e0:{}  e1:{0}  e2:{0,1}  e3:{2}  e4:{2,3}  e5:{1,3}  e6:{0..5}
    /// closure: c3={0,1,2} c4={0,1,2,3} c5={0,1,2,3} c6={0..5}
    /// reduced: e2={1} e4={3} e5={3} (3 implies 1 — the r1 body operand
    ///          keeps the data flow) e6={4,5} (0..3 implied through the
    ///          chains; 4 implied by no row member — c5 misses it).
    #[test]
    fn reduces_mixed_graph_rows_to_the_implied_minimum() {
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
            let dma2 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![r0, r1],
                vec![buf(4)],
                body,
            );
            let r2 = b.ctx().op(dma2).results[0];
            let dma3 = b.create(OpName::new("VPUIP", "NNDMA"), vec![r2], vec![buf(4)], body);
            let r3 = b.ctx().op(dma3).results[0];
            let dma4 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![r2, r3],
                vec![buf(4)],
                body,
            );
            let r4 = b.ctx().op(dma4).results[0];
            let dma5 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![r1, r3],
                vec![buf(4)],
                body,
            );
            let r5 = b.ctx().op(dma5).results[0];
            let _dma6 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![r0, r1, r2, r3, r4, r5],
                vec![buf(4)],
                body,
            );
        }
        run_async_scheduling_pipeline(&mut ctx, &PassContext::default()).unwrap();
        OptimizeAsyncDepsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let func = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "func"))
            .unwrap();
        let body = ctx.region(ctx.op(func).regions[0]).blocks[0];
        let execs: Vec<crate::vpux::ir::OpId> = ctx
            .block(body)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("async", "execute"))
            .collect();
        assert_eq!(execs.len(), 7);
        // the post-pass token-dep segment per exec, as producer indices
        let mut rows: Vec<Vec<usize>> = Vec::new();
        for &e in &execs {
            let n = ctx
                .get_attr(e, "async-deps-count")
                .unwrap()
                .as_int()
                .unwrap() as usize;
            let mut row: Vec<usize> = Vec::new();
            for &v in &ctx.op(e).operands[..n] {
                let prod = ctx.defining_op(v).unwrap();
                let pidx = execs
                    .iter()
                    .position(|&x| x == prod)
                    .expect("the dep producer is an exec");
                row.push(pidx);
            }
            row.sort_unstable();
            rows.push(row);
        }
        assert_eq!(
            rows,
            vec![
                vec![],
                vec![0],
                vec![1], // 0 implied through 1
                vec![2],
                vec![3],    // 2 implied through 3
                vec![3],    // 1 implied through 3 (the body operand keeps it)
                vec![4, 5], // 0..3 implied; 4 only via row members lacking it
            ]
        );
    }
}
