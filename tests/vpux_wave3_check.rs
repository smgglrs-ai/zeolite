//! vpux-wave3-check — the wave-3 integration gate for the IR substrate +
//! core analysis layer. Run via `cargo test --test vpux_wave3_check`.
//!
//! The end-to-end slice exercised: build an async.execute graph on the
//! arena IR -> AsyncDepsInfo (deps from operands, transitive reduction) ->
//! the scheduler control-edges framework (insertDependenciesBasic over a
//! hand-derived schedule) -> updateTokenDependencies writing the result
//! back into the IR -> the linear-scan allocation of the graph's DDR
//! buffers -> CycleCostInfo over the task ops.
//!
//! Expected values are HAND-DERIVED from the C++ algorithms (cited per
//! check); byte gates come when the backend waves land.

use std::collections::BTreeMap;

use zeolite::vpux::core::async_deps_info::AsyncDepsInfo;
use zeolite::vpux::core::control_edges::{
    EOpType, FeasibleMemorySchedulerControlEdges, QueueType, ScheduledOpInfo,
};
use zeolite::vpux::core::cycle_cost_info::CycleCostInfo;
use zeolite::vpux::core::execution_group_analysis::{
    ExecutionGroupAnalysis, ExecutorKind, TaskQueueType,
};
use zeolite::vpux::core::linear_scan::{LinearScan, LinearScanHandler, ScanHandler};
use zeolite::vpux::core::partitioner::Direction;
use zeolite::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use zeolite::vpux::ir::{Attribute, IrContext, OpBuilder, OpName, ValueId};

fn f16(n: i64) -> NdType {
    NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
}

/// The integration graph — a zdec2-shaped slice:
///
///   exec0 (DPU matmul)  produces buf0
///   exec1 (DPU matmul)  depends on exec0 (reads buf0), produces buf1
///   exec2 (SW swish)    depends on exec1, produces buf2
///   exec3 (DMA out)     depends on exec2 and exec0
///
/// Buffers are DeclareBuffer results INSIDE the exec bodies' parent
/// function (value flow exec -> exec via operands).
fn build_graph() -> (IrContext, std::collections::BTreeMap<usize, ValueId>) {
    let mut ctx = IrContext::default();
    let mb = ctx.module_block();
    let func_body = {
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    };

    // the four exec ops, each with a token result (0) + data result (1)
    let mut execs = Vec::new();
    {
        let mut b = OpBuilder::new(&mut ctx);
        for _ in 0..4 {
            let (exec, _body) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![],
                vec![f16(64), f16(64)],
                func_body,
            );
            execs.push(exec);
        }
    }
    // wire the dependency operands (result 1 of each dep)
    let deps: [&[usize]; 4] = [&[], &[0], &[1], &[2, 0]];
    for (i, d) in deps.iter().enumerate() {
        let operands: Vec<ValueId> = d.iter().map(|&j| ctx.op(execs[j]).results[1]).collect();
        let exec = execs[i];
        let mut b = OpBuilder::new(&mut ctx);
        for (k, v) in operands.iter().enumerate() {
            b.ctx().values[v.0 as usize]
                .uses
                .push(zeolite::vpux::ir::Use {
                    op: exec,
                    operand: k,
                });
        }
        b.ctx().op_mut(exec).operands = operands.clone();
        // the fixture's operands model the DEPENDENCY segment (the
        // "async-deps-count" prefix convention — see update_token_dependencies)
        b.ctx().set_attr(
            exec,
            "async-deps-count",
            Attribute::Int {
                value: operands.len() as i64,
                width: 32,
            },
        );
    }
    // inner task ops inside the exec bodies (what the cost model sees):
    // DPU cluster tasks for 0..2, an NNDMA for 3
    for (i, &exec) in execs.iter().enumerate() {
        let body = ctx.exec_body_block(exec);
        let inner = if i < 3 { "NCEClusterTask" } else { "NNDMA" };
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("VPUIP", inner), vec![], vec![], body);
    }

    // buffer declarations consumed/freed by the scan (one DDR buffer per
    // exec data result: sizes 128 B, 256 B, 128 B, 256 B)
    let mut bufs = std::collections::BTreeMap::new();
    {
        let mut b = OpBuilder::new(&mut ctx);
        for (i, &sz) in [64i64, 128, 64, 128].iter().enumerate() {
            let decl = b.create(
                OpName::new("VPURT", "DeclareBuffer"),
                vec![],
                vec![f16(sz)],
                func_body,
            );
            let v = b.ctx().op(decl).results[0];
            b.ctx().set_attr(
                decl,
                "test-owner",
                Attribute::Int {
                    value: i as i64,
                    width: 32,
                },
            );
            bufs.insert(i, v);
        }
    }

    AsyncDepsInfo::index_exec_ops(&mut ctx, func_body);
    (ctx, bufs)
}

#[test]
fn async_deps_optimize_and_control_edges_end_to_end() {
    let (mut ctx, _bufs) = build_graph();
    let func_body = {
        let b = ctx.module_block();
        // func.func is the only op in the module body
        let func = ctx.get_ops_by_name(b, "func", "func")[0];
        ctx.exec_body_block(func)
    };

    // --- AsyncDepsInfo: deps from operands (async_deps_info.cpp:188-207)
    let mut deps = AsyncDepsInfo::new(&ctx, func_body);
    assert_eq!(deps.get_exec_op_count(), 4);
    assert_eq!(deps.get_op_deps(1), vec![0]);
    assert_eq!(deps.get_op_deps(3), vec![0, 2]);
    deps.verify_acyclic();

    // --- optimize: exec3 depends on [0, 2]; 2 depends on 1 depends on 0,
    // so 0 is implicit through 2 and MUST be removed (async_deps_info.cpp:
    // 232-236). Hand-derived: deps[3] = [2].
    deps.optimize_deps_map();
    assert_eq!(deps.get_op_deps(3), vec![2]);
    deps.verify_acyclic();

    // --- the scheduler framework over a hand-derived schedule:
    // cycles: exec0 @10, exec1 @10, exec2 @20, exec3 @30
    // (DPU ops 0,1,2; DMA op 3)
    let scheduled = vec![
        ScheduledOpInfo {
            op: 0,
            op_type: EOpType::OriginalOp,
            cycle_begin: 10,
            cycle_end: 15,
            executor_instance_mask: vec![true],
            queue_type: QueueType {
                exec_kind: ExecutorKind::DPU,
                id: 0,
            },
        },
        ScheduledOpInfo {
            op: 1,
            op_type: EOpType::OriginalOp,
            cycle_begin: 10,
            cycle_end: 18,
            executor_instance_mask: vec![true],
            queue_type: QueueType {
                exec_kind: ExecutorKind::DPU,
                id: 0,
            },
        },
        ScheduledOpInfo {
            op: 2,
            op_type: EOpType::OriginalOp,
            cycle_begin: 20,
            cycle_end: 25,
            executor_instance_mask: vec![true],
            queue_type: QueueType {
                exec_kind: ExecutorKind::DPU,
                id: 0,
            },
        },
        ScheduledOpInfo {
            op: 3,
            op_type: EOpType::OriginalOp,
            cycle_begin: 30,
            cycle_end: 32,
            executor_instance_mask: vec![true],
            queue_type: QueueType {
                exec_kind: ExecutorKind::DMA_NN,
                id: 0,
            },
        },
    ];

    let mut ce = FeasibleMemorySchedulerControlEdges::new(&mut deps);
    ce.insert_dependencies_basic(&scheduled);
    // Hand-derived from feasible_memory_scheduler_control_edges.cpp:30-66:
    //   op0 (t=10): next diff 10 -> edge 0->2; op3 @30 > 20 break
    //   op1 (t=10): edge 1->2
    //   op2 (t=20): next diff 10 -> edge 2->3
    //   op3 (t=30): none later
    // combined with the optimized data deps ([2] for op3):
    assert_eq!(ce.deps_info().get_op_deps(2), vec![0, 1]);
    assert_eq!(ce.deps_info().get_op_deps(3), vec![2]);
    ce.deps_info().verify_acyclic();

    // --- flush into the IR (updateTokenDependencies, async_deps_info.cpp:
    // 300-320): every exec's operands become the token results of its deps
    ce.update_dependencies_in_ir(&mut ctx);
    let op2 = ce.deps_info().get_execute_op_at_index(2);
    let tok0 = ctx.op(ce.deps_info().get_execute_op_at_index(0)).results[0];
    let tok1 = ctx.op(ce.deps_info().get_execute_op_at_index(1)).results[0];
    assert_eq!(ctx.op(op2).operands, vec![tok0, tok1]);
    let op3 = ce.deps_info().get_execute_op_at_index(3);
    let tok2 = ctx.op(ce.deps_info().get_execute_op_at_index(2)).results[0];
    assert_eq!(ctx.op(op3).operands, vec![tok2]);
    // the use-lists followed (front-inserted, MLIR head order)
    assert!(ctx.value(tok0).uses.iter().any(|u| u.op == op2));
    assert!(ctx.value(tok2).uses.iter().any(|u| u.op == op3));
}

#[test]
fn linear_scan_allocates_the_graph_buffers() {
    let (ctx, bufs) = build_graph();
    let mut handler = LinearScanHandler::new(64); // allocation_info.cpp:33
    let all: Vec<ValueId> = bufs.values().copied().collect();
    for &v in &all {
        handler.register_size(v, &ctx);
    }
    let mut scan: LinearScan<ValueId, LinearScanHandler> = LinearScan::new(1024, handler);

    // Simulate the runLinearScan loop over the exec ops
    // (allocation_info.cpp:160-219): buffers alive during a task are
    // allocated on first use, freed at last use.
    // buf0: used by exec1; buf1: by exec2; buf2: by exec3; buf3: by exec3.
    assert!(scan.alloc(&[bufs[&0], bufs[&1]], false, Direction::Up));
    let a0 = scan.handler().get_address(&bufs[&0]);
    let a1 = scan.handler().get_address(&bufs[&1]);
    assert_eq!(a0, 0); // 128 B at 0
    assert_eq!(a1, 128); // 256 B at 128 (64-aligned)

    // exec1 done: buf0 dead; exec2 allocates buf2 in the hole
    scan.handler_mut().mark_as_dead(bufs[&0]);
    scan.free_dead_ranges();
    assert!(scan.alloc(&[bufs[&2]], false, Direction::Up));
    assert_eq!(scan.handler().get_address(&bufs[&2]), 0); // 128 B fits the hole

    // buf1 + buf2 dead at exec3; buf3 (256 B) allocated
    scan.handler_mut().mark_as_dead(bufs[&1]);
    scan.handler_mut().mark_as_dead(bufs[&2]);
    scan.free_dead_ranges();
    assert!(scan.alloc(&[bufs[&3]], false, Direction::Up));
    assert_eq!(scan.handler().get_address(&bufs[&3]), 0);

    // no overlaps at any point: a1=[128,384) never overlapped [0,128)
    assert_eq!(scan.max_allocated_size(), 384);
}

#[test]
fn cycle_costs_and_execution_groups_end_to_end() {
    let (ctx, _bufs) = build_graph();

    // CycleCostInfo over the task ops (cycle_cost_info.cpp:59-78): the
    // DPU exec ops carry the interface, the query supplies VPUNN costs
    let mut cci = CycleCostInfo::new(Some("NPU40XX"));
    let func = {
        let b = ctx.module_block();
        ctx.get_ops_by_name(b, "func", "func")[0]
    };
    let body = ctx.exec_body_block(func);
    let exec_ops = ctx.get_ops_by_name(body, "async", "execute");
    assert_eq!(exec_ops.len(), 4);

    // async.execute wrappers carry no CycleCostInterface -> NO_COST
    // (cycle_cost_info.cpp:64-67 failed dyn_cast)
    for &op in &exec_ops {
        assert_eq!(cci.get_cycle_cost(&ctx, Some(op), |_| unreachable!()), 0);
    }

    // the inner VPUIP task ops are queried through the VPUNN boundary and
    // cached (cycle_cost_info.cpp:69-77)
    let inner_tasks: Vec<_> = exec_ops
        .iter()
        .flat_map(|&e| {
            let b = ctx.exec_body_block(e);
            ctx.get_ops_by_name(b, "VPUIP", "NCEClusterTask")
        })
        .collect();
    assert_eq!(inner_tasks.len(), 3);
    let costs = [100u64, 150, 80];
    for (i, &op) in inner_tasks.iter().enumerate() {
        assert_eq!(
            cci.get_cycle_cost(&ctx, Some(op), |_| Some(costs[i])),
            costs[i]
        );
        // second query hits the cache
        assert_eq!(
            cci.get_cycle_cost(&ctx, Some(op), |_| unreachable!()),
            costs[i]
        );
    }
    assert_eq!(cci.num_of_tasks_with_invalid_cost(), 0);

    // ExecutionGroupAnalysis over the task queues
    // (execution_group_analysis.cpp:261-276 test ctor): 3 DPU tasks in
    // FIFO order, invariant limit 2 -> 2 groups
    let q = TaskQueueType::new(ExecutorKind::DPU, 0);
    let mut queues = BTreeMap::new();
    queues.insert(q, vec![0, 1, 2]);
    let ega = ExecutionGroupAnalysis::new_test(queues, 100, 2, 100, 100, 1);
    let groups = ega.get_execution_groups();
    assert_eq!(groups[&q].len(), 2);
    assert_eq!(groups[&q][0], vec![0, 1]);
    assert_eq!(groups[&q][1], vec![2]);
}

#[test]
fn wave3_registry_covers_the_integration_graph() {
    use zeolite::vpux::ir::registry::wave3_registry;
    let reg = wave3_registry();
    for (d, o) in [
        ("func", "func"),
        ("async", "execute"),
        ("VPURT", "DeclareBuffer"),
        ("VPUIP", "NCEClusterTask"),
        ("VPUIP", "SwKernel"),
        ("IE", "MatMul"),
        ("IE", "Swish"),
    ] {
        assert!(reg.lookup_dialect(d, o).is_some(), "{}.{}", d, o);
    }
}
