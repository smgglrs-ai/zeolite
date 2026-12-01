//! VPUIP.UnrollSwKernel — dialect/VPUIP/transforms/passes/
//! unroll_sw_kernel.cpp (256 l), 1:1.
//!
//! THE PASS (safeRunOnFunc :223-244): a `VPURT.Task`'s `VPUIP.
//! SW.Kernel` carrying MORE THAN ONE `SwKernelRun` (the
//! TileActShaveKernelTask product) is split into ONE TASK PER RUN —
//! `createNewTaskOp` (:120-172): each new task carries the ORIGINAL
//! task's wait/update barriers (the reference's own gqa dump: both
//! softmax run-tasks wait `_8` and update `_10`), the run's outer
//! operands (`getOuterMostMappingOperand` :50-77 maps the run's block
//! args back to the op's operands by position), the loc
//! `appendLoc(opLoc, "tile_{index}")`, and ONE SwKernelRun with the
//! original attrs (`initSwKernel`).
//!
//! `enableSwKernelFifoPerShaveEngine` (config::isFifoPerShaveEngine
//! .Enabled — off on the NPU40XX default config) would stamp
//! `listIndex` per unrolled op; the gap stays recorded.

use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.UnrollSwKernel";

/// The task's inner op (the body's first op).
fn inner_of(ctx: &IrContext, task: OpId) -> OpId {
    let body = ctx.exec_body_block(task);
    ctx.block(body).ops[0]
}

/// The op's SwKernelRun ops in body order.
fn runs_of(ctx: &IrContext, op: OpId) -> Vec<OpId> {
    let body = ctx.exec_body_block(op);
    ctx.block(body)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.op == "SwKernelRun")
        .collect()
}

/// getOuterMostMappingOperand (:50-77): the run's operands (block
/// args) mapped back to the op's operands — the block args mirror the
/// op's operands positionally (init_sw_kernel's creation order).
fn outer_operands(ctx: &IrContext, op: OpId, run: OpId) -> Vec<ValueId> {
    let body = ctx.exec_body_block(op);
    let args = ctx.block(body).args.clone();
    ctx.op(run)
        .operands
        .iter()
        .map(|&a| {
            let idx = args
                .iter()
                .position(|&x| x == a)
                .expect("the run operand is a block arg of its SwKernel");
            ctx.op(op).operands[idx]
        })
        .collect()
}

pub struct UnrollSwKernelPass;

impl Pass for UnrollSwKernelPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/unroll_sw_kernel.cpp"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // the wrapped multi-run SwKernels (the pass runs at NPU40XX
        // pipeline :158 — after ConvertAsyncOpsToTasks's wrap)
        let candidates: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&t| {
                ctx.op(t).name.dialect == "VPURT" && ctx.op(t).name.op == "Task" && {
                    let inner = inner_of(ctx, t);
                    ctx.op(inner).name.dialect == "VPUIP"
                        && ctx.op(inner).name.op == "SW.Kernel"
                        && runs_of(ctx, inner).len() > 1
                }
            })
            .collect();
        for task in candidates {
            let op = inner_of(ctx, task);
            let (waits, updates) = {
                let d = ctx.op(task);
                let seg = ctx
                    .get_attr(task, "operandSegmentSizes")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                let n_wait = seg.first().copied().unwrap_or(0) as usize;
                let n_update = seg.get(1).copied().unwrap_or(0) as usize;
                (
                    d.operands[..n_wait.min(d.operands.len())].to_vec(),
                    d.operands[n_wait..(n_wait + n_update).min(d.operands.len())].to_vec(),
                )
            };
            let runs = runs_of(ctx, op);
            let seg = ctx
                .get_attr(op, "operandSegmentSizes")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let n_in_total = seg.first().copied().unwrap_or(0) as usize;
            let run_attrs: Vec<Vec<Attribute>> = runs
                .iter()
                .map(|&r| {
                    ctx.get_attr(r, "attrs")
                        .and_then(|a| match a {
                            Attribute::Array(arr) => Some(arr.clone()),
                            _ => None,
                        })
                        .unwrap_or_default()
                })
                .collect();
            let outer: Vec<Vec<ValueId>> =
                runs.iter().map(|&r| outer_operands(ctx, op, r)).collect();
            let op_loc = ctx.op(op).loc.clone();
            // createNewTaskOp per run (:120-172) — inserted AFTER the
            // original task, in run order (the anchor advances so the
            // unrolled tasks keep the run order)
            let mut anchor = task;
            for (t, run_outer) in outer.iter().enumerate() {
                // the input/output split: the first operand that is
                // one of the op's output buffers (and not an input) —
                // positionally: the run's operands are its tile's
                // inputs then outputs (the tiling pass's operand
                // order)
                let out_start = run_outer
                    .iter()
                    .position(|&v| {
                        let d = ctx.op(op).operands.clone();
                        let n_out = seg.get(2).copied().unwrap_or(0) as usize;
                        let outs = &d[n_in_total.min(d.len())..(n_in_total + n_out).min(d.len())];
                        let ins = &d[..n_in_total.min(d.len())];
                        outs.contains(&v) && !ins.contains(&v)
                    })
                    .unwrap_or(run_outer.len());
                let new_inputs = run_outer[..out_start].to_vec();
                let new_outs = run_outer[out_start..].to_vec();
                let result_tys: Vec<_> =
                    new_outs.iter().map(|&v| ctx.value(v).ty.clone()).collect();
                // appendLoc(opLoc, "tile_{index}")
                let loc = Some(format!("{}tile_{}", op_loc.clone().unwrap_or_default(), t));
                // VPURT::TaskOp::create(waitBarriers, updateBarriers)
                let new_task = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPURT", "Task"),
                    [waits.clone(), updates.clone()].concat(),
                    vec![],
                    loc.clone(),
                    InsertPos::After(anchor),
                );
                anchor = new_task;
                ctx.set_attr(
                    new_task,
                    "operandSegmentSizes",
                    Attribute::IntArray(vec![waits.len() as i64, updates.len() as i64, 0]),
                );
                // the new SwKernel + its single run
                let new_op = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "SW.Kernel"),
                    [new_inputs.clone(), new_outs.clone()].concat(),
                    result_tys,
                    loc,
                    InsertPos::After(new_task),
                );
                let kf = ctx
                    .get_attr(op, "kernel_function")
                    .and_then(|a| a.as_str())
                    .map(str::to_string)
                    .expect("the kernel_function attr");
                ctx.set_attr(new_op, "kernel_function", Attribute::Str(kf));
                if let Some(v) = ctx.get_attr(op, "tile_index").and_then(|a| a.as_int()) {
                    ctx.set_attr(
                        new_op,
                        "tile_index",
                        Attribute::Int {
                            value: v,
                            width: 64,
                        },
                    );
                }
                ctx.set_attr(
                    new_op,
                    "operandSegmentSizes",
                    Attribute::IntArray(vec![new_inputs.len() as i64, 0, new_outs.len() as i64, 0]),
                );
                let region = ctx.create_region(Some(new_op));
                ctx.op_mut(new_op).regions.push(region);
                let block = ctx.create_block(region);
                ctx.regions[region.0 as usize].blocks.push(block);
                let new_op_operands = ctx.op(new_op).operands.clone();
                let mut block_args: Vec<ValueId> = Vec::new();
                for v in new_op_operands {
                    let ty = ctx.value(v).ty.clone();
                    block_args.push(ctx.add_block_arg(block, ty));
                }
                let run = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "SwKernelRun"),
                    block_args,
                    vec![],
                    None,
                    InsertPos::BlockEnd(block),
                );
                if !run_attrs[t].is_empty() {
                    ctx.set_attr(run, "attrs", Attribute::Array(run_attrs[t].clone()));
                }
                // move the new op into its task's body (the task's
                // region created here — create_op_at does not add one)
                if let Some(b) = ctx.op(new_op).block {
                    ctx.blocks[b.0 as usize].ops.retain(|&x| x != new_op);
                }
                let task_region = ctx.create_region(Some(new_task));
                ctx.op_mut(new_task).regions.push(task_region);
                let task_block = ctx.create_block(task_region);
                ctx.regions[task_region.0 as usize].blocks.push(task_block);
                ctx.ops[new_op.0 as usize].block = Some(task_block);
                ctx.blocks[task_block.0 as usize].ops.push(new_op);
            }
            // rewriter.eraseOp(vpurtTask) — the original multi-run op
            // goes with it (its results have no users: the tiling pass
            // already replaced them with the ConcatView/original
            // buffer)
            ctx.erase_op(task);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};

    fn f16(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::CMX_NN,
        )
    }

    /// A wrapped 2-run SwKernel splits into two tasks with the same
    /// barriers, one run each, tile_N locs.
    #[test]
    fn two_run_kernel_unrolls_into_two_tasks() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let f = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("func", "func"),
            vec![],
            vec![],
            None,
            InsertPos::BlockEnd(mb),
        );
        let region = ctx.create_region(Some(f));
        ctx.op_mut(f).regions.push(region);
        let body = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(body);
        let bar = |ctx: &mut IrContext, name: &str| {
            let b = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks
                    ::placeholder_barrier_type()],
                Some(name.to_string()),
                InsertPos::BlockEnd(body),
            );
            ctx.op(b).results[0]
        };
        let bar0 = bar(&mut ctx, "b0");
        let bar1 = bar(&mut ctx, "b1");
        let mut bufs = Vec::new();
        for _ in 0..4 {
            let a = crate::vpux::ir::create_op_at(
                &mut ctx,
                OpName::new("memref", "alloc"),
                vec![],
                vec![f16(vec![1, 1, 2, 4])],
                None,
                InsertPos::BlockEnd(body),
            );
            bufs.push(ctx.op(a).results[0]);
        }
        // VPURT.Task(wait=[bar0], update=[bar1]) with the multi-run
        // kernel in its body
        let task = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPURT", "Task"),
            vec![bar0, bar1],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(
            task,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 1, 0]),
        );
        let task_region = ctx.create_region(Some(task));
        ctx.op_mut(task).regions.push(task_region);
        let task_block = ctx.create_block(task_region);
        ctx.regions[task_region.0 as usize].blocks.push(task_block);
        let kernel = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "SW.Kernel"),
            bufs,
            vec![f16(vec![1, 1, 2, 4]), f16(vec![1, 1, 2, 4])],
            Some("orig".into()),
            InsertPos::BlockEnd(task_block),
        );
        ctx.set_attr(
            kernel,
            "operandSegmentSizes",
            Attribute::IntArray(vec![2, 0, 2, 0]),
        );
        ctx.set_attr(
            kernel,
            "kernel_function",
            Attribute::Str("@VPU.SW::@builtin_SoftMax".to_string()),
        );
        let kregion = ctx.create_region(Some(kernel));
        ctx.op_mut(kernel).regions.push(kregion);
        let block = ctx.create_block(kregion);
        ctx.regions[kregion.0 as usize].blocks.push(block);
        let ops = ctx.op(kernel).operands.clone();
        let mut args = Vec::new();
        for v in ops {
            let ty = ctx.value(v).ty.clone();
            args.push(ctx.add_block_arg(block, ty));
        }
        for take in [0usize, 1] {
            let run_ops: Vec<ValueId> = if take == 0 {
                vec![args[0], args[2]]
            } else {
                vec![args[1], args[3]]
            };
            let run = crate::vpux::ir::create_op_at(
                &mut ctx,
                OpName::new("VPUIP", "SwKernelRun"),
                run_ops,
                vec![],
                None,
                InsertPos::BlockEnd(block),
            );
            ctx.set_attr(
                run,
                "attrs",
                Attribute::Array(vec![Attribute::Int {
                    value: 0,
                    width: 64,
                }]),
            );
        }

        UnrollSwKernelPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // two tasks now, each one run, same barriers
        let tasks: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&t| ctx.op(t).name.dialect == "VPURT" && ctx.op(t).name.op == "Task")
            .collect();
        assert_eq!(tasks.len(), 2);
        for (i, &t) in tasks.iter().enumerate() {
            let d = ctx.op(t);
            assert_eq!(d.operands, vec![bar0, bar1]);
            let inner = inner_of(&ctx, t);
            assert_eq!(runs_of(&ctx, inner).len(), 1);
            assert_eq!(ctx.op(inner).operands.len(), 2);
            assert!(ctx
                .op(inner)
                .loc
                .as_ref()
                .map(|l| l.ends_with(&format!("tile_{i}")))
                .unwrap_or(false));
        }
        // tile 0 got the first input/output pair, tile 1 the second
        let k0 = inner_of(&ctx, tasks[0]);
        let k1 = inner_of(&ctx, tasks[1]);
        assert_ne!(ctx.op(k0).operands[0], ctx.op(k1).operands[0]);
        assert_ne!(ctx.op(k0).operands[1], ctx.op(k1).operands[1]);
    }
}
