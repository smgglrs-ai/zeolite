//! VPUIP.UnrollSwKernel — dialect/VPUIP/transforms/passes/
//! unroll_sw_kernel.cpp (266 l), the corpus-firing surface 1:1.
//!
//! THE PASS (safeRunOnFunc :238-252): each VPURT.Task whose inner
//! SW.Kernel carries MULTIPLE SwKernelRuns (TileActShaveKernelTask's
//! 2-shave product) splits into ONE Task PER RUN — the per-run task
//! carries the run's outer operands (the per-tile SubViews, mapped
//! back through the SwKernel body's block args, :56-78), the same
//! wait/update barriers, the loc suffix "tile_{index}", and the
//! listIndex = index. Single-run SW.Kernels get listIndex = 0.
//!
//! THE FIFO FLAG (:240-242): enableSwKernelFifoPerShaveEngine resolves
//! to config::isFifoPerShaveEngineEnabled — USE_DEDICATED_FIFO_PER_
//! SHAVE_ENGINE is TRUE for every arch > NPU37XX
//! (config_option_utils.cpp:194-201), so the 40XX golden config runs
//! with the flag ON: the listIndex attribute rides EVERY SW.Kernel
//! (0 for single-run ops, the run index for unrolled ones).
//!
//! THE CONSUMER: the ActKernelInvocation's IndexType
//! (tileIndex, listIndex, 0) — VPUIP2VPUMI40XX/sw_kernel_rewriter.cpp
//! :454-455. On this substrate the invocation serialization derives
//! its indices from the task list position; the attribute is stamped
//! for the IR contract (the golden's own form).

use crate::vpux::ir::{Attribute, InsertPos, IrContext, NdType, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.UnrollSwKernel";

/// The SwKernelRun ops of a SW.Kernel body, in body order.
fn runs_of(ctx: &IrContext, op: OpId) -> Vec<OpId> {
    let body = ctx.exec_body_block(op);
    ctx.block(body)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SwKernelRun")
        .collect()
}

/// The SW.Kernel operand split (ops.td:1135): inputs ++ output_buffs.
fn split_operands(
    ctx: &IrContext,
    op: OpId,
) -> (Vec<crate::vpux::ir::ValueId>, Vec<crate::vpux::ir::ValueId>) {
    let n_out = ctx.op(op).results.len();
    let ops = ctx.op(op).operands.clone();
    (
        ops[..ops.len() - n_out].to_vec(),
        ops[ops.len() - n_out..].to_vec(),
    )
}

/// getOuterMostMappingOperand (:56-78): a run operand is a body block
/// arg; map its arg number back to the OUTER op operand.
fn outer_operands_of_run(
    ctx: &IrContext,
    sw_kernel: OpId,
    run: OpId,
) -> Vec<crate::vpux::ir::ValueId> {
    let body = ctx.exec_body_block(sw_kernel);
    let block_args = ctx.block(body).args.clone();
    ctx.op(run)
        .operands
        .iter()
        .map(|&v| {
            let idx = block_args.iter().position(|&a| a == v).unwrap_or(0);
            ctx.op(sw_kernel).operands[idx]
        })
        .collect()
}

pub struct UnrollSwKernelPass;

impl Pass for UnrollSwKernelPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/unroll_sw_kernel.cpp:238-252"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // every VPURT.Task with an inner SW.Kernel (collectOpsAndApply
        // Patterns walks the func; the tasks live in the module's func
        // block on this substrate)
        let tasks: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
            .collect();
        for task in tasks {
            let body = ctx.exec_body_block(task);
            let inner = *ctx.block(body).ops.first().ok_or_else(|| PassError {
                pass: PASS,
                message: format!("empty VPURT.Task at '{:?}'", ctx.op(task).loc),
            })?;
            if !(ctx.op(inner).name.dialect == "VPUIP" && ctx.op(inner).name.op == "SW.Kernel") {
                continue;
            }
            let runs = runs_of(ctx, inner);
            // (:101-104 + :240-242) the single-run form: listIndex = 0
            // (the fifo-per-shave-engine flag is ON for NPU40XX)
            if runs.len() <= 1 {
                if ctx.get_attr(inner, "list_index").is_none() {
                    ctx.set_attr(
                        inner,
                        "list_index",
                        Attribute::Int {
                            value: 0,
                            width: 64,
                        },
                    );
                }
                continue;
            }
            // needUnroll (:202-205) — multi-run: split
            let (inputs, out_buffs) = split_operands(ctx, inner);
            let kernel_function = ctx
                .get_attr(inner, "kernel_function")
                .and_then(|a| match a {
                    Attribute::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            // the task's wait/update segments (AttrSizedOperandSegments)
            let all_operands = ctx.op(task).operands.clone();
            let segs = match ctx.get_attr(task, "operandSegmentSizes") {
                Some(Attribute::IntArray(s)) if s.len() >= 2 => (s[0] as usize, s[1] as usize),
                _ => (0, all_operands.len()),
            };
            let wait_update: Vec<crate::vpux::ir::ValueId> =
                all_operands[..segs.0 + segs.1].to_vec();
            let task_loc = ctx.op(task).loc.clone();
            // the per-run attrs (each run's own attrs — initSwKernel
            // threads the run's attrs into the new single-run body)
            let run_attrs: Vec<Vec<Attribute>> = runs
                .iter()
                .map(|&r| match ctx.get_attr(r, "attrs") {
                    Some(Attribute::Array(arr)) => arr.clone(),
                    _ => Vec::new(),
                })
                .collect();

            for (index, &run) in runs.iter().enumerate() {
                // (:146-152) the outer operands, split at the first
                // pure output buffer
                let outer = outer_operands_of_run(ctx, inner, run);
                let out_start = outer
                    .iter()
                    .position(|&v| out_buffs.contains(&v) && !inputs.contains(&v))
                    .ok_or_else(|| PassError {
                        pass: PASS,
                        message: format!(
                            "cannot find the output-buffer operand at '{:?}'",
                            ctx.op(inner).loc
                        ),
                    })?;
                let new_inputs = outer[..out_start].to_vec();
                let new_out_buffs = outer[out_start..].to_vec();

                // appendLoc(opLoc, "tile_{index}") (:180-181)
                let op_loc = format!("{task_loc:?}tile_{index}");

                // wrapIntoTaskOp (:184-199): the same wait/update
                // barriers
                let new_task = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPURT", "Task"),
                    wait_update.clone(),
                    vec![],
                    task_loc.clone(),
                    InsertPos::Before(task),
                );
                ctx.set_attr(
                    new_task,
                    "operandSegmentSizes",
                    Attribute::IntArray(vec![segs.0 as i64, segs.1 as i64, 0]),
                );
                // the task body: one region, one block
                let region = ctx.create_region(Some(new_task));
                ctx.op_mut(new_task).regions.push(region);
                let task_block = ctx.create_block(region);
                ctx.regions[region.0 as usize].blocks.push(task_block);

                // the per-run SW.Kernel
                let result_tys: Vec<NdType> = new_out_buffs
                    .iter()
                    .map(|&v| ctx.value(v).ty.clone())
                    .collect();
                let new_sw = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "SW.Kernel"),
                    new_inputs
                        .iter()
                        .chain(new_out_buffs.iter())
                        .copied()
                        .collect(),
                    result_tys,
                    Some(op_loc),
                    InsertPos::BlockEnd(task_block),
                );
                ctx.set_attr(
                    new_sw,
                    "kernel_function",
                    Attribute::Str(kernel_function.clone()),
                );
                ctx.set_attr(
                    new_sw,
                    "operandSegmentSizes",
                    Attribute::IntArray(vec![
                        new_inputs.len() as i64,
                        0,
                        new_out_buffs.len() as i64,
                        0,
                    ]),
                );
                // (:186-189) listIndex = index
                ctx.set_attr(
                    new_sw,
                    "list_index",
                    Attribute::Int {
                        value: index as i64,
                        width: 64,
                    },
                );
                // initSwKernel(newSwKernelOp, swKernelRun) — the body
                // block args mirror the operands; ONE run over them
                let sw_region = ctx.create_region(Some(new_sw));
                ctx.op_mut(new_sw).regions.push(sw_region);
                let sw_block = ctx.create_block(sw_region);
                ctx.regions[sw_region.0 as usize].blocks.push(sw_block);
                let mut block_args = Vec::new();
                for &v in new_inputs.iter().chain(new_out_buffs.iter()) {
                    let ty = ctx.value(v).ty.clone();
                    block_args.push(ctx.add_block_arg(sw_block, ty));
                }
                let new_run = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "SwKernelRun"),
                    block_args,
                    vec![],
                    None,
                    InsertPos::BlockEnd(sw_block),
                );
                if !run_attrs[index].is_empty() {
                    ctx.set_attr(new_run, "attrs", Attribute::Array(run_attrs[index].clone()));
                }
            }
            // (:114-115) the original multi-run task is erased
            ctx.erase_op(task);
        }
        Ok(())
    }
}
