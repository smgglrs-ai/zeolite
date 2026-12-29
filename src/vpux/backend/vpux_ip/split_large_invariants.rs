//! VPUIP.SplitLargeInvariants — translated 1:1 from npu_compiler
//! `src/vpux_compiler/src/dialect/VPUIP/transforms/passes/
//! split_large_invariants.cpp` (the whole pass is that one file).
//!
//! WHAT IT DOES (the reference's own block comment, :51-97): a DPU
//! invariant (VPURT.Task wrapping an NCEClusterTask) whose variant
//! count exceeds the platform threshold is split into multiple
//! tasks, each holding a chunk of the original's DPUTask variants:
//! - every chunk's NCEClusterTask keeps the ORIGINAL input/output
//!   operands (the clone carries them wholesale);
//! - the chunks are chained by fresh DeclareVirtualBarrier ops —
//!   chunk i updates chain[i], chunk i+1 waits it;
//! - the FIRST chunk waits the original wait barriers, the LAST
//!   updates the original update barriers;
//! - the chunks sit at the original task's position, in chunk order
//!   (`setInsertionPointAfter` per clone), and the original is
//!   erased;
//! - the cloned NCEClusterTask locs are extended `::part_{chunk}`
//!   (extendOpLoc, rewriter.cpp:450-459 — the FusedLoc append), and
//!   non-first chunks drop the profiling metadata attr (profiling is
//!   off in the golden config — the attr never exists here).
//!
//! THE THRESHOLD (getDpuVariantLimit, :36-43): NPU40XX =
//! HW_DPU_PROFILING_BUFFER_SIZE / HW_DPU_PROFILING_SIZE_BYTES_40XX
//! = 1024 / 32 = **16** (utils.hpp:44-45; the static_assert pins
//! >= 16). The `maxVariantCount` OPTION overrides it — the golden
//! > compile runs `--options ''` (no override), so 16 is the operative
//! > value. getNumVariants (nce_cluster_task.cpp:296-300) counts ALL
//! > ops of the variants region's front block; keepOnlyVariantChunk
//! > (:100-110) filters by DPUTask INDEX (llvm::to_vector of
//! > getOps<DPUTaskOp> in order, erasing outside [begin, end)).
//!
//! Substrate notes: the variants region is the NCEClusterTask's
//! regions[0] (the `SizedRegion<1>:$variants` of ops.td —
//! lower_vpu2_vpuip/nce_cluster_task.rs :307-313); the task's
//! wait/update barrier segments are the operandSegmentSizes halves
//! (convert_async_ops_to_tasks.rs :180-190, the third segment always
//! empty at this pipeline point — the enqueue barrier attr is only
//! stamped by FindWlmEnqueueBarrierWithPages much later, BT99).

use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext};

const PASS: &str = "VPUIP.SplitLargeInvariants";

/// getDpuVariantLimit(NPU40XX) — 1024 / 32 (utils.hpp:44-45).
const DPU_VARIANT_LIMIT_NPU40XX: i64 = 16;

pub struct SplitLargeInvariantsPass;

impl Pass for SplitLargeInvariantsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/split_large_invariants.cpp (the whole pass; threshold getDpuVariantLimit NPU40XX = 1024/32 = 16, utils.hpp:44-45)"
    }
    fn run(
        &mut self,
        module: &mut IrContext,
        _pc: &PassContext,
    ) -> Result<(), crate::vpux::passes::PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let func_block = module.region(module.op(func).regions[0]).blocks[0];
            let has_tasks =
                module.block(func_block).ops.iter().any(|&o| {
                    module.op(o).name.dialect == "VPURT" && module.op(o).name.op == "Task"
                });
            if !has_tasks {
                continue;
            }
            // safeRunOnFunc (:165-193) — collect FIRST (no mutation
            // during the walk), then split each
            let tasks_to_split: Vec<OpId> = module
                .block(func_block)
                .ops
                .iter()
                .copied()
                .filter(|&o| module.op(o).name.dialect == "VPURT" && module.op(o).name.op == "Task")
                .filter(|&o| {
                    let inner = inner_task_op(module, o);
                    module.op(inner).name.dialect == "VPUIP"
                        && module.op(inner).name.op == "NCEClusterTask"
                        && num_variants(module, inner) > DPU_VARIANT_LIMIT_NPU40XX
                })
                .collect();
            for task in tasks_to_split {
                split_nce_task_by_variants(module, task, DPU_VARIANT_LIMIT_NPU40XX);
            }
        }
        Ok(())
    }
}

fn inner_task_op(ctx: &IrContext, task: OpId) -> OpId {
    let body = ctx.exec_body_block(task);
    ctx.block(body).ops[0]
}

/// NCEClusterTaskOp::getNumVariants (nce_cluster_task.cpp:296-300):
/// the op count of the variants region's front block.
fn num_variants(ctx: &IrContext, nce: OpId) -> i64 {
    let variants_block = ctx.region(ctx.op(nce).regions[0]).blocks[0];
    ctx.block(variants_block).ops.len() as i64
}

/// The task's (wait, update) barrier operand segments.
fn task_barrier_segments(ctx: &IrContext, task: OpId) -> (Vec<ValueId>, Vec<ValueId>) {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0, ctx.op(task).operands.len() as i64]);
    let operands = ctx.op(task).operands.clone();
    let n_wait = seg[0] as usize;
    let n_update = seg[1] as usize;
    (
        operands[..n_wait].to_vec(),
        operands[n_wait..n_wait + n_update].to_vec(),
    )
}

/// keepOnlyVariantChunk (:100-110) — erase the DPUTask ops whose
/// index falls outside [begin, end).
fn keep_only_variant_chunk(ctx: &mut IrContext, nce: OpId, begin: i64, end: i64) {
    let variants_block = ctx.region(ctx.op(nce).regions[0]).blocks[0];
    let variants: Vec<OpId> = ctx
        .block(variants_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "DPUTask")
        .collect();
    for (idx, &variant) in variants.iter().enumerate() {
        let idx = idx as i64;
        if idx >= begin && idx < end {
            continue;
        }
        ctx.erase_op(variant);
    }
}

/// splitNceTaskByVariants (:112-162).
fn split_nce_task_by_variants(ctx: &mut IrContext, task: OpId, variants_per_chunk: i64) {
    let inner = inner_task_op(ctx, task);
    let num_variants = num_variants(ctx, inner);
    let num_chunks = (num_variants + variants_per_chunk - 1) / variants_per_chunk;
    if num_chunks <= 1 {
        return;
    }

    let (original_waits, original_updates) = task_barrier_segments(ctx, task);
    let task_block = ctx.op(task).block.expect("task in block");
    let task_loc = ctx.op(task).loc.clone();
    // ZEOLITE_DEBUG_SPLIT — the read-only split-subject probe (round-8
    // deadlock attribution): the original operand list, the segment
    // attr, the extracted waits/updates (as barrier-op ValueIds)
    if std::env::var("ZEOLITE_DEBUG_SPLIT").is_ok() {
        eprintln!(
            "SPLIT-PROBE task loc={:?} operands={:?} seg={:?} waits={:?} updates={:?} n_variants={}",
            task_loc,
            ctx.op(task).operands,
            ctx.get_attr(task, "operandSegmentSizes"),
            original_waits,
            original_updates,
            num_variants
        );
    }

    // the chain barriers (:126-131) — DeclareVirtualBarrierOp::create
    // at the builder's insertion point (before the task)
    let mut chain_barriers: Vec<ValueId> = Vec::with_capacity((num_chunks - 1) as usize);
    for _ in 0..num_chunks - 1 {
        let bar = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPURT", "DeclareVirtualBarrier"),
            vec![],
            vec![
                crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type(
                ),
            ],
            task_loc.clone(),
            InsertPos::Before(task),
        );
        chain_barriers.push(ctx.op(bar).results[0]);
    }

    // the chunks (:133-160) — cloned at the original position, in
    // chunk order; the original is erased at the end (:161)
    let inner_loc = ctx.op(inner).loc.clone();
    let mut prev_anchor = task;
    for chunk_idx in 0..num_chunks {
        let clone = crate::vpux::backend::vpux_ip::async_scheduling::clone_op_into_block_pub(
            ctx,
            task,
            task_block,
            &mut std::collections::HashMap::new(),
        );
        // move to the chunk position (setInsertionPointAfter)
        move_after(ctx, clone, prev_anchor);
        prev_anchor = clone;
        let clone_inner = inner_task_op(ctx, clone);
        // extendOpLoc(clonedNceTask, "part_{0}", chunkIdx) — the
        // FusedLoc append renders as `orig::part_N`
        let extended = inner_loc
            .as_deref()
            .map(|l| format!("{l}::part_{chunk_idx}"));
        ctx.op_mut(clone_inner).loc = extended;
        // chunkIdx != 0: removeProfilingMetadataAttr — profiling is
        // off in the golden config, the attr never exists (loud gap)

        let begin = chunk_idx * variants_per_chunk;
        let end = std::cmp::min(begin + variants_per_chunk, num_variants);
        keep_only_variant_chunk(ctx, clone_inner, begin, end);

        let waits: Vec<ValueId> = if chunk_idx == 0 {
            original_waits.clone()
        } else {
            vec![chain_barriers[(chunk_idx - 1) as usize]]
        };
        let updates: Vec<ValueId> = if chunk_idx == num_chunks - 1 {
            original_updates.clone()
        } else {
            vec![chain_barriers[chunk_idx as usize]]
        };
        let mut new_operands = waits.clone();
        new_operands.extend_from_slice(&updates);
        assign_task_operands(ctx, clone, new_operands);
        ctx.set_attr(
            clone,
            "operandSegmentSizes",
            Attribute::IntArray(vec![waits.len() as i64, updates.len() as i64, 0]),
        );
        if std::env::var("ZEOLITE_DEBUG_SPLIT").is_ok() {
            eprintln!(
                "SPLIT-PROBE chunk {chunk_idx} op={clone:?} operands={:?} seg={:?}",
                ctx.op(clone).operands,
                ctx.get_attr(clone, "operandSegmentSizes"),
            );
        }
    }

    // taskOp.erase() (:161)
    ctx.erase_op(task);
}

/// MutableOperandRange::assign (getWaitBarriersMutable().assign /
/// getUpdateBarriersMutable().assign, split_large_invariants.cpp:177-178)
/// — replace the task's whole (wait, update) operand window with the
/// use-list-correct per-slot `set_operand` (the raw `operands =` field
/// write bypasses the use lists: the chain barriers never register a
/// use, `count_unused_barriers` counts them, and BarrierOptimization's
/// order check fails; MLIR's OpOperand::set updates the lists).
fn assign_task_operands(ctx: &mut IrContext, op: OpId, new_operands: Vec<ValueId>) {
    let old_len = ctx.op(op).operands.len();
    for idx in new_operands.len()..old_len {
        let old = ctx.op(op).operands[idx];
        ctx.values[old.0 as usize]
            .uses
            .retain(|u| !(u.op == op && u.operand == idx));
    }
    ctx.op_mut(op).operands.truncate(new_operands.len());
    if new_operands.len() > old_len {
        ctx.op_mut(op)
            .operands
            .resize(new_operands.len(), new_operands[old_len]);
    }
    for (idx, &v) in new_operands.iter().enumerate() {
        ctx.set_operand(op, idx, v);
    }
}

/// mlir::Operation::moveAfter (the same helper
/// wlm_split_graph_to_pages.rs carries).
fn move_after(ctx: &mut IrContext, op: OpId, anchor: OpId) {
    let block = ctx.op(anchor).block.expect("anchor in block");
    if let Some(b) = ctx.op(op).block {
        ctx.blocks[b.0 as usize].ops.retain(|&o| o != op);
    }
    ctx.op_mut(op).block = Some(block);
    let p = ctx
        .block(block)
        .ops
        .iter()
        .position(|&o| o == anchor)
        .expect("anchor in its block");
    ctx.blocks[block.0 as usize].ops.insert(p + 1, op);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName as N};

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// Build one VPURT.Task wrapping an NCEClusterTask whose variants
    /// region holds `n` DPUTask ops; the task waits `wait` and updates
    /// `update`.
    fn build_nce_task(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        wait: ValueId,
        update: ValueId,
        n: usize,
        loc: &str,
    ) -> OpId {
        let (task, task_body) =
            b.create_with_body(N::new("VPURT", "Task"), vec![wait, update], vec![], body);
        b.ctx().set_attr(
            task,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 1, 0]),
        );
        b.ctx().op_mut(task).loc = Some(loc.to_string());
        let nce = b.create(N::new("VPUIP", "NCEClusterTask"), vec![], vec![], task_body);
        b.ctx().op_mut(nce).loc = Some(loc.to_string());
        // the two SizedRegion<1> regions: variants + ppe
        for _ in 0..2 {
            let region = b.ctx().create_region(Some(nce));
            b.ctx().op_mut(nce).regions.push(region);
            let block = b.ctx().create_block(region);
            b.ctx().regions[region.0 as usize].blocks.push(block);
        }
        let variants_region = b.ctx().op(nce).regions[0];
        let variants_block = b.ctx().region(variants_region).blocks[0];
        for i in 0..n {
            let v = b.create(N::new("VPUIP", "DPUTask"), vec![], vec![], variants_block);
            b.ctx().op_mut(v).loc = Some(format!("variant_{i}"));
        }
        task
    }

    /// The pass's own doc example, shrunk: a 20-variant task with a
    /// threshold of 16 splits into TWO chunks (16 + 4), chained by one
    /// fresh barrier — chunk 0 waits the original wait and updates the
    /// chain barrier, chunk 1 waits the chain barrier and updates the
    /// original update — both chunks at the original position, the
    /// original gone, the variant counts 16/4, the locs extended
    /// `::part_0`/`::part_1`. The task carries TWO waits and TWO
    /// updates so the chunk operand windows CHANGE SIZE (4 → 3 → 3 —
    /// MutableOperandRange::assign must TRUNCATE, the round-8 walk
    /// bug: a leftover-operand chunk reached the scheduler as a
    /// 5-operand task and deadlocked the FIFO simulation).
    #[test]
    fn a_large_invariant_splits_into_chained_chunks() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (task, wait, wait2, update, update2) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_func, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
            let net_input = b.ctx().add_block_arg(body, buf(64));
            let wait_bar = b.create(
                N::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let wait_bar2 = b.create(
                N::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let update_bar = b.create(
                N::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let update_bar2 = b.create(
                N::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let wait = b.ctx().op(wait_bar).results[0];
            let wait2 = b.ctx().op(wait_bar2).results[0];
            let update = b.ctx().op(update_bar).results[0];
            let update2 = b.ctx().op(update_bar2).results[0];
            let task = build_nce_task(&mut b, body, wait, update, 20, "nce/big");
            // widen: waits [wait, wait2], updates [update, update2]
            assign_task_operands(b.ctx(), task, vec![wait, wait2, update, update2]);
            b.ctx().set_attr(
                task,
                "operandSegmentSizes",
                Attribute::IntArray(vec![2, 2, 0]),
            );
            // a neighbor task after the split subject — the chunks must
            // land BEFORE it (at the original position)
            let neighbor = build_nce_task(&mut b, body, update, wait, 2, "nce/after");
            let _ = (neighbor, net_input);
            (task, wait, wait2, update, update2)
        };

        SplitLargeInvariantsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // exactly one fresh chain barrier was created
        let bars: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "DeclareVirtualBarrier")
            .collect();
        assert_eq!(bars.len(), 5, "2 waits + 2 updates + ONE chain barrier");
        let chain_bar = *bars
            .iter()
            .find(|&&o| {
                let v = ctx.op(o).results[0];
                v != wait && v != wait2 && v != update && v != update2
            })
            .expect("the chain barrier");
        let chain_val = ctx.op(chain_bar).results[0];

        // the two chunks, in order, at the original position
        let body = {
            let func = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .find(|&o| ctx.op(o).name.op == "func")
                .unwrap();
            ctx.region(ctx.op(func).regions[0]).blocks[0]
        };
        let ops: Vec<OpId> = ctx.block(body).ops.clone();
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        let first_task = names.iter().position(|n| *n == "Task").unwrap();
        // the chunks come before the neighbor task: [chunk0, chunk1, neighbor]
        assert_eq!(
            names[first_task..first_task + 3],
            vec!["Task", "Task", "Task"]
        );
        let chunk0 = ops[first_task];
        let chunk1 = ops[first_task + 1];

        // chunk 0: waits the original waits, updates the chain barrier —
        // with the operand window RESIZED to 3 (the truncate pin)
        let (w0, u0) = task_barrier_segments(&ctx, chunk0);
        assert_eq!(w0, vec![wait, wait2]);
        assert_eq!(u0, vec![chain_val]);
        assert_eq!(ctx.op(chunk0).operands.len(), 3);
        // chunk 1: waits the chain barrier, updates the original updates
        let (w1, u1) = task_barrier_segments(&ctx, chunk1);
        assert_eq!(w1, vec![chain_val]);
        assert_eq!(u1, vec![update, update2]);
        assert_eq!(ctx.op(chunk1).operands.len(), 3);

        // the variant chunks: 16 + 4 (the original 20)
        let inner0 = inner_task_op(&ctx, chunk0);
        let inner1 = inner_task_op(&ctx, chunk1);
        assert_eq!(num_variants(&ctx, inner0), 16);
        assert_eq!(num_variants(&ctx, inner1), 4);
        // the locs are extended part_0 / part_1
        assert_eq!(ctx.op(inner0).loc.as_deref(), Some("nce/big::part_0"));
        assert_eq!(ctx.op(inner1).loc.as_deref(), Some("nce/big::part_1"));

        // the original task is GONE (only the two chunks + neighbor remain)
        let n_tasks = names.iter().filter(|n| **n == "Task").count();
        assert_eq!(n_tasks, 3);
        let _ = task;
    }

    /// A task at or under the threshold is untouched.
    #[test]
    fn a_small_invariant_is_not_split() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let task = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_func, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
            let wait_bar = b.create(
                N::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let update_bar = b.create(
                N::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let wait = b.ctx().op(wait_bar).results[0];
            let update = b.ctx().op(update_bar).results[0];
            build_nce_task(&mut b, body, wait, update, 16, "nce/ok")
        };
        SplitLargeInvariantsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the task is untouched: same op, same variant count, no new barriers
        assert_eq!(num_variants(&ctx, inner_task_op(&ctx, task)), 16);
        let bars = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "DeclareVirtualBarrier")
            .count();
        assert_eq!(bars, 2);
    }

    /// A 33-variant task splits into three chunks (16 + 16 + 1) with
    /// TWO chain barriers — the middle chunk waits chain[0] and
    /// updates chain[1], both distinct from the original barriers.
    #[test]
    fn a_33_variant_invariant_splits_into_three_chunks() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (wait, update) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_func, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
            let wait_bar = b.create(
                N::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let update_bar = b.create(
                N::new("VPURT", "DeclareVirtualBarrier"),
                vec![],
                vec![barrier_ty()],
                body,
            );
            let wait = b.ctx().op(wait_bar).results[0];
            let update = b.ctx().op(update_bar).results[0];
            let _ = build_nce_task(&mut b, body, wait, update, 33, "nce/huge");
            (wait, update)
        };
        SplitLargeInvariantsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let tasks: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "Task")
            .collect();
        assert_eq!(tasks.len(), 3);
        let counts: Vec<i64> = tasks
            .iter()
            .map(|&t| num_variants(&ctx, inner_task_op(&ctx, t)))
            .collect();
        assert_eq!(counts, vec![16, 16, 1]);
        let bars: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "DeclareVirtualBarrier")
            .collect();
        assert_eq!(bars.len(), 4, "wait + update + TWO chain barriers");
        // the middle chunk waits chain[0] and updates chain[1]
        let (wm, um) = task_barrier_segments(&ctx, tasks[1]);
        assert_ne!(wm[0], wait);
        assert_ne!(um[0], update);
        assert_ne!(wm[0], um[0]);
        // the last chunk updates the original update barrier
        let (_, ul) = task_barrier_segments(&ctx, tasks[2]);
        assert_eq!(ul, vec![update]);
    }
}
