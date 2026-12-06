//! VPUIP.BatchMatMulToMatMul — dialect/VPUIP/transforms/passes/
//! batch_matmul_to_matmul.cpp (392 l), 1:1.
//!
//! THE PASS (`BatchMatMulToMatMul::safeRunOnFunc` :296-375): every
//! `VPURT.Task` whose inner `VPUIP.NCEClusterTask` has a **5-d output**
//! (the SDPA batch-matmul form — `DimsGroups5D::Act`, G outermost) is
//! unrolled into ONE TASK PER GROUP (`unrollBatchMatMul` :185-283):
//! each group's task is a clone of the original with every group-
//! strided buffer operand replaced by a 4-d `VPURT.DeclareBuffer`
//! slice (`BufferSlicer` :147-180 — the producer clone at
//! `byteOffset + step × pos`, `pos = batchSize − idx − 1` so the
//! insert-after-original order lands group 0 first), the output type
//! re-derived in 4-d (`typeTo4D` :59-143 — drop G, shift the
//! permutation, keep strides/mem space), and the shared G=1 tables
//! (scale/bias/zero-point, the legacy weight table when its filter G
//! is 1) sliced once at step 0 and reused. The original task is
//! erased after the loop (`deadTasks`).
//!
//! MILE-42: this pass was a LOUD-skipped GAP with a WRONG no-op proof
//! ("no BatchMatMul layer or builtin_BatchMatMul kernel") — the pass
//! roots on 5-d NCE task OUTPUTS, not on BatchMatMul ops: the
//! DeepSeek genai entry carries 56 of them (2 per layer, the SDPA
//! `[2,1,1152,3,2]`/`[2,1,128,3,2]` batch matmuls), and the
//! reference's unroll of those 56 tasks is the WHOLE
//! `task.dpu.invariant` −19712 / `task.dpu.variant` −12544 blob
//! divergence (56 × 352/224 — one DPU invariant/variant per
//! unrolled task; pinned by the reference's own tree dumps:
//! 5619 NCE tasks before, 5675 after).

use crate::vpux::ir::types::{Dim, DimsOrder, NdType, Strides};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};
use std::collections::HashMap;

const PASS: &str = "VPUIP.BatchMatMulToMatMul";

/// (dialect, op) equality against a static pair.
fn named(ctx: &IrContext, id: OpId, dialect: &str, opname: &str) -> bool {
    let n = &ctx.op(id).name;
    n.dialect == dialect && n.op == opname
}

/// The 26-slot operand frame of NCEClusterTask (the TaskOperands
/// order in lower_vpu2_vpuip/nce_cluster_task.rs — createNCEClusterTask
/// :259-262): the flat operand walk of `operandSegmentSizes`.
fn slot_operand(ctx: &IrContext, op: OpId, slot: usize) -> Option<ValueId> {
    let operands = ctx.op(op).operands.clone();
    let seg = ctx
        .get_attr(op, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == slot {
            return if sz == 1 {
                operands.get(idx).copied()
            } else {
                None
            };
        }
        idx += sz as usize;
    }
    None
}

/// The variadic slot's values (the ITI buffers, slot 19).
fn slot_variadic(ctx: &IrContext, op: OpId, slot: usize) -> Vec<ValueId> {
    let operands = ctx.op(op).operands.clone();
    let seg = ctx
        .get_attr(op, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == slot {
            return operands[idx..idx + sz as usize].to_vec();
        }
        idx += sz as usize;
    }
    Vec::new()
}

/// NDTypeInterface::getTotalAllocSize (bits): the compact product, or
/// the explicit-strides extent sum((dim−1)×stride) + elem.
fn total_alloc_bits(ty: &NdType) -> i64 {
    let elem = ty.elem_type.bit_width() as i64;
    match &ty.strides {
        None => ty.shape.0.iter().product::<i64>() * elem,
        Some(s) => {
            ty.shape
                .0
                .iter()
                .zip(s.iter())
                .map(|(&d, &st)| (d - 1) * st)
                .sum::<i64>()
                + elem
        }
    }
}

/// getStep (:181-185) — the per-group byte step of a group-strided
/// 5-d buffer.
fn step_of(ty: &NdType) -> i64 {
    let batch = ty.shape.0[0];
    total_alloc_bits(ty) / batch / 8
}

/// typeTo4D (:59-143) — drop the outermost G dim, shift the
/// permutation ([d0,d1,d2,d3,d4] → [d0,d2,d3,d1] form), keep the
/// element type / mem space; the per-axis quant axis shifts down by
/// one (not reachable on this corpus — the LLM's 5-d tasks are f16).
fn type_to_4d(ty: &NdType) -> NdType {
    let perm = ty.order.to_permutation();
    debug_assert_eq!(perm[0].0, 0, "Groups must be the outermost dimension");
    let new_perm: Vec<Dim> = perm[1..].iter().map(|d| Dim(d.0 - 1)).collect();
    let mut out = ty.clone();
    out.shape.0 = ty.shape.0[1..].to_vec();
    out.order = DimsOrder::from_permutation(&new_perm).expect("the shifted permutation");
    if let Some(s) = &ty.strides {
        out.strides = Some(s[1..].to_vec());
    }
    out
}

/// BufferSlicer (:147-180) — one 4-d DeclareBuffer slice per
/// (producer, step), deduplicated.
struct BufferSlicer<'a> {
    ctx: &'a mut IrContext,
    slices: HashMap<(OpId, i64), OpId>,
}

impl<'a> BufferSlicer<'a> {
    fn get_or_create(&mut self, val: ValueId, step: i64) -> Option<OpId> {
        let producer = self.ctx.defining_op(val)?;
        if !named(self.ctx, producer, "VPURT", "DeclareBuffer") {
            // MemRef producer must be a VPURT.DeclareBufferOp
            return None;
        }
        if let Some(&o) = self.slices.get(&(producer, step)) {
            return Some(o);
        }
        let (ty, offset, attrs, loc) = {
            let d = self.ctx.op(producer);
            (
                self.ctx.value(d.results[0]).ty.clone(),
                self.ctx
                    .get_attr(producer, "byte_offset")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0),
                d.attrs.clone(),
                d.loc.clone(),
            )
        };
        let slice_ty = type_to_4d(&ty);
        let new = create_op_at(
            self.ctx,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![slice_ty],
            loc,
            InsertPos::After(producer),
        );
        for (k, v) in attrs {
            self.ctx.set_attr(new, &k, v);
        }
        self.ctx.set_attr(
            new,
            "byte_offset",
            Attribute::Int {
                value: offset + step,
                width: 64,
            },
        );
        self.slices.insert((producer, step), new);
        Some(new)
    }
}

/// The task's inner op (the body's first op).
fn inner_of(ctx: &IrContext, task: OpId) -> OpId {
    let body = ctx.exec_body_block(task);
    ctx.block(body).ops[0]
}

pub struct BatchMatMulToMatMulPass;

impl Pass for BatchMatMulToMatMulPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/batch_matmul_to_matmul.cpp"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // THE ORDER PRECONDITION (the reference's own pipeline): this
        // pass runs at NPU40XX VPUIP pipelines.cpp:166, AFTER
        // ConvertViewOpsToDeclarations (:154) — in the reference's
        // world every view op is already a VPURT.DeclareBuffer, so the
        // unrolled task's original result is DEAD (consumers reference
        // the buffers) and `deadTasks->erase()` is legal. OUR walk has
        // not translated the view→declaration world yet (a recorded
        // loud gap): view ops still consume the 5-d task results, and
        // erasing the original would dangle them. DECLINE — loudly,
        // per task — until that world lands; the pass is armed and
        // correct for the declaration-based graph (its unit tests).
        let view_world_pending = ctx.walk_block(ctx.module_block()).into_iter().any(|o| {
            let n = &ctx.op(o).name;
            n.dialect == "VPUIP" && matches!(n.op.as_str(), "View" | "GenericReshape" | "ShapeCast")
        });
        // is5DTask (:303-311) — collected up front, the IR mutates in
        // the loop
        let candidates: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&t| {
                named(ctx, t, "VPURT", "Task") && {
                    let inner = inner_of(ctx, t);
                    if !named(ctx, inner, "VPUIP", "NCEClusterTask") {
                        return false;
                    }
                    let out = ctx.op(inner).results[0];
                    ctx.value(out).ty.shape.0.len() == 5
                }
            })
            .collect();
        if candidates.is_empty() {
            return Ok(());
        }
        if view_world_pending {
            eprintln!(
                "vpux-dsie: BatchMatMulToMatMul: DECLINED — {}/{} 5-d NCE tasks would unroll, but the \
                 view→declaration world (ConvertViewOpsToDeclarations, BT54) is not translated yet: \
                 view ops still consume the task results (the erase would dangle them)",
                candidates.len(),
                candidates.len()
            );
            return Ok(());
        }
        if std::env::var("ZEOLITE_DEBUG_BMM").is_ok() {
            for &task in candidates.iter().take(2) {
                let inner = inner_of(ctx, task);
                let seg = ctx
                    .get_attr(inner, "operandSegmentSizes")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                eprintln!(
                    "bmm: orig task {:?} seg {:?} loc {:?}",
                    task,
                    seg,
                    ctx.op(inner).loc
                );
            }
        }
        for task in candidates {
            let inner = inner_of(ctx, task);
            let out_val = ctx.op(inner).results[0];
            let orig_ty = ctx.value(out_val).ty.clone();
            let batch_size = orig_ty.shape.0[0];
            // the group-strided steps of every sliced operand class
            // (:190-193, :211-218)
            let step_of_val =
                |v: Option<ValueId>| -> Option<i64> { v.map(|v| step_of(&ctx.value(v).ty)) };
            let input = slot_operand(ctx, inner, 0);
            let weights = slot_operand(ctx, inner, 3);
            let weight_table = slot_operand(ctx, inner, 5);
            let scale_table = slot_operand(ctx, inner, 8);
            let bias_table = slot_operand(ctx, inner, 9);
            let zero_point_table = slot_operand(ctx, inner, 11);
            let parent_input = slot_operand(ctx, inner, 14);
            let parent_output = slot_operand(ctx, inner, 17);
            let output_buff = slot_operand(ctx, inner, 20);
            let iti_buffs = slot_variadic(ctx, inner, 19);
            let input_step = step_of_val(input).unwrap_or(0);
            let weights_step = step_of_val(weights).unwrap_or(0);
            let weight_table_step = step_of_val(weight_table).unwrap_or(0);
            let parent_input_step = step_of_val(parent_input).unwrap_or(0);
            let parent_output_step = step_of_val(parent_output).unwrap_or(0);
            let output_step = step_of_val(output_buff).unwrap_or(0);
            let iti_steps: Vec<i64> = iti_buffs
                .iter()
                .map(|&v| step_of(&ctx.value(v).ty))
                .collect();
            // the shared G=1 tables (:196-210) — sliced once at step 0
            // and reused across all groups; the legacy weight table is
            // shared when its FILTER G dim is 1 (:213-218)
            let is_shared_weight_table = weight_table
                .map(|v| ctx.value(v).ty.shape.0.first().copied() == Some(1))
                .unwrap_or(false);
            let mut slicer = BufferSlicer {
                ctx,
                slices: HashMap::new(),
            };
            let shared_scale = match scale_table {
                Some(v) => slicer.get_or_create(v, 0),
                None => None,
            };
            let shared_bias = match bias_table {
                Some(v) => slicer.get_or_create(v, 0),
                None => None,
            };
            let shared_zero_point = match zero_point_table {
                Some(v) => slicer.get_or_create(v, 0),
                None => None,
            };
            let shared_weight_table = if is_shared_weight_table {
                weight_table.and_then(|v| slicer.get_or_create(v, 0))
            } else {
                None
            };
            // unrollBatchMatMul (:219-283) — one task per group,
            // inserted after the original with pos running BACKWARD so
            // the final body order is group 0..batchSize-1
            let (task_waits, task_updates) = {
                let d = slicer.ctx.op(task);
                let seg = slicer
                    .ctx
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
            let task_attrs = slicer.ctx.op(task).attrs.clone();
            let task_loc = slicer.ctx.op(task).loc.clone();
            let inner_attrs = slicer.ctx.op(inner).attrs.clone();
            let inner_loc = slicer.ctx.op(inner).loc.clone();
            let out_ty_4d = type_to_4d(&orig_ty);
            for idx in 0..batch_size {
                // Reverse the order of operations (:229)
                let pos = batch_size - idx - 1;
                let map_val =
                    |slicer: &mut BufferSlicer, v: Option<ValueId>, step: i64| -> Option<ValueId> {
                        v.and_then(|v| slicer.get_or_create(v, step))
                            .map(|p| slicer.ctx.op(p).results[0])
                    };
                let new_input = map_val(&mut slicer, input, input_step * pos);
                let new_weights = map_val(&mut slicer, weights, weights_step * pos);
                let new_weight_table = if is_shared_weight_table {
                    shared_weight_table.map(|p| slicer.ctx.op(p).results[0])
                } else {
                    map_val(&mut slicer, weight_table, weight_table_step * pos)
                };
                let new_scale = shared_scale.map(|p| slicer.ctx.op(p).results[0]);
                let new_bias = shared_bias.map(|p| slicer.ctx.op(p).results[0]);
                let new_zero_point = shared_zero_point.map(|p| slicer.ctx.op(p).results[0]);
                let new_parent_input = map_val(&mut slicer, parent_input, parent_input_step * pos);
                let new_parent_output =
                    map_val(&mut slicer, parent_output, parent_output_step * pos);
                let new_output_buff = map_val(&mut slicer, output_buff, output_step * pos);
                let mut new_itis = Vec::new();
                for (i, &v) in iti_buffs.iter().enumerate() {
                    new_itis.push(map_val(&mut slicer, Some(v), iti_steps[i] * pos));
                }
                // builder.clone(*vpurtTask) — the barrier frame and the
                // attrs carried verbatim
                let new_task = create_op_at(
                    slicer.ctx,
                    OpName::new("VPURT", "Task"),
                    [task_waits.clone(), task_updates.clone()].concat(),
                    vec![],
                    task_loc.clone(),
                    InsertPos::After(task),
                );
                for (k, v) in task_attrs.clone() {
                    slicer.ctx.set_attr(new_task, &k, v);
                }
                // builder.clone(*innerTask, mapper) — the mapped
                // operand frame, the 4-d output type
                let frame_slots: [Option<ValueId>; 26] = {
                    let mut f: [Option<ValueId>; 26] = std::array::from_fn(|_| None);
                    f[0] = new_input;
                    f[3] = new_weights;
                    f[5] = new_weight_table;
                    f[8] = new_scale;
                    f[9] = new_bias;
                    f[11] = new_zero_point;
                    f[14] = new_parent_input;
                    f[17] = new_parent_output;
                    f[19] = None; // the ITI variadic handled below
                    f[20] = new_output_buff;
                    f
                };
                let mut ops: Vec<ValueId> = Vec::new();
                // the original frame's ITI count + slot count ride the
                // original seg
                let orig_seg = slicer
                    .ctx
                    .get_attr(inner, "operandSegmentSizes")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                let mut seg: Vec<i64> = Vec::new();
                for (slot, v) in frame_slots.iter().enumerate() {
                    if slot == 19 {
                        // the ITI variadic's size is set below from the
                        // ORIGINAL frame (MILE-43 fix: the entry is
                        // ALWAYS pushed — a skipped push left the seg
                        // one entry short and shifted every later slot
                        // past 19, dropping the emitter's output_buff
                        // at slot 20)
                        seg.push(0);
                        continue;
                    }
                    match v {
                        Some(v) => {
                            ops.push(*v);
                            seg.push(1);
                        }
                        None => seg.push(0),
                    }
                }
                // the original frame's slot count rides the original
                // seg (the 26-slot ODS frame + the trailing slots the
                // original carries — all zero on this corpus)
                while seg.len() < orig_seg.len() {
                    seg.push(0);
                }
                let n_iti = orig_seg.get(19).copied().unwrap_or(0);
                if n_iti > 0 {
                    // insert the ITI group at slot 19 (after slot 18)
                    let at = seg[..19].iter().sum::<i64>() as usize;
                    for v in new_itis.iter().flatten() {
                        ops.insert(at, *v);
                    }
                    seg[19] = n_iti;
                }
                let new_inner = create_op_at(
                    slicer.ctx,
                    OpName::new("VPUIP", "NCEClusterTask"),
                    ops,
                    vec![out_ty_4d.clone()],
                    inner_loc.clone(),
                    InsertPos::After(new_task),
                );
                for (k, v) in inner_attrs.clone() {
                    if k == "operandSegmentSizes" {
                        continue;
                    }
                    slicer.ctx.set_attr(new_inner, &k, v);
                }
                slicer
                    .ctx
                    .set_attr(new_inner, "operandSegmentSizes", Attribute::IntArray(seg));
                // the two SizedRegion<1> regions (variants + ppe) —
                // the DPUTask/PPETask ops cloned verbatim (the mapper
                // touches no region operand)
                for &src_region in slicer.ctx.op(inner).regions.clone().iter() {
                    let region = slicer.ctx.create_region(Some(new_inner));
                    slicer.ctx.op_mut(new_inner).regions.push(region);
                    for &src_block in slicer.ctx.region(src_region).blocks.clone().iter() {
                        let block = slicer.ctx.create_block(region);
                        slicer.ctx.regions[region.0 as usize].blocks.push(block);
                        for &sub in slicer.ctx.block(src_block).ops.clone().iter() {
                            let (name, attrs, loc) = {
                                let d = slicer.ctx.op(sub);
                                (d.name.clone(), d.attrs.clone(), d.loc.clone())
                            };
                            let new_sub = create_op_at(
                                slicer.ctx,
                                name,
                                vec![],
                                vec![],
                                loc,
                                InsertPos::BlockEnd(block),
                            );
                            for (k, v) in attrs {
                                slicer.ctx.set_attr(new_sub, &k, v);
                            }
                        }
                    }
                }
                // move the new inner into its task's body
                if let Some(b) = slicer.ctx.op(new_inner).block {
                    slicer.ctx.blocks[b.0 as usize]
                        .ops
                        .retain(|&x| x != new_inner);
                }
                let task_region = slicer.ctx.create_region(Some(new_task));
                slicer.ctx.op_mut(new_task).regions.push(task_region);
                let task_block = slicer.ctx.create_block(task_region);
                slicer.ctx.regions[task_region.0 as usize]
                    .blocks
                    .push(task_block);
                slicer.ctx.ops[new_inner.0 as usize].block = Some(task_block);
                slicer.ctx.blocks[task_block.0 as usize].ops.push(new_inner);
            }
            // deadTasks (:353-356) — the original 5-d task goes; its
            // result is dead (the buffer model: consumers reference the
            // DeclareBuffers, not the task result)
            let inner = inner_of(ctx, task);
            let users = ctx.users(ctx.op(inner).results[0]);
            if !users.is_empty() {
                let names: Vec<String> = users
                    .iter()
                    .take(6)
                    .map(|&u| {
                        let d = ctx.op(u);
                        format!("{}@{:?}", d.name.op, d.loc)
                    })
                    .collect();
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "the original 5-d NCE task's result still has users: {}",
                        names.join(", ")
                    ),
                });
            }
            ctx.erase_op(task);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape, Strides};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::CMX_NN)
    }

    fn barrier(ctx: &mut IrContext, block: crate::vpux::ir::BlockId, name: &str) -> ValueId {
        crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPURT", "DeclareVirtualBarrier"),
            vec![],
            vec![
                crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type(
                ),
            ],
            Some(name.to_string()),
            InsertPos::BlockEnd(block),
        );
        ctx.op(*ctx
            .block(block)
            .ops
            .last()
            .expect("the barrier op just created"))
            .results[0]
    }

    fn declare_buffer(ctx: &mut IrContext, ty: NdType, off: i64, loc: &str) -> OpId {
        let b = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![ty],
            Some(loc.to_string()),
            InsertPos::BlockEnd(ctx.module_block()),
        );
        ctx.set_attr(b, "section", Attribute::Str("CMX_NN".into()));
        ctx.set_attr(
            b,
            "byte_offset",
            Attribute::Int {
                value: off,
                width: 64,
            },
        );
        b
    }

    /// A 2-group 5-d NCE task unrolls into two 4-d tasks with the
    /// per-group buffer slices at offset +0 / +step, group 0 first in
    /// body order, the original erased.
    #[test]
    fn two_group_task_unrolls() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let func = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("func", "func"),
            vec![],
            vec![],
            None,
            InsertPos::BlockEnd(mb),
        );
        let region = ctx.create_region(Some(func));
        ctx.op_mut(func).regions.push(region);
        let body = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(body);
        let bar0 = barrier(&mut ctx, body, "b0");
        let bar1 = barrier(&mut ctx, body, "b1");
        // the group-strided buffers: [2,1,4,1,2] f16 = 16 B per group
        let ty5 = f16(vec![2, 1, 4, 1, 2], DimsOrder::from_num_dims(5));
        let inb = declare_buffer(&mut ctx, ty5.clone(), 0x100, "in");
        let wtb = declare_buffer(&mut ctx, ty5.clone(), 0x200, "wt");
        let outb = declare_buffer(&mut ctx, ty5.clone(), 0x300, "out");
        let task = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPURT", "Task"),
            vec![bar0, bar1],
            vec![],
            Some("t".into()),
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
        let inval = ctx.op(inb).results[0];
        let wtval = ctx.op(wtb).results[0];
        let outval = ctx.op(outb).results[0];
        let inner = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "NCEClusterTask"),
            vec![inval, wtval, inval, outval, outval],
            vec![ty5],
            Some("t".into()),
            InsertPos::BlockEnd(task_block),
        );
        ctx.set_attr(
            inner,
            "operandSegmentSizes",
            Attribute::IntArray(vec![
                1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0,
            ]),
        );
        ctx.set_attr(
            inner,
            "nce_task_type",
            Attribute::Int {
                value: 1,
                width: 64,
            },
        );
        // one DPUTask in the variants region
        let vregion = ctx.create_region(Some(inner));
        ctx.op_mut(inner).regions.push(vregion);
        let vblock = ctx.create_block(vregion);
        ctx.regions[vregion.0 as usize].blocks.push(vblock);
        let dpu = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "DPUTask"),
            vec![],
            vec![],
            None,
            InsertPos::BlockEnd(vblock),
        );
        ctx.set_attr(dpu, "workload_in_end", Attribute::IntArray(vec![1, 0, 3]));

        BatchMatMulToMatMulPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // two 4-d tasks, group 0 first, same barriers, one DPUTask each
        let tasks: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&t| named(&ctx, t, "VPURT", "Task"))
            .collect();
        assert_eq!(tasks.len(), 2);
        let offs: Vec<i64> = tasks
            .iter()
            .map(|&t| {
                let i = inner_of(&ctx, t);
                let v = ctx.op(i).operands[0];
                let def = ctx.defining_op(v).unwrap();
                ctx.get_attr(def, "byte_offset")
                    .and_then(|a| a.as_int())
                    .unwrap()
            })
            .collect();
        // 16 B per group: group 0 at 0x100, group 1 at 0x110
        assert_eq!(offs, vec![0x100, 0x110]);
        for &t in &tasks {
            let d = ctx.op(t);
            assert_eq!(d.operands, vec![bar0, bar1]);
            let i = inner_of(&ctx, t);
            let out_ty = ctx.value(ctx.op(i).results[0]).ty.clone();
            assert_eq!(out_ty.shape.0, vec![1, 4, 1, 2]);
            assert_eq!(
                ctx.get_attr(i, "nce_task_type")
                    .and_then(|a| a.as_int())
                    .unwrap(),
                1
            );
            // the variants region carried over
            let vr = ctx.op(i).regions[0];
            assert_eq!(ctx.region(vr).blocks.len(), 1);
            let vb = ctx.region(vr).blocks[0];
            assert_eq!(ctx.block(vb).ops.len(), 1);
        }
    }

    /// A 4-d task is untouched.
    #[test]
    fn four_d_task_untouched() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let func = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("func", "func"),
            vec![],
            vec![],
            None,
            InsertPos::BlockEnd(mb),
        );
        let region = ctx.create_region(Some(func));
        ctx.op_mut(func).regions.push(region);
        let body = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(body);
        let ty4 = f16(vec![1, 4, 1, 2], DimsOrder::from_num_dims(4));
        let inb = declare_buffer(&mut ctx, ty4.clone(), 0, "in");
        let task = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPURT", "Task"),
            vec![],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(
            task,
            "operandSegmentSizes",
            Attribute::IntArray(vec![0, 0, 0]),
        );
        let task_region = ctx.create_region(Some(task));
        ctx.op_mut(task).regions.push(task_region);
        let task_block = ctx.create_block(task_region);
        ctx.regions[task_region.0 as usize].blocks.push(task_block);
        let inval = ctx.op(inb).results[0];
        let inner = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "NCEClusterTask"),
            vec![inval, inval],
            vec![ty4],
            None,
            InsertPos::BlockEnd(task_block),
        );
        ctx.set_attr(
            inner,
            "operandSegmentSizes",
            Attribute::IntArray(vec![
                1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0,
            ]),
        );
        let before = ctx.walk_block(ctx.module_block()).len();
        BatchMatMulToMatMulPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(ctx.module_block()).len(), before);
    }

    /// step_of: the compact product / batch; the explicit-strides form.
    #[test]
    fn step_math() {
        let ty = f16(vec![2, 1, 4, 1, 2], DimsOrder::from_num_dims(5));
        assert_eq!(step_of(&ty), 16);
        let mut s = ty.clone();
        // the compact f16 strides of [2,1,4,1,2] in bits
        s.strides = Some(vec![128, 128, 32, 32, 16]);
        assert_eq!(step_of(&s), 16);
        assert_eq!(type_to_4d(&ty).shape.0, vec![1, 4, 1, 2]);
        let p4 = type_to_4d(&ty).order.to_permutation();
        assert_eq!(p4.iter().map(|d| d.0).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
    }
}
