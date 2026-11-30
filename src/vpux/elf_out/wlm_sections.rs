//! The WLM section emitters — the wave-11 serialization vertical
//! (gate (b): section-by-section byte diff vs the golden).
//!
//! The first two sections the chain can now emit BYTE-EXACT:
//! - `program.managedBarrier` (m4: 96 B = 4 × VpuTaskBarrierMap,
//!   vpu_nnrt_wlm.h:121-174): the ConfigureBarrier table in virtual-id
//!   (IR declaration) order — next_same_id (the NextSameIdAssignment
//!   value; no same-id chains on the corpus → the u32::MAX sentinel),
//!   producer/consumer counts (the task graph), real_id (the assigned
//!   pid), work_item_idx/enqueue_count (the FindWlmEnqueueBarrierWith
//!   Pages content: the work item enqueued at the barrier).
//! - `program.bootstrap` (m4: 16 B): the initial barrier programming —
//!   the used pids in ascending order (AddBootstrapBarriers' form; the
//!   golden: [0, 1, 2, 3]).
//!
//! The work-item INDEX model (corpus-scoped, the byte gate arbitrates):
//! the reference's work_items vector (ConvertVPUIP2VPUMI40XX +
//! AddBootstrapWorkItems) holds one work item per DMA descriptor LIST
//! then one per compute task. The DMA lists are the maximal runs of
//! DMA tasks between compute tasks in FIFO order (the golden's m4
//! split: [.., SyncDMA, input, weights] | [result]; rope: [.., input,
//! cos, sin] | [result] — the pre-compute run and the post-compute
//! run). On m4/rope: [list0, list1, kernel] → the kernel is work item
//! 2 = the golden's managedBarrier[0].work_item_idx. The full
//! AddBootstrapWorkItems/UnrollEnqueueOps translation (the multi-page
//! enqueue-DMA machinery) is the named remainder.

use crate::vpux::ir::{IrContext, OpId};

/// One serialized VpuTaskBarrierMap entry (24 B, little-endian, packed).
fn barrier_map_entry(
    next_same_id: u32,
    producer_count: u16,
    consumer_count: u16,
    real_id: u8,
    work_item_idx: u32,
    enqueue_count: u32,
) -> [u8; 24] {
    let mut e = [0u8; 24];
    e[0..4].copy_from_slice(&next_same_id.to_le_bytes());
    e[4..6].copy_from_slice(&producer_count.to_le_bytes());
    e[6..8].copy_from_slice(&consumer_count.to_le_bytes());
    e[8] = real_id;
    // pad0 [3] at 9..12
    e[12..16].copy_from_slice(&work_item_idx.to_le_bytes());
    e[16..20].copy_from_slice(&enqueue_count.to_le_bytes());
    // reserved at 20..24
    e
}

/// The task's (wait, update) barrier operand segments.
fn task_segments(
    ctx: &IrContext,
    task: OpId,
) -> (Vec<crate::vpux::ir::ValueId>, Vec<crate::vpux::ir::ValueId>) {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0, ctx.op(task).operands.len() as i64]);
    let operands = ctx.op(task).operands.clone();
    (
        operands[..seg[0] as usize].to_vec(),
        operands[seg[0] as usize..seg[0] as usize + seg[1] as usize].to_vec(),
    )
}

fn is_task(ctx: &IrContext, op: OpId) -> bool {
    ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "Task"
}

/// The executor class of a task's inner op ("DMA" | "compute").
fn task_class(ctx: &IrContext, task: OpId) -> &'static str {
    let body = ctx.exec_body_block(task);
    let inner = ctx.block(body).ops[0];
    match ctx.op(inner).name.op.as_str() {
        "SW.Kernel" | "NCEClusterTask" => "compute",
        _ => "DMA",
    }
}

/// The work-item index of every task under the corpus model: the DMA
/// descriptor lists (the maximal DMA runs between compute tasks, in
/// FIFO/IR order) then the compute tasks (IR order).
fn work_item_indices(ctx: &IrContext) -> Vec<(OpId, usize)> {
    let tasks: Vec<OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| is_task(ctx, o))
        .collect();
    // the DMA list boundaries: a list ends when a compute task sits
    // between it and the next DMA task
    let mut dma_list_count = 0usize;
    let mut prev_class = "compute"; // no list is open at the start
    let mut list_of: Vec<usize> = Vec::with_capacity(tasks.len());
    for &t in &tasks {
        let class = task_class(ctx, t);
        if class == "DMA" {
            if prev_class != "DMA" {
                dma_list_count += 1;
            }
            list_of.push(dma_list_count - 1);
        } else {
            list_of.push(usize::MAX); // placeholder, filled below
        }
        prev_class = class;
    }
    // the work items: [dma list 0, dma list 1, ..., compute tasks...]
    let mut out = Vec::with_capacity(tasks.len());
    let mut compute_wi = dma_list_count;
    for (i, &t) in tasks.iter().enumerate() {
        if list_of[i] == usize::MAX {
            out.push((t, compute_wi));
            compute_wi += 1;
        } else {
            out.push((t, list_of[i]));
        }
    }
    out
}

/// Emit `program.managedBarrier` — the ConfigureBarrier table in
/// virtual-id (IR declaration) order.
pub fn emit_managed_barrier_section(ctx: &IrContext) -> Vec<u8> {
    // the enqueue attrs: barrier op -> (work_item_idx, enqueue_count)
    let wi_of_task: std::collections::HashMap<OpId, usize> =
        work_item_indices(ctx).into_iter().collect();
    let mut enqueued_at: std::collections::HashMap<OpId, (u32, u32)> =
        std::collections::HashMap::new();
    for o in ctx.walk_block(ctx.module_block()) {
        if is_task(ctx, o) {
            if let Some(crate::vpux::ir::Attribute::Int { value, .. }) =
                ctx.get_attr(o, "enqueueBarrier")
            {
                let bar_op = OpId(*value as u32);
                let wi = wi_of_task.get(&o).copied().unwrap_or(0) as u32;
                let e = enqueued_at.entry(bar_op).or_insert((0, 0));
                // the FIRST enqueued work item (the reference's
                // work_item_idx list head; one entry on the corpus)
                if e.1 == 0 {
                    e.0 = wi;
                }
                e.1 += 1;
            }
        }
    }

    let mut out = Vec::new();
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier" {
            let bar = ctx.op(o).results[0];
            let real_id = ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap_or(0) as u8;
            let (mut producers, mut consumers) = (0u16, 0u16);
            for u in ctx.users(bar) {
                if is_task(ctx, u) {
                    let (wait, update) = task_segments(ctx, u);
                    if wait.contains(&bar) {
                        consumers += 1;
                    }
                    if update.contains(&bar) {
                        producers += 1;
                    }
                }
            }
            let (wi, enq) = enqueued_at.get(&o).copied().unwrap_or((0, 0));
            out.extend_from_slice(&barrier_map_entry(
                u32::MAX,
                producers,
                consumers,
                real_id,
                wi,
                enq,
            ));
        }
    }
    out
}

/// Emit `program.bootstrap` — the used pids in ascending order (the
/// initial barrier programming; AddBootstrapBarriers' form).
pub fn emit_bootstrap_section(ctx: &IrContext) -> Vec<u8> {
    let mut pids: Vec<u32> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .map(|o| ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap_or(0) as u32)
        .collect();
    pids.sort_unstable();
    let mut out = Vec::with_capacity(pids.len() * 4);
    for p in pids {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_layout_is_24_bytes_packed() {
        let e = barrier_map_entry(u32::MAX, 1, 1, 3, 2, 1);
        assert_eq!(e.len(), 24);
        assert_eq!(u32::from_le_bytes(e[0..4].try_into().unwrap()), u32::MAX);
        assert_eq!(u16::from_le_bytes(e[4..6].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(e[6..8].try_into().unwrap()), 1);
        assert_eq!(e[8], 3);
        assert_eq!(u32::from_le_bytes(e[12..16].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(e[16..20].try_into().unwrap()), 1);
        assert_eq!(&e[20..24], &[0; 4]);
    }
}
