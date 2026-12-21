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
#[allow(dead_code)]
fn task_class(ctx: &IrContext, task: OpId) -> &'static str {
    let body = ctx.exec_body_block(task);
    let inner = ctx.block(body).ops[0];
    match ctx.op(inner).name.op.as_str() {
        "SW.Kernel" | "NCEClusterTask" => "compute",
        _ => "DMA",
    }
}

/// Emit `program.managedBarrier` — the ConfigureBarrier table in
/// virtual-id (IR declaration) order. The work_item_idx /
/// enqueue_count words come from the work-item model (elf_out/
/// work_items.rs): the FIRST work item enqueued at the barrier and
/// the final per-task enqueue census (the unrolled EnqueueOp users).
pub fn emit_managed_barrier_section(ctx: &IrContext) -> Vec<u8> {
    let wis = crate::vpux::elf_out::work_items::build_work_items(ctx);
    let wi_counts = crate::vpux::elf_out::work_items::barrier_wi_counts(&wis);

    let mut out = Vec::new();
    // setBarrierIDs (VPUMI40XX/wlm_utils.cpp:132-154): the
    // next_same_id chain — per PHYSICAL id, each ConfigureBarrier (in
    // program order) points at the NEXT barrier reusing the same pid
    // (its virtual index = the ConfigureBarrier program-order ordinal);
    // the chain tails keep -1. The virtual-index model is the
    // VPURegMapped::IndexType ordinal the ConfigureBarrier results
    // carry in the reference's final IR.
    let barriers: Vec<OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .collect();
    let mut next_same: Vec<u32> = vec![u32::MAX; barriers.len()];
    {
        let mut last_of_pid: std::collections::HashMap<i64, usize> = Default::default();
        for (vid, &b) in barriers.iter().enumerate() {
            let pid = ctx.get_attr(b, "id").and_then(|a| a.as_int()).unwrap_or(-1);
            if let Some(&prev) = last_of_pid.get(&pid) {
                next_same[prev] = vid as u32;
            }
            last_of_pid.insert(pid, vid);
        }
    }
    for (i, &o) in barriers.iter().enumerate() {
        {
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
            let (wi, enq) = wi_counts.get(&o).copied().unwrap_or((0, 0));
            out.extend_from_slice(&barrier_map_entry(
                next_same[i],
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

/// Emit `program.bootstrap` — AddBootstrapBarriers
// (add_bootstrap_barriers.cpp:35-67): the ConfigureBarrier ops in IR
/// order, one BootstrapOp per NEW pid, the count capped at the number
/// of available physical barriers — the serialized words are the
/// bootstrap barriers' VIRTUAL INDICES (the zdec2 golden: [0..14,
/// 23] — the first sixteen DISTINCT pids, pid 15 first occurring at
/// vidx 23). On the small corpora the distinct-pid order is ascending
/// so this generalizes the wave-11 sorted-pids form byte-exactly.
pub fn emit_bootstrap_section(ctx: &IrContext) -> Vec<u8> {
    let num_available =
        crate::vpux::backend::vpurt::wlm_split_graph_to_pages::NUM_AVAILABLE_BARRIERS;
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    let mut vidx = 0usize;
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.dialect != "VPURT" || ctx.op(o).name.op != "ConfigureBarrier" {
            continue;
        }
        let pid = ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap_or(0) as i64;
        let this_vidx = vidx;
        vidx += 1;
        if seen.contains(&pid) {
            continue;
        }
        // the reference's break check (:56-58) fires AFTER creating
        // the (numAvailable+1)-th op — the count stays capped
        if (out.len() / 4) >= num_available as usize {
            break;
        }
        seen.insert(pid);
        out.extend_from_slice(&(this_vidx as u32).to_le_bytes());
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
