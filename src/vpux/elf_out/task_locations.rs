//! ResolveWLMTaskLocation — translated 1:1, corpus-scoped
//! (dialect/VPUMI40XX/passes/resolve_WLM_task_locations.cpp, 138 l).
//!
//! The CMX task-buffer locations the placeholder FetchDMAs write to
//! and the compute work items' `wi_desc_ptr` words carry. THE MODEL
//! (byte-proven against all three goldens — rope, m4, and the wave-0
//! conv blob):
//!
//! - the task buffers live in the CMX metadata region —
//!   `program.metadata.cmx` at **0x40203C00** (the golden blobs' symtab
//!   value; the region [0x40203C00, +0x14400), the SW workspace starts
//!   at 0x40218000 right after it — SetCMXSymbolValue's
//!   workspaceAddr = CMX_BASE_ADDR + 0x200000 with the metadata
//!   reserve at its head, set_cmx_symbol_value.cpp:51).
//! - the per-tile offset tracker (`offsetTrackers`, :64) advances over
//!   the task types in the FIXED order DPUInvariant → DPUVariant →
//!   ActKernelRange → ActKernelInvocation (the comment at :126-128:
//!   "Order of task descriptors in CMX are important ... DPUInvariant
//!   -> DPUVariant -> ActKernelRange -> ActKernelInvocation").
//! - `solveGroupOps` (:95-123) EARLY-RETURNS when the type has no list
//!   head (`if (!listHead) return;` :100-102) — the window is only
//!   allocated for types the network USES. That is why the rope blob's
//!   range window starts at the region base (0x40203C00 + slot 31 × 40
//!   = 0x402040D8) while the conv blob's (DPU tasks present) starts
//!   after the DPU windows (0x40203C00 + 0xC800 + 31 × 40 =
//!   0x402108D8) — byte-proven on both.
//! - the window size = `populate(count = groupSize * 2)` slots
//!   (:107-109) where groupSize = constraint / kDoubleBuffer(2)
//!   (:47-56) — invariant 64×352 B, variant 128×224 B, range 64×40 B,
//!   invocation 64×96 B (the platform maxima, wlm_constraint_utils).
//! - the SLOT (:111-121): `offsetFromStart = groupSize -
//!   numberOfOpsInGroup` — the group's tasks sit at the END of the
//!   group's slot range (the ping-pong double buffer's live half);
//!   `groupCtr` cycles `(groupCtr + groupSize) % (groupSize * 2)` per
//!   group. The corpus single-group form: slot = groupSize - n + i.
//!   Byte-proven: rope's kernel (1 SHV task) lands at range slot
//!   31/invocation slot 31; m4's DPU pair at invariant slot 31/variant
//!   slot 63 (groupSize 64); the conv blob's 2-entry groups at
//!   invariant slot 30/variant slot 62.
//!
//! THE FETCH EXPANSION (the pass's downstream, cited from
//! add_placeholder_fetch_dmas_pwlm.rs's module doc):
//! ConvertFetchDmasToFetchTaskOps creates one FetchTaskOp per
//! execution group carrying the group's primary/secondary list
//! start/end indexes; UnrollFetchTaskOps rewrites it into TWO NNDMAs
//! — width = entryCount × binaryTaskSize, `is_out_of_order` hardcoded
//! TRUE, src = the task section, dst = the group's first primary /
//! first secondary task location.

use crate::vpux::ir::{IrContext, OpId};

/// `program.metadata.cmx` — the CMX metadata region base (the golden
/// blobs' symtab value, byte-proven on rope + m4 + conv).
pub const CMX_METADATA_BASE: u64 = 0x4020_3C00;

/// One task type's descriptor-list identity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TaskListKind {
    DpuInvariant,
    DpuVariant,
    ActKernelRange,
    ActKernelInvocation,
}

impl TaskListKind {
    /// getTaskBinarySizeConstraint — the per-descriptor byte size
    /// (byte-proven: the golden fetch widths 352/224/40/96).
    pub fn binary_size(self) -> u64 {
        match self {
            TaskListKind::DpuInvariant => 352,
            TaskListKind::DpuVariant => 224,
            TaskListKind::ActKernelRange => 40,
            TaskListKind::ActKernelInvocation => 96,
        }
    }
    /// The METADATA_MAX_* platform constraint (the slot budget;
    /// wlm_constraint_utils.cpp:12-16).
    fn constraint(self) -> u64 {
        match self {
            TaskListKind::DpuInvariant => 64,
            TaskListKind::DpuVariant => 128,
            TaskListKind::ActKernelRange => 64,
            TaskListKind::ActKernelInvocation => 64,
        }
    }
    /// The task-section symbol the fetch src relocates to.
    pub fn section_symbol(self) -> &'static str {
        match self {
            TaskListKind::DpuInvariant => "task.dpu.invariant.0.0",
            TaskListKind::DpuVariant => "task.dpu.variant.0.0",
            TaskListKind::ActKernelRange => "task.shave.range.0.0",
            TaskListKind::ActKernelInvocation => "task.shave.invocation.0.0",
        }
    }
    /// convertTargetToTaskType (convert_fetch_dmas_to_fetch_task_ops
    /// .cpp:82-99): the DPU queue fetches the invariant list (with the
    /// variant as secondary); the SHAVE_ACT queue fetches the
    /// ActKernelRange list (with the invocation as secondary).
    pub fn pair_for_executor(executor: &str) -> (TaskListKind, TaskListKind) {
        if executor == "DPU" {
            (TaskListKind::DpuInvariant, TaskListKind::DpuVariant)
        } else {
            (
                TaskListKind::ActKernelRange,
                TaskListKind::ActKernelInvocation,
            )
        }
    }
}

/// The task's inner op class.
fn inner_of(ctx: &IrContext, task: OpId) -> OpId {
    let body = ctx.exec_body_block(task);
    ctx.block(body).ops[0]
}

/// The per-type task list in FIFO (IR) order — the compute tasks whose
/// inner op is the kind's op class. GQA14: the DPU VARIANT list
/// enumerates the DPUTask ops (one per workload — the reference's
/// VPUIP2VPUMI40XX conversion creates one VPUMI40XX.DPUVariantOp per
/// DPUTask, nce_cluster_task_rewriter.cpp's createVPUMI40XXVariant
/// loop), in FIFO order (NCE task order, workload order within the
/// task's variants region); the INVARIANT list stays per-NCEClusterTask
/// (one invariant per task, :110-153).
fn tasks_of_kind(ctx: &IrContext, kind: TaskListKind) -> Vec<OpId> {
    let (dialect, op) = match kind {
        TaskListKind::DpuInvariant => ("VPUIP", "NCEClusterTask"),
        TaskListKind::DpuVariant => ("VPUIP", "DPUTask"),
        TaskListKind::ActKernelRange | TaskListKind::ActKernelInvocation => ("VPUIP", "SW.Kernel"),
    };
    if kind == TaskListKind::DpuVariant {
        // walk the NCE tasks' variants regions (the DPUTask ops are
        // region-nested, not module-level)
        let mut out = Vec::new();
        for &t in ctx.walk_block(ctx.module_block()).iter() {
            let is_nce_task = ctx.op(t).name.dialect == "VPURT" && ctx.op(t).name.op == "Task" && {
                let i = ctx.op(inner_of(ctx, t)).name.clone();
                i.dialect == "VPUIP" && i.op == "NCEClusterTask"
            };
            if !is_nce_task {
                continue;
            }
            let inner = inner_of(ctx, t);
            for &r in &ctx.op(inner).regions {
                for &b in &ctx.region(r).blocks.clone() {
                    for &sub in &ctx.block(b).ops.clone() {
                        let sd = ctx.op(sub);
                        if sd.name.dialect == dialect && sd.name.op == op {
                            out.push(sub);
                        }
                    }
                }
            }
        }
        return out;
    }
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .filter(|&t| {
            ctx.op(t).name.dialect == "VPURT" && ctx.op(t).name.op == "Task" && {
                let i = ctx.op(inner_of(ctx, t)).name.clone();
                i.dialect == dialect && i.op == op
            }
        })
        .collect()
}

/// The execution groups for one type — GroupExecutionOps' ACTUAL
/// groups (group_exec_ops.cpp:154-240, the metadata-capacity packing
/// with the secondary weights), as the reference's location walk sees
/// them (resolve_wlm_task_locations.cpp :95-123 runs between
/// GroupExecutionOps and UnGroupExecutionOps and iterates the group
/// ops' members): the DPUInvariant / ActKernelRange groups are the
/// group ops' primary members; the DpuVariant / ActKernelInvocation
/// groups are each group's SECONDARY members (the variants of the
/// group's invariants — sizes vary with the weights; NOT flat
/// constant chunks). On the small corpora (weights all 1, one group)
/// this reduces to the former count-packed form byte-for-byte.
fn execution_groups(ctx: &IrContext, kind: TaskListKind) -> Vec<Vec<OpId>> {
    let eg = super::work_items::exec_groups(ctx);
    match kind {
        TaskListKind::DpuInvariant => eg.dpu,
        TaskListKind::DpuVariant => eg
            .dpu
            .iter()
            .map(|g| {
                let mut vars = Vec::new();
                for &t in g {
                    vars.extend(crate::vpux::core::barrier_info::nce_variant_ops_pub(ctx, t));
                }
                vars
            })
            .collect(),
        TaskListKind::ActKernelRange | TaskListKind::ActKernelInvocation => eg.shv,
    }
}

/// The resolved location model: every compute task's per-list CMX
/// location.
pub struct TaskLocations {
    /// the tracker total — the metadata content size
    content_size: u64,
    /// (task, kind) -> the CMX address
    pub location: std::collections::HashMap<(OpId, TaskListKind), u64>,
}

impl TaskLocations {
    /// ResolveWLMTaskLocationPass::safeRunOnFunc (:69-136) — the
    /// corpus form (1 tile; the per-tile loop collapses).
    pub fn resolve(ctx: &IrContext) -> TaskLocations {
        let mut location = std::collections::HashMap::new();
        let mut tracker: u64 = 0;
        // the fixed type order (:126-131) — DPUInvariant, DPUVariant,
        // ActKernelRange, ActKernelInvocation; the SHV lists iterate
        // per shave engine (listIdx :129-131) — the corpus chain
        // carries one shave list (list 0), the substrate's SW.Kernel
        // tasks carry no per-shave split
        for kind in [
            TaskListKind::DpuInvariant,
            TaskListKind::DpuVariant,
            TaskListKind::ActKernelRange,
            TaskListKind::ActKernelInvocation,
        ] {
            let tasks = tasks_of_kind(ctx, kind);
            if tasks.is_empty() {
                // solveGroupOps' early return (:100-102) — no window
                continue;
            }
            let group_size = kind.constraint() / 2;
            let binary = kind.binary_size();
            // populate(groupSize * 2) — the full window
            let window = tracker;
            tracker += group_size * 2 * binary;
            // the slot walk (:111-121) — `int offsetFromStart` is SIGNED
            // in the reference (a pathological first group heavier than
            // groupSize dips into the window's head); keep i64 here
            let mut group_ctr: u64 = 0;
            for group in execution_groups(ctx, kind) {
                let offset_from_start = group_size as i64 - group.len() as i64;
                for (task_ctr, &t) in group.iter().enumerate() {
                    let slot = group_ctr as i64 + offset_from_start + task_ctr as i64;
                    debug_assert!(slot >= 0 && (slot as u64) < group_size * 2);
                    location.insert(
                        (t, kind),
                        CMX_METADATA_BASE + window + (slot as u64) * binary,
                    );
                }
                group_ctr = (group_ctr + group_size) % (group_size * 2);
            }
        }
        TaskLocations {
            location,
            content_size: tracker,
        }
    }

    /// The metadata region's content size — the tracker total (the
    /// sum of every PRESENT type's full window: groupSize x 2 slots x
    /// binary size). THE GOLDEN-PINNED DERIVATION: rope 0x2200 (range
    /// 0xA00 + invocation 0x1800), m4 0xC800 (invariant 0x5800 +
    /// variant 0x7000), zdec2/mnist 0xEA00 (all four) — the
    /// program.metadata.cmx section sizes the goldens carry.
    pub fn metadata_content_size(&self) -> u64 {
        self.content_size
    }

    /// The group's first task's location on `kind`'s list — the fetch
    /// dst (the FetchTaskOp's primary/secondary start).
    pub fn group_start(
        &self,
        ctx: &IrContext,
        _executor: &str,
        group_idx: usize,
        kind: TaskListKind,
    ) -> Option<u64> {
        // the group's tasks in FIFO order, resolved through the model
        let _tasks = tasks_of_kind(ctx, kind);
        let groups = execution_groups(ctx, kind);
        let group = groups.get(group_idx)?;
        let first = *group.first()?;
        self.location.get(&(first, kind)).copied()
    }

    /// The group's first task's INDEX on `kind`'s list — THE FETCH SRC
    /// ADDEND (unroll_fetch_task_ops.cpp:64-78 + :86-92: the fetch's
    /// source is the `ViewTaskRangeOp` memref<count, size> window over
    /// the group's START..END tasks, relocated against the list section
    /// with the WINDOW ORIGIN — the start task's byte position in the
    /// section — as the addend; dump-pinned qwen round 19: group 1's
    /// invariant fetch addend 11264 = 32×352 and variant 11200 =
    /// 50×224, exactly the prior groups' entry counts).
    pub fn group_start_index(
        ctx: &IrContext,
        executor: &str,
        group_idx: usize,
        kind: TaskListKind,
    ) -> Option<u64> {
        let _ = executor;
        let tasks = tasks_of_kind(ctx, kind);
        let groups = execution_groups(ctx, kind);
        let group = groups.get(group_idx)?;
        let first = *group.first()?;
        tasks.iter().position(|&t| t == first).map(|p| p as u64)
    }

    /// The group's entry count on `kind`'s list — the fetch byte width
    /// = count × binaryTaskSize (the memref<count, size> view,
    /// unroll_fetch_task_ops.cpp :64-78).
    pub fn group_entry_count(
        ctx: &IrContext,
        executor: &str,
        group_idx: usize,
        kind: TaskListKind,
    ) -> Option<u64> {
        let _ = executor;
        let _tasks = tasks_of_kind(ctx, kind);
        let groups = execution_groups(ctx, kind);
        Some(groups.get(group_idx)?.len() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_golden_slot_arithmetic() {
        // rope (1 SHV task): range slot 31 -> 0x402040d8, invocation
        // slot 31 -> 0x402051a0 (the golden rope's fetch dsts)
        let base = CMX_METADATA_BASE;
        assert_eq!(base + 31 * 40, 0x4020_40D8);
        assert_eq!(base + 0xA00 + 31 * 96, 0x4020_51A0);
        // m4 (1 DPU task): invariant slot 31 -> 0x402066a0, variant
        // slot 63 -> 0x4020cb20 (the golden m4's fetch dsts)
        assert_eq!(base + 31 * 352, 0x4020_66A0);
        assert_eq!(base + 0x5800 + 63 * 224, 0x4020_CB20);
        // conv (the wave-0 golden, DPU + SHV): the DPU windows push the
        // range to 0xC800 — 0x402108d8 (workload_shave's
        // SHAVE_RANGE_CMX_ADDR) and the invocation 0x402119a0
        assert_eq!(base + 0xC800 + 31 * 40, 0x4021_08D8);
        assert_eq!(base + 0xD200 + 31 * 96, 0x4021_19A0);
        // the window sizes: invariant 64x352, variant 128x224 (= the
        // conv blob's 0xC800 range start)
        assert_eq!(64 * 352 + 128 * 224, 0xC800);
    }
}
