//! AllocationInfo + runLinearScan — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/core/allocation_info.cpp`
//! (279 l) + the `updateScheduledOpsResourcesForControlEdge` half of
//! `core/feasible_memory_scheduler_control_edges.cpp:167-265` (the
//! wave-3 control-edge framework translated the _basic form; this is
//! the aliases-resolving form the allocation driver calls).
//!
//! THE DRIVER recorded as the wave-3 gap: walk the
//! async.execute ops in cycle order, feed the linear scan
//! (getBuffersToAllocate / allocNewBuffers / freeDeadBuffers over the
//! MemLiveRangeInfo user counts), and collect the
//! ScheduledOpOneResource entries the control-edge generator consumes.
//!
//! Substrate modeling (recorded judgments):
//! - `getAsyncExecuteCycleBegin/End` (cost_model_utils.cpp:474-490):
//!   the cycleBegin/cycleEnd attrs FeasibleAllocation writes; ABSENT →
//!   0 (the reference traces and returns 0) — so the driver is
//!   correct without the scheduler having run, in program order.
//! - `config::getAvailableMemory(module, memKind)` — the config
//!   dialect's resources op is not on the substrate; the memory budget
//!   is an explicit input. For CMX the NPU4000 platform constant is
//!   [`CMX_COMPILER_SIZE_NPU4000`] (platform_resources.hpp:27
//!   COMPILER_CMX_SIZE_1_5MB = 1536_KB - 1_KB — exactly the golden's
//!   buffer.CMX_NN section size 0x17FC00); for DDR the budget only
//!   gates feasibility (the golden's DDR buffers are loader-relocated,
//!   addresses start at 0), so the platform total is recorded with the
//!   citation and does not influence m4's offsets.
//! - `VPUIPDialect::getExecutorKind(execOp)` (dialect.cpp:130-137)
//!   reads the executor symbol attr; the substrate execs carry no
//!   executor attr — the kind is derived from the wrapped inner op
//!   (the same mapping add_final_barrier/task.cpp:43-49 uses).
//! - the SubView walk in updateScheduledOpsResourcesForControlEdge
//!   (feasible_memory_scheduler_control_edges.cpp:218-245) is
//!   translated over the alias source chain; on this corpus no
//!   operand chain carries a SubView (the NNDMA/SW.Kernel operands
//!   are whole buffers), so the resource view stays `None` — the arm
//!   is live and cited for the first sub-viewed network.

use crate::vpux::core::aliases_info::AliasesInfo;
use crate::vpux::core::async_deps_info::AsyncDepsInfo;
use crate::vpux::core::control_edge_generator::{
    EResRelation, ResourceView, ScheduledOpOneResource,
};
use crate::vpux::core::linear_scan::{LinearScan, LinearScanHandler};
use crate::vpux::core::mem_live_range_info::{is_buf_alloc_op, MemLiveRangeInfo};
use crate::vpux::ir::{IrContext, MemoryKind, OpId, ValueId};

/// platform_resources.hpp:27 — COMPILER_CMX_SIZE_1_5MB (NPU4000):
/// 1536 KB - 1 KB HW reserve = 0x17FC00 (the golden m4 blob's
/// buffer.CMX_NN section size, cross-checked at the wave-10 gate).
pub const CMX_COMPILER_SIZE_NPU4000: u64 = 1536 * 1024 - 1024;

/// The DDR available-memory budget. RECORDED JUDGMENT: the reference
/// reads it from the config resources (a frontend-created op not yet
/// on the substrate); the value only gates allocation FEASIBILITY —
/// assigned offsets always start at 0 and grow upward, and the
/// golden's DDR buffers are loader-relocated (the buffer.DDR section
/// carries no file bytes), so no byte output depends on this constant.
pub const DDR_AVAILABLE_SIZE: u64 = u32::MAX as u64;

/// cost_model_utils.cpp:474-480 — absent attr → 0 (trace only).
pub fn get_async_execute_cycle_begin(ctx: &IrContext, exec: OpId) -> u64 {
    match ctx.get_attr(exec, "cycleBegin") {
        Some(crate::vpux::ir::Attribute::Int { value, .. }) => *value as u64,
        _ => 0,
    }
}

/// cost_model_utils.cpp:482-489.
pub fn get_async_execute_cycle_end(ctx: &IrContext, exec: OpId) -> u64 {
    match ctx.get_attr(exec, "cycleEnd") {
        Some(crate::vpux::ir::Attribute::Int { value, .. }) => *value as u64,
        _ => 0,
    }
}

/// VPUIPDialect::getExecutorKind(execOp) — the wrapped layer op's
/// TaskOpInterface executor (dialect.cpp:130-137 over ops.td: the
/// NCEClusterTask DPU kind; the DMA family DMA_NN; SW.Kernel
/// SHAVE_ACT ops.td:1294-1296).
fn exec_kind(ctx: &IrContext, exec: OpId) -> &'static str {
    let body = ctx.exec_body_block(exec);
    let mut inner = ctx.block(body).ops.clone();
    inner.retain(|&o| {
        let n = &ctx.op(o).name;
        !(n.dialect == "async" && n.op == "yield")
    });
    let inner = inner[0];
    match ctx.op(inner).name.op.as_str() {
        "NCEClusterTask" => "DPU",
        "SW.Kernel" => "SHAVE_ACT",
        _ => "DMA_NN",
    }
}

/// allocation_info.cpp:21 `vpux::runLinearScan` — the driver.
/// Returns (the populated LinearScanHandler, the
/// ScheduledOpOneResource list for the control-edge generator).
#[allow(clippy::too_many_arguments)]
pub fn run_linear_scan(
    ctx: &IrContext,
    func_block: crate::vpux::ir::BlockId,
    live_range_info: &mut MemLiveRangeInfo,
    aliases_info: &AliasesInfo,
    _deps_info: &AsyncDepsInfo,
    mem_kind: MemoryKind,
    max_mem_size: u64,
    reserved: &[(u64, u64)],
) -> (LinearScanHandler, Vec<ScheduledOpOneResource>) {
    // allocation_info.cpp:30-37 — the default alignment TODO constant
    const MEM_DEFAULT_ALIGNMENT: u64 = 64;

    let mut scan = LinearScan::with_reserved(
        max_mem_size,
        reserved,
        LinearScanHandler::new(MEM_DEFAULT_ALIGNMENT),
    );

    // the getBuffersToAllocate lambda (:47-64)
    let get_buffers_to_allocate = |scan: &mut LinearScan<ValueId, LinearScanHandler>,
                                   used_bufs: &[ValueId]| {
        let mut new_bufs = Vec::new();
        for &val in used_bufs {
            if scan.handler().is_alive(val) {
                continue;
            }
            scan.handler_mut().mark_as_alive(val);
            scan.handler_mut().register_size(val, ctx);
            new_bufs.push(val);
        }
        new_bufs
    };

    // the allocNewBuffers lambda (:66-104) — allowSpills=false, the
    // failure is the reference's own throw
    let alloc_new_buffers = |scan: &mut LinearScan<ValueId, LinearScanHandler>,
                             buffers: &[ValueId]| {
        if buffers.is_empty() {
            return;
        }
        if !scan.alloc(
            buffers,
            false,
            crate::vpux::core::partitioner::Direction::Up,
        ) {
            panic!("Failed to statically allocate '{mem_kind:?}' memory");
        }
    };

    // the freeDeadBuffers lambda (:106-118)
    let free_dead_buffers = |scan: &mut LinearScan<ValueId, LinearScanHandler>,
                             used_bufs: &[ValueId]| {
        for &val in used_bufs {
            scan.handler_mut().mark_as_dead(val);
        }
        scan.free_dead_ranges();
    };

    // the getFreeBuffers lambda (:120-136) — a plain fn: it mutates
    // live_range_info while the driver also reads it between calls
    fn get_free_buffers(
        live_range_info: &mut MemLiveRangeInfo,
        used_bufs: &[ValueId],
        exec_op: OpId,
    ) -> Vec<ValueId> {
        let mut free = Vec::new();
        for &val in used_bufs {
            if live_range_info.erase_user(val, exec_op) == 0 {
                free.push(val);
            }
        }
        free
    }

    let mut scheduled_ops_resources: Vec<ScheduledOpOneResource> = Vec::new();

    // freeBuffersCycleEnd — std::map<size_t, ValueOrderedSet> (ordered
    // by cycle end)
    let mut free_buffers_cycle_end: std::collections::BTreeMap<u64, Vec<ValueId>> =
        std::collections::BTreeMap::new();

    let exec_ops: Vec<OpId> = ctx
        .block(func_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "execute")
        .collect();

    for exec_op in exec_ops {
        // :150-154 — DPU execs own no DDR-level buffers in this loop
        if exec_kind(ctx, exec_op) == "DPU" {
            continue;
        }

        let input_buffers = live_range_info.get_input_buffers(exec_op);
        let output_buffers = live_range_info.get_output_buffers(exec_op);
        if input_buffers.is_empty() && output_buffers.is_empty() {
            continue;
        }

        let cycle_begin = get_async_execute_cycle_begin(ctx, exec_op);
        let cycle_end = get_async_execute_cycle_end(ctx, exec_op);

        // LFM r36 (ZEOLITE_PART_TRACE): the exec marker — the scan's
        // processing position, the schedule attrs, and the loc; every
        // alloc/free line up to the next marker belongs to this exec's
        // bucket drain + batch.
        {
            let op_index = AsyncDepsInfo::get_index(ctx, exec_op);
            let loc = ctx.op(exec_op).loc.clone().unwrap_or_default();
            crate::vpux::core::linear_scan::part_trace(&format!(
                "exec {op_index} {cycle_begin} {cycle_end} {loc}"
            ));
        }

        // :165-180 — free the dead-by-cycle buckets (or everything
        // when the current set cannot fit)
        let used_bufs = live_range_info.get_used_buffers(exec_op);
        let to_alloc = get_buffers_to_allocate(&mut scan, &used_bufs);
        let keys: Vec<u64> = free_buffers_cycle_end.keys().copied().collect();
        for key in keys {
            let free_for_cycle = cycle_begin >= key
                || !scan.can_alloc(&to_alloc, crate::vpux::core::partitioner::Direction::Up);
            if !free_for_cycle {
                break;
            }
            if let Some(buffers) = free_buffers_cycle_end.remove(&key) {
                free_dead_buffers(&mut scan, &buffers);
            }
        }

        alloc_new_buffers(&mut scan, &to_alloc);

        let op_index = AsyncDepsInfo::get_index(ctx, exec_op);

        // :186-187 — updateScheduledOpsResourcesForControlEdge
        update_scheduled_ops_resources_for_control_edge(
            &mut scheduled_ops_resources,
            ctx,
            aliases_info,
            &scan,
            mem_kind,
            op_index,
            exec_op,
        );

        // :189-196 — store the consumed buffers with the cycle end
        let mut consumed = get_free_buffers(live_range_info, &used_bufs, exec_op);
        match free_buffers_cycle_end.get_mut(&cycle_end) {
            Some(bucket) => bucket.append(&mut consumed),
            None => {
                free_buffers_cycle_end.insert(cycle_end, consumed);
            }
        }
    }

    // :198-205 — free all remaining buffers
    for (_cycle, buffers) in free_buffers_cycle_end {
        if !buffers.is_empty() {
            free_dead_buffers(&mut scan, &buffers);
        }
    }

    // LFM r36 (ZEOLITE_PART_TRACE): the scan-end manifest — every
    // allocated buffer's (ValueId, addr, size, loc, type), joined to the
    // exec markers above by ValueId. The gold-side comparison surface is
    // the final-IR DeclareBuffer table (r17-ref-final.ir).
    for (&val, &addr) in scan.handler().allocated_entries() {
        let size = scan.handler().get_size(val);
        let loc = ctx
            .defining_op(val)
            .and_then(|d| ctx.op(d).loc.clone())
            .unwrap_or_default();
        let ty = ctx.value_type(val);
        crate::vpux::core::linear_scan::part_trace(&format!(
            "final v{val:?} {addr} {size} {loc} {:?}x{:?}",
            ty.shape.0, ty.elem_type
        ));
    }

    (scan.handler().clone(), scheduled_ops_resources)
}

/// feasible_memory_scheduler_control_edges.cpp:167-265
/// `updateScheduledOpsResourcesForControlEdge` — the aliases-resolving
/// form: for each input/output operand of the exec's layer ops that
/// lives in `mem_kind`, resolve the root allocation and record the
/// (address range, relation) entry (the SubView resource view when the
/// operand covers a strict part of its root).
#[allow(clippy::too_many_arguments)]
pub fn update_scheduled_ops_resources_for_control_edge(
    scheduled_ops_resources: &mut Vec<ScheduledOpOneResource>,
    ctx: &IrContext,
    alias_info: &AliasesInfo,
    scan: &LinearScan<ValueId, LinearScanHandler>,
    mem_kind: MemoryKind,
    op_index: usize,
    exec_op: OpId,
) {
    let mut input_operands: Vec<ValueId> = Vec::new();
    let mut output_operands: Vec<ValueId> = Vec::new();

    // populateTargetBuffers (:175-183)
    let populate = |buffers: Vec<ValueId>, target: &mut Vec<ValueId>| {
        for buffer in buffers {
            if ctx.value_type(buffer).mem_kind != mem_kind {
                continue;
            }
            target.push(buffer);
        }
    };

    let body_block = ctx.exec_body_block(exec_op);
    for &inner in &ctx.block(body_block).ops {
        let n = &ctx.op(inner).name;
        let is_layer = (n.dialect == "VPUIP"
            && matches!(
                n.op.as_str(),
                "NNDMA"
                    | "PermuteDMA"
                    | "GatherDMA"
                    | "ConvertDMA"
                    | "SyncDMA"
                    | "PerAxisTileDMA"
                    | "ReadOnlyDMA"
                    // LFM ROUND 21 (BT3's product): the ExpandDMA is a
                    // TaskOp-class LayerOp (ops.td:2316) — the control-edge
                    // resource accounting's LayerOpInterface walk
                    | "ExpandDMA"
            ))
            || (n.dialect == "VPUIP" && n.op == "SW.Kernel")
            || (n.dialect == "VPUIP" && n.op == "NCEClusterTask");
        if !is_layer {
            continue;
        }
        let inputs = crate::vpux::core::mem_live_range_info::get_inputs_sanitized(ctx, inner);
        populate(inputs, &mut input_operands);
        let outputs = crate::vpux::core::mem_live_range_info::get_layer_outputs(ctx, inner);
        populate(outputs, &mut output_operands);
    }

    // updateResources (:203-264)
    let mut update_resources = |operands: &[ValueId], rel: EResRelation| {
        for &operand in operands {
            let buf = alias_info.get_root(operand);
            match ctx.defining_op(buf) {
                Some(op) if is_buf_alloc_op(ctx, op) => {}
                _ => continue,
            }

            // :212-245 — the SubView chain walk (operand -> root);
            // a strict sub-view of the root records the resource view
            let operand_size = ctx.value_type(operand).compact_alloc_size();
            let alloc_size = scan.handler().get_size(buf);
            let mut res_view = None;
            if operand_size < alloc_size {
                // walk the alias source chain looking for exactly one
                // VPUIP.SubView between operand and root
                let mut subview: Option<OpId> = None;
                let mut source_alias = operand;
                loop {
                    if let Some(def) = ctx.defining_op(source_alias) {
                        if ctx.op(def).name.dialect == "VPUIP" && ctx.op(def).name.op == "SubView" {
                            if subview.is_some() {
                                // more than one SubView — skip the
                                // optimization (:226-233)
                                subview = None;
                                break;
                            }
                            subview = Some(def);
                        }
                    }
                    match alias_info
                        .get_sources(source_alias)
                        .first()
                        .copied()
                        .flatten()
                    {
                        Some(next) => source_alias = next,
                        None => break,
                    }
                }
                if let Some(sv) = subview {
                    let shape = ctx
                        .get_attr(sv, "static_sizes")
                        .and_then(|a| a.as_int_array())
                        .map(|s| s.to_vec())
                        .unwrap_or_default();
                    let offsets = ctx
                        .get_attr(sv, "static_offsets")
                        .and_then(|a| a.as_int_array())
                        .map(|s| s.to_vec())
                        .unwrap_or_default();
                    let strides = ctx
                        .get_attr(sv, "static_strides")
                        .and_then(|a| a.as_int_array())
                        .map(|s| s.to_vec())
                        .unwrap_or_else(|| vec![1; ctx.value_type(operand).shape.0.len()]);
                    res_view = Some(ResourceView {
                        buffer: buf,
                        offset: offsets,
                        shape,
                        static_strides: strides,
                    });
                }
            }

            let address_start = scan.handler().get_address_ctx(buf, ctx);
            let address_end = address_start + alloc_size - 1;
            scheduled_ops_resources.push(ScheduledOpOneResource {
                op: op_index,
                address_start: address_start as usize,
                address_end: address_end as usize,
                res_relation: rel,
                resource_view: res_view,
            });
        }
    };

    update_resources(&input_operands, EResRelation::Consumer);
    update_resources(&output_operands, EResRelation::Producer);
}

/// allocation_info.cpp:207-279 `AllocationInfo` — the analysis cache
/// around the driver (the ReservedMemInfo/analysis-manager caching is
/// the pass-manager plumbing; the substrate pass calls the driver
/// directly — see backend/vpux_ip/static_allocation.rs).
pub struct AllocationInfo {
    pub linear_scan_handler: LinearScanHandler,
    pub scheduled_op_one_resource: Vec<ScheduledOpOneResource>,
    pub module_reserved_mem_vec: Vec<(u64, u64)>,
}

impl AllocationInfo {
    /// AllocationInfo::AllocationInfo (cpp:210-253): the ordered-cycle
    /// check over the exec ops, then the driver.
    pub fn new(
        ctx: &IrContext,
        func_block: crate::vpux::ir::BlockId,
        live_range_info: &mut MemLiveRangeInfo,
        aliases_info: &AliasesInfo,
        deps_info: &AsyncDepsInfo,
        reserved: Vec<(u64, u64)>,
    ) -> AllocationInfo {
        // :231-244 — the cycles must be non-decreasing in program order
        let mut prev_cycle_begin = 0;
        for &o in &ctx.block(func_block).ops {
            if ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "execute" {
                let cycle_begin = get_async_execute_cycle_begin(ctx, o);
                assert!(
                    cycle_begin >= prev_cycle_begin,
                    "Allocation assumes ordered operations (allocation_info.cpp:238-243)"
                );
                prev_cycle_begin = cycle_begin;
            }
        }

        let (linear_scan_handler, scheduled_op_one_resource) = run_linear_scan(
            ctx,
            func_block,
            live_range_info,
            aliases_info,
            deps_info,
            MemoryKind::DDR,
            DDR_AVAILABLE_SIZE,
            &reserved,
        );
        AllocationInfo {
            linear_scan_handler,
            scheduled_op_one_resource,
            module_reserved_mem_vec: reserved,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::core::aliases_info::AliasesInfo;
    use crate::vpux::core::mem_live_range_info::MemLiveRangeInfo;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    /// The m4 allocation: the io-copy buffer (1024 B) and the kernel
    /// output (64 B) — the first is allocated at 0 and stays live
    /// through the SW.Kernel exec, so the output lands at 1024.
    #[test]
    fn the_m4_buffers_get_offsets() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (alloc_in, alloc_out, exec0, exec1, exec2) = {
            let mut b = OpBuilder::new(&mut ctx);
            // the network input is a FUNC ARG (the reshaped block arg the
            // io-copy reads — not an allocation)
            let net_input = b.ctx().add_block_arg(body, buf(512));
            let alloc_in = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(512)], body);
            let in_v = b.ctx().op(alloc_in).results[0];
            let alloc_out = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(32)], body);
            let out_v = b.ctx().op(alloc_out).results[0];

            let (exec0, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![],
                vec![barrier_ty(), buf(512)],
                body,
            );
            b.ctx().set_attr(
                exec0,
                "async-deps-count",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let e0b = b.ctx().exec_body_block(exec0);
            let dma = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![net_input, in_v],
                vec![buf(512)],
                e0b,
            );
            let dma_v = b.ctx().op(dma).results[0];
            b.create(OpName::new("async", "yield"), vec![dma_v], vec![], e0b);

            let future = b.ctx().op(exec0).results[1];
            let (exec1, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![future],
                vec![barrier_ty(), buf(32)],
                body,
            );
            b.ctx().set_attr(
                exec1,
                "async-deps-count",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let e1b = b.ctx().exec_body_block(exec1);
            let region_arg = b.ctx().add_block_arg(e1b, buf(512));
            let kernel = b.create(
                OpName::new("VPUIP", "SW.Kernel"),
                vec![region_arg, out_v],
                vec![buf(32)],
                e1b,
            );
            b.ctx().set_attr(
                kernel,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 0, 1, 0]),
            );
            let kernel_v = b.ctx().op(kernel).results[0];
            b.create(OpName::new("async", "yield"), vec![kernel_v], vec![], e1b);

            let kfuture = b.ctx().op(exec1).results[1];
            let (exec2, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![kfuture],
                vec![barrier_ty(), buf(32)],
                body,
            );
            b.ctx().set_attr(
                exec2,
                "async-deps-count",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let e2b = b.ctx().exec_body_block(exec2);
            let karg = b.ctx().add_block_arg(e2b, buf(32));
            // the net-result buffer is a FUNC ARG (AddBuffersForNetResults
            // with useMemrefForHostFunctionBufferization=false) — not an
            // allocation, so the output DMA produces no resource entry
            let net_result = b.ctx().add_block_arg(body, buf(32));
            let dma2 = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![karg, net_result],
                vec![buf(32)],
                e2b,
            );
            let dma2_v = b.ctx().op(dma2).results[0];
            b.create(OpName::new("async", "yield"), vec![dma2_v], vec![], e2b);
            (alloc_in, alloc_out, exec0, exec1, exec2)
        };

        AsyncDepsInfo::index_exec_ops(&mut ctx, body);
        let deps = AsyncDepsInfo::new(&ctx, body);
        let aliases = AliasesInfo::new(&ctx, body);
        let mut live = MemLiveRangeInfo::new(&ctx, body, &aliases, Some(MemoryKind::DDR));

        let (handler, resources) = run_linear_scan(
            &ctx,
            body,
            &mut live,
            &aliases,
            &deps,
            MemoryKind::DDR,
            DDR_AVAILABLE_SIZE,
            &[],
        );

        let in_v = ctx.op(alloc_in).results[0];
        let out_v = ctx.op(alloc_out).results[0];
        // the io-copy buffer at 0 (1024 B), the kernel output at 1024
        // (the input is still live at the kernel exec's allocation)
        assert_eq!(handler.get_address_ctx(in_v, &ctx), 0);
        assert_eq!(handler.get_address_ctx(out_v, &ctx), 1024);

        // the resource entries: exec0 produces the input range,
        // exec1 consumes it + produces the output range, exec2
        // consumes the output range
        let find = |op: OpId, rel: EResRelation, start: u64| {
            resources.iter().any(|r| {
                let exec = deps.get_execute_op_at_index(r.op);
                exec == op && r.res_relation == rel && r.address_start as u64 == start
            })
        };
        assert!(find(exec0, EResRelation::Producer, 0));
        assert!(find(exec1, EResRelation::Consumer, 0));
        assert!(find(exec1, EResRelation::Producer, 1024));
        assert!(find(exec2, EResRelation::Consumer, 1024));
        assert_eq!(resources.len(), 4);
    }
}
