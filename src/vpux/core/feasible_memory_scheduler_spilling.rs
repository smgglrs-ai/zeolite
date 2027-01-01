//! FeasibleMemorySchedulerSpilling — 1:1 translation of npu_compiler
//! `src/vpux_compiler/src/core/feasible_memory_scheduler_spilling.cpp`
//! (1,957 l): the dynamic-spill POST-PASS. After the scheduler's loop
//! produced a schedule containing IMPLICIT_SPILL_WRITE /
//! IMPLICIT_SPILL_READ entries, this pass (a) optimizes the spill set
//! (optimizeDataOpsSpills / removeComputeOpRelocationSpills /
//! removeRedundantSpillWrites), then (b) materializes every remaining
//! spill entry as a real NNDMA inside a new async.execute
//! (insertSpillDmaOps), rewiring the users of the spilled buffers
//! (SpillUsersUpdate).
//!
//! Substrate conventions (the same ones async_scheduling established):
//! - async.execute results are [token] + body results; getBodyResults()
//!   = `op.results[1..]`.
//! - exec operands are [deps tokens...] + [body operands...] with the
//!   `async-deps-count` attr marking the boundary.
//! - async.value-typed values carry the underlying buffer NdType.
//! - mlir::OpBuilder::clone = async_scheduling::clone_op_into_block_pub
//!   (the deep clone with the IRMapping).
//!
//! State layout: the C++ class holds `_depsInfo/_aliasInfo/_scan` by
//! reference; the Rust struct carries ONLY the mutable spill state and
//! every method takes the analyses + IR as parameters (the borrow
//! discipline — the call sites mirror the C++ member call order).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::vpux::core::aliases_info::AliasesInfo;
use crate::vpux::core::async_deps_info::AsyncDepsInfo;
use crate::vpux::core::feasible_memory_scheduler::{EOpType, ScheduledOp};
use crate::vpux::core::linear_scan::{LinearScan, LinearScanHandler};
use crate::vpux::ir::types::MemoryKind;

/// The spill buffers take the scan's default CMX alignment
/// (feasible_allocation.cpp:663 vpux::DEFAULT_CMX_ALIGNMENT).
const DEFAULT_CMX_ALIGNMENT: u64 = 64;
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};

/// feasible_memory_scheduler_spilling.hpp:20.
pub const SPILL_READ_OP_NAME_SUFFIX: &str = "spill_read_";
/// feasible_memory_scheduler_spilling.hpp:21.
pub const SPILL_WRITE_OP_NAME_SUFFIX: &str = "spill_write_";

/// getExecInnerOp (cpp:21-33) — the first non-pure-view op in the
/// exec's body.
pub fn get_exec_inner_op(ctx: &IrContext, exec: OpId) -> OpId {
    let body = ctx.exec_body_block(exec);
    let mut inner_op: Option<OpId> = None;
    for &op in &ctx.block(body).ops {
        if crate::vpux::backend::vpux_ip::ops::is_pure_view_op(ctx, op) {
            continue;
        }
        inner_op = Some(op);
        break;
    }
    inner_op.expect("No inner op located for exec")
}

/// The exec's body results (getBodyResults — results[1..] on this
/// substrate, the leading token slot excluded).
fn body_results(ctx: &IrContext, exec: OpId) -> Vec<ValueId> {
    ctx.op(exec).results[1..].to_vec()
}

/// ExecuteOp::getBodyOperands (async-deps-count convention).
fn exec_body_operands(ctx: &IrContext, exec: OpId) -> Vec<ValueId> {
    let n = match ctx.get_attr(exec, "async-deps-count") {
        Some(Attribute::Int { value, .. }) => *value as usize,
        _ => 0,
    };
    ctx.op(exec).operands[n.min(ctx.op(exec).operands.len())..].to_vec()
}

/// appendLoc(loc, suffix, idx) — the spill-name locations.
fn append_spill_loc(loc: &Option<String>, suffix: &str, idx: usize) -> Option<String> {
    Some(format!(
        "{}{}{}",
        loc.clone().unwrap_or_default(),
        suffix,
        idx
    ))
}

/// getCompactSize — the substrate's total alloc size (no distributed
/// buffers on the spill path).
fn compact_size(ctx: &IrContext, v: ValueId) -> u64 {
    ctx.value_type(v).total_alloc_size()
}

/// SpillWriteInfo (hpp) — one materialized spill write.
#[derive(Clone)]
struct SpillWriteInfo {
    spilled_buffer: ValueId,
    exec_op: OpId,
    spill_id: i64,
}

/// The pass state (the C++ members that are not analysis references).
pub struct FeasibleMemorySchedulerSpilling {
    mem_kind: MemoryKind,
    second_lvl_mem_kind: MemoryKind,
    /// _spillId (hpp) — the incrementing spill counter.
    spill_id: i64,
    /// _spillWriteInfoVec.
    spill_write_info_vec: Vec<SpillWriteInfo>,
    /// _bufferReplacementAfterSpillRead — insertion-ordered pairs
    /// (original, replacement); updateBufferReplacementMap mutates in
    /// place (a Vec, not a map, preserves the C++ pair-update order).
    buffer_replacement_after_spill_read: Vec<(ValueId, ValueId)>,
    /// _reReadDataInRoot — op indices whose spill read became a
    /// re-read.
    re_read_data_in_root: BTreeSet<usize>,
    /// _spillOptRootBufferAllocated (optimizeDataOpsSpills).
    spill_opt_root_buffer_allocated: BTreeSet<ValueId>,
    /// _allocOpInsertionPoint (insertSpillDmaOps).
    alloc_op_insertion_point: Option<OpId>,
}

impl FeasibleMemorySchedulerSpilling {
    /// The ctor (cpp:39-52).
    pub fn new(mem_kind: MemoryKind, second_lvl_mem_kind: MemoryKind) -> Self {
        FeasibleMemorySchedulerSpilling {
            mem_kind,
            second_lvl_mem_kind,
            spill_id: 0,
            spill_write_info_vec: vec![],
            buffer_replacement_after_spill_read: vec![],
            re_read_data_in_root: BTreeSet::new(),
            spill_opt_root_buffer_allocated: BTreeSet::new(),
            alloc_op_insertion_point: None,
        }
    }

    // ------------------------------------------------------------------
    // (1) removeComputeOpRelocationSpills (cpp:68-472)
    // ------------------------------------------------------------------

    /// Optimize immediate spilling of computeOps output that happens
    /// as a buffer relocation: a COMPUTEOP -> SPILL_WRITE -> SPILL_READ
    /// sequence at adjacent times collapses to the COMPUTEOP writing
    /// the SPILL_READ's final range directly (cpp:54-67).
    pub fn remove_compute_op_relocation_spills(
        &mut self,
        ctx: &mut IrContext,
        deps: &mut AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        scheduled_ops: &mut Vec<ScheduledOp>,
    ) {
        // cpp:72-89 — opIndex → sched index for ORIGINAL ops (built
        // lazily on first use).
        let mut op_index_to_sched_id: HashMap<usize, usize> = HashMap::new();
        let find_sched_index = |op_index: usize,
                                op_index_to_sched_id: &mut HashMap<usize, usize>,
                                scheduled_ops: &[ScheduledOp]|
         -> Option<usize> {
            if op_index_to_sched_id.is_empty() {
                for (sched_index, sop) in scheduled_ops.iter().enumerate() {
                    if sop.is_original_op() {
                        op_index_to_sched_id.insert(sop.op, sched_index);
                    }
                }
            }
            op_index_to_sched_id.get(&op_index).copied()
        };

        // cpp:92-106 — find compute spill write ops + their read counts
        let mut compute_spill_write_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut spill_read_count: HashMap<usize, usize> = HashMap::new();
        for op_index in 0..scheduled_ops.len() {
            let sop = &scheduled_ops[op_index];
            if sop.is_spill_write() && !sop.is_data_op {
                // single-output check (cpp:99-101)
                let exec = deps.get_execute_op_at_index(sop.op);
                if body_results(ctx, exec).len() > 1 {
                    continue;
                }
                compute_spill_write_map
                    .entry(sop.op)
                    .or_default()
                    .push(op_index);
            } else if sop.is_spill_read() && compute_spill_write_map.contains_key(&sop.op) {
                *spill_read_count.entry(sop.op).or_insert(0) += 1;
            }
        }

        let mut operation_indexes_to_remove: Vec<usize> = vec![];
        for (&spill_op_idx, spill_write_indices) in &compute_spill_write_map {
            // cpp:110-113 — skip when no matching read or multiple reads
            if spill_read_count.get(&spill_op_idx).copied().unwrap_or(0) != 1 {
                continue;
            }
            for &op_index in spill_write_indices {
                let spill_write_index = op_index;
                let mut orig_op_index: Option<usize> = None;
                let mut prev_time: Option<usize> = None;
                let mut prev_time_first_op_index = 0usize;
                let mut spill_read_index: Option<usize> = None;
                let mut next_time: Option<usize> = None;

                // cpp:125-148 — search backwards for the ORIGINAL op at
                // the closest previous time
                let mut prev_op_idx = op_index as i64 - 1;
                while prev_op_idx >= 0 {
                    let pi = prev_op_idx as usize;
                    let sop = &scheduled_ops[pi];
                    if prev_time.is_none()
                        && sop.cycle_begin < scheduled_ops[spill_write_index].cycle_begin
                    {
                        prev_time = Some(sop.cycle_begin);
                    }
                    if let Some(pt) = prev_time {
                        if sop.cycle_begin < pt {
                            // the COMPUTEOP -> SPILL_WRITE sequence is
                            // not adjacent in time
                            prev_time_first_op_index = pi + 1;
                            break;
                        }
                        if sop.op == scheduled_ops[spill_write_index].op && sop.is_original_op() {
                            orig_op_index = Some(pi);
                        }
                    }
                    prev_op_idx -= 1;
                }
                if orig_op_index.is_none() {
                    continue;
                }

                // cpp:157-176 — search forward for the SPILL_READ at the
                // closest next time
                for i in op_index + 1..scheduled_ops.len() {
                    let sop = &scheduled_ops[i];
                    if next_time.is_none()
                        && sop.cycle_begin > scheduled_ops[spill_write_index].cycle_begin
                    {
                        next_time = Some(sop.cycle_begin);
                    }
                    if let Some(nt) = next_time {
                        if sop.cycle_begin > nt {
                            break;
                        }
                        if sop.op == scheduled_ops[spill_write_index].op {
                            spill_read_index = Some(i);
                            break;
                        }
                    }
                }
                if spill_read_index.is_none() {
                    continue;
                }
                let spill_read_idx = spill_read_index.unwrap();

                // cpp:183-233 — check no op between depends on the range
                // later assigned to the SPILL_READ output
                let res_begin = scheduled_ops[spill_read_idx].output_resource_info[0].begin;
                let res_end = scheduled_ops[spill_read_idx].output_resource_info[0].end - 1;
                let mut range_used = false;
                for i in prev_time_first_op_index..spill_read_idx {
                    if i == spill_write_index {
                        continue;
                    }
                    let ranges_used = |sos: &ScheduledOp| -> bool {
                        for r in 0..sos.input_resource_info.len() {
                            let beg = sos.input_resource_info[r].begin;
                            let end = sos.input_resource_info[r].end - 1;
                            if (beg <= res_begin && res_end <= end)
                                || (res_begin <= beg && beg <= res_end)
                                || (res_begin <= end && end <= res_end)
                            {
                                return true;
                            }
                        }
                        false
                    };
                    if !scheduled_ops[i].input_resource_info.is_empty()
                        && ranges_used(&scheduled_ops[i])
                    {
                        range_used = true;
                        break;
                    }
                    let mut out_used = false;
                    for r in 0..scheduled_ops[i].output_resource_info.len() {
                        if Some(i) == orig_op_index
                            && scheduled_ops[i].output_resource_info[r].buffer
                                == scheduled_ops[spill_read_idx].output_resource_info[0].buffer
                        {
                            continue;
                        }
                        let beg = scheduled_ops[i].output_resource_info[r].begin;
                        let end = scheduled_ops[i].output_resource_info[r].end - 1;
                        if (beg <= res_begin && res_end <= end)
                            || (res_begin <= beg && beg <= res_end)
                            || (res_begin <= end && end <= res_end)
                        {
                            out_used = true;
                            break;
                        }
                    }
                    if out_used {
                        range_used = true;
                        break;
                    }
                }
                if range_used {
                    continue;
                }

                let spill_buf = scheduled_ops[spill_read_idx].output_resource_info[0].buffer;

                // cpp:247-285 — the op must be the sole owner of the full
                // buffer (a LayerOpInterface output whose root is the
                // spill buffer with the same compact size)
                let orig_op = scheduled_ops[orig_op_index.unwrap()].clone();
                let orig_exec_op = deps.get_execute_op_at_index(orig_op.op);
                let mut operation_owns_buffer = true;
                let body = ctx.exec_body_block(orig_exec_op);
                for &op in &ctx.block(body).ops {
                    let layer_outputs: Vec<ValueId> = if is_layer_op(ctx, op) {
                        ctx.op(op).results.clone()
                    } else {
                        continue;
                    };
                    for output in layer_outputs {
                        if ctx.value_type(output).mem_kind != self.mem_kind {
                            continue;
                        }
                        let root_buffer = aliases.get_root(output);
                        if root_buffer != spill_buf {
                            continue;
                        }
                        if compact_size(ctx, root_buffer) != compact_size(ctx, output) {
                            operation_owns_buffer = false;
                        }
                        break;
                    }
                }
                if !operation_owns_buffer {
                    continue;
                }

                // cpp:287-306 — collect the addresses other users hold
                // on the spill buffer
                let mut address_for_other_users: BTreeMap<usize, Vec<ValueId>> = BTreeMap::new();
                for &alias in aliases.get_all_aliases(spill_buf) {
                    let defining = ctx.defining_op(alias);
                    let other_user_exec_op = match defining {
                        Some(d)
                            if ctx.op(d).name.dialect == "async"
                                && ctx.op(d).name.op == "execute" =>
                        {
                            d
                        }
                        _ => continue,
                    };
                    if other_user_exec_op == orig_exec_op {
                        continue;
                    }
                    let other_idx = AsyncDepsInfo::get_index(ctx, other_user_exec_op);
                    let Some(sched_op_id) =
                        find_sched_index(other_idx, &mut op_index_to_sched_id, scheduled_ops)
                    else {
                        continue;
                    };
                    let sop = &scheduled_ops[sched_op_id];
                    for resource_idx in 0..sop.output_resource_info.len() {
                        if sop.output_resource_info[resource_idx].buffer == spill_buf {
                            address_for_other_users
                                .entry(sop.output_resource_info[resource_idx].begin)
                                .or_default()
                                .push(spill_buf);
                        }
                    }
                }

                // cpp:308-326 — multiple offsets: the accuracy-issue
                // case, skip
                if address_for_other_users.len() > 1 {
                    continue;
                }

                // cpp:338-369 — the spill buffer may have multiple write
                // users; skip when shared with a LATER producer
                let mut has_shared_output_buffer = false;
                let spill_root_buffer = aliases.get_root(spill_buf);
                for &alias in aliases.get_all_aliases(spill_root_buffer).iter() {
                    let defining = ctx.defining_op(alias);
                    let input_exec_op = match defining {
                        Some(d)
                            if ctx.op(d).name.dialect == "async"
                                && ctx.op(d).name.op == "execute" =>
                        {
                            d
                        }
                        _ => continue,
                    };
                    if input_exec_op == orig_exec_op {
                        continue;
                    }
                    let input_inner_op = get_exec_inner_op(ctx, input_exec_op);
                    for &output in &ctx.op(input_inner_op).results {
                        if spill_root_buffer == aliases.get_root(output) {
                            let input_op_id = AsyncDepsInfo::get_index(ctx, input_exec_op);
                            if let Some(sched_op_id) = find_sched_index(
                                input_op_id,
                                &mut op_index_to_sched_id,
                                scheduled_ops,
                            ) {
                                if orig_op.cycle_begin >= scheduled_ops[sched_op_id].cycle_end {
                                    has_shared_output_buffer = true;
                                    break;
                                }
                            }
                        }
                    }
                    if has_shared_output_buffer {
                        break;
                    }
                }

                // cpp:371-457 — assign the SPILL_READ's range to the
                // ORIGINAL op's matching output
                let mut found_matching_buffer = false;
                let mut remove_spill_ops = false;
                for i in 0..orig_op.output_resource_info.len() {
                    if orig_op.output_resource_info[i].buffer != spill_buf {
                        continue;
                    }
                    // eltwise-inplace check (cpp:378-385)
                    let mut is_inplace_op = false;
                    for j in 0..orig_op.input_resource_info.len() {
                        if orig_op.input_resource_info[j].buffer == spill_buf {
                            is_inplace_op = true;
                            break;
                        }
                    }

                    if is_inplace_op || !has_shared_output_buffer {
                        remove_spill_ops = true;
                        let rr = scheduled_ops[spill_read_idx].output_resource_info[0].clone();
                        scheduled_ops[orig_op_index.unwrap()].output_resource_info[i].begin =
                            rr.begin;
                        scheduled_ops[orig_op_index.unwrap()].output_resource_info[i].end = rr.end;
                    }

                    // cpp:396-445 — the inplace arm: a NEW output buffer
                    // (the old one is also the op's input)
                    if is_inplace_op {
                        let alloc_point = deps.get_execute_op_at_index(scheduled_ops[0].op);
                        let orig_exec_inner_op = get_exec_inner_op(ctx, orig_exec_op);
                        if ctx.op(orig_exec_inner_op).name.dialect == "VPUIP"
                            && ctx.op(orig_exec_inner_op).name.op == "NCEClusterTask"
                        {
                            ctx.remove_attr(orig_exec_inner_op, "isInplace");
                        }
                        // clone the spill buffer's defining op as the
                        // replacement buffer
                        let defining = ctx
                            .defining_op(spill_buf)
                            .expect("spill buffer has a defining op");
                        let ty = ctx.value_type(spill_buf).clone();
                        let new_buffer_op = create_op_at(
                            ctx,
                            ctx.op(defining).name.clone(),
                            vec![],
                            vec![ty],
                            append_spill_loc(&ctx.op(defining).loc.clone(), "", 0)
                                .map(|l| format!("{l}_replace_spill")),
                            InsertPos::Before(alloc_point),
                        );
                        for (k, v) in ctx.op(defining).attrs.clone() {
                            if k != "async-deps-index" {
                                ctx.set_attr(new_buffer_op, &k, v);
                            }
                        }
                        let new_buffer_result = ctx.op(new_buffer_op).results[0];
                        scan.handler_mut().register_size_raw(
                            new_buffer_result,
                            ctx.value_type(new_buffer_result).total_alloc_size(),
                        );
                        scan.handler_mut()
                            .register_alignment(new_buffer_result, DEFAULT_CMX_ALIGNMENT);

                        // update the scheduled op's buffer
                        scheduled_ops[orig_op_index.unwrap()].output_resource_info[i].buffer =
                            new_buffer_result;

                        // re-point the inner op's operands
                        let operands = ctx.op(orig_exec_inner_op).operands.clone();
                        for (operand_index, &operand) in operands.iter().enumerate() {
                            if operand == spill_buf {
                                ctx.set_operand(
                                    orig_exec_inner_op,
                                    operand_index,
                                    new_buffer_result,
                                );
                            }
                        }

                        // aliases updates (cpp:423-429)
                        let inner_result = ctx.op(orig_exec_inner_op).results[0];
                        aliases.remove_alias(inner_result);
                        aliases.remove_alias(body_results(ctx, orig_exec_op)[0]);
                        aliases.add_alias(ctx, new_buffer_result, new_buffer_result);
                        aliases.add_alias(
                            ctx,
                            new_buffer_result,
                            body_results(ctx, orig_exec_op)[0],
                        );
                        aliases.add_alias(ctx, new_buffer_result, inner_result);

                        // configure the address (cpp:433)
                        scan.handler_mut().set_address(
                            new_buffer_result,
                            scheduled_ops[orig_op_index.unwrap()].output_resource_info[i].begin
                                as u64,
                        );
                        // restore other users' addresses (cpp:440-444)
                        for (address, buffers) in &address_for_other_users {
                            for &buffer in buffers {
                                scan.handler_mut().set_address(buffer, *address as u64);
                            }
                        }
                    }
                    found_matching_buffer = true;
                    break;
                }
                assert!(
                    found_matching_buffer,
                    "Matching buffer not found for relocation spilling optimization"
                );

                if remove_spill_ops {
                    operation_indexes_to_remove.push(spill_write_index);
                    operation_indexes_to_remove.push(spill_read_idx);
                }
            }
        }

        // cpp:461-471 — remove in reverse order
        if operation_indexes_to_remove.is_empty() {
            return;
        }
        operation_indexes_to_remove.sort_unstable();
        for op_index in operation_indexes_to_remove.into_iter().rev() {
            scheduled_ops.remove(op_index);
        }
    }

    // ------------------------------------------------------------------
    // (2) identifyDataOpsWithInputOverwrite (cpp:497-587)
    // ------------------------------------------------------------------

    fn identify_data_ops_with_input_overwrite(scheduled_ops: &[ScheduledOp]) -> HashSet<usize> {
        // cpp:499-505
        let mut data_ops_with_input_resources: HashMap<usize, (usize, usize, usize, usize)> =
            HashMap::new();
        for (op_index, sop) in scheduled_ops.iter().enumerate() {
            if sop.is_original_op() && sop.is_data_op && !sop.input_resource_info.is_empty() {
                data_ops_with_input_resources.insert(
                    sop.op,
                    (
                        op_index,
                        sop.cycle_begin,
                        sop.cycle_end,
                        sop.op_type as usize,
                    ),
                );
            }
        }
        if data_ops_with_input_resources.is_empty() {
            return HashSet::new();
        }

        // cpp:513-584
        let mut legal: HashSet<usize> = HashSet::new();
        let mut illegal: HashSet<usize> = HashSet::new();
        for op_index in (0..scheduled_ops.len()).rev() {
            let sop = &scheduled_ops[op_index];
            if !(sop.is_spill_write() || sop.is_spill_read()) || !sop.is_data_op {
                continue;
            }
            if legal.contains(&sop.op) || illegal.contains(&sop.op) {
                continue;
            }
            if !data_ops_with_input_resources.contains_key(&sop.op) {
                continue;
            }
            let parent_index = data_ops_with_input_resources[&sop.op].0;
            let parent = &scheduled_ops[parent_index];

            let mut legal_optimization = true;
            // cpp:530-576 — note: spill read can also overwrite the input
            for nested_op_index in (0..op_index + 1).rev() {
                let nested = &scheduled_ops[nested_op_index];
                if nested.is_original_op() && nested.op == sop.op {
                    break;
                }
                for in_resource in 0..parent.input_resource_info.len() {
                    let res_begin = parent.input_resource_info[in_resource].begin;
                    let res_end = parent.input_resource_info[in_resource].end;
                    let mut range_used = false;
                    for r in 0..nested.input_resource_info.len() {
                        let beg = nested.input_resource_info[r].begin;
                        let end = nested.input_resource_info[r].end - 1;
                        if (beg <= res_begin && res_end <= end)
                            || (res_begin <= beg && beg <= res_end)
                            || (res_begin <= end && end <= res_end)
                        {
                            range_used = true;
                            break;
                        }
                    }
                    if !range_used {
                        for r in 0..nested.output_resource_info.len() {
                            let beg = nested.output_resource_info[r].begin;
                            let end = nested.output_resource_info[r].end - 1;
                            if (beg <= res_begin && res_end <= end)
                                || (res_begin <= beg && beg <= res_end)
                                || (res_begin <= end && end <= res_end)
                            {
                                range_used = true;
                                break;
                            }
                        }
                    }
                    if range_used {
                        legal_optimization = false;
                        break;
                    }
                }
                if !legal_optimization {
                    break;
                }
            }
            if legal_optimization {
                legal.insert(sop.op);
            } else {
                illegal.insert(sop.op);
            }
        }
        illegal
    }

    // ------------------------------------------------------------------
    // (3) isStridedSubView / hasSubViewInBody (cpp:589-697)
    // ------------------------------------------------------------------

    /// isStridedSubView (cpp:589-642) — a SubView splitting a dimension
    /// other than the highest memory dimension with data.
    fn is_strided_sub_view(ctx: &IrContext, sub_view_op: OpId) -> bool {
        let result = ctx.op(sub_view_op).results[0];
        let nd_type = ctx.value_type(result);
        let dims_order = &nd_type.order;
        if dims_order.num_dims() == 0 {
            return false;
        }
        let source = ctx.op(sub_view_op).operands[0];
        let source_nd = ctx.value_type(source);
        let source_shape = source_nd.shape.raw();

        let static_offsets = ctx
            .get_attr(sub_view_op, "static_offsets")
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .unwrap_or_default();
        let static_sizes = ctx
            .get_attr(sub_view_op, "static_sizes")
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .unwrap_or_default();

        // cpp:613-621 — the highest (outermost) memory dim with data
        let mut highest_mem_dim_with_data = 0usize;
        for mem_dim_idx in 0..dims_order.num_dims() {
            let Ok(logical_dim) =
                dims_order.to_dim(crate::vpux::ir::types::MemDim(mem_dim_idx as i64))
            else {
                continue;
            };
            if source_shape[logical_dim.0 as usize] > 1 {
                highest_mem_dim_with_data = mem_dim_idx;
                break;
            }
        }

        // cpp:623-641
        for dim in 0..static_offsets.len() {
            let is_split = static_offsets[dim] != 0 || static_sizes[dim] != source_shape[dim];
            if !is_split {
                continue;
            }
            let Ok(mem_dim) = dims_order.to_mem_dim(crate::vpux::ir::types::Dim(dim as i64)) else {
                continue;
            };
            if mem_dim.0 as usize != highest_mem_dim_with_data {
                return true;
            }
        }
        false
    }

    /// hasSubViewInBody (cpp:649-697).
    fn has_sub_view_in_body(&self, ctx: &IrContext, exec: OpId, aliases: &AliasesInfo) -> bool {
        let body = ctx.exec_body_block(exec);
        for &op in &ctx.block(body).ops {
            let n = &ctx.op(op).name;
            if !(n.dialect == "VPUIP" && n.op == "SubView") {
                continue;
            }
            // skip sources outside the target memory space (cpp:657-663)
            let source = ctx.op(op).operands[0];
            if ctx.value_type(source).mem_kind != self.mem_kind {
                continue;
            }
            if Self::is_strided_sub_view(ctx, op) {
                return true;
            }
            // cpp:671-694 — another exec subviewing the same root with a
            // different region
            let root_buffer = aliases.get_root(source);
            let current_offsets = ctx
                .get_attr(op, "static_offsets")
                .and_then(|a| a.as_int_array())
                .map(|v| v.to_vec())
                .unwrap_or_default();
            let current_sizes = ctx
                .get_attr(op, "static_sizes")
                .and_then(|a| a.as_int_array())
                .map(|v| v.to_vec())
                .unwrap_or_default();
            for &alias in aliases.get_all_aliases(root_buffer) {
                let other = match ctx.defining_op(alias) {
                    Some(d)
                        if ctx.op(d).name.dialect == "VPUIP" && ctx.op(d).name.op == "SubView" =>
                    {
                        d
                    }
                    _ => continue,
                };
                let defining_exec = ctx.parent_of_type(other, "async", "execute");
                match defining_exec {
                    Some(e) if e != exec => {}
                    _ => continue,
                }
                let other_offsets = ctx
                    .get_attr(other, "static_offsets")
                    .and_then(|a| a.as_int_array())
                    .map(|v| v.to_vec())
                    .unwrap_or_default();
                let other_sizes = ctx
                    .get_attr(other, "static_sizes")
                    .and_then(|a| a.as_int_array())
                    .map(|v| v.to_vec())
                    .unwrap_or_default();
                if current_offsets != other_offsets || current_sizes != other_sizes {
                    return true;
                }
            }
        }
        false
    }

    // ------------------------------------------------------------------
    // (4) optimizeDataOpsSpills (cpp:720-1010)
    // ------------------------------------------------------------------

    pub fn optimize_data_ops_spills(
        &mut self,
        ctx: &mut IrContext,
        deps: &mut AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        scheduled_ops: &mut Vec<ScheduledOp>,
    ) {
        let illegal_data_ops = Self::identify_data_ops_with_input_overwrite(scheduled_ops);

        // cpp:729-766 — the spill tree per data op: [orig index, spill
        // indices...]
        let mut data_op_spill_tree: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for op_index in 0..scheduled_ops.len() {
            let sop = &scheduled_ops[op_index];
            if !(sop.is_spill_write() || sop.is_spill_read()) || !sop.is_data_op {
                continue;
            }
            let exec = deps.get_execute_op_at_index(sop.op);
            if body_results(ctx, exec).len() > 1 {
                continue;
            }
            if illegal_data_ops.contains(&sop.op) {
                continue;
            }
            if let Some(tree) = data_op_spill_tree.get_mut(&sop.op) {
                tree.push(op_index);
            } else {
                // cpp:750-763 — find the ORIGINAL op
                let mut orig_op_index = op_index as i64 - 1;
                let mut found = false;
                while orig_op_index >= 0 {
                    let sched_orig = &scheduled_ops[orig_op_index as usize];
                    if sched_orig.is_original_op() && sched_orig.op == sop.op {
                        data_op_spill_tree
                            .entry(sop.op)
                            .or_default()
                            .push(orig_op_index as usize);
                        data_op_spill_tree.entry(sop.op).or_default().push(op_index);
                        found = true;
                        break;
                    }
                    orig_op_index -= 1;
                }
                assert!(
                    found,
                    "Unable to find in scheduled ops original operation for a given spill op"
                );
            }
        }
        if data_op_spill_tree.is_empty() {
            return;
        }

        // cpp:784-807 — root buffer → producer indices (built on first
        // use); cpp:823-848 — hasEarlierProducerForRoot. Free fns (the
        // C++ lambdas capture the analyses by reference).
        fn producers_for_root(
            root: ValueId,
            root_buffer_to_producer: &mut HashMap<ValueId, Vec<usize>>,
            scheduled_ops: &[ScheduledOp],
            aliases: &AliasesInfo,
        ) -> Vec<usize> {
            if root_buffer_to_producer.is_empty() {
                for (sched_op_idx, sop) in scheduled_ops.iter().enumerate() {
                    for res in &sop.output_resource_info {
                        let producer_root = aliases.get_root(res.buffer);
                        root_buffer_to_producer
                            .entry(producer_root)
                            .or_default()
                            .push(sched_op_idx);
                    }
                }
            }
            root_buffer_to_producer
                .get(&root)
                .cloned()
                .unwrap_or_default()
        }

        fn has_earlier_producer_for_root(
            spill_write_op_idx: usize,
            buffer: ValueId,
            root_buffer_to_producer: &mut HashMap<ValueId, Vec<usize>>,
            scheduled_ops: &[ScheduledOp],
            aliases: &AliasesInfo,
        ) -> bool {
            let root_buffer = aliases.get_root(buffer);
            let producer_op = scheduled_ops[spill_write_op_idx].op;
            let producer_op_indexes =
                producers_for_root(root_buffer, root_buffer_to_producer, scheduled_ops, aliases);
            assert!(
                !producer_op_indexes.is_empty(),
                "No producer found for buffer"
            );
            for sched_op_idx in producer_op_indexes {
                if sched_op_idx >= spill_write_op_idx {
                    continue;
                }
                if scheduled_ops[sched_op_idx].op == producer_op {
                    continue;
                }
                return true;
            }
            false
        }

        let mut root_buffer_to_producer: HashMap<ValueId, Vec<usize>> = HashMap::new();

        // cpp:853-999
        let mut operation_indexes_to_remove: Vec<usize> = vec![];
        for data_op_spill_indexes in data_op_spill_tree.values() {
            for i in 0..data_op_spill_indexes.len() - 1 {
                if scheduled_ops[data_op_spill_indexes[i]].is_spill_write() {
                    continue;
                }
                if !scheduled_ops[data_op_spill_indexes[i + 1]].is_spill_write() {
                    continue;
                }
                let orig_or_spill_read_op_index = data_op_spill_indexes[i];
                let next_spill_write_op_index = data_op_spill_indexes[i + 1];
                assert!(orig_or_spill_read_op_index < next_spill_write_op_index);

                // cpp:870-916 — is the buffer used in between?
                let mut is_buffer_used_as_argument = false;
                let mut is_buffer_used_as_result = false;
                let mut is_buffer_subset = false;
                let buffer =
                    scheduled_ops[orig_or_spill_read_op_index].output_resource_info[0].buffer;
                let buffer_size = ctx.value_type(buffer).total_alloc_size();
                for sched_op_idx in orig_or_spill_read_op_index + 1..next_spill_write_op_index {
                    let exec = deps.get_execute_op_at_index(scheduled_ops[sched_op_idx].op);
                    // inputs (cpp:881-895)
                    for &operand in &ctx.op(exec).operands {
                        let ty = ctx.value_type(operand);
                        if ty.mem_kind != self.mem_kind {
                            continue;
                        }
                        // async.value operands are exec results on this
                        // substrate
                        let is_async_value = matches!(
                            ctx.value(operand).def,
                            crate::vpux::ir::ValueDef::OpResult { op: d, index } if {
                                let dd = ctx.op(d);
                                index >= 1 && dd.name.dialect == "async" && dd.name.op == "execute"
                            }
                        );
                        if !is_async_value {
                            continue;
                        }
                        if aliases.get_root(operand) == buffer {
                            if buffer_size != ty.total_alloc_size() {
                                is_buffer_subset = true;
                            }
                            is_buffer_used_as_argument = true;
                            break;
                        }
                    }
                    // outputs (cpp:896-911)
                    for &res in &body_results(ctx, exec) {
                        let res_type = ctx.value_type(res);
                        if res_type.mem_kind != self.mem_kind {
                            continue;
                        }
                        if aliases.get_root(res) == buffer {
                            is_buffer_used_as_result = true;
                            break;
                        }
                    }
                    if is_buffer_used_as_argument && is_buffer_used_as_result {
                        break;
                    }
                }

                let is_buffer_used = is_buffer_used_as_argument || is_buffer_used_as_result;
                // cpp:919-923
                if has_earlier_producer_for_root(
                    next_spill_write_op_index,
                    buffer,
                    &mut root_buffer_to_producer,
                    scheduled_ops,
                    aliases,
                ) {
                    continue;
                }

                if !is_buffer_used {
                    // cpp:927-956 — unused spilling buffer: remove the
                    // pair; a following read becomes the ORIGINAL
                    operation_indexes_to_remove.push(orig_or_spill_read_op_index);
                    operation_indexes_to_remove.push(next_spill_write_op_index);
                    if scheduled_ops[orig_or_spill_read_op_index].is_original_op() {
                        for j in i + 2..data_op_spill_indexes.len() {
                            let next_spill_read_index = data_op_spill_indexes[j];
                            if scheduled_ops[next_spill_read_index].is_spill_read() {
                                let new_type = scheduled_ops[orig_or_spill_read_op_index].op_type;
                                scheduled_ops[next_spill_read_index].op_type = new_type;
                                if !scheduled_ops[orig_or_spill_read_op_index]
                                    .input_resource_info
                                    .is_empty()
                                {
                                    assert!(
                                        scheduled_ops[next_spill_read_index]
                                            .input_resource_info
                                            .is_empty(),
                                        "Spill read expected to have no active resources"
                                    );
                                    let moved = scheduled_ops[orig_or_spill_read_op_index]
                                        .input_resource_info
                                        .clone();
                                    scheduled_ops[next_spill_read_index].input_resource_info =
                                        moved;
                                }
                                break;
                            }
                        }
                    }
                } else if is_buffer_used_as_argument
                    && !is_buffer_used_as_result
                    && !is_buffer_subset
                {
                    // cpp:957-998 — the re-read optimization
                    let spill_op_idx = scheduled_ops[orig_or_spill_read_op_index].op;
                    let op_that_was_spilled = deps.get_execute_op_at_index(spill_op_idx);
                    if self.has_sub_view_in_body(ctx, op_that_was_spilled, aliases) {
                        continue;
                    }
                    // correct the root address (cpp:990-994)
                    if !self.spill_opt_root_buffer_allocated.contains(&buffer) {
                        scan.handler_mut().set_address(
                            buffer,
                            scheduled_ops[orig_or_spill_read_op_index].output_resource_info[0].begin
                                as u64,
                        );
                        self.spill_opt_root_buffer_allocated.insert(buffer);
                    }
                    operation_indexes_to_remove.push(next_spill_write_op_index);
                    self.re_read_data_in_root.insert(spill_op_idx);
                }
            }
        }

        // cpp:1002-1008
        operation_indexes_to_remove.sort_unstable();
        operation_indexes_to_remove.dedup();
        for op_index in operation_indexes_to_remove.into_iter().rev() {
            scheduled_ops.remove(op_index);
        }
    }

    // ------------------------------------------------------------------
    // (5) removeRedundantSpillWrites (cpp:1017-1139)
    // ------------------------------------------------------------------

    pub fn remove_redundant_spill_writes(
        &mut self,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        scheduled_ops: &mut Vec<ScheduledOp>,
    ) {
        // cpp:1024-1055 — the (buffer, op) key map
        let mut spill_buffer_map: HashMap<(ValueId, usize), (usize, usize)> = HashMap::new();
        let mut redundant_spill_write_indexes: BTreeSet<usize> = BTreeSet::new();
        let mut num_spill_writes_to_remove = 0usize;

        for index in 0..scheduled_ops.len() {
            let sop = &scheduled_ops[index];
            if sop.is_spill_write() {
                // cpp:1062-1086
                let spill_buffer = sop.input_resource_info[0].buffer;
                let key = (spill_buffer, sop.op);
                match spill_buffer_map.get(&key) {
                    None => {
                        spill_buffer_map.insert(key, (index, 0));
                    }
                    Some(&(_prev, _)) => {
                        redundant_spill_write_indexes.insert(index);
                        num_spill_writes_to_remove += 1;
                    }
                }
            } else if sop.is_spill_read() {
                // cpp:1087-1099
                let spill_buffer = sop.output_resource_info[0].buffer;
                let key = (spill_buffer, sop.op);
                if let Some(&mut (_, ref mut reads)) = spill_buffer_map.get_mut(&key) {
                    *reads += 1;
                }
            }
        }

        // cpp:1102-1123 — spill writes with no read at all
        for &(spill_write_op_index, reads) in spill_buffer_map.values() {
            if reads > 0 {
                continue;
            }
            redundant_spill_write_indexes.insert(spill_write_op_index);
            num_spill_writes_to_remove += 1;
            // restore the buffer address (cpp:1115-1122)
            let sop = &scheduled_ops[spill_write_op_index];
            let spill_buffer = sop.input_resource_info[0].buffer;
            let allocated_address = sop.input_resource_info[0].begin;
            scan.handler_mut()
                .set_address(spill_buffer, allocated_address as u64);
        }

        if num_spill_writes_to_remove == 0 {
            return;
        }

        // cpp:1132-1138
        for op_index in redundant_spill_write_indexes.into_iter().rev() {
            scheduled_ops.remove(op_index);
        }
    }

    // ------------------------------------------------------------------
    // (6) the shared buffer/user utilities (cpp:1141-1274)
    // ------------------------------------------------------------------

    /// getAsyncResultsForBuffer (cpp:1141-1168).
    fn get_async_results_for_buffer(
        &self,
        ctx: &IrContext,
        op_that_was_spilled: OpId,
        buffer: ValueId,
        aliases: &AliasesInfo,
    ) -> Vec<ValueId> {
        let mut buffers_to_check = vec![buffer];
        // search replacements (cpp:1149-1153)
        for &(original, replacement) in &self.buffer_replacement_after_spill_read {
            if replacement == buffer {
                buffers_to_check.push(original);
            }
        }
        let mut async_results = vec![];
        for buffer_to_check in buffers_to_check {
            for &buffer_alias in aliases.get_all_aliases(buffer_to_check) {
                if let crate::vpux::ir::ValueDef::OpResult { op: d, index } =
                    ctx.value(buffer_alias).def
                {
                    if d == op_that_was_spilled && index >= 1 {
                        async_results.push(buffer_alias);
                    }
                }
            }
        }
        assert!(
            !async_results.is_empty(),
            "No async result matched for a given buffer"
        );
        async_results
    }

    /// setupBufferMapping (cpp:1177-1186).
    fn setup_buffer_mapping(
        value_mapper: &mut HashMap<ValueId, ValueId>,
        buffer_to_spill: ValueId,
        actual_output_buffer_in_body: Option<ValueId>,
        new_buffer_result: ValueId,
    ) {
        if let Some(actual) = actual_output_buffer_in_body {
            if actual != buffer_to_spill {
                value_mapper.insert(actual, new_buffer_result);
            }
        }
        value_mapper.insert(buffer_to_spill, new_buffer_result);
    }

    /// cloneBodyOperations (cpp:1189-1227).
    fn clone_body_operations(
        ctx: &mut IrContext,
        original_body_block: crate::vpux::ir::BlockId,
        value_mapper: &mut HashMap<ValueId, ValueId>,
        buffer_to_spill: ValueId,
        new_buffer_result: ValueId,
        target: crate::vpux::ir::BlockId,
    ) -> Vec<OpId> {
        let mut cloned_body_ops = vec![];
        for &inner_op in &ctx.block(original_body_block).ops.clone() {
            if ctx.op(inner_op).name.dialect == "async" && ctx.op(inner_op).name.op == "yield" {
                continue;
            }
            // map external operands (cpp:1201-1215)
            let operands = ctx.op(inner_op).operands.clone();
            for operand in operands {
                if matches!(
                    ctx.value(operand).def,
                    crate::vpux::ir::ValueDef::BlockArg { .. }
                ) {
                    continue;
                }
                if let Some(defining_op) = ctx.defining_op(operand) {
                    if ctx.op(defining_op).block == ctx.op(inner_op).block {
                        continue;
                    }
                }
                if operand == buffer_to_spill {
                    value_mapper.insert(operand, new_buffer_result);
                }
            }
            let cloned = crate::vpux::backend::vpux_ip::async_scheduling::clone_op_into_block_pub(
                ctx,
                inner_op,
                target,
                value_mapper,
            );
            cloned_body_ops.push(cloned);
        }
        cloned_body_ops
    }

    /// registerReReadAliases (cpp:1229-1242).
    fn register_re_read_aliases(
        &self,
        ctx: &IrContext,
        aliases: &mut AliasesInfo,
        new_buffer_result: ValueId,
        cloned_body_ops: &[OpId],
        new_exec: OpId,
    ) {
        for &cloned_op in cloned_body_ops {
            if !(ctx.op(cloned_op).name.dialect == "VPUIP" && ctx.op(cloned_op).name.op == "NNDMA")
            {
                continue;
            }
            for &result in &ctx.op(cloned_op).results {
                aliases.add_alias(ctx, new_buffer_result, result);
            }
        }
        aliases.add_alias(ctx, new_buffer_result, body_results(ctx, new_exec)[0]);
    }

    /// copyExecuteOpAttributes (cpp:1244-1252).
    fn copy_execute_op_attributes(ctx: &mut IrContext, source_op: OpId, target_op: OpId) {
        for name in ["VPUIP.executor", "cycleCost"] {
            if let Some(attr) = ctx.get_attr(source_op, name).cloned() {
                ctx.set_attr(target_op, name, attr);
            }
        }
    }

    /// updateBufferReplacementMap (cpp:1254-1267).
    fn update_buffer_replacement_map(
        &mut self,
        buffer_to_spill: ValueId,
        new_buffer_result: ValueId,
    ) {
        let mut replacement_pair_found = false;
        for pair in self.buffer_replacement_after_spill_read.iter_mut() {
            if pair.1 == buffer_to_spill {
                pair.1 = new_buffer_result;
                replacement_pair_found = true;
                break;
            }
        }
        if !replacement_pair_found {
            self.buffer_replacement_after_spill_read
                .push((buffer_to_spill, new_buffer_result));
        }
    }

    /// getBufferFromAsyncResult (cpp:1269-1274).
    fn get_buffer_from_async_result(
        &self,
        _ctx: &IrContext,
        aliases: &AliasesInfo,
        async_result: ValueId,
    ) -> ValueId {
        aliases.get_root(async_result)
    }

    // ------------------------------------------------------------------
    // (7) the spill DMA insertions (cpp:1276-1544)
    // ------------------------------------------------------------------

    /// insertSpillWriteDmaOp (cpp:1276-1359).
    fn insert_spill_write_dma_op(
        &mut self,
        ctx: &mut IrContext,
        deps: &mut AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        op_that_was_spilled: OpId,
        insert_after_exec_op: OpId,
        buffer_to_spill: ValueId,
        allocated_address: usize,
        spill_id: i64,
    ) -> OpId {
        let op_idx = AsyncDepsInfo::get_index(ctx, op_that_was_spilled);
        let spill_write_name_loc = append_spill_loc(
            &ctx.op(op_that_was_spilled).loc.clone(),
            SPILL_WRITE_OP_NAME_SUFFIX,
            op_idx,
        );

        // the spill destination type: the source type in the
        // second-level memory (cpp:1286-1294)
        let mut spill_type = ctx.value_type(buffer_to_spill).clone();
        spill_type.mem_kind = self.second_lvl_mem_kind;

        // update the source buffer's address (cpp:1297-1299)
        scan.handler_mut()
            .set_address(buffer_to_spill, allocated_address as u64);

        // create the DDR buffer (cpp:1302-1319) — clone the source
        // alloc's shape with the swizzling key carried
        let swizzling_key = ctx
            .defining_op(buffer_to_spill)
            .and_then(|d| ctx.get_attr(d, "swizzlingKey").cloned());
        let buffer_name = ctx
            .defining_op(buffer_to_spill)
            .map(|d| ctx.op(d).name.clone())
            .unwrap_or_else(|| OpName::new("memref", "alloc"));
        let insertion_point = self.alloc_op_insertion_point.unwrap();
        let new_buffer_op = create_op_at(
            ctx,
            buffer_name,
            vec![],
            vec![spill_type.clone()],
            spill_write_name_loc.clone(),
            InsertPos::Before(insertion_point),
        );
        if let Some(key) = swizzling_key {
            ctx.set_attr(new_buffer_op, "swizzlingKey", key);
        }
        let new_buffer_result = ctx.op(new_buffer_op).results[0];
        // the substrate's size cache (the C++ getSize computes lazily
        // from the type; ours registers at discovery)
        scan.handler_mut()
            .register_size_raw(new_buffer_result, spill_type.total_alloc_size());
        scan.handler_mut()
            .register_alignment(new_buffer_result, DEFAULT_CMX_ALIGNMENT);

        // aliases (cpp:1322)
        aliases.add_alias(ctx, new_buffer_result, new_buffer_result);

        // the async.execute wrapper (cpp:1325-1328)
        let token_ty =
            crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type();
        let spill_write_exec_op = create_op_at(
            ctx,
            OpName::new("async", "execute"),
            vec![],
            vec![token_ty, spill_type.clone()],
            spill_write_name_loc.clone(),
            InsertPos::After(insert_after_exec_op),
        );
        let region = ctx.create_region(Some(spill_write_exec_op));
        ctx.op_mut(spill_write_exec_op).regions.push(region);
        let body = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(body);

        // the NNDMA + yield (cpp:1332-1339)
        let spill_write_dma_op = create_op_at(
            ctx,
            OpName::new("VPUIP", "NNDMA"),
            vec![buffer_to_spill, new_buffer_result],
            vec![spill_type],
            spill_write_name_loc.clone(),
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(
            spill_write_dma_op,
            "spillId",
            Attribute::Int {
                value: spill_id,
                width: 32,
            },
        );
        let dma_results = ctx.op(spill_write_dma_op).results.clone();
        let yield_op = ctx.create_op(OpName::new("async", "yield"), vec![], vec![]);
        ctx.op_mut(yield_op).operands = dma_results.clone();
        for (i, &v) in dma_results.iter().enumerate() {
            ctx.values[v.0 as usize].uses.insert(
                0,
                crate::vpux::ir::Use {
                    op: yield_op,
                    operand: i,
                },
            );
        }
        ctx.append_to_block(yield_op, body);

        // aliases for the write result (cpp:1341-1343)
        aliases.add_alias(
            ctx,
            new_buffer_result,
            ctx.op(spill_write_dma_op).results[0],
        );
        aliases.add_alias(
            ctx,
            new_buffer_result,
            body_results(ctx, spill_write_exec_op)[0],
        );

        // executor attr (cpp:1345-1350): NNDMA on the DMA_NN executor
        crate::vpux::backend::vpux_ip::ops::set_executor(
            ctx,
            spill_write_exec_op,
            crate::vpux::ir::Attribute::Str("DMA_NN".to_string()),
        );

        // deps map (cpp:1352-1356)
        deps.insert_new_exec_op_to_deps_map(ctx, spill_write_exec_op);
        let spill_write_index = AsyncDepsInfo::get_index(ctx, spill_write_exec_op);
        let spilled_idx = AsyncDepsInfo::get_index(ctx, op_that_was_spilled);
        deps.add_dependency_idx(spilled_idx, spill_write_index);

        spill_write_exec_op
    }

    /// insertReReadDmaOp (cpp:1364-1461) — the deep-copy re-execution
    /// when no matching spill write exists.
    fn insert_re_read_dma_op(
        &mut self,
        ctx: &mut IrContext,
        deps: &mut AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        op_that_was_spilled: OpId,
        buffer_to_spill: ValueId,
        insert_after_exec_op: OpId,
        allocated_address: usize,
    ) -> OpId {
        let op_idx = AsyncDepsInfo::get_index(ctx, op_that_was_spilled);
        let spill_read_name_loc = append_spill_loc(
            &ctx.op(op_that_was_spilled).loc.clone(),
            SPILL_READ_OP_NAME_SUFFIX,
            op_idx,
        );

        let insertion_point = self.alloc_op_insertion_point.unwrap();

        // Step 1: the new output buffer (allocateSpillReadBuffer,
        // async_dialect_utils.cpp:23-37 — same type/attrs as the
        // original)
        let ty = ctx.value_type(buffer_to_spill).clone();
        let defining = ctx.defining_op(buffer_to_spill);
        let buffer_name = defining
            .map(|d| ctx.op(d).name.clone())
            .unwrap_or_else(|| OpName::new("memref", "alloc"));
        let new_buffer_op = create_op_at(
            ctx,
            buffer_name,
            vec![],
            vec![ty.clone()],
            spill_read_name_loc.clone(),
            InsertPos::Before(insertion_point),
        );
        if let Some(d) = defining {
            for (k, v) in ctx.op(d).attrs.clone() {
                if k != "async-deps-index" {
                    ctx.set_attr(new_buffer_op, &k, v);
                }
            }
        }
        let new_buffer_result = ctx.op(new_buffer_op).results[0];
        scan.handler_mut()
            .register_size_raw(new_buffer_result, ty.total_alloc_size());
        scan.handler_mut()
            .register_alignment(new_buffer_result, DEFAULT_CMX_ALIGNMENT);
        aliases.add_alias(ctx, new_buffer_result, new_buffer_result);
        scan.handler_mut()
            .set_address(new_buffer_result, allocated_address as u64);

        // Step 2: the exec params (cpp:1382-1402) — same deps + body
        // operands + result types as the spilled op
        let deps_count = match ctx.get_attr(op_that_was_spilled, "async-deps-count") {
            Some(Attribute::Int { value, .. }) => *value as usize,
            _ => 0,
        };
        let new_dependencies: Vec<ValueId> =
            ctx.op(op_that_was_spilled).operands[..deps_count].to_vec();
        let new_body_operands = exec_body_operands(ctx, op_that_was_spilled);
        let mut exec_result_types = vec![
            crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type(),
        ];
        for &body_result in &body_results(ctx, op_that_was_spilled) {
            exec_result_types.push(ctx.value_type(body_result).clone());
        }
        let mut exec_operands = new_dependencies.clone();
        exec_operands.extend(new_body_operands.iter().copied());
        let new_exec = create_op_at(
            ctx,
            OpName::new("async", "execute"),
            exec_operands,
            exec_result_types,
            spill_read_name_loc.clone(),
            InsertPos::After(insert_after_exec_op),
        );
        let dep_count = new_dependencies.len() as i64;
        ctx.set_attr(
            new_exec,
            "async-deps-count",
            Attribute::Int {
                value: dep_count,
                width: 32,
            },
        );
        let region = ctx.create_region(Some(new_exec));
        ctx.op_mut(new_exec).regions.push(region);
        let new_body_block = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(new_body_block);

        // the async.execute builder's body block args: one per BODY
        // operand (the dep tokens are not args — mlir's builder and the
        // BT-40 append convention). The original body's block args map
        // 1:1 onto them, in capture order — WITHOUT the args the
        // value_mapper zip below is empty and the cloned body ops keep
        // reading the ORIGINAL exec's block args (a cross-exec edge
        // that dangles when BT-51 erases the original).
        for &bod in &new_body_operands {
            ctx.add_block_arg(new_body_block, ctx.value_type(bod).clone());
        }

        // Step 3: clone the body (cpp:1404-1430)
        let original_body_block = ctx.exec_body_block(op_that_was_spilled);
        let mut value_mapper: HashMap<ValueId, ValueId> = HashMap::new();
        // block args map (the deps + body operands)
        {
            let orig_args = ctx.block(original_body_block).args.clone();
            let new_args = ctx.block(new_body_block).args.clone();
            for (&orig_arg, &new_arg) in orig_args.iter().zip(new_args.iter()) {
                value_mapper.insert(orig_arg, new_arg);
            }
        }
        // find the actual output buffer in the body (cpp:1417-1424)
        let mut actual_output_buffer_in_body: Option<ValueId> = None;
        for &inner_op in &ctx.block(original_body_block).ops {
            if ctx.op(inner_op).name.dialect == "VPUIP" && ctx.op(inner_op).name.op == "NNDMA" {
                let operands = ctx.op(inner_op).operands.clone();
                actual_output_buffer_in_body = Some(*operands.last().unwrap());
                break;
            }
        }
        Self::setup_buffer_mapping(
            &mut value_mapper,
            buffer_to_spill,
            actual_output_buffer_in_body,
            new_buffer_result,
        );
        let cloned_body_ops = Self::clone_body_operations(
            ctx,
            original_body_block,
            &mut value_mapper,
            buffer_to_spill,
            new_buffer_result,
            new_body_block,
        );

        // Step 4: the yield (cpp:1432-1445)
        let mut yield_operands: Vec<ValueId> = vec![];
        if let Some(&last_op) = cloned_body_ops.last() {
            yield_operands = ctx.op(last_op).results.clone();
        }
        assert!(
            !yield_operands.is_empty()
                && yield_operands.len() == body_results(ctx, op_that_was_spilled).len(),
            "Mismatch in body results"
        );
        let yield_op = ctx.create_op(OpName::new("async", "yield"), vec![], vec![]);
        ctx.op_mut(yield_op).operands = yield_operands.clone();
        for (i, &v) in yield_operands.iter().enumerate() {
            ctx.values[v.0 as usize].uses.insert(
                0,
                crate::vpux::ir::Use {
                    op: yield_op,
                    operand: i,
                },
            );
        }
        ctx.append_to_block(yield_op, new_body_block);

        // Steps 5-8 (cpp:1447-1458)
        self.register_re_read_aliases(ctx, aliases, new_buffer_result, &cloned_body_ops, new_exec);
        Self::copy_execute_op_attributes(ctx, op_that_was_spilled, new_exec);
        self.update_buffer_replacement_map(buffer_to_spill, new_buffer_result);
        deps.insert_new_exec_op_to_deps_map(ctx, new_exec);
        let new_idx = AsyncDepsInfo::get_index(ctx, new_exec);
        let spilled_idx = AsyncDepsInfo::get_index(ctx, op_that_was_spilled);
        deps.add_dependency_idx(spilled_idx, new_idx);

        new_exec
    }

    /// insertSpillReadDmaOp (cpp:1463-1544).
    fn insert_spill_read_dma_op(
        &mut self,
        ctx: &mut IrContext,
        deps: &mut AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        op_that_was_spilled: OpId,
        buffer_to_spill: ValueId,
        spill_write_exec_op: OpId,
        insert_after_exec_op: OpId,
        allocated_address: usize,
        spill_id: i64,
    ) -> OpId {
        let op_idx = AsyncDepsInfo::get_index(ctx, op_that_was_spilled);
        let spill_read_name_loc = append_spill_loc(
            &ctx.op(op_that_was_spilled).loc.clone(),
            SPILL_READ_OP_NAME_SUFFIX,
            op_idx,
        );

        // the spill write's returned type (cpp:1473-1474)
        let spill_write_result = body_results(ctx, spill_write_exec_op)[0];
        let spill_write_type = ctx.value_type(spill_write_result).clone();

        // the new CMX buffer (cpp:1477-1487)
        let ty = ctx.value_type(buffer_to_spill).clone();
        let defining = ctx.defining_op(buffer_to_spill);
        let buffer_name = defining
            .map(|d| ctx.op(d).name.clone())
            .unwrap_or_else(|| OpName::new("memref", "alloc"));
        let insertion_point = self.alloc_op_insertion_point.unwrap();
        let new_buffer_op = create_op_at(
            ctx,
            buffer_name,
            vec![],
            vec![ty.clone()],
            spill_read_name_loc.clone(),
            InsertPos::Before(insertion_point),
        );
        if let Some(d) = defining {
            for (k, v) in ctx.op(d).attrs.clone() {
                if k != "async-deps-index" {
                    ctx.set_attr(new_buffer_op, &k, v);
                }
            }
        }
        let new_buffer_result = ctx.op(new_buffer_op).results[0];
        scan.handler_mut()
            .register_size_raw(new_buffer_result, ty.total_alloc_size());
        scan.handler_mut()
            .register_alignment(new_buffer_result, DEFAULT_CMX_ALIGNMENT);
        aliases.add_alias(ctx, new_buffer_result, new_buffer_result);
        scan.handler_mut()
            .set_address(new_buffer_result, allocated_address as u64);

        // the replacement map (cpp:1489-1502)
        self.update_buffer_replacement_map(buffer_to_spill, new_buffer_result);

        // the exec wrapper, taking the spill write's result as its body
        // operand (cpp:1504-1513)
        let token_ty =
            crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type();
        let spill_read_exec_op = create_op_at(
            ctx,
            OpName::new("async", "execute"),
            vec![spill_write_result],
            vec![token_ty, ty.clone()],
            spill_read_name_loc.clone(),
            InsertPos::After(insert_after_exec_op),
        );
        ctx.set_attr(
            spill_read_exec_op,
            "async-deps-count",
            Attribute::Int {
                value: 0,
                width: 32,
            },
        );
        let region = ctx.create_region(Some(spill_read_exec_op));
        ctx.op_mut(spill_read_exec_op).regions.push(region);
        let body = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(body);
        let inner_async_arg_for_spill = ctx.add_block_arg(body, spill_write_type);

        // the NNDMA + yield (cpp:1515-1524)
        let spill_read_dma_op = create_op_at(
            ctx,
            OpName::new("VPUIP", "NNDMA"),
            vec![inner_async_arg_for_spill, new_buffer_result],
            vec![ty],
            spill_read_name_loc.clone(),
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(
            spill_read_dma_op,
            "spillId",
            Attribute::Int {
                value: spill_id,
                width: 32,
            },
        );
        let dma_results = ctx.op(spill_read_dma_op).results.clone();
        let yield_op = ctx.create_op(OpName::new("async", "yield"), vec![], vec![]);
        ctx.op_mut(yield_op).operands = dma_results.clone();
        for (i, &v) in dma_results.iter().enumerate() {
            ctx.values[v.0 as usize].uses.insert(
                0,
                crate::vpux::ir::Use {
                    op: yield_op,
                    operand: i,
                },
            );
        }
        ctx.append_to_block(yield_op, body);

        // aliases (cpp:1526-1528)
        aliases.add_alias(ctx, new_buffer_result, ctx.op(spill_read_dma_op).results[0]);
        aliases.add_alias(
            ctx,
            new_buffer_result,
            body_results(ctx, spill_read_exec_op)[0],
        );

        // executor (cpp:1530-1535)
        crate::vpux::backend::vpux_ip::ops::set_executor(
            ctx,
            spill_read_exec_op,
            crate::vpux::ir::Attribute::Str("DMA_NN".to_string()),
        );

        // deps (cpp:1537-1541)
        deps.insert_new_exec_op_to_deps_map(ctx, spill_read_exec_op);
        let read_idx = AsyncDepsInfo::get_index(ctx, spill_read_exec_op);
        let write_idx = AsyncDepsInfo::get_index(ctx, spill_write_exec_op);
        deps.add_dependency_idx(write_idx, read_idx);

        spill_read_exec_op
    }

    // ------------------------------------------------------------------
    // (8) SpillUsersUpdate (cpp:1546-1764)
    // ------------------------------------------------------------------

    /// getViewOpsForMasterBuffer (cpp:1546-1593).
    fn get_view_ops_for_master_buffer(
        ctx: &IrContext,
        aliases: &AliasesInfo,
        buffer_to_spill: ValueId,
        async_result: ValueId,
    ) -> Vec<OpId> {
        let mut view_ops_for_master_buffer: Vec<OpId> = vec![];
        let mut source_alias = async_result;
        loop {
            // *(_aliasInfo.getSources(sourceAlias).begin())
            let sources = aliases.get_sources(source_alias);
            let next = match sources.first() {
                Some(&Some(v)) => v,
                _ => break,
            };
            source_alias = next;
            let source_op = match ctx.defining_op(source_alias) {
                Some(o) => o,
                None => continue,
            };
            if !crate::vpux::backend::vpux_ip::ops::is_pure_view_op(ctx, source_op) {
                continue;
            }
            // ViewLikeOpInterface: operand 0 is the view source
            let view_source = ctx.op(source_op).operands[0];
            let source = aliases.get_root(view_source);
            if source != buffer_to_spill {
                continue;
            }
            // concat ops represent the whole buffer, skip (cpp:1575-1583)
            if ctx.op(source_op).name.dialect == "VPUIP"
                && ctx.op(source_op).name.op == "ConcatView"
            {
                continue;
            }
            view_ops_for_master_buffer.push(source_op);
        }
        // llvm::sort by isBeforeInBlock (cpp:1588-1590)
        view_ops_for_master_buffer.sort_by_key(|&o| ctx.op_index_in_block(o));
        view_ops_for_master_buffer
    }

    /// getUsersOfSpilledOpThatNeedUpdate (cpp:1595-1608).
    fn get_users_of_spilled_op_that_need_update(
        ctx: &IrContext,
        op_that_was_spilled_result: ValueId,
        spill_read_exec_op: OpId,
    ) -> Vec<OpId> {
        let mut users = vec![];
        for user in ctx.users(op_that_was_spilled_result) {
            let is_exec = ctx.op(user).name.dialect == "async" && ctx.op(user).name.op == "execute";
            if is_exec && ctx.op_index_in_block(user) > ctx.op_index_in_block(spill_read_exec_op) {
                users.push(user);
            }
        }
        users
    }

    /// getOperandIndexForSpillResultUser (cpp:1610-1627) — the
    /// async-typed operand index (counting only async.value operands;
    /// on this substrate the token deps occupy the leading slots and
    /// the value operands follow, so the async-operand ordinal equals
    /// the raw operand index minus the deps count).
    fn get_operand_index_for_spill_result_user(
        ctx: &IrContext,
        spill_result_user: OpId,
        spilled_async_result: ValueId,
    ) -> usize {
        let deps_count = match ctx.get_attr(spill_result_user, "async-deps-count") {
            Some(Attribute::Int { value, .. }) => *value as usize,
            _ => 0,
        };
        let mut operand_index = 0usize;
        let mut operand_found = false;
        for (i, &operand) in ctx.op(spill_result_user).operands.iter().enumerate() {
            if i < deps_count {
                continue;
            }
            if operand == spilled_async_result {
                operand_found = true;
                break;
            }
            operand_index += 1;
        }
        assert!(
            operand_found,
            "Unable to find async.ExecOp operand index matching result of op that was spilled"
        );
        operand_index
    }

    /// updateSpillResultUsers (cpp:1629-1643) — replaceAllUsesExcept.
    fn update_spill_result_users(
        ctx: &mut IrContext,
        old_result: ValueId,
        new_result: ValueId,
        spill_read_exec_op: OpId,
    ) {
        let uses: Vec<crate::vpux::ir::Use> = ctx.value(old_result).uses.clone();
        for u in uses {
            let user = u.op;
            let is_exec = ctx.op(user).name.dialect == "async" && ctx.op(user).name.op == "execute";
            let excluded =
                is_exec && ctx.op_index_in_block(user) < ctx.op_index_in_block(spill_read_exec_op);
            if !excluded {
                ctx.set_operand(user, u.operand, new_result);
            }
        }
    }

    /// updateSpillBufferUsers (cpp:1645-1698).
    fn update_spill_buffer_users(
        ctx: &mut IrContext,
        aliases: &mut AliasesInfo,
        old_buffer: ValueId,
        new_buffer: ValueId,
        spill_read_exec_op: OpId,
    ) {
        // replaceAllUsesExcept over the buffer, excluding users whose
        // PARENT op is before the spill read (cpp:1649-1660)
        let uses: Vec<crate::vpux::ir::Use> = ctx.value(old_buffer).uses.clone();
        for u in uses {
            let user = u.op;
            let parent = ctx.parent_of_type(user, "async", "execute").unwrap_or(user);
            let excluded =
                ctx.op_index_in_block(parent) < ctx.op_index_in_block(spill_read_exec_op);
            if !excluded {
                ctx.set_operand(user, u.operand, new_buffer);
            }
        }

        // the inplace arm (cpp:1662-1697)
        let new_users: Vec<OpId> = ctx.users(new_buffer);
        for user in new_users {
            let parent = ctx.parent_of_type(user, "async", "execute").unwrap_or(user);
            if ctx.op_index_in_block(parent) <= ctx.op_index_in_block(spill_read_exec_op) {
                continue;
            }
            let mut user = user;
            // walk through view ops (cpp:1670-1672)
            while ctx.op(user).name.dialect == "VPUIP"
                && matches!(ctx.op(user).name.op.as_str(), "ViewOp" | "DistributedCast")
            {
                let next = ctx.users(ctx.op(user).results[0]);
                user = *next.first().expect("view has a user");
            }
            if ctx.op(user).name.dialect == "VPUIP" && ctx.op(user).name.op == "NCEClusterTask" {
                let is_inplace = ctx
                    .get_attr(user, "isInplace")
                    .and_then(|a| match a {
                        Attribute::Bool(b) => Some(*b),
                        _ => None,
                    })
                    .unwrap_or(false);
                if is_inplace {
                    let output_buff = *ctx.op(user).operands.last().unwrap();
                    let user_output_root_buf = aliases.get_roots(output_buff)[0];
                    let old_root = aliases.get_roots(old_buffer)[0];
                    let new_root = aliases.get_roots(new_buffer)[0];
                    if user_output_root_buf == old_root || user_output_root_buf == new_root {
                        let possible_inplace_op_result = ctx.op(user).results[0];
                        aliases.add_alias(ctx, new_buffer, possible_inplace_op_result);
                        if let Some(exec) = ctx.parent_of_type(user, "async", "execute") {
                            aliases.add_alias(ctx, new_buffer, body_results(ctx, exec)[0]);
                        }
                    }
                }
            }
        }
    }

    /// resolveSpillBufferUsage (cpp:1700-1764).
    fn resolve_spill_buffer_usage(
        &self,
        ctx: &mut IrContext,
        _deps: &AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        op_that_was_spilled: OpId,
        spill_read_exec_op: OpId,
        buffer_to_spill: ValueId,
    ) {
        let op_that_was_spilled_results =
            self.get_async_results_for_buffer(ctx, op_that_was_spilled, buffer_to_spill, aliases);
        let spill_read_exec_op_result = body_results(ctx, spill_read_exec_op)[0];

        for op_that_was_spilled_result in op_that_was_spilled_results {
            let users_of_spilled_op_that_need_update =
                Self::get_users_of_spilled_op_that_need_update(
                    ctx,
                    op_that_was_spilled_result,
                    spill_read_exec_op,
                );
            let view_ops_for_master_buffer = Self::get_view_ops_for_master_buffer(
                ctx,
                aliases,
                buffer_to_spill,
                op_that_was_spilled_result,
            );

            // cpp:1714-1753 — inject the view-op chain into each user
            if !view_ops_for_master_buffer.is_empty()
                && !users_of_spilled_op_that_need_update.is_empty()
            {
                for user_of_spilled_op_that_need_update in
                    users_of_spilled_op_that_need_update.clone()
                {
                    let user_body = ctx.exec_body_block(user_of_spilled_op_that_need_update);
                    let operand_index = Self::get_operand_index_for_spill_result_user(
                        ctx,
                        user_of_spilled_op_that_need_update,
                        op_that_was_spilled_result,
                    );
                    let arg = ctx.block(user_body).args[operand_index];

                    let mut new_view_ops: Vec<OpId> = vec![];
                    let mut vmap = HashMap::new();
                    for &view_op_for_master_buffer in &view_ops_for_master_buffer {
                        // cpp:1722-1723 — builder.setInsertionPointToStart
                        // (userOfSpilledOpBodyBlock): the injected view
                        // chain lands at the BODY START, ahead of the
                        // body ops and the async.yield terminator (the
                        // BlockEnd form put the clones after the yield —
                        // BT 51's malformed-body stop)
                        let new_view_op =
                            crate::vpux::backend::vpux_ip::async_scheduling::clone_op_into_block_at(
                                ctx,
                                view_op_for_master_buffer,
                                crate::vpux::ir::InsertPos::BlockStart(user_body),
                                &mut vmap,
                            );
                        new_view_ops.push(new_view_op);
                    }

                    // arg.replaceAllUsesWith(newViewOps.back()->getOpResult(0))
                    let final_result = ctx.op(*new_view_ops.last().unwrap()).results[0];
                    ctx.replace_all_uses_with(arg, final_result);

                    // the first view op reads the arg (cpp:1741-1743)
                    let first = new_view_ops[0];
                    ctx.set_operand(first, 0, arg);

                    // chain the view ops (cpp:1747-1751)
                    for i in 1..new_view_ops.len() {
                        let prev_result = ctx.op(new_view_ops[i - 1]).results[0];
                        ctx.set_operand(new_view_ops[i], 0, prev_result);
                    }
                }
            }
            Self::update_spill_result_users(
                ctx,
                op_that_was_spilled_result,
                spill_read_exec_op_result,
                spill_read_exec_op,
            );
        }

        // cpp:1757-1763
        let new_output_buffer =
            self.get_buffer_from_async_result(ctx, aliases, spill_read_exec_op_result);
        Self::update_spill_buffer_users(
            ctx,
            aliases,
            buffer_to_spill,
            new_output_buffer,
            spill_read_exec_op,
        );
    }

    /// updateSpillWriteReadUsers (cpp:1768-1791).
    fn update_spill_write_read_users(
        &self,
        ctx: &mut IrContext,
        deps: &AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        buffer_to_spill: ValueId,
        spill_read_exec_op: OpId,
    ) {
        // find exec ops with a result aliasing the spilled buffer,
        // before the spill read (cpp:1771-1780)
        let mut ops_that_were_spilled: Vec<OpId> = vec![];
        for &buffer_alias in aliases.get_all_aliases(buffer_to_spill).iter() {
            if let crate::vpux::ir::ValueDef::OpResult { op: d, index } =
                ctx.value(buffer_alias).def
            {
                let is_exec = ctx.op(d).name.dialect == "async" && ctx.op(d).name.op == "execute";
                if is_exec
                    && index >= 1
                    && ctx.op_index_in_block(d) < ctx.op_index_in_block(spill_read_exec_op)
                {
                    ops_that_were_spilled.push(d);
                }
            }
        }
        // sort: latest first (cpp:1782-1785)
        ops_that_were_spilled.sort_by_key(|&o| std::cmp::Reverse(ctx.op_index_in_block(o)));

        for op_that_was_spilled in ops_that_were_spilled {
            self.resolve_spill_buffer_usage(
                ctx,
                deps,
                aliases,
                op_that_was_spilled,
                spill_read_exec_op,
                buffer_to_spill,
            );
        }
    }

    // ------------------------------------------------------------------
    // (9) createSpillWrite / createSpillRead / insertSpillDmaOps
    // (cpp:1794-1957)
    // ------------------------------------------------------------------

    /// createSpillWrite (cpp:1794-1836).
    fn create_spill_write(
        &mut self,
        ctx: &mut IrContext,
        deps: &mut AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        scheduled_ops: &mut [ScheduledOp],
        sched_op_index: usize,
    ) {
        self.spill_id += 1;
        let sched_op_buffer = scheduled_ops[sched_op_index].input_resource_info[0].buffer;

        // the insertion point: the first non-implicit previous op
        // (cpp:1801-1812)
        let mut insertion_point_index = sched_op_index;
        let mut spill_write_insertion_point: Option<OpId> = None;
        while insertion_point_index > 0 {
            if scheduled_ops[insertion_point_index].is_original_op() {
                spill_write_insertion_point =
                    Some(deps.get_execute_op_at_index(scheduled_ops[insertion_point_index].op));
                break;
            }
            insertion_point_index -= 1;
        }
        let spill_write_insertion_point =
            spill_write_insertion_point.expect("No location to insert Spill Write was identified");

        let op_that_was_spilled = deps.get_execute_op_at_index(scheduled_ops[sched_op_index].op);

        let mut spill_buffer = sched_op_buffer;
        for &(original, replacement) in &self.buffer_replacement_after_spill_read {
            if original == sched_op_buffer {
                spill_buffer = replacement;
                break;
            }
        }

        let spill_write_exec_op = self.insert_spill_write_dma_op(
            ctx,
            deps,
            aliases,
            scan,
            op_that_was_spilled,
            spill_write_insertion_point,
            spill_buffer,
            scheduled_ops[sched_op_index].input_resource_info[0].begin,
            self.spill_id,
        );
        self.spill_write_info_vec.push(SpillWriteInfo {
            spilled_buffer: sched_op_buffer,
            exec_op: spill_write_exec_op,
            spill_id: self.spill_id,
        });

        let spill_write_index = AsyncDepsInfo::get_index(ctx, spill_write_exec_op);
        // update the scheduled op (cpp:1833-1834)
        scheduled_ops[sched_op_index].op_type = EOpType::OriginalSpillWriteOp;
        scheduled_ops[sched_op_index].op = spill_write_index;
    }

    /// createSpillRead (cpp:1839-1923).
    fn create_spill_read(
        &mut self,
        ctx: &mut IrContext,
        deps: &mut AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        scheduled_ops: &mut [ScheduledOp],
        sched_op_index: usize,
    ) {
        let sched_op_buffer = scheduled_ops[sched_op_index].output_resource_info[0].buffer;

        // the most recent spill write for this buffer (cpp:1845-1853)
        let spill_write_info = self
            .spill_write_info_vec
            .iter()
            .rev()
            .find(|info| info.spilled_buffer == sched_op_buffer)
            .cloned();
        let op_is_re_read = self
            .re_read_data_in_root
            .contains(&scheduled_ops[sched_op_index].op);
        assert!(
            op_is_re_read || spill_write_info.is_some(),
            "No matching spill write operation identified for a given Spill Read"
        );

        // the insertion point (cpp:1861-1872)
        let mut insertion_point_index = sched_op_index;
        let mut spill_read_insertion_point: Option<OpId> = None;
        while insertion_point_index > 0 {
            if scheduled_ops[insertion_point_index].is_original_op() {
                spill_read_insertion_point =
                    Some(deps.get_execute_op_at_index(scheduled_ops[insertion_point_index].op));
                break;
            }
            insertion_point_index -= 1;
        }
        let spill_read_insertion_point =
            spill_read_insertion_point.expect("No location to insert Spill Read was identified");

        let op_that_was_spilled = deps.get_execute_op_at_index(scheduled_ops[sched_op_index].op);

        let mut spill_buffer = sched_op_buffer;
        for &(original, replacement) in &self.buffer_replacement_after_spill_read {
            if original == sched_op_buffer {
                spill_buffer = replacement;
                break;
            }
        }

        let spill_read_exec_op = if let Some(info) = &spill_write_info {
            self.insert_spill_read_dma_op(
                ctx,
                deps,
                aliases,
                scan,
                op_that_was_spilled,
                spill_buffer,
                info.exec_op,
                spill_read_insertion_point,
                scheduled_ops[sched_op_index].output_resource_info[0].begin,
                info.spill_id,
            )
        } else {
            self.insert_re_read_dma_op(
                ctx,
                deps,
                aliases,
                scan,
                op_that_was_spilled,
                spill_buffer,
                spill_read_insertion_point,
                scheduled_ops[sched_op_index].output_resource_info[0].begin,
            )
        };

        // update the users (cpp:1898-1899)
        self.update_spill_write_read_users(ctx, deps, aliases, spill_buffer, spill_read_exec_op);

        let spill_read_index = AsyncDepsInfo::get_index(ctx, spill_read_exec_op);

        // re-point later spill ops of the same op (cpp:1906-1913)
        let current_op = scheduled_ops[sched_op_index].op;
        for other in scheduled_ops.iter_mut().skip(sched_op_index + 1) {
            let same_buffer = (other.is_spill_write()
                && other.input_resource_info.first().map(|r| r.buffer) == Some(sched_op_buffer))
                || (other.is_spill_read()
                    && other.output_resource_info.first().map(|r| r.buffer)
                        == Some(sched_op_buffer));
            if other.op == current_op && same_buffer {
                other.op = spill_read_index;
            }
        }
        // update the scheduled op (cpp:1916-1921)
        scheduled_ops[sched_op_index].op_type = EOpType::OriginalSpillReadOp;
        scheduled_ops[sched_op_index].op = spill_read_index;
        if op_is_re_read {
            self.re_read_data_in_root.insert(spill_read_index);
        }
    }

    /// insertSpillDmaOps (cpp:1927-1957) — the driver.
    pub fn insert_spill_dma_ops(
        &mut self,
        ctx: &mut IrContext,
        deps: &mut AsyncDepsInfo,
        aliases: &mut AliasesInfo,
        scan: &mut LinearScan<ValueId, LinearScanHandler>,
        scheduled_ops: &mut Vec<ScheduledOp>,
    ) {
        // the allocation insertion point = the first scheduled op
        // (cpp:1931-1934)
        self.alloc_op_insertion_point = Some(deps.get_execute_op_at_index(scheduled_ops[0].op));

        // pre-allocate the deps structures (cpp:1936-1943)
        let number_of_spill_ops = scheduled_ops
            .iter()
            .filter(|sop| sop.is_spill_write() || sop.is_spill_read())
            .count();
        deps.pre_allocate_for_new_ops(number_of_spill_ops);

        for i in 0..scheduled_ops.len() {
            if scheduled_ops[i].is_spill_write() {
                self.create_spill_write(ctx, deps, aliases, scan, scheduled_ops, i);
            } else if scheduled_ops[i].is_spill_read() {
                self.create_spill_read(ctx, deps, aliases, scan, scheduled_ops, i);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// The LayerOpInterface membership over the substrate's op set — the
/// NCE/DMA/SW task ops (VPUIP_TaskOp class, ops.td:44-62).
fn is_layer_op(ctx: &IrContext, op: OpId) -> bool {
    crate::vpux::backend::vpux_ip::ops::is_async_layer_op(ctx, op)
}

impl ScheduledOp {
    /// ScheduledOpInfo::isOriginalOp (hpp:170-175) — the ORIGINAL
    /// family incl. the post-spill forms.
    pub fn is_original_op(&self) -> bool {
        matches!(
            self.op_type,
            EOpType::OriginalOp
                | EOpType::OriginalPrefetchedOp
                | EOpType::OriginalSpillWriteOp
                | EOpType::OriginalSpillReadOp
                | EOpType::LoopOp
        )
    }
    /// ScheduledOpInfo::isSpillWrite (hpp:186-188).
    pub fn is_spill_write(&self) -> bool {
        matches!(
            self.op_type,
            EOpType::ImplicitSpillWriteOp | EOpType::ImplicitSpillWriteFragOp
        )
    }
    /// ScheduledOpInfo::isSpillRead (hpp:192-194).
    pub fn is_spill_read(&self) -> bool {
        self.op_type == EOpType::ImplicitSpillReadOp
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::core::execution_group_analysis::{ExecutorKind, TaskQueueType};
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind as Mk, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    /// The spill materialization test fixture: the same two-chain
    /// shape as the scheduler-core spill test (5 execs + 5 buffers),
    /// driven through a hand-built schedule containing one
    /// IMPLICIT_SPILL_WRITE + IMPLICIT_SPILL_READ pair over b2 (the
    /// shape the core test produces at its first stall).
    struct Fixture {
        ctx: IrContext,
        body: crate::vpux::ir::BlockId,
        allocs: Vec<OpId>,
        execs: Vec<OpId>,
    }

    impl Fixture {
        fn build() -> Fixture {
            let mut ctx = IrContext::default();
            let mb = ctx.module_block();
            let (_func, body) = {
                let mut b = OpBuilder::new(&mut ctx);
                b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
            };
            let ty = |mem: Mk| {
                NdType::new(
                    Shape(vec![1, 1, 64, 64]),
                    DimsOrder::from_num_dims(4),
                    ElemType::F16,
                    mem,
                )
            };
            let mut allocs = vec![];
            {
                let mut b = OpBuilder::new(&mut ctx);
                for _bi in 0..5 {
                    let a = b.create(
                        OpName::new("memref", "alloc"),
                        vec![],
                        vec![ty(Mk::CMX_NN)],
                        body,
                    );
                    allocs.push(a);
                }
            }
            let vals: Vec<ValueId> = allocs.iter().map(|&a| ctx.op(a).results[0]).collect();
            // wiring: op0: ->b0, op1: ->b1, op2: b0->b2, op3: b1->b3,
            // op4: b2+b3->b4
            let wiring: [(Vec<usize>, Vec<usize>); 5] = [
                (vec![], vec![0]),
                (vec![], vec![1]),
                (vec![0], vec![2]),
                (vec![1], vec![3]),
                (vec![2, 3], vec![4]),
            ];
            let token_ty = NdType::new(
                Shape(vec![1]),
                DimsOrder::from_num_dims(1),
                ElemType::I32,
                Mk::DDR,
            );
            let mut execs = vec![];
            let mut exec_tokens = vec![];
            {
                let mut b = OpBuilder::new(&mut ctx);
                // deps edges: 0->2, 1->3, 2->4, 3->4
                let edges = [(0usize, 2usize), (1, 3), (2, 4), (3, 4)];
                for op in 0..5 {
                    let deps: Vec<usize> = edges
                        .iter()
                        .filter(|&&(_, t)| t == op)
                        .map(|&(f, _)| f)
                        .collect();
                    let operands: Vec<_> = deps.iter().map(|&d| exec_tokens[d]).collect();
                    let (exec, _) = b.create_with_body(
                        OpName::new("async", "execute"),
                        operands.clone(),
                        vec![token_ty.clone(), ty(Mk::CMX_NN)],
                        body,
                    );
                    b.ctx().set_attr(
                        exec,
                        "async-deps-count",
                        Attribute::Int {
                            value: deps.len() as i64,
                            width: 32,
                        },
                    );
                    let eb = b.ctx().exec_body_block(exec);
                    let (ins, outs) = &wiring[op];
                    let mut dma_operands: Vec<_> = ins.iter().map(|&i| vals[i]).collect();
                    dma_operands.extend(outs.iter().map(|&o| vals[o]));
                    let dma = b.create(
                        OpName::new("VPUIP", "NNDMA"),
                        dma_operands,
                        vec![ty(Mk::CMX_NN)],
                        eb,
                    );
                    let dma_v = b.ctx().op(dma).results[0];
                    b.create(OpName::new("async", "yield"), vec![dma_v], vec![], eb);
                    exec_tokens.push(b.ctx().op(exec).results[0]);
                    execs.push(exec);
                }
            }
            Fixture {
                ctx,
                body,
                allocs,
                execs,
            }
        }

        fn value(&self, buffer: usize) -> ValueId {
            self.ctx.op(self.allocs[buffer]).results[0]
        }
    }

    /// insertSpillDmaOps (cpp:1927-1957): the spill write + read pair
    /// over b2 materializes as two new async.execute ops wrapping
    /// NNDMA ops with spillId attrs, the write's exec follows op2, the
    /// deps map grows, and the spilled buffer's users AFTER the read
    /// are rewired to the read's new buffer.
    #[test]
    fn spill_dma_ops_materialize() {
        let mut fx = Fixture::build();
        let body = fx.body;
        AsyncDepsInfo::index_exec_ops(&mut fx.ctx, body);
        let mut deps = AsyncDepsInfo::new(&fx.ctx, body);
        deps.build_cons_map();
        let mut aliases = AliasesInfo::with_mem_kind(&fx.ctx, body, Some(MemoryKind::CMX_NN));
        let mut scan = LinearScan::new(1_500_000, LinearScanHandler::new(64));
        for bi in 0..5 {
            let v = fx.value(bi);
            scan.handler_mut().register_size_raw(v, 300_000);
        }

        // the schedule: 5 originals + the implicit spill pair over b2
        let mk_sched = |op: usize, op_type: EOpType, begin: usize, end: usize| -> ScheduledOp {
            ScheduledOp {
                op,
                op_type,
                cycle_begin: begin,
                cycle_end: end,
                executor_instance_mask: vec![0],
                queue_type: TaskQueueType::new(ExecutorKind::DMA_NN, 0),
                free_cmx: 0,
                output_resource_info: vec![],
                input_resource_info: vec![],
                is_data_op: false,
            }
        };
        let b2 = fx.value(2);
        let interval =
            |buffer: ValueId| -> crate::vpux::core::feasible_memory_scheduler::IntervalInfo {
                crate::vpux::core::feasible_memory_scheduler::IntervalInfo {
                    begin: 0,
                    end: 300_000,
                    buffer,
                }
            };
        let mut scheduled = vec![
            {
                let mut s = mk_sched(0, EOpType::OriginalOp, 1, 11);
                s.output_resource_info = vec![interval(fx.value(0))];
                s
            },
            {
                let mut s = mk_sched(2, EOpType::OriginalOp, 11, 111);
                s.output_resource_info = vec![interval(b2)];
                s
            },
            {
                let mut s = mk_sched(2, EOpType::ImplicitSpillWriteOp, 111, 112);
                s.input_resource_info = vec![interval(b2)];
                s
            },
            {
                let mut s = mk_sched(3, EOpType::OriginalOp, 113, 213);
                s.output_resource_info = vec![interval(fx.value(3))];
                s
            },
            {
                // NON-adjacent in time (op3 sits between the write and
                // the read) — the relocation optimizer must skip the
                // pair so insertSpillDmaOps has a spill to materialize
                let mut s = mk_sched(2, EOpType::ImplicitSpillReadOp, 213, 214);
                s.output_resource_info = vec![interval(b2)];
                s
            },
            {
                let mut s = mk_sched(4, EOpType::OriginalOp, 214, 314);
                s.output_resource_info = vec![interval(fx.value(4))];
                s
            },
        ];
        let exec_count_before = deps.get_exec_op_count();

        let mut spilling =
            FeasibleMemorySchedulerSpilling::new(MemoryKind::CMX_NN, MemoryKind::DDR);
        // the optimizers run first (the pass order) — on this shape
        // the pair is kept (single read, adjacent)
        spilling.optimize_data_ops_spills(
            &mut fx.ctx,
            &mut deps,
            &mut aliases,
            &mut scan,
            &mut scheduled,
        );
        spilling.remove_compute_op_relocation_spills(
            &mut fx.ctx,
            &mut deps,
            &mut aliases,
            &mut scan,
            &mut scheduled,
        );
        spilling.remove_redundant_spill_writes(&mut scan, &mut scheduled);
        assert_eq!(scheduled.len(), 6, "the optimizers keep the pair");
        assert!(scheduled[2].is_spill_write() && scheduled[4].is_spill_read());

        spilling.insert_spill_dma_ops(
            &mut fx.ctx,
            &mut deps,
            &mut aliases,
            &mut scan,
            &mut scheduled,
        );

        // two new exec ops joined the deps map
        assert_eq!(deps.get_exec_op_count(), exec_count_before + 2);

        // the scheduled entries became ORIGINAL_SPILL_* with the new
        // exec indices
        assert_eq!(scheduled[2].op_type, EOpType::OriginalSpillWriteOp);
        assert_eq!(scheduled[4].op_type, EOpType::OriginalSpillReadOp);
        let write_exec = deps.get_execute_op_at_index(scheduled[2].op);
        let read_exec = deps.get_execute_op_at_index(scheduled[4].op);
        assert_ne!(write_exec, fx.execs[2]);
        assert_ne!(read_exec, fx.execs[2]);

        // the write's body: an NNDMA with spillId + a yield; its
        // output buffer lives in DDR (the second-level memory)
        let wb = fx.ctx.exec_body_block(write_exec);
        let write_ops: Vec<OpId> = fx.ctx.block(wb).ops.clone();
        assert_eq!(write_ops.len(), 2, "NNDMA + yield");
        let wdma = write_ops[0];
        assert_eq!(fx.ctx.op(wdma).name.op, "NNDMA");
        assert_eq!(
            fx.ctx.get_attr(wdma, "spillId").and_then(|a| a.as_int()),
            Some(1),
            "the first spillId"
        );
        let w_out = *fx.ctx.op(wdma).operands.last().unwrap();
        assert_eq!(fx.ctx.value_type(w_out).mem_kind, MemoryKind::DDR);

        // the read's body: an NNDMA reading the write's result, with
        // the same spillId
        let rb = fx.ctx.exec_body_block(read_exec);
        let read_ops: Vec<OpId> = fx.ctx.block(rb).ops.clone();
        assert_eq!(read_ops.len(), 2, "NNDMA + yield");
        let rdma = read_ops[0];
        assert_eq!(fx.ctx.op(rdma).name.op, "NNDMA");
        assert_eq!(
            fx.ctx.get_attr(rdma, "spillId").and_then(|a| a.as_int()),
            Some(1)
        );
        let _r_in = fx.ctx.op(rdma).operands[0];
        let r_out = *fx.ctx.op(rdma).operands.last().unwrap();
        assert_eq!(fx.ctx.value_type(r_out).mem_kind, MemoryKind::CMX_NN);

        // the write -> read dependency in the analysis
        let w_idx = AsyncDepsInfo::get_index(&fx.ctx, write_exec);
        let r_idx = AsyncDepsInfo::get_index(&fx.ctx, read_exec);
        assert!(
            deps.get_op_deps(r_idx).contains(&w_idx),
            "the read depends on the write"
        );

        // op4's inner DMA (the user of b2 AFTER the read) was rewired
        // to the read's new buffer
        let op4_body = fx.ctx.exec_body_block(fx.execs[4]);
        let op4_ops: Vec<OpId> = fx.ctx.block(op4_body).ops.clone();
        let op4_dma = op4_ops
            .iter()
            .copied()
            .find(|&o| fx.ctx.op(o).name.op == "NNDMA")
            .unwrap();
        assert!(
            fx.ctx.op(op4_dma).operands.contains(&r_out),
            "op4 reads the spill-read replacement buffer"
        );
        assert!(
            !fx.ctx.op(op4_dma).operands.contains(&b2),
            "op4 no longer reads the spilled buffer directly"
        );
        // op2's inner DMA still writes the ORIGINAL b2 (it is before
        // the read)
        let op2_body = fx.ctx.exec_body_block(fx.execs[2]);
        let op2_ops: Vec<OpId> = fx.ctx.block(op2_body).ops.clone();
        let op2_dma = op2_ops
            .iter()
            .copied()
            .find(|&o| fx.ctx.op(o).name.op == "NNDMA")
            .unwrap();
        assert!(fx.ctx.op(op2_dma).operands.contains(&b2));
    }
}
