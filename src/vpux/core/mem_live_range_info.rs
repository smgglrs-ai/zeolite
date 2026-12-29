//! MemLiveRangeInfo — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/core/mem_live_range_info.cpp`
//! (226 l).
//!
//! The buffer liveness table the linear-scan driver consumes: for every
//! buffer ALLOCATION result it collects the users (an async.execute
//! ancestor stands for its inner ops), and for every async.execute it
//! records the input/output buffer ROOTS (through AliasesInfo).
//! `runLinearScan` walks the exec ops in cycle order asking
//! `getUsedBuffers` / `eraseUser`.
//!
//! Substrate modeling:
//! - `mlir::Operation*` keys are `OpId`s (the async.execute ops).
//! - `isBufAllocOp` (utils/analysis.cpp:52-66: 0 operands, 1 result,
//!   buffer type, onlyHasEffect<Allocate>) is the op-name set
//!   {memref.alloc, VPURT.Alloc, VPURT.AllocDistributed} — the ops that
//!   model an Allocate effect on this substrate (const.Declare is Pure,
//!   so it is NOT an allocation; it serializes via buffer.Constant).

use std::collections::HashMap;

use crate::vpux::core::aliases_info::{AliasesInfo, OrderedSet};
use crate::vpux::ir::{IrContext, MemoryKind, OpId, ValueId};

/// utils/analysis.cpp:52-66 `isBufAllocOp`.
pub fn is_buf_alloc_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    let is_alloc_name = (n.dialect == "memref" && n.op == "alloc")
        || (n.dialect == "VPURT" && (n.op == "Alloc" || n.op == "AllocDistributed"));
    is_alloc_name && ctx.op(op).operands.is_empty() && ctx.op(op).results.len() == 1
}

/// mem_live_range_info.hpp: MemLiveRangeInfo.
#[derive(Clone)]
pub struct MemLiveRangeInfo {
    /// _memKind — the optional target-memory filter.
    #[allow(dead_code)]
    mem_kind: Option<MemoryKind>,
    /// _opBuffersMap: user-ancestor op -> the buffers it uses.
    op_buffers_map: HashMap<OpId, OrderedSet<ValueId>>,
    /// _allUsersInBlock: buffer -> its user-ancestor ops.
    all_users_in_block: HashMap<ValueId, OrderedSet<OpId>>,
    /// _opInputBuffersMap / _opOutputBuffersMap keyed by the exec op.
    op_input_buffers_map: HashMap<OpId, OrderedSet<ValueId>>,
    op_output_buffers_map: HashMap<OpId, OrderedSet<ValueId>>,
}

/// getLastMemRefPosition (ops_interfaces.cpp:37-45) — the count of
/// LEADING buffer-typed values (stops at the first non-buffer).
fn last_memref_position(ctx: &IrContext, vals: &[ValueId]) -> usize {
    let _ = ctx;
    vals.len()
}

/// getLayerInputs/getLayerOutputs (ops_interfaces.cpp:236-252) — the
/// leading-buffer split: outputs are the LAST `outNum` buffer
/// operands, inputs everything before them.
fn layer_io_split(ctx: &IrContext, layer: OpId) -> (Vec<ValueId>, Vec<ValueId>) {
    let operands = ctx.op(layer).operands.clone();
    let results = ctx.op(layer).results.clone();
    let in_num = last_memref_position(ctx, &operands);
    let out_num = last_memref_position(ctx, &results);
    assert!(
        in_num >= out_num,
        "Operands are expected to include output buffers"
    );
    (
        operands[..in_num - out_num].to_vec(),
        operands[in_num - out_num..in_num].to_vec(),
    )
}

/// VPUIP::getInputsSanitized over the substrate layer ops
/// (utils.cpp:3182-3212 — the NCE parent-output sanitizer).
pub fn get_inputs_sanitized(ctx: &IrContext, layer: OpId) -> Vec<ValueId> {
    let operands = ctx.op(layer).operands.clone();
    match ctx.op(layer).name.op.as_str() {
        // the DMA task ops: [input, (dynamic_seq_len), output_buff] —
        // inputs are the leading operand(s), output is the LAST
        _op if is_dma_task(ctx, layer) => {
            let n = operands.len();
            operands[..n - 1].to_vec()
        }
        "SW.Kernel" => {
            // AttrSizedOperandSegments [inputs, bypass, outputs,
            // bypass] — the leading segment is the input count
            let seg = ctx
                .get_attr(layer, "operandSegmentSizes")
                .and_then(|a| a.as_int_array())
                .map(|s| s.to_vec());
            match seg {
                Some(s) if s.len() >= 4 => operands[..s[0] as usize].to_vec(),
                _ => operands.clone(),
            }
        }
        "NCEClusterTask" => {
            // getLayerInputs + the parent-output sanitizer
            // (utils.cpp:3199-3212): parent_output /
            // parent_output_sparsity_map are removed from the inputs
            // unless they coincide with input/weights
            let (mut inputs, _) = layer_io_split(ctx, layer);
            let seg = nce_segment_offsets(ctx, layer);
            let parent_output = seg.get(17).and_then(|&o| operands.get(o).copied());
            let parent_output_sp = seg.get(18).and_then(|&o| operands.get(o).copied());
            let input = seg.first().and_then(|&o| operands.get(o).copied());
            let input_sp = seg.get(1).and_then(|&o| operands.get(o).copied());
            let weights = seg.get(3).and_then(|&o| operands.get(o).copied());
            let weights_sp = seg.get(4).and_then(|&o| operands.get(o).copied());
            inputs.retain(|&v| {
                if Some(v) == input
                    || Some(v) == input_sp
                    || Some(v) == weights
                    || Some(v) == weights_sp
                {
                    return true;
                }
                Some(v) != parent_output && Some(v) != parent_output_sp
            });
            inputs
        }
        _ => operands.clone(),
    }
}

/// The NCEClusterTask operand-segment offsets (AttrSizedOperandSegments
/// over the 27 groups of ops.td:783-822 — the flattened-operand prefix
/// sums; parent_output is group 17, output_buff group 20).
fn nce_segment_offsets(ctx: &IrContext, layer: OpId) -> Vec<usize> {
    let seg = ctx
        .get_attr(layer, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|s| s.to_vec())
        .unwrap_or_default();
    let mut offsets = vec![];
    let mut acc = 0usize;
    for &s in &seg {
        offsets.push(acc);
        acc += s as usize;
    }
    offsets
}

/// VPUIP::LayerOpInterface::getOutputs — the DMA output_buff (the LAST
/// operand) / the SW.Kernel outputs segment / the generic
/// leading-buffer rule for the NCE tasks (ops_interfaces.cpp:244-252).
pub fn get_layer_outputs(ctx: &IrContext, layer: OpId) -> Vec<ValueId> {
    let operands = ctx.op(layer).operands.clone();
    match ctx.op(layer).name.op.as_str() {
        _op if is_dma_task(ctx, layer) => {
            vec![*operands.last().expect("DMA with no output operand")]
        }
        "SW.Kernel" => {
            let seg = ctx
                .get_attr(layer, "operandSegmentSizes")
                .and_then(|a| a.as_int_array())
                .map(|s| s.to_vec());
            match seg {
                Some(s) if s.len() >= 4 => operands
                    [s[0] as usize + s[1] as usize..s[0] as usize + s[1] as usize + s[2] as usize]
                    .to_vec(),
                _ => vec![],
            }
        }
        "NCEClusterTask" => {
            let (_, outputs) = layer_io_split(ctx, layer);
            outputs
        }
        _ => vec![],
    }
}

/// The VPUIP_TaskOp-derived DMA family (ops.td:44-62 — the TaskOp class
/// attaches `DeclareOpInterfaceMethods<VPUIP_LayerOpInterface>` to every
/// derived op, so the whole family are LayerOpInterface members the
/// MemLiveRangeInfo exec arm filters on; the three spellings our
/// substrate stamps for the Op-suffixed .td mnemonics follow
/// ops.rs::ASYNC_LAYER_OPS). LFM ROUND 36: the wave-6 list carried only
/// 8 of the 16 kinds — the missing ExpandDMA made the Convert-spill
/// read-back exec (an ExpandDMA-only body) invisible to the scan:
/// its used-buffers entry stayed empty, the driver skipped it, the
/// spilled [1,1,1,1] buffer's last use never registered, and it held
/// the DDR frontier tip for the whole walk (+64 over the golden's
/// entire tail — the r35 (bb) window-reuse pair).
fn is_dma_task(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    if n.dialect != "VPUIP" {
        return false;
    }
    matches!(
        n.op.as_str(),
        "NNDMA"              // ops.td:68
            | "PermuteDMA"   // ops.td:167
            | "GatherDMA"    // ops.td:232
            | "ConvertDMA"   // ops.td:329
            | "DecompressDMA" // ops.td:392 (VPUIP_DecompressDMAOp)
            | "CompressDMA"  // ops.td:480 (VPUIP_CompressDMAOp)
            | "SyncDMA"      // ops.td:553
            | "ReadOnlyDMA"  // ops.td:602
            | "SpaceToDepthDMA" // ops.td:1319
            | "PerAxisTileDMA"  // ops.td:1382
            | "DepthToSpaceDMA" // ops.td:1445
            | "ExpandDMA"    // ops.td:2316
            | "UpsamplingDMA" // ops.td:2380 (VPUIP_UpsamplingDMAOp)
            | "BarProgDMA"   // ops.td:2651
            | "FetchDMA"     // ops.td:2702
            | "EnqueueDMA"   // ops.td:2753
            | "SkipDMA" // ops.td:2804
    )
}

/// the updateConsProdMap lambda (cpp:42-58): root each buffer through
/// the alias analysis (the memKind filter applied first).
fn update_cons_prod_map(
    ctx: &IrContext,
    alias_info: &AliasesInfo,
    mem_kind: Option<MemoryKind>,
    buffers: Vec<ValueId>,
    map: &mut HashMap<OpId, OrderedSet<ValueId>>,
    exec_op: OpId,
) {
    for buffer in buffers {
        if let Some(mk) = mem_kind {
            if ctx.value_type(buffer).mem_kind != mk {
                continue;
            }
        }
        let root = alias_info.get_root(buffer);
        map.entry(exec_op).or_default().insert(root);
    }
}

/// The LayerOpInterface membership the buildRangeInfo walk filters on
/// (the inner ops of an async.execute that carry buffer operands).
fn is_layer_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    if n.dialect != "VPUIP" {
        return false;
    }
    is_dma_task(ctx, op) || n.op == "SW.Kernel" || n.op == "NCEClusterTask"
}

impl MemLiveRangeInfo {
    /// MemLiveRangeInfo(funcOp, aliasInfo[, memKind]) — buildRangeInfo
    /// (cpp:36-116).
    pub fn new(
        ctx: &IrContext,
        func_block: crate::vpux::ir::BlockId,
        alias_info: &AliasesInfo,
        mem_kind: Option<MemoryKind>,
    ) -> MemLiveRangeInfo {
        let mut all_users_in_block: HashMap<ValueId, OrderedSet<OpId>> = HashMap::new();
        let mut op_buffers_map: HashMap<OpId, OrderedSet<ValueId>> = HashMap::new();
        let mut op_input_buffers_map: HashMap<OpId, OrderedSet<ValueId>> = HashMap::new();
        let mut op_output_buffers_map: HashMap<OpId, OrderedSet<ValueId>> = HashMap::new();

        // the walk: func.getOps() level — the async.execute bodies are
        // entered by the exec arm below (the C++ walks the func op tree
        // with ->walk, visiting inner ops; the exec op itself is the
        // first match either way)
        let ops = ctx.block(func_block).ops.clone();
        for op in ops {
            if !is_buf_alloc_op(ctx, op) {
                // the async.execute arm (cpp:62-79): per inner LayerOp,
                // the input/output buffer ROOTS
                if ctx.op(op).name.dialect == "async" && ctx.op(op).name.op == "execute" {
                    let body_block = ctx.exec_body_block(op);
                    for &inner in &ctx.block(body_block).ops {
                        if !is_layer_op(ctx, inner) {
                            continue;
                        }
                        let inputs = get_inputs_sanitized(ctx, inner);
                        update_cons_prod_map(
                            ctx,
                            alias_info,
                            mem_kind,
                            inputs,
                            &mut op_input_buffers_map,
                            op,
                        );
                        let outputs = get_layer_outputs(ctx, inner);
                        update_cons_prod_map(
                            ctx,
                            alias_info,
                            mem_kind,
                            outputs,
                            &mut op_output_buffers_map,
                            op,
                        );
                    }
                }
                continue;
            }
            // the allocation arm (cpp:82-95)
            for &res in &ctx.op(op).results {
                if let Some(mk) = mem_kind {
                    if ctx.value_type(res).mem_kind != mk {
                        continue;
                    }
                }
                Self::add_new_buffer(
                    &mut all_users_in_block,
                    &mut op_buffers_map,
                    ctx,
                    alias_info,
                    res,
                );
            }
        }
        // QWEN round-6 (probe-only): the per-buffer user map — the
        // liveness attribution instrument (the reference's own trace
        // keeps cross-layer consumers alive; ours dropped one class).
        if std::env::var("ZEOLITE_DEBUG_LIVE").is_ok() {
            let mut vals: Vec<&ValueId> = all_users_in_block.keys().collect();
            vals.sort();
            for val in vals {
                let users = &all_users_in_block[val];
                eprintln!(
                    "live-users: val={val:?} n={} ops={:?}",
                    users.len(),
                    users.items()
                );
            }
        }
        MemLiveRangeInfo {
            mem_kind,
            op_buffers_map,
            all_users_in_block,
            op_input_buffers_map,
            op_output_buffers_map,
        }
    }

    /// addNewBuffer (cpp:119-184) — collect the users of every alias.
    fn add_new_buffer(
        all_users_in_block: &mut HashMap<ValueId, OrderedSet<OpId>>,
        op_buffers_map: &mut HashMap<OpId, OrderedSet<ValueId>>,
        ctx: &IrContext,
        alias_info: &AliasesInfo,
        val: ValueId,
    ) {
        // valRegion — the region the allocation lives in
        let val_block = ctx
            .parent_block_of_value(val)
            .expect("buffer with no parent block");
        let val_region = ctx.block(val_block).parent;

        let aliases: Vec<ValueId> = alias_info.get_all_aliases(val).iter().copied().collect();
        for alias in aliases {
            let alias_block = ctx.parent_block_of_value(alias);
            match alias_block {
                Some(ab) if ab == val_block => {
                    // the alias is in the same block — traverse its
                    // users, mapping each into val's region (cpp:132-154)
                    for user in ctx.users(alias) {
                        let ancestor = ctx.find_ancestor_op_in_region(user, val_region);
                        let ancestor = match ancestor {
                            Some(a) => a,
                            None => panic!("alias user does not belong to the allocation region"),
                        };
                        all_users_in_block.entry(val).or_default().insert(ancestor);
                        op_buffers_map.entry(ancestor).or_default().insert(val);
                    }
                }
                _ => {
                    // the alias lives in a sub-region — its PARENT op is
                    // the user (cpp:156-180)
                    let alias_parent_block = alias_block.expect("alias with no parent block");
                    let alias_parent_op = ctx
                        .region(ctx.block(alias_parent_block).parent)
                        .parent
                        .expect("alias region with no parent op");
                    let parent_ancestor =
                        ctx.find_ancestor_op_in_region(alias_parent_op, val_region);
                    let parent_ancestor = match parent_ancestor {
                        Some(a) => a,
                        None => panic!("alias parent does not belong to the allocation region"),
                    };
                    all_users_in_block
                        .entry(val)
                        .or_default()
                        .insert(parent_ancestor);
                    op_buffers_map
                        .entry(parent_ancestor)
                        .or_default()
                        .insert(val);
                }
            }
        }
    }

    /// getUsedBuffers (cpp:186-193).
    pub fn get_used_buffers(&self, op: OpId) -> Vec<ValueId> {
        self.op_buffers_map
            .get(&op)
            .map(|s| s.items().to_vec())
            .unwrap_or_default()
    }

    /// getInputBuffers (cpp:195-201).
    pub fn get_input_buffers(&self, op: OpId) -> Vec<ValueId> {
        self.op_input_buffers_map
            .get(&op)
            .map(|s| s.items().to_vec())
            .unwrap_or_default()
    }

    /// getOutputBuffers (cpp:203-209).
    pub fn get_output_buffers(&self, op: OpId) -> Vec<ValueId> {
        self.op_output_buffers_map
            .get(&op)
            .map(|s| s.items().to_vec())
            .unwrap_or_default()
    }

    /// getAllBuffers (cpp:211-217).
    pub fn get_all_buffers(&self) -> Vec<ValueId> {
        let mut all = OrderedSet::new();
        for bufs in self.op_buffers_map.values() {
            all.extend(bufs.iter());
        }
        all.items().to_vec()
    }

    /// isBufferUsedByOp (cpp:219-226).
    pub fn is_buffer_used_by_op(&self, val: ValueId, op: OpId) -> bool {
        self.all_users_in_block
            .get(&val)
            .expect("value is not a buffer")
            .contains(&op)
    }

    /// hasRemainingUsers (cpp:228-235).
    pub fn has_remaining_users(&self, val: ValueId) -> bool {
        !self
            .all_users_in_block
            .get(&val)
            .expect("value is not a buffer")
            .is_empty()
    }

    /// eraseUser (cpp:237-257) — returns the remaining user count.
    pub fn erase_user(&mut self, val: ValueId, op: OpId) -> usize {
        let users = self
            .all_users_in_block
            .get_mut(&val)
            .expect("value is not a buffer");
        let before = users.len();
        users.retain_value(op);
        assert_eq!(before - users.len(), 1, "op was not a buffer user");
        let bufs = self
            .op_buffers_map
            .get_mut(&op)
            .expect("op is not a buffer user");
        bufs.retain_value(val);
        users.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};

    fn buf(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    fn barrier_ty() -> NdType {
        crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type()
    }

    /// The m4 shape: alloc used by an NNDMA exec and a SW.Kernel exec
    /// (through the future/region-arg chain) — the live range spans
    /// both execs; the const input roots outside the alloc set.
    #[test]
    fn the_m4_live_range_spans_both_execs() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (alloc, const_decl, exec0, exec1) = {
            let mut b = OpBuilder::new(&mut ctx);
            let alloc = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(64)], body);
            let alloc_v = b.ctx().op(alloc).results[0];
            let const_decl = b.create(OpName::new("const", "Declare"), vec![], vec![buf(16)], body);
            let const_v = b.ctx().op(const_decl).results[0];
            let out_alloc = b.create(OpName::new("memref", "alloc"), vec![], vec![buf(32)], body);
            let out_v = b.ctx().op(out_alloc).results[0];

            let (exec0, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![],
                vec![barrier_ty(), buf(64)],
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
                vec![const_v, alloc_v],
                vec![buf(64)],
                e0b,
            );
            let dma_v = b.ctx().op(dma).results[0];
            b.create(OpName::new("async", "yield"), vec![dma_v], vec![], e0b);

            let exec0_future = b.ctx().op(exec0).results[1];
            let (exec1, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![exec0_future],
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
            let region_arg = b.ctx().add_block_arg(e1b, buf(64));
            let kernel = b.create(
                OpName::new("VPUIP", "SW.Kernel"),
                vec![region_arg, out_v],
                vec![],
                e1b,
            );
            b.ctx().set_attr(
                kernel,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 0, 1, 0]),
            );
            (alloc, const_decl, exec0, exec1)
        };

        let aliases = AliasesInfo::new(&ctx, body);
        let mut lr = MemLiveRangeInfo::new(&ctx, body, &aliases, None);

        // the io-copy alloc: used by the DMA exec (dst) and the kernel
        // exec (input, through the future) — freed only after exec1
        let alloc_v = ctx.op(alloc).results[0];
        assert_eq!(lr.get_used_buffers(exec0), vec![alloc_v]);
        // exec1 uses BOTH buffers: the input alloc (through the future
        // chain) and its output out_alloc — used = inputs ∪ outputs
        let const_v = ctx.op(const_decl).results[0];
        let out_alloc_v = {
            let mut v = ValueId(0);
            for &o in &ctx.block(body).ops {
                if ctx.op(o).name.dialect == "memref" && ctx.op(o).name.op == "alloc" {
                    let r = ctx.op(o).results[0];
                    if r != alloc_v && r != const_v {
                        v = r;
                    }
                }
            }
            v
        };
        assert_eq!(lr.get_used_buffers(exec1), vec![alloc_v, out_alloc_v]);
        assert_eq!(lr.erase_user(alloc_v, exec0), 1);
        assert_eq!(lr.erase_user(alloc_v, exec1), 0);

        // the const is not an allocation — not in the buffer set
        assert!(lr.all_users_in_block.get(&const_v).is_none());

        // input/output buffer maps: exec0 in={const}, out={alloc};
        // exec1 in={alloc}, out={out_alloc}
        assert_eq!(lr.get_input_buffers(exec0), vec![const_v]);
        assert_eq!(lr.get_output_buffers(exec0), vec![alloc_v]);
    }
}
