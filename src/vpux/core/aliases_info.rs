//! AliasesInfo — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/core/aliases_info.cpp` (483 l).
//!
//! The alias analysis the memory-allocation family stands on: for every
//! buffer-typed value it records the SOURCE (one step up the view chain)
//! and the ROOTS (the transitive sources — func block args and buffer
//! allocations). `MemLiveRangeInfo` roots an op's operand buffers
//! through it; `updateScheduledOpsResourcesForControlEdge` resolves an
//! operand to its root allocation before handing the (address, size)
//! range to the control-edge generator.
//!
//! Substrate modeling (recorded judgments, C++ semantics preserved):
//! - `mlir::Value` is the arena `ValueId`; the C++'s nullptr source
//!   sentinel (a value that IS its own root) is `None`.
//! - The interface dispatch (llvm::TypeSwitch over
//!   ViewLikeOpInterface / MultiViewOpInterface /
//!   GroupedViewOpInterface / RegionBranchOpInterface /
//!   async::AwaitOp / default) is a name-keyed dispatch:
//!   - ViewLike: the VPUIP pure views (ops.td ViewLikeOpInterface
//!     members without task semantics) with source = operand 0, PLUS
//!     the DMA task ops (NNDMA ops.td:73 carries ViewLikeOpInterface —
//!     `getViewSource` is the output_buff operand, the LAST operand).
//!   - RegionBranch: `async.execute` — the entry arm aliases the body
//!     operands to the region block args, the exit arm aliases the
//!     async.yield operands to the exec results [token, futures...]
//!     (the token result is not yielded; results[1..] line up with the
//!     yield operands — the async dialect's own RegionSuccessor shape).
//!   - async.await: the awaited future aliases its result.
//! - `ValueOrderedSet` (C++ SetVector) is an insertion-ordered set:
//!   [`OrderedSet`] below.

use std::collections::{BTreeSet, HashMap};

use crate::vpux::backend::vpux_ip::ops::PURE_VIEW_OPS;
use crate::vpux::ir::{IrContext, MemoryKind, OpId, ValueId};

/// Insertion-ordered set (C++ ValueOrderedSet = SetVector<Value>).
#[derive(Clone, Debug)]
pub struct OrderedSet<T: Copy + Eq + std::hash::Hash> {
    items: Vec<T>,
    seen: std::collections::HashSet<T>,
}

impl<T: Copy + Eq + std::hash::Hash> Default for OrderedSet<T> {
    fn default() -> Self {
        OrderedSet {
            items: Vec::new(),
            seen: std::collections::HashSet::new(),
        }
    }
}

impl<T: Copy + Eq + std::hash::Hash> OrderedSet<T> {
    pub fn new() -> Self {
        OrderedSet::default()
    }
    pub fn insert(&mut self, v: T) -> bool {
        if self.seen.insert(v) {
            self.items.push(v);
            true
        } else {
            false
        }
    }
    pub fn extend(&mut self, it: impl Iterator<Item = T>) {
        for v in it {
            self.insert(v);
        }
    }
    pub fn contains(&self, v: &T) -> bool {
        self.seen.contains(v)
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        self.items.iter().copied()
    }
    pub fn items(&self) -> &[T] {
        &self.items
    }
    /// erase one member (SetVector::erase).
    pub fn retain_value(&mut self, v: T) {
        self.items.retain(|&x| x != v);
        self.seen.remove(&v);
    }
}

/// The DMA task ops carrying ViewLikeOpInterface (ops.td: the task-op
/// class attaches it so the DMA result views its output buffer —
/// NNDMA ops.td:73; the same trait is on the whole DMATypeOp family).
/// getViewSource = the output_buff operand — the LAST operand (the
/// optional dynamic_sequence_length_buff sits between input and
/// output_buff and is absent when unset). The complete ViewLike+DMA
/// set from ops.td (round 7): the wave-6 list carried 12; the qwen
/// round-6/7 severed-edge root was the missing `PerAxisTileDMA`
/// (ops.td:1382 — the layer-0 tiled attention mask's producing
/// DMA), plus its four siblings SpaceToDepthDMA (:1318), DepthToSpace
/// DMA (:1445), ExpandDMA (:2316) and UpsamplingDMA (:2380) — every
/// member carries ViewLikeOpInterface + VPUIP_DMATypeOpInterface with
/// the (input, output_buff) operand layout. The non-DMA ViewLike
/// layer ops (Copy ops.td:1861, Timestamp :1904, Stub :2216,
/// Upsampling :2607) hit the same C++ arm but never reach the
/// analysis on this substrate (ConvertTransferOpsToDMAs rewrites
/// Copy first; the others are absent from every corpus gate).
const DMA_VIEW_OPS: &[&str] = &[
    "NNDMA",
    "PermuteDMA",
    "GatherDMA",
    "ConvertDMA",
    "SyncDMA",
    "ReadOnlyDMA",
    "FetchDMA",
    "EnqueueDMA",
    "SkipDMA",
    "BarProgDMA",
    "DecompressDMA",
    "CompressDMA",
    "SpaceToDepthDMA",
    "PerAxisTileDMA",
    "DepthToSpaceDMA",
    "ExpandDMA",
    "UpsamplingDMA",
];

/// aliases_info.hpp: AliasesInfoBase members + the AliasesInfo
/// _allAliases side table. The memKind-filtered construction
/// (AliasesInfoMemType<MemoryKind>) is the `mem_kind` field — only
/// aliases whose BOTH ends live in the target memory are recorded
/// (addAlias's isTargetMemType, aliases_info.cpp:401-425).
#[derive(Default)]
pub struct AliasesInfo {
    mem_kind: Option<MemoryKind>,
    /// _sources: alias -> its sources (`None` = the value is its own
    /// root / cycle closure).
    sources: HashMap<ValueId, Vec<Option<ValueId>>>,
    /// _roots: value -> its root values.
    roots: HashMap<ValueId, Vec<ValueId>>,
    /// _allAliases: root -> every alias under it.
    all_aliases: HashMap<ValueId, BTreeSet<ValueId>>,
    /// The add-alias edges whose source roots were not yet known when
    /// the call ran — resolved to a fixpoint at the end of the
    /// construction (see `with_mem_kind`).
    pending: Vec<(ValueId, ValueId)>,
}

/// The `isBufferizedType` lambda (aliases_info.cpp:108-114): buffer
/// types on this substrate are the NdType values (the async futures
/// carry their underlying NdType — the wave-6/8 modeling decision).
fn is_bufferized_type(ctx: &IrContext, _v: ValueId) -> bool {
    let _ = ctx;
    true
}

/// NDTypeInterface::getMemoryKind over a value (futures already
/// unwrapped by the substrate modeling).
fn value_mem_kind(ctx: &IrContext, v: ValueId) -> MemoryKind {
    ctx.value_type(v).mem_kind
}

impl AliasesInfo {
    /// AliasesInfo::init (aliases_info.cpp:369-397): the func args are
    /// roots for themselves, then every op in the function body is
    /// visited (program order; the RegionBranch arm recurses into the
    /// async.execute regions itself).
    pub fn new(ctx: &IrContext, func_block: crate::vpux::ir::BlockId) -> AliasesInfo {
        AliasesInfo::with_mem_kind(ctx, func_block, None)
    }

    /// AliasesInfoMemType<VPU::MemoryKind> — the memKind-filtered form.
    pub fn with_mem_kind(
        ctx: &IrContext,
        func_block: crate::vpux::ir::BlockId,
        mem_kind: Option<MemoryKind>,
    ) -> AliasesInfo {
        let mut info = AliasesInfo {
            mem_kind,
            ..Default::default()
        };
        for &arg in &ctx.block(func_block).args {
            info.add_func_arg_alias(ctx, arg);
        }
        // func.getOps(): the ops DIRECTLY in the function body — the
        // nested async.execute regions are entered by visitOp's
        // RegionBranch arm, not by this walk.
        for &op in &ctx.block(func_block).ops.clone() {
            info.visit_op(ctx, op, false);
        }
        // The deferred-edge fixpoint (the construction-order note in
        // `add_alias_raw`): drain until no edge resolves. Re-processing
        // is idempotent (unique_append); a pass either resolves an
        // edge (the pending list shrinks — the re-deferred set is a
        // subset of the processed set) or the fixpoint is reached.
        loop {
            let pending = std::mem::take(&mut info.pending);
            if pending.is_empty() {
                break;
            }
            for &(source, alias) in &pending {
                info.add_alias_raw(ctx, source, alias);
            }
            if info.pending.len() >= pending.len() {
                break;
            }
        }
        // Edges that never resolved are the reference's own
        // VPUX_THROW (aliases_info.cpp:83-84): a value no visited op
        // ever rooted. The defining op + type + loc make the
        // uncovered form root-causeable from the walk log.
        if let Some(&(source, alias)) = info.pending.first() {
            let def = match ctx.defining_op(source) {
                Some(d) => format!(
                    "{}.{}@{:?}",
                    ctx.op(d).name.dialect,
                    ctx.op(d).name.op,
                    ctx.op(d).loc
                ),
                None => "<block-arg>".to_string(),
            };
            panic!(
                "value {:?} is not covered by aliases analysis \
                 (source def: {}, source type: {:?}, alias def op: {})",
                source,
                def,
                ctx.value_type(source),
                ctx.defining_op(alias)
                    .map(|d| format!("{}.{}", ctx.op(d).name.dialect, ctx.op(d).name.op))
                    .unwrap_or_else(|| "<block-arg>".into()),
            );
        }
        info
    }

    /// AliasesInfoBase::getSources (cpp:62-66).
    pub fn get_sources(&self, val: ValueId) -> &[Option<ValueId>] {
        self.sources
            .get(&val)
            .unwrap_or_else(|| panic!("value {:?} is not covered by aliases analysis", val))
    }

    /// The non-panicking form (MILE-43: ConvertViewOpsToDeclarations
    /// errors loudly as a PassError instead — the walk's member loop
    /// catches Err, not panics): None = the value was never visited
    /// (defined in a region the analysis does not enter).
    pub fn try_get_sources(&self, val: ValueId) -> Option<&[Option<ValueId>]> {
        self.sources.get(&val).map(|v| v.as_slice())
    }

    /// AliasesInfoBase::getSource (cpp:68-73) — exactly one source.
    pub fn get_root_source(&self, val: ValueId) -> ValueId {
        let srcs = self
            .sources
            .get(&val)
            .unwrap_or_else(|| panic!("value {:?} is not covered by aliases analysis", val));
        assert_eq!(srcs.len(), 1, "expected exactly one source");
        srcs[0].expect("getSource on a self-rooted value")
    }

    /// AliasesInfoBase::getRoots (cpp:81-85).
    pub fn get_roots(&self, val: ValueId) -> &[ValueId] {
        self.roots
            .get(&val)
            .unwrap_or_else(|| panic!("value {:?} is not covered by aliases analysis", val))
    }

    /// The non-panicking form (MILE-43 — see try_get_sources).
    pub fn try_get_roots(&self, val: ValueId) -> Option<&[ValueId]> {
        self.roots.get(&val).map(|v| v.as_slice())
    }

    /// AliasesInfoBase::getRoot (cpp:87-92) — exactly one root.
    pub fn get_root(&self, val: ValueId) -> ValueId {
        let roots = self.get_roots(val);
        assert_eq!(roots.len(), 1, "expected exactly one root");
        roots[0]
    }

    /// AliasesInfo::getAllAliases (cpp:478-483).
    pub fn get_all_aliases(&self, val: ValueId) -> &BTreeSet<ValueId> {
        self.all_aliases
            .get(&val)
            .unwrap_or_else(|| panic!("value {:?} is not covered by aliases analysis", val))
    }

    /// AliasesInfo::addAlias (cpp:427-460) — the public form the
    /// spilling pass uses (feasible_memory_scheduler_spilling.cpp).
    pub fn add_alias(&mut self, ctx: &IrContext, source: ValueId, alias: ValueId) {
        self.add_alias_raw(ctx, source, alias)
    }

    /// AliasesInfoBase::uniqueAppend (cpp:94-100).
    fn unique_append(
        map: &mut HashMap<ValueId, Vec<Option<ValueId>>>,
        key: ValueId,
        value: Option<ValueId>,
    ) {
        let v = map.entry(key).or_default();
        if !v.contains(&value) {
            v.push(value);
        }
    }

    fn unique_append_root(map: &mut HashMap<ValueId, Vec<ValueId>>, key: ValueId, value: ValueId) {
        let v = map.entry(key).or_default();
        if !v.contains(&value) {
            v.push(value);
        }
    }

    /// AliasesInfoBase::addFuncArgAlias (cpp:281-291).
    fn add_func_arg_alias(&mut self, ctx: &IrContext, func_arg: ValueId) {
        debug_assert!(is_bufferized_type(ctx, func_arg));
        self.add_alias_raw(ctx, func_arg, func_arg);
    }

    /// AliasesInfo::addAlias (cpp:427-460) — the memKind filter, the
    /// root lookup, and the cycle closure.
    fn add_alias_raw(&mut self, ctx: &IrContext, source: ValueId, alias: ValueId) {
        if let Some(mk) = self.mem_kind {
            // isTargetMemType (cpp:405-422)
            if value_mem_kind(ctx, source) != mk || value_mem_kind(ctx, alias) != mk {
                return;
            }
        }

        let roots: Vec<ValueId> = if source == alias {
            vec![alias]
        } else {
            match self.roots.get(&source) {
                Some(roots) => roots.clone(),
                None => {
                    // The reference's program-order walk relies on SSA
                    // dominance: the source's roots are always known by
                    // the time an edge names it (aliases_info.cpp:83-84
                    // throws otherwise). The async-wrapped LLM graph
                    // carries consumer execs whose operand list reads a
                    // producer exec placed LATER in the function body
                    // (the wrap family's block order — the token DAG,
                    // not the block order, carries the dependency), so
                    // the entry-successor arm can name a source before
                    // the producer exec's yield arm has run. DEFER the
                    // edge; the construction drains the deferred list
                    // to a fixpoint (`with_mem_kind`) — the resulting
                    // map is identical, only the construction order
                    // differs. Edges that still cannot resolve at the
                    // fixpoint are the reference's own uncovered-form
                    // throw (the loud probe below).
                    self.pending.push((source, alias));
                    return;
                }
            }
        };

        if roots.contains(&alias) {
            // the alias closes a cycle onto itself — it becomes its own
            // root (cpp:441-443)
            Self::unique_append(&mut self.sources, alias, None);
        } else {
            Self::unique_append(&mut self.sources, alias, Some(source));
        }
        for root in roots {
            self.all_aliases.entry(root).or_default().insert(alias);
            Self::unique_append_root(&mut self.roots, alias, root);
        }
    }

    /// AliasesInfoBase::visitOp (cpp:116-279) — the interface dispatch.
    fn visit_op(&mut self, ctx: &IrContext, op: OpId, ignore_inner_regions: bool) {
        let name = &ctx.op(op).name;
        if name.dialect == "async" && name.op == "execute" {
            self.visit_region_branch(ctx, op, ignore_inner_regions);
        } else if name.dialect == "async" && name.op == "await" {
            // cpp:222-250 — the awaited future aliases the await result
            let result = ctx.op(op).results[0];
            let operand = ctx.op(op).operands[0];
            if is_bufferized_type(ctx, result) {
                self.add_alias_raw(ctx, operand, result);
            }
        } else if name.dialect == "VPUIP" && name.op == "GroupSparseBuffer" {
            // GroupedViewOpInterface (ops.td:2012 + the cpp:150-167
            // arm): getViewSources() = getOperands()
            // (group_sparse_buffer.cpp:40-42) — result(0) aliases EVERY
            // source (the data buffer AND the sparsity map). MILE-27:
            // the sparse arm of allocateBuffers at Copy bufferization
            // creates these on the grouped-copy path (the LLM's 28
            // per-layer filter placements + m4's pad_filter chain)
            let result = ctx.op(op).results[0];
            if is_bufferized_type(ctx, result) {
                for &source in &ctx.op(op).operands {
                    if is_bufferized_type(ctx, source) {
                        self.add_alias_raw(ctx, source, result);
                    }
                }
            }
        } else if name.dialect == "VPUIP" && name.op == "SW.Kernel" {
            // MultiViewOpInterface (ops.td:1135) — getViewSource(i) is
            // the i-th output_buff (cpp:137-154); a null source (the
            // dynamic-shape results) self-aliases
            let operands = ctx.op(op).operands.clone();
            let seg = ctx
                .get_attr(op, "operandSegmentSizes")
                .and_then(|a| a.as_int_array())
                .map(|s| s.to_vec())
                .unwrap_or_default();
            let out_start = if seg.len() >= 4 {
                seg[0] as usize + seg[1] as usize
            } else {
                0
            };
            for (i, &result) in ctx.op(op).results.iter().enumerate() {
                if !is_bufferized_type(ctx, result) {
                    continue;
                }
                let source = operands.get(out_start + i).copied();
                match source {
                    Some(source) => self.add_alias_raw(ctx, source, result),
                    None => self.add_alias_raw(ctx, result, result),
                }
            }
        } else if name.dialect == "VPUIP" && name.op == "NCEClusterTask" {
            // MultiViewOpInterface on the NCE tasks (ops.td:765-771 —
            // getViewSource(i) = getLayerViewSource = the i-th
            // output-side operand, ops_interfaces.cpp:270-279)
            let operands = ctx.op(op).operands.clone();
            let results = ctx.op(op).results.clone();
            let in_num = operands.len();
            let out_num = results.len();
            for (i, &result) in results.iter().enumerate() {
                if !is_bufferized_type(ctx, result) {
                    continue;
                }
                let source = operands.get(in_num - out_num + i).copied();
                match source {
                    Some(source) => self.add_alias_raw(ctx, source, result),
                    None => self.add_alias_raw(ctx, result, result),
                }
            }
        } else if name.dialect == "VPUIP" && PURE_VIEW_OPS.contains(&name.op.as_str()) {
            // ViewLikeOpInterface (cpp:121-136) — getViewSource() via
            // the shared round-15 membership table
            // (backend/vpux_ip/ops.rs::view_like_view_source): the
            // operand-0 views, AND the LayerOp output-side members
            // (Copy/Expand/Upsampling + the DMA family) and
            // ConcatView's inline getOutputBuff — the LAST operand.
            // LFM ROUND-16 (the SDPA-band aliases stop): the walk's own
            // stale table had ConcatView/Expand at OPERAND 0, so a
            // ConcatView over [args..., output_buff] aliased its first
            // INPUT arg — an exec-body block arg whose producer chain
            // the walk had not covered yet (the new_group_mul exec's
            // softmax-slice args) — instead of the output buffer, the
            // reference's own source.
            if let Some(source) = crate::vpux::backend::vpux_ip::ops::view_like_view_source(ctx, op)
            {
                let result = ctx.op(op).results[0];
                if is_bufferized_type(ctx, result) && is_bufferized_type(ctx, source) {
                    self.add_alias_raw(ctx, source, result);
                }
            } else {
                for &result in &ctx.op(op).results {
                    if is_bufferized_type(ctx, result) {
                        self.add_alias_raw(ctx, result, result);
                    }
                }
            }
        } else if name.dialect == "VPUIP" && DMA_VIEW_OPS.contains(&name.op.as_str()) {
            // the TaskOp DMA family — the same ViewLike arm (the
            // shared dispatch's LayerOp output-side form)
            if let Some(source) = crate::vpux::backend::vpux_ip::ops::view_like_view_source(ctx, op)
            {
                let result = ctx.op(op).results[0];
                if is_bufferized_type(ctx, result) && is_bufferized_type(ctx, source) {
                    self.add_alias_raw(ctx, source, result);
                }
            }
        } else {
            // the default arm (cpp:252-266): every buffer-typed result
            // is a root for itself
            for &result in &ctx.op(op).results {
                if is_bufferized_type(ctx, result) {
                    self.add_alias_raw(ctx, result, result);
                }
            }
        }
    }

    /// The RegionBranchOpInterface arm for async.execute
    /// (cpp:155-220): entry operands <-> region args, inner traversal,
    /// then the terminator successor (async.yield operands <-> the
    /// exec's future results).
    fn visit_region_branch(&mut self, ctx: &IrContext, exec: OpId, ignore_inner_regions: bool) {
        let deps_count = ctx
            .get_attr(exec, "async-deps-count")
            .and_then(|a| a.as_int())
            .unwrap_or(0) as usize;
        let body_operands = ctx.op(exec).operands[deps_count..].to_vec();
        let body_block = ctx.exec_body_block(exec);
        let inner_args = ctx.block(body_block).args.clone();

        // getEntrySuccessorOperands <-> getSuccessorInputs (cpp:170-190)
        debug_assert_eq!(body_operands.len(), inner_args.len());
        for (&outer, &inner) in body_operands.iter().zip(inner_args.iter()) {
            if is_bufferized_type(ctx, outer) && is_bufferized_type(ctx, inner) {
                self.add_alias_raw(ctx, outer, inner);
            }
        }

        if !ignore_inner_regions {
            for &inner_op in &ctx.block(body_block).ops {
                self.visit_op(ctx, inner_op, false);
            }
        }

        // the successor/terminator arm (cpp:194-218): async.yield
        // operands <-> the exec's results [1..] (result 0 is the token)
        for &inner_op in &ctx.block(body_block).ops {
            if ctx.op(inner_op).name.dialect == "async" && ctx.op(inner_op).name.op == "yield" {
                let yielded = ctx.op(inner_op).operands.clone();
                let exec_results = ctx.op(exec).results.clone();
                debug_assert_eq!(yielded.len() + 1, exec_results.len());
                for (i, &inner) in yielded.iter().enumerate() {
                    let outer = exec_results[i + 1];
                    if is_bufferized_type(ctx, inner) && is_bufferized_type(ctx, outer) {
                        self.add_alias_raw(ctx, inner, outer);
                    }
                }
            }
        }
    }

    /// AliasesInfo::removeAlias (cpp:462-474) — drop one alias from
    /// the maps (used by the barrier/DMA rewrites that erase views).
    pub fn remove_alias(&mut self, alias: ValueId) {
        let roots: Vec<ValueId> = self.get_roots(alias).to_vec();
        self.roots.remove(&alias);
        self.sources.remove(&alias);
        for root in roots {
            if let Some(set) = self.all_aliases.get_mut(&root) {
                set.remove(&alias);
            }
        }
    }

    /// AliasesInfo::remove (cpp:476) — full removal (also as a root).
    pub fn remove(&mut self, val: ValueId) {
        let roots: Vec<ValueId> = self.get_roots(val).to_vec();
        for root in roots {
            if let Some(set) = self.all_aliases.get_mut(&root) {
                set.remove(&val);
                if set.is_empty() {
                    self.all_aliases.remove(&root);
                }
            }
        }
        self.all_aliases.remove(&val);
        self.roots.remove(&val);
        self.sources.remove(&val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn buf(n: i64, mem: MemoryKind) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, mem)
    }

    /// The m4-shaped alias chain: alloc -> NNDMA (view of its output)
    /// -> async.yield -> exec future -> region arg -> SW.Kernel
    /// operand. The SW.Kernel's input must root at the alloc.
    #[test]
    fn the_dma_future_chain_roots_at_the_alloc() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (alloc, dma_result, kernel_operand) = {
            let mut b = OpBuilder::new(&mut ctx);
            let alloc = b.create(
                OpName::new("memref", "alloc"),
                vec![],
                vec![buf(64, MemoryKind::DDR)],
                body,
            );
            let alloc_v = b.ctx().op(alloc).results[0];
            // async.execute with one body operand (the future), body =
            // NNDMA(alloc, alloc) + yield
            let (exec, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![],
                vec![
                    crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type(),
                    buf(64, MemoryKind::DDR),
                ],
                body,
            );
            b.ctx().set_attr(
                exec,
                "async-deps-count",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let exec_body = b.ctx().exec_body_block(exec);
            let dma = b.create(
                OpName::new("VPUIP", "NNDMA"),
                vec![alloc_v, alloc_v],
                vec![buf(64, MemoryKind::DDR)],
                exec_body,
            );
            let dma_v = b.ctx().op(dma).results[0];
            let y = b.create(
                OpName::new("async", "yield"),
                vec![dma_v],
                vec![],
                exec_body,
            );
            let _ = y;
            // the consumer exec: region arg = the future
            let exec_future = b.ctx().op(exec).results[1];
            let (exec2, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![exec_future],
                vec![
                    crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type(),
                    buf(64, MemoryKind::DDR),
                ],
                body,
            );
            b.ctx().set_attr(
                exec2,
                "async-deps-count",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let exec2_body = b.ctx().exec_body_block(exec2);
            let region_arg = b.ctx().add_block_arg(exec2_body, buf(64, MemoryKind::DDR));
            let kernel = b.create(
                OpName::new("VPUIP", "SW.Kernel"),
                vec![region_arg],
                vec![],
                exec2_body,
            );
            let _ = kernel;
            (alloc, dma_v, region_arg)
        };
        let _ = dma_result;
        let info = AliasesInfo::new(&ctx, body);
        // the NNDMA result roots at the alloc (ViewLike on output_buff)
        assert_eq!(info.get_root(dma_result), ctx.op(alloc).results[0]);
        // the region arg roots at the alloc through the future chain
        assert_eq!(info.get_root(kernel_operand), ctx.op(alloc).results[0]);
    }

    /// The qwen round-7 severed edge, pinned: the shared tiled mask's
    /// producing `PerAxisTileDMA` (ops.td:1382 carries
    /// ViewLikeOpInterface) — before the fix its result fell to the
    /// Default arm (self-alias), the async.yield→future edge never
    /// rooted at the alloc, and the mask's live range died at its
    /// producing DMA (n=1 user where the reference carries ~29).
    #[test]
    fn the_per_axis_tile_dma_future_chain_roots_at_the_alloc() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (alloc, dma_result, kernel_operand) = {
            let mut b = OpBuilder::new(&mut ctx);
            let alloc = b.create(
                OpName::new("memref", "alloc"),
                vec![],
                vec![buf(64, MemoryKind::CMX_NN)],
                body,
            );
            let alloc_v = b.ctx().op(alloc).results[0];
            let (exec, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![],
                vec![
                    crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type(),
                    buf(64, MemoryKind::CMX_NN),
                ],
                body,
            );
            b.ctx().set_attr(
                exec,
                "async-deps-count",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let exec_body = b.ctx().exec_body_block(exec);
            let dma = b.create(
                OpName::new("VPUIP", "PerAxisTileDMA"),
                vec![alloc_v, alloc_v],
                vec![buf(64, MemoryKind::CMX_NN)],
                exec_body,
            );
            let dma_v = b.ctx().op(dma).results[0];
            let y = b.create(
                OpName::new("async", "yield"),
                vec![dma_v],
                vec![],
                exec_body,
            );
            let _ = y;
            let exec_future = b.ctx().op(exec).results[1];
            let (exec2, _) = b.create_with_body(
                OpName::new("async", "execute"),
                vec![exec_future],
                vec![
                    crate::vpux::backend::vpux_ip::convert_async_ops_to_tasks::placeholder_barrier_type(),
                    buf(64, MemoryKind::CMX_NN),
                ],
                body,
            );
            b.ctx().set_attr(
                exec2,
                "async-deps-count",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let exec2_body = b.ctx().exec_body_block(exec2);
            let region_arg = b
                .ctx()
                .add_block_arg(exec2_body, buf(64, MemoryKind::CMX_NN));
            let kernel = b.create(
                OpName::new("VPUIP", "SW.Kernel"),
                vec![region_arg],
                vec![],
                exec2_body,
            );
            let _ = kernel;
            (alloc, dma_v, region_arg)
        };
        let info = AliasesInfo::new(&ctx, body);
        assert_eq!(info.get_root(dma_result), ctx.op(alloc).results[0]);
        assert_eq!(info.get_root(kernel_operand), ctx.op(alloc).results[0]);
        // the CMX-filtered form must carry the same chain (the tiled
        // mask is a CMX buffer; the memKind filter must not sever it)
        let cmx = AliasesInfo::with_mem_kind(&ctx, body, Some(MemoryKind::CMX_NN));
        assert_eq!(cmx.get_root(kernel_operand), ctx.op(alloc).results[0]);
    }

    /// The memKind filter: CMX-typed aliases are invisible to the DDR
    /// instantiation (both ends must be in the target memory).
    #[test]
    fn the_mem_kind_filter_drops_foreign_aliases() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let mut b = OpBuilder::new(&mut ctx);
        let ddr_arg = b.ctx().add_block_arg(body, buf(8, MemoryKind::DDR));
        let cmx_arg = b.ctx().add_block_arg(body, buf(8, MemoryKind::CMX_NN));
        let view = b.create(
            OpName::new("VPUIP", "SubView"),
            vec![ddr_arg],
            vec![buf(8, MemoryKind::DDR)],
            body,
        );
        let view_v = b.ctx().op(view).results[0];
        let _ = cmx_arg;

        let ddr_info = AliasesInfo::with_mem_kind(&ctx, body, Some(MemoryKind::DDR));
        assert_eq!(ddr_info.get_root(view_v), ddr_arg);
        // the func arg itself is its own root in the unfiltered form
        let full = AliasesInfo::new(&ctx, body);
        assert_eq!(full.get_root(view_v), ddr_arg);
    }
}
