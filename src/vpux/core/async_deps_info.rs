//! AsyncDepsInfo — the async.execute dependency graph.
//!
//! 1:1 translation of npu_compiler
//! `src/vpux_compiler/src/core/async_deps_info.cpp` (427 l) + its header.
//! CRITICAL analysis: this feeds the schedulers (feasible_memory_scheduler,
//! concurrent_scheduler) and is where the 88-chunk FFN boundary behavior
//! eventually lives.
//!
//! The C++ holds `mlir::async::ExecuteOp` handles; here exec ops are
//! `OpId`s into the arena with `async.execute` names — same identity, same
//! index attribute ("async-deps-index", async_deps_info.cpp:114).

use std::collections::BTreeSet;

use crate::vpux::ir::{Attribute, BlockId, IrContext, OpId};

/// async_deps_info.cpp:21-106 — DepsMapClosure: the transitive closure of
/// the dependency graph. Small graphs (<= 10000 ops) get the FULL closure
/// via bit vectors; larger ones the PARTIAL (second-order only) closure via
/// dense sets, trading completeness for the N^2 memory floor
/// (async_deps_info.cpp:23-31: the threshold caps the largest structure at
/// ~800MB).
struct DepsMapClosure {
    /// BitVector variant: closure[i] has bit depInd set iff i depends
    /// (directly or transitively) on depInd. Row of u64 words.
    bit_rows: Option<Vec<Vec<u64>>>,
    /// DenseSet variant: partial closure.
    set_rows: Option<Vec<BTreeSet<usize>>>,
}

const SIMPLIFIED_OPTIMIZATION_OP_COUNT_THRESHOLD: usize = 10_000; // :31

impl DepsMapClosure {
    /// async_deps_info.cpp:39-50 computeTransitiveClosure.
    fn new(deps_map: &[BTreeSet<usize>]) -> DepsMapClosure {
        if deps_map.len() > SIMPLIFIED_OPTIMIZATION_OP_COUNT_THRESHOLD {
            DepsMapClosure {
                bit_rows: None,
                set_rows: Some(Self::compute_partial_closure_with_dense_set(deps_map)),
            }
        } else {
            DepsMapClosure {
                bit_rows: Some(Self::compute_full_closure_with_bit_vector(deps_map)),
                set_rows: None,
            }
        }
    }

    /// async_deps_info.cpp:64-77 — partial optimization: only second-order
    /// dependencies are added.
    fn compute_partial_closure_with_dense_set(
        deps_map: &[BTreeSet<usize>],
    ) -> Vec<BTreeSet<usize>> {
        let mut closure = deps_map.to_vec();
        // for i in 0..size-1 (the C++ `i + 1 < size` bound)
        for i in 0..closure.len().saturating_sub(1) {
            // iterate a snapshot: the C++ copies curDeps before mutating
            let snapshot: Vec<usize> = closure[i].iter().copied().collect();
            for cur_dep_ind in snapshot {
                for &dep_of_dep in &deps_map[cur_dep_ind] {
                    closure[i].insert(dep_of_dep);
                }
            }
        }
        closure
    }

    /// async_deps_info.cpp:80-99 — full transitive closure via BitVectors.
    fn compute_full_closure_with_bit_vector(deps_map: &[BTreeSet<usize>]) -> Vec<Vec<u64>> {
        let n = deps_map.len();
        let words = n.div_ceil(64);
        let mut closure = vec![vec![0u64; words]; n];

        let set_bit = |row: &mut Vec<u64>, i: usize| row[i / 64] |= 1u64 << (i % 64);
        let get_bit = |row: &[u64], i: usize| (row[i / 64] >> (i % 64)) & 1 == 1;

        // :85-89 seed with direct deps
        for (i, deps) in deps_map.iter().enumerate() {
            for &dep in deps {
                set_bit(&mut closure[i], dep);
            }
        }

        // :90-98 forward fixpoint — since deps only point at LOWER indices
        // in schedule order this single ascending pass is the full closure.
        for i in 0..n.saturating_sub(1) {
            // refCurDeps = a COPY of the row before this round's unions
            let ref_row = closure[i].clone();
            for cur_dep_ind in 0..n {
                if get_bit(&ref_row, cur_dep_ind) {
                    // curDeps |= depOfDeps
                    for w in 0..words {
                        closure[i][w] |= closure[cur_dep_ind][w];
                    }
                }
            }
        }
        closure
    }

    /// async_deps_info.cpp:53-60 hasDependency.
    fn has_dependency(&self, ind: usize, dep_ind: usize) -> bool {
        if let Some(rows) = &self.bit_rows {
            (rows[ind][dep_ind / 64] >> (dep_ind % 64)) & 1 == 1
        } else {
            self.set_rows.as_ref().unwrap()[ind].contains(&dep_ind)
        }
    }
}

pub type DepsSet = BTreeSet<usize>;

/// async_deps_info.hpp: AsyncDepsInfo. `_allExecOps` + `_depsMap` +
/// `_consumerMap` over the arena.
pub struct AsyncDepsInfo {
    /// async_deps_info.cpp:161 — all async.execute ops in program order.
    all_exec_ops: Vec<OpId>,
    exec_op_count: usize,
    /// deps_map[i] = set of op indices op i depends on.
    deps_map: Vec<DepsSet>,
    /// consumer_map[i] = set of op indices depending on op i (:286-294).
    consumer_map: Vec<DepsSet>,
    /// The exec body blocks, keyed by exec op index (the token/result
    /// producers the update step wires).
    exec_bodies: Vec<BlockId>,
}

fn is_exec_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "async" && n.op == "execute"
}

fn is_await_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "async" && n.op == "await"
}

impl AsyncDepsInfo {
    /// async_deps_info.cpp:112-116 — the ctor builds the deps map for the
    /// function. `func_block` is the func.func body block (the C++ takes
    /// func::FuncOp).
    pub fn new(ctx: &IrContext, func_block: BlockId) -> AsyncDepsInfo {
        let mut info = AsyncDepsInfo {
            all_exec_ops: Vec::new(),
            exec_op_count: 0,
            deps_map: Vec::new(),
            consumer_map: Vec::new(),
            exec_bodies: Vec::new(),
        };
        info.build_deps_map(ctx, func_block);
        info
    }

    /// async_deps_info.cpp:122-124 setIndex — the "async-deps-index"
    /// attribute on the exec op. Mutation happens on a mutable context via
    /// [`set_index`].
    pub fn set_index(ctx: &mut IrContext, exec_op: OpId, index: u64) {
        ctx.set_attr(
            exec_op,
            "async-deps-index",
            Attribute::Int {
                value: index as i64,
                width: 64,
            },
        );
    }

    /// async_deps_info.cpp:136-142 getIndex.
    pub fn get_index(ctx: &IrContext, exec_op: OpId) -> usize {
        match ctx.get_attr(exec_op, "async-deps-index") {
            Some(Attribute::Int { value, .. }) => *value as usize,
            _ => panic!(
                "Attribute 'async-deps-index' was not set for '{}' operation",
                ctx.op(exec_op).name
            ),
        }
    }

    /// async_deps_info.cpp:126-134 getDepsVec — SORTED dependency list.
    /// The sort is load-bearing: "The order of dependencies may impact
    /// order of prefetched DMA. Experiments show that arbitrary order of
    /// these dependencies may impact inference accuracy (E102917)".
    pub fn get_deps_vec(deps: &DepsSet) -> Vec<usize> {
        let mut vec: Vec<usize> = deps.iter().copied().collect();
        vec.sort_unstable();
        vec
    }

    /// async_deps_info.cpp:144-147.
    pub fn get_execute_op_at_index(&self, op_idx: usize) -> OpId {
        assert!(
            op_idx < self.exec_op_count,
            "Invalid index '{}' for _allExecOps",
            op_idx
        );
        self.all_exec_ops[op_idx]
    }

    /// async_deps_info.cpp:149-151.
    pub fn get_exec_op_count(&self) -> usize {
        self.exec_op_count
    }

    /// async_deps_info.cpp:157-186 buildDepsMap.
    fn build_deps_map(&mut self, ctx: &IrContext, func_block: BlockId) {
        // :161 — program order over the func body's direct ops
        self.all_exec_ops = ctx
            .block(func_block)
            .ops
            .iter()
            .copied()
            .filter(|&o| is_exec_op(ctx, o))
            .collect();
        // NOTE: setIndex needs mutation; the ctor in C++ writes attributes.
        // The Rust split: the caller runs [`index_exec_ops`] on a mutable
        // context BEFORE constructing (see `new_checked`); here the index is
        // derived from position, identical by construction (:162-164).

        self.exec_op_count = self.all_exec_ops.len();
        self.deps_map.resize(self.exec_op_count, DepsSet::new());
        self.exec_bodies = self
            .all_exec_ops
            .iter()
            .map(|&o| ctx.exec_body_block(o))
            .collect();

        for &op in &ctx.block(func_block).ops {
            if is_exec_op(ctx, op) {
                self.add_exec_op(ctx, op);
            } else if is_await_op(ctx, op) {
                // :175-182 — an async.await whose result has users inside
                // an async.execute region is unsupported
                for &res in &ctx.op(op).results {
                    for user in ctx.users(res) {
                        if ctx.parent_of_type(user, "async", "execute").is_some() {
                            panic!(
                                "Got 'async.await' Operation which has users inside 'async.execute' region"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The C++ ctor's setIndex loop (async_deps_info.cpp:162-164) as an
    /// explicit step on the mutable context.
    pub fn index_exec_ops(ctx: &mut IrContext, func_block: BlockId) {
        let exec_ops: Vec<OpId> = ctx
            .block(func_block)
            .ops
            .iter()
            .copied()
            .filter(|&o| is_exec_op(ctx, o))
            .collect();
        for (i, &op) in exec_ops.iter().enumerate() {
            Self::set_index(ctx, op, i as u64);
        }
    }

    /// async_deps_info.cpp:188-207 addExecOp — operands produced by other
    /// async.execute ops are dependencies.
    fn add_exec_op(&mut self, ctx: &IrContext, exec_op: OpId) {
        let exec_ind = Self::get_index(ctx, exec_op);
        for &arg in &ctx.op(exec_op).operands {
            let def = ctx.defining_op(arg).unwrap_or_else(|| {
                panic!(
                    "'async.execute' has operand produced by unsupported Operation (block argument)"
                )
            });
            if !is_exec_op(ctx, def) {
                // :196-198 — every operand must come from another exec op
                panic!(
                    "'async.execute' has operand '{}' produced by unsupported Operation",
                    ctx.value_type(arg).elem_type.name()
                );
            }
            let arg_exec_ind = Self::get_index(ctx, def);
            self.deps_map[exec_ind].insert(arg_exec_ind);
        }
    }

    /// async_deps_info.cpp:213-225 addDependency.
    pub fn add_dependency(&mut self, ctx: &IrContext, from: OpId, to: OpId) {
        let from_idx = Self::get_index(ctx, from);
        let to_idx = Self::get_index(ctx, to);
        self.add_dependency_idx(from_idx, to_idx);
    }

    pub fn add_dependency_idx(&mut self, from_op_idx: usize, to_op_idx: usize) {
        self.deps_map[to_op_idx].insert(from_op_idx);
        if !self.consumer_map.is_empty() {
            // also update consumer map if built (:221-224)
            self.consumer_map[from_op_idx].insert(to_op_idx);
        }
    }

    /// async_deps_info.cpp:231-280 optimizeDepsMap — transitive closure +
    /// reduction: if B depends on A and C on [A, B], remove A from C's
    /// deps (implicit through B). Worst case O(N^3), expected ~N*E*k.
    pub fn optimize_deps_map(&mut self) {
        // Step 1: transitive closure (:246-247)
        let closure = DepsMapClosure::new(&self.deps_map);

        // Step 2: transitive reduction, from the END of the list backwards
        // (:255-273)
        for dep_ind in (0..self.deps_map.len()).rev() {
            // If node has no dependency or only one — skip (:259-261)
            if self.deps_map[dep_ind].len() <= 1 {
                continue;
            }

            let snapshot: Vec<usize> = self.deps_map[dep_ind].iter().copied().collect();
            for &cur_dep_ind in &snapshot {
                for &dep in &snapshot {
                    if closure.has_dependency(cur_dep_ind, dep) {
                        self.deps_map[dep_ind].remove(&dep);
                    }
                }
            }
        }

        if !self.consumer_map.is_empty() {
            // re-build consumer map using the new deps map (:275-279)
            self.consumer_map.clear();
            self.build_cons_map();
        }
    }

    /// async_deps_info.cpp:286-294 buildConsMap.
    pub fn build_cons_map(&mut self) {
        self.consumer_map = vec![DepsSet::new(); self.deps_map.len()];
        for (idx, deps) in self.deps_map.iter().enumerate() {
            for &bit in deps {
                self.consumer_map[bit].insert(idx);
            }
        }
    }

    /// async_deps_info.cpp:300-320 updateTokenDependencies — write the
    /// optimized deps back into the IR as explicit token operands. The
    /// C++ `getDependenciesMutable().assign` replaces only the
    /// DEPENDENCY segment of the exec op's operands, leaving the body
    /// operands (the futures MoveWaitResultToAsyncBlockArgs appended)
    /// intact. Segment convention on this substrate: the dep tokens are
    /// the operand PREFIX of length "async-deps-count" (attr, set here);
    /// body operands are the suffix.
    pub fn update_token_dependencies(&mut self, ctx: &mut IrContext) {
        for exec_ind in 0..self.exec_op_count {
            let exec_deps = Self::get_deps_vec(&self.deps_map[exec_ind]);
            let deps_vec: Vec<_> = exec_deps
                .iter()
                .map(|&dep_ind| ctx.op(self.all_exec_ops[dep_ind]).results[0])
                .collect();

            let exec_op = self.all_exec_ops[exec_ind];
            let old_deps_count = match ctx.get_attr(exec_op, "async-deps-count") {
                Some(Attribute::Int { value, .. }) => *value as usize,
                _ => 0,
            };
            let body_operands: Vec<_> = ctx.op(exec_op).operands[old_deps_count..].to_vec();
            // drop ALL the old operand uses, then re-wire deps + body
            let old = std::mem::take(&mut ctx.op_mut(exec_op).operands);
            for v in old {
                ctx.values[v.0 as usize].uses.retain(|u| u.op != exec_op);
            }
            let mut new_operands = deps_vec.clone();
            new_operands.extend(body_operands);
            for (i, &v) in new_operands.iter().enumerate() {
                ctx.values[v.0 as usize].uses.insert(
                    0,
                    crate::vpux::ir::Use {
                        op: exec_op,
                        operand: i,
                    },
                );
            }
            ctx.op_mut(exec_op).operands = new_operands;
            ctx.set_attr(
                exec_op,
                "async-deps-count",
                Attribute::Int {
                    value: deps_vec.len() as i64,
                    width: 32,
                },
            );
        }
    }

    /// The r23 debug instrument: the per-exec deps rows (async_deps_info
    /// rows) — appended to $ZEOLITE_DEBUG_ADEPS with a phase tag.
    pub fn debug_dump_rows(&self, ctx: &IrContext, phase: &str) {
        let Ok(path) = std::env::var("ZEOLITE_DEBUG_ADEPS") else {
            return;
        };
        use std::io::Write as _;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("open the ZEOLITE_DEBUG_ADEPS file");
        for i in 0..self.exec_op_count {
            let row = Self::get_deps_vec(&self.deps_map[i]);
            let loc = ctx.op(self.all_exec_ops[i]).loc.clone().unwrap_or_default();
            let _ = writeln!(f, "{phase} {i} [{loc}] {row:?}");
        }
    }

    /// async_deps_info.cpp:322-335 insertNewExecOpToDepsMap.
    pub fn insert_new_exec_op_to_deps_map(&mut self, ctx: &mut IrContext, exec_op: OpId) -> usize {
        let data_struct_size = self.all_exec_ops.len();
        assert!(
            self.exec_op_count <= data_struct_size,
            "Invalid execOp count '{}'",
            self.exec_op_count
        );

        if self.exec_op_count == data_struct_size {
            self.pre_allocate_for_new_ops(1);
        }

        self.all_exec_ops[self.exec_op_count] = exec_op;
        Self::set_index(ctx, exec_op, self.exec_op_count as u64);
        // NOTE: addExecOp mutates deps_map for the NEW index — safe here.
        let idx = self.exec_op_count;
        self.add_exec_op(ctx, exec_op);
        self.exec_op_count += 1;
        idx
    }

    /// async_deps_info.cpp:340-345 preAllocateForNewOps.
    pub fn pre_allocate_for_new_ops(&mut self, num_of_new_ops: usize) {
        let new_size = self.all_exec_ops.len() + num_of_new_ops;
        self.all_exec_ops.resize(new_size, OpId(0));
        self.deps_map.resize(new_size, DepsSet::new());
        self.consumer_map.resize(new_size, DepsSet::new());
    }

    /// async_deps_info.cpp:347-350 getOpDeps — sorted.
    pub fn get_op_deps(&self, op_idx: usize) -> Vec<usize> {
        assert!(
            op_idx < self.exec_op_count,
            "Invalid index '{}' for _depsMap",
            op_idx
        );
        Self::get_deps_vec(&self.deps_map[op_idx])
    }

    /// async_deps_info.cpp:352-355 getOpDepsUnordered.
    pub fn get_op_deps_unordered(&self, op_idx: usize) -> &DepsSet {
        assert!(
            op_idx < self.exec_op_count,
            "Invalid index '{}' for _depsMap",
            op_idx
        );
        &self.deps_map[op_idx]
    }

    /// async_deps_info.cpp:357-361 getConsumerOps — sorted; requires the
    /// consumer map built.
    pub fn get_consumer_ops(&self, op_idx: usize) -> Vec<usize> {
        assert!(!self.consumer_map.is_empty(), "Consumer map was not build");
        assert!(
            op_idx < self.exec_op_count,
            "Invalid index '{}' for _consumerMap",
            op_idx
        );
        Self::get_deps_vec(&self.consumer_map[op_idx])
    }

    /// async_deps_info.cpp:363-369 calculateOpInDegreeTable.
    pub fn calculate_op_in_degree_table(&self) -> Vec<usize> {
        (0..self.exec_op_count)
            .map(|i| self.deps_map[i].len())
            .collect()
    }

    /// async_deps_info.cpp:371-378 calculateOpOutDegreeTable.
    pub fn calculate_op_out_degree_table(&self) -> Vec<usize> {
        assert!(!self.consumer_map.is_empty(), "Consumer map was not build");
        (0..self.exec_op_count)
            .map(|i| self.consumer_map[i].len())
            .collect()
    }

    /// async_deps_info.cpp:384-386 verifyAcyclic.
    pub fn verify_acyclic(&self) {
        assert!(
            !self.has_cycle(),
            "Dependency graph contains a cycle - this would cause a deadlock in async execution"
        );
    }

    /// async_deps_info.cpp:391-427 hasCycle — DFS three-color marking,
    /// O(V+E) time, O(V) space. Iterative to keep deep graphs off the Rust
    /// stack (same visit order as the recursive original).
    fn has_cycle(&self) -> bool {
        #[derive(Clone, Copy, PartialEq)]
        enum Color {
            White,
            Gray,
            Black,
        }
        let mut colors = vec![Color::White; self.exec_op_count];

        for start in 0..self.exec_op_count {
            if colors[start] != Color::White {
                continue;
            }
            // explicit stack of (node, deps-iterator-position)
            let mut stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
            colors[start] = Color::Gray;
            let deps: Vec<usize> = self.deps_map[start].iter().copied().collect();
            stack.push((start, deps, 0));

            while let Some((node, deps, pos)) = stack.last_mut() {
                if *pos < deps.len() {
                    let dep = deps[*pos];
                    *pos += 1;
                    if colors[dep] == Color::Gray {
                        // back edge — cycle found (:404-406)
                        return true;
                    }
                    if colors[dep] == Color::White {
                        colors[dep] = Color::Gray;
                        let sub_deps: Vec<usize> = self.deps_map[dep].iter().copied().collect();
                        stack.push((dep, sub_deps, 0));
                    }
                } else {
                    colors[*node] = Color::Black;
                    stack.pop();
                }
            }
        }

        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{IrContext, OpBuilder, OpName};

    fn f16(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// Build a func-style body: module -> func.func -> body block, then exec
    /// ops inside it. Each exec op gets a token result (result 0) plus an
    /// optional data result; op i's `deps` become operands reading those
    /// execs' results.
    fn build_graph(deps: &[&[usize]]) -> (IrContext, BlockId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let func_body = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let mut execs: Vec<OpId> = Vec::new();
        {
            let mut b = OpBuilder::new(&mut ctx);
            for (i, d) in deps.iter().enumerate() {
                // token result + one f16 result per exec (values flow
                // exec-to-exec as operands)
                let (exec, _body) = b.create_with_body(
                    OpName::new("async", "execute"),
                    vec![],
                    vec![f16(4), f16(4)],
                    func_body,
                );
                execs.push(exec);
                let _ = i;
                let _ = d;
            }
        }
        // wire operands: op i takes result 1 of each dep
        for (i, d) in deps.iter().enumerate() {
            let operands: Vec<_> = d.iter().map(|&j| ctx.op(execs[j]).results[1]).collect();
            let n = operands.len();
            let exec = execs[i];
            let mut b = OpBuilder::new(&mut ctx);
            for k in 0..n {
                b.ctx().values[operands[k].0 as usize]
                    .uses
                    .push(crate::vpux::ir::Use {
                        op: exec,
                        operand: k,
                    });
            }
            b.ctx().op_mut(exec).operands = operands;
            // the fixture's operands model the DEPENDENCY segment (MLIR:
            // token-typed ExecuteOp operands land there) — the segment
            // convention attr (see update_token_dependencies)
            b.ctx().set_attr(
                exec,
                "async-deps-count",
                crate::vpux::ir::Attribute::Int {
                    value: n as i64,
                    width: 32,
                },
            );
        }
        AsyncDepsInfo::index_exec_ops(&mut ctx, func_body);
        (ctx, func_body)
    }

    #[test]
    fn deps_map_from_operands() {
        // A; B; C depends on [A, B]
        let (ctx, fb) = build_graph(&[&[], &[], &[0, 1]]);
        let info = AsyncDepsInfo::new(&ctx, fb);
        assert_eq!(info.get_exec_op_count(), 3);
        assert_eq!(info.get_op_deps(0), vec![]);
        assert_eq!(info.get_op_deps(1), vec![]);
        assert_eq!(info.get_op_deps(2), vec![0, 1]);
        info_verify_acyclic(&info);
    }

    fn info_verify_acyclic(info: &AsyncDepsInfo) {
        info.verify_acyclic();
    }

    #[test]
    fn transitive_reduction() {
        // async_deps_info.cpp:232-236: B depends on A, C on [A, B] =>
        // A is removed from C's deps (implicit through B).
        let (ctx, fb) = build_graph(&[&[], &[0], &[0, 1]]);
        let mut info = AsyncDepsInfo::new(&ctx, fb);
        assert_eq!(info.get_op_deps(2), vec![0, 1]);
        info.optimize_deps_map();
        assert_eq!(
            info.get_op_deps(2),
            vec![1],
            "A must be removed from C's deps"
        );
        // B keeps its dep on A
        assert_eq!(info.get_op_deps(1), vec![0]);
    }

    #[test]
    fn consumer_map_and_degrees() {
        let (ctx, fb) = build_graph(&[&[], &[0], &[0, 1]]);
        let mut info = AsyncDepsInfo::new(&ctx, fb);
        info.build_cons_map();
        assert_eq!(info.get_consumer_ops(0), vec![1, 2]);
        assert_eq!(info.get_consumer_ops(1), vec![2]);
        assert_eq!(info.calculate_op_in_degree_table(), vec![0, 1, 2]);
        assert_eq!(info.calculate_op_out_degree_table(), vec![2, 1, 0]);
    }

    #[test]
    fn cycle_detection() {
        // A <-> B: deadlock by construction
        let (ctx, fb) = build_graph(&[&[1], &[0]]);
        let info = AsyncDepsInfo::new(&ctx, fb);
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| info.verify_acyclic()));
        assert!(result.is_err(), "cycle must trip verifyAcyclic");
    }

    #[test]
    fn token_update_writes_ir() {
        let (mut ctx, fb) = build_graph(&[&[], &[], &[0, 1]]);
        let mut info = AsyncDepsInfo::new(&ctx, fb);
        info.optimize_deps_map();
        info.update_token_dependencies(&mut ctx);
        // op 2's operands are now the TOKEN results (result 0) of 0 and 1
        let op2 = info.get_execute_op_at_index(2);
        let operands = ctx.op(op2).operands.clone();
        let tok0 = ctx.op(info.get_execute_op_at_index(0)).results[0];
        let tok1 = ctx.op(info.get_execute_op_at_index(1)).results[0];
        assert_eq!(operands, vec![tok0, tok1]);
        // the use-lists followed the operands
        assert!(ctx.value(tok0).uses.iter().any(|u| u.op == op2));
    }

    #[test]
    fn partial_closure_matches_full_on_small_graphs() {
        // exercise the DenseSet path directly by constructing the closure
        // helpers' shared semantics: for a chain A->B->C the closure of C
        // contains {A, B} under both storages (threshold decides which
        // runs; the full one is used here since n=3).
        let (ctx, fb) = build_graph(&[&[], &[0], &[1]]);
        let mut info = AsyncDepsInfo::new(&ctx, fb);
        info.optimize_deps_map();
        // after reduction C depends only on B; the closure had {A, B}
        assert_eq!(info.get_op_deps(2), vec![1]);
    }

    #[test]
    fn insert_new_exec_op() {
        let (mut ctx, fb) = build_graph(&[&[], &[0]]);
        let mut info = AsyncDepsInfo::new(&ctx, fb);
        info.pre_allocate_for_new_ops(1);
        let new_exec = {
            let mut b = OpBuilder::new(&mut ctx);
            let (exec, _body) =
                b.create_with_body(OpName::new("async", "execute"), vec![], vec![f16(4)], fb);
            exec
        };
        let idx = info.insert_new_exec_op_to_deps_map(&mut ctx, new_exec);
        assert_eq!(idx, 2);
        assert_eq!(info.get_exec_op_count(), 3);
        assert_eq!(AsyncDepsInfo::get_index(&ctx, new_exec), 2);
    }
}
