//! The MLIR-shaped IR substrate (wave 3, 1:1 translation target).
//!
//! DECISION (docs/vpux-translation.md §3): vpux_compiler is built ON MLIR —
//! dialects via tablegen (.td), pattern rewrites, a pass manager. We do NOT
//! translate LLVM/MLIR. Instead this module mirrors, in hand-written Rust,
//! the ~6 MLIR core structures the compiler actually relies on:
//!
//!   mlir::Operation / Region / Block / Value / Type / Attribute
//!     (llvm-project mlir/include/mlir/IR/{Operation,Region,Block,Value,
//!      Type,Attributes}.h — shape, not translation)
//!
//! Unlike the wave-0 scaffold (owning tree), the substrate is an ARENA:
//! `IrContext` owns flat `Vec`s of ops/blocks/regions/values and every edge
//! is an index (`OpId`/`BlockId`/`RegionId`/`ValueId`). This is what the
//! reference's pointer-based analyses (async_deps_info, barrier_info, the
//! schedulers — all holding `mlir::Operation*` / `mlir::Value` across
//! mutations) translate onto, and it gives O(1) def-use chains: MLIR's
//! stable use-lists are observable in output bytes (plan §3), so uses are
//! kept ORDERED — new uses are pushed to the FRONT of the value's use list,
//! matching mlir::OpOperand's head insertion (Operation.cpp useEmpty /
//! addUse).
//!
//! The vpux dialects' OPS are translated from their tablegen definitions
//! (`npu_compiler/src/vpux_compiler/tblgen/vpux/**.td`) into the
//! [`DialectRegistry`] (registry.rs), each entry citing BOTH the .td def and
//! the semantic .cpp.

use std::collections::BTreeMap;
use std::fmt;

pub mod ie_ops_generated;
pub mod opsrest_generated;
pub mod registry;
pub mod rewriter;
pub mod types;

pub use ie_ops_generated::IE_SUPPLY_COUNT;
pub use registry::{DialectRegistry, OpDefinition, OpKind, VPUX_DIALECTS};
pub use types::{
    Bit, Byte, Dim, DimsOrder, ElemType, MemDim, MemShape, MemoryKind, NdType, Shape, Strides,
    DYNAMIC_DIM, MAX_NUM_DIMS,
};

/// mlir::OperationName — a dialect-qualified op name ("IE.convolution",
/// "async.execute", "func.func").
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct OpName {
    pub dialect: String,
    pub op: String,
}

impl OpName {
    pub fn new(dialect: &str, op: &str) -> OpName {
        OpName {
            dialect: dialect.to_string(),
            op: op.to_string(),
        }
    }
}

impl fmt::Display for OpName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.dialect, self.op)
    }
}

/// Arena indices (mlir::Operation* / Block* / Region* / Value handles).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct OpId(pub u32);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct BlockId(pub u32);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct RegionId(pub u32);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct ValueId(pub u32);

/// One use of a value: operand slot `operand` of op `op`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Use {
    pub op: OpId,
    pub operand: usize,
}

/// Where a value is defined (mlir::Value is either a block argument or an
/// op result).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ValueDef {
    OpResult { op: OpId, index: usize },
    BlockArg { block: BlockId, index: usize },
}

pub struct ValueData {
    pub def: ValueDef,
    pub ty: NdType,
    /// MLIR use-list — ordered; new uses are added at the FRONT
    /// (mlir IR/Operation.cpp: OpOperand links itself as the list head).
    pub uses: Vec<Use>,
}

/// mlir::Operation — one op instance.
pub struct OpData {
    pub name: OpName,
    pub operands: Vec<ValueId>,
    pub results: Vec<ValueId>,
    /// Result types are carried by the ValueData of each result; kept here
    /// only for op construction.
    pub regions: Vec<RegionId>,
    /// Owning block (None for the still-unlinked op during construction).
    pub block: Option<BlockId>,
    /// Dictionary of named attributes. BTreeMap: deterministic iteration
    /// (MLIR's NamedAttrList preserves insertion order; our attribute
    /// writers sort, which is what the .mlir printer does for opaque dicts
    /// — the byte gate arbitrates the final form).
    pub attrs: BTreeMap<String, Attribute>,
    /// Trailing location — part of some emitted names, so it stays.
    pub loc: Option<String>,
}

/// mlir::Block — entry arguments + a list of ops.
pub struct BlockData {
    pub parent: RegionId,
    pub args: Vec<ValueId>,
    pub ops: Vec<OpId>,
}

/// mlir::Region — a CFG of blocks (the single-block case is the common one
/// for vpux function bodies and async.execute bodies).
pub struct RegionData {
    pub parent: Option<OpId>,
    pub blocks: Vec<BlockId>,
}

/// mlir::Attribute — the attribute storage. The vpux attribute classes
/// (VPU::PaddingAttr, VPUIP::TaskLocationAttr, ...) are translated from
/// their .td definitions in later waves; the primitive universe covers what
/// the core analyses read (IntegerAttr for async-deps-index, BoolAttr,
/// StringAttr for symbol names, ArrayAttr).
#[derive(Clone, PartialEq, Debug)]
pub enum Attribute {
    Unit,
    Bool(bool),
    /// IntegerAttr — APInt with a sign + bit width (width kept for print
    /// fidelity; values are stored widened).
    Int {
        value: i64,
        width: u32,
    },
    /// StringAttr / SymbolRefAttr (flat symbol form).
    Str(String),
    /// ArrayAttr of integers (parseIntArrayAttr<int64_t> consumers).
    IntArray(Vec<i64>),
    /// ArrayAttr of strings.
    StrArray(Vec<String>),
    /// FloatAttr (mlir::FloatAttr) — the f64 fields of the structured
    /// vpux attrs (PPEIntAttr's quant_scale / fp_prelu_alpha).
    Float(f64),
    /// ArrayAttr of FloatAttr (getFPArrayAttr consumers).
    FloatArray(Vec<f64>),
    /// mlir::ArrayAttr of heterogeneous attributes — the SwKernelRun
    /// `attrs` form (sw_utils.cpp:284: `mlir::ArrayAttr::get(ctx, args)`).
    Array(Vec<Attribute>),
    /// Raw const-content bytes (Const::ContentAttr's data window) — the
    /// payload the const-folding paths (isSplat, clamp checks) read.
    Bytes(Vec<u8>),
    /// Attributes not yet modeled by a typed form — carried without loss.
    Opaque(String),
}

impl Attribute {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Attribute::Int { value, .. } => Some(*value),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Attribute::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_int_array(&self) -> Option<&[i64]> {
        match self {
            Attribute::IntArray(v) => Some(v),
            _ => None,
        }
    }
}

/// mlir::MLIRContext + the module: the arena owns everything. The root op is
/// `builtin.module` (mlir::ModuleOp); a `func.func` op inside it carries the
/// network body the core analyses run on.
pub struct IrContext {
    pub ops: Vec<OpData>,
    pub blocks: Vec<BlockData>,
    pub regions: Vec<RegionData>,
    pub values: Vec<ValueData>,
    pub root_op: OpId,
    /// STAGE38-OPT (the compile-perf round): the canonicalizer folder's
    /// content-key memo — OpId -> the derived `content` hash
    /// (canonicalizer::content_attr_of). SOUND because a const.Declare's
    /// `content` attr is IMMUTABLE after creation (audited: every
    /// set_attr("content")/attrs-clone site in src/vpux stamps a NEWLY
    /// created op; no path rewrites an existing const's content), and
    /// OpIds are append-only per context. The memo changes no value —
    /// it caches the exact fnv1a output the caller would recompute —
    /// so the folder/CSE key partitions are bit-identical (the five
    // corpus byte gates are the proof).
    // DSGOLDEN RECONCILE: additive field, no existing construction
    // sites outside Default.
    pub(crate) content_key_memo: std::collections::HashMap<OpId, Attribute>,
}

impl Default for IrContext {
    fn default() -> Self {
        let mut ctx = IrContext {
            ops: Vec::new(),
            blocks: Vec::new(),
            regions: Vec::new(),
            values: Vec::new(),
            root_op: OpId(0),
            content_key_memo: std::collections::HashMap::new(),
        };
        ctx.root_op = ctx.create_op(OpName::new("builtin", "module"), vec![], vec![]);
        let region = ctx.create_region(Some(ctx.root_op));
        ctx.ops[ctx.root_op.0 as usize].regions.push(region);
        let block = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(block);
        ctx
    }
}

impl IrContext {
    pub(crate) fn create_op(
        &mut self,
        name: OpName,
        operands: Vec<ValueId>,
        result_types: Vec<NdType>,
    ) -> OpId {
        let id = OpId(self.ops.len() as u32);
        let uses: Vec<_> = operands
            .iter()
            .enumerate()
            .map(|(i, &v)| Use { op: id, operand: i })
            .collect();
        self.ops.push(OpData {
            name,
            operands,
            results: Vec::with_capacity(result_types.len()),
            regions: Vec::new(),
            block: None,
            attrs: BTreeMap::new(),
            loc: None,
        });
        // create the result values, wiring use-lists for the operands
        for (i, u) in uses.into_iter().enumerate() {
            let v = self.ops[id.0 as usize].operands[i];
            // head insertion — see the module doc
            self.values[v.0 as usize].uses.insert(0, u);
        }
        for (i, ty) in result_types.into_iter().enumerate() {
            let vid = ValueId(self.values.len() as u32);
            self.values.push(ValueData {
                def: ValueDef::OpResult { op: id, index: i },
                ty,
                uses: Vec::new(),
            });
            self.ops[id.0 as usize].results.push(vid);
        }
        id
    }

    pub(crate) fn create_region(&mut self, parent: Option<OpId>) -> RegionId {
        let id = RegionId(self.regions.len() as u32);
        self.regions.push(RegionData {
            parent,
            blocks: Vec::new(),
        });
        id
    }

    pub(crate) fn create_block(&mut self, parent: RegionId) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BlockData {
            parent,
            args: Vec::new(),
            ops: Vec::new(),
        });
        id
    }

    /// Append a block argument (mlir::Block::addArgument).
    pub fn add_block_arg(&mut self, block: BlockId, ty: NdType) -> ValueId {
        let vid = ValueId(self.values.len() as u32);
        let index = self.blocks[block.0 as usize].args.len();
        self.values.push(ValueData {
            def: ValueDef::BlockArg { block, index },
            ty,
            uses: Vec::new(),
        });
        self.blocks[block.0 as usize].args.push(vid);
        vid
    }

    pub fn op(&self, id: OpId) -> &OpData {
        &self.ops[id.0 as usize]
    }

    pub fn op_mut(&mut self, id: OpId) -> &mut OpData {
        &mut self.ops[id.0 as usize]
    }

    pub fn block(&self, id: BlockId) -> &BlockData {
        &self.blocks[id.0 as usize]
    }

    pub fn region(&self, id: RegionId) -> &RegionData {
        &self.regions[id.0 as usize]
    }

    pub fn value(&self, id: ValueId) -> &ValueData {
        &self.values[id.0 as usize]
    }

    pub fn value_type(&self, id: ValueId) -> &NdType {
        &self.values[id.0 as usize].ty
    }

    /// mlir::Value::getDefiningOp.
    pub fn defining_op(&self, v: ValueId) -> Option<OpId> {
        match self.values[v.0 as usize].def {
            ValueDef::OpResult { op, .. } => Some(op),
            ValueDef::BlockArg { .. } => None,
        }
    }

    /// mlir::Value::getUsers — the ops using this value, in use-list order.
    pub fn users(&self, v: ValueId) -> Vec<OpId> {
        let mut seen = Vec::new();
        for u in &self.values[v.0 as usize].uses {
            if !seen.contains(&u.op) {
                seen.push(u.op);
            }
        }
        seen
    }

    /// mlir::Value::getParentBlock / getParentRegion.
    pub fn parent_block_of_value(&self, v: ValueId) -> Option<BlockId> {
        match self.values[v.0 as usize].def {
            ValueDef::OpResult { op, .. } => self.ops[op.0 as usize].block,
            ValueDef::BlockArg { block, .. } => Some(block),
        }
    }

    /// mlir::Operation::getParentOfType<T> — walk the block/region parent
    /// chain looking for an op with the given name.
    pub fn parent_of_type(&self, mut op: OpId, dialect: &str, name: &str) -> Option<OpId> {
        loop {
            let block = self.ops[op.0 as usize].block?;
            let region = self.blocks[block.0 as usize].parent;
            let parent_op = self.regions[region.0 as usize].parent?;
            if self.ops[parent_op.0 as usize].name.dialect == dialect
                && self.ops[parent_op.0 as usize].name.op == name
            {
                return Some(parent_op);
            }
            op = parent_op;
        }
    }

    /// mlir::Region::findAncestorOpInRegion — the deepest ancestor of `op`
    /// that lives DIRECTLY in `region` (region itself or its sub-regions).
    pub fn find_ancestor_op_in_region(&self, op: OpId, region: RegionId) -> Option<OpId> {
        let mut cur = op;
        loop {
            let block = self.ops[cur.0 as usize].block?;
            if self.blocks[block.0 as usize].parent == region {
                return Some(cur);
            }
            cur = self.regions[self.blocks[block.0 as usize].parent.0 as usize].parent?;
        }
    }

    /// mlir::Operation::setAttr / getAttr — dictionary access.
    pub fn set_attr(&mut self, op: OpId, name: &str, attr: Attribute) {
        self.ops[op.0 as usize].attrs.insert(name.to_string(), attr);
    }

    pub fn get_attr(&self, op: OpId, name: &str) -> Option<&Attribute> {
        self.ops[op.0 as usize].attrs.get(name)
    }

    /// mlir::Operation::removeAttr — the discardable-attr removal
    /// (e.g. IE::clearPreciseScalesZeroPoints drops the FQ's
    /// vpux.fq_precise_* attrs so later readers recompute).
    pub fn remove_attr(&mut self, op: OpId, name: &str) {
        self.ops[op.0 as usize].attrs.remove(name);
    }

    /// mlir::Operation::walk (pre-order): all ops in `block` and their
    /// nested regions, in program order.
    pub fn walk_block(&self, block: BlockId) -> Vec<OpId> {
        let mut out = Vec::new();
        for &op in &self.blocks[block.0 as usize].ops {
            out.push(op);
            for &r in &self.ops[op.0 as usize].regions {
                for &b in &self.regions[r.0 as usize].blocks {
                    out.extend(self.walk_block(b));
                }
            }
        }
        out
    }

    /// The `builtin.module` body block.
    pub fn module_block(&self) -> BlockId {
        self.regions[self.ops[self.root_op.0 as usize].regions[0].0 as usize].blocks[0]
    }

    /// func.getOps<T> — ops with the given name directly in a block.
    pub fn get_ops_by_name(&self, block: BlockId, dialect: &str, name: &str) -> Vec<OpId> {
        self.blocks[block.0 as usize]
            .ops
            .iter()
            .copied()
            .filter(|&o| {
                let od = &self.ops[o.0 as usize];
                od.name.dialect == dialect && od.name.op == name
            })
            .collect()
    }

    /// mlir::Value::replaceAllUsesWith. Use-list order preservation: the
    /// old uses (in order) are rewritten and PREPENDED to the new value's
    /// use list, mirroring MLIR's splice-onto-front behavior
    /// (IR/Operation.cpp Value::replaceAllUsesWith -> dropUse/addUse).
    pub fn replace_all_uses_with(&mut self, from: ValueId, to: ValueId) {
        let old_uses = std::mem::take(&mut self.values[from.0 as usize].uses);
        for u in &old_uses {
            self.ops[u.op.0 as usize].operands[u.operand] = to;
        }
        let mut new_uses: Vec<Use> = old_uses;
        new_uses.extend(self.values[to.0 as usize].uses.iter().copied());
        self.values[to.0 as usize].uses = new_uses;
    }

    /// mlir OpOperand::set — assign one operand WITH the use-list
    /// update (the direct `operands[i] =` field write bypasses the use
    /// lists and corrupts every later RAUW/users query).
    pub fn set_operand(&mut self, op: OpId, index: usize, v: ValueId) {
        let old = self.ops[op.0 as usize].operands[index];
        self.values[old.0 as usize]
            .uses
            .retain(|u| !(u.op == op && u.operand == index));
        self.ops[op.0 as usize].operands[index] = v;
        self.values[v.0 as usize]
            .uses
            .push(Use { op, operand: index });
    }

    /// mlir::Operation::erase — remove from its block and drop uses.
    /// (Nested regions are erased wholesale; results must be unused.)
    pub fn erase_op(&mut self, op: OpId) {
        let operands = self.ops[op.0 as usize].operands.clone();
        for v in operands {
            self.values[v.0 as usize].uses.retain(|u| u.op != op);
        }
        let regions: Vec<_> = self.ops[op.0 as usize].regions.clone();
        for r in regions {
            self.erase_region(r);
        }
        if let Some(block) = self.ops[op.0 as usize].block.take() {
            self.blocks[block.0 as usize].ops.retain(|&o| o != op);
        }
        // MEMORY HYGIENE (the stage41-ds5 mile-5 walk bound): a detached
        // op is unreachable (liveness = block.is_some(), op_is_live) and
        // its OpId is never reused — tombstone it (name/operands/
        // results/attrs dropped; the const byte windows are the
        // multi-MB half of a long pipeline's arena — without this every
        // folded/replaced const leaks its window for the whole compile;
        // the decompression chain's 2968 per-group slice consts pushed
        // the walk past its 8-GB bound). Walk snapshots that still hold
        // the OpId see the empty name and skip.
        // drop ONLY the attribute payload (the multi-MB const byte
        // windows — the walk's 8-GB bound); the name/operands/results
        // stay for the stale readers the gqa blob gate proved
        // load-bearing (a detached op's operand/result reads still
        // resolve — see the mile-5 (3) post-mortem in the docs)
        self.ops[op.0 as usize].attrs = Default::default();
    }

    fn erase_region(&mut self, region: RegionId) {
        let blocks = std::mem::take(&mut self.regions[region.0 as usize].blocks);
        for b in blocks {
            let ops = std::mem::take(&mut self.blocks[b.0 as usize].ops);
            for o in ops {
                self.erase_op(o);
            }
        }
    }

    /// mlir::Operation::moveBefore/moveAfter is expressed by the rewriter;
    /// the raw splice used by async.execute insertion:
    /// insert `op` into `block` at the end.
    pub fn append_to_block(&mut self, op: OpId, block: BlockId) {
        self.ops[op.0 as usize].block = Some(block);
        self.blocks[block.0 as usize].ops.push(op);
    }

    /// mlir::async::ExecuteOp::getBody — the single body block of the
    /// async.execute region (async dialect ops.td: the body region has
    /// exactly one block).
    pub fn exec_body_block(&self, exec: OpId) -> BlockId {
        let region = self.ops[exec.0 as usize].regions[0];
        self.regions[region.0 as usize].blocks[0]
    }

    /// mlir::PatternRewriter::replaceOpUsesWithinBlock — rewrite the uses
    /// of `from` whose owner op lives in `block` to `to` (per-result
    /// pairing). Uses outside the block are left alone; the moved uses are
    /// spliced onto the FRONT of `to`'s use list in old order (the
    /// replaceAllUsesWith convention above).
    pub fn replace_uses_within_block(&mut self, from: ValueId, to: ValueId, block: BlockId) {
        let kept: Vec<Use> = self.values[from.0 as usize]
            .uses
            .iter()
            .copied()
            .filter(|u| {
                self.ops[u.op.0 as usize]
                    .block
                    .map(|b| b != block)
                    .unwrap_or(true)
            })
            .collect();
        let moved: Vec<Use> = self.values[from.0 as usize]
            .uses
            .iter()
            .copied()
            .filter(|u| {
                self.ops[u.op.0 as usize]
                    .block
                    .map(|b| b == block)
                    .unwrap_or(false)
            })
            .collect();
        for u in &moved {
            self.ops[u.op.0 as usize].operands[u.operand] = to;
        }
        let mut new_uses = moved;
        new_uses.extend(self.values[to.0 as usize].uses.iter().copied());
        self.values[to.0 as usize].uses = new_uses;
        self.values[from.0 as usize].uses = kept;
    }

    /// mlir::Operation::moveBefore(Operation*) — move `op` to just before
    /// `anchor` (both must be in blocks; cross-block moves allowed, the
    /// async passes use it within the func block).
    pub fn move_before(&mut self, op: OpId, anchor: OpId) {
        if op == anchor {
            return; // self-move is a no-op
        }
        let src_block = self.ops[op.0 as usize].block.expect("op in block");
        if let Some(b) = self.ops[op.0 as usize].block {
            self.blocks[b.0 as usize].ops.retain(|&o| o != op);
        }
        let dst_block = self.ops[anchor.0 as usize].block.expect("anchor in block");
        let p = self.blocks[dst_block.0 as usize]
            .ops
            .iter()
            .position(|&o| o == anchor)
            .expect("anchor in its block");
        self.ops[op.0 as usize].block = Some(dst_block);
        self.blocks[dst_block.0 as usize].ops.insert(p, op);
        let _ = src_block;
    }

    /// mlir::Operation::moveAfter(Operation*) — move `op` to just after
    /// `anchor` (the prefetch reorder's placement primitive).
    pub fn move_after(&mut self, op: OpId, anchor: OpId) {
        if op == anchor {
            return; // self-move is a no-op
        }
        let src_block = self.ops[op.0 as usize].block.expect("op in block");
        if let Some(b) = self.ops[op.0 as usize].block {
            self.blocks[b.0 as usize].ops.retain(|&o| o != op);
        }
        let dst_block = self.ops[anchor.0 as usize].block.expect("anchor in block");
        let p = self.blocks[dst_block.0 as usize]
            .ops
            .iter()
            .position(|&o| o == anchor)
            .expect("anchor in its block");
        self.ops[op.0 as usize].block = Some(dst_block);
        self.blocks[dst_block.0 as usize].ops.insert(p + 1, op);
        let _ = src_block;
    }

    /// The position (index) of `op` in its block — the arena form of
    /// mlir::Operation::isBeforeInBlock comparisons.
    pub fn op_index_in_block(&self, op: OpId) -> usize {
        let b = self.ops[op.0 as usize].block.expect("op in block");
        self.blocks[b.0 as usize]
            .ops
            .iter()
            .position(|&o| o == op)
            .expect("op in its block")
    }
}

/// The construction API (mlir::OpBuilder shape): typed helpers that create
/// ops with the arena wiring, so the frontend (wave 2+) and the analysis
/// test builders construct graphs the same way the reference builders do.
pub struct OpBuilder<'c> {
    ctx: &'c mut IrContext,
}

impl<'c> OpBuilder<'c> {
    pub fn new(ctx: &'c mut IrContext) -> OpBuilder<'c> {
        OpBuilder { ctx }
    }

    pub fn ctx(&mut self) -> &mut IrContext {
        self.ctx
    }

    /// OpBuilder::create<OpTy> at the end of `block`.
    pub fn create(
        &mut self,
        name: OpName,
        operands: Vec<ValueId>,
        result_types: Vec<NdType>,
        block: BlockId,
    ) -> OpId {
        let op = self.ctx.create_op(name, operands, result_types);
        self.ctx.append_to_block(op, block);
        op
    }

    /// Create + add a region with one empty block (async.execute shape).
    /// Returns (op, bodyBlock).
    pub fn create_with_body(
        &mut self,
        name: OpName,
        operands: Vec<ValueId>,
        result_types: Vec<NdType>,
        block: BlockId,
    ) -> (OpId, BlockId) {
        let op = self.ctx.create_op(name, operands, result_types);
        self.ctx.append_to_block(op, block);
        let region = self.ctx.create_region(Some(op));
        self.ctx.op_mut(op).regions.push(region);
        let body = self.ctx.create_block(region);
        self.ctx.regions[region.0 as usize].blocks.push(body);
        (op, body)
    }
}

/// An insertion point (mlir OpBuilder::InsertPoint) — where
/// rewriter-created ops land relative to existing IR.
#[derive(Clone, Copy)]
pub enum InsertPos {
    Before(OpId),
    After(OpId),
    BlockStart(BlockId),
    BlockEnd(BlockId),
}

/// Create an op at `pos` — the raw builder primitive the pattern
/// rewriters share (mlir OpBuilder::create at a saved insertion point).
pub fn create_op_at(
    ctx: &mut IrContext,
    name: OpName,
    operands: Vec<ValueId>,
    result_types: Vec<NdType>,
    loc: Option<String>,
    pos: InsertPos,
) -> OpId {
    let op = ctx.create_op(name, operands, result_types);
    if let Some(l) = loc {
        ctx.op_mut(op).loc = Some(l);
    }
    match pos {
        InsertPos::Before(anchor) => {
            let block = ctx.op(anchor).block.expect("anchor in block");
            let p = ctx
                .block(block)
                .ops
                .iter()
                .position(|&o| o == anchor)
                .unwrap();
            ctx.append_to_block(op, block);
            let ops = &mut ctx.blocks[block.0 as usize].ops;
            let appended = ops.len() - 1;
            ops.insert(p, op);
            ops.remove(appended + 1);
        }
        InsertPos::After(anchor) => {
            let block = ctx.op(anchor).block.expect("anchor in block");
            let p = ctx
                .block(block)
                .ops
                .iter()
                .position(|&o| o == anchor)
                .unwrap();
            ctx.append_to_block(op, block);
            let ops = &mut ctx.blocks[block.0 as usize].ops;
            let appended = ops.len() - 1;
            ops.insert(p + 1, op);
            ops.remove(appended + 1);
        }
        InsertPos::BlockStart(block) => {
            ctx.append_to_block(op, block);
            let ops = &mut ctx.blocks[block.0 as usize].ops;
            let last = ops.len() - 1;
            let o = ops.remove(last);
            ops.insert(0, o);
        }
        InsertPos::BlockEnd(block) => {
            ctx.append_to_block(op, block);
        }
    }
    op
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_1d(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    #[test]
    fn arena_def_use() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (a, c, user) = {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb);
            let c = b.create(OpName::new("IE", "multiply"), vec![], vec![f16_1d(4)], mb);
            let ra = b.ctx().op(a).results[0];
            let rc = b.ctx().op(c).results[0];
            let user = b.create(OpName::new("IE", "add"), vec![ra, rc], vec![f16_1d(4)], mb);
            (a, c, user)
        };
        let ra = ctx.op(a).results[0];
        // use-lists: ra's front use is the new add
        assert_eq!(ctx.value(ra).uses[0].op, user);
        assert_eq!(ctx.defining_op(ra), Some(a));
        assert_eq!(ctx.users(ra), vec![user]);
        assert_eq!(
            ctx.parent_of_type(user, "builtin", "module"),
            Some(ctx.root_op)
        );
    }

    #[test]
    fn replace_all_uses() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (a, c, u1, u2) = {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb);
            let c = b.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb);
            let ra = b.ctx().op(a).results[0];
            let u1 = b.create(OpName::new("IE", "relu"), vec![ra], vec![f16_1d(4)], mb);
            let u2 = b.create(OpName::new("IE", "relu"), vec![ra], vec![f16_1d(4)], mb);
            (a, c, u1, u2)
        };
        let ra = ctx.op(a).results[0];
        let rc = ctx.op(c).results[0];

        ctx.replace_all_uses_with(ra, rc);
        assert!(ctx.value(ra).uses.is_empty());
        assert_eq!(ctx.op(u1).operands, vec![rc]);
        assert_eq!(ctx.op(u2).operands, vec![rc]);
        // the moved uses are at the FRONT of rc's list, in old order
        let uses: Vec<OpId> = ctx.value(rc).uses.iter().map(|u| u.op).collect();
        assert_eq!(uses, vec![u2, u1]);
    }

    #[test]
    fn attr_and_walk() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let exec = {
            let mut b = OpBuilder::new(&mut ctx);
            let (exec, _body) =
                b.create_with_body(OpName::new("async", "execute"), vec![], vec![], mb);
            exec
        };
        let body = ctx.exec_body_block(exec);
        {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(OpName::new("VPUIP", "NCEClusterTask"), vec![], vec![], body);
        }
        ctx.set_attr(
            exec,
            "async-deps-index",
            Attribute::Int {
                value: 7,
                width: 64,
            },
        );
        assert_eq!(
            ctx.get_attr(exec, "async-deps-index").unwrap().as_int(),
            Some(7)
        );

        let walked = ctx.walk_block(mb);
        // pre-order walk descends into the async.execute body region
        assert_eq!(walked.len(), 2);
        assert_eq!(walked[0], exec);
        let body_ops = ctx.walk_block(ctx.exec_body_block(exec));
        assert_eq!(body_ops.len(), 1);
        assert_eq!(
            ctx.find_ancestor_op_in_region(body_ops[0], ctx.op(exec).regions[0]),
            Some(body_ops[0])
        );
        // ancestor search from a non-contained op fails
        assert_eq!(
            ctx.find_ancestor_op_in_region(exec, ctx.op(exec).regions[0]),
            None
        );
    }

    #[test]
    fn erase_op_drops_uses() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (a, u) = {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb);
            let ra = b.ctx().op(a).results[0];
            let u = b.create(OpName::new("IE", "relu"), vec![ra], vec![f16_1d(4)], mb);
            (a, u)
        };
        let ra = ctx.op(a).results[0];
        ctx.erase_op(u);
        assert!(ctx.value(ra).uses.is_empty());
        assert_eq!(ctx.block(mb).ops, vec![a]);
    }
}
