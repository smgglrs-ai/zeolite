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
    /// MILE-46 lever 3 (the arena free-list): the CREATION ordinal —
    /// monotone across every op ever created, never reused. OpId slot
    /// recycling makes `OpId.0` order diverge from creation order; the
    /// two determinism shims that sort live ops by id (the `value_users`
    /// helpers) sort by `serial` instead, which is identical to id
    /// order on an append-only arena and stays creation-ordered under
    /// recycling.
    pub serial: u64,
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
    /// ArrayAttr of FloatAttr (getFPArrayAttr consumers) — ALSO the
    /// F64ArrayAttr form the lit parser produces for bare float lists
    /// (Interpolate's scales_attr; the lit print normalizes the
    /// element spellings through the mlir float printer).
    FloatArray(Vec<f64>),
    /// mlir::ArrayAttr of heterogeneous attributes — the SwKernelRun
    /// `attrs` form (sw_utils.cpp:284: `mlir::ArrayAttr::get(ctx, args)`).
    Array(Vec<Attribute>),
    /// Raw const-content bytes (Const::ContentAttr's data window) — the
    /// payload the const-folding paths (isSplat, clamp checks) read.
    /// MILE-46 (memory): Arc-backed — the const population is cloned
    /// through the tiling/unroll/canonicalizer members (the K-split
    /// weight tiles alone re-clone every base window); a Vec here
    /// duplicated the multi-GB payload per clone. Clone now shares.
    Bytes(std::sync::Arc<[u8]>),
    /// MILE-46 round 3 (memory, lever 5): the LAZY CONTIGUOUS WINDOW —
    /// a const fold product's payload as (base Arc, byte range) instead
    /// of a materialized copy. The reference's ContentAttr keeps the
    /// SubView transform chain SYMBOLIC (const/attributes/content.cpp:
    /// `transform().subview(...)` appends; bytes materialize once at
    /// the consumer) — this is the substrate's split of the same seam.
    /// A Window is ONLY ever produced where the fold's product bytes
    /// are a CONTIGUOUS range of the base's (the outer-slice/K-split
    /// tile class — the DHW-54 quant-matching Slice folds); strided/
    /// splat/gather products keep materializing `Bytes`. Reads BORROW
    /// the range from the base (zero copy); owned reads materialize the
    /// range once. Byte-neutrality: the range is exactly the slice the
    /// fold would have copied — every consumer sees identical bytes.
    Window {
        base: std::sync::Arc<[u8]>,
        start: usize,
        len: usize,
    },
    /// Attributes not yet modeled by a typed form — carried without loss.
    Opaque(String),
}

impl Attribute {
    /// MILE-46 round 3: the byte view of a `Bytes`/`Window` attr —
    /// `Bytes` lends its Arc, a `Window` lends its RANGE of the base
    /// (zero copy on both). The accessor every const-payload read goes
    /// through; `None` for every non-byte attr (the pre-Window
    /// `Attribute::Bytes` match arm, exactly).
    pub fn as_byte_slice(&self) -> Option<&[u8]> {
        match self {
            Attribute::Bytes(b) => Some(&b[..]),
            Attribute::Window { base, start, len } => Some(&base[*start..*start + *len]),
            _ => None,
        }
    }

    /// The owned form — `Bytes` clones the Arc (shared), a `Window`
    /// materializes its range ONCE (the consumer-owned copy the fold
    /// no longer pays at production time).
    pub fn as_byte_arc(&self) -> Option<std::sync::Arc<[u8]>> {
        match self {
            Attribute::Bytes(b) => Some(b.clone()),
            Attribute::Window { base, start, len } => {
                Some(base[*start..*start + *len].to_vec().into())
            }
            _ => None,
        }
    }

    /// The payload length in bytes (either form).
    pub fn byte_len(&self) -> Option<usize> {
        match self {
            Attribute::Bytes(b) => Some(b.len()),
            Attribute::Window { len, .. } => Some(*len),
            _ => None,
        }
    }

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
    /// MILE-46 LEVER 3 — THE ARENA FREE-LIST (erased-op recycling).
    /// `erase_op` pushes tombstoned slots here; `create_op` pops them
    /// for the next op. RECYCLING IS FENCED (see `recycle_epoch`): a
    /// slot pushed at epoch E is only handed out once the epoch has
    /// ADVANCED past E — the walk runner bumps the fence between
    /// members. Within a member the arena behaves exactly append-only,
    /// which is what every pattern driver's snapshot discipline
    /// (collect-then-apply with the lazy `block.is_none()` skip)
    /// requires: a slot reused mid-member would alias a dead op still
    /// sitting in an in-flight snapshot, and the driver would apply
    /// patterns to the NEW op at the stale entry — a rewrite the
    /// append-only semantics (and the pinned goldens) never perform.
    /// Between members no pass-local state survives, so reuse there is
    /// invisible by construction. THE PUSH INVARIANT: an op slot (and
    /// its result value slots) is pushed ONLY when every result's
    /// use-list is empty — the mlir eraseOp discipline (an op is
    /// erasable when its results have no uses), which also keeps the
    /// recycled slots free of stale use entries; ops whose results
    /// still carry (possibly stale) uses stay corpses for `compact()`.
    /// `op_free_mask` guards the double-erase hazard (a second
    /// `erase_op` on the same tombstone must not push the slot twice —
    /// two live ops on one slot is unrecoverable corruption).
    /// ZEOLITE_NO_FREELIST=1 disables both directions (the bisect).
    pub(crate) op_free: Vec<(u32, u64)>,
    pub(crate) value_free: Vec<(u32, u64)>,
    pub(crate) op_free_mask: Vec<bool>,
    /// The recycling fence epoch — bumped by the walk runner between
    /// members (`recycle_fence`); pushes record it, pops require
    /// `push_epoch < recycle_epoch`.
    pub(crate) recycle_epoch: u64,
    /// The creation ordinal source for `OpData::serial`.
    pub(crate) create_serial: u64,
    /// STAGE51-MEM3 (phase 2, the giant-key fix): the NdType INTERN
    /// POOL — one insertion-ordered slot per DISTINCT type (equality
    /// by NdType's own PartialEq, the same equality the CSE type gate
    /// uses). `type_token` is INJECTIVE on distinct NdType values by
    /// construction (a value is only pushed when no equal value is
    /// present), so embedding the token in a derived content_attr key
    /// preserves the key's equality partition EXACTLY where the old
    /// form embedded the full `{ty:?}` Debug string — the LLM walk's
    /// ~14 GB unexplained mass was those Debug strings (per-axis
    /// quant types Debug at ~200 KB; each fold's key embeds its
    /// parent's whole key, compounding to ~1 MB × 7.4k keys =
    /// 7.3 GB persistent + up to 11 GB of in-fold clones — the
    /// phase-1 allocation table's #1 and #2 classes).
    pub(crate) type_intern: Vec<NdType>,
    /// Observability (the walk's stderr free-list line).
    pub(crate) free_recycled_ops: usize,
    pub(crate) free_recycled_values: usize,
    pub(crate) free_skipped_used_results: usize,
    pub(crate) no_freelist: bool,
}

/// MILE-46 lever 3: the free-list counters for the walk's stderr line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FreeListStats {
    pub recycled_ops: usize,
    pub recycled_values: usize,
    pub skipped_used_results: usize,
    pub pending_ops: usize,
    pub pending_values: usize,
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
            op_free: Vec::new(),
            value_free: Vec::new(),
            op_free_mask: Vec::new(),
            recycle_epoch: 0,
            create_serial: 0,
            type_intern: Vec::new(),
            free_recycled_ops: 0,
            free_recycled_values: 0,
            free_skipped_used_results: 0,
            no_freelist: std::env::var("ZEOLITE_NO_FREELIST").is_ok(),
        };
        ctx.root_op = ctx.create_op(OpName::new("builtin", "module"), vec![], vec![]);
        let region = ctx.create_region(Some(ctx.root_op));
        ctx.ops[ctx.root_op.0 as usize].regions.push(region);
        let block = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(block);
        ctx
    }
}

/// MILE-19: the `IrContext::compact` report — the before/after arena
/// occupancies and the stale-use count (a clean walk drops ZERO uses
/// of alive values; the byte-neutrality gate pins it).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactionStats {
    pub ops_before: usize,
    pub ops_after: usize,
    pub values_before: usize,
    pub values_after: usize,
    pub blocks_before: usize,
    pub blocks_after: usize,
    pub regions_before: usize,
    pub regions_after: usize,
    pub stale_uses_dropped: usize,
    /// the first live-op-reads-dead-value site (a rewrite bug — the
    /// u32::MAX sentinel it would produce panics far from its cause;
    /// None on a clean walk)
    pub dangling_operand: Option<String>,
}

impl IrContext {
    /// STAGE51-MEM3 (phase 2): the injective intern token for an NdType
    /// (see `type_intern`). Linear scan — the distinct-type population
    /// is a few thousand; equality is NdType's own PartialEq.
    pub(crate) fn type_token(&mut self, ty: &NdType) -> usize {
        if let Some(i) = self.type_intern.iter().position(|t| t == ty) {
            return i;
        }
        self.type_intern.push(ty.clone());
        self.type_intern.len() - 1
    }

    pub(crate) fn create_op(
        &mut self,
        name: OpName,
        operands: Vec<ValueId>,
        result_types: Vec<NdType>,
    ) -> OpId {
        // LEVER 3: the creation ordinal (monotone, never recycled) and
        // the slot acquisition (fresh append, or a fenced free-list pop
        // that recycles a tombstoned slot from an EARLIER epoch).
        self.create_serial += 1;
        let serial = self.create_serial;
        let id = self.acquire_op_slot();
        let uses: Vec<_> = operands
            .iter()
            .enumerate()
            .map(|(i, &_v)| Use { op: id, operand: i })
            .collect();
        let od = OpData {
            name,
            operands,
            results: Vec::with_capacity(result_types.len()),
            serial,
            regions: Vec::new(),
            block: None,
            attrs: BTreeMap::new(),
            loc: None,
        };
        if id.0 as usize == self.ops.len() {
            self.ops.push(od);
            self.op_free_mask.push(false);
        } else {
            self.ops[id.0 as usize] = od;
        }
        // create the result values, wiring use-lists for the operands
        for (i, u) in uses.into_iter().enumerate() {
            let v = self.ops[id.0 as usize].operands[i];
            // head insertion — see the module doc
            self.values[v.0 as usize].uses.insert(0, u);
        }
        for (i, ty) in result_types.into_iter().enumerate() {
            let vid = self.acquire_value_slot();
            let vd = ValueData {
                def: ValueDef::OpResult { op: id, index: i },
                ty,
                uses: Vec::new(),
            };
            if vid.0 as usize == self.values.len() {
                self.values.push(vd);
            } else {
                self.values[vid.0 as usize] = vd;
            }
            self.ops[id.0 as usize].results.push(vid);
        }
        id
    }

    /// LEVER 3: pick the OpData slot for the next op — the arena tail
    /// (fresh append) or, when the free list's TAIL entry was pushed at
    /// an earlier epoch (the fence), that recycled slot. The tail-only
    /// pop keeps eligibility checking O(1): pushes record nondecreasing
    /// epochs, so the first earlier-epoch entry from the end is the
    /// last poppable one and everything above it is this-member churn
    /// that must stay unrecycled.
    fn acquire_op_slot(&mut self) -> OpId {
        if !self.no_freelist {
            let eligible = matches!(
                self.op_free.last(),
                Some(&(_, e)) if e < self.recycle_epoch
            );
            if eligible {
                let (slot, _) = *self.op_free.last().unwrap();
                let idx = slot as usize;
                if self.op_free_mask.get(idx).copied().unwrap_or(false)
                    && self.ops[idx].block.is_none()
                {
                    self.op_free.pop();
                    self.op_free_mask[idx] = false;
                    self.free_recycled_ops += 1;
                    return OpId(slot);
                }
            }
        }
        OpId(self.ops.len() as u32)
    }

    /// LEVER 3: the ValueData slot twin of `acquire_op_slot`, with the
    /// belt-and-braces use-list re-check at pop time (the push required
    /// an empty use-list; if anything re-referenced the corpse value
    /// since — a class no current path exercises — the slot stays
    /// dead rather than corrupting the new value's bookkeeping).
    fn acquire_value_slot(&mut self) -> ValueId {
        if !self.no_freelist {
            let eligible = matches!(
                self.value_free.last(),
                Some(&(_, e)) if e < self.recycle_epoch
            );
            if eligible {
                let (slot, _) = *self.value_free.last().unwrap();
                let idx = slot as usize;
                if self.values[idx].uses.is_empty() {
                    self.value_free.pop();
                    self.free_recycled_values += 1;
                    return ValueId(slot);
                }
            }
        }
        ValueId(self.values.len() as u32)
    }

    /// LEVER 3: advance the recycling fence — slots pushed at earlier
    /// epochs become reusable for the member that is about to run. The
    /// WALK RUNNER calls this between members (the vpux-dsie member
    /// loops on every leg); direct pass drivers in tests may too.
    pub fn recycle_fence(&mut self) {
        self.recycle_epoch += 1;
    }

    /// LEVER 3: the observability snapshot (the walk's stderr line).
    pub fn freelist_stats(&self) -> FreeListStats {
        FreeListStats {
            recycled_ops: self.free_recycled_ops,
            recycled_values: self.free_recycled_values,
            skipped_used_results: self.free_skipped_used_results,
            pending_ops: self.op_free.len(),
            pending_values: self.value_free.len(),
        }
    }

    /// LEVER 3: the creation ordinal of `op` (the id-order-preserving
    /// sort key under slot recycling).
    pub fn op_serial(&self, op: OpId) -> u64 {
        self.ops[op.0 as usize].serial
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

    /// Retype a value in place (the in-place const-fold composition:
    /// `cst.transform().X()` retypes the DECLARING const's result —
    /// Const::ContentAttr folds that reuse the declaration).
    pub fn set_value_type(&mut self, id: ValueId, ty: NdType) {
        self.values[id.0 as usize].ty = ty;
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
        // THE ROUND-18 RE-ROOT (q18-ref-usr-tree.sh): the shipped reference
        // VCL (npu_compiler_vcl 8.4.0, commit f45de31 — the prebuilt the
        // golden blob came from; the staged .so is f45de31, NOT the public
        // checkout) moves the use block ORDER-PRESERVING: the o_proj/KV
        // 12-band entered the member-201 canonicalizer's FuseAffineReshapes
        // compose with list [s0..s11] (the site-1 DESC re-creation product —
        // the capture log's 84/84 DESC site-1 creates) and entered the
        // member-210 Reorder hoist reading [s0..s11] (84/84 ASC site-2
        // creates) — ONE compose in between, no other mover in members
        // 202..209 (the per-frame tree shows no churn: AR 542, band DESC,
        // chain one-hop composed at every entry) — so the VCL's RAUW left
        // the relative order intact. The PUBLIC checkout's vendored MLIR
        // (0ce4ad625 thirdparty/llvm-project UseDefLists.h:211-214 +
        // IROperandBase::insertInto = head-insert) REVERSES — our old
        // translation modeled that and is the f.20 use-list parity root
        // (ours flipped at member-201 and re-created DESC at 210 where the
        // reference nets ASC). The even-flip arithmetic keeps every
        // converged even-count path (the five corpus byte gates) invariant
        // to this change; the odd-flip classes were exactly the [4]
        // o_proj/KV residue. The moved block still lands AHEAD of the
        // target's existing uses (the MILE-38 rotary Sin/Cos placement
        // contract preserved; only the block's internal order changes).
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
        // head insertion — IRObjectWithUseList::addUse (the same convention
        // as create_op below; OpOperand::set re-registers at the list head)
        self.values[v.0 as usize]
            .uses
            .insert(0, Use { op, operand: index });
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
        // LEVER 3 (the arena free-list): push the tombstoned slot for
        // FENCED recycling — the next member's `create_op` may reuse
        // it. THE INVARIANT (the mlir eraseOp discipline): the push
        // happens only when every result's use-list is EMPTY (no live
        // op — and no use entry at all — references the slot's old
        // references); an op whose results still carry uses (the
        // stale-use class) stays a corpse for `compact()`. The
        // content-key memo entry dies with the slot: a recycled OpId
        // must not inherit the dead op's cached `content` key. The
        // op_free_mask guards the double-erase hazard.
        if !self.no_freelist {
            let idx = op.0 as usize;
            if self.op_free_mask.get(idx).copied().unwrap_or(false) {
                // already freed (a second erase_op on the same
                // tombstone) — nothing to push
            } else {
                let all_unused = self.ops[idx]
                    .results
                    .iter()
                    .all(|&v| self.values[v.0 as usize].uses.is_empty());
                if all_unused {
                    let epoch = self.recycle_epoch;
                    for &v in &self.ops[idx].results {
                        self.value_free.push((v.0, epoch));
                    }
                    self.op_free.push((op.0, epoch));
                    if self.op_free_mask.len() <= idx {
                        self.op_free_mask.resize(idx + 1, false);
                    }
                    self.op_free_mask[idx] = true;
                    self.content_key_memo.remove(&op);
                } else {
                    self.free_skipped_used_results += 1;
                }
            }
        }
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

    /// MILE-19 (the mile-9 debt paid): ARENA COMPACTION. The arena is
    /// append-only — 184 IE-pipeline members of rewriting append new
    /// ops/values and detach old ones (`block = None`), but the four
    /// storage vectors never shrink: a long walk's peak RSS is ~99%
    /// corpses (tombstoned OpData with empty attrs but live
    /// name/operands/results Vecs, ValueData use-lists, and the
    /// `Vec` slack itself). `compact()` rebuilds the four vectors
    /// dropping every dead entry and remaps EVERY id reference: op
    /// operands/results/regions/block, value defs and use-lists,
    /// block parent/args/ops, region parent/blocks, `root_op`, and
    /// the canonicalizer's `content_key_memo` (a pure OpId-keyed
    /// cache — remapped, dead entries dropped).
    ///
    /// LIVENESS is the substrate's own `op_is_live` predicate
    /// (`block.is_some()`), closed over the container graph:
    /// a region is alive when an alive op (or the root) lists it; a
    /// block is alive when an alive region lists it or an alive op
    /// owns it; the closure is conservative upward too (an alive
    /// block keeps its parent region alive, an alive region keeps
    /// its parent op's OpData alive so `RegionData::parent` never
    /// dangles — the rare detached-owner case costs one OpData, not
    /// a resurrection cascade: the op's `block` stays `None`).
    ///
    /// CONTRACT: call only at QUIESCENT points — between passes.
    /// Within-pass rewriter state can hold OpIds of ops it just
    /// detached (the "stale readers" erase_op's tombstone comment
    /// records); compaction renumbers the arena, so those reads are
    /// invalid after it. The vpux-dsie walk runner compacts between
    /// members (the dead-ratio threshold), where no pass state is
    /// live.
    ///
    /// OBSERVABILITY: use-list ORDER is preserved (only the op ids
    /// are renumbered), the relative creation order of live entries
    /// is preserved (id ordinal comparisons keep their polarity),
    /// and block op-list order is preserved. Uses of ALIVE values
    /// whose owner op is dead (stale use entries — the
    /// ZEOLITE_DSIE_USE_CHECK class) are dropped and counted in
    /// `stats.stale_uses_dropped`; a clean walk has zero (the
    /// byte-neutrality gate pins it).
    pub fn compact(&mut self) -> CompactionStats {
        let n_ops = self.ops.len();
        let n_blocks = self.blocks.len();
        let n_regions = self.regions.len();
        let root = self.root_op;
        // --- 1. liveness (fixpoint over the container graph) ---
        let mut op_alive = vec![false; n_ops];
        for (i, o) in self.ops.iter().enumerate() {
            if o.block.is_some() {
                op_alive[i] = true;
            }
        }
        {
            let root = root.0 as usize;
            if root < n_ops {
                op_alive[root] = true;
            }
        }
        let mut region_alive = vec![false; n_regions];
        let mut block_alive = vec![false; n_blocks];
        // region -> keep its blocks; block -> keep its parent region;
        // region -> keep its parent op; iterate to fixpoint (the graph
        // is small-depth; a bounded loop converges in a few passes)
        loop {
            let mut changed = false;
            for (i, o) in self.ops.iter().enumerate() {
                if !op_alive[i] {
                    continue;
                }
                for &r in &o.regions {
                    let ri = r.0 as usize;
                    if ri < n_regions && !region_alive[ri] {
                        region_alive[ri] = true;
                        changed = true;
                    }
                }
                if let Some(b) = o.block {
                    let bi = b.0 as usize;
                    if bi < n_blocks && !block_alive[bi] {
                        block_alive[bi] = true;
                        changed = true;
                    }
                }
            }
            for (ri, r) in self.regions.iter().enumerate() {
                if !region_alive[ri] {
                    continue;
                }
                if let Some(p) = r.parent {
                    let pi = p.0 as usize;
                    if pi < n_ops && !op_alive[pi] {
                        op_alive[pi] = true;
                        changed = true;
                    }
                }
                for &b in &r.blocks {
                    let bi = b.0 as usize;
                    if bi < n_blocks && !block_alive[bi] {
                        block_alive[bi] = true;
                        changed = true;
                    }
                }
            }
            for (bi, b) in self.blocks.iter().enumerate() {
                if !block_alive[bi] {
                    continue;
                }
                let ri = b.parent.0 as usize;
                if ri < n_regions && !region_alive[ri] {
                    region_alive[ri] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // --- 2. value liveness ---
        let mut value_alive = vec![false; self.values.len()];
        for (i, o) in self.ops.iter().enumerate() {
            if op_alive[i] {
                for &v in &o.results {
                    value_alive[v.0 as usize] = true;
                }
            }
        }
        for (bi, b) in self.blocks.iter().enumerate() {
            if block_alive[bi] {
                for &v in &b.args {
                    value_alive[v.0 as usize] = true;
                }
            }
        }
        // --- 3. the remap tables (u32::MAX = dropped) ---
        let mut op_map = vec![u32::MAX; n_ops];
        let mut block_map = vec![u32::MAX; n_blocks];
        let mut region_map = vec![u32::MAX; n_regions];
        let mut value_map = vec![u32::MAX; self.values.len()];
        let mut live_ops = 0usize;
        let mut live_blocks = 0usize;
        let mut live_regions = 0usize;
        let mut live_values = 0usize;
        for i in 0..n_ops {
            if op_alive[i] {
                op_map[i] = live_ops as u32;
                live_ops += 1;
            }
        }
        for i in 0..n_blocks {
            if block_alive[i] {
                block_map[i] = live_blocks as u32;
                live_blocks += 1;
            }
        }
        for i in 0..n_regions {
            if region_alive[i] {
                region_map[i] = live_regions as u32;
                live_regions += 1;
            }
        }
        for i in 0..self.values.len() {
            if value_alive[i] {
                value_map[i] = live_values as u32;
                live_values += 1;
            }
        }
        let map_op = |m: &[u32], o: OpId| -> OpId { OpId(m[o.0 as usize]) };
        let map_block = |m: &[u32], b: BlockId| -> BlockId { BlockId(m[b.0 as usize]) };
        let map_region = |m: &[u32], r: RegionId| -> RegionId { RegionId(m[r.0 as usize]) };
        let map_value = |m: &[u32], v: ValueId| -> ValueId { ValueId(m[v.0 as usize]) };
        // the dangling-operand guard: a LIVE op reading a DEAD value is
        // a rewrite bug (the C++ replaceOp semantics never leave one) —
        // the u32::MAX sentinel would panic far away from its cause.
        // Name it here (the loud-boundary discipline).
        let mut dangling: Option<String> = None;
        for (i, o) in self.ops.iter().enumerate() {
            if !op_alive[i] {
                continue;
            }
            for (vi, v) in o.operands.iter().enumerate() {
                if value_map[v.0 as usize] == u32::MAX {
                    dangling = Some(format!(
                        "op '{}' at '{}' operand {vi} reads dead value {} (defined by {})",
                        o.name,
                        o.loc.clone().unwrap_or_default(),
                        v.0,
                        match &self.values[v.0 as usize].def {
                            ValueDef::OpResult { op, .. } => format!(
                                "'{}' at '{}'",
                                self.ops[op.0 as usize].name,
                                self.ops[op.0 as usize].loc.clone().unwrap_or_default()
                            ),
                            ValueDef::BlockArg { block, index } => {
                                let region = self.blocks[block.0 as usize].parent;
                                let parent = self.regions[region.0 as usize].parent;
                                format!(
                                    "block arg {} of block {} (index {index}, region parent op {:?})",
                                    v.0,
                                    block.0,
                                    parent.map(|p| {
                                        format!(
                                            "'{}' at '{}'",
                                            self.ops[p.0 as usize].name,
                                            self.ops[p.0 as usize].loc.clone().unwrap_or_default()
                                        )
                                    })
                                )
                            }
                        }
                    ));
                    break;
                }
            }
            if dangling.is_some() {
                break;
            }
        }
        // --- 4. rebuild the four vectors in (relative) order ---
        let old_ops = std::mem::take(&mut self.ops);
        let old_blocks = std::mem::take(&mut self.blocks);
        let old_regions = std::mem::take(&mut self.regions);
        let old_values = std::mem::take(&mut self.values);
        let mut stale_uses_dropped = 0usize;
        self.ops = Vec::with_capacity(live_ops);
        for (i, mut o) in old_ops.into_iter().enumerate() {
            if !op_alive[i] {
                continue;
            }
            for v in o.operands.iter_mut() {
                *v = map_value(&value_map, *v);
            }
            for v in o.results.iter_mut() {
                *v = map_value(&value_map, *v);
            }
            for r in o.regions.iter_mut() {
                *r = map_region(&region_map, *r);
            }
            if let Some(b) = o.block.as_mut() {
                *b = map_block(&block_map, *b);
            }
            self.ops.push(o);
        }
        self.blocks = Vec::with_capacity(live_blocks);
        for (i, mut b) in old_blocks.into_iter().enumerate() {
            if !block_alive[i] {
                continue;
            }
            b.parent = map_region(&region_map, b.parent);
            for v in b.args.iter_mut() {
                *v = map_value(&value_map, *v);
            }
            let mut ops = Vec::with_capacity(b.ops.len());
            for o in b.ops {
                if op_map[o.0 as usize] != u32::MAX {
                    ops.push(OpId(op_map[o.0 as usize]));
                }
            }
            b.ops = ops;
            self.blocks.push(b);
        }
        self.regions = Vec::with_capacity(live_regions);
        for (i, mut r) in old_regions.into_iter().enumerate() {
            if !region_alive[i] {
                continue;
            }
            if let Some(p) = r.parent {
                r.parent = Some(map_op(&op_map, p));
            }
            let mut blocks = Vec::with_capacity(r.blocks.len());
            for b in r.blocks {
                if block_map[b.0 as usize] != u32::MAX {
                    blocks.push(BlockId(block_map[b.0 as usize]));
                }
            }
            r.blocks = blocks;
            self.regions.push(r);
        }
        self.values = Vec::with_capacity(live_values);
        for (i, mut v) in old_values.into_iter().enumerate() {
            if !value_alive[i] {
                continue;
            }
            match v.def {
                ValueDef::OpResult { op, index } => {
                    v.def = ValueDef::OpResult {
                        op: map_op(&op_map, op),
                        index,
                    };
                }
                ValueDef::BlockArg { block, index } => {
                    v.def = ValueDef::BlockArg {
                        block: map_block(&block_map, block),
                        index,
                    };
                }
            }
            let mut uses = Vec::with_capacity(v.uses.len());
            for u in v.uses {
                if op_map[u.op.0 as usize] != u32::MAX {
                    uses.push(Use {
                        op: OpId(op_map[u.op.0 as usize]),
                        operand: u.operand,
                    });
                } else {
                    stale_uses_dropped += 1;
                }
            }
            v.uses = uses;
            self.values.push(v);
        }
        // --- 5. the root + the memo ---
        self.root_op = map_op(&op_map, root);
        let memo = std::mem::take(&mut self.content_key_memo);
        let mut new_memo = std::collections::HashMap::with_capacity(memo.len());
        for (k, attr) in memo {
            let ki = k.0 as usize;
            if ki < n_ops && op_map[ki] != u32::MAX {
                new_memo.insert(OpId(op_map[ki]), attr);
            }
        }
        self.content_key_memo = new_memo;
        // LEVER 3: compaction renumbers the arena — every free-list
        // entry references pre-compaction numbering, so the lists
        // reset to empty (the corpses they tracked are gone; new
        // pushes arrive with the new numbering). The mask rebuild is
        // all-false: nothing is free in the compacted arena.
        self.op_free.clear();
        self.value_free.clear();
        self.op_free_mask = vec![false; self.ops.len()];
        CompactionStats {
            ops_before: n_ops,
            ops_after: live_ops,
            values_before: value_map.len(),
            values_after: live_values,
            blocks_before: n_blocks,
            blocks_after: live_blocks,
            regions_before: n_regions,
            regions_after: live_regions,
            stale_uses_dropped,
            dangling_operand: dangling,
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

/// STAGE51-MEM3 (phase 1): THE IR DEEP CENSUS — where the arena's bytes
/// live, structurally. Complements the malloc-side allocation profile
/// (src/alloc_profile.rs): that one attributes every heap allocation by
/// callsite; this one decomposes the arena itself into its classes so a
/// peak's site table can be read as "per-op structs / attr BTreeMaps /
/// String keys / Vec slack / const Arc payloads / ...". Diagnostic-only
/// (ZEOLITE_DSIE_IR_CENSUS, printed at member boundaries by the walk);
/// no pass logic reads it.
///
/// Conventions:
///   - `*_cap_bytes` are the heap bytes of the Vec's CAPACITY (slack =
///     cap - len is the compaction/shrink target);
///   - Arc'd const payloads (Bytes / Window bases) are counted ONCE per
///     unique pointer across the whole census (attrs + memo share bases);
///   - the BTreeMap node estimate uses Rust std's b-tree geometry
///     (BTREE_B = 6: up to 5 KV pairs per node + the node header).
#[derive(Default, Debug, Clone)]
pub struct MemoryCensus {
    // arena slabs (capacity bytes of the four Vecs)
    pub ops_slots: usize,
    pub ops_cap_bytes: usize,
    pub values_slots: usize,
    pub values_cap_bytes: usize,
    pub blocks_slots: usize,
    pub blocks_cap_bytes: usize,
    pub regions_slots: usize,
    pub regions_cap_bytes: usize,
    /// block-linked (live) ops at census time
    pub live_ops: usize,
    // per-op field classes (every slot, corpses included — the Vec holds
    // them until compact())
    pub opdata_inline_bytes: usize,
    pub operands_cap_bytes: usize,
    pub operands_len: usize,
    pub results_cap_bytes: usize,
    pub results_len: usize,
    pub op_regions_cap_bytes: usize,
    pub name_heap_bytes: usize,
    pub loc_count: usize,
    pub loc_heap_bytes: usize,
    // attrs
    pub attr_entries: usize,
    pub attr_btree_nodes: usize,
    pub attr_btree_bytes: usize,
    pub attr_key_heap_bytes: usize,
    pub attr_str_bytes: usize,
    pub attr_int_array_bytes: usize,
    pub attr_float_array_bytes: usize,
    pub attr_str_array_bytes: usize,
    pub attr_array_bytes: usize,
    pub attr_opaque_bytes: usize,
    pub attr_int_count: usize,
    pub attr_bytes_count: usize,
    pub attr_bytes_unique_bytes: usize,
    pub attr_window_count: usize,
    pub attr_window_virtual_bytes: usize,
    pub attr_window_unique_base_bytes: usize,
    /// attr key name -> (count, summed per-entry bytes incl key + node
    /// share) — the interning decision's raw material (phase 2)
    pub attr_key_hist: std::collections::BTreeMap<String, (usize, usize)>,
    // values
    pub valuedata_inline_bytes: usize,
    pub uses_cap_bytes: usize,
    pub uses_len: usize,
    pub ty_shape_bytes: usize,
    pub ty_strides_bytes: usize,
    pub ty_bounds_bytes: usize,
    pub ty_quant_unique: usize,
    pub ty_quant_bytes: usize,
    // blocks / regions
    pub block_args_cap_bytes: usize,
    pub block_ops_cap_bytes: usize,
    pub region_blocks_cap_bytes: usize,
    // the canonicalizer's content-key memo
    pub memo_entries: usize,
    pub memo_heap_bytes: usize,
}

impl MemoryCensus {
    /// The stderr rendering (the walk's census line block).
    pub fn print_stderr(&self) {
        let mb = |b: usize| format!("{:.1} MB", b as f64 / 1048576.0);
        eprintln!(
            "ir-census: slabs ops {} slots/{} values {}/{} blocks {}/{} regions {}/{} (live ops {})",
            self.ops_slots,
            mb(self.ops_cap_bytes),
            self.values_slots,
            mb(self.values_cap_bytes),
            self.blocks_slots,
            mb(self.blocks_cap_bytes),
            self.regions_slots,
            mb(self.regions_cap_bytes),
            self.live_ops,
        );
        eprintln!(
            "ir-census: opdata inline {} name {} loc {}/{} operands {} (len {}) results {} (len {}) op-regions {}",
            mb(self.opdata_inline_bytes),
            mb(self.name_heap_bytes),
            self.loc_count,
            mb(self.loc_heap_bytes),
            mb(self.operands_cap_bytes),
            self.operands_len,
            mb(self.results_cap_bytes),
            self.results_len,
            mb(self.op_regions_cap_bytes),
        );
        eprintln!(
            "ir-census: attrs entries {} nodes {}/{} keys {} str {} intarr {} fltarr {} strarr {} arr {} opaque {} bytes {} unique {} window {} virt {} uniqbase {}",
            self.attr_entries,
            self.attr_btree_nodes,
            mb(self.attr_btree_bytes),
            mb(self.attr_key_heap_bytes),
            mb(self.attr_str_bytes),
            mb(self.attr_int_array_bytes),
            mb(self.attr_float_array_bytes),
            mb(self.attr_str_array_bytes),
            mb(self.attr_array_bytes),
            mb(self.attr_opaque_bytes),
            self.attr_bytes_count,
            mb(self.attr_bytes_unique_bytes),
            self.attr_window_count,
            mb(self.attr_window_virtual_bytes),
            mb(self.attr_window_unique_base_bytes),
        );
        eprintln!(
            "ir-census: valuedata inline {} uses {} (len {}) ty shape {} strides {} bounds {} quant {} unique/{}",
            mb(self.valuedata_inline_bytes),
            mb(self.uses_cap_bytes),
            self.uses_len,
            mb(self.ty_shape_bytes),
            mb(self.ty_strides_bytes),
            mb(self.ty_bounds_bytes),
            self.ty_quant_unique,
            mb(self.ty_quant_bytes),
        );
        eprintln!(
            "ir-census: block args {} block ops {} region blocks {} memo {}/{}",
            mb(self.block_args_cap_bytes),
            mb(self.block_ops_cap_bytes),
            mb(self.region_blocks_cap_bytes),
            self.memo_entries,
            mb(self.memo_heap_bytes),
        );
        // the interning decision's table: attr keys by (entries, bytes)
        let mut keys: Vec<(&String, &(usize, usize))> = self.attr_key_hist.iter().collect();
        keys.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
        eprintln!(
            "ir-census: attr-key top-15 by count (count, per-entry bytes incl key+node share):"
        );
        for (k, (n, b)) in keys.iter().take(15) {
            eprintln!("ir-census:   {k:<28} {n:>7}  {}", mb(*b));
        }
        let total = self.ops_cap_bytes
            + self.values_cap_bytes
            + self.blocks_cap_bytes
            + self.regions_cap_bytes
            + self.opdata_inline_bytes
            + self.name_heap_bytes
            + self.loc_heap_bytes
            + self.operands_cap_bytes
            + self.results_cap_bytes
            + self.op_regions_cap_bytes
            + self.attr_btree_bytes
            + self.attr_key_heap_bytes
            + self.attr_str_bytes
            + self.attr_int_array_bytes
            + self.attr_float_array_bytes
            + self.attr_str_array_bytes
            + self.attr_array_bytes
            + self.attr_opaque_bytes
            + self.attr_bytes_unique_bytes
            + self.attr_window_unique_base_bytes
            + self.valuedata_inline_bytes
            + self.uses_cap_bytes
            + self.ty_shape_bytes
            + self.ty_strides_bytes
            + self.ty_bounds_bytes
            + self.ty_quant_bytes
            + self.block_args_cap_bytes
            + self.block_ops_cap_bytes
            + self.region_blocks_cap_bytes
            + self.memo_heap_bytes;
        eprintln!("ir-census: TOTAL (deep, unique-Arc) {}", mb(total));
    }
}

impl IrContext {
    /// STAGE51-MEM3 (phase 1): the deep structural census (see
    /// MemoryCensus). O(arena); runs at member boundaries when
    /// ZEOLITE_DSIE_IR_CENSUS is set.
    pub fn memory_census(&self) -> MemoryCensus {
        use std::collections::HashSet;
        let mut c = MemoryCensus::default();
        let mut arcs: HashSet<usize> = HashSet::new();
        let kv = std::mem::size_of::<String>() + std::mem::size_of::<Attribute>();
        let node_sz = 24 + (crate::alloc_profile::BTREE_B - 1) * kv;
        c.ops_slots = self.ops.len();
        c.ops_cap_bytes = self.ops.capacity() * std::mem::size_of::<OpData>();
        c.values_slots = self.values.len();
        c.values_cap_bytes = self.values.capacity() * std::mem::size_of::<ValueData>();
        c.blocks_slots = self.blocks.len();
        c.blocks_cap_bytes = self.blocks.capacity() * std::mem::size_of::<BlockData>();
        c.regions_slots = self.regions.len();
        c.regions_cap_bytes = self.regions.capacity() * std::mem::size_of::<RegionData>();
        c.opdata_inline_bytes = self.ops.len() * std::mem::size_of::<OpData>();
        c.valuedata_inline_bytes = self.values.len() * std::mem::size_of::<ValueData>();
        c.live_ops = self.walk_block(self.module_block()).len();

        // the value-side deep size; Bytes/Window payloads credit the
        // shared unique-Arc set, everything else its own heap
        fn attr_deep(a: &Attribute, c: &mut MemoryCensus, arcs: &mut HashSet<usize>) -> usize {
            let mut b = 0usize;
            match a {
                Attribute::Str(s) => b += s.capacity(),
                Attribute::StrArray(v) => {
                    b += v.capacity() * std::mem::size_of::<String>();
                    for s in v {
                        b += s.capacity();
                    }
                }
                Attribute::IntArray(v) => b += v.capacity() * 8,
                Attribute::FloatArray(v) => b += v.capacity() * 8,
                Attribute::Int { .. } | Attribute::Bool(_) | Attribute::Unit => {}
                Attribute::Float(_) => {}
                Attribute::Array(v) => {
                    b += v.capacity() * std::mem::size_of::<Attribute>();
                    for x in v {
                        b += attr_deep(x, c, arcs);
                    }
                }
                Attribute::Opaque(s) => b += s.capacity(),
                Attribute::Bytes(p) => {
                    c.attr_bytes_count += 1;
                    if arcs.insert(std::sync::Arc::as_ptr(p) as *const u8 as usize) {
                        c.attr_bytes_unique_bytes += p.len();
                    }
                    b += p.len();
                }
                Attribute::Window { base, len, .. } => {
                    c.attr_window_count += 1;
                    c.attr_window_virtual_bytes += *len;
                    if arcs.insert(std::sync::Arc::as_ptr(base) as *const u8 as usize) {
                        c.attr_window_unique_base_bytes += base.len();
                    }
                    b += *len;
                }
            }
            b
        }

        for od in &self.ops {
            c.operands_cap_bytes += od.operands.capacity() * std::mem::size_of::<ValueId>();
            c.operands_len += od.operands.len();
            c.results_cap_bytes += od.results.capacity() * std::mem::size_of::<ValueId>();
            c.results_len += od.results.len();
            c.op_regions_cap_bytes += od.regions.capacity() * std::mem::size_of::<RegionId>();
            c.name_heap_bytes += od.name.dialect.capacity() + od.name.op.capacity();
            if let Some(l) = &od.loc {
                c.loc_count += 1;
                c.loc_heap_bytes += l.capacity();
            }
            // the attr map: node estimate (>= 1 node per map,
            // ceil(n/5) total), key heap, value deep by variant
            let n = od.attrs.len();
            c.attr_entries += n;
            c.attr_btree_nodes += n.div_ceil(crate::alloc_profile::BTREE_B - 1).max(1);
            for (k, v) in &od.attrs {
                c.attr_key_heap_bytes += k.capacity();
                let deep = attr_deep(v, &mut c, &mut arcs);
                let e = c.attr_key_hist.entry(k.clone()).or_insert((0, 0));
                e.0 += 1;
                e.1 += deep + k.capacity() + node_sz / crate::alloc_profile::BTREE_B;
                match v {
                    Attribute::Str(_) => c.attr_str_bytes += deep,
                    Attribute::IntArray(_) => c.attr_int_array_bytes += deep,
                    Attribute::FloatArray(_) => c.attr_float_array_bytes += deep,
                    Attribute::StrArray(_) => c.attr_str_array_bytes += deep,
                    Attribute::Array(_) => c.attr_array_bytes += deep,
                    Attribute::Opaque(_) => c.attr_opaque_bytes += deep,
                    Attribute::Int { .. } => c.attr_int_count += 1,
                    _ => {}
                }
            }
        }
        c.attr_btree_bytes = c.attr_btree_nodes * node_sz;

        for vd in &self.values {
            c.uses_cap_bytes += vd.uses.capacity() * std::mem::size_of::<Use>();
            c.uses_len += vd.uses.len();
            c.ty_shape_bytes += vd.ty.shape.0.capacity() * 8;
            if let Some(s) = &vd.ty.strides {
                c.ty_strides_bytes += s.capacity() * 8;
            }
            if let Some(b) = &vd.ty.bounds {
                c.ty_bounds_bytes += b.capacity() * 8;
            }
            if let Some(q) = &vd.ty.quant {
                if arcs.insert(std::rc::Rc::as_ptr(q) as *const u8 as usize) {
                    c.ty_quant_unique += 1;
                    let mut qb = std::mem::size_of::<crate::vpux::ir::types::QuantizedType>();
                    if let crate::vpux::ir::types::QuantizedType::UniformPerAxis {
                        scales,
                        zero_points,
                        ..
                    } = &**q
                    {
                        qb += scales.capacity() * 8 + zero_points.capacity() * 8;
                    }
                    c.ty_quant_bytes += qb;
                }
            }
        }
        for bd in &self.blocks {
            c.block_args_cap_bytes += bd.args.capacity() * std::mem::size_of::<ValueId>();
            c.block_ops_cap_bytes += bd.ops.capacity() * std::mem::size_of::<OpId>();
        }
        for rd in &self.regions {
            c.region_blocks_cap_bytes += rd.blocks.capacity() * std::mem::size_of::<BlockId>();
        }
        // the content-key memo: HashMap<OpId, Attribute> — the map
        // structure only (Arc payloads already credited once via the
        // shared unique set above)
        c.memo_entries = self.content_key_memo.len();
        let entry = std::mem::size_of::<OpId>() + std::mem::size_of::<Attribute>() + 16;
        c.memo_heap_bytes = self.content_key_memo.capacity() * entry;
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_1d(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    // LEVER 3 — the arena free-list. The invariant battery: the fence
    // gate, the used-result skip, the double-erase guard, the compaction
    // reset, and the serial ordering discipline under reuse.

    #[test]
    fn freelist_recycles_only_across_the_fence() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (a, b) = {
            let mut bd = OpBuilder::new(&mut ctx);
            let a = bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb);
            let b = bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb);
            (a, b)
        };
        let n_before = ctx.ops.len();
        ctx.erase_op(a); // results unused -> pushed at epoch 0
                         // SAME epoch: the fence has not advanced — no pop (the pattern
                         // drivers' snapshots rely on the append-only discipline)
        let c = {
            let mut bd = OpBuilder::new(&mut ctx);
            bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb)
        };
        assert_eq!(ctx.ops.len(), n_before + 1, "no same-epoch recycling");
        assert_ne!(c, a);
        // FENCE: the next member may reuse the tombstoned slot
        ctx.recycle_fence();
        let d = {
            let mut bd = OpBuilder::new(&mut ctx);
            bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb)
        };
        assert_eq!(d, a, "the tombstoned slot is recycled after the fence");
        assert_eq!(ctx.ops.len(), n_before + 1);
        // the recycled op is a fully new op: live, its own serial
        assert!(ctx.op(d).block.is_some());
        assert!(ctx.op_serial(d) > ctx.op_serial(b));
        assert_eq!(ctx.op(d).name, OpName::new("IE", "add"));
        assert_eq!(ctx.op(d).results.len(), 1);
        assert_eq!(
            ctx.value(ctx.op(d).results[0]).def,
            ValueDef::OpResult { op: d, index: 0 }
        );
        // the value slot is recycled too
        let fs = ctx.freelist_stats();
        assert_eq!(fs.recycled_ops, 1);
        assert_eq!(fs.recycled_values, 1);
    }

    #[test]
    fn freelist_skips_ops_with_used_results() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (a, user) = {
            let mut bd = OpBuilder::new(&mut ctx);
            let a = bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb);
            let ra = bd.ctx().op(a).results[0];
            let user = bd.create(OpName::new("IE", "relu"), vec![ra], vec![f16_1d(4)], mb);
            (a, user)
        };
        let n_before = ctx.ops.len();
        // erasing an op whose result is USED leaves the whole slot
        // unpushed (the mlir eraseOp discipline; the use entries would
        // otherwise claim the slot's next tenant)
        ctx.erase_op(a);
        assert_eq!(ctx.freelist_stats().skipped_used_results, 1);
        assert!(ctx.freelist_stats().pending_ops == 0);
        ctx.recycle_fence();
        let _ = {
            let mut bd = OpBuilder::new(&mut ctx);
            bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb)
        };
        assert_eq!(
            ctx.ops.len(),
            n_before + 1,
            "the used-result slot stays dead"
        );
        assert_eq!(ctx.op(user).operands.len(), 1);
    }

    #[test]
    fn freelist_double_erase_never_double_pushes() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let a = {
            let mut bd = OpBuilder::new(&mut ctx);
            bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb)
        };
        ctx.erase_op(a);
        ctx.erase_op(a); // the tombstone re-erase: idempotent
        assert_eq!(ctx.freelist_stats().pending_ops, 1);
        ctx.recycle_fence();
        let b = {
            let mut bd = OpBuilder::new(&mut ctx);
            bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb)
        };
        assert_eq!(a, b, "exactly one live tenant");
        let c = {
            let mut bd = OpBuilder::new(&mut ctx);
            bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb)
        };
        assert_ne!(b, c, "no second handout of the same slot");
    }

    #[test]
    fn freelist_compaction_resets_the_lists() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let a = {
            let mut bd = OpBuilder::new(&mut ctx);
            bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb)
        };
        ctx.erase_op(a);
        assert!(ctx.freelist_stats().pending_ops > 0);
        ctx.compact();
        let fs = ctx.freelist_stats();
        assert_eq!(fs.pending_ops, 0);
        assert_eq!(fs.pending_values, 0);
        // post-compact creation appends (renumbered arena, empty lists)
        ctx.recycle_fence();
        let b = {
            let mut bd = OpBuilder::new(&mut ctx);
            bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb)
        };
        assert_eq!(b.0 as usize, ctx.ops.len() - 1);
    }

    #[test]
    fn freelist_recycled_slots_never_alias_live_values() {
        // two live values never share a slot, across any amount of
        // churn + fenced recycling (the CSE operand-identity contract)
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        for round in 0..8 {
            let mut dead = Vec::new();
            {
                let mut bd = OpBuilder::new(&mut ctx);
                for _ in 0..4 {
                    let t = bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb);
                    dead.push(t);
                }
            }
            for (i, t) in dead.iter().enumerate() {
                if i % 2 == 0 {
                    ctx.erase_op(*t);
                }
            }
            ctx.recycle_fence();
            let mut live = Vec::new();
            {
                let mut bd = OpBuilder::new(&mut ctx);
                for _ in 0..2 {
                    live.push(bd.create(OpName::new("IE", "add"), vec![], vec![f16_1d(4)], mb));
                }
            }
            let mut slots: Vec<usize> = live.iter().map(|&o| o.0 as usize).collect();
            slots.sort();
            slots.dedup();
            assert_eq!(slots.len(), live.len(), "round {round}: no slot aliasing");
            for &o in &live {
                assert!(ctx.op(o).block.is_some());
                assert!(ctx.value(ctx.op(o).results[0]).uses.is_empty());
            }
        }
    }

    #[test]
    fn arena_def_use() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (a, _c, user) = {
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
        // THE ROUND-18 RE-ROOT: the moved uses land at the FRONT of
        // rc's list ORDER-PRESERVING. The public MLIR checkout's
        // replaceAllUsesWith (UseDefLists.h:211-214 head-insert) moves
        // the block REVERSED — the pre-round-18 translation modeled
        // that and is the qwen uniquify-210 parity root (f.20/f.21):
        // the q18 capture (scripts/q18-ref-usr-tree.sh — the reference
        // VCL f45de31's own "Create new Slice" TRACE at both uniquify
        // sites) measured the shipped prebuilt creating the 12-band
        // DESC at site 1 (84/84) and re-reading it [s0..s11] at site 2
        // (84/84 ASC creates) across ONE compose RAUW — order-
        // preserving. The pre-walk order here is [u2, u1] (head
        // insertion), so the moved block stays [u2, u1], ahead of the
        // target's existing uses.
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

    /// MILE-19: compaction drops the detached corpses and renumbers
    /// the arena — every live def/use/block/region reference still
    /// resolves, the use-list ORDER is preserved, and the walk
    /// order is unchanged.
    #[test]
    fn compaction_renumbers_and_preserves_structure() {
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
        let _ = (a, c);
        // detach the middle op (unreachable, block = None)
        ctx.erase_op(user);
        let live_before = ctx.ops.iter().filter(|o| o.block.is_some()).count();
        assert_eq!(
            live_before, 2,
            "the two producers (root/func own regions, no block)"
        );
        let stats = ctx.compact();
        // the region-parent closure keeps the region owners materialized
        assert_eq!(stats.ops_after, ctx.ops.len());
        assert!(stats.ops_after < stats.ops_before);
        assert!(stats.ops_after < stats.ops_before);
        assert_eq!(stats.stale_uses_dropped, 0, "erase_op removes uses");
        // the arena shrank to the live entries (+ the region owners)
        assert_eq!(ctx.ops.len(), stats.ops_after);
        // the module body walks root -> func -> the two producers; the
        // detached user is gone
        let names: Vec<String> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .map(|o| ctx.op(o).name.op.clone())
            .collect();
        assert_eq!(names.iter().filter(|n| n.as_str() == "add").count(), 1);
        assert_eq!(names.iter().filter(|n| n.as_str() == "multiply").count(), 1);
        // the root survived the renumbering
        let root = ctx.root_op;
        assert!((root.0 as usize) < ctx.ops.len());
        assert!(!ctx.op(root).regions.is_empty());
        // ids are dense (no gaps — the remap is a prefix renumbering
        // of the live suffix in creation order)
        for (i, o) in ctx.ops.iter().enumerate() {
            if o.block.is_some() {
                let bid = o.block.unwrap();
                assert!((bid.0 as usize) < ctx.blocks.len());
                assert!(ctx.block(bid).ops.contains(&OpId(i as u32)));
            }
        }
    }

    /// MILE-19: the conservative upward closure — an alive region's
    /// parent op stays materialized so `RegionData::parent` never
    /// dangles, and an alive block keeps its parent region.
    #[test]
    fn compaction_keeps_region_parents_resolvable() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let _f = b.create(OpName::new("IE", "outer"), vec![], vec![], mb);
        }
        let stats = ctx.compact();
        assert_eq!(stats.ops_after, ctx.ops.len());
        // every region's parent resolves to a materialized op
        for r in &ctx.regions {
            if let Some(p) = r.parent {
                assert!((p.0 as usize) < ctx.ops.len());
            }
        }
        // every block's parent resolves to a materialized region
        for b in &ctx.blocks {
            assert!((b.parent.0 as usize) < ctx.regions.len());
        }
        // every value's def resolves
        for v in &ctx.values {
            match v.def {
                ValueDef::OpResult { op, .. } => {
                    assert!((op.0 as usize) < ctx.ops.len())
                }
                ValueDef::BlockArg { block, .. } => {
                    assert!((block.0 as usize) < ctx.blocks.len())
                }
            }
        }
    }
}
