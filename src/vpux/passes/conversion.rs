//! The MLIR dialect-conversion driver, transcribed onto the substrate at
//! the shape level (llvm mlir/lib/Transforms/Utils/DialectConversion.cpp —
//! `applyPartialConversion` and the `ConversionPatternRewriter`
//! mechanics). The substrate decision (docs/vpux-translation.md §3) does
//! not translate LLVM/MLIR, but the IE wave's largest passes
//! (convert-shape-to-4d, convert-precision-to-fp) are dialect conversions
//! whose OBSERVABLE IR effects — which ops get rewritten, where
//! materializations land, which round-trips fold away — are byte-relevant
//! and well-specified, so the driver semantics are transcribed here with
//! line citations to DialectConversion.cpp.
//!
//! Reproduced mechanics (see each item's citation):
//! - the op walk is PreOrder/ForwardDominance — for the single-block,
//!   region-free IE graphs the corpus presents, program order with
//!   producers before users (DialectConversion.cpp:2726-2743
//!   `OperationConverter::convertOperations`);
//! - `replaceOp` is DEFERRED: the value mapping is recorded, the old op
//!   stays linked with its uses until commit, and unprocessed users keep
//!   reading the OLD values (DialectConversion.cpp:739-760, 1590-1627);
//! - pattern operands are REMAPPED through the mapping with the CONVERTED
//!   types as the desired types; a missing match builds an unresolved
//!   materialization ("builtin.unrealized_conversion_cast",
//!   DialectConversion.cpp:1283-1335 `remapValues`, 1490-1515);
//! - at commit, replacements resolve to a value with the ORIGINAL type —
//!   possibly via a SOURCE materialization (DialectConversion.cpp:1517-1563
//!   `findOrBuildReplacementValue`); if every user was itself replaced the
//!   old value is simply dropped;
//! - unresolved materializations are reconciled (dead ones DCE'd,
//!   round-trip chains collapsed) and the live ones legalized through the
//!   type converter's source/target materialization hooks
//!   (DialectConversion.cpp:2678-2793, 2799-2866);
//! - partial-conversion mode: an op that stays illegal after no pattern
//!   matched FAILS the conversion iff it was explicitly marked illegal
//!   (a dynamic-legality predicate returned false)
//!   (DialectConversion.cpp:2648-2676 `OperationConverter::convert`).

use std::collections::{HashMap, HashSet};

use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{create_op_at, InsertPos, IrContext, OpId, OpName, ValueId};

/// Is `op` still linked in a block (the fold arm below may have erased
/// a later snapshot entry; drivers.rs' op_is_live twin).
fn op_is_live(ctx: &IrContext, op: OpId) -> bool {
    let (idx, len) = (op.0 as usize, ctx.ops.len());
    idx < len && ctx.ops[idx].block.is_some()
}

/// computeInsertPoint (DialectConversion.cpp:55-63): immediately after the
/// value's defining op; block arguments resolve to the block start.
fn compute_insert_point(ctx: &IrContext, value: ValueId) -> InsertPos {
    match ctx.values[value.0 as usize].def {
        crate::vpux::ir::ValueDef::OpResult { op, .. } => InsertPos::After(op),
        crate::vpux::ir::ValueDef::BlockArg { block, .. } => InsertPos::BlockStart(block),
    }
}

/// ConversionValueMapping (DialectConversion.cpp:100-247) — a value→values
/// map with recursive chain lookup; `lookup_or_default` follows mappings
/// until a value with the desired types is found (or the chain ends).
#[derive(Default)]
struct ValueMapping {
    map: HashMap<ValueId, Vec<ValueId>>,
    mapped_to: HashSet<ValueId>,
}

impl ValueMapping {
    fn map(&mut self, from: ValueId, to: Vec<ValueId>) {
        for &v in &to {
            self.mapped_to.insert(v);
        }
        self.map.insert(from, to);
    }

    fn types_of(&self, ctx: &IrContext, vals: &[ValueId]) -> Vec<NdType> {
        vals.iter().map(|&v| ctx.value(v).ty.clone()).collect()
    }

    /// DialectConversion.cpp:190-238 `lookupOrDefault`.
    fn lookup_or_default(
        &self,
        ctx: &IrContext,
        from: ValueId,
        desired: Option<&[NdType]>,
    ) -> Vec<ValueId> {
        let mut desired_value: Vec<ValueId> = Vec::new();
        let mut current = vec![from];
        loop {
            if let Some(d) = desired {
                if self.types_of(ctx, &current) == d {
                    desired_value = current.clone();
                }
            }
            let mut next: Vec<ValueId> = Vec::new();
            let mut replaced = false;
            for &v in &current {
                if let Some(m) = self.map.get(&v) {
                    next.extend_from_slice(m);
                    replaced = true;
                } else {
                    next.push(v);
                }
            }
            if replaced {
                current = next;
                continue;
            }
            // The reference also follows whole-VECTOR mappings
            // (materializations of N inputs); this substrate's converters
            // are 1:1, so a per-value miss ends the lookup.
            break;
        }
        if !desired_value.is_empty() {
            desired_value
        } else {
            current
        }
    }

    /// DialectConversion.cpp:240-247 `lookupOrNull`.
    fn lookup_or_null(
        &self,
        ctx: &IrContext,
        from: ValueId,
        desired: Option<&[NdType]>,
    ) -> Option<Vec<ValueId>> {
        let result = self.lookup_or_default(ctx, from, desired);
        if result == vec![from] {
            return None;
        }
        if let Some(d) = desired {
            if self.types_of(ctx, &result) != d {
                return None;
            }
        }
        Some(result)
    }

    fn is_mapped_to(&self, v: ValueId) -> bool {
        self.mapped_to.contains(&v)
    }
}

/// The kind of a materialization (DialectConversion.cpp:782-790).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum MaterializationKind {
    /// illegal type -> legal one.
    Target,
    /// legal type back to an illegal one.
    Source,
}

/// A type converter (mlir::TypeConverter) with the conversion callback
/// plus the source/target materialization hooks
/// (`setupConvertPrecision` / the reshape materializers the passes
/// install). The `id` ties casts to the converter that built them.
pub struct TypeConverter {
    pub id: usize,
    /// addConversion — 1:1 on this substrate (the corpus converters are
    /// all element/shape maps, never 1:N).
    pub convert: Box<dyn Fn(&NdType) -> NdType>,
    /// addTargetMaterialization / addSourceMaterialization:
    /// (ctx, insert pos, cast loc, dst type, input, per-loc counts).
    pub target_mat: Option<MatFn>,
    pub source_mat: Option<MatFn>,
}

pub type MatFn = std::rc::Rc<
    dyn Fn(
        &mut IrContext,
        InsertPos,
        &str,
        &NdType,
        ValueId,
        &mut HashMap<String, u32>,
    ) -> Result<ValueId, String>,
>;

impl TypeConverter {
    pub fn new(id: usize, convert: Box<dyn Fn(&NdType) -> NdType>) -> TypeConverter {
        TypeConverter {
            id,
            convert,
            target_mat: None,
            source_mat: None,
        }
    }

    pub fn convert_type(&self, ty: &NdType) -> NdType {
        (self.convert)(ty)
    }

    /// mlir::TypeConverter::isLegal(Operation*) — every operand and
    /// result type converts to itself.
    pub fn is_legal_op(&self, ctx: &IrContext, op: OpId) -> bool {
        let od = ctx.op(op);
        od.operands
            .iter()
            .chain(od.results.iter())
            .all(|&v| self.convert_type(&ctx.value(v).ty) == ctx.value(v).ty)
    }
}

/// mlir::ConversionTarget. Registration precedence mirrors
/// `ConversionTarget::getOpInfo`: op-specific entries override
/// dialect entries; unregistered ops are neither legal nor
/// explicitly-illegal (patterns may still rewrite them, and partial
/// conversion does not fail on them — DialectConversion.cpp:3260-3273
/// `isIllegal`).
pub struct ConversionTarget {
    pub legal_dialects: Vec<String>,
    pub dynamically_legal_dialects: Vec<(String, LegalityFn)>,
    pub legal_ops: Vec<OpName>,
    pub dynamic_ops: Vec<(OpName, LegalityFn)>,
    pub unknown_dynamically_legal: Option<LegalityFn>,
}

pub type LegalityFn = Box<dyn Fn(&IrContext, OpId, &TypeConverter) -> bool>;

/// The legality decision for one op.
pub enum Legality {
    Legal,
    Illegal,
    /// No registration covers the op (patterns may apply; partial
    /// conversion tolerates leaving it unconverted).
    Unknown,
}

impl ConversionTarget {
    pub fn new() -> ConversionTarget {
        ConversionTarget {
            legal_dialects: Vec::new(),
            dynamically_legal_dialects: Vec::new(),
            legal_ops: Vec::new(),
            dynamic_ops: Vec::new(),
            unknown_dynamically_legal: None,
        }
    }

    pub fn add_legal_dialect(&mut self, dialect: &str) {
        self.legal_dialects.push(dialect.to_string());
    }

    pub fn add_legal_op(&mut self, name: OpName) {
        self.legal_ops.push(name);
    }

    pub fn add_dynamic_op(&mut self, name: OpName, f: LegalityFn) {
        self.dynamic_ops.push((name, f));
    }

    pub fn add_dynamically_legal_dialect(&mut self, dialect: &str, f: LegalityFn) {
        self.dynamically_legal_dialects
            .push((dialect.to_string(), f));
    }

    /// DialectConversion.cpp:3225-3258 `isLegal` + 3260-3273 `isIllegal`.
    pub fn legality(&self, ctx: &IrContext, op: OpId, conv: &TypeConverter) -> Legality {
        let name = &ctx.op(op).name;
        // op-specific entries first
        for (n, f) in &self.dynamic_ops {
            if n == name {
                return if f(ctx, op, conv) {
                    Legality::Legal
                } else {
                    Legality::Illegal
                };
            }
        }
        if self.legal_ops.iter().any(|n| n == name) {
            return Legality::Legal;
        }
        for (d, f) in &self.dynamically_legal_dialects {
            if &name.dialect == d {
                return if f(ctx, op, conv) {
                    Legality::Legal
                } else {
                    Legality::Illegal
                };
            }
        }
        if self.legal_dialects.iter().any(|d| &name.dialect == d) {
            return Legality::Legal;
        }
        if let Some(f) = &self.unknown_dynamically_legal {
            return if f(ctx, op, conv) {
                Legality::Legal
            } else {
                Legality::Illegal
            };
        }
        Legality::Unknown
    }
}

impl Default for ConversionTarget {
    fn default() -> Self {
        Self::new()
    }
}

/// mlir::ConversionPattern — the pattern form the dialect-conversion
/// passes register (OpConversionPattern<OpT> roots, or
/// MatchAnyOpTypeTag when `root_op` is None).
pub trait ConversionPattern {
    fn name(&self) -> &'static str;
    fn reference(&self) -> &'static str;
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        None
    }
    /// The converter this pattern's materializations belong to (the
    /// typeConverter a ConversionPattern is constructed with).
    fn converter_id(&self) -> usize {
        0
    }
    /// Whether this is an mlir OpConversionPattern (type-converter
    /// semantics: remapped operands carry CONVERTED types, replacements
    /// of a different type materialize unresolved casts) or a PLAIN
    /// OpRewritePattern (PatternRewriter semantics: operands are read
    /// as-is, replaceOp rewires uses DIRECTLY regardless of type — the
    /// ConvertIEToVPUNCE family, every matchAndRewrite taking a plain
    /// mlir::PatternRewriter&). applyPartialConversion drives BOTH
    /// through the same rewriter; the remap/materialization machinery
    /// is opted into by the OpConversionPattern base, never by a plain
    /// pattern.
    fn is_op_conversion_pattern(&self) -> bool {
        true
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String>;
}

/// The unresolved-materialization op the driver inserts
/// (`builtin.unrealized_conversion_cast`).
pub fn cast_op_name() -> OpName {
    OpName::new("builtin", "unrealized_conversion_cast")
}

struct CastInfo {
    kind: MaterializationKind,
    converter_id: usize,
}

/// mlir::ConversionPatternRewriter + the conversion driver state. Patterns
/// mutate the IR exclusively through this (the sanctioned-mutation rule).
pub struct ConversionDriver<'c> {
    pub ctx: &'c mut IrContext,
    converters: Vec<TypeConverter>,
    mapping: ValueMapping,
    /// ReplaceOperationRewrites, in order (DialectConversion.cpp:739-760).
    replaced: Vec<OpId>,
    replaced_set: HashSet<OpId>,
    /// Unresolved materializations, in creation order.
    casts: Vec<OpId>,
    cast_info: HashMap<OpId, CastInfo>,
    /// buildReshapeMaterializer's per-location call counts
    /// (convert_shape_to_4d.cpp:4107-4115).
    mat_counts: HashMap<String, u32>,
    current_converter: usize,
    /// The current pattern's class (plain vs OpConversion) — set before
    /// each match_and_rewrite; a plain pattern's replaceOp rewires
    /// directly (no Source materialization) and its remapped operands
    /// are the original values.
    current_plain: bool,
    /// Ops replaced under PLAIN semantics — direct rewiring at commit.
    plain_replaced: HashSet<OpId>,
}

impl<'c> ConversionDriver<'c> {
    pub fn new(ctx: &'c mut IrContext, converters: Vec<TypeConverter>) -> ConversionDriver<'c> {
        assert!(!converters.is_empty(), "at least one type converter");
        ConversionDriver {
            ctx,
            converters,
            mapping: ValueMapping::default(),
            replaced: Vec::new(),
            replaced_set: HashSet::new(),
            casts: Vec::new(),
            cast_info: HashMap::new(),
            mat_counts: HashMap::new(),
            current_converter: 0,
            current_plain: false,
            plain_replaced: HashSet::new(),
        }
    }

    pub fn converter(&self, id: usize) -> &TypeConverter {
        &self.converters[id]
    }

    fn current(&self) -> &TypeConverter {
        &self.converters[self.current_converter]
    }

    pub fn convert_type_current(&self, ty: &NdType) -> NdType {
        self.current().convert_type(ty)
    }

    /// remapValues (DialectConversion.cpp:1283-1335): each ORIGINAL
    /// operand is looked up in the mapping with its CONVERTED type as the
    /// desired type; a miss builds an unresolved TARGET materialization
    /// right after the current mapped producer.
    pub fn remapped_operands(&mut self, op: OpId) -> Result<Vec<ValueId>, String> {
        // A PLAIN pattern reads the original operands (mlir: the
        // OpConversionPattern base is what remaps; commit's
        // replace_all_uses_with fixes the new ops' operands up).
        if self.current_plain {
            return Ok(self.ctx.op(op).operands.clone());
        }
        let orig: Vec<ValueId> = self.ctx.op(op).operands.clone();
        let root_loc = self.ctx.op(op).loc.clone().unwrap_or_default();
        let mut remapped = Vec::with_capacity(orig.len());
        for &operand in &orig {
            let orig_ty = self.ctx.value(operand).ty.clone();
            let legal = self.current().convert_type(&orig_ty);
            let repl = self.mapping.lookup_or_default(
                self.ctx,
                operand,
                Some(std::slice::from_ref(&legal)),
            );
            if repl.len() == 1 && self.ctx.value(repl[0]).ty == legal {
                // Mapped values have the correct type, or the operand is
                // not mapped at all and already has it.
                remapped.push(repl[0]);
                continue;
            }
            // buildUnresolvedMaterialization(Target, computeInsertPoint,
            // loc, valuesToMap=repl, inputs=repl, outputTypes=legalTypes)
            let pos = compute_insert_point(self.ctx, repl[0]);
            let cast = create_op_at(
                self.ctx,
                cast_op_name(),
                repl.clone(),
                vec![legal],
                Some(root_loc.clone()),
                pos,
            );
            let cast_res = self.ctx.op(cast).results[0];
            self.mapping.map(repl[0], vec![cast_res]);
            self.casts.push(cast);
            self.cast_info.insert(
                cast,
                CastInfo {
                    kind: MaterializationKind::Target,
                    converter_id: self.current_converter,
                },
            );
            remapped.push(cast_res);
        }
        Ok(remapped)
    }

    /// ConversionPatternRewriter::replaceOp (DialectConversion.cpp:1590-1627):
    /// record the result mappings; the op is unlinked and erased at commit.
    pub fn replace_op(&mut self, op: OpId, new_values: &[ValueId]) {
        let results = self.ctx.op(op).results.clone();
        assert_eq!(
            results.len(),
            new_values.len(),
            "replaceOp result count mismatch"
        );
        for (old, &new) in results.iter().zip(new_values.iter()) {
            self.mapping.map(*old, vec![new]);
        }
        self.replaced.push(op);
        self.replaced_set.insert(op);
        if self.current_plain {
            self.plain_replaced.insert(op);
        }
    }

    /// replaceOp on a multi-result op where only the FIRST result has a
    /// replacement (IE.MaxPool8's dead opset8 indices output): the
    /// extras map to nothing and must have no uses.
    pub fn replace_op_first(&mut self, op: OpId, new_value: crate::vpux::ir::ValueId) {
        let results = self.ctx.op(op).results.clone();
        for &extra in &results[1..] {
            assert!(
                self.ctx.users(extra).is_empty(),
                "replace_op_first: a used extra result cannot be dropped"
            );
        }
        self.mapping.map(results[0], vec![new_value]);
        self.replaced.push(op);
        self.replaced_set.insert(op);
        if self.current_plain {
            self.plain_replaced.insert(op);
        }
    }

    /// rewriter.eraseOp inside a conversion is a replaceOp with no
    /// replacements.
    pub fn erase_op(&mut self, op: OpId) {
        let results = self.ctx.op(op).results.clone();
        for r in results {
            self.mapping.map(r, Vec::new());
        }
        self.replaced.push(op);
        self.replaced_set.insert(op);
    }

    /// rewriter.clone(*origOp, mapper) at the root op's insertion point —
    /// the clone lands immediately before the original, attrs and loc
    /// carried over, result types replaced by `result_types`.
    pub fn clone_op(
        &mut self,
        op: OpId,
        operands: Vec<ValueId>,
        result_types: Vec<NdType>,
    ) -> OpId {
        let (name, attrs, loc) = {
            let od = self.ctx.op(op);
            (od.name.clone(), od.attrs.clone(), od.loc.clone())
        };
        let new = create_op_at(
            self.ctx,
            name,
            operands,
            result_types,
            loc,
            InsertPos::Before(op),
        );
        for (k, v) in attrs {
            self.ctx.set_attr(new, &k, v);
        }
        new
    }

    /// mlir Operation::result::setType (the in-place retyping the
    /// conversion patterns perform on cloned results).
    pub fn set_result_type(&mut self, result: ValueId, ty: NdType) {
        self.ctx.values[result.0 as usize].ty = ty;
    }

    /// OpBuilder::create at the root op's insertion point.
    pub fn create_before(
        &mut self,
        anchor: OpId,
        name: OpName,
        operands: Vec<ValueId>,
        result_types: Vec<NdType>,
    ) -> OpId {
        create_op_at(
            self.ctx,
            name,
            operands,
            result_types,
            None,
            InsertPos::Before(anchor),
        )
    }

    /// DialectConversion.cpp:1517-1563 `findOrBuildReplacementValue`: a
    /// mapped value with the ORIGINAL type if one exists; None when every
    /// user is itself a replaced op (the value is dropped); otherwise a
    /// SOURCE materialization at the earliest point after the replacement.
    fn find_or_build_replacement_value(
        &mut self,
        value: ValueId,
        converter_id: usize,
        direct: bool,
    ) -> Option<ValueId> {
        if direct {
            // Plain PatternRewriter::replaceOp — the mapped replacement
            // rewires every use directly, regardless of type.
            if let Some(repl) = self.mapping.lookup_or_null(self.ctx, value, None) {
                return Some(repl[0]);
            }
        }
        let orig_ty = self.ctx.value(value).ty.clone();
        if let Some(repl) =
            self.mapping
                .lookup_or_null(self.ctx, value, Some(std::slice::from_ref(&orig_ty)))
        {
            return Some(repl[0]);
        }
        // Dead-value check: all users replaced and not mapped-to.
        let all_users_replaced = self
            .ctx
            .value(value)
            .uses
            .iter()
            .all(|u| self.replaced_set.contains(&u.op));
        if all_users_replaced && !self.mapping.is_mapped_to(value) {
            return None;
        }
        let repl = self.mapping.lookup_or_null(self.ctx, value, None)?;
        let loc = match self.ctx.value(value).def {
            crate::vpux::ir::ValueDef::OpResult { op, .. } => self.ctx.op(op).loc.clone(),
            crate::vpux::ir::ValueDef::BlockArg { .. } => None,
        }
        .unwrap_or_default();
        let pos = compute_insert_point(self.ctx, repl[0]);
        let out_ty = orig_ty;
        let cast = create_op_at(
            self.ctx,
            cast_op_name(),
            repl.clone(),
            vec![out_ty],
            Some(loc),
            pos,
        );
        self.mapping
            .map(repl[0], vec![self.ctx.op(cast).results[0]]);
        let cast_res = self.ctx.op(cast).results[0];
        self.casts.push(cast);
        self.cast_info.insert(
            cast,
            CastInfo {
                kind: MaterializationKind::Source,
                converter_id,
            },
        );
        Some(cast_res)
    }

    /// `applyPartialConversion` over the ops of `block`'s subtree, in
    /// program (pre)order.
    pub fn apply_partial_conversion(
        &mut self,
        block: crate::vpux::ir::BlockId,
        target: &ConversionTarget,
        patterns: Vec<Box<dyn ConversionPattern>>,
    ) -> Result<(), String> {
        let mut patterns = patterns;
        // benefit-ordered (descending); ties prefer OP-SPECIFIC patterns
        // over match-any — PatternApplicator.cpp:155-169 interleaves the
        // two lists by benefit with a strict <, so the op-specific
        // pattern wins a tie; registration order within a group (stable
        // sort).
        patterns.sort_by(|a, b| {
            b.benefit().cmp(&a.benefit()).then_with(|| {
                match (a.root_op().is_some(), b.root_op().is_some()) {
                    (true, false) => std::cmp::Ordering::Less,
                    (false, true) => std::cmp::Ordering::Greater,
                    _ => std::cmp::Ordering::Equal,
                }
            })
        });

        let to_convert = self.ctx.walk_block(block);
        for op in to_convert {
            if self.replaced_set.contains(&op) {
                continue;
            }
            // a fold may have erased a later snapshot entry (the
            // BeforePatterns arm below) — the dead entries skip
            if !op_is_live(self.ctx, op) {
                continue;
            }
            let (legality, cur) = {
                let conv = &self.converters[0];
                (target.legality(self.ctx, op, conv), conv.id)
            };
            let _ = cur;
            if matches!(legality, Legality::Legal) {
                continue;
            }
            // DialectConversion.cpp:2595-2601 — the BeforePatterns
            // folding mode (ConversionConfig's DEFAULT foldingMode,
            // DialectConversion.h:1466-1467): an op the target does
            // not report LEGAL — illegal or UNKNOWN (isLegal's
            // nullopt arm, DialectConversion.cpp:3946-3951) — is
            // offered to its fold hook BEFORE the patterns. The lit
            // trees pin it: const+view chains (IE.AffineReshapeOp::
            // fold, affine_reshape.cpp:130-140) fold into the const's
            // transform chain inside applyPartialConversion, ahead of
            // the pass's own rewrites. The fold registry is the
            // canonicalizer's op-fold sweep (try_fold — the same
            // hooks the greedy driver runs).
            if crate::vpux::passes::canonicalizer::try_fold(self.ctx, op)? {
                continue;
            }
            let mut converted = false;
            let mut errors: Vec<String> = Vec::new();
            for p in &patterns {
                if let Some(root) = p.root_op() {
                    if &self.ctx.op(op).name != &root {
                        continue;
                    }
                }
                self.current_converter = p.converter_id();
                self.current_plain = !p.is_op_conversion_pattern();
                match p.match_and_rewrite(op, self) {
                    Ok(true) => {
                        converted = true;
                        break;
                    }
                    Ok(false) => {}
                    Err(e) => errors.push(format!("{}: {}", p.name(), e)),
                }
            }
            if !converted {
                if !errors.is_empty() {
                    return Err(errors.join("; "));
                }
                if matches!(legality, Legality::Illegal) {
                    // Partial mode: failing to legalize an op that was
                    // explicitly marked illegal is a hard failure
                    // (DialectConversion.cpp:2660-2664).
                    return Err(format!(
                        "failed to legalize operation '{}' that was explicitly marked illegal",
                        self.ctx.op(op).name
                    ));
                }
            }
        }
        self.commit()?;
        Ok(())
    }

    /// applyRewrites + reconcileUnrealizedCasts + legalization
    /// (DialectConversion.cpp:1229-1245, 2764-2793).
    fn commit(&mut self) -> Result<(), String> {
        // 1. ReplaceOperationRewrite::commit — resolve each replaced op's
        // results to original-typed values, RAIW, then unlink+erase.
        let replaced: Vec<OpId> = std::mem::take(&mut self.replaced);
        let plain_replaced = std::mem::take(&mut self.plain_replaced);
        for &op in &replaced {
            let results = self.ctx.op(op).results.clone();
            let conv_id = 0;
            let direct = plain_replaced.contains(&op);
            for r in results {
                if let Some(repl) = self.find_or_build_replacement_value(r, conv_id, direct) {
                    self.ctx.replace_all_uses_with(r, repl);
                }
            }
        }
        for &op in &replaced {
            self.ctx.erase_op(op);
        }
        self.replaced_set.clear();

        // 2. reconcileUnrealizedCasts (DialectConversion.cpp:2799-2866):
        // DCE dead casts, collapse A->B->A round trips.
        let casts: Vec<OpId> = std::mem::take(&mut self.casts);
        let mut live: Vec<OpId> = casts
            .into_iter()
            .filter(|&c| self.ctx.op(c).block.is_some())
            .collect();
        // DCE + collapse to fixpoint.
        loop {
            let mut changed = false;
            live.retain(|&c| {
                if self.ctx.value(self.ctx.op(c).results[0]).uses.is_empty() {
                    // dead: erase, enqueue operand casts (they may die too)
                    let _operand = self.ctx.op(c).operands[0];
                    self.ctx.erase_op(c);
                    changed = true;
                    false
                } else {
                    true
                }
            });
            for c in live.clone() {
                let operand = self.ctx.op(c).operands[0];
                let op_def = self.ctx.defining_op(operand);
                if let Some(def) = op_def {
                    if self.ctx.op(def).name == cast_op_name() {
                        // collapse: cast(cast(x)) where the outer output
                        // type equals the inner input type
                        let inner_input = self.ctx.op(def).operands[0];
                        if self.ctx.value(self.ctx.op(c).results[0]).ty
                            == self.ctx.value(inner_input).ty
                        {
                            let outer_res = self.ctx.op(c).results[0];
                            self.ctx.replace_all_uses_with(outer_res, inner_input);
                            self.ctx.erase_op(c);
                            live.retain(|&x| x != c);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // 3. legalizeUnresolvedMaterialization (DialectConversion.cpp:2678-2724):
        // the surviving casts resolve through the converter hooks.
        for c in live {
            let (kind, conv_id) = {
                let info = self.cast_info.get(&c).unwrap();
                (info.kind, info.converter_id)
            };
            let out_res = self.ctx.op(c).results[0];
            let out_ty = self.ctx.value(out_res).ty.clone();
            let input = self.ctx.op(c).operands[0];
            let loc = self.ctx.op(c).loc.clone().unwrap_or_default();
            let hook = match kind {
                MaterializationKind::Target => self.converters[conv_id].target_mat.clone(),
                MaterializationKind::Source => self.converters[conv_id].source_mat.clone(),
            };
            let Some(hook) = hook else {
                return Err(format!(
                    "failed to legalize unresolved materialization from ({:?}) to ({:?}) \
                     that remained live after conversion (no materializer)",
                    self.ctx.value(input).ty,
                    out_ty
                ));
            };
            // rewriter.setInsertionPoint(op) then materialize + replaceOp
            let new_value = hook(
                self.ctx,
                InsertPos::Before(c),
                &loc,
                &out_ty,
                input,
                &mut self.mat_counts,
            )?;
            self.ctx.replace_all_uses_with(out_res, new_value);
            self.ctx.erase_op(c);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn to4d(ty: &NdType) -> NdType {
        let mut s = ty.shape.raw().to_vec();
        while s.len() < 4 {
            s.insert(0, 1);
        }
        f16(s)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The reshape materializer shape-to-4d installs
    /// (buildReshapeMaterializer, convert_shape_to_4d.cpp:4109-4180 — the
    /// non-per-axis path).
    fn reshape_mat(
        ctx: &mut IrContext,
        pos: InsertPos,
        loc: &str,
        dst: &NdType,
        input: ValueId,
        counts: &mut HashMap<String, u32>,
    ) -> Result<ValueId, String> {
        reshape_mat_suffix(ctx, pos, loc, dst, input, counts, "target")
    }

    fn reshape_mat_source(
        ctx: &mut IrContext,
        pos: InsertPos,
        loc: &str,
        dst: &NdType,
        input: ValueId,
        counts: &mut HashMap<String, u32>,
    ) -> Result<ValueId, String> {
        reshape_mat_suffix(ctx, pos, loc, dst, input, counts, "source")
    }

    fn reshape_mat_suffix(
        ctx: &mut IrContext,
        pos: InsertPos,
        loc: &str,
        dst: &NdType,
        input: ValueId,
        counts: &mut HashMap<String, u32>,
        suffix: &str,
    ) -> Result<ValueId, String> {
        // The reference keeps SEPARATE ReshapeMaterializationCounts per
        // materializer (convert_shape_to_4d.cpp:4231-4234 —
        // sourceMatCallCounts vs targetMatCallCounts); keying the shared
        // map by (loc, suffix) is the same disambiguation.
        let count = counts.entry(format!("{loc}::{suffix}")).or_insert(0);
        let new_loc = if *count == 0 {
            format!("{loc}.{suffix}")
        } else {
            format!("{loc}.{suffix}_{count}")
        };
        *count += 1;
        let op = create_op_at(
            ctx,
            OpName::new("IE", "Reshape"),
            vec![input],
            vec![dst.clone()],
            Some(new_loc),
            pos,
        );
        ctx.set_attr(op, "shape", Attribute::IntArray(dst.shape.raw().to_vec()));
        Ok(ctx.op(op).results[0])
    }

    /// A ReLU-like clone pattern with converted result types
    /// (convertGeneric, convert_shape_to_4d.cpp:731-749).
    struct GenericConvert;

    impl ConversionPattern for GenericConvert {
        fn name(&self) -> &'static str {
            "GenericConverter"
        }
        fn reference(&self) -> &'static str {
            "convert_shape_to_4d.cpp:731-749"
        }
        fn root_op(&self) -> Option<OpName> {
            Some(OpName::new("IE", "ReLU"))
        }
        fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
            let operands = rw.remapped_operands(op)?;
            let result_tys: Vec<NdType> = rw
                .ctx
                .op(op)
                .results
                .iter()
                .map(|&r| rw.convert_type_current(&rw.ctx.value(r).ty))
                .collect();
            let new = rw.clone_op(op, operands, result_tys);
            let results: Vec<ValueId> = rw.ctx.op(new).results.clone();
            rw.replace_op(op, &results);
            Ok(true)
        }
    }

    #[test]
    fn conversion_inserts_target_materialization() {
        // A 2D ReLU whose input is an unconverted producer: the clone
        // reads the remapped operand, which needs an unresolved target
        // cast, legalized as the "target"-located Reshape.
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (arg_op, relu) = {
            let mut b = OpBuilder::new(&mut ctx);
            let arg_op = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 256])],
                body,
            );
            b.ctx().op_mut(arg_op).loc = Some("add0".into());
            let av = b.ctx().op(arg_op).results[0];
            let relu = b.create(
                OpName::new("IE", "ReLU"),
                vec![av],
                vec![f16(vec![8, 256])],
                body,
            );
            b.ctx().op_mut(relu).loc = Some("relu0".into());
            let rv = b.ctx().op(relu).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
            (arg_op, relu)
        };
        let _ = relu;

        let mut target = ConversionTarget::new();
        target.add_legal_dialect("const");
        target.add_legal_dialect("IE");
        target.add_legal_op(OpName::new("func", "func"));
        target.add_legal_op(OpName::new("func", "return"));
        target.add_dynamic_op(
            OpName::new("IE", "ReLU"),
            Box::new(|ctx, op, conv| conv.is_legal_op(ctx, op)),
        );

        let mut driver = ConversionDriver::new(
            &mut ctx,
            vec![{
                let mut tc = TypeConverter::new(0, Box::new(to4d));
                tc.target_mat = Some(std::rc::Rc::new(reshape_mat));
                tc.source_mat = Some(std::rc::Rc::new(reshape_mat_source));
                tc
            }],
        );
        driver
            .apply_partial_conversion(body, &target, vec![Box::new(GenericConvert)])
            .unwrap();

        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        // target materialization after the producer, the clone, then the
        // source materialization feeding the (legal, unconverted) return.
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(),
                "IE.Reshape".to_string(), // the target materialization
                "IE.ReLU".to_string(),    // the converted clone
                "IE.Reshape".to_string(), // the source materialization
                "func.return".to_string(),
            ]
        );
        // the reshape converts [8,256] -> [1,1,8,256] and sits between the
        // producer and the clone; the clone's result is 4D and the return
        // reads the source materialization back at [8,256].
        let ops = ctx.walk_block(body);
        let reshape = ops[1];
        assert_eq!(
            ctx.value(ctx.op(reshape).results[0]).ty.shape.raw(),
            &[1, 1, 8, 256]
        );
        assert_eq!(ctx.op(reshape).loc.as_deref(), Some("relu0.target"));
        let new_relu = ops[2];
        assert_eq!(
            ctx.value(ctx.op(new_relu).results[0]).ty.shape.raw(),
            &[1, 1, 8, 256]
        );
        assert_eq!(ctx.op(new_relu).operands, vec![ctx.op(reshape).results[0]]);
        let ret = ops[4];
        let ret_input = ctx.op(ret).operands[0];
        assert_eq!(ctx.value(ret_input).ty.shape.raw(), &[8, 256]);
        assert_eq!(
            ctx.defining_op(ret_input)
                .map(|o| ctx.op(o).name.to_string()),
            Some("IE.Reshape".to_string()),
            "the source materialization is a Reshape"
        );
        assert_eq!(ctx.op(ops[3]).loc.as_deref(), Some("relu0.source"));
        let _ = arg_op;
    }
}
