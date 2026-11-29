//! Pattern-rewrite infrastructure shaped like MLIR's `RewritePattern` /
//! `PatternRewriter` (docs/vpux-translation.md §3): fold/canonicalize/
//! benefit ordering — the `dynamic_rewriter/` + `conversion/` patterns of
//! the reference translate onto this in waves 4-6.
//!
//! Cited shapes: llvm mlir/include/mlir/IR/PatternMatch.h
//! (RewritePattern::benefit, PatternRewriter), mlir/include/mlir/Transforms/
//! DialectConversion.h (ConversionPattern / ConversionTarget). We mirror the
//! API SHAPE only — the matching driver (greedy rewrite loops, worklists)
//! lands with the first translated pattern batch (wave 4).

use crate::vpux::ir::{IrContext, OpId, ValueId};

/// mlir::PatternRewriter — the only sanctioned mutation surface for pattern
/// application (the reference patterns call `rewriter.replaceOp(...)` /
/// `rewriter.eraseOp(...)`; direct IR mutation outside the rewriter is a
/// verification error in MLIR and a review error here).
pub struct PatternRewriter<'c> {
    pub ctx: &'c mut IrContext,
}

impl<'c> PatternRewriter<'c> {
    pub fn new(ctx: &'c mut IrContext) -> PatternRewriter<'c> {
        PatternRewriter { ctx }
    }

    /// PatternRewriter::replaceOpWithNewOp is create + replaceUsesWithIf +
    /// erase; the primitive here is replaceOp (uses swapped, op erased).
    pub fn replace_op(&mut self, op: OpId, new_values: &[ValueId]) {
        let results = self.ctx.op(op).results.clone();
        assert_eq!(
            results.len(),
            new_values.len(),
            "replaceOp result count mismatch"
        );
        for (old, new) in results.iter().zip(new_values.iter()) {
            self.ctx.replace_all_uses_with(*old, *new);
        }
        self.erase_op(op);
    }

    /// PatternRewriter::eraseOp.
    pub fn erase_op(&mut self, op: OpId) {
        self.ctx.erase_op(op);
    }

    /// mlir::OpBuilder with insertion point set to an existing op: the
    /// reference patterns do `mlir::OpBuilder builder(origOp)` /
    /// `rewriter.setInsertionPoint(origOp)` then `create<OpTy>` — the new
    /// op lands IMMEDIATELY BEFORE the anchor in its block (mlir
    /// IR/Builders.h OpBuilder::InsertionPoint). Returns the new op.
    pub fn create_before(
        &mut self,
        anchor: OpId,
        name: crate::vpux::ir::OpName,
        operands: Vec<ValueId>,
        result_types: Vec<crate::vpux::ir::types::NdType>,
    ) -> OpId {
        let block = self
            .ctx
            .op(anchor)
            .block
            .expect("create_before anchor has a block");
        let pos = self
            .ctx
            .block(block)
            .ops
            .iter()
            .position(|&o| o == anchor)
            .expect("anchor in its block");
        let op = self.ctx.create_op(name, operands, result_types);
        self.ctx.append_to_block(op, block);
        // splice to immediately-before the anchor: after the append the
        // new op is last; insert a copy at the anchor's position and drop
        // the appended tail copy
        let appended = self.ctx.block(block).ops.len() - 1;
        let ops = &mut self.ctx.blocks[block.0 as usize].ops;
        ops.insert(pos, op);
        ops.remove(appended + 1);
        op
    }

    /// PatternRewriter::startOpModification/modifyIrInPlace — attribute
    /// writes go through the context directly; the rewriter exposes the
    /// same setAttr the reference's InPlace updates use.
    pub fn update_attr(&mut self, op: OpId, name: &str, attr: crate::vpux::ir::Attribute) {
        self.ctx.set_attr(op, name, attr);
    }
}

/// mlir::RewritePattern — one DAG-to-DAG pattern. `benefit` orders pattern
/// application within a greedy rewrite pass (higher benefit first, ties in
/// registration order); `match_and_rewrite` returning Ok(made_change) is
/// mlir's `LogicalResult success()`.
pub trait RewritePattern {
    /// The pattern name (for --debug-only=... style attribution).
    fn name(&self) -> &'static str;
    /// The benefit (mlir Pattern::benefit()).
    fn benefit(&self) -> u32 {
        1
    }
    /// The reference .cpp this pattern was transcribed from.
    fn reference(&self) -> &'static str;
    /// The root operation this pattern matches (`OpRewritePattern<OpT>`'s
    /// root TypeID) — the collect-drivers only visit ops whose name
    /// matches a pattern's root (walk_utils.cpp:16-50
    /// collectOpsForPatterns' targetOpTypeIDs filter). None = any op.
    fn root_op(&self) -> Option<crate::vpux::ir::OpName> {
        None
    }
    fn match_and_rewrite(&self, op: OpId, rewriter: &mut PatternRewriter) -> Result<bool, String>;
}

/// mlir::PatternSet / FrozenRewritePatternList — ordered by benefit
/// (descending), ties in registration order — mlir's
/// RewritePatternSet::getNativePatterns iteration order after sort.
pub struct PatternSet {
    patterns: Vec<Box<dyn RewritePattern>>,
}

impl PatternSet {
    pub fn new() -> PatternSet {
        PatternSet {
            patterns: Vec::new(),
        }
    }

    pub fn add(&mut self, p: Box<dyn RewritePattern>) {
        self.patterns.push(p);
        // stable sort by descending benefit (std::stable_sort in MLIR)
        self.patterns.sort_by(|a, b| b.benefit().cmp(&a.benefit()));
    }

    pub fn patterns(&self) -> &[Box<dyn RewritePattern>] {
        &self.patterns
    }
}

impl Default for PatternSet {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn f16(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    struct FoldReluClamp; // a toy pattern: IE.ReLU -> IE.Clamp(min=0,max=MAX)
    impl RewritePattern for FoldReluClamp {
        fn name(&self) -> &'static str {
            "test.fold-relu-clamp"
        }
        fn benefit(&self) -> u32 {
            1
        }
        fn reference(&self) -> &'static str {
            "test fixture"
        }
        fn match_and_rewrite(
            &self,
            op: OpId,
            rewriter: &mut PatternRewriter,
        ) -> Result<bool, String> {
            if rewriter.ctx.op(op).name != OpName::new("IE", "ReLU") {
                return Ok(false);
            }
            rewriter
                .ctx
                .set_attr(op, "test-folded", crate::vpux::ir::Attribute::Unit);
            Ok(true)
        }
    }

    #[test]
    fn pattern_set_benefit_order() {
        let mut set = PatternSet::new();
        set.add(Box::new(FoldReluClamp));
        assert_eq!(set.patterns().len(), 1);

        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let relu = b.create(OpName::new("IE", "ReLU"), vec![], vec![f16(4)], mb);

        let mut rw = PatternRewriter::new(&mut ctx);
        let changed = set.patterns()[0].match_and_rewrite(relu, &mut rw).unwrap();
        assert!(changed);
        assert!(rw.ctx.get_attr(relu, "test-folded").is_some());
    }
}
