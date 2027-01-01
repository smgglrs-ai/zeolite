//! The pattern-application drivers the IE passes run on
//! (src/vpux_compiler/src/utils/walk_utils.cpp, 1:1) + the CSE pass the
//! reference pipeline invokes as `mlir::createCSEPass` (MLIR's own
//! lib/Transforms/CSE.cpp semantics on this substrate — the substrate
//! decision does not translate MLIR, but CSE/CANONICALIZER are pipeline
//! members whose OBSERVABLE effect must be reproduced; CSE is well-specified
//! enough to transcribe, the canonicalizer's fold hooks are recorded as a
//! wave-5 gap with the exact fold surfaces the corpus exercises).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet};
use crate::vpux::ir::{IrContext, OpId, OpName};

/// walk_utils.cpp:16-50 `collectOpsForPatterns` — the ops in `block` (and
/// nested regions, pre-order walk) whose op name matches one of the
/// patterns' root ops.
pub fn collect_ops_for_patterns(
    ctx: &IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: &PatternSet,
) -> Vec<OpId> {
    // llvm::DenseSet<mlir::TypeID> targetOpTypeIDs — the name-keyed form
    // of the same filter on this substrate. A pattern with NO root op
    // (the OpTrait/OpInterface patterns, e.g. MoveThroughOneInputEltwise)
    // matches every op, so one such pattern disables the filter entirely.
    let roots: Vec<OpName> = patterns
        .patterns()
        .iter()
        .filter_map(|p| p.root_op())
        .collect();
    let any_root = patterns.patterns().iter().any(|p| p.root_op().is_none());
    ctx.walk_block(block)
        .into_iter()
        .filter(|&op| any_root || roots.iter().any(|r| r == &ctx.op(op).name))
        .collect()
}

/// walk_utils.cpp:52-63 `applyPatterns` — apply the (benefit-ordered)
/// pattern list to each op in turn; a pattern failing match is skipped.
pub fn apply_patterns(
    ctx: &mut IrContext,
    patterns: &PatternSet,
    ops: &[OpId],
) -> Result<bool, String> {
    let mut changed = false;
    for &op in ops {
        // the op may have been erased by an earlier pattern's rewrite
        if !op_is_live(ctx, op) {
            continue;
        }
        let mut rw = PatternRewriter::new(ctx);
        for p in patterns.patterns() {
            let made_change = p.match_and_rewrite(op, &mut rw)?;
            changed |= made_change;
            if made_change {
                break;
            }
        }
    }
    Ok(changed)
}

/// GreedyPatternRewriteDriver.cpp's WORKLIST FOLD INTERLEAVING (the
/// `applyPatternsGreedily` semantics under the pinned config —
/// GreedyRewriteConfig's `fold = true` DEFAULT,
/// GreedyPatternRewriteDriver.h:143, which
/// `vpux::getDefaultGreedyRewriteConfig()` never disables — the driver
/// MovePermutePostEltwise and every vpux `applyPatternsGreedily` site
/// runs it): the driver pops the worklist LIFO, so a rewrite's FRESH
/// products get fold-tried BEFORE the older ops still stacked below it
/// — an identity product (e.g. the move-permute output-side ShapeCast
/// whose shape equals its input's) folds away IN TIME for the next
/// op's pattern match to see the folded chain (processWorklist's
/// tryToFold at GreedyPatternRewriteDriver.cpp:497-531). The plain
/// round-based `apply_patterns` + end-of-round fold approximates this
/// only when the fold is not match-relevant within the round; LFM r37
/// pinned the divergent site (the conv-rewrite's identity tail SC kept
/// our mask_add match from seeing the conv-side permute as the Add's
/// DIRECT parent — the isParentOfThisEltwise gate — so the sixth Add
/// took the SC path where the reference's bare-PC path set the
/// [1,1152,32,1] frame that reaches the layer-14 DPU record). After
/// each successful rewrite the whole-block try_fold sweep runs — the
/// closest transcription of the pop-order folds for a
/// snapshot-collected round.
fn apply_patterns_fold_interleaved(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: &PatternSet,
    ops: &[OpId],
) -> Result<bool, String> {
    let mut changed = false;
    for &op in ops {
        if !op_is_live(ctx, op) {
            continue;
        }
        let made_change = {
            let mut rw = PatternRewriter::new(ctx);
            let mut c = false;
            for p in patterns.patterns() {
                if p.match_and_rewrite(op, &mut rw)? {
                    c = true;
                    break;
                }
            }
            c
        };
        if made_change {
            changed = true;
            // the worklist fold: the fresh products fold before the
            // older ops are popped (GreedyPatternRewriteDriver
            // tryToFold on each pop)
            for f in ctx.walk_block(block) {
                if ctx.op(f).block.is_none() {
                    continue;
                }
                crate::vpux::passes::canonicalizer::try_fold(ctx, f)?;
            }
        }
    }
    Ok(changed)
}

/// Is `op` still linked in a block (mlir's Operation::isInBlock check the
/// drivers rely on after a rewrite may have erased it)?
fn op_is_live(ctx: &IrContext, op: OpId) -> bool {
    let (idx, len) = (op.0 as usize, ctx.ops.len());
    idx < len && ctx.ops[idx].block.is_some()
}

/// walk_utils.cpp:65-68 `collectOpsAndApplyPatterns` — collect the relevant
/// ops, apply the patterns, then run local DCE (which erases the now-dead
/// producers the rewrite orphaned, e.g. the Sigmoid consumed by a fused
/// Swish).
pub fn collect_ops_and_apply_patterns(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: PatternSet,
) -> Result<bool, String> {
    let relevant = collect_ops_for_patterns(ctx, block, &patterns);
    let changed = apply_patterns(ctx, &patterns, &relevant)?;
    run_local_dce(ctx, block);
    Ok(changed)
}

/// walk_utils.cpp:70-107 `runLocalDCE` — seed a worklist with trivially
/// dead ops, erase them, propagate to producers that become dead.
/// `mlir::isOpTriviallyDead`: no results, or all results unused AND the op
/// has no side effects (pure) — on this substrate the pass-produced dead
/// ops are the IE layer ops the patterns orphan; we treat ops with all
/// results unused and a non-"func.return" name as dead, matching the
/// reference's no-recursion pre-order walk seeding.
pub fn run_local_dce(ctx: &mut IrContext, block: crate::vpux::ir::BlockId) {
    // mlir::Operation::isOpTriviallyDead — wouldBeTriviallyDead: results
    // all unused and the op is not a terminator and has no side effects.
    fn trivially_dead(ctx: &IrContext, op: OpId) -> bool {
        let od = ctx.op(op);
        if od.name == OpName::new("func", "return") {
            return false;
        }
        // WAVE-8 FIDELITY FIX: mlir treats an op WITHOUT a modeled
        // memory-effect interface as having side effects
        // (wouldBeTriviallyDead's effect check); only the layer-op
        // surface (IE/VPU/const — the dialects whose effects this
        // substrate models) is DCE-able. VPUIP/VPURT/memref/async ops
        // (e.g. the resultless VPUIP.SwKernelRun) are KEPT, as in the
        // reference.
        // GQA14: the VPUIP `Pure`-trait ops (tblgen VPUIP/ops.td —
        // the ops carrying `Pure` in their trait list) are ALSO
        // trivially dead when resultless-used: the view-like surface
        // (SubView/ConcatView/PermuteCast/QuantizeCast/GenericReshape/
        // ShapeCast/View/ExtractFlatSlice + the sparse/bounded-buffer
        // group casts + StaticAlloc/Stub). This is what erases the
        // dead inner GR of the position_ids [1]-sandwich at the
        // post-AddBuffersForNetResults canonicalizer (refdump
        // 37333→37755: VPUIP GR Subtract_462_18/19 both gone — the
        // FuseReshapes product leaves the inner [1,1,1,1]→[1] GR with
        // zero users and the driver's trivially-dead sweep removes
        // it). NNDMA/Copy/SW.Kernel/PermuteDMA (modeled effects) stay
        // KEPT.
        const VPUIP_PURE_OPS: &[&str] = &[
            "DistributedCast",
            "NonDistributedCast",
            "SubView",
            "ConcatView",
            "PermuteCast",
            "QuantizeCast",
            "GenericReshape",
            "StaticAlloc",
            "ShapeCast",
            "GroupSparseBuffer",
            "UngroupSparseBuffer",
            "StorageElementTable",
            "Stub",
            "ViewOp",
            "ExtractFlatSlice",
            "GroupBoundedBuffer",
            "UngroupBoundedBuffer",
        ];
        // LFM ROUND 20: memref::AllocOp joins the trivially-dead set —
        // mlir's wouldOpBeTriviallyDeadImpl (SideEffectInterfaces.cpp:
        // 43-95) drops an op's own-result Allocate effects (and Reads):
        // a dead memref.alloc IS trivially dead. The reference's BT15
        // OptimizeConcatViewCopies rewrite orphans the 16 [8192,16,1,1]
        // DDR staging allocs (the concat + both window copies the
        // pattern erased were their only users) and the DRIVER's
        // trivially-dead sweep removes them — the pass's AFTER dump
        // carries none; keeping them would push dead buffers through
        // StaticAllocation into DeclareBuffers (a blob population
        // divergence).
        let dce_able = matches!(od.name.dialect.as_str(), "IE" | "VPU" | "const")
            || (od.name.dialect.as_str() == "VPUIP"
                && VPUIP_PURE_OPS.contains(&od.name.op.as_str()))
            || (od.name.dialect.as_str() == "memref" && od.name.op.as_str() == "alloc");
        if !dce_able {
            return false;
        }
        od.results.iter().all(|&r| ctx.value(r).uses.is_empty())
    }
    let mut worklist: Vec<OpId> = ctx
        .walk_block(block)
        .into_iter()
        .filter(|&op| trivially_dead(ctx, op))
        .collect();
    while let Some(op) = worklist.pop() {
        if !op_is_live(ctx, op) {
            continue;
        }
        let producers: Vec<OpId> = ctx
            .op(op)
            .operands
            .iter()
            .filter_map(|&v| ctx.defining_op(v))
            .collect();
        ctx.erase_op(op);
        for p in producers {
            if op_is_live(ctx, p) && trivially_dead(ctx, p) && !worklist.contains(&p) {
                worklist.push(p);
            }
        }
    }
}

/// mlir `walkAndApplyPatterns` (llvm mlir/lib/Transforms/Utils/
/// WalkPatternRewriteDriver.cpp) — walk the IR in pre-order and apply the
/// patterns to each visited operation; unlike the greedy driver there is
/// no worklist revisit (each op is processed once; ops created by a
/// rewrite that sort AFTER the current point are not revisited).
/// Used by convert_matmul_to_conv_and_permutecast.cpp:174.
pub fn walk_and_apply_patterns(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: PatternSet,
) -> Result<bool, String> {
    // STAGE28-GQA FIX: the ROOT-FILTERED op collection (walk_utils.cpp:
    // 16-50 collectOpsForPatterns — mlir's OpRewritePattern<OpT> only
    // ever matches OpT, the C++ type system enforces it; this
    // substrate's equivalent is the name filter). The walk previously
    // applied rooted patterns to EVERY op — MatMulToConvConverter
    // converted the gqa mask Add (its [1,1,4,4]x[4,4] operands pass
    // shouldConvertMatMul) into the bogus [4,4,1,1] conv the reference
    // never forms (convert_matmul_to_conv_and_permutecast.cpp has no
    // Add pattern).
    let ops = collect_ops_for_patterns(ctx, block, &patterns);
    apply_patterns(ctx, &patterns, &ops)
}

/// mlir `applyPatternsGreedily` (llvm mlir/lib/Transforms/Utils/
/// GreedyPatternRewriteDriver.cpp:912-936) — the worklist driver the
/// reference's propagate-transpose, optimize-reorders and the rewriter
/// executors run on (`getDefaultGreedyRewriteConfig()`: maxIterations=10;
/// optimize-reorders raises it x10, optimize_reorders.cpp:2457-2458).
///
/// THE PINNED CONFIG (compiler-followups round, read fresh from the
/// vendored MLIR): `GreedyRewriteConfig` defaults `fold = true` and
/// `cseConstants = true` (GreedyPatternRewriteDriver.h:143-144), and
/// `vpux::getDefaultGreedyRewriteConfig()` (utils/rewriter.cpp:428-434)
/// overrides only useTopDownTraversal/regionSimplification/maxIterations
/// — so EVERY vpux `applyPatternsGreedily` site runs the
/// fold-per-pop-worklist driver (processWorklist's tryToFold at
/// GreedyPatternRewriteDriver.cpp:497-531) AND the OperationFolder
/// constant CSE at every worklist population. The mid-round fold
/// TIMING is therefore the shared default's own semantics, not a
/// per-site property: a rewrite's fresh products fold BEFORE the older
/// ops are popped (the LFM r37 root — the identity tail ShapeCast).
/// This substrate's form: after each successful pattern rewrite the
/// whole-block try_fold sweep runs (the closest transcription of the
/// pop-order folds for a snapshot-collected round — see
/// apply_patterns_fold_interleaved); the const-CSE half stays
/// SITE-SCOPED (the zdec2 stage deltas pin sites that keep duplicate
/// consts alive; the empirical record, unchanged this round).
///
/// MLIR's driver keeps a LIFO worklist and re-adds the users of every
/// value a rewrite changed; this substrate's PatternRewriter has no
/// notification channel, so the driver's form here is a bounded fixpoint
/// over full pre-order walks (apply-until-no-change, capped at
/// `max_iterations`) — the same fixpoint for confluent pattern sets; the
/// visit ORDER across rounds can differ when several patterns match one
/// op in sequence (recorded judgment, same as the canonicalizer's).
/// The driver ALSO erases trivially-dead ops (the processWorklist
/// trivially-dead branch — GreedyPatternRewriteDriver.cpp pops an op
/// with all-unused results and erases it); modeled as the local-DCE
/// sweep after each round (the same form the canonicalizer driver
/// uses). FIXED 2026-11-29: the driver previously left the orphans the
/// move-through rewrites produce (dead ARs/Reorders pinning inventories
/// and blocking the IE->VPU conversion) — the wave-4-era "the greedy
/// driver does not DCE" judgment is corrected here, re-derived pins
/// follow (the same driver-bug class as collect_ops_for_patterns'
/// root-None drop).
pub fn apply_patterns_greedily(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: PatternSet,
    max_iterations: usize,
) -> Result<bool, String> {
    apply_patterns_greedily_impl(
        ctx,
        block,
        patterns,
        max_iterations,
        true,
        false,
        false,
        true,
    )
}

/// The WORKLIST-FOLD-INTERLEAVED entry point — the LFM r37 form, kept
/// as its own signature for its SITE-SCOPED ENTRY CONDITION: unlike
/// the shared default this variant does NOT fold on a no-change round
/// (MLIR's processWorklist folds the initial population as each op is
/// first popped; this approximation skips that entry sweep — the
/// difference is observable only on graphs whose patterns never fire
/// while folds are pending, which the blob gates cover). The r37
/// convergence was proven under exactly this form, so it stays put;
/// the shared default (above) now carries the same per-rewrite fold
/// interleaving.
pub fn apply_patterns_greedily_fold_interleaved(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: PatternSet,
    max_iterations: usize,
) -> Result<bool, String> {
    let mut changed_any = false;
    for _round in 0..max_iterations {
        let relevant = collect_ops_for_patterns(ctx, block, &patterns);
        let changed = apply_patterns_fold_interleaved(ctx, block, &patterns, &relevant)?;
        if !changed {
            break;
        }
        changed_any = true;
        run_local_dce(ctx, block);
    }
    Ok(changed_any)
}

/// The OperationFolder-carrying variant (GreedyPatternRewriteDriver's
/// RegionPatternRewriteDriver::simplify — the driver that populates
/// its worklist through the OperationFolder, CSE-ing duplicate
/// constants). The reference's convert-to-scale-shift runs on this
/// driver (its own lit outputs merge the duplicate FQ bound consts).
pub fn apply_patterns_greedily_cse_consts(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: PatternSet,
    max_iterations: usize,
) -> Result<bool, String> {
    apply_patterns_greedily_impl(
        ctx,
        block,
        patterns,
        max_iterations,
        true,
        true,
        false,
        true,
    )
}

/// The FULL OperationFolder-population variant (GreedyPatternRewrite
/// Driver.cpp:834-874): EVERY fixpoint iteration repopulates the
/// worklist through the folder, which CSEs duplicate constants AND
/// hoists every registered constant to the block front (FoldUtils.cpp
/// :113-166 insertKnownConstant — moveBefore(&insertBlock->front())
/// unless the constant already sits at the block front or directly
/// behind another folder-uniqued constant; the moves take effect
/// during the walk). The reference's convert-pad-to-concat runs on
/// exactly this population: its own lit output pins BOTH behaviors —
/// the per-tensor quant case reuses ONE const on both sides of the
/// concat (the CSE), and every multi-axis case's CHECK-DAG const
/// block completes before the first concat's CHECK (the hoist — a
/// creation-order print puts the second axis's consts after the
/// first concat and FileCheck's DAG-set end-of-block cursor rejects
/// it).
pub fn apply_patterns_greedily_const_folder(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: PatternSet,
    max_iterations: usize,
) -> Result<bool, String> {
    apply_patterns_greedily_impl(
        ctx,
        block,
        patterns,
        max_iterations,
        true,
        false,
        true,
        true,
    )
}

/// MILE-5 DSIE (A): the fold-on-entry variant for rewriter executors
/// that run at a canonicalizer's fold FIXED POINT (initial-low-precision
/// sits right after the PostImport canonicalizer — every op entering it
/// is already folded). mlir's driver folds incrementally per worklist
/// pop; the substrate's whole-block try_fold sweep is the approximation
/// of THAT cost, and re-sweeping a graph the previous canonicalizer
/// already folded is pure overhead (the zdec6 compile-perf gate: +45 ms
/// on a 103 ms compile). Folding only after a round where the patterns
/// changed something preserves the ROUND-7 contract (the fold exists to
/// fold what the REWRITES create) at the executor's own entry fixed
/// point.
pub fn apply_patterns_greedily_fold_on_change(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: PatternSet,
    max_iterations: usize,
) -> Result<bool, String> {
    apply_patterns_greedily_impl(
        ctx,
        block,
        patterns,
        max_iterations,
        false,
        false,
        false,
        true,
    )
}

fn apply_patterns_greedily_impl(
    ctx: &mut IrContext,
    block: crate::vpux::ir::BlockId,
    patterns: PatternSet,
    max_iterations: usize,
    fold_on_entry: bool,
    const_cse: bool,
    const_hoist: bool,
    fold_interleaved: bool,
) -> Result<bool, String> {
    let mut changed_any = false;
    let debug_rounds = std::env::var("ZEOLITE_DEBUG_GREEDY_ROUNDS").is_ok();
    for round in 0..max_iterations {
        // the OperationFolder's constant CSE (GreedyPatternRewrite
        // Driver.cpp:845-858 — insertKnownConstant at worklist
        // population: a duplicate constant's uses are replaced with
        // the existing one, the duplicate dies). CONST-ONLY — the
        // folder never touches non-ConstantLike ops. SITE-SCOPED: the
        // reference's drivers are NOT uniform here (the zdec2 stage
        // deltas pin batch-op-processing's site keeping duplicate
        // scalar consts alive where the css site's own lit output
        // merges the FQ bound consts) — only the sites whose
        // reference driver demonstrably merges pass const_cse=true
        if const_cse {
            changed_any |= cse_constants(ctx, block);
        }
        // the FULL population behavior (insertKnownConstant's hoist
        // arm included — FoldUtils.cpp:155-166): also SITE-SCOPED,
        // pinned by the sites whose reference lit output shows the
        // hoisted const block (convert-pad-to-concat's multi-axis
        // CHECK-DAG sets)
        if const_hoist {
            changed_any |= const_folder_population(ctx, block);
        }
        let relevant = collect_ops_for_patterns(ctx, block, &patterns);
        // THE FOLD RETIMING (the compiler-followups round): the pinned
        // MLIR's processWorklist folds each op AS IT IS POPPED — a
        // successful rewrite's fresh products fold before the older
        // ops are matched (GreedyPatternRewriteDriver.cpp:497-531,
        // the LFM r37 root). The round-based apply-then-fold-once
        // approximates this only when no mid-round fold is
        // match-relevant; the interleaved form sweeps the fold after
        // EVERY successful rewrite. The blob gates (corpus sha EXACT +
        // the qwen/ds blob walls + the LFM walk) are the
        // blob-neutrality evidence either way.
        let changed = if fold_interleaved {
            apply_patterns_fold_interleaved(ctx, block, &patterns, &relevant)?
        } else {
            apply_patterns(ctx, &patterns, &relevant)?
        };
        if !changed && !fold_on_entry {
            // fold-on-change mode: the pass entered at a canonicalizer's
            // fold fixed point — a no-change round means there is
            // nothing the rewrites created left to fold.
            break;
        }
        // mlir's `applyPatternsAndFoldGreedily` — the function the vpux
        // walk_utils `applyPatternsGreedily` calls — folds operations
        // as part of the worklist processing (GreedyPatternRewriteDriver
        // tryToFold; the "AndFold" in the name). The substrate's fold
        // surface is the shared try_fold table (the same hooks the
        // canonicalizer runs). ROUND-7: without this the trivial Slice
        // OptimizeExpandSlice creates at the second OSE site stays
        // alive where the reference's driver folds it (the member-281
        // Slice 4->0).
        let mut folded = false;
        for op in ctx.walk_block(block) {
            if ctx.op(op).block.is_none() {
                continue;
            }
            folded |= crate::vpux::passes::canonicalizer::try_fold(ctx, op)?;
        }
        if !changed && !folded {
            break;
        }
        if debug_rounds {
            let ddq = ctx
                .walk_block(block)
                .into_iter()
                .filter(|&o| {
                    ctx.op(o).name == crate::vpux::ir::OpName::new("IE", "DynamicDequantize")
                })
                .count();
            eprintln!(
                "greedy round {round}: changed={changed} folded={folded} live_ops={} ddq={ddq}",
                ctx.walk_block(block).len()
            );
        }
        changed_any = true;
        run_local_dce(ctx, block);
    }
    Ok(changed_any)
}

// ---------------------------------------------------------------------------
// CSE — mlir::createCSEPass (llvm mlir/lib/Transforms/CSE.cpp). The
// reference pipeline inserts CSE between IE passes; its observable effect
// (which duplicate ops get folded into which) is byte-relevant, so the
// semantics are transcribed: a pre-order walk maintaining a map from
// (name, attrs, operands, result types) hash to the FIRST equivalent op;
// on hash collision a structural equality check gates the replacement.
// ---------------------------------------------------------------------------

/// CSE.cpp simpleOperationEquals — same name, same operands, same
/// attributes, same result types (after the hash-key comparison).
fn ops_equivalent(ctx: &IrContext, a: OpId, b: OpId) -> bool {
    let (oa, ob) = (ctx.op(a), ctx.op(b));
    oa.name == ob.name
        && oa.operands == ob.operands
        && oa.attrs == ob.attrs
        && oa.results.len() == ob.results.len()
        && oa
            .results
            .iter()
            .zip(ob.results.iter())
            .all(|(&ra, &rb)| ctx.value(ra).ty == ctx.value(rb).ty)
}

/// The CSE hash key: name + attrs + operand ids + result types (CSE.cpp
/// OperationHasher — attributes and operands hashed structurally).
/// PERF (the stage30-zdec6 compile-perf round): the Bytes attr's Debug
/// print materializes the WHOLE const payload (zdec2's embedding table
/// is ~600 KB — megabytes of formatted string per op, ~25 ms per CSE
/// run); the key is only a HASH BUCKET — equivalence is decided by
/// ops_equivalent's exact attr compare — so the payload rides a
/// deterministic length+hash fingerprint instead (equal attrs always
/// produce equal fingerprints; a collision merely costs one rejected
/// ops_equivalent check).
fn bytes_fingerprint(b: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    b.len().hash(&mut h);
    b.hash(&mut h);
    h.finish()
}

fn attr_key(v: &crate::vpux::ir::Attribute) -> String {
    match v {
        // MILE-46 round 3: a lazy Window fingerprints its RANGE — the
        // same bytes the materialized copy would carry, so the pattern
        // drivers' key partitions are byte-identical under laziness.
        crate::vpux::ir::Attribute::Bytes(b) => {
            format!("Bytes#{:016x}#{}", bytes_fingerprint(b), b.len())
        }
        crate::vpux::ir::Attribute::Window { base, start, len } => {
            format!(
                "Bytes#{:016x}#{}",
                bytes_fingerprint(&base[*start..*start + *len]),
                *len
            )
        }
        crate::vpux::ir::Attribute::Array(items) => {
            let inner: Vec<String> = items.iter().map(attr_key).collect();
            format!("[{}]", inner.join(","))
        }
        other => format!("{other:?}"),
    }
}

fn cse_key(ctx: &IrContext, op: OpId) -> String {
    use std::fmt::Write as _;
    let od = ctx.op(op);
    let mut key = format!("{}", od.name);
    for (k, v) in &od.attrs {
        let _ = write!(key, "|{k}={}", attr_key(v));
    }
    for &o in &od.operands {
        let _ = write!(key, "|{o:?}");
    }
    for &r in &od.results {
        let _ = write!(key, "|{:?}", ctx.value(r).ty);
    }
    key
}

/// The greedy driver's OperationFolder constant CSE: walk pre-order,
/// replace uses of later DUPLICATE const.Declares with the first
/// equivalent one (same content, same type — ops_equivalent), local
/// DCE for the orphans. Only ConstantLike ops (const.Declare on this
/// substrate); non-constant CSE is the separate CSE pipeline pass.
fn cse_constants(ctx: &mut IrContext, block: crate::vpux::ir::BlockId) -> bool {
    use std::collections::HashMap;
    let mut map: HashMap<String, OpId> = HashMap::new();
    let ops = ctx.walk_block(block);
    let mut changed = false;
    for op in ops {
        if ctx.op(op).name != OpName::new("const", "Declare") {
            continue;
        }
        let key = cse_key(ctx, op);
        match map.get(&key) {
            Some(&first) => {
                if ops_equivalent(ctx, first, op) {
                    let pairs: Vec<(crate::vpux::ir::ValueId, crate::vpux::ir::ValueId)> = ctx
                        .op(op)
                        .results
                        .iter()
                        .zip(ctx.op(first).results.iter())
                        .map(|(a, b)| (*a, *b))
                        .collect();
                    for (old, new) in pairs {
                        ctx.replace_all_uses_with(old, new);
                    }
                    changed = true;
                }
            }
            None => {
                map.insert(key, op);
            }
        }
    }
    if changed {
        run_local_dce(ctx, block);
    }
    changed
}

/// OperationFolder::insertKnownConstant over one worklist-population
/// walk (FoldUtils.cpp:113-166): pre-order; a const.Declare EQUIVALENT
/// to an already-uniqued one (same content + result type — the CSE key
/// is dialect/value/type) has its uses replaced with the existing one
/// and dies; otherwise the const is REGISTERED and — when it does not
/// already sit at the block front directly behind another registered
/// constant — MOVED to the block front (the folder's constant-hoist;
/// mlir's moves take effect immediately, so later walk elements see
/// the updated order — this walk keeps the pre-move snapshot order
/// and evaluates each element's position in the CURRENT block).
fn const_folder_population(ctx: &mut IrContext, block: crate::vpux::ir::BlockId) -> bool {
    use std::collections::{HashMap, HashSet};
    let ops = ctx.walk_block(block);
    let mut uniqued: HashMap<String, OpId> = HashMap::new();
    let mut registered: HashSet<OpId> = HashSet::new();
    let mut replaced = false;
    let mut moved = false;
    for op in ops {
        if ctx.op(op).name != OpName::new("const", "Declare") {
            continue;
        }
        if !op_is_live(ctx, op) {
            continue;
        }
        let key = cse_key(ctx, op);
        if let Some(&first) = uniqued.get(&key) {
            if ops_equivalent(ctx, first, op) {
                // FoldUtils.cpp:148-152 — replaceOp(op, folderConstOp's
                // results); the duplicate dies via the DCE sweep below
                let pairs: Vec<(crate::vpux::ir::ValueId, crate::vpux::ir::ValueId)> = ctx
                    .op(op)
                    .results
                    .iter()
                    .zip(ctx.op(first).results.iter())
                    .map(|(a, b)| (*a, *b))
                    .collect();
                for (old, new) in pairs {
                    ctx.replace_all_uses_with(old, new);
                }
                replaced = true;
                continue;
            }
        }
        uniqued.insert(key, op);
        registered.insert(op);
        // FoldUtils.cpp:155-166 — the hoist arm: a registered constant
        // not at the insertion block's front with a
        // non-folder-registered predecessor moves to the front
        let ops_vec = &ctx.blocks[block.0 as usize].ops;
        if let Some(pos) = ops_vec.iter().position(|&o| o == op) {
            if pos > 0 && !registered.contains(&ops_vec[pos - 1]) {
                ctx.blocks[block.0 as usize].ops.remove(pos);
                ctx.blocks[block.0 as usize].ops.insert(0, op);
                moved = true;
            }
        }
    }
    if replaced {
        run_local_dce(ctx, block);
    }
    replaced || moved
}

/// mlir::CSEPass::runOnOperation for the single-block function body: walk
/// pre-order, replace uses of later duplicates with the first equivalent
/// op, run local DCE for the orphans (CSE.cpp:178-246 — the reference's
/// dead-op elimination is the same shape as walk_utils' runLocalDCE).
pub fn run_cse(ctx: &mut IrContext, block: crate::vpux::ir::BlockId) -> bool {
    use std::collections::HashMap;
    let mut map: HashMap<String, OpId> = HashMap::new();
    let ops = ctx.walk_block(block);
    let mut changed = false;
    for op in ops {
        if ctx.op(op).name == OpName::new("func", "return") {
            continue;
        }
        let key = cse_key(ctx, op);
        match map.get(&key) {
            Some(&first) => {
                if ops_equivalent(ctx, first, op) {
                    // inline replacement (CSE.cpp replaces uses during the
                    // traversal, so later ops see the updated operands)
                    let pairs: Vec<(crate::vpux::ir::ValueId, crate::vpux::ir::ValueId)> = ctx
                        .op(op)
                        .results
                        .iter()
                        .zip(ctx.op(first).results.iter())
                        .map(|(a, b)| (*a, *b))
                        .collect();
                    for (old, new) in pairs {
                        ctx.replace_all_uses_with(old, new);
                    }
                    changed = true;
                }
            }
            None => {
                map.insert(key, op);
            }
        }
    }
    if changed {
        run_local_dce(ctx, block);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::rewriter::RewritePattern;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, ValueId};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    struct FuseSwish;
    impl RewritePattern for FuseSwish {
        fn name(&self) -> &'static str {
            "test.swish-fusion"
        }
        fn reference(&self) -> &'static str {
            "swish_fusion.cpp:42-96 (test transcription)"
        }
        fn root_op(&self) -> Option<OpName> {
            Some(OpName::new("IE", "Multiply"))
        }
        fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
            let od = rw.ctx.op(op);
            if od.name != OpName::new("IE", "Multiply") || od.operands.len() != 2 {
                return Ok(false);
            }
            let (i1, i2) = (od.operands[0], od.operands[1]);
            let (sig, other) = if rw
                .ctx
                .defining_op(i1)
                .map(|o| rw.ctx.op(o).name.op == "Sigmoid")
                .unwrap_or(false)
            {
                (i1, i2)
            } else if rw
                .ctx
                .defining_op(i2)
                .map(|o| rw.ctx.op(o).name.op == "Sigmoid")
                .unwrap_or(false)
            {
                (i2, i1)
            } else {
                return Ok(false);
            };
            let sig_op = rw.ctx.defining_op(sig).unwrap();
            let sig_input = rw.ctx.op(sig_op).operands[0];
            if sig_input != other {
                return Ok(false);
            }
            let swish = rw.create_before(
                op,
                OpName::new("IE", "Swish"),
                vec![sig_input],
                vec![f16(vec![2, 3])],
            );
            let res = rw.ctx.op(swish).results[0];
            rw.replace_op(op, &[res]);
            Ok(true)
        }
    }

    #[test]
    fn collect_apply_and_dce() {
        // sigmoid(x); multiply(x, sigmoid) -> swish; the sigmoid is
        // orphaned and must be DCE'd (walk_utils.cpp:65-68 + runLocalDCE).
        // The final result is returned so the chain is live.
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let _ = f;
            body
        };
        let (x, sig, mul) = {
            let mut b = OpBuilder::new(&mut ctx);
            let x = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![2, 3])],
                body,
            );
            let xv = b.ctx().op(x).results[0];
            let sig = b.create(
                OpName::new("IE", "Sigmoid"),
                vec![xv],
                vec![f16(vec![2, 3])],
                body,
            );
            let sv = b.ctx().op(sig).results[0];
            let mul = b.create(
                OpName::new("IE", "Multiply"),
                vec![xv, sv],
                vec![f16(vec![2, 3])],
                body,
            );
            let mv = b.ctx().op(mul).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
            (x, sig, mul)
        };
        let mut set = PatternSet::new();
        set.add(Box::new(FuseSwish));
        let changed = collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(changed);
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(),
                "IE.Swish".to_string(),
                "func.return".to_string()
            ],
            "sigmoid must be fused + DCE'd"
        );
        assert!(!op_is_live(&ctx, sig));
        let _ = (x, mul);
    }

    #[test]
    fn cse_dedups_identical_ops() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let _ = f;
            body
        };
        let (r1, r2) = {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(OpName::new("IE", "Add"), vec![], vec![f16(vec![4])], body);
            let av = b.ctx().op(a).results[0];
            let r1 = b.create(
                OpName::new("IE", "ReLU"),
                vec![av],
                vec![f16(vec![4])],
                body,
            );
            let r2 = b.create(
                OpName::new("IE", "ReLU"),
                vec![av],
                vec![f16(vec![4])],
                body,
            );
            (r1, r2)
        };
        // a user of each so neither ReLU is trivially dead pre-CSE
        let (_u1, _u2v) = {
            let mut b = OpBuilder::new(&mut ctx);
            let v1 = b.ctx().op(r1).results[0];
            let v2 = b.ctx().op(r2).results[0];
            let u1 = b.create(
                OpName::new("IE", "Sigmoid"),
                vec![v1],
                vec![f16(vec![4])],
                body,
            );
            let u2 = b.create(
                OpName::new("IE", "Sigmoid"),
                vec![v2],
                vec![f16(vec![4])],
                body,
            );
            let u2v = b.ctx().op(u2).results[0];
            b.create(OpName::new("func", "return"), vec![u2v], vec![], body);
            (u1, u2v)
        };
        assert!(run_cse(&mut ctx, body));
        let relus = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "ReLU")
            .count();
        let sigmoids = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "Sigmoid")
            .count();
        // one ReLU remains; both sigmoid users now read it (they are
        // themselves CSE'd — same operands after replacement)
        assert_eq!(relus, 1);
        assert_eq!(sigmoids, 1);
        // the surviving sigmoid reads the surviving relu
        let relu = ctx
            .walk_block(body)
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "ReLU")
            .unwrap();
        let sig: OpId = ctx
            .walk_block(body)
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "Sigmoid")
            .unwrap();
        assert_eq!(ctx.op(sig).operands, vec![ctx.op(relu).results[0]]);
        // and the return's operand chain is intact — the return reads
        // the SURVIVING sigmoid (u2 was deduped away)
        let ret = ctx
            .walk_block(body)
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(ctx.op(ret).operands, vec![ctx.op(sig).results[0]]);
    }

    #[test]
    fn cse_keeps_distinct_attrs() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let _ = f;
            body
        };
        let ops = {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(OpName::new("IE", "Add"), vec![], vec![f16(vec![4])], body);
            let av = b.ctx().op(a).results[0];
            let m1 = b.create(
                OpName::new("IE", "Multiply"),
                vec![av, av],
                vec![f16(vec![4])],
                body,
            );
            let m2 = b.create(
                OpName::new("IE", "Multiply"),
                vec![av, av],
                vec![f16(vec![4])],
                body,
            );
            b.ctx().set_attr(
                m1,
                "auto_broadcast",
                crate::vpux::ir::Attribute::Opaque("NUMPY".into()),
            );
            b.ctx().set_attr(
                m2,
                "auto_broadcast",
                crate::vpux::ir::Attribute::Opaque("NONE".into()),
            );
            let m1v = b.ctx().op(m1).results[0];
            let m2v = b.ctx().op(m2).results[0];
            let u1 = b.create(
                OpName::new("IE", "Sigmoid"),
                vec![m1v],
                vec![f16(vec![4])],
                body,
            );
            let u2 = b.create(
                OpName::new("IE", "Sigmoid"),
                vec![m2v],
                vec![f16(vec![4])],
                body,
            );
            let u1v = b.ctx().op(u1).results[0];
            let u2v = b.ctx().op(u2).results[0];
            b.create(OpName::new("func", "return"), vec![u2v, u1v], vec![], body);
            (m1, m2)
        };
        assert!(!run_cse(&mut ctx, body), "different attrs must not CSE");
        assert!(op_is_live(&ctx, ops.0) && op_is_live(&ctx, ops.1));
        let _v: Vec<ValueId> = Vec::new();
    }
}
