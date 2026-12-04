//! ConcatRepeatingBlocksOutlining — the DECLINE analysis (mile-22).
//!
//! Reference: dialect/VPU/transforms/passes/concat_repeating_blocks_outlining.cpp
//! (813 l) @ 0ce4ad625. The pass wraps concat-input repeating blocks into
//! outlined functions; on the LLM graph (and every corpus entry) the
//! reference's own member is a NO-OP — dump-pinned (ds21-crbo-after.ir is
//! byte-identical to ds21-dhw-entry.ir modulo the dump header; zdec3's
//! dump pairs on zdec2's 2 Concats). The old no-op proof
//! (`AbsentOp("VPU","Concat")`) breaks the moment a graph CARRIES Concats
//! (the LLM graph: 170), so the proof must encode the reference's own
//! DECLINE conditions instead — `ConcatOutliner::getOutliningInstances`
//! returning `{}` (concat_repeating_blocks_outlining.cpp:546-549, "Found
//! no candidate instances" → safeRunOnModule returns without touching
//! the IR).
//!
//! The outliner's empty-exit has exactly two gates
//! (:69-105):
//!   1. every Concat's input branches fail `areInputBranchesValid`
//!      (:262-286) — fewer than two branches, or some branch carries
//!      fewer than `minSeqLength` compute ops (non-constant, non-pure-
//!      view) — leaving `inputBranchesVec` EMPTY; or
//!   2. `isBeneficialForConcatRepeatingBlocksOutlining` (:132-144)
//!      declines: `all_of` over `inputBranchesVec` says every surviving
//!      branch-set is a small (≤ `sdpaHeadThreshold`) all-SDPA set —
//!      the vacuous-true `all_of` over the EMPTY vector of gate 1 makes
//!      this the decline's own backstop.
//!
//! This module translates the analysis 1:1 (the branch finder's level
//! walk, the validity count, the SDPA shapes and the beneficial check)
//! so the no-op proof is a run-time PREDICATE over the module — checked,
//! not assumed. If a future graph would make the reference OUTLINE, the
//! predicate breaks loudly (the createOutliningInstance / wrap / validate
//! chain :351-494, :560-656 is the untranslated firing body).
//!
//! The 40XX DefaultHW configuration (NPU40XX/dialect/VPU/transforms/
//! pipelines.cpp:108-113 with the pipelines_options.hpp defaults):
//!   minSeqLength = 5  (concat-repeating-block-outlining-min-seq-length,
//!                      pipelines_options.hpp:160-163, cl::init(5))
//!   sdpaMinSeqLength = 4 (:165-170), sdpaHeadThreshold = 8 (:171-174)
//!   enableSdpaMinSeqLength = arch > NPU50XX (:540) — FALSE on NPU40XX,
//!     so `minForBranch` is always `minSeqLength` here; the SDPA arm is
//!     translated anyway (cited) for the archs that take it.

use std::collections::BTreeMap;

use crate::vpux::ir::{IrContext, OpId, OpName};

/// concat-repeating-block-outlining-min-seq-length (cl::init(5)).
const MIN_SEQ_LENGTH: i64 = 5;
/// concat-repeating-block-outlining-sdpa-min-seq-length (cl::init(4)).
const SDPA_MIN_SEQ_LENGTH: i64 = 4;
/// concat-repeating-block-outlining-sdpa-head-threshold (cl::init(8)).
const SDPA_HEAD_THRESHOLD: usize = 8;
/// config::getArch(moduleOp) > config::ArchKind::NPU50XX (:540) — the
/// NPU40XX DefaultHW pipeline this walk mirrors is below the threshold.
const ENABLE_SDPA_MIN_SEQ_LENGTH: bool = false;
/// The arbitrary loop guard (:223).
const MAX_NUM_LEVELS: usize = 100;

/// VPU::isConstantLikeOp (outlining_utils.cpp:38-40): the ConstantLike
/// trait (const.Declare / const.MultiDeclare — const/ops.td:31/:386)
/// or isConstOperandOp (:19-35: StorageElementTable /
/// DataPointerTable / ZeroPointTable / const.Declare, or a
/// GroupedViewLike whose operands are all const-operand).
fn is_constant_like_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    if od.name.dialect == "const" {
        // Const_DeclareOp / Const_MultiDeclareOp carry ConstantLike.
        return true;
    }
    is_const_operand_op(ctx, op)
}

fn is_const_operand_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    if od.name == OpName::new("VPU", "StorageElementTable")
        || od.name == OpName::new("VPU", "DataPointerTable")
        || od.name == OpName::new("VPU", "ZeroPointTable")
        || od.name == OpName::new("const", "Declare")
    {
        return true;
    }
    // VPU::GroupedViewLikeOpInterface — GroupSparseTensor
    // (VPU/ops/data_movement.td def VPU_GroupSparseTensorOp).
    if od.name == OpName::new("VPU", "GroupSparseTensor") {
        return od.operands.iter().all(|&v| match ctx.defining_op(v) {
            None => true, // block argument
            Some(p) => is_const_operand_op(ctx, p),
        });
    }
    false
}

/// VPU::isPureViewOp (ops_interfaces.cpp:379-382): the ViewLike /
/// MultiView / GroupedView interface family. The VPU members (per the
/// tblgen VPU/ops/*.td trait lists): ViewLikeOpInterface — AffineReshape,
/// Concat, DistributedCast, Expand, GroupSparseTensor, LayoutCast,
/// PermuteCast, QuantizeCast, Reshape, ShapeCast, Slice, Split, Squeeze,
/// Unsqueeze; MultiViewOpInterface — UngroupSparseTensor. (The mlir
/// builtin ViewLikeOpInterface ops are not producible at this stage.)
fn is_pure_view_op(name: &OpName) -> bool {
    name.dialect == "VPU"
        && matches!(
            name.op.as_str(),
            "AffineReshape"
                | "Concat"
                | "DistributedCast"
                | "Expand"
                | "GroupSparseTensor"
                | "LayoutCast"
                | "PermuteCast"
                | "QuantizeCast"
                | "Reshape"
                | "ShapeCast"
                | "Slice"
                | "Split"
                | "Squeeze"
                | "Unsqueeze"
                | "UngroupSparseTensor"
        )
}

/// vpux::hashOperation (utils/hash.cpp:12-19): name + discardable attr
/// dictionary + result types + properties + operand TYPES (values not
/// identities). The substrate folds properties into the attr map; the
/// key is used only for the pairwise branch comparison (:240), so any
/// injective rendering is faithful.
fn op_structure_key(ctx: &IrContext, op: OpId) -> String {
    let od = ctx.op(op);
    let result_types: Vec<String> = od
        .results
        .iter()
        .map(|&r| format!("{:?}", ctx.value(r).ty))
        .collect();
    let operand_types: Vec<String> = od
        .operands
        .iter()
        .map(|&v| format!("{:?}", ctx.value_type(v)))
        .collect();
    format!(
        "{:?}|{:?}|{:?}|{:?}",
        od.name, od.attrs, result_types, operand_types
    )
}

/// The level-0/level-N parent filter (:156-170): not constant-like,
/// exactly one result, and that result has exactly one use. (An
/// operand's defining op always carries ≥1 result; `getResult(0)`
/// would be invalid otherwise, so the >1 check is the whole result
/// condition.)
fn is_parent_op_valid(ctx: &IrContext, parent: OpId) -> bool {
    if is_constant_like_op(ctx, parent) {
        return false;
    }
    let od = ctx.op(parent);
    if od.results.len() != 1 {
        return false;
    }
    ctx.value(od.results[0]).uses.len() == 1
}

/// One input branch: level → the ops found at that level
/// (`InputBranch = std::unordered_map<size_t, SmallVector<Operation*>>`).
/// BTreeMap: deterministic iteration (the C++ unordered_map's iteration
/// order only feeds the size-agnostic count and the any_of scans, both
/// order-independent).
type InputBranch = BTreeMap<usize, Vec<OpId>>;

/// findParallelRepeatingBranches (:152-260) — the level walk. Faithful
/// to the C++ control flow including the operator[]-inserts-empty
/// semantics (a missing level ≡ an empty level for every read the
/// decline path makes) and the two break shapes:
///   - the FIRST branch's level empty → break WITHOUT erasing (other
///     branches keep — and count — their level entries);
///   - any branch differing (level size or pairwise hashOperation) →
///     eraseLevel from every branch, then break.
fn find_parallel_repeating_branches(ctx: &IrContext, concat: OpId) -> Vec<InputBranch> {
    let operands = ctx.op(concat).operands.clone();
    let num_concat_inputs = operands.len();
    let mut input_branches: Vec<InputBranch> = (0..num_concat_inputs).map(|_| BTreeMap::new()).collect();

    // level 0 — the concat's own operand producers (:193-211). A parent
    // reused by an earlier input is inserted once (the front-equality
    // check :200-208).
    for (input_idx, &v) in operands.iter().enumerate() {
        let Some(parent) = ctx.defining_op(v) else {
            continue;
        };
        if !is_parent_op_valid(ctx, parent) {
            continue;
        }
        let is_parent_op_reused = input_branches.iter().any(|branch| {
            branch
                .get(&0)
                .is_some_and(|level| !level.is_empty() && level[0] == parent)
        });
        if is_parent_op_reused {
            continue;
        }
        input_branches[input_idx].entry(0).or_default().push(parent);
    }

    // (:213-220) drop the inputs that found nothing; all-empty → no
    // branches at all.
    input_branches.retain(|branch| !branch.is_empty());
    if input_branches.is_empty() {
        return Vec::new();
    }

    // (:226-252) the level walk.
    let mut level = 1usize;
    while level < MAX_NUM_LEVELS {
        // tryToAddLevel (:171-183): every operand producer of the
        // previous level's ops joins its own branch's level. No
        // cross-branch dedup and no within-level dedup — duplicates
        // accumulate exactly as the SmallVector push_backs do.
        for branch in &mut input_branches {
            if let Some(prev_ops) = branch.get(&(level - 1)).cloned() {
                for op in prev_ops {
                    let op_operands = ctx.op(op).operands.clone();
                    for input in op_operands {
                        if let Some(parent) = ctx.defining_op(input) {
                            if !is_parent_op_valid(ctx, parent) {
                                continue;
                            }
                            branch.entry(level).or_default().push(parent);
                        }
                    }
                }
            }
        }

        // (:229-232) the first branch's level empty → break, keeping
        // the other branches' entries at this level.
        if input_branches[0]
            .get(&level)
            .is_none_or(|l| l.is_empty())
        {
            break;
        }

        // (:234-249) anyBranchDiffers: level size or pairwise
        // hashOperation mismatch vs the first branch (a missing level
        // reads as size 0 — the operator[] insert).
        let first_level = input_branches[0].get(&level).unwrap().clone();
        let any_branch_differs = input_branches[1..].iter().any(|branch| {
            let Some(l) = branch.get(&level) else {
                return true;
            };
            if l.len() != first_level.len() {
                return true;
            }
            l.iter()
                .zip(first_level.iter())
                .any(|(a, b)| op_structure_key(ctx, *a) != op_structure_key(ctx, *b))
        });
        if any_branch_differs {
            for branch in &mut input_branches {
                branch.remove(&level);
            }
            break;
        }

        level += 1;
    }

    input_branches
}

/// isSDPASoftMax (:108-117): a SoftMax whose input is an
/// NCE.Convolution result with an NCE.Convolution user.
fn is_sdpa_softmax(ctx: &IrContext, softmax: OpId) -> bool {
    let Some(&input) = ctx.op(softmax).operands.first() else {
        return false;
    };
    let Some(def) = ctx.defining_op(input) else {
        return false;
    };
    if ctx.op(def).name != OpName::new("VPU", "NCE.Convolution") {
        return false;
    }
    ctx.value(input)
        .uses
        .iter()
        .any(|u| ctx.op(u.op).name == OpName::new("VPU", "NCE.Convolution"))
}

/// isSDPAPattern (:119-130): any op of any level is an SDPA SoftMax.
fn is_sdpa_pattern(ctx: &IrContext, branch: &InputBranch) -> bool {
    branch.values().flatten().any(|&op| {
        ctx.op(op).name == OpName::new("VPU", "SoftMax") && is_sdpa_softmax(ctx, op)
    })
}

/// areInputBranchesValid (:262-286): ≥2 branches and every branch at
/// least `minForBranch` compute ops (non-constant-like, non-pure-view),
/// counted over ALL levels — including the levels kept by the
/// empty-first-branch break.
fn are_input_branches_valid(ctx: &IrContext, input_branches: &[InputBranch]) -> bool {
    if input_branches.len() < 2 {
        return false;
    }
    for input_branch in input_branches {
        let mut num_compute_ops = 0i64;
        for operations in input_branch.values() {
            for &op in operations {
                if !is_constant_like_op(ctx, op) && !is_pure_view_op(&ctx.op(op).name) {
                    num_compute_ops += 1;
                }
            }
        }
        let min_for_branch = if ENABLE_SDPA_MIN_SEQ_LENGTH && is_sdpa_pattern(ctx, input_branch) {
            SDPA_MIN_SEQ_LENGTH
        } else {
            MIN_SEQ_LENGTH
        };
        if num_compute_ops < min_for_branch {
            return false;
        }
    }
    true
}

/// isBeneficialForConcatRepeatingBlocksOutlining (:132-144): NOT
/// beneficial iff every branch-set is small (≤ sdpaHeadThreshold) and
/// all-SDPA. `all_of` over an EMPTY inputBranchesVec is vacuously true
/// — the gate-1 backstop that makes the no-concat-survivors case a
/// decline.
fn is_beneficial_for_crbo(ctx: &IrContext, input_branches_vec: &[Vec<InputBranch>]) -> bool {
    let all_concats_match_small_sdpa_pattern = input_branches_vec.iter().all(|branches| {
        branches.len() <= SDPA_HEAD_THRESHOLD
            && branches
                .iter()
                .all(|branch| is_sdpa_pattern(ctx, branch))
    });
    !all_concats_match_small_sdpa_pattern
}

/// THE NO-OP PREDICATE — `ConcatOutliner::getOutliningInstances` returns
/// `{}` on this module (the reference's own decline, :546-549): every
/// Concat's branches are invalid, or the beneficial check declines the
/// surviving sets. `false` = the outliner WOULD create instances — the
/// firing body (:351-494 createOutliningInstance / wrapRemainingOps and
/// :560-656 validateOutliningInstances, whose own failure exits are a
/// further untranslated no-op class) is the loud translation debt.
pub fn crbo_outliner_finds_no_instances(ctx: &IrContext) -> bool {
    // safeRunOnModule (:536-545) walks the MAIN function's ops; the
    // substrate's network body is the single func.func region.
    let Some(main_func) = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .find(|&o| ctx.op(o).name == OpName::new("func", "func"))
    else {
        // No function — nothing to outline (net::getMainFunc would
        // have thrown; the walk never reaches here on a real graph).
        return true;
    };
    let body = ctx.exec_body_block(main_func);
    // getOps<VPU::ConcatOp> — the function region's direct ops (no
    // nested regions exist at this stage; the recursive walk matches).
    let mut input_branches_vec: Vec<Vec<InputBranch>> = Vec::new();
    for &concat in &ctx.walk_block(body) {
        if ctx.op(concat).name != OpName::new("VPU", "Concat") {
            continue;
        }
        let input_branches = find_parallel_repeating_branches(ctx, concat);
        if !are_input_branches_valid(ctx, &input_branches) {
            continue;
        }
        input_branches_vec.push(input_branches);
    }
    // getOutliningInstances returns {} exactly when the beneficial
    // check declines (:86-89) — and the vacuous all_of over an empty
    // inputBranchesVec declines, so "no valid branch-set" is covered.
    !is_beneficial_for_crbo(ctx, &input_branches_vec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::{
        Attribute, BlockId, DimsOrder, ElemType, MemoryKind, NdType, OpBuilder, Shape, ValueId,
    };

    fn f16_type(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape::new(shape),
            DimsOrder::from_num_dims(2),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// module > func.func > body; the builder closure builds the body,
    /// the predicate runs on the finished context.
    fn with_func<T>(f: impl FnOnce(&mut OpBuilder, BlockId) -> T) -> (IrContext, T) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let t = f(&mut b, body);
        (ctx, t)
    }

    fn multiply(b: &mut OpBuilder, body: BlockId, a: ValueId, c: ValueId, ty: &NdType) -> ValueId {
        let m = b.create(
            OpName::new("VPU", "Multiply"),
            vec![a, c],
            vec![ty.clone()],
            body,
        );
        b.ctx().op(m).results[0]
    }

    /// A concat of two single-use Slice parents — the repeating-branch
    /// walk stops at level 1 (different static offsets), both branches
    /// hold ONLY the pure-view Slice, 0 compute ops < 5 → invalid →
    /// the LLM graph's decline class.
    #[test]
    fn concat_of_view_slices_declines() {
        let (ctx, ()) = with_func(|b, body| {
            let src_ty = f16_type(vec![1, 8]);
            let arg = b.ctx().add_block_arg(body, src_ty.clone());
            let s1 = b.create(
                OpName::new("VPU", "Slice"),
                vec![arg],
                vec![src_ty.clone()],
                body,
            );
            b.ctx()
                .set_attr(s1, "static_offsets", Attribute::IntArray(vec![0, 0]));
            let s2 = b.create(
                OpName::new("VPU", "Slice"),
                vec![arg],
                vec![src_ty.clone()],
                body,
            );
            b.ctx()
                .set_attr(s2, "static_offsets", Attribute::IntArray(vec![0, 4]));
            let v1 = b.ctx().op(s1).results[0];
            let v2 = b.ctx().op(s2).results[0];
            let _concat = b.create(
                OpName::new("VPU", "Concat"),
                vec![v1, v2],
                vec![src_ty],
                body,
            );
        });
        assert!(crbo_outliner_finds_no_instances(&ctx));
    }

    /// Two IDENTICAL single-use compute ops into a concat — the levels
    /// match, but each branch carries 1 compute op; with minSeqLength
    /// = 5 that is < 5 → declines (the LLM-config arm; the beneficial
    /// backstop stays silent because branches exist).
    #[test]
    fn short_repeating_chain_declines_at_min_seq_length() {
        let (ctx, ()) = with_func(|b, body| {
            let src_ty = f16_type(vec![1, 2]);
            let arg = b.ctx().add_block_arg(body, src_ty.clone());
            let a = multiply(b, body, arg, arg, &src_ty);
            let c = multiply(b, body, arg, arg, &src_ty);
            let _concat = b.create(
                OpName::new("VPU", "Concat"),
                vec![a, c],
                vec![src_ty],
                body,
            );
        });
        assert!(crbo_outliner_finds_no_instances(&ctx));
    }

    /// A single concat input with a valid parent — one branch — is
    /// below the two-branch minimum (:263-265) → declines.
    #[test]
    fn single_branch_declines() {
        let (ctx, ()) = with_func(|b, body| {
            let src_ty = f16_type(vec![1, 2]);
            let arg = b.ctx().add_block_arg(body, src_ty.clone());
            let m = multiply(b, body, arg, arg, &src_ty);
            let _concat = b.create(
                OpName::new("VPU", "Concat"),
                vec![m],
                vec![src_ty],
                body,
            );
        });
        assert!(crbo_outliner_finds_no_instances(&ctx));
    }

    /// The FIRES arm: two identical 5-op compute chains into a concat
    /// would make the reference outline — the predicate must break
    /// loudly here (the untranslated firing body is the debt).
    #[test]
    fn long_repeating_chain_breaks_the_proof() {
        let (ctx, ()) = with_func(|b, body| {
            let src_ty = f16_type(vec![1, 2]);
            let arg = b.ctx().add_block_arg(body, src_ty.clone());
            let mk_chain = |b: &mut OpBuilder, start: ValueId| {
                let mut v = start;
                for _ in 0..5 {
                    v = multiply(b, body, v, arg, &src_ty);
                }
                v
            };
            let a = mk_chain(b, arg);
            let c = mk_chain(b, arg);
            let _concat = b.create(
                OpName::new("VPU", "Concat"),
                vec![a, c],
                vec![src_ty],
                body,
            );
        });
        assert!(!crbo_outliner_finds_no_instances(&ctx));
    }

    /// Multi-use parents are not branch roots (:166-168) — a concat of
    /// two reads of the SAME op has no branches at all.
    #[test]
    fn multi_use_parent_is_not_a_branch_root() {
        let (ctx, ()) = with_func(|b, body| {
            let src_ty = f16_type(vec![1, 2]);
            let arg = b.ctx().add_block_arg(body, src_ty.clone());
            let v = multiply(b, body, arg, arg, &src_ty);
            let _concat = b.create(
                OpName::new("VPU", "Concat"),
                vec![v, v],
                vec![src_ty],
                body,
            );
        });
        assert!(crbo_outliner_finds_no_instances(&ctx));
    }
}
