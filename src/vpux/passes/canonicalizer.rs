//! mlir.canonicalizer — llvm mlir/lib/Transforms/Canonicalizer.cpp +
//! the greedy rewrite driver (mlir/lib/Transforms/Utils/
//! GreedyPatternRewriteDriver.cpp), transcribed at the shape level onto
//! the substrate, carrying THE FOLD/CANONICALIZATION HOOKS the corpus
//! path exercises:
//!
//! - `IE::TransposeOp::getCanonicalizationPatterns` —
//!   `ConvertConstToAttr` (dialect/IE/IR/ops/transpose.cpp:120-152): the
//!   imported const-operand order folds into the `order_value` attr.
//!   The other three Transpose patterns (FuseTransposes :155-203,
//!   ConvertTrivialTransposeToReshape :290-330, CollapseMutualTransposes
//!   :331-386) are RECORDED GAPS — see HOOK_GAPS.
//! - the `fold` hooks transcribed for the createOrFold
//!   surface: `IE::ReshapeOp::fold` (reshape.cpp:123-137 — identity
//!   reshapes vanish, const inputs fold into reshaped const.Declares)
//!   and `IE::ConvertOp::fold` (convert.cpp:59-68 — const inputs fold
//!   into casted consts). `IE::ReorderOp::fold` (reorder.cpp:73-85 —
//!   identity reorder + const reorder) rides along for the layout
//!   chain's output.
//! - trivially-dead op erasure (the greedy driver erases ops with no
//!   uses and no side effects — GreedyPatternRewriteDriver.cpp's
//!   `isOpTriviallyDead` seeding).
//!
//! Everything else (ReshapeOp's FuseReshapes/ConvertToAffineReshape,
//! the const-dialect dataflow folding, the per-op canonicalizers of the
//! other ~100 IE ops) remains the recorded wave-4/5 gap — the largest
//! remaining MLIR-infra surface (see the wave-4 report).
//!
//! Driver semantics: MLIR's greedy driver keeps a WORKLIST and re-adds
//! the users of changed ops (GreedyPatternRewriteDriver.cpp:436-478).
//! This substrate's form is a bounded fixpoint over full pre-order
//! walks (apply-until-no-change) — the same fixpoint for confluent
//! pattern sets; the worklist ORDER can differ when several patterns
//! match one op across rounds (recorded judgment; the corpus hooks are
//! non-overlapping).

use crate::vpux::dialect::ie;
use crate::vpux::dialect::vpu::ops as vpu_ops;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::{apply_patterns, collect_ops_for_patterns, run_local_dce};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The canonicalization patterns of the reference that are NOT wired
/// here — loud records (the pass runs without them, doing strictly less
/// than the reference at every pinned mlir.canonicalizer site).
pub const HOOK_GAPS: &[&str] = &[
    "IE.ConvertOp::getCanonicalizationPatterns (convert.cpp:51-56)",
    "the const-dialect dataflow folds + the per-op canonicalizers of the remaining IE ops",
    "IE.ScaleShiftOp::FuseScaleShifts (scale_shift.cpp:78-162, the const-content product fusion — no corpus chain carries two consecutive ScaleShifts)",
];

// ---------------------------------------------------------------------------
// IE.ScatterUpdateOp::ConvertConstToAttr (scatter_update.cpp:33-64)
// ---------------------------------------------------------------------------

// GQA11: the axis const operand folds into the axis_value attr (the
// raw-import 4-operand form → the post-canonicalizer 3-operand form;
// dump-pinned gqa-rawimport-BEFORE.ir vs gqa-mm2conv-BEFORE.ir).
struct ScatterUpdateConvertConstToAttr;

impl RewritePattern for ScatterUpdateConvertConstToAttr {
    fn name(&self) -> &'static str {
        "ScatterUpdateConvertConstToAttr"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/scatter_update.cpp:33-64"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScatterUpdate"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // :48-50 — already in attr form (axis operand dropped)
        if rw.ctx.op(op).operands.len() < 4 {
            return Ok(false);
        }
        let axis_const = rw.ctx.defining_op(rw.ctx.op(op).operands[3]);
        let Some(axis_const) = axis_const else {
            return Ok(false);
        };
        if rw.ctx.op(axis_const).name != OpName::new("const", "Declare") {
            return Ok(false);
        }
        // :56-58 — only splat axis constants
        let Some(bytes) = rw
            .ctx
            .get_attr(axis_const, "content_bytes")
            .and_then(|a| a.as_byte_slice())
        else {
            return Ok(false);
        };
        if bytes.len() != 8 {
            return Ok(false);
        }
        let axis = i64::from_le_bytes(bytes[..8].try_into().unwrap());
        // replaceOpWithNewOp<IE::ScatterUpdateOp>(type, input, indices,
        // updates, /*axis=*/nullptr, I64IntegerAttr(axis))
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("IE", "ScatterUpdate"),
            rw.ctx.op(op).operands[..3].to_vec(),
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = Some(loc);
        rw.ctx.set_attr(
            new,
            "axis_value",
            Attribute::Int {
                value: axis,
                width: 64,
            },
        );
        let new_result = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[new_result]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// IE.TransposeOp::ConvertConstToAttr (transpose.cpp:120-152)
// ---------------------------------------------------------------------------

/// quantize_cast.cpp:69-96 `FuseQuantizeCasts` — a CANONICALIZATION
/// PATTERN (registered through IE::QuantizeCastOp::getCanonicalization
/// Patterns): QC(QC(x, t2), t3) -> QC(x, t3), no type guard. Distinct
/// from the FOLD hook (try_fold's QuantizeCast arm): the greedy
/// pattern drivers only run op->fold, so a pass like
/// propagate-affine-reshape leaves adjacent QuantizeCast pairs for the
/// LATER canonicalizer to fuse (MoveLUTQuantizeCast's own CHECKed
/// output).
struct FuseQuantizeCasts;

impl RewritePattern for FuseQuantizeCasts {
    fn name(&self) -> &'static str {
        "FuseQuantizeCasts"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/quantize_cast.cpp:69-96"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "QuantizeCast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "QuantizeCast") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(def) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(def).name != OpName::new("IE", "QuantizeCast") {
            return Ok(false);
        }
        let inner_input = rw.ctx.op(def).operands[0];
        let dst = rw.ctx.get_attr(op, "dst_elem_type").cloned();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let collapsed = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("IE", "QuantizeCast"),
            vec![inner_input],
            vec![out_ty],
            Some(loc),
            crate::vpux::ir::InsertPos::Before(op),
        );
        if let Some(d) = dst {
            rw.ctx.set_attr(collapsed, "dst_elem_type", d);
        }
        let new_v = rw.ctx.op(collapsed).results[0];
        rw.replace_op(op, &[new_v]);
        Ok(true)
    }
}

/// mlir's commutative-operand sort (llvm mlir/lib/Transforms/Utils/
/// CommutativityUtils.cpp — the canonicalization pattern the
/// canonicalizer driver auto-registers for every op carrying the
/// `Commutative` trait): a CONSTANT operand (defined by an op with no
/// operands — const.Declare on this substrate) sinks to the LAST
/// position; everything else keeps its relative order. On this
/// substrate the Commutative IE ops are Add and Multiply (eltwise.td
/// :21 / the IE_MultiplyOp trait list) — the convert-subtract-to-add
/// lit output rides the reorder (`IE.Add(const, conv)` canonicalizes
/// to `IE.Add(conv, const)`). One ROOTED pattern per op (the drivers'
/// root filter stays intact — a root-less pattern disables it for the
/// whole set).
struct SortCommutativeOperands {
    op: OpName,
}

impl SortCommutativeOperands {
    fn add() -> Self {
        SortCommutativeOperands {
            op: OpName::new("IE", "Add"),
        }
    }
    fn multiply() -> Self {
        SortCommutativeOperands {
            op: OpName::new("IE", "Multiply"),
        }
    }
}

impl RewritePattern for SortCommutativeOperands {
    fn name(&self) -> &'static str {
        "SortCommutativeOperands"
    }
    fn reference(&self) -> &'static str {
        "llvm mlir/lib/Transforms/Utils/CommutativityUtils.cpp (the Commutative-trait canonicalization)"
    }
    fn benefit(&self) -> u32 {
        0
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.op.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.op {
            return Ok(false);
        }
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() != 2 {
            return Ok(false);
        }
        let is_const_defined = |v: crate::vpux::ir::ValueId| -> bool {
            rw.ctx
                .defining_op(v)
                .map(|d| {
                    rw.ctx.op(d).name == OpName::new("const", "Declare")
                        && rw.ctx.op(d).operands.is_empty()
                })
                .unwrap_or(false)
        };
        // the constant sinks; a non-const first operand is already
        // sorted (block args and op-defined values both key below a
        // constant in mlir's sort)
        if !is_const_defined(operands[0]) || is_const_defined(operands[1]) {
            return Ok(false);
        }
        // the swap through set_operand keeps the use lists' operand
        // indices coherent (two sequential sets would drop the second
        // value's use entry — hold the first operand in a temp)
        let tmp = operands[0];
        rw.ctx.set_operand(op, 0, operands[1]);
        rw.ctx.set_operand(op, 1, tmp);
        Ok(true)
    }
}

struct ConvertConstToAttr;

impl RewritePattern for ConvertConstToAttr {
    fn name(&self) -> &'static str {
        "ConvertConstToAttr"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/transpose.cpp:120-152"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        // :128-130 — already in attr form
        if rw.ctx.get_attr(op, "order").is_some() {
            return Ok(false);
        }
        let order = ie::transpose_get_order(rw.ctx, op)?;
        let in_ty = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        // replaceOpWithNewOp<IE::TransposeOp>(input, /*order=*/nullptr,
        // orderAttr) — same types, the order operand dropped
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let new = rw.create_before(
            op,
            ie::TRANSPOSE(),
            vec![rw.ctx.op(op).operands[0]],
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = Some(loc);
        rw.ctx.set_attr(new, "order", Attribute::IntArray(order));
        let _ = in_ty;
        // extendOpLoc(newOp, "const_to_attr")
        let base = rw.ctx.op(new).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new).loc = Some(format!("{base}.const_to_attr"));
        let new_result = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[new_result]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The fold hooks (the createOrFold surface, applied as canonicalizer
// folds): ReshapeOp::fold / ConvertOp::fold / ReorderOp::fold
// ---------------------------------------------------------------------------

/// Apply one op's `fold` if it fires; returns the replacement value.
/// (mlir OperationFolder: fold → replaceAllUsesWith + erase.) Shared
/// with the greedy driver (drivers::apply_patterns_greedily folds the
/// same surface — mlir's applyPatternsAndFoldGreedily, the function
/// the vpux walk_utils applyPatternsGreedily calls).
pub(crate) fn try_fold(ctx: &mut IrContext, op: OpId) -> Result<bool, String> {
    // PERF (the stage38-opt round): the match ran on
    // `name.to_string().as_str()` — a fresh String per fold ATTEMPT
    // (per op per canonicalizer iteration per pass, 32,598 attempts
    // on the zdec2 chain = 46.8M instructions of allocation). The
    // kind is computed from borrowed &strs before any ctx mutation —
    // the dispatch set is unchanged.
    #[derive(Clone, Copy, PartialEq)]
    enum FoldKind {
        Reshape,
        Convert,
        SubView,
        GenericReshape,
        PermuteCast,
        Reorder,
        Transpose,
        IePermuteCast,
        VpuPermuteCast,
        MemPermute,
        AffineReshape,
        Multiply,
        ConvertLike,
        Slice,
        StridedSlice,
        ShapeCast,
        VpuShapeCast,
        QuantizeCast,
        LayoutCast,
        IeSwish,
        FakeQuantize,
        VpuCopy,
        Other,
    }
    let kind = {
        let n = &ctx.op(op).name;
        match (n.dialect.as_str(), n.op.as_str()) {
            ("IE", "Reshape") => FoldKind::Reshape,
            ("IE", "Convert") => FoldKind::Convert,
            ("VPUIP", "SubView") => FoldKind::SubView,
            ("VPUIP", "GenericReshape") => FoldKind::GenericReshape,
            ("VPUIP", "PermuteCast") => FoldKind::PermuteCast,
            ("IE", "Reorder") => FoldKind::Reorder,
            ("IE", "Transpose") => FoldKind::Transpose,
            ("IE", "PermuteCast") => FoldKind::IePermuteCast,
            ("VPU", "PermuteCast") => FoldKind::VpuPermuteCast,
            ("IE", "MemPermute") => FoldKind::MemPermute,
            ("IE", "AffineReshape") => FoldKind::AffineReshape,
            ("IE", "Multiply") => FoldKind::Multiply,
            ("IE", "ConvertLike") => FoldKind::ConvertLike,
            ("IE", "Slice") => FoldKind::Slice,
            // strided_slice.cpp:131-144 — StridedSliceOp::fold: the
            // identity window (in type == out type) with no negative
            // stride folds to the input; the strides ATTR must be
            // present (the operand form declines — ConvertConstToAttr
            // stamps it first)
            ("IE", "StridedSlice") => FoldKind::StridedSlice,
            // VPU::SliceOp::fold (VPU/IR/ops/slice.cpp:149-161) — the
            // same two arms as the IE twin (identity + the
            // #const.SubView const half). MILE-24: the tiling band's
            // makeTile products (the tiled convs' weights/weights-table
            // Slices and EliminateConcat's full-coverage tile slices)
            // fold here — the dump-pinned end state carries const tiles
            // and direct tile feeds
            ("VPU", "Slice") => FoldKind::Slice,
            ("IE", "ShapeCast") => FoldKind::ShapeCast,
            ("VPU", "ShapeCast") => FoldKind::VpuShapeCast,
            ("IE", "QuantizeCast") => FoldKind::QuantizeCast,
            ("IE", "LayoutCast") => FoldKind::LayoutCast,
            // IE::SwishOp::getCanonicalizationPatterns — ConvertConstToAttr
            // (IE/IR/ops/swish.cpp:39-67): a Swish without beta_value is
            // re-created with the const-splat beta (or the 1.0 default)
            // folded into the F64Attr. MILE-27: the LLM graph's 28 silu
            // Swishes carry neither beta input nor attr — the pattern
            // stamps beta_value = 1.0 (the dump pin: every builtin_Swish
            // run carries attrs = [1.000000e+00], ds27-bufferize.ir)
            ("IE", "Swish") => FoldKind::IeSwish,
            ("IE", "FakeQuantize") => FoldKind::FakeQuantize,
            // VPU::CopyOp::fold (VPU/IR/ops/copy.cpp:155-161) — the
            // identity fold; the FuseCopies/EliminateCopyPairs
            // canonicalization patterns are registered in the pattern
            // set below (copy.cpp:258-262)
            ("VPU", "Copy") => FoldKind::VpuCopy,
            _ => FoldKind::Other,
        }
    };
    let results = ctx.op(op).results.clone();
    match kind {
        // reshape.cpp:123-137
        FoldKind::Reshape => {
            let input = ctx.op(op).operands[0];
            let in_ty = ctx.value(input).ty.clone();
            let out_ty = ctx.value(results[0]).ty.clone();
            // :125-127 — identity reshapes fold to the input
            if in_ty == out_ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // :129-132 — constant inputs fold into reshaped const.Declares
            if let Some(folded) = fold_const_declare(ctx, op, out_ty, "reshape") {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // convert.cpp:59-68
        FoldKind::Convert => {
            // GQA2 RECONCILE: IE.ConvertOp carries mlir's CastOpInterface
            // (IE/ops/data_type.td:24) — the interface's built-in identity
            // fold (mlir/lib/Interfaces/CastInterfaces.cpp, registered
            // through hasFolder=1) removes IDENTITY casts — plus the
            // IE-specific FuseConverts chain pattern (below). The
            // reference's member-89 ConvertPrecisionToI32 leaves
            // Convert(Convert(seqlens,si64),si32) pairs that EXACTLY these
            // folds collapse at the member-94 canonicalizer (dump-pinned:
            // gqa-i32-AFTER.ir carries the pair, the member-96 CSE AFTER
            // carries neither).
            let input = ctx.op(op).operands[0];
            let out_ty = ctx.value(results[0]).ty.clone();
            // the identity fold: in == out -> the input
            if ctx.value(input).ty == out_ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // the chain fold: FuseConverts (IE/rewriters/convert.td:16-22,
            // registered as "fuse-converts" through
            // registerConvertOpRewriters — convert.cpp:56) —
            // Convert(Convert(x, t1), t2) -> Convert(x, t2), no type
            // guard (the DRR pattern's own form; dump-pinned on the
            // member-89 pair Convert(seqlens,si64)+Convert(->si32) and
            // the Add_557 si64->f16 chain, both gone by member 96)
            if let Some(def) = ctx.defining_op(input) {
                if ctx.op(def).name == OpName::new("IE", "Convert") {
                    let inner_input = ctx.op(def).operands[0];
                    let dst = ctx.get_attr(op, "dst_elem_type").cloned();
                    let loc = ctx.op(op).loc.clone().unwrap_or_default();
                    let collapsed = crate::vpux::ir::create_op_at(
                        ctx,
                        OpName::new("IE", "Convert"),
                        vec![inner_input],
                        vec![out_ty],
                        Some(loc),
                        InsertPos::Before(op),
                    );
                    if let Some(d) = dst {
                        ctx.set_attr(collapsed, "dst_elem_type", d);
                    }
                    let new_v = ctx.op(collapsed).results[0];
                    ctx.replace_all_uses_with(results[0], new_v);
                    ctx.erase_op(op);
                    return Ok(true);
                }
            }
            if let Some(folded) =
                fold_const_declare(ctx, op, ctx.value(results[0]).ty.clone(), "convert")
            {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // mem_permute.cpp:733-745 MemPermuteOp::fold — the identity form
        // (same types + identity mem_perm) folds to the input; the const
        // half (ContentAttr memPermute) is the const-dialect fold surface
        // MNIST2 RECONCILE: the VPUIP view-op CONST folds — the
        // ConvertExpand product's SubView/GenericReshape/PermuteCast
        // chain over the shared zero const collapses onto the const's
        // own transformations (the reference's own Canonicalizer at
        // tail member 421; subview.cpp:447-459, generic_reshape.cpp:
        // 125-133, permute_cast.cpp:445-452). The IDENTITY arms are
        // deliberately NOT translated: this substrate's view results
        // carry None strides where the reference's carry explicit ones
        // (the m4/gqa-rot byte gates + the wave-8 pins are the
        // boundary — the reference's own identity folds decline on
        // those forms)
        // VPUIP::SubViewOp::fold's const arm (the identity arm is NOT
        // translated — the reference's type comparison carries the
        // SubView's explicit strides; this substrate's FuseConstants
        // subviews keep None strides on both sides, so a plain ==
        // over-fires — the m4 byte gate is the boundary)
        FoldKind::SubView => {
            if let Some(folded) = fold_const_subview(ctx, op) {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // VPUIP::GenericReshapeOp::fold's const arm — the bytes ride
        // unchanged; the shape re-bases (the identity arm is not
        // translated, same strides judgment as SubView above)
        FoldKind::GenericReshape => {
            // generic_reshape.cpp:125-133 — the identity arm FIRST
            // (getInput().getType() == getOutput().getType() => the
            // input). The full NdType comparison (strides encoding
            // included) is the faithful mirror of the reference's MLIR
            // memref equality: it fires exactly where the reference's
            // types match (the gqa gather reshape_output — β's owner:
            // the GatherDMA's [1,1,4,64] output followed by the
            // identity [1,1,4,64]->[1,1,4,64] reshape) and declines
            // wherever the reference's own strides differ (the m4
            // boundary forms the substrate's None-strides encoding
            // preserves).
            let in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
            let out_ty = ctx.value(results[0]).ty.clone();
            if in_ty == out_ty {
                ctx.replace_all_uses_with(results[0], ctx.op(op).operands[0]);
                ctx.erase_op(op);
                return Ok(true);
            }
            if let Some(folded) =
                fold_const_declare(ctx, op, ctx.value(results[0]).ty.clone(), "reshape")
            {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // VPUIP::PermuteCastOp::fold's const arm. MNIST2 RECONCILE: the
        // const arm is SPLAT-ONLY on this substrate (the zero-const
        // ConvertExpand product): every reference arm (layoutCast /
        // the fallback reshape+reorder / the trivial memPermute —
        // permute_cast.cpp:447-479) leaves a splat's bytes unchanged,
        // so the folded const is the type-order change over the same
        // window; a NON-splat const declines (the reference's own
        // per-arm data movement is the m4 chain's byte-verified form —
        // it keeps the unfolded op, the previously-gated state)
        FoldKind::PermuteCast => {
            if let Some(folded) = fold_const_declare_splat_permute(ctx, op) {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            // permute_cast.cpp:468-477 — the general const arm: the
            // memPermute transform over a NON-splat const (the trivial
            // permutation is the no-data-movement premise; the
            // splat arm above keeps the any-perm splat class)
            if let Some(folded) = fold_const_declare_mem_permute(ctx, op) {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // VPU/IR/ops/permute_cast.cpp:344-358 VPU::PermuteCastOp::fold —
        // the VPU twin of the const arm (the DefaultHW canonicalizers'
        // fold: the marshalling chains' dissolution ahead of ApplyTiling
        // — the LFM prefill's weights-scales band, the BT-54
        // const-rooted-chain root). The identity arm is NOT translated
        // (the substrate's None-strides boundary, the VPUIP arms'
        // judgment above).
        FoldKind::VpuPermuteCast => {
            if let Some(folded) = fold_const_declare_mem_permute(ctx, op) {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        FoldKind::MemPermute => {
            let input = ctx.op(op).operands[0];
            let identity_mem_perm =
                crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_mem_perm(
                    ctx, op,
                )
                .map(|p| p.is_identity())
                .unwrap_or(false);
            if ctx.value(input).ty == ctx.value(results[0]).ty && identity_mem_perm {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // affine_reshape.cpp:130-139 AffineReshapeOp::fold — "This op is
        // view-like, which means that if input and output type are
        // equal, it's a no-op." THE round-7 PAR-2 finding: the
        // reference's second PropagateAffineReshape moves the ACIS wrap
        // ARs through the downstream Adds/Slices until the inverse
        // pairs compose to identity — the greedy driver's fold
        // (applyPatternsAndFoldGreedily) then removes them (member-285
        // AR 57->47, 10 eliminated); our no-fold driver left 4 of them
        // standing as moved ".fused_with_other" forms.
        FoldKind::AffineReshape => {
            let input = ctx.op(op).operands[0];
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // affine_reshape.cpp:138-140 — the const half:
            // `attr.transform().affineReshape(dimMapping, shapeValue)`
            // appends #const.AffineReshape to the const's transform
            // list. BYTE JUDGMENT (the substrate's materialization):
            // a reshape's merge/split dim mapping preserves the
            // LINEAR element order (out idx = the same odometer over
            // the merged dims), so the window rides unchanged — the
            // fold is declined on PERMUTE-form mappings (groups not
            // forming the identity sequence 0..rank-1; those need the
            // reference's full materialization, recorded scoping).
            if let Some(folded) = fold_const_affine_reshape(ctx, op) {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // multiply.cpp:59-93 MultiplyOp::fold
        FoldKind::Multiply => {
            let lhs = ctx.op(op).operands[0];
            let rhs = ctx.op(op).operands[1];
            let lhs_shape = ctx.value(lhs).ty.shape.raw().to_vec();
            let out_shape = ctx.value(results[0]).ty.shape.raw().to_vec();
            // :67-70 — a shape change (broadcast) declines
            if lhs_shape != out_shape {
                return Ok(false);
            }
            // :72-80 — a splat rhs folds to the input at 1.0 and
            // DECLINES otherwise (the `return nullptr` at :79 is
            // inside the splat branch — a splat rhs never reaches
            // the rescale arm, whatever the lhs is)
            if let Some(rdef) = ctx.defining_op(rhs) {
                if ctx.op(rdef).name == OpName::new("const", "Declare") {
                    if let Some(splat) = const_splat_f64(ctx, rdef) {
                        if (splat - 1.0).abs() < f64::EPSILON {
                            ctx.replace_all_uses_with(results[0], lhs);
                            ctx.erase_op(op);
                            return Ok(true);
                        }
                        return Ok(false);
                    }
                }
            }
            // :82-92 — both operands const with EQUAL shapes:
            // lhsAttr.transform().rescale(rhsAttr).get()
            let rhs_shape = ctx.value(rhs).ty.shape.raw().to_vec();
            if lhs_shape != rhs_shape {
                return Ok(false);
            }
            if let Some(folded) = fold_const_multiply(ctx, op) {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // convertlike.cpp:55-61 ConvertLikeOp::fold — the identity
        // form (input type == output type) folds to the input (the
        // conversion pattern below turns every other form into an
        // IE.Convert, whose own folds apply)
        FoldKind::ConvertLike => {
            let input = ctx.op(op).operands[0];
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // slice.cpp:85-88 SliceOp::fold — the identity form (input type
        // == output type) folds to the input. Runs both in the
        // canonicalizer and inside every greedy driver (mlir's
        // applyPatternsAndFoldGreedily folds — the vpux utils'
        // applyPatternsGreedily is that function); it is what removes
        // the trivial Slice OptimizeExpandSlice creates at the second
        // OptimizeSliceExpand site (the dump-derived round-7 finding:
        // the reference's member-281 Slice 4->0 where our pass left
        // the replaced slice alive).
        FoldKind::Slice => {
            let input = ctx.op(op).operands[0];
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // slice.cpp:91-96 — the const half:
            // `origContent.transform().subview(offset, shape).get()`
            // (the #const.SubView transform; the MoveSubViewBefore
            // reorder rides the stamp)
            if let Some(folded) = fold_const_slice(ctx, op) {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // strided_slice.cpp:131-144 — StridedSliceOp::fold: the strides
        // attr must exist and carry no negative stride (a reverse is not
        // foldable); an in-type == out-type window folds to the input.
        FoldKind::StridedSlice => {
            let Some(strides) = ctx
                .get_attr(op, "strides")
                .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
            else {
                return Ok(false);
            };
            if strides.iter().any(|&s| s < 0) {
                return Ok(false);
            }
            let input = ctx.op(op).operands[0];
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // shape_cast.cpp:47-51 ShapeCastOp::fold — the identity form
        // (input type == output type) folds to the input. The dump
        // evidence: our optimize-reorders translation creates 4
        // identity ShapeCasts the reference does not carry (the +4 SC
        // baseline the round-7 bisect decomposed — the reference's
        // greedy driver folds them at the first canonicalizer).
        FoldKind::ShapeCast => {
            let input = ctx.op(op).operands[0];
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // shape_cast.cpp:60-70 — the const arm: the cast folds into
            // the const with a #const.Reshape transform appended
            // (transform().reshape(output shape) — the same ContentAttr
            // fold the ReshapeOp const arm uses). A declaring const
            // whose ONLY use is this cast takes the fold IN PLACE —
            // retyped, transform appended, at its ORIGINAL position
            // (the reference's own AddToCloseToAdd output keeps the
            // const above the ops the pattern created). The per-axis
            // non-NHWC decline is corpus-absent (recorded).
            let out_ty = ctx.value(results[0]).ty.clone();
            let single_use_decl = ctx
                .defining_op(input)
                .filter(|&d| ctx.op(d).name == OpName::new("const", "Declare"))
                .filter(|_| {
                    let uses = ctx.value(input).uses.clone();
                    uses.len() == 1 && uses[0].op == op
                });
            if let Some(def) = single_use_decl {
                let shape_text = out_ty
                    .shape
                    .raw()
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                stamp_const_transform(ctx, def, def, format!("#const.Reshape<[{shape_text}]>"));
                ctx.set_value_type(ctx.op(def).results[0], out_ty);
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            if let Some(folded) = fold_const_declare(ctx, op, out_ty, "reshape") {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // VPU/IR/ops/shape_cast.cpp:288-294 VPU::ShapeCastOp::fold —
        // the VPU twin of the identity arm above (the GQA15 form fix:
        // the post-c2V ConvertToShapeCast turns the gather chains'
        // identity Reshapes into identity ShapeCasts, which the
        // reference's greedy driver folds at the same canonicalizer)
        FoldKind::VpuShapeCast => {
            let input = ctx.op(op).operands[0];
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // permute_cast.cpp:103-107 PermuteCastOp::fold — the identity
        // form (same types + identity mem_perm) folds to the input
        // (runs inside the greedy driver the MemPermuteProcessing
        // executor uses — the mnist residual PC after the pool-ODU
        // fusion, round 6)
        FoldKind::IePermuteCast => {
            let input = ctx.op(op).operands[0];
            let identity_mem_perm = ctx
                .get_attr(op, "mem_perm")
                .and_then(|a| {
                    crate::vpux::passes::propagate_mem_permute_through_softmax::parse_order_attr(a)
                })
                .map(|p| p.is_identity())
                .unwrap_or(false);
            if ctx.value(input).ty == ctx.value(results[0]).ty && identity_mem_perm {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // reorder.cpp:73-85
        FoldKind::Reorder => {
            let input = ctx.op(op).operands[0];
            // :74-76 — identity reorder folds to the input
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // :78-82 — constant inputs fold into reordered const.Declares
            if let Some(folded) =
                fold_const_declare(ctx, op, ctx.value(results[0]).ty.clone(), "reorder")
            {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // transpose.cpp:353-372
        FoldKind::Transpose => {
            let input = ctx.op(op).operands[0];
            // :356-366 — identity order folds to the input (the order is
            // in the attr form after ConvertConstToAttr)
            let order = ctx
                .get_attr(op, "order")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec());
            if let Some(order) = order {
                let identity: Vec<i64> = (0..ctx.value(input).ty.shape.rank() as i64).collect();
                if order == identity && ctx.value(input).ty == ctx.value(results[0]).ty {
                    ctx.replace_all_uses_with(results[0], input);
                    ctx.erase_op(op);
                    return Ok(true);
                }
                // :368-371 — constant inputs fold into transposed
                // const.Declares (ContentAttr.transform().transpose).
                // A declaring const whose ONLY use is this transpose
                // takes the fold IN PLACE — retyped at its ORIGINAL
                // position, transform appended (the reference's own
                // WExpanded output keeps the weights const ABOVE the
                // activation transpose the pattern created)
                let out_ty = ctx.value(results[0]).ty.clone();
                // IN PLACE only for LIT consts (lit_base_type present —
                // the ContentAttr-chain model): the reference's own
                // WExpanded output keeps the weights const ABOVE the
                // activation transpose the pattern created. CORPUS
                // consts keep the materialize-at-the-transpose form —
                // the byte goldens pin the emission order (the in-place
                // form moves the const's section slot; the m4/mnist
                // Constant.0 divergence, this round)
                let single_use_decl = ctx
                    .defining_op(input)
                    .filter(|&d| ctx.op(d).name == OpName::new("const", "Declare"))
                    .filter(|&d| ctx.get_attr(d, "lit_base_type").is_some())
                    .filter(|_| {
                        let uses = ctx.value(input).uses.clone();
                        uses.len() == 1 && uses[0].op == op
                    });
                if let Some(def) = single_use_decl {
                    // a lit const's window stays at its BASE type — the
                    // readers walk the transform chain (const_value_
                    // window); no permutation needed
                    stamp_const_transform(
                        ctx,
                        def,
                        def,
                        crate::vpux::lit::mlir::transpose_transform_text(&order),
                    );
                    ctx.set_value_type(ctx.op(def).results[0], out_ty);
                    ctx.replace_all_uses_with(results[0], input);
                    ctx.erase_op(op);
                    return Ok(true);
                }
                if let Some(folded) = fold_const_declare_transpose(ctx, op, out_ty.clone(), &order)
                {
                    ctx.replace_all_uses_with(results[0], folded);
                    ctx.erase_op(op);
                    return Ok(true);
                }
            }
            Ok(false)
        }
        // quantize_cast.cpp:57-63 QuantizeCastOp::fold +
        // FuseQuantizeCasts (:69-96, registered through
        // getCanonicalizationPatterns). THE MILE-8 G-chain fold: after
        // convert-constant-dynamic-dequantize-to-dequantize embeds the
        // const scales/zps into the QuantizeCast's quant type, THIS
        // fold re-types the weight const at that quant type
        // (attr.transform().castElemType(elemType) — the
        // #const.CastElemType<quant-uniform-spelling> form the
        // reference's own dumps pin, e.g. probe-ccdd's
        // `[#const.SubView<...>, #const.Reshape<...>,
        // #const.ConvertElemType<si8>, #const.CastElemType<si4>]`
        // chains).
        // layout_cast.cpp:49-58
        FoldKind::LayoutCast => {
            let input = ctx.op(op).operands[0];
            // :50-52 — the identity fold: in == out -> the input.
            // MILE-16: this is the fold that removes the const-side
            // lcast_in2 of ReorderWithHWEltwise's products (the
            // reference's greedy driver folds them — the LC +84
            // divergence at optimize-reorders)
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // :54-57 — the const arm: cst.transform().layoutCast(dstOrder)
            if let Some(folded) =
                fold_const_declare(ctx, op, ctx.value(results[0]).ty.clone(), "layout_cast")
            {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // IE/IR/ops/swish.cpp:39-67 ConvertConstToAttr — a Swish whose
        // beta_value attr is absent is re-created with the attr: the
        // const-splat beta operand's value, or the 1.0 default. (The
        // rewrite keeps the input operand and drops the beta operand —
        // rewriter.replaceOpWithNewOp<IE::SwishOp>(type, input, nullptr,
        // F64Attr(betaValue)).)
        FoldKind::IeSwish => {
            if ctx.get_attr(op, "beta_value").is_some() {
                return Ok(false); // :42-44 — already stamped
            }
            let mut beta_value = 1.0f64; // :50
            let operands = ctx.op(op).operands.clone();
            if operands.len() > 1 {
                // :52-58 — the beta operand must be a splat const
                let Some(def) = ctx.defining_op(operands[1]) else {
                    return Ok(false);
                };
                if ctx.op(def).name != OpName::new("const", "Declare") {
                    return Ok(false);
                }
                let Some(content) = ctx
                    .get_attr(def, "content_bytes")
                    .and_then(|a| a.as_byte_slice())
                else {
                    return Ok(false);
                };
                if content.len() != 4 {
                    return Ok(false); // a non-splat (or non-f32) beta
                                      // content — matchFailed
                }
                beta_value =
                    f32::from_le_bytes([content[0], content[1], content[2], content[3]]) as f64;
            }
            let input = operands[0];
            let out_ty = ctx.value(results[0]).ty.clone();
            let loc = ctx.op(op).loc.clone();
            let stamped = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("IE", "Swish"),
                vec![input],
                vec![out_ty],
                loc,
                InsertPos::Before(op),
            );
            ctx.set_attr(
                stamped,
                "beta_value",
                crate::vpux::ir::Attribute::Float(beta_value),
            );
            let new_v = ctx.op(stamped).results[0];
            ctx.replace_all_uses_with(results[0], new_v);
            ctx.erase_op(op);
            Ok(true)
        }
        FoldKind::QuantizeCast => {
            let input = ctx.op(op).operands[0];
            // :58-59 — the identity fold: in == out -> the input
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            // FuseQuantizeCasts (:69-96) is a CANONICALIZATION
            // PATTERN, not a fold hook — the greedy driver's op->fold
            // never runs it (MoveLUTQuantizeCast's own output keeps the
            // adjacent QC pair for the LATER canonicalizer); it runs in
            // the pattern set below (FuseQuantizeCasts)
            // :60-62 — the const arm: CastElemType at the quant type
            // (the QuantizeCast-into-the-weight-const fold)
            let out_ty = ctx.value(results[0]).ty.clone();
            if let Some(folded) = fold_const_quantize_cast(ctx, op, out_ty) {
                ctx.replace_all_uses_with(results[0], folded);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        FoldKind::VpuCopy => {
            // VPU/IR/ops/copy.cpp:155-161 `CopyOp::fold` — a copy whose
            // input and output types are EQUAL folds to its input.
            // MILE-26 (the member-65/67 canonicalizers): AdjustMemorySpace
            // leaves Copy(CMX→DDR)→Copy(DDR→CMX) pairs around the NCE
            // chains — FuseCopies/EliminateCopyPairs (the patterns
            // below, registered :258-262) collapse them here: −335 at
            // member 65, the −3042 dead-copy erasure at member 67 (the
            // CMXConcat bypasses of member 66)
            let input = ctx.op(op).operands[0];
            if ctx.value(input).ty == ctx.value(results[0]).ty {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        // fake_quantize.cpp:81-97 FakeQuantizeOp::fold — an FQ over
        // another FQ with the SAME low/high bounds folds to the inner
        // FQ's result (the bilinear V2 cmx arm's double wrap — the
        // lambda's fq_{suffix}_out wrap under the block's fq_w0/fq_w1
        // wrap — collapses to the lambda's form, the reference's own
        // lit CHECK pins the single wrap)
        FoldKind::FakeQuantize => {
            if ctx.op(op).operands.is_empty() {
                return Ok(false);
            }
            let input = ctx.op(op).operands[0];
            let Some(inner) = ctx.defining_op(input) else {
                return Ok(false);
            };
            // the five-operand form is the verifier-guaranteed FQ (the
            // operand-less fixture sources decline)
            if ctx.op(inner).name != OpName::new("IE", "FakeQuantize")
                || ctx.op(op).operands.len() < 5
                || ctx.op(inner).operands.len() < 5
            {
                return Ok(false);
            }
            let od = ctx.op(op);
            let id = ctx.op(inner);
            if od.operands[1] == id.operands[1]
                && od.operands[2] == id.operands[2]
                && od.operands[3] == id.operands[3]
                && od.operands[4] == id.operands[4]
            {
                ctx.replace_all_uses_with(results[0], input);
                ctx.erase_op(op);
                return Ok(true);
            }
            Ok(false)
        }
        FoldKind::Other => Ok(false),
    }
}

/// reorder.cpp:60-64, the const half of `ReorderOp::fold`:/// `cst.transform().reorder(DimsOrder::fromValue(getOutput())).get()`
/// MATERIALIZES the reordered content — the storage is rewritten to the
/// output type's memory order. The byte-level op: for every logical
/// element, the byte at its INPUT-order memory offset moves to its
/// OUTPUT-order memory offset (the logical shape is unchanged by a
/// Reorder). Fixed 2026-11-29 (wave 7 stage 2a): the window previously
/// rode along UNPERMUTED — a const whose type order was changed by a
/// Reorder fold carried stale-order bytes (load-bearing for the KG
/// weight-table builder the moment a conv fires: it reads the filter
/// content in the declared order).
fn reorder_content_bytes(
    in_ty: &NdType,
    out_ty: &NdType,
    bytes: &[u8],
    storage_elem: Option<crate::vpux::ir::types::ElemType>,
) -> Option<Vec<u8>> {
    // memPermuteTransformation moves the STORAGE bytes
    // (const/utils/transformations.cpp:1335-1380 — the element size is
    // `getElemTypeSize(input.getStorageElemType())`): a folded-cast
    // const (the f32 bytes re-typed f16) permutes at its SOURCE
    // element width, never the re-typed header's
    let elem_bytes = match storage_elem {
        Some(e) => (e.bit_width() / 8) as usize,
        None => (in_ty.elem_type.bit_width() / 8) as usize,
    };
    if elem_bytes == 0 || bytes.len() % elem_bytes != 0 {
        return None;
    }
    let shape = in_ty.shape.raw();
    if shape.iter().product::<i64>() as usize * elem_bytes != bytes.len() {
        return None;
    }
    // element strides per MEMORY position, for one order
    let mem_strides = |order: &DimsOrder| -> Vec<i64> {
        let mem = order.to_memory_order(&in_ty.shape);
        let mut s = vec![1i64; mem.len()];
        for i in (0..mem.len() - 1).rev() {
            s[i] = s[i + 1] * mem[i + 1];
        }
        s
    };
    let in_perm = in_ty.order.to_permutation();
    let out_perm = out_ty.order.to_permutation();
    let in_strides = mem_strides(&in_ty.order);
    let out_strides = mem_strides(&out_ty.order);
    let rank = shape.len();
    // PERF (the stage32-zdec9 compile-perf round): the per-element
    // offset DOT PRODUCTS (O(rank) each, debug-built) dominated the
    // zdec2 chain (~100 ms in the member-30 canonicalizer over the
    // embedding-class consts); the offsets are linear in the logical
    // index, so the odometer below maintains them INCREMENTALLY —
    // the (in_off, out_off) sequence is exactly the dot-product
    // sequence (the m4/rope/mnist byte gates pin the equivalence).
    let coef = |strides: &[i64], perm: &[crate::vpux::ir::types::Dim]| {
        let mut c = vec![0i64; rank];
        for (p, &dm) in perm.iter().enumerate() {
            c[dm.0 as usize] = strides[p];
        }
        c
    };
    let in_c = coef(&in_strides, &in_perm);
    let out_c = coef(&out_strides, &out_perm);
    // PERF (the stage32-zdec9 round, part 2): when the innermost
    // non-trivial logical dim is CONTIGUOUS IN BOTH ORDERS (equal
    // coefficients — the degenerate KY=KX=1 conv-weight reorders),
    // the whole run block-copies (the element loop is the same
    // permutation, just vectorized over the run).
    let mut bulk_dim: Option<usize> = None;
    {
        let mut d = rank;
        while d > 0 {
            d -= 1;
            if shape[d] > 1 {
                // contiguity in BOTH orders — equal AND unit stride
                // (a stride-c run is not a memcpy)
                if in_c[d] == 1 && out_c[d] == 1 {
                    bulk_dim = Some(d);
                }
                break;
            }
        }
    }
    let mut idx = vec![0i64; rank];
    let mut out = vec![0u8; bytes.len()];
    let mut in_off = 0i64;
    let mut out_off = 0i64;
    if let Some(d) = bulk_dim {
        let run = shape[d] as usize * elem_bytes;
        let outer: usize = shape[..d].iter().product::<i64>() as usize;
        for _ in 0..outer {
            let (i, o) = (in_off as usize * elem_bytes, out_off as usize * elem_bytes);
            out[o..o + run].copy_from_slice(&bytes[i..i + run]);
            // odometer over the dims below d (dims above d are all
            // trivial — shape 1)
            let mut e = d;
            loop {
                if e == 0 {
                    break;
                }
                e -= 1;
                idx[e] += 1;
                in_off += in_c[e];
                out_off += out_c[e];
                if idx[e] < shape[e] {
                    break;
                }
                idx[e] = 0;
                in_off -= shape[e] * in_c[e];
                out_off -= shape[e] * out_c[e];
            }
        }
        return Some(out);
    }
    for _ in 0..(bytes.len() / elem_bytes) {
        let (i, o) = (in_off as usize * elem_bytes, out_off as usize * elem_bytes);
        out[o..o + elem_bytes].copy_from_slice(&bytes[i..i + elem_bytes]);
        // next logical index (last logical dim fastest), offsets
        // maintained incrementally
        let mut d = rank;
        loop {
            if d == 0 {
                break;
            }
            d -= 1;
            idx[d] += 1;
            in_off += in_c[d];
            out_off += out_c[d];
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
            in_off -= shape[d] * in_c[d];
            out_off -= shape[d] * out_c[d];
        }
    }
    Some(out)
}

/// The ContentAttr identity for the folder's CSE key (FoldUtils.cpp:
/// 115-125 — the (dialect, ContentAttr, type) triple): the reference
/// compares the BASE RESOURCE + the whole transform chain. This
/// substrate materializes folded content into plain bytes, so the
/// identity is RECORDED at the fold sites: every const-materializing
/// fold stamps the derived const with `content_attr` = the base op's
/// unique id + this fold's transform descriptor (subview window /
/// reshape type / permute order). The base id is the OpId — ops are
/// append-only in IrContext (create_op pushes; erase_op keeps the
/// slot), so an OpId is a globally-unique creation identity, the
/// substrate's spelling of the reference's per-const base RESOURCE
/// (the OV importer hands every const op its own resource — two
/// imports sharing a .bin window stay DISTINCT, the gqa over-merge
/// this key must not make). Two consts CSE iff the recorded chain and
/// the result type are equal — the reference's ContentAttr equality.
/// A const with NO recorded chain (an import const, or a pass-created
/// const) carries NO identity here and never folds: the reference's
/// own importer never resource-shares them.
pub(crate) fn content_attr_of(ctx: &mut IrContext, op: OpId) -> Option<Attribute> {
    if let Some(k) = ctx.op(op).attrs.get("content_attr") {
        return Some(k.clone());
    }
    // The DENSE-ATTR regime: a pass-created const whose content is a
    // plain byte value (ContentAttr::get(DenseElementsAttr) in the
    // reference — e.g. ConvertIEToVPUNCE's per-conv weights tables,
    // EAC's zero consts) carries STRUCTURAL identity — two such consts
    // with equal bytes CSE (the reference's own Attr equality; the
    // zdec2 qk/pv table pairs, dump-pinned: canonicalizer-merged to
    // ONE source per kind pre-PatchWeightsTable, the per-task
    // relocated copies then landing adjacent to it — the golden's
    // kind-major band). The import windows (the Opaque `content`
    // form, offset-bearing) and the FuseConstants products (no
    // content attr) are RESOURCE-based — distinct, never merged.
    // PERF (the stage32-zdec6 round): the structural key is a 64-bit FNV-1a hash of the bytes,
    // not the bytes themselves (the folder walk queries every const
    // at every canonicalizer iteration — cloning the windows dominated
    // the zdec2 compile; the hash is compared WITH the exact type,
    // and the survivors' real bytes are byte-gated by the blob diff)
    //
    // PERF (the stage38-opt round): the hash is recomputed by EVERY
    // canonicalizer invocation (the chain runs ~15 of them) and by
    // every greedy-driver fold round over the SAME immutable const —
    // zdec2's dense weight tables re-hashed megabytes per pass (~23%
    // of the whole compile's instructions). The memo returns the
    // EXACT fnv1a value the recomputation would produce (keyed by
    // OpId, sound because a const's `content` attr is
    // creation-immutable — see IrContext::content_key_memo), so the
    // folder's key partition — which gates merges on key equality
    // ALONE (no exact-bytes backstop in the folder arm) — is
    // bit-identical; the five corpus byte gates prove it.
    let cached = ctx.content_key_memo.get(&op).map(|k| k.clone());
    if let Some(k) = cached {
        return Some(k);
    }
    let key = match ctx.op(op).attrs.get("content") {
        Some(a) => a.as_byte_slice().map(|b| Attribute::Int {
            value: fnv1a(b) as i64,
            width: 64,
        }),
        _ => None,
    };
    if let Some(k) = &key {
        ctx.content_key_memo.insert(op, k.clone());
    }
    key
}

/// FNV-1a over a byte window (the structural-key hash above).
fn fnv1a(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The derived key a const-materializing fold stamps: the base's
/// identity (its recorded chain, or — for a chainless base — the base
/// op's own unique id, the base RESOURCE) + the transform descriptor.
/// STAGE51-MEM3 (phase 2): every ingredient is BOUNDED — the callers
/// embed the type's intern TOKEN (not its Debug; per-axis quant types
/// Debug at ~200 KB) and the base key is itself bounded, so a fold
/// chain's key grows ~30 B per level instead of compounding into the
/// megabyte-scale Opaque strings that were the LLM walk's dominant
/// memory class (7.3 GB persistent + 11 GB of in-fold clones).
pub(crate) fn derived_content_attr(
    ctx: &mut IrContext,
    base: OpId,
    transform: String,
) -> Attribute {
    let base_key =
        content_attr_of(ctx, base).unwrap_or_else(|| Attribute::Opaque(format!("op{}", base.0)));
    Attribute::Opaque(format!("{base_key:?}|{transform}"))
}

/// The patch product's BASE identity (LFM ROUND 21): the fnv over the
/// FIRST `window_bytes` of the source's payload — the TABLE WINDOW
/// the patch actually reads — the reference's own base semantics:
/// the reference patches the STANDALONE table const whose ContentAttr
/// is its DENSE content (`createWeightsTableData`'s pristine words —
/// the ramp + the per-OC scale/bias words), so two sources whose
/// table windows are byte-equal are the SAME base in the reference's
/// chain composition — the DS golden's ONE 4,096-B SDPA slot fetched
/// by BOTH layers' DMAs (layers 0+27: byte-equal pristine windows,
/// per-layer-distinct fused-blob tails and fold-stamped
/// `content_attr` chains on this substrate). The chain form is
/// deliberately NOT consulted at the patch boundary: the fold-stamped
/// chain keys are the fold-CSE device (gqa13's discipline), finer
/// than the reference's dense base here.
pub(crate) fn content_identity_of(
    ctx: &mut IrContext,
    op: OpId,
    window_bytes: usize,
) -> Option<Attribute> {
    let bytes = ctx
        .op(op)
        .attrs
        .get("content_bytes")
        .and_then(|a| a.as_byte_arc())
        .or_else(|| {
            ctx.op(op)
                .attrs
                .get("content")
                .and_then(|a| a.as_byte_arc())
        })?;
    let n = window_bytes.min(bytes.len());
    Some(Attribute::Int {
        value: fnv1a(&bytes[..n]) as i64,
        width: 64,
    })
}

/// VPUIP::PermuteCastOp::fold's SPLAT const arm (permute_cast.cpp:
/// 447-479): every reference arm leaves a splat's bytes unchanged —
/// the folded const is the result type (the order change) over the
/// same byte window. Non-splat consts DECLINE (the per-arm data
/// movement is not modeled; the m4 chain's byte-verified unfolded
/// form is the boundary).
fn fold_const_declare_splat_permute(ctx: &mut IrContext, op: OpId) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    let bytes = ctx.op(def).attrs.get("content_bytes")?.as_byte_arc()?;
    // the splat gate: every element-sized window identical
    let elem_bits = ctx.value(input).ty.elem_type.bit_width() as usize;
    let elem_bytes = elem_bits / 8;
    if elem_bytes == 0 || bytes.is_empty() || bytes.len() % elem_bytes != 0 {
        return None;
    }
    let first = &bytes[..elem_bytes];
    if !bytes.chunks(elem_bytes).all(|c| c == first) {
        return None;
    }
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let content = ctx.op(def).attrs.get("content").cloned();
    // STAGE51-MEM3 (phase 2): the transform embeds the type's INTERN
    // TOKEN, not its Debug — the per-axis quant types Debug at ~200 KB
    // and the key compounds through fold chains (the phase-1 table's
    // #1 mass class). The token is injective on distinct types, so the
    // key's equality partition is UNCHANGED.
    let tok = ctx.type_token(&out_ty);
    let derived_key = derived_content_attr(ctx, def, format!("reorder::t{tok}"));
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{base_loc}.reorder")),
        InsertPos::Before(op),
    );
    ctx.set_attr(
        new,
        "content_bytes",
        crate::vpux::ir::Attribute::Bytes(bytes.clone()),
    );
    if let Some(c) = content {
        ctx.set_attr(new, "content", c);
    }
    ctx.set_attr(new, "content_attr", derived_key);
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
    Some(ctx.op(new).results[0])
}

/// PermuteCastOp::fold's const arm (permute_cast.cpp:105-118 IE /
/// :344-358 VPU / :468-477 VPUIP — the memPermute transform): a
/// PermuteCast over a const folds into the const's content — the
/// reference appends `#const.MemPermute<dstOrder, memPerm>` to the
/// ContentAttr, and the transform "will not perform any data
/// movements": the PermuteCast VERIFIER guarantees the trivial
/// permutation (utils/permute_utils.cpp:12-38 `isTrivialPermute` over
/// the input's memory shape — permute_cast.cpp:35-36 throws on the
/// non-trivial form), so the same byte window re-typed with the
/// cast's result type IS the folded value. The substrate's
/// materialized product: the SAME content_bytes under the cast's
/// result type.
///
/// THE GATES (the verifier + the trivial-arm discrimination,
/// translated as the fold's premises — the substrate has no op
/// verifier, so the fold carries its own):
/// - the operand is a const.Declare with `content_bytes`;
/// - the shape/elem/mem/quant are preserved and the result order IS
///   the `dst_order` (the well-formed form — VPUIP's fallback arm
///   (:457-466, inferred != result) is the DATA-MOVING class the
///   substrate keeps declined, the recorded m4-judgment boundary);
/// - `isTrivialPermute(inMemShape, memPerm)` — the no-data-movement
///   premise itself. The data-moving reference arms (layoutCast /
///   the fallback reshape+reorder) stay untranslated.
fn fold_const_declare_mem_permute(ctx: &mut IrContext, op: OpId) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    let bytes = ctx.op(def).attrs.get("content_bytes")?.as_byte_arc()?;
    let mem_perm =
        crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_mem_perm(ctx, op)?;
    let dst_order =
        crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_dst_order(ctx, op)?;
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    // the trivial-arm form: the result is the input re-ordered (the
    // shape/elem/mem/quant preserved, the order == dst_order)
    if in_ty.shape.raw() != out_ty.shape.raw()
        || in_ty.elem_type != out_ty.elem_type
        || in_ty.mem_kind != out_ty.mem_kind
        || in_ty.quant != out_ty.quant
        || out_ty.order != dst_order
    {
        return None;
    }
    // the trivial permutation — the fold's no-data-movement premise
    let perm: Vec<i64> = (0..mem_perm.num_dims())
        .map(|i| mem_perm.dim_at(i).expect("dim_at").0)
        .collect();
    if !is_trivial_permute(&in_ty.mem_shape(), &perm) {
        return None;
    }
    // the window parity (sub-byte storage declines — the packed form
    // is the m4-class boundary)
    let elem_bits = in_ty.elem_type.bit_width() as usize;
    let elem_bytes = elem_bits / 8;
    if elem_bytes == 0 || bytes.is_empty() || bytes.len() % elem_bytes != 0 {
        return None;
    }
    let content = ctx.op(def).attrs.get("content").cloned();
    // STAGE51-MEM3 (phase 2): the transform embeds the type's INTERN
    // TOKEN (the splat twin's discipline)
    let tok = ctx.type_token(&out_ty);
    let derived_key = derived_content_attr(ctx, def, format!("reorder::t{tok}"));
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{base_loc}.reorder")),
        InsertPos::Before(op),
    );
    ctx.set_attr(
        new,
        "content_bytes",
        crate::vpux::ir::Attribute::Bytes(bytes.clone()),
    );
    if let Some(c) = content {
        ctx.set_attr(new, "content", c);
    }
    ctx.set_attr(new, "content_attr", derived_key);
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
    Some(ctx.op(new).results[0])
}

/// VPUIP::SubViewOp::fold's const half (subview.cpp:451-458 —
/// `origContent.transform().subview(offset, shape)`): the folded const
/// carries the byte WINDOW at the linear element offset. MNIST2
/// RECONCILE: the ConvertExpand product's 1-D full-window subview (the
/// identity arm takes it above); the general strided window derives
/// the linear offset from the source's compact strides.
fn fold_const_subview(ctx: &mut IrContext, op: OpId) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    let offsets = ctx.get_attr(op, "static_offsets")?.as_int_array()?.to_vec();
    let sizes = ctx.get_attr(op, "static_sizes")?.as_int_array()?.to_vec();
    let src_ty = ctx.value(input).ty.clone();
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let strides_bits = src_ty.get_strides();
    let elem_bits = src_ty.elem_type.bit_width() as i64;
    if elem_bits == 0 || strides_bits.iter().any(|b| b % elem_bits != 0) {
        return None;
    }
    let strides_elems: Vec<i64> = strides_bits.iter().map(|b| b / elem_bits).collect();
    let linear: i64 = offsets
        .iter()
        .zip(strides_elems.iter())
        .map(|(o, s)| o * s)
        .sum();
    let count: i64 = sizes.iter().product();
    if linear < 0 || count < 0 {
        return None;
    }
    let content = ctx.op(def).attrs.get("content").cloned();
    // LFM ROUND 20: the base's payload attr — `content_bytes` OR
    // `content` (the r19 DENSE-identity pad consts carry their payload
    // under `content` alone; the emitter's own reader
    // (const_bytes_at_type) reads the same precedence). Without this
    // fallback the windowed const inherited the base's FULL payload
    // bytes as its own (a [2048,15,1,1] const emitting its
    // [8192,15,1,1] base's 245,760 B — the 2->5 windowing's
    // four-fold pool excess, r20-ours vs the golden's 61,440-B windows).
    let content_bytes = ctx.op(def).attrs.get("content_bytes").cloned().or_else(|| {
        let c = ctx.op(def).attrs.get("content")?.clone();
        match c {
            crate::vpux::ir::Attribute::Bytes(_) | crate::vpux::ir::Attribute::Window { .. } => {
                Some(c)
            }
            _ => None,
        }
    });
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{base_loc}.subview")),
        InsertPos::Before(op),
    );
    if let Some(cb) = content_bytes {
        // MILE-46 round 3 (lever 5): THE LAZY WINDOW — the contiguous
        // subview's payload as (base Arc, byte range) instead of a
        // materialized copy (the reference's ContentAttr keeps SubView
        // transforms symbolic; the consumers materialize at read).
        // Composition: a Window base folds into the SHIFTED range of
        // the same base Arc (slice-of-slice chains never copy).
        // ZEOLITE_NO_LAZY_WINDOW=1 restores the materializing form.
        let elem_bytes = (elem_bits / 8).max(1) as usize;
        let start = (linear as usize) * elem_bytes;
        let end = start + (count as usize) * elem_bytes;
        let lazy = if std::env::var("ZEOLITE_NO_LAZY_WINDOW").is_err() {
            match &cb {
                crate::vpux::ir::Attribute::Bytes(b) => {
                    (end <= b.len()).then(|| crate::vpux::ir::Attribute::Window {
                        base: b.clone(),
                        start,
                        len: end - start,
                    })
                }
                crate::vpux::ir::Attribute::Window {
                    base,
                    start: bs,
                    len: bl,
                } => {
                    if end > *bl {
                        ctx.erase_op(new);
                        return None;
                    }
                    Some(crate::vpux::ir::Attribute::Window {
                        base: base.clone(),
                        start: bs + start,
                        len: end - start,
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(attr) = lazy {
            ctx.set_attr(new, "content_bytes", attr);
        } else if let crate::vpux::ir::Attribute::Bytes(b) = &cb {
            if end > b.len() {
                ctx.erase_op(new);
                return None;
            }
            ctx.set_attr(
                new,
                "content_bytes",
                crate::vpux::ir::Attribute::Bytes(b[start..end].to_vec().into()),
            );
        }
    }
    if let Some(c) = content {
        ctx.set_attr(new, "content", c);
    }
    let key = derived_content_attr(ctx, def, format!("subview@{linear}+{count}"));
    ctx.set_attr(new, "content_attr", key);
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
    Some(ctx.op(new).results[0])
}

/// Stamp the ContentAttr PRINT metadata on a const-materializing
/// fold's product. The reference's ContentAttr keeps the transform
/// chain SYMBOLIC — `cst.transform().X().get()` APPENDS and the print
/// shows base content + transform list (const/attributes/content.cpp)
/// — while this substrate's semantics stay the MATERIALIZED window
/// (`content_bytes`, what every downstream consumer reads). The print
/// form rides `lit_base_bytes` (the pre-transform window) /
/// `lit_base_type` / `lit_transforms`.
///
/// CORPUS GUARD: the stamp only fires when the base const already
/// carries lit print metadata (a lit-parsed or already-folded const)
/// — corpus consts (importer windows, pass-created tables) never
/// clone their windows here (the stage38-opt round's memo exists
/// precisely because re-hashing/cloning those windows per fold
/// dominated the zdec2 compile).
pub(crate) fn stamp_const_transform(ctx: &mut IrContext, new: OpId, base: OpId, transform: String) {
    if ctx.get_attr(base, "lit_base_type").is_none()
        && ctx.get_attr(base, "lit_transforms").is_none()
    {
        return;
    }
    let base_window = match ctx.get_attr(base, "lit_base_bytes") {
        Some(w) => Some(w.clone()),
        _ => ctx.get_attr(base, "content_bytes").cloned(),
    };
    if let Some(w) = base_window {
        ctx.set_attr(new, "lit_base_bytes", w);
    }
    let base_ty = ctx
        .get_attr(base, "lit_base_type")
        .cloned()
        .unwrap_or_else(|| {
            Attribute::Opaque(crate::vpux::lit::mlir::print_type(
                &ctx.value(ctx.op(base).results[0]).ty,
            ))
        });
    ctx.set_attr(new, "lit_base_type", base_ty.clone());
    // const/utils/transformations.cpp:82-207 MoveSubViewBefore — when
    // a SubView is appended after an AffineReshape transform and the
    // sliced region is a CRR through it, the pair is REORDERED to
    // SubView(new params) + AffineReshape(mapping, subview shape)
    // (prepareAffineReshapeSwap :185-207)
    let transform = if transform.starts_with("#const.SubView<") {
        try_swap_subview_before_affine_reshape(ctx, base, &base_ty, &transform).unwrap_or(transform)
    } else {
        transform
    };
    let transforms = match ctx.get_attr(base, "lit_transforms") {
        Some(Attribute::Opaque(t)) if !t.trim().is_empty() => {
            let inner = t.trim().trim_start_matches('[').trim_end_matches(']');
            format!("[{}, {transform}]", inner.trim())
        }
        _ => format!("[{transform}]"),
    };
    ctx.set_attr(new, "lit_transforms", Attribute::Opaque(transforms));
}

/// The MoveSubViewBefore swap for the (AffineReshape, SubView) pair:
/// when the base's transform chain ENDS with
/// `#const.AffineReshape<[[..]], [..]>` and the new SubView's region
/// is a CRR through it, rewrite the tail into
/// `#const.SubView<newOff, newShape>, #const.AffineReshape<map, subShape>`.
/// Needs the reshape's INPUT shape — walked from the base type through
/// the transforms preceding it (shape-carrying transforms only).
fn try_swap_subview_before_affine_reshape(
    ctx: &IrContext,
    base: OpId,
    base_ty: &Attribute,
    sub_view: &str,
) -> Option<String> {
    let Attribute::Opaque(chain) = ctx.get_attr(base, "lit_transforms")? else {
        return None;
    };
    let chain = chain.trim().trim_start_matches('[').trim_end_matches(']');
    let parts = split_transform_list(chain);
    let last = parts.last()?.trim().to_string();
    if !last.starts_with("#const.AffineReshape<") {
        return None;
    }
    // parse the trailing AffineReshape: <[[..], [..]], [..]>
    let ar_inner = last
        .strip_prefix("#const.AffineReshape<")?
        .strip_suffix('>')?;
    let (mapping_text, shape_text) = ar_inner.split_once("], [")?;
    let mapping = parse_mapping(&format!("{mapping_text}]"))?;
    let out_shape = parse_shape(shape_text)?;
    // the SubView being appended: <[offs], [sizes]>
    let sv_inner = sub_view
        .strip_prefix("#const.SubView<")?
        .strip_suffix('>')?;
    let (off_text, size_text) = sv_inner.split_once("], [")?;
    let sub_offset = parse_shape(off_text.trim_start_matches('['))?;
    let sub_shape = parse_shape(size_text)?;
    // the reshape's input shape: walk the base type through the
    // PRECEDING transforms
    let Attribute::Opaque(base_ty_text) = base_ty else {
        return None;
    };
    let mut shape = crate::vpux::lit::mlir::parse_type(base_ty_text)
        .ok()?
        .shape
        .raw()
        .to_vec();
    for t in &parts[..parts.len() - 1] {
        let t = t.trim();
        if let Some(rest) = t.strip_prefix("#const.Reshape<") {
            shape = parse_shape(rest.strip_suffix('>')?)?;
        } else if let Some(rest) = t.strip_prefix("#const.AffineReshape<") {
            let (_, s) = rest.strip_suffix('>')?.split_once("], [")?;
            shape = parse_shape(s)?;
        } else if let Some(rest) = t.strip_prefix("#const.SubView<") {
            let (o, s) = rest.strip_suffix('>')?.split_once("], [")?;
            let _offs = parse_shape(o.trim_start_matches('['))?;
            shape = parse_shape(s)?;
        } else {
            return None; // Transpose/Reorder/Add — shape walk unsupported
        }
    }
    let (new_off, new_shape) =
        swap_ar_subview::swap(&shape, &out_shape, &mapping, &sub_offset, &sub_shape)?;
    let fmt = |v: &[i64]| {
        format!(
            "[{}]",
            v.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let mapping_text = mapping
        .iter()
        .map(|g| {
            format!(
                "[{}]",
                g.iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "#const.SubView<{}, {}>, #const.AffineReshape<[{}], {}>",
        fmt(&new_off),
        fmt(&new_shape),
        mapping_text,
        fmt(&sub_shape)
    ))
}

/// Split a transform chain body at top-level commas.
fn split_transform_list(chain: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    let b = chain.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'<' | b'[' | b'(' => depth += 1,
            b'>' | b']' | b')' => depth -= 1,
            b',' if depth == 0 => {
                out.push(&chain[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&chain[start..]);
    out
}

/// `[[0], [0, 1], [2]]` -> [[0],[0,1],[2]]
fn parse_mapping(text: &str) -> Option<Vec<Vec<i64>>> {
    let t = text.trim();
    let inner = t.strip_prefix('[')?.strip_suffix(']')?;
    let mut out = Vec::new();
    for g in split_transform_list(inner) {
        let g = g.trim().strip_prefix('[')?.strip_suffix(']')?;
        let mut group = Vec::new();
        for e in g.split(',') {
            group.push(e.trim().parse::<i64>().ok()?);
        }
        out.push(group);
    }
    Some(out)
}

/// `4, 2, 3]` / `4, 2, 3` -> [4, 2, 3]
fn parse_shape(text: &str) -> Option<Vec<i64>> {
    let t = text.trim().trim_end_matches(']');
    let mut out = Vec::new();
    for e in t.split(',') {
        let e = e.trim();
        if e.is_empty() {
            continue;
        }
        out.push(e.parse::<i64>().ok()?);
    }
    Some(out)
}

/// The Add biases carried in a (normalized) lit transform list — the
/// values `ContentAttr::fold()` applies for the scalar Add transforms
/// (const/attributes/add.cpp: bias added to every element).
fn lit_add_biases(transforms: &Attribute) -> Vec<f64> {
    let Attribute::Opaque(text) = transforms else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("#const.Add<") {
        rest = &rest[pos + "#const.Add<".len()..];
        if let Some(end) = rest.find('>') {
            if let Some((num, _ty)) = rest[..end].split_once(" : ") {
                if let Ok(v) = num.trim().parse::<f64>() {
                    out.push(v);
                }
            }
            rest = &rest[end..];
        } else {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Const::swapAffineReshapeAndSubView (const/utils/affine_reshape.cpp:
// 192-366 ShapeHelper/CRR + :368-533 SwappingHelper + :576-625) — the
// MoveSubViewBefore arm for the (AffineReshape, SubView) pair
// (const/utils/transformations.cpp:185-207 prepareAffineReshapeSwap):
// a SubView appended after an AffineReshape transform is reordered
// BEFORE it when the sliced region is a contiguous rectangular region
// through the reshape.
// ---------------------------------------------------------------------------

// pub(crate): the const_transforms compose engine's AffineReshape
// swap arm (prepareAffineReshapeSwap) is this same algorithm.
pub(crate) mod swap_ar_subview {
    /// affine_reshape.cpp:204-207 sub2ind (row-major linear index).
    fn sub2ind(shape: &[i64], sub: &[i64]) -> i64 {
        let mut idx = 0i64;
        for i in 0..shape.len() {
            idx = idx * shape[i] + sub[i];
        }
        idx
    }

    /// affine_reshape.cpp:214-217 ind2sub.
    fn ind2sub(shape: &[i64], ind: i64) -> Vec<i64> {
        let mut sub = vec![0i64; shape.len()];
        let mut rem = ind;
        for i in (0..shape.len()).rev() {
            sub[i] = rem % shape[i];
            rem /= shape[i];
        }
        sub
    }

    fn volume(shape: &[i64]) -> i64 {
        shape.iter().product::<i64>().max(1)
    }

    /// affine_reshape.cpp:248-250 mapSub.
    fn map_sub(dst: &[i64], src: &[i64], sub: &[i64]) -> Vec<i64> {
        ind2sub(dst, sub2ind(src, sub))
    }

    /// affine_reshape.cpp:254-257 isDenseIn.
    fn is_dense_in(shape: &[i64], min: &[i64], max: &[i64]) -> bool {
        let delta = sub2ind(shape, max) - sub2ind(shape, min) + 1;
        delta == corner_volume(min, max)
    }

    fn corner_volume(min: &[i64], max: &[i64]) -> i64 {
        min.iter()
            .zip(max.iter())
            .map(|(&lo, &hi)| hi - lo + 1)
            .product()
    }

    /// affine_reshape.cpp:268-274 findNonTrivialSubShape (the
    /// front/back mismatch strip).
    fn non_trivial_sub_shape(from: &[i64], to: &[i64]) -> (usize, usize, usize, usize) {
        let mut from_lo = 0;
        let mut to_lo = 0;
        while from_lo < from.len() && to_lo < to.len() && from[from_lo] == to[to_lo] {
            from_lo += 1;
            to_lo += 1;
        }
        let mut from_hi = from.len();
        let mut to_hi = to.len();
        while from_hi > from_lo && to_hi > to_lo && from[from_hi - 1] == to[to_hi - 1] {
            from_hi -= 1;
            to_hi -= 1;
        }
        (from_lo, from_hi, to_lo, to_hi)
    }

    /// affine_reshape.cpp:334-365 doesSatisfyContiguousRectangularRegion.
    fn satisfies_crr(from_shape: &[i64], to_shape: &[i64], min: &[i64], max: &[i64]) -> bool {
        let (fl, fh, tl, th) = non_trivial_sub_shape(from_shape, to_shape);
        let from_sub = &from_shape[fl..fh];
        let to_sub = &to_shape[tl..th];
        if volume(from_sub) == 1 || volume(to_sub) == 1 {
            return true;
        }
        let to_min = &min[tl..th];
        let to_max = &max[tl..th];
        if !is_dense_in(to_sub, to_min, to_max) {
            return false;
        }
        let from_min = map_sub(from_sub, to_sub, to_min);
        let from_max = map_sub(from_sub, to_sub, to_max);
        corner_volume(&from_min, &from_max) == corner_volume(to_min, to_max)
    }

    /// affine_reshape.cpp:576-625 swapAffineReshapeAndSubView: on
    /// success returns (newOffset, newShape) — the SubView's
    /// parameters placed BEFORE the AffineReshape.
    pub fn swap(
        input_shape: &[i64],
        output_shape: &[i64],
        dim_mapping: &[Vec<i64>],
        sub_offset: &[i64],
        sub_shape: &[i64],
    ) -> Option<(Vec<i64>, Vec<i64>)> {
        // SwappingHelper (:368-450): the per-input-dim clusters merged
        // by shared input OR output dims
        let mut clusters: Vec<(Vec<i64>, Vec<i64>)> = dim_mapping
            .iter()
            .enumerate()
            .map(|(i, m)| (vec![i as i64], m.clone()))
            .collect();
        let mut i = 0;
        while i < clusters.len() {
            let mut merged = false;
            let mut j = i + 1;
            while j < clusters.len() {
                let share_from = clusters[j].0.iter().any(|d| clusters[i].0.contains(d));
                let share_to = clusters[j].1.iter().any(|d| clusters[i].1.contains(d));
                if share_from || share_to {
                    let (mut fi, mut ti) = clusters[i].clone();
                    for d in clusters[j].0.clone() {
                        if !fi.contains(&d) {
                            fi.push(d);
                        }
                    }
                    for d in clusters[j].1.clone() {
                        if !ti.contains(&d) {
                            ti.push(d);
                        }
                    }
                    clusters[i] = (fi, ti);
                    clusters.remove(j);
                    merged = true;
                    break;
                }
                j += 1;
            }
            if merged {
                i = 0;
            } else {
                i += 1;
            }
        }
        let mut new_offset = vec![-1i64; input_shape.len()];
        let mut new_shape = vec![-1i64; input_shape.len()];
        for (from_dims, to_dims) in &clusters {
            let from_shape: Vec<i64> = from_dims.iter().map(|&d| input_shape[d as usize]).collect();
            let to_shape: Vec<i64> = to_dims.iter().map(|&d| output_shape[d as usize]).collect();
            let to_min: Vec<i64> = to_dims.iter().map(|&d| sub_offset[d as usize]).collect();
            let to_max: Vec<i64> = to_dims
                .iter()
                .map(|&d| sub_offset[d as usize] + sub_shape[d as usize] - 1)
                .collect();
            if from_shape.iter().product::<i64>() != to_shape.iter().product::<i64>() {
                return None;
            }
            if !satisfies_crr(&from_shape, &to_shape, &to_min, &to_max) {
                return None;
            }
            let from_min = map_sub(&from_shape, &to_shape, &to_min);
            let from_max = map_sub(&from_shape, &to_shape, &to_max);
            for (k, &d) in from_dims.iter().enumerate() {
                new_offset[d as usize] = from_min[k];
                new_shape[d as usize] = from_max[k] - from_min[k] + 1;
            }
        }
        if new_offset.iter().any(|&v| v < 0) || new_shape.iter().any(|&v| v < 0) {
            return None;
        }
        Some((new_offset, new_shape))
    }
}

/// A const's MATERIALIZED value window: (bytes, elem type, element
/// count) — the raw window for real data, the EXPANDED window for a
/// symbolic splat (lit_splat_count), bounded by MATERIALIZE_BOUND (a
/// giant splat fixture declines loudly — the 2026-12-02 OOM class).
pub(crate) fn materialized_window(
    ctx: &IrContext,
    def: OpId,
) -> Option<(Vec<u8>, crate::vpux::ir::types::ElemType, i64)> {
    let (bytes, elem) = const_value_window(ctx, def)?;
    let width = (elem.bit_width() / 8).max(1) as usize;
    if bytes.is_empty() || bytes.len() % width != 0 {
        return None;
    }
    let count = match ctx.get_attr(def, "lit_splat_count") {
        Some(Attribute::Int { value, .. }) => *value,
        _ => (bytes.len() / width) as i64,
    };
    if count <= (bytes.len() / width) as i64 {
        return Some((bytes.to_vec(), elem, count));
    }
    // the symbolic splat: expand the single element
    if count as usize * width > crate::vpux::lit::mlir::MATERIALIZE_BOUND {
        return None;
    }
    let mut out = Vec::with_capacity(count as usize * width);
    for _ in 0..count {
        out.extend_from_slice(&bytes[..width]);
    }
    Some((out, elem, count))
}

/// The const-input halves of the fold hooks: the operand is a
/// const.Declare whose content window rides along; the folded const
/// carries the same window with the new result type (materializeConstant
/// at the fold loc + ".reshape"/".converted_to_..."/".reorder" — the
/// loc suffix spellings follow the pinned createOrFold forms).
/// For the REORDER kind the reference materializes the PERMUTED content
/// (reorder.cpp:60-64, `reorder_content_bytes` above) — the other kinds
/// are metadata transforms on the window.
fn fold_const_declare(
    ctx: &mut IrContext,
    op: OpId,
    out_ty: crate::vpux::ir::types::NdType,
    kind: &str,
) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    // QWEN R12 debug (ZEOLITE_DEBUG_CSTFOLD): capture the fold's
    // element/storage state BEFORE out_ty moves into the new op
    let dbg = std::env::var("ZEOLITE_DEBUG_CSTFOLD")
        .ok()
        .map(|_| (ctx.value(input).ty.elem_type, out_ty.elem_type));
    let content = ctx.op(def).attrs.get("content").cloned();
    let content_bytes = ctx.op(def).attrs.get("content_bytes").cloned();
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let out_ty_for_perm = out_ty.clone();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty],
        Some(format!("{base_loc}.{kind}")),
        InsertPos::Before(op),
    );
    // The ContentAttr print form (the reference keeps these folds
    // SYMBOLIC: reshape.cpp:129-132 appends #const.Reshape,
    // convert.cpp:59-68 appends #const.CastElemType — see
    // stamp_const_transform; the reorder kind stays materialized,
    // the recorded print gap)
    // QWEN R12 debug (ZEOLITE_DEBUG_CSTFOLD): the fold census trace
    if let Some((in_elem, out_elem)) = dbg {
        eprintln!(
            "cstfold: kind {kind} in_elem {in_elem:?} out_elem {out_elem:?} storage_def {:?} new_storage {:?} loc {base_loc}",
            crate::vpux::dialect::ie::storage_elem_of(ctx, def),
            crate::vpux::dialect::ie::storage_elem_of(ctx, new),
        );
    }
    // QWEN R12 (the order pillar): the OperationFolder-registered
    // marker — only fold-materialized consts hoist/block in
    // elf_lowering_const_order
    ctx.set_attr(new, "fold_product", crate::vpux::ir::Attribute::Unit);
    match kind {
        "reshape" => {
            let shape = out_ty_for_perm.shape.raw();
            let shape_text = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            stamp_const_transform(ctx, new, def, format!("#const.Reshape<[{shape_text}]>"));
        }
        "convert" => {
            let spelling = crate::vpux::lit::mlir::print_elem_spelling(out_ty_for_perm.elem_type);
            stamp_const_transform(ctx, new, def, format!("#const.CastElemType<{spelling}>"));
        }
        // const/attributes/layout_cast.cpp:33-40 — the LayoutCastAttr
        // print form (the metadata-only transform: the byte window is
        // unchanged, the dims order retyped)
        "layout_cast" => {
            let order = crate::vpux::dialect::ie::order_attr_str(&out_ty_for_perm.order);
            stamp_const_transform(ctx, new, def, format!("#const.LayoutCast<{order}>"));
        }
        _ => {}
    }
    if let Some(cb) = content_bytes {
        // reorder.cpp:60-64 — the reordered const carries the PERMUTED
        // window, not the original bytes.
        // PERF (the stage32-zdec9 compile-perf round): consts carry
        // the SAME window under both attr keys — one permutation
        // serves both when the bytes are equal (behavior-identical;
        // the m4/rope/mnist byte gates pin it).
        let same_as_content = content.as_ref() == Some(&cb);
        let permuted = match (&cb, kind) {
            (a, "reorder") => a.as_byte_slice().and_then(|b| {
                let in_ty = ctx.value(input).ty.clone();
                let storage = crate::vpux::dialect::ie::storage_elem_of(ctx, def);
                reorder_content_bytes(&in_ty, &out_ty_for_perm, b, storage)
            }),
            _ => None,
        };
        let value = permuted.map(|v| Attribute::Bytes(v.into())).unwrap_or(cb);
        ctx.set_attr(new, "content_bytes", value.clone());
        if same_as_content {
            ctx.set_attr(new, "content", value);
            let tok = ctx.type_token(&out_ty_for_perm);
            let key = derived_content_attr(ctx, def, format!("{kind}::t{tok}"));
            ctx.set_attr(new, "content_attr", key);
            crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
            stamp_folded_cast_storage(ctx, new, input, &out_ty_for_perm, kind);
            return Some(ctx.op(new).results[0]);
        }
    }
    if let Some(c) = content {
        let permuted = match (&c, kind) {
            (a, "reorder") => a.as_byte_slice().and_then(|b| {
                let in_ty = ctx.value(input).ty.clone();
                let storage = crate::vpux::dialect::ie::storage_elem_of(ctx, def);
                reorder_content_bytes(&in_ty, &out_ty_for_perm, b, storage)
            }),
            _ => None,
        };
        ctx.set_attr(
            new,
            "content",
            permuted.map(|v| Attribute::Bytes(v.into())).unwrap_or(c),
        );
    }
    let tok = ctx.type_token(&out_ty_for_perm);
    let key = derived_content_attr(ctx, def, format!("{kind}::t{tok}"));
    ctx.set_attr(new, "content_attr", key);
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
    stamp_folded_cast_storage(ctx, new, input, &out_ty_for_perm, kind);
    Some(ctx.op(new).results[0])
}

/// MILE-5 DSIE (A prerequisite): CastElemTypeAttr::transform is
/// Content::moveBuffer (const/utils/cast_elem_type.cpp:34-38) — the
/// bytes keep the SOURCE element's storage and readers convert on the
/// fly. `create_or_fold_convert` records exactly this for its own
/// folds; the canonicalizer's convert fold now stamps the same marker
/// when the base const carried none (the int→float data casts the
/// ov_ext importer folds — i4/u8→f16 — are what
/// initial-low-precision's getTrueElemType reads; without the marker
/// the base content element is lost). QWEN R12: every float→float
/// cast stamps (moveBuffer is uniform — the equal-width bf16→f16
/// decompression folds included).
fn stamp_folded_cast_storage(
    ctx: &mut IrContext,
    new: OpId,
    input: crate::vpux::ir::ValueId,
    out_ty: &crate::vpux::ir::types::NdType,
    kind: &str,
) {
    if kind != "convert" || ctx.get_attr(new, "storage_elem").is_some() {
        return;
    }
    let in_elem = ctx.value(input).ty.elem_type;
    let out_elem = out_ty.elem_type;
    let is_int_to_float = in_elem.is_integer() && out_elem.is_float();
    // QWEN R12: moveBuffer keeps the storage for EVERY float cast
    // (cast_elem_type.cpp:34-38) — the >16-bit guard let the
    // EQUAL-WIDTH bf16->f16 decompression folds through unstamped (the
    // q/k/v bias class: raw bf16 bits rode under the F16 type to the
    // ELF; the golden holds the CONVERTED bytes).
    if in_elem != out_elem && ((in_elem.is_float() && out_elem.is_float()) || is_int_to_float) {
        ctx.set_attr(
            new,
            "storage_elem",
            crate::vpux::ir::Attribute::Str(in_elem.name().to_string()),
        );
    }
}

/// quantize_cast.cpp:60-62 — QuantizeCastOp::fold's const arm:
/// `attr.transform().castElemType(elemType).get()` — the weight const
/// re-typed at the cast's quant type, the byte window unchanged
/// (CastElemType's moveBuffer semantics) and the transform chain
/// extended by `#const.CastElemType<!quant.uniform<...>>`. MILE-8 DSIE
/// (G): this is the fold that turns the +2970 QuantizeCast population
/// into quantized weight consts.
fn fold_const_quantize_cast(
    ctx: &mut IrContext,
    op: OpId,
    out_ty: crate::vpux::ir::types::NdType,
) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    // the quant spelling the transform arg carries — the CAST's own
    // dst_elem_type attr (the quant type the pass embedded)
    let quant_spelling = ctx
        .get_attr(op, "dst_elem_type")
        .and_then(|a| a.as_str().map(|s| s.to_string()))
        .or_else(|| out_ty.quant.as_ref().map(|q| q.to_mlir_string()))?;
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty.clone()],
        Some(format!("{base_loc}.quantizecast")),
        InsertPos::Before(op),
    );
    for key in ["content", "content_bytes", "content_attr"] {
        if let Some(a) = ctx.get_attr(def, key).cloned() {
            ctx.set_attr(new, key, a);
        }
    }
    stamp_const_transform(
        ctx,
        new,
        def,
        format!("#const.CastElemType<{quant_spelling}>"),
    );
    // the bytes keep the SOURCE storage element (moveBuffer): readers
    // convert through storage_elem just like the convert fold
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
    Some(ctx.op(new).results[0])
}

/// quantize_cast.cpp:368-371, the const half of `TransposeOp::fold`:
/// `cst.transform().transpose(orderAttr).get()` — the transposed const
/// carries the PERMUTED content (both the logical shape and the memory
/// offsets change; see `transpose_content_bytes`).
fn fold_const_declare_transpose(
    ctx: &mut IrContext,
    op: OpId,
    out_ty: NdType,
    order: &[i64],
) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty.clone()],
        Some(format!("{base_loc}.transpose")),
        InsertPos::Before(op),
    );
    // the ContentAttr print form: #const.Transpose<#ORDER> appended to
    // the base's transform list (const/attributes/transpose.cpp)
    stamp_const_transform(
        ctx,
        new,
        def,
        crate::vpux::lit::mlir::transpose_transform_text(order),
    );
    let both_windows_equal = {
        // PERF (the stage32-zdec9 round): identical windows under both
        // attr keys — one transpose serves both (behavior-identical)
        let cb = ctx.op(def).attrs.get("content_bytes");
        let c = ctx.op(def).attrs.get("content");
        cb.is_some() && c.is_some() && cb == c
    };
    let keys: Vec<&str> = if both_windows_equal {
        vec!["content_bytes"]
    } else {
        vec!["content_bytes", "content"]
    };
    for key in keys {
        if let Some(c) = ctx.op(def).attrs.get(key).cloned() {
            let permuted = match &c {
                a if a.as_byte_slice().is_some() => a.as_byte_slice().and_then(|b| {
                    transpose_content_bytes(&ctx.value(input).ty.clone(), &out_ty, order, b)
                }),
                _ => None,
            };
            let value = permuted.map(|v| Attribute::Bytes(v.into())).unwrap_or(c);
            ctx.set_attr(new, key, value.clone());
            if both_windows_equal {
                ctx.set_attr(new, "content", value);
            }
        }
    }
    let tok = ctx.type_token(&out_ty);
    let key = derived_content_attr(ctx, def, format!("transpose::{order:?}::t{tok}"));
    ctx.set_attr(new, "content_attr", key);
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
    Some(ctx.op(new).results[0])
}

/// A const's MATERIALIZED splat value as f64 (multiply.cpp:74-75's
/// `rhsAttr.fold().getSplatValue<double>()`): the window read at its
/// element type with the scalar Add transforms applied. A non-splat
/// window or a non-Add transform chain declines.
fn const_splat_f64(ctx: &IrContext, def: OpId) -> Option<f64> {
    let (bytes, elem) = const_value_window(ctx, def)?;
    let width = (elem.bit_width() / 8).max(1) as usize;
    if bytes.is_empty() || bytes.len() % width != 0 {
        return None;
    }
    let first = &bytes[..width];
    if !bytes.chunks_exact(width).all(|c| c == first) {
        return None;
    }
    let mut v = crate::vpux::lit::mlir::elem_to_f64(first, elem)?;
    if let Some(t) = ctx.get_attr(def, "lit_transforms") {
        for bias in lit_add_biases(t) {
            v += bias;
        }
    }
    Some(v)
}

/// A const's value window for the const-folding readers: (bytes,
/// elem type) — the BASE window at its base element type for a
/// lit-parsed/folded const, the content window at the result type
/// otherwise (an import/pass-created const carries no transform
/// chain). Only SPLAT-PRESERVING, value-neutral transforms ride
/// (Reshape/AffineReshape/SubView/Transpose/Reorder — a splat stays
/// the same splat through each, reshape_utils' inferOutputSplat);
/// value-changing transforms (CastElemType/Rescale/Clamp/...)
/// decline except the scalar Add, whose bias the readers apply.
/// MILE-46 round 3: the const's effective payload as (base Arc, byte
/// offset, byte len) — the form a LAZY window product composes from
/// (a Window attr contributes its base + shifted range; a Bytes attr
/// is the base at offset 0). `const_value_window` below lends the same
/// payload as a slice.
pub(crate) fn const_value_window_parts(
    ctx: &IrContext,
    def: OpId,
) -> Option<(
    std::sync::Arc<[u8]>,
    usize,
    usize,
    crate::vpux::ir::types::ElemType,
)> {
    const VALUE_NEUTRAL: &[&str] = &[
        "#const.Add",
        "#const.Reshape",
        "#const.AffineReshape",
        "#const.SubView",
        "#const.Transpose",
        "#const.Reorder",
        "#const.Broadcast",
        "#const.Expand",
    ];
    if let Some(Attribute::Opaque(t)) = ctx.get_attr(def, "lit_transforms") {
        let mut rest = t.as_str();
        while let Some(pos) = rest.find("#const.") {
            rest = &rest[pos..];
            let end = rest.find('>').unwrap_or(rest.len());
            let head = &rest[..end];
            let name_end = head.find('<').unwrap_or(head.len());
            let name = &head[..name_end];
            if !VALUE_NEUTRAL.contains(&name) {
                return None;
            }
            rest = &rest[end..];
        }
    }
    fn parts_of(a: &Attribute) -> Option<(std::sync::Arc<[u8]>, usize, usize)> {
        match a {
            Attribute::Bytes(b) => Some((b.clone(), 0, b.len())),
            Attribute::Window { base, start, len } => Some((base.clone(), *start, *len)),
            _ => None,
        }
    }
    let pick = |ctx: &IrContext, keys: &[&str]| -> Option<(std::sync::Arc<[u8]>, usize, usize)> {
        for k in keys {
            if let Some(a) = ctx.get_attr(def, k) {
                if let Some(p) = parts_of(a) {
                    return Some(p);
                }
            }
        }
        None
    };
    match ctx.get_attr(def, "lit_base_type") {
        Some(Attribute::Opaque(t)) => {
            let ty = crate::vpux::lit::mlir::parse_type(t).ok()?;
            let (arc, off, len) = pick(ctx, &["lit_base_bytes", "content_bytes"])?;
            Some((arc, off, len, ty.elem_type))
        }
        _ => {
            let ty = ctx.value(ctx.op(def).results[0]).ty.clone();
            // MILE-24: the weights-table consts carry their window
            // under "content" alone (create_tensor_from_table_data,
            // nce_sparsity.rs:557 — the KG-table builder's convention)
            let (arc, off, len) = pick(ctx, &["content_bytes", "content"])?;
            Some((arc, off, len, ty.elem_type))
        }
    }
}

fn const_value_window(
    ctx: &IrContext,
    def: OpId,
) -> Option<(&[u8], crate::vpux::ir::types::ElemType)> {
    // lends from the ctx attrs (a parts delegation would dangle the
    // local Arc — the gate + key order mirror const_value_window_parts)
    const VALUE_NEUTRAL: &[&str] = &[
        "#const.Add",
        "#const.Reshape",
        "#const.AffineReshape",
        "#const.SubView",
        "#const.Transpose",
        "#const.Reorder",
        "#const.Broadcast",
        "#const.Expand",
    ];
    if let Some(Attribute::Opaque(t)) = ctx.get_attr(def, "lit_transforms") {
        let mut rest = t.as_str();
        while let Some(pos) = rest.find("#const.") {
            rest = &rest[pos..];
            let end = rest.find('>').unwrap_or(rest.len());
            let head = &rest[..end];
            let name_end = head.find('<').unwrap_or(head.len());
            let name = &head[..name_end];
            if !VALUE_NEUTRAL.contains(&name) {
                return None;
            }
            rest = &rest[end..];
        }
    }
    match ctx.get_attr(def, "lit_base_type") {
        Some(Attribute::Opaque(t)) => {
            let ty = crate::vpux::lit::mlir::parse_type(t).ok()?;
            let bytes = match ctx.get_attr(def, "lit_base_bytes") {
                Some(a) => a.as_byte_slice()?,
                _ => match ctx.get_attr(def, "content_bytes") {
                    Some(a) => a.as_byte_slice()?,
                    _ => return None,
                },
            };
            Some((bytes, ty.elem_type))
        }
        _ => {
            let ty = ctx.value(ctx.op(def).results[0]).ty.clone();
            match ctx.get_attr(def, "content_bytes") {
                Some(a) => a.as_byte_slice().map(|b| (b, ty.elem_type)),
                // MILE-24: the weights-table consts carry their window
                // under "content" alone (create_tensor_from_table_data,
                // nce_sparsity.rs:557 — the KG-table builder's
                // convention); the tiling band's wtbl slices fold on it
                _ => match ctx.get_attr(def, "content") {
                    Some(a) => a.as_byte_slice().map(|b| (b, ty.elem_type)),
                    _ => None,
                },
            }
        }
    }
}

/// multiply.cpp:89-91 — the both-const arm:
/// `lhsAttr.transform().rescale(rhsAttr).get()` — the product const
/// keeps the LHS's base content with a `#const.Rescale<Content<rhs>>`
/// transform appended (const/attributes/rescale.cpp: the scale is the
/// rhs's own ContentAttr, printed nested). The substrate's
/// `content_bytes` carries the MATERIALIZED product.
fn fold_const_multiply(ctx: &mut IrContext, op: OpId) -> Option<ValueId> {
    let lhs = ctx.op(op).operands[0];
    let rhs = ctx.op(op).operands[1];
    let ldef = ctx.defining_op(lhs)?;
    let rdef = ctx.defining_op(rhs)?;
    if ctx.op(ldef).name != OpName::new("const", "Declare")
        || ctx.op(rdef).name != OpName::new("const", "Declare")
    {
        return None;
    }
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    // the materialized operand values (base window + Add biases; a
    // symbolic splat expands on demand, bounded)
    let materialize = |def: OpId| -> Option<Vec<f64>> {
        let (bytes, elem, count) = materialized_window(ctx, def)?;
        let width = (elem.bit_width() / 8).max(1) as usize;
        if bytes.len() as i64 != count * width as i64 {
            return None;
        }
        let mut vals: Vec<f64> = bytes
            .chunks_exact(width)
            .map(|c| crate::vpux::lit::mlir::elem_to_f64(c, elem))
            .collect::<Option<_>>()?;
        if let Some(t) = ctx.get_attr(def, "lit_transforms") {
            for bias in lit_add_biases(t) {
                for v in vals.iter_mut() {
                    *v += bias;
                }
            }
        }
        Some(vals)
    };
    let lvals = materialize(ldef)?;
    let rvals = materialize(rdef)?;
    if lvals.len() != rvals.len() {
        return None;
    }
    let mut product =
        Vec::with_capacity(lvals.len() * (out_ty.elem_type.bit_width() / 8).max(1) as usize);
    for (&l, &r) in lvals.iter().zip(rvals.iter()) {
        product.extend(crate::vpux::lit::mlir::f64_to_elem_bytes(
            l * r,
            out_ty.elem_type,
        )?);
    }
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty.clone()],
        Some(format!("{base_loc}.multiply")),
        InsertPos::Before(op),
    );
    // MILE-46 (memory): ONE Arc, two attr references
    let shared: std::sync::Arc<[u8]> = product.into();
    ctx.set_attr(new, "content_bytes", Attribute::Bytes(shared.clone()));
    if ctx.op(ldef).attrs.get("content_bytes") == ctx.op(ldef).attrs.get("content") {
        ctx.set_attr(new, "content", Attribute::Bytes(shared));
    }
    let rhs_key = content_attr_of(ctx, rdef)
        .map(|k| format!("{k:?}"))
        .unwrap_or_default();
    let key = derived_content_attr(ctx, ldef, format!("rescale::{rhs_key}"));
    ctx.set_attr(new, "content_attr", key);
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, ldef);
    // the print form: base lhs + Rescale<the rhs's ContentAttr>
    let rhs_print = crate::vpux::lit::mlir::const_content_print(ctx, rdef);
    stamp_const_transform(
        ctx,
        new,
        ldef,
        format!("#const.Rescale<Content<{rhs_print}>>"),
    );
    Some(ctx.op(new).results[0])
}

/// slice.cpp:91-96 — the const half of `IE::SliceOp::fold`: the
/// sliced window MATERIALIZES (const/attributes/subview.cpp:388-424
/// — the splat path copies the window, the general path is the
/// strided gather over the memory order) and
/// `#const.SubView<offset, shape>` is appended to the base's
/// transform chain (with the MoveSubViewBefore reorder).
fn fold_const_slice(ctx: &mut IrContext, op: OpId) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    let offsets = ctx.get_attr(op, "static_offsets")?.as_int_array()?.to_vec();
    let sizes = ctx.get_attr(op, "static_sizes")?.as_int_array()?.to_vec();
    let src_ty = ctx.value(input).ty.clone();
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    // MILE-46 round 3: the parts form (base Arc + offset) — the
    // outer-contiguous arm composes a LAZY window on it instead of
    // copying the tile out of the base
    let (base_arc, base_off, base_len, elem) = const_value_window_parts(ctx, def)?;
    let bytes: &[u8] = &base_arc[base_off..base_off + base_len];
    let width = (elem.bit_width() / 8).max(1) as usize;
    if bytes.is_empty() || bytes.len() % width != 0 {
        return None;
    }
    let src_shape = src_ty.shape.raw();
    let count: i64 = sizes.iter().product();
    if count < 0 || count as usize * width > crate::vpux::lit::mlir::MATERIALIZE_BOUND {
        return None;
    }
    // the materialized window: splat inputs copy (subview.cpp:397-399
    // — `if (input.isSplat()) std::copy_n(...)`), general inputs take
    // the strided gather (bounds-checked; the reference's geometry is
    // always in-bounds on real graphs)
    let first = &bytes[..width];
    // PERF (the stage41-ds5 mile-5 walk): the sub-byte widths land at
    // width=1 where chunks_exact(1) pays an iterator per BYTE — the
    // u8 scan vectorizes; the multi-byte widths keep the chunk form.
    let is_splat = if width == 1 {
        bytes[1..].iter().all(|&b| b == bytes[0])
    } else {
        bytes.chunks_exact(width).all(|c| c == first)
    };
    // MILE-46 round 3: the lazy window (outer-contiguous arm) — hoisted
    // so the fold tail can stamp it as the product's payload
    let mut lazy_window: Option<Attribute> = None;
    let window: Vec<u8> = if is_splat {
        let mut w = Vec::with_capacity(count as usize * width);
        for _ in 0..count {
            w.extend_from_slice(first);
        }
        w
    } else {
        if src_shape.len() != sizes.len() {
            return None;
        }
        // row-major strides over the source shape
        let mut strides = vec![1i64; src_shape.len()];
        for i in (0..src_shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * src_shape[i + 1];
        }
        let mut w = Vec::with_capacity(count as usize * width);
        // OUTER-SLICE CONTIGUOUS WINDOW (MILE-24, the tiling band):
        // every dim but the first sliced IN FULL at offset 0 — the
        // selected elements form one contiguous range
        // [offsets[0]*strides[0], (offsets[0]+sizes[0])*strides[0]).
        // The reference's ContentAttr SubView works at the bit level
        // (const/utils/transformations.cpp) — bit-exact here whenever
        // the range's ends are byte-aligned (the band's ui4 weights
        // tiles: sizes[0]*strides[0] is a multiple of 2 elements). The
        // element-indexed gather below cannot express sub-byte widths
        // (width == 0) — this is the only folding path for them.
        let outer_contiguous = !sizes.is_empty()
            && (1..sizes.len()).all(|d| offsets[d] == 0 && sizes[d] == src_shape[d])
            && sizes[0] > 0;
        // MILE-46 round 3 (lever 5): the outer-contiguous tile — THE
        // K-split/quant-matching Slice-fold class the DHW-54 peak is
        // made of — carries (base Arc, range) instead of the copied
        // tile (the reference's symbolic ContentAttr SubView; the
        // consumers materialize at read through as_byte_slice). The
        // composition shifts a Window base's range (chains never
        // copy). ZEOLITE_NO_LAZY_WINDOW=1 restores the copy.
        if outer_contiguous
            && lazy_window.is_none()
            && std::env::var("ZEOLITE_NO_LAZY_WINDOW").is_err()
        {
            let bits = elem.bit_width() as i64;
            let start = offsets[0] * strides[0];
            let len = sizes[0] * strides[0];
            if start >= 0 && (start * bits) % 8 == 0 && (len * bits) % 8 == 0 {
                let sb = (start * bits / 8) as usize;
                let lb = (len * bits / 8) as usize;
                if sb + lb <= bytes.len() {
                    lazy_window = Some(Attribute::Window {
                        base: base_arc.clone(),
                        start: base_off + sb,
                        len: lb,
                    });
                }
            }
        }
        let outer_window: Option<Vec<u8>> = if lazy_window.is_some() {
            None
        } else if outer_contiguous {
            let bits = elem.bit_width() as i64;
            let start = offsets[0] * strides[0];
            let len = sizes[0] * strides[0];
            if start >= 0 && (start * bits) % 8 == 0 && (len * bits) % 8 == 0 {
                let sb = (start * bits / 8) as usize;
                let lb = (len * bits / 8) as usize;
                if sb + lb <= bytes.len() {
                    Some(bytes[sb..sb + lb].to_vec())
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(ow) = outer_window {
            w = ow;
        } else if lazy_window.is_none() {
            // PERF (the stage41-ds5 mile-5 walk): when the LAST dim is
            // sliced in full, each outer index selects a CONTIGUOUS run of
            // sizes[last] elements — gather runs (memcpy) instead of
            // single elements. The decompression chain's 2968 per-group
            // [OC,1,Gs] slices are exactly this shape (B's member-66 fold
            // went from minutes to seconds).
            let contiguous_tail = !sizes.is_empty()
                && sizes[sizes.len() - 1] == src_shape[src_shape.len() - 1]
                && src_shape[src_shape.len() - 1] > 1;
            if contiguous_tail {
                // The run's bit geometry: a run for the outer multi-index I
                // starts at element E = Σ (offsets[d]+I[d])·strides[d] and
                // spans L = sizes[last] elements. BIT-EXACT for the packed
                // sub-byte types too (si4: the [OC,1,Gs] group slices are
                // Gs·4-bit = 64 B aligned blocks — the old element-indexed
                // gather was byte-wrong for them; nobody read the garbage).
                let bits = elem.bit_width() as i64;
                let l = sizes[sizes.len() - 1];
                if l * bits % 8 != 0 {
                    return None;
                }
                let run_bytes = (l * bits / 8) as usize;
                let base_e: i64 = offsets
                    .iter()
                    .zip(strides.iter())
                    .map(|(&o, &s)| o * s)
                    .sum();
                if base_e * bits % 8 != 0 {
                    return None;
                }
                let outer_sizes = &sizes[..sizes.len() - 1];
                let mut idx = vec![0i64; outer_sizes.len()];
                'runs: loop {
                    let e: i64 = base_e
                        + idx
                            .iter()
                            .zip(strides.iter())
                            .map(|(&i, &s)| i * s)
                            .sum::<i64>();
                    if e < 0 || e * bits % 8 != 0 {
                        return None;
                    }
                    let start = (e * bits / 8) as usize;
                    if start + run_bytes > bytes.len() {
                        return None;
                    }
                    w.extend_from_slice(&bytes[start..start + run_bytes]);
                    for d in (0..outer_sizes.len()).rev() {
                        idx[d] += 1;
                        if idx[d] < outer_sizes[d] {
                            continue 'runs;
                        }
                        idx[d] = 0;
                    }
                    break;
                }
            } else {
                let mut idx = vec![0i64; sizes.len()];
                'outer: loop {
                    let linear: i64 = offsets
                        .iter()
                        .zip(idx.iter())
                        .zip(strides.iter())
                        .map(|((&o, &i), &s)| (o + i) * s)
                        .sum();
                    if linear < 0 || (linear as usize + 1) * width > bytes.len() {
                        return None;
                    }
                    let start = linear as usize * width;
                    w.extend_from_slice(&bytes[start..start + width]);
                    for d in (0..sizes.len()).rev() {
                        idx[d] += 1;
                        if idx[d] < sizes[d] {
                            continue 'outer;
                        }
                        idx[d] = 0;
                    }
                    break;
                }
            }
        }
        w
    };
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty.clone()],
        Some(format!("{base_loc}.subview")),
        InsertPos::Before(op),
    );
    // MILE-46 (memory): ONE Arc, two attr references — round 3: the
    // lazy arm carries the SAME Window value under both keys (the
    // attr-pair equality the downstream same_as_content checks read)
    let cb_value = if let Some(attr) = lazy_window {
        attr
    } else {
        let shared: std::sync::Arc<[u8]> = window.into();
        Attribute::Bytes(shared)
    };
    ctx.set_attr(new, "content_bytes", cb_value.clone());
    if ctx.op(def).attrs.get("content_bytes") == ctx.op(def).attrs.get("content") {
        ctx.set_attr(new, "content", cb_value);
    }
    let tok = ctx.type_token(&out_ty);
    let key = derived_content_attr(ctx, def, format!("subview::{offsets:?}::t{tok}"));
    ctx.set_attr(new, "content_attr", key);
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
    let fmt = |v: &[i64]| {
        format!(
            "[{}]",
            v.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    stamp_const_transform(
        ctx,
        new,
        def,
        format!("#const.SubView<{}, {}>", fmt(&offsets), fmt(&sizes)),
    );
    Some(ctx.op(new).results[0])
}

/// affine_reshape.cpp:138-140 — the const half of
/// AffineReshapeOp::fold: the window rides unchanged (a reshape's
/// merge/split mapping preserves the linear element order — the
/// non-decreasing dim_mapping gate below) and
/// `#const.AffineReshape<dimMapping, shapeValue>` is appended.
///
/// const/utils/affine_reshape.cpp:14-55 `inferElemTypeAffineReshape` —
/// the per-axis quantized element type's remap through an
/// AffineReshape's dimMapping. Returns None on the C++'s std::nullopt
/// paths (the ambiguous-merge cases); Some(identity) when the input
/// element type is not per-axis (carried unchanged).
pub(crate) fn infer_elem_type_affine_reshape(
    in_ty: &crate::vpux::ir::types::NdType,
    mapping: &[Vec<i64>],
    out_shape: &[i64],
) -> Option<crate::vpux::ir::types::QuantizedType> {
    use crate::vpux::ir::types::QuantizedType;
    let q = in_ty.quant.as_deref()?;
    let QuantizedType::UniformPerAxis {
        flags,
        storage,
        expressed,
        scales,
        zero_points,
        quantized_dim,
        storage_min,
        storage_max,
    } = q
    else {
        // :17-19 — not per-axis: the element type carries unchanged
        return Some(q.clone());
    };
    let input_q_axis = *quantized_dim as usize;
    if input_q_axis >= in_ty.shape.raw().len() || input_q_axis >= mapping.len() {
        return None;
    }
    let input_q_axis_size = in_ty.shape.raw()[input_q_axis];
    if input_q_axis_size == 1 {
        // :28-34 — a size-1 quant axis is per-tensor in disguise
        return Some(QuantizedType::Uniform {
            flags: *flags,
            storage: storage.clone(),
            expressed: *expressed,
            scale: *scales.first()?,
            zero_point: *zero_points.first()?,
            storage_min: *storage_min,
            storage_max: *storage_max,
        });
    }
    let output_dims = &mapping[input_q_axis];
    let mut out_q_axis: i64 = -1;
    for &dim in output_dims {
        let d = dim as usize;
        if d >= out_shape.len() {
            continue;
        }
        if input_q_axis_size == out_shape[d] {
            // :36-42 — the mapped sub-shape must be the quant axis
            // alone (every other mapped dim is 1)
            if output_dims
                .iter()
                .any(|&e| out_shape[e as usize] != 1 && out_shape[e as usize] != input_q_axis_size)
            {
                return None;
            }
            out_q_axis = dim;
            break;
        }
    }
    if out_q_axis == -1 {
        return None;
    }
    // changeAxis (utils/quantization.hpp) — the same type at the new dim
    Some(QuantizedType::UniformPerAxis {
        flags: *flags,
        storage: storage.clone(),
        expressed: *expressed,
        scales: scales.clone(),
        zero_points: zero_points.clone(),
        quantized_dim: out_q_axis as i32,
        storage_min: *storage_min,
        storage_max: *storage_max,
    })
}

fn fold_const_affine_reshape(ctx: &mut IrContext, op: OpId) -> Option<ValueId> {
    let input = ctx.op(op).operands[0];
    let def = ctx.defining_op(input)?;
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return None;
    }
    let mapping = ie::ar_dim_mapping(ctx, op).ok()?;
    // order preservation: every input dim's output target is >= the
    // previous input dim's. PERMUTE-form mappings keep the fold only
    // on SPLAT windows (the permutation cannot move a splat's bytes —
    // the general permute materialization is the recorded scoping)
    let flat: Vec<i64> = mapping.concat();
    if flat.windows(2).any(|w| w[0] > w[1]) {
        let (bytes, elem) = match const_value_window(ctx, def) {
            Some(v) => v,
            None => return None,
        };
        let width = (elem.bit_width() / 8).max(1) as usize;
        if bytes.is_empty() || bytes.len() % width != 0 {
            return None;
        }
        if !bytes.chunks_exact(width).all(|c| c == &bytes[..width]) {
            return None;
        }
    }
    let mut out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    // The product const's TYPE is the AR OP's own result type — the
    // fold materializes at `op->getResultTypes()`
    // (GreedyPatternRewriteDriver.cpp:529-531 materializeConstant),
    // and the AR's inferReturnTypeComponents already carries the
    // REMAPPED per-axis quant (IE/IR/ops/affine_reshape.cpp:53-61 —
    // inferElemTypeAffineReshape, remap on success / the input elem on
    // nullopt). The transform chain keeps the existing CastElemType
    // args UNTOUCHED — the reference appends the AffineReshape and
    // never rewrites them (the ConstFoldQuant fixture's
    // `type !qElemType / transform !qElemType1` print split is the
    // ALIAS REGENERATOR at work: the output's first-visited alias name
    // lands on the result type, the second on the chain arg — both
    // this form and the inverted one print identically, so the bytes
    // never discriminated them; the downstream consumers
    // (convert-to-palletization-lut's quantized_dim, the
    // convert-to-mixed-precision axes gate) read the TYPE and do).
    // MILE-55 (round 9): the previous `out_ty.quant = in_ty.quant`
    // clobber kept the UNREMAPPED dim on the folded const and
    // declined the whole [184]/[185] weights chain (the F16
    // materialization at dequantize-const).
    let in_ty = ctx.value(input).ty.clone();
    if in_ty.quant.is_some() {
        let ar_out_shape = out_ty.shape.raw().to_vec();
        let remapped = infer_elem_type_affine_reshape(&in_ty, &mapping, &ar_out_shape);
        out_ty.elem_type = in_ty.elem_type;
        out_ty.quant = Some(std::rc::Rc::new(
            remapped.unwrap_or_else(|| in_ty.quant.as_deref().unwrap().clone()),
        ));
    }
    let bytes = ctx
        .get_attr(def, "content_bytes")
        .or_else(|| ctx.get_attr(def, "content"))?
        .clone();
    let base_loc = ctx.op(op).loc.clone().unwrap_or_default();
    let new = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out_ty.clone()],
        Some(format!("{base_loc}.affine_reshape")),
        InsertPos::Before(op),
    );
    ctx.set_attr(new, "content_bytes", bytes.clone());
    if ctx.op(def).attrs.get("content_bytes") == ctx.op(def).attrs.get("content") {
        ctx.set_attr(new, "content", bytes);
    }
    let tok = ctx.type_token(&out_ty);
    let key = derived_content_attr(ctx, def, format!("affine_reshape::{mapping:?}::t{tok}"));
    ctx.set_attr(new, "content_attr", key);
    crate::vpux::dialect::ie::propagate_storage_elem(ctx, new, def);
    let mapping_text = mapping
        .iter()
        .map(|g| {
            format!(
                "[{}]",
                g.iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let shape = out_ty.shape.raw();
    let shape_text = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    stamp_const_transform(
        ctx,
        new,
        def,
        format!("#const.AffineReshape<[{mapping_text}], [{shape_text}]>"),
    );
    Some(ctx.op(new).results[0])
}

// ---------------------------------------------------------------------------
// The remaining TransposeOp canonicalization patterns
// (transpose.cpp:155-386) + the ReshapeOp patterns (reshape.cpp:139-233)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// IE.ConvertLikeOp::ConvertConvertLikeToConvert (convertlike.cpp:33-53)
// ---------------------------------------------------------------------------

/// convertlike.cpp:41-48 — every ConvertLike becomes an IE.Convert on
/// its input with the output's element type (the `like` operand
/// drops); registered at :50-53.
struct ConvertConvertLikeToConvert;

impl RewritePattern for ConvertConvertLikeToConvert {
    fn name(&self) -> &'static str {
        "ConvertConvertLikeToConvert"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/convertlike.cpp:41-53"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ConvertLike"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ConvertLike") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let spelling = crate::vpux::lit::mlir::print_elem_spelling(out_ty.elem_type);
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let new = rw.create_before(op, OpName::new("IE", "Convert"), vec![input], vec![out_ty]);
        rw.ctx.op_mut(new).loc = Some(loc);
        rw.ctx.set_attr(
            new,
            "dst_elem_type",
            Attribute::Opaque(spelling.to_string()),
        );
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// IE.ScatterElementsUpdateOp::getCanonicalizationPatterns
// (scatter_elements_update.cpp:46-118)
// ---------------------------------------------------------------------------

/// scatter_elements_update.cpp:46-90 ConvertConstToAttr — the axis
/// const operand folds into the axis_value attr (i32 splat, the
/// reference's getSplatValue<int32_t>), a NEGATIVE axis normalized by
/// the input rank; the reduction / use_init_val attrs carry over.
struct ScatterElementsUpdateConvertConstToAttr;

impl RewritePattern for ScatterElementsUpdateConvertConstToAttr {
    fn name(&self) -> &'static str {
        "ScatterElementsUpdateConvertConstToAttr"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/scatter_elements_update.cpp:46-90"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScatterElementsUpdate"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ScatterElementsUpdate") {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() < 4 {
            return Ok(false);
        }
        let axis_const = rw.ctx.defining_op(rw.ctx.op(op).operands[3]);
        let Some(axis_const) = axis_const else {
            return Ok(false);
        };
        if rw.ctx.op(axis_const).name != OpName::new("const", "Declare") {
            return Ok(false);
        }
        // :60-62 — only splat axis constants (read as the const's own
        // element type, the i32 form the reference casts)
        let Some(axis) = const_splat_f64(rw.ctx, axis_const) else {
            return Ok(false);
        };
        let mut axis_value = axis as i64;
        // :68-71 — convert negative axis to positive
        let rank = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.shape.rank() as i64;
        if axis_value < 0 {
            axis_value += rank;
        }
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("IE", "ScatterElementsUpdate"),
            rw.ctx.op(op).operands[..3].to_vec(),
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = Some(loc);
        rw.ctx.set_attr(
            new,
            "axis_value",
            Attribute::Int {
                value: axis_value,
                width: 64,
            },
        );
        for carry in ["reduction", "use_init_val"] {
            if let Some(v) = rw.ctx.get_attr(op, carry).cloned() {
                rw.ctx.set_attr(new, carry, v);
            }
        }
        let new_result = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[new_result]);
        Ok(true)
    }
}

/// scatter_elements_update.cpp:93-115 FoldScatterSplatInputEqualsUpdates
/// — NONE reduction with splat input and updates of the SAME value
/// replaces the op with its input.
struct ScatterElementsUpdateFoldSplatInputEqualsUpdates;

impl RewritePattern for ScatterElementsUpdateFoldSplatInputEqualsUpdates {
    fn name(&self) -> &'static str {
        "ScatterElementsUpdateFoldSplatInputEqualsUpdates"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/scatter_elements_update.cpp:93-115"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScatterElementsUpdate"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ScatterElementsUpdate") {
            return Ok(false);
        }
        // :97-99 — only NONE reduction
        let is_none = match rw.ctx.get_attr(op, "reduction") {
            Some(Attribute::Opaque(t)) => t.contains("<NONE>"),
            _ => false,
        };
        if !is_none {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let updates = rw.ctx.op(op).operands[1 + 1];
        let Some(idef) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        let Some(udef) = rw.ctx.defining_op(updates) else {
            return Ok(false);
        };
        if rw.ctx.op(idef).name != OpName::new("const", "Declare")
            || rw.ctx.op(udef).name != OpName::new("const", "Declare")
        {
            return Ok(false);
        }
        // Const::getSplatValue<double> on both
        let (Some(iv), Some(uv)) = (const_splat_f64(rw.ctx, idef), const_splat_f64(rw.ctx, udef))
        else {
            return Ok(false);
        };
        if (iv - uv).abs() >= f64::EPSILON {
            return Ok(false);
        }
        rw.replace_op(op, &[input]);
        Ok(true)
    }
}

/// transpose.cpp:155-203 `FuseTransposes` — a Transpose whose input is a
/// single-use Transpose fuses into one Transpose with the composed order
/// (permMap.compose(prevPermMap): result[i] = prev[order[i]]).
struct FuseTransposes;

impl RewritePattern for FuseTransposes {
    fn name(&self) -> &'static str {
        "FuseTransposes"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/transpose.cpp:155-203"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        if !single_use(rw.ctx, input) {
            return Ok(false);
        }
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prev).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        let prev_order = ie::transpose_get_order(rw.ctx, prev)?;
        let order = ie::transpose_get_order(rw.ctx, op)?;
        // permMap.compose(prevPermMap) — out dim i of the composition
        // reads prev[order[i]]
        let composed: Vec<i64> = order.iter().map(|&o| prev_order[o as usize]).collect();
        let prev_input = rw.ctx.op(prev).operands[0];
        let out_ty = rw.ctx.op(op).results[0];
        let out_ty = rw.ctx.value(out_ty).ty.clone();
        let new = rw.create_before(op, ie::TRANSPOSE(), vec![prev_input], vec![out_ty]);
        rw.ctx.set_attr(new, "order", Attribute::IntArray(composed));
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new).loc = Some(format!("{base}.fused"));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// utils/permute_utils.cpp:12-38 `isTrivialPermute` — a permutation is
/// trivial when, after dropping the mem dims it maps to unit extents,
/// the remaining positions are non-decreasing.
pub fn is_trivial_permute(in_mem_shape: &[i64], perm: &[i64]) -> bool {
    let mut non_trivial: Vec<i64> = Vec::new();
    for &p in perm {
        if in_mem_shape[p as usize] == 1 {
            continue;
        }
        non_trivial.push(p);
    }
    non_trivial.windows(2).all(|w| w[0] <= w[1])
}

/// transpose.cpp:263-281 `isTrivialTransformation` — all dims > 1
/// preserve their relative order.
fn is_trivial_transformation(in_shape: &[i64], out_shape: &[i64]) -> bool {
    let diminished = |s: &[i64]| -> Vec<i64> { s.iter().copied().filter(|&d| d > 1).collect() };
    diminished(in_shape) == diminished(out_shape)
}

/// transpose.cpp:284-386 `ConvertTrivialTransposeToReshape` — a Transpose
/// whose permutation is trivial on the memory shape is a plain Reshape
/// (Reshape drops layout info, so the input order must be identity).
struct ConvertTrivialTransposeToReshape;

impl RewritePattern for ConvertTrivialTransposeToReshape {
    fn name(&self) -> &'static str {
        "ConvertTrivialTransposeToReshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/transpose.cpp:290-330"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        // :293-296 — the order must be in attr form (order_value)
        let Some(order) = rw
            .ctx
            .get_attr(op, "order")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
        else {
            return Ok(false);
        };
        let input = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        // :309-314 — IE.Reshape does not support dynamic shapes (see
        // reshape.cpp verifier): a trivial transpose that carries
        // dynamic (bounded) tensors cannot be lowered to IE.Reshape
        // without losing that information, so keep it as IE.Transpose
        let out_ty_chk = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let has_dynamic = in_ty
            .shape
            .raw()
            .iter()
            .chain(out_ty_chk.shape.raw().iter())
            .any(|&d| d == crate::vpux::ir::types::DYNAMIC_DIM);
        if has_dynamic {
            return Ok(false);
        }
        // :311-316 — the input order must be identity
        if !in_ty.order.is_identity() {
            return Ok(false);
        }
        // :318-326 — isTrivialPermute(inMemShape, perm)
        let mem = in_ty.mem_shape();
        if !is_trivial_permute(&mem, &order) {
            return Ok(false);
        }
        // :328-330 — replace with Reshape(input, outputShape)
        let out_shape = rw.ctx.op(op).results[0];
        let out_shape = rw.ctx.value(out_shape).ty.shape.raw().to_vec();
        let reshape = ie::create_reshape(rw, op, input, out_shape);
        let ro = rw.ctx.defining_op(reshape).unwrap();
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(ro).loc = Some(format!("{base}.as_reshape"));
        rw.replace_op(op, &[reshape]);
        Ok(true)
    }
}

/// transpose.cpp:331-386 `CollapseMutualTransposes` —
/// Transpose → Reshape → Transpose where the Reshape is trivial and the
/// second transpose cancels the first collapses to a single Reshape.
struct CollapseMutualTransposes;

impl RewritePattern for CollapseMutualTransposes {
    fn name(&self) -> &'static str {
        "CollapseMutualTransposes"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/transpose.cpp:331-386"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::TRANSPOSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        // canBeCollapsed (:284-305): the input is a
        // Reshape/AffineReshape/Squeeze/Unsqueeze whose input is a
        // Transpose; the reshape is trivial AND the outer pair is a
        // round-trip
        let last_input = rw.ctx.op(op).operands[0];
        let Some(reshape) = rw.ctx.defining_op(last_input) else {
            return Ok(false);
        };
        let reshape_name = rw.ctx.op(reshape).name.to_string();
        if !matches!(
            reshape_name.as_str(),
            "IE.Reshape" | "IE.AffineReshape" | "IE.Squeeze" | "IE.Unsqueeze"
        ) {
            return Ok(false);
        }
        let reshape_in = rw.ctx.op(reshape).operands[0];
        let Some(first_transpose) = rw.ctx.defining_op(reshape_in) else {
            return Ok(false);
        };
        if rw.ctx.op(first_transpose).name != ie::TRANSPOSE() {
            return Ok(false);
        }
        let first_in = rw.ctx.op(first_transpose).operands[0];
        let reshape_out = rw.ctx.op(reshape).results[0];
        let op_out = rw.ctx.op(op).results[0];
        // :300 — isTrivialTransformation on the RESHAPE's own operand/result
        let trivial_reshape = is_trivial_transformation(
            rw.ctx.value(reshape_in).ty.shape.raw(),
            rw.ctx.value(reshape_out).ty.shape.raw(),
        );
        let round_trip = is_trivial_transformation(
            rw.ctx
                .value(rw.ctx.op(first_transpose).operands[0])
                .ty
                .shape
                .raw(),
            rw.ctx.value(op_out).ty.shape.raw(),
        );
        if !trivial_reshape || !round_trip {
            return Ok(false);
        }
        // :332-353 — replace with Reshape(firstTransposeIn, outShape)
        let out_shape = rw.ctx.value(op_out).ty.shape.raw().to_vec();
        let reshape_new = ie::create_reshape(rw, op, first_in, out_shape);
        let ro = rw.ctx.defining_op(reshape_new).unwrap();
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(ro).loc = Some(format!("{base}.as_reshape"));
        rw.replace_op(op, &[reshape_new]);
        Ok(true)
    }
}

/// reshape.cpp:139-176 `FuseReshapes` — a Reshape whose input is a
/// Squeeze/Unsqueeze/Reshape/AffineReshape fuses over it.
struct FuseReshapes;

impl RewritePattern for FuseReshapes {
    fn name(&self) -> &'static str {
        "FuseReshapes"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/reshape.cpp:155-170"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::RESHAPE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::RESHAPE() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        let prev_name = rw.ctx.op(prev).name.to_string();
        if !matches!(
            prev_name.as_str(),
            "IE.Squeeze" | "IE.Unsqueeze" | "IE.Reshape" | "IE.AffineReshape"
        ) {
            return Ok(false);
        }
        let prev_input = rw.ctx.op(prev).operands[0];
        let out_shape = rw.ctx.op(op).results[0];
        let out_shape = rw.ctx.value(out_shape).ty.shape.raw().to_vec();
        let new = ie::create_reshape(rw, op, prev_input, out_shape);
        let no = rw.ctx.defining_op(new).unwrap();
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(no).loc = Some(format!("{base}.fused_with_other"));
        rw.replace_op(op, &[new]);
        Ok(true)
    }
}

// ---- the reassociation substrate (IE/utils/reshape_utils.cpp) ----

/// reshape_utils.cpp:60-77 `handleConsecutiveOnes`.
fn handle_consecutive_ones(
    in_shape: &[i64],
    out_shape: &[i64],
    start_in: &mut usize,
    start_out: &mut usize,
    reassoc: &mut Vec<Vec<i64>>,
) {
    let mut end_in = *start_in;
    while end_in < in_shape.len() && in_shape[end_in] == 1 {
        end_in += 1;
    }
    let mut end_out = *start_out;
    while end_out < out_shape.len() && out_shape[end_out] == 1 {
        end_out += 1;
    }
    while *start_in < end_in && *start_out < end_out {
        reassoc[*start_in].push(*start_out as i64);
        *start_in += 1;
        *start_out += 1;
    }
    while *start_in < end_in {
        reassoc[*start_in].push((*start_out - 1) as i64);
        *start_in += 1;
    }
    while *start_out < end_out {
        reassoc[*start_in - 1].push(*start_out as i64);
        *start_out += 1;
    }
}

/// reshape_utils.cpp:79-183 `createReassociationMap` (isExtension=false
/// via getReassociationMap :185-189). NOTE the C++ `MinDimension` holds a
/// REFERENCE to the outer loop index — `++minimum.shapeIdx` advances
/// `inIdx` or `outIdx` of the enclosing for loop; modeled here by the
/// (is_in_side) flag.
pub fn create_reassociation_map(in_shape: &[i64], out_shape: &[i64]) -> Option<Vec<Vec<i64>>> {
    let (in_size, out_size) = (in_shape.len(), out_shape.len());
    let next_dim_is_one =
        |shape: &[i64], index: usize| index + 1 < shape.len() && shape[index + 1] == 1;
    let remain_dim_are_ones = |shape: &[i64], index: usize| {
        if index + 1 > shape.len() {
            return false;
        }
        shape[index.min(shape.len())..].iter().all(|&s| s == 1)
    };
    // mlir::ShapedType::isDynamic — negative extents
    let is_dynamic = |v: i64| v < 0;
    let is_smaller_dim = |lhs: i64, rhs: i64| !is_dynamic(lhs) && (is_dynamic(rhs) || lhs < rhs);
    let divide_dim = |quotient: i64, dim: i64| -> Option<i64> {
        if dim == 1 {
            return Some(quotient);
        }
        if is_dynamic(dim) {
            return if is_dynamic(quotient) { Some(1) } else { None };
        }
        if dim == 0 {
            // PROBE: the reference's C++ `% 0` is UB it never reaches —
            // a 0-dim here means OUR graph diverged upstream. Print the
            // pair and decline (the reference's SIGFPE equivalent would
            // crash; we name the divergence loudly instead).
            eprintln!(
                "create_reassociation_map: divideDim({quotient}, {dim}) — in={in_shape:?} out={out_shape:?}",
            );
            return None;
        }
        if is_dynamic(quotient) || quotient % dim != 0 {
            return None;
        }
        Some(quotient / dim)
    };

    let mut reassoc: Vec<Vec<i64>> = vec![vec![]; in_size];
    let (mut in_idx, mut out_idx) = (0usize, 0usize);
    while in_idx < in_size && out_idx < out_size {
        if in_shape[in_idx] == 1 && out_shape[out_idx] == 1 {
            handle_consecutive_ones(in_shape, out_shape, &mut in_idx, &mut out_idx, &mut reassoc);
            if in_idx >= in_size || out_idx >= out_size {
                break;
            }
        }
        // :120-126 — isInputSmallerDim
        let is_input_smaller = is_smaller_dim(in_shape[in_idx], out_shape[out_idx])
            || (in_shape[in_idx] == out_shape[out_idx] && next_dim_is_one(in_shape, in_idx));
        // the MinDimension: which index advances + its shape + the large
        // dim quotient
        let (in_side, shape, mut large) = if is_input_smaller {
            (true, in_shape.to_vec(), out_shape[out_idx])
        } else {
            (false, out_shape.to_vec(), in_shape[in_idx])
        };
        // the do-while (:128-160): `++minimum.shapeIdx` advances the
        // outer index the minimum tracks; exit when it runs off the shape
        loop {
            let idx = if in_side { in_idx } else { out_idx };
            let quotient = divide_dim(large, shape[idx])?;
            reassoc[in_idx].push(out_idx as i64);
            large = quotient;
            if large == 1
                && (!next_dim_is_one(&shape, idx)
                    || (next_dim_is_one(in_shape, in_idx) && next_dim_is_one(out_shape, out_idx)))
            {
                break;
            }
            if in_side {
                in_idx += 1;
            } else {
                out_idx += 1;
            }
            let next_idx = if in_side { in_idx } else { out_idx };
            if next_idx >= shape.len() {
                break;
            }
        }
        // the for's `++inIdx, ++outIdx`
        in_idx += 1;
        out_idx += 1;
    }
    // :166-169 — a scalar input cannot become an AffineReshape
    if in_size == 0 {
        return None;
    }
    // :171-178 — trailing unit output dims join the last input group
    if in_idx == in_size && remain_dim_are_ones(out_shape, out_idx) {
        for gap in out_idx..out_size {
            reassoc[in_size - 1].push(gap as i64);
        }
        return Some(reassoc);
    }
    // :180-183 — unconsumed dims on either side
    if in_idx < in_size || out_idx < out_size {
        return None;
    }
    Some(reassoc)
}

/// const/utils/affine_reshape.cpp:137-171
/// `Const::inferAffineReshapeOutputLayout` — walk the input dims in
/// `inPerm` order pushing their mapped output dims; the input dim order
/// must not switch on repeated output dims; the result must be a
/// duplicate-free permutation.
pub fn infer_affine_reshape_output_layout(
    in_perm: &[crate::vpux::ir::types::Dim],
    dim_mapping: &[Vec<i64>],
) -> Option<DimsOrder> {
    let mut perm: Vec<crate::vpux::ir::types::Dim> = Vec::new();
    for (i, p) in in_perm.iter().enumerate() {
        for &dim in &dim_mapping[p.0 as usize] {
            let out_dim = crate::vpux::ir::types::Dim(dim);
            if !perm.is_empty() && perm.last() == Some(&out_dim) {
                // the input dim order must not switch
                if i > 0 && in_perm[i - 1].0 > p.0 {
                    return None;
                }
                continue;
            }
            perm.push(out_dim);
        }
    }
    let mut temp = perm.clone();
    temp.sort_by_key(|d| d.0);
    if temp.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    DimsOrder::from_permutation(&perm).ok()
}

/// reshape.cpp:189-222 `ConvertToAffineReshape` — a Reshape with a clear
/// input↔output dim mapping AND an inferable output layout becomes an
/// AffineReshape.
struct ConvertToAffineReshape;

impl RewritePattern for ConvertToAffineReshape {
    fn name(&self) -> &'static str {
        "ConvertToAffineReshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/reshape.cpp:200-222"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::RESHAPE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::RESHAPE() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let out_shape = rw.ctx.op(op).results[0];
        let out_ty = rw.ctx.value(out_shape).ty.clone();
        let out_shape = out_ty.shape.raw().to_vec();
        // :206-209 — the reassociation map must exist
        let Some(reassociation) = create_reassociation_map(&in_shape, &out_shape) else {
            return Ok(false);
        };
        // :211-217 — a valid output layout must be inferable
        let in_order = rw.ctx.value(input).ty.order;
        let Some(out_order) =
            infer_affine_reshape_output_layout(&in_order.to_permutation(), &reassociation)
        else {
            return Ok(false);
        };
        // :219-221 — the AffineReshape (dim_mapping as the StrArray of
        // comma-joined groups — the substrate's array-of-arrays encoding,
        // recorded judgment). replaceOpWithNewOp<IE::AffineReshapeOp>
        // types the result via AffineReshapeOp::inferReturnTypeComponents
        // (affine_reshape.cpp:29-63): the output LAYOUT is the inferred
        // one — NOT the Reshape's rank-canonical order.
        let mut ar_ty = out_ty.clone();
        ar_ty.order = out_order;
        let new = rw.create_before(
            op,
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![ar_ty],
        );
        // replaceOpWithNewOp carries the original op's loc
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            new,
            "dim_mapping",
            Attribute::StrArray(
                reassociation
                    .iter()
                    .map(|g| {
                        g.iter()
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .collect(),
            ),
        );
        rw.ctx
            .set_attr(new, "shape_value", Attribute::IntArray(out_shape));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// reshape.cpp:230-234 `IE::ReshapeOp::getCanonicalizationPatterns` as a
/// PatternSet seeding helper — the pattern list other passes
/// (uniquify_branches.cpp:1075-1076) graft onto their own sets.
pub(crate) fn add_reshape_canonicalization_patterns(set: &mut PatternSet) {
    set.add(Box::new(FuseReshapes));
    set.add(Box::new(ConvertToAffineReshape));
}

// ---------------------------------------------------------------------------
// VPU::ReshapeOp::getCanonicalizationPatterns
// (dialect/VPU/IR/ops/reshape.cpp:159-165) — FuseReshapes +
// ConvertToShapeCast + ConvertToAffineReshape, the VPU-dialect twins of
// the IE arms above. GQA15: the missing POST-ConvertLayers2VU
// Canonicalizer member of the lower-IE2VU pipeline
// (NPU37XX/conversion/pipelines.cpp:31-35: ConvertLayers2VU +
// Canonicalizer) is where the reference runs these on the VPU tail —
// dump-pinned (refdump 25839→26020): the scatter_k updates Reshape
// [1,4,64,2]→[4,1,1,128] becomes VPU.ShapeCast (the identity input
// order + equal-rank arm), the seqlens Reshapes become AffineReshapes.
// ---------------------------------------------------------------------------

/// reshape.cpp:86-107 `FuseReshapes` (VPU) — a Reshape over a
/// single-use Squeeze/Unsqueeze/Reshape/AffineReshape collapses to a
/// Reshape over the parent's operand.
struct VpuFuseReshapes;

impl RewritePattern for VpuFuseReshapes {
    fn name(&self) -> &'static str {
        "VpuFuseReshapes"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/IR/ops/reshape.cpp:86-107 (registered :159-165)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Reshape"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("VPU", "Reshape") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        // :92-95 — prevOp->hasOneUse()
        if rw.ctx.value(input).uses.len() != 1 {
            return Ok(false);
        }
        let prev_name = rw.ctx.op(prev).name.to_string();
        if !matches!(
            prev_name.as_str(),
            "VPU.Squeeze" | "VPU.Unsqueeze" | "VPU.Reshape" | "VPU.AffineReshape"
        ) {
            return Ok(false);
        }
        let prev_input = rw.ctx.op(prev).operands[0];
        let out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("VPU", "Reshape"),
            vec![prev_input],
            vec![out_ty],
        );
        rw.ctx
            .set_attr(new, "shape_value", Attribute::IntArray(out_shape));
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new).loc = Some(format!("{base}.fused_with_other"));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// reshape.cpp:49-76 `ConvertToShapeCast` (VPU) — a Reshape whose input
/// dims order is IDENTITY and whose in/out ranks are equal becomes a
/// ShapeCast carrying the shape_value as the shape attr.
struct VpuConvertToShapeCast;

impl RewritePattern for VpuConvertToShapeCast {
    fn name(&self) -> &'static str {
        "VpuConvertToShapeCast"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/IR/ops/reshape.cpp:49-76 (registered :159-165)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Reshape"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("VPU", "Reshape") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        // :64-65 — inputType.getDimsOrder().isIdentity() && rank equal
        let perm = in_ty.order.to_permutation();
        let identity = perm.iter().enumerate().all(|(i, d)| d.0 == i as i64);
        if !identity || in_ty.shape.raw().len() != out_ty.shape.raw().len() {
            return Ok(false);
        }
        // :67-71 — the shape_value attr must be present. The substrate
        // encodes IE/VPU Reshape's shape_value under the attr key
        // `shape` (ie.rs create_reshape + the c2V rename — a uniform
        // substrate encoding, see the IE.ShapeCast `shape` attr) OR
        // `shape_value` (the ConvertOpToDMA create_vpu_reshape + the
        // VpuFuseReshapes writers — the two spellings of the same
        // folded IntAttr, the gather axis_value/axis judgment)
        let Some(Attribute::IntArray(shape)) = rw
            .ctx
            .get_attr(op, "shape")
            .or_else(|| rw.ctx.get_attr(op, "shape_value"))
            .cloned()
        else {
            return Ok(false);
        };
        // :73-75 — VPU.ShapeCast(input, shapeValueAttr)
        let new = rw.create_before(
            op,
            OpName::new("VPU", "ShapeCast"),
            vec![input],
            vec![out_ty],
        );
        rw.ctx.set_attr(new, "shape", Attribute::IntArray(shape));
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// reshape.cpp:112-148 `ConvertToAffineReshape` (VPU) — a Reshape with
/// a clear reassociation map and an inferable output layout becomes an
/// AffineReshape.
struct VpuConvertToAffineReshape;

impl RewritePattern for VpuConvertToAffineReshape {
    fn name(&self) -> &'static str {
        "VpuConvertToAffineReshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/IR/ops/reshape.cpp:112-148 (registered :159-165)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Reshape"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("VPU", "Reshape") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let in_shape = in_ty.shape.raw().to_vec();
        let out_shape = out_ty.shape.raw().to_vec();
        // :129-132 — the reassociation map must exist
        let Some(reassociation) = create_reassociation_map(&in_shape, &out_shape) else {
            return Ok(false);
        };
        // :134-140 — a valid output layout must be inferable; the AR's
        // result type carries it (AffineReshapeOp's type inference — the
        // VPU twin of affine_reshape.cpp:29-63)
        let Some(out_order) =
            infer_affine_reshape_output_layout(&in_ty.order.to_permutation(), &reassociation)
        else {
            return Ok(false);
        };
        // :142-147 — the AffineReshape
        let mut ar_ty = out_ty.clone();
        ar_ty.order = out_order;
        let new = rw.create_before(
            op,
            OpName::new("VPU", "AffineReshape"),
            vec![input],
            vec![ar_ty],
        );
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            new,
            "dim_mapping",
            Attribute::StrArray(
                reassociation
                    .iter()
                    .map(|g| {
                        g.iter()
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .collect(),
            ),
        );
        rw.ctx
            .set_attr(new, "shape_value", Attribute::IntArray(out_shape));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

fn single_use(ctx: &crate::vpux::ir::IrContext, v: crate::vpux::ir::ValueId) -> bool {
    ctx.value(v).uses.len() == 1
}

// ---------------------------------------------------------------------------
// VPUIP::GenericReshapeOp::getCanonicalizationPatterns
// (VPUIP/IR/ops/generic_reshape.cpp:167-172) — FuseReshapes.
// GQA14: the [1]-SANDWICH COLLAPSE OWNER. The reference bufferizes the
// position_ids chain with the AR[1,1,1,1]→[1] + AR[1]→[1,1,1,1] pair
// intact (refdump 36070: VPUIP GR Subtract_462_18/19) and this pattern
// — the ONLY VPUIP.GenericReshape canonicalization — collapses the pair
// at the post-AddBuffersForNetResults canonicalizer (refdump 37333→
// 37755: both GRs gone, the two consumer Copies re-target the SW.Add's
// DDR copy directly). The fused GR(GR(x, t1), t2) → GR(x, t2) then hits
// the identity arm of GenericReshapeOp::fold (generic_reshape.cpp:125,
// already translated in try_fold) whenever t2 == x's type — the
// sandwich's exact form — leaving zero reshapes.
// ---------------------------------------------------------------------------

/// generic_reshape.cpp:144-165 `FuseReshapes` — a GenericReshape whose
/// input is another GenericReshape fuses into ONE GenericReshape over
/// the producer's input, keeping the OUTER's output type. NO other
/// guard (no single-use check — the producer stays for its other
/// users).
struct VPUIPFuseReshapes;

impl RewritePattern for VPUIPFuseReshapes {
    fn name(&self) -> &'static str {
        "VPUIPFuseReshapes"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/IR/ops/generic_reshape.cpp:144-165 (registered :167-172)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPUIP", "GenericReshape"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("VPUIP", "GenericReshape") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prev).name != OpName::new("VPUIP", "GenericReshape") {
            return Ok(false);
        }
        // replaceOpWithNewOp<VPUIP::GenericReshapeOp>(origOp,
        // origOp.getOutput().getType(), producerReshapeOp.getInput())
        // — the new op carries the original's loc
        let prev_input = rw.ctx.op(prev).operands[0];
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("VPUIP", "GenericReshape"),
            vec![prev_input],
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// VPUIP::SubViewOp::getCanonicalizationPatterns
// (dialect/VPUIP/IR/ops/subview.cpp:505-509) — ComposeSubView. DS52
// ROUND-6: the rotary pad_filter cluster's row-0 SubView ([1,16,1,1] over
// the 16x16 expanded buffer) with the element/row-1-15 child views on top
// — the reference composes both chains at the post-ConvertExpand
// canonicalizer (40xx DefaultHW pipelines.cpp:61) and the uncomposed
// shared intermediate then rides into WrapIntoAsyncRegions: the child
// regions capture the [1,16] value from the region that owns it, adding
// the extra token dep (ours 132<-10) the reference's composed graph never
// forms — the dep rotation behind the barrier-ID cascade (the
// managedBarrier/task.dma/workItem deltas).
// ---------------------------------------------------------------------------
/// subview.cpp:469-498 `ComposeSubView` — a SubView over another SubView
/// (both without the explicit staticStrides property) collapses to a
/// single SubView over the producer's source: offsets summed, sizes from
/// the inner view, the window type re-derived from the producer's source
/// (inferReturnTypes :380-381 extractViewTile — the source's strides ride
/// the window when the strides property is absent, :137-140
/// parseStaticStrides' default arm).
struct ComposeSubView;

impl RewritePattern for ComposeSubView {
    fn name(&self) -> &'static str {
        "ComposeSubView"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/IR/ops/subview.cpp:469-498 (registered :505-509)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPUIP", "SubView"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("VPUIP", "SubView") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prev).name != OpName::new("VPUIP", "SubView") {
            return Ok(false);
        }
        // :476-478 — decline when either view carries an explicit
        // staticStrides property
        if rw.ctx.get_attr(op, "static_strides").is_some()
            || rw.ctx.get_attr(prev, "static_strides").is_some()
        {
            return Ok(false);
        }
        let prev_offsets = rw
            .ctx
            .get_attr(prev, "static_offsets")
            .and_then(|a| a.as_int_array())
            .ok_or("ComposeSubView: producer without static_offsets")?
            .to_vec();
        let second_offsets = rw
            .ctx
            .get_attr(op, "static_offsets")
            .and_then(|a| a.as_int_array())
            .ok_or("ComposeSubView: op without static_offsets")?
            .to_vec();
        let sizes = rw
            .ctx
            .get_attr(op, "static_sizes")
            .and_then(|a| a.as_int_array())
            .ok_or("ComposeSubView: op without static_sizes")?
            .to_vec();
        // :480-484 — finalOffsets[i] = producer.offsets[i] + inner.offsets[i]
        let mut final_offsets = prev_offsets;
        for (i, o) in second_offsets.iter().enumerate() {
            final_offsets[i] += o;
        }
        // :486-490 — replaceOpWithNewOp<VPUIP::SubViewOp>(origOp,
        // producerSubViewOp.getSource(), finalOffsets, origOp sizes):
        // the new op keeps the original's loc; the driver's dead-op sweep
        // erases the producer once its last use is gone
        let src = rw.ctx.op(prev).operands[0];
        let inner_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let src_strides = rw.ctx.value(src).ty.get_strides();
        let sub_ty = crate::vpux::ir::types::NdType {
            strides: Some(src_strides),
            ..inner_ty
        };
        let new = rw.create_before(op, OpName::new("VPUIP", "SubView"), vec![src], vec![sub_ty]);
        rw.ctx.set_attr(
            new,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(final_offsets),
        );
        rw.ctx.set_attr(
            new,
            "static_sizes",
            crate::vpux::ir::Attribute::IntArray(sizes),
        );
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// affine_reshape.cpp:150-241 — IE::AffineReshapeOp::getCanonicalizationPatterns
// (:245-248): FuseAffineReshapes + FuseWithReshape. The zdec5 res-chain
// owner: the q-head as_fc output_reshape pairs (AR(8x128x1x1->8x128) +
// AR(8x128->1x8x2x64)) the reference collapses in the canonicalizer at
// the end of buildOperationConversionPipeline (the un-dumped prefix-62
// slot, between convert-gather and convert-nce-ops-to-4d; dump-pinned
// tree 61_165 -> 63_166: the pair becomes ONE IE.Reshape over the conv
// output — the reference keeps exactly 2 IE.Reshapes to the c2v entry).
// ---------------------------------------------------------------------------

/// affine_reshape.cpp:150-202 `FuseAffineReshapes` — the outer
/// AffineReshape over an inner AffineReshape: ONE AffineReshape when the
/// composed reassociation is expressible AND its inferred output layout
/// equals the outer's, else (output order NCHW) ONE plain Reshape over
/// the inner's input.
struct FuseAffineReshapes;

impl RewritePattern for FuseAffineReshapes {
    fn name(&self) -> &'static str {
        "FuseAffineReshapes"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/affine_reshape.cpp:150-202 (registered :245-248)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AffineReshape"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "AffineReshape") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prev).name != OpName::new("IE", "AffineReshape") {
            return Ok(false);
        }
        let prev_input = rw.ctx.op(prev).operands[0];
        let in_shape = rw.ctx.value(prev_input).ty.shape.raw().to_vec();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let out_shape = out_ty.shape.raw().to_vec();
        let in_order = rw.ctx.value(prev_input).ty.order;
        // :174-191 — the composed reassociation over the INNER's input
        // shape -> the OUTER's output shape
        if let Some(reassociation) = create_reassociation_map(&in_shape, &out_shape) {
            // :177-191 — an AR only when the inferred output layout
            // equals the outer's actual output order
            if let Some(layout) =
                infer_affine_reshape_output_layout(&in_order.to_permutation(), &reassociation)
            {
                if layout == out_ty.order {
                    let new = rw.create_before(
                        op,
                        OpName::new("IE", "AffineReshape"),
                        vec![prev_input],
                        vec![out_ty],
                    );
                    // replaceOpWithNewOp carries the original op's loc
                    rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
                    rw.ctx.set_attr(
                        new,
                        "dim_mapping",
                        Attribute::StrArray(
                            reassociation
                                .iter()
                                .map(|g| {
                                    g.iter()
                                        .map(|v| v.to_string())
                                        .collect::<Vec<_>>()
                                        .join(",")
                                })
                                .collect(),
                        ),
                    );
                    rw.ctx
                        .set_attr(new, "shape_value", Attribute::IntArray(out_shape));
                    let res = rw.ctx.op(new).results[0];
                    rw.replace_op(op, &[res]);
                    return Ok(true);
                }
            }
        }
        // :194-201 — Reshape's output dim order is limited to NCHW, so
        // the compiler will not fuse the ops otherwise
        if out_ty.order != DimsOrder::NCHW {
            return Ok(false);
        }
        let new = rw.create_before(op, ie::RESHAPE(), vec![prev_input], vec![out_ty]);
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        rw.ctx
            .set_attr(new, "shape", Attribute::IntArray(out_shape));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// affine_reshape.cpp:208-239 `FuseWithReshape` — the outer AffineReshape
/// over a Squeeze/Unsqueeze/Reshape becomes ONE plain Reshape over the
/// inner's input (if the result is a valid AffineReshape, Reshape's own
/// canonicalizer re-converts it).
struct FuseWithReshape;

impl RewritePattern for FuseWithReshape {
    fn name(&self) -> &'static str {
        "FuseWithReshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/affine_reshape.cpp:208-239 (registered :245-248)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "AffineReshape"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "AffineReshape") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if !matches!(
            rw.ctx.op(prev).name.to_string().as_str(),
            "IE.Squeeze" | "IE.Unsqueeze" | "IE.Reshape"
        ) {
            return Ok(false);
        }
        let prev_input = rw.ctx.op(prev).operands[0];
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let out_shape = out_ty.shape.raw().to_vec();
        let new = rw.create_before(op, ie::RESHAPE(), vec![prev_input], vec![out_ty]);
        // replaceOpWithNewOp carries the original op's loc
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        rw.ctx
            .set_attr(new, "shape", Attribute::IntArray(out_shape));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// IE::getConstParentOp (dialect/IE/utils/const_attributes.cpp:52-64) —
// walk the defining chain through the pure view/eltwise producers to a
// const.Declare.
// ---------------------------------------------------------------------------

fn get_const_parent(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let mut parent = ctx.defining_op(v)?;
    loop {
        let name = ctx.op(parent).name.to_string();
        if matches!(
            name.as_str(),
            "IE.FakeQuantize"
                | "IE.Transpose"
                | "IE.Negative"
                | "IE.Reshape"
                | "IE.Broadcast"
                | "IE.AffineReshape"
        ) {
            parent = ctx.defining_op(ctx.op(parent).operands[0])?;
        } else {
            break;
        }
    }
    if ctx.op(parent).name == OpName::new("const", "Declare") {
        Some(parent)
    } else {
        None
    }
}

/// IE::TransposeOp::fold's const half (transpose.cpp:364-370):
/// `cst.transform().transpose(orderAttr).get()` — the transposed const
/// MATERIALIZES the permuted content. For every logical output element,
/// the byte at the INPUT-order memory offset of the source logical index
/// moves to the OUTPUT-order memory offset of the destination (the same
/// element-by-element mapping `expand_content_bytes` uses; a Transpose
/// permutes the logical shape, the Reorder half only the order).
fn transpose_content_bytes(
    in_ty: &NdType,
    out_ty: &NdType,
    perm: &[i64],
    bytes: &[u8],
) -> Option<Vec<u8>> {
    let elem_bytes = (in_ty.elem_type.bit_width() / 8) as usize;
    if elem_bytes == 0 || bytes.len() % elem_bytes != 0 {
        return None;
    }
    let _in_shape = in_ty.shape.raw();
    let out_shape = out_ty.shape.raw();
    // element strides per MEMORY position, for one order+shape pair
    let mem_strides = |order: &DimsOrder, shape: &crate::vpux::ir::types::Shape| -> Vec<i64> {
        let mem = order.to_memory_order(shape);
        let mut s = vec![1i64; mem.len()];
        for i in (0..mem.len() - 1).rev() {
            s[i] = s[i + 1] * mem[i + 1];
        }
        s
    };
    let in_strides = mem_strides(&in_ty.order, &in_ty.shape);
    let out_strides = mem_strides(&out_ty.order, &out_ty.shape);
    let in_perm = in_ty.order.to_permutation();
    let out_perm = out_ty.order.to_permutation();
    let rank = out_shape.len();
    let total: i64 = out_shape.iter().product();
    // the window must cover the FULL shape (a symbolic splat's 1-elem
    // window declines — its materialization is bounded elsewhere);
    // this also bounds the output allocation
    if total < 0 || bytes.len() as i64 != total * elem_bytes as i64 {
        return None;
    }
    if total as usize * elem_bytes > crate::vpux::lit::mlir::MATERIALIZE_BOUND {
        return None;
    }
    let mut out = vec![0u8; total as usize * elem_bytes];
    // PERF (the stage32-zdec9 compile-perf round): the offsets are
    // linear in oidx — maintained incrementally instead of the
    // per-element O(rank) dot products + the per-element in_idx Vec
    // allocation (~41 ms on the zdec2 embedding consts, debug-built);
    // the (off, ooff) sequence is identical (the byte gates pin it).
    let inv_pos = |perm: &[crate::vpux::ir::types::Dim], dim: i64| -> i64 {
        perm.iter().position(|d| d.0 == dim).unwrap() as i64
    };
    // coefficient of oidx[j] in off: in_idx[perm[j]] = oidx[j], and
    // in_idx[p] rides in_strides at p's position in in_perm
    let in_c: Vec<i64> = (0..rank as i64)
        .map(|j| in_strides[inv_pos(&in_perm, perm[j as usize]) as usize])
        .collect();
    let out_c: Vec<i64> = (0..rank as i64)
        .map(|j| out_strides[inv_pos(&out_perm, j) as usize])
        .collect();
    let mut oidx = vec![0i64; rank];
    let mut off = 0i64;
    let mut ooff = 0i64;
    // PERF (part 2): the bulk-run arm — when the innermost non-trivial
    // out dim is contiguous in BOTH source and destination (equal
    // coefficients), the run block-copies (the element loop over the
    // run is the same permutation).
    let mut bulk_dim: Option<usize> = None;
    {
        let mut d = rank;
        while d > 0 {
            d -= 1;
            if out_shape[d] > 1 {
                // contiguity in BOTH — equal AND unit stride
                if in_c[d] == 1 && out_c[d] == 1 {
                    bulk_dim = Some(d);
                }
                break;
            }
        }
    }
    if let Some(d) = bulk_dim {
        let run = out_shape[d] as usize * elem_bytes;
        let outer: usize = out_shape[..d].iter().product::<i64>() as usize;
        for _ in 0..outer {
            let (s, t) = (off as usize * elem_bytes, ooff as usize * elem_bytes);
            out[t..t + run].copy_from_slice(&bytes[s..s + run]);
            let mut e = d;
            loop {
                if e == 0 {
                    break;
                }
                e -= 1;
                oidx[e] += 1;
                off += in_c[e];
                ooff += out_c[e];
                if oidx[e] < out_shape[e] {
                    break;
                }
                oidx[e] = 0;
                off -= out_shape[e] * in_c[e];
                ooff -= out_shape[e] * out_c[e];
            }
        }
        return Some(out);
    }
    for _ in 0..total {
        let (s, t) = (off as usize * elem_bytes, ooff as usize * elem_bytes);
        out[t..t + elem_bytes].copy_from_slice(&bytes[s..s + elem_bytes]);
        let mut d = rank;
        loop {
            if d == 0 {
                break;
            }
            d -= 1;
            oidx[d] += 1;
            off += in_c[d];
            ooff += out_c[d];
            if oidx[d] < out_shape[d] {
                break;
            }
            oidx[d] = 0;
            off -= out_shape[d] * in_c[d];
            ooff -= out_shape[d] * out_c[d];
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// IE.MatMulOp::getCanonicalizationPatterns (dialect/IE/IR/ops/matmul.cpp:
// 282-287): TransposeInputs then UseFullyConnected.
// ---------------------------------------------------------------------------

/// matmul.cpp:98-122 `VPU::MatMulOp::isSupported(arch, ...)` — the
/// specialized-config set (`supportedHeightWidthConfigs`) is EMPTY ("The
/// list is empty for now"), so the lookup fails for every shape; the
/// NPU37XX early-return is also a false. The function is constant-false
/// — transcribed as the named constant with the citation.
const VPU_MATMUL_IS_SUPPORTED: bool = false;

/// matmul.cpp:237-243 `isMatmulWithRHSTransposition` — the CANONICAL
/// MatMul form (IE/utils/matmul.cpp:218-220: `!transposeA && transposeB`
/// — the FullyConnected-ready shape). LFM r13: the guard was
/// transcribed as bare `transposeB`, which wrongly declined the
/// ta=true/tb=true form (the 10 conv.out_proj MatMuls — the first
/// ta-true class any campaign graph has carried); the canonicalizer's
/// TransposeInputs then never materialized the input transpose, the
/// MatMul survived unnormalized into the shrink/4D members, and
/// convert-matmul-to-conv ([84]: input2 must be rank 2) declined it —
/// the -160-conv/-160-slice DHW-38 census residue vs the reference's
/// own BEFORE dump (the out_proj K-split class).
fn is_matmul_with_rhs_transposition(ctx: &IrContext, op: OpId) -> bool {
    !ie::matmul_transpose_a(ctx, op) && ie::matmul_transpose_b(ctx, op)
}

/// matmul.cpp:206-281 `TransposeInputs` — normalize a 2D MatMul into the
/// canonical transposeA=false / transposeB=true form by materializing
/// IE.Transpose ops on the non-conforming side. Fires only when
/// VPU::MatMulOp::isSupported fails (always, above) and the RHS is not
/// already transposed.
struct TransposeInputs;

impl RewritePattern for TransposeInputs {
    fn name(&self) -> &'static str {
        "TransposeInputs"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/matmul.cpp:206-281"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::MATMUL() {
            return Ok(false);
        }
        if VPU_MATMUL_IS_SUPPORTED {
            return Ok(false);
        }
        if is_matmul_with_rhs_transposition(rw.ctx, op) {
            return Ok(false);
        }
        // :246-268 — the swap-last-two order per input rank (rank < 2
        // has no transposed form: transposedOrderAttr == nullptr → the
        // pattern fails).
        let swapped_order = |rank: usize| -> Option<Vec<i64>> {
            if rank < 2 {
                return None;
            }
            let mut perm: Vec<i64> = (0..rank as i64).collect();
            let last = rank - 1;
            perm.swap(last - 1, last);
            Some(perm)
        };
        let od = rw.ctx.op(op);
        let (input1, input2) = (od.operands[0], od.operands[1]);
        // :270-277 — getInput(!transposeA, input1): keep when already
        // transposed, else (ta=false) keep too — input1 needs NO
        // transpose when ta=false... the reference arg is `!getTransposeA()`
        // with the `if (isTranspose) return input` body: ta=false →
        // keep; ta=true → materialize the un-transpose.
        let new_input1 = if ie::matmul_transpose_a(rw.ctx, op) {
            let rank = rw.ctx.value(input1).ty.shape.rank();
            let Some(perm) = swapped_order(rank) else {
                return Ok(false);
            };
            let v = ie::create_transpose(rw, op, input1, perm);
            // :270-277 — appendLoc(matmulOp->getLoc(), "input_1") — the
            // same suffix discipline as the input_2 arm below (the
            // ta-true class this round unlocked)
            rw.ctx
                .op_mut(rw.ctx.defining_op(v).expect("transpose just created"))
                .loc = Some(format!(
                "{}.input_1",
                rw.ctx.op(op).loc.clone().unwrap_or_default()
            ));
            v
        } else {
            input1
        };
        // :278-282 — getInput(transposeB, input2): tb=false →
        // materialize the transpose; tb=true → keep.
        let new_input2 = if ie::matmul_transpose_b(rw.ctx, op) {
            input2
        } else {
            let rank = rw.ctx.value(input2).ty.shape.rank();
            let Some(perm) = swapped_order(rank) else {
                return Ok(false);
            };
            let v = ie::create_transpose(rw, op, input2, perm);
            rw.ctx
                .op_mut(rw.ctx.defining_op(v).expect("transpose just created"))
                .loc = Some(format!(
                "{}.input_2",
                rw.ctx.op(op).loc.clone().unwrap_or_default()
            ));
            v
        };
        // :284-287 — cloneMatMulOp(input1, input2, ta=false, tb=true)
        let new_mm = ie::clone_matmul(rw, op, new_input1, new_input2, Some(false), Some(true));
        let out = rw.ctx.op(new_mm).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// matmul.cpp:165-200 `UseFullyConnected` — a 2D MatMul in the canonical
/// (ta=false, tb=true) form with matching IC becomes IE.FullyConnected.
/// (The extended MatMul operands — bias/scale/zero_points — do not exist
/// on this substrate's MatMul form; the null checks are vacuous, cited.)
struct UseFullyConnected;

impl RewritePattern for UseFullyConnected {
    fn name(&self) -> &'static str {
        "UseFullyConnected"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/matmul.cpp:165-200"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::MATMUL() {
            return Ok(false);
        }
        // :175-178 — both operands 2D
        let od = rw.ctx.op(op);
        if od.operands.len() != 2 {
            return Ok(false);
        }
        let s1 = rw.ctx.value(od.operands[0]).ty.shape.raw().to_vec();
        let s2 = rw.ctx.value(od.operands[1]).ty.shape.raw().to_vec();
        if s1.len() != 2 || s2.len() != 2 {
            return Ok(false);
        }
        // :186-190 — no scale/zero points/bias operands (the substrate's
        // 2-operand MatMul form; the extended-form check is vacuous)
        // :192 — the canonical flag form
        if ie::matmul_transpose_a(rw.ctx, op) || !ie::matmul_transpose_b(rw.ctx, op) {
            return Ok(false);
        }
        // :193 — inShape[IC] == weightsShape[IC]
        if s1[1] != s2[1] {
            return Ok(false);
        }
        // :196-200 — FullyConnectedOp::create(input1, input2, nullptr),
        // same output type; extendOpLoc(newOp, "as_fc")
        let out_ty = rw.ctx.value(od.results[0]).ty.clone();
        let fc = rw.create_before(
            op,
            ie::FULLY_CONNECTED(),
            vec![od.operands[0], od.operands[1]],
            vec![out_ty],
        );
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(fc).loc = Some(format!("{base}.as_fc"));
        let out = rw.ctx.op(fc).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// IE.FullyConnectedOp::getCanonicalizationPatterns
// (dialect/IE/IR/ops/fully_connected.cpp:147-152): FuseFCAndBias.
// ---------------------------------------------------------------------------

/// fully_connected.cpp:100-147 `FuseFCAndBias` — Add(FC, const [1,C])
/// with the FC result single-use becomes the FC's bias operand.
struct FuseFCAndBias;

impl RewritePattern for FuseFCAndBias {
    fn name(&self) -> &'static str {
        "FuseFCAndBias"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/fully_connected.cpp:100-147"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Add") {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() != 2 {
            return Ok(false);
        }
        let (input1, input2) = (od.operands[0], od.operands[1]);
        // :105-107 — the FC result has one use (this Add)
        if !single_use(rw.ctx, input1) {
            return Ok(false);
        }
        // :109-111 — the bias is const (through the view chain)
        if get_const_parent(rw.ctx, input2).is_none() {
            return Ok(false);
        }
        // :113-117 — the producer is a bias-less FullyConnected
        let Some(fc) = rw.ctx.defining_op(input1) else {
            return Ok(false);
        };
        if rw.ctx.op(fc).name != ie::FULLY_CONNECTED() {
            return Ok(false);
        }
        if rw.ctx.op(fc).operands.len() != 2 {
            return Ok(false);
        }
        // :119-131 — both 2D, bias [1,C] with C == fcOutShape[C]
        let fc_out_shape = rw
            .ctx
            .value(rw.ctx.op(fc).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let bias_shape = rw.ctx.value(input2).ty.shape.raw().to_vec();
        if fc_out_shape.len() != 2 || bias_shape.len() != 2 {
            return Ok(false);
        }
        if bias_shape[0] != 1 {
            return Ok(false);
        }
        if bias_shape[1] != fc_out_shape[1] {
            return Ok(false);
        }
        // :133-141 — clone the FC, append the bias operand
        // (insertOperands at the end), extendOpLoc "as_fc"
        let out_ty = rw.ctx.value(rw.ctx.op(fc).results[0]).ty.clone();
        let new_fc = rw.create_before(
            op,
            ie::FULLY_CONNECTED(),
            vec![rw.ctx.op(fc).operands[0], rw.ctx.op(fc).operands[1], input2],
            vec![out_ty],
        );
        let base = rw.ctx.op(fc).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new_fc).loc = Some(format!("{base}.as_fc"));
        let out = rw.ctx.op(new_fc).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// IE.ScaleShiftOp::getCanonicalizationPatterns
// (dialect/IE/IR/ops/scale_shift.cpp:184-189): FuseScaleAndBias,
// FuseScaleShifts, FuseConvAndBias. FuseScaleShifts (the const-content
// product fusion, :78-162) is the recorded scoped gap — no corpus chain
// carries two consecutive ScaleShifts (mnist's two are on disjoint
// convs), see HOOK_GAPS.
// ---------------------------------------------------------------------------

/// The ScaleShift operand layout on this substrate: the optional
/// weights/biases ride as operandSegmentSizes [1, w, b]
/// (the printed `{operandSegmentSizes = array<i32: 1, 0, 1>}` form).
fn scale_shift_operands(ctx: &IrContext, op: OpId) -> (Option<ValueId>, Option<ValueId>) {
    let od = ctx.op(op);
    let seg = ctx
        .get_attr(op, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec());
    match seg.as_deref() {
        Some([1, 0, 1]) => (None, od.operands.get(1).copied()),
        Some([1, 1, 0]) => (od.operands.get(1).copied(), None),
        Some([1, 1, 1]) => (od.operands.get(1).copied(), od.operands.get(2).copied()),
        _ => (None, None),
    }
}

/// scale_shift.cpp:31-64 `FuseScaleAndBias` — ScaleShift(ScaleShift(x,
/// weights), biases) with the inner biases absent fuses into one
/// ScaleShift(x, weights, biases).
struct FuseScaleAndBias;

impl RewritePattern for FuseScaleAndBias {
    fn name(&self) -> &'static str {
        "FuseScaleAndBias"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/scale_shift.cpp:31-64"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScaleShift"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ScaleShift") {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let input = od.operands[0];
        let (weights, biases) = scale_shift_operands(rw.ctx, op);
        // :37-43 — no weights on the outer, single use, the producer is
        // a weights-only ScaleShift
        if weights.is_some() {
            return Ok(false);
        }
        if !single_use(rw.ctx, input) {
            return Ok(false);
        }
        let Some(biases) = biases else {
            return Ok(false);
        };
        let Some(scale_op) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(scale_op).name != OpName::new("IE", "ScaleShift") {
            return Ok(false);
        }
        let (scale_weights, scale_biases) = scale_shift_operands(rw.ctx, scale_op);
        if scale_biases.is_some() {
            return Ok(false);
        }
        let Some(scale_weights) = scale_weights else {
            return Ok(false);
        };
        // :46-58 — 4D output, C-dim match between weights and biases
        let mul_out_shape = rw
            .ctx
            .value(rw.ctx.op(scale_op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let weights_shape = rw.ctx.value(scale_weights).ty.shape.raw().to_vec();
        let bias_shape = rw.ctx.value(biases).ty.shape.raw().to_vec();
        if mul_out_shape.len() != 4 {
            return Ok(false);
        }
        if bias_shape.get(1) != weights_shape.get(1) {
            return Ok(false);
        }
        // :60-63 — the fused ScaleShift(input, weights, biases)
        let out_ty = rw.ctx.value(od.results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("IE", "ScaleShift"),
            vec![rw.ctx.op(scale_op).operands[0], scale_weights, biases],
            vec![out_ty],
        );
        rw.ctx.set_attr(
            new,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, 1, 1]),
        );
        let out = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// convolution_utils.cpp:272-283 `isFoldableConstFilter` — the filter is
/// compile-time constant, unwrapping the view-like producers and Concat.
fn is_foldable_const_filter(ctx: &IrContext, v: ValueId) -> bool {
    let Some(parent) = ctx.defining_op(v) else {
        return false;
    };
    let name = ctx.op(parent).name.to_string();
    if name == "const.Declare" {
        return true;
    }
    if matches!(
        name.as_str(),
        "IE.FakeQuantize"
            | "IE.Transpose"
            | "IE.Reshape"
            | "IE.Broadcast"
            | "IE.AffineReshape"
            | "IE.DynamicDequantize"
            | "IE.Concat"
    ) {
        return ctx
            .op(parent)
            .operands
            .iter()
            .all(|&o| is_foldable_const_filter(ctx, o));
    }
    false
}

/// convolution_utils.cpp:296-445 `FuseConvAndBias` — a weights-less
/// ScaleShift over a single-use Convolution folds into the conv's bias
/// operand. The GroupConvolution (:369-376) and TransposedConvolution
/// (:378-395) arms are LOUD (no corpus path reaches them); the
/// static-scale/scale-operand bias rescaling (:397-418) likewise (the
/// corpus convs carry neither static_scale nor a scale operand).
struct FuseConvAndBias;

impl RewritePattern for FuseConvAndBias {
    fn name(&self) -> &'static str {
        "FuseConvAndBias"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/utils/convolution_utils.cpp:296-445 (registered scale_shift.cpp:184-189)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ScaleShift"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ScaleShift") {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let input = od.operands[0];
        let (weights, biases) = scale_shift_operands(rw.ctx, op);
        // :297-306 — weights-less, single-use, const biases
        if weights.is_some() {
            return Ok(false);
        }
        if !single_use(rw.ctx, input) {
            return Ok(false);
        }
        let Some(biases) = biases else {
            return Ok(false);
        };
        if get_const_parent(rw.ctx, biases).is_none() {
            return Ok(false);
        }
        // :308-318 — the producer (through at most 2 FakeQuantizes —
        // none on the corpus, the loop is vacuous)
        let mut producer = rw.ctx.defining_op(input);
        for _ in 0..2 {
            match producer {
                Some(p) if rw.ctx.op(p).name == OpName::new("IE", "FakeQuantize") => {
                    if !single_use(rw.ctx, rw.ctx.op(p).operands[0]) {
                        return Ok(false);
                    }
                    producer = rw.ctx.defining_op(rw.ctx.op(p).operands[0]);
                }
                _ => break,
            }
        }
        let Some(producer) = producer else {
            return Ok(false);
        };
        let producer_name = rw.ctx.op(producer).name.to_string();
        if producer_name == "IE.GroupConvolution" || producer_name == "IE.TransposedConvolution" {
            return Err(format!(
                "FuseConvAndBias: the {producer_name} arm (convolution_utils.cpp:369-395) is not \
                 translated — no corpus path reaches it"
            ));
        }
        if producer_name != "IE.Convolution" {
            return Ok(false);
        }
        // :322-366 — the Convolution legality chain
        if !crate::vpux::dialect::layout_info::nce::is_supported_conv(
            rw.ctx, producer, false, false,
        )
        .map_err(|e| format!("FuseConvAndBias verifyKernel: {e}"))?
        {
            return Ok(false);
        }
        let filter = rw.ctx.op(producer).operands[1];
        if !is_foldable_const_filter(rw.ctx, filter) {
            return Ok(false);
        }
        if rw.ctx.get_attr(producer, "static_scale").is_some() {
            return Err(
                "FuseConvAndBias: the static_scale bias rescaling (convolution_utils.cpp:340-346, \
                 :397-418) is not translated — no corpus conv carries static_scale"
                    .into(),
            );
        }
        if rw.ctx.op(producer).operands.len() > 3 {
            return Err(
                "FuseConvAndBias: the scale-operand bias rescaling (convolution_utils.cpp:347-359, \
                 :397-418) is not translated — no corpus conv carries a scale operand"
                    .into(),
            );
        }
        // :368-380 — the bias shape restrictions: [1, C, 1, 1] with C ==
        // the conv output's C
        let conv_out_shape = rw
            .ctx
            .value(rw.ctx.op(producer).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let bias_shape = rw.ctx.value(biases).ty.shape.raw().to_vec();
        if bias_shape.len() != 4
            || bias_shape[0] != 1
            || bias_shape[1] != conv_out_shape[1]
            || bias_shape[2] != 1
            || bias_shape[3] != 1
        {
            return Ok(false);
        }
        // :397-418 — scale == 1 (no static_scale, no scale operand):
        // the bias passes through unchanged
        // :421-428 — the producer must not already carry a bias; clone
        // with the bias operand appended
        if rw.ctx.op(producer).operands.len() == 3 {
            return Ok(false);
        }
        let out_ty = rw.ctx.value(rw.ctx.op(producer).results[0]).ty.clone();
        let new_conv = rw.create_before(
            op,
            ie::CONVOLUTION(),
            vec![
                rw.ctx.op(producer).operands[0],
                rw.ctx.op(producer).operands[1],
                biases,
            ],
            vec![out_ty],
        );
        for (k, v) in rw.ctx.op(producer).attrs.clone() {
            rw.ctx.set_attr(new_conv, &k, v);
        }
        rw.ctx.op_mut(new_conv).loc = rw.ctx.op(producer).loc.clone();
        let out = rw.ctx.op(new_conv).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// IE::GroupConvolutionOp::getCanonicalizationPatterns
// (dialect/IE/IR/ops/convolution.cpp:357-360) — GroupsToAttr.
//
// LFM ROUND-12 ROOT (the temporal-conv [130] stop): the importer leaves
// `groups` unset (the group count rides the filter's [G, C/G, ...]
// leading dim, IE.cpp:1504-1505) and THIS canonicalizer arm is what
// normalizes the form: it stamps `groups = filterShape[0]` and collapses
// the filter to [G×C/G, ...]. Without it the LFM depthwise temporal conv
// ([1,2048,4] data over a [2048,1,1,3] filter) keeps its rank-4 filter
// into IE.convert-nce-ops-to-4d, whose legality gate
// `(filterRank + hasGroups) != 4` then fires ConvGeneralExpansion on the
// rank-4/rank-3 pair and EXTENDS the filter to rank 5
// ([2048,1,1,3,1]) — the 5-D kernel form that later breaks
// IE.convert-paddings-to-floor-mode's kernel derivation (k=[1,3,1] vs
// ksdp=2). With the arm firing at the first canonicalizer the filter is
// already [2048,1,3] + groups=2048, the gate reads (3+1) != 4, the
// extension appends Width=1 ([2048,1,3,1]) and the floor-mode pass sees
// the reference's own kernel [3,1] — the const-transform engine folding
// the whole chain over the base const as
// #const.AffineReshape<[[0],[1],[1],[2,3]], [2048,1,3,1]> (the
// reference's ie-exit form, refdump/lfm/lfm-ie-exit.BEFORE.ir:104).
// ---------------------------------------------------------------------------

/// convolution.cpp:299-355 `GroupsToAttr` — the groups-attr-less
/// GroupConvolution (the importer's form) re-stamped with
/// `groups = filterShape[0]` and the filter collapsed
/// `[G, C/G, ...] -> [G×C/G, ...]` (a createOrFold Reshape — const
/// inputs fold into the const's transform chain). Shape-conserving:
/// inferGroupConvolutionOutputShapeInfo (utils/infer_output_shape.cpp
/// :480-536) divides the input's C by groups on the attr form, so the
/// product infers the original output shape.
struct GroupsToAttr;

impl RewritePattern for GroupsToAttr {
    fn name(&self) -> &'static str {
        "GroupsToAttr"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/convolution.cpp:299-355 (registered :357-360)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "GroupConvolution"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "GroupConvolution") {
            return Ok(false);
        }
        // :302-304 — groups already stamped: decline
        if rw.ctx.get_attr(op, "groups").is_some() {
            return Ok(false);
        }
        let filter = rw.ctx.op(op).operands[1];
        let filter_shape = rw.ctx.value(filter).ty.shape.raw().to_vec();
        if filter_shape.len() < 2 {
            // the :312-313 shape[1] *= shape[0] / erase(begin) pair is UB
            // below rank 2 — no valid IE.GroupConvolution reaches it (the
            // op requires at least one spatial dim); decline loudly
            // rather than mirror the UB.
            return Err(format!(
                "GroupsToAttr: rank-{} filter {:?} — convolution.cpp:312 reads shape[1] \
                 out of bounds (no valid op reaches this)",
                filter_shape.len(),
                filter_shape
            ));
        }
        // :305-306 — groups = filterShape[0]
        let groups = filter_shape[0];

        // :308-320 — getNewShapeValue: shape[1] *= shape[0]; erase begin
        // (createOrFold<IE::ReshapeOp>(takeOpLoc(convOp, suffix), ...))
        let new_shape_value = |rw: &mut PatternRewriter, input: ValueId, suffix: &str| -> ValueId {
            let mut shape = rw.ctx.value(input).ty.shape.raw().to_vec();
            shape[1] *= shape[0];
            shape.remove(0);
            let loc = ie::take_op_loc(rw.ctx, op, suffix);
            ie::create_or_fold_reshape(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &loc,
                input,
                shape,
            )
        };

        // :322-344 — the FakeQuantize-filtered weights arm: the FQ over a
        // const.Declare input is rebuilt over the reshaped const + the
        // four reshaped bound tensors (the FQ's OTHER attrs — the
        // [103]-stamped precise-params pair among them — do NOT carry:
        // the create call passes levels + auto_broadcast only).
        let new_filter = match rw.ctx.defining_op(filter) {
            Some(fq) if rw.ctx.op(fq).name == OpName::new("IE", "FakeQuantize") => {
                let fq_input = rw.ctx.op(fq).operands[0];
                match rw.ctx.defining_op(fq_input) {
                    Some(cst) if rw.ctx.op(cst).name == OpName::new("const", "Declare") => {
                        let new_weights = new_shape_value(rw, fq_input, "weights");
                        let new_in_low = new_shape_value(rw, rw.ctx.op(fq).operands[1], "in_low");
                        let new_in_high = new_shape_value(rw, rw.ctx.op(fq).operands[2], "in_high");
                        let new_out_low = new_shape_value(rw, rw.ctx.op(fq).operands[3], "out_low");
                        let new_out_high =
                            new_shape_value(rw, rw.ctx.op(fq).operands[4], "out_high");
                        // FakeQuantizeOp::create(rewriter, weightsFQ->getLoc(), ...)
                        // — the result takes the reshaped weights' type
                        // (the FQ preserves the input element type).
                        let fq_ty = rw.ctx.value(new_weights).ty.clone();
                        let new_fq = rw.create_before(
                            op,
                            OpName::new("IE", "FakeQuantize"),
                            vec![
                                new_weights,
                                new_in_low,
                                new_in_high,
                                new_out_low,
                                new_out_high,
                            ],
                            vec![fq_ty],
                        );
                        rw.ctx.op_mut(new_fq).loc = rw.ctx.op(fq).loc.clone();
                        for key in ["levels_or_low_fp_type", "auto_broadcast"] {
                            if let Some(a) = rw.ctx.get_attr(fq, key).cloned() {
                                rw.ctx.set_attr(new_fq, key, a);
                            }
                        }
                        rw.ctx.op(new_fq).results[0]
                    }
                    // weightsFQ.getInput() not const-backed: newFilter
                    // stays the ORIGINAL filter (:321)
                    _ => filter,
                }
            }
            // :345-347 — the plain arm
            _ => new_shape_value(rw, filter, "weights"),
        };

        // :349-355 — replaceOpWithNewOp<IE::GroupConvolutionOp>: same
        // input/bias + the collapsed filter, the four array attrs carried
        // verbatim (getStridesAttr() & co — the ATTRS, not re-parsed
        // values) and the groups attr stamped; the result type is
        // re-inferred (shape-conserving — see the module note).
        let mut operands = vec![rw.ctx.op(op).operands[0], new_filter];
        if let Some(&bias) = rw.ctx.op(op).operands.get(2) {
            operands.push(bias);
        }
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_conv = rw.create_before(
            op,
            OpName::new("IE", "GroupConvolution"),
            operands,
            vec![out_ty],
        );
        rw.ctx.op_mut(new_conv).loc = rw.ctx.op(op).loc.clone();
        for key in [
            "strides",
            "pads_begin",
            "pads_end",
            "dilations",
            "post_op",
            "clamp",
            "output_padding",
            "input_padding",
        ] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_conv, key, a);
            }
        }
        rw.ctx.set_attr(
            new_conv,
            "groups",
            Attribute::Int {
                value: groups,
                width: 64,
            },
        );
        let out = rw.ctx.op(new_conv).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// IE::PadOp::getCanonicalizationPatterns
// (dialect/IE/IR/ops/pad.cpp:168-171) — ConvertConstToAttr.
//
// LFM ROUND-12 (the [216] adjust-layouts root, second layer): the
// importer creates the Pad with the pads as OPERANDS (IE.cpp:3554-3589,
// "the *_attr fields stay null"); THIS canonicalizer arm folds the
// const pads_begin/pads_end/pad_value operands into the
// pads_begin_attr/pads_end_attr/pad_value_attr attrs so the
// Pad-unwrapping passes ([140] negative-pad, [141] non-constant-pad,
// [143] pad-to-concat — all attr-form readers, pad_extract.cpp:20-26's
// missing-attr decline) can fire. Without it the LFM mask-pad
// ([1,1152]→[1,2303] BOOL CONSTANT) keeps its rank-1 pads OPERANDS
// into IE.adjust-layouts, whose SameAny SW model fills every input
// with input-0's order and dies on the rank check
// (ops_interfaces.cpp:397-405) — the reference unwraps the Pad at
// [143] (its ie-exit census carries NO IE.Pad; the mask-pad is the
// const.Declare + Concat pair).
//
// NOTE (recorded judgment): the substrate's Vec-operand model has no
// null slots for mlir's Optional operands — a PARTIAL fold (one pads
// operand const, the other not) drops exactly the folded operands.
// Every live graph's pads pair comes from one nGraph Pad node (both
// const or neither); the corner is recorded here, not worked around.
// ---------------------------------------------------------------------------

/// pad.cpp:66-160 `ConvertConstToAttr` — the const pads/pad_value
/// operands fold into their attrs; the pad_value operand is ALWAYS
/// dropped by the rebuild (nullptr in the create call — the attr
/// replaces it).
struct PadConvertConstToAttr;

impl RewritePattern for PadConvertConstToAttr {
    fn name(&self) -> &'static str {
        "PadConvertConstToAttr"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/pad.cpp:66-160 (registered :168-171)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Pad"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Pad") {
            return Ok(false);
        }
        // :69-72 — any attr already stamped: decline
        if rw.ctx.get_attr(op, "pads_begin_attr").is_some()
            || rw.ctx.get_attr(op, "pads_end_attr").is_some()
            || rw.ctx.get_attr(op, "pad_value_attr").is_some()
        {
            return Ok(false);
        }
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() < 3 {
            // the importer's form is 3-4 operands; the 1-operand attr
            // forms the Pad passes create carry all attrs and decline
            // above — nothing else reaches here
            return Ok(false);
        }
        // :76-89 — the const-ness gate: neither pads operand const ⇒
        // CONSTANT mode + const pad_value, else decline
        let is_const_declare = |v: ValueId| -> bool {
            rw.ctx
                .defining_op(v)
                .map(|d| rw.ctx.op(d).name == OpName::new("const", "Declare"))
                .unwrap_or(false)
        };
        let pads_begin_is_const = is_const_declare(operands[1]);
        let pads_end_is_const = is_const_declare(operands[2]);
        let pad_value = operands.get(3).copied();
        let pad_value_is_const = pad_value.map(is_const_declare).unwrap_or(false);
        if !pads_begin_is_const && !pads_end_is_const {
            let mode_is_constant = matches!(
                rw.ctx.get_attr(op, "mode"),
                Some(Attribute::Opaque(m))
                    if m.trim() == "#IE.pad_mode<CONSTANT>"
            );
            if !mode_is_constant {
                return Ok(false);
            }
            if !pad_value_is_const {
                return Ok(false);
            }
        }
        // extractPads (IE/utils/pad_extract.cpp:20-50, the 4-arg form):
        // a const operand is read (shape-validated), a non-const one
        // extracts EMPTY (the operand stays); the shape-mismatch is the
        // reference's errorAt decline.
        let input_rank = rw.ctx.value(operands[0]).ty.shape.raw().len();
        let extract_pads = |v: ValueId, is_const: bool| -> Result<Option<Vec<i64>>, String> {
            if !is_const {
                return Ok(None);
            }
            let shape = rw.ctx.value(v).ty.shape.raw().to_vec();
            if shape.len() != 1 || shape[0] != input_rank as i64 {
                // pad_extract.cpp:38-41
                return Err(format!(
                    "pad shape is not compatible with input tensor. The length of the list must \
                     be equal to the number of dimensions in the input tensor — \
                     at {:?}",
                    rw.ctx.op(op).loc
                ));
            }
            let def = rw.ctx.defining_op(v).unwrap();
            let Some((bytes, elem)) = const_value_window(rw.ctx, def) else {
                return Ok(None);
            };
            let width = (elem.bit_width() / 8).max(1) as usize;
            if bytes.is_empty() || bytes.len() % width != 0 {
                return Err(format!(
                    "pad const window is not a whole number of elements — at {:?}",
                    rw.ctx.op(op).loc
                ));
            }
            let mut values = Vec::with_capacity(bytes.len() / width);
            for c in bytes.chunks_exact(width) {
                let f = crate::vpux::lit::mlir::elem_to_f64(c, elem).ok_or_else(|| {
                    format!("pad const element decode — at {:?}", rw.ctx.op(op).loc)
                })?;
                values.push(f as i64);
            }
            Ok(Some(values))
        };
        // :100-105 — extractPads failures are declines
        let pads_begin = extract_pads(operands[1], pads_begin_is_const)?;
        let pads_end = extract_pads(operands[2], pads_end_is_const)?;
        // :107-109 — VPUX_THROW_WHEN both null (the malformed guard):
        // the 3-operand form always carries the pads pair, so a both-
        // empty extraction means neither operand was a readable const
        // DESPITE the gate above passing — the loud-unreachable arm
        if pads_begin.is_none() && pads_end.is_none() && pads_begin_is_const && pads_end_is_const {
            return Err(format!(
                "PadOp is malformed: required input 'pads_begin' is not provided — at {:?}",
                rw.ctx.op(op).loc
            ));
        }
        // :111-113 — pad_value: 1-element splat const → the f64 attr
        let mut pad_value_attr: Option<Attribute> = None;
        if let Some(pv) = pad_value {
            let ty = rw.ctx.value(pv).ty.clone();
            let num_elements: i64 = ty.shape.raw().iter().product();
            if num_elements != 1 {
                return Ok(false);
            }
            if !pad_value_is_const {
                // :129-131 errorAt — the decline
                return Ok(false);
            }
            let def = rw.ctx.defining_op(pv).unwrap();
            let Some((bytes, elem)) = const_value_window(rw.ctx, def) else {
                return Ok(false);
            };
            let width = (elem.bit_width() / 8).max(1) as usize;
            if bytes.is_empty() || bytes.len() % width != 0 {
                return Ok(false);
            }
            let first = &bytes[..width];
            if !bytes.chunks_exact(width).all(|c| c == first) {
                // :133-135 — not a splat: the decline
                return Ok(false);
            }
            let value = crate::vpux::lit::mlir::elem_to_f64(first, elem)
                .ok_or_else(|| format!("pad_value const decode — at {:?}", rw.ctx.op(op).loc))?;
            pad_value_attr = Some(Attribute::Float(value));
        }
        // :137-160 — replaceOpWithNewOp<IE::PadOp>: the folded operands
        // dropped, the attrs stamped, the optional attrs + mode carried
        let mut new_operands = vec![operands[0]];
        if pads_begin.is_none() {
            new_operands.push(operands[1]);
        }
        if pads_end.is_none() {
            new_operands.push(operands[2]);
        }
        // NOTE: the pad_value operand is ALWAYS dropped (the reference
        // passes nullptr — the attr replaces it; a non-const pad_value
        // declined above)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_pad = rw.create_before(op, OpName::new("IE", "Pad"), new_operands, vec![out_ty]);
        rw.ctx.op_mut(new_pad).loc = rw.ctx.op(op).loc.clone();
        for key in [
            "mode",
            "output_padding",
            "input_padding",
            "output_shape",
            "output_bounds",
        ] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_pad, key, a);
            }
        }
        if let Some(v) = pads_begin {
            rw.ctx
                .set_attr(new_pad, "pads_begin_attr", Attribute::IntArray(v));
        }
        if let Some(v) = pads_end {
            rw.ctx
                .set_attr(new_pad, "pads_end_attr", Attribute::IntArray(v));
        }
        if let Some(a) = pad_value_attr {
            rw.ctx.set_attr(new_pad, "pad_value_attr", a);
        }
        let out = rw.ctx.op(new_pad).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// IE.MemPermuteOp::getCanonicalizationPatterns
// (dialect/IE/IR/ops/mem_permute.cpp:706-712 + MemPermuteOp::fold :733-745)
//
// ROUND-4 FINDING (the live zdec2 dump chain): THESE patterns — not the
// MemPermute-positioning passes — own the reference's MemPermute
// population collapse. The live pair at the :311 canonicalizer site
// (docs/data/zdec2-ConvertToMemPermute-AFTER.ir = MP 46 / PC 24 / PQ 2
// entering it, vs docs/data/zdec2-PropagateMemPermuteThroughSoftMax-
// BEFORE.ir = MP 6 / PC 31 / PQ 0 after it): FuseMemPermutes composes
// the MP chains convert-to-mem-permute just created, ConvertToPermuteCast
// turns the mem-perm-trivial MPs into PermuteCasts (+7 PC), and
// FuseMemPermuteAndPermuteQuantize absorbs the 2 PermuteQuantizes. The
// positioning passes themselves are dump-proven no-ops on zdec2
// (MovePermutePostEltwise / ThroughEltwise / AdjustAroundOp: identical
// before/after; PropagateMemPermuteBeforeOp fires on the 2 qk chains).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// IE::StridedSliceOp::getCanonicalizationPatterns
// (dialect/IE/IR/ops/strided_slice.cpp:328-336) —
// ConvertNegStrideStridedSlice2Reverse, ConvertConstToAttr,
// ComposeStridedSlice (the reference's registration order) +
// StridedSliceOp::fold (:131-144, the identity window — the FoldKind
// arm below).
//
// LFM ROUND-14 (the 0-dim window-bounds root, the state-window half —
// THE STRIDEDSLICE PAIRING, piece 2): the importer creates the
// StridedSlice with begins/ends/strides as OPERANDS (parse_slice /
// parse_strided_slice — IE.cpp:3103-3123); THIS canonicalizer arm
// folds the const bounds into the begins/ends/strides attrs. THE
// LOAD-BEARING consequence, dump-pinned (r14-cp32-bracket.ir — the
// reference's own ConvertPrecisionToI32 boundary): the attr-form op
// has NO i64 bound operands, so it is LEGAL at ConvertPrecisionToI32
// (member 89) and resolves at the earlier ResolveStridedSlice sites
// with its INT64_MAX end intact — the reference enters member 89
// with the state window already `IE.Slice [0,0,1] [1,2048,3]`. OUR
// walk kept the operand form (this pattern was the recorded gap), so
// ConvertPrecisionToI32's type-conversion materialization truncated
// the INT64_MAX end const to the i32 -1 (the low half), the [151]
// resolve computed the window [2,3) → [1,2048,2] instead of
// [1,2048,3], and the MaxPool over it fed the DHW-73
// empty-input-window stop.
//
// THE PAIRING (docs/vpux-lfm-golden.md (c), the round-1 judgment):
// this pattern surfaces attr-form StridedSlices the resolve sites
// decline (the dynamic windows); those cross ConvertLayers2VPU as
// VPU.StridedSlice (RewriteStridedSlice — piece 3) and bufferize
// through the SubView+Copy pattern (bufferize_vpu_ops_interface.cpp:
// 192-212 — piece 4). The four pieces land as one unit; the qwen
// wall arbitrates byte-neutrality.
// ---------------------------------------------------------------------------

/// strided_slice.cpp:31-40 `extractValues` — the const operand wins,
/// the attr is the fallback (a non-const operand with no attr extracts
/// EMPTY and the operand stays).
fn strided_slice_extract(
    ctx: &IrContext,
    op: OpId,
    operand: ValueId,
    key: &str,
) -> Option<Vec<i64>> {
    if let Some(def) = ctx.defining_op(operand) {
        if ctx.op(def).name == OpName::new("const", "Declare") {
            // constInputToData — cast_vector<int64_t> over the window
            // (the round-1 widening arm's decode set)
            if let Some((bytes, elem)) = const_value_window(ctx, def) {
                let width = (elem.bit_width() / 8).max(1) as usize;
                if !bytes.is_empty() && bytes.len() % width == 0 {
                    let vals: Option<Vec<i64>> = match elem {
                        crate::vpux::ir::types::ElemType::I64 => Some(
                            bytes
                                .chunks_exact(8)
                                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                .collect(),
                        ),
                        crate::vpux::ir::types::ElemType::I32 => Some(
                            bytes
                                .chunks_exact(4)
                                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                                .collect(),
                        ),
                        crate::vpux::ir::types::ElemType::I16 => Some(
                            bytes
                                .chunks_exact(2)
                                .map(|c| i16::from_le_bytes(c.try_into().unwrap()) as i64)
                                .collect(),
                        ),
                        crate::vpux::ir::types::ElemType::I8 => {
                            Some(bytes.iter().map(|&b| b as i8 as i64).collect())
                        }
                        crate::vpux::ir::types::ElemType::U8 => {
                            Some(bytes.iter().map(|&b| b as i64).collect())
                        }
                        crate::vpux::ir::types::ElemType::U16 => Some(
                            bytes
                                .chunks_exact(2)
                                .map(|c| u16::from_le_bytes(c.try_into().unwrap()) as i64)
                                .collect(),
                        ),
                        crate::vpux::ir::types::ElemType::U32 => Some(
                            bytes
                                .chunks_exact(4)
                                .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i64)
                                .collect(),
                        ),
                        crate::vpux::ir::types::ElemType::U64 => Some(
                            bytes
                                .chunks_exact(8)
                                .map(|c| u64::from_le_bytes(c.try_into().unwrap()) as i64)
                                .collect(),
                        ),
                        crate::vpux::ir::types::ElemType::I1 => {
                            Some(bytes.iter().map(|&b| (b != 0) as i64).collect())
                        }
                        _ => None,
                    };
                    if vals.is_some() {
                        return vals;
                    }
                }
            }
        }
    }
    // the fallback: the attr
    ctx.get_attr(op, key)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

/// strided_slice.cpp:218-250 `ConvertConstToAttr` — the const
/// begins/ends/strides OPERANDS fold into the begins/ends/strides
/// attrs; an operand whose extraction is EMPTY (non-const, no attr)
/// stays an operand.
pub struct StridedSliceConvertConstToAttr;

impl RewritePattern for StridedSliceConvertConstToAttr {
    fn name(&self) -> &'static str {
        "StridedSliceConvertConstToAttr"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/strided_slice.cpp:218-250 (registered :328-336)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::STRIDED_SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "StridedSlice") {
            return Ok(false);
        }
        // :220-222 — all three bound operands must be present
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() < 4 {
            return Ok(false);
        }
        // extractData (:43-48): operand-first, attr fallback
        let begins = strided_slice_extract(rw.ctx, op, operands[1], "begins");
        let ends = strided_slice_extract(rw.ctx, op, operands[2], "ends");
        let strides = strided_slice_extract(rw.ctx, op, operands[3], "strides");
        // :233-235 — an empty extraction keeps the operand (nullptr
        // attr), a non-empty one drops it
        if begins.is_none() && ends.is_none() && strides.is_none() {
            return Ok(false);
        }
        // :237-250 — replaceOpWithNewOp: the input + the surviving
        // operands, the stamped attrs, the masks carried verbatim
        let mut new_operands = vec![operands[0]];
        let mut take = |extracted: &Option<Vec<i64>>, operand: ValueId| match extracted {
            Some(v) => Some(v.clone()),
            None => {
                new_operands.push(operand);
                None
            }
        };
        let begins_attr = take(&begins, operands[1]);
        let ends_attr = take(&ends, operands[2]);
        let strides_attr = take(&strides, operands[3]);
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_op = rw.create_before(op, ie::STRIDED_SLICE(), new_operands, vec![out_ty]);
        rw.ctx.op_mut(new_op).loc = rw.ctx.op(op).loc.clone();
        for (k, v) in [
            ("begins", begins_attr),
            ("ends", ends_attr),
            ("strides", strides_attr),
        ] {
            if let Some(v) = v {
                rw.ctx.set_attr(new_op, k, Attribute::IntArray(v));
            }
        }
        for key in [
            "begin_mask",
            "end_mask",
            "new_axis_mask",
            "shrink_axis_mask",
            "ellipsis_mask",
        ] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_op, key, a);
            }
        }
        let out = rw.ctx.op(new_op).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// strided_slice.cpp:159-212 `ComposeStridedSlice` — the
/// StridedSlice-of-StridedSlice fusion over two SIMPLIFIED
/// (all-zero-mask, positive-bounds) slices: begin = first.begin +
/// next.begin * first.stride, end = first.begin + next.end *
/// first.stride, stride = the product; the >2-strides>1 decline rides.
pub struct StridedSliceComposeStridedSlice;

impl RewritePattern for StridedSliceComposeStridedSlice {
    fn name(&self) -> &'static str {
        "StridedSliceComposeStridedSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/strided_slice.cpp:159-212 (registered :328-336)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::STRIDED_SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "StridedSlice") {
            return Ok(false);
        }
        // isSimplified (:107-124) — the attr form with all-zero masks
        // and positive bounds (both slices)
        let simplified = |op: OpId| -> bool {
            let masks_all_zero = |key: &str| -> bool {
                rw.ctx
                    .get_attr(op, key)
                    .and_then(|a| a.as_int_array())
                    .map(|v| v.iter().all(|&x| x == 0))
                    .unwrap_or(true)
            };
            let attr_all_positive = |key: &str| -> bool {
                rw.ctx
                    .get_attr(op, key)
                    .and_then(|a| a.as_int_array())
                    .map(|v| v.iter().all(|&x| x >= 0))
                    .unwrap_or(false)
            };
            masks_all_zero("new_axis_mask")
                && masks_all_zero("shrink_axis_mask")
                && masks_all_zero("ellipsis_mask")
                && masks_all_zero("begin_mask")
                && masks_all_zero("end_mask")
                && attr_all_positive("begins")
                && attr_all_positive("ends")
        };
        if !simplified(op) {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prod) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prod).name != OpName::new("IE", "StridedSlice") || !simplified(prod) {
            return Ok(false);
        }
        let arr = |o: OpId, key: &str| -> Option<Vec<i64>> {
            rw.ctx
                .get_attr(o, key)
                .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
        };
        let (Some(first_begin), Some(_first_end), Some(first_stride)) =
            (arr(prod, "begins"), arr(prod, "ends"), arr(prod, "strides"))
        else {
            return Ok(false);
        };
        let (Some(next_begin), Some(next_end), Some(next_stride)) =
            (arr(op, "begins"), arr(op, "ends"), arr(op, "strides"))
        else {
            return Ok(false);
        };
        if first_begin.len() != next_begin.len() {
            return Ok(false);
        }
        let mut result_begin = next_begin.clone();
        let mut result_end = next_end.clone();
        let mut result_stride = next_stride.clone();
        for i in 0..first_begin.len() {
            result_begin[i] = first_begin[i] + next_begin[i] * first_stride[i];
            result_end[i] = first_begin[i] + next_end[i] * first_stride[i];
            result_stride[i] = first_stride[i] * next_stride[i];
        }
        // :197-201 — strides > 1 on more than 2 axes decline
        if result_stride.iter().filter(|&&s| s > 1).count() > 2 {
            return Ok(false);
        }
        // :204-212 — the fused op over the PRODUCER's input, the
        // composed bounds as attrs; the outer op's bound operands and
        // masks carried verbatim (the substrate's model: the composed
        // attrs + the masks; the bound operands drop with the attrs
        // stamped)
        let prod_input = rw.ctx.op(prod).operands[0];
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_op = rw.create_before(op, ie::STRIDED_SLICE(), vec![prod_input], vec![out_ty]);
        let loc = ie::take_op_loc(rw.ctx, op, "composed");
        rw.ctx.op_mut(new_op).loc = Some(loc);
        for (k, v) in [
            ("begins", result_begin),
            ("ends", result_end),
            ("strides", result_stride),
        ] {
            rw.ctx.set_attr(new_op, k, Attribute::IntArray(v));
        }
        for key in [
            "begin_mask",
            "end_mask",
            "new_axis_mask",
            "shrink_axis_mask",
            "ellipsis_mask",
        ] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_op, key, a);
            }
        }
        let out = rw.ctx.op(new_op).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// strided_slice.cpp:263-310 `ConvertNegStrideStridedSlice2Reverse` —
/// a single negative stride (the others positive) with |end| >= dim
/// and begin == -1 becomes an IE.ReverseSequence. The campaign graphs
/// carry no negative-stride slices; the gates translate 1:1 so a
/// future graph fails loudly at the un-translated ReverseSequence
/// creation rather than silently diverging.
pub struct StridedSliceConvertNegStride2Reverse;

impl RewritePattern for StridedSliceConvertNegStride2Reverse {
    fn name(&self) -> &'static str {
        "StridedSliceConvertNegStride2Reverse"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/strided_slice.cpp:263-310 (registered :328-336)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::STRIDED_SLICE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "StridedSlice") {
            return Ok(false);
        }
        // :266-268 — the bound OPERANDS must be present (the attr form
        // declines — the reference's nullptr guard)
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() < 4 {
            return Ok(false);
        }
        let Some(strides) = strided_slice_extract(rw.ctx, op, operands[3], "strides") else {
            return Ok(false);
        };
        // :275-280 — exactly one negative stride
        let negatives = strides.iter().filter(|&&s| s < 0).count();
        if negatives != 1 {
            return Ok(false);
        }
        let Some(begins) = strided_slice_extract(rw.ctx, op, operands[1], "begins") else {
            return Ok(false);
        };
        let Some(ends) = strided_slice_extract(rw.ctx, op, operands[2], "ends") else {
            return Ok(false);
        };
        let in_shape = rw.ctx.value(operands[0]).ty.shape.raw().to_vec();
        let mut seq_len = Vec::new();
        let mut seq_axis = 0usize;
        for (i, &s) in strides.iter().enumerate() {
            if s < 0 {
                // :285-287 — |end| >= dim and begin == -1 (the full-axis
                // reverse)
                if ends[i].abs() < in_shape[i] || begins[i] != -1 {
                    return Ok(false);
                }
                seq_axis = i;
                seq_len.push(in_shape[i]);
            }
        }
        // :289-296 — the seq axis must not be the first non-1 axis
        let first_non_one = in_shape
            .iter()
            .position(|&d| d > 1)
            .unwrap_or(in_shape.len());
        if seq_axis == first_non_one {
            return Ok(false);
        }
        // :298-310 — replaceOpWithNewOp<IE::ReverseSequenceOp> — the
        // substrate has no IE.ReverseSequence; the firing class (a
        // graph carrying a full-axis negative-stride slice) is the
        // recorded gap, loud.
        Err(format!(
            "ConvertNegStrideStridedSlice2Reverse: the IE.ReverseSequence product at {:?} \
             is not translated (strided_slice.cpp:298-310) — the campaign graphs carry \
             no negative-stride slices",
            rw.ctx.op(op).loc
        ))
    }
}

// IE.MemPermuteOp::getCanonicalizationPatterns
/// MemPermute, a PermuteCast, or a PermuteQuantize) is replaced by ONE
/// permute over the inner op's input with the COMPOSED mem_perm
/// (f_total(i) = f_prev(f_cur(i)) in memory positions) and the outer
/// op's dst_order + result type.
fn fuse_permutations(rw: &mut PatternRewriter, op: OpId, prev_name: &str) -> Result<bool, String> {
    // the driver's op list is the UNION of all pattern roots — each
    // pattern re-checks its own root (the mlir OpRewritePattern match)
    if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
        return Ok(false);
    }
    let input = rw.ctx.op(op).operands[0];
    let Some(prev) = rw.ctx.defining_op(input) else {
        return Ok(false);
    };
    if rw.ctx.op(prev).name != OpName::new("IE", prev_name) {
        return Ok(false);
    }
    // permute_infer.hpp:31-37 — an inner MemPermute feeding MORE than
    // one user is only fused when every user is a MemPermute (sequential
    // beats parallel for the DPU)
    if rw.ctx.op(prev).name.op == "MemPermute" {
        let prev_result = rw.ctx.op(prev).results[0];
        let uses = rw.ctx.value(prev_result).uses.clone();
        let one_use = uses.len() == 1;
        let all_mem_permute = uses.iter().all(|u| rw.ctx.op(u.op).name.op == "MemPermute");
        if !one_use && !all_mem_permute {
            return Ok(false);
        }
    }
    // the composed mem_perm (mlir AffineMap compose — the semantic total)
    let cur_perm = crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_mem_perm(
        rw.ctx, op,
    )
    .ok_or_else(|| {
        format!(
            "fusePermutations: the outer MemPermute has no mem_perm (attrs: {:?}, loc: {:?}, name: {})",
            rw.ctx.op(op).attrs,
            rw.ctx.op(op).loc,
            rw.ctx.op(op).name
        )
    })?;
    let prev_perm =
        crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_mem_perm(
            rw.ctx, prev,
        )
        .ok_or_else(|| format!("fusePermutations: the inner {prev_name} has no mem_perm"))?;
    let rank = cur_perm.num_dims();
    let total: Vec<crate::vpux::ir::types::Dim> = (0..rank)
        .map(|i| {
            let cur_pos = cur_perm.dim_at(i).expect("dim_at");
            prev_perm.dim_at(cur_pos.0 as usize).expect("dim_at")
        })
        .collect();
    let total_order =
        crate::vpux::ir::types::DimsOrder::from_permutation(&total).map_err(|e| e.to_string())?;
    // permute_infer.hpp:44-60 — the replacement keeps the OUTER op's
    // type + dst_order, reads the inner op's input; a PermuteCast only
    // when BOTH were PermuteCasts (the callers root at MemPermute, so
    // the replacement is always a MemPermute here)
    let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
    let prev_input = rw.ctx.op(prev).operands[0];
    let dst_order = rw
        .ctx
        .get_attr(op, "dst_order")
        .expect("MemPermute dst_order")
        .clone();
    let new = rw.create_before(
        op,
        OpName::new("IE", "MemPermute"),
        vec![prev_input],
        vec![out_ty],
    );
    rw.ctx.set_attr(new, "dst_order", dst_order.clone());
    rw.ctx.set_attr(
        new,
        "mem_perm",
        Attribute::Opaque(ie::order_attr_str(&total_order)),
    );
    // takeOpLoc(permuteOp, "memperm_{0}", newMemPerm) — :45. The {0}
    // formats via DimsOrder::printFormat (dims_order.cpp:368-374): the
    // canonical name, else the `[d1, d0, ...]` permutation print (the
    // reference dumps' `memperm_[d1, d2, d3, d0]` / `memperm_NHCW`
    // tags). GQA/MNIST RECONCILE: this was previously the raw code
    // digits (`memperm_9025`) — no gate pins the digits form, and the
    // reference's own tags are the printFormat spelling.
    let tag = {
        let name = total_order.canonical_name();
        if !name.is_empty() {
            name.to_string()
        } else {
            format!(
                "[{}]",
                total_order
                    .to_permutation()
                    .iter()
                    .map(|d| format!("d{}", d.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    };
    let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new).loc = Some(format!("{base}.memperm_{tag}"));
    let res = rw.ctx.op(new).results[0];
    rw.replace_op(op, &[res]);
    Ok(true)
}

/// mem_permute.cpp:50-67 `FuseMemPermutes`.
pub struct FuseMemPermutes;
impl RewritePattern for FuseMemPermutes {
    fn name(&self) -> &'static str {
        "FuseMemPermutes"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/mem_permute.cpp:50-67 + utils/permute_infer.hpp:19-61"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        fuse_permutations(rw, op, "MemPermute")
    }
}

/// mem_permute.cpp:75-92 `FusePermCastAndMemPerm` — PermuteCast →
/// MemPermute becomes one MemPermute.
pub struct FusePermCastAndMemPerm;
impl RewritePattern for FusePermCastAndMemPerm {
    fn name(&self) -> &'static str {
        "FusePermCastAndMemPerm"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/mem_permute.cpp:75-92 + utils/permute_infer.hpp:19-61"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        fuse_permutations(rw, op, "PermuteCast")
    }
}

// permute_cast.cpp:90-93 `IE::PermuteCastOp::getCanonicalizationPatterns`
/// — the two PC-rooted arms of fusePermutations (permute_infer.hpp:19-61).
/// The composition core is shared with the MemPermute-rooted patterns
/// above (the same total-perm derivation, dump-validated there); the
/// differences per the reference:
/// - the replacement kind: PC∘PC fuses into a PermuteCast
///   (`canFuseIntoPermuteCastOp`, permute_infer.hpp:44-49), a PC over a
///   MemPermute into a MemPermute (:51-58);
/// - the multi-use gate (:31-37) only applies when the INNER op is a
///   MemPermute — a PermuteCast inner fuses regardless of its uses;
/// - the loc tag is takeOpLoc(outer, "memperm_{0}", DimsOrder) —
///   DimsOrder::printFormat (dims_order.cpp:368-374): the canonical
///   name, else the `[d1, d0, ...]` permutation print.
fn fuse_permutations_pc_rooted(
    rw: &mut PatternRewriter,
    op: OpId,
    prev_name: &str,
) -> Result<bool, String> {
    if rw.ctx.op(op).name != ie::PERMUTE_CAST() {
        return Ok(false);
    }
    let input = rw.ctx.op(op).operands[0];
    let Some(prev) = rw.ctx.defining_op(input) else {
        return Ok(false);
    };
    if rw.ctx.op(prev).name != OpName::new("IE", prev_name) {
        return Ok(false);
    }
    // permute_infer.hpp:31-37 — the multi-user decline applies only to
    // a MemPermute inner (sequential beats parallel for the DPU)
    if rw.ctx.op(prev).name.op == "MemPermute" {
        let prev_result = rw.ctx.op(prev).results[0];
        let uses = rw.ctx.value(prev_result).uses.clone();
        let one_use = uses.len() == 1;
        let all_mem_permute = uses.iter().all(|u| rw.ctx.op(u.op).name.op == "MemPermute");
        if !one_use && !all_mem_permute {
            return Ok(false);
        }
    }
    let parse = crate::vpux::passes::propagate_mem_permute_through_softmax::parse_order_attr;
    let cur_perm = parse(
        rw.ctx
            .get_attr(op, "mem_perm")
            .expect("PermuteCast mem_perm"),
    )
    .ok_or("FusePermuteCasts: the outer PermuteCast has no mem_perm")?;
    let prev_perm = parse(
        rw.ctx
            .get_attr(prev, "mem_perm")
            .expect("PermuteCast-rooted inner mem_perm"),
    )
    .ok_or("FusePermuteCasts: the inner op has no mem_perm")?;
    let rank = cur_perm.num_dims();
    let total: Vec<crate::vpux::ir::types::Dim> = (0..rank)
        .map(|i| {
            let cur_pos = cur_perm.dim_at(i).expect("dim_at");
            prev_perm.dim_at(cur_pos.0 as usize).expect("dim_at")
        })
        .collect();
    let total_order =
        crate::vpux::ir::types::DimsOrder::from_permutation(&total).map_err(|e| e.to_string())?;
    // dims_order.cpp:368-374 printFormat — the canonical name, else the
    // permutation print (`[d1, d0, d2, d3]` in the reference dumps)
    let tag = {
        let name = total_order.canonical_name();
        if !name.is_empty() {
            name.to_string()
        } else {
            format!(
                "[{}]",
                total_order
                    .to_permutation()
                    .iter()
                    .map(|d| format!("d{}", d.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    };
    let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
    let prev_input = rw.ctx.op(prev).operands[0];
    let dst_order = rw
        .ctx
        .get_attr(op, "dst_order")
        .expect("PermuteCast dst_order")
        .clone();
    // canFuseIntoPermuteCastOp (:44-49): both PermuteCast — else the
    // MemPermute product (:51-58)
    let replacement = if prev_name == "PermuteCast" {
        ie::PERMUTE_CAST()
    } else {
        OpName::new("IE", "MemPermute")
    };
    let new = rw.create_before(op, replacement, vec![prev_input], vec![out_ty]);
    rw.ctx.set_attr(new, "dst_order", dst_order);
    rw.ctx.set_attr(
        new,
        "mem_perm",
        Attribute::Opaque(ie::order_attr_str(&total_order)),
    );
    // takeOpLoc(permuteOp, "memperm_{0}", DimsOrder) — :45
    let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(new).loc = Some(format!("{base}.memperm_{tag}"));
    let res = rw.ctx.op(new).results[0];
    rw.replace_op(op, &[res]);
    Ok(true)
}

// permute_cast.cpp:58-66 + 76-81 `FusePermuteCasts` — the outer
// PermuteCast over an inner PermuteCast becomes ONE PermuteCast over

/// permute_cast.cpp:60-74 `FusePermuteCasts` — the outer PermuteCast
/// whose input is another PermuteCast becomes ONE PermuteCast over the
/// inner input with the COMPOSED mem_perm (permute_infer.hpp:19-61,
/// the canFuseIntoPermuteCastOp arm :46-53). The gqa-rot carrier: the
/// ConvertMemPermuteToOp products carry PC(PC(x)) ladders around the
/// value-chain identity MaxPool (the reference's own canonicalizer
/// collapses them to the single PC form of gqa-c2v-AFTER.ir :59/:61).
pub struct FusePermuteCasts;
impl RewritePattern for FusePermuteCasts {
    fn name(&self) -> &'static str {
        "FusePermuteCasts"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/permute_cast.cpp:58-66,76-81 + utils/permute_infer.hpp:19-61"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::PERMUTE_CAST())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        fuse_permutations_pc_rooted(rw, op, "PermuteCast")
    }
}

/// permute_cast.cpp:68-74 + 83-93 `FuseMemPermAndPermCast` — the outer
/// PermuteCast over an inner MemPermute becomes ONE MemPermute.
pub struct FuseMemPermAndPermCast;
impl RewritePattern for FuseMemPermAndPermCast {
    fn name(&self) -> &'static str {
        "FuseMemPermAndPermCast"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/permute_cast.cpp:68-74,83-93 + utils/permute_infer.hpp:19-61"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::PERMUTE_CAST())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        fuse_permutations_pc_rooted(rw, op, "MemPermute")
    }
}

/// mem_permute.cpp:288-337 `FuseMemPermuteAndPermuteQuantize` — a
/// MemPermute over a pad-free, pure-permutation PermuteQuantize absorbs
/// it.
pub struct FuseMemPermuteAndPermuteQuantize;
impl RewritePattern for FuseMemPermuteAndPermuteQuantize {
    fn name(&self) -> &'static str {
        "FuseMemPermuteAndPermuteQuantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/mem_permute.cpp:288-337"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // the union-root driver re-check: the pattern's own root (the
        // mlir OpRewritePattern match — see fuse_permutations' twin)
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prev).name != OpName::new("IE", "PermuteQuantize") {
            return Ok(false);
        }
        // :307-317 — a PermuteQuantize with pads cannot fold into a
        // MemPermute (no pad support)
        for key in ["pads_begin", "pads_end"] {
            if let Some(Attribute::IntArray(v)) = rw.ctx.get_attr(prev, key) {
                if v.iter().any(|&p| p != 0) {
                    return Ok(false);
                }
            }
        }
        // :319-329 — only when the PQ performs permutation, no
        // quantization (the pure-permute precision gate)
        let in_elem = rw.ctx.value(rw.ctx.op(prev).operands[0]).ty.elem_type;
        let out_elem = rw.ctx.value(rw.ctx.op(prev).results[0]).ty.elem_type;
        if !(in_elem == crate::vpux::ir::types::ElemType::F16
            && out_elem == crate::vpux::ir::types::ElemType::F16)
        {
            // the quant::UniformQuantizedType identity arm — no quant
            // type exists on this substrate's corpus
            return Ok(false);
        }
        fuse_permutations(rw, op, "PermuteQuantize")
    }
}

/// reorder.td `FuseReorders` (the ONE TD-generated pattern of
/// IE.ReorderOp::getCanonicalizationPatterns, reorder.cpp:46-48's
/// populateWithGenerated): Reorder(Reorder(x, o1), o2) becomes
/// Reorder(x, o2) — reordering to o1 and then to o2 is just reordering
/// to o2. THE MILE-15 MP-BAND ENTRY FIX: our walk kept 308 of these
/// chains at the adjust-layouts canonicalizer where the reference
/// folds them all (probe-ds15-al: the R-after-R producer class is 308
/// ours / 0 reference at OptimizeReorders entry — the largest single
/// component of the (j.19) +474-reorder over-creation).
pub struct FuseReorders;
impl RewritePattern for FuseReorders {
    fn name(&self) -> &'static str {
        "FuseReorders"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/rewriters/reorder.td def FuseReorders (IE.ReorderOp::getCanonicalizationPatterns, reorder.cpp:46-48)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Reorder"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Reorder") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(inner) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(inner).name != OpName::new("IE", "Reorder") {
            return Ok(false);
        }
        // (IE_ReorderOp $input, $dstOrder2): the OUTER's input and dst
        // order, the INNER's operand as $input
        let inner_input = rw.ctx.op(inner).operands[0];
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let fused = rw.create_before(
            op,
            OpName::new("IE", "Reorder"),
            vec![inner_input],
            vec![out_ty],
        );
        if let Some(v) = rw.ctx.get_attr(op, "dst_order").cloned() {
            rw.ctx.set_attr(fused, "dst_order", v);
        }
        let res = rw.ctx.op(fused).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// mem_permute.cpp:339-364 `ConvertToPermuteCast` — a MemPermute whose
/// mem_perm only moves unit memory dims is a PermuteCast (same input,
/// same dst_order, same mem_perm).
pub struct MemPermuteConvertToPermuteCast;
impl RewritePattern for MemPermuteConvertToPermuteCast {
    fn name(&self) -> &'static str {
        "ConvertToPermuteCast (MemPermute)"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/mem_permute.cpp:339-364 + utils/permute_utils.cpp:61-67 isTrivialMemPermute"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let Some(mem_perm) =
            crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_mem_perm(
                rw.ctx, op,
            )
        else {
            return Ok(false);
        };
        // isTrivialMemPermute: the perm over the INPUT memory shape,
        // unit dims dropped, non-decreasing
        let perm: Vec<i64> = (0..mem_perm.num_dims())
            .map(|i| mem_perm.dim_at(i).expect("dim_at").0)
            .collect();
        if !is_trivial_permute(&in_ty.mem_shape(), &perm) {
            return Ok(false);
        }
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(op, ie::PERMUTE_CAST(), vec![input], vec![out_ty]);
        for key in ["dst_order", "mem_perm"] {
            if let Some(v) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new, key, v);
            }
        }
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// VPU/IR/ops/mem_permute.cpp:23-44 `ConvertToPermuteCast` — the
/// VPU-dialect twin of the IE pattern above: a VPU.MemPermute whose
/// mem_perm only moves unit memory dims is a VPU.PermuteCast (same
/// input, same dst_order, same mem_perm; the replacement's result type
/// is the MemPermute's — the tablegen inference the reference's
/// replaceOpWithNewOp runs).
pub struct VpuMemPermuteConvertToPermuteCast;
impl RewritePattern for VpuMemPermuteConvertToPermuteCast {
    fn name(&self) -> &'static str {
        "ConvertToPermuteCast (VPU.MemPermute)"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/IR/ops/mem_permute.cpp:23-44 + :97-101"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("VPU", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let Some(mem_perm) =
            crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_mem_perm(
                rw.ctx, op,
            )
        else {
            return Ok(false);
        };
        let perm: Vec<i64> = (0..mem_perm.num_dims())
            .map(|i| mem_perm.dim_at(i).expect("dim_at").0)
            .collect();
        if !is_trivial_permute(&in_ty.mem_shape(), &perm) {
            return Ok(false);
        }
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(op, vpu_ops::PERMUTE_CAST(), vec![input], vec![out_ty]);
        for key in ["dst_order", "mem_perm"] {
            if let Some(v) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new, key, v);
            }
        }
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}
/// `memPermuteOp.getMemPerm().compose(innerMemPerm)`) on this
/// substrate's DimsOrder form: the fusePermutations convention
/// (permute_infer.hpp:37 — total(i) = inner.dim_at(outer.dim_at(i))).
/// mem_permute.cpp's two `AffineMap::compose` sites (:185, :269 —
/// `memPermuteOp.getMemPerm().compose(innerMemPerm)`) on this
/// substrate's DimsOrder form: the fusePermutations convention
/// (permute_infer.hpp:37 — total(i) = inner.dim_at(outer.dim_at(i))).
fn compose_mem_perms(outer: &DimsOrder, inner: &DimsOrder) -> Result<DimsOrder, String> {
    let rank = outer.num_dims();
    let mut total: Vec<crate::vpux::ir::types::Dim> = Vec::with_capacity(rank);
    for i in 0..rank {
        let outer_pos = outer.dim_at(i).map_err(|e| e.to_string())?;
        total.push(
            inner
                .dim_at(outer_pos.0 as usize)
                .map_err(|e| e.to_string())?,
        );
    }
    DimsOrder::from_permutation(&total).map_err(|e| e.to_string())
}

/// mem_permute.cpp:112-191 `FuseMemPermuteThroughConcat` — a MemPermute
/// over a one-use Concat whose EVERY input is a consistent MemPermute
/// becomes a Concat over the inner MemPermutes' inputs (at the
/// back-permuted axis) followed by ONE MemPermute with the composed
/// mem_perm. THE MILE-16 MP-BAND ARM 1 of 3 (mem_permute.cpp:706-716's
/// registration: the reference's [convert-to-mem-permute + canon] state
/// carries these fusions; ours lacked all three arms — see (j.20)'s
/// in-band cascade decomposition).
pub struct FuseMemPermuteThroughConcat;
impl RewritePattern for FuseMemPermuteThroughConcat {
    fn name(&self) -> &'static str {
        "FuseMemPermuteThroughConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/mem_permute.cpp:112-191"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        use crate::vpux::passes::propagate_mem_permute_through_softmax::{
            mem_permute_dst_order, mem_permute_mem_perm,
        };
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(concat) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(concat).name != OpName::new("IE", "Concat") {
            return Ok(false);
        }
        // :114-117 — concatOp->hasOneUse()
        let concat_out = rw.ctx.op(concat).results[0];
        if rw.ctx.value(concat_out).uses.len() != 1 {
            return Ok(false);
        }
        // :119-131 collectMemPermuteInputs — EVERY input a MemPermute
        let concat_inputs: Vec<ValueId> = rw.ctx.op(concat).operands.clone();
        if concat_inputs.is_empty() {
            return Ok(false);
        }
        let mut inner_mps: Vec<OpId> = Vec::with_capacity(concat_inputs.len());
        for &v in &concat_inputs {
            let Some(d) = rw.ctx.defining_op(v) else {
                return Ok(false);
            };
            if rw.ctx.op(d).name != OpName::new("IE", "MemPermute") {
                return Ok(false);
            }
            inner_mps.push(d);
        }
        let reference_mp = inner_mps[0];
        // :141-154 validateMemPermuteConsistency — same input order,
        // dst_order and mem_perm across all the branch MemPermutes
        let ref_mp_input = rw.ctx.op(reference_mp).operands[0];
        let ref_in_order = rw.ctx.value(ref_mp_input).ty.order;
        let ref_dst_order = mem_permute_dst_order(rw.ctx, reference_mp)
            .ok_or("FuseMemPermuteThroughConcat: ref MemPermute without dst_order")?;
        let ref_mem_perm = mem_permute_mem_perm(rw.ctx, reference_mp)
            .ok_or("FuseMemPermuteThroughConcat: ref MemPermute without mem_perm")?;
        for &mp in &inner_mps {
            let mp_input = rw.ctx.op(mp).operands[0];
            if rw.ctx.value(mp_input).ty.order != ref_in_order {
                return Ok(false);
            }
            if mem_permute_dst_order(rw.ctx, mp) != Some(ref_dst_order) {
                return Ok(false);
            }
            if mem_permute_mem_perm(rw.ctx, mp) != Some(ref_mem_perm) {
                return Ok(false);
            }
        }
        // :156-160 newConcatInputs — the inner MemPermutes' inputs
        let new_inputs: Vec<ValueId> = inner_mps
            .iter()
            .map(|&mp| rw.ctx.op(mp).operands[0])
            .collect();
        // :162-163 — the mem shapes of the reference branch output and
        // the concat output
        let in_mem_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(reference_mp).results[0])
            .ty
            .mem_shape()
            .to_vec();
        let out_mem_shape: Vec<i64> = rw.ctx.value(concat_out).ty.mem_shape().to_vec();
        // :168-181 — find the (single) axis that differs; the concat
        // axis in the MemPermute-INPUT order space
        let mut new_concat_axis: i64 = -1;
        for idx in 0..in_mem_shape.len() {
            if in_mem_shape[idx] == out_mem_shape[idx] {
                continue;
            }
            if new_concat_axis != -1 {
                return Ok(false);
            }
            // refPerm.getDimPosition(idx): the input dim at output
            // position idx, then permuteInputOrder.dimAt(...).ind()
            let perm_pos = ref_mem_perm.dim_at(idx).map_err(|e| e.to_string())?.0;
            new_concat_axis = ref_in_order
                .dim_at(perm_pos as usize)
                .map_err(|e| e.to_string())?
                .0;
        }
        if new_concat_axis < 0 {
            return Ok(false);
        }
        // :183 — the new Concat over the inner inputs (the output type
        // inferred from the first input: same order, the axis dim
        // summed)
        let axis = new_concat_axis as usize;
        let mut shape = rw.ctx.value(new_inputs[0]).ty.shape.raw().to_vec();
        shape[axis] = new_inputs
            .iter()
            .map(|&v| rw.ctx.value(v).ty.shape.raw()[axis])
            .sum();
        let concat_out_ty = NdType::new(
            crate::vpux::ir::types::Shape(shape),
            ref_in_order,
            rw.ctx.value(new_inputs[0]).ty.elem_type,
            rw.ctx.value(new_inputs[0]).ty.mem_kind,
        );
        let new_concat = rw.create_before(
            op,
            OpName::new("IE", "Concat"),
            new_inputs,
            vec![concat_out_ty],
        );
        rw.ctx.op_mut(new_concat).loc = rw.ctx.op(concat).loc.clone();
        rw.ctx.set_attr(
            new_concat,
            "per_axis",
            Attribute::Int {
                value: new_concat_axis,
                width: 64,
            },
        );
        let new_concat_res = rw.ctx.op(new_concat).results[0];
        // :185-188 — the composed mem_perm and the replacement
        // MemPermute (the OUTER op's type + dst_order, reading the new
        // concat)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let composed = {
            let outer = mem_permute_mem_perm(rw.ctx, op)
                .ok_or("FuseMemPermuteThroughConcat: outer MemPermute without mem_perm")?;
            compose_mem_perms(&outer, &ref_mem_perm)?
        };
        let dst_order_attr = rw
            .ctx
            .get_attr(op, "dst_order")
            .expect("MemPermute dst_order")
            .clone();
        let new_mp = rw.create_before(
            op,
            OpName::new("IE", "MemPermute"),
            vec![new_concat_res],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_mp).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(new_mp, "dst_order", dst_order_attr);
        rw.ctx.set_attr(
            new_mp,
            "mem_perm",
            Attribute::Opaque(ie::order_attr_str(&composed)),
        );
        let res = rw.ctx.op(new_mp).results[0];
        rw.replace_op(op, &[res]);
        // the OLD concat is replaced by the new one (its only user was
        // the outer MemPermute, just redirected)
        rw.replace_op(concat, &[new_concat_res]);
        Ok(true)
    }
}

/// mem_permute.cpp:208-221 `getNewPaddingAttr` — the expand pads
/// re-expressed in the permuted order: pad on logical dim ind moves to
/// the dim that ind's position in `out_order` occupies in `target_order`.
fn get_new_padding_attr(
    pads: &[i64],
    target_order: &DimsOrder,
    out_order: &DimsOrder,
) -> Result<Vec<i64>, String> {
    let mut new_pads = vec![0i64; pads.len()];
    for (ind, &pad) in pads.iter().enumerate() {
        if pad != 0 {
            let dim_pos = out_order
                .dim_pos(crate::vpux::ir::types::Dim(ind as i64))
                .map_err(|e| e.to_string())?;
            let dim = target_order.dim_at(dim_pos).map_err(|e| e.to_string())?;
            new_pads[dim.0 as usize] = pad;
        }
    }
    Ok(new_pads)
}

/// mem_permute.cpp:197-282 `FuseMemPermuteThroughExpand` —
/// MemPermute → Expand → MemPermute where the composed permute is
/// trivial on the re-permuted expand input becomes Expand' →
/// PermuteCast. THE MILE-16 MP-BAND ARM 2 of 3.
pub struct FuseMemPermuteThroughExpand;
impl RewritePattern for FuseMemPermuteThroughExpand {
    fn name(&self) -> &'static str {
        "FuseMemPermuteThroughExpand"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/mem_permute.cpp:197-282"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        use crate::vpux::passes::propagate_mem_permute_through_softmax::{
            apply_permutation, mem_permute_mem_perm,
        };
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(expand) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(expand).name != OpName::new("IE", "Expand") {
            return Ok(false);
        }
        // :239-241 — expandOp->getOutput().hasOneUse()
        let expand_out = rw.ctx.op(expand).results[0];
        if rw.ctx.value(expand_out).uses.len() != 1 {
            return Ok(false);
        }
        // :244-247 — the expand input is a one-use MemPermute
        let expand_in = rw.ctx.op(expand).operands[0];
        let Some(top) = rw.ctx.defining_op(expand_in) else {
            return Ok(false);
        };
        if rw.ctx.op(top).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let top_out = rw.ctx.op(top).results[0];
        if rw.ctx.value(top_out).uses.len() != 1 {
            return Ok(false);
        }
        let top_input = rw.ctx.op(top).operands[0];
        let top_in_order = rw.ctx.value(top_input).ty.order;
        let pads_begin: Vec<i64> = rw
            .ctx
            .get_attr(expand, "pads_begin")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .ok_or("FuseMemPermuteThroughExpand: Expand without pads_begin")?;
        let pads_end: Vec<i64> = rw
            .ctx
            .get_attr(expand, "pads_end")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .ok_or("FuseMemPermuteThroughExpand: Expand without pads_end")?;
        // :253-256 — the real expanding axis: the top permute's target
        // order (applyPermutation(topInOrder, memPerm))
        let top_mem_perm = mem_permute_mem_perm(rw.ctx, top)
            .ok_or("FuseMemPermuteThroughExpand: top MemPermute without mem_perm")?;
        let target_order = apply_permutation(&top_in_order, &top_mem_perm);
        // :256 — DimsOrder::fromValue(topMemPermute.getOutput())
        let top_out_order = rw.ctx.value(top_out).ty.order;
        let new_pads_begin = get_new_padding_attr(&pads_begin, &target_order, &top_out_order)?;
        let new_pads_end = get_new_padding_attr(&pads_end, &target_order, &top_out_order)?;
        // :261-265 — the new Expand over the TOP MemPermute's input
        // (the output type inferred: the padded shape, same order)
        let mut new_expand_shape = rw.ctx.value(top_input).ty.shape.raw().to_vec();
        for (i, s) in new_expand_shape.iter_mut().enumerate() {
            *s += new_pads_begin[i] + new_pads_end[i];
        }
        let new_expand_ty = NdType::new(
            crate::vpux::ir::types::Shape(new_expand_shape),
            top_in_order,
            rw.ctx.value(top_input).ty.elem_type,
            rw.ctx.value(top_input).ty.mem_kind,
        );
        let new_expand = rw.create_before(
            op,
            OpName::new("IE", "Expand"),
            vec![top_input],
            vec![new_expand_ty],
        );
        rw.ctx.op_mut(new_expand).loc = rw.ctx.op(expand).loc.clone();
        rw.ctx.set_attr(
            new_expand,
            "pads_begin",
            Attribute::IntArray(new_pads_begin),
        );
        rw.ctx
            .set_attr(new_expand, "pads_end", Attribute::IntArray(new_pads_end));
        let new_expand_res = rw.ctx.op(new_expand).results[0];
        // :266-268 — the permute-cast input mem shape
        let permute_cast_in_mem: Vec<i64> = rw.ctx.value(new_expand_res).ty.mem_shape().to_vec();
        // :269 — newMemPerm = memPermuteOp.getMemPerm().compose(top's)
        let new_mem_perm = {
            let outer = mem_permute_mem_perm(rw.ctx, op)
                .ok_or("FuseMemPermuteThroughExpand: outer MemPermute without mem_perm")?;
            compose_mem_perms(&outer, &top_mem_perm)?
        };
        // :270-273 — isTrivialPermute gate; on failure the new Expand
        // is erased and the pattern declines
        let perm: Vec<i64> = (0..new_mem_perm.num_dims())
            .map(|i| new_mem_perm.dim_at(i).expect("dim_at").0)
            .collect();
        if !is_trivial_permute(&permute_cast_in_mem, &perm) {
            rw.erase_op(new_expand);
            return Ok(false);
        }
        // :275-279 — the replacement PermuteCast: the OUTER op's output
        // type, dst_order = THAT TYPE's dims order (not the attr)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new_pc = rw.create_before(
            op,
            ie::PERMUTE_CAST(),
            vec![new_expand_res],
            vec![out_ty.clone()],
        );
        rw.ctx.op_mut(new_pc).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            new_pc,
            "dst_order",
            Attribute::Opaque(ie::order_attr_str(&out_ty.order)),
        );
        rw.ctx.set_attr(
            new_pc,
            "mem_perm",
            Attribute::Opaque(ie::order_attr_str(&new_mem_perm)),
        );
        let res = rw.ctx.op(new_pc).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// mem_permute.cpp:442-486 `isValidReshapeMapping` — the new
/// dim_mapping is monotonically non-decreasing, covers all output dims,
/// and the element count is consistent.
fn is_valid_reshape_mapping(
    new_dim_mapping: &[Vec<i64>],
    new_input_shape: &[i64],
    slice_out_shape: &[i64],
) -> bool {
    let mut prev_max: i64 = -1;
    for group in new_dim_mapping {
        if group.is_empty() {
            return false;
        }
        let mut local_prev = prev_max;
        for &out_idx in group {
            if out_idx < local_prev {
                return false;
            }
            local_prev = out_idx;
        }
        prev_max = local_prev;
    }
    let total_in: i64 = new_input_shape.iter().product();
    let total_out: i64 = slice_out_shape.iter().product();
    if total_in != total_out {
        return false;
    }
    let mut output_covered = vec![false; slice_out_shape.len()];
    for group in new_dim_mapping {
        for &out_idx in group {
            if out_idx < 0 || out_idx >= slice_out_shape.len() as i64 {
                return false;
            }
            output_covered[out_idx as usize] = true;
        }
    }
    output_covered.iter().all(|&c| c)
}

/// mem_permute.cpp:416-702 `EliminateMemPermuteThroughReshapeSlice` —
/// a rank-4 NCHW→NCHW MemPermute whose single user is an AffineReshape
/// whose users are all size-1 Slices on one dim becomes, per Slice, a
/// Slice on the MemPermute INPUT (at the back-permuted dim) followed by
/// a re-permuted AffineReshape; the MemPermute and the original
/// AffineReshape are erased. THE MILE-16 MP-BAND ARM 3 of 3.
pub struct EliminateMemPermuteThroughReshapeSlice;
impl RewritePattern for EliminateMemPermuteThroughReshapeSlice {
    fn name(&self) -> &'static str {
        "EliminateMemPermuteThroughReshapeSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/mem_permute.cpp:416-702"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        use crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_mem_perm;
        if rw.ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let mp_out = rw.ctx.op(op).results[0];
        let in_ty = rw.ctx.value(input).ty.clone();
        let out_ty = rw.ctx.value(mp_out).ty.clone();
        // Step 1 (:506-513) — rank 4, both orders NCHW
        if in_ty.shape.rank() != 4 || out_ty.shape.rank() != 4 {
            return Ok(false);
        }
        if in_ty.order != DimsOrder::NCHW || out_ty.order != DimsOrder::NCHW {
            return Ok(false);
        }
        let mem_perm = mem_permute_mem_perm(rw.ctx, op)
            .ok_or("EliminateMemPermuteThroughReshapeSlice: MemPermute without mem_perm")?;
        // :517-520 permVec[outPos] = inputDim
        let perm_vec: Vec<i64> = (0..mem_perm.num_dims())
            .map(|i| mem_perm.dim_at(i).expect("dim_at").0)
            .collect();
        // Step 2 (:522-529) — one user, an AffineReshape
        let mp_uses = rw.ctx.value(mp_out).uses.clone();
        if mp_uses.len() != 1 {
            return Ok(false);
        }
        let ar = mp_uses[0].op;
        if rw.ctx.op(ar).name != OpName::new("IE", "AffineReshape") {
            return Ok(false);
        }
        let ar_out = rw.ctx.op(ar).results[0];
        let ar_out_shape: Vec<i64> = rw.ctx.value(ar_out).ty.shape.raw().to_vec();
        // Steps 3 & 4 (:531-577) — every AR user a Slice cutting the
        // same single dim with size 1
        let ar_uses = rw.ctx.value(ar_out).uses.clone();
        let mut slice_ops: Vec<OpId> = Vec::new();
        let mut slice_dim: i64 = -1;
        for u in &ar_uses {
            let slice = u.op;
            if rw.ctx.op(slice).name != OpName::new("IE", "Slice") {
                return Ok(false);
            }
            let static_offsets: Vec<i64> = rw
                .ctx
                .get_attr(slice, "static_offsets")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .ok_or("EliminateMemPermuteThroughReshapeSlice: Slice without static_offsets")?;
            let static_sizes: Vec<i64> = rw
                .ctx
                .get_attr(slice, "static_sizes")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .ok_or("EliminateMemPermuteThroughReshapeSlice: Slice without static_sizes")?;
            let mut cut_dim: i64 = -1;
            for (d, &sz) in static_sizes.iter().enumerate() {
                if sz != ar_out_shape[d] {
                    if cut_dim != -1 {
                        return Ok(false);
                    }
                    cut_dim = d as i64;
                }
            }
            if cut_dim == -1 {
                return Ok(false);
            }
            if static_sizes[cut_dim as usize] != 1 {
                return Ok(false);
            }
            for (d, &off) in static_offsets.iter().enumerate() {
                if d as i64 != cut_dim && off != 0 {
                    return Ok(false);
                }
            }
            if slice_dim == -1 {
                slice_dim = cut_dim;
            } else if slice_dim != cut_dim {
                return Ok(false);
            }
            slice_ops.push(slice);
        }
        if slice_ops.is_empty() || slice_dim < 0 {
            return Ok(false);
        }
        // Step 5 (:579-608) — exactly one non-trivial AR input dim maps
        // to sliceDim, and it maps exclusively
        let dim_mapping = ie::ar_dim_mapping(rw.ctx, ar)?;
        let permute_out_shape: Vec<i64> = out_ty.shape.raw().to_vec();
        let mut reshape_in_dim: i64 = -1;
        for (i, group) in dim_mapping.iter().enumerate() {
            for &out_dim in group {
                if out_dim == slice_dim && permute_out_shape[i] > 1 {
                    if reshape_in_dim != -1 {
                        return Ok(false);
                    }
                    reshape_in_dim = i as i64;
                    break;
                }
            }
        }
        if reshape_in_dim == -1 {
            return Ok(false);
        }
        if dim_mapping[reshape_in_dim as usize].len() != 1 {
            return Ok(false);
        }
        // Step 6 (:610-614) — origSliceDim via the inverse permutation
        let permute_in_shape: Vec<i64> = in_ty.shape.raw().to_vec();
        let orig_slice_dim = perm_vec[reshape_in_dim as usize];
        // Step 7 (:616-628) — the forward perm and the re-mapped
        // dim_mapping
        let mut forward_perm_vec = vec![0i64; perm_vec.len()];
        for (out_pos, &in_dim) in perm_vec.iter().enumerate() {
            forward_perm_vec[in_dim as usize] = out_pos as i64;
        }
        let mut new_dim_mapping: Vec<Vec<i64>> = Vec::with_capacity(dim_mapping.len());
        for i in 0..dim_mapping.len() {
            new_dim_mapping.push(dim_mapping[forward_perm_vec[i] as usize].clone());
        }
        // :630-654 — the monotonicity fixup (the sliced dim becomes
        // size 1; a size-1 dim is a no-op factor and can be remapped to
        // an adjacent dim's output index; single-entry mappings only)
        if orig_slice_dim > 0 {
            let prev_max = *new_dim_mapping[orig_slice_dim as usize - 1].last().unwrap();
            let cur_min = *new_dim_mapping[orig_slice_dim as usize].first().unwrap();
            if cur_min < prev_max {
                if new_dim_mapping[orig_slice_dim as usize].len() != 1
                    || new_dim_mapping[orig_slice_dim as usize - 1].len() != 1
                {
                    return Ok(false);
                }
                new_dim_mapping[orig_slice_dim as usize] = vec![prev_max];
            }
        } else if orig_slice_dim == 0 && new_dim_mapping.len() > 1 {
            let next_min = *new_dim_mapping[1].first().unwrap();
            let cur_max = *new_dim_mapping[0].last().unwrap();
            if cur_max > next_min {
                if new_dim_mapping[0].len() != 1 || new_dim_mapping[1].len() != 1 {
                    return Ok(false);
                }
                new_dim_mapping[0] = vec![next_min];
            }
        }
        // :656-664 — validate before emitting
        let slice_out_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(slice_ops[0]).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let mut new_input_shape = permute_in_shape.clone();
        new_input_shape[orig_slice_dim as usize] = 1;
        if !is_valid_reshape_mapping(&new_dim_mapping, &new_input_shape, &slice_out_shape) {
            return Ok(false);
        }
        // :666-670 — sort the slices by their offset on sliceDim
        let mut ordered: Vec<(Vec<i64>, OpId)> = slice_ops
            .into_iter()
            .map(|s| {
                let offs: Vec<i64> = rw
                    .ctx
                    .get_attr(s, "static_offsets")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                (offs, s)
            })
            .collect();
        ordered.sort_by_key(|(offs, _)| offs[slice_dim as usize]);
        // Step 8 (:674-696) — per slice: Slice(origSliceDim) →
        // AffineReshape
        for (orig_offset, slice) in ordered {
            let slice_index = orig_offset[slice_dim as usize];
            let mut new_offsets = vec![0i64; permute_in_shape.len()];
            new_offsets[orig_slice_dim as usize] = slice_index;
            let new_sizes: Vec<i64> = permute_in_shape
                .iter()
                .enumerate()
                .map(|(d, &s)| if d as i64 == orig_slice_dim { 1 } else { s })
                .collect();
            let new_slice_ty = NdType::new(
                crate::vpux::ir::types::Shape(new_sizes.clone()),
                in_ty.order,
                in_ty.elem_type,
                in_ty.mem_kind,
            );
            let new_slice = rw.create_before(
                slice,
                OpName::new("IE", "Slice"),
                vec![input],
                vec![new_slice_ty],
            );
            rw.ctx.op_mut(new_slice).loc = rw.ctx.op(slice).loc.clone();
            rw.ctx.set_attr(
                new_slice,
                "static_offsets",
                Attribute::IntArray(new_offsets),
            );
            rw.ctx
                .set_attr(new_slice, "static_sizes", Attribute::IntArray(new_sizes));
            let new_slice_res = rw.ctx.op(new_slice).results[0];
            // the replacement AffineReshape: the ORIGINAL slice's
            // output type (shape + order)
            let orig_slice_out_ty = rw.ctx.value(rw.ctx.op(slice).results[0]).ty.clone();
            let new_ar = rw.create_before(
                slice,
                OpName::new("IE", "AffineReshape"),
                vec![new_slice_res],
                vec![orig_slice_out_ty],
            );
            rw.ctx.op_mut(new_ar).loc = rw.ctx.op(slice).loc.clone();
            rw.ctx.set_attr(
                new_ar,
                "dim_mapping",
                ie::ar_dim_mapping_attr(&new_dim_mapping),
            );
            rw.ctx.set_attr(
                new_ar,
                "shape_value",
                Attribute::IntArray(slice_out_shape.clone()),
            );
            let ar_res = rw.ctx.op(new_ar).results[0];
            rw.replace_op(slice, &[ar_res]);
        }
        // :698-699 — the original AffineReshape and MemPermute vanish
        rw.erase_op(ar);
        rw.erase_op(op);
        Ok(true)
    }
}

/// mem_permute.cpp:362-401 `ConvertShapeCastToPermuteCast` (registered
/// by IE::MemPermuteOp::getCanonicalizationPatterns :711) + IE::
/// tryToFindPermuteCastOp (dialect/IE/utils/permute_utils.cpp:15-30) +
/// vpux::tryToFindPermutationForPermuteCast (utils/permute_utils.cpp,
/// the value-matching permutation deduction). A ShapeCast whose input
/// is a MemPermute — or, when it is not, a single-use ShapeCast whose
/// single-use user is a PermuteCast whose user is a Reorder (the
/// ShapeCast -> PermuteCast -> Reorder pattern, :385-399) — becomes ONE
/// PermuteCast{dst_order = the SC's output order, mem_perm = the
/// matched permutation} over the SC's input when the two mem shapes
/// carry the same dim multiset and the matched permutation is trivial
/// on the input mem shape. GQA16: this folds the MoveThroughShapeCast
/// product's [MemPermute -> ShapeCast -> PermuteCast] tail down to the
/// reference's exit PermuteCast (the member-265 rung, refdump 20388).
pub struct ConvertShapeCastToPermuteCast;
impl RewritePattern for ConvertShapeCastToPermuteCast {
    fn name(&self) -> &'static str {
        "ConvertShapeCastToPermuteCast"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/mem_permute.cpp:362-401 + dialect/IE/utils/permute_utils.cpp:15-30"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ShapeCast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ShapeCast") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let sc_out = rw.ctx.op(op).results[0];
        let sc_uses = rw.ctx.value(sc_out).uses.clone();
        // :381-399 — if the input is not a MemPermute, only proceed as
        // part of the ShapeCast -> PermuteCast -> Reorder pattern
        let input_is_mp = rw
            .ctx
            .defining_op(input)
            .map(|d| rw.ctx.op(d).name == OpName::new("IE", "MemPermute"))
            .unwrap_or(false);
        if !input_is_mp {
            if sc_uses.len() != 1 {
                return Ok(false);
            }
            let pc = sc_uses[0].op;
            if rw.ctx.op(pc).name != ie::PERMUTE_CAST() {
                return Ok(false);
            }
            let pc_out = rw.ctx.op(pc).results[0];
            let pc_uses = rw.ctx.value(pc_out).uses.clone();
            if pc_uses.len() != 1 {
                return Ok(false);
            }
            if rw.ctx.op(pc_uses[0].op).name != OpName::new("IE", "Reorder") {
                return Ok(false);
            }
        }
        // :401-403 — tryToFindPermuteCastOp(loc, operand, outOrder, shape)
        let out_ty = rw.ctx.value(sc_out).ty.clone();
        let Some(perm) =
            try_to_find_permutation_for_permute_cast(&rw.ctx.value(input).ty.clone(), &out_ty)
        else {
            return Ok(false);
        };
        let new = rw.create_before(op, ie::PERMUTE_CAST(), vec![input], vec![out_ty.clone()]);
        rw.ctx.set_attr(
            new,
            "dst_order",
            Attribute::Opaque(ie::order_attr_str(&out_ty.order)),
        );
        rw.ctx.set_attr(
            new,
            "mem_perm",
            Attribute::Opaque(ie::order_attr_str(&perm)),
        );
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// utils/permute_utils.cpp `tryToFindPermutationForPermuteCast` — for a
/// target (outOrder, outShape), find the permutation under which a
/// PermuteCast over `in_ty` reaches it: the input/output MEM shapes
/// must carry the same dim multiset, the permutation is deduced by
/// VALUE matching (each output mem dim takes the first unused input
/// position with the same value), and it must be a trivial permute on
/// the input mem shape whose application reproduces the output mem
/// shape.
fn try_to_find_permutation_for_permute_cast(in_ty: &NdType, out_ty: &NdType) -> Option<DimsOrder> {
    let in_mem: Vec<i64> = in_ty.mem_shape().to_vec();
    // outOrder.toMemoryOrder(outShape) — the SC result's mem shape
    let out_mem: Vec<i64> = out_ty.mem_shape().to_vec();
    // hasSameLogicShape — the multiset gate over the mem shapes
    let mut remaining = out_mem.clone();
    for &d in &in_mem {
        if let Some(pos) = remaining.iter().position(|&x| x == d) {
            remaining.remove(pos);
        } else {
            return None;
        }
    }
    if !remaining.is_empty() {
        return None;
    }
    // the value-matching permutation: permutation[i] = the first unused
    // input mem position whose value equals out_mem[i]
    let mut permutation: Vec<i64> = Vec::new();
    for &ov in &out_mem {
        let mut matched = false;
        for (idx, &iv) in in_mem.iter().enumerate() {
            if iv == ov && !permutation.contains(&(idx as i64)) {
                permutation.push(idx as i64);
                matched = true;
                break;
            }
        }
        if !matched {
            return None;
        }
    }
    if permutation.len() != in_mem.len() {
        return None;
    }
    // isTrivialPermute(inMemShape, permutationMap)
    if !is_trivial_permute(&in_mem, &permutation) {
        return None;
    }
    // applyPerm(inMemShape, permutationMap) == outOrder.toMemoryOrder(outShape)
    let applied: Vec<i64> = permutation.iter().map(|&p| in_mem[p as usize]).collect();
    if applied != out_mem {
        return None;
    }
    let dims: Vec<crate::vpux::ir::types::Dim> = permutation
        .iter()
        .map(|&p| crate::vpux::ir::types::Dim(p))
        .collect();
    DimsOrder::from_permutation(&dims).ok()
}

/// shape_cast.cpp:70-100 `FuseWithShapeCastOrAffineReshape` — a
/// ShapeCast whose input is a ShapeCast/AffineReshape with the SAME
/// dims order reads through: SC(prev.input, origOp.shape). Registered
/// by IE::ShapeCastOp::getCanonicalizationPatterns (:105-108). THE
/// round-7 dump finding: the reference's member-280 canonicalizer
/// folds the shapecast_expand_0 ops whose input is the previous Add's
/// shapecast_out (the daisy-chained residual-Add SC round trip
/// [1,16,8,8]→[1,1,8,128]→[1,16,8,8], SC 12->9 at the exact position
/// — the fused SC then identity-folds to the Add result).
pub struct FuseWithShapeCastOrAffineReshape;
impl RewritePattern for FuseWithShapeCastOrAffineReshape {
    fn name(&self) -> &'static str {
        "FuseWithShapeCastOrAffineReshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/shape_cast.cpp:70-100 (registered :105-108)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "ShapeCast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "ShapeCast") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        let prev_name = rw.ctx.op(prev).name.clone();
        if prev_name != OpName::new("IE", "ShapeCast")
            && prev_name != OpName::new("IE", "AffineReshape")
        {
            return Ok(false);
        }
        let prev_input = rw.ctx.op(prev).operands[0];
        // :80-84 — the dims orders must agree (the fusion is a pure
        // read-through only in the same layout domain)
        let input_ty = rw.ctx.value(prev_input).ty.clone();
        let output_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        if input_ty.order != output_ty.order {
            return Ok(false);
        }
        // :86-88 — replaceOpWithNewOp<ShapeCastOp>(origOp,
        // prevOp->getOperand(0), origOp.getShape())
        let shape = output_ty.shape.raw().to_vec();
        let new = rw.create_before(
            op,
            OpName::new("IE", "ShapeCast"),
            vec![prev_input],
            vec![output_ty],
        );
        rw.ctx
            .set_attr(new, "shape", crate::vpux::ir::Attribute::IntArray(shape));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// slice.cpp:111-131 `ComposeSlice` — Slice(Slice(x)) composes into
/// one Slice on x with the summed offsets (the outer sizes). Registered
/// by IE::SliceOp::getCanonicalizationPatterns (:170-173, after
/// ProcessNegativeOffset).
pub struct ComposeSlice;
impl RewritePattern for ComposeSlice {
    fn name(&self) -> &'static str {
        "ComposeSlice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/slice.cpp:111-131 (registered :170-173)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Slice"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Slice") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prev) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prev).name != OpName::new("IE", "Slice") {
            return Ok(false);
        }
        let prev_input = rw.ctx.op(prev).operands[0];
        let (prev_offsets, _) =
            crate::vpux::passes::optimize_slice_expand::slice_offsets_sizes_pub(rw.ctx, prev)
                .unwrap_or_default();
        let (offsets, sizes) =
            crate::vpux::passes::optimize_slice_expand::slice_offsets_sizes_pub(rw.ctx, op)
                .unwrap_or_default();
        // :120-126 — finalOffsets[i] = producer[i] + outer[i]
        let mut final_offsets = prev_offsets;
        for (f, o) in final_offsets.iter_mut().zip(offsets.iter()) {
            *f += o;
        }
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("IE", "Slice"),
            vec![prev_input],
            vec![out_ty],
        );
        rw.ctx.set_attr(
            new,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(final_offsets),
        );
        rw.ctx.set_attr(
            new,
            "static_sizes",
            crate::vpux::ir::Attribute::IntArray(sizes),
        );
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// slice.cpp:135-165 `ProcessNegativeOffset` — negative static offsets
/// wrap around by the input dim size (in place). Registered FIRST by
/// IE::SliceOp::getCanonicalizationPatterns (:170). Dump-proven
/// corpus no-op (every corpus offset is >= 0) — translated for the
/// registration's completeness.
pub struct ProcessNegativeOffset;
impl RewritePattern for ProcessNegativeOffset {
    fn name(&self) -> &'static str {
        "ProcessNegativeOffset"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/slice.cpp:135-165 (registered :170-173)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Slice"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Slice") {
            return Ok(false);
        }
        let Some((offsets, _)) =
            crate::vpux::passes::optimize_slice_expand::slice_offsets_sizes_pub(rw.ctx, op)
        else {
            // an IE.Slice without the static form (a substrate anomaly —
            // the .td requires static offsets) declines, as the
            // reference's parseIntArrayAttr would fail to match
            return Ok(false);
        };
        if !offsets.iter().any(|&o| o < 0) {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let mut final_offsets = offsets;
        for (o, dim) in final_offsets.iter_mut().zip(in_shape.iter()) {
            if *o < 0 {
                *o += dim;
            }
        }
        rw.ctx.set_attr(
            op,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(final_offsets),
        );
        Ok(true)
    }
}

// GQA/MNIST RECONCILE: the ConvertPerAxisToOffsets arm of the IE.Concat
// canonicalizer landed with the zdec2 Concat bufferize — the recorded
// "no Concat on the corpus" scope note is STALE since the zdec2 EAC
// unlock (stage28-zdec2). The FuseConcat/FuseSliceConcat/FuseConstConcat
// arms remain scoped gaps.

/// IE.ConcatOp::getCanonicalizationPatterns' first arm
/// (dialect/IE/IR/ops/concat.cpp:319-354 — ConvertPerAxisToOffsets): a
/// per_axis Concat (no static_offsets, no offset/stride in the attr —
/// the substrate's per_axis Int form carries the bare axis, the builder
/// defaults offset=0/stride=1) becomes the static_offsets form via
/// inferOffsetsAttrWithAxis (concat_utils.cpp:132-150 — the running
/// offset on the concat axis, zeros elsewhere). THE zdec2 GATE OWNER:
/// the reference's EAC Concats reach the bufferization only through
/// this canonicalizer arm (dump-pinned: per_axis after EAC,
/// static_offsets after the next canon slot).
pub struct ConvertPerAxisToOffsets;
impl RewritePattern for ConvertPerAxisToOffsets {
    fn name(&self) -> &'static str {
        "ConvertPerAxisToOffsets"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/concat.cpp:319-354 + concat_utils.cpp:132-150 (registered concat.cpp:641-646, first)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Concat") {
            return Ok(false);
        }
        // :332-334 — the already-offsets form declines
        if rw.ctx.get_attr(op, "static_offsets").is_some() {
            return Ok(false);
        }
        // :336-338 — per_axis offset/stride arms decline; the substrate's
        // per_axis attr IS the bare axis int (the OpBuilder axis form —
        // concat.cpp:45-49 never sets offset/stride on this path)
        let Some(axis) = rw.ctx.get_attr(op, "per_axis").and_then(|a| a.as_int()) else {
            return Ok(false);
        };
        let operands = rw.ctx.op(op).operands.clone();
        let rank = rw.ctx.value(operands[0]).ty.shape.rank() as i64;
        // :344-346 — negative axis counts from the end
        let axis = if axis < 0 { axis + rank } else { axis };
        // :347-349 — the dynamic-output decline is unreachable on the
        // static substrate (recorded)
        // inferOffsetsAttrWithAxis — the running offset walk (the same
        // walk ie.rs infer_concat_offsets carries, concat_utils.cpp:98-110
        // vs :132-150)
        let input_shapes: Vec<Vec<i64>> = operands
            .iter()
            .map(|&v| rw.ctx.value(v).ty.shape.raw().to_vec())
            .collect();
        let offsets = crate::vpux::dialect::ie::infer_concat_offsets(&input_shapes, axis);
        let flat: Vec<i64> = offsets.iter().flatten().copied().collect();
        // replaceOpWithNewOp<IE::ConcatOp>(outType, inputs, offsets)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(op, OpName::new("IE", "Concat"), operands, vec![out_ty]);
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            new,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(flat),
        );
        let new_res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[new_res]);
        Ok(true)
    }
}

/// IE.ConcatOp::getCanonicalizationPatterns' fourth arm
/// (dialect/IE/IR/ops/concat.cpp:424-486 — FuseConstConcat): a
/// static_offsets Concat whose every input is a const.Declare folds
/// into ONE const.Declare (Const::createConcatContentAttr — the
/// `#const.Concat` content transform; the substrate materializes the
/// concatenated bytes directly, the same convention as the folded-cast
/// consts). THE MILE-13 FOLLOW-ON of the branches-concat round: the
/// 28 weights Concats (per_axis, from OptimizeSliceMultiplyConcat)
/// reach this arm AFTER ConvertPerAxisToOffsets rewrites them to the
/// offsets form — the reference's exit dump carries the folded
/// `[128,128,1,1]` weights const (CSE'd to one `%cst` across layers).
/// elem_type_info_utils.cpp:370-385 `getConcatAxesFromOffsets` — the
/// dims where ANY input's shape differs from the output shape.
fn get_concat_axes_from_offsets(ctx: &IrContext, op: OpId) -> Result<Vec<i64>, String> {
    let out_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    let mut axes: Vec<i64> = Vec::new();
    for &v in &ctx.op(op).operands {
        let cur = ctx.value(v).ty.shape.raw();
        for (ind, &d) in out_shape.iter().enumerate() {
            if cur.get(ind) != Some(&d) && !axes.contains(&(ind as i64)) {
                axes.push(ind as i64);
            }
        }
    }
    Ok(axes)
}

/// IE.InterpolateOp::getCanonicalizationPatterns' ConvertToNearest
/// (dialect/IE/IR/ops/interpolate.cpp:306-356): a broadcast-like or
/// nearest-equivalent interpolate re-stamps its attr to the
/// NEAREST/ASYMMETRIC form (the input form
/// ConvertNearestToBroadcastOrStridedConcat and the SE paths prefer —
/// the bilinear lit family's declined 1x1 case pins the reprint).
pub struct ConvertToNearest;
impl RewritePattern for ConvertToNearest {
    fn name(&self) -> &'static str {
        "ConvertToNearest"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/interpolate.cpp:306-356 (registered interpolate.cpp:269-274)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Interpolate"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        use crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat as nearest;
        if rw.ctx.op(op).name != OpName::new("IE", "Interpolate") {
            return Ok(false);
        }
        let Some(attrs) = nearest::InterpAttrs::parse(rw.ctx, op) else {
            return Ok(false);
        };
        // (:320-322) — the two equivalence gates
        let equivalent_nearest =
            nearest::is_equivalent_to_nearest_asymmetric_interpolate(rw.ctx, op, &attrs);
        if !nearest::is_broadcast_interpolate(rw.ctx, op, &attrs)? && !equivalent_nearest {
            return Ok(false);
        }
        // (:324-327) — already the target form
        if attrs.mode == "NEAREST" && attrs.coord_mode == "ASYMMETRIC" {
            return Ok(false);
        }
        // (:329-333) — the nearest-mode override (an equivalent form
        // takes FLOOR — the values an ASYMMETRIC FLOOR interpolate
        // computes)
        let nearest_mode = if equivalent_nearest {
            "FLOOR".to_string()
        } else {
            attrs.nearest_mode.clone()
        };
        // (:335-340) — the new attr, the .td struct(params) field order
        // (image.td IE_InterpolateAttr; the optional fields only when
        // the original carries them)
        let raw = match rw.ctx.get_attr(op, "attr") {
            Some(crate::vpux::ir::Attribute::Opaque(t)) => t.clone(),
            _ => return Ok(false),
        };
        let body = raw
            .trim()
            .strip_prefix("#IE.Interpolate<")
            .and_then(|b| b.strip_suffix('>'))
            .unwrap_or("");
        let mut fields: std::collections::BTreeMap<String, String> =
            std::collections::BTreeMap::new();
        for part in nearest::split_depth0_commas(body) {
            if let Some((k, v)) = part.split_once('=') {
                fields.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        let mut parts: Vec<String> = Vec::new();
        parts.push("mode = <NEAREST>".to_string());
        if let Some(v) = fields.get("shape_calc_mode") {
            parts.push(format!("shape_calc_mode = {v}"));
        }
        parts.push("coord_mode = <ASYMMETRIC>".to_string());
        parts.push(format!("nearest_mode = <{nearest_mode}>"));
        for key in ["antialias", "pads_begin", "pads_end", "cube_coeff"] {
            if let Some(v) = fields.get(key) {
                parts.push(format!("{key} = {v}"));
            }
        }
        let new_attr = format!("#IE.Interpolate<{}>", parts.join(", "));
        // (:342-346) — replaceOpWithNewOp<IE::InterpolateOp>: the
        // operands and the non-attr attrs carry over
        let operands = rw.ctx.op(op).operands.clone();
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let loc = rw.ctx.op(op).loc.clone();
        let carried: Vec<(String, crate::vpux::ir::Attribute)> = rw
            .ctx
            .op(op)
            .attrs
            .iter()
            .filter(|(k, _)| k.as_str() != "attr")
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let new = rw.create_before(op, OpName::new("IE", "Interpolate"), operands, vec![out_ty]);
        rw.ctx.op_mut(new).loc = loc;
        for (k, v) in carried {
            rw.ctx.set_attr(new, &k, v);
        }
        rw.ctx
            .set_attr(new, "attr", crate::vpux::ir::Attribute::Opaque(new_attr));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// concat.cpp:364-418 `FuseConcat` — a static_offsets Concat whose
/// inputs include same-axis static_offsets Concats splices them flat
/// (one Concat over the union). THE MILE-16 CANON-AFTER-CTMP ARM (with
/// FuseSliceConcat — the reference's [ctmp+canon] collapses the
/// K-split marshalling chains ours keeps as the 112-class MP pool).
pub struct FuseConcat;
impl RewritePattern for FuseConcat {
    fn name(&self) -> &'static str {
        "FuseConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/concat.cpp:364-418 (registered :641-646, second)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Concat") {
            return Ok(false);
        }
        // :389-391 — the per_axis form declines (ConvertPerAxisToOffsets
        // normalizes first)
        if rw.ctx.get_attr(op, "per_axis").is_some() {
            return Ok(false);
        }
        let _out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let axis_set = get_concat_axes_from_offsets(rw.ctx, op)?;
        if axis_set.len() != 1 {
            return Ok(false);
        }
        let axis = axis_set[0];
        // :397-405 getAllInputOp — splice same-axis sub-concats
        let mut fuse_inputs: Vec<ValueId> = Vec::new();
        for &v in &rw.ctx.op(op).operands {
            let Some(prod) = rw.ctx.defining_op(v) else {
                fuse_inputs.push(v);
                continue;
            };
            if rw.ctx.op(prod).name == OpName::new("IE", "Concat")
                && rw.ctx.get_attr(prod, "static_offsets").is_some()
            {
                let sub_axes = get_concat_axes_from_offsets(rw.ctx, prod)?;
                if sub_axes.len() == 1 && sub_axes[0] == axis {
                    fuse_inputs.extend(rw.ctx.op(prod).operands.iter().copied());
                    continue;
                }
            }
            fuse_inputs.push(v);
        }
        if fuse_inputs.len() <= rw.ctx.op(op).operands.len() {
            return Ok(false);
        }
        // :407-412 — the flattened Concat (the axis form; the output
        // type is the ORIGINAL's — the total shape is unchanged)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(op, OpName::new("IE", "Concat"), fuse_inputs, vec![out_ty]);
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            new,
            "per_axis",
            Attribute::Int {
                value: axis,
                width: 64,
            },
        );
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

// VPU::ConcatOp::getCanonicalizationPatterns' FuseConcat twin
// (VPU/IR/ops/concat.cpp:495-553, registered :795-798, second) — the
// same-axis splice over the VPU form. MILE-24 (the tiling band): the
// band's canonicalizer slot runs it next to
// VpuFuseConcatsWithDifferentAxes — the FFN tiles' C-axis Concats
// under the 12-way layer Concats flatten THERE (different axes), so
// this same-axis arm declines on the band's products.
// ---------------------------------------------------------------------------
// VPU.CopyOp::getCanonicalizationPatterns (VPU/IR/ops/copy.cpp:258-262)
// — FuseCopies then EliminateCopyPairs, the registration order.
// MILE-26: the member-65 canonicalizer's −335 Copy owner (the LLM
// graph's AdjustMemorySpace NCE chains carry Copy(CMX→DDR)→Copy(DDR→CMX)
// pairs; EliminateCopyPairs removes both, FuseCopies collapses the rest)
// and the member-67 −3042 erasure's enabler (CMXConcat's bypassed
// copies die through these + the trivially-dead DCE).
// ---------------------------------------------------------------------------

/// copy.cpp:171-187 `FuseCopies` — Copy(Copy(x, m1), m2) → Copy(x, m2).
pub struct VpuFuseCopies;
impl RewritePattern for VpuFuseCopies {
    fn name(&self) -> &'static str {
        "VpuFuseCopies"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/IR/ops/copy.cpp:171-187 (registered :258-262, first)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Copy"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // the driver's collect is name-UNION across the pattern set —
        // a pattern must confirm its own root before matching
        if rw.ctx.op(op).name != OpName::new("VPU", "Copy") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prod) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prod).name != OpName::new("VPU", "Copy") {
            return Ok(false);
        }
        // the distributed-type decline (:176-186) — no distributed
        // types exist at 1 tile (MultiClusterStrategyAssignment no-op)
        let producer_input = rw.ctx.op(prod).operands[0];
        // replaceOpWithNewOp<CopyOp>(origOp, producerInput, origOutMemSpace)
        // — the new copy reads the producer's input at ORIG's output
        // memory space
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let in_ty = rw.ctx.value(producer_input).ty.clone();
        let new_ty = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(in_ty.shape.0.clone()),
            in_ty.order,
            in_ty.elem_type,
            out_ty.mem_kind,
        );
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let collapsed = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("VPU", "Copy"),
            vec![producer_input],
            vec![new_ty],
            Some(loc),
            crate::vpux::ir::InsertPos::Before(op),
        );
        let new_v = rw.ctx.op(collapsed).results[0];
        let old_v = rw.ctx.op(op).results[0];
        rw.ctx.replace_all_uses_with(old_v, new_v);
        rw.ctx.erase_op(op);
        Ok(true)
    }
}

/// copy.cpp:196-249 `EliminateCopyPairs` — Copy(Copy(x)) with the
/// producer's input type equal to the consumer's output type: BOTH
/// copies go (RAUW to the producer's input; the producer dies via the
/// trivially-dead DCE). The DistributedCast arm (:220-243) is the
/// 1-tile unreachable (no distributed types — the same judgment as the
/// FuseCopies decline).
pub struct VpuEliminateCopyPairs;
impl RewritePattern for VpuEliminateCopyPairs {
    fn name(&self) -> &'static str {
        "VpuEliminateCopyPairs"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/IR/ops/copy.cpp:196-249 (registered :258-262, second)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Copy"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // the driver's collect is name-UNION across the pattern set —
        // a pattern must confirm its own root before matching
        if rw.ctx.op(op).name != OpName::new("VPU", "Copy") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(prod) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(prod).name != OpName::new("VPU", "Copy") {
            return Ok(false);
        }
        let producer_input = rw.ctx.op(prod).operands[0];
        let output = rw.ctx.op(op).results[0];
        // :218 — the pair is eliminable only when the producer's input
        // type equals the consumer's output type
        if rw.ctx.value(producer_input).ty != rw.ctx.value(output).ty {
            return Ok(false);
        }
        // :245-247 — replaceAllUsesWith(origOp.getOutput(),
        // producerCopyOp.getInput())
        rw.ctx.replace_all_uses_with(output, producer_input);
        rw.ctx.erase_op(op);
        Ok(true)
    }
}

pub struct VpuFuseConcat;
impl RewritePattern for VpuFuseConcat {
    fn name(&self) -> &'static str {
        "VpuFuseConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/IR/ops/concat.cpp:495-553 (registered :795-798, second)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.get_attr(op, "per_axis").is_some() {
            return Ok(false);
        }
        let _out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let axis_set = get_concat_axes_from_offsets(rw.ctx, op)?;
        if axis_set.len() != 1 {
            return Ok(false);
        }
        let axis = axis_set[0];
        // getAllInputOp (:518-538) — splice same-axis sub-concats
        let mut fuse_inputs: Vec<ValueId> = Vec::new();
        for &v in &rw.ctx.op(op).operands {
            if let Some(prod) = rw.ctx.defining_op(v) {
                if rw.ctx.op(prod).name == OpName::new("VPU", "Concat")
                    && rw.ctx.get_attr(prod, "static_offsets").is_some()
                {
                    let sub_axes = get_concat_axes_from_offsets(rw.ctx, prod)?;
                    if sub_axes.len() == 1 && sub_axes[0] == axis {
                        fuse_inputs.extend(rw.ctx.op(prod).operands.iter().copied());
                        continue;
                    }
                }
            }
            fuse_inputs.push(v);
        }
        if fuse_inputs.len() <= rw.ctx.op(op).operands.len() {
            return Ok(false);
        }
        // :549-553 — replaceOpWithNewOp<ConcatOp>(fuseInputs, axis):
        // the axis builder's offsets are the running sums
        // (inferConcatOffsets, concat_utils.cpp:98-110 — what the
        // per_axis form nets to after ConvertPerAxisToOffsets)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(
            op,
            OpName::new("VPU", "Concat"),
            fuse_inputs.clone(),
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        let input_shapes: Vec<Vec<i64>> = fuse_inputs
            .iter()
            .map(|&v| rw.ctx.value(v).ty.shape.raw().to_vec())
            .collect();
        let offsets = crate::vpux::dialect::ie::infer_concat_offsets(&input_shapes, axis);
        let flat: Vec<i64> = offsets.iter().flatten().copied().collect();
        rw.ctx
            .set_attr(new, "static_offsets", Attribute::IntArray(flat));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// VPU::ConcatOp::getCanonicalizationPatterns'
/// FuseConcatsWithDifferentAxes (VPU/IR/ops/concat.cpp:555-790,
/// registered :795-798, third). THE MILE-24 TILING-BAND FLATTENER: the
/// FFN conv tiles' per-conv C-axis Concats (applyTileStrategy's
/// reassembly products) feed the pre-existing 12-way layer Concats —
/// this pattern splices the tile Concats flat into them (the
/// recalcuated offsets = the outer row + the producer's rows), the
/// dead inner Concats erased by the local DCE. The dump-pinned end
/// state: the layer Concat carries 36 direct tile operands.
pub struct VpuFuseConcatsWithDifferentAxes;
impl RewritePattern for VpuFuseConcatsWithDifferentAxes {
    fn name(&self) -> &'static str {
        "VpuFuseConcatsWithDifferentAxes"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/IR/ops/concat.cpp:555-790 (registered :795-798, third)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.get_attr(op, "per_axis").is_some() {
            return Ok(false);
        }
        let out_shape = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let rank = out_shape.len();
        // :684-686 — strided concats decline
        if rw.ctx.get_attr(op, "strides").is_some() {
            return Ok(false);
        }
        let Some(offset_rows) = rw
            .ctx
            .get_attr(op, "static_offsets")
            .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
            .map(|flat| {
                flat.chunks(rank)
                    .map(|r| r.to_vec())
                    .collect::<Vec<Vec<i64>>>()
            })
        else {
            return Ok(false);
        };
        let operands = rw.ctx.op(op).operands.clone();
        // hasConcatProducer (:574-618): the input's producer is a
        // static_offsets VPU.Concat whose consumers are ALL
        // Concat/Slice (the E#75133 guard — fusing a multi-consumer
        // concat breaks scheduling)
        let has_concat_producer = |_ctx: &IrContext, v: ValueId| -> bool {
            let Some(prod) = rw.ctx.defining_op(v) else {
                return false;
            };
            if rw.ctx.op(prod).name != OpName::new("VPU", "Concat")
                || rw.ctx.get_attr(prod, "static_offsets").is_none()
            {
                return false;
            }
            let consumers: Vec<OpId> = rw.ctx.value(v).uses.iter().map(|u| u.op).collect();
            consumers.iter().all(|&c| {
                rw.ctx.op(c).name == OpName::new("VPU", "Concat") || {
                    // isSliceNotOnOuterMostDim (:594-611)
                    if rw.ctx.op(c).name != OpName::new("VPU", "Slice") {
                        return false;
                    }
                    if rw
                        .ctx
                        .value(rw.ctx.op(c).results[0])
                        .uses
                        .iter()
                        .any(|u| rw.ctx.op(u.op).name == OpName::new("VPU", "Concat"))
                    {
                        return false;
                    }
                    let in_shape = rw
                        .ctx
                        .value_type(rw.ctx.op(c).operands[0])
                        .shape
                        .raw()
                        .to_vec();
                    let out_shape = rw
                        .ctx
                        .value_type(rw.ctx.op(c).results[0])
                        .shape
                        .raw()
                        .to_vec();
                    let order = rw
                        .ctx
                        .value_type(rw.ctx.op(c).operands[0])
                        .order
                        .to_permutation();
                    // getHighestNonTrivialDim: the outermost layout dim
                    // (major-to-min permutation) with size > 1
                    let highest = order.iter().find_map(|&d| {
                        if in_shape[d.ind() as usize] > 1 {
                            Some(d.ind() as usize)
                        } else {
                            None
                        }
                    });
                    let Some(highest) = highest else {
                        return false;
                    };
                    // the sliced dims (shape differs) not all on the
                    // outermost dim
                    (0..in_shape.len()).any(|d| in_shape[d] != out_shape[d] && d != highest)
                }
            })
        };
        if !operands.iter().any(|&v| has_concat_producer(rw.ctx, v)) {
            return Ok(false);
        }
        // :735-752 isSlicedForNceOrSwOp — the cmx-concat preservation
        // guard. A producer with NCE/SW inputs AND multiple branches
        // AND all-slice-users would keep its fusion; the multi-branch
        // arm needs the cluster tiling schemes (untranslated) — the
        // band's producers are single-use (hasMultiBranches false),
        // and any OTHER form errors loudly
        for &v in &operands {
            if !has_concat_producer(rw.ctx, v) {
                continue;
            }
            let prod = rw.ctx.defining_op(v).unwrap();
            let has_nce_or_sw_input = rw.ctx.op(prod).operands.iter().any(|&i| {
                rw.ctx.defining_op(i)
                    .map(|d| {
                        rw.ctx.op(d).name.dialect == "VPU"
                            && (rw.ctx.op(d).name.op.starts_with("NCE.")
                                || crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS.contains(&rw.ctx.op(d).name.op.as_str()))
                    })
                    .unwrap_or(false)
            });
            // hasMultiBranches (generate_tiling.cpp:262-282): not one
            // result, or multiple users
            let multi_branch = rw.ctx.op(prod).results.len() != 1
                || rw.ctx.value(rw.ctx.op(prod).results[0]).uses.len() > 1;
            if has_nce_or_sw_input && multi_branch {
                return Err(format!(
                    "FuseConcatsWithDifferentAxes' cmx-concat guard \
                     (concat.cpp:735-752) — the multi-branch producer at \
                     {:?} needs the cluster tiling schemes \
                     (getActivationTensorNumTiles et al.) that are not \
                     translated (no corpus firing form)",
                    rw.ctx.op(prod).loc
                ));
            }
        }
        // flattenInputs (:620-632) + recalculateOffsets (:656-673)
        let mut new_inputs: Vec<ValueId> = Vec::new();
        let mut new_offsets: Vec<Vec<i64>> = Vec::new();
        for (&v, row) in operands.iter().zip(offset_rows.iter()) {
            if has_concat_producer(rw.ctx, v) {
                let prod = rw.ctx.defining_op(v).unwrap();
                let prod_flat = rw
                    .ctx
                    .get_attr(prod, "static_offsets")
                    .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
                    .unwrap_or_default();
                for p_row in prod_flat.chunks(rank) {
                    if p_row.len() != rank {
                        return Ok(false);
                    }
                    let shifted: Vec<i64> =
                        p_row.iter().zip(row.iter()).map(|(&p, &o)| p + o).collect();
                    new_offsets.push(shifted);
                }
                new_inputs.extend(rw.ctx.op(prod).operands.iter().copied());
            } else {
                new_offsets.push(row.clone());
                new_inputs.push(v);
            }
        }
        if new_inputs.len() <= operands.len() {
            return Ok(false);
        }
        // :776-783 — ConcatOp::create(outType, newInputs, newOffsets)
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let new = rw.create_before(op, OpName::new("VPU", "Concat"), new_inputs, vec![out_ty]);
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        let flat: Vec<i64> = new_offsets.iter().flatten().copied().collect();
        rw.ctx
            .set_attr(new, "static_offsets", Attribute::IntArray(flat));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

/// concat.cpp:509-556 `doSlicesRepresentFullParent` — the slice group
/// exactly tiles the parent: every offset is 0-or-the-running-size, at
/// most one offset value exceeds 1, every slice cuts the single axis,
/// and the running sizes reach the parent shape.
fn do_slices_represent_full_parent(ctx: &IrContext, slice_ops: &[OpId], axis: i64) -> bool {
    let first = slice_ops[0];
    let parent = ctx.op(first).operands[0];
    let out_shape = ctx.value(parent).ty.shape.raw().to_vec();
    let rank = out_shape.len();
    let mut processed_shape = vec![0i64; rank];
    for &s in slice_ops {
        let offsets: Vec<i64> = ctx
            .get_attr(s, "static_offsets")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let sizes: Vec<i64> = ctx
            .get_attr(s, "static_sizes")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        if offsets.len() != rank || sizes.len() != rank {
            return false;
        }
        // every offset is 0 or the running processed size; at most one
        // offset VALUE exceeds 1
        if offsets
            .iter()
            .zip(processed_shape.iter())
            .any(|(&o, &p)| o != 0 && o != p)
        {
            return false;
        }
        if offsets.iter().filter(|&&o| o > 1).count() > 1 {
            return false;
        }
        // the slice cuts exactly the concat axis
        let src_shape = ctx.value(ctx.op(s).operands[0]).ty.shape.raw().to_vec();
        let slice_axes: Vec<i64> = (0..rank)
            .filter(|&d| src_shape[d] != sizes[d])
            .map(|d| d as i64)
            .collect();
        if slice_axes.len() != 1 || slice_axes[0] != axis {
            return false;
        }
        for d in 0..rank {
            processed_shape[d] += sizes[d];
        }
    }
    processed_shape == out_shape
}

/// concat.cpp:499-627 `FuseSliceConcat` — a static_offsets Concat whose
/// consecutive same-parent Slice inputs tile their parent becomes the
/// parent itself (the slices vanish; the strided DMA with them).
pub struct FuseSliceConcat;
impl RewritePattern for FuseSliceConcat {
    fn name(&self) -> &'static str {
        "FuseSliceConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/concat.cpp:499-627 (registered :641-646, third)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Concat") {
            return Ok(false);
        }
        if rw.ctx.get_attr(op, "per_axis").is_some() {
            return Ok(false);
        }
        let axis_set = get_concat_axes_from_offsets(rw.ctx, op)?;
        if axis_set.len() != 1 {
            return Ok(false);
        }
        let axis = axis_set[0];
        // :571-595 getFoldInputsOp — consecutive same-parent Slice
        // groups that tile the parent collapse to the parent
        let mut new_inputs: Vec<ValueId> = Vec::new();
        let mut group: Vec<OpId> = Vec::new();
        let mut parent: Option<ValueId> = None;
        let handle_last = |new_inputs: &mut Vec<ValueId>, group: &mut Vec<OpId>| {
            if group.is_empty() {
                return;
            }
            if do_slices_represent_full_parent(rw.ctx, group, axis) {
                new_inputs.push(rw.ctx.op(group[0]).operands[0]);
            } else {
                for &s in group.iter() {
                    new_inputs.push(rw.ctx.op(s).results[0]);
                }
            }
            group.clear();
        };
        for &v in &rw.ctx.op(op).operands {
            let slice = rw
                .ctx
                .defining_op(v)
                .filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "Slice"));
            if let Some(s) = slice {
                let cur_parent = rw.ctx.op(s).operands[0];
                if Some(cur_parent) != parent {
                    handle_last(&mut new_inputs, &mut group);
                    parent = Some(cur_parent);
                }
                group.push(s);
            } else {
                handle_last(&mut new_inputs, &mut group);
                parent = None;
                new_inputs.push(v);
            }
        }
        handle_last(&mut new_inputs, &mut group);
        if new_inputs.len() >= rw.ctx.op(op).operands.len() {
            return Ok(false);
        }
        // :613-621 — the collapsed form: one input replaces the concat
        // entirely; several inputs re-concat at the axis
        if new_inputs.len() > 1 {
            let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
            let new = rw.create_before(op, OpName::new("IE", "Concat"), new_inputs, vec![out_ty]);
            rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
            rw.ctx.set_attr(
                new,
                "per_axis",
                Attribute::Int {
                    value: axis,
                    width: 64,
                },
            );
            let res = rw.ctx.op(new).results[0];
            rw.replace_op(op, &[res]);
        } else {
            let res = new_inputs[0];
            rw.replace_op(op, &[res]);
        }
        Ok(true)
    }
}

pub struct FuseConstConcat;
impl RewritePattern for FuseConstConcat {
    fn name(&self) -> &'static str {
        "FuseConstConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/concat.cpp:424-486 (registered concat.cpp:641-646, fourth)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Concat") {
            return Ok(false);
        }
        // :455-457 — the per_axis form declines (ConvertPerAxisToOffsets
        // rewrites it first)
        if rw.ctx.get_attr(op, "per_axis").is_some() {
            return Ok(false);
        }
        let operands = rw.ctx.op(op).operands.clone();
        // :459-463 — every input a const.Declare
        let mut consts = Vec::with_capacity(operands.len());
        for &v in &operands {
            match rw.ctx.defining_op(v) {
                Some(c) if rw.ctx.op(c).name == OpName::new("const", "Declare") => {
                    consts.push(c);
                }
                _ => return Ok(false),
            }
        }
        // :465-468 — the static_offsets form
        let Some(offsets) = rw
            .ctx
            .get_attr(op, "static_offsets")
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
        else {
            return Ok(false);
        };
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let out_shape = out_ty.shape.raw().to_vec();
        let rank = out_shape.len();
        // :470-473 — a single concat axis
        let axes = crate::vpux::dialect::ie::get_concat_axes_from_offsets(rw.ctx, op, &out_shape);
        if axes.len() != 1 {
            return Ok(false);
        }
        let axis = *axes.iter().next().unwrap() as usize;
        // the per-input offset rows (the flattened static_offsets form)
        let rows: Vec<Vec<i64>> = offsets.chunks(rank).map(|c| c.to_vec()).collect();
        if rows.len() != consts.len() {
            return Ok(false);
        }
        // the element size — the STORAGE element class when stamped
        // (the same convention as reorder_content_bytes)
        let elem_bytes = |c: OpId| -> Option<usize> {
            let storage = crate::vpux::dialect::ie::storage_elem_of(rw.ctx, c);
            let e = storage.unwrap_or_else(|| rw.ctx.value(rw.ctx.op(c).results[0]).ty.elem_type);
            let w = (e.bit_width() / 8) as usize;
            if w == 0 {
                None
            } else {
                Some(w)
            }
        };
        let first_bytes_len = elem_bytes(consts[0]);
        let mut input_bytes = Vec::with_capacity(consts.len());
        for &c in &consts {
            let eb = elem_bytes(c);
            if eb.is_none() || eb != first_bytes_len {
                // mixed element widths — the reference's
                // createConcatContentAttr would carry per-input casts;
                // loud decline (no corpus site)
                return Ok(false);
            }
            let bytes = rw
                .ctx
                .op(c)
                .attrs
                .get("content_bytes")
                .and_then(|a| a.as_byte_arc());
            let Some(bytes) = bytes else {
                return Ok(false);
            };
            let expected = rw
                .ctx
                .value(rw.ctx.op(c).results[0])
                .ty
                .shape
                .raw()
                .iter()
                .product::<i64>() as usize
                * first_bytes_len.unwrap();
            if bytes.len() != expected {
                return Ok(false);
            }
            input_bytes.push(bytes);
        }
        let elem_bytes = first_bytes_len.unwrap();
        // per-element assembly: for every LOGICAL output index pick the
        // covering input + local index, map both through the types'
        // orders to MEMORY offsets (the same stride machinery as
        // reorder_content_bytes; createConcatContentAttr's memory-model
        // — the transform composes in memory space)
        let mem_strides = |ty: &crate::vpux::ir::types::NdType| -> Vec<i64> {
            let mem = ty.order.to_memory_order(&ty.shape);
            let mut s = vec![1i64; mem.len()];
            for i in (0..mem.len() - 1).rev() {
                s[i] = s[i + 1] * mem[i + 1];
            }
            s
        };
        let in_tys: Vec<_> = operands
            .iter()
            .map(|&v| rw.ctx.value(v).ty.clone())
            .collect();
        let in_strides: Vec<Vec<i64>> = in_tys.iter().map(mem_strides).collect();
        let out_strides = mem_strides(&out_ty);
        // coefficient form: logical dim -> memory stride
        let coef = |strides: &[i64], ty: &crate::vpux::ir::types::NdType| -> Vec<i64> {
            let perm = ty.order.to_permutation();
            let mut c = vec![0i64; rank];
            for (p, &dm) in perm.iter().enumerate() {
                c[dm.0 as usize] = strides[p];
            }
            c
        };
        let in_coefs: Vec<Vec<i64>> = in_strides
            .iter()
            .zip(in_tys.iter())
            .map(|(s, t)| coef(s, t))
            .collect();
        let out_coef = coef(&out_strides, &out_ty);
        let mut out_bytes = vec![0u8; out_shape.iter().product::<i64>() as usize * elem_bytes];
        let mut idx = vec![0i64; rank];
        'outer: loop {
            // the covering input: offset row matches on the axis
            let mut selected: Option<usize> = None;
            for (i, row) in rows.iter().enumerate() {
                let covers =
                    idx[axis] >= row[axis] && idx[axis] < row[axis] + in_tys[i].shape.raw()[axis];
                if covers {
                    selected = Some(i);
                    break;
                }
            }
            let Some(i) = selected else {
                return Err("FuseConstConcat: no input covers the output index".into());
            };
            let local: Vec<i64> = idx
                .iter()
                .zip(rows[i].iter())
                .map(|(&x, &o)| x - o)
                .collect();
            let mut in_off = 0i64;
            let mut out_off = 0i64;
            for d in 0..rank {
                in_off += local[d] * in_coefs[i][d];
                out_off += idx[d] * out_coef[d];
            }
            let (a, b) = (in_off as usize * elem_bytes, out_off as usize * elem_bytes);
            out_bytes[b..b + elem_bytes].copy_from_slice(&input_bytes[i][a..a + elem_bytes]);
            // odometer
            for d in (0..rank).rev() {
                idx[d] += 1;
                if idx[d] < out_shape[d] {
                    break;
                }
                if d == 0 {
                    break 'outer;
                }
                idx[d] = 0;
            }
        }
        let new = rw.create_before(op, OpName::new("const", "Declare"), vec![], vec![out_ty]);
        rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
        rw.ctx.set_attr(
            new,
            "content",
            crate::vpux::ir::Attribute::Opaque(format!(
                "Content(Content({} bytes @ 0))",
                out_bytes.len()
            )),
        );
        rw.ctx.set_attr(
            new,
            "content_bytes",
            crate::vpux::ir::Attribute::Bytes(out_bytes.into()),
        );
        let new_res = rw.ctx.op(new).results[0];
        rw.replace_op(op, &[new_res]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// OperationFolder::insertKnownConstant (FoldUtils.cpp:113-172) — the
// greedy driver's WORKLIST-POPULATION walk (GreedyPatternRewriteDriver.cpp
// :828-871, RegionPatternRewriteDriver::simplify) registers every
// ConstantLike op with the fresh per-iteration folder: a constant whose
// (dialect, ContentAttr, result type) is already registered is CSE'd onto
// the earlier op (replaceOp — FoldUtils.cpp:149-153); otherwise the op
// MOVES TO THE FRONT of the insertion block unless it is already at the
// front or its previous op is an already-registered constant (the
// `!isFolderOwnedConstant(op->getPrevNode())` gate, FoldUtils.cpp:160-165
// — `moveBefore(&insertBlock->front())`; the loc is NOT touched on the
// same-block move, only on the cross-block arm). Const::DeclareOp is the
// ConstantLike op here (DeclareOp::fold returns getContentAttr(),
// const/ops.cpp:48-53 — which is also why processWorklist's own fold
// SKIPS it, GPRD.cpp:492-496). This is the mechanism that sets the const
// band order: consts created in-body by folds/decompositions are hoisted
// to the block front in reverse body order ahead of the import chain
// (which never moves — each of its members follows a registered const).
// GQA13: dump-pinned twice on zattn-gqa-rot (the post-EAC canonicalizer
// hoists the in-body [128,12,1,1] zero-pad to position 1, refdump
// 21091→21154→21324; the post-c2v canonicalizer hoists Subtract_462_4D,
// EAC-in, EAC-out to [front, front+1, front+2] in that reverse-body
// order, refdump 25839→26020).
// ---------------------------------------------------------------------------

/// The `region.walk` population pass (postorder = body order on the flat
/// function bodies; the folder's dedup map is per-run, cleared each
/// simplify() iteration — GPRD.cpp:845).
pub(crate) fn folder_insert_known_constants(
    ctx: &mut IrContext,
    body: crate::vpux::ir::BlockId,
) -> Result<bool, String> {
    let consts: Vec<OpId> = ctx
        .walk_block(body)
        .into_iter()
        .filter(|&o| ctx.op(o).name == OpName::new("const", "Declare"))
        .collect();
    // foldScopes[insertRegion]: (ContentAttr identity, result type) ->
    // the registered op's result — plus the referencedDialects set (the
    // ops this folder registered, for isFolderOwnedConstant(prev)).
    // The identity is the ContentAttr surrogate (content_attr_of): the
    // recorded fold chain, or the import `content` window attr.
    let mut registered: Vec<(Option<Attribute>, NdType, ValueId)> = Vec::new();
    let mut is_owned: Vec<OpId> = Vec::new();
    let mut changed = false;
    let debug_cse = std::env::var("ZEOLITE_DEBUG_CSE2").is_ok();
    let mut dbg_seen: std::collections::HashMap<(u64, Vec<i64>, u32), usize> =
        std::collections::HashMap::new();
    for op in consts {
        if ctx.op(op).block.is_none() {
            continue; // erased by an earlier CSE in this same walk
        }
        let result = ctx.op(op).results[0];
        let res_ty = ctx.value(result).ty.clone();
        let key = content_attr_of(ctx, op);
        if debug_cse {
            // the [2,*] I32 table-carrying consts: (fnv of content,
            // shape, elem bits) -> count
            if let Some(Attribute::Int { value, .. }) = &key {
                if res_ty.elem_type == crate::vpux::ir::types::ElemType::I32
                    && res_ty.shape.rank() == 5
                {
                    *dbg_seen
                        .entry((
                            *value as u64,
                            res_ty.shape.0.clone(),
                            res_ty.elem_type as u32,
                        ))
                        .or_insert(0) += 1;
                }
            }
        }
        // THE CSE ARM (FoldUtils.cpp:149-153): a constant whose
        // (dialect, ContentAttr, type) is already registered folds
        // ONTO the earlier op — replaceAllUsesWith + erase, no move.
        // The gqa-13 recorded gap, now translated: the identity key
        // is the recorded derivation chain (the substrate's ContentAttr
        // base+chain equality), NOT the materialized bytes — two
        // distinct-resource imports with equal bytes keep distinct
        // `content` window attrs and never merge, while two identical
        // fold chains off the same base collide exactly as the
        // reference's ContentAttr equality does (the zdec2 pad-filter
        // pair: both layers' SubView+Reshape+PermuteCast chains over
        // the ONE ConvertExpand bucket const). A const with NO
        // recorded identity (no content_attr chain, no content window
        // attr — e.g. the FuseConstants products, distinct resources
        // in the reference) NEVER folds: None keys are unmergeable.
        if let Some(k) = &key {
            if let Some((_, _, prev_result)) = registered
                .iter()
                .find(|(rk, t, _)| rk.as_ref() == Some(k) && *t == res_ty)
            {
                // ZEOLITE_DEBUG_CSE_MERGE=1 — the merge trace: which const
                // folded onto which (the mass-merge diagnostics)
                if std::env::var("ZEOLITE_DEBUG_CSE_MERGE").is_ok() {
                    let prev_loc = match ctx.value(*prev_result).def {
                        crate::vpux::ir::ValueDef::OpResult { op, .. } => {
                            ctx.op(op).loc.clone().unwrap_or_default()
                        }
                        _ => String::new(),
                    };
                    eprintln!(
                        "cse-merge: {:?} ({:?}x{:?}) onto {:?}",
                        ctx.op(op).loc.clone().unwrap_or_default(),
                        res_ty.shape.raw(),
                        res_ty.elem_type,
                        prev_loc,
                    );
                }
                ctx.replace_all_uses_with(result, *prev_result);
                ctx.erase_op(op);
                changed = true;
                continue;
            }
        }
        // ZEOLITE_DEBUG_CSE=1 (mile-34): the unmerged-duplicate census —
        // same KEY, different TYPE spelling (the type equality is the
        // remaining gate)
        if std::env::var("ZEOLITE_DEBUG_CSE").is_ok() {
            if let Some(k) = &key {
                if let Some((_, t, _)) = registered.iter().find(|(rk, t, _)| {
                    rk.as_ref() == Some(k) && {
                        let a: &NdType = t;
                        let b: &NdType = &res_ty;
                        a.shape == b.shape
                            && a.elem_type == b.elem_type
                            && a.mem_kind == b.mem_kind
                            && a.order == b.order
                            && a.strides == b.strides
                            && a.quant != b.quant
                    }
                }) {
                    eprintln!(
                        "cse-blocked: shape={:?} elem={:?} key={:?} quant_a={:?} quant_b={:?}",
                        res_ty.shape.0, res_ty.elem_type, k, t.quant, res_ty.quant
                    );
                }
            }
        }
        registered.push((key, res_ty, result));
        is_owned.push(op);
        // the move arm (FoldUtils.cpp:158-165): to the front of the
        // insertion block unless already at the front or the previous op
        // is a folder-owned constant.
        let block = ctx.op(op).block.expect("const in block");
        let ops = &ctx.block(block).ops;
        let pos = ops
            .iter()
            .position(|&o| o == op)
            .expect("const in block ops");
        if pos == 0 {
            continue;
        }
        let prev = ops[pos - 1];
        if is_owned.contains(&prev) {
            continue;
        }
        let ops = &mut ctx.blocks[block.0 as usize].ops;
        let o = ops.remove(pos);
        ops.insert(0, o);
        changed = true;
    }
    if debug_cse && !dbg_seen.is_empty() {
        let mut rows: Vec<String> = dbg_seen
            .iter()
            .map(|((k, s, _e), c)| format!("shape={:?} fnv={:x} x{}", s, k, c))
            .collect();
        rows.sort();
        eprintln!("cse-tables: {}", rows.join(" | "));
    }
    Ok(changed)
}

pub struct CanonicalizerPass;

impl Pass for CanonicalizerPass {
    fn name(&self) -> &'static str {
        "mlir.canonicalizer"
    }
    fn reference(&self) -> &'static str {
        "llvm mlir/lib/Transforms/Canonicalizer.cpp + GreedyPatternRewriteDriver.cpp (the IE fold/canonicalization hooks — see HOOK_GAPS for the unwired surface)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // the registered hooks (the pattern set) —
            // TransposeOp::getCanonicalizationPatterns order
            // (transpose.cpp:393-398) then ReshapeOp's (reshape.cpp:230-233)
            let mut set = PatternSet::new();
            // mlir's Commutative-trait operand sort (auto-registered
            // by the canonicalizer driver for every Commutative op —
            // see SortCommutativeOperands; one ROOTED registration
            // per op keeps the drivers' root filter intact)
            set.add(Box::new(SortCommutativeOperands::add()));
            set.add(Box::new(SortCommutativeOperands::multiply()));
            set.add(Box::new(ConvertConstToAttr));
            // IE.QuantizeCastOp::getCanonicalizationPatterns
            // (quantize_cast.cpp:99-103) — FuseQuantizeCasts
            set.add(Box::new(FuseQuantizeCasts));
            set.add(Box::new(ScatterUpdateConvertConstToAttr));
            // IE.StridedSliceOp::getCanonicalizationPatterns
            // (strided_slice.cpp:328-336) — the registration order:
            // ConvertNegStrideStridedSlice2Reverse, ConvertConstToAttr,
            // ComposeStridedSlice. LFM ROUND-14 (the StridedSlice
            // pairing, piece 2 — the 0-dim window-bounds root's
            // state-window half): the const bounds fold into the
            // begins/ends/strides attrs, making the op LEGAL at
            // ConvertPrecisionToI32 (no i64 operands to truncate) and
            // resolvable at the earlier sites with the INT64_MAX end
            // intact — see the pattern block above for the
            // r14-cp32-bracket dump pin.
            set.add(Box::new(StridedSliceConvertNegStride2Reverse));
            set.add(Box::new(StridedSliceConvertConstToAttr));
            set.add(Box::new(StridedSliceComposeStridedSlice));
            // IE.ScatterElementsUpdateOp::getCanonicalizationPatterns
            // (scatter_elements_update.cpp:117-121) — ConvertConstToAttr
            // (with the negative-axis normalization) then the splat fold
            set.add(Box::new(ScatterElementsUpdateConvertConstToAttr));
            set.add(Box::new(ScatterElementsUpdateFoldSplatInputEqualsUpdates));
            // IE.ConvertLikeOp::getCanonicalizationPatterns
            // (convertlike.cpp:50-53)
            set.add(Box::new(ConvertConvertLikeToConvert));
            set.add(Box::new(FuseTransposes));
            set.add(Box::new(ConvertTrivialTransposeToReshape));
            set.add(Box::new(CollapseMutualTransposes));
            set.add(Box::new(FuseReshapes));
            set.add(Box::new(ConvertToAffineReshape));
            // VPU::ReshapeOp::getCanonicalizationPatterns
            // (VPU/IR/ops/reshape.cpp:159-165) — the VPU twins (fire in
            // the canonicalizers that see VPU ops: the post-c2V member
            // and the DefaultHW canon slots)
            set.add(Box::new(VpuFuseReshapes));
            set.add(Box::new(VpuConvertToShapeCast));
            set.add(Box::new(VpuConvertToAffineReshape));
            // IE.MatMulOp::getCanonicalizationPatterns (matmul.cpp:282-287)
            set.add(Box::new(TransposeInputs));
            set.add(Box::new(UseFullyConnected));
            // IE.FullyConnectedOp::getCanonicalizationPatterns
            // (fully_connected.cpp:147-152)
            set.add(Box::new(FuseFCAndBias));
            // IE.ScaleShiftOp::getCanonicalizationPatterns
            // (scale_shift.cpp:184-189; FuseScaleShifts is the scoped gap)
            set.add(Box::new(FuseScaleAndBias));
            set.add(Box::new(FuseConvAndBias));
            // IE::GroupConvolutionOp::getCanonicalizationPatterns
            // (convolution.cpp:357-360) — GroupsToAttr, the LFM
            // temporal-conv root fix (the groups-attr stamp + the
            // [G, C/G, ...] -> [G×C/G, ...] filter collapse; see the
            // pattern's doc block)
            set.add(Box::new(GroupsToAttr));
            // IE::PadOp::getCanonicalizationPatterns
            // (pad.cpp:168-171) — ConvertConstToAttr, the LFM
            // mask-pad root fix (the const pads/pad_value operands
            // fold into the attrs the Pad-unwrapping passes read; see
            // the pattern's doc block)
            set.add(Box::new(PadConvertConstToAttr));
            // IE.MemPermuteOp::getCanonicalizationPatterns
            // (mem_permute.cpp:706-716) — the MemPermute population
            // collapse the round-4 dump chain identified (see the
            // patterns' doc block); the Concat/Expand arms and
            // EliminateMemPermuteThroughReshapeSlice LANDED at MILE-16
            // (the MP-band in-band cascade — the reference's
            // [ctmp+canon] state); ConvertShapeCastToPermuteCast was
            // the last scoped gap until the gqa SDPA window landed it
            set.add(Box::new(FuseMemPermutes));
            set.add(Box::new(FusePermCastAndMemPerm));
            set.add(Box::new(FusePermuteCasts));
            set.add(Box::new(FuseMemPermAndPermCast));
            set.add(Box::new(FuseMemPermuteAndPermuteQuantize));
            set.add(Box::new(MemPermuteConvertToPermuteCast));
            // VPU.MemPermuteOp::getCanonicalizationPatterns
            // (VPU/IR/ops/mem_permute.cpp:97-101 + the ConvertToPermuteCast
            // rewrite :23-44) — the VPU-dialect twin of the IE pattern
            // above (same isTrivialPermute(inMemShape, memPerm) gate —
            // IE's isTrivialMemPermute is the identical inline check,
            // IE/utils/permute_utils.cpp:61-66). MILE-21: the default
            // canonicalizer is dialect-agnostic (every op's
            // getCanonicalizationPatterns register), so the
            // LowerIE2VPU member-4 canonicalizer folds the 56 NCE
            // marshalling VPU.MemPermutes into PermuteCasts on the LLM
            // graph (the reference's DHW-entry census: PC 1016 / MP 0).
            set.add(Box::new(VpuMemPermuteConvertToPermuteCast));
            set.add(Box::new(FuseMemPermuteThroughConcat));
            set.add(Box::new(FuseMemPermuteThroughExpand));
            // reorder.td FuseReorders (IE.ReorderOp::getCanonicalizationPatterns
            // via populateWithGenerated — the R∘R fusion)
            set.add(Box::new(FuseReorders));
            // ZDEC2 RECONCILE / GQA16: mem_permute.cpp:711 — the
            // reference's MemPermuteOp::getCanonicalizationPatterns also
            // registers ConvertShapeCastToPermuteCast; translated for the
            // gqa SDPA-output as_fc window (no zdec2/mnist form fires it)
            set.add(Box::new(ConvertShapeCastToPermuteCast));
            // mem_permute.cpp:715 — the last registration arm
            set.add(Box::new(EliminateMemPermuteThroughReshapeSlice));
            // IE.PermuteCastOp::getCanonicalizationPatterns
            // (permute_cast.cpp:90-93) — the PC-rooted fusePermutations
            // arms (the zdec5 res-chain owner: the pv-chain PC+PC pairs
            // the reference collapses in the canonicalizer right after
            // ConvertMemPermuteToOp — the un-dumped prefix-125 slot of
            // buildMemPermuteProcessingPipeline, pipelines.cpp:340-344;
            // dump-pinned: tree 123_459 -> 127_460, PC 41 -> 37)
            set.add(Box::new(FusePermuteCasts));
            set.add(Box::new(FuseMemPermAndPermCast));
            // IE.ConcatOp::getCanonicalizationPatterns
            // (concat.cpp:641-646) — all four arms in registration
            // order (ConvertPerAxisToOffsets, FuseConcat,
            // FuseSliceConcat, FuseConstConcat; the middle two LANDED
            // at MILE-16 — the canon-after-ctmp 112-class owner)
            set.add(Box::new(ConvertPerAxisToOffsets));
            set.add(Box::new(FuseConcat));
            set.add(Box::new(FuseSliceConcat));
            set.add(Box::new(FuseConstConcat));
            // IE.InterpolateOp::getCanonicalizationPatterns
            // (interpolate.cpp:269-274) — ConvertToNearest, the resize
            // family's attr re-stamp (the declined bilinear forms'
            // reprint arm)
            set.add(Box::new(ConvertToNearest));
            // VPU::ConcatOp::getCanonicalizationPatterns
            // (VPU/IR/ops/concat.cpp:795-798) — the VPU twins. MILE-24
            // (the tiling band): the FFN conv tiles' reassembly
            // Concats flatten into the pre-existing 12-way layer
            // Concats here (FuseConcatsWithDifferentAxes — the
            // different-axes splice; the dump-pinned end state carries
            // the 36 direct tile operands), the same-axis arm
            // declining on them
            set.add(Box::new(VpuFuseConcat));
            set.add(Box::new(VpuFuseConcatsWithDifferentAxes));
            // IE.AffineReshapeOp::getCanonicalizationPatterns
            // (affine_reshape.cpp:245-248) — FuseAffineReshapes +
            // FuseWithReshape, the zdec5 res-chain owner (the q-head
            // as_fc output_reshape pairs the reference collapses at
            // the un-dumped prefix-62 canonicalizer; dump-pinned tree
            // 61_165 -> 63_166)
            set.add(Box::new(FuseAffineReshapes));
            set.add(Box::new(FuseWithReshape));
            // VPUIP::GenericReshapeOp::getCanonicalizationPatterns
            // (VPUIP/IR/ops/generic_reshape.cpp:167-172) — FuseReshapes,
            // the GQA14 [1]-sandwich collapse owner (see the pattern's
            // doc block)
            set.add(Box::new(VPUIPFuseReshapes));
            // VPUIP::SubViewOp::getCanonicalizationPatterns
            // (VPUIP/IR/ops/subview.cpp:505-509) — ComposeSubView. The
            // default canonicalizer registers every op's patterns, so the
            // composition fires at the first canonicalizer over VPUIP
            // ops after a chain forms (the 40xx DefaultHW post-
            // ConvertExpand member, pipelines.cpp:61). DS52 ROUND-6: the
            // rotary pad_filter row-0 chain owner (see the pattern's
            // doc block)
            set.add(Box::new(ComposeSubView));
            // IE.ShapeCastOp::getCanonicalizationPatterns
            // (shape_cast.cpp:105-108) — the round-7 member-280 surface
            // (the shapecast_expand_0/shapecast_out daisy-chain fold)
            set.add(Box::new(FuseWithShapeCastOrAffineReshape));
            // IE.SliceOp::getCanonicalizationPatterns
            // (slice.cpp:170-173) — ProcessNegativeOffset then
            // ComposeSlice, the registration order
            set.add(Box::new(ProcessNegativeOffset));
            set.add(Box::new(ComposeSlice));
            // VPU::CopyOp::getCanonicalizationPatterns
            // (VPU/IR/ops/copy.cpp:258-262) — FuseCopies +
            // EliminateCopyPairs, the registration order. MILE-26: the
            // member-65 −335 owner (the AdjustMemorySpace NCE-chain
            // Copy pairs)
            set.add(Box::new(VpuFuseCopies));
            set.add(Box::new(VpuEliminateCopyPairs));
            // fold + patterns to fixpoint (the greedy driver's outer
            // loop), with the trivially-dead erasure after each round.
            // Each iteration opens with the WORKLIST-POPULATION walk
            // (GPRD.cpp:845-855): the OperationFolder registers/hoists
            // the constants BEFORE processWorklist folds and applies
            // patterns.
            for _ in 0..16 {
                let mut changed =
                    folder_insert_known_constants(module, body).map_err(|e| PassError {
                        pass: "mlir.canonicalizer",
                        message: e,
                    })?;
                let ops = module.walk_block(body);
                for op in ops {
                    if module.op(op).block.is_none() {
                        continue;
                    }
                    changed |= try_fold(module, op).map_err(|e| PassError {
                        pass: "mlir.canonicalizer",
                        message: e,
                    })?;
                }
                let relevant = collect_ops_for_patterns(module, body, &set);
                changed |= apply_patterns(module, &set, &relevant).map_err(|e| PassError {
                    pass: "mlir.canonicalizer",
                    message: e,
                })?;
                run_local_dce(module, body);
                if !changed {
                    break;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    /// MILE-12: the 2D tb=false MatMul normalizes (TransposeInputs
    /// materializes the input_2 transpose, tb:=true) then converts to
    /// IE.FullyConnected (UseFullyConnected) — the canonicalizer pair
    /// the reference runs at every canonicalizer site
    #[test]
    fn mm_2d_tb_false_becomes_fc() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
        use crate::vpux::ir::{OpBuilder, OpName};
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        fn f32t(s: Vec<i64>) -> NdType {
            let rank = s.len();
            NdType::new(
                Shape(s),
                DimsOrder::from_num_dims(rank),
                ElemType::F32,
                MemoryKind::DDR,
            )
        }
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let arg = ctx.add_block_arg(body, f32t(vec![1, 1536]));
        let w = ctx.add_block_arg(body, f32t(vec![1536, 1536]));
        let mut b = OpBuilder::new(&mut ctx);
        let mm = b.create(
            OpName::new("IE", "MatMul"),
            vec![arg, w],
            vec![f32t(vec![1, 1536])],
            body,
        );
        b.ctx().set_attr(mm, "transpose_a", Attribute::Bool(false));
        b.ctx().set_attr(mm, "transpose_b", Attribute::Bool(false));
        let mmv = b.ctx().op(mm).results[0];
        let _ret = b.create(OpName::new("func", "return"), vec![mmv], vec![], body);
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let mut names = std::collections::BTreeMap::new();
        for op in ctx.walk_block(body) {
            *names.entry(ctx.op(op).name.to_string()).or_insert(0) += 1;
        }
        println!("{names:?}");
        assert!(
            names.contains_key("IE.FullyConnected"),
            "expected FC, got {names:?}"
        );
    }

    /// LFM r13: the ta=true/tb=true 3D MatMul (the conv.out_proj class —
    /// matmul.cpp:218-220's isMatmulWithRHSTransposition is !ta && tb,
    /// so the NON-canonical ta-true form FIRES TransposeInputs):
    /// materializes the input_1 transpose, ConvertTrivialTransposeToReshape
    /// folds it to a Reshape, ConvertToAffineReshape makes the
    /// [[0,1],[2],[2]] AffineReshape, and the cloned MatMul carries
    /// ta=false/tb=true (UseFullyConnected declines on the 3D input)
    #[test]
    fn mm_3d_ta_true_tb_true_normalizes() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
        use crate::vpux::ir::{OpBuilder, OpName};
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        fn f32t(s: Vec<i64>) -> NdType {
            let rank = s.len();
            NdType::new(
                Shape(s),
                DimsOrder::from_num_dims(rank),
                ElemType::F32,
                MemoryKind::DDR,
            )
        }
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        // the out_proj form: [1, 2048, 1] x [2048, 2048], ta/tb both true
        let arg = ctx.add_block_arg(body, f32t(vec![1, 2048, 1]));
        let w = ctx.add_block_arg(body, f32t(vec![2048, 2048]));
        let mut b = OpBuilder::new(&mut ctx);
        let mm = b.create(
            OpName::new("IE", "MatMul"),
            vec![arg, w],
            vec![f32t(vec![1, 1, 2048])],
            body,
        );
        b.ctx().set_attr(mm, "transpose_a", Attribute::Bool(true));
        b.ctx().set_attr(mm, "transpose_b", Attribute::Bool(true));
        let mmv = b.ctx().op(mm).results[0];
        let _ret = b.create(OpName::new("func", "return"), vec![mmv], vec![], body);
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let mut names = std::collections::BTreeMap::new();
        let mut mm_ta: Option<bool> = None;
        for op in ctx.walk_block(body) {
            *names.entry(ctx.op(op).name.to_string()).or_insert(0) += 1;
            if ctx.op(op).name == OpName::new("IE", "MatMul") {
                mm_ta = match ctx.get_attr(op, "transpose_a") {
                    Some(crate::vpux::ir::Attribute::Bool(true)) => Some(true),
                    Some(crate::vpux::ir::Attribute::Bool(false)) => Some(false),
                    _ => None,
                };
            }
        }
        println!("{names:?}");
        // the transposing AffineReshape [1,2048,1] -> [1,1,2048]
        assert!(
            names.contains_key("IE.AffineReshape"),
            "expected the AffineReshape, got {names:?}"
        );
        assert!(
            names.contains_key("IE.MatMul"),
            "the 3D clone stays a MatMul, got {names:?}"
        );
        assert_eq!(mm_ta, Some(false), "the clone is ta=false");
    }
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// transpose.cpp:120-152 — the const-operand order folds into the
    /// `order` attr, the op replaced with the ".const_to_attr" loc, the
    /// orphaned order const DCE'd.
    #[test]
    fn convert_const_to_attr_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 16, 32, 64]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            // the order const: i64 [0,3,1,2]
            let oc = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    Shape(vec![4]),
                    DimsOrder::from_num_dims(1),
                    ElemType::I64,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx().set_attr(
                oc,
                "content_bytes",
                Attribute::Bytes(
                    [0i64, 3, 1, 2]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                ),
            );
            let ov = b.ctx().op(oc).results[0];
            let tr = b.create(
                OpName::new("IE", "Transpose"),
                vec![arg, ov],
                vec![f16(vec![1, 64, 16, 32])],
                body,
            );
            b.ctx().op_mut(tr).loc = Some("tr0".into());
            let tv = b.ctx().op(tr).results[0];
            b.create(OpName::new("func", "return"), vec![tv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the order const is DCE'd; the Transpose carries the attr now
        assert_eq!(names, vec!["IE.Transpose", "func.return"]);
        let tr = ops[0];
        assert_eq!(
            ctx.get_attr(tr, "order").and_then(|a| a.as_int_array()),
            Some(&[0i64, 3, 1, 2][..])
        );
        assert_eq!(ctx.op(tr).loc.as_deref(), Some("tr0.const_to_attr"));
        assert_eq!(ctx.op(tr).operands.len(), 1);
    }

    /// reshape.cpp:125-127 — an identity Reshape folds away.
    #[test]
    fn identity_reshape_folds() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![2, 8]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let r = b.create(
                OpName::new("IE", "Reshape"),
                vec![arg],
                vec![f16(vec![2, 8])],
                body,
            );
            b.ctx()
                .set_attr(r, "shape", Attribute::IntArray(vec![2, 8]));
            let rv = b.ctx().op(r).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(names, vec!["func.return"]);
    }

    /// reorder.cpp:74-76 — an identity Reorder folds away.
    #[test]
    fn identity_reorder_folds() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 4, 8, 8]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ro = b.create(
                OpName::new("IE", "Reorder"),
                vec![arg],
                vec![f16(vec![1, 4, 8, 8])],
                body,
            );
            let rv = b.ctx().op(ro).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(names, vec!["func.return"]);
    }

    /// reorder.cpp:60-64 + :78-82 — a const Reorder folds into a
    /// reordered const.Declare whose CONTENT WINDOW IS PERMUTED to the
    /// output type's memory order (the wave-7 recorded caveat, FIXED in
    /// stage 2a): logical [[0,1,2],[3,4,5]] stored NC (row-major) reads
    /// back CN-ordered as [0,3,1,4,2] — the KG weight-table builder
    /// reads the declared order, so an unpermuted window would silently
    /// mis-order every folded filter.
    #[test]
    fn const_reorder_fold_permutes_content() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        // i8 const [2,3] NC carrying bytes 0..5
        let nc = NdType::new(
            Shape(vec![2, 3]),
            DimsOrder::NC,
            ElemType::I8,
            MemoryKind::DDR,
        );
        let cn = NdType::new(
            Shape(vec![2, 3]),
            DimsOrder::CN,
            ElemType::I8,
            MemoryKind::DDR,
        );
        {
            let mut b = OpBuilder::new(&mut ctx);
            let c = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![nc.clone()],
                body,
            );
            b.ctx().set_attr(
                c,
                "content_bytes",
                Attribute::Bytes(vec![0u8, 1, 2, 3, 4, 5].into()),
            );
            let cv = b.ctx().op(c).results[0];
            let ro = b.create(
                OpName::new("IE", "Reorder"),
                vec![cv],
                vec![cn.clone()],
                body,
            );
            b.ctx().op_mut(ro).loc = Some("ro0".into());
            let rv = b.ctx().op(ro).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the Reorder folded into the const; the original const is DCE'd
        assert_eq!(names, vec!["const.Declare", "func.return"]);
        let folded = ops[0];
        assert_eq!(ctx.op(folded).loc.as_deref(), Some("ro0.reorder"));
        // CN memory order of logical [[0,1,2],[3,4,5]]: d1-major
        // enumeration (d1,d0) → 0,3,1,4,2,5
        assert_eq!(
            ctx.get_attr(folded, "content_bytes"),
            Some(&Attribute::Bytes(vec![0u8, 3, 1, 4, 2, 5].into()))
        );
    }

    /// transpose.cpp:155-203 — Transpose(Transpose(x)) fuses into one
    /// Transpose with the composed order at the ".fused" loc.
    #[test]
    fn fuse_transposes_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![2, 3, 4]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let t1 = b.create(
                OpName::new("IE", "Transpose"),
                vec![arg],
                vec![f16(vec![2, 4, 3])],
                body,
            );
            b.ctx()
                .set_attr(t1, "order", Attribute::IntArray(vec![0, 2, 1]));
            b.ctx().op_mut(t1).loc = Some("t1".into());
            let t1v = b.ctx().op(t1).results[0];
            let t2 = b.create(
                OpName::new("IE", "Transpose"),
                vec![t1v],
                vec![f16(vec![4, 2, 3])],
                body,
            );
            b.ctx()
                .set_attr(t2, "order", Attribute::IntArray(vec![1, 2, 0]));
            b.ctx().op_mut(t2).loc = Some("t2".into());
            let t2v = b.ctx().op(t2).results[0];
            b.create(OpName::new("func", "return"), vec![t2v], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["IE.Transpose", "func.return"]);
        let t = ops[0];
        // composed: out[i] = prev[order[i]] = [0,2,1][1,2,0] = [2,1,0]
        assert_eq!(
            ctx.get_attr(t, "order").and_then(|a| a.as_int_array()),
            Some(&[2i64, 1, 0][..])
        );
        assert_eq!(ctx.op(t).loc.as_deref(), Some("t2.fused"));
        assert_eq!(ctx.op(t).operands, vec![arg]);
    }

    /// transpose.cpp:290-330 — a Transpose whose permutation is trivial on
    /// the memory shape ([1,5,1,7] with the unit-dim swap) becomes a
    /// Reshape at the ".as_reshape" loc.
    #[test]
    fn convert_trivial_transpose_to_reshape_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 5, 1, 7]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let tr = b.create(
                OpName::new("IE", "Transpose"),
                vec![arg],
                vec![f16(vec![1, 1, 5, 7])],
                body,
            );
            b.ctx()
                .set_attr(tr, "order", Attribute::IntArray(vec![0, 2, 1, 3]));
            b.ctx().op_mut(tr).loc = Some("tr".into());
            let tv = b.ctx().op(tr).results[0];
            b.create(OpName::new("func", "return"), vec![tv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the trivial Transpose becomes a Reshape (".as_reshape") which
        // the SAME canonicalizer run then converts to an AffineReshape
        // (ConvertToAffineReshape chains — reference-faithful)
        assert_eq!(names, vec!["IE.AffineReshape", "func.return"]);
        assert_eq!(ctx.op(ops[0]).loc.as_deref(), Some("tr.as_reshape"));
        assert_eq!(
            ctx.get_attr(ops[0], "shape_value")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1, 5, 7][..])
        );
    }

    /// transpose.cpp:331-386 — Transpose → trivial Reshape → inverse
    /// Transpose collapses to a single Reshape.
    #[test]
    fn collapse_mutual_transposes_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 1, 28, 70]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let t1 = b.create(
                OpName::new("IE", "Transpose"),
                vec![arg],
                vec![f16(vec![1, 1, 70, 28])],
                body,
            );
            b.ctx()
                .set_attr(t1, "order", Attribute::IntArray(vec![0, 1, 3, 2]));
            let t1v = b.ctx().op(t1).results[0];
            let re = b.create(
                OpName::new("IE", "Reshape"),
                vec![t1v],
                vec![f16(vec![1, 70, 28])],
                body,
            );
            b.ctx()
                .set_attr(re, "shape", Attribute::IntArray(vec![1, 70, 28]));
            let rev = b.ctx().op(re).results[0];
            let t2 = b.create(
                OpName::new("IE", "Transpose"),
                vec![rev],
                vec![f16(vec![1, 28, 70])],
                body,
            );
            b.ctx()
                .set_attr(t2, "order", Attribute::IntArray(vec![0, 2, 1]));
            b.ctx().op_mut(t2).loc = Some("t2".into());
            let t2v = b.ctx().op(t2).results[0];
            b.create(OpName::new("func", "return"), vec![t2v], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the whole chain collapses to one Reshape of the original input
        // (".as_reshape"), which then chains into an AffineReshape
        assert_eq!(names, vec!["IE.AffineReshape", "func.return"]);
        assert_eq!(ctx.op(ops[0]).loc.as_deref(), Some("t2.as_reshape"));
        assert_eq!(ctx.op(ops[0]).operands, vec![arg]);
        assert_eq!(
            ctx.value(ctx.op(ops[0]).results[0]).ty.shape.raw(),
            &[1, 28, 70]
        );
    }

    /// reshape.cpp:155-170 — Reshape(Reshape(x)) fuses at
    /// ".fused_with_other".
    #[test]
    fn fuse_reshapes_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![2, 3, 4]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let r1 = b.create(
                OpName::new("IE", "Reshape"),
                vec![arg],
                vec![f16(vec![6, 4])],
                body,
            );
            b.ctx()
                .set_attr(r1, "shape", Attribute::IntArray(vec![6, 4]));
            let r1v = b.ctx().op(r1).results[0];
            let r2 = b.create(
                OpName::new("IE", "Reshape"),
                vec![r1v],
                vec![f16(vec![24])],
                body,
            );
            b.ctx().set_attr(r2, "shape", Attribute::IntArray(vec![24]));
            b.ctx().op_mut(r2).loc = Some("r2".into());
            let r2v = b.ctx().op(r2).results[0];
            b.create(OpName::new("func", "return"), vec![r2v], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the fused Reshape (".fused_with_other") chains into an
        // AffineReshape in the same run ([2,3,4] -> [24] has a clear
        // merge mapping)
        assert_eq!(names, vec!["IE.AffineReshape", "func.return"]);
        assert_eq!(ctx.op(ops[0]).loc.as_deref(), Some("r2.fused_with_other"));
        assert_eq!(ctx.op(ops[0]).operands, vec![arg]);
        assert_eq!(
            ctx.get_attr(ops[0], "shape_value")
                .and_then(|a| a.as_int_array()),
            Some(&[24i64][..])
        );
    }

    /// reshape.cpp:200-222 — a Reshape with a clear dim mapping becomes
    /// an AffineReshape ([2,3,4] -> [2,12]: [[0],[1,2]]).
    #[test]
    fn convert_to_affine_reshape_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![2, 3, 4]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let r = b.create(
                OpName::new("IE", "Reshape"),
                vec![arg],
                vec![f16(vec![2, 12])],
                body,
            );
            b.ctx()
                .set_attr(r, "shape", Attribute::IntArray(vec![2, 12]));
            let rv = b.ctx().op(r).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["IE.AffineReshape", "func.return"]);
        // [2,3,4] -> [2,12]: the merge form — in1 and in2 both map to
        // out1 (12 = 3 * 4)
        assert_eq!(
            ctx.get_attr(ops[0], "dim_mapping"),
            Some(&Attribute::StrArray(vec![
                "0".into(),
                "1".into(),
                "1".into()
            ]))
        );
        assert_eq!(
            ctx.get_attr(ops[0], "shape_value")
                .and_then(|a| a.as_int_array()),
            Some(&[2i64, 12][..])
        );
        assert_eq!(ctx.op(ops[0]).operands, vec![arg]);
    }

    /// The reassociation substrate (reshape_utils.cpp:79-183) — the
    /// worked forms. NOTE the mapping is the MERGE form the algorithm
    /// produces: several input dims may share one output dim group (the
    /// reference's own comment: "the reassociationVec is [[0], [1], [2],
    /// [2]]", reshape_utils.cpp:168-170).
    #[test]
    fn reassociation_map_worked_examples() {
        // n x c x h x w -> n x c x (h * w): in2,in3 merge into out2
        assert_eq!(
            create_reassociation_map(&[1, 8, 4, 4], &[1, 8, 16]).unwrap(),
            vec![vec![0], vec![1], vec![2], vec![2]]
        );
        // c x h x w -> (c / k) x k x h x w: in0 splits into out0,out1
        assert_eq!(
            create_reassociation_map(&[8, 4, 4], &[2, 4, 4, 4]).unwrap(),
            vec![vec![0, 1], vec![2], vec![3]]
        );
        // c x h x w -> n x (c * w) x h is NOT affine (c, w not adjacent:
        // 2 % 8 != 0 fails the divide)
        assert!(create_reassociation_map(&[2, 3, 4], &[1, 8, 3]).is_none());
        // c x h x w -> c x (h x w) x 1 x 1 (the trailing-ones exception
        // appends the unit output dims to the LAST input group)
        assert_eq!(
            create_reassociation_map(&[2, 3, 4], &[2, 12, 1, 1]).unwrap(),
            vec![vec![0], vec![1], vec![1, 2, 3]]
        );
    }
    /// MILE-46 round 3 (lever 5): THE LAZY CONTIGUOUS WINDOW — an
    /// IE.Slice over a const in the outer-contiguous geometry (the
    /// K-split tile class the DHW-54 canonicalizer's peak is made of)
    /// folds to a const whose `content_bytes` is a Window (base Arc +
    /// byte range), reads materialize to EXACTLY the copied tile's
    /// bytes, and a slice-of-slice COMPOSES the ranges (zero copies in
    /// the chain).
    #[test]
    fn lazy_window_slice_fold_and_composition() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let payload: Vec<u8> = (0u16..32).flat_map(|v| v.to_le_bytes()).collect();
        let sliced;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let c = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![8, 4])],
                body,
            );
            b.ctx()
                .set_attr(c, "content_bytes", Attribute::Bytes(payload.clone().into()));
            let cv = b.ctx().op(c).results[0];
            // offsets [3,0] sizes [2,4]: the outer-slice contiguous
            // tile — elements [12..20) of the flat window (bytes 24..40)
            let s = b.create(
                OpName::new("IE", "Slice"),
                vec![cv],
                vec![f16(vec![2, 4])],
                body,
            );
            b.ctx()
                .set_attr(s, "static_offsets", Attribute::IntArray(vec![3, 0]));
            b.ctx()
                .set_attr(s, "static_sizes", Attribute::IntArray(vec![2, 4]));
            b.ctx().op_mut(s).loc = Some("w0".into());
            sliced = b.ctx().op(s).results[0];
            b.create(OpName::new("func", "return"), vec![sliced], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the folded const (loc w0.subview) carries the LAZY window
        let folded = ctx
            .walk_block(body)
            .into_iter()
            .find(|o| ctx.op(*o).loc.as_deref() == Some("w0.subview"))
            .expect("the slice folded");
        match ctx.get_attr(folded, "content_bytes") {
            Some(Attribute::Window { base, start, len }) => {
                assert_eq!(*start, 24);
                assert_eq!(*len, 16);
                // the base carries the source const's payload (the Arc
                // is shared with the source, never copied)
                assert_eq!(&base[..], &payload[..]);
                // reads materialize to the exact tile bytes
                let got = ctx.get_attr(folded, "content_bytes").unwrap();
                assert_eq!(
                    got.as_byte_slice().unwrap(),
                    &payload[24..40],
                    "the lazy window reads as the copied tile"
                );
            }
            other => panic!("expected a lazy Window, got {other:?}"),
        }
        // SLICE-OF-SLICE: compose over the folded product's value
        let folded_v = ctx.op(folded).results[0];
        {
            let mut b = OpBuilder::new(&mut ctx);
            let s2 = b.create(
                OpName::new("IE", "Slice"),
                vec![folded_v],
                vec![f16(vec![1, 4])],
                body,
            );
            b.ctx()
                .set_attr(s2, "static_offsets", Attribute::IntArray(vec![1, 0]));
            b.ctx()
                .set_attr(s2, "static_sizes", Attribute::IntArray(vec![1, 4]));
            b.ctx().op_mut(s2).loc = Some("w1".into());
            let s2v = b.ctx().op(s2).results[0];
            b.create(OpName::new("func", "return"), vec![s2v], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let folded2 = ctx
            .walk_block(body)
            .into_iter()
            .find(|o| ctx.op(*o).loc.as_deref() == Some("w1.subview"))
            .expect("the second slice folded");
        match ctx.get_attr(folded2, "content_bytes") {
            Some(Attribute::Window { base, start, len }) => {
                // the composed range: base 24 + 1 row (8 bytes)
                assert_eq!(*start, 32);
                assert_eq!(*len, 8);
                assert_eq!(
                    ctx.get_attr(folded2, "content_bytes")
                        .unwrap()
                        .as_byte_slice()
                        .unwrap(),
                    &payload[32..40]
                );
                let _ = base;
            }
            other => panic!("expected the composed Window, got {other:?}"),
        }
    }

    /// The VPUIP.SubView const fold's lazy arm: the product window is
    /// the (base, range) form; the out-of-bounds geometry still
    /// declines (erases) exactly like the materializing form.
    #[test]
    fn lazy_window_subview_fold() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let payload: Vec<u8> = (0u16..16).flat_map(|v| v.to_le_bytes()).collect();
        let sub;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let c = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![4, 4])],
                body,
            );
            b.ctx()
                .set_attr(c, "content_bytes", Attribute::Bytes(payload.clone().into()));
            let cv = b.ctx().op(c).results[0];
            let sv = b.create(
                OpName::new("VPUIP", "SubView"),
                vec![cv],
                vec![f16(vec![2, 4])],
                body,
            );
            b.ctx()
                .set_attr(sv, "static_offsets", Attribute::IntArray(vec![1, 0]));
            b.ctx()
                .set_attr(sv, "static_sizes", Attribute::IntArray(vec![2, 4]));
            b.ctx().op_mut(sv).loc = Some("sv0".into());
            sub = b.ctx().op(sv).results[0];
            b.create(OpName::new("func", "return"), vec![sub], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let folded = ctx
            .walk_block(body)
            .into_iter()
            .find(|o| ctx.op(*o).loc.as_deref() == Some("sv0.subview"))
            .expect("the subview folded");
        match ctx.get_attr(folded, "content_bytes") {
            Some(Attribute::Window { start, len, .. }) => {
                assert_eq!(*start, 8);
                assert_eq!(*len, 16);
                assert_eq!(
                    ctx.get_attr(folded, "content_bytes")
                        .unwrap()
                        .as_byte_slice()
                        .unwrap(),
                    &payload[8..24]
                );
            }
            other => panic!("expected a lazy Window, got {other:?}"),
        }
    }
    /// subview.cpp:469-498 — the rotary pad_filter form: SubView([1,16])
    /// over the 16x16 buffer, then SubView([1,1,1,1]) over THAT, composes
    /// to one SubView over the buffer (offsets summed, inner sizes, the
    /// inner's loc; the producer swept dead).
    #[test]
    fn compose_subview_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![16, 16, 1, 1]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let row = b.create(
                OpName::new("VPUIP", "SubView"),
                vec![arg],
                vec![f16(vec![1, 16, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(row, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(row, "static_sizes", Attribute::IntArray(vec![1, 16, 1, 1]));
            let rowv = b.ctx().op(row).results[0];
            let elem = b.create(
                OpName::new("VPUIP", "SubView"),
                vec![rowv],
                vec![f16(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx().set_attr(
                elem,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0]),
            );
            b.ctx()
                .set_attr(elem, "static_sizes", Attribute::IntArray(vec![1, 1, 1, 1]));
            b.ctx().op_mut(elem).loc = Some("elem".into());
            let elemv = b.ctx().op(elem).results[0];
            b.create(OpName::new("func", "return"), vec![elemv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["VPUIP.SubView", "func.return"]);
        assert_eq!(ctx.op(ops[0]).loc.as_deref(), Some("elem"));
        assert_eq!(ctx.op(ops[0]).operands, vec![arg]);
        assert_eq!(
            ctx.get_attr(ops[0], "static_offsets")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64, 0, 0, 0][..])
        );
        assert_eq!(
            ctx.get_attr(ops[0], "static_sizes")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1, 1, 1][..])
        );
    }

    /// subview.cpp:476-478 — the staticStrides property declines the
    /// composition.
    #[test]
    fn compose_subview_declines_on_strides() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![16, 16, 1, 1]));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let row = b.create(
                OpName::new("VPUIP", "SubView"),
                vec![arg],
                vec![f16(vec![1, 16, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(row, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(row, "static_sizes", Attribute::IntArray(vec![1, 16, 1, 1]));
            let rowv = b.ctx().op(row).results[0];
            let elem = b.create(
                OpName::new("VPUIP", "SubView"),
                vec![rowv],
                vec![f16(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx().set_attr(
                elem,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0]),
            );
            b.ctx()
                .set_attr(elem, "static_sizes", Attribute::IntArray(vec![1, 1, 1, 1]));
            b.ctx().set_attr(
                elem,
                "static_strides",
                Attribute::IntArray(vec![1, 1, 1, 1]),
            );
            let elemv = b.ctx().op(elem).results[0];
            b.create(OpName::new("func", "return"), vec![elemv], vec![], body);
        }
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // both SubViews survive
        assert_eq!(names, vec!["VPUIP.SubView", "VPUIP.SubView", "func.return"]);
    }
}

#[cfg(test)]
mod fuse_reorders_tests {
    use super::*;
    use crate::vpux::ir::{IrContext, OpBuilder, OpName};
    use crate::vpux::passes::canonicalizer::CanonicalizerPass;
    use crate::vpux::passes::{Pass, PassContext};

    fn f16(shape: Vec<i64>) -> crate::vpux::ir::types::NdType {
        crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(shape),
            crate::vpux::ir::types::DimsOrder::from_num_dims(4),
            crate::vpux::ir::types::ElemType::F16,
            crate::vpux::ir::types::MemoryKind::DDR,
        )
    }

    /// reorder.td FuseReorders: Reorder(Reorder(x, NCHW), NCWH) becomes
    /// one Reorder(x, NCWH).
    #[test]
    fn fuse_reorders_fires() {
        let mut ctx = IrContext::default();
        let module = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], module);
        let arg = {
            let c = b.ctx();
            c.add_block_arg(body, f16(vec![1, 4, 8, 8]))
        };
        let inner_ty = {
            let mut t = f16(vec![1, 4, 8, 8]);
            t.order = crate::vpux::ir::types::DimsOrder::NCHW;
            t
        };
        let outer_ty = {
            let mut t = f16(vec![1, 4, 8, 8]);
            t.order = crate::vpux::ir::types::DimsOrder::NCWH;
            t
        };
        let inner = b.create(
            OpName::new("IE", "Reorder"),
            vec![arg],
            vec![inner_ty],
            body,
        );
        b.ctx()
            .set_attr(inner, "dst_order", Attribute::Opaque("NCHW".into()));
        let inner_v = b.ctx().op(inner).results[0];
        let outer = b.create(
            OpName::new("IE", "Reorder"),
            vec![inner_v],
            vec![outer_ty],
            body,
        );
        b.ctx()
            .set_attr(outer, "dst_order", Attribute::Opaque("NCWH".into()));
        let ov = b.ctx().op(outer).results[0];
        b.create(OpName::new("func", "return"), vec![ov], vec![], body);
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let reorders: Vec<_> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Reorder"))
            .collect();
        assert_eq!(reorders.len(), 1, "the R∘R chain fuses to one Reorder");
        let r = reorders[0];
        // the fused reorder reads the ARGUMENT and carries the OUTER dst order
        assert_eq!(ctx.op(r).operands[0], arg);
        assert_eq!(
            ctx.get_attr(r, "dst_order"),
            Some(&Attribute::Opaque("NCWH".into()))
        );
    }
}

#[cfg(test)]
mod mile21_tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    /// VPU/IR/ops/mem_permute.cpp:23-44 — the MatMulToNCE output
    /// marshalling MP (GNCHW dst + GCWNH mem_perm, the LLM graph's 56)
    /// folds to a VPU.PermuteCast at the LowerIE2VPU canonicalizer.
    #[test]
    fn vpu_mem_permute_marshalling_folds_to_permute_cast() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let arg = ctx.add_block_arg(body, f16(vec![2, 1, 1152, 6, 1], DimsOrder::GNHWC));
        let mut b = OpBuilder::new(&mut ctx);
        let out_ty = f16(vec![2, 6, 1152, 1, 1], DimsOrder::GNCHW);
        let mp = b.create(
            OpName::new("VPU", "MemPermute"),
            vec![arg],
            vec![out_ty],
            body,
        );
        b.ctx()
            .set_attr(mp, "dst_order", Attribute::Opaque("GNCHW".into()));
        b.ctx()
            .set_attr(mp, "mem_perm", Attribute::Opaque("GCWNH".into()));
        let mpv = b.ctx().op(mp).results[0];
        b.create(OpName::new("func", "return"), vec![mpv], vec![], body);
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let mut names = std::collections::BTreeMap::new();
        for op in ctx.walk_block(body) {
            *names.entry(ctx.op(op).name.to_string()).or_insert(0) += 1;
        }
        assert!(
            names.contains_key("VPU.PermuteCast") && !names.contains_key("VPU.MemPermute"),
            "expected the marshalling MP to fold to a PermuteCast, got {names:?}"
        );
    }

    /// IE/IR/ops/swish.cpp:39-67 ConvertConstToAttr — a Swish without
    /// beta_value is re-created with the 1.0 default stamped (MILE-27:
    /// the LLM graph's 28 silu Swishes — the dump pin attrs =
    /// [1.000000e+00]); the beta operand drops, the attr fires.
    #[test]
    fn swish_convert_const_to_attr_stamps_the_default() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let arg = ctx.add_block_arg(body, f16(vec![1, 1, 1, 8960], DimsOrder::NCHW));
        let mut b = OpBuilder::new(&mut ctx);
        let sw = b.create(
            OpName::new("IE", "Swish"),
            vec![arg],
            vec![f16(vec![1, 1, 1, 8960], DimsOrder::NCHW)],
            body,
        );
        // NO beta_value attr — the silu import form
        let swv = b.ctx().op(sw).results[0];
        b.create(OpName::new("func", "return"), vec![swv], vec![], body);
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let swishes: Vec<_> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Swish"))
            .collect();
        assert_eq!(swishes.len(), 1, "the rewrite replaces in place");
        let stamped = swishes[0];
        assert_eq!(
            ctx.get_attr(stamped, "beta_value"),
            Some(&Attribute::Float(1.0)),
            "the 1.0 default stamped (swish.cpp:50)"
        );
        assert_eq!(
            ctx.op(stamped).operands.len(),
            1,
            "the beta operand dropped (replaceOpWithNewOp input, nullptr, attr)"
        );
    }

    /// convolution.cpp:299-355 `GroupsToAttr` — the LFM temporal-conv form:
    /// the groups-attr-less GroupConvolution ([1,2048,4] data over a
    /// [2048,1,1,3] filter) stamps groups = 2048 and collapses the filter
    /// to [2048,1,3] via a materialized IE.Reshape (the non-const
    /// createOrFold arm); the four array attrs and the result type carry
    /// verbatim.
    #[test]
    fn groups_to_attr_collapses_the_lfm_filter() {
        fn f16t(shape: Vec<i64>) -> NdType {
            let rank = shape.len();
            NdType::new(
                Shape(shape),
                DimsOrder::from_num_dims(rank),
                ElemType::F16,
                MemoryKind::DDR,
            )
        }
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let input = ctx.add_block_arg(body, f16t(vec![1, 2048, 4]));
        let filter = ctx.add_block_arg(body, f16t(vec![2048, 1, 1, 3]));
        let mut b = OpBuilder::new(&mut ctx);
        let gc = b.create(
            OpName::new("IE", "GroupConvolution"),
            vec![input, filter],
            vec![f16t(vec![1, 2048, 2])],
            body,
        );
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1])),
            ("pads_begin", Attribute::IntArray(vec![0])),
            ("pads_end", Attribute::IntArray(vec![0])),
            ("dilations", Attribute::IntArray(vec![1])),
        ] {
            b.ctx().set_attr(gc, k, v);
        }
        b.ctx().op_mut(gc).loc = Some("__module".into());
        let gcv = b.ctx().op(gc).results[0];
        b.create(OpName::new("func", "return"), vec![gcv], vec![], body);
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let convs: Vec<_> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .collect();
        assert_eq!(convs.len(), 1, "the rewrite replaces in place");
        let conv = convs[0];
        assert_eq!(
            ctx.get_attr(conv, "groups"),
            Some(&Attribute::Int {
                value: 2048,
                width: 64
            }),
            "groups = filterShape[0] stamped (convolution.cpp:305-306)"
        );
        // the collapsed filter rides a materialized reshape
        // [2048,1,1,3] -> [2048,1,3] (IE.Reshape from the createOrFold;
        // ConvertToAffineReshape may retype it to IE.AffineReshape within
        // the same canonicalizer sweep — the reference's own [94]-BEFORE
        // boundary dump carries the AffineReshape form)
        let filter_res = ctx.op(conv).operands[1];
        assert_eq!(
            ctx.value(filter_res).ty.shape.raw().to_vec(),
            vec![2048, 1, 3],
            "shape[1] *= shape[0]; erase begin (:312-313)"
        );
        let reshape = ctx.defining_op(filter_res).unwrap();
        assert!(
            ctx.op(reshape).name == OpName::new("IE", "Reshape")
                || ctx.op(reshape).name == OpName::new("IE", "AffineReshape"),
            "the collapse reshape materialized as {}",
            ctx.op(reshape).name
        );
        assert!(
            ctx.op(reshape)
                .loc
                .as_deref()
                .map(|l| l == "__module.weights" || l == "__module")
                .unwrap_or(false),
            "takeOpLoc(convOp, \"weights\") (:315-316) — got {:?}",
            ctx.op(reshape).loc
        );
        assert_eq!(
            ctx.value(ctx.op(conv).results[0]).ty.shape.raw().to_vec(),
            vec![1, 2048, 2],
            "the result type carries (inferGroupConvolutionOutputShapeInfo is shape-conserving)"
        );
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1])),
            ("pads_begin", Attribute::IntArray(vec![0])),
            ("pads_end", Attribute::IntArray(vec![0])),
            ("dilations", Attribute::IntArray(vec![1])),
        ] {
            assert_eq!(ctx.get_attr(conv, k), Some(&v), "{k} carried verbatim");
        }
    }

    /// convolution.cpp:302-304 — groups already present: the pattern
    /// declines (the convert-scaleshift-to-depthwise products, the
    /// [8]-canonicalized forms).
    #[test]
    fn groups_to_attr_declines_when_groups_present() {
        fn f16t(shape: Vec<i64>) -> NdType {
            let rank = shape.len();
            NdType::new(
                Shape(shape),
                DimsOrder::from_num_dims(rank),
                ElemType::F16,
                MemoryKind::DDR,
            )
        }
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let input = ctx.add_block_arg(body, f16t(vec![1, 2048, 4, 1]));
        let filter = ctx.add_block_arg(body, f16t(vec![2048, 1, 3, 1]));
        let mut b = OpBuilder::new(&mut ctx);
        let gc = b.create(
            OpName::new("IE", "GroupConvolution"),
            vec![input, filter],
            vec![f16t(vec![1, 2048, 2, 1])],
            body,
        );
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
            (
                "groups",
                Attribute::Int {
                    value: 2048,
                    width: 64,
                },
            ),
        ] {
            b.ctx().set_attr(gc, k, v);
        }
        let gcv = b.ctx().op(gc).results[0];
        b.create(OpName::new("func", "return"), vec![gcv], vec![], body);
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let convs: Vec<_> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .collect();
        assert_eq!(convs.len(), 1);
        assert_eq!(ctx.op(convs[0]).operands[1], filter, "the op is untouched");
    }

    /// pad.cpp:66-160 `ConvertConstToAttr` — the LFM mask-pad form: the
    /// const pads_begin/pads_end/pad_value OPERANDS fold into the
    /// pads_begin_attr/pads_end_attr/pad_value_attr attrs (the
    /// Pad-unwrapping passes' reading form); the rebuilt op keeps ONLY
    /// the input operand.
    #[test]
    fn pad_convert_const_to_attr_folds_the_lfm_mask_pad() {
        fn f16t(shape: Vec<i64>) -> NdType {
            let rank = shape.len();
            NdType::new(
                Shape(shape),
                DimsOrder::from_num_dims(rank),
                ElemType::F16,
                MemoryKind::DDR,
            )
        }
        fn i64t(shape: Vec<i64>) -> NdType {
            let rank = shape.len();
            NdType::new(
                Shape(shape),
                DimsOrder::from_num_dims(rank),
                ElemType::I64,
                MemoryKind::DDR,
            )
        }
        fn f32t(shape: Vec<i64>) -> NdType {
            let rank = shape.len();
            NdType::new(
                Shape(shape),
                DimsOrder::from_num_dims(rank),
                ElemType::F32,
                MemoryKind::DDR,
            )
        }
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let input = ctx.add_block_arg(body, f16t(vec![1, 1152]));
        // the pads/pad_value consts
        let mut b = OpBuilder::new(&mut ctx);
        let pb = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![i64t(vec![2])],
            body,
        );
        b.ctx().set_attr(
            pb,
            "content_bytes",
            Attribute::Bytes(
                [0i64, 0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()
                    .into(),
            ),
        );
        let pe = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![i64t(vec![2])],
            body,
        );
        b.ctx().set_attr(
            pe,
            "content_bytes",
            Attribute::Bytes(
                [0i64, 1151]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()
                    .into(),
            ),
        );
        let pv = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![f32t(vec![1])],
            body,
        );
        b.ctx().set_attr(
            pv,
            "content_bytes",
            Attribute::Bytes(0f32.to_le_bytes().to_vec().into()),
        );
        let (pbv, pev, pvv) = (
            b.ctx().op(pb).results[0],
            b.ctx().op(pe).results[0],
            b.ctx().op(pv).results[0],
        );
        let pad = b.create(
            OpName::new("IE", "Pad"),
            vec![input, pbv, pev, pvv],
            vec![f16t(vec![1, 2303])],
            body,
        );
        b.ctx().set_attr(
            pad,
            "mode",
            Attribute::Opaque("#IE.pad_mode<CONSTANT>".into()),
        );
        let padv = b.ctx().op(pad).results[0];
        b.create(OpName::new("func", "return"), vec![padv], vec![], body);
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let pads: Vec<_> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Pad"))
            .collect();
        assert_eq!(pads.len(), 1, "the rewrite replaces in place");
        let pad = pads[0];
        assert_eq!(
            ctx.op(pad).operands.len(),
            1,
            "the folded pads/pad_value operands dropped (:137-146)"
        );
        assert_eq!(ctx.op(pad).operands[0], input);
        assert_eq!(
            ctx.get_attr(pad, "pads_begin_attr"),
            Some(&Attribute::IntArray(vec![0, 0])),
            "extractPads read the const operand (pad_extract.cpp:33-44)"
        );
        assert_eq!(
            ctx.get_attr(pad, "pads_end_attr"),
            Some(&Attribute::IntArray(vec![0, 1151]))
        );
        assert_eq!(
            ctx.get_attr(pad, "pad_value_attr"),
            Some(&Attribute::Float(0.0)),
            "getSplatValue<float> (:137-139)"
        );
        assert_eq!(
            ctx.get_attr(pad, "mode"),
            Some(&Attribute::Opaque("#IE.pad_mode<CONSTANT>".into())),
            "the mode carried verbatim"
        );
    }

    /// permute_cast.cpp:344-358 VPU::PermuteCastOp::fold's const arm —
    /// a TRIVIAL permutation over a const folds into the re-typed
    /// const (the same content_bytes, the cast's result order): the
    /// LFM prefill's weights-scales band (the [1,65536,1,1] NCHW const
    /// re-ordered to NHWC — only the unit dims move), the BT-54
    /// const-rooted-chain root.
    #[test]
    fn vpu_trivial_permute_cast_over_const_folds() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
        fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
            NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
        }
        let nchw = DimsOrder::from_permutation(&[
            crate::vpux::ir::types::Dim(0),
            crate::vpux::ir::types::Dim(1),
            crate::vpux::ir::types::Dim(2),
            crate::vpux::ir::types::Dim(3),
        ])
        .unwrap();
        let nhwc = DimsOrder::from_permutation(&[
            crate::vpux::ir::types::Dim(0),
            crate::vpux::ir::types::Dim(2),
            crate::vpux::ir::types::Dim(3),
            crate::vpux::ir::types::Dim(1),
        ])
        .unwrap();
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        // the scales const: [1,65536,1,1] NCHW, 65536 f16 elements
        let payload: Vec<u8> = (0..65536usize)
            .flat_map(|i| (i as u16).to_le_bytes())
            .collect();
        let mut b = OpBuilder::new(&mut ctx);
        let cst = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![f16(vec![1, 65536, 1, 1], nchw)],
            body,
        );
        b.ctx().set_attr(
            cst,
            "content_bytes",
            Attribute::Bytes(payload.clone().into()),
        );
        let cstv = b.ctx().op(cst).results[0];
        let pc = b.create(
            OpName::new("VPU", "PermuteCast"),
            vec![cstv],
            vec![f16(vec![1, 65536, 1, 1], nhwc)],
            body,
        );
        b.ctx()
            .set_attr(pc, "mem_perm", Attribute::Opaque("NHWC".into()));
        b.ctx()
            .set_attr(pc, "dst_order", Attribute::Opaque("NHWC".into()));
        let pcv = b.ctx().op(pc).results[0];
        b.create(OpName::new("func", "return"), vec![pcv], vec![], body);

        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let mut consts = 0;
        let mut permutes = 0;
        let mut returned_ty = None;
        for o in ctx.walk_block(body) {
            let n = ctx.op(o).name.clone();
            if n == OpName::new("VPU", "PermuteCast") {
                permutes += 1;
            }
            if n == OpName::new("const", "Declare") {
                consts += 1;
                let bytes = ctx
                    .get_attr(o, "content_bytes")
                    .and_then(|a| a.as_byte_arc())
                    .unwrap();
                assert_eq!(&bytes[..], &payload[..], "the window is unchanged");
            }
            if n == OpName::new("func", "return") {
                let v = ctx.op(o).operands[0];
                returned_ty = Some(ctx.value(v).ty.clone());
            }
        }
        assert_eq!(permutes, 0, "the PermuteCast folded");
        assert_eq!(consts, 1, "the base const is DCEd, ONE folded const stays");
        let ty = returned_ty.expect("the return");
        assert_eq!(ty.order, nhwc, "the folded const carries the cast's order");
        assert_eq!(ty.shape.raw(), vec![1, 65536, 1, 1]);
    }

    /// The NON-trivial permutation declines (the data-moving class the
    /// substrate keeps unfolded — the m4-judgment boundary): a perm
    /// that reorders two non-unit dims moves bytes, so the fold's
    /// no-data-movement premise fails and the op survives.
    #[test]
    fn nontrivial_permute_cast_over_const_survives() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
        fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
            NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
        }
        let nchw = DimsOrder::from_permutation(&[
            crate::vpux::ir::types::Dim(0),
            crate::vpux::ir::types::Dim(1),
            crate::vpux::ir::types::Dim(2),
            crate::vpux::ir::types::Dim(3),
        ])
        .unwrap();
        // the perm moving d1 (size 3) before d0 (size 2): non-trivial
        let swapped = DimsOrder::from_permutation(&[
            crate::vpux::ir::types::Dim(1),
            crate::vpux::ir::types::Dim(0),
            crate::vpux::ir::types::Dim(2),
            crate::vpux::ir::types::Dim(3),
        ])
        .unwrap();
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let payload: Vec<u8> = (0..6usize).flat_map(|i| (i as u16).to_le_bytes()).collect();
        let mut b = OpBuilder::new(&mut ctx);
        let cst = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![f16(vec![2, 3, 1, 1], nchw)],
            body,
        );
        b.ctx()
            .set_attr(cst, "content_bytes", Attribute::Bytes(payload.into()));
        let cstv = b.ctx().op(cst).results[0];
        let pc = b.create(
            OpName::new("VPU", "PermuteCast"),
            vec![cstv],
            vec![f16(vec![2, 3, 1, 1], swapped)],
            body,
        );
        b.ctx()
            .set_attr(pc, "mem_perm", Attribute::Opaque("[1, 0, 2, 3]".into()));
        b.ctx()
            .set_attr(pc, "dst_order", Attribute::Opaque("[1, 0, 2, 3]".into()));
        let pcv = b.ctx().op(pc).results[0];
        b.create(OpName::new("func", "return"), vec![pcv], vec![], body);

        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let permutes: Vec<_> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("VPU", "PermuteCast"))
            .collect();
        assert_eq!(permutes.len(), 1, "the non-trivial perm keeps the op");
    }

    /// The BT-54 chain dissolution (the round's product pin): const →
    /// PermuteCast → SubView collapses onto ONE window const — the
    /// PermuteCast folds first (the trivial re-type), then the SubView
    /// folds over the folded const (subview.cpp:451-458), the greedy
    /// driver's fixpoint ordering the reference's own canonicalizer
    /// runs.
    #[test]
    fn const_permute_cast_subview_chain_collapses() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
        fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
            NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
        }
        let nchw = DimsOrder::from_permutation(&[
            crate::vpux::ir::types::Dim(0),
            crate::vpux::ir::types::Dim(1),
            crate::vpux::ir::types::Dim(2),
            crate::vpux::ir::types::Dim(3),
        ])
        .unwrap();
        let nhwc = DimsOrder::from_permutation(&[
            crate::vpux::ir::types::Dim(0),
            crate::vpux::ir::types::Dim(2),
            crate::vpux::ir::types::Dim(3),
            crate::vpux::ir::types::Dim(1),
        ])
        .unwrap();
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let payload: Vec<u8> = (0..65536usize)
            .flat_map(|i| (i as u16).to_le_bytes())
            .collect();
        let mut b = OpBuilder::new(&mut ctx);
        let cst = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![f16(vec![1, 65536, 1, 1], nchw)],
            body,
        );
        b.ctx().set_attr(
            cst,
            "content_bytes",
            Attribute::Bytes(payload.clone().into()),
        );
        let cstv = b.ctx().op(cst).results[0];
        let pc = b.create(
            OpName::new("VPU", "PermuteCast"),
            vec![cstv],
            vec![f16(vec![1, 65536, 1, 1], nhwc)],
            body,
        );
        b.ctx()
            .set_attr(pc, "mem_perm", Attribute::Opaque("NHWC".into()));
        b.ctx()
            .set_attr(pc, "dst_order", Attribute::Opaque("NHWC".into()));
        let pcv = b.ctx().op(pc).results[0];
        let sv = b.create(
            OpName::new("VPUIP", "SubView"),
            vec![pcv],
            vec![f16(vec![1, 13120, 1, 1], nhwc)],
            body,
        );
        b.ctx()
            .set_attr(sv, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
        b.ctx().set_attr(
            sv,
            "static_sizes",
            Attribute::IntArray(vec![1, 13120, 1, 1]),
        );
        let svv = b.ctx().op(sv).results[0];
        b.create(OpName::new("func", "return"), vec![svv], vec![], body);

        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let mut consts = 0;
        for o in ctx.walk_block(body) {
            let n = ctx.op(o).name.clone();
            assert_ne!(n, OpName::new("VPU", "PermuteCast"), "the cast folded");
            assert_ne!(n, OpName::new("VPUIP", "SubView"), "the subview folded");
            if n == OpName::new("const", "Declare") {
                consts += 1;
                let ty = ctx.value(ctx.op(o).results[0]).ty.clone();
                assert_eq!(ty.shape.raw(), vec![1, 13120, 1, 1], "the window const");
                assert_eq!(ty.order, nhwc, "the window carries the cast's order");
                let bytes = ctx
                    .get_attr(o, "content_bytes")
                    .and_then(|a| a.as_byte_arc())
                    .unwrap();
                assert_eq!(&bytes[..], &payload[..13120 * 2], "the window bytes");
            }
        }
        assert_eq!(consts, 1, "ONE window const, the base DCEd");
    }
}
