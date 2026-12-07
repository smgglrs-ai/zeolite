//! VPU.OptimizeConcat — dialect/VPU/transforms/passes/optimize_concat.cpp
//! (752 l), 1:1 (corpus-scoped where marked).
//!
//! The pass's pattern set (safeRunOnFunc :729-737): EliminateConcat,
//! EliminateSameSiblingConcat, FuseMultipleConcatOpsAroundGatherDMA,
//! AbsorbConcatIntoForOpAroundGatherDMA, over
//! mlir::applyPatternsGreedily.
//!
//! # The LLM firing form (MILE-24, the tiling band's tail)
//!
//! The band's tiling (EnsureNCEOpsSizeRequirements#1) leaves the
//! lm_head conv's reassembly Concat — its only users are the tiled
//! Eltwise's 19 operand slices, each EXACTLY covering one of the 19
//! conv tiles ([0, k*8000, 0, 0] + [1, 8000, 1, 1] over the
//! [8000 x 18, 7936] tiling). **EliminateConcat** (:35-150) rewrites
//! each such Slice to slice its covered concat input directly (the
//! offset shifted into the input's frame) and leaves the Concat dead
//! — the local DCE erases it. The rewritten slices are FULL-coverage
//! over the conv tiles and fold at the next canonicalizer
//! (VPU::SliceOp::fold's identity arm, slice.cpp:151-153) — the
//! dump-pinned end state: the Eltwise tiles consume the conv tiles
//! DIRECTLY, +19 surviving Slices (the Eltwise's other operand, the
//! activation input's slices), +1 surviving Concat (the Eltwise's
//! own reassembly).
//!
//! The FFN tiles' Concats (336 of them, under the pre-existing
//! 12-way layer Concats) are NOT this pass's products: they flatten
//! at the band's canonicalizer slot (ConcatOp's OWN
//! getCanonicalizationPatterns — FuseConcatsWithDifferentAxes,
//! concat.cpp:795-798 — translated in the canonicalizer).
//!
//! `optimizeOnlyOuterConcat = false` at both pinned call sites
//! (NPU40XX/dialect/VPU/transforms/pipelines.cpp:135 and :41 — the
//! DHW #1 and #2 slots), so EliminateConcat's extra axis conditions
//! (:107-111) are dead.
//!
//! The other three patterns decline on every corpus entry:
//! - EliminateSameSiblingConcat (:168-303) roots on a Concat with
//!   exactly one non-const input whose (possibly PermuteCast-wrapped)
//!   root has multiple uses and splat const siblings — no corpus
//!   form (the LLM Concats' inputs are activations and non-splat
//!   consts); a matching root errors loudly (no stand-in).
//! - FuseMultipleConcatOpsAroundGatherDMA (:305-468) and
//!   AbsorbConcatIntoForOpAroundGatherDMA (:470-540) root on
//!   GatherDMA-producing slice chains / scf::ForOp loops — neither
//!   exists in the substrate's VPU stage (no scf dialect; the LLM
//!   GatherDMAs feed no Concat here); matching roots error loudly.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.OptimizeConcat";

/// The substrate's Concat carries the per-input static_offsets as one
/// flattened IntArray of concatenated rows (the importer convention —
/// ie.rs getConcatAxesFromOffsets).
fn concat_offset_rows(ctx: &IrContext, op: OpId, rank: usize) -> Option<Vec<Vec<i64>>> {
    let flat = ctx.get_attr(op, "static_offsets")?.as_int_array()?.to_vec();
    if flat.len() % rank != 0 {
        return None;
    }
    Some(flat.chunks(rank).map(|r| r.to_vec()).collect())
}

/// `EliminateConcat` (optimize_concat.cpp:35-150).
struct EliminateConcat;

impl RewritePattern for EliminateConcat {
    fn name(&self) -> &'static str {
        "EliminateConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/optimize_concat.cpp:35-150"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let out_ty = rw.ctx.value_type(rw.ctx.op(op).results[0]).clone();
        let rank = out_ty.shape.raw().len();
        // :43-45 — the offsets form is required
        let Some(concat_offsets) = concat_offset_rows(rw.ctx, op, rank) else {
            return Ok(false);
        };
        // :49-61 — the single-use shape-preserving PermuteCast window:
        // the slices read the PermuteCast's output (sliceParent), and
        // each rewritten slice wraps its input in a matching
        // PermuteCast. A single-use PermuteCast with DIFFERENT
        // in/out shapes declines the pattern outright.
        let users: Vec<OpId> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        let mut slice_parent = op;
        let mut permute_cast: Option<OpId> = None;
        if users.len() == 1 {
            let user = users[0];
            if rw.ctx.op(user).name == OpName::new("VPU", "PermuteCast") {
                let in_shape = rw
                    .ctx
                    .value_type(rw.ctx.op(user).operands[0])
                    .shape
                    .raw()
                    .to_vec();
                if in_shape != out_ty.shape.raw() {
                    return Ok(false);
                }
                permute_cast = Some(user);
                slice_parent = user;
            }
        }
        let parent_result = rw.ctx.op(slice_parent).results[0];
        let parent_users: Vec<OpId> = rw
            .ctx
            .value(parent_result)
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        let operands = rw.ctx.op(op).operands.clone();
        // :63-129 — every user must be a Slice that fits ENTIRELY
        // within one single-use concat input
        let mut rewrites: Vec<(OpId, Vec<i64>, ValueId)> = Vec::new();
        for &user in &parent_users {
            if rw.ctx.op(user).name != OpName::new("VPU", "Slice") {
                return Ok(false);
            }
            let Some(slice_offsets) = rw
                .ctx
                .get_attr(user, "static_offsets")
                .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
            else {
                return Ok(false);
            };
            let slice_sizes = rw
                .ctx
                .get_attr(user, "static_sizes")
                .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
                .unwrap_or_default();
            let slice_out_shape = rw
                .ctx
                .value_type(rw.ctx.op(user).results[0])
                .shape
                .raw()
                .to_vec();
            let mut found = false;
            for (&input, concat_offset) in operands.iter().zip(concat_offsets.iter()) {
                // :84-88 — a multi-use input's producer blocks the fold
                if let Some(def) = rw.ctx.defining_op(input) {
                    if rw.ctx.value(input).uses.len() != 1 {
                        continue;
                    }
                    let _ = def;
                }
                let input_shape = rw.ctx.value_type(input).shape.raw();
                // :90-98 — isSubTensor: the slice fits inside this
                // input's region on every dim
                let is_sub = slice_offsets
                    .iter()
                    .zip(concat_offset.iter())
                    .zip(input_shape.iter())
                    .zip(slice_out_shape.iter())
                    .all(|(((so, co), is), ss)| so >= co && co + is >= so + ss);
                let _ = slice_sizes;
                if !is_sub {
                    continue;
                }
                // :113-117 — shift the offsets into the input's frame
                let new_offsets: Vec<i64> = slice_offsets
                    .iter()
                    .zip(concat_offset.iter())
                    .map(|(&so, &co)| so - co)
                    .collect();
                rewrites.push((user, new_offsets, input));
                found = true;
                break;
            }
            if !found {
                return Ok(false);
            }
        }
        // :132-145 — replaceOpWithNewOp<VPU::SliceOp>(origSlice,
        // type, sliceInput, shiftedOffsets, origSizes); the
        // PermuteCast window wraps each slice input first
        // (:136-139)
        for (slice, offsets, input) in rewrites {
            let mut slice_input = input;
            if let Some(pc) = permute_cast {
                let pc_in_ty = rw.ctx.value_type(rw.ctx.op(pc).operands[0]).clone();
                let pc_out_ty = rw.ctx.value_type(rw.ctx.op(pc).results[0]).clone();
                let loc = rw.ctx.op(pc).loc.clone().unwrap_or_default();
                let new_pc = crate::vpux::ir::create_op_at(
                    rw.ctx,
                    OpName::new("VPU", "PermuteCast"),
                    vec![slice_input],
                    vec![pc_out_ty],
                    Some(loc),
                    crate::vpux::ir::InsertPos::Before(slice),
                );
                for key in ["dst_order", "mem_perm"] {
                    if let Some(a) = rw.ctx.get_attr(pc, key).cloned() {
                        rw.ctx.set_attr(new_pc, key, a);
                    }
                }
                let _ = pc_in_ty;
                slice_input = rw.ctx.op(new_pc).results[0];
            }
            let out_ty = rw.ctx.value_type(rw.ctx.op(slice).results[0]).clone();
            let sizes = rw
                .ctx
                .get_attr(slice, "static_sizes")
                .and_then(|a| a.as_int_array().map(|a| a.to_vec()))
                .unwrap_or_else(|| out_ty.shape.raw().to_vec());
            let loc = rw.ctx.op(slice).loc.clone().unwrap_or_default();
            let new = crate::vpux::ir::create_op_at(
                rw.ctx,
                OpName::new("VPU", "Slice"),
                vec![input],
                vec![out_ty],
                Some(loc),
                crate::vpux::ir::InsertPos::Before(slice),
            );
            rw.ctx.set_attr(
                new,
                "static_offsets",
                crate::vpux::ir::Attribute::IntArray(offsets),
            );
            rw.ctx.set_attr(
                new,
                "static_sizes",
                crate::vpux::ir::Attribute::IntArray(sizes),
            );
            let new_v = rw.ctx.op(new).results[0];
            let old_v = rw.ctx.op(slice).results[0];
            rw.ctx.replace_all_uses_with(old_v, new_v);
            rw.ctx.erase_op(slice);
        }
        // the Concat is dead (every user rewritten); the greedy
        // driver's dead-op elimination takes it — the substrate erases
        // it here when the use list is empty
        if rw.ctx.value(rw.ctx.op(op).results[0]).uses.is_empty() {
            rw.erase_op(op);
        }
        Ok(true)
    }
}

use crate::vpux::ir::ValueId;

/// `EliminateSameSiblingConcat` (optimize_concat.cpp:168-303) — the
/// sibling dedup: a Concat with splat const inputs + ONE activation
/// input whose root has multiple users; every OTHER user that is a
/// byte-identical Concat (same input count, output type,
/// static_offsets, and matching splat siblings) is replaced by this
/// one. The splat-value comparison (`Const::getSplatValue<int64_t>`,
/// content.hpp:234-243 — the first element checked-cast to i64) is
/// carried by the materialized windows' byte equality (equal bytes
/// of the same element type cast to the same i64; the reference
/// THROWS on a lossy cast, so only exactly-representable values
/// survive on real graphs).
struct EliminateSameSiblingConcat;

impl EliminateSameSiblingConcat {
    /// :184-186 — a non-splat const input declines the pattern.
    fn const_splat_bytes(ctx: &IrContext, def: OpId) -> Option<Vec<u8>> {
        let bytes = match ctx.op(def).attrs.get("content_bytes") {
            Some(crate::vpux::ir::Attribute::Bytes(b)) => b.clone(),
            _ => return None,
        };
        if bytes.is_empty() || !bytes[1..].iter().all(|&b| b == bytes[0]) {
            return None;
        }
        Some(bytes.to_vec())
    }
}

impl RewritePattern for EliminateSameSiblingConcat {
    fn name(&self) -> &'static str {
        "EliminateSameSiblingConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/optimize_concat.cpp:168-303"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // :174-202 — exactly one activation input, every const input
        // a splat
        let operands = ctx.op(op).operands.clone();
        let mut act: Option<(usize, ValueId)> = None;
        let mut slots: Vec<(usize, Option<OpId>)> = Vec::new();
        for (i, &v) in operands.iter().enumerate() {
            match ctx.defining_op(v) {
                Some(d) if ctx.op(d).name == OpName::new("const", "Declare") => {
                    if Self::const_splat_bytes(ctx, d).is_none() {
                        return Ok(false);
                    }
                    slots.push((i, Some(d)));
                }
                _ => {
                    if act.is_some() {
                        return Ok(false);
                    }
                    act = Some((i, v));
                    slots.push((i, None));
                }
            }
        }
        let Some((_, act_v)) = act else {
            return Ok(false);
        };
        // :204-215 — the root (through a single-use PermuteCast)
        let mut root = act_v;
        let mut pre_permute_out_ty = None;
        if let Some(def) = ctx.defining_op(root) {
            if ctx.op(def).name == OpName::new("VPU", "PermuteCast") {
                if ctx.value(root).uses.len() != 1 {
                    return Ok(false);
                }
                pre_permute_out_ty = Some(ctx.value_type(root));
                root = ctx.op(def).operands[0];
            }
        }
        let Some(root_def) = ctx.defining_op(root) else {
            return Ok(false);
        };
        // :217-219 — root == nullptr || root->hasOneUse() declines
        if ctx.op(root_def).results.len() == 1 && ctx.value(root).uses.len() == 1 {
            return Ok(false);
        }
        let root_result = root;
        // :249-283 — the root's users (through single-use matching
        // PermuteCasts): identical sibling Concats
        let orig_offsets = ctx.get_attr(op, "static_offsets").cloned();
        let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
        let mut siblings: Vec<OpId> = Vec::new();
        for u in ctx.value(root_result).uses.clone() {
            let mut user = u.op;
            if ctx.op(user).name == OpName::new("VPU", "PermuteCast") {
                if ctx.value(ctx.op(user).results[0]).uses.len() != 1 {
                    continue;
                }
                if let Some(pre) = &pre_permute_out_ty {
                    if ctx.value_type(ctx.op(user).results[0]) != *pre {
                        continue;
                    }
                }
                let next = ctx.value(ctx.op(user).results[0]).uses[0].op;
                user = next;
            }
            if ctx.op(user).name != OpName::new("VPU", "Concat") || user == op {
                continue;
            }
            if ctx.op(user).operands.len() != operands.len()
                || *ctx.value_type(ctx.op(user).results[0]) != out_ty
            {
                continue;
            }
            if ctx.get_attr(user, "static_offsets").cloned() != orig_offsets {
                continue;
            }
            // concatsAreMatched (:224-247): per-slot type equality and
            // const splat-value equality
            let mut matched = true;
            for (i, orig_const) in &slots {
                let user_input = ctx.op(user).operands[*i];
                if ctx.value_type(user_input) != ctx.value_type(operands[*i]) {
                    matched = false;
                    break;
                }
                if let Some(orig_def) = orig_const {
                    match ctx.defining_op(user_input) {
                        Some(ud) if ctx.op(ud).name == OpName::new("const", "Declare") => {
                            let a = Self::const_splat_bytes(ctx, *orig_def);
                            let b = Self::const_splat_bytes(ctx, ud);
                            if a.is_none() || a != b {
                                matched = false;
                                break;
                            }
                        }
                        _ => {
                            matched = false;
                            break;
                        }
                    }
                }
            }
            if !matched {
                continue;
            }
            siblings.push(user);
        }
        if siblings.is_empty() {
            return Ok(false);
        }
        // :285-292 — replaceOp(concatOp, origOp.getOutput())
        let orig_v = ctx.op(op).results[0];
        for sib in siblings {
            let sib_v = ctx.op(sib).results[0];
            ctx.replace_all_uses_with(sib_v, orig_v);
            ctx.erase_op(sib);
        }
        Ok(true)
    }
}

/// The remaining two patterns' root guards — matching forms error
/// loudly (translated decline boundaries, no stand-ins):
/// - FuseMultipleConcatOpsAroundGatherDMA (:305-468) roots at a
///   Concat whose inputs (through consistent AffineReshapes) are
///   all-GatherDMA Concats;
/// - AbsorbConcatIntoForOpAroundGatherDMA (:470-540) roots at an
///   scf::ForOp loop — the substrate carries no scf dialect.
fn loud_other_pattern_roots(ctx: &IrContext, op: OpId) -> Result<(), PassError> {
    if ctx.op(op).name == OpName::new("VPU", "Concat") {
        let operands = ctx.op(op).operands.clone();
        let all_gatherdma_concat = |v: ValueId| -> bool {
            let mut cur = v;
            // through at most one AffineReshape (:383-395)
            if let Some(def) = ctx.defining_op(cur) {
                if ctx.op(def).name == OpName::new("VPU", "AffineReshape") {
                    cur = ctx.op(def).operands[0];
                }
            }
            match ctx.defining_op(cur) {
                Some(d) if ctx.op(d).name == OpName::new("VPU", "Concat") => {
                    ctx.op(d).operands.iter().all(|&i| {
                        ctx.defining_op(i)
                            .map(|g| ctx.op(g).name == OpName::new("VPU", "GatherDMA"))
                            .unwrap_or(false)
                    })
                }
                _ => false,
            }
        };
        if !operands.is_empty() && operands.iter().all(|&v| all_gatherdma_concat(v)) {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "FuseMultipleConcatOpsAroundGatherDMA's root (optimize_\
                     concat.cpp:377-433) — the Concat at {:?} over all-\
                     GatherDMA Concats — is not translated (no corpus \
                     firing form)",
                    ctx.op(op).loc
                ),
            });
        }
    }
    if ctx.op(op).name.dialect == "scf" {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "AbsorbConcatIntoForOpAroundGatherDMA's root (optimize_\
                 concat.cpp:470-540) — the scf op at {:?} — is not \
                 translated (the substrate carries no scf dialect)",
                ctx.op(op).loc
            ),
        });
    }
    Ok(())
}

/// `OptimizeConcatPass` (optimize_concat.cpp:702-742) — the greedy
/// pattern application over the function bodies (the substrate's
/// single-round walk + the local DCE tail, the walk_utils driver
/// class).
pub struct OptimizeConcatPass;

impl Pass for OptimizeConcatPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/optimize_concat.cpp:702-742"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            // the root guards first (the un-translated patterns' firing
            // forms are loud, not silent)
            for op in ctx.walk_block(body) {
                if ctx.op(op).block.is_none() {
                    continue;
                }
                loud_other_pattern_roots(ctx, op)?;
            }
            // the pattern set in registration order (:731-734 —
            // EliminateConcat, EliminateSameSiblingConcat, then the
            // two loud-guarded roots)
            let mut set = PatternSet::new();
            set.add(Box::new(EliminateConcat));
            set.add(Box::new(EliminateSameSiblingConcat));
            let mut rw = PatternRewriter::new(ctx);
            for op in rw.ctx.walk_block(body) {
                if rw.ctx.op(op).block.is_none() {
                    continue;
                }
                let name = rw.ctx.op(op).name.clone();
                for p in set.patterns() {
                    if p.root_op() != Some(name.clone()) {
                        continue;
                    }
                    p.match_and_rewrite(op, &mut rw).map_err(|e| PassError {
                        pass: PASS,
                        message: e,
                    })?;
                }
            }
            crate::vpux::passes::drivers::run_local_dce(rw.ctx, body);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, Attribute, InsertPos, OpBuilder};

    fn ty(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// one func body with a return anchor
    fn func_body(ctx: &mut IrContext) -> (crate::vpux::ir::BlockId, OpId) {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
        (body, ret)
    }

    fn add_use(ctx: &mut IrContext, op: OpId, user: OpId, slot: usize) {
        let v = ctx.op(op).results[0];
        let mut ops = ctx.op(user).operands.clone();
        while ops.len() <= slot {
            ops.push(v);
        }
        ops[slot] = v;
        ctx.op_mut(user).operands = ops;
        ctx.values[v.0 as usize].uses.push(crate::vpux::ir::Use {
            op: user,
            operand: slot,
        });
    }

    /// THE LM-HEAD FIRING FORM: Concat(t0, t1, t2) whose three users
    /// are Slices exactly covering the tiles — EliminateConcat
    /// rewrites the slices onto the tiles directly and the Concat
    /// dies (the mile-24 band tail).
    #[test]
    fn slice_covered_concat_is_eliminated() {
        let mut ctx = IrContext::default();
        let (body, ret) = func_body(&mut ctx);
        let t0 = ctx.add_block_arg(body, ty(vec![1, 8, 1, 1]));
        let t1 = ctx.add_block_arg(body, ty(vec![1, 8, 1, 1]));
        let t2 = ctx.add_block_arg(body, ty(vec![1, 4, 1, 1]));
        let concat = create_op_at(
            &mut ctx,
            OpName::new("VPU", "Concat"),
            vec![t0, t1, t2],
            vec![ty(vec![1, 20, 1, 1])],
            Some("Concat_test".into()),
            InsertPos::Before(ret),
        );
        ctx.set_attr(
            concat,
            "static_offsets",
            Attribute::IntArray(vec![0, 0, 0, 0, 0, 8, 0, 0, 0, 16, 0, 0]),
        );
        let concat_v = ctx.op(concat).results[0];
        let s0 = create_op_at(
            &mut ctx,
            OpName::new("VPU", "Slice"),
            vec![concat_v],
            vec![ty(vec![1, 8, 1, 1])],
            Some("S0".into()),
            InsertPos::Before(ret),
        );
        ctx.set_attr(s0, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
        ctx.set_attr(s0, "static_sizes", Attribute::IntArray(vec![1, 8, 1, 1]));
        let concat_v = ctx.op(concat).results[0];
        let s2 = create_op_at(
            &mut ctx,
            OpName::new("VPU", "Slice"),
            vec![concat_v],
            vec![ty(vec![1, 4, 1, 1])],
            Some("S2".into()),
            InsertPos::Before(ret),
        );
        ctx.set_attr(s2, "static_offsets", Attribute::IntArray(vec![0, 16, 0, 0]));
        ctx.set_attr(s2, "static_sizes", Attribute::IntArray(vec![1, 4, 1, 1]));
        // (the Concat->Slice operand uses are registered by
        // create_op_at itself; only the return's uses are wired here)
        for (s, slot) in [(s0, 0), (s2, 1)] {
            add_use(&mut ctx, s, ret, slot);
        }
        OptimizeConcatPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let mut concats = 0;
        let mut slices = 0;
        for op in ctx.walk_block(body) {
            match ctx.op(op).name.op.as_str() {
                "Concat" => concats += 1,
                "Slice" => slices += 1,
                _ => {}
            }
        }
        assert_eq!(concats, 0, "the covered Concat is eliminated");
        assert_eq!(slices, 2, "the covering Slices are rewritten, not removed");
        // the rewritten slices point at the tiles with shifted offsets
        for op in ctx.walk_block(body) {
            if ctx.op(op).name.op == "Slice" {
                let input = ctx.op(op).operands[0];
                let off = ctx.get_attr(op, "static_offsets").unwrap();
                let sizes = ctx.value_type(ctx.op(op).results[0]).shape.raw().to_vec();
                if sizes == vec![1, 4, 1, 1] {
                    assert!(ctx.value(input).ty.shape.raw() == [1, 4, 1, 1]);
                    assert_eq!(off.as_int_array().unwrap(), &[0, 0, 0, 0]);
                } else {
                    assert!(
                        ctx.value(input).ty.shape.raw() == [1, 8, 1, 1],
                        "the slice reads its tile directly"
                    );
                }
            }
        }
    }

    /// A slice SPANNING two concat inputs blocks the elimination (the
    /// isSubTensor walk finds no covering input) — the Concat stays.
    #[test]
    fn spanning_slice_declines() {
        let mut ctx = IrContext::default();
        let (body, ret) = func_body(&mut ctx);
        let t0 = ctx.add_block_arg(body, ty(vec![1, 8, 1, 1]));
        let t1 = ctx.add_block_arg(body, ty(vec![1, 8, 1, 1]));
        let concat = create_op_at(
            &mut ctx,
            OpName::new("VPU", "Concat"),
            vec![t0, t1],
            vec![ty(vec![1, 16, 1, 1])],
            Some("Concat_test".into()),
            InsertPos::Before(ret),
        );
        ctx.set_attr(
            concat,
            "static_offsets",
            Attribute::IntArray(vec![0, 0, 0, 0, 0, 8, 0, 0]),
        );
        let concat_v = ctx.op(concat).results[0];
        let s = create_op_at(
            &mut ctx,
            OpName::new("VPU", "Slice"),
            vec![concat_v],
            vec![ty(vec![1, 12, 1, 1])],
            Some("S".into()),
            InsertPos::Before(ret),
        );
        ctx.set_attr(s, "static_offsets", Attribute::IntArray(vec![0, 4, 0, 0]));
        ctx.set_attr(s, "static_sizes", Attribute::IntArray(vec![1, 12, 1, 1]));
        add_use(&mut ctx, s, ret, 0);
        OptimizeConcatPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let concats = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "Concat")
            .count();
        assert_eq!(concats, 1, "a spanning slice declines the elimination");
    }
}
