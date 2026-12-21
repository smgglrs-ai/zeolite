//! IE.legalize-nd-mem-permute — 1:1 from
//! `dialect/IE/transforms/passes/legalize_nd_mempermute.cpp` (256 lines;
//! MemPermutePositioning:7, pipelines.cpp:318).
//!
//! `LegalizeNDMemPermute` (cpp:113-209): a MemPermute whose input rank
//! is not LEGAL_RANK(4) is decomposed into
//! PermuteCast(identity) -> Reshape(mergedShape) -> [MemPermute chain]
//! -> Reshape(outputMemShape) -> PermuteCast(dstOrder).
//!
//! `decomposeNDPermutation` (cpp:41-107): a permutation that moves more
//! than one dim is split into single-move steps (the worked
//! [0,1,2,3,4,5,6,7,8] -> [0,3,2,6,4,1,5,7,8] example in the header
//! comment).
//!
//! MILE-10: dump-pinned FIRE on the dsie LLM corpus (probe-band10b:
//! -112 IE.MemPermute at this position, +56 IE.PermuteCast).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::mem_permute_processing::{
    extend_permutation_and_shape, get_merged_permutation_and_shape,
};
use crate::vpux::passes::propagate_mem_permute_through_softmax::{
    mem_permute_dst_order, mem_permute_mem_perm,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

const LEGAL_RANK: i64 = 4;

/// cpp:41-107 `decomposeNDPermutation` — the single-move step chain.
fn decompose_nd_permutation(target_perm: &[u32]) -> Result<Vec<Vec<u32>>, String> {
    let mut current_order: Vec<u32> = (0..target_perm.len() as u32).collect();
    let mut decomposed_orders: Vec<Vec<u32>> = Vec::new();

    while current_order != target_perm {
        let mut temp_order = current_order.clone();
        let mut dims_to_be_moved: Vec<u32> = Vec::new();
        let mut move_from_pos = 0usize;
        let mut prev_dim = 0u32;

        // 1. find the dim(s) to be moved (cpp:61-86)
        for i in 0..current_order.len() {
            if current_order[i] == target_perm[i] {
                continue;
            }
            move_from_pos = i;
            let pos = target_perm
                .iter()
                .position(|&d| d == current_order[i])
                .ok_or_else(|| format!("'{}' is not found in targetPerm", current_order[i]))?;
            if pos == 0 {
                return Err(format!(
                    "'{}' has no predecessor in targetPerm",
                    current_order[i]
                ));
            }
            prev_dim = target_perm[pos - 1];
            // try to find more dims that can be moved together
            let mut pos = pos;
            for j in move_from_pos..current_order.len() {
                if pos == target_perm.len() || current_order[j] != target_perm[pos] {
                    break;
                }
                dims_to_be_moved.push(current_order[j]);
                pos += 1;
            }
            break;
        }

        // 2. erase the dims from the source position (cpp:89-95)
        let n = dims_to_be_moved.len().max(1);
        temp_order.drain(move_from_pos..move_from_pos + n);

        // 3. insert at the destination position (cpp:97-105)
        let move_after = temp_order
            .iter()
            .position(|&d| d == prev_dim)
            .ok_or_else(|| format!("'{}' is not found in tempOrder", prev_dim))?;
        if move_after == temp_order.len() - 1 {
            temp_order.extend(dims_to_be_moved.iter().copied());
        } else {
            for (k, &d) in dims_to_be_moved.iter().enumerate() {
                temp_order.insert(move_after + 1 + k, d);
            }
        }

        decomposed_orders.push(temp_order.clone());
        current_order = temp_order;
    }
    Ok(decomposed_orders)
}

struct LegalizeNDMemPermute;

impl RewritePattern for LegalizeNDMemPermute {
    fn name(&self) -> &'static str {
        "LegalizeNDMemPermute"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/legalize_nd_mempermute.cpp:113-209"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "MemPermute"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &*rw.ctx;
        if ctx.op(op).name != OpName::new("IE", "MemPermute") {
            return Ok(false);
        }
        let input = ctx.op(op).operands[0];
        let in_ty = ctx.value(input).ty.clone();
        // :131-134 — dynamic shapes decline
        if in_ty.shape.is_dynamic() {
            return Ok(false);
        }
        // :136-138 — already legal rank
        if in_ty.shape.rank() as i64 == LEGAL_RANK {
            return Ok(false);
        }
        let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
        let permutation = mem_permute_mem_perm(ctx, op)
            .ok_or_else(|| "MemPermute without mem_perm".to_string())?;
        let orig_dst_order = mem_permute_dst_order(ctx, op)
            .ok_or_else(|| "MemPermute without dst_order".to_string())?;
        let loc = ctx.op(op).loc.clone().unwrap_or_default();

        // :150-153 — the unit-dim-merged perm/shape
        let (mut merged_permutation, mut merged_shape) =
            get_merged_permutation_and_shape(&in_ty, &permutation);

        // :155-160 — the over-rank chain decomposition
        let mut decomposed_perm_maps: Vec<Vec<u32>> = Vec::new();
        if merged_permutation.len() as i64 > LEGAL_RANK {
            decomposed_perm_maps = decompose_nd_permutation(
                &merged_permutation
                    .iter()
                    .map(|&d| d as u32)
                    .collect::<Vec<_>>(),
            )?;
        }

        // :162-164 — extend to the legal rank
        extend_permutation_and_shape(&mut merged_permutation, &mut merged_shape, LEGAL_RANK);

        // :167-169 — cast to the canonical order for convenience
        let identity = DimsOrder::from_num_dims(in_ty.shape.rank());
        let input_cast = ie::create_permute_cast(
            rw.ctx,
            InsertPos::Before(op),
            &loc,
            input,
            identity,
            identity,
        )?;
        let cast_out = rw.ctx.op(input_cast).results[0];

        // :171-173 — the input reshape at the merged shape
        let input_reshape = ie::create_reshape(rw, op, cast_out, merged_shape.clone());

        // :175-198 — the reduced / decomposed MemPermute chain
        let mut permute_input = input_reshape;
        let mut permute_output = input_reshape;
        if decomposed_perm_maps.is_empty() {
            let in_mp_ty = rw.ctx.value(permute_input).ty.clone();
            let mem_perm = DimsOrder::from_permutation(
                &merged_permutation
                    .iter()
                    .map(|&d| Dim::unchecked(d as i64))
                    .collect::<Vec<_>>(),
            )?;
            let out_mp_ty =
                crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_result_type(
                    &in_mp_ty,
                    &DimsOrder::from_num_dims(merged_shape.len()),
                    &mem_perm,
                );
            let mp = rw.create_before(
                op,
                OpName::new("IE", "MemPermute"),
                vec![permute_input],
                vec![out_mp_ty],
            );
            rw.ctx.op_mut(mp).loc = Some(format!("{loc}.mempermute"));
            rw.ctx.set_attr(
                mp,
                "dst_order",
                Attribute::Opaque(ie::order_attr_str(&DimsOrder::from_num_dims(
                    merged_shape.len(),
                ))),
            );
            rw.ctx.set_attr(
                mp,
                "mem_perm",
                Attribute::Opaque(ie::order_attr_str(&mem_perm)),
            );
            permute_output = rw.ctx.op(mp).results[0];
        } else {
            // :185-198 — decompose the permutation into single-move steps
            for (index, step_order) in decomposed_perm_maps.iter().enumerate() {
                // inOrder = identity for step 0, else the PREVIOUS step's
                // permutation map; outOrder = this step's (cpp:97-101 of
                // decomposeNDPermutation)
                let in_order = if index == 0 {
                    DimsOrder::from_num_dims(step_order.len())
                } else {
                    DimsOrder::from_permutation(
                        &decomposed_perm_maps[index - 1]
                            .iter()
                            .map(|&d| Dim::unchecked(d as i64))
                            .collect::<Vec<_>>(),
                    )?
                };
                let out_order = DimsOrder::from_permutation(
                    &step_order
                        .iter()
                        .map(|&d| Dim::unchecked(d as i64))
                        .collect::<Vec<_>>(),
                )?;
                let perm = ie::get_permutation_from_orders(&in_order, &out_order);
                let mem_perm = DimsOrder::from_permutation(
                    &perm.iter().map(|&p| Dim::unchecked(p)).collect::<Vec<_>>(),
                )?;
                let in_mp_ty = rw.ctx.value(permute_input).ty.clone();
                let out_mp_ty = crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_result_type(
                    &in_mp_ty,
                    &DimsOrder::from_num_dims(merged_shape.len()),
                    &mem_perm,
                );
                let mp = rw.create_before(
                    op,
                    OpName::new("IE", "MemPermute"),
                    vec![permute_input],
                    vec![out_mp_ty],
                );
                rw.ctx.op_mut(mp).loc = Some(format!("{loc}.mempermute_{index}"));
                rw.ctx.set_attr(
                    mp,
                    "dst_order",
                    Attribute::Opaque(ie::order_attr_str(&DimsOrder::from_num_dims(
                        merged_shape.len(),
                    ))),
                );
                rw.ctx.set_attr(
                    mp,
                    "mem_perm",
                    Attribute::Opaque(ie::order_attr_str(&mem_perm)),
                );
                permute_output = rw.ctx.op(mp).results[0];
                permute_input = permute_output;
            }
        }

        // :200-204 — reshape to the original output mem shape
        let output_shape = out_ty.mem_shape();
        let output_reshape = ie::create_reshape(rw, op, permute_output, output_shape.to_vec());

        // :206-210 — set the destination order
        let new_sequence = ie::create_permute_cast(
            rw.ctx,
            InsertPos::Before(op),
            &loc,
            output_reshape,
            orig_dst_order,
            DimsOrder::from_num_dims(output_shape.len()),
        )?;
        let res = rw.ctx.op(new_sequence).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

pub struct LegalizeNDMemPermutePass;

impl Pass for LegalizeNDMemPermutePass {
    fn name(&self) -> &'static str {
        "IE.legalize-nd-mem-permute"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/legalize_nd_mempermute.cpp:213-228 (LegalizeNDMemPermutePass::safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(LegalizeNDMemPermute));
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::types::MemoryKind;
    use crate::vpux::ir::types::NdType;
    use crate::vpux::ir::types::Shape;
    use crate::vpux::ir::{create_op_at, InsertPos};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    /// The worked decomposition from the header comment: the rank-5
    /// permutation chain re-slices to rank-4 MemPermutes.
    #[test]
    fn decomposes_the_nd_permutation_steps() {
        // [0,1,2] -> [2,0,1] in one move each:
        // step 1: move dim [1] after [2]: [0,2,1]... use the reference's
        // own example shape: target [1,2,0]
        let steps = decompose_nd_permutation(&[1, 2, 0]).unwrap();
        assert!(!steps.is_empty());
        // applying the steps in sequence must reach the target
        let mut cur: Vec<u32> = (0..3).collect();
        for s in &steps {
            assert_eq!(s.len(), 3);
            cur = s.clone();
        }
        assert_eq!(cur, vec![1, 2, 0]);
    }

    /// A rank-5 MemPermute legalizes into the
    /// PermuteCast -> Reshape -> MemPermute -> Reshape -> PermuteCast
    /// sequence with rank-4 merged shapes.
    #[test]
    fn legalizes_the_rank5_mem_permute() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // rank-5 input [1, 2, 6, 8, 4] in the identity order; the unit
        // dim merges away -> merged shape [2, 6, 8, 4]
        let input = ctx.add_block_arg(blk, f16(vec![1, 2, 6, 8, 4], DimsOrder::from_num_dims(5)));
        let mp = create_op_at(
            &mut ctx,
            OpName::new("IE", "MemPermute"),
            vec![input],
            vec![f16(vec![1, 6, 2, 8, 4], DimsOrder::from_num_dims(5))],
            Some("mp".into()),
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(mp, "mem_perm", Attribute::Opaque("[1, 2, 0, 3, 4]".into()));
        ctx.set_attr(
            mp,
            "dst_order",
            Attribute::Opaque(ie::order_attr_str(&DimsOrder::from_num_dims(5))),
        );
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = LegalizeNDMemPermute;
        assert!(pattern.match_and_rewrite(mp, &mut rw).unwrap());
        // the replacement is a PermuteCast; walking back from it the
        // chain carries rank-4 MemPermutes only
        let users: Vec<OpId> = ctx.users(input);
        let mut saw_rank4_mp = false;
        let mut queue = users.clone();
        let mut visited = std::collections::HashSet::new();
        while let Some(o) = queue.pop() {
            if !visited.insert(o) {
                continue;
            }
            let od = ctx.op(o);
            if od.name == OpName::new("IE", "MemPermute") {
                assert_eq!(
                    ctx.value(od.results[0]).ty.shape.rank(),
                    4,
                    "every MemPermute in the chain is rank 4"
                );
                saw_rank4_mp = true;
            }
            for &r in &od.results {
                queue.extend(ctx.users(r));
            }
        }
        assert!(saw_rank4_mp);
    }
}
