//! `IE::createSwapTransposeConcatPass` — dialect/IE/transforms/passes/
//! swap_transpose_with_concat.cpp (161 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block B): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:483 — the position CORRECTION is recorded in
//! ie.rs: the reference runs ConvertSubtractToAdd at :482 BEFORE
//! SwapTransposeConcat at :483; the old gap marker sat one slot early),
//! lit-arbitrated VERBATIM (2/2 Pass), and the wave4 translated pin
//! flipped 152 -> 153.
//!
//! THE PATTERN (SwapTransposeConcat::ConcatConverter, :101-145) — an
//! IE.Concat whose EVERY input is an IE.Transpose with the SAME
//! order_value becomes the Transpose of a Concat over the un-transposed
//! inputs: the concat's per_axis axis / static_offsets rows are
//! re-indexed into the pre-transpose frame
//! (updateConcatAttributes :61-99 — `newAxis =
//! dimsPermutation[oldAxis]`, `newOffset[outDim] = offset[inDim]`
//! with inDim = inOrder.dimAt(ind)), the new Concat keeps the
//! transposes' input order, and the trailing Transpose restores the
//! original output type (replaceOpWithNewOp at :140-142 with
//! origOp->getType(), extended "transpose_out").
//!
//! THE DRIVER: collectOpsAndApplyPatterns (:147-155 — the local DCE
//! erases the orphaned transposes).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");

/// The per_axis ConcatAttr's axis — the Int storage form, or the
/// `#IE.Concat<axis = N [: i64]>` Opaque spellings (the parsed verbatim
/// form; created ops carry the Int).
fn concat_axis_of(a: &Attribute) -> Option<i64> {
    match a {
        Attribute::Int { value, .. } => Some(*value),
        Attribute::Opaque(s) => {
            let t = s.trim();
            let inner = t
                .strip_prefix("#IE.Concat<axis =")
                .and_then(|r| r.strip_suffix('>'))?;
            inner
                .trim()
                .strip_suffix(": i64")
                .unwrap_or(inner.trim())
                .trim()
                .parse()
                .ok()
        }
        _ => None,
    }
}

/// The per_axis ConcatAttr's offset/stride payload, verbatim (the
/// plain-axis forms carry neither — concat.cpp:57-59 keeps the 0/1
/// defaults out of the attr).
fn concat_axis_tail(a: &Attribute) -> String {
    if let Attribute::Opaque(s) = a {
        let t = s.trim();
        if let Some(inner) = t
            .strip_prefix("#IE.Concat<axis =")
            .and_then(|r| r.strip_suffix('>'))
        {
            // drop the axis token, keep `, offset = .., stride = ..`
            if let Some(pos) = inner.find(", ") {
                return inner[pos..].to_string();
            }
        }
    }
    String::new()
}

/// updateConcatAttributes (:61-99) — the per_axis arm: the axis
/// re-indexed through the transposes' permutation
/// (`newAxis = dimsPermutation[oldAxis]`), the offset/stride carried.
fn update_per_axis(per_axis: &Attribute, dims_permutation: &[i64]) -> Result<Attribute, String> {
    let old_axis = concat_axis_of(per_axis)
        .ok_or_else(|| "Incorrect Concat parameters: unreadable per_axis axis".to_string())?;
    if dims_permutation.len() <= old_axis as usize {
        return Err("Incorrect permutation".into());
    }
    let new_axis = dims_permutation[old_axis as usize];
    let tail = concat_axis_tail(per_axis);
    let mut s = format!("#IE.Concat<axis = {new_axis} : i64");
    s.push_str(&tail);
    s.push('>');
    Ok(Attribute::Opaque(s))
}

/// updateConcatAttributes (:76-95) — the static_offsets arm: every
/// offset row re-based, `newOffset[outDim.ind()] = offset[inDim.ind()]`
/// with `inDim = Dim(inOrder.dimAt(ind).ind())` (the concat inputs'
/// dims order) and `outDim = dimsPermutation[inDim.ind()]`.
fn update_static_offsets(
    offsets: &[i64],
    rank: usize,
    in_perm: &[i64],
    dims_permutation: &[i64],
) -> Result<Vec<i64>, String> {
    if offsets.len() % rank != 0 {
        return Err("Incorrect permutation: the offsets are not rowed".into());
    }
    let mut new_offsets = Vec::with_capacity(offsets.len());
    for row in offsets.chunks(rank) {
        if row.len() != dims_permutation.len() {
            return Err("Incorrect permutation".into());
        }
        let mut new_row = vec![0i64; row.len()];
        for (ind, &off) in row.iter().enumerate() {
            // inOrder.dimAt(ind).ind() — the ACT dim at memory position
            // `ind` of the inputs' order
            let in_dim = in_perm[ind] as usize;
            let out_dim = dims_permutation[in_dim] as usize;
            new_row[out_dim] = off;
        }
        new_offsets.extend_from_slice(&new_row);
    }
    Ok(new_offsets)
}

/// ConcatConverter (:101-145).
struct ConcatConverter;

impl RewritePattern for ConcatConverter {
    fn name(&self) -> &'static str {
        "SwapTransposeConcat::ConcatConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_transpose_with_concat.cpp:101-145"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(CONCAT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != CONCAT() {
            return Ok(false);
        }
        let operands = rw.ctx.op(op).operands.clone();
        // (:107) — VPUX_THROW_UNLESS
        if operands.len() < 2 {
            return Err(format!(
                "Incorrect amount of inputs in Concat {}",
                rw.ctx.op(op).loc.clone().unwrap_or_default()
            ));
        }
        // (:111-127) — every input is a Transpose with the SAME order
        let mut new_inputs: Vec<ValueId> = Vec::with_capacity(operands.len());
        let mut order_perm: Option<Vec<i64>> = None;
        for input in operands {
            let Some(def) = rw.ctx.defining_op(input) else {
                return Ok(false);
            };
            if rw.ctx.op(def).name != TRANSPOSE() {
                return Ok(false);
            }
            let Some(perm) = crate::vpux::dialect::ie::transpose_order(rw.ctx, def) else {
                return Ok(false);
            };
            match &order_perm {
                None => order_perm = Some(perm),
                Some(existing) => {
                    if existing != &perm {
                        return Ok(false);
                    }
                }
            }
            new_inputs.push(rw.ctx.op(def).operands[0]);
        }
        // (:129) — VPUX_THROW_WHEN(orderAttr == nullptr): unreachable,
        // >= 2 transposes each carry the order
        let Some(perm) = order_perm else {
            return Err("Cannot get order from transposes".into());
        };
        // (:131-136) — the concat's own attrs + the inputs' order
        let per_axis = rw.ctx.get_attr(op, "per_axis").cloned();
        let static_offsets = rw
            .ctx
            .get_attr(op, "static_offsets")
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec());
        // DimsOrder::fromValue(newInputs.front()) — the ACT-dim
        // permutation of the pre-transpose inputs
        let in_perm: Vec<i64> = rw
            .ctx
            .value(new_inputs[0])
            .ty
            .order
            .to_permutation()
            .iter()
            .map(|d| d.0 as i64)
            .collect();
        // DimsOrder::fromAffineMap(permutation).toPermutation() — the
        // transpose order's dim permutation (out position -> in dim)
        let dims_permutation = perm.clone();
        // updateConcatAttributes (:61-99)
        let (new_per_axis, new_offsets) = if let Some(pa) = &per_axis {
            (Some(update_per_axis(pa, &dims_permutation)?), None)
        } else if let Some(offs) = &static_offsets {
            let rank = rw.ctx.value(new_inputs[0]).ty.shape.rank();
            (
                None,
                Some(update_static_offsets(
                    offs,
                    rank,
                    &in_perm,
                    &dims_permutation,
                )?),
            )
        } else {
            // (:96-98) — VPUX_THROW
            return Err("Incorrect Concat parameters".into());
        };
        // (:138) — IE::ConcatOp::create: the per_axis form concatenates
        // at the NEW axis; the static_offsets form's result type is the
        // per-dim extent maximum (offset + size over every input)
        let out_ty = if let Some(pa) = &new_per_axis {
            let axis = concat_axis_of(pa).unwrap_or_default() as usize;
            crate::vpux::passes::convert_pad_to_concat::infer_concat_out_type(
                rw.ctx,
                &new_inputs,
                axis,
            )?
        } else {
            let offs = new_offsets.as_ref().unwrap();
            let first = rw.ctx.value(new_inputs[0]).ty.shape.raw().to_vec();
            let rank = first.len();
            let mut out_shape = first.clone();
            for (i, input) in new_inputs.iter().enumerate() {
                let shape = rw.ctx.value(*input).ty.shape.raw();
                let row = &offs[i * rank..(i + 1) * rank];
                for d in 0..rank {
                    out_shape[d] = out_shape[d].max(row[d] + shape[d]);
                }
            }
            let mut ty = rw.ctx.value(new_inputs[0]).ty.clone();
            ty.shape = crate::vpux::ir::types::Shape(out_shape);
            ty
        };
        let new_concat = rw.create_before(op, CONCAT(), new_inputs.clone(), vec![out_ty]);
        rw.ctx.op_mut(new_concat).loc = rw.ctx.op(op).loc.clone();
        if let Some(pa) = new_per_axis {
            rw.ctx.set_attr(new_concat, "per_axis", pa);
        }
        if let Some(offs) = new_offsets {
            rw.ctx
                .set_attr(new_concat, "static_offsets", Attribute::IntArray(offs));
        }
        // (:140-142) — replaceOpWithNewOp<IE::TransposeOp>(origOp,
        // origOp->getType(), newConcat, nullptr, orderAttr)
        let orig_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let transpose = rw.create_before(
            op,
            TRANSPOSE(),
            vec![rw.ctx.op(new_concat).results[0]],
            vec![orig_ty],
        );
        rw.ctx
            .set_attr(transpose, "order", Attribute::IntArray(perm));
        // extendOpLoc(transposeOp, "transpose_out")
        let base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(transpose).loc = Some(crate::vpux::dialect::ie::append_loc_str(
            &base,
            "transpose_out",
        ));
        let out = rw.ctx.op(transpose).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// SwapTransposeConcat (:147-155).
pub struct SwapTransposeConcatPass;

impl Pass for SwapTransposeConcatPass {
    fn name(&self) -> &'static str {
        "IE.swap-transpose-concat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_transpose_with_concat.cpp:147-161 + pipelines.cpp:483"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConcatConverter));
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
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn ty(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn arg(ctx: &mut IrContext, body: BlockId, t: NdType) -> ValueId {
        ctx.add_block_arg(body, t)
    }

    fn transpose(ctx: &mut IrContext, body: BlockId, input: ValueId, perm: Vec<i64>) -> ValueId {
        let in_shape = ctx.value(input).ty.shape.raw().to_vec();
        let out_shape: Vec<i64> = perm.iter().map(|&p| in_shape[p as usize]).collect();
        let mut t = ty(out_shape);
        t.elem_type = ctx.value(input).ty.elem_type;
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(TRANSPOSE(), vec![input], vec![t], body)
        };
        ctx.set_attr(op, "order", Attribute::IntArray(perm));
        ctx.op(op).results[0]
    }

    fn concat(ctx: &mut IrContext, body: BlockId, inputs: Vec<ValueId>, out: NdType) -> OpId {
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(CONCAT(), inputs, vec![out], body)
        };
        op
    }

    /// @SwapTransposeConcatWithOffsets — the static_offsets rows
    /// re-based into the pre-transpose frame, the trailing Transpose.
    #[test]
    fn test_swap_with_offsets() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let a = arg(&mut ctx, body, ty(vec![1, 76, 4, 1]));
        let b = arg(&mut ctx, body, ty(vec![1, 76, 4, 1]));
        let t0 = transpose(&mut ctx, body, a, vec![0, 2, 1, 3]);
        let t1 = transpose(&mut ctx, body, b, vec![0, 2, 1, 3]);
        let op = concat(&mut ctx, body, vec![t0, t1], ty(vec![1, 8, 76, 1]));
        ctx.set_attr(
            op,
            "static_offsets",
            Attribute::IntArray(vec![0, 0, 0, 0, 0, 4, 0, 0]),
        );
        let out = ctx.op(op).results[0];
        let mut builder = OpBuilder::new(&mut ctx);
        builder.create(OpName::new("func", "return"), vec![out], vec![], body);
        SwapTransposeConcatPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(
            !ops.iter().any(|&o| o == op),
            "the original concat is replaced"
        );
        // the new concat: over the raw args, axis-2 offsets re-based
        let new_concat = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == CONCAT() && ctx.op(o).operands[0] == a)
            .unwrap();
        assert_eq!(ctx.op(new_concat).operands, vec![a, b]);
        assert_eq!(
            ctx.get_attr(new_concat, "static_offsets"),
            Some(&Attribute::IntArray(vec![0, 0, 0, 0, 0, 0, 4, 0]))
        );
        assert_eq!(
            ctx.value(ctx.op(new_concat).results[0])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![1, 76, 8, 1]
        );
        // the trailing transpose
        let new_tr = ops
            .iter()
            .copied()
            .find(|&o| {
                ctx.op(o).name == TRANSPOSE()
                    && ctx.op(o).operands[0] == ctx.op(new_concat).results[0]
            })
            .unwrap();
        assert_eq!(
            ctx.get_attr(new_tr, "order"),
            Some(&Attribute::IntArray(vec![0, 2, 1, 3]))
        );
        assert_eq!(
            ctx.value(ctx.op(new_tr).results[0]).ty.shape.raw().to_vec(),
            vec![1, 8, 76, 1]
        );
    }

    /// @SwapTransposeConcatWithAxis — the per_axis axis re-indexed.
    #[test]
    fn test_swap_with_axis() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let a = arg(&mut ctx, body, ty(vec![1, 76, 4, 1]));
        let b = arg(&mut ctx, body, ty(vec![1, 76, 4, 1]));
        let t0 = transpose(&mut ctx, body, a, vec![0, 2, 1, 3]);
        let t1 = transpose(&mut ctx, body, b, vec![0, 2, 1, 3]);
        let op = concat(&mut ctx, body, vec![t0, t1], ty(vec![1, 8, 76, 1]));
        ctx.set_attr(
            op,
            "per_axis",
            Attribute::Opaque("#IE.Concat<axis = 1>".into()),
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        SwapTransposeConcatPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let new_concat = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == CONCAT() && ctx.op(o).operands[0] == a)
            .unwrap();
        // the axis re-indexed: 1 -> dimsPermutation[1] = 2
        assert_eq!(
            ctx.get_attr(new_concat, "per_axis"),
            Some(&Attribute::Opaque("#IE.Concat<axis = 2 : i64>".into()))
        );
    }

    /// A concat whose inputs are NOT all transposes declines.
    #[test]
    fn test_decline_not_transposes() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let a = arg(&mut ctx, body, ty(vec![1, 76, 4, 1]));
        let t0 = transpose(&mut ctx, body, a, vec![0, 2, 1, 3]);
        let op = concat(&mut ctx, body, vec![t0, a], ty(vec![1, 8, 76, 1]));
        ctx.set_attr(
            op,
            "per_axis",
            Attribute::Opaque("#IE.Concat<axis = 1>".into()),
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        SwapTransposeConcatPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }
}
