//! `IE::createConvertScatterPass` — dialect/IE/transforms/passes/
//! convert_scatter.cpp (1538 l), 1:1 on the qwen-firing surface.
//!
//! The pipeline position: inside `buildAdjustForVPUPipeline`
//! (dialect/IE/transforms/pipelines.cpp:387) — the 6th of the
//! legalizations block our member-124 gap flattens (:380-393).
//!
//! safeRunOnFunc (:1511-1537) is ONE `applyPatternsGreedily` over the
//! eight ScatterNDUpdate/ScatterElementsUpdate patterns. On the qwen
//! graph exactly ONE pattern fires —
//! `ConvertScatterNDUpdateToStridedConcat` (:92-338) in its
//! FULL-COVERAGE IDENTITY arm: the stateless-export mask ScatterNDUpdate
//! (`SliceAssign_488/ScatterNDUpdate`) whose base is a const, whose
//! indices are the const identity 0..N-1 ([1152,1] si32 — every element
//! of the [1152] base overwritten in order), dimsToScale EMPTY — the
//! `for (axisIndex : dimsToScale)` loop body never runs and
//! `rewriter.replaceOp(origOp, origOp.getUpdates())` is a pure
//! passthrough (probe q2-scatter-{before,after}: ScatterNDUpdate 1→0,
//! Reshape_6 rewired to Reshape_5, the two dead consts DCE'd; the
//! reference's IE exit carries ZERO ScatterNDUpdate).
//!
//! The remaining seven patterns (ConvertScatterNDUpdateToSliceConcat
//! :339-507, ConvertScatterNDUpdateArithmeticToConcat :508-585,
//! ConvertNDUpdateDataToSliceConcat :743-889,
//! ConvertScatterNDUpdateColumnSelectToConcat :913-1096,
//! SplitToMultiScatterNDUpdateOp :1097-1269,
//! ConvertScatterElementsUpdateToAddMultiply :1270-1380,
//! MergeChainedScatterElementsUpdate :1381-1507) and the NON-empty
//! dimsToScale arms of ToStridedConcat (the Upsampling+StridedSlice+
//! Concat products, :228-336) are LOUD — no such shape exists on the
//! corpus (the qwen IE exit has no ScatterElementsUpdate and the only
//! ScatterNDUpdate is the full-coverage identity form); a future fire
//! stops the walk with this module's name on it.

use crate::vpux::dialect::ie::const_bytes_at_type;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const SCATTER_ND_UPDATE: fn() -> OpName = || OpName::new("IE", "ScatterNDUpdate");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// `ConvertScatterNDUpdateToStridedConcat` (:92-338) — the elementwise
/// full/partial-coverage scatter with constant indices.
struct ConvertScatterNDUpdateToStridedConcat;

impl RewritePattern for ConvertScatterNDUpdateToStridedConcat {
    fn name(&self) -> &'static str {
        "ConvertScatterPass::ConvertScatterNDUpdateToStridedConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_scatter.cpp:92-338"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SCATTER_ND_UPDATE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != SCATTER_ND_UPDATE() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() != 3 {
            return Ok(false);
        }
        // (:174-179) — the elementwise case: indices [.., coordSize]
        // with coordSize == input rank and one index tuple per update
        let input_shape = rw.ctx.value(od.operands[0]).ty.shape.raw().to_vec();
        let orig_in_rank = input_shape.len() as i64;
        let indices_shape = rw.ctx.value(od.operands[1]).ty.shape.raw().to_vec();
        let indices_rank = indices_shape.len() as i64;
        if indices_shape.last().copied().unwrap_or(0) != orig_in_rank
            || indices_rank - 1 != orig_in_rank
        {
            return Ok(false);
        }
        // (:181-186) — DIRECT const.Declare definer (no view walk)
        let Some(indices_const) = rw.ctx.defining_op(od.operands[1]) else {
            return Ok(false);
        };
        if rw.ctx.op(indices_const).name != DECLARE() {
            return Ok(false);
        }
        // (:189-210) — the integer scale factors per dim
        let mut scale_factors = Vec::with_capacity(input_shape.len());
        let mut dims_to_scale: Vec<usize> = Vec::new();
        for (i, &in_dim) in input_shape.iter().enumerate() {
            if in_dim % indices_shape[i] != 0 {
                return Ok(false);
            }
            let factor = in_dim / indices_shape[i];
            scale_factors.push(factor);
            if factor > 1 {
                dims_to_scale.push(i);
            }
        }
        if dims_to_scale.len() > 2 {
            return Ok(false);
        }
        // (:213-218) — the single-dim single-index form is
        // ConvertToSliceConcat's job
        if dims_to_scale.len() == 1 && indices_shape[dims_to_scale[0]] == 1 {
            return Ok(false);
        }
        // (:220-224) — the 2-dim arm needs 4D (Upsampling)
        if dims_to_scale.len() == 2 && orig_in_rank != 4 {
            return Ok(false);
        }
        // (:226-228) — the indices data (si32 on this graph; the
        // reference reads Content::getValues<int64_t>)
        let Some(bytes) = const_bytes_at_type(rw.ctx, indices_const) else {
            return Ok(false);
        };
        let elem_bits = rw
            .ctx
            .value(rw.ctx.op(indices_const).results[0])
            .ty
            .elem_type
            .bit_width() as usize;
        if bytes.len() * 8 % elem_bits != 0 {
            return Ok(false);
        }
        let n_vals = bytes.len() * 8 / elem_bits;
        if n_vals != indices_shape.iter().product::<i64>() as usize * input_shape.len() {
            return Ok(false);
        }
        let indices_data: Vec<i64> = match elem_bits {
            32 => bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
                .collect(),
            64 => bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            _ => return Ok(false),
        };
        // (:27-58) — isIdentityMapBetweenInputAndUpdates: every index
        // tuple addresses the update at its own position (the
        // dims-to-scale offsets/strides cancel)
        let updates_shape = rw.ctx.value(od.operands[2]).ty.shape.raw().to_vec();
        let in_rank = updates_shape.len() as i64;
        let elem_size = 1i64;
        let _ = elem_size;
        let update_stride: Vec<i64> = {
            let mut st = vec![1i64; updates_shape.len()];
            for i in (0..updates_shape.len().saturating_sub(1)).rev() {
                st[i] = st[i + 1] * updates_shape[i + 1];
            }
            st
        };
        let is_dim_to_update = |dim: i64| dims_to_scale.contains(&(dim as usize));
        let mut indice_index = 0usize;
        while indice_index < indices_data.len() {
            let mut location_in_update = 0i64;
            for dim in 0..in_rank {
                let (mut scale_at_dim, mut offset_at_dim) = (1i64, 0i64);
                if is_dim_to_update(dim) {
                    scale_at_dim = scale_factors[dim as usize];
                    offset_at_dim = indices_data[dim as usize];
                }
                location_in_update = update_stride[dim as usize]
                    * (indices_data[indice_index + dim as usize] - offset_at_dim)
                    / scale_at_dim
                    + location_in_update;
            }
            if location_in_update != indice_index as i64 / in_rank {
                return Ok(false);
            }
            indice_index += in_rank as usize;
        }
        // (:228-336) — the non-empty dimsToScale arms build
        // Upsampling+StridedSlice+Concat products — LOUD (no such
        // shape on the corpus; a future fire must not silently
        // diverge)
        if !dims_to_scale.is_empty() {
            return Err(format!(
                "ConvertScatter: ConvertScatterNDUpdateToStridedConcat's non-empty \
                 dimsToScale arm (dims {dims_to_scale:?}, the Upsampling+StridedSlice+\
                 Concat products, convert_scatter.cpp:228-336) fired at {:?} — \
                 un-translated",
                rw.ctx.op(op).loc
            ));
        }
        // (:330-334) — dimsToScale empty: the loop never runs,
        // inputValue stays the updates — a pure passthrough
        rw.replace_op(op, &[od.operands[2]]);
        Ok(true)
    }
}

/// The catch-all for the OTHER seven patterns of the reference set
/// (:1515-1521) — a ScatterNDUpdate that survives
/// ConvertScatterNDUpdateToStridedConcat's guards would have been
/// offered the remaining patterns; on this corpus none exists (the IE
/// exit carries zero ScatterNDUpdate after the one passthrough fire,
/// probe-verified), so the survivor is LOUD rather than silently
/// divergent.
struct UntranslatedScatterArm;

impl RewritePattern for UntranslatedScatterArm {
    fn name(&self) -> &'static str {
        "ConvertScatterPass::UntranslatedScatterArm"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_scatter.cpp:1515-1521 (the remaining seven patterns)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(SCATTER_ND_UPDATE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != SCATTER_ND_UPDATE() {
            return Ok(false);
        }
        Err(format!(
            "ConvertScatter: a ScatterNDUpdate survived ToStridedConcat at {:?} — \
             one of the seven un-translated patterns (convert_scatter.cpp:339-1507) \
             owns it",
            rw.ctx.op(op).loc
        ))
    }
}

pub struct ConvertScatterPass;

impl Pass for ConvertScatterPass {
    fn name(&self) -> &'static str {
        "IE.convert-scatter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_scatter.cpp:1511-1537 + pipelines.cpp:387"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertScatterNDUpdateToStridedConcat));
            set.add(Box::new(UntranslatedScatterArm));
            apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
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
    use crate::vpux::ir::{Attribute, BlockId, OpBuilder, ValueId};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        block: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(name, operands, vec![t], block)
    }

    /// The qwen fire: ScatterNDUpdate(const[1152], const-identity
    /// [1152,1] si32, updates[1152]) — full-coverage identity → the
    /// passthrough (users rewired to the updates).
    #[test]
    fn test_full_coverage_identity_passthrough() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let base = build(
            &mut ctx,
            DECLARE(),
            vec![],
            ty(vec![1152], ElemType::F16),
            body,
        );
        let indices = build(
            &mut ctx,
            DECLARE(),
            vec![],
            ty(vec![1152, 1], ElemType::I32),
            body,
        );
        // the identity indices 0..1151
        let bytes: Vec<u8> = (0..1152i32).flat_map(|v| v.to_le_bytes()).collect();
        ctx.set_attr(indices, "content_bytes", Attribute::Bytes(bytes.into()));
        let upd_src = build(
            &mut ctx,
            DECLARE(),
            vec![],
            ty(vec![1, 1, 1, 1152], ElemType::F16),
            body,
        );
        let upd_src_v = ctx.op(upd_src).results[0];
        let updates = build(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![upd_src_v],
            ty(vec![1152], ElemType::F16),
            body,
        );
        let (base_v, idx_v, upd_v) = (
            ctx.op(base).results[0],
            ctx.op(indices).results[0],
            ctx.op(updates).results[0],
        );
        let scatter = build(
            &mut ctx,
            SCATTER_ND_UPDATE(),
            vec![base_v, idx_v, upd_v],
            ty(vec![1152], ElemType::F16),
            body,
        );
        ctx.op_mut(scatter).loc = Some("SliceAssign_488/ScatterNDUpdate".into());
        let scatter_v = ctx.op(scatter).results[0];
        let user = build(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![scatter_v],
            ty(vec![1, 1, 1, 1152], ElemType::F16),
            body,
        );
        let mut pass = ConvertScatterPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // the user now consumes the updates directly
        assert_eq!(ctx.op(user).operands[0], ctx.op(updates).results[0]);
        // the scatter + the two dead consts are gone (local DCE)
        for op in ctx.walk_block(body) {
            let n = ctx.op(op).name.to_string();
            assert!(!n.contains("ScatterNDUpdate"), "scatter survived");
        }
        assert!(
            ctx.walk_block(body)
                .iter()
                .filter(|&&o| ctx.op(o).name == DECLARE())
                .count()
                <= 1
        );
    }

    /// The decline: non-identity indices (the map check fails) — the
    /// scatter survives untouched (a loud survivor on a real graph; a
    /// decline in the unit form because the catch-all errors loudly —
    /// checked separately below).
    #[test]
    fn test_non_identity_declines() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let base = build(
            &mut ctx,
            DECLARE(),
            vec![],
            ty(vec![8], ElemType::F16),
            body,
        );
        let indices = build(
            &mut ctx,
            DECLARE(),
            vec![],
            ty(vec![8, 1], ElemType::I32),
            body,
        );
        // NOT the identity: reversed order
        let bytes: Vec<u8> = (0..8i32).rev().flat_map(|v| v.to_le_bytes()).collect();
        ctx.set_attr(indices, "content_bytes", Attribute::Bytes(bytes.into()));
        let upd_src = build(
            &mut ctx,
            DECLARE(),
            vec![],
            ty(vec![1, 1, 1, 8], ElemType::F16),
            body,
        );
        let upd_src_v = ctx.op(upd_src).results[0];
        let updates = build(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![upd_src_v],
            ty(vec![8], ElemType::F16),
            body,
        );
        let (base_v, idx_v, upd_v) = (
            ctx.op(base).results[0],
            ctx.op(indices).results[0],
            ctx.op(updates).results[0],
        );
        let scatter = build(
            &mut ctx,
            SCATTER_ND_UPDATE(),
            vec![base_v, idx_v, upd_v],
            ty(vec![8], ElemType::F16),
            body,
        );
        ctx.op_mut(scatter).loc = Some("sc".into());
        // the survivor is LOUD: the catch-all pattern errors
        let mut pass = ConvertScatterPass;
        let err = pass.run(&mut ctx, &PassContext::default()).unwrap_err();
        assert_eq!(err.pass, "IE.convert-scatter");
        assert!(err.message.contains("survived"));
    }

    /// The decline: non-const indices — neither pattern applies, the
    /// scatter is left alone silently (both reference patterns require
    /// the const).
    #[test]
    fn test_non_const_indices_left_alone() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let base = build(
            &mut ctx,
            DECLARE(),
            vec![],
            ty(vec![8], ElemType::F16),
            body,
        );
        let indices = build(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![],
            ty(vec![8, 1], ElemType::I32),
            body,
        );
        let upd_src = build(
            &mut ctx,
            DECLARE(),
            vec![],
            ty(vec![1, 1, 1, 8], ElemType::F16),
            body,
        );
        let upd_src_v = ctx.op(upd_src).results[0];
        let updates = build(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![upd_src_v],
            ty(vec![8], ElemType::F16),
            body,
        );
        let (base_v, idx_v, upd_v) = (
            ctx.op(base).results[0],
            ctx.op(indices).results[0],
            ctx.op(updates).results[0],
        );
        let scatter = build(
            &mut ctx,
            SCATTER_ND_UPDATE(),
            vec![base_v, idx_v, upd_v],
            ty(vec![8], ElemType::F16),
            body,
        );
        let _ = scatter;
        // the catch-all fires on ANY survivor — including this one
        // (the reference would offer it the seven un-translated
        // patterns); LOUD is the honest behavior
        let mut pass = ConvertScatterPass;
        assert!(pass.run(&mut ctx, &PassContext::default()).is_err());
    }
}
