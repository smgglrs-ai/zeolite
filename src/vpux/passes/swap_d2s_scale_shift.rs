//! `IE::createSwapD2SAndScaleShiftPass` — dialect/IE/transforms/
//! passes/swap_d2s_scale_shift.cpp (124 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block A): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:505, right after the gated
//! IE.convert-d2s-to-transposed-conv member whose product the
//! reference's own NOTE declares this pass depends on), lit-arbitrated
//! VERBATIM (1/1 Pass), and the wave4 translated pin flipped
//! 148 -> 149. The pass id is the td name
//! (`SwapD2SAndScaleShift` — passes.td:6018); the old gap marker's
//! "IE.swap-d2s-scale-shift" spelling is retired with the flip.
//!
//! THE PATTERN (SwapDepth2SpaceAndScaleShift, :29-87) — a single-use
//! DepthToSpace whose sole consumer is a ScaleShift with
//! null-or-splat-const weights/biases swaps the two:
//!
//! ```text
//! in --> DepthToSpace --> ScaleShift(w, b) --> out
//! in --> ScaleShift(bcast(w), bcast(b)) --> DepthToSpace --> out
//! ```
//!
//! The broadcast re-shapes each ScaleShift param to the PRE-D2S
//! channel count ([1, C_in, 1, 1] — the D2S output's channel dim is
//! C_in / block_size^2, so the post-D2S param shape would be wrong on
//! the pre-D2S tensor without it). `IE::createBroadcast`
//! (broadcast_utils.cpp:48-57) runs createOrFold<IE::BroadcastOp>:
//! a CONST input folds into its ContentAttr (BroadcastOp::fold,
//! IE/IR/ops/broadcast.cpp:70-118 — the NUMPY-bidirectional axes, the
//! rank-adjusting reshape, then `broadcast(Dim(i), out[i])` per
//! expanded dim); the follow-up `createOrFold<IE::ReshapeOp>` at the
//! SAME shape is ReshapeOp::fold's identity arm (reshape.cpp:123-126)
//! and vanishes. The substrate's const-arm clone carries the base
//! window + the composed transform chain (the parse-side
//! parsed-const convention — `lit_base_bytes`/`lit_base_type` +
//! `lit_transforms`), so the CHECKed product prints
//! `dense<5.000000e-01> : tensor<1x1x1x1xf32>, [#const.CastElemType
//! <f16>, #const.Broadcast<1 : i64, 3 : i64>, #const.Broadcast<
//! 1 : i64, 48 : i64>]`.
//!
//! The replace: `replaceOpWithNewOp<IE::DepthToSpaceOp>(scaleShift,
//! d2sOp.getType(), newScaleShift.getOutput(), ...)` — the SCALESHIFT
//! is replaced (the old D2S's output loses its user and the driver's
//! local DCE erases it).
//!
//! The driver: collectOpsAndApplyPatterns (walk_utils.cpp:65-68) —
//! the substrate's drivers::collect_ops_and_apply_patterns.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::Shape;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DEPTH_TO_SPACE: fn() -> OpName = || OpName::new("IE", "DepthToSpace");

/// VPU::isNullOrConstWithSingleValue (VPU/utils/const_utils.cpp:485-497)
/// — null, or a const.Declare whose ContentAttr is splat. The
/// reference folds the ContentAttr before isSplat; on the substrate
/// the BASE window decides (every const transform — CastElemType,
/// Broadcast, Rescale, ... — maps a splat to a splat, so all-equal
/// base windows ARE the folded isSplat). The symbolic-splat parse
/// form (`lit_splat_count`) is a splat by construction.
fn is_null_or_const_with_single_value(ctx: &IrContext, value: Option<ValueId>) -> bool {
    let Some(value) = value else {
        return true;
    };
    let Some(def) = ctx.defining_op(value) else {
        return false;
    };
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return false;
    }
    if matches!(ctx.get_attr(def, "lit_splat_count"), Some(_)) {
        return true;
    }
    // the base window: the print metadata first, else the content
    let (bytes, elem): (std::sync::Arc<[u8]>, crate::vpux::ir::types::ElemType) = {
        let window_of = |a: &Attribute| -> Option<(std::sync::Arc<[u8]>, usize, usize)> {
            match a {
                Attribute::Bytes(b) => Some((b.clone(), 0, b.len())),
                Attribute::Window { base, start, len } => Some((base.clone(), *start, *len)),
                _ => None,
            }
        };
        match ctx.get_attr(def, "lit_base_type").and_then(|a| match a {
            Attribute::Opaque(s) => crate::vpux::lit::mlir::parse_type(s)
                .ok()
                .map(|t| t.elem_type),
            _ => None,
        }) {
            Some(elem) => {
                let bytes = ctx
                    .get_attr(def, "lit_base_bytes")
                    .and_then(window_of)
                    .or_else(|| ctx.get_attr(def, "content_bytes").and_then(window_of));
                match bytes {
                    Some(b) => (b.0, elem),
                    None => return false,
                }
            }
            None => {
                // no transform metadata: the content IS the window at
                // the result type
                let elem = ctx.value(value).ty.elem_type;
                match ctx
                    .get_attr(def, "content_bytes")
                    .and_then(window_of)
                    .or_else(|| ctx.get_attr(def, "content").and_then(window_of))
                {
                    Some(b) => (b.0, elem),
                    None => return false,
                }
            }
        }
    };
    let len = bytes.len();
    let (bytes, off) = (bytes, 0);
    let width = (elem.bit_width() / 8).max(1) as usize;
    if width == 0 || len == 0 || len % width != 0 {
        return false;
    }
    let window = &bytes[off..off + len];
    let first = &window[..width];
    window.chunks(width).all(|w| w == first)
}

/// IE::createBroadcast (broadcast_utils.cpp:48-57) at the
/// createOrFold<IE::BroadcastOp> form — BroadcastOp::fold
/// (IE/IR/ops/broadcast.cpp:70-118): the identity type first, then
/// the const arm (the ContentAttr composition), else the materialized
/// IE.Broadcast over a shape const.
fn create_broadcast(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    target_shape: &[i64],
) -> Result<ValueId, String> {
    // (:72-74) — BroadcastOp::fold's identity arm
    if rw.ctx.value(input).ty.shape.raw() == target_shape {
        return Ok(input);
    }
    let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let input_def = rw
        .ctx
        .defining_op(input)
        .filter(|&d| rw.ctx.op(d).name == OpName::new("const", "Declare"));
    if let Some(def) = input_def {
        // (:79-98) — the NUMPY-bidirectional broadcast axes
        let start_axis = target_shape.len() as i64 - in_shape.len() as i64;
        let broadcast_axes: Vec<usize> = (0..target_shape.len())
            .filter(|&i| {
                (i as i64) < start_axis || target_shape[i] != in_shape[i - start_axis as usize]
            })
            .collect();
        // (:100-104) — the rank-adjusting reshape
        let mut adjusted = in_shape.clone();
        for &axis in &broadcast_axes {
            if adjusted.len() < target_shape.len() {
                adjusted.insert(axis, 1);
            }
        }
        // the composed chain: the base's own transforms, the
        // rank-adjust reshape, then broadcast(Dim(i), out[i]) per
        // expanded dim (:106-116) — each printed in the
        // `#const.Broadcast<dim : i64, count : i64>` form
        let mut transforms: Vec<String> = match rw.ctx.get_attr(def, "lit_transforms") {
            Some(Attribute::Opaque(t)) => {
                let inner = t.trim().trim_start_matches('[').trim_end_matches(']');
                inner
                    .split(", #const.")
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| {
                        if s.starts_with("#const.") {
                            s.trim().to_string()
                        } else {
                            format!("#const.{}", s.trim())
                        }
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        if adjusted != in_shape {
            let shape_text = adjusted
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            transforms.push(format!("#const.Reshape<[{shape_text}]>"));
        }
        for (i, &dim) in target_shape.iter().enumerate() {
            if dim > 1 && adjusted.get(i) != Some(&dim) {
                transforms.push(format!("#const.Broadcast<{i} : i64, {dim} : i64>"));
            }
        }
        // the clone: result type at the broadcast shape, the BASE
        // window carried verbatim (the substrate's parsed-const
        // convention — the print reads lit_base_bytes/lit_base_type,
        // value readers walk const_value_window_parts)
        let mut out_ty = rw.ctx.value(input).ty.clone();
        out_ty.shape = Shape(target_shape.to_vec());
        let clone = rw.create_before(
            anchor,
            OpName::new("const", "Declare"),
            vec![],
            vec![out_ty],
        );
        rw.ctx.op_mut(clone).loc = Some(loc.to_string());
        for key in ["content", "content_bytes", "lit_base_bytes"] {
            if let Some(a) = rw.ctx.get_attr(def, key).cloned() {
                rw.ctx.set_attr(clone, key, a);
            }
        }
        let base_ty_text = match rw.ctx.get_attr(def, "lit_base_type") {
            Some(Attribute::Opaque(s)) => s.clone(),
            _ => crate::vpux::lit::mlir::print_type(&rw.ctx.value(rw.ctx.op(def).results[0]).ty),
        };
        rw.ctx
            .set_attr(clone, "lit_base_type", Attribute::Opaque(base_ty_text));
        if !transforms.is_empty() {
            let chain = format!("[{}]", transforms.join(", "));
            rw.ctx
                .set_attr(clone, "lit_transforms", Attribute::Opaque(chain));
            // the FOLDER KEY (canonicalizer::content_attr_of reads it
            // first): the derived ContentAttr identity — base + every
            // appended transform — so the OperationFolder does not
            // merge the broadcast clone back into its own base (the
            // reference's ContentAttr carries the chain)
            let mut key = crate::vpux::passes::canonicalizer::content_attr_of(rw.ctx, def)
                .unwrap_or_else(|| Attribute::Opaque(format!("op{}", def.0)));
            for t in &transforms {
                key = Attribute::Opaque(format!("{key:?}|{t}"));
            }
            rw.ctx.set_attr(clone, "content_attr", key);
        }
        if let Some(count) = rw.ctx.get_attr(def, "lit_splat_count").cloned() {
            rw.ctx.set_attr(clone, "lit_splat_count", count);
        }
        return Ok(rw.ctx.op(clone).results[0]);
    }
    // the materialized arm — IE.Broadcast over the shape const
    // (createShapeConstForBroadcast, broadcast_utils.cpp:40-45: a
    // si64[N] const cast to si32)
    let shape_const = create_shape_const_for_broadcast(rw, anchor, loc, target_shape)?;
    let mut out_ty = rw.ctx.value(input).ty.clone();
    out_ty.shape = Shape(target_shape.to_vec());
    let broadcast = rw.create_before(
        anchor,
        OpName::new("IE", "Broadcast"),
        vec![input, shape_const],
        vec![out_ty],
    );
    rw.ctx.op_mut(broadcast).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        broadcast,
        "mode",
        Attribute::Opaque("#IE.broadcast_type<NUMPY>".into()),
    );
    Ok(rw.ctx.op(broadcast).results[0])
}

/// createShapeConstForBroadcast (broadcast_utils.cpp:40-45) — the
/// si64[N] shape const cast to si32.
fn create_shape_const_for_broadcast(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    shape: &[i64],
) -> Result<ValueId, String> {
    let res_ty = crate::vpux::ir::types::NdType::new(
        Shape(vec![shape.len() as i64]),
        crate::vpux::ir::types::DimsOrder::from_num_dims(1),
        crate::vpux::ir::types::ElemType::I32,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![res_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    let bytes: Vec<u8> = shape
        .iter()
        .flat_map(|&d| (d as i32).to_le_bytes())
        .collect();
    let shared: std::sync::Arc<[u8]> = bytes.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    Ok(rw.ctx.op(op).results[0])
}

/// SwapDepth2SpaceAndScaleShift (:29-87).
struct SwapDepth2SpaceAndScaleShift;

impl RewritePattern for SwapDepth2SpaceAndScaleShift {
    fn name(&self) -> &'static str {
        "SwapD2SAndScaleShiftPass::SwapDepth2SpaceAndScaleShift"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_d2s_scale_shift.cpp:29-87"
    }
    fn benefit(&self) -> u32 {
        1
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DEPTH_TO_SPACE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DEPTH_TO_SPACE() {
            return Ok(false);
        }
        // (:53-55) — single use
        let d2s_output = rw.ctx.op(op).results[0];
        if rw.ctx.value(d2s_output).uses.len() != 1 {
            return Ok(false);
        }
        // (:56-59) — the sole consumer is the ScaleShift
        let scale_shift = rw.ctx.value(d2s_output).uses[0].op;
        if rw.ctx.op(scale_shift).name != OpName::new("IE", "ScaleShift") {
            return Ok(false);
        }
        // the ScaleShift's operand segments (AttrSizedOperandSegments:
        // [input, weights?, biases?])
        let segments: Vec<i64> = rw
            .ctx
            .get_attr(scale_shift, "operandSegmentSizes")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
            .unwrap_or_default();
        let ss_operands = rw.ctx.op(scale_shift).operands.clone();
        let (weights, biases) = if segments.len() == 3 {
            let w = if segments[1] > 0 {
                ss_operands.get(1).copied()
            } else {
                None
            };
            let b = if segments[2] > 0 {
                ss_operands.get(1 + segments[1] as usize).copied()
            } else {
                None
            };
            (w, b)
        } else if ss_operands.len() == 3 {
            (Some(ss_operands[1]), Some(ss_operands[2]))
        } else {
            (ss_operands.get(1).copied(), None)
        };
        // (:61-65) — null-or-splat-const params
        if !is_null_or_const_with_single_value(rw.ctx, weights)
            || !is_null_or_const_with_single_value(rw.ctx, biases)
        {
            return Ok(false);
        }
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let d2s_input = rw.ctx.op(op).operands[0];
        let d2s_in_shape = rw.ctx.value(d2s_input).ty.shape.raw().to_vec();
        if d2s_in_shape.len() < 2 {
            return Ok(false);
        }
        let c_in = d2s_in_shape[1];
        // (:69-80) — getNewValue: broadcast to [1, C_in, 1, 1], then
        // the identity Reshape (createOrFold<IE::ReshapeOp> at the
        // broadcast's own shape folds away — reshape.cpp:123-126)
        let get_new_value = |rw: &mut PatternRewriter,
                             orig_value: Option<ValueId>|
         -> Result<Option<ValueId>, String> {
            let Some(orig_value) = orig_value else {
                return Ok(None);
            };
            let broadcast_shape = vec![1, c_in, 1, 1];
            let bcast = create_broadcast(rw, scale_shift, &loc, orig_value, &broadcast_shape)?;
            // ReshapeOp::fold's identity arm — the broadcast shape IS
            // the reshape shape here
            Ok(Some(bcast))
        };
        let new_weights = get_new_value(rw, weights)?;
        let new_biases = get_new_value(rw, biases)?;
        // (:81-82) — the new ScaleShift over the D2S's INPUT
        let mut ss_operands_new = vec![d2s_input];
        if let Some(w) = new_weights {
            ss_operands_new.push(w);
        }
        if let Some(b) = new_biases {
            ss_operands_new.push(b);
        }
        let ss_out_ty = rw.ctx.value(d2s_input).ty.clone();
        let new_scale_shift = rw.create_before(
            scale_shift,
            OpName::new("IE", "ScaleShift"),
            ss_operands_new,
            vec![ss_out_ty],
        );
        rw.ctx.op_mut(new_scale_shift).loc = Some(loc.clone());
        let w_count = i64::from(new_weights.is_some());
        let b_count = i64::from(new_biases.is_some());
        rw.ctx.set_attr(
            new_scale_shift,
            "operandSegmentSizes",
            Attribute::IntArray(vec![1, w_count, b_count]),
        );
        // (:83-84) — replaceOpWithNewOp<IE::DepthToSpaceOp>(scaleShift,
        // d2sOp.getType(), newScaleShift.getOutput(), ...)
        let d2s_out_ty = rw.ctx.value(d2s_output).ty.clone();
        let new_d2s = rw.create_before(
            scale_shift,
            DEPTH_TO_SPACE(),
            vec![rw.ctx.op(new_scale_shift).results[0]],
            vec![d2s_out_ty],
        );
        rw.ctx.op_mut(new_d2s).loc = Some(loc);
        for key in ["block_size", "mode", "padded_channels"] {
            if let Some(a) = rw.ctx.get_attr(op, key).cloned() {
                rw.ctx.set_attr(new_d2s, key, a);
            }
        }
        let new_d2s_result = rw.ctx.op(new_d2s).results[0];
        rw.replace_op(scale_shift, &[new_d2s_result]);
        Ok(true)
    }
}

/// SwapD2SAndScaleShiftPass (:93-114).
pub struct SwapD2SAndScaleShiftPass;

impl Pass for SwapD2SAndScaleShiftPass {
    fn name(&self) -> &'static str {
        "IE.swap-d2s-and-scale-shift"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swap_d2s_scale_shift.cpp:93-124 + pipelines.cpp:505"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(SwapDepth2SpaceAndScaleShift));
            // (:113) — collectOpsAndApplyPatterns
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
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType};
    use crate::vpux::ir::{BlockId, OpBuilder};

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

    fn build_val(
        ctx: &mut IrContext,
        name: OpName,
        operands: Vec<ValueId>,
        t: NdType,
        body: BlockId,
    ) -> ValueId {
        let mut b = OpBuilder::new(ctx);
        let op = b.create(name, operands, vec![t], body);
        ctx.op(op).results[0]
    }

    /// The lit form: a splat-const biases ScaleShift after a
    /// single-use D2S — the swap produces ScaleShift(broadcast const)
    /// -> DepthToSpace, the broadcast composed onto the const's
    /// ContentAttr chain.
    #[test]
    fn test_swap_const_biases() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 48, 224, 224], ElemType::F16),
            body,
        );
        // the [1,3,1,1]f16 const over a [1,1,1,1]f32 base window
        let biases = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![ty(vec![1, 3, 1, 1], ElemType::F16)],
                body,
            );
            let one = crate::vpux::lit::mlir::f64_to_elem_bytes(0.5, ElemType::F32).unwrap();
            let shared: std::sync::Arc<[u8]> = one.into();
            ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
            ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
            ctx.set_attr(
                op,
                "lit_base_type",
                Attribute::Opaque("tensor<1x1x1x1xf32>".into()),
            );
            ctx.set_attr(
                op,
                "lit_transforms",
                Attribute::Opaque(
                    "[#const.CastElemType<f16>, #const.Broadcast<1 : i64, 3 : i64>]".into(),
                ),
            );
            ctx.op(op).results[0]
        };
        let d2s = {
            let mut b = OpBuilder::new(&mut ctx);
            let d2s = b.create(
                DEPTH_TO_SPACE(),
                vec![input],
                vec![ty(vec![1, 3, 896, 896], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                d2s,
                "block_size",
                Attribute::Int {
                    value: 4,
                    width: 64,
                },
            );
            ctx.set_attr(
                d2s,
                "mode",
                Attribute::Opaque("#IE.depth_to_space_mode<DEPTH_FIRST>".into()),
            );
            d2s
        };
        let d2s_out = ctx.op(d2s).results[0];
        let ss = {
            let mut b = OpBuilder::new(&mut ctx);
            let ss = b.create(
                OpName::new("IE", "ScaleShift"),
                vec![d2s_out, biases],
                vec![ty(vec![1, 3, 896, 896], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                ss,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 0, 1]),
            );
            ss
        };
        let ss_out = ctx.op(ss).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![ss_out], vec![], body);
        SwapD2SAndScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // the old D2S + old ScaleShift die; ONE new pair stands
        let d2s_count = ops
            .iter()
            .filter(|&&o| ctx.op(o).name == DEPTH_TO_SPACE())
            .count();
        let ss_count = ops
            .iter()
            .filter(|&&o| ctx.op(o).name == OpName::new("IE", "ScaleShift"))
            .count();
        assert_eq!((d2s_count, ss_count), (1, 1));
        let new_ss = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "ScaleShift"))
            .unwrap();
        // the new ScaleShift reads the D2S's INPUT and the broadcast const
        assert_eq!(ctx.op(new_ss).operands[0], input);
        let new_cst = ctx.defining_op(ctx.op(new_ss).operands[1]).unwrap();
        assert_eq!(
            ctx.value(ctx.op(new_cst).results[0]).ty.shape.raw(),
            &[1, 48, 1, 1]
        );
        // the composed chain: CastElemType + Broadcast<1,3> + Broadcast<1,48>
        assert_eq!(
            ctx.get_attr(new_cst, "lit_transforms"),
            Some(&Attribute::Opaque(
                "[#const.CastElemType<f16>, #const.Broadcast<1 : i64, 3 : i64>, \
                 #const.Broadcast<1 : i64, 48 : i64>]"
                    .into()
            ))
        );
        // the new D2S reads the new ScaleShift
        let new_d2s = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == DEPTH_TO_SPACE())
            .unwrap();
        assert_eq!(ctx.op(new_d2s).operands, vec![ctx.op(new_ss).results[0]]);
        assert_eq!(
            ctx.value(ctx.op(new_d2s).results[0]).ty.shape.raw(),
            &[1, 3, 896, 896]
        );
    }

    /// A non-splat-const (multiple window values) biases declines.
    #[test]
    fn test_decline_non_splat() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 48, 224, 224], ElemType::F16),
            body,
        );
        let biases = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![ty(vec![1, 3, 1, 1], ElemType::F16)],
                body,
            );
            let bytes: Vec<u8> = [0x00u8, 0x38, 0x00, 0x39, 0x00, 0x3a]
                .iter()
                .copied()
                .collect();
            let shared: std::sync::Arc<[u8]> = bytes.into();
            ctx.set_attr(op, "content", Attribute::Bytes(shared.clone()));
            ctx.set_attr(op, "content_bytes", Attribute::Bytes(shared));
            ctx.op(op).results[0]
        };
        let d2s = {
            let mut b = OpBuilder::new(&mut ctx);
            let d2s = b.create(
                DEPTH_TO_SPACE(),
                vec![input],
                vec![ty(vec![1, 3, 896, 896], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                d2s,
                "block_size",
                Attribute::Int {
                    value: 4,
                    width: 64,
                },
            );
            d2s
        };
        let d2s_out = ctx.op(d2s).results[0];
        let ss = {
            let mut b = OpBuilder::new(&mut ctx);
            let ss = b.create(
                OpName::new("IE", "ScaleShift"),
                vec![d2s_out, biases],
                vec![ty(vec![1, 3, 896, 896], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                ss,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 0, 1]),
            );
            ss
        };
        let ss_out = ctx.op(ss).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![ss_out], vec![], body);
        SwapD2SAndScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == ss));
    }

    /// A D2S with TWO consumers declines (hasOneUse).
    #[test]
    fn test_decline_multi_use() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build_val(
            &mut ctx,
            OpName::new("IE", "Negative"),
            vec![],
            ty(vec![1, 48, 224, 224], ElemType::F16),
            body,
        );
        let d2s = {
            let mut b = OpBuilder::new(&mut ctx);
            let d2s = b.create(
                DEPTH_TO_SPACE(),
                vec![input],
                vec![ty(vec![1, 3, 896, 896], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                d2s,
                "block_size",
                Attribute::Int {
                    value: 4,
                    width: 64,
                },
            );
            d2s
        };
        let d2s_out = ctx.op(d2s).results[0];
        let biases = build_val(
            &mut ctx,
            OpName::new("const", "Declare"),
            vec![],
            ty(vec![1, 3, 1, 1], ElemType::F16),
            body,
        );
        let ss = {
            let mut b = OpBuilder::new(&mut ctx);
            let ss = b.create(
                OpName::new("IE", "ScaleShift"),
                vec![d2s_out, biases],
                vec![ty(vec![1, 3, 896, 896], ElemType::F16)],
                body,
            );
            ctx.set_attr(
                ss,
                "operandSegmentSizes",
                Attribute::IntArray(vec![1, 0, 1]),
            );
            ss
        };
        // the second consumer
        let extra = build_val(
            &mut ctx,
            OpName::new("IE", "ReLU"),
            vec![d2s_out],
            ty(vec![1, 3, 896, 896], ElemType::F16),
            body,
        );
        let ss_out = ctx.op(ss).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(
            OpName::new("func", "return"),
            vec![ss_out, extra],
            vec![],
            body,
        );
        SwapD2SAndScaleShiftPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == ss));
    }
}
