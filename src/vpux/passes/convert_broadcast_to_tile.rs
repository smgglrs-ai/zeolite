//! IE.convert-broadcast-to-tile — dialect/IE/transforms/passes/
//! convert_broadcast_to_tile.cpp (152 l), 1:1.
//!
//! THE MILE-16 EMBED/BROADCAST-CLASS OWNER (with broadcast-input-for-
//! add): the reference's SDPA-mask Broadcast becomes a Tile (+ the
//! reshape_in when the broadcast pads the input rank) — the exit
//! census's IE.Tile 1 and the 28-consumer reorder population at
//! adjust-layouts (the OptimizeReorders-entry producer audit: 28
//! "Reorder after IE.Tile" in the reference, 0 in ours pre-fix).
//!
//! ConvertBroadcastToTile (:41-135): the partial conversion marking
//! IE.BroadcastOp illegal; the NUMPY/BIDIRECTIONAL broadcast axes are
//! re-expressed as rank-padding 1s on the input (a Reshape) plus
//! per-dim repeat factors (a Tile). The pass then applies
//! IE::TileOp::getCanonicalizationPatterns (AddUnsqueeze + FuseTileOp,
//! tile.cpp:172-175) via collectOpsAndApplyPatterns.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{ConversionDriver, ConversionPattern, ConversionTarget};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// broadcast_utils.cpp:19-32 `getBroadcastAxesNumpyBidirectional` —
/// startAxis = outRank - inRank; every output axis below startAxis or
/// differing from the aligned input dim.
fn get_broadcast_axes_numpy_bidirectional(
    input_shape: &[i64],
    output_shape: &[i64],
) -> Result<Vec<i64>, String> {
    let start_axis = output_shape.len() as i64 - input_shape.len() as i64;
    if start_axis < 0 {
        return Err("Broadcast axes not known deterministically".into());
    }
    let mut axes = Vec::new();
    for i in 0..output_shape.len() as i64 {
        if i < start_axis || output_shape[i as usize] != input_shape[(i - start_axis) as usize] {
            axes.push(i);
        }
    }
    Ok(axes)
}

/// broadcast_utils.cpp:34-41 `getBroadcastAxesExplicit` — all output
/// axes minus the axes-mapping positions (removed back-to-front).
fn get_broadcast_axes_explicit(axes_mapping: &[i64], output_rank: usize) -> Vec<i64> {
    let mut axes: Vec<i64> = (0..output_rank as i64).collect();
    for &i in axes_mapping.iter().rev() {
        if (i as usize) < axes.len() {
            axes.remove(i as usize);
        }
    }
    axes
}

/// tile.cpp:74-110 `AddUnsqueeze` — the Tile canonicalizer arm that
/// equalizes the repeats size with the input rank (front-1 padding when
/// the repeats are SHORT; an Unsqueeze on dims [0, nDimsToAdd) when the
/// input rank is short).
struct TileAddUnsqueeze;

impl RewritePattern for TileAddUnsqueeze {
    fn name(&self) -> &'static str {
        "AddUnsqueeze"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/tile.cpp:74-110 (IE.TileOp::getCanonicalizationPatterns)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Tile"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Tile") {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let mut new_repeats: Vec<i64> = rw
            .ctx
            .get_attr(op, "repeats_value")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .ok_or("AddUnsqueeze: Tile without repeats_value")?;
        let input_rank = rw.ctx.value(input).ty.shape.rank();
        let num_repeats = new_repeats.len();
        if num_repeats == input_rank {
            return Ok(false);
        }
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        if num_repeats < input_rank {
            // :88-93 — pad the repeats with leading 1s
            let pad = input_rank - num_repeats;
            let mut padded = vec![1i64; pad];
            padded.extend(new_repeats.iter().copied());
            new_repeats = padded;
            let new = rw.create_before(op, OpName::new("IE", "Tile"), vec![input], vec![out_ty]);
            rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
            rw.ctx
                .set_attr(new, "repeats_value", Attribute::IntArray(new_repeats));
            let res = rw.ctx.op(new).results[0];
            rw.replace_op(op, &[res]);
        } else {
            // :95-110 — unsqueeze the input on dims [0, nDimsToAdd)
            let n_dims_to_add = num_repeats - input_rank;
            let unsqueeze_param: Vec<i64> = (0..n_dims_to_add as i64).collect();
            // the substrate's IE.Unsqueeze form: the axis const operand
            // (frontend/ie.rs parse_unsqueeze — the importer's shape)
            let axes_ty = NdType::new(
                crate::vpux::ir::types::Shape(vec![unsqueeze_param.len() as i64]),
                crate::vpux::ir::types::DimsOrder::from_num_dims(1),
                crate::vpux::ir::types::ElemType::I64,
                crate::vpux::ir::types::MemoryKind::DDR,
            );
            let bytes: Vec<u8> = unsqueeze_param
                .iter()
                .flat_map(|v| (*v as i32).to_le_bytes())
                .collect();
            let cst = rw.create_before(op, OpName::new("const", "Declare"), vec![], vec![axes_ty]);
            rw.ctx.op_mut(cst).loc = rw.ctx.op(op).loc.clone();
            rw.ctx.set_attr(
                cst,
                "content",
                Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
            );
            rw.ctx
                .set_attr(cst, "content_bytes", Attribute::Bytes(bytes.into()));
            let axes_val = rw.ctx.op(cst).results[0];
            // the unsqueezed input type: the leading 1-dims inserted
            let in_ty = rw.ctx.value(input).ty.clone();
            let mut unsq_shape = vec![1i64; n_dims_to_add];
            unsq_shape.extend(in_ty.shape.raw().iter().copied());
            let unsq_ty = NdType::new(
                crate::vpux::ir::types::Shape(unsq_shape),
                in_ty.order,
                in_ty.elem_type,
                in_ty.mem_kind,
            );
            let unsq = rw.create_before(
                op,
                OpName::new("IE", "Unsqueeze"),
                vec![input, axes_val],
                vec![unsq_ty],
            );
            rw.ctx.op_mut(unsq).loc = rw.ctx.op(op).loc.clone();
            let unsq_res = rw.ctx.op(unsq).results[0];
            let new = rw.create_before(op, OpName::new("IE", "Tile"), vec![unsq_res], vec![out_ty]);
            rw.ctx.op_mut(new).loc = rw.ctx.op(op).loc.clone();
            if let Some(v) = rw.ctx.get_attr(op, "repeats_value").cloned() {
                rw.ctx.set_attr(new, "repeats_value", v);
            }
            let res = rw.ctx.op(new).results[0];
            rw.replace_op(op, &[res]);
        }
        Ok(true)
    }
}

/// tile.cpp:114-169 `FuseTileOp` — two consecutive one-use Tiles fuse
/// into one with the element-wise product of the (front-1-padded)
/// repeats.
struct TileFuseTileOp;

impl RewritePattern for TileFuseTileOp {
    fn name(&self) -> &'static str {
        "FuseTileOp"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/IR/ops/tile.cpp:114-169 (IE.TileOp::getCanonicalizationPatterns)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Tile"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Tile") {
            return Ok(false);
        }
        let out = rw.ctx.op(op).results[0];
        let uses = rw.ctx.value(out).uses.clone();
        if uses.len() != 1 {
            return Ok(false);
        }
        let next_tile = uses[0].op;
        if rw.ctx.op(next_tile).name != OpName::new("IE", "Tile") {
            return Ok(false);
        }
        let mut first: Vec<i64> = rw
            .ctx
            .get_attr(op, "repeats_value")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .ok_or("FuseTileOp: Tile without repeats_value")?;
        let mut second: Vec<i64> = rw
            .ctx
            .get_attr(next_tile, "repeats_value")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .ok_or("FuseTileOp: Tile without repeats_value")?;
        // :146-157 — pad the shorter repeats vector with leading 1s
        if first.len() != second.len() {
            if first.len() > second.len() {
                let mut padded = vec![1i64; first.len() - second.len()];
                padded.extend(second.iter().copied());
                second = padded;
            } else {
                let mut padded = vec![1i64; second.len() - first.len()];
                padded.extend(first.iter().copied());
                first = padded;
            }
        }
        let fused: Vec<i64> = first
            .iter()
            .zip(second.iter())
            .map(|(a, b)| a * b)
            .collect();
        // :159-163 — the fused Tile replaces the SECOND, reading the
        // first's input (the type inferred from the repeats)
        let input = rw.ctx.op(op).operands[0];
        let out_ty = rw.ctx.value(rw.ctx.op(next_tile).results[0]).ty.clone();
        let new = rw.create_before(
            next_tile,
            OpName::new("IE", "Tile"),
            vec![input],
            vec![out_ty],
        );
        rw.ctx.op_mut(new).loc = rw.ctx.op(next_tile).loc.clone();
        rw.ctx
            .set_attr(new, "repeats_value", Attribute::IntArray(fused));
        let res = rw.ctx.op(new).results[0];
        rw.replace_op(next_tile, &[res]);
        Ok(true)
    }
}

/// :41-135 `ConvertBroadcastToTile<IE::BroadcastOp>` — the static arm
/// (the substrate's broadcasts are static; a DynamicBroadcast on this
/// surface is loud).
struct ConvertBroadcastToTile;

impl ConversionPattern for ConvertBroadcastToTile {
    fn name(&self) -> &'static str {
        "ConvertBroadcastToTile"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_broadcast_to_tile.cpp:41-135"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Broadcast"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Broadcast") {
            return Ok(false);
        }
        if rw.ctx.op(op).operands.len() < 2 {
            return Err("ConvertBroadcastToTile: Broadcast without a shape operand".into());
        }
        let input = rw.ctx.op(op).operands[0];
        let input_shape: Vec<i64> = rw.ctx.value(input).ty.shape.raw().to_vec();
        let output_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        if input_shape.len() > output_shape.len() {
            return Err(format!(
                "Broadcast input rank {} exceeds output rank {}",
                input_shape.len(),
                output_shape.len()
            ));
        }
        // :60-62 — the mode (the substrate's NUMPY form; the default)
        let mode = rw
            .ctx
            .get_attr(op, "mode")
            .and_then(|a| match a {
                Attribute::Opaque(s) | Attribute::Str(s) => Some(s.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "NUMPY".into());
        // :76-85 — the broadcast axes
        let broadcast_axes: Vec<i64> = match mode.as_str() {
            "BIDIRECTIONAL" | "NUMPY" => {
                get_broadcast_axes_numpy_bidirectional(&input_shape, &output_shape)?
            }
            "EXPLICIT" => {
                // the axes-mapping operand (the 3-operand form)
                if let Some(&axes_val) = rw.ctx.op(op).operands.get(2) {
                    let Some(axes_op) = rw.ctx.defining_op(axes_val) else {
                        return Ok(false);
                    };
                    let Some(bytes) = ie::const_bytes_at_type(rw.ctx, axes_op) else {
                        return Ok(false);
                    };
                    let mapping: Vec<i64> = bytes
                        .chunks(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
                        .collect();
                    get_broadcast_axes_explicit(&mapping, output_shape.len())
                } else {
                    return Err(
                        "ConvertBroadcastToTile: EXPLICIT broadcast without axes_mapping".into(),
                    );
                }
            }
            other => {
                return Err(format!(
                    "ConvertBroadcastToTile: unknown broadcast mode {other}"
                ))
            }
        };
        // :87-96 — the rank-padded input shape
        let mut adjusted_input_shape = input_shape.clone();
        for &axis in &broadcast_axes {
            if (adjusted_input_shape.len() as i64) < (output_shape.len() as i64) {
                let a = axis as usize;
                if a > adjusted_input_shape.len() {
                    return Err("ConvertBroadcastToTile: broadcast axis beyond rank".into());
                }
                adjusted_input_shape.insert(a, 1);
            }
        }
        // :98-104 — the per-dim repeat factors
        let repeats: Vec<i64> = (0..output_shape.len())
            .map(|i| output_shape[i] / adjusted_input_shape[i])
            .collect();
        // :106-125 — the reshape_in + the Tile (the BroadcastOp arm)
        let in_ty = rw.ctx.value(input).ty.clone();
        let reshape_ty = NdType::new(
            crate::vpux::ir::types::Shape(adjusted_input_shape.clone()),
            in_ty.order,
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let reshape = rw.create_before(
            op,
            OpName::new("IE", "Reshape"),
            vec![input],
            vec![reshape_ty],
        );
        let reshape_loc = ie::take_op_loc(rw.ctx, op, "reshape_in");
        rw.ctx.op_mut(reshape).loc = Some(reshape_loc);
        rw.ctx
            .set_attr(reshape, "shape", Attribute::IntArray(adjusted_input_shape));
        let reshape_out = rw.ctx.op(reshape).results[0];
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let tile = rw.create_before(
            op,
            OpName::new("IE", "Tile"),
            vec![reshape_out],
            vec![out_ty],
        );
        rw.ctx.op_mut(tile).loc = rw.ctx.op(op).loc.clone();
        rw.ctx
            .set_attr(tile, "repeats_value", Attribute::IntArray(repeats));
        let res = rw.ctx.op(tile).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

pub struct ConvertBroadcastToTilePass;

impl Pass for ConvertBroadcastToTilePass {
    fn name(&self) -> &'static str {
        "IE.convert-broadcast-to-tile"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_broadcast_to_tile.cpp:138-152 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in crate::vpux::passes::ie::func_bodies(module) {
            // :138-149 — the partial conversion (BroadcastOp illegal;
            // const.Declare/Reshape/Tile legal — the substrate's Unknown
            // class, tolerated with no matching pattern)
            let mut target = ConversionTarget::new();
            target.add_dynamic_op(
                OpName::new("IE", "Broadcast"),
                Box::new(|_ctx, _op, _c| false),
            );
            let mut driver = ConversionDriver::new(
                module,
                vec![crate::vpux::passes::conversion::TypeConverter::new(
                    0,
                    Box::new(|ty: &NdType| ty.clone()),
                )],
            );
            driver
                .apply_partial_conversion(body, &target, vec![Box::new(ConvertBroadcastToTile)])
                .map_err(|e| PassError {
                    pass: "IE.convert-broadcast-to-tile",
                    message: e,
                })?;
            // :146-149 — IE::TileOp::getCanonicalizationPatterns via
            // collectOpsAndApplyPatterns
            let ops: Vec<OpId> = module
                .walk_block(body)
                .into_iter()
                .filter(|&o| module.op(o).name == OpName::new("IE", "Tile"))
                .collect();
            let mut set = PatternSet::new();
            set.add(Box::new(TileAddUnsqueeze));
            set.add(Box::new(TileFuseTileOp));
            crate::vpux::passes::drivers::apply_patterns(module, &set, &ops).map_err(|e| {
                PassError {
                    pass: "IE.convert-broadcast-to-tile",
                    message: e,
                }
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape.clone()),
            DimsOrder::from_num_dims(shape.len()),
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

    /// A NUMPY broadcast of [1,1,4,4] to [2,16,4,4] becomes
    /// reshape_in to [1,1,4,4] (rank equal — the identity reshape the
    /// canonicalizer folds) + Tile repeats [2,16,1,1].
    #[test]
    fn numpy_broadcast_becomes_tile() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mv = ctx.add_block_arg(body, f16(vec![1, 1, 4, 4]));
            let shape_ty = f16(vec![4]);
            let shape_ty = NdType::new(
                Shape(vec![4]),
                DimsOrder::from_num_dims(1),
                ElemType::I64,
                MemoryKind::DDR,
            );
            let mut b = OpBuilder::new(&mut ctx);
            let cst = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![shape_ty],
                body,
            );
            b.ctx().set_attr(
                cst,
                "content_bytes",
                Attribute::Bytes(
                    vec![2i32, 16, 4, 4]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                ),
            );
            let sv = b.ctx().op(cst).results[0];
            let bc = b.create(
                OpName::new("IE", "Broadcast"),
                vec![mv, sv],
                vec![f16(vec![2, 16, 4, 4])],
                body,
            );
            b.ctx()
                .set_attr(bc, "mode", Attribute::Opaque("NUMPY".into()));
            b.ctx().op_mut(bc).loc = Some("mask_bc".into());
            let ov = b.ctx().op(bc).results[0];
            b.create(OpName::new("func", "return"), vec![ov], vec![], body);
            let _ = shape_ty;
        }
        ConvertBroadcastToTilePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "const.Declare",
                "IE.Reshape", // reshape_in
                "IE.Tile",    // repeats [2, 16, 1, 1]
                "func.return",
            ]
        );
        let tile = ops[2];
        let repeats = ctx
            .get_attr(tile, "repeats_value")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap();
        assert_eq!(repeats, vec![2, 16, 1, 1]);
        assert_eq!(
            ctx.value(ctx.op(tile).results[0]).ty.shape.raw(),
            &[2, 16, 4, 4]
        );
    }

    /// A rank-padded broadcast ([4,4] -> [1,16,4,4]) gets the
    /// reshape_in to [1,1,4,4] + repeats [1,16,1,1].
    #[test]
    fn rank_padded_broadcast_gets_reshape() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mv = ctx.add_block_arg(body, f16(vec![4, 4]));
            let shape_ty = NdType::new(
                Shape(vec![4]),
                DimsOrder::from_num_dims(1),
                ElemType::I64,
                MemoryKind::DDR,
            );
            let mut b = OpBuilder::new(&mut ctx);
            let cst = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![shape_ty],
                body,
            );
            b.ctx().set_attr(
                cst,
                "content_bytes",
                Attribute::Bytes(
                    vec![1i32, 16, 4, 4]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                ),
            );
            let sv = b.ctx().op(cst).results[0];
            let bc = b.create(
                OpName::new("IE", "Broadcast"),
                vec![mv, sv],
                vec![f16(vec![1, 16, 4, 4])],
                body,
            );
            b.ctx()
                .set_attr(bc, "mode", Attribute::Opaque("NUMPY".into()));
            b.ctx().op_mut(bc).loc = Some("mask_bc".into());
            let ov = b.ctx().op(bc).results[0];
            b.create(OpName::new("func", "return"), vec![ov], vec![], body);
        }
        ConvertBroadcastToTilePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "const.Declare",
                "IE.Reshape", // reshape_in [1, 1, 4, 4]
                "IE.Tile",    // repeats [1, 16, 1, 1]
                "func.return",
            ]
        );
        let reshape = ops[1];
        let shape = ctx
            .get_attr(reshape, "shape")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap();
        assert_eq!(shape, vec![1, 1, 4, 4]);
        assert_eq!(ctx.op(reshape).loc.as_deref(), Some("mask_bc.reshape_in"));
    }
}
