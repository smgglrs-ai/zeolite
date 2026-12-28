//! `IE::createConvertGatherElementsToGatherPass` — dialect/IE/transforms/
//! passes/convert_gather_elements_to_gather.cpp (409 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block B): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:480), lit-arbitrated VERBATIM (9/9 Pass over
//! the ported file), and the wave4 translated pin flipped.
//!
//! THE TWO PATTERNS (both on IE.GatherElements, benefit 2/1 — the
//! flat converter wins):
//!  - `GatherElementsFlatConverter` (:58-244, benefit 2): a
//!    same-shaped GatherElements whose post-axis dims are all 1 and
//!    whose total element count exceeds MAX_SAFE_GATHER_DMA_INDICES
//!    (32768, E#149660 — half the 65535 hardware limit) becomes
//!    chunked flat Gathers: Reshape data+indices to [batch, size],
//!    per chunk of rowsPerChunk = 32768/gatherSize — Slice both, a
//!    row-offsets const ADDED onto the flattened indices
//!    (NONE_OR_EXPLICIT), Gather(dataFlat, indicesAbs, axis 0,
//!    batchDims 0), reshape the chunk back — then the axis-0 Concat
//!    and the reshape to the original shape. si32/si64 indices only.
//!  - `GatherElementsOpConverter` (:280-369): the Tile pattern — a
//!    GatherElements whose indices operand is a single-non-one-dim
//!    Tile with ONE non-unit repeat axis becomes Squeeze(tile input,
//!    all-ones axes) + Gather(input, squeezed, axis, batchDims 0).
//!
//! THE DRIVER: collectOpsAndApplyPatterns (:390-399).

use crate::vpux::dialect::ie::append_loc_str;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const GATHER_ELEMENTS: fn() -> OpName = || OpName::new("IE", "GatherElements");
const GATHER: fn() -> OpName = || OpName::new("IE", "Gather");
const RESHAPE: fn() -> OpName = || OpName::new("IE", "Reshape");
const ADD: fn() -> OpName = || OpName::new("IE", "Add");
const SQUEEZE: fn() -> OpName = || OpName::new("IE", "Squeeze");
const TILE: fn() -> OpName = || OpName::new("IE", "Tile");
const CONST_DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// MAX_SAFE_GATHER_DMA_INDICES (:34, E#149660) — half the 65535
/// hardware limit; exceeding it with non-constant indices hangs the
/// device.
const MAX_SAFE_GATHER_DMA_INDICES: i64 = 32768;

/// A plain typed const over materialized integer values (si32/si64 —
/// the row-offsets constants; Const::createConst at the indices'
/// element type).
fn create_int_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    count: i64,
    elem: ElemType,
    values: &[i64],
) -> Result<ValueId, String> {
    let res_ty = NdType::new(
        Shape(vec![count]),
        DimsOrder::from_num_dims(1),
        elem,
        MemoryKind::DDR,
    );
    let width = (elem.bit_width() / 8) as usize;
    let mut bytes = Vec::with_capacity(values.len() * width);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes()[..width]);
    }
    let op = rw.create_before(anchor, CONST_DECLARE(), vec![], vec![res_ty]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    let shared: std::sync::Arc<[u8]> = bytes.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    Ok(rw.ctx.op(op).results[0])
}

/// IE::ReshapeOp::create — the shape_value attr + the inferred type
/// (the order re-derived at the NEW rank — changeDimsOrder's
/// rank-canonical form, never the input's carried order).
fn create_reshape(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: Vec<i64>,
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let mut ty = NdType::new(
        Shape(shape.clone()),
        DimsOrder::from_num_dims(shape.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    ty.quant = in_ty.quant.clone();
    let op = rw.create_before(anchor, RESHAPE(), vec![input], vec![ty]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(op, "shape", Attribute::IntArray(shape));
    rw.ctx.op(op).results[0]
}

/// IE::GatherOp::create's inferred result type: the input's frame with
/// the axis dim replaced by the indices' shape (batchDims 0 —
/// gather.td IE_GatherOp inferReturnShapes). The order re-derived at
/// the result rank.
fn gather_result_type(ctx: &IrContext, input: ValueId, indices: ValueId, axis: i64) -> NdType {
    let in_shape = ctx.value(input).ty.shape.raw().to_vec();
    let idx_shape = ctx.value(indices).ty.shape.raw().to_vec();
    let _ = idx_shape.len();
    let mut out_shape = in_shape.clone();
    out_shape[axis as usize] = idx_shape[0];
    let in_ty = ctx.value(input).ty.clone();
    let mut ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(in_shape.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    ty.quant = in_ty.quant.clone();
    ty
}

/// buildRowOffsets (:157-177) — the [rows*gatherSize] const whose
/// row-r blocks carry r*gatherSize (at the indices' element type).
fn build_row_offsets(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    rows: i64,
    gather_size: i64,
    elem: ElemType,
) -> Result<ValueId, String> {
    let count = rows * gather_size;
    let mut values = Vec::with_capacity(count as usize);
    for r in 0..rows {
        let offset = r * gather_size;
        for _ in 0..gather_size {
            values.push(offset);
        }
    }
    create_int_const(rw, anchor, loc, count, elem, &values)
}

/// GatherElementsFlatConverter (:58-244).
struct GatherElementsFlatConverter;

impl RewritePattern for GatherElementsFlatConverter {
    fn name(&self) -> &'static str {
        "ConvertGatherElementsToGatherPass::GatherElementsFlatConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_gather_elements_to_gather.cpp:58-244"
    }
    fn benefit(&self) -> u32 {
        2
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GATHER_ELEMENTS())
    }
    #[allow(clippy::too_many_lines)]
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GATHER_ELEMENTS() {
            return Ok(false);
        }
        let loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let (input, indices) = {
            let od = rw.ctx.op(op).operands.clone();
            if od.len() < 2 {
                return Ok(false);
            }
            (od[0], od[1])
        };
        let input_ty = rw.ctx.value(input).ty.clone();
        let indices_ty = rw.ctx.value(indices).ty.clone();
        // (:82-84) — static shapes only
        if input_ty.shape.is_dynamic() || indices_ty.shape.is_dynamic() {
            return Ok(false);
        }
        let data_shape = input_ty.shape.raw().to_vec();
        let indices_shape = indices_ty.shape.raw().to_vec();
        // (:93-95) — data and indices must have the same shape
        if data_shape != indices_shape {
            return Ok(false);
        }
        let rank = data_shape.len() as i64;
        let mut axis = rw
            .ctx
            .get_attr(op, "axis")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        if axis < 0 {
            axis += rank;
        }
        if axis < 0 || axis >= rank {
            return Ok(false);
        }
        // (:109-113) — all dims after the axis must be 1
        for d in (axis + 1)..rank {
            if data_shape[d as usize] != 1 {
                return Ok(false);
            }
        }
        // (:115-130) — the element-count gates
        let gather_size = data_shape[axis as usize];
        let mut batch_size = 1i64;
        for d in 0..rank {
            if d != axis {
                batch_size *= data_shape[d as usize];
            }
        }
        let total_elements = batch_size * gather_size;
        if total_elements <= MAX_SAFE_GATHER_DMA_INDICES {
            return Ok(false);
        }
        if gather_size > MAX_SAFE_GATHER_DMA_INDICES {
            return Ok(false);
        }
        let rows_per_chunk = MAX_SAFE_GATHER_DMA_INDICES / gather_size;
        if rows_per_chunk == 0 {
            return Ok(false);
        }
        // (:138-143) — si32/si64 indices only
        let indices_elem = indices_ty.elem_type;
        if indices_elem != ElemType::I32 && indices_elem != ElemType::I64 {
            return Ok(false);
        }
        // (:148-155) — the 2D reshapes
        let shape_2d = vec![batch_size, gather_size];
        let data_reshaped = create_reshape(
            rw,
            op,
            &append_loc_str(&loc, "data_2d"),
            input,
            shape_2d.clone(),
        );
        let indices_reshaped = create_reshape(
            rw,
            op,
            &append_loc_str(&loc, "indices_2d"),
            indices,
            shape_2d,
        );
        // (:157-177) — the full-chunk row-offsets const
        let offset_const = build_row_offsets(
            rw,
            op,
            &append_loc_str(&loc, "row_offsets"),
            rows_per_chunk,
            gather_size,
            indices_elem,
        )?;
        // (:179-232) — the chunks
        let mut chunk_results = Vec::new();
        let num_chunks = (batch_size + rows_per_chunk - 1) / rows_per_chunk;
        for chunk in 0..num_chunks {
            let start_row = chunk * rows_per_chunk;
            let end_row = (start_row + rows_per_chunk).min(batch_size);
            let chunk_rows = end_row - start_row;
            let chunk_elements = chunk_rows * gather_size;
            // Slice data chunk (:189-193)
            let data_slice =
                crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::create_slice(
                    rw,
                    op,
                    &append_loc_str(&loc, &format!("data_chunk_{chunk}")),
                    data_reshaped,
                    &[start_row, 0],
                    &[chunk_rows, gather_size],
                );
            // Slice indices chunk (:195-199)
            let indices_slice =
                crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::create_slice(
                    rw,
                    op,
                    &append_loc_str(&loc, &format!("indices_chunk_{chunk}")),
                    indices_reshaped,
                    &[start_row, 0],
                    &[chunk_rows, gather_size],
                );
            // Flatten indices (:201-204)
            let indices_flat = create_reshape(
                rw,
                op,
                &append_loc_str(&loc, &format!("indices_flat_{chunk}")),
                indices_slice,
                vec![chunk_elements],
            );
            // Add row offsets (:207-213)
            let offset_val = if chunk_rows == rows_per_chunk {
                offset_const
            } else {
                build_row_offsets(
                    rw,
                    op,
                    &append_loc_str(&loc, "row_offsets_last"),
                    chunk_rows,
                    gather_size,
                    indices_elem,
                )?
            };
            let add_ty = rw.ctx.value(indices_flat).ty.clone();
            let indices_absolute =
                rw.create_before(op, ADD(), vec![indices_flat, offset_val], vec![add_ty]);
            rw.ctx.op_mut(indices_absolute).loc =
                Some(append_loc_str(&loc, &format!("indices_abs_{chunk}")));
            rw.ctx.set_attr(
                indices_absolute,
                "auto_broadcast",
                Attribute::Opaque("#IE.auto_broadcast_type<NONE_OR_EXPLICIT>".into()),
            );
            let indices_absolute = rw.ctx.op(indices_absolute).results[0];
            // Flatten data (:215-218)
            let data_flat = create_reshape(
                rw,
                op,
                &append_loc_str(&loc, &format!("data_flat_{chunk}")),
                data_slice,
                vec![chunk_elements],
            );
            // Gather (:220-223)
            let gather_ty = gather_result_type(rw.ctx, data_flat, indices_absolute, 0);
            let gather_result = rw.create_before(
                op,
                GATHER(),
                vec![data_flat, indices_absolute],
                vec![gather_ty],
            );
            rw.ctx.op_mut(gather_result).loc =
                Some(append_loc_str(&loc, &format!("gather_{chunk}")));
            rw.ctx.set_attr(
                gather_result,
                "axis_value",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            rw.ctx.set_attr(
                gather_result,
                "batch_dims",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            let gather_result = rw.ctx.op(gather_result).results[0];
            // Reshape to 2D chunk (:225-229)
            let chunk_reshaped = create_reshape(
                rw,
                op,
                &append_loc_str(&loc, &format!("chunk_2d_{chunk}")),
                gather_result,
                vec![chunk_rows, gather_size],
            );
            chunk_results.push(chunk_reshaped);
        }
        // (:234-241) — the axis-0 Concat + the reshape back
        let combined =
            crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::create_concat(
                rw,
                op,
                &append_loc_str(&loc, "concat_chunks"),
                chunk_results,
                0,
                0,
                1,
            )?;
        let orig_shape = data_shape.clone();
        let result = create_reshape(rw, op, &loc, combined, orig_shape);
        rw.replace_op(op, &[result]);
        Ok(true)
    }
}

/// GatherElementsOpConverter (:280-369) — the Tile pattern.
struct GatherElementsOpConverter;

impl RewritePattern for GatherElementsOpConverter {
    fn name(&self) -> &'static str {
        "ConvertGatherElementsToGatherPass::GatherElementsOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_gather_elements_to_gather.cpp:280-369"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(GATHER_ELEMENTS())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != GATHER_ELEMENTS() {
            return Ok(false);
        }
        let location = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let (input, indices) = {
            let od = rw.ctx.op(op).operands.clone();
            if od.len() < 2 {
                return Ok(false);
            }
            (od[0], od[1])
        };
        // (:301-304) — the indices operand's producer must be a Tile
        let Some(tile_op) = rw
            .ctx
            .defining_op(indices)
            .filter(|&d| rw.ctx.op(d).name == TILE())
        else {
            return Ok(false);
        };
        let tile_input = rw.ctx.op(tile_op).operands[0];
        let tile_in_shape = rw.ctx.value(tile_input).ty.shape.raw().to_vec();
        // (:306-311) — getNonOneDim: at most ONE non-unit dim
        let non_one_dims: Vec<usize> = tile_in_shape
            .iter()
            .enumerate()
            .filter(|&(_, &d)| d != 1)
            .map(|(i, _)| i)
            .collect();
        if non_one_dims.len() > 1 {
            return Ok(false);
        }
        // (:313-330) — exactly ONE non-unit repeat axis
        let Some(repeats) = rw
            .ctx
            .get_attr(tile_op, "repeats_values")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .or_else(|| {
                rw.ctx
                    .get_attr(tile_op, "repeats_value")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
            })
        else {
            return Ok(false);
        };
        let repeat_axes_value: Vec<(usize, i64)> = repeats
            .iter()
            .enumerate()
            .filter(|&(_, &r)| r != 1)
            .map(|(i, &r)| (i, r))
            .collect();
        if repeat_axes_value.len() != 1 {
            return Ok(false);
        }
        let (repeat_axis, repeat_value) = repeat_axes_value[0];
        // (:332-335) — the repeat axis must not be the non-one dim
        if non_one_dims[0] == repeat_axis {
            return Ok(false);
        }
        // (:337-345) — the axis and shape gates
        let axis = rw
            .ctx
            .get_attr(op, "axis")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        if axis != non_one_dims[0] as i64 {
            return Ok(false);
        }
        let orig_in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        if orig_in_shape[repeat_axis] != repeat_value {
            return Ok(false);
        }
        // (:348-361) — SqueezeOp over the tile's input: every dim
        // except the gather axis
        let axes_one_array: Vec<i64> = (0..tile_in_shape.len() as i64)
            .filter(|&i| i != axis)
            .collect();
        let mut squeeze_ty = rw.ctx.value(tile_input).ty.clone();
        // SqueezeOp removes every listed axis — only the gather axis
        // survives (the C++ generateAxesValue lists all indices != axis);
        // the order re-derived at the squeezed rank
        let squeezed_shape = vec![tile_in_shape[axis as usize]];
        squeeze_ty.shape = Shape(squeezed_shape.clone());
        squeeze_ty.order = DimsOrder::from_num_dims(squeezed_shape.len());
        let squeeze = rw.create_before(op, SQUEEZE(), vec![tile_input], vec![squeeze_ty]);
        rw.ctx.op_mut(squeeze).loc = Some(append_loc_str(&location, "squeeze"));
        rw.ctx
            .set_attr(squeeze, "axes_value", Attribute::IntArray(axes_one_array));
        let squeeze_result = rw.ctx.op(squeeze).results[0];
        // (:364-366) — GatherOp replacing the GatherElements
        let out_ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
        let gather = rw.create_before(op, GATHER(), vec![input, squeeze_result], vec![out_ty]);
        rw.ctx.set_attr(
            gather,
            "axis_value",
            Attribute::Int {
                value: axis,
                width: 64,
            },
        );
        rw.ctx.set_attr(
            gather,
            "batch_dims",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        let out = rw.ctx.op(gather).results[0];
        rw.replace_op(op, &[out]);
        Ok(true)
    }
}

/// ConvertGatherElementsToGatherPass (:375-399).
pub struct ConvertGatherElementsToGatherPass;

impl Pass for ConvertGatherElementsToGatherPass {
    fn name(&self) -> &'static str {
        "IE.convert-gather-elements-to-gather"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_gather_elements_to_gather.cpp:375-409 + pipelines.cpp:480"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(GatherElementsFlatConverter));
            set.add(Box::new(GatherElementsOpConverter));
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

    fn gather_elements(
        ctx: &mut IrContext,
        body: BlockId,
        input: ValueId,
        indices: ValueId,
        out: NdType,
        axis: i64,
    ) -> OpId {
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(GATHER_ELEMENTS(), vec![input, indices], vec![out], body)
        };
        ctx.set_attr(
            op,
            "axis",
            Attribute::Int {
                value: axis,
                width: 64,
            },
        );
        op
    }

    /// @ConvertGatherElementsOnHAndTileToGather — the Tile pattern:
    /// Squeeze + Gather, the Tile erased by the local DCE.
    #[test]
    fn test_tile_to_gather() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let data = ctx.add_block_arg(body, ty(vec![1, 1, 5376, 80], ElemType::F16));
        let idx_in = ctx.add_block_arg(body, ty(vec![1, 1, 300, 1], ElemType::I32));
        let tile = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                TILE(),
                vec![idx_in],
                vec![ty(vec![1, 1, 300, 80], ElemType::I32)],
                body,
            )
        };
        ctx.set_attr(
            tile,
            "repeats_values",
            Attribute::IntArray(vec![1, 1, 1, 80]),
        );
        let tile_out = ctx.op(tile).results[0];
        let op = gather_elements(
            &mut ctx,
            body,
            data,
            tile_out,
            ty(vec![1, 1, 300, 80], ElemType::F16),
            2,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGatherElementsToGatherPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == GATHER_ELEMENTS()));
        assert!(!ops.iter().any(|&o| ctx.op(o).name == TILE()));
        let squeeze = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == SQUEEZE())
            .unwrap();
        assert_eq!(
            ctx.get_attr(squeeze, "axes_value"),
            Some(&Attribute::IntArray(vec![0, 1, 3]))
        );
        let gather = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == GATHER())
            .unwrap();
        assert_eq!(
            ctx.get_attr(gather, "axis_value").and_then(|a| a.as_int()),
            Some(2)
        );
        assert_eq!(
            ctx.value(ctx.op(gather).operands[1])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![300]
        );
    }

    /// @ConvertGatherElementsFlatToChunkedGather — the flat converter:
    /// [1, 128, 512, 1] axis 2 -> 2 chunks of 64 rows, the si32
    /// offsets const, the axis-0 concat.
    #[test]
    fn test_flat_chunked() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let data = ctx.add_block_arg(body, ty(vec![1, 128, 512, 1], ElemType::F16));
        let indices = ctx.add_block_arg(body, ty(vec![1, 128, 512, 1], ElemType::I32));
        let op = gather_elements(
            &mut ctx,
            body,
            data,
            indices,
            ty(vec![1, 128, 512, 1], ElemType::F16),
            2,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGatherElementsToGatherPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == GATHER_ELEMENTS()));
        let gathers: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == GATHER())
            .collect();
        assert_eq!(gathers.len(), 2);
        for g in &gathers {
            assert_eq!(
                ctx.get_attr(*g, "axis_value").and_then(|a| a.as_int()),
                Some(0)
            );
        }
        let adds: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == ADD())
            .collect();
        assert_eq!(adds.len(), 2);
        let concat = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .unwrap();
        assert_eq!(ctx.op(concat).operands.len(), 2);
        // the offsets const: [32768] si32 with row-offset values
        let offsets = ctx.defining_op(ctx.op(adds[0]).operands[1]).unwrap();
        assert_eq!(
            ctx.value(ctx.op(offsets).results[0])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![32768]
        );
        let bytes = ctx
            .get_attr(offsets, "content_bytes")
            .and_then(|a| a.as_byte_slice())
            .unwrap();
        assert_eq!(bytes.len(), 32768 * 4);
        assert_eq!(
            i32::from_le_bytes(bytes[512 * 4..512 * 4 + 4].try_into().unwrap()),
            512,
            "the second row's offset (element 512)"
        );
    }

    /// @NotConvertGatherElementsFlatSmallSize — the within-limit
    /// decline (128*128 = 16384 <= 32768).
    #[test]
    fn test_decline_small() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let data = ctx.add_block_arg(body, ty(vec![1, 128, 128, 1], ElemType::I32));
        let indices = ctx.add_block_arg(body, ty(vec![1, 128, 128, 1], ElemType::I32));
        let op = gather_elements(
            &mut ctx,
            body,
            data,
            indices,
            ty(vec![1, 128, 128, 1], ElemType::I32),
            2,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGatherElementsToGatherPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// @NotConvertGatherElementsToGatherAsDifferentAxis — the Tile
    /// pattern's axis gate.
    #[test]
    fn test_decline_axis_mismatch() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let data = ctx.add_block_arg(body, ty(vec![1, 1, 5376, 80], ElemType::F16));
        let idx_in = ctx.add_block_arg(body, ty(vec![1, 1, 1, 80], ElemType::I32));
        let tile = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(
                TILE(),
                vec![idx_in],
                vec![ty(vec![1, 1, 300, 80], ElemType::I32)],
                body,
            )
        };
        ctx.set_attr(
            tile,
            "repeats_values",
            Attribute::IntArray(vec![1, 1, 300, 1]),
        );
        let tile_out = ctx.op(tile).results[0];
        // axis 2 while the non-one dim of the TILE INPUT is 3
        let op = gather_elements(
            &mut ctx,
            body,
            data,
            tile_out,
            ty(vec![1, 1, 300, 80], ElemType::F16),
            2,
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertGatherElementsToGatherPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }
}
