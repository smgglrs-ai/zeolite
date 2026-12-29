//! IE.uniquify-branches — 1:1 from
//! `dialect/IE/transforms/passes/uniquify_branches.cpp` (1,113 lines).
//!
//! THE MILE-10 BAND OWNER (dump-pinned by probe-band10, the
//! band-attribution probe): the reference fires this pass at BOTH
//! AdjustLayout sites —
//!   * pipelines.cpp:224 (before swap-transpose-concat):
//!     AR 1494 -> 542 (-952, `MoveAffineReshapeBeforeSlice` — the
//!     conv-input slice branches);
//!   * pipelines.cpp:236 (after optimize-reorders/CSE):
//!     Reorder 3592 -> 735 (-2857, `MoveReorderBeforeSlice` — the
//!     reorder-per-slice-branch population collapses to one reorder
//!     before the sliced root);
//!
//! plus the third pinned site in the expansion builder (:116) and the
//! `IE::ReshapeOp::getCanonicalizationPatterns` the pass seeds its
//! pattern set with (reshape.cpp:230-234: FuseReshapes +
//! ConvertToAffineReshape).
//!
//! Pattern inventory (cpp:1070-1091 `UniquifyBranches::safeRunOnFunc`):
//! MoveExpandBeforeSlice, MoveReorderBeforeSlice,
//! MoveTransposeBeforeSlice, MovePermuteCastBeforeSlice,
//! MoveAffineReshapeBeforeSlice, MoveMemPermuteBeforeSlice,
//! MoveQuantizeCastBeforeSlice, MoveReorderBeforeSplit,
//! MoveReorderBeforeEltwiseOp, FuseChainedConvertsThroughSlices.
//!
//! QWEN ROUND-16 (the UPSTREAM SLICE-ORDER ROOT, f.19): the reference's
//! IE-exit down_proj band is [slices DESC][convs ASC] — pinned to THIS
//! pass (member 210) by the q16-tree + r3-tree band bisects (ASC
//! entering 210, DESC entering the 213 canonicalizer; 211/212 are
//! Reorder-only rewriters that cannot move slices). The mechanism:
//! MoveLayerBeforeSlice re-creates the whole slice band at the
//! ADVANCING builder point over getUsers() (the use list, newest user
//! first) — a band last-created ASC (unroll) re-creates DESC above the
//! untouched convs. Our translation re-anchored every re-slice at a
//! FIXED After(new_layer) — reversing the accumulation to ASC = the
//! staging-mirror root. The same advancing-anchor class is fixed in
//! the re-slice loop and FuseChainedConvertsThroughSlices (the eltwise
//! clone loop had it from its own round).

use crate::vpux::dialect::ie;
use crate::vpux::dialect::layout_info::{ie_op_layout_model, infer_layout_info, LayerLayoutInfo};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{
    parse_quantized_type, Dim, DimsOrder, ElemType, NdType, QuantStorage, Shape,
};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

fn slice(_ctx: &IrContext) -> OpName {
    OpName::new("IE", "Slice")
}

fn single_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.users(v).len() == 1
}

fn int_array(ctx: &IrContext, op: OpId, name: &str) -> Option<Vec<i64>> {
    ctx.get_attr(op, name)
        .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
}

/// IE/utils/slice_utils.cpp:35-47 `getSliceAxes` — the dims where the
/// slice size differs from the source shape.
fn get_slice_axes(ctx: &IrContext, slice_op: OpId) -> Vec<usize> {
    let src = ctx.op(slice_op).operands[0];
    let in_shape = ctx.value(src).ty.shape.raw().to_vec();
    let sizes = int_array(ctx, slice_op, "static_sizes").unwrap_or_default();
    let mut axes = Vec::new();
    for (dim_idx, &s) in sizes.iter().enumerate() {
        if in_shape[dim_idx] != s {
            axes.push(dim_idx);
        }
    }
    axes
}

/// uniquify_branches.cpp:41-56 `doesSliceAndPermutationModifySameAxis` —
/// the permutation's dim at each slice axis's position: if the axis is
/// moved, the slice and the permutation touch the same data.
fn does_slice_and_permutation_modify_same_axis(perm: &DimsOrder, slice_axes: &[usize]) -> bool {
    let order: Vec<i64> = (0..perm.num_dims())
        .filter_map(|idx| perm.dim_at(idx).ok().map(|d| d.ind()))
        .collect();
    slice_axes
        .iter()
        .any(|&axis| order.get(axis).map(|&o| o as usize) != Some(axis))
}

/// The 61-op IE::EltwiseOp trait set (tblgen: ops/activation.td,
/// arithmetic.td, bitwise.td, comparison.td, eltwise.td, logical.td —
/// every `IE_EltwiseOp` attachment).
fn is_eltwise_op(name: &OpName) -> bool {
    if name.dialect != "IE" {
        return false;
    }
    matches!(
        name.op.as_str(),
        // activation.td
        "Elu" | "Gelu" | "HSigmoid" | "HSwish" | "LeakyRelu" | "Mish" | "PRelu" | "ReLU"
            | "Selu" | "Sigmoid" | "SoftPlus" | "SoftSign" | "Swish"
            // arithmetic.td
            | "Abs" | "Acos" | "Acosh" | "Asin" | "Asinh" | "Atan" | "Atanh" | "Ceiling"
            | "Clamp" | "Cos" | "Cosh" | "Erf" | "ErfInv" | "Exp" | "Floor" | "Log"
            | "Negative" | "Round" | "Sign" | "Sin" | "Sinh" | "Sqrt" | "Tan" | "Tanh"
            // bitwise.td
            | "BitwiseAnd" | "BitwiseNot" | "BitwiseOr" | "BitwiseXor" | "BitwiseRightShift"
            | "BitwiseLeftShift"
            // comparison.td
            | "Equal" | "Greater" | "GreaterEqual" | "Less" | "LessEqual" | "NotEqual"
            | "IsInf" | "IsFinite"
            // eltwise.td
            | "Add" | "Divide" | "FloorMod" | "Maximum" | "Minimum" | "Mod" | "Multiply"
            | "Power" | "ScaleShift" | "SquaredDifference" | "Subtract"
            // logical.td
            | "And" | "LogicalNot" | "LogicalOr" | "LogicalXor"
    )
}

/// The `MoveLayerBeforeSlice<ConcreteOp>` template (cpp:63-186) — one
/// struct, the virtuals dispatched on the ConcreteOp kind.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    Expand,
    Reorder,
    Transpose,
    PermuteCast,
    AffineReshape,
    MemPermute,
    QuantizeCast,
}

impl LayerKind {
    fn op_name(self) -> OpName {
        let op = match self {
            LayerKind::Expand => "Expand",
            LayerKind::Reorder => "Reorder",
            LayerKind::Transpose => "Transpose",
            LayerKind::PermuteCast => "PermuteCast",
            LayerKind::AffineReshape => "AffineReshape",
            LayerKind::MemPermute => "MemPermute",
            LayerKind::QuantizeCast => "QuantizeCast",
        };
        OpName::new("IE", op)
    }
}

struct MoveLayerBeforeSlice {
    kind: LayerKind,
}

/// IE::isTrivialReorder (IE/utils/permute_utils.cpp:41-47 + the
/// utils/permute_utils.cpp:120-129 overload): the two orders' non-1
/// dim sequences agree.
fn is_trivial_reorder_orders(in_order: &DimsOrder, out_order: &DimsOrder, shape: &[i64]) -> bool {
    let strip = |order: &DimsOrder| -> Vec<i64> {
        order
            .to_permutation()
            .iter()
            .filter(|&d| shape[d.0 as usize] != 1)
            .map(|d| d.0)
            .collect()
    };
    strip(in_order) == strip(out_order)
}

/// `DimsOrder::fromAffineMap(transpose order)` on this substrate (the
/// pinned equivalence from transpose_to_permute_cast.rs:30-36).
fn transpose_order_dims(ctx: &IrContext, op: OpId) -> Result<DimsOrder, String> {
    let order_perm = ie::transpose_get_order(ctx, op)?;
    DimsOrder::from_permutation(
        &order_perm
            .iter()
            .map(|&p| Dim::unchecked(p))
            .collect::<Vec<_>>(),
    )
}

fn mem_perm_of(ctx: &IrContext, op: OpId) -> Option<DimsOrder> {
    crate::vpux::passes::propagate_mem_permute_through_softmax::parse_order_attr(
        ctx.get_attr(op, "mem_perm")?,
    )
}

fn dst_order_of(ctx: &IrContext, op: OpId) -> Option<DimsOrder> {
    crate::vpux::passes::propagate_mem_permute_through_softmax::parse_order_attr(
        ctx.get_attr(op, "dst_order")?,
    )
}

/// IE/utils/permute_infer.cpp:14-69
/// `inferPermuteReturnTypeComponents` — the shared translation
/// (mem_permute_result_type: outMemShape = applyPerm(inMemShape,
/// memPerm); outShape = dstOrder.toLogicalOrder).
fn infer_permute_return_type(
    in_ty: &NdType,
    mem_perm: &DimsOrder,
    dst_order: &DimsOrder,
) -> NdType {
    crate::vpux::passes::propagate_mem_permute_through_softmax::mem_permute_result_type(
        in_ty, dst_order, mem_perm,
    )
}

/// mem_permute_processing.rs:675 `inferDimAfterPermutation`.
fn infer_dim_after_permutation(
    dim: Dim,
    in_order: &DimsOrder,
    dst_order: &DimsOrder,
    mem_perm: &DimsOrder,
) -> Dim {
    // the dim's memory position in the input, moved by the perm, then
    // read through the dst order
    let in_pos = in_order.dim_pos(dim).unwrap_or(0);
    let mem_dim = mem_perm.dim_at(in_pos).unwrap_or(Dim::unchecked(0));
    Dim::unchecked(dst_order.dim_pos(mem_dim).unwrap_or(0) as i64)
}

impl MoveLayerBeforeSlice {
    /// The template's `doesSliceAndLayerOpModifySameAxis` virtual.
    fn does_slice_and_layer_op_modify_same_axis(
        &self,
        ctx: &IrContext,
        slice_op: OpId,
        slice_axes: &[usize],
        layer_op: OpId,
    ) -> Result<bool, String> {
        let src = ctx.op(slice_op).operands[0];
        let sizes = int_array(ctx, slice_op, "static_sizes").unwrap_or_default();
        match self.kind {
            // MoveExpandBeforeSlice (cpp:260-276)
            LayerKind::Expand => {
                let expanded_shape = ctx
                    .value(ctx.op(layer_op).results[0])
                    .ty
                    .shape
                    .raw()
                    .to_vec();
                Ok(slice_axes
                    .iter()
                    .any(|&axis| sizes[axis] != expanded_shape[axis]))
            }
            // MoveReorderBeforeSlice (cpp:319-352) — always false (the
            // worked 2x2 memory example)
            LayerKind::Reorder => Ok(false),
            // MoveTransposeBeforeSlice (cpp:409-420)
            LayerKind::Transpose => {
                let perm = transpose_order_dims(ctx, layer_op)?;
                let src_order = ctx.value(src).ty.order;
                let mem_slice_axes: Vec<usize> = slice_axes
                    .iter()
                    .map(|&la| src_order.dim_pos(Dim::unchecked(la as i64)).unwrap_or(0))
                    .collect();
                Ok(does_slice_and_permutation_modify_same_axis(
                    &perm,
                    &mem_slice_axes,
                ))
            }
            // MovePermuteCastBeforeSlice (cpp:490-501) /
            // MoveMemPermuteBeforeSlice (cpp:721-732)
            LayerKind::PermuteCast | LayerKind::MemPermute => {
                let mem_perm = mem_perm_of(ctx, layer_op)
                    .ok_or_else(|| format!("{} without mem_perm", self.kind.op_name()))?;
                let src_order = ctx.value(src).ty.order;
                let mem_slice_axes: Vec<usize> = slice_axes
                    .iter()
                    .map(|&la| src_order.dim_pos(Dim::unchecked(la as i64)).unwrap_or(0))
                    .collect();
                Ok(does_slice_and_permutation_modify_same_axis(
                    &mem_perm,
                    &mem_slice_axes,
                ))
            }
            // MoveAffineReshapeBeforeSlice (cpp:568-640)
            LayerKind::AffineReshape => {
                if slice_axes.len() != 1 {
                    return Ok(true);
                }
                let slice_axis = slice_axes[0];
                let in_ty = ctx.value(src).ty.clone();
                let dim_order = in_ty.order;
                let shape = in_ty.shape.raw().to_vec();
                let highest_dim =
                    crate::vpux::ir::types::get_highest_non_trivial_dim(&in_ty.shape, &dim_order)
                        .unwrap_or(Dim::unchecked(0));
                if highest_dim.ind() as usize == slice_axis {
                    return Ok(false);
                }
                let dim_mapping = ie::ar_dim_mapping(ctx, layer_op)?;
                let mapped_slice_dims = &dim_mapping[slice_axis];
                if mapped_slice_dims.len() <= 1 {
                    return Ok(true);
                }
                for (i, groups) in dim_mapping.iter().enumerate() {
                    if i == slice_axis {
                        continue;
                    }
                    if groups.len() != 1 {
                        return Ok(true);
                    }
                }
                let out_shape = ctx
                    .value(ctx.op(layer_op).results[0])
                    .ty
                    .shape
                    .raw()
                    .to_vec();
                let mut sub_dim_product = 1i64;
                for &d in mapped_slice_dims.iter().skip(1) {
                    sub_dim_product *= out_shape[d as usize];
                }
                let _ = shape;
                if sizes[slice_axis] % sub_dim_product != 0 {
                    return Ok(true);
                }
                Ok(false)
            }
            // MoveQuantizeCastBeforeSlice (cpp:747-767)
            LayerKind::QuantizeCast => {
                let check = |v: ValueId| -> bool {
                    let ty = &ctx.value(v).ty;
                    match ty.quant.as_deref() {
                        Some(crate::vpux::ir::types::QuantizedType::UniformPerAxis {
                            quantized_dim,
                            ..
                        }) => slice_axes.contains(&(*quantized_dim as usize)),
                        _ => false,
                    }
                };
                let in_v = ctx.op(layer_op).operands[0];
                let out_v = ctx.op(layer_op).results[0];
                Ok(check(in_v) || check(out_v))
            }
        }
    }

    /// The `sameAttributes` virtual.
    fn same_attributes(&self, ctx: &IrContext, layer_op: OpId, curr_layer_op: OpId) -> bool {
        let attr = |op: OpId, name: &str| ctx.get_attr(op, name).cloned();
        match self.kind {
            LayerKind::Expand => {
                attr(layer_op, "pads_begin") == attr(curr_layer_op, "pads_begin")
                    && attr(layer_op, "pads_end") == attr(curr_layer_op, "pads_end")
            }
            LayerKind::Reorder => attr(layer_op, "dst_order") == attr(curr_layer_op, "dst_order"),
            LayerKind::Transpose => attr(layer_op, "order") == attr(curr_layer_op, "order"),
            LayerKind::PermuteCast | LayerKind::MemPermute => {
                attr(layer_op, "dst_order") == attr(curr_layer_op, "dst_order")
                    && attr(layer_op, "mem_perm") == attr(curr_layer_op, "mem_perm")
            }
            LayerKind::AffineReshape => {
                attr(layer_op, "dim_mapping") == attr(curr_layer_op, "dim_mapping")
                    && attr(layer_op, "shape_value") == attr(curr_layer_op, "shape_value")
            }
            LayerKind::QuantizeCast => {
                attr(layer_op, "dst_elem_type") == attr(curr_layer_op, "dst_elem_type")
            }
        }
    }

    /// The `isBeneficialTransformation` virtual (default true; the
    /// Reorder cpp:354-386 and QuantizeCast cpp:769-785 overrides).
    fn is_beneficial_transformation(
        &self,
        ctx: &IrContext,
        slice_op: OpId,
        layer_op: OpId,
        siblings: &[OpId],
    ) -> Result<bool, String> {
        match self.kind {
            LayerKind::Reorder => {
                // :359-368 — trivial (PermuteCast-class) sibling
                // reorders cost nothing
                let mut parallel_reorders_total_size = 0i64;
                for &reorder in siblings {
                    let trivial = {
                        let in_order = ctx.value(ctx.op(reorder).operands[0]).ty.order;
                        let out_ty = ctx.value(ctx.op(reorder).results[0]).ty.clone();
                        let shape = ctx
                            .value(ctx.op(reorder).operands[0])
                            .ty
                            .shape
                            .raw()
                            .to_vec();
                        is_trivial_reorder_orders(&in_order, &out_ty.order, &shape)
                    };
                    if !trivial {
                        parallel_reorders_total_size +=
                            ctx.value(ctx.op(reorder).results[0]).ty.total_alloc_size() as i64;
                    }
                }
                let root = ctx.op(slice_op).operands[0];
                let src_order = ctx.value(root).ty.order;
                let dst_order = ctx.value(ctx.op(layer_op).results[0]).ty.order;
                let root_shape = ctx.value(root).ty.shape.raw().to_vec();
                let new_reorder_size =
                    if is_trivial_reorder_orders(&src_order, &dst_order, &root_shape) {
                        0
                    } else {
                        ctx.value(root).ty.total_alloc_size() as i64
                    };
                Ok(new_reorder_size <= parallel_reorders_total_size)
            }
            // #E168219 — only beneficial for quantile storage
            LayerKind::QuantizeCast => {
                let dst = ctx
                    .get_attr(layer_op, "dst_elem_type")
                    .and_then(|a| a.as_str().map(|s| s.to_string()))
                    .unwrap_or_default();
                Ok(matches!(
                    parse_quantized_type(&dst).ok().and_then(|q| match q {
                        crate::vpux::ir::types::QuantizedType::Uniform { storage, .. }
                        | crate::vpux::ir::types::QuantizedType::UniformPerAxis {
                            storage, ..
                        } => {
                            Some(storage)
                        }
                        crate::vpux::ir::types::QuantizedType::Quantile { storage, .. } => {
                            Some(storage.clone())
                        }
                    }),
                    Some(QuantStorage::Quantile(_))
                ))
            }
            _ => Ok(true),
        }
    }

    /// The `isLegalTransformation` virtual (cpp:88-105 default; the
    /// PermuteCast :487-505 and AffineReshape :543-566 overrides).
    fn is_legal_transformation(
        &self,
        ctx: &IrContext,
        slice_op: OpId,
        layer_op: OpId,
        siblings: &[OpId],
    ) -> Result<bool, String> {
        let slice_axes = get_slice_axes(ctx, slice_op);
        if self.does_slice_and_layer_op_modify_same_axis(ctx, slice_op, &slice_axes, layer_op)? {
            return Ok(false);
        }
        if !self.is_beneficial_transformation(ctx, slice_op, layer_op, siblings)? {
            return Ok(false);
        }
        match self.kind {
            LayerKind::PermuteCast => {
                // :494-501 — isTrivialPermute(srcMemShape, memPerm)
                let src = ctx.op(slice_op).operands[0];
                let src_mem = ctx.value(src).ty.mem_shape();
                let mem_perm = mem_perm_of(ctx, layer_op)
                    .ok_or_else(|| "PermuteCast without mem_perm".to_string())?;
                let perm: Vec<i64> = (0..mem_perm.num_dims())
                    .filter_map(|i| mem_perm.dim_at(i).ok().map(|d| d.ind()))
                    .collect();
                Ok(crate::vpux::passes::canonicalizer::is_trivial_permute(
                    &src_mem, &perm,
                ))
            }
            LayerKind::AffineReshape => {
                // :547-553 — doAffineInputAndOutputShapesMismatch
                let out_ty = ctx.value(ctx.op(layer_op).results[0]).ty.clone();
                let out_shape = out_ty.shape.raw().to_vec();
                let dim_mapping = ie::ar_dim_mapping(ctx, layer_op)?;
                let slice_axes = get_slice_axes(ctx, slice_op);
                let mapped_slice_dim = &dim_mapping[slice_axes[0]];
                let slice_dim = mapped_slice_dim[0];
                let in_shape = ctx
                    .value(ctx.op(slice_op).operands[0])
                    .ty
                    .shape
                    .raw()
                    .to_vec();
                let rest_size: i64 =
                    out_shape.iter().product::<i64>() / out_shape[slice_dim as usize];
                if in_shape.iter().product::<i64>() % rest_size != 0 {
                    return Ok(false);
                }
                // :555-566 — every Slice branch sharing this root must
                // map its offset exactly onto the hoisted output
                // coordinate
                if slice_axes.len() != 1 {
                    return Ok(false);
                }
                let slice_axis = slice_axes[0];
                let slice_dim = Dim::unchecked(dim_mapping[slice_axis][0]);
                let new_sizes = int_array(ctx, layer_op, "shape_value").unwrap_or_default();
                let new_size_for_dim = new_sizes[slice_dim.ind() as usize];
                let slice_size_val =
                    int_array(ctx, slice_op, "static_sizes").unwrap_or_default()[slice_axis];
                if slice_size_val == 0 {
                    return Ok(false);
                }
                let root = ctx.op(slice_op).operands[0];
                for user in ctx.users(root) {
                    if ctx.op(user).name != slice(ctx) {
                        continue;
                    }
                    let sibling_offset =
                        int_array(ctx, user, "static_offsets").unwrap_or_default()[slice_axis];
                    if (sibling_offset * new_size_for_dim) % slice_size_val != 0 {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(true),
        }
    }

    /// The `createNewLayerOp` virtual (cpp:188-199 default clone; the
    /// AffineReshape :642-664 override).
    fn create_new_layer_op(
        &self,
        rw: &mut PatternRewriter,
        layer_op: OpId,
        slice_op: OpId,
    ) -> Result<OpId, String> {
        let ctx = &*rw.ctx;
        let source = ctx.op(slice_op).operands[0];
        let src_ty = ctx.value(source).ty.clone();
        let layer_in_ty = ctx.value(ctx.op(layer_op).operands[0]).ty.clone();
        let out_ty = match self.kind {
            LayerKind::Expand => {
                let pads_begin = int_array(ctx, layer_op, "pads_begin").unwrap_or_default();
                let pads_end = int_array(ctx, layer_op, "pads_end").unwrap_or_default();
                let mut shape = src_ty.shape.raw().to_vec();
                for (i, s) in shape.iter_mut().enumerate() {
                    *s += pads_begin[i] + pads_end[i];
                }
                NdType::new(
                    Shape(shape),
                    src_ty.order,
                    src_ty.elem_type,
                    src_ty.mem_kind,
                )
            }
            LayerKind::Reorder => {
                let dst_order = dst_order_of(ctx, layer_op)
                    .ok_or_else(|| "Reorder without dst_order".to_string())?;
                let mut ty = src_ty.clone();
                ty.order = dst_order;
                ty.strides = None;
                ty
            }
            LayerKind::Transpose => {
                let order = ie::transpose_get_order(ctx, layer_op)?;
                let in_shape = src_ty.shape.raw().to_vec();
                let shape: Vec<i64> = order.iter().map(|&o| in_shape[o as usize]).collect();
                NdType::new(
                    Shape(shape),
                    src_ty.order,
                    src_ty.elem_type,
                    src_ty.mem_kind,
                )
            }
            LayerKind::PermuteCast | LayerKind::MemPermute => {
                let mem_perm = mem_perm_of(ctx, layer_op)
                    .ok_or_else(|| format!("{} without mem_perm", self.kind.op_name()))?;
                let dst_order = dst_order_of(ctx, layer_op)
                    .ok_or_else(|| format!("{} without dst_order", self.kind.op_name()))?;
                infer_permute_return_type(&src_ty, &mem_perm, &dst_order)
            }
            LayerKind::QuantizeCast => {
                let dst = ctx
                    .get_attr(layer_op, "dst_elem_type")
                    .and_then(|a| a.as_str().map(|s| s.to_string()))
                    .ok_or_else(|| "QuantizeCast without dst_elem_type".to_string())?;
                let quant = parse_quantized_type(&dst)
                    .map_err(|e| format!("QuantizeCast dst_elem_type '{dst}': {e}"))?;
                src_ty.with_quant(std::rc::Rc::new(quant))
            }
            // cpp:642-664 — the AR-specific clone: the slice dim's
            // output size recomputed over the FULL root
            LayerKind::AffineReshape => {
                let out_ty = ctx.value(ctx.op(layer_op).results[0]).ty.clone();
                let out_shape = out_ty.shape.raw().to_vec();
                let dim_mapping = ie::ar_dim_mapping(ctx, layer_op)?;
                let slice_axes = get_slice_axes(ctx, slice_op);
                let slice_dim = dim_mapping[slice_axes[0]][0];
                let in_shape = src_ty.shape.raw().to_vec();
                let rest_size: i64 =
                    out_shape.iter().product::<i64>() / out_shape[slice_dim as usize];
                let mut new_out_shape = out_shape;
                new_out_shape[slice_dim as usize] = in_shape.iter().product::<i64>() / rest_size;
                NdType::new(
                    Shape(new_out_shape),
                    out_ty.order,
                    out_ty.elem_type,
                    out_ty.mem_kind,
                )
            }
        };
        let _ = layer_in_ty;
        let loc = ctx.op(layer_op).loc.clone().unwrap_or_default();
        let pos = match ctx.defining_op(source) {
            Some(def) => InsertPos::After(def),
            None => InsertPos::BlockStart(ctx.op(slice_op).block.unwrap()),
        };
        let layer_attrs = ctx.op(layer_op).attrs.clone();
        let new_op = crate::vpux::ir::create_op_at(
            rw.ctx,
            self.kind.op_name(),
            vec![source],
            vec![out_ty.clone()],
            Some(loc),
            pos,
        );
        // carry the layer's own attributes onto the clone (the C++
        // rewriter.clone copies them all); the AR override re-stamps
        // shape_value at the FULL-root shape (cpp:663)
        for (name, value) in layer_attrs {
            if name == "shape_value" && self.kind == LayerKind::AffineReshape {
                continue;
            }
            rw.ctx.set_attr(new_op, &name, value);
        }
        if self.kind == LayerKind::AffineReshape {
            rw.ctx.set_attr(
                new_op,
                "shape_value",
                Attribute::IntArray(out_ty.shape.raw().to_vec()),
            );
        }
        Ok(new_op)
    }

    /// The `getNewSizes` virtual.
    fn get_new_sizes(
        &self,
        ctx: &IrContext,
        slice_op: OpId,
        layer_op: OpId,
    ) -> Result<Vec<i64>, String> {
        let sizes = int_array(ctx, slice_op, "static_sizes").unwrap_or_default();
        match self.kind {
            // cpp:278-289
            LayerKind::Expand => {
                let begin = int_array(ctx, layer_op, "pads_begin").unwrap_or_default();
                let end = int_array(ctx, layer_op, "pads_end").unwrap_or_default();
                let expanded_shape = ctx
                    .value(ctx.op(layer_op).results[0])
                    .ty
                    .shape
                    .raw()
                    .to_vec();
                Ok((0..expanded_shape.len())
                    .map(|i| begin[i] + sizes[i] + end[i])
                    .collect())
            }
            LayerKind::Reorder | LayerKind::QuantizeCast => Ok(sizes),
            // cpp:433-443
            LayerKind::Transpose => {
                let perm = transpose_order_dims(ctx, layer_op)?;
                let origin_order: Vec<i64> = (0..perm.num_dims())
                    .filter_map(|idx| perm.dim_at(idx).ok().map(|d| d.ind()))
                    .collect();
                Ok(origin_order.iter().map(|&o| sizes[o as usize]).collect())
            }
            LayerKind::PermuteCast | LayerKind::MemPermute => {
                let in_ty = ctx.value(ctx.op(layer_op).operands[0]).ty.clone();
                let mem_perm = mem_perm_of(ctx, layer_op)
                    .ok_or_else(|| format!("{} without mem_perm", self.kind.op_name()))?;
                let dst_order = dst_order_of(ctx, layer_op)
                    .ok_or_else(|| format!("{} without dst_order", self.kind.op_name()))?;
                Ok(infer_permute_return_type(&in_ty, &mem_perm, &dst_order)
                    .shape
                    .raw()
                    .to_vec())
            }
            LayerKind::AffineReshape => {
                Ok(int_array(ctx, layer_op, "shape_value").unwrap_or_default())
            }
        }
    }

    /// The `getNewOffsets` virtual (default cpp:201-204; the
    /// PermuteCast :507-520 and AffineReshape :695-728 overrides).
    fn get_new_offsets(
        &self,
        ctx: &IrContext,
        slice_op: OpId,
        slice_axes: &[usize],
        layer_op: OpId,
    ) -> Result<Vec<i64>, String> {
        match self.kind {
            LayerKind::PermuteCast => {
                let input = ctx.op(layer_op).operands[0];
                let permute_cast_input_order = ctx.value(input).ty.order;
                let permute_cast_output_order = dst_order_of(ctx, layer_op)
                    .ok_or_else(|| "PermuteCast without dst_order".to_string())?;
                let mem_perm = mem_perm_of(ctx, layer_op)
                    .ok_or_else(|| "PermuteCast without mem_perm".to_string())?;
                let old_offsets = int_array(ctx, slice_op, "static_offsets").unwrap_or_default();
                let mut new_offsets = vec![0i64; old_offsets.len()];
                for (idx, &off) in old_offsets.iter().enumerate() {
                    let out_dim = infer_dim_after_permutation(
                        Dim::unchecked(idx as i64),
                        &permute_cast_input_order,
                        &permute_cast_output_order,
                        &mem_perm,
                    );
                    new_offsets[out_dim.ind() as usize] = off;
                }
                Ok(new_offsets)
            }
            LayerKind::AffineReshape => {
                if slice_axes.len() != 1 {
                    return Err(format!(
                        "Unexpected slice axes for {}",
                        ctx.op(slice_op).name
                    ));
                }
                let slice_axis = slice_axes[0];
                let slice_offset = int_array(ctx, slice_op, "static_offsets").unwrap_or_default();
                let slice_size = int_array(ctx, slice_op, "static_sizes").unwrap_or_default();
                let slice_offset_val = slice_offset[slice_axis];
                let slice_size_val = slice_size[slice_axis];
                let dim_mapping = ie::ar_dim_mapping(ctx, layer_op)?;
                let slice_dim = Dim::unchecked(dim_mapping[slice_axis][0]);
                let new_sizes = int_array(ctx, layer_op, "shape_value").unwrap_or_default();
                let new_size_for_dim = new_sizes[slice_dim.ind() as usize];
                if slice_size_val <= 0 {
                    return Err(format!(
                        "Slice size cannot be zero for {}",
                        ctx.op(slice_op).name
                    ));
                }
                if (slice_offset_val * new_size_for_dim) % slice_size_val != 0 {
                    return Err(format!(
                        "Non-exact offset mapping for {}: offset={}, newSize={}, sliceSize={}",
                        ctx.op(slice_op).name,
                        slice_offset_val,
                        new_size_for_dim,
                        slice_size_val
                    ));
                }
                let new_slice_offset = (slice_offset_val * new_size_for_dim) / slice_size_val;
                let mut new_offsets = vec![0i64; new_sizes.len()];
                new_offsets[slice_dim.ind() as usize] = new_slice_offset;
                Ok(new_offsets)
            }
            _ => Ok(int_array(ctx, slice_op, "static_offsets").unwrap_or_default()),
        }
    }

    /// cpp:108-186 `MoveLayerBeforeSlice::matchAndRewrite`.
    fn run(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &*rw.ctx;
        if ctx.op(op).name != self.kind.op_name() {
            return Ok(false);
        }
        let layer_input = ctx.op(op).operands[0];
        let Some(maybe_slice_op) = ctx.defining_op(layer_input) else {
            return Ok(false);
        };
        if ctx.op(maybe_slice_op).name != slice(ctx) {
            return Ok(false);
        }

        let root = ctx.op(maybe_slice_op).operands[0];
        let root_users = ctx.users(root);

        // :112-118 — hasAnotherSlice
        if !root_users
            .iter()
            .any(|&u| u != maybe_slice_op && ctx.op(u).name == slice(ctx))
        {
            return Ok(false);
        }

        // :126-155 — every root user is either a non-Slice (free) or a
        // same-sized single-use Slice feeding the same-attribute layer
        let mut sibling_layer_ops = Vec::new();
        let ref_sizes = ctx.get_attr(maybe_slice_op, "static_sizes").cloned();
        for &user in &root_users {
            if ctx.op(user).name != slice(ctx) {
                continue;
            }
            if !single_use(ctx, ctx.op(user).results[0]) {
                return Ok(false);
            }
            if ctx.get_attr(user, "static_sizes").cloned() != ref_sizes {
                return Ok(false);
            }
            let curr_layer_op = ctx.users(ctx.op(user).results[0])[0];
            if ctx.op(curr_layer_op).name != self.kind.op_name() {
                return Ok(false);
            }
            sibling_layer_ops.push(curr_layer_op);
            if !self.same_attributes(ctx, op, curr_layer_op) {
                return Ok(false);
            }
        }

        if !self.is_legal_transformation(ctx, maybe_slice_op, op, &sibling_layer_ops)? {
            return Ok(false);
        }

        // :157-184 — hoist one layer over the root, re-slice per branch.
        // ROUND-16 ROOT FIX (the upstream slice-order divergence, f.18
        // entry 1 / f.19): the cpp pins the rewriter's insertion point
        // ONCE (setInsertionPointAfterValue, :191-192) and the MLIR
        // OpBuilder point ADVANCES past every IE::SliceOp::create — the
        // re-created band accumulates in getUsers() iteration order =
        // the use list, most-recently-added user first (mod.rs keeps
        // the same newest-first order) — the band last-created ASC
        // (unroll) iterates DESC and lands DESC, ABOVE the untouched
        // convs: the golden's [slices DESC][convs ASC] layout. A FIXED
        // After(new_layer_op) anchor every branch REVERSES the
        // accumulation (band ASC) — the staging-mirror root.
        let new_layer_op = self.create_new_layer_op(rw, op, maybe_slice_op)?;
        let new_sizes = self.get_new_sizes(rw.ctx, maybe_slice_op, op)?;
        let slice_axes = get_slice_axes(rw.ctx, maybe_slice_op);
        let new_layer_out = rw.ctx.op(new_layer_op).results[0];
        let out_ty = rw.ctx.value(new_layer_out).ty.clone();
        let mut insert_after = new_layer_op;
        for &user in &root_users {
            if rw.ctx.op(user).name != slice(rw.ctx) {
                continue;
            }
            let curr_layer_op = rw.ctx.users(rw.ctx.op(user).results[0])[0];
            let new_offsets = self.get_new_offsets(rw.ctx, user, &slice_axes, curr_layer_op)?;
            let new_slice_ty = NdType::new(
                Shape(new_sizes.clone()),
                out_ty.order,
                out_ty.elem_type,
                out_ty.mem_kind,
            );
            let loc = rw.ctx.op(user).loc.clone().unwrap_or_default();
            let new_slice = crate::vpux::ir::create_op_at(
                rw.ctx,
                slice(rw.ctx),
                vec![new_layer_out],
                vec![new_slice_ty],
                Some(loc),
                InsertPos::After(insert_after),
            );
            insert_after = new_slice;
            rw.ctx.set_attr(
                new_slice,
                "static_offsets",
                Attribute::IntArray(new_offsets),
            );
            rw.ctx.set_attr(
                new_slice,
                "static_sizes",
                Attribute::IntArray(new_sizes.clone()),
            );
            let res = rw.ctx.op(new_slice).results[0];
            rw.replace_op(curr_layer_op, &[res]);
        }
        Ok(true)
    }
}

impl RewritePattern for MoveLayerBeforeSlice {
    fn name(&self) -> &'static str {
        match self.kind {
            LayerKind::Expand => "MoveExpandBeforeSlice",
            LayerKind::Reorder => "MoveReorderBeforeSlice",
            LayerKind::Transpose => "MoveTransposeBeforeSlice",
            LayerKind::PermuteCast => "MovePermuteCastBeforeSlice",
            LayerKind::AffineReshape => "MoveAffineReshapeBeforeSlice",
            LayerKind::MemPermute => "MoveMemPermuteBeforeSlice",
            LayerKind::QuantizeCast => "MoveQuantizeCastBeforeSlice",
        }
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/uniquify_branches.cpp (the MoveLayerBeforeSlice template)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.kind.op_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        self.run(op, rw)
    }
}

/// cpp:782-851 `MoveReorderBeforeSplit`.
struct MoveReorderBeforeSplit;

impl RewritePattern for MoveReorderBeforeSplit {
    fn name(&self) -> &'static str {
        "MoveReorderBeforeSplit"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/uniquify_branches.cpp:782-851"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Reorder"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &*rw.ctx;
        if ctx.op(op).name != OpName::new("IE", "Reorder") {
            return Ok(false);
        }
        let input = ctx.op(op).operands[0];
        let Some(split_op) = ctx.defining_op(input) else {
            return Ok(false);
        };
        if ctx.op(split_op).name != OpName::new("IE", "Split") {
            return Ok(false);
        }
        let split_results = ctx.op(split_op).results.clone();
        for &res in &split_results {
            if !single_use(ctx, res) {
                return Ok(false);
            }
            let curr = ctx.users(res)[0];
            let same = ctx.op(curr).name == OpName::new("IE", "Reorder")
                && single_use(ctx, ctx.op(curr).results[0])
                && ctx.get_attr(op, "dst_order") == ctx.get_attr(curr, "dst_order");
            if !same {
                return Ok(false);
            }
        }
        // :814-824 — beneficial when the split axis moves to a LOWER
        // memory dim after the reorder
        let axis_ind = ctx
            .get_attr(split_op, "axis")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        let reorder_in_order = ctx.value(input).ty.order;
        let reorder_out_order = ctx.value(ctx.op(op).results[0]).ty.order;
        let mem_pos_in = reorder_in_order
            .to_mem_dim(Dim::unchecked(axis_ind))
            .map(|d| d.ind())
            .unwrap_or(0);
        let mem_pos_out = reorder_out_order
            .to_mem_dim(Dim::unchecked(axis_ind))
            .map(|d| d.ind())
            .unwrap_or(0);
        if mem_pos_in < mem_pos_out {
            return Ok(false);
        }

        let split_input = ctx.op(split_op).operands[0];
        let dst_order = dst_order_of(ctx, op).ok_or("Reorder without dst_order")?;
        let loc = ctx.op(split_op).loc.clone().unwrap_or_default();
        let split_attrs = ctx.op(split_op).attrs.clone();
        let new_reorder = ie::create_reorder(
            rw.ctx,
            InsertPos::Before(split_op),
            &loc,
            split_input,
            dst_order,
        );
        let reorder_out = rw.ctx.op(new_reorder).results[0];
        let num_results = split_results.len();
        let out_tys: Vec<NdType> = (0..num_results)
            .map(|i| {
                let r = split_results[i];
                let mut ty = rw.ctx.value(r).ty.clone();
                ty.order = dst_order;
                ty.strides = None;
                ty
            })
            .collect();
        let new_split = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("IE", "Split"),
            vec![reorder_out],
            out_tys,
            Some(loc),
            InsertPos::After(new_reorder),
        );
        for (name, value) in split_attrs {
            rw.ctx.set_attr(new_split, &name, value);
        }
        for (i, &res) in split_results.iter().enumerate() {
            let new_res = rw.ctx.op(new_split).results[i];
            let reorder = rw.ctx.users(res)[0];
            rw.replace_op(reorder, &[new_res]);
        }
        Ok(true)
    }
}

/// cpp:873-948 `MoveReorderBeforeEltwiseOp` — the Sin/Cos diagram: N
/// unary eltwise ops each followed by the SAME reorder become one
/// reorder before the group.
struct MoveReorderBeforeEltwiseOp;

impl RewritePattern for MoveReorderBeforeEltwiseOp {
    fn name(&self) -> &'static str {
        "MoveReorderBeforeEltwiseOp"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/uniquify_branches.cpp:873-948"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Reorder"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &*rw.ctx;
        if ctx.op(op).name != OpName::new("IE", "Reorder") {
            return Ok(false);
        }
        let layer_input = ctx.op(op).operands[0];
        let Some(eltwise_op) = ctx.defining_op(layer_input) else {
            return Ok(false);
        };
        // :899-909 isValidEltwiseOp
        let is_valid_eltwise = |o: OpId| -> bool {
            let od = ctx.op(o);
            od.operands.len() == 1
                && od.results.len() == 1
                && single_use(ctx, od.results[0])
                && ctx.value(od.operands[0]).ty.order == ctx.value(od.results[0]).ty.order
                && is_eltwise_op(&od.name)
        };
        if !is_valid_eltwise(eltwise_op) {
            return Ok(false);
        }

        let ref_in_order = ctx.value(layer_input).ty.order;
        let ref_out_order = ctx.value(ctx.op(op).results[0]).ty.order;
        let eltwise_in = ctx.op(eltwise_op).operands[0];
        let Some(parent_op) = ctx.defining_op(eltwise_in) else {
            return Ok(false);
        };
        let mut eltwise_ops = Vec::new();
        let mut reorder_ops = Vec::new();
        for &eltwise_user in &ctx.users(eltwise_in) {
            if !is_valid_eltwise(eltwise_user) {
                return Ok(false);
            }
            let reorder_user = ctx.users(ctx.op(eltwise_user).results[0])[0];
            if ctx.op(reorder_user).name != OpName::new("IE", "Reorder") {
                return Ok(false);
            }
            let in_order = ctx.value(ctx.op(reorder_user).operands[0]).ty.order;
            let out_order = ctx.value(ctx.op(reorder_user).results[0]).ty.order;
            if ref_in_order != in_order || ref_out_order != out_order {
                return Ok(false);
            }
            // :933-941 — the op must SUPPORT the hoisted layout
            let model = ie_op_layout_model(&ctx.op(eltwise_user).name);
            match model {
                Some(model) => {
                    let mut info = LayerLayoutInfo::of(ctx, eltwise_user);
                    info.set_input(0, ref_out_order)?;
                    infer_layout_info(ctx, eltwise_user, &model, &mut info)?;
                    if info.get_input(0) != ref_out_order || info.get_output(0) != ref_out_order {
                        return Ok(false);
                    }
                }
                None => return Ok(false),
            }
            eltwise_ops.push(eltwise_user);
            reorder_ops.push(reorder_user);
        }
        if eltwise_ops.len() < 2 {
            return Ok(false);
        }

        // :944-960 — hoist the reorder, clone the eltwise ops after it
        let parent_out = ctx.op(parent_op).results[0];
        let dst_order = dst_order_of(ctx, op).ok_or("Reorder without dst_order")?;
        let loc = ctx.op(op).loc.clone().unwrap_or_default();
        // capture the per-eltwise clone inputs before the mutations
        let clones: Vec<(OpName, String, Vec<(String, Attribute)>, NdType)> = eltwise_ops
            .iter()
            .map(|&eo| {
                let mut orig_out_ty = ctx.value(ctx.op(eo).results[0]).ty.clone();
                orig_out_ty.order = ref_out_order;
                orig_out_ty.strides = None;
                (
                    ctx.op(eo).name.clone(),
                    ctx.op(eo).loc.clone().unwrap_or_default(),
                    ctx.op(eo).attrs.clone().into_iter().collect(),
                    orig_out_ty,
                )
            })
            .collect();
        let new_reorder = ie::create_reorder(
            rw.ctx,
            InsertPos::After(parent_op),
            &loc,
            parent_out,
            dst_order,
        );
        let new_reorder_out = rw.ctx.op(new_reorder).results[0];
        // cpp:946-958 — the rewriter's insertion point was pinned AFTER
        // the parent's result and ADVANCES past every created op: the
        // shared reorder first, then each eltwise clone after the
        // previous one. The clones therefore land in getUsers()
        // iteration order (the use list, most-recently-added first —
        // the Sin/Cos twin order the reference emits); inserting them
        // all at a fixed After(new_reorder) reverses that order.
        let mut insert_after = new_reorder;
        for (i, (name, eloc, attrs, new_out_ty)) in clones.into_iter().enumerate() {
            let reorder_op = reorder_ops[i];
            let new_op = crate::vpux::ir::create_op_at(
                rw.ctx,
                name,
                vec![new_reorder_out],
                vec![new_out_ty],
                Some(eloc),
                InsertPos::After(insert_after),
            );
            insert_after = new_op;
            for (attr_name, value) in attrs {
                rw.ctx.set_attr(new_op, &attr_name, value);
            }
            let res = rw.ctx.op(new_op).results[0];
            rw.replace_op(reorder_op, &[res]);
        }
        Ok(true)
    }
}

/// cpp:950-1067 `FuseChainedConvertsThroughSlices`.
struct FuseChainedConvertsThroughSlices;

impl RewritePattern for FuseChainedConvertsThroughSlices {
    fn name(&self) -> &'static str {
        "FuseChainedConvertsThroughSlices"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/uniquify_branches.cpp:950-1067"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Convert"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &*rw.ctx;
        if ctx.op(op).name != OpName::new("IE", "Convert") {
            return Ok(false);
        }
        let mid_out = ctx.op(op).results[0];
        // (slice_op, convert_op) branches; slice_op None = direct
        let mut branches: Vec<(Option<OpId>, OpId)> = Vec::new();
        let mut common_dst_type: Option<Attribute> = None;
        for &user in &ctx.users(mid_out) {
            if ctx.op(user).name == OpName::new("IE", "Convert") {
                let dst = ctx.get_attr(user, "dst_elem_type").cloned();
                match &common_dst_type {
                    None => common_dst_type = dst,
                    Some(t) => {
                        if Some(t) != dst.as_ref() {
                            return Ok(false);
                        }
                    }
                }
                branches.push((None, user));
            } else if ctx.op(user).name == slice(ctx) {
                if !single_use(ctx, ctx.op(user).results[0]) {
                    return Ok(false);
                }
                let slice_convert = ctx.users(ctx.op(user).results[0])[0];
                if ctx.op(slice_convert).name != OpName::new("IE", "Convert") {
                    return Ok(false);
                }
                let dst = ctx.get_attr(slice_convert, "dst_elem_type").cloned();
                match &common_dst_type {
                    None => common_dst_type = dst,
                    Some(t) => {
                        if Some(t) != dst.as_ref() {
                            return Ok(false);
                        }
                    }
                }
                branches.push((Some(user), slice_convert));
            } else {
                return Ok(false);
            }
        }
        if branches.len() < 2 || common_dst_type.is_none() {
            return Ok(false);
        }

        // :1010-1033 — the IO-traffic profitability guard
        let mid_in_ty = ctx.value(ctx.op(op).operands[0]).ty.clone();
        let mid_out_ty = ctx.value(mid_out).ty.clone();
        let mid_in_bytes = mid_in_ty.total_alloc_size() as i64;
        let mid_out_bytes = mid_out_ty.total_alloc_size() as i64;
        let mut old_traffic = mid_in_bytes + mid_out_bytes;
        for (_, convert) in &branches {
            old_traffic += ctx
                .value(ctx.op(*convert).operands[0])
                .ty
                .total_alloc_size() as i64;
            old_traffic += ctx.value(ctx.op(*convert).results[0]).ty.total_alloc_size() as i64;
        }
        let mut fused_out_ty = mid_in_ty.clone();
        fused_out_ty.elem_type = ElemType::F16; // placeholder, replaced below
        let dst_str = common_dst_type
            .clone()
            .and_then(|a| a.as_str().map(|s| s.to_string()))
            .unwrap_or_default();
        let fused_elem = ElemType::from_name(&dst_str);
        match fused_elem {
            Some(e) => fused_out_ty.elem_type = e,
            None => return Ok(false),
        }
        let new_traffic = mid_in_bytes + fused_out_ty.total_alloc_size() as i64;
        if new_traffic > old_traffic {
            return Ok(false);
        }

        // :1035-1058 — the fused convert on the mid convert's source
        let mid_in = ctx.op(op).operands[0];
        let loc = ctx.op(op).loc.clone().unwrap_or_default();
        // capture the per-branch slice parameters before the mutations
        let branch_params: Vec<(Option<(OpId, Vec<i64>, Vec<i64>, String)>, OpId)> = branches
            .iter()
            .map(|&(sl, convert)| {
                let p = sl.map(|sl| {
                    (
                        sl,
                        int_array(ctx, sl, "static_offsets").unwrap_or_default(),
                        int_array(ctx, sl, "static_sizes").unwrap_or_default(),
                        ctx.op(sl).loc.clone().unwrap_or_default(),
                    )
                });
                (p, convert)
            })
            .collect();
        let new_convert = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("IE", "Convert"),
            vec![mid_in],
            vec![fused_out_ty],
            Some(loc),
            InsertPos::Before(op),
        );
        rw.ctx.set_attr(
            new_convert,
            "dst_elem_type",
            common_dst_type.clone().unwrap(),
        );
        let new_out = rw.ctx.op(new_convert).results[0];
        // ROUND-16 ROOT class (same fix as the re-slice loop): the cpp
        // creates the branch slices at the pattern driver's ADVANCING
        // insertion point (ilist insert-before-iterator — consecutive
        // creates accumulate in iteration order); a fixed
        // After(new_convert) anchor reverses their block order.
        let mut insert_after = new_convert;
        for (params, convert) in branch_params {
            match params {
                None => rw.replace_op(convert, &[new_out]),
                Some((sl, offsets, sizes, sloc)) => {
                    let in_ty = rw.ctx.value(new_out).ty.clone();
                    let slice_ty = NdType::new(
                        Shape(sizes.clone()),
                        in_ty.order,
                        in_ty.elem_type,
                        in_ty.mem_kind,
                    );
                    let new_slice = crate::vpux::ir::create_op_at(
                        rw.ctx,
                        slice(rw.ctx),
                        vec![new_out],
                        vec![slice_ty],
                        Some(sloc),
                        InsertPos::After(insert_after),
                    );
                    insert_after = new_slice;
                    rw.ctx
                        .set_attr(new_slice, "static_offsets", Attribute::IntArray(offsets));
                    rw.ctx
                        .set_attr(new_slice, "static_sizes", Attribute::IntArray(sizes));
                    let res = rw.ctx.op(new_slice).results[0];
                    rw.replace_op(convert, &[res]);
                    rw.erase_op(sl);
                }
            }
        }
        // the mid convert is now dead
        rw.erase_op(op);
        Ok(true)
    }
}

pub struct UniquifyBranchesPass;

impl Pass for UniquifyBranchesPass {
    fn name(&self) -> &'static str {
        "IE.uniquify-branches"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/uniquify_branches.cpp:1070-1091 (UniquifyBranches::safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            // :1075-1076 — IE::ReshapeOp::getCanonicalizationPatterns
            // (reshape.cpp:230-234: FuseReshapes + ConvertToAffineReshape,
            // the canonicalizer module's own translations)
            crate::vpux::passes::canonicalizer::add_reshape_canonicalization_patterns(&mut set);
            for kind in [
                LayerKind::Expand,
                LayerKind::Reorder,
                LayerKind::Transpose,
                LayerKind::PermuteCast,
                LayerKind::AffineReshape,
                LayerKind::MemPermute,
                LayerKind::QuantizeCast,
            ] {
                set.add(Box::new(MoveLayerBeforeSlice { kind }));
            }
            set.add(Box::new(MoveReorderBeforeSplit));
            set.add(Box::new(MoveReorderBeforeEltwiseOp));
            set.add(Box::new(FuseChainedConvertsThroughSlices));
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
    use crate::vpux::ir::types::DimsOrder;
    use crate::vpux::ir::types::MemoryKind;
    use crate::vpux::ir::{create_op_at, InsertPos};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn make_slice(
        ctx: &mut IrContext,
        blk: crate::vpux::ir::BlockId,
        input: ValueId,
        out_shape: Vec<i64>,
        offsets: Vec<i64>,
        loc: &str,
    ) -> OpId {
        let ty = f16(out_shape, ctx.value(input).ty.order);
        let op = create_op_at(
            ctx,
            OpName::new("IE", "Slice"),
            vec![input],
            vec![ty.clone()],
            Some(loc.into()),
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(op, "static_offsets", Attribute::IntArray(offsets));
        let sizes = ty.shape.raw().to_vec();
        ctx.set_attr(op, "static_sizes", Attribute::IntArray(sizes));
        op
    }

    /// The worked MoveAffineReshapeBeforeSlice case: a root feeding two
    /// same-sized Slices, each feeding an identical AR — the AR hoists
    /// above the root, both branches re-slice it.
    #[test]
    fn hoists_affine_reshape_before_slice_branches() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let input = ctx.add_block_arg(blk, f16(vec![1, 1024, 6144], DimsOrder::NCHW));
        // slice A: [1,1024,2048] at offset 0; slice B: at offset 4096
        let sa = make_slice(
            &mut ctx,
            blk,
            input,
            vec![1, 1024, 2048],
            vec![0, 0, 0],
            "sA",
        );
        let sb = make_slice(
            &mut ctx,
            blk,
            input,
            vec![1, 1024, 2048],
            vec![0, 0, 4096],
            "sB",
        );
        // the AR each slice feeds: [1,1024,2048] -> [1,1024,16,128]
        // (input dim 2 splits into output dims 2,3)
        let mk_ar = |ctx: &mut IrContext, slice_out: ValueId| {
            let ar = create_op_at(
                ctx,
                OpName::new("IE", "AffineReshape"),
                vec![slice_out],
                vec![f16(vec![1, 1024, 16, 128], DimsOrder::NCHW)],
                Some("ar".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(
                ar,
                "dim_mapping",
                ie::ar_dim_mapping_attr(&[vec![0], vec![1], vec![2, 3]]),
            );
            ctx.set_attr(
                ar,
                "shape_value",
                Attribute::IntArray(vec![1, 1024, 16, 128]),
            );
            ar
        };
        let sa_out = ctx.op(sa).results[0];
        let ara = mk_ar(&mut ctx, sa_out);
        let sb_out = ctx.op(sb).results[0];
        let arb = mk_ar(&mut ctx, sb_out);
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = MoveLayerBeforeSlice {
            kind: LayerKind::AffineReshape,
        };
        assert!(pattern.match_and_rewrite(ara, &mut rw).unwrap());
        // both old ARs replaced by slices of ONE hoisted AR over the root
        let users: Vec<OpId> = ctx.users(input);
        let hoisted = users
            .iter()
            .copied()
            .find(|o| ctx.op(*o).name == OpName::new("IE", "AffineReshape"))
            .expect("the hoisted AR reads the root");
        let hoisted_shape = ctx
            .value(ctx.op(hoisted).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        // the slice dim (2 of the root, mapped to [2,3]) scales 3x
        assert_eq!(hoisted_shape, vec![1, 1024, 48, 128]);
        // branch B's slice offset maps 4096 -> 24 on dim 2
        let new_slices: Vec<OpId> = ctx
            .users(ctx.op(hoisted).results[0])
            .into_iter()
            .filter(|o| ctx.op(*o).name == slice(&ctx))
            .collect();
        assert_eq!(new_slices.len(), 2);
        let mut offsets: Vec<Vec<i64>> = new_slices
            .iter()
            .map(|&s| int_array(&ctx, s, "static_offsets").unwrap())
            .collect();
        offsets.sort();
        assert_eq!(
            offsets,
            vec![vec![0, 0, 0, 0], vec![0, 0, 32, 0]],
            "offset 4096 * 16 / 2048 = 32 on the split dim (rank-4 sizes)"
        );
        // the OLD ARs are detached
        assert!(ctx.users(ctx.op(ara).results[0]).is_empty());
        assert!(ctx.users(ctx.op(arb).results[0]).is_empty());
    }

    /// ROUND-16 ROOT PIN (the upstream slice-order root, f.19): the
    /// re-created slice band accumulates at the ADVANCING builder point
    /// over the getUsers() iteration order (the use list, newest user
    /// FIRST — mod.rs pushes uses at the front, MLIR's Value the same).
    /// A band created ASC (slice_0 first … slice_2 last) therefore
    /// re-creates DESC: [2, 1, 0] in BLOCK order, above the hoisted
    /// layer — the golden's [slices DESC][convs ASC] band layout
    /// (uniquify_branches.cpp:157-184 + setInsertionPointAfterValue
    /// :191-192; the fixed After(new_layer) anchor reversed it — the
    /// staging-mirror root).
    #[test]
    fn reslice_band_accumulates_desc_use_list_order() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let input = ctx.add_block_arg(blk, f16(vec![1, 384], DimsOrder::from_num_dims(2)));
        let mut slices = Vec::new();
        for i in 0..3i64 {
            slices.push(make_slice(
                &mut ctx,
                blk,
                input,
                vec![1, 128],
                vec![0, i * 128],
                &format!("slice_{i}"),
            ));
        }
        // an identical trivial Reorder above every slice (dst_order ==
        // src order: is_beneficial 0 <= 0 fires)
        let mk_reorder = |ctx: &mut IrContext, slice_out: ValueId| {
            let out_ty = ctx.value(slice_out).ty.clone();
            let ro = create_op_at(
                ctx,
                OpName::new("IE", "Reorder"),
                vec![slice_out],
                vec![out_ty],
                Some("reorder".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(ro, "dst_order", Attribute::Opaque("[0, 1]".into()));
            ro
        };
        let mut reorders = Vec::new();
        for &s in &slices {
            let s_out = ctx.op(s).results[0];
            reorders.push(mk_reorder(&mut ctx, s_out));
        }
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = MoveLayerBeforeSlice {
            kind: LayerKind::Reorder,
        };
        assert!(pattern.match_and_rewrite(reorders[0], &mut rw).unwrap());
        // the hoisted reorder reads the root; its users are the three
        // NEW slices — in BLOCK order they accumulate in getUsers()
        // order (newest-first): slice_2, slice_1, slice_0
        let hoisted = ctx
            .users(input)
            .into_iter()
            .find(|o| ctx.op(*o).name == OpName::new("IE", "Reorder"))
            .expect("the hoisted reorder reads the root");
        let band: Vec<OpId> = ctx
            .block(blk)
            .ops
            .iter()
            .copied()
            .filter(|&o| {
                ctx.op(o).name == slice(&ctx) && ctx.op(o).operands[0] == ctx.op(hoisted).results[0]
            })
            .collect();
        assert_eq!(band.len(), 3);
        let offsets: Vec<i64> = band
            .iter()
            .map(|&s| int_array(&ctx, s, "static_offsets").unwrap()[1])
            .collect();
        assert_eq!(
            offsets,
            vec![256, 128, 0],
            "the new band lands DESC (the golden layout); a fixed anchor reverses it to ASC"
        );
        // the hoisted layer sits above the whole band
        let hoisted_pos = ctx
            .block(blk)
            .ops
            .iter()
            .position(|&o| o == hoisted)
            .unwrap();
        let first_band = ctx
            .block(blk)
            .ops
            .iter()
            .position(|&o| o == band[0])
            .unwrap();
        assert!(hoisted_pos < first_band);
    }

    /// THE ROUND-17 REPRO CANDIDATE (the o_proj/KV 12-band double
    /// rewrite): the reference fires TWICE on the o_proj band — the
    /// member-200 MoveAffineReshapeBeforeSlice hoist (2D ASC band →
    /// 4D DESC band over the hoisted AR, r3-tree 25_10→28_13), then
    /// the member-210 MoveReorderBeforeSlice hoist (the DESC band,
    /// per-slice Reorders inserted by transpose-to-permute-cast +
    /// adjust-layouts, → 4D ASC band over the hoisted Reorder,
    /// 28_13→29_14). Each re-creation inverts the band (the use list
    /// is newest-first, the advancing anchor walks it front-first).
    /// This test runs BOTH rewrites back-to-back and pins the SECOND
    /// product: DESC entering ⇒ ASC re-created (the reference's IE-exit
    /// "two ASC 12-groups"). Ours re-creates DESC (the measured r16c
    /// walk) if any use-list mutation between the two rewrites breaks
    /// the newest-first invariant.
    #[test]
    fn reslice_twice_inverts_back_to_asc() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let input = ctx.add_block_arg(blk, f16(vec![1, 384], DimsOrder::from_num_dims(2)));
        // the 2D ASC band: slice_0, slice_1, slice_2
        let mut slices = Vec::new();
        for i in 0..3i64 {
            slices.push(make_slice(
                &mut ctx,
                blk,
                input,
                vec![1, 128],
                vec![0, i * 128],
                &format!("slice_{i}"),
            ));
        }
        // each slice feeds the SAME AffineReshape (the input_reshape):
        // [1,128] -> [1,128,1,1], dim 1 splitting into dims 1,2,3
        let mk_ar = |ctx: &mut IrContext, slice_out: ValueId| {
            let ar = create_op_at(
                ctx,
                OpName::new("IE", "AffineReshape"),
                vec![slice_out],
                vec![f16(vec![1, 128, 1, 1], DimsOrder::NCHW)],
                Some("ar".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(
                ar,
                "dim_mapping",
                ie::ar_dim_mapping_attr(&[vec![0], vec![1, 2, 3]]),
            );
            ctx.set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 128, 1, 1]));
            ar
        };
        let mut ars = Vec::new();
        for &s in &slices {
            let out = ctx.op(s).results[0];
            ars.push(mk_ar(&mut ctx, out));
        }
        // FIRST rewrite: the member-200 AR hoist
        let mut rw = PatternRewriter::new(&mut ctx);
        let ar_pattern = MoveLayerBeforeSlice {
            kind: LayerKind::AffineReshape,
        };
        assert!(ar_pattern.match_and_rewrite(ars[0], &mut rw).unwrap());
        let band_offs = |ctx: &IrContext, root_v: ValueId| -> Vec<i64> {
            ctx.block(blk)
                .ops
                .iter()
                .copied()
                .filter(|&o| ctx.op(o).name == slice(ctx) && ctx.op(o).operands[0] == root_v)
                .map(|s| int_array(ctx, s, "static_offsets").unwrap()[1])
                .collect()
        };
        let hoisted_ar = ctx
            .users(input)
            .into_iter()
            .find(|o| ctx.op(*o).name == OpName::new("IE", "AffineReshape"))
            .unwrap();
        assert_eq!(
            band_offs(&ctx, ctx.op(hoisted_ar).results[0]),
            vec![256, 128, 0],
            "the 2D ASC band re-creates DESC over the hoisted AR"
        );
        // transpose-to-permute-cast + adjust-layouts: one identical
        // trivial Reorder above every NEW slice (dst == src: benefit 0<=0)
        let mk_reorder = |ctx: &mut IrContext, in_v: ValueId, pos: InsertPos| {
            let out_ty = ctx.value(in_v).ty.clone();
            let ro = create_op_at(
                ctx,
                OpName::new("IE", "Reorder"),
                vec![in_v],
                vec![out_ty],
                Some("reorder".into()),
                pos,
            );
            ctx.set_attr(ro, "dst_order", Attribute::Opaque("[0, 1, 2, 3]".into()));
            ro
        };
        let band: Vec<OpId> = ctx
            .block(blk)
            .ops
            .iter()
            .copied()
            .filter(|&o| {
                ctx.op(o).name == slice(&ctx)
                    && ctx.op(o).operands[0] == ctx.op(hoisted_ar).results[0]
            })
            .collect();
        let mut reorders = Vec::new();
        for &s in band.iter() {
            let out = ctx.op(s).results[0];
            reorders.push(mk_reorder(&mut ctx, out, InsertPos::BlockEnd(blk)));
        }
        // SECOND rewrite: the member-210 Reorder hoist
        let mut rw = PatternRewriter::new(&mut ctx);
        let ro_pattern = MoveLayerBeforeSlice {
            kind: LayerKind::Reorder,
        };
        assert!(ro_pattern.match_and_rewrite(reorders[0], &mut rw).unwrap());
        let hoisted_ro = ctx
            .users(ctx.op(hoisted_ar).results[0])
            .into_iter()
            .find(|o| ctx.op(*o).name == OpName::new("IE", "Reorder"))
            .expect("the hoisted reorder reads the AR output");
        let offs = band_offs(&ctx, ctx.op(hoisted_ro).results[0]);
        assert_eq!(offs.len(), 3);
        assert_eq!(
            offs,
            vec![0, 128, 256],
            "the DESC band re-creates ASC (the use list of the DESC-created band is \
             newest-first-inverted = ASC); the reference's 29_14 IE-exit layout"
        );
    }

    /// THE ROUND-18 PIN — the uniquify-210 USE-LIST PARITY mechanism.
    /// The shipped reference VCL (npu_compiler_vcl 8.4.0, commit f45de31 —
    /// the prebuilt that produced the qwen golden; NOT the public
    /// checkout 0ce4ad625) moves the use block ORDER-PRESERVING at
    /// replaceAllUsesWith. Measured by the q18 capture
    /// (scripts/q18-ref-usr-tree.sh + the IE_NPU_LOG_FILTER=uniquify-
    /// branches TRACE log): the o_proj/KV 12-band re-created DESC at
    /// uniquify site 1 (member 200: 84/84 sites create 1408->0; the new
    /// 12-slice band's use list reads [s0..s11] newest-first), then the
    /// member-201 canonicalizer's FuseAffineReshapes compose replaced the
    /// hoisted AR(AR) root (the 25_canonicalize two-hop frame -> the 25_5
    /// one-hop composed frame), and uniquify site 2 (member 210) still
    /// iterated [s0..s11] (84/84 sites create 0->1408 -> the ASC 29_14
    /// product). With ONLY the compose between the sites and no churn in
    /// members 202..209 (the per-frame tree: AR 542 constant, band DESC,
    /// chain one-hop composed at every entry), the compose's RAUW MUST
    /// have preserved the relative use order — while the public
    /// checkout's vendored MLIR (UseDefLists.h:211-214, head-insert)
    /// REVERSES. This test reproduces the capture chain: site-1 DESC
    /// re-creation -> FuseAffineReshapes compose -> the use list still
    /// [s0..s11] -> site-2 Reorder hoist -> the ASC product. A reversing
    /// RAUW (the pre-round-18 translation) flips the list at the compose
    /// and the final band lands DESC.
    #[test]
    fn compose_preserves_use_list_order() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        let (_f, blk) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        // the SDPA matmul-output stand-in [1, 2, 6, 128] (the capture
        // chain shapes — 24_4/25_5; the capture's o_proj AR1 dm
        // [[0],[1],[1],[1]], per-slice AR dm [[0],[1,2,3]])
        let x = ctx.add_block_arg(blk, f16(vec![1, 2, 6, 128], DimsOrder::NCHW));
        // AR1 (the aten.reshape): [1, 2, 6, 128] -> [1, 1536]
        let ar1 = create_op_at(
            &mut ctx,
            OpName::new("IE", "AffineReshape"),
            vec![x],
            vec![f16(vec![1, 1536], DimsOrder::from_num_dims(2))],
            Some("inner_reshape".into()),
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(
            ar1,
            "dim_mapping",
            ie::ar_dim_mapping_attr(&[vec![0], vec![1], vec![1], vec![1]]),
        );
        ctx.set_attr(ar1, "shape_value", Attribute::IntArray(vec![1, 1536]));
        let ar1_out = ctx.op(ar1).results[0];
        // the 2D ASC band: slice_0, slice_1, slice_2 of AR1
        let mut slices = Vec::new();
        for i in 0..3i64 {
            slices.push(make_slice(
                &mut ctx,
                blk,
                ar1_out,
                vec![1, 128],
                vec![0, i * 128],
                &format!("slice_{i}"),
            ));
        }
        // identical AR_i per slice: [1, 128] -> [1, 128, 1, 1]
        let mk_ar = |ctx: &mut IrContext, slice_out: ValueId| {
            let ar = create_op_at(
                ctx,
                OpName::new("IE", "AffineReshape"),
                vec![slice_out],
                vec![f16(vec![1, 128, 1, 1], DimsOrder::NCHW)],
                Some("ar".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(
                ar,
                "dim_mapping",
                ie::ar_dim_mapping_attr(&[vec![0], vec![1, 2, 3]]),
            );
            ctx.set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 128, 1, 1]));
            ar
        };
        let mut ars = Vec::new();
        let mut ar_outs = Vec::new();
        for &s in &slices {
            let out = ctx.op(s).results[0];
            let ar = mk_ar(&mut ctx, out);
            ar_outs.push(ctx.op(ar).results[0]);
            ars.push(ar);
        }
        // the band consumers (the capture's convs): a terminator keeps
        // the chain alive through the canonicalizer's runLocalDCE
        let _ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            ar_outs,
            vec![],
            None,
            InsertPos::BlockEnd(blk),
        );
        // SITE 1 (member 200): the MoveAffineReshapeBeforeSlice hoist
        let mut rw = PatternRewriter::new(&mut ctx);
        let ar_pattern = MoveLayerBeforeSlice {
            kind: LayerKind::AffineReshape,
        };
        assert!(ar_pattern.match_and_rewrite(ars[0], &mut rw).unwrap());
        let band_offs = |ctx: &IrContext, root_v: ValueId| -> Vec<i64> {
            ctx.block(blk)
                .ops
                .iter()
                .copied()
                .filter(|&o| ctx.op(o).name == slice(ctx) && ctx.op(o).operands[0] == root_v)
                .map(|s| int_array(ctx, s, "static_offsets").unwrap()[1])
                .collect()
        };
        let hoisted_ar = ctx
            .users(ar1_out)
            .into_iter()
            .find(|o| ctx.op(*o).name == OpName::new("IE", "AffineReshape"))
            .expect("the hoisted AR reads AR1's output");
        let hoisted_out = ctx.op(hoisted_ar).results[0];
        assert_eq!(
            band_offs(&ctx, hoisted_out),
            vec![256, 128, 0],
            "site 1: the 2D ASC band re-creates DESC (the capture's 84/84 DESC sites)"
        );
        // the site-1 product's use list reads [s0, s1, s2] (newest-first
        // = the reverse of the DESC creation order) — the capture's
        // enter-member-201 list
        let list_offs: Vec<i64> = ctx
            .users(hoisted_out)
            .into_iter()
            .map(|o| int_array(&ctx, o, "static_offsets").unwrap()[1])
            .collect();
        assert_eq!(
            list_offs,
            vec![0, 128, 256],
            "the site-1 re-created band's use list reads [s0..s11] newest-first"
        );
        // MEMBER 201 (the canonicalizer): the FuseAffineReshapes compose
        // AR_hoisted(AR1) -> AR_new(x)
        crate::vpux::passes::canonicalizer::CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let composed = ctx
            .users(x)
            .into_iter()
            .find(|o| {
                ctx.op(*o).name == OpName::new("IE", "AffineReshape")
                    && ctx.value(ctx.op(*o).results[0]).ty.shape.raw() == [1, 1536, 1, 1]
            })
            .expect("the composed AR_new reads x directly (the 25_5 one-hop frame)");
        assert_eq!(
            ctx.get_attr(composed, "dim_mapping").cloned(),
            Some(Attribute::StrArray(vec![
                "0".into(),
                "1".into(),
                "1".into(),
                "1,2,3".into()
            ])),
            "the composed mapping [[0],[1],[1],[1,2,3]] (the capture's 25_5 frame)"
        );
        let composed_out = ctx.op(composed).results[0];
        assert_eq!(
            band_offs(&ctx, composed_out),
            vec![256, 128, 0],
            "the compose moves the whole DESC band onto AR_new (block order unmoved)"
        );
        // THE ROUND-18 ASSERT — the compose's RAUW PRESERVED the use
        // order: the list still reads [s0, s1, s2] where a reversing
        // RAUW yields [s2, s1, s0]
        let list_offs: Vec<i64> = ctx
            .users(composed_out)
            .into_iter()
            .map(|o| int_array(&ctx, o, "static_offsets").unwrap()[1])
            .collect();
        assert_eq!(
            list_offs,
            vec![0, 128, 256],
            "the compose preserves the relative use order (the f45de31 VCL RAUW; \
             the public-checkout head-insert model flips it to [s2, s1, s0])"
        );
        // members 203/204: the per-slice Reorders (created AFTER the
        // compose, on the composed band)
        let mk_reorder = |ctx: &mut IrContext, in_v: ValueId| {
            let out_ty = ctx.value(in_v).ty.clone();
            let ro = create_op_at(
                ctx,
                OpName::new("IE", "Reorder"),
                vec![in_v],
                vec![out_ty],
                Some("reorder".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(ro, "dst_order", Attribute::Opaque("[0, 1, 2, 3]".into()));
            ro
        };
        let band: Vec<OpId> = ctx
            .block(blk)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == slice(&ctx) && ctx.op(o).operands[0] == composed_out)
            .collect();
        let mut reorders = Vec::new();
        for &s in band.iter() {
            let out = ctx.op(s).results[0];
            reorders.push(mk_reorder(&mut ctx, out));
        }
        // re-point the terminator past the Reorders (the capture's
        // member-210 entry: each band slice feeds exactly ONE Reorder;
        // the convs consume the Reorder outputs)
        ctx.erase_op(_ret);
        let ret_ops: Vec<ValueId> = reorders.iter().map(|&r| ctx.op(r).results[0]).collect();
        let _ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            ret_ops,
            vec![],
            None,
            InsertPos::BlockEnd(blk),
        );
        let _ = _ret;
        // SITE 2 (member 210): the MoveReorderBeforeSlice hoist
        let mut rw = PatternRewriter::new(&mut ctx);
        let ro_pattern = MoveLayerBeforeSlice {
            kind: LayerKind::Reorder,
        };
        assert!(ro_pattern.match_and_rewrite(reorders[0], &mut rw).unwrap());
        let hoisted_ro = ctx
            .users(composed_out)
            .into_iter()
            .find(|o| ctx.op(*o).name == OpName::new("IE", "Reorder"))
            .expect("the hoisted reorder reads AR_new's output");
        let offs = band_offs(&ctx, ctx.op(hoisted_ro).results[0]);
        assert_eq!(offs.len(), 3);
        assert_eq!(
            offs,
            vec![0, 128, 256],
            "site 2 re-creates ASC over the hoisted Reorder (the capture's 84/84 \
             ASC sites — the reference's 29_14 two-ASC-12-groups product)"
        );
    }

    /// A branch with a DIFFERENT slice size blocks the hoist.
    #[test]
    fn keeps_mismatched_slice_branches() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let input = ctx.add_block_arg(blk, f16(vec![1, 1024, 6144], DimsOrder::NCHW));
        let sa = make_slice(
            &mut ctx,
            blk,
            input,
            vec![1, 1024, 2048],
            vec![0, 0, 0],
            "sA",
        );
        let sb = make_slice(
            &mut ctx,
            blk,
            input,
            vec![1, 1024, 1024],
            vec![0, 0, 0],
            "sB",
        );
        let mk_ar = |ctx: &mut IrContext, slice_out: ValueId| {
            let ar = create_op_at(
                ctx,
                OpName::new("IE", "AffineReshape"),
                vec![slice_out],
                vec![f16(vec![1, 1024, 16, 128], DimsOrder::NCHW)],
                Some("ar".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(
                ar,
                "dim_mapping",
                ie::ar_dim_mapping_attr(&[vec![0], vec![1], vec![2, 3]]),
            );
            ctx.set_attr(
                ar,
                "shape_value",
                Attribute::IntArray(vec![1, 1024, 16, 128]),
            );
            ar
        };
        let sa_out = ctx.op(sa).results[0];
        let ara = mk_ar(&mut ctx, sa_out);
        let sb_out = ctx.op(sb).results[0];
        let _arb = mk_ar(&mut ctx, sb_out);
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = MoveLayerBeforeSlice {
            kind: LayerKind::AffineReshape,
        };
        assert!(!pattern.match_and_rewrite(ara, &mut rw).unwrap());
    }

    /// MoveReorderBeforeEltwiseOp: the Sin/Cos diagram — two unary
    /// eltwise ops under one parent, each followed by the same reorder.
    #[test]
    fn hoists_reorder_before_the_eltwise_group() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let input = ctx.add_block_arg(blk, f16(vec![1, 64, 8, 8], DimsOrder::NCHW));
        // the parent defining op (the pattern requires one —
        // eltwiseOp->getOperand(0).getDefiningOp())
        let parent = create_op_at(
            &mut ctx,
            OpName::new("IE", "Add"),
            vec![input, input],
            vec![f16(vec![1, 64, 8, 8], DimsOrder::NCHW)],
            Some("parent".into()),
            InsertPos::BlockEnd(blk),
        );
        let parent_out = ctx.op(parent).results[0];
        let mk_unary = |ctx: &mut IrContext, name: &str, in_v: ValueId| {
            create_op_at(
                ctx,
                OpName::new("IE", name),
                vec![in_v],
                vec![f16(vec![1, 64, 8, 8], DimsOrder::NCHW)],
                Some(name.into()),
                InsertPos::BlockEnd(blk),
            )
        };
        let sin = mk_unary(&mut ctx, "Sin", parent_out);
        let cos = mk_unary(&mut ctx, "Cos", parent_out);
        let mk_reorder = |ctx: &mut IrContext, in_v: ValueId| {
            let r = create_op_at(
                ctx,
                OpName::new("IE", "Reorder"),
                vec![in_v],
                vec![f16(vec![1, 64, 8, 8], DimsOrder::NHWC)],
                Some("r".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(r, "dst_order", Attribute::Opaque("NHWC".into()));
            r
        };
        let sin_out = ctx.op(sin).results[0];
        let r1 = mk_reorder(&mut ctx, sin_out);
        let cos_out = ctx.op(cos).results[0];
        let r2 = mk_reorder(&mut ctx, cos_out);
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = MoveReorderBeforeEltwiseOp;
        assert!(pattern.match_and_rewrite(r1, &mut rw).unwrap());
        // ONE hoisted reorder over the parent, the eltwise ops cloned
        // after it at the NHWC order
        let hoisted = ctx
            .users(parent_out)
            .into_iter()
            .find(|o| ctx.op(*o).name == OpName::new("IE", "Reorder"))
            .expect("the hoisted reorder reads the parent");
        assert_eq!(
            ctx.value(ctx.op(hoisted).results[0]).ty.order,
            DimsOrder::NHWC
        );
        // cpp:946-958 — the clones land in getUsers() order (the use
        // list is most-recently-added-first): Sin was created first, so
        // Cos's use is the most recent and the group reads [Cos, Sin].
        // A fixed insertion point (every clone right after the hoisted
        // reorder) reverses this — the sin/cos twin-order bug.
        let names: Vec<String> = ctx
            .block(blk)
            .ops
            .iter()
            .map(|&o| ctx.op(o).name.op.clone())
            .collect();
        let hoisted_pos = names
            .iter()
            .position(|n| n == "Reorder")
            .expect("hoisted reorder in the block");
        assert_eq!(
            &names[hoisted_pos + 1..hoisted_pos + 3],
            &["Cos".to_string(), "Sin".to_string()],
            "the clones must follow the use-list order [Cos, Sin]"
        );
        let group: Vec<OpId> = ctx
            .users(ctx.op(hoisted).results[0])
            .into_iter()
            .filter(|o| is_eltwise_op(&ctx.op(*o).name))
            .collect();
        assert_eq!(group.len(), 2);
        for g in group {
            assert_eq!(ctx.value(ctx.op(g).results[0]).ty.order, DimsOrder::NHWC);
        }
        assert!(ctx.users(ctx.op(r2).results[0]).is_empty());
    }
}
