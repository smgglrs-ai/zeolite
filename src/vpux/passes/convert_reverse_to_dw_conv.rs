//! `IE::createConvertReverseToDWConvPass` — dialect/IE/transforms/
//! passes/convert_reverse_to_dw_conv.cpp (321 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block B): COMPLETE —
//! registered (mod.rs), wired at the pinned buildConvertToEfficientOps
//! slot (pipelines.cpp:505 — the builder's LAST member), and the wave4
//! translated pin flipped. Lit-arbitrated VERBATIM (6/6 Pass over the
//! ported file; the REQUIRES line includes the NPU4000 pin).
//!
//! THE PATTERN (ReverseOpConverter, :112-284) — an INDEX-mode
//! IE.Reverse over 1-2 CONTIGUOUS axes becomes H*W depthwise
//! GroupConvolutions whose identity filters pick the reversed taps:
//!  - the gates (:121-163): 4D input; the GroupConv-compatible element
//!    type (F16/F32/F64/SI32/quantized); INDEX mode; 1 or 2 axes, the
//!    two-axis form contiguous; kernelY/kernelX (the reversed dims)
//!    within maxKernelSize (11 at the NPU4000 pin) and
//!    NCEInvariant::MAX_STRIDE (8);
//!  - the non-HW / non-W axis forms (:165-199): the reversed axes are
//!    first SWAPPED to H/W by an input Transpose (the two-axis perm
//!    built by the iter_swap pair, :186-195), recovered at the output
//!    by the fromOrders(curOrder, NCHW) Transpose (:261-275);
//!  - ShapeCast to [1, N, C*H, W] (:201-208);
//!  - the H*W weights consts (:210-230): [OC, 1, KY, KX] splat-window
//!    filters, the i-th carrying its tap at
//!    `arr[i][j*kernelSize + kernelSize - (i+1)]`;
//!  - the DW GroupConvs (:232-249): groups = OC(=N), strides
//!    [strideH(=H on the two-axis form), 1], pads 0, dilations 1;
//!  - the axis-0 Concat (:252), the [W, C, H, N] Transpose (:254-259),
//!    and the output ShapeCast back to the input shape (:262-283 — the
//!    transposed cases append the output Transpose at "as_transpose",
//!    the plain case replaces with the ShapeCast at "as_shapecast").
//!
//! THE DRIVER: collectOpsAndApplyPatterns (:304-311).

use crate::vpux::dialect::ie::{append_loc_str, get_permutation_from_orders};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const REVERSE: fn() -> OpName = || OpName::new("IE", "Reverse");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const SHAPE_CAST: fn() -> OpName = || OpName::new("IE", "ShapeCast");
const CONST_DECLARE: fn() -> OpName = || OpName::new("const", "Declare");

/// Dims4D::Act indices (NCHW).
const ACT_N: usize = 0;
const ACT_C: usize = 1;
const ACT_H: usize = 2;
const ACT_W: usize = 3;

/// config::getNPUConstraints(ctx).maxKernelSize — arch37xx/40xx
/// DPU_MAX_KERNEL_SIZE = 11 (the NPU4000 pin).
const MAX_KERNEL_SIZE: i64 = 11;

/// VPU::NCEInvariant::MAX_STRIDE (nce_invariant.hpp:33).
const NCE_MAX_STRIDE: i64 = 8;

/// Const::buildWeightsConst — the [OC, 1, KY, KX] f16/f32 splat-window
/// filter carrying the i-th identity tap (Const::createConst at the
/// weights type; the float window materialized at the input's element
/// type — buildWeightsConst casts i32/f32/... to the storage form).
fn build_weights_const(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    weights_shape: &[i64],
    elem: ElemType,
    values: &[f64],
) -> Result<ValueId, String> {
    let res_ty = NdType::new(
        Shape(weights_shape.to_vec()),
        DimsOrder::from_num_dims(weights_shape.len()),
        elem,
        MemoryKind::DDR,
    );
    let width = ((elem.bit_width() / 8).max(1)) as usize;
    let mut bytes = Vec::with_capacity(values.len() * width);
    for &v in values {
        let one = crate::vpux::lit::mlir::f64_to_elem_bytes(v, elem)
            .ok_or_else(|| format!("ConvertReverseToDWConv: no byte form for {elem:?}"))?;
        bytes.extend_from_slice(&one);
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

/// ReverseOpConverter (:112-284).
struct ReverseOpConverter;

impl RewritePattern for ReverseOpConverter {
    fn name(&self) -> &'static str {
        "ConvertReverseToDWConvPass::ReverseOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_reverse_to_dw_conv.cpp:112-284"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(REVERSE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != REVERSE() {
            return Ok(false);
        }
        let location = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let input = rw.ctx.op(op).operands[0];
        let input_ty = rw.ctx.value(input).ty.clone();
        let input_shape = input_ty.shape.raw().to_vec();
        // (:121-123) — 4D only
        if input_shape.len() != 4 {
            return Ok(false);
        }
        // (:128-132) — the GroupConv-compatible element types
        let elem = input_ty.elem_type;
        let elem_ok = matches!(
            elem,
            ElemType::F16 | ElemType::F32 | ElemType::F64 | ElemType::I32
        ) || input_ty.quant.is_some();
        if !elem_ok {
            return Ok(false);
        }
        // (:135-137) — INDEX mode
        let mode_is_index = matches!(rw.ctx.get_attr(op, "mode"), Some(Attribute::Opaque(m)) if m.contains("INDEX"));
        if !mode_is_index {
            return Ok(false);
        }
        // (:142-153) — 1 or 2 CONTIGUOUS axes
        let Some(axis_array) = rw
            .ctx
            .get_attr(op, "axis_value")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
        else {
            return Ok(false);
        };
        if axis_array.len() != 2 && axis_array.len() != 1 {
            return Ok(false);
        }
        let is_two_axes = axis_array.len() == 2;
        let axis_reverse1 = axis_array[0];
        let axis_reverse2 = if is_two_axes { axis_array[1] } else { -1 };
        if is_two_axes && axis_reverse2 != axis_reverse1 + 1 {
            return Ok(false);
        }
        // (:157-163) — the kernel-size / stride gates
        let kernel_y = if is_two_axes {
            input_shape[axis_reverse1 as usize]
        } else {
            1
        };
        let kernel_x = if is_two_axes {
            input_shape[axis_reverse2 as usize]
        } else {
            input_shape[axis_reverse1 as usize]
        };
        if kernel_y > MAX_KERNEL_SIZE
            || kernel_x > MAX_KERNEL_SIZE
            || kernel_y > NCE_MAX_STRIDE
            || kernel_x > NCE_MAX_STRIDE
        {
            return Ok(false);
        }
        // (:165-180) — the non-HW / non-W axis forms
        let is_two_axes_non_hw =
            is_two_axes && (axis_reverse1 != ACT_H as i64 || axis_reverse2 != ACT_W as i64);
        let is_one_axis_non_w = !is_two_axes && axis_reverse1 != ACT_W as i64;
        // snapshot before the mutations
        let mut cur_input = input;
        let mut perm_in: Option<Vec<i64>> = None;
        if is_two_axes_non_hw || is_one_axis_non_w {
            // (:186-195) — the swap-to-HW permutation
            let mut perm: Vec<i64> = (0..4).collect();
            let find = |v: i64, perm: &[i64]| perm.iter().position(|&p| p == v).unwrap() as usize;
            if is_two_axes {
                let it_axis2 = find(axis_reverse2, &perm);
                perm.swap(3, it_axis2);
                let it_axis1 = find(axis_reverse1, &perm);
                perm.swap(2, it_axis1);
            } else {
                let it_axis1 = find(axis_reverse1, &perm);
                perm.swap(3, it_axis1);
            }
            perm_in = Some(perm.clone());
            // (:196-199) — IE::TransposeOp::create at "transpose_in"
            let t = rw.create_before(
                op,
                TRANSPOSE(),
                vec![cur_input],
                vec![transposed_ty(rw.ctx, cur_input, &perm)?],
            );
            rw.ctx.set_attr(t, "order", Attribute::IntArray(perm));
            rw.ctx.op_mut(t).loc = Some(append_loc_str(&location, "transpose_in"));
            cur_input = rw.ctx.op(t).results[0];
        }
        // (:201-208) — ShapeCast to [1, N, C*H, W]
        let cur_input_shape = rw.ctx.value(cur_input).ty.shape.raw().to_vec();
        let new_in_shape = vec![
            1,
            cur_input_shape[ACT_N],
            cur_input_shape[ACT_C] * cur_input_shape[ACT_H],
            cur_input_shape[ACT_W],
        ];
        let mut sc_ty = rw.ctx.value(cur_input).ty.clone();
        sc_ty.shape = Shape(new_in_shape.clone());
        let in_shape_cast = rw.create_before(op, SHAPE_CAST(), vec![cur_input], vec![sc_ty]);
        rw.ctx.set_attr(
            in_shape_cast,
            "shape_value",
            Attribute::IntArray(new_in_shape.clone()),
        );
        rw.ctx.op_mut(in_shape_cast).loc = Some(append_loc_str(&location, "shapeCast_in"));
        let in_shape_cast = rw.ctx.op(in_shape_cast).results[0];
        // (:210-230) — the H*W weights consts (ALL created before the
        // convs — the two separate loops of the C++, the case-4 lit's
        // plain-CHECK conv rows pin the order)
        let oc = cur_input_shape[ACT_N];
        let weights_num = kernel_y * kernel_x;
        let kernel_size = kernel_y * kernel_x;
        let weights_shape = vec![oc, 1, kernel_y, kernel_x];
        let mut declare_weights = Vec::with_capacity(weights_num as usize);
        for i in 0..weights_num {
            let mut arr = vec![0f64; (oc * kernel_size) as usize];
            for j in 0..oc {
                arr[(j * kernel_size + kernel_size - (i + 1)) as usize] = 1.0;
            }
            let loc = append_loc_str(&location, &format!("filter_{i}"));
            declare_weights.push(build_weights_const(
                rw,
                op,
                &loc,
                &weights_shape,
                elem,
                &arr,
            )?);
        }
        // (:232-249) — the DW GroupConvs
        let stride_h = if is_two_axes {
            cur_input_shape[ACT_H]
        } else {
            1
        };
        let mut dw_convs = Vec::with_capacity(weights_num as usize);
        for (i, &w) in declare_weights.iter().enumerate() {
            // GroupConvolutionOp::create's inferred output: [1, OC,
            // (C*H - KY)/strideH + 1, W - KX + 1]
            let conv_shape = vec![
                1,
                oc,
                (cur_input_shape[ACT_C] * cur_input_shape[ACT_H] - kernel_y) / stride_h + 1,
                cur_input_shape[ACT_W] - kernel_x + 1,
            ];
            let mut conv_ty = rw.ctx.value(in_shape_cast).ty.clone();
            conv_ty.shape = Shape(conv_shape);
            let dw_conv = rw.create_before(
                op,
                OpName::new("IE", "GroupConvolution"),
                vec![in_shape_cast, w],
                vec![conv_ty],
            );
            rw.ctx.op_mut(dw_conv).loc = Some(append_loc_str(&location, &format!("dwConv_{i}")));
            for (k, v) in [
                ("strides", Attribute::IntArray(vec![stride_h, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
                ("dilations", Attribute::IntArray(vec![1, 1])),
                (
                    "groups",
                    Attribute::Int {
                        value: oc,
                        width: 64,
                    },
                ),
            ] {
                rw.ctx.set_attr(dw_conv, k, v);
            }
            dw_convs.push(rw.ctx.op(dw_conv).results[0]);
        }
        // (:252) — the axis-0 Concat
        let concat =
            crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::create_concat(
                rw,
                op,
                &append_loc_str(&location, "concat"),
                dw_convs.clone(),
                0,
                0,
                1,
            )?;
        // (:254-259) — the [W, C, H, N] Transpose over the concat
        let perm_concat = vec![ACT_W as i64, ACT_C as i64, ACT_H as i64, ACT_N as i64];
        let transpose_op = rw.create_before(
            op,
            TRANSPOSE(),
            vec![concat],
            vec![transposed_ty(rw.ctx, concat, &perm_concat)?],
        );
        rw.ctx
            .set_attr(transpose_op, "order", Attribute::IntArray(perm_concat));
        rw.ctx.op_mut(transpose_op).loc = Some(append_loc_str(&location, "transpose_out"));
        let transpose_out = rw.ctx.op(transpose_op).results[0];
        // (:261-283) — the output recovery
        let out_shape = cur_input_shape.clone();
        let mut sc_out_ty = rw.ctx.value(transpose_out).ty.clone();
        sc_out_ty.shape = Shape(out_shape.clone());
        let out_shape_cast =
            rw.create_before(op, SHAPE_CAST(), vec![transpose_out], vec![sc_out_ty]);
        rw.ctx.set_attr(
            out_shape_cast,
            "shape_value",
            Attribute::IntArray(out_shape),
        );
        rw.ctx.op_mut(out_shape_cast).loc = Some(append_loc_str(&location, "shapeCast_out"));
        let out_shape_cast = rw.ctx.op(out_shape_cast).results[0];
        if is_two_axes_non_hw || is_one_axis_non_w {
            // (:266-275) — the fromOrders(curOrder, NCHW) Transpose at
            // "as_transpose"
            let perm = perm_in.unwrap();
            // curPerm = NCHW.dimAt(permIn[k]) — the ACT DIM at each
            // perm position; curOrder = DimsOrder::fromPermutation
            let nchw_perm = DimsOrder::NCHW.to_permutation();
            let cur_dims: Vec<crate::vpux::ir::types::Dim> =
                perm.iter().map(|&p| nchw_perm[p as usize]).collect();
            let cur_order = DimsOrder::from_permutation(&cur_dims)
                .map_err(|e| format!("ConvertReverseToDWConv: {e}"))?;
            let perm_out = get_permutation_from_orders(&cur_order, &DimsOrder::NCHW);
            let new_op = rw.create_before(
                op,
                TRANSPOSE(),
                vec![out_shape_cast],
                vec![transposed_ty(rw.ctx, out_shape_cast, &perm_out)?],
            );
            rw.ctx
                .set_attr(new_op, "order", Attribute::IntArray(perm_out));
            // extendOpLoc(newOp, "as_transpose")
            rw.ctx.op_mut(new_op).loc = Some(append_loc_str(&location, "as_transpose"));
            let out = rw.ctx.op(new_op).results[0];
            rw.replace_op(op, &[out]);
            return Ok(true);
        }
        // (:279-283) — the plain case replaces with the ShapeCast
        // (extendOpLoc "as_shapecast")
        let sc_def = rw.ctx.defining_op(out_shape_cast).unwrap();
        rw.ctx.op_mut(sc_def).loc = Some(append_loc_str(&location, "as_shapecast"));
        rw.replace_op(op, &[out_shape_cast]);
        Ok(true)
    }
}

/// The permuted result type of a Transpose (out[i] = in[perm[i]]; the
/// order and element decoration carried).
fn transposed_ty(ctx: &IrContext, input: ValueId, perm: &[i64]) -> Result<NdType, String> {
    let in_ty = ctx.value(input).ty.clone();
    if perm.len() != in_ty.shape.rank() {
        return Err("ConvertReverseToDWConv: permutation rank mismatch".into());
    }
    let out_shape: Vec<i64> = perm
        .iter()
        .map(|&p| in_ty.shape.raw()[p as usize])
        .collect();
    let mut ty = NdType::new(
        Shape(out_shape),
        DimsOrder::from_num_dims(perm.len()),
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    ty.quant = in_ty.quant.clone();
    Ok(ty)
}

/// ConvertReverseToDWConvPass (:290-311).
pub struct ConvertReverseToDWConvPass;

impl Pass for ConvertReverseToDWConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-reverse-to-dw-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_reverse_to_dw_conv.cpp:290-321 + pipelines.cpp:505"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ReverseOpConverter));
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

    fn reverse(ctx: &mut IrContext, body: BlockId, t: NdType, axes: Vec<i64>) -> OpId {
        let input = {
            let mut b = OpBuilder::new(ctx);
            let op = b.create(OpName::new("IE", "Negative"), vec![], vec![t.clone()], body);
            ctx.op(op).results[0]
        };
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(REVERSE(), vec![input], vec![t], body)
        };
        ctx.set_attr(op, "axis_value", Attribute::IntArray(axes));
        ctx.set_attr(
            op,
            "mode",
            Attribute::Opaque("#IE.reverse_mode<INDEX>".into()),
        );
        op
    }

    /// @ConvertReverseToGroupConvolutionWithAxesOfHW — the two-axis HW
    /// form: 9 DW convs, the axis-0 concat, the [W,C,H,N] transpose,
    /// the output ShapeCast.
    #[test]
    fn test_convert_axes_hw() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = reverse(
            &mut ctx,
            body,
            ty(vec![512, 512, 3, 3], ElemType::F16),
            vec![2, 3],
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertReverseToDWConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == REVERSE()));
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .collect();
        assert_eq!(convs.len(), 9);
        for &c in &convs {
            assert_eq!(
                ctx.get_attr(c, "strides"),
                Some(&Attribute::IntArray(vec![3, 1]))
            );
            assert_eq!(
                ctx.get_attr(c, "groups").and_then(|a| a.as_int()),
                Some(512)
            );
            // the identity filter: [512, 1, 3, 3] with ONE tap per group
            let w = ctx.op(c).operands[1];
            assert_eq!(ctx.value(w).ty.shape.raw().to_vec(), vec![512, 1, 3, 3]);
            let bytes = ctx
                .get_attr(ctx.defining_op(w).unwrap(), "content_bytes")
                .and_then(|a| a.as_byte_slice())
                .unwrap();
            let ones = bytes.chunks(2).filter(|w| w == &[0x00, 0x3c]).count();
            assert_eq!(ones, 512);
            assert_eq!(
                ctx.value(ctx.op(c).results[0]).ty.shape.raw().to_vec(),
                vec![1, 512, 512, 1]
            );
        }
        // the ShapeCast in: [1, 512, 1536, 3]
        let sc_in = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == SHAPE_CAST())
            .unwrap();
        assert_eq!(
            ctx.get_attr(sc_in, "shape_value"),
            Some(&Attribute::IntArray(vec![1, 512, 1536, 3]))
        );
    }

    /// @ConvertReverseToGroupConvolutionWithAxisOfW — the one-axis W
    /// form: 3 convs at strides [1, 1], no input/output transpose.
    #[test]
    fn test_convert_axis_w() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = reverse(
            &mut ctx,
            body,
            ty(vec![512, 512, 3, 3], ElemType::F16),
            vec![3],
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertReverseToDWConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let convs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "GroupConvolution"))
            .collect();
        assert_eq!(convs.len(), 3);
        assert_eq!(
            ctx.get_attr(convs[0], "strides"),
            Some(&Attribute::IntArray(vec![1, 1]))
        );
        // only the [W, C, H, N] concat transpose (no input/output
        // transposes on the HW-axes fast path)
        let trs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == TRANSPOSE())
            .collect();
        assert_eq!(trs.len(), 1);
        assert_eq!(
            ctx.get_attr(trs[0], "order"),
            Some(&Attribute::IntArray(vec![3, 1, 2, 0]))
        );
        // the output ShapeCast (over the transpose) carries the
        // as_shapecast loc
        let sc = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == SHAPE_CAST())
            .find(|&o| {
                ctx.defining_op(ctx.op(o).operands[0])
                    .map(|d| ctx.op(d).name == TRANSPOSE())
                    .unwrap_or(false)
            })
            .unwrap();
        assert_eq!(
            ctx.get_attr(sc, "shape_value"),
            Some(&Attribute::IntArray(vec![512, 512, 3, 3]))
        );
        assert!(ctx
            .op(sc)
            .loc
            .as_deref()
            .unwrap_or_default()
            .ends_with("as_shapecast"));
    }

    /// @ConvertReverseToGroupConvolutionWithAxesOfNonHW — the
    /// two-axis non-HW form: the NWCH input transpose + the NHWC
    /// output transpose.
    #[test]
    fn test_convert_axes_non_hw() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = reverse(
            &mut ctx,
            body,
            ty(vec![512, 3, 3, 512], ElemType::F16),
            vec![1, 2],
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertReverseToDWConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let trs: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == TRANSPOSE())
            .collect();
        assert_eq!(
            trs.len(),
            3,
            "transpose_in, the [W,C,H,N] one, transpose_out"
        );
        // transpose_in: #NWCH = [0, 3, 1, 2]
        assert_eq!(
            trs.iter()
                .map(|&t| ctx.get_attr(t, "order").cloned())
                .collect::<Vec<_>>(),
            vec![
                Some(Attribute::IntArray(vec![0, 3, 1, 2])),
                Some(Attribute::IntArray(vec![3, 1, 2, 0])),
                Some(Attribute::IntArray(vec![0, 2, 3, 1])),
            ]
        );
    }

    /// @NotConvertReverseToGroupConvolutionWithDiscontinuousAxes — the
    /// contiguity decline.
    #[test]
    fn test_decline_discontinuous() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = reverse(
            &mut ctx,
            body,
            ty(vec![512, 512, 3, 3], ElemType::F16),
            vec![1, 3],
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertReverseToDWConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// @NotConvertReverseToGroupConvolutionWithLargeAxes — the
    /// maxKernelSize decline (9 > 8 on the stride gate too).
    #[test]
    fn test_decline_large_axes() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = reverse(
            &mut ctx,
            body,
            ty(vec![512, 512, 9, 9], ElemType::F16),
            vec![2, 3],
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertReverseToDWConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// @NotConvertReverseToGroupConvForUnsupportedDataType — the ui8
    /// decline.
    #[test]
    fn test_decline_ui8() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = reverse(
            &mut ctx,
            body,
            ty(vec![1, 512, 512, 3], ElemType::U8),
            vec![3],
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertReverseToDWConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }
}
