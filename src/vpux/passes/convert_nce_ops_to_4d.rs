//! ConvertNceOpsTo4DPass — 1:1 from
//! `dialect/IE/transforms/passes/convert_nce_ops_to_4d.cpp`
//! (AdjustShape member at NPU40XX/dialect/IE/transforms/pipelines.cpp:234).
//!
//! Corpus fire analysis (PROVEN by the gate): the pass targets
//! Convolution/GroupConvolution/TransposedConvolution/GroupTransposed-
//! Convolution with 3D inputs and MaxPool/AvgPool (NOT MaxPool8) with
//! 3D inputs or non-trivial 5D forms — the corpus' convs are 4D and its
//! pools are IE.MaxPool8Op (a different op, outside the target), so the
//! pass is a verified no-op on every entry.

use crate::vpux::dialect::ie;
use crate::vpux::ir::types::{DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, TypeConverter,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// selectNonTrivialAxis (convert_nce_ops_to_4d.cpp:38-55): Dim(1) when
/// the input's first dim > 1 and the last dims match (or an adjacent
/// 4D AffineReshape has H==1), else Dim(0).
fn select_non_trivial_axis(
    ctx: &IrContext,
    op: OpId,
    in_reshape: Option<OpId>,
    out_reshape: Option<OpId>,
) -> i64 {
    let orig_input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw();
    let orig_output_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw();
    if orig_input_shape[0] > 1
        && orig_output_shape.last().copied().unwrap_or(0) == *orig_input_shape.last().unwrap_or(&0)
    {
        return 1;
    }
    if let (Some(ir), Some(orr)) = (in_reshape, out_reshape) {
        let in_shape = ctx.value(ctx.op(ir).operands[0]).ty.shape.raw();
        let out_shape = ctx.value(ctx.op(orr).results[0]).ty.shape.raw();
        if in_shape.len() == 4 && out_shape.len() == 4 && (in_shape[2] == 1 || out_shape[2] == 1) {
            return 1;
        }
    }
    0
}

/// extendTensor (:57-68): insert a 1 dim at (rank - nonTrivialAxis);
/// createOrFold (identity folds, const inputs fold).
fn extend_tensor(
    rw: &mut ConversionDriver,
    anchor: OpId,
    loc_suffix: &str,
    input: ValueId,
    non_trivial_axis: i64,
) -> ValueId {
    let shape: Vec<i64> = rw.ctx.value(input).ty.shape.raw().to_vec();
    let mut new_shape = shape;
    let at = new_shape.len() - non_trivial_axis as usize;
    new_shape.insert(at, 1);
    let loc = ie::take_op_loc(rw.ctx, anchor, loc_suffix);
    ie::create_or_fold_reshape(
        rw.ctx,
        crate::vpux::ir::InsertPos::Before(anchor),
        &loc,
        input,
        new_shape,
    )
}

/// append (:70-74): insert `value` into an IntArray attr at
/// (len - nonTrivialAxis).
fn append_attr(
    ctx: &IrContext,
    op: OpId,
    name: &str,
    value: i64,
    non_trivial_axis: i64,
) -> Attribute {
    let mut vector: Vec<i64> = ctx
        .get_attr(op, name)
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let at = vector.len() - non_trivial_axis as usize;
    vector.insert(at, value);
    Attribute::IntArray(vector)
}

/// composeTensorOnCD (:76-85): 5D [N,C,D,H,W] -> [N, C*D, H, W].
fn compose_tensor_on_cd(
    rw: &mut ConversionDriver,
    anchor: OpId,
    loc_suffix: &str,
    input: ValueId,
) -> ValueId {
    let shape: Vec<i64> = rw.ctx.value(input).ty.shape.raw().to_vec();
    let new_shape = vec![shape[0], shape[1] * shape[2], shape[3], shape[4]];
    let loc = ie::take_op_loc(rw.ctx, anchor, loc_suffix);
    ie::create_or_fold_reshape(
        rw.ctx,
        crate::vpux::ir::InsertPos::Before(anchor),
        &loc,
        input,
        new_shape,
    )
}

fn erase_attr_begin(ctx: &IrContext, op: OpId, name: &str) -> Attribute {
    let mut vector: Vec<i64> = ctx
        .get_attr(op, name)
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    if !vector.is_empty() {
        vector.remove(0);
    }
    Attribute::IntArray(vector)
}

/// ConvGeneralExpansion (convert_nce_ops_to_4d.cpp:96-166).
pub struct ConvGeneralExpansion {
    pub root: OpName,
}

impl ConversionPattern for ConvGeneralExpansion {
    fn name(&self) -> &'static str {
        "ConvertNceOpsTo4DPass::ConvGeneralExpansion"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_nce_ops_to_4d.cpp:96-166"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let in_reshape = rw
            .ctx
            .defining_op(rw.ctx.op(op).operands[0])
            .filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "AffineReshape"));
        let out_reshape = {
            let out = rw.ctx.op(op).results[0];
            rw.ctx
                .value(out)
                .uses
                .first()
                .map(|u| u.op)
                .filter(|&u| rw.ctx.op(u).name == OpName::new("IE", "AffineReshape"))
        };
        let non_trivial_axis = select_non_trivial_axis(rw.ctx, op, in_reshape, out_reshape);

        let new_input = extend_tensor(
            rw,
            op,
            "extended_input",
            rw.ctx.op(op).operands[0],
            non_trivial_axis,
        );
        let new_filter = extend_tensor(
            rw,
            op,
            "extended_filter",
            rw.ctx.op(op).operands[1],
            non_trivial_axis,
        );

        // inferReturnTypes(SHAPE|LAYOUT) (:157): the appended spatial dim
        // carries kernel 1 / stride 1 / pad 0, so the new output shape is
        // the original with a 1 inserted at (rank - nonTrivialAxis); the
        // layout is the rank-canonical order.
        let orig_out: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let mut new_out = orig_out;
        let at = new_out.len() - non_trivial_axis as usize;
        new_out.insert(at, 1);
        let out_ty = {
            let ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
            NdType::new(
                Shape(new_out),
                DimsOrder::from_num_dims(4),
                ty.elem_type,
                ty.mem_kind,
            )
        };

        let new_conv = rw.clone_op(op, vec![new_input, new_filter], vec![out_ty]);
        for (name, value) in [
            ("strides", 1),
            ("pads_begin", 0),
            ("pads_end", 0),
            ("dilations", 1),
        ] {
            let attr = append_attr(rw.ctx, op, name, value, non_trivial_axis);
            rw.ctx.set_attr(new_conv, name, attr);
        }
        // handleTransposedConvOpOutPaddingAttr (:108-115)
        if rw.ctx.op(op).name.op.contains("TransposedConvolution") {
            let attr = append_attr(rw.ctx, op, "spatial_output_padding", 0, non_trivial_axis);
            rw.ctx.set_attr(new_conv, "spatial_output_padding", attr);
        }

        // replaceOpWithNewOp<IE::ReshapeOp>(origOp, newConv result, orig
        // output shape) + extendOpLoc(outReshape, "out_reshape") (:159-162)
        let new_result = rw.ctx.op(new_conv).results[0];
        let loc = ie::take_op_loc(rw.ctx, op, "out_reshape");
        let orig_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_reshape = ie::create_or_fold_reshape(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &loc,
            new_result,
            orig_shape,
        );
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// PoolingGeneralExpansion (convert_nce_ops_to_4d.cpp:172-234).
pub struct PoolingGeneralExpansion {
    pub root: OpName,
}

impl ConversionPattern for PoolingGeneralExpansion {
    fn name(&self) -> &'static str {
        "ConvertNceOpsTo4DPass::PoolingGeneralExpansion"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_nce_ops_to_4d.cpp:172-234"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let is_input_shape_3d = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.shape.raw().len() == 3;

        let in_reshape = rw
            .ctx
            .defining_op(rw.ctx.op(op).operands[0])
            .filter(|&d| rw.ctx.op(d).name == OpName::new("IE", "AffineReshape"));
        let out_reshape = {
            let out = rw.ctx.op(op).results[0];
            rw.ctx
                .value(out)
                .uses
                .first()
                .map(|u| u.op)
                .filter(|&u| rw.ctx.op(u).name == OpName::new("IE", "AffineReshape"))
        };
        let non_trivial_axis = select_non_trivial_axis(rw.ctx, op, in_reshape, out_reshape);

        let new_input = if is_input_shape_3d {
            extend_tensor(
                rw,
                op,
                "in_reshape",
                rw.ctx.op(op).operands[0],
                non_trivial_axis,
            )
        } else {
            compose_tensor_on_cd(rw, op, "in_reshape", rw.ctx.op(op).operands[0])
        };

        // inferReturnTypes (:225): the 3D path appends a unit spatial dim
        // (kernel 1/stride 1/pad 0 -> output 1 on it); the 5D path
        // collapses C*D — the output keeps the ORIGINAL output shape's
        // first four dims... the new output is the ORIGINAL output shape
        // minus its leading dim (the D axis merges into C).
        let orig_out: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let new_out: Vec<i64> = if is_input_shape_3d {
            let mut s = orig_out;
            let at = s.len() - non_trivial_axis as usize;
            s.insert(at, 1);
            s
        } else {
            // 5D input: out [N, C', H, W, ...] with the D dim consumed by
            // the kernel — composeTensorOnCD makes the pool 4D, so the
            // output is the 4D prefix of the original
            orig_out.iter().take(4).copied().collect()
        };
        let out_ty = {
            let ty = rw.ctx.value(rw.ctx.op(op).results[0]).ty.clone();
            NdType::new(
                Shape(new_out),
                DimsOrder::from_num_dims(4),
                ty.elem_type,
                ty.mem_kind,
            )
        };

        let new_pool = rw.clone_op(op, vec![new_input], vec![out_ty]);
        for name in ["kernel", "strides", "pads_begin", "pads_end"] {
            let attr = if is_input_shape_3d {
                let value = match name {
                    "kernel" | "strides" => 1,
                    _ => 0,
                };
                append_attr(rw.ctx, op, name, value, non_trivial_axis)
            } else {
                erase_attr_begin(rw.ctx, op, name)
            };
            rw.ctx.set_attr(new_pool, name, attr);
        }

        let new_result = rw.ctx.op(new_pool).results[0];
        let loc = ie::take_op_loc(rw.ctx, op, "out_reshape");
        let orig_shape: Vec<i64> = rw
            .ctx
            .value(rw.ctx.op(op).results[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let out_reshape = ie::create_or_fold_reshape(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &loc,
            new_result,
            orig_shape,
        );
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

pub struct ConvertNceOpsTo4DPass;

impl Pass for ConvertNceOpsTo4DPass {
    fn name(&self) -> &'static str {
        "IE.convert-nce-ops-to-4d"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_nce_ops_to_4d.cpp:276-312 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let pass = "IE.convert-nce-ops-to-4d";
        let block = module.module_block();

        // The identity converter (the pass has no type converter — its
        // patterns are plain OpRewritePatterns; the driver still needs
        // one for the remap machinery).
        let converter = TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()));

        let mut target = ConversionTarget::new();
        // isLegalNceOp (:279-282): input rank != 3
        let legal_conv = |ctx: &IrContext, op: OpId, _c: &TypeConverter| {
            ctx.value(ctx.op(op).operands[0]).ty.shape.raw().len() != 3
        };
        for name in [
            "Convolution",
            "TransposedConvolution",
            "GroupTransposedConvolution",
        ] {
            target.add_dynamic_op(OpName::new("IE", name), Box::new(legal_conv));
        }
        // isLegalGroupConvOp (:284-288): filter rank + hasGroups != 4
        target.add_dynamic_op(
            OpName::new("IE", "GroupConvolution"),
            Box::new(|ctx, op, _c| {
                let filter_rank = ctx.value(ctx.op(op).operands[1]).ty.shape.raw().len();
                let has_groups = ctx
                    .get_attr(op, "groups")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0)
                    != 0;
                (filter_rank as i64 + has_groups as i64) != 4
            }),
        );
        // isLegalPoolNceOp (:236-261)
        let legal_pool = |ctx: &IrContext, op: OpId, _c: &TypeConverter| {
            let input_shape = ctx.value(ctx.op(op).operands[0]).ty.shape.raw();
            if input_shape.len() == 3 {
                return false;
            }
            if input_shape.len() == 5 {
                let kernel: Vec<i64> = ctx
                    .get_attr(op, "kernel")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                if kernel.first().copied().unwrap_or(0) != 1 {
                    return true;
                }
                let attr_d_eq = |name: &str, value: i64| -> bool {
                    let v: Vec<i64> = ctx
                        .get_attr(op, name)
                        .and_then(|a| a.as_int_array())
                        .map(|a| a.to_vec())
                        .unwrap_or_default();
                    v.len() == 3 && v[0] == value
                };
                return !attr_d_eq("strides", 1)
                    || !attr_d_eq("pads_begin", 0)
                    || !attr_d_eq("pads_end", 0);
            }
            true
        };
        for name in ["MaxPool", "AvgPool"] {
            target.add_dynamic_op(OpName::new("IE", name), Box::new(legal_pool));
        }
        target.add_legal_op(OpName::new("IE", "Reshape"));
        target.add_legal_op(OpName::new("const", "Declare"));

        let patterns: Vec<Box<dyn ConversionPattern>> = vec![
            Box::new(ConvGeneralExpansion {
                root: OpName::new("IE", "Convolution"),
            }),
            Box::new(ConvGeneralExpansion {
                root: OpName::new("IE", "GroupConvolution"),
            }),
            Box::new(ConvGeneralExpansion {
                root: OpName::new("IE", "TransposedConvolution"),
            }),
            Box::new(ConvGeneralExpansion {
                root: OpName::new("IE", "GroupTransposedConvolution"),
            }),
            Box::new(PoolingGeneralExpansion {
                root: OpName::new("IE", "MaxPool"),
            }),
            Box::new(PoolingGeneralExpansion {
                root: OpName::new("IE", "AvgPool"),
            }),
        ];

        let mut driver = ConversionDriver::new(module, vec![converter]);
        driver
            .apply_partial_conversion(block, &target, patterns)
            .map_err(|e| PassError { pass, message: e })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind};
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

    /// A 3D-input conv [N,C,H] -> [N,CO,H']: extended to [N,C,H,1] with
    /// the appended kernel/stride/pad dims.
    #[test]
    fn conv_3d_input_expands() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let conv = {
            let mut b = OpBuilder::new(&mut ctx);
            let inp = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 8, 24])],
                body,
            );
            let flt = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![16, 8, 3])],
                body,
            );
            let (iv, fv) = (b.ctx().op(inp).results[0], b.ctx().op(flt).results[0]);
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![iv, fv],
                vec![f16(vec![1, 16, 22])],
                body,
            );
            b.ctx().op_mut(conv).loc = Some("conv".into());
            for (k, v) in [
                ("strides", Attribute::IntArray(vec![1])),
                ("pads_begin", Attribute::IntArray(vec![0])),
                ("pads_end", Attribute::IntArray(vec![0])),
                ("dilations", Attribute::IntArray(vec![1])),
            ] {
                b.ctx().set_attr(conv, k, v);
            }
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
            conv
        };
        let _ = conv;
        ConvertNceOpsTo4DPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<&str> = ops.iter().map(|&o| ctx.op(o).name.op.as_str()).collect();
        // Add, Add, extended_input, extended_filter, Convolution, out_reshape
        assert_eq!(
            names,
            vec![
                "Add",
                "Add",
                "Reshape",
                "Reshape",
                "Convolution",
                "Reshape",
                "return"
            ]
        );
        let new_conv = ops[4];
        // the extended shapes: input [1,8,24,1], filter [16,8,3,1]
        let in_r = ctx
            .value(ctx.op(new_conv).operands[0])
            .ty
            .shape
            .raw()
            .to_vec();
        let flt_r = ctx
            .value(ctx.op(new_conv).operands[1])
            .ty
            .shape
            .raw()
            .to_vec();
        assert_eq!(in_r, vec![1, 8, 24, 1]);
        assert_eq!(flt_r, vec![16, 8, 3, 1]);
        // the conv output: [1,16,22,1]; the out reshape restores [1,16,22]
        assert_eq!(
            ctx.value(ctx.op(new_conv).results[0]).ty.shape.raw(),
            &[1, 16, 22, 1]
        );
        assert_eq!(
            ctx.value(ctx.op(ops[5]).results[0]).ty.shape.raw(),
            &[1, 16, 22]
        );
        // the appended attr dims
        assert_eq!(
            ctx.get_attr(new_conv, "strides")
                .and_then(|a| a.as_int_array()),
            Some(&[1, 1][..])
        );
        assert_eq!(
            ctx.get_attr(new_conv, "dilations")
                .and_then(|a| a.as_int_array()),
            Some(&[1, 1][..])
        );
    }
}
