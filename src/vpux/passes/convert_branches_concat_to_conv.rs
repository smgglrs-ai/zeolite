//! `IE::ConvertBranchesConcatToConvPass` — dialect/IE/transforms/passes/
//! convert_branches_concat_to_conv.cpp (1201 l), the corpus-relevant
//! pattern 1:1.
//!
//! THE MILE-13 CONV −28 / Multiply(neg) −28 ROW OWNER (dump-first
//! pinned, probes probe-ds13-bcc / -bcc-after): the reference's
//! OptimizeSliceMultiplyConcat fires 28x on the rotate-half chains —
//! per layer `Concat(Slice(q,W=64)·(−1), Slice(q,W=64))` (the
//! `aten::neg` Multiply class) becomes a 1x1 Convolution over the
//! NHWC-cast q with OC-concatenated shifted-diagonal weights
//! (`[64,128,1,1]` per slice, scale at (oc, offset+oc)). Measured
//! reference deltas (bcc BEFORE → AFTER): +28 Convolution, −28
//! Multiply, −56 Slice, +56 PermuteCast, +28 const, Concat net 0
//! (−28 rotate + 28 weights).
//!
//! The pass' other two patterns (OptimizeGroupConvConcat :271-648,
//! OptimizeConvConcat :650-878) decline on this graph by structure —
//! no IE.GroupConvolution exists at the pinned member (the walk
//! census), and no Concat-of-Convs site matches (the bcc AFTER counts
//! carry exactly the 28 slice-multiply products) — recorded scoped
//! no-fires, loud on reach.
//!
//! The pattern's precision gate (shouldSkipConcatRewriteByPrecision
//! :65-175): the F32/F64 arms are translated; the
//! net::PrecisionSensitiveOps lookup is structurally EMPTY on this
//! substrate (precision_info_utils.cpp:10-24 builds it from
//! net.PrecisionRequirementOp, which the ov IR import never creates —
//! the reference's own 28 fires prove the gate passes there).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{drivers, Pass, PassContext, PassError};

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn is_name(ctx: &IrContext, op: OpId, name: &OpName) -> bool {
    ctx.op(op).name == *name
}

fn has_one_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.value(v).uses.len() == 1
}

/// convert_branches_concat_to_conv.cpp:49-62
/// `peelPrecisionChangingCasts` — IE.Convert/IE.QuantizeCast chains.
fn peel_precision_changing_casts(ctx: &IrContext, mut value: ValueId) -> ValueId {
    loop {
        match ctx.defining_op(value) {
            Some(op)
                if is_name(ctx, op, &OpName::new("IE", "Convert"))
                    || is_name(ctx, op, &OpName::new("IE", "QuantizeCast")) =>
            {
                value = ctx.op(op).operands[0];
            }
            _ => return value,
        }
    }
}

/// IE::utils::hasF32OrF64Precision — the NCE-legality arm of the
/// precision gate (:105-115, :126-133 and the path-level :141-175).
fn has_f32_or_f64_precision(ctx: &IrContext, v: ValueId) -> bool {
    matches!(
        ctx.value(v).ty.elem_type,
        crate::vpux::ir::types::ElemType::F32 | crate::vpux::ir::types::ElemType::F64
    )
}

/// One matched input chain: the Slice plus its optional single-scale
/// Multiply (getValidConcatInputs' InputPattern, :906-912).
struct InputPattern {
    slice: OpId,
    multiply: Option<OpId>,
}

/// convert_branches_concat_to_vec.cpp:934-1035
/// `OptimizeSliceMultiplyConcat::getValidConcatInputs`.
fn get_valid_concat_inputs(ctx: &IrContext, concat: OpId) -> Result<Vec<InputPattern>, String> {
    let od = ctx.op(concat);
    let out_ty = ctx.value(od.results[0]).ty.clone();
    // :940-944 — the concat output must be NCHW
    if out_ty.order != DimsOrder::NCHW {
        return Err("decline: concat output is not NCHW".into());
    }
    let concat_out_shape = out_ty.shape.raw().to_vec();
    const SUPPORTED_SLICE_CONCAT_DIM: usize = 3; // Dims4D::Act::W

    let mut maybe_root: Option<ValueId> = None;
    let mut concat_inputs = Vec::with_capacity(od.operands.len());
    let mut num_of_multiply_ops = 0usize;

    for &input in &od.operands {
        // :970-975 — concat on dim W only
        let in_shape = shape_of(ctx, input);
        let mut concat_dims = Vec::new();
        for (d, (a, b)) in in_shape.iter().zip(concat_out_shape.iter()).enumerate() {
            if a != b {
                concat_dims.push(d);
            }
        }
        if concat_dims.len() != 1 || concat_dims[0] != SUPPORTED_SLICE_CONCAT_DIM {
            return Err("decline: unsupported concat dimension".into());
        }
        // :977-987 — the Slice on the input chain (Multiply optional)
        let def = ctx
            .defining_op(input)
            .ok_or_else(|| "decline: concat input is a block arg".to_string())?;
        let (slice, multiply) = if is_name(ctx, def, &OpName::new("IE", "Slice")) {
            (def, None)
        } else if is_name(ctx, def, &OpName::new("IE", "Multiply")) {
            let slice = ctx
                .defining_op(ctx.op(def).operands[0])
                .filter(|&s| is_name(ctx, s, &OpName::new("IE", "Slice")))
                .ok_or_else(|| "decline: no SliceOp on the multiply chain".to_string())?;
            (slice, Some(def))
        } else {
            return Err("decline: no SliceOp/MultiplyOp on the input chain".into());
        };
        if !has_one_use(ctx, ctx.op(slice).results[0]) {
            return Err("decline: slice has multiple uses".into());
        }
        // :994-998 — slice on dim W only
        let source = ctx.op(slice).operands[0];
        let src_shape = shape_of(ctx, source);
        let slice_shape = shape_of(ctx, ctx.op(slice).results[0]);
        let mut slice_dims = Vec::new();
        for (d, (a, b)) in src_shape.iter().zip(slice_shape.iter()).enumerate() {
            if a != b {
                slice_dims.push(d);
            }
        }
        if slice_dims.len() != 1 || slice_dims[0] != SUPPORTED_SLICE_CONCAT_DIM {
            return Err("decline: unsupported slice dimension".into());
        }
        // :1000-1004 — the sibling slices share the parent
        match maybe_root {
            None => maybe_root = Some(source),
            Some(root) if root != source => {
                return Err("decline: sibling slices have different parents".into())
            }
            _ => {}
        }
        match multiply {
            None => concat_inputs.push(InputPattern {
                slice,
                multiply: None,
            }),
            Some(mul) => {
                // :1012-1022 — the multiply must have a single-value
                // const scale
                if !has_one_use(ctx, ctx.op(mul).results[0]) {
                    return Err("decline: multiply has multiple uses".into());
                }
                let scale = ctx.op(mul).operands[1];
                let scale_def = ctx.defining_op(scale);
                let single = scale_def
                    .map(|c| is_name(ctx, c, &OpName::new("const", "Declare")))
                    .unwrap_or(false)
                    && shape_of(ctx, scale).iter().product::<i64>() == 1;
                if !single {
                    return Err("decline: multiply scale is not a single-value constant".into());
                }
                num_of_multiply_ops += 1;
                concat_inputs.push(InputPattern {
                    slice,
                    multiply: Some(mul),
                });
            }
        }
    }
    if maybe_root.is_none() {
        return Err("decline: no root".into());
    }
    // :1029-1032 — at least one multiply on the chain
    if num_of_multiply_ops == 0 {
        return Err("decline: no MultiplyOp on any input chain".into());
    }
    Ok(concat_inputs)
}

/// The multiply's splat scale as f32 (constContent.getSplatValue<float>,
/// :1119-1120 — the const's declared element type read at f32).
fn splat_scale_f32(ctx: &IrContext, multiply: OpId) -> Result<f32, String> {
    let scale = ctx.op(multiply).operands[1];
    let decl = ctx
        .defining_op(scale)
        .ok_or_else(|| "multiply input is not a constant".to_string())?;
    let bytes = ie::const_bytes_at_type(ctx, decl).ok_or_else(|| {
        "OptimizeSliceMultiplyConcat: the scale const has no readable content".to_string()
    })?;
    match ctx.value(scale).ty.elem_type {
        crate::vpux::ir::types::ElemType::F16 => {
            let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
            Ok(ie::f16_bits_to_f32_pub(bits))
        }
        crate::vpux::ir::types::ElemType::F32 => {
            Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        other => Err(format!(
            "OptimizeSliceMultiplyConcat: unsupported scale element type {other:?}"
        )),
    }
}

/// convert_branches_concat_to_conv.cpp:1037-1058
/// `createWeightsForScale` — the [OC, IC, 1, 1] shifted-diagonal
/// filter: weights[oc * (ic*ky*kx) + offset + oc] = scale.
fn create_weights_for_scale(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    weights_shape: Vec<i64>,
    elem: crate::vpux::ir::types::ElemType,
    offset: i64,
    scale: f32,
) -> Result<ValueId, String> {
    let (oc, ic, ky, kx) = (
        weights_shape[0],
        weights_shape[1],
        weights_shape[2],
        weights_shape[3],
    );
    let total = (oc * ic * ky * kx) as usize;
    // the f32 buffer -> the const's declared element type
    let mut values_f32 = vec![0f32; total];
    let weights_size_per_oc = (ic * ky * kx) as usize;
    for oc_index in 0..oc as usize {
        let inner_offset = offset as usize + oc_index;
        values_f32[oc_index * weights_size_per_oc + inner_offset] = scale;
    }
    let bytes: Vec<u8> = match elem {
        crate::vpux::ir::types::ElemType::F16 => values_f32
            .iter()
            .flat_map(|v| {
                crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(*v).to_le_bytes()
            })
            .collect(),
        crate::vpux::ir::types::ElemType::F32 => {
            values_f32.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
        other => {
            return Err(format!(
                "createWeightsForScale: unsupported weights element type {other:?}"
            ))
        }
    };
    // Const::buildWeightsConst — OIYX order (the identity permutation,
    // the default 4D order in the substrate)
    let ty = NdType::new(
        Shape(weights_shape),
        DimsOrder::from_num_dims(4),
        elem,
        MemoryKind::DDR,
    );
    let op = rw.create_before(anchor, OpName::new("const", "Declare"), vec![], vec![ty]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "content",
        Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
    );
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(bytes.into()));
    Ok(rw.ctx.op(op).results[0])
}

/// convert_branches_concat_to_conv.cpp:905-1153
/// `OptimizeSliceMultiplyConcat`.
struct OptimizeSliceMultiplyConcat;

impl RewritePattern for OptimizeSliceMultiplyConcat {
    fn name(&self) -> &'static str {
        "ConvertBranchesConcatToConvPass::OptimizeSliceMultiplyConcat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_branches_concat_to_conv.cpp:905-1153"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Concat") {
            return Ok(false);
        }
        let inputs = match get_valid_concat_inputs(rw.ctx, op) {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
        // shouldSkipConcatRewriteByPrecision (:1074-1087): the F32/F64
        // gates on the concat output, the input values and the slice
        // roots (cast-peeled); the PrecisionSensitiveOps lookup is
        // structurally empty on this substrate (see the module doc)
        let out = rw.ctx.op(op).results[0];
        if has_f32_or_f64_precision(rw.ctx, out) {
            return Ok(false);
        }
        for input in &inputs {
            let input_value = match input.multiply {
                Some(m) => rw.ctx.op(m).results[0],
                None => rw.ctx.op(input.slice).results[0],
            };
            if has_f32_or_f64_precision(rw.ctx, input_value) {
                return Ok(false);
            }
            let root = rw.ctx.op(input.slice).operands[0];
            if has_f32_or_f64_precision(rw.ctx, root) {
                return Ok(false);
            }
            let peeled = peel_precision_changing_casts(rw.ctx, root);
            if peeled != root && has_f32_or_f64_precision(rw.ctx, peeled) {
                return Ok(false);
            }
        }

        let loc_base = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let root = rw.ctx.op(inputs[0].slice).operands[0];
        // :1093-1099 — the NHWC input cast (identity mem_perm)
        let input_cast = ie::create_permute_cast(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &ie::append_loc_str(&loc_base, "branches_concat_to_conv_permute_cast_in"),
            root,
            DimsOrder::NHWC,
            DimsOrder::from_num_dims(4),
        )?;
        let input_cast_out = rw.ctx.op(input_cast).results[0];

        // :1101-1130 — the per-slice weights
        let elem = rw.ctx.value(out).ty.elem_type;
        let mut new_weights = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            let slice_offsets = rw
                .ctx
                .get_attr(input.slice, "static_offsets")
                .and_then(|a| a.as_int_array())
                .ok_or_else(|| "slice without static_offsets".to_string())?;
            let slice_shape = shape_of(rw.ctx, rw.ctx.op(input.slice).results[0]);
            let num_ic = shape_of(rw.ctx, input_cast_out)[1];
            let num_oc = slice_shape[3];
            let offset = slice_offsets[3];
            let scale = match input.multiply {
                Some(m) => splat_scale_f32(rw.ctx, m)?,
                None => 1.0,
            };
            new_weights.push(create_weights_for_scale(
                rw,
                op,
                &ie::append_loc_str(
                    &loc_base,
                    &format!("branches_concat_to_conv_weights_slice_{index}"),
                ),
                vec![num_oc, num_ic, 1, 1],
                elem,
                offset,
                scale,
            )?);
        }

        // :1132-1133 — the OC concat of the weights
        let w_shape = shape_of(rw.ctx, new_weights[0]);
        let total_oc: i64 = new_weights.iter().map(|&w| shape_of(rw.ctx, w)[0]).sum();
        let mut concat_shape = w_shape.clone();
        concat_shape[0] = total_oc;
        let w_ty = NdType::new(
            Shape(concat_shape),
            DimsOrder::from_num_dims(4),
            elem,
            MemoryKind::DDR,
        );
        let weights_concat = rw.create_before(
            op,
            OpName::new("IE", "Concat"),
            new_weights.clone(),
            vec![w_ty],
        );
        rw.ctx.op_mut(weights_concat).loc = Some(ie::append_loc_str(
            &loc_base,
            "branches_concat_to_conv_weights",
        ));
        rw.ctx.set_attr(
            weights_concat,
            "per_axis",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        let weights_value = rw.ctx.op(weights_concat).results[0];

        // :1135-1142 — the Convolution (strides 1, pads 0, dilations 1)
        // over the NHWC cast, output NHWC (changeDimsOrder)
        let in_logical = shape_of(rw.ctx, input_cast_out);
        let conv_out_shape = vec![in_logical[0], total_oc, in_logical[2], in_logical[3]];
        let conv_ty = NdType::new(
            Shape(conv_out_shape),
            DimsOrder::NHWC,
            elem,
            rw.ctx.value(input_cast_out).ty.mem_kind,
        );
        let conv = rw.create_before(
            op,
            ie::CONVOLUTION(),
            vec![input_cast_out, weights_value],
            vec![conv_ty],
        );
        rw.ctx.op_mut(conv).loc = Some(ie::append_loc_str(&loc_base, "branches_concat_to_conv"));
        for (k, v) in [
            ("strides", Attribute::IntArray(vec![1, 1])),
            ("pads_begin", Attribute::IntArray(vec![0, 0])),
            ("pads_end", Attribute::IntArray(vec![0, 0])),
            ("dilations", Attribute::IntArray(vec![1, 1])),
        ] {
            rw.ctx.set_attr(conv, k, v);
        }
        let conv_out = rw.ctx.op(conv).results[0];

        // :1144-1148 — the output cast back to NCHW
        let output_cast = ie::create_permute_cast(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &ie::append_loc_str(&loc_base, "branches_concat_to_conv_permute_cast_out"),
            conv_out,
            DimsOrder::NCHW,
            DimsOrder::from_num_dims(4),
        )?;
        let output = rw.ctx.op(output_cast).results[0];
        rw.replace_op(op, &[output]);
        Ok(true)
    }
}

/// convert_branches_concat_to_conv.cpp:1174-1191 `safeRunOnFunc` —
/// collectOpsAndApplyPatterns over the three patterns (the two
/// non-firing ones are the recorded scoped no-fires, see the module
/// doc).
pub struct ConvertBranchesConcatToConvPass;

impl Pass for ConvertBranchesConcatToConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-branches-concat-to-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_branches_concat_to_conv.cpp:1174-1191"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = crate::vpux::ir::rewriter::PatternSet::new();
            set.add(Box::new(OptimizeSliceMultiplyConcat));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.convert-branches-concat-to-conv",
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

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn slice(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        source: ValueId,
        offset: i64,
        size: i64,
    ) -> OpId {
        let s = b.create(
            OpName::new("IE", "Slice"),
            vec![source],
            vec![f16(vec![1, 12, 1, size])],
            body,
        );
        b.ctx().set_attr(
            s,
            "static_offsets",
            Attribute::IntArray(vec![0, 0, 0, offset]),
        );
        b.ctx()
            .set_attr(s, "static_sizes", Attribute::IntArray(vec![1, 12, 1, size]));
        s
    }

    fn neg_one_const(b: &mut OpBuilder, body: crate::vpux::ir::BlockId) -> OpId {
        let c = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![f16(vec![1, 1, 1, 1])],
            body,
        );
        let bits = crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(-1.0);
        b.ctx().set_attr(
            c,
            "content_bytes",
            Attribute::Bytes(bits.to_le_bytes().to_vec().into()),
        );
        c
    }

    /// The rotate-half form: Concat(Slice(64..128)·(−1), Slice(0..64))
    /// on W becomes PermuteCast + Convolution + PermuteCast with the
    /// shifted-diagonal [128,128,1,1] weights.
    #[test]
    fn slice_multiply_concat_becomes_conv() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (concat,);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let q = b.ctx().add_block_arg(body, f16(vec![1, 12, 1, 128]));
            let s1 = slice(&mut b, body, q, 64, 64);
            let s2 = slice(&mut b, body, q, 0, 64);
            let negc = neg_one_const(&mut b, body);
            let (s1v, negv) = (b.ctx().op(s1).results[0], b.ctx().op(negc).results[0]);
            let mul = b.create(
                OpName::new("IE", "Multiply"),
                vec![s1v, negv],
                vec![f16(vec![1, 12, 1, 64])],
                body,
            );
            b.ctx()
                .set_attr(mul, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            let (mulv, s2v) = (b.ctx().op(mul).results[0], b.ctx().op(s2).results[0]);
            concat = b.create(
                OpName::new("IE", "Concat"),
                vec![mulv, s2v],
                vec![f16(vec![1, 12, 1, 128])],
                body,
            );
            b.ctx().set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 0, 0, 0, 64]),
            );
            b.ctx().op_mut(concat).loc = Some("rot".into());
            let out = b.ctx().op(concat).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(OptimizeSliceMultiplyConcat
            .match_and_rewrite(concat, &mut rw)
            .unwrap());
        let mut counts = std::collections::BTreeMap::new();
        for o in ctx.walk_block(body) {
            *counts.entry(ctx.op(o).name.to_string()).or_insert(0) += 1;
        }
        assert_eq!(counts.get("IE.Convolution"), Some(&1));
        assert_eq!(counts.get("IE.PermuteCast"), Some(&2));
        assert_eq!(counts.get("IE.Concat"), Some(&1)); // the weights concat
                                                       // the neg Multiply is trivially dead (the driver's local-DCE
                                                       // sweep erases it; the pattern's contract is the replacement)
        let mul_result = {
            let muls: Vec<OpId> = ctx
                .walk_block(body)
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("IE", "Multiply"))
                .collect();
            assert_eq!(muls.len(), 1);
            ctx.op(muls[0]).results[0]
        };
        assert!(ctx.value(mul_result).uses.is_empty());
        // the conv reads the NHWC cast of q with the OC-concat weights
        let conv = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "Convolution"))
            .unwrap();
        let weights = ctx.op(conv).operands[1];
        let w_shape = ctx.value(weights).ty.shape.raw().to_vec();
        assert_eq!(w_shape, vec![128, 128, 1, 1]);
        // the weights are the OC-concat of two [64,128,1,1] consts:
        // slice0 (offset 64) scale 1.0 at (oc, 64+oc); slice1 (offset 0)
        // scale -1.0 at (oc, oc) — read through the concat's operands
        // (the const fold happens in the canonicalizer, not here)
        let w_concat = ctx.defining_op(weights).unwrap();
        assert_eq!(ctx.op(w_concat).name, OpName::new("IE", "Concat"));
        let const_bytes = |i: usize| -> Vec<u8> {
            let c = ctx.defining_op(ctx.op(w_concat).operands[i]).unwrap();
            match ctx.get_attr(c, "content_bytes") {
                Some(a) => a.as_byte_slice().map(|b| b.to_vec()).unwrap(),
                _ => panic!("weights const bytes"),
            }
        };
        let read = |bytes: &[u8], i: usize| {
            ie::f16_bits_to_f32_pub(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]))
        };
        let b0 = const_bytes(0);
        let b1 = const_bytes(1);
        // block 0 = the neg-mul chain (offset 64, scale -1): row 0
        // col 64 carries -1
        assert_eq!(read(&b0, 64), -1.0);
        assert_eq!(read(&b0, 0), 0.0);
        // block 1 = the plain slice (offset 0, scale +1): row 0 col 0
        assert_eq!(read(&b1, 0), 1.0);
        assert_eq!(read(&b1, 64), 0.0);
    }

    /// No multiply on the chain -> decline (numOfMultiplyOps == 0).
    #[test]
    fn declines_without_multiply() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let concat;
        {
            let mut b = OpBuilder::new(&mut ctx);
            let q = b.ctx().add_block_arg(body, f16(vec![1, 12, 1, 128]));
            let s1 = slice(&mut b, body, q, 64, 64);
            let s2 = slice(&mut b, body, q, 0, 64);
            let (s1v, s2v) = (b.ctx().op(s1).results[0], b.ctx().op(s2).results[0]);
            concat = b.create(
                OpName::new("IE", "Concat"),
                vec![s1v, s2v],
                vec![f16(vec![1, 12, 1, 128])],
                body,
            );
            b.ctx().set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 0, 0, 0, 64]),
            );
            let out = b.ctx().op(concat).results[0];
            b.create(OpName::new("func", "return"), vec![out], vec![], body);
        }
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(!OptimizeSliceMultiplyConcat
            .match_and_rewrite(concat, &mut rw)
            .unwrap());
    }
}
