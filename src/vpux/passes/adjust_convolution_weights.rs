//! IE.adjust-convolution-weights — 1:1 from
//! `dialect/IE/transforms/passes/adjust_convolution_weights.cpp`
//! (280 lines; pipelines.cpp:107 — the ExpandAndOptimizeActivationChannels
//! block, after optimize-slice-expand).
//!
//! `AdjustConvWeights` (cpp:62-96 + 149-236): an Expand over a Concat of
//! channel-sliced conv outputs feeding a Convolution — the conv's WEIGHTS
//! are re-sliced per concat branch (junk channels moved into the weights)
//! so the Expand disappears:
//!
//! ```text
//!   conv1 -> slice(C) ─┐
//!   conv2 ─────────────┴─ Concat(C) -> Expand(C) -> conv3
//! becomes
//!   conv1 -> slice's source ─┐
//!   conv2 ───────────────────┴─ Concat(C) -> conv3 (padded weights)
//! ```
//!
//! MILE-10: dump-pinned FIRE on the dsie LLM corpus (probe-band10b:
//! +58 IE.AffineReshape at this position — the old zdec2 "corpus no-op"
//! pin does NOT extend to this graph).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::expand_activation_channels::input_channel_alignment;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

fn expand_name() -> OpName {
    OpName::new("IE", "Expand")
}

/// IE/utils/slice_utils.cpp:30-33 `getSingleDiffAxis`.
fn get_single_diff_axis(in_shape: &[i64], out_shape: &[i64]) -> Option<usize> {
    let axes: Vec<usize> = in_shape
        .iter()
        .zip(out_shape.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    if axes.len() == 1 {
        Some(axes[0])
    } else {
        None
    }
}

/// IE/utils/expand_utils.cpp:672-679 `getExpandAxis`.
fn get_expand_axis(in_shape: &[i64], out_shape: &[i64]) -> Option<usize> {
    get_single_diff_axis(in_shape, out_shape)
}

fn slice_out_ty(in_ty: &NdType, sizes: &[i64]) -> NdType {
    NdType::new(
        Shape(sizes.to_vec()),
        in_ty.order,
        in_ty.elem_type,
        in_ty.mem_kind,
    )
}

fn create_slice_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    source: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(source).ty.clone();
    let out_ty = slice_out_ty(&in_ty, sizes);
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Slice"),
        vec![source],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(op, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    rw.ctx
        .set_attr(op, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    rw.ctx.op(op).results[0]
}

fn create_expand_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    pads_begin: &[i64],
    pads_end: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let mut shape = in_ty.shape.raw().to_vec();
    for (i, s) in shape.iter_mut().enumerate() {
        *s += pads_begin[i] + pads_end[i];
    }
    let out_ty = NdType::new(Shape(shape), in_ty.order, in_ty.elem_type, in_ty.mem_kind);
    let op = rw.create_before(anchor, expand_name(), vec![input], vec![out_ty]);
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(op, "pads_begin", Attribute::IntArray(pads_begin.to_vec()));
    rw.ctx
        .set_attr(op, "pads_end", Attribute::IntArray(pads_end.to_vec()));
    rw.ctx.op(op).results[0]
}

fn create_concat_op(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    inputs: &[ValueId],
    axis: usize,
) -> ValueId {
    let in_ty = rw.ctx.value(inputs[0]).ty.clone();
    let mut shape = in_ty.shape.raw().to_vec();
    shape[axis] = inputs
        .iter()
        .map(|&v| rw.ctx.value(v).ty.shape.raw()[axis])
        .sum();
    let out_ty = NdType::new(Shape(shape), in_ty.order, in_ty.elem_type, in_ty.mem_kind);
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Concat"),
        inputs.to_vec(),
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "per_axis",
        Attribute::Int {
            value: axis as i64,
            width: 64,
        },
    );
    rw.ctx.op(op).results[0]
}

/// cpp:98-147 `createNewWeights` — the filter sliced to the real IC,
/// then per-concat-branch sub-slices expanded by each branch's junk
/// channels, concatenated back on the filter IC axis (dim 1).
fn create_new_weights(
    rw: &mut PatternRewriter,
    conv: OpId,
    weights: ValueId,
    real_input_channel: i64,
    concat: OpId,
) -> ValueId {
    let ctx = &*rw.ctx;
    let weight_shape = ctx.value(weights).ty.shape.raw().to_vec();
    let mut real_sizes = weight_shape.clone();
    real_sizes[1] = real_input_channel;
    let zero_offsets = vec![0i64; weight_shape.len()];
    let conv_loc = ctx.op(conv).loc.clone().unwrap_or_default();
    let concat_inputs = ctx.op(concat).operands.clone();
    // the per-branch channel accounting (reads before the mutations)
    let mut real_channel_of_concat_inputs = Vec::new();
    let mut junk_channel_of_concat_inputs = Vec::new();
    for &input in &concat_inputs {
        if let Some(slice_op) = ctx.defining_op(input) {
            if ctx.op(slice_op).name == OpName::new("IE", "Slice") {
                let slice_input_shape = ctx
                    .value(ctx.op(slice_op).operands[0])
                    .ty
                    .shape
                    .raw()
                    .to_vec();
                let slice_output_shape = ctx.value(input).ty.shape.raw().to_vec();
                real_channel_of_concat_inputs.push(slice_output_shape[1]);
                junk_channel_of_concat_inputs.push(slice_input_shape[1] - slice_output_shape[1]);
                continue;
            }
        }
        let input_shape = ctx.value(input).ty.shape.raw().to_vec();
        real_channel_of_concat_inputs.push(input_shape[1]);
        junk_channel_of_concat_inputs.push(0);
    }
    let real_weights = create_slice_op(
        rw,
        conv,
        &format!("{conv_loc}.slice_weights"),
        weights,
        &zero_offsets,
        &real_sizes,
    );

    let mut new_concat_inputs = Vec::new();
    let mut sub_offsets = vec![0i64; weight_shape.len()];
    let mut sub_sizes = weight_shape.clone();
    let pad_begin = vec![0i64; weight_shape.len()];
    let mut pad_end = vec![0i64; weight_shape.len()];
    for i in 0..real_channel_of_concat_inputs.len() {
        sub_sizes[1] = real_channel_of_concat_inputs[i];
        let sub_slice = create_slice_op(
            rw,
            conv,
            &format!("{conv_loc}.slice_weights_{i}"),
            real_weights,
            &sub_offsets,
            &sub_sizes,
        );
        sub_offsets[1] += real_channel_of_concat_inputs[i];
        pad_end[1] = junk_channel_of_concat_inputs[i];
        let sub_expand = create_expand_op(
            rw,
            conv,
            &format!("{conv_loc}.expand_weights_{i}"),
            sub_slice,
            &pad_begin,
            &pad_end,
        );
        new_concat_inputs.push(sub_expand);
    }
    create_concat_op(
        rw,
        conv,
        &format!("{conv_loc}.concat_weights"),
        &new_concat_inputs,
        1,
    )
}

/// cpp:149-236 `AdjustConvWeights::matchAndRewrite`.
struct AdjustConvWeights;

impl RewritePattern for AdjustConvWeights {
    fn name(&self) -> &'static str {
        "AdjustConvWeights"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_convolution_weights.cpp:62-236"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(expand_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &*rw.ctx;
        if ctx.op(op).name != expand_name() {
            return Ok(false);
        }
        // :161-165 — quantized activations decline
        let input = ctx.op(op).operands[0];
        if ctx.value(input).ty.quant.is_some() {
            return Ok(false);
        }
        // :167-172 — the input is a single-use Concat
        let Some(concat) = ctx.defining_op(input) else {
            return Ok(false);
        };
        if ctx.op(concat).name != OpName::new("IE", "Concat")
            || ctx.op(concat).results.len() != 1
            || ctx.users(ctx.op(concat).results[0]).len() != 1
        {
            return Ok(false);
        }
        // :174-179 — the output feeds exactly one Convolution
        let expand_out = ctx.op(op).results[0];
        if ctx.users(expand_out).len() != 1 {
            return Ok(false);
        }
        let conv = ctx.users(expand_out)[0];
        if ctx.op(conv).name != OpName::new("IE", "Convolution") {
            return Ok(false);
        }
        // :181-185 — the filter must be a const
        let filter = ctx.op(conv).operands[1];
        match ctx.defining_op(filter) {
            Some(def) if ctx.op(def).name == OpName::new("const", "Declare") => {}
            _ => return Ok(false),
        }

        // :187-217 — every concat input is either a plain value or a
        // Slice on the CHANNEL axis; at least one Slice required
        let mut concat_inputs = Vec::new();
        let mut has_slice = false;
        for &cin in &ctx.op(concat).operands.clone() {
            if let Some(slice_op) = ctx.defining_op(cin) {
                if ctx.op(slice_op).name == OpName::new("IE", "Slice") {
                    let slice_in_shape = ctx
                        .value(ctx.op(slice_op).operands[0])
                        .ty
                        .shape
                        .raw()
                        .to_vec();
                    let slice_out_shape = ctx.value(cin).ty.shape.raw().to_vec();
                    let Some(slice_axis) = get_single_diff_axis(&slice_in_shape, &slice_out_shape)
                    else {
                        return Ok(false);
                    };
                    // :207-210 — only slices on C
                    if slice_axis != 1 {
                        return Ok(false);
                    }
                    has_slice = true;
                    concat_inputs.push(ctx.op(slice_op).operands[0]);
                    continue;
                }
            }
            concat_inputs.push(cin);
        }
        if !has_slice {
            return Ok(false);
        }

        // :219-231 — the total real input channels must be aligned
        let total_input: i64 = concat_inputs
            .iter()
            .map(|&v| ctx.value(v).ty.shape.raw()[1])
            .sum();
        let aligned_channel = input_channel_alignment(ctx, conv);
        if total_input % aligned_channel != 0 {
            return Ok(false);
        }
        // :233-236 — the conv input must not exceed the real channels
        let conv_input_c = ctx.value(expand_out).ty.shape.raw()[1];
        if conv_input_c > total_input {
            return Ok(false);
        }

        // :238-254 — concat axis == expand axis == C
        let concat_axes = crate::vpux::dialect::ie::get_concat_axes(ctx, concat);
        let concat_axis = if concat_axes.len() == 1 {
            *concat_axes.iter().next().unwrap()
        } else {
            return Ok(false);
        };
        let expand_in_shape = ctx.value(input).ty.shape.raw().to_vec();
        let expand_out_shape = ctx.value(expand_out).ty.shape.raw().to_vec();
        let Some(expand_axis) = get_expand_axis(&expand_in_shape, &expand_out_shape) else {
            return Ok(false);
        };
        if concat_axis != expand_axis as i64 || expand_axis != 1 {
            return Ok(false);
        }

        // :256-265 — the new concat over the slice sources + the
        // padded weights, the conv cloned onto them
        let concat_loc = ctx.op(concat).loc.clone().unwrap_or_default();
        let new_concat = create_concat_op(
            rw,
            conv,
            &format!("{concat_loc}.concat_in"),
            &concat_inputs,
            expand_axis,
        );
        let real_c = expand_in_shape[1];
        let padded_filter = create_new_weights(rw, conv, filter, real_c, concat);

        let out_ty = rw.ctx.value(rw.ctx.op(conv).results[0]).ty.clone();
        let mut operands = rw.ctx.op(conv).operands.clone();
        operands[0] = new_concat;
        operands[1] = padded_filter;
        let new_conv = rw.create_before(
            conv,
            OpName::new("IE", "Convolution"),
            operands,
            vec![out_ty],
        );
        for (k, v) in rw.ctx.op(conv).attrs.clone() {
            rw.ctx.set_attr(new_conv, &k, v);
        }
        rw.ctx.op_mut(new_conv).loc = Some(rw.ctx.op(conv).loc.clone().unwrap_or_default());
        let res = rw.ctx.op(new_conv).results[0];
        rw.replace_op(conv, &[res]);
        Ok(true)
    }
}

pub struct AdjustConvolutionWeightsPass;

impl Pass for AdjustConvolutionWeightsPass {
    fn name(&self) -> &'static str {
        "IE.adjust-convolution-weights"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_convolution_weights.cpp:239-265 (AdjustConvolutionWeightsPass::safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(AdjustConvWeights));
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
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::types::MemoryKind;
    use crate::vpux::ir::{create_op_at, InsertPos};

    fn f16(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// The worked diagram: conv1 -> slice(C) + conv2 -> Concat(C) ->
    /// Expand(C) -> conv3 — the weights re-slice per branch, the Expand
    /// and the slice drop.
    #[test]
    fn adjusts_weights_and_drops_the_expand() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let c1 = ctx.add_block_arg(blk, f16(vec![1, 12, 4, 4]));
        let c2 = ctx.add_block_arg(blk, f16(vec![1, 16, 4, 4]));
        // conv1 -> 1x16, conv2 -> 1x16 (1x1 convs)
        let mk_conv =
            |ctx: &mut IrContext, in_v: ValueId, ic: i64, blk: crate::vpux::ir::BlockId| {
                let w = ctx.add_block_arg(blk, f16(vec![16, ic, 1, 1]));
                let conv = create_op_at(
                    ctx,
                    OpName::new("IE", "Convolution"),
                    vec![in_v, w],
                    vec![f16(vec![1, 16, 4, 4])],
                    Some("conv".into()),
                    InsertPos::BlockEnd(blk),
                );
                ctx.set_attr(conv, "strides", Attribute::IntArray(vec![1, 1]));
                ctx.set_attr(conv, "pads_begin", Attribute::IntArray(vec![0, 0]));
                ctx.set_attr(conv, "pads_end", Attribute::IntArray(vec![0, 0]));
                conv
            };
        let conv1 = mk_conv(&mut ctx, c1, 12, blk);
        let conv2 = mk_conv(&mut ctx, c2, 16, blk);
        // slice conv1's output on C: 16 -> 12
        let slice = {
            let conv1_out = ctx.op(conv1).results[0];
            let op = create_op_at(
                &mut ctx,
                OpName::new("IE", "Slice"),
                vec![conv1_out],
                vec![f16(vec![1, 12, 4, 4])],
                Some("slice".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(op, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            ctx.set_attr(op, "static_sizes", Attribute::IntArray(vec![1, 12, 4, 4]));
            op
        };
        // concat(C): 12 + 16 = 28
        let concat = {
            let slice_out = ctx.op(slice).results[0];
            let conv2_out = ctx.op(conv2).results[0];
            let op = create_op_at(
                &mut ctx,
                OpName::new("IE", "Concat"),
                vec![slice_out, conv2_out],
                vec![f16(vec![1, 28, 4, 4])],
                Some("concat".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(
                op,
                "per_axis",
                Attribute::Int {
                    value: 1,
                    width: 64,
                },
            );
            op
        };
        // expand(C): 28 -> 32
        let expand = {
            let concat_out = ctx.op(concat).results[0];
            let op = create_op_at(
                &mut ctx,
                expand_name(),
                vec![concat_out],
                vec![f16(vec![1, 32, 4, 4])],
                Some("expand".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(op, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            ctx.set_attr(op, "pads_end", Attribute::IntArray(vec![0, 4, 0, 0]));
            op
        };
        // conv3 over the expand, filter IC 32 (a const.Declare — the
        // pattern requires the filter to be a const)
        let w3 = {
            let op = create_op_at(
                &mut ctx,
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![8, 32, 1, 1])],
                Some("w3".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(
                op,
                "content_bytes",
                Attribute::Bytes(vec![0u8; 8 * 32 * 2].into()),
            );
            op
        };
        let w3_out = ctx.op(w3).results[0];
        let _conv3 = {
            let expand_out_v = ctx.op(expand).results[0];
            let op = create_op_at(
                &mut ctx,
                OpName::new("IE", "Convolution"),
                vec![expand_out_v, w3_out],
                vec![f16(vec![1, 8, 4, 4])],
                Some("conv3".into()),
                InsertPos::BlockEnd(blk),
            );
            ctx.set_attr(op, "strides", Attribute::IntArray(vec![1, 1]));
            ctx.set_attr(op, "pads_begin", Attribute::IntArray(vec![0, 0]));
            ctx.set_attr(op, "pads_end", Attribute::IntArray(vec![0, 0]));
            op
        };
        let mut rw = PatternRewriter::new(&mut ctx);
        let pattern = AdjustConvWeights;
        assert!(pattern.match_and_rewrite(expand, &mut rw).unwrap());
        // the new conv reads a NEW concat of the slice source + conv2
        // the conv3 replacement's input is a Concat of [conv1_out, conv2_out]
        let replaced: Vec<OpId> = ctx
            .op(conv1)
            .results
            .iter()
            .flat_map(|&r| ctx.users(r))
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .collect();
        assert_eq!(replaced.len(), 1, "one new concat over conv1's output");
        // the weights chain: slice -> sub-slices+expands -> concat
        let w3_users: Vec<OpId> = ctx.users(w3_out);
        assert_eq!(w3_users.len(), 1, "the filter feeds exactly the new slice");
        let first_slice = w3_users[0];
        assert_eq!(ctx.op(first_slice).name, OpName::new("IE", "Slice"));
        let slice_sizes = ctx
            .get_attr(first_slice, "static_sizes")
            .and_then(|a| a.as_int_array().map(|v| v.to_vec()))
            .unwrap();
        assert_eq!(slice_sizes, vec![8, 28, 1, 1], "IC sliced to the real 28");
        // the Expand is dead (its only consumer was replaced); the old
        // slice/concat ride the driver's local DCE, as in the reference
        assert!(ctx.users(ctx.op(expand).results[0]).is_empty());
    }

    /// An Expand NOT over a Concat declines.
    #[test]
    fn declines_non_concat_expand() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        let input = ctx.add_block_arg(blk, f16(vec![1, 28, 4, 4]));
        let expand = create_op_at(
            &mut ctx,
            expand_name(),
            vec![input],
            vec![f16(vec![1, 32, 4, 4])],
            Some("expand".into()),
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(expand, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
        ctx.set_attr(expand, "pads_end", Attribute::IntArray(vec![0, 4, 0, 0]));
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(!AdjustConvWeights
            .match_and_rewrite(expand, &mut rw)
            .unwrap());
    }
}
