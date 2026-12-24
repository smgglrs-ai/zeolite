//! IE.insert-reorder-between-layer-and-concat —
//! dialect/IE/transforms/passes/insert_reorder_before_concat.cpp (the pass
//! NAME is InsertReorderBetweenLayerAndConcat), registered at the
//! buildAdjustLayoutPipeline site (IE/transforms/pipelines.cpp:219) gated on
//! `options.enableForceZMajorConcat` — default TRUE for the DefaultHW
//! option set (passes.hpp:72-74; setupReferenceSWOptionsCommon is the only
//! FALSE setter, options_setup.hpp:218, and the LLM compiles run DefaultHW).
//!
//! LFM ROUND-18 (the state-ring NHWC marshalling root): the pass fires on
//! the 10 conv-state window concats (2 inputs; the state arm's
//! AffineReshape parent; the mul arm's AlignedChannels GroupConvolution) —
//! the reference's own member-209 product is visible at its
//! PropagateAffineReshape BEFORE boundary (refdump/lfm/r18-par-probe.ir):
//! `Reorder{NHWC}` per input + the per_axis axis-form Concat (NO
//! static_offsets — concat.cpp:249-251 forbids carrying both) +
//! `Reorder{NCHW}` output. That per_axis form is what makes member 210's
//! MoveThroughConcat decline ("Incorrect Concat parameters",
//! propagate_affine_reshape.cpp:630-631 — the r18-par-probe trace), keeping
//! the per-arm AR + Reorder marshalling that the [215]-[262] band composes
//! into the state-READ/WRITE MemPermutes — the blob's conv-state MaxPool
//! class. Without the member, our walk's member 210 flipped the same
//! concat into the identity form (Concat[1,1,2048,4] → AR[1,2048,4,1]) and
//! the whole class collapsed to identity-perm no-ops.
//!
//! THE DRIVER: mlir::walkAndApplyPatterns (WalkPatternRewriteDriver.cpp —
//! post-order walk, one application per op, no fixpoint) — the substrate's
//! drivers::walk_and_apply_patterns.

use crate::vpux::dialect::ie::{self, append_loc_str};
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::DimsOrder;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::walk_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// Dims4D::Act::W (the rank-4 W dim index).
const ACT_W: i64 = 3;

/// The NPU37XX `IE::AlignedChannelsOpInterface` external-model attachment
/// (NPU37XX/dialect/IE/interfaces/aligned_channels_ops.cpp:98-113; NPU40XX
/// reuses it verbatim — interfaces_registry.cpp:38): the op set that
/// answers `isa<IE::AlignedChannelsOpInterface>`. The interface is
/// attached at dialect registration for every op of these types, so the
/// `isa_and_nonnull` check in shouldConvertConcatOp (:61) is this
/// membership list.
const ALIGNED_CHANNELS_OPS: &[&str] = &[
    "Convolution",
    "GroupConvolution",
    "MaxPool",
    "AvgPool",
    "Add",
    "Multiply",
    "Subtract",
    "Interpolate",
    "TransposedConvolution",
    "Pad",
    "MatMul",
    "FullyConnected",
    "SoftMax",
    "Attention",
    "FlashSDPA",
];

/// The op names whose defining op satisfies `hasRequiredParent`
/// (:53-58): IE::TransposeOp or IE::AffineReshapeOp.
const REQUIRED_PARENT_OPS: &[&str] = &["Transpose", "AffineReshape"];

/// :26-37 `deduceAxis` — the first dim at which the shapes differ, -1 if
/// none (the caller throws).
fn deduce_axis(ctx: &IrContext, in_value: ValueId, out_value: ValueId) -> i64 {
    let in_shape = ctx.value(in_value).ty.shape.raw();
    let out_shape = ctx.value(out_value).ty.shape.raw();
    for idx in 0..in_shape.len() {
        if in_shape[idx] != out_shape[idx] {
            return idx as i64;
        }
    }
    -1
}

/// concat_utils.cpp:153-183 `IE::getConcatAxis` — the single concat axis:
/// the per_axis form (stride unset) answers its axis directly; the
/// offsets form needs exactly one differing dim between input0 and the
/// result plus a contiguous non-overlapping tiling on it. The substrate's
/// per_axis attr is the bare axis int (the OpBuilder axis form — no
/// offset/stride can be carried), so the stride/offset declensions
/// (:158-160) are structural no-ops here.
fn get_concat_axis(ctx: &IrContext, op: OpId) -> Option<i64> {
    if let Some(axis) = ctx.get_attr(op, "per_axis").and_then(|a| a.as_int()) {
        return Some(axis);
    }
    let first_in = ctx.op(op).operands[0];
    let in_shape = ctx.value(first_in).ty.shape.raw().to_vec();
    let out_shape = ctx.value(ctx.op(op).results[0]).ty.shape.raw().to_vec();
    let diff: Vec<i64> = (0..out_shape.len())
        .filter(|&i| in_shape.get(i) != out_shape.get(i))
        .map(|i| i as i64)
        .collect();
    if diff.len() != 1 {
        return None;
    }
    // VPUX_THROW_WHEN(getStaticOffsetsAttr() == nullptr) — the offsets
    // form must carry them.
    let flat = ctx
        .get_attr(op, "static_offsets")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())?;
    let concat_axis = diff[0] as usize;
    let rank = out_shape.len();
    let mut accumulator: i64 = 0;
    for (idx, &input) in ctx.op(op).operands.iter().enumerate() {
        let input_shape = ctx.value(input).ty.shape.raw();
        let offsets = &flat[idx * rank..(idx + 1) * rank];
        if offsets[concat_axis] != accumulator {
            return None;
        }
        accumulator += input_shape[concat_axis];
    }
    if accumulator != out_shape[concat_axis] {
        return None;
    }
    Some(diff[0])
}

/// :39-73 `shouldConvertConcatOp`.
fn should_convert_concat_op(ctx: &IrContext, op: OpId) -> bool {
    let inputs = &ctx.op(op).operands;
    if inputs.len() != 2 {
        return false;
    }
    // :45-51 — the per_axis offset/stride declensions. The substrate's
    // per_axis attr is the bare axis int (the OpBuilder axis form —
    // offset/stride cannot be carried), so BOTH gates are structural
    // no-ops here, exactly as they are for the reference's own axis-form
    // builder products (null offset, null stride).
    let _ = ctx.get_attr(op, "per_axis");
    // :53-58 — hasRequiredParent: any input defined by a Transpose or an
    // AffineReshape.
    let has_required_parent = inputs.iter().any(|&v| {
        ctx.defining_op(v).is_some_and(|d| {
            let n = ctx.op(d).name.to_string();
            let short = n.strip_prefix("IE.").unwrap_or(&n);
            REQUIRED_PARENT_OPS.contains(&short)
        })
    });
    if !has_required_parent {
        return false;
    }
    // :60-62 — hasApprovedParent: any input defined by a FakeQuantize or
    // an AlignedChannels op.
    let has_approved_parent = inputs.iter().any(|&v| {
        ctx.defining_op(v).is_some_and(|d| {
            let n = ctx.op(d).name.to_string();
            let short = n.strip_prefix("IE.").unwrap_or(&n);
            short == "FakeQuantize" || ALIGNED_CHANNELS_OPS.contains(&short)
        })
    });
    // :64-69 — without an approved parent the concat axis must be W.
    if !has_approved_parent {
        match get_concat_axis(ctx, op) {
            Some(axis) if axis == ACT_W => {}
            _ => return false,
        }
    }
    // :71-72 — NCHW-layout concat on W: insert the reorder sandwich.
    true
}

/// :100-142 `ConcatOpConverter`.
struct ConcatOpConverter;

impl RewritePattern for ConcatOpConverter {
    fn name(&self) -> &'static str {
        "InsertReorderBetweenLayerAndConcat::ConcatOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/insert_reorder_before_concat.cpp:100-142"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Concat"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name.to_string() != "IE.Concat" {
            return Ok(false);
        }
        if !should_convert_concat_op(rw.ctx, op) {
            return Ok(false);
        }
        let concat_inputs = rw.ctx.op(op).operands.clone();
        let orig_output = rw.ctx.op(op).results[0];
        let concat_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();

        // :120-129 — Reorder{NHWC} per input, at appendLoc(loc, "reorder_{i}")
        let nhwc = DimsOrder::NHWC;
        let mut new_concat_inputs: Vec<ValueId> = Vec::with_capacity(concat_inputs.len());
        for (index, &input) in concat_inputs.iter().enumerate() {
            let loc = append_loc_str(&concat_loc, &format!("reorder_{index}"));
            let reorder = ie::create_reorder(
                rw.ctx,
                crate::vpux::ir::InsertPos::Before(op),
                &loc,
                input,
                nhwc,
            );
            new_concat_inputs.push(rw.ctx.op(reorder).results[0]);
        }

        // :131-133 — deduceAxis over the reordered input0 vs the original
        // output; VPUX_THROW_WHEN(-1)
        let axis = deduce_axis(rw.ctx, new_concat_inputs[0], orig_output);
        if axis == -1 {
            return Err("ConcatOpConverter: failed to deduce axis".to_string());
        }

        // :135 — the axis-form ConcatOp::create (the per_axis attr, NO
        // static_offsets — the type inference's either/or, concat.cpp:
        // 246-251; the output type infers from input0: shape tiled on the
        // axis, order/mem space from the first input, concat.cpp:253-275)
        let in_ty = rw.ctx.value(new_concat_inputs[0]).ty.clone();
        let out_shape = in_ty.shape.raw().to_vec();
        let mut tiled = out_shape;
        let mut acc = 0i64;
        for &input in &new_concat_inputs {
            acc += rw.ctx.value(input).ty.shape.raw()[axis as usize];
        }
        tiled[axis as usize] = acc;
        let out_ty = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(tiled),
            in_ty.order,
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let new_concat = rw.create_before(
            op,
            OpName::new("IE", "Concat"),
            new_concat_inputs,
            vec![out_ty],
        );
        rw.ctx.op_mut(new_concat).loc = Some(concat_loc);
        rw.ctx.set_attr(
            new_concat,
            "per_axis",
            Attribute::Int {
                value: axis,
                width: 64,
            },
        );

        // :136-140 — Reorder{NCHW} over the new concat, at
        // appendLoc(loc, "reorder_output")
        let nchw = DimsOrder::NCHW;
        let out_loc = append_loc_str(
            &rw.ctx.op(op).loc.clone().unwrap_or_default(),
            "reorder_output",
        );
        let out_reorder = ie::create_reorder(
            rw.ctx,
            crate::vpux::ir::InsertPos::Before(op),
            &out_loc,
            rw.ctx.op(new_concat).results[0],
            nchw,
        );

        // :140 — replaceOp(origOp, outReorder)
        rw.replace_op(op, &[rw.ctx.op(out_reorder).results[0]]);
        Ok(true)
    }
}

/// :144-151 `safeRunOnFunc` — one pattern, the walk driver (no fixpoint).
pub struct InsertReorderBetweenLayerAndConcatPass;

impl Pass for InsertReorderBetweenLayerAndConcatPass {
    fn name(&self) -> &'static str {
        "IE.insert-reorder-between-layer-and-concat"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/insert_reorder_before_concat.cpp:144-151 + pipelines.cpp:219 (enableForceZMajorConcat, passes.hpp:72-74)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConcatOpConverter));
            walk_and_apply_patterns(module, body, set).map_err(|e| PassError {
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
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{BlockId, IrContext, OpBuilder};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn f16_nhwc(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::NHWC,
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// A value producer (a no-op Add stand-in for a graph input).
    fn src(b: &mut OpBuilder, body: BlockId, t: NdType) -> ValueId {
        let op = b.create(OpName::new("IE", "Add"), vec![], vec![t], body);
        b.ctx().op(op).results[0]
    }

    fn make_ar(
        b: &mut OpBuilder,
        body: BlockId,
        input: ValueId,
        mapping: Vec<Vec<i64>>,
        out_shape: Vec<i64>,
        loc: &str,
    ) -> OpId {
        let in_order = b.ctx().value(input).ty.order;
        let out_order = crate::vpux::passes::canonicalizer::infer_affine_reshape_output_layout(
            &in_order.to_permutation(),
            &mapping,
        )
        .unwrap();
        let op = b.create(
            OpName::new("IE", "AffineReshape"),
            vec![input],
            vec![NdType::new(
                Shape(out_shape.clone()),
                out_order,
                ElemType::F16,
                MemoryKind::DDR,
            )],
            body,
        );
        b.ctx()
            .set_attr(op, "dim_mapping", ie::ar_dim_mapping_attr(&mapping));
        b.ctx()
            .set_attr(op, "shape_value", Attribute::IntArray(out_shape));
        b.ctx().op_mut(op).loc = Some(loc.to_string());
        op
    }

    fn make_concat(
        b: &mut OpBuilder,
        body: BlockId,
        inputs: Vec<ValueId>,
        out_shape: Vec<i64>,
        offsets: Vec<Vec<i64>>,
        loc: &str,
    ) -> OpId {
        let flat: Vec<i64> = offsets.iter().flat_map(|r| r.iter().copied()).collect();
        let op = b.create(
            OpName::new("IE", "Concat"),
            inputs,
            vec![f16(out_shape)],
            body,
        );
        b.ctx()
            .set_attr(op, "static_offsets", Attribute::IntArray(flat));
        b.ctx().op_mut(op).loc = Some(loc.to_string());
        op
    }

    fn run_pass(ctx: &mut IrContext) {
        InsertReorderBetweenLayerAndConcatPass
            .run(ctx, &PassContext::default())
            .unwrap();
    }

    fn ops_of(ctx: &IrContext, body: BlockId, name: &str) -> Vec<OpId> {
        ctx.walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name.to_string() == name)
            .collect()
    }

    /// THE LFM STATE-RING FORM (:112-142): Concat(AR{[[0],[0],[1],[2,3]],
    /// [1,2048,3,1]}, GroupConvolution[1,2048,1,1]) on W with
    /// static_offsets — the reorder sandwich lands, the new concat is the
    /// per_axis form with NO static_offsets (concat.cpp:249-251), and the
    /// original concat is gone. The reference's own product
    /// (r18-par-probe.ir, its PropagateAffineReshape BEFORE section).
    #[test]
    fn state_ring_concat_gets_the_nhwc_sandwich() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let mut b = OpBuilder::new(&mut ctx);
        let state = src(&mut b, body, f16(vec![1, 1, 2048, 3]));
        let mask = src(&mut b, body, f16(vec![1, 1, 1, 1]));
        let ar = make_ar(
            &mut b,
            body,
            state,
            vec![vec![0], vec![0], vec![1], vec![2, 3]],
            vec![1, 2048, 3, 1],
            "test.ar",
        );
        let mul = b.create(
            OpName::new("IE", "GroupConvolution"),
            vec![mask, mask],
            vec![f16(vec![1, 2048, 1, 1])],
            body,
        );
        b.ctx().op_mut(mul).loc = Some("test.mul".to_string());
        let ar_v = b.ctx().op(ar).results[0];
        let mul_v = b.ctx().op(mul).results[0];
        make_concat(
            &mut b,
            body,
            vec![ar_v, mul_v],
            vec![1, 2048, 4, 1],
            vec![vec![0, 0, 0, 0], vec![0, 0, 3, 0]],
            "test.cat",
        );
        run_pass(&mut ctx);

        let reorders = ops_of(&ctx, body, "IE.Reorder");
        assert_eq!(reorders.len(), 3, "reorder_0, reorder_1, reorder_output");
        let orders: Vec<String> = reorders
            .iter()
            .map(|&o| match ctx.get_attr(o, "dst_order") {
                Some(crate::vpux::ir::Attribute::Opaque(s)) => s.clone(),
                _ => String::new(),
            })
            .collect();
        assert_eq!(
            orders.iter().filter(|o| o.as_str() == "NHWC").count(),
            2,
            "reorder_0/reorder_1 are NHWC: {orders:?}"
        );
        assert_eq!(
            orders.iter().filter(|o| o.as_str() == "NCHW").count(),
            1,
            "reorder_output is NCHW: {orders:?}"
        );
        let nhwc_typed = reorders
            .iter()
            .filter(|&&o| ctx.value(ctx.op(o).results[0]).ty.order == DimsOrder::NHWC)
            .count();
        assert_eq!(nhwc_typed, 2, "the NHWC reorders carry the NHWC type");

        let cats = ops_of(&ctx, body, "IE.Concat");
        assert_eq!(cats.len(), 1, "the original concat is replaced");
        let new_cat = cats[0];
        assert_eq!(
            ctx.get_attr(new_cat, "per_axis").and_then(|a| a.as_int()),
            Some(2),
            "per_axis = the deduced W axis"
        );
        assert!(
            ctx.get_attr(new_cat, "static_offsets").is_none(),
            "the axis form carries NO static_offsets (concat.cpp:249-251)"
        );
        assert_eq!(
            ctx.value(ctx.op(new_cat).results[0]).ty.order,
            DimsOrder::NHWC,
            "the concat infers input0's (reordered) order"
        );
        assert_eq!(
            ctx.value(ctx.op(new_cat).results[0])
                .ty
                .shape
                .raw()
                .to_vec(),
            vec![1, 2048, 4, 1]
        );
        let locs: Vec<String> = reorders
            .iter()
            .map(|&o| ctx.op(o).loc.clone().unwrap_or_default())
            .collect();
        assert!(locs.contains(&"test.cat.reorder_0".to_string()));
        assert!(locs.contains(&"test.cat.reorder_1".to_string()));
        assert!(locs.contains(&"test.cat.reorder_output".to_string()));
        assert_eq!(
            ctx.op(new_cat).loc.as_deref(),
            Some("test.cat"),
            "the new concat keeps the original loc verbatim (:135)"
        );
    }

    /// :41-44 — the 3-input concat declines (the LFM graph's 16-arm
    /// out_proj concats).
    #[test]
    fn three_input_concat_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let mut b = OpBuilder::new(&mut ctx);
        let a = src(&mut b, body, f16(vec![1, 2048, 1, 1]));
        let ar0 = make_ar(
            &mut b,
            body,
            a,
            vec![vec![0], vec![1], vec![2], vec![3]],
            vec![1, 2048, 1, 1],
            "test.ar",
        );
        let ar1 = make_ar(
            &mut b,
            body,
            a,
            vec![vec![0], vec![1], vec![2], vec![3]],
            vec![1, 2048, 1, 1],
            "test.ar",
        );
        let ar2 = make_ar(
            &mut b,
            body,
            a,
            vec![vec![0], vec![1], vec![2], vec![3]],
            vec![1, 2048, 1, 1],
            "test.ar",
        );
        let vs: Vec<ValueId> = [ar0, ar1, ar2]
            .iter()
            .map(|&o| b.ctx().op(o).results[0])
            .collect();
        make_concat(
            &mut b,
            body,
            vs,
            vec![3, 2048, 1, 1],
            vec![vec![0, 0, 0, 0], vec![1, 0, 0, 0], vec![2, 0, 0, 0]],
            "test.cat",
        );
        run_pass(&mut ctx);
        assert!(ops_of(&ctx, body, "IE.Reorder").is_empty());
        assert_eq!(ops_of(&ctx, body, "IE.Concat").len(), 1);
    }

    /// :53-58 — no Transpose/AffineReshape parent anywhere: the rotary
    /// concat (Convolution parents) declines untouched.
    #[test]
    fn no_required_parent_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let mut b = OpBuilder::new(&mut ctx);
        let a = src(&mut b, body, f16(vec![1, 1, 32, 1]));
        let conv0 = b.create(
            OpName::new("IE", "Convolution"),
            vec![a, a],
            vec![f16(vec![1, 1, 32, 1])],
            body,
        );
        let conv1 = b.create(
            OpName::new("IE", "Convolution"),
            vec![a, a],
            vec![f16(vec![1, 1, 32, 1])],
            body,
        );
        let v0 = b.ctx().op(conv0).results[0];
        let v1 = b.ctx().op(conv1).results[0];
        make_concat(
            &mut b,
            body,
            vec![v0, v1],
            vec![1, 1, 64, 1],
            vec![vec![0, 0, 0, 0], vec![0, 0, 32, 0]],
            "test.cat",
        );
        run_pass(&mut ctx);
        assert!(ops_of(&ctx, body, "IE.Reorder").is_empty());
    }

    /// :64-69 — a required parent but NO approved parent (a Slice arm):
    /// fires only when the concat axis is Dims4D::Act::W (dim 3); the
    /// H-axis concat declines.
    #[test]
    fn w_axis_gate_without_approved_parent() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let mut b = OpBuilder::new(&mut ctx);
        // the W-axis concat (axis 3): AR parent + Slice arm → FIRES
        let a = src(&mut b, body, f16(vec![1, 2048, 1, 3]));
        let s = src(&mut b, body, f16(vec![1, 2048, 1, 1]));
        let ar = make_ar(
            &mut b,
            body,
            a,
            vec![vec![0], vec![1], vec![2], vec![3]],
            vec![1, 2048, 1, 3],
            "test.ar",
        );
        let sl = b.create(
            OpName::new("IE", "Slice"),
            vec![s],
            vec![f16(vec![1, 2048, 1, 1])],
            body,
        );
        b.ctx()
            .set_attr(sl, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
        b.ctx()
            .set_attr(sl, "static_sizes", Attribute::IntArray(vec![1, 2048, 1, 1]));
        let ar_v = b.ctx().op(ar).results[0];
        let sl_v = b.ctx().op(sl).results[0];
        make_concat(
            &mut b,
            body,
            vec![ar_v, sl_v],
            vec![1, 2048, 1, 4],
            vec![vec![0, 0, 0, 0], vec![0, 0, 0, 3]],
            "test.catw",
        );
        // the H-axis concat (axis 2): AR parent + Slice arm → DECLINES
        let a2 = src(&mut b, body, f16(vec![1, 1, 2048, 3]));
        let s2 = src(&mut b, body, f16(vec![1, 1, 2, 3]));
        let ar2 = make_ar(
            &mut b,
            body,
            a2,
            vec![vec![0], vec![1], vec![2], vec![3]],
            vec![1, 1, 2048, 3],
            "test.ar",
        );
        let sl2 = b.create(
            OpName::new("IE", "Slice"),
            vec![s2],
            vec![f16(vec![1, 1, 2, 3])],
            body,
        );
        b.ctx()
            .set_attr(sl2, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
        b.ctx()
            .set_attr(sl2, "static_sizes", Attribute::IntArray(vec![1, 1, 2, 3]));
        let ar2_v = b.ctx().op(ar2).results[0];
        let sl2_v = b.ctx().op(sl2).results[0];
        make_concat(
            &mut b,
            body,
            vec![ar2_v, sl2_v],
            vec![1, 3, 2048, 3],
            vec![vec![0, 0, 0, 0], vec![0, 1, 0, 0]],
            "test.cath",
        );
        run_pass(&mut ctx);
        let reorders = ops_of(&ctx, body, "IE.Reorder");
        assert_eq!(reorders.len(), 3, "only the W-axis concat fires");
    }

    /// The loop protection: the SANDWICH's own product declines on a
    /// fresh run — its arms are Reorders (not Transpose/AffineReshape),
    /// so :53-58 fails and the walk (one application per op) never
    /// chains sandwiches.
    #[test]
    fn sandwich_product_declines_on_rerun() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let mut b = OpBuilder::new(&mut ctx);
        let a = src(&mut b, body, f16(vec![1, 2048, 3, 1]));
        let s = src(&mut b, body, f16(vec![1, 2048, 1, 1]));
        // the member-209 product form: Reorder{NHWC} arms + per_axis
        // concat + Reorder{NCHW} output
        let r0 = ie::create_reorder(
            b.ctx(),
            crate::vpux::ir::InsertPos::BlockEnd(body),
            "test.cat.reorder_0",
            a,
            DimsOrder::NHWC,
        );
        let r1 = ie::create_reorder(
            b.ctx(),
            crate::vpux::ir::InsertPos::BlockEnd(body),
            "test.cat.reorder_1",
            s,
            DimsOrder::NHWC,
        );
        let r0v = b.ctx().op(r0).results[0];
        let r1v = b.ctx().op(r1).results[0];
        let cat = b.create(
            OpName::new("IE", "Concat"),
            vec![r0v, r1v],
            vec![f16_nhwc(vec![1, 2048, 4, 1])],
            body,
        );
        b.ctx().set_attr(
            cat,
            "per_axis",
            Attribute::Int {
                value: 2,
                width: 64,
            },
        );
        b.ctx().op_mut(cat).loc = Some("test.cat".to_string());
        let catv = b.ctx().op(cat).results[0];
        let _out = ie::create_reorder(
            b.ctx(),
            crate::vpux::ir::InsertPos::BlockEnd(body),
            "test.cat.reorder_output",
            catv,
            DimsOrder::NCHW,
        );
        run_pass(&mut ctx);
        // the Reorder arms fail hasRequiredParent: the sandwich stands
        // (2 arm reorders + 1 output reorder, 1 concat — nothing added)
        assert_eq!(ops_of(&ctx, body, "IE.Reorder").len(), 3);
        assert_eq!(ops_of(&ctx, body, "IE.Concat").len(), 1);
    }
}
