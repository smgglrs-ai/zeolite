//! FuseScalePass — 1:1 from
//! `dialect/IE/transforms/passes/fuse_scale.cpp` (853 l), corpus-scoped
//! to the firing pattern (IE pipeline member 139, between the
//! member-129 canonicalizer and BroadcastInputForAdd/141 +
//! ConvertToScaleShift/143 — NPU40XX/dialect/IE/transforms/pipelines.cpp).
//!
//! THE CORPUS CARRIER (dump-pinned, ~/.cache/zeolite/refdump/
//! gqa-fusescale-BEFORE.ir): zattn-gqa-rot's SDPA scale Multiply —
//! `IE.Multiply(AffineReshape(qk_conv_out), const<1x1x1x1>)` — folds
//! into the qk Convolution's `static_scale` (the PPE scale):
//! FuseStaticScaleToPpeBackward<IE::ConvolutionOp> (:278-313), the
//! pattern safeRunOnFunc registers FIRST (:782). The reference's
//! member-145 dump carries the folded form
//! (`static_scale = 0.0883883461 : f32` on the qk conv, the Multiply
//! GONE) and the ConvertLayers2VPU-entry dump carries its product
//! (the NCE conv's quant_scale).
//!
//! The scale VALUE stays exact through the fold because the reference
//! reads the CONST's CONTENT STORAGE (an f32 window under a
//! CastElemType<f16> transform — the member-139 dump's own form
//! `dense<0.0883883461> : tensor<1x1x1x1xf32>, [#const.CastElemType<f16>]`);
//! this substrate's pinned equivalent is the f16-TYPED const whose
//! content_bytes are the 4 f32 bytes (the fp-pass fold's byte-carry),
//! so the splat read resolves the storage width from the byte count.
//!
//! Scoped out with citations (no corpus reach — each a loud record):
//! - InsertMultiplyBeforeConcat (:148-260): no corpus Multiply has a
//!   Concat user;
//! - FuseStaticScaleToPpeBackward<AvgPool> (:783): no AvgPool on the
//!   corpus;
//! - FuseStaticScaleToWeights<Convolution> (:375-440): the corpus
//!   conv's weights are network VALUES (the past-key reshape), not
//!   consts — findDefiningOp<Const::DeclareOp> over the conv operands
//!   declines;
//! - FuseStaticScaleToPpeForward<AvgPool> /
//!   FuseStaticScaleToPpeForwardWithScaleCheck<Convolution>
//!   (:316-371, :787-793): the corpus Multiply has a PRODUCER-side
//!   conv (the backward pattern wins), and the scale 0.088 < 1.0
//!   declines the forward scale-check anyway;
//! - FuseRoPEQueryScaleToSlicedConvs (:797-800): gated numClusters > 1
//!   — the corpus compile runs ONE tile (the reference log's own
//!   "PERFORMANCE_HINT ... MAX_TILES (1). Override to (1)");
//! - FuseChannelWiseScales<Convolution/MaxPool> (:523-760, :801-802):
//!   the scalar scale has an all-ones shape — the pattern's own
//!   decline (:687-692 "defer to FuseStaticScale* patterns").

use crate::vpux::ir::types::ElemType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// IE::isPureViewOp (dialect/IE/IR/ops_interfaces.cpp:512-514 — the
/// IE_ViewLikeOpInterface implementations): QuantizeCast, AffineReshape,
/// Reshape, ShapeCast, Squeeze, Unsqueeze, LayoutCast, PermuteCast.
fn is_pure_view_op(name: &OpName) -> bool {
    name.dialect == "IE"
        && matches!(
            name.op.as_str(),
            "QuantizeCast"
                | "AffineReshape"
                | "Reshape"
                | "ShapeCast"
                | "Squeeze"
                | "Unsqueeze"
                | "LayoutCast"
                | "PermuteCast"
        )
}

/// findUnfusedProducer<Op> (utils/walk_utils.hpp:82-115): walk the
/// single-use pure-view chain up from `current`; the origin must be
/// `want` with no post-op/clamp attr.
fn find_unfused_producer(ctx: &IrContext, mut current: OpId, want: &OpName) -> Option<OpId> {
    while is_pure_view_op(&ctx.op(current).name) {
        let operands = ctx.op(current).operands.clone();
        if operands.len() != 1 {
            return None;
        }
        // the view op must have a single user
        if ctx.users(ctx.op(current).results[0]).len() != 1 {
            return None;
        }
        current = ctx.defining_op(operands[0])?;
    }
    if &ctx.op(current).name != want {
        return None;
    }
    // checkPostOp: no post-op/clamp attr on the origin
    if ctx.get_attr(current, "post_op").is_some() || ctx.get_attr(current, "clamp").is_some() {
        return None;
    }
    Some(current)
}

/// Const::ContentAttr::isSplat + the float-storage splat read. The
/// substrate judgment: the content_bytes window's element width is
/// resolved from the byte count vs the TYPE's element count (the
/// pinned f32-storage-over-f16-type form the fp-pass fold produces);
/// 4 bytes/elem reads f32, 2 bytes/elem reads f16 (upcast), anything
/// else declines.
fn const_splat_f32(ctx: &IrContext, decl: OpId) -> Option<f32> {
    let Some(bytes) = ctx
        .get_attr(decl, "content_bytes")
        .and_then(|a| a.as_byte_slice())
    else {
        return None;
    };
    let ty = &ctx.value(ctx.op(decl).results[0]).ty;
    let elems = ty.shape.total_size().ok()? as usize;
    if elems == 0 || bytes.len() % elems != 0 {
        return None;
    }
    let per = bytes.len() / elems;
    // isSplat: every element window identical
    let first = &bytes[..per];
    if !bytes.chunks(per).all(|c| c == first) {
        return None;
    }
    match per {
        4 => Some(f32::from_le_bytes([first[0], first[1], first[2], first[3]])),
        2 => {
            let h = u16::from_le_bytes([first[0], first[1]]);
            Some(f16_bits_to_f32(h))
        }
        _ => None,
    }
}

/// f16 -> f32 (exact upcast).
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    let bits: u32 = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // subnormal: normalize
            let mut e = -1i32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (((127 - 15 + e) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mant << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// validateAndExtract (fuse_scale.cpp:236-258) — the corpus arm (no
/// FakeQuantize on the corpus, so getConstSplatValue is the direct
/// splat read).
fn validate_and_extract(ctx: &IrContext, op: OpId) -> Option<(f32, ValueId)> {
    // :240-243 — not simple (has ppe): post_op/clamp attrs decline
    if ctx.get_attr(op, "post_op").is_some() || ctx.get_attr(op, "clamp").is_some() {
        return None;
    }
    // :244-248 — findDefiningOp<Const::DeclareOp> over the operands
    let od = ctx.op(op);
    let mut const_op = None;
    for &operand in &od.operands {
        if let Some(def) = ctx.defining_op(operand) {
            if ctx.op(def).name == OpName::new("const", "Declare") {
                const_op = Some(def);
            }
        }
    }
    let const_op = const_op?;
    // isSuitableConstant (:100-105): splat + float storage + non-negative
    let value = const_splat_f32(ctx, const_op)?;
    if value < 0.0 {
        return None;
    }
    // :255-258 — the non-const operand
    let non_const = od
        .operands
        .iter()
        .copied()
        .find(|&v| ctx.defining_op(v) != Some(const_op))?;
    Some((value, non_const))
}

/// FuseStaticScaleToPpeBackward<SupportedOp> (:278-313) — the
/// corpus-firing pattern, generalized over the SupportedOp template
/// parameter (Convolution :825, AvgPool :829 — the ReduceSum→AvgPool
/// SUM-correction Multiplies E produces).
fn fuse_static_scale_backward(
    ctx: &mut IrContext,
    op: OpId,
    target: &OpName,
) -> Result<bool, String> {
    let Some((splat, non_const)) = validate_and_extract(ctx, op) else {
        return Ok(false);
    };
    let Some(producer) = ctx.defining_op(non_const) else {
        return Ok(false);
    };
    let Some(dest) = find_unfused_producer(ctx, producer, target) else {
        return Ok(false);
    };
    // :291 — the target must have a single use
    if ctx.users(ctx.op(dest).results[0]).len() != 1 {
        return Ok(false);
    }
    if target.op == "Convolution" {
        // :292-296 — the conv's optional scale OPERAND must be null
        // (input/filter/bias are the first three)
        if ctx.op(dest).operands.len() > 3 {
            return Err("the convolution carries a scale operand — the backward \
                        fusion declines (fuse_scale.cpp:292-296)"
                .to_string());
        }
    }
    // :299-303 — staticScale = (existing or 1.0) * splat
    let original = match ctx.get_attr(dest, "static_scale") {
        Some(Attribute::Float(v)) => *v,
        Some(other) => return Err(format!("unexpected static_scale attr form {other:?}")),
        None => 1.0,
    };
    let new_scale = original * splat as f64;
    ctx.set_attr(dest, "static_scale", Attribute::Float(new_scale));
    // :304-305 — replaceAllUsesWith(output, nonConstMultiplyOperand)
    let out = ctx.op(op).results[0];
    ctx.replace_all_uses_with(out, non_const);
    ctx.erase_op(op);
    Ok(true)
}

/// findUnfusedConsumer<Op> (utils/walk_utils.hpp:46-75) — walk the
/// single-use pure-view chain DOWN from the multiply's output; the
/// terminus must be `want` with no post-op/clamp attr.
fn find_unfused_consumer(ctx: &IrContext, from: OpId, want: &OpName) -> Option<OpId> {
    let out = ctx.op(from).results[0];
    let users = ctx.users(out);
    if users.len() != 1 {
        return None;
    }
    let mut user = users[0];
    while is_pure_view_op(&ctx.op(user).name) {
        let uout = ctx.op(user).results[0];
        if ctx.users(uout).len() != 1 {
            return None;
        }
        user = ctx.users(uout)[0];
    }
    if &ctx.op(user).name != want {
        return None;
    }
    if ctx.get_attr(user, "post_op").is_some() || ctx.get_attr(user, "clamp").is_some() {
        return None;
    }
    Some(user)
}

/// FuseStaticScaleToPpeForward<SupportedOp> (:317-345) — the pooling arm
/// (registered for AvgPool at :831; the Convolution form is wrapped in
/// the scale-check variant at :832).
fn fuse_static_scale_forward(
    ctx: &mut IrContext,
    op: OpId,
    target: &OpName,
) -> Result<bool, String> {
    let Some((splat, non_const)) = validate_and_extract(ctx, op) else {
        return Ok(false);
    };
    let Some(dest) = find_unfused_consumer(ctx, op, target) else {
        return Ok(false);
    };
    // :338-341
    let original = match ctx.get_attr(dest, "static_scale") {
        Some(Attribute::Float(v)) => *v,
        Some(other) => return Err(format!("unexpected static_scale attr form {other:?}")),
        None => 1.0,
    };
    let new_scale = original * splat as f64;
    ctx.set_attr(dest, "static_scale", Attribute::Float(new_scale));
    let out = ctx.op(op).results[0];
    ctx.replace_all_uses_with(out, non_const);
    ctx.erase_op(op);
    Ok(true)
}

pub struct FuseScalePass;

impl Pass for FuseScalePass {
    fn name(&self) -> &'static str {
        "FuseScale"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/fuse_scale.cpp:774-834"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // collectOpsAndApplyPatterns (:826-833 — the second walk;
            // the first, InsertMultiplyBeforeConcat, has no corpus
            // carrier — the loud record in the module doc). The name
            // filter is the substrate's OpRewritePattern<IE::MultiplyOp>
            // root equivalent.
            let ops: Vec<OpId> = module
                .walk_block(body)
                .into_iter()
                .filter(|&o| module.op(o).name == OpName::new("IE", "Multiply"))
                .collect();
            for op in ops {
                // the pattern set (:826-832) in registration order — the
                // first matching arm wins per Multiply:
                // FuseStaticScaleToPpeBackward<Convolution> (:825),
                // FuseStaticScaleToPpeBackward<AvgPool> (:829),
                // FuseStaticScaleToWeights<Convolution> (:830 — the
                // module doc's recorded decline),
                // FuseStaticScaleToPpeForward<AvgPool> (:831),
                // FuseStaticScaleToPpeForwardWithScaleCheck<Convolution>
                // (:832), FuseRoPEQueryScaleToSlicedConvs (:834 — the
                // numClusters>1 gate). FuseChannelWiseScales and
                // InsertMultiplyBeforeConcat carry their own declines
                // (the module doc).
                for (target, forward) in [
                    (OpName::new("IE", "Convolution"), false),
                    (OpName::new("IE", "AvgPool"), false),
                    (OpName::new("IE", "AvgPool"), true),
                ] {
                    let fired = if forward {
                        fuse_static_scale_forward(module, op, &target)
                    } else {
                        fuse_static_scale_backward(module, op, &target)
                    }
                    .map_err(|e| PassError {
                        pass: "FuseScale",
                        message: e,
                    })?;
                    if fired {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName as N};
    use crate::vpux::passes::Pass;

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
        let (_f, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// THE CORPUS FORM (gqa-fusescale-BEFORE.ir :42-44): Multiply over
    /// an AffineReshape-wrapped conv output folds into the conv's
    /// static_scale; the value is the CONST'S F32 STORAGE (exact), not
    /// the f16-typed round.
    #[test]
    fn scale_multiply_folds_into_conv_static_scale() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let conv = {
            let arg = ctx.add_block_arg(body, f16(vec![4, 128, 1, 1]));
            let w = ctx.add_block_arg(body, f16(vec![4, 128, 1, 1]));
            let mut b = OpBuilder::new(&mut ctx);
            let cv = b.create(
                N::new("IE", "Convolution"),
                vec![arg, w],
                vec![f16(vec![4, 4, 1, 1])],
                body,
            );
            let cvv = b.ctx().op(cv).results[0];
            let ar = b.create(
                N::new("IE", "AffineReshape"),
                vec![cvv],
                vec![f16(vec![1, 1, 4, 4])],
                body,
            );
            b.ctx().set_attr(
                ar,
                "dim_mapping",
                Attribute::StrArray(vec!["0,1,2".into(), "3".into(), "3".into(), "3".into()]),
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 1, 4, 4]));
            let arv = b.ctx().op(ar).results[0];
            // the scale const: f16-typed [1,1,1,1] with the F32 STORAGE
            // bytes (the pinned CastElemType-equivalent form)
            let konst = b.create(
                N::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx().set_attr(
                konst,
                "content_bytes",
                Attribute::Bytes(vec![243, 4, 181, 61].into()),
            );
            let kv = b.ctx().op(konst).results[0];
            let mm = b.create(
                N::new("IE", "Multiply"),
                vec![arv, kv],
                vec![f16(vec![1, 1, 4, 4])],
                body,
            );
            b.ctx()
                .set_attr(mm, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let mv = b.ctx().op(mm).results[0];
            b.create(N::new("func", "return"), vec![mv], vec![], body);
            cv
        };
        FuseScalePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the Multiply is GONE, the conv carries static_scale
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert!(!names.contains(&"IE.Multiply".to_string()));
        match ctx.get_attr(conv, "static_scale") {
            Some(Attribute::Float(v)) => {
                let expect = f32::from_le_bytes([243, 4, 181, 61]) as f64;
                assert!(
                    (v - expect).abs() < 1e-12,
                    "static_scale {v} != the const's f32 storage {expect}"
                );
            }
            other => panic!("no static_scale: {other:?}"),
        }
        // the return now reads the AffineReshape output (RAUW to the
        // non-const operand)
        let ret = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == N::new("func", "return"))
            .unwrap();
        let ret_in = ctx.op(ret).operands[0];
        assert_eq!(ctx.op(ret).name, N::new("func", "return"));
        assert_eq!(
            ctx.value(ret_in).ty.shape.raw(),
            &[1, 1, 4, 4],
            "RAUW to the non-const (view-wrapped) operand"
        );
    }

    /// THE LLM DECOMPRESSION CHAIN (MILE-47, the j.50 remainder (3)):
    /// AvgPool[6,1] -> AvgPool[2,1] -> Multiply(const 12.0) — the
    /// reduction-count correction convert-reduce-to-pooling E creates
    /// and handle-large-kernels F splits. FuseStaticScaleToPpeBackward
    /// <AvgPool> (:783/:829) must fold it into the LAST pool's
    /// static_scale (the reference's own FuseScale AFTER dump: the
    /// [2,1] pools carry static_scale = 1.2e+01, 84 records + 7.0e+01
    /// x 28 — ds46-ref-fsa-AFTER.ir).
    #[test]
    fn reduction_count_multiply_folds_into_last_avgpool_static_scale() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (pool2, _mm) = {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 12, 128]));
            let mut b = OpBuilder::new(&mut ctx);
            let p1 = b.create(
                N::new("IE", "AvgPool"),
                vec![arg],
                vec![f16(vec![1, 16, 2, 128])],
                body,
            );
            b.ctx()
                .set_attr(p1, "kernel", Attribute::IntArray(vec![6, 1]));
            b.ctx()
                .set_attr(p1, "strides", Attribute::IntArray(vec![6, 1]));
            let p1v = b.ctx().op(p1).results[0];
            let p2 = b.create(
                N::new("IE", "AvgPool"),
                vec![p1v],
                vec![f16(vec![1, 16, 1, 128])],
                body,
            );
            b.ctx()
                .set_attr(p2, "kernel", Attribute::IntArray(vec![2, 1]));
            b.ctx()
                .set_attr(p2, "strides", Attribute::IntArray(vec![1, 1]));
            let p2v = b.ctx().op(p2).results[0];
            // the reduction-count const: 12.0 f32 storage under the f16
            // type (convert_reduce_to_pooling's create form)
            let konst = b.create(N::new("const", "Declare"), vec![], vec![f16(vec![1])], body);
            b.ctx().set_attr(
                konst,
                "content_bytes",
                Attribute::Bytes(vec![0, 0, 64, 65].into()),
            );
            let kv = b.ctx().op(konst).results[0];
            let mm = b.create(
                N::new("IE", "Multiply"),
                vec![p2v, kv],
                vec![f16(vec![1, 16, 1, 128])],
                body,
            );
            b.ctx()
                .set_attr(mm, "auto_broadcast", Attribute::Str("NUMPY".into()));
            let mv = b.ctx().op(mm).results[0];
            b.create(N::new("func", "return"), vec![mv], vec![], body);
            (p2, mm)
        };
        FuseScalePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert!(!names.contains(&"IE.Multiply".to_string()));
        // 12.0f32 = 0x41400000 = [0, 0, 64, 65] LE
        match ctx.get_attr(pool2, "static_scale") {
            Some(Attribute::Float(v)) => assert!(
                (v - 12.0).abs() < 1e-12,
                "the LAST pool carries the reduction count: {v}"
            ),
            other => panic!("no static_scale on the last pool: {other:?}"),
        }
    }

    /// The decline: a MemPermute between the conv and the Multiply is
    /// NOT a pure view op (isPureViewOp is the ViewLike interface —
    /// mem_permute.cpp's op is not on it) — no fusion.
    #[test]
    fn mem_permute_chain_blocks_the_backward_fusion() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![4, 128, 1, 1]));
            let w = ctx.add_block_arg(body, f16(vec![4, 128, 1, 1]));
            let mut b = OpBuilder::new(&mut ctx);
            let cv = b.create(
                N::new("IE", "Convolution"),
                vec![arg, w],
                vec![f16(vec![4, 4, 1, 1])],
                body,
            );
            let cvv = b.ctx().op(cv).results[0];
            let mp = b.create(
                N::new("IE", "MemPermute"),
                vec![cvv],
                vec![f16(vec![1, 4, 4, 1])],
                body,
            );
            b.ctx()
                .set_attr(mp, "dst_order", Attribute::Str("NCHW".into()));
            b.ctx()
                .set_attr(mp, "mem_perm", Attribute::Str("[0, 3, 1, 2]".into()));
            let mpv = b.ctx().op(mp).results[0];
            let konst = b.create(
                N::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx().set_attr(
                konst,
                "content_bytes",
                Attribute::Bytes(vec![243, 4, 181, 61].into()),
            );
            let kv = b.ctx().op(konst).results[0];
            let mm = b.create(
                N::new("IE", "Multiply"),
                vec![mpv, kv],
                vec![f16(vec![1, 4, 4, 1])],
                body,
            );
            let mv = b.ctx().op(mm).results[0];
            b.create(N::new("func", "return"), vec![mv], vec![], body);
        }
        FuseScalePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert!(names.contains(&"IE.Multiply".to_string()));
    }
}
