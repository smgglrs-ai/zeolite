//! PropagateAndFuseQuantizeDequantize — 1:1 from
//! `dialect/IE/transforms/passes/propagate_and_fuse_quantize_
//! dequantize.cpp` (+ .hpp — the pattern bodies) and the NPU37XX
//! strategy `NPU37XX/dialect/IE/impl/propagate_and_fuse_quantize_
//! dequantize_strategy.cpp:11-18` (the arch40xx LowPrecision member,
//! NPU40XX/dialect/IE/transforms/pipelines.cpp:53 — between the :52
//! canonicalizer and fuse-convert-with-qdq :54).
//!
//! THE MILE-9 DUMP PIN — this member is the ENABLER of the
//! Dequantize absorption: at :51-entry (probe-ctqo) the reference
//! still carries the weight chains as
//! `const[1,OC,1,IC]!quant(dim 1) -> Dequantize -> AffineReshape ->
//! Convolution` (2969 Deq, 9589 AR, the consts un-reshaped); by :59
//! (probe-fqo sec1) the chains are
//! `const[OC,IC,1,1]!quant(dim 0) -> Dequantize -> Convolution` —
//! `PropagateDequantize<IE::DequantizeOp>` (hpp:158-310) moved the
//! Dequantize BELOW the AffineReshape (the AR re-typed at the
//! remapped per-axis quant via the return-type inference), and the
//! greedy driver's op folding folded the AR into the weight const.
//! Only then can convert-to-palletization-lut (:70) and
//! convert-to-mixed-precision's MixedFloatInQuantWeights (:72) match
//! the filter (findQuantizedInput's axes gate needs the OC-axis quant
//! dim on the Dequantize input).
//!
//! The strategy set (:11-18): FuseDequantizeWithMultiplier (cpp:122-
//! 183 — a Dequantize feeding a scale-Multiplier user; NO-FIRE on
//! this corpus, every Dequantize feeds an AffineReshape — recorded) +
//! `PropagateDequantize<IE::DequantizeOp>` (THE member). The pass's
//! first stage, `PropagateQuantize` (cpp:190-285), is QuantizeOp-
//! rooted — zero IE.Quantize in the graph, a recorded no-fire. The
//! NPU37XX strategy does NOT register PropagateDynamicDequantize (the
//! DynDeq flavor is other arches' — and the corpus DynDeqs are gone
//! by :47 anyway).
//!
//! SUBSTRATE SCOPE (recorded): the reference's validity gate is the
//! generic `ElemTypeInfoOpInterface` inference
//! (isValidToPropagateDequantize, hpp:68-155); this translation
//! implements the AffineReshape hop (the only class the corpus Deq
//! chains carry — the walk's conv filters are 3632/3636 AR outputs)
//! through the mile-7 `inferElemTypeAffineReshape`, and declines the
//! other ElemTypeInfo classes (Slice/Transpose/... hops) — loud in
//! the walk table if one ever appears. The reference's greedy driver
//! also FOLDS ops while applying (mlir's OperationFolder inside
//! applyPatternsGreedily); the AR-into-const fold rides our walk's
//! next canonicalizer instead (the fold itself is the mile-7
//! fold_const_affine_reshape) — the absorption does NOT depend on it
//! (findQuantizedInput reads the AR's re-typed OUTPUT).

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{ElemType, NdType};
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::canonicalizer::infer_elem_type_affine_reshape;
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "Dequantize");
const AFFINE_RESHAPE: fn() -> OpName = || OpName::new("IE", "AffineReshape");

/// hpp:68-155 `isValidToPropagateDequantize` — the ElemTypeInfo hop
/// gate, the AffineReshape arm: the per-axis quant must remap cleanly
/// through the dim mapping (the reference's elemTypeInfo inference,
/// checks 4-5: outputs stay quantized).
fn is_valid_propagation_hop_ar(ctx: &IrContext, hop: OpId) -> bool {
    let od = ctx.op(hop);
    if od.operands.len() != 1 {
        return false;
    }
    let in_ty = ctx.value(od.operands[0]).ty.clone();
    let out_shape = ctx.value(od.results[0]).ty.shape.raw().to_vec();
    let Ok(mapping) = crate::vpux::dialect::ie::ar_dim_mapping(ctx, hop) else {
        return false;
    };
    // the un-quantized input propagates trivially; the per-axis input
    // must remap (std::nullopt paths decline)
    if in_ty.quant.is_some() {
        infer_elem_type_affine_reshape(&in_ty, &mapping, &out_shape).is_some()
    } else {
        true
    }
}

/// The re-inferred AR result type after its input was swapped to the
/// quantized value: the shape_value shape, the input's element type,
/// the per-axis quant remapped through the dim mapping
/// (`AffineReshapeOp::inferReturnTypeComponents` + the elem-type
/// inference).
fn reinfer_ar_type(ctx: &IrContext, hop: OpId) -> Result<NdType, String> {
    let od = ctx.op(hop);
    let in_ty = ctx.value(od.operands[0]).ty.clone();
    let mut out_ty = ctx.value(od.results[0]).ty.clone();
    let shape = ar_shape_value_of(ctx, hop)?;
    out_ty.shape = crate::vpux::ir::types::Shape(shape);
    out_ty.strides = None;
    out_ty.elem_type = in_ty.elem_type;
    out_ty.quant = in_ty.quant.clone();
    if in_ty.quant.is_some() {
        let out_shape = out_ty.shape.raw().to_vec();
        let mapping = crate::vpux::dialect::ie::ar_dim_mapping(ctx, hop)?;
        if let Some(remapped) = infer_elem_type_affine_reshape(&in_ty, &mapping, &out_shape) {
            out_ty.quant = Some(std::rc::Rc::new(remapped));
        }
    }
    Ok(out_ty)
}

/// hpp:195-310 `PropagateDequantize<IE::DequantizeOp>::matchAndRewrite`
/// — quantized -> Deq -> [ElemTypeInfo...] -> fp becomes quantized ->
/// [ElemTypeInfo...(re-typed)] -> Deq' -> fp.
struct PropagateDequantize;

impl RewritePattern for PropagateDequantize {
    fn name(&self) -> &'static str {
        "PropagateDequantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_and_fuse_quantize_dequantize.hpp:158-310"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DEQUANTIZE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != DEQUANTIZE() {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.is_empty() {
            return Ok(false);
        }
        let deq_in = od.operands[0];
        let deq_out = od.results[0];
        let deq_dst = rw
            .ctx
            .get_attr(op, "dst_elem_type")
            .and_then(|a| a.as_str().map(|s| s.to_string()))
            .unwrap_or_else(|| "f16".to_string());

        // :216-249 — the single-use chain walk (the corpus form: every
        // weight Dequantize feeds one AffineReshape)
        let users: Vec<OpId> = rw.ctx.users(deq_out);
        if users.len() != 1 {
            if users.len() > 1 {
                // :236-243 + :250-310 — the MULTI-user form: every user
                // passing isValidToPropagateDequantize is an INDEPENDENT
                // propagation; lastUser stays null, so isToInsert is
                // always true — the new Dequantize lands ONE hop after
                // each user (no chain walk). Users failing the check keep
                // consuming the original Dequantize.
                let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
                let mut any = false;
                for u in users {
                    if rw.ctx.op(u).name != AFFINE_RESHAPE() {
                        continue;
                    }
                    if !is_valid_propagation_hop_ar(rw.ctx, u) {
                        continue;
                    }
                    // :256-262 — rewire this user's dequantize-fed
                    // operands to the quantized input
                    let operands = rw.ctx.op(u).operands.clone();
                    for (idx, &o) in operands.iter().enumerate() {
                        if o == deq_out {
                            rw.ctx.set_operand(u, idx, deq_in);
                        }
                    }
                    // :264-268 — re-infer the user's type (now quantized)
                    let hop_ty = reinfer_ar_type(rw.ctx, u)?;
                    let result = rw.ctx.op(u).results[0];
                    rw.ctx.values[result.0 as usize].ty = hop_ty;
                    // the new Dequantize right after the user
                    let last_ty = rw.ctx.value(result).ty.clone();
                    let mut new_deq_ty = last_ty;
                    new_deq_ty.quant = None;
                    new_deq_ty.elem_type = ElemType::from_name(&deq_dst)
                        .ok_or_else(|| format!("PropagateDequantize: dst elem {deq_dst}"))?;
                    new_deq_ty.strides = None;
                    let new_deq = rw.create_before(
                        next_op_anchor(rw.ctx, u),
                        DEQUANTIZE(),
                        vec![result],
                        vec![new_deq_ty],
                    );
                    rw.ctx.set_attr(
                        new_deq,
                        "dst_elem_type",
                        crate::vpux::ir::Attribute::Str(deq_dst.clone()),
                    );
                    rw.ctx.op_mut(new_deq).loc = Some(format!("{base_loc}.propagated_dequant_0"));
                    let new_out = rw.ctx.op(new_deq).results[0];
                    let replacement_users: Vec<OpId> = rw
                        .ctx
                        .users(result)
                        .into_iter()
                        .filter(|&x| x != new_deq)
                        .collect();
                    for ru in replacement_users {
                        let roperands = rw.ctx.op(ru).operands.clone();
                        for (idx, &o) in roperands.iter().enumerate() {
                            if o == result {
                                rw.ctx.set_operand(ru, idx, new_out);
                            }
                        }
                    }
                    any = true;
                }
                // :244-246 — origUsers empty: plain decline
                return Ok(any);
            }
            return Ok(false);
        }
        let mut chain: Vec<OpId> = Vec::new();
        let mut cur = users[0];
        loop {
            if rw.ctx.op(cur).name != AFFINE_RESHAPE() {
                // the other ElemTypeInfo hop classes are recorded
                // scope (no corpus chain carries them)
                break;
            }
            if !is_valid_propagation_hop_ar(rw.ctx, cur) {
                break;
            }
            chain.push(cur);
            if !single_use(rw.ctx, rw.ctx.op(cur).results[0]) {
                break;
            }
            let next: Vec<OpId> = rw.ctx.users(rw.ctx.op(cur).results[0]);
            if next.len() != 1 {
                break;
            }
            cur = next[0];
        }
        if chain.is_empty() {
            return Ok(false);
        }

        // :262-268 — hop 0's Dequantize-fed operands take the
        // quantized input directly
        let hop0 = chain[0];
        let hop0_operands = rw.ctx.op(hop0).operands.clone();
        for (idx, &operand) in hop0_operands.iter().enumerate() {
            if operand == deq_out {
                rw.ctx.set_operand(hop0, idx, deq_in);
            }
        }

        // :270-301 — re-infer the chain's result types; the new
        // Dequantize lands after the LAST hop
        for &hop in chain.iter() {
            let hop_ty = reinfer_ar_type(rw.ctx, hop)?;
            let result = rw.ctx.op(hop).results[0];
            rw.ctx.values[result.0 as usize].ty = hop_ty;
        }
        let last = *chain.last().unwrap();
        let last_result = rw.ctx.op(last).results[0];
        let last_ty = rw.ctx.value(last_result).ty.clone();
        // the new Dequantize: the chain tail's shape at the original
        // destination element type
        let mut new_deq_ty = last_ty.clone();
        new_deq_ty.quant = None;
        new_deq_ty.elem_type = ElemType::from_name(&deq_dst)
            .ok_or_else(|| format!("PropagateDequantize: dst elem {deq_dst}"))?;
        new_deq_ty.strides = None;
        let new_deq = rw.create_before(
            next_op_anchor(rw.ctx, last),
            DEQUANTIZE(),
            vec![last_result],
            vec![new_deq_ty],
        );
        rw.ctx.set_attr(
            new_deq,
            "dst_elem_type",
            crate::vpux::ir::Attribute::Str(deq_dst),
        );
        let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new_deq).loc = Some(format!("{base_loc}.propagated_dequant_0"));
        let new_out = rw.ctx.op(new_deq).results[0];
        // replaceAllUsesExcept(last_result, new_out, {new_deq})
        let replacement_users: Vec<OpId> = rw
            .ctx
            .users(last_result)
            .into_iter()
            .filter(|&u| u != new_deq)
            .collect();
        for u in replacement_users {
            let operands = rw.ctx.op(u).operands.clone();
            for (idx, &o) in operands.iter().enumerate() {
                if o == last_result {
                    rw.ctx.set_operand(u, idx, new_out);
                }
            }
        }
        Ok(true)
    }
}

/// The AR's shape_value attr (the IntArray the builders stamp).
fn ar_shape_value_of(ctx: &IrContext, hop: OpId) -> Result<Vec<i64>, String> {
    match ctx.get_attr(hop, "shape_value") {
        Some(crate::vpux::ir::Attribute::IntArray(v)) => Ok(v.clone()),
        _ => Err("PropagateDequantize: AffineReshape without shape_value".to_string()),
    }
}

fn single_use(ctx: &IrContext, v: ValueId) -> bool {
    ctx.users(v).len() == 1
}

/// The insertion anchor for the new Dequantize: immediately AFTER the
/// last hop (create_before needs an anchor op — the hop's first
/// successor in its block, or the hop itself when it is last).
fn next_op_anchor(ctx: &IrContext, hop: OpId) -> OpId {
    let block = ctx.op(hop).block.expect("hop has a block");
    let ops = &ctx.block(block).ops;
    let pos = ops.iter().position(|&o| o == hop).expect("hop in block");
    ops.get(pos + 1).copied().unwrap_or(hop)
}

pub struct PropagateAndFuseQuantizeDequantizePass;

impl Pass for PropagateAndFuseQuantizeDequantizePass {
    fn name(&self) -> &'static str {
        "IE.propagate-and-fuse-quantize-dequantize"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_and_fuse_quantize_dequantize.cpp:478-505 + NPU37XX impl/propagate_and_fuse_quantize_dequantize_strategy.cpp:11-18"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // stage 1 PropagateQuantize (QuantizeOp-rooted, zero
            // IE.Quantize on the corpus — recorded no-fire) is not
            // registered; stage 2 = the strategy set
            let mut set = PatternSet::new();
            set.add(Box::new(PropagateDequantize));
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
    use crate::vpux::ir::types::QuantizedType;
    use crate::vpux::ir::types::{DimsOrder, MemoryKind, QuantStorage, Shape, QUANT_FLAG_SIGNED};
    use crate::vpux::ir::{create_op_at, Attribute, InsertPos};

    fn quant_i4_dim1(scales: Vec<f64>) -> QuantizedType {
        QuantizedType::UniformPerAxis {
            flags: QUANT_FLAG_SIGNED,
            storage: QuantStorage::Elem(ElemType::I4),
            expressed: ElemType::F16,
            zero_points: vec![0; scales.len()],
            scales,
            quantized_dim: 1,
            storage_min: -8,
            storage_max: 7,
        }
    }

    /// THE CORPUS CHAIN: const[1,OC,1,IC]!quant(dim 1) -> Deq -> AR
    /// [OC,IC,1,1] -> conv becomes const -> AR!quant(dim 0) -> Deq'
    /// -> conv — the AR re-typed at the remapped quant, the new Deq
    /// after it.
    #[test]
    fn propagates_the_dequantize_below_the_weight_ar() {
        let mut ctx = IrContext::default();
        let root = ctx.root_op;
        let region = ctx.op(root).regions[0];
        let blk = ctx.region(region).blocks[0];
        // the quantized weight const [1,16,1,128] dim 1
        let mut w_ty = NdType::new(
            Shape(vec![1, 16, 1, 128]),
            DimsOrder::NCHW,
            ElemType::I4,
            MemoryKind::DDR,
        );
        w_ty.quant = Some(std::rc::Rc::new(quant_i4_dim1(vec![0.5; 16])));
        let w = ctx.add_block_arg(blk, w_ty.clone());
        // Dequantize -> f16 [1,16,1,128]
        let mut deq_ty = w_ty.clone();
        deq_ty.quant = None;
        deq_ty.elem_type = ElemType::F16;
        let deq = create_op_at(
            &mut ctx,
            DEQUANTIZE(),
            vec![w],
            vec![deq_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(deq, "dst_elem_type", Attribute::Str("f16".into()));
        let deq_out = ctx.op(deq).results[0];
        // AR [1,16,1,128] -> [16,128,1,1] (dim_mapping [[0],[0,1,2,3]]
        // over the 4-D input: dim0 splits, dims 1-3 merge)
        let ar_out_ty = NdType::new(
            Shape(vec![16, 128, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let ar = create_op_at(
            &mut ctx,
            AFFINE_RESHAPE(),
            vec![deq_out],
            vec![ar_out_ty],
            None,
            InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(
            ar,
            "dim_mapping",
            crate::vpux::dialect::ie::ar_dim_mapping_attr(&[vec![1], vec![0, 2, 3]]),
        );
        ctx.set_attr(ar, "shape_value", Attribute::IntArray(vec![16, 128, 1, 1]));
        // a consumer of the AR output
        let ar_out = ctx.op(ar).results[0];
        // the conv's ACTIVATION is a plain f16 block arg (the Deq has
        // exactly one user: the AR)
        let act = ctx.add_block_arg(
            blk,
            NdType::new(
                Shape(vec![1, 128, 1, 1]),
                DimsOrder::NCHW,
                ElemType::F16,
                MemoryKind::DDR,
            ),
        );
        let conv = create_op_at(
            &mut ctx,
            OpName::new("IE", "Convolution"),
            vec![act, ar_out],
            vec![NdType::new(
                Shape(vec![1, 16, 1, 1]),
                DimsOrder::NCHW,
                ElemType::F16,
                MemoryKind::DDR,
            )],
            None,
            InsertPos::BlockEnd(blk),
        );
        let _ = conv;
        let mut rw = PatternRewriter::new(&mut ctx);
        assert!(PropagateDequantize.match_and_rewrite(deq, &mut rw).unwrap());
        // the AR input is the QUANTIZED const; the AR result carries
        // the remapped quant (dim 0); the new Deq sits after the AR
        assert_eq!(ctx.op(ar).operands[0], w);
        let ar_ty = ctx.value(ctx.op(ar).results[0]).ty.clone();
        match ar_ty.quant.as_deref().unwrap() {
            QuantizedType::UniformPerAxis {
                quantized_dim,
                scales,
                ..
            } => {
                assert_eq!(*quantized_dim, 0);
                assert_eq!(scales.len(), 16);
            }
            _ => panic!("per-axis remap"),
        }
        assert_eq!(ar_ty.shape.raw().to_vec(), vec![16, 128, 1, 1]);
        // the new Dequantize reads the AR output, output f16
        let mut found = None;
        for op in ctx.walk_block(blk) {
            if ctx.op(op).name == DEQUANTIZE() && op != deq {
                found = Some(op);
            }
        }
        let new_deq = found.expect("new Dequantize");
        assert_eq!(ctx.op(new_deq).operands[0], ctx.op(ar).results[0]);
        let t = ctx.value(ctx.op(new_deq).results[0]).ty.clone();
        assert_eq!(t.elem_type, ElemType::F16);
        assert!(t.quant.is_none());
        // the conv now reads the new Deq
        assert_eq!(ctx.op(conv).operands[1], ctx.op(new_deq).results[0]);
    }
}
