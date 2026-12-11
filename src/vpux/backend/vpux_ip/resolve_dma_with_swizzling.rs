//! ResolveDMAWithSwizzling — translated 1:1, substrate-scoped
//! (dialect/VPUIP/transforms/passes/resolve_dma_with_swizzling.cpp,
//! 218 l; the NPU40XX pipeline member at pipelines.cpp:188 — ON in
//! the reference, see apply_swizzling.rs's config note).
//!
//! Every DMA task whose buffers carry the swizzling scheme must
//! transfer the FULL ALLOCATED (aligned) size — a swizzled buffer's
//! shape×strides cover only the raw size, so the DMA is converted to
//! the flat 1-D form over both sides (:113-152: the input side is the
//! const (Const.ApplySwizzling already re-typed it flat — the
//! reference's createNewFlatAlignedConst) or a flat DeclareBuffer
//! clone; the output side a flat DeclareBuffer at the same
//! section/offset/key; a new flat NNDMA replaces the old).
//!
//! SUBSTRATE NOTE (the new-op form): the output side reproduces the
//! reference's NEW-op form — a fresh flat DeclareBuffer at the same
//! section/offset/key (`{loc}.flat_buffer_alloc`, :154-160) replaces
//! the DMA's output operand, and the DMA's result retypes in place to
//! the same flat type. The OLD buffer keeps its type for its other
//! users: an NCE task that consumes the same buffer value (the LLM's
//! sparsified-weights staging DMA — the DPU record fields read the
//! task's own operand) must NOT see the flat form. The input side
//! (a DeclareBuffer source) keeps the historical in-place retype.
//!
//! THE newShape ALGEBRA (:120-152 — THE Q20 [13] FIX): the reference
//! computes ONE `newShape` from `buffAllocSize` — the INPUT's total
//! allocation size — and stamps it on BOTH `newInputBuffType` AND
//! `newOutputBuffType` (the F16 branch `newShape[0] = buffAllocSize /
//! sizeof(f16)`, :127-128; every other elem flattens to U8 at
//! `[buffAllocSize]` with the elem change applied to the output too,
//! :129-133). Ours derived the output side's flat type from the
//! DST's own extent — on the qwen record 157 (the DW-scaleshift
//! sparsified-weights staging DMA: src = the 2048-B swizzled flat
//! const, dst = the [1536]-typed 3072-B sparsify-pretend buffer) ours
//! kept width_dst 3072 where the golden carries the INPUT-derived
//! 2048. The DST-keyed derivation is now the INPUT-keyed 1:1 form;
//! the guard is its substrate rendering ("output real == alloc" —
//! the dst already flat at the SAME total as the input).
//!
//! The `inputSwizzling != outputSwizzling` THROW (:69-71) is a
//! census-printed skip on this substrate (the LLM's DW chains carry
//! key 5 on both sides).

use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.ResolveDMAWithSwizzling";

/// SWIZZLING_SIZE_ALIGNMENT_VPUX40XX.
const SIZE_ALIGNMENT: i64 = 1024;

pub struct ResolveDMAWithSwizzlingPass;

impl Pass for ResolveDMAWithSwizzlingPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/resolve_dma_with_swizzling.cpp:53-196 (safeRunOnFunc — the swizzled-buffer flat-DMA conversion; :113-152 the flat types, :154-190 the new DMA)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let dmas: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "NNDMA")
            .collect();
        for dma in dmas {
            let src = ctx.op(dma).operands[0];
            let dst = *ctx.op(dma).operands.last().expect("the output operand");
            // getSwizzlingKey(input/outputBuffType) — the substrate's
            // key sources: the const's attr, the DeclareBuffer's attr
            let src_key = value_swizzle_key(ctx, src);
            let dst_key = value_swizzle_key(ctx, dst);
            if src_key.is_none() && dst_key.is_none() {
                continue;
            }
            if src_key != dst_key {
                // the THROW arm (:69-71) — census-printed skip
                eprintln!(
                    "resolve-dma-swizzle: incompatible swizzling on dma '{:?}' \
                     (src {src_key:?} vs dst {dst_key:?})",
                    ctx.op(dma).loc
                );
                continue;
            }
            // inputAligned / outputAligned (:93-111): the shape×strides
            // real size vs the total alloc size. On this substrate the
            // INPUT side's extent IS the aligned alloc — Const.
            // ApplySwizzling already re-typed every keyed const to the
            // flat aligned form, and a keyed DeclareBuffer source takes
            // the in-place flat retype below — real == alloc by
            // construction. The OUTPUT side "already represents the
            // total swizzled buffer" iff it is flat at the SAME total
            // extent as the input (real == alloc against the SAME
            // buffer).
            // the input side: a flat const (ApplySwizzling already
            // retyped it) or the in-place flat retype of a
            // DeclareBuffer source (:118-137's clone arm)
            if let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(src).def {
                let n = ctx.op(op).name.clone();
                if n.dialect == "VPURT" && n.op == "DeclareBuffer" {
                    let ty = ctx.value(src).ty.clone();
                    let raw = ty.shape.total_size().unwrap_or(0)
                        * ((ty.elem_type.bit_width() as i64 + 7) / 8);
                    let flat = flat_ty(raw, &ty);
                    ctx.values[src.0 as usize].ty = flat;
                }
            }
            let src_ty = ctx.value(src).ty.clone();
            let src_total = type_bytes(ctx, src);
            let dst_ty = ctx.value(dst).ty.clone();
            let dst_bytes = type_bytes(ctx, dst);
            if type_is_flat_aligned(ctx, src)
                && type_is_flat_aligned(ctx, dst)
                && dst_bytes == src_total
            {
                continue;
            }
            // ONE newShape from the INPUT's total alloc (:120-152):
            // an F16 input keeps its element at [total/2]; every other
            // element flattens to U8 at [total] — the elem change
            // applies to the OUTPUT type as well (:129-133). The
            // 1-bit input arm (:122-123, `buffAllocSize * CHAR_BIT`)
            // has no corpus carrier — every keyed input here is F16
            // or byte-sized.
            let (new_elem, new_len) = if src_ty.elem_type == ElemType::F16 {
                (ElemType::F16, src_total / 2)
            } else {
                (ElemType::U8, src_total)
            };
            let new_ty = NdType::new(
                Shape(vec![new_len]),
                DimsOrder::C,
                new_elem,
                dst_ty.mem_kind,
            );
            // the output side (:141-152 + :154-160): the NEW flat
            // DeclareBuffer at the same section/offset/key — the old
            // buffer keeps its shaped type for its other users (an
            // NCE task consuming the same value must not see the
            // flat form)
            let Some(dst_op) = ctx.defining_op(dst) else {
                continue;
            };
            let mut loc = ctx.op(dst_op).loc.clone().unwrap_or_default();
            loc.push_str(".flat_buffer_alloc");
            let new_buff = crate::vpux::ir::create_op_at(
                ctx,
                crate::vpux::ir::OpName::new("VPURT", "DeclareBuffer"),
                vec![],
                vec![new_ty.clone()],
                Some(loc),
                crate::vpux::ir::InsertPos::Before(dst_op),
            );
            for (k, v) in ctx.op(dst_op).attrs.clone() {
                ctx.set_attr(new_buff, &k, v);
            }
            let new_v = ctx.op(new_buff).results[0];
            crate::vpux::dialect::ie::set_operand(ctx, dma, ctx.op(dma).operands.len() - 1, new_v);
            let dma_results = ctx.op(dma).results.clone();
            for r in dma_results.iter() {
                ctx.values[r.0 as usize].ty = new_ty.clone();
            }
        }
        Ok(())
    }
}

/// The value's full byte extent (shape × element size — the
/// `(bit_width + 7) / 8` ceil-bytes per element).
fn type_bytes(ctx: &IrContext, v: crate::vpux::ir::ValueId) -> i64 {
    let ty = &ctx.value(v).ty;
    ty.shape.total_size().unwrap_or(0) * ((ty.elem_type.bit_width() as i64 + 7) / 8)
}

/// The input-side in-place flat retype (:93-111's clone arm): the raw
/// extent aligned up to the swizzle size alignment, F16 at
/// [aligned/2], the rest U8 at [aligned].
fn flat_ty(raw: i64, ty: &NdType) -> NdType {
    let a = (raw + SIZE_ALIGNMENT - 1) / SIZE_ALIGNMENT * SIZE_ALIGNMENT;
    if ty.elem_type == ElemType::F16 {
        NdType::new(Shape(vec![a / 2]), DimsOrder::C, ElemType::F16, ty.mem_kind)
    } else {
        NdType::new(Shape(vec![a]), DimsOrder::C, ElemType::U8, ty.mem_kind)
    }
}

/// The value's swizzle key: the defining const's / DeclareBuffer's
/// `swizzlingKey` attr (the substrate's type-scheme surrogate), or a
/// view's source key.
fn value_swizzle_key(ctx: &IrContext, v: crate::vpux::ir::ValueId) -> Option<i64> {
    let mut v = v;
    for _ in 0..8 {
        match ctx.value(v).def {
            crate::vpux::ir::ValueDef::OpResult { op, .. } => {
                if let Some(k) = ctx.get_attr(op, "swizzlingKey").and_then(|a| a.as_int()) {
                    return Some(k);
                }
                let n = &ctx.op(op).name;
                if n.dialect == "VPUIP"
                    && matches!(
                        n.op.as_str(),
                        "View"
                            | "ViewOp"
                            | "SubView"
                            | "PermuteCast"
                            | "ShapeCast"
                            | "GenericReshape"
                    )
                {
                    v = ctx.op(op).operands[0];
                } else {
                    return None;
                }
            }
            crate::vpux::ir::ValueDef::BlockArg { .. } => return None,
        }
    }
    None
}

/// realSize == allocSize — the flat [n]-element 1-D form (the pass's
/// aligned short-circuit :101-104).
fn type_is_flat_aligned(ctx: &IrContext, v: crate::vpux::ir::ValueId) -> bool {
    let ty = &ctx.value(v).ty;
    ty.shape.rank() == 1
        && ty.shape.raw().first().copied().unwrap_or(0)
            * ((ty.elem_type.bit_width() as i64 + 7) / 8)
            % SIZE_ALIGNMENT
            == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, InsertPos, OpBuilder, OpName};

    fn f16_flat(elems: i64, kind: MemoryKind) -> NdType {
        NdType::new(Shape(vec![elems]), DimsOrder::C, ElemType::F16, kind)
    }

    fn module_with_keyed_dma(src_elems: i64, dst_elems: i64) -> (IrContext, OpId, OpId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        // the keyed flat const source (the ApplySwizzling product)
        let cst = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![f16_flat(src_elems, MemoryKind::DDR)],
            mb,
        );
        let dst_buff = b.create(
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![f16_flat(dst_elems, MemoryKind::CMX_NN)],
            mb,
        );
        let src_v = b.ctx().op(cst).results[0];
        let dst_v = b.ctx().op(dst_buff).results[0];
        let dma = b.create(
            OpName::new("VPUIP", "NNDMA"),
            vec![src_v, dst_v],
            vec![f16_flat(dst_elems, MemoryKind::CMX_NN)],
            mb,
        );
        ctx.set_attr(
            cst,
            "swizzlingKey",
            Attribute::Int {
                value: 5,
                width: 64,
            },
        );
        ctx.set_attr(
            dst_buff,
            "swizzlingKey",
            Attribute::Int {
                value: 5,
                width: 64,
            },
        );
        ctx.set_attr(
            dst_buff,
            "byte_offset",
            Attribute::Int {
                value: 98304,
                width: 64,
            },
        );
        ctx.set_attr(dst_buff, "section", Attribute::Str("CMX_NN".into()));
        ctx.op_mut(dst_buff).loc = Some("in".into());
        (ctx, dst_buff, dma)
    }

    /// THE Q20 [13] PIN — record 157's exact shape: the DW-scaleshift
    /// sparsified-weights staging DMA, src = the 2048-B swizzled flat
    /// const ([1024]f16), dst = the [1536]-typed sparsify-pretend
    /// buffer (3072 B). The reference's ONE newShape comes from the
    /// INPUT's total alloc (resolve_dma_with_swizzling.cpp:120-152:
    /// newShape[0] = buffAllocSize / sizeof(f16) stamped on BOTH
    /// types) — the DMA's output operand becomes a NEW flat
    /// [1024]f16 DeclareBuffer at the same section/offset/key, and
    /// the OLD buffer keeps its [1536] type (an NCE task consuming
    /// the same value must not see the flat form). Ours keyed the
    /// flat shape on the DST's own extent and emitted width_dst 3072
    /// where the golden carries the input-derived 2048.
    #[test]
    fn the_input_keyed_flat_retype_of_the_q20_record157() {
        let (mut ctx, old_buff, dma) = module_with_keyed_dma(1024, 1536);
        ResolveDMAWithSwizzlingPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let new_dst = ctx.op(dma).operands.last().copied().unwrap();
        // a NEW DeclareBuffer value — not the old buffer
        assert_ne!(new_dst, ctx.op(old_buff).results[0]);
        let new_ty = ctx.value(new_dst).ty.clone();
        assert_eq!(new_ty.shape.raw(), &[1024], "the input-derived flat len");
        assert_eq!(new_ty.elem_type, ElemType::F16);
        assert_eq!(new_ty.mem_kind, MemoryKind::CMX_NN);
        // the new buffer sits at the SAME section/offset/key
        let new_op = ctx.defining_op(new_dst).unwrap();
        assert_eq!(
            ctx.get_attr(new_op, "byte_offset"),
            ctx.get_attr(old_buff, "byte_offset")
        );
        assert_eq!(
            ctx.get_attr(new_op, "swizzlingKey"),
            ctx.get_attr(old_buff, "swizzlingKey")
        );
        assert_eq!(
            ctx.op(new_op).loc,
            Some("in.flat_buffer_alloc".into()),
            "the reference's appendLoc(..., \"flat_buffer_alloc\")"
        );
        // the OLD buffer keeps the [1536] sparsify-pretend type for
        // its other users (the NCE task's weights operand)
        assert_eq!(
            ctx.value(ctx.op(old_buff).results[0]).ty.shape.raw(),
            &[1536]
        );
        // the DMA's result takes the same flat type
        assert_eq!(ctx.value(ctx.op(dma).results[0]).ty.shape.raw(), &[1024]);
    }

    /// A swizzled DMA whose dst is already flat at the input's total
    /// extent "already represents the total swizzled buffer" (:99-109)
    /// — no new buffer, no retype.
    #[test]
    fn an_equal_extent_flat_dma_is_untouched() {
        let (mut ctx, old_buff, dma) = module_with_keyed_dma(1024, 1024);
        ResolveDMAWithSwizzlingPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(
            ctx.op(dma).operands.last().copied().unwrap(),
            ctx.op(old_buff).results[0],
            "the untouched output operand"
        );
        assert_eq!(
            ctx.value(ctx.op(old_buff).results[0]).ty.shape.raw(),
            &[1024]
        );
    }

    /// A U8-keyed input flattens BOTH sides to U8 at the input's total
    /// (the elem change applies to the output type, :129-133).
    #[test]
    fn a_u8_input_flattens_the_output_to_u8() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        let u8_flat = |n: i64, kind: MemoryKind| {
            NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::U8, kind)
        };
        let cst = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![u8_flat(1024, MemoryKind::DDR)],
            mb,
        );
        let dst_buff = b.create(
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![NdType::new(
                Shape(vec![48, 16, 1, 1]),
                DimsOrder::NCHW,
                ElemType::F16,
                MemoryKind::CMX_NN,
            )],
            mb,
        );
        let src_v = b.ctx().op(cst).results[0];
        let dst_v = b.ctx().op(dst_buff).results[0];
        let dma = b.create(
            OpName::new("VPUIP", "NNDMA"),
            vec![src_v, dst_v],
            vec![u8_flat(48, MemoryKind::CMX_NN)],
            mb,
        );
        ctx.set_attr(
            cst,
            "swizzlingKey",
            Attribute::Int {
                value: 5,
                width: 64,
            },
        );
        ctx.set_attr(
            dst_buff,
            "swizzlingKey",
            Attribute::Int {
                value: 5,
                width: 64,
            },
        );
        ResolveDMAWithSwizzlingPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let new_dst = ctx.op(dma).operands.last().copied().unwrap();
        let ty = ctx.value(new_dst).ty.clone();
        assert_eq!(ty.elem_type, ElemType::U8);
        assert_eq!(ty.shape.raw(), &[1024]);
    }

    #[test]
    fn is_a_named_pass() {
        assert_eq!(ResolveDMAWithSwizzlingPass.name(), PASS);
    }
}
