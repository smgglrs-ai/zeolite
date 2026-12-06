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
//! SUBSTRATE NOTE (the in-place retype): this substrate has no type
//! verifier, so the flat form lands as IN-PLACE retypes — the DMA's
//! output DeclareBuffer value and the DMA's result become the flat
//! type [aligned] (U8, or F16 at [aligned/2]) at the same byte
//! offset and key. The NCE tasks' view chains keep their own typed
//! views over the same buffer (the address walk is name-based; the
//! DPU descriptors read the buffer's key) — the emitted bytes match
//! the reference's new-op form.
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
            // size vs the total alloc size — a flat [n] type has
            // real == alloc and needs nothing
            if type_is_flat_aligned(ctx, src) && type_is_flat_aligned(ctx, dst) {
                continue;
            }
            // the flat retype (:118-137 + :154-190): both sides at the
            // aligned size — F16 keeps its element at [aligned/2], the
            // rest flatten to U8 [aligned]
            let aligned = |raw: i64| (raw + SIZE_ALIGNMENT - 1) / SIZE_ALIGNMENT * SIZE_ALIGNMENT;
            let flat_ty = |raw: i64, ty: &NdType| -> NdType {
                let a = aligned(raw);
                if ty.elem_type == ElemType::F16 {
                    NdType::new(Shape(vec![a / 2]), DimsOrder::C, ElemType::F16, ty.mem_kind)
                } else {
                    NdType::new(Shape(vec![a]), DimsOrder::C, ElemType::U8, ty.mem_kind)
                }
            };
            // the input side: a flat const (ApplySwizzling already
            // retyped it) or a flat DeclareBuffer clone
            if let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(src).def {
                let n = ctx.op(op).name.clone();
                if n.dialect == "VPURT" && n.op == "DeclareBuffer" {
                    let ty = ctx.value(src).ty.clone();
                    let raw = ty.shape.total_size().unwrap_or(0)
                        * (ty.elem_type.bit_width() as i64 + 7)
                        / 8;
                    ctx.values[src.0 as usize].ty = flat_ty(raw, &ty);
                }
            }
            // the output side: the flat DeclareBuffer at the same
            // section/offset/key + the DMA's result
            let ty = ctx.value(dst).ty.clone();
            let raw =
                ty.shape.total_size().unwrap_or(0) * (ty.elem_type.bit_width() as i64 + 7) / 8;
            ctx.values[dst.0 as usize].ty = flat_ty(raw, &ty);
            let dma_results = ctx.op(dma).results.clone();
            for r in dma_results.iter() {
                let rty = ctx.value(*r).ty.clone();
                let rraw = rty.shape.total_size().unwrap_or(0)
                    * (rty.elem_type.bit_width() as i64 + 7)
                    / 8;
                ctx.values[r.0 as usize].ty = flat_ty(rraw, &rty);
            }
        }
        Ok(())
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

    #[test]
    fn is_a_named_pass() {
        assert_eq!(ResolveDMAWithSwizzlingPass.name(), PASS);
    }
}
