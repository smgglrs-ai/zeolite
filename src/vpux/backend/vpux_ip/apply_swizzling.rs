//! Const.ApplySwizzling — translated 1:1, substrate-scoped
//! (dialect/const/passes/apply_swizzling.cpp, 70 l; the NPU40XX
//! pipeline member at pipelines.cpp:187 — ON in the reference:
//! `enableWeightsSwizzling || enableActivationSwizzling` with
//! enableActivationSwizzling defaulting TRUE, the same config class
//! the stage29-mnist4 activation correction pinned).
//!
//! Every const.Declare whose type carries the swizzling scheme (on
//! this substrate: the `swizzlingKey` attr the Swizzling pass's
//! weights arm stamps — setSwizzlingKey keeps the shape at that stage)
//! gains the SwizzleConstant CONTENT transform: the bytes materialize
//! the swizzle and the size aligns to
//! SWIZZLING_SIZE_ALIGNMENT_VPUX40XX (1024).
//!
//! THE SWIZZLE MATH (utils/swizzle_transform.hpp —
//! BufferSwizzleTransform::swizzle + AddressTransform, the NPU40XX
//! arm of setStaggerBits): key 5, NPU40XX →
//! _log2RamCutDataWidth = 4+1 = 5 (32-B blocks),
//! _ramCutAddressMask = (1<<10)-1 (1024-B pages), stagger bits 5,
//! shift 5. Per 32-B block at linear byte offset d:
//! `phyAddr = (d & ~0x3FF) | ((d + (((((d>>5)&0x7FF)>>5)&0x1F)<<5)) & 0x3FF)`
//! — with the page p = d>>10 and the in-page block b = (d>>5)&31,
//! the target block is (b + (p & 31)) & 31: the 32 32-B blocks inside
//! each 1024-B page are ROTATED by (page & 31). Page 0 is the
//! identity (the [48,16] weights' first 1024 B and the whole 768-B
//! table are unchanged; the weights' second half rotates by 1).
//!
//! THE FLAT RETYPE (the reference defers to ResolveDMAWithSwizzling's
//! createNewFlatAlignedConst — on this substrate the retype lands
//! HERE so the DMA transaction patterns read the final form):
//! SwizzleConstantAttr::inferOutputType — F16 keeps its element type
//! at [aligned/2]; every other type flattens to U8 [aligned]. The
//! MILE-35 substrate note: the in-place retype replaces the
//! reference's re-create (the const has no other consumers at this
//! position — the loading DMA alone reads it).

use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "Const.ApplySwizzling";

/// SWIZZLING_SIZE_ALIGNMENT_VPUX40XX (swizzling.hpp:32).
const SIZE_ALIGNMENT: usize = 1024;
/// The 32-B swizzle block (log2RamCutDataWidth = 5 on NPU40XX).
const BLOCK: usize = 32;

pub struct ApplySwizzlingPass;

impl Pass for ApplySwizzlingPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/const/passes/apply_swizzling.cpp:34-65 + dialect/const/attributes/swizzle_transform.cpp:157-216 (SwizzleConstantAttr::transform — the BufferSwizzleTransform page rotation) + utils/swizzle_transform.hpp (AddressTransform, the NPU40XX arm)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let consts: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "const" && ctx.op(o).name.op == "Declare")
            .collect();
        for c in consts {
            if ctx.get_attr(c, "swizzlingKey").is_none() {
                continue;
            }
            // the const's bytes at its FINAL element type — the import
            // consts carry the Opaque window form (const_bytes_at_type
            // materializes the ContentAttr chain); the pass-created
            // consts carry plain bytes
            let Some(mut bytes) = crate::vpux::dialect::ie::const_bytes_at_type(ctx, c) else {
                continue;
            };
            // the splat short-circuit (:205-209) — a splat const copies
            // through unchanged; the substrate's byte consts carry no
            // splat flag, and the padded tail fills 0 either way for a
            // splat of 0 (the placeholder tables)
            let old_ty = ctx.value(ctx.op(c).results[0]).ty.clone();
            let aligned = (bytes.len() + SIZE_ALIGNMENT - 1) / SIZE_ALIGNMENT * SIZE_ALIGNMENT;
            bytes.resize(aligned, 0);
            let swizzled = swizzle_bytes(&bytes);
            // inferOutputType (:127-152): F16 keeps its element at
            // [aligned/2]; the rest flatten to U8 [aligned]
            let new_ty = if old_ty.elem_type == ElemType::F16 {
                NdType::new(
                    Shape(vec![(aligned / 2) as i64]),
                    DimsOrder::C,
                    ElemType::F16,
                    old_ty.mem_kind,
                )
            } else {
                NdType::new(
                    Shape(vec![aligned as i64]),
                    DimsOrder::C,
                    ElemType::U8,
                    old_ty.mem_kind,
                )
            };
            let result = ctx.op(c).results[0];
            ctx.values[result.0 as usize].ty = new_ty;
            // ROUND-4 (qwen): the swizzle product's content IS the
            // final form at the output elem (the reference's
            // SwizzleConstantAttr::transform allocates the temp buffer
            // at inferOutputType's elem — no storage duality survives).
            // The expand pass's storage_elem marker (the f32-storage
            // convention over an f16-typed const) must NOT survive the
            // materialization: const_bytes_at_type would re-apply the
            // f32->f16 conversion to the already-converted bytes at
            // every later read (the [48,16] DW weights const emitted
            // 1024 B of garbage where the golden carries the 2048-B
            // swizzled splat).
            ctx.remove_attr(c, "storage_elem");
            // MILE-46 (memory): ONE Arc, two attr references — the
            // clone-the-Vec form held two separate window copies
            let shared: std::sync::Arc<[u8]> = swizzled.into();
            ctx.set_attr(c, "content_bytes", Attribute::Bytes(shared.clone()));
            ctx.set_attr(c, "content", Attribute::Bytes(shared));
        }
        Ok(())
    }
}

/// The BufferSwizzleTransform page rotation (the derived closed form
/// of the per-block getPhysicalAddress loop — see the module doc).
pub fn swizzle_bytes(input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; input.len()];
    for (d, chunk) in input.chunks(BLOCK).enumerate() {
        let page = d / 32;
        let b = d % 32;
        let target = (b + (page & 31)) & 31;
        let dst = (page * 32 + target) * BLOCK;
        out[dst..dst + chunk.len()].copy_from_slice(chunk);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_zero_is_the_identity() {
        // the first 1024 B never move (page 0, rotation 0)
        let data: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        assert_eq!(swizzle_bytes(&data), data);
    }

    #[test]
    fn page_one_rotates_by_one_block() {
        // 2048 B: page 1's blocks rotate by 1 — block 32 lands at 33,
        // block 63 wraps to 32
        let mut data = vec![0u8; 2048];
        for b in 0..64 {
            for k in 0..32 {
                data[b * 32 + k] = b as u8;
            }
        }
        let s = swizzle_bytes(&data);
        // page 0 untouched
        for b in 0..32 {
            assert_eq!(s[b * 32], b as u8);
        }
        // page 1: in-page block b (global 32+b) -> out-block (b+1)&31
        for b in 0..32 {
            let target = (b + 1) & 31;
            assert_eq!(s[(32 + target) * 32], (32 + b) as u8, "in-page block {b}");
        }
    }

    #[test]
    fn the_768_byte_table_is_identity_plus_padding() {
        // the [48,1,1,4]si32 table: 768 B = page 0 only — the swizzle
        // is the identity; ApplySwizzling's contribution is the pad to
        // 1024 (the golden's Declare_70 form)
        let data: Vec<u8> = (0..768u32).map(|i| (i % 241) as u8).collect();
        let mut padded = data.clone();
        padded.resize(1024, 0);
        assert_eq!(swizzle_bytes(&padded), padded);
    }

    /// ROUND-4 (qwen): the swizzle product must NOT keep the expand
    /// pass's storage_elem marker — the reference's
    /// SwizzleConstantAttr::transform materializes the final content at
    /// the output elem (no storage duality). With the marker left on,
    /// const_bytes_at_type re-applies the f32->f16 conversion to the
    /// already-converted bytes at every later read (the [48,16] DW
    /// weights const emitted 1024 B of garbage where the golden
    /// carries the 2048-B swizzled splat).
    #[test]
    fn the_swizzle_product_drops_the_storage_elem_marker() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
        use crate::vpux::ir::{Attribute, OpBuilder, OpName};

        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(&mut ctx);
        // an f16-typed const whose payload rides the f32 storage-elem
        // convention (the expand pass's product): [48,16,1,1]f16 = the
        // (v, 0x15) splat rows, stored as 1536 f16 bytes
        let ty = NdType::new(
            Shape(vec![48, 16, 1, 1]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let c = b.create(OpName::new("const", "Declare"), vec![], vec![ty], mb);
        // the payload rides the f32-storage convention (the expand
        // pass's product): each f16 elem stored as f32, 3072 B total
        let mut payload = Vec::with_capacity(3072);
        for _ in 0..48 {
            payload.extend_from_slice(&0.0883883476f32.to_le_bytes());
            payload.extend_from_slice(&[0f32.to_le_bytes(); 15].concat());
        }
        let shared: std::sync::Arc<[u8]> = payload.into();
        ctx.set_attr(c, "content_bytes", Attribute::Bytes(shared.clone()));
        ctx.set_attr(c, "content", Attribute::Bytes(shared));
        ctx.set_attr(c, "storage_elem", Attribute::Str("f32".into()));
        ctx.set_attr(c, "swizzlingKey", Attribute::Str("5".into()));

        let pc = PassContext::default();
        ApplySwizzlingPass.run(&mut ctx, &pc).unwrap();

        // the marker is GONE and the materialized bytes are the full
        // 2048-B swizzled product (the type [1024]f16 == 2048 B)
        assert!(
            ctx.get_attr(c, "storage_elem").is_none(),
            "the swizzle product must drop the storage_elem marker"
        );
        let bytes = crate::vpux::dialect::ie::const_bytes_at_type(&ctx, c).unwrap();
        assert_eq!(bytes.len(), 2048, "the aligned swizzle product size");
        assert_eq!(&bytes[0..2], &0x2DA8u16.to_le_bytes());
        // page 0 is the identity: the first 32 rows keep the
        // (v, 0x15) form
        assert_eq!(&bytes[32..34], &0x2DA8u16.to_le_bytes());
    }
}
