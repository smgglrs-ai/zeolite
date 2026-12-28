//! VPU.DetectInPlaceEltwise — dialect/VPU/transforms/passes/
//! detect_in_place_eltwise.cpp (137 l), 1:1.
//!
//! The pass marks `VPU.NCEEltwiseOp`s whose output can share an input
//! buffer with `is_inplace = true` — the ODU in-place execution form
//! the later backend members (ConvertEltwiseToInPlace on the VPUIP
//! side) consume.
//!
//! # The pattern (:43-102)
//!
//! An NCE.Eltwise is marked in-place only when EVERY gate passes:
//! 1. not already `is_inplace` (:47-49);
//! 2. **it does NOT fit into CMX** (:55-59, #65421) —
//!    `NCEEltwiseOp::fitIntoCMX(input1, input2, output)`
//!    (nce_eltwise.cpp:33-104);
//! 3. no sprLUT PPE (:64-68 — the dummy DPU task of
//!    InsertDelayDPUVariant would corrupt the aliased input);
//! 4. some input has exactly one use (:72-75), is not a block argument
//!    (:79-82), and is type-compatible with the output (:87-89,
//!    `vpux::isCompatibleForInplaceOp`, utils/types.cpp:423-449).
//!
//! # The corpus judgment (the zdec2 evidence)
//!
//! The reference dump at this position (scripts/vpux-refdump.sh zdec2
//! DetectInPlaceEltwise, BEFORE vs AFTER) is byte-identical except the
//! header: all 4 of zdec2's `VPU.NCE.Eltwise` ops DECLINE — the gate-2
//! arm. Their activation shape is [1,16,8,8] f16 = 2048 B each; the
//! fitIntoCMX buffer set {in1, in2, out} (no weights-table operand, no
//! reduce outputs — single result) sums to 3×2048 = 6 KiB against the
//! 1 473 536 B total CMX ⇒ fits ⇒ the pattern returns failure. The
//! dump is the ground truth; this derivation is re-checked per-op at
//! run time by the translated `fitIntoCMX` itself.
//!
//! # The dead arms (cited, not assumed)
//!
//! - **The PPEFpAttr/sprLut arm** (:64-68): the substrate's PPE is
//!   always PPEInt (the f16 corpus — `PpeIntAttr` in nce.rs, the only
//!   `retrievePPEAttribute` product); `PPEFpAttr` is the
//!   quant/sprLUT-carrying variant, unreachable on this substrate
//!   (same judgment class as `is_quantized_elem`, nce.rs:360-365).
//! - **`getReduceOutputBuffers`** (tile_utils.cpp:2378-2434): the
//!   early return `getNumResults() < 2` covers every corpus NCE.Eltwise
//!   (single result); a multi-result op would LOUD-error rather than
//!   silently skip its reduce buffers.
//! - **`hasUnboundedDynamicShape`** (types.cpp:432-436): the substrate
//!   shapes are static i64 — no unbounded dims exist.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.DetectInPlaceEltwise";

/// workload.rs NPU4000_CMX_PER_TILE — `getTotalCMXSize`
/// (VPU/IR/attributes.cpp:147-156): the config.Resources
/// availableMemory(CMX_NN) size minus the reserved-memory size (0 — no
/// reserved-memory declarations on the substrate). The same pin
/// adjust_memory_space_for_shv_ops.rs carries. SHARED with the tiling
/// family (tiling_strategy_assignment.rs).
pub(crate) const TOTAL_AVAILABLE_CMX: i64 = 1_473_536;

/// `NCEInvariant::WEIGHT_TABLE_NUM_ELEMENTS_PER_OC` (nce_invariant.rs)
/// — 4 i32 words per OC entry.
#[allow(dead_code)]
const WEIGHT_TABLE_NUM_ELEMENTS_PER_OC: i64 = 4;

/// utils/swizzling_utils.hpp:54 `SWIZZLING_SIZE_ALIGNMENT_VPUX40XX`.
const SWIZZLING_SIZE_ALIGNMENT_VPUX40XX: i64 = 1024;

/// `getAddressAlignmentForSwizzling(SWIZZLING_KEY_5, NPU40XX)`
/// (utils/swizzling_utils.cpp:25-38): 16384 × archMultiplier 2
/// (archKind >= NPU40XX).
const SWIZZLING_KEY5_ADDRESS_ALIGNMENT_VPUX40XX: i64 = 32_768;

/// `vpux::calculateAlignedBuffersMemoryRequirement(buffers,
/// offsetAlignment, sizeAlignment)` (utils/swizzling_utils.cpp:47-100)
/// — the allocation simulation: buffers sorted by DECREASING
/// offset-alignment deficit, then placed at the next
/// offsetAlignment-multiple start, each rounded up to sizeAlignment.
pub(crate) fn calculate_aligned_buffers_memory_requirement(
    buffers: &[i64],
    offset_alignment: i64,
    size_alignment: i64,
) -> Result<i64, String> {
    if offset_alignment < 1 || size_alignment < 1 {
        return Err("offsetAlignment/sizeAlignment should be >=1 byte".into());
    }
    for &b in buffers {
        if b <= 0 {
            return Err(format!("Zero-sized buffer allocation requested ({b})"));
        }
    }
    if offset_alignment == 1 && size_alignment == 1 {
        return Ok(buffers.iter().sum());
    }
    // sort by decreasing size of offset required to fill the
    // offsetAlignment requirement (:66-77; llvm::sort is unstable but
    // the small-N insertion path is order-preserving on ties — a
    // stable sort here matches it)
    let mut pairs: Vec<(i64, i64)> = buffers
        .iter()
        .map(|&b| {
            let delta = if b % offset_alignment == 0 {
                0
            } else {
                offset_alignment - b % offset_alignment
            };
            (b, delta)
        })
        .collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    let mut offset = 0i64;
    for &(buff_size, _) in &pairs {
        if offset % offset_alignment != 0 {
            // can't allocate here, calculate next possible start address
            offset += offset_alignment - offset % offset_alignment;
        }
        offset += if buff_size % size_alignment == 0 {
            buff_size
        } else {
            (buff_size / size_alignment + 1) * size_alignment
        };
    }
    Ok(offset)
}

/// `calculateAlignedBuffersMemoryRequirement(arch, bufferSizes)`
/// (dialect/VPU/utils/const_utils.cpp:475-483) — the NPU40XX arm:
/// offsetAlignment = getAddressAlignmentForSwizzling(SWIZZLING_KEY_5,
/// arch) = 32768, sizeAlignment = getSizeAlignmentForSwizzling(arch) =
/// 1024.
fn calculate_aligned_buffers_memory_requirement_40xx(buffers: &[i64]) -> Result<i64, String> {
    calculate_aligned_buffers_memory_requirement(
        buffers,
        SWIZZLING_KEY5_ADDRESS_ALIGNMENT_VPUX40XX,
        SWIZZLING_SIZE_ALIGNMENT_VPUX40XX,
    )
}

/// The NPU40XX-arm requirement — SHARED with the tiling family.
#[allow(dead_code)]
pub(crate) fn aligned_buffers_requirement_40xx(buffers: &[i64]) -> Result<i64, String> {
    calculate_aligned_buffers_memory_requirement_40xx(buffers)
}

/// `NCEInvariant::getWeightsTableSize(op, OC, ...)` (nce_invariant.cpp:
/// 231-257) over the NCE.Eltwise operand slots: no `weightsTable` and no
/// `weightTableDataPointer` operand exist on NCE.Eltwise (dpu.td:837-842
/// — input1, input2, optional weight_table_scale, optional
/// weight_table_bias); the two optional table operands each contribute
/// OC · 4 bytes.
fn get_weight_table_buffers(ctx: &IrContext, op: OpId, oc: i64) -> Vec<i64> {
    let operands = &ctx.op(op).operands;
    let mut tables = Vec::new();
    // weightTableScale (operands[2]) / weightTableBias (operands[3])
    if operands.len() > 2 {
        tables.push(oc * 4);
    }
    if operands.len() > 3 {
        tables.push(oc * 4);
    }
    tables
}

/// `getReduceOutputBuffers(op, buffers, outputTileType)`
/// (tile_utils.cpp:2378-2434) — the `getNumResults() < 2` early return
/// is the whole corpus surface (single-result NCE.Eltwise); the
/// multi-result reduce arm is LOUD (untranslated), never silently
/// skipped.
fn get_reduce_output_buffers(ctx: &IrContext, op: OpId) -> Result<Vec<i64>, String> {
    if ctx.op(op).results.len() < 2 {
        return Ok(Vec::new());
    }
    Err(
        "the multi-result reduce-output arm of getReduceOutputBuffers is not translated \
         (tile_utils.cpp:2380-2434)"
            .into(),
    )
}

/// `NCEEltwiseOp::fitIntoCMX(input1, input2, output, reservedMem)`
/// (nce_eltwise.cpp:45-77) — the non-inplace form the pass calls
/// (reservedMem = 0 ⇒ totalAvailableCMX = getTotalCMXSize).
fn nce_eltwise_fit_into_cmx(
    ctx: &IrContext,
    op: OpId,
    input1: ValueId,
    input2: ValueId,
    output_ty: &NdType,
) -> Result<bool, String> {
    let in1_ty = ctx.value_type(input1).clone();
    let in2_ty = ctx.value_type(input2).clone();

    // Dims4D::Act::C — the logical C dim (index 1)
    let oc = *output_ty.shape.raw().get(1).ok_or_else(|| {
        format!(
            "NCE.Eltwise output without a C dim: {:?}",
            output_ty.shape.raw()
        )
    })?;

    // :59-63 — the same-operand special case
    let same_operands = input1 == input2;
    let mut buffers: Vec<i64> = if same_operands {
        vec![in1_ty.total_alloc_size() as i64]
    } else {
        vec![
            in1_ty.total_alloc_size() as i64,
            in2_ty.total_alloc_size() as i64,
        ]
    };
    buffers.push(output_ty.total_alloc_size() as i64);

    // addSprLutBufferIfPresent (:64-65) — vacuous: PPEInt only (module
    // doc)
    buffers.extend(get_weight_table_buffers(ctx, op, oc));
    buffers.extend(get_reduce_output_buffers(ctx, op)?);

    let required = calculate_aligned_buffers_memory_requirement_40xx(&buffers)?;
    Ok(required <= TOTAL_AVAILABLE_CMX)
}

/// `vpux::isCompatibleForInplaceOp` (utils/types.cpp:423-449).
fn is_compatible_for_inplace_op(in_ty: &NdType, out_ty: &NdType) -> bool {
    // :425-428 — different shapes
    if in_ty.shape.raw() != out_ty.shape.raw() {
        return false;
    }
    // :431-435 — unbounded dynamic shapes (vacuous on static substrate)
    // :437-440 — different strides
    if in_ty.get_strides() != out_ty.get_strides() {
        return false;
    }
    // :442-445 — different dims orders
    if in_ty.order != out_ty.order {
        return false;
    }
    // :447-452 — input smaller than output (#65422, the dequant chain)
    if in_ty.total_alloc_size() < out_ty.total_alloc_size() {
        return false;
    }
    true
}

/// The `DetectInPlaceEltwise` OpRewritePattern (:30-102).
struct DetectInPlaceEltwisePattern;

impl crate::vpux::ir::rewriter::RewritePattern for DetectInPlaceEltwisePattern {
    fn name(&self) -> &'static str {
        "DetectInPlaceEltwise"
    }

    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/detect_in_place_eltwise.cpp:43-102"
    }

    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPU", "NCE.Eltwise"))
    }

    fn match_and_rewrite(&self, op: OpId, rewriter: &mut PatternRewriter) -> Result<bool, String> {
        let ctx: &mut IrContext = rewriter.ctx;
        // :47-49 — already inplace
        if ctx
            .get_attr(op, "is_inplace")
            .and_then(|a| match a {
                crate::vpux::ir::Attribute::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(false)
        {
            return Ok(false);
        }

        // getInputs() = ALL operands (LayerOpInterface,
        // ops_interfaces.td:24-28)
        let inputs = ctx.op(op).operands.clone();
        if inputs.len() < 2 {
            return Err(format!(
                "NCE.Eltwise at '{:?}' without its two activation operands",
                ctx.op(op).loc
            ));
        }
        let output = ctx.op(op).results[0];
        let output_ty = ctx.value_type(output).clone();

        // :55-59 — #65421: fits into CMX ⇒ NOT in-place
        if nce_eltwise_fit_into_cmx(ctx, op, inputs[0], inputs[1], &output_ty)? {
            return Ok(false);
        }

        // :61-68 — sprLUT PPE: PPEFpAttr is unreachable on this
        // substrate (PPEInt only — the module doc's dead-arm citation)

        // :70-99 — the input walk
        for &input in &inputs {
            // :72-75 — single use
            if ctx.value(input).uses.len() != 1 {
                continue;
            }
            // :79-82 — not a block argument
            if ctx.defining_op(input).is_none() {
                continue;
            }
            // :85-89 — type compatibility
            let in_ty = ctx.value_type(input);
            if !is_compatible_for_inplace_op(in_ty, &output_ty) {
                continue;
            }
            // :91-94 — NCEOpInterface (NCE.Eltwise is one by definition)

            // :96-97 — setIsInplaceAttr(true)
            ctx.set_attr(op, "is_inplace", crate::vpux::ir::Attribute::Bool(true));
            return Ok(true);
        }

        Ok(false)
    }
}

pub struct DetectInPlaceEltwisePass;

impl Pass for DetectInPlaceEltwisePass {
    fn name(&self) -> &'static str {
        PASS
    }

    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/detect_in_place_eltwise.cpp:30-137"
    }

    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // safeRunOnFunc (:118-127) — collectOpsAndApplyPatterns with the
        // single pattern (TODO #65420's fixpoint form is the same single
        // application for an attr-setting pattern)
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(DetectInPlaceEltwisePattern));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: PASS,
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    /// utils/swizzling_utils.cpp:47-100 — the allocation simulation.
    #[test]
    fn aligned_buffers_requirement_matches_the_reference_algorithm() {
        // the ==1/==1 short-circuit (:63-66)
        assert_eq!(
            calculate_aligned_buffers_memory_requirement(&[10, 20], 1, 1).unwrap(),
            30
        );
        // zdec2's eltwise set: 3 x 2048 at offsetAlignment 32768 /
        // sizeAlignment 1024 — offsets 0 / 32768 / 65536, sizes exact
        assert_eq!(
            calculate_aligned_buffers_memory_requirement_40xx(&[2048, 2048, 2048]).unwrap(),
            67_584
        );
        // the size round-up + the offset-alignment simulation: 100 ->
        // 1024 at offset 0, then the next 32768-multiple start
        assert_eq!(
            calculate_aligned_buffers_memory_requirement_40xx(&[100, 100]).unwrap(),
            1024 + (32_768 - 1024) + 1024
        );
        // zero-sized buffers are the reference's VPUX_THROW
        assert!(calculate_aligned_buffers_memory_requirement_40xx(&[0]).is_err());
    }

    /// isCompatibleForInplaceOp (types.cpp:423-449) — the four decline
    /// arms + the pass-through.
    #[test]
    fn compatible_for_inplace_op_gates() {
        let nchw = DimsOrder::from_num_dims(4);
        let a = f16(vec![1, 16, 8, 8], nchw);
        let b = f16(vec![1, 16, 8, 8], nchw);
        assert!(is_compatible_for_inplace_op(&a, &b));
        // different shape
        assert!(!is_compatible_for_inplace_op(
            &a,
            &f16(vec![1, 16, 8, 9], nchw)
        ));
        // different order
        assert!(!is_compatible_for_inplace_op(
            &a,
            &f16(vec![1, 16, 8, 8], DimsOrder::NHWC)
        ));
        // input smaller than output (#65422 — the U8->float chain)
        let small = f16(vec![1, 8, 8, 8], nchw);
        assert!(!is_compatible_for_inplace_op(&small, &a));
    }

    /// THE PATTERN, both arms: the zdec2-class op (2048-B activations)
    /// declines via fitIntoCMX; an op whose buffers exceed CMX with a
    /// single-use compatible input is marked in-place.
    #[test]
    fn the_pattern_marks_only_cmx_oversized_single_use_ops() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let nchw = DimsOrder::from_num_dims(4);

        // zdec2's class: [1,16,8,8] f16 activations, two distinct
        // single-use producers
        let small_ty = f16(vec![1, 16, 8, 8], nchw);
        let big_ty = f16(vec![1, 64, 512, 512], nchw); // 32 MiB > CMX

        let (producers, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let p1 = b.create(
                OpName::new("VPU", "Convolution"),
                vec![],
                vec![small_ty.clone()],
                body,
            );
            let p2 = b.create(
                OpName::new("VPU", "Convolution"),
                vec![],
                vec![small_ty],
                body,
            );
            let p3 = b.create(
                OpName::new("VPU", "Convolution"),
                vec![],
                vec![big_ty.clone()],
                body,
            );
            let p4 = b.create(
                OpName::new("VPU", "Convolution"),
                vec![],
                vec![big_ty],
                body,
            );
            (vec![p1, p2, p3, p4], body)
        };
        let (s1, s2, g1, g2) = (
            ctx.op(producers[0]).results[0],
            ctx.op(producers[1]).results[0],
            ctx.op(producers[2]).results[0],
            ctx.op(producers[3]).results[0],
        );
        let (decl, big) = {
            let mut b = OpBuilder::new(&mut ctx);
            let decl = b.create(
                OpName::new("VPU", "NCE.Eltwise"),
                vec![s1, s2],
                vec![f16(vec![1, 16, 8, 8], nchw)],
                body,
            );
            let big = b.create(
                OpName::new("VPU", "NCE.Eltwise"),
                vec![g1, g2],
                vec![f16(vec![1, 64, 512, 512], nchw)],
                body,
            );
            // keep both live through the driver's local-DCE sweep (the
            // arena drops a detached op's attrs — erase_op's memory
            // hygiene; the assertions below read them afterwards)
            let dv = b.ctx().op(decl).results[0];
            let bv = b.ctx().op(big).results[0];
            b.create(OpName::new("func", "return"), vec![dv, bv], vec![], body);
            (decl, big)
        };

        let mut set = PatternSet::new();
        set.add(Box::new(DetectInPlaceEltwisePattern));
        let changed = drivers::collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(changed, "the oversized op fires");
        assert!(
            ctx.get_attr(decl, "is_inplace").is_none(),
            "the zdec2-class op declines (fitIntoCMX)"
        );
        assert_eq!(
            ctx.get_attr(big, "is_inplace"),
            Some(&crate::vpux::ir::Attribute::Bool(true)),
            "the CMX-oversized single-use op is marked in-place"
        );
    }

    /// The multi-use input decline (:72-75): an oversized op whose
    /// input feeds another op is NOT marked.
    #[test]
    fn the_multi_use_input_declines() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let ty = f16(vec![1, 64, 512, 512], DimsOrder::from_num_dims(4));
        let (producers, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let p1 = b.create(
                OpName::new("VPU", "Convolution"),
                vec![],
                vec![ty.clone()],
                body,
            );
            let p2 = b.create(
                OpName::new("VPU", "Convolution"),
                vec![],
                vec![ty.clone()],
                body,
            );
            (vec![p1, p2], body)
        };
        let (g1, g2) = (
            ctx.op(producers[0]).results[0],
            ctx.op(producers[1]).results[0],
        );
        let elt = {
            let mut b = OpBuilder::new(&mut ctx);
            let elt = b.create(
                OpName::new("VPU", "NCE.Eltwise"),
                vec![g1, g2],
                vec![ty.clone()],
                body,
            );
            // second consumers of BOTH inputs — neither is single-use
            b.create(
                OpName::new("VPU", "Convolution"),
                vec![g1],
                vec![ty.clone()],
                body,
            );
            b.create(OpName::new("VPU", "Convolution"), vec![g2], vec![ty], body);
            elt
        };
        let mut set = PatternSet::new();
        set.add(Box::new(DetectInPlaceEltwisePattern));
        let changed = drivers::collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(!changed);
        assert!(ctx.get_attr(elt, "is_inplace").is_none());
    }

    /// The block-argument decline (:79-82).
    #[test]
    fn the_block_argument_input_declines() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let ty = f16(vec![1, 64, 512, 512], DimsOrder::from_num_dims(4));
        let (g2v, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let g2 = b.create(
                OpName::new("VPU", "Convolution"),
                vec![],
                vec![ty.clone()],
                body,
            );
            (ctx.op(g2).results[0], body)
        };
        let arg = ctx.add_block_arg(body, ty.clone());
        let elt = {
            let mut b = OpBuilder::new(&mut ctx);
            let elt = b.create(
                OpName::new("VPU", "NCE.Eltwise"),
                vec![arg, g2v],
                vec![ty.clone()],
                body,
            );
            // a second consumer of the non-arg input — the ONLY
            // in-place candidate left is the block argument itself
            b.create(OpName::new("VPU", "Convolution"), vec![g2v], vec![ty], body);
            elt
        };
        let mut set = PatternSet::new();
        set.add(Box::new(DetectInPlaceEltwisePattern));
        assert!(!drivers::collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap());
        assert!(ctx.get_attr(elt, "is_inplace").is_none());
    }
}
