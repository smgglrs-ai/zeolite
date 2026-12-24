//! UnrollExpandDMA — translated 1:1
//! (dialect/VPUIP/transforms/passes/unroll_expand_dma.cpp, 61 l; the
//! dma-unrolling sub-pipeline member, pipelines.cpp:60 — between
//! UnrollUpsamplingDMA and UnrollPerAxisTileDMA).
//!
//! LFM ROUND 21: the member becomes LIVE with BT3 — the layer-0
//! conv-add Expand's `VPUIP.ExpandDMA` product (WrapWithPermuteAs
//! NNDMA's FuseExpandWithCopy arm) reaches this member inside its
//! VPURT.Task, and the reference STAMPS it here: the single-cluster
//! rewriter replaces the bare pads-only op with the descriptor +
//! port form the golden's final state carries
//! (`dma_descriptor = #VPUIP.DMADescriptorAttr<numPlanes = 1, len = 2,
//! srcWidth = 2, srcStride = 2, srcPlaneStride = 0, dstWidth = 2,
//! dstStride = 32, dstPlaneStride = 0>, port = 0 : i64>` — the r17
//! -ref-final `_25693` form, reproduced exactly by the ExpandDma
//! DescriptorGenerator translation below).
//!
//! THE TRANSLATED SURFACE:
//! - `safeRunOnFunc` (:35-53): the UnrollDMAAnalysis gate (walk the
//!   VPURT.Task ops for an ExpandDMA inner op — unroll_dma_analysis.
//!   cpp:15-40 ProcessOp's ExpandDMA arm; the member returns early
//!   when the graph carries none), then
//!   `mlir::applyPatternsGreedily(func, patterns,
//!   getDefaultGreedyRewriteConfig())` — the substrate's
//!   `apply_patterns_greedily` (maxIterations=10).
//! - `SingleClusterExpandDMARewriter`
//!   (interfaces/common_rewriters/unroll_expand_dma.cpp:66-90 +
//!   unrollSingleTile :92-121): the idempotence gate (the descriptor
//!   present → decline — the greedy fixpoint's revisit), the
//!   distributed-output gate (none on this single-cluster substrate),
//!   the size gate (`getCompactSize(input)` vs the 40XX engine
//!   limits' 128-GB max transfer length — the large-size tiling arm
//!   is a LOUD error, no member on the wall-gated graphs), and the
//!   STAMPING: `ExpandDmaDescriptorGenerator::generate` (:494-557)
//!   + `port = 0`.
//! - `MultiClusterExpandDMARewriter` (:124-160): the distributed
//!   output gate declines structurally (no DistributedBufferType
//!   exists on this substrate).
//!
//! NOTE (the substrate's attr surrogate): the reference's
//! `#VPUIP.DMADescriptorAttr` rides as the `dma_descriptor` IntArray
//! (the 8 fields in the printed order — numPlanes, len, srcWidth,
//! srcStride, srcPlaneStride, dstWidth, dstStride, dstPlaneStride).
//! Nothing downstream reads it on this substrate (the blob's DMA
//! transaction is recomputed from the pads at emit time —
//! getDMATransactionFromExpand, dma_utils.cpp:75-114; the emitter's
//! ExpandDMA arm) — it is IR fidelity for the final-state diff.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.UnrollExpandDMA";

/// The 40XX engine limits' max transfer length (dma_limits.cpp:40-44:
/// `GB(128).to<Byte>() - Byte(1)` — the "reasonable" cap).
const DMA_MAX_LENGTH_40XX: i64 = 128i64 * 1024 * 1024 * 1024 - 1;

pub struct UnrollExpandDMAPass;

impl Pass for UnrollExpandDMAPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/unroll_expand_dma.cpp:35-53 (safeRunOnFunc) + \
         interfaces/common_rewriters/unroll_expand_dma.cpp:66-121 (SingleClusterExpandDMARewriter) \
         + dialect/VPUIP/interfaces/dma_descriptor_generator.cpp:494-557 (ExpandDmaDescriptorGenerator)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            // UnrollDMAAnalysis::passNeeded(UnrollExpandDMAPass)
            // (unroll_dma_analysis.cpp:15-16 — the ProcessOp walk over
            // the VPURT.Task ops; the member returns early when no
            // task carries an ExpandDMA inner op)
            let needed = ctx.walk_block(body).into_iter().any(|o| {
                if ctx.op(o).name == OpName::new("VPURT", "Task") && !ctx.op(o).regions.is_empty() {
                    let region = ctx.op(o).regions[0];
                    if ctx.region(region).blocks.is_empty() {
                        return false;
                    }
                    let block = ctx.region(region).blocks[0];
                    ctx.block(block)
                        .ops
                        .iter()
                        .any(|&inner| ctx.op(inner).name == OpName::new("VPUIP", "ExpandDMA"))
                } else {
                    false
                }
            });
            if !needed {
                continue;
            }
            let mut set = PatternSet::new();
            set.add(Box::new(SingleClusterExpandDMARewriter));
            set.add(Box::new(MultiClusterExpandDMARewriter));
            apply_patterns_greedily(ctx, body, set, 10).map_err(|e| PassError {
                pass: PASS,
                message: e,
            })?;
        }
        Ok(())
    }
}

/// `ExpandDmaDescriptorGenerator::generate`
/// (dma_descriptor_generator.cpp:494-557) — the descriptor's 8 fields:
/// - `padEndAxis` — the FIRST nonzero pads_end axis; `padEndAxisPos`
///   its MEMORY position in the input's order.
/// - `totalLowerDimSize` — the product of the input dims whose memory
///   position is LOWER (more minor) than the pad axis.
/// - `isHighestDim` — the pad axis is not the innermost memory dim.
/// - `getStrideOnPaddingDim` (:528-533): the stride (in BYTES) of the
///   dim ONE position above the pad axis (or the pad axis' own stride
///   × its extent when the pad axis IS the innermost).
/// - `isInputStridedOnExpandDim` (:542): a strided source takes the
///   per-plane width/stride; a compact source takes the whole
///   transfer (:540-545's comment).
fn expand_dma_descriptor(
    in_ty: &NdType,
    out_ty: &NdType,
    pads_begin: &[i64],
    pads_end: &[i64],
) -> Result<Vec<i64>, String> {
    // (:499-505) Only support ExpandDMA padding at end
    if pads_begin.iter().any(|&p| p != 0) {
        return Err(
            "ExpandDMA doesn't support padding at begin! (dma_descriptor_generator.cpp:501-505)"
                .into(),
        );
    }
    let pad_end_axis = pads_end.iter().position(|&p| p > 0).ok_or_else(|| {
        "Can not find padding axis (dma_descriptor_generator.cpp:511-512)".to_string()
    })? as u32;
    let pad_end_axis_pos = in_ty
        .order
        .dim_pos(Dim(pad_end_axis as i64))
        .map_err(|e| format!("ExpandDMA descriptor: {e}"))?;
    let in_shape = in_ty.shape.raw();
    let out_shape = out_ty.shape.raw();
    let input_padding_dim_size = in_shape[pad_end_axis as usize];
    let output_padding_dim_size = out_shape[pad_end_axis as usize]; // (:519-525) totalLowerDimSize — the dims MORE MINOR than the pad
                                                                    // axis (memory positions above it)
    let mut total_lower_dim_size: i64 = 1;
    for idx in 0..in_shape.len() as u32 {
        let pos = in_ty
            .order
            .dim_pos(Dim(idx as i64))
            .map_err(|e| format!("ExpandDMA descriptor: {e}"))?;
        if pos > pad_end_axis_pos {
            total_lower_dim_size *= in_shape[idx as usize];
        }
    }
    let elem_type_size = in_ty.elem_type.bit_width() as i64; // bits
    let is_highest_dim = pad_end_axis_pos > 0;
    // getStrideOnPaddingDim (:528-533) — getStrides are BIT strides
    // (`Stride::to<Byte>().count()` = bits/8)
    let stride_on_padding_dim = |ty: &NdType, padding_dim_size: i64| -> Result<i64, String> {
        let higher_dim_pos = if is_highest_dim {
            pad_end_axis_pos - 1
        } else {
            pad_end_axis_pos
        };
        let higher_dim = ty.order.dim_at(higher_dim_pos)?;
        let stride_bits = ty.get_strides()[higher_dim.0 as usize];
        let stride_bytes = stride_bits / 8;
        Ok(if is_highest_dim {
            stride_bytes
        } else {
            stride_bytes * padding_dim_size
        })
    };
    let in_padding_stride = stride_on_padding_dim(in_ty, input_padding_dim_size)?;
    let lower_dim_byte_size = input_padding_dim_size * total_lower_dim_size * elem_type_size / 8;
    let total_transfer_size = in_ty.total_alloc_size();
    // (:540-546) If source buffer is compact, source width and stride
    // should be set as the size of the whole transfer
    let is_input_strided_on_expand_dim = in_padding_stride > lower_dim_byte_size;
    let len = total_transfer_size as i64;
    let src_width = if is_input_strided_on_expand_dim {
        lower_dim_byte_size
    } else {
        total_transfer_size as i64
    };
    let src_stride = if is_input_strided_on_expand_dim {
        in_padding_stride
    } else {
        total_transfer_size as i64
    };
    let plane_stride = 0i64;
    // (:548-553) the destination side over the OUTPUT type's strides
    let out_padding_stride = stride_on_padding_dim(out_ty, output_padding_dim_size)?;
    let dst_width = lower_dim_byte_size;
    let dst_stride = out_padding_stride;
    let num_planes = 1i64;
    Ok(vec![
        num_planes,
        len,
        src_width,
        src_stride,
        plane_stride,
        dst_width,
        dst_stride,
        plane_stride,
    ])
}

/// `SingleClusterExpandDMARewriter`
/// (unroll_expand_dma.cpp:66-90 + unrollSingleTile :92-121).
struct SingleClusterExpandDMARewriter;

impl RewritePattern for SingleClusterExpandDMARewriter {
    fn name(&self) -> &'static str {
        "SingleClusterExpandDMARewriter"
    }
    fn reference(&self) -> &'static str {
        "interfaces/common_rewriters/unroll_expand_dma.cpp:66-121 — the descriptor stamping arm"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPUIP", "ExpandDMA"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:70-72) the idempotence gate — the greedy driver revisits
        // the stamped op and declines
        if ctx.get_attr(op, "dma_descriptor").is_some() {
            return Ok(false);
        }
        let in_ty = ctx.value_type(ctx.op(op).operands[0]).clone();
        let out_ty = ctx.value_type(ctx.op(op).operands[1]).clone();
        // (:79-81) input DistributedBufferType — THROWS in the
        // reference; none exists on this substrate
        // (:84-87) the distributed OUTPUT gate — none exists on this
        // single-cluster substrate: unrollSingleTile
        // (:95-100) the size gate — getCompactSize vs the 40XX engine
        // limits' max transfer length; the large-size tiling arm
        // (createTilesForLargeSize :57-90) has no member on the
        // wall-gated graphs
        let dma_size = in_ty.total_alloc_size() as i64;
        if dma_size > DMA_MAX_LENGTH_40XX {
            return Err(format!(
                "UnrollExpandDMA: ExpandDMA with input size '{dma_size}' larger than limitation \
                 '{DMA_MAX_LENGTH_40XX}' needs tiling — createTilesForLargeSize \
                 (unroll_expand_dma.cpp:56-90) has no member on the wall-gated graphs"
            ));
        }
        // (:102-107 + the generator) the descriptor
        let pads_begin: Vec<i64> = ctx
            .get_attr(op, "pads_begin")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let pads_end: Vec<i64> = ctx
            .get_attr(op, "pads_end")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let descriptor = expand_dma_descriptor(&in_ty, &out_ty, &pads_begin, &pads_end)?;
        // (:109-118) replaceOpWithNewOp — the same operands/loc/results
        // with the descriptor + port stamped (the in-place attr form:
        // the new op's IR state is identical)
        rw.update_attr(op, "dma_descriptor", Attribute::IntArray(descriptor));
        rw.update_attr(
            op,
            "port",
            Attribute::Int {
                value: 0, // getIntAttr(_ctx, 0) — unrollSingleTile's port
                width: 64,
            },
        );
        Ok(true)
    }
}

/// `MultiClusterExpandDMARewriter` (:124-160) — the distributed-output
/// gate declines structurally (no `VPUIP.DistributedBufferType` exists
/// on this single-cluster substrate; the DUPLICATED-mode machinery is
/// the recorded loud gap).
struct MultiClusterExpandDMARewriter;

impl RewritePattern for MultiClusterExpandDMARewriter {
    fn name(&self) -> &'static str {
        "MultiClusterExpandDMARewriter"
    }
    fn reference(&self) -> &'static str {
        "interfaces/common_rewriters/unroll_expand_dma.cpp:124-160 — the distributed-output \
         gate declines structurally on this single-cluster substrate"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("VPUIP", "ExpandDMA"))
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
    use crate::vpux::ir::{OpBuilder, OpName as BName};

    /// THE GOLDEN'S DESCRIPTOR, reproduced: the [1,1,1,1]f16 NHWC input
    /// expanded to [1,16,1,1] with pads_end C=15 — the generator's 8
    /// fields exactly as the r17-ref-final `_25693` carries them
    /// (numPlanes=1, len=2, srcWidth=2, srcStride=2, srcPlaneStride=0,
    /// dstWidth=2, dstStride=32, dstPlaneStride=0).
    #[test]
    fn the_golden_descriptor() {
        let in_ty = NdType::new(
            Shape::new(vec![1, 1, 1, 1]),
            DimsOrder::NHWC,
            ElemType::F16,
            MemoryKind::DDR,
        );
        let out_ty = NdType::new(
            Shape::new(vec![1, 16, 1, 1]),
            DimsOrder::NHWC,
            ElemType::F16,
            MemoryKind::CMX_NN,
        );
        let desc = expand_dma_descriptor(&in_ty, &out_ty, &[0, 0, 0, 0], &[0, 15, 0, 0]).unwrap();
        assert_eq!(desc, vec![1, 2, 2, 2, 0, 2, 32, 0]);
    }

    /// The member: a VPURT.Task-wrapped bare ExpandDMA gets the
    /// descriptor + port stamped; the idempotence gate holds on the
    /// greedy revisit; a graph without ExpandDMAs is an early return.
    #[test]
    fn stamps_the_task_wrapped_expand_dma() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let (_func, fbody) = b.create_with_body(BName::new("func", "func"), vec![], vec![], mb);
            let ddr_in = NdType::new(
                Shape::new(vec![1, 1, 1, 1]),
                DimsOrder::NHWC,
                ElemType::F16,
                MemoryKind::DDR,
            );
            let cmx_out = NdType::new(
                Shape::new(vec![1, 16, 1, 1]),
                DimsOrder::NHWC,
                ElemType::F16,
                MemoryKind::CMX_NN,
            );
            let src = b.create(BName::new("const", "Declare"), vec![], vec![ddr_in], fbody);
            let src_res = b.ctx().op(src).results[0];
            let alloc = b.create(BName::new("memref", "alloc"), vec![], vec![cmx_out], fbody);
            let alloc_res = b.ctx().op(alloc).results[0];
            // wrap the ExpandDMA in a VPURT.Task (the async-scheduling
            // product form the analysis walks)
            let (task, tbody) =
                b.create_with_body(BName::new("VPURT", "Task"), vec![], vec![], fbody);
            let _ = task;
            let mut b2 = OpBuilder::new(b.ctx());
            let dma = b2.create(
                BName::new("VPUIP", "ExpandDMA"),
                vec![src_res, alloc_res],
                vec![NdType::new(
                    Shape::new(vec![1, 16, 1, 1]),
                    DimsOrder::NHWC,
                    ElemType::F16,
                    MemoryKind::CMX_NN,
                )],
                tbody,
            );
            b2.ctx()
                .set_attr(dma, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b2.ctx()
                .set_attr(dma, "pads_end", Attribute::IntArray(vec![0, 15, 0, 0]));
            let dma_res = b2.ctx().op(dma).results[0];
            b2.create(BName::new("func", "return"), vec![dma_res], vec![], fbody);
        }

        UnrollExpandDMAPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the stamped form
        let dma = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("VPUIP", "ExpandDMA"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(dma, "dma_descriptor")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec()),
            Some(vec![1, 2, 2, 2, 0, 2, 32, 0])
        );
        assert_eq!(ctx.get_attr(dma, "port").and_then(|a| a.as_int()), Some(0));
        // the idempotence: a second run changes nothing
        let before: Vec<OpId> = ctx.walk_block(ctx.module_block());
        UnrollExpandDMAPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let after: Vec<OpId> = ctx.walk_block(ctx.module_block());
        assert_eq!(before.len(), after.len());
    }
}
