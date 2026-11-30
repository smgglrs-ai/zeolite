//! VPU.TilingStrategyAssignment — dialect/VPU/transforms/passes/
//! tiling_strategy_assignment.cpp (374 l), the cost-model-facing
//! member, translated as THE DECISION SKELETON with the VPUNN strategy
//! search as the loud boundary.
//!
//! # What the pass does (safeRunOnFunc :150-358)
//!
//! For every `VPU::TilingBuilderOpInterface` op it computes a tiling
//! mode (`getTilingMode`, generate_tiling.cpp:549-601) and, when a mode
//! is selected, searches strategies with the VPUNN cost model and sets
//! the `tilingStrategy` attr (+:334-347). The attr is the ONLY IR
//! mutation (plus `removeDynamicDimAlignment` in cleanup — dynamic dims
//! only).
//!
//! # The no-op derivation (no cost model needed)
//!
//! Every attr-setting path is gated BELOW the cost model:
//!
//! 1. **The builtin precomputed table** (:151-156) — EMPTY on NPU40XX:
//!    `setBuiltinTable` is called only from the NPU50XX/NPU60XX
//!    singleton initializers (NPU50XX/.../singleton_initializer.cpp:26,
//!    NPU60XX/...:24).
//! 2. **enableTilingFullSearchSpace = false** (core/pipelines_options.hpp:
//!    403-405 cl::init(false)) — the TemporalTilingDriver path (:186-214)
//!    is dead.
//! 3. **getTilingMode** (:549-601): a mode is selected only when
//!    `!fitsWithoutTiling(iface)` (the op's full output in ONE tile is
//!    unsupported — on this substrate the CMX fit) or minNumTiles > 1
//!    (impossible at 1 tile — MultiClusterStrategyAssignment is the
//!    pinned 1-tile no-op, model_preprocessor.cpp:138-153) or the
//!    prefetch/pipelining arms. Ops that fit ⇒ ISOLATED never entered ⇒
//!    `strategiesForOp` stays EMPTY ⇒ no attr.
//! 4. **The prefetch arm** (enablePrefetchTiling = true,
//!    passes.hpp:84): NCE candidates reach :334-347 only through
//!    `prefetchTilingConditionSatisfied` (generate_tiling.cpp:339-390),
//!    whose :371-380 arm RETURNS FALSE when the neutral (full-shape)
//!    tile IS supported in PREFETCHING mode — i.e. when the op's
//!    buffers + the parent compute op's output fit CMX together. When
//!    that pair does NOT fit, the condition falls into the cost-model
//!    search — the loud boundary below.
//!
//! THE CORPUS EVIDENCE (scripts/vpux-refdump.sh zdec2
//! TilingStrategyAssignment BEFORE/AFTER): byte-identical except the
//! header — the reference NO-OP on zdec2 (all candidate buffers are
//! KiB-class against the 1.5 MiB CMX). The same holds for the whole
//! corpus class; this pass re-derives it per-op at run time.
//!
//! # The loud boundary (the honest gap)
//!
//! If a candidate does NOT fit CMX (or a prefetch pair doesn't), the
//! reference would run the VPUNN strategy search — untranslated here
//! (VPUNN is a neural cost model, out of the 1:1 corpus scope); the
//! pass errors LOUDLY rather than silently skipping the tiling.

use crate::vpux::dialect::vpu::transforms::detect_in_place_eltwise::{
    aligned_buffers_requirement_40xx, TOTAL_AVAILABLE_CMX,
};
use crate::vpux::ir::{IrContext, OpId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.TilingStrategyAssignment";

/// The `VPU::TilingBuilderOpInterface` corpus set — the interface's
/// attach list (tblgen dialect/VPU/ops/*.td, ~190 ops — essentially
/// every layer op) corpus-scoped to the members the corpus carries at
/// this position: the NCE family, the SW layers, the view-free data
/// movement. Extends pipelines.rs's TILING_BUILDER_CORPUS_OPS with the
/// zdec2 members.
const TILING_CANDIDATE_OPS: &[&str] = &[
    "MatMul",
    "RoPE",
    "Gather",
    "Add",
    // the zdec2 members (the NCE conversions' products + the SW layers)
    "NCEConvolution",
    "NCECompressConvolution",
    "NCEMatMul",
    "NCEEltwise",
    "NCEMaxPool",
    "NCEAveragePool",
    "NCEDepthConvolution",
    "NCEPermute",
    "MemPermute",
    "SoftMax",
    "Swish",
    "Multiply",
    "Convert",
    "GatherDMA",
];

/// The NCE-op subset (the prefetch-candidate class, generate_tiling.cpp
/// :583-586 `mlir::isa<VPU::NCEOpInterface>(op)`).
const NCE_OPS: &[&str] = &[
    "NCEConvolution",
    "NCECompressConvolution",
    "NCEMatMul",
    "NCEEltwise",
    "NCEMaxPool",
    "NCEAveragePool",
    "NCEDepthConvolution",
    "NCEPermute",
];

/// The op's CMX buffer set — every operand's and result's
/// getTotalAllocSize. This is the SUPERSET of every per-op
/// `fitIntoCMX` buffer list (each op's own list is its operands +
/// results with same-operand dedup; the weight-table operands are
/// operands) — if the superset fits, the reference's exact list fits.
fn op_buffer_sizes(ctx: &IrContext, op: OpId) -> Vec<i64> {
    let od = ctx.op(op);
    od.operands
        .iter()
        .chain(od.results.iter())
        .map(|&v| ctx.value_type(v).total_alloc_size() as i64)
        .collect()
}

pub struct TilingStrategyAssignmentPass;

impl Pass for TilingStrategyAssignmentPass {
    fn name(&self) -> &'static str {
        PASS
    }

    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/tiling_strategy_assignment.cpp:150-358"
    }

    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let loud = |detail: String| PassError {
            pass: PASS,
            message: format!(
                "{detail} — the VPUNN strategy search is not translated; reference: {}",
                "generate_tiling.cpp (getStrategies/getBestStrategy)"
            ),
        };
        for body in func_bodies(module) {
            for op in module.block(body).ops.clone() {
                let name = module.op(op).name.clone();
                if name.dialect != "VPU" || !TILING_CANDIDATE_OPS.contains(&name.op.as_str()) {
                    continue;
                }
                // getTilingMode :571-580 — fitsWithoutTiling (the CMX
                // fit over the op's buffers, the superset form) and
                // minNumTiles (all 1 at 1 tile — the pinned
                // MultiCluster no-op)
                let buffers = op_buffer_sizes(module, op);
                let fits = aligned_buffers_requirement_40xx(&buffers)
                    .map_err(|e| loud(format!("op '{:?}' buffer set: {e}", module.op(op).loc)))?
                    <= TOTAL_AVAILABLE_CMX;
                if !fits {
                    return Err(loud(format!(
                        "op '{:?}' ({}) does not fit into CMX without tiling — \
                         the reference would search a tiling strategy here",
                        module.op(op).loc,
                        name.to_string()
                    )));
                }
                // fits + NCE ⇒ the (PREFETCHING, true) candidate —
                // :371-380 of prefetchTilingConditionSatisfied: the
                // neutral tile supported in PREFETCHING mode (the op's
                // buffers + the parent compute op's output fit
                // together) ⇒ the condition returns false. The parent
                // output is bounded by the module's largest single
                // result — the conservative pair check.
                if NCE_OPS.contains(&name.op.as_str()) {
                    let max_result = module
                        .block(body)
                        .ops
                        .iter()
                        .flat_map(|&o| module.op(o).results.iter())
                        .map(|&v| module.value_type(v).total_alloc_size() as i64)
                        .max()
                        .unwrap_or(0);
                    let mut pair = buffers;
                    pair.push(max_result);
                    let pair_fits = aligned_buffers_requirement_40xx(&pair).map_err(|e| loud(e))?
                        <= TOTAL_AVAILABLE_CMX;
                    if !pair_fits {
                        return Err(loud(format!(
                            "op '{:?}' ({}) is a prefetching candidate whose parent \
                             output + buffers do not fit CMX together — the reference \
                             would enter the prefetching cost search",
                            module.op(op).loc,
                            name.to_string()
                        )));
                    }
                }
                // fits + non-NCE ⇒ getTilingMode nullopt ⇒ no attr.
            }
        }
        // No candidate entered strategiesForOp and no prefetch
        // condition survived :371-380 ⇒ the :334-347 attr-setting walk
        // sets nothing — the dump-proven no-op (the module doc).
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    /// The corpus class: a zdec2-shaped NCE.Convolution (KiB buffers)
    /// crosses untouched — the dump-proven no-op.
    #[test]
    fn the_corpus_class_crosses_as_a_no_op() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let ty = NdType::new(
            Shape(vec![1, 128, 4, 2]),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::DDR,
        );
        let body = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            b.create(
                OpName::new("VPU", "NCEConvolution"),
                vec![],
                vec![ty.clone()],
                body,
            );
            b.create(OpName::new("VPU", "RoPE"), vec![], vec![ty], body);
            body
        };
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the KiB-class corpus crosses as a no-op");
        for op in ctx.block(body).ops.clone() {
            assert!(ctx.get_attr(op, "tilingStrategy").is_none());
        }
    }

    /// The loud boundary: an op whose buffers exceed the CMX errors
    /// (the reference would run the VPUNN search).
    #[test]
    fn the_cmX_oversized_op_is_loud() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let ty = NdType::new(
            Shape(vec![1, 64, 512, 512]),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::DDR,
        );
        {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            b.create(OpName::new("VPU", "NCEConvolution"), vec![], vec![ty], body);
        }
        let err = TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert!(err.message.contains("does not fit into CMX"));
    }
}
