//! VPU.TilingStrategyAssignment + VPU.OutputPipelineTiling +
//! VPU.ApplyTiling — dialect/VPU/transforms/passes/
//! tiling_strategy_assignment.cpp / output_pipeline_tiling.cpp /
//! apply_tiling.cpp, 1:1 (corpus-scoped where marked).
//!
//! THE SESSION RESULT (2026-11-30, mnist closing): the entire tiling
//! family is DUMP-PROVEN a no-op on ALL FIVE corpus entries —
//! `scripts/vpux-refdump.sh <entry> tiling BEFORE|AFTER` shows the IR
//! byte-identical entering and leaving TilingStrategyAssignment,
//! VfTiling, OutputPipelineTiling, ApplyTiling, CopyOpTiling and
//! NNDMATiling on mnist-12, zattn-m4, zattn-rope, zattn-gqa-rot and
//! zdec2 (the only mutating member the filter matches is
//! SetupTilingConstraint, the init-compiler config-option pass that
//! runs BEFORE our stage-2a start and whose product — the
//! FragmentationAvoidRatioPipeliningLargeWeights option — the
//! SparsifyWeights session already derived dead at computeOpCount ≤
//! 350).
//!
//! # Why the pass is DERIVABLE without the cost model
//!
//! The pass's ONLY IR mutations are `tilingStrategy` (+
//! `tilingScenario`/`strategyCost`/`pinnedStrategy` on the full-search
//! path) attr assignments on `VPU::TilingBuilderOpInterface` ops
//! (tiling_strategy_assignment.cpp:236-243/:299-313; everything else
//! is analysis/cleanup). On the NPU40XX golden config every path to
//! those assignments declines before any VPUNN query:
//!
//! 1. **The precomputed builtin strategy table is EMPTY on NPU40XX**
//!    (singleton_initializer.cpp registers it on NPU50XX/NPU60XX
//!    only — src/NPU50XX/.../singleton_initializer.cpp:26,
//!    src/NPU60XX/.../:24; no 40XX registration exists), so
//!    applyPrecomputedStrategyTableBinary never runs (:199-204).
//! 2. **`enableTilingFullSearchSpace` = false**
//!    (NPU40XX passes.hpp:36-38 cl::init(false)) — the
//!    TemporalTilingDriver walk (:227-243) is dead.
//! 3. **`enableDynamicDimAlignment` = false** (dialect passes.hpp:102
//!    cl::init(false)) — setDynamicDimAlignment/remove never touch the
//!    func.
//! 4. `getTilingMode` (generate_tiling.cpp:549-601) returns
//!    ISOLATED/PIPELINING only when `!fitsWithoutTiling(op)` or
//!    `minNumTiles` requires tiling. `minNumTiles` is all-1s for every
//!    static-shape op with dims <= VPU_DIMENSION_LIMIT
//!    (core/tiling.cpp:3123-3160: the NCE arm needs a dim over 8192 —
//!    the EnsureNCEOpsSizeRequirements session proved none on the
//!    corpus; the non-NCE arm needs dynamic host-compile shapes).
//!    So the ONLY firing condition is an op whose buffers do NOT fit
//!    CMX untiled — checked below (the loud arm).
//! 5. NCE ops that fit get `(PREFETCHING, candidate=true)` (:586-589)
//!    but the prefetch arm declines UNCONDITIONALLY:
//!    `prefetchTilingConditionSatisfied` (:339-381) requires
//!    `isPrefetchingTilingSupported()` — and that interface method
//!    DEFAULTS TO FALSE (ops_interfaces.td:724-731) with ZERO
//!    VPU-dialect overrides (the only overrides are VPUIP external
//!    models, dialect/VPUIP/IR/ops.cpp:519/:555/:604 — a different
//!    stage). Same for the SW pipelining arm:
//!    `pipeliningTilingOfSWConditionSatisfied` (:411-436) requires
//!    `isPipeliningTilingSupported()` on op AND parent — also
//!    default-false, zero VPU-dialect overrides — so
//!    `isSWLayerPipeliningTilingStrategiesBeneficial` (the VPUNN
//!    query) is UNREACHABLE at this stage.
//! 6. `writePrecomputedStrategyTableJSON` (cleanup, :313) writes a
//!    side JSON file only — no IR mutation.
//!
//! **OutputPipelineTiling** (output_pipeline_tiling.cpp:167-262)
//! walks NCE ops that ALREADY carry a `tilingStrategy` attr
//! (:200-204 `if (!origOp->hasAttr(tilingStrategy)) return;`) — with
//! TSA declined there is nothing to pipeline. **ApplyTiling**
//! (apply_tiling.cpp) applies `tilingStrategy` attrs — same
//! predicate. Both are proven no-ops by "no op carries a
//! tilingStrategy attr", which the TSA no-op guarantees and the dump
//! confirms.
//!
//! # The loud arm (the honest cost-model residual)
//!
//! An op whose aligned operand+result buffers (plus the NCE
//! weight-table reservation) exceed the total CMX would enter the
//! ISOLATED/PIPELINING strategy search —
//! `getHwLayerTilingStrategiesWithCost` over the VPUNN LayerCostModel
//! (generate_tiling.cpp:157-170, `enableVPUNNCostForTiling` = TRUE on
//! NPU40XX, NPU40XX passes.hpp:41-43) — the named untranslated
//! surface. Such an op errors loudly here instead of silently
//! dropping the tiling.
//!
//! # The fit accounting (corpus-scoped 1:1)
//!
//! `fitsWithoutTiling` (generate_tiling.cpp:536-543) calls the op's
//! `isSupportedTiling(fullTile, ISOLATED)`, whose NCE/SW
//! implementations bottom out in `fitIntoCMX` (e.g. nce_convolution
//! .cpp:45-78: input + filter + output + the weight-table buffers,
//! `calculateAlignedBuffersMemoryRequirement` vs
//! `getTotalCMXSize`); the SW form (ops/abs.cpp:76-90 et al.) is
//! input + output. The substrate computes the same sums over the
//! op's operand/result types (compact alloc bytes, each buffer
//! aligned to 16 — the 40XX alignment class) against the total CMX
//! 1571840 B (COMPILER_CMX_SIZE_1_5MB 1536 KB − HW_RESERVED_CMX 1 KB,
//! the golden config's own `config.MemoryResource 1571840 bytes of
//! @CMX_NN`). The weight-table reservation is 16 B per OC
//! (NCEInvariant::getWeightTableBuffers — the KG table form the
//! stage22/m4 sessions pinned).

use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.TilingStrategyAssignment";

/// The total CMX on the golden NPU40XX config (1 NCE resource):
/// platform_resources.hpp:27 COMPILER_CMX_SIZE_1_5MB − HW_RESERVED_CMX
/// — the config dump's own `1571840 bytes of @CMX_NN`.
const TOTAL_CMX_SIZE: i64 = 1_571_840;

/// tiling.hpp:47 `LARGE_CONST_THRESHOLD_RATIO` — the const-filter
/// PIPELINING trigger threshold (ceil(CMX * 0.25), isLargeFilterOp,
/// generate_tiling.cpp:475-486).
const LARGE_CONST_THRESHOLD_RATIO: f64 = 0.25;

/// The per-buffer alignment class for
/// `calculateAlignedBuffersMemoryRequirement` on NPU40XX (the 16-B
/// alignment the KG tables/activations carry; a conservative
/// over-count never hides a misfit).
const BUFFER_ALIGNMENT: i64 = 16;

/// The VPU ops implementing `VPU::TilingBuilderOpInterface` — the
/// tblgen trait lists (head-of-def) across
/// tblgen/.../dialect/VPU/ops/*.td (156 ops). The substrate walk set:
/// an op NOT in this list is not walked by the reference pass either.
pub const TILING_BUILDER_OPS: &[&str] = &[
    "Abs",
    "Acos",
    "Acosh",
    "Add",
    "And",
    "Asin",
    "Asinh",
    "Atan",
    "Atanh",
    "Attention",
    "AvgPool",
    "AvgPool16",
    "BitwiseAnd",
    "BitwiseLeftShift",
    "BitwiseNot",
    "BitwiseOr",
    "BitwiseRightShift",
    "BitwiseXor",
    "Ceiling",
    "Clamp",
    "Convert",
    "Convolution",
    "Cos",
    "Cosh",
    "CumSum",
    "DFT",
    "DeformableConvolution",
    "DepthToSpace",
    "Dequantize",
    "Desparsify",
    "DetectionOutputDecodeBoxes",
    "DetectionOutputNmsCaffe",
    "DetectionOutputSort",
    "Divide",
    "DynamicDequantize",
    "DynamicQuantize",
    "Elu",
    "Equal",
    "Erf",
    "ErfInv",
    "Exp",
    "FakeQuantize",
    "FlashSDPA",
    "Floor",
    "FloorMod",
    "GRUGates",
    "GRUSequence",
    "GRUSequenceLastPart",
    "GatedDeltaNet",
    "Gather",
    "GatherDMA",
    "GatherElements",
    "GatherND",
    "Gelu",
    "GenericSwLayer",
    "Greater",
    "GreaterEqual",
    "GridSample",
    "GroupConvolution",
    "GroupQuantCorrection",
    "HSigmoid",
    "HSwish",
    "HardSigmoid",
    "IDFT",
    "IRDFTLastAxis",
    "Interpolate",
    "IsFinite",
    "IsInf",
    "LRN",
    "LSTMGates",
    "LeakyRelu",
    "Less",
    "LessEqual",
    "Log",
    "LogSoftmax",
    "LogSoftmaxPeak",
    "LogSoftmaxTopK",
    "LogicalNot",
    "LogicalOr",
    "LogicalXor",
    "MVN",
    "MVN1MeanVar",
    "MVN1Normalize",
    "MVN1Sum",
    "MVN6",
    "MatMul",
    "MaxPool",
    "MaxPool8",
    "Maximum",
    "MemPermute",
    "Minimum",
    "Mish",
    "Mod",
    "Multiply",
    "Negative",
    "NormalizeL2",
    "NotEqual",
    "OneHot",
    "PRelu",
    "Pad",
    "PermuteQuantize",
    "PopulateWeightTable",
    "Power",
    "Quantize",
    "RDFTUncut",
    "RMS",
    "RandomUniform",
    "ReLU",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogicalAnd",
    "ReduceLogicalOr",
    "ReduceMax",
    "ReduceMean",
    "ReduceMin",
    "ReduceProd",
    "ReduceSquare",
    "ReduceSum",
    "Reverse",
    "ReverseSequence",
    "RoPE",
    "Roll",
    "Round",
    "SDPA",
    "ScaleShift",
    "ScatterElementsUpdate",
    "Select",
    "Selu",
    "Sigmoid",
    "Sign",
    "Sin",
    "Sinh",
    "SoftMax",
    "SoftPlus",
    "SpaceToDepth",
    "Sparsify",
    "Sqrt",
    "SquaredDifference",
    "StridedSlice",
    "Subtract",
    "Swish",
    "Tan",
    "Tanh",
    "Tile",
    "TopK",
    "YuvToRgb",
    // the NCE family (dpu.td:137-733 et al.)
    "NCE.AveragePool",
    "NCE.CompressConvolution",
    "NCE.Convolution",
    "NCE.DepthConvolution",
    "NCE.Eltwise",
    "NCE.Interpolate",
    "NCE.MatMul",
    "NCE.MaxPool",
    "NCE.Permute",
    "NCE.Reduce",
];

/// The NCE conv-family ops whose `fitIntoCMX` reserves the per-OC
/// weight-table buffers (nce_convolution.cpp:68-70 et al.).
const NCE_CONV_FAMILY: &[&str] = &[
    "NCE.Convolution",
    "NCE.CompressConvolution",
    "NCE.DepthConvolution",
    "NCE.MatMul",
];

fn is_tiling_builder(name: &OpName) -> bool {
    name.dialect == "VPU" && TILING_BUILDER_OPS.contains(&name.op.as_str())
}

fn is_nce_op(name: &OpName) -> bool {
    name.dialect == "VPU" && NCE_INTERFACE_OPS.contains(&name.op.as_str())
}

fn aligned(size: i64) -> i64 {
    (size + BUFFER_ALIGNMENT - 1) / BUFFER_ALIGNMENT * BUFFER_ALIGNMENT
}

/// `fitsWithoutTiling` (generate_tiling.cpp:536-543) — the full-output
/// tile's buffer set vs the total CMX. Corpus-scoped: the NCE conv
/// family reserves the per-OC weight-table buffers (16 B/OC); the
/// distributed-typed forms are dead at 1 tile (no distributed types
/// exist while MultiClusterStrategyAssignment is a 1-tile no-op).
fn fits_without_tiling(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let name = ctx.op(op).name.op.as_str();
    let mut buffers: Vec<i64> = Vec::new();
    for &v in &ctx.op(op).operands {
        buffers.push(ctx.value_type(v).total_alloc_size() as i64);
    }
    for &v in &ctx.op(op).results {
        buffers.push(ctx.value_type(v).total_alloc_size() as i64);
    }
    if NCE_CONV_FAMILY.contains(&name) {
        // the KG weight-table reservation: 16 B per output channel
        // (NCEInvariant::getWeightTableBuffers; the m4 golden's
        // OC-16 table = 256 B). OC = the result's C dim (4D NCHW).
        let out = ctx.value_type(ctx.op(op).results[0]);
        let shape = out.shape.raw();
        if shape.len() != 4 {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "a {name} op with a {}-D result — the grouped 5D \
                     channel dim has no corpus form (the weight-table \
                     reservation derivation needs DimsGroups5D)",
                    shape.len()
                ),
            });
        }
        buffers.push(16 * shape[1]);
    }
    let total: i64 = buffers.iter().map(|&b| aligned(b)).sum();
    Ok(total <= TOTAL_CMX_SIZE)
}

/// `isLargeFilterOp` (generate_tiling.cpp:463-497) — a const filter
/// over ceil(CMX * 0.25) triggers the PIPELINING strategy search.
fn large_const_filter(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let name = ctx.op(op).name.op.as_str();
    if !NCE_CONV_FAMILY.contains(&name) {
        return Ok(false);
    }
    // the weights operand (operand 1); a GroupSparseTensor producer is
    // the sparsified const form — the DATA tensor operand 0 of the
    // group is the filter size carrier
    let weights = ctx.op(op).operands[1];
    let ty = ctx.value_type(weights).clone();
    let threshold = (TOTAL_CMX_SIZE as f64 * LARGE_CONST_THRESHOLD_RATIO).ceil() as i64;
    Ok(aligned(ty.total_alloc_size() as i64) > threshold)
}

/// The walk: every TilingBuilder op must decline every
/// strategy-assignment path under the golden config (see the module
/// doc for the per-path citations). Any op that would reach the
/// untranslated VPUNN strategy search errors loudly.
fn walk_declines(ctx: &IrContext) -> Result<(), PassError> {
    for body in func_bodies(ctx) {
        for op in ctx.walk_block(body) {
            let name = ctx.op(op).name.clone();
            if !is_tiling_builder(&name) {
                continue;
            }
            // path 5a: fits-without-tiling — the ONLY route to
            // ISOLATED/PIPELINING (minNumTiles is all-1s: static
            // shapes, dims <= 8192 — the EnsureNCE session's proof)
            if !fits_without_tiling(ctx, op)? {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.{} at {:?} does NOT fit CMX untiled ({} B \
                         buffers vs {} B) — getTilingMode returns ISOLATED \
                         and the strategy search (getHwLayerTilingStrategies\
                         WithCost over the VPUNN LayerCostModel, \
                         generate_tiling.cpp:157-170; enableVPUNNCostForTil\
                         ing=true on NPU40XX) is not translated. MILE-24: \
                         the LLM graph is the first corpus entry to reach \
                         this boundary (the tiling band's exit — the \
                         embedding GatherDMA's buffers; the five small \
                         corpus entries are still the dump-proven no-op)",
                        name.op,
                        ctx.op(op).loc,
                        "over-budget",
                        TOTAL_CMX_SIZE,
                    ),
                });
            }
            // the NCE large-const PIPELINING trigger
            if is_nce_op(&name) && large_const_filter(ctx, op)? {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "VPU.{} at {:?} carries a large const filter (over \
                         ceil(CMX*{}) B) — the PIPELINING strategy search \
                         (getTilingStrategy(PIPELINING) +
                         largeFilterPipelineConditionSatisfied, \
                         generate_tiling.cpp:505-523) is not translated; no \
                         corpus filter reaches the threshold",
                        name.op,
                        ctx.op(op).loc,
                        LARGE_CONST_THRESHOLD_RATIO
                    ),
                });
            }
            // NCE prefetch candidates and SW pipelining candidates
            // both decline at the interface defaults
            // (isPrefetchingTilingSupported /
            // isPipeliningTilingSupported = false, ops_interfaces.td
            // :715-736 — zero VPU-dialect overrides) — no attr is set
        }
    }
    Ok(())
}

/// `TilingStrategyAssignmentPass` — the safeRunOnFunc decline proof
/// (the walk above); the builtin table, full-search and dynamic-align
/// arms are dead on the golden config (module doc items 1-3).
pub struct TilingStrategyAssignmentPass;

impl Pass for TilingStrategyAssignmentPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/tiling_strategy_assignment.cpp:180-313"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        walk_declines(ctx)
    }
}

/// `OutputPipelineTilingPass` (output_pipeline_tiling.cpp:152-262):
/// walks NCE ops that ALREADY carry a `tilingStrategy` attr
/// (:200-204). With the TSA decline proven there is nothing to
/// pipeline — the no-op condition is "no op carries a tilingStrategy
/// attr", checked loudly.
pub struct OutputPipelineTilingPass;

impl Pass for OutputPipelineTilingPass {
    fn name(&self) -> &'static str {
        "VPU.OutputPipelineTiling"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/output_pipeline_tiling.cpp:152-262"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            for op in ctx.walk_block(body) {
                if ctx.op(op).attrs.contains_key("tilingStrategy") {
                    return Err(PassError {
                        pass: "VPU.OutputPipelineTiling",
                        message: format!(
                            "op at {:?} carries a tilingStrategy attr — the \
                             output-pipelining search (isTilingAdjustmentBene\
                             ficial over the LayerCostModel, \
                             output_pipeline_tiling.cpp:225-262) would run \
                             and is not translated; no corpus op carries the \
                             attr (TSA declines, dump-proven)",
                            ctx.op(op).loc
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// `ApplyTilingPass` (apply_tiling.cpp): applies `tilingStrategy`
/// attrs via fillDividedTiles/applyTileStrategy — with none assigned
/// (the TSA decline) there is nothing to apply.
pub struct ApplyTilingPass;

impl Pass for ApplyTilingPass {
    fn name(&self) -> &'static str {
        "VPU.ApplyTiling"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/apply_tiling.cpp"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            for op in ctx.walk_block(body) {
                if ctx.op(op).attrs.contains_key("tilingStrategy") {
                    return Err(PassError {
                        pass: "VPU.ApplyTiling",
                        message: format!(
                            "op at {:?} carries a tilingStrategy attr — \
                             applyTileStrategy (fillDividedTiles, the tiling \
                             rewrite machinery) is not translated; no corpus \
                             op carries the attr (TSA declines, dump-proven)",
                            ctx.op(op).loc
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, Attribute, InsertPos, OpBuilder};

    fn ty(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// one func with a single VPU.NCE.Convolution (input, filter,
    /// weights-table operands as block args — the mnist conv1 shape
    /// family)
    fn conv_module(input: Vec<i64>, filter: Vec<i64>, out: Vec<i64>) -> IrContext {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let in_val = ctx.add_block_arg(body, ty(input));
        let f_val = ctx.add_block_arg(body, ty(filter));
        let w_val = ctx.add_block_arg(body, ty(vec![out[1], 1, 1, 4]));
        let conv = create_op_at(
            &mut ctx,
            OpName::new("VPU", "NCE.Convolution"),
            vec![in_val, f_val, w_val],
            vec![ty(out)],
            Some("Conv_test".to_string()),
            InsertPos::Before(ret),
        );
        let out_val = ctx.op(conv).results[0];
        ctx.op_mut(ret).operands = vec![out_val];
        ctx.values[out_val.0 as usize]
            .uses
            .push(crate::vpux::ir::Use {
                op: ret,
                operand: 0,
            });
        ctx
    }

    /// THE MNIST FORM (the live dump's conv1): input [1,16,28,28],
    /// filter [16,16,5,5] — every tiling path declines (dump-proven).
    #[test]
    fn mnist_conv_fits_and_declines() {
        let mut ctx = conv_module(vec![1, 16, 28, 28], vec![16, 16, 5, 5], vec![1, 16, 28, 28]);
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the mnist-sized conv declines every tiling path");
        OutputPipelineTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("no tilingStrategy attr exists");
        ApplyTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("nothing to apply");
    }

    /// the FC conv (the dump's [1,256,1,1] input) — declines too.
    #[test]
    fn fc_conv_declines() {
        let mut ctx = conv_module(vec![1, 256, 1, 1], vec![16, 256, 1, 1], vec![1, 16, 1, 1]);
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
    }

    /// A conv whose buffers exceed the total CMX errors loudly (the
    /// VPUNN strategy-search residual).
    #[test]
    fn oversized_conv_errors_loudly() {
        // 1x16x2048x2048 f16 output = 128 MiB >> 1.5 MiB CMX
        let mut ctx = conv_module(
            vec![1, 16, 2048, 2048],
            vec![16, 16, 5, 5],
            vec![1, 16, 2048, 2048],
        );
        let err = TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect_err("the oversized conv must error");
        assert_eq!(err.pass, PASS);
        assert!(err.message.contains("VPUNN"), "{}", err.message);
    }

    /// A tilingStrategy attr breaks the OutputPipelineTiling/
    /// ApplyTiling no-op proofs loudly.
    #[test]
    fn tiling_strategy_attr_breaks_the_no_op_loudly() {
        let mut ctx = conv_module(vec![1, 16, 28, 28], vec![16, 16, 5, 5], vec![1, 16, 28, 28]);
        for op in ctx.walk_block(ctx.module_block()) {
            if ctx.op(op).name.op == "NCE.Convolution" {
                ctx.set_attr(op, "tilingStrategy", Attribute::IntArray(vec![1, 1, 1, 1]));
            }
        }
        let mut p = OutputPipelineTilingPass;
        assert!(p.run(&mut ctx, &PassContext::default()).is_err());
        let mut p = ApplyTilingPass;
        assert!(p.run(&mut ctx, &PassContext::default()).is_err());
    }
}
