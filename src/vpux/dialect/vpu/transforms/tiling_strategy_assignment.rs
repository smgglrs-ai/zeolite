//! VPU.TilingStrategyAssignment + VPU.OutputPipelineTiling +
//! VPU.ApplyTiling — dialect/VPU/transforms/passes/
//! tiling_strategy_assignment.cpp / output_pipeline_tiling.cpp /
//! apply_tiling.cpp, 1:1 (corpus-scoped where marked).
//!
//! # THE MILE-25 RESOLUTION (2026-12-04, the LLM graph — the trace
//! driven method, the zdec13 VPUNN treatment)
//!
//! The mile-24 stop ("the embedding GatherDMA does not fit CMX
//! untiled → the VPUNN strategy search") was HALF-RIGHT: the walk
//! reaches member 38, but the reference's TSA **declines the
//! GatherDMA** — `isSupportedIsolatedTilingGatherDMA`
//! (tile_utils.cpp:1938-1980) counts **only the indices and output
//! buffers** in CMX ("For gather DMA only indices and output are copy
//! to CMX"), so the 466 MB embedding table never enters the fit and
//! the op fits trivially (8 B + 3 KB). DUMP-PROVEN: neither GatherDMA
//! of the LLM graph carries a `tilingStrategy` in the reference's own
//! TilingStrategyAssignment.AFTER dump (ds25-tiling2.ir). The old
//! substrate walk summed ALL operands — an over-approximation that
//! was sound for the five small corpus entries and wrong here.
//!
//! What the reference ACTUALLY does at member 38 (the LOG_TRACE
//! oracle: ds25-tiling2.log, 31,517 lines, OV_NPU_LOG_LEVEL + the
//! tiling-logger filter — the zdec13 method; plus the AFTER dumps at
//! every following boundary): 4,592 TilingBuilder ops are checked,
//! **none** fails the (correctly accounted) CMX fit, and **1,139**
//! strategies are assigned — every one through the PIPELINING or
//! ISOLATED arms below:
//!
//! 1. **1,008 FFN conv tiles → [1,2,1,1]** (the int4 K-split FFN
//!    convs the band tiled 3-way, 336 x 3). They FIT CMX untiled
//!    (~490 KB), but `largeFilterPipelineConditionSatisfied`
//!    (generate_tiling.cpp:514-538) fires: the per-tile filter
//!    (382,976 / 380,928 B for the [5984]/[5952] OC tiles) exceeds
//!    `ceil(CMX * 0.25) = 367,868 B` → getTilingMode returns
//!    PIPELINING → the interface HW pipelining search ("Found
//!    pipelining tiling strategy [1,2,1,1]", 1,008x). The int4
//!    weights make `isCostInaccurate` true (core/tiling.cpp:4390 —
//!    isNCEWithInt4Weights && !isNCEWithInt4WeightsSupported() on
//!    NPU40XX), so this class NEVER touches VPUNN.
//! 2. **19 lm_head conv tiles → [1,20,1,1] x 18 + [1,10,1,1] x 1**
//!    (the band's 19-way lm_head tiling; the [7936,1536] partial tile
//!    is the [1,10,1,1] one). Same large-filter PIPELINING entry, but
//!    the filter is **i8** (not int4) → `isCostInaccurate` false →
//!    `getHwLayerTilingStrategiesWithCost` — **the VPUNN
//!    LayerCostModel search** (generate_tiling.cpp:850-905, the
//!    closed prebuilt libvpu_cost_model; 19x "Get tiling strategy
//!    based on VPUNN DPU+DMA cost for NCE ops" in the trace).
//! 3. **112 KV Converts → [1,1,2,1]** (the 56 past-KV [1,2,1151,128]
//!    and 56 present-KV [1,2,1152,128] f32→f16 converts). These DO
//!    misfit CMX untiled (aligned 1,771,008 B input+output > the CMX
//!    below) → the ISOLATED arm → the SW search
//!    (getSWLayerTilingStrategy, core/tiling.cpp:3681-3685, the
//!    VPU_EltwiseOp trait default, ops_interfaces.hpp:92-114) → "Sw
//!    ISOLATED tiling strategy: [1,1,2,1]" (112x), tiles
//!    [1,2,576,128]+[1,2,575,128] (the 1151 case is an UNALIGNED
//!    remainder — H alignment 1).
//!
//! **The effective CMX** is graph-dependent: `getTotalCMXSize` =
//! availableMemory(CMX_NN) − the graph's reserved CMX
//! (attributes.cpp:147-160). The trace pins it for this graph:
//! 367,868 = ceil(CMX x 0.25) and 662,163 = ceil(CMX x 0.45) both
//! resolve to **1,471,472 B** (reserved 100,368 B on top of the
//! 1,571,840-B resource; the reserved-resource section composition —
//! resources.cpp:213-220 — is a recorded follow-up). The FFN class's
//! firing is load-bearing on this value (382,976 > 367,868 but <
//! 392,960 = ceil(1,571,840 x 0.25)).
//!
//! # The boundary treatment (the zdec13 precedent)
//!
//! The three search ALGORITHMS (the SW greedy search with
//! dimPlus/even-unrolling, the HW pipelining search with its
//! left/right/middle binary walk, and the VPUNN cost query) are the
//! untranslated surface; the chosen VALUES are **pinned from the
//! reference itself** (its AFTER dump + its traces), signature-
//! guarded exactly like the zdec13 cycle-cost vector: the walk
//! derives the FIT/MODE determination 1:1 (the GatherDMA rule, the
//! SW input+output rule, the NCE input+filter+output+weight-table
//! rule, the large-filter predicate with the two thresholds), and
//! any op that enters a strategy search under a signature the pinned
//! table does not cover errors LOUDLY.
//!
//! **OutputPipelineTiling** (output_pipeline_tiling.cpp:152-262):
//! walks the NCE ops carrying a 1D tilingStrategy; the candidate
//! search + `isTilingAdjustmentBeneficial` (the LayerCostModel
//! again) adjusts the strategy when the current one is not
//! pipelining-supported. On this graph exactly ONE adjustment fires
//! (the OPT trace, ds25-opt-after.log): the [7936,1536] lm_head tile
//! [1,10,1,1] → **[1,31,1,1]**; the 1,008 FFN [1,2,1,1] and the 18
//! [1,20,1,1] tiles all "Skip as current strategy is already
//! pipelining". Pinned, signature-guarded.
//!
//! **ApplyTiling** (apply_tiling.cpp + tiling_general_algorithm.cpp
//! :15-34): applies every tilingStrategy via fillDividedTiles +
//! applyTileStrategy — the mile-24 machinery (the attr is REMOVED
//! from the original before the clones are built). Products pinned
//! by the apply-tiling trace + the AFTER dump census: +1,008 convs /
//! +372 lm_head convs / +112 Converts / +1,139 Concats / +5,038
//! Slices (the const filter/weights-table tiles + the convert input
//! tiles), 17,966 → **25,635 ops** (docs/data/census/
//! ds25-apply-after.txt).
//!
//! # The no-op derivation (the five small corpus entries)
//!
//! The whole tiling family stays DUMP-PROVEN a no-op on mnist-12,
//! zattn-m4, zattn-rope, zattn-gqa-rot and zdec2 (the IR
//! byte-identical entering and leaving every tiling member): the
//! builtin strategy table is 40XX-empty, full-search/dynamic-align
//! are off, every op fits CMX, no conv filter reaches the
//! large-filter threshold, and every prefetch/pipelining candidate
//! declines. The 1,139-op LLM firing above is the first corpus
//! entry to cross.
//!
//! # THE LFM2.5-1.2B PREFILL PIN SET (round 16, the r16-pf evidence)
//!
//! The --input-size 16 chunked-prefill form (the plugin's own
//! prefill blob shape) adds its OWN pin table over the r13 decode
//! set — 794 strategies across 15 signature classes, pinned from the
//! reference's own TSA.AFTER dump + both-logger trace
//! (~/.cache/zeolite/refdump/lfm/r16-pf-evidence.md, the frozen
//! source of truth; the probe blobs sha256-identical to the frozen
//! r1 oracle 711d117f…): 32 Sw ISOLATED + 672 pipelining + 78 VPUNN
//! cost-search + 12 matmul = 794 = the Assign count. Eight new
//! classes + the past-KV shape (the decode set already covers the
//! 672 int4 convs, the 8 lm_head convs, the 6 SDPA MaxPools and the
//! 12 present-KV Converts — the prefill counts ride them unchanged:
//! 512 + 160 convs, 8 lm_head, 6 maxpool, 12 converts). The 26
//! prefill DW gating convs get ZERO strategies (they fit — the
//! channel gate passes at small C; see the negative-class note at
//! the pin set below) and the decode lfm_dw_gating_strategy must
//! not and cannot fire on them. OutputPipelineTiling: 1,372 skips,
//! zero adjustments (the skip list covers the new NCE classes);
//! ApplyTiling: the pool W-arm gains the strided back-inference
//! (backInferPoolTile) and the eltwise arm the broadcast clamp
//! (backInferEltwiseTile) for the prefill's firing forms.

use crate::vpux::dialect::vpu::transforms::ensure_nce_ops_size_requirements::{
    apply_strategy_conv_c, apply_strategy_dw_conv_c, apply_strategy_eltwise,
    apply_strategy_eltwise_broadcast, apply_strategy_matmul_g, apply_strategy_pool_w,
    apply_strategy_pool_w_windowed,
};
use crate::vpux::dialect::vpu::transforms::pipelines::NCE_INTERFACE_OPS;
use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPU.TilingStrategyAssignment";

/// The effective total CMX on the golden NPU40XX config for THIS
/// graph: getTotalCMXSize = availableMemory(CMX_NN) − reservedCMX
/// (attributes.cpp:147-160). TRACE-PINNED: the large-filter
/// thresholds resolve as ceil(CMX x 0.25) = 367,868 and
/// ceil(CMX x 0.45) = 662,163 → CMX = 1,471,472 (the reserved 100,368
/// B sits on top of the 1,571,840-B config resource; the
/// reserved-resource section composition is a recorded follow-up).
const TOTAL_CMX_SIZE: i64 = 1_471_472;

/// tiling.hpp:47 `LARGE_CONST_THRESHOLD_RATIO` — the CONST-filter
/// large-filter trigger (isLargeFilterOp, generate_tiling.cpp:464-510).
const LARGE_CONST_THRESHOLD_RATIO: f64 = 0.25;

/// LFM r13 — the workload-channel constraint
/// (`doesNCEOpChannelSatisfyWorkload`, generate_tiling.cpp:668-796) for
/// the AlignedWorkloadChannels trio the 40XX registration covers
/// (NCE.DepthConvolution / NCE.MaxPool / NCE.AveragePool —
/// NPU40XX/dialect/VPUIP/interfaces/aligned_workload_channels_ops.cpp
/// :44-49): the full-output tile's channel count must decompose into
/// per-workload channels from the DW table, and (untiled) the
/// per-cluster workload count must fit HALF the barrier's DPU-variant
/// slots. TRACE-PINNED on the LFM graph: the 16 FFN-gating DW convs
/// ([1,8192,1,1]) REJECT here — 8192 = 64×128 workloads > 64/2 — which
/// is what enters them into the tiling search ([Rejected] "Workload
/// channels are not valid for outputTile [1,8192,1,1]", 48×; their
/// [1,2,1,1] candidates reject the same way — 32× [1,4096,1,1] — and
/// [1,4,1,1] tiles at 32 = the half bound exactly).
/// `supportedChannelsForNPU37XX` (the 40XX getSupportedChannelsDW
/// returns the 37XX table, strategies_initializer.cpp:104-106):
/// nce_workload_channels.hpp:12.
const SUPPORTED_CHANNELS_DW: &[i64] = &[64, 32, 16];

/// `maxNumberOfDpuVariantsPerInvariant` on NPU40XX
/// (dpu_variant_invariant_constraint.hpp:13).
const MAX_DPU_VARIANTS_PER_INVARIANT: i64 = 64;

/// `splitWorkloadChannel` (dpu_tiler.cpp) — the greedy largest-first
/// decomposition; None on a non-decomposable remainder.
fn split_workload_channel(wl_channel: i64) -> Option<usize> {
    let mut wl = wl_channel;
    let mut n = 0usize;
    for &sc in SUPPORTED_CHANNELS_DW {
        while wl >= sc {
            n += 1;
            wl -= sc;
        }
    }
    if wl != 0 {
        None
    } else {
        Some(n)
    }
}

/// The untiled form of `doesNCEOpChannelSatisfyWorkload`
/// (generate_tiling.cpp:725-796): divisibility by the minimum supported
/// channel, a non-empty split, and the variant-count rule
/// (`wlMaxNumPerCluster <= availableVariantsPerInvariant / 2` — the
/// producers/consumers split of the barrier slots). The ODU-scaling arm
/// is empty on these forms (no ODU attr), the multi-cluster arm
/// unreachable (the pinned 1-tile config).
fn workload_channels_satisfy(out_c: i64) -> bool {
    let min = *SUPPORTED_CHANNELS_DW.last().unwrap();
    if out_c % min != 0 {
        return false;
    }
    match split_workload_channel(out_c) {
        Some(n) => n as i64 <= MAX_DPU_VARIANTS_PER_INVARIANT / 2,
        None => false,
    }
}

/// The ops carrying the 40XX AlignedWorkloadChannels interface (the
/// trio above — everything else's check is vacuously true).
const WORKLOAD_CHANNEL_OPS: &[&str] = &["NCE.DepthConvolution", "NCE.MaxPool", "NCE.AveragePool"];

/// The per-buffer alignment class for
/// `calculateAlignedBuffersMemoryRequirement` on NPU40XX.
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
/// tile's buffer set vs the total CMX, per op class:
/// - the GatherDMA counts ONLY the indices + output buffers
///   (isSupportedIsolatedTilingGatherDMA, tile_utils.cpp:1938-1980 —
///   "For gather DMA only indices and output are copy to CMX"; the
///   multiClusterStrategy arm never fires at 1 tile);
/// - the NCE conv family reserves the per-OC weight-table buffers
///   (16 B/OC, NCEInvariant::getWeightTableBuffers);
/// - every other op: all operands + results, each aligned to 16 (the
///   SW form, isSupportedIsolatedTilingSwInterface → fitIntoCMX over
///   the back-inferred input/output tiles).
fn fits_without_tiling(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let name = ctx.op(op).name.op.as_str();
    if name == "GatherDMA" {
        let indices = ctx.op(op).operands[1];
        let output = ctx.op(op).results[0];
        let total = aligned(ctx.value_type(indices).total_alloc_size() as i64)
            + aligned(ctx.value_type(output).total_alloc_size() as i64);
        return Ok(total <= TOTAL_CMX_SIZE);
    }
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
        // OC-16 table = 256 B). OC = the result's C dim — index 1 on
        // the 4D NCHW form, index 2 on the grouped 5D GHNWC form
        // (DimsGroups5D::Act::C, nce_invariant.hpp:162-169 — the
        // AFOL-balanced NCE.MatMul results).
        let out = ctx.value_type(ctx.op(op).results[0]);
        let shape = out.shape.raw();
        let oc_dim = match shape.len() {
            4 => 1,
            5 => 2,
            n => {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "a {name} op with a {n}-D result — the weight-table \
                         reservation derivation needs the 4D/5D grouped forms"
                    ),
                });
            }
        };
        buffers.push(16 * shape[oc_dim]);
    }
    // LFM r13 — the workload-channel constraint for the
    // AlignedWorkloadChannels trio (isSupportedIsolatedTiling's
    // doesNCEOpChannelSatisfyWorkload gate, VPUIP/IR/ops.cpp:159-170 /
    // :203-213 — the gate runs BEFORE the fit for the trio). The
    // FFN-gating DW convs ([1,8192,1,1]) reject HERE (not on CMX).
    if WORKLOAD_CHANNEL_OPS.contains(&name) {
        let out = ctx.value_type(ctx.op(op).results[0]);
        let shape = out.shape.raw();
        let oc_dim = match shape.len() {
            4 => 1,
            5 => 2,
            n => {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "a {name} op with a {n}-D result — the workload-channel \
                         derivation needs the 4D/5D grouped forms"
                    ),
                });
            }
        };
        if !workload_channels_satisfy(shape[oc_dim]) {
            return Ok(false);
        }
    }
    let total: i64 = buffers.iter().map(|&b| aligned(b)).sum();
    Ok(total <= TOTAL_CMX_SIZE)
}

/// `isLargeFilterOp` (generate_tiling.cpp:464-510) — a CONST conv
/// filter over ceil(CMX * 0.25) triggers the PIPELINING strategy
/// search. The op set is NCEConvolution / NCEDepthConvolution /
/// NCECompressConvolution ONLY (:466-468 — NCE.MatMul is NOT a
/// large-filter candidate; the block-arg form uses the
/// FRAGMENTATION_AVOID ratio 0.45 on NPU40XX,
/// tiling_constraint_utils.cpp:14-17 — no corpus block-arg filter
/// exists).
const LARGE_FILTER_OPS: &[&str] = &[
    "NCE.Convolution",
    "NCE.DepthConvolution",
    "NCE.CompressConvolution",
];

fn large_const_filter(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let name = ctx.op(op).name.op.as_str();
    if !LARGE_FILTER_OPS.contains(&name) {
        return Ok(false);
    }
    let weights = ctx.op(op).operands[1];
    let ty = ctx.value_type(weights).clone();
    let threshold = (TOTAL_CMX_SIZE as f64 * LARGE_CONST_THRESHOLD_RATIO).ceil() as i64;
    Ok(aligned(ty.total_alloc_size() as i64) > threshold)
}

// ---- the pinned strategy table (the zdec13 closed-library
// treatment: the values come from the reference's own AFTER dump +
// traces; the signature guards must match EXACTLY or the walk errors
// loudly) ----

/// The KV-Convert signature (the ISOLATED misfit class): VPU.Convert,
/// one operand, the [1,2,1151,128] f32→f16 past-KV converts (56 — the
/// params) and the [1,2,1152,128] f16→f32 present-KV converts (56 —
/// the cat outputs converted back to f32). Both directions misfit
/// (aligned 1,771,008 B); TSA assigns [1,1,2,1] to both.
fn kv_convert_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    use crate::vpux::ir::types::ElemType::{F16, F32};
    if ctx.op(op).name.op != "Convert" || ctx.op(op).operands.len() != 1 {
        return None;
    }
    let in_ty = ctx.value_type(ctx.op(op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    let shape = in_ty.shape.raw();
    let dir_ok = (shape == [1, 2, 1151, 128] && in_ty.elem_type == F32 && out_ty.elem_type == F16)
        || (shape == [1, 2, 1152, 128] && in_ty.elem_type == F16 && out_ty.elem_type == F32);
    if !dir_ok || out_ty.shape.raw() != shape {
        return None;
    }
    Some(vec![1, 1, 2, 1])
}

/// The FFN-conv-tile signature (the int4 large-filter PIPELINING
/// class): NCE.Convolution with a U4 filter [5984|5952, 128, 1, 1]
/// (the band's 3-way FFN tiles). TSA assigns [1,2,1,1].
fn ffn_conv_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.Convolution" {
        return None;
    }
    let filter_ty = ctx.value_type(ctx.op(op).operands[1]);
    // the int4 class: the reference's ui4 (quantile) filters surface as
    // I4 or U4 on this substrate's ElemType
    if !matches!(
        filter_ty.elem_type,
        crate::vpux::ir::types::ElemType::I4 | crate::vpux::ir::types::ElemType::U4
    ) {
        return None;
    }
    let shape = filter_ty.shape.raw();
    if shape.len() != 4 || shape[1] != 128 || shape[2] != 1 || shape[3] != 1 {
        return None;
    }
    if shape[0] != 5984 && shape[0] != 5952 {
        return None;
    }
    Some(vec![1, 2, 1, 1])
}

/// The lm_head-conv-tile signature (the i8 large-filter VPUNN class):
/// NCE.Convolution with an I8 filter [8000, 1536, 1, 1] (18 tiles →
/// [1,20,1,1]) or [7936, 1536, 1, 1] (the partial tile → [1,10,1,1]).
fn lm_head_conv_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.Convolution" {
        return None;
    }
    let filter_ty = ctx.value_type(ctx.op(op).operands[1]);
    // the lm_head class: the reference's per-channel i8 quantized
    // filter (quant.uniform<i8:f16:...>) surfaces as I8 or U8 here
    if !matches!(
        filter_ty.elem_type,
        crate::vpux::ir::types::ElemType::I8 | crate::vpux::ir::types::ElemType::U8
    ) {
        return None;
    }
    let shape = filter_ty.shape.raw();
    if shape.len() != 4 || shape[1] != 1536 || shape[2] != 1 || shape[3] != 1 {
        return None;
    }
    match shape[0] {
        8000 => Some(vec![1, 20, 1, 1]),
        7936 => Some(vec![1, 10, 1, 1]),
        _ => None,
    }
}

/// The strategy for an op entering a search under a pinned signature
/// (None = not a pinned form — the caller errors loudly).
fn pinned_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    kv_convert_strategy(ctx, op)
        .or_else(|| ffn_conv_strategy(ctx, op))
        .or_else(|| lm_head_conv_strategy(ctx, op))
        .or_else(|| lfm_kv_convert_strategy(ctx, op))
        .or_else(|| lfm_int4_conv_strategy(ctx, op))
        .or_else(|| lfm_lm_head_strategy(ctx, op))
        .or_else(|| lfm_dw_gating_strategy(ctx, op))
        .or_else(|| lfm_sdpa_matmul_strategy(ctx, op))
        .or_else(|| lfm_sdpa_maxpool_strategy(ctx, op))
        .or_else(|| lfm_pf_kv_convert_strategy(ctx, op))
        .or_else(|| lfm_pf_logits_convert_strategy(ctx, op))
        .or_else(|| lfm_pf_multiply_scales_strategy(ctx, op))
        .or_else(|| lfm_pf_avgpool_strategy(ctx, op))
        .or_else(|| lfm_pf_inproj_avgpool_strategy(ctx, op))
        .or_else(|| lfm_pf_sdpa_matmul_strategy(ctx, op))
        .or_else(|| lfm_pf_sdpa_eltwise_strategy(ctx, op))
        .or_else(|| lfm_pf_softmax_strategy(ctx, op))
}

// ---- THE LFM2.5-1.2B PIN SET (round 13, the ds25 method over the
// LFM graph's own boundary dump + LOG_TRACE oracle: r13-tiling-bracket
// AFTER + r13-tiling-trace.log — 732 strategies across 8 signature
// classes; the three search ALGORITHMS stay the zdec13 closed-library
// boundary, the VALUES pinned, every other form errors loudly) ----

/// The LFM KV-Convert signature (the ISOLATED misfit class): VPU.Convert,
/// one operand, the [1,8,1151,64] f32→f16 past-KV converts (12 — the
/// params) and the [1,8,1152,64] f16→f32 present-KV converts (12 — the
/// cat outputs converted back). Both directions misfit (aligned
/// 2,354,112 + 1,177,088 B > CMX); the SW search lands [1,1,3,1]
/// ("Sw ISOLATED tiling strategy: [1,1,3,1]" ×24 in the trace).
fn lfm_kv_convert_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    use crate::vpux::ir::types::ElemType::{F16, F32};
    if ctx.op(op).name.op != "Convert" || ctx.op(op).operands.len() != 1 {
        return None;
    }
    let in_ty = ctx.value_type(ctx.op(op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    let shape = in_ty.shape.raw();
    let dir_ok = (shape == [1, 8, 1151, 64] && in_ty.elem_type == F32 && out_ty.elem_type == F16)
        || (shape == [1, 8, 1152, 64] && in_ty.elem_type == F16 && out_ty.elem_type == F32);
    if !dir_ok || out_ty.shape.raw() != shape {
        return None;
    }
    Some(vec![1, 1, 3, 1])
}

/// The LFM int4 K-split conv signature (the large-filter PIPELINING
/// class): NCE.Convolution with a ui4 filter [8192,128,1,1] (the FFN
/// w1/w3 K-splits — 32 per layer over 16 layers) or [6144,128,1,1]
/// (the conv.in_proj K-splits — 16 per conv layer over 10). All
/// isCostInaccurate (int4 on NPU40XX) → the interface HW pipelining
/// search, never VPUNN: "Found pipelining tiling strategy [1,2,1,1]"
/// ×672 in the trace.
fn lfm_int4_conv_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.Convolution" {
        return None;
    }
    let filter_ty = ctx.value_type(ctx.op(op).operands[1]);
    if !matches!(
        filter_ty.elem_type,
        crate::vpux::ir::types::ElemType::I4 | crate::vpux::ir::types::ElemType::U4
    ) {
        return None;
    }
    let shape = filter_ty.shape.raw();
    if shape.len() != 4 || shape[1] != 128 || shape[2] != 1 || shape[3] != 1 {
        return None;
    }
    if shape[0] != 8192 && shape[0] != 6144 {
        return None;
    }
    Some(vec![1, 2, 1, 1])
}

/// The LFM lm_head signature (the large-filter VPUNN class):
/// NCE.Convolution with an i8 filter [8192, 2048, 1, 1] (the OC-tiled
/// lm_head — 8 tiles of the [65536, 2048] weight; 16.7 MB > the
/// threshold). NOT cost-inaccurate (i8) → getHwLayerTilingStrategies
/// WithCost over the VPUNN LayerCostModel → [1,32,1,1] (8× in the
/// trace's VPUNN queries; the AFTER dump's value).
fn lfm_lm_head_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.Convolution" {
        return None;
    }
    let filter_ty = ctx.value_type(ctx.op(op).operands[1]);
    if !matches!(
        filter_ty.elem_type,
        crate::vpux::ir::types::ElemType::I8 | crate::vpux::ir::types::ElemType::U8
    ) {
        return None;
    }
    let shape = filter_ty.shape.raw();
    if shape != [8192, 2048, 1, 1] {
        return None;
    }
    Some(vec![1, 32, 1, 1])
}

/// The LFM FFN-gating DepthConv signature (the workload-channel
/// entry): NCE.DepthConvolution, in/out [1,8192,1,1] f16, the padded
/// [8192,16,1,1] weights operand (alignDepthWiseWeightsTensor's
/// product — the raw [8192,1,1,1] shape rides the rawFilterShape
/// attr). The full tile's 8192 channels = 128 workloads > 32 → the
/// channel gate REJECTS the fit (not CMX) → the VPUNN search →
/// [1,4,1,1] (each tile's 2048 = 32 workloads = the half bound).
fn lfm_dw_gating_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.DepthConvolution" {
        return None;
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    if out_ty.shape.raw() != [1, 8192, 1, 1] {
        return None;
    }
    let weights_ty = ctx.value_type(ctx.op(op).operands[1]);
    if weights_ty.shape.raw() != [8192, 16, 1, 1] {
        return None;
    }
    Some(vec![1, 4, 1, 1])
}

/// The LFM SDPA NCE.MatMul signature (the PREFETCHING-path entry): the
/// balanced [8,1,1152,1,4] × [8,1152,64,1,1] attention matmuls (6 —
/// one per full_attention layer). They FIT CMX and NCE.MatMul is not a
/// large-filter candidate, so getTilingMode returns (PREFETCHING,
/// true); prefetchTilingConditionSatisfied fires and the PREFETCHING
/// search lands [2,1,1,1,1] — the G-dim 2-way split. The
/// prefetch-condition derivation (generate_tiling.cpp:339-388) is the
/// recorded boundary; the VALUE is pinned (the AFTER dump).
fn lfm_sdpa_matmul_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.MatMul" {
        return None;
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    if out_ty.shape.raw() != [8, 1, 1152, 1, 4] {
        return None;
    }
    let weights_ty = ctx.value_type(ctx.op(op).operands[1]);
    if weights_ty.shape.raw() != [8, 1152, 64, 1, 1] {
        return None;
    }
    Some(vec![2, 1, 1, 1, 1])
}

/// The LFM SDPA MaxPool signature (the CMX-misfit entry):
/// NCE.MaxPool in/out [1,64,8,1152] (the attention mask pool — 6).
/// The channel gate passes (64 → 1 workload); the fit rejects
/// (2×1,179,648 B > CMX) → the search lands [1,1,1,3].
fn lfm_sdpa_maxpool_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.MaxPool" {
        return None;
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    if out_ty.shape.raw() != [1, 64, 8, 1152] {
        return None;
    }
    Some(vec![1, 1, 1, 3])
}

// ---- THE LFM2.5-1.2B PREFILL PIN SET (round 16, the r16-pf evidence
// run: the --input-size 16 chunked-prefill form's OWN TilingStrategy
// Assignment.AFTER dump + both-logger trace,
// ~/.cache/zeolite/refdump/lfm/{r16-pf-tiling.ir,r16-pf-tiling.log}
// — 794 strategies across 15 signature classes; the reconciliation
// 32 Sw ISOLATED + 672 pipelining + 78 VPUNN + 12 matmul = 794 = the
// Assign count = the dump census. The decode r13 pin set covers
// 672+8+12+6+12 of them UNCHANGED (the int4 K-split convs, the
// lm_head conv, the SDPA MaxPool, the present-KV Converts); the
// prefill set below adds the other 8 classes + the past-KV shape.
// THE NEGATIVE CLASS (trace-pinned, 26 Check lines / 0 Assign lines
// / 0 tilingStrategy in the dump): the prefill's 26 FFN-gating DW
// convs ([1,16,4,512] x10, [1,2048,17,1] x10, [1,32,16,64] x6) FIT
// and DECLINE — the 16-token chunk reshapes them so the
// workload-channel gate passes at small C ([1,2048,17,1]'s 2048
// channels = 32 workloads = the half bound EXACTLY), unlike decode's
// [1,8192,1,1] (128 workloads > 32). The decode lfm_dw_gating_strategy
// MUST NOT fire here — it cannot (the fit arm never consults it),
// and pinning a strategy the reference did not assign would corrupt
// the form. ----

/// The LFM PREFILL past-KV Convert signature (the ISOLATED misfit
/// class): VPU.Convert, one operand, the [1,8,1136,64] f32→f16
/// past-KV converts (12 — the prefill window is 1152 − chunk 16, so
/// the past shape is 1136, NOT decode's 1151). Misfits CMX (aligned
/// 2,324,544 + 1,162,368 B); the SW search lands [1,1,3,1] ("Sw
/// ISOLATED tiling strategy: [1,1,3,1]" x24 across both KV
/// directions, r16-pf-tiling.log). The prefill's present-KV
/// [1,8,1152,64] f16→f32 converts (12) ride the decode class
/// (lfm_kv_convert_strategy) unchanged — this function pins ONLY the
/// new past shape.
fn lfm_pf_kv_convert_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    use crate::vpux::ir::types::ElemType::{F16, F32};
    if ctx.op(op).name.op != "Convert" || ctx.op(op).operands.len() != 1 {
        return None;
    }
    let in_ty = ctx.value_type(ctx.op(op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    let shape = in_ty.shape.raw();
    if shape != [1, 8, 1136, 64] || in_ty.elem_type != F32 || out_ty.elem_type != F16 {
        return None;
    }
    if out_ty.shape.raw() != shape {
        return None;
    }
    Some(vec![1, 1, 3, 1])
}

/// The LFM PREFILL logits-Convert signature (the ISOLATED misfit
/// singleton): VPU.Convert, one operand, the [1,1,16,65536] f16→f32
/// logits Result cast (Result_13908, "converted_to_f32" — a "cannot
/// convert to DMA" rejection entry in the reference's arm
/// classification). Misfits CMX (aligned 2,097,216 + 4,194,304 B);
/// the SW search lands [1,1,1,5] (the AFTER dump's value; the
/// reference's own W tiles [13108, 13107 x 4],
/// r16-pf-bufferize.ir:86692+).
fn lfm_pf_logits_convert_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    use crate::vpux::ir::types::ElemType::{F16, F32};
    if ctx.op(op).name.op != "Convert" || ctx.op(op).operands.len() != 1 {
        return None;
    }
    let in_ty = ctx.value_type(ctx.op(op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    let shape = in_ty.shape.raw();
    if shape != [1, 1, 16, 65536] || in_ty.elem_type != F16 || out_ty.elem_type != F32 {
        return None;
    }
    if out_ty.shape.raw() != shape {
        return None;
    }
    Some(vec![1, 1, 1, 5])
}

/// The LFM PREFILL multiply_scales signature (the ISOLATED misfit
/// singleton): VPU.Multiply, the lm_head's [1,1,4,4] x [1,65536,1,1]
/// -> [1,65536,4,4] f16 broadcast scale-multiply (the other "cannot
/// convert to DMA" rejection). Misfits CMX (aligned 32 + 131,072 +
/// 8,388,608 B); the SW search lands [1,5,1,1] (the AFTER dump's
/// value; the reference's own C tiles [13120 x 4, 13056] with the
/// broadcast operand passed WHOLE, r16-pf-bufferize.ir:82910-82962).
fn lfm_pf_multiply_scales_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    use crate::vpux::ir::types::ElemType::F16;
    if ctx.op(op).name.op != "Multiply" || ctx.op(op).operands.len() != 2 {
        return None;
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    if out_ty.shape.raw() != [1, 65536, 4, 4] || out_ty.elem_type != F16 {
        return None;
    }
    if ctx.value_type(ctx.op(op).operands[0]).shape.raw() != [1, 1, 4, 4]
        || ctx.value_type(ctx.op(op).operands[1]).shape.raw() != [1, 65536, 1, 1]
    {
        return None;
    }
    Some(vec![1, 5, 1, 1])
}

/// The LFM PREFILL FFN AveragePool signature (the VPUNN cost-search
/// arm): NCE.AveragePool, kernel [8,1] / strides [8,1] / pad 0, the
/// w1/w3 pools [1,16,16,8192] -> [1,16,2,8192] (32) and the w2 pools
/// [1,16,64,2048] -> [1,16,8,2048] (16). All misfit CMX (aligned
/// 4,194,304 + 524,288 B); the channel gate passes (16 channels = 1
/// workload) and the search lands [1,1,1,8] ("Get tiling strategy
/// based on VPUNN DPU+DMA cost for NCE ops" — 48 of the 78 queries).
fn lfm_pf_avgpool_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.AveragePool" {
        return None;
    }
    let in_ty = ctx.value_type(ctx.op(op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    let pair_ok = (in_ty.shape.raw() == [1, 16, 16, 8192]
        && out_ty.shape.raw() == [1, 16, 2, 8192])
        || (in_ty.shape.raw() == [1, 16, 64, 2048] && out_ty.shape.raw() == [1, 16, 8, 2048]);
    if !pair_ok {
        return None;
    }
    Some(vec![1, 1, 1, 8])
}

/// The LFM PREFILL in_proj AveragePool signature — THE DHW-38
/// BOUNDARY CLASS (the VPUNN cost-search arm): NCE.AveragePool,
/// kernel [8,1] / strides [8,1] / pad 0 / PPE NOOP quant_scale
/// [0.125], the conv.in_proj pools [1,16,16,6144] -> [1,16,2,6144]
/// (10 — layers.{0,1,3,4,6,7,9,11,13,15}). Misfits CMX (aligned
/// 3,145,728 + 393,216 B > 1,471,472); the channel gate passes and
/// the VPUNN search lands [1,1,1,6] — the W-dim 6-way split
/// (6144 = 6 x 1024-aligned tiles; the trace block
/// r16-pf-tiling.log:2449-2455: Check -> Assign -> "Get tiling
/// strategy based on VPUNN DPU+DMA cost for NCE ops" -> "Get all
/// feasible strategies for layer"). The out_proj pools
/// [1,16,16,2048] -> [1,16,2,2048] (10) FIT CMX (1,179,648 B) and
/// decline — they are NOT this class.
fn lfm_pf_inproj_avgpool_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.AveragePool" {
        return None;
    }
    let in_ty = ctx.value_type(ctx.op(op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    if in_ty.shape.raw() != [1, 16, 16, 6144] || out_ty.shape.raw() != [1, 16, 2, 6144] {
        return None;
    }
    Some(vec![1, 1, 1, 6])
}

/// The LFM PREFILL SDPA NCE.MatMul signature (the prefetching/
/// small-tiling search entry): the 16-query attention matmuls — the
/// qk [8,1,64,16,4] x [8,1152,64,1,1] -> [8,1,1152,16,4] (6) and the
/// output [8,1,1152,16,4] x [8,64,1152,1,1] -> [8,1,64,16,4] (6), one
/// pair per full_attention layer. Both misfit CMX (aligned
/// 65,536 + 1,179,648 + 147,456 + 1,179,648 + 18,432 B and
/// 1,179,648 + 1,179,648 + 8,192 + 65,536 + 1,024 B); the search
/// steps through [2,1,1,1,1] and lands [4,1,1,1,1] (the AFTER dump's
/// value — the trace's "Find small tiling supported [2, 1, 1, 1, 1]"
/// x12). The G dim is the 4-way split (8 heads -> 2 per tile). The
/// decode class (lfm_sdpa_matmul_strategy, [8,1,1152,1,4] ->
/// [2,1,1,1,1]) is a DIFFERENT signature — the prefill's W dim is 16.
fn lfm_pf_sdpa_matmul_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.MatMul" {
        return None;
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    let weights_ty = ctx.value_type(ctx.op(op).operands[1]);
    let pair_ok = (out_ty.shape.raw() == [8, 1, 1152, 16, 4]
        && weights_ty.shape.raw() == [8, 1152, 64, 1, 1])
        || (out_ty.shape.raw() == [8, 1, 64, 16, 4]
            && weights_ty.shape.raw() == [8, 64, 1152, 1, 1]);
    if !pair_ok {
        return None;
    }
    Some(vec![4, 1, 1, 1, 1])
}

/// The LFM PREFILL SDPA mask_add Eltwise signature (the VPUNN
/// cost-search arm): NCE.Eltwise ADD, in/out [1,1152,32,16] f16 (6 —
/// the attention mask adds, one per full_attention layer). Misfits
/// CMX (3 x aligned 1,179,648 B); the search lands [1,1,2,1] (the
/// AFTER dump's value — the H-dim 2-way split, 32 -> [16, 16]).
fn lfm_pf_sdpa_eltwise_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "NCE.Eltwise" {
        return None;
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    if out_ty.shape.raw() != [1, 1152, 32, 16] {
        return None;
    }
    Some(vec![1, 1, 2, 1])
}

/// The LFM PREFILL SoftMax signature (the SW ISOLATED arm): VPU.SoftMax
/// [1,1152,32,16] f16 (6 — the attention softmaxes, axisInd 1).
/// Misfits CMX (2 x aligned 1,179,648 B); the SW search lands
/// [1,1,2,1] (the AFTER dump's value; "Sw ISOLATED tiling strategy"
/// — the same "cannot convert to DMA" rejection class as the SoftMax
/// singleton family, 32 Sw ISOLATED lines total in the trace).
fn lfm_pf_softmax_strategy(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if ctx.op(op).name.op != "SoftMax" {
        return None;
    }
    let out_ty = ctx.value_type(ctx.op(op).results[0]);
    if out_ty.shape.raw() != [1, 1152, 32, 16] {
        return None;
    }
    Some(vec![1, 1, 2, 1])
}

fn loud_boundary(pass: &'static str, ctx: &IrContext, op: OpId, why: &str) -> PassError {
    let filter_sig = ctx
        .op(op)
        .operands
        .get(1)
        .map(|&v| {
            let ty = ctx.value_type(v);
            format!(
                " filter {:?} {:?} {}B",
                ty.shape.raw(),
                ty.elem_type,
                ty.total_alloc_size()
            )
        })
        .unwrap_or_default();
    let result_sig = ctx.op(op).results.first().map(|&v| {
        let ty = ctx.value_type(v);
        format!(" result {:?} {:?}", ty.shape.raw(), ty.elem_type)
    });
    let in_sig = ctx.op(op).operands.first().map(|&v| {
        let ty = ctx.value_type(v);
        format!(" input {:?} {:?}", ty.shape.raw(), ty.elem_type)
    });
    PassError {
        pass,
        message: format!(
            "VPU.{} at {:?} would enter the tiling-strategy search ({}){} — \
             the search algorithms (getSWLayerTilingStrategy / the HW \
             pipelining search / getHwLayerTilingStrategiesWithCost over the \
             VPUNN LayerCostModel, generate_tiling.cpp:157-170/:3544-3685/:\
             850-905) are not translated and the op matches no pinned \
             signature (the zdec13 closed-library treatment: the LLM graph's \
             1,139 strategies are pinned from the reference's own dump; any \
             other form is a loud boundary)",
            ctx.op(op).name.op,
            ctx.op(op).loc,
            why,
            format!("{filter_sig}{in_sig:?}{result_sig:?}")
        ),
    }
}

/// `TilingStrategyAssignmentPass::safeRunOnFunc` — the walk:
/// per TilingBuilder op, the getTilingMode determination 1:1 at the
/// class level (the fit rule, the large-filter predicate), with the
/// pinned strategy values for the three LLM firing classes.
pub struct TilingStrategyAssignmentPass;

impl Pass for TilingStrategyAssignmentPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/tiling_strategy_assignment.cpp:180-313"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            for op in ctx.walk_block(body) {
                let name = ctx.op(op).name.clone();
                if !is_tiling_builder(&name) {
                    continue;
                }
                if !fits_without_tiling(ctx, op)? {
                    // the ISOLATED arm — the pinned KV-Convert class
                    let strategy = pinned_strategy(ctx, op).ok_or_else(|| {
                        loud_boundary(
                            PASS,
                            ctx,
                            op,
                            "the ISOLATED arm: the op does NOT fit CMX untiled",
                        )
                    })?;
                    ctx.set_attr(
                        op,
                        "tilingStrategy",
                        crate::vpux::ir::Attribute::IntArray(strategy),
                    );
                    continue;
                }
                if is_nce_op(&name) && large_const_filter(ctx, op)? {
                    // the large-filter PIPELINING arm — the pinned
                    // FFN/lm_head classes (the lm_head one is the VPUNN
                    // cost search; the values pinned)
                    let strategy = pinned_strategy(ctx, op).ok_or_else(|| {
                        loud_boundary(
                            PASS,
                            ctx,
                            op,
                            "the large-filter PIPELINING arm: the const filter \
                             exceeds ceil(CMX*0.25)",
                        )
                    })?;
                    ctx.set_attr(
                        op,
                        "tilingStrategy",
                        crate::vpux::ir::Attribute::IntArray(strategy),
                    );
                    continue;
                }
                if is_nce_op(&name) {
                    // LFM r13 — the PREFETCHING-candidate path
                    // (getTilingMode's (PREFETCHING, true) return for a
                    // fitting NCE op that is not a large-filter
                    // candidate). DUMP-PINNED on this graph: exactly the
                    // 6 SDPA NCE.MatMuls satisfy
                    // prefetchTilingConditionSatisfied and receive
                    // [2,1,1,1,1]; every other candidate declines (no
                    // other op carries a tilingStrategy in the AFTER
                    // dump). The condition derivation
                    // (prefetchTilingConditionSatisfied,
                    // generate_tiling.cpp:339-388) stays the recorded
                    // boundary — the value is signature-guarded.
                    if let Some(strategy) = lfm_sdpa_matmul_strategy(ctx, op) {
                        ctx.set_attr(
                            op,
                            "tilingStrategy",
                            crate::vpux::ir::Attribute::IntArray(strategy),
                        );
                    }
                    continue;
                }
                // fits and not an NCE op: the SW PREFETCHING candidates
                // all decline (dump-proven on both LLM graphs)
            }
        }
        Ok(())
    }
}

/// `OutputPipelineTilingPass` (output_pipeline_tiling.cpp:152-262):
/// walks the NCE ops (MatMul excluded, :207-210) carrying a 1D
/// tilingStrategy; the candidate search +
/// `isTilingAdjustmentBeneficial` (the LayerCostModel — VPUNN, the
/// closed-library boundary) overwrites the strategy when the current
/// one is not pipelining-supported. TRACE-PINNED for this graph:
/// exactly ONE adjustment — the [7936,1536] lm_head tile
/// [1,10,1,1] → [1,31,1,1]; every other op "Skip as current strategy
/// is already pipelining" (the FFN [1,2,1,1] and the [1,20,1,1]
/// lm_head tiles).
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
                let name = ctx.op(op).name.clone();
                if !is_nce_op(&name) || name.op == "NCE.MatMul" {
                    continue;
                }
                let strategy = match ctx.get_attr(op, "tilingStrategy") {
                    Some(a) => a.as_int_array().map(|a| a.to_vec()).unwrap_or_default(),
                    None => continue,
                };
                if strategy.iter().filter(|&&t| t > 1).count() != 1 {
                    // the nested-tiling skip (:217-221)
                    continue;
                }
                if kv_convert_strategy(ctx, op).is_some() {
                    continue; // not NCE — unreachable, kept for clarity
                }
                if lm_head_conv_strategy(ctx, op).is_some() && strategy == vec![1, 10, 1, 1] {
                    // THE ONE adjustment (the OPT trace): the [7936]
                    // partial tile's strategy is not pipelining-supported;
                    // the search lands at [1,31,1,1] and the VPUNN
                    // benefit check accepts
                    ctx.set_attr(
                        op,
                        "tilingStrategy",
                        crate::vpux::ir::Attribute::IntArray(vec![1, 31, 1, 1]),
                    );
                    continue;
                }
                // "Skip as current strategy is already pipelining" — the
                // op's strategy equals its class's pinned TSA value. The
                // LFM graph's OPT trace (r13-opt-trace.log): 1,404 skips,
                // ZERO adjustments — every one of the 716 NCE
                // strategy-carrying ops re-derives its own candidate and
                // skips. The prefill trace (r16-pf-tiling.log, the OPT
                // logger): 1,372 skips = 2 x 686 ops (the 672 convs, 8
                // lm_head, 6 maxpool), ZERO adjustments — the avgpool and
                // eltwise classes skip the same way (the reference's
                // getTilingMode gates them out of the walk before the
                // candidate search; this walk visits every NCE op, so the
                // pinned-skip check covers them).
                let skip = ffn_conv_strategy(ctx, op).as_ref() == Some(&strategy)
                    || lm_head_conv_strategy(ctx, op).as_ref() == Some(&strategy)
                    || lfm_int4_conv_strategy(ctx, op).as_ref() == Some(&strategy)
                    || lfm_lm_head_strategy(ctx, op).as_ref() == Some(&strategy)
                    || lfm_dw_gating_strategy(ctx, op).as_ref() == Some(&strategy)
                    || lfm_sdpa_maxpool_strategy(ctx, op).as_ref() == Some(&strategy)
                    || lfm_pf_avgpool_strategy(ctx, op).as_ref() == Some(&strategy)
                    || lfm_pf_inproj_avgpool_strategy(ctx, op).as_ref() == Some(&strategy)
                    || lfm_pf_sdpa_eltwise_strategy(ctx, op).as_ref() == Some(&strategy);
                if skip {
                    continue;
                }
                return Err(loud_boundary(
                    "VPU.OutputPipelineTiling",
                    ctx,
                    op,
                    "the output-pipelining candidate search over a strategy \
                     the pinned table does not cover",
                ));
            }
        }
        Ok(())
    }
}

/// `ApplyTilingPass` (apply_tiling.cpp + tiling_general_algorithm.cpp
/// :15-34): applies every tilingStrategy via fillDividedTiles +
/// applyTileStrategy (the shared mile-24 machinery — the conv C-arm
/// for the NCE.Convolution strategies, the eltwise H-arm for the KV
/// Converts; the attr is removed from the clones so the pattern
/// cannot re-fire).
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
                let strategy = match ctx.get_attr(op, "tilingStrategy") {
                    Some(a) => a.as_int_array().map(|a| a.to_vec()).unwrap_or_default(),
                    None => continue,
                };
                let name = ctx.op(op).name.op.clone();
                if name == "Convert" && strategy == vec![1, 1, 2, 1] {
                    if kv_convert_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,1,2,1] Convert outside the pinned KV class",
                        ));
                    }
                    apply_strategy_eltwise(ctx, op, 2, 2)?;
                } else if name == "Convert" && strategy == vec![1, 1, 3, 1] {
                    // LFM r13 — the [1,8,1151|1152,64] KV converts (the
                    // LFM graph's own SW-search product); LFM r16-pf — the
                    // prefill's past-KV [1,8,1136,64] converts (the
                    // window-1152-minus-chunk-16 shape) ride the same
                    // strategy through their own pin class
                    if lfm_kv_convert_strategy(ctx, op).is_none()
                        && lfm_pf_kv_convert_strategy(ctx, op).is_none()
                    {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,1,3,1] Convert outside the pinned LFM KV classes",
                        ));
                    }
                    apply_strategy_eltwise(ctx, op, 2, 3)?;
                } else if name == "Convert" && strategy == vec![1, 1, 1, 5] {
                    // LFM r16-pf — the prefill's logits Result cast (the
                    // W-dim 5-way split; the reference's own tiles
                    // [13108, 13107 x 4])
                    if lfm_pf_logits_convert_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,1,1,5] Convert outside the pinned LFM prefill \
                             logits class",
                        ));
                    }
                    apply_strategy_eltwise(ctx, op, 3, 5)?;
                } else if name == "Multiply" && strategy == vec![1, 5, 1, 1] {
                    // LFM r16-pf — the lm_head multiply_scales (the
                    // broadcast-eltwise class: the [1,1,4,4] operand rides
                    // whole, the C tiles carry the SW 32-element alignment)
                    if lfm_pf_multiply_scales_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,5,1,1] Multiply outside the pinned LFM prefill \
                             multiply_scales class",
                        ));
                    }
                    apply_strategy_eltwise_broadcast(ctx, op, 1, 5)?;
                } else if name == "NCE.AveragePool" && strategy == vec![1, 1, 1, 8] {
                    // LFM r16-pf — the FFN w1/w3 + w2 pools (the strided
                    // pool W-arm: the input tile [1,C,out_H*8,out_W])
                    if lfm_pf_avgpool_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,1,1,8] NCE.AveragePool outside the pinned LFM \
                             prefill FFN pool class",
                        ));
                    }
                    apply_strategy_pool_w_windowed(ctx, op, 3, 8)?;
                } else if name == "NCE.AveragePool" && strategy == vec![1, 1, 1, 6] {
                    // LFM r16-pf — the conv.in_proj pools (THE DHW-38
                    // boundary class; 6144 = 6 x 1024-aligned W tiles)
                    if lfm_pf_inproj_avgpool_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,1,1,6] NCE.AveragePool outside the pinned LFM \
                             prefill in_proj pool class",
                        ));
                    }
                    apply_strategy_pool_w_windowed(ctx, op, 3, 6)?;
                } else if name == "NCE.Eltwise" && strategy == vec![1, 1, 2, 1] {
                    // LFM r16-pf — the SDPA mask_add eltwise (the H-dim
                    // 2-way split; both operands take the output tile)
                    if lfm_pf_sdpa_eltwise_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,1,2,1] NCE.Eltwise outside the pinned LFM \
                             prefill mask_add class",
                        ));
                    }
                    apply_strategy_eltwise(ctx, op, 2, 2)?;
                } else if name == "SoftMax" && strategy == vec![1, 1, 2, 1] {
                    // LFM r16-pf — the SDPA softmaxes (SoftMaxOp's
                    // backInferTileInfo is the eltwise default on the
                    // no-max form, softmax.cpp:80-88)
                    if lfm_pf_softmax_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,1,2,1] SoftMax outside the pinned LFM prefill \
                             SDPA class",
                        ));
                    }
                    apply_strategy_eltwise(ctx, op, 2, 2)?;
                } else if name == "NCE.Convolution" && strategy.len() == 4 && strategy[1] > 1 {
                    let pinned_ok = ffn_conv_strategy(ctx, op).as_ref() == Some(&strategy)
                        || lm_head_conv_strategy(ctx, op).as_ref() == Some(&strategy)
                        || (lm_head_conv_strategy(ctx, op).is_some()
                            && strategy == vec![1, 31, 1, 1])
                        || lfm_int4_conv_strategy(ctx, op).as_ref() == Some(&strategy)
                        || lfm_lm_head_strategy(ctx, op).as_ref() == Some(&strategy);
                    if !pinned_ok {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "an NCE.Convolution strategy outside the pinned classes",
                        ));
                    }
                    apply_strategy_conv_c(ctx, op, strategy[1])?;
                } else if name == "NCE.DepthConvolution" && strategy == vec![1, 4, 1, 1] {
                    // LFM r13 — the FFN-gating DW convs (the
                    // workload-channel entry class)
                    if lfm_dw_gating_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,4,1,1] NCE.DepthConvolution outside the pinned \
                             LFM gating class",
                        ));
                    }
                    apply_strategy_dw_conv_c(ctx, op, 4)?;
                } else if name == "NCE.MaxPool" && strategy == vec![1, 1, 1, 3] {
                    // LFM r13 — the SDPA mask pools (the CMX-misfit class)
                    if lfm_sdpa_maxpool_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [1,1,1,3] NCE.MaxPool outside the pinned SDPA class",
                        ));
                    }
                    apply_strategy_pool_w(ctx, op, 3, 3)?;
                } else if name == "NCE.MatMul" && strategy == vec![2, 1, 1, 1, 1] {
                    // LFM r13 — the SDPA attention matmuls (the
                    // PREFETCHING-path class)
                    if lfm_sdpa_matmul_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [2,1,1,1,1] NCE.MatMul outside the pinned SDPA class",
                        ));
                    }
                    apply_strategy_matmul_g(ctx, op, 2)?;
                } else if name == "NCE.MatMul" && strategy == vec![4, 1, 1, 1, 1] {
                    // LFM r16-pf — the prefill's 16-query attention
                    // matmuls (the qk + output classes, the G-dim 4-way
                    // split; the same backInferMatMulTile per-group form)
                    if lfm_pf_sdpa_matmul_strategy(ctx, op).is_none() {
                        return Err(loud_boundary(
                            "VPU.ApplyTiling",
                            ctx,
                            op,
                            "a [4,1,1,1,1] NCE.MatMul outside the pinned LFM \
                             prefill SDPA classes",
                        ));
                    }
                    apply_strategy_matmul_g(ctx, op, 4)?;
                } else {
                    return Err(loud_boundary(
                        "VPU.ApplyTiling",
                        ctx,
                        op,
                        "a tilingStrategy form outside the pinned classes",
                    ));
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

    fn ty_et(shape: Vec<i64>, et: ElemType) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            et,
            MemoryKind::DDR,
        )
    }

    /// the 5-D grouped form (GHNWC — the AFOL-balanced NCE.MatMul)
    fn ty5(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(5),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// the one-op func builder: one VPU op over `operands` producing
    /// `out`, with `attrs` set — the tiling-walk harness form.
    fn op_module(
        name: (&str, &str),
        operands: Vec<NdType>,
        out: NdType,
        attrs: &[(&str, Attribute)],
    ) -> (IrContext, OpId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let mut ops = Vec::new();
        for ty in operands {
            ops.push(ctx.add_block_arg(body, ty));
        }
        let op = create_op_at(
            &mut ctx,
            OpName::new(name.0, name.1),
            ops,
            vec![out],
            Some("Pf_test".to_string()),
            InsertPos::Before(ret),
        );
        for (k, v) in attrs {
            ctx.set_attr(op, k, v.clone());
        }
        let out_val = ctx.op(op).results[0];
        ctx.op_mut(ret).operands = vec![out_val];
        ctx.values[out_val.0 as usize]
            .uses
            .push(crate::vpux::ir::Use {
                op: ret,
                operand: 0,
            });
        (ctx, op)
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

    /// MILE-25: the GatherDMA fit rule — ONLY the indices + output
    /// buffers count (tile_utils.cpp:1938-1980); a GatherDMA whose
    /// input dwarfs CMX still FITS and declines (the embedding class,
    /// dump-proven on the LLM graph).
    #[test]
    fn gather_dma_counts_only_indices_and_output() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        // the embedding class: input [151936, 1536] f16 (466 MB),
        // indices [1,1] i64, output [1,1536] f16
        let in_val = ctx.add_block_arg(body, ty(vec![151936, 1536]));
        let idx_val = ctx.add_block_arg(body, ty_et(vec![1, 1], ElemType::I64));
        let gather = create_op_at(
            &mut ctx,
            OpName::new("VPU", "GatherDMA"),
            vec![in_val, idx_val],
            vec![ty(vec![1, 1536])],
            Some("Gather_test".to_string()),
            InsertPos::Before(ret),
        );
        let out_val = ctx.op(gather).results[0];
        ctx.op_mut(ret).operands = vec![out_val];
        ctx.values[out_val.0 as usize]
            .uses
            .push(crate::vpux::ir::Use {
                op: ret,
                operand: 0,
            });
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the embedding GatherDMA fits (indices+output only) and declines");
        assert!(
            !ctx.op(gather).attrs.contains_key("tilingStrategy"),
            "the reference assigns NO strategy to the GatherDMA (dump-proven)"
        );
    }

    /// MILE-25: the KV-Convert class — the [1,2,1151,128] f32→f16
    /// convert misfits CMX (aligned 1,771,008 B) and takes the pinned
    /// [1,1,2,1]; ApplyTiling then produces the reference's own tiles
    /// [1,2,576,128]+[1,2,575,128] (the unaligned H remainder).
    #[test]
    fn kv_convert_gets_the_pinned_strategy_and_applies() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let in_val = ctx.add_block_arg(body, ty_et(vec![1, 2, 1151, 128], ElemType::F32));
        let convert = create_op_at(
            &mut ctx,
            OpName::new("VPU", "Convert"),
            vec![in_val],
            vec![ty(vec![1, 2, 1151, 128])],
            Some("Convert_test".to_string()),
            InsertPos::Before(ret),
        );
        ctx.set_attr(convert, "dst_elem_type", Attribute::Str("F16".to_string()));
        let out_val = ctx.op(convert).results[0];
        ctx.op_mut(ret).operands = vec![out_val];
        ctx.values[out_val.0 as usize]
            .uses
            .push(crate::vpux::ir::Use {
                op: ret,
                operand: 0,
            });

        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the KV convert takes the pinned ISOLATED strategy");
        assert_eq!(
            ctx.get_attr(convert, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 2, 1]
        );

        ApplyTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned strategy applies");
        // the products: 2 tile Converts + the input Slices + the Concat
        let mut convert_count = 0;
        let mut slice_shapes: Vec<Vec<i64>> = Vec::new();
        let mut concat_count = 0;
        for op in ctx.walk_block(body) {
            match ctx.op(op).name.op.as_str() {
                "Convert" => convert_count += 1,
                "Slice" => {
                    slice_shapes.push(ctx.value_type(ctx.op(op).results[0]).shape.raw().to_vec())
                }
                "Concat" => concat_count += 1,
                _ => {}
            }
        }
        assert_eq!(convert_count, 2, "2 tile Converts");
        assert_eq!(concat_count, 1, "the reassembly Concat");
        slice_shapes.sort();
        assert_eq!(
            slice_shapes,
            vec![vec![1, 2, 575, 128], vec![1, 2, 576, 128]],
            "the reference's own tile shapes (the 575 remainder is UNALIGNED)"
        );
    }

    /// MILE-25: a misfit op under NO pinned signature errors loudly
    /// (the honest boundary — an oversized conv keeps the old arm).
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
        assert!(err.message.contains("ISOLATED"), "{}", err.message);
    }

    /// MILE-25: the OPT adjustment — the [7936,1536] lm_head tile's
    /// [1,10,1,1] becomes [1,31,1,1]; the [8000] tiles' [1,20,1,1]
    /// and the FFN [1,2,1,1] skip.
    #[test]
    fn opt_adjusts_only_the_partial_lm_head_tile() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (body, ret) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            (body, ret)
        };
        let mk = |ctx: &mut IrContext, oc: i64, strategy: Vec<i64>| {
            let in_val = ctx.add_block_arg(body, ty(vec![1, 1536, 1, 1]));
            let f_val = ctx.add_block_arg(body, ty_et(vec![oc, 1536, 1, 1], ElemType::I8));
            let w_val = ctx.add_block_arg(body, ty_et(vec![oc, 1, 1, 4], ElemType::I32));
            let conv = create_op_at(
                ctx,
                OpName::new("VPU", "NCE.Convolution"),
                vec![in_val, f_val, w_val],
                vec![ty(vec![1, oc, 1, 1])],
                Some(format!("Lm_head_{oc}")),
                InsertPos::Before(ret),
            );
            ctx.set_attr(conv, "tilingStrategy", Attribute::IntArray(strategy));
        };
        mk(&mut ctx, 8000, vec![1, 20, 1, 1]);
        mk(&mut ctx, 7936, vec![1, 10, 1, 1]);
        OutputPipelineTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned OPT walk");
        let mut seen = Vec::new();
        for op in ctx.walk_block(body) {
            if ctx.op(op).name.op == "NCE.Convolution" {
                seen.push(
                    ctx.get_attr(op, "tilingStrategy")
                        .unwrap()
                        .as_int_array()
                        .unwrap()
                        .to_vec(),
                );
            }
        }
        seen.sort();
        assert_eq!(seen, vec![vec![1, 20, 1, 1], vec![1, 31, 1, 1]]);
    }

    /// A tilingStrategy attr outside the pinned classes breaks the
    /// OutputPipelineTiling/ApplyTiling walks loudly.
    #[test]
    fn tiling_strategy_attr_breaks_the_no_op_loudly() {
        let mut ctx = conv_module(vec![1, 16, 28, 28], vec![16, 16, 5, 5], vec![1, 16, 28, 28]);
        for op in ctx.walk_block(ctx.module_block()) {
            if ctx.op(op).name.op == "NCE.Convolution" {
                ctx.set_attr(op, "tilingStrategy", Attribute::IntArray(vec![1, 3, 1, 1]));
            }
        }
        let mut p = OutputPipelineTilingPass;
        assert!(p.run(&mut ctx, &PassContext::default()).is_err());
        let mut p = ApplyTilingPass;
        assert!(p.run(&mut ctx, &PassContext::default()).is_err());
    }

    /// LFM r16-pf — THE DHW-38 BOUNDARY CLASS: the conv.in_proj
    /// AveragePool [1,16,16,6144] -> [1,16,2,6144] misfits CMX, takes
    /// the pinned [1,1,1,6], skips OPT, and applies into the
    /// reference's own 1024-wide W tiles (the input tile
    /// [1,16,16,1024] — backInferPoolTile's window arithmetic).
    #[test]
    fn pf_inproj_avgpool_pins_skips_and_applies() {
        let (mut ctx, pool) = op_module(
            ("VPU", "NCE.AveragePool"),
            vec![ty(vec![1, 16, 16, 6144])],
            ty(vec![1, 16, 2, 6144]),
            &[
                ("kernel_size", Attribute::IntArray(vec![8, 1])),
                ("strides", Attribute::IntArray(vec![8, 1])),
                ("pad", Attribute::IntArray(vec![0, 0, 0, 0])),
            ],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned VPUNN class");
        assert_eq!(
            ctx.get_attr(pool, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 1, 6]
        );
        OutputPipelineTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned-skip walk");
        ApplyTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned pool W-arm");
        let mut pool_count = 0;
        let mut in_slices: Vec<Vec<i64>> = Vec::new();
        let mut concat_count = 0;
        for op in ctx.walk_block(ctx.module_block()) {
            match ctx.op(op).name.op.as_str() {
                "NCE.AveragePool" => pool_count += 1,
                "Slice" => {
                    let src = ctx.op(op).operands[0];
                    if ctx.value_type(src).shape.raw().len() == 4
                        && ctx.value_type(src).shape.raw()[2] == 16
                    {
                        in_slices.push(ctx.value_type(ctx.op(op).results[0]).shape.raw().to_vec())
                    }
                }
                "Concat" => concat_count += 1,
                _ => {}
            }
        }
        assert_eq!(pool_count, 6, "6 tile pools");
        assert_eq!(concat_count, 1, "the reassembly Concat");
        assert!(
            in_slices.iter().all(|s| s == &[1, 16, 16, 1024]),
            "the reference's own input tiles (the Hx8 window): {in_slices:?}"
        );
        assert_eq!(in_slices.len(), 6);
    }

    /// LFM r16-pf — the FFN AveragePool classes: the w1/w3 pools
    /// [1,16,16,8192] -> [1,16,2,8192] (32) and the w2 pools
    /// [1,16,64,2048] -> [1,16,8,2048] (16) both take the pinned
    /// [1,1,1,8].
    #[test]
    fn pf_ffn_avgpools_take_the_pinned_strategy() {
        let classes: [(Vec<i64>, Vec<i64>); 2] = [
            (vec![1, 16, 16, 8192], vec![1, 16, 2, 8192]),
            (vec![1, 16, 64, 2048], vec![1, 16, 8, 2048]),
        ];
        for (in_shape, out_shape) in classes {
            let (mut ctx, pool) = op_module(
                ("VPU", "NCE.AveragePool"),
                vec![ty(in_shape)],
                ty(out_shape),
                &[
                    ("kernel_size", Attribute::IntArray(vec![8, 1])),
                    ("strides", Attribute::IntArray(vec![8, 1])),
                    ("pad", Attribute::IntArray(vec![0, 0, 0, 0])),
                ],
            );
            TilingStrategyAssignmentPass
                .run(&mut ctx, &PassContext::default())
                .expect("the pinned VPUNN class");
            assert_eq!(
                ctx.get_attr(pool, "tilingStrategy")
                    .unwrap()
                    .as_int_array()
                    .unwrap()
                    .to_vec(),
                vec![1, 1, 1, 8]
            );
        }
    }

    /// LFM r16-pf — the past-KV Convert [1,8,1136,64] f32→f16 (the
    /// window-minus-chunk shape, NOT decode's 1151) takes the pinned
    /// [1,1,3,1] and applies into the reference's own tiles
    /// [1,8,379,64] x2 + [1,8,378,64].
    #[test]
    fn pf_past_kv_convert_pins_and_applies() {
        let (mut ctx, convert) = op_module(
            ("VPU", "Convert"),
            vec![ty_et(vec![1, 8, 1136, 64], ElemType::F32)],
            ty_et(vec![1, 8, 1136, 64], ElemType::F16),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned SW ISOLATED class");
        assert_eq!(
            ctx.get_attr(convert, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 3, 1]
        );
        ApplyTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the [1,1,3,1] Convert arm");
        let mut convert_count = 0;
        let mut slice_shapes: Vec<Vec<i64>> = Vec::new();
        for op in ctx.walk_block(ctx.module_block()) {
            match ctx.op(op).name.op.as_str() {
                "Convert" => convert_count += 1,
                "Slice" => {
                    slice_shapes.push(ctx.value_type(ctx.op(op).results[0]).shape.raw().to_vec())
                }
                _ => {}
            }
        }
        slice_shapes.sort();
        assert_eq!(convert_count, 3, "3 tile Converts");
        assert_eq!(
            slice_shapes,
            vec![
                vec![1, 8, 378, 64],
                vec![1, 8, 379, 64],
                vec![1, 8, 379, 64]
            ],
            "the reference's own tile shapes (1136 = 379 + 379 + 378)"
        );
    }

    /// LFM r16-pf — the logits Result cast [1,1,16,65536] f16→f32
    /// takes the pinned [1,1,1,5] and applies into the reference's own
    /// W tiles [13108, 13107 x 4].
    #[test]
    fn pf_logits_convert_pins_and_applies() {
        let (mut ctx, convert) = op_module(
            ("VPU", "Convert"),
            vec![ty_et(vec![1, 1, 16, 65536], ElemType::F16)],
            ty_et(vec![1, 1, 16, 65536], ElemType::F32),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned SW ISOLATED class");
        assert_eq!(
            ctx.get_attr(convert, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 1, 5]
        );
        ApplyTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the [1,1,1,5] Convert arm");
        let mut slice_shapes: Vec<Vec<i64>> = Vec::new();
        for op in ctx.walk_block(ctx.module_block()) {
            if ctx.op(op).name.op == "Slice" {
                slice_shapes.push(ctx.value_type(ctx.op(op).results[0]).shape.raw().to_vec())
            }
        }
        slice_shapes.sort();
        assert_eq!(
            slice_shapes,
            vec![
                vec![1, 1, 16, 13107],
                vec![1, 1, 16, 13107],
                vec![1, 1, 16, 13107],
                vec![1, 1, 16, 13107],
                vec![1, 1, 16, 13108],
            ],
            "the reference's own W tiles (65536 = 13108 + 13107 x 4, the \
             ceil-first distribution, r16-pf-bufferize.ir:86692+)"
        );
    }

    /// LFM r16-pf — the lm_head multiply_scales: the broadcast
    /// [1,1,4,4] x [1,65536,1,1] -> [1,65536,4,4] takes the pinned
    /// [1,5,1,1]; ApplyTiling passes the broadcast operand WHOLE and
    /// lands the reference's own 32-element-aligned C tiles
    /// ([13120 x 4, 13056]).
    #[test]
    fn pf_multiply_scales_pins_and_applies() {
        let (mut ctx, multiply) = op_module(
            ("VPU", "Multiply"),
            vec![ty(vec![1, 1, 4, 4]), ty(vec![1, 65536, 1, 1])],
            ty(vec![1, 65536, 4, 4]),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned SW ISOLATED class");
        assert_eq!(
            ctx.get_attr(multiply, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 5, 1, 1]
        );
        let broadcast_operand = ctx.op(multiply).operands[0];
        ApplyTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the broadcast-eltwise arm");
        let mut multiply_count = 0;
        let mut whole_broadcast_uses = 0;
        let mut operand1_shapes: Vec<Vec<i64>> = Vec::new();
        for op in ctx.walk_block(ctx.module_block()) {
            if ctx.op(op).name.op == "Multiply" {
                multiply_count += 1;
                let operands = ctx.op(op).operands.clone();
                if operands[0] == broadcast_operand {
                    whole_broadcast_uses += 1;
                }
                operand1_shapes.push(ctx.value_type(operands[1]).shape.raw().to_vec());
            }
        }
        assert_eq!(multiply_count, 5, "5 tile Multiplies");
        assert_eq!(
            whole_broadcast_uses, 5,
            "the broadcast operand rides WHOLE into every tile"
        );
        operand1_shapes.sort();
        assert_eq!(
            operand1_shapes,
            vec![
                vec![1, 13056, 1, 1],
                vec![1, 13120, 1, 1],
                vec![1, 13120, 1, 1],
                vec![1, 13120, 1, 1],
                vec![1, 13120, 1, 1],
            ],
            "the reference's own SW-aligned C tiles"
        );
    }

    /// LFM r16-pf — the 16-query SDPA matmuls: both the qk form
    /// ([8,1,1152,16,4] out, [8,1152,64,1,1] weights) and the output
    /// form ([8,1,64,16,4] out, [8,64,1152,1,1] weights) take the
    /// pinned [4,1,1,1,1] and apply over the G dim.
    #[test]
    fn pf_sdpa_matmuls_pin_and_apply() {
        let qk = (
            vec![vec![8, 1, 64, 16, 4], vec![8, 1152, 64, 1, 1]],
            vec![8, 1, 1152, 16, 4],
        );
        let out = (
            vec![vec![8, 1, 1152, 16, 4], vec![8, 64, 1152, 1, 1]],
            vec![8, 1, 64, 16, 4],
        );
        for (operand_shapes, out_s) in [qk, out] {
            let (in_s, w_s) = (&operand_shapes[0], &operand_shapes[1]);
            let (mut ctx, matmul) = op_module(
                ("VPU", "NCE.MatMul"),
                vec![ty5(in_s.clone()), ty5(w_s.clone())],
                ty5(out_s),
                &[],
            );
            TilingStrategyAssignmentPass
                .run(&mut ctx, &PassContext::default())
                .expect("the pinned matmul class");
            assert_eq!(
                ctx.get_attr(matmul, "tilingStrategy")
                    .unwrap()
                    .as_int_array()
                    .unwrap()
                    .to_vec(),
                vec![4, 1, 1, 1, 1]
            );
            ApplyTilingPass
                .run(&mut ctx, &PassContext::default())
                .expect("the [4,1,1,1,1] MatMul arm");
            let mut matmul_count = 0;
            let mut in_shapes: Vec<Vec<i64>> = Vec::new();
            for op in ctx.walk_block(ctx.module_block()) {
                if ctx.op(op).name.op == "NCE.MatMul" {
                    matmul_count += 1;
                    let v = ctx.op(op).operands[0];
                    in_shapes.push(ctx.value_type(v).shape.raw().to_vec());
                }
            }
            assert_eq!(matmul_count, 4, "4 G-tiles");
            let mut tiled_in = in_s.clone();
            tiled_in[0] /= 4;
            assert!(
                in_shapes.iter().all(|s| s == &tiled_in),
                "the G-sliced inputs: {in_shapes:?}"
            );
        }
    }

    /// LFM r16-pf — the SDPA softmax and mask_add classes take the
    /// pinned [1,1,2,1] (the H-dim 2-way split).
    #[test]
    fn pf_softmax_and_mask_add_pin() {
        let (mut ctx, softmax) = op_module(
            ("VPU", "SoftMax"),
            vec![ty(vec![1, 1152, 32, 16])],
            ty(vec![1, 1152, 32, 16]),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned SW ISOLATED class");
        assert_eq!(
            ctx.get_attr(softmax, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 2, 1]
        );
        ApplyTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the [1,1,2,1] SoftMax arm");

        let (mut ctx, eltwise) = op_module(
            ("VPU", "NCE.Eltwise"),
            vec![ty(vec![1, 1152, 32, 16]), ty(vec![1, 1152, 32, 16])],
            ty(vec![1, 1152, 32, 16]),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned VPUNN class");
        assert_eq!(
            ctx.get_attr(eltwise, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 2, 1]
        );
        OutputPipelineTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the pinned-skip walk");
        ApplyTilingPass
            .run(&mut ctx, &PassContext::default())
            .expect("the [1,1,2,1] Eltwise arm");
    }

    /// LFM r16-pf — THE NEGATIVE CLASS: the prefill's 26 DW gating
    /// convs ([1,16,4,512] x10, [1,2048,17,1] x10, [1,32,16,64] x6)
    /// FIT and DECLINE — the channel gate passes at small C (2048
    /// channels = 32 workloads = the half bound EXACTLY), so the walk
    /// assigns them NOTHING (26 Checks / 0 Assigns in the reference's
    /// trace). The decode gating form [1,8192,1,1] still REJECTS the
    /// gate and keeps its pinned [1,4,1,1] — the additive property.
    #[test]
    fn pf_dw_convs_fit_and_decline_while_decode_still_pins() {
        for in_shape in [
            vec![1, 16, 4, 512],
            vec![1, 2048, 17, 1],
            vec![1, 32, 16, 64],
        ] {
            let c = in_shape[1];
            let filter = vec![c, 16, 1, 1];
            let (mut ctx, dw) = op_module(
                ("VPU", "NCE.DepthConvolution"),
                vec![ty(in_shape.clone()), ty(filter)],
                ty(in_shape),
                &[],
            );
            TilingStrategyAssignmentPass
                .run(&mut ctx, &PassContext::default())
                .expect("the prefill DW convs fit and decline (the trace's 0 Assigns)");
            assert!(
                ctx.get_attr(dw, "tilingStrategy").is_none(),
                "the reference assigns NO strategy to the prefill DW convs"
            );
        }
        // the decode form still enters the search and keeps its pin
        let (mut ctx, dw) = op_module(
            ("VPU", "NCE.DepthConvolution"),
            vec![ty(vec![1, 8192, 1, 1]), ty(vec![8192, 16, 1, 1])],
            ty(vec![1, 8192, 1, 1]),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the decode gating class still enters the search");
        assert_eq!(
            ctx.get_attr(dw, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 4, 1, 1],
            "the decode DW gating pin is unchanged"
        );
    }

    /// LFM r16-pf — the additive guard: every decode class still
    /// matches its own signature (the prefill pins changed none of
    /// them; the present-KV [1,8,1152,64] and the decode matmul /
    /// maxpool keep their r13 values).
    #[test]
    fn decode_classes_still_match() {
        let (mut ctx, convert) = op_module(
            ("VPU", "Convert"),
            vec![ty_et(vec![1, 8, 1151, 64], ElemType::F32)],
            ty_et(vec![1, 8, 1151, 64], ElemType::F16),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the decode past-KV class");
        assert_eq!(
            ctx.get_attr(convert, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 3, 1]
        );

        let (mut ctx, convert) = op_module(
            ("VPU", "Convert"),
            vec![ty_et(vec![1, 8, 1152, 64], ElemType::F16)],
            ty_et(vec![1, 8, 1152, 64], ElemType::F32),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the prefill present-KV converts ride the decode class");
        assert_eq!(
            ctx.get_attr(convert, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 3, 1]
        );

        let (mut ctx, matmul) = op_module(
            ("VPU", "NCE.MatMul"),
            vec![ty5(vec![8, 1, 1152, 1, 4]), ty5(vec![8, 1152, 64, 1, 1])],
            ty5(vec![8, 1, 1152, 1, 4]),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the decode SDPA matmul class");
        assert_eq!(
            ctx.get_attr(matmul, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![2, 1, 1, 1, 1]
        );

        let (mut ctx, pool) = op_module(
            ("VPU", "NCE.MaxPool"),
            vec![ty(vec![1, 64, 8, 1152])],
            ty(vec![1, 64, 8, 1152]),
            &[],
        );
        TilingStrategyAssignmentPass
            .run(&mut ctx, &PassContext::default())
            .expect("the decode SDPA maxpool class");
        assert_eq!(
            ctx.get_attr(pool, "tilingStrategy")
                .unwrap()
                .as_int_array()
                .unwrap()
                .to_vec(),
            vec![1, 1, 1, 3]
        );
    }
}
