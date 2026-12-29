//! vpux-wave6-oracle — the reference-dump oracle (the recorded wave-4/5
//! follow-up): a mode that prints the PER-OP-CLASS INVENTORY at each
//! pinned pipeline position, diffable against a saved characterization.
//!
//! The wave-4 gate pinned several AR-form compositions by total +
//! created-op-loc itemization (the s4d +96, the :261 AR sweep) — this
//! oracle pins the FULL chain end-to-end for all five corpus entries:
//! every stage x every op class x every count, one line per (entry,
//! stage), so any drift in any pinned number surfaces as a diff against
//! `tests/data/vpux-wave6-oracle.txt`.
//!
//! Regeneration: `REGENERATE_ORACLE=1 cargo test --test
//! vpux_wave6_oracle` (the characterization is committed; CI compares).
//!
//! The true reference-side cross-check (a local npu_compiler build with
//! `IE_NPU_IR_PRINTING_FILTER` dumping the same per-position
//! inventories) remains the recorded follow-up — this oracle is the
//! substrate side of that contract: the numbers to diff against.

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::IrContext;
use zeolite::vpux::passes::adjust_layouts::AdjustLayoutsPass;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::convert_gqa_to_attention_dma::ConvertGQAToAttentionDMAPass;
use zeolite::vpux::passes::convert_nce_ops_to_4d::ConvertNceOpsTo4DPass;
use zeolite::vpux::passes::convert_precision_to_fp::ConvertPrecisionToFPPass;
use zeolite::vpux::passes::convert_shape_to_4d::ConvertShapeTo4DPass;
use zeolite::vpux::passes::ie::{
    ConvertMatMulToConvPass, ConvertVariadicSplitToStridedSlicePass, ReshapeMatMulInputsPass,
    SwishFusionPass,
};
use zeolite::vpux::passes::transpose_to_permute_cast::TransposeToPermuteCastPass;
use zeolite::vpux::passes::{Pass, PassContext, PassError};

fn corpus_dir() -> PathBuf {
    // Repo-first (tests/corpus — the five small pinned fixtures,
    // committed so the default-suite gates are hermetic and
    // CI-runnable; the first CI runs failed or vacuously skipped on
    // the corpus-absent runner — org #9 sweep, 24055fd), cache
    // fallback (the campaign working corpus incl. the GB-class
    // goldens). Callers append "corpus" — this returns the PARENT.
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests");
    if repo.join("corpus/zdec2.xml").is_file() {
        return repo;
    }
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

fn import_to_substrate(name: &str) -> Option<IrContext> {
    let xml = std::fs::read(corpus_dir().join("corpus").join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(corpus_dir().join("corpus").join(format!("{name}.bin"))).ok()?;
    let model = read_model(&xml, &bin).expect("read_model");
    let m = import_network(&model, None, &ImportNetworkConfig::default())
        .unwrap_or_else(|e| panic!("{name}: import failed: {e}"));
    Some(m.to_substrate())
}

fn inventory(ctx: &IrContext) -> BTreeMap<String, u32> {
    let mut counts = BTreeMap::new();
    for op in ctx.walk_block(ctx.module_block()) {
        let n = ctx.op(op).name.to_string();
        if n.starts_with("func.") {
            continue;
        }
        *counts.entry(n).or_insert(0) += 1;
    }
    counts
}

/// The pinned translated pipeline (the wave-5 gate's
/// ie_translated_stage_list — the single source of stages for the whole
/// wave-6 chain, from import to the IE->VPU boundary).
fn stages() -> Vec<(&'static str, Box<dyn Pass>)> {
    vec![
        // STAGE28-GQA: the OV pre-import GQA decomposition (no-op on
        // non-GQA entries)
        (
            "00-ov-gqa-decomposition",
            Box::new(
                zeolite::vpux::passes::group_query_attention_decomposition::DecomposeGroupQueryAttentionPass,
            ),
        ),
        ("01-variadic-split", Box::new(ConvertVariadicSplitToStridedSlicePass) as Box<dyn Pass>),
        ("02-canon-postimport", Box::new(CanonicalizerPass)),
        ("03-gqa-to-attention-dma", Box::new(ConvertGQAToAttentionDMAPass)),
        // STAGE28-GQA: member 43 — the SDPA -> Attention conversion
        ("03b-fuse-attention", Box::new(zeolite::vpux::passes::fuse_attention::FuseAttentionPass)),
        // STAGE28-GQA: member 48 — the Attention decomposition
        ("03c-decompose-attention", Box::new(zeolite::vpux::passes::decompose_attention::DecomposeAttentionPass)),
        ("04-nce-ops-to-4d", Box::new(ConvertNceOpsTo4DPass)),
        (
            "05-reshape-matmul-inputs",
            Box::new(ReshapeMatMulInputsPass {
                enable_grouped_matmul: false,
            }),
        ),
                // STAGE28-GQA: member 62 — the RoPE re-fusion
        ("05b-fuse-rope", Box::new(zeolite::vpux::passes::fuse_rope::FuseRoPEPass)),
("06-swish-fusion", Box::new(SwishFusionPass)),
        (
            "07-batch-op-processing",
            Box::new(
                zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
                    enable_grouped_matmul: false,
                },
            ),
        ),
        // the dump-derived round 2 members (the trace's pinned order):
        // member 81 (the post-batch-op canonicalizer — the flattened
        // qk/pv MatMuls become FullyConnected here), member 94 (the
        // pre-OperationConversion canonicalizer), member 106
        // (convert-fc-to-conv — every FullyConnected becomes a 1x1
        // Convolution)
        ("07b-canon-postbatchop", Box::new(CanonicalizerPass)),
        ("08-convert-precision-to-fp", Box::new(ConvertPrecisionToFPPass::default())),
        // GQA2 RECONCILE: member 89 — ConvertPrecisionToI32 (the si64 ->
        // si32 boundary; runs on every entry in the reference's
        // pipeline — the gqa-rot seqlens chain is the corpus carrier,
        // dump-pinned gqa-i32-AFTER.ir; a no-op on the i64-free entries)
        (
            "08b2-convert-precision-to-i32",
            Box::new(zeolite::vpux::passes::convert_precision_to_i32::ConvertPrecisionToI32Pass),
        ),
        // MNIST2 RECONCILE: IE member 90 — the net-user-type boundary
        // restoration (fires only on mnist: the f32 input/output pair)
        (
            "08c-use-user-precision",
            Box::new(zeolite::vpux::passes::use_user_precision::UseUserPrecisionPass),
        ),
        ("08b-canon-preconversion", Box::new(CanonicalizerPass)),
        ("09-cse", Box::new(zeolite::vpux::passes::ie::CsePass)),
        ("10-convert-matmul-to-conv", Box::new(ConvertMatMulToConvPass)),
        (
            "10b-convert-fc-to-conv",
            Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        ),
        ("11-convert-shape-to-4d", Box::new(ConvertShapeTo4DPass::default())),
        ("12-canon-prelowprecision", Box::new(CanonicalizerPass)),
        // GQA2 RECONCILE: member 139 — FuseScale (the SDPA scale
        // Multiply folds into the qk conv's static_scale; runs on
        // every entry — the corpus carrier is gqa-rot,
        // dump-pinned gqa-fusescale-BEFORE.ir; a no-op elsewhere)
        (
            "12b-fuse-scale",
            Box::new(zeolite::vpux::passes::fuse_scale::FuseScalePass),
        ),
        (
            "13-convert-shape-to-4d-late",
            Box::new(ConvertShapeTo4DPass {
                force_convert_gather_to_4d: false,
                enable_shape_verification: true,
            }),
        ),
        (
            "13b-convert-to-scale-shift",
            Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
        ),
        // THE DUMP-DERIVED ROUND 3 stages: member 144 (the
        // Canonicalizer whose FuseConvAndBias folds the ScaleShifts into
        // the convs' bias operands) + member 165 (the AdjustForVU
        // rewriter executor's fuse-activation-ops set — the mnist ReLUs
        // become post_op = #IE.Relu<> on the bias-folded convs)
        ("13c-canon-member-144", Box::new(CanonicalizerPass)),
        // GQA2 RECONCILE: member 145 — ResolveScatterUpdateByTranspose
        // (the axis-2 KV-cache scatters rewrite to the axis-0 form;
        // runs on every entry — the corpus carrier is gqa-rot,
        // dump-pinned gqa-scatter-BEFORE/AFTER.ir)
        (
            "13c5-resolve-scatter-update-by-transpose",
            Box::new(
                zeolite::vpux::passes::resolve_scatter_update_by_transpose::ResolveScatterUpdateByTransposePass,
            ),
        ),
        (
            "13d-fuse-activation-ops",
            Box::new(zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass),
        ),
        // THE DUMP-DERIVED ROUND 4 stage: member 232
        // (ConvertBatchedLayerTo1N — the zdec2 root owner; the live
        // before/after pair at the exact position shows T 6->40, all 17
        // FC-route convs wrapped in the (d2,d1,d0,d3) transpose pairs)
        (
            "13e-convert-batched-layer-to-1n",
            Box::new(zeolite::vpux::passes::convert_batched_layer_to_1n::ConvertBatchedLayerTo1NPass),
        ),
        (
            "14-propagate-affine-reshape",
            Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        ),
        // member 241 — propagate-transpose at its PINNED position in
        // buildAdjustLayoutPipeline (pipelines.cpp:221, right after PAR
        // at :220); a corpus no-op when the wave-6 stage list was pinned
        // (T was 6), the 232 population is what the reference's own run
        // shapes (its T 40 enters this pass)
        (
            "14a-propagate-transpose",
            Box::new(zeolite::vpux::passes::propagate_transpose::PropagateTransposePass),
        ),
        ("15-canon-adjustlayout", Box::new(CanonicalizerPass)),
        ("16-transpose-to-permute-cast", Box::new(TransposeToPermuteCastPass)),
        ("17-adjust-layouts", Box::new(AdjustLayoutsPass)),
        ("18-canon-postadjust", Box::new(CanonicalizerPass)),
        (
            "19-optimize-reorders",
            Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
        ),
        ("20-cse-tail", Box::new(zeolite::vpux::passes::ie::CsePass)),
        ("21-canon-tail", Box::new(CanonicalizerPass)),
        (
            "22-convert-reorder-to-permute-quantize",
            Box::new(
                zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
            ),
        ),
        (
            "23-convert-to-mem-permute",
            Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
        ),
        // THE DUMP-DERIVED ROUND 4 tail stages: the MemPermutePositioning
        // + ExpandAndOptimizeActivationChannels translated members in
        // their pinned order (ie.rs), which the wave-6 list skipped
        // (they were no-ops on the pre-232 population). The :311
        // canonicalizer is where the reference's MemPermute population
        // collapses (MP 46 -> 6 — the MemPermuteOp canonicalization
        // patterns, mem_permute.cpp:706-712, landed this round).
        ("23b-canon-positioning", Box::new(CanonicalizerPass)),
        (
            "23c-propagate-mem-permute-through-softmax",
            Box::new(
                zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
            ),
        ),
        ("23d-canon-positioning2", Box::new(CanonicalizerPass)),
        // THE DUMP-DERIVED ROUND 5 stage: member 265
        // (PropagateMemPermuteBeforeOp — the PQ-elimination route; the
        // live pair at the exact position: the 2 qk MP->AR->PQ chains
        // become MP->AR->PC, PQ 2->0, PC 31->33 — the
        // PermuteQuantizeToNCEPermute STAGE-FAILED dissolves)
        (
            "23d5-propagate-mem-permute-before-op",
            Box::new(
                zeolite::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass,
            ),
        ),
        ("23e-canon-positioning3", Box::new(CanonicalizerPass)),
        ("23f-cse-positioning", Box::new(zeolite::vpux::passes::ie::CsePass)),
        (
            "23g-expand-activation-channels",
            Box::new(zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass),
        ),
        ("23h-canon-expansion", Box::new(CanonicalizerPass)),
        (
            "23i-optimize-slice-expand",
            Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        ),
        (
            "23j-adjust-convolution-input-shape",
            Box::new(
                zeolite::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass,
            ),
        ),
        // THE DUMP-DERIVED ROUND 6 stage: member 279
        // (AdjustInputShape — the residual-Add Expand/Slice wrap moves
        // into the ShapeCast domain; the live pair at the exact
        // position: the 4 residual Adds get shapecast_expand_{0,1} +
        // the in-place retyped result + shapecast_out + expand_out,
        // Expand 7->6 / ShapeCast 0->12, the ONLY new locs in the
        // whole member-279 diff)
        (
            "23j5-adjust-input-shape",
            Box::new(zeolite::vpux::passes::adjust_input_shape::AdjustInputShapePass),
        ),
        ("23k-canon-expansion2", Box::new(CanonicalizerPass)),
        (
            "23l-optimize-slice-expand-2",
            Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        ),
        ("23m-cse-expansion", Box::new(zeolite::vpux::passes::ie::CsePass)),
        (
            "23n-propagate-affine-reshape-2nd",
            Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        ),
        ("23o-canon-expansion3", Box::new(CanonicalizerPass)),
        // THE ROUND-6 WIRED TAIL (the round-5 translated-but-blocked
        // passes — the order-annotation divergence resolved at 23j,
        // the executor's NHWC gates now ACCEPT): member 291
        // (MemPermuteProcessingPipelineRewriterExecutor — MP 6->4 via
        // FuseMemPermuteThroughViewOps + MemPermuteRewriter), member
        // 292 (ConvertMemPermuteToOp — MP 4->2, +2 identity MaxPool)
        // and the member-293 canonicalizer (the PC-pair fusion) —
        // zdec2 reaches the reference's exit form MP 2 / PC 37 /
        // PQ 0 / MaxPool 2
        (
            "23p-mem-permute-processing",
            Box::new(
                zeolite::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass,
            ),
        ),
        (
            "23q-convert-mem-permute-to-op",
            Box::new(
                zeolite::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass,
            ),
        ),
        ("23r-canon-exit", Box::new(CanonicalizerPass)),
        // THE ROUND-5 TRANSLATED-BUT-NOT-YET-WIRED tail (members
        // 291-294, the MemPermuteProcessing pipeline — the executor +
        // ConvertMemPermuteToOp in
        // mem_permute_processing.rs, 1:1 with citations and unit-gated
        // against the reference's exact dump forms): the wiring is
        // BLOCKED on the upstream order-annotation divergence — our
        // pipeline carries NCHW orders on the pv convs where the
        // reference carries NHWC from member 258's own BEFORE (the
        // reorder-elimination family's order retype, a round-1..4
        // substrate gap), and the executor's corpus gates
        // (isValidConvOp's NHWC check, fuse-mem-permute.cpp:313-316)
        // faithfully decline on our form — CMTO would then take all 4
        // MPs (MaxPool 4 vs the reference's 2) and regress mnist-12's
        // ConvertLayers2VPU (IE.MaxPool has no VPU rename there, a
        // cross-tree gap). The round-6 head item owns the divergence;
        // the stages wire the day it lands.
        (
            "24-convert-ie-to-vpu-nce",
            Box::new(
                zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass,
            ),
        ),
        (
            "25-convert-layers-to-vpu",
            Box::new(zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass),
        ),
    ]
}

/// The characterization: one line per (entry, stage) with the full
/// sorted op-class inventory after that stage.
fn build_characterization() -> String {
    let mut out = String::new();
    out.push_str("# vpux wave-6 oracle — per-op-class inventory at each pinned pipeline\n");
    out.push_str("# STAGE55-DS55 (2026-12-23): the gqa-rot const.Declare 15 -> 16 from the\n");
    out.push_str("# 09-cse boundary onward (one pair of equal-valued createOrFold\n");
    out.push_str("# products no longer CSE-merges). ROOT-1's createOrFold CSE identity\n");
    out.push_str("# fix: the fold products now stamp the derived content_attr (the base\n");
    out.push_str("# const's identity + the transform), matching the reference's\n");
    out.push_str("# ContentAttr-keyed folder — two products of DIFFERENT import consts\n");
    out.push_str("# with equal values stay apart there too (the reference's own\n");
    out.push_str("# gqa-cse96 dump carries three unmerged tensor<1xf16> Select_561\n");
    out.push_str("# consts). The extra const dies before the blob (all five corpus\n");
    out.push_str("# byte gates green) — a live-count pin change only.\n");
    out.push_str("# STAGE46-DS27 (2026-12-05): the MILE-27 bufferization patterns — the\n");
    out.push_str("# SPARSE arm of allocateBuffers at Copy bufferization\n");
    out.push_str("# (allocate_buffers.cpp:76-91) LANDED: a Copy over a grouped value\n");
    out.push_str("# allocates data+map buffers and targets a GroupSparseBuffer (the\n");
    out.push_str("# outputs live in the COPY RESULT's memory space — the CMX\n");
    out.push_str("# placement). The zdec2/m4 inventories gain +1/+3 GroupSparseBuffer\n");
    out.push_str("# (+ the matching allocs) at the one-shot-bufferize stage and every\n");
    out.push_str("# later stage. THE BLOB GATES ARBITRATE: m4/rope/mnist/gqa byte gates\n");
    out.push_str("# GREEN with the new form (the emitter serializes the Copy DMA task\n");
    out.push_str("# from the root components either way — the grouped form is the\n");
    out.push_str("# reference's own, dump-pinned on the LLM graph at GroupSparseBuffer\n");
    out.push_str("# 29 / UngroupSparseBuffer 28, ds27-bufferize.ir). The aliases\n");
    out.push_str("# analysis gained the GroupedViewOpInterface arm\n");
    out.push_str("# (aliases_info.cpp:150-167 — getViewSources = getOperands).\n");
    // STAGE45-DS26: VPU::CopyOp::getCanonicalizationPatterns LANDED
    // (VPU/IR/ops/copy.cpp:258-262 — FuseCopies + EliminateCopyPairs
    // + the identity fold, the MILE-26 member-65/67 owner).
    // REFERENCE-VERIFIED on zdec2: the reference's own DefaultHW-exit
    // dump (refdump zdec2-OutlineEntireMainContent-AFTER.ir) carries
    // VPU.Copy=117 — the exact post-fold count (the pre-fold pin was
    // 120; the pairs are the CMX→DDR→CMX chains around the
    // expand_act_channels input copies). The DeepSeek LLM graph's own
    // member-65/67 gates pin the same folds at -335/-3042.
    out.push_str("# STAGE45-DS26 (2026-12-05): VPU::CopyOp::getCanonicalizationPatterns\n");
    out.push_str("# LANDED (VPU/IR/ops/copy.cpp:258-262 — FuseCopies + EliminateCopyPairs\n");
    out.push_str("# + the identity fold, the MILE-26 member-65/67 owner).\n");
    out.push_str("# REFERENCE-VERIFIED on zdec2: the reference's own DefaultHW-exit\n");
    out.push_str("# dump (zdec2-OutlineEntireMainContent-AFTER.ir) carries VPU.Copy=117\n");
    out.push_str("# — the exact post-fold count (the pre-fold pin was 120; the pairs\n");
    out.push_str("# are the CMX→DDR→CMX chains around the expand_act_channels input\n");
    out.push_str("# copies). The DeepSeek LLM graph's member-65/67 gates pin the same\n");
    out.push_str("# folds at -335/-3042.\n");
    out.push_str("# STAGE36-GQA15 (2026-12-01): VPU::ReshapeOp::getCanonicalizationPatterns\n");
    out.push_str("# LANDED (VPU/IR/ops/reshape.cpp:159-165 — VpuFuseReshapes +\n");
    out.push_str("# VpuConvertToShapeCast + VpuConvertToAffineReshape) + the MISSING\n");
    out.push_str("# post-ConvertLayers2VPU Canonicalizer member of the lower-IE2VPU\n");
    out.push_str("# pipeline recovered (NPU37XX/conversion/pipelines.cpp:31-35 — the\n");
    out.push_str("# reference refdump 25839 slot; the wave-6 harness picks the\n");
    out.push_str("# conversions up in its canon slots). The reference's OWN post-c2V\n");
    out.push_str("# census on gqa (refdump 26020, the MaterializeScratchBuffers entry):\n");
    out.push_str("# VPU.AffineReshape=22 VPU.ShapeCast=4 VPU.Reshape=0 — our stage-26\n");
    out.push_str("# gqa form (AR=23 SC=4 Reshape=0; the +1 AR is the SDPA-output as_fc\n");
    out.push_str("# window's residual form delta, pinned at the wrap entry).\n");
    out.push_str("# zdec2-class stage 26: AR 43->44 SC 11->13 Reshape 4->0; the\n");
    out.push_str("# VPUIP-side stages carry the GR->ShapeCast shift of the same\n");
    out.push_str("# conversions. m4/rope/mnist byte gates UNCHANGED (green).\n");
    out.push_str("#\n");
    out.push_str("# STAGE34-GQA11 (2026-12-01): THE α ROOT CLOSED — the decomposition\n");
    out.push_str("# now emits in the reference's raw-import order (ov::Model::\n");
    out.push_str("# get_ordered_ops = ov::topological_sort, graph_util.hpp:240-278,\n");
    out.push_str("# walked by the IE importer at IE.cpp:885; dump-pinned against\n");
    out.push_str("# refdump/gqa-rawimport-BEFORE.ir op-for-op): the q-deinterleave\n");
    out.push_str("# chain FIRST, first_mul_cos between the two gathers, the k chain\n");
    out.push_str("# after the q re-interleave; the reshape shape-consts FOLDED into\n");
    out.push_str("# shape_value attrs (the importer's Reshape parser form,\n");
    out.push_str("# IE.cpp:2190-2210) and the ScatterUpdate axis as a 4th const\n");
    out.push_str("# operand (the raw-import form; the new ScatterUpdate-\n");
    out.push_str("# ConvertConstToAttr canonicalizer fold, scatter_update.cpp:33-64,\n");
    out.push_str("# resolves it at the post-import canon) — gqa-rot's stage-00/01\n");
    out.push_str("# const.Declare drops 17 -> 9 = THE REFERENCE'S OWN raw-import\n");
    out.push_str("# const count. Every other count unchanged; m4/rope/mnist\n");
    out.push_str("# untouched (no GQA op — all three byte gates green).\n");
    out.push_str("# position (the translated IE chain + the IE->VPU boundary). Diffable;\n");
    out.push_str("#\n");
    out.push_str("# STAGE35-ZDEC16 (2026-12-01): OperationFolder::insertKnownConstant's\n");
    out.push_str("# CSE ARM LANDED (FoldUtils.cpp:149-153, keyed on the recorded\n");
    out.push_str("# ContentAttr identity: the fold chain for derived consts, STRUCTURAL\n");
    out.push_str("# bytes+type for pass-created dense consts; imports/resources never\n");
    out.push_str("# merge) — zdec2's const.Declare drops are THE REFERENCE'S OWN\n");
    out.push_str("# canonicalizer CSEs: its post-import const band goes 32 -> 16\n");
    out.push_str("# (dump-pinned, the gqa-13 session's refdump series) and its\n");
    out.push_str("# ConvertAsyncOpsToTasks-entry count is 20 (refdump\n");
    out.push_str("# zdec2-ConvertAsyncOpsToTasks-AFTER.ir); our chain now tracks it\n");
    out.push_str("# (23h: 17 -> 16, 26: 33 -> 22, 29/31: 32 -> 21 — the +1 vs the\n");
    out.push_str("# reference's 20 is an inert non-band const, the full-band blob\n");
    out.push_str("# IDENTICAL-section set unaffected). Every other count unchanged;\n");
    out.push_str("# m4/rope/mnist untouched (all three byte gates green).\n");
    out.push_str("# regenerate with REGENERATE_ORACLE=1 cargo test --test vpux_wave6_oracle.\n");
    out.push_str("#\n");
    out.push_str("# STAGE29-ZDEC5 (2026-12-01): IE.PermuteCastOp::getCanonicalizationPatterns\n");
    out.push_str("# landed (permute_cast.cpp:90-93 — FusePermuteCasts + FuseMemPermAndPermCast,\n");
    out.push_str("# the PC-rooted fusePermutations arms) — zdec2's 23r canonicalizer now folds\n");
    out.push_str("# the pv-chain PC+PC pairs (PC 41 -> 37 at 23r-onward = the reference's own\n");
    out.push_str("# member-460 form; the fold's owner is the canonicalizer slot right after\n");
    out.push_str("# ConvertMemPermuteToOp — the un-dumped prefix-125 member of\n");
    out.push_str("# buildMemPermuteProcessingPipeline, pipelines.cpp:340-344; dump-pinned\n");
    out.push_str("# tree 123_459 -> 127_460) and gqa-rot's task-graph PC drops 19 -> 16 the\n");
    out.push_str("# same way (the reference's own PC canonicalization firing on its residual\n");
    out.push_str("# PC+PC pairs). Every other count unchanged; m4/rope/mnist untouched (no\n");
    out.push_str("# PC+PC pairs — both byte gates green).\n");
    out.push_str("#\n");
    out.push_str("# STAGE29-ZDEC5 (2): FuseAffineReshapes + FuseWithReshape landed\n");
    out.push_str("# (affine_reshape.cpp:245-248) — the as_fc output_reshape AR pairs now\n");
    out.push_str("# compose (the reference's un-dumped prefix-62 canonicalizer, tree\n");
    out.push_str("# 61_165 -> 63_166): zdec2's AR 47 -> 43 + IE.Reshape 0 -> 2 at the\n");
    out.push_str("# c2v entry = THE REFERENCE'S OWN 137_502 FORM (the shape-signature\n");
    out.push_str("# inventory matches op-for-op, 135/135); the fold fires from the\n");
    out.push_str("# AdjustLayout canon onward (20-cse-tail AR 31 -> 27 = the reference's\n");
    out.push_str("# member-397 count). gqa-rot's boundary is UNCHANGED (one early AR pair\n");
    out.push_str("# folds at 07b, the boundary counts net out); m4/rope/mnist untouched.\n");
    out.push_str("#\n");
    out.push_str("# STAGE29-MNIST3 (2026-12-01): AdjustMemorySpaceForSHVOps' Convert arm\n");
    out.push_str("# landed (isConvertSupportedOnDMA, NPU40XX/utils.hpp:18-33 — f32->f16/\n");
    out.push_str("# bf16 are DMA-supported, everything else goes to the SHAVE CMX\n");
    out.push_str("# placement) — mnist-12's f16->f32 sink Convert now gets the\n");
    out.push_str("# input-0-CMX + output-DDR copy pair (+2 VPU.Copy, +2 memref.alloc at\n");
    out.push_str("# 27-31; the reference's own sink-chain form — the golden's CMX SW.\n");
    out.push_str("# Kernel), and zdec2's embedding si32->i64 Converts fire the same arm\n");
    out.push_str("# (VPU.Copy 80 -> 116 at 26, TOWARD the reference's own 117 — the\n");
    out.push_str("# zdec3 report's named 37-copy/CMX family owner). m4/rope unchanged\n");
    out.push_str("# (no non-DMA Convert at the pass position — both byte gates green).\n");
    out.push_str("#\n");
    out.push_str("# STAGE28-GQA (2026-12-01): the 00-ov-gqa-decomposition stage — the OV\n");
    out.push_str("# pre-import GroupQueryAttentionDecomposition (openvino group_query_\n");
    out.push_str("# attention_decomposition.cpp:60-800, gated by isGQAFlashEligible —\n");
    out.push_str("# the corpus GQA is NOT flash-eligible on NPU40XX, totalSeqLen 4 <\n");
    out.push_str("# 512). The reference's IR entering the IE chain is the DECOMPOSED\n");
    out.push_str("# graph (RoPE eltwise chains + ScatterUpdate + Greater/Select mask +\n");
    out.push_str("# SDPA), NOT the AttentionDMA form the pre-stage28 chain built — the\n");
    out.push_str("# wave-4 \"convert-gqa-to-attention-dma fires on gqa-rot\" pin is\n");
    out.push_str("# RETRACTED (it pinned our own behavior, not the reference's). gqa-rot\n");
    out.push_str("# now runs to 11-convert-shape-to-4d and stops on the still-whole\n");
    out.push_str("# IE.Attention (the SDPA converted at member 43 by the now-translated\n");
    out.push_str("# FuseAttentionPass) — the named next owner: IE.decompose-attention\n");
    out.push_str("# (member 48), then\n");
    out.push_str("# IE.fuse-rope (member 62, the RoPE eltwise chains re-fuse — the\n");
    out.push_str("# member-132 dump's IE.RoPE form) and IE.convert-subtract-to-add\n");
    out.push_str("# (member 132) before the ShapeTo4D legality can hold.\n");
    out.push_str("#\n");
    out.push_str("# M4-DPU SESSION (2026-11-30): the VPU.Slice + VPU.Expand bufferize\n");
    out.push_str("# patterns landed (bufferize_vpu_ops_interface.cpp:229-243 / :168-182)\n");
    out.push_str("# — zattn-m4 crosses 27-30 in the DPU form (VPUIP.NCEClusterTask=1,\n");
    out.push_str("# the gate test's full-tail composition completes to the blob),\n");
    out.push_str("# mnist-12 crosses with NCEClusterTask=5 (the golden blob's own DPU\n");
    out.push_str("# task count — its named owner EnsureNCEOpsSizeRequirements is now\n");
    out.push_str("# REACHED downstream), and zattn-gqa-rot crosses 31 entirely. The\n");
    out.push_str("# 31 BLOCKED lines on m4/mnist are the ORACLE HARNESS's short-cut\n");
    out.push_str("# tail (no ConvertTransferOpsToDMAs between 29 and 30 — see the\n");
    out.push_str("# async-section comment in vpux_wave6_oracle.rs), not chain gaps.\n");
    out.push_str("#\n");
    out.push_str("# ZDEC4 SESSION (2026-12-01, the pv-chain round): the\n");
    out.push_str("# AffineReshapeDimsOrderOpModelForSW translation makes ReorderWithLayer\n");
    out.push_str("# fire on the pv filter_reshape AR — the 2 transpose_in Reorders and\n");
    out.push_str("# their products vanish (Reorder -2 from stage 19 on, MemPermute\n");
    out.push_str("# 48->46 at 23), and at 23q the pv MemPermutes take the reference's\n");
    out.push_str("# pool route while the rope_q NHCW pair stays MemPermute (the\n");
    out.push_str("# NHCW-benefit gate, PERMUTE_TO_POOLING_THRESHOLD 32*16*224): MaxPool 2\n");
    out.push_str("# + MP 2 + PermuteCast 41 = THE REFERENCE'S OWN CMTO-AFTER COUNT\n");
    out.push_str("# (tree 123_459: PC 41/MP 2/pool 2). The AR +4 (47 vs the ref's 43)\n");
    out.push_str("# is the pre-existing recorded residual; the PC 41->37 collapse (the\n");
    out.push_str("# post-CMTO PC+PC fusions, members 460-502) is the named next owner.\n");
    out.push_str("#\n");
    out.push_str("# ZDEC4 (same session, the pool conversion): MaxPoolToNCE's root\n");
    out.push_str("# corrected to the reference's IE::MaxPoolOp (the CMTO pools are\n");
    out.push_str("# IE.MaxPool; the MaxPool8 twin covers the importer's legacy name;\n");
    out.push_str("# pool_to_nce reads the kernel_size attr spelling) — zdec2's 2 pools\n");
    out.push_str("# convert at 24 (VPU.NCE.MaxPool 2: the DefaultHW-exit NCE composition\n");
    out.push_str("# 17+4+2 = THE REFERENCE'S 23) and gqa-rot's 3 pools convert the same\n");
    out.push_str("# way (the gqa2 session's named next owner, closed by the same fix).\n");
    out.push_str("#\n");
    out.push_str("# ZDEC4 (same session, the SHV-copy family): the Convert arm of\n");
    out.push_str("# willBeBufferizedToShave translated (isConvertSupportedOnDMA,\n");
    out.push_str("# NPU40XX/utils.hpp:18-32 — the si32->i64 embedding Convert is\n");
    out.push_str("# shave-bound, NOT DMA-supported) — the pass no longer dies at the\n");
    out.push_str("# graph head: the whole SHV family lands (RoPE 4x3, softmax 2,\n");
    out.push_str("# Multiply/Swish 4+4, embedding, the qk MemPermutes) — Copy 84->120\n");
    out.push_str("# vs the reference's 117: the +3 is the res-chain Adds' input-0\n");
    out.push_str("# copies (ours' residual chains carry the AR/PC forms the reference\n");
    out.push_str("# collapsed — the AR+3/PC+4/SC-2 IE-tail residual, the named next\n");
    out.push_str("# owner).\n");
    out.push_str("#\n");
    out.push_str("# 24-convert-ie-to-vpu-nce (wave 7 stage 2 + the dump-derived round 2):\n");
    out.push_str("# the FC route's conv surface converts — mnist-12 reaches the 3-convs\n");
    out.push_str("# + 2 pools composition (the expansion + the alignment checks pass),\n");
    out.push_str("# zdec2 converts 13 of its 17 convs (the 4 qk/pv convs block on the\n");
    out.push_str("# non-const IC-padding path — the MemPermute-tail residual; the\n");
    out.push_str("# reference dump's composition is the target).\n");
    out.push_str("#\n");
    out.push_str("# THE DUMP-DERIVED ROUND 2 stages: 07b/08b (the trace's member-81/94\n");
    out.push_str("# canonicalizers — the flattened qk/pv MatMuls become\n");
    out.push_str("# IE.FullyConnected at 07b) and 10b (convert-fc-to-conv, member 106 —\n");
    out.push_str("# every FullyConnected becomes a 1x1 Convolution).\n");
    out.push_str("#\n");
    out.push_str("# THE DUMP-DERIVED ROUND 4 stages: 13e (member 232\n");
    out.push_str("# ConvertBatchedLayerTo1N — the zdec2 root owner; the live pair at the\n");
    out.push_str("# exact position: T 6->40, all 17 FC-route convs in (d2,d1,d0,d3)\n");
    out.push_str("# transpose pairs, AR 51 unchanged), 14a (propagate-transpose at its\n");
    out.push_str("# PINNED position between PAR and the :223 canonicalizer — the wave-6\n");
    out.push_str("# list omission corrected; with it our T entering t2pc is 28, the\n");
    out.push_str("# reference's own number), and the 23b-23o positioning/expansion\n");
    out.push_str("# tail. THE ROUND-4 MEMPERMUTE COLLAPSE (per-section dump counts:\n");
    out.push_str("# the reference enters the :311 canonicalizer with MP 46 / PC 24 /\n");
    out.push_str("# PQ 2 and leaves it at MP 6 / PC 31 — the MemPermuteOp\n");
    out.push_str("# canonicalization patterns own the collapse, NOT the positioning\n");
    out.push_str("# passes; ours: MP 48 -> 6 / PC 24 -> 31, the same exit). The\n");
    out.push_str("# qk/pv IC-pad blocker RESOLVED at 23g (the non-const\n");
    out.push_str("# concatWithZeroConst path; 2 Concats = the reference's count) and\n");
    out.push_str("# the H/W wrap lands at 23j (AR 31->65, the reference's +34).\n");
    out.push_str("# THE DUMP-DERIVED ROUND 5 stage: 23d5 (member 265\n");
    out.push_str("# PropagateMemPermuteBeforeOp — the PQ-ELIMINATION ROUTE: the 2 qk\n");
    out.push_str("# MP->AR->PQ chains become MP->AR->PC, PQ 2->0 / PC 31->33, the\n");
    out.push_str("# reference's exact member-265 exit numbers (the live pair\n");
    out.push_str("# docs/data/zdec2-PropagateMemPermuteBeforeOp-{BEFORE,AFTER}.ir).\n");
    out.push_str("# 24 on zdec2 now CONVERTS (15 VPU.NCE.Convolution + 4 VPU.NCE.Eltwise,\n");
    out.push_str("# no STAGE-FAILED — the PermuteQuantizeToNCEPermute blocker is\n");
    out.push_str("# dissolved). THE DUMP-DERIVED ROUND 6: the order-annotation\n");
    out.push_str("# divergence is RESOLVED at its root (our own 23j translation\n");
    out.push_str("# built the ReshapeConvInput wrap types with the rank-canonical\n");
    out.push_str("# NCHW instead of the reference's inferred layouts — fixed 1:1\n");
    out.push_str("# with changeShape + Const::inferAffineReshapeOutputLayout), 23j5\n");
    out.push_str("# (member 279 AdjustInputShape) lands, and the round-5\n");
    out.push_str("# translated-but-blocked tail WIRES: 23p (member 291, MP 6->4),\n");
    out.push_str("# 23q (member 292, MP 4->2 + the 2 identity MaxPool) and 23r (the\n");
    out.push_str("# member-293 canon, PC -> 37) — zdec2 reaches the reference's exit\n");
    out.push_str("# form MP 2 / PC 37 / PQ 0 / MaxPool 2 (the AR 51-vs-43,\n");
    out.push_str("# SC 16-vs-11, Expand 4-vs-2, Slice 6-vs-0 residuals are owned by\n");
    out.push_str("# the recorded OSE-remainder + baseline gaps; the 15-vs-13\n");
    out.push_str("# NCE.Convolution delta by the same population). mnist-12 GATES\n");
    out.push_str("# the round-5 over-fire hazard: the executor now fuses its single\n");
    out.push_str("# MP into the pool ODU (the reference's own member-291 mnist\n");
    out.push_str("# behavior), CMTO takes nothing, and 25 PASSES (3 NCE.Convolution\n");
    out.push_str("# + 2 NCE.MaxPool). 25 on zdec2 fails at the IE.MaxPool rename\n");
    out.push_str("# (cross-tree, the conversion/ backend the parallel agent owns).\n");
    out.push_str("#\n");
    out.push_str("# THE DUMP-DERIVED ROUND 7 (the IE residual round): the OSE\n");
    out.push_str("# remainder + the greedy-driver fold surface land and zdec2's\n");
    out.push_str("# EVERY per-position Expand/Slice/ShapeCast count now equals the\n");
    out.push_str("# live reference tree exactly — 23i (member 276): Expand 7 /\n");
    out.push_str("# Slice 4 / SC 0 (the OptimizeSliceSoftmaxExpand translation,\n");
    out.push_str("# optimize_slice_expand.cpp:1672-1719 + generic-\n");
    out.push_str("# OptimizeSliceImplicitExpand :1136-1210 — the 2 qk slice_out +\n");
    out.push_str("# 2 pv expand_input around the softmaxes die, the SoftMax carries\n");
    out.push_str("# padSize and the full [1,16,16,1] width); 23j5 (279): Expand 6 /\n");
    out.push_str("# SC 12 / Slice 4; 23k (the member-280 canon): SC 9 (the\n");
    out.push_str("# FuseWithShapeCastOrAffineReshape + ShapeCastOp/SliceOp/\n");
    out.push_str("# AffineReshapeOp identity folds — the shapecast daisy-chain\n");
    out.push_str("# and the 4 identity ShapeCasts our optimize-reorders created);\n");
    out.push_str("# 23l (281): Expand 2 / Slice 0 / SC 9 (the greedy driver's fold\n");
    out.push_str("# step — applyPatternsAndFoldGreedily — folds the trivial Slice\n");
    out.push_str("# OptimizeExpandSlice creates); 23n (285): the -10 AR elimination\n");
    out.push_str("# (the moved wrap ARs now identity-fold, AffineReshapeOp::fold\n");
    out.push_str("# affine_reshape.cpp:130-139); the exit 23r: MP 2 / PC 37 /\n");
    out.push_str("# MaxPool 2 / SC 11 / Expand 2 / Slice 0 — everything but AR\n");
    out.push_str("# (47 vs 43, the +4 middle-chain baseline). 24 CONVERTS ALL 17\n");
    out.push_str("# convs: 17 VPU.NCE.Convolution + 4 VPU.NCE.Eltwise = the\n");
    out.push_str("# reference's LIVE conversion output (the tree's 137_503 file;\n");
    out.push_str("# the round-5/6 '13 NCE.Convolution' gate number was a miscount\n");
    out.push_str("# of the 23 NCE ops — 17 conv + 4 eltwise + 2 pool — corrected\n");
    out.push_str("# this round); the 2 pv convs previously blocked convert now\n");
    out.push_str("# that the EAC concat/zero-const filter types keep the OYXI\n");
    out.push_str("# order (expand_utils.cpp:135 changeShape semantics).\n");
    out.push_str("#\n");
    out.push_str("# 25-convert-layers-to-vpu: a STAGE-FAILED line is a recorded cross-tree\n");
    out.push_str("# gap (the conversion/ backend the parallel agent owns — zdec2's\n");
    out.push_str("# IE.MaxPool has no VPU rename there yet, the form the wired tail\n");
    out.push_str("# now reaches); the line regenerates with the real inventory the\n");
    out.push_str("# day the rename lands.\n");
    out.push_str("#\n");
    out.push_str("# 26-31 (wave 8 stage 3, the bufferization boundary): the DefaultHW\n");
    out.push_str("# prefix runs with the untranslated tail SKIPPED (each skipped member\n");
    out.push_str("# recorded in the wave-8 gate), then OneShotBufferizeVPU2VPUIP +\n");
    out.push_str("# AddBuffersForNetResults + canon + the async family +\n");
    out.push_str("# ConvertAsyncOpsToTasks. The NCE-free entries (zattn-*) cross into\n");
    out.push_str("# the VPURT.Task graph; zdec2/mnist-12 BLOCK at the first\n");
    out.push_str("# bufferizable-but-untranslated VPU op (the BLOCKED line names it —\n");
    out.push_str("# the honest no-stand-in record; a BLOCKED line moving is the\n");
    out.push_str("# translation queue advancing).\n");
    out.push_str("#\n");
    out.push_str("# THE CONVERTOP-TO-DMA RE-PIN (the ConvertOpToDMA +\n");
    out.push_str("# EnsureNCEOpsSizeRequirements session): the DefaultHW members\n");
    out.push_str("# are TRANSLATED now (no more skip) — gqa-rot's 2 Gathers become\n");
    out.push_str("# GatherDMA 2 + Convert 2 + Reshape 4 (the dump-derived firing\n");
    out.push_str("# form; Copy 17 -> 3: the SHV memory-space pass now treats the\n");
    out.push_str("# GatherDMAs as SW-io-DMA ops). gqa-rot's 27 line FLIPS from the\n");
    out.push_str("# VPURT.Task graph to BLOCKED-on-VPU.Convert — the HONEST record:\n");
    out.push_str("# the pre-session 27-31 lines were computed on the pre-DMA\n");
    out.push_str("# conversion IR (the skip-proxy left VPU.Gather ops the reference\n");
    out.push_str("# never has at this position); with the IR matching the\n");
    out.push_str("# reference's real post-DefaultHW form, the GatherDMA/Convert\n");
    out.push_str("# bufferize patterns (bufferize_vpu_ops_interface.cpp +\n");
    out.push_str("# UnrollGatherDMA) are the named next gaps. zdec2/mnist-12's 26\n");
    out.push_str("# lines change only via the canonicalizer slots' dead-const DCE\n");
    out.push_str("# (EnsureNCEOpsSizeRequirements is a dump-proven no-op on both).\n");
    for name in [
        "zdec2",
        "zattn-m4",
        "zattn-rope",
        "zattn-gqa-rot",
        "mnist-12",
    ] {
        let Some(mut ctx) = import_to_substrate(name) else {
            continue;
        };
        out.push_str(&format!("== {name}\n"));
        let mut line = String::new();
        for (n, c) in inventory(&ctx) {
            line.push_str(&format!("{n}={c} "));
        }
        out.push_str(&format!("00-imported: {line}\n"));
        for (sname, mut s) in stages() {
            // A stage failing on a cross-tree gap (the conversion/
            // backend members the parallel agent owns — e.g. the
            // IE.ShapeCast rename in ConvertLayers2VPU the dump-derived
            // conv surface now reaches) is RECORDED as a deterministic
            // characterization line, not a panic: the committed file
            // carries the gap loudly and the regeneration the day the
            // rename lands shows the real inventory.
            match s.run(&mut ctx, &PassContext::default()) {
                Ok(()) => {}
                Err(e) => {
                    out.push_str(&format!("{sname}: STAGE-FAILED: {e}\n"));
                    break;
                }
            }
            let mut line = String::new();
            for (n, c) in inventory(&ctx) {
                line.push_str(&format!("{n}={c} "));
            }
            out.push_str(&format!("{sname}: {line}\n"));
        }
        // the wave-8 tail: the DefaultHW prefix+skip, then the
        // bufferization + async chain; an entry that hits an
        // untranslated bufferize pattern records BLOCKED and stops
        let pc = PassContext::default();
        // 26 — the DefaultHW prefix with the untranslated tail skipped
        let mut entries =
            zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx();
        for e in entries.iter_mut() {
            let _ = e.run(&mut ctx, &pc);
        }
        let mut line = String::new();
        for (n, c) in inventory(&ctx) {
            line.push_str(&format!("{n}={c} "));
        }
        out.push_str(&format!("26-vpu-default-hw-prefix-skip: {line}\n"));
        let tail: Vec<(&'static str, Box<dyn Pass>)> = vec![
            (
                "27-one-shot-bufferize-vpu2vpuip",
                Box::new(zeolite::vpux::backend::lower_vpu2_vpuip::OneShotBufferizeVPU2VPUIPPass)
                    as Box<dyn Pass>,
            ),
            (
                "28-add-buffers-for-net-results",
                Box::new(
                    zeolite::vpux::backend::lower_vpu2_vpuip::AddBuffersForNetResultsPass::default(
                    ),
                ) as Box<dyn Pass>,
            ),
            (
                "29-canonicalizer",
                Box::new(CanonicalizerPass) as Box<dyn Pass>,
            ),
        ];
        for (sname, mut s) in tail {
            if let Err(e) = s.run(&mut ctx, &pc) {
                out.push_str(&format!(
                    "{sname}: BLOCKED {} — {}\n",
                    e.pass,
                    e.message.lines().next().unwrap_or("")
                ));
                break;
            }
            let mut line = String::new();
            for (n, c) in inventory(&ctx) {
                line.push_str(&format!("{n}={c} "));
            }
            out.push_str(&format!("{sname}: {line}\n"));
        }
        // the async family + ConvertAsyncOpsToTasks (only reached when
        // the bufferization tail did not BLOCK)
        let ok = out
            .lines()
            .rev()
            .find(|l| l.starts_with("27-"))
            .map(|l| !l.contains("BLOCKED"))
            .unwrap_or(false);
        if ok {
            let async_stages: Vec<(&'static str, Box<dyn Pass>)> = vec![
                (
                    "30-async-scheduling",
                    Box::new(AsyncSchedulingProxy) as Box<dyn Pass>,
                ),
                (
                    "31-convert-async-ops-to-tasks",
                    Box::new(
                        zeolite::vpux::backend::vpux_ip::convert_async_ops_to_tasks::ConvertAsyncOpsToTasksPass,
                    ) as Box<dyn Pass>,
                ),
            ];
            for (sname, mut s) in async_stages {
                // the same BLOCKED discipline the 27-29 tail uses. NOTE
                // (m4-DPU): this section is the ORACLE's
                // short-cut tail (the async pipeline + ConvertAsyncOpsTo
                // Tasks DIRECTLY after 29) — the real DefaultHW tail
                // runs AddCopyBetweenSWKernelsAndNetworkIO +
                // ConvertTransferOpsToDMAs between them, and m4's DPU
                // form only crosses the conversion on the FULL
                // composition (the gate test's the_m4_full_blob_diff
                // proves it: the chain completes to the task graph and
                // the blob). The BLOCKED line below therefore records
                // the harness's short-cut divergence, not a chain gap.
                if let Err(e) = s.run(&mut ctx, &pc) {
                    out.push_str(&format!(
                        "{sname}: BLOCKED {} — {}\n",
                        e.pass,
                        e.message.lines().next().unwrap_or("")
                    ));
                    break;
                }
                let mut line = String::new();
                for (n, c) in inventory(&ctx) {
                    line.push_str(&format!("{n}={c} "));
                }
                out.push_str(&format!("{sname}: {line}\n"));
            }
        }
    }
    out
}

/// run_async_scheduling_pipeline as a Pass (the four members in their
/// pinned order — pipelines.cpp:23-28).
struct AsyncSchedulingProxy;

impl Pass for AsyncSchedulingProxy {
    fn name(&self) -> &'static str {
        "async-scheduling-pipeline"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/pipelines.cpp:23-28"
    }
    fn run(&mut self, module: &mut IrContext, ctx: &PassContext) -> Result<(), PassError> {
        zeolite::vpux::backend::vpux_ip::async_scheduling::run_async_scheduling_pipeline(
            module, ctx,
        )
    }
}

#[test]
fn oracle_matches_the_saved_characterization() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/vpux-wave6-oracle.txt");
    let current = build_characterization();
    if std::env::var("REGENERATE_ORACLE").is_ok() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &current).unwrap();
        eprintln!("regenerated {}", path.display());
        return;
    }
    let saved = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("oracle characterization missing ({e}) — regenerate it"));
    if saved != current {
        // print the diff region for the failure message
        let mut msg = String::from("oracle drift — the pinned inventories changed:\n");
        for (a, b) in saved.lines().zip(current.lines()) {
            if a != b {
                msg.push_str(&format!("  saved:  {a}\n  now:    {b}\n"));
            }
        }
        for extra in current.lines().skip(saved.lines().count()) {
            msg.push_str(&format!("  now:    {extra}\n"));
        }
        panic!("{msg}");
    }
}
