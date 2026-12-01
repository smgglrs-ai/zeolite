// The gqa-rot IE-tail stage list — the single source of the
// composition (extracted verbatim from gqa3_dbg.rs, which copied it
// 1:1 from gqa2_dbg.rs — the wave-6 oracle's translated stage list).
// Shared by gqa3_dbg.rs and gqa4_dbg.rs via include!.

use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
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
use zeolite::vpux::passes::Pass;

/// The wave-6 oracle's translated stage list (copied 1:1 from
/// gqa2_dbg.rs — the single source of the gqa-rot composition).
pub fn stages() -> Vec<(&'static str, Box<dyn Pass>)> {
    vec![
        (
            "00-ov-gqa-decomposition",
            Box::new(
                zeolite::vpux::passes::group_query_attention_decomposition::DecomposeGroupQueryAttentionPass,
            ),
        ),
        ("01-variadic-split", Box::new(ConvertVariadicSplitToStridedSlicePass) as Box<dyn Pass>),
        ("02-canon-postimport", Box::new(CanonicalizerPass)),
        ("03-gqa-to-attention-dma", Box::new(ConvertGQAToAttentionDMAPass)),
        ("03b-fuse-attention", Box::new(zeolite::vpux::passes::fuse_attention::FuseAttentionPass)),
        ("03c-decompose-attention", Box::new(zeolite::vpux::passes::decompose_attention::DecomposeAttentionPass)),
        ("04-nce-ops-to-4d", Box::new(ConvertNceOpsTo4DPass)),
        (
            "05-reshape-matmul-inputs",
            Box::new(ReshapeMatMulInputsPass {
                enable_grouped_matmul: false,
            }),
        ),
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
        ("07b-canon-postbatchop", Box::new(CanonicalizerPass)),
        ("08-convert-precision-to-fp", Box::new(ConvertPrecisionToFPPass::default())),
        (
            "08b2-convert-precision-to-i32",
            Box::new(zeolite::vpux::passes::convert_precision_to_i32::ConvertPrecisionToI32Pass),
        ),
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
        // GQA11: member 136 — SwapOperations (the single-value-bias Add
        // swap through the AR view; the seqlens chain's [1] Add form) +
        // the member-137 canonicalizer that follows it in the reference
        // pipeline (members 130-135 are no-ops on the corpus: no
        // GatherElements/SpatialOp/Subtract/SwapTransposeConcat/
        // SplitConcat/BranchesConcat chains)
        (
            "12c-swap-operations",
            Box::new(zeolite::vpux::passes::swap_operations::SwapOperationsPass),
        ),
        ("12d-canon-postswap", Box::new(CanonicalizerPass)),
        (
            "12b-fuse-scale",
            Box::new(zeolite::vpux::passes::fuse_scale::FuseScalePass),
        ),
        (
            "13b-convert-to-scale-shift",
            Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
        ),
        ("13c-canon-member-144", Box::new(CanonicalizerPass)),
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
        // GQA12: the late ShapeTo4D MOVED to the reference's true
        // position #224 (post-fuse-activation-ops #207, pre-batched-1n
        // #232 — the full-pass refdump pins the ~65-member gap as net
        // identity on this corpus: the quant-block passes #208-#223 are
        // no-ops without FQ ops). Running it early (right after
        // fuse-scale, as before) re-4D-ified the swapped seqlens Add at
        // the wrong pipeline position and its block-top materialization
        // survived to the wrap entry (the position-1 divergence owner).
        (
            "13-convert-shape-to-4d-late",
            Box::new(ConvertShapeTo4DPass {
                force_convert_gather_to_4d: false,
                enable_shape_verification: true,
            }),
        ),
        // GQA13: members #225 + #226 (between the late ShapeTo4D #224
        // and the OptimizeActivations executor #228 — the gqa12 note
        // "subsumed by the swap + canon pair" was WRONG for #226):
        //  - #225 SwapViewOpAndClamp: no Clamp on the corpus — the
        //    pass's observable effect is its local DCE erasing the dead
        //    [1] Subtract_462 const the late 4D re-structure orphaned
        //    (refdump 16846→16907);
        //  - #226 SwapConvertWithSWOp: BOTH pattern families decline on
        //    gqa, but phase 2 runs mlir::applyPatternsGreedily — the
        //    REGION greedy driver whose worklist population runs the
        //    OperationFolder (GPRD.cpp:845-855, cseConstants defaults
        //    true): the const band sits behind the leading seqlens
        //    Reshape, so the folder hoists every const to the block
        //    front in reverse band order (refdump 16907→16967:
        //    [Subtract4D, Select, Select, Add_466, Greater, Add_557] ->
        //    [Add_557, Greater, Add_466, Select, Select, Subtract4D]) —
        //    THE eltwise-band owner.
        //  - #227 RunF16ToF32ConvertOnDPU: a manual walk (no greedy
        //    driver, no folder) over f16->f32 converts — none on this
        //    FP16 corpus, no stage needed (dump-pinned 16967→17027:
        //    net identity).
        (
            "13e0-swap-viewop-and-clamp-225",
            Box::new(
                zeolite::vpux::passes::swap_view_op_and_clamp::SwapViewOpAndClampPass,
            ),
        ),
        (
            "13e1-swap-convert-with-sw-op-226",
            Box::new(
                zeolite::vpux::passes::swap_convert_with_sw_op::SwapConvertWithSWOPass,
            ),
        ),
        // GQA12: members 228+229 — the OptimizeActivations executor's
        // swap-operations-set unwinds the late ShapeTo4D's
        // re-4D-ification (SwapWithBias<AddOp> matches the Reshape
        // parent — swap_operations.cpp:329-350 "AffineReshapeOp/
        // ReshapeOp/TransposeOp" — From x->Reshape->Add(Reshape(x),
        // const4D) To x->Add(x, const'[1])->Reshape; the single-value
        // bias reshapes to the parent's [1] shape), then the member-229
        // Canonicalizer converts the moved Reshape to AffineReshape
        // (ConvertToAffineReshape, reshape.cpp) + fuses the view chain.
        // #230 OptimizeTileOp's Tile+Add->broadcast-Add fold is a form
        // our decomposition already emits (no Tiles on this chain).
        (
            "13d5-swap-operations-228",
            Box::new(zeolite::vpux::passes::swap_operations::SwapOperationsPass),
        ),
        ("13d6-canon-member-229", Box::new(CanonicalizerPass)),
        (
            "13e-convert-batched-layer-to-1n",
            Box::new(zeolite::vpux::passes::convert_batched_layer_to_1n::ConvertBatchedLayerTo1NPass),
        ),
        (
            "14-propagate-affine-reshape",
            Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        ),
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
        ("23b-canon-positioning", Box::new(CanonicalizerPass)),
        (
            "23c-propagate-mem-permute-through-softmax",
            Box::new(
                zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
            ),
        ),
        ("23d-canon-positioning2", Box::new(CanonicalizerPass)),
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
        (
            "24-convert-ie-to-vpu-nce",
            Box::new(
                zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass,
            ),
        ),
    ]
}
