//! zdec13 harness — private /tmp/opencode/zdec13_* names. The
//! order-bisect probes: dump OUR op order (op-name + loc sequence) at
//! the reference's dump positions, to pinpoint where our IR order
//! diverges from the reference's (the 704-entry order divergence: the
//! to_maxpool/pv pair vs the qk expand chain at positions 16-21).

use std::path::PathBuf;

use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::IrContext;
use zeolite::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass;
use zeolite::vpux::passes::adjust_input_shape::AdjustInputShapePass;
use zeolite::vpux::passes::adjust_layouts::AdjustLayoutsPass;
use zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::convert_batched_layer_to_1n::ConvertBatchedLayerTo1NPass;
use zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass;
use zeolite::vpux::passes::convert_gqa_to_attention_dma::ConvertGQAToAttentionDMAPass;
use zeolite::vpux::passes::convert_nce_ops_to_4d::ConvertNceOpsTo4DPass;
use zeolite::vpux::passes::convert_precision_to_fp::ConvertPrecisionToFPPass;
use zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass;
use zeolite::vpux::passes::convert_shape_to_4d::ConvertShapeTo4DPass;
use zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass;
use zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass;
use zeolite::vpux::passes::decompose_attention::DecomposeAttentionPass;
use zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass;
use zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass;
use zeolite::vpux::passes::fuse_attention::FuseAttentionPass;
use zeolite::vpux::passes::fuse_rope::FuseRoPEPass;
use zeolite::vpux::passes::group_query_attention_decomposition::DecomposeGroupQueryAttentionPass;
use zeolite::vpux::passes::ie::{
    ConvertMatMulToConvPass, ConvertVariadicSplitToStridedSlicePass, ReshapeMatMulInputsPass,
    SwishFusionPass,
};
use zeolite::vpux::passes::mem_permute_processing::{
    ConvertMemPermuteToOpPass, MemPermuteProcessingPipelineRewriterExecutorPass,
};
use zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass;
use zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass;
use zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass;
use zeolite::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass;
use zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass;
use zeolite::vpux::passes::propagate_transpose::PropagateTransposePass;
use zeolite::vpux::passes::transpose_to_permute_cast::TransposeToPermuteCastPass;
use zeolite::vpux::passes::use_user_precision::UseUserPrecisionPass;
use zeolite::vpux::passes::{Pass, PassContext};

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

/// The op-order census: one line per op in the net func
/// `dialect.op <result-type-tag> loc`.
fn dump_op_order(ctx: &IrContext) -> String {
    let mut out = String::new();
    for f in ctx.get_ops_by_name(ctx.module_block(), "func", "func") {
        let region = ctx.op(f).regions[0];
        let block = ctx.regions[region.0 as usize].blocks[0];
        let mut n = 0;
        for &o in &ctx.block(block).ops {
            let name = &ctx.op(o).name;
            if name.dialect == "func" {
                continue;
            }
            let ty = ctx
                .op(o)
                .results
                .first()
                .map(|&v| format!("{}", ctx.value(v).ty.shape))
                .unwrap_or_default();
            out.push_str(&format!(
                "{n:3} {}.{} {ty} loc={}\n",
                name.dialect,
                name.op,
                ctx.op(o).loc.clone().unwrap_or_default()
            ));
            n += 1;
        }
    }
    out
}

/// Dump the op order at every pass boundary of the two backend
/// pipelines (named files), for a stage-by-stage order diff against
/// the reference's dumps.
#[test]
fn zdec13_op_order_per_stage() {
    std::fs::create_dir_all("/tmp/opencode/zdec13").unwrap();
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zdec2.xml")).expect("xml");
    let bin = std::fs::read(dir.join("zdec2.bin")).expect("bin");
    let model = read_model(&xml, &bin).expect("read_model");
    let module = import_network(&model, None, &ImportNetworkConfig::default()).expect("import");
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    std::fs::write(
        "/tmp/opencode/zdec13/order_000_import.txt",
        dump_op_order(&ctx),
    )
    .unwrap();

    let mut stages: Vec<Box<dyn Pass>> = vec![
        Box::new(DecomposeGroupQueryAttentionPass),
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        Box::new(FuseAttentionPass),
        Box::new(DecomposeAttentionPass),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
        Box::new(FuseRoPEPass),
        Box::new(SwishFusionPass),
        Box::new(BatchOpProcessingPipelineExecutorPass {
            enable_grouped_matmul: false,
        }),
        Box::new(CanonicalizerPass),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(UseUserPrecisionPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(ConvertFCToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(CanonicalizerPass),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(ConvertToScaleShiftPass),
        Box::new(CanonicalizerPass),
        Box::new(FuseActivationOpsPass),
        Box::new(ConvertBatchedLayerTo1NPass),
        Box::new(PropagateAffineReshapePass),
        Box::new(PropagateTransposePass),
        Box::new(CanonicalizerPass),
        Box::new(TransposeToPermuteCastPass),
        Box::new(AdjustLayoutsPass),
        Box::new(CanonicalizerPass),
        Box::new(OptimizeReordersPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertReorderToPermuteQuantizePass),
        Box::new(ConvertToMemPermutePass),
        Box::new(CanonicalizerPass),
        Box::new(PropagateMemPermuteThroughSoftMaxPass),
        Box::new(CanonicalizerPass),
        Box::new(PropagateMemPermuteBeforeOpPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ExpandActivationChannelsPass),
        Box::new(CanonicalizerPass),
        Box::new(OptimizeSliceExpandPass),
        Box::new(AdjustConvolutionInputShapePass),
        Box::new(AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(MemPermuteProcessingPipelineRewriterExecutorPass),
        Box::new(ConvertMemPermuteToOpPass),
        Box::new(CanonicalizerPass),
    ];
    let mut i = 1usize;
    for mut s in stages.drain(..) {
        let name = {
            // the stage number + a short tag from the pass name
            let full = s.name();
            full
        };
        let tag = name.replace('.', "_");
        s.run(&mut ctx, &pc).unwrap();
        std::fs::write(
            format!("/tmp/opencode/zdec13/order_{i:03}_{tag}.txt"),
            dump_op_order(&ctx),
        )
        .unwrap();
        i += 1;
    }
    // the c2vnce-BEFORE position
    std::fs::write(
        "/tmp/opencode/zdec13/order_c2vnce_BEFORE.txt",
        dump_op_order(&ctx),
    )
    .unwrap();
    let mut p = ConvertIEToVPUNCEPass;
    p.run(&mut ctx, &pc).unwrap();
    let mut p = ConvertLayers2VPUPass;
    p.run(&mut ctx, &pc).unwrap();
    std::fs::write(
        "/tmp/opencode/zdec13/order_after_c2v.txt",
        dump_op_order(&ctx),
    )
    .unwrap();

    let mut j = 0usize;
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let tag = e.name().replace('.', "_");
        let _ = e.run(&mut ctx, &pc);
        std::fs::write(
            format!("/tmp/opencode/zdec13/order_vpu_{j:03}_{tag}.txt"),
            dump_op_order(&ctx),
        )
        .unwrap();
        j += 1;
    }
    let mut k = 0usize;
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let tag = e.name().replace('.', "_");
        let _ = e.run(&mut ctx, &pc);
        std::fs::write(
            format!("/tmp/opencode/zdec13/order_vpip_{k:03}_{tag}.txt"),
            dump_op_order(&ctx),
        )
        .unwrap();
        k += 1;
    }
}
