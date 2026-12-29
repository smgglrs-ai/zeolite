//! stage38-opt harness — THE COMPLETE COMPILE-COST PROFILE
//! (the optimization map): per-pass wall time over the zdec2 chain at
//! NO threshold (every pass + read_model/import + emit_blob timed),
//! plus the per-PHASE rollup. Private /tmp/opencode/opt38_* names.
//!
//! The zdec17 pass_times probe thresholded at 2 ms and omitted the
//! emission — the zdec2 full-chain median (0.163 s) vs the probe's
//! ~0.10 s visible sum left ~40% unattributed. This instrument is
//! the complete map: where the compile time actually is.

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::{
    build_vpuip_default_hw_pipeline_40xx, Arch40xxDefaultHwOptions,
};
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::elf_out::blob::{emit_blob, PerfInput};
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
use zeolite::vpux::frontend::ov_ir::read_model;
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
    ConvertMatMulToConvPass, ConvertVariadicSplitToStridedSlicePass, CsePass,
    ReshapeMatMulInputsPass, SwishFusionPass,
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

/// THE COMPLETE PASS-LEVEL PROFILE: every stage timed, no threshold,
/// run twice (the second is the steady-state number), plus the
/// emission. Output: /tmp/opencode/opt38_pass_profile.txt.
#[test]
fn opt38_complete_pass_profile() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zdec2.xml")).unwrap();
    let bin = std::fs::read(dir.join("zdec2.bin")).unwrap();
    let perf = PerfInput {
        ticks: [[2254; 5], [1844; 5], [1560; 5], [1352; 5], [1193; 5]],
        activity_factor: 0.037_824_52,
    };
    let mut out = String::new();
    for run in 0..2 {
        let t_total = std::time::Instant::now();
        let mut t = std::time::Instant::now();
        let mark = |out: &mut String, t: &mut std::time::Instant, name: &str| {
            let el = t.elapsed().as_secs_f64();
            out.push_str(&format!("  {name}: {el:.4}\n"));
            *t = std::time::Instant::now();
        };
        let model = read_model(&xml, &bin).unwrap();
        let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
        mark(&mut out, &mut t, "read_model+import");
        let mut ctx = module.to_substrate();
        mark(&mut out, &mut t, "to_substrate");
        let pc = PassContext::default();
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
            Box::new(CsePass),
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
            Box::new(CsePass),
            Box::new(CanonicalizerPass),
            Box::new(ConvertReorderToPermuteQuantizePass),
            Box::new(ConvertToMemPermutePass),
            Box::new(CanonicalizerPass),
            Box::new(PropagateMemPermuteThroughSoftMaxPass),
            Box::new(CanonicalizerPass),
            Box::new(PropagateMemPermuteBeforeOpPass),
            Box::new(CanonicalizerPass),
            Box::new(CsePass),
            Box::new(ExpandActivationChannelsPass),
            Box::new(CanonicalizerPass),
            Box::new(OptimizeSliceExpandPass),
            Box::new(AdjustConvolutionInputShapePass),
            Box::new(AdjustInputShapePass),
            Box::new(CanonicalizerPass),
            Box::new(OptimizeSliceExpandPass),
            Box::new(CsePass),
            Box::new(PropagateAffineReshapePass),
            Box::new(CanonicalizerPass),
            Box::new(MemPermuteProcessingPipelineRewriterExecutorPass),
            Box::new(ConvertMemPermuteToOpPass),
            Box::new(CanonicalizerPass),
            Box::new(ConvertIEToVPUNCEPass),
            Box::new(ConvertLayers2VPUPass),
        ];
        for mut s in stages.drain(..) {
            let name = format!("front {}", s.name());
            s.run(&mut ctx, &pc).unwrap();
            mark(&mut out, &mut t, &name);
        }
        for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
            let name = format!("hw {}", e.name());
            let _ = e.run(&mut ctx, &pc);
            mark(&mut out, &mut t, &name);
        }
        OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
        mark(&mut out, &mut t, "bufferize");
        AddBuffersForNetResultsPass::default()
            .run(&mut ctx, &pc)
            .unwrap();
        CanonicalizerPass.run(&mut ctx, &pc).unwrap();
        mark(&mut out, &mut t, "netresults+canon");
        for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
            let mut e = entry;
            let name = format!("tail {}", e.name());
            let _ = e.run(&mut ctx, &pc);
            mark(&mut out, &mut t, &name);
        }
        let module = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
        let blob = emit_blob(&ctx, &module, &perf).unwrap();
        mark(&mut out, &mut t, "emit_blob");
        out.push_str(&format!(
            "== run {run} TOTAL {:.4}s blob {}\n\n",
            t_total.elapsed().as_secs_f64(),
            blob.len()
        ));
    }
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    std::fs::write("/tmp/opencode/opt38_pass_profile.txt", &out).unwrap();
    eprintln!("{out}");
}
