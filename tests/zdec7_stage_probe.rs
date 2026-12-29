//! zdec7 stage-inventory probe — where do zdec2's MemPermutes split
//! into SW.Kernel vs NNDMA across the tail pipelines (the SW-coverage
//! owner's localization instrument). Writes the per-stage op-class
//! inventory to /tmp/opencode/zdec7-stage-inventory.txt.

//! zdec6 harness — the emission-entry task dump (the mpe_mode
//! / task-order / eltwise-frame probe over the zdec2 chain) + the
//! full-blob diff report. The chain composition is the gate's
//! pinned single source (tests/zdec5_dbg.rs's run_chain_with_module,
//! duplicated per the test-file convention).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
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

fn counts(ctx: &IrContext) -> std::collections::BTreeMap<String, u32> {
    use std::collections::BTreeMap;
    let mut c: BTreeMap<String, u32> = BTreeMap::new();
    for op in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(op);
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        *c.entry(name).or_insert(0) += 1;
    }
    c
}

fn snap(ctx: &IrContext, tag: &str, out: &mut String) {
    let c = counts(ctx);
    let keys = [
        "VPU.MemPermute",
        "VPUIP.SW.Kernel",
        "VPUIP.NNDMA",
        "VPUIP.PermuteDMA",
        "VPUIP.Copy",
        "VPURT.Task",
        "VPU.MaxPool",
        "VPUIP.ConvertDMA",
        "VPUIP.SyncDMA",
        "VPUIP.FetchDMA",
        "VPUIP.GatherDMA",
    ];
    let parts: Vec<String> = keys
        .iter()
        .filter_map(|k| c.get(*k).map(|v| format!("{k}={v}")))
        .collect();
    out.push_str(&format!("{tag}: {}\n", parts.join(" ")));
}

#[test]
fn zdec7_stage_inventory_probe() {
    let (_ctx, _module) = run_chain_with_module("zdec2");
}

fn run_chain_with_module(name: &str) -> (IrContext, IeModule<'static>) {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).expect("xml");
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).expect("bin");
    let model = read_model(&xml, &bin).expect("read_model");
    let module = import_network(&model, None, &ImportNetworkConfig::default()).expect("import");
    let mut ctx = module.to_substrate();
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
    let mut out = String::new();
    let mut timings: Vec<(String, std::time::Duration)> = Vec::new();
    for mut s in stages.drain(..) {
        let t = std::time::Instant::now();
        s.run(&mut ctx, &pc).unwrap();
        timings.push((s.name().to_string(), t.elapsed()));
    }
    timings.sort_by(|a, b| b.1.cmp(&a.1));
    for (n, d) in timings.iter().take(12) {
        out.push_str(&format!("IE-stage {n}: {d:?}\n"));
    }
    snap(&ctx, "after-IE-chain", &mut out);
    let mut timings: Vec<(String, std::time::Duration)> = Vec::new();
    for (i, e) in build_vpu_default_hw_pipeline_40xx().iter_mut().enumerate() {
        let t = std::time::Instant::now();
        let _ = e.run(&mut ctx, &pc);
        let el = t.elapsed();
        if el.as_millis() > 1 {
            timings.push((format!("default-hw[{i}] {}", e.name()), el));
        }
        snap(&ctx, &format!("default-hw[{i}] {}", e.name()), &mut out);
    }
    for (n, d) in timings {
        out.push_str(&format!("{n}: {d:?}\n"));
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    snap(&ctx, "after-one-shot-bufferize", &mut out);
    {
        // the per-SW.Kernel op form: kernel_function, in/out counts,
        // per-run operand counts + attrs (the golden-vs-ours run-tiling
        // comparison instrument)
        for op in ctx.walk_block(ctx.module_block()) {
            let d = ctx.op(op);
            if d.name.dialect != "VPUIP" || d.name.op != "SW.Kernel" {
                continue;
            }
            let kf = ctx
                .get_attr(op, "kernel_function")
                .and_then(|a| a.as_str())
                .unwrap_or("<none>");
            let loc = format!("{:?}", d.loc);
            let mut runs = String::new();
            for r in d.regions.clone() {
                for b in ctx.region(r).blocks.clone() {
                    for ro in ctx.block(b).ops.iter().copied() {
                        let rd = ctx.op(ro);
                        if rd.name.dialect == "VPUIP" && rd.name.op == "SwKernelRun" {
                            let attrs = ctx
                                .get_attr(ro, "attrs")
                                .map(|a| format!("{a:?}"))
                                .unwrap_or_else(|| "-".into());
                            runs.push_str(&format!(
                                " run(n={},attrs={})",
                                rd.operands.len(),
                                attrs
                            ));
                        }
                    }
                }
            }
            let shapes: Vec<String> = d
                .operands
                .iter()
                .chain(d.results.iter())
                .map(|&v| {
                    let t = &ctx.value(v).ty;
                    format!("{:?}#{:?}", t.shape.raw(), t.order)
                })
                .collect();
            out.push_str(&format!("swk {kf} loc={loc} shapes={shapes:?}{}\n", runs));
        }
    }
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    snap(&ctx, "after-net-results", &mut out);
    let mut timings: Vec<(String, std::time::Duration)> = Vec::new();
    for (i, entry) in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default())
        .into_iter()
        .enumerate()
    {
        let mut e = entry;
        let t = std::time::Instant::now();
        if let Err(err) = e.run(&mut ctx, &pc) {
            out.push_str(&format!(
                "vpuip-tail[{i}] {}: SKIP {}\n",
                e.name(),
                err.pass
            ));
        } else {
            snap(&ctx, &format!("vpuip-tail[{i}] {}", e.name()), &mut out);
        }
        let el = t.elapsed();
        if el.as_millis() > 1 {
            timings.push((format!("vpuip-tail[{i}] {}", e.name()), el));
        }
    }
    timings.sort_by(|a, b| b.1.cmp(&a.1));
    for (n, d) in timings.iter().take(12) {
        out.push_str(&format!("{n}: {d:?}\n"));
    }
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    std::fs::write("/tmp/opencode/zdec7-stage-inventory.txt", out).unwrap();
    (ctx, unsafe {
        std::mem::transmute::<IeModule, IeModule<'static>>(module)
    })
}
