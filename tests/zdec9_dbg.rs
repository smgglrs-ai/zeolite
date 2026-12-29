//! zdec9 harness — private /tmp/opencode/zdec9_* names (so parallel
//! runs cannot clobber one another). The stage-timing probe for the
//! inherited compile-perf regression + the working probes for the
//! zdec2 remainder owners.

use std::path::PathBuf;
use std::time::Instant;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::elf_out::blob::{emit_blob, PerfInput};
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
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

/// The gate's pinned full chain with per-stage timing (the
/// zdec6_dbg twin — the perf-regression bisect probe).
#[test]
fn zdec9_dbg_stage_timing() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zdec2.xml")).expect("xml");
    let bin = std::fs::read(dir.join("zdec2.bin")).expect("bin");
    let mut totals: Vec<(String, f64)> = Vec::new();
    let mut wall: Vec<f64> = Vec::new();
    for _ in 0..3 {
        totals.clear();
        let w0 = Instant::now();
        let mut stamp = |name: &str, t0: Instant| {
            totals.push((name.to_string(), t0.elapsed().as_secs_f64()));
        };
        let t = Instant::now();
        let model = read_model(&xml, &bin).expect("read_model");
        stamp("read_model", t);
        let t = Instant::now();
        let module = import_network(&model, None, &ImportNetworkConfig::default()).expect("import");
        stamp("import", t);
        let t = Instant::now();
        let mut ctx = module.to_substrate();
        stamp("to_substrate", t);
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
        let mut idx = 0usize;
        for mut s in stages.drain(..) {
            let name = s.name();
            let t = Instant::now();
            s.run(&mut ctx, &pc).unwrap();
            stamp(&format!("{name}[{idx}]"), t);
            idx += 1;
        }
        let t = Instant::now();
        for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
            let n = e.name();
            let t2 = Instant::now();
            let _ = e.run(&mut ctx, &pc);
            stamp(&format!("VPU.DefaultHW[{n}]"), t2);
        }
        stamp("VPU.DefaultHW", t);
        let t = Instant::now();
        OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
        stamp("OneShotBufferize", t);
        let t = Instant::now();
        AddBuffersForNetResultsPass::default()
            .run(&mut ctx, &pc)
            .unwrap();
        stamp("AddBuffersForNetResults", t);
        let t = Instant::now();
        CanonicalizerPass.run(&mut ctx, &pc).unwrap();
        stamp("canon-tail", t);
        let mut skipped = 0usize;
        for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
            let mut e = entry;
            let t = Instant::now();
            let ok = e.run(&mut ctx, &pc).is_ok();
            if !ok {
                skipped += 1;
            }
            stamp(&format!("VPUIP.DefaultHW[{}]", e.name()), t);
        }
        let t = Instant::now();
        let perf = PerfInput {
            ticks: [[175; 5], [143; 5], [121; 5], [105; 5], [92; 5]],
            activity_factor: 0.0,
        };
        let blob = emit_blob(&ctx, &module, &perf).expect("emission");
        stamp("emit_blob", t);
        assert!(!blob.is_empty());
        // THE TASK-SEQUENCE DUMP (last run only; the reference's
        // ConvertAsyncOpsToTasks-AFTER comparison form)
        if wall.is_empty() {
            let mut out = String::new();
            for o in ctx.walk_block(ctx.module_block()) {
                let d = ctx.op(o);
                if d.name.dialect != "VPURT" || d.name.op != "Task" {
                    continue;
                }
                let body = ctx.exec_body_block(o);
                let inner = ctx.block(body).ops.first().copied();
                let inner_name = inner
                    .map(|i| format!("{}.{}", ctx.op(i).name.dialect, ctx.op(i).name.op))
                    .unwrap_or_else(|| "?".into());
                let loc = inner
                    .map(|i| {
                        ctx.op(i)
                            .loc
                            .clone()
                            .unwrap_or_default()
                            .split('.')
                            .next_back()
                            .unwrap_or("")
                            .to_string()
                    })
                    .unwrap_or_default();
                let waits: Vec<String> = d
                    .operands
                    .iter()
                    .map(|&v| match ctx.value(v).def {
                        zeolite::vpux::ir::ValueDef::OpResult { op, .. } => ctx
                            .op(op)
                            .loc
                            .clone()
                            .unwrap_or_default()
                            .split('.')
                            .next_back()
                            .unwrap_or("")
                            .to_string(),
                        _ => "?".into(),
                    })
                    .collect();
                out.push_str(&format!("{inner_name} {loc} waits=[{}]\n", waits.join(",")));
                // the NNDMA family dump: direction + the src chain + the
                // src root (the view-composition owner's work list)
                if inner_name == "VPUIP.NNDMA" {
                    let io = &ctx.op(inner.unwrap()).operands;
                    let dir = format!(
                        "{:?}->{:?}",
                        ctx.value(io[0]).ty.mem_kind,
                        ctx.value(io[1]).ty.mem_kind
                    );
                    let (mut chain, mut root) = (String::new(), String::new());
                    let mut v = io[0];
                    for _ in 0..8 {
                        match ctx.value(v).def {
                            zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
                                let n = ctx.op(op).name.clone();
                                chain.push_str(&format!("{}->", n));
                                if (n.dialect == "const" && n.op == "Declare")
                                    || (n.dialect == "VPURT" && n.op == "DeclareBuffer")
                                {
                                    root = ctx.op(op).loc.clone().unwrap_or_default();
                                    break;
                                }
                                let ops2 = &ctx.op(op).operands;
                                if ops2.is_empty() {
                                    break;
                                }
                                v = ops2[0];
                            }
                            _ => {
                                chain.push_str("<arg>");
                                break;
                            }
                        }
                    }
                    out.push_str(&format!("NNDMA {loc} {dir} chain={chain} root={root}\n"));
                }
            }
            std::fs::create_dir_all("/tmp/opencode").unwrap();
            std::fs::write("/tmp/opencode/zdec9-task-seq.txt", out).unwrap();
        }
        let t = Instant::now();
        drop(ctx);
        drop(module);
        drop(model);
        stamp("drops", t);
        let _ = skipped;
        let stage_sum: f64 = totals.iter().map(|x| x.1).sum();
        eprintln!(
            "RUN: wall={:.4} stage_sum={:.4} n_stages={}",
            w0.elapsed().as_secs_f64(),
            stage_sum,
            totals.len()
        );
        wall.push(w0.elapsed().as_secs_f64());
    }
    // aggregate over the 3 runs (sum per stage) and print the top 25
    let mut agg: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    for (k, v) in &totals {
        *agg.entry(k.clone()).or_insert(0.0) += v;
    }
    let mut v: Vec<(String, f64)> = agg.into_iter().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let total: f64 = v.iter().map(|x| x.1).sum();
    eprintln!("TOTAL (3 runs): {total:.4} s; top stages:");
    for (k, t) in v.iter().take(25) {
        eprintln!("  {t:.4} s  {k}");
    }
    eprintln!("WALL per run: {wall:?}");
}
