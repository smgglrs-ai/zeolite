//! zdec12 harness — private /tmp/opencode/zdec12_* names (so parallel
//! runs cannot clobber one another). The FFN-tail root bisect: dumps OUR
//! post-BarrierOptimization graph in the SAME format as the tree-r6
//! 221_777 oracle (/tmp/opencode/ref_777_graph.txt) — per-barrier
//! producer/consumer censuses with task labels — plus the pre-BO
//! (221_776-equivalent) form, so the divergence can be pinned to the
//! pass that creates it.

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

fn run_front_chain(name: &str) -> (IrContext, IeModule<'static>) {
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
        Box::new(ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ];
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    (ctx, unsafe {
        std::mem::transmute::<IeModule, IeModule<'static>>(module)
    })
}

fn is_task(ctx: &IrContext, op: zeolite::vpux::ir::OpId) -> bool {
    ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "Task"
}

fn is_virtual_barrier(ctx: &IrContext, op: zeolite::vpux::ir::OpId) -> bool {
    ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "DeclareVirtualBarrier"
}

fn task_segments(
    ctx: &IrContext,
    task: zeolite::vpux::ir::OpId,
) -> (
    Vec<zeolite::vpux::ir::ValueId>,
    Vec<zeolite::vpux::ir::ValueId>,
) {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0, ctx.op(task).operands.len() as i64]);
    let operands = ctx.op(task).operands.clone();
    (
        operands[..seg[0] as usize].to_vec(),
        operands[seg[0] as usize..seg[0] as usize + seg[1] as usize].to_vec(),
    )
}

/// The task label in the oracle's form: `Kind:loc` where Kind is the
/// inner op's short name (NNDMA / NCEClusterTask / SW / ...).
fn task_label(ctx: &IrContext, task: zeolite::vpux::ir::OpId) -> String {
    let inner = {
        let body = ctx.exec_body_block(task);
        ctx.block(body).ops[0]
    };
    let kind = ctx.op(inner).name.op.clone();
    let kind = if kind == "Kernel" { "SW" } else { &kind };
    let loc = ctx.op(task).loc.clone().unwrap_or_default();
    format!("{kind}:{loc}")
}

/// Dump the barrier graph in the ref_777_graph.txt format.
fn dump_graph(ctx: &IrContext, title: &str) -> String {
    let barriers: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| is_virtual_barrier(ctx, o))
        .collect();
    let tasks: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| is_task(ctx, o))
        .collect();
    let mut out = format!(
        "# {title}: {} barriers, {} tasks\n",
        barriers.len(),
        tasks.len()
    );
    for (i, &b) in barriers.iter().enumerate() {
        let val = ctx.op(b).results[0];
        let mut producers: Vec<String> = Vec::new();
        let mut consumers: Vec<String> = Vec::new();
        for &t in &tasks {
            let (wait, update) = task_segments(ctx, t);
            let label = task_label(ctx, t);
            if update.contains(&val) {
                producers.push(label.clone());
            }
            if wait.contains(&val) {
                consumers.push(label);
            }
        }
        let loc = ctx.op(b).loc.clone().unwrap_or_default();
        out.push_str(&format!(
            "bar {i:2} %{loc:<14} p={} c={} prods=[{}]\n",
            producers.len(),
            consumers.len(),
            producers.join(", ")
        ));
        out.push_str(&format!(
            "                     cons=[{}]\n",
            consumers.join(", ")
        ));
    }
    out
}

/// Dump the async-exec dependency lists (label = executor + result
/// type) — the 207_705-equivalent census for the FFN-tail root.
fn dump_exec_deps(ctx: &IrContext, title: &str) -> String {
    let mut out = format!("# {title}\n");
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.dialect != "async" || ctx.op(op).name.op != "execute" {
            continue;
        }
        let deps: Vec<String> = ctx
            .op(op)
            .operands
            .iter()
            .map(|&v| match ctx.value(v).def {
                zeolite::vpux::ir::ValueDef::OpResult { op: d, .. } => {
                    format!("exec{}", d.0)
                }
                _ => "?".into(),
            })
            .collect();
        let res = ctx
            .op(op)
            .results
            .iter()
            .map(|&v| format!("{}", ctx.value(v).ty.shape))
            .collect::<Vec<_>>()
            .join(",");
        let exec = ctx
            .get_attr(op, "executor")
            .and_then(|a| a.as_str().map(|s| s.to_string()))
            .unwrap_or_default();
        out.push_str(&format!(
            "exec{} deps=[{}] res={res} exec={exec} loc={}\n",
            op.0,
            deps.join(","),
            ctx.op(op).loc.clone().unwrap_or_default()
        ));
    }
    out
}

/// THE FFN-TAIL ROOT BISECT PROBE: dump our graph at the 221_776
/// (pre-BarrierOptimization) and 221_777 (post) positions in the oracle
/// format, for a direct structural diff against ref_777_graph.txt.
#[test]
fn zdec12_graph_at_barrier_optimization() {
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    let (mut ctx, _module) = run_front_chain("zdec2");
    let pc = PassContext::default();
    let mut seen_bo = false;
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let n = e.name().to_string();
        let is_bo = n.contains("BarrierOptimization");
        if is_bo && !seen_bo {
            // dump the PRE form (221_776)
            let pre = dump_graph(&ctx, "PRE-BarrierOptimization (221_776 equiv)");
            std::fs::write("/tmp/opencode/zdec12_graph_776.txt", &pre).unwrap();
        }
        let _ = e.run(&mut ctx, &pc);
        if is_bo && !seen_bo {
            seen_bo = true;
            let post = dump_graph(&ctx, "POST-BarrierOptimization (221_777 equiv)");
            std::fs::write("/tmp/opencode/zdec12_graph_777.txt", &post).unwrap();
        }
    }
    assert!(seen_bo, "BarrierOptimization pass not found in pipeline");
}

/// The async-deps census around FeasibleAllocation (the 207_705
/// oracle position): per-exec dependency lists, before and after the
/// pass, labeled by result shape — the FFN weights DMAs are the
/// 34816/33792/13056xf16 results.
#[test]
fn zdec12_exec_deps_at_feasible_allocation() {
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    let (mut ctx, _module) = run_front_chain("zdec2");
    let pc = PassContext::default();
    let mut seen_fa = false;
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let n = e.name().to_string();
        let is_fa = n.contains("FeasibleAllocation");
        if is_fa && !seen_fa {
            let pre = dump_exec_deps(&ctx, "PRE-FeasibleAllocation (207_704 equiv)");
            std::fs::write("/tmp/opencode/zdec12_deps_704.txt", &pre).unwrap();
        }
        let _ = e.run(&mut ctx, &pc);
        if is_fa && !seen_fa {
            seen_fa = true;
            let post = dump_exec_deps(&ctx, "POST-FeasibleAllocation (207_705 equiv)");
            std::fs::write("/tmp/opencode/zdec12_deps_705.txt", &post).unwrap();
            // the DeclareBuffer offsets (the CMX slot map — the
            // control-edge/hazard root)
            let mut buf = String::new();
            for op in ctx.walk_block(ctx.module_block()) {
                if ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "DeclareBuffer" {
                    let off = ctx
                        .get_attr(op, "byte_offset")
                        .and_then(|a| a.as_int())
                        .unwrap_or(-1);
                    let ty = ctx.value(ctx.op(op).results[0]).ty.clone();
                    buf.push_str(&format!(
                        "buf {off:>7} {:?} loc={}\n",
                        ty.shape.raw(),
                        ctx.op(op).loc.clone().unwrap_or_default()
                    ));
                }
            }
            std::fs::write("/tmp/opencode/zdec12_bufs_705.txt", buf).unwrap();
        }
    }
    assert!(seen_fa, "FeasibleAllocation pass not found in pipeline");
}
