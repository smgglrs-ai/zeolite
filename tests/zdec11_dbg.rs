//! zdec11 harness — private /tmp/opencode/zdec11_* names (so parallel
//! runs cannot clobber one another). The WLM page-split state dump at
//! zdec2's 23-task scale: the barrier table (vidx/pid/pages/counts),
//! the task table (queue/page/enqueue barrier), and the pass-stage
//! census — the oracle is the tree-r6 221_789/791/8_23 reference
//! dumps.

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

fn is_barrier(ctx: &IrContext, op: zeolite::vpux::ir::OpId) -> bool {
    ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "ConfigureBarrier"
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

/// THE WLM STATE DUMP: the pass-stage census (where the barrier count
/// diverges from the reference's 48-pre-final/50-post-start) + the
/// final barrier table (vidx, pid, prod/cons, page, loc) + the task
/// table (IR order, kind, queue, page, enqueue barrier) + the page
/// census. Oracle: tree-r6 221_789 (50 barriers), 221_791 (the page
/// stamps), 8_23 (the 49 named ConfigureBarriers with pages+pids).
#[test]
fn zdec11_wlm_state() {
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    let _dir = corpus_dir().join("corpus");
    let (mut ctx, _module) = run_front_chain("zdec2");
    let pc = PassContext::default();
    let mut out = String::new();
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let n = e.name().to_string();
        let _ = e.run(&mut ctx, &pc);
        let bars = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| is_barrier(&ctx, o))
            .count();
        let tasks = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| is_task(&ctx, o))
            .count();
        if bars > 0 || n.contains("Barrier") || n.contains("Wlm") {
            out.push_str(&format!("after {n}: {bars} barriers, {tasks} tasks\n"));
        }
    }

    // the barrier table in vidx (IR) order
    let barriers: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| is_barrier(&ctx, o))
        .collect();
    out.push_str(&format!(
        "\n== BARRIER TABLE ({} entries)\n",
        barriers.len()
    ));
    let vid_of: std::collections::HashMap<zeolite::vpux::ir::OpId, usize> =
        barriers.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    for (i, &b) in barriers.iter().enumerate() {
        let val = ctx.op(b).results[0];
        let (mut producers, mut consumers) = (0u16, 0u16);
        for u in ctx.users(val) {
            if is_task(&ctx, u) {
                let (wait, update) = task_segments(&ctx, u);
                if wait.contains(&val) {
                    consumers += 1;
                }
                if update.contains(&val) {
                    producers += 1;
                }
            }
        }
        let pid = ctx.get_attr(b, "id").and_then(|a| a.as_int()).unwrap_or(-1);
        let page = ctx
            .get_attr(b, "wlmPage")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        let flags = format!(
            "{}{}",
            if ctx.get_attr(b, "isStartBarrier").is_some() {
                "S"
            } else {
                ""
            },
            if ctx.get_attr(b, "isFinalBarrier").is_some() {
                "F"
            } else {
                ""
            }
        );
        out.push_str(&format!(
            "bar {i}: pid={pid} page={page} prod={producers} cons={consumers} {flags} loc={}\n",
            ctx.op(b).loc.clone().unwrap_or_default()
        ));
    }

    // the task table in IR order
    let tasks: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| is_task(&ctx, o))
        .collect();
    out.push_str(&format!("\n== TASK TABLE ({} entries)\n", tasks.len()));
    for (ti, &t) in tasks.iter().enumerate() {
        let inner = {
            let body = ctx.exec_body_block(t);
            ctx.block(body).ops[0]
        };
        let kind = {
            let n = &ctx.op(inner).name;
            format!("{}.{}", n.dialect, n.op)
        };
        let queue = zeolite::vpux::core::barrier_info::get_task_queue_type(&ctx, t, false, 1);
        let page = ctx
            .get_attr(t, "wlmPage")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        let enq = ctx
            .get_attr(t, zeolite::vpux::backend::vpurt::TASK_ENQUEUE_BARRIER)
            .and_then(|a| a.as_int())
            .map(|v| {
                let b = zeolite::vpux::ir::OpId(v as u32);
                vid_of
                    .get(&b)
                    .map(|&i| i.to_string())
                    .unwrap_or_else(|| format!("op{v}"))
            })
            .unwrap_or_else(|| "BOOT".into());
        let (wait, update) = task_segments(&ctx, t);
        let wl: Vec<String> = wait
            .iter()
            .map(|&v| match ctx.value(v).def {
                zeolite::vpux::ir::ValueDef::OpResult { op, .. } => vid_of
                    .get(&op)
                    .map(|&i| i.to_string())
                    .unwrap_or_else(|| "?".into()),
                _ => "?".into(),
            })
            .collect();
        let ul: Vec<String> = update
            .iter()
            .map(|&v| match ctx.value(v).def {
                zeolite::vpux::ir::ValueDef::OpResult { op, .. } => vid_of
                    .get(&op)
                    .map(|&i| i.to_string())
                    .unwrap_or_else(|| "?".into()),
                _ => "?".into(),
            })
            .collect();
        out.push_str(&format!(
            "task {ti}: {kind} q={:?}{} page={page} enq={enq} wait=[{}] update=[{}] loc={}\n",
            queue.exec_kind,
            queue.id,
            wl.join(","),
            ul.join(","),
            ctx.op(t).loc.clone().unwrap_or_default()
        ));
    }

    // the page census
    let mut page_census: std::collections::BTreeMap<i64, usize> = std::collections::BTreeMap::new();
    for &b in &barriers {
        let p = ctx
            .get_attr(b, "wlmPage")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        *page_census.entry(p).or_insert(0) += 1;
    }
    out.push_str(&format!("\nbarrier pages: {page_census:?}\n"));
    let mut tpage_census: std::collections::BTreeMap<i64, usize> =
        std::collections::BTreeMap::new();
    for &t in &tasks {
        let p = ctx
            .get_attr(t, "wlmPage")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        *tpage_census.entry(p).or_insert(0) += 1;
    }
    out.push_str(&format!("task pages: {tpage_census:?}\n"));
    std::fs::write("/tmp/opencode/zdec11_wlm_state.txt", out).unwrap();
}

/// THE FULL-BLOB DIFF (the mission gate, probe form at this HEAD).
#[test]
fn zdec11_the_full_blob_diff() {
    let _dir = corpus_dir().join("corpus");
    let (mut ctx, module) = run_front_chain("zdec2");
    let pc = PassContext::default();
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let _ = e.run(&mut ctx, &pc);
    }
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[175; 5], [143; 5], [121; 5], [105; 5], [92; 5]],
        activity_factor: 0.0,
    };
    match zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module, &perf) {
        Ok(blob) => {
            std::fs::write("/tmp/opencode/zdec11_ours.blob", &blob).unwrap();
            let golden = std::fs::read(corpus_dir().join("zdec2.blob")).unwrap();
            let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
            let rendered = zeolite::vpux::diff::render_report(&report);
            std::fs::write("/tmp/opencode/zdec11_diff.txt", &rendered).unwrap();
            eprintln!("{rendered}");
            assert!(!blob.is_empty());
            assert_eq!(blob[..4], [0x7f, b'E', b'L', b'F']);
        }
        Err(e) => {
            std::fs::write(
                "/tmp/opencode/zdec11_diff.txt",
                format!("EMISSION FAILED: {e}"),
            )
            .unwrap();
            eprintln!("EMISSION FAILED: {e}");
        }
    }
}
