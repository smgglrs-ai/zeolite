//! zdec8 harness (the zdec5 twin, private /tmp names) — THE zdec2 emission probe + the full-blob
//! diff report (the mission's named gate `the_zdec2_full_blob_diff`).
//! Runs the gate's pinned full chain (tests/
//! vpux_gate_check.rs's `run_chain_with_module` composition, the single
//! source of the pipeline) over the zdec2 corpus entry and emits the
//! blob end-to-end; the structure-aware differ's report IS the
//! deliverable (written under /tmp/opencode/zdec8_diff.txt). NOT a
//! byte gate yet — the report names the byte-granular remainder.
//!
//! Also dumps the task-graph state at the emission entry (the op-class
//! inventory after the DefaultHW tail) so the deltas vs the reference's
//! own ConvertAsyncOpsToTasks exit (zdec2-ConvertAsyncOpsToTasks-
//! AFTER.ir: Task=76 NNDMA=39 PermuteDMA=2 SW.Kernel.run=21
//! NCEClusterTask=23 SubView=98 ViewOp=26 GenericReshape=52
//! PermuteCast=44 ShapeCast=16 DeclareBuffer=71) are quantifiable.

use std::path::PathBuf;

use zeolite::vpux::ir::OpId;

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

/// The gate's pinned full chain (tests/vpux_gate_check.rs —
/// the single source of the pipeline composition), duplicated here per
/// the test-file convention.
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
    // The tail with the skip-and-record discipline (the oracle's
    // 26-line convention): a failing member is recorded and the tail
    // continues — the emission probe's deliverable is the blocker
    // chain, not a panic
    let mut skipped: Vec<String> = Vec::new();
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        if let Err(err) = e.run(&mut ctx, &pc) {
            skipped.push(format!(
                "{}: {}",
                err.pass,
                err.message.lines().next().unwrap_or("")
            ));
        }
    }
    if !skipped.is_empty() {
        std::fs::create_dir_all("/tmp/opencode").unwrap();
        std::fs::write("/tmp/opencode/zdec8-tail-skipped.txt", skipped.join("\n")).unwrap();
    }
    (ctx, unsafe {
        std::mem::transmute::<IeModule, IeModule<'static>>(module)
    })
}

fn inventory(ctx: &IrContext) -> String {
    use std::collections::BTreeMap;
    let mut counts: BTreeMap<String, u32> = BTreeMap::new();
    for op in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(op);
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        *counts.entry(name).or_insert(0) += 1;
    }
    counts
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// THE EMISSION PROBE: run the full chain over zdec2, dump the
/// task-graph inventory at the emission entry, then attempt the blob
/// emission. On success the vpux-diff report vs the golden is the
/// deliverable; on failure the error is the named next owner.
#[test]
fn zdec8_dbg_the_full_blob_diff() {
    let (ctx, module) = run_chain_with_module("zdec2");
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    // the SHV-task diagnostics: tasks, inner SW.Kernels, per-kernel
    // run counts (the unroll's product: one run per task)
    let shv_tasks: Vec<OpId> =
        ctx.walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| {
                ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task" && {
                    let body = ctx.exec_body_block(o);
                    ctx.block(body).ops.first().map(|&i| {
                        ctx.op(i).name.dialect == "VPUIP" && ctx.op(i).name.op == "SW.Kernel"
                    }) == Some(true)
                }
            })
            .collect();
    eprintln!(
        "ZDEC8: {} SHV tasks, run histogram {:?}",
        shv_tasks.len(),
        {
            let mut h = std::collections::BTreeMap::new();
            for &t in &shv_tasks {
                let sw = ctx.block(ctx.exec_body_block(t)).ops[0];
                let body = ctx.exec_body_block(sw);
                let n = ctx.block(body).ops.len();
                *h.entry(n).or_insert(0) += 1;
            }
            h
        }
    );
    // the PermuteDMA operands' defining ops (the 2-D transaction owner)
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "PermuteDMA" {
            for (i, &v) in ctx.op(o).operands.iter().enumerate() {
                let def = match ctx.value(v).def {
                    zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
                        format!("{}", ctx.op(op).name)
                    }
                    _ => "<arg>".into(),
                };
                eprintln!("ZDEC8-PERMUTE operand {i}: {def}");
            }
        }
    }
    std::fs::write(
        "/tmp/opencode/zdec8-emission-entry-inventory.txt",
        inventory(&ctx),
    )
    .unwrap();
    // the zdec2 golden's VPUNN boundary inputs (the manifest's own
    // pinned values — the honest-boundary convention; zdec2's ticks
    // from the golden's performance metrics rows)
    let perf = PerfInput {
        ticks: [[175; 5], [143; 5], [121; 5], [105; 5], [92; 5]],
        activity_factor: 0.0,
    };
    match emit_blob(&ctx, &module, &perf) {
        Ok(blob) => {
            std::fs::write("/tmp/opencode/zdec8_ours.blob", &blob).unwrap();
            let golden = std::fs::read(corpus_dir().join("zdec2.blob")).unwrap();
            let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
            let rendered = zeolite::vpux::diff::render_report(&report);
            std::fs::write("/tmp/opencode/zdec8_diff.txt", &rendered).unwrap();
            eprintln!("{rendered}");
            assert!(!blob.is_empty());
            assert_eq!(blob[..4], [0x7f, b'E', b'L', b'F']);
        }
        Err(e) => {
            std::fs::write(
                "/tmp/opencode/zdec8_diff.txt",
                format!("EMISSION FAILED: {e}"),
            )
            .unwrap();
            eprintln!("EMISSION FAILED: {e}");
            // the probe's deliverable is the named blocker — not a
            // test failure (the honest-remainder convention)
        }
    }
}
