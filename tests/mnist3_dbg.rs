//! mnist3 debug harness — the owner-closure probes (the five
//! named remainder owners). NOT a gate: loose assertions, the
//! deliverable is the printed/dumped state.

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId};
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

fn build_stages() -> Vec<Box<dyn Pass>> {
    vec![
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
        Box::new(SwishFusionPass),
        Box::new(zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
            enable_grouped_matmul: false,
        }),
        Box::new(CanonicalizerPass),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(zeolite::vpux::passes::use_user_precision::UseUserPrecisionPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(CanonicalizerPass),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass),
        Box::new(zeolite::vpux::passes::convert_batched_layer_to_1n::ConvertBatchedLayerTo1NPass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(zeolite::vpux::passes::propagate_transpose::PropagateTransposePass),
        Box::new(CanonicalizerPass),
        Box::new(TransposeToPermuteCastPass),
        Box::new(AdjustLayoutsPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
        ),
        Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass),
        Box::new(zeolite::vpux::passes::adjust_input_shape::AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass,
        ),
        Box::new(
            zeolite::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ]
}

fn dump_ir(ctx: &IrContext) -> String {
    let mut out = String::new();
    for op in ctx.walk_block(ctx.module_block()) {
        dump_op(ctx, op, 0, &mut out);
    }
    out
}

fn ty_str(ctx: &IrContext, v: zeolite::vpux::ir::ValueId) -> String {
    let t = &ctx.value(v).ty;
    format!(
        "<{}x{:?} {:?} {:?}{}>",
        t.shape
            .raw()
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("x"),
        t.elem_type,
        t.order.canonical_name(),
        t.mem_kind,
        match &t.strides {
            Some(s) => format!(" strides={:?}", s),
            None => String::new(),
        }
    )
}

fn dump_op(ctx: &IrContext, op: OpId, depth: usize, out: &mut String) {
    let pad = "  ".repeat(depth);
    let d = ctx.op(op);
    let mut line = format!("{pad}{} at {:?}", d.name, d.loc);
    if !d.operands.is_empty() {
        line.push_str(&format!(
            " ({})",
            d.operands
                .iter()
                .map(|&v| ty_str(ctx, v))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    out.push_str(&line);
    out.push('\n');
    for (k, a) in &d.attrs {
        out.push_str(&format!("{pad}    .{k} = {a:?}\n"));
    }
    for r in &d.regions {
        for b in &ctx.region(*r).blocks {
            for inner in &ctx.block(*b).ops {
                dump_op(ctx, *inner, depth + 1, out);
            }
        }
    }
}

/// THE VPU-PIPELINE ERROR LEDGER: run every member with error
/// PROPAGATION (the gate swallows member errors with `let _ =` — the
/// sink-chain owner hides there) and print every failing member.
#[test]
fn mnist3_vpu_pipeline_error_ledger() {
    std::fs::create_dir_all("/tmp/opencode/mnist-dumps").unwrap();
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("mnist-12.xml")).unwrap();
    let bin = std::fs::read(dir.join("mnist-12.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut stages = build_stages();
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        if let Err(err) = e.run(&mut ctx, &pc) {
            println!("VPU-PIPELINE MEMBER FAILED: {} — {}", err.pass, err.message);
        }
    }
    std::fs::write(
        "/tmp/opencode/mnist-dumps/mnist3-post-vpu.ir",
        dump_ir(&ctx),
    )
    .unwrap();
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    let tail = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_default_hw_tail(&mut ctx, &pc)
    }));
    let msg = tail.err().map(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    });
    println!("TAIL PANIC: {msg:?}");
    std::fs::write(
        "/tmp/opencode/mnist-dumps/mnist3-post-tail.ir",
        dump_ir(&ctx),
    )
    .unwrap();
    if msg.is_none() {
        let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
        let perf = zeolite::vpux::elf_out::blob::PerfInput {
            ticks: [[494; 5], [404; 5], [342; 5], [296; 5], [262; 5]],
            activity_factor: 0.04710538685321808,
        };
        match zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf) {
            Ok(blob) => {
                std::fs::write("/tmp/opencode/mnist-dumps/mnist3-ours.blob", &blob).unwrap();
                let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();
                let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
                let rendered = zeolite::vpux::diff::render_report(&report);
                std::fs::write("/tmp/opencode/mnist-dumps/mnist3-diff.txt", &rendered).unwrap();
                println!("BLOB {} bytes\n{rendered}", blob.len());
            }
            Err(e) => println!("EMIT FAILED: {e}"),
        }
    }
}
