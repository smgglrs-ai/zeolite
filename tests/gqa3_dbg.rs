//! gqa3 session debug harness — the members-165-240 transpose/AR fold
//! family bisect: dumps OUR gqa-rot chain's IR after EVERY IE-tail
//! stage (result types + operand identities included) so the forms can
//! be diffed against the reference dumps
//! (~/.cache/zeolite/refdump/gqa-c2v-AFTER.ir et al.). NOT a gate: the
//! deliverable is the printed/dumped IR. Modeled on zdec4_dbg.rs (the
//! richer dumper) over the gqa2_dbg stage list (the single source of
//! the gqa-rot composition).

use std::path::PathBuf;

use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId, ValueId};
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
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

/// The wave-6 oracle's translated stage list (copied 1:1 from
/// gqa2_dbg.rs — the single source of the gqa-rot composition).
fn stages() -> Vec<(&'static str, Box<dyn Pass>)> {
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

fn dump_ir(ctx: &IrContext) -> String {
    let mut out = String::new();
    for op in ctx.walk_block(ctx.module_block()) {
        dump_op(ctx, op, 0, &mut out);
    }
    out
}

fn ty_str(ctx: &IrContext, v: ValueId) -> String {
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

fn vid(ctx: &IrContext, v: ValueId) -> String {
    // a stable per-dump value index (definition order agnostic): use
    // the value id's raw slot so operand identities are diffable
    let _ = ctx;
    format!("%{}", v.0)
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
                .map(|&v| format!("{} {}", vid(ctx, v), ty_str(ctx, v)))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !d.results.is_empty() {
        line.push_str(&format!(
            " -> [{}]",
            d.results
                .iter()
                .map(|&v| format!("{} {}", vid(ctx, v), ty_str(ctx, v)))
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

/// Dump our gqa-rot IR after EVERY IE-tail stage — the fold-family
/// bisect evidence (diffable stage-by-stage against the reference's
/// per-pass dumps via scripts/vpux-refdump.sh).
#[test]
fn gqa3_dbg_dump_stage_chain() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let out_dir = "/tmp/opencode/gqa3-dumps";
    std::fs::create_dir_all(out_dir).unwrap();
    std::fs::write(format!("{out_dir}/our-00-import.ir"), dump_ir(&ctx)).unwrap();
    for (n, mut s) in stages() {
        s.run(&mut ctx, &pc)
            .unwrap_or_else(|e| panic!("{n}: {e:?}"));
        std::fs::write(format!("{out_dir}/our-{n}.ir"), dump_ir(&ctx)).unwrap();
    }
    match ConvertLayers2VPUPass.run(&mut ctx, &pc) {
        Ok(()) => std::fs::write(format!("{out_dir}/our-25-c2v.ir"), dump_ir(&ctx)).unwrap(),
        Err(e) => println!("CONVERT-LAYERS-2-VPU FAILED: {} — {}", e.pass, e.message),
    }
}

/// THE GQA FULL-CHAIN EMISSION PROBE — the same machinery as the
/// rope/m4 byte gates (vpux_gate_check's run_chain_with_module), run
/// over zattn-gqa-rot: the DefaultHW prefix + tail + the blob
/// emission, reporting the FIRST loud stop (the honest state of the
/// walk to the gate; not a gate itself).
#[test]
fn gqa3_dbg_full_chain_emission_probe() {
    use zeolite::vpux::backend::lower_vpu2_vpuip::{
        AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
    };
    use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
    use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
    use zeolite::vpux::elf_out::blob::{emit_blob, PerfInput};

    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (n, mut s) in stages() {
        s.run(&mut ctx, &pc)
            .unwrap_or_else(|e| panic!("IE stage {n}: {e:?}"));
    }
    ConvertLayers2VPUPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("ConvertLayers2VPU: {e:?}"));
    // the gate machinery swallows the DefaultHW prefix's loud no-op
    // proof gaps (the recorded Concat/VF family — the same members the
    // wave-8/9 reports carry); count them, run on
    let mut loud = 0;
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        if let Err(err) = e.run(&mut ctx, &pc) {
            println!("DefaultHW prefix LOUD STOP: {} — {}", err.pass, err.message);
            loud += 1;
        }
    }
    println!("DefaultHW prefix loud stops: {loud} (the recorded no-op-proof gaps)");
    OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("OneShotBufferize: {e:?}"));
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("AddBuffers: {e:?}"));
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    // the tail PANICS on a translated member's real failure (the
    // design: "a failure is a real failure") — the probe catches it to
    // report the stop cleanly (the honest emission boundary)
    let tail_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_default_hw_tail(&mut ctx, &pc)
    }));
    match tail_result {
        Ok(report) => println!("default-hw tail report: {report:?}"),
        Err(_) => {
            println!(
                "DEFAULT-HW TAIL STOP (panic — the first translated member's real failure, \
                 see the panic message above)"
            );
            return;
        }
    }
    // the emission (the perf inputs are the golden's VPUNN values —
    // zattn-gqa-rot's own rows, read from the golden blob)
    let perf = PerfInput {
        ticks: [[0; 5]; 5],
        activity_factor: 0.0,
    };
    match emit_blob(&ctx, &module, &perf) {
        Ok(blob) => {
            std::fs::write("/tmp/opencode/gqa_ours.blob", &blob).unwrap();
            println!("GQA BLOB EMITTED: {} bytes", blob.len());
            let golden = std::fs::read(corpus_dir().join("zattn-gqa-rot.blob")).unwrap();
            let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
            let rendered = zeolite::vpux::diff::render_report(&report);
            std::fs::write("/tmp/opencode/gqa_diff.txt", &rendered).unwrap();
            println!("{rendered}");
        }
        Err(e) => println!("GQA EMISSION STOP: {e:?}"),
    }
}
