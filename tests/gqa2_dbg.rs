//! gqa2 debug harness — dumps OUR gqa-rot chain's IR at the
//! pinned boundaries so the forms can be diffed against the reference
//! dumps (~/.cache/zeolite/refdump/zattn-gqa-rot.BEFORE.ir). NOT a
//! gate: the deliverable is the printed IR. Modeled on mnist2_dbg.rs.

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

/// The wave-6 oracle's translated stage list (the single source of the
/// gqa-rot composition) — identical ordering, stages() copied 1:1 so
/// the dump matches the oracle's characterization positions.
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
        // GQA2 RECONCILE: member 145 — ResolveScatterUpdateByTranspose
        // (the axis-2 KV-cache scatters rewrite to the axis-0 form;
        // runs on every entry — the corpus carrier is gqa-rot,
        // dump-pinned gqa-scatter-BEFORE/AFTER.ir)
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

/// Dump our IR entering ConvertLayers2VPU (the reference's
/// zattn-gqa-rot.BEFORE.ir position) + after the pass if it succeeds.
#[test]
fn gqa2_dbg_dump_before_convert_layers() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (name, mut s) in stages() {
        s.run(&mut ctx, &pc)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        if name == "24-convert-ie-to-vpu-nce" {
            println!(
                "=== OUR IR entering ConvertLayers2VPU ===\n{}",
                dump_ir(&ctx)
            );
        }
    }
    match ConvertLayers2VPUPass.run(&mut ctx, &pc) {
        Ok(()) => println!("=== OUR IR after ConvertLayers2VPU ===\n{}", dump_ir(&ctx)),
        Err(e) => println!("CONVERT-LAYERS-2-VPU FAILED: {} — {}", e.pass, e.message),
    }
}
