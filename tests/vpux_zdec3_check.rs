//! stage28-zdec3 checks — the zdec2 closure pins (the Concat
//! bufferize unlock + the workloads-split net-equivalence verification).
//!
//! THE METHOD (the mission's item 2 verification): the reference's
//! workloads split on zdec2 (SplitNCEOpsOntoWorkloads +
//! ComputeNCEInputWorkloads) fires — 23 VPU.DPU.Workload regions at
//! the OneShotBufferize entry (the pinned dump
//! `~/.cache/zeolite/refdump/zdec2-OneShotBufferize-BEFORE.ir`) — but
//! with numDPU=1 + numClusters=1 (the golden NPU4000 config) every
//! region is the 1-way FULL-EXTENT tile, exactly the attr form the
//! stage28-mnist module computes. THIS test pins that our zdec2 NCE
//! ops carry the same extents the reference's dump shows (e.g. the
//! q/kv convs' [1, 128, 4, 2] output → the (W,H,C) end-inclusive
//! [1, 3, 127] — the dump's inSizes [1,128,4,2] outSizes
//! [1,128,4,2]).

use std::collections::BTreeMap;
use std::path::PathBuf;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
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
use zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass;
use zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass;
use zeolite::vpux::passes::ie::ConvertMatMulToConvPass;
use zeolite::vpux::passes::ie::ConvertVariadicSplitToStridedSlicePass;
use zeolite::vpux::passes::ie::CsePass;
use zeolite::vpux::passes::ie::ReshapeMatMulInputsPass;
use zeolite::vpux::passes::ie::SwishFusionPass;
use zeolite::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass;
use zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass;
use zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass;
use zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass;
use zeolite::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass;
use zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass;
use zeolite::vpux::passes::propagate_transpose::PropagateTransposePass;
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

fn import_to_substrate(name: &str) -> Option<IrContext> {
    let xml = std::fs::read(corpus_dir().join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(corpus_dir().join(format!("{name}.bin"))).ok()?;
    let model = read_model(&xml, &bin).expect("read_model");
    let m = import_network(&model, None, &ImportNetworkConfig::default())
        .unwrap_or_else(|e| panic!("{name}: import failed: {e}"));
    Some(m.to_substrate())
}

/// The oracle test's stage list (the wave-6 IE chain) — the shared
/// scaffolding, duplicated here per the test-file convention.
fn stages() -> Vec<(&'static str, Box<dyn Pass>)> {
    vec![
        (
            "01",
            Box::new(ConvertVariadicSplitToStridedSlicePass) as Box<dyn Pass>,
        ),
        ("02", Box::new(CanonicalizerPass)),
        ("03", Box::new(ConvertGQAToAttentionDMAPass)),
        ("04", Box::new(ConvertNceOpsTo4DPass)),
        (
            "05",
            Box::new(ReshapeMatMulInputsPass {
                enable_grouped_matmul: false,
            }),
        ),
        ("06", Box::new(SwishFusionPass)),
        (
            "07",
            Box::new(BatchOpProcessingPipelineExecutorPass {
                enable_grouped_matmul: false,
            }),
        ),
        ("07b", Box::new(CanonicalizerPass)),
        ("08", Box::new(ConvertPrecisionToFPPass::default())),
        ("08b", Box::new(CanonicalizerPass)),
        ("09", Box::new(CsePass)),
        ("10", Box::new(ConvertMatMulToConvPass)),
        ("10b", Box::new(ConvertFCToConvPass)),
        ("11", Box::new(ConvertShapeTo4DPass::default())),
        ("12", Box::new(CanonicalizerPass)),
        (
            "13",
            Box::new(ConvertShapeTo4DPass {
                force_convert_gather_to_4d: false,
                enable_shape_verification: true,
            }),
        ),
        ("13b", Box::new(ConvertToScaleShiftPass)),
        ("13c", Box::new(CanonicalizerPass)),
        ("13d", Box::new(FuseActivationOpsPass)),
        ("13e", Box::new(ConvertBatchedLayerTo1NPass)),
        ("14", Box::new(PropagateAffineReshapePass)),
        ("14a", Box::new(PropagateTransposePass)),
        ("15", Box::new(CanonicalizerPass)),
        ("16", Box::new(TransposeToPermuteCastPass)),
        ("17", Box::new(AdjustLayoutsPass)),
        ("18", Box::new(CanonicalizerPass)),
        ("19", Box::new(OptimizeReordersPass)),
        ("20", Box::new(CsePass)),
        ("21", Box::new(CanonicalizerPass)),
        ("22", Box::new(ConvertReorderToPermuteQuantizePass)),
        ("23", Box::new(ConvertToMemPermutePass)),
        ("23b", Box::new(CanonicalizerPass)),
        ("23c", Box::new(PropagateMemPermuteThroughSoftMaxPass)),
        ("23d", Box::new(CanonicalizerPass)),
        ("23d5", Box::new(PropagateMemPermuteBeforeOpPass)),
        ("23e", Box::new(CanonicalizerPass)),
        ("23f", Box::new(CsePass)),
        ("23g", Box::new(ExpandActivationChannelsPass)),
        ("23h", Box::new(CanonicalizerPass)),
        ("23i", Box::new(OptimizeSliceExpandPass)),
        ("23j", Box::new(AdjustConvolutionInputShapePass)),
        ("23j5", Box::new(AdjustInputShapePass)),
        ("23k", Box::new(CanonicalizerPass)),
        ("23l", Box::new(OptimizeSliceExpandPass)),
        ("23m", Box::new(CsePass)),
        ("23n", Box::new(PropagateAffineReshapePass)),
        ("23o", Box::new(CanonicalizerPass)),
        (
            "23p",
            Box::new(MemPermuteProcessingPipelineRewriterExecutorPass),
        ),
        (
            "23q",
            Box::new(zeolite::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass),
        ),
        ("23r", Box::new(CanonicalizerPass)),
        (
            "24",
            Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        ),
        (
            "25",
            Box::new(zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass),
        ),
    ]
}

/// zdec2 at the DefaultHW exit (the oracle route's 26-line state):
/// every NCE op carries the reference's 1-way full-extent workload
/// (the dump-pinned SplitNCEOpsOntoWorkloads net effect — numDPU=1 +
/// numClusters=1, the same derivation the stage28-mnist module made,
/// now verified against zdec2's own dump: the q/kv convs'
/// inSizes/outSizes [1,128,4,2] = our (W,H,C) end-inclusive
/// [1,3,127]).
#[test]
fn zdec2_nce_workloads_match_the_reference_dump_extents() {
    let Some(mut ctx) = import_to_substrate("zdec2") else {
        eprintln!("zdec2 corpus entry not present — skipping");
        return;
    };
    for (_n, mut s) in stages() {
        let _ = s.run(&mut ctx, &PassContext::default());
    }
    let pc = PassContext::default();
    let mut entries = build_vpu_default_hw_pipeline_40xx();
    for e in entries.iter_mut() {
        if let Err(e) = e.run(&mut ctx, &pc) {
            eprintln!(
                "DefaultHW member {}: {} — {}",
                e.pass,
                e.message.lines().next().unwrap_or(""),
                "CONTINUE (the oracle 26-line convention)"
            );
        }
    }
    let mut nce = 0usize;
    let mut full_extent = 0usize;
    for op in ctx.walk_block(ctx.module_block()) {
        let name = ctx.op(op).name.to_string();
        if !name.starts_with("VPU.NCE") {
            continue;
        }
        nce += 1;
        let out_start = ctx
            .get_attr(op, "workload_out_start")
            .and_then(|a| a.as_int_array())
            .expect("workload_out_start");
        let out_end = ctx
            .get_attr(op, "workload_out_end")
            .and_then(|a| a.as_int_array())
            .expect("workload_out_end");
        assert_eq!(
            out_start.to_vec(),
            vec![0, 0, 0],
            "{name}: 1-way split start"
        );
        // the full-extent end in the (W,H,C) space: [W-1, H-1, C-1]
        // end-inclusive (the dump's outSizes [1,128,4,2] → [1,3,127])
        let out_ty = ctx.value_type(ctx.op(op).results[0]);
        let (w, h, c) = (
            out_ty.shape.raw()[3],
            out_ty.shape.raw()[2],
            out_ty.shape.raw()[1],
        );
        if out_end.to_vec() == vec![w - 1, h - 1, c - 1] {
            full_extent += 1;
        }
    }
    // GQA2 RECONCILE: 23 NCE ops — the reference's OWN count (the
    // stage28-zdec3 pin's 21 recorded the 2 unconverted MaxPools as
    // the divergence; the plain-IE.MaxPool MaxPoolToNCE root — the
    // reference's convert_IE_to_VPU_NCE_strategy.cpp:80,120 — converts
    // them, dump-proven by zdec2.BEFORE.ir's own VPU.NCE.MaxPool
    // products)
    assert_eq!(
        nce, 23,
        "the DefaultHW-exit NCE count (the reference's own)"
    );
    assert_eq!(
        full_extent, nce,
        "every NCE workload is the reference's 1-way full-extent tile"
    );
}

/// zdec2's EfficientIROrder + WrapVerticalFusionRegion net effect on
/// the bufferize-boundary state: the reference's OneShotBufferize
/// entry carries ZERO VPU.VerticalFusion regions (the family wraps
/// ~everything at its own position — the 232-diff-line dump pair —
/// then nets to identity before the bufferization) and the qk conv
/// sits AFTER the independent pv chain (the 42-diff-line reorder).
/// Our substrate's boundary state has no VerticalFusion ops either
/// (the member's translated no-op) — pinned here so the day the
/// family's firing form is translated, this flip is visible.
#[test]
fn zdec2_boundary_state_has_no_vertical_fusion() {
    let Some(mut ctx) = import_to_substrate("zdec2") else {
        eprintln!("zdec2 corpus entry not present — skipping");
        return;
    };
    for (_n, mut s) in stages() {
        let _ = s.run(&mut ctx, &PassContext::default());
    }
    let pc = PassContext::default();
    let mut entries = build_vpu_default_hw_pipeline_40xx();
    for e in entries.iter_mut() {
        if let Err(e) = e.run(&mut ctx, &pc) {
            eprintln!(
                "DefaultHW member {}: {} — {}",
                e.pass,
                e.message.lines().next().unwrap_or(""),
                "CONTINUE (the oracle 26-line convention)"
            );
        }
    }
    let mut inv = BTreeMap::new();
    for op in ctx.walk_block(ctx.module_block()) {
        *inv.entry(ctx.op(op).name.to_string()).or_insert(0u32) += 1;
    }
    assert!(
        !inv.contains_key("VPU.VerticalFusion"),
        "the boundary state must carry no VerticalFusion (the reference nets the family to identity)"
    );
    assert_eq!(inv.get("VPU.NCE.Convolution"), Some(&17));
    assert_eq!(inv.get("VPU.NCE.Eltwise"), Some(&4));
}
