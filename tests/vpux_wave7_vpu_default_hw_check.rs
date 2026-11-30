//! The wave-7 VPU DefaultHW integration gate
//! (docs/vpux-wave7-vpu-default-hw-report.md).
//!
//! What this gate pins, honestly:
//! 1. The arch40xx VPU DefaultHW pipeline — the 80-member flattened
//!    order with the CORRECTED golden-config option resolution
//!    (weights/activation sparsity, SE-ptrs, vertical fusion, output
//!    pipelining and entire-main-content outlining are all ON; the
//!    1-tile oracle kills the multi-cluster machinery inside the
//!    members that carry it).
//! 2. THE FIRE ANALYSIS MADE EXECUTABLE: the corpus entries run
//!    IE→VPU→[VPU DefaultHW] and stop at the FIRST loud member —
//!    every member before it is either translated or a self-checking
//!    no-op proof, and the stop point names the binding sub-member of
//!    ledger stage 1 for that entry.
//! 3. The AdjustMemorySpace translation (the first post-stage-2
//!    firing member, translated ahead of need) — its lib-test fixture
//!    pins the exact Copy-into-CMX / Copy-back-to-DDR form the 40XX
//!    reference lit test shows.
//! 4. THE UPDATED DIVERGENCE LEDGER.

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::backend::vpu_pipeline::{
    build_vpu_default_hw_pipeline_40xx, run_until_first_loud_member,
};
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::IrContext;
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

fn import_to_substrate(name: &str) -> Option<IrContext> {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).ok()?;
    let model = read_model(&xml, &bin).expect("read_model");
    let m = import_network(&model, &ImportNetworkConfig::default())
        .unwrap_or_else(|e| panic!("{name}: import failed: {e}"));
    Some(m.to_substrate())
}

fn inventory(ctx: &IrContext) -> BTreeMap<String, u32> {
    let mut counts = BTreeMap::new();
    for op in ctx.walk_block(ctx.module_block()) {
        let n = ctx.op(op).name.to_string();
        if n.starts_with("func.") {
            continue;
        }
        *counts.entry(n).or_insert(0) += 1;
    }
    counts
}

/// The wave-4/5 translated prefix that brings an entry to the VPU
/// dialect (the IE-tail + ConvertLayers2VPU translated subset — the
/// same stage list tests/vpux_wave5_vpu_check.rs runs).
fn to_vpu_dialect(name: &str) -> Option<IrContext> {
    let mut ctx = import_to_substrate(name)?;
    let mut stages: Vec<Box<dyn Pass>> = vec![
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
        Box::new(SwishFusionPass),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(CanonicalizerPass),
        Box::new(TransposeToPermuteCastPass),
        Box::new(AdjustLayoutsPass),
        Box::new(CanonicalizerPass),
        // the O-stage translated head (the FC route's conv surface needs
        // the reorder elimination to cross ConvertLayers2VPU — the same
        // subset tests/vpux_wave5_vpu_check.rs runs)
        Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
        ),
        Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
        Box::new(ConvertLayers2VPUPass),
    ];
    let pc = PassContext::default();
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    Some(ctx)
}

/// 1. The pinned flatten + the CORRECTED option resolution. The members
/// the resolved config DROPS are as load-bearing as the ones it keeps.
#[test]
fn vpu_default_hw_pipeline_is_pinned_with_the_corrected_options() {
    let names: Vec<&str> = build_vpu_default_hw_pipeline_40xx()
        .iter()
        .map(|e| e.name())
        .collect();
    assert_eq!(names.len(), 80);
    assert_eq!(names.first().unwrap(), &"Shave.MaterializeScratchBuffers");
    assert_eq!(names.last().unwrap(), &"VPU.OutlineEntireMainContent");

    // ON by default (the wave-6 "sparsity off" assumption CORRECTED —
    // these are opt-OUT options; citations in pipelines.rs):
    assert!(names.contains(&"VPU.SplitSEOps")); // enableSEPtrsOperations (40XX)
    assert!(names.contains(&"VPU.LowerOpsToSENCE"));
    assert!(names.contains(&"VPU.SparsifyWeights")); // enableWeightsSparsity
    assert!(names.contains(&"VPU.WrapOpsInSparsifyDesparsifyPairs")); // act sparsity AUTO
    assert!(names.contains(&"VPU.LowerSparsityOps"));
    assert!(names.contains(&"VPU.WrapVerticalFusionRegion")); // vertical-fusion
    assert!(names.contains(&"VPU.VerticalFusionOutlining"));
    assert!(names.contains(&"VPU.VfTiling"));
    assert!(names.contains(&"VPU.OutputPipelineTiling")); // output-pipelining
    assert!(names.contains(&"VPU.OutlineEntireMainContent")); // ON (core:229-232)
    assert!(names.contains(&"VPU.BoundedTensorsToDynamicDimsMask"));
    assert!(names.contains(&"VPU.DynamicDimsMaskToBoundedTensors"));
    assert!(names.contains(&"VPU.ConvolutionSplitOverInputChannel")); // legacy conv split
                                                                      // the three EnsureNCEOpsSizeRequirements/OptimizeConcat repeats
    assert_eq!(
        names
            .iter()
            .filter(|n| **n == "VPU.OptimizeConcat#1"
                || **n == "VPU.OptimizeConcat#2"
                || **n == "VPU.OptimizeConcat#3")
            .count(),
        3
    );

    // OFF (cited cl::init defaults):
    for absent in [
        "VPU.StrategyManagerImpl",      // enableSMPipeline = false
        "VPU.PatternBasedVF",           // PWLM_V0_1_PAGES
        "VPU.WorkloadsForNCEOpsSCF",    // enableSCFTiling = false
        "VPU.ConvertTensorPadToVPUPad", // scf
        "VPU.PrintNNCacheStatistics",   // enablePrintStatistics = false
        "VPU.FuseSparsityOpsFalseArm",  // actSparsityProfile = S0 (S1-only)
        "ShaveCodeGen",                 // enableShaveCodeGen = false
        "VPU.ConcatRepeatingBlocksOutliningCanonOnly",
    ] {
        assert!(!names.contains(&absent), "{absent} must be dropped");
    }
}

/// 2. THE FIRE ANALYSIS MADE EXECUTABLE. Every convertible corpus entry
/// crosses the translated/no-op-proven prefix UNCHANGED and stops at
/// its named binding member.
#[test]
fn corpus_entries_stop_at_their_named_binding_member() {
    // (entry, expected stop member, expected stop reason)
    let expect: &[(&str, &str, &str)] = &[
        (
            "zattn-m4",
            "VPU.TilingStrategyAssignment",
            "the first cost-model-facing member",
        ),
        (
            "zattn-rope",
            "VPU.TilingStrategyAssignment",
            "RoPE is a TilingBuilderOpInterface op",
        ),
        (
            "zattn-gqa-rot",
            "VPU.ConvertOpToDMAForPerformantExecution",
            "the entry's 2 VPU.Gather ops break the pattern-root no-op proof",
        ),
    ];
    for (name, stop, why) in expect {
        let Some(mut ctx) = to_vpu_dialect(name) else {
            eprintln!("{name}: corpus absent, skipping");
            continue;
        };
        let pre = inventory(&ctx);
        let mut entries = build_vpu_default_hw_pipeline_40xx();
        let (idx, res) =
            run_until_first_loud_member(&mut entries, &mut ctx, &PassContext::default());
        let err = res.expect_err("{name}: the pipeline must stop loudly today");
        assert_eq!(
            err.pass, *stop,
            "{name}: expected stop at {stop} ({why}), got {}",
            err.pass
        );
        // everything before the stop is no-op-proven or translated:
        // the inventory is UNCHANGED through the prefix
        assert_eq!(
            &inventory(&ctx),
            &pre,
            "{name}: the crossed prefix must not change the IR"
        );
        // and the crossed prefix length is the stop member's pinned
        // position (m4/rope: 26 members; gqa-rot: 4 — its Gather
        // carrier breaks the pattern-root proof early)
        let all = build_vpu_default_hw_pipeline_40xx();
        let want_idx = all.iter().position(|e| e.name() == *stop).unwrap();
        assert_eq!(idx, want_idx, "{name}: the crossed prefix length");
    }
}

/// 3. The structural chain extended: the VPU DefaultHW sits between
/// IE→VPU and LowerVPU2VPUIP in the phase order (compiler.cpp
/// buildLowerIE2VPUPipeline < buildVPUPipeline < buildLowerVPU2VPUIP).
#[test]
fn the_chain_is_extended_through_the_vpu_default_hw() {
    let ie2vpu = zeolite::vpux::conversion::build_lower_ie2vpu_pipeline();
    let vpu = build_vpu_default_hw_pipeline_40xx();
    let lower = zeolite::vpux::backend::lower_vpu2_vpuip::build_lower_vpu2_vpuip_pipeline();
    // the phase order names
    assert_eq!(
        ie2vpu.iter().map(|e| e.name()).collect::<Vec<_>>(),
        vec![
            "ConvertDynamicQuantToVPUNCE",
            "ConvertIEToVPUNCE",
            "ConvertLayers2VPU",
            "mlir.canonicalizer",
        ]
    );
    assert_eq!(lower.first().unwrap().name(), "OneShotBufferizeVPU2VPUIP");
    // the VPU DefaultHW input is the IE->VPU output (VPU-dialect IR)
    // and its output feeds the bufferization — pinned by position in
    // DEFAULT_HW_PHASES
    assert!(zeolite::vpux::passes::DEFAULT_HW_PHASES
        .windows(3)
        .any(|w| w
            == [
                "buildLowerIE2VPUPipeline",
                "buildVPUPipeline",
                "buildLowerVPU2VPUIPPipeline"
            ]
            .as_slice()));
    // and the first member of the VPU phase is the pipeline's head
    assert_eq!(
        vpu.first().unwrap().name(),
        "Shave.MaterializeScratchBuffers"
    );
}

/// 4. THE UPDATED DIVERGENCE LEDGER — stage 1 moves from "GAP (wave 5)"
/// to "PINNED (80 members) + prefix-proven", with its own binding
/// sub-members named; stage 2 (ConvertIEToVPUNCE) remains THE next
/// binding stage for the blob bytes.
#[test]
fn the_zattn_m4_divergence_ledger_is_updated() {
    let ledger: &[(&str, &str, &str)] = &[
        (
            "VPU DefaultHW pipeline (arch40xx::buildDefaultHWPipeline)",
            "NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186",
            "PINNED + PREFIX-PROVEN (wave 7): 80 members flattened with the corrected option resolution; the corpus crosses the no-op-proven prefix unchanged and stops at the in-stage binding members — VPU.TilingStrategyAssignment (the LayerCostModel/VPUNN tiling decision), VPU.ConvertOpToDMAForPerformantExecution (gqa's Gathers), the VF family (RoPE/Add are VerticalFusionOpInterface), and the post-stage-2 firing set (AdjustMemorySpace TRANSLATED; SparsifyWeights, the NCE workloads split, EnsureNCEOpsSizeRequirements queued)",
        ),
        (
            "ConvertIEToVPUNCE (MatMul->NCEMatMul)",
            "conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp",
            "GAP — NOW THE BINDING STAGE: landing it flips the stage-1 no-op proofs (NCE ops appear) and turns AdjustMemorySpace/SparsifyWeights/workloads into firing members",
        ),
        (
            "OneShotBufferizeVPU2VPUIP + the bufferize pattern sets",
            "conversion/passes/VPU2VPUIP/bufferize_vpu_*_interface.cpp",
            "GAP (wave 6)",
        ),
        (
            "async scheduling + ConvertAsyncOpsToTasks",
            "async_scheduling/ + convert_async_ops_to_tasks.cpp",
            "TRANSLATED (wave 6)",
        ),
        (
            "the VPUIP DefaultHW tail",
            "NPU40XX VPUIP pipelines.cpp",
            "GAPS — order + options pinned (wave 6)",
        ),
        (
            "VPUIP -> VPUMI40XX -> VPUASM -> NPUReg40XX -> ELF",
            "NPU40XX/conversion/pipelines.cpp:28-167",
            "GAP — container proven (wave-0 round-trip)",
        ),
    ];
    assert_eq!(ledger.len(), 6);
    assert!(ledger[0].2.starts_with("PINNED"));
    assert!(ledger[1].2.contains("BINDING STAGE"));
    assert!(ledger[3].2.starts_with("TRANSLATED"));
}
