//! vpux-wave5-vpu-check — the IE→VPU conversion integration gate.
//!
//! Runs the TRANSLATED IE passes (wave 4) in pinned order + the
//! translated LowerIE2VPU subset (ConvertLayers2VPU + the tail
//! canonicalizer, conversion/pipelines.cpp:26-33) over the imported
//! corpus and characterizes the VPU-dialect inventory.
//!
//! Honest boundary fact this gate pins: there is NO IE.Reorder→VPU
//! conversion pattern in the reference conversion tree — the reorder
//! elimination lives in the untranslated IE tail (the optimize-reorders
//! family + convert-reorder-to-permute-quantize,
//! IE/transforms/pipelines.cpp:264). Entries still carrying IE.Reorder
//! at LowerIE2VPU therefore FAIL ConvertLayers2VPU loudly (the full
//! conversion's hard fail) — asserted here BY NAME as the dependency
//! marker, not silenced.
//!
//!   - zattn-m4: fully converts (MatMul + Reshapes) — pinned inventory
//!   - zattn-rope: fully converts (RoPE) — pinned inventory
//!   - zdec2 / zattn-gqa-rot / mnist-12: blocked on IE.Reorder (the
//!     IE-tail gap), asserted by failure message

use std::collections::BTreeMap;
use std::path::PathBuf;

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

/// The wave-4 translated IE subset (tests/vpux_wave4_ie_check.rs) — the
/// corpus state entering LowerIE2VPU under the translated-prefix
/// contract (the untranslated IE tail is the recorded wave-4 gap).
fn run_ie_translated_subset(ctx: &mut IrContext) {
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
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(CanonicalizerPass),
        Box::new(TransposeToPermuteCastPass),
        Box::new(AdjustLayoutsPass),
        Box::new(CanonicalizerPass),
    ];
    for mut s in stages.drain(..) {
        s.run(ctx, &PassContext::default()).unwrap();
    }
}

/// The LowerIE2VPU translated subset in pinned order
/// (conversion/pipelines.cpp:26-33): ConvertDynamicQuantToVPUNCE and
/// ConvertIEToVPUNCE are loud gaps; ConvertLayers2VPU + the tail
/// canonicalizer run.
#[test]
fn lower_ie2vpu_pipeline_is_pinned() {
    let entries = zeolite::vpux::conversion::build_lower_ie2vpu_pipeline();
    let names: Vec<&str> = entries.iter().map(|e| e.name()).collect();
    assert_eq!(
        names,
        vec![
            "ConvertDynamicQuantToVPUNCE",
            "ConvertIEToVPUNCE",
            "ConvertLayers2VPU",
            "mlir.canonicalizer",
        ],
        "conversion/pipelines.cpp:26-33 buildLowerIE2VPUPipeline order"
    );
    // the translated subset reports exactly the two NCE gaps
    let mut ctx = IrContext::default();
    let skipped =
        zeolite::vpux::conversion::run_translated_subset(&mut ctx, &PassContext::default())
            .unwrap();
    assert_eq!(
        skipped,
        vec!["ConvertDynamicQuantToVPUNCE", "ConvertIEToVPUNCE"]
    );
}

/// The entries whose IE-tail subset output carries no IE.Reorder cross
/// the boundary: full pinned inventories (hand-derived from the wave-4
/// gate's post-AdjustLayout inventories — every IE op maps 1:1 onto its
/// VPU rename; const.Declare is legal in the target and untouched).
#[test]
fn convertible_entries_pin_the_vpu_inventory() {
    let expect: &[(&str, &[(&str, u32)])] = &[
        // wave-4-tail re-derivation: the canonicalizer's
        // ConvertToAffineReshape (landed after the original pin) fuses
        // the s4d reshape chain — 3 Reshapes become 2 AffineReshapes
        // BEFORE the conversion, and the AR DRR rename (:534-549) maps
        // them to VPU.AffineReshape. MatMul 1 + const.Declare 1
        // unchanged.
        (
            "zattn-m4",
            &[
                ("VPU.AffineReshape", 2),
                ("VPU.MatMul", 1),
                ("const.Declare", 1),
            ],
        ),
        // wave-4 gate: the single all-4D RoPE (cos/sin are function
        // block args — no consts to fold or convert).
        ("zattn-rope", &[("VPU.RoPE", 1)]),
        // UNBLOCKED by the wave-4-tail optimize-reorders installment
        // (FuseReorders/ReorderWithLayer/ReorderWithHWEltwise eliminated
        // this entry's reorders): the GQA subgraph converts — the
        // AttentionDMA rewrite + the DRR renames, with the canonicalizer
        // AR forms on the reshape chains (6). Full per-class arithmetic
        // for the AR composition is the recorded reference-dump-oracle
        // follow-up (wave-4 report §session-4); the totals are pinned
        // from the translated pipeline's own output.
        (
            "zattn-gqa-rot",
            &[
                ("VPU.Add", 1),
                ("VPU.AffineReshape", 6),
                ("VPU.AttentionDMA", 1),
                ("VPU.Gather", 2),
                ("VPU.RoPE", 2),
                ("const.Declare", 2),
            ],
        ),
    ];
    for (name, table) in expect {
        let Some(mut ctx) = import_to_substrate(name) else {
            eprintln!("{name}: corpus absent, skipping");
            continue;
        };
        run_ie_translated_subset(&mut ctx);
        zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_or_else(|e| panic!("{name}: conversion failed: {e}"));
        let inv = inventory(&ctx);
        let want: BTreeMap<String, u32> = table.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        assert_eq!(&inv, &want, "{name}: post-conversion VPU inventory");
        // the tail canonicalizer (pipelines.cpp:32) is a no-op on VPU
        // ops — no fold hook roots at the VPU dialect yet.
        let pre = inv;
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(inventory(&ctx), pre, "{name}: tail canonicalizer no-op");
    }
}

/// The IE.Reorder blocker, asserted BY NAME: the reference has no
/// IE.Reorder→VPU pattern (the reorder elimination is the untranslated
/// IE tail — the optimize-reorders family +
/// convert-reorder-to-permute-quantize, IE/transforms/pipelines.cpp:264,
/// the wave-4 gap-ledger item 6), and ConvertLayers2VPU's full
/// conversion fails on the first one it meets. The zdec2/gqa-rot/mnist
/// blobs cannot be reproduced until that tail lands — this is the
/// recorded cross-wave dependency, not a translation defect on this
/// side.
#[test]
fn reorder_blocked_entries_fail_by_name() {
    // (zattn-gqa-rot converted once the wave-4-tail reorder elimination
    // landed — it moved to the convertible set above.)
    for name in ["zdec2", "mnist-12"] {
        let Some(mut ctx) = import_to_substrate(name) else {
            eprintln!("{name}: corpus absent, skipping");
            continue;
        };
        run_ie_translated_subset(&mut ctx);
        let err = zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, "ConvertLayers2VPU", "{name}: {err:?}");
        assert!(
            err.message.contains("IE.Reorder"),
            "{name}: the blocker must be named: {}",
            err.message
        );
    }
}
