//! vpux-wave6-oracle — the reference-dump oracle (the recorded wave-4/5
//! follow-up): a mode that prints the PER-OP-CLASS INVENTORY at each
//! pinned pipeline position, diffable against a saved characterization.
//!
//! The wave-4 gate pinned several AR-form compositions by total +
//! created-op-loc itemization (the s4d +96, the :261 AR sweep) — this
//! oracle pins the FULL chain end-to-end for all five corpus entries:
//! every stage x every op class x every count, one line per (entry,
//! stage), so any drift in any pinned number surfaces as a diff against
//! `tests/data/vpux-wave6-oracle.txt`.
//!
//! Regeneration: `REGENERATE_ORACLE=1 cargo test --test
//! vpux_wave6_oracle` (the characterization is committed; CI compares).
//!
//! The true reference-side cross-check (a local npu_compiler build with
//! `IE_NPU_IR_PRINTING_FILTER` dumping the same per-position
//! inventories) remains the recorded follow-up — this oracle is the
//! substrate side of that contract: the numbers to diff against.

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
    PathBuf::from(format!(
        "{}/.cache/zeolite/compiler-goldens/corpus",
        env!("HOME")
    ))
}

fn import_to_substrate(name: &str) -> Option<IrContext> {
    let xml = std::fs::read(corpus_dir().join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(corpus_dir().join(format!("{name}.bin"))).ok()?;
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

/// The pinned translated pipeline (the wave-5 gate's
/// ie_translated_stage_list — the single source of stages for the whole
/// wave-6 chain, from import to the IE->VPU boundary).
fn stages() -> Vec<(&'static str, Box<dyn Pass>)> {
    vec![
        ("01-variadic-split", Box::new(ConvertVariadicSplitToStridedSlicePass) as Box<dyn Pass>),
        ("02-canon-postimport", Box::new(CanonicalizerPass)),
        ("03-gqa-to-attention-dma", Box::new(ConvertGQAToAttentionDMAPass)),
        ("04-nce-ops-to-4d", Box::new(ConvertNceOpsTo4DPass)),
        (
            "05-reshape-matmul-inputs",
            Box::new(ReshapeMatMulInputsPass {
                enable_grouped_matmul: false,
            }),
        ),
        ("06-swish-fusion", Box::new(SwishFusionPass)),
        (
            "07-batch-op-processing",
            Box::new(
                zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
                    enable_grouped_matmul: false,
                },
            ),
        ),
        ("08-convert-precision-to-fp", Box::new(ConvertPrecisionToFPPass::default())),
        ("09-cse", Box::new(zeolite::vpux::passes::ie::CsePass)),
        ("10-convert-matmul-to-conv", Box::new(ConvertMatMulToConvPass)),
        ("11-convert-shape-to-4d", Box::new(ConvertShapeTo4DPass::default())),
        ("12-canon-prelowprecision", Box::new(CanonicalizerPass)),
        (
            "13-convert-shape-to-4d-late",
            Box::new(ConvertShapeTo4DPass {
                force_convert_gather_to_4d: false,
                enable_shape_verification: true,
            }),
        ),
        (
            "14-propagate-affine-reshape",
            Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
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
        (
            "24-convert-ie-to-vpu-nce",
            Box::new(
                zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass,
            ),
        ),
        (
            "25-convert-layers-to-vpu",
            Box::new(zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass),
        ),
    ]
}

/// The characterization: one line per (entry, stage) with the full
/// sorted op-class inventory after that stage.
fn build_characterization() -> String {
    let mut out = String::new();
    out.push_str("# vpux wave-6 oracle — per-op-class inventory at each pinned pipeline\n");
    out.push_str("# position (the translated IE chain + the IE->VPU boundary). Diffable;\n");
    out.push_str("# regenerate with REGENERATE_ORACLE=1 cargo test --test vpux_wave6_oracle.\n");
    out.push_str("#\n");
    out.push_str("# 24-convert-ie-to-vpu-nce (wave 7 stage 2): a PROVEN corpus no-op on\n");
    out.push_str("# the substrate IR — every strategy op falls back to SW by the\n");
    out.push_str("# reference's own legality rules (the derivations in\n");
    out.push_str("# convert_ie_to_vpu_nce.rs + docs/vpux-wave7-nce-report.md); the\n");
    out.push_str("# stage line pins that no-op (a fire here re-pins this oracle).\n");
    for name in [
        "zdec2",
        "zattn-m4",
        "zattn-rope",
        "zattn-gqa-rot",
        "mnist-12",
    ] {
        let Some(mut ctx) = import_to_substrate(name) else {
            continue;
        };
        out.push_str(&format!("== {name}\n"));
        let mut line = String::new();
        for (n, c) in inventory(&ctx) {
            line.push_str(&format!("{n}={c} "));
        }
        out.push_str(&format!("00-imported: {line}\n"));
        for (sname, mut s) in stages() {
            s.run(&mut ctx, &PassContext::default())
                .unwrap_or_else(|e| panic!("{name}/{sname}: {e}"));
            let mut line = String::new();
            for (n, c) in inventory(&ctx) {
                line.push_str(&format!("{n}={c} "));
            }
            out.push_str(&format!("{sname}: {line}\n"));
        }
    }
    out
}

#[test]
fn oracle_matches_the_saved_characterization() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/vpux-wave6-oracle.txt");
    let current = build_characterization();
    if std::env::var("REGENERATE_ORACLE").is_ok() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &current).unwrap();
        eprintln!("regenerated {}", path.display());
        return;
    }
    let saved = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("oracle characterization missing ({e}) — regenerate it"));
    if saved != current {
        // print the diff region for the failure message
        let mut msg = String::from("oracle drift — the pinned inventories changed:\n");
        for (a, b) in saved.lines().zip(current.lines()) {
            if a != b {
                msg.push_str(&format!("  saved:  {a}\n  now:    {b}\n"));
            }
        }
        for extra in current.lines().skip(saved.lines().count()) {
            msg.push_str(&format!("  now:    {extra}\n"));
        }
        panic!("{msg}");
    }
}
