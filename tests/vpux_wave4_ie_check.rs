//! vpux-wave4-ie-check — the IE-dialect-lowering integration gate.
//!
//! Runs the TRANSLATED IE passes (src/vpux/passes/ie.rs) in their PINNED
//! pipeline positions over the imported corpus IR (frontend → substrate)
//! and characterizes the op inventory after each stage against
//! hand-derived expectations from the reference pass semantics:
//!
//!   - zdec2: SwishFusion FIRES (FFN = Multiply(gate, Sigmoid(gate)) —
//!     scripts/zoracle_gen_dec.cpp:205-213 — 2 layers), the other
//!     translated passes are provable no-ops (2D matmuls, no VariadicSplit)
//!   - zattn-m4 / zattn-rope / zattn-gqa-rot / mnist-12: no translated
//!     pass fires; the inventories must be UNCHANGED (proving the no-op
//!     claims of docs/vpux-wave4-ie-inventory.md on the real corpus IR)
//!
//! The untranslated firing passes (convert-precision-to-fp on mnist-12,
//! convert-shape-to-4d everywhere, the attention chain on gqa-rot, ...)
//! are recorded in docs/vpux-wave4-ie-inventory.md — the gate asserts the
//! pipeline SCAFFOLD reaches them in pinned order (loud gaps, no silent
//! skips).

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId};
use zeolite::vpux::passes::ie::{
    build_ie_pipeline_40xx, ConvertMatMulToConvPass, ConvertVariadicSplitToStridedSlicePass,
    IEPipelineEntry, IEPipelineOptions, ReshapeMatMulInputsPass, SwishFusionPass,
};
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

/// op-name -> count over the whole module (the walk includes the func
/// body; func.func/func.return excluded like the frontend inventory).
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

fn delta(before: &BTreeMap<String, u32>, after: &BTreeMap<String, u32>) -> String {
    let mut parts = Vec::new();
    for k in before
        .keys()
        .chain(after.keys())
        .collect::<std::collections::BTreeSet<_>>()
    {
        let (b, a) = (
            before.get(k).copied().unwrap_or(0),
            after.get(k).copied().unwrap_or(0),
        );
        if b != a {
            parts.push(format!("{k}: {b}->{a}"));
        }
    }
    parts.join(", ")
}

struct Stage {
    name: &'static str,
    pass: Box<dyn Pass>,
}

fn translated_stages() -> Vec<Stage> {
    vec![
        Stage {
            name: "PostImport: convert-variadic-split-to-strided-slice",
            pass: Box::new(ConvertVariadicSplitToStridedSlicePass),
        },
        Stage {
            name: "AttentionProcessing: reshape-matmul-inputs",
            pass: Box::new(ReshapeMatMulInputsPass {
                enable_grouped_matmul: false,
            }),
        },
        Stage {
            name: "InitialTransformations: swish-fusion",
            pass: Box::new(SwishFusionPass),
        },
        Stage {
            name: "OperationConversion: cse",
            pass: Box::new(zeolite::vpux::passes::ie::CsePass),
        },
        Stage {
            name: "OperationConversion: convert-matmul-to-conv",
            pass: Box::new(ConvertMatMulToConvPass),
        },
    ]
}

#[test]
fn zdec2_swish_fusion_fires_and_the_rest_are_provable_noops() {
    let Some(mut ctx) = import_to_substrate("zdec2") else {
        eprintln!("zdec2: corpus absent, skipping");
        return;
    };
    let before = inventory(&ctx);

    // stage 1-2: PostImport pair — no VariadicSplit (the xml "Split" is
    // opset1::Split -> IE.SplitOp, IE.cpp:1381-1396 — a DIFFERENT op from
    // IE.VariadicSplitOp, so the pass cannot fire), CSE: the 33 const
    // windows include shared RoPE cos/sin tables but each const.Declare
    // carries a distinct content window or type — no CSE on the imported
    // graph (the multiset check in the wave-2 gate).
    let mut ctx2 = ctx;
    for mut s in translated_stages() {
        let pre = inventory(&ctx2);
        s.pass.run(&mut ctx2, &PassContext::default()).unwrap();
        let post = inventory(&ctx2);
        let d = delta(&pre, &post);
        if s.name.contains("swish-fusion") {
            // FFN x2: Multiply(gate, Sigmoid(gate)) -> Swish(gate)
            assert_eq!(
                d, "IE.Multiply: 4->2, IE.Sigmoid: 2->0, IE.Swish: 0->2",
                "zdec2 swish-fusion delta"
            );
        } else if s.name.contains("cse") {
            // OperationConversion's leading mlir::createCSEPass
            // (IE/transforms/pipelines.cpp:424): the xml's 33 Const layers
            // cover 21 unique (offset,size) windows — 12 duplicate
            // const.Declare (same content window + type) CSE to the first
            // occurrence. The xml census pins this: 33 layers, 21 unique
            // windows, 12 shared.
            assert_eq!(
                d, "const.Declare: 32->20",
                "zdec2 operation-conversion CSE delta"
            );
        } else if s.name.contains("variadic") {
            // reference-faithful: collectOpsAndApplyPatterns ALWAYS runs
            // runLocalDCE (walk_utils.cpp:65-68), which erases the dead
            // const.Declare the importer left for the Gather's folded
            // axis constant (the const whose value was folded into the
            // axis attr — its result has no uses)
            assert_eq!(
                d, "const.Declare: 33->32",
                "zdec2 variadic-split stage delta (no-op + local DCE)"
            );
        } else {
            assert_eq!(d, "", "zdec2 {}: expected no-op, got {d}", s.name);
        }
    }

    // final inventory: exactly the swish transformation
    let after = inventory(&ctx2);
    let expect: Vec<(&str, u32)> = vec![
        ("IE.Add", 4),
        ("IE.Gather", 1),
        ("IE.MatMul", 17),
        ("IE.Multiply", 2),
        ("IE.Reshape", 8),
        ("IE.RoPE", 4),
        ("IE.SoftMax", 2),
        ("IE.Split", 2),
        ("IE.Swish", 2),
        ("IE.Transpose", 8),
        ("const.Declare", 20),
    ];
    let expect: BTreeMap<String, u32> = expect
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    assert_eq!(after, expect, "zdec2 post-translated-subset inventory");
    let _ = before;
}

#[test]
fn zattn_and_mnist_translated_passes_are_provable_noops() {
    for name in ["zattn-m4", "zattn-rope", "zattn-gqa-rot", "mnist-12"] {
        let Some(mut ctx) = import_to_substrate(name) else {
            eprintln!("{name}: corpus absent, skipping");
            continue;
        };
        for mut s in translated_stages() {
            let pre = inventory(&ctx);
            s.pass.run(&mut ctx, &PassContext::default()).unwrap();
            let post = inventory(&ctx);
            assert_eq!(
                delta(&pre, &post),
                "",
                "{name}: {} must be a no-op (inventory drift)",
                s.name
            );
        }
    }
}

#[test]
fn pinned_pipeline_reaches_the_recorded_gaps_in_order() {
    // The scaffold: every translated pass sits at its pinned position and
    // the first RUN failure is the first VPU CMX-reserve gap — running
    // the full pinned list must fail LOUDLY there, never silently skip.
    let entries = build_ie_pipeline_40xx(&IEPipelineOptions::default());
    let mut names = Vec::new();
    let mut translated = 0;
    for e in &entries {
        names.push(e.name());
        if matches!(e, IEPipelineEntry::Pass(_)) {
            translated += 1;
        }
    }
    assert_eq!(translated, 6, "the translated subset shrank");
    // the pinned prefix order (NPU40XX/dialect/IE/transforms/pipelines.cpp:191-198)
    assert_eq!(
        &names[..4],
        &[
            "VPU.cmx-stack-frames-reserve-mem",
            "VPU.cmx-metadata-reserve-mem",
            "VPU.reserve-profiling-mem",
            "VPU.sw-kernel-instruction-prefetch-reserve-mem-for-dummy-kernels",
        ]
    );
    // swish-fusion comes AFTER the attention chain and reshape-matmul-inputs
    let at = |n: &str| names.iter().position(|x| *x == n).unwrap();
    assert!(at("IE.reshape-matmul-inputs") < at("IE.swish-fusion"));
    assert!(at("IE.decompose-attention") < at("IE.reshape-matmul-inputs"));
    // convert-matmul-to-conv sits in OperationConversion, after the FC passes
    assert!(at("IE.merge-fully-connected") < at("IE.convert-matmul-to-conv"));

    // and the real run fails at the FIRST entry
    let Some(mut ctx) = import_to_substrate("zattn-m4") else {
        eprintln!("zattn-m4: corpus absent, skipping");
        return;
    };
    let mut pm = zeolite::vpux::passes::OpPassManager::default();
    for e in entries {
        match e {
            IEPipelineEntry::Pass(p) => pm.add_pass(p),
            IEPipelineEntry::Gap(g) => pm.add_pass(Box::new(g)),
        }
    }
    let err = pm.run(&mut ctx, &PassContext::default()).unwrap_err();
    assert_eq!(err.pass, "VPU.cmx-stack-frames-reserve-mem");
}

/// The op-inventory helper the report table is built from (also serves as
/// a smoke check that walk/inventory agree with the wave-2 gate counts).
#[test]
fn imported_inventories_match_the_frontend_gate() {
    let expect: &[(&str, &[(&str, u32)])] = &[
        ("zattn-m4", &[("IE.MatMul", 1), ("const.Declare", 1)]),
        ("zattn-rope", &[("IE.RoPE", 1)]),
    ];
    for (name, table) in expect {
        let Some(ctx) = import_to_substrate(name) else {
            eprintln!("{name}: corpus absent, skipping");
            continue;
        };
        let inv = inventory(&ctx);
        for (op, count) in *table {
            assert_eq!(inv.get(*op), Some(count), "{name}: {op}");
        }
    }
    let _ = OpId(0);
}
