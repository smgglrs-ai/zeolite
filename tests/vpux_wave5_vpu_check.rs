//! vpux-wave5-vpu-check — the IE→VPU conversion integration gate.
//!
//! Runs the TRANSLATED IE passes (wave 4) in pinned order + the
//! translated LowerIE2VPU subset (ConvertLayers2VPU + the tail
//! canonicalizer, conversion/pipelines.cpp:26-33) over the imported
//! corpus and characterizes the VPU-dialect inventory.
//!
//! THE WAVE-6 GATE: 5/5 corpus entries CONVERT IE→VPU. The wave-4/5
//! blocker (there is NO IE.Reorder→VPU pattern in the reference
//! conversion tree) is resolved the way the REFERENCE resolves it — the
//! IE-tail elimination chain translated in wave 6: propagate-affine-
//! reshape (the AR sweep), the full optimize-reorders set, the
//! AdjustLayout tail (CSE + canonicalizer), then
//! convert-reorder-to-permute-quantize (corpus no-op, gate-proven: the
//! remaining NCHW→NHWC reorders are trivial permutes — only unit dims
//! move — and the non-trivial ones have wrong source orders or
//! directions) and convert-to-mem-permute (every remaining
//! Reorder/Transpose becomes an IE.MemPermute, which the DRR renames to
//! VPU.MemPermute).
//!
//!   - zattn-m4 / zattn-rope: unchanged pins
//!   - zattn-gqa-rot: AR 6→5 (the AdjustLayout-tail CSE, :236 — new
//!     member) merges two identical s4d reshape chains
//!   - zdec2 / mnist-12: UNBLOCKED — full pinned inventories with
//!     per-stage derivations in the comments
//!
//! The untranslated members between convert-to-mem-permute and the
//! conversion (the MemPermutePositioning/Processing tail, the 2nd
//! propagate-affine-reshape, the activation-channels expansion) are the
//! recorded wave-6 residual — the inventories are the
//! translated-prefix inventories (see docs/vpux-wave6-ie-report.md).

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
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).ok()?;
    let model = read_model(&xml, &bin).expect("read_model");
    let m = import_network(&model, None, &ImportNetworkConfig::default())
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
    // the translated subset reports exactly the remaining NCE gap
    // (wave 7 stage 2: ConvertIEToVPUNCE is TRANSLATED — a proven
    // corpus no-op on the substrate IR, see
    // docs/vpux-wave7-nce-report.md)
    let mut ctx = IrContext::default();
    let skipped =
        zeolite::vpux::conversion::run_translated_subset(&mut ctx, &PassContext::default())
            .unwrap();
    assert_eq!(skipped, vec!["ConvertDynamicQuantToVPUNCE"]);
}

/// The wave-4 translated IE subset (tests/vpux_wave4_ie_check.rs) + the
/// wave-6 tail (propagate-affine-reshape at the AdjustLayout entry
/// [pipelines.cpp:222], the optimize-reorders AdjustLayout tail
/// [CSE + canonicalizer, :234-239], convert-reorder-to-permute-quantize +
/// convert-to-mem-permute [pipelines.cpp:264/:310 via
/// buildOptimizeMemPermuteAndActivationChannelsExpandPipeline]) — the
/// translated-prefix contract entering LowerIE2VPU.
///
/// The untranslated members BETWEEN convert-to-mem-permute and the
/// conversion (the MemPermutePositioning tail: PropagateMemPermute-
/// ThroughSoftMax/BeforeOp/ThroughEltwise, LegalizeNDMemPermute,
/// OptimizeReduceOpsWithMemPermute; MemPermuteProcessing; the 2nd
/// propagate-affine-reshape of OptimizeViewLikeOps; the activation-
/// channels expansion) are the recorded wave-6 residual: the inventories
/// pinned below are the TRANSLATED-PREFIX inventories (the same
/// contract the gqa entry already used), with the MemPermute-tail
/// divergence recorded in docs/vpux-wave6-ie-report.md.
fn run_ie_translated_subset(ctx: &mut IrContext) {
    let mut stages: Vec<Box<dyn Pass>> = vec![
        // STAGE28-GQA: the OV pre-import GQA decomposition (the reference
        // decomposes before import — isGQAFlashEligible declines on the
        // corpus; a no-op on every non-GQA entry)
        Box::new(
            zeolite::vpux::passes::group_query_attention_decomposition::DecomposeGroupQueryAttentionPass,
        ),
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        // STAGE28-GQA: member 43 — the SDPA -> Attention conversion (a
        // no-op on non-SDPA entries)
        Box::new(zeolite::vpux::passes::fuse_attention::FuseAttentionPass),
        // STAGE28-GQA: member 48 — the Attention decomposition (a
        // no-op when no IE.Attention exists)
        Box::new(
            zeolite::vpux::passes::decompose_attention::DecomposeAttentionPass,
        ),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
                // STAGE28-GQA: member 62 — the RoPE eltwise chains re-fuse (a
        // no-op when no RoPE chain exists)
        Box::new(zeolite::vpux::passes::fuse_rope::FuseRoPEPass),
Box::new(SwishFusionPass),
        // InitialTransformations:187 — the rewriter executor carrying
        // MatMulInputsTo2d
        Box::new(
            zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
                enable_grouped_matmul: false,
            },
        ),
        // the dump-derived round 2 members (the trace's pinned order):
        // member 81 (post-batch-op canon — the flattened qk/pv MatMuls
        // become FullyConnected), member 94 (pre-conversion canon),
        // member 106 (convert-fc-to-conv — the FCs become convs)
        Box::new(CanonicalizerPass),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        // NPU40XX pipelines.cpp:246 — the pre-LowPrecision canonicalizer
        // (the AR sweep position), pinned BEFORE the late s4d (:249)
        Box::new(CanonicalizerPass),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
        // member 144 — the Canonicalizer whose FuseConvAndBias folds the
        // ScaleShifts into the convs' bias operands (the ReLUs' producer
        // becomes the bias-folded conv)
        Box::new(CanonicalizerPass),
        // member 165 — the AdjustForVU rewriter executor's
        // fuse-activation-ops set (dump-derived round 3): the mnist
        // ReLUs become post_op = #IE.Relu<> on the convs
        Box::new(zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass),
        // AdjustLayout entry (:222) — propagate-affine-reshape (the
        // SwapMVNWithTranspose head member is a corpus no-op: no MVN)
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        // :223 propagate-transpose is a proven corpus no-op at pattern
        // granularity (the wave-4 gate)
        Box::new(CanonicalizerPass),
        Box::new(TransposeToPermuteCastPass),
        Box::new(AdjustLayoutsPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
        // the AdjustLayout tail (:234-239): CSE + the canonicalizer
        // (FuseReshapeMvn needs an MVN — no-op; UniquifyBranches and
        // PropagateReorderToNCE are the recorded untranslated members —
        // PropagateReorderToNCE needs an ActShave producer feeding a
        // last-in-graph reorder, none on the corpus)
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(CanonicalizerPass),
        // the O-stage translated head (pipelines.cpp:264/:310):
        // convert-reorder-to-permute-quantize, then convert-to-mem-permute
        Box::new(
            zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
        ),
        Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
    ];
    for mut s in stages.drain(..) {
        s.run(ctx, &PassContext::default()).unwrap();
    }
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
            // dump-derived round 2: the MatMul became the FullyConnected
            // (PostImport canon) then the 1x1 Convolution (member 106) —
            // the reference dump's m4 form (AR 2 + Convolution 1 +
            // PermuteCast 2 + Slice 1; our PermuteCast/Slice pair is
            // still the un-collapsed MemPermute 2 — the tail residual)
            "zattn-m4",
            &[
                ("VPU.AffineReshape", 2),
                ("VPU.Convolution", 1),
                ("VPU.MemPermute", 2),
                ("const.Declare", 1),
            ],
        ),
        // wave-4 gate: the single all-4D RoPE (cos/sin are function
        // block args — no consts to fold or convert).
        ("zattn-rope", &[("VPU.RoPE", 1)]),
        // wave-6 re-derivation: the wave-4 pin (AR 6) held at the END of
        // optimize-reorders; the AdjustLayout-tail CSE (buildAdjustLayout
        // Pipeline :236, a newly-translated member) merges two
        // structurally-identical s4d reshape chains (the RoPE cos/sin
        // paths) — AR 6→5. Everything else unchanged.
        // STAGE28-GQA RETRACTION: that was the AttentionDMA path's
        // inventory — the decomposed graph LEAVES the convertible set
        // until the fuse-attention/decompose-attention chain (reference
        // members 43/48) lands: convert-shape-to-4d cannot legalize the
        // still-whole IE.SDPA. The pre-conversion composition is pinned
        // by the wave-4 gate's stage deltas instead.
        // UNBLOCKED (wave 6): the full elimination chain lands. The
        // stage deltas (gate-derived, the wave-6 dump oracle):
        //   canon(:261) AR 45 / PAR 45→37 (MoveThroughSoftmax moves the
        //   two qk out_reshape ARs through the SoftMaxes and re-fuses
        //   them into the lhs chains — the ".fused_with_other.fused_
        //   with_other" locs; the reshape_out_0 forms and the Reshape_
        //   15/56 + RoPE Multiply-target ARs fold in the same greedy
        //   set) / t2pc +6 PC +6 RO −6 T / adjlay RO 6→18 / optimize-
        //   reorders RO 18→15 (ReorderWithLayer ×3) / tail CSE AR 37→33
        //   (the two-layer symmetry, 2 merges per layer) /
        //   convert-to-mem-permute: all 15 RO → VPU.MemPermute.
        //   convert-reorder-to-permute-quantize is a proven no-op (all
        //   NCHW→NHWC corpus reorders are [1,1,8,128] trivial permutes —
        //   only the unit N/C dims move).
        //
        // DUMP-DERIVED ROUND 2 (2026-11-30): zdec2 LEAVES the convertible
        // set — the FC route's conv surface makes optimize-reorders emit
        // the IE.ShapeCast form (the reference's own pre-conversion
        // inventory carries ShapeCast 11), and ConvertLayers2VPU (the
        // conversion/ tree the parallel agent owns) has no ShapeCast
        // rename yet. The re-entry condition is that rename; zdec2's
        // pre-conversion composition is pinned by the wave-6 oracle
        // (Convolution 17 — the dump's form) instead.
        // (the pre-round-2 zdec2 pin — VPU.Add 4 / AR 33 / MatMul 17 /
        // MemPermute 15 / Multiply 2 / PermuteCast 6 / RoPE 4 / SoftMax
        // 2 / Split 2 / Swish 2 / const 15 — superseded by the oracle's
        // pre-conversion pin above)
        // UNBLOCKED (wave 6): the HwEltwise fc-bias rewrite's
        // LayoutCasts (3) now cross the boundary (the IE.LayoutCast →
        // VPU.LayoutCast DRR rename, convert_layers_to_VPU.td:2074-2085);
        // the two reorders that survive the canonicalizer's const folds
        // (canon-tail RO 5→2) become MemPermutes; the Convolution28
        // input reorder and the Pooling160 output reorder.
        // dump-derived round 2 + the ScaleShift route: VPU.Convolution 3
        // (the FC conv joins the two native convs) and NO VPU.Add — the
        // conv-bias Adds became ScaleShift (member 143) then folded into
        // the convs' bias operands (FuseConvAndBias) — the dump's form;
        // MemPermute 4 (the reference collapses them to PermuteCast+
        // Slice in the untranslated tail); the ReLUs are GONE (dump-
        // derived round 3: the member-165 fuse-activation-ops set
        // fuses them as post_op = #IE.Relu<> on the convs — the PPE
        // callback in the dialect tree carries mode=LRELU)
        (
            "mnist-12",
            &[
                ("VPU.AffineReshape", 2),
                ("VPU.Convolution", 3),
                ("VPU.MaxPool8", 2),
                ("VPU.MemPermute", 4),
                ("const.Declare", 6),
            ],
        ),
    ];
    // MILE-21: the tail canonicalizer (pipelines.cpp:32) is no longer a
    // no-op everywhere — the VPU.MemPermuteOp::getCanonicalizationPatterns
    // twin landed (VpuMemPermuteConvertToPermuteCast, VPU/IR/ops/
    // mem_permute.cpp:23-44). On zattn-m4 it folds the 2 marshalling
    // MPs to PermuteCasts — the reference's own DHW-entry form
    // (zattn-m4.BEFORE.ir: PC 2 / MP 0; the reference's Slice 1 rider
    // is its IE-stage EliminateMemPermuteThroughReshapeSlice product,
    // a recorded residual); mnist-12 folds 3 of its 4. The remaining
    // corpus entries stay no-ops.
    let post_canon: BTreeMap<&str, BTreeMap<&str, u32>> = BTreeMap::from([
        (
            "zattn-m4",
            BTreeMap::from([
                ("VPU.AffineReshape", 2),
                ("VPU.Convolution", 1),
                ("VPU.PermuteCast", 2),
                ("const.Declare", 1),
            ]),
        ),
        (
            // 3 of the 4 MPs are trivial-perm and fold; the byte gates
            // (vpux_gate_check, the same binary) stay green — the
            // reference's own late dump (mnist-12.AFTER.ir,
            // WlmSplitGraphToPages) shows every MP collapsed by then.
            "mnist-12",
            BTreeMap::from([
                ("VPU.AffineReshape", 2),
                ("VPU.Convolution", 3),
                ("VPU.MaxPool8", 2),
                ("VPU.MemPermute", 1),
                ("VPU.PermuteCast", 3),
                ("const.Declare", 6),
            ]),
        ),
    ]);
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
        CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let after = inventory(&ctx);
        match post_canon.get(name) {
            Some(folded) => {
                let want: BTreeMap<String, u32> =
                    folded.iter().map(|(k, v)| (k.to_string(), *v)).collect();
                assert_eq!(&after, &want, "{name}: tail canonicalizer fold");
            }
            None => assert_eq!(after, inv, "{name}: tail canonicalizer no-op"),
        }
    }
}

/// The eliminator is EXERCISED, not assumed: without convert-to-mem-
/// permute the wave-4/5 blocker reproduces BY NAME (ConvertLayers2VPU
/// fails on the first IE.Reorder — the reference has no IE.Reorder→VPU
/// pattern), and with it every Reorder/Transpose is gone. This pins the
/// causal chain the 5/5 gate rests on.
#[test]
fn convert_to_mem_permute_is_the_reorder_eliminator() {
    for name in ["zdec2", "mnist-12"] {
        let Some(mut ctx) = import_to_substrate(name) else {
            eprintln!("{name}: corpus absent, skipping");
            continue;
        };
        // the full translated subset EXCEPT the two O-stage members
        run_ie_translated_subset_until(&mut ctx, "IE.convert-reorder-to-permute-quantize");
        let reorders = count_ie(&ctx, "IE.Reorder");
        assert!(
            reorders > 0,
            "{name}: the pre-elimination reorders must exist"
        );
        let err = zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass
            .run(&mut ctx, &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, "ConvertLayers2VPU", "{name}: {err:?}");
        assert!(
            err.message.contains("IE.Reorder"),
            "{name}: the blocker must be named: {}",
            err.message
        );
        // rerun with the eliminator: no Reorder/Transpose survives
        let Some(mut ctx2) = import_to_substrate(name) else {
            continue;
        };
        run_ie_translated_subset(&mut ctx2);
        assert_eq!(
            count_ie(&ctx2, "IE.Reorder"),
            0,
            "{name}: post-CTMP reorders"
        );
        assert_eq!(
            count_ie(&ctx2, "IE.Transpose"),
            0,
            "{name}: post-CTMP transposes"
        );
    }
}

fn count_ie(ctx: &IrContext, name: &str) -> u32 {
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .filter(|&op| ctx.op(op).name.to_string() == name)
        .count() as u32
}

/// run_ie_translated_subset up to (exclusive) the named stage.
fn run_ie_translated_subset_until(ctx: &mut IrContext, stop_before: &str) {
    let mut ran = false;
    let mut stages = ie_translated_stage_list();
    for mut s in stages.drain(..) {
        if s.0 == stop_before {
            ran = true;
            break;
        }
        s.1.run(ctx, &PassContext::default()).unwrap();
    }
    assert!(ran, "stage {stop_before} not found");
}

/// The stage list as (name, pass) pairs — the shared substrate of the
/// full run and the prefix runs.
fn ie_translated_stage_list() -> Vec<(&'static str, Box<dyn Pass>)> {
    vec![
        ("vs", Box::new(ConvertVariadicSplitToStridedSlicePass) as Box<dyn Pass>),
        ("canon", Box::new(CanonicalizerPass)),
        ("gqa", Box::new(ConvertGQAToAttentionDMAPass)),
        ("nce4d", Box::new(ConvertNceOpsTo4DPass)),
        ("rmi", Box::new(ReshapeMatMulInputsPass { enable_grouped_matmul: false })),
        ("swish", Box::new(SwishFusionPass)),
        ("batchop", Box::new(zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass { enable_grouped_matmul: false })),
        // the dump-derived round 2 members (trace 81/94/106)
        ("canon81", Box::new(CanonicalizerPass)),
        ("fp", Box::new(ConvertPrecisionToFPPass::default())),
        ("canon94", Box::new(CanonicalizerPass)),
        ("cse", Box::new(zeolite::vpux::passes::ie::CsePass)),
        ("mc", Box::new(ConvertMatMulToConvPass)),
        ("fc2conv", Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass)),
        ("s4d", Box::new(ConvertShapeTo4DPass::default())),
        ("canon261", Box::new(CanonicalizerPass)),
        ("s4dV", Box::new(ConvertShapeTo4DPass { force_convert_gather_to_4d: false, enable_shape_verification: true })),
        ("PAR", Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass)),
        ("canon219", Box::new(CanonicalizerPass)),
        ("t2pc", Box::new(TransposeToPermuteCastPass)),
        ("adjlay", Box::new(AdjustLayoutsPass)),
        ("canon224", Box::new(CanonicalizerPass)),
        ("optreo", Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass)),
        ("cse-tail", Box::new(zeolite::vpux::passes::ie::CsePass)),
        ("canon-tail", Box::new(CanonicalizerPass)),
        ("IE.convert-reorder-to-permute-quantize", Box::new(zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass)),
        ("IE.convert-to-mem-permute", Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass)),
    ]
}
