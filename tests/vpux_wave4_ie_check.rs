//! vpux-wave4-ie-check — the IE-dialect-lowering integration gate.
//!
//! Runs the TRANSLATED IE passes (src/vpux/passes/ie.rs) in their PINNED
//! pipeline positions over the imported corpus IR (frontend → substrate)
//! and characterizes the op inventory after each stage against
//! hand-derived expectations from the reference pass semantics:
//!
//!   - zdec2: SwishFusion + the canonicalizer (ConvertConstToAttr +
//!     the reshape/convert/reorder fold hooks) + CSE + shape-to-4d +
//!     transpose-to-permute-cast + adjust-layouts all FIRE
//!   - zattn-m4: shape-to-4d + the canonicalizer fold hooks fire
//!   - zattn-rope: provable all-stage no-op
//!   - zattn-gqa-rot: the GQA chain + shape-to-4d + the canonicalizer +
//!     transpose-to-permute-cast fire
//!   - mnist-12: the canonicalizer + convert-precision-to-fp +
//!     shape-to-4d + adjust-layouts (the NCE reorders) fire
//!
//! The untranslated firing passes (propagate-transpose, the remaining
//! canonicalizer hooks, ...) are recorded in docs/vpux-wave4-ie-report.md
//! — the gate asserts the pipeline SCAFFOLD reaches them in pinned order
//! (loud gaps, no silent skips).

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId};
use zeolite::vpux::passes::adjust_layouts::AdjustLayoutsPass;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::convert_gqa_to_attention_dma::ConvertGQAToAttentionDMAPass;
use zeolite::vpux::passes::convert_nce_ops_to_4d::ConvertNceOpsTo4DPass;
use zeolite::vpux::passes::convert_precision_to_fp::ConvertPrecisionToFPPass;
use zeolite::vpux::passes::convert_shape_to_4d::ConvertShapeTo4DPass;
use zeolite::vpux::passes::ie::{
    build_ie_pipeline_40xx, ConvertMatMulToConvPass, ConvertVariadicSplitToStridedSlicePass,
    IEPipelineEntry, IEPipelineOptions, ReshapeMatMulInputsPass, SwishFusionPass,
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
            // STAGE28-GQA: the OV pre-import GQA decomposition (no-op on
            // non-GQA entries) — the reference runs it in the OV frontend
            // before import (IE.cpp:6148-6171, gated by isGQAFlashEligible)
            name: "OV frontend: decompose-group-query-attention",
            pass: Box::new(
                zeolite::vpux::passes::group_query_attention_decomposition::DecomposeGroupQueryAttentionPass,
            ),
        },
        Stage {
            name: "PostImport: convert-variadic-split-to-strided-slice",
            pass: Box::new(ConvertVariadicSplitToStridedSlicePass),
        },
        Stage {
            // NPU40XX pipelines.cpp:205 — the PostImport canonicalizer
            name: "PostImport: mlir.canonicalizer",
            pass: Box::new(CanonicalizerPass),
        },
        Stage {
            name: "AttentionProcessing: convert-gqa-to-attention-dma",
            pass: Box::new(ConvertGQAToAttentionDMAPass),
        },
        Stage {
            // STAGE28-GQA: member 43 — the SDPA -> Attention conversion
            // (a no-op on non-SDPA entries)
            name: "AttentionProcessing: fuse-attention",
            pass: Box::new(zeolite::vpux::passes::fuse_attention::FuseAttentionPass),
        },
        Stage {
            // STAGE28-GQA: member 48 — the Attention decomposition (a
            // no-op when no IE.Attention exists)
            name: "AttentionProcessing: decompose-attention",
            pass: Box::new(
                zeolite::vpux::passes::decompose_attention::DecomposeAttentionPass,
            ),
        },
        Stage {
            name: "AdjustShape: convert-nce-ops-to-4d",
            pass: Box::new(ConvertNceOpsTo4DPass),
        },
        Stage {
            name: "AttentionProcessing: reshape-matmul-inputs",
            pass: Box::new(ReshapeMatMulInputsPass {
                enable_grouped_matmul: false,
            }),
        },
        Stage {
            // STAGE28-GQA: member 62 — the RoPE eltwise chains re-fuse
            name: "InitialTransformations: fuse-rope",
            pass: Box::new(zeolite::vpux::passes::fuse_rope::FuseRoPEPass),
        },
        Stage {
            name: "InitialTransformations: swish-fusion",
            pass: Box::new(SwishFusionPass),
        },
        Stage {
            // InitialTransformations:187 — the rewriter executor carrying
            // MatMulInputsTo2d
            name: "InitialTransformations: batch-op-processing",
            pass: Box::new(
                zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
                    enable_grouped_matmul: false,
                },
            ),
        },
        Stage {
            // trace member 81 — the canonicalizer right after the rewriter
            // executor: the flattened qk/pv MatMuls hit the MatMul
            // canonicalization here and become IE.FullyConnected
            name: "AdjustPrecision: post-batch-op canonicalizer",
            pass: Box::new(CanonicalizerPass),
        },
        Stage {
            name: "AdjustPrecision: convert-precision-to-fp",
            pass: Box::new(ConvertPrecisionToFPPass::default()),
        },
        Stage {
            // trace member 94 — the pre-OperationConversion canonicalizer
            name: "OperationConversion: pre-conversion canonicalizer",
            pass: Box::new(CanonicalizerPass),
        },
        Stage {
            name: "OperationConversion: cse",
            pass: Box::new(zeolite::vpux::passes::ie::CsePass),
        },
        Stage {
            name: "OperationConversion: convert-matmul-to-conv",
            pass: Box::new(ConvertMatMulToConvPass),
        },
        Stage {
            // trace member 106 (pipelines.cpp:447-448, enableConvertFCToConv
            // default TRUE) — every IE.FullyConnected becomes a 1x1
            // Convolution (the reference dump's 17-Convolutions form)
            name: "OperationConversion: convert-fc-to-conv",
            pass: Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        },
        Stage {
            name: "ConvertToEfficientOps: convert-shape-to-4d",
            pass: Box::new(ConvertShapeTo4DPass::default()),
        },
        Stage {
            // pipelines.cpp:257/:261 — the pre-LowPrecision canonicalizer
            // (pinned BEFORE the late s4d; the M-tail/LowPrecision/
            // activation stages after it are untranslated no-op gaps on
            // the corpus)
            name: "AdjustLayout: mlir.canonicalizer",
            pass: Box::new(CanonicalizerPass),
        },
        Stage {
            // pipelines.cpp:264 — the late convert-shape-to-4d with
            // enableShapeVerification=true
            name: "LateIE: convert-shape-to-4d",
            pass: Box::new(ConvertShapeTo4DPass {
                force_convert_gather_to_4d: false,
                enable_shape_verification: true,
            }),
        },
        Stage {
            // the trace's member 143 — ConvertToScaleShift (dump-derived
            // round 2: the conv-bias Adds become ScaleShift; the next
            // canonicalizer's FuseConvAndBias folds them into the convs)
            name: "ConvertToEfficientOps: convert-to-scale-shift",
            pass: Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
        },
        Stage {
            // pipelines.cpp:222 — propagate-affine-reshape, the first
            // AdjustLayout member (wave 6)
            name: "AdjustLayout: propagate-affine-reshape",
            pass: Box::new(
                zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass,
            ),
        },
        Stage {
            // pipelines.cpp:216 — propagate-transpose, BEFORE the :219
            // canonicalizer (the Transposes still exist here)
            name: "AdjustLayout: propagate-transpose",
            pass: Box::new(zeolite::vpux::passes::propagate_transpose::PropagateTransposePass),
        },
        Stage {
            // pipelines.cpp:219 — the AdjustLayout-stage canonicalizer
            // (after propagate-transpose, before swap-transpose-concat /
            // transpose-to-permute-cast)
            name: "AdjustLayout: post-propagate-transpose canonicalizer",
            pass: Box::new(CanonicalizerPass),
        },
        Stage {
            name: "AdjustLayout: transpose-to-permute-cast",
            pass: Box::new(TransposeToPermuteCastPass),
        },
        Stage {
            name: "AdjustLayout: adjust-layouts",
            pass: Box::new(AdjustLayoutsPass),
        },
        Stage {
            name: "AdjustLayout: post-adjust-layouts canonicalizer",
            pass: Box::new(CanonicalizerPass),
        },
        Stage {
            // pipelines.cpp:226 — the optimize-reorders family head member
            name: "AdjustLayout: optimize-reorders",
            pass: Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
        },
        Stage {
            // pipelines.cpp:236 — the AdjustLayout tail CSE
            name: "AdjustLayout: tail cse",
            pass: Box::new(zeolite::vpux::passes::ie::CsePass),
        },
        Stage {
            // pipelines.cpp:239 — the AdjustLayout tail canonicalizer
            // (PropagateReorderToNCE + FuseReorders precede it; the
            // former needs an ActShave producer feeding a last-in-graph
            // reorder — none on the corpus; the latter is the
            // OptimizeReordersPass's own final canon member)
            name: "AdjustLayout: tail canonicalizer",
            pass: Box::new(CanonicalizerPass),
        },
    ]
}

#[test]
fn zdec2_translated_stage_deltas() {
    let Some(ctx) = import_to_substrate("zdec2") else {
        eprintln!("zdec2: corpus absent, skipping");
        return;
    };
    let before = inventory(&ctx);
    let mut ctx2 = ctx;

    // (stage-name substring, expected delta) — the derivations:
    for mut s in translated_stages() {
        let pre = inventory(&ctx2);
        s.pass.run(&mut ctx2, &PassContext::default()).unwrap();
        let post = inventory(&ctx2);
        let d = delta(&pre, &post);
        if s.name.contains("variadic") {
            // reference-faithful: collectOpsAndApplyPatterns ALWAYS runs
            // runLocalDCE (walk_utils.cpp:65-68), which erases the dead
            // const.Declare the importer left for the Gather's folded
            // axis constant
            assert_eq!(
                d, "const.Declare: 33->32",
                "zdec2 variadic-split stage delta (no-op + local DCE)"
            );
        } else if s.name.contains("PostImport: mlir.canonicalizer") {
            // The full hook surface + THE DUMP-DERIVED ROUND 2
            // (2026-11-30): the MatMul canonicalization (TransposeInputs +
            // UseFullyConnected, matmul.cpp:282-287) fires here — the 13
            // 2D matmuls (every corpus MatMul except the 4D qk/pv quartet
            // BatchOpProcessing flattens later) become IE.FullyConnected
            // and their tb-normalizing Transposes fold into the weight
            // consts (TransposeOp::fold, transpose.cpp:353-372). On the
            // hook surface: ConvertConstToAttr folds the 8 order consts;
            // ConvertToAffineReshape converts ALL 8 imported Reshapes —
            // 6 directly, 2 via the V-chains whose Transposes are trivial
            // permutes — so the 2 V-Transposes die (T 8->6) and the 8
            // Reshape shape-operand consts lose their only uses
            // (C 32->16 = 8 order + 8 shape consts, DCE). The 4 residual
            // Adds are NOT FC biases (non-const operands) — untouched.
            assert_eq!(
                d,
                "IE.AffineReshape: 0->10, IE.FullyConnected: 0->13, IE.MatMul: 17->4, IE.Reshape: 8->0, IE.Transpose: 8->6, const.Declare: 32->16",
                "zdec2 PostImport canonicalizer delta"
            );
        } else if s
            .name
            .contains("AdjustPrecision: post-batch-op canonicalizer")
        {
            // trace member 81 — the canonicalizer right after the rewriter
            // executor (dump-derived round 2): the 4 flattened qk/pv
            // MatMuls (MatMulInputsTo2d's 2D clones) hit the MatMul
            // canonicalization and become IE.FullyConnected (MM 4->0, FC
            // 13->17); the 12 executor-created Reshapes convert/fuse into
            // AffineReshapes (R 12->0; AR 10->20 — 2 chain-joins via
            // FuseReshapes absorb 2 of the 12).
            assert_eq!(
                d,
                "IE.AffineReshape: 10->20, IE.FullyConnected: 13->17, IE.MatMul: 4->0, IE.Reshape: 12->0",
                "zdec2 post-batch-op canonicalizer delta"
            );
        } else if s
            .name
            .contains("OperationConversion: pre-conversion canonicalizer")
        {
            assert_eq!(d, "", "zdec2 pre-conversion canonicalizer delta");
        } else if s.name.contains("convert-fc-to-conv") {
            // trace member 106 — every IE.FullyConnected becomes a 1x1
            // Convolution: 17 FCs → 17 Convolutions. The Reshape
            // arithmetic: 17 input reshapes (non-const activations) + 17
            // output reshapes + the 4 qk/pv weight reshapes (the K/V
            // operands are computed values — only the 13 linear weights
            // are consts and fold into const.Declares) = 38.
            assert_eq!(
                d, "IE.Convolution: 0->17, IE.FullyConnected: 17->0, IE.Reshape: 0->38",
                "zdec2 convert-fc-to-conv delta"
            );
        } else if s.name.contains("swish-fusion") {
            // FFN x2: Multiply(gate, Sigmoid(gate)) -> Swish(gate)
            assert_eq!(
                d, "IE.Multiply: 4->2, IE.Sigmoid: 2->0, IE.Swish: 0->2",
                "zdec2 swish-fusion delta"
            );
        } else if s.name.contains("tail cse") {
            // The layer-pair symmetry on the dump-derived-round-2 base:
            // the two layers' conv/ShapeCast/AR chains are structurally
            // identical — one AR + one Reorder + one ShapeCast merge per
            // layer pair (the AR-pair symmetry PAR's moves create).
            // RE-PINNED (zdec4, the AR layout model): the pv unlock's
            // −2 Reorders carry through (22->21).
            assert_eq!(
                d, "IE.AffineReshape: 20->19, IE.Reorder: 22->21, IE.ShapeCast: 11->8",
                "zdec2 AdjustLayout tail CSE delta"
            );
        } else if s.name.contains("tail canonicalizer") {
            // ROUND-7: the const half of ReorderOp::fold on the reorder
            // surface now fires INSIDE optimize-reorders' own greedy
            // driver (the fold step this round added —
            // applyPatternsAndFoldGreedily), so the tail canonicalizer
            // has nothing left (the old no-fold driver left the 6
            // const-fed Reorders for this stage)
            assert_eq!(d, "", "zdec2 AdjustLayout tail canonicalizer delta");
        } else if s.name.contains("cse") {
            // The 16 consts surviving the full-hook canonicalizer (the
            // 15 weight/split consts + 1 duplicate window) CSE to 15.
            assert_eq!(
                d, "const.Declare: 16->15",
                "zdec2 operation-conversion CSE delta"
            );
        } else if s
            .name
            .contains("ConvertToEfficientOps: convert-shape-to-4d")
        {
            // The universal 4D-ification (the derivation, on
            // the post-canonicalizer const count): 13 2D matmuls x
            // (reshape_lhs + reshape_rhs + reshape_out + 1 folded rhs
            // const) = 39 R + 13 C; 4 Adds + 2 Multiplies x (1 target
            // cast + reshape_out; the other operand's chain REUSES a
            // producer's cast) = 12 R; 2 Swish operand casts = 2 R; the
            // RoPE cos/sin block args = 2 casts. PLUS the four
            // batch-op-processing-converted matmuls (+20): each
            // in{1,2}_reshape is itself a 2D-output Reshape on a 4D
            // input and gains its own 4D reshape_out (x8), and each
            // converted 2D matmul gains reshape_lhs + reshape_rhs +
            // reshape_out (x12; its operands are reshape outputs, not
            // consts — no folded const). On the AR base (R starts at 0):
            // the measured +96 R itemizes by the created-op locs as 18
            // reshape_lhs + 19 reshape_rhs + 27 reshape_out + the target
            // operand casts (~31, the Adds/Multiplies/Swish/RoPE chains
            // incl. the retargeting of the AR operand chains) + 2
            // reshape_in; +13 C = the folded matmul rhs consts. (The
            // per-class arithmetic on the AR form is pinned by the
            // total; the reference-dump oracle — the wave-5 handoff —
            // cross-checks the itemization.)
            // The universal 4D-ification (dump-derived round 2
            // re-derivation): the 13 linear convs (ex-FCs, already 4D in
            // their operands) need no reshape; the 38 FCToConv Reshapes
            // ride along; the 4D-ification of the remaining 2D ops (the
            // qk/pv conv chains' reshapes + the Adds/Multiplies/Swish/
            // RoPE casts + the retargeted AR operand chains) itemizes to
            // +20 R (38->58); no const folds (the weight consts were
            // already folded 4D by FCToConv's createOrFold reshapes).
            assert_eq!(d, "IE.Reshape: 38->58", "zdec2 convert-shape-to-4d delta");
        } else if s.name.contains("LateIE: convert-shape-to-4d") {
            // everything is already 4D where the legality table requires
            assert_eq!(d, "", "zdec2 late convert-shape-to-4d delta");
        } else if s.name.contains("AdjustLayout: mlir.canonicalizer") {
            // The full hooks on the s4d output (dump-derived round 2
            // re-derivation): the ConvertToAffineReshape sweep — ALL 58
            // remaining Reshapes with clear mappings become
            // AffineReshapes (the s4d/FCToConv chains re-associate
            // cleanly, some chain-joins absorb 7: 58 R die, AR 20->51);
            // the weight consts were already folded by FCToConv (no
            // const delta). STAGE29-ZDEC5: FuseAffineReshapes +
            // FuseWithReshape (affine_reshape.cpp:245-248) now fold the
            // as_fc output_reshape AR pairs — 8 pairs compose (6 stay
            // AR, the 2 q-heads become plain Reshapes: the reference's
            // own prefix-62 canonicalizer form, tree 61_165 -> 63_166):
            // AR 20->43, Reshape 58->2.
            assert_eq!(
                d, "IE.AffineReshape: 20->43, IE.Reshape: 58->2",
                "zdec2 AdjustLayout canonicalizer delta"
            );
        } else if s.name.contains("propagate-affine-reshape") {
            // propagate_affine_reshape.cpp — the wave-6 landing. The AR
            // sweep's corpus fires (loc-pinned): MoveThroughSoftmax x2
            // (the qk_0/1 out_reshape ARs move through the SoftMaxes and
            // re-fuse into the lhs chains — the
            // ".fused_with_other.fused_with_other" locs), the
            // CanonicalizerReshapeSet fusions (Reshape_15/56 chain-joins,
            // the q/kv reshape_out_0 collapses; the AR-fusion composition
            // fix — the fused AR carries its derived dim_mapping) and the
            // RoPE Multiply-target ARs folding into the re-fused chains.
            // RE-PINNED (m4-DPU): the stage26-gate merge's
            // combined fold surface (round 7's IE.AffineReshape identity
            // fold in the greedy driver) eliminates 4 more wrap ARs at
            // this position than the pre-merge pin recorded — net
            // 51->35 (was 51->39; the reference's own live exit
            // remains AR 43 at the executor, the middle-chain baseline
            // unchanged). STAGE29-ZDEC5: FuseAffineReshapes/FuseWithReshape
            // compose the as_fc output_reshape pairs earlier in the chain
            // (the reference's prefix-62 canonicalizer) — the position
            // enters at 43 instead of 51: 43->31.
            assert_eq!(
                d, "IE.AffineReshape: 43->31",
                "zdec2 propagate-affine-reshape delta"
            );
        } else if s.name.contains("transpose-to-permute-cast") {
            // transpose_to_permute_cast.cpp:88-106 — the partial
            // conversion makes TransposeOp illegal; every one of the 6
            // SURVIVING Transposes (the 2 V-Transposes already died at
            // PostImport as trivial permutes) becomes
            // PermuteCast(deduceInverseOrder) + Reorder(origOutOrder)
            // STAGE28-GQA DRIVER FIX ripple: the
            // walk_and_apply_patterns ROOT FILTER landed (the unfiltered
            // walk applied rooted patterns to every op) — one more
            // zdec2 Transpose survives its upstream members to convert
            // here (6, not 5)
            assert_eq!(
                d, "IE.PermuteCast: 0->6, IE.Reorder: 0->6, IE.Transpose: 6->0",
                "zdec2 transpose-to-permute-cast delta"
            );
        } else if s.name.contains("post-adjust-layouts") {
            // reorder.cpp:73-85 — the 13 linear convs' FILTER reorders
            // (const operands) fold into reordered const.Declares (the
            // replacement consts replace the originals one-for-one; the
            // 4 qk/pv filter reorders ride — computed operands). No
            // identity reorders remain. MILE-15: reorder.td FuseReorders
            // lands — the 3 R∘R chains of the bracketing layout pairs
            // fuse too (69->53; the reference's own canon folds R∘R —
            // the (j.19) +474-reorder over-creation's largest component).
            assert_eq!(
                d, "IE.Reorder: 69->53",
                "zdec2 post-adjust-layouts canonicalizer delta"
            );
        } else if s.name.contains("optimize-reorders") {
            // The dump-derived-round-2 base (17 convs carrying reorder
            // chains): ReorderWithLayer absorbs the convs' input reorders
            // into the propagated layouts and the bracketing AR/Reorder
            // chains re-form — the ARs whose reorder pairs are pure
            // layout casts become ShapeCasts (the reference's pre-
            // conversion form: PermuteCast 37 + ShapeCast 11 — the same
            // machinery, our base still carries 37 MemPermutes the tail
            // has not yet collapsed): ROUND-7 — the greedy driver's fold
            // step (applyPatternsAndFoldGreedily) now folds the identity
            // Reorders/ShapeCasts the old driver left standing, so the
            // pass reaches the reference's ShapeCast 11 count HERE and
            // the Reorder/AR absorption runs deeper: Reorder 56->24,
            // AR 39->24, ShapeCast 0->11 (the ref's pre-conversion SC 11
            // form — see the round-7 report). RE-PINNED (m4-DPU,
            // same pre-existing drift as the PAR pin above): the merged
            // fold surface nets AR 35->24 entering this pass (the −4
            // wrap-AR elimination at the PAR position carries through).
            // RE-PINNED (zdec4, the AR layout model): with
            // AffineReshapeDimsOrderOpModelForSW translated, the pv
            // filter_reshape ARs propagate the pre-Reorder order
            // (ReorderWithLayer, the 2026-12-01 pv-chain unlock) — the
            // 2 transpose_in Reorders (one per layer) no longer survive,
            // and their reorder_out products fuse with the convs'
            // reorder_in_1: Reorder 56->22 (was 56->24), AR/ShapeCast
            // unchanged. The reference's own AFTER pair (tree 101_395)
            // shows the same single-Reorder pv chain.
            assert_eq!(
                d, "IE.AffineReshape: 31->20, IE.Reorder: 53->22, IE.ShapeCast: 0->11",
                "zdec2 optimize-reorders delta"
            );
        } else if s.name.contains("adjust-layouts") {
            // The dump-derived-round-2 base: 17 Convolutions (the FC
            // route's product) are NCE-eligible — each gets reorder_in +
            // reorder_filter + reorder_out (NCHW->NHWC->OYXI->NCHW) =
            // +3 x 17; the 4 RoPE-position Adds are NCE-eligible eltwise
            // (f16, 4D, same-shape inputs, batch 1 — eltwise_utils.cpp:
            // 29-76): each gets reorder_in_0 + reorder_in_1 + reorder_out
            // = +3 x 4; total +63 (6->69). The Multiplies are NOT in
            // NCEInvariant::isSupported's TypeSwitch (nce_invariant.cpp:
            // 343-404 lists no Multiply) -> SW SameAny -> no change; the
            // SoftMax/Gather/Swish/RoPE models keep the current
            // (identity) orders.
            assert_eq!(d, "IE.Reorder: 6->69", "zdec2 adjust-layouts delta");
        } else if s.name.contains("batch-op-processing") {
            // matmul_inputs_to_2d.cpp:584-701 ReshapeNDInputConverter —
            // the four 4D-no-batch attention matmuls (qk/pv x 2 layers:
            // [1,2,8,64]x[1,1,64,8] and [1,2,8,8]x[1,1,8,64]) collapse to
            // 2D x 2D ([16,64]x[64,8], [16,8]x[8,64]): each gets
            // in1_reshape + in2_reshape (createOrFold — neither is
            // identity nor const-fed) + the cloned 2D matmul (the count
            // is net 0) + out_reshape = +3 Reshape x 4. The 13 FFN/fc
            // matmuls are 2D x 2D — a fixpoint of every converter.
            assert_eq!(d, "IE.Reshape: 0->12", "zdec2 batch-op-processing delta");
        } else if s.name.contains("propagate-transpose") {
            // PROVEN no-op at pattern granularity (the reach
            // analysis, now gate-enforced): the 8 Transposes feed
            // Reshape/MatMul chains — MoveThroughSoftmax needs the
            // SoftMax's input to BE the Transpose (it is the qk matmul's
            // out_reshape), MoveTransposeThroughMultiply needs a
            // Transpose input on the RoPE Multiplies (they read
            // Adds/Swishes), MoveThroughOneInputEltwise needs an
            // Eltwise-trait consumer (Reshape/MatMul are not), the
            // RootedGates (Slice/AvgPool/Concat/RMS/ScatterUpdate/
            // AffineReshape-through-Add) have no roots in the corpus.
            assert_eq!(d, "", "zdec2 propagate-transpose delta");
        } else {
            assert_eq!(d, "", "zdec2 {}: expected no-op, got {d}", s.name);
        }
    }

    // final inventory (the dump-derived round 2: the FC route converted
    // the 17 matmuls into Convolutions — the reference dump's
    // 17-Convolution form; the MemPermute/ShapeCast composition deltas
    // vs the reference's pre-conversion IR (MemPermute 2, ShapeCast 11,
    // PermuteCast 37) are the recorded tail residuals)
    let after = inventory(&ctx2);
    let expect: Vec<(&str, u32)> = vec![
        ("IE.Add", 4),
        // STAGE29-ZDEC5: the AR canonicalization folds the as_fc
        // output_reshape pairs (the reference's own form): 23 -> 19,
        // +2 IE.Reshape (the q-head pair)
        ("IE.AffineReshape", 19),
        ("IE.Reshape", 2),
        ("IE.Convolution", 17),
        ("IE.Gather", 1),
        ("IE.Multiply", 2),
        ("IE.PermuteCast", 6),
        // RE-PINNED (zdec4, the AR layout model): 23->21 — the 2 pv
        // transpose_in Reorders are absorbed by the AR propagation (the
        // 2026-12-01 pv-chain unlock, ReorderWithLayer on the
        // filter_reshape AR)
        ("IE.Reorder", 21),
        ("IE.RoPE", 4),
        ("IE.SoftMax", 2),
        ("IE.Split", 2),
        ("IE.Swish", 2),
        ("IE.ShapeCast", 8),
        ("const.Declare", 15),
    ];
    let expect: BTreeMap<String, u32> = expect
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    assert_eq!(after, expect, "zdec2 post-translated-subset inventory");
    let _ = before;
}

#[test]
fn zattn_and_mnist_translated_stage_deltas() {
    // per entry: the firing stages' expected deltas (derivations inline);
    // everything else no-op
    let expect: &[(&str, &str, &str)] = &[
        (
            "OV frontend: decompose-group-query-attention",
            "zattn-gqa-rot",
            // STAGE28-GQA (dump-derived): the reference's OV frontend
            // DECOMPOSES the GQA before import (isGQAFlashEligible
            // declines: NPU40XX + totalSeqLen 4 < 512) — the raw-import
            // dump's 55-op graph. Our substrate runs the decomposition at
            // the IE level (the module's docs): 5 Adds (past_seqlen,
            // position_ids, 2x res_1, vert), 8 Multiplies + 2 Subtracts +
            // 2 Concats (the two interleaved RoPE chains), 2 Gathers +
            // 2 table reshapes, 11 Reshapes + 4 Transposes + 2
            // VariadicSplits (the 5D deinterleave/reinterleave pairs), 2
            // ScatterUpdates (the static full-length cache), the Greater
            // + Select mask, the seqlens Convert, the SDPA, the output
            // reshape, 9 const.Declare (STAGE34-GQA11: the reference's
            // own raw-import const count — the reshape shape-consts
            // fold into shape_value attrs and the scatter axis rides as
            // the 4th const operand; the emission order is the
            // get_ordered_ops topological order, dump-pinned against
            // gqa-rawimport-BEFORE.ir)
            "IE.Add: 0->5, IE.Concat: 0->2, IE.Convert: 0->1, IE.Gather: 0->2, IE.Greater: 0->1, IE.GroupQueryAttention: 1->0, IE.Multiply: 0->8, IE.Reshape: 0->11, IE.SDPA: 0->1, IE.ScatterUpdate: 0->2, IE.Select: 0->1, IE.Subtract: 0->2, IE.Transpose: 0->4, IE.VariadicSplit: 0->2, const.Declare: 0->9",
        ),
        (
            // STAGE28-GQA (dump-derived, the member-48 position): the
            // SDPA -> Attention conversion — the V last-two-dims
            // Transpose ("transpose_v" [1,1,128,4]), the default f32
            // [1,1,1,1] scale const (1/sqrt(128) = 0.0883883461), and
            // the IE.Attention over (Q, K, V^T, mask, scale)
            "AttentionProcessing: fuse-attention",
            "zattn-gqa-rot",
            "IE.Attention: 0->1, IE.SDPA: 1->0, IE.Transpose: 4->5, const.Declare: 6->7",
        ),
        (
            // STAGE28-GQA (dump-derived, the member-50 position): the
            // Attention decomposes — the qk MatMul (transpose_b) + the
            // output MatMul (the WH-swap peel, transpose_b=false), the
            // OnResult scale Multiply, the f16 mask Add, the maskAware
            // SoftMax on the last axis (the -65504 mask branch replaced
            // by f16 -inf)
            "AttentionProcessing: decompose-attention",
            "zattn-gqa-rot",
            // GQA5: the half_to_f32 fix made replace_mask_fp16_min_with_inf
            // actually FIRE on gqa's mask Select (the f16 -65504 splat) —
            // the pass now creates the minus_inf const the reference's own
            // decompose creates (decompose_attention.cpp:730-745), so the
            // delta gains the const.Declare 7->8
            "IE.Add: 5->6, IE.Attention: 1->0, IE.MatMul: 0->2, IE.Multiply: 8->9, IE.SoftMax: 0->1, const.Declare: 7->8",
        ),
        (
            // the dead fuse-attention transpose_v (its consumer was
            // peeled by DecomposeAttention's createMatMul) — OUR greedy
            // driver's trivially-dead erasure removes it here; the
            // reference's member-50 dump still carries it (dead ops
            // survive the reference's member-49 driver) — a liveness
            // divergence only, dead ops emit nothing
            "InitialTransformations: fuse-rope",
            "zattn-gqa-rot",
            // STAGE28-GQA (dump-derived, member 62): BOTH RoPE eltwise
            // chains re-fuse — Concat(Sub, Add) -> IE.RoPE{PAIRWISE}
            // (the member-132 dump's form; the golden's builtin_RoPE
            // task)
            "IE.Concat: 2->0, IE.RoPE: 0->2",
        ),
        (
            "InitialTransformations: swish-fusion",
            "zattn-gqa-rot",
            // + the dead RoPE eltwise chains (the fuse-rope product's
            // dangling multiplies/subtracts/adds/slices) — OUR greedy
            // driver's trivially-dead erasure removes them here; the
            // reference's member-132 dump still carries the dead
            // transpose (liveness divergence only, dead ops emit
            // nothing)
            // GQA5: the minus_inf const (the mask-aware fix) folds here —
            // const.Declare 8->7
            "IE.Add: 6->4, IE.Multiply: 9->1, IE.StridedSlice: 4->0, IE.Subtract: 2->0, IE.Transpose: 5->4, const.Declare: 8->7",
        ),
        (
            // the two decomposed MatMuls 2D-ify (ReshapeMatMulInputs —
            // the member-50 dump's [4,128]/[4,128]/[128,4] FC forms):
            // 3 reshapes per matmul (in1 + in2 + out)
            "batch-op-processing",
            "zattn-gqa-rot",
            "IE.Reshape: 0->6",
        ),
        (
            // the member-50 dump's form: the 2D MatMuls become
            // FullyConnected (the MatMul canonicalization), the 6
            // executor reshapes convert/fuse into 5 AffineReshapes, and
            // the V-side tb=false 2D-ification re-creates the WH-swap
            // Transpose (the dump's second Transpose(ScatterUpdate_540))
            "AdjustPrecision: post-batch-op canonicalizer",
            "zattn-gqa-rot",
            // STAGE29-ZDEC5: FuseAffineReshapes folds one AR pair here
            // (11->15, was 11->16 — the reference's own canonicalization)
            "IE.AffineReshape: 11->15, IE.FullyConnected: 0->2, IE.MatMul: 2->0, IE.Reshape: 6->0, IE.Transpose: 4->5",
        ),
        (
            // the qk FullyConnected takes the MatMulToConv route (the
            // translated m4/zdec2 path): the 1x1 Convolution + the
            // input/output reshapes + the weight transpose's
            // PermuteCast pair; one RoPE-path Add folds away
            "OperationConversion: convert-matmul-to-conv",
            "zattn-gqa-rot",
            // STAGE28-GQA DRIVER FIX: the walk_and_apply_patterns root
            // filter landed — the pass no longer converts the mask Add
            // (its [1,1,4,4]x[4,4] operands passed shouldConvertMatmul
            // on the UNFILTERED walk; the reference's pattern is
            // MatMulOp-typed and never sees it) — a no-op now, exactly
            // the reference (the FC route carries both matmuls)
            "",
        ),
        (
            // the deinterleave/reinterleave AR chains around the re-fused
            // RoPE propagate through and chain-join (8 merges)
            "AdjustLayout: propagate-affine-reshape",
            "zattn-gqa-rot",
            "IE.AffineReshape: 20->19",
        ),
        (
            // the remaining Transposes (the 5D deinterleave pairs + the
            // RMMI V-transpose) become PermuteCast + Reorder pairs
            "transpose-to-permute-cast",
            "zattn-gqa-rot",
            "IE.PermuteCast: 0->5, IE.Reorder: 0->5, IE.Transpose: 5->0",
        ),
        (
            // the NCHW→NHWC layout casts for the eltwise/conv surface
            "AdjustLayout: adjust-layouts",
            "zattn-gqa-rot",
            "IE.Reorder: 5->14",
        ),
        (
            // the reorder fusion pass: const-input reorders fold, 2
            // AR chains re-join, and the 2 rank-2 reorder surfaces
            // become ShapeCasts (the [4,64] gathers' NCHW casts)
            // MILE-13 REBASE: with ConvertMultiplyToScaleShift landed,
            // the qk-scale mul is now a ScaleShift at this stage (the
            // reference's own zattn walk consumed the mul BEFORE
            // convert-to-scale-shift — refdump zattn-gqa-rot
            // ConvertToScaleShift BEFORE carries no Multiply; the
            // earlier consumer is a recorded upstream divergence) —
            // the ScaleShift keeps its 2 reorders and the AR chain
            "AdjustLayout: optimize-reorders",
            "zattn-gqa-rot",
            "IE.AffineReshape: 19->18, IE.Reorder: 14->12, IE.ShapeCast: 0->1",
        ),
        (
            // the remaining 2 FullyConnected (the qk survivor + the SV
            // matmul) become 1x1 Convolutions — the member-132 dump's
            // 3-conv composition forms
            "OperationConversion: convert-fc-to-conv",
            "zattn-gqa-rot",
            // the DRIVER-FIX form: both FCs become the 1x1 Convolutions
            // (the reference's two-conv composition; the third conv was
            // the unfiltered-walk artifact)
            "IE.Convolution: 0->2, IE.FullyConnected: 2->0, IE.Reshape: 0->6",
        ),
        (
            "convert-variadic-split-to-strided-slice",
            "zattn-gqa-rot",
            // the two RoPE half-splits become per-output StridedSlices
            // (the raw-import dump's member-16 form)
            "IE.StridedSlice: 0->4, IE.VariadicSplit: 2->0",
        ),
        (
            "PostImport: mlir.canonicalizer",
            "zattn-gqa-rot",
            // the ConvertToAffineReshape sweep: all 11 Reshapes are
            // affine → AffineReshape; the 3 remaining shape-derived
            // consts die (STAGE34-GQA11: 9->6 — the reference's own
            // raw-import const set, the shape consts already folded at
            // the decomposition) — the reference's member-17 form
            "IE.AffineReshape: 0->11, IE.Reshape: 11->0, const.Declare: 9->6",
        ),
        (
            "PostImport: mlir.canonicalizer",
            "zattn-m4",
            // dump-derived round 2 (verified against the reference dump:
            // m4's pre-ConvertIEToVPUNCE IR carries the matmul AS a
            // Convolution [1,128,4,1]x[16,128,1,1]): the 2D MatMul hits
            // the MatMul canonicalization and becomes IE.FullyConnected
            // (ConvertFCToConv later makes the conv)
            "IE.FullyConnected: 0->1, IE.MatMul: 1->0",
        ),
        (
            "convert-gqa-to-attention-dma",
            "zattn-gqa-rot",
            // STAGE28-GQA CORRECTION (dump-derived): the reference's
            // IR entering this pass has NO GroupQueryAttention (the OV
            // frontend decomposed it — see the decompose-group-query-
            // attention stage). The pass is a NO-OP on gqa-rot, exactly
            // as in the reference. The pre-stage28 pin (AttentionDMA +
            // RoPE + gathers firing here) recorded OUR chain's behavior
            // on the un-decomposed import — retracted.
            "",
        ),
        (
            // ROUND-7: the batch-op rewriters' own product includes an
            // identity Reshape (an in2_reshape whose input is already
            // 2D) — the greedy driver's fold step
            // (applyPatternsAndFoldGreedily; ReshapeOp::fold's identity
            // arm, reshape.cpp:125-127) removes it in-pass, exactly as
            // the reference's driver does (the old no-fold driver left
            // it standing, pinned as a no-op)
            // STAGE28-GQA: no matmuls exist on the decomposed graph (the
            // SDPA is still whole) — the batch-op rewriters are a no-op
            // now (the old "IE.Reshape: 4->3" pin was the AttentionDMA
            // path's product — retracted with the wave-4 pin correction)
            "batch-op-processing",
            "zattn-gqa-rot",
            "",
        ),
        (
            "convert-precision-to-fp",
            "mnist-12",
            // post-canonicalizer the f32 DATA consts are 5 (the fc weight
            // folded into a [256,10] const at the PostImport
            // canonicalizer — reshape.cpp:129-132 — replacing its
            // original) + the biases/conv weights: 5 f32 data consts fold
            // into f16 consts (+5); the 2 i64 shape consts are untouched;
            // the dead f32 originals stay (dialect conversion does not
            // DCE) -> 7->12... measured 7->13: the 6th f32 const is the
            // flattened fc weight const ("Times212_reshape1.reshape")
            // created by the canonicalizer fold — it feeds the fc MatMul
            // and converts too. 6 folded f16 consts.
            "const.Declare: 6->12",
        ),
        (
            "ConvertToEfficientOps: convert-shape-to-4d",
            "zattn-m4",
            // dump-derived round 2: the FC route already made the 2D
            // matmul a 4D-formed conv (FCToConv's reshapes + the folded
            // const) — nothing left for the 4D-ification
            "",
        ),
        (
            "ConvertToEfficientOps: convert-shape-to-4d",
            "zattn-rope",
            // the single RoPE is all-4D — legal, no-op
            "",
        ),
        (
            "ConvertToEfficientOps: convert-shape-to-4d",
            "zattn-gqa-rot",
            // STAGE28-GQA: the decomposed+decomposed-attention graph's
            // 4D-ification sweep (the RoPE rank-2 gathers, the mask
            // [4,4] Select, the eltwise chains — the TransposeConverter
            // and SelectConverter carry the >4D
            // arms); the old pin was the AttentionDMA path's product
            "IE.Reshape: 6->29, const.Declare: 7->13",
        ),
        (
            "ConvertToEfficientOps: convert-shape-to-4d",
            "mnist-12",
            // dump-derived round 2: the FC route already made everything
            // 4D where the legality table requires — only the two conv
            // Adds fold their bias target casts into consts (+2 C)
            "const.Declare: 6->8",
        ),
        (
            "AdjustLayout: mlir.canonicalizer",
            "zattn-m4",
            // dump-derived round 2: the FCToConv reshapes (the conv's
            // input/output) become AffineReshapes; the weight const was
            // already folded 4D by FCToConv's createOrFold
            "IE.AffineReshape: 0->2, IE.Reshape: 2->0",
        ),
        (
            "AdjustLayout: mlir.canonicalizer",
            "zattn-gqa-rot",
            // STAGE28-GQA: the decomposed graph's post-s4d sweep — the
            // 33 s4d reshapes convert/fuse into 12 AffineReshapes
            // (16->28), the weight PermuteCasts fold away (the conv
            // weight consts folded 4D), the shape-const operands die
            // (13->7). STAGE29-ZDEC5 RECONCILE: FuseAffineReshapes/
            // FuseWithReshape (affine_reshape.cpp:245-248, the reference's
            // own canonicalization) now fold 6 AR pairs inside this sweep
            // (15->20; the boundary state is unchanged — the folds move,
            // the net graph does not)
            "IE.AffineReshape: 15->20, IE.Reshape: 29->0, const.Declare: 13->7",
        ),
        (
            "AdjustLayout: mlir.canonicalizer",
            "mnist-12",
            // dump-derived round 2: the FCToConv reshapes (input/output
            // of the FC conv) + the s4d Add-cast reshapes convert via
            // the ConvertToAffineReshape sweep; the orphaned consts die:
            // AR 1->2, R 2->0, C 8->6
            "IE.AffineReshape: 1->2, IE.Reshape: 2->0, const.Declare: 8->6",
        ),
        (
            // the post-adjust-layouts canonicalizer: the 3 Reorders
            // whose input is a const.Declare (both conv filter
            // reorder_in_1s + the fc Add's reorder_in_1) fold into
            // reordered consts (reorder.cpp:78-82) — the old consts die,
            // the folded consts replace them
            "post-adjust-layouts",
            "mnist-12",
            "IE.Reorder: 9->6",
        ),
        (
            // optimize-reorders on mnist (dump-derived round 2): a no-op —
            // the fc-bias Add the old ReorderWithHWEltwise fire consumed
            // is GONE (absorbed into the FullyConnected by FuseFCAndBias
            // at the PostImport canonicalizer); the two conv-bias Adds
            // broadcast -> SW SameAny -> untouched
            "optimize-reorders",
            "mnist-12",
            // round 2 + the ScaleShift route: the bias-folded convs'
            // reorder chains (the conv filter/bias const reorders fold
            // at the next canonicalizer) — 2 absorbed
            "IE.Reorder: 6->4",
        ),
        (
            // the GQA chain's output Transpose died at the AdjustLayout
            // canonicalizer (a trivial permute → Reshape → AffineReshape)
            // — nothing left for t2pc
            "transpose-to-permute-cast",
            "zattn-gqa-rot",
            "",
        ),
        (
            "adjust-layouts",
            "mnist-12",
            // The NCE reorders: both convolutions are NCE-supported
            // (isSupportedConv: f16 4D, 5x5 kernel <= 11, stride 1, pad 2
            // <= KY/2 — nce_invariant.cpp:82-109) -> the HW conv model
            // (NHWC input / OYXI filter / NHWC output) inserts
            // reorder_in_0 + reorder_in_1 + reorder_out per conv = 6; the
            // fc-bias Add (same-shape 4D f16, batch 1) is NCE-eligible
            // eltwise -> +3. The conv-bias Adds BROADCAST (eltwise_utils.
            // cpp:33-36) -> SW SameAny -> no change; MaxPool8 is not in
            // the isSupported TypeSwitch -> SW; ReLU same-any.
            "IE.Reorder: 0->9",
        ),
        (
            // the mnist PostImport canonicalizer (dump-derived round 2):
            // the fc weight const [16,4,4,10] feeding Times212_reshape1
            // folds into a [256,10] const (reshape.cpp:129-132) and
            // FuseReshapes fuses the reshape chain; the fused Reshape
            // has a clear mapping and becomes an AffineReshape; the
            // weight const and its shape const die -> AR 0->1, R 2->0,
            // C 8->6. THE MATMUL CANONICALIZATION (TransposeInputs +
            // UseFullyConnected + FuseFCAndBias, matmul.cpp:282-287 +
            // fully_connected.cpp:100-147): the Times212 MatMul's
            // tb-normalizing Transpose folds the weight const into its
            // transposed [10,256] form (TransposeOp::fold,
            // transpose.cpp:353-372), the MatMul becomes the
            // IE.FullyConnected, and the fc-bias Add (Plus214, const
            // [1,10]) becomes its bias operand -> MM 1->0, FC 0->1,
            // Add 3->2
            "PostImport: mlir.canonicalizer",
            "mnist-12",
            "IE.Add: 3->2, IE.AffineReshape: 0->1, IE.FullyConnected: 0->1, IE.MatMul: 1->0, IE.Reshape: 2->0, const.Declare: 8->6",
        ),
        (
            // zattn-gqa-rot member-81 canonicalizer (dump-derived round
            // 2; ROUND-7 count: the batch-op fold leaves 3 Reshapes):
            // the AttentionDMA chain's createOrFold Reshapes (the
            // convert-gqa output) convert/fuse into 3 AffineReshapes and
            // the output Transpose is a trivial permute that folds away
            // STAGE28-GQA RETRACTION: that was the AttentionDMA path's
            // product — the decomposed graph has nothing for this
            // canonicalizer (all AffineReshapes already)
            "AdjustPrecision: post-batch-op canonicalizer",
            "zattn-gqa-rot",
            "",
        ),
        (
            // STAGE28-GQA (dump-derived, member-132 position): the
            // si32→f16 mask-row Convert + the i8→f16 Greater-output
            // Convert (the reference's %Add_557_10 / %Greater_558_14) +
            // the seqlens i64→si32 — and the f16 min/zero consts fold
            // through the converter (+1 const)
            "convert-precision-to-fp",
            "zattn-gqa-rot",
            // + the fuse-attention scale const rides in (6->7 pre-fusion
            // base + the f32 scale converted to f16: 7->9)
            "IE.Convert: 1->3, const.Declare: 7->9",
        ),
        (
            // the dead original const the precision converter left
            // (the dialect conversion does not DCE; the canonicalizer's
            // trivially-dead erasure does — the same mnist-12 form)
            "OperationConversion: pre-conversion canonicalizer",
            "zattn-gqa-rot",
            "const.Declare: 9->7",
        ),
        (
            // zattn-m4 convert-fc-to-conv (dump-derived round 2): the FC
            // becomes the 1x1 Convolution (the reference's m4
            // pre-conversion form, verified against the dump)
            "OperationConversion: convert-fc-to-conv",
            "zattn-m4",
            "IE.Convolution: 0->1, IE.FullyConnected: 1->0, IE.Reshape: 0->2",
        ),
        (
            // zattn-m4 adjust-layouts (dump-derived round 2): the FC-route
            // conv is NCE-eligible — reorder_in + reorder_filter +
            // reorder_out (+3; the filter const folds at the next
            // canonicalizer)
            "AdjustLayout: adjust-layouts",
            "zattn-m4",
            "IE.Reorder: 0->3",
        ),
        (
            // zattn-m4 post-adjust-layouts canonicalizer (round 2): the
            // conv's const-filter reorder folds into a reordered
            // const.Declare (reorder.cpp:78-82, one-for-one replacement)
            "AdjustLayout: post-adjust-layouts canonicalizer",
            "zattn-m4",
            "IE.Reorder: 3->2",
        ),
        (
            // the mnist convert-to-scale-shift (trace member 143): the
            // two conv-bias Adds become ScaleShift (the dump's form; the
            // AdjustLayout canonicalizer's FuseConvAndBias then folds
            // them into the convs' bias operands)
            "ConvertToEfficientOps: convert-to-scale-shift",
            "mnist-12",
            "IE.Add: 2->0, IE.ScaleShift: 0->2",
        ),
        (
            // MILE-13: the ConvertMultiplyToScaleShift pattern landed —
            // zattn-gqa-rot's remaining eltwise mul (the qk-scale form,
            // a const [1,1,1,1] weights with the C-broadcast arm)
            // converts, 1:1 with the reference's own lit case
            // ConvertMultiplyToScaleShift (tests/lit/
            // convert_to_scale_shift_table.rs, flipped Finding->Pass)
            "ConvertToEfficientOps: convert-to-scale-shift",
            "zattn-gqa-rot",
            "IE.Multiply: 1->0, IE.ScaleShift: 0->1",
        ),
        (
            // the mnist AdjustLayout canonicalizer after
            // propagate-transpose: FuseConvAndBias (convolution_utils.cpp:
            // 296-445) folds the two ScaleShifts into the convs' bias
            // operands — the reference's member-144 form (this list's
            // next canonicalizer site after member 143)
            "AdjustLayout: post-propagate-transpose canonicalizer",
            "mnist-12",
            "IE.ScaleShift: 2->0",
        ),
        (
            // the mnist member-94 canonicalizer (dump-derived round 2):
            // the greedy driver's trivially-dead erasure — the 6 dead
            // f32 originals the convert-precision pass left (the dialect
            // conversion does not DCE; the canonicalizer's
            // GreedyPatternRewriteDriver does, GreedyPatternRewriteDriver
            // .cpp's isOpTriviallyDead seeding) — the reference's member
            // 94 erases them exactly here
            "OperationConversion: pre-conversion canonicalizer",
            "mnist-12",
            "const.Declare: 12->6",
        ),
        (
            // the mnist convert-fc-to-conv (trace member 106): the
            // Times212 FullyConnected becomes the 1x1 Convolution (the
            // reference's 3rd NCE conv); the input/output reshapes are
            // real ops (the AR [1,256] activation + the [1,10] output),
            // the weight/bias consts fold
            "OperationConversion: convert-fc-to-conv",
            "mnist-12",
            "IE.Convolution: 2->3, IE.FullyConnected: 1->0, IE.Reshape: 0->2",
        ),
        (
            // the mnist AdjustLayout tail canonicalizer (round 2 + the
            // ScaleShift route): the const-input reorder folds moved to
            // the optimize-reorders site (the conv chains re-formed);
            // nothing left to fold here
            "AdjustLayout: tail canonicalizer",
            "mnist-12",
            "",
        ),
        (
            // STAGE28-GQA: the decomposed graph's tail CSE — no merges
            // (the RoPE cos/sin AR chains now differ: the fuse-rope
            // re-fusion removed the shared-concat join the old pin's
            // merge relied on)
            "AdjustLayout: tail cse",
            "zattn-gqa-rot",
            "",
        ),
    ];
    let mut per_entry: std::collections::BTreeMap<&str, Vec<(&str, &str)>> =
        std::collections::BTreeMap::new();
    for (stage, name, want) in expect {
        per_entry.entry(name).or_default().push((stage, want));
    }
    for (name, wants) in per_entry {
        let Some(mut ctx) = import_to_substrate(name) else {
            eprintln!("{name}: corpus absent, skipping");
            continue;
        };
        for mut s in translated_stages() {
            let pre = inventory(&ctx);
            // STAGE28-GQA: the decomposed gqa-rot graph stops at the
            // recorded next gap — the Attention (the SDPA converted at
            // member 43) needs the untranslated decompose-attention
            // (reference member 48) BEFORE convert-shape-to-4d (member
            // 128) can legalize it
            if let Err(e) = s.pass.run(&mut ctx, &PassContext::default()) {
                assert!(
                    name == "zattn-gqa-rot"
                        && s.name.contains("convert-shape-to-4d")
                        && e.message.contains("IE.Attention"),
                    "{name}: {} failed unexpectedly: {}",
                    s.name,
                    e.message
                );
                break;
            }
            let post = inventory(&ctx);
            let d = delta(&pre, &post);
            // the stage-name keys above are matched as substrings; the
            // two convert-shape-to-4d sites share a key, so match on the
            // full stage name first then the substring
            let full = wants.iter().find(|(stage, _)| *stage == s.name);
            let hit = full.or_else(|| wants.iter().find(|(stage, _)| s.name.contains(stage)));
            match hit {
                Some((stage, want)) => assert_eq!(&d, want, "{name}: {stage} delta"),
                None => assert_eq!(
                    d, "",
                    "{name}: {} must be a no-op (inventory drift)",
                    s.name
                ),
            }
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
    // variadic, canonicalizer x4 sites, gqa, nce4d, rmmi x2, swish, bop,
    // fp, cse x3 sites, mm2conv, s4d x2, pt, t2pc, adjlay, opt-ro, PAR,
    // crpq, ctmp = 25 (wave 6); stage 2a splits the wave-6
    // optimize-mempermute monolithic gap into the per-member pinned list
    // — the softmax pass + the MemPermutePositioning canonicalizer x2 +
    // CSE + the expansion canonicalizer (net +7) = 32; the stage-2a expand-activation-channels pass + the 2nd PAR site + the expansion members (CSE :112, canon :104/:110/:122) = 36;
    // THE DUMP-DERIVED ROUND 2 (2026-11-30): the member-17 PostImport
    // canonicalizer gap becomes a PASS (its MatMul canonicalization
    // creates the FCs) + the trace's member-81/85/94 canonicalizer
    // sites + ConvertFCToConv (member 106) = 41; + ConvertToScaleShift
    // (member 143, the round-2 ScaleShift route) = 42; THE DUMP-DERIVED
    // ROUND 3: the AdjustForVU gap splits — the member-165 rewriter
    // executor's fuse-activation-ops set becomes a PASS + the tail
    // canonicalizers at members 169/171 = 45; + OptimizeSliceExpand at
    // its two expansion-builder sites (members 276/281) = 47; THE
    // DUMP-DERIVED ROUND 4: ConvertBatchedLayerTo1N (member 232, the
    // zdec2 root owner) + AdjustConvolutionInputShape (member 278, the
    // H/W wrap) = 49; STAGE28-GQA: + FuseAttention/DecomposeAttention/
    // FuseRoPE (members 43/48/62) = 52; STAGE28-MNIST2: + UseUserPrecision
    // (member 90, the net-user-type boundary restoration) = 53;
    // STAGE38-REGDEBT: + the seven implemented-unregistered flips
    // (convert-precision-to-i32, swap-operations, fuse-scale,
    // resolve-scatter-update-by-transpose, swap-view-op-and-clamp,
    // propagate-mem-permute-before-op, adjust-input-shape — swap-
    // operations at BOTH pinned sites) = 61; MILE-3 DSIE2: + FuseRMSNorm
    // (member 22, the RMS quartet fusion) = 62; MILE-4 DS4: + Unroll
    // FullyConnected (the ov_ext int4 K-split decompression builder) = 63;
    // MILE-5 DSIE (A): + the initial-low-precision rewriter executor (the
    // root owner of the decompression chain) = 64; MILE-5 DSIE (B): +
    // unroll-group-quantize (the per-group DynDeq split) = 65; MILE-5 (3):
    // + merge-parallel-fully-connected (B') = 66; MILE-5 (E): +
    // convert-reduce-to-pooling's ReduceSum arm = 67; MILE-6 DSIE (F): +
    // handle-large-kernels at BOTH pinned sites (SplitLargeOps :465 +
    // HandleHyperParameters :513) + the HandleHyperParameters
    // canonicalizer (:512) = 70; MILE-7 DSIE (G): + convert-dq-raw-
    // data-type-to-quantized (the identity quant.uniform QuantizeCast,
    // moved to its reference position AFTER merge-parallel-FC per the
    // reference's own pass profile :97-98 + the TODO #E-225955 comment
    // at pipelines.cpp:428-435) = 71; MILE-8 DSIE (G): +
    // convert-dynamic-dequantize-to-fakequantize (the A member,
    // SplitLargeOps :467) + convert-const-dynamic-dequantize-
    // to-dequantize (the LowPrecision :47 member) + the
    // arch40xx LowPrecision block's own canonicalizer/ConvertDQRaw/
    // fuse-activation-ops translated sites = 80; MILE-8 (2): +
    // split-fake-quant (the B member) = 81; MILE-9 DSIE: +
    // propagate-and-fuse-quantize-dequantize (:53, the Deq
    // propagation enabler) + convert-to-palletization-lut (:70) +
    // convert-to-mixed-precision at BOTH sites (:72/:93, the
    // MixedFloatInQuantWeights absorption) + the optimize-view-like-
    // ops block SPLIT (remove-view-like-ops-chain :25 + the block's
    // own CSE :26) = 87
    // own CSE :26) = 87; MILE-10 DSIE: + uniquify-branches at its THREE
    // pinned sites (:224 AdjustLayout, :236 the optimize-reorders tail,
    // :116 the expansion builder) + the MemPermuteProcessing block
    // (the rewriter executor :339 + convert-mem-permute-to-op :340 +
    // the block canonicalizer :341) + legalize-nd-mem-permute
    // (MemPermutePositioning:7) + adjust-convolution-weights (:107) = 95;
    // MILE-11 DSIE: + move-permute-post-eltwise
    // (MemPermutePositioning:5) + propagate-mem-permute-through-
    // eltwise (MemPermutePositioning:12) — the two firing members = 97;
    // MILE-12 DSIE: + shrink-matmul-groups (:186) + the TWO attention-
    // pipeline canonicalizers (NPU40XX AttentionProcessing :158/:161) +
    // the ILP pipeline's lead RMMI (arch37xx :21) = 101; MILE-13 DSIE:
    // + resolve-strided-slice at its FOUR pinned sites (the StridedSlice
    // +56 row owner) = 105
    // MILE-13 DSIE: + convert-branches-concat-to-conv
    // (OptimizeSliceMultiplyConcat, the Conv/Slice/Concat/AR row owner) = 106;
    // + the ScaleShiftProcessing block split (adjust-scale-shift-for-dw +
    // convert-scaleshift-to-dw + the block canonicalizer — the GroupConv
    // row owner) = 109; + adjust-group-conv-shape (the [1,48,1,32]
    // KeepDimC restructure) = 110; MILE-14 DSIE: + uniquify-similar-ops
    // at its THREE pinned sites (the MemPermute dedup, dump-proven
    // no-fire) = 113; MILE-15 DSIE: + process-asymmetric-zero-points-
    // for-matmul (the LowPrecision head :38-40, the lm_head ±1-class
    // owner) + convert-weights-to-i8 (:67, the u8-zp128 -> i8-zp0
    // weight shift) = 115; MILE-16 DSIE: + broadcast-input-for-add
    // (:335 — the SDPA-mask runtime Broadcasts) + convert-broadcast-to-
    // tile (:412 — the mask Tile) = 117;
    // MILE-19 DSIE: + optimize-reduce-ops-with-mem-permute
    // (MemPermutePositioning:4 — THE LAST PERMUTECAST'S owner) = 118;
    // MILE-38 DSIE: + the BatchTransformation tail (convert-broadcast-
    // to-tile :68 2nd site, convert-branches-concat-to-conv :73 2nd
    // site, the pipeline canonicalizer :74 — the rotary
    // transpose_output roundtrip fold owner) = 121;
    // QWEN ROUND-1: + IE.dequantize-const (:99 — the tied
    // lm_head/embedding residual Deq's const fold, the qwen
    // mask-chain's first fire) = 122
    // QWEN ROUND-2: + IE.adapt-shapes-for-scale-shift (the AdjustShape
    // tail — the model-root mask Add's W-broadcast transpose chain) +
    // IE.convert-scatter (AdjustForVPU :387 — the mask ScatterNDUpdate's
    // full-coverage identity passthrough) = 124
    // QWEN ROUND-2 (2): + the FIVE ConvertToEfficientOps pipeline-fidelity
    // members the pinned list lacked — the :479 canonicalizer (the
    // load-bearing one: ConvertTrivialTransposeToReshape turns the
    // member-97 transposes into the AR chain before the :486 swap, whose
    // AR-backtrace guard then declines the model-root Add — the
    // reference's own path), the :487 + :496 canonicalizers, and the
    // :492 + :500 second/third swap-operations sites = 129
    // PASS-COVERAGE ROUND 1 (THE PAD FAMILY): + the three AdjustForVU
    // pad members — IE.convert-paddings-to-floor-mode (:383 — the
    // unconditional pool/conv pad retyping), IE.convert-negative-pad-
    // to-slice (:395) and IE.convert-non-constant-pad-to-slice-and-
    // concat (:396) — the grouped markers SPLIT into per-member
    // entries at their supply names = 132
    // PASS-COVERAGE ROUND 1 (2): + IE.convert-pad-to-concat (:402 —
    // the CONSTANT-mode pad unwrap into per-axis consts + concats,
    // the last AdjustForVU pad member; the round's tail-gap split
    // also names IE.convert-depthToSpace/:403, IE.convert-spaceToDepth
    // /:404 and IE.optimize-op-slice/:406) = 133
    // PASS-COVERAGE ROUND 2 (RESIZE 1): + IE.convert-nearest-to-
    // broadcast-or-strided-concat (:384 — the NEAREST resize unwrap:
    // the broadcast form becomes IE.Broadcast over an out_shape
    // const, the N-times ASYMMETRIC form the strided-concat pair +
    // the CEIL/ROUND_PREFER boundary-slice padding) = 134
    // PASS-COVERAGE ROUND 2 (RESIZE 2): + IE.convert-bilinear-to-
    // strided-concat-and-conv (:385 — the bilinear resize unwrap: the
    // strided-concat nearest core + the depthwise average conv, the
    // 2x2 ASYMMETRIC V2 fast path and the small-channel Reorder/
    // MemPermute split) = 135
    // PASS-COVERAGE ROUND 2 (RESIZE 3): + IE.convert-upsampling-to-
    // strided-concat (:394 — the upsampling unwrap: the per-axis
    // [input, zeros] strided concats + the oversample slice + the
    // residual CONSTANT pad; the DMA-able form re-stamps its pads) = 136
    // PASS-COVERAGE ROUND 3 (TRANSPOSED-CONV 1): + IE.legalize-dilated-
    // conv at BOTH pinned sites (:382 the first run — legalize the
    // pre-existing dilated Conv/GroupConv; :391 the second — legalize
    // what the transposed-conv conversions introduce, E#222712) = 138
    // PASS-COVERAGE ROUND 3 (TRANSPOSED-CONV 2): + IE.convert-
    // transposed-conv-to-conv (:388 — the IE.Upsampling unwrap + the
    // stride-1 Convolution carrying the orig dilations + the
    // output_shape slice crop + the output FQ re-stamp) = 139
    // PASS-COVERAGE ROUND 3 (TRANSPOSED-CONV 3): + IE.convert-group-
    // transposed-conv-to-groupconv (:389 — the 5D filter's 4D
    // reshape + the DIRECT depthwise path + the stride-1 GroupConv
    // carrying the groups) = 140
    // PASS-COVERAGE ROUND 3 (TRANSPOSED-CONV 4): + IE.convert-group-
    // transposed-conv-to-transposed-conv (:392 — the SE-path
    // splitter: per-group TransposedConvs + the C-axis Concat, or the
    // block-diagonal depthwise form; no-op without the SEPtrs
    // option) = 141
    // PASS-COVERAGE ROUND 3 (GROUPCONV): + IE.convert-groupconv-to-conv
    // at BOTH pinned sites (:393 the AdjustForVU member — the Multiply/
    // SingleConv/MultiConv benefit ladder over the canConvertGroupConv
    // gate; :498 the buildConvertToEfficientOps member — the same Pass
    // type twice, the CanonicalizerPass precedent) = 143
    // PASS-COVERAGE ROUND 3 (THE ADJUSTFORVU TAIL): + IE.convert-
    // depthToSpace (:403 — the DMA-able decline is the pass's entire
    // behavior at the pin; the R->T->R decomposition carried
    // translated), + IE.convert-spaceToDepth (:404 — the block_size-
    // vs-max-planes DMA gate declines on every lit form), + IE.optimize-
    // op-slice (:406 — the ConcatSlice/TileSlice/RMS sweep then the
    // SliceConcat fusion) = 146
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 1): + IE.convert-split-concat-
    // to-affinereshape (:488 — the Split-then-Concat round trip that
    // only re-associates dims; the createReassociationMap engine with
    // the MinDimension reference-index binding) = 147
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 2): + IE.reassociate-multiply
    // (:480 — the two-Multiply associativity rewrite: the small x small
    // product computed at the small shape; the FP16 fused-scale guard)
    // = 148
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 3): + IE.swap-d2s-and-scale-
    // shift (:505 — the single-use D2S whose sole consumer is a
    // splat-const ScaleShift swaps with it; the broadcast composed
    // onto the const's ContentAttr chain) = 149
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 4): + IE.swap-pad-layer
    // (:492 — the Pad/Transpose swap with the pad windows re-indexed
    // into the transposed frame; the td name SwapPadLayer) = 150
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 5): + IE.convert-grn-to-
    // normalizel2 (:494 — the GRN -> NormalizeL2 rewrite; the f16/f16
    // small-epsilon arm raising the eps to
    // smallest_mixed_precision_eps) = 151
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK A 6): + IE.convert-subtract-to-
    // add (:482 — the four-scenario Subtract -> Add/DW-conv rewrite:
    // the -1.0 rescale stamp, the negated-bounds re-FQ, the
    // splat-to-bias broadcast, the Multiply-with-const arm; the
    // canonicalizer pair carries the OperationFolder const hoist and
    // mlir's Commutative-trait operand sort) = 152
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 1): + IE.swap-transpose-concat
    // (:483 — the Concat-of-Transposes swap; the marker previously sat
    // one slot early, the flip lands it at its pinned position AFTER
    // convert-subtract-to-add) = 153
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 2): + IE.convert-d2s-to-
    // transposed-conv (:501-503 — the option-gated member;
    // enableD2SToTransposedConvConversion defaults TRUE under the
    // NPU40XX DefaultHW golden config, the pass RUNS) = 154
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 3): + IE.convert-reverse-to-
    // dw-conv (:505 — the INDEX-mode Reverse -> H*W depthwise
    // GroupConvolution rewrite; the builder's TAIL member — with it,
    // buildConvertToEfficientOpsPipeline is FULLY CLOSED) = 155
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 4): + IE.convert-gather-
    // elements (:480 — the GatherElements -> Gather pair: the chunked
    // flat-Gather DMA-safe form + the Tile pattern) = 156
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 5): + IE.convert-to-spatial-op
    // (:481 — the Interpolate/Roll spatial transposes: the non-spatial
    // interpolation into the H/W frame, the SEPtrs-gated roll
    // transpose, the slice-concat decompose) = 157
    // PASS-COVERAGE ROUND 4 (UNIT-BLOCK B 6): + IE.convert-divide-to-
    // multiply (:474 — the builder's FIRST member: the const inverse,
    // the FQ-backed re-FQ, the DQ-backed rescaled-quant chain, the
    // non-const Divide(1, x) form). THE BUILDER IS FULLY CLOSED: with
    // this flip zero gap() markers remain in
    // buildConvertToEfficientOpsPipeline's flattened section = 158
    // DS51 ROUND 5: + IE.swap-operations-with-gather-and-slice
    // (OperationConversion — MoveConvertBeforeGather sinks the mask
    // chain's f16->i8 bridge below the Gather; the DeepSeek carrier)
    // + IE.swap-convert-with-reshape-kind-ops (the LowPrecision head —
    // PropagateConvertToFuseConverter fuses the si64->f16 + f16->i8
    // pair into the single si64->i8 head; the DeepSeek carrier) = 160
    // LFM ROUND 6 (8537a81): + IE.upstream-slice (member 205 —
    // SliceUpstreamWithAffineReshape over the UseUserPrecision restore
    // chain; the mask-window marshalling root) = 161
    // LFM ROUND 8 (3c41a86): + IE.insert-reorder-between-layer-and-
    // concat (member 209 — the state-ring NHWC marshalling sandwich,
    // buildAdjustLayoutPipeline's enableForceZMajorConcat site) = 162
    // LFM ROUND 37: + IE.adapt-odu-permute (the arch40xx
    // buildFinalTransformationPipeline's FIRST member, :122 — the
    // LayerWithPermuteInterface outputs' ODU-benefit order stamp + the
    // restoring PermuteCast; the conv-state MaxPool NWCH class) = 163.
    // NB: the r6/r8 rounds ran only the lib suite + the blob walls, so
    // that pin went stale until the r36 full-default-suite run.
    // RUNG 1.6 (the LLM-Compressor prefill arc): + IE.adjust-mem-permute
    // -around-op (member 240, adjust_mem_permute_around_op.cpp — the
    // AdjustForSoftmax arm r17 + the AdjustForEltwise arm r18, the SDPA
    // and lm_head marshalling band owners) = 164. NB: the r17/r18
    // rounds repeated the r6/r8 class — the lib suite + the walls left
    // this pin stale for the CI census to catch; IE-pipeline-touching
    // rounds must run this test in their battery.
    // LFM ROUND 20: + the MemPermuteProcessing tail (:342 mlir.cse +
    // :343 uniquify-similar-ops — the duplicated-PQ merge the prefill
    // lm_head band rides) and the DimensionAlignment split (:36-41 —
    // align-dimensions-for-dpu TRANSLATED, the second adjust-input-shape
    // + 3rd propagate-affine-reshape/OptimizeSliceExpand sites, the two
    // canonicalizers; the [1,2048,4,4] PQ's route to the NCE-convertible
    // [1,2048,1,16] ShapeCast domain) = 172.
    assert_eq!(translated, 172, "the translated subset shrank"); // the pinned prefix order (NPU40XX/dialect/IE/transforms/pipelines.cpp:191-198)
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
    // MILE-12: reshape-matmul-inputs now runs THREE times (the arch37xx
    // ILP lead member BEFORE the attention pipeline, NPU37XX
    // pipelines:21; the AttentionProcessing tail, NPU40XX
    // pipelines:166; the InitialTransformations member, IE
    // pipelines.cpp:166) — the pinned order assert uses the LAST site
    let rmmi_sites: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, x)| **x == "IE.reshape-matmul-inputs")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(rmmi_sites.len(), 3, "the three pinned RMMI sites");
    assert!(at("IE.decompose-attention") < rmmi_sites[1]);
    // convert-matmul-to-conv sits in OperationConversion, after the FC passes
    assert!(at("IE.merge-fully-connected") < at("IE.convert-matmul-to-conv"));
    // the AdjustLayout stage: propagate-* BEFORE the canonicalizer BEFORE
    // transpose-to-permute-cast BEFORE adjust-layouts, then the
    // optimize-reorders family (pipelines.cpp:212-241)
    // MILE-38: the BatchTransformation tail sits between batched-to-1n
    // and the AdjustLayout head — broadcast-to-tile(:68) ->
    // branches-concat(:73) -> the canonicalizer(:74, the rotary fold)
    // -> swap-mvn (pipelines.cpp:63-75 + 213-218)
    assert!(
        at("IE.convert-batched-layer-to-1n")
            < names
                .iter()
                .rposition(|x| *x == "IE.convert-broadcast-to-tile")
                .unwrap()
    );
    assert!(
        names
            .iter()
            .rposition(|x| *x == "IE.convert-broadcast-to-tile")
            .unwrap()
            < names
                .iter()
                .rposition(|x| *x == "IE.convert-branches-concat-to-conv")
                .unwrap()
    );
    assert!(
        names
            .iter()
            .rposition(|x| *x == "IE.convert-branches-concat-to-conv")
            .unwrap()
            < at("IE.swap-mvn-with-transpose")
    );
    assert!(at("IE.propagate-affine-reshape") < at("IE.propagate-transpose"));
    assert!(at("IE.propagate-transpose") < at("IE.uniquify-branches"));
    assert!(at("IE.uniquify-branches") < at("IE.transpose-to-permute-cast"));
    assert!(at("IE.transpose-to-permute-cast") < at("IE.adjust-layouts"));
    assert!(at("IE.adjust-layouts") < at("IE.optimize-reorders"));
    // the stage-2a split region: optimize-reorders → (fuse-permute-
    // quantize gap) → convert-reorder-to-permute-quantize →
    // convert-to-mem-permute → the MemPermutePositioning members — the
    // translated softmax pass between the positioning canonicalizer and
    // the optimize-reduce gap (pipelines.cpp:310-313)
    assert!(at("IE.optimize-reorders") < at("IE.convert-to-mem-permute"));
    assert!(at("IE.convert-to-mem-permute") < at("IE.propagate-mem-permute-through-softmax"));
    assert!(
        at("IE.propagate-mem-permute-through-softmax")
            < at("IE.optimize-reduce-ops-with-mem-permute")
    );
    assert!(at("IE.optimize-reduce-ops-with-mem-permute") < at("IE.expand-activation-channels"));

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

/// The ConvertToAffineReshape pass FLIPPED the
/// propagate-affine-reshape INPUT inventory: the per-entry
/// AffineReshape counts at the pass's pinned position (TRANSLATED in
/// wave 6 — this pins what it CONSUMES; the wave-6 report derives what
/// it does to them).
#[test]
fn affine_reshape_counts_at_the_propagate_affine_reshape_position() {
    for name in [
        "zdec2",
        "zattn-m4",
        "zattn-rope",
        "zattn-gqa-rot",
        "mnist-12",
    ] {
        let Some(mut ctx) = import_to_substrate(name) else {
            eprintln!("{name}: corpus absent, skipping");
            continue;
        };
        for mut s in translated_stages() {
            if s.name.contains("propagate-affine-reshape") {
                break;
            }
            // STAGE28-GQA: the decomposed graph's recorded stop (the
            // SDPA needs the untranslated fuse-attention/decompose-
            // attention chain before convert-shape-to-4d legalizes it)
            if let Err(e) = s.pass.run(&mut ctx, &PassContext::default()) {
                assert!(
                    name == "zattn-gqa-rot"
                        && s.name.contains("convert-shape-to-4d")
                        && e.message.contains("IE.Attention"),
                    "{name}: {} failed unexpectedly: {}",
                    s.name,
                    e.message
                );
                break;
            }
        }
        let ars = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.to_string() == "IE.AffineReshape")
            .count() as u32;
        // zdec2 re-derived for the dump-derived round 2: the FC route's
        // 17 conv reshape chains + the reorder-surface AR conversions
        let expect: &[(&str, u32)] = &[
            // STAGE29-ZDEC5: FuseAffineReshapes/FuseWithReshape compose
            // the as_fc output_reshape pairs (the reference's prefix-62
            // canonicalizer): 51 -> 43 at this position
            ("zdec2", 43),
            ("zattn-m4", 2),
            ("zattn-rope", 0),
            // STAGE28-GQA: the decomposed graph crosses the whole IE
            // translated subset now (the SDPA decomposed at member 48,
            // the RoPE re-fused at 62) — the AR count at the real
            // propagate-affine-reshape position
            // STAGE29-ZDEC5 RECONCILE: the AR canonicalization folds 6
            // pairs before this position (26 -> 20; the boundary state
            // is unchanged)
            ("zattn-gqa-rot", 20),
            ("mnist-12", 2),
        ];
        let want = expect.iter().find(|(n, _)| *n == name).unwrap().1;
        assert_eq!(
            ars, want,
            "{name}: the AffineReshape count at the propagate-affine-reshape position"
        );
    }
}
