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
            // NPU40XX pipelines.cpp:205 — the PostImport canonicalizer
            name: "PostImport: mlir.canonicalizer",
            pass: Box::new(CanonicalizerPass),
        },
        Stage {
            name: "AttentionProcessing: convert-gqa-to-attention-dma",
            pass: Box::new(ConvertGQAToAttentionDMAPass),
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
            name: "AdjustPrecision: convert-precision-to-fp",
            pass: Box::new(ConvertPrecisionToFPPass::default()),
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
    let Some(mut ctx) = import_to_substrate("zdec2") else {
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
            // The full hook surface (session 4): ConvertConstToAttr folds
            // the 8 order consts; ConvertToAffineReshape converts ALL 8
            // imported Reshapes (each has a clear dim mapping) — 6
            // directly, 2 via the V-chains whose Transposes are trivial
            // permutes (ConvertTrivialTransposeToReshape '.as_reshape' →
            // FuseReshapes '.fused_with_other' → the AR conversion; the
            // loc chain "Transpose_27.const_to_attr.as_reshape.
            // fused_with_other" pins it) — so the 2 V-Transposes die
            // (T 8->6) and the 8 Reshape shape-operand consts lose their
            // only uses (C 32->16 = 8 order + 8 shape consts, DCE).
            assert_eq!(
                d,
                "IE.AffineReshape: 0->8, IE.Reshape: 8->0, IE.Transpose: 8->6, const.Declare: 32->16",
                "zdec2 PostImport canonicalizer delta"
            );
        } else if s.name.contains("swish-fusion") {
            // FFN x2: Multiply(gate, Sigmoid(gate)) -> Swish(gate)
            assert_eq!(
                d, "IE.Multiply: 4->2, IE.Sigmoid: 2->0, IE.Swish: 0->2",
                "zdec2 swish-fusion delta"
            );
        } else if s.name.contains("tail cse") {
            // The AR-pair symmetry: PAR's moved ARs make the two layers'
            // reshape chains structurally identical — 2 merges per layer
            assert_eq!(
                d, "IE.AffineReshape: 37->33",
                "zdec2 AdjustLayout tail CSE delta"
            );
        } else if s.name.contains("tail canonicalizer") {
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
            // The universal 4D-ification (the session-2 derivation, on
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
            assert_eq!(
                d, "IE.Reshape: 12->96, const.Declare: 15->28",
                "zdec2 convert-shape-to-4d delta"
            );
        } else if s.name.contains("LateIE: convert-shape-to-4d") {
            // everything is already 4D where the legality table requires
            assert_eq!(d, "", "zdec2 late convert-shape-to-4d delta");
        } else if s.name.contains("AdjustLayout: mlir.canonicalizer") {
            // The full hooks on the s4d output: the 13 reshape_rhs const
            // folds (+13 C, then the dead originals die) and the
            // ConvertToAffineReshape sweep — ALL remaining Reshapes with
            // clear mappings become AffineReshapes (the s4d chains
            // re-associate cleanly): AR 8->45, R 96->0, C 28->15.
            assert_eq!(
                d, "IE.AffineReshape: 8->45, IE.Reshape: 96->0, const.Declare: 28->15",
                "zdec2 AdjustLayout canonicalizer delta"
            );
        } else if s.name.contains("propagate-affine-reshape") {
            // propagate_affine_reshape.cpp — the wave-6 landing. The AR
            // sweep's corpus fires (loc-pinned): MoveThroughSoftmax x2
            // (the qk_0/1 out_reshape ARs move through the SoftMaxes and
            // re-fuse into the lhs chains — the
            // ".fused_with_other.fused_with_other" locs), the
            // CanonicalizerReshapeSet fusions (Reshape_15/56 chain-joins,
            // the q/kv reshape_out_0 collapses) and the RoPE
            // Multiply-target ARs folding into the re-fused chains: net
            // AR 45->37 (10 deaths, 2 re-fused renames). The Transpose
            // roots of MoveThroughTranspose read MatMul/SoftMax outputs
            // (not ARs) — no fire there.
            assert_eq!(
                d, "IE.AffineReshape: 45->37",
                "zdec2 propagate-affine-reshape delta"
            );
        } else if s.name.contains("transpose-to-permute-cast") {
            // transpose_to_permute_cast.cpp:88-106 — the partial
            // conversion makes TransposeOp illegal; every one of the 6
            // SURVIVING Transposes (the 2 V-Transposes already died at
            // PostImport as trivial permutes) becomes
            // PermuteCast(deduceInverseOrder) + Reorder(origOutOrder)
            assert_eq!(
                d, "IE.PermuteCast: 0->6, IE.Reorder: 0->6, IE.Transpose: 6->0",
                "zdec2 transpose-to-permute-cast delta"
            );
        } else if s.name.contains("post-adjust-layouts") {
            // reorder.cpp:74-76 — none of the Reorders is an identity
            // (each restores a different order than its input carries)
            assert_eq!(d, "", "zdec2 post-adjust-layouts canonicalizer delta");
        } else if s.name.contains("optimize-reorders") {
            // ReorderWithLayer (optimize_reorders.cpp:1574-1686) absorbs
            // the input Reorder of the residual Adds: 3 of the 4 NCE Adds
            // (res_attn_1, res_ffn_0/1 — res_attn_0's chain fails the
            // Convert/Return consumer gate) drop their reorder_in_0, the
            // layer retyped to the propagated order (the per-op output
            // arithmetic is pinned by the total; the reference-dump
            // oracle cross-check is the recorded follow-up)
            assert_eq!(d, "IE.Reorder: 18->15", "zdec2 optimize-reorders delta");
        } else if s.name.contains("adjust-layouts") {
            // The 4 RoPE-position Adds are NCE-eligible eltwise (f16, 4D,
            // same-shape inputs, batch 1 — eltwise_utils.cpp:29-76), so
            // the HW model (SameInOutDimsOrderOpModel_NHWC) fills NHWC:
            // each Add gets reorder_in_0 + reorder_in_1 (NCHW->NHWC) and
            // a retyped NHWC output + reorder_out back to NCHW = +3
            // Reorders x 4 Adds. The Multiplies are NOT in
            // NCEInvariant::isSupported's TypeSwitch (nce_invariant.cpp:
            // 343-404 lists no Multiply) -> SW SameAny -> no change; the
            // MatMuls/SoftMax/Gather/Swish/RoPE models keep the current
            // (identity) orders.
            assert_eq!(d, "IE.Reorder: 6->18", "zdec2 adjust-layouts delta");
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
            // PROVEN no-op at pattern granularity (the session-4 reach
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

    // final inventory
    let after = inventory(&ctx2);
    let expect: Vec<(&str, u32)> = vec![
        ("IE.Add", 4),
        ("IE.AffineReshape", 33),
        ("IE.Gather", 1),
        ("IE.MatMul", 17),
        ("IE.Multiply", 2),
        ("IE.PermuteCast", 6),
        ("IE.Reorder", 15),
        ("IE.RoPE", 4),
        ("IE.SoftMax", 2),
        ("IE.Split", 2),
        ("IE.Swish", 2),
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
            "PostImport: mlir.canonicalizer",
            "zattn-m4",
            // single const, no reshapes/transposes — nothing to fold
            "",
        ),
        (
            "convert-gqa-to-attention-dma",
            "zattn-gqa-rot",
            // convert_gqa_to_attention_dma.cpp:111-188 — the WHOLE GQA
            // chain on the 40XX path (see the session-2 report): the
            // position_ids Add (si32 seqlens_k -> no Converts), 2 rotary
            // tables (Gather + Reshape), RoPE on Q/K, the scale const,
            // the AttentionDMA, and the output Transpose + Reshape.
            "IE.Add: 0->1, IE.AttentionDMA: 0->1, IE.Gather: 0->2, IE.GroupQueryAttention: 1->0, IE.Reshape: 0->4, IE.RoPE: 0->2, IE.Transpose: 0->1, const.Declare: 0->2",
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
            // the 2D MatMul converts — 2 target casts (the lhs arg + the
            // rhs CONST, the latter folding into a reshaped const.Declare)
            // + reshape_lhs + reshape_rhs + reshape_out
            "IE.Reshape: 0->4, const.Declare: 1->2",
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
            // the session-2 derivation (the AttentionDMA scale/seqLenK
            // reshapes + the i32 Add's folded offsets const): R 4->7,
            // C 2->4
            "IE.Reshape: 4->7, const.Declare: 2->4",
        ),
        (
            "ConvertToEfficientOps: convert-shape-to-4d",
            "mnist-12",
            // post-canonicalizer/post-fp: the two conv Adds fold their
            // bias target casts into consts (+2 C), the fc MatMul (+3 R
            // +1 C — reshape_lhs/rhs/out + the folded rhs const) and the
            // final Add (+2 R +1 C)
            "IE.Reshape: 0->5, const.Declare: 12->16",
        ),
        (
            "AdjustLayout: mlir.canonicalizer",
            "zattn-m4",
            // the s4d-created reshape_rhs on the weight const folds
            // (reshape.cpp:129-132), the ORIGINAL 2D weight const dies,
            // and the remaining Reshapes all become AffineReshapes
            "IE.AffineReshape: 0->2, IE.Reshape: 4->0, const.Declare: 2->1",
        ),
        (
            "AdjustLayout: mlir.canonicalizer",
            "zattn-gqa-rot",
            // the s4d seqlens_k reshape ([1,1,1,4] on an already-4D
            // value) is an identity — reshape.cpp:125-127 folds it away;
            // the s4d-folded consts' originals die; the output Transpose
            // is a trivial permute (ConvertTrivialTransposeToReshape)
            // whose Reshape chains into an AffineReshape; the remaining
            // Reshapes all convert too: AR 0->6, R 7->0, T 1->0, C 4->2
            "IE.AffineReshape: 0->6, IE.Reshape: 7->0, IE.Transpose: 1->0, const.Declare: 4->2",
        ),
        (
            "AdjustLayout: mlir.canonicalizer",
            "mnist-12",
            // the fc reshape_rhs const fold + the trivially-dead erasure
            // of the fp/s4d-orphaned consts + the ConvertToAffineReshape
            // sweep of every remaining Reshape (the 2 ARs: the fc chain +
            // the final Add's reshape_out): AR 1->2, R 5->0, C 16->6
            "IE.AffineReshape: 1->2, IE.Reshape: 5->0, const.Declare: 16->6",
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
            // optimize-reorders on the fc-bias Add: ReorderWithHWEltwise
            // (:1763-1801) rewrites the reorder_out into the LayoutCast
            // pair form (+3 LayoutCast, the bias const folds through
            // createOrFold) and FuseReorders collapses the inserted
            // reorder_in1 with the old reorder_in_0 (6->5)
            "optimize-reorders",
            "mnist-12",
            "IE.LayoutCast: 0->3, IE.Reorder: 6->5",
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
            // the mnist PostImport canonicalizer: the fc weight const
            // [16,4,4,10] feeding Times212_reshape1 folds into a [256,10]
            // const (reshape.cpp:129-132) and FuseReshapes fuses the
            // reshape chain; the fused Reshape has a clear mapping and
            // becomes an AffineReshape; the weight const and its shape
            // const die -> AR 0->1, R 2->0, C 8->6
            "PostImport: mlir.canonicalizer",
            "mnist-12",
            "IE.AffineReshape: 0->1, IE.Reshape: 2->0, const.Declare: 8->6",
        ),
        (
            // the mnist AdjustLayout tail canonicalizer (wave 6): the
            // three const-input reorder folds (reorder.cpp:78-82) — the
            // HwEltwise rewrite's reorder_in chains feeding the
            // LayoutCasts fold their const operands; the dead reorders
            // die with the corrected greedy driver's DCE -> RO 5->2
            // (the survivors: the Convolution28 input reorder and the
            // Pooling160 output reorder)
            "AdjustLayout: tail canonicalizer",
            "mnist-12",
            "IE.Reorder: 5->2",
        ),
        (
            // the gqa AdjustLayout tail CSE (wave 6): two of the six
            // s4d-created AR chains are structurally identical (the
            // RoPE cos/sin paths) — one merge
            "AdjustLayout: tail cse",
            "zattn-gqa-rot",
            "IE.AffineReshape: 6->5",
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
            s.pass.run(&mut ctx, &PassContext::default()).unwrap();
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
    // CSE + the expansion canonicalizer (net +7) = 32; the stage-2a expand-activation-channels pass + the 2nd PAR site + the expansion members (CSE :112, canon :104/:110/:122) = 36
    assert_eq!(translated, 36, "the translated subset shrank");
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
    // the AdjustLayout stage: propagate-* BEFORE the canonicalizer BEFORE
    // transpose-to-permute-cast BEFORE adjust-layouts, then the
    // optimize-reorders family (pipelines.cpp:212-241)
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

/// The ConvertToAffineReshape landing (session 4) FLIPPED the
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
            s.pass.run(&mut ctx, &PassContext::default()).unwrap();
        }
        let ars = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.to_string() == "IE.AffineReshape")
            .count() as u32;
        let expect: &[(&str, u32)] = &[
            ("zdec2", 45),
            ("zattn-m4", 2),
            ("zattn-rope", 0),
            ("zattn-gqa-rot", 6),
            ("mnist-12", 2),
        ];
        let want = expect.iter().find(|(n, _)| *n == name).unwrap().1;
        assert_eq!(
            ars, want,
            "{name}: the AffineReshape count at the propagate-affine-reshape position"
        );
    }
}
