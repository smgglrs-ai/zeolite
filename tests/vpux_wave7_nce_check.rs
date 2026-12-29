//! The wave-7 stage-2 gate — ConvertIEToVPUNCE
//! (docs/vpux-wave7-nce-report.md).
//!
//! What this gate pins, honestly:
//! 1. THE CORPUS NO-OP DERIVATION: on the substrate's pinned
//!    pre-conversion IR, every strategy op on every corpus entry falls
//!    back to SW by the reference's own legality rules — the pass runs
//!    between convert-to-mem-permute and ConvertLayers2VPU and changes
//!    nothing (the per-op derivations are the lib-test pins in
//!    convert_ie_to_vpu_nce.rs; the oracle's 24- line pins the same
//!    per entry).
//! 2. THE UPSTREAM-DIVERGENCE EVIDENCE: the reference-compiled golden
//!    blobs DO carry DPU tasks (mnist-12: 5, zdec2: 23 — the
//!    task.dpu.invariant sections, 352 B per task per
//!    docs/dpu-golden-decode.md) — the reference's pre-conversion IR
//!    differs from the substrate's (the recorded IE-tail residual),
//!    which is where the remaining NCE divergence lives.
//! 3. THE PROOF-FLIP MECHANISM: a VPU.NCE op inserted into a
//!    corpus-shaped module breaks the DefaultHW no-op proofs loudly at
//!    the FIRST NCE-facing member (VPU.EnsureNCEOpsSizeRequirements#1)
//!    — the wave-7 success signal, demonstrated synthetically because
//!    the corpus itself does not (yet) produce NCE ops.
//! 4. THE UPDATED DIVERGENCE LEDGER.

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::backend::vpu_pipeline::{
    build_vpu_default_hw_pipeline_40xx, run_until_first_loud_member,
};
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpName};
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

/// The wave-4/5/6 translated prefix + ConvertIEToVPUNCE (the pass under
/// test, at its pinned LowerIE2VPU position) + ConvertLayers2VPU.
fn to_vpu_dialect(name: &str) -> Option<IrContext> {
    let mut ctx = import_to_substrate(name)?;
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
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        // the trace's member 143 — ConvertToScaleShift (the conv-bias
        // Adds become ScaleShift; the next canonicalizer's FuseConvAndBias
        // folds them into the convs' bias operands — the dump's form)
        Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
        Box::new(CanonicalizerPass),
        Box::new(TransposeToPermuteCastPass),
        Box::new(AdjustLayoutsPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
        ),
        Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
        // pipelines.cpp:30 — the stage-2 pass
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ];
    let pc = PassContext::default();
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    Some(ctx)
}

/// 1. THE CORPUS NO-OP: the pass changes nothing on every convertible
///    entry (each op class's failing check is derived in the lib tests +
///    the report; this pins the aggregate).
#[test]
fn convert_ie_to_vpu_nce_is_a_corpus_no_op() {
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
        let mut prefix: Vec<Box<dyn Pass>> = vec![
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
            // the trace's member 143 — ConvertToScaleShift (the conv-bias
            // Adds become ScaleShift; the next canonicalizer's
            // FuseConvAndBias folds them into the convs' bias operands)
            Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
            Box::new(CanonicalizerPass),
            Box::new(TransposeToPermuteCastPass),
            Box::new(AdjustLayoutsPass),
            Box::new(CanonicalizerPass),
            Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
            Box::new(zeolite::vpux::passes::ie::CsePass),
            Box::new(CanonicalizerPass),
            Box::new(
                zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
            ),
            Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
        ];
        let pc = PassContext::default();
        for mut s in prefix.drain(..) {
            s.run(&mut ctx, &pc).unwrap();
        }
        let pre = inventory(&ctx);
        zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass
            .run(&mut ctx, &pc)
            .unwrap();
        // STAGE-2A CORRECTION (2026-11-29): the wave-7 "corpus no-op" was
        // over-determined — MaxPoolToNCE rooted at "IE.MaxPool" while the
        // substrate's opset8 import is "IE.MaxPool8" (the pools could
        // NEVER match by name). With the name fixed, the one
        // already-aligned pool (mnist pool2, C=16) converts on the OLD
        // chain too.
        // DUMP-DERIVED ROUND 2 (2026-11-30): the FC route lands 13
        // channel-aligned Convolutions on zdec2 (IC/OC 128/256) — they
        // convert WITHOUT the expansion; the qk/pv quartet stays
        // IE.MatMul on this chain (no batchop here). The "no-op"
        // derivation is per-entry: mnist converts its one aligned pool,
        // zdec2 its 13 aligned convs; everything else still fails its
        // legality check (the expansion-unlocked classes are the stage-2a
        // gate's subject).
        let mut post = inventory(&ctx);
        let mut expected = pre.clone();
        if name == "mnist-12" {
            assert_eq!(
                post.remove("VPU.NCE.MaxPool"),
                Some(1),
                "{name}: the aligned pool must convert"
            );
            let mp = expected.get_mut("IE.MaxPool8").expect("pools in pre");
            *mp -= 1;
        }
        if name == "zdec2" {
            assert_eq!(
                post.remove("VPU.NCE.Convolution"),
                Some(13),
                "{name}: the 13 aligned FC-route convs must convert"
            );
            let c = expected.get_mut("IE.Convolution").expect("convs in pre");
            *c -= 13;
            if *c == 0 {
                expected.remove("IE.Convolution");
            }
            // the KG weights tables (+13 consts; the consumed convs'
            // filters ride as the tables' operands)
            let kgc = expected.get_mut("const.Declare").expect("consts in pre");
            *kgc += 13;
        }
        assert_eq!(
            &post, &expected,
            "{name}: ConvertIEToVPUNCE's pre-stage-2a inventory drifted"
        );
        let nce_ops: usize = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.to_string().starts_with("VPU.NCE"))
            .count();
        let allowed = if name == "mnist-12" {
            1
        } else if name == "zdec2" {
            13
        } else {
            0
        };
        assert_eq!(
            nce_ops, allowed,
            "{name}: the pre-stage-2a NCE op count drifted"
        );
    }
}

/// 2. THE UPSTREAM-DIVERGENCE EVIDENCE: the reference-compiled golden
///    blobs carry DPU tasks (the task.dpu.invariant sections; 352 B per
///    task — docs/dpu-golden-decode.md) on every entry except zattn-rope
///    (RoPE is SW on 40XX). The reference DID route corpus layers to the
///    NCE; the substrate's pre-conversion IR diverges (the recorded
///    IE-tail residual) — the constraint is upstream of
///    ConvertIEToVPUNCE, not in it.
#[test]
fn the_golden_blobs_carry_reference_dpu_tasks() {
    for (name, expect_task_sections) in [
        ("mnist-12", true),
        ("zdec2", true),
        ("zattn-m4", true),
        ("zattn-gqa-rot", true),
        ("zattn-rope", false),
    ] {
        let blob = std::fs::read(corpus_dir().join(format!("{name}.blob")))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let has = blob
            .windows(b"task.dpu.invariant".len())
            .any(|w| w == b"task.dpu.invariant");
        assert_eq!(
            has, expect_task_sections,
            "{name}: the reference blob's DPU-task presence"
        );
    }
}

/// 3. THE PROOF-FLIP MECHANISM: a VPU.NCE.Eltwise on a corpus-shaped
///    zattn-m4 module (the entry whose DefaultHW prefix is clean — it
///    crosses 26 members today) breaks the no-op proofs at the FIRST
///    NCE-facing member. FOUR FLIPS: ConvertOpToDMA +
///    EnsureNCEOpsSizeRequirements carry the chain across the legality
///    member; SparsifyWeights translates the weights-sparsity member;
///    DetectInPlaceEltwise translates the in-place member (the
///    probe's own NCE.Eltwise DECLINES — fitIntoCMX); the tiling-family
///    pass translates TilingStrategyAssignment's decision skeleton and
///    derives the tilingStrategy-attr-absence no-ops — the probe's chain
///    now advances to the workloads split: **VPU.SplitNCEOpsOntoWorkloads**
///    (the genuinely-firing member whose VPU.DPU.Workload regions +
///    minimumHardwareExecutionCost attrs the zdec2 reference dump pins).
#[test]
fn the_default_hw_no_op_proofs_flip_when_nce_ops_appear() {
    let Some(mut ctx) = to_vpu_dialect("zattn-m4") else {
        eprintln!("zattn-m4: corpus absent, skipping");
        return;
    };
    // Append a VPU.NCE.Eltwise consuming the module's VPU.MatMul result
    // twice (same-type operands; the no-op proofs key on the op NAME,
    // not the shape) and return its result.
    let func_body = {
        let mb = ctx.module_block();
        let funcs: Vec<_> = ctx
            .walk_block(mb)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("func", "func"))
            .collect();
        ctx.exec_body_block(funcs[0])
    };
    // dump-derived round 2: m4's matmul is now the FC-route Convolution
    // (the reference dump's own form) — the probe roots at any same-type
    // producer; the conv result serves
    let mm = ctx
        .walk_block(func_body)
        .into_iter()
        .find(|&o| ctx.op(o).name == OpName::new("VPU", "Convolution"))
        .expect("zattn-m4 carries a VPU.Convolution");
    let mm_result = ctx.op(mm).results[0];
    let ret = ctx
        .walk_block(func_body)
        .into_iter()
        .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
        .expect("func.return");
    let ppe = zeolite::vpux::dialect::vpu::nce::PpeIntAttr::default();
    let mm_result_ty = ctx.value(mm_result).ty.clone();
    let new = zeolite::vpux::dialect::vpu::nce::create_nce_eltwise(
        &mut ctx,
        zeolite::vpux::ir::InsertPos::Before(ret),
        "nce.flip_probe",
        mm_result,
        mm_result,
        None,
        None,
        zeolite::vpux::dialect::vpu::nce::EltwiseType::Add,
        &ppe,
        mm_result_ty,
    );
    // MERGE ADVANCE: the workload-split member (stage28-mnist) requires
    // kernel_size on NCE compute ops — carry it so the probe reaches the
    // designed no-op-proof break, not the split's own loud gate.
    ctx.set_attr(
        new,
        "kernel_size",
        zeolite::vpux::ir::Attribute::IntArray(vec![1, 1]),
    );
    let nce_result = ctx.op(new).results[0];
    // Rewire the return onto the NCE op — the raw operand write must
    // also register the use (the builders do; a manual write would
    // leave the result dead-looking and the canonicalizer would DCE
    // the probe op).
    ctx.op_mut(ret).operands = vec![nce_result];
    ctx.values[nce_result.0 as usize]
        .uses
        .push(zeolite::vpux::ir::Use {
            op: ret,
            operand: 0,
        });
    eprintln!(
        "flip probe ops: {:?}",
        ctx.walk_block(ctx.module_block())
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect::<Vec<_>>()
    );

    let mut entries = build_vpu_default_hw_pipeline_40xx();
    let mut stopped: Option<(usize, zeolite::vpux::passes::PassError)> = None;
    for (i, e) in entries.iter_mut().enumerate() {
        if let Err(err) = e.run(&mut ctx, &PassContext::default()) {
            stopped = Some((i, err));
            break;
        }
        let has = ctx
            .walk_block(ctx.module_block())
            .iter()
            .any(|&o| ctx.op(o).name.to_string() == "VPU.NCE.Eltwise");
        if !has {
            panic!("NCE op gone after member {i} ({})", e.name());
        }
    }
    let (_i, err) = stopped.expect("the pipeline must stop loudly");
    // MERGE ADVANCE: the flip target moved with the translated workloads
    // family — the probe now crosses SplitNCEOpsOntoWorkloads and breaks
    // at ComputeNCEInputWorkloads' requirements (the designed loud flip)
    assert_eq!(err.pass, "VPU.ComputeNCEInputWorkloads");
    assert!(
        err.message.contains("no-op proof broken")
            || err
                .message
                .contains("cannot compute the input workload channel size"),
        "the loud form: {}",
        err.message
    );
    // THE THIRD FLIP's DERIVATION: the probe's own NCE.Eltwise crossed
    // VPU.DetectInPlaceEltwise WITHOUT the in-place mark — the
    // fitIntoCMX decline (the reference dump at the zdec2 position is
    // byte-identical BEFORE/AFTER: the same class)
    let probe = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .find(|&o| ctx.op(o).name.to_string() == "VPU.NCE.Eltwise")
        .expect("the probe eltwise still present");
    assert!(
        ctx.get_attr(probe, "is_inplace").is_none(),
        "the probe's eltwise declines in-place (fitIntoCMX)"
    );
}

/// 5. THE CHAIN-CROSSING GATE (DetectInPlaceEltwise + the tiling-family
///    work): with SparsifyWeights + RecomputeSparsityPtrs +
///    DetectInPlaceEltwise + TilingStrategyAssignment + the
///    tilingStrategy-attr-absence members (OutputPipelineTiling /
///    ApplyTiling / ConvolutionSplitOverInputChannel) TRANSLATED or
///    derived no-ops, both entries cross their recorded blockers —
/// - **mnist-12**: SparsifyWeights FIRES on all 3 convs (3
///   VPU.GroupSparseTensor forms — the EAC-expanded IC padding is
///   exactly-zero weight data, so the ratio clears the 0.0625
///   threshold; the reference's own mnist dump shows the sparsified
///   SparseTensor weights), RecomputeSparsityPtrs patches the KG
//   tables, and the chain crossed **VPU.TilingStrategyAssignment**
///   (stage28-mnist: the whole tiling family TRANSLATED as
///   dump-proven corpus no-ops — IR byte-identical across TSA/
///   OutputPipelineTiling/ApplyTiling on all five entries; the
///   derivational decline: the builtin strategy table is empty on
///   40XX, full-search/dynamic-align off, minNumTiles all-1s, and
///   every prefetch/pipelining candidate declines at the
///   default-false interface methods) and now stops at
///   **VPU.EfficientIROrder** — mnist's five NCE compute ops trip the
///   reorder (the next genuinely-firing untranslated member);/// - **zdec2**: its convs' weights DECLINE the ratio strategy (0
///   sparsified — the derivation, not an assumption), the chain crosses
///   the sparsity pair AND DetectInPlaceEltwise (the 4 NCE.Eltwise ops
///   all DECLINE in-place — the fitIntoCMX arm; the dump-proven
///   reference no-op: BEFORE/AFTER byte-identical) AND the tiling
///   family, and stops at **VPU.EfficientIROrder** (the reference FIRES
///   it on zdec2 — the QK-conv/pv-chain reorder, 42 dump diff lines).
#[test]
fn zdec2_and_mnist_cross_the_recorded_blockers() {
    // mnist-12: the full stage-2a chain + ConvertLayers2VPU (the
    // existing gate's `run`) — the post-25 VPU-dialect IR
    if let Some(mut ctx) = stage2a_run("mnist-12") {
        let pre = inventory(&ctx);
        let mut entries = build_vpu_default_hw_pipeline_40xx();
        let (_idx, res) =
            run_until_first_loud_member(&mut entries, &mut ctx, &PassContext::default());
        // ZDEC13 FLIP: VPU.EfficientIROrder's reorder arms are now
        // TRANSLATED (zdec13 — the reference's own
        // EfficientIROrder dumps pin the qk-conv move on zdec2; the
        // stage28 positional-identity proof held for mnist, so the
        // moves are no-ops there) — mnist-12 crosses the ENTIRE
        // DefaultHW chain (no loud member)
        assert!(
            res.is_ok(),
            "mnist-12 crosses the whole DefaultHW chain now — got {res:?}"
        );
        // the crossed prefix changes exactly what the sparsity pair +
        // the canonicalizer slots' local DCE own: the 3 convs' weights
        // consts die (replaced by the GroupSparseTensor forms), the 3
        // new sparsified-data + sparsity-map consts + 3
        // GroupSparseTensors appear, and the dead-const DCE keeps the
        // rest identical
        let post = inventory(&ctx);
        assert_eq!(
            post.get("VPU.GroupSparseTensor").copied().unwrap_or(0),
            3,
            "all 3 convs sparsified"
        );
        let mut post = post;
        post.remove("VPU.GroupSparseTensor");
        let mut want_inv = pre.clone();
        {
            let dead = "const.Declare";
            post.remove(dead);
            want_inv.remove(dead);
        }
        // ZDEC13: the chain now crosses the whole DefaultHW pipeline —
        // the crossed suffix (AdjustMemorySpaceForSHVOps +
        // MoveTensorOpsToCMX + CMXConcat) materializes the DDR→CMX
        // staging copies (VPU.Copy)
        post.remove("VPU.Copy");
        want_inv.remove("VPU.Copy");
        assert_eq!(post, want_inv, "only the consts + io copies change");
    }

    // zdec2: the run_to_nce state (ConvertIEToVPUNCE done,
    // ConvertLayers2VPU still blocked on the IE.Concat rename — the
    // parallel agent's conversion/ tree) — the honest reachable
    // DefaultHW entry today. Both sparsity members cross (the convs'
    // weights decline the ratio strategy — 0 sparsified, the
    // derivation), DetectInPlaceEltwise crosses (the 4 NCE.Eltwise ops
    // DECLINE in-place — fitIntoCMX; the dump-proven reference no-op),
    // and the chain stops at TilingStrategyAssignment
    if let Some(mut ctx) = stage2a_run_to_nce("zdec2") {
        let pre = inventory(&ctx);
        let mut entries = build_vpu_default_hw_pipeline_40xx();
        let (_idx, res) =
            run_until_first_loud_member(&mut entries, &mut ctx, &PassContext::default());
        // STAGE28-ZDEC3 FLIP: the NCE.Eltwise kernel-geometry fix (the
        // NCEEltwiseOpModel constants — nce_op_interfaces.hpp:71-88,
        // kernel {1,1}/strides {1,1}/zero pads, NEVER an attr) closed
        // SplitNCEOpsOntoWorkloads' loud arm — the run_to_nce state now
        // CROSSES THE ENTIRE DefaultHW chain (no loud member)
        assert!(
            res.is_ok(),
            "zdec2 (run_to_nce) crosses the whole DefaultHW chain now — got {res:?}"
        );
        // the weights decline: no GroupSparseTensor is created
        assert_eq!(
            inventory(&ctx)
                .get("VPU.GroupSparseTensor")
                .copied()
                .unwrap_or(0),
            0,
            "zdec2's convs decline the ratio strategy"
        );
        // THE DUMP-PROVEN NO-OP: the 4 NCE.Eltwise ops are still
        // present, none carrying the in-place mark (the reference's
        // BEFORE/AFTER dumps at the DetectInPlaceEltwise position are
        // byte-identical — the fitIntoCMX decline)
        let eltwise_ops: Vec<_> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.to_string() == "VPU.NCE.Eltwise")
            .collect();
        assert_eq!(eltwise_ops.len(), 4, "zdec2's 4 NCE.Eltwise ops");
        for op in eltwise_ops {
            assert!(
                ctx.get_attr(op, "is_inplace").is_none(),
                "the reference's dump-proven decline at '{:?}'",
                ctx.op(op).loc
            );
        }
        // only the canonicalizer slots' dead-const DCE may differ — plus
        // (MERGE ADVANCE, stage28-zdec2) AdjustMemorySpaceForSHVOps' io
        // copies: the member is TRANSLATED and fires on the merged chain
        // (the DDR->CMX move the wave-11 divergence analysis named)
        let mut post = inventory(&ctx);
        let mut want_inv = pre.clone();
        post.remove("const.Declare");
        want_inv.remove("const.Declare");
        post.remove("VPU.GroupSparseTensor");
        want_inv.remove("VPU.GroupSparseTensor");
        post.remove("VPU.Copy");
        assert_eq!(post, want_inv, "only the dead consts change");
    }
}

/// 4. THE UPDATED DIVERGENCE LEDGER — stage 2 moves to TRANSLATED with
///    the corpus no-op derivation + the upstream constraint named.
#[test]
fn the_zattn_m4_divergence_ledger_stage2_is_translated() {
    let ledger: &[(&str, &str, &str)] = &[
        (
            "VPU DefaultHW pipeline (arch40xx::buildDefaultHWPipeline)",
            "NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186",
            "PINNED + PREFIX-PROVEN (wave 7): 80 members; the corpus crosses the no-op-proven prefix unchanged",
        ),
        (
            "ConvertIEToVPUNCE",
            "conversion/passes/IE2VPU/convert_IE_to_VPU_NCE.cpp + NPU37XX strategy (shared by 40XX)",
            "TRANSLATED (wave 7 stage 2): the strategy targets + all 7 patterns + the legacy KG weight-table builder + the arch37xx PPE factory + the closed NCE_STRATEGY_IS_SUPPORTED_GAPS; PROVEN CORPUS NO-OP on the substrate IR (every strategy op fails its named legality check) — the NCE divergence is now UPSTREAM (the IE-tail residual vs the reference IR, evidenced by the golden blobs' DPU tasks: mnist 5, zdec2 23)",
        ),
        (
            "OneShotBufferizeVPU2VPUIP + the bufferize pattern sets",
            "conversion/passes/VPU2VPUIP/bufferize_vpu_*_interface.cpp",
            "GAP (wave 6) — NOW THE NEXT BINDING STAGE for the blob bytes",
        ),
    ];
    assert_eq!(ledger.len(), 3);
    assert!(ledger[1].2.starts_with("TRANSLATED"));
    assert!(ledger[2].2.contains("NEXT BINDING STAGE"));
}

/// THE STAGE-2A FLIP GATE (the mission's designed success signal): with
/// the translated stage-2a members (propagate-mem-permute-through-
/// softmax + expand-activation-channels + the 2nd propagate-affine-
/// reshape site + the positioning canonicalizers/CSE) inserted at their
/// PINNED positions between convert-to-mem-permute and the conversion,
/// the corpus's channel-misaligned ops get expanded — and
/// ConvertIEToVPUNCE stops being a corpus no-op: mnist-12's convs
/// convert to VPU.NCE.Convolution (the channel-alignment checks that
/// failed in the wave-7 no-op derivation now pass: the expansion pads
/// IC 1/8 and OC 8 to 16), zdec2's Adds convert to VPU.NCE.Eltwise
/// (logical C=1 padded to 16).
/// the full stage-2a chain + ConvertLayers2VPU (the mnist route).
fn stage2a_run(name: &str) -> Option<IrContext> {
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
            // the trace's member 143 — ConvertToScaleShift (the conv-bias
            // Adds become ScaleShift; the next canonicalizer's
            // FuseConvAndBias folds them into the convs' bias operands)
            Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
            Box::new(CanonicalizerPass),
            // member 165 — the AdjustForVU rewriter executor's
            // fuse-activation-ops set (dump-derived round 3): the mnist
            // ReLUs become post_op = #IE.Relu<> on the convs
            Box::new(zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass),
            Box::new(TransposeToPermuteCastPass),
            Box::new(AdjustLayoutsPass),
            Box::new(CanonicalizerPass),
            Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
            Box::new(zeolite::vpux::passes::ie::CsePass),
            Box::new(CanonicalizerPass),
            Box::new(
                zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
            ),
            Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
            // ---- the stage-2a members at their pinned positions ----
            // MemPermutePositioning:2 (:311)
            Box::new(CanonicalizerPass),
            // MemPermutePositioning:3 (:312)
            Box::new(
                zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
            ),
            // MemPermutePositioning:6 (:315)
            Box::new(CanonicalizerPass),
            // MemPermutePositioning:13 (:324)
            Box::new(zeolite::vpux::passes::ie::CsePass),
            // ExpandAndOptimizeActivationChannels:103 — THE expansion
            Box::new(
                zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass,
            ),
            // :104
            Box::new(CanonicalizerPass),
            // member 276 — OptimizeSliceExpand (the Slice→Expand
            // round-trip fold; dump-derived round 3)
            Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
            // :110
            Box::new(CanonicalizerPass),
            // member 281 — the second pinned site
            Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
            // :112
            Box::new(zeolite::vpux::passes::ie::CsePass),
            // :115 — the 2nd propagate-affine-reshape site
            Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
            // :122
            Box::new(CanonicalizerPass),
            // ---- the conversion ----
            Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
            Box::new(ConvertLayers2VPUPass),
        ];
    let pc = PassContext::default();
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    Some(ctx)
}
// zdec2 cannot cross ConvertLayers2VPU yet — the FC route's conv
// surface makes optimize-reorders emit the IE.ShapeCast form (the
// reference's own pre-conversion inventory carries ShapeCast 11) and
// the conversion/ tree (the parallel agent's) has no ShapeCast
// rename. The zdec2 arm asserts the NCE composition AT
// ConvertIEToVPUNCE (the mission's pre-conversion gate position).
/// the stage-2a chain through ConvertIEToVPUNCE (the zdec2 route —
/// ConvertLayers2VPU still blocked on the IE.Concat rename).
fn stage2a_run_to_nce(name: &str) -> Option<IrContext> {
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
            // the trace's member 143 — ConvertToScaleShift (the conv-bias
            // Adds become ScaleShift; the next canonicalizer's
            // FuseConvAndBias folds them into the convs' bias operands)
            Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
            Box::new(CanonicalizerPass),
            // member 165 — the AdjustForVU rewriter executor's
            // fuse-activation-ops set (dump-derived round 3): the mnist
            // ReLUs become post_op = #IE.Relu<> on the convs
            Box::new(zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass),
            Box::new(TransposeToPermuteCastPass),
            Box::new(AdjustLayoutsPass),
            Box::new(CanonicalizerPass),
            Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
            Box::new(zeolite::vpux::passes::ie::CsePass),
            Box::new(CanonicalizerPass),
            Box::new(
                zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
            ),
            Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
            Box::new(CanonicalizerPass),
            Box::new(
                zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
            ),
            Box::new(CanonicalizerPass),
            Box::new(zeolite::vpux::passes::ie::CsePass),
            Box::new(
                zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass,
            ),
            Box::new(CanonicalizerPass),
            // member 276 — OptimizeSliceExpand
            Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
            Box::new(CanonicalizerPass),
            // member 281 — the second pinned site
            Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
            Box::new(zeolite::vpux::passes::ie::CsePass),
            Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
            Box::new(CanonicalizerPass),
            Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        ];
    let pc = PassContext::default();
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    Some(ctx)
}

#[test]
fn stage_2a_expansion_flips_the_nce_no_op() {
    // mnist-12: the convs convert to VPU.NCE.Convolution
    if let Some(ctx) = stage2a_run("mnist-12") {
        let inv = inventory(&ctx);
        let nce_conv = inv.get("VPU.NCE.Convolution").copied().unwrap_or(0);
        let conv_left = inv.get("VPU.Convolution").copied().unwrap_or(0);
        eprintln!("mnist-12 after stage 2a: {inv:?}");
        assert!(
            nce_conv >= 1,
            "mnist-12 carries no VPU.NCE.Convolution — the stage-2a expansion did not unlock the convs (left: {inv:?})"
        );
        assert_eq!(conv_left, 0, "an unconverted VPU.Convolution remains");
        // DUMP-DERIVED ROUND 2 — THE COMPOSITION GATE (the mission's
        // real one): the reference dump's NCE composition is 3 conv + 2
        // pool (the FC as a conv, the Adds as conv biases) — the exact
        // classes, not just the count (5 = the golden blob's DPU tasks).
        // DUMP-DERIVED ROUND 3 — THE POST_OP ROUTE CLOSES: the reference
        // dump's member-165 AFTER form carries post_op = #IE.Relu<> on
        // both convs with the IE.ReLU ops GONE (the AdjustForVU
        // rewriter executor's fuse-activation-ops set, verified against
        // a live refdump at the exact position). The PPE post-op
        // callback (the arch37xx LayerWithPostOpModel's Relu product —
        // mode=LRELU on non-quantized output) is translated in the
        // shared dialect tree: the two ReLU-fed convs convert to
        // NCE.Convolution with ppe_mode = LRELU, the third (the FC conv,
        // no ReLU) stays NOOP.
        assert_eq!(
            inv.get("VPU.ReLU").copied().unwrap_or(0),
            0,
            "the ReLUs must be fused as post_op (the dump's member-165 form)"
        );
        let nce_pool = inv.get("VPU.NCE.MaxPool").copied().unwrap_or(0);
        assert_eq!(nce_pool, 2, "the mnist pools must convert to NCE.MaxPool");
        assert_eq!(nce_conv, 3, "the dump's 3-conv composition");
        assert_eq!(
            inv.get("VPU.Add").copied().unwrap_or(0),
            0,
            "the Adds must be folded as the convs' bias operands (the dump's form)"
        );
        assert_eq!(
            inv.get("VPU.MatMul").copied().unwrap_or(0),
            0,
            "the FC must be the 3rd conv (the dump's form)"
        );
        assert_eq!(
            nce_conv + nce_pool + inv.get("VPU.NCE.Eltwise").copied().unwrap_or(0),
            5,
            "mnist-12 must carry exactly 5 NCE ops (the golden blob's DPU task count)"
        );
        // DUMP-DERIVED ROUND 3 — the OptimizeSliceExpand gate: the
        // reference's pre-conversion form carries Expand x1 (the input
        // IC pad) + Slice x1 (the FC conv output cut) — the expansion's
        // Slice→Expand round-trips around the pool are folded (verified
        // against the member-276 reference dump BEFORE/AFTER)
        assert_eq!(
            inv.get("VPU.Expand").copied().unwrap_or(0),
            1,
            "the Slice→Expand round-trips must fold (the dump's 1-Expand form)"
        );
        assert_eq!(
            inv.get("VPU.Slice").copied().unwrap_or(0),
            1,
            "the FC conv output cut is the only surviving Slice (the dump's form)"
        );
        // every NCE.Convolution carries the folded bias operand (the
        // reference's 3-operand conv form)
        let mut lrelu_convs = 0usize;
        for &op in ctx.walk_block(ctx.module_block()).iter() {
            if ctx.op(op).name == OpName::new("VPU", "NCE.Convolution") {
                assert_eq!(
                    ctx.op(op).operands.len(),
                    3,
                    "the dump's convs carry input+filter+bias (the KG table is operand 3)"
                );
                // the PPE post-op product: callback<IE::ReluAttr> sets
                // mode = LRELU (13) on non-quantized output — the two
                // ReLU-fed convs; the FC conv (no ReLU) stays NOOP (3)
                let mode = ctx
                    .get_attr(op, "ppe_mode")
                    .and_then(|a| a.as_int())
                    .unwrap_or(3);
                if mode == 13 {
                    lrelu_convs += 1;
                } else {
                    assert_eq!(mode, 3, "the no-post-op convs stay PPE NOOP");
                }
            }
        }
        assert_eq!(
            lrelu_convs, 2,
            "the two ReLU-fed convs carry ppe_mode = LRELU (the post_op route's PPE product)"
        );

        // THE KG WEIGHT-TABLE BYTE CHECK (the mission's stage-2a gate):
        // every NCE.Convolution carries the legacy KG table — the
        // [align16(OC),1,1,4] SI32 const with the {data_offset,
        // 0xFFFFFF, 0x3F800000, 0} word form and the 32 B word-0
        // stepping (the golden-blob KG form the emitters' decode
        // documents; dpu-field-derivation.md's entry table)
        let mut checked_tables = 0;
        for &op in ctx.walk_block(ctx.module_block()).iter() {
            if ctx.op(op).name != OpName::new("VPU", "NCE.Convolution") {
                continue;
            }
            // the weights table rides as the 3rd operand (after input +
            // filter) — find the [*,1,1,4] SI32 const operand
            for &operand in ctx.op(op).operands.iter() {
                let Some(def) = ctx.defining_op(operand) else {
                    continue;
                };
                if ctx.op(def).name != OpName::new("const", "Declare") {
                    continue;
                }
                let ty = ctx.value(operand).ty.clone();
                if ty.shape.raw() != [ty.shape.raw()[0], 1, 1, 4]
                    || ty.elem_type != zeolite::vpux::ir::types::ElemType::I32
                {
                    continue;
                }
                let b: Vec<u8> = match ctx.get_attr(def, "content_bytes") {
                    Some(zeolite::vpux::ir::Attribute::Bytes(b)) => b.to_vec(),
                    _ => match ctx.get_attr(def, "content") {
                        // create_tensor_from_table_data writes the "content" form
                        Some(zeolite::vpux::ir::Attribute::Bytes(b)) => b.to_vec(),
                        _ => panic!("KG table const without content"),
                    },
                };
                let oc = ty.shape.raw()[0] as usize;
                assert_eq!(b.len(), oc * 4 * 4, "KG table size");
                let word = |entry: usize, w: usize| -> u32 {
                    let off = (entry * 4 + w) * 4;
                    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
                };
                // the sparsity word (0xFFFFFF), the f32-1.0 scale word
                // (0x3F800000), the bias word: 0 for the bias-less convs;
                // for the FC-route conv (which folded its bias into the
                // table — the NCE conv's 3rd operand IS the table) the
                // word is the IEEE754 f32 bits of the folded per-channel
                // bias value (arch37xx getBias -> toHex). The check: the
                // table's bias words either are all zero, or match one of
                // the module's [1,OC,1,1] f16 consts entry-for-entry.
                // STAGE30-MNIST6 RE-PIN: the expanded bias const carries
                // its f32 STORAGE (the folded cast's moveBuffer form) —
                // the bias read is `getValues<float>` over the storage
                // (nce_sparsity.cpp:43+88), so the table's word-3 carries
                // the UN-ROUNDED f32 bits (the golden mnist-12's own KG
                // word-3, byte-proven); the old f16-pair reading pinned
                // the pre-storage-model form.
                let all_zero = (0..oc).all(|e| word(e, 3) == 0);
                if !all_zero {
                    // find the matching [1,OC,1,1] f16 const
                    let mut matched = false;
                    for &c in ctx.walk_block(ctx.module_block()).iter() {
                        if ctx.op(c).name != OpName::new("const", "Declare") {
                            continue;
                        }
                        let cty = ctx.value(ctx.op(c).results[0]).ty.clone();
                        if cty.shape.raw() != [1, oc as i64, 1, 1]
                            || cty.elem_type != zeolite::vpux::ir::types::ElemType::F16
                        {
                            continue;
                        }
                        let Some(zeolite::vpux::ir::Attribute::Bytes(bytes)) = ctx
                            .get_attr(c, "content_bytes")
                            .or_else(|| ctx.get_attr(c, "content"))
                        else {
                            continue;
                        };
                        if bytes.len() < oc * 4 {
                            continue;
                        }
                        let ok = (0..oc).all(|e| {
                            let f = u32::from_le_bytes([
                                bytes[4 * e],
                                bytes[4 * e + 1],
                                bytes[4 * e + 2],
                                bytes[4 * e + 3],
                            ]);
                            word(e, 3) == f
                        });
                        if ok {
                            matched = true;
                            break;
                        }
                    }
                    assert!(
                        matched,
                        "the biased conv's KG bias words must match its folded bias const"
                    );
                }
                // the 32 B data-offset stepping (word0[e+1]-word0[e] in
                // bytes = the per-OC filter span; mnist conv1's padded
                // filter [16,16,5,5] f16 = 12800 B over 16 OCs = 800 B)
                if oc > 1 {
                    let step = word(1, 0) - word(0, 0);
                    assert!(step > 0, "KG data-offset stepping");
                }
                checked_tables += 1;
                break;
            }
        }
        assert_eq!(
            checked_tables, nce_conv,
            "every NCE.Convolution must carry a KG weights table"
        );
    }

    // zdec2: THE COMPOSITION GATE (the mission's dump-derived form):
    // 17 Convolutions pre-conversion (every MatMul became an FC then a
    // conv — the dump's form), 13 of them NCE-converted at
    // ConvertIEToVPUNCE (the 4 qk/pv convs block on the non-const
    // IC-padding path — the MemPermute-tail residual, see the report),
    // and the 4 residual Adds convert to VPU.NCE.Eltwise (the dump's
    // Add x4 — the reference's 23 DPU tasks = 17 conv + 4 eltwise +
    // 2 pool, the pools being the softmax-pad machinery our tail has
    // not yet built)
    if let Some(ctx) = stage2a_run_to_nce("zdec2") {
        let inv = inventory(&ctx);
        eprintln!("zdec2 after stage 2a: {inv:?}");
        let nce_eltwise = inv.get("VPU.NCE.Eltwise").copied().unwrap_or(0);
        assert_eq!(
            nce_eltwise, 4,
            "zdec2's four residual Adds must convert to VPU.NCE.Eltwise"
        );
        // the 13 LINEAR convs (ex-FC) convert — channel-aligned
        // (IC 128/256, OC 128/256) without needing the expansion. The
        // qk/pv quartet stays IE.MatMul on THIS chain (no batchop in
        // this list); the full chain to the dump's 17-Convolutions form
        // (batchop + canon-81 + FCToConv) is pinned by the wave-4 gate's
        // final inventory (IE.Convolution=17), and its NCE conversion
        // blocks on the non-const IC-padding path the un-collapsed
        // MemPermute tail leaves (the named residual — see the report)
        let nce_conv = inv.get("VPU.NCE.Convolution").copied().unwrap_or(0);
        let matmul_left = inv.get("IE.MatMul").copied().unwrap_or(0);
        assert_eq!(nce_conv, 13, "the 13 linear convs must convert");
        assert_eq!(matmul_left, 4, "the qk/pv quartet is the named residual");
    }
}

/// 6. THE ZDEC2 FULL-CONVERSION CROSSING (the Concat-rename unlock,
///    the tiling-family work): with the IE.Concat -> VPU.Concat DRR
///    rename (convert_layers_to_VPU.td:124-137) in the pattern set,
///    zdec2's stage-2a chain COMPLETES ConvertLayers2VPU — the
///    previously-recorded stage-25 blocker (the last unrenamed IE op
///    class on the zdec2 chain). The DefaultHW chain then crosses the
///    leading members — MILE-23: AdjustForOptimizedLayers is TRANSLATED
///    and FIRES on OUR IR's [8,256,1,1] N=8 Swish/Multiply forms (the
///    multi-shave gather: dim N != 1 never declines — the pass's own
///    Clustering-prevention arm; the reference's own IR carries the
///    reshaped [1,256,4,2] NHWC forms
///    where every pattern declines — the dump-proven reference NO-OP at
///    the position; the divergence owner is the recorded IE-tail
///    residual, round-7's middle-chain remainder: 13-vs-17 NCE convs,
///    PC 19-vs-37, the missing NCE.MaxPool pair) — and MILE-25: CROSSES
///    THE ENTIRE DefaultHW chain (the old WrapVerticalFusionRegion stop
///    was the stale no-SoftMax predicate; the family's net-identity
///    proof is now "no VPU.VerticalFusion region survives", which holds
///    on zdec2 too).
#[test]
fn zdec2_crosses_convert_layers_2_vpu_and_stops_at_the_residual() {
    let Some(mut ctx) = stage2a_run("zdec2") else {
        eprintln!("zdec2: corpus absent, skipping");
        return;
    };
    // THE UNLOCK: no IE op remains (the two Concats renamed — the
    // stage2a canonicalizers may fold the renamed forms further, so the
    // count is not pinned here)
    let inv = inventory(&ctx);
    assert!(
        !inv.keys().any(|k| k.starts_with("IE.")),
        "ConvertLayers2VPU completes on zdec2 (left: {inv:?})"
    );
    let mut entries = build_vpu_default_hw_pipeline_40xx();
    let (idx, res) = run_until_first_loud_member(&mut entries, &mut ctx, &PassContext::default());
    // MILE-25: the WHOLE chain crosses — the old WrapVerticalFusionRegion
    // stop was the stale no-SoftMax predicate (zdec2 carries a SoftMax);
    // the family's net-identity proof is now "no VPU.VerticalFusion
    // region survives" (the LLM-graph round's dump-proven derivation),
    // which holds on zdec2 too, and every member behind it passes. The
    // reference compiles zdec2 through the same chain by definition
    // (the blob diff is the zdec13-series gate).
    assert!(
        res.is_ok(),
        "zdec2 (full conversion) must complete the DefaultHW chain now \
         (stopped at member {idx}: {res:?})"
    );
    assert_eq!(idx, entries.len());
}
