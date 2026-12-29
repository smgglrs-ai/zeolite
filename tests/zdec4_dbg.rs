//! zdec4 debug harness — dumps OUR zdec2 chain's IR after every
//! IE-tail stage so the pv MemPermute chain can be bisected against the
//! reference's per-pass file tree
//! (~/.cache/zeolite/refdump/tree-r6/builtin_module_Model0/func_func_main,
//! the round-6 full-pipeline dump). NOT a gate: the deliverable is the
//! written IR files under /tmp/opencode/zdec4-dumps/.

use std::path::PathBuf;

use zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId, ValueId};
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

/// The zdec3 pinned stage list (tests/vpux_zdec3_check.rs) —
/// the shared scaffolding, duplicated here per the test-file convention.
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
        ("24", Box::new(ConvertIEToVPUNCEPass)),
        ("25", Box::new(ConvertLayers2VPUPass)),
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
    if !d.results.is_empty() {
        line.push_str(&format!(
            " -> [{}]",
            d.results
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

/// Dump our zdec2 IR after EVERY IE-tail stage (the pv-chain bisect
/// evidence — diffable against the reference tree's per-pass files).
#[test]
fn zdec4_dbg_dump_stage_chain() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zdec2.xml")).unwrap();
    let bin = std::fs::read(dir.join("zdec2.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let out_dir = "/tmp/opencode/zdec4-dumps";
    std::fs::create_dir_all(out_dir).unwrap();
    std::fs::write(format!("{out_dir}/our-00-import.ir"), dump_ir(&ctx)).unwrap();
    for (n, mut s) in stages() {
        s.run(&mut ctx, &pc).unwrap();
        std::fs::write(format!("{out_dir}/our-{n}.ir"), dump_ir(&ctx)).unwrap();
    }
}

/// The DefaultHW-exit state (the 26-line oracle convention) — the pool
/// conversion probe: what our IE.MaxPool looks like entering the
/// MaxPool→NCE conversion, vs the reference's [1,64,8,1] NHWC-input
/// form.
#[test]
fn zdec4_dbg_dump_default_hw_exit() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zdec2.xml")).unwrap();
    let bin = std::fs::read(dir.join("zdec2.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in stages() {
        let _ = s.run(&mut ctx, &pc);
    }
    std::fs::create_dir_all("/tmp/opencode/zdec4-dumps").unwrap();
    // the 24-entry state (the pool conversion's input)
    std::fs::write(
        "/tmp/opencode/zdec4-dumps/our-23s-pre-c2v.ir",
        dump_ir(&ctx),
    )
    .unwrap();
    let mut entries = zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx();
    for e in entries.iter_mut() {
        if let Err(e) = e.run(&mut ctx, &pc) {
            eprintln!(
                "DefaultHW member {}: {} — CONTINUE (the oracle 26-line convention)",
                e.pass,
                e.message.lines().next().unwrap_or(""),
            );
        }
    }
    std::fs::write(
        "/tmp/opencode/zdec4-dumps/our-26-defaulthw-exit.ir",
        dump_ir(&ctx),
    )
    .unwrap();
    // the one-pass copy inventory (the dump prints region-nested ops
    // twice) — name/mem-kind/shape/loc per VPU.Copy, sorted
    let mut inv: Vec<String> = Vec::new();
    for op in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(op);
        if d.name.to_string() != "VPU.Copy" {
            continue;
        }
        let it = &ctx.value(d.operands[0]).ty;
        let ot = &ctx.value(d.results[0]).ty;
        inv.push(format!(
            "{} {} -> {} {}",
            d.loc.clone().unwrap_or_default(),
            it.shape
                .raw()
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x"),
            ot.shape
                .raw()
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x"),
            format!("{:?}", ot.mem_kind)
        ));
    }
    inv.sort();
    std::fs::write(
        "/tmp/opencode/zdec4-dumps/our-26-copy-inventory.txt",
        inv.join("\n"),
    )
    .unwrap();
}
