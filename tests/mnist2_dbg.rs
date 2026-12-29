//! mnist2 debug harness — dumps OUR chain's IR at the pinned
//! boundaries so the forms can be diffed against the reference dumps
//! (~/.cache/zeolite/refdump/). NOT a gate: the
//! assertions here are loose; the deliverable is the printed IR.

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId, ValueId};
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

fn build_stages() -> Vec<Box<dyn Pass>> {
    vec![
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
        Box::new(SwishFusionPass),
        Box::new(zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
            enable_grouped_matmul: false,
        }),
        Box::new(CanonicalizerPass),
        Box::new(ConvertPrecisionToFPPass::default()),
        // MNIST2 RECONCILE: IE member 90 — the net-user-type boundary
        // restoration (the mnist head/tail Convert pair's owner)
        Box::new(zeolite::vpux::passes::use_user_precision::UseUserPrecisionPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(CanonicalizerPass),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass),
        Box::new(zeolite::vpux::passes::convert_batched_layer_to_1n::ConvertBatchedLayerTo1NPass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(zeolite::vpux::passes::propagate_transpose::PropagateTransposePass),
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
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(
            zeolite::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass,
        ),
        Box::new(zeolite::vpux::passes::adjust_input_shape::AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass,
        ),
        Box::new(
            zeolite::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ]
}

/// A deep copy of the arena (the boundary probes run passes on a
/// snapshot) — the arena structs are not Clone (the mlir-arena
/// decision), so the copy is field-by-field.
fn clone_ctx(ctx: &IrContext) -> IrContext {
    let mut out = IrContext::default();
    out.ops = ctx
        .ops
        .iter()
        .map(|o| zeolite::vpux::ir::OpData {
            name: o.name.clone(),
            operands: o.operands.clone(),
            results: o.results.clone(),
            serial: o.serial,
            regions: o.regions.clone(),
            block: o.block,
            attrs: o.attrs.clone(),
            loc: o.loc.clone(),
        })
        .collect();
    out.blocks = ctx
        .blocks
        .iter()
        .map(|b| zeolite::vpux::ir::BlockData {
            parent: b.parent,
            args: b.args.clone(),
            ops: b.ops.clone(),
        })
        .collect();
    out.regions = ctx
        .regions
        .iter()
        .map(|r| zeolite::vpux::ir::RegionData {
            parent: r.parent,
            blocks: r.blocks.clone(),
        })
        .collect();
    out.values = ctx
        .values
        .iter()
        .map(|v| zeolite::vpux::ir::ValueData {
            def: v.def,
            ty: v.ty.clone(),
            uses: v.uses.clone(),
        })
        .collect();
    out.root_op = ctx.root_op;
    out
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

#[test]
fn mnist2_dbg_dump_our_forms() {
    std::fs::create_dir_all("/tmp/opencode/mnist-dumps").unwrap();
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("mnist-12.xml")).unwrap();
    let bin = std::fs::read(dir.join("mnist-12.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut stages = build_stages();
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    std::fs::write(
        "/tmp/opencode/mnist-dumps/our-pre-bufferize.ir",
        dump_ir(&ctx),
    )
    .unwrap();
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    std::fs::write(
        "/tmp/opencode/mnist-dumps/our-post-bufferize.ir",
        dump_ir(&ctx),
    )
    .unwrap();
    // the member-417..438 boundary probes (the input chain's forms)
    {
        let mut c2 = clone_ctx(&ctx);
        zeolite::vpux::backend::vpux_ip::move_pure_view_op_before_copy::MovePureViewOpBeforeCopyPass
            .run(&mut c2, &pc)
            .unwrap();
        zeolite::vpux::backend::vpux_ip::convert_expand::ConvertExpandPass
            .run(&mut c2, &pc)
            .unwrap();
        CanonicalizerPass.run(&mut c2, &pc).unwrap();
        zeolite::vpux::backend::vpux_ip::optimize_copies::OptimizeCopiesPass
            .run(&mut c2, &pc)
            .unwrap();
        std::fs::write(
            "/tmp/opencode/mnist-dumps/our-post-optimize-copies.ir",
            dump_ir(&c2),
        )
        .unwrap();
        zeolite::vpux::backend::vpux_ip::optimize_convert_dma::OptimizeConvertDMAOpPass
            .run(&mut c2, &pc)
            .unwrap();
        std::fs::write(
            "/tmp/opencode/mnist-dumps/our-post-optimize-convert-dma.ir",
            dump_ir(&c2),
        )
        .unwrap();
    }
    // THE REAL-TAIL member-by-member probe: run the pinned tail entries
    // in order, dumping the IR entering OptimizeConvertDMAOp (the
    // isolated probe fires — find what the real sequence changes)
    {
        let mut c3 = clone_ctx(&ctx);
        for mut entry in
            zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx(
                &zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions::default(),
            )
        {
            let name = entry.name();
            if name == "VPUIP.OptimizeConvertDMAOp" {
                std::fs::write(
                    "/tmp/opencode/mnist-dumps/our-real-pre-convert-dma.ir",
                    dump_ir(&c3),
                )
                .unwrap();
            }
            let r =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| entry.run(&mut c3, &pc)));
            if r.is_err() {
                println!("C3 PANIC at member {name}");
                std::fs::write("/tmp/opencode/mnist-dumps/our-c3-panic.ir", dump_ir(&c3)).unwrap();
                break;
            }
        }
    }
    let tail = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_default_hw_tail(&mut ctx, &pc)
    }));
    let msg = tail.err().map(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    });
    println!("TAIL PANIC: {msg:?}");
    if msg.is_some() {
        std::fs::write("/tmp/opencode/mnist-dumps/our-panic.ir", dump_ir(&ctx)).unwrap();
    }
    std::fs::write("/tmp/opencode/mnist-dumps/our-post-tail.ir", dump_ir(&ctx)).unwrap();
    if msg.is_none() {
        // THE BLOB EMISSION + the golden diff (the mission's gate form)
        let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
        // THE GOLDEN'S OWN perf values (the perf.metrics section of
        // mnist-12.blob, parsed: rows [494,404,342,296,262], activity
        // 0.04710538685321808)
        let perf = zeolite::vpux::elf_out::blob::PerfInput {
            ticks: [[494; 5], [404; 5], [342; 5], [296; 5], [262; 5]],
            activity_factor: 0.04710538685321808,
        };
        match zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf) {
            Ok(blob) => {
                std::fs::write("/tmp/opencode/mnist-dumps/our-mnist.blob", &blob).unwrap();
                let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();
                let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
                let rendered = zeolite::vpux::diff::render_report(&report);
                std::fs::write("/tmp/opencode/mnist-dumps/mnist-diff.txt", &rendered).unwrap();
                println!("BLOB {} bytes\n{rendered}", blob.len());
            }
            Err(e) => println!("EMIT FAILED: {e}"),
        }
    }
}
