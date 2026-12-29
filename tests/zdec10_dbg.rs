//! zdec10 harness — private /tmp/opencode/zdec10_* names (so parallel
//! runs cannot clobber one another). The graph dump at the
//! OptimizeParallelCopies position (the 8-vs-2 cos/sin copy root).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::IrContext;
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
use zeolite::vpux::passes::decompose_attention::DecomposeAttentionPass;
use zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass;
use zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass;
use zeolite::vpux::passes::fuse_attention::FuseAttentionPass;
use zeolite::vpux::passes::fuse_rope::FuseRoPEPass;
use zeolite::vpux::passes::group_query_attention_decomposition::DecomposeGroupQueryAttentionPass;
use zeolite::vpux::passes::ie::{
    ConvertMatMulToConvPass, ConvertVariadicSplitToStridedSlicePass, ReshapeMatMulInputsPass,
    SwishFusionPass,
};
use zeolite::vpux::passes::mem_permute_processing::{
    ConvertMemPermuteToOpPass, MemPermuteProcessingPipelineRewriterExecutorPass,
};
use zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass;
use zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass;
use zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass;
use zeolite::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass;
use zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass;
use zeolite::vpux::passes::propagate_transpose::PropagateTransposePass;
use zeolite::vpux::passes::transpose_to_permute_cast::TransposeToPermuteCastPass;
use zeolite::vpux::passes::use_user_precision::UseUserPrecisionPass;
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

fn run_front_chain(name: &str) -> (IrContext, IeModule<'static>) {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).expect("xml");
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).expect("bin");
    let model = read_model(&xml, &bin).expect("read_model");
    let module = import_network(&model, None, &ImportNetworkConfig::default()).expect("import");
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut stages: Vec<Box<dyn Pass>> = vec![
        Box::new(DecomposeGroupQueryAttentionPass),
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        Box::new(FuseAttentionPass),
        Box::new(DecomposeAttentionPass),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
        Box::new(FuseRoPEPass),
        Box::new(SwishFusionPass),
        Box::new(BatchOpProcessingPipelineExecutorPass {
            enable_grouped_matmul: false,
        }),
        Box::new(CanonicalizerPass),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(UseUserPrecisionPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(ConvertFCToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(CanonicalizerPass),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(ConvertToScaleShiftPass),
        Box::new(CanonicalizerPass),
        Box::new(FuseActivationOpsPass),
        Box::new(ConvertBatchedLayerTo1NPass),
        Box::new(PropagateAffineReshapePass),
        Box::new(PropagateTransposePass),
        Box::new(CanonicalizerPass),
        Box::new(TransposeToPermuteCastPass),
        Box::new(AdjustLayoutsPass),
        Box::new(CanonicalizerPass),
        Box::new(OptimizeReordersPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertReorderToPermuteQuantizePass),
        Box::new(ConvertToMemPermutePass),
        Box::new(CanonicalizerPass),
        Box::new(PropagateMemPermuteThroughSoftMaxPass),
        Box::new(CanonicalizerPass),
        Box::new(PropagateMemPermuteBeforeOpPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ExpandActivationChannelsPass),
        Box::new(CanonicalizerPass),
        Box::new(OptimizeSliceExpandPass),
        Box::new(AdjustConvolutionInputShapePass),
        Box::new(AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(MemPermuteProcessingPipelineRewriterExecutorPass),
        Box::new(ConvertMemPermuteToOpPass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ];
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    (ctx, unsafe {
        std::mem::transmute::<IeModule, IeModule<'static>>(module)
    })
}

fn value_chain(ctx: &IrContext, v: zeolite::vpux::ir::ValueId) -> String {
    use zeolite::vpux::ir::ValueDef;
    let mut out = String::new();
    let mut v = v;
    for _ in 0..6 {
        match ctx.value(v).def {
            ValueDef::OpResult { op, .. } => {
                let d = ctx.op(op);
                out.push_str(&format!(
                    "{}.{}@{}->",
                    d.name.dialect,
                    d.name.op,
                    d.loc.clone().unwrap_or_default()
                ));
                if d.operands.is_empty() {
                    break;
                }
                v = d.operands[0];
            }
            _ => {
                out.push_str("<arg>");
                break;
            }
        }
    }
    out
}

/// The graph dump at the OptimizeParallelCopies position: every
/// VPUIP.Copy in IR order with its loc, direction, input chain,
/// output_buff def, and users (the 8-vs-2 cos/sin root's work list —
/// the reference's 197_664 BEFORE dump is the oracle).
#[test]
fn zdec10_copies_at_parallel_position() {
    let _dir = corpus_dir().join("corpus");
    let (mut ctx, _module) = run_front_chain("zdec2");
    let pc = PassContext::default();
    let mut dumped = false;
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let n = e.name().to_string();
        if n == "VPUIP.OptimizeParallelCopies" && !dumped {
            dumped = true;
            let mut out = String::new();
            for o in ctx.walk_block(ctx.module_block()) {
                let d = ctx.op(o);
                if d.name.dialect != "VPUIP" || d.name.op != "Copy" || d.operands.len() < 2 {
                    continue;
                }
                let input = d.operands[0];
                let buff = d.operands[1];
                let dir = format!(
                    "{:?}->{:?}",
                    ctx.value(input).ty.mem_kind,
                    ctx.value(buff).ty.mem_kind
                );
                let buff_def = match ctx.value(buff).def {
                    zeolite::vpux::ir::ValueDef::OpResult { op, .. } => format!(
                        "{}.{}@{}",
                        ctx.op(op).name.dialect,
                        ctx.op(op).name.op,
                        ctx.op(op).loc.clone().unwrap_or_default()
                    ),
                    _ => "<arg>".into(),
                };
                let users: Vec<String> = ctx
                    .users(d.results[0])
                    .into_iter()
                    .map(|u| {
                        format!(
                            "{}.{}@{}",
                            ctx.op(u).name.dialect,
                            ctx.op(u).name.op,
                            ctx.op(u).loc.clone().unwrap_or_default()
                        )
                    })
                    .collect();
                out.push_str(&format!(
                    "Copy loc={} {} input=[{}] buff={} users=[{}]\n",
                    d.loc.clone().unwrap_or_default(),
                    dir,
                    value_chain(&ctx, input),
                    buff_def,
                    users.join(",")
                ));
            }
            std::fs::create_dir_all("/tmp/opencode").unwrap();
            std::fs::write("/tmp/opencode/zdec10-copies.txt", out).unwrap();
        }
        let _ = e.run(&mut ctx, &pc);
    }
    assert!(dumped);
}

/// The constant-band slot dump (the remaining owner): per DMA task in
/// queue order, the src root const (loc + byte size) and the
/// first-read 64-B-aligned slot assignment — compared against the
/// golden's rela addend sequence.
#[test]
fn zdec10_constant_slots() {
    let _dir = corpus_dir().join("corpus");
    let (mut ctx, _module) = run_front_chain("zdec2");
    let pc = PassContext::default();
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let _ = e.run(&mut ctx, &pc);
    }
    use std::collections::HashMap;
    let mut slots: HashMap<zeolite::vpux::ir::OpId, u64> = HashMap::new();
    let mut data: usize = 0;
    let mut out = String::new();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o);
        if d.name.dialect != "VPURT" || d.name.op != "Task" {
            continue;
        }
        let body = ctx.exec_body_block(o);
        let inner = match ctx.block(body).ops.first() {
            Some(&i) => i,
            None => continue,
        };
        let n = ctx.op(inner).name.clone();
        if n.op == "SW.Kernel" || n.op == "NCEClusterTask" {
            continue;
        }
        let loc = ctx.op(inner).loc.clone().unwrap_or_default();
        // const_decl_of (task_sections.rs:852)
        let mut root = String::from("-");
        let mut v = ctx.op(inner).operands[0];
        for _ in 0..8 {
            match ctx.value(v).def {
                zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
                    let dn = ctx.op(op).name.clone();
                    if dn.dialect == "const" && dn.op == "Declare" {
                        root = ctx.op(op).loc.clone().unwrap_or_default();
                        if !slots.contains_key(&op) {
                            let bytes = crate_vpux_const_bytes(&ctx, op);
                            let slot = data.div_ceil(64) * 64;
                            out.push_str(&format!("SLOT {root} slot={slot} len={}\n", bytes.len()));
                            data = slot + bytes.len();
                            slots.insert(op, slot as u64);
                        }
                        break;
                    }
                    if dn.dialect == "VPUIP"
                        && matches!(
                            dn.op.as_str(),
                            "View"
                                | "ViewOp"
                                | "SubView"
                                | "PermuteCast"
                                | "GenericReshape"
                                | "ShapeCast"
                        )
                    {
                        v = ctx.op(op).operands[0];
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        let slot = ctx
            .op(inner)
            .operands
            .first()
            .map(|&sv| match ctx.value(sv).def {
                zeolite::vpux::ir::ValueDef::OpResult { op, .. } => slots.get(&op).copied(),
                _ => None,
            })
            .flatten();
        out.push_str(&format!(
            "DMA {loc} {} src_root={root} src_slot={}\n",
            n.op,
            slot.map(|s| s.to_string()).unwrap_or_else(|| "-".into())
        ));
    }
    out.push_str(&format!("TOTAL band bytes: {data}\n"));
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    std::fs::write("/tmp/opencode/zdec10-slots.txt", out).unwrap();
}

fn crate_vpux_const_bytes(
    ctx: &zeolite::vpux::ir::IrContext,
    op: zeolite::vpux::ir::OpId,
) -> Vec<u8> {
    zeolite::vpux::dialect::ie::const_bytes_at_type(ctx, op).unwrap_or_default()
}

/// The gqa-rot graph at the OptimizeParallelCopies position — the
/// copies BEFORE/AFTER the pass (the regression
/// probe: the pass must not drop SHV tasks on gqa).
#[test]
fn zdec10_gqa_copies_at_parallel_position() {
    use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
    mod gqa_stages {
        include!("gqa_stage_list.rs");
    }
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    let dump = |ctx: &zeolite::vpux::ir::IrContext, tag: &str| {
        let mut out = String::new();
        for o in ctx.walk_block(ctx.module_block()) {
            let d = ctx.op(o);
            if d.name.dialect != "VPUIP" || d.name.op != "Copy" || d.operands.len() < 2 {
                continue;
            }
            let input = d.operands[0];
            let buff = d.operands[1];
            let dir = format!(
                "{:?}->{:?}",
                ctx.value(input).ty.mem_kind,
                ctx.value(buff).ty.mem_kind
            );
            let users: Vec<String> = ctx
                .users(d.results[0])
                .into_iter()
                .map(|u| format!("{}.{}", ctx.op(u).name.dialect, ctx.op(u).name.op))
                .collect();
            out.push_str(&format!(
                "{tag} loc={} {} input=[{}] users=[{}]\n",
                d.loc.clone().unwrap_or_default(),
                dir,
                value_chain(&ctx, input),
                users.join(",")
            ));
        }
        let n_shv = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.to_string() == "VPUIP.SW.Kernel")
            .count();
        out.push_str(&format!("{tag} SW.Kernel count: {n_shv}\n"));
        out
    };
    let mut before = String::new();
    let mut after = String::new();
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let n = e.name().to_string();
        if n == "VPUIP.OptimizeParallelCopies" {
            before = dump(&ctx, "B");
            let _ = e.run(&mut ctx, &pc);
            after = dump(&ctx, "A");
            continue;
        }
        let _ = e.run(&mut ctx, &pc);
    }
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    std::fs::write(
        "/tmp/opencode/zdec10-gqa-copies.txt",
        format!("{before}{after}"),
    )
    .unwrap();
}

/// THE FULL-BLOB DIFF (the mission gate, probe form): the emission +
/// the structure-aware report vs the golden (the zdec7/zdec9 form,
/// at the current HEAD).
#[test]
fn zdec10_the_full_blob_diff() {
    let _dir = corpus_dir().join("corpus");
    let (mut ctx, module) = run_front_chain("zdec2");
    let pc = PassContext::default();
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let _ = e.run(&mut ctx, &pc);
    }
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[175; 5], [143; 5], [121; 5], [105; 5], [92; 5]],
        activity_factor: 0.0,
    };
    match zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module, &perf) {
        Ok(blob) => {
            std::fs::write("/tmp/opencode/zdec10_ours.blob", &blob).unwrap();
            let golden = std::fs::read(corpus_dir().join("zdec2.blob")).unwrap();
            let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
            let rendered = zeolite::vpux::diff::render_report(&report);
            std::fs::write("/tmp/opencode/zdec10_diff.txt", &rendered).unwrap();
            eprintln!("{rendered}");
            assert!(!blob.is_empty());
            assert_eq!(blob[..4], [0x7f, b'E', b'L', b'F']);
        }
        Err(e) => {
            std::fs::write(
                "/tmp/opencode/zdec10_diff.txt",
                format!("EMISSION FAILED: {e}"),
            )
            .unwrap();
            eprintln!("EMISSION FAILED: {e}");
        }
    }
}
