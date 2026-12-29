//! zdec15 harness — private /tmp/opencode/zdec15_* names. THE
//! CONSTANT-BAND ORDER PROBE: dump the const.Declare band walk (the
//! collect_constant_slots order: loc, byte size, the DMA tasks that
//! read each const) + the DMA task order with locs, to pinpoint where
//! our const order diverges from the golden's slot map (the golden's
//! band: [head 24576][six small consts A B C D E F @24576..29184]
//! [fused 34816 @29184]...; ours places the fused const at 24576 and
//! the small consts at 94208+ / 409856+).

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::{
    build_vpuip_default_hw_pipeline_40xx, Arch40xxDefaultHwOptions,
};
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, ValueDef, ValueId};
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
    ConvertMatMulToConvPass, ConvertVariadicSplitToStridedSlicePass, CsePass,
    ReshapeMatMulInputsPass, SwishFusionPass,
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

fn run_chain_with_module(name: &str) -> (IrContext, IeModule<'static>) {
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
        Box::new(CsePass),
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
        Box::new(CsePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertReorderToPermuteQuantizePass),
        Box::new(ConvertToMemPermutePass),
        Box::new(CanonicalizerPass),
        Box::new(PropagateMemPermuteThroughSoftMaxPass),
        Box::new(CanonicalizerPass),
        Box::new(PropagateMemPermuteBeforeOpPass),
        Box::new(CanonicalizerPass),
        Box::new(CsePass),
        Box::new(ExpandActivationChannelsPass),
        Box::new(CanonicalizerPass),
        Box::new(OptimizeSliceExpandPass),
        Box::new(AdjustConvolutionInputShapePass),
        Box::new(AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(OptimizeSliceExpandPass),
        Box::new(CsePass),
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
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let _ = e.run(&mut ctx, &pc);
    }
    (ctx, unsafe {
        std::mem::transmute::<IeModule, IeModule<'static>>(module)
    })
}

/// const_decl_of (task_sections.rs) — the DMA src chain walk.
fn const_decl_of(ctx: &IrContext, v: ValueId) -> Option<zeolite::vpux::ir::OpId> {
    let mut v = v;
    for _ in 0..8 {
        match ctx.value(v).def {
            ValueDef::OpResult { op, .. } => {
                let n = &ctx.op(op).name;
                if n.dialect == "const" && n.op == "Declare" {
                    return Some(op);
                }
                if n.dialect == "VPUIP"
                    && matches!(
                        n.op.as_str(),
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
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// THE BAND-WALK PROBE: the collect_constant_slots order (const.Declare
/// IR order, DMA-read set) with each const's readers (task position +
/// loc), plus the DMA task order itself.
#[test]
fn zdec15_band_order_probe() {
    let (ctx, _module) = run_chain_with_module("zdec2");
    std::fs::create_dir_all("/tmp/opencode").unwrap();
    let mut out = String::new();

    // the DMA-read set + per-const reader list: walk every task in IR
    // order; a DMA whose src chain resolves to a const records the
    // reader (position in the FULL task order)
    let all: Vec<_> = ctx.walk_block(ctx.module_block());
    let mut readers: BTreeMap<zeolite::vpux::ir::OpId, Vec<(usize, String)>> = BTreeMap::new();
    let mut task_pos = 0usize;
    let mut task_lines = String::new();
    for &o in &all {
        let name = ctx.op(o).name.clone();
        let is_task = name.dialect == "VPURT" && name.op == "Task"
            || (name.dialect == "VPUIP"
                && !matches!(
                    name.op.as_str(),
                    "View"
                        | "ViewOp"
                        | "SubView"
                        | "PermuteCast"
                        | "GenericReshape"
                        | "ShapeCast"
                        | "Copy"
                ));
        if !is_task {
            continue;
        }
        let inner = if name.dialect == "VPURT" && name.op == "Task" {
            // the wrapped op: the first VPUIP op in the task region (if
            // wrapped); else the op itself
            o
        } else {
            o
        };
        let iname = ctx.op(inner).name.clone();
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        task_lines.push_str(&format!(
            "[{task_pos:3}] {}.{} {loc}\n",
            iname.dialect, iname.op
        ));
        if matches!(
            iname.op.as_str(),
            "NNDMA" | "ConvertDMA" | "PermuteDMA" | "GatherDMA"
        ) && iname.dialect == "VPUIP"
        {
            if let Some(c) = const_decl_of(&ctx, ctx.op(inner).operands[0]) {
                readers.entry(c).or_default().push((task_pos, loc.clone()));
            }
        }
        task_pos += 1;
    }
    std::fs::write("/tmp/opencode/zdec15_task_order.txt", &task_lines).unwrap();

    // the band walk (collect_constant_slots order)
    let mut read_set = std::collections::HashSet::new();
    for v in readers.keys() {
        read_set.insert(*v);
    }
    let mut slot = 0u64;
    let mut idx = 0usize;
    for &o in &all {
        let name = ctx.op(o).name.clone();
        if name.dialect != "const" || name.op != "Declare" || !read_set.contains(&o) {
            continue;
        }
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        let bytes = match zeolite::vpux::dialect::ie::const_bytes_at_type(&ctx, o) {
            Some(b) => b.len(),
            None => 0,
        };
        let aligned = slot.div_ceil(64) * 64;
        out.push_str(&format!(
            "band[{idx:3}] slot={aligned:6} bytes={bytes:6} loc={loc} readers={:?}\n",
            readers
                .get(&o)
                .map(|v| v
                    .iter()
                    .map(|(p, l)| format!("task{p}({l})"))
                    .collect::<Vec<_>>())
                .unwrap_or_default()
        ));
        slot = aligned + bytes as u64;
        idx += 1;
    }
    std::fs::write("/tmp/opencode/zdec15_band_walk.txt", &out).unwrap();
    eprintln!("{out}");
}
