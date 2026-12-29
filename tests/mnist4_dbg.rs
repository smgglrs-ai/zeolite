//! mnist4 debug harness — the four named remainder owners (the
//! zero-pad const section, the swizzled DPU addresses, the shave.params
//! count, the barrier counts) + THE GATE probe. NOT a gate: the
//! deliverable is the printed/dumped state (word-level section dumps at
//! the divergence offsets).

use std::path::PathBuf;

use zeolite::elf::reader::ElfFile;
use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId};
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

fn dump_words(name: &str, ours: &[u8], golden: &[u8], at: usize, ctx_bytes: usize) {
    let start = at.saturating_sub(ctx_bytes) & !3;
    let end = (at + ctx_bytes).min(ours.len().max(golden.len()));
    println!("=== {name} (divergence at +{at}) ===");
    let mut off = start;
    while off < end {
        let wa = ours
            .get(off..off + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let wb = golden
            .get(off..off + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let mark = if wa == wb { "   " } else { " * " };
        println!(
            "{mark}+{off:6} (w{:<4}) a={} b={}",
            off / 4,
            wa.map(|v| format!("{v:08x}"))
                .unwrap_or_else(|| "--------".into()),
            wb.map(|v| format!("{v:08x}"))
                .unwrap_or_else(|| "--------".into())
        );
        off += 4;
    }
}

/// Word-level dump of every differing section between our emitted blob
/// and the golden, around the first-divergent payload offsets.
///
/// Reads mnist3's emitted artifact — the parallel-suite RACE means it
/// may run before mnist3 has written it; a missing artifact SKIPS with
/// a loud note (a dbg harness, not a gate; re-run with
/// `cargo test --test mnist4_dbg` after mnist3).
#[test]
fn mnist4_section_word_dumps() {
    let Ok(ours) = std::fs::read("/tmp/opencode/mnist-dumps/mnist3-ours.blob") else {
        eprintln!("SKIP: /tmp/opencode/mnist-dumps/mnist3-ours.blob absent — run mnist3_vpu_pipeline_error_ledger first");
        return;
    };
    let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();
    let ea = ElfFile::parse(&ours).unwrap();
    let eb = ElfFile::parse(&golden).unwrap();
    for sa in ea.sections.iter() {
        let Some(sb) = eb.find(&sa.name) else {
            println!("=== only in ours: {} ===", sa.name);
            continue;
        };
        let n = sa.data.len().min(sb.data.len());
        let mut div = None;
        for i in 0..n {
            if sa.data[i] != sb.data[i] {
                div = Some(i);
                break;
            }
        }
        if sa.data.len() != sb.data.len() {
            println!(
                "=== {} SIZE a={} b={} ===",
                sa.name,
                sa.data.len(),
                sb.data.len()
            );
        }
        if let Some(d) = div {
            dump_words(&sa.name, &sa.data, &sb.data, d, 64);
        }
    }
    for sb in eb.sections.iter() {
        if ea.find(&sb.name).is_none() {
            println!(
                "=== only in golden: {} ({} bytes) ===",
                sb.name,
                sb.data.len()
            );
        }
    }
}

/// Decode every 224-B VpuDMATask descriptor of task.dma.0.0/0.1 in
/// both blobs (cfg word, widths, 2-D dims, the +40/+48 address words,
/// the +64 barrier masks).
#[test]
fn mnist4_dma_descriptor_decode() {
    let Ok(ours) = std::fs::read("/tmp/opencode/mnist-dumps/mnist3-ours.blob") else {
        eprintln!("SKIP: mnist3-ours.blob absent — run mnist3_vpu_pipeline_error_ledger first");
        return;
    };
    let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();
    let ea = ElfFile::parse(&ours).unwrap();
    let eb = ElfFile::parse(&golden).unwrap();
    for name in ["task.dma.0.0", "task.dma.0.1"] {
        let (sa, sb) = (ea.find(name).unwrap(), eb.find(name).unwrap());
        println!(
            "=== {name}: a={} b={} descriptors ===",
            sa.data.len(),
            sb.data.len()
        );
        let n = sa.data.len() / 224;
        for i in 0..n {
            let da = &sa.data[i * 224..(i + 1) * 224];
            let db = &sb.data.get(i * 224..(i + 1) * 224);
            let w = |d: &[u8], o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
            let a64 = |d: &[u8], o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
            println!(
                "desc[{i}] a: cfg={:08x} w={:5} wd={:5} s1={:3}/{:6} d1={:3}/{:6} src={:016x} dst={:016x} bar={:08x}",
                w(da, 16), w(da, 24), w(da, 28), w(da, 96), w(da, 104), w(da, 100), w(da, 108),
                a64(da, 40), a64(da, 48), w(da, 64)
            );
            if let Some(db) = db {
                println!(
                    "desc[{i}] b: cfg={:08x} w={:5} wd={:5} s1={:3}/{:6} d1={:3}/{:6} src={:016x} dst={:016x} bar={:08x}",
                    w(db, 16), w(db, 24), w(db, 28), w(db, 96), w(db, 104), w(db, 100), w(db, 108),
                    a64(db, 40), a64(db, 48), w(db, 64)
                );
            }
        }
    }
}

/// Decode the 5 DPU variants' var_cfg chaining words (+28) and the
/// invariants' odu_cfg (+96) / kernel_pad_cfg (+36) / act_offset (+68)
/// in both blobs.
#[test]
fn mnist4_dpu_variant_chain_decode() {
    let Ok(ours) = std::fs::read("/tmp/opencode/mnist-dumps/mnist3-ours.blob") else {
        eprintln!("SKIP: mnist3-ours.blob absent — run mnist3_vpu_pipeline_error_ledger first");
        return;
    };
    let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();
    let ea = ElfFile::parse(&ours).unwrap();
    let eb = ElfFile::parse(&golden).unwrap();
    let (sa, sb) = (
        ea.find("task.dpu.variant.0.0").unwrap(),
        eb.find("task.dpu.variant.0.0").unwrap(),
    );
    println!(
        "=== variants (var_cfg@28: bit14 lptr_force, bit15 next_valid, bits16-31 next addr) ==="
    );
    for i in 0..5 {
        let w = |d: &[u8], o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        println!(
            "var[{i}] a: var_cfg={:08x} dpu_cfg={:08x} invar_ptr={:08x} offset_addr={:08x}",
            w(&sa.data, i * 224 + 28),
            w(&sa.data, i * 224 + 160),
            w(&sa.data, i * 224),
            w(&sa.data, i * 224 + 20)
        );
        println!(
            "var[{i}] b: var_cfg={:08x} dpu_cfg={:08x} invar_ptr={:08x} offset_addr={:08x}",
            w(&sb.data, i * 224 + 28),
            w(&sb.data, i * 224 + 160),
            w(&sb.data, i * 224),
            w(&sb.data, i * 224 + 20)
        );
    }
    let (ia, ib) = (
        ea.find("task.dpu.invariant.0.0").unwrap(),
        eb.find("task.dpu.invariant.0.0").unwrap(),
    );
    println!("=== invariants (kernel_pad_cfg@36, act_offset@68, odu_cfg@96, tensor_mode@52) ===");
    for i in 0..5 {
        let w = |d: &[u8], o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        println!(
            "inv[{i}] a: kpc={:08x} tm={:08x} act={:08x} odu={:08x} te_dim0={:08x}",
            w(&ia.data, i * 352 + 36),
            w(&ia.data, i * 352 + 52),
            w(&ia.data, i * 352 + 68),
            w(&ia.data, i * 352 + 96),
            w(&ia.data, i * 352 + 112)
        );
        println!(
            "inv[{i}] b: kpc={:08x} tm={:08x} act={:08x} odu={:08x} te_dim0={:08x}",
            w(&ib.data, i * 352 + 36),
            w(&ib.data, i * 352 + 52),
            w(&ib.data, i * 352 + 68),
            w(&ib.data, i * 352 + 96),
            w(&ib.data, i * 352 + 112)
        );
    }
}

/// The pinned IE chain (the gate test's own stage list).
fn build_stages_pub() -> Vec<Box<dyn zeolite::vpux::passes::Pass>> {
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
        Box::new(zeolite::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass),
        Box::new(zeolite::vpux::passes::adjust_input_shape::AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass,
        ),
        Box::new(zeolite::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ]
}

/// Print the defining-op chain of every NCEClusterTask's input/output
/// slot-0/slot-20 operands (the nce_operand_addr walk).
#[test]
#[allow(unused_assignments)]
fn mnist4_nce_operand_chains() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("mnist-12.xml")).unwrap();
    let bin = std::fs::read(dir.join("mnist-12.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut stages = build_stages_pub();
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
    run_default_hw_tail(&mut ctx, &pc);
    let nce: Vec<OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "NCEClusterTask")
        .collect();
    for t in nce {
        let loc = ctx.op(t).loc.clone();
        let seg = ctx
            .get_attr(t, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let mut op_idx = 0usize;
        let operands = ctx.op(t).operands.clone();
        for (i, &sz) in seg.iter().enumerate() {
            if i == 0 || i == 20 {
                let v = operands.get(op_idx).copied();
                if let Some(v) = v {
                    println!("--- {loc:?} slot {i} (sz {sz}) chain:");
                    let mut v = v;
                    for _ in 0..10 {
                        let d = ctx.value(v).def;
                        match d {
                            zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
                                let n = ctx.op(op).name.clone();
                                let offs = ctx
                                    .get_attr(op, "static_offsets")
                                    .and_then(|a| a.as_int_array())
                                    .map(|a| format!("{:?}", a.to_vec()))
                                    .unwrap_or_default();
                                println!("    {} {} {offs}", n.dialect, n.op);
                                if n.dialect == "VPURT" && n.op == "DeclareBuffer" {
                                    println!(
                                        "      byte_offset={:?}",
                                        ctx.get_attr(op, "byte_offset").and_then(|a| a.as_int())
                                    );
                                    break;
                                }
                                v = ctx.op(op).operands[0];
                            }
                            _ => {
                                println!("    <blockarg>");
                                break;
                            }
                        }
                    }
                }
            }
            op_idx += sz as usize;
        }
    }
}

/// Run the tail member-by-member and print the task order after every
/// member — the hunt for the pass that puts the ConvertDMA between the
/// fetch placeholders (the golden keeps [fetch-DPU, fetch-SHV, sync,
/// ConvertDMA]).
#[test]
fn mnist4_tail_task_order_trace() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("mnist-12.xml")).unwrap();
    let bin = std::fs::read(dir.join("mnist-12.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut stages: Vec<Box<dyn zeolite::vpux::passes::Pass>> = vec![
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
        Box::new(zeolite::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass),
        Box::new(zeolite::vpux::passes::adjust_input_shape::AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass,
        ),
        Box::new(zeolite::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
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
    let task_order = |ctx: &IrContext| -> Vec<String> {
        ctx.walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
            .map(|o| {
                ctx.op(o)
                    .loc
                    .clone()
                    .unwrap_or_else(|| "?".into())
                    .split('.')
                    .next_back()
                    .unwrap_or("?")
                    .to_string()
            })
            .collect()
    };
    let barrier_wiring = |ctx: &IrContext| -> Vec<String> {
        // each task: loc + the wait/update barrier DECL locs
        let mut val_name = std::collections::HashMap::new();
        for o in ctx.walk_block(ctx.module_block()) {
            if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "DeclareVirtualBarrier" {
                let l = ctx.op(o).loc.clone().unwrap_or_else(|| "?".into());
                let short = l.split('.').next_back().unwrap_or("?").to_string();
                val_name.insert(ctx.op(o).results[0], short);
            }
        }
        ctx.walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
            .map(|o| {
                let seg = ctx
                    .get_attr(o, "operandSegmentSizes")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                let ops = ctx.op(o).operands.clone();
                let nw = seg.first().copied().unwrap_or(0) as usize;
                let nu = seg.get(1).copied().unwrap_or(0) as usize;
                let wait: Vec<String> = ops[..nw]
                    .iter()
                    .map(|&v| val_name.get(&v).cloned().unwrap_or_else(|| "?".into()))
                    .collect();
                let update: Vec<String> = ops[nw..nw + nu]
                    .iter()
                    .map(|&v| val_name.get(&v).cloned().unwrap_or_else(|| "?".into()))
                    .collect();
                format!(
                    "{} wait={:?} update={:?}",
                    ctx.op(o).loc.clone().unwrap_or_default(),
                    wait,
                    update
                )
            })
            .collect()
    };
    let mut prev = task_order(&ctx);
    for entry in zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx(
        &zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions::default(),
    ) {
        let name = entry.name();
        if name.contains("WlmSplitGraphToPages") {
            // the queue assignment the FIFO simulation walks
            let func = ctx
                .get_ops_by_name(ctx.module_block(), "func", "func")
                .into_iter()
                .next()
                .unwrap();
            let queues = zeolite::vpux::core::barrier_info::get_task_op_queues(
                &ctx,
                ctx.exec_body_block(func),
                1,
                None,
            );
            for (q, v) in queues.iter() {
                let by_index: std::collections::HashMap<u32, String> = ctx
                    .walk_block(ctx.module_block())
                    .into_iter()
                    .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
                    .map(|o| {
                        (
                            ctx.get_attr(o, "taskIndex")
                                .and_then(|a| a.as_int())
                                .unwrap_or(-1) as u32,
                            ctx.op(o).loc.clone().unwrap_or_default(),
                        )
                    })
                    .collect();
                let locs: Vec<String> = v
                    .iter()
                    .map(|&i| by_index.get(&i).cloned().unwrap_or_default())
                    .collect();
                println!("QUEUE {q:?}: {locs:?}");
            }
        }
        let mut e = entry;
        let _ = e.run(&mut ctx, &pc);
        let now = task_order(&ctx);
        if now != prev {
            println!("ORDER CHANGED after {name}:");
            println!("  {:?}", now);
            prev = now;
        }
        if name.contains("WlmSplitGraphToPages") {
            println!("BARRIER WIRING after WlmSplit:");
            for t in barrier_wiring(&ctx) {
                println!("  {t}");
            }
        }
    }
}

/// Full hex dump of one named section in both blobs (payload bytes).
#[test]
fn mnist4_dump_named_section() {
    let which = std::env::var("MNIST4_SEC").unwrap_or_else(|_| ".strtab".to_string());
    let Ok(ours) = std::fs::read("/tmp/opencode/mnist-dumps/mnist3-ours.blob") else {
        eprintln!("SKIP: mnist3-ours.blob absent — run mnist3_vpu_pipeline_error_ledger first");
        return;
    };
    let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();
    let ea = ElfFile::parse(&ours).unwrap();
    let eb = ElfFile::parse(&golden).unwrap();
    for (label, e) in [("OURS", &ea), ("GOLDEN", &eb)] {
        match e.find(&which) {
            Some(s) => {
                println!("=== {label} {which} ({} bytes) ===", s.data.len());
                for (i, ch) in s.data.iter().enumerate() {
                    if i % 32 == 0 {
                        println!();
                        print!("+{i:05}: ");
                    }
                    if ch.is_ascii_graphic() || *ch == b' ' {
                        print!("{}", *ch as char);
                    } else {
                        print!(".");
                    }
                }
                println!();
            }
            None => println!("=== {label} {which} NOT PRESENT ==="),
        }
    }
}

/// THE MNIST COMPILE-PERF PROTOCOL (the m4 perf test's own form): warm
/// page cache, 5 runs, MEDIAN over the full chain (read_model ->
/// import -> the pinned IE chain -> the DefaultHW tail -> the blob
/// emission) — the one-sided <= 1.2 gate vs the reference's own
/// result.json median.
#[ignore = "wall-clock compile-perf budget vs a reference measured on fast hardware; the 2-core CI runner measures ~2.6x (the no-fail-fast census: 0.268 s vs the 0.103 s reference) and cannot hold it — a benchmark, not a correctness gate; run per-campaign with --ignored on a reference-class host (org #9 sweep)"]
#[test]
fn mnist4_compile_perf() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("mnist-12.xml")).unwrap();
    let bin = std::fs::read(dir.join("mnist-12.bin")).unwrap();
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[494; 5], [404; 5], [342; 5], [296; 5], [262; 5]],
        activity_factor: 0.04710538685321808,
    };
    let mut times: Vec<u128> = Vec::new();
    for _ in 0..7 {
        let t0 = std::time::Instant::now();
        let model = read_model(&xml, &bin).unwrap();
        let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
        let mut ctx = module.to_substrate();
        let pc = PassContext::default();
        let mut stages = build_stages_pub();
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
        run_default_hw_tail(&mut ctx, &pc);
        let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
        let blob = zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf).unwrap();
        times.push(t0.elapsed().as_micros());
        std::hint::black_box(&blob);
    }
    times.sort();
    let median_ms = times[times.len() / 2] as f64 / 1000.0;
    println!("mnist compile median: {median_ms:.3} ms (runs {times:?})");
    // the reference's own median (mnist-12.result.json): 0.129 s
    let ours_vs_ref = median_ms / 129.0;
    println!("ratio ours/reference: {ours_vs_ref:.3} (the one-sided <= 1.2 gate)");
    assert!(
        ours_vs_ref <= 1.2,
        "compile perf regressed: {median_ms:.3} ms vs the reference 129 ms"
    );
}
