//! zdec17 harness — private /tmp/opencode/zdec17_* names.
//! THE ROPE-STAGING CLUSTER PROBES:
//!  (1) `zdec17_the_full_blob_diff` — the mission gate with the CORRECT
//!      zdec2 perf inputs (the golden's own perf.metrics rows decoded:
//!      ticks [2254,1844,1560,1352,1193]/activity 0.037824519 — the
//!      zdec8/zdec11 harnesses pinned the ROPE rows [175,..], which
//!      the zdec16 report's "perf.metrics byte-identical"
//!      claim could not have been made against);
//!  (2) `zdec17_rope_chain_dump` — the final-IR rope chain: every
//!      VPURT.DeclareBuffer (section/offset/type-with-strides), every
//!      VPUIP.StaticAlloc, every NNDMA/PermuteDMA with its operand
//!      def-chains and types — the diff surface against the reference's
//!      own VPUASM-entry dump (~/.cache/zeolite/refdump/zdec2.BEFORE.ir).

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
use zeolite::vpux::ir::{IrContext, ValueDef};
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
    let mut skipped: Vec<String> = Vec::new();
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        if let Err(err) = e.run(&mut ctx, &pc) {
            skipped.push(format!(
                "{}: {}",
                err.pass,
                err.message.lines().next().unwrap_or("")
            ));
        }
    }
    if !skipped.is_empty() {
        std::fs::create_dir_all("/tmp/opencode/zdec17").unwrap();
        std::fs::write("/tmp/opencode/zdec17/tail-skipped.txt", skipped.join("\n")).unwrap();
    }
    (ctx, unsafe {
        std::mem::transmute::<IeModule, IeModule<'static>>(module)
    })
}

fn ty_str(ctx: &IrContext, v: zeolite::vpux::ir::ValueId) -> String {
    let t = ctx.value_type(v);
    let strides = match &t.strides {
        Some(s) => format!(
            ", strides=[{}]",
            s.iter()
                .map(|b| (b / (t.elem_type.bit_width() as i64)).to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        None => String::new(),
    };
    format!(
        "memref<{}x{:?}{} {:?}>",
        t.shape
            .0
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("x"),
        t.elem_type,
        strides,
        t.mem_kind
    )
}

/// the operand's defining chain (up to 4 hops of pure views) + types.
fn def_chain(ctx: &IrContext, v: zeolite::vpux::ir::ValueId) -> String {
    let mut out = ty_str(ctx, v);
    let mut v = v;
    for _ in 0..4 {
        let next = match ctx.value(v).def {
            ValueDef::OpResult { op, .. } => {
                let o = ctx.op(op);
                let extra = match (&o.name.dialect[..], &o.name.op[..]) {
                    ("VPURT", "DeclareBuffer") => format!(
                        " @{}+{}",
                        o.attrs
                            .get("section")
                            .and_then(|a| a.as_str())
                            .unwrap_or("DDR"),
                        o.attrs
                            .get("byte_offset")
                            .and_then(|a| a.as_int())
                            .unwrap_or(0)
                    ),
                    ("VPUIP", "StaticAlloc") => format!(
                        " @DDR+{}",
                        o.attrs
                            .get("offset")
                            .or_else(|| o.attrs.get("byte_offset"))
                            .and_then(|a| a.as_int())
                            .unwrap_or(0)
                    ),
                    ("VPUIP", "SubView") => format!(
                        " sv_off={:?} sv_sz={:?}",
                        o.attrs.get("static_offsets").and_then(|a| a.as_int_array()),
                        o.attrs.get("static_sizes").and_then(|a| a.as_int_array())
                    ),
                    _ => String::new(),
                };
                out.push_str(&format!(" <- {}.{}{}", o.name.dialect, o.name.op, extra));
                o.operands.first().copied()
            }
            ValueDef::BlockArg { block, index } => {
                out.push_str(&format!(" <arg b{block:?}#{index}>"));
                None
            }
        };
        match next {
            Some(n) if !ctx.value(n).uses.is_empty() => v = n,
            _ => break,
        }
    }
    out
}

/// THE ROPE-CHAIN DUMP: every DeclareBuffer / StaticAlloc / DMA-shaped
/// op in the final IR, in walk order.
#[test]
fn zdec17_rope_chain_dump() {
    let (ctx, _module) = run_chain_with_module("zdec2");
    std::fs::create_dir_all("/tmp/opencode/zdec17").unwrap();
    let mut out = String::new();
    for (i, &o) in ctx.walk_block(ctx.module_block()).iter().enumerate() {
        let op = ctx.op(o);
        let d = &op.name.dialect[..];
        let n = &op.name.op[..];
        if (d == "VPURT" && n == "DeclareBuffer") || (d == "VPUIP" && n == "StaticAlloc") {
            out.push_str(&format!(
                "walk#{i:4} {d}.{n} @{:?}+{:?} {} {}\n",
                op.attrs.get("section").and_then(|a| a.as_str()),
                op.attrs
                    .get("byte_offset")
                    .or_else(|| op.attrs.get("offset"))
                    .and_then(|a| a.as_int()),
                ty_str(&ctx, op.results[0]),
                op.loc.clone().unwrap_or_default()
            ));
        } else if d == "VPUIP"
            && matches!(
                n,
                "NNDMA" | "PermuteDMA" | "ConvertDMA" | "SW.Kernel" | "ConcatView"
            )
        {
            out.push_str(&format!(
                "walk#{i:4} {d}.{n} loc={} port={:?} ooo={:?} txn_has={}\n",
                op.loc.clone().unwrap_or_default(),
                op.attrs.get("port").and_then(|a| a.as_int()),
                op.attrs.get("is_out_of_order").and_then(|a| a.as_int()),
                op.attrs.contains_key("dma_transaction")
            ));
            for (k, &v) in op.operands.iter().enumerate() {
                out.push_str(&format!("    op{k}: {}\n", def_chain(&ctx, v)));
            }
            if d == "VPUIP" && n == "PermuteDMA" {
                // the manual resolve trace (the +1024 hunt)
                let mut v = op.operands[0];
                for step in 0..10 {
                    match ctx.value(v).def {
                        zeolite::vpux::ir::ValueDef::OpResult { op: d_op, .. } => {
                            let o = ctx.op(d_op);
                            let offs = o
                                .attrs
                                .get("static_offsets")
                                .and_then(|a| a.as_int_array().map(|x| x.to_vec()));
                            out.push_str(&format!(
                                "    TRACE{step}: {}.{} offs={offs:?} nops={}\n",
                                o.name.dialect,
                                o.name.op,
                                o.operands.len()
                            ));
                            match (&o.name.dialect[..], &o.name.op[..]) {
                                ("VPUIP", "SubView") => v = o.operands[0],
                                ("VPUIP", "ConcatView") => v = o.operands[0],
                                ("VPUIP", "SW.Kernel") => {
                                    if step == 1 {
                                        for (k, &vv) in o.operands.iter().enumerate() {
                                            out.push_str(&format!(
                                                "    KOP{k}: {}\n",
                                                def_chain(&ctx, vv)
                                            ));
                                        }
                                    }
                                    v = *o.operands.last().unwrap();
                                }
                                ("VPURT", "DeclareBuffer") => break,
                                ("VPUIP", "NNDMA") => v = o.operands[1],
                                _ => v = *o.operands.first().unwrap(),
                            }
                        }
                        _ => break,
                    }
                }
            }
            if d == "VPUIP" && n == "PermuteDMA" && op.attrs.get("mem_perm").is_some() {
                let mem_perm: Vec<i64> = op
                    .attrs
                    .get("mem_perm")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                let (s, dd) =
                    zeolite::vpux::elf_out::task_sections::permute_dma_transaction_patterns_pub(
                        &ctx,
                        op.operands[0],
                        op.operands[1],
                        &mem_perm,
                    );
                out.push_str(&format!("    PATTERNS src dims={s:?} dst dims={dd:?}\n"));
            }
            if d == "VPUIP" && matches!(n, "NNDMA" | "PermuteDMA" | "ConvertDMA") {
                let fmt_sym = |s: zeolite::vpux::elf_out::task_sections::AddrSymbol| match s {
                    zeolite::vpux::elf_out::task_sections::AddrSymbol::Direct(a) => {
                        format!("Direct({a:#x})")
                    }
                    zeolite::vpux::elf_out::task_sections::AddrSymbol::Reloc { symbol, addend } => {
                        format!("Reloc({symbol}+{addend})")
                    }
                    zeolite::vpux::elf_out::task_sections::AddrSymbol::Unresolved(u) => {
                        format!("Unresolved({u})")
                    }
                };
                if op.operands.len() >= 2 {
                    let s =
                        zeolite::vpux::elf_out::task_sections::resolve_addr(&ctx, op.operands[0]);
                    let dd =
                        zeolite::vpux::elf_out::task_sections::resolve_addr(&ctx, op.operands[1]);
                    out.push_str(&format!(
                        "    RESOLVE src={} dst={}\n",
                        fmt_sym(s),
                        fmt_sym(dd)
                    ));
                }
            }
            if let Some(t) = op.attrs.get("dma_transaction") {
                out.push_str(&format!("    txn: {t:?}\n"));
            }
        }
    }
    std::fs::write("/tmp/opencode/zdec17/rope_chain.txt", &out).unwrap();
    eprintln!("dumped {} lines", out.lines().count());
}

/// THE PASS-TIME PROBE: per-pass wall time over the zdec2 chain (the
/// zdec6 perf-regression hunt — the merged gqa14 tree lost the 0.0277
/// precedent).
#[test]
fn zdec17_pass_times() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zdec2.xml")).unwrap();
    let bin = std::fs::read(dir.join("zdec2.bin")).unwrap();
    let mut out = String::new();
    for run in 0..3 {
        let t0 = std::time::Instant::now();
        let model = read_model(&xml, &bin).unwrap();
        let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
        let mut ctx = module.to_substrate();
        out.push_str(&format!(
            "run {run}: import {:.4}\n",
            t0.elapsed().as_secs_f64()
        ));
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
            let t = std::time::Instant::now();
            let name = s.name().to_string();
            s.run(&mut ctx, &pc).unwrap();
            let el = t.elapsed().as_secs_f64();
            if el > 0.002 {
                out.push_str(&format!("  front {name}: {:.4}\n", el));
            }
        }
        for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
            let t = std::time::Instant::now();
            let name = e.name().to_string();
            let _ = e.run(&mut ctx, &pc);
            let el = t.elapsed().as_secs_f64();
            if el > 0.002 {
                out.push_str(&format!("  hw {name}: {:.4}\n", el));
            }
        }
        let t = std::time::Instant::now();
        OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
        out.push_str(&format!("  bufferize: {:.4}\n", t.elapsed().as_secs_f64()));
        let t = std::time::Instant::now();
        AddBuffersForNetResultsPass::default()
            .run(&mut ctx, &pc)
            .unwrap();
        CanonicalizerPass.run(&mut ctx, &pc).unwrap();
        out.push_str(&format!(
            "  netresults+canon: {:.4}\n",
            t.elapsed().as_secs_f64()
        ));
        for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
            let mut e = entry;
            let t = std::time::Instant::now();
            let name = e.name().to_string();
            let _ = e.run(&mut ctx, &pc);
            let el = t.elapsed().as_secs_f64();
            if el > 0.002 {
                out.push_str(&format!("  tail {name}: {:.4}\n", el));
            }
        }
    }
    std::fs::create_dir_all("/tmp/opencode/zdec17").unwrap();
    std::fs::write("/tmp/opencode/zdec17/pass_times.txt", &out).unwrap();
    eprintln!("{out}");
}

/// THE TAIL SNAPSHOTS: the rope_k read-chain (loc rope_k_*.input-0-CMX)
/// dumped after EVERY tail pass — where the Copy(SubView→alloc) gets
/// removed and whether the view types get re-inferred (the reference's
/// strided [128,1]/[1024,128,64,1] forms).
#[test]
fn zdec17_tail_snapshots() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zdec2.xml")).unwrap();
    let bin = std::fs::read(dir.join("zdec2.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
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

    std::fs::create_dir_all("/tmp/opencode/zdec17").unwrap();
    let dump = |tag: &str, ctx: &IrContext| {
        let mut out = format!("===== {tag}\n");
        for &o in ctx.walk_block(ctx.module_block()).iter() {
            let op = ctx.op(o);
            let d = &op.name.dialect[..];
            let n = &op.name.op[..];
            let is_rope_read = (d == "VPUIP"
                && n == "NNDMA"
                && op
                    .loc
                    .as_deref()
                    .map(|l| l.contains("rope_k"))
                    .unwrap_or(false))
                || (d == "VPURT" && n == "Task");
            let loc = op.loc.clone().unwrap_or_default();
            if !is_rope_read {
                continue;
            }
            if d == "VPURT" {
                continue;
            }
            out.push_str(&format!("NNDMA {loc}\n"));
            for (k, &v) in op.operands.iter().enumerate() {
                out.push_str(&format!("  op{k}: {}\n", def_chain(ctx, v)));
            }
        }
        std::fs::write(format!("/tmp/opencode/zdec17/snap_{tag}.txt"), &out).unwrap();
    };
    dump("post_bufferize", &ctx);
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let mut e = entry;
        let name = e.name().to_string();
        let _ = e.run(&mut ctx, &pc);
        let tag = name.replace('.', "_");
        dump(&tag, &ctx);
    }
    eprintln!("snapshots written");
}

/// THE MISSION GATE, with the golden's own zdec2 perf rows.
#[test]
fn zdec17_the_full_blob_diff() {
    let (ctx, module) = run_chain_with_module("zdec2");
    std::fs::create_dir_all("/tmp/opencode/zdec17").unwrap();
    // the zdec2 golden's own VPUNN boundary (perf.metrics decoded from
    // the golden blob: rows 2254/1844/1560/1352/1193, activity
    // 0.037824519 = 0x3d1aede2)
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[2254; 5], [1844; 5], [1560; 5], [1352; 5], [1193; 5]],
        activity_factor: 0.037_824_52,
    };
    let blob =
        zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module, &perf).expect("the zdec2 emission");
    std::fs::write("/tmp/opencode/zdec17/ours.blob", &blob).unwrap();
    let golden = std::fs::read(corpus_dir().join("zdec2.blob")).unwrap();
    let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
    let rendered = zeolite::vpux::diff::render_report(&report);
    std::fs::write("/tmp/opencode/zdec17/diff.txt", &rendered).unwrap();
    eprintln!("{rendered}");
    assert_eq!(blob.len(), 852248);
}

/// THE BARRIER CONSUMER CENSUS: per ConfigureBarrier (walk order), the
/// count of tasks waiting on it — the managedBarrier +6 byte (ours 3
/// vs gold 4 on entries 8/23).
#[test]
fn zdec17_barrier_census() {
    let (ctx, _module) = run_chain_with_module("zdec2");
    let mut out = String::new();
    let bars: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .collect();
    // every task's wait set (the waits attr / the barrier operands)
    let mut wait_counts = vec![0usize; bars.len()];
    for &t in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(t);
        if op.name.dialect != "VPURT" || op.name.op != "Task" {
            continue;
        }
        for &w in &op.operands {
            // the task's wait barriers: operands that are ConfigureBarrier results
            if let zeolite::vpux::ir::ValueDef::OpResult { op: d, .. } = ctx.value(w).def {
                if ctx.op(d).name.dialect == "VPURT" && ctx.op(d).name.op == "ConfigureBarrier" {
                    if let Some(i) = bars.iter().position(|&b| b == d) {
                        wait_counts[i] += 1;
                    }
                }
            }
        }
    }
    for (i, (&b, &c)) in bars.iter().zip(wait_counts.iter()).enumerate() {
        let id = ctx.get_attr(b, "id").and_then(|a| a.as_int());
        out.push_str(&format!("barrier[{i:2}] id={id:?} waits={c}\n"));
    }
    std::fs::create_dir_all("/tmp/opencode/zdec17").unwrap();
    std::fs::write("/tmp/opencode/zdec17/barrier_census.txt", &out).unwrap();
    eprintln!("{out}");
}

/// THE WAITING-TASK LIST for barriers 8 and 23 (the consumer-count
/// owners) — which task the emitter's task_segments model misses.
#[test]
fn zdec17_barrier_waiters() {
    let (ctx, _module) = run_chain_with_module("zdec2");
    let bars: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .collect();
    let mut out = String::new();
    for want in [8usize, 23usize] {
        let bar = bars[want];
        let bar_val = ctx.op(bar).results[0];
        out.push_str(&format!(
            "== barrier[{want}] id={:?}\n",
            ctx.get_attr(bar, "id").and_then(|a| a.as_int())
        ));
        for u in ctx.users(bar_val) {
            let seg = ctx
                .get_attr(u, "operandSegmentSizes")
                .and_then(|a| a.as_int_array())
                .map(|s| s.to_vec());
            let n_ops = ctx.op(u).operands.len();
            let pos = ctx.op(u).operands.iter().position(|&v| v == bar_val);
            let _inner = ctx
                .op(ctx.block(ctx.exec_body_block(u)).ops[0])
                .name
                .op
                .clone();
            out.push_str(&format!(
                "  user kind={d}.{n} seg={seg:?} nops={n_ops} bar_pos={pos:?} loc={loc:?}\n",
                d = ctx.op(u).name.dialect,
                n = ctx.op(u).name.op,
                loc = ctx.op(u).loc
            ));
        }
    }
    std::fs::create_dir_all("/tmp/opencode/zdec17").unwrap();
    std::fs::write("/tmp/opencode/zdec17/barrier_waiters.txt", &out).unwrap();
    eprintln!("{out}");
}
