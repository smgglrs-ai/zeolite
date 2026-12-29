//! gqa8 harness — closing the three interlocked roots
//! (task order/count, allocation liveness reuse, constant band).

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
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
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

mod gqa_stages {
    include!("gqa_stage_list.rs");
}
pub use gqa_stages::stages;

fn emit_gqa_ctx() -> (zeolite::vpux::ir::IrContext, IeModule<'static>) {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in stages() {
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
    run_default_hw_tail(&mut ctx, &pc);
    let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
    (ctx, module2)
}

/// The VPUIP.Expand ops' in/out memory kinds right before ConvertExpand
/// (the expanded-buffer DDR-vs-CMX owner hunt: the reference's allocs
/// come out @DDR — convert_expand.cpp:409-410 copies outputType).
#[test]
fn gqa8_expand_spaces() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in stages() {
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
    // stop right BEFORE / right AFTER the tail's ConvertExpand (env
    // GQA8_AFTER=1 stops after) and dump every op touching the
    // expanded buffers (loc expand_copy / expand_subview / the allocs)
    use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
    use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;

    use zeolite::vpux::ir::OpName;
    // bisect mode (GQA8_BISECT=1): after EVERY tail entry, print the
    // pad_filter expanded-buffer mem kind (the alloc feeding the
    // expand_subview_0_12 SubView chain, or its successors)
    if std::env::var("GQA8_BISECT").is_ok() {
        for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
            let name = entry.name();
            let mut e = entry;
            let _ = e.run(&mut ctx, &pc);
            if name == "VPUIP.OptimizeCopies" {
                // dump the converted_to_f16 chains: every Copy whose
                // loc mentions converted_to_f16, with its input's
                // defining op + the parent's output-buffer definer
                for o in ctx.walk_block(ctx.module_block()) {
                    let loc = ctx.op(o).loc.clone().unwrap_or_default();
                    if ctx.op(o).name == OpName::new("VPUIP", "Copy")
                        && loc.contains("converted_to_f16")
                    {
                        let inp = ctx.op(o).operands[0];
                        let mut chain = Vec::new();
                        let mut v = inp;
                        for _ in 0..8 {
                            match ctx.defining_op(v) {
                                Some(d) => {
                                    chain.push(format!(
                                        "{}.{:?}[{:?}->{:?}]",
                                        ctx.op(d).name.dialect,
                                        ctx.op(d).name.op,
                                        ctx.value(ctx.op(d).operands.first().copied().unwrap_or(v))
                                            .ty
                                            .mem_kind,
                                        ctx.value(v).ty.mem_kind
                                    ));
                                    match ctx.op(d).operands.first().copied() {
                                        Some(x) if !ctx.op(d).operands.is_empty() => v = x,
                                        _ => break,
                                    }
                                }
                                None => {
                                    chain.push("blockarg".into());
                                    break;
                                }
                            }
                        }
                        println!("CONVCOPY {loc} chain={chain:?}");
                    }
                }
                break;
            }
        }
        return;
    }
    let after = std::env::var("GQA8_AFTER").is_ok();
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let is_ce = entry.name() == "VPUIP.ConvertExpand";
        let mut e = entry;
        let _ = e.run(&mut ctx, &pc);
        if is_ce && after {
            break;
        }
    }
    let ops = ctx.walk_block(ctx.module_block());
    let mut n_expand = 0;
    let mut n_copy = 0;
    let mut n_concat = 0;
    for &o in &ops {
        let name = ctx.op(o).name.to_string();
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        if name == "VPUIP.Expand" {
            n_expand += 1;
        }
        if name == "VPUIP.Copy" && loc.contains("expand") {
            n_copy += 1;
            println!(
                "XCOPY operands {:?}",
                ctx.op(o)
                    .operands
                    .iter()
                    .map(|&v| format!("{:?}", ctx.value(v).ty.mem_kind))
                    .collect::<Vec<_>>()
            );
        }
        if name == "VPUIP.ConcatView" && loc.contains("as_convolution") {
            n_concat += 1;
        }
    }
    // the concat chains: who consumes the expanded buffers (the
    // reference's NCE takes the padded filter straight from DDR)
    for &o in &ops {
        if ctx.op(o).name == OpName::new("VPUIP", "ConcatView") {
            let loc = ctx.op(o).loc.clone().unwrap_or_default();
            if !loc.contains("as_convolution") {
                continue;
            }
            let res = ctx.op(o).results[0];
            let users = ctx.users(res);
            let user_desc = users
                .iter()
                .map(|&u| {
                    format!(
                        "{}.{:?}@{:?}->{:?}",
                        ctx.op(u).name.dialect,
                        ctx.op(u).name.op,
                        ctx.value(ctx.op(u).operands[0]).ty.mem_kind,
                        ctx.op(u).operands.get(1).map(|&v| ctx.value(v).ty.mem_kind)
                    )
                })
                .collect::<Vec<_>>();
            println!("CONCAT loc={loc} users={user_desc:?}");
        }
    }
    println!("COUNTS expand={n_expand} expand-copies={n_copy} concat={n_concat}");
    let mut touched = Vec::new();
    for &o in &ops {
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        if loc.contains("expand_copy") || loc.contains("expand_subview") {
            touched.push(o);
        }
    }
    for o in touched {
        let name = ctx.op(o).name.to_string();
        let ops = ctx.op(o).operands.clone();
        let mut parts = Vec::new();
        for &v in &ops {
            let def = ctx.defining_op(v);
            let defn = def.map(|d| ctx.op(d).name.to_string()).unwrap_or_default();
            parts.push(format!(
                "{:?}@{:?}<-{defn}",
                ctx.value(v).ty.mem_kind,
                ctx.value(v).ty.shape.raw()
            ));
        }
        println!(
            "XBUF {name} loc={} operands [{}]",
            ctx.op(o).loc.clone().unwrap_or_default(),
            parts.join(", ")
        );
    }
}

/// Our final task list with names — the op-by-op comparison base
/// against the reference's pinned 50-op schedule (trace.log's
/// feasible-schedule listing).
#[test]
fn gqa8_task_names() {
    let (ctx, _module2) = emit_gqa_ctx();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
            // the src/dst memory spaces of DMA-class tasks
            let mut io = String::new();
            if inner.dialect == "VPUIP" && inner.op.ends_with("DMA") {
                let inner_id = ctx.block(body).ops[0];
                let n = ctx.op(inner_id).operands.len();
                let ops = ctx.op(inner_id).operands.clone();
                let mut kinds = Vec::new();
                for &v in ops.iter().take(n) {
                    kinds.push(format!("{:?}", ctx.value(v).ty.mem_kind));
                }
                io = kinds.join("->");
            }
            println!(
                "TASK {}.{:18} {} {}",
                inner.dialect,
                inner.op,
                io,
                ctx.op(o).loc.clone().unwrap_or_default()
            );
        }
    }
}

/// The Greater/Select SW kernels' operand types (the const-conversion
/// divergence hunt: the reference's Greater const is f16 8 B, ours
/// reads 32 B — the i64 form?).
#[test]
fn gqa8_greater_operands() {
    let (ctx, _module2) = emit_gqa_ctx();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let b = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(b).ops[0]).name.clone();
            if inner.dialect == "VPUIP" && inner.op == "SW.Kernel" {
                let loc = ctx.op(o).loc.clone().unwrap_or_default();
                if loc.contains("greater") || loc.contains("select") || loc.contains("vert") {
                    let inner_id = ctx.block(b).ops[0];
                    let ops = ctx.op(inner_id).operands.clone();
                    let tys: Vec<String> = ops
                        .iter()
                        .map(|&v| {
                            let ty = ctx.value(v).ty.clone();
                            format!("{:?}@{:?}", ty.elem_type, ty.shape.raw())
                        })
                        .collect();
                    println!("GREATERTASK {loc} operands {tys:?}");
                }
            }
        }
    }
}

/// The const types + the DMA chains that read them (the Greater const
/// band item: the reference reads ONE f16 8-B const; ours declares
/// [1,1,1,4] 32 B — which type, and which DMA reads it?).
#[test]
fn gqa8_const_types() {
    use zeolite::vpux::ir::OpName as ON;
    let (ctx, _module2) = emit_gqa_ctx();
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name == ON::new("const", "Declare") {
            let ty = ctx.value(ctx.op(o).results[0]).ty.clone();
            let bytes = zeolite::vpux::dialect::ie::const_bytes_at_type(&ctx, o);
            println!(
                "CTYPE {:?} {:?} {} bytes loc={}",
                ty.elem_type,
                ty.shape.raw(),
                bytes.map(|b| b.len()).unwrap_or(0),
                ctx.op(o).loc.clone().unwrap_or_default()
            );
        }
    }
}

/// The Greater const's raw payload (the type says F16 [1,1,1,4] = 8 B
/// but const_bytes_at_type reports 32 — the i64 data under an F16
/// type?).
#[test]
fn gqa8_greater_const_bytes() {
    use zeolite::vpux::ir::OpName as ON;
    let (ctx, _module2) = emit_gqa_ctx();
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name == ON::new("const", "Declare") {
            let loc = ctx.op(o).loc.clone().unwrap_or_default();
            if loc.contains("mask_greater") || loc.contains("vert") || loc.contains("past_seqlen") {
                let bytes = zeolite::vpux::dialect::ie::const_bytes_at_type(&ctx, o);
                println!(
                    "GBYTES {loc} {:02x?}",
                    bytes
                        .map(|b| b[..(b.len().min(40))].to_vec())
                        .unwrap_or_default()
                );
            }
        }
    }
    // the golden's constant band bytes at the Greater slot (0xc0..0xd0)
    let golden = std::fs::read(corpus_dir().join("zattn-gqa-rot.blob")).unwrap();
    let e = zeolite::elf::ElfFile::parse(&golden).unwrap();
    let band = e.find("buffer.Constant.0.constant").unwrap().data.clone();
    println!("GOLD band[0xc0..0xe0] = {:02x?}", &band[0xc0..0xe0]);
    println!("GOLD band[0x0..0x120] = {:02x?}", &band[0x0..0x120]);
}
