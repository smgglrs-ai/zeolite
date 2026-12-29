//! gqa9 harness — the scheduler order walk, the band
//! declare-order, and the LinearScan liveness reuse (the three final
//! roots to the 311384-B byte gate).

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

pub fn emit_gqa_ctx() -> (zeolite::vpux::ir::IrContext, IeModule<'static>) {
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
    // GQA15: the lower-IE2VU pipeline's Canonicalizer member
    // (NPU37XX/conversion/pipelines.cpp:31-35 — the refdump 25839 slot)
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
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

pub fn emit_gqa_blob() -> Vec<u8> {
    let (ctx, module2) = emit_gqa_ctx();
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[0; 5]; 5],
        activity_factor: 0.0,
    };
    zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf).unwrap()
}

/// The IE-side conv/multiply state entering ConvertLayers2VPU (the
/// static_scale owner: does the qk conv carry the 0.0883883461 scale
/// the reference's FuseScale folds?).
#[test]
fn gqa9_ie_conv_state() {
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
    for o in ctx.walk_block(ctx.module_block()) {
        let n = ctx.op(o).name.to_string();
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        if n == "IE.Convolution" {
            let ss = ctx.get_attr(o, "static_scale");
            println!("CONV {loc} static_scale={ss:?}");
        } else if n == "IE.Multiply" {
            println!("MULTIPLY {loc}");
        } else if n == "IE.Attention" || n == "IE.ScaledDotProductAttention" {
            println!("{n} {loc}");
        }
    }
}

#[test]
fn gqa9_ie_op_census() {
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
    let mut census: std::collections::BTreeMap<String, usize> = Default::default();
    for o in ctx.walk_block(ctx.module_block()) {
        *census.entry(ctx.op(o).name.to_string()).or_default() += 1;
    }
    for (k, v) in census {
        println!("{v:4} {k}");
    }
}

#[test]
fn gqa9_nce_conv_attrs() {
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
    for o in ctx.walk_block(ctx.module_block()) {
        let n = ctx.op(o).name.to_string();
        if n.contains("NCE") {
            let loc = ctx.op(o).loc.clone().unwrap_or_default();
            println!("OP {n} {loc}");
            for (k, v) in ctx.op(o).attrs.iter() {
                println!("   {k} = {v:?}");
            }
        }
    }
}

#[test]
fn gqa9_pre_nce_conv_state() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in stages() {
        if _n.starts_with("24-") {
            break;
        }
        s.run(&mut ctx, &pc).unwrap();
    }
    for o in ctx.walk_block(ctx.module_block()) {
        let n = ctx.op(o).name.to_string();
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        if n == "IE.Convolution" || n == "IE.Multiply" {
            println!(
                "{n} {loc} static_scale={:?}",
                ctx.get_attr(o, "static_scale")
            );
        }
    }
}

#[test]
fn gqa9_const_declare_order() {
    let (ctx, _m) = emit_gqa_ctx();
    let mut i = 0;
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.to_string() == "const.Declare" {
            let ty = ctx.value(ctx.op(o).results[0]).ty.clone();
            let bytes = zeolite::vpux::dialect::ie::const_bytes_at_type(&ctx, o).map(|b| b.len());
            println!(
                "DECL[{i:2}] {:?} {:?} {} bytes loc={}",
                ty.elem_type,
                ty.shape.raw(),
                bytes.unwrap_or(0),
                ctx.op(o).loc.clone().unwrap_or_default()
            );
            i += 1;
        }
    }
}

#[test]
fn gqa9_task_sequence() {
    let (ctx, _m) = emit_gqa_ctx();
    let mut i = 0;
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]);
            let n = inner.name.clone();
            let page = ctx
                .get_attr(o, "wlm_page")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            let mut io = String::new();
            if !inner.operands.is_empty() {
                let mut parts = Vec::new();
                for &v in inner.operands.iter().take(2) {
                    let t = &ctx.value(v).ty;
                    parts.push(format!("{:?}{:?}", t.elem_type, t.shape.raw()));
                }
                io = parts.join("->");
            }
            println!(
                "TASK[{i:2}] p{page} {n}.{:?} {io}",
                ctx.op(o).loc.clone().unwrap_or_default()
            );
            i += 1;
        }
    }
}

#[test]
fn gqa9_barrier_ids() {
    let (ctx, _m) = emit_gqa_ctx();
    let mut i = 0;
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.to_string() == "VPURT.ConfigureBarrier" {
            let pid = ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap_or(-1);
            let loc = ctx.op(o).loc.clone().unwrap_or_default();
            println!("BAR[{i:2}] pid={pid} {loc}");
            i += 1;
        }
    }
}

#[test]
fn gqa9_task_wiring() {
    let (ctx, _m) = emit_gqa_ctx();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]);
            let loc = ctx.op(o).loc.clone().unwrap_or_default();
            let (wv, uv) = {
                let seg = ctx
                    .get_attr(o, "operandSegmentSizes")
                    .and_then(|a| a.as_int_array())
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| vec![0, ctx.op(o).operands.len() as i64]);
                let operands = ctx.op(o).operands.clone();
                let w = operands[..seg[0] as usize].to_vec();
                let u = operands[seg[0] as usize..seg[0] as usize + seg[1] as usize].to_vec();
                (w, u)
            };
            let w: Vec<String> = wv.iter().map(|&v| bar_loc(&ctx, v)).collect();
            let u: Vec<String> = uv.iter().map(|&v| bar_loc(&ctx, v)).collect();
            println!(
                "WIRE {}.{} {loc}\n   waits {w:?}\n   updates {u:?}",
                inner.name.dialect, inner.name.op
            );
        }
    }
}

fn bar_loc(ctx: &zeolite::vpux::ir::IrContext, v: zeolite::vpux::ir::ValueId) -> String {
    match ctx.value(v).def {
        zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
            format!("{}", ctx.op(op).loc.clone().unwrap_or_default())
        }
        _ => "?".into(),
    }
}
