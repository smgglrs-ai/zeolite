//! gqa10 harness — the cos-gather barrier-graph root.
//! Probes: our wiring at the BarrierOptimization ENTRY vs the
//! reference's gqa-split-entry.ir (the golden-build pre-BO dump).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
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

fn bar_loc(ctx: &zeolite::vpux::ir::IrContext, v: zeolite::vpux::ir::ValueId) -> String {
    match ctx.value(v).def {
        zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
            format!("{}", ctx.op(op).loc.clone().unwrap_or_default())
        }
        _ => "?".into(),
    }
}

/// Runs the gqa pipeline up to (NOT including) the named backend tail
/// member (the tail = build_vpuip_default_hw_pipeline_40xx, which owns
/// BarrierOptimization).
fn emit_gqa_ctx_before(stop_at: &str) -> zeolite::vpux::ir::IrContext {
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
    let entries = zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx(
        &zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions::default(),
    );
    for mut e in entries {
        if e.name() == stop_at {
            return ctx;
        }
        // the tail discipline: gaps are skipped loudly, passes must run
        let _ = e.run(&mut ctx, &pc);
    }
    panic!("{stop_at} not found in the backend tail pipeline");
}

/// The wiring (waits/updates per task, program order) at the
/// BarrierOptimization entry — comparable with the reference's
/// gqa-split-entry.ir Task lines.
#[test]
fn gqa10_wiring_at_bo_entry() {
    let ctx = emit_gqa_ctx_before("VPUIP.BarrierOptimization");
    let mut i = 0;
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]);
            let n = inner.name.clone();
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
            println!("TASK[{i:2}] {n}.{loc}\n   waits {w:?}\n   updates {u:?}",);
            i += 1;
        }
    }
}

/// The DeclareVirtualBarrier inventory (creation order) at the
/// BarrierOptimization entry.
#[test]
fn gqa10_barriers_at_bo_entry() {
    let ctx = emit_gqa_ctx_before("VPUIP.BarrierOptimization");
    let mut i = 0;
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.to_string() == "VPURT.DeclareVirtualBarrier" {
            println!(
                "BAR[{i:2}] {} uses={}",
                ctx.op(o).loc.clone().unwrap_or_default(),
                ctx.value(ctx.op(o).results[0]).uses.len()
            );
            i += 1;
        }
    }
    println!("TOTAL {i}");
}

fn dump_wiring(ctx: &zeolite::vpux::ir::IrContext, tag: &str) {
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]);
            let n = inner.name.clone();
            let loc = ctx.op(o).loc.clone().unwrap_or_default();
            if !loc.contains("gather") && !loc.contains("memperm") {
                continue;
            }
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
            let id_of = |v: zeolite::vpux::ir::ValueId| -> String {
                match ctx.value(v).def {
                    zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
                        format!("{}#{op:?}", ctx.op(op).loc.clone().unwrap_or_default())
                    }
                    _ => "?".into(),
                }
            };
            let w: Vec<String> = wv.iter().map(|&v| id_of(v)).collect();
            let u: Vec<String> = uv.iter().map(|&v| id_of(v)).collect();
            println!("{tag} {n}.{loc}\n   waits {w:?}\n   updates {u:?}");
        }
    }
}

/// The gather/memperm wiring after EVERY tail pass — the bisect for
/// where our chain merges the cos-SW barrier into .memperm_NCWH.
#[test]
fn gqa10_wiring_per_tail_pass() {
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
    let entries = zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx(
        &zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions::default(),
    );
    dump_wiring(&ctx, "== pre-tail");
    for mut e in entries {
        let name = e.name();
        let _ = e.run(&mut ctx, &pc);
        dump_wiring(&ctx, &format!("== after {name}"));
    }
}
