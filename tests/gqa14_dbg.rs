//! gqa14 probes — the [1]-sandwich collapse window (VPUIP tail).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::ie::func_bodies;
use zeolite::vpux::passes::{Pass, PassContext};

mod gqa_stages {
    include!("gqa_stage_list.rs");
}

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

fn wrap_ctx() -> zeolite::vpux::ir::IrContext {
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
    let entries = build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default());
    for mut e in entries {
        if e.name() == "VPUIP.WrapIntoAsyncRegions" {
            break;
        }
        let _ = e.run(&mut ctx, &pc);
    }
    ctx
}

/// The position_ids/rope window at the wrap entry, with operand
/// provenance and result types (the refdump-50848 comparison form).
#[test]
fn gqa14_position_ids_window() {
    let ctx = wrap_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    let ops = ctx.walk_block(body);
    let mut keep = vec![false; ops.len()];
    for (i, &o) in ops.iter().enumerate() {
        let d = ctx.op(o);
        let loc = d.loc.clone().unwrap_or_default();
        if loc.contains("past_seqlen")
            || loc.contains("position_ids")
            || loc.contains("rope_q")
            || loc.contains("cos_gather")
            || loc.contains("sin_gather")
        {
            keep[i] = true;
            // operands' defining locs
            for &arg in &d.operands {
                if let Some(def) = ctx.defining_op(arg) {
                    if let Some(pos) = ops.iter().position(|&x| x == def) {
                        keep[pos] = true;
                    }
                }
            }
        }
    }
    for (i, &o) in ops.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        let d = ctx.op(o);
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        let loc = d.loc.clone().unwrap_or_default();
        let ops_str: Vec<String> = d
            .operands
            .iter()
            .map(|&v| {
                let def = ctx
                    .defining_op(v)
                    .map(|p| ctx.op(p).loc.clone().unwrap_or_default())
                    .unwrap_or_else(|| "arg".into());
                let ty = format!("{:?}", ctx.value(v).ty.shape.raw());
                format!("{def}({ty})")
            })
            .collect();
        let res: Vec<String> = d
            .results
            .iter()
            .map(|&v| {
                let users: Vec<String> = ctx
                    .value(v)
                    .uses
                    .iter()
                    .map(|u| {
                        let od = u.op;
                        format!(
                            "{}@{}",
                            ctx.op(od).name.op,
                            ctx.op(od).loc.clone().unwrap_or_default()
                        )
                    })
                    .collect();
                format!("{:?}u{:?}", ctx.value(v).ty.shape.raw(), users)
            })
            .collect();
        println!(
            "W {name:24} {loc:60} <- [{}] -> {:?}",
            ops_str.join(", "),
            res
        );
    }
}
