//! gqa16 probes — the SDPA-output as_fc window (the scattered-V
//! maxpool-input chain: ours [PC transpose_in + ShapeCast shapecast_in +
//! PC] vs the reference's ONE PermuteCast [4,1,1,128] -> [1,128,4,1]).

use std::path::PathBuf;

use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::passes::ie::func_bodies;
use zeolite::vpux::passes::{Pass, PassContext};

mod gqa_stages {
    include!("gqa_stage_list.rs");
}

fn corpus_dir() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

fn base_ctx() -> zeolite::vpux::ir::IrContext {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    module.to_substrate()
}

fn dump_window(ctx: &zeolite::vpux::ir::IrContext, tag: &str) {
    let body = func_bodies(ctx).into_iter().next().unwrap();
    for o in ctx.walk_block(body) {
        let d = ctx.op(o);
        let loc = d.loc.clone().unwrap_or_default();
        if !(loc.contains("scatter_v") || loc.contains("as_fc") || loc.contains("to_maxpool")) {
            continue;
        }
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        let in_tys: Vec<String> = d
            .operands
            .iter()
            .map(|&v| {
                let def = ctx
                    .defining_op(v)
                    .map(|p| ctx.op(p).loc.clone().unwrap_or_default())
                    .unwrap_or_else(|| "blockarg".into());
                format!("{def}:{:?}", ctx.value_type(v))
            })
            .collect();
        let out_tys: Vec<String> = d
            .results
            .iter()
            .map(|&v| format!("{:?}", ctx.value_type(v)))
            .collect();
        println!("{tag} {name:24} {loc:58} in{in_tys:?} -> {out_tys:?}");
    }
}

/// The V-chain (the scattered-V value's consumer chain) after EVERY
/// IE-level stage — the divergence bisect vs the refdump rungs
/// (22761 MemPermute / 22832 ConvertMemPermuteToOpPass / 23010 canon).
#[test]
fn gqa16_vchain_stage_bisect() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    let body0 = func_bodies(&ctx).into_iter().next().unwrap();
    for (n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
        let body = func_bodies(&ctx).into_iter().next().unwrap();
        // the scatter_v scatter result: walk ops, find the one whose loc is
        // attn.scatter_v.scatter_out and print its consumers' chain
        let mut lines = vec![];
        let mut chain_locs: Vec<String> = vec![];
        for o in ctx.walk_block(body) {
            let d = ctx.op(o);
            let loc = d.loc.clone().unwrap_or_default();
            let name = format!("{}.{}", d.name.dialect, d.name.op);
            let uses_scatter_v = d.operands.iter().any(|&v| {
                ctx.defining_op(v)
                    .map(|p| {
                        let dl = ctx.op(p).loc.clone().unwrap_or_default();
                        dl.contains("scatter_v.scatter_out")
                            || chain_locs.contains(&dl)
                    })
                    .unwrap_or(false)
            });
            if loc.contains("scatter_v") || uses_scatter_v {
                let in_locs: Vec<String> = d
                    .operands
                    .iter()
                    .map(|&v| {
                        ctx.defining_op(v)
                            .map(|p| ctx.op(p).loc.clone().unwrap_or_default())
                            .unwrap_or_else(|| "blockarg".into())
                    })
                    .collect();
                let oty = d
                    .results
                    .first()
                    .map(|&v| format!("{:?}", ctx.value_type(v)))
                    .unwrap_or_default();
                lines.push(format!(
                    "CHAIN {name:22} {loc:56} in{in_locs:?} -> {oty}"
                ));
                chain_locs.push(loc.clone());
            }
        }
        println!("== after {n}");
        for l in lines {
            println!("   {l}");
        }
        let _ = body0;
    }
}

/// The window at the post-c2V canonicalizer state (the refdump 26020 rung).
#[test]
fn gqa16_window_post_c2v() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    dump_window(&ctx, "C2V");
}

/// The window at the VPU-dialect pipeline exit (the state entering
/// OneShotBufferizeVPU2VPUIP — the refdump 35809 rung).
#[test]
fn gqa16_window_vpu_exit() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    dump_window(&ctx, "VPUX");
}
