//! gqa15 probes — the VPU.VerticalFusion wrap/move/unroll family (the
//! refdump segments 366-373 window).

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

/// The VPU-dialect state entering VPU.WrapVerticalFusionRegion (the
/// refdump segment-366 form).
fn vf_entry_ctx(entry: &str) -> zeolite::vpux::ir::IrContext {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{entry}.xml"))).unwrap();
    let bin = std::fs::read(dir.join(format!("{entry}.bin"))).unwrap();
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
    let mut hit_unroll = false;
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
        if e.name() == "VPU.UnrollUnusedVerticalFusionRegion" {
            hit_unroll = true;
        }
        if hit_unroll {
            break;
        }
    }
    ctx
}

/// The op census + order at the VF pipeline entry, the refdump-366
/// comparison form (op name + loc).
#[test]
fn gqa15_vf_entry_sequence() {
    let ctx = vf_entry_ctx("zattn-gqa-rot");
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    for o in ctx.walk_block(body) {
        let d = ctx.op(o);
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        let loc = d.loc.clone().unwrap_or_default();
        let n_res = d.results.len();
        println!("VFSEQ {name:28} {loc:70} res={n_res}");
    }
}

/// The wrap-entry window around a loc substring, with operand/result
/// types (the refdump comparison form).
#[test]
fn gqa15_wrap_windows() {
    let ctx = wrap_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    let ops = ctx.walk_block(body);
    let want = |loc: &str| {
        loc.contains("scatter_k")
            || loc.contains("scatter_v")
            || loc.contains("memperm_NHCW")
            || loc.contains("transpose_in")
            || loc.contains("as_fc")
            || loc.contains("to_maxpool")
            || loc.contains("softmax")
            || loc.contains("shapecast")
    };
    let mut keep = vec![false; ops.len()];
    for (i, &o) in ops.iter().enumerate() {
        let d = ctx.op(o);
        let loc = d.loc.clone().unwrap_or_default();
        if want(&loc) {
            keep[i] = true;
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
        let ops_in: Vec<String> = d
            .operands
            .iter()
            .map(|&v| {
                let def = ctx
                    .defining_op(v)
                    .map(|p| ctx.op(p).loc.clone().unwrap_or_default())
                    .unwrap_or_else(|| "blockarg".into());
                format!("{def} : {:?}", ctx.value_type(v))
            })
            .collect();
        let res: Vec<String> = d
            .results
            .iter()
            .map(|&v| format!("{:?}", ctx.value_type(v)))
            .collect();
        println!("WIN {name:24} {loc:60} in[{ops_in:?}] -> {res:?}");
    }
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
    zeolite::vpux::backend::lower_vpu2_vpuip::OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap();
    zeolite::vpux::backend::lower_vpu2_vpuip::AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    let entries = zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx(
        &zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions::default(),
    );
    for mut e in entries {
        if e.name() == "VPUIP.WrapIntoAsyncRegions" {
            break;
        }
        let _ = e.run(&mut ctx, &pc);
    }
    ctx
}

/// The scatter_k updates reshape at the post-c2V canonicalizer — the
/// ConvertToShapeCast candidate inspection (attrs + types).
#[test]
fn gqa15_scatter_updates_at_c2v_canon() {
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
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    for o in ctx.walk_block(body) {
        let d = ctx.op(o);
        let loc = d.loc.clone().unwrap_or_default();
        if loc.contains("scatter_k") || loc.contains("scatter_v") {
            let name = format!("{}.{}", d.name.dialect, d.name.op);
            let attrs: Vec<String> = d.attrs.iter().map(|(k, v)| format!("{k}={v:?}")).collect();
            let in_ty = d
                .operands
                .first()
                .map(|&v| format!("{:?}", ctx.value_type(v)))
                .unwrap_or_default();
            let out_ty = d
                .results
                .first()
                .map(|&v| format!("{:?}", ctx.value_type(v)))
                .unwrap_or_default();
            println!("SCAT {name:22} {loc:64} {attrs:?} in={in_ty} out={out_ty}");
        }
    }
}
