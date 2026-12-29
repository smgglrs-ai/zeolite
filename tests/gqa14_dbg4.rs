//! gqa14 probe 4 — the m4/mnist DPUTask census (the workItem
//! regression bisect: the DpuVariant slot list).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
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

#[test]
fn gqa14_m4_dputask_census() {
    for model in ["zattn-m4", "mnist-12"] {
        let dir = corpus_dir().join("corpus");
        let xml = std::fs::read(dir.join(format!("{model}.xml"))).unwrap();
        let bin = std::fs::read(dir.join(format!("{model}.bin"))).unwrap();
        let mo = read_model(&xml, &bin).unwrap();
        let module = import_network(&mo, None, &ImportNetworkConfig::default()).unwrap();
        let mut ctx = module.to_substrate();
        let pc = PassContext::default();
        for (_n, mut s) in gqa_stages::stages() {
            let _ = s.run(&mut ctx, &pc);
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
        let mut nce = 0;
        let mut dp = 0;
        for o in ctx.walk_block(ctx.module_block()) {
            let d = ctx.op(o);
            if d.name.dialect == "VPURT" && d.name.op == "Task" {
                let body = ctx.exec_body_block(o);
                let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
                if inner.dialect == "VPUIP" && inner.op == "NCEClusterTask" {
                    nce += 1;
                    let task_op = ctx.block(body).ops[0];
                    for &r in &ctx.op(task_op).regions {
                        for &b in &ctx.region(r).blocks.clone() {
                            for &sub in &ctx.block(b).ops.clone() {
                                let sd = ctx.op(sub);
                                if sd.name.dialect == "VPUIP" && sd.name.op == "DPUTask" {
                                    dp += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        println!("CENSUS {model}: nce={nce} dputask={dp}");
    }
}
