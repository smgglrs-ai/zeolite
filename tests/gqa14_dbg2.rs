//! gqa14 probe 2 — the NCEClusterTask DPUTask workload census (the
//! dpu.variant 1344-vs-1568 owner: the reference splits
//! ScaledDotProductAttention_562_204 into TWO DPUTasks).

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
fn gqa14_dputask_census() {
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
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    run_default_hw_tail(&mut ctx, &pc);
    let mut total = 0;
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o);
        if d.name.dialect == "VPURT" && d.name.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
            if inner.dialect == "VPUIP" && inner.op == "NCEClusterTask" {
                let task_op = ctx.block(body).ops[0];
                let loc = ctx.op(task_op).loc.clone().unwrap_or_default();
                // the DPUTask children inside the task's variants region
                let mut dps = Vec::new();
                for b in ctx.op(task_op).regions.iter() {
                    for &blk in &ctx.region(*b).blocks.clone() {
                        for &sub in &ctx.block(blk).ops.clone() {
                            let sd = ctx.op(sub);
                            if sd.name.dialect == "VPUIP" && sd.name.op == "DPUTask" {
                                let f = |k: &str| {
                                    format!(
                                        "{:?}",
                                        ctx.get_attr(sub, k)
                                            .and_then(|a| a.as_int_array())
                                            .map(|a| a.to_vec())
                                    )
                                };
                                dps.push(format!(
                                    "in[{}..{}] out[{}..{}] mpe={:?}",
                                    f("inStart"),
                                    f("inEnd"),
                                    f("outStart"),
                                    f("outEnd"),
                                    ctx.get_attr(sub, "mpe_mode")
                                        .and_then(|a| a.as_int())
                                        .unwrap_or(-1),
                                ));
                            }
                        }
                    }
                }
                total += dps.len();
                println!("NCE {loc} dp={}", dps.len());
                for dp in dps {
                    println!("    {dp}");
                }
            }
        }
    }
    println!("TOTAL DPUTASKS {total} (reference: 7)");
}
