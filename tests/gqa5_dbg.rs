//! gqa5 harness — re-emit gqa-rot's blob under the NEW scheduler
//! machinery (the stage30-mnist5 allocation rounds + task order +
//! PrefetchDataOps that landed on master) and measure the cascade: how
//! many of the gqa4 first-diff deltas moved. The emitted blob is written
//! to /tmp/opencode/gqa5.blob for `zeolite vpux-diff` against the golden.
//! NOT a byte gate yet — the deliverable is the cascade measurement.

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

/// Re-emit gqa-rot's blob under the new scheduler and write it out for
/// the vpux-diff cascade measurement.
#[test]
fn gqa5_dbg_emit_blob() {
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
    // the SW task inventory on the FINAL ctx (the kernel entries the
    // multi-kernel shave.text must cover, in serialization order)
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
            if inner.dialect == "VPUIP" && inner.op == "SW.Kernel" {
                let kf = ctx
                    .get_attr(ctx.block(body).ops[0], "kernel_function")
                    .and_then(|a| a.as_str())
                    .unwrap_or("?")
                    .to_string();
                let entry =
                    zeolite::vpux::shave_codegen::shave_resources::kernel_entry_of_task(&ctx, o)
                        .unwrap_or_else(|| "?".into());
                let run = {
                    let inner = ctx.block(body).ops[0];
                    let rb = ctx.exec_body_block(inner);
                    ctx.block(rb)
                        .ops
                        .iter()
                        .copied()
                        .find(|&r| ctx.op(r).name.op == "SwKernelRun")
                };
                let run_attrs = run
                    .and_then(|r| ctx.get_attr(r, "attrs"))
                    .map(|a| format!("{a:?}"))
                    .unwrap_or_else(|| "?".into());
                println!("SWTASK {kf} entry={entry} run_attrs={run_attrs}");
            }
        }
    }
    let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[0; 5]; 5],
        activity_factor: 0.0,
    };
    let blob = zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf).unwrap();
    let out = PathBuf::from("/tmp/opencode/gqa5.blob");
    std::fs::write(&out, &blob).unwrap();
    println!("gqa5 blob: {} bytes -> {}", blob.len(), out.display());
    let golden = std::fs::read(corpus_dir().join("zattn-gqa-rot.blob")).unwrap();
    println!("golden:   {} bytes", golden.len());
}
