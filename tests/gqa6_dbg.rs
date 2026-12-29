//! gqa6 harness — the zdec7 CASCADE on gqa-rot: re-emit gqa's
//! blob under the merged master (ConvertToDMA now on it — the 2
//! MemPermute SW kernels should convert to PermuteDMA like zdec2's)
//! and measure the kernel-set delta close. The emitted blob is written
//! to /tmp/opencode/gqa6.blob for `zeolite vpux-diff` against the
//! golden. NOT a byte gate yet — the deliverable is the cascade
//! measurement + the remaining-owner walk.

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

/// Re-emit gqa-rot's blob under the ConvertToDMA-carrying master, dump
/// the SW/DMA task inventory, and diff against the golden in-process.
#[test]
fn gqa6_dbg_emit_blob() {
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
    // the task inventory on the FINAL ctx (SW kernels + the PermuteDMA
    // forms ConvertToDMA should have produced from the 2 MemPermutes)
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
            let inner_name = format!("{}.{}", inner.dialect, inner.op);
            if inner.op == "SW.Kernel" {
                let kf = ctx
                    .get_attr(ctx.block(body).ops[0], "kernel_function")
                    .and_then(|a| a.as_str())
                    .unwrap_or("?")
                    .to_string();
                let entry =
                    zeolite::vpux::shave_codegen::shave_resources::kernel_entry_of_task(&ctx, o)
                        .unwrap_or_else(|| "?".into());
                // the task's operand shapes (the golden-vs-ours
                // boundary-form discriminator: run-tiling would carry
                // half shapes; separate ops carry full, distinct sets)
                let d2 = ctx.op(ctx.block(body).ops[0]);
                let shapes: Vec<String> = d2
                    .operands
                    .iter()
                    .map(|&v| {
                        let t = ctx.value(v).ty.clone();
                        format!(
                            "{:?}@{:?}:{:?}",
                            t.shape.raw(),
                            t.order.inverted_code(),
                            t.elem_type
                        )
                    })
                    .collect();
                println!("SWTASK {kf} entry={entry} shapes={shapes:?}");
            } else {
                println!("TASK {inner_name}");
            }
        }
    }
    let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[0; 5]; 5],
        activity_factor: 0.0,
    };
    let blob = zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf).unwrap();
    let out = PathBuf::from("/tmp/opencode/gqa6.blob");
    std::fs::write(&out, &blob).unwrap();
    println!("gqa6 blob: {} bytes -> {}", blob.len(), out.display());
    let golden = std::fs::read(corpus_dir().join("zattn-gqa-rot.blob")).unwrap();
    println!("golden:   {} bytes", golden.len());
    let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
    println!("{}", zeolite::vpux::diff::render_report(&report));
}

/// Debug: the per-task params chunk offsets/lengths.
#[test]
fn gqa6_chunk_probe() {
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
    let shv: Vec<_> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&t| {
            ctx.op(t).name.dialect == "VPURT" && ctx.op(t).name.op == "Task" && {
                let b = ctx.exec_body_block(t);
                let i = ctx.op(ctx.block(b).ops[0]).name.clone();
                i.dialect == "VPUIP" && i.op == "SW.Kernel"
            }
        })
        .collect();
    for (i, &t) in shv.iter().enumerate() {
        let ch = zeolite::vpux::shave_codegen::shave_params::emit_shave_params(&ctx, t);
        let inner = {
            let b = ctx.exec_body_block(t);
            ctx.block(b).ops[0]
        };
        let kf = ctx
            .get_attr(inner, "kernel_function")
            .and_then(|a| a.as_str())
            .unwrap_or("?")
            .to_string();
        let n_ops = ctx.op(inner).operands.len();
        println!(
            "CHUNK {i:2} {kf:40} n_operands={n_ops} len={}",
            ch.data.len()
        );
    }
}
