//! gqa7 session harness — the FINAL closing session for gqa-rot.
//! Probes live here; the byte gate lands in tests/vpux_gate_check.rs
//! (`the_gqa_full_blob_diff`) once the remaining owners close.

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
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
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

fn emit_gqa_blob() -> Vec<u8> {
    let (ctx, module2) = emit_gqa_ctx();
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[0; 5]; 5],
        activity_factor: 0.0,
    };
    zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf).unwrap()
}

/// Extract a named section's payload from an ELF blob.
fn section_of(blob: &[u8], name: &str) -> Option<Vec<u8>> {
    let e = zeolite::elf::ElfFile::parse(blob).ok()?;
    e.find(name).map(|s| s.data.clone())
}

/// Byte-compare shave.params chunk-by-chunk against the golden.
#[test]
fn gqa7_params_probe() {
    let blob = emit_gqa_blob();
    std::fs::write("/tmp/opencode/gqa7.blob", &blob).unwrap();
    let golden = std::fs::read(corpus_dir().join("zattn-gqa-rot.blob")).unwrap();
    let ours = section_of(&blob, "shave.params").unwrap();
    let gold = section_of(&golden, "shave.params").unwrap();
    println!("ours {} gold {}", ours.len(), gold.len());
    // side-by-side hex in 16-B rows, aligned at 0x40 boundaries
    let n = ours.len().max(gold.len());
    let mut row = 0;
    let mut i = 0;
    while i < n {
        if i % 16 == 0 {
            println!("\n-- {:#06x} --", i);
            row += 1;
            let _ = row;
        }
        let a = ours.get(i..i + 16).map(|s| s.to_vec()).unwrap_or_default();
        let b = gold.get(i..i + 16).map(|s| s.to_vec()).unwrap_or_default();
        if a == b {
            println!("  {:04x}  == {:02x?}", i, a);
        } else {
            println!("  {:04x}  A={:02x?}\n         B={:02x?}", i, a, b);
        }
        i += 16;
    }
}
