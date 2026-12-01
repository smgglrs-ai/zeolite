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

/// Our final task inventory vs the reference's (gqa-apb-entry.ir:
/// 26 NNDMA + 20 SW.Kernel + 6 NCE + 2 PermuteDMA + 2 GatherDMA +
/// 2 FetchDMA + 1 SyncDMA = 59 tasks).
#[test]
fn gqa7_task_inventory() {
    let (ctx, _module2) = emit_gqa_ctx();
    let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
    let mut seq: Vec<String> = Vec::new();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
            let key = format!("{}.{}", inner.dialect, inner.op);
            *counts.entry(key.clone()).or_default() += 1;
            let page = ctx
                .get_attr(o, "wlm_page")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            seq.push(format!("{key}@p{page}"));
        }
    }
    println!("COUNTS {counts:?}");
    println!("SEQ {}", seq.join(" "));
}
/// Our post-allocation DeclareBuffer slot map vs the reference's
/// (pinned from the golden-build AFTER-FeasibleAllocation IR).
#[test]
fn gqa7_alloc_slot_map() {
    let (ctx, _module2) = emit_gqa_ctx();
    let mut ours: Vec<(String, i64, String)> = Vec::new();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "DeclareBuffer" {
            let section = ctx
                .get_attr(o, "section")
                .and_then(|a| a.as_str())
                .unwrap_or("")
                .to_string();
            if !section.contains("CMX") {
                continue;
            }
            let off = ctx
                .get_attr(o, "byte_offset")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            let ty = ctx.value(ctx.op(o).results[0]).ty.clone();
            ours.push((
                format!("{:?}", ctx.op(o).loc),
                off,
                format!("{:?}", ty.shape.raw()),
            ));
        }
    }
    ours.sort_by_key(|(_, off, _)| *off);
    for (name, off, ty) in &ours {
        println!("OUR  off={off:7} {ty:24} {name}");
    }
    println!("--- reference (feasible-AFTER.ir, golden build) ---");
    let refir = std::fs::read_to_string("/tmp/opencode/gqa7/feasible-AFTER.ir").unwrap();
    for line in refir.lines() {
        if line.contains("DeclareBuffer <CMX_NN>") {
            println!("REF  {line}");
        }
    }
}

/// The per-chunk dataAddr table: ours vs the golden's, with the
/// buffer identity — the FeasibleAllocation owner's work list.
#[test]
fn gqa7_dataaddr_table() {
    let (ctx, _module2) = emit_gqa_ctx();
    let blob = emit_gqa_blob();
    let golden = std::fs::read(corpus_dir().join("zattn-gqa-rot.blob")).unwrap();
    let ours = section_of(&blob, "shave.params").unwrap();
    let gold = section_of(&golden, "shave.params").unwrap();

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
    let section = zeolite::vpux::shave_codegen::shave_params::emit_shave_params_section(&ctx, &shv);
    for (i, &t) in shv.iter().enumerate() {
        let ch_off = section.chunk_offsets[i];
        let inner_id = {
            let b = ctx.exec_body_block(t);
            ctx.block(b).ops[0]
        };
        let kf = ctx
            .get_attr(inner_id, "kernel_function")
            .and_then(|a| a.as_str())
            .unwrap_or("?")
            .to_string();
        // the tensors in task order (shave_params::kernel_tensors —
        // the SW.Kernel's operands)
        let tensors = ctx.op(inner_id).operands.clone();
        for (j, &v) in tensors.iter().enumerate() {
            let ty = ctx.value(v).ty.clone();
            let a_addr = u64::from_le_bytes(
                ours[ch_off + j * 40..ch_off + j * 40 + 8]
                    .try_into()
                    .unwrap(),
            );
            let b_addr = u64::from_le_bytes(
                gold[ch_off + j * 40..ch_off + j * 40 + 8]
                    .try_into()
                    .unwrap(),
            );
            let mark = if a_addr == b_addr { "" } else { "  <-- DIFF" };
            println!(
                "CHUNK{i:2} {kf:34} ten{j} {:?}@{:?} A={a_addr:#010x} B={b_addr:#010x}{mark}",
                ty.shape.raw(),
                ty.order.inverted_code(),
            );
        }
    }
}
