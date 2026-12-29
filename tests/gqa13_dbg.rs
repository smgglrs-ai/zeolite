//! gqa13 probe — the const-band bisect: dump the const.Declare band
//! (loc + shape) at EVERY VPUIP-tail pass boundary, to find where our
//! band order first diverges from the reference's refdump order.
//!
//! Reference bands (zattn-gqa-rot.BEFORE.ir, by dump-marker line):
//!   36070 UngroupBoundedBuffersAsFuncArgs: [EAC-out 128x1x1x4si32,
//!     EAC-in 16x1x1x4si32, Subtract_462, zero-pad 128x12x1x1, Add_557,
//!     Greater_558, Add_466, Select, Select]
//!   40743 Canonicalizer (post-ConvertExpand): the folded 1536xf16
//!     conv-weight const appears at the FRONT
//!   41594 SetMemorySpace: [qk-reorder 1x12x4x1, pv-reorder 12x128x1x1,
//!     EAC-out, EAC-in, Subtract, zero-pad, Add, Greater, Add, Sel, Sel]
//!   50848 WrapIntoAsyncRegions: same 11-const order (MoveDeclarationsToTop
//!     does not reorder).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::IrContext;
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

fn band(ctx: &IrContext) -> Vec<String> {
    let mut out = Vec::new();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o);
        if d.name.to_string() != "const.Declare" {
            continue;
        }
        let loc = d.loc.clone().unwrap_or_default();
        let ty = ctx.value(d.results[0]).ty.clone();
        out.push(format!("{loc} {:?}", ty.shape.raw()));
    }
    out
}

/// The const band at every VPUIP-tail pass boundary (before each pass).
#[test]
fn gqa13_band_bisect() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (name, mut s) in gqa_stages::stages() {
        println!("BAND @ before {name}: {:?}", band(&ctx));
        s.run(&mut ctx, &pc).unwrap();
        println!("BAND @ after  {name}: {:?}", band(&ctx));
    }
    println!("BAND @ after IE stages (pre c2v): {:?}", band(&ctx));
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    println!("BAND @ after c2v: {:?}", band(&ctx));
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let before = band(&ctx);
        let _ = e.run(&mut ctx, &pc);
        let after = band(&ctx);
        if before != after {
            println!("BAND @ vpu pass {:?} CHANGED:", e.name());
            println!("  before: {before:?}");
            println!("  after : {after:?}");
        }
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    println!("BAND @ vpip-tail ENTRY: {:?}", band(&ctx));
    let entries = build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default());
    for mut e in entries {
        println!("BAND @ before {}: {:?}", e.name(), band(&ctx));
        let _ = e.run(&mut ctx, &pc);
    }
    println!("BAND @ vpip-tail EXIT: {:?}", band(&ctx));
}

/// The full op order after the late-4D stages (the #224-#229 window) —
/// where the consts sit relative to the leading seqlens Reshape.
#[test]
fn gqa13_late4d_op_order() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (name, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
        if !matches!(
            name,
            "13-convert-shape-to-4d-late" | "13d5-swap-operations-228" | "13d6-canon-member-229"
        ) {
            continue;
        }
        let body = zeolite::vpux::passes::ie::func_bodies(&ctx)
            .into_iter()
            .next()
            .unwrap();
        println!("== after {name}:");
        for (i, o) in ctx.walk_block(body).iter().enumerate().take(16) {
            let d = ctx.op(*o);
            let name = format!("{}.{}", d.name.dialect, d.name.op);
            let loc = d.loc.clone().unwrap_or_default();
            let sh = d
                .results
                .first()
                .map(|&v| format!("{:?}", ctx.value(v).ty.shape.raw()))
                .unwrap_or_default();
            println!("  {i:2} {name:24} {loc:48} {sh}");
        }
    }
}

/// The const-band payload comparison: our consts in emission order vs
/// the golden's buffer.Constant.0 bytes (which const covers the first
/// divergence offset).
#[test]
fn gqa13_const_payload_diff() {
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
    let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[0; 5]; 5],
        activity_factor: 0.0,
    };
    let blob = zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf).unwrap();
    let golden = std::fs::read(corpus_dir().join("zattn-gqa-rot.blob")).unwrap();
    let e = zeolite::elf::ElfFile::parse(&blob).unwrap();
    let g = zeolite::elf::ElfFile::parse(&golden).unwrap();
    let ours = e.find("buffer.Constant.0.constant").unwrap().data.clone();
    let gold = g.find("buffer.Constant.0.constant").unwrap().data.clone();
    // our consts in emission order with their sizes
    let mut off = 0usize;
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name != zeolite::vpux::ir::OpName::new("const", "Declare") {
            continue;
        }
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        let ty = ctx.value(ctx.op(o).results[0]).ty.clone();
        let n = ty.shape.raw().iter().product::<i64>() * (ty.elem_type.bit_width() / 8) as i64;
        let n = n as usize;
        let om = &ours[off..(off + n).min(ours.len())];
        let gm = &gold[off..(off + n).min(gold.len())];
        let eq = om == gm;
        println!(
            "CONST @{off:5} n={n:5} {eq} {loc:60} {:?} {}",
            ty.shape.raw(),
            if eq { "" } else { "MISMATCH" }
        );
        if !eq {
            println!("   ours: {:02x?}", &om[..om.len().min(24)]);
            println!("   gold: {:02x?}", &gm[..gm.len().min(24)]);
        }
        off += n;
    }
    println!("total {off} vs {}", ours.len());
}

#[test]
fn gqa13_eac_out_diff() {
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
    let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
    let perf = zeolite::vpux::elf_out::blob::PerfInput {
        ticks: [[0; 5]; 5],
        activity_factor: 0.0,
    };
    let blob = zeolite::vpux::elf_out::blob::emit_blob(&ctx, &module2, &perf).unwrap();
    let golden = std::fs::read(corpus_dir().join("zattn-gqa-rot.blob")).unwrap();
    let e = zeolite::elf::ElfFile::parse(&blob).unwrap();
    let g = zeolite::elf::ElfFile::parse(&golden).unwrap();
    let ours = e.find("buffer.Constant.0.constant").unwrap().data.clone();
    let gold = g.find("buffer.Constant.0.constant").unwrap().data.clone();
    // locate the first differing byte and dump a window
    let mut first = None;
    for i in 0..ours.len().min(gold.len()) {
        if ours[i] != gold[i] {
            first = Some(i);
            break;
        }
    }
    let f = match first {
        Some(f) => f,
        // GQA16: the const band is now byte-identical (the costs +
        // view-offset closures) — the probe's divergence window is
        // empty, print the closure and return
        None => {
            println!("IDENTICAL — the const band matches the golden");
            return;
        }
    };
    println!("first divergence at {f} (0x{f:x})");
    println!(
        "ours: {:02x?}",
        &ours[f.saturating_sub(16)..(f + 48).min(ours.len())]
    );
    println!(
        "gold: {:02x?}",
        &gold[f.saturating_sub(16)..(f + 48).min(gold.len())]
    );
    // count differing ranges
    let mut ranges = 0;
    let mut in_range = false;
    for i in 0..ours.len().min(gold.len()) {
        let d = ours[i] != gold[i];
        if d && !in_range {
            ranges += 1;
            in_range = true;
        }
        if !d {
            in_range = false;
        }
    }
    println!("differing byte ranges: {ranges}");
    // also dump our EAC-out const bytes + the reference EAC-in for comparison
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name != zeolite::vpux::ir::OpName::new("const", "Declare") {
            continue;
        }
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        if !loc.contains("expand_act_channels") {
            continue;
        }
        let ty = ctx.value(ctx.op(o).results[0]).ty.clone();
        let bytes = zeolite::vpux::dialect::ie::const_bytes_at_type(&ctx, o).unwrap_or_default();
        println!("EACCONST {loc:60} {:?} n={}", ty.shape.raw(), bytes.len());
        let words: Vec<u32> = bytes
            .chunks(4)
            .filter(|c| c.len() == 4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        println!("  words[0..16] = {words:016x?}");
    }
}
