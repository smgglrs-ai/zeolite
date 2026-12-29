//! gqa18 probe — THE LOC-READER BISECT BAND (LFM round 25, item 1).
//!
//! The round-24 verdict: stamping origOp.getLoc() on the
//! ConvertMemPermuteToMaxPool/WithPermuteCast products moves the gqa
//! corpus blob (the shave.params/task.shave.invocation/barrier/task
//! cascade — an ORDER signature, not a string leak). This probe walks
//! the gate's own chain and, after EVERY boundary (each stage-list
//! member, ConvertLayers2VU + canon, each 40xx VPU band member, the
//! bufferize trio, each tail member), appends
//! `===== AFTER <boundary> =====` + the recursive `name<TAB>loc`
//! walk of the net func to $ZEOLITE_GQA_BAND_DUMP.
//!
//! Run stamps-ON and stamps-OFF; the FIRST section whose op-name
//! SEQUENCE diverges (the loc column ignored) brackets the loc-reader
//! — the pass that keys order/content on loc text. Env unset: no-op.

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::{
    build_vpuip_default_hw_pipeline_40xx, Arch40xxDefaultHwOptions,
};
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{BlockId, IrContext};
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

/// The recursive `name<TAB>loc` walk (the ir_dump_block traversal's
/// one-line-per-op reduction: op head only, regions recursed).
fn dump_walk(ctx: &IrContext, block: BlockId, depth: usize, out: &mut String) {
    let pad = "  ".repeat(depth);
    for &op in &ctx.block(block).ops {
        let od = ctx.op(op);
        out.push_str(&format!(
            "{pad}{}\t{}\n",
            od.name,
            od.loc.clone().unwrap_or_default()
        ));
        for &r in &od.regions {
            for &b in &ctx.region(r).blocks {
                dump_walk(ctx, b, depth + 1, out);
            }
        }
    }
}

/// The net-func block (the net_func_block_for_dump rule: the func block
/// with the most execs, else the largest func block).
fn net_func_block(ctx: &IrContext) -> Option<BlockId> {
    let mut best: Option<((usize, usize), BlockId)> = None;
    for f in ctx.get_ops_by_name(ctx.module_block(), "func", "func") {
        let region = ctx.op(f).regions[0];
        for &b in &ctx.region(region).blocks {
            let ops = &ctx.block(b).ops;
            let execs = ops
                .iter()
                .filter(|&&o| ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "execute")
                .count();
            let score = (execs, ops.len());
            if best.as_ref().map_or(true, |(s, _)| score > *s) {
                best = Some((score, b));
            }
        }
    }
    best.map(|(_, b)| b)
}

fn dump_boundary(ctx: &IrContext, sink: &mut String, name: &str) {
    sink.push_str(&format!("===== AFTER {name} =====\n"));
    if let Some(fb) = net_func_block(ctx) {
        dump_walk(ctx, fb, 0, sink);
    }
}

#[test]
fn gqa18_loc_band_dump() {
    let Ok(path) = std::env::var("ZEOLITE_GQA_BAND_DUMP") else {
        return;
    };
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut sink = String::new();

    dump_boundary(&ctx, &mut sink, "import");
    for (n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
        dump_boundary(&ctx, &mut sink, n);
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    dump_boundary(&ctx, &mut sink, "ConvertLayers2VU");
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    dump_boundary(&ctx, &mut sink, "canon-lower-ie2vu");
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let name = e.name().to_string();
        let _ = e.run(&mut ctx, &pc);
        dump_boundary(&ctx, &mut sink, &name);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    dump_boundary(&ctx, &mut sink, "OneShotBufferizeVPU2VPUIP");
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    dump_boundary(&ctx, &mut sink, "AddBuffersForNetResults");
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    dump_boundary(&ctx, &mut sink, "canon-post-bufferize");
    // the tail: run ONLY the translated Pass entries (the
    // run_default_hw_tail_with_options semantics — Emitter/Gap entries
    // are recorded, not run)
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        let name = entry.name().to_string();
        if let zeolite::vpux::backend::BackendEntry::Pass(mut e) = entry {
            e.run(&mut ctx, &pc)
                .unwrap_or_else(|err| panic!("tail member {name} failed: {}", err.message));
            dump_boundary(&ctx, &mut sink, &format!("tail:{name}"));
        }
    }
    std::fs::write(&path, sink).expect("write the gqa band dump");
    println!("gqa18: band dump written to {path}");
}
