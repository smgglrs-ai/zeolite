//! gqa11 probe — the decomposition-order root α bisect: our full op
//! list (loc + op + result type) at the stage-00 exit, diffable
//! 1:1 against the reference's raw-import dump
//! (refdump/gqa-rawimport-BEFORE.ir — the IR entering
//! ConvertVariadicSplitToStridedSlice, i.e. the importer's walk of
//! ov::Model::get_ordered_ops()).

use std::path::PathBuf;

use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;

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

/// The op list (in IR order) after the first `n` stages of the gqa
/// stage list — the mechanical diff form for the reference dumps.
fn stage_dump(n: usize) -> zeolite::vpux::ir::IrContext {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = zeolite::vpux::passes::PassContext::default();
    for (_n, mut s) in gqa_stages::stages().into_iter().take(n) {
        s.run(&mut ctx, &pc).unwrap();
    }
    ctx
}

/// Our full op list after stage 00 (the decomposition) — the α diff
/// against refdump/gqa-rawimport-BEFORE.ir.
#[test]
fn gqa11_stage00_ops() {
    let ctx = stage_dump(1);
    for o in ctx.walk_block(ctx.module_block()) {
        let n = ctx.op(o).name.clone();
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        let tys: Vec<String> = ctx
            .op(o)
            .results
            .iter()
            .map(|&v| format!("{:?}", ctx.value(v).ty.shape.raw()))
            .collect();
        println!("OP {}\t{}\t{tys:?}", loc, format!("{}.{}", n.dialect, n.op));
    }
}

/// The same list after every stage (name-tagged), for the tail bisect
/// against the per-position reference dumps.
#[test]
fn gqa11_ops_per_stage() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = zeolite::vpux::passes::PassContext::default();
    for (name, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
        for o in ctx.walk_block(ctx.module_block()) {
            let n = ctx.op(o).name.clone();
            let loc = ctx.op(o).loc.clone().unwrap_or_default();
            let shapes: Vec<String> = ctx
                .op(o)
                .results
                .iter()
                .map(|&v| format!("{:?}", ctx.value(v).ty.shape.raw()))
                .collect();
            println!(
                "STAGE {name}\tOP {}\t{}\t{shapes:?}",
                loc,
                format!("{}.{}", n.dialect, n.op)
            );
        }
    }
}
