//! gqa10 probe — our async.execute region graph at the
//! ConvertAsyncOpsToTasks entry, vs the reference's
//! (refdump/zattn-gqa-rot.BEFORE.ir at the same filter).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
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

fn emit_before(stop_at: &str) -> zeolite::vpux::ir::IrContext {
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
    let entries = zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx(
        &zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions::default(),
    );
    for mut e in entries {
        if e.name() == stop_at {
            return ctx;
        }
        let _ = e.run(&mut ctx, &pc);
    }
    panic!("{stop_at} not found");
}

/// Our async.execute region dependency graph: per region, the inner
/// op + the token deps (by dep-region inner op), comparable with the
/// reference's async.execute [...] lists.
#[test]
fn gqa10_async_region_graph() {
    let ctx = emit_before("VPUIP.ConvertAsyncOpsToTasks");
    let mut i = 0;
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "execute" {
            let idx = ctx
                .get_attr(o, "async-deps-index")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            // inner op = first non-view op in the region body
            let region = ctx.op(o).regions[0];
            let block = ctx.region(region).blocks[0];
            let mut inner_desc = String::new();
            let mut inner_loc = String::new();
            for &b in &ctx.block(block).ops {
                let n = ctx.op(b).name.clone();
                let loc = ctx.op(b).loc.clone().unwrap_or_default();
                if n.op != "yield" {
                    inner_desc = format!("{}.{}", n.dialect, n.op);
                    inner_loc = loc;
                    break;
                }
            }
            // token deps: the operand token values, resolved to their
            // defining exec region's inner op
            let mut deps = Vec::new();
            for &v in &ctx.op(o).operands {
                let mut d = match ctx.defining_op(v) {
                    Some(d) => d,
                    None => continue,
                };
                // the token may come via async.await or views; walk to
                // the async.execute
                for _ in 0..4 {
                    let n = ctx.op(d).name.clone();
                    if n.dialect == "async" && n.op == "execute" {
                        break;
                    }
                    match ctx.op(d).operands.first().copied() {
                        Some(v0) => match ctx.defining_op(v0) {
                            Some(dd) => d = dd,
                            None => break,
                        },
                        None => break,
                    }
                }
                let dn = ctx.op(d).name.clone();
                if dn.dialect == "async" && dn.op == "execute" {
                    let dregion = ctx.op(d).regions[0];
                    let dblock = ctx.region(dregion).blocks[0];
                    let mut ddesc = "?".to_string();
                    for &b in &ctx.block(dblock).ops {
                        let n = ctx.op(b).name.clone();
                        if n.op != "yield" {
                            ddesc = ctx.op(b).loc.clone().unwrap_or_default();
                            break;
                        }
                    }
                    deps.push(ddesc);
                }
            }
            println!("REG[{idx:2}] {inner_desc}.{inner_loc} deps={deps:?}");
            i += 1;
        }
    }
    println!("TOTAL {i}");
}

/// Our op order at the WrapIntoAsyncRegions entry — the pre-async
/// order that seeds the per-executor queues (the schedule-order root).
#[test]
fn gqa10_op_order_at_wrap() {
    let ctx = emit_before("VPUIP.WrapIntoAsyncRegions");
    for o in ctx.walk_block(ctx.module_block()) {
        let n = ctx.op(o).name.clone();
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        println!("OP {}.{} {loc}", n.dialect, n.op);
    }
}

/// The op order after EVERY IE-tail stage (the mechanical bisect for
/// the decomposition-order root α: diff each stage's list against the
/// reference's dump at the matching pipeline position).
#[test]
fn gqa10_op_order_per_stage() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (name, mut s) in stages() {
        s.run(&mut ctx, &pc).unwrap();
        let mut ops = Vec::new();
        for o in ctx.walk_block(ctx.module_block()) {
            let n = ctx.op(o).name.clone();
            if n.dialect == "IE" || n.dialect == "VPU" || n.dialect == "VPUIP" {
                ops.push(format!("{}.{}", n.dialect, n.op));
            }
        }
        // the compact census: op-type counts + the first 12 locs
        let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
        for o in ctx.walk_block(ctx.module_block()) {
            let n = ctx.op(o).name.clone();
            if n.dialect == "IE" || n.dialect == "VPU" || n.dialect == "VPUIP" {
                *counts.entry(format!("{}.{}", n.dialect, n.op)).or_default() += 1;
            }
        }
        println!("STAGE {name}: {counts:?}");
    }
}
