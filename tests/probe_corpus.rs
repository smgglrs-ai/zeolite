//! probe: dump corpus IR op shapes post-import (throwaway, not committed)
use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId};

fn corpus_dir() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

fn import_to_substrate(name: &str) -> Option<IrContext> {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).ok()?;
    let model = read_model(&xml, &bin).expect("read_model");
    let m = import_network(&model, &ImportNetworkConfig::default())
        .unwrap_or_else(|e| panic!("{name}: import failed: {e}"));
    Some(m.to_substrate())
}

#[test]
fn dump_corpus_shapes() {
    for name in [
        "zattn-m4",
        "zattn-rope",
        "zattn-gqa-rot",
        "zdec2",
        "mnist-12",
    ] {
        let Some(ctx) = import_to_substrate(name) else {
            eprintln!("{name}: absent");
            continue;
        };
        eprintln!("=== {name} ===");
        let body = ctx
            .get_ops_by_name(ctx.module_block(), "func", "func")
            .into_iter()
            .flat_map(|f| ctx.op(f).regions.clone())
            .flat_map(|r| ctx.region(r).blocks.clone())
            .next()
            .unwrap();
        for op in ctx.walk_block(body) {
            let od = ctx.op(op);
            let ops: Vec<String> = od
                .operands
                .iter()
                .map(|&v| format!("{:?}", ctx.value(v).ty.shape.raw()))
                .collect();
            let res: Vec<String> = od
                .results
                .iter()
                .map(|&v| format!("{:?}", ctx.value(v).ty.shape.raw()))
                .collect();
            let attrs: Vec<String> = od
                .attrs
                .iter()
                .map(|(k, v)| format!("{k}={:?}", v))
                .collect();
            eprintln!(
                "  {} loc={:?} ops=[{}] res=[{}] attrs=[{}]",
                od.name,
                od.loc,
                ops.join(","),
                res.join(","),
                attrs.join(",")
            );
        }
        let _ = OpId(0);
    }
}
