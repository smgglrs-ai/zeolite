//! gqa4 session debug harness — the AssignPhysicalBarriers simulation
//! block diagnosis: dumps OUR gqa-rot IR entering the pass (the same
//! position as the reference's
//! ~/.cache/zeolite/refdump/zattn-gqa-rot.BEFORE.ir dump — 31
//! barriers / 4 pages / 59 tasks) so the task/barrier/page graph can
//! be diffed member-by-member against the reference's own graph. NOT
//! a gate: the deliverable is the dumped IR.

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
use zeolite::vpux::backend::npu40xx::tail::classify_member;
use zeolite::vpux::backend::npu40xx::FireClass;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId};
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::{Pass, PassContext};

fn corpus_dir() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

/// gqa3_dbg.rs's stage list (the single source of the gqa-rot IE
/// composition) — re-imported here so this file stays standalone.
mod gqa_stages {
    include!("gqa_stage_list.rs");
}
pub use gqa_stages::stages;

fn dump_ir(ctx: &IrContext) -> String {
    let mut out = String::new();
    for op in ctx.walk_block(ctx.module_block()) {
        dump_op(ctx, op, 0, &mut out);
    }
    out
}

fn dump_op(ctx: &IrContext, op: OpId, depth: usize, out: &mut String) {
    let pad = "  ".repeat(depth);
    let d = ctx.op(op);
    let name = format!("{}.{}", d.name.dialect, d.name.op);
    let mut line = format!("{pad}{name}");
    if name == "VPURT.Task" {
        let seg = ctx
            .get_attr(op, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0, d.operands.len() as i64]);
        let waits: Vec<String> = d.operands[..seg[0] as usize]
            .iter()
            .map(|&v| barrier_name(ctx, v))
            .collect();
        let posts: Vec<String> = d.operands[seg[0] as usize..seg[0] as usize + seg[1] as usize]
            .iter()
            .map(|&v| barrier_name(ctx, v))
            .collect();
        line.push_str(&format!(
            " waits=[{}] updates=[{}]",
            waits.join(","),
            posts.join(",")
        ));
        let body = ctx.exec_body_block(op);
        let inner = ctx.block(body).ops[0];
        let iname = format!("{}.{}", ctx.op(inner).name.dialect, ctx.op(inner).name.op);
        line.push_str(&format!(" inner={iname}"));
    } else if name == "VPURT.DeclareVirtualBarrier" {
        let page = ctx
            .get_attr(op, "wlmPage")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        let start = ctx.get_attr(op, "isStartBarrier").is_some();
        line.push_str(&format!(" wlmPage={page} isStartBarrier={start}"));
    }
    out.push_str(&line);
    out.push('\n');
    for r in &d.regions {
        for b in &ctx.region(*r).blocks {
            for inner in &ctx.block(*b).ops {
                dump_op(ctx, *inner, depth + 1, out);
            }
        }
    }
}

fn barrier_name(ctx: &IrContext, v: zeolite::vpux::ir::ValueId) -> String {
    match ctx.value(v).def {
        zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
            let page = ctx
                .get_attr(op, "wlmPage")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            format!("%{}(p{page})", ctx.op(op).loc.clone().unwrap_or_default())
        }
        _ => "?".to_string(),
    }
}

/// Emit the machine-readable simulation graph (the exact shapes
/// BarrierSimulator parses): barrier VIDs in walk order with pages,
/// tasks in walk order with wait/update VID lists + executor class +
/// DMA queue encoding — the offline replay input.
fn dump_sim_graph(ctx: &IrContext, path: &str) {
    use zeolite::vpux::core::barrier_info::get_dma_queue_id_encoding;
    use zeolite::vpux::core::barrier_info::DmaChannelType;
    let body = {
        // the main func block (the first func.func with a body holding
        // VPURT ops)
        let mut found = None;
        for op in ctx.walk_block(ctx.module_block()) {
            if ctx.op(op).name.op == "func" {
                for r in &ctx.op(op).regions {
                    for b in &ctx.region(*r).blocks {
                        if ctx.block(*b).ops.iter().any(|o| {
                            ctx.op(*o).name.dialect == "VPURT" && ctx.op(*o).name.op == "Task"
                        }) {
                            found = Some(*b);
                        }
                    }
                }
            }
        }
        found.expect("main func")
    };
    let mut out = String::new();
    let mut barrier_ops: Vec<OpId> = Vec::new();
    let mut pages: Vec<i64> = Vec::new();
    for op in ctx.walk_block(body) {
        let d = &ctx.op(op).name;
        if d.dialect == "VPURT" && d.op == "DeclareVirtualBarrier" {
            barrier_ops.push(op);
            pages.push(
                ctx.get_attr(op, "wlmPage")
                    .and_then(|a| a.as_int())
                    .unwrap_or(-1),
            );
        }
    }
    for (i, (&op, &p)) in barrier_ops.iter().zip(pages.iter()).enumerate() {
        let loc = ctx.op(op).loc.clone().unwrap_or_default();
        out.push_str(&format!("B {i} p{p} {loc}\n"));
    }
    let vid = |ctx: &IrContext, v: zeolite::vpux::ir::ValueId| -> i64 {
        match ctx.value(v).def {
            zeolite::vpux::ir::ValueDef::OpResult { op, .. } => barrier_ops
                .iter()
                .position(|&o| o == op)
                .expect("barrier not in walk")
                as i64,
            _ => -1,
        }
    };
    for op in ctx.walk_block(body) {
        let d = ctx.op(op).name.clone();
        if d.dialect != "VPURT" || d.op != "Task" {
            continue;
        }
        let seg = ctx
            .get_attr(op, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0, ctx.op(op).operands.len() as i64]);
        let operands = ctx.op(op).operands.clone();
        let waits: Vec<i64> = operands[..seg[0] as usize]
            .iter()
            .map(|&v| vid(ctx, v))
            .collect();
        let updates: Vec<i64> = operands[seg[0] as usize..seg[0] as usize + seg[1] as usize]
            .iter()
            .map(|&v| vid(ctx, v))
            .collect();
        let inner = {
            let b = ctx.exec_body_block(op);
            ctx.block(b).ops[0]
        };
        let iname = ctx.op(inner).name.op.clone();
        let extra = if iname == "NCEClusterTask" {
            format!(
                " t{}",
                ctx.get_attr(inner, "nce_task_type")
                    .and_then(|a| a.as_int())
                    .unwrap_or(-1)
            )
        } else {
            String::new()
        };
        let (class, q) = match iname.as_str() {
            "NCEClusterTask" => ("DPU".to_string(), String::new()),
            "SW.Kernel" => ("ACT".to_string(), String::new()),
            _ => {
                let port = ctx
                    .get_attr(inner, "port")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0);
                let channel = match ctx.get_attr(inner, "channel") {
                    Some(zeolite::vpux::ir::Attribute::Str(s)) if s == "CMX" => DmaChannelType::CMX,
                    _ => DmaChannelType::DDR,
                };
                (
                    "DMA".to_string(),
                    format!(" q{}", get_dma_queue_id_encoding(port, channel)),
                )
            }
        };
        out.push_str(&format!(
            "T {class}{q}{extra} waits={:?} updates={:?}\n",
            waits, updates
        ));
    }
    std::fs::write(path, out).unwrap();
}

/// Run the full chain to the AssignPhysicalBarriers entry and dump
/// the IR there — the diagnosis evidence (diff against the reference's
/// BEFORE dump).
#[test]
fn gqa4_dbg_dump_assign_physical_barriers_entry() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (n, mut s) in stages() {
        s.run(&mut ctx, &pc)
            .unwrap_or_else(|e| panic!("IE stage {n}: {e:?}"));
    }
    ConvertLayers2VPUPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("ConvertLayers2VPU: {e:?}"));
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("OneShotBufferize: {e:?}"));
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("AddBuffers: {e:?}"));
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    let out_dir = "/tmp/opencode/gqa4-dumps";
    std::fs::create_dir_all(out_dir).unwrap();
    let mut reached = false;
    for entry in build_vpuip_default_hw_pipeline_40xx(&Default::default()) {
        let name = entry.name();
        if name == "VPURT.WlmSplitGraphToPages" || name == "VPURT.AssignPhysicalBarriers" {
            let tag = if name == "VPURT.WlmSplitGraphToPages" {
                "split"
            } else {
                "apb"
            };
            std::fs::write(format!("{out_dir}/ours-{tag}-entry.ir"), dump_ir(&ctx)).unwrap();
            dump_sim_graph(&ctx, &format!("{out_dir}/ours-{tag}-graph.txt"));
            println!("dumped the {name} entry IR");
            if tag == "apb" {
                reached = true;
                break;
            }
        }
        let mut e = entry;
        match e.run(&mut ctx, &pc) {
            Ok(()) => {}
            Err(err) => {
                let cls = classify_member(&ctx, name);
                println!(
                    "member {name} failed (classified {cls:?}): {} — {}",
                    err.pass, err.message
                );
            }
        }
    }
    assert!(reached, "never reached AssignPhysicalBarriers");
}
