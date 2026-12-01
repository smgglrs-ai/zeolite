//! gqa16 probes — the SDPA-output as_fc window (the scattered-V
//! maxpool-input chain: ours [PC transpose_in + ShapeCast shapecast_in +
//! PC] vs the reference's ONE PermuteCast [4,1,1,128] -> [1,128,4,1]).

use std::path::PathBuf;

use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::passes::ie::func_bodies;
use zeolite::vpux::backend::vpux_ip::ops::EXECUTOR_ATTR_NAME;
use zeolite::vpux::passes::{Pass, PassContext};

mod gqa_stages {
    include!("gqa_stage_list.rs");
}

fn corpus_dir() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

fn base_ctx() -> zeolite::vpux::ir::IrContext {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    module.to_substrate()
}

fn dump_window(ctx: &zeolite::vpux::ir::IrContext, tag: &str) {
    let body = func_bodies(ctx).into_iter().next().unwrap();
    for o in ctx.walk_block(body) {
        let d = ctx.op(o);
        let loc = d.loc.clone().unwrap_or_default();
        if !(loc.contains("scatter_v") || loc.contains("as_fc") || loc.contains("to_maxpool")) {
            continue;
        }
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        let in_tys: Vec<String> = d
            .operands
            .iter()
            .map(|&v| {
                let def = ctx
                    .defining_op(v)
                    .map(|p| ctx.op(p).loc.clone().unwrap_or_default())
                    .unwrap_or_else(|| "blockarg".into());
                format!("{def}:{:?}", ctx.value_type(v))
            })
            .collect();
        let out_tys: Vec<String> = d
            .results
            .iter()
            .map(|&v| format!("{:?}", ctx.value_type(v)))
            .collect();
        println!("{tag} {name:24} {loc:58} in{in_tys:?} -> {out_tys:?}");
    }
}

/// The V-chain (the scattered-V value's consumer chain) after EVERY
/// IE-level stage — the divergence bisect vs the refdump rungs
/// (22761 MemPermute / 22832 ConvertMemPermuteToOpPass / 23010 canon).
#[test]
fn gqa16_vchain_stage_bisect() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    let body0 = func_bodies(&ctx).into_iter().next().unwrap();
    for (n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
        let body = func_bodies(&ctx).into_iter().next().unwrap();
        // the scatter_v scatter result: walk ops, find the one whose loc is
        // attn.scatter_v.scatter_out and print its consumers' chain
        let mut lines = vec![];
        let mut chain_locs: Vec<String> = vec![];
        for o in ctx.walk_block(body) {
            let d = ctx.op(o);
            let loc = d.loc.clone().unwrap_or_default();
            let name = format!("{}.{}", d.name.dialect, d.name.op);
            let uses_scatter_v = d.operands.iter().any(|&v| {
                ctx.defining_op(v)
                    .map(|p| {
                        let dl = ctx.op(p).loc.clone().unwrap_or_default();
                        dl.contains("scatter_v.scatter_out")
                            || chain_locs.contains(&dl)
                    })
                    .unwrap_or(false)
            });
            if loc.contains("scatter_v") || uses_scatter_v {
                let in_locs: Vec<String> = d
                    .operands
                    .iter()
                    .map(|&v| {
                        ctx.defining_op(v)
                            .map(|p| ctx.op(p).loc.clone().unwrap_or_default())
                            .unwrap_or_else(|| "blockarg".into())
                    })
                    .collect();
                let oty = d
                    .results
                    .first()
                    .map(|&v| format!("{:?}", ctx.value_type(v)))
                    .unwrap_or_default();
                lines.push(format!(
                    "CHAIN {name:22} {loc:56} in{in_locs:?} -> {oty}"
                ));
                chain_locs.push(loc.clone());
            }
        }
        println!("== after {n}");
        for l in lines {
            println!("   {l}");
        }
        let _ = body0;
    }
}

/// The final task barrier graph — waits/updates barrier INDICES per
/// task (the managedBarrier consumer-count diff hunt).
#[test]
fn gqa16_final_task_barrier_graph() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    zeolite::vpux::backend::lower_vpu2_vpuip::OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap();
    zeolite::vpux::backend::lower_vpu2_vpuip::AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    let _ = zeolite::vpux::backend::npu40xx::run_default_hw_tail(&mut ctx, &pc);
    // barrier ids: order of the barrier ops in the module
    let mut barrier_idx = std::collections::HashMap::new();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o);
        if (d.name.dialect == "VPURT" && d.name.op == "DeclareVirtualBarrier")
            || (d.name.dialect == "VPUMI40XX" && d.name.op == "ConfigureBarrier")
        {
            let id = barrier_idx.len();
            let loc = d.loc.clone().unwrap_or_default();
            barrier_idx.insert(o, id);
            println!("BARRIER[{id:2}] {loc}");
        }
    }
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o);
        if d.name.dialect == "VPURT" && d.name.op == "Task" {
            let waits: Vec<usize> = d
                .operands
                .iter()
                .filter_map(|&v| {
                    ctx.defining_op(v)
                        .and_then(|p| barrier_idx.get(&p).copied())
                })
                .collect();
            let b = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(b).ops[0]);
            let iname = format!("{}.{}", inner.name.dialect, inner.name.op);
            let iloc = inner.loc.clone().unwrap_or_default();
            println!("TASKW {iname:22} {iloc:56} waits={waits:?}");
        }
    }
}

/// The async-region executor + cycleCost at the FeasibleAllocation
/// entry (the refdump 52459 rung) — the scheduler-input comparison.
#[test]
fn gqa16_region_costs_at_feasible_alloc() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    zeolite::vpux::backend::lower_vpu2_vpuip::OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap();
    zeolite::vpux::backend::lower_vpu2_vpuip::AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    let entries = zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx(
        &zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions::default(),
    );
    for mut e in entries {
        if e.name() == "VPUIP.FeasibleAllocation" {
            break;
        }
        let _ = e.run(&mut ctx, &pc);
    }
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    for o in ctx.walk_block(body) {
        let d = ctx.op(o);
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        if name != "async.execute" {
            continue;
        }
        let executor = d
            .attrs
            .iter()
            .find(|(k, _)| k.as_str() == EXECUTOR_ATTR_NAME)
            .map(|(_, v)| format!("{v:?}"))
            .unwrap_or_else(|| "?".into());
        let cost = d
            .attrs
            .iter()
            .find(|(k, _)| k.as_str() == "cycleCost")
            .map(|(_, v)| format!("{v:?}"))
            .unwrap_or_else(|| "NONE".into());
        // the region identity: the async.yield operand's defining-op loc
        let blk = ctx.exec_body_block(o);
        let ops = ctx.block(blk).ops.clone();
        let last = *ops.last().unwrap();
        let yield_loc = ctx
            .op(last)
            .operands
            .first()
            .and_then(|&v| ctx.defining_op(v))
            .map(|p| ctx.op(p).loc.clone().unwrap_or_default())
            .unwrap_or_default();
        let yield_kind = ctx
            .op(last)
            .operands
            .first()
            .and_then(|&v| ctx.defining_op(v))
            .map(|p| ctx.op(p).name.op.clone())
            .unwrap_or_default();
        let all_keys: Vec<String> = d.attrs.iter().map(|(k, _)| k.clone()).collect();
        println!("COST loc={:?} {executor:10} {cost:6} yield={yield_kind}@{yield_loc} keys={all_keys:?}", d.loc);
    }
}

/// The async-region task order at the ConvertAsyncOpsToTasks entry
/// (the refdump 56809 rung) — the DMA-order cascade bisect.
#[test]
fn gqa16_async_region_order() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    zeolite::vpux::backend::lower_vpu2_vpuip::OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap();
    zeolite::vpux::backend::lower_vpu2_vpuip::AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    let entries = zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx(
        &zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions::default(),
    );
    for mut e in entries {
        if e.name() == "VPUIP.ConvertAsyncOpsToTasks" {
            break;
        }
        let _ = e.run(&mut ctx, &pc);
    }
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    for o in ctx.walk_block(body) {
        let d = ctx.op(o);
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        if name != "async.execute" {
            continue;
        }
        // the region's first op + its operands' shapes
        // the region's inner op list (name + first-operand def) — the
        // refdump 56809 comparison form
        let blk = ctx.exec_body_block(o);
        let mut parts = Vec::new();
        for &io in &ctx.block(blk).ops {
            let iod = ctx.op(io);
            let iname = format!("{}.{}", iod.name.dialect, iod.name.op);
            let op0 = iod
                .operands
                .first()
                .map(|&v| {
                    ctx.defining_op(v)
                        .map(|p| {
                            let dl = ctx.op(p).loc.clone().unwrap_or_default();
                            let dn = ctx.op(p).name.op.clone();
                            format!("{dn}@{dl}")
                        })
                        .unwrap_or_else(|| "arg".into())
                })
                .unwrap_or_default();
            parts.push(format!("{iname}<{op0}>"));
        }
        println!("AREGION {}", parts.join(" | "));
    }
}

/// The window at the post-c2V canonicalizer state (the refdump 26020 rung).
#[test]
fn gqa16_window_post_c2v() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    dump_window(&ctx, "C2V");
}

/// The window at the VPU-dialect pipeline exit (the state entering
/// OneShotBufferizeVPU2VPUIP — the refdump 35809 rung).
#[test]
fn gqa16_window_vpu_exit() {
    let mut ctx = base_ctx();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    zeolite::vpux::passes::canonicalizer::CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    dump_window(&ctx, "VPUX");
}
