//! gqa17 probes — the seven same-size residuals: the DMA OOO/census
//! (dma.0.1 desc2's ord bit), the 4-D transaction dims, the final
//! barrier graph (the missing wait edge), the variant chain grouping.

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::AddBuffersForNetResultsPass;
use zeolite::vpux::backend::lower_vpu2_vpuip::OneShotBufferizeVPU2VPUIPPass;
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::ie::func_bodies;
use zeolite::vpux::passes::{Pass, PassContext};

mod gqa_stages {
    include!("gqa_stage_list.rs");
}

fn corpus_dir() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

fn final_ctx() -> zeolite::vpux::ir::IrContext {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default().run(&mut ctx, &pc).unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    let _ = run_default_hw_tail(&mut ctx, &pc);
    ctx
}

fn is_task(ctx: &zeolite::vpux::ir::IrContext, op: zeolite::vpux::ir::OpId) -> bool {
    ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "Task"
}

/// The DMA task census: per task (FIFO order) the inner op, loc, src/dst
/// resolved addresses + byte sizes, the channel, and the list split —
/// the OOO ord-bit + scatter-4D derivation surface.
#[test]
fn gqa17_dma_census() {
    let ctx = final_ctx();
    let pc = PassContext::default();
    let _ = pc;
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    let mut i = 0usize;
    for o in ctx.block(body).ops.clone() {
        if !is_task(&ctx, o) {
            continue;
        }
        let inner = {
            let b = ctx.exec_body_block(o);
            ctx.block(b).ops[0]
        };
        let name = format!("{}.{}", ctx.op(inner).name.dialect, ctx.op(inner).name.op);
        if !name.starts_with("VPUIP.NNDMA")
            && !name.starts_with("VPUIP.PermuteDMA")
            && !name.starts_with("VPUIP.GatherDMA")
            && !name.starts_with("VPUIP.ConvertDMA")
        {
            continue;
        }
        let loc = ctx.op(inner).loc.clone().unwrap_or_default();
        let ops = ctx.op(inner).operands.clone();
        let is_gather = name == "VPUIP.GatherDMA";
        let src = ops[0];
        let dst = ops[if is_gather { 2 } else { 1 }];
        let show = |v: zeolite::vpux::ir::ValueId| -> String {
            let ty = ctx.value(v).ty.clone();
            let sz: u64 = ty.shape.raw().iter().product::<i64>().max(0) as u64
                * (ty.elem_type.bit_width() as u64 / 8).max(1);
            let def = ctx
                .defining_op(v)
                .map(|p| format!("{}.{}", ctx.op(p).name.dialect, ctx.op(p).name.op))
                .unwrap_or_else(|| "arg".into());
            format!("{def} {sz}B mem={:?}", ty.mem_kind)
        };
        println!(
            "DMA[{i:2}] {name:20} {loc:52} src={:>44} dst={:>44}",
            show(src),
            show(dst)
        );
        i += 1;
    }
}

/// The FINAL task barrier graph (post run_default_hw_tail): per task the
/// wait/update REAL ids + locs, and the ConfigureBarrier table with its
/// producer/consumer census — the missing wait-edge hunt (the golden's
/// managedBarrier[8]: pid=15, 2 producers, 4 consumers vs our 3).
#[test]
fn gqa17_final_barrier_graph() {
    let ctx = final_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    // barrier table: ConfigureBarrier walk order
    let mut bid = 0usize;
    for o in ctx.block(body).ops.clone() {
        let d = ctx.op(o);
        if d.name.dialect == "VPURT" && d.name.op == "ConfigureBarrier" {
            let pid = ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap_or(-1);
            let bar = d.results[0];
            let (mut producers, mut consumers) = (0u16, 0u16);
            for u in ctx.users(bar) {
                if is_task(&ctx, u) {
                    let seg = ctx
                        .get_attr(u, "operandSegmentSizes")
                        .and_then(|a| a.as_int_array())
                        .map(|a| a.to_vec())
                        .unwrap_or_default();
                    let nw = seg.first().copied().unwrap_or(0) as usize;
                    let ops = ctx.op(u).operands.clone();
                    if ops[..nw].contains(&bar) {
                        consumers += 1;
                    }
                    if ops[nw..].contains(&bar) {
                        producers += 1;
                    }
                }
            }
            println!("CBAR[{bid:2}] pid={pid:3} p={producers} c={consumers}");
            bid += 1;
        }
    }
    for o in ctx.block(body).ops.clone() {
        let d = ctx.op(o);
        if !(d.name.dialect == "VPURT" && d.name.op == "Task") {
            continue;
        }
        let seg = ctx
            .get_attr(o, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let nw = seg.first().copied().unwrap_or(0) as usize;
        let ops = ctx.op(o).operands.clone();
        let rid = |v: zeolite::vpux::ir::ValueId| -> i64 {
            ctx.defining_op(v)
                .and_then(|p| ctx.get_attr(p, "id").and_then(|a| a.as_int()))
                .unwrap_or(-1)
        };
        let waits: Vec<i64> = ops[..nw].iter().map(|&v| rid(v)).collect();
        let ups: Vec<i64> = ops[nw..].iter().map(|&v| rid(v)).collect();
        let inner = {
            let b = ctx.exec_body_block(o);
            ctx.block(b).ops[0]
        };
        let iname = format!("{}.{}", ctx.op(inner).name.dialect, ctx.op(inner).name.op);
        let iloc = ctx.op(inner).loc.clone().unwrap_or_default();
        println!("TASK {iname:22} {iloc:52} waits={waits:?} updates={ups:?}");
    }
}

/// The users of the pid-15 ConfigureBarrier(s) — the missing
/// consumer-count hunt (golden c=4 vs our c=3).
#[test]
fn gqa17_pid15_users() {
    let ctx = final_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    for o in ctx.block(body).ops.clone() {
        let d = ctx.op(o);
        if !(d.name.dialect == "VPURT" && d.name.op == "ConfigureBarrier") {
            continue;
        }
        let pid = ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap_or(-1);
        if pid != 15 {
            continue;
        }
        let bar = d.results[0];
        println!("== CBAR pid=15 op={o:?}");
        for u in ctx.users(bar) {
            let ud = ctx.op(u);
            let name = format!("{}.{}", ud.name.dialect, ud.name.op);
            let seg = ctx
                .get_attr(u, "operandSegmentSizes")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec());
            let inner = if name == "VPURT.Task" {
                let b = ctx.exec_body_block(u);
                let i = ctx.block(b).ops[0];
                format!(
                    " inner={}.{} {}",
                    ctx.op(i).name.dialect,
                    ctx.op(i).name.op,
                    ctx.op(i).loc.clone().unwrap_or_default()
                )
            } else {
                String::new()
            };
            println!("  user {name}{inner} n_ops={} seg={seg:?}", ud.operands.len());
        }
    }
}

/// The def chains of the channel-1 DMA inputs (the OOO ord-bit hunt:
/// the golden keeps the pad_filter DMA in-order — its CMX window
/// [0x40218900,+1024) overlaps the memperm PermuteDMA's output).
#[test]
fn gqa17_dma_src_chains() {
    let ctx = final_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    for o in ctx.block(body).ops.clone() {
        if !is_task(&ctx, o) {
            continue;
        }
        let inner = {
            let b = ctx.exec_body_block(o);
            ctx.block(b).ops[0]
        };
        let name = format!("{}.{}", ctx.op(inner).name.dialect, ctx.op(inner).name.op);
        if !name.starts_with("VPUIP.NNDMA") && !name.starts_with("VPUIP.PermuteDMA") {
            continue;
        }
        let loc = ctx.op(inner).loc.clone().unwrap_or_default();
        let src = ctx.op(inner).operands[0];
        let ty = ctx.value(src).ty.clone();
        if ty.mem_kind != zeolite::vpux::ir::types::MemoryKind::CMX_NN {
            continue;
        }
        let mut chain = vec![];
        let mut cur = src;
        for _ in 0..10 {
            match ctx.value(cur).def {
                zeolite::vpux::ir::ValueDef::OpResult { op, .. } => {
                    chain.push(format!("{}.{}", ctx.op(op).name.dialect, ctx.op(op).name.op));
                    if ctx.op(op).operands.is_empty() {
                        break;
                    }
                    cur = ctx.op(op).operands[0];
                }
                zeolite::vpux::ir::ValueDef::BlockArg { .. } => {
                    chain.push("arg".into());
                    break;
                }
            }
        }
        println!("CMXDMA {name:20} {loc:52} chain={chain:?}");
    }
}

/// The NCE task / variant census: per NCEClusterTask the loc, the DPUTask
/// count, the wlmPage attr — the variant-chain grouping hunt (ours chains
/// v2->v3 & v4->v5->v6; the golden v3->v4->v5->v6, v2 terminal).
#[test]
fn gqa17_variant_census() {
    let ctx = final_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    let mut vi = 0usize;
    for o in ctx.block(body).ops.clone() {
        let d = ctx.op(o);
        if !(d.name.dialect == "VPURT" && d.name.op == "Task") {
            continue;
        }
        let inner = {
            let b = ctx.exec_body_block(o);
            ctx.block(b).ops[0]
        };
        let id = ctx.op(inner);
        if !(id.name.dialect == "VPUIP" && id.name.op == "NCEClusterTask") {
            continue;
        }
        let loc = id.loc.clone().unwrap_or_default();
        let page = ctx
            .get_attr(o, "wlmPage")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        let ttype = ctx
            .get_attr(inner, "nce_task_type")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        let mut ndpu = 0usize;
        for &r in &id.regions {
            for &b2 in &ctx.region(r).blocks.clone() {
                for &sub in &ctx.block(b2).ops.clone() {
                    if ctx.op(sub).name.dialect == "VPUIP" && ctx.op(sub).name.op == "DPUTask" {
                        ndpu += 1;
                    }
                }
            }
        }
        println!(
            "NCE[{vi}] loc={loc:56} type={ttype} page={page} ndpu={ndpu}"
        );
        vi += 1;
    }
}
