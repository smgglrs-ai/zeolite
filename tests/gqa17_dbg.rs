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

/// All tasks with their wlmPage attr — the page/chain-grouping hunt
/// (the invocation next-pointers + the DPU variant chain).
#[test]
fn gqa17_task_pages() {
    let ctx = final_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    for o in ctx.block(body).ops.clone() {
        let d = ctx.op(o);
        if !(d.name.dialect == "VPURT" && d.name.op == "Task") {
            continue;
        }
        let page = ctx
            .get_attr(o, "wlmPage")
            .and_then(|a| a.as_int())
            .unwrap_or(-1);
        let inner = {
            let b = ctx.exec_body_block(o);
            ctx.block(b).ops[0]
        };
        let iname = format!("{}.{}", ctx.op(inner).name.dialect, ctx.op(inner).name.op);
        let iloc = ctx.op(inner).loc.clone().unwrap_or_default();
        println!("PAGE {page:2} {iname:22} {iloc}");
    }
}

/// The wait-operand DUPLICATION check — a task whose wait list carries
/// the same (merged) ConfigureBarrier twice (finalizeBarriersLegal
/// ization counts per OPERAND, not per task).
#[test]
fn gqa17_duplicate_wait_operands() {
    let ctx = final_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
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
        // count duplicate barrier values in the wait segment
        let mut seen = std::collections::HashMap::new();
        for &v in &ops[..nw] {
            if let Some(p) = ctx.defining_op(v) {
                *seen.entry(p).or_insert(0) += 1;
            }
        }
        let dups: Vec<_> = seen.iter().filter(|(_, &c)| c > 1).collect();
        if !dups.is_empty() {
            let inner = {
                let b = ctx.exec_body_block(o);
                ctx.block(b).ops[0]
            };
            let iname = format!("{}.{}", ctx.op(inner).name.dialect, ctx.op(inner).name.op);
            let iloc = ctx.op(inner).loc.clone().unwrap_or_default();
            let total: usize = dups.iter().map(|(_, &c)| c).sum();
            println!("DUPWAIT {iname:22} {iloc:52} n_dup_kinds={} total_extra={}", dups.len(), total - dups.len());
        }
    }
}

/// The enqueue-legalization bisect: the vert tiles' wait sets before
/// and after OUR FindWlmEnqueueBarrierWithPages (the missing pid-15
/// wait on verttile_0 — the golden's addConsumer of page-1's first
/// barrier to the page-1 boundary tasks).
#[test]
fn gqa17_enqueue_legalization_bisect() {
    use zeolite::vpux::backend::npu40xx::pipelines::{
        build_vpuip_default_hw_pipeline_40xx, Arch40xxDefaultHwOptions,
    };
    let mut ctx = final_ctx_pre_tail();
    let pc = PassContext::default();
    let entries = build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default());
    let dump = |tag: &str, ctx: &zeolite::vpux::ir::IrContext| {
        let body = func_bodies(ctx).into_iter().next().unwrap();
        for o in ctx.block(body).ops.clone() {
            let d = ctx.op(o);
            if !(d.name.dialect == "VPURT" && d.name.op == "Task") {
                continue;
            }
            let inner = {
                let b = ctx.exec_body_block(o);
                ctx.block(b).ops[0]
            };
            let iloc = ctx.op(inner).loc.clone().unwrap_or_default();
            if !iloc.contains("vert") {
                continue;
            }
            let seg = ctx
                .get_attr(o, "operandSegmentSizes")
                .and_then(|a| a.as_int_array())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let nw = seg.first().copied().unwrap_or(0) as usize;
            let ops = ctx.op(o).operands.clone();
            let pids: Vec<i64> = ops[..nw]
                .iter()
                .map(|&v| {
                    ctx.defining_op(v)
                        .and_then(|p| ctx.get_attr(p, "id").and_then(|a| a.as_int()))
                        .unwrap_or(-1)
                })
                .collect();
            let page = ctx
                .get_attr(o, "wlmPage")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            println!("{tag} {iloc:48} page={page} waits={pids:?}");
        }
    };
    for mut e in entries {
        let name = e.name().to_string();
        if name.contains("FindWlmEnqueueBarrierWithPages") {
            dump("BEFORE", &ctx);
            // replicate the boundary computation (the pass's own model)
            {
                let mut bi = zeolite::vpux::core::barrier_info::BarrierInfo::new(
                    &mut ctx,
                    zeolite::vpux::ir::OpId(0),
                );
                bi.build_task_queue_type_map(&ctx);
                let nb = bi.get_num_of_barrier_ops();
                let b2p: Vec<usize> = (0..nb)
                    .map(|b| {
                        let op = bi.get_barrier_op_at_index(b);
                        ctx.get_attr(op, "wlmPage")
                            .and_then(|a| a.as_int())
                            .map(|p| p as usize)
                            .unwrap_or(0)
                    })
                    .collect();
                let nt = bi.get_num_of_tasks();
                let mut first_bp: Vec<usize> = vec![0; 4];
                for (b, &p) in b2p.iter().enumerate() {
                    if p > 0 && first_bp[p] == 0 {
                        first_bp[p] = b;
                    }
                }
                println!("REPL first_barrier_in_page={first_bp:?}");
                let mut m: std::collections::BTreeMap<
                    (usize, zeolite::vpux::core::barrier_info::TaskQueueType),
                    (usize, usize),
                > = Default::default();
                for t in 0..nt {
                    let tp = bi
                        .get_task_op_at_index(&ctx, t);
                    let page = ctx
                        .get_attr(tp, "wlmPage")
                        .and_then(|a| a.as_int())
                        .unwrap_or(0) as usize;
                    let q = bi.get_task_queue_type(t);
                    let q = if q.exec_kind != zeolite::vpux::core::execution_group_analysis::ExecutorKind::SHAVE_ACT {
                        q
                    } else {
                        zeolite::vpux::core::barrier_info::TaskQueueType::new(q.exec_kind, t as i64)
                    };
                    if page == 1 {
                        let inner = {
                            let b = ctx.exec_body_block(tp);
                            ctx.block(b).ops[0]
                        };
                        println!(
                            "REPLQ t={t} {}/{} q={:?} id={} q2id={}",
                            ctx.op(inner).name.dialect,
                            ctx.op(inner).name.op,
                            q.exec_kind,
                            bi.get_task_queue_type(t).id,
                            q.id
                        );
                    }
                    let w = bi.get_wait_barriers(t).clone();
                    let u = bi.get_update_barriers(t).clone();
                    if w.is_empty() && u.is_empty() {
                        continue;
                    }
                    match m.entry((page, q)) {
                        std::collections::btree_map::Entry::Vacant(v) => {
                            if u.iter().all(|&b| b2p[b] == page) {
                                continue;
                            }
                            v.insert((t, t));
                        }
                        std::collections::btree_map::Entry::Occupied(mut e2) => {
                            if t < e2.get().1 {
                                continue;
                            }
                            e2.get_mut().1 = t;
                        }
                    }
                }
                let page1: Vec<(usize, usize)> = m
                    .iter()
                    .filter(|((p, _), _)| *p == 1)
                    .map(|(_, &(f, l))| (f, l))
                    .collect();
                println!("REPL page-1 boundary (first,last) pairs: {page1:?}");
                for &(f, l) in &page1 {
                    for t in [f, l] {
                        let op = bi.get_task_op_at_index(&ctx, t);
                        let inner = {
                            let b = ctx.exec_body_block(op);
                            ctx.block(b).ops[0]
                        };
                        println!(
                            "REPL   task {t} = {}.{} {}",
                            ctx.op(inner).name.dialect,
                            ctx.op(inner).name.op,
                            ctx.op(inner).loc.clone().unwrap_or_default()
                        );
                    }
                }
            }
            e.run(&mut ctx, &pc).unwrap();
            dump("AFTER ", &ctx);
            break;
        }
        let _ = e.run(&mut ctx, &pc);
    }
}

fn final_ctx_pre_tail() -> zeolite::vpux::ir::IrContext {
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
    ctx
}

/// The per-ConfigureBarrier consumer census WITH the DPUInvariant
/// multi-hit rule (getBarrierHitsCount: the invariant hits each waited
/// barrier once per associated DPUVariant — ops_interfaces.td:50-56).
#[test]
fn gqa17_barrier_census_hits() {
    let ctx = final_ctx();
    let body = func_bodies(&ctx).into_iter().next().unwrap();
    // per task: the (wait, update) segments with the emitter's default
    let seg_of = |t: zeolite::vpux::ir::OpId| -> (usize, usize) {
        let n = ctx.op(t).operands.len();
        let seg = ctx
            .get_attr(t, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .unwrap_or_else(|| vec![0, n as i64]);
        (seg[0] as usize, seg[1] as usize)
    };
    let mut bid = 0usize;
    for o in ctx.block(body).ops.clone() {
        let d = ctx.op(o);
        if !(d.name.dialect == "VPURT" && d.name.op == "ConfigureBarrier") {
            continue;
        }
        let pid = ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap_or(-1);
        let bar = d.results[0];
        let mut lines = vec![];
        let (mut producers, mut consumers) = (0u16, 0u16);
        for u in ctx.users(bar) {
            if !is_task(&ctx, u) {
                continue;
            }
            let (nw, nu) = seg_of(u);
            let ops = ctx.op(u).operands.clone();
            let waits = ops[..nw].contains(&bar);
            let ups = ops[nw..nw + nu].contains(&bar);
            if !waits && !ups {
                continue;
            }
            let inner = {
                let b = ctx.exec_body_block(u);
                ctx.block(b).ops[0]
            };
            let iname = format!("{}.{}", ctx.op(inner).name.dialect, ctx.op(inner).name.op);
            let iloc = ctx.op(inner).loc.clone().unwrap_or_default();
            // the DPUInvariant multi-hit: the NCE task's DPUTask count
            let mut hits = 1u16;
            if iname == "VPUIP.NCEClusterTask" {
                let mut ndpu = 0usize;
                for &r in &ctx.op(inner).regions {
                    for &b2 in &ctx.region(r).blocks.clone() {
                        for &sub in &ctx.block(b2).ops.clone() {
                            if ctx.op(sub).name.dialect == "VPUIP"
                                && ctx.op(sub).name.op == "DPUTask"
                            {
                                ndpu += 1;
                            }
                        }
                    }
                }
                hits = ndpu.max(1) as u16;
            }
            if waits {
                consumers += hits;
            }
            if ups {
                producers += hits;
            }
            lines.push(format!(
                "   T {iname:22} {iloc:52} waits={waits} ups={ups} hits={hits}"
            ));
        }
        println!("CBAR[{bid:2}] pid={pid:3} p={producers} c={consumers}");
        for l in lines {
            println!("{l}");
        }
        bid += 1;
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
