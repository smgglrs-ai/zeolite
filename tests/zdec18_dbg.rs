//! zdec18 session harness — the five remaining zdec2 sections.
//! Private /tmp/opencode/zdec18_* probe names.

mod common {
    include!("zdec17_dbg_common.rs");
}

use common::run_chain_opt;

fn task_forms(ctx: &zeolite::vpux::ir::IrContext) -> String {
    use zeolite::vpux::ir::ValueDef;
    let bars: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .collect();
    let bar_ix = |v: zeolite::vpux::ir::ValueId| -> i64 {
        match ctx.value(v).def {
            ValueDef::OpResult { op: d, .. } => bars
                .iter()
                .position(|&b| b == d)
                .map(|i| i as i64)
                .unwrap_or(-1),
            _ => -1,
        }
    };
    let mut out = String::new();
    for &t in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(t);
        if op.name.dialect != "VPURT" || op.name.op != "Task" {
            continue;
        }
        let seg = ctx
            .get_attr(t, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let nw = seg.first().copied().unwrap_or(0) as usize;
        let waits: Vec<i64> = op.operands[..nw].iter().map(|&v| bar_ix(v)).collect();
        let updates: Vec<i64> = op.operands[nw..].iter().map(|&v| bar_ix(v)).collect();
        out.push_str(&format!(
            "TASK loc={:?} waits={:?} updates={:?}\n",
            op.loc, waits, updates
        ));
    }
    out
}

fn write(tag: &str, s: &str) {
    std::fs::create_dir_all("/tmp/opencode/zdec18").unwrap();
    std::fs::write(format!("/tmp/opencode/zdec18/{tag}.txt"), s).unwrap();
}

/// The pre/post-FWLM delta: which tasks gain the enqueue-barrier wait
/// in OUR pipeline (the ref adds softmax_intile_0/1 on barrier 8 and
/// rope_k_1tile_0 on barrier 23).
#[test]
fn zdec18_our_fwlm_delta() {
    use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
    use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
    use zeolite::vpux::passes::Pass;
    let (mut ctx, _module) = run_chain_opt("zdec2", true);
    let pre = task_forms(&ctx);
    write("our_pre_fwlm", &pre);
    let pc = zeolite::vpux::passes::PassContext::default();
    let mut entries = build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default());
    for e in entries.iter_mut() {
        if e.name().contains("FindWlmEnqueueBarrier") {
            e.run(&mut ctx, &pc).unwrap();
            break;
        }
    }
    let post = task_forms(&ctx);
    write("our_post_fwlm", &post);
    // print the delta
    let pre_l: Vec<&str> = pre.lines().collect();
    let post_l: Vec<&str> = post.lines().collect();
    for (i, (a, b)) in pre_l.iter().zip(post_l.iter()).enumerate() {
        if a != b {
            eprintln!("[{i}] pre  {a}");
            eprintln!("[{i}] post {b}");
        }
    }
}

/// The page assignments of the softmax/rope-k tasks + barrier 15/32 —
/// the boundary-task predicate inputs.
#[test]
fn zdec18_page_assignments() {
    let (ctx, _module) = run_chain_opt("zdec2", true);
    let mut out = String::new();
    let tasks: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
        .collect();
    let bars: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .collect();
    for (i, &t) in tasks.iter().enumerate() {
        if [23, 33, 35, 36, 60, 61, 62].contains(&i) {
            out.push_str(&format!(
                "task[{i}] loc={:?} page={:?}\n",
                ctx.op(t).loc,
                ctx.get_attr(t, "wlmPage").and_then(|a| a.as_int())
            ));
        }
    }
    for (i, &b) in bars.iter().enumerate() {
        if [8, 14, 15, 23, 30, 32].contains(&i) {
            out.push_str(&format!(
                "barrier[{i}] page={:?}\n",
                ctx.get_attr(b, "wlmPage").and_then(|a| a.as_int())
            ));
        }
    }
    std::fs::create_dir_all("/tmp/opencode/zdec18").unwrap();
    std::fs::write("/tmp/opencode/zdec18/pages.txt", &out).unwrap();
    eprintln!("{out}");
}

/// The SHV tasks' enqueue barriers + WLM slot addresses — the
/// next_aki_wl_addr model (gold: own-slot CMX address on entries
/// 0,1,2,5,6,7,8,13,14,17,18, zero elsewhere).
#[test]
fn zdec18_aki_slots() {
    use zeolite::vpux::elf_out::task_locations::{TaskListKind, TaskLocations};
    let (ctx, _module) = run_chain_opt("zdec2", false);
    let locations = TaskLocations::resolve(&ctx);
    let bars: Vec<zeolite::vpux::ir::OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .collect();
    let mut shv = Vec::new();
    for &t in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(t);
        if op.name.dialect != "VPURT" || op.name.op != "Task" {
            continue;
        }
        let inner = ctx
            .op(ctx.block(ctx.exec_body_block(t)).ops[0])
            .name
            .op
            .clone();
        if inner == "SW.Kernel" {
            shv.push(t);
        }
    }
    let mut out = String::new();
    for (i, &t) in shv.iter().enumerate() {
        let enq = ctx.get_attr(t, "enqueueBarrier").and_then(|a| a.as_int());
        let enq_bar = enq.map(|op_id| {
            bars.iter()
                .position(|&b| b.0 as i64 == op_id)
                .map(|ix| format!("bar[{ix}]"))
                .unwrap_or_else(|| format!("op{op_id}"))
        });
        let slot = locations
            .location
            .get(&(t, TaskListKind::ActKernelInvocation))
            .map(|&a| format!("{a:#x}"))
            .unwrap_or_else(|| "none".into());
        let rslot = locations
            .location
            .get(&(t, TaskListKind::ActKernelRange))
            .map(|&a| format!("{a:#x}"))
            .unwrap_or_else(|| "none".into());
        out.push_str(&format!(
            "aki[{i:2}] loc={:?} enq={:?} slot={slot} rslot={rslot}\n",
            ctx.op(t).loc,
            enq_bar
        ));
    }
    std::fs::create_dir_all("/tmp/opencode/zdec18").unwrap();
    std::fs::write("/tmp/opencode/zdec18/aki_slots.txt", &out).unwrap();
    eprintln!("{out}");
}

/// Our final-IR DeclareBuffer offsets vs the reference's
/// FeasibleAllocation-AFTER dump (the CMX cascade probe).
#[test]
fn zdec18_buffer_offsets() {
    let (ctx, _module) = run_chain_opt("zdec2", false);
    let mut out = String::new();
    for &o in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(o);
        if op.name.dialect != "VPURT" || op.name.op != "DeclareBuffer" {
            continue;
        }
        let section = op
            .attrs
            .get("section")
            .and_then(|a| a.as_str())
            .unwrap_or("DDR")
            .to_string();
        let off = op
            .attrs
            .get("byte_offset")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        let ty = &ctx.value(op.results[0]).ty;
        out.push_str(&format!("BUF {section} {off} {ty:?}\n"));
    }
    std::fs::create_dir_all("/tmp/opencode/zdec18").unwrap();
    std::fs::write("/tmp/opencode/zdec18/our_buffers.txt", &out).unwrap();
    eprintln!("{} buffers", out.lines().count());
}

/// The 4 act-mismatch DPU tasks' input chains (ours +0x100/+0x800 vs
/// the golden) — what view offset our nce_operand_addr adds.
#[test]
fn zdec18_act_chains() {
    let (ctx, _module) = run_chain_opt("zdec2", false);
    let mut nce = Vec::new();
    for &t in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(t);
        if op.name.dialect != "VPURT" || op.name.op != "Task" {
            continue;
        }
        let inner = ctx
            .op(ctx.block(ctx.exec_body_block(t)).ops[0])
            .name
            .op
            .clone();
        if inner == "NCEClusterTask" {
            nce.push(t);
        }
    }
    let mut out = String::new();
    for want in [4usize, 9, 15, 20] {
        let t = nce[want];
        let inner = inner_op_of(&ctx, t);
        let operands = ctx.op(inner).operands.clone();
        out.push_str(&format!(
            "== desc{want} loc={:?} n_ops={}\n",
            ctx.op(t).loc,
            operands.len()
        ));
        for (i, &v) in operands.iter().take(4).enumerate() {
            out.push_str(&format!("  op[{i}]: {}\n", chain_str(&ctx, v)));
        }
    }
    std::fs::create_dir_all("/tmp/opencode/zdec18").unwrap();
    std::fs::write("/tmp/opencode/zdec18/act_chains.txt", &out).unwrap();
    eprintln!("{out}");
}

fn inner_op_of(
    ctx: &zeolite::vpux::ir::IrContext,
    t: zeolite::vpux::ir::OpId,
) -> zeolite::vpux::ir::OpId {
    ctx.block(ctx.exec_body_block(t)).ops[0]
}

fn chain_str(ctx: &zeolite::vpux::ir::IrContext, v: zeolite::vpux::ir::ValueId) -> String {
    use zeolite::vpux::ir::ValueDef;
    let mut s = String::new();
    let mut v = v;
    for _ in 0..6 {
        match ctx.value(v).def {
            ValueDef::OpResult { op, .. } => {
                let o = ctx.op(op);
                let extra = match (&o.name.dialect[..], &o.name.op[..]) {
                    ("VPURT", "DeclareBuffer") => format!(
                        " @{}+{}",
                        o.attrs
                            .get("section")
                            .and_then(|a| a.as_str())
                            .unwrap_or("?"),
                        o.attrs
                            .get("byte_offset")
                            .and_then(|a| a.as_int())
                            .unwrap_or(0)
                    ),
                    ("VPUIP", "SubView") => format!(
                        " off={:?} sz={:?}",
                        o.attrs.get("static_offsets").and_then(|a| a.as_int_array()),
                        o.attrs.get("static_sizes").and_then(|a| a.as_int_array())
                    ),
                    _ => String::new(),
                };
                s.push_str(&format!("{}.{}{extra}", o.name.dialect, o.name.op));
                match o.operands.first().copied() {
                    Some(n) => {
                        s.push_str(" <- ");
                        v = n;
                    }
                    None => break,
                }
            }
            _ => {
                s.push_str("<arg>");
                break;
            }
        }
    }
    s
}

/// The variant WLM slot addresses per DPU task + DPUTask — the
/// var_cfg next_sram_job chain model.
#[test]
fn zdec18_variant_slots() {
    use zeolite::vpux::elf_out::task_locations::{TaskListKind, TaskLocations};
    let (ctx, _module) = run_chain_opt("zdec2", false);
    let locations = TaskLocations::resolve(&ctx);
    let mut nce = Vec::new();
    for &t in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(t);
        if op.name.dialect != "VPURT" || op.name.op != "Task" {
            continue;
        }
        let inner = ctx
            .op(ctx.block(ctx.exec_body_block(t)).ops[0])
            .name
            .op
            .clone();
        if inner == "NCEClusterTask" {
            nce.push(t);
        }
    }
    let mut out = String::new();
    let mut flat = 0usize;
    for (i, &t) in nce.iter().enumerate() {
        let inner = ctx.block(ctx.exec_body_block(t)).ops[0];
        let mut dpus = Vec::new();
        for &r in &ctx.op(inner).regions {
            for b in ctx.region(r).blocks.clone() {
                for sub in ctx.block(b).ops.clone() {
                    if ctx.op(sub).name.op == "DPUTask" {
                        dpus.push(sub);
                    }
                }
            }
        }
        for (j, &d) in dpus.iter().enumerate() {
            let slot = locations
                .location
                .get(&(d, TaskListKind::DpuVariant))
                .copied();
            out.push_str(&format!(
                "var[{flat:2}] nce{i:2}.{j} loc={:?} slot={slot:?}\n",
                ctx.op(t).loc
            ));
            flat += 1;
        }
    }
    std::fs::create_dir_all("/tmp/opencode/zdec18").unwrap();
    std::fs::write("/tmp/opencode/zdec18/variant_slots.txt", &out).unwrap();
    eprintln!("{out}");
}

/// NCE task pages + enqueue barriers — the variant chain-break model.
#[test]
fn zdec18_nce_pages() {
    let (ctx, _module) = run_chain_opt("zdec2", false);
    let mut out = String::new();
    let mut i = 0usize;
    for &t in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(t);
        if op.name.dialect != "VPURT" || op.name.op != "Task" {
            continue;
        }
        let inner = ctx
            .op(ctx.block(ctx.exec_body_block(t)).ops[0])
            .name
            .op
            .clone();
        if inner == "NCEClusterTask" {
            out.push_str(&format!(
                "nce[{i:2}] loc={:?} page={:?} enq={:?}\n",
                op.loc,
                ctx.get_attr(t, "wlmPage").and_then(|a| a.as_int()),
                ctx.get_attr(t, "enqueueBarrier").and_then(|a| a.as_int())
            ));
            i += 1;
        }
    }
    std::fs::create_dir_all("/tmp/opencode/zdec18").unwrap();
    std::fs::write("/tmp/opencode/zdec18/nce_pages.txt", &out).unwrap();
    eprintln!("{out}");
}

/// The DDR allocation extent — the buffer.DDR.0 size candidate.
#[test]
fn zdec18_ddr_extent() {
    zdec18_ddr_extent_one("zdec2");
    zdec18_ddr_extent_one("zattn-rope");
    zdec18_ddr_extent_one("zattn-m4");
    zdec18_ddr_extent_one("mnist-12");
}

fn zdec18_ddr_extent_one(name: &str) {
    let (ctx, _module) = run_chain_opt(name, false);
    let mut best: i64 = 0;
    let mut out = String::new();
    for &o in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(o);
        let is_static = op.name.dialect == "VPUIP" && op.name.op == "StaticAlloc";
        if !is_static {
            if op.name.dialect != "VPURT" || op.name.op != "DeclareBuffer" {
                continue;
            }
            let section = op
                .attrs
                .get("section")
                .and_then(|a| a.as_str())
                .unwrap_or("DDR");
            if section != "DDR" {
                continue;
            }
        }
        let off = if is_static {
            op.attrs
                .get("offset")
                .or_else(|| op.attrs.get("byte_offset"))
                .and_then(|a| a.as_int())
                .unwrap_or(0)
        } else {
            op.attrs
                .get("byte_offset")
                .and_then(|a| a.as_int())
                .unwrap_or(0)
        };
        let sz = ctx.value(op.results[0]).ty.total_alloc_size();
        out.push_str(&format!(
            "DDR buf off={off} size={sz} end={}\n",
            off + sz as i64
        ));
        best = best.max(off + sz as i64);
    }
    out.push_str(&format!("extent = {best}\n"));
    eprintln!("== {name}: {out}");
}
