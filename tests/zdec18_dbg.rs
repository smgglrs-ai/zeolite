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
