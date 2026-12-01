//! zdec18 session harness — the five remaining zdec2 sections.
//! Private /tmp/opencode/zdec18_* probe names.

mod common {
    include!("zdec17_dbg_common.rs");
}

/// The rope kernels' SwKernelRun `attrs` — the exact Attribute forms
/// (the scalar-arg serialization input).
#[test]
fn zdec18_rope_attrs() {
    let (ctx, _module) = common::run_chain_with_module("zdec2");
    let mut out = String::new();
    for &o in ctx.walk_block(ctx.module_block()).iter() {
        let op = ctx.op(o);
        if op.name.dialect != "VPUIP" || op.name.op != "SwKernelRun" {
            continue;
        }
        out.push_str(&format!(
            "SwKernelRun loc={:?} attrs={:?}\n",
            op.loc,
            ctx.get_attr(o, "attrs")
        ));
    }
    std::fs::create_dir_all("/tmp/opencode/zdec18").unwrap();
    std::fs::write("/tmp/opencode/zdec18/rope_attrs.txt", &out).unwrap();
    eprintln!("{out}");
}
