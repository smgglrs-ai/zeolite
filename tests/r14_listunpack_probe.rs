//! ROUND-14 PROBE (the LFM 0-dim window-bounds root): the conv
//! ListUnpack chain's folded split_lengths const. The reference's
//! canonical carries (2048, 2048, -1) — the -1 = "infer the rest"
//! aten::split convention; our walk's IE.resolve-strided-slice
//! products carry windows [0,1)/[1,2)/[2,1) (the +14-sm r14-ie-ie22
//! dump), i.e. OUR folded const reads [1, 1, -1]. This probe pins
//! which value our nGraph walk actually produces, layer by layer over
//! the ListUnpack chain (Gather → Divide → Mod → Greater → Convert →
//! Add → Broadcast → Concat). The member-by-member IE bisect tail
//! (the state window's ends const through every member to [106]) is
//! the round's second instrument — post-fix it documents the pairing's
//! load-bearing sequence: [8] ConvertConstToAttr stamps the attrs,
//! [25] the resolve consumes INT64_MAX intact.
//!
//! Run: cargo test --test r14_listunpack_probe --release -- --nocapture --ignored

use std::path::PathBuf;

use zeolite::vpux::frontend::ngraph_passes::run_ngraph_passes;
use zeolite::vpux::frontend::ov_ir::{read_model, ElemType};
use zeolite::vpux::passes::PassContext;

fn genai_dir() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/lfm25-1.2b/genai", env!("HOME")))
}

#[test]
#[ignore]
fn listunpack_split_lengths_probe() {
    let dir = genai_dir();
    let xml_p = dir.join("openvino_model.xml");
    let bin_p = dir.join("openvino_model.bin");
    if !xml_p.is_file() || !bin_p.is_file() {
        eprintln!("r14-probe: the LFM genai export is absent, skipping");
        return;
    }
    let xml = std::fs::read(&xml_p).unwrap();
    let bin = std::fs::read(&bin_p).unwrap();
    let mut model = read_model(&xml, &bin).unwrap();
    let before = model.layers.len();
    run_ngraph_passes(&mut model).unwrap();
    println!(
        "r14-probe: {} layers pre-pass, {} post-pass",
        before,
        model.layers.len()
    );

    // the conv ListUnpack chain: every VariadicSplit + every Constant
    // whose producer chain feeds its split_lengths port, layers.0 first.
    for (i, layer) in model.layers.iter().enumerate() {
        if layer.type_name != "VariadicSplit" {
            continue;
        }
        if !layer
            .friendly_name
            .contains("layers.0.conv/prim::ListUnpack")
        {
            continue;
        }
        println!(
            "r14-probe: [{}] {} ({}) inputs={:?}",
            i, layer.friendly_name, layer.type_name, layer.inputs
        );
        for (port, producer) in layer.inputs.iter().enumerate() {
            let Some((pi, _pp)) = producer else {
                println!("r14-probe:   port {port}: <none>");
                continue;
            };
            let prod = &model.layers[*pi];
            println!(
                "r14-probe:   port {port} <- [{}] {} ({})",
                pi, prod.friendly_name, prod.type_name
            );
            if let Some(cd) = &prod.const_decl {
                let src: &[u8] = if cd.owned {
                    &model.owned_weights[..]
                } else {
                    model.weights
                };
                let bytes = &src[cd.offset as usize..(cd.offset + cd.size) as usize];
                println!(
                    "r14-probe:     CONST elem={:?} shape={:?} owned={} bytes={:02x?}",
                    cd.element_type, cd.shape, cd.owned, bytes
                );
                match cd.element_type {
                    ElemType::I32 => {
                        let v: Vec<i32> = bytes
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        println!("r14-probe:     i32 values = {v:?}");
                    }
                    ElemType::I64 => {
                        let v: Vec<i64> = bytes
                            .chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        println!("r14-probe:     i64 values = {v:?}");
                    }
                    ElemType::F32 => {
                        let v: Vec<f32> = bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        println!("r14-probe:     f32 values = {v:?}");
                    }
                    _ => {}
                }
            }
        }
    }

    // the state-window StridedSlice at IE-import exit: the bounds
    // const contents (the ends operand should read [0,0,INT64_MAX]).
    let module = zeolite::vpux::frontend::ie::import_network(
        &model,
        None,
        &zeolite::vpux::frontend::ie::ImportNetworkConfig::default(),
    )
    .unwrap();
    let ctx = module.to_substrate();
    for op in ctx.walk_block(ctx.module_block()) {
        let od = ctx.op(op);
        if od.name != zeolite::vpux::ir::OpName::new("IE", "StridedSlice")
            || !od
                .loc
                .as_deref()
                .map(|l| l.contains("layers.0.conv/aten::copy_/Broadcast"))
                .unwrap_or(false)
        {
            continue;
        }
        println!("r14-probe: import-exit {} {:?}", od.name, od.loc);
        for (i, &v) in od.operands.iter().enumerate() {
            let d = ctx.defining_op(v);
            let prod = d.map(|d| ctx.op(d).name.to_string()).unwrap_or_default();
            println!("r14-probe:   operand {i} <- {prod}");
            if let Some(d) = d {
                for key in ["content_bytes", "content"] {
                    if let Some(a) = ctx.get_attr(d, key) {
                        println!("r14-probe:     attr {key} = {a:?}");
                    }
                }
            }
        }
        for key in ["begins", "ends", "strides", "begin_mask", "end_mask"] {
            if let Some(a) = ctx.get_attr(op, key) {
                println!("r14-probe:   attr {key} = {a:?}");
            }
        }
    }

    // bisect the ends-const rewrite: run the IE pipeline member by
    // member, printing the state window's ends operand content after
    // each of the first few members.
    let xml = std::fs::read(&xml_p).unwrap();
    let bin = std::fs::read(&bin_p).unwrap();
    let mut model2 = read_model(&xml, &bin).unwrap();
    zeolite::vpux::frontend::ngraph_passes::run_ngraph_passes(&mut model2).unwrap();
    let module2 = zeolite::vpux::frontend::ie::import_network(
        &model2,
        // no buildOVResults snapshot on this probe (the model2 pass
        // report is the test's subject, not the net-info names)
        None,
        &zeolite::vpux::frontend::ie::ImportNetworkConfig::default(),
    )
    .unwrap();
    let mut ctx = module2.to_substrate();
    let pc = PassContext::default();
    use zeolite::vpux::passes::ie::{build_ie_pipeline_40xx, IEPipelineEntry, IEPipelineOptions};
    let entries = build_ie_pipeline_40xx(&IEPipelineOptions::default());
    for (n, e) in entries.into_iter().enumerate() {
        let IEPipelineEntry::Pass(mut p) = e else {
            continue;
        };
        if n > 106 {
            break;
        }
        if let Err(err) = p.run(&mut ctx, &pc) {
            println!("r14-probe: [{n}] GAP {} ({err})", p.name());
            continue;
        }
        println!("r14-probe: [{n}] PASS {}", p.name());
        for op in ctx.walk_block(ctx.module_block()) {
            let od = ctx.op(op);
            if od.name != zeolite::vpux::ir::OpName::new("IE", "StridedSlice")
                || !od
                    .loc
                    .as_deref()
                    .map(|l| l.contains("layers.0.conv/aten::copy_/Broadcast"))
                    .unwrap_or(false)
            {
                continue;
            }
            let mut line = format!("r14-probe:   [{n}] ops={} ", od.operands.len());
            if od.operands.len() > 2 {
                if let Some(d) = ctx.defining_op(od.operands[2]) {
                    if let Some(a) = ctx.get_attr(d, "content_bytes") {
                        line += &format!("ends content_bytes = {a:?}");
                    }
                }
            }
            for key in ["begins", "ends"] {
                if let Some(a) = ctx.get_attr(op, key) {
                    line += &format!(" {key}={a:?}");
                }
            }
            println!("{line}");
        }
    }
}
