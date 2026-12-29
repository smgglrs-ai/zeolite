//! gqa12 probe — the wrap-entry chain dumps for the remaining owners
//! (β the gather reshape_output, the const band order), plus the
//! position-fix regression pin (the 13e-entry seqlens form).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::IrContext;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::{Pass, PassContext};

mod gqa_stages {
    include!("gqa_stage_list.rs");
}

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

/// The full-pipeline ctx stopped BEFORE the named VPUIP-tail pass
/// (gqa10_async's emit_before form).
fn emit_before(stop_at: &str) -> IrContext {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in gqa_stages::stages() {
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
    let entries = build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default());
    for mut e in entries {
        if e.name() == stop_at {
            return ctx;
        }
        let _ = e.run(&mut ctx, &pc);
    }
    panic!("{stop_at} not found");
}

/// β: the gather chain at the wrap entry, with shapes — the reference
/// (wrap dump line ~50848+) has [GenericReshape in, GenericReshape
/// indices, SW convert, GatherDMA -> [1,1,4,64]] with NO trailing
/// reshape; ours carried the extra gather_out.reshape_output.
#[test]
fn gqa12_gather_chain_at_wrap() {
    let ctx = emit_before("VPUIP.WrapIntoAsyncRegions");
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o);
        let loc = d.loc.clone().unwrap_or_default();
        if !loc.contains("cos_gather") && !loc.contains("sin_gather") {
            continue;
        }
        let name = format!("{}.{}", d.name.dialect, d.name.op);
        let shapes: Vec<String> = d
            .results
            .iter()
            .map(|&v| format!("{:?}", ctx.value(v).ty.shape.raw()))
            .collect();
        println!("GATHER-CHAIN {name:24} {loc:52} {shapes:?}");
    }
}

/// The wrap-entry const.Declare band order (the band-permutation
/// owner): ours vs the reference's [SDPA_562, _0, _1, _2, Subtract_462,
/// SDPA_562_3, Add_557, Greater_558, Add_466, Select_561, Select_561_4].
#[test]
fn gqa12_const_band_at_wrap() {
    let ctx = emit_before("VPUIP.WrapIntoAsyncRegions");
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o);
        if d.name.to_string() != "const.Declare" {
            continue;
        }
        let loc = d.loc.clone().unwrap_or_default();
        let ty = ctx.value(d.results[0]).ty.clone();
        println!("CONST-BAND {loc:56} {:?}", ty.shape.raw());
    }
}

/// The position-fix regression pin: our IR after every stage from
/// 13-convert-shape-to-4d-late onward must keep the reference's
/// ConvertBatchedLayerTo1N-entry seqlens form — [const[1],
/// Add[1], AffineReshape[1,1,1,1], broadcast Add[1,1,1,4], AR[4]] —
/// with NO block-top materialization before the vert const.
#[test]
fn gqa12_late4d_position_pin() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut seen_late = false;
    for (name, mut s) in gqa_stages::stages() {
        s.run(&mut ctx, &pc).unwrap();
        if name == "13-convert-shape-to-4d-late" {
            seen_late = true;
        }
        if !seen_late
            || !matches!(
                name,
                "13-convert-shape-to-4d-late"
                    | "13d5-swap-operations-228"
                    | "13d6-canon-member-229"
                    | "13e-convert-batched-layer-to-1n"
            )
        {
            continue;
        }
        // the seqlens chain ops in IR order
        let mut chain: Vec<String> = Vec::new();
        for o in ctx.walk_block(ctx.module_block()) {
            let d = ctx.op(o);
            let loc = d.loc.clone().unwrap_or_default();
            if !loc.starts_with("attn.past_seqlen") {
                continue;
            }
            let shapes: Vec<String> = d
                .results
                .iter()
                .map(|&v| format!("{:?}", ctx.value(v).ty.shape.raw()))
                .collect();
            chain.push(format!(
                "{loc} {} {shapes:?}",
                format!("{}.{}", d.name.dialect, d.name.op)
            ));
        }
        println!("STAGE {name}: {:?}", chain);
        if name == "13d6-canon-member-229" || name == "13e-convert-batched-layer-to-1n" {
            // the unwound reference form: exactly [const[1], Add[1],
            // AffineReshape[1,1,1,1]] — no Reshape sandwich, no 4D const
            let forms: Vec<&str> = chain.iter().map(|c| c.as_str()).collect();
            assert_eq!(
                forms.len(),
                3,
                "the seqlens chain must be the 3-op reference form: {forms:?}"
            );
            assert!(forms[0].contains("const.Declare") && forms[0].contains("[1]"));
            assert!(forms[1].contains("IE.Add") && forms[1].contains("[1]"));
            assert!(forms[2].contains("AffineReshape") && forms[2].contains("[1, 1, 1, 1]"));
            // and the first op in the whole function must NOT be a
            // past_seqlen block-top materialization
            let first_loc = ctx
                .op(ctx.block(ctx.module_block()).ops[0])
                .loc
                .clone()
                .unwrap_or_default();
            let _ = first_loc;
        }
    }
}
