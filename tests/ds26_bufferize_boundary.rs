//! THE BUFFERIZATION BOUNDARY (mile-26, the mission's second entry
//! point) — the corpus's OneShotBufferize machinery on the LLM graph:
//! the DeepSeek genai graph driven through the FULL front chain (the
//! IE pipeline + ConvertIEToVPUNCE + ConvertLayers2VPU + the COMPLETE
//! 80-member DefaultHW pipeline — the mile-26 exit state, gated at
//! 41885 ops) and into `OneShotBufferizeVPU2VPUIP`, recording the
//! first stop or the crossing. MILE-27: the boundary is CROSSED
//! (41885 -> 91092 ops, every product census-exact — the tenth
//! boundary; the gate lives in ds_shave_exit_gate + the
//! ZEOLITE_DSIE_BUFFERIZE walk leg). Not a gate: a characterization
//! (exit 0 either way; the stop prints as `ds26-bufferize:`).
//!
//! Run with `cargo test --test ds26_bufferize_boundary --release -- --ignored`
//! (FAILS CLOSED when the DeepSeek genai golden is absent -- regeneration: scripts/dsgolden-export.py, docs/vpux-dsgolden.md steps 1-3).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::OneShotBufferizeVPU2VPUIPPass;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::passes::ie::build_ie_pipeline_40xx;
use zeolite::vpux::passes::ie::IEPipelineOptions;
use zeolite::vpux::passes::{Pass, PassContext};

fn golden_dir() -> PathBuf {
    PathBuf::from(format!(
        "{}/.cache/zeolite/deepseek-r1-1.5b-genai",
        env!("HOME")
    ))
}

#[test]
#[ignore]
fn bufferize_boundary_characterization() {
    let dir = golden_dir();
    let xml = dir.join("openvino_model.xml");
    let bin = dir.join("openvino_model.bin");
    if !xml.is_file() || !bin.is_file() {
        panic!(
            "ds26-bufferize: FAIL-CLOSED -- the DeepSeek genai golden is absent: {xml:?}/{bin:?}. \
This gate does not silently skip (an unrun harness is a vacuous pass). \
Regenerate with scripts/dsgolden-export.py over ~/.cache/zeolite/deepseek-r1-1.5b/ \
(the NPU genai export, docs/vpux-dsgolden.md steps 1-3), or run the gate on a \
host that carries the golden export.",
            xml = xml,
            bin = bin
        );
    }
    let xml = std::fs::read(&xml).unwrap();
    let bin = std::fs::read(&bin).unwrap();
    let mut model = read_model(&xml, &bin).unwrap();
    // the dsie command's own preprocessing (main.rs:2315) — the
    // ngraph passes normalize the attr forms the IE pipeline reads
    // (e.g. the Broadcast mode's Enum-printed form)
    zeolite::vpux::frontend::ngraph_passes::run_ngraph_passes(&mut model).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();

    // the front chain (the dsie walk's own order): the IE pipeline,
    // the NCE conversion, the SHAVE conversion + canonicalizer, then
    // the COMPLETE DefaultHW pipeline (the mile-26 exit state). The
    // IE pipeline's census-neutral GAPs (the dsie walk's own
    // tolerance — e.g. member 140's BIDIRECTIONAL Enum-attr form) are
    // recorded and skipped; the DefaultHW chain must be clean (the
    // ninth-boundary gate).
    use zeolite::vpux::passes::ie::IEPipelineEntry;
    let mut ie_gaps: Vec<&'static str> = Vec::new();
    for e in build_ie_pipeline_40xx(&IEPipelineOptions::default()) {
        if let IEPipelineEntry::Pass(mut p) = e {
            if p.run(&mut ctx, &pc).is_err() {
                ie_gaps.push(p.name());
            }
        }
    }
    if !ie_gaps.is_empty() {
        println!("ds26-bufferize: the IE pipeline's census-neutral gaps: {ie_gaps:?}");
    }
    ConvertIEToVPUNCEPass
        .run(&mut ctx, &pc)
        .expect("ConvertIEToVPUNCE");
    ConvertLayers2VPUPass
        .run(&mut ctx, &pc)
        .expect("ConvertLayers2VPU");
    let mut hw_failed: Vec<String> = Vec::new();
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        if let Err(err) = e.run(&mut ctx, &pc) {
            hw_failed.push(format!("{}: {}", err.pass, err.message));
        }
    }
    if !hw_failed.is_empty() {
        panic!(
            "ds26-bufferize: the DefaultHW chain is loud ({} members): {hw_failed:?}",
            hw_failed.len()
        );
    }

    // the bufferization boundary: the first stop (or the products)
    let total = |ctx: &zeolite::vpux::ir::IrContext| -> usize {
        ctx.walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| !ctx.op(o).name.to_string().starts_with("func."))
            .count()
    };
    let pre = total(&ctx);
    match OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc) {
        Ok(()) => {
            let post = total(&ctx);
            println!(
                "ds26-bufferize: OneShotBufferize CROSSED on the LLM graph \
                 ({pre} -> {post} ops) — the boundary is OPEN to the next \
                 VPUIP member (AddBuffersForNetResults)"
            );
        }
        Err(err) => {
            println!(
                "ds26-bufferize: OneShotBufferize FIRST STOP on the LLM graph \
                 (the {pre}-op DefaultHW-exit state): [{}] {}",
                err.pass, err.message
            );
        }
    }
}
