//! gqa8 session harness — closing the three interlocked roots
//! (task order/count, allocation liveness reuse, constant band).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::{Pass, PassContext};

fn corpus_dir() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

mod gqa_stages {
    include!("gqa_stage_list.rs");
}
pub use gqa_stages::stages;

fn emit_gqa_ctx() -> (zeolite::vpux::ir::IrContext, IeModule<'static>) {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    run_default_hw_tail(&mut ctx, &pc);
    let module2 = unsafe { std::mem::transmute::<IeModule, IeModule<'static>>(module) };
    (ctx, module2)
}

/// The VPUIP.Expand ops' in/out memory kinds right before ConvertExpand
/// (the expanded-buffer DDR-vs-CMX owner hunt: the reference's allocs
/// come out @DDR — convert_expand.cpp:409-410 copies outputType).
#[test]
fn gqa8_expand_spaces() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("zattn-gqa-rot.xml")).unwrap();
    let bin = std::fs::read(dir.join("zattn-gqa-rot.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    for (_n, mut s) in stages() {
        s.run(&mut ctx, &pc).unwrap();
    }
    ConvertLayers2VPUPass.run(&mut ctx, &pc).unwrap();
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    // stop right before the tail's ConvertExpand
    use zeolite::vpux::backend::npu40xx::pipelines::build_vpuip_default_hw_pipeline_40xx;
    use zeolite::vpux::backend::npu40xx::pipelines::Arch40xxDefaultHwOptions;
    use zeolite::vpux::backend::BackendEntry;
    for entry in build_vpuip_default_hw_pipeline_40xx(&Arch40xxDefaultHwOptions::default()) {
        if entry.name() == "VPUIP.ConvertExpand" {
            break;
        }
        let mut e = entry;
        let _ = e.run(&mut ctx, &pc);
    }
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.op.contains("Expand") || d.op.contains("expand") {
            let in_ty = ctx.value_type(ctx.op(o).operands[0]).clone();
            let out_ty = ctx.value_type(ctx.op(o).results[0]).clone();
            println!(
                "EXPAND {}.{:?} in={:?} {:?} out={:?} {:?} loc={}",
                d.dialect,
                d.op,
                in_ty.mem_kind,
                in_ty.shape.raw(),
                out_ty.mem_kind,
                out_ty.shape.raw(),
                ctx.op(o).loc.clone().unwrap_or_default()
            );
        }
    }
    // also: any op whose loc mentions expand (the concat-view chain if
    // ConvertExpand already ran earlier than the named entry)
    for o in ctx.walk_block(ctx.module_block()) {
        let loc = ctx.op(o).loc.clone().unwrap_or_default();
        if loc.contains("expand_copy") {
            println!(
                "COPY-CHAIN {}.{:?} loc={}",
                ctx.op(o).name.dialect,
                ctx.op(o).name.op,
                loc
            );
        }
    }
}

/// Our final task list with names — the op-by-op comparison base
/// against the reference's pinned 50-op schedule (trace.log's
/// feasible-schedule listing).
#[test]
fn gqa8_task_names() {
    let (ctx, _module2) = emit_gqa_ctx();
    for o in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(o).name.clone();
        if d.dialect == "VPURT" && d.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
            // the src/dst memory spaces of DMA-class tasks
            let mut io = String::new();
            if inner.dialect == "VPUIP" && inner.op.ends_with("DMA") {
                let inner_id = ctx.block(body).ops[0];
                let n = ctx.op(inner_id).operands.len();
                let ops = ctx.op(inner_id).operands.clone();
                let mut kinds = Vec::new();
                for &v in ops.iter().take(n) {
                    kinds.push(format!("{:?}", ctx.value(v).ty.mem_kind));
                }
                io = kinds.join("->");
            }
            println!(
                "TASK {}.{:18} {} {}",
                inner.dialect,
                inner.op,
                io,
                ctx.op(o).loc.clone().unwrap_or_default()
            );
        }
    }
}
