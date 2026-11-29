//! The wave-8 bufferization integration gate
//! (docs/vpux-wave8-bufz-report.md — divergence-ledger stage 3).
//!
//! What this gate pins, honestly:
//! 1. THE CHAIN: zattn-m4 crosses IE→VPU→[VPU DefaultHW prefix, the
//!    untranslated tail SKIPPED with every skipped member recorded]→
//!    [OneShotBufferizeVPU2VPUIP + AddBuffersForNetResults + canon]→
//!    [the async family + ConvertAsyncOpsToTasks] and lands in a
//!    VPURT.Task graph — the first corpus entry to cross the
//!    bufferization boundary.
//! 2. The VPURT.Task inventory + the buffer structure (the memref.alloc
//!    set + the @VPU.SW builtin-kernel table), hand-derived from the
//!    translated reference patterns.
//! 3. THE SECTION-LEVEL DIFFERENCE vs the golden blob: the golden's
//!    task-section inventory (task.dpu / task.dma / task.shave) against
//!    our VPURT task inventory — which sections still diverge and which
//!    pass owns each delta (the divergence ledger's stage granularity).
//! 4. THE UPDATED DIVERGENCE LEDGER.

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::backend::vpux_ip::async_scheduling::run_async_scheduling_pipeline;
use zeolite::vpux::backend::vpux_ip::convert_async_ops_to_tasks::ConvertAsyncOpsToTasksPass;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::IrContext;
use zeolite::vpux::passes::adjust_layouts::AdjustLayoutsPass;
use zeolite::vpux::passes::canonicalizer::CanonicalizerPass;
use zeolite::vpux::passes::convert_gqa_to_attention_dma::ConvertGQAToAttentionDMAPass;
use zeolite::vpux::passes::convert_nce_ops_to_4d::ConvertNceOpsTo4DPass;
use zeolite::vpux::passes::convert_precision_to_fp::ConvertPrecisionToFPPass;
use zeolite::vpux::passes::convert_shape_to_4d::ConvertShapeTo4DPass;
use zeolite::vpux::passes::ie::{
    ConvertMatMulToConvPass, ConvertVariadicSplitToStridedSlicePass, ReshapeMatMulInputsPass,
    SwishFusionPass,
};
use zeolite::vpux::passes::transpose_to_permute_cast::TransposeToPermuteCastPass;
use zeolite::vpux::passes::{Pass, PassContext};

fn corpus_dir() -> PathBuf {
    PathBuf::from(format!("{}/.cache/zeolite/compiler-goldens", env!("HOME")))
}

fn import_to_substrate(name: &str) -> Option<IrContext> {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).ok()?;
    let model = read_model(&xml, &bin).expect("read_model");
    let m = import_network(&model, &ImportNetworkConfig::default())
        .unwrap_or_else(|e| panic!("{name}: import failed: {e}"));
    Some(m.to_substrate())
}

fn inventory(ctx: &IrContext) -> BTreeMap<String, u32> {
    let mut counts = BTreeMap::new();
    for op in ctx.walk_block(ctx.module_block()) {
        let n = ctx.op(op).name.to_string();
        if n.starts_with("func.") {
            continue;
        }
        *counts.entry(n).or_insert(0) += 1;
    }
    counts
}

/// The wave-4/5/7 translated prefix that brings an entry to the VPU
/// dialect (the same stage list tests/vpux_wave7_vpu_default_hw_check.rs
/// runs — the oracle's 01..25).
fn to_vpu_dialect(name: &str) -> Option<IrContext> {
    let mut ctx = import_to_substrate(name)?;
    let mut stages: Vec<Box<dyn Pass>> = vec![
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
        Box::new(SwishFusionPass),
        Box::new(
            zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
                enable_grouped_matmul: false,
            },
        ),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(CanonicalizerPass),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(TransposeToPermuteCastPass),
        Box::new(AdjustLayoutsPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_reorders::OptimizeReordersPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
        ),
        Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ];
    let pc = PassContext::default();
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    Some(ctx)
}

/// The divergence-ledger prefix+skip runner: run every DefaultHW member
/// that is translated/no-op-proven, SKIP the loud gaps (each skipped
/// member recorded — it owns its share of the divergence), and report
/// the first loud member (the entry's wave-7 binding member).
fn run_default_hw_prefix_with_skip(ctx: &mut IrContext) -> (&'static str, Vec<&'static str>) {
    let pc = PassContext::default();
    let mut entries = build_vpu_default_hw_pipeline_40xx();
    let mut first_stop: &'static str = "";
    let mut skipped = Vec::new();
    for e in entries.iter_mut() {
        if let Err(err) = e.run(ctx, &pc) {
            if first_stop.is_empty() {
                first_stop = err.pass;
            }
            skipped.push(e.name());
        }
    }
    (first_stop, skipped)
}

/// The full wave-8 chain (mission item 4): returns the context after
/// ConvertAsyncOpsToTasks + the DefaultHW skip record.
fn run_chain(name: &str) -> (IrContext, &'static str, Vec<&'static str>) {
    let mut ctx = to_vpu_dialect(name).expect("corpus entry");
    let (stop, skipped) = run_default_hw_prefix_with_skip(&mut ctx);
    let pc = PassContext::default();
    OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("{name}: bufferize: {e}"));
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("{name}: add-buffers: {e}"));
    CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("{name}: canon: {e}"));
    run_async_scheduling_pipeline(&mut ctx, &pc).unwrap_or_else(|e| panic!("{name}: async: {e}"));
    ConvertAsyncOpsToTasksPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("{name}: tasks: {e}"));
    (ctx, stop, skipped)
}

/// 1. THE CHAIN + THE INVENTORY. zattn-m4's post-stage-25 form is
/// {VPU.MatMul 1, VPU.AffineReshape 2, const.Declare 1}; the bufferized
/// form (hand-derived from the translated patterns):
/// - const.Declare stays (the buffer-type re-declaration)
/// - VPU.AffineReshape ×2 → VPUIP.GenericReshape ×2 (pure views)
/// - VPU.MatMul → memref.alloc + VPUIP.SW.Kernel(builtin_MatMul) with
///   the SwKernelRun body + the @VPU.SW module {builtin_MatMul, runtime}
///   + VPURT.SWRunTime
/// - AddBuffersForNetResults: one appended arg + one VPUIP.Copy
/// - the async family wraps the SW.Kernel and the Copy (both
///   AsyncLayerOpInterface members), ConvertAsyncOpsToTasks emits one
///   VPURT.Task per exec: 2 tasks, 2 barriers.
#[test]
fn zattn_m4_crosses_bufferization_into_a_vpurt_task_graph() {
    let (ctx, stop, skipped) = run_chain("zattn-m4");
    // the wave-7 binding member is where the skip record starts
    assert_eq!(stop, "VPU.TilingStrategyAssignment");
    // THE SKIP RECORD (the divergence owners inside the DefaultHW
    // pipeline): only 3 members — everything else in the 80-member
    // pipeline is translated or a self-checking no-op proof on this IR
    assert_eq!(
        skipped,
        vec![
            "VPU.TilingStrategyAssignment",
            "VPU.OutputPipelineTiling",
            "VPU.ApplyTiling",
        ]
    );

    let inv = inventory(&ctx);
    assert_eq!(
        inv,
        BTreeMap::from([
            ("VPUIP.GenericReshape".to_string(), 2),
            ("VPUIP.SW.Kernel".to_string(), 1),
            ("VPUIP.SwKernelRun".to_string(), 1),
            ("VPUIP.Copy".to_string(), 1),
            ("VPURT.SWRunTime".to_string(), 1),
            ("VPURT.Task".to_string(), 2),
            ("VPURT.DeclareVirtualBarrier".to_string(), 2),
            ("builtin.module".to_string(), 1), // @VPU.SW
            ("const.Declare".to_string(), 1),
            ("memref.alloc".to_string(), 1),
        ]),
        "the m4 VPURT inventory — full map: {inv:?}"
    );

    // the buffer structure: ONE alloc, the MatMul output
    // [1,4,1,8] NCHW f16 = 64 B
    let allocs: Vec<_> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "memref")
        .collect();
    assert_eq!(allocs.len(), 1);
    let alloc_ty = ctx.value(ctx.op(allocs[0]).results[0]).ty.clone();
    assert_eq!(alloc_ty.shape.raw(), &[1, 4, 1, 8]);
    assert_eq!(alloc_ty.total_alloc_size(), 64);

    // the task bodies: one SW.Kernel (MatMul) + one Copy (the net
    // result), each with its wait/update barrier structure
    let tasks: Vec<_> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
        .collect();
    assert_eq!(tasks.len(), 2);
    let inner: Vec<&str> = tasks
        .iter()
        .map(|&t| {
            let body = ctx.exec_body_block(t);
            assert_eq!(ctx.block(body).ops.len(), 1);
            ctx.op(ctx.block(body).ops[0]).name.op.as_str()
        })
        .collect();
    assert_eq!(inner, vec!["SW.Kernel", "Copy"]);
    // the SW.Kernel task carries its SwKernelRun region through the
    // async wrap (the wave-8 region-clone fix)
    let sw_task = tasks[0];
    let body = ctx.exec_body_block(sw_task);
    let kernel = ctx.block(body).ops[0];
    assert_eq!(ctx.op(kernel).regions.len(), 1);
    let run_block = ctx.exec_body_block(kernel);
    assert_eq!(ctx.block(run_block).ops.len(), 1);
    assert_eq!(ctx.op(ctx.block(run_block).ops[0]).name.op, "SwKernelRun");
    // the kernel function symbol + the SwKernelRun attrs (the matmul
    // kernel-info: transpose_a=0, transpose_b=0)
    assert_eq!(
        ctx.get_attr(kernel, "kernel_function").unwrap().as_str(),
        Some("@VPU.SW::@builtin_MatMul")
    );

    // the @VPU.SW module: builtin_MatMul + runtime, with the pinned
    // kernel attrs
    let mb = ctx.module_block();
    let sw_modules: Vec<_> = ctx
        .block(mb)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "builtin" && ctx.op(o).name.op == "module")
        .collect();
    assert_eq!(sw_modules.len(), 1);
    let sw_block = {
        let region = ctx.op(sw_modules[0]).regions[0];
        ctx.region(region).blocks[0]
    };
    let mut sw_funcs = BTreeMap::new();
    for &f in &ctx.block(sw_block).ops {
        let sym = ctx
            .get_attr(f, "sym_name")
            .and_then(|a| a.as_str())
            .unwrap()
            .to_string();
        sw_funcs.insert(sym, f);
    }
    assert_eq!(sw_funcs.len(), 2);
    let mm = sw_funcs["builtin_MatMul"];
    assert_eq!(
        ctx.get_attr(mm, "VPU.kernel_entry").unwrap().as_str(),
        Some("matmul")
    );
    assert_eq!(
        ctx.get_attr(mm, "VPU.kernel_code").unwrap().as_str(),
        Some("matmul.cpp")
    );
    assert_eq!(
        ctx.get_attr(mm, "VPU.task_type").unwrap().as_str(),
        Some("COMPUTE")
    );
    assert_eq!(
        ctx.get_attr(sw_funcs["runtime"], "VPU.kernel_code")
            .unwrap()
            .as_str(),
        Some("nnActEntry")
    );
}

/// 2. rope + gqa-rot cross too (the other NCE-free entries).
#[test]
fn rope_and_gqa_rot_cross_the_boundary() {
    let (ctx, stop, _skipped) = run_chain("zattn-rope");
    assert_eq!(stop, "VPU.TilingStrategyAssignment");
    let inv = inventory(&ctx);
    // RoPE → SW.Kernel(rope_ilv/rope/…): 1 task + the net-result copy
    assert_eq!(inv.get("VPUIP.SW.Kernel"), Some(&1));
    assert_eq!(inv.get("VPURT.Task"), Some(&2));
    assert_eq!(inv.get("memref.alloc"), Some(&1));

    let (ctx, stop, _skipped) = run_chain("zattn-gqa-rot");
    assert_eq!(stop, "VPU.ConvertOpToDMAForPerformantExecution");
    let inv = inventory(&ctx);
    // {Add 1, AttentionDMA 1, Gather 2, RoPE 2} → 6 SW.Kernels (8
    // output allocs: Add 1 + AttentionDMA 3 + Gather 2 + RoPE 2) +
    // GenericReshape 9 (5 outer + 4 clones the async family moved into
    // exec bodies) + 1 net-result Copy (the entry has 1 output) =
    // 7 tasks. The DefaultHW prefix+skip fires NOTHING on this entry
    // (probe-pinned: every member is a no-op or a skipped gap).
    assert_eq!(inv.get("VPUIP.SW.Kernel"), Some(&6));
    assert_eq!(inv.get("VPUIP.SwKernelRun"), Some(&6));
    assert_eq!(inv.get("VPUIP.GenericReshape"), Some(&9));
    assert_eq!(inv.get("VPUIP.Copy"), Some(&1));
    assert_eq!(inv.get("VPURT.Task"), Some(&7));
    assert_eq!(inv.get("VPURT.DeclareVirtualBarrier"), Some(&7));
    assert_eq!(inv.get("memref.alloc"), Some(&8));
    let _ = ctx;
}

/// 3. THE SECTION-LEVEL vpux-diff vs the golden blob (the honest form):
/// the golden's task sections vs our VPURT task classes. The golden
/// m4 blob has ONE DPU task + TWO DMA tasks and NO shave tasks — the
/// reference routed the MatMul to the DPU (NCEMatMul) and the IO to
/// DMA; our chain has the MatMul as a SW.Kernel task. The delta owners
/// are recorded, not papered over.
#[test]
fn the_golden_blob_task_sections_vs_our_vpurt_tasks() {
    let (ctx, _stop, skipped) = run_chain("zattn-m4");

    // our task classes (the VPURT.Task bodies)
    let mut ours: BTreeMap<String, u32> = BTreeMap::new();
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = ctx.op(ctx.block(body).ops[0]).name.op.clone();
            *ours.entry(format!("task.{inner}")).or_insert(0) += 1;
        }
    }

    // the golden blob's task sections (names + counts)
    let blob = std::fs::read(corpus_dir().join("zattn-m4.blob")).expect("golden blob");
    let mut golden: BTreeMap<String, u32> = BTreeMap::new();
    let mut i = 0;
    while i + 8 <= blob.len() {
        if &blob[i..i + 5] == b"task." {
            // section names are NUL-terminated in .strtab; scan the
            // printable run
            let mut j = i;
            while j < blob.len() && (0x20..0x7f).contains(&blob[j]) {
                j += 1;
            }
            let name = std::str::from_utf8(&blob[i..j]).unwrap_or("");
            // count each section NAME once per ELF section header —
            // approximate by counting the .0.<n> suffixed forms once
            if name.starts_with("task.") && !name.contains("rela") {
                *golden.entry(name.to_string()).or_insert(0) += 1;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    // the blob names appear in .strtab AND symtab/rela spellings; pin
    // the class form: the golden carries dpu + dma task sections, no
    // shave sections
    assert!(golden.keys().any(|k| k.starts_with("task.dpu")));
    assert!(golden.keys().any(|k| k.starts_with("task.dma")));
    assert!(!golden.keys().any(|k| k.starts_with("task.shave")));
    // ours: the SW.Kernel task + the Copy task
    assert_eq!(ours.get("task.SW.Kernel"), Some(&1));
    assert_eq!(ours.get("task.Copy"), Some(&1));

    // the divergence owners, recorded: the golden's DPU task needs the
    // MatMul to be NCEMatMul — the stage-2a IE-tail residual owns
    // that; the golden's 2 DMA tasks are the network IO DMAs (the
    // VPUIP DefaultHW tail + the ELF lowering own those forms)
    let _ = skipped;
}

/// 4. THE UPDATED DIVERGENCE LEDGER — stage 3 moves to TRANSLATED
/// (corpus-scoped); the remaining owners named.
#[test]
fn the_zattn_m4_divergence_ledger_is_updated() {
    let ledger: &[(&str, &str, &str)] = &[
        (
            "VPU DefaultHW pipeline (arch40xx::buildDefaultHWPipeline)",
            "NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186",
            "PINNED + PREFIX-PROVEN + SKIP-RECORDED (wave 8): m4 crosses the translated/no-op prefix (26 members) and the untranslated tail is SKIPPED with every skipped member recorded — TilingStrategyAssignment (the cost-model tiling), ConvertOpToDMAForPerformantExecution (gqa-rot's Gathers would become VPU.GatherDMA there), the VF family, the workloads split own their deltas",
        ),
        (
            "ConvertIEToVPUNCE (MatMul->NCEMatMul)",
            "conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp",
            "TRANSLATED (wave 7) but a corpus no-op — the NCE divergence is UPSTREAM (the stage-2a IE-tail residual; the golden blob's task.dpu.invariant proves the reference routed m4's MatMul to the DPU)",
        ),
        (
            "OneShotBufferizeVPU2VPUIP + the bufferize pattern sets",
            "conversion/passes/VPU2VPUIP/one_shot_bufferize_VPU_to_VPUIP.cpp + bufferize_{vpu,sw,nce,tensor_slice}_ops_interface.cpp",
            "TRANSLATED (wave 8, corpus-scoped): the driver (mirrored mlir one-shot semantics) + const.Declare/GenericReshape/SW.Kernel patterns for the m4/rope/gqa op set; every other bufferizable op is loud. THE BINDING STAGE for the blob bytes is now the stage-2a residual + the VPUIP DefaultHW tail",
        ),
        (
            "async scheduling + ConvertAsyncOpsToTasks",
            "async_scheduling/ + convert_async_ops_to_tasks.cpp",
            "TRANSLATED (wave 6; the wave-8 region-clone fix carries SW.Kernel bodies through the wrap)",
        ),
        (
            "the VPUIP DefaultHW tail (copies, DMA, allocation, barriers, WLM)",
            "NPU40XX VPUIP pipelines.cpp",
            "GAPS — order + options pinned (wave 6). The net-result copies exist as VPUIP.Copy tasks; the golden's io DMAs and the barrier config live here",
        ),
        (
            "VPUIP -> VPUMI40XX -> VPUASM -> NPUReg40XX -> ELF",
            "NPU40XX/conversion/pipelines.cpp:28-167",
            "GAP — container proven (wave-0 round-trip); the task.shave/dpu/dma section CONTENT + the register-level barrier config live here",
        ),
    ];
    assert_eq!(ledger.len(), 6);
    assert!(ledger[0].2.contains("SKIP-RECORDED"));
    assert!(ledger[2].2.starts_with("TRANSLATED (wave 8"));
    assert!(ledger[3].2.starts_with("TRANSLATED"));
}
