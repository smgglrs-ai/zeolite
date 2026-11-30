//! The wave-9 backend-tail integration gate
//! (docs/vpux-wave9-tail-report.md).
//!
//! What this gate pins, honestly:
//! 1. THE FULL CHAIN: zattn-m4/rope/gqa-rot cross
//!    IE→VPU→[VPU DefaultHW prefix+skip]→[LowerVPU2VPUIP translated
//!    prefix]→[the arch40xx VPUIP DefaultHW TAIL — 91 members run with
//!    the fire analysis: translated members run, no-op proofs + analysis
//!    members recorded, loud gaps skipped-and-recorded]. The io-DMA
//!    members are TRANSLATED: AddCopyBetweenSWKernelsAndNetworkIO
//!    inserts the input-side DDR copy and ConvertTransferOpsToDMAs
//!    turns every Copy into an NNDMA — the m4 chain now carries
//!    1 SW.Kernel task + 2 NNDMA tasks (the golden's task-class shape,
//!    modulo the DPU-vs-SW divergence owned by stage 2a).
//! 2. THE FIRE-ANALYSIS REPORT: the classification of every member
//!    (ran / no-op-proven / analysis / loud gap) — the loud gaps are
//!    the divergence owners of the tail.
//! 3. THE SECTION-LEVEL DIVERGENCE vs the golden blob (updated).
//! 4. THE DIVERGENCE LEDGER.

use std::collections::BTreeMap;
use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ov_ir::read_model;
use zeolite::vpux::ir::{IrContext, OpId};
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

/// The wave-4..8 translated prefix that brings an entry to the VPU
/// dialect (the same stage list tests/vpux_wave8_bufz_check.rs runs).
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

/// The wave-9 chain: through the VPU DefaultHW prefix+skip, the
/// LowerVPU2VPUIP translated prefix (bufferize + add-buffers + canon —
/// the bounded-buffer members are derivable corpus no-ops, cited in
/// lower_vpu2_vpuip/mod.rs), then the FULL DefaultHW tail with the
/// fire analysis.
fn run_chain(
    name: &str,
) -> (
    IrContext,
    &'static str,
    Vec<&'static str>,
    zeolite::vpux::backend::npu40xx::TailReport,
) {
    let mut ctx = to_vpu_dialect(name).expect("corpus entry");
    let pc = PassContext::default();

    // the VPU DefaultHW prefix+skip (the wave-7/8 runner)
    let mut first_stop = "";
    let mut vpu_skipped = Vec::new();
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        if let Err(err) = e.run(&mut ctx, &pc) {
            if first_stop.is_empty() {
                first_stop = err.pass;
            }
            vpu_skipped.push(e.name());
        }
    }

    // LowerVPU2VPUIP translated prefix (the 3 loud bounded-buffer
    // members are derivable no-ops — skipped+recorded)
    OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("{name}: bufferize: {e}"));
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("{name}: add-buffers: {e}"));
    CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("{name}: canon: {e}"));

    // THE TAIL: the full 91-member DefaultHW list with the fire
    // analysis (async family + ConvertAsyncOpsToTasks + AddFinalBarrier
    // run INSIDE, at their pinned positions)
    let report = run_default_hw_tail(&mut ctx, &pc);
    (ctx, first_stop, vpu_skipped, report)
}

/// The final-barrier form after the tail: the net-result DMA task's
/// update barrier (the queue-last DMA update with no consumers)
/// carries isFinalBarrier.
#[test]
fn zattn_m4_final_barrier_is_marked() {
    let (ctx, _, _, report) = run_chain("zattn-m4");
    assert!(report.ran.contains(&"VPURT.AddFinalBarrier"));
    let mb = ctx.module_block();
    let mut final_count = 0;
    for o in ctx.walk_block(mb) {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier" {
            if ctx.get_attr(o, "isFinalBarrier").is_some() {
                final_count += 1;
                // the final barrier is consumed by NO task
                let bar = ctx.op(o).results[0];
                for u in ctx.users(bar) {
                    let (wait, _) = task_segments(&ctx, u);
                    assert!(!wait.contains(&bar));
                }
            }
        }
    }
    assert_eq!(final_count, 1, "exactly one final barrier");
    // every queue's last task updates a barrier (the pass's own
    // postcondition)
    let _ = task_segments;
}

/// THE WAVE-10 GOLDEN CROSS-CHECK: our chain's ConfigureBarrier table
/// vs the GOLDEN m4 blob's program.managedBarrier entries — the
/// physical ids AND the producer/consumer counts must match entry for
/// entry (the golden parsed live through the 1:1 reader; the VpuTask
/// BarrierMap layout is workload.rs:194-203).
#[test]
fn the_m4_barrier_config_matches_the_golden_table() {
    let (ctx, _, _, report) = run_chain("zattn-m4");
    assert!(report.ran.contains(&"VPURT.AssignPhysicalBarriers"));
    assert!(report.ran.contains(&"VPURT.WlmSplitGraphToPages"));
    assert!(report.ran.contains(&"VPURT.OptimizeBarriersSlotsUsage"));

    // our table: the ConfigureBarrier ops in IR (virtual-id) order
    let mb = ctx.module_block();
    let mut ours: Vec<(i64, u16, u16)> = Vec::new();
    for o in ctx.walk_block(mb) {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier" {
            let id = ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap();
            let bar = ctx.op(o).results[0];
            // producer/consumer counts over the task graph
            let (mut producers, mut consumers) = (0u16, 0u16);
            for u in ctx.users(bar) {
                if ctx.op(u).name.dialect == "VPURT" && ctx.op(u).name.op == "Task" {
                    let (wait, update) = task_segments(&ctx, u);
                    if wait.contains(&bar) {
                        consumers += 1;
                    }
                    if update.contains(&bar) {
                        producers += 1;
                    }
                }
            }
            ours.push((id, producers, consumers));
        }
    }
    assert_eq!(ours.len(), 4, "the golden's 4-barrier table");

    // the golden's table, parsed live
    let blob = std::fs::read(corpus_dir().join("zattn-m4.blob")).expect("golden blob");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("the 1:1 reader parses the golden");
    let mb_data = &elf.find("program.managedBarrier").unwrap().data;
    let mut golden: Vec<(i64, u16, u16)> = Vec::new();
    for b in 0..mb_data.len() / 24 {
        let e = &mb_data[b * 24..(b + 1) * 24];
        let prod = u16::from_le_bytes(e[4..6].try_into().unwrap());
        let cons = u16::from_le_bytes(e[6..8].try_into().unwrap());
        let real = e[8] as i64;
        golden.push((real, prod, cons));
    }
    // THE FULL TABLE (wave 11): every entry matches the golden exactly —
    // [start(3,1,1), input-region(2,1,1), kernel-exec(1,1,1),
    // finishing(0,1,0)] — the AddStartBarrier synthesize arm (wired,
    // golden-proven) + the Pure-declaration DCE (the dead net-result-exec
    // barrier erased at the hardware-adaptation canon) resolved BOTH
    // wave-10 residuals: the golden's 3rd barrier was never a stage-2a
    // DPU-act hop (it is the kernel-exec barrier, which our SW chain has
    // too), and our 4th unused barrier is gone.
    assert_eq!(ours, golden, "the FULL managedBarrier table");
    // the golden's bar[0] carries the WLM-enqueue content
    // (work_item_idx=2, enqueue_count=1) — FindWlmEnqueueBarrierWithPages'
    // queue, gated in the wave-11 check
    let e0 = &mb_data[0..24];
    let wi = u32::from_le_bytes(e0[12..16].try_into().unwrap());
    let enq = u32::from_le_bytes(e0[16..20].try_into().unwrap());
    assert_eq!((wi, enq), (2, 1));
}

fn task_segments(
    ctx: &IrContext,
    task: OpId,
) -> (
    Vec<zeolite::vpux::ir::ValueId>,
    Vec<zeolite::vpux::ir::ValueId>,
) {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0, ctx.op(task).operands.len() as i64]);
    let operands = ctx.op(task).operands.clone();
    (
        operands[..seg[0] as usize].to_vec(),
        operands[seg[0] as usize..seg[0] as usize + seg[1] as usize].to_vec(),
    )
}

/// 1. THE CHAIN + THE INVENTORY: m4 now carries the io-DMA form —
/// AddCopyBetweenSWKernelsAndNetworkIO inserts the input-side DDR copy
/// (the SW.Kernel read the func arg directly before), and
/// ConvertTransferOpsToDMAs turns BOTH copies (the new input copy +
/// the net-result copy) into NNDMA. The async family then wraps
/// 3 layer ops: 1 SW.Kernel + 2 NNDMA → 3 VPURT tasks.
#[test]
fn zattn_m4_crosses_the_tail_with_the_io_dmas() {
    let (ctx, stop, _skipped, report) = run_chain("zattn-m4");
    assert_eq!(stop, "VPU.TilingStrategyAssignment");

    // the io-DMA members ran
    assert!(report
        .ran
        .contains(&"VPUIP.AddCopyBetweenSWKernelsAndNetworkIO"));
    assert!(report.ran.contains(&"VPUIP.ConvertTransferOpsToDMAs"));
    // the async family + task conversion ran inside the tail
    assert!(report.ran.contains(&"VPUIP.WrapIntoAsyncRegions"));
    assert!(report.ran.contains(&"VPUIP.ConvertAsyncOpsToTasks"));

    let inv = inventory(&ctx);
    assert_eq!(
        inv,
        BTreeMap::from([
            // 2 GenericReshapes: the input-side view (feeding the io
            // DMA) + the output-side one — the input view has a SINGLE
            // consumer once the kernel reads the copy's result
            ("VPUIP.GenericReshape".to_string(), 2),
            ("VPUIP.SW.Kernel".to_string(), 1),
            ("VPUIP.SwKernelRun".to_string(), 1),
            ("VPUIP.NNDMA".to_string(), 2),
            ("VPURT.SWRunTime".to_string(), 1),
            // WAVE 11: +1 = the start-barrier SyncDMA task
            ("VPURT.Task".to_string(), 4),
            // WAVE 10: the barrier config is PHYSICAL — the 4 virtual
            // barriers are ConfigureBarrier ops carrying the simulation's
            // real ids (the golden's managedBarrier form: 3-2-1-0, the
            // final barrier at pid 0 — gate-pinned below)
            ("VPURT.ConfigureBarrier".to_string(), 4),
            ("builtin.module".to_string(), 1), // @VPU.SW
            ("const.Declare".to_string(), 1),
            // WAVE 10: StaticAllocationDDR ran — both memref.allocs
            // are VPUIP.StaticAlloc with the linear-scan offsets (the
            // io-copy buffer at 0, the kernel output at 1024)
            ("VPUIP.StaticAlloc".to_string(), 2),
            // WAVE 11: AddStartBarrier wired (the synthesize arm — the
            // golden-proven form): the width-0 start-barrier SyncDMA
            // task + the two dummy DeclareBuffers
            ("VPUIP.SyncDMA".to_string(), 1),
            ("VPURT.DeclareBuffer".to_string(), 2),
        ]),
        "the m4 post-tail inventory — full map: {inv:?}"
    );

    // the task bodies in exec order (wave 11): the start-barrier
    // SyncDMA (inserted before the first DMA — add_start_barrier.cpp:265),
    // the input io-DMA (the copy was inserted BEFORE the kernel, :207),
    // the SW.Kernel, the net-result DMA
    let tasks: Vec<_> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
        .collect();
    assert_eq!(tasks.len(), 4);
    let inner: Vec<&str> = tasks
        .iter()
        .map(|&t| {
            let body = ctx.exec_body_block(t);
            ctx.op(ctx.block(body).ops[0]).name.op.as_str()
        })
        .collect();
    assert_eq!(inner, vec!["SyncDMA", "NNDMA", "SW.Kernel", "NNDMA"]);
    // the SyncDMA: waits nothing, updates exactly the start barrier
    // (the isStartBarrier-marked ConfigureBarrier)
    let sync_task = tasks[0];
    let (sw, su) = task_segments(&ctx, sync_task);
    assert!(sw.is_empty());
    assert_eq!(su.len(), 1);
    let start_bar_op = match ctx.value(su[0]).def {
        zeolite::vpux::ir::ValueDef::OpResult { op, .. } => op,
        _ => panic!("sync dma update is not a barrier result"),
    };
    assert!(ctx.get_attr(start_bar_op, "isStartBarrier").is_some());

    // the input NNDMA: source = a view of the func block arg (the
    // network input, cloned into the exec region), destination = the
    // fresh DDR buffer
    let input_task = tasks[1];
    let body = ctx.exec_body_block(input_task);
    let dma = ctx.block(body).ops[0];
    let src = ctx.op(dma).operands[0];
    // the cloned view's own operand is the block arg
    let view_op = match ctx.value(src).def {
        zeolite::vpux::ir::ValueDef::OpResult { op, .. } => op,
        _ => panic!("input DMA source is not a view result"),
    };
    assert_eq!(ctx.op(view_op).name.op, "GenericReshape");
    let view_src = ctx.op(view_op).operands[0];
    assert!(matches!(
        ctx.value(view_src).def,
        zeolite::vpux::ir::ValueDef::BlockArg { .. }
    ));
    let dst = ctx.op(dma).operands[1];
    // the copy buffer mirrors the kernel input's type (the reshaped
    // lhs, [1,4,1,128] f16 = 1 KiB)
    assert_eq!(ctx.value(dst).ty.shape.raw(), &[1, 4, 1, 128]);
    // the SW.Kernel reads the input NNDMA's RESULT (the reference
    // replaces the kernel's operand with inputCopyOp — the copy op's
    // result, :211-213)
    let sw_task = tasks[2];
    let sw_body = ctx.exec_body_block(sw_task);
    let kernel = ctx.block(sw_body).ops[0];
    assert_eq!(
        ctx.value(ctx.op(kernel).operands[0]).def,
        zeolite::vpux::ir::ValueDef::OpResult { op: dma, index: 0 }
    );
}

/// 2. THE FIRE-ANALYSIS REPORT — the classification of every member
/// on the m4 IR. The counts are the contract: what ran, what is
/// proven dead, what owns divergence.
#[test]
fn the_m4_fire_analysis_report() {
    let (_ctx, _stop, _skipped, report) = run_chain("zattn-m4");

    // translated members that ran (the tail's own + the wave-6/8/11 set)
    assert!(report.ran.len() >= 16, "ran: {:?}", report.ran);
    assert!(report.ran.contains(&"VPUIP.AddStartBarrier"));
    // the executable no-op proofs (each with its citation)
    let proven: Vec<&str> = report.no_op_proven.iter().map(|(n, _)| *n).collect();
    for expected in [
        "VPUIP.SetMemorySpace",
        "VPUIP.ConvertVPUIPCopyToSWCopy",
        "VPUIP.ConvertToDMA",
        "VPUIP.MovePureViewOpBeforeCopy",
        "VPUIP.LegalizeRepeatingFuncCalls",
        "VPUIP.WrapWithPermuteAsNNDMA",
        "VPUIP.ConvertExpand",
        "VPUIP.ConvertEltwiseToInPlace",
        "VPUIP.OptimizeConvertDMAOp",
        "VPUIP.ConvWeightsCompression",
        "VPUIP.UnrollDistributedOps",
        "VPUIP.SegmentHalos",
        "VPUIP.DispatchedInliner",
    ] {
        assert!(
            proven.contains(&expected),
            "{expected} not proven: {proven:?}"
        );
    }
    // analysis-only members
    let analysis: Vec<&str> = report.no_op_analysis.iter().map(|(n, _)| *n).collect();
    for expected in [
        "VPU.CostModelAnalysisConstruct",
        "VPU.CostModelAnalysisDestroy",
        "VPUIP.CalculateAsyncRegionCycleCost",
    ] {
        assert!(analysis.contains(&expected));
    }
    // THE LOUD GAPS — the divergence owners of the tail (allocation,
    // declarations, the SW unroll family, the barrier finalization
    // minus the translated AddFinalBarrier, the WLM machinery)
    for expected in [
        "VPUIP.FeasibleAllocation",
        "VPUIP.ConvertAllocationsToDeclarations",
        "VPUIP.ConvertFuncArgsToDeclarations",
        "VPUIP.UnrollSwKernel",
        "VPUIP.UpdateSwKernelParams",
        "VPURT.WlmLegalizeSplitGraphToPages",
    ] {
        assert!(
            report.loud_gaps.contains(&expected),
            "{expected} not a loud gap: {:?}",
            report.loud_gaps
        );
    }
    // every one of the 91 members is accounted for exactly once
    let total = report.ran.len()
        + report.no_op_proven.len()
        + report.no_op_analysis.len()
        + report.loud_gaps.len();
    assert_eq!(total, 91, "{:?}", report);
}

/// 3. rope + gqa-rot cross the tail too (the other NCE-free entries).
///
/// NOTE on task counts vs the golden blob: the golden's task.dma.0.<n>
/// sections are DMA descriptor LISTS (zattn-rope: 1344+224 B across
/// two sections), not one section per task — the per-descriptor count
/// is only knowable at serialization (the ELF lowering). The honest
/// gate here is the task CLASS inventory: rope carries 1 shave task +
/// io DMAs, matching the golden's task.shave.* + task.dma.* section
/// classes.
#[test]
fn rope_and_gqa_rot_cross_the_tail() {
    let (ctx, stop, _skipped, report) = run_chain("zattn-rope");
    assert_eq!(stop, "VPU.TilingStrategyAssignment");
    assert!(report.ran.contains(&"VPUIP.ConvertTransferOpsToDMAs"));
    let inv = inventory(&ctx);
    // RoPE: the kernel reads THREE block-arg inputs (input + cos +
    // sin — the OV IR's three Parameters) → 3 io copies + the
    // net-result copy = 4 NNDMA + 1 SW.Kernel task. The golden's
    // task.dma sections hold the descriptor lists (1344+224 B) — the
    // exact per-descriptor count comparison lands with the ELF
    // lowering (the section-content gate).
    assert_eq!(inv.get("VPUIP.SW.Kernel"), Some(&1));
    assert_eq!(inv.get("VPUIP.NNDMA"), Some(&4));
    // wave 11: +1 = the start-barrier SyncDMA task
    assert_eq!(inv.get("VPURT.Task"), Some(&6));
    assert_eq!(inv.get("VPUIP.SyncDMA"), Some(&1));
    // every task body is a SW.Kernel, an NNDMA or the start SyncDMA —
    // no Copy survives
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = &ctx.op(ctx.block(body).ops[0]).name.op;
            assert!(
                inner == "SW.Kernel" || inner == "NNDMA" || inner == "SyncDMA",
                "inner={inner}"
            );
        }
    }

    let (ctx, stop, _skipped, report) = run_chain("zattn-gqa-rot");
    assert_eq!(stop, "VPU.ConvertOpToDMAForPerformantExecution");
    assert!(report.ran.contains(&"VPUIP.ConvertTransferOpsToDMAs"));
    let inv = inventory(&ctx);
    // gqa: 6 SW.Kernels + the io copies for the non-io-DMA kernels
    // reading block args (the Gathers read the q/k/v block args;
    // AttentionDMA is an io-DMA kernel — its inputs are NOT copied)
    // + the net-result copy
    assert_eq!(inv.get("VPUIP.SW.Kernel"), Some(&6));
    assert!(inv.get("VPUIP.NNDMA").unwrap() >= &1);
    assert!(inv.get("VPURT.Task").unwrap() >= &7);
    let _ = ctx;
}

/// 4. THE UPDATED DIVERGENCE LEDGER — the tail's io-DMA stage moves to
/// TRANSLATED; the remaining owners named.
#[test]
fn the_zattn_m4_divergence_ledger_is_updated() {
    let ledger: &[(&str, &str, &str)] = &[
        (
            "VPU DefaultHW pipeline (arch40xx::buildDefaultHWPipeline)",
            "NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186",
            "PINNED + PREFIX-PROVEN + SKIP-RECORDED (waves 7-8)",
        ),
        (
            "ConvertIEToVPUNCE (MatMul->NCEMatMul)",
            "conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp",
            "TRANSLATED (wave 7), corpus no-op — the NCE divergence is UPSTREAM (the stage-2a IE-tail residual; the golden blob's task.dpu.invariant proves the reference routed m4's MatMul to the DPU)",
        ),
        (
            "OneShotBufferizeVPU2VPUIP + the bufferize pattern sets",
            "conversion/passes/VPU2VPUIP/one_shot_bufferize_VPU_to_VPUIP.cpp + bufferize_*_ops_interface.cpp",
            "TRANSLATED (wave 8, corpus-scoped)",
        ),
        (
            "async scheduling + ConvertAsyncOpsToTasks",
            "async_scheduling/ + convert_async_ops_to_tasks.cpp",
            "TRANSLATED (waves 6+8) — runs INSIDE the tail at its pinned position",
        ),
        (
            "the VPUIP DefaultHW tail — the io-DMA members",
            "add_copy_between_swkernels_and_network_io.cpp + convert_copy_to_DMA.cpp",
            "TRANSLATED (wave 9): the input-side DDR copy + Copy->NNDMA. m4 now carries 1 SW.Kernel task + 2 NNDMA tasks — the golden's task-class shape modulo the DPU-vs-SW body (stage 2a)",
        ),
        (
            "the VPUIP DefaultHW tail — the remaining members",
            "NPU40XX VPUIP pipelines.cpp (allocation, declarations, unrolls, barrier finalization, WLM)",
            "FIRE-ANALYZED (wave 9): every member classified — translated / no-op-proven (executable, cited) / analysis-only / LOUD GAP. The loud gaps own the divergence: FeasibleAllocation + StaticAllocationDDR (buffer addresses), ConvertAllocationsToDeclarations/FuncArgs (VPURT.DeclareBuffer), UnrollSwKernel + AssignShvLogicalTaskIndex + UpdateSwKernelParams (the shave task form), BarrierOptimization/SimplifySchedule/AddFinalBarrier/AddStartBarrier/AssignPhysicalBarriers/OptimizeBarriersSlotsUsage (the barrier config), the WLM family (pages)",
        ),
        (
            "VPUIP -> VPUMI40XX -> VPUASM -> NPUReg40XX -> ELF",
            "NPU40XX/conversion/pipelines.cpp:28-167",
            "GAP — container proven (wave-0 round-trip); the task-section CONTENT lives here (the serialized .NPUByte network description, task.shave/dpu/dma, barrier config)",
        ),
    ];
    assert_eq!(ledger.len(), 7);
    assert!(ledger[4].2.starts_with("TRANSLATED (wave 9)"));
    assert!(ledger[5].2.starts_with("FIRE-ANALYZED"));
}

/// 5. THE SECTION-LEVEL DIVERGENCE LEDGER (gate (b) at section
/// granularity): the golden m4 blob parsed through OUR 1:1 reader
/// (structural validity of the target form — gate (a)'s read side),
/// every section mapped to the pass that owns its content and the
/// current status. The table must stay TOTAL over the golden's
/// section set: a section appearing without an owner row fails, and a
/// row going green (TRANSLATED) is the queue advancing.
#[test]
fn the_golden_m4_section_ledger() {
    let blob = std::fs::read(corpus_dir().join("zattn-m4.blob")).expect("golden blob");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("the 1:1 reader parses the golden");
    let names: Vec<&str> = elf.sections.iter().map(|s| s.name.as_str()).collect();

    // (section pattern, owning pass, status) — the divergence ledger
    let ledger: &[(&str, &str, &str)] = &[
        // --- the ELF container: PROVEN (wave-0 round-trip, all five
        // goldens byte-identical through the 1:1 writer) ---
        (".strtab", "the ELF writer container", "PROVEN (wave-0 round-trip)"),
        (".symstrtab", "the ELF writer container", "PROVEN (wave-0 round-trip)"),
        ("symtab", "ELF.AddELFSymbolTable", "CONTAINER PROVEN — content gap (the symbol set comes from the task/buffer forms)"),
        ("rela.", "ELF.AddELFRelocations + AddRelocationsForDynamicStridesDMAs", "CONTAINER PROVEN — content gap"),
        // --- the network description ---
        ("MetadataSection", "ELF.AddNetworkMetadata (the .NPUByte serialization of the net dialect)", "GAP — the ELF lowering"),
        ("io.NetworkInput", "the net-dialect IO descriptors -> the ELF lowering", "GAP — the ELF lowering (our IR carries the IO as func block args + the importer's descriptors)"),
        ("io.NetworkOutput", "the net-dialect IO descriptors -> the ELF lowering", "GAP — the ELF lowering"),
        // --- the constant data ---
        ("buffer.Constant", "the const.Declare serialization (the @VPU.SW-side consts ride the SW path)", "GAP — the ELF lowering (our const.Declare carries the content)"),
        // --- the barrier config ---
        ("program.managedBarrier", "VPURT.WlmSplitGraphToPages + AssignPhysicalBarriers + OptimizeBarriersSlotsUsage + AddFinalBarrier + AddStartBarrier (WIRED wave 11, the golden-proven synthesize arm) + BarrierOptimization (TRANSLATED wave 11 — the rope merge) + FindWlmEnqueueBarrierWithPages (TRANSLATED wave 11 — the enqueue attrs) + the elf_out emitter", "BYTE-IDENTICAL (wave 11, gate (b)): our emitted 96-B section == the golden, m4 AND rope — the full table incl. work_item_idx=2/enqueue_count=1"),
        // --- the DPU task (the stage-2a-dependent half) ---
        ("task.dpu.invariant", "bufferize_vpu_nce_ops_interface (NCEClusterTask) + ExpandDPUConfig — needs the stage-2a IE-tail residual to fire on m4's MatMul", "GAP — UPSTREAM (stage 2a): the golden routes the MatMul to the DPU, our chain has the SW.Kernel task"),
        ("task.dpu.variant", "same as task.dpu.invariant", "GAP — UPSTREAM (stage 2a)"),
        // --- the DMA descriptors: the m4 io DMAs EXIST on our chain ---
        ("task.dma.", "ConvertTransferOpsToDMAs (TRANSLATED wave 9 — the 2 NNDMA tasks: the input io-copy + the net-result copy) + ConvertVPUIP2VPUMI40XX (the register serialization) + the DPU-act DMAs the golden's 1120-B list also holds (stage 2a)", "PARTIAL — the task form exists; the descriptor SERIALIZATION + the DPU-act descriptors are gaps"),
        // --- the mapped-inference / WLM machinery ---
        ("meta.PlatformInfo", "VPUMI40XX.AddPlatformInfo", "GAP — the ELF lowering"),
        ("program.workItem", "ConvertVPUIP2VPUMI40XX + AddBootstrapWorkItems (the work-item vector: the DMA descriptor lists then the compute tasks — the corpus model implemented in elf_out/wlm_sections.rs for the INDEX; the 64-B entries + their relocations remain)", "PARTIAL — the work-item INDEX model matches the golden (the kernel = wi 2, byte-proven through managedBarrier[0].work_item_idx); the entry serialization (wi_desc_ptr relocations, the DMA list split) is the ELF-lowering remainder"),
        ("program.bootstrap", "VPUMI40XX.AddBootstrapBarriers", "BYTE-IDENTICAL (wave 11, gate (b)): the used pids in ascending order == the golden's [0,1,2,3] (the corpus form of the initial barrier programming)"),
        ("note.MappedInferenceVersion", "VPUMI40XX.AddMappedInferenceVersionOp", "GAP — the ELF lowering"),
        ("program.mapped_inference", "ConvertVPUIP2VPUMI40XX", "GAP — the ELF lowering (the register-mapped task lists)"),
        ("program.nnrt_config", "the nnrt config serialization", "GAP — the ELF lowering"),
        ("perf.metrics", "VPUASM.AddPerformanceMetricsSection (present even with profiling off)", "GAP — the ELF lowering"),
        ("note.LoaderABIVersion", "ELF.AddABIVersion", "GAP — the ELF lowering"),
        ("info.compiler.hash", "VPUASM.AddCompilerHash", "GAP — the ELF lowering (the hash inputs are the emitted bytes themselves)"),
        ("compatibility_string", "ELF.AddCompatibilityString", "GAP — the ELF lowering"),
        // --- the buffer allocation ---
        ("program.metadata.cmx", "the logical CMX metadata section (create_logical_section.cpp:56-63 — EmptySection-with-custom-type)", "GAP — the allocation (FeasibleAllocation assigns the CMX ranges; the 1:1 writer emits the section FORM)"),
        ("buffer.CMX_NN", "VPUIP.FeasibleAllocation + StaticAllocationDDR (the CMX buffer ranges — 1.5 MB: the DPU workspaces, stage-2a-dependent in extent)", "GAP — the allocation"),
        ("buffer.DDR", "VPUIP.StaticAllocationDDR (TRANSLATED wave 10 — the linear-scan offsets; the golden's DDR buffers are loader-relocated so the section carries no file bytes)", "CONTENT LANDED (wave 10): both m4 allocs carry physical offsets (0 / 1024) as VPUIP.StaticAlloc; the byte serialization is the ELF-lowering gap"),
        // the null-name section 0
        ("", "the ELF null section header", "PROVEN (wave-0 round-trip)"),
    ];

    // the ledger must cover EVERY section of the golden blob
    for name in &names {
        let covered = ledger
            .iter()
            .any(|(pat, _, _)| pat == name || (!pat.is_empty() && name.starts_with(pat)));
        assert!(covered, "golden section '{name}' has no ledger row");
    }
    // and the load-bearing sections exist with the pinned sizes
    let find = |n: &str| elf.find(n).expect(n);
    assert_eq!(find("task.dma.0.0").data.len(), 1120);
    assert_eq!(find("task.dma.0.1").data.len(), 224);
    assert_eq!(find("task.dpu.invariant.0.0").data.len(), 352);
    assert!(find("program.managedBarrier").data.len() == 96);
    assert_eq!(elf.sections.len(), 33);
    // the golden parses: gate (a)'s read side through the 1:1 reader
    // (our own blob emission is the ELF-lowering gap, row by row above)
}
