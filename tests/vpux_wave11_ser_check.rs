//! The wave-11 SERIALIZATION session gate
//! (docs/vpux-wave11-ser-report.md): the AddStartBarrier wiring (the
//! golden-byte-proven synthesize arm), the Pure-declaration DCE, and
//! the WLM-enqueue remainder (FindWlmEnqueueBarrierWithPages).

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
use zeolite::vpux::ir::{IrContext, OpId, ValueId};

fn task_segments(ctx: &IrContext, task: OpId) -> (Vec<ValueId>, Vec<ValueId>) {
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

/// THE WAVE-11 ENQUEUE GATE: after the tail, m4's SW task carries the
/// START barrier as its enqueue barrier (the golden's
/// managedBarrier[0].work_item_idx=2/enqueue_count=1 content at IR
/// level), the DMA tasks carry none (bootstrap), and the rope golden's
/// table matches entry for entry (the shave-path entry — the same
/// 4-barrier form as m4).
#[test]
fn the_wlm_enqueue_attrs_match_the_golden_form() {
    let (ctx, _, _, report) = run_chain("zattn-m4");
    assert!(report.ran.contains(&"VPURT.FindWlmEnqueueBarrierWithPages"));
    assert!(report.ran.contains(&"VPUIP.AddStartBarrier"));

    let tasks: Vec<_> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
        .collect();
    assert_eq!(tasks.len(), 4);
    let mut sw_enq = 0;
    for &t in &tasks {
        let body = ctx.exec_body_block(t);
        let inner = ctx.op(ctx.block(body).ops[0]).name.op.as_str();
        let enq = ctx.get_attr(t, "enqueueBarrier").and_then(|a| a.as_int());
        match inner {
            "SyncDMA" | "NNDMA" => assert!(
                enq.is_none(),
                "DMA task {inner} must enqueue at bootstrap (no barrier)"
            ),
            "SW.Kernel" => {
                let enq = enq.expect("the kernel has an enqueue barrier");
                let bar_op = zeolite::vpux::ir::OpId(enq as u32);
                assert!(
                    ctx.get_attr(bar_op, "isStartBarrier").is_some(),
                    "the kernel's enqueue barrier is the START barrier"
                );
                sw_enq += 1;
            }
            other => panic!("unexpected task {other}"),
        }
    }
    assert_eq!(sw_enq, 1);

    // the START barrier's descriptor consumers are exactly the input
    // NNDMA (the wait append) — the enqueue consumption does not count
    let mut start_consumers = 0;
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.dialect == "VPURT"
            && ctx.op(o).name.op == "ConfigureBarrier"
            && ctx.get_attr(o, "isStartBarrier").is_some()
        {
            let bar = ctx.op(o).results[0];
            for u in ctx.users(bar) {
                let (wait, _) = task_segments(&ctx, u);
                if wait.contains(&bar) {
                    start_consumers += 1;
                }
            }
        }
    }
    assert_eq!(
        start_consumers, 1,
        "the first input DMA waits the start barrier"
    );
}

/// THE ROPE GOLDEN TABLE — the shave-path entry carries the IDENTICAL
/// 4-entry managedBarrier form; our chain reproduces it entry for entry
/// (the same full-match gate the m4 table got in wave 11).
#[test]
fn the_rope_barrier_config_matches_the_golden_table() {
    let (ctx, _, _, _) = run_chain("zattn-rope");
    let mb = ctx.module_block();
    let mut ours: Vec<(i64, u16, u16)> = Vec::new();
    for o in ctx.walk_block(mb) {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier" {
            let id = ctx.get_attr(o, "id").and_then(|a| a.as_int()).unwrap();
            let bar = ctx.op(o).results[0];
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
    assert_eq!(ours.len(), 4, "the rope golden's 4-barrier table");

    let blob = std::fs::read(corpus_dir().join("zattn-rope.blob")).expect("golden blob");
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
    assert_eq!(ours, golden, "the FULL rope managedBarrier table");
    // the shave-path golden's bar[0] carries the same enqueue content
    let e0 = &mb_data[0..24];
    let wi = u32::from_le_bytes(e0[12..16].try_into().unwrap());
    let enq = u32::from_le_bytes(e0[16..20].try_into().unwrap());
    assert_eq!((wi, enq), (2, 1));
}

/// GATE (b), THE FIRST BYTE-LEVEL ROWS: our emitted
/// program.managedBarrier (96 B) and program.bootstrap (16 B) vs the
/// golden m4 blob — section content byte-identical.
#[test]
fn the_wlm_sections_are_byte_identical_to_the_golden() {
    for entry in ["zattn-m4", "zattn-rope"] {
        let (ctx, _, _, _) = run_chain(entry);
        let blob = std::fs::read(corpus_dir().join(format!("{entry}.blob"))).expect("golden");
        let elf = zeolite::elf::ElfFile::parse(&blob).expect("the 1:1 reader");

        let ours = zeolite::vpux::elf_out::wlm_sections::emit_managed_barrier_section(&ctx);
        let golden = &elf.find("program.managedBarrier").unwrap().data;
        assert_eq!(
            ours, *golden,
            "{entry}: program.managedBarrier must be byte-identical"
        );

        let ours = zeolite::vpux::elf_out::wlm_sections::emit_bootstrap_section(&ctx);
        let golden = &elf.find("program.bootstrap").unwrap().data;
        assert_eq!(
            ours, *golden,
            "{entry}: program.bootstrap must be byte-identical"
        );
    }
}
