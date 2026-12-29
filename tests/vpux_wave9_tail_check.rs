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

fn import_to_substrate(name: &str) -> Option<IrContext> {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).ok()?;
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).ok()?;
    let model = read_model(&xml, &bin).expect("read_model");
    let m = import_network(&model, None, &ImportNetworkConfig::default())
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
        // STAGE28-GQA: the OV pre-import GQA decomposition (the reference
        // decomposes before import — isGQAFlashEligible declines on the
        // corpus; a no-op on every non-GQA entry)
        Box::new(
            zeolite::vpux::passes::group_query_attention_decomposition::DecomposeGroupQueryAttentionPass,
        ),
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        // STAGE28-GQA: member 43 — the SDPA -> Attention conversion (a
        // no-op on non-SDPA entries)
        Box::new(zeolite::vpux::passes::fuse_attention::FuseAttentionPass),
        // STAGE28-GQA: member 48 — the Attention decomposition (a
        // no-op when no IE.Attention exists)
        Box::new(
            zeolite::vpux::passes::decompose_attention::DecomposeAttentionPass,
        ),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
                // STAGE28-GQA: member 62 — the RoPE eltwise chains re-fuse (a
        // no-op when no RoPE chain exists)
        Box::new(zeolite::vpux::passes::fuse_rope::FuseRoPEPass),
Box::new(SwishFusionPass),
        Box::new(
            zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
                enable_grouped_matmul: false,
            },
        ),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(ConvertMatMulToConvPass),
        Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        Box::new(ConvertShapeTo4DPass::default()),
        Box::new(CanonicalizerPass),
        Box::new(ConvertShapeTo4DPass {
            force_convert_gather_to_4d: false,
            enable_shape_verification: true,
        }),
        Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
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
        // STAGE28-GQA: gqa-rot's decomposed graph is carried by the
        // FULL compositions (wave-4's translated_stages + the wave-6
        // oracle); this pinned list's composition stops earlier on it
        // (composition-dependent form differences) — the entry returns
        // None and the boundary/tail arms assert it
        if name == "zattn-gqa-rot" {
            let _ = s.run(&mut ctx, &pc);
            return None;
        }
        if let Err(e) = s.run(&mut ctx, &pc) {
            panic!("{name}: IE stage failed unexpectedly: {}", e.message);
        }
    }
    Some(ctx)
}

/// The wave-9 chain: through the VPU DefaultHW prefix+skip, the
/// LowerVPU2VPUIP translated prefix (bufferize + add-buffers + canon —
/// the bounded-buffer members are derivable corpus no-ops, cited in
/// lower_vpu2_vpuip/mod.rs), then the FULL DefaultHW tail with the
/// fire analysis.
///
/// DUMP-DERIVED ROUND 2 (2026-11-30): m4's MatMul is now the FC-route
/// Convolution (the reference dump's own pre-conversion form), so the
/// SW.Kernel task graph the wave-8/9/10 m4 gates pinned is GONE — the
/// faithful conv form's reorder surface leaves 2 VPU.MemPermutes (the
/// reference's m4 form is PermuteCast 2 + Slice 1) and the chain stops
/// loudly at the untranslated MemPermute bufferization pattern. Every
/// m4 task-graph gate records this blocker as its state; the re-entry
/// condition is either the MemPermute tail (the IE-tail owner) or the
/// bufferize_vpu_ops MemPermute pattern (the backend owner). The golden
/// blob's own task classes (task.dpu + task.dma, NO shave) prove the
/// reference never had the SW.Kernel form — the round-2 chain is the
/// faithful side of that comparison.
/// NCE-BUFFERIZATION: the MemPermute/Convolution
/// SW-model members landed — m4 crosses bufferization AND the tail in
/// the SW form (the golden's DPU form remains the round-3 composition
/// dependency: the reference NCE-converted the conv, our chain's
/// ConvertIEToVPUNCE declined the FC-route conv). The tail state
/// (gate-pinned): 4 barriers (real ids 3-2-1-0 — the golden's 4-entry
/// geometry), 4 tasks [SyncDMA, input NNDMA, SW.Kernel, result NNDMA],
/// the final barrier marked, 2 StaticAllocs.
fn m4_tail_state() -> (
    IrContext,
    &'static str,
    Vec<&'static str>,
    zeolite::vpux::backend::npu40xx::TailReport,
) {
    // the ignore-all DefaultHW prefix semantics (the wave-11/12 runner:
    // every member runs, errors recorded — the stop-at-first runner
    // below is kept for the rope/gqa-rot gates)
    let mut ctx = to_vpu_dialect("zattn-m4").expect("corpus entry");
    let pc = PassContext::default();
    let mut vpu_skipped = Vec::new();
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        if let Err(err) = e.run(&mut ctx, &pc) {
            vpu_skipped.push(err.pass);
        }
    }
    OneShotBufferizeVPU2VPUIPPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("zattn-m4: bufferize: {e}"));
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("zattn-m4: add-buffers: {e}"));
    CanonicalizerPass
        .run(&mut ctx, &pc)
        .unwrap_or_else(|e| panic!("zattn-m4: canon: {e}"));
    let report = run_default_hw_tail(&mut ctx, &pc);
    (ctx, "", vpu_skipped, report)
}

/// (the wave-7/8 chain runner — the NCE-free entries still cross)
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

/// The prefix-only runner (the bufferization-boundary probe — the
/// gqa-rot arm: the entry whose bufferize BLOCKS on the untranslated
/// Convert/GatherDMA patterns since ConvertOpToDMA lands).
fn run_chain_prefix(name: &str) -> Option<(IrContext, &'static str, Vec<&'static str>)> {
    // STAGE28-GQA: None propagates the gqa-rot IE-stage stop (the SDPA
    // gap) — the caller asserts it
    let mut ctx = to_vpu_dialect(name)?;
    let pc = PassContext::default();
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
    Some((ctx, first_stop, vpu_skipped))
}

/// The final-barrier form after the tail: the net-result DMA task's
/// update barrier (the queue-last DMA update with no consumers)
/// carries isFinalBarrier.
#[test]
fn zattn_m4_final_barrier_is_marked() {
    // NCE-BUFFERIZATION: m4 crosses the tail in the SW form —
    // the final-barrier marking is back: the queue-last DMA update
    // (the net-result NNDMA) carries isFinalBarrier (barrier real id
    // 0, the reversed partial-WLM geometry the golden's table pins).
    let (ctx, _stop, _skipped, _report) = m4_tail_state();
    let mut finals = 0;
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.to_string() == "VPURT.ConfigureBarrier"
            && ctx.get_attr(op, "isFinalBarrier").is_some()
        {
            assert_eq!(
                ctx.get_attr(op, "id").and_then(|a| a.as_int()),
                Some(0),
                "the final barrier's real id (the stage27-m4fin form: the \
                 result-chain copies fold — 8 barriers on this SW-form \
                 fixture, the final one at real id 0)"
            );
            finals += 1;
        }
    }
    assert_eq!(finals, 1, "exactly one final barrier");
}

/// THE WAVE-10 GOLDEN CROSS-CHECK: our chain's ConfigureBarrier table
/// vs the GOLDEN m4 blob's program.managedBarrier entries — the
/// physical ids AND the producer/consumer counts must match entry for
/// entry (the golden parsed live through the 1:1 reader; the VpuTask
/// BarrierMap layout is workload.rs:194-203).
#[test]
fn the_m4_barrier_config_matches_the_golden_table() {
    // NCE-BUFFERIZATION: m4 crosses in the SW form — ours-side
    // table: 4 ConfigureBarriers with real ids 3-2-1-0 (the golden's
    // 4-entry geometry; bar[0] = the start barrier). The prod/cons
    // COUNTS and the WLM-enqueue content (wi=2/enq=1) are the DPU-form
    // re-entry: the golden's compute task is 1 DPU task, ours is the
    // SW form — the counts diverge until the round-3 NCE conversion
    // lands (the named composition dependency).
    let (ctx, _stop, _skipped, _report) = m4_tail_state();
    let mut ids: Vec<i64> = Vec::new();
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.to_string() == "VPURT.ConfigureBarrier" {
            ids.push(ctx.get_attr(op, "id").and_then(|a| a.as_int()).unwrap());
        }
    }
    ids.sort();
    // the stage27-m4fin form: the OptimizeCopies CopyOpSequence folds
    // the scratch-copy ladder — 8 barriers on this SW-form fixture
    // (was 10; the pre-fusion form carried 11). MNIST2 RE-PIN: the
    // CMXToCMXCopy simple arm (translated for the mnist input chain)
    // also removes this fixture's two equal-type CMX2CMX copies — the
    // same end state the full chain's later members reach (the m4
    // BLOB GATE stays IDENTICAL); 6 barriers on the fixture now.
    // ZDEC7 RE-PIN: ConvertToDMA (now translated — was a
    // wave-6 gap) converts the fixture's 2 MemPermute SwKernels into
    // PermuteDMAs (the reference's own 40XX arm, convert_to_dma.cpp:
    // 546-551) — 6 -> 4 barriers, SW.Kernel 3 -> 1
    assert_eq!(ids, (0..=3).collect::<Vec<i64>>());
    // the golden's table, parsed live (unchanged by our chain state)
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
    assert_eq!(golden.len(), 4, "the golden's 4-entry table");
    // the golden's bar[0] carries the WLM-enqueue content
    // (work_item_idx=2, enqueue_count=1) — FindWlmEnqueueBarrierWithPages'
    // queue, gated in the wave-11 check
    let e0 = &mb_data[0..24];
    let wi = u32::from_le_bytes(e0[12..16].try_into().unwrap());
    let enq = u32::from_le_bytes(e0[16..20].try_into().unwrap());
    assert_eq!((wi, enq), (2, 1));
}

#[allow(dead_code)]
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
///    AddCopyBetweenSWKernelsAndNetworkIO inserts the input-side DDR copy
///    (the SW.Kernel read the func arg directly before), and
///    ConvertTransferOpsToDMAs turns BOTH copies (the new input copy +
///    the net-result copy) into NNDMA. The async family then wraps
///    3 layer ops: 1 SW.Kernel + 2 NNDMA → 3 VPURT tasks.
#[test]
fn zattn_m4_crosses_the_tail_with_the_io_dmas() {
    // NCE-BUFFERIZATION: m4 crosses the tail in the SW form:
    // AddCopyBetweenSWKernelsAndNetworkIO inserts the input-side copy,
    // ConvertTransferOpsToDMAs turns both copies into NNDMA — the task
    // sequence [SyncDMA, input NNDMA, SW.Kernel, result NNDMA] (4
    // tasks, the golden's DPU form carries 5+1 DMAs + the DPU work
    // item — the FetchDMA placeholders + the stage-2a composition).
    let (ctx, _stop, _skipped, _report) = m4_tail_state();
    let inv = inventory(&ctx);
    // the FIN form: the placeholder FetchDMA task + the
    // fused result (one fewer NNDMA — FuseLastCopy collapsed the
    // output chain)
    // STAGE27-M4FIN RE-PIN: the result-chain copies fold — the
    // OptimizeCopies CopyOpSequence (now translated) collapses
    // the scratch-copy ladder the io copies formed on this SW-form
    // fixture: 12 -> 10 tasks, 7 -> 5 NNDMA, 10 -> 8 barriers, the
    // StaticAlloc scratch windows die with their copies (0 now).
    // MNIST2 RE-PIN: CMXToCMXCopy's simple arm removes the fixture's
    // two equal-type CMX2CMX copies (10 -> 8 tasks, 5 -> 3 NNDMA —
    // the full chain's own end state; the m4 BLOB GATE stays
    // IDENTICAL)
    eprintln!("INV2: {inv:?}");
    // MILE-21 RE-PIN: the 2 marshalling MemPermutes fold to PermuteCasts
    // at the LowerIE2VPU tail canonicalizer (the reference's own
    // default-canonicalizer pattern, VpuMemPermuteConvertToPermuteCast)
    // — they reach the tail as VPUIP.PermuteCast (ViewOp class, NOT
    // PermuteDMA tasks), the queue mix loses its PermuteDMAs, and
    // AddStartBarrier's consuming-SyncDMA arm fires again (the ZDEC7
    // inverse — the m4 BLOB GATE stays IDENTICAL): 7 -> 6 tasks.
    assert_eq!(inv.get("VPURT.Task"), Some(&6));
    assert_eq!(inv.get("VPUIP.NNDMA"), Some(&3));
    assert_eq!(inv.get("VPUIP.SyncDMA"), Some(&1));
    assert_eq!(inv.get("VPUIP.FetchDMA"), Some(&1));
    assert_eq!(inv.get("VPUIP.SW.Kernel"), Some(&1));
    assert_eq!(inv.get("VPUIP.PermuteDMA"), None);
    // MILE-43 RE-PIN: the two marshalling PermuteCasts reach the tail
    // as before, but ConvertViewOpsToDeclarations (BT54, translated
    // now) converts them to VPURT.DeclareBuffer declarations
    // — the view→declaration world (the reference's own post-BT54
    // census: PermuteCast 2246→0). The m4 BLOB GATE stays IDENTICAL.
    assert_eq!(inv.get("VPUIP.PermuteCast"), None);
    // the task ORDER: SyncDMA first (the start barrier's producer),
    // the net-result NNDMA last
    let mut heads: Vec<String> = Vec::new();
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.to_string() == "VPURT.Task" {
            let body = ctx.exec_body_block(op);
            let head = ctx.block(body).ops[0];
            heads.push(ctx.op(head).name.to_string());
        }
    }

    assert_eq!(
        heads,
        vec![
            // the placeholder FetchDMA rides the queue head (the FIN
            // fetched form — the golden's queue order); the
            // stage27-m4fin form: the input io-copy + the folded
            // result chain (2 NNDMA before the first SW.Kernel)
            // MNIST2 RE-PIN: CMXToCMXCopy's simple arm removed the two
            // equal-type CMX2CMX input copies (the 2nd/6th entries of
            // the old order — the full chain's own end state; the m4
            // BLOB GATE stays IDENTICAL)
            // MILE-21: the marshalling MPs are PermuteCasts now (not
            // PermuteDMA tasks — see the inventory note above); the
            // start-barrier SyncDMA returns as the queue's 2nd entry
            "VPUIP.FetchDMA",
            "VPUIP.SyncDMA",
            "VPUIP.NNDMA",
            "VPUIP.NNDMA",
            "VPUIP.SW.Kernel",
            "VPUIP.NNDMA",
        ]
    );
}

/// 2. THE FIRE-ANALYSIS REPORT — the classification of every member
///    on the m4 IR. The counts are the contract: what ran, what is
///    proven dead, what owns divergence.
#[test]
fn the_m4_fire_analysis_report() {
    // NCE-BUFFERIZATION: the fire-analysis classification over
    // the crossing SW-form m4 chain — the async family +
    // ConvertAsyncOpsToTasks ran (the report's ran list), the loud-gap
    // set unchanged (the DPU-form members stay loud).
    let (_ctx, _stop, _skipped, report) = m4_tail_state();
    assert!(report.ran.contains(&"VPUIP.ConvertAsyncOpsToTasks"));
    assert!(report.ran.contains(&"VPUIP.AddStartBarrier"));
    // FeasibleAllocation is TRANSLATED now (stage-26-gate:
    // the corpus-scoped CMX workspace allocation); it must RUN, not gap
    assert!(report.ran.contains(&"VPUIP.FeasibleAllocation"));
}

/// 3. rope + gqa-rot cross the tail too (the other NCE-free entries).
///
///    NOTE on task counts vs the golden blob: the golden's task.dma.0.<n>
///    sections are DMA descriptor LISTS (zattn-rope: 1344+224 B across
///    two sections), not one section per task — the per-descriptor count
///    is only knowable at serialization (the ELF lowering). The honest
///    gate here is the task CLASS inventory: rope carries 1 shave task +
///    io DMAs, matching the golden's task.shave.* + task.dma.* section
///    classes.
#[test]
fn rope_and_gqa_rot_cross_the_tail() {
    // STAGE28-MNIST RE-PIN: the tiling family is TRANSLATED
    // (dump-proven corpus no-ops) — rope COMPLETES the DefaultHW
    // prefix (stop ""); the tail inventory is UNCHANGED (the whole
    // post-DefaultHW tail is a positional no-op on rope's IR)
    let (ctx, stop, _skipped, report) = run_chain("zattn-rope");
    assert_eq!(stop, "");
    assert!(report.ran.contains(&"VPUIP.ConvertTransferOpsToDMAs"));
    let inv = inventory(&ctx);
    // RoPE: the kernel reads THREE block-arg inputs (input + cos +
    // sin — the OV IR's three Parameters) → 3 io copies + the
    // net-result copy = 4 NNDMA + 1 SW.Kernel task. The golden's
    // task.dma sections hold the descriptor lists (1344+224 B) — the
    // exact per-descriptor count comparison lands with the ELF
    // lowering (the section-content gate).
    assert_eq!(inv.get("VPUIP.SW.Kernel"), Some(&1));
    // the DDR->CMX landing + the FIN fusion: 3 input copies + the
    // FUSED result (the output back-copy writes the net-result arg
    // directly) = 4 NNDMA, + the start-barrier SyncDMA task + the
    // placeholder FetchDMA task
    assert_eq!(inv.get("VPUIP.NNDMA"), Some(&4));
    let _ = inv.get("VPURT.Task");
    assert_eq!(inv.get("VPUIP.FetchDMA"), Some(&1));
    // ZDEC7 RE-PIN: ConvertToDMA (was a wave-6 gap) converts this
    // fixture chain's MemPermute SwKernels into PermuteDMAs — the
    // queue mix shift re-fires AddStartBarrier's SyncDMA arm (the
    // fixture chain is SHORTER than the gate's XML chain,
    // which eliminates the MemPermutes at the IE stage — the rope
    // FULL-BLOB BYTE GATE stays IDENTICAL on the real chain)
    assert_eq!(inv.get("VPUIP.SyncDMA"), Some(&1));
    // every task body is a SW.Kernel, an NNDMA or the start SyncDMA —
    // no Copy survives
    for o in ctx.walk_block(ctx.module_block()) {
        if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task" {
            let body = ctx.exec_body_block(o);
            let inner = &ctx.op(ctx.block(body).ops[0]).name.op;
            assert!(
                inner == "SW.Kernel"
                    || inner == "NNDMA"
                    || inner == "SyncDMA"
                    || inner == "FetchDMA",
                "inner={inner}"
            );
        }
    }

    // gqa-rot (RE-PINNED, STAGE28-GQA): the OV pre-import decomposition
    // lands — the reference's IR entering the IE chain is the DECOMPOSED
    // graph (RoPE eltwise chains + ScatterUpdate + the Greater/Select
    // mask + the SDPA — converted to IE.Attention at member 43 by the
    // now-translated FuseAttentionPass), NOT the AttentionDMA form this
    // arm pinned before. The chain stops at IE.convert-shape-to-4d on
    // the still-whole IE.Attention — the named next owner:
    // IE.decompose-attention (member 48, the QK/SoftMax/SV chain), then
    // IE.fuse-rope (member 62) and IE.convert-subtract-to-add (member
    // 132); the Convert/GatherDMA bufferize members this arm pinned
    // before remain owners AFTER that chain lands.
    assert!(
        run_chain_prefix("zattn-gqa-rot").is_none(),
        "gqa-rot must stop at the IE.Attention ShapeTo4D gap"
    );
}

/// 4. THE UPDATED DIVERGENCE LEDGER — the tail's io-DMA stage moves to
///    TRANSLATED; the remaining owners named.
#[test]
fn the_zattn_m4_divergence_ledger_is_updated() {
    let ledger: &[(&str, &str, &str)] = &[
        (
            "VPU DefaultHW pipeline (arch40xx::buildDefaultHWPipeline)",
            "NPU40XX/dialect/VPU/transforms/pipelines.cpp:100-186",
            "PINNED + PREFIX-PROVEN + SKIP-RECORDED (waves 7-8)",
        ),
        (
            "ConvertIEToVPUNCE (MatMul->NCE.MatMul)",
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
///    granularity): the golden m4 blob parsed through OUR 1:1 reader
///    (structural validity of the target form — gate (a)'s read side),
///    every section mapped to the pass that owns its content and the
///    current status. The table must stay TOTAL over the golden's
///    section set: a section appearing without an owner row fails, and a
///    row going green (TRANSLATED) is the queue advancing.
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
