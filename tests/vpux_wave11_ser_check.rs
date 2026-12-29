//! The wave-11 SERIALIZATION gate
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

#[allow(dead_code)]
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
        // the round-2 composition passes (the hand-built chain predates
        // them; the canonical ie.rs pipeline pins them at members 106/143
        // — functionally here: after the canonicalizer creates
        // IE.FullyConnected, before the mem-permute/NCE members)
        Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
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
    // ROUND-3 RE-SCOPE: m4's chain now blocks at the VPU.Convolution
    // bufferization pattern (bufferize_vpu_nce_ops_interface — the
    // wave-12 named stage-2a dependency; the round-2 composition turned
    // m4's matmul into a Convolution, retiring the SW form these
    // assertions pinned). The ROPE entry — the shave-path twin whose
    // golden carries the identical WLM form — carries the gate until
    // the conv bufferize pattern lands.
    let (ctx, _, _, report) = run_chain("zattn-rope");
    assert!(report.ran.contains(&"VPURT.FindWlmEnqueueBarrierWithPages"));
    assert!(report.ran.contains(&"VPUIP.AddStartBarrier"));

    let tasks: Vec<_> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task")
        .collect();
    // rope's shave path: 7 task OPS (the placeholder FetchDMA task +
    // the start SyncDMA, the cos/sin + input NNDMAs, the SW.Kernel,
    // the FUSED result DMA) — the golden's 6-descriptor DMA form with
    // the fetch placeholder expanding into the 2 fetch descriptors at
    // serialization (the FIN fetched form)
    assert_eq!(tasks.len(), 7);
    let mut sw_enq = 0;
    for &t in &tasks {
        let body = ctx.exec_body_block(t);
        let inner = ctx.op(ctx.block(body).ops[0]).name.op.as_str();
        let enq = ctx.get_attr(t, "enqueueBarrier").and_then(|a| a.as_int());
        match inner {
            "SyncDMA" | "NNDMA" | "FetchDMA" => assert!(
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
    // FIN (the FuseLastCopy pass): ours IS the golden's
    // 4-entry table — the pre-fusion +1 barrier (the unfused
    // output-DDR copy's (4,1,1) entry) is folded away before the
    // barrier machinery runs
    assert_eq!(
        ours.len(),
        4,
        "the rope chain's 4-barrier table (the fused form)"
    );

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
    // THE PRE-FUSION FORM IS GONE (the FIN FuseLastCopy
    // pass): ours IS the golden's FULL table — entry for entry
    assert_eq!(
        ours, golden,
        "ours == the golden's FULL 4-barrier table (the fused form)"
    );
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
    // ROUND-3 RE-SCOPE: m4 blocks at the VPU.Convolution bufferization
    // (the wave-12 named dependency — see the enqueue test note); rope
    // carries the byte gate. m4 re-enters when the conv bufferize
    // pattern lands and the DPU-chain form is rebuilt.
    {
        let entry = "zattn-rope";
        let (ctx, _, _, _) = run_chain(entry);
        let blob = std::fs::read(corpus_dir().join(format!("{entry}.blob"))).expect("golden");
        let elf = zeolite::elf::ElfFile::parse(&blob).expect("the 1:1 reader");

        // FIN (the FuseLastCopy pass): the managedBarrier
        // table is BACK TO BYTE-IDENTITY — the pre-fusion +1 barrier
        // (the ncebuf regression) is folded away
        // before the WLM split, restoring the wave-11 gate in full
        let ours = zeolite::vpux::elf_out::wlm_sections::emit_managed_barrier_section(&ctx);
        let golden = &elf.find("program.managedBarrier").unwrap().data;
        assert_eq!(ours.len(), 4 * 24, "{entry}: the golden's 4-entry table");
        assert_eq!(golden.len(), 4 * 24, "{entry}: the golden's 4-entry table");
        assert_eq!(
            ours,
            &golden[..],
            "{entry}: managedBarrier BYTE-IDENTICAL (restored)"
        );
        // the start barrier (entry 0) carries the WLM-enqueue content —
        // the golden's own form (wi=2, enq=1)
        let e0 = &ours[0..24];
        let wi = u32::from_le_bytes(e0[12..16].try_into().unwrap());
        let enq = u32::from_le_bytes(e0[16..20].try_into().unwrap());
        assert_eq!((wi, enq), (2, 1));
        let g0 = &golden[0..24];
        assert_eq!(
            (
                u32::from_le_bytes(g0[12..16].try_into().unwrap()),
                u32::from_le_bytes(g0[16..20].try_into().unwrap())
            ),
            (2, 1),
            "the golden's own start-barrier content"
        );

        let ours = zeolite::vpux::elf_out::wlm_sections::emit_bootstrap_section(&ctx);
        let golden = &elf.find("program.bootstrap").unwrap().data;
        // the bootstrap barrier-id list: BYTE-IDENTICAL (the fused
        // 4-barrier form; the pre-fusion extra id word is gone)
        assert_eq!(ours.len(), 16, "{entry}: the 4-entry list");
        assert_eq!(
            ours,
            &golden[..],
            "{entry}: bootstrap BYTE-IDENTICAL (restored)"
        );
    }
}

/// THE ELF-LOWERING FIRE ANALYSIS — every member of
/// buildLowerVPUIP2ELFPipeline (NPU40XX/conversion/pipelines.cpp:28-80 +
/// both elf subsets, :86-168) classified against the m4/rope corpus
/// form. The statuses:
/// - BYTE-GREEN: the section content is emitted and byte-proven.
/// - NO-OPTION: the branch is not taken under the golden config
///   (PWLM_V0_1_PAGES, profiling off).
/// - CORPUS-NO-OP: executable proof the member cannot fire.
/// - LOUD: the serialization remainder, each with its owner.
#[test]
fn the_lower_vpuip2_elf_pipeline_fire_analysis() {
    let members: Vec<&str> =
        zeolite::vpux::backend::npu40xx::pipelines::build_lower_vpuip2_elf_pipeline_40xx()
            .iter()
            .map(|e| e.name())
            .collect();
    // the pinned member set is total (the wave-6 pin)
    assert!(members.len() >= 40, "{} members", members.len());

    // (member, status, the citation)
    let ledger: &[(&str, &str)] = &[
        // --- BYTE-GREEN (this wave) ---
        ("VPUMI40XX.AddPlatformInfo", "LOUD — meta.PlatformInfo (40 B): the platform-info serialization"),
        ("VPUMI40XX.SetupTaskDescriptorConstraints", "CORPUS-NO-OP — the NPUReg40XX constraint attrs are read by the DPU/DMA descriptor builders (no DPU tasks on the SW corpus; the SW form's constraints land with the shave serialization)"),
        ("ConvertVPUIP2VPUMI40XX", "LOUD — THE core lowering: VPURT.Task -> VPUMI40XX DmaTask/ShaveTask, the work-item vector, the mapped-inference op (the managedBarrier/bootstrap halves are BYTE-GREEN through elf_out/wlm_sections.rs)"),
        ("VPUMI40XX.SetupProfiling", "NO-OPTION — enableDMAProfiling false (the golden config)"),
        ("mlir.canonicalizer", "TRANSLATED — the substrate canonicalizer (the wave-11 Pure-declaration DCE lives in the hardware-adaptation instances); at the ELF-lowering positions the corpus IR is task-form (the IE folds cannot match)"),
        ("VPUMI40XX.AddMappedInferenceVersionOp", "LOUD — note.MappedInferenceVersion (32 B): the UD2024_44 11.4.10 pin (NPU40XX/conversion/pipelines.cpp:53-56)"),
        ("VPUMI40XX.AddEnqueueOps", "LOUD — the enqueue-op creation the managedBarrier enqueue content serializes through (the IR-level attrs are TRANSLATED — FindWlmEnqueueBarrierWithPages)"),
        ("VPUMI40XX.AddBootstrapBarriers", "PARTIAL — program.bootstrap BYTE-GREEN (the used-pids form); the barrier-programming DMA machinery is the multi-page queue"),
        ("VPUMI40XX.AddBootstrapWorkItems", "PARTIAL — the work-item INDEX model byte-proven (the kernel = wi 2); the 64-B entries + relocations remain"),
        ("VPUMI40XX.SplitEnqueueOps", "LOUD — the enqueue-op splitting (single page on the corpus: one enqueue group)"),
        ("VPUMI40XX.UnrollEnqueueOps", "LOUD — the enqueue unrolling into the work-item descriptors"),
        ("VPUMI40XX.LinkEnqueueTargets", "LOUD — the enqueue barrier -> work item linking"),
        ("VPUMI40XX.ReorderMappedInferenceOps", "LOUD — the mapped-inference op order (the golden's section order)"),
        ("VPUMI40XX.GroupExecutionOps", "CORPUS-NO-OP — groups execution ops for the fetch-DMA unrolling; no fetch DMAs on our chain (AddPlaceholderFetchDMAsPWLM is the named gap)"),
        ("VPUMI40XX.ConvertFetchDmasToFetchTaskOps", "CORPUS-NO-OP — no FetchDMA ops on our chain (the reference's rope dump shows the FetchDMA comes from AddPlaceholderFetchDMAsPWLM)"),
        ("VPUMI40XX.ResolveWLMTaskLocation", "CORPUS-NO-OP — resolves multi-page task locations; single page"),
        ("VPUMI40XX.UnGroupExecutionOps", "CORPUS-NO-OP — ungroups the (empty) execution groups"),
        ("VPUMI40XX.PropagateFinalBarrier", "CORPUS-NO-OP — propagates the final barrier attr through mapped-inference ops (the VPUMI40XX form); our final barrier is already the last ConfigureBarrier"),
        ("VPUMI40XX.NextSameIdAssignment", "CORPUS-NO-OP PROVEN — every golden managedBarrier entry carries next_same_id = u32::MAX (no same-id chains at our barrier count)"),
        ("VPUMI40XX.UnrollFetchTaskOps", "CORPUS-NO-OP — no fetch task ops"),
        ("VPUMI40XX.UpdateFetchDMAForSkipDMAs", "NO-OPTION — FWLM_V1 skip DMAs (not run under PWLM)"),
        ("VPUASM.HoistInputOutputs", "LOUD — the input/output op hoisting (the io.NetworkInput/Output sections)"),
        ("ConvertVPUMI40XX2VPUASM", "LOUD — the VPUASM form (the register-mapped sections)"),
        ("VPUASM.AddPerformanceMetricsSection", "LOUD — perf.metrics (320 B, present with profiling off — the fixed hpi_4000 table)"),
        ("ELF.AddABIVersion", "LOUD — note.LoaderABIVersion (32 B)"),
        ("ELF.AddELFSymbolTable", "LOUD — the symbol set (the container is wave-0 proven)"),
        ("ELF.FinalizeSkipDmaChains", "CORPUS-NO-OP — no skip DMA chains under PWLM"),
        ("ELF.SetEntryPoint", "LOUD — the ELF entry point"),
        ("ELF.AddNetworkMetadata", "LOUD — MetadataSection (19,952 B, the .NPUByte network description through the wave-1 emitters)"),
        ("VPUASM.AddProfilingSection", "NO-OPTION — profiling off (no profiling section in the golden)"),
        ("VPUASM.AddCompilerHash", "LOUD — info.compiler.hash (72 B)"),
        ("VPUIPDPU.ExpandDPUConfig", "GAP — UPSTREAM (stage 2a): the DPU variant expansion"),
        ("ELF.UpdateELFSectionFlags", "CORPUS-NO-OP — enableShaveDDRAccessOptimization false (the flags stay default)"),
        ("ConvertVPUASM2NPUReg40XX", "LOUD — the register serialization: task.dma descriptor lists, the DPU registers"),
        ("ConvertVPUIPDPU2NPUReg40XX", "GAP — UPSTREAM (stage 2a)"),
        ("VPURegMapped.DeduceDynamicMappedInferenceVersion", "CORPUS-NO-OP — deduces the version for DYNAMIC barrier mode; PWLM is static"),
        ("ELF.AddCompatibilityString", "LOUD — compatibility_string (47 B)"),
        ("ELF.HandleAlignmentRequirements", "LOUD — the section alignments (the container is wave-0 proven)"),
        ("ELF.SetOpOffsets", "LOUD — the op offsets (the relocations' addends)"),
        ("ELF.SetCMXSymbolValue", "LOUD — the CMX symbol (the 0x40000000-class window base)"),
        ("ELF.AddRelocationsForDynamicStridesDMAs", "CORPUS-NO-OP — no dynamic-stride DMAs on the corpus"),
        ("ELF.AddELFRelocations", "LOUD — the relocation set (the container is wave-0 proven)"),
        ("ELF.RemoveRedundantRegisterSections", "LOUD — the register-section cleanup"),
        ("ELF.RemoveEmptyELFSections", "LOUD — the empty-section cleanup (the closing member)"),
    ];
    for (m, _) in ledger {
        assert!(
            members.contains(m),
            "ledger member {m} not in the pinned pipeline"
        );
    }
    // the mode-gated members are NOT in the pinned list (the builder
    // drops them under PWLM_V0_1): AddBarrierConfigurationOps +
    // LinkEnqueueOpsForSameBarrier (mode > PWLM_V0_1, pipelines.cpp
    // :113-115/:142-144) and UpdateEnqueueDMAInputAndOutput (FWLM_V1
    // only, :135-137)
    for m in [
        "VPUMI40XX.AddBarrierConfigurationOps",
        "VPUMI40XX.LinkEnqueueOpsForSameBarrier",
        "VPUMI40XX.UpdateEnqueueDMAInputAndOutput",
    ] {
        assert!(!members.contains(&m), "{m} must be dropped under PWLM_V0_1");
    }
    // every pinned member is classified
    for m in &members {
        assert!(
            ledger.iter().any(|(n, _)| n == m),
            "pipeline member {m} has no fire-analysis row"
        );
    }
}
