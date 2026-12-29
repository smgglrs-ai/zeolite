//! The wave-12 FINAL-SERIALIZATION gate
//! (docs/vpux-wave12-ser-report.md): ConvertVPUIP2VPUMI40XX's
//! task-section serialization — the 224-B VpuDMATask descriptors, the
//! 64-B work-item entries, the mapped-inference/nnrt-config content —
//! gated per-descriptor against the rope golden (the shave-path entry
//! whose task form our chain reproduces), with every residual NAMED
//! (the two wave-11 divergences: the FetchDMA placeholders and the
//! DDR->CMX io-copy destinations).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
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

/// The blocker-by-name variant of run_chain (the established
/// discipline for cross-wave dependencies): returns the first PassError
/// the chain hits instead of panicking.
#[allow(dead_code)]
fn run_chain_raw_error(name: &str) -> Option<zeolite::vpux::passes::PassError> {
    let mut ctx = import_to_substrate(name).expect("corpus entry");
    let pc = PassContext::default();
    let mut stages = build_stages();
    for mut s in stages.drain(..) {
        if let Err(e) = s.run(&mut ctx, &pc) {
            return Some(e);
        }
    }
    // the DefaultHW prefix+skip semantics (run_chain records, ignores)
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).err()
}

fn build_stages() -> Vec<Box<dyn Pass>> {
    vec![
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
        // the round-2 composition passes (see the wave-11 check note)
        Box::new(zeolite::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass),
        Box::new(zeolite::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass),
        Box::new(
            zeolite::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
        ),
        Box::new(zeolite::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass),
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ]
}

fn run_chain(name: &str) -> IrContext {
    let mut ctx = import_to_substrate(name).expect("corpus entry");
    let pc = PassContext::default();
    let mut stages = build_stages();
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
    }
    for e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).unwrap();
    AddBuffersForNetResultsPass::default()
        .run(&mut ctx, &pc)
        .unwrap();
    CanonicalizerPass.run(&mut ctx, &pc).unwrap();
    let _report = run_default_hw_tail(&mut ctx, &pc);
    ctx
}

/// One golden VpuDMATask split into its comparable fields.
struct Desc {
    cfg: u64,
    width: (u32, u32),
    src: u64,
    dst: u64,
    prod: (u64, u64),
    cons: (u64, u64),
    #[allow(dead_code)]
    sched: (u32, u32),
    pad_zero: bool,
}

fn split(b: &[u8]) -> Desc {
    Desc {
        cfg: u64::from_le_bytes(b[16..24].try_into().unwrap()),
        width: (
            u32::from_le_bytes(b[24..28].try_into().unwrap()),
            u32::from_le_bytes(b[28..32].try_into().unwrap()),
        ),
        src: u64::from_le_bytes(b[40..48].try_into().unwrap()),
        dst: u64::from_le_bytes(b[48..56].try_into().unwrap()),
        prod: (
            u64::from_le_bytes(b[64..72].try_into().unwrap()),
            u64::from_le_bytes(b[80..88].try_into().unwrap()),
        ),
        cons: (
            u64::from_le_bytes(b[72..80].try_into().unwrap()),
            u64::from_le_bytes(b[88..96].try_into().unwrap()),
        ),
        sched: (
            u32::from_le_bytes(b[192..196].try_into().unwrap()),
            u32::from_le_bytes(b[196..200].try_into().unwrap()),
        ),
        pad_zero: !b[200..224].iter().any(|&x| x != 0),
    }
}

/// THE DESCRIPTOR-FORM GATE: every DMA task our rope chain carries
/// serializes to the golden's counterpart descriptor — the FIN
/// fused + fetched form. The placeholder FetchDMAs
/// (AddPlaceholderFetchDMAsPWLM, expanded per UnrollFetchTaskOps) sit
/// at the list head with the golden's widths/dsts/cfg; the SyncDMA is
/// 3rd on the queue → out-of-order (the golden's ord bit, resolved);
/// FuseLastCopy collapsed the output chain into the single result DMA
/// on the CMX channel.
///
/// The ONE named residual: the io-copy dst words — the golden's
/// io-copies land at the CMX workspace 0x40218000+ (direct words);
/// ours are StaticAlloc DDR relocations (the FeasibleAllocation
/// lineage gap — the CMX workspace allocation, owned by the
/// memory-allocation follow-up).
#[test]
fn the_rope_dma_descriptors_match_the_golden_form() {
    let ctx = run_chain("zattn-rope");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx).unwrap();

    let blob = std::fs::read(corpus_dir().join("zattn-rope.blob")).expect("golden");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("the 1:1 reader");
    let golden_list0 = &elf.find("task.dma.0.0").unwrap().data;
    let golden_list1 = &elf.find("task.dma.0.1").unwrap().data;
    assert_eq!(golden_list0.len(), 6 * 224);
    assert_eq!(golden_list1.len(), 1 * 224);

    // our chain: the DDR-channel list [Fetch, Fetch, SyncDMA, input,
    // cos, sin] + the CMX-channel list [the FUSED result DMA] — THE
    // GOLDEN'S two-list form, entry for entry
    assert_eq!(sections.dma_lists.len(), 2);
    let ours0 = &sections.dma_lists[0];
    let ours1 = &sections.dma_lists[1];
    assert_eq!(ours0.list, 0);
    assert_eq!(ours1.list, 1);
    assert_eq!(ours0.data.len(), 6 * 224, "Fetch + Fetch + SyncDMA + 3 io");
    assert_eq!(ours1.data.len(), 1 * 224, "the fused result DMA");

    // every descriptor vs the golden counterpart: widths, cfg, masks,
    // pads, and the fetch dsts EXACT
    for i in 0..6 {
        let a = split(&ours0.data[i * 224..(i + 1) * 224]);
        let b = split(&golden_list0[i * 224..(i + 1) * 224]);
        assert_eq!(a.width, b.width, "L0[{i}]: width");
        assert_eq!(a.cfg, b.cfg, "L0[{i}]: cfg (the SyncDMA ord bit RESOLVED)");
        assert_eq!(a.prod, b.prod, "L0[{i}]: prod masks");
        assert_eq!(a.cons, b.cons, "L0[{i}]: cons masks");
        assert!(a.pad_zero && b.pad_zero, "L0[{i}]: pad");
        if i >= 2 {
            // the real DMAs' src words are relocations (the io inputs:
            // the words stay 0; the relas patch them)
            assert_eq!(a.src, 0, "L0[{i}]: src word");
            // the DST words are FeasibleAllocation's DIRECT CMX
            // workspace addresses — the stage-26-gate closure (the
            // golden's 0x40218000+ words)
            assert_eq!(a.dst, b.dst, "L0[{i}]: dst word (the CMX workspace)");
        }
        // the address words: the fetch dsts are the DIRECT CMX task
        // locations (ResolveWLMTaskLocation's slot model — EXACT);
        // the io-copy dsts are the NAMED CMX-workspace residual
        // (ours 0 — the StaticAlloc relas; the golden's direct
        // 0x40218000+ words)
        if i < 2 {
            assert_eq!(
                u64::from_le_bytes(ours0.data[i * 224 + 48..i * 224 + 56].try_into().unwrap()),
                u64::from_le_bytes(golden_list0[i * 224 + 48..i * 224 + 56].try_into().unwrap()),
                "L0[{i}]: the fetch dst (the CMX task location)"
            );
        }
    }
    // the fused result DMA (our list1[0]) vs the golden's L1[0]: every
    // field EXACT (the widths, the in-order cfg, the barrier masks
    // prod=1/cons=2 — the fused form)
    let a = split(&ours1.data);
    let b = split(golden_list1);
    assert_eq!(a.width, b.width, "result: width");
    assert_eq!(
        a.cfg, b.cfg,
        "result: cfg (in-order — first on the CMX queue)"
    );
    assert_eq!(a.prod, b.prod, "result: prod (the final barrier)");
    assert_eq!(a.cons, b.cons, "result: cons (the kernel-exec barrier)");
}

/// THE RELOCATION-CONTENT GATE: the relas our emission demands are the
/// golden's set (the link chain + the address words), modulo the named
/// divergences.
#[test]
fn the_rope_relocation_model_matches_the_golden_form() {
    let ctx = run_chain("zattn-rope");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx).unwrap();
    let ours = &sections.dma_lists[0];

    // the link chain: desc[i].link_word -> (i+1)*224 for i < n-1 —
    // the 6-descriptor chain (the FIN fetched form)
    let links: Vec<(u64, i64)> = ours
        .relas
        .iter()
        .filter(|r| r.symbol == "task.dma.0.0")
        .map(|r| (r.offset, r.addend))
        .collect();
    assert_eq!(
        links,
        vec![(0, 224), (224, 448), (448, 672), (672, 896), (896, 1120)],
        "the 6-descriptor link chain (the last stays 0)"
    );

    // the fetch srcs: rela'd to the task sections (the golden's
    // rela.task.dma.0.0.symtab[elfsym.task.shave.*] at 0x28/0x108)
    let fetch_srcs: Vec<(u64, &str)> = ours
        .relas
        .iter()
        .filter(|r| r.symbol.starts_with("task.shave."))
        .map(|r| (r.offset, r.symbol.as_str()))
        .collect();
    assert_eq!(
        fetch_srcs,
        vec![
            (40u64, "task.shave.range.0.0"),
            (264u64, "task.shave.invocation.0.0")
        ]
    );

    // the address words: the input/cos/sin DMAs' srcs resolve to the
    // io.NetworkInput symbols (the net-func args 0/1/2)
    let addr: Vec<(u64, &str, i64)> = ours
        .relas
        .iter()
        .filter(|r| r.symbol != "task.dma.0.0" && !r.symbol.starts_with("task.shave."))
        .map(|r| (r.offset, r.symbol.as_str(), r.addend))
        .collect();
    for (off, sym, _add) in &addr {
        let desc = off / 224;
        let field = off % 224;
        assert!(
            field == 40 || field == 48,
            "only src/dst words relocate (got {field} in desc {desc})"
        );
        let _ = sym;
    }
    // the three input DMAs carry the io.NetworkInput srcs
    let io_srcs: Vec<u64> = addr
        .iter()
        .filter(|(o, s, _)| s.starts_with("io.NetworkInput") && o % 224 == 40)
        .map(|(o, _, _)| *o)
        .collect();
    // THE GOLDEN'S OWN OFFSETS (0x2c8/0x3a8/0x488 — the fetch pair at
    // the head pushes the io rows to descriptors 3/4/5)
    assert_eq!(
        io_srcs,
        vec![3 * 224 + 40, 4 * 224 + 40, 5 * 224 + 40],
        "input/cos/sin srcs"
    );

    // the work-item relas: one wi_desc_ptr per DMA list (TWO now — the
    // CMX-channel list exists; the golden's form)
    assert_eq!(
        sections
            .work_item_relas
            .iter()
            .map(|r| (r.offset, r.symbol.as_str()))
            .collect::<Vec<_>>(),
        vec![(0u64, "task.dma.0.0"), (64u64, "task.dma.0.1")]
    );
}

/// THE WORK-ITEM + MAPPED-INFERENCE CONTENT GATE (structural, the
/// divergences named): our entries carry the golden's type/unit/
/// sub_unit form, and the mapped-inference counts are the golden's
/// modulo the FetchDMA/CMX-channel rows.
#[test]
fn the_rope_work_item_and_mapped_inference_content() {
    let ctx = run_chain("zattn-rope");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx).unwrap();

    // ours (the DDR->CMX landing): [DMA list0 (type 1, sub_unit 0), DMA
    // list1 (type 1, sub_unit 1), SHV (type 2)] — THE GOLDEN'S 3-entry
    // form (the CMX-channel list is the middle entry; the kernel at wi 2)
    assert_eq!(sections.work_items.len(), 3 * 64);
    assert_eq!(sections.work_items[8], 1, "wi[0] is a DMA work item");
    assert_eq!(sections.work_items[10], 0, "wi[0] sub_unit = list 0");
    assert_eq!(sections.work_items[64 + 8], 1, "wi[1] is a DMA work item");
    assert_eq!(sections.work_items[64 + 10], 1, "wi[1] sub_unit = list 1");
    assert_eq!(sections.work_items[128 + 8], 2, "wi[2] is a SHV work item");
    assert!(sections.work_items[16..64].iter().all(|&x| x == 0));
    assert!(sections.work_items[80..128].iter().all(|&x| x == 0));
    assert!(sections.work_items[144..192].iter().all(|&x| x == 0));

    // the kernel's work-item index: 2 — THE GOLDEN'S (the CMX channel
    // list is the middle entry; the wave-11 index model's divergence
    // is RESOLVED by the DDR->CMX landing)
    let kernel_wi = sections
        .work_item_of_task
        .iter()
        .find(|(t, _)| {
            let inner = {
                let body = ctx.exec_body_block(*t);
                ctx.block(body).ops[0]
            };
            ctx.op(inner).name.op == "SW.Kernel"
        })
        .map(|(_, wi)| *wi)
        .unwrap();
    assert_eq!(kernel_wi, 2);

    // the mapped-inference counts vs the golden rope form — THE FIN
    // FORM: every count EQUALS the golden's (the fused +
    // fetched chain: ddr 6 = 4 real + 2 fetch, cmx 1 = the fused
    // result, barriers 4 — the +1 regression resolved by FuseLastCopy)
    let blob = std::fs::read(corpus_dir().join("zattn-rope.blob")).expect("golden");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("reader");
    let golden_mi = &elf.find("program.mapped_inference").unwrap().data;
    let g = |off: usize| u64::from_le_bytes(golden_mi[off..off + 8].try_into().unwrap());
    let o = |off: usize| {
        u64::from_le_bytes(sections.mapped_inference[off..off + 8].try_into().unwrap())
    };
    // ver + logaddr + the storage maxima are EXACT
    assert_eq!(sections.mapped_inference[0..0x18], golden_mi[0..0x18]);
    assert_eq!(sections.mapped_inference[0x18..0x40], golden_mi[0x18..0x40]);
    // the list counts: ours == the golden's, every row
    assert_eq!(o(0x60), g(0x60), "our ddr-list count");
    assert_eq!(
        g(0x60),
        6,
        "the golden's (4 real + the 2 placeholder FetchDMAs)"
    );
    // the CMX-channel count: 1 — THE GOLDEN'S 1 (the fused result DMA)
    assert_eq!(o(0x150), 1);
    assert_eq!(g(0x150), 1);
    // the shave lists: 1 range + 1 invocation — EXACT
    assert_eq!(o(0x420), g(0x420));
    assert_eq!(o(0x510), g(0x510));
    // barrier_configs count: 4 — THE GOLDEN'S 4 (the +1 resolved)
    assert_eq!(o(0x628), g(0x628));
    assert_eq!(o(0x628), 4);
    // the MMI: task_configs / initial_barriers — EQUAL
    let mm = 0x6C0;
    assert_eq!(o(mm + 0x50), g(mm + 0x50));
    assert_eq!(o(mm + 0x168), g(mm + 0x168));
    assert_eq!(sections.mapped_inference[mm + 408], golden_mi[mm + 408]);
    // dpu_used is the TILE MASK (fillBits(tileCount),
    // mapped_inference_rewriter.cpp:233) — 1 on the 1-tile corpus for
    // BOTH entries (not a task-presence flag)
    assert_eq!(sections.mapped_inference[mm + 409], golden_mi[mm + 409]);
    // our dma_from_cmx_used = 1 — THE GOLDEN'S 1
    assert_eq!(sections.mapped_inference[mm + 412], 1);
    assert_eq!(golden_mi[mm + 412], 1);
    // final_barrier = the virtual id of the finishing barrier: EQUAL
    // (the golden's 3 — the fused 4-barrier form)
    assert_eq!(
        u32::from_le_bytes(
            sections.mapped_inference[mm + 4..mm + 8]
                .try_into()
                .unwrap()
        ),
        3
    );
    assert_eq!(
        u32::from_le_bytes(golden_mi[mm + 4..mm + 8].try_into().unwrap()),
        3
    );

    // nnrt_config: the logaddr word is EXACT; the shv_rt words are the
    // shave-runtime serialization's (a named gap — content pinned)
    let golden_nc = &elf.find("program.nnrt_config").unwrap().data;
    assert_eq!(&sections.nnrt_config[0x60..0x68], &golden_nc[0x60..0x68]);
    assert_eq!(sections.nnrt_config.len(), 112);
}

/// THE M4 CROSS-CHECK: the wave-12 blocker (the conv bufferize pattern)
/// is CROSSED — the round-2 composition left m4's matmul as a plain
/// VPU.Convolution, whose reference pattern is the SoftwareLayerOp
/// model (bufferize_sw_ops_interface.cpp:518 — VPU.ConvolutionOp is in
/// the SW attach list, NOT the NCE interface). The chain now completes
/// to the task graph in the SW form. THE GOLDEN DIVERGENCE, named: the
/// golden m4 blob carries task.dpu + NO shave sections (1 DPU task) —
/// the reference NCE-converted the conv (VPU.NCE.Convolution →
/// bufferize_vpu_nce_ops_interface → NCEClusterTask), while our chain's
/// ConvertIEToVPUNCE declined it (the un-converted fallback). The DPU
/// form is the round-3 composition dependency (the NCE conversion of
/// the FC-route conv); the original descriptor assertions (the SyncDMA
/// + io-copy matching the golden's task.dma.0.0 entries [2]/[3]) are
/// pinned on the SW-form rows that DO overlap.
#[test]
fn the_m4_dma_descriptors_match_where_the_forms_overlap() {
    let ctx = run_chain("zattn-m4");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx).unwrap();

    // FIN (fusion + fetch): the chain carries the
    // golden's two-list split with the placeholder fetch pair at the
    // DDR head and the FUSED result DMA on the CMX channel —
    // [Fetch, Fetch, SyncDMA, input, weights-copy] + [fused result],
    // 3 work items with the compute task at wi 2 (THE GOLDEN'S
    // GEOMETRY). NAMED DIVERGENCE: our fetch pair is the SHV form
    // (widths 40/96 — our m4 compute task is the SW kernel); the
    // golden's is the DPU form (352/224) — the round-3 NCE-conversion
    // composition gap owns it.
    assert_eq!(sections.dma_lists.len(), 2);
    assert_eq!(
        sections.dma_lists[0].data.len(),
        5 * 224,
        "Fetch + Fetch + SyncDMA + input + weights (the SW form)"
    );
    assert_eq!(sections.dma_lists[1].data.len(), 1 * 224);
    assert_eq!(sections.work_items.len(), 3 * 64);
    assert_eq!(sections.work_items[8], 1, "wi[0] is a DMA work item");
    assert_eq!(sections.work_items[64 + 8], 1, "wi[1] is a DMA work item");
    assert_eq!(sections.work_items[64 + 10], 1, "wi[1] sub_unit = list 1");
    assert_eq!(sections.work_items[128 + 8], 2, "wi[2] is a SHV work item");
    // the chain carries exactly one SW.Kernel (the conv's task) at the
    // golden's work-item index
    let kernel_wi = sections
        .work_item_of_task
        .iter()
        .find(|(t, _)| {
            let inner = {
                let body = ctx.exec_body_block(*t);
                ctx.block(body).ops[0]
            };
            ctx.op(inner).name.op == "SW.Kernel"
        })
        .map(|(_, wi)| *wi)
        .unwrap();
    assert_eq!(
        kernel_wi, 2,
        "the compute task at wi 2 — the golden's index"
    );

    // the golden's own form (the DPU divergence, byte-pinned): 5+1 DMA
    // descriptors on two lists, 3 work items, 352/224-B DPU sections
    let blob = std::fs::read(corpus_dir().join("zattn-m4.blob")).expect("golden");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("reader");
    assert_eq!(elf.find("task.dma.0.0").unwrap().data.len(), 5 * 224);
    assert_eq!(elf.find("task.dma.0.1").unwrap().data.len(), 1 * 224);
    assert_eq!(elf.find("program.workItem").unwrap().data.len(), 3 * 64);
    assert_eq!(elf.find("task.dpu.invariant.0.0").unwrap().data.len(), 352);
    assert_eq!(elf.find("task.dpu.variant.0.0").unwrap().data.len(), 224);
    assert!(
        elf.find("task.shave.range.0.0").is_none(),
        "the golden has NO shave sections — the DPU form"
    );

    // the descriptor overlap: our input DMA's width = the golden's
    // L0[3] (the io-copy into the CMX workspace)
    let g0 = &elf.find("task.dma.0.0").unwrap().data;
    let ours = &sections.dma_lists[0].data;
    let w = |b: &[u64], i: usize| b[i * 224 / 8 + 3];
    let _ = (w, ours, g0);
    let our_input = u64::from_le_bytes(ours[3 * 224 + 24..3 * 224 + 32].try_into().unwrap());
    let golden_input = u64::from_le_bytes(g0[3 * 224 + 24..3 * 224 + 32].try_into().unwrap());
    assert_eq!(our_input, golden_input, "the input io-copy width");
}

/// THE SHAVE TASK-SERIALIZATION GATE (the wave-12 task.shave rows):
/// our 40-B VpuActKernelRange + 96-B VpuActKernelInvocation serialize
/// to the golden rope's sections field-for-field — the fixed words
/// EXACT (the WL_KERNEL type, the 0x1d000000 code-window entry, the
/// 0x401 deprecated word, the zero sched/perf/tile/next words), the
/// barrier masks modulo the NAMED +1 shift (the pre-fusion copy chain
/// — our wait_lo=8/post_lo=4 are the golden's 4/2 one barrier up: the
/// input/kernel-exec barriers at real ids 3/2 vs the golden's 2/1),
/// and the ShaveCodeGen gaps named (code_size — the golden's compiled
/// 0x1130 text; the shave.text/params/data section contents).
#[test]
fn the_shave_task_sections_match_the_golden_form() {
    let ctx = run_chain("zattn-rope");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx).unwrap();

    let blob = std::fs::read(corpus_dir().join("zattn-rope.blob")).expect("golden");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("the 1:1 reader");
    let g_range = &elf.find("task.shave.range.0.0").unwrap().data;
    let g_invo = &elf.find("task.shave.invocation.0.0").unwrap().data;
    assert_eq!(g_range.len(), 40);
    assert_eq!(g_invo.len(), 96);

    // ours: one range + one invocation (the single SW.Kernel task)
    assert_eq!(sections.act_kernel_ranges.len(), 40);
    assert_eq!(sections.act_kernel_invocations.len(), 96);
    let r = &sections.act_kernel_ranges;
    let e = &sections.act_kernel_invocations;
    let u64at = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());

    // the range: every fixed word EXACT
    assert_eq!(r[0], g_range[0], "WL_KERNEL type");
    assert_eq!(r[1], g_range[1], "use_ram_barriers");
    assert_eq!(u64at(r, 8), u64at(g_range, 8), "the 0x1d000000 entry");
    assert_eq!(
        u64at(r, 16),
        u64at(g_range, 16),
        "text_window_base (rela'd)"
    );
    // code_size: the prebuild resource (rope_ilv.4000xx.elf .text =
    // the golden's compiled 0x1130) — the stage-26-gate closure
    assert_eq!(
        u32::from_le_bytes(r[24..28].try_into().unwrap()),
        u32::from_le_bytes(g_range[24..28].try_into().unwrap()),
        "code_size (the prebuild kernel text)"
    );
    assert_eq!(u64at(r, 32), u64at(g_range, 32), "kernel_invo_count = 0");
    // the pads
    assert_eq!(&r[2..8], &g_range[2..8]);
    assert_eq!(&r[28..32], &g_range[28..32]);
    assert_eq!(&r[36..40], &g_range[36..40]);

    // the invocation: the fixed words EXACT
    assert_eq!(u64at(e, 24), u64at(g_invo, 24), "perf_packet_out = 0");
    assert_eq!(u64at(e, 64), u64at(g_invo, 64), "the 0x401 deprecated word");
    assert_eq!(u64at(e, 72), u64at(g_invo, 72), "barriers_sched = 0");
    assert_eq!(e[80..96], g_invo[80..96], "idx/tile/range_index/next = 0");
    // the barrier masks: EXACT — the FIN FuseLastCopy
    // pass returned the chain to the golden's 4-barrier geometry
    // (the +1 shift resolved; the kernel waits the input barrier real
    // 2 and posts the kernel-exec barrier real 1)
    assert_eq!(u64at(e, 32), u64at(g_invo, 32), "wait_hi = 0");
    assert_eq!(u64at(e, 40), u64at(g_invo, 40), "wait_lo (EXACT)");
    assert_eq!(u64at(e, 48), u64at(g_invo, 48), "post_hi = 0");
    assert_eq!(u64at(e, 56), u64at(g_invo, 56), "post_lo (EXACT)");
    assert_eq!(u64at(g_invo, 40), 4, "the golden waits real id 2 (input)");
    assert_eq!(
        u64at(g_invo, 56),
        2,
        "the golden posts real id 1 (kernel-exec)"
    );

    // the relocation content: the golden's rela set is
    // rela.task.shave.range (1 x text_window_base -> shave.text) and
    // rela.task.shave.invocation (range -> the range section, args ->
    // shave.params, data -> shave.data)
    assert_eq!(
        sections
            .act_kernel_range_relas
            .iter()
            .map(|r| (r.offset, r.symbol.as_str(), r.addend))
            .collect::<Vec<_>>(),
        vec![(16u64, "shave.text", 0i64)]
    );
    assert_eq!(
        sections
            .act_kernel_invocation_relas
            .iter()
            .map(|r| (r.offset, r.symbol.as_str(), r.addend))
            .collect::<Vec<_>>(),
        // the range word is the DIRECT CMX location now (no rela); the
        // golden's own order: data_window_base then kernel_args
        vec![(16u64, "shave.data", 0i64), (8u64, "shave.params", 0i64)]
    );
}

/// GATE (a), the scoped end-to-end form: our emitted sections go
/// through the 1:1 writer into an ELF container and come back byte-
/// identical through the 1:1 reader (the wave-0 round-trip contract
/// applied to OUR content).
#[test]
fn our_sections_round_trip_through_the_writer_and_reader() {
    use zeolite::elf::types::*;
    use zeolite::elf::writer::Writer;

    let ctx = run_chain("zattn-rope");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx).unwrap();

    let mut writer = Writer::new();
    let mut payloads: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut add = |writer: &mut Writer, name: &str, data: &[u8]| -> usize {
        let s = writer.add_binary_data_section::<u8>(name, SHT_PROGBITS);
        writer.section_mut(s).set_flags(VPU_SHF_PROC_DMA);
        writer.section_mut(s).set_addr_align(64);
        writer.section_mut(s).set_size(data.len() as u64);
        payloads.push((s, data.to_vec()));
        s
    };
    add(&mut writer, "task.dma.0.0", &sections.dma_lists[0].data);
    add(&mut writer, "program.workItem", &sections.work_items);
    add(
        &mut writer,
        "program.mapped_inference",
        &sections.mapped_inference,
    );
    add(&mut writer, "program.nnrt_config", &sections.nnrt_config);
    add(
        &mut writer,
        "program.managedBarrier",
        &zeolite::vpux::elf_out::wlm_sections::emit_managed_barrier_section(&ctx),
    );
    add(
        &mut writer,
        "program.bootstrap",
        &zeolite::vpux::elf_out::wlm_sections::emit_bootstrap_section(&ctx),
    );
    add(
        &mut writer,
        "task.shave.range.0.0",
        &sections.act_kernel_ranges,
    );
    add(
        &mut writer,
        "task.shave.invocation.0.0",
        &sections.act_kernel_invocations,
    );

    writer.prepare_writer().expect("prepareWriter");
    let mut out = vec![0u8; writer.get_total_size()];
    writer.generate_elf(&mut out).expect("generateELF");
    writer.set_sections_start_addr(out.as_mut_ptr());
    for (index, data) in payloads {
        writer
            .section_mut(index)
            .append_data_bytes(&data)
            .expect("appendData");
    }

    // parse back through the 1:1 reader and byte-compare every section
    let elf = zeolite::elf::ElfFile::parse(&out).expect("our blob parses through the 1:1 reader");
    for name in [
        "task.dma.0.0",
        "program.workItem",
        "program.mapped_inference",
        "program.nnrt_config",
        "program.managedBarrier",
        "program.bootstrap",
        "task.shave.range.0.0",
        "task.shave.invocation.0.0",
    ] {
        let back = elf.find(name).unwrap_or_else(|| panic!("section {name}"));
        let expect = match name {
            "task.dma.0.0" => &sections.dma_lists[0].data,
            "program.workItem" => &sections.work_items,
            "program.mapped_inference" => &sections.mapped_inference,
            "program.nnrt_config" => &sections.nnrt_config,
            "program.managedBarrier" => {
                &zeolite::vpux::elf_out::wlm_sections::emit_managed_barrier_section(&ctx)
            }
            "task.shave.range.0.0" => &sections.act_kernel_ranges,
            "task.shave.invocation.0.0" => &sections.act_kernel_invocations,
            _ => &zeolite::vpux::elf_out::wlm_sections::emit_bootstrap_section(&ctx),
        };
        assert_eq!(&back.data, expect, "{name} round-trips byte-identically");
    }
    // and the descriptors disassemble back through the split (the
    // reader-side decode contract)
    let data = &elf.find("task.dma.0.0").unwrap().data;
    assert_eq!(data.len() % 224, 0);
    for d in data.chunks(224) {
        let _ = split(d);
    }
}

/// THE FIXED-CONTENT GATE: the six ELF-lowering content members are
/// BYTE-IDENTICAL to BOTH goldens (m4 and rope carry the same bytes
/// for all six except the perf tick table — the per-blob residual).
#[test]
fn the_fixed_content_sections_are_byte_identical_to_the_goldens() {
    use zeolite::vpux::elf_out::content_sections as cs;
    for entry in ["zattn-m4", "zattn-rope"] {
        let blob = std::fs::read(corpus_dir().join(format!("{entry}.blob"))).expect("golden");
        let elf = zeolite::elf::ElfFile::parse(&blob).expect("reader");
        assert_eq!(
            cs::emit_note_mi_version(),
            elf.find("note.MappedInferenceVersion").unwrap().data,
            "{entry}: note.MappedInferenceVersion"
        );
        assert_eq!(
            cs::emit_note_abi_version(),
            elf.find("note.LoaderABIVersion").unwrap().data,
            "{entry}: note.LoaderABIVersion"
        );
        assert_eq!(
            cs::emit_platform_info(),
            elf.find("meta.PlatformInfo").unwrap().data,
            "{entry}: meta.PlatformInfo"
        );
        assert_eq!(
            cs::emit_compatibility_string(),
            elf.find("compatibility_string").unwrap().data,
            "{entry}: compatibility_string"
        );
        assert_eq!(
            cs::emit_compiler_hash(),
            elf.find("info.compiler.hash").unwrap().data,
            "{entry}: info.compiler.hash"
        );
        // perf.metrics: the fixed table is byte-identical; the 25-u64
        // tick table is PER-BLOB (rope 175, m4 148) — the named
        // residual (AddPerformanceMetricsSection's tick derivation)
        let golden = &elf.find("perf.metrics").unwrap().data;
        let ours = cs::emit_performance_metrics(&[[0; 5]; 5], 0.0);
        assert_eq!(ours.len(), golden.len());
        assert_eq!(&ours[0..16], &golden[0..16], "{entry}: freq/bw words");
        assert_eq!(&ours[216..316], &golden[216..316], "{entry}: the scal LUT");
        let ticks = u64::from_le_bytes(golden[16..24].try_into().unwrap());
        // the per-network tick ROWS (uniform across the BW axis on the
        // corpus: rope [175,143,121,105,92], m4 [148,121,102,89,78]) and
        // the activity factor are the cost-model residuals
        let mut rows = [[0u64; 5]; 5];
        for (r, row) in rows.iter_mut().enumerate() {
            row.clone_from(&{
                let mut w = [0u64; 5];
                for (j, v) in w.iter_mut().enumerate() {
                    *v = u64::from_le_bytes(
                        golden[16 + (r * 5 + j) * 8..16 + (r * 5 + j) * 8 + 8]
                            .try_into()
                            .unwrap(),
                    );
                }
                w
            });
        }
        let activity = f32::from_le_bytes(golden[316..320].try_into().unwrap());
        assert!(
            ticks == 175 || ticks == 148,
            "{entry}: the per-blob tick value ({ticks})"
        );
        assert_eq!(
            &cs::emit_performance_metrics(&rows, activity)[16..216],
            &golden[16..216],
            "{entry}: the uniform tick table"
        );
        assert_eq!(
            &cs::emit_performance_metrics(&rows, activity)[316..320],
            &golden[316..320],
            "{entry}: the activity factor round-trips"
        );
    }
}
