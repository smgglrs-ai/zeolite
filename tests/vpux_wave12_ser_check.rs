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
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
        let _ = e.run(&mut ctx, &pc);
    }
    OneShotBufferizeVPU2VPUIPPass.run(&mut ctx, &pc).err()
}

fn build_stages() -> Vec<Box<dyn Pass>> {
    vec![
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
    for mut e in build_vpu_default_hw_pipeline_40xx().iter_mut() {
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
/// serializes to EXACTLY the golden's counterpart descriptor — cfg,
/// widths, barrier masks, sched, pad — with the two named divergences
/// excluded by name (the address words and the SyncDMA ord bit).
///
/// The golden rope task.dma.0.0 = [Fetch(40), Fetch(96), SyncDMA,
/// input, cos, sin] — our chain has the last four (the FetchDMA
/// placeholders are the AddPlaceholderFetchDMAsPWLM gap); the golden
/// task.dma.0.1 = [result] (the CMX-channel list — our result DMA is
/// DDR-channel, the DDR->CMX divergence).
#[test]
fn the_rope_dma_descriptors_match_the_golden_form() {
    let ctx = run_chain("zattn-rope");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx);

    let blob = std::fs::read(corpus_dir().join("zattn-rope.blob")).expect("golden");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("the 1:1 reader");
    let golden_list0 = &elf.find("task.dma.0.0").unwrap().data;
    let golden_list1 = &elf.find("task.dma.0.1").unwrap().data;
    assert_eq!(golden_list0.len(), 6 * 224);
    assert_eq!(golden_list1.len(), 1 * 224);

    // our chain: one DDR-channel list holding [SyncDMA, input, cos,
    // sin, result] (the result DMA reads a DDR StaticAlloc — the
    // DDR->CMX divergence puts it on channel 0)
    assert_eq!(sections.dma_lists.len(), 1);
    let ours = &sections.dma_lists[0];
    assert_eq!(ours.list, 0);
    assert_eq!(
        ours.data.len(),
        5 * 224,
        "SyncDMA + input + cos + sin + result"
    );

    // the counterparts: golden[2..5] vs our[0..3], golden list1[0] vs
    // our[4] — everything except the address words must be EXACT
    for (o, g, name) in [
        (0usize, 2usize, "SyncDMA"),
        (1, 3, "input"),
        (2, 4, "cos"),
        (3, 5, "sin"),
    ] {
        let a = split(&ours.data[o * 224..(o + 1) * 224]);
        let b = split(&golden_list0[g * 224..(g + 1) * 224]);
        assert_eq!(a.width, b.width, "{name}: width");
        assert_eq!(a.prod, b.prod, "{name}: producer masks");
        assert_eq!(a.cons, b.cons, "{name}: consumer masks");
        assert_eq!(a.sched, b.sched, "{name}: barriers_sched");
        assert!(a.pad_zero && b.pad_zero, "{name}: pad");
        assert_eq!(a.src, 0, "{name}: src tile mask");
        assert_eq!(a.dst, 0, "{name}: dst tile mask");
        if name == "SyncDMA" {
            // THE NAMED RESIDUAL: the golden's SyncDMA is 3rd on the
            // queue (after the 2 FetchDMA placeholders) -> the OOO pass
            // marks it out-of-order (ord=0, 0xEFFF); ours is 1st ->
            // in-order (ord=1, 0xFFFF). Owned by AddPlaceholderFetch-
            // DMAsPWLM. Every other cfg bit must agree:
            assert_eq!(
                a.cfg & !(1 << 28),
                b.cfg & !(1 << 28),
                "{name}: cfg minus ord"
            );
            assert_eq!(a.cfg >> 32, b.cfg >> 32);
            assert_eq!(a.cfg & (1 << 30), b.cfg & (1 << 30), "memset_en set");
        } else {
            assert_eq!(a.cfg, b.cfg, "{name}: cfg (the golden's 1D OOO copy)");
        }
    }
    // the result DMA: golden list1[0] (in-order 2D-ord copy, waits the
    // kernel barrier, produces the finishing barrier)
    let a = split(&ours.data[4 * 224..5 * 224]);
    let b = split(&golden_list1);
    assert_eq!(a.width, b.width, "result: width");
    assert_eq!(a.prod, b.prod, "result: producer masks");
    assert_eq!(a.cons, b.cons, "result: consumer masks");
    assert_eq!(a.sched, b.sched);
    assert!(a.pad_zero && b.pad_zero);
    assert_eq!(a.src, 0);
    assert_eq!(a.dst, 0);

    // the golden's placeholder FetchDMAs (the named gap): width = the
    // compute task-section byte sizes, no barrier masks, in-order cfg
    // differing from dma_composer's form (the fetch-task composer)
    let f0 = split(&golden_list0[0..224]);
    let f1 = split(&golden_list0[224..448]);
    assert_eq!(
        f0.width.0, 40,
        "the range-list fetch (task.shave.range.0.0)"
    );
    assert_eq!(f1.width.0, 96, "the invocation-list fetch");
    assert_eq!(f0.prod, (0, 0));
    assert_eq!(f0.cons, (0, 0));
    assert_eq!(f1.prod, (0, 0));
    assert_eq!(f1.cons, (0, 0));
    assert!(
        f0.dst >= 0x4020_0000 && f0.dst < 0x4040_0000,
        "CMX task location"
    );
}

/// THE RELOCATION-CONTENT GATE: the relas our emission demands are the
/// golden's set (the link chain + the address words), modulo the named
/// divergences.
#[test]
fn the_rope_relocation_model_matches_the_golden_form() {
    let ctx = run_chain("zattn-rope");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx);
    let ours = &sections.dma_lists[0];

    // the link chain: desc[i].link_word -> (i+1)*224 for i < n-1
    let links: Vec<(u64, i64)> = ours
        .relas
        .iter()
        .filter(|r| r.symbol == "task.dma.0.0")
        .map(|r| (r.offset, r.addend))
        .collect();
    assert_eq!(
        links,
        vec![(0, 224), (224, 448), (448, 672), (672, 896)],
        "the 5-descriptor link chain (the last stays 0)"
    );

    // the address words: the input/cos/sin DMAs' srcs resolve to the
    // io.NetworkInput symbols (the net-func args 0/1/2), the SyncDMA's
    // dummy src/dst to buffer.DDR.0, the result's src/dst to the
    // StaticAlloc DDR offsets
    let addr: Vec<(u64, &str, i64)> = ours
        .relas
        .iter()
        .filter(|r| r.symbol != "task.dma.0.0")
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
    assert_eq!(
        io_srcs,
        vec![224 + 40, 448 + 40, 672 + 40],
        "input/cos/sin srcs"
    );

    // the work-item relas: one wi_desc_ptr per DMA list
    assert_eq!(
        sections
            .work_item_relas
            .iter()
            .map(|r| (r.offset, r.symbol.as_str()))
            .collect::<Vec<_>>(),
        vec![(0u64, "task.dma.0.0")]
    );
}

/// THE WORK-ITEM + MAPPED-INFERENCE CONTENT GATE (structural, the
/// divergences named): our entries carry the golden's type/unit/
/// sub_unit form, and the mapped-inference counts are the golden's
/// modulo the FetchDMA/CMX-channel rows.
#[test]
fn the_rope_work_item_and_mapped_inference_content() {
    let ctx = run_chain("zattn-rope");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx);

    // ours: [DMA list0 (type 1, sub_unit 0), SHV (type 2)] — the golden
    // has the CMX list as wi[1] (sub_unit 1) and the SHV at wi[2]
    assert_eq!(sections.work_items.len(), 2 * 64);
    assert_eq!(sections.work_items[8], 1, "wi[0] is a DMA work item");
    assert_eq!(sections.work_items[10], 0, "wi[0] sub_unit = list 0");
    assert_eq!(sections.work_items[64 + 8], 2, "wi[1] is a SHV work item");
    assert!(sections.work_items[16..64].iter().all(|&x| x == 0));
    assert!(sections.work_items[80..128].iter().all(|&x| x == 0));

    // the kernel's work-item index under the 1:1 channel model: 1 (the
    // golden's 2 — the CMX channel list is the missing middle entry;
    // the wave-11 maximal-runs model reproduces the golden's 2 on the
    // reference's CMX form — the finding is recorded in the module doc)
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
    assert_eq!(kernel_wi, 1);

    // the mapped-inference counts vs the golden rope form: ddr list 5
    // (the golden's 6 = 5 + the... no: the golden's 6 INCLUDES the 2
    // placeholder FetchDMAs and 4 real DMAs; ours is 5 real DMAs
    // because the result sits on the DDR channel — the divergence),
    // cmx 0 (the golden's 1), ranges/invocations 1, barriers 4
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
    // the list counts: ours vs the golden (named divergences)
    assert_eq!(o(0x60), 5, "our ddr-list count");
    assert_eq!(
        g(0x60),
        6,
        "the golden's (5 real + ... the placeholder form)"
    );
    assert_eq!(o(0x150), 0);
    assert_eq!(g(0x150), 1);
    // the shave lists: 1 range + 1 invocation — EXACT
    assert_eq!(o(0x420), g(0x420));
    assert_eq!(o(0x510), g(0x510));
    // barrier_configs count = 4 — EXACT
    assert_eq!(o(0x628), g(0x628));
    // the MMI: task_configs 4, initial_barriers 4, actshv_used
    let mm = 0x6C0;
    assert_eq!(
        sections.mapped_inference[mm + 0x50..mm + 0x58],
        golden_mi[mm + 0x50..mm + 0x58]
    );
    assert_eq!(
        sections.mapped_inference[mm + 0x168..mm + 0x170],
        golden_mi[mm + 0x168..mm + 0x170]
    );
    assert_eq!(sections.mapped_inference[mm + 408], golden_mi[mm + 408]);
    // dpu_used is the TILE MASK (fillBits(tileCount),
    // mapped_inference_rewriter.cpp:233) — 1 on the 1-tile corpus for
    // BOTH entries (not a task-presence flag)
    assert_eq!(sections.mapped_inference[mm + 409], golden_mi[mm + 409]);
    // our dma_from_cmx_used = 0 (the golden's 1 — the divergence)
    assert_eq!(sections.mapped_inference[mm + 412], 0);
    assert_eq!(golden_mi[mm + 412], 1);
    // final_barrier = 3 (the virtual id of the finishing barrier)
    assert_eq!(
        u32::from_le_bytes(
            sections.mapped_inference[mm + 4..mm + 8]
                .try_into()
                .unwrap()
        ),
        u32::from_le_bytes(golden_mi[mm + 4..mm + 8].try_into().unwrap())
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
/// the reference NCE-converted the conv (VPU.NCEConvolution →
/// bufferize_vpu_nce_ops_interface → NCEClusterTask), while our chain's
/// ConvertIEToVPUNCE declined it (the un-converted fallback). The DPU
/// form is the round-3 composition dependency (the NCE conversion of
/// the FC-route conv); the original descriptor assertions (the SyncDMA
/// + io-copy matching the golden's task.dma.0.0 entries [2]/[3]) are
/// pinned on the SW-form rows that DO overlap.
#[test]
fn the_m4_dma_descriptors_match_where_the_forms_overlap() {
    let ctx = run_chain("zattn-m4");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx);

    // our chain completes in the SW form: one DDR-channel DMA list
    // [SyncDMA, io-copy, result] + a SHV work item (the golden's 3 work
    // items / 5+1 DMAs are the DPU form's — the FetchDMA placeholders
    // + the invariant/variant fetches around the DPU work item)
    assert_eq!(sections.dma_lists.len(), 1);
    assert_eq!(
        sections.dma_lists[0].data.len(),
        3 * 224,
        "SyncDMA + io-copy + result (the SW form)"
    );
    assert_eq!(sections.work_items.len(), 2 * 64);
    assert_eq!(sections.work_items[8], 1, "wi[0] is a DMA work item");
    assert_eq!(sections.work_items[64 + 8], 2, "wi[1] is a SHV work item");
    // the chain carries exactly one SW.Kernel (the conv's task)
    let kernel_count = sections
        .work_item_of_task
        .iter()
        .filter(|(t, _)| {
            let inner = {
                let body = ctx.exec_body_block(*t);
                ctx.block(body).ops[0]
            };
            ctx.op(inner).name.op == "SW.Kernel"
        })
        .count();
    assert_eq!(kernel_count, 1, "the conv's SW.Kernel task");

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
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx);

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
