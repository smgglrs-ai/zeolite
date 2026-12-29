//! The BACKEND-FINALIZATION gate (docs/vpux-fin-report.md):
//! FuseLastCopy (the +1-barrier regression), the FetchDMA
//! placeholders (the descriptor-group fetches), and ShaveCodeGen
//! (corpus-scoped — the shave.params emitter + the honest boundary).
//!
//! The rope entry (zattn-rope) is the byte-gate corpus member whose
//! task form our chain reproduces; every gate below compares our
//! emitted sections against its golden blob field-for-field, with
//! every residual NAMED and owned.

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

/// The SW.Kernel task of the chain.
fn shv_task(ctx: &IrContext) -> zeolite::vpux::ir::OpId {
    ctx.walk_block(ctx.module_block())
        .into_iter()
        .find(|&o| {
            if ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "Task" {
                let body = ctx.exec_body_block(o);
                let inner = ctx.op(ctx.block(body).ops[0]).name.clone();
                return inner.dialect == "VPUIP" && inner.op == "SW.Kernel";
            }
            false
        })
        .expect("the SW.Kernel task")
}

/// THE SHAVE.PARAMS GATE: our sw_params::MemRefData blob vs the golden
/// rope's (488 B) — the header array field-for-field, with the two
/// named residuals (the dataAddr CMX workspace words and the strides
/// normalization).
#[test]
fn the_rope_shave_params_match_the_golden_headers() {
    let ctx = run_chain("zattn-rope");
    let task = shv_task(&ctx);
    let ours = zeolite::vpux::shave_codegen::shave_params::emit_shave_params(&ctx, task);
    for m in 0..4 {
        println!(
            "PARAMS[{m}] dataAddr={:#x}",
            u64::from_le_bytes(ours.data[m * 40..m * 40 + 8].try_into().unwrap())
        );
    }

    let blob = std::fs::read(corpus_dir().join("zattn-rope.blob")).expect("golden");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("reader");
    let golden = &elf.find("shave.params").unwrap().data;
    assert_eq!(golden.len(), 488);

    // GQA6 RECONCILE: the params CHUNK is the CONTENT (4 memrefs + the
    // separator + the arrays, 360 B); the golden section's 488 =
    // 360 + the ONE section-level 128-B prefetch pad
    // (emit_shave_params_section) — the per-chunk tail was the
    // single-chunk special case mistaken for the general form (the
    // golden gqa's 20 chunks step 320/192/384 content-aligned)    assert_eq!(ours.data.len(), 360, "the golden rope's params chunk size");    // the four MemRefData headers: every derivable field EXACT
    for m in 0..4 {
        let o = &ours.data[m * 40..(m + 1) * 40];
        let g = &golden[m * 40..(m + 1) * 40];
        let u32at = |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let u64at = |b: &[u8], i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        // dataAddr (+0): FeasibleAllocation's CMX workspace — THE
        // GOLDEN'S EXACT WORDS (input 0x40218000, cos 0x40218400, sin
        // 0x40218500, the output 0x40218200 — the sortUsedBuffers
        // packing). The FIN residual is CLOSED.
        let golden_addrs = [0x4021_8000u64, 0x4021_8400, 0x4021_8500, 0x4021_8200];
        assert_eq!(
            u64at(o, 0),
            golden_addrs[m],
            "our memref[{m}] dataAddr (the golden's)"
        );
        assert_eq!(u32at(o, 8), u32at(g, 8), "isStatic = 1");
        assert_eq!(u32at(o, 12), u32at(g, 12), "numDims = 4");
        // dimsAddr/stridesAddr: the self-relative reloc placeholders
        // (0) + the golden's rela set below
        assert_eq!(u32at(o, 24), u32at(g, 24), "dataType = NN_FP16");
        assert_eq!(u64at(o, 28), u64at(g, 28), "dimsOrder = 0x4321");
        assert_eq!(u32at(o, 36), u32at(g, 36), "location = NN_CMX");
    }
    // the separator word (observed 1 on the rope golden)
    assert_eq!(
        u64::from_le_bytes(ours.data[160..168].try_into().unwrap()),
        u64::from_le_bytes(golden[160..168].try_into().unwrap())
    );
    // the dims arrays: memory-order [256,1,1,1] / [128,1,1,1] x2 /
    // [256,1,1,1] — EXACT vs the golden
    for m in 0..4 {
        let dims_off = match m {
            0 => 168,
            1 => 184,
            2 => 200,
            _ => 312,
        };
        let ours_dims: Vec<i32> = ours.data[dims_off..dims_off + 16]
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let golden_dims: Vec<i32> = golden[dims_off..dims_off + 16]
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(ours_dims, golden_dims, "memref[{m}] dims (memory order)");
    }
    // the self-relative relocation set: the golden's 8 rela offsets
    // (0x10/0x14 per memref) with our array addends
    assert_eq!(
        ours.relas.iter().map(|r| r.offset).collect::<Vec<_>>(),
        vec![0x10u64, 0x38, 0x60, 0x14, 0x3c, 0x64, 0x88, 0x8c],
        "the golden's dimsAddr/stridesAddr rela offsets (the input group's dims, then its strides, then the output's)"
    );
    // THE FULL-BLOB CHECK: with dataAddr + strides closed, the whole
    // 488-B params section must be byte-identical to the golden's —
    // GQA6 RECONCILE: the chunk (360 B) + the ONE section-level 128-B
    // prefetch pad; the golden's tail bytes must be that pad
    assert_eq!(
        &ours.data[..],
        &golden[..360],
        "the full shave.params chunk"
    );
    assert!(
        golden[360..].iter().all(|&b| b == 0),
        "the golden's 128-B section pad"
    ); // the strides arrays: the insertBinaryStridesIntoVector unit-dim
       // normalization — byte-exact vs the golden ([16,4096,4096,4096] on
       // the input/out, [16,2048,2048,2048] on cos/sin)
    for m in 0..4 {
        let strides_off = match m {
            0 => 216,
            1 => 248,
            2 => 280,
            _ => 328,
        };
        let ours_s: Vec<i64> = ours.data[strides_off..strides_off + 32]
            .chunks(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let golden_s: Vec<i64> = golden[strides_off..strides_off + 32]
            .chunks(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(ours_s, golden_s, "memref[{m}] strides (memory order)");
    }
}

/// THE FIN SUMMARY GATE: the rope chain's post-tail geometry — 4
/// barriers (the golden's table), the 6+1 DMA descriptors (the fetch
/// pair + the fused result), and the SHV work item's desc_ptr.
#[test]
fn the_rope_fused_and_fetched_geometry() {
    let ctx = run_chain("zattn-rope");
    // the barrier count: 4 — THE GOLDEN'S (FuseLastCopy resolved the
    // ncebuf +1 regression)
    let n_barriers = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPURT" && ctx.op(o).name.op == "ConfigureBarrier")
        .count();
    assert_eq!(n_barriers, 4);

    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx).unwrap();
    // the DMA lists: 6 (DDR: the fetch pair + SyncDMA + 3 io) + 1 (the
    // fused result on the CMX channel)
    assert_eq!(sections.dma_lists[0].data.len(), 6 * 224);
    assert_eq!(sections.dma_lists[1].data.len(), 1 * 224);
    // the fetch pair: the golden's widths + dsts (the task locations)
    let w = |i: usize| {
        u32::from_le_bytes(
            sections.dma_lists[0].data[i * 224 + 24..i * 224 + 28]
                .try_into()
                .unwrap(),
        )
    };
    let dst = |i: usize| {
        u64::from_le_bytes(
            sections.dma_lists[0].data[i * 224 + 48..i * 224 + 56]
                .try_into()
                .unwrap(),
        )
    };
    assert_eq!((w(0), w(1)), (40, 96), "the range/invocation fetch widths");
    assert_eq!(dst(0), 0x4020_40D8, "the range fetch dst (slot 31)");
    assert_eq!(dst(1), 0x4020_51A0, "the invocation fetch dst (slot 31)");
    // the SHV work item's desc_ptr = the invocation location
    assert_eq!(
        u64::from_le_bytes(sections.work_items[2 * 64..2 * 64 + 8].try_into().unwrap()),
        0x4020_51A0
    );

    // the managedBarrier table: BYTE-IDENTICAL (the wave-11 gate,
    // restored — checked here as the FIN summary)
    let blob = std::fs::read(corpus_dir().join("zattn-rope.blob")).expect("golden");
    let elf = zeolite::elf::ElfFile::parse(&blob).expect("reader");
    assert_eq!(
        zeolite::vpux::elf_out::wlm_sections::emit_managed_barrier_section(&ctx),
        &elf.find("program.managedBarrier").unwrap().data[..]
    );
    assert_eq!(
        zeolite::vpux::elf_out::wlm_sections::emit_bootstrap_section(&ctx),
        &elf.find("program.bootstrap").unwrap().data[..]
    );
}

/// THE M4 CROSS-CHECK: the same machinery on the m4 chain — the fetch
/// pair lands in the SHV form (widths 40/96 — our compute task is the
/// SW kernel; the golden's DPU 352/224 pair is the round-3
/// NCE-conversion composition gap, NAMED), the fused result DMA on the
/// CMX channel, and the GenericReshape replay path exercised.
#[test]
fn the_m4_fused_and_fetched_geometry() {
    let ctx = run_chain("zattn-m4");
    let sections = zeolite::vpux::elf_out::task_sections::emit_task_sections(&ctx).unwrap();
    assert_eq!(sections.dma_lists[0].data.len(), 5 * 224);
    assert_eq!(sections.dma_lists[1].data.len(), 1 * 224);
    let w = |i: usize| {
        u32::from_le_bytes(
            sections.dma_lists[0].data[i * 224 + 24..i * 224 + 28]
                .try_into()
                .unwrap(),
        )
    };
    // the NAMED divergence: our SHV-form fetch pair vs the golden m4's
    // DPU form (352/224) — the round-3 NCE conversion owns it
    assert_eq!((w(0), w(1)), (40, 96));
    // the fused result: the kernel output goes straight to the network
    // output arg (the GenericReshape replay — m4's chain carries the
    // cast form)
    let result = &sections.dma_lists[1].data;
    let cfg = u64::from_le_bytes(result[16..24].try_into().unwrap());
    assert_eq!(cfg, 0x0001_0000_BFFF_F000, "the fused result (in-order)");
    let width = u32::from_le_bytes(result[24..28].try_into().unwrap());
    assert_eq!(width, 64, "[4,8] f16 — the m4 output");
}
