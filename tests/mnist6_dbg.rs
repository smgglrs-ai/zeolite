//! mnist6 debug harness — the barrier real-id permutation hunt.
//!
//! Runs the full mnist-12 chain and dumps the post-tail barrier state
//! (ConfigureBarrier ids/pages/locs, the task order with wait/post id
//! sets) + the emitted blob, diffed against the golden. The reference's
//! own LOG_TRACE run (docs/vpux-mnist5-report.md, the oracle trace)
//! pins the expected state:
//!   start=7 conv1w-B=6 conv1-B=5 conv2w-B=4 conv2-B=3 fcw-B=2 fc-B=1
//!   out16-B=0 SHV-B=9 finishing=8
//!   (page 0 = EIGHT barriers incl. out16-B; page 1 = [SHV-B, finishing]).

use std::path::PathBuf;

use zeolite::vpux::backend::lower_vpu2_vpuip::{
    AddBuffersForNetResultsPass, OneShotBufferizeVPU2VPUIPPass,
};
use zeolite::vpux::backend::npu40xx::run_default_hw_tail;
use zeolite::vpux::backend::vpu_pipeline::build_vpu_default_hw_pipeline_40xx;
use zeolite::vpux::conversion::convert_layers_to_vpu::ConvertLayers2VPUPass;
use zeolite::vpux::elf_out::blob::{emit_blob, PerfInput};
use zeolite::vpux::frontend::ie::{import_network, ImportNetworkConfig};
use zeolite::vpux::frontend::ir_ext::IeModule;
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

fn run_chain_with_module(name: &str) -> (IrContext, IeModule<'static>) {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join(format!("{name}.xml"))).unwrap();
    let bin = std::fs::read(dir.join(format!("{name}.bin"))).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut stages: Vec<Box<dyn Pass>> = vec![
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
        Box::new(SwishFusionPass),
        Box::new(zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
            enable_grouped_matmul: false,
        }),
        Box::new(CanonicalizerPass),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(zeolite::vpux::passes::use_user_precision::UseUserPrecisionPass),
        Box::new(CanonicalizerPass),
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
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass),
        Box::new(zeolite::vpux::passes::convert_batched_layer_to_1n::ConvertBatchedLayerTo1NPass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(zeolite::vpux::passes::propagate_transpose::PropagateTransposePass),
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
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass),
        Box::new(zeolite::vpux::passes::adjust_input_shape::AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass,
        ),
        Box::new(zeolite::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ];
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
    let _ = run_default_hw_tail(&mut ctx, &pc);
    (ctx, unsafe {
        std::mem::transmute::<IeModule, IeModule<'static>>(module)
    })
}

fn short_loc(ctx: &IrContext, op: zeolite::vpux::ir::OpId) -> String {
    let loc = format!("{:?}", ctx.op(op).loc);
    // keep the last two location tags — enough to identify the barrier
    let tags: Vec<&str> = loc.rsplit('"').filter(|s| !s.is_empty()).collect();
    let mut out: Vec<&str> = Vec::new();
    for t in tags.iter().take(4) {
        out.push(t);
    }
    out.reverse();
    out.join("|")
}

/// Dump the post-tail barrier state: the ConfigureBarrier table (IR
/// order, id, page, loc) and the task order with wait/post id sets.
#[test]
fn mnist6_barrier_state_dump() {
    let (ctx, _module) = run_chain_with_module("mnist-12");
    std::fs::create_dir_all("/tmp/opencode/mnist6").unwrap();

    let mut out = String::new();
    out.push_str("== ConfigureBarrier table (IR walk order) ==\n");
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "ConfigureBarrier" {
            let id = ctx
                .get_attr(op, "id")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            let page = ctx
                .get_attr(op, "wlmPage")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            let final_b = ctx.get_attr(op, "isFinalBarrier").is_some();
            let start_b = ctx.get_attr(op, "isStartBarrier").is_some();
            out.push_str(&format!(
                "  id={id:2} page={page} final={final_b} start={start_b} loc={}\n",
                short_loc(&ctx, op)
            ));
        }
    }

    out.push_str("== task order (waits/posts as barrier IDS) ==\n");
    let id_of = |v: zeolite::vpux::ir::ValueId| -> i64 {
        match ctx.value(v).def {
            zeolite::vpux::ir::ValueDef::OpResult { op, .. } => ctx
                .get_attr(op, "id")
                .and_then(|a| a.as_int())
                .unwrap_or(-1),
            _ => -1,
        }
    };
    let mut n = 0;
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.dialect == "VPURT" && ctx.op(op).name.op == "Task" {
            let seg = ctx
                .get_attr(op, "operandSegmentSizes")
                .and_then(|a| a.as_int_array())
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![0, ctx.op(op).operands.len() as i64]);
            let operands = ctx.op(op).operands.clone();
            let waits: Vec<i64> = operands[..seg[0] as usize]
                .iter()
                .map(|&v| id_of(v))
                .collect();
            let posts: Vec<i64> = operands[seg[0] as usize..]
                .iter()
                .map(|&v| id_of(v))
                .collect();
            let page = ctx
                .get_attr(op, "wlmPage")
                .and_then(|a| a.as_int())
                .unwrap_or(-1);
            // the inner op name + a hint of what it is
            let body = ctx.exec_body_block(op);
            let inner = ctx.block(body).ops[0];
            let inner_name = format!("{}.{}", ctx.op(inner).name.dialect, ctx.op(inner).name.op);
            let hint = short_loc(&ctx, inner);
            out.push_str(&format!(
                "  task[{n:2}] page={page} {inner_name:24} waits={waits:?} posts={posts:?} loc={hint}\n"
            ));
            n += 1;
        }
    }
    std::fs::write("/tmp/opencode/mnist6/barrier_state.txt", &out).unwrap();
    println!("{out}");
}

/// The full-blob diff (the mission gate's current state).
#[test]
fn mnist6_blob_diff() {
    let (ctx, module) = run_chain_with_module("mnist-12");
    let perf = PerfInput {
        ticks: [[494; 5], [404; 5], [342; 5], [296; 5], [262; 5]],
        // the golden mnist's own activity factor (0.0471053868...)
        activity_factor: f32::from_bits(0x3D40_F194),
    };
    let blob = emit_blob(&ctx, &module, &perf).expect("the mnist blob emission");
    std::fs::create_dir_all("/tmp/opencode/mnist6").unwrap();
    std::fs::write("/tmp/opencode/mnist6/ours.blob", &blob).unwrap();
    let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();
    let report = zeolite::vpux::diff::diff_blobs(&blob, &golden);
    let rendered = zeolite::vpux::diff::render_report(&report);
    std::fs::write("/tmp/opencode/mnist6/diff.txt", &rendered).unwrap();
    println!("{rendered}");
}

/// Hexdump ours-vs-golden around each divergent payload offset, for the
/// six remaining sections (word-level attribution).
#[test]
fn mnist6_section_hexdumps() {
    let (ctx, module) = run_chain_with_module("mnist-12");
    let perf = PerfInput {
        ticks: [[494; 5], [404; 5], [342; 5], [296; 5], [262; 5]],
        // the golden mnist's own activity factor (0.0471053868...)
        activity_factor: f32::from_bits(0x3D40_F194),
    };
    let blob = emit_blob(&ctx, &module, &perf).expect("the mnist blob emission");
    let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();

    // section payload extraction (the same walk the differ uses): find
    // the section by name in both ELF headers
    fn section_payload(buf: &[u8], want: &str) -> Option<(u64, Vec<u8>)> {
        let mut r = 0usize;
        r += 16;
        let e_shoff = u64_at(buf, r + 0x28 - 16);
        let e_shentsize = u16_at(buf, r + 0x3a - 16) as usize;
        let e_shnum = u16_at(buf, r + 0x3c - 16) as usize;
        let e_shstrndx = u16_at(buf, r + 0x3e - 16) as usize;
        let shstr_off = u64_at(buf, e_shoff as usize + e_shstrndx * e_shentsize + 0x18) as usize;
        for i in 0..e_shnum {
            let sh = e_shoff as usize + i * e_shentsize;
            let name_off = u32_at(buf, sh) as usize;
            let name = cstr_at(buf, shstr_off + name_off)?;
            if name == want {
                let off = u64_at(buf, sh + 0x18) as usize;
                let size = u64_at(buf, sh + 0x20) as usize;
                return Some((off as u64, buf[off..off + size].to_vec()));
            }
        }
        None
    }
    fn u64_at(b: &[u8], o: usize) -> u64 {
        u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
    }
    fn u32_at(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
    }
    fn u16_at(b: &[u8], o: usize) -> u16 {
        u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
    }
    fn cstr_at(b: &[u8], o: usize) -> Option<String> {
        let e = b[o..].iter().position(|&c| c == 0)?;
        Some(String::from_utf8_lossy(&b[o..o + e]).into_owned())
    }

    let mut out = String::new();
    for name in [
        "task.shave.invocation.0.0",
        "task.dpu.invariant.0.0",
        "task.dpu.variant.0.0",
        "task.dma.0.0",
        "MetadataSection",
        "buffer.Constant.0.constant",
    ] {
        let (Some((_oa, ours)), Some((_ga, gold))) =
            (section_payload(&blob, name), section_payload(&golden, name))
        else {
            out.push_str(&format!("== {name}: MISSING ==\n"));
            continue;
        };
        // first divergence
        let first = ours
            .iter()
            .zip(gold.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(ours.len());
        out.push_str(&format!(
            "== {name}: {} B, first diff at +{first:#x} ==\n",
            ours.len()
        ));
        // dump every differing u32 word with its offset (cap 400 words)
        let mut shown = 0;
        let mut o = 0usize;
        while o + 4 <= ours.len() && shown < 400 {
            let w = u32_at(&ours, o);
            let g = u32_at(&gold, o);
            if w != g {
                out.push_str(&format!("  +{o:#06x}: ours={w:#010x} golden={g:#010x}\n"));
                shown += 1;
            }
            o += 4;
        }
        if shown >= 400 {
            out.push_str("  ... (capped at 400 words)\n");
        }
    }
    std::fs::write("/tmp/opencode/mnist6/words.txt", &out).unwrap();
    println!("{out}");
}

/// Full decode of the 5 DPU invariants + variants and the 12 DMA
/// descriptors in both blobs (the differing fields with context).
#[test]
fn mnist6_full_task_decode() {
    let (ctx, module) = run_chain_with_module("mnist-12");
    let perf = PerfInput {
        ticks: [[494; 5], [404; 5], [342; 5], [296; 5], [262; 5]],
        // the golden mnist's own activity factor (0.0471053868...)
        activity_factor: f32::from_bits(0x3D40_F194),
    };
    let blob = emit_blob(&ctx, &module, &perf).expect("the mnist blob emission");
    let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();

    fn section_payload(buf: &[u8], want: &str) -> Option<Vec<u8>> {
        let e_shoff = u64::from_le_bytes(buf[0x28..0x30].try_into().unwrap()) as usize;
        let e_shentsize = u16::from_le_bytes(buf[0x3a..0x3c].try_into().unwrap()) as usize;
        let e_shnum = u16::from_le_bytes(buf[0x3c..0x3e].try_into().unwrap()) as usize;
        let e_shstrndx = u16::from_le_bytes(buf[0x3e..0x40].try_into().unwrap()) as usize;
        let shstr_off = u64::from_le_bytes(
            buf[e_shoff + e_shstrndx * e_shentsize + 0x18..][..8]
                .try_into()
                .unwrap(),
        ) as usize;
        for i in 0..e_shnum {
            let sh = e_shoff + i * e_shentsize;
            let name_off = u32::from_le_bytes(buf[sh..sh + 4].try_into().unwrap()) as usize;
            let e = buf[shstr_off + name_off..].iter().position(|&c| c == 0)?;
            if &buf[shstr_off + name_off..shstr_off + name_off + e] == want.as_bytes() {
                let off =
                    u64::from_le_bytes(buf[sh + 0x18..sh + 0x20].try_into().unwrap()) as usize;
                let size =
                    u64::from_le_bytes(buf[sh + 0x20..sh + 0x28].try_into().unwrap()) as usize;
                return Some(buf[off..off + size].to_vec());
            }
        }
        None
    }

    let mut out = String::new();
    let inv_a = section_payload(&blob, "task.dpu.invariant.0.0").unwrap();
    let inv_b = section_payload(&golden, "task.dpu.invariant.0.0").unwrap();
    let var_a = section_payload(&blob, "task.dpu.variant.0.0").unwrap();
    let var_b = section_payload(&golden, "task.dpu.variant.0.0").unwrap();

    // the NCE task shapes (input/output memref types) — decode context
    out.push_str("== NCE task shapes ==\n");
    for op in ctx.walk_block(ctx.module_block()) {
        let n = &ctx.op(op).name;
        if n.dialect == "VPURT" && n.op == "Task" {
            let body = ctx.exec_body_block(op);
            let inner = ctx.block(body).ops[0];
            if ctx.op(inner).name.op == "NCEClusterTask" {
                let ty = |v: zeolite::vpux::ir::ValueId| {
                    let t = ctx.value_type(v);
                    format!("{:?} order={:?}", t.shape.raw(), t.order.canonical_name())
                };
                let operands = ctx.op(inner).operands.clone();
                let ins: Vec<String> = operands.iter().map(|&v| ty(v)).collect();
                let outs: Vec<String> = ctx.op(inner).results.iter().map(|&v| ty(v)).collect();
                out.push_str(&format!(
                    "nce loc={}: inputs={ins:?} outputs={outs:?}\n",
                    short_loc(&ctx, inner)
                ));
            }
        }
    }
    // the weights-table const chain: dump every const.Declare with its
    // full type (order) + the first bytes
    out.push_str("== const.Declare types ==\n");
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.to_string() == "const.Declare" {
            let t = ctx.value_type(ctx.op(op).results[0]);
            let bytes = ctx
                .get_attr(op, "content_bytes")
                .or_else(|| ctx.get_attr(op, "content"))
                .and_then(|a| match a {
                    zeolite::vpux::ir::Attribute::Bytes(b) => Some(b.len()),
                    _ => None,
                })
                .unwrap_or(0);
            let storage = ctx
                .get_attr(op, "storage_elem")
                .and_then(|a| a.as_str())
                .unwrap_or("-")
                .to_string();
            out.push_str(&format!(
                "const loc={} shape={:?} order={} elem={} bytes={} storage={}\n",
                short_loc(&ctx, op),
                t.shape.raw(),
                t.order.canonical_name(),
                t.elem_type.name(),
                bytes,
                storage
            ));
        }
    }
    out.push_str("== DPU invariants (352 B each) ==\n");
    for i in 0..5 {
        let a = &inv_a[i * 352..(i + 1) * 352];
        let b = &inv_b[i * 352..(i + 1) * 352];
        let w = |d: &[u8], o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        out.push_str(&format!(
            "inv[{i}]: kpc a={:08x} b={:08x} ts0 a={:08x} b={:08x} ts1 a={:08x} b={:08x} act0 a={:08x} b={:08x} odu a={:08x} b={:08x} ted0 a={:08x} b={:08x} ted1 a={:08x} b={:08x}\n",
            w(a, 36), w(b, 36), w(a, 40), w(b, 40), w(a, 44), w(b, 44), w(a, 68), w(b, 68),
            w(a, 96), w(b, 96), w(a, 112), w(b, 112), w(a, 116), w(b, 116)
        ));
    }
    out.push_str("== DPU variants (224 B each) ==\n");
    for i in 0..5 {
        let a = &var_a[i * 224..(i + 1) * 224];
        let b = &var_b[i * 224..(i + 1) * 224];
        let w = |d: &[u8], o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        out.push_str(&format!(
            "var[{i}]: ws0 a={:08x} b={:08x} ws1 a={:08x} b={:08x} wst0 a={:08x} b={:08x} wst1 a={:08x} b={:08x} teb0 a={:08x} b={:08x} tee0 a={:08x} b={:08x} tee1 a={:08x} b={:08x} wnum a={:08x} b={:08x} wsize a={:08x} b={:08x}\n",
            w(a, 4), w(b, 4), w(a, 8), w(b, 8), w(a, 12), w(b, 12), w(a, 16), w(b, 16),
            w(a, 164), w(b, 164), w(a, 172), w(b, 172), w(a, 176), w(b, 176), w(a, 184), w(b, 184), w(a, 180), w(b, 180)
        ));
    }

    for name in ["task.dma.0.0", "task.dma.0.1"] {
        let da = section_payload(&blob, name).unwrap();
        let db = section_payload(&golden, name).unwrap();
        out.push_str(&format!("== {name}: {} descriptors ==\n", da.len() / 224));
        for i in 0..da.len() / 224 {
            let a = &da[i * 224..(i + 1) * 224];
            let b = &db[i * 224..(i + 1) * 224];
            let w = |d: &[u8], o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
            let a64 = |d: &[u8], o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
            out.push_str(&format!(
                "desc[{i}] a: cfg={:08x} w20={:08x} w24={:08x} w28={:08x} src={:016x} dst={:016x} bar={:08x} s96={}/{:6} d100={}/{:6}\n",
                w(a, 16), w(a, 20), w(a, 24), w(a, 28), a64(a, 40), a64(a, 48), w(a, 64), w(a, 96), w(a, 104), w(a, 100), w(a, 108)
            ));
            out.push_str(&format!(
                "desc[{i}] b: cfg={:08x} w20={:08x} w24={:08x} w28={:08x} src={:016x} dst={:016x} bar={:08x} s96={}/{:6} d100={}/{:6}\n",
                w(b, 16), w(b, 20), w(b, 24), w(b, 28), a64(b, 40), a64(b, 48), w(b, 64), w(b, 96), w(b, 104), w(b, 100), w(b, 108)
            ));
        }
    }
    std::fs::write("/tmp/opencode/mnist6/decode.txt", &out).unwrap();
    println!("{out}");
}

/// The IE-chain-end const state (the storage-elem model probe).
#[test]
fn mnist6_ie_chain_consts() {
    let dir = corpus_dir().join("corpus");
    let xml = std::fs::read(dir.join("mnist-12.xml")).unwrap();
    let bin = std::fs::read(dir.join("mnist-12.bin")).unwrap();
    let model = read_model(&xml, &bin).unwrap();
    let module = import_network(&model, None, &ImportNetworkConfig::default()).unwrap();
    let mut ctx = module.to_substrate();
    let pc = PassContext::default();
    let mut stages: Vec<Box<dyn Pass>> = vec![
        Box::new(ConvertVariadicSplitToStridedSlicePass),
        Box::new(CanonicalizerPass),
        Box::new(ConvertGQAToAttentionDMAPass),
        Box::new(ConvertNceOpsTo4DPass),
        Box::new(ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }),
        Box::new(SwishFusionPass),
        Box::new(zeolite::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
            enable_grouped_matmul: false,
        }),
        Box::new(CanonicalizerPass),
        Box::new(ConvertPrecisionToFPPass::default()),
        Box::new(zeolite::vpux::passes::use_user_precision::UseUserPrecisionPass),
        Box::new(CanonicalizerPass),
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
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::fuse_activation_ops::FuseActivationOpsPass),
        Box::new(zeolite::vpux::passes::convert_batched_layer_to_1n::ConvertBatchedLayerTo1NPass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(zeolite::vpux::passes::propagate_transpose::PropagateTransposePass),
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
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass,
        ),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass),
        Box::new(zeolite::vpux::passes::adjust_input_shape::AdjustInputShapePass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass),
        Box::new(zeolite::vpux::passes::ie::CsePass),
        Box::new(zeolite::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass),
        Box::new(CanonicalizerPass),
        Box::new(
            zeolite::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass,
        ),
        Box::new(zeolite::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass),
        Box::new(CanonicalizerPass),
        Box::new(zeolite::vpux::conversion::convert_ie_to_vpu_nce::ConvertIEToVPUNCEPass),
        Box::new(ConvertLayers2VPUPass),
    ];
    for mut s in stages.drain(..) {
        s.run(&mut ctx, &pc).unwrap();
        let name = s.name();
        if name == "IE.convert-precision-to-fp" {
            let mut out = String::from("== consts right after convert-precision ==\n");
            for op in ctx.walk_block(ctx.module_block()) {
                let n = ctx.op(op).name.to_string();
                if n == "const.Declare" {
                    let t = ctx.value_type(ctx.op(op).results[0]);
                    let bytes = ctx
                        .get_attr(op, "content_bytes")
                        .or_else(|| ctx.get_attr(op, "content"))
                        .and_then(|a| match a {
                            zeolite::vpux::ir::Attribute::Bytes(b) => Some(b.len()),
                            _ => None,
                        })
                        .unwrap_or(0);
                    let storage = ctx
                        .get_attr(op, "storage_elem")
                        .and_then(|a| a.as_str())
                        .unwrap_or("-")
                        .to_string();
                    out.push_str(&format!(
                        "const loc={} shape={:?} elem={} bytes={} storage={}\n",
                        short_loc(&ctx, op),
                        t.shape.raw(),
                        t.elem_type.name(),
                        bytes,
                        storage
                    ));
                }
            }
            for op in ctx.walk_block(ctx.module_block()) {
                if ctx.op(op).name.to_string() == "IE.Convert" {
                    out.push_str(&format!("IE.Convert loc={:?}\n", ctx.op(op).loc));
                }
            }
            std::fs::create_dir_all("/tmp/opencode/mnist6").unwrap();
            std::fs::write("/tmp/opencode/mnist6/precision_consts.txt", &out).unwrap();
            println!("{out}");
        }
    }
    let mut out = String::new();
    out.push_str("== consts after the IE chain ==\n");
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.to_string() == "const.Declare" {
            let t = ctx.value_type(ctx.op(op).results[0]);
            let bytes = ctx
                .get_attr(op, "content_bytes")
                .or_else(|| ctx.get_attr(op, "content"))
                .and_then(|a| match a {
                    zeolite::vpux::ir::Attribute::Bytes(b) => Some(b.len()),
                    _ => None,
                })
                .unwrap_or(0);
            let storage = ctx
                .get_attr(op, "storage_elem")
                .and_then(|a| a.as_str())
                .unwrap_or("-")
                .to_string();
            out.push_str(&format!(
                "const loc={} shape={:?} elem={} bytes={} storage={}\n",
                short_loc(&ctx, op),
                t.shape.raw(),
                t.elem_type.name(),
                bytes,
                storage
            ));
        }
    }
    out.push_str("== NCE conv weights operand chains ==\n");
    for op in ctx.walk_block(ctx.module_block()) {
        let n = &ctx.op(op).name;
        if n.dialect == "VPU" && n.op.contains("Convolution") {
            let w = ctx.op(op).operands[1];
            let mut v = w;
            let mut chain = Vec::new();
            for _ in 0..8 {
                match ctx.value(v).def {
                    zeolite::vpux::ir::ValueDef::OpResult { op: d, .. } => {
                        chain.push(ctx.op(d).name.to_string());
                        if ctx.op(d).name.to_string() == "const.Declare" {
                            break;
                        }
                        v = ctx.op(d).operands[0];
                    }
                    _ => {
                        chain.push("<blockarg>".into());
                        break;
                    }
                }
            }
            out.push_str(&format!(
                "conv loc={} weights chain={:?}\n",
                short_loc(&ctx, op),
                chain
            ));
        }
    }
    std::fs::create_dir_all("/tmp/opencode/mnist6").unwrap();
    std::fs::write("/tmp/opencode/mnist6/ie_consts.txt", &out).unwrap();
    println!("{out}");
}
#[test]
fn mnist6_constant_layout() {
    let (ctx, module) = run_chain_with_module("mnist-12");
    let perf = PerfInput {
        ticks: [[494; 5], [404; 5], [342; 5], [296; 5], [262; 5]],
        activity_factor: f32::from_bits(0x3d40_f194),
    };
    let blob = emit_blob(&ctx, &module, &perf).expect("the mnist blob emission");
    let golden = std::fs::read(corpus_dir().join("mnist-12.blob")).unwrap();

    fn section_payload(buf: &[u8], want: &str) -> Option<Vec<u8>> {
        let e_shoff = u64::from_le_bytes(buf[0x28..0x30].try_into().unwrap()) as usize;
        let e_shentsize = u16::from_le_bytes(buf[0x3a..0x3c].try_into().unwrap()) as usize;
        let e_shnum = u16::from_le_bytes(buf[0x3c..0x3e].try_into().unwrap()) as usize;
        let e_shstrndx = u16::from_le_bytes(buf[0x3e..0x40].try_into().unwrap()) as usize;
        let shstr_off = u64::from_le_bytes(
            buf[e_shoff + e_shstrndx * e_shentsize + 0x18..][..8]
                .try_into()
                .unwrap(),
        ) as usize;
        for i in 0..e_shnum {
            let sh = e_shoff + i * e_shentsize;
            let name_off = u32::from_le_bytes(buf[sh..sh + 4].try_into().unwrap()) as usize;
            let e = buf[shstr_off + name_off..].iter().position(|&c| c == 0)?;
            if &buf[shstr_off + name_off..shstr_off + name_off + e] == want.as_bytes() {
                let off =
                    u64::from_le_bytes(buf[sh + 0x18..sh + 0x20].try_into().unwrap()) as usize;
                let size =
                    u64::from_le_bytes(buf[sh + 0x20..sh + 0x28].try_into().unwrap()) as usize;
                return Some(buf[off..off + size].to_vec());
            }
        }
        None
    }
    let ours = section_payload(&blob, "buffer.Constant.0.constant").unwrap();
    let gold = section_payload(&golden, "buffer.Constant.0.constant").unwrap();

    let mut out = String::new();
    // the const.Declare ops in the IR: size + the KG words
    out.push_str("== const.Declare ops (IR walk order) ==\n");
    for op in ctx.walk_block(ctx.module_block()) {
        if ctx.op(op).name.to_string() == "const.Declare" {
            let bytes = ctx
                .get_attr(op, "content_bytes")
                .or_else(|| ctx.get_attr(op, "content"))
                .and_then(|a| match a {
                    zeolite::vpux::ir::Attribute::Bytes(b) => Some(b.clone()),
                    _ => None,
                });
            if let Some(b) = bytes {
                out.push_str(&format!(
                    "const {} B loc={} first16={:02x?}\n",
                    b.len(),
                    short_loc(&ctx, op),
                    &b[..16.min(b.len())]
                ));
            }
        }
    }
    // the section windows: find the 64-B-aligned task starts by walking
    // the DMA tasks' const chains like the emitter (task order)
    out.push_str("== section bytes at the weight-window boundaries (ours vs golden) ==\n");
    // heuristic: the KG tables start each window; dump every 64-B block
    // where ours/golden first diverge, plus the first 64 B of each
    // 1024-B region for orientation
    let mut diffs: Vec<usize> = Vec::new();
    let mut i = 0;
    while i + 4 <= ours.len() {
        if u32::from_le_bytes(ours[i..i + 4].try_into().unwrap())
            != u32::from_le_bytes(gold[i..i + 4].try_into().unwrap())
        {
            diffs.push(i);
            i += 4;
        } else {
            i += 4;
        }
    }
    out.push_str(&format!(
        "total differing u32 words: {} ({} bytes approx)\n",
        diffs.len(),
        diffs.len() * 4
    ));
    // the contiguous diff runs
    let mut runs: Vec<(usize, usize)> = Vec::new(); // [start, end)
    for &d in &diffs {
        match runs.last_mut() {
            Some(r) if d <= r.1 + 12 => r.1 = d + 4,
            _ => runs.push((d, d + 4)),
        }
    }
    out.push_str(&format!("diff runs ({}):\n", runs.len()));
    for (s, e) in runs.iter().take(40) {
        out.push_str(&format!("  [{s:#x}..{e:#x}) len={}\n", e - s));
    }
    std::fs::write("/tmp/opencode/mnist6/const_layout.txt", &out).unwrap();
    println!("{out}");
}
