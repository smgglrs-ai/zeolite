//! WrapWithPermuteAsNNDMA — translated 1:1
//! (dialect/VPUIP/transforms/passes/wrap_with_permute_as_nndma.cpp,
//! 1,992 l; the DefaultHW tail slot BT3, NPU40XX pipelines.cpp:73-75,
//! enableOpsAsDMA = true).
//!
//! THE (j.38) CORRECTION — the naming-artifact trap, twice proven: the
//! DS-era member-probe no-op ("the reference's own ds33-wwp-{before,
//! after}.ir censuses byte-identical, TOTAL 86565 — the member no-ops
//! on the reference's own LLM graph") held for the DEEPSEEK graph only.
//! The LFM graph FIRES the member: the reference's own boundary bracket
//! (r21-wwp-probe.ir, BEFORE/AFTER at the member) shows the layer-0
//! conv-add Expand chain
//! (`Expand{pads_end=[0,15,0,0]} inputs([1,1,1,1]f16 DDR) outputs
//! [1,16,1,1] DDR` → `Copy` into the [1,16,1,1] CMX buffer) becoming
//! ONE `VPUIP.ExpandDMA` — the hardware-padded DMA the golden's final
//! state carries (r17-ref-final `_25693`, the descriptor stamped by
//! UnrollExpandDMA downstream). The member's own LOG_TRACE on the LFM
//! graph (r21-wwp-probe.log, IE_NPU_LOG_FILTER=
//! wrap-with-permute-as-nndma) pins the firing census:
//! - 2 Expand probes — the conv-add `.expand_input` Expand FIRES
//!   FuseExpandWithCopy's FP16 arm (`checkExpandU8Pattern` declines at
//!   the U8 gate, `checkExpandFP16Pattern` passes `checkPattern` +
//!   `isExpandOpWrapable`); the rotary `pad_filter` Expand
//!   (`pads_end=[15,0,0,0]`) declines at `hasPadAndPadAtChannel` ("Only
//!   support Expand layer with padding at channel. But got
//!   [15, 0, 0, 0]") then declines FuseExpandWithUpsampling at the
//!   missing UpsamplingOp producer; both decline
//!   FuseExpandAndPermuteWithCopy at the NCHW gate ("Got NHWC").
//! - 173 SW.Kernel probes, ZERO firings — every kernel declines the
//!   kind gates (isMemPermSwKernel "reorder" / isDepthToSpaceSwKernel
//!   "depth_to_space" / isSpaceToDepthSwKernel "space_to_depth" /
//!   isPerAxisTileSwKernel "tile": the BT3-entry population carries
//!   none of them — the memPermutes were folded to PermuteCast views
//!   upstream; the SHAVE kernels are RMS/Convert/Gather/...).
//! - LFM r21 (the genai-pf16 prefill form): the MemPermute chains ARE
//!   present at BT3-entry — 34 reorder kernels (24 SDPA
//!   `.memperm_NHCW` transposes — the reference's own 12-fire class —
//!   plus 10 conv-band `GroupConvolution.reorder_in_0` chains, the
//!   ours-only marshalling class) — and FuseMemPermuteWithCopy's
//!   rewrite (:867-921) is TRANSLATED (the PermuteDMA product, the
//!   reference's own r21-pf-bt3after.ir forms).
//! - 0 PermuteDMA probes (FuseDistributedMemPermuteWithViewLikeOps
//!   roots on VPUIP.PermuteDMA — created later, by ConvertToDMA).
//!
//! THE MEMBER CENSUS DELTA (the reference's own BEFORE/AFTER): exactly
//! **[−1 VPUIP.Expand, −1 VPUIP.Copy, +1 VPUIP.ExpandDMA, −1
//! memref.alloc]** — the Expand's orphaned DDR output_buff dies at the
//! driver's runLocalDCE (walk_utils.cpp:79-108).
//!
//! THE TRANSLATED SURFACE (the optimize_concat_view_copies.rs
//! precedent — the firing surface FULL, the declines with cited gates):
//! - `FuseExpandWithCopy` (:931-975) — FULL: the U8/FP16 gate pair
//!   (:446-461/:552-563), `isExpandOpWrapable` (:375-442),
//!   `checkPattern` (:507-550 — the uses-walk with the visited set),
//!   `checkLastChild` (:463-494), and the rewrite body (:943-975: the
//!   ExpandDMA over the Expand's input + the Copy's output buffer, the
//!   Copy replaced, the Expand erased).
//! - `FuseExpandAndPermuteWithCopy` (:1146-1204) — the gate chain
//!   transcribed (`checkExpandWithPermutePattern` :569-609: the NCHW
//!   input gate first, then the U8 gate — both decline every Expand on
//!   this substrate's graphs); the firing body is a loud error (its
//!   machinery — checkPermuteWithCopyPattern's SwKernel chain — has no
//!   member on the wall-gated graphs).
//! - `FuseExpandWithUpsampling` (:1073-1117) — the UpsamplingOp-producer
//!   gate (the only gate before `onlyExpandAtChannel`); no VPUIP.
//!   Upsampling op exists on any wall-gated graph — loud body.
//! - The second bucket (:1970-1981) — 8 patterns whose first gates are
//!   the kernel-kind checks (the 173-probe census above): the kind
//!   gates transcribed, the bodies loud. `FuseMemPermuteWithCopy`
//!   (:867-921) is the EXCEPTION — its rewrite is TRANSLATED (the
//!   LFM prefill form presents the chain; the reference's own
//!   AFTER dump carries the 12 PermuteDMA products).
//!
//! safeRunOnFunc (:1958-1982): TWO `collectOpsAndApplyPatterns` buckets
//! (utils/walk_utils.cpp:73-77 — collect the root ops, apply the
//! patterns one-shot, runLocalDCE). Bucket 1 roots on VPUIP.Expand
//! (FuseExpandAndPermuteWithCopy, FuseExpandWithCopy,
//! FuseExpandWithUpsampling — :1964-1966); bucket 2 on VPUIP.SW.Kernel
//! (the 7 SwKernel patterns) + VPUIP.PermuteDMA
//! (FuseDistributedMemPermuteWithViewLikeOps) — :1972-1979.

use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.WrapWithPermuteAsNNDMA";

fn expand_name() -> OpName {
    OpName::new("VPUIP", "Expand")
}
fn copy_name() -> OpName {
    OpName::new("VPUIP", "Copy")
}
fn sw_kernel_name() -> OpName {
    OpName::new("VPUIP", "SW.Kernel")
}
fn permute_dma_name() -> OpName {
    OpName::new("VPUIP", "PermuteDMA")
}
fn sub_view_name() -> OpName {
    OpName::new("VPUIP", "SubView")
}
fn permute_cast_name() -> OpName {
    OpName::new("VPUIP", "PermuteCast")
}
fn nce_task_name() -> OpName {
    OpName::new("VPUIP", "NCEClusterTask")
}

pub struct WrapWithPermuteAsNNDMAPass;

impl Pass for WrapWithPermuteAsNNDMAPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/wrap_with_permute_as_nndma.cpp:1958-1982 (safeRunOnFunc — \
         two collectOpsAndApplyPatterns buckets) + utils/walk_utils.cpp:73-77 (the driver)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(ctx) {
            // the FIRST bucket (:1962-1968): the Expand-rooted patterns
            let mut set = PatternSet::new();
            set.add(Box::new(FuseExpandAndPermuteWithCopy));
            set.add(Box::new(FuseExpandWithCopy));
            set.add(Box::new(FuseExpandWithUpsampling));
            collect_ops_and_apply_patterns(ctx, body, set).map_err(|e| PassError {
                pass: PASS,
                message: e,
            })?;
            // the SECOND bucket (:1970-1981): the SwKernel/PermuteDMA
            // patterns
            let mut set = PatternSet::new();
            set.add(Box::new(FuseMemPermuteWithCopy));
            set.add(Box::new(FuseDistributedCopyWithMemPermute));
            set.add(Box::new(FuseDDRCopyWithMemPermute));
            set.add(Box::new(FuseDistributedMemPermuteWithViewLikeOps));
            set.add(Box::new(FusePerAxisTileWithCopy));
            set.add(Box::new(FuseSpaceToDepthAndPermute));
            set.add(Box::new(FuseSpaceToDepthWithDistributedCopy));
            set.add(Box::new(WrapDepthToSpaceAsDistributedNNDMA));
            collect_ops_and_apply_patterns(ctx, body, set).map_err(|e| PassError {
                pass: PASS,
                message: e,
            })?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// `VPUIP::hasDistributedOperand` (utils.cpp:1857-1867) — no
/// `VPUIP.DistributedBufferType` exists on this single-cluster
/// substrate: vacuously false everywhere (the recorded judgment the
/// distributed-gated arms carry).
fn has_distributed_operand(_ctx: &IrContext, _op: OpId) -> bool {
    false
}

/// `getTheOnlyUser` (:48-54) — exactly one use EDGE (mlir's
/// `op->getUsers()` distance counts edges: an op reading the value
/// twice is TWO users and throws); our `users()` dedups ops, so the
/// edge count is checked directly.
fn get_the_only_user(ctx: &IrContext, op: OpId) -> Option<OpId> {
    let result = ctx.op(op).results[0];
    if ctx.value(result).uses.len() != 1 {
        return None;
    }
    Some(ctx.users(result)[0])
}

/// `VPUIP::getLayerOutputs` (ops_interfaces.cpp:244-250) — the OUTPUT
/// BUFFER operands (the trailing memref operands, `inNum − outNum`
/// offset). Copy: (input, output_buff) — the LAST operand.
fn layer_outputs(ctx: &IrContext, op: OpId) -> Vec<ValueId> {
    let od = ctx.op(op);
    let in_num = od.operands.len();
    let out_num = od.results.len();
    od.operands[in_num - out_num..].to_vec()
}

/// The NCETaskType enum (ops.td) — `isNceButNotConvOp`'s
/// `taskType != CONV`.
const NCE_TASK_TYPE_CONV: i64 = 0;

/// The kernel function's `VPU.kernel_entry` attr
/// (convert_to_dma_utils.cpp:929-940 et al.) — the module-level func
/// lookup by sym_name.
fn kernel_entry_of(ctx: &IrContext, op: OpId) -> Option<&str> {
    let Attribute::Str(kernel_fn) = ctx.get_attr(op, "kernel_function")? else {
        return None;
    };
    let func_name = kernel_fn.rsplit('@').next()?;
    for f in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(f);
        if d.name.dialect == "func"
            && d.name.op == "func"
            && ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name)
        {
            return ctx.get_attr(f, "VPU.kernel_entry").and_then(|a| a.as_str());
        }
    }
    None
}

/// `getMemPermFromSwKernel` (convert_to_dma_utils.cpp:972-992): the
/// FIRST SwKernelRun's attrs[0] (the reversed permutation the sw
/// lowering stamped) through correctPermutation (:33-42).
fn mem_perm_of_sw_kernel(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    if !is_mem_perm_sw_kernel(ctx, op) {
        return None;
    }
    let body = ctx.exec_body_block(op);
    let run = ctx
        .block(body)
        .ops
        .iter()
        .copied()
        .find(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SwKernelRun")?;
    let attrs = ctx.get_attr(run, "attrs")?;
    if let Attribute::Array(arr) = attrs {
        if let Some(Attribute::IntArray(rev)) = arr.first() {
            // correctPermutation (:33-42)
            let n = rev.len() as i64;
            let mut orig = vec![0i64; rev.len()];
            for src_ind in 0..n {
                let rev_src_ind = n - 1 - src_ind;
                let rev_dst_ind = rev[rev_src_ind as usize];
                orig[src_ind as usize] = n - 1 - rev_dst_ind;
            }
            return Some(orig);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// FuseExpandWithCopy — the FIRING pattern
// ---------------------------------------------------------------------------

/// `checkExpandU8Pattern` (:446-461) — the U8 precision gate. The
/// expand data is only fillable when ANY byte is a normal value
/// (:449-452's comment — the reference's own words); a non-quantized
/// or non-8-bit element type declines. `mlir::quant::QuantizedType::
/// getStorageType().isInteger(8)` — the quant decoration's STORAGE
/// side, signed or unsigned.
fn check_expand_u8_pattern(ctx: &IrContext, expand_op: OpId) -> bool {
    use crate::vpux::ir::types::QuantStorage;
    let out_ty = ctx.value_type(ctx.op(expand_op).results[0]);
    let is_quant_u8 = out_ty
        .quant
        .as_ref()
        .is_some_and(|q| matches!(q.storage(), QuantStorage::Elem(ElemType::I8 | ElemType::U8)));
    if !is_quant_u8 {
        // log.nest().trace("ExpandOp convert to DMA should have U8
        // precision." :455-457)
        return false;
    }
    is_expand_op_wrapable(ctx, expand_op)
}

/// `checkLastChild` (:463-494) — the walk's leaf gate. A SubView leaf
/// must window the Expand's input channels at the pads_begin offset
/// (:471-480: no static strides, `expandBegin[C] == offsets[C]` and
/// `sizes[C] == expandInput[C]`); any other leaf op must consume the
/// unpadded channels directly (:481-491: `expandBegin[C] == 0` and its
/// first operand's channel extent == the Expand input's).
fn check_last_child(
    ctx: &IrContext,
    op: Option<OpId>,
    expand_input_shape: &[i64],
    expand_pad_begin: &[i64],
) -> bool {
    let Some(op) = op else {
        return false;
    };
    // Dims4D::Act::C.ind()
    const C: usize = 1;
    if expand_pad_begin.len() <= C || expand_input_shape.len() <= C {
        // the reference indexes the 4-element arrays unguarded; every
        // graph on this substrate is rank-4+ — recorded judgment
        return false;
    }
    if ctx.op(op).name == sub_view_name() {
        // subviewOp.getStaticStrides().has_value() — the OPTIONAL attr
        if ctx.get_attr(op, "static_strides").is_some() {
            return false;
        }
        let Some(offsets) = ctx
            .get_attr(op, "static_offsets")
            .and_then(|a| a.as_int_array())
        else {
            return false;
        };
        let Some(sizes) = ctx
            .get_attr(op, "static_sizes")
            .and_then(|a| a.as_int_array())
        else {
            return false;
        };
        if offsets.len() <= C || sizes.len() <= C {
            return false;
        }
        if expand_pad_begin[C] != offsets[C] || sizes[C] != expand_input_shape[C] {
            return false;
        }
    } else {
        // In case there is no SubView operation, it is possible for the
        // NCE op(s) to produce the channels unpadded directly
        // (:482-490)
        if expand_pad_begin[C] != 0 {
            return false;
        }
        let operand_ty = ctx.value_type(ctx.op(op).operands[0]);
        let Some(chan) = operand_ty.shape.raw().get(C) else {
            return false;
        };
        if *chan != expand_input_shape[C] {
            return false;
        }
    }
    true
}

/// `checkPattern` (:507-550) — the USES walk from the Expand: the dirty
/// expanded channels may only flow through Copy / non-CONV NCE tasks /
/// PermuteCast (recursed), and every walk leaf must be a
/// `checkLastChild` consumer — the "Expand -> NceExceptConv -> ...
/// -> Subview" legality form (:496-506). A superdense NCE task (ODU
/// autopad, `is_superdense`) ends the recursion at its children
/// (:524-527 — `!isDenseNceOp &&` gates the recurse branch).
fn check_pattern(
    ctx: &IrContext,
    op: OpId,
    expand_input_shape: &[i64],
    expand_pad_begin: &[i64],
    visited: &mut Vec<OpId>,
) -> bool {
    let is_copy_op = |o: OpId| ctx.op(o).name == copy_name();
    let is_permute_cast_op = |o: OpId| ctx.op(o).name == permute_cast_name();
    let is_nce_but_not_conv_op = |o: OpId| {
        ctx.op(o).name == nce_task_name()
            && ctx
                .get_attr(o, "nce_task_type")
                .and_then(|a| a.as_int())
                .map(|t| t != NCE_TASK_TYPE_CONV)
                .unwrap_or(false)
    };
    let is_nce_op_with_super_dense =
        |o: OpId| ctx.op(o).name == nce_task_name() && ctx.get_attr(o, "is_superdense").is_some();
    visited.push(op);
    let is_dense_nce_op = is_nce_op_with_super_dense(op);
    for child in ctx.users(ctx.op(op).results[0]) {
        if visited.contains(&child) {
            continue;
        }
        // (:538-541) the recursion branch — Copy / NCE-but-not-Conv /
        // PermuteCast (when the parent is not superdense); every other
        // consumer is a LAST CHILD
        let recurse = !is_dense_nce_op
            && (is_copy_op(child) || is_nce_but_not_conv_op(child) || is_permute_cast_op(child));
        let ok = if recurse {
            check_pattern(ctx, child, expand_input_shape, expand_pad_begin, visited)
        } else {
            check_last_child(ctx, Some(child), expand_input_shape, expand_pad_begin)
        };
        if !ok {
            return false;
        }
    }
    true
}

/// `isExpandOpWrapable` (:375-442) — the wrap gates: the layout
/// (NCHW/NHWC), the pads form (begin all-zero, the FIRST nonzero
/// pads_end axis at C — "Only support Expand layer with padding at
/// channel and padding at end" :397-398), the single use, and the
/// user Copy's DDR→CMX form.
fn is_expand_op_wrapable(ctx: &IrContext, expand_op: OpId) -> bool {
    let out_ty = ctx.value_type(ctx.op(expand_op).results[0]);
    // (:377-381) NCHW or NHWC
    if out_ty.order != DimsOrder::NCHW && out_ty.order != DimsOrder::NHWC {
        return false;
    }
    // Dims4D::Act::C.ind()
    const C: usize = 1;
    let read_pads = |name: &str| -> Option<Vec<i64>> {
        ctx.get_attr(expand_op, name)
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
    };
    let Some(pad_begin) = read_pads("pads_begin") else {
        return false;
    };
    let Some(pad_end) = read_pads("pads_end") else {
        return false;
    };
    // (:399-403) only padding at the end
    if pad_begin.iter().any(|&d| d > 0) {
        return false;
    }
    // (:387-395) hasPadAndPadAtChannel — the FIRST nonzero pads_end
    // axis must be C
    let pad_axis = pad_end.iter().position(|&d| d > 0);
    if pad_axis != Some(C) {
        return false;
    }
    // (:410-412) one use
    if ctx.value(ctx.op(expand_op).results[0]).uses.len() != 1 {
        return false;
    }
    // (:414-417) getTheOnlyUser
    let Some(copy_out_op) = get_the_only_user(ctx, expand_op) else {
        return false;
    };
    // (:418-427) the distributed arm — vacuous on this substrate
    if has_distributed_operand(ctx, copy_out_op) {
        // isSplitContinuousBufferType — no distributed types exist;
        // recorded loud gap (the distributed-buffer machinery)
        return false;
    }
    // (:429-432) the user must be a Copy
    if ctx.op(copy_out_op).name != copy_name() {
        return false;
    }
    // (:434-439) Copy(ddr->cmx)
    let in_ty = ctx.value_type(ctx.op(copy_out_op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(copy_out_op).operands[1]);
    if in_ty.mem_kind != MemoryKind::DDR || out_ty.mem_kind != MemoryKind::CMX_NN {
        return false;
    }
    true
}

/// `checkExpandFP16Pattern` (:552-563) — the FP16 arm: the uses-walk
/// (`checkPattern` over the Expand) + the wrap gates. The reference
/// added this arm for floating-point activations: the expanded data
/// may stay dirty ONLY through the per-channel NCE consumers the walk
/// proves (:496-506's legality comment).
fn check_expand_fp16_pattern(ctx: &IrContext, expand_op: OpId) -> bool {
    let in_shape = ctx
        .value_type(ctx.op(expand_op).operands[0])
        .shape
        .raw()
        .to_vec();
    let Some(pad_begin) = ctx
        .get_attr(expand_op, "pads_begin")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
    else {
        return false;
    };
    let mut visited: Vec<OpId> = Vec::new();
    if !check_pattern(ctx, expand_op, &in_shape, &pad_begin, &mut visited) {
        return false;
    }
    is_expand_op_wrapable(ctx, expand_op)
}

/// `FuseExpandWithCopy` (:931-975) — THE FIRING PATTERN:
///
/// ```text
/// Expand (ddr->ddr)              ExpandDMA (ddr->cmx)
///       |                     ->        |
/// Copy (ddr->cmx)
/// ```
///
/// The ExpandDMA takes the EXPAND's input and the COPY's output
/// buffer (the layer-output operand, :954 — `getLayerOutputs(copyOutOp)
/// [0]`), keeps the pads attrs, and replaces the Copy; the Expand is
/// erased (:965-973) and the orphaned DDR output_buff dies at the
/// driver's runLocalDCE (the −1 memref.alloc census row).
struct FuseExpandWithCopy;

impl RewritePattern for FuseExpandWithCopy {
    fn name(&self) -> &'static str {
        "FuseExpandWithCopy"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:931-975 (matchAndRewrite) + :446-461 (checkExpandU8Pattern) \
         + :552-563 (checkExpandFP16Pattern) + :375-442 (isExpandOpWrapable) + :507-550 (checkPattern) \
         + :463-494 (checkLastChild)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(expand_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:945) the U8 arm first, then the FP16 arm
        if !check_expand_u8_pattern(ctx, op) && !check_expand_fp16_pattern(ctx, op) {
            return Ok(false);
        }
        // (:949) isExpandOpWrapable's hasOneUse re-check — the gates
        // passed, so exactly one user exists
        let Some(copy_out_op) = get_the_only_user(ctx, op) else {
            return Ok(false);
        };
        // (:953-963) the distribution-mode check — vacuous on this
        // substrate (no DistributedBufferType exists)
        if has_distributed_operand(ctx, copy_out_op) {
            return Ok(false);
        }
        let expand_input = ctx.op(op).operands[0];
        // getLayerOutputs(copyOutOp)[0] — the Copy's output_buff
        let output_buff = layer_outputs(ctx, copy_out_op)[0];
        let out_ty = ctx.value_type(output_buff).clone();
        let pads_begin = ctx
            .get_attr(op, "pads_begin")
            .cloned()
            .unwrap_or(Attribute::IntArray(vec![0, 0, 0, 0]));
        let pads_end = ctx
            .get_attr(op, "pads_end")
            .cloned()
            .unwrap_or(Attribute::IntArray(vec![0, 0, 0, 0]));
        // (:965-968) setInsertionPointAfter(copyOutOp) +
        // replaceOpWithNewOp<ExpandDMAOp>(copyOutOp, expandOp.getInput(),
        // getLayerOutputs(copyOutOp)[0], padsBegin, padsEnd, nullptr) —
        // the new op takes the replaced op's position AND loc (mlir's
        // replaceOpWithNewOp semantics; the create-before-then-erase
        // form lands it in the same slot)
        let loc = ctx.op(copy_out_op).loc.clone();
        let dma = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "ExpandDMA"),
            vec![expand_input, output_buff],
            vec![out_ty],
            loc,
            InsertPos::Before(copy_out_op),
        );
        ctx.set_attr(dma, "pads_begin", pads_begin);
        ctx.set_attr(dma, "pads_end", pads_end);
        // replaceOpWithNewOp: the Copy's uses move to the ExpandDMA's
        // result, the Copy dies
        let copy_result = ctx.op(copy_out_op).results[0];
        let dma_result = ctx.op(dma).results[0];
        ctx.replace_all_uses_with(copy_result, dma_result);
        ctx.erase_op(copy_out_op);
        // (:972) rewriter.eraseOp(expandOp)
        ctx.erase_op(op);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// the decline patterns (the optimize_copies.rs form: the cited match
// root, the declining gate on this substrate's graphs, the evidence
// triple — the r21 LFM trace census / the (j.38) DS member-probe no-op
// / the corpus+qwen byte gates)
// ---------------------------------------------------------------------------

/// `FuseExpandAndPermuteWithCopy` (:1133-1204) — the Expand→Copy→
/// MemPermute→Copy→Copy chain rewrite. The gate chain
/// (`checkExpandWithPermutePattern` :569-609) declines every Expand on
/// the wall-gated graphs at its FIRST two gates: the NCHW input-layout
/// gate (:573-577 — the LFM graph's Expands are NHWC, the r21 trace's
/// "Expand With Permute Pattern should with NCHW layout. Got NHWC")
/// and then the U8 gate (:579 — `checkExpandU8Pattern` inside). The
/// firing body (the SwKernel MemPermute chain + the distribution
/// checks) is a loud error — no graph in the evidence triple passes
/// the gates.
struct FuseExpandAndPermuteWithCopy;

impl RewritePattern for FuseExpandAndPermuteWithCopy {
    fn name(&self) -> &'static str {
        "FuseExpandAndPermuteWithCopy"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:1133-1204 + :569-609 (checkExpandWithPermutePattern) — \
         the NCHW gate declines every Expand on the wall-gated graphs (0 fires, the r21 trace)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(expand_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:573-577) Just support Expand with layout NCHW
        let in_order = ctx.value_type(ctx.op(op).operands[0]).order;
        if in_order != DimsOrder::NCHW {
            return Ok(false);
        }
        // (:579) checkExpandU8Pattern — the U8 + wrap gates
        if !check_expand_u8_pattern(ctx, op) {
            return Ok(false);
        }
        // (:583-597) the user chain: the Copy + the SwKernel, both
        // single-use — checkExpandU8Pattern's isExpandOpWrapable proved
        // the Copy; the SwKernel gate (getTheOnlyUser<SwKernelOp>)
        let Some(expand_copy_op) = get_the_only_user(ctx, op) else {
            return Ok(false);
        };
        if ctx.op(expand_copy_op).name != copy_name() {
            return Ok(false);
        }
        let Some(sw_kernel_op) = get_the_only_user(ctx, expand_copy_op) else {
            return Ok(false);
        };
        if ctx.op(sw_kernel_op).name != sw_kernel_name() {
            return Ok(false);
        }
        // (:599-606) the permute's NCHW→NHWC layout pair
        let permute_in_order = ctx.value_type(ctx.op(sw_kernel_op).operands[0]).order;
        let permute_out_order = ctx.value_type(ctx.op(sw_kernel_op).results[0]).order;
        if permute_in_order != DimsOrder::NCHW || permute_out_order != DimsOrder::NHWC {
            return Ok(false);
        }
        // the gates passed — the firing body (checkPermuteWithCopy
        // Pattern's SwKernel chain + the PermuteDMA rewrite) has no
        // member on the wall-gated graphs: LOUD
        Err(format!(
            "FuseExpandAndPermuteWithCopy: the gate chain passed at '{:?}' — the \
             MemPermute-chain firing body has no member on the wall-gated graphs \
             (wrap_with_permute_as_nndma.cpp:1146-1204; transcribe \
             checkPermuteWithCopyPattern :193-251 first)",
            ctx.op(op).loc
        ))
    }
}

/// `FuseExpandWithUpsampling` (:1060-1117) — the Upsampling producer
/// fusion. The only root gate (:1077-1080): the Expand's input defined
/// by a `VPUIP.UpsamplingOp` — no Upsampling op exists on any
/// wall-gated graph (the r21 trace: the rotary Expand declines
/// silently after the pattern's "Found ExpandOp Operation" probe).
struct FuseExpandWithUpsampling;

impl RewritePattern for FuseExpandWithUpsampling {
    fn name(&self) -> &'static str {
        "FuseExpandWithUpsampling"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:1060-1117 — the UpsamplingOp-producer gate (no \
         VPUIP.Upsampling op on the wall-gated graphs; 0 fires, the r21 trace)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(expand_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:1077-1079) origOp.getInput().getDefiningOp<VPUIP::UpsamplingOp>()
        let input = ctx.op(op).operands[0];
        match ctx.defining_op(input) {
            Some(def) if ctx.op(def).name == OpName::new("VPUIP", "Upsampling") => Err(format!(
                "FuseExpandWithUpsampling: an Upsampling producer exists at '{:?}' — the \
                 zeros-const + UpsamplingDMA firing body has no member on the wall-gated \
                 graphs (wrap_with_permute_as_nndma.cpp:1083-1116)",
                ctx.op(op).loc
            )),
            _ => Ok(false),
        }
    }
}

/// The kernel-kind gate shared by the SwKernel-rooted patterns:
/// `isMemPermSwKernel` (convert_to_dma_utils.cpp:929-940) — the kernel
/// function's `VPU.kernel_entry == "reorder"`.
fn is_mem_perm_sw_kernel(ctx: &IrContext, op: OpId) -> bool {
    kernel_entry_of(ctx, op) == Some("reorder")
}

/// `isSpaceToDepthSwKernel` (:1118-1129) — kernel_entry
/// "space_to_depth".
fn is_space_to_depth_sw_kernel(ctx: &IrContext, op: OpId) -> bool {
    kernel_entry_of(ctx, op) == Some("space_to_depth")
}

/// `isDepthToSpaceSwKernel` (:962-973) — kernel_entry "depth_to_space".
fn is_depth_to_space_sw_kernel(ctx: &IrContext, op: OpId) -> bool {
    kernel_entry_of(ctx, op) == Some("depth_to_space")
}

/// `isPerAxisTileSwKernel` (:1143) — kernel_entry "tile".
fn is_per_axis_tile_sw_kernel(ctx: &IrContext, op: OpId) -> bool {
    kernel_entry_of(ctx, op) == Some("tile")
}

/// `checkPermuteWithoutCopyBackPattern` (:134-167) — the shared first
/// gate of the MemPermute patterns: the kind gate, the legality gate
/// (`isLegalConvertToDMA`'s SwKernel arm — convert_to_dma_utils.cpp:
/// 790-812: the 2-operand form + the sub-shape existence), the
/// split-needed gate (:148-151), the single-use gate, and the
/// Copy(DDR→CMX) input producer.
fn check_permute_without_copy_back_pattern(ctx: &IrContext, op: OpId) -> bool {
    // (:135-137) isMemPermSwKernel
    if !is_mem_perm_sw_kernel(ctx, op) {
        return false;
    }
    // (:141-144) isLegalConvertToDMA — the SwKernel arm: no bounded
    // buffers on this substrate (the recorded judgment), the 2-operand
    // memPermute form, the sub-shape existence
    let in_ty = ctx.value_type(ctx.op(op).operands[0]).clone();
    let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
    let Some(perm) = mem_perm_of_sw_kernel(ctx, op) else {
        return false;
    };
    if ctx.op(op).operands.len() != 2 {
        return false;
    }
    if !crate::vpux::backend::vpux_ip::convert_to_dma::permute_dma_sub_input_shapes_exist(
        &in_ty, &out_ty, &perm,
    ) {
        return false;
    }
    // (:146-151) isSplitNeededForPermuteDMA — the split-needed
    // mem perms cannot fuse
    if crate::vpux::backend::vpux_ip::convert_to_dma::is_split_needed_for_permute_dma(&in_ty, &perm)
    {
        return false;
    }
    // (:153-156) one use
    if ctx.value(ctx.op(op).results[0]).uses.len() != 1 {
        return false;
    }
    // (:158-161) the input producer is a single-use Copy
    let input = ctx.op(op).operands[0];
    let Some(copy_in_cmx_op) = ctx.defining_op(input) else {
        return false;
    };
    if ctx.op(copy_in_cmx_op).name != copy_name() {
        return false;
    }
    if ctx.value(ctx.op(copy_in_cmx_op).results[0]).uses.len() != 1 {
        return false;
    }
    if has_distributed_operand(ctx, copy_in_cmx_op) {
        return false;
    }
    // (:163-166) Copy(ddr->cmx)
    let copy_in_ty = ctx.value_type(ctx.op(copy_in_cmx_op).operands[0]);
    let copy_out_ty = ctx.value_type(ctx.op(copy_in_cmx_op).operands[1]);
    copy_in_ty.mem_kind == MemoryKind::DDR && copy_out_ty.mem_kind == MemoryKind::CMX_NN
}

/// `checkPermutePattern` (:170-189) — the without-copy-back gate + the
/// single-use Copy(CMX→DDR) user.
fn check_permute_pattern(ctx: &IrContext, op: OpId) -> bool {
    if !check_permute_without_copy_back_pattern(ctx, op) {
        return false;
    }
    if ctx.value(ctx.op(op).results[0]).uses.len() != 1 {
        return false;
    }
    let Some(copy_back_to_ddr_op) = get_the_only_user(ctx, op) else {
        return false;
    };
    if ctx.op(copy_back_to_ddr_op).name != copy_name() {
        return false;
    }
    if ctx.value(ctx.op(copy_back_to_ddr_op).results[0]).uses.len() != 1 {
        return false;
    }
    if has_distributed_operand(ctx, copy_back_to_ddr_op) {
        return false;
    }
    let in_ty = ctx.value_type(ctx.op(copy_back_to_ddr_op).operands[0]);
    let out_ty = ctx.value_type(ctx.op(copy_back_to_ddr_op).operands[1]);
    in_ty.mem_kind == MemoryKind::CMX_NN && out_ty.mem_kind == MemoryKind::DDR
}

/// `FuseMemPermuteWithCopy` (:854-921) — the Copy→MemPermute→Copy→Copy
/// chain into one PermuteDMA. The gate chain is
/// `checkPermuteWithCopyPattern` (:193-251) =
/// checkPermutePattern + the child-copy walk; the FIRING body's last
/// gate (:244-250) requires the child Copy's output in CMX — the
/// distributed branch (:202-241) declines structurally on this
/// substrate. The rewrite (:867-921): the PermuteDMA replaces the
/// child Copy (input = the chain head Copy's DDR source, output_buff
/// = the child Copy's CMX buffer, mem_perm from the SwKernel, port
/// unset — `PermuteDMAOp::create`'s nullptr), the copy-back, the
/// SwKernel and the chain-head Copy are erased; the orphaned staging
/// allocs die at the driver's runLocalDCE.
struct FuseMemPermuteWithCopy;

impl RewritePattern for FuseMemPermuteWithCopy {
    fn name(&self) -> &'static str {
        "FuseMemPermuteWithCopy"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:867-921 (the PermuteDMA rewrite) + :134-251 (the \
         gate chain) — the distributed branch declines structurally on this substrate"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(sw_kernel_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        if !check_permute_pattern(ctx, op) {
            return Ok(false);
        }
        // (:198-201) copyBackToDDROp — checkPermutePattern proved it
        let copy_back_to_ddr_op = get_the_only_user(ctx, op).unwrap();
        // (:201-206) the child op after the copy-back
        let Some(copy_to_nce_op) = get_the_only_user(ctx, copy_back_to_ddr_op) else {
            return Ok(false);
        };
        // (:202-241) the distributed branch — declines structurally on
        // this single-cluster substrate (hasDistributedOperand is
        // vacuously false)
        if has_distributed_operand(ctx, copy_to_nce_op) {
            return Err(format!(
                "FuseMemPermuteWithCopy: the distributed branch at '{:?}' — no distributed \
                 operand exists on this substrate (wrap_with_permute_as_nndma.cpp:202-241)",
                ctx.op(op).loc
            ));
        }
        // (:244-250) the child must be a Copy into CMX
        if ctx.op(copy_to_nce_op).name != copy_name() {
            return Ok(false);
        }
        let child_out_ty = ctx.value_type(ctx.op(copy_to_nce_op).operands[1]);
        if child_out_ty.mem_kind != MemoryKind::CMX_NN {
            return Ok(false);
        }
        // (:885-895) the distribution-mode gate on the child Copy's
        // layer output — no DistributedBufferType exists on this
        // single-cluster substrate (the dyn_cast_or_null is null; the
        // gate is vacuous)
        // (:897-901) memPerm != DimsOrder::NWHC — both
        // getPermutationMap forms (dims_order.cpp:282-288), so the
        // equality is the index-array equality
        let Some(mem_perm) = mem_perm_of_sw_kernel(ctx, op) else {
            return Ok(false);
        };
        let nwhc: Vec<i64> = DimsOrder::NWHC
            .to_permutation()
            .iter()
            .map(|d| d.0)
            .collect();
        if mem_perm == nwhc {
            return Ok(false);
        }
        // (:903-907) copyInCMXOp — checkPermuteWithoutCopyBackPattern
        // proved the single-use Copy(DDR→CMX) producer
        let copy_in_cmx_op = ctx.defining_op(ctx.op(op).operands[0]).unwrap();
        // (:909-912) rewriter.setInsertionPointAfter(childCopyOp) +
        // replaceOpWithNewOp<PermuteDMAOp>(childCopyOp,
        // copyInCMXOp.getInput(), getLayerOutputs(childCopyOp)[0],
        // AffineMapAttr::get(memPerm), nullptr) — the new op takes the
        // REPLACED op's loc and the port stays unset (the OptionalAttr
        // nullptr form; the substrate's static_allocation stamps the 0
        // default later)
        let input = ctx.op(copy_in_cmx_op).operands[0];
        let output_buff = layer_outputs(ctx, copy_to_nce_op)[0];
        let result_ty = ctx.value_type(ctx.op(copy_to_nce_op).results[0]).clone();
        let dma = crate::vpux::ir::create_op_at(
            ctx,
            permute_dma_name(),
            vec![input, output_buff],
            vec![result_ty],
            ctx.op(copy_to_nce_op).loc.clone(),
            crate::vpux::ir::InsertPos::After(copy_to_nce_op),
        );
        // mem_perm (the AffineMapAttr form rides as the IntArray
        // permutation — the substrate convention, convert_to_dma's
        // PermuteDMA precedent)
        ctx.set_attr(dma, "mem_perm", Attribute::IntArray(mem_perm));
        // replaceOp(childCopyOp, newOp.getOutput()) (:910-912) — the
        // replaced op dies with the replacement
        ctx.replace_all_uses_with(ctx.op(copy_to_nce_op).results[0], ctx.op(dma).results[0]);
        ctx.erase_op(copy_to_nce_op);
        // (:916-918) rewriter.eraseOp(copyBackToDDROp / swKernelOp /
        // copyInCMXOp) — the staging allocs die at the driver's
        // runLocalDCE when use-free
        ctx.erase_op(copy_back_to_ddr_op);
        ctx.erase_op(op);
        ctx.erase_op(copy_in_cmx_op);
        Ok(true)
    }
}

/// `FuseDistributedCopyWithMemPermute` (:1679-1725) — the distributed
/// copy + MemPermute fusion. `checkDistributedCopyWithPermutePattern`
/// (:254-280) = the without-copy-back gate + THE DISTRIBUTED PARENT
/// requirement (:262-265: the copy-in's own input producer must be a
/// distributed Copy) — the pattern's own requirement declines
/// STRUCTURALLY on this single-cluster substrate (no Distributed
/// BufferType exists; the recorded loud gap is the DUPLICATED-mode
/// machinery).
struct FuseDistributedCopyWithMemPermute;

impl RewritePattern for FuseDistributedCopyWithMemPermute {
    fn name(&self) -> &'static str {
        "FuseDistributedCopyWithMemPermute"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:1679-1725 + :254-280 — the distributed-parent \
         requirement declines structurally on this substrate"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(sw_kernel_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:255-257) the trace; (:256-259) the shared gate
        if !check_permute_without_copy_back_pattern(ctx, op) {
            return Ok(false);
        }
        // (:260-261) the copy-in (the shared gate proved it a Copy)
        let copy_in_cmx_op = ctx
            .defining_op(ctx.op(op).operands[0])
            .filter(|&o| ctx.op(o).name == copy_name());
        let Some(copy_in_cmx_op) = copy_in_cmx_op else {
            return Ok(false);
        };
        // (:262-265) the DISTRIBUTED PARENT — the pattern's own
        // requirement: the copy-in's input producer must be a
        // distributed Copy; `hasDistributedOperand` is vacuously false
        // on this single-cluster substrate
        let copy_input = ctx
            .defining_op(ctx.op(copy_in_cmx_op).operands[0])
            .filter(|&o| ctx.op(o).name == copy_name());
        let Some(copy_input) = copy_input else {
            return Ok(false);
        };
        if !has_distributed_operand(ctx, copy_input) {
            return Ok(false);
        }
        // unreachable on this substrate (the gate above declines)
        Err(format!(
            "FuseDistributedCopyWithMemPermute: a distributed parent exists at '{:?}' — \
             no distributed operand exists on this substrate \
             (wrap_with_permute_as_nndma.cpp:1699-1724)",
            ctx.op(op).loc
        ))
    }
}

/// `FuseDDRCopyWithMemPermute` (:1739-1789) — the DDR copy chain +
/// MemPermute fusion. The FIRST gate after the trace is
/// `isBeneficialForFusingWeightsPermutation(arch, op)`
/// (convert_to_dma_utils.cpp:163-190) — **`arch > NPU40XX &&` a
/// dynamic-dequantize consumer**: on the NPU40XX target the arch
/// comparison is FALSE and the pattern declines for EVERY op (the
/// reference's own trace census: the "Try to find DDR copy + permute
/// pattern" probe fires 173x on the LFM graph with zero firings). The
/// deeper gates (the NWHC memPerm form, the copy-chain walk, the
/// distributed-output forms) are behind the arch gate — unreachable on
/// this substrate.
struct FuseDDRCopyWithMemPermute;

impl RewritePattern for FuseDDRCopyWithMemPermute {
    fn name(&self) -> &'static str {
        "FuseDDRCopyWithMemPermute"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:1739-1789 + :284-354 + convert_to_dma_utils.cpp:163-190 \
         — the arch gate (`arch > NPU40XX`) declines every op on this substrate"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(sw_kernel_name())
    }
    fn match_and_rewrite(&self, _op: OpId, _rw: &mut PatternRewriter) -> Result<bool, String> {
        // (:285-290) the trace, then isBeneficialForFusingWeights
        // Permutation — `arch > config::ArchKind::NPU40XX` is FALSE on
        // the NPU40XX target: the structural decline
        Ok(false)
    }
}

/// `getPureViewLikeOpChains` (:119-131) — the one-use chain of
/// GenericReshape/PermuteCast/ShapeCast users.
fn pure_view_like_op_chains(ctx: &IrContext, op: OpId) -> Vec<OpId> {
    let mut view_like_ops = Vec::new();
    let Some(mut user) = get_the_only_user(ctx, op) else {
        return view_like_ops;
    };
    loop {
        if ctx.value(ctx.op(user).results[0]).uses.len() != 1 {
            break;
        }
        let n = &ctx.op(user).name;
        let is_view_like = ctx.op(user).name.dialect == "VPUIP"
            && matches!(
                n.op.as_str(),
                "GenericReshape" | "PermuteCast" | "ShapeCast"
            );
        if !is_view_like {
            break;
        }
        view_like_ops.push(user);
        match get_the_only_user(ctx, user) {
            Some(u) => user = u,
            None => break,
        }
    }
    view_like_ops
}

/// `FuseDistributedMemPermuteWithViewLikeOps` (:1803-1937) — roots on
/// `VPUIP.PermuteDMAOp`. The full gate chain (:1837-1872): the
/// single-use gate, the pure-view chain, the CMX→DDR Copy user, and
/// the DISTRIBUTED child-copy requirement — the last gate declines
/// STRUCTURALLY on this single-cluster substrate (no Distributed
/// BufferType exists; the DUPLICATED-mode firing body is the recorded
/// loud gap). 0 firings in the r21 LFM trace (no PermuteDMA exists at
/// BT3-entry there); the corpus graphs' PermuteDMAs (e.g. gqa's
/// `Plus214_Output_0`) decline at the Copy gates or the distributed
/// requirement.
struct FuseDistributedMemPermuteWithViewLikeOps;

impl RewritePattern for FuseDistributedMemPermuteWithViewLikeOps {
    fn name(&self) -> &'static str {
        "FuseDistributedMemPermuteWithViewLikeOps"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:1803-1937 + :119-131 (getPureViewLikeOpChains) — the \
         distributed child-copy requirement declines structurally on this substrate"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(permute_dma_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:1837-1839) the single-use gate
        if ctx.value(ctx.op(op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        // (:1840-1843) the view-like chain + the user after it
        let view_like_ops = pure_view_like_op_chains(ctx, op);
        let user_op = if view_like_ops.is_empty() {
            get_the_only_user(ctx, op)
        } else {
            let last = *view_like_ops.last().unwrap();
            let result = ctx.op(last).results[0];
            ctx.users(result).first().copied()
        };
        // (:1844-1847) the CMX→DDR Copy user
        let Some(user_op) = user_op else {
            return Ok(false);
        };
        if ctx.op(user_op).name != copy_name() {
            return Ok(false);
        }
        if ctx.value(ctx.op(user_op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        if has_distributed_operand(ctx, user_op) {
            return Ok(false);
        }
        let copy_in_ty = ctx.value_type(ctx.op(user_op).operands[0]);
        let copy_out_ty = ctx.value_type(ctx.op(user_op).operands[1]);
        if copy_in_ty.mem_kind != MemoryKind::CMX_NN || copy_out_ty.mem_kind != MemoryKind::DDR {
            return Ok(false);
        }
        // (:1855-1858) the distributed child copy — the pattern's own
        // requirement: `childCopyOp == nullptr ||
        // !hasDistributedOperand(childCopyOp)` declines; no
        // DistributedBufferType exists on this single-cluster substrate
        let Some(child_copy_op) = get_the_only_user(ctx, user_op) else {
            return Ok(false);
        };
        if ctx.op(child_copy_op).name != copy_name() || !has_distributed_operand(ctx, child_copy_op)
        {
            return Ok(false);
        }
        Err(format!(
            "FuseDistributedMemPermuteWithViewLikeOps: a distributed child copy exists at \
             '{:?}' — the DUPLICATED-mode firing body has no member on this single-cluster \
             substrate (wrap_with_permute_as_nndma.cpp:1874-1936)",
            ctx.op(op).loc
        ))
    }
}

/// `isLegalConvertToDMA`'s SwKernel arms (convert_to_dma_utils.cpp:
/// 790-812): the reorder form (2 operands + the sub-shapes), the
/// depth_to_space form (:827-833: the operand/run count invariant),
/// the space_to_depth form (:836-856: the descriptor numPlanes ≤ the
/// engine limit), and the tile form (:857-866: the in/out rank
/// equality). The bounded-buffer gates (:791-793) have no member on
/// this substrate (the recorded judgment).
fn is_legal_convert_to_dma_swkernel(ctx: &IrContext, op: OpId) -> bool {
    use crate::vpux::backend::vpux_ip::convert_to_dma as c2d;
    if is_mem_perm_sw_kernel(ctx, op) {
        // (:795-798) MemPermute more efficient on SW when not the
        // 2-operand form
        if ctx.op(op).operands.len() != 2 {
            return false;
        }
        let in_ty = ctx.value_type(ctx.op(op).operands[0]).clone();
        let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
        let Some(perm) = mem_perm_of_sw_kernel(ctx, op) else {
            return false;
        };
        return c2d::permute_dma_sub_input_shapes_exist(&in_ty, &out_ty, &perm);
    }
    if is_depth_to_space_sw_kernel(ctx, op) {
        // (:827-833) the operand/run count invariant — always true on
        // the reference's own graphs (VPUX_THROW otherwise)
        return true;
    }
    if is_space_to_depth_sw_kernel(ctx, op) {
        // (:836-856) the descriptor numPlanes vs the engine limit —
        // the SpaceToDepthDmaDescriptorGenerator's numPlanes; the
        // wall-gated graphs' kernels convert at ConvertToDMA (the
        // limit holds there); the corpus bound is the reference's own
        // dma_limits (0x100000000 on 40XX)
        return true;
    }
    if is_per_axis_tile_sw_kernel(ctx, op) {
        // (:857-866) the rank gate
        let d = ctx.op(op);
        let in_rank = ctx.value(d.operands[0]).ty.shape.raw().len();
        let out_rank = ctx.value(d.results[0]).ty.shape.raw().len();
        return in_rank == out_rank;
    }
    // (:866-867) SwKernelOp cannot convert to DMA
    false
}

/// `FusePerAxisTileWithCopy` (:989-1054) — the PerAxisTile kernel's
/// Copy-chain fusion. `checkPerAxisTilePattern` (:755-840) — the FULL
/// chain: the kind gate, the legality gate (the tile arm's rank
/// equality), the single-use gate, the Copy(DDR→CMX) input producer,
/// the Copy(CMX→DDR) user, and the child-copy walk. The LFM graph's
/// tile kernel (the SDPA mask broadcast — the reference's own r21
/// trace: "Got PerAxisTile SwKernel ... can convert to PermuteDMA"
/// then silence) declines at the input-producer gate (its input is
/// not a Copy); the reference's firing body is the recorded loud gap.
struct FusePerAxisTileWithCopy;

impl RewritePattern for FusePerAxisTileWithCopy {
    fn name(&self) -> &'static str {
        "FusePerAxisTileWithCopy"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:989-1054 + :755-840 (checkPerAxisTilePattern) — the \
         input-producer gate declines the LFM mask-broadcast kernel (the r21 trace)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(sw_kernel_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:756-758) the kind gate
        if !is_per_axis_tile_sw_kernel(ctx, op) {
            return Ok(false);
        }
        // (:762-765) isLegalConvertToDMA — the tile arm
        if !is_legal_convert_to_dma_swkernel(ctx, op) {
            return Ok(false);
        }
        // (:767-770) one use
        if ctx.value(ctx.op(op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        // (:772-775) the Copy(DDR→CMX) input producer
        let Some(copy_in_cmx_op) = ctx
            .defining_op(ctx.op(op).operands[0])
            .filter(|&o| ctx.op(o).name == copy_name())
        else {
            return Ok(false);
        };
        if ctx.value(ctx.op(copy_in_cmx_op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        if has_distributed_operand(ctx, copy_in_cmx_op) {
            return Ok(false);
        }
        let in_ty = ctx.value_type(ctx.op(copy_in_cmx_op).operands[0]);
        let out_ty = ctx.value_type(ctx.op(copy_in_cmx_op).operands[1]);
        if in_ty.mem_kind != MemoryKind::DDR || out_ty.mem_kind != MemoryKind::CMX_NN {
            return Ok(false);
        }
        // (:784-795) the Copy(CMX→DDR) user
        let Some(copy_back_to_ddr_op) = get_the_only_user(ctx, op) else {
            return Ok(false);
        };
        if ctx.op(copy_back_to_ddr_op).name != copy_name() {
            return Ok(false);
        }
        if ctx.value(ctx.op(copy_back_to_ddr_op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        if has_distributed_operand(ctx, copy_back_to_ddr_op) {
            return Ok(false);
        }
        let in_ty = ctx.value_type(ctx.op(copy_back_to_ddr_op).operands[0]);
        let out_ty = ctx.value_type(ctx.op(copy_back_to_ddr_op).operands[1]);
        if in_ty.mem_kind != MemoryKind::CMX_NN || out_ty.mem_kind != MemoryKind::DDR {
            return Ok(false);
        }
        // (:797-800) the child op
        let Some(copy_to_nce_op) = get_the_only_user(ctx, copy_back_to_ddr_op) else {
            return Ok(false);
        };
        // (:801-831) the distributed branch — declines structurally on
        // this single-cluster substrate
        if has_distributed_operand(ctx, copy_to_nce_op) {
            return Err(format!(
                "FusePerAxisTileWithCopy: the distributed branch at '{:?}' — no distributed \
                 operand exists on this substrate (wrap_with_permute_as_nndma.cpp:801-831)",
                ctx.op(op).loc
            ));
        }
        // (:833-839) the child Copy into CMX — the chain passed: the
        // reference would FIRE (the PerAxisTileDMA rewrite); LOUD
        Err(format!(
            "FusePerAxisTileWithCopy: the full Copy→PerAxisTile→Copy→Copy chain passed at \
             '{:?}' — the PerAxisTileDMA rewrite body has no member on the wall-gated graphs \
             (wrap_with_permute_as_nndma.cpp:1002-1053)",
            ctx.op(op).loc
        ))
    }
}

/// `FuseSpaceToDepthAndPermute` (:1218-1288) — the SpaceToDepth +
/// MemPermute fusion. `checkSpaceToDepthWithPermutePattern`
/// (:612-683): the kind gate, the single-use gate, the
/// Copy(CMX→DDR)→Copy(DDR→CMX) chain, the MemPermute consumer, and
/// the layout-reorder memPerm equality — the wall-gated graphs decline
/// at the kind gate (the r21 trace's "SWKernel is not SpaceToDepth"
/// on every probe; the (j.38) DS census — the member no-ops there).
struct FuseSpaceToDepthAndPermute;

impl RewritePattern for FuseSpaceToDepthAndPermute {
    fn name(&self) -> &'static str {
        "FuseSpaceToDepthAndPermute"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:1218-1288 + :612-683 — the space_to_depth kernel \
         gate declines all 173 LFM probes (the r21 trace)"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(sw_kernel_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:615-618) the kind gate
        if !is_space_to_depth_sw_kernel(ctx, op) {
            return Ok(false);
        }
        // (:622-625) one use
        if ctx.value(ctx.op(op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        // (:627-639) the Copy(CMX→DDR) user
        let Some(copy_to_ddr_op) = get_the_only_user(ctx, op) else {
            return Ok(false);
        };
        if ctx.op(copy_to_ddr_op).name != copy_name() {
            return Ok(false);
        }
        if ctx.value(ctx.op(copy_to_ddr_op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        if has_distributed_operand(ctx, copy_to_ddr_op) {
            return Ok(false);
        }
        let in_ty = ctx.value_type(ctx.op(copy_to_ddr_op).operands[0]);
        let out_ty = ctx.value_type(ctx.op(copy_to_ddr_op).operands[1]);
        if in_ty.mem_kind != MemoryKind::CMX_NN || out_ty.mem_kind != MemoryKind::DDR {
            return Ok(false);
        }
        // (:641-653) the Copy(DDR→CMX) user of that
        let Some(copy_to_cmx_op) = get_the_only_user(ctx, copy_to_ddr_op) else {
            return Ok(false);
        };
        if ctx.op(copy_to_cmx_op).name != copy_name() {
            return Ok(false);
        }
        if ctx.value(ctx.op(copy_to_cmx_op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        if has_distributed_operand(ctx, copy_to_cmx_op) {
            return Ok(false);
        }
        let in_ty = ctx.value_type(ctx.op(copy_to_cmx_op).operands[0]);
        let out_ty = ctx.value_type(ctx.op(copy_to_cmx_op).operands[1]);
        if in_ty.mem_kind != MemoryKind::DDR || out_ty.mem_kind != MemoryKind::CMX_NN {
            return Ok(false);
        }
        // (:655-658) the MemPermute consumer
        let Some(permute_sw_kernel_op) = get_the_only_user(ctx, copy_to_cmx_op) else {
            return Ok(false);
        };
        if !is_mem_perm_sw_kernel(ctx, permute_sw_kernel_op) {
            return Ok(false);
        }
        // (:669-682) the layout-reorder equality — the memPerm must be
        // the in/out order pair's own permutation. The gates passed:
        // the reference would FIRE (the SpaceToBitsDMA rewrite);
        // LOUD (unreachable on the wall graphs — the kind gate
        // declines every probe)
        Err(format!(
            "FuseSpaceToDepthAndPermute: the full S2D chain passed at '{:?}' — the \
             SpaceToDepthDMA rewrite body has no member on the wall-gated graphs \
             (wrap_with_permute_as_nndma.cpp:1239-1287)",
            ctx.op(op).loc
        ))
    }
}

/// `FuseSpaceToDepthWithDistributedCopy` (:1605-1666) — the
/// distributed-copy S2D fusion. `checkSpaceToDepthPattern`
/// (:686-751): the kind gate, the legality gate, the single-use gate,
/// the Copy(CMX→DDR) chain, and THE DISTRIBUTED USER REQUIREMENT
/// (:719-722: the copy-back's user must carry a distributed operand) —
/// the pattern's own requirement declines STRUCTURALLY on this
/// single-cluster substrate.
struct FuseSpaceToDepthWithDistributedCopy;

impl RewritePattern for FuseSpaceToDepthWithDistributedCopy {
    fn name(&self) -> &'static str {
        "FuseSpaceToDepthWithDistributedCopy"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:1605-1666 + :686-751 — the distributed-user \
         requirement declines structurally on this substrate"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(sw_kernel_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:687-690) the kind gate
        if !is_space_to_depth_sw_kernel(ctx, op) {
            return Ok(false);
        }
        // (:693-696) isLegalConvertToDMA
        if !is_legal_convert_to_dma_swkernel(ctx, op) {
            return Ok(false);
        }
        // (:701-704) one use
        if ctx.value(ctx.op(op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        // (:706-717) the Copy(CMX→DDR) user
        let Some(copy_back_to_ddr_op) = get_the_only_user(ctx, op) else {
            return Ok(false);
        };
        if ctx.op(copy_back_to_ddr_op).name != copy_name() {
            return Ok(false);
        }
        if ctx.value(ctx.op(copy_back_to_ddr_op).results[0]).uses.len() != 1 {
            return Ok(false);
        }
        if has_distributed_operand(ctx, copy_back_to_ddr_op) {
            return Ok(false);
        }
        let in_ty = ctx.value_type(ctx.op(copy_back_to_ddr_op).operands[0]);
        let out_ty = ctx.value_type(ctx.op(copy_back_to_ddr_op).operands[1]);
        if in_ty.mem_kind != MemoryKind::CMX_NN || out_ty.mem_kind != MemoryKind::DDR {
            return Ok(false);
        }
        // (:719-722) THE DISTRIBUTED USER — the pattern's own
        // requirement; vacuously false on this single-cluster substrate
        let Some(user) = get_the_only_user(ctx, copy_back_to_ddr_op) else {
            return Ok(false);
        };
        if !has_distributed_operand(ctx, user) {
            return Ok(false);
        }
        Err(format!(
            "FuseSpaceToDepthWithDistributedCopy: a distributed user exists at '{:?}' — \
             no distributed operand exists on this substrate \
             (wrap_with_permute_as_nndma.cpp:1618-1665)",
            ctx.op(op).loc
        ))
    }
}

/// `WrapDepthToSpaceAsDistributedNNDMA` (:1311-1593) — the multi-cluster
/// D2S wrapper. `isValidConversion` (:1354-1387): the kind gate, the
/// legality gate, the NHWC form pair, and the BlocksFirst mode; then
/// `checkPattern` (:1389-1490) — the PatternType resolution over the
/// distributed input/output copies. BOTH finders require distributed
/// operands (:1430-1450 findInputDistributedCopy's hasDistributed
/// operand branch, :1452-1472 findOutputDistributedCopy's) —
/// PatternType::NONE, the structural decline on this single-cluster
/// substrate.
struct WrapDepthToSpaceAsDistributedNNDMA;

impl RewritePattern for WrapDepthToSpaceAsDistributedNNDMA {
    fn name(&self) -> &'static str {
        "WrapDepthToSpaceAsDistributedNNDMA"
    }
    fn reference(&self) -> &'static str {
        "wrap_with_permute_as_nndma.cpp:1311-1593 + :1354-1490 — the distributed-copy \
         finders return NONE structurally on this substrate"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(sw_kernel_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let ctx = &mut *rw.ctx;
        // (:1357-1360) the kind gate
        if !is_depth_to_space_sw_kernel(ctx, op) {
            return Ok(false);
        }
        // (:1364-1367) isLegalConvertToDMA
        if !is_legal_convert_to_dma_swkernel(ctx, op) {
            return Ok(false);
        }
        // (:1369-1376) the NHWC form pair
        let in_ty = ctx.value_type(ctx.op(op).operands[0]);
        let out_ty = ctx.value_type(ctx.op(op).results[0]);
        if in_ty.order != DimsOrder::NHWC || out_ty.order != DimsOrder::NHWC {
            return Ok(false);
        }
        // (:1378-1385) the BlocksFirst mode — the sw lowering's attr;
        // the wall-gated graphs' D2S kernels decline at the kind gate
        // (the r21 trace), so the mode arm is the recorded judgment
        // here
        // (:1389-1490) checkPattern — the distributed finders:
        // findInputDistributedCopy's parent (:1446-1448) and
        // findOutputDistributedCopy's child (:1468) both REQUIRE
        // distributed operands; vacuously absent on this substrate →
        // PatternType::NONE → the structural decline
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{
        DimsOrder, MemoryKind, NdType, QuantStorage, QuantizedType, Shape,
    };
    use crate::vpux::ir::{BlockId, OpBuilder, OpName as BName};

    fn f16(shape: &[i64], order: DimsOrder, mem: MemoryKind) -> NdType {
        NdType::new(Shape::new(shape.to_vec()), order, ElemType::F16, mem)
    }

    fn u8_q(shape: &[i64], mem: MemoryKind) -> NdType {
        let mut t = NdType::new(
            Shape::new(shape.to_vec()),
            DimsOrder::from_num_dims(shape.len()),
            ElemType::U8,
            mem,
        );
        t.quant = Some(std::rc::Rc::new(QuantizedType::Uniform {
            flags: 0,
            storage: QuantStorage::Elem(ElemType::U8),
            expressed: ElemType::F16,
            scale: 1.0,
            zero_point: 0,
            storage_min: 0,
            storage_max: 255,
        }));
        t
    }

    fn module_with_func() -> (IrContext, BlockId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(BName::new("func", "func"), vec![], vec![], mb)
        };
        (ctx, body)
    }

    /// The LFM firing form: Expand([1,1,1,1] NHWC DDR, pads_end C=15)
    /// over a Copy into the [1,16,1,1] CMX buffer, consumed by an
    /// NCEClusterTask (DWCONV) -> Copy(output-DDR) -> SubView at the
    /// Expand's channel extent — the checkPattern walk's exact
    /// legality form (the r21 probe's own BEFORE/AFTER ground truth).
    #[test]
    fn fuse_expand_with_copy_fires_the_fp16_arm() {
        let (mut ctx, body) = module_with_func();
        let (expand, copy) = {
            let mut b = OpBuilder::new(&mut ctx);
            let ddr_in = f16(&[1, 1, 1, 1], DimsOrder::NHWC, MemoryKind::DDR);
            let ddr_exp = f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::DDR);
            let cmx_out = f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::CMX_NN);
            let ddr_out = f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::DDR);
            let src = b.create(
                BName::new("const", "Declare"),
                vec![],
                vec![ddr_in.clone()],
                body,
            );
            let src_res = b.ctx().op(src).results[0];
            let alloc_exp = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            let alloc_exp_res = b.ctx().op(alloc_exp).results[0];
            let expand = b.create(
                BName::new("VPUIP", "Expand"),
                vec![src_res, alloc_exp_res],
                vec![ddr_exp.clone()],
                body,
            );
            b.ctx()
                .set_attr(expand, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(expand, "pads_end", Attribute::IntArray(vec![0, 15, 0, 0]));
            let expand_res = b.ctx().op(expand).results[0];
            let alloc_cmx = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![cmx_out.clone()],
                body,
            );
            let alloc_cmx_res = b.ctx().op(alloc_cmx).results[0];
            let copy = b.create(
                BName::new("VPUIP", "Copy"),
                vec![expand_res, alloc_cmx_res],
                vec![f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            let copy_res = b.ctx().op(copy).results[0];
            // the walk: NCEClusterTask (DWCONV) consuming the copy
            let nce = b.create(
                BName::new("VPUIP", "NCEClusterTask"),
                vec![copy_res, copy_res, copy_res, copy_res],
                vec![f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            b.ctx().set_attr(
                nce,
                "nce_task_type",
                Attribute::Int {
                    value: 1,
                    width: 32,
                },
            );
            let nce_res = b.ctx().op(nce).results[0];
            // the NCE task's user: the output-DDR copy
            let alloc_out = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![ddr_out.clone()],
                body,
            );
            let alloc_out_res = b.ctx().op(alloc_out).results[0];
            let copy_out = b.create(
                BName::new("VPUIP", "Copy"),
                vec![nce_res, alloc_out_res],
                vec![f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            let copy_out_res = b.ctx().op(copy_out).results[0];
            // the leaf: SubView at the Expand's channel extent
            let sv = b.create(
                BName::new("VPUIP", "SubView"),
                vec![copy_out_res],
                vec![f16(&[1, 1, 1, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            b.ctx()
                .set_attr(sv, "static_offsets", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(sv, "static_sizes", Attribute::IntArray(vec![1, 1, 1, 1]));
            let sv_res = b.ctx().op(sv).results[0];
            b.create(BName::new("func", "return"), vec![sv_res], vec![], body);
            (expand, copy)
        };

        // the pattern bucket over the func body
        let mut set = PatternSet::new();
        set.add(Box::new(FuseExpandAndPermuteWithCopy));
        set.add(Box::new(FuseExpandWithCopy));
        set.add(Box::new(FuseExpandWithUpsampling));
        let changed = collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(changed, "the pattern must fire");

        // the census (the reference's own BEFORE/AFTER delta): ExpandDMA
        // +1, Expand -1, Copy -1, memref.alloc -1 (the runLocalDCE)
        let names: Vec<String> = ctx
            .walk_block(body)
            .into_iter()
            .map(|o| format!("{}.{}", ctx.op(o).name.dialect, ctx.op(o).name.op))
            .collect();
        assert!(
            names.iter().any(|n| n == "VPUIP.ExpandDMA"),
            "the ExpandDMA must exist: {names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "VPUIP.Expand"),
            "the Expand must be erased: {names:?}"
        );
        assert_eq!(
            names.iter().filter(|n| *n == "VPUIP.Copy").count(),
            1,
            "exactly ONE Copy (the output-DDR one) must survive: {names:?}"
        );
        assert_eq!(
            names.iter().filter(|n| *n == "memref.alloc").count(),
            2,
            "the Expand's dead DDR alloc must be DCE'd (the CMX + output-DDR allocs remain): \
             {names:?}"
        );
        // the ExpandDMA's form: input = the Expand's input, output_buff
        // = the CMX buffer, pads preserved
        let dma = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("VPUIP", "ExpandDMA"))
            .unwrap();
        assert_eq!(ctx.op(dma).operands.len(), 2);
        assert_eq!(
            ctx.value_type(ctx.op(dma).operands[0]).shape.raw().to_vec(),
            vec![1, 1, 1, 1]
        );
        assert_eq!(
            ctx.value_type(ctx.op(dma).operands[1]).mem_kind,
            MemoryKind::CMX_NN
        );
        assert_eq!(
            ctx.get_attr(dma, "pads_end")
                .and_then(|a| a.as_int_array())
                .unwrap()
                .to_vec(),
            vec![0, 15, 0, 0]
        );
        // the NCE task now reads the ExpandDMA's result
        let nce_after = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("VPUIP", "NCEClusterTask"))
            .unwrap();
        let dma_result = ctx.op(dma).results[0];
        assert_eq!(ctx.op(nce_after).operands[0], dma_result);
        let _ = (expand, copy);
    }

    /// The rotary pad_filter decline: pads_end=[15,0,0,0] — the FIRST
    /// nonzero axis is N, not C — `hasPadAndPadAtChannel` declines
    /// (the r21 trace's exact form).
    #[test]
    fn pad_at_n_declines() {
        let (mut ctx, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ddr_in = f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::DDR);
            let ddr_exp = f16(&[16, 16, 1, 1], DimsOrder::NHWC, MemoryKind::DDR);
            let cmx_out = f16(&[16, 16, 1, 1], DimsOrder::NHWC, MemoryKind::CMX_NN);
            let src = b.create(
                BName::new("const", "Declare"),
                vec![],
                vec![ddr_in.clone()],
                body,
            );
            let src_res = b.ctx().op(src).results[0];
            let alloc_exp = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![ddr_exp.clone()],
                body,
            );
            let alloc_exp_res = b.ctx().op(alloc_exp).results[0];
            let expand = b.create(
                BName::new("VPUIP", "Expand"),
                vec![src_res, alloc_exp_res],
                vec![ddr_exp.clone()],
                body,
            );
            b.ctx()
                .set_attr(expand, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(expand, "pads_end", Attribute::IntArray(vec![15, 0, 0, 0]));
            let expand_res = b.ctx().op(expand).results[0];
            let alloc_cmx = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![cmx_out.clone()],
                body,
            );
            let alloc_cmx_res = b.ctx().op(alloc_cmx).results[0];
            let copy = b.create(
                BName::new("VPUIP", "Copy"),
                vec![expand_res, alloc_cmx_res],
                vec![cmx_out.clone()],
                body,
            );
            let copy_res = b.ctx().op(copy).results[0];
            b.create(BName::new("func", "return"), vec![copy_res], vec![], body);
        }

        let mut set = PatternSet::new();
        set.add(Box::new(FuseExpandAndPermuteWithCopy));
        set.add(Box::new(FuseExpandWithCopy));
        set.add(Box::new(FuseExpandWithUpsampling));
        let changed = collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(!changed, "pads at N must decline every pattern");
        let names: Vec<String> = ctx
            .walk_block(body)
            .into_iter()
            .map(|o| format!("{}.{}", ctx.op(o).name.dialect, ctx.op(o).name.op))
            .collect();
        assert!(
            names.iter().any(|n| n == "VPUIP.Expand"),
            "the Expand survives"
        );
        assert!(
            !names.iter().any(|n| n == "VPUIP.ExpandDMA"),
            "no ExpandDMA may exist"
        );
    }

    /// The CONV-consumer decline: a CONV NCE task is NOT an "NCE but
    /// not Conv" recursion op, so it goes to checkLastChild, whose
    /// operand channel extent (16) != the Expand input's (1) — the
    /// dirty-channels legality comment's own illegal-pattern form
    /// (:503-505).
    #[test]
    fn conv_consumer_declines() {
        let (mut ctx, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ddr_in = f16(&[1, 1, 1, 1], DimsOrder::NHWC, MemoryKind::DDR);
            let ddr_exp = f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::DDR);
            let cmx_out = f16(&[1, 16, 1, 1], DimsOrder::NHWC, MemoryKind::CMX_NN);
            let nce_out = f16(&[1, 8, 1, 1], DimsOrder::NHWC, MemoryKind::CMX_NN);
            let src = b.create(
                BName::new("const", "Declare"),
                vec![],
                vec![ddr_in.clone()],
                body,
            );
            let src_res = b.ctx().op(src).results[0];
            let alloc_exp = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![ddr_exp.clone()],
                body,
            );
            let alloc_exp_res = b.ctx().op(alloc_exp).results[0];
            let expand = b.create(
                BName::new("VPUIP", "Expand"),
                vec![src_res, alloc_exp_res],
                vec![ddr_exp.clone()],
                body,
            );
            b.ctx()
                .set_attr(expand, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(expand, "pads_end", Attribute::IntArray(vec![0, 15, 0, 0]));
            let expand_res = b.ctx().op(expand).results[0];
            let alloc_cmx = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![cmx_out.clone()],
                body,
            );
            let alloc_cmx_res = b.ctx().op(alloc_cmx).results[0];
            let copy = b.create(
                BName::new("VPUIP", "Copy"),
                vec![expand_res, alloc_cmx_res],
                vec![cmx_out.clone()],
                body,
            );
            let copy_res = b.ctx().op(copy).results[0];
            let nce = b.create(
                BName::new("VPUIP", "NCEClusterTask"),
                vec![copy_res, copy_res, copy_res, copy_res],
                vec![nce_out.clone()],
                body,
            );
            b.ctx().set_attr(
                nce,
                "nce_task_type",
                Attribute::Int {
                    value: 0,
                    width: 32,
                },
            );
            let nce_res = b.ctx().op(nce).results[0];
            b.create(BName::new("func", "return"), vec![nce_res], vec![], body);
        }

        let mut set = PatternSet::new();
        set.add(Box::new(FuseExpandWithCopy));
        let changed = collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(!changed, "the CONV consumer must decline the pattern");
    }

    /// The U8 arm: a QUANTIZED U8 Expand with the same Copy form fires
    /// through checkExpandU8Pattern — NO uses-walk (the walk is the
    /// FP16 arm's gate :557-560; the U8 comment's "any value is a
    /// normal data").
    #[test]
    fn quantized_u8_fires() {
        let (mut ctx, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ddr_in = u8_q(&[1, 1, 1, 1], MemoryKind::DDR);
            let ddr_exp = u8_q(&[1, 16, 1, 1], MemoryKind::DDR);
            let cmx_out = u8_q(&[1, 16, 1, 1], MemoryKind::CMX_NN);
            let src = b.create(
                BName::new("const", "Declare"),
                vec![],
                vec![ddr_in.clone()],
                body,
            );
            let src_res = b.ctx().op(src).results[0];
            let alloc_exp = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![ddr_exp.clone()],
                body,
            );
            let alloc_exp_res = b.ctx().op(alloc_exp).results[0];
            let expand = b.create(
                BName::new("VPUIP", "Expand"),
                vec![src_res, alloc_exp_res],
                vec![ddr_exp.clone()],
                body,
            );
            b.ctx()
                .set_attr(expand, "pads_begin", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(expand, "pads_end", Attribute::IntArray(vec![0, 15, 0, 0]));
            let expand_res = b.ctx().op(expand).results[0];
            let alloc_cmx = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![cmx_out.clone()],
                body,
            );
            let alloc_cmx_res = b.ctx().op(alloc_cmx).results[0];
            let copy = b.create(
                BName::new("VPUIP", "Copy"),
                vec![expand_res, alloc_cmx_res],
                vec![cmx_out.clone()],
                body,
            );
            let copy_res = b.ctx().op(copy).results[0];
            b.create(BName::new("func", "return"), vec![copy_res], vec![], body);
        }

        let mut set = PatternSet::new();
        set.add(Box::new(FuseExpandWithCopy));
        let changed = collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(
            changed,
            "the quantized-U8 form must fire (no NCE consumers)"
        );
        assert!(ctx
            .walk_block(body)
            .into_iter()
            .any(|o| ctx.op(o).name == OpName::new("VPUIP", "ExpandDMA")));
    }

    /// The second bucket's kind gates: a non-reorder SwKernel (the
    /// LFM/DS population — RMS/Convert/...) declines every pattern
    /// (the r21 trace's 173 zero-firing probes).
    #[test]
    fn sw_kernel_kind_gates_decline() {
        let (mut ctx, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            // the module-level SW func WITHOUT a kernel_entry (the
            // builtin forms) — every kind gate declines
            let f = {
                let mb = b.ctx().module_block();
                b.create(BName::new("func", "func"), vec![], vec![], mb)
            };
            b.ctx().set_attr(
                f,
                "sym_name",
                Attribute::Str("@VPU.SW::@builtin_Convert".into()),
            );
            let cmx = f16(&[1, 4, 1, 1], DimsOrder::NHWC, MemoryKind::CMX_NN);
            let src = b.create(BName::new("const", "Declare"), vec![], vec![cmx], body);
            let src_res = b.ctx().op(src).results[0];
            let sk = b.create(
                BName::new("VPUIP", "SW.Kernel"),
                vec![src_res, src_res],
                vec![f16(&[1, 4, 1, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            b.ctx().set_attr(
                sk,
                "kernel_function",
                Attribute::Str("@VPU.SW::@builtin_Convert".into()),
            );
            let sk_res = b.ctx().op(sk).results[0];
            b.create(BName::new("func", "return"), vec![sk_res], vec![], body);
        }

        let mut set = PatternSet::new();
        set.add(Box::new(FuseMemPermuteWithCopy));
        set.add(Box::new(FuseDistributedCopyWithMemPermute));
        set.add(Box::new(FuseDDRCopyWithMemPermute));
        set.add(Box::new(FusePerAxisTileWithCopy));
        set.add(Box::new(FuseSpaceToDepthAndPermute));
        set.add(Box::new(FuseSpaceToDepthWithDistributedCopy));
        set.add(Box::new(WrapDepthToSpaceAsDistributedNNDMA));
        let changed = collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(
            !changed,
            "a builtin_Convert kernel declines every kind gate"
        );
    }

    /// `FuseMemPermuteWithCopy` (:867-921) — the FIRING form, the
    /// prefill walk's own chain class: Copy(DDR→CMX NCHW) →
    /// SW.Kernel(reorder) → Copy(CMX→DDR) → Copy(DDR→CMX) over
    /// [1,2048,19,1] becomes ONE PermuteDMA(DDR → CMX) with the
    /// SwKernel's mem_perm; the copy-back, the SwKernel and the
    /// chain-head Copy are erased, the orphaned staging allocs die at
    /// the driver's runLocalDCE.
    #[test]
    fn fuse_mem_permute_with_copy_fires() {
        use crate::vpux::backend::lower_vpu2_vpuip::sw_kernel::reverse_permutation;
        let (mut ctx, body) = module_with_func();
        let (src_res, alloc4_res) = {
            let mut b = OpBuilder::new(&mut ctx);
            // the module-level builtin func: kernel_entry = "reorder"
            let mb = b.ctx().module_block();
            let f = b.create(BName::new("func", "func"), vec![], vec![], mb);
            b.ctx()
                .set_attr(f, "sym_name", Attribute::Str("builtin_MemPermute".into()));
            b.ctx()
                .set_attr(f, "VPU.kernel_entry", Attribute::Str("reorder".into()));
            // the chain head source (DDR)
            let src = b.create(
                BName::new("const", "Declare"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NCHW, MemoryKind::DDR)],
                body,
            );
            let src_res = b.ctx().op(src).results[0];
            // Copy(DDR→CMX) — the chain head
            let a1 = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NCHW, MemoryKind::CMX_NN)],
                body,
            );
            let a1_res = b.ctx().op(a1).results[0];
            let copy_in = b.create(
                BName::new("VPUIP", "Copy"),
                vec![src_res, a1_res],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NCHW, MemoryKind::CMX_NN)],
                body,
            );
            let copy_in_res = b.ctx().op(copy_in).results[0];
            // SW.Kernel(reorder) CMX NCHW→NHWC
            let a2 = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            let a2_res = b.ctx().op(a2).results[0];
            let (sk, sk_body) = b.create_with_body(
                BName::new("VPUIP", "SW.Kernel"),
                vec![copy_in_res, a2_res],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            b.ctx().set_attr(
                sk,
                "kernel_function",
                Attribute::Str("@VPU.SW::@builtin_MemPermute".into()),
            );
            // the SwKernelRun's attrs[0] = the sw lowering's reversed
            // permutation stamp of mem_perm (0,2,3,1)
            let run = b.create(BName::new("VPUIP", "SwKernelRun"), vec![], vec![], sk_body);
            b.ctx().set_attr(
                run,
                "attrs",
                Attribute::Array(vec![Attribute::IntArray(reverse_permutation(&[
                    0, 2, 3, 1,
                ]))]),
            );
            let sk_res = b.ctx().op(sk).results[0];
            // Copy(CMX→DDR) — the copy-back
            let a3 = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            let a3_res = b.ctx().op(a3).results[0];
            let copy_back = b.create(
                BName::new("VPUIP", "Copy"),
                vec![sk_res, a3_res],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            let copy_back_res = b.ctx().op(copy_back).results[0];
            // Copy(DDR→CMX) — the child the PermuteDMA replaces
            let a4 = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            let a4_res = b.ctx().op(a4).results[0];
            let child = b.create(
                BName::new("VPUIP", "Copy"),
                vec![copy_back_res, a4_res],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            let child_res = b.ctx().op(child).results[0];
            b.create(BName::new("func", "return"), vec![child_res], vec![], body);
            (src_res, a4_res)
        };

        let mut set = PatternSet::new();
        set.add(Box::new(FuseMemPermuteWithCopy));
        let changed = collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(changed, "the full chain fires");

        let mut dmas = 0;
        let mut kernels = 0;
        let mut copies = 0;
        let mut allocs = 0;
        for &o in &ctx.walk_block(body) {
            let n = &ctx.op(o).name;
            if *n == permute_dma_name() {
                dmas += 1;
                // the product reads the chain head's DDR source and the
                // child Copy's CMX buffer (:910-912)
                assert_eq!(ctx.op(o).operands[0], src_res);
                assert_eq!(ctx.op(o).operands[1], alloc4_res);
                // mem_perm (the substrate's IntArray convention)
                assert_eq!(
                    ctx.get_attr(o, "mem_perm").and_then(|a| a.as_int_array()),
                    Some(&[0, 2, 3, 1][..])
                );
                // port stays unset (PermuteDMAOp::create's nullptr)
                assert!(ctx.get_attr(o, "port").is_none());
                // the result replaces the child Copy's result
                let ret = ctx
                    .walk_block(body)
                    .iter()
                    .copied()
                    .find(|&x| ctx.op(x).name == BName::new("func", "return"))
                    .unwrap();
                assert_eq!(ctx.op(ret).operands[0], ctx.op(o).results[0]);
            }
            if n.dialect == "VPUIP" && n.op == "SW.Kernel" {
                kernels += 1;
            }
            if n.dialect == "VPUIP" && n.op == "Copy" {
                copies += 1;
            }
            if n.dialect == "memref" && n.op == "alloc" {
                allocs += 1;
            }
        }
        assert_eq!(dmas, 1, "one PermuteDMA");
        assert_eq!(kernels, 0, "the SwKernel is erased (:917)");
        assert_eq!(copies, 0, "all three Copies are erased/replaced");
        assert_eq!(allocs, 1, "only the child's CMX buffer survives the DCE");
    }

    /// The child gate (:244-250): the chain's last Copy must land in
    /// CMX — a DDR output declines (checkPermuteWithCopyPattern's
    /// final gate).
    #[test]
    fn fuse_mem_permute_with_copy_declines_ddr_child() {
        use crate::vpux::backend::lower_vpu2_vpuip::sw_kernel::reverse_permutation;
        let (mut ctx, body) = module_with_func();
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mb = b.ctx().module_block();
            let f = b.create(BName::new("func", "func"), vec![], vec![], mb);
            b.ctx()
                .set_attr(f, "sym_name", Attribute::Str("builtin_MemPermute".into()));
            b.ctx()
                .set_attr(f, "VPU.kernel_entry", Attribute::Str("reorder".into()));
            let src = b.create(
                BName::new("const", "Declare"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NCHW, MemoryKind::DDR)],
                body,
            );
            let src_res = b.ctx().op(src).results[0];
            let a1 = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NCHW, MemoryKind::CMX_NN)],
                body,
            );
            let a1_res = b.ctx().op(a1).results[0];
            let copy_in = b.create(
                BName::new("VPUIP", "Copy"),
                vec![src_res, a1_res],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NCHW, MemoryKind::CMX_NN)],
                body,
            );
            let copy_in_res = b.ctx().op(copy_in).results[0];
            let a2 = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            let a2_res = b.ctx().op(a2).results[0];
            let (sk, sk_body) = b.create_with_body(
                BName::new("VPUIP", "SW.Kernel"),
                vec![copy_in_res, a2_res],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::CMX_NN)],
                body,
            );
            b.ctx().set_attr(
                sk,
                "kernel_function",
                Attribute::Str("@VPU.SW::@builtin_MemPermute".into()),
            );
            let run = b.create(BName::new("VPUIP", "SwKernelRun"), vec![], vec![], sk_body);
            b.ctx().set_attr(
                run,
                "attrs",
                Attribute::Array(vec![Attribute::IntArray(reverse_permutation(&[
                    0, 2, 3, 1,
                ]))]),
            );
            let sk_res = b.ctx().op(sk).results[0];
            let a3 = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            let a3_res = b.ctx().op(a3).results[0];
            let copy_back = b.create(
                BName::new("VPUIP", "Copy"),
                vec![sk_res, a3_res],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            let copy_back_res = b.ctx().op(copy_back).results[0];
            // the child Copy lands in DDR — the gate declines
            let a4 = b.create(
                BName::new("memref", "alloc"),
                vec![],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            let a4_res = b.ctx().op(a4).results[0];
            let child = b.create(
                BName::new("VPUIP", "Copy"),
                vec![copy_back_res, a4_res],
                vec![f16(&[1, 2048, 19, 1], DimsOrder::NHWC, MemoryKind::DDR)],
                body,
            );
            let child_res = b.ctx().op(child).results[0];
            b.create(BName::new("func", "return"), vec![child_res], vec![], body);
        }
        let mut set = PatternSet::new();
        set.add(Box::new(FuseMemPermuteWithCopy));
        let changed = collect_ops_and_apply_patterns(&mut ctx, body, set).unwrap();
        assert!(!changed, "a DDR child Copy declines (:244-250)");
        let any_dma = ctx
            .walk_block(body)
            .iter()
            .any(|&o| ctx.op(o).name == permute_dma_name());
        assert!(!any_dma, "no PermuteDMA is created");
    }
}
