//! The translated IE-dialect passes (wave 4), each 1:1 from
//! `src/vpux_compiler/src/dialect/IE/transforms/passes/*.cpp`, plus the
//! NPU40XX DefaultHW IE pipeline assembly in the PINNED reference order
//! (`NPU40XX/dialect/IE/transforms/pipelines.cpp:174-289`
//! `IE::arch40xx::buildDefaultHWPipeline`). Passes not yet translated are
//! registered as [`UntranslatedPass`] entries with their citations —
//! running the pipeline fails loudly at the first one (no silent no-ops),
//! and the integration gate runs the TRANSLATED subset in their pinned
//! positions, characterizing the op inventory after each stage.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, NdType, Shape};
use crate::vpux::ir::{Attribute, BlockId, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::adjust_layouts::AdjustLayoutsPass;
use crate::vpux::passes::canonicalizer::CanonicalizerPass;
use crate::vpux::passes::convert_gqa_to_attention_dma::ConvertGQAToAttentionDMAPass;
use crate::vpux::passes::convert_nce_ops_to_4d::ConvertNceOpsTo4DPass;
use crate::vpux::passes::convert_precision_to_fp::ConvertPrecisionToFPPass;
use crate::vpux::passes::convert_shape_to_4d::ConvertShapeTo4DPass;
use crate::vpux::passes::drivers;
use crate::vpux::passes::transpose_to_permute_cast::TransposeToPermuteCastPass;
use crate::vpux::passes::{Pass, PassContext, PassError, UntranslatedPass};

/// The IE pipeline options with the NPU40XX DefaultHW values.
///
/// - `enable_grouped_matmul` = TRUE — the NPU40XX option
///   (NPU40XX/core/pipelines_options.hpp:34-36, llvm::cl::init(true)),
///   copied into IE::TransformOptions/LowPrecisionOptions/
///   AttentionProcessingOptions by matchAndCopyOptionValuesFrom
///   (passes.hpp:436-439); the IE/passes.td "false" default is
///   overridden. MILE-12 dump-first: the reference's ILP-entry carries
///   CollapseBatch's Reshape+FC products on the 198 weight matmuls
///   (probe-ds12-ilp-b), which only run under this option.
/// - `force_attention_decomposition` = true — NPU40XX has no native SDPA
///   (NPU40XX/dialect_pipeline_strategy.cpp:46-47).
pub struct IEPipelineOptions {
    pub enable_grouped_matmul: bool,
    pub force_attention_decomposition: bool,
    /// passes.td:1337-1339 — `enableConvertFCToConv`, default TRUE (the
    /// AdjustNCEOpsWithI32Inputs/OperationConversion gates read it).
    /// ReferenceSW alone overwrites it false (options_setup.hpp:221);
    /// the NPU40XX DefaultHW keeps the default.
    pub enable_convert_fc_to_conv: bool,
    /// passes.hpp:635-637 — `enableD2SToTransposedConvConversion`,
    /// default TRUE (llvm::cl::init(true)). The only overwrite to
    /// false is the HOST dynamic-shape default (options_setup.hpp:246,
    /// setupHostDynamicShapeDefaults — DepthToSpace as a SHAVE op for
    /// HostCompile); the NPU40XX DefaultHW keeps the default, so the
    /// buildConvertToEfficientOps :501-503 member RUNS under the
    /// golden config.
    pub enable_d2s_to_transposed_conv_conversion: bool,
}

impl Default for IEPipelineOptions {
    fn default() -> Self {
        IEPipelineOptions {
            enable_grouped_matmul: true,
            force_attention_decomposition: true,
            enable_convert_fc_to_conv: true,
            enable_d2s_to_transposed_conv_conversion: true,
        }
    }
}

/// The func.func body blocks a FunctionPass runs over (mlir
/// FunctionPass::getOperation → FuncOp; our module holds one main func).
pub fn func_bodies(ctx: &IrContext) -> Vec<BlockId> {
    let mb = ctx.module_block();
    ctx.get_ops_by_name(mb, "func", "func")
        .into_iter()
        .flat_map(|f| ctx.op(f).regions.clone())
        .flat_map(|r| ctx.region(r).blocks.clone())
        .collect()
}

// ---------------------------------------------------------------------------
// SwishFusionPass — dialect/IE/transforms/passes/swish_fusion.cpp (134 l)
// ---------------------------------------------------------------------------

/// swish_fusion.cpp:29-96 `SwishFusion` — an OpRewritePattern on
/// IE.MultiplyOp: a Multiply whose one operand is a Sigmoid of the OTHER
/// operand becomes IE.Swish(that operand).
struct SwishFusion;

impl RewritePattern for SwishFusion {
    fn name(&self) -> &'static str {
        "SwishFusion"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swish_fusion.cpp:29-96"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MULTIPLY())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // swish_fusion.cpp:66-69 — the dequantized case: either input of
        // the Multiply may be the Sigmoid.
        let od = rw.ctx.op(op);
        if od.operands.len() != 2 {
            return Ok(false);
        }
        let (i1, i2) = (od.operands[0], od.operands[1]);
        // swish_fusion.cpp:72-80 — the quantized case (Sigmoid behind a
        // FakeQuantize) is not exercised by the corpus (no FQ ops); the
        // pattern's FQ probe is recorded as scoped-out with the citation.
        let sigmoid_op = [i1, i2].iter().copied().find_map(|v| {
            let d = rw.ctx.defining_op(v)?;
            if ie::is(rw.ctx, d, &ie::SIGMOID()) {
                Some(d)
            } else {
                None
            }
        });
        let Some(sigmoid_op) = sigmoid_op else {
            // matchFailed: "No Sigmoid operation connected to Multiply"
            return Ok(false);
        };
        let sig_input = rw.ctx.op(sigmoid_op).operands[0];
        // swish_fusion.cpp:86-88 — the Sigmoid's input must be the
        // Multiply's other operand.
        if sig_input != i1 && sig_input != i2 {
            return Ok(false);
        }
        // swish_fusion.cpp:90-93
        let swish = ie::create_swish(rw, op, sig_input);
        rw.replace_op(op, &[swish]);
        Ok(true)
    }
}

/// swish_fusion.cpp:102-124 `SwishFusionPass::safeRunOnFunc` —
/// collectOpsAndApplyPatterns (which DCEs the orphaned Sigmoid).
pub struct SwishFusionPass;

impl Pass for SwishFusionPass {
    fn name(&self) -> &'static str {
        "IE.swish-fusion"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/swish_fusion.cpp:102-124"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(SwishFusion));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.swish-fusion",
                message: e,
            })?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ReshapeMatMulInputsPass — reshape_matmul_inputs.cpp (449 l)
// ---------------------------------------------------------------------------

/// reshape_matmul_inputs.cpp:28-98 `InputsTo2D` — lift 1D MatMul operands
/// (and the output) to 2D via Reshape; transpose flags reinterpreted per
/// the doc table. Only fires when a operand rank is 1.
fn inputs_to_2d(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let od = rw.ctx.op(op);
    let (lhs, rhs) = (od.operands[0], od.operands[1]);
    let out = od.results[0];
    let lhs_shape = rw.ctx.value(lhs).ty.shape.raw().to_vec();
    let rhs_shape = rw.ctx.value(rhs).ty.shape.raw().to_vec();
    let out_shape = rw.ctx.value(out).ty.shape.raw().to_vec();
    let (lhs_rank, rhs_rank) = (lhs_shape.len(), rhs_shape.len());
    // reshape_matmul_inputs.cpp:59-61
    if lhs_rank > 1 && rhs_rank > 1 {
        return Ok(false);
    }
    // reshape_matmul_inputs.cpp:62-67 — all three DimsOrders must be
    // identity (the substrate types carry rank-canonical orders, which
    // ARE identity — from_num_dims).
    let identity = |v: ValueId| rw.ctx.value(v).ty.order.is_identity();
    if !identity(lhs) || !identity(rhs) || !identity(out) {
        return Ok(false);
    }
    // reshape_matmul_inputs.cpp:68-83
    let ta = ie::matmul_transpose_a(rw.ctx, op);
    let tb = ie::matmul_transpose_b(rw.ctx, op);
    let new_lhs: Vec<i64> = if lhs_rank == 1 {
        if ta {
            vec![lhs_shape[0], 1]
        } else {
            vec![1, lhs_shape[0]]
        }
    } else {
        lhs_shape.clone()
    };
    let new_rhs: Vec<i64> = if rhs_rank == 1 {
        if tb {
            vec![1, rhs_shape[0]]
        } else {
            vec![rhs_shape[0], 1]
        }
    } else {
        rhs_shape.clone()
    };
    // reshape_matmul_inputs.cpp:85-97 — createOrFold<IE::ReshapeOp> (the
    // fold path is const-dialect canonicalization, recorded gap; create
    // is the non-fold behavior) + cloneMatMulOp + reshape_out. The
    // reshape locs are appendLoc on the VALUE locs (:87-88 lhs/rhs, :93
    // out = the origOp itself).
    let reshape_lhs = ie::create_reshape(rw, op, lhs, new_lhs);
    set_value_created_loc(rw, reshape_lhs, lhs, "reshape_lhs");
    let reshape_rhs = ie::create_reshape(rw, op, rhs, new_rhs);
    set_value_created_loc(rw, reshape_rhs, rhs, "reshape_rhs");
    let new_mm = ie::clone_matmul(rw, op, reshape_lhs, reshape_rhs, None, None);
    let new_out = rw.ctx.op(new_mm).results[0];
    let reshape_out = ie::create_reshape(rw, op, new_out, out_shape);
    set_created_loc(rw, reshape_out, op, "reshape_out");
    rw.replace_op(op, &[reshape_out]);
    Ok(true)
}

/// reshape_matmul_inputs.cpp:342-406 `SoftMaxTo4D` — reshape a SoftMax
/// whose input is a Reshape-of-MatMul to the 4D form aligned with the
/// reshaped MatMul, adjusting the axis.
fn softmax_to_4d(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    // reshape_matmul_inputs.cpp:344-360 — skipDequantOpIfPresent (FQ/
    // DynamicDequant — no FQ in the corpus, recorded with the citation);
    // the input's defining op must be IE.Reshape whose input is a MatMul.
    let input = rw.ctx.op(op).operands[0];
    let Some(reshape_op) = rw.ctx.defining_op(input) else {
        return Ok(false);
    };
    if !ie::is(rw.ctx, reshape_op, &ie::RESHAPE()) {
        return Ok(false);
    }
    let reshape_input = rw.ctx.op(reshape_op).operands[0];
    let Some(mm) = rw.ctx.defining_op(reshape_input) else {
        return Ok(false);
    };
    if !ie::is(rw.ctx, mm, &ie::MATMUL()) {
        return Ok(false);
    }
    let out = rw.ctx.op(op).results[0];
    let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
    let out_shape = rw.ctx.value(out).ty.shape.raw().to_vec();
    let (in_rank, out_rank) = (in_shape.len(), out_shape.len());
    // reshape_matmul_inputs.cpp:372-377
    if in_rank == 4 && out_rank == 4 && out_shape[0] == 1 {
        return Ok(false);
    }
    if in_rank < 2 {
        return Ok(false);
    }
    // reshape_matmul_inputs.cpp:378-382 — axis must be in the last two dims
    let mut axis = ie::softmax_axis(rw.ctx, op);
    if axis < 0 {
        axis += in_rank as i64;
    }
    if axis < (in_rank as i64 - 2) {
        return Ok(false);
    }
    // reshape_matmul_inputs.cpp:383-391
    let in_batch: i64 = in_shape[..in_rank - 2].iter().product();
    let new_in_shape = vec![1, in_batch, in_shape[in_rank - 2], in_shape[in_rank - 1]];
    axis += (new_in_shape.len() as i64) - (in_rank as i64);
    // reshape_matmul_inputs.cpp:395-405 — createOrFold reshapes (the
    // fold path is the recorded const gap; create is the non-fold
    // behavior) + SoftMaxOp::create(builder, origOp->getLoc(), ...)
    let reshape_in = ie::create_reshape(rw, op, input, new_in_shape);
    set_value_created_loc(rw, reshape_in, input, "reshape_in");
    let ty = rw.ctx.value(reshape_in).ty.clone();
    let new_softmax = rw.create_before(op, ie::SOFTMAX(), vec![reshape_in], vec![ty]);
    rw.ctx.op_mut(new_softmax).loc = Some(rw.ctx.op(op).loc.clone().unwrap_or_default());
    rw.ctx.set_attr(
        new_softmax,
        "axis",
        Attribute::Int {
            value: axis,
            width: 64,
        },
    );
    let new_out = rw.ctx.op(new_softmax).results[0];
    let reshape_out = ie::create_reshape(rw, op, new_out, out_shape);
    set_value_created_loc(rw, reshape_out, out, "reshape_out");
    rw.replace_op(op, &[reshape_out]);
    Ok(true)
}

/// reshape_matmul_inputs.cpp:107-148 `TransposeInputs` (the RMMI walker,
/// NOT the canonicalizer's same-named pattern) — normalize tb=false
/// matmuls to tb=true by materializing an explicit Transpose on the
/// non-transposed side, clearing both flags on the clone.
fn rmmi_transpose_inputs(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    // :111-113 — decline the canonical form only
    // (isMatmulWithRHSTransposition, IE/utils/matmul.cpp:218-220:
    // !transposeA && transposeB — LFM r13: previously transcribed as
    // `ta || tb` decline, wrongly skipping the ta-true forms the
    // canonicalizer may leave when its own sweep is bypassed)
    if !ie::matmul_transpose_a(rw.ctx, op) && ie::matmul_transpose_b(rw.ctx, op) {
        return Ok(false);
    }
    // :115-126 — the swap-last-two order per input rank (rank < 2 has
    // none: the walker declines)
    let swapped_order = |rank: usize| -> Option<Vec<i64>> {
        if rank < 2 {
            return None;
        }
        let mut perm: Vec<i64> = (0..rank as i64).collect();
        perm.swap(rank - 1, rank - 2);
        Some(perm)
    };
    let od = rw.ctx.op(op);
    let (input1, input2) = (od.operands[0], od.operands[1]);
    // :128-140 getInput(!transposeA, input1, "input_1"): ta=false → keep
    // (the isTranspose arg is TRUE); ta=true → transpose the un-do
    let input1 = if ie::matmul_transpose_a(rw.ctx, op) {
        let rank = rw.ctx.value(input1).ty.shape.rank();
        let Some(perm) = swapped_order(rank) else {
            return Ok(false);
        };
        let v = ie::create_transpose(rw, op, input1, perm);
        // :126 — appendLoc(matmulOp->getLoc(), locSuffix)
        set_created_loc(rw, v, op, "input_1");
        v
    } else {
        input1
    };
    // :141-144 getInput(transposeB, input2, "input_2"): tb=true → keep
    // (the isTranspose arg); tb=false → transpose
    let input2 = if ie::matmul_transpose_b(rw.ctx, op) {
        input2
    } else {
        let rank = rw.ctx.value(input2).ty.shape.rank();
        let Some(perm) = swapped_order(rank) else {
            return Ok(false);
        };
        let v = ie::create_transpose(rw, op, input2, perm);
        set_created_loc(rw, v, op, "input_2");
        v
    };
    // :146-148 — cloneMatMulOp(ta=false, tb=true) replaces the op
    let new_mm = ie::clone_matmul(rw, op, input1, input2, Some(false), Some(true));
    let out = rw.ctx.op(new_mm).results[0];
    rw.replace_op(op, &[out]);
    Ok(true)
}

/// appendLoc(value.getLoc(), suffix) — the value's loc is its defining
/// op's loc (block args have none on this substrate).
fn value_loc(ctx: &IrContext, v: ValueId, suffix: &str) -> String {
    let base = ctx
        .defining_op(v)
        .and_then(|d| ctx.op(d).loc.clone())
        .unwrap_or_default();
    ie::append_loc_str(&base, suffix)
}

/// appendLoc(anchor->getLoc(), suffix) on the just-created producer of
/// `value` (the builder-created transposes/reshapes of this pass —
/// reshape_matmul_inputs.cpp's builder.create calls all carry the
/// rewritten op's loc base).
fn set_created_loc(rw: &mut PatternRewriter, value: ValueId, anchor: OpId, suffix: &str) {
    let loc = ie::append_loc_str(&rw.ctx.op(anchor).loc.clone().unwrap_or_default(), suffix);
    if let Some(def) = rw.ctx.defining_op(value) {
        rw.ctx.op_mut(def).loc = Some(loc);
    }
}

/// appendLoc(base.getLoc(), suffix) — same, with the loc base taken from
/// the VALUE the new op was built on (reshape_matmul_inputs.cpp:87-88:
/// the reshape_lhs/reshape_rhs locs ride the operand values' locs, not
/// the rewritten op's).
fn set_value_created_loc(rw: &mut PatternRewriter, value: ValueId, base: ValueId, suffix: &str) {
    let loc = value_loc(rw.ctx, base, suffix);
    if let Some(def) = rw.ctx.defining_op(value) {
        rw.ctx.op_mut(def).loc = Some(loc);
    }
}

/// reshape_matmul_inputs.cpp:150-218 `CollapseBatch` — a tb=true MatMul
/// with a unit RHS batch and identity orders becomes
/// Reshape+FullyConnected+Reshape (the [1,1,C]x[K,C] LLM weight form:
/// newLhs [lhsBatch, C], the FC, reshape back to the original output).
fn collapse_batch(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    // :151-153
    if ie::matmul_transpose_a(rw.ctx, op) || !ie::matmul_transpose_b(rw.ctx, op) {
        return Ok(false);
    }
    let od = rw.ctx.op(op);
    let (lhs, rhs, out) = (od.operands[0], od.operands[1], od.results[0]);
    let lhs_shape = rw.ctx.value(lhs).ty.shape.raw().to_vec();
    let rhs_shape = rw.ctx.value(rhs).ty.shape.raw().to_vec();
    let out_shape = rw.ctx.value(out).ty.shape.raw().to_vec();
    // :188-190 — the RHS batch (every dim before the last two) must be 1
    let rhs_batch: i64 = rhs_shape[..rhs_shape.len() - 2].iter().product();
    if rhs_batch != 1 {
        return Ok(false);
    }
    // :191-199 — identity orders on all three
    let identity = |v: ValueId| rw.ctx.value(v).ty.order.is_identity();
    if !identity(lhs) || !identity(rhs) || !identity(out) {
        return Ok(false);
    }
    // :200-202 — newLhsShape = {lhsBatch, lhsShape.back()}
    let lhs_batch: i64 = lhs_shape[..lhs_shape.len() - 1].iter().product();
    let rhs_rank = rhs_shape.len();
    let new_lhs_shape = vec![lhs_batch, *lhs_shape.last().unwrap()];
    let new_rhs_shape = vec![rhs_shape[rhs_rank - 2], rhs_shape[rhs_rank - 1]];
    // :204-213 — createOrFold reshapes + FullyConnectedOp + reshape_out
    let pos = crate::vpux::ir::InsertPos::Before(op);
    let reshape_lhs = ie::create_or_fold_reshape(
        rw.ctx,
        pos,
        &value_loc(rw.ctx, lhs, "reshape_lhs"),
        lhs,
        new_lhs_shape,
    );
    let reshape_rhs = ie::create_or_fold_reshape(
        rw.ctx,
        pos,
        &value_loc(rw.ctx, rhs, "reshape_rhs"),
        rhs,
        new_rhs_shape,
    );
    let fc_out_ty = crate::vpux::dialect::ie::retyped(
        vec![lhs_batch, rhs_shape[rhs_rank - 2]],
        rw.ctx.value(lhs).ty.elem_type,
    );
    let fc = rw.create_before(
        op,
        ie::FULLY_CONNECTED(),
        vec![reshape_lhs, reshape_rhs],
        vec![fc_out_ty],
    );
    rw.ctx.op_mut(fc).loc = Some(rw.ctx.op(op).loc.clone().unwrap_or_default());
    let fc_out = rw.ctx.op(fc).results[0];
    let reshape_out = ie::create_or_fold_reshape(
        rw.ctx,
        pos,
        &value_loc(rw.ctx, out, "reshape_out"),
        fc_out,
        out_shape,
    );
    rw.replace_op(op, &[reshape_out]);
    Ok(true)
}

/// reshape_matmul_inputs.cpp:220-338 `To4D` — flatten a MatMul's batch
/// dims to the 4D [1, batch, rows, cols] form (with the broadcast-expand
/// guard when the two operands' batch dims mismatch).
fn to_4d(rw: &mut PatternRewriter, op: OpId) -> Result<bool, String> {
    let od = rw.ctx.op(op);
    let (lhs, rhs, out) = (od.operands[0], od.operands[1], od.results[0]);
    let lhs_shape = rw.ctx.value(lhs).ty.shape.raw().to_vec();
    let rhs_shape = rw.ctx.value(rhs).ty.shape.raw().to_vec();
    let out_shape = rw.ctx.value(out).ty.shape.raw().to_vec();
    let (lhs_rank, rhs_rank, out_rank) = (lhs_shape.len(), rhs_shape.len(), out_shape.len());
    // :238-240 — already the 4D unit-N form
    if lhs_rank == 4 && rhs_rank == 4 && out_rank == 4 && out_shape[0] == 1 {
        return Ok(false);
    }
    // :241-243
    if lhs_rank < 2 || rhs_rank < 2 {
        return Ok(false);
    }
    // :244-250 — identity orders
    let identity = |v: ValueId| rw.ctx.value(v).ty.order.is_identity();
    if !identity(lhs) || !identity(rhs) || !identity(out) {
        return Ok(false);
    }
    // :262-288 — the broadcast-expand guard: flattening is safe when the
    // per-dim batch sizes match or one side's batch product is 1
    let num_batch_lhs = lhs_rank - 2;
    let num_batch_rhs = rhs_rank - 2;
    let max_batch_dims = num_batch_lhs.max(num_batch_rhs);
    let aligned = |shape: &[i64], num_batch: usize, i: usize| -> i64 {
        if i >= max_batch_dims.saturating_sub(num_batch) {
            shape[i - (max_batch_dims - num_batch)]
        } else {
            1
        }
    };
    let mut need_broadcast = false;
    if num_batch_lhs > 0 && num_batch_rhs > 0 {
        let lhs_batch_product: i64 = lhs_shape[..lhs_rank - 2].iter().product();
        let rhs_batch_product: i64 = rhs_shape[..rhs_rank - 2].iter().product();
        if lhs_batch_product != 1 && rhs_batch_product != 1 {
            for i in 0..max_batch_dims {
                let (l, r) = (
                    aligned(&lhs_shape, num_batch_lhs, i),
                    aligned(&rhs_shape, num_batch_rhs, i),
                );
                if l != r {
                    if l != 1 && r != 1 {
                        return Ok(false); // not broadcastable
                    }
                    need_broadcast = true;
                }
            }
        }
    }
    let pos = crate::vpux::ir::InsertPos::Before(op);
    let (mut lhs_val, mut rhs_val) = (lhs, rhs);
    if need_broadcast {
        // :290-316 — broadcast both operands to the merged batch shape
        let b: Vec<i64> = (0..max_batch_dims)
            .map(|i| {
                aligned(&lhs_shape, num_batch_lhs, i).max(aligned(&rhs_shape, num_batch_rhs, i))
            })
            .collect();
        let mk = |batch: &[i64], rows: i64, cols: i64| -> Vec<i64> {
            let mut s = batch.to_vec();
            s.push(rows);
            s.push(cols);
            s
        };
        let lhs_target = mk(&b, lhs_shape[lhs_rank - 2], lhs_shape[lhs_rank - 1]);
        let rhs_target = mk(&b, rhs_shape[rhs_rank - 2], rhs_shape[rhs_rank - 1]);
        if lhs_shape != lhs_target {
            lhs_val = create_broadcast_value(
                rw,
                op,
                lhs,
                &lhs_target,
                &value_loc(rw.ctx, lhs, "broadcast_lhs"),
            )?;
        }
        if rhs_shape != rhs_target {
            rhs_val = create_broadcast_value(
                rw,
                op,
                rhs,
                &rhs_target,
                &value_loc(rw.ctx, rhs, "broadcast_rhs"),
            )?;
        }
    }
    // :318-338 — the 4D flatten + cloneMatMulOp + reshape_out
    let broad_lhs = rw.ctx.value(lhs_val).ty.shape.raw().to_vec();
    let broad_rhs = rw.ctx.value(rhs_val).ty.shape.raw().to_vec();
    let lhs_batch: i64 = broad_lhs[..broad_lhs.len() - 2].iter().product();
    let rhs_batch: i64 = broad_rhs[..broad_rhs.len() - 2].iter().product();
    let new_lhs_shape = vec![
        1,
        lhs_batch,
        broad_lhs[broad_lhs.len() - 2],
        broad_lhs[broad_lhs.len() - 1],
    ];
    let new_rhs_shape = vec![
        1,
        rhs_batch,
        broad_rhs[broad_rhs.len() - 2],
        broad_rhs[broad_rhs.len() - 1],
    ];
    let reshape_lhs = ie::create_or_fold_reshape(
        rw.ctx,
        pos,
        &value_loc(rw.ctx, lhs, "reshape_lhs"),
        lhs_val,
        new_lhs_shape,
    );
    let reshape_rhs = ie::create_or_fold_reshape(
        rw.ctx,
        pos,
        &value_loc(rw.ctx, rhs, "reshape_rhs"),
        rhs_val,
        new_rhs_shape,
    );
    let new_mm = ie::clone_matmul(rw, op, reshape_lhs, reshape_rhs, None, None);
    let new_out = rw.ctx.op(new_mm).results[0];
    let reshape_out = ie::create_or_fold_reshape(
        rw.ctx,
        pos,
        &value_loc(rw.ctx, out, "reshape_out"),
        new_out,
        out_shape,
    );
    rw.replace_op(op, &[reshape_out]);
    Ok(true)
}

/// IE::createBroadcast (utils/broadcast.cpp) — the NUMPY-mode Broadcast
/// with a shape-value const operand (the To4D broadcast-expand arm).
pub fn create_broadcast_value(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    target: &[i64],
    loc: &str,
) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_ty = crate::vpux::dialect::ie::retyped(target.to_vec(), in_ty.elem_type);
    // the shape const: i64-typed with i32 storage (the substrate's
    // pinned narrow-storage form, cf. decompose_attention's
    // create_i32_shape_const)
    let shape_ty = crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(vec![target.len() as i64]),
        crate::vpux::ir::types::DimsOrder::from_num_dims(1),
        crate::vpux::ir::types::ElemType::I64,
        crate::vpux::ir::types::MemoryKind::DDR,
    );
    let bytes: Vec<u8> = target
        .iter()
        .flat_map(|v| (*v as i32).to_le_bytes())
        .collect();
    let cst = rw.create_before(
        anchor,
        OpName::new("const", "Declare"),
        vec![],
        vec![shape_ty],
    );
    rw.ctx.op_mut(cst).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        cst,
        "content",
        Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
    );
    rw.ctx
        .set_attr(cst, "content_bytes", Attribute::Bytes(bytes.into()));
    let shape_val = rw.ctx.op(cst).results[0];
    let b = rw.create_before(
        anchor,
        OpName::new("IE", "Broadcast"),
        vec![input, shape_val],
        vec![out_ty],
    );
    rw.ctx.op_mut(b).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(b, "mode", Attribute::Opaque("NUMPY".into()));
    Ok(rw.ctx.op(b).results[0])
}

/// reshape_matmul_inputs.cpp:408-443 `ReshapeMatMulInputsPass` —
/// walk(InputsTo2D); the TransposeInputs/CollapseBatch/To4D trio runs
/// only under enableGroupedMatMul (false on NPU40XX DefaultHW); then
/// walk(SoftMaxTo4D).
pub struct ReshapeMatMulInputsPass {
    pub enable_grouped_matmul: bool,
}

impl Pass for ReshapeMatMulInputsPass {
    fn name(&self) -> &'static str {
        "IE.reshape-matmul-inputs"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/reshape_matmul_inputs.cpp:408-443"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // func.walk(InputsTo2D) — pre-order walk applying to each op
            let ops = module.walk_block(body);
            for op in ops {
                if !ie::is(module, op, &ie::MATMUL()) {
                    continue;
                }
                let mut rw = PatternRewriter::new(module);
                inputs_to_2d(&mut rw, op).map_err(|e| PassError {
                    pass: "IE.reshape-matmul-inputs",
                    message: e,
                })?;
            }
            // :436-440 — the enableGroupedMatMul trio. MILE-12: the NPU40XX
            // DefaultHW carries enable-grouped-matmul TRUE (NPU40XX/core/
            // pipelines_options.hpp:34-36 llvm::cl::init(true), copied into
            // IE::TransformOptions by matchAndCopyOptionValuesFrom —
            // passes.hpp:436-439; the .td default false is OVERRIDDEN);
            // dump-proven by probe-ds12-ilp-b: the reference's 198 weight
            // MatMuls ([1,1,1536]x[1536,1536] {transpose_b}) enter the ILP
            // executor as Reshape+FullyConnected+Reshape — CollapseBatch's
            // exact product (:150-218). This is the Slice +1344 row's root
            // cause: with the option false, ours kept them IE.MatMul into
            // batch-op-processing, whose MatMulInputsTo2d unrolled them.
            if self.enable_grouped_matmul {
                let ops = module.walk_block(body);
                for op in ops {
                    if !ie::is(module, op, &ie::MATMUL()) {
                        continue;
                    }
                    let mut rw = PatternRewriter::new(module);
                    rmmi_transpose_inputs(&mut rw, op).map_err(|e| PassError {
                        pass: "IE.reshape-matmul-inputs",
                        message: e,
                    })?;
                }
                let ops = module.walk_block(body);
                for op in ops {
                    if !ie::is(module, op, &ie::MATMUL()) {
                        continue;
                    }
                    let mut rw = PatternRewriter::new(module);
                    collapse_batch(&mut rw, op).map_err(|e| PassError {
                        pass: "IE.reshape-matmul-inputs",
                        message: e,
                    })?;
                }
                let ops = module.walk_block(body);
                for op in ops {
                    if !ie::is(module, op, &ie::MATMUL()) {
                        continue;
                    }
                    let mut rw = PatternRewriter::new(module);
                    to_4d(&mut rw, op).map_err(|e| PassError {
                        pass: "IE.reshape-matmul-inputs",
                        message: e,
                    })?;
                }
            }
            let ops = module.walk_block(body);
            for op in ops {
                if !ie::is(module, op, &ie::SOFTMAX()) {
                    continue;
                }
                let mut rw = PatternRewriter::new(module);
                softmax_to_4d(&mut rw, op).map_err(|e| PassError {
                    pass: "IE.reshape-matmul-inputs",
                    message: e,
                })?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ConvertVariadicSplitToStridedSlicePass —
// convert_variadic_split_to_strided_slice.cpp (117 l)
// ---------------------------------------------------------------------------

/// convert_variadic_split_to_strided_slice.cpp:25-83 — one StridedSlice
/// per split output, masks selecting only the split axis.
struct VariadicSplitRewriter;

impl RewritePattern for VariadicSplitRewriter {
    fn name(&self) -> &'static str {
        "VariadicSplitRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_variadic_split_to_strided_slice.cpp:25-83"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::VARIADIC_SPLIT())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let input = rw.ctx.op(op).operands[0];
        let in_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let rank = in_shape.len();
        // snapshot the split outputs' types (the op is replaced below)
        let result_tys: Vec<crate::vpux::ir::types::NdType> = rw
            .ctx
            .op(op)
            .results
            .iter()
            .map(|&r| rw.ctx.value(r).ty.clone())
            .collect();
        // getInferredAxis / getInferredSplitLengths (VariadicSplitOp .td
        // inferReturnTypes): axis + num_splits attr → equal split lengths
        // (the opset1::Split semantics the corpus' xml "Split" carries —
        // NOTE this pass fires on IE.VariadicSplitOp only, which the
        // corpus does NOT import; kept translated because PostImport
        // pins it and the gate asserts the no-op).
        let axis = rw
            .ctx
            .get_attr(op, "axis")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        // STAGE28-GQA: the negative-axis normalization (VariadicSplitOp's
        // getInferredAxis — the raw-import form carries axis=-1 on the
        // RoPE half-split; a negative axis indexes from the end)
        let axis = if axis < 0 { axis + rank as i64 } else { axis } as usize;
        // getInferredSplitLengths: the explicit split_lengths attr, else
        // equal splits from num_splits (the opset1::Split semantics)
        let mut split_lengths: Vec<i64> = match rw.ctx.get_attr(op, "split_lengths") {
            Some(Attribute::IntArray(v)) => v.clone(),
            _ => {
                let num_splits = rw
                    .ctx
                    .get_attr(op, "num_splits")
                    .and_then(|a| a.as_int())
                    .unwrap_or(1);
                let split_len = in_shape[axis] / num_splits;
                (0..num_splits).map(|_| split_len).collect()
            }
        };
        // variadic_split.cpp:15-26 `inferLastSplitLength` — the -1
        // ("infer the rest") entry resolves against the input's axis
        // size: the -1 rides in the accumulate as -1, +1 corrects.
        // LFM ROUND-16 (the [1,0,1,1] buffer root): the conv
        // ListUnpack's (2048, 2048, -1) over [1,6144,1] — without the
        // inference our third window was [4096, 4095) (the literal -1
        // in ends), the StridedSlice resolve clamped it to size 0, and
        // the ten empty gating-multiply buffers reached
        // FeasibleAllocation's LinearScan as size-0 allocations (the
        // partitioner's size > 0 assert — BT 42's new stop).
        if let Some(neg) = split_lengths.iter().position(|&l| l == -1) {
            let sum: i64 = split_lengths.iter().sum::<i64>() + 1;
            split_lengths[neg] = in_shape[axis] - sum;
        }

        let mut slice_values: Vec<ValueId> = Vec::with_capacity(split_lengths.len());
        let mut split_offset: i64 = 0;
        for (index, &len) in split_lengths.iter().enumerate() {
            let mut begins = vec![0i64; rank];
            let mut ends = in_shape.clone();
            begins[axis] = split_offset;
            ends[axis] = split_offset + len;
            let mut begin_mask = vec![1i64; rank];
            let mut end_mask = vec![1i64; rank];
            begin_mask[axis] = 0;
            end_mask[axis] = 0;
            let strides = vec![1i64; rank];
            // the StridedSlice result type: the split's i-th output type
            let ty = result_tys[index].clone();
            // :49-59 — the insertion point is the output's FIRST USER
            // (TODO #-155244: "We set the insertion point to the user
            // operation to mimic the exact behaviour of the original
            // ngraph pass. This is to circumvent a problem in
            // FeasibleAllocationPass that would generate a different
            // schedule otherwise.") — getFirstUser (analysis.cpp:21-29):
            // the earliest user in block order, the op itself when
            // unused.
            let anchor = {
                let users = rw.ctx.users(result_tys_index_value(rw.ctx, op, index));
                let block = rw.ctx.op(op).block.expect("VariadicSplit has a block");
                let mut first: Option<OpId> = None;
                for &u in &users {
                    let od = rw.ctx.op(u);
                    if od.block == Some(block) {
                        match first {
                            Some(cur) => {
                                let pos_cur =
                                    rw.ctx.block(block).ops.iter().position(|&o| o == cur);
                                let pos_u = rw.ctx.block(block).ops.iter().position(|&o| o == u);
                                if pos_u < pos_cur {
                                    first = Some(u);
                                }
                            }
                            None => first = Some(u),
                        }
                    }
                }
                first.unwrap_or(op)
            };
            let slice = rw.create_before(anchor, ie::STRIDED_SLICE(), vec![input], vec![ty]);
            for (k, v) in [
                ("begins", Attribute::IntArray(begins)),
                ("ends", Attribute::IntArray(ends)),
                ("strides", Attribute::IntArray(strides)),
                ("begin_mask", Attribute::IntArray(begin_mask)),
                ("end_mask", Attribute::IntArray(end_mask)),
                ("new_axis_mask", Attribute::IntArray(vec![])),
                ("shrink_axis_mask", Attribute::IntArray(vec![])),
                ("ellipsis_mask", Attribute::IntArray(vec![])),
            ] {
                rw.ctx.set_attr(slice, k, v);
            }
            slice_values.push(rw.ctx.op(slice).results[0]);
            split_offset += len;
        }
        rw.replace_op(op, &slice_values);
        Ok(true)
    }
}

/// The i-th result Value of the VariadicSplit (the op is still live at
/// the anchor resolution — replace_op runs after the loop).
fn result_tys_index_value(ctx: &IrContext, op: OpId, index: usize) -> ValueId {
    ctx.op(op).results[index]
}

/// convert_variadic_split_to_strided_slice.cpp:96-107 — a partial
/// conversion making VariadicSplit illegal. (Not fired by the corpus.)
pub struct ConvertVariadicSplitToStridedSlicePass;

impl Pass for ConvertVariadicSplitToStridedSlicePass {
    fn name(&self) -> &'static str {
        "IE.convert-variadic-split-to-strided-slice"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_variadic_split_to_strided_slice.cpp:85-107"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(VariadicSplitRewriter));
            drivers::collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.convert-variadic-split-to-strided-slice",
                message: e,
            })?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ConvertMatMulToConvPass — convert_matmul_to_conv_and_permutecast.cpp (185 l)
// ---------------------------------------------------------------------------

/// convert_matmul_to_conv_and_permutecast.cpp:26-31 `shouldConvertMatMulOp`
/// — input1 rank 3 or (rank 4 with dim0==1), input2 rank 2.
fn should_convert_matmul(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    if od.operands.len() != 2 || od.results.is_empty() {
        return false;
    }
    let s1 = ctx.value(od.operands[0]).ty.shape.raw();
    let s2 = ctx.value(od.operands[1]).ty.shape.raw();
    (s1.len() == 3 || (s1.len() == 4 && s1[0] == 1)) && s2.len() == 2
}

struct MatMulToConvConverter;

impl RewritePattern for MatMulToConvConverter {
    fn name(&self) -> &'static str {
        "ConvertMatMulToConvPass::MatMulOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_matmul_to_conv_and_permutecast.cpp:54-162"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if !should_convert_matmul(rw.ctx, op) {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        let (mut input1, mut input2) = (od.operands[0], od.operands[1]);
        let out_shape: Vec<i64> = rw.ctx.value(od.results[0]).ty.shape.raw().to_vec();
        // convert_matmul_to_conv_and_permutecast.cpp:100-114 — normalize
        // the transpose flags into materialized IE.Transpose ops.
        if ie::matmul_transpose_a(rw.ctx, op) {
            input1 = ie::create_transpose(rw, op, input1, vec![0, 2, 1]);
        }
        if !ie::matmul_transpose_b(rw.ctx, op) {
            input2 = ie::create_transpose(rw, op, input2, vec![1, 0]);
        }
        // :116-122 — weights reshaped to 4D (append two 1s)
        let mut w_shape = rw.ctx.value(input2).ty.shape.raw().to_vec();
        w_shape.push(1);
        w_shape.push(1);
        let weight = ie::create_reshape(rw, op, input2, w_shape);
        // :124-132 — input reshaped to 4D (prepend 1 when rank 3)
        let mut in_shape = rw.ctx.value(input1).ty.shape.raw().to_vec();
        if in_shape.len() == 3 {
            in_shape.insert(0, 1);
        }
        let conv_input = ie::create_reshape(rw, op, input1, in_shape);
        // :134-136 — PermuteCast to NHWC (dst) with NCHW mem_perm.
        // PermuteCastOp::create's INFERRED result type: the order is the
        // dst_order (the cloned-input form left the type at the
        // rank-canonical order — the order never entered the chain and
        // the late reorder band had to bolt PCs on; the rotary/lm_head
        // order-tail of the mile-18 exit census).
        let pc_in = {
            let mut ty = rw.ctx.value(conv_input).ty.clone();
            ty.order = DimsOrder::NHWC;
            let o = rw.create_before(op, ie::PERMUTE_CAST(), vec![conv_input], vec![ty]);
            rw.ctx
                .set_attr(o, "dst_order", Attribute::Opaque("NHWC".into()));
            rw.ctx
                .set_attr(o, "mem_perm", Attribute::Opaque("NCHW".into()));
            rw.ctx.op(o).results[0]
        };
        // :140-146 — the Convolution itself (strides 1, pads 0, dilations
        // 1); ConvolutionOp::create infers the output order from the
        // input (NHWC) and the C++ then runs changeDimsOrder(convOp,
        // NHWC) explicitly
        let conv_out = {
            // NHWC conv: [N, H, W, C_in] x [O, H, W, C_in] -> [N, H, W, O]
            let a_shape = rw.ctx.value(pc_in).ty.shape.raw().to_vec();
            let w_sh = rw.ctx.value(weight).ty.shape.raw().to_vec();
            let out_shape = vec![a_shape[0], a_shape[1], a_shape[2], w_sh[0]];
            let elem = rw.ctx.value(pc_in).ty.elem_type;
            let ty = NdType::new(
                Shape(out_shape),
                DimsOrder::NHWC,
                elem,
                rw.ctx.value(pc_in).ty.mem_kind,
            );
            let o = rw.create_before(op, ie::CONVOLUTION(), vec![pc_in, weight], vec![ty]);
            for (k, v) in [
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("pads_begin", Attribute::IntArray(vec![0, 0])),
                ("pads_end", Attribute::IntArray(vec![0, 0])),
                ("dilations", Attribute::IntArray(vec![1, 1])),
            ] {
                rw.ctx.set_attr(o, k, v);
            }
            rw.ctx.op(o).results[0]
        };
        // :150-152 — output PermuteCast back to NCHW (the inferred
        // result order is the dst_order — NCHW)
        let pc_out = {
            let mut ty = rw.ctx.value(conv_out).ty.clone();
            ty.order = DimsOrder::NCHW;
            let o = rw.create_before(op, ie::PERMUTE_CAST(), vec![conv_out], vec![ty]);
            rw.ctx
                .set_attr(o, "dst_order", Attribute::Opaque("NCHW".into()));
            rw.ctx
                .set_attr(o, "mem_perm", Attribute::Opaque("NCHW".into()));
            rw.ctx.op(o).results[0]
        };
        // :154-158 — output reshape to the original MatMul shape
        let reshape_out = ie::create_reshape(rw, op, pc_out, out_shape);
        rw.replace_op(op, &[reshape_out]);
        Ok(true)
    }
}

/// convert_matmul_to_conv_and_permutecast.cpp:168-175 —
/// walkAndApplyPatterns over the func.
pub struct ConvertMatMulToConvPass;

impl Pass for ConvertMatMulToConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-matmul-to-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_matmul_to_conv_and_permutecast.cpp:168-175"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(MatMulToConvConverter));
            drivers::walk_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: "IE.convert-matmul-to-conv",
                message: e,
            })?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// CsePass — mlir::createCSEPass as invoked by the reference pipeline
// ---------------------------------------------------------------------------

pub struct CsePass;

impl Pass for CsePass {
    fn name(&self) -> &'static str {
        "mlir.cse"
    }
    fn reference(&self) -> &'static str {
        "llvm mlir/lib/Transforms/CSE.cpp (pipeline member: IE/transforms/pipelines.cpp:26,153,...)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            drivers::run_cse(module, body);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The NPU40XX DefaultHW IE pipeline, PINNED ORDER
// (NPU40XX/dialect/IE/transforms/pipelines.cpp:174-289 + the sub-builders
// it calls, IE/transforms/pipelines.cpp). Translated passes are real;
// everything else is an UntranslatedPass that fails loudly when run.
// ---------------------------------------------------------------------------

/// One pipeline entry: either a translated pass or the recorded gap.
pub enum IEPipelineEntry {
    Pass(Box<dyn Pass>),
    Gap(UntranslatedPass),
}

impl IEPipelineEntry {
    pub fn name(&self) -> &'static str {
        match self {
            IEPipelineEntry::Pass(p) => p.name(),
            IEPipelineEntry::Gap(g) => g.id,
        }
    }
}

fn gap(id: &'static str, citation: &'static str) -> IEPipelineEntry {
    IEPipelineEntry::Gap(UntranslatedPass {
        id,
        citation,
        wave: 4,
    })
}

fn pass(p: impl Pass + 'static) -> IEPipelineEntry {
    IEPipelineEntry::Pass(Box::new(p))
}

/// The pinned pass sequence of `IE::arch40xx::buildDefaultHWPipeline`
/// (NPU40XX/dialect/IE/transforms/pipelines.cpp:174-289), flattened
/// through the sub-pipeline builders in IE/transforms/pipelines.cpp.
/// THE ORDER IS THE CONTRACT (no-pass-reordering rule).
pub fn build_ie_pipeline_40xx(options: &IEPipelineOptions) -> Vec<IEPipelineEntry> {
    let mut v: Vec<IEPipelineEntry> = Vec::new();
    // NPU40XX/dialect/IE/transforms/pipelines.cpp:191-198 — CMX reserve
    // (VPU-dialect passes living inside the IE pipeline; wave 5)
    v.push(gap(
        "VPU.cmx-stack-frames-reserve-mem",
        "dialect/VPU/transforms/passes/cmx_stack_frames_reserve_mem.cpp",
    ));
    v.push(gap(
        "VPU.cmx-metadata-reserve-mem",
        "dialect/VPU/transforms/passes/cmx_metadata_reserve_mem.cpp",
    ));
    v.push(gap(
        "VPU.reserve-profiling-mem",
        "dialect/VPU/transforms/passes/reserve_profiling_mem.cpp",
    ));
    v.push(gap(
        "VPU.sw-kernel-instruction-prefetch-reserve-mem-for-dummy-kernels",
        "dialect/VPU/transforms/passes/sw_kernel_instruction_prefetch_reserve_mem.cpp",
    ));
    // :200 — location verifier start (no IR change)
    v.push(gap(
        "locverif.start-location-verifier",
        "locverif/passes.cpp (verification only, no IR change)",
    ));
    // :202 — outlining (functionOutlining unset in the default config →
    // buildOutliningPipeline adds nothing; pipelines.cpp:270-282)
    // :205-206 — PostImport + canonicalizer
    v.push(gap(
        "IE.input-quantization-restoration",
        "dialect/IE/transforms/passes/input_quantization_restoration.cpp",
    ));
    v.push(gap(
        "IE.propagate-and-clean-up-fq",
        "dialect/IE/transforms/passes/propagate_and_clean_up_fq.cpp",
    ));
    v.push(pass(ConvertVariadicSplitToStridedSlicePass)); // PostImport:3 (corpus no-op — but its runLocalDCE erases dead consts, walk_utils.cpp:65-68)
                                                          // member 17 (the trace's pinned order) — the PostImport canonicalizer.
                                                          // LOAD-BEARING since the dump-derived round 2: this site's MatMul
                                                          // canonicalization (TransposeInputs + UseFullyConnected,
                                                          // matmul.cpp:282-287) creates the IE.FullyConnected forms the
                                                          // reference's member-105 dump carries (mnist's FC + 13 of zdec2's
                                                          // 17; the qk/pv remainder flatten at BatchOpProcessing and convert
                                                          // at the member-81 site below).
    v.push(pass(CanonicalizerPass));
    // :208 — dump statistics (logging, no IR change)
    v.push(gap(
        "IE.dump-statistics-of-ie-ops",
        "dialect/IE/transforms/passes/dump_statistics_of_ie_ops.cpp (logging only)",
    ));
    // :210-212 — ReduceNumTilesForSmallModels
    v.push(gap("IE.reduce-num-tiles-for-small-models", "dialect/IE/transforms/passes/reduce_num_tiles_for_small_models.cpp (needs config::ResourcesOp — wave-5 init)"));
    // :219-224 — the arch37xx InitialLowPrecisionTransformations pipeline
    // (NPU37XX/dialect/IE/transforms/pipelines.cpp:19-41), MILE-12: the
    // walk previously ran ONLY the executor (member 11's single row);
    // the pipeline's OTHER members are now pinned in order. THE LEAD
    // MEMBER is RMMI with enableGroupedMatMul=true — its CollapseBatch
    // walker converts the 198 [1,1,C]x[K,C] weight matmuls to
    // Reshape+FullyConnected+Reshape BEFORE the executor (dump-proven,
    // probe-ds12-ilp-b), which keeps them out of batch-op-processing's
    // MatMul unroll (the Slice +1344 row's owner).
    v.push(pass(ReshapeMatMulInputsPass {
        enable_grouped_matmul: options.enable_grouped_matmul,
    }));
    v.push(gap(
        "IE.convert-scalar-to-tensor",
        "dialect/IE/transforms/passes/convert_scalar_to_tensor.cpp (ILP:3)",
    ));
    v.push(gap(
        "IE.qdq-optimization-aggressive",
        "dialect/IE/transforms/passes/qdq_optimization_aggressive.cpp (ILP:4)",
    ));
    v.push(gap(
        "IE.consolidate-nf4-weights-pattern",
        "dialect/IE/transforms/passes/consolidate_nf4_weights_pattern.cpp (ILP:5)",
    ));
    // :219-224
    // :219-224 — MILE-5 DSIE (A, THE ROOT OWNER): TRANSLATED — the
    // rewriter executor whose arch37xx strategy registers the three
    // low-precision sets; weights-dequantize-to-dynamic-dequantize
    // (set 2, 1:1 over the shared WeightsDequantizeStructureInfo
    // matcher) builds the IE.DynamicDequantize{weights_import_dyn_dequant}
    // form from the canonical's Convert+Subtract+Multiply chains — the
    // form unroll-group-quantize (B) and unroll-fully-connected (C,
    // mile-4) consume. Sets 1/3 (decompose-multi-zp,
    // consolidate-weights-dequantization) run as translated no-fire
    // gates + loud recorded gaps. Member-13 evidence: −198 Multiply,
    // −2 Subtract, +198 DynamicDequantize (the reference's own
    // probe-ilp{,-after} dumps).
    v.push(pass(
        crate::vpux::passes::initial_low_precision_transformations::InitialLowPrecisionTransformationsPipelineRewriterExecutorPass,
    ));
    // ILP:7-12 — the executor's tail members (arch37xx
    // buildInitialLowPrecisionTransformationsPipeline :30-40)
    for (id, cite) in [
        (
            "IE.fuse-input-scale-shift",
            "dialect/IE/transforms/passes/fuse_input_scale_shift.cpp",
        ),
        (
            "IE.convert-minmax-to-clamp",
            "dialect/IE/transforms/passes/convert_minmax_to_clamp.cpp",
        ),
        (
            "IE.fold-activation-before-fq",
            "dialect/IE/transforms/passes/fold_activation_before_fq.cpp",
        ),
        (
            "IE.adjust-fakeqdq-params",
            "dialect/IE/transforms/passes/adjust_fakeqdq_params.cpp",
        ),
        (
            "IE.fuse-quantization-multiply",
            "dialect/IE/transforms/passes/fuse_quantization_multiply.cpp",
        ),
        (
            "IE.handle-u16-fakequantize",
            "dialect/IE/transforms/passes/handle_u16_fake_quantize.cpp",
        ),
    ] {
        v.push(gap(id, cite));
    }
    v.push(pass(ConvertGQAToAttentionDMAPass)); // :223 — FIRES on gqa-rot
    v.push(gap(
        "IE.optimize-quantization-for-attention",
        "dialect/IE/transforms/passes/optimize_quantization_for_attention.cpp",
    ));
    v.push(gap(
        "IE.convert-sdpa-to-flash-sdpa",
        "dialect/IE/transforms/passes/convert_sdpa_to_flash_sdpa.cpp",
    ));
    // MILE-13: TRANSLATED (the StridedSlice +56 row owner — the
    // attr-form StridedSlices resolve to IE.Slice at the four pinned
    // sites; see resolve_strided_slice.rs)
    v.push(pass(
        crate::vpux::passes::resolve_strided_slice::ResolveStridedSlicePass,
    ));
    // STAGE28-GQA: translated (the SDPA arm — createAttentionFromSDPA,
    // the member-43 owner of gqa-rot's IE.SDPA). The MatMul-pattern
    // fusions and the AttentionDMA conversions remain corpus no-ops
    // (loud on reach inside the pass).
    v.push(pass(crate::vpux::passes::fuse_attention::FuseAttentionPass));
    v.push(gap(
        "IE.fuse-sdpa",
        "dialect/IE/transforms/passes/fuse_sdpa.cpp",
    ));
    // NPU40XX AttentionProcessing :158 — the canonicalizer inside the
    // enableConvertToAttention block (MILE-12: the walk had been MISSING
    // this member and the :161 one below — the reference converts the
    // 198 import MatMuls to FullyConnected HERE (TransposeInputs +
    // UseFullyConnected), so its batch-op executor never sees them as
    // MatMul and never unrolls them = the Slice +1344 row's root cause)
    v.push(pass(CanonicalizerPass));
    v.push(gap(
        "IE.adjust-qkv-transpose-for-unroll-sdpa",
        "dialect/IE/transforms/passes/adjust_qkv_transpose_for_unroll_sdpa.cpp",
    ));
    // NPU40XX AttentionProcessing :161 — the canonicalizer inside the
    // enableDecomposeAttention block
    v.push(pass(CanonicalizerPass));
    // STAGE28-GQA: translated (the corpus arm — replaceMaskFp16MinWithInf
    // + the QK/scale/mask/SoftMax/SV chain). The GQA/MQA input prep, the
    // sink/bias arms, and the i8 mask build are loud on reach.
    v.push(pass(
        crate::vpux::passes::decompose_attention::DecomposeAttentionPass,
    ));
    // AttentionProcessing:8 — ReshapeMatMulInputs
    v.push(pass(ReshapeMatMulInputsPass {
        enable_grouped_matmul: options.enable_grouped_matmul,
    }));
    // buildInitialTransformationsPipeline (IE/transforms/pipelines.cpp:147-195)
    v.push(gap(
        "IE.fuse-dynamic-quantize",
        "dialect/IE/transforms/passes/fuse_dynamic_quantize.cpp",
    ));
    // :152 — MILE-3 DSIE2: TRANSLATED (the classic ReduceMean quartet
    // arm; the ReduceSum/Transpose/Select-eps arms are loud on reach).
    // FIRES 57x on the LLM graph (the IE-exit census's IE.RMS 57).
    v.push(pass(crate::vpux::passes::fuse_rms_norm::FuseRMSNormPass));
    // MILE-13: TRANSLATED (resolve-strided-slice, site 2)
    v.push(pass(
        crate::vpux::passes::resolve_strided_slice::ResolveStridedSlicePass,
    ));
    for (id, cite) in [
        (
            "IE.optimize-parallel-layers",
            "dialect/IE/transforms/passes/optimize_parallel_layers.cpp",
        ),
        (
            "IE.decompose-istft",
            "dialect/IE/transforms/passes/decompose_istft.cpp",
        ),
        (
            "IE.decompose-lstm-sequence",
            "dialect/IE/transforms/passes/decompose_lstm_sequence.cpp",
        ),
        (
            "IE.decompose-lstm-cell",
            "dialect/IE/transforms/passes/decompose_lstm_cell.cpp",
        ),
        (
            "IE.decompose-gru-cell",
            "dialect/IE/transforms/passes/decompose_gru_cell.cpp",
        ),
        (
            "IE.decompose-l2-ops",
            "dialect/IE/transforms/passes/decompose_l2_ops.cpp",
        ),
        (
            "IE.decompose-softplus",
            "dialect/IE/transforms/passes/decompose_softplus.cpp",
        ),
    ] {
        v.push(gap(id, cite));
    }
    // STAGE28-GQA: translated (the pairwise Concat pattern — the RoPE
    // eltwise chains re-fuse to IE.RoPE{PAIRWISE}, the golden's
    // builtin_RoPE task). The Add-pattern (SPLIT_HALF) and the
    // interleaved/slice-merge arms are loud on reach.
    v.push(pass(crate::vpux::passes::fuse_rope::FuseRoPEPass));
    v.push(pass(ReshapeMatMulInputsPass {
        enable_grouped_matmul: options.enable_grouped_matmul,
    })); // InitialTransformations:16 (same pass, second pinned site)
    v.push(pass(SwishFusionPass)); // InitialTransformations:17 — FIRES on zdec2
    for (id, cite) in [
        (
            "IE.fuse-color-conversion",
            "dialect/IE/transforms/passes/fuse_color_conversion.cpp",
        ),
        (
            "IE.eltwise-fake-quantize-fusion",
            "dialect/IE/transforms/passes/eltwise_fake_quant_fusion.cpp",
        ),
        (
            "IE.chunk-gated-delta-rule-loop",
            "dialect/IE/transforms/passes/chunk_gated_delta_rule_loop.cpp",
        ),
        (
            "IE.unroll-tensor-iterator",
            "dialect/IE/transforms/passes/unroll_tensor_iterator.cpp",
        ),
        (
            "IE.normalize-l2-fusion",
            "dialect/IE/transforms/passes/normalize_L2_fusion.cpp",
        ),
        (
            "IE.mvn-fusion",
            "dialect/IE/transforms/passes/mvn_fusion.cpp",
        ),
        (
            "IE.fuse-onehot-select",
            "dialect/IE/transforms/passes/fuse_onehot_select.cpp",
        ),
        (
            "IE.fuse-ops-to-matmul",
            "dialect/IE/transforms/passes/fuse_ops_to_matmul.cpp",
        ),
        (
            "IE.decompose-stft",
            "dialect/IE/transforms/passes/decompose_stft.cpp",
        ),
        (
            "IE.move-multiply-divide-post-op",
            "dialect/IE/transforms/passes/move_multiply_divide_post_op.cpp",
        ),
        (
            "IE.fuse-normalize-l2-to-rms",
            "dialect/IE/transforms/passes/fuse_normalize_l2_to_rms.cpp",
        ),
        (
            "IE.unroll-sdpa-pattern",
            "dialect/IE/transforms/passes/unroll_sdpa_pattern.cpp",
        ),
    ] {
        v.push(gap(id, cite));
    }
    // member 46 — ShrinkMatmulGroups (InitialTransformations
    // pipelines.cpp:186): the GQA matmul group shrink. THE MILE-12
    // headline: the reference's 56 exit IE.MatMul
    // (`tensor<1x2x6x128xf16> {transpose_b}`) are this pass's product —
    // DecomposeAttention's [1,12,...] broadcast forms (identical in
    // ours, probe-ds12-da-after) shrink to the [1,2,6,...] 2-group form
    // reading the raw (un-broadcast) K/V, which UseFullyConnected's
    // rank-2 gate then declines (they stay MatMul at the exit; ours
    // were 2D-ified and FC->Conv'd = the Conv +644 row).
    v.push(pass(
        crate::vpux::passes::shrink_matmul_groups::ShrinkMatmulGroupsPass,
    ));
    // batch-op-processing (InitialTransformations:187) — the rewriter
    // executor carrying MatMulInputsTo2d (+ the SDPA/batch-concat sets'
    // matcher gates). FIRES on zdec2's qk/pv matmuls.
    v.push(pass(
        crate::vpux::passes::batch_op_processing::BatchOpProcessingPipelineExecutorPass {
            enable_grouped_matmul: options.enable_grouped_matmul,
        },
    ));
    // member 81 — the canonicalizer right after the rewriter executor:
    // the flattened qk/pv MatMuls (MatMulInputsTo2d's 2D clones) hit the
    // MatMul canonicalization here and become IE.FullyConnected (the
    // reference's member-105 zdec2 form: ALL 17 as FC).
    v.push(pass(CanonicalizerPass));
    // members 82-87 (buildAdjustPrecisionPipeline's tail, the trace's
    // pinned order): corpus no-ops recorded as gaps; the member-85
    // canonicalizer runs between them.
    for (id, cite) in [
        ("IE.convert-mvn6-to-mvn1", "dialect/IE/transforms/passes/convert_MVN6_to_MVN1.cpp (:82; no MVN6 in the corpus)"),
        ("IE.convert-sub-gru-sequence-to-conv", "dialect/IE/transforms/passes/convert_sub_gru_sequence_to_conv.cpp (:83; no GRU in the corpus)"),
        ("IE.legalize-conv-backprop-data", "dialect/IE/transforms/passes/legalize_convbackpropdata.cpp (:84; no ConvBackpropData in the corpus)"),
    ] {
        v.push(gap(id, cite));
    }
    v.push(pass(CanonicalizerPass)); // :85
    v.push(gap(
        "IE.dilated-conv-convert",
        "dialect/IE/transforms/passes/dilated_conv_convert.cpp (:86; the corpus convs are undilated)",
    ));
    v.push(gap(
        "IE.convert-select-to-eltwise",
        "dialect/IE/transforms/passes/convert_select_to_eltwise.cpp (:87; no Select in the corpus)",
    ));
    // :226-231 — AdjustPrecision + ConvertAssignReadValue
    // (convert-precision-to-fp FIRES on mnist-12: f32→f16)
    v.push(pass(ConvertPrecisionToFPPass::default()));
    // stage38-regdebt FLIP: IE.convert-precision-to-i32 — TRANSLATED
    // (registry debt; runs in the gqa corpus chain, member 78)
    v.push(pass(
        crate::vpux::passes::convert_precision_to_i32::ConvertPrecisionToI32Pass,
    ));
    // MNIST2 RECONCILE: member 90 — the net-user-type boundary
    // restoration (TRANSLATED, stage28-mnist2: the mnist
    // input/output IE.Convert pair — the ConvertDMA head + the SHAVE
    // builtin_Convert sink; a dump-proven no-op on the f16/si32 corpus)
    v.push(pass(
        crate::vpux::passes::use_user_precision::UseUserPrecisionPass,
    ));
    v.push(gap(
        "IE.adjust-software-ops-precision",
        "dialect/IE/transforms/passes/adjust_software_ops_precision.cpp",
    ));
    v.push(gap(
        "IE.adjust-nce-ops-with-i32-inputs",
        "dialect/IE/transforms/passes/adjust_nce_ops_with_i32_inputs.cpp",
    ));
    v.push(gap(
        "IE.legalize-epsilon-usage",
        "dialect/IE/transforms/passes/legalize_epsilon_usage.cpp",
    ));
    // member 94 — the pre-OperationConversion canonicalizer
    v.push(pass(CanonicalizerPass));
    v.push(gap(
        "IE.convert-assign-read-value-to-returns-and-inputs",
        "dialect/IE/transforms/passes/convert_assign_and_read_value.cpp",
    ));
    // buildOperationConversionPipeline (IE/transforms/pipelines.cpp:420-460)
    v.push(pass(CsePass)); // :424
                           // MILE-5 DSIE (B'): TRANSLATED — the parallel-FC merge (the
                           // dump-pinned B-prime owner, probe-ugq.ir): q+k+v and gate+up FCs
                           // sharing one input merge into single DynDeq(#const.Concat axis 0)
                           // -> AffineReshape -> FC -> per-FC Slices chains — the 84 DynDeq+FC
                           // removals that make this member the reference's 114/114 and make
                           // B unroll 112 chains (2970 per-group DynDeq at the unroll-fc
                           // boundary). The DynDQ-Reshape order is the translated arm; the
                           // Transpose orders + the direct-const fast path are loud gaps.
                           // ORDER (the reference's own pass profile, refpipeline-mnist.txt
                           // :97-98, and the TODO #E-225955 comment at pipelines.cpp:428-435):
                           // the merge runs BEFORE ConvertDQRawDataTypeToQuantized — the
                           // QuantizeCast would otherwise sit between the DynDeq chains and
                           // the FCs this pass matches.
    v.push(pass(
        crate::vpux::passes::merge_parallel_fully_connected::MergeParallelFullyConnectedPass,
    ));
    // MILE-7 DSIE (G): TRANSLATED — the identity quant.uniform
    // QuantizeCast on every surviving DynDeq's raw input
    // (buildOperationConversionPipeline pipelines.cpp:436; the
    // quantized-ElemType substrate in ir/types.rs).
    v.push(pass(
        crate::vpux::passes::convert_dq_raw_data_type_to_quantized::ConvertDQRawDataTypeToQuantizedPass,
    ));
    // pipelines.cpp:439-441 — convertDynamicDequantize (on in the
    // reference's default config, its own pass profile :101): the G
    // chain member after the unrolls. Recorded gap.
    v.push(gap(
        "IE.convert-dynamic-dequantize-to-dequantize",
        "dialect/IE/transforms/passes/convert_dynamic_dequantize_to_dequantize.cpp (the G chain: DynDeq -> Dequantize after the unrolls)",
    ));
    // MILE-5 DSIE (B): TRANSLATED — the per-group DynDeq split
    // (UnrollDynamicDequantize, the [OC,G,Gs] weights-import DynDeq ->
    // G per-group [OC,1,Gs] DynDeqs + Concat on the group axis — the
    // isReshapeOnly rhs form unroll-fully-connected matches). The
    // FakeQuantize arm is translated against the shared base (no FQ in
    // any pinned corpus graph). 112 chains fire on the LLM graph (84x12
    // + 28x70 = 2968 per-group DynDeqs); the two 2-D chains (lm_head,
    // embed_tokens) decline at the single-axis gate.
    v.push(pass(
        crate::vpux::passes::unroll_group_quantize::UnrollGroupQuantizePass,
    ));
    // THE ov_ext int4 K-SPLIT DECOMPRESSION BUILDER (stage41-ds4 mile-4):
    // the GPTQ unroll — every group-quantized FullyConnected becomes the
    // per-quant-group slice-FC + Concat + ReduceSum chain (the exit
    // dump's Conv x12-per-projection population, its AvgPool-sum form,
    // and the K/128 slices; see docs/vpux-dsgolden.md (j.9)). LOUD
    // NO-FIRE until the upstream gaps land: the rhs Concat(DynDeq)
    // pattern is built by IE.arch37xx.initial-low-precision-transformations
    // (weights-dequantize-to-dynamic-dequantize) + IE.unroll-group-quantize.
    v.push(pass(
        crate::vpux::passes::unroll_fully_connected::UnrollFullyConnectedPass,
    ));
    {
        let (id, cite) = (
            "IE.move-multiply-divide-post-op",
            "dialect/IE/transforms/passes/move_multiply_divide_post_op.cpp",
        );
        v.push(gap(id, cite));
    }
    v.push(pass(
        crate::vpux::passes::swap_operations_with_gather_and_slice::SwapOperationsWithGatherAndSlicePass,
    )); // OperationConversion:21 — MILE-51 DSIE: TRANSLATED
        // (MoveConvertBeforeGather — the attention-mask chain's f16->i8
        // bridge sinks below the Gather at Reshape_12.pre_gather, the
        // reference's own pre-[93] mask-chain form; MoveConvertAfterGather
        // translated alongside; the Slice-rooted hoists are recorded
        // no-fires on every gated graph — the pass's module doc)
    v.push(gap(
        "IE.merge-fully-connected",
        "dialect/IE/transforms/passes/merge_fully_connected.cpp",
    ));
    v.push(pass(ConvertMatMulToConvPass)); // OperationConversion:20 — corpus no-op (matcher)
                                           // OperationConversion:21-23 (pipelines.cpp:447-448) — ConvertFCToConv,
                                           // gated by enableConvertFCToConv (passes.td:1337-1339, default TRUE).
                                           // THE FC ROUTE: converts every IE.FullyConnected (the MatMul
                                           // canonicalization's UseFullyConnected product) into a 1x1
                                           // Convolution — the reference dump's 17-Convolutions zdec2 form.
    if options.enable_convert_fc_to_conv {
        v.push(pass(
            crate::vpux::passes::convert_fc_to_conv::ConvertFCToConvPass,
        ));
    }
    for (id, cite) in [
        (
            "IE.decompose-concat-matmul",
            "dialect/IE/transforms/passes/decompose_concat_matmul.cpp",
        ),
        (
            "IE.convert-extract-image-patches",
            "dialect/IE/transforms/passes/convert_extract_image_patches.cpp",
        ),
        (
            "IE.swap-eltwise-and-reduce",
            "dialect/IE/transforms/passes/swap_eltwise_and_reduce.cpp",
        ),
        (
            "IE.convert-reduce-sum-to-conv",
            "dialect/IE/transforms/passes/convert_reduce_sum_to_conv.cpp",
        ),
        (
            "IE.unroll-reduce-min-all-axes",
            "dialect/IE/transforms/passes/unroll_reducemin_all_axes.cpp",
        ),
        (
            "IE.convert-power-to-mult",
            "dialect/IE/transforms/passes/convert_power_to_mult.cpp",
        ),
        (
            "IE.convert-gather",
            "dialect/IE/transforms/passes/convert_gather.cpp",
        ),
    ] {
        v.push(gap(id, cite));
    }
    // MILE-5 DSIE (E): TRANSLATED — the ReduceSum arm (the
    // decompression ReduceSum -> the AvgPool [G,1] SUM + the
    // reduction-count Multiply that later folds into static_scale).
    // The avoidExpandCase C-axis form is the pinned fire (112 chains);
    // the ReduceMean/Max/Min arms are translated gates + loud gaps.
    v.push(pass(
        crate::vpux::passes::convert_reduce_to_pooling::ConvertReduceToPoolingPass,
    ));
    // The remaining pinned stages (AdjustShape, SplitLargeOps, the
    // ConvertToEfficientOps members around convert-shape-to-4d,
    // AdjustForVPU, HandleHyperParameters, ConvertToConvolution,
    // ReorderFakeQuantize, ScaleShift, LowPrecision, the late
    // convert-shape-to-4d, SwapViewOpAndClamp, OptimizeActivations,
    // SplitAndMap, BatchTransformation, AdjustLayout,
    // OptimizeMemPermute..., OptimizeSlice, DimensionAlignment,
    // FinalTransformation, Shave apply) are recorded
    // gaps — the FULL flattened list with per-corpus fire analysis lives in
    // docs/vpux-wave4-ie-inventory.md (the pinned order there is normative).
    // K AdjustShape (pipelines.cpp:201-207)
    v.push(pass(ConvertNceOpsTo4DPass)); // :234 — corpus no-op (PROVEN: convs 4D, pools are MaxPool8)
    for (id, cite) in [
        (
            "IE.reshape-max-pool",
            "dialect/IE/transforms/passes/reshape_max_pool.cpp",
        ),
        (
            "IE.adjust-maxpool-input-shape",
            "dialect/IE/transforms/passes/adjust_maxpool_input_shape.cpp",
        ),
    ] {
        v.push(gap(id, cite));
    }
    // QWEN ROUND-2: TRANSLATED (adapt-shapes-for-scale-shift) — the
    // model-root attention-mask Add's W-broadcast transpose chain
    // (probe q2-asfss-after: +2 IE.Transpose, +1 const.Declare), the
    // prerequisite for member 118's ScaleShift and member 141's DW
    // GroupConvolution (the round-1 ledger's GroupConvolution −1 row)
    v.push(pass(
        crate::vpux::passes::adapt_shapes_for_scale_shift::AdaptShapesForScaleShiftPass,
    ));
    // MILE-13: TRANSLATED (resolve-strided-slice, site 3)
    v.push(pass(
        crate::vpux::passes::resolve_strided_slice::ResolveStridedSlicePass,
    ));
    // L SplitLargeOps (pipelines.cpp:462-468) — the five members in
    // their pinned order
    v.push(gap(
        "IE.unroll-conv3d-to-conv2d",
        "dialect/IE/transforms/passes/unroll_conv3d_to_conv2d.cpp (:463; no Conv3D on the corpus)",
    ));
    v.push(gap(
        "IE.split-interpolate-axes",
        "dialect/IE/transforms/passes/split_interpolate_axes.cpp (:464; no Interpolate on the corpus)",
    ));
    v.push(gap(
        "IE.handle-exclude-pad-for-avgpool",
        "dialect/IE/transforms/passes/handle_exclude_pad_for_avg_pool.cpp (:465; the corpus AvgPools carry no pads)",
    ));
    // MILE-6 DSIE (F): TRANSLATED — the GeneralPoolingBase split (the
    // two-pool cascades the decompression AvgPools [G,1] become:
    // [6,1]-strides-6 + [2,1] for G=12, [7,1] + [10,1] for G=70), the
    // static_scale contract (removeStaticScale/updateStaticScale — only
    // the LAST pool of a cascade keeps it), the padding forms (AvgPool ->
    // GroupConv, MaxPool -> Slice+Concat), OverlappedMaxPool, and
    // SliceLargeKernelAvgPool; the conv-side rewriters are loud recorded
    // gaps (no corpus conv carries a kernel > 11).
    v.push(pass(
        crate::vpux::passes::handle_large_kernels::HandleLargeKernelsPass,
    ));
    // MILE-8 DSIE (G, the A member): TRANSLATED — the SplitLargeOps
    // tail (pipelines.cpp:467). DUMP-PINNED OWNER CORRECTION (the
    // (j.13)/(j.14) round, probe-ouq/probe-ccdd): the reference enters
    // the arch40xx LowPrecision block with ZERO DynDeq and 2970
    // IE.FakeQuantize — THIS pass (not the LowPrecision members) is
    // what consumes the weights-import DynDeq population on the LLM
    // graph, converting each to the FQ form the FakeQuantize-centric
    // downstream expects (levels=16, the precise-scales attrs, the
    // f32-based bounds consts). The old gap reason ("no FQ substrate")
    // was wrong — the FQ op form has been in ie_ops_generated all
    // along.
    v.push(pass(
        crate::vpux::passes::convert_dynamic_dequantize_to_fakequantize::ConvertDynamicDequantizeToFakeQuantizePass,
    ));
    // M ConvertToEfficientOps (pipelines.cpp:470-507): the members before
    // convert-shape-to-4d (:477)
    // pass-coverage round 4 (unit-block B) FLIP:
    // IE.convert-divide-to-multiply — TRANSLATED (the builder's FIRST
    // member, pipelines.cpp:474 — the four divisor rewrites: the const
    // inverse, the FQ-backed re-FQ, the DQ-backed rescaled-quant chain,
    // and the non-const Divide(1, x) form). The corpus carries no
    // IE.Divide (the inventory doc's own record) — the byte gates
    // arbitrate the value-neutrality. The reference's own NOTE at :475
    // (ReAssociateMultiply relies on this pass) is why the reassociate
    // member sits directly below.
    v.push(pass(
        crate::vpux::passes::convert_divide_to_multiply::ConvertDivideToMultiplyPass,
    ));
    // pass-coverage round 4 (unit-block A) FLIP:
    // IE.reassociate-multiply — TRANSLATED (the two-Multiply
    // associativity rewrite; the reference's own NOTE at :479 declares
    // the dependency on the convert-divide-to-multiply member above)
    v.push(pass(
        crate::vpux::passes::reassociate_multiply::ReassociateMultiplyPass,
    ));
    v.push(pass(ConvertShapeTo4DPass::default())); // :477 — FIRES on every corpus entry
                                                   // QWEN ROUND-2 (pipeline-fidelity debt, all citation-pinned from
                                                   // buildConvertToEfficientOpsPipeline :474-500 — five members the
                                                   // pinned list lacked): the :479 canonicalizer is LOAD-BEARING on
                                                   // qwen — ConvertTrivialTransposeToReshape (transpose.cpp:290-330)
                                                   // + the Reshape->AR fold turn the member-97 transposes into the
                                                   // AR chain BEFORE the :486 swap, whose alignConstant
                                                   // AffineReshape backtrace (:97-137, candidates.front() != C)
                                                   // then declines the model-root Add — the reference's own path
    v.push(pass(CanonicalizerPass)); // :479 — "Canonicalizer required after ConvertShapeTo4DPass"
                                     // The remaining M members after convert-shape-to-4d (:478-507)
                                     // pass-coverage round 4 (unit-block B) FLIP:
                                     // IE.convert-gather-elements — TRANSLATED (the GatherElements ->
                                     // Gather pair, pipelines.cpp:480 — the chunked flat-Gather form
                                     // for the >32768-index DMA-safe class + the Tile pattern)
    v.push(pass(
        crate::vpux::passes::convert_gather_elements_to_gather::ConvertGatherElementsToGatherPass,
    ));
    // pass-coverage round 4 (unit-block B) FLIP:
    // IE.convert-to-spatial-op — TRANSLATED (the Interpolate/Roll
    // spatial transposes, pipelines.cpp:481 — the non-spatial
    // interpolation into the H/W frame, the SEPtrs-gated roll
    // transpose, and the slice-concat decompose)
    v.push(pass(
        crate::vpux::passes::convert_to_spatial_op::ConvertToSpatialOpPass,
    ));
    // pass-coverage round 4 (unit-block A) FLIP:
    // IE.convert-subtract-to-add — TRANSLATED (the four-scenario
    // Subtract -> Add/DW-conv rewrite; the cpp lives at
    // convert_subtract_to_negative_add.cpp — the ctor the site calls
    // is createConvertSubtractToAddPass)
    v.push(pass(
        crate::vpux::passes::convert_subtract_to_negative_add::ConvertSubtractToAddPass,
    ));
    // pass-coverage round 4 (unit-block B) FLIP:
    // IE.swap-transpose-concat — TRANSLATED (the Concat-of-Transposes
    // swap, pipelines.cpp:483). POSITION CORRECTION (recorded): the
    // reference runs ConvertSubtractToAdd at :482 BEFORE
    // SwapTransposeConcat at :483; this marker previously sat one slot
    // early (before the Subtract flip) — a pre-existing flattening
    // error against the pinned order (docs/vpux-wave4-ie-inventory.md
    // line 112 lists them reference-ordered); the flip lands it at its
    // pinned slot. The pass ALSO runs at buildAdjustLayoutPipeline
    // :226 (still a gap there — the same Pass type runs twice, the
    // CanonicalizerPass precedent).
    v.push(pass(
        crate::vpux::passes::swap_transpose_with_concat::SwapTransposeConcatPass,
    ));
    // pass-coverage round 4 (unit-block A) FLIP:
    // IE.convert-split-concat-to-affinereshape — TRANSLATED (the
    // Split-then-Concat round trip that only re-associates dims; the
    // reassociation-map engine is the shared reshape_utils surface)
    v.push(pass(
        crate::vpux::passes::convert_split_concat_to_affinereshape::ConvertSplitConcatToAffineReshapePass,
    ));
    // MILE-13: TRANSLATED (OptimizeSliceMultiplyConcat — the rotate-half
    // Slice·(−1)/Concat -> 1x1 Convolution chain, the Conv −28 /
    // Multiply(neg) −28 row owner; the GroupConv/Conv concat patterns
    // are the recorded scoped no-fires)
    v.push(pass(
        crate::vpux::passes::convert_branches_concat_to_conv::ConvertBranchesConcatToConvPass,
    ));
    // stage38-regdebt FLIP: IE.swap-operations — TRANSLATED (the
    // module predates the registry split; runs in the gqa corpus
    // chain at this position, dump-pinned member 289)
    v.push(pass(
        crate::vpux::passes::swap_operations::SwapOperationsPass,
    )); // :486 — the first of the pipeline's THREE swap sites
    v.push(pass(CanonicalizerPass)); // :487 — the post-swap canonicalizer
                                     // pass-coverage round 4 (unit-block A) FLIP: IE.swap-pad-layer —
                                     // TRANSLATED (the td name SwapPadLayer, passes.td:3581; the old
                                     // marker's "IE.swap-pad" spelling retires with the flip)
    v.push(pass(crate::vpux::passes::swap_pad::SwapPadLayerPass));
    // stage38-regdebt FLIP: IE.fuse-scale — TRANSLATED (same
    // registry-debt class; runs in the gqa corpus chain)
    v.push(pass(crate::vpux::passes::fuse_scale::FuseScalePass));
    v.push(pass(
        crate::vpux::passes::swap_operations::SwapOperationsPass,
    )); // :492 — the second swap site ("apply FuseScale ... to increase
        // the applicability")
        // MILE-16: broadcast-input-for-add TRANSLATED — the embed/broadcast
        // class owner (the SDPA-mask runtime Broadcasts the reference
        // carries into convert-to-scale-shift, ds15-mid-census Broadcast 28)
    v.push(pass(
        crate::vpux::passes::broadcast_input_for_add::BroadcastInputForAddPass,
    ));
    // pass-coverage round 4 (unit-block A) FLIP:
    // IE.convert-grn-to-normalizel2 — TRANSLATED (the td name
    // convert-grn-to-normalizel2, passes.td:2272; the old marker's
    // "IE.convert-grn-to-normalize-l2" spelling retires with the flip)
    v.push(pass(
        crate::vpux::passes::convert_grn_to_normalize_l2::ConvertGRNToNormalizeL2Pass,
    ));
    // the trace's member 143 — ConvertToScaleShift (the mnist route: the
    // conv-bias Adds become ScaleShift; the member-144 Canonicalizer's
    // FuseConvAndBias then folds them into the convs' bias operands)
    v.push(pass(
        crate::vpux::passes::convert_to_scale_shift::ConvertToScaleShiftPass,
    ));
    v.push(pass(CanonicalizerPass)); // :496 — the post-ScaleShift canonicalizer
                                     // stage38-regdebt FLIP: IE.resolve-scatter-update-by-transpose —
                                     // TRANSLATED (registry debt; runs in the gqa corpus chain)
    v.push(pass(
        crate::vpux::passes::resolve_scatter_update_by_transpose::ResolveScatterUpdateByTransposePass,
    ));
    // stage54-adjvpu FLIP: IE.convert-groupconv-to-conv — TRANSLATED
    // (the buildConvertToEfficientOps member, pipelines.cpp:498; the
    // reference runs the pass here AND at :393 below — the same Pass
    // type at both, the CanonicalizerPass precedent)
    v.push(pass(
        crate::vpux::passes::convert_groupconv_to_conv::ConvertGroupConvToConvPass,
    ));
    v.push(pass(
        crate::vpux::passes::swap_operations::SwapOperationsPass,
    )); // :500 — the third swap site ("Required to avoid performance
        // regression related to AddOp"), between ConvertGroupConvToConv
        // and the D2S block
        // pass-coverage round 4 (unit-block B) FLIP:
        // IE.convert-d2s-to-transposed-conv — TRANSLATED (the
        // buildConvertToEfficientOps member, pipelines.cpp:501-503). THE
        // OPTION GATE, RESOLVED WITH EVIDENCE: the member is gated by
        // `enableD2SToTransposedConvConversion`
        // (include/vpux/compiler/dialect/IE/transforms/passes.hpp:635-637),
        // `llvm::cl::init(true)` — and the ONLY overwrite-to-false in the
        // tree is the HOST dynamic-shape default
        // (pipelines/options_setup.hpp:246,
        // setupHostDynamicShapeDefaults — "the below options enable
        // DepthToSpace as a SHAVE operator" for HostCompile); the NPU40XX
        // DefaultHW setup (dialect_pipeline_strategy.cpp:30-49) touches
        // neither D2S option, so under the GOLDEN config the option is ON
        // and the pass RUNS — wired as a normal option-gated push (the
        // enableConvertFCToConv precedent at OperationConversion:21-23).
    if options.enable_d2s_to_transposed_conv_conversion {
        v.push(pass(
            crate::vpux::passes::convert_d2s_to_transpose_conv::ConvertDepth2SpaceToTransposedConvPass,
        ));
    }
    // pass-coverage round 4 (unit-block A) FLIP:
    // IE.swap-d2s-and-scale-shift — TRANSLATED (the td name
    // SwapD2SAndScaleShift, passes.td:6018; the old marker's
    // "IE.swap-d2s-scale-shift" spelling retires with the flip). The
    // reference's own NOTE declares the dependency on the gated
    // convert-d2s-to-transposed-conv member above
    v.push(pass(
        crate::vpux::passes::swap_d2s_scale_shift::SwapD2SAndScaleShiftPass,
    ));
    // pass-coverage round 4 (unit-block B) FLIP:
    // IE.convert-reverse-to-dw-conv — TRANSLATED (the
    // buildConvertToEfficientOps TAIL member, pipelines.cpp:505 — the
    // INDEX-mode Reverse -> H*W depthwise GroupConvolution rewrite).
    // THE BUILDER IS NOW FULLY CLOSED: zero gap() markers remain in
    // buildConvertToEfficientOpsPipeline's flattened section (the
    // second reference builder at complete coverage, after
    // buildAdjustForVPUPipeline).
    v.push(pass(
        crate::vpux::passes::convert_reverse_to_dw_conv::ConvertReverseToDWConvPass,
    ));
    // buildAdjustForVPUPipeline (pipelines.cpp:377-408) — the flattened
    // member list (trace members 150-171). The walk/conversion passes
    // (150-164) target legalized classes absent from the corpus; the
    // rewriter executor (member 165) carries the fuse-activation-ops
    // set — TRANSLATED (the dump-derived round 3): the mnist ReLUs
    // become post_op = #IE.Relu<> on the convs (verified against the
    // member-165 reference dump).
    v.push(pass(
        crate::vpux::passes::legalize_dilated_conv::LegalizeDilatedConvolutionPass,
    )); // :382 — the FIRST legalize-dilated-conv run: legalize the
        // pre-existing dilated Conv/GroupConv ahead of the conversion
        // members (the second run sits at :391 below — the same Pass
        // type pushed twice, the CanonicalizerPass precedent; E#222712)
    v.push(pass(
        crate::vpux::passes::convert_paddings_to_floor_mode::ConvertPaddingsToFloorModePass,
    )); // :383 — the unconditional pool/conv pad retyping (a
        // floor-rounded pool rewrites identical values — the corpus
        // byte gates arbitrate the value-neutrality)
        // :386 — convert-broadcast-to-tile ALSO runs here in the reference;
        // the pass is translated and registered at its second site
        // (buildScaleShiftProcessingPipeline :412) and that single run is
        // value-neutral on every gated graph (the byte gates' own record —
        // the qwen golden is byte-identical with one run)
    v.push(pass(
        crate::vpux::passes::convert_nearest_to_broadcast_or_strided_concat::ConvertNearestToBroadcastOrStridedConcatPass,
    )); // :384 — the NEAREST resize unwrap: the broadcast-equivalent
        // form becomes IE.Broadcast over an out_shape const, the
        // N-times ASYMMETRIC form becomes the strided-concat pair
        // (the SEPtrs-enabled decline rides the config option)
    v.push(pass(
        crate::vpux::passes::convert_bilinear_to_strided_concat_and_conv::ConvertBilinearToStridedConcatAndConvPass,
    )); // :385 — the bilinear resize unwrap: the strided-concat
        // nearest core + the depthwise average conv (the 2x2
        // ASYMMETRIC V2 fast path, the small-channel Reorder/MemPermute
        // split)
        // QWEN ROUND-2: TRANSLATED (convert-scatter, :387 — the 6th of the
        // legalizations) — the stateless-export mask ScatterNDUpdate's
        // full-coverage identity passthrough (the round-1 ledger's
        // ScatterNDUpdate +1 row; probe q2-scatter-{before,after})
    v.push(pass(
        crate::vpux::passes::convert_scatter::ConvertScatterPass,
    ));
    v.push(pass(
        crate::vpux::passes::convert_transposedconv_to_conv::ConvertTransposedConv2DToConv2DPass,
    )); // :388 — the transposed-conv unwrap: the IE.Upsampling pad
        // window ((K-1)*dilation, the output-padding absorption) + the
        // stride-1 Convolution carrying the ORIG dilations (E#222712)
        // + the output_shape slice crop + the output FQ re-stamp
    v.push(pass(
        crate::vpux::passes::convert_grouptransposedconv_to_groupconv::ConvertGroupTransposedConvToGroupConvPass,
    )); // :389 — the group form: the 5D filter's 4D reshape (a const
        // filter folds into the #const.Reshape transform) + the
        // DIRECT depthwise path (ExpandDilated + the equivalent pads,
        // E#222712) + the stride-1 GroupConv carrying the groups
    v.push(pass(
        crate::vpux::passes::legalize_dilated_conv::LegalizeDilatedConvolutionPass,
    )); // :391 — the SECOND legalize-dilated-conv run: legalize the
        // dilated Convs/GroupConvs the two conversion passes above
        // introduce (E#222712; the same Pass type as :382)
    v.push(pass(
        crate::vpux::passes::convert_grouptransposedconv_to_transposedconv::ConvertGroupTransposedConvToTransposedConvPass,
    )); // :392 — the SE-path splitter: a GroupTransposedConv the SE
        // model CLAIMS (the REVERSE gate of :388/:389) becomes
        // per-group TransposedConvs + the C-axis Concat (the
        // non-depthwise arm) or the block-diagonal weights const +
        // ONE TransposedConv (the depthwise arm); with the option off
        // (the corpus form) the pass is a no-op
        // stage54-adjvpu FLIP: IE.convert-groupconv-to-conv<b> — TRANSLATED
        // (the AdjustForVU member, pipelines.cpp:393; the same Pass type
        // as the buildConvertToEfficientOps :498 site above — the reference
        // runs the pass twice)
    v.push(pass(
        crate::vpux::passes::convert_groupconv_to_conv::ConvertGroupConvToConvPass,
    )); // :393
    v.push(pass(
        crate::vpux::passes::convert_upsampling_to_strided_concat::ConvertUpsamplingToStridedConcatPass,
    )); // :394 — the upsampling unwrap: the per-axis [input, zeros]
        // strided-concat pair + the oversample slice + the residual
        // CONSTANT pad (the DMA-able form re-stamps its pads)
    v.push(pass(
        crate::vpux::passes::convert_negative_pad_to_slice::ConvertNegativePadToSlicePass,
    )); // :395 — the negative-pad Slice split
    v.push(pass(
        crate::vpux::passes::convert_non_constant_pad_to_slice_and_concat::ConvertNonConstantPadToSliceAndConcatPass,
    )); // :396 — the EDGE/REFLECT pad unwrap
    v.push(pass(
        crate::vpux::passes::fuse_activation_ops::FuseActivationOpsPass,
    )); // member 165 — the AdjustForVU rewriter executor's
        // fuse-activation-ops set
    v.push(pass(
        crate::vpux::passes::convert_pad_to_concat::ConvertPadToConcatPass,
    )); // :402 — the CONSTANT-mode pad unwrap: per-axis consts + concats
        // stage54-adjvpu FLIP: IE.convert-depthToSpace — TRANSLATED
        // (the AdjustForVU member, pipelines.cpp:403; the DMA-able decline
        // is the pass's entire behavior at the NPU4000 pin — the op stays
        // for the DepthToSpaceDMA lowering)
    v.push(pass(
        crate::vpux::passes::convert_depth2space::ConvertDepth2SpaceLayerPass,
    )); // :403
        // stage54-adjvpu FLIP: IE.convert-spaceToDepth — TRANSLATED
        // (pipelines.cpp:404; the block_size-vs-max-planes DMA gate
        // declines on every lit form at the pin)
    v.push(pass(
        crate::vpux::passes::convert_space2depth::ConvertSpace2DepthLayerPass,
    )); // :404
    v.push(pass(CanonicalizerPass)); // member 169 — the AdjustForVU tail canonicalizer (:405)
                                     // stage54-adjvpu FLIP: IE.optimize-op-slice — TRANSLATED (the
                                     // AdjustForVU member, pipelines.cpp:406; the two
                                     // collectOpsAndApplyPatterns sweeps — ConcatSlice/TileSlice/RMS
                                     // then the SliceConcat fusion)
    v.push(pass(
        crate::vpux::passes::optimize_op_slice::OptimizeOpSlicePass,
    )); // :406
    v.push(pass(CanonicalizerPass)); // member 171 — the second tail canonicalizer (:407)
                                     // :259 — CSE between the stages
    v.push(pass(CsePass));
    // buildHandleHyperParametersPipeline (:509-518) — the six members in
    // their pinned order; the SECOND handle-large-kernels site sees the
    // pools the L-site already split (kernels within limits → no fire)
    v.push(gap(
        "IE.handle-exclude-pad-for-avgpool",
        "dialect/IE/transforms/passes/handle_exclude_pad_for_avg_pool.cpp (:510; the corpus AvgPools carry no pads)",
    ));
    // MILE-13: TRANSLATED (resolve-strided-slice, site 4 — :511)
    v.push(pass(
        crate::vpux::passes::resolve_strided_slice::ResolveStridedSlicePass,
    )); // :511
    v.push(pass(CanonicalizerPass)); // :512
    v.push(pass(
        crate::vpux::passes::handle_large_kernels::HandleLargeKernelsPass,
    )); // :513 — the second pinned site
    v.push(gap(
        "IE.handle-large-strides",
        "dialect/IE/transforms/passes/handle_large_strides.cpp (:514)",
    ));
    v.push(gap(
        "IE.handle-large-pads",
        "dialect/IE/transforms/passes/handle_large_pads.cpp (:515)",
    ));
    // buildConvertToConvolutionPipeline (:528-531)
    v.push(gap(
        "IE.convert-to-convolution",
        "dialect/IE/transforms/pipelines.cpp:528-531 (convert-groupconv-to-conv + convert-strided-slice-2-conv)",
    ));
    // buildReorderFakeQuantizePipeline (:520-526)
    v.push(gap(
        "IE.reorder-fake-quantize",
        "dialect/IE/transforms/pipelines.cpp:520-526 (no FQ in the corpus)",
    ));
    // :261 — the second canonicalizer
    v.push(pass(CanonicalizerPass));
    // buildScaleShiftProcessingPipeline (:410-418) — MILE-13: the block
    // SPLIT into its pinned members (the GroupConv −28 row owner —
    // probe-ds13-css2dw/-after: ConvertScaleShiftToDW fires 28x on the
    // ConvertMultiplyToScaleShift products)
    v.push(pass(
        crate::vpux::passes::convert_scaleshift_to_depthwise::AdjustScaleShiftForDWConvPass,
    )); // :411 — declines (N == 1 on the whole graph)
        // :412 — MILE-16: convert-broadcast-to-tile TRANSLATED (the
        // embed/broadcast class: the SDPA-mask Broadcasts from
        // broadcast-input-for-add, CSE-folded to one, become the exit Tile)
    v.push(pass(
        crate::vpux::passes::convert_broadcast_to_tile::ConvertBroadcastToTilePass,
    ));
    v.push(pass(
        crate::vpux::passes::convert_scaleshift_to_depthwise::ConvertScaleShiftToDWPass,
    )); // :413 — FIRES 28x
    v.push(pass(CanonicalizerPass)); // :416 — the block's trailing canonicalizer
                                     // arch40xx LowPrecision (NPU40XX/dialect/IE/transforms/pipelines.cpp:25-119)
                                     // — MILE-8 DSIE (G): the block SPLIT into its pinned member list.
                                     // DUMP EVIDENCE (probe-ouq = the block entry): the reference enters
                                     // with 2970 IE.FakeQuantize and NO DynDeq/QuantizeCast/Dequantize —
                                     // the FQ population was built UPSTREAM by the (j.14) A member
                                     // (convert-dynamic-dequantize-to-fakequantize, SplitLargeOps :467,
                                     // translated above). Inside the block: SplitFakeQuant (:56, the B
                                     // member) rebuilds the synthetic DynDeq + raw-storage consts
                                     // (probe-ccdd's 2969 DynDeq{vpux.synthetic_dyn_dequant} + QC
                                     // population), then member :47/:49 (translated below) + the
                                     // consumption members.
    v.push(gap(
        "IE.optimize-unaligned-qdq-seq",
        "dialect/IE/transforms/passes/optimize_unaligned_qdq_seq.cpp (:29, the LowPrecision head)",
    ));
    v.push(gap(
        "IE.swap-fake-quant-with-reshape-and-strided-slice",
        "dialect/IE/transforms/passes/swap_fq_with_reshape_and_strided_slice.cpp (:30)",
    ));
    v.push(pass(
        crate::vpux::passes::swap_convert_with_reshape_kind_ops::SwapConvertWithReshapeKindOpsPass,
    )); // :31 — MILE-51 DSIE: TRANSLATED
        // (PropagateConvertToFuseConverter — the attention-mask chain's
        // Convert(si64->f16) + Convert(f16->i8) pair fuses FORWARD through
        // the reshape pair into the single Convert(si64->i8)@.forward head
        // with the middle retyped i8, the reference's own IE-exit mask
        // chain; OpSwapConverter + EliminateConvertRoundTrip translated
        // alongside)
    v.push(gap(
        "IE.align-scales",
        "dialect/IE/transforms/passes/align_scales.cpp (:33, enableAlignScales default TRUE)",
    ));
    v.push(gap(
        "IE.adjust-non-zero-fake-quant",
        "dialect/IE/transforms/passes/adjust_non_zero_fake_quant.cpp (:36, default TRUE)",
    ));
    // :38-41 — ProcessAsymmetricZeroPointsForMatmul. The passes.hpp
    // default for enableMatmulMixedPrecisionDecomposition is FALSE, but
    // the pass RUNS on this compile (dump-pinned, probe-ds15-lp: the
    // ONLY member between the {Add 196 / Multiply 84 / ReduceSum 0}
    // entry state and SplitFakeQuant's {Add 197 / Multiply 85 /
    // ReduceSum 1} entry — the lm_head vocabulary-filter K-split is its
    // product). MILE-15: TRANSLATED.
    v.push(pass(
        crate::vpux::passes::process_asymmetric_zero_points_for_matmul::ProcessAsymmetricZeroPointsForMatmulPass,
    ));
    // MILE-8 DSIE (G, the B member): TRANSLATED — the UseConstDequant
    // arm (split_fake_quant.cpp:358-706): the weights FQ -> the
    // raw-storage const + IE.DynamicDequantize{vpux.synthetic_dyn_dequant}
    // + the f32 scale / integer zp consts (the ccdd state). The
    // UseQuantDequant arm (:240-356), the float-weights workaround
    // (:425-461) and the numeric Content::quantize arm (:522-541) are
    // loud recorded gaps — no corpus FQ matches them (the A member's
    // products are integer-base storage-form consts).
    v.push(pass(
        crate::vpux::passes::split_fake_quant::SplitFakeQuantPass,
    ));
    v.push(pass(CanonicalizerPass)); // :54 — folds constants before convert-to-dequantize
    v.push(pass(
        crate::vpux::passes::convert_dq_raw_data_type_to_quantized::ConvertDQRawDataTypeToQuantizedPass,
    )); // :46 — the SECOND pinned site (no-fire on quantized inputs; the identity QC look-through)
        // MILE-8 DSIE (G): TRANSLATED — the const-scale absorption entry
        // (:47): synthetic DynDeq(const scale[, const zp]) ->
        // QuantizeCast(embedded quant.uniform type) + Dequantize; the
        // identity-placeholder and real-quant arms, the per-axis scale-shape
        // derivation, the ZP sign-extension and scalar broadcasts.
    v.push(pass(
        crate::vpux::passes::convert_const_dynamic_dequantize_to_dequantize::ConvertConstantDynamicDequantizeToDequantizePass,
    ));
    v.push(pass(CanonicalizerPass)); // :49 — fold the QuantizeCast into the weight const (translated: the QC fold + FuseQuantizeCasts in canonicalizer.rs)
    v.push(gap(
        "IE.convert-to-quantized-ops",
        "dialect/IE/transforms/passes/convert_to_quantized_ops.cpp (:51, 312 lines — the Convert->QuantizeCast->Dequantize bridge arms)",
    ));
    v.push(pass(CanonicalizerPass)); // :52
    v.push(pass(
        crate::vpux::passes::propagate_and_fuse_quantize_dequantize::PropagateAndFuseQuantizeDequantizePass,
    )); // :53 — MILE-9 DSIE: TRANSLATED (PropagateDequantize<Dequantize>
        // — THE enabler: moves the weight Dequantize below the
        // AffineReshape, re-typing the AR at the remapped per-axis
        // quant; probe-ctqo vs probe-fqo pin the reference's own
        // chain reshaping on this member. FuseDequantizeWithMultiplier
        // + PropagateQuantize are recorded no-fires on this corpus)
    v.push(gap(
        "IE.fuse-convert-with-qdq",
        "dialect/IE/transforms/passes/fuse_convert_with_qdq.cpp (:54)",
    ));
    v.push(gap(
        "IE.swap-transpose-with-fq",
        "dialect/IE/transforms/passes/swap_transpose_with_fq.cpp (:55, enableSwapTransposeWithFQ default TRUE)",
    ));
    v.push(gap(
        "IE.propagate-dequant-through-concat",
        "dialect/IE/transforms/passes/propagate_dequant_through_concat.cpp (:57)",
    ));
    v.push(gap(
        "IE.convert-weights-to-unsigned",
        "dialect/IE/transforms/passes/convert_weights_to_unsigned.cpp (:58)",
    ));
    v.push(gap(
        "IE.fuse-quantized-ops",
        "dialect/IE/transforms/passes/fuse_quantized_ops.cpp (:59, 59 lines) + NPU37XX impl/fuse_quantized_ops_strategy.cpp (the FuseWith{Conv,GroupConv,Add,Slice,MaxPool,Tile,AveragePool,Concat,Depth2Space,MatMul,PostOp} set)",
    ));
    v.push(pass(
        crate::vpux::passes::fuse_activation_ops::FuseActivationOpsPass,
    )); // :63 — the LowPrecision site (the comment sequence's own)
        // :67 — MILE-15: TRANSLATED. THE lm_head Dequantize-class owner:
        // the ProcessAsymmetricZeroPointsForMatmul product leaves the
        // lm_head weight u8-zp128 behind a Dequantize (mixed-precision's
        // signedness gate declines unsigned) — this pass shifts it to
        // i8-zp0 (the reference's exit lm_head filter is
        // !quant.uniform<i8:f16:0, {...}>, dump-pinned) so the absorption
        // consumes it.
    v.push(pass(
        crate::vpux::passes::convert_weights_to_i8::ConvertWeightsToI8Pass,
    ));
    v.push(pass(
        crate::vpux::passes::convert_to_palletization_lut::ConvertToPalletizationLutPass,
    )); // :70 — MILE-9 DSIE: TRANSLATED (the ui4 quantile LUT —
        // changeWeightTypeToLUT + ConvolutionLUTRewriter; the exit
        // dump's own !quant.uniform<quantile<ui4:f16,{0..7,-8..-1}>>
        // weight tables PROVE it ran on this corpus)
    v.push(pass(
        crate::vpux::passes::convert_to_mixed_precision::ConvertToMixedPrecisionPass,
    )); // :72 — MILE-9 DSIE: TRANSLATED (THE Dequantize absorption —
        // the MixedFloatInQuantWeights pair, default-on via
        // enableFloatInQuantWeightsMixedMode; the FloatOut*/QuantizeWith*
        // arms are no-fire classes on this W4A16 corpus, recorded)
    v.push(gap(
        "IE.remove-quant-dequant-seq",
        "dialect/IE/transforms/passes/remove_quant_dequant_seq.cpp (:74, enableQuantDequantRemoval default TRUE)",
    ));
    v.push(gap(
        "IE.convert-weights-to-unsigned+convert-weights-to-i4",
        "dialect/IE/transforms/passes/convert_weights_to_{unsigned,i4}.cpp (:77-79, the second U8I4 site)",
    ));
    v.push(gap(
        "IE.fuse-quantized-ops#2",
        "dialect/IE/transforms/passes/fuse_quantized_ops.cpp (:83, the second site — the ConvertWeightsToUnsigned follow-up)",
    ));
    v.push(gap(
        "IE.fuse-outstanding-dequant",
        "dialect/IE/transforms/passes/fuse_outstanding_dequant.cpp + NPU37XX impl/fuse_outstanding_dequant_strategy.cpp (:87, default TRUE)",
    ));
    v.push(pass(
        crate::vpux::passes::convert_to_mixed_precision::ConvertToMixedPrecisionPass,
    )); // :93 — the second site (serves FuseQuantizedOps and
        // FuseOutstandingDequant; the same translated pass — no-fire
        // after the :72 absorption consumed the population)
    v.push(gap(
        "IE.fuse-outstanding-quant",
        "dialect/IE/transforms/passes/fuse_outstanding_quant.cpp + NPU37XX impl/fuse_outstanding_quant_strategy.cpp (:95, default TRUE)",
    ));
    v.push(pass(CanonicalizerPass)); // :97
    v.push(pass(
        crate::vpux::passes::dequantize_const::DequantizeConstPass,
    )); // :99 — the Dequantize-on-const materializer (the runtime-
        // dequantization keep-arm is option-off: enableRuntimeDequant
        // default FALSE; the qwen TIED lm_head/embed residual Deq is
        // its first fire)
        // :101-102 — enableLogDynamicQuant defaults FALSE
    v.push(gap(
        "IE.optimize-precision-across-function-calls",
        "dialect/IE/transforms/passes/optimize_precision_across_function_calls.cpp (:104; no function calls on the corpus)",
    ));
    v.push(gap(
        "IE.convert-quantize-ops-to-nce",
        "dialect/IE/transforms/passes/convert_quantize_ops_to_nce_ops.cpp + NPU37XX impl (:113, enableConvertQuantizeOpsToNceOps default TRUE)",
    ));
    v.push(gap(
        "IE.merge-fake-quant",
        "dialect/IE/transforms/passes/merge_fake_quant.cpp (:116)",
    ));
    v.push(pass(CanonicalizerPass)); // :118 — the block-tail canonicalizer
                                     // :264 — the late convert-shape-to-4d (enableShapeVerification=true)
    v.push(pass(ConvertShapeTo4DPass {
        force_convert_gather_to_4d: false,
        enable_shape_verification: true,
    }));
    // stage38-regdebt FLIP: IE.swap-view-op-and-clamp — TRANSLATED
    // (registry debt; runs in the gqa corpus chain at member 225 —
    // the driver's local DCE is the load-bearing corpus effect)
    v.push(pass(
        crate::vpux::passes::swap_view_op_and_clamp::SwapViewOpAndClampPass,
    ));
    // buildOptimizeActivationsPipeline (pipelines.cpp:129-141)
    v.push(gap(
        "IE.optimize-activations",
        "dialect/IE/transforms/pipelines.cpp:129-141 (swap-convert-with-sw-op, run-f16-f32-convert-on-dpu, the activation rewriter executor, optimize-tile-op)",
    ));
    // buildSplitAndMapBilinearInterpolateOnDPUPipeline
    v.push(gap(
        "IE.split-and-map-bilinear-interpolate-on-dpu",
        "dialect/IE/transforms/pipelines.cpp (no interpolate in the corpus)",
    ));
    // buildBatchTransformationPipeline (pipelines.cpp:63-75) — the
    // trace's member 232 (ConvertBatchedLayerTo1N). NOT a corpus no-op
    // (the round-3 dump evidence REFUTES the old batch-1 claim): the
    // live before/after pair at the exact position
    // (docs/data/zdec2-ConvertBatchedLayerTo1N-{BEFORE,AFTER}.ir) shows
    // zdec2's FC-route convs carry N=16/N=8 forms (the flattened qk/pv
    // head batch) and the pass creates +34 IE.Transpose (T 6->40, AR 39
    // unchanged) — THE root owner of the zdec2 composition divergence:
    // those transposes are what t2pc -> adjust-layouts -> optimize-
    // reorders -> convert-to-mem-permute turn into the reference's
    // 24-PermuteCast/6-MemPermute population (ours: 6 PC / 25 MP) and
    // what unblocks the qk/pv IC-padding path. The MemPermute tail
    // (members 262-295) operates DOWNSTREAM of this population.
    v.push(pass(
        crate::vpux::passes::convert_batched_layer_to_1n::ConvertBatchedLayerTo1NPass,
    )); // member 232 — TRANSLATED (round 4)
        // buildBatchTransformationPipeline TAIL (pipelines.cpp:68-74) — the
        // MILE-38 tree-probe pin (ds37-tree: the module-level
        // 25_canonicalize/26_canonicalize pair brackets the fold): the
        // rotary transpose_output roundtrip (Conv [1,1,64,1] ->
        // Transpose [64,1,1,1] -> AR [1,1,64,1] -> cat Concat, the
        // convert-batched-layer-to-1n wrapper) is folded HERE by the
        // pipeline's trailing canonicalizer (ConvertTrivialTransposeToReshape
        // — the single-non-trivial-dim permute — then FuseWithReshape ->
        // the identity Reshape fold), leaving Conv -> Concat DIRECTLY
        // (the reference's 26_canonicalize state, our old walk kept the
        // wrapper through propagate-affine-reshape which reshaped it
        // into the non-folding .concat_in form — the mile-37 rotation
        // root). The head members of the pipeline (batched-to-1n above,
        // broadcast-to-tile/unroll-batch/upstream-slice/
        // branches-concat/canonicalizer below) run in this order.
    v.push(pass(
        crate::vpux::passes::convert_broadcast_to_tile::ConvertBroadcastToTilePass,
    )); // :68 — the BatchTransformation site (the 2nd; the ScaleShift
        // site runs earlier at :412)
    v.push(gap(
        "IE.unroll-batch",
        "dialect/IE/transforms/pipelines.cpp:69-71 (gated on batchUnrollOptions — absent in the DefaultHW config; the graph is batch-1)",
    ));
    // LFM ROUND-16 (the mask-window marshalling root): member 205 —
    // the reference's own UpstreamSlice BEFORE/AFTER (r16-us-probe)
    // shows SliceUpstreamWithAffineReshape firing on the attention-
    // mask window chain (the [69] UseUserPrecision restore IS the
    // pattern's eltwise — IE_ConvertOp carries IE_EltwiseOp,
    // data_type.td:26): the slice re-roots at the raw-parameter AR
    // side and the restore rebuilds BELOW it, where the trailing
    // canonicalizer composes the AR pairs to the identity fold and
    // fuses the restore into the conv-mul Convert — the IE-exit
    // `Slice %attention_mask [0,1151] -> AR -> Convert{f16}` inline
    // form. Without the member our walk kept the restore between the
    // parameter and the slice; member 210's MoveThroughSlice then
    // 4-D-ified the slice over the far-away [1,1,1,1152] I32
    // SW-convert — round 15's BT-42 SSA-dominance violation.
    v.push(pass(crate::vpux::passes::upstream_slice::UpstreamSlicePass)); // :72 — the BatchTransformation site
    v.push(pass(
        crate::vpux::passes::convert_branches_concat_to_conv::ConvertBranchesConcatToConvPass,
    )); // :73 — the BatchTransformation site (the 2nd; the
        // ConvertToEfficientOps site runs earlier at :487)
    v.push(pass(CanonicalizerPass)); // :74 — THE fold owner (the rotary
                                     // transpose_output+AR roundtrip dies here, before
                                     // AdjustLayout's propagate-affine-reshape can reshape it)
                                     // ---- buildAdjustLayoutPipeline (IE/transforms/pipelines.cpp:212-241) ----
    v.push(gap(
        "IE.swap-mvn-with-transpose",
        "dialect/IE/transforms/passes/swap_mvn_with_transopose.cpp (no MVN in the corpus)",
    ));
    // LFM ROUND-18 (the state-ring NHWC marshalling root — the blob's
    // biggest mass): member 209 fires on the 10 conv-state window
    // concats (2 inputs; the state arm's AffineReshape parent; the mul
    // arm's AlignedChannels GroupConvolution) — the reference's own
    // product is the Reorder{NHWC} sandwich + the per_axis axis-form
    // concat (r18-par-probe.ir, its PropagateAffineReshape BEFORE
    // section), which is what makes member 210's MoveThroughConcat
    // decline ("Incorrect Concat parameters" — the r18-par-probe trace)
    // and keeps the per-arm marshalling whose MemPermutes become the 20
    // conv-state MaxPool NCE tasks. The wave-6 gap note ("no Concat in
    // the corpus") was the corpus-era judgment; the LFM graph
    // discriminates it.
    v.push(pass(
        crate::vpux::passes::insert_reorder_before_concat::InsertReorderBetweenLayerAndConcatPass,
    )); // :219 — enableForceZMajorConcat=true (passes.hpp:72-74)
    v.push(pass(
        crate::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass,
    )); // :222 — TRANSLATED (wave 6): FIRES on zdec2 (AR 45->37)
    v.push(pass(
        crate::vpux::passes::propagate_transpose::PropagateTransposePass,
    )); // :216 — the cancellation/propagation chain (corpus no-op, gate-proven)
        // MILE-10 DSIE: IE.uniquify-branches — TRANSLATED
        // (uniquify_branches.cpp 1:1; probe-band10: the reference FIRES
        // here — AR 1494 -> 542, MoveAffineReshapeBeforeSlice over the
        // conv-input slice branches)
    v.push(pass(
        crate::vpux::passes::uniquify_branches::UniquifyBranchesPass,
    )); // :224 — AdjustLayout site 1
    v.push(pass(CanonicalizerPass)); // :219 — the AdjustLayout canonicalizer
    v.push(gap(
        "IE.swap-transpose-concat",
        "dialect/IE/transforms/passes/swap_transpose_with_concat.cpp (no Concat in the corpus)",
    ));
    v.push(pass(TransposeToPermuteCastPass)); // :221 — FIRES on zdec2/gqa-rot (every Transpose)
    v.push(pass(AdjustLayoutsPass)); // :222 — FIRES on the NCE-capable corpus ops
    v.push(pass(CanonicalizerPass)); // :224;
                                     // enableOptimizeReorders = true (passes.hpp:69-71 default) — the
                                     // optimize-reorders family
    v.push(pass(
        crate::vpux::passes::optimize_reorders::OptimizeReordersPass,
    ));
    v.push(pass(crate::vpux::passes::ie::CsePass)); // :236 — the tail CSE
    for (id, cite) in [
        ("IE.fuse-reshape-mvn", "dialect/IE/transforms/passes/fuse_reshape_mvn.cpp (no MVN)"),
        (
            "IE.optimize-reorders-across-function-calls",
            "dialect/IE/transforms/passes/optimize_reorders_across_function_calls.cpp (no function calls)",
        ),
    ] {
        v.push(gap(id, cite));
    }
    // MILE-10 DSIE: the :236 uniquify-branches site — TRANSLATED
    // (probe-band10: the reference FIRES here — Reorder 3592 -> 735,
    // MoveReorderBeforeSlice collapsing the reorder-per-slice-branch
    // population)
    v.push(pass(
        crate::vpux::passes::uniquify_branches::UniquifyBranchesPass,
    )); // :236 — site 2
    for (id, cite) in [
        (
            "IE.propagate-reorder-to-nce",
            "dialect/IE/transforms/passes/propagate_reorder_to_nce.cpp",
        ),
        (
            "IE.fuse-reorders",
            "dialect/IE/transforms/passes/fuse_reorders.cpp",
        ),
    ] {
        v.push(gap(id, cite));
    }
    v.push(pass(CanonicalizerPass)); // the optimize-reorders tail canonicalizer
                                     // buildOptimizeMemPermuteAndActivationChannelsExpandPipeline
                                     // (IE/transforms/pipelines.cpp:261-268) — the member list in
                                     // PINNED ORDER (the wave-6 single gap split per member as
                                     // stage 2a lands them)
    v.push(gap(
        "IE.fuse-permute-quantize",
        "dialect/IE/transforms/passes/fuse_permute_quantize.cpp (:263; needs quantized PermuteQuantize chains — the f16 corpus carries none)",
    ));
    v.push(pass(
        crate::vpux::passes::convert_reorder_to_permute_quantize::ConvertReorderToPermuteQuantizePass,
    )); // :264 — TRANSLATED (wave 6): gate-proven corpus no-op
    v.push(pass(
        crate::vpux::passes::convert_to_mem_permute::ConvertToMemPermutePass,
    )); // :310 — TRANSLATED (wave 6): THE reorder eliminator
        // MemPermutePositioning (:306-329) — the members between
        // convert-to-mem-permute and the activation-channels expansion
    v.push(pass(crate::vpux::passes::ie::CanonicalizerPass)); // MemPermutePositioning:2 (:311)
    v.push(pass(
        crate::vpux::passes::propagate_mem_permute_through_softmax::PropagateMemPermuteThroughSoftMaxPass,
    )); // MemPermutePositioning:3 (:312) — TRANSLATED (stage 2a)
        // MILE-19 DSIE: IE.optimize-reduce-ops-with-mem-permute — TRANSLATED
        // (optimize_reduce_ops_with_mem_permute.cpp 1:1, 190 l; THE LAST
        // PERMUTECAST'S OWNER — probe-ds19-mpe-before: the reference's
        // pazp ReduceSum enters member 207 as MP(->NHWC) -> ReduceSum(NHWC)
        // -> MP(->default), the MemPermute pair this pass creates at :46-157;
        // the input MP CSE-merges with the conv's AR->NHWC cast into the
        // shared exit PC, the output one becomes the reduce->default PC —
        // the 12431st IE-exit op)
    v.push(pass(
        crate::vpux::passes::optimize_reduce_ops_with_mem_permute::OptimizeReduceOpsWithMemPermutePass,
    )); // MemPermutePositioning:4 (:313)
        // MILE-11 DSIE: IE.move-permute-post-eltwise — TRANSLATED
        // (move_permute_post_eltwise.cpp 1:1, 914 l; probe-mp11: the
        // reference fires at this position — +142 PC/+137 SC/-85 PQ in the
        // :315-321 chain; our walk's MP population feeds ARs, a recorded
        // no-fire on our composition)
    v.push(pass(
        crate::vpux::passes::move_permute_post_eltwise::MovePermutePostEltwisePass,
    )); // MemPermutePositioning:5 (option default TRUE)
    v.push(pass(crate::vpux::passes::ie::CanonicalizerPass)); // MemPermutePositioning:6 (:315)
                                                              // MILE-10 DSIE: IE.legalize-nd-mem-permute — TRANSLATED
                                                              // (probe-band10b: FIRES on this corpus — -112 IE.MemPermute)
    v.push(pass(
        crate::vpux::passes::legalize_nd_mempermute::LegalizeNDMemPermutePass,
    )); // MemPermutePositioning:7
        // stage38-regdebt FLIP: IE.propagate-mem-permute-before-op —
        // TRANSLATED (registry debt; runs in BOTH corpus chains — the
        // main gate stages list and the gqa stage list, member 291)
    v.push(pass(
        crate::vpux::passes::propagate_mem_permute_before_op::PropagateMemPermuteBeforeOpPass,
    )); // MemPermutePositioning:8
    v.push(pass(crate::vpux::passes::ie::CanonicalizerPass)); // MemPermutePositioning:10 (:320)
                                                              // MILE-11 DSIE: IE.propagate-mem-permute-through-eltwise —
                                                              // TRANSLATED (propagate_mem_permute_through_eltwise.cpp 1:1,
                                                              // 1281 l; probe-mp11: the reference fires at :322 — −28 PC/−26 SC
                                                              // over the :322-324 chain; our walk's MP population feeds ARs, a
                                                              // recorded no-fire on our composition)
    v.push(pass(
        crate::vpux::passes::propagate_mem_permute_through_eltwise::PropagateMemPermuteThroughEltwisePass,
    )); // MemPermutePositioning:12 (option default TRUE)
    v.push(pass(crate::vpux::passes::ie::CsePass)); // MemPermutePositioning:13 (:324)
                                                    // MILE-14 DSIE: IE.uniquify-similar-ops — TRANSLATED (the MemPermute
                                                    // dedup + PermuteCast insertion, the MP-pool owner)
    v.push(pass(
        crate::vpux::passes::uniquify_similar_ops::UniquifySimilarOpsPass,
    )); // MemPermutePositioning:14
        // LFM r17 (zeolite #1): IE.adjust-mem-permute-around-op — TRANSLATED
        // (the AdjustForSoftmax arm, adjust_mem_permute_around_op.cpp:639-735 —
        // THE SDPA BAND'S MARSHALLING OWNER: the probe-bisected member that
        // converts the move-permute-post-eltwise ShapeCast sandwich into the
        // [1,1152,32,16] eltwise+softmax form the DHW tiling pins; the other
        // registered families stay the module doc's loud scoped gaps)
    v.push(pass(
        crate::vpux::passes::adjust_mem_permute_around_op::AdjustMemPermuteAroundOpPass,
    )); // MemPermutePositioning:16 (option default TRUE)
        // ExpandAndOptimizeActivationChannels (:94-118; enableAdjustConvShapePass default TRUE)
    v.push(gap(
        "IE.optimize-avg-pool-with-unaligned-channels",
        "dialect/IE/transforms/passes/optimize_avg_pool_with_unaligned_channels.cpp (:99)",
    ));
    v.push(gap(
        "IE.adjust-convolution-shape",
        "dialect/IE/transforms/rewriters/adjust_convolution_shape.cpp (:100/member 272 + :303; PROVEN CORPUS NO-OP by the round-3 live before/after dumps at BOTH sites: mnist-12 and zdec2 carry IR-identical before/after — only the dump headers differ)",
    ));
    // MILE-13: TRANSLATED (ReshapeGroupConvInput — the [1,48,1,32]
    // KeepDimC restructure, the owner that makes the DW GroupConvs
    // aligned before expand-activation-channels; probe-ds13-eac)
    v.push(pass(
        crate::vpux::passes::adjust_groupconv_shape::AdjustGroupConvShapePass,
    )); // :101
    v.push(pass(
        crate::vpux::passes::expand_activation_channels::ExpandActivationChannelsPass,
    )); // :103 — TRANSLATED (stage 2a): THE conv/pool/eltwise channel-alignment expansion
    v.push(pass(crate::vpux::passes::ie::CanonicalizerPass)); // :104
    v.push(pass(
        crate::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass,
    )); // :106 / member 276 — TRANSLATED (round 3): the Slice→Expand
        // round-trip fold (verified against the member-276 dump)
        // MILE-10 DSIE: IE.adjust-convolution-weights — TRANSLATED
        // (probe-band10b: FIRES on this corpus — +58 IE.AffineReshape at
        // this position; the old zdec2 no-op pin does not extend here)
    v.push(pass(
        crate::vpux::passes::adjust_convolution_weights::AdjustConvolutionWeightsPass,
    )); // :107/member 277
    v.push(pass(
        crate::vpux::passes::adjust_convolution_input_shape::AdjustConvolutionInputShapePass,
    )); // :108/member 278 — TRANSLATED (round 4): the H/W-balancing wrap
        // (all 17 zdec2 convs, AR 27->61 — the live member-278 pair); the
        // softmax/tile arms are option-gated off at this position and the
        // remaining patterns are the recorded scoped gaps
        // stage38-regdebt FLIP: IE.adjust-input-shape — TRANSLATED
        // (registry debt; runs in the main gate stages list at its pinned
        // member-279 position, the zdec2 residual-Add ShapeCast route)
    v.push(pass(
        crate::vpux::passes::adjust_input_shape::AdjustInputShapePass,
    ));
    v.push(pass(crate::vpux::passes::ie::CanonicalizerPass)); // :110
    v.push(pass(
        crate::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass,
    )); // :111 / member 281 — the second pinned site
    v.push(pass(crate::vpux::passes::ie::CsePass)); // :112
    v.push(pass(
        crate::vpux::passes::uniquify_similar_ops::UniquifySimilarOpsPass,
    )); // :113
    v.push(gap(
        "IE.handle-eltwise-with-small-height",
        "dialect/IE/transforms/passes/handle_eltwise_with_small_height.cpp (:114)",
    ));
    // :115 — THE 2ND propagate-affine-reshape SITE (the wave-6 translation
    // running at its second pinned position; a third runs in
    // DimensionAlignment :39)
    v.push(pass(
        crate::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass,
    ));
    // MILE-10 DSIE: the :116 uniquify-branches site — TRANSLATED
    v.push(pass(
        crate::vpux::passes::uniquify_branches::UniquifyBranchesPass,
    )); // :116 — site 3
    v.push(gap(
        "IE.propagate-expand",
        "dialect/IE/transforms/passes/propagate_expand.cpp (:118)",
    ));
    v.push(gap(
        "IE.fuse-permute-quantize-expand",
        "dialect/IE/transforms/passes/fuse_permute_quantize_expand.cpp (:119)",
    ));
    // stage38-regdebt FLIP: the :121 second swap-operations site —
    // same translated module as the :486 site
    v.push(pass(
        crate::vpux::passes::swap_operations::SwapOperationsPass,
    ));
    v.push(pass(crate::vpux::passes::ie::CanonicalizerPass)); // :122
                                                              // MemPermuteProcessing (:333-341)
                                                              // MILE-10 DSIE: IE.mem-permute-processing — TRANSLATED (the round-5
                                                              // module, previously wired only in the corpus chains' stage lists;
                                                              // now at its dsie DefaultHW position). The block = the rewriter
                                                              // executor + convert-mem-permute-to-op + canonicalizer
                                                              // (pipelines.cpp:335-341)
    v.push(pass(
        crate::vpux::passes::mem_permute_processing::MemPermuteProcessingPipelineRewriterExecutorPass,
    )); // :339 — the executor (8 rewriter families, one greedy apply)
    v.push(pass(
        crate::vpux::passes::mem_permute_processing::ConvertMemPermuteToOpPass,
    )); // :340
    v.push(pass(CanonicalizerPass)); // :341
    v.push(pass(CsePass)); // :342 — the MemPermuteProcessing tail CSE (the
                           // duplicated-op merge: the two sibling PQs of the
                           // LFM prefill lm_head band fold here)
    v.push(pass(
        crate::vpux::passes::uniquify_similar_ops::UniquifySimilarOpsPass,
    )); // :343
        // MILE-9 DSIE: the optimize-view-like-ops block SPLIT into its
        // pinned member list (pipelines.cpp:24-28)
    v.push(pass(
        crate::vpux::passes::remove_view_like_ops_chain::RemoveViewLikeOpsChainPass,
    )); // :25 — MILE-9 DSIE: TRANSLATED (ViewLikeOpsChainRewriter — the
        // type-returning pure-view chain bypass; the late-tail
        // AR/PermuteCast roundtrip consumer)
    v.push(pass(CsePass)); // :26
    v.push(pass(
        crate::vpux::passes::uniquify_similar_ops::UniquifySimilarOpsPass,
    )); // pipelines.cpp:27
    v.push(gap(
        "IE.optimize-slice-op",
        "dialect/IE/transforms/pipelines.cpp:48-57",
    ));
    // DimensionAlignment (:33-44) — the sub-pipeline SPLIT into its
    // pinned member list. LFM ROUND 20: the first TWO members
    // TRANSLATED (the band's proven fires — the lm_head PQ's route to
    // the [1,2048,1,16] NCE-convertible form: [274] pads the PQ, [275]
    // moves it to the ShapeCast domain, [278] cancels the padded
    // round-trip); the LogSoftmax half of the first member is the
    // recorded gap (no IE.LogSoftmax on the LFM graph).
    v.push(pass(
        crate::vpux::passes::align_dimensions_for_dpu::AlignDimensionsForDPUPass,
    )); // :36
    v.push(pass(
        crate::vpux::passes::adjust_input_shape::AdjustInputShapePass,
    )); // :37 — the SECOND site
    v.push(pass(CanonicalizerPass)); // :38
    v.push(pass(
        crate::vpux::passes::propagate_affine_reshape::PropagateAffineReshapePass,
    )); // :39 — THE 3RD SITE
    v.push(pass(
        crate::vpux::passes::optimize_slice_expand::OptimizeSliceExpandPass,
    )); // :40 — THE 3RD SITE
    v.push(pass(CanonicalizerPass)); // :41
                                     // NPU40XX/dialect/IE/transforms/pipelines.cpp:121-140 —
                                     // arch40xx::buildFinalTransformationPipeline (after DimensionAlignment,
                                     // before the Shave configs / ConvertIEToVPUNCE). LFM ROUND 37: the
                                     // FIRST member TRANSLATED — the ODU-permute adaptor that re-stamps
                                     // the 1-dim-carrying outputs of the LayerWithPermuteInterface ops
                                     // (Convolution/GroupConvolution/TransposedConvolution/MaxPool/
                                     // AvgPool/Add/Interpolate — the arch37xx table the 40XX registry
                                     // reuses, NPU40XX/interfaces_registry.cpp:45-46) to the ODU's
                                     // better-read order + a restoring PermuteCast: the LFM's 20
                                     // conv-state MaxPools ([1,2048,3,1] NCHW out, W=1 → NWCH) are the
                                     // blob's odu_cfg configurePermuteMode residue class (a) — the r36
                                     // round's 2-section remainder. The SDPA MaxPools decline at the
                                     // 1-dims gate, the pools/convs/adds at in==out; the corpus chains
                                     // never reach this member (their pinned stage lists end at
                                     // convert-mem-permute-to-op).
    v.push(pass(
        crate::vpux::passes::adapt_odu_permute::AdaptODUPermutePass,
    )); // buildFinalTransformationPipeline:122
    v.push(gap(
        "IE.final-transformation<rest>",
        "NPU40XX/dialect/IE/transforms/pipelines.cpp:124-140 (fuse-inefficient-tile-for-add, convert-expand-to-conv, optimize-identity-pool, fuse-D2S-expand-channels, propagate-shape-cast/permute-cast, move-dynamic-dequantize-to-user)",
    ));
    v.push(gap(
        "Shave.apply-external-kernel-configs",
        "dialect/Shave/transforms/passes/apply_external_kernel_configs.cpp (no custom kernels)",
    ));
    v.push(gap(
        "IE.<remaining-stages>",
        "NPU40XX/dialect/IE/transforms/pipelines.cpp:289+ (ShaveCodeGen wave 7, the log/dump/locverif tails)",
    ));
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// A func.func body — the FunctionPass target (the pass tests must
    /// build there, not in the module block).
    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build(
        ctx: &mut IrContext,
        name: (&str, &str),
        operands: Vec<ValueId>,
        ty: NdType,
        block: BlockId,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new(name.0, name.1), operands, vec![ty], block)
    }

    fn ret(ctx: &mut IrContext, block: BlockId, v: ValueId) {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vec![v], vec![], block);
    }

    #[test]
    fn swish_fusion_dequantized_case() {
        // swish_fusion.mlir @DequantizedSwishFusion: sigmoid(arg0);
        // multiply(arg0, sigmoid) -> swish(arg0)
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let (arg, _sig, _mul) = {
            let mut b = OpBuilder::new(&mut ctx);
            let arg = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![1, 8, 512, 512])],
                body,
            );
            let av = b.ctx().op(arg).results[0];
            let sig = b.create(
                OpName::new("IE", "Sigmoid"),
                vec![av],
                vec![f16(vec![1, 8, 512, 512])],
                body,
            );
            let sv = b.ctx().op(sig).results[0];
            let mul = b.create(
                OpName::new("IE", "Multiply"),
                vec![av, sv],
                vec![f16(vec![1, 8, 512, 512])],
                body,
            );
            let mv = b.ctx().op(mul).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
            (arg, sig, mul)
        };
        SwishFusionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // the sigmoid is DCE'd, the multiply replaced by the swish
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(),
                "IE.Swish".to_string(),
                "func.return".to_string()
            ]
        );
        let swish = ops[1];
        assert_eq!(ctx.op(swish).operands, vec![ctx.op(arg).results[0]]);
    }

    #[test]
    fn swish_fusion_negative_unrelated_multiply() {
        // swish_fusion.mlir @NoSwishFusion: the sigmoid input is NOT one of
        // the multiply operands -> no fusion
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let a = b.create(OpName::new("IE", "Add"), vec![], vec![f16(vec![4])], body);
            let c = b.create(OpName::new("IE", "Add"), vec![], vec![f16(vec![4])], body);
            let av = b.ctx().op(a).results[0];
            let cv = b.ctx().op(c).results[0];
            let sig = b.create(
                OpName::new("IE", "Sigmoid"),
                vec![cv],
                vec![f16(vec![4])],
                body,
            );
            let sv = b.ctx().op(sig).results[0];
            let mul = b.create(
                OpName::new("IE", "Multiply"),
                vec![av, sv],
                vec![f16(vec![4])],
                body,
            );
            let mv = b.ctx().op(mul).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        SwishFusionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(),
                "IE.Add".to_string(),
                "IE.Sigmoid".to_string(),
                "IE.Multiply".to_string(),
                "func.return".to_string(),
            ]
        );
    }

    #[test]
    fn reshape_matmul_inputs_1d_operands() {
        // reshape_matmul_inputs.cpp:39-41 (the doc table): MatMul(32xf16,
        // 32x64xf16) {ta=tb=false} -> Reshape to [1,32] x [32,64], output
        // reshaped back to [64].
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let (lhs, rhs) = {
            let mut b = OpBuilder::new(&mut ctx);
            let lhs = b.create(OpName::new("IE", "Add"), vec![], vec![f16(vec![32])], body);
            let rhs = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![32, 64])],
                body,
            );
            (lhs, rhs)
        };
        let mm = {
            let lv = ctx.op(lhs).results[0];
            let rv = ctx.op(rhs).results[0];
            let mm = build(
                &mut ctx,
                ("IE", "MatMul"),
                vec![lv, rv],
                f16(vec![64]),
                body,
            );
            ctx.set_attr(mm, "transpose_a", Attribute::Bool(false));
            ctx.set_attr(mm, "transpose_b", Attribute::Bool(false));
            let mv = ctx.op(mm).results[0];
            ret(&mut ctx, body, mv);
            mm
        };
        ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }
        .run(&mut ctx, &PassContext::default())
        .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(),
                "IE.Add".to_string(),
                "IE.Reshape".to_string(),
                "IE.Reshape".to_string(),
                "IE.MatMul".to_string(),
                "IE.Reshape".to_string(),
                "func.return".to_string(),
            ]
        );
        // the first reshape is [1,32] (lhs), the trailing reshape [64]
        let r_lhs = ops[2];
        assert_eq!(ctx.value(ctx.op(r_lhs).results[0]).ty.shape.raw(), &[1, 32]);
        let out = ops[5];
        assert_eq!(ctx.value(ctx.op(out).results[0]).ty.shape.raw(), &[64]);
        // the return reads the output reshape
        let ret_op = ops[6];
        assert_eq!(ctx.op(ret_op).operands, vec![ctx.op(out).results[0]]);
        let _ = mm;
    }

    #[test]
    fn reshape_matmul_inputs_2d_2d_noop() {
        // corpus shapes ([4,128]x[128,8]): InputsTo2D returns early
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let lhs = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![4, 128])],
                body,
            );
            let rhs = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![128, 8])],
                body,
            );
            let lv = b.ctx().op(lhs).results[0];
            let rv = b.ctx().op(rhs).results[0];
            let mm = b.create(
                OpName::new("IE", "MatMul"),
                vec![lv, rv],
                vec![f16(vec![4, 8])],
                body,
            );
            let mv = b.ctx().op(mm).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        ReshapeMatMulInputsPass {
            enable_grouped_matmul: false,
        }
        .run(&mut ctx, &PassContext::default())
        .unwrap();
        assert_eq!(
            ctx.walk_block(body).len(),
            before,
            "2Dx2D must be untouched"
        );
    }

    #[test]
    fn convert_matmul_to_conv_fires_on_3d() {
        // convert_matmul_to_conv_and_permutecast.cpp:29 — 3D x 2D converts
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let (lhs, rhs) = {
            let mut b = OpBuilder::new(&mut ctx);
            let lhs = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![8, 128, 32])],
                body,
            );
            let rhs = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![64, 32])],
                body,
            );
            (lhs, rhs)
        };
        {
            let lv = ctx.op(lhs).results[0];
            let rv = ctx.op(rhs).results[0];
            let mm = build(
                &mut ctx,
                ("IE", "MatMul"),
                vec![lv, rv],
                f16(vec![8, 128, 64]),
                body,
            );
            ctx.set_attr(mm, "transpose_a", Attribute::Bool(false));
            ctx.set_attr(mm, "transpose_b", Attribute::Bool(true));
            let mv = ctx.op(mm).results[0];
            ret(&mut ctx, body, mv);
        }
        ConvertMatMulToConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Add".to_string(),
                "IE.Add".to_string(),
                "IE.Reshape".to_string(), // filter_reshape [64,32,1,1] (tb=true: no input_b transpose)
                "IE.Reshape".to_string(), // before_conv_reshape [1,8,128,32]
                "IE.PermuteCast".to_string(), // input_permute
                "IE.Convolution".to_string(), // as_convolution
                "IE.PermuteCast".to_string(), // output_permute
                "IE.Reshape".to_string(), // output_reshape
                "func.return".to_string(),
            ]
        );
        let conv = ops[5];
        assert_eq!(
            ctx.get_attr(conv, "strides").and_then(|a| a.as_int_array()),
            Some(&[1i64, 1][..])
        );
    }

    #[test]
    fn convert_matmul_to_conv_2d_noop() {
        // the corpus' 2D matmuls (m4 [4,128]x[128,8]) do NOT convert
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let lhs = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![4, 128])],
                body,
            );
            let rhs = b.create(
                OpName::new("IE", "Add"),
                vec![],
                vec![f16(vec![128, 8])],
                body,
            );
            let lv = b.ctx().op(lhs).results[0];
            let rv = b.ctx().op(rhs).results[0];
            let mm = b.create(
                OpName::new("IE", "MatMul"),
                vec![lv, rv],
                vec![f16(vec![4, 8])],
                body,
            );
            let mv = b.ctx().op(mm).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        ConvertMatMulToConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "2Dx2D must not convert");
    }

    #[test]
    fn variadic_split_to_strided_slice() {
        // convert_variadic_split_to_strided_slice.cpp:41-78 — a [8,4]
        // VariadicSplit on axis 1 with lengths [1,3] becomes two
        // StridedSlices with masks on axis 1 only
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let input = build(&mut ctx, ("IE", "Add"), vec![], f16(vec![8, 4]), body);
        let iv = ctx.op(input).results[0];
        {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("IE", "VariadicSplit"),
                vec![iv],
                vec![f16(vec![8, 1]), f16(vec![8, 3])],
                body,
            );
            b.ctx().set_attr(
                op,
                "axis",
                Attribute::Int {
                    value: 1,
                    width: 64,
                },
            );
            b.ctx()
                .set_attr(op, "split_lengths", Attribute::IntArray(vec![1, 3]));
            let (o0, o1) = (b.ctx().op(op).results[0], b.ctx().op(op).results[1]);
            b.create(OpName::new("func", "return"), vec![o0, o1], vec![], body);
        }
        ConvertVariadicSplitToStridedSlicePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(ops.len(), 4, "input + two strided slices + return");
        let (s0, s1) = (ops[1], ops[2]);
        for (s, (b, e)) in [(s0, (0, 1)), (s1, (1, 4))] {
            assert_eq!(ctx.op(s).name.op, "StridedSlice");
            assert_eq!(
                ctx.get_attr(s, "begins").and_then(|a| a.as_int_array()),
                Some(vec![0, b].as_slice())
            );
            assert_eq!(
                ctx.get_attr(s, "ends").and_then(|a| a.as_int_array()),
                Some(vec![8, e].as_slice())
            );
            assert_eq!(
                ctx.get_attr(s, "begin_mask").and_then(|a| a.as_int_array()),
                Some(vec![1, 0].as_slice())
            );
            assert_eq!(
                ctx.get_attr(s, "strides").and_then(|a| a.as_int_array()),
                Some(vec![1, 1].as_slice())
            );
        }
        // the return reads the two slices
        let ret_op = ops[3];
        assert_eq!(
            ctx.op(ret_op).operands,
            vec![ctx.op(s0).results[0], ctx.op(s1).results[0]]
        );
    }

    #[test]
    fn pinned_pipeline_order_is_the_contract() {
        let entries = build_ie_pipeline_40xx(&IEPipelineOptions::default());
        let names: Vec<&str> = entries.iter().map(|e| e.name()).collect();
        // the pinned prefix: CMX reserve (4 VPU gaps) —
        // NPU40XX/dialect/IE/transforms/pipelines.cpp:191-198
        assert_eq!(
            &names[..4],
            &[
                "VPU.cmx-stack-frames-reserve-mem",
                "VPU.cmx-metadata-reserve-mem",
                "VPU.reserve-profiling-mem",
                "VPU.sw-kernel-instruction-prefetch-reserve-mem-for-dummy-kernels",
            ]
        );
        assert!(names.contains(&"IE.swish-fusion"));
        assert!(names.contains(&"IE.reshape-matmul-inputs"));
        assert!(names.contains(&"IE.convert-matmul-to-conv"));
        // running the pipeline fails LOUDLY at the first gap (no silent
        // no-ops)
        let mut pm = crate::vpux::passes::OpPassManager::default();
        for e in entries {
            match e {
                IEPipelineEntry::Pass(p) => pm.add_pass(p),
                IEPipelineEntry::Gap(g) => pm.add_pass(Box::new(g)),
            }
        }
        let err = pm
            .run(&mut IrContext::default(), &PassContext::default())
            .unwrap_err();
        assert_eq!(err.pass, "VPU.cmx-stack-frames-reserve-mem");
    }
}
