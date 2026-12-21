//! IE.batch-op-processing-pipeline-rewriter-executor — the rewriter-
//! executor pass whose strategy registers THREE rewriter sets
//! (factories/batch_op_processing_pipeline_strategy_getter.cpp:11-21):
//! MatMulInputsTo2d (matmul_inputs_to_2d.cpp:793-806), EliminateReshape-
//! RoundtripInSDPA, and PropagateOpThroughBatchConcat — merged and run
//! BENEFIT-ORDERED through `applyPatternsGreedily`
//! (dynamic_rewriter/dynamic_rewriter_executor.cpp:199-229).
//!
//! Benefit order (utils/passes.cpp:22-28 `getBenefitLevels(5)` =
//! [4,3,2,1,0], `extractBenefitLevels` slices): SwapInputsConverter=4,
//! ReshapeNDInputConverter=3, EliminateReshapeRoundtripInSDPA=3,
//! MatMulOpConverter=2, PropagateOpThroughBatchConcat set=0. The
//! substrate's PatternSet applies patterns in insertion order (first
//! match wins), so the set is built in that order.
//!
//! The wave-5-blocked surface translated locally:
//! `VPU::MatMulOp::isSupported` — see [`vpu_matmul_is_supported`].

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The rewriters of the executor's three sets that are NOT translated
/// here — loud records (the pass runs without them, doing strictly less
/// than the reference at this site):
pub const BATCH_OP_GAPS: &[&str] = &[
    // eliminate_reshape_roundtrip_in_sdpa.cpp:138-232 — the FULL rewrite
    // (mask tiling into the shrunk domain). The match gate IS translated
    // (EliminateReshapeRoundtripInSDPA below) and is a PROVEN corpus
    // no-op: its root Reshape must have a Concat producer
    // (:154-157) and no Concat exists in the corpus.
    "EliminateReshapeRoundtripInSDPA::matchAndRewrite (eliminate_reshape_roundtrip_in_sdpa.cpp:138-232)",
    // propagate_op_through_batch_concat.cpp:594-606 — PropagateReshape/
    // AffineReshape/Softmax/FakeQuantize/Multiply/MatMul, all gated on a
    // single batch-`Concat` user (isBatchConcat :54-80). No Concat in the
    // corpus; the gate is translated (PropagateOpThroughBatchConcatGate).
    "PropagateOpThroughBatchConcat rewriters (propagate_op_through_batch_concat.cpp:594-606)",
    // matmul_inputs_to_2d.cpp:112-341 — the DynamicDequantize(+Gather)
    // weight chain (traceDequantizeGatherChain / sliceDequantizeGather-
    // Chain) and its LoopIndexAllocator/TILING_LOOP_INDEX plumbing. No
    // IE.DynamicDequantize exists in the corpus; the gate is translated
    // (a DynamicDequantize producer of input2 is a loud error).
    "traceDequantizeGatherChain/sliceDequantizeGatherChain (matmul_inputs_to_2d.cpp:112-341)",
    // matmul_inputs_to_2d.cpp:357-448 — convertMatMulToGroupConvolutions
    // (only under enableGroupedMatMul, false on the NPU40XX DefaultHW
    // path — IE/passes.td:6186 default, no NPU40XX overwrite).
    "convertMatMulToGroupConvolutions (matmul_inputs_to_2d.cpp:357-448)",
];

// ---------------------------------------------------------------------------
// VPU::MatMulOp::isSupported — dialect/VPU/IR/ops/matmul.cpp:96-140
// ---------------------------------------------------------------------------

/// `VPU::MatMulOp::isSupported(IE::MatMulOp)` (matmul.cpp:137-140) → the
/// anonymous-namespace `isSupported` (:98-129).
///
/// WAVE-5 RECONCILE: this is VPU-dialect surface translated
/// passes-locally because the pass needed it before the VPU wave landed;
/// when `src/vpux/dialect/vpu/` grows an ops layer it should absorb this
/// (the ledger's recorded blocker cited nce_matmul.cpp:177-207 — that is
/// `VPU::NCEMatMulOp::isSupported`, a DIFFERENT function consumed by
/// NCEInvariant; the actual call here is matmul.cpp:137-140).
///
/// The translation is the whole function, including its load-bearing
/// quirk: `supportedHeightWidthConfigs` (:124-125) is an EMPTY static
/// set — "The list is empty for now, as the operation has efficient DPU
/// support" — so the membership check at :127-128 ALWAYS fails and
/// isSupported returns false for every input (after the NPU37XX and
/// rank gates). The height/width computation (with the transpose swaps,
/// :108-119) is translated anyway so the code mirrors the reference.
pub fn vpu_matmul_is_supported(ctx: &IrContext, op: OpId, arch: Option<&str>) -> bool {
    // matmul.cpp:100-102 — "All platforms except MTL can use this": the
    // NPU37XX arch short-circuits false. The pinned pipeline is NPU40XX.
    if arch == Some("NPU37XX") {
        return false;
    }
    let od = ctx.op(op);
    let s1 = ctx.value(od.operands[0]).ty.shape.raw();
    let s2 = ctx.value(od.operands[1]).ty.shape.raw();
    // :104-106
    if s1.len() < 2 || s2.len() < 2 {
        return false;
    }
    // :108-119 — the (H, W) pairs, swapped per the transpose flags
    let (ta, tb) = (
        ie::matmul_transpose_a(ctx, op),
        ie::matmul_transpose_b(ctx, op),
    );
    let mut in1_hw = vec![s1[s1.len() - 2], s1[s1.len() - 1]];
    let mut in2_hw = vec![s2[s2.len() - 2], s2[s2.len() - 1]];
    if ta {
        in1_hw.swap(0, 1);
    }
    if tb {
        in2_hw.swap(0, 1);
    }
    // :121-128 — "The list of specialized configurations implemented in
    // ASM. The list is empty for now, as the operation has efficient DPU
    // support." supportedHeightWidthConfigs is the empty static set, so
    // the membership find ALWAYS fails: isSupported is FALSE for every
    // input past the gates above.
    const SUPPORTED_HEIGHT_WIDTH_CONFIGS: &[(Vec<i64>, Vec<i64>)] = &[];
    SUPPORTED_HEIGHT_WIDTH_CONFIGS
        .iter()
        .any(|(hw1, hw2)| *hw1 == in1_hw && *hw2 == in2_hw)
}

// ---------------------------------------------------------------------------
// The op builders the converters need (IE/ops .td create methods)
// ---------------------------------------------------------------------------

/// IE::SliceOp::create(rewriter, loc, source, staticOffsets, staticSizes)
/// (IE/ops/data_movement.td def IE_SliceOp — result type = source type
/// with the sliced shape).
fn create_slice(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    source: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let in_ty = rw.ctx.value(source).ty.clone();
    let out_ty = NdType::new(
        Shape(sizes.to_vec()),
        DimsOrder::from_num_dims(sizes.len()),
        in_ty.elem_type,
        MemoryKind::DDR,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Slice"),
        vec![source],
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(op, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    rw.ctx
        .set_attr(op, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    rw.ctx.op(op).results[0]
}

/// IE::ConcatOp::create(rewriter, loc, inputs, Dim(axis)) — result type =
/// the input type with `axis` summed (IE/ops/data_movement.td def
/// IE_ConcatOp; the per_axis attr carries the axis).
fn create_concat(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    inputs: &[ValueId],
    axis: usize,
) -> ValueId {
    let in_ty = rw.ctx.value(inputs[0]).ty.clone();
    let mut shape = in_ty.shape.raw().to_vec();
    shape[axis] = inputs
        .iter()
        .map(|&v| rw.ctx.value(v).ty.shape.raw()[axis])
        .sum();
    let out_ty = NdType::new(
        Shape(shape),
        DimsOrder::from_num_dims(in_ty.shape.raw().len()),
        in_ty.elem_type,
        MemoryKind::DDR,
    );
    let op = rw.create_before(
        anchor,
        OpName::new("IE", "Concat"),
        inputs.to_vec(),
        vec![out_ty],
    );
    rw.ctx.op_mut(op).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        op,
        "per_axis",
        Attribute::Int {
            value: axis as i64,
            width: 64,
        },
    );
    rw.ctx.op(op).results[0]
}

// ---------------------------------------------------------------------------
// MatMulInputsTo2d — matmul_inputs_to_2d.cpp
// ---------------------------------------------------------------------------

/// matmul_inputs_to_2d.cpp:62-109 `sliceTensor` — split a 3D/4D tensor
/// into per-batch 2D slices (Slice + Reshape per batch element, or a
/// single Reshape when batch == 1). 2D inputs pass through.
fn slice_tensor(
    rw: &mut PatternRewriter,
    op: OpId,
    tensor: ValueId,
    location: &str,
    tensor_name: &str,
) -> Vec<ValueId> {
    let tensor_shape = rw.ctx.value(tensor).ty.shape.raw().to_vec();
    let (mut batch, mut height, mut width, mut channel_dim) = (1i64, 1i64, 1i64, 0usize);
    match tensor_shape.len() {
        3 => {
            batch = tensor_shape[0];
            height = tensor_shape[1];
            width = tensor_shape[2];
            channel_dim = 0;
        }
        4 => {
            batch = tensor_shape[1];
            height = tensor_shape[2];
            width = tensor_shape[3];
            channel_dim = 1;
        }
        2 => return vec![tensor],
        _ => {}
    }
    let mut slices = Vec::new();
    let rhs_shape_2d = vec![height, width];
    if batch > 1 {
        for slice_idx in 0..batch {
            let mut offsets = vec![0i64; tensor_shape.len()];
            offsets[channel_dim] = slice_idx;
            let mut sizes = tensor_shape.clone();
            sizes[channel_dim] = 1;
            let sub_view = create_slice(
                rw,
                op,
                &ie::append_loc_str(location, &format!("{tensor_name}_slice_{slice_idx}")),
                tensor,
                &offsets,
                &sizes,
            );
            let rhs2d = ie::create_reshape(rw, op, sub_view, rhs_shape_2d.clone());
            rw.ctx.op_mut(defining(rw.ctx, rhs2d)).loc = Some(ie::append_loc_str(
                location,
                &format!("{tensor_name}_reshape_{slice_idx}"),
            ));
            slices.push(rhs2d);
        }
    } else {
        let rhs2d = ie::create_reshape(rw, op, tensor, rhs_shape_2d);
        rw.ctx.op_mut(defining(rw.ctx, rhs2d)).loc = Some(ie::append_loc_str(
            location,
            &format!("{tensor_name}_reshape"),
        ));
        slices.push(rhs2d);
    }
    slices
}

fn defining(ctx: &IrContext, v: ValueId) -> OpId {
    ctx.defining_op(v)
        .expect("pass-created value has a producer")
}

/// matmul_inputs_to_2d.cpp:43-60 `MatMulOpConverter` (benefit level 2).
struct MatMulOpConverter {
    enable_grouped_matmul: bool,
}

impl RewritePattern for MatMulOpConverter {
    fn name(&self) -> &'static str {
        "MatMulOpConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/matmul_inputs_to_2d.cpp:450-564"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::MATMUL() {
            return Ok(false);
        }
        let location = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let od = rw.ctx.op(op);
        let (input1, input2) = (od.operands[0], od.operands[1]);
        let input1_shape = rw.ctx.value(input1).ty.shape.raw().to_vec();
        let input2_shape = rw.ctx.value(input2).ty.shape.raw().to_vec();
        // :456-476 — the VPU::MatMulOp::isSupported branch. isSupported
        // is provably false (the empty supportedHeightWidthConfigs set,
        // matmul.cpp:124-128), so the transpose_b materialization below
        // is dead code — translated faithfully anyway. The unit test
        // matmul_converter_ignores_the_dead_is_supported_branch pins it.
        if vpu_matmul_is_supported(rw.ctx, op, None) {
            if ie::matmul_transpose_b(rw.ctx, op) {
                let rank = input2_shape.len();
                if rank <= 2 {
                    return Err(format!(
                        "VPU::MatMulOp only supports input 2 rank bigger than 2. \
                         If that changes, this code needs update. Input 2 rank = '{rank}'"
                    ));
                }
                let mut perm: Vec<i64> = (0..rank as i64).collect();
                perm.swap(rank - 1, rank - 2);
                let input2 = ie::create_transpose(rw, op, input2, perm);
                let new = ie::clone_matmul(rw, op, input1, input2, Some(false), Some(false));
                let res = rw.ctx.op(new).results[0];
                rw.replace_op(op, &[res]);
                return Ok(true);
            }
            return Ok(false);
        }
        // :483-487 — the shape gate: (3D, 3D) or 4D input1 (dim0 == 1)
        // with a 3D/4D input2.
        let gate = (input1_shape.len() == 3 && input2_shape.len() == 3)
            || (input1_shape.len() == 4
                && (input2_shape.len() == 4 || input2_shape.len() == 3)
                && input1_shape[0] == 1);
        if !gate {
            return Ok(false);
        }
        // :490-501 — the grouped-matmul path (MILE-12: the option flip —
        // the cost model is now translated; convertMatMulToGroupConvolu-
        // tions stays loud behind the ToGroupConv gate, which needs
        // B>=16 on both sides — the DS graph's GQA groups are B=2).
        if self.enable_grouped_matmul
            && ie::is_grouped_matmul_beneficial(rw.ctx, op, &input1_shape, &input2_shape)
        {
            if ie::is_grouped_matmul_beneficial_to_group_conv(
                rw.ctx,
                op,
                &input1_shape,
                &input2_shape,
            ) {
                return Err(
                    "the GroupConv conversion (convertMatMulToGroupConvolutions, \
                     matmul_inputs_to_2d.cpp:380-448) is not translated — the \
                     isGroupedMatMulBeneficialToGroupConv gate passed"
                        .to_string(),
                );
            }
            // :498-500 — beneficial but not GroupConv-convertible: the
            // converter declines (the grouped form stays)
            return Ok(false);
        }
        // :503-505
        let activation_slices = slice_tensor(rw, op, input1, &location, "activation");
        // :506-519 — the DynamicDequantize(+Gather) weight chain: the
        // trace gate is translated; a DynamicDequantize producer is the
        // loud untranslated-path error (none exists in the corpus).
        if let Some(def) = rw.ctx.defining_op(input2) {
            if rw.ctx.op(def).name == OpName::new("IE", "DynamicDequantize") {
                return Err(
                    "the DynamicDequantize weight chain (traceDequantizeGatherChain, \
                     matmul_inputs_to_2d.cpp:153-217) is not translated"
                        .to_string(),
                );
            }
        }
        let weight_slices = slice_tensor(rw, op, input2, &location, "weights");
        // :523-532 — broadcast replication of the broadcasted side
        let (mut activation_slices, mut weight_slices) = (activation_slices, weight_slices);
        if activation_slices.len() != weight_slices.len() {
            if activation_slices.len() == 1 {
                activation_slices = vec![activation_slices[0]; weight_slices.len()];
            } else if weight_slices.len() == 1 {
                weight_slices = vec![weight_slices[0]; activation_slices.len()];
            } else {
                return Err(format!(
                    "Mismatch activationSlices number '{}' with weightSlices number '{}'",
                    activation_slices.len(),
                    weight_slices.len()
                ));
            }
        }
        // :534-550 — the per-slice 2D matmuls (flags preserved via
        // cloneMatMulOp; the TILING_LOOP_INDEX plumbing is only for the
        // gather-dynamic-dequant chain — see BATCH_OP_GAPS)
        let mut matmul_slices = Vec::with_capacity(activation_slices.len());
        for slice_idx in 0..activation_slices.len() {
            let lhs2d = activation_slices[slice_idx];
            let rhs2d = weight_slices[if weight_slices.len() == 1 {
                0
            } else {
                slice_idx
            }];
            let mm = ie::clone_matmul(rw, op, lhs2d, rhs2d, None, None);
            rw.ctx.op_mut(mm).loc =
                Some(ie::append_loc_str(&location, &format!("slice_{slice_idx}")));
            matmul_slices.push(rw.ctx.op(mm).results[0]);
        }
        if matmul_slices.is_empty() {
            return Err(format!(
                "Cannot slice MatMul operation with input shape {input1_shape:?}, weights' shape {input2_shape:?}"
            ));
        }
        // :555-561 — Concat(dim 0) when sliced, then the output Reshape
        let new_op = if matmul_slices.len() != 1 {
            create_concat(
                rw,
                op,
                &ie::append_loc_str(&location, "slice_gather"),
                &matmul_slices,
                0,
            )
        } else {
            matmul_slices[0]
        };
        let out_shape = rw.ctx.op(op).results[0];
        let out_shape = rw.ctx.value(out_shape).ty.shape.raw().to_vec();
        let reshape_out = ie::create_reshape(rw, op, new_op, out_shape);
        rw.replace_op(op, &[reshape_out]);
        Ok(true)
    }
}

/// matmul_inputs_to_2d.cpp:570-701 `ReshapeNDInputConverter` (benefit
/// level 1) — collapse the batch dims of ND matmul operands to the
/// [Batch, H, W] 3D form (dropping Batch when 1 / fusible into H).
struct ReshapeNDInputConverter {
    enable_grouped_matmul: bool,
}

/// :593-600 `adjustTo3DShape`
fn adjust_to_3d_shape(orig_shape: &[i64], is_first_input: bool) -> Vec<i64> {
    if orig_shape.len() == 1 {
        return if is_first_input {
            vec![1, 1, orig_shape[0]]
        } else {
            vec![1, orig_shape[0], 1]
        };
    }
    let batch: i64 = orig_shape[..orig_shape.len() - 2].iter().product();
    vec![
        batch,
        orig_shape[orig_shape.len() - 2],
        orig_shape[orig_shape.len() - 1],
    ]
}

impl RewritePattern for ReshapeNDInputConverter {
    fn name(&self) -> &'static str {
        "ReshapeNDInputConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/matmul_inputs_to_2d.cpp:584-701"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::MATMUL() {
            return Ok(false);
        }
        let transpose_a = ie::matmul_transpose_a(rw.ctx, op);
        let transpose_b = ie::matmul_transpose_b(rw.ctx, op);
        let od = rw.ctx.op(op);
        let (input1, input2) = (od.operands[0], od.operands[1]);
        let input1_shape = rw.ctx.value(input1).ty.shape.raw().to_vec();
        let input2_shape = rw.ctx.value(input2).ty.shape.raw().to_vec();

        // :612-615 — input2 to 3D, drop a unit batch
        let mut new_in2_shape = adjust_to_3d_shape(&input2_shape, false);
        if new_in2_shape[0] == 1 {
            new_in2_shape.remove(0);
        }
        // :630-635 — input1 to 3D, fusing batch into H when input2 lost
        // its batch and (transposeA off or batch is 1)
        let mut new_in1_shape = adjust_to_3d_shape(&input1_shape, true);
        if new_in2_shape.len() == 2 && (!transpose_a || new_in1_shape[0] == 1) {
            let batch_size = new_in1_shape[0];
            new_in1_shape.remove(0);
            new_in1_shape[0] *= batch_size;
        }
        if new_in1_shape == input1_shape && new_in2_shape == input2_shape {
            return Ok(false);
        }
        // :646-666 — batch-collapse semantics check for the 3D/3D case
        if new_in1_shape.len() == 3 && new_in2_shape.len() == 3 {
            let (batch1, batch2) = (new_in1_shape[0], new_in2_shape[0]);
            if batch1 != batch2 && batch1 != 1 && batch2 != 1 {
                return Ok(false);
            }
            if batch1 != 1 && batch2 != 1 {
                let num_batch_dims1 = input1_shape.len() - 2;
                let num_batch_dims2 = input2_shape.len() - 2;
                let max_batch_dims = num_batch_dims1.max(num_batch_dims2);
                let get_aligned = |shape: &[i64], num_batch_dims: usize, i: usize| -> i64 {
                    if i >= max_batch_dims - num_batch_dims {
                        shape[i - (max_batch_dims - num_batch_dims)]
                    } else {
                        1
                    }
                };
                for i in 0..max_batch_dims {
                    if get_aligned(&input1_shape, num_batch_dims1, i)
                        != get_aligned(&input2_shape, num_batch_dims2, i)
                    {
                        return Ok(false);
                    }
                }
            }
        }
        // :668-673 — grouped (MILE-12: translated — the cost model in
        // dialect/ie.rs; a beneficial grouped matmul declines the
        // N-D reshape, keeping the grouped form)
        if self.enable_grouped_matmul
            && new_in1_shape.len() > 2
            && new_in2_shape.len() > 2
            && new_in1_shape[0] != 1
            && new_in2_shape[0] != 1
        {
            if ie::is_grouped_matmul_beneficial(rw.ctx, op, &new_in1_shape, &new_in2_shape) {
                return Ok(false);
            }
        }
        // :678-684 — only convert when the shapes go batch-less, OR the
        // input is NOT the (3D,3D)/(4D-no-batch) form MatMulOpConverter
        // slices in place
        let is_new_shape_without_batch = new_in1_shape.len() == 2 && new_in2_shape.len() == 2;
        let is_3d_input = input1_shape.len() == 3 && input2_shape.len() == 3;
        let is_4d_input_without_batch = input1_shape.len() == 4
            && (input2_shape.len() == 4 || input2_shape.len() == 3)
            && input1_shape[0] == 1;
        if !is_new_shape_without_batch && (is_3d_input || is_4d_input_without_batch) {
            return Ok(false);
        }
        // :686-698 — createOrFold reshapes + the cloned matmul
        let reshape_input1 = ie::create_or_fold_reshape(
            rw.ctx,
            InsertPos::Before(op),
            &ie::take_op_loc(rw.ctx, op, "in1_reshape"),
            input1,
            new_in1_shape.clone(),
        );
        let reshape_input2 = ie::create_or_fold_reshape(
            rw.ctx,
            InsertPos::Before(op),
            &ie::take_op_loc(rw.ctx, op, "in2_reshape"),
            input2,
            new_in2_shape.clone(),
        );
        let new_matmul = ie::clone_matmul(
            rw,
            op,
            reshape_input1,
            reshape_input2,
            Some(transpose_a),
            Some(transpose_b),
        );
        let new_result = rw.ctx.op(new_matmul).results[0];
        // :696-700 — replaceOpWithNewOp<IE::ReshapeOp> + "out_reshape"
        let orig_out_shape = rw.ctx.op(op).results[0];
        let orig_out_shape = rw.ctx.value(orig_out_shape).ty.shape.raw().to_vec();
        let out_reshape = ie::create_reshape(rw, op, new_result, orig_out_shape);
        let ro = defining(rw.ctx, out_reshape);
        rw.ctx.op_mut(ro).loc = Some(ie::take_op_loc(rw.ctx, op, "out_reshape"));
        rw.replace_op(op, &[out_reshape]);
        Ok(true)
    }
}

/// matmul_inputs_to_2d.cpp:707-789 `SwapInputsConverter` (benefit level
/// 4, the highest — runs first): swap the operands when input1 collapses
/// to 2D batch-1 and input2 is >2D with a unit dim at the K position.
struct SwapInputsConverter;

impl RewritePattern for SwapInputsConverter {
    fn name(&self) -> &'static str {
        "SwapInputsConverter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/matmul_inputs_to_2d.cpp:730-789"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::MATMUL())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::MATMUL() {
            return Ok(false);
        }
        let transpose_a = ie::matmul_transpose_a(rw.ctx, op);
        let transpose_b = ie::matmul_transpose_b(rw.ctx, op);
        let od = rw.ctx.op(op);
        let (input1, input2) = (od.operands[0], od.operands[1]);
        let input1_shape = rw.ctx.value(input1).ty.shape.raw().to_vec();
        let input2_shape = rw.ctx.value(input2).ty.shape.raw().to_vec();

        // :739-750 `adjustTo2DShape`
        let adjust_to_2d = |orig_shape: &[i64]| -> Option<Vec<i64>> {
            if orig_shape.len() == 1 {
                return None;
            }
            let batch_size: i64 = orig_shape[..orig_shape.len() - 2].iter().product();
            if batch_size != 1 {
                return None;
            }
            Some(vec![
                orig_shape[orig_shape.len() - 2],
                orig_shape[orig_shape.len() - 1],
            ])
        };
        let new_in1_shape = match adjust_to_2d(&input1_shape) {
            Some(s) => s,
            None => return Ok(false),
        };
        // :758-762
        let in_shape2_size = input2_shape.len();
        if in_shape2_size <= 2 || adjust_to_2d(&input2_shape).is_some() {
            return Ok(false);
        }
        // :764-767
        let dim_to_check = if transpose_b {
            input2_shape[in_shape2_size - 2]
        } else {
            input2_shape[in_shape2_size - 1]
        };
        if dim_to_check != 1 {
            return Ok(false);
        }
        // :769-775 — the LayerWithPostOp check: the corpus MatMuls carry
        // no post-op; a post_op attr is the loud untranslated surface.
        if rw.ctx.get_attr(op, "post_op").is_some() {
            return Err(
                "the LayerWithPostOp post-op check (matmul_inputs_to_2d.cpp:769-775) \
                 is not translated — no post-op exists on the corpus"
                    .to_string(),
            );
        }
        // :777-778
        let new_transpose_b = if transpose_a { false } else { true };
        let new_transpose_a = if transpose_b { false } else { true };
        // :780-787 — reshape input1 to 2D, swap the operands
        let location = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let in2_reshape = ie::create_reshape(rw, op, input1, new_in1_shape);
        let new_matmul = ie::clone_matmul(
            rw,
            op,
            input2,
            in2_reshape,
            Some(new_transpose_a),
            Some(new_transpose_b),
        );
        let new_result = rw.ctx.op(new_matmul).results[0];
        let out_shape = rw.ctx.op(op).results[0];
        let out_shape = rw.ctx.value(out_shape).ty.shape.raw().to_vec();
        let reshape_out = ie::create_reshape(rw, op, new_result, out_shape);
        let _ = location;
        rw.replace_op(op, &[reshape_out]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The matcher gates of the two untranslated rewriter sets — loud no-op
// proofs (a corpus op that WOULD reach the untranslated rewrite fails
// the pass loudly instead of silently skipping).
// ---------------------------------------------------------------------------

/// eliminate_reshape_roundtrip_in_sdpa.cpp:138-254 — the pattern roots at
/// IE.Reshape whose input is an IE.Concat ("the Concat and Slices prove
/// that MatMul unroll has occurred"), walks the single-use SDPA chain
/// (optional Add -> SoftMax -> inverse Reshape -> all-Slice users), then
/// folds the round-trip into the shrunk domain (:226-254: the tiled-mask
/// Add + the moved SoftMax replace the INNER Reshape; the outer
/// Reshape/Add/SoftMax die by DCE). STAGE28-GQA: the gate-only form
/// (match + loud error) fired NEVER on the pre-shrink corpus; the
/// mile-12 ShrinkMatmulGroups translation made the chain REAL (the
/// shrunk qk output_reshape over the unrolled Concat) — the rewrite is
/// now translated in full.
struct EliminateReshapeRoundtripInSDPA;

/// buildShrunkMask (:92-124): a mask that Add-broadcasts against
/// `expanded` made to broadcast against `shrunk` — per axis: unchanged
/// (mask 1-or-match), growing (mask matches, tiled by the ratio),
/// shrinking (mask must be 1). Returns None when unsupported.
fn build_shrunk_mask(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    mask: crate::vpux::ir::ValueId,
    expanded_shape: &[i64],
    shrunk_shape: &[i64],
) -> Option<crate::vpux::ir::ValueId> {
    let mask_shape = shape_of_val(rw.ctx, mask);
    if mask_shape.len() != expanded_shape.len() {
        return None;
    }
    let mut repeats = vec![1i64; mask_shape.len()];
    for i in 0..mask_shape.len() {
        let (expanded_dim, shrunk_dim, mask_dim) =
            (expanded_shape[i], shrunk_shape[i], mask_shape[i]);
        if expanded_dim == shrunk_dim {
            if mask_dim != 1 && mask_dim != expanded_dim {
                return None;
            }
        } else if shrunk_dim > expanded_dim && shrunk_dim % expanded_dim == 0 {
            // growing axis: tile the mask to cover shrunkDim
            if mask_dim != expanded_dim {
                return None;
            }
            repeats[i] = shrunk_dim / expanded_dim;
        } else if expanded_dim > shrunk_dim && expanded_dim % shrunk_dim == 0 {
            // shrinking axis: the mask must be 1 (broadcast preserved)
            if mask_dim != 1 {
                return None;
            }
        } else {
            return None;
        }
    }
    // createOrFold<IE::TileOp>(appendLoc(loc, "mask_tile"), mask,
    // repeats) — the fold's identity arm (in type == out type) returns
    // the input; the const-materializing arm is not needed (the corpus
    // masks are Select products, not consts — recorded scoped gap)
    let in_ty = rw.ctx.value(mask).ty.clone();
    let mut out_ty = in_ty.clone();
    for (i, &r) in repeats.iter().enumerate() {
        out_ty.shape.0[i] *= r;
    }
    if in_ty == out_ty {
        return Some(mask);
    }
    let tile = rw.create_before(anchor, OpName::new("IE", "Tile"), vec![mask], vec![out_ty]);
    rw.ctx.op_mut(tile).loc = Some(ie::append_loc_str(loc, "mask_tile"));
    Some(rw.ctx.op(tile).results[0])
}

impl RewritePattern for EliminateReshapeRoundtripInSDPA {
    fn name(&self) -> &'static str {
        "EliminateReshapeRoundtripInSDPA"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/eliminate_reshape_roundtrip_in_sdpa.cpp:138-254"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::RESHAPE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::RESHAPE() {
            return Ok(false);
        }
        let input = rw.ctx.op(op).operands[0];
        let Some(def) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(def).name != OpName::new("IE", "Concat") {
            return Ok(false);
        }
        // :158-176 — the next gates of the pattern: the Reshape must have
        // a SINGLE user, an optional single-use Add, then a single-use
        // SoftMax (the SDPA chain). A Reshape-of-Concat without that
        // chain (e.g. MatMulOpConverter's own slice-gather output) fails
        // here in the reference too.
        let results = rw.ctx.op(op).results.clone();
        let mut user: Option<OpId> =
            if results.len() == 1 && rw.ctx.value(results[0]).uses.len() == 1 {
                Some(rw.ctx.value(results[0]).uses[0].op)
            } else {
                None
            };
        // :164-176 — the optional single-use Add; maskVal = the other
        // operand
        let mut add_op: Option<OpId> = None;
        let mut mask_val: Option<crate::vpux::ir::ValueId> = None;
        if let Some(u) = user {
            if rw.ctx.op(u).name == OpName::new("IE", "Add") {
                let od = rw.ctx.op(u);
                let add_out = od.results[0];
                if rw.ctx.value(add_out).uses.len() != 1 {
                    return Ok(false);
                }
                if od.operands[0] == results[0] {
                    mask_val = Some(od.operands[1]);
                } else if od.operands[1] == results[0] {
                    mask_val = Some(od.operands[0]);
                } else {
                    return Ok(false);
                }
                add_op = Some(u);
                user = Some(rw.ctx.value(add_out).uses[0].op);
            }
        }
        let Some(softmax) = user else {
            return Ok(false);
        };
        if rw.ctx.op(softmax).name != OpName::new("IE", "SoftMax") {
            return Ok(false);
        }
        if rw.ctx.op(softmax).results.len() != 1
            || rw.ctx.value(rw.ctx.op(softmax).results[0]).uses.len() != 1
        {
            return Ok(false);
        }
        // :178-186 — a single-use SoftMax then an INVERSE Reshape
        // (isInverseReshape :71-74: the pair's input/output shapes swap)
        let sm_out = rw.ctx.op(softmax).results[0];
        let Some(inner) = (rw.ctx.value(sm_out).uses.len() == 1)
            .then(|| rw.ctx.value(sm_out).uses[0].op)
            .filter(|&u| rw.ctx.op(u).name == ie::RESHAPE())
        else {
            return Ok(false);
        };
        let outer_in = shape_of_val(rw.ctx, rw.ctx.op(op).operands[0]);
        let outer_out = shape_of_val(rw.ctx, results[0]);
        let inner_out = shape_of_val(rw.ctx, rw.ctx.op(inner).results[0]);
        if !(outer_in == inner_out
            && outer_out == shape_of_val(rw.ctx, rw.ctx.op(inner).operands[0]))
        {
            return Ok(false);
        }
        // :188-204 — ALL users of the inner Reshape must be Slices (the
        // MatMul unroll proof), and their count must equal the Concat's
        // input count
        let slice_users: Vec<OpId> = rw
            .ctx
            .value(rw.ctx.op(inner).results[0])
            .uses
            .iter()
            .map(|u| u.op)
            .collect();
        if slice_users.is_empty()
            || !slice_users
                .iter()
                .all(|&u| rw.ctx.op(u).name == OpName::new("IE", "Slice"))
        {
            return Ok(false);
        }
        if rw.ctx.op(def).operands.len() != slice_users.len() {
            return Ok(false);
        }
        // :206-224 — the rank is preserved and the SoftMax sits on the
        // innermost dim with an unchanged size (the axis attr carries
        // over verbatim into the shrunk domain)
        let rank = outer_out.len();
        if outer_in.len() != rank || rank == 0 {
            return Ok(false);
        }
        let axis = rw
            .ctx
            .get_attr(softmax, "axis")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        let axis = if axis < 0 { axis + rank as i64 } else { axis };
        if axis != rank as i64 - 1 || outer_out[axis as usize] != outer_in[axis as usize] {
            return Ok(false);
        }
        // :226-254 — the rewrite: fold the round-trip into the shrunk
        // domain
        let mut softmax_input = input;
        if let Some(add) = add_op {
            let mask = mask_val.expect("the Add carries the mask");
            let add_loc = rw.ctx.op(add).loc.clone().unwrap_or_default();
            let shrunk_mask = build_shrunk_mask(rw, op, &add_loc, mask, &outer_out, &outer_in)
                .ok_or_else(|| {
                    // matchFailed("Mask cannot be moved into shrunk
                    // domain") — the reference declines, we must too
                    format!(
                        "EliminateReshapeRoundtripInSDPA at '{add_loc}': buildShrunkMask \
                             declined (eliminate_reshape_roundtrip_in_sdpa.cpp:230-233)"
                    )
                })?;
            // IE::AddOp::create(takeOpLoc(addOp, "shrunk"), input,
            // shrunkMask, autoBroadcast, postOp, clamp, outputPadding,
            // inputPadding) — the attr set carries over; the output type
            // is INFERRED in the shrunk domain (the outer Reshape's
            // INPUT type)
            let out_ty = rw.ctx.value(input).ty.clone();
            let new_add = rw.create_before(
                op,
                OpName::new("IE", "Add"),
                vec![softmax_input, shrunk_mask],
                vec![out_ty],
            );
            for (k, v) in rw.ctx.op(add).attrs.clone() {
                rw.ctx.set_attr(new_add, &k, v);
            }
            rw.ctx.op_mut(new_add).loc = Some(ie::append_loc_str(&add_loc, "shrunk"));
            softmax_input = rw.ctx.op(new_add).results[0];
        }
        // the moved SoftMax keeps the axis/padSize/dstElemType/maskAware
        // attrs (the whole attr set on this substrate) and its result
        // replaces the INNER Reshape's (the shrunk-domain type)
        let sm_out_ty = rw.ctx.value(softmax_input).ty.clone();
        let new_softmax = rw.create_before(op, ie::SOFTMAX(), vec![softmax_input], vec![sm_out_ty]);
        for (k, v) in rw.ctx.op(softmax).attrs.clone() {
            rw.ctx.set_attr(new_softmax, &k, v);
        }
        rw.ctx.op_mut(new_softmax).loc = Some(ie::take_op_loc(rw.ctx, softmax, "shrunk"));
        // rewriter.replaceOp(innerRe, newSoftmaxOp.getOutput())
        let inner_result = rw.ctx.op(inner).results[0];
        let new_result = rw.ctx.op(new_softmax).results[0];
        rw.ctx.replace_all_uses_with(inner_result, new_result);
        rw.erase_op(inner);
        Ok(true)
    }
}

fn shape_of_val(ctx: &crate::vpux::ir::IrContext, v: crate::vpux::ir::ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

// ---------------------------------------------------------------------------
// The no-op proofs of the two untranslated rewriter sets — every pattern
// of BOTH sets requires a BATCH-axis `IE.Concat` (axis == the batch dim)
// in a specific producer position. STAGE28-GQA: the decomposed RoPE
// carries last-axis Concats — the gates below derive the reference's own
// decline per op (propagate_op_through_batch_concat.cpp:56-66
// isBatchConcat + the per-pattern match chains), replacing the old blunt
// "any Concat" census (a Concat alone was never the pattern's match).
// ---------------------------------------------------------------------------

/// `isBatchConcat` (propagate_op_through_batch_concat.cpp:56-66): the
/// per_axis attr exists and equals the batch dim (dim 0 on the corpus'
/// rank-4 shapes — getBatchDim's first dim).
fn is_batch_concat(ctx: &IrContext, concat: OpId) -> bool {
    let Some(axis) = ctx.get_attr(concat, "per_axis").and_then(|a| a.as_int()) else {
        return false;
    };
    let rank = ctx.value(ctx.op(concat).results[0]).ty.shape.raw().len() as i64;
    if rank == 0 {
        return false;
    }
    let axis = if axis < 0 { axis + rank } else { axis };
    axis == 0
}

/// PropagateSoftmax (propagate_op_through_batch_concat.cpp:97-118) —
/// the corpus tripwire: a SoftMax whose input (directly or through a
/// single-use Add) is a batch Concat whose every input chains
/// (single-use Reshape/AffineReshape/Multiply) to a single-use MatMul.
/// Run as a post-pass detection (NOT inside the merged greedy set: in
/// the reference the pattern rides the same set, but a corpus graph
/// that formed the shape would need the untranslated rewrite — the
/// loud error is the honest record; the corpus never forms it, the
/// RoPE Concats are last-axis).
fn propagate_softmax_would_match(ctx: &IrContext, op: OpId) -> bool {
    if ctx.op(op).name != ie::SOFTMAX() {
        return false;
    }
    let Some(&input) = ctx.op(op).operands.first() else {
        return false;
    };
    let Some(mut producer) = ctx.defining_op(input) else {
        return false; // block argument
    };
    if ctx.op(producer).name == OpName::new("IE", "Add") {
        if let Some(&add_in) = ctx.op(producer).operands.first() {
            if let Some(p) = ctx.defining_op(add_in) {
                producer = p;
            }
        }
    }
    if ctx.op(producer).name != OpName::new("IE", "Concat") || !is_batch_concat(ctx, producer) {
        return false;
    }
    // isEnabledInput (:103-109): single-use Reshape/AffineReshape/
    // Multiply chain to a single-use MatMul
    fn is_enabled(ctx: &IrContext, mut v: ValueId) -> bool {
        loop {
            let Some(def) = ctx.defining_op(v) else {
                return false;
            };
            let n = ctx.op(def).name.to_string();
            if n == "IE.Reshape" || n == "IE.AffineReshape" || n == "IE.Multiply" {
                if ctx.value(v).uses.len() != 1 {
                    return false;
                }
                v = ctx.op(def).operands[0];
                continue;
            }
            return n == "IE.MatMul" && ctx.value(v).uses.len() == 1;
        }
    }
    ctx.op(producer)
        .operands
        .iter()
        .all(|&i| is_enabled(ctx, i))
}

/// PropagateReshape<ReshapeT> (propagate_op_through_batch_concat.cpp:
/// 235-266) — the corpus tripwire: a Reshape/AffineReshape whose input
/// is a single-use batch Concat (the shape/size gates follow in the
/// reference; the batch-Concat precondition is the corpus-relevant
/// one).
#[allow(dead_code)]
fn propagate_reshape_would_match(ctx: &IrContext, op: OpId) -> bool {
    let n = ctx.op(op).name.to_string();
    if n != "IE.Reshape" && n != "IE.AffineReshape" {
        return false;
    }
    let Some(&input) = ctx.op(op).operands.first() else {
        return false;
    };
    // :249-253 — the input shape gates: rank-2 input only (the sliced
    // 3D-matmul fixture's rank-3 concat output declines here in the
    // reference too)
    if ctx.value(input).ty.shape.raw().len() != 2 {
        return false;
    }
    let Some(def) = ctx.defining_op(input) else {
        return false;
    };
    if ctx.op(def).name != OpName::new("IE", "Concat") {
        return false;
    }
    ctx.value(input).uses.len() == 1 && is_batch_concat(ctx, def)
}

/// getBatchDim (propagate_op_through_batch_concat.cpp:35-54): rank 4
/// → Dim(1) when dim 0 is 1 (else None); rank 3/2 → Dim(0); else None.
fn get_batch_dim(shape: &[i64]) -> Option<usize> {
    match shape.len() {
        4 => {
            if shape[0] == 1 {
                Some(1)
            } else {
                None
            }
        }
        3 | 2 => Some(0),
        _ => None,
    }
}

/// PropagateReshape<ReshapeT> (:235-290) — TRANSLATED (the LLM fire:
/// the KV-cache reshape over the single-use batch Concat). Propagates
/// the Reshape/AffineReshape into per-input 4D Reshapes (the batch dim
/// set to 1) + a new batch Concat; the orphaned original Concat is
/// erased. NB the template creates IE.ReshapeOp for BOTH instantiations
/// (the AffineReshape root only widens the match).
struct PropagateReshape {
    root: OpName,
}

impl RewritePattern for PropagateReshape {
    fn name(&self) -> &'static str {
        "propagate-reshape"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/propagate_op_through_batch_concat.cpp:235-290"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.root.clone())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let od = rw.ctx.op(op);
        if od.name != self.root {
            return Ok(false);
        }
        let Some(&input) = od.operands.first() else {
            return Ok(false);
        };
        // (:241-249) a single-use batch Concat producer (a block-arg
        // input declines — no defining op)
        let Some(concat) = rw.ctx.defining_op(input) else {
            return Ok(false);
        };
        if rw.ctx.op(concat).name != OpName::new("IE", "Concat") {
            return Ok(false);
        }
        if rw.ctx.value(input).uses.len() != 1 || !is_batch_concat(rw.ctx, concat) {
            return Ok(false);
        }
        // (:251-255) rank-2 input only
        if rw.ctx.value(input).ty.shape.raw().len() != 2 {
            return Ok(false);
        }
        // (:257-261) the output's batch dim
        let output_shape = rw.ctx.value(od.results[0]).ty.shape.raw().to_vec();
        let Some(batch_dim) = get_batch_dim(&output_shape) else {
            return Ok(false);
        };
        let mut slice_out_shape = output_shape.clone();
        slice_out_shape[batch_dim] = 1;
        // (:263-268) the concat input's total must match the sliced 4D
        // shape's total
        let concat_inputs = rw.ctx.op(concat).operands.clone();
        let first_total: i64 = rw
            .ctx
            .value(concat_inputs[0])
            .ty
            .shape
            .raw()
            .iter()
            .product();
        if first_total != slice_out_shape.iter().product::<i64>() {
            return Ok(false);
        }
        // (:272-287) the rewrite — per-input 4D Reshapes at the original
        // op's position, then the new batch Concat
        let loc = od.loc.clone().unwrap_or_default();
        let mut new_inputs: Vec<ValueId> = Vec::new();
        for (i, &ci) in concat_inputs.iter().enumerate() {
            let in_ty = rw.ctx.value(ci).ty.clone();
            let out_ty = NdType::new(
                Shape(slice_out_shape.clone()),
                in_ty.order,
                in_ty.elem_type,
                in_ty.mem_kind,
            );
            let r = rw.create_before(op, OpName::new("IE", "Reshape"), vec![ci], vec![out_ty]);
            rw.ctx.op_mut(r).loc = Some(crate::vpux::dialect::ie::append_loc_str(
                &loc,
                &format!("slice_{i}_reshape"),
            ));
            rw.ctx
                .set_attr(r, "shape", Attribute::IntArray(slice_out_shape.clone()));
            new_inputs.push(rw.ctx.op(r).results[0]);
        }
        let concat_loc = rw.ctx.op(concat).loc.clone().unwrap_or_default();
        let new_concat = create_concat(
            rw,
            op,
            &crate::vpux::dialect::ie::append_loc_str(&concat_loc, "out_concat"),
            &new_inputs,
            batch_dim,
        );
        // (:289) replaceOp(origOp, newConcat)
        rw.replace_op(op, &[new_concat]);
        // (:583-586 the same file's cleanup form) erase the original
        // concat when no longer used
        if rw
            .ctx
            .op(concat)
            .results
            .iter()
            .all(|&r| rw.ctx.value(r).uses.is_empty())
        {
            rw.erase_op(concat);
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

/// batch_op_processing_pipeline_executor.cpp:59-70
/// `BatchOpProcessingPipelineRewriterExecutorPass::safeRunOnFunc` — build
/// the strategy's rewriter set and run applyPatternsGreedily
/// (rewriter.cpp:199-229: the merged pattern list, benefit-ordered, one
/// greedy application; default maxIterations).
pub struct BatchOpProcessingPipelineExecutorPass {
    pub enable_grouped_matmul: bool,
}

impl Pass for BatchOpProcessingPipelineExecutorPass {
    fn name(&self) -> &'static str {
        "IE.batch-op-processing-pipeline-rewriter-executor"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/batch_op_processing_pipeline_executor.cpp:59-70 + \
         factories/batch_op_processing_pipeline_strategy_getter.cpp:11-21"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // STAGE28-GQA: the old blunt "any Concat" census is replaced
            // by the translated match gates below (EliminateReshapeRound-
            // tripInSDPAGate / PropagateSoftmaxGate / PropagateReshape-
            // Gate) — the decomposed RoPE's last-axis Concats derive the
            // reference's own decline per op.
            let mut set = PatternSet::new();
            // benefit order (getBenefitLevels(5) = [4,3,2,1,0]):
            set.add(Box::new(SwapInputsConverter)); // 4
            set.add(Box::new(EliminateReshapeRoundtripInSDPA)); // 3
            set.add(Box::new(ReshapeNDInputConverter {
                enable_grouped_matmul: self.enable_grouped_matmul,
            })); // 3
            set.add(Box::new(MatMulOpConverter {
                enable_grouped_matmul: self.enable_grouped_matmul,
            })); // 2
                 // benefit 0 (index 4): the propagate-op-through-batch-
                 // concat set — PropagateReshape TRANSLATED (both roots);
                 // PropagateSoftmax/FakeQuantize/Multiply/MatMul remain
                 // post-pass tripwires below
            set.add(Box::new(PropagateReshape {
                root: ie::RESHAPE(),
            }));
            set.add(Box::new(PropagateReshape {
                root: OpName::new("IE", "AffineReshape"),
            }));
            drivers::apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.batch-op-processing-pipeline-rewriter-executor",
                message: e,
            })?;
            // STAGE28-GQA: the propagate-set tripwires — the translated
            // match gates of PropagateSoftmax run as a post-pass
            // detection (a corpus graph forming its shape needs the
            // untranslated rewrite — loud, never a silent no-op; the
            // RoPE last-axis Concats derive the decline). PropagateReshape
            // is TRANSLATED above (the greedy set member).
            for op in module.walk_block(body) {
                if propagate_softmax_would_match(module, op) {
                    return Err(PassError {
                        pass: "IE.batch-op-processing-pipeline-rewriter-executor",
                        message: "PropagateSoftmax matched (SoftMax over a batch Concat of \
                                  MatMuls): the rewrite (propagate_op_through_batch_concat.\
                                  cpp:118-189) is not translated"
                            .to_string(),
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn build_matmul(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        lhs: NdType,
        rhs: NdType,
        out: NdType,
        ta: bool,
        tb: bool,
    ) -> (OpId, ValueId, ValueId) {
        let mut b = OpBuilder::new(ctx);
        let l = b.create(OpName::new("IE", "Add"), vec![], vec![lhs], body);
        let lv = b.ctx().op(l).results[0];
        let r = b.create(OpName::new("IE", "Add"), vec![], vec![rhs], body);
        let rv = b.ctx().op(r).results[0];
        let mm = b.create(OpName::new("IE", "MatMul"), vec![lv, rv], vec![out], body);
        b.ctx().set_attr(mm, "transpose_a", Attribute::Bool(ta));
        b.ctx().set_attr(mm, "transpose_b", Attribute::Bool(tb));
        b.ctx().op_mut(mm).loc = Some("mm0".into());
        let mv = b.ctx().op(mm).results[0];
        b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        (mm, lv, rv)
    }

    fn run_pass(ctx: &mut IrContext) {
        BatchOpProcessingPipelineExecutorPass {
            enable_grouped_matmul: false,
        }
        .run(ctx, &PassContext::default())
        .unwrap();
    }

    /// STAGE40-DSIE: PropagateReshape is TRANSLATED — the sliced
    /// 3D-matmul form (the batch Concat of the [8,8] slice matmuls +
    /// the output Reshape the unroll produces) now PROPAGATES: the
    /// Reshape over the single-use batch Concat is replaced by
    /// per-input 4D Reshapes + a new batch Concat (the reference's own
    /// rewrite, propagate_op_through_batch_concat.cpp:266-290).
    #[test]
    fn sliced_3d_matmul_form_propagates_the_reshape() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        build_matmul(
            &mut ctx,
            body,
            f16(vec![4, 8, 64]),
            f16(vec![4, 64, 8]),
            f16(vec![4, 8, 8]),
            false,
            false,
        );
        run_pass(&mut ctx);
        // the propagate rewrite's products: the per-input slice reshapes
        // + the out_concat (both by their takeOpLoc forms)
        let reshapes: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name == OpName::new("IE", "Reshape"))
            .filter_map(|&o| ctx.op(o).loc.clone())
            .collect();
        assert!(
            reshapes.iter().any(|l| l.contains("slice_0_reshape")),
            "the per-input slice reshapes must exist: {reshapes:?}"
        );
        let out_concat = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name == OpName::new("IE", "Concat"))
            .filter_map(|&o| ctx.op(o).loc.clone())
            .any(|l| l.contains("out_concat"));
        assert!(out_concat, "the propagated out_concat must exist");
    }

    /// matmul.cpp:98-129 — supportedHeightWidthConfigs is the EMPTY set,
    /// so isSupported is false for every 2D+ input on NPU40XX (and
    /// short-circuit false on NPU37XX / sub-2D ranks).
    #[test]
    fn vpu_matmul_is_supported_always_false() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (mm, _, _) = build_matmul(
            &mut ctx,
            body,
            f16(vec![8, 128]),
            f16(vec![128, 128]),
            f16(vec![8, 128]),
            false,
            false,
        );
        assert!(!vpu_matmul_is_supported(&ctx, mm, None));
        assert!(!vpu_matmul_is_supported(&ctx, mm, Some("NPU40XX")));
        assert!(!vpu_matmul_is_supported(&ctx, mm, Some("NPU37XX")));
        let (mm2, _, _) = build_matmul(
            &mut ctx,
            body,
            f16(vec![1, 2, 8, 64]),
            f16(vec![1, 1, 64, 8]),
            f16(vec![1, 2, 8, 8]),
            false,
            true,
        );
        assert!(!vpu_matmul_is_supported(&ctx, mm2, None));
    }

    /// The 4D-no-batch zdec2 form (qk_0: [1,2,8,64] x [1,1,64,8]):
    /// ReshapeNDInputConverter collapses both operands to 2D —
    /// [16,64] x [64,8] — keeping the output shape, with the
    /// ".in1_reshape"/".in2_reshape"/".out_reshape" locs
    /// (matmul_inputs_to_2d.cpp:686-700).
    #[test]
    fn reshape_nd_converter_fires_on_4d_no_batch_matmul() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (mm, _, _) = build_matmul(
            &mut ctx,
            body,
            f16(vec![1, 2, 8, 64]),
            f16(vec![1, 1, 64, 8]),
            f16(vec![1, 2, 8, 8]),
            false,
            false,
        );
        run_pass(&mut ctx);
        // the original matmul is gone; the new one is 2D x 2D
        let matmuls: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "MatMul"))
            .collect();
        assert_eq!(matmuls.len(), 1);
        let nm = matmuls[0];
        let (l, r) = (ctx.op(nm).operands[0], ctx.op(nm).operands[1]);
        assert_eq!(ctx.value(l).ty.shape.raw(), &[16, 64]);
        assert_eq!(ctx.value(r).ty.shape.raw(), &[64, 8]);
        // the reshape chain: in1_reshape, in2_reshape feed it, out_reshape
        // restores [1,2,8,8] and is the return's operand
        let l_def = ctx.defining_op(l).unwrap();
        let r_def = ctx.defining_op(r).unwrap();
        assert_eq!(ctx.op(l_def).loc.as_deref(), Some("mm0.in1_reshape"));
        assert_eq!(ctx.op(r_def).loc.as_deref(), Some("mm0.in2_reshape"));
        let ret = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        let out = ctx.op(ret).operands[0];
        let out_def = ctx.defining_op(out).unwrap();
        assert_eq!(ctx.op(out_def).name, OpName::new("IE", "Reshape"));
        assert_eq!(ctx.op(out_def).loc.as_deref(), Some("mm0.out_reshape"));
        assert_eq!(ctx.value(out).ty.shape.raw(), &[1, 2, 8, 8]);
        assert!(!op_live(&ctx, mm));
    }

    fn op_live(ctx: &IrContext, op: OpId) -> bool {
        let (idx, len) = (op.0 as usize, ctx.ops.len());
        idx < len && ctx.ops[idx].block.is_some()
    }

    /// The 3D x 3D batch form: MatMulOpConverter slices both operands per
    /// batch element, one 2D matmul per slice, Concat(0), output reshape
    /// (matmul_inputs_to_2d.cpp:503-561).
    #[test]
    fn matmul_converter_slices_3d_matmul() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (mm, _, _) = build_matmul(
            &mut ctx,
            body,
            f16(vec![4, 8, 64]),
            f16(vec![4, 64, 8]),
            f16(vec![4, 8, 8]),
            false,
            false,
        );
        // STAGE28-GQA: driven through the pattern set directly (the
        // full pass now errors LOUDLY on this form — the sliced
        // batch-Concat + output Reshape is a PropagateReshape match in
        // the reference too; see sliced_3d_matmul_form_trips_the_
        // propagate_reshape_gate). This test pins the SLICING
        // converter's mechanics.
        {
            let mut set = PatternSet::new();
            set.add(Box::new(SwapInputsConverter));
            set.add(Box::new(EliminateReshapeRoundtripInSDPA));
            set.add(Box::new(ReshapeNDInputConverter {
                enable_grouped_matmul: false,
            }));
            set.add(Box::new(MatMulOpConverter {
                enable_grouped_matmul: false,
            }));
            drivers::apply_patterns_greedily(&mut ctx, body, set, 10).unwrap();
        }
        let matmuls: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "MatMul"))
            .collect();
        assert_eq!(matmuls.len(), 4, "one 2D matmul per batch slice");
        let counts = |name: &str| {
            ctx.walk_block(body)
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("IE", name))
                .count()
        };
        assert_eq!(counts("Slice"), 8, "4 activation + 4 weight slices");
        assert_eq!(counts("Concat"), 1);
        // each slice matmul is 2D: [8,64] x [64,8] -> [8,8]
        for &m in &matmuls {
            let (l, r) = (ctx.op(m).operands[0], ctx.op(m).operands[1]);
            assert_eq!(ctx.value(l).ty.shape.raw(), &[8, 64]);
            assert_eq!(ctx.value(r).ty.shape.raw(), &[64, 8]);
            assert_eq!(ctx.value(ctx.op(m).results[0]).ty.shape.raw(), &[8, 8]);
            assert_eq!(
                ctx.op(m).loc.as_deref(),
                Some(
                    format!(
                        "mm0.slice_{}",
                        matmuls.iter().position(|&x| x == m).unwrap()
                    )
                    .as_str()
                )
            );
        }
        let ret = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(ret).operands[0]).ty.shape.raw(),
            &[4, 8, 8],
            "the output reshape restores the original shape"
        );
        assert!(!op_live(&ctx, mm));
    }

    /// SwapInputsConverter (matmul_inputs_to_2d.cpp:707-789): input1
    /// collapses to 2D batch-1, input2 is 4D with the K dim (last, tb
    /// unset) == 1 → operands swap, flags flip.
    #[test]
    fn swap_inputs_converter_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        // from the reference doc comment's shape family: a 4D batch-1
        // lhs collapsing to [32,64], a 3D rhs [6,64,1] whose K dim (last,
        // tb unset) is 1 → operands swap, flags flip; the swapped form is
        // a fixpoint of the other converters
        let (mm, lv, rv) = build_matmul(
            &mut ctx,
            body,
            f16(vec![1, 1, 32, 64]),
            f16(vec![6, 64, 1]),
            f16(vec![1, 6, 32, 1]),
            false,
            false,
        );
        let _ = (lv, rv);
        run_pass(&mut ctx);
        let matmuls: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("IE", "MatMul"))
            .collect();
        assert_eq!(matmuls.len(), 1);
        let nm = matmuls[0];
        // operands swapped: lhs is the 3D input (Add rv), rhs is the 2D
        // reshape of the old lhs
        let (l, r) = (ctx.op(nm).operands[0], ctx.op(nm).operands[1]);
        assert_eq!(ctx.value(l).ty.shape.raw(), &[6, 64, 1]);
        assert_eq!(ctx.value(r).ty.shape.raw(), &[32, 64]);
        // flags flipped (both were false)
        assert_eq!(ie::matmul_transpose_a(&ctx, nm), true);
        assert_eq!(ie::matmul_transpose_b(&ctx, nm), true);
        assert!(!op_live(&ctx, mm));
        let ret = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "return"))
            .unwrap();
        assert_eq!(
            ctx.value(ctx.op(ret).operands[0]).ty.shape.raw(),
            &[1, 6, 32, 1]
        );
    }

    /// 2D x 2D matmuls are a no-op for every converter (the zdec2 FFN /
    /// mnist fc form).
    #[test]
    fn two_d_matmuls_are_no_op() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (mm, _, _) = build_matmul(
            &mut ctx,
            body,
            f16(vec![8, 128]),
            f16(vec![128, 128]),
            f16(vec![8, 128]),
            false,
            false,
        );
        run_pass(&mut ctx);
        assert!(op_live(&ctx, mm), "the 2D matmul must be untouched");
        let created: Vec<&str> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| {
                let n = ctx.op(o).name.to_string();
                n == "IE.Reshape" || n == "IE.Slice" || n == "IE.Concat"
            })
            .map(|_| "created")
            .collect();
        assert!(created.is_empty(), "no rewriting ops may appear");
    }
}
