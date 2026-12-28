//! VPUIP.TileActShaveKernelTask — dialect/VPUIP/transforms/passes/
//! tile_act_shave_kernel_task.cpp (3372 l), the corpus-firing surface
//! 1:1: the SINGLE-CLUSTER `SwKernelRewriter` (:1407-1795) over the
//! non-distributed SW.Kernel ops.
//!
//! THE FORM (the pass doc comment, :1171-1183): each tilable 2-shave
//! activation SwKernel becomes ONE op whose operands are the per-tile
//! SubViews (inputs tile-major, then the output buffs tile-major) and
//! whose body carries ONE SwKernelRun PER TILE over the per-tile
//! block-arg slices (initSwKernel's tile layout, sw_utils.cpp:406-421
//! — the block args are [in0_t0, in1_t0, in0_t1, in1_t1, out_t0,
//! out_t1] and run t takes its inputs at [t*nIn ..] and its outputs at
//! [tileNum*nIn + t*nOut ..]); the original results are replaced by
//! ConcatView(per-tile results, origOutBuf).
//!
//! THE ZDEC2 FIRING SET (the golden's own exit IR,
//! zdec2-ConvertAsyncOpsToTasks-AFTER.ir): RoPE 4 ops -> 2 runs each
//! ([1,8,2,64] -> two [1,4,2,64] SubViews at C offsets 0/4; cos/sin
//! [1,1,8,32] -> [1,1,2,32] at H offset 0 per backInferRoPE), SoftMax
//! 2 -> 2 ([1,16,4,4]#NHCW -> two [1,16,2,4] at H offsets 0/2), Swish
//! 2 -> 2, Multiply 2 -> 2; Convert NOT tiled
//! (shouldConvertUseMultiShaves: 8 elements < the 8192 threshold).
//! The MemPermute SwKernels DECLINE (the reorder arm's
//! supportsPermuteDMA — the same gate ConvertToDMA later proves TRUE
//! by converting them).
//!
//! LOUD GAPS (none reaches the pass on the corpus): the
//! ClusterSwKernelRewriter (the distributed arm — no distributed
//! operand exists on this substrate), the IoDMA arm, the
//! balancing/layout PermuteCast-ShapeCast arms (single-cluster: hard
//! false), and the exotic per-kernel tile-dim/attr arms (mvn6,
//! grid_sample, scatter_elements_update, onehot, gru/lstm, topk,
//! gather*, interpolate, detection_output_sort, group_quant_correction,
//! nv12/i420) — each errors loudly by kernel name if it fires.

use crate::vpux::ir::types::ElemType;
use crate::vpux::ir::{Attribute, InsertPos, IrContext, NdType, OpId, OpName, Shape, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.TileActShaveKernelTask";

/// sw_utils.hpp:39-150.
const SW_KERNELS_SUPPORTING_TILING: &[&str] = &[
    "mvn1",
    "mvn1_sum",
    "mvn1_norm",
    "mvn6",
    "interpolate",
    "deformable_convolution",
    "activation_swish",
    "activation_gelu",
    "softmax",
    "log_softmax",
    "log_softmax_topk",
    "log_softmax_peak",
    "matmul",
    "activation_hswish",
    "activation_hardsigmoid",
    "convert",
    "activation_tanh",
    "topk",
    "gather",
    "gatherND",
    "gather_elements",
    "scatter_elements_update",
    "activation_sigmoid",
    "depth_to_space",
    "activation_clamp",
    "eltwise_add",
    "eltwise_sub",
    "eltwise_power",
    "eltwise_mul",
    "eltwise_mul_inner_bcst3",
    "eltwise_mul_quantized_output",
    "eltwise_div",
    "eltwise_min",
    "eltwise_max",
    "eltwise_greater",
    "eltwise_greater_equal",
    "eltwise_less",
    "eltwise_equal",
    "eltwise_not_equal",
    "eltwise_less_equal",
    "eltwise_select",
    "eltwise_and",
    "eltwise_logical_or",
    "eltwise_bitwise_or",
    "eltwise_bitwise_and",
    "eltwise_bitwise_not",
    "eltwise_bitwise_xor",
    "eltwise_bitwise_right_shift",
    "eltwise_bitwise_left_shift",
    "eltwise_squared_difference",
    "activation_sin",
    "activation_cos",
    "activation_exp",
    "activation_erfinv",
    "activation_abs",
    "activation_sign",
    "prelu_fp16",
    "normalize_l2",
    "normalize_l2_innermost",
    "lrn",
    "reduce_l1",
    "reduce_l2",
    "reduce_logical_and",
    "reduce_logical_or",
    "reduce_max",
    "reduce_mean",
    "reduce_min",
    "reduce_prod",
    "reduce_sum",
    "reduce_square",
    "gru_sequence",
    "gru_sequence_last_part",
    "activation_floor",
    "activation_ceil",
    "activation_log",
    "activation_sqrt",
    "fake_quantize",
    "detection_output_sort",
    "lstm_gates",
    "lstm_cell",
    "lstm_sequence",
    "lstm_dpu",
    "round_fp16",
    "accumulate",
    "populate_weight_table",
    "dequantize",
    "activation_mish",
    "dynamic_dequantize",
    "reverse",
    "reverse_sequence",
    "rms_norm",
    "rope",
    "rope_ilv",
    "rope_pairwise",
    "rope_pairwise_ilv",
    "sdpa",
    "random_uniform",
    "grid_sample",
    "roll",
    "reorder",
    "activation_negative",
    "activation_softplus",
    "eltwise_logical_not",
    "cum_sum",
    "attention",
    "flash_sdpa",
    "nv12_to_rgb",
    "i420_to_rgb",
    "activation_relu",
    "group_quant_correction",
    "onehot",
];

/// sw_utils.hpp:151-153.
const SW_KERNELS_SUPPORTING_STRIDE: &[&str] = &[
    "mvn1",
    "lstm_cell",
    "lstm_sequence",
    "lstm_dpu",
    "reorder",
    "attention",
    "flash_sdpa",
    "group_quant_correction",
];

/// sw_utils.hpp:206-210.
#[allow(dead_code)]
const SW_ACTIVATION_KERNELS: &[&str] = &[
    "activation_swish",
    "activation_gelu",
    "activation_hardsigmoid",
    "activation_tanh",
    "activation_sigmoid",
    "activation_clamp",
    "activation_abs",
    "activation_floor",
    "activation_sin",
    "activation_cos",
    "activation_exp",
    "hswish_fp16",
    "activation_erfinv",
    "prelu_fp16",
    "activation_mish",
    "activation_softplus",
    "activation_negative",
    "activation_relu",
];

/// sw_utils.hpp:253-295.
const SW_KERNELS_NEED_TILING_ALIGNMENT: &[&str] = &[
    "mvn1",
    "mvn6",
    "activation_swish",
    "activation_gelu",
    "softmax",
    "activation_hswish",
    "eltwise_mul",
    "eltwise_mul_inner_bcst3",
    "eltwise_mul_quantized_output",
    "activation_hardsigmoid",
    "convert",
    "activation_tanh",
    "activation_sigmoid",
    "activation_clamp",
    "eltwise_min",
    "eltwise_max",
    "eltwise_power",
    "activation_abs",
    "eltwise_div",
    "prelu_fp16",
    "normalize_l2",
    "normalize_l2_innermost",
    "eltwise_greater",
    "eltwise_less",
    "eltwise_sub",
    "eltwise_add",
    "activation_floor",
    "activation_log",
    "activation_sqrt",
    "fake_quantize",
    "eltwise_select",
    "activation_sin",
    "activation_cos",
    "activation_erfinv",
    "lstm_cell",
    "activation_mish",
    "eltwise_logical_not",
    "nv12_to_rgb",
    "i420_to_rgb",
    "activation_relu",
];

/// sw_utils.hpp:215-244 (the broadcast eltwise family — getSwKernel
/// TiledTypes' broadcast arm consumes it). The FULL list: the round-27
/// else-arm made the truncated head load-bearing on gqa (the
/// eltwise_greater kernel took the per-tile-copy form where the
/// reference's broadcast-filtered tiled types keep the SubView form).
const SW_KERNELS_WITH_BROADCAST_HEAD: &[&str] = &[
    "eltwise_mul",
    "eltwise_mul_inner_bcst3",
    "eltwise_mul_quantized_output",
    "eltwise_power",
    "eltwise_div",
    "eltwise_add",
    "eltwise_sub",
    "prelu_fp16",
    "eltwise_greater",
    "eltwise_greater_equal",
    "eltwise_less",
    "eltwise_less_equal",
    "eltwise_equal",
    "eltwise_not_equal",
    "eltwise_squared_difference",
    "eltwise_select",
    "eltwise_logical_or",
    "eltwise_bitwise_or",
    "eltwise_bitwise_and",
    "eltwise_bitwise_not",
    "eltwise_bitwise_xor",
    "eltwise_bitwise_right_shift",
    "eltwise_bitwise_left_shift",
    "eltwise_min",
    "eltwise_max",
    "eltwise_mod",
    "eltwise_floor_mod",
    "eltwise_logical_xor",
    "eltwise_and",
];

/// sw_utils.cpp:35.
const NPU40XX_SW_KERNEL_ADDRESS_ALIGNMENT: i64 = 32;
/// platform_resources.hpp:38.
const MAX_SHAVES_PER_TILE_2: i64 = 2;
/// VPU/utils/sw_utils.cpp:40.
const TILING_THRESHOLD_FOR_CONVERT: i64 = 8192;
/// VPU/utils/sw_utils.cpp (the widening-convert threshold).
const TILING_THRESHOLD_FOR_CONVERT_INT64: i64 = 2048;
/// sw_utils.hpp:250.
const SIGMOID_SW_KERNEL_TILING_THRESHOLD_BYTES: i64 = 4096;

/// One tile of a shape (core/tiling.hpp TileInfo).
#[derive(Clone, Debug)]
struct TileInfo {
    shape: Vec<i64>,
    offsets: Vec<i64>,
}

impl TileInfo {
    fn full(shape: &[i64]) -> TileInfo {
        TileInfo {
            shape: shape.to_vec(),
            offsets: vec![0; shape.len()],
        }
    }
}

/// The SwKernelRun ops of a SW.Kernel body, in body order.
fn runs_of(ctx: &IrContext, op: OpId) -> Vec<OpId> {
    let body = ctx.exec_body_block(op);
    ctx.block(body)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SwKernelRun")
        .collect()
}

/// The kernel ENTRY NAME (getSwKernelEntryNameOpt — sw_utils.cpp:
/// 436-455): the builtin func's `VPU.kernel_name` FIRST (the LAYER
/// name — for gqa's mask-aware softmax those differ: kernel_name
/// "softmax" vs kernel_entry "softmax_inner_mask_aware"), falling
/// back to `VPU.kernel_entry` only when kernel_name is absent (the
/// reference's own backward-compat arm, :447-450). GQA8 RECONCILE:
/// the kernel_entry-only read was the task.shave.range regression —
/// the softmax tiling gates keyed on "softmax_inner_match..." and
/// never fired (the generic tile dim tiled nothing; 19 SW tasks vs
/// the golden's 20); the same resolver rule update_sw_kernel_params
/// and tile_act_shave_kernel::kernel_name_of already carry.
fn kernel_entry_name(ctx: &IrContext, op: OpId) -> Option<String> {
    let Attribute::Str(kernel_fn) = ctx.get_attr(op, "kernel_function")? else {
        return None;
    };
    let func_name = kernel_fn.rsplit('@').next()?;
    for f in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(f);
        if d.name.dialect == "func" && d.name.op == "func" {
            if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name) {
                if let Some(name) = ctx.get_attr(f, "VPU.kernel_name").and_then(|a| a.as_str()) {
                    return Some(name.to_string());
                }
                return ctx
                    .get_attr(f, "VPU.kernel_entry")
                    .and_then(|a| a.as_str())
                    .map(str::to_string);
            }
        }
    }
    None
}

/// kernelArgsRange — the first run's `attrs` array.
fn kernel_args(ctx: &IrContext, op: OpId) -> Vec<Attribute> {
    let Some(run) = runs_of(ctx, op).first().copied() else {
        return Vec::new();
    };
    match ctx.get_attr(run, "attrs") {
        Some(Attribute::Array(arr)) => arr.clone(),
        _ => Vec::new(),
    }
}

fn kernel_args_int(ctx: &IrContext, op: OpId, idx: usize) -> Option<i64> {
    kernel_args(ctx, op).get(idx).and_then(|a| a.as_int())
}

/// convertKernelAxisToDim (:57-66): the kernel's REVERSE-mem-dim axis
/// back to the logical dim.
fn convert_kernel_axis_to_dim(ty: &NdType, kernel_axis: i64) -> i64 {
    let n_dims = ty.shape.rank() as i64;
    let pos = (n_dims - 1 - kernel_axis).max(0) as usize;
    ty.order.dim_at(pos).map(|d| d.ind()).unwrap_or(0)
}

/// getHighestNonAxisDimOfSwKernel (:135-152) — in MEM order, the
/// first dim with shape > 1 that is not the kernel axis dim.
fn highest_non_axis_dim(ctx: &IrContext, op: OpId, out_ty: &NdType) -> i64 {
    let kernel_axis = kernel_args_int(ctx, op, 0).unwrap_or(0);
    let excluded = convert_kernel_axis_to_dim(out_ty, kernel_axis);
    for pos in 0..out_ty.order.num_dims() {
        let d = out_ty.order.dim_at(pos).map(|d| d.ind()).unwrap_or(0);
        if out_ty.shape.raw()[d as usize] > 1 && d != excluded {
            return d;
        }
    }
    out_ty.order.dim_at(0).map(|d| d.ind()).unwrap_or(0)
}

/// isOpTileOverWidthDim (:554-563).
fn is_tile_over_width_dim(ctx: &IrContext, op: OpId) -> bool {
    let _out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let tile_dim = sw_kernel_tile_dim(ctx, op);
    tile_dim == 3 // Dims4D::Act::W
}

/// getSwKernelTileDim (:234-407), the corpus-reachable arms + the
/// generic tail; the exotic arms error loudly.
fn sw_kernel_tile_dim(ctx: &IrContext, op: OpId) -> i64 {
    let entry = kernel_entry_name(ctx, op).unwrap_or_default();
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    match entry.as_str() {
        "softmax" | "log_softmax" => {
            // (:250-255) the highest non-axis dim, gated by
            // hasOnlyOneOffset (vacuous true — no distributed
            // operand on this substrate)
            highest_non_axis_dim(ctx, op, &out_ty)
        }
        "reorder" => {
            // (:294-313) the tile dim = rank - 2 (H) — the sub-byte /
            // optimized-kernel preamble only adjusts on 37XX-class
            // sub-byte strides (doesPermuteHaveSubByteStride is FALSE
            // for the >= 8-bit corpus elements)
            (out_ty.shape.rank() - 2) as i64
        }
        "mvn1"
        | "interpolate"
        | "gru_sequence"
        | "gru_sequence_last_part"
        | "lstm_gates"
        | "grid_sample"
        | "scatter_elements_update"
        | "onehot"
        | "group_quant_correction"
        | "cum_sum"
        | "mvn1_sum"
        | "mvn6"
        | "lstm_cell"
        | "lstm_sequence"
        | "lstm_dpu"
        | "roll"
        | "topk"
        | "gather"
        | "gatherND"
        | "gather_elements" => {
            unreachable!(
                "the '{entry}' tile-dim arm is gated out loudly in \
                 does_sw_kernel_support_tiling before this point"
            )
        }
        _ => generic_tile_dim(&out_ty),
    }
}

/// The generic tail (:371-406): the highest non-trivial dim
/// (isHighestDimTilingPerformant's activation arm and the distributed
/// arms collapse to the same dim on this substrate — no distributed
/// operand exists).
fn generic_tile_dim(out_ty: &NdType) -> i64 {
    crate::vpux::ir::types::get_highest_non_trivial_dim(&out_ty.shape, &out_ty.order)
        .map(|d| d.ind())
        .unwrap_or(0)
}

/// getSwKernelTiledTypes (:2409-2586), the corpus-reachable arms.
fn tiled_types(ctx: &IrContext, op: OpId, tile_dim: i64) -> Vec<NdType> {
    let entry = kernel_entry_name(ctx, op).unwrap_or_default();
    let d = ctx.op(op);
    let inputs: Vec<NdType> = input_operands(ctx, op)
        .iter()
        .map(|&v| ctx.value(v).ty.clone())
        .collect();
    let outputs: Vec<NdType> = d.results.iter().map(|&r| ctx.value(r).ty.clone()).collect();
    if entry == "rope"
        || entry == "rope_ilv"
        || entry == "rope_pairwise"
        || entry == "rope_pairwise_ilv"
    {
        // (:2520-2540) cos/sin tile with the input only when their
        // tile-dim extent matches the input's
        let in_ty = inputs[0].clone();
        let mut tys = vec![in_ty.clone()];
        for t in [&inputs[1], &inputs[2]] {
            if t.shape.raw()[tile_dim as usize] == in_ty.shape.raw()[tile_dim as usize] {
                tys.push(t.clone());
            }
        }
        tys.extend(outputs);
        tys
    } else if SW_KERNELS_WITH_BROADCAST_HEAD.contains(&entry.as_str()) {
        // (:2462-2476) only the non-broadcast inputs + the outputs
        let out_shape = outputs[0].shape.raw();
        let mut tys: Vec<NdType> = inputs
            .iter()
            .filter(|t| t.shape.raw() == out_shape)
            .cloned()
            .collect();
        tys.extend(outputs);
        tys
    } else {
        // (:2573-2584) the default: all inputs and outputs
        let mut tys = inputs;
        tys.extend(outputs);
        tys
    }
}

/// doesSwKernelSupportTiling (:575-880), the corpus-reachable arms.
fn does_sw_kernel_support_tiling(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let entry = kernel_entry_name(ctx, op).unwrap_or_default();
    let loud = |what: &str| -> PassError {
        PassError {
            pass: PASS,
            message: format!(
                "SW.Kernel with entry '{entry}' at '{:?}' — the {what} arm of \
                 TileActShaveKernelTask is not translated \
                 (tile_act_shave_kernel_task.cpp)",
                ctx.op(op).loc
            ),
        }
    };
    // (hasUngroupedBoundedBuffers — no bounded buffers on this
    // substrate; the dynamic-tiling gate is vacuous)
    // the multi-output shape check (:615-635)
    let d = ctx.op(op);
    let input_list = input_operands(ctx, op);
    let output_buffs = output_buff_operands(ctx, op);
    let pure_outputs: Vec<NdType> = output_buffs
        .iter()
        .filter(|&&b| !input_list.contains(&b))
        .map(|&b| ctx.value(b).ty.clone())
        .collect();
    let all_equal = pure_outputs
        .first()
        .map(|t| pure_outputs.iter().all(|o| o.shape.raw() == t.shape.raw()))
        .unwrap_or(true);
    if !matches!(
        entry.as_str(),
        "gru_sequence"
            | "gru_sequence_last_part"
            | "lstm_sequence"
            | "lstm_dpu"
            | "log_softmax_topk"
            | "log_softmax_peak"
    ) && (pure_outputs.len() > 2 || !all_equal)
    {
        return Ok(false);
    }
    if !SW_KERNELS_SUPPORTING_TILING.contains(&entry.as_str()) {
        return Ok(false);
    }
    // hasNon4DOutputShape (:641-646)
    let rank4 = d.results.iter().all(|&r| ctx.value(r).ty.shape.rank() == 4);
    if !rank4 && entry != "gather" && entry != "gru_sequence" && entry != "gru_sequence_last_part" {
        return Ok(false);
    }
    match entry.as_str() {
        "convert" => {
            // (:670-675) VPU::shouldConvertUseMultiShaves
            // (VPU/utils/sw_utils.cpp:2350-2377)
            let in_ty = ctx.value(input_list[0]).ty.clone();
            let out_ty = ctx.value(d.results[0]).ty.clone();
            let is_i64 = |t: &NdType| matches!(t.elem_type, ElemType::I64 | ElemType::U64);
            if is_i64(&in_ty) {
                return Ok(true);
            }
            let total = in_ty.shape.total_size().unwrap_or(0);
            return Ok(if is_i64(&out_ty) {
                total >= TILING_THRESHOLD_FOR_CONVERT_INT64
            } else {
                total >= TILING_THRESHOLD_FOR_CONVERT
            });
        }
        "softmax" | "log_softmax" => {
            // (:665-669)
            let out_ty = ctx.value(d.results[0]).ty.clone();
            let highest = highest_non_axis_dim(ctx, op, &out_ty);
            let kernel_axis = kernel_args_int(ctx, op, 0).unwrap_or(0);
            if convert_kernel_axis_to_dim(&out_ty, kernel_axis) == highest {
                return Ok(false);
            }
        }
        "activation_sigmoid" => {
            // (:737-743) E#92211
            let in_ty = ctx.value(input_list[0]).ty.clone();
            let size = in_ty.total_size_bits() / 8;
            if size < SIGMOID_SW_KERNEL_TILING_THRESHOLD_BYTES {
                return Ok(false);
            }
        }
        "eltwise_mul"
        | "eltwise_mul_inner_bcst3"
        | "eltwise_mul_quantized_output"
        | "eltwise_select" => {
            // (:779-787)
            let out_ty = ctx.value(d.results[0]).ty.clone();
            let size = out_ty.total_size_bits() / 8;
            if size < 1024 {
                return Ok(false);
            }
        }
        "rms_norm" | "rope" | "rope_ilv" | "rope_pairwise" | "rope_pairwise_ilv" | "sdpa" => {
            // (:788-793)
            if is_tile_over_width_dim(ctx, op) {
                return Ok(false);
            }
        }
        "reorder" => {
            // (:836-855) the MemPermute declination:
            // supportsWeightsPermutationFusion requires arch >
            // NPU40XX (convert_to_dma_utils.cpp:189 — FALSE here);
            // supportsPermuteDMA = isBeneficialForUsingPermuteDMA
            let in_ty = ctx.value(input_list[0]).ty.clone();
            let out_ty = ctx.value(d.results[0]).ty.clone();
            let perm = mem_perm_of_sw_kernel(ctx, op);
            if let Some(perm) = perm {
                if crate::vpux::backend::vpux_ip::convert_to_dma::is_beneficial_for_using_permute_dma(
                    &in_ty, &out_ty, &perm,
                ) {
                    return Ok(false);
                }
            }
        }
        "depth_to_space" => Err(loud("DepthToSpace/ConvertToDMA"))?,
        "mvn1"
        | "mvn1_sum"
        | "mvn6"
        | "topk"
        | "gather"
        | "gatherND"
        | "gather_elements"
        | "scatter_elements_update"
        | "normalize_l2"
        | "normalize_l2_innermost"
        | "lrn"
        | "gru_sequence"
        | "gru_sequence_last_part"
        | "lstm_gates"
        | "random_uniform"
        | "dynamic_dequantize"
        | "reverse"
        | "reverse_sequence"
        | "roll"
        | "nv12_to_rgb"
        | "i420_to_rgb" => Err(loud("per-kernel gate"))?,
        _ => {}
    }
    Ok(true)
}

/// getMemPermFromSwKernel (the convert_to_dma twin — the FIRST run's
/// attrs[0] reversed permutation through correctPermutation).
fn mem_perm_of_sw_kernel(ctx: &IrContext, op: OpId) -> Option<Vec<i64>> {
    let args = kernel_args(ctx, op);
    let rev = match args.first() {
        Some(Attribute::IntArray(rev)) => rev.clone(),
        _ => return None,
    };
    let n = rev.len() as i64;
    let mut orig = vec![0i64; rev.len()];
    for src_ind in 0..n {
        let rev_src_ind = n - 1 - src_ind;
        let rev_dst_ind = rev[rev_src_ind as usize];
        orig[src_ind as usize] = n - 1 - rev_dst_ind;
    }
    Some(orig)
}

/// needInsertSubviewOnly (:1332-1386), the single-cluster form.
fn need_insert_subview_only(ctx: &IrContext, op: OpId) -> bool {
    let entry = kernel_entry_name(ctx, op).unwrap_or_default();
    match entry.as_str() {
        "gather" | "topk" => false, // (the arms are loud gaps — none
        // reaches the pass on the corpus)
        "flash_sdpa" | "gated_delta_net" => true,
        "nv12_to_rgb" | "i420_to_rgb" => false,
        _ => {
            let tile_dim = sw_kernel_tile_dim(ctx, op);
            let is_split_on_highest = |t: &NdType| {
                crate::vpux::ir::types::get_highest_non_trivial_dim(&t.shape, &t.order)
                    .map(|d| d.ind())
                    .unwrap_or(0)
                    == tile_dim
                    || t.shape.total_size().unwrap_or(0) == 1
            };
            let contiguous = tiled_types(ctx, op, tile_dim)
                .iter()
                .all(is_split_on_highest);
            if contiguous {
                return true;
            }
            // isStridedDataAccessSupported (sw_utils.cpp:543-553)
            entry == "softmax" || SW_KERNELS_SUPPORTING_STRIDE.contains(&entry.as_str())
        }
    }
}

/// divideTileSizeAndInterval (core/tiling.cpp:95-131) — BOTH arms.
/// The no-alignment arm distributes the remainder across the FIRST
/// tiles; the ALIGNED arm (:99-111) rounds the N-1 leading tiles UP
/// to the alignment and admits an unaligned LAST tile — the
/// mlp int4-K-split K-half class (the LLM Swish/Multiply [1,1,1,8960]
/// f16, tile dim W stride 1, NPU40XX 32-B shave address alignment =>
/// alignmentVal 16, giving the reference's two [1,4480] halves at
/// offsets 0/4480).
fn divide_tile_size(shape_val: i64, divisor: i64, alignment_val: i64) -> Option<(i64, i64, usize)> {
    if shape_val < divisor {
        return None;
    }
    if alignment_val > 1 {
        // (:102-106) tileSize = alignValUp(divUp(shapeVal, divisor), align)
        let tile_size = div_up(div_up(shape_val, divisor), alignment_val) * alignment_val;
        let remainder_tile_size = shape_val - tile_size * (divisor - 1);
        if remainder_tile_size <= 0 {
            return None;
        }
        Some((tile_size, remainder_tile_size, (divisor - 1) as usize))
    } else {
        let tile_size = shape_val / divisor;
        let mut remainder = shape_val % divisor;
        if remainder != 0 {
            let interval = remainder as usize;
            remainder = tile_size;
            Some((tile_size + 1, remainder, interval))
        } else {
            Some((tile_size, remainder, divisor as usize))
        }
    }
}

fn div_up(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

/// fillDividedTiles over ONE tiled dim (divisors all 1 except
/// divisors[tile_dim]) — divideTiles (core/tiling.cpp:153-195), the
/// single-dim specialization, alignment carried on the tile dim only
/// (the reference's alignment array is neutral on every other dim).
fn fill_divided_tiles(
    shape: &[i64],
    tile_dim: i64,
    max_tiles: i64,
    alignment_val: i64,
) -> Option<Vec<TileInfo>> {
    let divisor = max_tiles.min(shape[tile_dim as usize]);
    let (tile_size, remainder_size, interval) =
        divide_tile_size(shape[tile_dim as usize], divisor, alignment_val)?;
    let mut tiles = Vec::with_capacity(divisor as usize);
    let mut offset = 0i64;
    for tile_index in 0..divisor {
        let tile_shape = if (tile_index as usize) < interval {
            tile_size
        } else {
            remainder_size
        };
        let mut t = TileInfo::full(shape);
        t.shape[tile_dim as usize] = tile_shape;
        t.offsets[tile_dim as usize] = offset;
        offset += tile_shape;
        tiles.push(t);
    }
    Some(tiles)
}

/// getSwKernelOutputTiling (:896-1025), the corpus-reachable arms: the
/// 32-B address alignment resolves as alignmentVal == 1 on every
/// corpus kernel (byteStrideOnTilingDim is a multiple of
/// bitsPerAddrAlign/elemSizeBits for every f16 corpus tensor) and as
/// 16 on the LLM's stride-1 f16 W-dim activations (the K-half class);
/// the depth_to_space/nv12/reorder/group_quant arms are loud gaps that
/// never fire).
fn sw_kernel_output_tiling(
    ctx: &IrContext,
    op: OpId,
    insert_subview: bool,
) -> Option<Vec<TileInfo>> {
    let entry = kernel_entry_name(ctx, op).unwrap_or_default();
    if matches!(
        entry.as_str(),
        "lstm_sequence" | "attention" | "flash_sdpa" | "gated_delta_net"
    ) {
        // (:899-913) the full-output-tile-per-shave arm — not
        // translated (loud)
        unreachable!(
            "the '{entry}' full-tile output form is not translated \
             (tile_act_shave_kernel_task.cpp:899-913)"
        );
    }
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let shape = out_ty.shape.raw().to_vec();
    let tile_dim = sw_kernel_tile_dim(ctx, op);
    // the byte-addressable sub-byte guard (:932-939) — 1 for every
    // >= 8-bit element type (core/tiling.cpp:3233-3238)
    let byte_addressable_alignment: i64 = 1;
    let n_tiles = MAX_SHAVES_PER_TILE_2.min(shape[tile_dim as usize]);
    if n_tiles > 1 && byte_addressable_alignment > 1 {
        if byte_addressable_alignment >= shape[tile_dim as usize] {
            return None;
        }
    }
    // the insertSubview address-alignment arm (:984-1022)
    let alignment_val = if insert_subview {
        let entry = kernel_entry_name(ctx, op).unwrap_or_default();
        let addr_align = if SW_KERNELS_NEED_TILING_ALIGNMENT.contains(&entry.as_str()) {
            NPU40XX_SW_KERNEL_ADDRESS_ALIGNMENT
        } else {
            1
        };
        let elem_bits = out_ty.elem_type.bit_width() as i64;
        // byteStrideOnTilingDim — the type's stride on the tile dim
        // (elements; the compact strides when the type carries none)
        let strides_elems: Vec<i64> = out_ty
            .get_strides()
            .iter()
            .map(|&b| b / elem_bits.max(1))
            .collect();
        let byte_stride_on_tiling_dim = strides_elems.get(tile_dim as usize).copied().unwrap_or(1);
        let bits_per_addr_align = addr_align * 8;
        let denom = bits_per_addr_align / elem_bits.max(1);
        let addr_alignment_val = if denom > 0 {
            lcm(byte_stride_on_tiling_dim, denom) / byte_stride_on_tiling_dim
        } else {
            0
        };
        let mut alignment_val = byte_addressable_alignment;
        if addr_alignment_val > 0 && addr_alignment_val < shape[tile_dim as usize] {
            alignment_val = lcm(alignment_val, addr_alignment_val);
        }
        // (:1018-1023) the alignment rides the fillDividedTiles
        // optionalAlignment — the ALIGNED split arm (core/tiling.cpp:
        // 99-111), landed for the mlp int4-K-split K-half class (the
        // LLM Swish/Multiply 8960-wide f16 halves)
        alignment_val
    } else {
        1
    };
    let tiles = fill_divided_tiles(&shape, tile_dim, MAX_SHAVES_PER_TILE_2, alignment_val)?;
    if tiles.len() == 1 {
        return None;
    }
    Some(tiles)
}

fn lcm(a: i64, b: i64) -> i64 {
    let g = gcd(a.abs(), b.abs());
    if g == 0 {
        0
    } else {
        (a / g) * b
    }
}
fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// backInferSwKernelInputTile (:2219-2294), the RoPE arm + the
/// generic broadcast-aware tail.
fn back_infer_input_tiles(ctx: &IrContext, op: OpId, out_tiles: &[TileInfo]) -> Vec<Vec<TileInfo>> {
    let entry = kernel_entry_name(ctx, op).unwrap_or_default();
    let inputs = input_operands(ctx, op);
    out_tiles
        .iter()
        .map(|out_tile| {
            if entry == "rope"
                || entry == "rope_ilv"
                || entry == "rope_pairwise"
                || entry == "rope_pairwise_ilv"
            {
                // backInferRoPESwKernelInputTile (sw_utils.cpp:901-950)
                let in_tile = out_tile.clone();
                let cos_shape = ctx.value(inputs[1]).ty.shape.raw().to_vec();
                let sin_shape = ctx.value(inputs[2]).ty.shape.raw().to_vec();
                let mut cos_tile = TileInfo::full(&cos_shape);
                let mut sin_tile = TileInfo::full(&sin_shape);
                if cos_tile.shape[1] > 1 {
                    if cos_tile.shape[2] != in_tile.shape[2]
                        || cos_tile.shape[3] != in_tile.shape[3]
                    {
                        cos_tile.shape[1] = in_tile.shape[1];
                        sin_tile.shape[1] = in_tile.shape[1];
                        sin_tile.offsets[1] = in_tile.offsets[1];
                        cos_tile.offsets[1] = in_tile.offsets[1];
                    } else {
                        cos_tile = in_tile.clone();
                        sin_tile = in_tile.clone();
                    }
                } else {
                    if cos_tile.shape[2] > 1 {
                        cos_tile.shape[2] = in_tile.shape[2];
                        sin_tile.shape[2] = in_tile.shape[2];
                        sin_tile.offsets[2] = in_tile.offsets[2];
                        cos_tile.offsets[2] = in_tile.offsets[2];
                    }
                    if cos_tile.shape[0] > 1 {
                        cos_tile.shape[0] = in_tile.shape[0];
                        sin_tile.shape[0] = in_tile.shape[0];
                        sin_tile.offsets[0] = in_tile.offsets[0];
                        cos_tile.offsets[0] = in_tile.offsets[0];
                    }
                }
                vec![in_tile, cos_tile, sin_tile]
            } else {
                // (:2281-2293) the generic tail with the broadcast
                // handling: a size-1 input dim stays 1 at offset 0
                inputs
                    .iter()
                    .map(|&v| {
                        let cur_shape = ctx.value(v).ty.shape.raw();
                        let mut cur = out_tile.clone();
                        for ind in 0..cur_shape.len() {
                            if cur_shape[ind] == 1 {
                                cur.shape[ind] = 1;
                                cur.offsets[ind] = 0;
                            }
                        }
                        cur
                    })
                    .collect()
            }
        })
        .collect()
}

/// The SW.Kernel operand split (AttrSizedOperandSegments,
/// ops.td:1135): inputs ++ output_buffs.
fn input_operands(ctx: &IrContext, op: OpId) -> Vec<ValueId> {
    let n_out = ctx.op(op).results.len();
    let ops = ctx.op(op).operands.clone();
    ops[..ops.len() - n_out].to_vec()
}
fn output_buff_operands(ctx: &IrContext, op: OpId) -> Vec<ValueId> {
    let n_out = ctx.op(op).results.len();
    let ops = ctx.op(op).operands.clone();
    ops[ops.len() - n_out..].to_vec()
}

/// VPUIP::SubViewOp::create over a buffer — the result KEEPS the
/// source's strides (the same inferReturnType judgment the substrate's
/// other SubView creators record).
fn create_sub_view(
    ctx: &mut IrContext,
    anchor: OpId,
    buffer: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let src_ty = ctx.value(buffer).ty.clone();
    let mut sub_ty = NdType::new(
        Shape::new(sizes.to_vec()),
        src_ty.order,
        src_ty.elem_type,
        src_ty.mem_kind,
    );
    sub_ty.strides = Some(src_ty.get_strides());
    // subview.cpp:447-449 — VPUIP::SubViewOp::fold's identity arm
    // (`getSource().getType() == getResult().getType()` => the source):
    // in the reference the greedy driver folds the freshly created
    // identity views in the same pattern application — the broadcast
    // [1,1,1,1] operand of a tiled eltwise stays WHOLE (the posids
    // SubView 4-vs-6 owner; the wrap dump's own form). Applied at the
    // creation site — the exact point the reference's fold fires. The
    // type equality is the zero-offset full-size condition (this
    // substrate encodes the source's derived strides as None, so a
    // literal NdType == would never see the identity the reference's
    // MLIR memref comparison sees).
    if offsets.iter().all(|&o| o == 0) && sizes == src_ty.shape.raw() {
        return buffer;
    }
    let sv = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SubView"),
        vec![buffer],
        vec![sub_ty],
        ctx.op(anchor).loc.clone(),
        InsertPos::Before(anchor),
    );
    ctx.set_attr(sv, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    ctx.set_attr(sv, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    ctx.op(sv).results[0]
}

/// The loc-explicit form of `create_sub_view` — the else-arm products
/// carry the C++ `operand.getLoc()` / `newSwKernelOp->getLoc()` stamps
/// (Value::getLoc = the defining op's loc), not the kernel anchor's.
fn create_sub_view_loc(
    ctx: &mut IrContext,
    anchor: OpId,
    loc: Option<String>,
    buffer: ValueId,
    offsets: &[i64],
    sizes: &[i64],
) -> ValueId {
    let src_ty = ctx.value(buffer).ty.clone();
    // subview.cpp:447-449 — the identity fold (see create_sub_view)
    if offsets.iter().all(|&o| o == 0) && sizes == src_ty.shape.raw() {
        return buffer;
    }
    let mut sub_ty = NdType::new(
        Shape::new(sizes.to_vec()),
        src_ty.order,
        src_ty.elem_type,
        src_ty.mem_kind,
    );
    sub_ty.strides = Some(src_ty.get_strides());
    let sv = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SubView"),
        vec![buffer],
        vec![sub_ty],
        loc,
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(sv, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    ctx.set_attr(sv, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    ctx.op(sv).results[0]
}

/// SwKernelRewriter::checkTilePattern (:1465-1515) — the
/// single-cluster form. The distributed-operand gate is vacuous on
/// this substrate (no distributed types); `insertSubview`
/// short-circuits TRUE; the else-arm CMX cost check (:1483-1515)
/// gates the copy-inserting rewrite: per out tile, every input's
/// ORIGINAL alloc size plus its per-tile copy size must fit the CMX,
/// every output's ORIGINAL alloc size plus its per-tile copy size
/// must fit, and the tiled kernel's own accumulated buffer
/// requirement must fit.
fn check_tile_pattern(
    ctx: &IrContext,
    op: OpId,
    insert_subview: bool,
    out_tiles: &[TileInfo],
    in_tiles: &[Vec<TileInfo>],
) -> bool {
    if insert_subview {
        return true;
    }
    // VPU::getTotalCMXSize (attributes.cpp:147-160) — the NPU40XX
    // per-cluster CMX (optimize_copies.rs' pinned value)
    const TOTAL_CMX_SIZE: i64 = 1_471_472;
    let alloc_size = |ty: &NdType| -> i64 { ty.total_size_bits() / 8 };
    let inputs = input_operands(ctx, op);
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let alloc_cmx_for_out_tiles = alloc_size(&out_ty);
    let mut required_cmx: i64 = 0;
    for (out_index, _) in out_tiles.iter().enumerate() {
        for (index, &input) in inputs.iter().enumerate() {
            // getNewTiledAllocSize(input, inTiles.tiles[index].shape)
            let mut tiled_ty = ctx.value(input).ty.clone();
            tiled_ty.shape = Shape::new(in_tiles[out_index][index].shape.to_vec());
            let new_input_required = alloc_size(&tiled_ty);
            // allocCMXSizeForInTile — the ORIGINAL input's alloc size
            let in_ty = ctx.value(input).ty.clone();
            if alloc_size(&in_ty) + new_input_required > TOTAL_CMX_SIZE {
                return false;
            }
            required_cmx += new_input_required;
        }
        // getNewTiledAllocSize(result0, outTiles[outIndex].shape)
        let mut tiled_out = out_ty.clone();
        tiled_out.shape = Shape::new(out_tiles[out_index].shape.to_vec());
        let new_output_required = alloc_size(&tiled_out);
        if alloc_cmx_for_out_tiles + new_output_required > TOTAL_CMX_SIZE {
            return false;
        }
        required_cmx += new_output_required;
    }
    required_cmx <= TOTAL_CMX_SIZE
}

pub struct TileActShaveKernelTaskPass;

impl Pass for TileActShaveKernelTaskPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/tile_act_shave_kernel_task.cpp:3345-3362"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // safeRunOnFunc (:3345-3362): the SHAVE_ACT sub-executor count
        // on the NPU40XX golden config = MAX_SHAVES_PER_TILE_2
        // (attributes.cpp:182 — the single-cluster executor)
        let candidates: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SW.Kernel")
            .collect();
        for op in candidates {
            rewrite_sw_kernel(ctx, op)?;
        }
        Ok(())
    }
}

/// SwKernelRewriterBase::matchAndRewrite (:1184-1330) — the
/// single-cluster SwKernelRewriter form.
fn rewrite_sw_kernel(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    // (:1187-1191) already tiled
    if runs_of(ctx, op).len() > 1 {
        return Ok(());
    }
    // (isIoDmaSwKernel :1193 — the corpus kernels are not IO-DMA;
    // the arm's run-count duplication is a loud gap)
    if !does_sw_kernel_support_tiling(ctx, op)? {
        return Ok(());
    }
    let insert_subview = need_insert_subview_only(ctx, op);
    let Some(out_tiles) = sw_kernel_output_tiling(ctx, op, insert_subview) else {
        return Ok(());
    };
    let in_tiles = back_infer_input_tiles(ctx, op, &out_tiles);
    // (checkTilePattern :1465-1515 — the distributed-operand gate is
    // vacuous on this substrate; insertSubview short-circuits TRUE;
    // the else-arm CMX cost check gates the copy-inserting form)
    if !check_tile_pattern(ctx, op, insert_subview, &out_tiles, &in_tiles) {
        return Ok(());
    }
    let tile_num = out_tiles.len();

    let inputs = input_operands(ctx, op);
    let out_buffs = output_buff_operands(ctx, op);
    let kernel_function = ctx
        .get_attr(op, "kernel_function")
        .map(|a| match a {
            Attribute::Str(s) => s.clone(),
            _ => String::new(),
        })
        .unwrap_or_default();
    let loc = ctx.op(op).loc.clone();
    let orig_run_attrs = kernel_args(ctx, op);

    // (:1298-1300) sharedInputOutputBuffs — the out buffs that are
    // also inputs (the in-place kernels)
    let shared: Vec<ValueId> = out_buffs
        .iter()
        .copied()
        .filter(|&b| inputs.contains(&b))
        .collect();
    // (:1704-1708) the ORIGINAL input defining ops, collected before
    // the rewrite for the use-empty erasure at :1772-1776
    let orig_input_ops: Vec<OpId> = inputs
        .iter()
        .filter_map(|&v| ctx.defining_op(v))
        .filter(|&d| d != op)
        .collect();

    // (:1302-1315) the per-tile operand lists — createNewInputs
    // (:1547-1599) + createNewOutBuffs (:1613-1667)
    let mut new_inputs: Vec<ValueId> = Vec::new();
    let mut new_out_buffs: Vec<ValueId> = Vec::new();
    let mut operand_mapping: Vec<(ValueId, Vec<ValueId>)> = Vec::new();
    for t in 0..tile_num {
        for (idx, &v) in inputs.iter().enumerate() {
            let tile = &in_tiles[t][idx];
            let is_alloc = matches!(
                ctx.defining_op(v),
                Some(d) if ctx.op(d).name.dialect == "memref" && ctx.op(d).name.op == "alloc"
            );
            if insert_subview || is_alloc {
                // (:1561-1564) the insertSubview form: SubView the
                // operand itself
                new_inputs.push(create_sub_view(ctx, op, v, &tile.offsets, &tile.shape));
            } else {
                // (:1566-1597) "If there is a CopyOp, create new
                // CopyOps to replace it" — the input's defining
                // CopyOp is looked THROUGH: the SubView lands on the
                // copy's INPUT (the DDR source), a fresh per-tile
                // alloc is created, and a per-tile Copy marshals the
                // tile into it (the reference's per-half DDR reads —
                // the LFM q/k RMS class)
                if std::env::var("ZEOLITE_DEBUG_TILE_ELSE").is_ok() {
                    eprintln!(
                        "tile-else: entry={:?} tile#{t} input#{idx} shape={:?} def={:?}",
                        kernel_entry_name(ctx, op),
                        ctx.value(v).ty.shape.raw(),
                        ctx.defining_op(v).map(|d| ctx.op(d).name.to_string())
                    );
                }
                let src = match ctx.defining_op(v) {
                    Some(d) if ctx.op(d).name.dialect == "VPUIP" && ctx.op(d).name.op == "Copy" => {
                        ctx.op(d).operands[0]
                    }
                    _ => v,
                };
                let v_loc = ctx.defining_op(v).map(|d| ctx.op(d).loc.clone()).flatten();
                let sub =
                    create_sub_view_loc(ctx, op, v_loc.clone(), src, &tile.offsets, &tile.shape);
                let mut alloc_ty = ctx.value(v).ty.clone();
                alloc_ty.shape = crate::vpux::ir::Shape::new(tile.shape.to_vec());
                alloc_ty.strides = None;
                let alloc = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("memref", "alloc"),
                    vec![],
                    vec![alloc_ty.clone()],
                    v_loc.clone(),
                    crate::vpux::ir::InsertPos::Before(op),
                );
                let alloc_res = ctx.op(alloc).results[0];
                let copy = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "Copy"),
                    vec![sub, alloc_res],
                    vec![alloc_ty],
                    v_loc,
                    crate::vpux::ir::InsertPos::Before(op),
                );
                new_inputs.push(ctx.op(copy).results[0]);
            }
            if !operand_mapping.iter().any(|(k, _)| *k == v) {
                operand_mapping.push((v, Vec::new()));
            }
            operand_mapping
                .iter_mut()
                .find(|(k, _)| *k == v)
                .unwrap()
                .1
                .push(*new_inputs.last().unwrap());
        }
        for &b in out_buffs.iter() {
            // (:1639-1643) a shared in/out buff reuses the tile's own
            // new input
            if shared.contains(&b) {
                let reuse = operand_mapping
                    .iter()
                    .find(|(k, _)| *k == b)
                    .and_then(|(_, vs)| vs.get(t).copied());
                if let Some(r) = reuse {
                    new_out_buffs.push(r);
                    continue;
                }
            }
            let tile = &out_tiles[t];
            if insert_subview {
                // (:1654-1656) SubView the original out buff
                new_out_buffs.push(create_sub_view(ctx, op, b, &tile.offsets, &tile.shape));
            } else {
                // (:1660-1667) a fresh per-tile alloc as the tiled
                // kernel's own out buff
                let mut alloc_ty = ctx.value(b).ty.clone();
                alloc_ty.shape = crate::vpux::ir::Shape::new(tile.shape.to_vec());
                alloc_ty.strides = None;
                let b_loc = ctx.defining_op(b).map(|d| ctx.op(d).loc.clone()).flatten();
                let alloc = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("memref", "alloc"),
                    vec![],
                    vec![alloc_ty],
                    b_loc,
                    crate::vpux::ir::InsertPos::Before(op),
                );
                new_out_buffs.push(ctx.op(alloc).results[0]);
            }
        }
    }

    // createNewSwKernelOp (:1668-1683) + initSwKernel(op, run)
    // (sw_utils.cpp:361-424): the body block args = the NEW op's
    // inputs then output buffs; each cloned run takes its inputs at
    // [t*nIn ..] and its outputs at [tileNum*nIn + t*nOut ..]
    let result_tys: Vec<NdType> = new_out_buffs
        .iter()
        .map(|&v| ctx.value(v).ty.clone())
        .collect();
    let new_op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SW.Kernel"),
        new_inputs
            .iter()
            .chain(new_out_buffs.iter())
            .copied()
            .collect(),
        result_tys,
        loc.clone(),
        InsertPos::Before(op),
    );
    ctx.set_attr(new_op, "kernel_function", Attribute::Str(kernel_function));
    ctx.set_attr(
        new_op,
        "operandSegmentSizes",
        Attribute::IntArray(vec![
            new_inputs.len() as i64,
            0,
            new_out_buffs.len() as i64,
            0,
        ]),
    );
    // the body: block args mirror the operands
    let region = ctx.create_region(Some(new_op));
    ctx.op_mut(new_op).regions.push(region);
    let block = ctx.create_block(region);
    ctx.regions[region.0 as usize].blocks.push(block);
    let mut block_args: Vec<ValueId> = Vec::new();
    for &v in new_inputs.iter().chain(new_out_buffs.iter()) {
        let ty = ctx.value(v).ty.clone();
        block_args.push(ctx.add_block_arg(block, ty));
    }
    let n_in = inputs.len();
    let n_out = out_buffs.len();
    for t in 0..tile_num {
        let mut run_operands: Vec<ValueId> = Vec::new();
        for j in 0..n_in {
            run_operands.push(block_args[t * n_in + j]);
        }
        for j in 0..n_out {
            run_operands.push(block_args[tile_num * n_in + t * n_out + j]);
        }
        let run = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SwKernelRun"),
            run_operands,
            vec![],
            None,
            InsertPos::BlockEnd(block),
        );
        // updateSwKernelAttrs (:1388-1401) —
        // getSwkernelNewAttrsAfterTiling's default arm: the attrs
        // unchanged (the per-kernel attr rewrites are loud gaps)
        if !orig_run_attrs.is_empty() {
            ctx.set_attr(run, "attrs", Attribute::Array(orig_run_attrs.clone()));
        }
    }

    // replaceOpWithConcatView (:1685-1786): the insertSubview arm
    // (:1724-1733) ConcatViews the per-tile results into the
    // ORIGINAL out buff; the else arm (:1735-1763) allocates a NEW
    // whole-tensor out buff, COPIES each per-tile result into its
    // SubViews, ConcatViews the copies, and erases the now-unused
    // original out-buff producer (the reference's per-half CMX
    // write-back — the LFM q/k RMS class)
    let new_results: Vec<ValueId> = ctx.op(new_op).results.clone();
    let orig_results: Vec<ValueId> = ctx.op(op).results.clone();
    for (idx, &old) in orig_results.iter().enumerate() {
        if ctx.value(old).uses.is_empty() {
            continue;
        }
        let out_ty = ctx.value(old).ty.clone();
        if insert_subview {
            let mut concat_inputs: Vec<ValueId> = Vec::new();
            for t in 0..tile_num {
                concat_inputs.push(new_results[t * orig_results.len() + idx]);
            }
            let concat = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "ConcatView"),
                {
                    let mut ops = concat_inputs;
                    ops.push(out_buffs[idx]);
                    ops
                },
                vec![out_ty],
                loc.clone(),
                InsertPos::Before(op),
            );
            let new_result = ctx.op(concat).results[0];
            ctx.replace_all_uses_with(old, new_result);
        } else {
            // (:1739-1741) the fresh whole-tensor out buff
            let mut buff_ty = out_ty.clone();
            buff_ty.strides = None;
            let out_buf_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("memref", "alloc"),
                vec![],
                vec![buff_ty],
                loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let out_buff_new = ctx.op(out_buf_op).results[0];
            let mut copies: Vec<ValueId> = Vec::new();
            for t in 0..tile_num {
                // (:1746-1751) per-tile SubView of the new buff
                let tile = &out_tiles[t];
                let sub = create_sub_view_loc(
                    ctx,
                    op,
                    loc.clone(),
                    out_buff_new,
                    &tile.offsets,
                    &tile.shape,
                );
                // (:1752-1755) Copy(newResult tile -> the SubView)
                let mut sub_ty = ctx.value(sub).ty.clone();
                sub_ty.strides = None;
                let copy = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "Copy"),
                    vec![new_results[t * orig_results.len() + idx], sub],
                    vec![sub_ty],
                    loc.clone(),
                    crate::vpux::ir::InsertPos::Before(op),
                );
                copies.push(ctx.op(copy).results[0]);
            }
            // (:1758-1761) ConcatView(per-tile copies, the new buff)
            let concat = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "ConcatView"),
                {
                    let mut ops = copies;
                    ops.push(out_buff_new);
                    ops
                },
                vec![out_ty],
                loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let new_result = ctx.op(concat).results[0];
            ctx.replace_all_uses_with(old, new_result);
            // (:1762-1764) erase the ORIGINAL out buff's producer when
            // the buff lost its last use
            let orig_buff = out_buffs[idx];
            if ctx.value(orig_buff).uses.is_empty() {
                if let Some(producer) = ctx.defining_op(orig_buff) {
                    let producer_results_still_used = ctx
                        .op(producer)
                        .results
                        .iter()
                        .any(|&r| !ctx.value(r).uses.is_empty());
                    if !producer_results_still_used && producer != op {
                        ctx.erase_op(producer);
                    }
                }
            }
        }
    }
    ctx.erase_op(op);
    // (:1772-1776) erase the ORIGINAL input producers that lost their
    // last use (the whole-tensor input CopyOps the per-tile copies
    // replaced)
    for input_op in orig_input_ops {
        if ctx
            .op(input_op)
            .results
            .iter()
            .all(|&r| ctx.value(r).uses.is_empty())
        {
            ctx.erase_op(input_op);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// core/tiling.cpp:99-111 — the ALIGNED divideTileSizeAndInterval
    /// arm (the mlp int4-K-split K-half class: the LLM Swish/Multiply
    /// [1,1,1,8960] f16 tiles into two [1,4480] halves at offsets
    /// 0/4480 under alignmentVal 16, matching the reference's
    /// ds36-fa-before.ir form).
    #[test]
    fn aligned_divide_tile_size_8960() {
        // divUp(8960,2)=4480, alignValUp(4480,16)=4480 (already
        // aligned); remainder = 8960 - 4480*1 = 4480
        let (tile, rem, interval) = divide_tile_size(8960, 2, 16).unwrap();
        assert_eq!((tile, rem, interval), (4480, 4480, 1));
    }

    /// The aligned arm rounds the N-1 leading tiles UP: 17 tiled 2 ways
    /// under alignment 8 -> [16, 1] (not the no-alignment [9, 8]).
    #[test]
    fn aligned_divide_tile_size_rounds_leading_tiles_up() {
        let (tile, rem, interval) = divide_tile_size(17, 2, 8).unwrap();
        assert_eq!((tile, rem, interval), (16, 1, 1));
        // 12 tiled 2 ways under alignment 8 -> alignValUp(6,8)=8,
        // remainder 12-8=4 -> [8, 4] (the last tile admitted unaligned)
        let (tile, rem, _) = divide_tile_size(12, 2, 8).unwrap();
        assert_eq!((tile, rem), (8, 4));
    }

    /// The aligned arm FAILS when the leading tiles would starve the
    /// remainder (:112-118 — tile_act_shave_kernel_task declines).
    #[test]
    fn aligned_divide_tile_size_declines_on_starved_remainder() {
        // divUp(9,2)=5 -> alignValUp(5,8)=8; remainder 9-8=1 ok;
        // divUp(15,2)=8 -> 8; remainder 15-8=7 ok; but 8 tiled 2 ways
        // under 8: alignValUp(4,8)=8, remainder 8-8=0 -> decline
        assert!(divide_tile_size(8, 2, 8).is_none());
        // shape < divisor still declines
        assert!(divide_tile_size(1, 2, 16).is_none());
    }

    /// The no-alignment arm is unchanged: 17 tiled 4 ways -> [5,4,4,4].
    #[test]
    fn unaligned_divide_tile_size_unchanged() {
        let (tile, rem, interval) = divide_tile_size(17, 4, 1).unwrap();
        // tileSize 4 with remainder 1 distributed onto the first tile:
        // (5, 4, 1) — the first `interval`=1 tile gets 5, the rest 4
        assert_eq!((tile, rem, interval), (5, 4, 1));
        let tiles = fill_divided_tiles(&[1, 1, 1, 17], 3, 4, 1).unwrap();
        let ws: Vec<i64> = tiles.iter().map(|t| t.shape[3]).collect();
        let offs: Vec<i64> = tiles.iter().map(|t| t.offsets[3]).collect();
        assert_eq!(ws, vec![5, 4, 4, 4]);
        assert_eq!(offs, vec![0, 5, 9, 13]);
    }

    /// fill_divided_tiles carries the alignment on the tile dim only:
    /// the LLM Swish shape [1,1,1,8960] -> two [1,1,1,4480] tiles at
    /// W offsets 0/4480.
    #[test]
    fn fill_divided_tiles_aligned_llm_swish() {
        let tiles = fill_divided_tiles(&[1, 1, 1, 8960], 3, MAX_SHAVES_PER_TILE_2, 16).unwrap();
        assert_eq!(tiles.len(), 2);
        assert_eq!(tiles[0].shape, vec![1, 1, 1, 4480]);
        assert_eq!(tiles[0].offsets, vec![0, 0, 0, 0]);
        assert_eq!(tiles[1].shape, vec![1, 1, 1, 4480]);
        assert_eq!(tiles[1].offsets, vec![0, 0, 0, 4480]);
    }
}
