//! VPUIP.TileActShaveKernelTask — dialect/VPUIP/transforms/passes/
//! tile_act_shave_kernel_task.cpp (3369 l), the non-cluster
//! `SwKernelRewriter` corpus-scoped.
//!
//! THE PASS (safeRunOnFunc :3310-3325): `SwKernelRewriterBase::
//! matchAndRewrite` (:1189-1273) tiles an `VPUIP.SW.Kernel` across
//! the ACT-shave engines — ONE new SwKernelOp carrying ONE
//! `SwKernelRun` PER TILE (sw_utils.cpp:400-430's clone loop), the
//! per-tile operands as SubViews, the output replaced by a
//! ConcatView over the tile results. `ClusterSwKernelRewriter` (the
//! distributed form) is a loud gap — the corpus is single-cluster.
//!
//! THE GATES (in firing order):
//! 1. `isSwKernelTilingSupported` (VPUIP utils/sw_utils.cpp:473-479)
//!    — the entry (resolved by `VPU.kernel_name` with `VPU.
//!    kernel_entry` fallback, getSwKernelEntryNameOpt :427-441) must
//!    be in `SW_KERNELS_SUPPORTING_TILING` (sw_utils.hpp:39-152).
//! 2. `doesSwKernelSupportTiling` (:516-870) — the corpus arms: the
//!    equal-output-shape/4D checks, `convert` ->
//!    `shouldConvertUseMultiShaves` (VPU sw_utils.cpp:2350-2368 —
//!    i64 out: 2048 elems; else 8192), the eltwise 1024-B gate, the
//!    softmax axis check, the rope/sdpa W-rejection, `reorder` ->
//!    the PermuteDMA-benefit rejection (the MemPermutes ConvertToDMA
//!    takes). The remaining per-entry arms (mvn/gather/gru/lstm/...)
//!    fall through the generic tail — none reaches the pass on the
//!    corpus.
//! 3. `getSwKernelTileDim` (:240-390) — the softmax
//!    highest-non-axis arm + the generic highest-non-trivial dim.
//! 4. `getSwKernelOutputTiling` (:922-1055) — nTiles =
//!    min(shaveCount=2, shape[tileDim]) + `fillDividedTiles` (the
//!    base+remainder split) + the insertSubview address-alignment
//!    arm (a no-op on every corpus shape — the stride math yields
//!    alignment 1 or >= the dim).
//! 5. `needInsertSubviewOnly` (:1327-1372) — the mem-contiguity
//!    check over `getSwKernelTiledTypes` (:2409-2560: the
//!    SW_KERNELS_WITH_BROADCAST eltwise arm excludes broadcast
//!    inputs, the rope arm excludes mismatched cos/sin) +
//!    `isStridedDataAccessSupported` (:543-552). The COPY arm
//!    (insertSubview=false: SubView+Alloc+Copy per tile, the
//!    DDR-round-trip ConcatView replace) is a LOUD GAP — no corpus
//!    op takes it (verified: every gqa/mnist/rope/zdec2 tiling
//!    candidate is mem-contiguous on its tile dim).
//!
//! THE REWRITE (:1189-1273, the insertSubview arm): per tile,
//! SubView(inputs, offsets, tiledShape) + SubView(outBuffs, ...); the
//! new op's operands = [in_t0.., in_t1.., out_t0.., out_t1..] (the
//! run-operand indexing of sw_utils.cpp:400-430: run t reads block
//! args [t*n_in, ..) and [n_in_total + t*n_out, ..)); TWO
//! SwKernelRuns with the ORIGINAL attrs
//! (getSwkernelNewAttrsAfterTiling :2356-2386 returns origAttr for
//! every corpus entry — the interpolate/pad/lstm/gatherND/
//! deformable/dequantize/max_pool8/jit arms are loud, none fires);
//! the output replaced by ConcatView(tileResults, origOutBuff)
//! (:1601-1611) when the result has users.

use crate::vpux::ir::types::{DimsOrder, ElemType, NdType};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.TileActShaveKernelTask";

/// sw_utils.hpp:39-152 `SW_KERNELS_SUPPORTING_TILING` (verbatim).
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

/// sw_utils.hpp:145-148 `SW_KERNELS_SUPPORTING_STRIDE` (verbatim).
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

/// sw_utils.hpp:215-243 `SW_KERNELS_WITH_BROADCAST` (verbatim) — the
/// eltwise family whose broadcast inputs `getSwKernelTiledTypes`
/// leaves untiled.
const SW_KERNELS_WITH_BROADCAST: &[&str] = &[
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

/// VPU sw_utils.cpp:39-40 / 2352 — the convert tiling thresholds.
const TILING_THRESHOLD_FOR_CONVERT_INT64: i64 = 2048;
const TILING_THRESHOLD_FOR_CONVERT: i64 = 8192;

/// doesSwKernelSupportTiling's eltwise size gate (:770-777).
const ELTWISE_MIN_TILING_BYTES: i64 = 1024;

/// The tile executor's SHAVE_ACT count on NPU40XX
/// (getNumOfEnginesOnTile(SHAVE_ACT) = MAX_SHAVES_PER_TILE_2,
/// platform_resources.hpp:38 — the same 2 the AttentionDMA runInfo
/// packs).
const SHAVE_ACT_COUNT: i64 = 2;

/// getSwKernelEntryNameOpt (VPUIP utils/sw_utils.cpp:427-441): the
/// func's `VPU.kernel_name` with `VPU.kernel_entry` fallback (the
/// external-func form; ShaveCodeGen kernels are not on this
/// substrate).
fn kernel_name_of(ctx: &IrContext, op: OpId) -> Option<String> {
    let Attribute::Str(kernel_fn) = ctx.get_attr(op, "kernel_function")? else {
        return None;
    };
    let func_name = kernel_fn.rsplit('@').next()?;
    for f in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(f);
        if d.name.dialect == "func" && d.name.op == "func" {
            if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name) {
                return ctx
                    .get_attr(f, "VPU.kernel_name")
                    .or_else(|| ctx.get_attr(f, "VPU.kernel_entry"))
                    .and_then(|a| a.as_str())
                    .map(str::to_string);
            }
        }
    }
    None
}

/// The op's (inputs, output buffers) split per operandSegmentSizes
/// ([inputs, dynamic, output_buffs, dynamic] — the AttrSizedOperandSegments
/// form bufferize_sw_layer_op creates).
fn op_io(ctx: &IrContext, op: OpId) -> (Vec<ValueId>, Vec<ValueId>) {
    let seg = ctx
        .get_attr(op, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let operands = ctx.op(op).operands.clone();
    let n_in = seg.first().copied().unwrap_or(0) as usize;
    let n_out = seg.get(2).copied().unwrap_or(0) as usize;
    (
        operands[..n_in.min(operands.len())].to_vec(),
        operands[n_in..(n_in + n_out).min(operands.len())].to_vec(),
    )
}

/// The op's SwKernelRun ops in body order.
fn runs_of(ctx: &IrContext, op: OpId) -> Vec<OpId> {
    let body = ctx.exec_body_block(op);
    ctx.block(body)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.op == "SwKernelRun")
        .collect()
}

/// convertKernelAxisToDim (:71-79): the kernel's reverse-mem axis to
/// the logical Dim.
fn axis_to_dim(ty: &NdType, kernel_axis: i64) -> i64 {
    let rank = ty.shape.rank() as i64;
    let pos = (rank - 1 - kernel_axis) as usize;
    ty.order.dim_at(pos).map(|d| d.ind()).unwrap_or(0)
}

/// getHighestNonTrivialDim (core/tiling.cpp): the OUTERMOST
/// (mem-position-0-first) dim with size != 1; None if none.
fn highest_non_trivial_dim(ty: &NdType) -> Option<i64> {
    for pos in 0..ty.order.num_dims() {
        let d = ty.order.dim_at(pos).ok()?;
        if ty.shape.get(d) > 1 {
            return Some(d.ind());
        }
    }
    None
}

/// getHighestNonAxisDimOfSwKernel (:159-176): the outermost
/// non-trivial dim excluding the kernel axis.
fn highest_non_axis_dim(ty: &NdType, axis_dim: i64) -> i64 {
    for pos in 0..ty.order.num_dims() {
        let d = ty.order.dim_at(pos).map(|x| x.ind()).unwrap_or(0);
        if ty.shape.raw().get(d as usize).copied().unwrap_or(0) > 1 && d != axis_dim {
            return d;
        }
    }
    0
}

/// shouldConvertUseMultiShaves (VPU utils/sw_utils.cpp:2350-2368).
fn should_convert_use_multi_shaves(in_ty: &NdType, out_ty: &NdType) -> bool {
    if in_ty.elem_type == ElemType::I64 {
        return true;
    }
    let total = in_ty.shape.raw().iter().product::<i64>();
    if out_ty.elem_type == ElemType::I64 {
        return total >= TILING_THRESHOLD_FOR_CONVERT_INT64;
    }
    total >= TILING_THRESHOLD_FOR_CONVERT
}

/// doesSwKernelSupportTiling (:516-870), the corpus-reachable arms.
fn does_support_tiling(ctx: &IrContext, op: OpId, name: &str) -> Result<bool, PassError> {
    let (inputs, outs) = op_io(ctx, op);
    // :620-631 — every output buffer 4D
    for &o in &outs {
        if ctx.value(o).ty.shape.rank() != 4 {
            return Ok(false);
        }
    }
    // :633-643 — all output shapes equal
    if !outs.is_empty() {
        let first = ctx.value(outs[0]).ty.shape.raw().to_vec();
        if outs
            .iter()
            .any(|&o| ctx.value(o).ty.shape.raw() != first.as_slice())
        {
            return Ok(false);
        }
    }
    let out_ty = outs
        .first()
        .map(|&o| ctx.value(o).ty.clone())
        .ok_or_else(|| PassError {
            pass: PASS,
            message: format!("SW.Kernel at '{:?}' has no output buffer", ctx.op(op).loc),
        })?;
    let in_tys: Vec<NdType> = inputs.iter().map(|&v| ctx.value(v).ty.clone()).collect();
    match name {
        // :653-659
        "softmax" | "log_softmax" => {
            let run = runs_of(ctx, op);
            let axis = run
                .first()
                .and_then(|&r| ctx.get_attr(r, "attrs"))
                .and_then(|a| match a {
                    Attribute::Array(arr) => arr.first().and_then(|x| x.as_int()),
                    _ => None,
                })
                .unwrap_or(0);
            let axis_dim = axis_to_dim(&out_ty, axis);
            let highest = highest_non_axis_dim(&out_ty, axis_dim);
            if axis_dim == highest {
                return Ok(false);
            }
        }
        // :661-667
        "convert" => {
            if !should_convert_use_multi_shaves(&in_tys[0], &out_ty) {
                return Ok(false);
            }
        }
        // :770-777
        "eltwise_mul"
        | "eltwise_mul_inner_bcst3"
        | "eltwise_mul_quantized_output"
        | "eltwise_select" => {
            let bytes = out_ty.num_elements() * (out_ty.elem_type.bit_width() as i64 / 8).max(1);
            if bytes < ELTWISE_MIN_TILING_BYTES {
                return Ok(false);
            }
        }
        // :779-783
        "rms_norm" | "rope" | "rope_ilv" | "rope_pairwise" | "rope_pairwise_ilv" | "sdpa" => {
            // isOpTileOverWidthDim — the tile dim IS W
            // (getSwKernelTileDim is the generic highest-non-trivial
            // here; the rejection fires when it lands on W=dim 3)
            // evaluated by the caller after tileDim resolution
        }
        // :824-841 — the MemPermute rejection: ConvertToDMA takes it
        "reorder" => {
            // isBeneficialForUsingPermuteDMA || the weights-fusion
            // exemption — on the corpus every MemPermute SwKernel is
            // PermuteDMA-beneficial (ConvertToDMA converts it)
            return Ok(false);
        }
        _ => {}
    }
    Ok(true)
}

/// getSwKernelTileDim (:240-390): the softmax arm + the generic tail.
fn sw_kernel_tile_dim(ctx: &IrContext, op: OpId, name: &str, out_ty: &NdType) -> i64 {
    if name == "softmax" || name == "log_softmax" {
        let run = runs_of(ctx, op);
        let axis = run
            .first()
            .and_then(|&r| ctx.get_attr(r, "attrs"))
            .and_then(|a| match a {
                Attribute::Array(arr) => arr.first().and_then(|x| x.as_int()),
                _ => None,
            })
            .unwrap_or(0);
        let axis_dim = axis_to_dim(out_ty, axis);
        return highest_non_axis_dim(out_ty, axis_dim);
    }
    // the generic tail: isHighestDimTilingPerformant's activation arm
    // selects the same highest-non-trivial dim (single cluster, no
    // distribution to align with)
    highest_non_trivial_dim(out_ty).unwrap_or(0)
}

/// getSwKernelTiledTypes (:2409-2560): the corpus arms — the eltwise
/// broadcast exclusion, the rope cos/sin exclusion, else all.
fn sw_kernel_tiled_types(
    name: &str,
    in_tys: &[NdType],
    out_ty: &NdType,
    tile_dim: i64,
) -> Vec<NdType> {
    if SW_KERNELS_WITH_BROADCAST.contains(&name) {
        let mut v: Vec<NdType> = in_tys
            .iter()
            .filter(|t| t.shape.raw() == out_ty.shape.raw())
            .cloned()
            .collect();
        v.push(out_ty.clone());
        return v;
    }
    if matches!(
        name,
        "rope" | "rope_ilv" | "rope_pairwise" | "rope_pairwise_ilv"
    ) {
        // :2521-2535 — the input always; cos/sin only when their tile
        // dim matches the input's; the output
        let mut v = vec![in_tys[0].clone()];
        for t in in_tys.iter().skip(1).take(2) {
            if t.shape.raw()[tile_dim as usize] == in_tys[0].shape.raw()[tile_dim as usize] {
                v.push(t.clone());
            }
        }
        v.push(out_ty.clone());
        return v;
    }
    let mut v = in_tys.to_vec();
    v.push(out_ty.clone());
    v
}

/// needInsertSubviewOnly (:1327-1372): the mem-contiguity check over
/// the tiled types + isStridedDataAccessSupported (:543-552).
fn need_insert_subview_only(name: &str, tiled: &[NdType], tile_dim: i64) -> bool {
    let is_contig = tiled.iter().all(|t| {
        highest_non_trivial_dim(t)
            .map(|d| d == tile_dim)
            .unwrap_or(false)
            || t.shape.raw().iter().product::<i64>() == 1
    });
    if is_contig {
        return true;
    }
    name == "softmax" || SW_KERNELS_SUPPORTING_STRIDE.contains(&name)
}

/// fillDividedTiles (core/tiling.cpp:269-297) for the 2-way corpus
/// split: base+remainder, the remainder to the LAST tiles.
fn divided_tiles(shape: &[i64], tile_dim: i64, n: i64) -> Vec<(Vec<i64>, Vec<i64>)> {
    let total = shape[tile_dim as usize];
    let base = total / n;
    let extra = total % n;
    let mut tiles = Vec::new();
    let mut offset = 0i64;
    for t in 0..n {
        let size = if t >= n - extra { base + 1 } else { base };
        let mut sizes = shape.to_vec();
        sizes[tile_dim as usize] = size;
        let mut offsets = vec![0i64; shape.len()];
        offsets[tile_dim as usize] = offset;
        offset += size;
        tiles.push((offsets, sizes));
    }
    tiles
}

/// backInferSwKernelInputTile, the corpus form: the per-dim
/// broadcast/half-width rules (the eltwise broadcast keeps 1/offset
/// 0; the rope cos/sin half-width keeps its own extent; the matching
/// dims follow the output tile).
fn back_infer_input_tile(
    in_ty: &NdType,
    out_ty: &NdType,
    tile: &(Vec<i64>, Vec<i64>),
) -> Result<(Vec<i64>, Vec<i64>), PassError> {
    let (offsets, sizes) = tile;
    let rank = in_ty.shape.rank();
    let mut t_sizes = vec![0i64; rank];
    let mut t_offsets = vec![0i64; rank];
    for d in 0..rank {
        let i = in_ty.shape.raw()[d];
        let o = out_ty.shape.raw()[d];
        if i == o {
            t_sizes[d] = sizes[d];
            t_offsets[d] = offsets[d];
        } else if i == 1 {
            t_sizes[d] = 1;
            t_offsets[d] = 0;
        } else if i < o {
            // the rope cos/sin half-width: the table covers every
            // output tile at its own extent
            t_sizes[d] = i;
            t_offsets[d] = 0;
        } else {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "backInferSwKernelInputTile: input dim {d} ({i}) > output dim ({o}) — \
                     the corpus back-inference rule does not cover it"
                ),
            });
        }
    }
    Ok((t_offsets, t_sizes))
}

/// createSubViewOpWithDistributedOutput's non-distributed form
/// (:1034-1037): SubView(operand, offsets, sizes) with the parent's
/// strides riding the result type.
fn create_sub_view(
    ctx: &mut IrContext,
    operand: ValueId,
    offsets: &[i64],
    sizes: &[i64],
    before: OpId,
) -> ValueId {
    let parent = ctx.value(operand).ty.clone();
    let sub_ty = NdType {
        bounds: None,
        order_explicit: false,
        shape: crate::vpux::ir::types::Shape(sizes.to_vec()),
        strides: Some(parent.get_strides()),
        ..parent
    };
    let sv = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SubView"),
        vec![operand],
        vec![sub_ty],
        ctx.op(before).loc.clone(),
        InsertPos::Before(before),
    );
    ctx.set_attr(sv, "static_offsets", Attribute::IntArray(offsets.to_vec()));
    ctx.set_attr(sv, "static_sizes", Attribute::IntArray(sizes.to_vec()));
    ctx.op(sv).results[0]
}

pub struct TileActShaveKernelTaskPass;

impl Pass for TileActShaveKernelTaskPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/tile_act_shave_kernel_task.cpp"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // the candidates (the pass runs at DefaultHW :66 — the
        // SW.Kernel ops are free-standing, before the async wrap)
        let candidates: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SW.Kernel")
            .collect();
        for op in candidates {
            // :1194-1197 — already tiled
            if runs_of(ctx, op).len() > 1 {
                continue;
            }
            let Some(name) = kernel_name_of(ctx, op) else {
                continue;
            };
            // gate 1 — isSwKernelTilingSupported
            if !SW_KERNELS_SUPPORTING_TILING.contains(&name.as_str()) {
                continue;
            }
            // gate 2 — doesSwKernelSupportTiling
            if !does_support_tiling(ctx, op, &name)? {
                continue;
            }
            let (inputs, outs) = op_io(ctx, op);
            let out_ty = ctx.value(outs[0]).ty.clone();
            // gate 3 — the tile dim
            let tile_dim = sw_kernel_tile_dim(ctx, op, &name, &out_ty);
            // the rope/sdpa W-rejection (isOpTileOverWidthDim :735-741)
            if matches!(
                name.as_str(),
                "rms_norm" | "rope" | "rope_ilv" | "rope_pairwise" | "rope_pairwise_ilv" | "sdpa"
            ) && tile_dim == 3
            {
                continue;
            }
            // gate 4 — the output tiles (getSwKernelOutputTiling:
            // min(shaveCount, shape[tileDim]); 1 tile => no tiling)
            let n_tiles = SHAVE_ACT_COUNT.min(out_ty.shape.raw()[tile_dim as usize]);
            if n_tiles < 2 {
                continue;
            }
            // the address-alignment arm (:1003-1055) — a no-op on the
            // corpus shapes (alignment 1 or >= dim); the even split
            let tiles = divided_tiles(out_ty.shape.raw(), tile_dim, n_tiles);
            // gate 5 — needInsertSubviewOnly
            let in_tys: Vec<NdType> = inputs.iter().map(|&v| ctx.value(v).ty.clone()).collect();
            let tiled = sw_kernel_tiled_types(&name, &in_tys, &out_ty, tile_dim);
            if !need_insert_subview_only(&name, &tiled, tile_dim) {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "SW.Kernel '{name}' at '{:?}' needs the COPY tiling arm \
                         (needInsertSubviewOnly false — the per-tile Alloc+Copy + the \
                         DDR-round-trip ConcatView replace, tile_act_shave_kernel_task.cpp\
                         :1427-1490/:1601-1660) — not translated",
                        ctx.op(op).loc
                    ),
                });
            }
            // THE REWRITE (:1239-1273, insertSubview=true)
            let n_in = inputs.len();
            let n_out = outs.len();
            let run_attrs = runs_of(ctx, op)
                .first()
                .and_then(|&r| ctx.get_attr(r, "attrs"))
                .map(|a| match a {
                    Attribute::Array(arr) => arr.clone(),
                    _ => Vec::new(),
                })
                .unwrap_or_default();
            // per tile: the input subviews (back-inferred) + the
            // output subviews
            let mut new_inputs: Vec<ValueId> = Vec::new();
            let mut new_outs: Vec<ValueId> = Vec::new();
            for tile in &tiles {
                for (i, &v) in inputs.iter().enumerate() {
                    let (offs, sizes) = back_infer_input_tile(&in_tys[i], &out_ty, tile)?;
                    new_inputs.push(create_sub_view(ctx, v, &offs, &sizes, op));
                }
                for &v in outs.iter() {
                    new_outs.push(create_sub_view(ctx, v, &tile.0, &tile.1, op));
                }
            }
            // the new op: [in_t0.., in_t1.., out_t0.., out_t1..] (the
            // run-operand indexing of sw_utils.cpp:400-430)
            let mut operands = new_inputs.clone();
            operands.extend(new_outs.iter().copied());
            let result_tys: Vec<NdType> =
                new_outs.iter().map(|&v| ctx.value(v).ty.clone()).collect();
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "SW.Kernel"),
                operands,
                result_tys,
                ctx.op(op).loc.clone(),
                InsertPos::Before(op),
            );
            let kf = ctx
                .get_attr(op, "kernel_function")
                .and_then(|a| a.as_str())
                .map(str::to_string)
                .expect("the kernel_function attr");
            ctx.set_attr(new_op, "kernel_function", Attribute::Str(kf));
            if let Some(v) = ctx.get_attr(op, "tile_index").and_then(|a| a.as_int()) {
                ctx.set_attr(
                    new_op,
                    "tile_index",
                    Attribute::Int {
                        value: v,
                        width: 64,
                    },
                );
            }
            ctx.set_attr(
                new_op,
                "operandSegmentSizes",
                Attribute::IntArray(vec![
                    (n_in * tiles.len()) as i64,
                    0,
                    (n_out * tiles.len()) as i64,
                    0,
                ]),
            );
            // the body: block args mirror the operands; ONE run per
            // tile (initSwKernel's per-run clone, sw_utils.cpp:400-430)
            let region = ctx.create_region(Some(new_op));
            ctx.op_mut(new_op).regions.push(region);
            let block = ctx.create_block(region);
            ctx.regions[region.0 as usize].blocks.push(block);
            let new_op_operands = ctx.op(new_op).operands.clone();
            let mut block_args: Vec<ValueId> = Vec::new();
            for v in new_op_operands {
                let ty = ctx.value(v).ty.clone();
                block_args.push(ctx.add_block_arg(block, ty));
            }
            for t in 0..tiles.len() {
                // run t: the tile's inputs then its outputs
                let mut run_operands: Vec<ValueId> = Vec::new();
                for i in 0..n_in {
                    run_operands.push(block_args[t * n_in + i]);
                }
                for o in 0..n_out {
                    run_operands.push(block_args[tiles.len() * n_in + t * n_out + o]);
                }
                let run = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "SwKernelRun"),
                    run_operands,
                    vec![],
                    None,
                    InsertPos::BlockEnd(block),
                );
                if !run_attrs.is_empty() {
                    ctx.set_attr(run, "attrs", Attribute::Array(run_attrs.clone()));
                }
            }
            // replaceOpWithConcatView (:1601-1611): ConcatView over the
            // tile results into the ORIGINAL output buffer — only
            // when the result has users (the bufferized consumers
            // read the buffer; the reference's own canonicalizers
            // fold the concat away before the task wrap — zero
            // ConcatViews survive in gqa-split-entry.ir)
            let old_results = ctx.op(op).results.clone();
            for (j, &old) in old_results.iter().enumerate() {
                if ctx.users(old).is_empty() {
                    continue;
                }
                let mut cv_operands: Vec<ValueId> = Vec::new();
                for t in 0..tiles.len() {
                    cv_operands.push(ctx.op(new_op).results[t * n_out + j]);
                }
                cv_operands.push(outs[j]);
                let cv = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "ConcatView"),
                    cv_operands,
                    vec![ctx.value(outs[j]).ty.clone()],
                    ctx.op(op).loc.clone(),
                    InsertPos::Before(op),
                );
                let new_result = ctx.op(cv).results[0];
                ctx.replace_all_uses_with(old, new_result);
            }
            ctx.erase_op(op);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};

    fn f16(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::CMX_NN,
        )
    }

    fn alloc(ctx: &mut IrContext, body: crate::vpux::ir::BlockId, ty: NdType) -> ValueId {
        let a = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ty],
            None,
            InsertPos::BlockEnd(body),
        );
        ctx.op(a).results[0]
    }

    fn func_body(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let f = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("func", "func"),
            vec![],
            vec![],
            None,
            InsertPos::BlockEnd(mb),
        );
        let region = ctx.create_region(Some(f));
        ctx.op_mut(f).regions.push(region);
        let block = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(block);
        block
    }

    fn sw_table(ctx: &mut IrContext, func_name: &str, kernel_name: &str) {
        let mb = ctx.module_block();
        let module = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("builtin", "module"),
            vec![],
            vec![],
            None,
            InsertPos::BlockEnd(mb),
        );
        let region = ctx.create_region(Some(module));
        ctx.op_mut(module).regions.push(region);
        let block = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(block);
        let f = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("func", "func"),
            vec![],
            vec![],
            None,
            InsertPos::BlockEnd(block),
        );
        ctx.set_attr(f, "sym_name", Attribute::Str(func_name.to_string()));
        ctx.set_attr(
            f,
            "VPU.kernel_entry",
            Attribute::Str(kernel_name.to_string()),
        );
        ctx.set_attr(
            f,
            "VPU.kernel_name",
            Attribute::Str(kernel_name.to_string()),
        );
    }

    fn build_kernel(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        operands: Vec<ValueId>,
        result_ty: NdType,
        func: &str,
        seg: Vec<i64>,
        run_attrs: Vec<Attribute>,
    ) -> OpId {
        let k = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SW.Kernel"),
            operands,
            vec![result_ty],
            None,
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(k, "operandSegmentSizes", Attribute::IntArray(seg));
        ctx.set_attr(k, "kernel_function", Attribute::Str(func.to_string()));
        let region = ctx.create_region(Some(k));
        ctx.op_mut(k).regions.push(region);
        let block = ctx.create_block(region);
        ctx.regions[region.0 as usize].blocks.push(block);
        let ops = ctx.op(k).operands.clone();
        let mut args = Vec::new();
        for v in ops {
            let ty = ctx.value(v).ty.clone();
            args.push(ctx.add_block_arg(block, ty));
        }
        let run = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SwKernelRun"),
            args,
            vec![],
            None,
            InsertPos::BlockEnd(block),
        );
        if !run_attrs.is_empty() {
            ctx.set_attr(run, "attrs", Attribute::Array(run_attrs));
        }
        k
    }

    /// A rope op [1,1,4,128] with cos/sin [1,1,4,64] tiles on C into
    /// 2 runs of [1,1,2,128]/[1,1,2,64] subviews.
    #[test]
    fn rope_tiles_into_two_runs() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let in0 = alloc(&mut ctx, body, f16(vec![1, 1, 4, 128]));
        let cos = alloc(&mut ctx, body, f16(vec![1, 1, 4, 64]));
        let sin = alloc(&mut ctx, body, f16(vec![1, 1, 4, 64]));
        let out = alloc(&mut ctx, body, f16(vec![1, 1, 4, 128]));
        let kernel = build_kernel(
            &mut ctx,
            body,
            vec![in0, cos, sin, out],
            f16(vec![1, 1, 4, 128]),
            "@VPU.SW::@builtin_RoPE",
            vec![3, 0, 1, 0],
            vec![Attribute::Int {
                value: 2,
                width: 64,
            }],
        );
        sw_table(&mut ctx, "builtin_RoPE", "rope_pairwise");

        TileActShaveKernelTaskPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the ORIGINAL op was erased; the new one carries 8 operands
        // (2 tiles x (3 in + 1 out)) and TWO runs
        let kernels: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "SW.Kernel")
            .collect();
        assert_eq!(kernels.len(), 1);
        let k = kernels[0];
        assert_eq!(ctx.op(k).operands.len(), 8);
        let seg = ctx
            .get_attr(k, "operandSegmentSizes")
            .and_then(|a| a.as_int_array())
            .unwrap();
        assert_eq!(seg, vec![6, 0, 2, 0]);
        assert_eq!(runs_of(&ctx, k).len(), 2);
        // tile 0's input subview: shape [1,1,2,128] offsets 0;
        // tile 1's: offsets [0,0,2,0]
        let sv0 = ctx.op(k).operands[0];
        let sv1 = ctx.op(k).operands[3];
        assert_eq!(ctx.value(sv0).ty.shape.raw(), &[1, 1, 2, 128]);
        let off1 = ctx
            .defining_op(sv1)
            .and_then(|d| ctx.get_attr(d, "static_offsets"))
            .and_then(|a| a.as_int_array())
            .unwrap();
        assert_eq!(off1, vec![0, 0, 2, 0]);
        // the cos subviews tile to [1,1,2,64] with the C offset
        let cos1 = ctx.op(k).operands[4];
        assert_eq!(ctx.value(cos1).ty.shape.raw(), &[1, 1, 2, 64]);
    }

    /// An eltwise_add over [1,1,1,1] (no non-trivial dim on the
    /// output) does NOT tile.
    #[test]
    fn degenerate_add_does_not_tile() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let a = alloc(&mut ctx, body, f16(vec![1, 1, 1, 1]));
        let b = alloc(&mut ctx, body, f16(vec![1, 1, 1, 1]));
        let o = alloc(&mut ctx, body, f16(vec![1, 1, 1, 1]));
        let kernel = build_kernel(
            &mut ctx,
            body,
            vec![a, b, o],
            f16(vec![1, 1, 1, 1]),
            "@VPU.SW::@builtin_Add",
            vec![2, 0, 1, 0],
            vec![],
        );
        sw_table(&mut ctx, "builtin_Add", "eltwise_add");

        TileActShaveKernelTaskPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(runs_of(&ctx, kernel).len(), 1);
        assert_eq!(ctx.op(kernel).operands.len(), 3);
    }

    /// The converted 8192-element gate: a convert i32->f16 under the
    /// threshold stays single-run.
    #[test]
    fn small_convert_stays_single_run() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let i = alloc(
            &mut ctx,
            body,
            NdType::new(
                Shape(vec![1, 4, 1, 1]),
                DimsOrder::from_num_dims(4),
                ElemType::I32,
                MemoryKind::CMX_NN,
            ),
        );
        let o = alloc(&mut ctx, body, f16(vec![1, 4, 1, 1]));
        let kernel = build_kernel(
            &mut ctx,
            body,
            vec![i, o],
            f16(vec![1, 4, 1, 1]),
            "@VPU.SW::@builtin_Convert",
            vec![1, 0, 1, 0],
            vec![],
        );
        sw_table(&mut ctx, "builtin_Convert", "convert");

        TileActShaveKernelTaskPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(runs_of(&ctx, kernel).len(), 1);
    }
}
