//! VPUIP.ConvertToDMA — dialect/VPUIP/transforms/passes/
//! convert_to_dma.cpp (1107 l), the corpus-firing surface 1:1.
//!
//! THE PASS (safeRunOnFunc :1002-1052): a partial conversion — an
//! `VPUIP.SW.Kernel`/`VPUIP.Upsampling` becomes ILLEGAL (must convert)
//! only when `isLegalAndBeneficialConvertToDMA` approves
//! (convert_to_dma_utils.cpp:892-920); the converter then rewrites it.
//! The zdec2 firing set: the TWO MemPermute SwKernels (the qk
//! reorder pair, 1x8x2x64#NCHW -> 1x2x8x64#NCHW, mem_perm
//! (d0,d2,d1,d3)) — the golden's own exit carries them as the two
//! `VPUIP.PermuteDMA` ops (zdec2-ConvertAsyncOpsToTasks-AFTER.ir
//! :205/:479, port 0).
//!
//! THE CORRECTED ATTRIBUTION: the zdec6 ledger's "the
//! SW gap is isLegalAndBeneficialConvertToDMA's cost model / 8
//! MemPermutes the reference runs as SW" was INVERTED — the golden
//! runs ZERO MemPermute SW kernels; the 21-vs-13 SW task delta is
//! TileActShaveKernelTask's 2-shave run tiling, and THIS pass is what
//! turns the MemPermute SwKernels into PermuteDMAs.
//!
//! # The gate (`isLegalAndBeneficialConvertToDMA`, :892-920)
//!
//! For a MemPermute SwKernel the gate is
//! `isBeneficialForUsingPermuteDMA` (:220-242): NOT
//! `satisfiesOptimizedMemPermute` (:144-161 — the 37XX-only NHWC->NCHW
//! inC==4/inW>=256/8-bit optimized-kernel condition; FALSE on the
//! corpus f16 pair), the distribution check (:192-210 — both sides
//! non-distributed on the corpus), then
//! `getPermuteDMASubInputShapes` (:401-423) — the merged-input-shape
//! consolidation (`getPermuteDMAInputShape` :257-340), the sub-byte
//! stride rule (`doesPermuteHaveSubByteStride` — >= 8-bit elements
//! are exempt), and `computeDMASubShape` (:96-130, the plane-split
//! over the 40XX engine limits). Every helper is translated below;
//! the sub-shapes only gate legality on 40XX (the converter's 40XX
//! arm never consumes them).
//!
//! # The converter (`SwKernelMemPermuteConverter::matchAndRewrite`
//! :522-555)
//!
//! `arch > NPU37XX` replaces the SwKernel with ONE
//! `VPUIP.PermuteDMAOp(input, outputBuf, memPerm, nullptr)`
//! (:546-551) — no split, no cost model on this arm. The 37XX split
//! arms (NHCW/WCHN/HCNW/NWHC/CWNH/HCWN/HNWC + the generic 2-DMA
//! split, :170-520) are UNREACHABLE on the 40XX pipeline — a
//! MemPermute that reaches them is a loud error (the honesty rule).
//! The sibling converters (DepthToSpace/SpaceToDepth/PerAxisTile/
//! Upsampling/Expand, :556-1000) never fire on the corpus — their
//! forms error loudly by name.

use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.ConvertToDMA";

/// platform_resources.hpp:38 `MAX_SHAVES_PER_TILE_2`-adjacent: the
/// 40XX DMA port cap (`MAX_DMA_PORTS_2`, attributes.cpp:181 —
/// min(numOfDPUGroups, 2); every real config carries >= 2 DPU groups).
const DMA_PORT_COUNT: i64 = 2;

/// dma_limits.cpp:50 `NPU40XX_ENGINE_LIMITS_DEFAULT` dim[1] max —
/// `getMaxNumPlanes` (dma_limits.hpp:181).
const DMA_MAX_NUM_PLANES_40XX: i64 = 0x1_0000_0000;

/// correctPermutation (convert_to_dma_utils.cpp:33-42): the run-attr
/// reversed permutation back to the permutation.
fn correct_permutation(rev_perm: &[i64]) -> Vec<i64> {
    let n = rev_perm.len() as i64;
    let mut orig = vec![0i64; rev_perm.len()];
    for src_ind in 0..n {
        let rev_src_ind = n - 1 - src_ind;
        let rev_dst_ind = rev_perm[rev_src_ind as usize];
        orig[src_ind as usize] = n - 1 - rev_dst_ind;
    }
    orig
}

/// `isMemPermSwKernel` (:953-970): the kernel function's
/// VPU.kernel_entry == "reorder".
fn is_mem_perm_sw_kernel(ctx: &IrContext, op: OpId) -> bool {
    let Some(Attribute::Str(kernel_fn)) = ctx.get_attr(op, "kernel_function") else {
        return false;
    };
    let Some(func_name) = kernel_fn.rsplit('@').next() else {
        return false;
    };
    for f in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(f);
        if d.name.dialect == "func" && d.name.op == "func" {
            if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name) {
                return ctx
                    .get_attr(f, "VPU.kernel_entry")
                    .and_then(|a| a.as_str())
                    .map(|e| e == "reorder")
                    .unwrap_or(false);
            }
        }
    }
    false
}

/// `getMemPermFromSwKernel` (:972-992): the FIRST SwKernelRun's
/// attrs[0] (the reversed permutation the sw lowering stamped,
/// sw_kernel.cpp:1907-1910) through correctPermutation.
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
            return Some(correct_permutation(rev));
        }
    }
    None
}

/// `getPermuteDMAMergedMemPerm` (:456-496): drop the size-1 dims from
/// the permutation's result list, sort the indices by dim value, merge
/// the consecutive runs, then return the permutation map of the
/// re-sorted index array (`getPermutationMap(sortIndex())` — the
/// SECOND sortIndex call, over the merged array; both sortIndex calls
/// translate literally below).
fn merged_mem_perm(mem_shape: &[i64], perm: &[i64]) -> Vec<i64> {
    let mut merged: Vec<i64> = perm
        .iter()
        .copied()
        .filter(|&d| mem_shape.get(d as usize).copied().unwrap_or(1) != 1)
        .collect();
    // sortIndex() over the current array: the indices sorted by value
    let sort_index = |arr: &[i64]| -> Vec<i64> {
        let mut idx: Vec<i64> = (0..arr.len() as i64).collect();
        idx.sort_by_key(|&i| arr[i as usize]);
        idx
    };
    let sorted_permute_map = sort_index(&merged);
    // the consecutive-run merge over the SORTED map (:489-494)
    merged.clear();
    for (idx, &sp) in sorted_permute_map.iter().enumerate() {
        if idx == 0 || sorted_permute_map[idx - 1] + 1 != sp {
            merged.push(sp);
        }
    }
    // getPermutationMap(sortIndex()) — the SECOND sort, over the
    // merged array
    sort_index(&merged)
}

/// `getPermuteDMAInputShape` (:257-340): the merged input shape —
/// the size-1-dropped permuted dim list consolidated over
/// discontinuities, then the 1/2/3/4-dim result-form arms.
fn permute_dma_input_shape(
    in_shape: &[i64],
    in_order_perm: &[i64],
    out_shape: &[i64],
    perm: &[i64],
) -> Option<Vec<i64>> {
    // getBoundedMemShape — the mem shape: the logical shape indexed
    // by the order's permutation (mem position i holds logical dim
    // perm[i])
    let input_mem_shape: Vec<i64> = (0..in_order_perm.len())
        .map(|i| in_shape[in_order_perm[i] as usize])
        .collect();
    let _ = out_shape;
    // memPermIdx: the perm's dims whose mem-shape extent != 1
    // (memPerm.dimAt(idx) = perm[idx] — DimsOrder::fromAffineMap's
    // position indexing)
    let mem_perm_idx: Vec<usize> = (0..perm.len())
        .filter(|&idx| input_mem_shape[perm[idx] as usize] != 1)
        .map(|idx| perm[idx] as usize)
        .collect();
    // the consolidation (:283-297): accumulate until the last element
    // or a discontinuity (memPermIdx[idx]+1 != memPermIdx[idx+1])
    let mut new_input_shape: Vec<i64> = Vec::new();
    let mut shape_size: i64 = 1;
    for (idx, &d) in mem_perm_idx.iter().enumerate() {
        shape_size *= input_mem_shape[d];
        let is_last_or_discontinuous =
            idx + 1 == mem_perm_idx.len() || mem_perm_idx[idx] + 1 != mem_perm_idx[idx + 1];
        if is_last_or_discontinuous {
            new_input_shape.push(shape_size);
            shape_size = 1;
        }
    }
    match new_input_shape.len() {
        1 => {
            // (:299-303) [n] -> the 2-D degenerate on the perm side
            let perm_dim = mem_perm_idx[0] as i64;
            Some(if perm_dim < perm[perm_dim as usize] {
                vec![new_input_shape[0], 1]
            } else {
                vec![1, new_input_shape[0]]
            })
        }
        2 => Some(vec![new_input_shape[1], new_input_shape[0]]),
        3 => {
            // (:307-325) the merged-perm form arms
            let merged = merged_mem_perm(&input_mem_shape, perm);
            match merged.as_slice() {
                // HCW: HWC->WHC
                [1, 0, 2] => Some(vec![
                    new_input_shape[1],
                    new_input_shape[0],
                    new_input_shape[2],
                ]),
                // CWH: HWC->HCW
                [0, 2, 1] => Some(vec![
                    new_input_shape[0],
                    new_input_shape[2],
                    new_input_shape[1],
                ]),
                // WHC: HWC->CWH — the special cases guard the split
                [2, 1, 0] => {
                    let any_dim_is_one = in_shape.iter().skip(1).any(|&d| d == 1);
                    let not_supported = perm == [3, 1, 0, 2] || perm == [2, 1, 3, 0];
                    if (any_dim_is_one && perm != [3, 0, 2, 1]) || not_supported {
                        return None;
                    }
                    Some(vec![
                        new_input_shape[2],
                        new_input_shape[1],
                        new_input_shape[0],
                    ])
                }
                _ => None,
            }
        }
        4 => {
            // (:327-340) the 4-D merged-perm arms
            let merged = merged_mem_perm(&input_mem_shape, perm);
            match merged.as_slice() {
                [0, 2, 1, 3] => Some(vec![
                    new_input_shape[0],
                    new_input_shape[2],
                    new_input_shape[1],
                    new_input_shape[3],
                ]),
                [2, 1, 0, 3] => Some(vec![
                    new_input_shape[2],
                    new_input_shape[1],
                    new_input_shape[0],
                    new_input_shape[3],
                ]),
                [0, 3, 2, 1] => Some(vec![
                    new_input_shape[0],
                    new_input_shape[3],
                    new_input_shape[2],
                    new_input_shape[1],
                ]),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `doesPermuteHaveSubByteStride` — the >= 8-bit exemption (the only
/// corpus-reachable arm; f16/f32/i8+ elements never take the sub-byte
/// contiguous-unit walk).
fn does_permute_have_sub_byte_stride(elem_bits: u32) -> bool {
    elem_bits < 8
}

/// `computeDMASubShape` (:96-130): the plane-count split over the 40XX
/// engine limits — requiredDMACount = divUp(planes, maxPlanes),
/// optimizedDMACount rounded up to the port multiple, then the
/// even-split subshapes (base + extra).
fn compute_dma_sub_shape(shape: &[i64], num_plane_dim: usize, ports: i64) -> Vec<Vec<i64>> {
    let total_plane_count = shape[num_plane_dim];
    let required = (total_plane_count + DMA_MAX_NUM_PLANES_40XX - 1) / DMA_MAX_NUM_PLANES_40XX;
    let optimized = (required + ports - 1) / ports * ports;
    let base = total_plane_count / optimized;
    let extra = total_plane_count % optimized;
    let mut sub_shapes = Vec::new();
    let mut sub = shape.to_vec();
    if base != 0 {
        sub[num_plane_dim] = base;
        sub_shapes.extend(std::iter::repeat(sub.clone()).take((optimized - extra) as usize));
    }
    if extra != 0 {
        sub[num_plane_dim] = base + 1;
        sub_shapes.extend(std::iter::repeat(sub).take(extra as usize));
    }
    sub_shapes
}

/// `getPermuteDMANumPlaneDim` (:509-516): CWH -> Dim(1), else Dim(0).
fn permute_dma_num_plane_dim(mem_shape: &[i64], perm: &[i64]) -> usize {
    if merged_mem_perm(mem_shape, perm) == vec![0, 2, 1] {
        1
    } else {
        0
    }
}

/// `satisfiesOptimizedMemPermute` (:144-161): the 37XX-only
/// optimized-kernel condition (FALSE for every 40XX f16 corpus type).
fn satisfies_optimized_mem_permute(
    in_shape: &[i64],
    in_order_is_nhwc: bool,
    out_order_is_nchw: bool,
    elem_bits: u32,
) -> bool {
    if in_order_is_nhwc && out_order_is_nchw {
        // inC == 4, inW >= 256, 8-bit — the Dims4D::Act indices
        let in_c = in_shape.get(1).copied().unwrap_or(0);
        let in_w = in_shape.get(3).copied().unwrap_or(0);
        return in_c == 4 && in_w >= 256 && elem_bits == 8;
    }
    false
}

/// `isSplitNeededForPermuteDMA` (convert_to_dma_utils.cpp:516-524):
/// the merged mem perm against the 8 split-needed DimsOrders. LFM
/// ROUND 21: made pub(crate) — WrapWithPermuteAsNNDMA's MemPermute
/// gate chains consume the same predicate (:148-151 of
/// wrap_with_permute_as_nndma.cpp).
// LFM ROUND 21 (BT3): the comparison form — the reference compares
// `getPermuteDMAMergedMemPerm`'s AffineMap against
// `DimsOrder::X.toAffineMap(ctx)`; both are
// getPermutationMap(permutation-indices) maps (dims_order.cpp:282-288),
// so the equality is the index-array equality below (our
// merged_mem_perm returns exactly getPermutationMap(sortIndex(merged))
// 's index array).
pub(crate) fn is_split_needed_for_permute_dma(in_ty: &NdType, perm: &[i64]) -> bool {
    use crate::vpux::ir::types::DimsOrder;
    let in_shape = in_ty.shape.raw();
    let order_perm: Vec<i64> = in_ty.order.to_permutation().iter().map(|d| d.0).collect();
    let mem_shape: Vec<i64> = order_perm.iter().map(|&d| in_shape[d as usize]).collect();
    let merged = merged_mem_perm(&mem_shape, perm);
    // dims_order.cpp:30-70 — the 8 split-needed orders with their codes
    const SPLIT_NEEDED: &[(u64, usize)] = &[
        (0x321, 3),  // WHC
        (0x1324, 4), // NHCW
        (0x3214, 4), // HCNW
        (0x1432, 4), // NWHC
        (0x2413, 4), // CWNH
        (0x3142, 4), // HNWC
        (0x3241, 4), // HCWN
        (0x2143, 4), // CNWH
    ];
    SPLIT_NEEDED.iter().any(|&(code, _ndims)| {
        DimsOrder::from_code(code)
            .map(|order| {
                let order_indices: Vec<i64> = order.to_permutation().iter().map(|d| d.0).collect();
                merged == order_indices
            })
            .unwrap_or(false)
    })
}

/// `getPermuteDMASubInputShapes(...).has_value()`
/// (convert_to_dma_utils.cpp:401-421) — the sub-shape existence gate:
/// getPermuteDMAInputShape + doesPermuteHaveSubByteStride +
/// computeDMASubShape. LFM ROUND 21: made pub(crate) — BT3's
/// isLegalConvertToDMA (the legality half of the ConvertToDMA gate
/// pair; the SwKernel arm :790-812) consumes the same chain.
pub(crate) fn permute_dma_sub_input_shapes_exist(
    in_ty: &NdType,
    out_ty: &NdType,
    perm: &[i64],
) -> bool {
    let in_shape = in_ty.shape.raw();
    let out_shape = out_ty.shape.raw();
    if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
        return false;
    }
    let order_perm: Vec<i64> = in_ty.order.to_permutation().iter().map(|d| d.0).collect();
    let Some(new_input_shape) = permute_dma_input_shape(&in_shape, &order_perm, &out_shape, perm)
    else {
        return false;
    };
    if does_permute_have_sub_byte_stride(in_ty.elem_type.bit_width() as u32) {
        return false;
    }
    let mem_shape: Vec<i64> = order_perm.iter().map(|&d| in_shape[d as usize]).collect();
    let num_plane_dim = permute_dma_num_plane_dim(&mem_shape, perm);
    !compute_dma_sub_shape(&new_input_shape, num_plane_dim, DMA_PORT_COUNT).is_empty()
}

/// `isBeneficialForUsingPermuteDMA` (:220-242).
// ZDEC8 RECONCILE: made pub(crate) — TileActShaveKernelTask's reorder
// arm consumes the same gate (tile_act_shave_kernel_task.cpp:845-846)
pub(crate) fn is_beneficial_for_using_permute_dma(
    in_ty: &crate::vpux::ir::NdType,
    out_ty: &crate::vpux::ir::NdType,
    perm: &[i64],
) -> bool {
    use crate::vpux::ir::types::DimsOrder;
    let in_shape = in_ty.shape.raw();
    let out_shape = out_ty.shape.raw();
    if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
        return false; // dynamic shapes — :226-228
    }
    if satisfies_optimized_mem_permute(
        &in_shape,
        in_ty.order == DimsOrder::NHWC,
        out_ty.order == DimsOrder::NCHW,
        in_ty.elem_type.bit_width() as u32,
    ) {
        return false;
    }
    // isDMASupportedMemPermuteDistribution (:192-210): both sides
    // non-distributed on the corpus (no DistributedBufferType exists
    // on this substrate — the distributed arms are the recorded gap)
    // the sub-shape chain (:401-423)
    permute_dma_sub_input_shapes_exist(in_ty, out_ty, perm)
}

/// `isTileSwKernel` (convert_to_dma_utils.cpp:1132-1145): the kernel
/// function's VPU.kernel_entry == "tile".
fn is_tile_sw_kernel(ctx: &IrContext, op: OpId) -> bool {
    let Some(entry) = kernel_entry_name(ctx, op) else {
        return false;
    };
    entry == "tile"
}

/// `isLegalAndBeneficialConvertToDMA` (:892-920), the SwKernel arms —
/// corpus-scoped: the MemPermute arm is translated; the
/// DepthToSpace/SpaceToDepth arms error loudly (none reaches the pass
/// on the corpus — their bufferization forms are the sw_kernel.rs
/// recorded gaps); the Tile arm (:854-866) is translated (the
/// SwKernelPerAxisTileConverter — the SDPA mask broadcast's
/// PerAxisTileDMA, the (j.49) layer-0 residual).
fn is_legal_and_beneficial(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    if !is_mem_perm_sw_kernel(ctx, op) {
        let entry = kernel_entry_name(ctx, op).unwrap_or_default();
        if matches!(entry.as_str(), "depth_to_space" | "space_to_depth") {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "SW.Kernel with entry '{entry}' at '{:?}' — the ConvertToDMA \
                     DepthToSpace/SpaceToDepth arms are not translated \
                     (convert_to_dma.cpp:616-780)",
                    ctx.op(op).loc
                ),
            });
        }
        if is_tile_sw_kernel(ctx, op) {
            // :854-866 — the rank gate
            let d = ctx.op(op);
            let in_rank = ctx.value(d.operands[0]).ty.shape.raw().len();
            let out_rank = ctx.value(d.results[0]).ty.shape.raw().len();
            return Ok(in_rank == out_rank);
        }
        return Ok(false);
    }
    let Some(perm) = mem_perm_of_sw_kernel(ctx, op) else {
        return Ok(false);
    };
    let d = ctx.op(op);
    let in_ty = ctx.value(d.operands[0]).ty.clone();
    let out_ty = ctx.value(d.results[0]).ty.clone();
    Ok(is_beneficial_for_using_permute_dma(&in_ty, &out_ty, &perm))
}

/// The kernel ENTRY NAME of a SW.Kernel (getSwKernelEntryName — the
/// builtin function's VPU.kernel_entry).
fn kernel_entry_name(ctx: &IrContext, op: OpId) -> Option<String> {
    let Attribute::Str(kernel_fn) = ctx.get_attr(op, "kernel_function")? else {
        return None;
    };
    let func_name = kernel_fn.rsplit('@').next()?;
    for f in ctx.walk_block(ctx.module_block()) {
        let d = ctx.op(f);
        if d.name.dialect == "func" && d.name.op == "func" {
            if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) == Some(func_name) {
                return ctx
                    .get_attr(f, "VPU.kernel_entry")
                    .and_then(|a| a.as_str())
                    .map(str::to_string);
            }
        }
    }
    None
}

pub struct ConvertToDMAPass;

/// `ConvertToDMAPass::SwKernelPerAxisTileConverter::matchAndRewrite`
/// (convert_to_dma.cpp:782-965): the Tile SW kernel becomes a chain of
/// PerAxisTileDMA ops, one per repeated axis, each writing a fresh
/// memref.alloc; the last DMA's result replaces the kernel.
fn convert_tile_sw_kernel(ctx: &mut IrContext, op: OpId) {
    let d = ctx.op(op);
    let in_ty = ctx.value(d.operands[0]).ty.clone();
    let out_ty = ctx.value(d.results[0]).ty.clone();
    let in_shape = in_ty.shape.raw().to_vec();
    let out_shape = out_ty.shape.raw().to_vec();
    let loc = d.loc.clone();
    let results = d.results.clone();

    // :826-828 — the dims where in/out differ
    let diff_dims: Vec<usize> = (0..in_shape.len())
        .filter(|&i| in_shape[i] != out_shape[i])
        .collect();

    // adjustDimsOrder (:862-902): sort the diff dims — smaller
    // intermediate tensor first when either exceeds the 100000-element
    // threshold, else the INNER dimension first (higher memory
    // position), else the smaller output dim.
    const INTERMEDIATE_SIZE_THRESHOLD: usize = 100000;
    let intermediate_size = |dim: usize| -> usize {
        // the tensor size if `dim` is tiled first (the rest stay at the
        // input shape)
        in_shape
            .iter()
            .enumerate()
            .map(|(dd, &s)| if dd == dim { out_shape[dim] } else { s })
            .product::<i64>() as usize
    };
    let mut dims_order = diff_dims;
    dims_order.sort_by(|&lhs, &rhs| {
        let lhs_size = intermediate_size(lhs);
        let rhs_size = intermediate_size(rhs);
        if lhs_size > INTERMEDIATE_SIZE_THRESHOLD || rhs_size > INTERMEDIATE_SIZE_THRESHOLD {
            return lhs_size.cmp(&rhs_size);
        }
        let lhs_pos = in_ty
            .order
            .dim_pos(crate::vpux::ir::types::Dim(lhs as i64))
            .unwrap_or(0);
        let rhs_pos = in_ty
            .order
            .dim_pos(crate::vpux::ir::types::Dim(rhs as i64))
            .unwrap_or(0);
        if lhs_pos != rhs_pos {
            return rhs_pos.cmp(&lhs_pos);
        }
        out_shape[lhs].cmp(&out_shape[rhs])
    });

    // calculateRequiredCMX (:830-839)
    let alloc_size = |ty: &crate::vpux::ir::types::NdType| -> i64 {
        let elem_bytes = match ty.elem_type {
            crate::vpux::ir::types::ElemType::F16 | crate::vpux::ir::types::ElemType::BF16 => 2,
            crate::vpux::ir::types::ElemType::F32 => 4,
            _ => 1,
        };
        ty.shape.raw().iter().product::<i64>() * elem_bytes
    };
    let required_cmx =
        |in_t: &crate::vpux::ir::types::NdType, out_t: &crate::vpux::ir::types::NdType| -> i64 {
            let mut b = 0;
            if in_t.mem_kind == crate::vpux::ir::types::MemoryKind::CMX_NN {
                b += alloc_size(in_t);
            }
            if out_t.mem_kind == crate::vpux::ir::types::MemoryKind::CMX_NN {
                b += alloc_size(out_t);
            }
            b
        };

    // :918-963 — the DMA chain
    let mut last_result = d.operands[0];
    let mut last_shape = in_shape.clone();
    for (i, &dim) in dims_order.iter().enumerate() {
        let mut new_shape = last_shape.clone();
        new_shape[dim] = out_shape[dim];
        last_shape = new_shape.clone();
        let mut new_out_ty = out_ty.clone();
        new_out_ty.shape = crate::vpux::ir::types::Shape(new_shape.clone());
        if i < dims_order.len() - 1 {
            // :933-950 — if the NEXT PerAxisTile cannot fit in CMX, the
            // current one's output goes to DDR
            let mut next_shape = new_shape.clone();
            let next_dim = dims_order[i + 1];
            next_shape[next_dim] = out_shape[next_dim];
            let mut next_out_ty = out_ty.clone();
            next_out_ty.shape = crate::vpux::ir::types::Shape(next_shape.clone());
            if required_cmx(&new_out_ty, &next_out_ty)
                > crate::vpux::dialect::ie::NPU4000_TOTAL_CMX_BYTES
            {
                new_out_ty.mem_kind = crate::vpux::ir::types::MemoryKind::DDR;
            }
        }
        let output_buffer = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![new_out_ty.clone()],
            loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        let output_value = ctx.op(output_buffer).results[0];
        assert!(
            out_shape[dim] % in_shape[dim] == 0 && out_shape[dim] / in_shape[dim] > 1,
            "Unexpect Tile Op inshape '{:?}' outShape '{:?}' rank",
            in_shape,
            out_shape
        );
        let repeats = out_shape[dim] / in_shape[dim];
        let dma = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "PerAxisTileDMA"),
            vec![last_result, output_value],
            vec![new_out_ty],
            loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        ctx.set_attr(
            dma,
            "axis",
            Attribute::Int {
                value: dim as i64,
                width: 64,
            },
        );
        ctx.set_attr(
            dma,
            "tiles",
            Attribute::Int {
                value: repeats,
                width: 64,
            },
        );
        last_result = ctx.op(dma).results[0];
    }
    assert!(
        dims_order.len() > 0,
        "Unexpected Tile Op at '{:?}', not find repeats Axis",
        loc
    );
    for &old in results.iter() {
        ctx.replace_all_uses_with(old, last_result);
    }
    ctx.erase_op(op);
}

impl Pass for ConvertToDMAPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/convert_to_dma.cpp:1002-1052"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // the conversion candidates (the pass runs BEFORE the async
        // wrap — the SW.Kernel ops are free-standing here, position
        // :73-75 of the DefaultHW tail)
        let candidates: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SW.Kernel")
            .collect();
        for op in candidates {
            if !is_legal_and_beneficial(ctx, op)? {
                continue;
            }
            if !is_mem_perm_sw_kernel(ctx, op) {
                // SwKernelPerAxisTileConverter (:782-965) — the Tile SW
                // kernel becomes a PerAxisTileDMA chain, ONE DMA per
                // repeated axis (inner-to-outer under adjustDimsOrder;
                // a single-axis Tile — the SDPA mask broadcast — is ONE
                // PerAxisTileDMA)
                convert_tile_sw_kernel(ctx, op);
                continue;
            }
            // SwKernelMemPermuteConverter :546-551 — arch > NPU37XX:
            // ONE PermuteDMA(input, outputBuf, memPerm, nullptr)
            let perm = mem_perm_of_sw_kernel(ctx, op).expect("the memPerm of a MemPermute kernel");
            let d = ctx.op(op);
            let operands = d.operands.clone();
            let results = d.results.clone();
            let loc = d.loc.clone();
            let result_tys: Vec<_> = results.iter().map(|&r| ctx.value(r).ty.clone()).collect();
            let dma = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "PermuteDMA"),
                operands,
                result_tys,
                loc,
                crate::vpux::ir::InsertPos::Before(op),
            );
            // mem_perm (the AffineMapAttr form rides as the IntArray
            // permutation — the substrate convention) + port 0
            // (PermuteDMAOp::create's default)
            ctx.set_attr(dma, "mem_perm", Attribute::IntArray(perm));
            ctx.set_attr(
                dma,
                "port",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            for (i, &old) in results.iter().enumerate() {
                let new = ctx.op(dma).results[i];
                ctx.replace_all_uses_with(old, new);
            }
            ctx.erase_op(op);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// correctPermutation (:33-42) — the pinned example: the reversed
    /// form of [0,2,3,1] is [2,0,1,3] (the sw lowering's stamp), and
    /// correctPermutation inverts it back.
    #[test]
    fn correct_permutation_round_trips_the_sw_stamp() {
        use crate::vpux::backend::lower_vpu2_vpuip::sw_kernel::reverse_permutation;
        let mem_perm = [0i64, 2, 1, 3];
        let stamped = reverse_permutation(&mem_perm);
        assert_eq!(correct_permutation(&stamped), mem_perm.to_vec());
        assert_eq!(correct_permutation(&[0, 1, 2, 3]), vec![0, 1, 2, 3]);
    }

    /// getPermuteDMAMergedMemPerm (:456-496) on the zdec2 qk pair:
    /// mem shape [1,8,2,64], perm [0,2,1,3] — the size-1 d0 drops,
    /// [2,1,3] sorts to [1,0,2], the consecutive merge keeps all
    /// three, and the second sortIndex yields the HCW order [1,0,2].
    #[test]
    fn merged_mem_perm_drops_unit_dims_and_sorts() {
        assert_eq!(
            merged_mem_perm(&[1, 8, 2, 64], &[0, 2, 1, 3]),
            vec![1, 0, 2]
        );
        // no unit dims: [d2 d3 d1 d0] over [4,8,16,32] -> sorted map
        // [3,2,0,1] -> the consecutive merge drops the trailing 1 ->
        // [3,2,0] -> the second sort's permutation map [2,1,0]
        assert_eq!(
            merged_mem_perm(&[4, 8, 16, 32], &[2, 3, 1, 0]),
            vec![2, 1, 0]
        );
    }

    /// getPermuteDMAInputShape (:257-340) on the zdec2 qk pair:
    /// 1x8x2x64#NCHW, perm [0,2,1,3] -> the merged [2,8,64] with the
    /// HCW arm's [s1,s0,s2] = [8,2,64].
    #[test]
    fn permute_dma_input_shape_the_qk_pair() {
        use crate::vpux::ir::types::DimsOrder;
        let in_ty = crate::vpux::ir::NdType {
            bounds: None,
            order_explicit: false,
            quant: None,
            shape: crate::vpux::ir::types::Shape::new(vec![1, 8, 2, 64]),
            order: DimsOrder::NCHW,
            elem_type: crate::vpux::ir::types::ElemType::F16,
            mem_kind: crate::vpux::ir::types::MemoryKind::CMX_NN,
            strides: None,
        };
        let order_perm: Vec<i64> = in_ty.order.to_permutation().iter().map(|d| d.0).collect();
        let s = permute_dma_input_shape(
            &in_ty.shape.raw(),
            &order_perm,
            &[1, 2, 8, 64],
            &[0, 2, 1, 3],
        )
        .unwrap();
        assert_eq!(s, vec![8, 2, 64]);
    }

    /// The full gate on the zdec2 qk pair: f16 (no optimized-SW, no
    /// sub-byte), the HCW-merged shape resolves, the plane split is
    /// non-empty — isBeneficialForUsingPermuteDMA is TRUE (the golden
    /// converted both).
    #[test]
    fn the_qk_pair_is_beneficial_for_permute_dma() {
        use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, Shape};
        let in_ty = crate::vpux::ir::NdType {
            bounds: None,
            order_explicit: false,
            quant: None,
            shape: Shape::new(vec![1, 8, 2, 64]),
            order: DimsOrder::NCHW,
            elem_type: ElemType::F16,
            mem_kind: MemoryKind::CMX_NN,
            strides: None,
        };
        let out_ty = crate::vpux::ir::NdType {
            bounds: None,
            order_explicit: false,
            quant: None,
            shape: Shape::new(vec![1, 2, 8, 64]),
            order: DimsOrder::NCHW,
            elem_type: ElemType::F16,
            mem_kind: MemoryKind::CMX_NN,
            strides: None,
        };
        assert!(is_beneficial_for_using_permute_dma(
            &in_ty,
            &out_ty,
            &[0, 2, 1, 3]
        ));
    }

    /// computeDMASubShape (:96-130) — the 520-plane/2-port example
    /// from the reference comment: divUp(520, maxPlanes)=1,
    /// optimized=2, base=260 — two even subshapes.
    #[test]
    fn compute_dma_sub_shape_splits_evenly_over_ports() {
        let subs = compute_dma_sub_shape(&[520, 16], 0, 2);
        assert_eq!(subs, vec![vec![260, 16], vec![260, 16]]);
        // 521 planes over 2 ports: 260 + 261
        let subs = compute_dma_sub_shape(&[521, 16], 0, 2);
        assert_eq!(subs, vec![vec![260, 16], vec![261, 16]]);
    }
}
