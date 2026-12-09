//! VPU.AdjustMemorySpaceForSHVOps — dialect/VPU/transforms/passes/
//! adjust_memory_space_for_shv_ops.cpp (323 l), 1:1.
//!
//! **THE DDR→CMX MECHANISM** (the wave-11/12 four-residual root): the
//! pass walks every `VPUIP::SoftwareLayerOpInterface` op that
//! `willBeBufferizedToShave` keeps (the SW-kernel-to-be ops) and moves
//! its io into the CMX workspace — every DDR operand gets a
//! `VPU.CopyOp` into `CMX_NN` before the op (:158-161), every DDR
//! result is retyped to CMX in place with a `VPU.CopyOp` back to the
//! original space after it (:181-187). Those copies are the io-DMAs the
//! golden blobs carry with CMX destinations (rope's inputs at
//! 0x40218000+, the kernel output at 0x40218200 — the wave-11 finding);
//! without this pass our chain copies DDR→DDR (the recorded divergence
//! owning four section residuals: the io-copy dst words, the weights
//! copy's absence, the list-1 split, the result DMA's channel).
//!
//! # The corpus judgments
//!
//! - **The SoftwareLayerOpInterface member set** (ops.cpp:817-1000, the
//!   198-op attach list) is corpus-scoped to the members the corpus
//!   carries at the DefaultHW tail position: MatMul, RoPE, Add, Gather,
//!   AttentionDMA, Convolution, MemPermute, SoftMax, Swish, Multiply,
//!   ReLU, MaxPool8, PermuteCast, Concat, StridedSlice, Convert. Non-
//!   members are skipped silently (the reference's walk behavior).
//! - **`willBeBufferizedToShave`** (:93-101): Concat →
//!   !canBeBufferizedToCopies = false (no BoundedTensorType on the
//!   substrate); StridedSlice → the stridingLevel computation
//!   (:50-85); PermuteCast → !canBeBufferizedToCast = false; Convert →
//!   !isConvertSupportedOnDMA (NPU40XX/utils.hpp:18-33: arch ≥ 40XX —
//!   always true on the substrate — and input F32 with dst BF16/F16;
//!   the mnist head f32→f16 Convert is DMA-supported → NOT to shave,
//!   the f16→f32 sink Convert IS → moveIntoCMX, the sink chain's CMX
//!   placement owner); default → true.
//! - **`SwIoDmaOpInterface`** (specialized.td:568-571: AttentionDMA,
//!   base.td:60-72): both loops return early — the op moves its own
//!   data. Corpus: gqa-rot's AttentionDMA.
//! - **`getTotalCMXSize`** (VPU/IR/attributes.cpp:147-156): the
//!   availableMemory(CMX_NN) size minus the reserved-memory
//!   declarations — the substrate pins the NPU4000 config.Resources
//!   value (workload.rs NPU4000_CMX_PER_TILE = 1,473,536 B) with the
//!   reserved subtraction 0 (no reserved-memory modules exist on the
//!   substrate; the default compile declares none — the reference reads
//!   them from the IR's descriptor).
//! - **Auxiliary buffers** (:119-151): no corpus op carries aux
//!   buffers on the substrate (the AttentionDMA aux operand is the
//!   recorded DefaultHW skip) — the arm is vacuous.
//! - Distributed types (:67-77): none on the substrate — vacuous.

use crate::vpux::ir::types::{MemoryKind, NdType};
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The SoftwareLayerOpInterface members the corpus carries
/// (dialect/VPUIP/IR/ops.cpp:817-1000 — the corpus-scoped subset).
const SOFTWARE_LAYER_OPS: &[&str] = &[
    "MatMul",
    "RoPE",
    "Add",
    "Gather",
    "AttentionDMA",
    "Convolution",
    "MemPermute",
    "SoftMax",
    "Swish",
    "Multiply",
    "ReLU",
    "MaxPool8",
    "PermuteCast",
    "Concat",
    "StridedSlice",
    "Convert",
    // GQA8 RECONCILE: the reference's SoftwareLayerOpModel attach list
    // (dialect/VPUIP/IR/ops.cpp:795-905) carries VPU::ScatterUpdate —
    // the gqa KV-cache scatters. Without the arm the scatter operands
    // stayed DDR-rooted: AddCopyBetweenSWKernelsAndNetworkIO then
    // inserted the THREE as_reshaped ddr_copy NNDMAs the golden does
    // NOT carry (the reference's scatter inputs are the input-N-CMX
    // copies, ops 5/6/7 of the pinned schedule), and the qk_matmul
    // pad chain's source space diverged downstream.
    "ScatterUpdate",
    // GQA8 RECONCILE (2): the reference's trace census on gqa moves
    // Greater (1) and Select (1) too — both in the attach list
    // (ops.cpp:795-905). Without them the Greater's const input and
    // the Select's two f16 consts are read from DDR by the SW kernels
    // directly (no input-N-CMX DMAs — the golden's ops 10/11/12), and
    // the converted_to_f16 chains keep their DDR round trips.
    "Greater",
    "Select",
    // QWEN ROUND-3 (the -3 VPU.Copy root): the reference's attach list
    // carries VPU::EqualOp (ops.cpp:898) — the qwen2 mask idiom's
    // aten::eq is the first corpus carrier. Without the arm member 78
    // leaves the Equal's io DDR-rooted: the DHW-exit census reads
    // VPU.Copy -3 (the two operand copies + the result copy the
    // reference's AdjustMemorySpaceForSHVOps inserts at the model-root
    // mask Equal — the q3-seq-diff attribution), rippling -3
    // VPUIP.Copy / -3 memref.alloc into the bufferize exit.
    "Equal",
    // MILE-26 (the LLM graph's member-78 firing): the attach list
    // members the DeepSeek graph carries — RMS (57), BitwiseAnd (2),
    // Sin/Cos/Tile/ReduceSum (1 each). Without them member 78 inserts
    // +719 copies instead of the reference's +904 (the RMS io pairs
    // and the singleton SW ops stay DDR-rooted)
    "RMS",
    "BitwiseAnd",
    "Sin",
    "Cos",
    "Tile",
    "ReduceSum",
];

/// The SwIoDmaOpInterface members (VPU/ops/base.td:60-72; the corpus
/// carrier is AttentionDMA, specialized.td:568-571).
const SW_IO_DMA_OPS: &[&str] = &[
    "AttentionDMA",
    "AtanDma",
    "InterpolateDMA",
    "ReduceMeanDMA",
    "GatherDMA",
    "TopKDma",
    "PadDma",
    "ScatterUpdateSwDma",
];

/// utils/hw_settings.hpp:13.
const DEFAULT_CMX_ALIGNMENT: i64 = 64;

/// workload.rs NPU4000_CMX_PER_TILE (the config.Resources
/// availableMemory size; VPU/IR/attributes.cpp:147-156 with the
/// reserved subtraction 0 — no reserved-memory modules on the
/// substrate).
const TOTAL_AVAILABLE_CMX: i64 = 1_473_536;

/// NDTypeInterface::getTotalAllocSize — the compact-shape byte size
/// (elem size × the shape product; the substrate types are compact).
fn total_alloc_size(ty: &NdType) -> i64 {
    ty.shape.raw().iter().product::<i64>() * (ty.elem_type.bit_width() as i64) / 8
}

/// swizzling_utils.hpp `calculateAlignedBuffersMemoryRequirement` —
/// the sum of the sizes each aligned to `offset_alignment` (the
/// offset-alignment form: every buffer's offset advances by
/// alignTo(size, alignment); DEFAULT_CMX_SIZE_ALIGNMENT = 1).
fn aligned_buffers_requirement(sizes: &[i64], offset_alignment: i64) -> i64 {
    let mut total = 0i64;
    for &s in sizes {
        total += (s + offset_alignment - 1) / offset_alignment * offset_alignment;
    }
    total
}

/// The :50-85 `canBeBufferizedToCopies(StridedSliceOp)` striding-level
/// computation (the MaxStrideCount limit — NPU40XX DMA engine limits;
/// the 2-port 40XX limit is 2).
fn strided_slice_can_be_copies(ctx: &IrContext, op: OpId) -> bool {
    let begins = ctx
        .get_attr(op, "begins")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    if begins.len() != strides.len() || begins.is_empty() {
        return false;
    }
    let mut striding_level = 0i64;
    for i in 0..begins.len() {
        if begins[i] != 0 || strides[i] > 1 || strides[i] < -1 {
            striding_level += 1;
        }
    }
    // VPUIP::DMA::getEngineLimits(NPU40XX).getMaxStrideCount() = 2
    // (dma_limits.cpp — the 40XX table)
    striding_level <= 2
}

/// isConvertSupportedOnDMA (NPU40XX/utils.hpp:18-33): the arch gate is
/// NPU40XX+ (always true — the substrate targets the 40XX goldens) and
/// inputElementType.isF32() && (dst.isBF16() || dst.isF16()).
fn is_convert_supported_on_dma(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let od = ctx.op(op);
    // VPU_ConvertOp's `dstElemType` is a TypeAttr op argument
    // (data_type.td:39-40 — MANDATORY in the reference; getDstElemType
    // reads it). The substrate stamps `dst_elem_type` as a Str attr at
    // Convert creation (ie.rs/nce.rs) — but the LLM graph's tiling-
    // created Converts (ApplyTiling's KV arms) carry the type in the
    // RESULT only. The result's element type IS the dstElemType
    // (inferReturnTypes, convert.cpp:35-52) — the faithful fallback.
    let dst_f16 = match od.attrs.get("dst_elem_type").and_then(|a| a.as_str()) {
        Some(dst) => matches!(dst.to_lowercase().as_str(), "f16" | "bf16"),
        None => {
            let out = ctx.value_type(od.results[0]).elem_type;
            matches!(
                out,
                crate::vpux::ir::types::ElemType::F16 | crate::vpux::ir::types::ElemType::BF16
            )
        }
    };
    let in_f32 = ctx.value_type(od.operands[0]).elem_type == crate::vpux::ir::types::ElemType::F32;
    Ok(in_f32 && dst_f16)
}

/// willBeBufferizedToShave (:93-101).
fn will_be_bufferized_to_shave(ctx: &IrContext, op: OpId) -> Result<bool, PassError> {
    let name = ctx.op(op).name.op.as_str();
    match name {
        // canBeBufferizedToCopies(ConcatOp) = !BoundedTensorType = true
        // → NOT to shave
        "Concat" => Ok(false),
        "StridedSlice" => Ok(!strided_slice_can_be_copies(ctx, op)),
        // canBeBufferizedToCast = !BoundedTensorType = true → NOT to
        // shave
        "PermuteCast" => Ok(false),
        // !isConvertSupportedOnDMA (NPU40XX/utils.hpp:18-33)
        "Convert" => Ok(!is_convert_supported_on_dma(ctx, op)?),
        _ => Ok(true),
    }
}

/// CMXIndices (:44-47).
struct CmxIndices {
    operands: std::collections::BTreeSet<usize>,
    results: std::collections::BTreeSet<usize>,
}

/// getOptimalCMXPlacement (:199-312) — the all-fit fast path plus the
/// maximal-subset search (every subset, the aligned requirement, sorted
/// ascending, the last subset under the limit).
fn get_optimal_cmx_placement(ctx: &IrContext, op: OpId) -> CmxIndices {
    let operands = ctx.op(op).operands.clone();
    let results = ctx.op(op).results.clone();
    let n_in = operands.len();
    let mut merged: Vec<ValueId> = Vec::with_capacity(n_in + results.len());
    merged.extend(operands.iter().copied());
    merged.extend(results.iter().copied());
    let io_cmx_sizes: Vec<i64> = merged
        .iter()
        .map(|&v| total_alloc_size(&ctx.value(v).ty))
        .collect();

    let required_for_all = aligned_buffers_requirement(&io_cmx_sizes, DEFAULT_CMX_ALIGNMENT);
    let mut inputs_for_cmx = std::collections::BTreeSet::new();
    let mut outputs_for_cmx = std::collections::BTreeSet::new();
    if required_for_all <= TOTAL_AVAILABLE_CMX {
        for i in 0..n_in {
            inputs_for_cmx.insert(i);
        }
        for r in 0..results.len() {
            outputs_for_cmx.insert(r);
        }
        return CmxIndices {
            operands: inputs_for_cmx,
            results: outputs_for_cmx,
        };
    }

    // the maximal-subset search: enumerate every subset (the reference's
    // recursive genSubsets), compute each requirement, sort ascending,
    // take the last under the limit
    let n = merged.len();
    let mut subsets: Vec<(Vec<usize>, i64)> = Vec::new();
    let mut aux: Vec<usize> = Vec::new();
    gen_subsets(n, 0, &mut aux, &mut subsets, &io_cmx_sizes);
    subsets.sort_by_key(|p| p.1);
    let mut subset_idx = None;
    for (idx, (_, req)) in subsets.iter().enumerate() {
        if *req > TOTAL_AVAILABLE_CMX {
            if idx > 0 {
                subset_idx = Some(idx - 1);
            }
            break;
        }
    }
    if let Some(si) = subset_idx.map(|s| s.min(subsets.len() - 1)) {
        for &idx in &subsets[si].0 {
            if idx < n_in {
                inputs_for_cmx.insert(idx);
            } else {
                outputs_for_cmx.insert(idx - n_in);
            }
        }
    }
    CmxIndices {
        operands: inputs_for_cmx,
        results: outputs_for_cmx,
    }
}

fn gen_subsets(
    n: usize,
    current: usize,
    aux: &mut Vec<usize>,
    subsets: &mut Vec<(Vec<usize>, i64)>,
    sizes: &[i64],
) {
    let req: i64 = aux.iter().map(|&i| sizes[i]).sum();
    subsets.push((aux.clone(), req));
    for i in current..n {
        aux.push(i);
        gen_subsets(n, i + 1, aux, subsets, sizes);
        aux.pop();
    }
}

/// `changeMemSpace` — the same type with the memory kind replaced.
fn with_mem_kind(ty: &NdType, kind: MemoryKind) -> NdType {
    crate::vpux::ir::types::NdType::new(
        crate::vpux::ir::types::Shape(ty.shape.0.clone()),
        ty.order,
        ty.elem_type,
        kind,
    )
}

/// moveIntoCMX (:119-188).
fn move_into_cmx(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    let name = ctx.op(op).name.clone();
    let cmx_indices = get_optimal_cmx_placement(ctx, op);

    // :125-161 — the operand side
    let operand_count = ctx.op(op).operands.len();
    for i in 0..operand_count {
        if !cmx_indices.operands.contains(&i) {
            continue;
        }
        let input = ctx.op(op).operands[i];
        if ctx.value_type(input).mem_kind == MemoryKind::CMX_NN {
            continue;
        }
        // :153-155 — SwIoDmaOpInterface: the op moves its own data
        if SW_IO_DMA_OPS.contains(&name.op.as_str()) {
            continue;
        }
        let orig_ty = ctx.value_type(input).clone();
        let loc = crate::vpux::dialect::ie::take_op_loc(ctx, op, &format!("input-{i}-CMX"));
        let copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPU", "Copy"),
            vec![input],
            vec![with_mem_kind(&orig_ty, MemoryKind::CMX_NN)],
            Some(loc),
            InsertPos::Before(op),
        );
        let copied = ctx.op(copy).results[0];
        crate::vpux::dialect::ie::set_operand(ctx, op, i, copied);
    }

    // :163-165 — SwIoDmaOpInterface: the result side returns early too
    if SW_IO_DMA_OPS.contains(&name.op.as_str()) {
        return Ok(());
    }

    // :167-187 — the result side: retype to CMX in place + a Copy back
    // to the ORIGINAL space
    let results: Vec<ValueId> = ctx.op(op).results.clone();
    for (r, orig_output) in results.iter().enumerate() {
        if !cmx_indices.results.contains(&r) {
            continue;
        }
        let orig_ty = ctx.value_type(*orig_output).clone();
        if orig_ty.mem_kind == MemoryKind::CMX_NN {
            continue;
        }
        ctx.values[orig_output.0 as usize].ty = with_mem_kind(&orig_ty, MemoryKind::CMX_NN);
        let loc = crate::vpux::dialect::ie::take_op_loc(ctx, op, "output-DDR");
        let copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPU", "Copy"),
            vec![*orig_output],
            vec![orig_ty],
            Some(loc),
            InsertPos::After(op),
        );
        let copied = ctx.op(copy).results[0];
        crate::vpux::dialect::ie::replace_all_uses_except(ctx, *orig_output, copied, copy);
    }
    Ok(())
}

/// The pass (`safeRunOnFunc`, :57-89).
pub struct AdjustMemorySpaceForSHVOpsPass;

impl Pass for AdjustMemorySpaceForSHVOpsPass {
    fn name(&self) -> &'static str {
        "VPU.AdjustMemorySpaceForSHVOps"
    }
    fn reference(&self) -> &'static str {
        "dialect/VPU/transforms/passes/adjust_memory_space_for_shv_ops.cpp:57-89"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let ops: Vec<OpId> = module.block(body).ops.clone();
            for op in ops {
                let name = module.op(op).name.clone();
                if name.dialect != "VPU" || !SOFTWARE_LAYER_OPS.contains(&name.op.as_str()) {
                    continue;
                }
                if !will_be_bufferized_to_shave(module, op)? {
                    continue;
                }
                move_into_cmx(module, op)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName as N};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn f32(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F32, MemoryKind::DDR)
    }

    fn i8(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::I8, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// THE MECHANISM: an SW op (RoPE) with DDR io gets input copies
    /// into CMX + its result retyped to CMX with a copy back — the
    /// golden's io-DMA form (the wave-11 finding: inputs at
    /// 0x40218000+, the kernel output in CMX).
    #[test]
    fn shv_op_io_moves_into_cmx() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let rope = {
            let a1 = ctx.add_block_arg(body, f16(vec![1, 4, 64], DimsOrder::CWH));
            let a2 = ctx.add_block_arg(body, f16(vec![1, 4, 64], DimsOrder::CWH));
            let a3 = ctx.add_block_arg(body, f16(vec![1, 4, 64], DimsOrder::CWH));
            let mut b = OpBuilder::new(&mut ctx);
            let rope = b.create(
                N::new("VPU", "RoPE"),
                vec![a1, a2, a3],
                vec![f16(vec![1, 4, 64], DimsOrder::CWH)],
                body,
            );
            b.ctx()
                .set_attr(rope, "mode", Attribute::Opaque("PAIRWISE".into()));
            let rv = b.ctx().op(rope).results[0];
            b.create(N::new("func", "return"), vec![rv], vec![], body);
            rope
        };
        AdjustMemorySpaceForSHVOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // 3 input copies into CMX + 1 output copy back to DDR
        let copies: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "Copy")
            .collect();
        assert_eq!(copies.len(), 4);
        for (i, &c) in copies.iter().enumerate() {
            let in_cmx = ctx.value_type(ctx.op(c).operands[0]).mem_kind == MemoryKind::CMX_NN;
            let out_cmx = ctx.value_type(ctx.op(c).results[0]).mem_kind == MemoryKind::CMX_NN;
            if i < 3 {
                assert!(out_cmx, "input copy {i} writes CMX");
                assert!(!in_cmx);
                assert!(ctx.op(c).loc.as_deref().unwrap_or("").contains("input-"));
            } else {
                assert!(in_cmx, "the output copy reads the CMX result");
                assert!(!out_cmx);
                assert_eq!(ctx.op(c).loc.as_deref(), Some("output-DDR"));
            }
        }
        // the RoPE's operands now read the CMX copies; its result is
        // CMX-typed
        for &o in &ctx.op(rope).operands {
            assert_eq!(ctx.value_type(o).mem_kind, MemoryKind::CMX_NN);
        }
        assert_eq!(
            ctx.value_type(ctx.op(rope).results[0]).mem_kind,
            MemoryKind::CMX_NN
        );
        // the return reads the output copy (replaceAllUsesExcept)
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "return")
            .unwrap();
        assert_eq!(
            ctx.value_type(ctx.op(ret).operands[0]).mem_kind,
            MemoryKind::DDR
        );
    }

    /// QWEN ROUND-3: the Equal arm — the qwen2 mask idiom's aten::eq
    /// is the first Equal carrier (ops.cpp:898). Without the arm the
    /// Equal's io stays DDR-rooted (the -3 VPU.Copy root: two operand
    /// copies + the result copy).
    #[test]
    fn equal_io_moves_into_cmx() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let equal = {
            let a1 = ctx.add_block_arg(body, f32(vec![1, 1, 1, 64], DimsOrder::NHWC));
            let cst_val = {
                let mut b = OpBuilder::new(&mut ctx);
                let c = b.create(
                    N::new("const", "Declare"),
                    vec![],
                    vec![f32(vec![1, 1, 1, 1], DimsOrder::NHWC)],
                    body,
                );
                b.ctx().op(c).results[0]
            };
            let mut b = OpBuilder::new(&mut ctx);
            let eq = b.create(
                N::new("VPU", "Equal"),
                vec![a1, cst_val],
                vec![i8(vec![1, 1, 1, 64], DimsOrder::NHWC)],
                body,
            );
            let rv = b.ctx().op(eq).results[0];
            b.create(N::new("func", "return"), vec![rv], vec![], body);
            eq
        };
        AdjustMemorySpaceForSHVOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let copies: Vec<OpId> = ctx
            .walk_block(body)
            .into_iter()
            .filter(|&o| ctx.op(o).name.op == "Copy")
            .collect();
        // 2 input copies (the activation + the const) + 1 output copy
        assert_eq!(copies.len(), 3);
        for &o in &ctx.op(equal).operands {
            assert_eq!(ctx.value_type(o).mem_kind, MemoryKind::CMX_NN);
        }
        assert_eq!(
            ctx.value_type(ctx.op(equal).results[0]).mem_kind,
            MemoryKind::CMX_NN
        );
    }

    /// SwIoDma ops are skipped (the op moves its own data).
    #[test]
    fn sw_io_dma_ops_are_skipped() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let a1 = ctx.add_block_arg(body, f16(vec![1, 4, 64], DimsOrder::CWH));
            let mut b = OpBuilder::new(&mut ctx);
            let dma = b.create(
                N::new("VPU", "AttentionDMA"),
                vec![a1],
                vec![f16(vec![1, 4, 64], DimsOrder::CWH)],
                body,
            );
            let dv = b.ctx().op(dma).results[0];
            b.create(N::new("func", "return"), vec![dv], vec![], body);
        }
        AdjustMemorySpaceForSHVOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name.op == "Copy"));
    }

    /// Non-SW ops and the willBeBufferizedToShave=false members
    /// (PermuteCast — the cast path) are untouched.
    #[test]
    fn non_shv_forms_are_untouched() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let a1 = ctx.add_block_arg(body, f16(vec![1, 4, 8, 8], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let pc = b.create(
                N::new("VPU", "PermuteCast"),
                vec![a1],
                vec![f16(vec![1, 4, 8, 8], DimsOrder::NHCW)],
                body,
            );
            let pv = b.ctx().op(pc).results[0];
            let rs = b.create(
                N::new("VPU", "Reshape"),
                vec![pv],
                vec![f16(vec![1, 256], DimsOrder::CWH)],
                body,
            );
            b.ctx()
                .set_attr(rs, "shape", Attribute::IntArray(vec![1, 256]));
            let rv = b.ctx().op(rs).results[0];
            b.create(N::new("func", "return"), vec![rv], vec![], body);
        }
        AdjustMemorySpaceForSHVOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name.op == "Copy"));
        assert!(!ops.iter().any(|&o| ctx.op(o).name.op == "RoPE"));
    }

    /// The Convert arm (isConvertSupportedOnDMA, NPU40XX/utils.hpp:18-33):
    /// f32→f16 is DMA-supported → NOT moved to shave; f16→f32 is NOT
    /// supported → moved (the mnist sink chain's owner).
    #[test]
    fn convert_arm_is_convert_supported_on_dma() {
        // f16 -> f32: NOT DMA-supported → moveIntoCMX fires
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let a1 = ctx.add_block_arg(body, f16(vec![1, 8], DimsOrder::CWH));
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                N::new("VPU", "Convert"),
                vec![a1],
                vec![NdType::new(
                    Shape(vec![1, 8]),
                    DimsOrder::CWH,
                    ElemType::F32,
                    MemoryKind::DDR,
                )],
                body,
            );
            b.ctx()
                .set_attr(conv, "dst_elem_type", Attribute::Str("f32".into()));
            let cv = b.ctx().op(conv).results[0];
            b.create(N::new("func", "return"), vec![cv], vec![], body);
        }
        AdjustMemorySpaceForSHVOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // 1 input copy into CMX + 1 output copy back to DDR
        assert_eq!(
            ops.iter().filter(|&&o| ctx.op(o).name.op == "Copy").count(),
            2
        );
        let kernel = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "Convert")
            .unwrap();
        assert_eq!(
            ctx.value_type(ctx.op(kernel).operands[0]).mem_kind,
            MemoryKind::CMX_NN
        );
        assert_eq!(
            ctx.value_type(ctx.op(kernel).results[0]).mem_kind,
            MemoryKind::CMX_NN
        );

        // f32 -> f16: DMA-supported → untouched (the head ConvertDMA)
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let a1 = ctx.add_block_arg(body, f16(vec![1, 8], DimsOrder::CWH));
            // operand is f32, dst f16
            let a2 = ctx.add_block_arg(
                body,
                NdType::new(
                    Shape(vec![1, 8]),
                    DimsOrder::CWH,
                    ElemType::F32,
                    MemoryKind::DDR,
                ),
            );
            let _ = a1;
            let mut b = OpBuilder::new(&mut ctx);
            let conv = b.create(
                N::new("VPU", "Convert"),
                vec![a2],
                vec![f16(vec![1, 8], DimsOrder::CWH)],
                body,
            );
            b.ctx()
                .set_attr(conv, "dst_elem_type", Attribute::Str("f16".into()));
            let cv = b.ctx().op(conv).results[0];
            b.create(N::new("func", "return"), vec![cv], vec![], body);
        }
        AdjustMemorySpaceForSHVOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name.op == "Copy"));
    }

    /// The all-fit placement: every io enters the CMX indices (the
    /// corpus fast path — rope-class tensors are far under the
    /// NPU4000 CMX size).
    #[test]
    fn all_io_fits_in_cmx() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let a1 = ctx.add_block_arg(body, f16(vec![1, 128], DimsOrder::CWH));
            let a2 = ctx.add_block_arg(body, f16(vec![1, 128], DimsOrder::CWH));
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                N::new("VPU", "Add"),
                vec![a1, a2],
                vec![f16(vec![1, 128], DimsOrder::CWH)],
                body,
            );
            let av = b.ctx().op(add).results[0];
            b.create(N::new("func", "return"), vec![av], vec![], body);
        }
        AdjustMemorySpaceForSHVOpsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // 2 input copies + 1 output copy
        assert_eq!(
            ops.iter().filter(|&&o| ctx.op(o).name.op == "Copy").count(),
            3
        );
    }
}
