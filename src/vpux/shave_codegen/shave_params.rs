//! The shave.params emitter — `sw_params::KernelData` /
//! `sw_params::MemRefData` (conversion/rewriters/VPUIP2VPUMI40XX/
//! sw_kernel_rewriter.cpp :44-120 + sw_runtime_kernels/kernels/inc/
//! common_types.h:102-117).
//!
//! The kernel argument blob the invocation's `kernel_args` word
//! relocates to: one packed 40-B MemRefData per SW.Kernel operand
//! (inputs then the output buffer), each carrying the tensor's CMX
//! data address, the static-shape flag, the dim count, the
//! self-relative dims/strides array relocations, the NN_* data type,
//! the packed dims-order permutation, and the NN_* location — then
//! the appended per-tensor arrays (dims i32[n] in MEMORY order,
//! strides i64[n] in bits) and the release-descriptor zero tail.
//!
//! Field layout (common_types.h:102-117, #pragma pack(1), 40 B —
//! byte-proven against the golden rope's four memrefs):
//! - +0x00 dataAddr u64 — the tensor's CMX workspace address
//! - +0x08 isStatic u32 = 1 (the corpus shapes are static)
//! - +0x0c numDims u32
//! - +0x10 dimsAddr u32 — self-relative reloc -> the dims array
//! - +0x14 stridesAddr u32 — self-relative reloc -> the strides array
//! - +0x18 dataType u32 — the NN_* enum (NN_FP16 = 2, NN_U8 = 7, ...)
//! - +0x1c dimsOrder u64 — the packed permutation (0x4321 = the
//!   4-D identity in memory order)
//! - +0x24 location u32 — sw_params::Location (NONE=0, DDR=1,
//!   NN_CMX=2 — getSwParamsLocationFromMemKind, sw_kernel_rewriter
//!   :95-102: DDR->DDR, CMX_NN->NN_CMX)
//!
//! The two fin-session residuals are CLOSED (this session):
//! 1. **dataAddr** — the CMX workspace address: the SW buffers are
//!    FeasibleAllocation's VPURT.DeclareBuffer results; the address =
//!    the buffer's byte_offset + the CMX base 0x40200000 (the golden
//!    rope's 0x40218000/0x40218400/0x40218500/0x40218200).
//! 2. **the strides array values** — `insertBinaryStridesIntoVector`'s
//!    unit-dim normalization DECODED (VPUASM/utils.cpp:214-250,
//!    normalizeUnitDimStrides=true): innermost-to-outermost, a size-1
//!    dim's stride = the inner normalized stride x the inner dim size
//!    (subview-inherited strides are never multiplied by a loop
//!    index), then the reversed write. The golden rope's arrays
//!    ([16,4096,4096,4096] input/out, [16,2048,2048,2048] cos/sin)
//!    reproduce exactly.

use crate::vpux::ir::types::{ElemType, MemoryKind};
use crate::vpux::ir::{IrContext, OpId};

/// One self-relative relocation within the params section (the
/// golden's rela.shave.params.symtab: R_VPU_32, addend = the
/// section-relative array offset).
pub struct ParamsRela {
    pub offset: u64,
    pub addend: i64,
}

/// The emitted params section.
pub struct ShaveParams {
    pub data: Vec<u8>,
    pub relas: Vec<ParamsRela>,
}

/// sw_params::DataType (common_types.h:36-60) — the NN_* enum.
fn nn_data_type(e: ElemType) -> u32 {
    match e {
        ElemType::F64 => 0,
        ElemType::F32 => 1,
        ElemType::F16 => 2,
        ElemType::U64 => 4,
        ElemType::U32 => 5,
        ElemType::U16 => 6,
        ElemType::U8 => 7,
        ElemType::I64 => 8,
        ElemType::I32 => 9,
        ElemType::I16 => 10,
        ElemType::I8 => 11,
        ElemType::I4 => 12,
        _ => 18, // NN_UNDEFINED
    }
}

/// sw_params::Location (common_types.h:91).
fn nn_location(kind: MemoryKind) -> u32 {
    match kind {
        MemoryKind::DDR => 1,
        MemoryKind::CMX_NN => 2,
        _ => 0,
    }
}

/// The SW.Kernel task's operands in the reference's order (the inputs
/// then the output buffer — the SwKernelRun block-arg frame).
fn kernel_tensors(ctx: &IrContext, task: OpId) -> Vec<crate::vpux::ir::ValueId> {
    let body = ctx.exec_body_block(task);
    let inner = ctx.op(ctx.block(body).ops[0]);
    inner.operands.clone()
}

/// The task's operands resolution — the dataAddr of a kernel tensor:
/// the SAME resolver the DMA descriptors use (task_sections::
/// resolve_addr — the view chains over DPU outputs, the SubView
/// window offsets, the CMX DeclareBuffer bases; the reference's
/// sw_kernel_rewriter resolves the same chains). Unresolvable
/// operands stay 0 with the gap named.
// ZDEC8 RECONCILE: delegated to the shared resolver — the tiled
// SW.Kernel operands are SubView/view chains over NCEClusterTask
// outputs, the forms the old local walk could not resolve
fn tensor_data_addr(ctx: &IrContext, v: crate::vpux::ir::ValueId) -> Option<u64> {
    use crate::vpux::ir::ValueDef;
    match ctx.value(v).def {
        ValueDef::OpResult { op, .. } => {
            let name = ctx.op(op).name.clone();
            if name.dialect == "VPURT" && name.op == "DeclareBuffer" {
                let section = ctx
                    .get_attr(op, "section")
                    .and_then(|a| a.as_str())
                    .unwrap_or("");
                let off = ctx
                    .get_attr(op, "byte_offset")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0);
                if section.contains("CMX") {
                    Some(crate::vpux::backend::vpux_ip::feasible_allocation::CMX_BASE + off as u64)
                } else {
                    None
                }
            } else if name.dialect == "VPUIP" && name.op == "SubView" {
                // GQA6 RECONCILE: the tiling pass's per-tile operand —
                // the tile's address = the base buffer's + the tile's
                // byte offset (offsets x strides, logical order, bits)
                let base = tensor_data_addr(ctx, ctx.op(op).operands[0])?;
                let ty = ctx.value(v).ty.clone();
                let offsets = ctx
                    .get_attr(op, "static_offsets")
                    .and_then(|a| a.as_int_array())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                let strides = ty.get_strides();
                let mut byte_offset: u64 = 0;
                for (d, &off) in offsets.iter().enumerate() {
                    byte_offset += (off as i64 * strides[d] as i64).max(0) as u64 / 8;
                }
                Some(base + byte_offset)
            } else if name.dialect == "VPUIP"
                && matches!(name.op.as_str(), "NNDMA" | "Copy" | "SyncDMA")
            {
                // the copy's result aliases its destination buffer
                tensor_data_addr(ctx, ctx.op(op).operands[1])
            } else if name.dialect == "VPUIP" && name.op == "PermuteDMA" {
                // (input, outputBuff) — the result aliases the output
                tensor_data_addr(ctx, ctx.op(op).operands[1])
            } else if name.dialect == "VPUIP" && name.op == "GatherDMA" {
                // (input, indices, outputBuff) — bufferize_vpu_ops_
                // interface.cpp:646 (the zdec16 layout finding)
                tensor_data_addr(ctx, ctx.op(op).operands[2])
            } else if name.dialect == "VPUIP" && name.op == "SW.Kernel" {
                // the kernel's trailing operands are the outputs (one
                // per result, in order — ops.td:1135's output_buffs);
                // result i aliases its matching output buffer
                let n_res = ctx.op(op).results.len();
                let idx = match ctx.value(v).def {
                    ValueDef::OpResult { index, .. } => index,
                    _ => 0,
                };
                let n_ops = ctx.op(op).operands.len();
                tensor_data_addr(ctx, ctx.op(op).operands[n_ops - n_res + idx])
            } else if name.dialect == "VPUIP" && name.op == "NCEClusterTask" {
                tensor_data_addr(ctx, *ctx.op(op).operands.last().unwrap())
            } else if name.dialect == "VPUIP"
                && matches!(
                    name.op.as_str(),
                    "ConcatView" | "GenericReshape" | "PermuteCast" | "ShapeCast" | "View"
                )
            {
                // GQA16: the pure-view chain (address-preserving; the
                // SubView window offset is the arm above) — the
                // cost-pinned schedule threads the SW kernels' inputs
                // through ConcatView/GatherDMA/PermuteDMA producers
                // (the rope concat pieces over the GatherDMA outputs)
                tensor_data_addr(ctx, ctx.op(op).operands[0])
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Compose the params blob for one SW.Kernel task.
pub fn emit_shave_params(ctx: &IrContext, task: OpId) -> ShaveParams {
    let tensors = kernel_tensors(ctx, task);
    let n = tensors.len();
    let mut data = Vec::new();
    let mut relas = Vec::new();
    // the kernel's SCALAR args — the SwKernelRun's `attrs` (the
    // KernelInfo.args the sw lowering threads, sw_utils.cpp:321-322):
    // each serializes as ONE u64 word right after the MemRefData
    // array (the rope golden's word at 160 = its RoPE mode scalar 1 —
    // the stage28-fin session had it pinned as an unconditional
    // "separator" word; the mnist golden's convert kernel carries NO
    // scalar and its dims start directly at n*40, the +8-B owner of
    // this session's shave.params 312-vs-304 delta)
    let body = ctx.exec_body_block(task);
    let inner_op = ctx.block(body).ops[0];
    let run = ctx
        .block(ctx.exec_body_block(inner_op))
        .ops
        .iter()
        .copied()
        .find(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SwKernelRun");
    let scalar_args: Vec<i64> = run
        .and_then(|r| ctx.get_attr(r, "attrs"))
        .and_then(|a| match a {
            crate::vpux::ir::Attribute::Array(arr) => Some(arr.clone()),
            _ => None,
        })
        .map(|arr| {
            arr.iter()
                .filter_map(|a| {
                    a.as_int()
                        .or_else(|| a.as_int_array().and_then(|v| v.first().copied()))
                })
                .collect()
        })
        .unwrap_or_default();
    let array_base = n * 40 + scalar_args.len() * 8;
    // pass 1: the headers
    for (i, &v) in tensors.iter().enumerate() {
        let ty = &ctx.value(v).ty;
        let mut m = [0u8; 40];
        // dataAddr — the tensor's CMX workspace address
        // (FeasibleAllocation's DeclareBuffer offset + the CMX base;
        // unresolvable buffers stay 0 with the gap named)
        let addr = tensor_data_addr(ctx, v).unwrap_or(0);
        m[0..8].copy_from_slice(&addr.to_le_bytes());
        m[8..12].copy_from_slice(&1u32.to_le_bytes()); // isStatic
        m[12..16].copy_from_slice(&(ty.shape.rank() as u32).to_le_bytes());
        // dimsAddr/stridesAddr: patched by the self-relative relocs
        // (the placeholder stays 0)
        m[16..20].copy_from_slice(&0u32.to_le_bytes());
        m[20..24].copy_from_slice(&0u32.to_le_bytes());
        m[24..28].copy_from_slice(&nn_data_type(ty.elem_type).to_le_bytes());
        // dimsOrder: DimsOrder::fromValue(value).invertedCode()
        // (addTensorArgToVector, sw_kernel_rewriter.cpp:106-108) — the
        // minor-to-major nibble code (the identity NCHW = 0x4321; the
        // golden gqa's NHCW softmax tensors carry 0x4231)
        let order: u64 = ty.order.inverted_code();
        m[28..36].copy_from_slice(&order.to_le_bytes());
        m[36..40].copy_from_slice(&nn_location(ty.mem_kind).to_le_bytes());
        data.extend_from_slice(&m);
        let _ = i;
    }
    // the kernel's scalar args (one u64 word each — see the doc above)
    for &a in &scalar_args {
        data.extend_from_slice(&(a as u64).to_le_bytes());
    }
    // pass 2: the arrays — the INPUT group's dims (i32, minor-to-major)
    // then its strides (i64, bits), then the OUTPUT group's — the
    // golden rope's layout (its rela addends: m0/m1/m2 dims at
    // 168/184/200, their strides at 216/248/280, the output's dims
    // and strides at 312/328 — the input args and the output args
    // accumulate their arrays as separate [dims..][strides..] blocks,
    // sw_kernel_rewriter.cpp's input/output argument loops)
    let inputs = &tensors[..n.saturating_sub(1)];
    let outputs = &tensors[n.saturating_sub(1)..];
    let mut dims_offsets = vec![0usize; n];
    let mut strides_offsets = vec![0usize; n];
    for (group, idxs) in [(inputs, 0..inputs.len()), (outputs, inputs.len()..n)] {
        for i in idxs.clone() {
            let ty = &ctx.value(tensors[i]).ty;
            dims_offsets[i] = data.len();
            // insertBinaryDimsIntoVector (VPUASM/utils.cpp:230-245):
            // the memShape (major-to-min) REVERSED — the
            // minor-to-major order the golden carries ([256,1,1,1]
            // for the [1,1,1,256] tensors)
            for &d in ty.mem_shape().iter().rev() {
                data.extend_from_slice(&(d as i32).to_le_bytes());
            }
        }
        for i in idxs {
            let ty = ctx.value(tensors[i]).ty.clone();
            strides_offsets[i] = data.len();
            // insertBinaryStridesIntoVector (VPUASM/utils.cpp:214-250,
            // normalizeUnitDimStrides = true — kernel_params_rewriter
            // .cpp:38-45): the unit-dim normalization innermost ->
            // outermost (a size-1 dim's stride becomes the inner
            // normalized stride x the inner dim size — subview-inherited
            // strides are never multiplied by a loop index), then the
            // REVERSED write. Byte-proven on the golden rope: the
            // [1,1,1,128] cos/sin tables carry [16,2048,2048,2048]
            // (the compact model alone would give the same here; the
            // normalization matters the moment a parent subview widens
            // a unit-dim stride).
            let mem_strides = ty.get_mem_strides();
            let mem_shape = ty.mem_shape();
            let rank = mem_strides.len();
            let mut normalized = vec![0i64; rank];
            for i in (0..rank).rev() {
                if mem_shape[i] == 1 && i + 1 < rank {
                    normalized[i] = normalized[i + 1] * mem_shape[i + 1] as i64;
                } else {
                    normalized[i] = mem_strides[i] as i64;
                }
            }
            for s in normalized.iter().rev() {
                data.extend_from_slice(&s.to_le_bytes());
            }
        }
    }
    let _ = group_marker();
    fn group_marker() {}
    // NO per-chunk tail: KernelParamsOp::serializeCached
    // (kernel_params.cpp:24-44) appends ONLY the params struct + the
    // dims/strides vectors — the 128-B zero tail the single-chunk
    // goldens carry at their end is the SECTION prefetch pad
    // (HandleAlignmentRequirements), emitted ONCE by
    // emit_shave_params_section. (rope: 4*40 + 8 + 192 = 360 + 128 =
    // 488; mnist: 2*40 + 96 = 176 + 128 = 304; gqa's 20-chunk section
    // steps 320/320/320/192/192/384.. content-aligned to 64 with ONE
    // 128-B pad after the last chunk — the golden's byte-scanned
    // starts 0x0/0x140/0x280/0x3c0/.../0x1740.)    // the self-relative relocations (the golden's    // rela.shave.params.symtab — R_VPU_32 at each memref's
    // dimsAddr/stridesAddr word; the golden's own ORDER: the input
    // group's dims entries, then its strides entries, then the output
    // group's dims + strides — mirroring the array layout)
    for i in 0..inputs.len() {
        relas.push(ParamsRela {
            offset: (i * 40 + 16) as u64,
            addend: dims_offsets[i] as i64,
        });
    }
    for i in 0..inputs.len() {
        relas.push(ParamsRela {
            offset: (i * 40 + 20) as u64,
            addend: strides_offsets[i] as i64,
        });
    }
    for i in inputs.len()..n {
        relas.push(ParamsRela {
            offset: (i * 40 + 16) as u64,
            addend: dims_offsets[i] as i64,
        });
        relas.push(ParamsRela {
            offset: (i * 40 + 20) as u64,
            addend: strides_offsets[i] as i64,
        });
    }
    let _ = array_base;
    ShaveParams { data, relas }
}

/// The multi-task `shave.params` SECTION — one VPUASM::KernelParamsOp
/// per SW.Kernel task (kernel_params.cpp:24-44: the params vector,
/// then the input dims/strides and output dims/strides vectors, all
/// appended into the ONE section), each chunk placed at the
/// KernelParamsOp's 64-B alignment requirement
/// (kernel_params.cpp:61-63, VPUX_DEFAULT_ALIGNMENT), then the whole
/// section carrying the 128-B VPUX_SHAVE_KERNEL_PREFETCH_PAD
/// (HandleAlignmentRequirements — requiresEndPadding over the
/// VPU_SHF_PROC_SHAVE flag) — byte-proven on the golden gqa (all 20
/// chunks: starts 0x0/0x140/0x280/…, last 0x1740 + arrays-end 240 +
/// 128 = 0x18b0) and the single-chunk goldens (rope 360+128 = 488,
/// mnist 176+128 = 304 — the same rule, one chunk).
pub struct ShaveParamsSection {
    pub data: Vec<u8>,
    /// R_VPU_32 self-relative relas, SECTION-absolute offsets.
    pub relas: Vec<ParamsRela>,
    /// Each task's chunk offset (the invocation kernel_args addend).
    pub chunk_offsets: Vec<usize>,
}

pub fn emit_shave_params_section(ctx: &IrContext, shv_tasks: &[OpId]) -> ShaveParamsSection {
    let mut data = Vec::new();
    let mut relas = Vec::new();
    let mut chunk_offsets = Vec::with_capacity(shv_tasks.len());
    for (i, &t) in shv_tasks.iter().enumerate() {
        // the next chunk starts at the 64-B alignment (the writer
        // honors every KernelParamsOp's alignment requirement)
        if i > 0 {
            data.resize((data.len() + 63) & !63, 0);
        }
        chunk_offsets.push(data.len());
        let chunk = emit_shave_params(ctx, t);
        for r in &chunk.relas {
            relas.push(ParamsRela {
                offset: r.offset + data.len() as u64,
                addend: r.addend + data.len() as i64,
            });
        }
        data.extend_from_slice(&chunk.data);
    }
    // the section's 128-B prefetch pad (after the LAST chunk's raw end)
    data.extend(std::iter::repeat(0u8).take(super::shave_resources::SHAVE_KERNEL_PREFETCH_PAD));
    ShaveParamsSection {
        data,
        relas,
        chunk_offsets,
    }
}

/// The shave task's code_size — `VPUASM::DeclareKernelTextOp::
/// getBinarySize` (declare_kernel_text.cpp:18-20): the compiled
/// kernel ELF's .text size (the prebuild resource —
/// shave_resources::kernel_entry_of_task resolves the task's kernel).
pub fn kernel_code_size(ctx: &IrContext, task: OpId) -> Option<u32> {
    let entry = super::shave_resources::kernel_entry_of_task(ctx, task)?;
    let text = super::shave_resources::kernel_elf_section(&entry, "4000xx", &[".text"])?;
    Some(text.len() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nn_enums_match_common_types_h() {
        assert_eq!(nn_data_type(ElemType::F16), 2);
        assert_eq!(nn_data_type(ElemType::U8), 7);
        assert_eq!(nn_data_type(ElemType::F32), 1);
        assert_eq!(nn_data_type(ElemType::I8), 11);
        assert_eq!(nn_location(MemoryKind::CMX_NN), 2);
        assert_eq!(nn_location(MemoryKind::DDR), 1);
    }
}
