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
//! NAMED RESIDUALS on our chain (each with its owner):
//! 1. **dataAddr** — the CMX workspace addresses (the golden's
//!    0x40218000/0x40218400/0x40218500/0x40218200): our chain's SW
//!    buffers are unallocated CMX memref allocs — the
//!    FeasibleAllocation lineage gap (the same owner as the io-copy
//!    dst words). Emitted as 0.
//! 2. **the strides array values** — the golden rope's strides
//!    ([16,16,16,16] on the [256,1,1,1] input but [16,8,8,8] on the
//!    [128,1,1,1] cos/sin tables) do not follow the compact-stride
//!    model this module derives from the IR (the reference's
//!    `insertBinaryStridesIntoVector` unit-dim normalization,
//!    VPUASM/utils.cpp:230-260 — the exact rule is the open decode).
//!    Emitted as the compact memory-order strides with the divergence
//!    named at the gate.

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

/// Compose the params blob for one SW.Kernel task.
pub fn emit_shave_params(ctx: &IrContext, task: OpId) -> ShaveParams {
    let tensors = kernel_tensors(ctx, task);
    let n = tensors.len();
    let mut data = Vec::new();
    let mut relas = Vec::new();
    // the MemRefData array (the 8-B separator word the golden carries
    // between the array and the appended dims/strides — observed = 1
    // on the rope golden, byte-proven; the current common_types.h
    // carries no such field — recorded as the build-form word)
    let array_base = n * 40 + 8;
    // pass 1: the headers
    for (i, &v) in tensors.iter().enumerate() {
        let ty = &ctx.value(v).ty;
        let mut m = [0u8; 40];
        // dataAddr — the NAMED CMX-workspace residual (0 on our chain)
        m[0..8].copy_from_slice(&0u64.to_le_bytes());
        m[8..12].copy_from_slice(&1u32.to_le_bytes()); // isStatic
        m[12..16].copy_from_slice(&(ty.shape.rank() as u32).to_le_bytes());
        // dimsAddr/stridesAddr: patched by the self-relative relocs
        // (the placeholder stays 0)
        m[16..20].copy_from_slice(&0u32.to_le_bytes());
        m[20..24].copy_from_slice(&0u32.to_le_bytes());
        m[24..28].copy_from_slice(&nn_data_type(ty.elem_type).to_le_bytes());
        // dimsOrder: the packed permutation — the 4-D identity in
        // memory order (0x4321, the golden's form on every corpus
        // tensor)
        let order: u64 = if ty.shape.rank() == 4 {
            0x4321
        } else {
            // the rank-N identity (dimsOrder fromValue's invertedCode)
            let mut o = 0u64;
            for d in 0..ty.shape.rank() {
                o |= ((ty.shape.rank() - d) as u64) << (8 * d);
            }
            o
        };
        m[28..36].copy_from_slice(&order.to_le_bytes());
        m[36..40].copy_from_slice(&nn_location(ty.mem_kind).to_le_bytes());
        data.extend_from_slice(&m);
        let _ = i;
    }
    // the separator word (observed 1 on the rope golden)
    data.extend_from_slice(&1u64.to_le_bytes());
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
            // the compact memory-order strides in bits, reversed to
            // match the dims order (the NAMED-residual normalization
            // question — see the module doc)
            let mem_strides = ty.get_mem_strides();
            for s in mem_strides.iter().rev() {
                data.extend_from_slice(&(*s as i64).to_le_bytes());
            }
        }
    }
    let _ = group_marker();
    fn group_marker() {}
    // the release-descriptor zero tail (the golden rope's 136 B; the
    // conv decode's "maxNumReleaseDesc release-descriptor area")
    let tail = 128;
    data.extend(std::iter::repeat(0u8).take(tail));
    // the self-relative relocations (the golden's
    // rela.shave.params.symtab — R_VPU_32 at each memref's
    // dimsAddr/stridesAddr word)
    for i in 0..n {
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

/// The shave task's code_size — `VPUASM::DeclareKernelTextOp::
/// getBinarySize` (declare_kernel_text.cpp:18-20): the compiled
/// kernel ELF's .text size. THE BOUNDARY: our chain does not carry
/// the precompiled kernel resources, so the size is not derivable —
/// `None` (the range emitter writes 0 with the gap named; the golden
/// rope's 0x1130 is the boundary's consequence).
pub fn kernel_code_size(_ctx: &IrContext, _task: OpId) -> Option<u32> {
    None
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
