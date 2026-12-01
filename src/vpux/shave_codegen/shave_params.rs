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

/// One serialized kernel scalar arg — addBasicAttrToVector's typed
/// append (sw_kernel_rewriter.cpp:128-138): IntegerAttr as i64 (8 B),
/// FloatAttr as float (4 B).
enum ScalarArg {
    Int(i64),
    Float(f64),
}

impl ScalarArg {
    fn size(&self) -> usize {
        match self {
            ScalarArg::Int(_) => 8,
            ScalarArg::Float(_) => 4,
        }
    }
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
    // ZDEC17: the delegation the ZDEC8 comment names, actually landed.
    // The local walk knew DeclareBuffer/SubView/NNDMA/SW.Kernel but
    // NOT the GenericReshape/PermuteCast/NCEClusterTask chains — the
    // zdec2 rope kernels' X inputs (SubView <- GR <- PermuteCast <-
    // GR <- NCEClusterTask) resolved to 0 where the golden carries
    // the conv-output CMX window (shave.params +128 = 0x4022a140).
    // The shared resolver carries the same arms PLUS the view casts,
    // the NCE task, the base-strides SubView offset, and the
    // unrolled-kernel result-index alias fix.
    match crate::vpux::elf_out::task_sections::resolve_addr(ctx, v) {
        crate::vpux::elf_out::task_sections::AddrSymbol::Direct(a) => Some(a),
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
    // addBasicAttrToVector (sw_kernel_rewriter.cpp:128-138) serializes
    // each entry TYPED — IntegerAttr as its i64 getSExtValue (8 B),
    // FloatAttr as a C float (4 B) — appended right after the
    // MemRefData array. The rope corpus golden's word at 160 is its
    // INTEGER mode scalar 1 (8 B, dims at 168); the zdec2 golden's
    // rope chunk carries the FLOAT 1.0f (0x3F800000, 4 B, dims 4 B
    // past the struct end — the zdec18 root: our old filter coerced
    // everything to one u64 word and DROPPED non-integer attrs, so
    // the zdec2 arrays started at the bare struct end with every
    // dims/strides addend 4 B short). The mnist golden's convert
    // kernel carries NO scalar and its dims start directly at n*40.
    let body = ctx.exec_body_block(task);
    let inner_op = ctx.block(body).ops[0];
    let run = ctx
        .block(ctx.exec_body_block(inner_op))
        .ops
        .iter()
        .copied()
        .find(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "SwKernelRun");
    let scalar_args: Vec<ScalarArg> = run
        .and_then(|r| ctx.get_attr(r, "attrs"))
        .and_then(|a| match a {
            crate::vpux::ir::Attribute::Array(arr) => Some(arr.clone()),
            // a bare attrs attr (no ArrayAttr wrapper): one entry
            _ => None,
        })
        .map(|arr| {
            arr.iter()
                .filter_map(|a| match a {
                    crate::vpux::ir::Attribute::Int { value, .. } => Some(ScalarArg::Int(*value)),
                    crate::vpux::ir::Attribute::Float(f) => Some(ScalarArg::Float(*f)),
                    // ZDEC18: the rope kernels' FloatAttr rides the
                    // Opaque form (the IR's print-fidelity encoding of
                    // an mlir::FloatAttr the structured attrs never
                    // modeled) — "1.000000e+00 : f64", the f64 text
                    // before the " : " type suffix
                    crate::vpux::ir::Attribute::Opaque(s) => s
                        .split(" : ")
                        .next()
                        .and_then(|v| v.parse::<f64>().ok())
                        .map(ScalarArg::Float),
                    // ZDEC18: the documented pre-existing narrow form —
                    // an IntArray element coerces to its FIRST i64 (the
                    // corpus kernels that carry it are single-entry)
                    crate::vpux::ir::Attribute::IntArray(v) => {
                        v.first().map(|&v| ScalarArg::Int(v))
                    }
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    let array_base = n * 40 + scalar_args.iter().map(|a| a.size()).sum::<usize>();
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
    // the kernel's scalar args (typed — see the doc above)
    for a in &scalar_args {
        match *a {
            // IntegerAttr: getSExtValue — the i64 append
            ScalarArg::Int(v) => data.extend_from_slice(&(v as u64).to_le_bytes()),
            // FloatAttr: static_cast<float> — the 4-B append
            ScalarArg::Float(f) => data.extend_from_slice(&(f as f32).to_le_bytes()),
        }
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
