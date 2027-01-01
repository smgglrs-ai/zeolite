//! OneShotBufferizeVPU2VPUIP — the bufferization substrate + the
//! VPU→VPUIP op conversions, translated 1:1
//! (conversion/passes/VPU2VPUIP/one_shot_bufferize_VPU_to_VPUIP.cpp:41-51
//! + the `bufferizeOp` overload family it dispatches to).
//!
//! ## The driver (mirrored, per the substrate decision — see
//! docs/vpux-translation.md §3)
//!
//! The reference pass body is three lines (:42-48):
//! `vpux::getOneShotBufferizationOptions()` then
//! `mlir::bufferization::bufferizeOp(moduleOp, options, state)`. The
//! mlir machinery is MIRRORED, not translated:
//!
//! - **The options** (utils/rewriter.cpp:513-582
//!   `getOneShotBufferizationOptions`): bufferizeFunctionBoundaries =
//!   TRUE, allowUnknownOps = TRUE, copyBeforeWrite = FALSE,
//!   testAnalysisOnly = TRUE. Because the pass calls `bufferizeOp`
//!   DIRECTLY (not `runOneShotBufferize`), no analysis ever runs:
//!   testAnalysisOnly is inert here (the E#118032 comment's own
//!   subject) and `removeBufferizationAttributes` (:23-30) is the
//!   no-op safeguard it is in the reference. The opFilter allows
//!   {bufferization, memref, func, VPU, Const, Shave, linalg, Core,
//!   scf, tensor, arith}; unknown/unfiltered ops are left as-is
//!   (allowUnknownOps). The unknownTypeConverterFn /
//!   functionArgTypeConverterFn / castFn all route through
//!   `vpux::getBufferType` — see the type judgment below.
//! - **The walk**: mlir's post-order `op->walk` over the module. On
//!   the straight-line single-block corpus funcs, program order IS
//!   the post-order (every def precedes its uses), so the mirror is a
//!   program-order sweep per func body; terminators are skipped by the
//!   walk (mlir's Bufferization op-walk skips IsTerminator) and the
//!   func boundary handles the returns.
//! - **getBuffer** (utils/rewriter.cpp:663-669 `bufferizeOperands`):
//!   the mapping the `replaceOpWithBufferizedValues` calls record —
//!   on this arena the RAUW has already rewired every user when the
//!   defining op was bufferized, so getBuffer resolves (a) the
//!   recorded mapping, (b) a function entry-block argument (the
//!   boundary-converted buffer arg — mlir func_ext), or (c) fails
//!   loudly. The mlir `createAlloc` fallback for tensors whose
//!   producer was filtered out is unreachable on the corpus (every
//!   producer is bufferized or a block arg) — recorded.
//! - **replaceOpWithBufferizedValues** = record result→buffer in the
//!   state + replaceAllUsesWith + erase (the observable end state of
//!   mlir's rewriter cleanup).
//!
//! ## The type judgment (the substrate decision's load-bearing call)
//!
//! `vpux::getBufferType` (utils/rewriter.cpp:596-625) maps a ranked
//! tensor onto its buffer form via `tensorToBuffer` — SAME shape,
//! dims order, element type and memory space, the memref-ness carried
//! by the type class. This substrate's `NdType` already IS that
//! unified form (ir/types.rs: the mem space is a field), so
//! **bufferization on this substrate is purely an op-level rewrite**:
//! every VPUIP op created below operates on the same NdType values,
//! and the func-boundary signature conversion is the identity on
//! types (the args keep their NdType; the return operands become the
//! buffers). The blob-facing type spellings (memref vs tensor) live
//! with the ELF-lowering stage, which owns the printed forms.
//!
//! ## The op conversions translated here (the corpus set)
//!
//! | VPU op | VPUIP form | reference |
//! |---|---|---|
//! | const.Declare | const.Declare (buffer type) | bufferize_vpu_ops_interface.cpp:884-893 |
//! | VPU.AffineReshape / Reshape / Squeeze / Unsqueeze | VPUIP.GenericReshape | :215-224 (the template) |
//! | VPU.MatMul / RoPE / Add / Gather / AttentionDMA / Convolution / MemPermute / SoftMax / Swish / Multiply | VPUIP.SW.Kernel (+ VPU.SW module + SwKernelRun) | bufferize_sw_ops_interface.cpp:109-224 + the :341-547 attach list |
//! | VPU.Copy | VPUIP.Copy (+ output buffer) | bufferize_vpu_ops_interface.cpp:137-147 |
//! | VPU.Concat | memref.alloc + per-input VPUIP.SubView/VPUIP.Copy + VPUIP.ConcatView | bufferize_sw_ops_interface.cpp:271-285 + bufferize_vpu_ops_interface.cpp:352-409 |
//! | VPU.ShapeCast | VPUIP.ShapeCast (+ shape attr) | bufferize_vpu_ops_interface.cpp:592-604 |
//! | VPU.PermuteCast | VPUIP.PermuteCast (the view form) | :415-429 |
//! | VPU.Split | VPUIP.SubView + VPUIP.Copy per result | :249-290 |
//!
//! Every other bufferizable VPU op (the :905-931 attach list + the SW
//! attach list :341-547 + the NCE set in
//! bufferize_vpu_nce_ops_interface.cpp) fails LOUDLY by name with its
//! pattern file — no stand-ins. The NCE set (VPU.NCE.Convolution /
//! NCE.MaxPool / NCE.Eltwise / NCE.AveragePool / NCE.DepthConvolution /
//! NCE.MatMul / NCE.Permute → VPUIP.NCEClusterTask) is translated in
//! `nce_cluster_task.rs`.
//!
//! ## MILE-27 — the LLM graph's own classes (the tenth boundary)
//!
//! The DeepSeek genai graph's DefaultHW-exit state (41885 ops) CROSSES
//! the bufferization with every product census-exact vs the
//! reference's own OneShotBufferize.AFTER dump
//! (ds27-bufferize.ir — 91092 ops, docs/data/census/
//! ds27-bufferize-exit.txt):
//! - the SW-layer members: RMS (:533, the 57 ops — [eps, epsMode] with
//!   the plain rms_norm pair, W=1536 declines the p00 arm),
//!   BitwiseAnd (:459, the broadcast-shape kernel selection), Sin
//!   (:399) / Cos (:400), Tile (:436, the repeats_size+repeatsValues
//!   pair), ReduceSum (:471, the CASE_REDUCE form with the
//!   reverse-mem-dim axes);
//! - LayoutCast (:607-628) → VPUIP.PermuteCast with the
//!   `is_layout_cast` unit marker + mem_perm = the output order's
//!   affine map (the 168 KV-cache reorder products);
//! - the NCE trio: AveragePool (:579-635, AVEPOOL), DepthConvolution
//!   (:637-706, DWCONV), MatMul (:1165-1224, task type CONV);
//! - the SPARSE arm of allocateBuffers at Copy bufferization
//!   (allocate_buffers.cpp:76-91): a Copy over a grouped value
//!   allocates data+map and targets a GroupSparseBuffer (the 28
//!   per-layer CMX placements of the sparsified branches-concat
//!   filter — the dump's GroupSparseBuffer 29 / UngroupSparseBuffer
//!   28 rows, matched EXACTLY).

use crate::vpux::backend::lower_vpu2_vpuip::nce_cluster_task;
use crate::vpux::backend::lower_vpu2_vpuip::sw_kernel::bufferize_sw_layer_op;
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// one_shot_bufferize_VPU_to_VPUIP.cpp:36-51.
pub struct OneShotBufferizeVPU2VPUIPPass;

const PASS: &str = "OneShotBufferizeVPU2VPUIP";

/// The templated Reshape family (bufferize_vpu_ops_interface.cpp:215-224
/// — VpuGenericOneShotBufferizeModel on VPU::ReshapeOp/AffineReshapeOp/
/// SqueezeOp/UnsqueezeOp, registerVPUBufferizableOpInterfaces :911-914).
const GENERIC_RESHAPE_OPS: &[&str] = &["AffineReshape", "Reshape", "Squeeze", "Unsqueeze"];

impl Pass for OneShotBufferizeVPU2VPUIPPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/VPU2VPUIP/one_shot_bufferize_VPU_to_VPUIP.cpp:41-51 + the bufferizeOp overloads (bufferize_vpu_ops_interface.cpp / bufferize_sw_ops_interface.cpp)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        // NOTE: the VPU.SW module's builtin funcs have empty bodies —
        // the sweep below is a no-op on them (no ops, no returns with
        // operands). Bufferization runs before the VPU.SW module exists
        // on the corpus path anyway.
        for func in funcs {
            bufferize_func(module, func)?;
        }
        Ok(())
    }
}

/// The per-func sweep + the function-boundary bufferization
/// (options.bufferizeFunctionBoundaries = true; mlir func_ext converts
/// the signature and rewrites the returns' operands to their buffers).
fn bufferize_func(ctx: &mut IrContext, func: OpId) -> Result<(), PassError> {
    let region = ctx.op(func).regions[0];
    let block = ctx.region(region).blocks[0];
    // program order = post-order on the straight-line corpus bodies
    let ops: Vec<OpId> = ctx.block(block).ops.clone();
    for op in ops {
        // erased by an earlier rewrite (its results were replaced)?
        if ctx.op(op).block.is_none() {
            continue;
        }
        // the walk skips terminators (func.return); the boundary step
        // below owns them
        if ctx.op(op).name.dialect == "func" && ctx.op(op).name.op == "return" {
            continue;
        }
        bufferize_one(ctx, op)?;
    }

    // the function boundary: mlir func_ext rewrites every return
    // operand to its buffer. On this substrate the RAUW inside
    // replaceOpWithBufferizedValues has ALREADY rewired the returns'
    // operands to the bufferized results, and the entry-block args are
    // their own buffers — so the boundary step is a VERIFICATION: every
    // return operand must be a block arg or produced by a bufferized
    // (VPUIP/const/memref) op. Anything else is the unfiltered-producer
    // case mlir answers with createAlloc — unreachable on the corpus.
    let returns: Vec<OpId> = ctx
        .block(block)
        .ops
        .iter()
        .copied()
        .filter(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "return")
        .collect();
    for ret in returns {
        for &v in &ctx.op(ret).operands {
            get_buffer(ctx, v)?;
        }
    }
    Ok(())
}

/// The getBuffer resolution at the function boundary: a block argument
/// IS its own buffer (the boundary conversion is the identity on this
/// substrate's types); a value from a bufferized defining op was
/// already rewired to the buffer by the RAUW. A still-live
/// non-bufferized producer is the case mlir answers with createAlloc —
/// unreachable on the corpus, loud here.
fn get_buffer(ctx: &IrContext, v: ValueId) -> Result<ValueId, PassError> {
    if ctx.defining_op(v).is_none() {
        return Ok(v);
    }
    let def = ctx.defining_op(v).unwrap();
    let n = &ctx.op(def).name;
    if n.dialect == "VPUIP" || n.dialect == "memref" || (n.dialect == "const" && n.op == "Declare")
    {
        return Ok(v);
    }
    Err(PassError {
        pass: PASS,
        message: format!(
            "no buffer for the result of '{}' at '{:?}' — its producer was not \
             bufferized (mlir would createAlloc here; unreachable on the corpus — \
             see the module doc)",
            n,
            ctx.op(def).loc
        ),
    })
}

/// The producer chain rooting a copied value at a (bufferized) sparse
/// group: a VPUIP.GroupSparseBuffer reached through VPUIP.Copy/NNDMA
/// chains — the substrate form of `isa<SparseBufferType>(value.
/// getType())` (the reference's Copy of a sparse value keeps the
/// grouped type; this substrate keeps the producer chain).
fn copy_sparse_group_root(ctx: &IrContext, mut v: ValueId) -> Option<OpId> {
    loop {
        let def = ctx.defining_op(v)?;
        let n = &ctx.op(def).name;
        if n.dialect == "VPUIP" && n.op == "GroupSparseBuffer" {
            return Some(def);
        }
        if n.dialect == "VPUIP" && (n.op == "Copy" || n.op == "NNDMA") {
            v = ctx.op(def).operands[0];
            continue;
        }
        return None;
    }
}

/// The per-op dispatch: `VpuGenericOneShotBufferizeModel::bufferize` →
/// `vpux::bufferizeOp` overload (bufferizable_ops_interface.hpp:47-54,
/// 176-186).
fn bufferize_one(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    let name = ctx.op(op).name.clone();
    match (name.dialect.as_str(), name.op.as_str()) {
        // bufferize_vpu_ops_interface.cpp:884-893 — Const::DeclareOp:
        // a new Declare of the buffer type carrying the content
        ("const", "Declare") => {
            let result_tys: Vec<_> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("const", "Declare"),
                vec![],
                result_tys,
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let attrs = ctx.op(op).attrs.clone();
            ctx.op_mut(new_op).attrs = attrs;
            let old_results = ctx.op(op).results.clone();
            let new_results = ctx.op(new_op).results.clone();
            for (i, &old) in old_results.iter().enumerate() {
                ctx.replace_all_uses_with(old, new_results[i]);
            }
            ctx.erase_op(op);
            Ok(())
        }
        // :215-224 — the Reshape template: VPUIP.GenericReshapeOp over
        // the bufferized input
        ("VPU", o) if GENERIC_RESHAPE_OPS.contains(&o) => {
            let operands: Vec<ValueId> = ctx.op(op).operands.clone();
            let result_tys: Vec<_> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "GenericReshape"),
                operands,
                result_tys,
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let old_results = ctx.op(op).results.clone();
            let new_results = ctx.op(new_op).results.clone();
            for (i, &old) in old_results.iter().enumerate() {
                ctx.replace_all_uses_with(old, new_results[i]);
            }
            ctx.erase_op(op);
            Ok(())
        }
        // bufferize_vpu_ops_interface.cpp:631-672 — VPU.GatherDMAOp:
        // the indices copied into a CMX buffer (the hardware
        // limitation — gather addressing requires CMX-resident
        // indices), the output allocated in CMX, the VPUIP.GatherDMA
        // over them, and the DDR result buffer with the copy-back
        // (createCopyResult :37-54)
        ("VPU", "GatherDMA") => {
            let loc = ctx.op(op).loc.clone();
            // :638-641 — ABSOLUTE only when the attr says so, else
            // INDEXED (VPU_GatherAddressingMode: ABSOLUTE=0, INDEXED=1)
            let addressing =
                if ctx.get_attr(op, "addressing_mode").and_then(|a| a.as_int()) == Some(0) {
                    0
                } else {
                    1
                };
            let operands = ctx.op(op).operands.clone();
            let (input, indices) = (operands[0], operands[1]);
            let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();

            // the CMX form of a type (allocateBuffer's memSpaceCMX)
            let to_cmx = |ty: &crate::vpux::ir::NdType| {
                let mut cmx = ty.clone();
                cmx.mem_kind = crate::vpux::ir::types::MemoryKind::CMX_NN;
                cmx
            };

            // the indices CMX copy (:657-659)
            let indices_ty = ctx.value_type(indices).clone();
            let indices_alloc = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("memref", "alloc"),
                vec![],
                vec![to_cmx(&indices_ty)],
                loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let indices_buff = ctx.op(indices_alloc).results[0];
            let indices_copy = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "Copy"),
                vec![indices, indices_buff],
                vec![to_cmx(&indices_ty)],
                loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let indices_cmx = ctx.op(indices_copy).results[0];

            // the output CMX buffer (:661)
            let out_cmx_alloc = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("memref", "alloc"),
                vec![],
                vec![to_cmx(&out_ty)],
                loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let out_cmx_buff = ctx.op(out_cmx_alloc).results[0];

            // VPUIP.GatherDMAOp::create(input, indices, outputBuff, 0, 0,
            // 0, addressingMode) — elementSize=0, padding=0, port=0
            let gather = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "GatherDMA"),
                vec![input, indices_cmx, out_cmx_buff],
                vec![to_cmx(&out_ty)],
                loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            ctx.set_attr(
                gather,
                "elementSize",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            ctx.set_attr(
                gather,
                "padding",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            ctx.set_attr(
                gather,
                "port",
                crate::vpux::ir::Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            ctx.set_attr(
                gather,
                "addressing_mode",
                crate::vpux::ir::Attribute::Int {
                    value: addressing,
                    width: 64,
                },
            );
            let gather_result = ctx.op(gather).results[0];

            // :663-666 — the DDR result buffer + the copy-back
            let ddr_alloc = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("memref", "alloc"),
                vec![],
                vec![out_ty.clone()],
                loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let ddr_buff = ctx.op(ddr_alloc).results[0];
            let copy_back = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "Copy"),
                vec![gather_result, ddr_buff],
                vec![out_ty],
                loc,
                crate::vpux::ir::InsertPos::Before(op),
            );
            let new_result = ctx.op(copy_back).results[0];
            let old_result = ctx.op(op).results[0];
            ctx.replace_all_uses_with(old_result, new_result);
            ctx.erase_op(op);
            Ok(())
        }
        // bufferize_sw_ops_interface.cpp:271-285 — ConcatOpBufferizeModel:
        // canBeBufferizedToCopies (:45-47 — NOT a Core::BoundedTensorType)
        // then vpux::bufferizeOp(VPU::ConcatOp) — the copies form
        // (bufferize_vpu_ops_interface.cpp:393-409). The substrate's
        // NdType is always static (no BoundedTensorType form exists), so
        // the SoftwareLayerOpBufferizeModel fallback arm is unreachable —
        // recorded; the per_axis arm of rewriteWithAxis (:298-350) has no
        // substrate producer (no corpus Concat carries per_axis) — loud,
        // no stand-in.
        ("VPU", "Concat") => bufferize_concat(ctx, op),
        // bufferize_vpu_ops_interface.cpp:592-604 — VPU.ShapeCastOp: a
        // VPUIP.ShapeCast over the bufferized input carrying the shape
        // attr (the dedicated overload the VpuGenericOneShotBufferizeModel
        // at :926 dispatches to — NOT the GenericReshape template)
        ("VPU", "ShapeCast") => {
            let result_tys: Vec<_> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let input = ctx.op(op).operands[0];
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "ShapeCast"),
                vec![input],
                result_tys,
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            if let Some(a) = ctx.get_attr(op, "shape") {
                ctx.set_attr(new_op, "shape", a.clone());
            }
            let old_results = ctx.op(op).results.clone();
            let new_results = ctx.op(new_op).results.clone();
            for (i, &old) in old_results.iter().enumerate() {
                ctx.replace_all_uses_with(old, new_results[i]);
            }
            ctx.erase_op(op);
            Ok(())
        }
        // bufferize_sw_ops_interface.cpp:317-333 — ConvertOpBufferizeModel:
        // isConvertSupportedOnDMA (NPU40XX/utils.hpp:18-33 — F32 ->
        // BF16/F16 only) routes the f32->f16 Convert onto the DMA form;
        // every other Convert (the si32->i64 index casts, the f16->f32
        // sink) takes the SW-layer arm.
        // MNIST2 RECONCILE: the DMA form is TRANSLATED (stage28-mnist2
        // — bufferize_vpu_ops_interface.cpp:152-170):
        // allocateBuffers(individualBuffers=false) + ConvertDMAOp::create
        // + copyLoopAttributes (none on the corpus — no tiling loop
        // attrs exist on a plain Convert)
        ("VPU", "Convert") => {
            let in_ty = ctx.value_type(ctx.op(op).operands[0]).elem_type;
            let out_ty = ctx.value_type(ctx.op(op).results[0]).elem_type;
            if in_ty == crate::vpux::ir::types::ElemType::F32
                && matches!(
                    out_ty,
                    crate::vpux::ir::types::ElemType::BF16 | crate::vpux::ir::types::ElemType::F16
                )
            {
                let result_tys: Vec<_> = ctx
                    .op(op)
                    .results
                    .iter()
                    .map(|&r| ctx.value(r).ty.clone())
                    .collect();
                let input = ctx.op(op).operands[0];
                let alloc = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("memref", "alloc"),
                    vec![],
                    result_tys.clone(),
                    ctx.op(op).loc.clone(),
                    crate::vpux::ir::InsertPos::Before(op),
                );
                let buffer = ctx.op(alloc).results[0];
                let new_op = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "ConvertDMA"),
                    vec![input, buffer],
                    result_tys,
                    ctx.op(op).loc.clone(),
                    crate::vpux::ir::InsertPos::Before(op),
                );
                let old_results = ctx.op(op).results.clone();
                let new_results = ctx.op(new_op).results.clone();
                for (i, &old) in old_results.iter().enumerate() {
                    ctx.replace_all_uses_with(old, new_results[i]);
                }
                ctx.erase_op(op);
                return Ok(());
            }
            bufferize_sw_layer_op(ctx, op, &PassContext::default())
        }
        // bufferize_sw_ops_interface.cpp:341-547 — the SW-layer members
        // translated in sw_kernel.rs (the corpus set)
        ("VPU", "MatMul" | "RoPE" | "Add" | "Gather" | "AttentionDMA") => {
            bufferize_sw_layer_op(ctx, op, &PassContext::default())
        }
        // MILE-27 (the LLM graph's own SW classes — the bufferization
        // boundary's stop ladder): RMS :533 (the 57 ops, the first
        // stop), BitwiseAnd :459, Sin :399, Cos :400, Tile :436,
        // ReduceSum :471 — the SoftwareLayerOpBufferizeModel attach
        // list; their getKernelInfo cases live in sw_kernel.rs
        ("VPU", "RMS" | "BitwiseAnd" | "Sin" | "Cos" | "Tile" | "ReduceSum") => {
            bufferize_sw_layer_op(ctx, op, &PassContext::default())
        }
        // the SoftwareLayerOpBufferizeModel members the corpus carries
        // (bufferize_sw_ops_interface.cpp:415 MemPermute / :518
        // Convolution / SoftMax :352 / Swish :413 / Multiply :373 — the
        // attach list); their SwKernelOp::getKernelInfo cases live in
        // sw_kernel.rs
        (
            "VPU",
            "Convolution" | "MemPermute" | "SoftMax" | "Swish" | "Multiply" | "ReLU" | "MaxPool8"
            | "MaxPool",
        ) => bufferize_sw_layer_op(ctx, op, &PassContext::default()),
        // GQA2 RECONCILE: bufferize_sw_ops_interface.cpp:443 —
        // VPU::ScatterUpdateOp::attachInterface<SoftwareLayerOpBuffer
        //izeModel> (the builtin_ScatterUpdate SW kernel); :452 Greater,
        // :492 Select (the mask chain's SW kernels); :451 Equal, :361
        // ScatterNDUpdate (the qwen mask-chain members)
        ("VPU", "ScatterUpdate" | "Greater" | "Select" | "Equal" | "ScatterNDUpdate") => {
            bufferize_sw_layer_op(ctx, op, &PassContext::default())
        }
        // bufferize_vpu_ops_interface.cpp:137-147 — VPU.CopyOp: one
        // output buffer, VPUIP.Copy over the bufferized input.
        // allocateBuffers' SPARSE arm (allocate_buffers.cpp:76-91,
        // individualBuffers=false): when the copied value is
        // SparseTensor-typed (the AdjustMemorySpace CMX placement of
        // the sparsified weights — the LLM graph's 28 per-layer copies
        // of the branches-concat filter), the output "buffer" is a
        // data alloc + a sparsity-map alloc + a GroupSparseBuffer over
        // them — the Copy targets the GROUPED value. On this substrate
        // the sparse-ness rides the producer chain (a value whose
        // chain roots at a GroupSparseTensor/GroupSparseBuffer — the
        // same convention ungroup_sparse_weights walks).
        ("VPU", "Copy") => {
            let result_tys: Vec<_> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let input = ctx.op(op).operands[0];
            // the sparse arm: the input chain roots at a (bufferized)
            // group — allocate data+map in the COPY RESULT's memory
            // space (the CMX placement) and group them
            if let Some(group) = copy_sparse_group_root(ctx, input) {
                let loc = ctx.op(op).loc.clone();
                // the output buffers live in the COPY RESULT's memory
                // space (the CMX placement the Copy exists for) —
                // getBufferType(copy result) carries it
                let res_ty = result_tys[0].clone();
                let data_ty = NdType {
                    bounds: None,
                    order_explicit: false,
                    mem_kind: res_ty.mem_kind,
                    ..ctx.value(ctx.op(group).operands[0]).ty.clone()
                };
                let map_ty = NdType {
                    bounds: None,
                    order_explicit: false,
                    mem_kind: res_ty.mem_kind,
                    ..ctx.value(ctx.op(group).operands[1]).ty.clone()
                };
                let data_alloc = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("memref", "alloc"),
                    vec![],
                    vec![data_ty],
                    loc.clone(),
                    crate::vpux::ir::InsertPos::Before(op),
                );
                let data_buff = ctx.op(data_alloc).results[0];
                let map_alloc = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("memref", "alloc"),
                    vec![],
                    vec![map_ty],
                    loc.clone(),
                    crate::vpux::ir::InsertPos::Before(op),
                );
                let map_buff = ctx.op(map_alloc).results[0];
                let grouped = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "GroupSparseBuffer"),
                    vec![data_buff, map_buff],
                    vec![res_ty.clone()],
                    loc,
                    crate::vpux::ir::InsertPos::Before(op),
                );
                for key in [
                    "is_weights",
                    "sparsity_compression_axis",
                    "sparsity_compression_num_elems",
                    "sparsity_compression_alignment",
                ] {
                    if let Some(a) = ctx.get_attr(group, key) {
                        ctx.set_attr(grouped, key, a.clone());
                    }
                }
                let grouped_buff = ctx.op(grouped).results[0];
                let new_op = crate::vpux::ir::create_op_at(
                    ctx,
                    OpName::new("VPUIP", "Copy"),
                    vec![input, grouped_buff],
                    result_tys,
                    ctx.op(op).loc.clone(),
                    crate::vpux::ir::InsertPos::Before(op),
                );
                let old_results = ctx.op(op).results.clone();
                let new_results = ctx.op(new_op).results.clone();
                for (i, &old) in old_results.iter().enumerate() {
                    ctx.replace_all_uses_with(old, new_results[i]);
                }
                ctx.erase_op(op);
                return Ok(());
            }
            let alloc = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("memref", "alloc"),
                vec![],
                result_tys.clone(),
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let buffer = ctx.op(alloc).results[0];
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "Copy"),
                vec![input, buffer],
                result_tys,
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let old_results = ctx.op(op).results.clone();
            let new_results = ctx.op(new_op).results.clone();
            for (i, &old) in old_results.iter().enumerate() {
                ctx.replace_all_uses_with(old, new_results[i]);
            }
            ctx.erase_op(op);
            Ok(())
        }
        // bufferize_vpu_ops_interface.cpp:415-429 — VPU.PermuteCastOp: a
        // VPUIP.PermuteCast over the bufferized input carrying the
        // dst_order + mem_perm attrs (no allocation — the view form)
        ("VPU", "PermuteCast") => {
            let result_tys: Vec<_> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let input = ctx.op(op).operands[0];
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "PermuteCast"),
                vec![input],
                result_tys,
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            for key in ["dst_order", "mem_perm"] {
                if let Some(a) = ctx.get_attr(op, key) {
                    ctx.set_attr(new_op, key, a.clone());
                }
            }
            let old_results = ctx.op(op).results.clone();
            let new_results = ctx.op(new_op).results.clone();
            for (i, &old) in old_results.iter().enumerate() {
                ctx.replace_all_uses_with(old, new_results[i]);
            }
            ctx.erase_op(op);
            Ok(())
        }
        // bufferize_vpu_ops_interface.cpp:229-243 — VPU.SliceOp: one
        // SubView of the bufferized input at the op's static offsets/
        // sizes + a Copy into the allocated output buffer
        // (createSubviewOp :60-76 + createCopyResult :34-56)
        // bufferize_vpu_ops_interface.cpp:607-628 — VPU.LayoutCastOp:
        // "VPUIP has no dedicated LayoutCastOp, so lower it to
        // PermuteCast with a marker. Back-inference and folding use the
        // marker to preserve LayoutCast semantics: logical shape is
        // unchanged and only dims order is reinterpreted." The
        // PermuteCast carries the op's dstOrder attr, mem_perm =
        // outOrder.toAffineMap() (the OUTPUT's order — spelled as the
        // order whose map it is), and the `is_layout_cast` unit marker.
        // DUMP-PINNED (ds27-bufferize.ir): `VPUIP.PermuteCast
        // {dst_order = #NCHW, is_layout_cast, mem_perm = #NCHW}` — the
        // LLM graph's 168 LayoutCasts (the KV-cache reorder products)
        // MILE-27
        ("VPU", "LayoutCast") => {
            let result_tys: Vec<_> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let input = ctx.op(op).operands[0];
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "PermuteCast"),
                vec![input],
                result_tys,
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            // dstOrder verbatim
            if let Some(a) = ctx.get_attr(op, "dst_order") {
                ctx.set_attr(new_op, "dst_order", a.clone());
            }
            // mem_perm = the output order's affine map — the substrate
            // spelling is the order name (the same Opaque form the
            // VPU.PermuteCast arm carries over)
            let out_order = ctx.value(ctx.op(op).results[0]).ty.order;
            ctx.set_attr(
                new_op,
                "mem_perm",
                crate::vpux::ir::Attribute::Opaque(out_order.canonical_name().to_string()),
            );
            // rewriter.getUnitAttr() — the LayoutCast-semantics marker
            ctx.set_attr(
                new_op,
                "is_layout_cast",
                crate::vpux::ir::Attribute::Bool(true),
            );
            let old_results = ctx.op(op).results.clone();
            let new_results = ctx.op(new_op).results.clone();
            for (i, &old) in old_results.iter().enumerate() {
                ctx.replace_all_uses_with(old, new_results[i]);
            }
            ctx.erase_op(op);
            Ok(())
        }
        ("VPU", "Slice") => bufferize_slice(ctx, op),
        // bufferize_vpu_ops_interface.cpp:189-212 — VPU.StridedSliceOp:
        // SubView(begins_attr, outShape, strides_attr) + one output
        // buffer + the Copy result. LFM ROUND-14 (the StridedSlice
        // pairing, piece 4): the attr-form StridedSlices the resolve
        // sites decline (the dynamic windows) cross ConvertLayers2VPU
        // (piece 3) and land here.
        ("VPU", "StridedSlice") => bufferize_strided_slice(ctx, op),
        // bufferize_vpu_ops_interface.cpp:168-182 — VPU.ExpandOp: one
        // output buffer + a VPUIP.Expand over the bufferized input
        // carrying the op's pads_begin/pads_end attrs
        // (copyLoopAttributes :181 — the substrate's loop attrs ride
        // the rename; the corpus Expands carry none)
        ("VPU", "Expand") => {
            let result_tys: Vec<_> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let input = ctx.op(op).operands[0];
            let alloc = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("memref", "alloc"),
                vec![],
                result_tys.clone(),
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            let buffer = ctx.op(alloc).results[0];
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "Expand"),
                vec![input, buffer],
                result_tys,
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            for key in ["pads_begin", "pads_end"] {
                if let Some(a) = ctx.get_attr(op, key) {
                    ctx.set_attr(new_op, key, a.clone());
                }
            }
            let old_results = ctx.op(op).results.clone();
            let new_results = ctx.op(new_op).results.clone();
            for (i, &old) in old_results.iter().enumerate() {
                ctx.replace_all_uses_with(old, new_results[i]);
            }
            ctx.erase_op(op);
            Ok(())
        }
        // bufferize_vpu_ops_interface.cpp:249-290 — VPU.SplitOp: per
        // result a SubView of the bufferized input at the walking axis
        // offset + a Copy into the result's output buffer
        ("VPU", "Split") => bufferize_split(ctx, op),
        // bufferize_vpu_ops_interface.cpp:476-494 — VPU.GroupSparseTensorOp:
        // a VPUIP.GroupSparseBufferOp over the bufferized data +
        // sparsity map, carrying isWeights + the sparsity compression
        // (the substrate attr form of SparsityCompressionAttr)
        ("VPU", "GroupSparseTensor") => {
            let operands: Vec<ValueId> = ctx.op(op).operands.clone();
            let result_tys: Vec<_> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| ctx.value(r).ty.clone())
                .collect();
            let new_op = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "GroupSparseBuffer"),
                operands,
                result_tys,
                ctx.op(op).loc.clone(),
                crate::vpux::ir::InsertPos::Before(op),
            );
            for key in [
                "is_weights",
                "sparsity_compression_axis",
                "sparsity_compression_num_elems",
                "sparsity_compression_alignment",
            ] {
                if let Some(a) = ctx.get_attr(op, key) {
                    ctx.set_attr(new_op, key, a.clone());
                }
            }
            let old_results = ctx.op(op).results.clone();
            let new_results = ctx.op(new_op).results.clone();
            for (i, &old) in old_results.iter().enumerate() {
                ctx.replace_all_uses_with(old, new_results[i]);
            }
            ctx.erase_op(op);
            Ok(())
        }
        // bufferize_vpu_nce_ops_interface.cpp — the NCE members the
        // corpus reaches (translated in nce_cluster_task.rs)
        ("VPU", "NCE.Convolution") => {
            nce_cluster_task::bufferize_nce_convolution(ctx, op, &PassContext::default())
        }
        ("VPU", "NCE.MaxPool") => {
            nce_cluster_task::bufferize_nce_max_pool(ctx, op, &PassContext::default())
        }
        ("VPU", "NCE.Eltwise") => {
            nce_cluster_task::bufferize_nce_eltwise(ctx, op, &PassContext::default())
        }
        // MILE-27 (the LLM graph's own NCE classes — the
        // bufferization boundary's stop ladder): AveragePool :579-635
        // (the 224 SDPA-window pools), DepthConvolution :637-706 (the
        // 28 SDPA depthwise convs), MatMul :1165-1224 (the 56
        // q/k/v/o projections — task type CONV)
        ("VPU", "NCE.AveragePool") => {
            nce_cluster_task::bufferize_nce_average_pool(ctx, op, &PassContext::default())
        }
        ("VPU", "NCE.DepthConvolution") => {
            nce_cluster_task::bufferize_nce_depth_convolution(ctx, op, &PassContext::default())
        }
        ("VPU", "NCE.MatMul") => {
            nce_cluster_task::bufferize_nce_mat_mul(ctx, op, &PassContext::default())
        }
        // LLM-COMPRESSOR RUNG 1.6 (the prefill compile arc's second
        // mapped boundary): NCEPermute :979-1163 — the Single Tile
        // path :1078-1160 (the prefill graph's 10 conv-band
        // expanded-form permuters, the isNCEPermute DPU-task words
        // under create_nce_cluster_task); the distributed form is a
        // loud boundary
        ("VPU", "NCE.Permute") => {
            nce_cluster_task::bufferize_nce_permute(ctx, op, &PassContext::default())
        }
        // every other bufferizable VPU op: loud, by name, with its
        // pattern file (no stand-ins)
        ("VPU", other) => Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.{other} at '{:?}' is bufferizable in the reference \
                 (bufferize_vpu_ops_interface.cpp:905-931 / \
                 bufferize_sw_ops_interface.cpp:341-547 / \
                 bufferize_vpu_nce_ops_interface.cpp) but its pattern is not \
                 translated",
                ctx.op(op).loc
            ),
        }),
        // allowUnknownOps + the opFilter: anything outside the
        // bufferizable surface is left as-is
        _ => Ok(()),
    }
}

/// bufferize_vpu_ops_interface.cpp:189-212 — the VPU.StridedSliceOp
/// pattern (the StridedSlice pairing, piece 4):
/// `createSubviewOp(newOutType, input, beginsAttr, outShapeAttr,
/// stridesAttr)` — the strides ride the SubView EXPLICITLY (the
/// Slice twin's nullptr arm) — + one output buffer
/// (`allocateBuffers` :204-205) + `createCopyResult` (:206). The
/// window's true strides are the source's strides scaled by the
/// slice's (mlir SubViewOp inferReturnType — the same
/// non-re-densifying convention bufferize_slice's type carries).
fn bufferize_strided_slice(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    let int_arr = |key: &str| -> Result<Vec<i64>, PassError> {
        ctx.get_attr(op, key)
            .and_then(|a| a.as_int_array())
            .map(|v| v.to_vec())
            .ok_or_else(|| PassError {
                pass: PASS,
                message: format!(
                    "VPU.StridedSlice at '{:?}' has no {key} attr \
                     (bufferize_vpu_ops_interface.cpp:200-201)",
                    ctx.op(op).loc
                ),
            })
    };
    let begins = int_arr("begins")?;
    let strides = int_arr("strides")?;
    let input = ctx.op(op).operands[0];
    let result_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let out_shape = result_ty.shape.raw().to_vec();
    let old_result = ctx.op(op).results[0];
    let src_strides = ctx.value(input).ty.get_strides();
    let sub_ty = crate::vpux::ir::types::NdType {
        bounds: None,
        order_explicit: false,
        strides: Some(
            src_strides
                .iter()
                .zip(strides.iter())
                .map(|(s, k)| s * k)
                .collect::<Vec<_>>(),
        ),
        ..result_ty.clone()
    };
    let sub_view = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SubView"),
        vec![input],
        vec![sub_ty],
        ctx.op(op).loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    ctx.set_attr(
        sub_view,
        "static_offsets",
        crate::vpux::ir::Attribute::IntArray(begins),
    );
    ctx.set_attr(
        sub_view,
        "static_sizes",
        crate::vpux::ir::Attribute::IntArray(out_shape),
    );
    ctx.set_attr(
        sub_view,
        "static_strides",
        crate::vpux::ir::Attribute::IntArray(strides),
    );
    let sv_val = ctx.op(sub_view).results[0];
    // allocateBuffers(individualBuffers = false) — one output buffer
    let alloc = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![result_ty.clone()],
        ctx.op(op).loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    let buffer = ctx.op(alloc).results[0];
    // createCopyResult — VPUIP.Copy(subView, buffer)
    let copy = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "Copy"),
        vec![sv_val, buffer],
        vec![result_ty],
        ctx.op(op).loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    let new_result = ctx.op(copy).results[0];
    ctx.replace_all_uses_with(old_result, new_result);
    ctx.erase_op(op);
    Ok(())
}

/// bufferize_vpu_ops_interface.cpp:229-243 — the VPU.SliceOp pattern:
/// `createSubviewOp(newOutType, input, static_offsets, static_sizes)`
/// (the dense-strides/nullptr arm, :233-234) + one output buffer
/// (`allocateBuffers` :236-237) + `createCopyResult` (:238 — the
/// MemRef/DistributedBuffer arm is the plain `VPUIP.Copy(subView,
/// buffer)` :50-52; the sparse arms are loud below — no corpus Slice is
/// sparse).
fn bufferize_slice(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    let static_offsets = ctx
        .get_attr(op, "static_offsets")
        .and_then(|a| a.as_int_array())
        .ok_or_else(|| PassError {
            pass: PASS,
            message: format!(
                "VPU.Slice at '{:?}' has no static_offsets attr \
                 (bufferize_vpu_ops_interface.cpp:233)",
                ctx.op(op).loc
            ),
        })?
        .to_vec();
    let static_sizes = ctx
        .get_attr(op, "static_sizes")
        .and_then(|a| a.as_int_array())
        .ok_or_else(|| PassError {
            pass: PASS,
            message: format!(
                "VPU.Slice at '{:?}' has no static_sizes attr \
                 (bufferize_vpu_ops_interface.cpp:233)",
                ctx.op(op).loc
            ),
        })?
        .to_vec();
    let input = ctx.op(op).operands[0];
    let result_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let old_result = ctx.op(op).results[0];
    // createSubviewOp — the SubView carries the slice's buffer type;
    // the window KEEPS the source's strides (mlir SubViewOp
    // inferReturnType — a sub-window does not re-densify: the true
    // strides of [1,8,4,1] over a compact [1,16,4,1] NHWC source are
    // the source's [64,1,16,16], not the window's own compact form).
    // The strides ride the SubView's result type for the DMA
    // transaction derivation (dma_transaction_utils.cpp's
    // reduceDimsForDma reads them).
    let src_strides = ctx.value(input).ty.get_strides();
    let sub_ty = crate::vpux::ir::types::NdType {
        bounds: None,
        order_explicit: false,
        strides: Some(src_strides),
        ..result_ty.clone()
    };
    // createSubviewOp — the SubView carries the slice's buffer type
    let sub_view = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "SubView"),
        vec![input],
        vec![sub_ty],
        ctx.op(op).loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    ctx.set_attr(
        sub_view,
        "static_offsets",
        crate::vpux::ir::Attribute::IntArray(static_offsets.to_vec()),
    );
    ctx.set_attr(
        sub_view,
        "static_sizes",
        crate::vpux::ir::Attribute::IntArray(static_sizes.to_vec()),
    );
    let sv_val = ctx.op(sub_view).results[0];
    // allocateBuffers(individualBuffers = false) — one output buffer
    let alloc = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![result_ty.clone()],
        ctx.op(op).loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    let buffer = ctx.op(alloc).results[0];
    // createCopyResult — VPUIP.Copy(subView, buffer)
    let copy = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "Copy"),
        vec![sv_val, buffer],
        vec![result_ty],
        ctx.op(op).loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    let new_result = ctx.op(copy).results[0];
    ctx.replace_all_uses_with(old_result, new_result);
    ctx.erase_op(op);
    Ok(())
}

/// bufferize_vpu_ops_interface.cpp:249-290 — the VPU.SplitOp pattern:
/// `matchFailed` on a non-constant axis (:254-256); per result i a
/// `createSubviewOp(newOutputType, input, svOffsets, svSizes)`
/// (:276-280, dense strides — the nullptr arm) + a `VPUIP.Copy` into
/// the result's buffer (:282), the offsets walking the split axis by
/// inputShape[axis] / numSplits (:270, :285).
///
/// Substrate judgment: the axis rides as the `axis_value` attr when the
/// importer folded it (the optimize_reorders convention); the
/// operand-form axis (a scalar const) resolves through its defining
/// const.Declare content — the two spellings of getAxisValue().
fn bufferize_split(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    let axis = match ctx.get_attr(op, "axis_value").and_then(|a| a.as_int()) {
        Some(a) => a,
        None => {
            // the operand form: operands = [input, axis const]
            let axis_val = *ctx.op(op).operands.get(1).ok_or_else(|| PassError {
                pass: PASS,
                message: format!(
                    "VPU.Split at '{:?}' has no axis operand and no axis_value attr \
                     (bufferize_vpu_ops_interface.cpp:254-256)",
                    ctx.op(op).loc
                ),
            })?;
            let def = ctx.defining_op(axis_val).ok_or_else(|| PassError {
                pass: PASS,
                message: format!(
                    "VPU.Split at '{:?}: the axis operand is not const — matchFailed \
                     (bufferize_vpu_ops_interface.cpp:254-256)",
                    ctx.op(op).loc
                ),
            })?;
            let content: Option<Vec<u8>> = match ctx.get_attr(def, "content_bytes") {
                Some(a) => a.as_byte_slice().map(|b| b.to_vec()),
                _ => None,
            };
            match content.as_deref() {
                Some([b0, b1, b2, b3, ..]) => i32::from_le_bytes([*b0, *b1, *b2, *b3]) as i64,
                _ => {
                    return Err(PassError {
                        pass: PASS,
                        message: format!(
                            "VPU.Split at '{:?}': the axis const content does not read \
                             (bufferize_vpu_ops_interface.cpp:254-256)",
                            ctx.op(op).loc
                        ),
                    })
                }
            }
        }
    };
    let num_splits = ctx
        .get_attr(op, "num_splits")
        .and_then(|a| a.as_int_array())
        .map(|v| v[0])
        .or_else(|| ctx.get_attr(op, "num_splits").and_then(|a| a.as_int()))
        .unwrap_or(ctx.op(op).results.len() as i64);
    if num_splits <= 0 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "Invalid number of splits: {num_splits} (bufferize_vpu_ops_interface.cpp:268)"
            ),
        });
    }
    let input = ctx.op(op).operands[0];
    let input_shape = ctx.value(input).ty.shape.raw().to_vec();
    if axis < 0 || axis as usize >= input_shape.len() {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.Split at '{:?}': axis {axis} out of rank {} \
                 (bufferize_vpu_ops_interface.cpp:260)",
                ctx.op(op).loc,
                input_shape.len()
            ),
        });
    }
    let offset_step = input_shape[axis as usize] / num_splits;

    let result_tys: Vec<_> = ctx
        .op(op)
        .results
        .iter()
        .map(|&r| ctx.value(r).ty.clone())
        .collect();
    let old_results = ctx.op(op).results.clone();
    let mut new_results: Vec<ValueId> = Vec::with_capacity(result_tys.len());
    let mut sv_offsets = vec![0i64; input_shape.len()];
    for (_i, ty) in result_tys.iter().enumerate() {
        let sv_sizes = ty.shape.raw().to_vec();
        // GQA RECONCILE (zdec17): createSubviewOp's SubViewOp::create
        // INFERS the result type (subview.cpp inferReturnTypes →
        // extractViewTile) — the outType argument only feeds the
        // distributed fixup. The window KEEPS the source's strides
        // (the same judgment bufferize_slice carries, pinned there by
        // the DMA-transaction derivation): the reference's split of
        // the [8,128] rope staging reads `%Split_13 = SubView ...
        // [8,128] to [8,64] {strides = [128, 1]}` — the strided window
        // type the rope-cache 2-D DMA forms derive from. OUR form
        // passed the SPLIT's compact result type — the flat 1024-B
        // reads in the zdec2 blob.
        let src_strides = ctx.value(input).ty.get_strides();
        let sv_ty = crate::vpux::ir::types::NdType {
            bounds: None,
            order_explicit: false,
            strides: Some(src_strides),
            ..ty.clone()
        };
        // createSubviewOp(newOutputType, input, svOffsets, svSizes) — the
        // dense-strides (nullptr) form
        let sub_view = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![input],
            vec![sv_ty],
            ctx.op(op).loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        ctx.set_attr(
            sub_view,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(sv_offsets.clone()),
        );
        ctx.set_attr(
            sub_view,
            "static_sizes",
            crate::vpux::ir::Attribute::IntArray(sv_sizes.clone()),
        );
        let sv_val = ctx.op(sub_view).results[0];
        // one output buffer per result + Copy(subView, buffer)
        let alloc = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ty.clone()],
            ctx.op(op).loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        let buffer = ctx.op(alloc).results[0];
        let copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![sv_val, buffer],
            vec![ty.clone()],
            ctx.op(op).loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        new_results.push(ctx.op(copy).results[0]);
        sv_offsets[axis as usize] += offset_step;
    }
    for (i, &old) in old_results.iter().enumerate() {
        ctx.replace_all_uses_with(old, new_results[i]);
    }
    ctx.erase_op(op);
    Ok(())
}

/// bufferize_sw_ops_interface.cpp:271-285 + bufferize_vpu_ops_interface.cpp
/// :393-409 — the VPU.ConcatOp copies form:
/// `allocateBuffers(individualBuffers = false)` — ONE output buffer —
/// then per input (rewriteWithOffsets :352-389, the static_offsets arm
/// zdec2 fires) a `createSubviewOp(inputType, outputBuffers[0],
/// curOffsets, curShape)` (the dense-strides/nullptr form) + a
/// `createCopyResult` Copy of the bufferized input into the SubView,
/// then `VPUIP::ConcatViewOp::create(newOutType, results,
/// outputBuffers[0])`.
///
/// The SubView result type keeps the OUTPUT BUFFER's strides — the
/// pinned dump form (zdec2.AFTER.ir: `memref<64x8x1x1xf16,
/// {order = #NHWC, strides = [16, 1, 16, 16]}` over the compact
/// `64x16x1x1` base: logical dims (N,C,H,W), the compact logical
/// strides of the base) — the same window-keeps-source-strides
/// judgment bufferize_slice carries.
fn bufferize_concat(ctx: &mut IrContext, op: OpId) -> Result<(), PassError> {
    // rewriteWithAxis (bufferize_vpu_ops_interface.cpp:298-350) — the
    // per_axis form: one output buffer, per input a SubView at the
    // WALKING offsets (svOffsets[axis] += svSizes[axis]) + a Copy,
    // then the ConcatView. LFM ROUND-14 (the walk's bufferize stop):
    // the FFN-gating ScaleShift Concat class
    // (`.as_scaleshift.expand_act_channels`, [8192,1,1,1]+[8192,15,1,1]
    // → [8192,16,1,1] on axis 1) is its first live producer. The
    // substrate's per_axis Int is the IE_ConcatAttr's axis with the
    // offset/stride fields at their null defaults (offset 0, stride
    // 1 — concat.td:613-619's OptionalParameters), so the walk is the
    // simple stride==1 arm; the offset/stride-bearing arms (the
    // svElemStrides SubView + the offset step) are the recorded loud
    // gap — no substrate op carries them.
    if let Some(axis) = ctx.get_attr(op, "per_axis").and_then(|a| a.as_int()) {
        return bufferize_concat_with_axis(ctx, op, axis);
    }
    if ctx.get_attr(op, "strides").is_some() {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.Concat at '{:?}' carries strides — the strided \
                 rewriteWithOffsets arm (bufferize_vpu_ops_interface.cpp:362-364) \
                 is not translated",
                ctx.op(op).loc
            ),
        });
    }
    let operands: Vec<ValueId> = ctx.op(op).operands.clone();
    let num_inputs = operands.len();
    // the substrate's Concat carries the per-input static_offsets as one
    // flattened IntArray of concatenated rows (the importer convention —
    // see ie.rs getConcatAxesFromOffsets)
    let flat_offsets = ctx
        .get_attr(op, "static_offsets")
        .and_then(|a| a.as_int_array())
        .ok_or_else(|| PassError {
            pass: PASS,
            message: format!(
                "VPU.Concat at '{:?}' has no static_offsets attr \
                 (bufferize_vpu_ops_interface.cpp:356, rewriteWithOffsets)",
                ctx.op(op).loc
            ),
        })?
        .to_vec();
    let in_rank = ctx.value(operands[0]).ty.shape.rank();
    if flat_offsets.len() != num_inputs * in_rank {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.Concat at '{:?}': static_offsets has {} values for {} \
                 inputs of rank {} (bufferize_vpu_ops_interface.cpp:356-364)",
                ctx.op(op).loc,
                flat_offsets.len(),
                num_inputs,
                in_rank
            ),
        });
    }

    let loc = ctx.op(op).loc.clone();
    let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
    let old_result = ctx.op(op).results[0];

    // allocateBuffers(individualBuffers = false) — ONE output buffer
    let alloc = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![out_ty.clone()],
        loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    let out_buff = ctx.op(alloc).results[0];
    // the window keeps the base buffer's (compact) strides
    let base_strides = ctx.value_type(out_buff).get_strides();

    // per input: SubView(outputBuffers[0], curOffsets, curShape) + Copy
    let mut copy_results: Vec<ValueId> = Vec::with_capacity(num_inputs);
    for (i, &input) in operands.iter().enumerate() {
        let in_ty = ctx.value_type(input).clone();
        let sv_sizes = in_ty.shape.raw().to_vec();
        let sv_offsets = flat_offsets[i * in_rank..(i + 1) * in_rank].to_vec();
        // createSubviewOp(newInputType, allocatedBufs[0], ...) — the
        // SubView carries the input's shape/order over the output buffer
        // with the base's strides
        let sub_ty = crate::vpux::ir::types::NdType {
            bounds: None,
            order_explicit: false,
            strides: Some(base_strides.clone()),
            ..in_ty.clone()
        };
        let sub_view = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![out_buff],
            vec![sub_ty.clone()],
            loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        ctx.set_attr(
            sub_view,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(sv_offsets),
        );
        ctx.set_attr(
            sub_view,
            "static_sizes",
            crate::vpux::ir::Attribute::IntArray(sv_sizes),
        );
        let sv_val = ctx.op(sub_view).results[0];
        // createCopyResult — VPUIP.Copy(newInput, subView)
        let copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![input, sv_val],
            vec![sub_ty.clone()],
            loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        copy_results.push(ctx.op(copy).results[0]);
    }

    // VPUIP::ConcatViewOp::create(newOutType, results, outputBuffers[0])
    let mut cv_operands = copy_results;
    cv_operands.push(out_buff);
    let concat_view = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "ConcatView"),
        cv_operands,
        vec![out_ty],
        loc,
        crate::vpux::ir::InsertPos::Before(op),
    );
    let new_result = ctx.op(concat_view).results[0];
    ctx.replace_all_uses_with(old_result, new_result);
    ctx.erase_op(op);
    Ok(())
}

/// bufferize_vpu_ops_interface.cpp:298-350 `rewriteWithAxis` — the
/// per_axis Concat bufferization: svOffsets walk the concat axis by
/// each input's extent (stride == 1, the null-default arm — the
/// reference computes svElemStrides only when the PerAxisAttr's
/// stride is set), per input a SubView over the ONE output buffer +
/// a Copy into it, then the ConcatView over the copy results. The
/// output buffer's compact strides ride the SubView types (the
/// rewriteWithOffsets convention above).
fn bufferize_concat_with_axis(ctx: &mut IrContext, op: OpId, axis: i64) -> Result<(), PassError> {
    let operands: Vec<ValueId> = ctx.op(op).operands.clone();
    let out_rank = ctx.value_type(ctx.op(op).results[0]).shape.rank();
    if axis < 0 || axis as usize >= out_rank {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "VPU.Concat at '{:?}' per_axis {axis} out of rank {out_rank} \
                 (bufferize_vpu_ops_interface.cpp:305)",
                ctx.op(op).loc
            ),
        });
    }
    let axis = axis as usize;
    let loc = ctx.op(op).loc.clone();
    let out_ty = ctx.value_type(ctx.op(op).results[0]).clone();
    let old_result = ctx.op(op).results[0];

    // allocateBuffers(individualBuffers = false) — ONE output buffer
    let alloc = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![out_ty.clone()],
        loc.clone(),
        crate::vpux::ir::InsertPos::Before(op),
    );
    let out_buff = ctx.op(alloc).results[0];
    let base_strides = ctx.value_type(out_buff).get_strides();

    // SmallVector<int64_t> svOffsets(outputRank, 0);
    let mut sv_offsets = vec![0i64; out_rank];
    let mut copy_results: Vec<ValueId> = Vec::with_capacity(operands.len());
    for &input in &operands {
        let in_ty = ctx.value_type(input).clone();
        let sv_sizes = in_ty.shape.raw().to_vec();
        let sub_ty = crate::vpux::ir::types::NdType {
            bounds: None,
            order_explicit: false,
            strides: Some(base_strides.clone()),
            ..in_ty.clone()
        };
        let sub_view = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![out_buff],
            vec![sub_ty.clone()],
            loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        ctx.set_attr(
            sub_view,
            "static_offsets",
            crate::vpux::ir::Attribute::IntArray(sv_offsets.clone()),
        );
        ctx.set_attr(
            sub_view,
            "static_sizes",
            crate::vpux::ir::Attribute::IntArray(sv_sizes.clone()),
        );
        let sv_val = ctx.op(sub_view).results[0];
        // createCopyResult(newOutType, newInput, subView) — the Copy's
        // destination is the SubView
        let copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![input, sv_val],
            vec![sub_ty],
            loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        copy_results.push(ctx.op(copy).results[0]);
        // svOffsets[axis] += svSizes[axis] (the stride==1 step)
        sv_offsets[axis] += sv_sizes[axis];
    }

    // VPUIP::ConcatViewOp::create(newOutType, results, outputBuffers[0])
    let mut cv_operands = copy_results;
    cv_operands.push(out_buff);
    let concat_view = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "ConcatView"),
        cv_operands,
        vec![out_ty],
        loc,
        crate::vpux::ir::InsertPos::Before(op),
    );
    let new_result = ctx.op(concat_view).results[0];
    ctx.replace_all_uses_with(old_result, new_result);
    ctx.erase_op(op);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder, OpName};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// The VPU.Convolution SW-model form (bufferize_sw_ops_interface.cpp:518 +
    /// sw_kernel.cpp:3072-3085): SW.Kernel with entry "convolution" and
    /// the {strides, padsBegin, padsEnd, dilations, group=1} run args.
    #[test]
    fn convolution_bufferizes_to_the_sw_kernel_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 8, 4, 4], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![16, 8, 1, 1], DimsOrder::OYXI)],
                body,
            );
            let wv = b.ctx().op(w).results[0];
            let conv = b.create(
                OpName::new("VPU", "Convolution"),
                vec![arg, wv],
                vec![f16(vec![1, 16, 4, 4], DimsOrder::NCHW)],
                body,
            );
            for (k, v) in [
                ("strides", vec![1, 1]),
                ("pads_begin", vec![0, 0]),
                ("pads_end", vec![0, 0]),
                ("dilations", vec![1, 1]),
            ] {
                b.ctx().set_attr(conv, k, Attribute::IntArray(v));
            }
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let sw = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "SW.Kernel")
            .expect("the SW.Kernel");
        // the run args: SwKernelRun's attrs ArrayAttr
        let run = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "SwKernelRun")
            .expect("the SwKernelRun");
        let args = ctx
            .get_attr(run, "attrs")
            .and_then(|a| match a {
                Attribute::Array(v) => Some(v.clone()),
                _ => None,
            })
            .expect("the run args ArrayAttr");
        assert_eq!(
            args.len(),
            5,
            "strides, padsBegin, padsEnd, dilations, group"
        );
        assert_eq!(args[0], Attribute::IntArray(vec![1, 1]));
        assert_eq!(args[1], Attribute::IntArray(vec![0, 0]));
        assert_eq!(args[2], Attribute::IntArray(vec![0, 0]));
        assert_eq!(args[3], Attribute::IntArray(vec![1, 1]));
        assert_eq!(
            args[4],
            Attribute::Int {
                value: 1,
                width: 32
            },
            "group = checked_cast<int32_t>(1)"
        );
        // the kernel function's entry name (VPU.kernel_entry on the
        // @VPU.SW builtin func)
        let kf = ctx
            .get_attr(sw, "kernel_function")
            .and_then(|a| a.as_str())
            .unwrap()
            .to_string();
        assert_eq!(kf, "@VPU.SW::@builtin_Convolution");
        // find the @VPU.SW module and pin the builtin func's attrs
        let mb = ctx.module_block();
        for f in ctx.walk_block(mb) {
            let o = ctx.op(f);
            if o.name.dialect == "builtin" && o.name.op == "module" {
                if ctx.get_attr(f, "sym_name").and_then(|a| a.as_str()) != Some("VPU.SW") {
                    continue;
                }
                let region = o.regions[0];
                let block = ctx.region(region).blocks[0];
                for &func in &ctx.block(block).ops {
                    if ctx.op(func).name.op == "func"
                        && ctx.get_attr(func, "sym_name").and_then(|a| a.as_str())
                            == Some("builtin_Convolution")
                    {
                        assert_eq!(
                            ctx.get_attr(func, "VPU.kernel_entry")
                                .and_then(|a| a.as_str()),
                            Some("convolution"),
                            "the builtin fn's kernel entry"
                        );
                        assert_eq!(
                            ctx.get_attr(func, "VPU.kernel_code")
                                .and_then(|a| a.as_str()),
                            Some("convolution.cpp"),
                            "the 2-field ctor source file"
                        );
                    }
                }
            }
        }
    }

    /// The MemPermute kernel arg (sw_kernel.cpp:1907-1910 +
    /// sw_utils.cpp:326-341): reversePermutation(memPerm) — pinned
    /// against the [0,1,2,3]→[0,2,3,1] ⇒ [2,0,1,3] example in
    /// convert_to_dma_utils.cpp:34-42.
    #[test]
    fn mem_permute_kernel_arg_is_the_reversed_permutation() {
        use crate::vpux::backend::lower_vpu2_vpuip::sw_kernel::reverse_permutation;
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 4, 8, 8], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let mp = b.create(
                OpName::new("VPU", "MemPermute"),
                vec![arg],
                vec![f16(vec![1, 4, 8, 8], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                mp,
                "mem_perm",
                Attribute::Opaque("[0, 2, 3, 1]".to_string()),
            );
            let mv = b.ctx().op(mp).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // the MemPermute takes the SW path (the golden-evidenced corpus
        // outcome — the zdec2 shave inventory)
        assert!(ops.iter().any(|&o| ctx.op(o).name.op == "SW.Kernel"));
        assert_eq!(
            ops.iter().any(|&o| ctx.op(o).name.op == "MemPermute"),
            false
        );
        // the pure permutation pin: reversePermutation([0,2,3,1]) =
        // [2,0,1,3] (the convert_to_dma_utils.cpp:34-42 example); the
        // identity is a fixed point
        assert_eq!(reverse_permutation(&[0, 2, 3, 1]), vec![2, 0, 1, 3]);
        assert_eq!(reverse_permutation(&[0, 1, 2, 3]), vec![0, 1, 2, 3]);
    }

    /// The Split pattern (bufferize_vpu_ops_interface.cpp:249-290): per
    /// result a SubView at the walking axis offset + a Copy into the
    /// result's buffer.
    #[test]
    fn split_bufferizes_to_subviews_and_copies() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 8, 4, 4], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let split = b.create(
                OpName::new("VPU", "Split"),
                vec![arg],
                vec![
                    f16(vec![1, 4, 4, 4], DimsOrder::NCHW),
                    f16(vec![1, 4, 4, 4], DimsOrder::NCHW),
                ],
                body,
            );
            b.ctx()
                .set_attr(split, "num_splits", Attribute::IntArray(vec![2]));
            b.ctx().set_attr(
                split,
                "axis_value",
                Attribute::Int {
                    value: 1,
                    width: 64,
                },
            );
            let (r0, r1) = (b.ctx().op(split).results[0], b.ctx().op(split).results[1]);
            b.create(OpName::new("func", "return"), vec![r0, r1], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let svs: Vec<_> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "SubView")
            .collect();
        assert_eq!(svs.len(), 2, "one SubView per result");
        let off0 = ctx.get_attr(svs[0], "static_offsets").unwrap().clone();
        let off1 = ctx.get_attr(svs[1], "static_offsets").unwrap().clone();
        assert_eq!(off0, Attribute::IntArray(vec![0, 0, 0, 0]));
        assert_eq!(
            off1,
            Attribute::IntArray(vec![0, 4, 0, 0]),
            "the walking axis offset (inputShape[axis] / numSplits = 4)"
        );
        assert_eq!(
            ops.iter().filter(|&&o| ctx.op(o).name.op == "Copy").count(),
            2
        );
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "Split")
                .count(),
            0,
            "the Split is erased"
        );
    }

    /// The PermuteCast pattern (bufferize_vpu_ops_interface.cpp:415-429):
    /// a VPUIP.PermuteCast view carrying dst_order + mem_perm, no
    /// allocation.
    #[test]
    fn permute_cast_bufferizes_to_the_view_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 4, 8, 8], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let pc = b.create(
                OpName::new("VPU", "PermuteCast"),
                vec![arg],
                vec![f16(vec![1, 4, 8, 8], DimsOrder::NHCW)],
                body,
            );
            b.ctx()
                .set_attr(pc, "dst_order", Attribute::Opaque("NHCW".into()));
            b.ctx()
                .set_attr(pc, "mem_perm", Attribute::Opaque("NCHW".into()));
            let pv = b.ctx().op(pc).results[0];
            b.create(OpName::new("func", "return"), vec![pv], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "PermuteCast")
                .count(),
            1
        );
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "alloc")
                .count(),
            0,
            "the view form allocates nothing"
        );
    }

    /// The Copy pattern (bufferize_vpu_ops_interface.cpp:137-147): one
    /// output buffer + VPUIP.Copy over the bufferized input.
    #[test]
    fn copy_bufferizes_to_vpui_p_copy() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 4, 8, 8], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let copy = b.create(
                OpName::new("VPU", "Copy"),
                vec![arg],
                vec![f16(vec![1, 4, 8, 8], DimsOrder::NCHW)],
                body,
            );
            let cv = b.ctx().op(copy).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert_eq!(
            ops.iter().filter(|&&o| ctx.op(o).name.op == "Copy").count(),
            1
        );
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "alloc")
                .count(),
            1
        );
    }

    /// The zdec2 Concat form (bufferize_sw_ops_interface.cpp:271-285 +
    /// bufferize_vpu_ops_interface.cpp:352-409), pinned to the reference
    /// dump (zdec2.AFTER.ir:257-262): ONE output buffer, per input a
    /// SubView at the static_offsets row + a Copy, then the ConcatView
    /// over the copy results + the buffer. The SubView keeps the BASE's
    /// compact logical strides — for the 64x16x1x1 NHWC base that is
    /// [16, 1, 16, 16] (logical dims N,C,H,W; dump-pinned).
    #[test]
    fn concat_bufferizes_to_the_copies_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![64, 8, 1, 1], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let cst = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![64, 8, 1, 1], DimsOrder::NHWC)],
                body,
            );
            let cstv = b.ctx().op(cst).results[0];
            let concat = b.create(
                OpName::new("VPU", "Concat"),
                vec![arg, cstv],
                vec![f16(vec![64, 16, 1, 1], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                concat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 0, 8, 0, 0]),
            );
            let cv = b.ctx().op(concat).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // one output buffer (individualBuffers = false)
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.op == "alloc"
                    && ctx.value_type(ctx.op(o).results[0]).shape.raw() == [64, 16, 1, 1])
                .count(),
            1
        );
        let subviews: Vec<_> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "SubView")
            .collect();
        assert_eq!(subviews.len(), 2, "one SubView per input");
        let sv0 = subviews[0];
        assert_eq!(
            ctx.get_attr(sv0, "static_offsets")
                .unwrap()
                .as_int_array()
                .unwrap(),
            [0, 0, 0, 0]
        );
        let sv1 = subviews[1];
        assert_eq!(
            ctx.get_attr(sv1, "static_offsets")
                .unwrap()
                .as_int_array()
                .unwrap(),
            [0, 8, 0, 0]
        );
        // the SubView result keeps the base's compact logical strides
        // (the dump-pinned [16, 1, 16, 16] elements = [256, 16, 256, 256]
        // BITS on this substrate — getStrides is bit-majority,
        // type_interfaces.hpp)
        assert_eq!(
            ctx.value_type(ctx.op(sv0).results[0]).get_strides(),
            vec![256, 16, 256, 256]
        );
        assert_eq!(
            ctx.get_attr(sv0, "static_sizes")
                .unwrap()
                .as_int_array()
                .unwrap(),
            [64, 8, 1, 1]
        );
        // the ConcatView: inputs = the two Copy results, last operand =
        // the output buffer
        let cv = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "ConcatView")
            .expect("the ConcatView");
        let cv_ops = ctx.op(cv).operands.clone();
        assert_eq!(cv_ops.len(), 3);
        let def_name = |v: ValueId| ctx.op(ctx.defining_op(v).expect("defined")).name.op.clone();
        assert_eq!(def_name(cv_ops[0]), "Copy");
        assert_eq!(def_name(cv_ops[1]), "Copy");
        assert_eq!(def_name(cv_ops[2]), "alloc");
        // the return now uses the ConcatView result (the RAUW)
        let ret = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "return")
            .unwrap();
        assert_eq!(ctx.op(ret).operands[0], ctx.op(cv).results[0]);
    }

    /// VPU.ShapeCast → VPUIP.ShapeCast carrying the shape attr
    /// (bufferize_vpu_ops_interface.cpp:592-604 — the dedicated overload,
    /// NOT the GenericReshape template).
    #[test]
    fn shape_cast_bufferizes_to_the_vpuip_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 4, 4], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let sc = b.create(
                OpName::new("VPU", "ShapeCast"),
                vec![arg],
                vec![f16(vec![1, 16, 2, 8], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(sc, "shape", Attribute::IntArray(vec![1, 16, 2, 8]));
            let sv = b.ctx().op(sc).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let sc = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("VPUIP", "ShapeCast"))
            .expect("the VPUIP.ShapeCast");
        assert_eq!(
            ctx.get_attr(sc, "shape").unwrap().as_int_array().unwrap(),
            [1, 16, 2, 8]
        );
        assert!(ops.iter().all(|&o| ctx.op(o).name.op != "GenericReshape"));
    }

    /// MILE-27 — bufferize_vpu_ops_interface.cpp:607-628: the
    /// LayoutCast lowers to a VPUIP.PermuteCast carrying dst_order,
    /// mem_perm (the OUTPUT order's affine map), and the
    /// is_layout_cast unit marker (ds27-bufferize.ir: `VPUIP.PermuteCast
    /// {dst_order = #NCHW, is_layout_cast, mem_perm = #NCHW}`).
    #[test]
    fn layout_cast_bufferizes_to_the_marked_permute_cast() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let arg = ctx.add_block_arg(body, f16(vec![1, 1, 1, 1536], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let mut out_ty = f16(vec![1, 1, 1, 1536], DimsOrder::NCHW);
            out_ty.order = DimsOrder::NCHW;
            let lc = b.create(
                OpName::new("VPU", "LayoutCast"),
                vec![arg],
                vec![f16(vec![1, 1, 1, 1536], DimsOrder::NCHW)],
                body,
            );
            b.ctx()
                .set_attr(lc, "dst_order", Attribute::Opaque("NCHW".into()));
            let lv = b.ctx().op(lc).results[0];
            b.create(OpName::new("func", "return"), vec![lv], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(ops.iter().all(|&o| ctx.op(o).name.op != "LayoutCast"));
        let pc = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("VPUIP", "PermuteCast"))
            .expect("the VPUIP.PermuteCast");
        assert_eq!(
            ctx.get_attr(pc, "dst_order"),
            Some(&Attribute::Opaque("NCHW".into())),
            "dstOrder verbatim"
        );
        assert_eq!(
            ctx.get_attr(pc, "mem_perm"),
            Some(&Attribute::Opaque("NCHW".into())),
            "mem_perm = the output order's affine map"
        );
        assert_eq!(
            ctx.get_attr(pc, "is_layout_cast"),
            Some(&Attribute::Bool(true)),
            "the LayoutCast-semantics unit marker"
        );
    }

    /// MILE-27 — bufferize_vpu_nce_ops_interface.cpp:579-635: the
    /// AveragePool becomes an AVEPOOL NCEClusterTask with the kernel
    /// attrs and NO weights/table operands.
    #[test]
    fn nce_average_pool_bufferizes_to_the_cluster_task_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let pool = {
            let arg = ctx.add_block_arg(body, f16(vec![1, 16, 12, 128], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let ret = b.create(OpName::new("func", "return"), vec![], vec![], body);
            let p = b.create(
                OpName::new("VPU", "NCE.AveragePool"),
                vec![arg],
                vec![f16(vec![1, 16, 2, 128], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(p, "kernel_size", Attribute::IntArray(vec![6, 1]));
            b.ctx()
                .set_attr(p, "strides", Attribute::IntArray(vec![6, 1]));
            b.ctx()
                .set_attr(p, "pad", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx()
                .set_attr(p, "ppe_quant_scale", Attribute::FloatArray(vec![1.0 / 6.0]));
            let _ = ret;
            p
        };
        crate::vpux::backend::lower_vpu2_vpuip::nce_cluster_task::bufferize_nce_average_pool(
            &mut ctx,
            pool,
            &PassContext::default(),
        )
        .unwrap();
        let ops = ctx.walk_block(body);
        let t = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        assert_eq!(
            ctx.get_attr(t, "nce_task_type").and_then(|a| a.as_int()),
            Some(3),
            "NCETaskType::AVEPOOL = 3 (VPUIP/attributes.td:70)"
        );
        assert_eq!(
            ctx.get_attr(t, "kernel_size")
                .and_then(|a| a.as_int_array()),
            Some(&[6i64, 1][..]),
            "the [KY, KX] kernel size"
        );
        // input + parent_in + parent_out + output_buff — no weights
        assert_eq!(ctx.op(t).operands.len(), 4);
        assert!(
            ctx.get_attr(t, "ppe_quant_scale").is_some(),
            "the average's quant scale rides the PPE"
        );
    }

    /// MILE-27 — bufferize_vpu_nce_ops_interface.cpp:637-706: the
    /// DepthConvolution becomes a DWCONV NCEClusterTask with the
    /// [KY,KX] kernel size from static_raw_filter_shape.
    #[test]
    fn nce_depth_convolution_bufferizes_to_the_cluster_task_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let dwconv = {
            let arg = ctx.add_block_arg(body, f16(vec![1, 48, 1, 32], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![48, 16, 1, 1], DimsOrder::OYXI)],
                body,
            );
            let wt = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    crate::vpux::ir::types::Shape(vec![48, 1, 1, 4]),
                    DimsOrder::OYXI,
                    crate::vpux::ir::types::ElemType::I32,
                    crate::vpux::ir::types::MemoryKind::DDR,
                )],
                body,
            );
            let wv = b.ctx().op(w).results[0];
            let wtv = b.ctx().op(wt).results[0];
            let d = b.create(
                OpName::new("VPU", "NCE.DepthConvolution"),
                vec![arg, wv, wtv],
                vec![f16(vec![1, 48, 1, 32], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(d, "strides", Attribute::IntArray(vec![1, 1]));
            b.ctx()
                .set_attr(d, "pad", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx().set_attr(
                d,
                "static_raw_filter_shape",
                Attribute::IntArray(vec![48, 16, 1, 1]),
            );
            d
        };
        crate::vpux::backend::lower_vpu2_vpuip::nce_cluster_task::bufferize_nce_depth_convolution(
            &mut ctx,
            dwconv,
            &PassContext::default(),
        )
        .unwrap();
        let ops = ctx.walk_block(body);
        let t = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        assert_eq!(
            ctx.get_attr(t, "nce_task_type").and_then(|a| a.as_int()),
            Some(1),
            "NCETaskType::DWCONV = 1 (VPUIP/attributes.td:68)"
        );
        assert_eq!(
            ctx.get_attr(t, "kernel_size")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1][..]),
            "the 4-D OYXI raw filter shape: KY=1, KX=2"
        );
        // input + weights + table + parent_in + parent_out + output
        assert_eq!(ctx.op(t).operands.len(), 6);
    }

    /// MILE-27 — bufferize_vpu_nce_ops_interface.cpp:1165-1224: the
    /// MatMul becomes a CONV NCEClusterTask; the 5-D grouped raw
    /// filter shape reads KY/KX at DimsGroups5D::Filter indices 3/4.
    #[test]
    fn nce_mat_mul_bufferizes_to_the_conv_task_form() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let mm = {
            let arg = ctx.add_block_arg(body, f16(vec![1, 128, 1, 1], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![2048, 128, 1, 1], DimsOrder::OYXI)],
                body,
            );
            let wt = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    crate::vpux::ir::types::Shape(vec![2048, 1, 1, 4]),
                    DimsOrder::OYXI,
                    crate::vpux::ir::types::ElemType::I32,
                    crate::vpux::ir::types::MemoryKind::DDR,
                )],
                body,
            );
            let wv = b.ctx().op(w).results[0];
            let wtv = b.ctx().op(wt).results[0];
            let m = b.create(
                OpName::new("VPU", "NCE.MatMul"),
                vec![arg, wv, wtv],
                vec![f16(vec![1, 2048, 1, 1], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(m, "strides", Attribute::IntArray(vec![1, 1]));
            b.ctx()
                .set_attr(m, "pad", Attribute::IntArray(vec![0, 0, 0, 0]));
            b.ctx().set_attr(
                m,
                "static_raw_filter_shape",
                Attribute::IntArray(vec![1, 2048, 128, 1, 1]),
            );
            m
        };
        crate::vpux::backend::lower_vpu2_vpuip::nce_cluster_task::bufferize_nce_mat_mul(
            &mut ctx,
            mm,
            &PassContext::default(),
        )
        .unwrap();
        let ops = ctx.walk_block(body);
        let t = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "NCEClusterTask")
            .expect("the NCEClusterTask");
        assert_eq!(
            ctx.get_attr(t, "nce_task_type").and_then(|a| a.as_int()),
            Some(0),
            "the MatMul task type is CONV (:1183)"
        );
        assert_eq!(
            ctx.get_attr(t, "kernel_size")
                .and_then(|a| a.as_int_array()),
            Some(&[1i64, 1][..]),
            "the 5-D grouped shape [G,OC,IC,KY,KX]: KY=3, KX=4"
        );
    }

    /// MILE-27 — allocateBuffers' sparse arm at Copy bufferization
    /// (allocate_buffers.cpp:76-91): a Copy over a (bufferized) grouped
    /// value allocates data+map buffers and targets a GroupSparseBuffer
    /// — the LLM graph's 28 per-layer CMX placements of the sparsified
    /// branches-concat filter (the dump's GroupSparseBuffer 29 /
    /// UngroupSparseBuffer 28 rows).
    #[test]
    fn copy_of_a_grouped_value_groups_the_output_buffer() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let _arg = ctx.add_block_arg(body, f16(vec![128, 128, 1, 1], DimsOrder::NHWC));
            let mut b = OpBuilder::new(&mut ctx);
            // the bufferized group (what the VPU.GroupSparseTensor
            // bufferization leaves behind): data + map operands
            let data = b.create(
                OpName::new("memref", "alloc"),
                vec![],
                vec![f16(vec![128, 128, 1, 1], DimsOrder::NHWC)],
                body,
            );
            let map = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    crate::vpux::ir::types::Shape(vec![128, 1, 1, 128]),
                    DimsOrder::NHWC,
                    crate::vpux::ir::types::ElemType::I1,
                    crate::vpux::ir::types::MemoryKind::DDR,
                )],
                body,
            );
            let dv = b.ctx().op(data).results[0];
            let mv = b.ctx().op(map).results[0];
            let group = b.create(
                OpName::new("VPUIP", "GroupSparseBuffer"),
                vec![dv, mv],
                vec![f16(vec![128, 128, 1, 1], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(group, "is_weights", Attribute::Bool(true));
            let gv = b.ctx().op(group).results[0];
            let cp = b.create(
                OpName::new("VPU", "Copy"),
                vec![gv],
                vec![f16(vec![128, 128, 1, 1], DimsOrder::NHWC)],
                body,
            );
            let cv = b.ctx().op(cp).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        OneShotBufferizeVPU2VPUIPPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        // the new GroupSparseBuffer (over the fresh data+map allocs)
        let groups: Vec<_> = ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "GroupSparseBuffer"))
            .collect();
        assert_eq!(
            groups.len(),
            2,
            "the source group + the copy's grouped output"
        );
        // the Copy's own output group: its operands are memref.allocs
        // (the data + sparsity-map buffers), not the source group's
        let copy_group = groups
            .into_iter()
            .find(|&g| {
                ctx.op(g).operands.iter().all(|&v| {
                    ctx.defining_op(v)
                        .is_some_and(|d| ctx.op(d).name.op == "alloc")
                })
            })
            .expect("the copy's grouped output buffer");
        assert_eq!(
            ctx.get_attr(copy_group, "is_weights"),
            Some(&Attribute::Bool(true)),
            "the group's is_weights carried over"
        );
        // the VPUIP.Copy targets the grouped buffer
        let copy = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("VPUIP", "Copy"))
            .expect("the VPUIP.Copy");
        assert_eq!(
            ctx.defining_op(ctx.op(copy).operands[1]),
            Some(copy_group),
            "the Copy's output operand is the GroupSparseBuffer"
        );
    }
}
