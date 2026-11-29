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
//! | VPU.MatMul / RoPE / Add / Gather / AttentionDMA | VPUIP.SW.Kernel (+ VPU.SW module + SwKernelRun) | bufferize_sw_ops_interface.cpp:109-224 |
//!
//! Every other bufferizable VPU op (the :905-931 attach list + the SW
//! attach list :341-547 + the NCE set) fails LOUDLY by name with its
//! pattern file — no stand-ins.

use crate::vpux::backend::lower_vpu2_vpuip::sw_kernel::bufferize_sw_layer_op;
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
        // bufferize_sw_ops_interface.cpp:341-547 — the SW-layer members
        // translated in sw_kernel.rs (the corpus set)
        ("VPU", "MatMul" | "RoPE" | "Add" | "Gather" | "AttentionDMA") => {
            bufferize_sw_layer_op(ctx, op, &PassContext::default())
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
