//! AddBuffersForNetResults — translated 1:1
//! (conversion/passes/VPU2VPUIP/add_buffers_for_net_results.cpp:35-105
//! + the utils it drives,
//! dialect/VPUIP/utils/allocate_buffers_for_net_results.cpp:30-397).
//!
//! The golden-config resolution: `useMemrefForHostFunctionBufferization`
//! defaults FALSE (core/pipelines_options.hpp:288) — no host-func arm,
//! the copies are VPUIP.CopyOp.
//!
//! Translated here:
//! - `updateFuncOp` (:34-53) — append one entry-block arg per function
//!   result (the result attrs transfer is vacuous on this substrate:
//!   funcs carry no arg attrs).
//! - `updateReturnOps<VPUIP::CopyOp>` (:109-125) — a VPUIP.Copy from
//!   each return operand into the appended arg; the return operand
//!   becomes the copy's output.
//! - `updateCallsForNetResults` (:384-386 → updateCallOp :304-370) —
//!   the corpus networks have NO CallOpInterface ops (the walk finds
//!   none; a call op on this substrate is a loud error, the
//!   tryEliminateResultCopy/allocateBuffersOfType machinery is
//!   untranslated).
//!
//! The func TYPE judgment: the reference sets
//! `FunctionType::get(inputs ++ results, results)` (:38-40) — the
//! results stay in the type while the entry block gains the appended
//! args. This substrate carries the func type implicitly (block args
//! + the return operands), so the appended args ARE the type change;
//! the kept-results half is the return op's operands, unchanged in
//! count.

use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// add_buffers_for_net_results.cpp:35-48.
pub struct AddBuffersForNetResultsPass {
    /// core/pipelines_options.hpp:288 — defaults false.
    pub use_memref_for_host_function_bufferization: bool,
}

impl Default for AddBuffersForNetResultsPass {
    fn default() -> Self {
        AddBuffersForNetResultsPass {
            use_memref_for_host_function_bufferization: false,
        }
    }
}

const PASS: &str = "AddBuffersForNetResults";

impl Pass for AddBuffersForNetResultsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "conversion/passes/VPU2VPUIP/add_buffers_for_net_results.cpp:63-105 + dialect/VPUIP/utils/allocate_buffers_for_net_results.cpp:34-125"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // :67-70 — the CallOpInterface walk (none on the corpus; any
        // call op is loud)
        for o in module.walk_block(module.module_block()) {
            let n = &module.op(o).name;
            if (n.dialect == "func" && n.op == "call")
                || (n.dialect == "Core" && n.op == "NestedCall")
            {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "call op '{}' found — updateCallOp (allocate_buffers_for_net_results.cpp:304-370) \
                         is not translated",
                        n
                    ),
                });
            }
        }

        // :71-96 — the func set: every func.func whose closest module
        // parent is not @VPU.SW and which is not external. On this
        // substrate the VPU.SW builtin funcs live INSIDE the @VPU.SW
        // builtin.module (skipped by the module-name check); the
        // network funcs live directly in the root module.
        let mb = module.module_block();
        let func_ops: Vec<OpId> = module
            .block(mb)
            .ops
            .iter()
            .copied()
            .filter(|&o| {
                let n = &module.op(o).name;
                n.dialect == "func" && n.op == "func"
            })
            .collect();

        // :75-79 — the host-func arm is OFF (the golden default);
        // asserted so a config change cannot silently skip it
        if self.use_memref_for_host_function_bufferization {
            return Err(PassError {
                pass: PASS,
                message:
                    "useMemrefForHostFunctionBufferization is not translated (OFF in the golden config — \
                     core/pipelines_options.hpp:288)"
                    .into(),
            });
        }

        // :98 — updateFuncBoundariesForNetResults<VPUIP::CopyOp>
        update_func_boundaries_for_net_results(module, &func_ops)?;
        // :104 — updateCallsForNetResults: no call ops on the corpus
        // (walked above)
        Ok(())
    }
}

/// allocate_buffers_for_net_results.cpp:376-382
/// `updateFuncBoundariesForNetResults` = updateFuncOp + updateReturnOps.
fn update_func_boundaries_for_net_results(
    ctx: &mut IrContext,
    func_ops: &[OpId],
) -> Result<(), PassError> {
    for &func in func_ops {
        let region = ctx.op(func).regions[0];
        let block = ctx.region(region).blocks[0];

        // updateFuncOp (:34-53): append one arg per result
        let returns: Vec<OpId> = ctx
            .block(block)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "return")
            .collect();
        if returns.len() != 1 {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "func at '{:?}' has {} returns — the corpus networks are single-return",
                    ctx.op(func).loc,
                    returns.len()
                ),
            });
        }
        let ret = returns[0];
        let ret_operands: Vec<ValueId> = ctx.op(ret).operands.clone();

        // getResultLocationProvider (:57-97): for the ENTRY-POINT func
        // the provider reads the net.NetworkInfo outputs' DataInfo locs
        // — outputsInfo[operand.getOperandNumber()]->getLoc() — and
        // updateReturnOps (:109-125) uses it as the Copy's loc when
        // present (the return op's own loc otherwise, :114-117). The
        // DataInfo locs ride the func as `net_output_locs` (to_substrate
        // stamps them — IE.cpp:6402-6422); empty = the net info absent
        // (the reference's test arm).
        let out_locs: Vec<String> = ctx
            .get_attr(func, "net_output_locs")
            .and_then(|a| match a {
                crate::vpux::ir::Attribute::StrArray(v) => Some(v.clone()),
                _ => None,
            })
            .unwrap_or_default();

        let mut appended: Vec<ValueId> = Vec::with_capacity(ret_operands.len());
        for &v in &ret_operands {
            let ty = ctx.value(v).ty.clone();
            appended.push(ctx.add_block_arg(block, ty));
        }

        // updateReturnOps<VPUIP::CopyOp> (:109-125): a Copy before the
        // return, the operand becomes the copy's output. The location
        // provider (:57-97) supplies the NetworkInfo output's loc
        // (outputsInfo[idx]->getLoc()); with the net info absent the
        // copy keeps the return op's loc (the empty test arm).
        for (idx, &v) in ret_operands.iter().enumerate() {
            let out_ty = ctx.value(appended[idx]).ty.clone();
            let copy_loc = match out_locs.get(idx) {
                Some(name) => Some(name.clone()),
                None => ctx.op(ret).loc.clone(),
            };
            let copy = crate::vpux::ir::create_op_at(
                ctx,
                OpName::new("VPUIP", "Copy"),
                vec![v, appended[idx]],
                vec![out_ty],
                copy_loc,
                InsertPos::Before(ret),
            );
            let copy_out = ctx.op(copy).results[0];
            ctx.values[v.0 as usize]
                .uses
                .retain(|u| !(u.op == ret && u.operand == idx));
            ctx.op_mut(ret).operands[idx] = copy_out;
            ctx.values[copy_out.0 as usize].uses.insert(
                0,
                crate::vpux::ir::Use {
                    op: ret,
                    operand: idx,
                },
            );
        }
    }
    Ok(())
}
