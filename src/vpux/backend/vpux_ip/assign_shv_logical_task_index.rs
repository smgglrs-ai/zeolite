//! AssignShvLogicalTaskIndex — translated 1:1 (corpus-scoped) from
//! npu_compiler `src/vpux_compiler/src/dialect/VPUIP/transforms/passes/
//! assign_shv_logical_task_index.cpp` (43 l).
//!
//! A module-level walk: every `VPUIP.SwKernel` that is an IO-DMA kernel
//! (sw_utils.cpp:519-531 `isIoDmaSwKernel` — the `uses_dma` attr or the
//! SW_KERNELS_IO_DMA entry-name membership) gets a monotonically
//! increasing `logical_task` i64 attr (sw_utils.hpp:307
//! LOGICAL_TASK_INDEX_ATTR_NAME). The consumer is SplitControlGraph's
//! excluded-range computation (split_control_graph.cpp:44-57
//! getLogicalTaskIdxForShvDmaTask) — the SHV submit-DMA tasks of one
//! logical task form a contiguous range the sync-point placement must
//! not split.

use crate::vpux::ir::{Attribute, IrContext, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.AssignShvLogicalTaskIndex";

pub struct AssignShvLogicalTaskIndexPass;

impl Pass for AssignShvLogicalTaskIndexPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/assign_shv_logical_task_index.cpp"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // safeRunOnModule — moduleOp->walk over every SwKernel, the walk
        // order (pre-order) is the reference's own. MILE-47: the
        // substrate op name is "VPUIP.SW.Kernel" (the .td pretty form —
        // the former "SwKernel" spelling matched NOTHING, so no
        // logical_task attr was ever stamped and the pass was a silent
        // no-op).
        let sw_kernels: Vec<crate::vpux::ir::OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name == OpName::new("VPUIP", "SW.Kernel"))
            .collect();
        let mut logical_task_index: i64 = 0;
        for op in sw_kernels {
            let io_dma = crate::vpux::backend::vpux_ip::add_copy_between_swkernels_and_network_io::is_io_dma_sw_kernel(module, op).map_err(
                |e| PassError {
                    pass: PASS,
                    message: e.message,
                },
            )?;
            if !io_dma {
                continue;
            }
            module.set_attr(
                op,
                "logical_task",
                Attribute::Int {
                    value: logical_task_index,
                    width: 64,
                },
            );
            logical_task_index += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::{OpBuilder, OpName};

    /// Two IO-DMA kernels (uses_dma) and one compute kernel: only the
    /// IO-DMA ones carry logical_task 0, 1 (assign_shv_logical_task_index
    /// .cpp:34-41). MILE-47: the ops carry the REAL substrate name
    /// "VPUIP.SW.Kernel" — the former "SwKernel" spelling made the walk
    /// filter (and the pass) a silent no-op.
    #[test]
    fn io_dma_kernels_get_monotonic_logical_task_indices() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        {
            let mut b = OpBuilder::new(&mut ctx);
            for uses_dma in [true, false, true] {
                let k = b.create(OpName::new("VPUIP", "SW.Kernel"), vec![], vec![], body);
                if uses_dma {
                    b.ctx().set_attr(k, "uses_dma", Attribute::Unit);
                }
            }
        }
        AssignShvLogicalTaskIndexPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let kernels: Vec<crate::vpux::ir::OpId> = ctx.block(body).ops.iter().copied().collect();
        assert_eq!(
            ctx.get_attr(kernels[0], "logical_task")
                .and_then(|a| a.as_int()),
            Some(0)
        );
        assert!(ctx.get_attr(kernels[1], "logical_task").is_none());
        assert_eq!(
            ctx.get_attr(kernels[2], "logical_task")
                .and_then(|a| a.as_int()),
            Some(1)
        );
    }
}
