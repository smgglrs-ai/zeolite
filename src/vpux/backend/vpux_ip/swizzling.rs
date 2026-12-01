//! Swizzling — dialect/VPUIP/transforms/passes/swizzling.cpp (942 l),
//! CORPUS-SCOPED 1:1 (the stage29-mnist4 session — the named owner of
//! the swizzled DPU addresses).
//!
//! THE CONFIG CORRECTION (the wave-6 resolution was wrong):
//! `enableActivationSwizzling` DEFAULTS TO TRUE (NPU40XX
//! dialect/VPUIP/transforms/passes.hpp:47-48, `cl::init(true)`) — the
//! golden mnist-12's DeclareBuffers empirically carry
//! `{swizzlingKey = 5}` (docs/data/mnist-12-convert-async-ops-to-tasks-
//! before.ir:10-12). Weights swizzling declines on the corpus anyway:
//! every conv is `constantsFused` and `_enableSwizzlingOfFusedConsts`
//! is false (swizzling.cpp:290-296, E#73720), the pools carry no
//! weights (canSwizzleWeights' null check :279-283).
//!
//! THE ACTIVATION ARM (canSwizzleActivation :593-652 +
//! activationBufferSwizzling :668-745, corpus-scoped):
//! - a task's output buffer is swizzlable iff EVERY user of the task's
//!   result is an NCEClusterTask (:609-622 — a view/DMA consumer
//!   declines), the output buffer is an allocation (:637-645), the
//!   output rank < 5 (:586-590), and the CMX usage check passes
//!   (:647-652 — the corpus never comes close to the 1.5 MB CMX, the
//!   recorded corpus-unreached arm);
//! - the swizzle key is ALWAYS SWIZZLING_KEY_5 (utils/swizzling_
//!   utils.hpp:27), the ADDRESS alignment =
//!   getAddressAlignmentForSwizzling(5, NPU40XX) = 16384 * 2 = 32768
//!   (utils/swizzling_utils.cpp:35-51), the SIZE alignment =
//!   SWIZZLING_SIZE_ALIGNMENT_VPUX40XX = 1024 (:18-21);
//! - the swizzled buffer's allocation carries the scheme (the
//!   reference replaces the memref.alloc with a VPURT.Alloc carrying
//!   addressAlignmentAttr + swizzlingKey, :726-733 — the substrate
//!   stamps the attrs on the memref.alloc; FeasibleAllocation reads
//!   the alignment attr, applies the size alignment, and propagates
//!   the key to the DeclareBuffer — the reference's own
//!   post-allocation form: `VPURT.DeclareBuffer <CMX_NN> [0] <131072>
//!   {swizzlingKey = 5 : i64}`).
//!
//! THE MNIST FORM: conv1/pool1/conv2 outputs swizzle (their only
//! consumers are the next NCE tasks — the parent_input/output operand
//! pairs); pool2's output feeds the PermuteCast view chain (a non-NCE
//! user declines it) and the fc's output feeds the slice-out DMA —
//! both stay unswizzled, exactly the golden's DeclareBuffer set.
//!
//! THE ELTWISE MATCHING LOOP (:842-891) and the weights arm are the
//! recorded corpus-unreached surface (no ELTWISE tasks, fused consts).
//! The pass runs at member 447 — the NCEClusterTasks are BARE
//! (pre-WrapIntoAsyncRegions), so the task walk reads the ops
//! directly.

use crate::vpux::ir::{Attribute, IrContext, OpId, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.Swizzling";

/// SWIZZLING_KEY_5 (utils/swizzling_utils.hpp:27).
pub const SWIZZLING_KEY_5: i64 = 5;
/// getAddressAlignmentForSwizzling(5, NPU40XX) = 16384 * archMultiplier(2)
/// (utils/swizzling_utils.cpp:35-51).
pub const SWIZZLING_ADDRESS_ALIGNMENT: i64 = 32768;
/// SWIZZLING_SIZE_ALIGNMENT_VPUX40XX (swizzling_utils.hpp:32).
pub const SWIZZLING_SIZE_ALIGNMENT: i64 = 1024;

/// canSwizzleActivation (:593-652) — the corpus form: every user of
/// the task's RESULT must be an NCEClusterTask, the output buffer an
/// allocation, the rank < 5.
fn can_swizzle_activation(ctx: &IrContext, task: OpId) -> bool {
    let result = ctx.op(task).results[0];
    let ty = ctx.value(result).ty.clone();
    if ty.shape.rank() >= 5 {
        return false;
    }
    for &u in ctx.users(result).iter() {
        let n = ctx.op(u).name.clone();
        if !(n.dialect == "VPUIP" && n.op == "NCEClusterTask") {
            return false;
        }
    }
    // the output buffer (operand slot 20) must be an allocation
    let Some(output_buff) = output_buff_of(ctx, task) else {
        return false;
    };
    if let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(output_buff).def {
        let n = ctx.op(op).name.clone();
        if n.dialect == "memref" && n.op == "alloc" {
            return true;
        }
    }
    false
}

/// The task's output-buffer operand (operandSegmentSizes slot 20 —
/// createNCEClusterTask's parent groups put the output buff there).
pub fn output_buff_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut op_idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == 20 {
            return if sz == 1 {
                operands.get(op_idx).copied()
            } else {
                None
            };
        }
        op_idx += sz as usize;
    }
    None
}

/// The task's input operand (operandSegmentSizes slot 0).
pub fn input_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut op_idx = 0usize;
    for (i, &sz) in seg.iter().enumerate() {
        if i == 0 {
            return if sz == 1 {
                operands.get(op_idx).copied()
            } else {
                None
            };
        }
        op_idx += sz as usize;
    }
    None
}

pub struct SwizzlingPass;

impl Pass for SwizzlingPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/swizzling.cpp (corpus-scoped: the activation arm — enableActivationSwizzling defaults TRUE on NPU40XX, the config correction; the weights arm declines on fused consts, the eltwise matching loop is the corpus-unreached surface)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // safeRunOnFunc's activation walk (:813-818): collect the
        // eligible tasks FIRST (the flags map), then stamp — the
        // two-phase order the reference keeps so the user-marking
        // (:648-652) sees the pre-stamp graph
        let tasks: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&t| {
                let n = &module.op(t).name;
                n.dialect == "VPUIP" && n.op == "NCEClusterTask"
            })
            .collect();
        let eligible: Vec<OpId> = tasks
            .iter()
            .copied()
            .filter(|&t| can_swizzle_activation(module, t))
            .collect();
        for t in eligible {
            let Some(buff) = output_buff_of(module, t) else {
                continue;
            };
            let crate::vpux::ir::ValueDef::OpResult { op: alloc, .. } = module.value(buff).def
            else {
                continue;
            };
            // activationBufferSwizzling's allocation replacement
            // (:726-733): the swizzle key + the address alignment ride
            // the allocation; FeasibleAllocation consumes them
            module.set_attr(
                alloc,
                "swizzlingKey",
                Attribute::Int {
                    value: SWIZZLING_KEY_5,
                    width: 64,
                },
            );
            module.set_attr(
                alloc,
                "alignment",
                Attribute::Int {
                    value: SWIZZLING_ADDRESS_ALIGNMENT,
                    width: 64,
                },
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{OpBuilder, OpName};

    fn ty(elems: i64) -> NdType {
        NdType::new(
            Shape(vec![1, 16, 4, elems]),
            DimsOrder::from_num_dims(4),
            ElemType::F16,
            MemoryKind::CMX_NN,
        )
    }

    /// The mnist dataflow shape: task A's result feeds only task B
    /// (NCE) — A swizzles; task C's result feeds a PermuteCast — C
    /// declines.
    #[test]
    fn the_mnist_swizzle_eligibility() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        let (task_a, task_b, task_c, alloc_a, alloc_c) = {
            let mut b = OpBuilder::new(&mut ctx);
            let alloc_a = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let av = b.ctx().op(alloc_a).results[0];
            let task_a = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![av, av],
                vec![ty(4)],
                body,
            );
            let ra = b.ctx().op(task_a).results[0];
            let alloc_b = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let bv = b.ctx().op(alloc_b).results[0];
            let task_b = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![ra, bv],
                vec![ty(4)],
                body,
            );
            let rb = b.ctx().op(task_b).results[0];
            let alloc_c = b.create(OpName::new("memref", "alloc"), vec![], vec![ty(4)], body);
            let cv = b.ctx().op(alloc_c).results[0];
            let task_c = b.create(
                OpName::new("VPUIP", "NCEClusterTask"),
                vec![rb, cv],
                vec![ty(4)],
                body,
            );
            let rc = b.ctx().op(task_c).results[0];
            let _pc = b.create(
                OpName::new("VPUIP", "PermuteCast"),
                vec![rc],
                vec![ty(4)],
                body,
            );
            (task_a, task_b, task_c, alloc_a, alloc_c)
        };
        let seg = vec![
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
        ];
        for t in [task_a, task_b, task_c] {
            ctx.set_attr(t, "operandSegmentSizes", Attribute::IntArray(seg.clone()));
        }
        let pc = PassContext::default();
        SwizzlingPass.run(&mut ctx, &pc).expect("run");
        // A's output buffer swizzles (its only consumer is task B, an
        // NCE task); C's declines (the PermuteCast user)
        assert_eq!(
            ctx.get_attr(alloc_a, "swizzlingKey")
                .and_then(|a| a.as_int()),
            Some(SWIZZLING_KEY_5),
            "the NCE-consumed output swizzles with key 5"
        );
        assert_eq!(
            ctx.get_attr(alloc_a, "alignment").and_then(|a| a.as_int()),
            Some(SWIZZLING_ADDRESS_ALIGNMENT),
            "the swizzled buffer's address alignment is 32768"
        );
        assert!(
            ctx.get_attr(alloc_c, "swizzlingKey").is_none(),
            "the PermuteCast-consumed output declines"
        );
        let _ = (task_b, task_c);
    }
}
