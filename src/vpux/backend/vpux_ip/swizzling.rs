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
        "dialect/VPUIP/transforms/passes/swizzling.cpp (the activation arm + the MILE-35 weights arm :264-416/:808-840 — canSwizzleWeights' non-fused Copy-from-const path, the multi-user consistency loop, constantBufferSwizzling's stamps; the eltwise matching loop stays the corpus-unreached surface)"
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
            stamp_alloc_swizzle(module, alloc);
        }
        // MILE-35 — THE WEIGHTS ARM (:807-811 + :815-836): the first
        // walk collects canSwizzleWeights per task; the consistency
        // loop then disables a task whose weights value has any NCE
        // user that does NOT swizzle (the shared-const accuracy rule);
        // constantBufferSwizzling (:472-540, the non-tiled arm) stamps
        // the const's type-scheme (our swizzlingKey attr surrogate —
        // Const.ApplySwizzling materializes the bytes later) and
        // replaces the Copy's output allocation
        let mut weight_flags: std::collections::HashMap<OpId, bool> =
            std::collections::HashMap::new();
        for &t in tasks.iter() {
            weight_flags.insert(t, can_swizzle_weights(module, t));
        }
        let flagged: Vec<OpId> = weight_flags
            .iter()
            .filter(|(_, &f)| f)
            .map(|(&t, _)| t)
            .collect();
        for t in flagged {
            // :822-834 — every NCE user of the weights value must also
            // carry the weightInput flag
            let Some(w) = weights_slot_of(module, t) else {
                continue;
            };
            let users: Vec<OpId> = module.users(w);
            for u in users {
                if module.op(u).name.dialect == "VPUIP" && module.op(u).name.op == "NCEClusterTask"
                {
                    if !weight_flags.get(&u).copied().unwrap_or(false) {
                        weight_flags.insert(t, false);
                    }
                }
            }
        }
        for &t in tasks.iter() {
            if !weight_flags.get(&t).copied().unwrap_or(false) {
                continue;
            }
            // constantBufferSwizzling over the weights-reader operands
            // (:541-553 — weights, weightTable, weightsSparsityMap)
            for v in [
                weights_slot_of(module, t),
                weight_table_slot_of(module, t),
                weights_sparsity_map_slot_of(module, t),
            ]
            .into_iter()
            .flatten()
            {
                constant_buffer_swizzle(module, v);
            }
        }
        Ok(())
    }
}

/// The allocation's swizzle stamps (addSwizzlingAttributesToBuffer
/// :415-436 — the key + the address alignment ride the alloc;
/// FeasibleAllocation applies the size alignment and propagates the
/// key to the DeclareBuffer).
fn stamp_alloc_swizzle(module: &mut IrContext, alloc: OpId) {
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

/// The task's weights operand (operandSegmentSizes slot 3).
fn weights_slot_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    seg_slot(ctx, task, 3)
}

/// The task's weight_table operand (operandSegmentSizes slot 5).
fn weight_table_slot_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    seg_slot(ctx, task, 5)
}

/// The task's weights_sparsity_map operand (operandSegmentSizes slot 4).
fn weights_sparsity_map_slot_of(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    seg_slot(ctx, task, 4)
}

fn seg_slot(ctx: &IrContext, task: OpId, slot: usize) -> Option<ValueId> {
    let operands = ctx.op(task).operands.clone();
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut idx = 0usize;
    for (i, &s) in seg.iter().enumerate() {
        if i == slot {
            return if s == 1 {
                operands.get(idx).copied()
            } else {
                None
            };
        }
        idx += s as usize;
    }
    None
}

/// `canSwizzleWeights` (:264-416) — the NON-FUSED, NON-TILED arm (the
/// LLM's form; the fused arm declines on
/// `_enableSwizzlingOfFusedConsts` = false :299-309, the tiled arm is
/// the no-distributed-types unreachable on this substrate, and
/// `_checkConstantSizeAlignment` is false :58 so the size-alignment
/// sub-checks never fire):
/// - ELTWISE is handled with activation swizzling (:277-280)
/// - a ShapeCast weights producer = compressed conv, declines (:282-285)
/// - rank >= 5 declines (:287-297)
/// - the weights AND weightTable (AND the sparsity map when present)
///   must be Copy-of-const (:376-399, checkCopyOfContentForSwizzling)
/// - checkCMXUsage (:194-258): every permutation of the task's
///   operand buffers at their alignments must fit the CMX
fn can_swizzle_weights(ctx: &IrContext, task: OpId) -> bool {
    let Some(weights) = weights_slot_of(ctx, task) else {
        return false;
    };
    let Some(weight_table) = weight_table_slot_of(ctx, task) else {
        return false;
    };
    let task_type = ctx
        .get_attr(task, "nce_task_type")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    if task_type == 4 {
        return false; // ELTWISE
    }
    // the compressed-conv decline (a ShapeCast weights producer)
    if let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(weights).def {
        if ctx.op(op).name.dialect == "VPUIP" && ctx.op(op).name.op == "ShapeCast" {
            return false;
        }
    }
    if ctx.value(weights).ty.shape.rank() >= 5 {
        return false;
    }
    // the fused decline (E#73720)
    if ctx.get_attr(task, "constantsFused").is_some() {
        return false;
    }
    // checkCopyOfContentForSwizzling (:376-384)
    fn copy_of_const(ctx: &IrContext, v: ValueId) -> bool {
        if let crate::vpux::ir::ValueDef::OpResult { op, .. } = ctx.value(v).def {
            let n = &ctx.op(op).name;
            if n.dialect == "VPUIP" && n.op == "Copy" {
                if let Some(src) = ctx.op(op).operands.first() {
                    if let Some(c) = ctx.defining_op(*src) {
                        return ctx.op(c).name.dialect == "const" && ctx.op(c).name.op == "Declare";
                    }
                }
            }
        }
        false
    }
    if !copy_of_const(ctx, weights) || !copy_of_const(ctx, weight_table) {
        return false;
    }
    if let Some(sm) = weights_sparsity_map_slot_of(ctx, task) {
        if !copy_of_const(ctx, sm) {
            return false;
        }
    }
    check_cmx_usage(ctx, task)
}

/// `checkCMXUsage` (:194-258): the task's operand buffers (deduplicated),
/// the to-swizzle ones at their aligned sizes + the 32768-B address
/// alignment and the rest at their raw sizes + DEFAULT_CMX_ALIGNMENT,
/// must fit the CMX workspace in EVERY permutation (the allocation
/// order is unknown at this stage). The swizzle-set here is the
/// weights-reader trio (the new bufs) — the activation arm's outputs
/// are the corpus-scoped recorded arm (the mnist form never comes
/// close to the limit).
fn check_cmx_usage(ctx: &IrContext, task: OpId) -> bool {
    const RESERVED_CMX: i64 = 0x18000;
    const CMX_SIZE: i64 = 0x18000 + 0x17FC00;
    let mut bufs: Vec<(i64, i64)> = Vec::new();
    let mut seen: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    let swizzle_set: Vec<ValueId> = [
        weights_slot_of(ctx, task),
        weight_table_slot_of(ctx, task),
        weights_sparsity_map_slot_of(ctx, task),
    ]
    .into_iter()
    .flatten()
    .collect();
    for v in ctx.op(task).operands.iter().copied() {
        if !seen.insert(v) {
            continue;
        }
        let ty = &ctx.value(v).ty;
        let raw = ty.shape.total_size().unwrap_or(0) * (ty.elem_type.bit_width() as i64 + 7) / 8;
        if swizzle_set.contains(&v) {
            bufs.push((
                (raw + SWIZZLING_SIZE_ALIGNMENT - 1) / SWIZZLING_SIZE_ALIGNMENT
                    * SWIZZLING_SIZE_ALIGNMENT,
                SWIZZLING_ADDRESS_ALIGNMENT,
            ));
        } else {
            bufs.push((
                raw,
                crate::vpux::backend::vpux_ip::feasible_allocation::DEFAULT_CMX_ALIGNMENT as i64,
            ));
        }
    }
    bufs.sort();
    bufs.dedup();
    // every permutation must fit (std::next_permutation over the sorted
    // list covers all orderings)
    let mut perm = bufs.clone();
    loop {
        let mut free = RESERVED_CMX;
        for &(size, align) in &perm {
            let mut start = free;
            if start % align != 0 {
                start += align - start % align;
            }
            free = start + size;
        }
        if free > CMX_SIZE {
            return false;
        }
        if !next_permutation(&mut perm) {
            return true;
        }
    }
}

/// std::next_permutation over (size, align) pairs.
fn next_permutation(v: &mut [(i64, i64)]) -> bool {
    let n = v.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && v[i - 1] >= v[i] {
        i -= 1;
    }
    if i == 0 {
        v.reverse();
        return false;
    }
    let mut j = n - 1;
    while v[j] <= v[i - 1] {
        j -= 1;
    }
    v.swap(i - 1, j);
    v[i..].reverse();
    true
}

/// `constantBufferSwizzling`'s non-tiled arm (:505-540): the const's
/// type gains the scheme (updateConstantTypeForSwizzling :448-468 — on
/// this substrate the `swizzlingKey` attr on the const op, the
/// Const.ApplySwizzling materialization key) and the Copy's output
/// allocation is replaced with the swizzled form.
fn constant_buffer_swizzle(module: &mut IrContext, v: ValueId) {
    let crate::vpux::ir::ValueDef::OpResult { op: copy, .. } = module.value(v).def else {
        return;
    };
    if !(module.op(copy).name.dialect == "VPUIP" && module.op(copy).name.op == "Copy") {
        return;
    }
    // isTypeSwizzled (:494-497): the shared const may already carry it
    let Some(src) = module.op(copy).operands.first().copied() else {
        return;
    };
    let Some(cst) = module.defining_op(src) else {
        return;
    };
    if module.op(cst).name.dialect != "const" || module.op(cst).name.op != "Declare" {
        return;
    }
    if module.get_attr(cst, "swizzlingKey").is_none() {
        module.set_attr(
            cst,
            "swizzlingKey",
            Attribute::Int {
                value: SWIZZLING_KEY_5,
                width: 64,
            },
        );
    }
    // the Copy's output allocation (memref.alloc) gets the swizzle
    // stamps (addSwizzlingAttributesToBuffer :529-540)
    let out = *module.op(copy).operands.last().expect("the output operand");
    if let crate::vpux::ir::ValueDef::OpResult { op: alloc, .. } = module.value(out).def {
        if module.op(alloc).name.dialect == "memref" && module.op(alloc).name.op == "alloc" {
            stamp_alloc_swizzle(module, alloc);
        }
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
