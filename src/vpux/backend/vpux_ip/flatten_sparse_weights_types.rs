//! FlattenSparseWeightsTypes — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/flatten_sparse_weights_types.cpp;
//! the NPU40XX pipeline member at pipelines.cpp:173-175, gated on
//! enableWeightsSparsity = true — the corrected option resolution).
//!
//! The three arms (`safeRunOnFunc` :154-158):
//! - `setDenseWeightsOperandType` (:33-52): an explicit dense-typed
//!   buffer for the NCE task's weights operand — the task keeps the
//!   dense-pretend type while the rest of the chain flattens.
//! - `compressConstWeightsType` (:55-84): the sparsified const's
//!   Sparsify transform flips to compressOutputType=true (the const's
//!   own type becomes the compressed form).
//! - `flattenShapes` (:86-123): every value whose type carries the
//!   compression scheme is retyped u8[totalByteSize, 1, 1, 1] with the
//!   scheme erased (`eraseSparsityCompression`), EXCEPT the NCE task's
//!   weights operand (`isNceWeightsOperand` :110-119).
//!
//! Substrate judgments (each recorded where made):
//! - setDenseWeightsOperandType: the substrate's task weights operand
//!   is ALREADY dense-shaped — the GroupSparseBuffer attr convention
//!   carries the scheme as `sparsity_compression_*` attrs, never as a
//!   type field, so there is no dense-clone to make (the reference
//!   clones the DeclareBuffer because ITS weights operand type is the
//!   SparseBufferType; ours is the plain F16 filter shape).
//! - compressConstWeightsType: the substrate's const carries the
//!   compressed byte window directly (`content_bytes` — the sparsify
//!   session's materialized form); the transform-flag flip changes
//!   only the const's inferred type, which no substrate reader
//!   consumes post-fusion (the fused constant is a separate op).
//! - flattenShapes: translated for real — the values whose defining
//!   ops carry the compression attrs (the fused Views, the substrate
//!   form of the sparse-typed operands) retype to the u8 byte form;
//!   the NCE weights operand is excluded exactly as :110-119.

use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{IrContext, OpId, ValueId};
use crate::vpux::ir::IrContext as _;
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.FlattenSparseWeightsTypes";

const COMPRESSION_KEYS: &[&str] = &[
    "sparsity_compression_axis",
    "sparsity_compression_num_elems",
    "sparsity_compression_alignment",
];

pub struct FlattenSparseWeightsTypesPass;

impl Pass for FlattenSparseWeightsTypesPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/flatten_sparse_weights_types.cpp:33-158 (setDenseWeightsOperandType + compressConstWeightsType + flattenShapes)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // the NCE weights operands (isNceWeightsOperand :110-119 — the
        // task's weights slot values, excluded from the flattening)
        let nce_weights: Vec<ValueId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| {
                ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "NCEClusterTask"
            })
            .flat_map(|t| nce_weights_operand(ctx, t))
            .collect();
        // flattenShapes (:123-151): walk every op, flatten the
        // compression-carrying operands/results
        let ops = ctx.walk_block(ctx.module_block());
        for op in ops {
            let od = ctx.op(op);
            let mut operand_idx = 0usize;
            for &v in od.operands.clone().iter() {
                if nce_weights.contains(&v) {
                    operand_idx += 1;
                    continue;
                }
                flatten_value(ctx, v);
                operand_idx += 1;
            }
            let _ = operand_idx;
            for &r in ctx.op(op).results.clone().iter() {
                if nce_weights.contains(&r) {
                    continue;
                }
                flatten_value(ctx, r);
            }
        }
        Ok(())
    }
}

/// The task's weights operand (the operandSegmentSizes frame: the
/// weights slot follows the input slot — nce_cluster_task.rs
/// `into_frame`).
fn nce_weights_operand(ctx: &IrContext, task: OpId) -> Option<ValueId> {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())?;
    let mut idx = 0usize;
    let mut slot = 0usize;
    // slot 0 = input (variadic), slot 1 = weights (the target)
    for (i, &s) in seg.iter().enumerate() {
        if i == 1 {
            return if s > 0 {
                Some(ctx.op(task).operands[idx])
            } else {
                None
            };
        }
        idx += s as usize;
        slot += 1;
    }
    let _ = slot;
    None
}

/// `flattenShape` (:94-108): a compression-carrying value retypes to
/// u8[totalByteSize, 1, 1, 1] with the scheme erased. On this
/// substrate the scheme carrier is the defining op's attr set (the
/// GroupSparseBuffer/View convention), and totalByteSize =
/// getAllocSize — the sum over OC of align(alignment,
/// align8(numElems * elemBitSize)) (:101 — `sparsityCompression
/// .getAllocSize(ndType.getElementType()).count()`).
fn flatten_value(ctx: &mut IrContext, v: ValueId) {
    let ty = ctx.value(v).ty.clone();
    let Some(def) = ctx.defining_op(v) else { return };
    let has = COMPRESSION_KEYS
        .iter()
        .any(|k| ctx.get_attr(def, k).is_some());
    if !has {
        return;
    }
    let num_elems = ctx
        .get_attr(def, "sparsity_compression_num_elems")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let alignment = ctx
        .get_attr(def, "sparsity_compression_alignment")
        .and_then(|a| a.as_int())
        .unwrap_or(16);
    let elem_bits = ty.elem_type.bit_width() as i64;
    let mut total = 0i64;
    for &n in &num_elems {
        let bytes = (n * elem_bits + 7) / 8;
        total += (bytes + alignment - 1) / alignment * alignment;
    }
    let flattened = NdType::new(
        Shape(vec![total, 1, 1, 1]),
        DimsOrder::NCHW,
        ElemType::U8,
        ty.mem_kind,
    );
    set_value_type(ctx, v, flattened);
    // eraseSparsityCompression (:63-78): the scheme leaves the op's
    // attr set (the type-field erasure mapped to the attr carrier)
    for k in COMPRESSION_KEYS {
        ctx.op_mut(def).attrs.remove(*k);
    }
}

/// mlir Value::setType — the substrate's direct value-type writer.
fn set_value_type(ctx: &mut IrContext, v: ValueId, ty: NdType) {
    let vid = v.0 as usize;
    ctx.values[vid].ty = ty;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_a_named_pass() {
        assert_eq!(FlattenSparseWeightsTypesPass.name(), PASS);
    }
}
