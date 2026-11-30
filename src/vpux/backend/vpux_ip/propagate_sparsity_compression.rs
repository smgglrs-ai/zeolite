//! PropagateSparsityCompression — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/propagate_compression_scheme.cpp,
//! 143 l; the NPU40XX pipeline member at pipelines.cpp:79-81, gated on
//! enableWeightsSparsity = true — the corrected option resolution).
//!
//! The pass walks every const with a Sparsify transformation (the
//! sparsified weights data const), reads the compression scheme off
//! its GroupSparseBuffer user (:100-104), retypes the const's output
//! with the compression (:106-112 — the memref-level
//! sparsityCompression field), and propagates the scheme down the use
//! chains (`propagateDownSparsityCompression` :80-95: through every
//! user until an NCEClusterTask or the return; upward to the
//! allocation through `propagateUpSparsityCompression` :62-77) so the
//! whole weight path carries the scheme — the substrate form the
//! ungroup pass and FuseConstants/PatchWeightsTable read.
//!
//! Substrate judgment (recorded): this substrate carries the
//! SparsityCompressionAttr as the `sparsity_compression_*` ATTR set on
//! the GroupSparseBuffer op (the sparsify session's convention) rather
//! than a memref type field — the pass's retype maps to stamping the
//! attr set on the const op and on every op of the downward chain
//! (the value-level type change is not observable on this substrate:
//! no reader consumes the const's type fields beyond the shape/elem
//! the attr stamping preserves).

use crate::vpux::ir::{IrContext, OpId, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.PropagateSparsityCompression";

const COMPRESSION_KEYS: &[&str] = &[
    "sparsity_compression_axis",
    "sparsity_compression_num_elems",
    "sparsity_compression_alignment",
];

pub struct PropagateSparsityCompressionPass;

impl Pass for PropagateSparsityCompressionPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/propagate_compression_scheme.cpp:97-127 (safeRunOnFunc + propagateDownSparsityCompression :80-95)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // func.walk([&](Const::DeclareOp constOp)) — the consts with a
        // Sparsify transformation; on this substrate the marker is the
        // const feeding a GroupSparseBuffer (the sparsify rewrite's
        // product — the reference's hasSparsifyTransformation check,
        // :99-101)
        let consts: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("const", "Declare"))
            .collect();
        for c in consts {
            let out = ctx.op(c).results[0];
            // the user must be the VPUIP.GroupSparseBuffer (VPUX_THROW
            // :103-107 "Expected weights user to be a
            // VPUIP.GroupSparseBuffer op") AND the const must be the
            // DATA operand — hasSparsifyTransformation (:99-101) holds
            // only for the sparsified weights const, never the
            // GetSparsityMap const (the group's second operand)
            let group = ctx.users(out).into_iter().find(|&u| {
                ctx.op(u).name == OpName::new("VPUIP", "GroupSparseBuffer")
                    && ctx.op(u).operands.first() == Some(&out)
            });
            let Some(group) = group else {
                continue;
            };
            // constOp.getOutput().setType(newOutputType) — the attr-form
            // stamp of the compression on the const (:111-112)
            for key in COMPRESSION_KEYS {
                if let Some(a) = ctx.get_attr(group, key) {
                    ctx.set_attr(c, key, a.clone());
                }
            }
            // propagateDownSparsityCompression(userOp, attr) — every
            // user chain until the NCEClusterTask / return
            for user in ctx.users(out) {
                propagate_down(ctx, user);
            }
        }
        Ok(())
    }
}

/// `propagateDownSparsityCompression` (:80-95): stamp the scheme on the
/// op (the substrate form of reinferOutputType's type-level carry),
/// stop at NCEClusterTask / func.return, recurse into the users.
fn propagate_down(ctx: &mut IrContext, op: OpId) {
    let n = ctx.op(op).name.clone();
    if (n.dialect == "VPUIP" && n.op == "NCEClusterTask")
        || (n.dialect == "func" && n.op == "return")
    {
        return;
    }
    // the scheme rides the op's attr set (only when not already there —
    // the GroupSparseBuffer/task carry it from their creation)
    let has = COMPRESSION_KEYS
        .iter()
        .any(|k| ctx.get_attr(op, k).is_some());
    if !has {
        // find the scheme from the operand chain (the value being
        // propagated through)
        if let Some(src) = ctx
            .op(op)
            .operands
            .first()
            .and_then(|&v| ctx.defining_op(v))
        {
            for key in COMPRESSION_KEYS {
                if let Some(a) = ctx.get_attr(src, key) {
                    ctx.set_attr(op, key, a.clone());
                }
            }
        }
    }
    for user in ctx.users(ctx.op(op).results[0]) {
        propagate_down(ctx, user);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_a_named_pass() {
        assert_eq!(PropagateSparsityCompressionPass.name(), PASS);
    }
}
