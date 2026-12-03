//! IE.broadcast-input-for-add — dialect/IE/transforms/passes/
//! broadcast_input_for_add.cpp (198 l), 1:1.
//!
//! THE MILE-16 EMBED/BROADCAST-CLASS OWNER: the SDPA-mask Adds carry a
//! runtime-broadcast (non-const) input this pass materializes as
//! IE.Broadcast (probe-evidence: the reference enters convert-to-scale-
//! shift with IE.Broadcast 28 where ours has none — ds15-mid-census;
//! CSE then folds the 28 identical mask broadcasts to ONE, and
//! adjust-for-vpu's convert-broadcast-to-tile turns it into the exit
//! Tile 1 whose 28 consumers take the adjust-layouts reorders).
//!
//! BroadcastInputRewriter (:57-165): a 4D Add whose inputs' shapes
//! differ materializes a NUMPY Broadcast on every input whose shape
//! differs from the output shape — EXCEPT the const trivial-C-bias form
//! (1xCx1x1 const input → the ScaleShift route) and the cross-broadcast
//! CMX overflow form (isBroadcastTooExpensiveForNCE).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::{IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::ie::create_broadcast_value;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// IE::getConstParentOp (const_attributes.cpp:52-62) — the defining op
/// chain walked up through FakeQuantize/Transpose/Negative/Reshape/
/// Broadcast/AffineReshape to a const.Declare.
fn get_const_parent_op(ctx: &IrContext, input: ValueId) -> Option<OpId> {
    let mut parent = ctx.defining_op(input)?;
    loop {
        let n = ctx.op(parent).name.to_string();
        if [
            "IE.FakeQuantize",
            "IE.Transpose",
            "IE.Negative",
            "IE.Reshape",
            "IE.Broadcast",
            "IE.AffineReshape",
        ]
        .contains(&n.as_str())
        {
            parent = ctx.defining_op(ctx.op(parent).operands[0])?;
        } else {
            break;
        }
    }
    if ctx.op(parent).name == OpName::new("const", "Declare") {
        Some(parent)
    } else {
        None
    }
}

/// :90-106 `isBroadcastTooExpensiveForNCE` — the cross-broadcast CMX
/// gate: output alloc size × runtime broadcast count over the effective
/// CMX (the NPU4000 DefaultHW resources: 1571840 total CMX_NN minus
/// the pinned reserved-memory sum — ie::NPU4000_TOTAL_CMX_BYTES).
fn is_broadcast_too_expensive_for_nce(
    ctx: &IrContext,
    output: ValueId,
    runtime_broadcast_count: usize,
) -> bool {
    let ty = &ctx.value(output).ty;
    let elem_bytes = match ty.elem_type {
        crate::vpux::ir::types::ElemType::F16 | crate::vpux::ir::types::ElemType::BF16 => 2,
        crate::vpux::ir::types::ElemType::F32 => 4,
        _ => 1,
    };
    let total: i64 = ty.shape.raw().iter().product::<i64>() * elem_bytes;
    total * runtime_broadcast_count as i64 > ie::NPU4000_TOTAL_CMX_BYTES
}

/// :57-165 `BroadcastInputRewriter` (root IE.Add — a walk-driver
/// pattern, collectOpsAndApplyPatterns).
struct BroadcastInputRewriter;

impl RewritePattern for BroadcastInputRewriter {
    fn name(&self) -> &'static str {
        "BroadcastInputRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/broadcast_input_for_add.cpp:57-165"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Add") {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        if od.operands.len() != 2 {
            return Ok(false);
        }
        let lhs = od.operands[0];
        let rhs = od.operands[1];
        let output = od.results[0];
        let lhs_shape = rw.ctx.value(lhs).ty.shape.raw().to_vec();
        let rhs_shape = rw.ctx.value(rhs).ty.shape.raw().to_vec();
        let output_shape = rw.ctx.value(output).ty.shape.raw().to_vec();
        // :83-86 — only 4D
        if lhs_shape.len() != 4 {
            return Ok(false);
        }
        // :88-90 — same shapes: nothing to do
        if lhs_shape == rhs_shape {
            return Ok(false);
        }
        // :92-113 findTrivialBiasInput — a const 1xCx1x1 input goes the
        // ScaleShift route, not a broadcast
        let trivial_bias = {
            let bias_input = if rw.ctx.value(lhs).ty == rw.ctx.value(output).ty {
                rhs
            } else {
                lhs
            };
            let bias_shape = rw.ctx.value(bias_input).ty.shape.raw().to_vec();
            let trivial = bias_shape.len() == 4
                && bias_shape[0] == 1
                && bias_shape[2] == 1
                && bias_shape[3] == 1;
            get_const_parent_op(rw.ctx, bias_input).is_some() && trivial
        };
        if trivial_bias {
            return Ok(false);
        }
        // :115-133 — which inputs need broadcast (the static arm; the
        // substrate's shapes are static — the DynamicBroadcast arms
        // cannot fire)
        let lhs_broadcast = lhs_shape != output_shape;
        let rhs_broadcast = rhs_shape != output_shape;
        // :146-149 — a STATIC runtime broadcast is one on a non-const
        // input (const inputs fold at compile time)
        let needs_static_runtime_broadcast =
            |input: ValueId, needs: bool| needs && get_const_parent_op(rw.ctx, input).is_none();
        let runtime_broadcast_count = needs_static_runtime_broadcast(lhs, lhs_broadcast) as usize
            + needs_static_runtime_broadcast(rhs, rhs_broadcast) as usize;
        // :151-161 — the cross-broadcast CMX gate (count >= 2)
        if runtime_broadcast_count >= 2
            && is_broadcast_too_expensive_for_nce(rw.ctx, output, runtime_broadcast_count)
        {
            return Ok(false);
        }
        // :163-176 — materialize the Broadcasts
        let base_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let mut lhs_input = lhs;
        let mut rhs_input = rhs;
        if lhs_broadcast {
            lhs_input = create_broadcast_value(
                rw,
                op,
                lhs,
                &output_shape,
                &format!("{base_loc}.broadcast_lhs"),
            )?;
        }
        if rhs_broadcast {
            rhs_input = create_broadcast_value(
                rw,
                op,
                rhs,
                &output_shape,
                &format!("{base_loc}.broadcast_rhs"),
            )?;
        }
        // :178-183 — the re-typed Add (same attrs, the broadcast
        // inputs) + extendOpLoc "as_add"
        let out_ty = rw.ctx.value(output).ty.clone();
        let new_add = rw.create_before(
            op,
            OpName::new("IE", "Add"),
            vec![lhs_input, rhs_input],
            vec![out_ty],
        );
        rw.ctx.op_mut(new_add).loc = Some(format!("{base_loc}.as_add"));
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_add, &k, v);
        }
        let res = rw.ctx.op(new_add).results[0];
        rw.replace_op(op, &[res]);
        Ok(true)
    }
}

pub struct BroadcastInputForAddPass;

impl Pass for BroadcastInputForAddPass {
    fn name(&self) -> &'static str {
        "IE.broadcast-input-for-add"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/broadcast_input_for_add.cpp:168-189 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in crate::vpux::passes::ie::func_bodies(module) {
            // collectOpsAndApplyPatterns (:186-189) — the Add-rooted
            // walk driver
            let ops: Vec<OpId> = module
                .walk_block(body)
                .into_iter()
                .filter(|&o| module.op(o).name == OpName::new("IE", "Add"))
                .collect();
            let mut set = PatternSet::new();
            set.add(Box::new(BroadcastInputRewriter));
            crate::vpux::passes::drivers::apply_patterns(module, &set, &ops).map_err(|e| {
                PassError {
                    pass: "IE.broadcast-input-for-add",
                    message: e,
                }
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        NdType::new(
            Shape(shape.clone()),
            DimsOrder::from_num_dims(shape.len()),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn block_arg(ctx: &mut IrContext, body: crate::vpux::ir::BlockId, ty: NdType) -> ValueId {
        ctx.add_block_arg(body, ty)
    }

    /// The mask-Add form: a 4D activation + a non-const 1x1xHxW runtime
    /// input at a 4D output — the runtime input gets a Broadcast.
    #[test]
    fn runtime_input_gets_broadcast() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let av = block_arg(&mut ctx, body, f16(vec![1, 16, 4, 4]));
            let mv = block_arg(&mut ctx, body, f16(vec![1, 1, 4, 4]));
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, mv],
                vec![f16(vec![1, 16, 4, 4])],
                body,
            );
            b.ctx().op_mut(add).loc = Some("mask_add".into());
            let sv = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        BroadcastInputForAddPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // IE::createBroadcast materializes the shape-value const operand
        // (broadcast_utils.cpp:48-54) — the op list carries it
        assert_eq!(
            names,
            vec![
                "const.Declare", // the broadcast's shape const
                "IE.Broadcast",  // broadcast_rhs of the mask input
                "IE.Add",        // the re-typed add
                "func.return",
            ]
        );
        // the broadcast target is the add's output shape
        let bc = ops[1];
        assert_eq!(
            ctx.value(ctx.op(bc).results[0]).ty.shape.raw(),
            &[1, 16, 4, 4]
        );
        // extendOpLoc "as_add" on the add
        assert_eq!(ctx.op(ops[2]).loc.as_deref(), Some("mask_add.as_add"));
    }

    /// A const 1xCx1x1 bias input goes the ScaleShift route — untouched.
    #[test]
    fn trivial_const_bias_is_untouched() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let before;
        {
            let av = block_arg(&mut ctx, body, f16(vec![1, 16, 4, 4]));
            let mut b = OpBuilder::new(&mut ctx);
            let c = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 16, 1, 1])],
                body,
            );
            let cv = b.ctx().op(c).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, cv],
                vec![f16(vec![1, 16, 4, 4])],
                body,
            );
            let sv = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
            before = ctx.walk_block(body).len();
        }
        BroadcastInputForAddPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before);
    }

    /// Same-shape inputs are untouched.
    #[test]
    fn same_shapes_untouched() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let before;
        {
            let av = block_arg(&mut ctx, body, f16(vec![1, 16, 4, 4]));
            let bv = block_arg(&mut ctx, body, f16(vec![1, 16, 4, 4]));
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, bv],
                vec![f16(vec![1, 16, 4, 4])],
                body,
            );
            let sv = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
            before = ctx.walk_block(body).len();
        }
        BroadcastInputForAddPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before);
    }
}
