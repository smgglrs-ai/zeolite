//! ResolveScatterUpdateByTransposePass — 1:1 from
//! `dialect/IE/transforms/passes/resolve_scatter_update_by_transpose.cpp`
//! (174 l, IE pipeline member 145 — right after the member-144
//! canonicalizer, before the AdjustForVPU family/165).
//!
//! THE CORPUS CARRIER (dump-pinned, ~/.cache/zeolite/refdump/
//! gqa-scatter-BEFORE.ir + gqa-scatter-AFTER.ir): zattn-gqa-rot's two
//! KV-cache ScatterUpdates (axis 2 over [1,1,4,128]) rewrite to the
//! axis-0 form over [4,1,1,128] — Transpose(input) + Transpose(updates)
//! with the (d2,d0,d1,d3) order, the axis-0 ScatterUpdate, and the
//! output Transpose (d1,d2,d0,d3) — the transposes the downstream
//! AdjustForVPU/AdjustLayouts machinery folds into the surrounding
//! reshapes (the boundary dump's [4,1,1,128] AffineReshape chain).
//!
//! The axis==0 arm (:78-91) just normalizes the axis_value attr
//! (shouldConvertScatterUpdateOp declines at :60-64, the
//! adjustedAxisValue==0 re-check covers the negative-axis form).

use crate::vpux::ir::types::{DimsOrder, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

fn transposed(ty: &NdType, order: &[i64]) -> NdType {
    let raw = ty.shape.raw();
    let out: Vec<i64> = order.iter().map(|&p| raw[p as usize]).collect();
    NdType::new(
        Shape(out),
        DimsOrder::from_num_dims(order.len()),
        ty.elem_type,
        MemoryKind::DDR,
    )
}

fn create_transpose(
    ctx: &mut IrContext,
    anchor: OpId,
    loc: &str,
    input: crate::vpux::ir::ValueId,
    order: Vec<i64>,
) -> OpId {
    let in_ty = ctx.value(input).ty.clone();
    let out_ty = transposed(&in_ty, &order);
    let op = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "Transpose"),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        crate::vpux::ir::InsertPos::Before(anchor),
    );
    ctx.set_attr(op, "order", Attribute::IntArray(order));
    op
}

/// TransposePlanning::matchAndRewrite (:76-160) — the axis!=0 arm.
fn resolve_one(ctx: &mut IrContext, op: OpId) -> Result<bool, String> {
    // shouldConvertScatterUpdateOp (:60-64): axis_value present and != 0
    let axis = match ctx.get_attr(op, "axis_value") {
        Some(Attribute::Int { value, .. }) => *value,
        Some(other) => return Err(format!("axis_value attr form {other:?}")),
        None => {
            return Err("axis_value is null (resolve_scatter_update_by_transpose.cpp:62)".into())
        }
    };
    if axis == 0 {
        return Ok(false);
    }
    let od = ctx.op(op);
    let (input, indices, updates) = (od.operands[0], od.operands[1], od.operands[2]);
    let input_shape = ctx.value(input).ty.shape.raw().to_vec();
    let rank = input_shape.len() as i64;
    // :93-94 — the negative-axis normalization
    let adjusted = (axis + rank) % rank;
    if adjusted == 0 {
        // :78-91 — the axis-0 normalize arm (the attr rewritten in
        // place, the operands carried)
        ctx.set_attr(
            op,
            "axis_value",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        return Ok(true);
    }

    // :96-104 — transposeInputOrder: [adjustedAxis, then 0.. skipping it]
    let mut input_order = vec![0i64; rank as usize];
    input_order[0] = adjusted;
    let mut ref_val = 0i64;
    for i in 1..rank {
        if ref_val == adjusted {
            ref_val += 1;
        }
        input_order[i as usize] = ref_val;
        ref_val += 1;
    }

    // :106-125 — transposeUpdatesOrder (indicesSize=1 on the corpus;
    // the general loops transcribed)
    let updates_rank = ctx.value(updates).ty.shape.rank() as i64;
    let indices_rank = ctx.value(indices).ty.shape.rank() as i64;
    let mut updates_order = vec![0i64; updates_rank as usize];
    updates_order[0] = adjusted;
    for i in 1..indices_rank {
        updates_order[i as usize] = updates_order[i as usize - 1] + 1;
    }
    updates_order[indices_rank as usize] = 0;
    for i in (indices_rank + 1)..(indices_rank + adjusted) {
        updates_order[i as usize] = updates_order[i as usize - 1] + 1;
    }
    for i in (indices_rank + adjusted)..updates_rank {
        updates_order[i as usize] = i;
    }

    // :135-143 — transposedUpdates + transposedInput + the axis-0
    // scatter_out (takeOpLoc chains)
    let updates_t = create_transpose(
        ctx,
        op,
        &crate::vpux::dialect::ie::take_op_loc(ctx, op, "transposed_updates"),
        updates,
        updates_order,
    );
    let input_t = create_transpose(
        ctx,
        op,
        &crate::vpux::dialect::ie::take_op_loc(ctx, op, "transposed_input"),
        input,
        input_order.clone(),
    );
    let scatter_ty = transposed(&ctx.value(ctx.op(op).results[0]).ty, &input_order);
    let scatter_out = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "ScatterUpdate"),
        vec![
            ctx.op(input_t).results[0],
            indices,
            ctx.op(updates_t).results[0],
        ],
        vec![scatter_ty],
        Some(crate::vpux::dialect::ie::take_op_loc(
            ctx,
            op,
            "scatter_out",
        )),
        crate::vpux::ir::InsertPos::Before(op),
    );
    ctx.set_attr(
        scatter_out,
        "axis_value",
        Attribute::Int {
            value: 0,
            width: 64,
        },
    );

    // :145-155 — the output Transpose (transposeOutputOrder) replaces
    // the original; extendOpLoc "transpose_out"
    let mut output_order = vec![0i64; rank as usize];
    let mut ref_val2 = 1i64;
    output_order[adjusted as usize] = 0;
    for i in 0..rank {
        if i != adjusted {
            output_order[i as usize] = ref_val2;
            ref_val2 += 1;
        }
    }
    let out_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let transpose_out = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("IE", "Transpose"),
        vec![ctx.op(scatter_out).results[0]],
        vec![out_ty],
        Some(crate::vpux::dialect::ie::append_loc(
            ctx,
            op,
            "transpose_out",
        )),
        crate::vpux::ir::InsertPos::Before(op),
    );
    ctx.set_attr(transpose_out, "order", Attribute::IntArray(output_order));

    let new_v = ctx.op(transpose_out).results[0];
    let old = ctx.op(op).results[0];
    ctx.replace_all_uses_with(old, new_v);
    ctx.erase_op(op);
    Ok(true)
}

pub struct ResolveScatterUpdateByTransposePass;

impl Pass for ResolveScatterUpdateByTransposePass {
    fn name(&self) -> &'static str {
        "ResolveScatterUpdateByTranspose"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/resolve_scatter_update_by_transpose.cpp:42-171"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // walkAndApplyPatterns (:163-169) over the ScatterUpdate
            // roots (the substrate's name filter)
            let ops: Vec<OpId> = module
                .walk_block(body)
                .into_iter()
                .filter(|&o| module.op(o).name == OpName::new("IE", "ScatterUpdate"))
                .collect();
            for op in ops {
                resolve_one(module, op).map_err(|e| PassError {
                    pass: "ResolveScatterUpdateByTranspose",
                    message: e,
                })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::ElemType;
    use crate::vpux::ir::{OpBuilder, OpName as N, ValueId};
    use crate::vpux::passes::Pass;

    fn f16(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(N::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// THE CORPUS FORM (gqa-scatter-BEFORE.ir :31-32 vs AFTER :33-40):
    /// the axis-2 [1,1,4,128] scatter becomes the axis-0 [4,1,1,128]
    /// form with the (d2,d0,d1,d3) input/updates transposes and the
    /// (d1,d2,d0,d3) output transpose.
    #[test]
    fn axis2_scatter_rewrites_to_axis0() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let (input, indices, updates): (ValueId, ValueId, ValueId) = {
            let i = ctx.add_block_arg(body, f16(vec![1, 1, 4, 128]));
            let u = ctx.add_block_arg(body, f16(vec![1, 1, 4, 128]));
            let mut b = OpBuilder::new(&mut ctx);
            let ix = b.create(
                N::new("const", "Declare"),
                vec![],
                vec![NdType::new(
                    Shape(vec![4]),
                    DimsOrder::from_num_dims(1),
                    ElemType::I32,
                    MemoryKind::DDR,
                )],
                body,
            );
            (i, b.ctx().op(ix).results[0], u)
        };
        let mut b = OpBuilder::new(&mut ctx);
        let sc = b.create(
            N::new("IE", "ScatterUpdate"),
            vec![input, indices, updates],
            vec![f16(vec![1, 1, 4, 128])],
            body,
        );
        b.ctx().set_attr(
            sc,
            "axis_value",
            Attribute::Int {
                value: 2,
                width: 64,
            },
        );
        let scv = b.ctx().op(sc).results[0];
        b.create(N::new("func", "return"), vec![scv], vec![], body);

        ResolveScatterUpdateByTransposePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        // the chain: Transpose(input) + Transpose(updates) +
        // ScatterUpdate(axis 0, [4,1,1,128]) + Transpose(out)
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "const.Declare".to_string(),
                "IE.Transpose".to_string(),
                "IE.Transpose".to_string(),
                "IE.ScatterUpdate".to_string(),
                "IE.Transpose".to_string(),
                "func.return".to_string(),
            ]
        );
        let scatter = ops[3];
        assert_eq!(
            ctx.get_attr(scatter, "axis_value"),
            Some(&Attribute::Int {
                value: 0,
                width: 64
            })
        );
        assert_eq!(
            ctx.value(ctx.op(scatter).results[0]).ty.shape.raw(),
            &[4, 1, 1, 128]
        );
        // the input/updates transposes carry (d2,d0,d1,d3) = [2,0,1,3];
        // the output transpose carries (d1,d2,d0,d3) = [1,2,0,3]
        assert_eq!(
            ctx.get_attr(ops[1], "order"),
            Some(&Attribute::IntArray(vec![2, 0, 1, 3]))
        );
        assert_eq!(
            ctx.get_attr(ops[2], "order"),
            Some(&Attribute::IntArray(vec![2, 0, 1, 3]))
        );
        assert_eq!(
            ctx.get_attr(ops[4], "order"),
            Some(&Attribute::IntArray(vec![1, 2, 0, 3]))
        );
        // the final output restores [1,1,4,128]
        assert_eq!(
            ctx.value(ctx.op(ops[4]).results[0]).ty.shape.raw(),
            &[1, 1, 4, 128]
        );
        // the locs: the takeOpLoc/appendLoc chains (the reference
        // creates transposedUpdates FIRST, then transposedInput — both
        // Before(op), so the input transpose lands second)
        assert_eq!(ctx.op(ops[1]).loc.as_deref(), Some("transposed_updates"));
        assert_eq!(ctx.op(ops[2]).loc.as_deref(), Some("transposed_input"));
        assert_eq!(ctx.op(ops[3]).loc.as_deref(), Some("scatter_out"));
        assert_eq!(ctx.op(ops[4]).loc.as_deref(), Some("transpose_out"));
    }

    /// The axis-0 scatter is untouched (shouldConvertScatterUpdateOp
    /// declines).
    #[test]
    fn axis0_scatter_is_untouched() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let input = ctx.add_block_arg(body, f16(vec![4, 1, 1, 128]));
        let updates = ctx.add_block_arg(body, f16(vec![4, 1, 1, 128]));
        let mut b = OpBuilder::new(&mut ctx);
        let sc = b.create(
            N::new("IE", "ScatterUpdate"),
            vec![input, updates, updates],
            vec![f16(vec![4, 1, 1, 128])],
            body,
        );
        b.ctx().set_attr(
            sc,
            "axis_value",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        let scv = b.ctx().op(sc).results[0];
        b.create(N::new("func", "return"), vec![scv], vec![], body);
        ResolveScatterUpdateByTransposePass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), 2);
    }
}
