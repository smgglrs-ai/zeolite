//! IE.adjust-layouts — dialect/IE/transforms/passes/adjust_layouts.cpp
//! (146 l), 1:1. A partial conversion whose target marks every op
//! dynamically legal iff its (already-inferred) layout info has no
//! changes, plus [`IE::ReorderOp`] legal; the single pattern is the
//! interface-rooted `LayerRewriter`, which inserts Reorders around each
//! op whose required layouts differ from the current ones.
//!
//! The reorder insertion lives in `dialect/IE/utils/
//! adjust_layouts_utils.cpp:24-62` (insertReorderForInput /
//! insertReorderForOutput / changeDimsOrder), and the per-op layout
//! requirements come from the model table in
//! [`crate::vpux::dialect::layout_info`] (the 37XX/40XX external models).
//!
//! Pinned position: buildAdjustLayoutPipeline member 8
//! (IE/transforms/pipelines.cpp:222), after propagate-transpose,
//! uniquify-branches, the canonicalizer, swap-transpose-concat and
//! transpose-to-permute-cast.

use crate::vpux::dialect::ie;
use crate::vpux::dialect::layout_info::{
    ie_op_layout_model, infer_layout_info, LayerLayoutInfo, SPECIALIZED_MODELS_NOT_TRANSLATED,
};
use crate::vpux::ir::types::NdType;
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::conversion::{
    ConversionDriver, ConversionPattern, ConversionTarget, TypeConverter,
};
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

// ---------------------------------------------------------------------------
// adjust_layouts_utils.cpp:24-62
// ---------------------------------------------------------------------------

/// adjust_layouts_utils.cpp:24-37 `insertReorderForInput` — a Reorder to
/// `dst_order` immediately before `op`, the operand redirected to it.
fn insert_reorder_for_input(
    ctx: &mut IrContext,
    op: OpId,
    input_index: usize,
    dst_order: crate::vpux::ir::types::DimsOrder,
) -> Result<(), String> {
    let input = ctx.op(op).operands[input_index];
    if std::env::var("ZEOLITE_DSIE_AL_AUDIT").is_ok() {
        let cur = ctx.value(input).ty.order;
        let prod = ctx
            .defining_op(input)
            .map(|p| ctx.op(p).name.to_string())
            .unwrap_or_else(|| "arg".into());
        eprintln!(
            "AL_AUDIT: reorder_in {input_index} for {} <- {prod} {cur} -> {dst_order}",
            ctx.op(op).name
        );
    } // takeOpLoc(op, "reorder_in_{0}", operandNumber)
    let loc = ie::take_op_loc(ctx, op, &format!("reorder_in_{input_index}"));
    let reorder = ie::create_reorder(ctx, InsertPos::Before(op), &loc, input, dst_order);
    let out = ctx.op(reorder).results[0];
    ie::set_operand(ctx, op, input_index, out);
    Ok(())
}

/// adjust_layouts_utils.cpp:39-54 `insertReorderForOutput` — the output
/// type was ALREADY changed to the supported order by changeDimsOrder;
/// a Reorder back to the ORIGINAL order is inserted after the op for the
/// pre-existing users (replaceAllUsesExcept the reorder itself).
fn insert_reorder_for_output(
    ctx: &mut IrContext,
    op: OpId,
    output: ValueId,
    dst_order: crate::vpux::ir::types::DimsOrder,
) -> Result<(), String> {
    if std::env::var("ZEOLITE_DSIE_AL_AUDIT").is_ok() {
        eprintln!(
            "AL_AUDIT: reorder_out for {} {dst_order} shape={:?} elem={:?} hw_eligible",
            ctx.op(op).name,
            ctx.value(output).ty.shape.raw(),
            ctx.value(output).ty.elem_type
        );
    }
    let loc = ie::take_op_loc(ctx, op, "reorder_out");
    let reorder = ie::create_reorder(ctx, InsertPos::After(op), &loc, output, dst_order);
    let out = ctx.op(reorder).results[0];
    ie::replace_all_uses_except(ctx, output, out, reorder);
    Ok(())
}

// ---------------------------------------------------------------------------
// adjust_layouts.cpp:32-84 LayerRewriter
// ---------------------------------------------------------------------------

struct LayerRewriter;

impl ConversionPattern for LayerRewriter {
    fn name(&self) -> &'static str {
        "LayerRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_layouts.cpp:32-84"
    }
    // OpInterfaceRewritePattern<IE::LayoutInfoOpInterface> — the root is
    // the interface, i.e. any op; the model-table lookup IS the
    // interface check.
    fn root_op(&self) -> Option<OpName> {
        None
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut ConversionDriver) -> Result<bool, String> {
        let name = rw.ctx.op(op).name.clone();
        // loud gap FIRST: these ops HAVE a reference model we did not
        // translate — treating them as interface-less silently would be a
        // stand-in
        if SPECIALIZED_MODELS_NOT_TRANSLATED.contains(&name.to_string().as_str()) {
            return Err(format!(
                "the layout model of '{name}' is a recorded gap (see \
                 dialect/layout_info.rs SPECIALIZED_MODELS_NOT_TRANSLATED)"
            ));
        }
        let Some(model) = ie_op_layout_model(&name) else {
            // no LayoutInfoOpInterface — the pattern does not match
            return Ok(false);
        };
        // adjust_layouts.cpp:49-50
        let mut order_info = LayerLayoutInfo::of(rw.ctx, op);
        infer_layout_info(rw.ctx, op, &model, &mut order_info)
            .map_err(|e| format!("{e} — at {:?} ({})", rw.ctx.op(op).loc, rw.ctx.op(op).name))?;

        // :54-65 — the inputs
        let operand_count = rw.ctx.op(op).operands.len();
        for i in 0..operand_count {
            let input = rw.ctx.op(op).operands[i];
            let cur_order = rw.ctx.value(input).ty.order;
            let supported_order = order_info.get_input(i);
            if cur_order != supported_order {
                insert_reorder_for_input(rw.ctx, op, i, supported_order)?;
            }
        }
        // :67-79 — the outputs
        let results: Vec<ValueId> = rw.ctx.op(op).results.clone();
        for (i, output) in results.iter().enumerate() {
            let cur_order = rw.ctx.value(*output).ty.order;
            let supported_order = order_info.get_output(i);
            if cur_order != supported_order {
                // :76-77 — change the type FIRST, then the Reorder back to
                // curOrder for the existing users
                ie::change_dims_order(rw.ctx, *output, supported_order);
                insert_reorder_for_output(rw.ctx, op, *output, cur_order)?;
            }
        }
        // the op itself is modified in place (startOpModification /
        // finalizeOpModification) — never replaced
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// adjust_layouts.cpp:90-136 AdjustLayoutsPass
// ---------------------------------------------------------------------------

pub struct AdjustLayoutsPass;

impl Pass for AdjustLayoutsPass {
    fn name(&self) -> &'static str {
        "IE.adjust-layouts"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/adjust_layouts.cpp:90-136"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // adjust_layouts.cpp:103-127 — the ConversionTarget
            let mut target = ConversionTarget::new();
            target.unknown_dynamically_legal = Some(Box::new(|ctx, op, _conv| {
                // :106-111 — PadOp with a dynamic output stays legal
                // (SEPadOpModel's kDynamic pad arithmetic is invalid)
                if ctx.op(op).name == OpName::new("IE", "Pad") {
                    let results = ctx.op(op).results.clone();
                    if results.iter().any(|&r| ctx.value(r).ty.shape.is_dynamic()) {
                        return true;
                    }
                }
                // :113-123 — interface ops are legal iff inferring the
                // layouts yields no changes
                let name = ctx.op(op).name.clone();
                match ie_op_layout_model(&name) {
                    Some(model) => {
                        let mut info = LayerLayoutInfo::of(ctx, op);
                        match infer_layout_info(ctx, op, &model, &mut info) {
                            Ok(()) => !info.has_changes(),
                            // an untranslatable model is NOT legal — the
                            // pattern then fails loudly naming the op
                            Err(_) => false,
                        }
                    }
                    // :125 — no interface: legal
                    None => true,
                }
            }));
            target.add_legal_op(ie::REORDER());

            // :129-133 — applyPartialConversion with the single pattern
            let mut driver = ConversionDriver::new(
                module,
                vec![TypeConverter::new(0, Box::new(|ty: &NdType| ty.clone()))],
            );
            driver
                .apply_partial_conversion(body, &target, vec![Box::new(LayerRewriter)])
                .map_err(|e| PassError {
                    pass: "IE.adjust-layouts",
                    message: e,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder};

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    /// A function block argument (the mlir form a real producer takes —
    /// the fake zero-operand Adds of the first draft hit the reference's
    /// own getInput range check, which is correct behavior).
    fn block_arg(ctx: &mut IrContext, body: crate::vpux::ir::BlockId, ty: NdType) -> ValueId {
        ctx.add_block_arg(body, ty)
    }

    /// The adjust-layouts.mlir @AdjustLayouts shape: an NCE-eligible
    /// (f16, 4D, batch-1, same-shape) Add in NCHW becomes NHWC with
    /// reorder_in on both inputs and reorder_out for the user.
    #[test]
    fn nce_add_gets_nhwc_reorders() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let av = block_arg(&mut ctx, body, f16(vec![1, 16, 4, 4], DimsOrder::NCHW));
        let add = {
            let mut b = OpBuilder::new(&mut ctx);
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, av],
                vec![f16(vec![1, 16, 4, 4], DimsOrder::NCHW)],
                body,
            );
            b.ctx().op_mut(add).loc = Some("add0".into());
            let sv = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
            add
        };
        AdjustLayoutsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.Reorder", // reorder_in_0 NCHW->NHWC
                "IE.Reorder", // reorder_in_1 NCHW->NHWC
                "IE.Add",     // the NCE add, now NHWC-typed
                "IE.Reorder", // reorder_out NHWC->NCHW
                "func.return",
            ]
        );
        // the add's result type carries the NHWC order; the reorder_out
        // restores NCHW for the return
        let new_add = ops[2];
        assert_eq!(
            ctx.value(ctx.op(new_add).results[0]).ty.order,
            DimsOrder::NHWC
        );
        assert_eq!(ctx.op(new_add).loc.as_deref(), Some("add0"));
        let reorder_out = ops[3];
        assert_eq!(
            ctx.value(ctx.op(reorder_out).results[0]).ty.order,
            DimsOrder::NCHW
        );
        assert_eq!(ctx.op(reorder_out).loc.as_deref(), Some("add0.reorder_out"));
        let _ = add;
    }

    /// A broadcast Add (bias form) is NOT NCE-eligible → SW same-any →
    /// the current orders are accepted, no reorders.
    #[test]
    fn broadcast_add_stays_sw_same_any() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let av = block_arg(&mut ctx, body, f16(vec![1, 16, 4, 4], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let c = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 16, 1, 1], DimsOrder::NCHW)],
                body,
            );
            let cv = b.ctx().op(c).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![av, cv],
                vec![f16(vec![1, 16, 4, 4], DimsOrder::NCHW)],
                body,
            );
            let sv = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        AdjustLayoutsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before, "SW add: no reorders");
    }

    /// An NCHW conv (mnist's form: 5x5/stride-1/pad-2, f16) is
    /// NCE-supported → NHWC input, OYXI filter, NHWC output + the
    /// three reorders.
    #[test]
    fn conv_gets_hw_orders() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let iv = block_arg(&mut ctx, body, f16(vec![1, 1, 28, 28], DimsOrder::NCHW));
            let mut b = OpBuilder::new(&mut ctx);
            let w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![8, 1, 5, 5], DimsOrder::from_num_dims(4))],
                body,
            );
            let wv = b.ctx().op(w).results[0];
            let conv = b.create(
                OpName::new("IE", "Convolution"),
                vec![iv, wv],
                vec![f16(vec![1, 8, 26, 26], DimsOrder::NCHW)],
                body,
            );
            for (k, v) in [
                ("strides", Attribute::IntArray(vec![1, 1])),
                ("pads_begin", Attribute::IntArray(vec![2, 2])),
                ("pads_end", Attribute::IntArray(vec![2, 2])),
                ("dilations", Attribute::IntArray(vec![1, 1])),
            ] {
                b.ctx().set_attr(conv, k, v);
            }
            let cv = b.ctx().op(conv).results[0];
            b.create(OpName::new("func", "return"), vec![cv], vec![], body);
        }
        AdjustLayoutsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "const.Declare",  // filter
                "IE.Reorder",     // reorder_in_0 NCHW->NHWC (activation)
                "IE.Reorder",     // reorder_in_1 OIYX->OYXI (filter)
                "IE.Convolution", // NHWC/OYXI/NHWC
                "IE.Reorder",     // reorder_out NHWC->NCHW
                "func.return",
            ]
        );
        let conv = ops[3];
        assert_eq!(ctx.value(ctx.op(conv).results[0]).ty.order, DimsOrder::NHWC);
        // the activation reorder keeps the logical shape, changes the order
        assert_eq!(
            ctx.value(ctx.op(ops[1]).results[0]).ty.shape.raw(),
            &[1, 1, 28, 28]
        );
        assert_eq!(
            ctx.value(ctx.op(ops[1]).results[0]).ty.order,
            DimsOrder::NHWC
        );
        // the filter reorder: OIYX -> OYXI
        assert_eq!(
            ctx.value(ctx.op(ops[2]).results[0]).ty.order,
            DimsOrder::OYXI
        );
    }

    /// The non-interface majority (Reshape/Transpose/const.Declare) is
    /// legal and untouched.
    #[test]
    fn non_interface_ops_are_untouched() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let c = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![1, 16, 4, 4], DimsOrder::NCHW)],
                body,
            );
            let cv = b.ctx().op(c).results[0];
            let r = b.create(
                OpName::new("IE", "Reshape"),
                vec![cv],
                vec![f16(vec![1, 256], DimsOrder::from_num_dims(2))],
                body,
            );
            b.ctx()
                .set_attr(r, "shape", Attribute::IntArray(vec![1, 256]));
            let rv = b.ctx().op(r).results[0];
            b.create(OpName::new("func", "return"), vec![rv], vec![], body);
        }
        let before = ctx.walk_block(body).len();
        AdjustLayoutsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert_eq!(ctx.walk_block(body).len(), before);
    }
}
