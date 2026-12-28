//! IE.UseUserPrecision — dialect/IE/transforms/passes/use_user_precision
//! .cpp:34-90, 1:1.
//!
//! safeRunOnModule (:44-90): the func signature is re-typed onto the
//! net.NetworkInfo USER types (the OV model's declared input/output
//! precisions — for a vcl compile of an f32-input network, f32), with
//! IE.Convert boundary ops inserted by `convertFunc`
//! (utils/rewriter.cpp:321-405):
//!
//! - arguments: the arg is re-typed to the user type; every user is
//!   rewired onto an IE.Convert(arg -> ORIG elem type) inserted before
//!   the arg's first user (loc = appendLoc(argLoc, "converted_to_{}"));
//! - results: before every func.return, an IE.Convert(operand ->
//!   USER elem type) is inserted and the return operand replaced (loc
//!   = the output DataInfo's location — UnknownLoc when the net info
//!   is absent).
//!
//! THE MNIST-12 FORM (stage28-mnist2): the network
//! input is f32 (DataInfo "Input3" : tensor<1x1x28x28xf32>) while
//! ConvertPrecisionToFP has re-typed the body to f16 — this pass
//! restores the f32 ARG and materializes the head IE.Convert(f32->f16)
//! (bufferize's ConvertDMA — the input chain's first owner) and the
//! tail IE.Convert(f16->f32) (the SHAVE builtin_Convert sink). On the
//! f16-input corpus (zattn-*) and zdec2 (si32/f16) the user types equal
//! the post-ConvertPrecisionToFP types and the pass is a dump-proven
//! no-op.
//!
//! The user types ride the func op as `net_user_input_elems` /
//! `net_user_output_elems` attrs (to_substrate stamps them — the
//! substrate has no net dialect op; use_user_precision.cpp:51-53 reads
//! netInfo.getInputsDataInfo()/getOutputsDataInfo()).

use crate::vpux::ir::{
    types::{ElemType, NdType},
    IrContext, OpId, OpName, ValueId,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "IE.UseUserPrecision";

pub struct UseUserPrecisionPass;

/// The substrate ElemType spelling of the frontend's data-str names
/// (elem_spelling, ir_ext.rs — the spellings to_substrate stamps).
fn elem_of_spelling(s: &str) -> Result<ElemType, PassError> {
    Ok(match s {
        "f16" => ElemType::F16,
        "f32" => ElemType::F32,
        "bf16" => ElemType::BF16,
        "f64" => ElemType::F64,
        "i1" => ElemType::I1,
        "i4" => ElemType::I4,
        "i8" => ElemType::I8,
        "i16" => ElemType::I16,
        "i32" => ElemType::I32,
        "i64" => ElemType::I64,
        "ui8" => ElemType::U8,
        "ui16" => ElemType::U16,
        "ui32" => ElemType::U32,
        "ui64" => ElemType::U64,
        other => {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "the network user type '{other}' is outside the substrate's element \
                     universe (use_user_precision.cpp:59-61 changeElemType)"
                ),
            })
        }
    })
}

fn user_elems(ctx: &IrContext, func: OpId, key: &str) -> Vec<ElemType> {
    ctx.get_attr(func, key)
        .and_then(|a| match a {
            crate::vpux::ir::Attribute::StrArray(v) => Some(v.clone()),
            _ => None,
        })
        .unwrap_or_default()
        .iter()
        .filter_map(|s| elem_of_spelling(s).ok())
        .collect()
}

/// The net.DataInfo output LOCS (to_substrate's `net_output_locs` —
/// IE.cpp:6402-6422: createLayerLocation over the RESULT node's
/// friendly name). Empty when the net info is absent (the reference's
/// test arm, utils/rewriter.cpp:377-381).
fn output_locs(ctx: &IrContext, func: OpId) -> Vec<String> {
    ctx.get_attr(func, "net_output_locs")
        .and_then(|a| match a {
            crate::vpux::ir::Attribute::StrArray(v) => Some(v.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

/// The net.DataInfo INPUT LOCS (to_substrate's `net_input_locs` —
/// utils/locations.cpp:44-62 getValueLocation over a BlockArgument: the
/// parameter's friendly-name loc). Empty when the net info is absent (the
/// reference's developer-build arm, which synthesizes `generated_input_N`).
fn input_locs(ctx: &IrContext, func: OpId) -> Vec<String> {
    ctx.get_attr(func, "net_input_locs")
        .and_then(|a| match a {
            crate::vpux::ir::Attribute::StrArray(v) => Some(v.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

impl Pass for UseUserPrecisionPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/use_user_precision.cpp:34-90 + utils/rewriter.cpp:321-405 (convertFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| {
                let n = &module.op(o).name;
                n.dialect == "func" && n.op == "func"
            })
            .collect();
        for func in funcs {
            // the external-func decline (:330-334) — the corpus @VPU.SW
            // module funcs have empty bodies and no user-type attrs, so
            // the walk below is a no-op on them
            let block = module.op(func).regions.first().copied();
            let Some(region) = block else {
                continue;
            };
            let body = module.region(region).blocks[0];
            let input_elems = user_elems(module, func, "net_user_input_elems");
            let output_elems = user_elems(module, func, "net_user_output_elems");
            if input_elems.is_empty() && output_elems.is_empty() {
                continue;
            }
            // updateFunctionSignature + the argument loop (:341-367):
            // re-type each arg onto the user elem, rewire the users onto
            // an IE.Convert back to the ORIGINAL elem (the body stays in
            // the ConvertPrecisionToFP form)
            let args: Vec<ValueId> = module.block(body).args.clone();
            let in_locs = input_locs(module, func);
            for (ind, &arg) in args.iter().enumerate() {
                let Some(&user_elem) = input_elems.get(ind) else {
                    continue;
                };
                let orig_ty = module.value(arg).ty.clone();
                if orig_ty.elem_type == user_elem {
                    continue; // "Nothing to change" (:350-352)
                }
                let new_ty = NdType::new(
                    orig_ty.shape.clone(),
                    orig_ty.order,
                    user_elem,
                    orig_ty.mem_kind,
                );
                module.values[arg.0 as usize].ty = new_ty;
                // getFirstUser (:357-361): no users -> done
                let first_user = module.value(arg).uses.last().map(|u| u.op);
                let Some(first_user) = first_user else {
                    continue;
                };
                // cvtOpBuilder (:67-72 over utils/rewriter.cpp:362-366):
                // IE.ConvertOp result ORIG type, dstElemType = the orig
                // elem; loc = appendLoc(getValueLocation(arg) — the
                // net.DataInfo input's loc, utils/locations.cpp:44-62 —
                // "converted_to_{}"). The bare fallback matches the
                // reference's developer-build arm only
                // (utils/locations.cpp:53-56 generated_input_N).
                let base_loc = in_locs.get(ind).cloned().unwrap_or_default();
                let cvt_loc = crate::vpux::dialect::ie::append_loc_str(
                    &base_loc,
                    &format!("converted_to_{}", orig_ty.elem_type.name()),
                );
                let cvt = crate::vpux::ir::create_op_at(
                    module,
                    OpName::new("IE", "Convert"),
                    vec![arg],
                    vec![orig_ty.clone()],
                    Some(cvt_loc),
                    crate::vpux::ir::InsertPos::Before(first_user),
                );
                module.set_attr(
                    cvt,
                    "dst_elem_type",
                    crate::vpux::ir::Attribute::Str(orig_ty.elem_type.name().to_string()),
                );
                let cvt_res = module.op(cvt).results[0];
                // replaceAllUsesExcept(cvtOp) (:366-367)
                let uses: Vec<(OpId, usize)> = module
                    .value(arg)
                    .uses
                    .iter()
                    .map(|u| (u.op, u.operand))
                    .collect();
                for (user, slot) in uses {
                    if user == cvt {
                        continue;
                    }
                    module.op_mut(user).operands[slot] = cvt_res;
                    module.values[cvt_res.0 as usize]
                        .uses
                        .push(crate::vpux::ir::Use {
                            op: user,
                            operand: slot,
                        });
                }
                module.values[arg.0 as usize].uses.clear();
            }
            // the result loop (:370-403): before every return, an
            // IE.Convert onto the user elem — the loc is the output
            // DataInfo's location (utils/rewriter.cpp:411-416
            // `cvtLoc = outputsInfo[p.index()]->getLoc()`), with the
            // appendLoc(valueLoc, "out_{i}") fallback when the net
            // info is absent (the test arm)
            let out_locs = output_locs(module, func);
            let rets: Vec<OpId> = module
                .block(body)
                .ops
                .iter()
                .copied()
                .filter(|&o| module.op(o).name == OpName::new("func", "return"))
                .collect();
            for ret in rets {
                let operands = module.op(ret).operands.clone();
                for (ind, &val) in operands.iter().enumerate() {
                    let Some(&user_elem) = output_elems.get(ind) else {
                        continue;
                    };
                    let orig_ty = module.value(val).ty.clone();
                    if orig_ty.elem_type == user_elem {
                        continue; // "Nothing to change"
                    }
                    let new_ty = NdType {
                        bounds: None,
                        order_explicit: false,
                        shape: orig_ty.shape.clone(),
                        order: orig_ty.order,
                        elem_type: user_elem,
                        mem_kind: orig_ty.mem_kind,
                        strides: None,
                        quant: None,
                    };
                    // utils/rewriter.cpp:411-416 — outputsInfo[i]'s loc,
                    // else appendLoc(getValueLocation(val), "out_{i}")
                    let cvt_loc = match out_locs.get(ind) {
                        Some(name) => Some(name.clone()),
                        None => {
                            // appendLoc(getValueLocation(val), "out_{i}")
                            // — the empty-base form drops the dot
                            // (append_loc_str's convention)
                            let base = module
                                .defining_op(val)
                                .and_then(|p| module.op(p).loc.clone())
                                .unwrap_or_default();
                            Some(crate::vpux::dialect::ie::append_loc_str(
                                &base,
                                &format!("out_{ind}"),
                            ))
                        }
                    };
                    let cvt = crate::vpux::ir::create_op_at(
                        module,
                        OpName::new("IE", "Convert"),
                        vec![val],
                        vec![new_ty],
                        cvt_loc,
                        crate::vpux::ir::InsertPos::Before(ret),
                    );
                    module.set_attr(
                        cvt,
                        "dst_elem_type",
                        crate::vpux::ir::Attribute::Str(user_elem.name().to_string()),
                    );
                    let cvt_res = module.op(cvt).results[0];
                    // retOp.setOperand(ind, cvtOp)
                    module.values[val.0 as usize]
                        .uses
                        .retain(|u| !(u.op == ret && u.operand == ind));
                    module.op_mut(ret).operands[ind] = cvt_res;
                    module.values[cvt_res.0 as usize]
                        .uses
                        .push(crate::vpux::ir::Use {
                            op: ret,
                            operand: ind,
                        });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, Shape};
    use crate::vpux::ir::MemoryKind;

    fn ctx_with_convert() -> IrContext {
        // one func: arg f16 -> IE.PermuteCast -> return; the user type
        // is f32 — the pass must re-type the arg and insert the pair
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
        let (func, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        let blk = ctx.region(ctx.op(func).regions[0]).blocks[0];
        let ty = NdType::new(
            Shape::new(vec![1, 2]),
            DimsOrder::from_num_dims(2),
            ElemType::F16,
            MemoryKind::DDR,
        );
        let arg = ctx.add_block_arg(body, ty.clone());
        let pc = crate::vpux::ir::OpBuilder::new(&mut ctx);
        let _ = pc;
        let view = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("IE", "PermuteCast"),
            vec![arg],
            vec![ty],
            Some("v".into()),
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        let vr = ctx.op(view).results[0];
        let ret = crate::vpux::ir::create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![vr],
            vec![],
            None,
            crate::vpux::ir::InsertPos::BlockEnd(blk),
        );
        ctx.set_attr(
            func,
            "net_user_input_elems",
            crate::vpux::ir::Attribute::StrArray(vec!["f32".into()]),
        );
        ctx.set_attr(
            func,
            "net_user_output_elems",
            crate::vpux::ir::Attribute::StrArray(vec!["f32".into()]),
        );
        let _ = ret;
        ctx
    }

    #[test]
    fn restore_convert_carries_the_input_datainfo_loc() {
        // utils/rewriter.cpp:362-366 + use_user_precision.cpp:70-71: the
        // argument restore convert's loc = appendLoc(getValueLocation(arg)
        // — the net.DataInfo INPUT's loc, utils/locations.cpp:44-62 —
        // "converted_to_f16"). The LFM round-23 root: the bare suffix
        // (no base) mis-named every restore product downstream (the
        // `converted_to_i32.input-0-CMX` exec locs at the async band).
        let mut ctx = ctx_with_convert();
        let func = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "func"))
            .unwrap();
        ctx.set_attr(
            func,
            "net_input_locs",
            crate::vpux::ir::Attribute::StrArray(vec!["input_ids".into()]),
        );
        UseUserPrecisionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let body = ctx.region(ctx.op(func).regions[0]).blocks[0];
        let view = ctx
            .block(body)
            .ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("IE", "PermuteCast"))
            .copied()
            .unwrap();
        let cvt = ctx.defining_op(ctx.op(view).operands[0]).unwrap();
        assert_eq!(
            ctx.op(cvt).loc.as_deref(),
            Some("input_ids.converted_to_f16")
        );
    }

    #[test]
    fn restores_the_user_boundary_types() {
        let mut ctx = ctx_with_convert();
        UseUserPrecisionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let func = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "func"))
            .unwrap();
        let body = ctx.region(ctx.op(func).regions[0]).blocks[0];
        let arg = ctx.block(body).args[0];
        assert_eq!(ctx.value(arg).ty.elem_type, ElemType::F32);
        // the view reads the IE.Convert f32->f16
        let view = ctx
            .block(body)
            .ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("IE", "PermuteCast"))
            .copied()
            .unwrap();
        let cvt = ctx.defining_op(ctx.op(view).operands[0]).unwrap();
        assert_eq!(ctx.op(cvt).name, OpName::new("IE", "Convert"));
        assert_eq!(
            ctx.value(ctx.op(cvt).results[0]).ty.elem_type,
            ElemType::F16
        );
        // the return reads the IE.Convert f16->f32
        let ret = ctx
            .block(body)
            .ops
            .iter()
            .find(|&&o| ctx.op(o).name == OpName::new("func", "return"))
            .copied()
            .unwrap();
        let sink = ctx.defining_op(ctx.op(ret).operands[0]).unwrap();
        assert_eq!(ctx.op(sink).name, OpName::new("IE", "Convert"));
        assert_eq!(
            ctx.value(ctx.op(sink).results[0]).ty.elem_type,
            ElemType::F32
        );
    }

    #[test]
    fn noop_when_types_match() {
        let mut ctx = ctx_with_convert();
        let func = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("func", "func"))
            .unwrap();
        ctx.set_attr(
            func,
            "net_user_input_elems",
            crate::vpux::ir::Attribute::StrArray(vec!["f16".into()]),
        );
        ctx.set_attr(
            func,
            "net_user_output_elems",
            crate::vpux::ir::Attribute::StrArray(vec!["f16".into()]),
        );
        let before = format!(
            "{:?}",
            ctx.block(ctx.region(ctx.op(func).regions[0]).blocks[0]).ops
        );
        UseUserPrecisionPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let after = format!(
            "{:?}",
            ctx.block(ctx.region(ctx.op(func).regions[0]).blocks[0]).ops
        );
        assert_eq!(before, after);
    }
}
