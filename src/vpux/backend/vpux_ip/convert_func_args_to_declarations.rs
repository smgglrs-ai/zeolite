//! VPUIP.ConvertFuncArgsToDeclarations — dialect/VPUIP/transforms/
//! passes/convert_func_args_to_declarations.cpp (270 l), 1:1.
//!
//! THE PASS (`safeRunOnModule` :83-259): the bufferized net function's
//! BLOCK ARGUMENTS become `VPURT.DeclareBuffer` declarations —
//! `<NetworkInput>[i] <0>` for the first `numInputs` args and
//! `<NetworkOutput>[i] <0>` for the rest (the result args
//! AddBuffersForNetResults appended), each created at the function
//! top (`argBuilder.setInsertionPoint(&firstOp)` per arg — the stack
//! lands arg0..argN in order before the original first op) with the
//! ARGUMENT'S OWN TYPE and byte offset 0. Every use except the
//! `func.return` is replaced (the return keeps aliasing the argument —
//! the bufferized contract the ELF symbol table's io.NetworkInput.N /
//! io.NetworkOutput.N numbering reads).
//!
//! The CallOp half (:152-259 — `getDeclaration`, the per-callee
//! view-chain cloning for called functions) roots on `func.call`
//! sites: this substrate's networks are single-func (the @VPU.SW
//! builtins are external declarations — the LinearizeCallOps /
//! DispatchedInliner no-op proofs' own census), so the walk is a LOUD
//! error rather than a silent skip (the AddBuffersForNetResults
//! precedent, its :67-70).
//!
//! `config::hasCompileMethodDebatch(module)` (:123-137) is FALSE on
//! the default compile (the debatch compile method is opt-in) — the
//! FunctionInput resection arm is off; recorded.
//!
//! MILE-43: loud-skipped gap BT53 — the sibling of the view→
//! declaration world (BT54): the input/output args must be
//! declarations before the view chains can root at them.

use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.ConvertFuncArgsToDeclarations";

pub struct ConvertFuncArgsToDeclarationsPass;

impl Pass for ConvertFuncArgsToDeclarationsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/convert_func_args_to_declarations.cpp:83-259"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // :84-88 — the module must carry the net info (this substrate:
        // the net func is the func.func with the net_user_input_elems
        // attr — the importer's net.NetworkInfo model)
        let net_func: Option<OpId> = module
            .get_ops_by_name(module.module_block(), "func", "func")
            .into_iter()
            .find(|&f| module.get_attr(f, "net_user_input_elems").is_some());
        let net_func = net_func.ok_or_else(|| PassError {
            pass: PASS,
            message: "no func carries the net info (net_user_input_elems) — getMainFunc found \
                      nothing"
                .into(),
        })?;

        // :152-259 — the CallOp walk: no call sites exist on this
        // substrate's networks (loud, never silent)
        for o in module.walk_block(module.module_block()) {
            let n = &module.op(o).name;
            if (n.dialect == "func" && n.op == "call")
                || (n.dialect == "Core" && n.op == "NestedCall")
            {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "call op '{}' found — the callee declaration-chain cloning (:155-259) \
                         is not translated (no call sites on this substrate's networks)",
                        n
                    ),
                });
            }
        }

        // :149-151 — replaceArgs(netFunc, buildNewDecl)
        let region = module.op(net_func).regions[0];
        let func_block = module.region(region).blocks[0];
        replace_args(module, func_block)?;
        Ok(())
    }
}

/// `replaceArgs` :100-147 with `buildNewDecl` :90-94 — the net func's
/// input args → `<NetworkInput>[i]`, the output args →
/// `<NetworkOutput>[i]`, offset 0, the argument's type, uses replaced
/// except the return.
fn replace_args(
    ctx: &mut IrContext,
    func_block: crate::vpux::ir::BlockId,
) -> Result<(), PassError> {
    let args = ctx.block(func_block).args.clone();
    if args.is_empty() {
        return Ok(());
    }
    // :102-103 — "the method is run only for functions with body" +
    // numArguments >= numResults (bufferized)
    let body_ops = ctx.block(func_block).ops.clone();
    let first_op = *body_ops.first().ok_or_else(|| PassError {
        pass: PASS,
        message: "the net function body is empty — replaceArgs needs the first op".into(),
    })?;
    let return_op: Option<OpId> = body_ops
        .iter()
        .copied()
        .find(|&o| ctx.op(o).name.dialect == "func" && ctx.op(o).name.op == "return");
    let num_results = return_op.map(|r| ctx.op(r).operands.len()).unwrap_or(0);
    if args.len() < num_results {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "Function is not bufferized: {} arguments < {} results",
                args.len(),
                num_results
            ),
        });
    }
    let num_inputs = args.len() - num_results;

    // :113-143 replaceUse — the input args first, then the outputs
    let mut arg_index = 0usize;
    for (section, range) in [
        ("NetworkInput", 0..num_inputs),
        ("NetworkOutput", num_inputs..args.len()),
    ] {
        for i in range {
            let val = args[i];
            // :117-119 — args without uses are skipped (no declaration
            // is created for them)
            if ctx.value(val).uses.is_empty() {
                continue;
            }
            // buildNewDecl :90-94 — DeclareBuffer(val.getType(),
            // section, sectionIndex=[p.index()], 0) at the first op.
            // p.index() is the index WITHIN the slice (:145-146 —
            // take_front(numInputs) / drop_front(numInputs) are
            // indexed ranges, so the output indices restart at 0)
            let ty = ctx.value_type(val).clone();
            let decl_index = if section == "NetworkInput" {
                i
            } else {
                i - num_inputs
            };
            let new = crate::vpux::ir::create_op_at(
                ctx,
                crate::vpux::ir::OpName::new("VPURT", "DeclareBuffer"),
                vec![],
                vec![ty],
                None, // block args carry no loc on this substrate
                InsertPos::Before(first_op),
            );
            ctx.set_attr(new, "section", Attribute::Str(section.to_string()));
            ctx.set_attr(
                new,
                "section_index",
                Attribute::IntArray(vec![decl_index as i64]),
            );
            ctx.set_attr(
                new,
                "byte_offset",
                Attribute::Int {
                    value: 0,
                    width: 64,
                },
            );
            let new_arg = ctx.op(new).results[0];
            // :140 — replaceAllUsesExcept(newArg, {returnOp}): the
            // return op's uses of the arg stay on the arg. Substrate
            // form: RAUW, then restore the return operand slots (the
            // arg's only remaining uses — the same set the reference's
            // except-walk leaves).
            let saved: Vec<usize> = match return_op {
                Some(r) => ctx
                    .op(r)
                    .operands
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v == val)
                    .map(|(pos, _)| pos)
                    .collect(),
                None => Vec::new(),
            };
            ctx.replace_all_uses_with(val, new_arg);
            if let Some(r) = return_op {
                for pos in saved {
                    ctx.set_operand(r, pos, val);
                }
            }
            arg_index += 1;
            let _ = arg_index;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, OpBuilder, OpName};

    fn ddr(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// The net func's input/output args become NetworkInput /
    /// NetworkOutput declarations at offset 0; the return keeps
    /// aliasing the output arg; unused args get no declaration.
    #[test]
    fn args_become_declarations() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (f, b) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            ctx.set_attr(
                f,
                "net_user_input_elems",
                Attribute::StrArray(vec!["f16".into(), "f16".into()]),
            );
            (f, b)
        };
        let _ = func;
        let in0 = ctx.add_block_arg(body, ddr(4));
        let in1 = ctx.add_block_arg(body, ddr(4)); // unused
        let out0 = ctx.add_block_arg(body, ddr(4));
        // a DMA reading in0 and writing out0 (the io-copy class)
        let dma = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![in0, out0],
            vec![ddr(4)],
            None,
            InsertPos::BlockEnd(body),
        );
        let dma_res = ctx.op(dma).results[0];
        let ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![dma_res],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );
        let _ = ret;

        let mut pass = ConvertFuncArgsToDeclarationsPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();

        // the Copy's operands now read the NetworkInput/NetworkOutput
        // declarations
        let (src, dst) = {
            let d = ctx.op(dma);
            (d.operands[0], d.operands[1])
        };
        let src_def = ctx.defining_op(src).unwrap();
        let dst_def = ctx.defining_op(dst).unwrap();
        assert_eq!(ctx.op(src_def).name, OpName::new("VPURT", "DeclareBuffer"));
        assert_eq!(
            ctx.get_attr(src_def, "section").and_then(|a| a.as_str()),
            Some("NetworkInput")
        );
        assert_eq!(
            ctx.get_attr(src_def, "section_index")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64][..])
        );
        assert_eq!(
            ctx.get_attr(dst_def, "section").and_then(|a| a.as_str()),
            Some("NetworkOutput")
        );
        assert_eq!(
            ctx.get_attr(dst_def, "section_index")
                .and_then(|a| a.as_int_array()),
            Some(&[0i64][..])
        );
        for d in [src_def, dst_def] {
            assert_eq!(
                ctx.get_attr(d, "byte_offset").and_then(|a| a.as_int()),
                Some(0)
            );
        }
        // the unused input arg got NO declaration; the declarations sit
        // at the function top, input first
        let decls: Vec<OpId> = ctx
            .block(body)
            .ops
            .iter()
            .copied()
            .filter(|&o| ctx.op(o).name.op == "DeclareBuffer")
            .collect();
        assert_eq!(decls, vec![src_def, dst_def]);
        let ops = &ctx.block(body).ops;
        assert_eq!(ops[0], src_def);
        assert_eq!(ops[1], dst_def);
        // the args' only remaining uses: none for in0 (return doesn't
        // use it), in1 stays untouched
        assert!(ctx.value(in0).uses.is_empty());
        assert!(ctx.value(in1).uses.is_empty());
    }

    /// The return op's use of an output arg is NOT replaced (the
    /// bufferized contract).
    #[test]
    fn the_return_keeps_aliasing_the_arg() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            let (f, b) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            ctx.set_attr(
                f,
                "net_user_input_elems",
                Attribute::StrArray(vec!["f16".into()]),
            );
            (f, b)
        };
        let _ = func;
        let in0 = ctx.add_block_arg(body, ddr(4));
        let out0 = ctx.add_block_arg(body, ddr(4));
        let dma = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![in0, out0],
            vec![ddr(4)],
            None,
            InsertPos::BlockEnd(body),
        );
        // return reads the COPY result (the common form) AND the arg
        // directly (the except-arm probe)
        let dma_res = ctx.op(dma).results[0];
        let ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![dma_res, out0],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );
        let _ = ret;
        let mut pass = ConvertFuncArgsToDeclarationsPass;
        pass.run(&mut ctx, &PassContext::default()).unwrap();
        // the return's second operand is STILL the arg
        let ret_op = ctx
            .block(body)
            .ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name.op == "return")
            .unwrap();
        assert_eq!(ctx.op(ret_op).operands[1], out0);
    }
}
