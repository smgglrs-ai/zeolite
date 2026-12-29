//! VPUIP.ConvertAllocationsToDeclarations — dialect/VPUIP/transforms/
//! passes/convert_allocations_to_declarations.cpp (80 l) + the
//! tablegen patterns (convert_allocations_to_declarations.td:44/:53),
//! 1:1.
//!
//! THE PASS (`safeRunOnFunc` :54-77): a full conversion with
//! `VPUIP::StaticAllocOp` illegal — every static allocation becomes a
//! `VPURT.DeclareBuffer`:
//! - the DDR arm (RewriteStaticAllocDDR, .td:44): DeclareBuffer
//!   (section=DDR, byteOffset=the alloc's `offset`);
//! - the CMX_NN arm (RewriteStaticAllocNNCMX, .td:53): DeclareBuffer
//!   (section=CMX_NN, sectionIndex=[the type's mem-space index],
//!   byteOffset=offset).
//!
//! MILE-43: loud-skipped gap BT49 — StaticAllocationDDR's +257
//! VPUIP.StaticAlloc products stayed StaticAllocs in our walk while
//! the reference's became DeclareBuffers before the view→declaration
//! world (the view chains must root at declarations for
//! ConvertViewOpsToDeclarations' `getRoot` THROW check).

use crate::vpux::ir::types::MemoryKind;
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpName};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.ConvertAllocationsToDeclarations";

pub struct ConvertAllocationsToDeclarationsPass;

impl Pass for ConvertAllocationsToDeclarationsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/convert_allocations_to_declarations.cpp:54-77 + convert_allocations_to_declarations.td:44-64"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<crate::vpux::ir::OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let region = module.op(func).regions[0];
            let func_block = module.region(region).blocks[0];
            convert_allocations_to_declarations(module, func_block)?;
        }
        Ok(())
    }
}

/// safeRunOnFunc :54-77 — the two generated patterns over every
/// VPUIP.StaticAlloc in the function (recursively — applyFullConversion
/// walks nested regions; the allocations live in the function body on
/// this walk).
pub fn convert_allocations_to_declarations(
    ctx: &mut IrContext,
    func_block: crate::vpux::ir::BlockId,
) -> Result<(), PassError> {
    let allocs: Vec<crate::vpux::ir::OpId> = ctx
        .walk_block(func_block)
        .into_iter()
        .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "StaticAlloc")
        .collect();
    for alloc in allocs {
        let val = ctx.op(alloc).results[0];
        let ty = ctx.value_type(val).clone();
        // the `offset` IntegerAttr the pattern matches on (.td:29-33)
        let offset = ctx
            .get_attr(alloc, "offset")
            .and_then(|a| a.as_int())
            .ok_or_else(|| PassError {
                pass: PASS,
                message:
                    "StaticAlloc without the 'offset' attr (the .td:29-33 matcher requires it)"
                        .to_string(),
            })?;
        let section = match ty.mem_kind {
            MemoryKind::DDR => "DDR",
            // the CMX arm carries the mem-space index as the section
            // index — this substrate's NdType models the KIND only
            // (no per-cluster index spelling exists anywhere in the
            // walk); StaticAllocationDDR produces DDR-only on every
            // corpus entry, so the arm errors loudly rather than
            // guessing
            other => {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "StaticAlloc in {other:?} — the RewriteStaticAllocNNCMX arm needs the \
                         type's mem-space index, not modeled on this substrate"
                    ),
                })
            }
        };
        // VPURT::DeclareBufferOp::create(rewriter, loc, type, section,
        // offset) — replaceOp, the alloc erased
        let new = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![ty],
            ctx.op(alloc).loc.clone(),
            InsertPos::Before(alloc),
        );
        ctx.set_attr(new, "section", Attribute::Str(section.to_string()));
        ctx.set_attr(
            new,
            "byte_offset",
            Attribute::Int {
                value: offset,
                width: 64,
            },
        );
        let new_val = ctx.op(new).results[0];
        ctx.replace_all_uses_with(val, new_val);
        ctx.erase_op(alloc);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, NdType, Shape};
    use crate::vpux::ir::{create_op_at, InsertPos, OpId};

    fn ddr(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    fn module_with_func() -> (IrContext, crate::vpux::ir::BlockId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = crate::vpux::ir::OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        (ctx, body)
    }

    /// A StaticAlloc becomes a DeclareBuffer at its offset; a CMX
    /// StaticAlloc errors loudly (the unmodeled mem-space-index arm).
    #[test]
    fn static_alloc_becomes_a_declaration() {
        let (mut ctx, body) = module_with_func();
        let alloc: OpId = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "StaticAlloc"),
            vec![],
            vec![ddr(64)],
            Some("a".into()),
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(
            alloc,
            "offset",
            Attribute::Int {
                value: 4096,
                width: 64,
            },
        );
        let alloc_res = ctx.op(alloc).results[0];
        let ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![alloc_res],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );

        convert_allocations_to_declarations(&mut ctx, body).unwrap();

        let def = ctx.defining_op(ctx.op(ret).operands[0]).unwrap();
        assert_eq!(ctx.op(def).name, OpName::new("VPURT", "DeclareBuffer"));
        assert_eq!(
            ctx.get_attr(def, "section").and_then(|a| a.as_str()),
            Some("DDR")
        );
        assert_eq!(
            ctx.get_attr(def, "byte_offset").and_then(|a| a.as_int()),
            Some(4096)
        );
        assert_eq!(ctx.op(def).loc.as_deref(), Some("a"));
        assert!(ctx
            .walk_block(body)
            .into_iter()
            .all(|o| ctx.op(o).name.op != "StaticAlloc"));

        // the CMX arm errors loudly
        let cmx_alloc = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "StaticAlloc"),
            vec![],
            vec![NdType::new(
                Shape(vec![64]),
                DimsOrder::C,
                ElemType::F16,
                MemoryKind::CMX_NN,
            )],
            None,
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(
            cmx_alloc,
            "offset",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        );
        assert!(convert_allocations_to_declarations(&mut ctx, body).is_err());
    }
}
