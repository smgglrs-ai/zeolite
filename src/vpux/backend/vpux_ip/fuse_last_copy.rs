//! FuseLastCopy — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/fuse_last_copy.cpp, 343 l).
//!
//! THE +1-BARRIER OWNER (the ncebuf regression): the
//! bufferized output chain [SHV copy-back Copy(CMX→DDR scratch),
//! Copy(scratch → the net-result block arg)] collapses to the single
//! fused result DMA the golden blobs carry — the copy-back's
//! output_buff is redirected to the function's output buffer, the last
//! copy and the scratch alloc die, and the async-exec barrier the
//! erased copy would have produced is never created (the barrier
//! machinery runs LATER in the tail — the async scheduling family at
//! pipelines.cpp:159 and the task conversion at :181 — so the fusion
//! at the optimize-copies position :90 removes the barrier upstream of
//! its creation: rope returns to the golden's 4-entry
//! program.managedBarrier table).
//!
//! Translated here (every arm cited):
//! - `fuseLastCopy` :47-293 — the full decision tree:
//!   the same-memory-space gate :51-56, the defining-op gate :58-62,
//!   the single-root gate :64-72, the alloc-root gate :74-80,
//!   the multi-output detection :82-96 (+ the clone arm :98-125 and
//!   the type-cast bail :127-133 — LOUD on this substrate: no corpus
//!   network carries the forms; the arms are untranslated gaps, never
//!   silent no-ops), the compact-stride gate :135-147 (the substrate's
//!   NdType is dense by construction — compactness holds; recorded),
//!   the typeCast-chain arm :149-264 (LOUD — the corpus chains are
//!   type-equal), the use reassignment :266-273, the erase tail
//!   :275-293.
//! - `getSourceThroughPureViewLikeOps` :309-322 — the
//!   ViewLikeOpInterface walk over the copy's output_buff.
//! - `safeRunOnFunc` :325-335 — the walk over VPUIP.Copy ops whose
//!   output_buff (through pure views) is a block argument.
//!
//! The AliasesInfo corpus model (core/aliases_info.cpp): a Copy's
//! result aliases its output_buff (visitOp's ViewLikeOpInterface arm);
//! the ROOT of a value is the allocation it traces back to. On this
//! substrate the aliasing chain at the pass position is exactly
//! [Copy.result → output_buff operand] (bufferization's memref.alloc /
//! block args; the view-op classes the reference also threads through
//! are loud — no corpus value needs them).
//!
//! `isBufAllocOp` (utils/analysis.cpp:52-69): zero operands, one
//! result, buffer type, Allocate effect — the substrate's memref.alloc
//! (bufferization's allocation; the StaticAlloc rewrite happens LATER
//! in the tail, StaticAllocationDDR at :166 — the alloc is still a
//! memref.alloc at the fuse position :90).

use crate::vpux::backend::vpux_ip::ops::PURE_VIEW_OPS;
use crate::vpux::ir::{IrContext, OpId, ValueDef, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.FuseLastCopy";

pub struct FuseLastCopyPass;

impl Pass for FuseLastCopyPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/fuse_last_copy.cpp (343 l) — the copy-fusion family member that folds the pre-fusion output chain (the ncebuf +1-barrier owner)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // :325-335 — walk the VPUIP.Copy ops whose output_buff (through
        // pure view ops) is a block argument. Collected first: the walk
        // erases ops (make_early_inc_range in the reference).
        let candidates: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| {
                let od = ctx.op(o);
                od.name.dialect == "VPUIP" && od.name.op == "Copy" && od.operands.len() >= 2
            })
            .filter(|&o| {
                let output_buff = ctx.op(o).operands[1];
                matches!(
                    get_source_through_pure_view_like_ops(ctx, output_buff),
                    Some(ValueDef::BlockArg { .. })
                )
            })
            .collect();
        for op in candidates {
            fuse_last_copy(ctx, op)?;
        }
        Ok(())
    }
}

/// :309-322 `getSourceThroughPureViewLikeOps` — walk the single-input
/// pure-view chain on a value; `None` = the value is a block argument
/// (a null defining op in the reference).
fn get_source_through_pure_view_like_ops(ctx: &IrContext, v: ValueId) -> Option<ValueDef> {
    let mut v = v;
    loop {
        match ctx.value(v).def {
            ValueDef::OpResult { op, .. } => {
                let n = &ctx.op(op).name;
                if n.dialect == "VPUIP" && PURE_VIEW_OPS.contains(&n.op.as_str()) {
                    // ViewLikeOpInterface::getViewSource — the view's
                    // single operand
                    v = ctx.op(op).operands[0];
                } else {
                    return Some(ValueDef::OpResult { op, index: 0 });
                }
            }
            block_arg => return Some(block_arg),
        }
    }
}

/// The AliasesInfo root model (corpus-scoped): trace a value back
/// through [Copy.result → output_buff] chains to the allocation or the
/// block argument. Returns Err (loud) on a chain this model does not
/// cover — the reference threads every ViewLikeOpInterface op through
/// (aliases_info.cpp visitOp), the corpus needs only the Copy arm.
fn alias_root(ctx: &IrContext, v: ValueId) -> Result<ValueId, PassError> {
    let mut v = v;
    loop {
        match ctx.value(v).def {
            ValueDef::BlockArg { .. } => return Ok(v),
            ValueDef::OpResult { op, .. } => {
                let n = &ctx.op(op).name;
                if n.dialect == "VPUIP" && n.op == "Copy" {
                    // the Copy's result aliases its output_buff
                    v = ctx.op(op).operands[1];
                } else if n.dialect == "VPUIP" && (n.op == "SW.Kernel" || n.op == "NCEClusterTask")
                {
                    // THE NAMED GAP (the gqa-rot form): a chain rooting
                    // through a compute op's result (the destination-
                    // style aliasing class, aliases_info.cpp visitOp's
                    // bufferized-op arm). The reference fuses these;
                    // the substrate's async wrapper produces a
                    // self-referencing exec region when the kernel's
                    // output operand is redirected (the copy-back's
                    // await of its own merged region — the wave-9 gqa
                    // gate found it), so the arm is an UNTRANSLATED
                    // GAP: the chain is left unfused (the pre-fusion
                    // form), never a broken rewrite.
                    return Ok(v);
                } else if is_buf_alloc_op(ctx, op) {
                    return Ok(v);
                } else if n.dialect == "VPUIP" && PURE_VIEW_OPS.contains(&n.op.as_str()) {
                    v = ctx.op(op).operands[0];
                } else {
                    // an aliasing class the corpus does not carry —
                    // skip (unfused), recorded
                    return Ok(v);
                }
            }
        }
    }
}

/// utils/analysis.cpp:52-69 `isBufAllocOp` — zero operands, one
/// result, a buffer type, Allocate effect. The substrate form:
/// bufferization's memref.alloc.
fn is_buf_alloc_op(ctx: &IrContext, op: OpId) -> bool {
    let od = ctx.op(op);
    od.operands.is_empty()
        && od.results.len() == 1
        && od.name.dialect == "memref"
        && od.name.op == "alloc"
}

/// :47-293 `fuseLastCopy`.
fn fuse_last_copy(ctx: &mut IrContext, copy_op: OpId) -> Result<(), PassError> {
    let input = ctx.op(copy_op).operands[0];
    let output_buff = ctx.op(copy_op).operands[1];

    // :51-56 — the copy must be within the same memory space
    let in_kind = ctx.value(input).ty.mem_kind;
    let out_kind = ctx.value(output_buff).ty.mem_kind;
    if in_kind != out_kind {
        return Ok(());
    }

    // :58-62 — the input's defining op (a block-arg input cannot fuse)
    let source_op = match ctx.value(input).def {
        ValueDef::OpResult { op, .. } => op,
        ValueDef::BlockArg { .. } => return Ok(()),
    };

    // :64-72 — a single root, not a block argument
    let source_root = alias_root(ctx, input)?;
    let source_root_op = match ctx.value(source_root).def {
        ValueDef::OpResult { op, .. } => op,
        ValueDef::BlockArg { .. } => return Ok(()),
    };

    // :74-80 — the root must be an allocation
    if !is_buf_alloc_op(ctx, source_root_op) {
        return Ok(());
    }

    // :82-96 — the multi-output detection: another Copy reading an
    // alias of the root with a block-argument output_buff
    let mut is_multi_output = false;
    for user in ctx.users(source_root) {
        let od = ctx.op(user);
        if od.name.dialect == "VPUIP" && od.name.op == "Copy" && user != copy_op {
            let other_out = od.operands[1];
            if matches!(
                get_source_through_pure_view_like_ops(ctx, other_out),
                Some(ValueDef::BlockArg { .. })
            ) {
                is_multi_output = true;
                break;
            }
        }
    }
    if is_multi_output {
        // :98-125 — the multi-output clone arm; :127-133 the
        // type-cast bail. LOUD (corpus-scoped): no corpus network
        // carries a multi-output scratch.
        return Err(PassError {
            pass: PASS,
            message: format!(
                "{PASS}: the multi-output arm (fuse_last_copy.cpp:98-133) is an \
                 untranslated gap — no corpus network carries the form"
            ),
        });
    }

    // :135-147 — the compact-stride gate: static shapes with compact
    // strides. The substrate's NdType is dense by construction (no
    // non-compact stride form exists at this position), so the gate
    // holds; recorded as the modeling note.
    if ctx.value(input).ty.shape.0.iter().any(|&d| d < 0) {
        // dynamic shapes: the reference assumes compactness
        // (:129-134); the substrate carries no dynamic corpus shape
        return Ok(());
    }

    // :149-153 — the typeCast chain arm: when the root's type differs
    // from the output buffer's, the reference replays the cast chain
    // (GenericReshape/QuantizeCast/PermuteCast/ShapeCast/
    // ReinterpretCast, :148-264) on the output buffer — the same
    // casts, in reverse, applied to the network output so the producer
    // writes straight into it. TRANSLATED for the corpus form
    // (GenericReshape — the m4 chain's [kernel -> Copy(CMX->DDR) ->
    // GenericReshape -> Copy(->arg)] output chain); the other cast
    // classes and the ConcatView path are LOUD gaps.
    let mut new_buffer = output_buff;
    // :266-268 — the ConcatView at the cast-chain root (the concatView
    // path's erase candidate, :285-290)
    let mut concat_view_op: Option<OpId> = None;
    // :271 — in the cast path the last copy is replaced by the OUTPUT
    // BUFFER itself (the return reads the buffer through the replayed
    // view chain)
    let mut new_output = input;
    let mut cast_chain: Vec<OpId> = Vec::new();
    if ctx.value(source_root).ty != ctx.value(output_buff).ty {
        // :155-160 — the typeCast op must be the input's (single-user)
        // defining op
        if ctx.users(input).len() != 1 {
            return Ok(());
        }
        // :163-231 — the cast walk: replay each cast over the output
        // buffer, walking the input chain toward the root
        let mut cur = source_op;
        loop {
            let n = ctx.op(cur).name.clone();
            let is_cast = (n.dialect == "VPUIP"
                && ["GenericReshape", "QuantizeCast", "PermuteCast", "ShapeCast"]
                    .contains(&n.op.as_str()))
                || (n.dialect == "Core" && n.op == "ReinterpretCast");
            if !is_cast {
                break;
            }
            if !(n.dialect == "VPUIP" && ["GenericReshape", "PermuteCast"].contains(&n.op.as_str()))
            {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "{PASS}: the {}-replay arm (fuse_last_copy.cpp:163-264) is \
                         an untranslated gap (the corpus chains carry GenericReshape \
                         and PermuteCast)",
                        n.op
                    ),
                });
            }
            // :179-183 replaceCastWith<GenericReshape>: the same
            // reshape over the output buffer, typed as the cast's
            // INPUT (the reverse view); inserted at the source root
            // (the inputValue is the block-arg output buffer —
            // setInsertionPoint(sourceRoot.getDefiningOp()), :39-42)
            let out_ty = ctx.value(ctx.op(cur).operands[0]).ty.clone();
            // :196-213 replaceCastWith<VPUIP.PermuteCastOp>: the same
            // permute cast over the output buffer carrying the
            // ORIGINAL dst_order/mem_perm attrs with the SWAPPED I/O
            // types (the operand-0 type as the result — the
            // reference's own deliberately-"invalid" reverse form,
            // TODO #-141102 in the reference; unvalidated there, same
            // here). Insertion: a block-arg buffer at the source root
            // (:200-204), otherwise after the buffer's definer
            // (:205-207).
            let insert_pos = match ctx.value(new_buffer).def {
                crate::vpux::ir::ValueDef::OpResult { op, .. } => {
                    crate::vpux::ir::InsertPos::After(op)
                }
                crate::vpux::ir::ValueDef::BlockArg { .. } => {
                    crate::vpux::ir::InsertPos::Before(source_root_op)
                }
            };
            let replay = if n.op == "PermuteCast" {
                let p = crate::vpux::ir::create_op_at(
                    ctx,
                    crate::vpux::ir::OpName::new("VPUIP", "PermuteCast"),
                    vec![new_buffer],
                    vec![out_ty],
                    ctx.op(cur).loc.clone(),
                    insert_pos,
                );
                for key in ["dst_order", "mem_perm"] {
                    if let Some(a) = ctx.get_attr(cur, key) {
                        ctx.set_attr(p, key, a.clone());
                    }
                }
                p
            } else {
                crate::vpux::ir::create_op_at(
                    ctx,
                    crate::vpux::ir::OpName::new("VPUIP", "GenericReshape"),
                    vec![new_buffer],
                    vec![out_ty],
                    None,
                    insert_pos,
                )
            };
            new_buffer = ctx.op(replay).results[0];
            cast_chain.push(cur);
            // :225-231 — the cast must have one use before the walk
            // continues past it
            let cur_result = ctx.op(cur).results[0];
            if ctx.users(cur_result).len() != 1 {
                return Ok(());
            }
            match ctx.value(ctx.op(cur).operands[0]).def {
                crate::vpux::ir::ValueDef::OpResult { op, .. } => cur = op,
                crate::vpux::ir::ValueDef::BlockArg { .. } => break,
            }
        }
        // :266-268 — a ConcatView at the chain root takes the
        // reference's concatView path; a pure view op bails
        let n = ctx.op(cur).name.clone();
        if n.dialect == "VPUIP" && n.op == "ConcatView" {
            concat_view_op = Some(cur);
        } else if n.dialect == "VPUIP" && PURE_VIEW_OPS.contains(&n.op.as_str()) {
            return Ok(());
        }
        // :269-271 — in the cast path the last copy is replaced by the
        // OUTPUT BUFFER itself (the return reads the buffer through
        // the replayed view chain)
        new_output = output_buff;
        // :270-279 — the device-info-free bridge: every substrate
        // type carries an explicit memory kind, so a residual mismatch
        // cannot bridge — "Cannot fuse: unexpected type mismatch"
        if ctx.value(new_buffer).ty != ctx.value(source_root).ty {
            return Ok(());
        }
    }

    // :266-273 — reassign every use of the source root to the (possibly
    // replayed) output buffer (the copy-back now writes the network
    // output directly)
    ctx.replace_all_uses_with(source_root, new_buffer);
    // :275-278 — the last copy's result becomes the new output (the
    // fused producer's result on the plain path; the output buffer
    // itself on the cast path), then the copy dies
    let copy_result = ctx.op(copy_op).results[0];
    ctx.replace_all_uses_with(copy_result, new_output);
    ctx.erase_op(copy_op);
    // :280-293 — the cast chain erasure: each replayed cast is dead
    // once the last copy is gone (the single-use gates above pinned
    // their only user); defensive — skip a cast that gained a user
    for &cast in cast_chain.iter().rev() {
        if ctx
            .op(cast)
            .results
            .iter()
            .all(|&r| ctx.users(r).is_empty())
        {
            ctx.erase_op(cast);
        }
    }
    // :285-290 — the ConcatView dies when its result is use-empty
    // (the erased cast chain was its only reader)
    if let Some(cv) = concat_view_op {
        if ctx.op(cv).results.iter().all(|&r| ctx.users(r).is_empty()) {
            ctx.erase_op(cv);
        }
    }
    // the source root's alloc now has no users -> erase
    // (sourceRootOp->use_empty(), :291)
    if ctx.users(source_root).is_empty() {
        ctx.erase_op(source_root_op);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, InsertPos, OpName};

    fn ty(shape: Vec<i64>, kind: MemoryKind) -> NdType {
        NdType::new(Shape(shape), DimsOrder::C, ElemType::F32, kind)
    }

    fn build(ctx: &mut IrContext) -> (OpId, OpId, OpId) {
        // memref.alloc (the DDR scratch for the copy-back); the kernel
        // result (CMX); Copy(CMX result -> DDR scratch); Copy(scratch
        // -> the output block arg) — the pre-fusion output chain
        let block = ctx.module_block();
        let ddr = ty(vec![1, 4], MemoryKind::DDR);
        let cmx = ty(vec![1, 4], MemoryKind::CMX_NN);
        let arg = ctx.add_block_arg(block, ddr.clone());
        let kernel_out = create_op_at(
            ctx,
            OpName::new("VPUIP", "SW.Kernel"),
            vec![],
            vec![cmx],
            None,
            InsertPos::BlockEnd(block),
        );
        let alloc = create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ddr.clone()],
            None,
            InsertPos::BlockEnd(block),
        );
        let kernel_out_v = ctx.op(kernel_out).results[0];
        let alloc_v = ctx.op(alloc).results[0];
        let copy_back = create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![kernel_out_v, alloc_v],
            vec![ddr.clone()],
            None,
            InsertPos::BlockEnd(block),
        );
        let copy_back_v = ctx.op(copy_back).results[0];
        let last = create_op_at(
            ctx,
            OpName::new("VPUIP", "Copy"),
            vec![copy_back_v, arg],
            vec![ddr],
            None,
            InsertPos::BlockEnd(block),
        );
        (alloc, copy_back, last)
    }

    #[test]
    fn the_pre_fusion_chain_fuses_to_the_single_result_copy() {
        let mut ctx = IrContext::default();
        let (_alloc, copy_back, _last) = build(&mut ctx);
        let pc = PassContext::default();
        FuseLastCopyPass.run(&mut ctx, &pc).unwrap();
        // the last copy is GONE; the copy-back now writes the block arg
        let ops = ctx.walk_block(ctx.module_block());
        let copies = ops
            .iter()
            .filter(|&&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "Copy")
            .count();
        assert_eq!(copies, 1, "the last copy must be fused away");
        let copy_back_dst = ctx.op(copy_back).operands[1];
        match ctx.value(copy_back_dst).def {
            crate::vpux::ir::ValueDef::BlockArg { .. } => {}
            _ => panic!("the copy-back must write the output block arg"),
        }
        // the scratch alloc died with it
        assert!(!ops.iter().any(|&o| ctx.op(o).name.op == "alloc"));
    }

    #[test]
    fn the_generic_reshape_chain_fuses_through_the_replay() {
        // the m4 form: kernel -> Copy(CMX->DDR scratch) ->
        // GenericReshape -> Copy(-> the output arg) — the cast is
        // REPLAYED over the output buffer and the producer writes
        // straight into it
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let ddr4d = ty(vec![4, 8, 1, 1], MemoryKind::DDR);
        let ddr2d = ty(vec![4, 8], MemoryKind::DDR);
        let cmx = ty(vec![4, 8, 1, 1], MemoryKind::CMX_NN);
        let arg = ctx.add_block_arg(block, ddr2d.clone());
        let kernel_out = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "SW.Kernel"),
            vec![],
            vec![cmx],
            None,
            InsertPos::BlockEnd(block),
        );
        let alloc = create_op_at(
            &mut ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ddr4d.clone()],
            None,
            InsertPos::BlockEnd(block),
        );
        let kernel_out_v = ctx.op(kernel_out).results[0];
        let alloc_v = ctx.op(alloc).results[0];
        let copy_back = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![kernel_out_v, alloc_v],
            vec![ddr4d.clone()],
            None,
            InsertPos::BlockEnd(block),
        );
        let copy_back_v = ctx.op(copy_back).results[0];
        let reshape = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "GenericReshape"),
            vec![copy_back_v],
            vec![ddr2d.clone()],
            None,
            InsertPos::BlockEnd(block),
        );
        let reshape_v = ctx.op(reshape).results[0];
        let last = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![reshape_v, arg],
            vec![ddr2d],
            None,
            InsertPos::BlockEnd(block),
        );
        let last_v = ctx.op(last).results[0];
        let ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![last_v],
            vec![],
            None,
            InsertPos::BlockEnd(block),
        );
        let pc = PassContext::default();
        FuseLastCopyPass.run(&mut ctx, &pc).unwrap();
        // the last copy is gone; the return reads the output arg; the
        // copy-back writes the REPLAYED reshape view of the arg
        let ops = ctx.walk_block(ctx.module_block());
        assert!(!ops.iter().any(|&o| ctx.op(o).name.dialect == "VPUIP"
            && ctx.op(o).name.op == "Copy"
            && o != copy_back));
        assert_eq!(ctx.op(ret).operands[0], arg);
        let copy_back_dst = ctx.op(copy_back).operands[1];
        match ctx.value(copy_back_dst).def {
            crate::vpux::ir::ValueDef::OpResult { op, .. } => {
                assert_eq!(ctx.op(op).name.op, "GenericReshape");
                assert_eq!(ctx.op(op).operands[0], arg);
            }
            _ => panic!("the copy-back must write the replayed view"),
        }
        // the original reshape + the scratch died
        assert!(!ops.contains(&reshape));
        assert!(!ops.contains(&alloc));
    }

    #[test]
    fn a_same_space_copy_into_an_op_buffer_does_not_fuse() {
        // the output_buff is an alloc result, not a block arg — the
        // walk never selects the copy
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let ddr = ty(vec![4], MemoryKind::DDR);
        let a1 = create_op_at(
            &mut ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ddr.clone()],
            None,
            InsertPos::BlockEnd(block),
        );
        let a2 = create_op_at(
            &mut ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![ddr.clone()],
            None,
            InsertPos::BlockEnd(block),
        );
        let v1 = ctx.op(a1).results[0];
        let v2 = ctx.op(a2).results[0];
        create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "Copy"),
            vec![v1, v2],
            vec![ddr],
            None,
            InsertPos::BlockEnd(block),
        );
        let pc = PassContext::default();
        FuseLastCopyPass.run(&mut ctx, &pc).unwrap();
        let ops = ctx.walk_block(ctx.module_block());
        assert_eq!(
            ops.iter()
                .filter(|&&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "Copy")
                .count(),
            1
        );
    }
}
