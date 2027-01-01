//! VPUIP.ConvertViewOpsToDeclarations — dialect/VPUIP/transforms/
//! passes/convert_view_ops_to_declarations.cpp (340 l), 1:1.
//!
//! THE PASS (`ConvertViewOpsToDeclarationsPass::safeRunOnFunc`
//! :301-330): a FULL CONVERSION with every view-like op illegal —
//! `ViewLikeRewrite` (:39-284) replaces each one with a
//! `VPURT.DeclareBuffer`:
//! - `calculateOffset` (:58-87): the alias-source chain (AliasesInfo,
//!   the STALE snapshot built at pass entry — `getAnalysis` semantics)
//!   accumulates the root `DeclareBuffer`'s byteOffset plus every
//!   SubView / ExtractFlatSlice byte offset on the way down;
//! - the root (`_aliasInfo->getRoot`) must be a `VPURT.DeclareBuffer`
//!   (:193-194 — THROW "Unsupported source owner" otherwise);
//! - the replacement carries the VIEW's result type, the root's
//!   section + sectionIndex, the accumulated offset, and the
//!   swizzlingKey (:198-218);
//! - ConcatView is ILLEGAL AND UNMATCHED (:312-314 — "The logic for
//!   ConcatView has been moved to BreakDataFlow pass. Leave ConcatView
//!   illegal here for sanity check") — a surviving ConcatView fails
//!   the conversion;
//! - `VPUIP::SwKernelOp` is recursively legal (:318-321) — views
//!   inside SW kernel bodies stay.
//!
//! MILE-43: loud-skipped gap BT54 — THE root of the whole remaining
//! blob diff (j.47): the reference's post-BT54 graph carries ZERO
//! view ops (View 10162→0, GenericReshape 1803→0, ShapeCast 587→0,
//! PermuteCast 2246→0; DeclareBuffers 11575→32407), which is what
//! arms BatchMatMulToMatMul (BT60) and kills the DMA / barrier /
//! workItem / Constant view-world compositions.
//!
//! Substrate modeling (recorded judgments, C++ semantics preserved):
//! - the stale-analysis discipline: the reference's rewriter consults
//!   the pass-entry AliasesInfo while ops are being replaced; the
//!   arena's operand fields MUTATE under RAUW, so this translation
//!   SNAPSHOTS every view's (offset, root) against the pre-pass graph
//!   first, then rewrites — the same values, the same math, no stale
//!   reads.
//! - `getSwizzlingSchemeAttr(outType)` (:209-214) reads the TYPE's
//!   swizzle encoding; this substrate's NdType carries no encoding —
//!   the swizzled buffers carry the `swizzlingKey` ATTR on their
//!   DeclareBuffers (swizzling.rs / feasible_allocation.rs), so the
//!   root's key propagates (the same scheme the root's type carried
//!   at creation).
//! - the DistributedBuffer arms (:73-77, :225-259) are unreachable on
//!   this substrate (no distributed types — the UnrollDistributedOps
//!   no-op proof's own census); the overlapped-explicit SubView guard
//!   is therefore vacuous.
//! - `isArgStrided` (:275, network_info_utils.cpp:111-133) reads the
//!   DataInfo `dynamicStrides` attr — this substrate's net-info model
//!   (the func attrs) has no dynamicStrides producer (the importer
//!   never sets one; the default compile requests no stride
//!   reconfiguration), so the `viewOffsets` attr arm (:276-280) never
//!   fires; recorded.

use crate::vpux::core::aliases_info::AliasesInfo;
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.ConvertViewOpsToDeclarations";

/// The ViewLikeOpInterface members the rewrite accepts (:180-182) —
/// the illegal set of the conversion target (:314-317) minus
/// ConcatView (illegal-and-unmatched, the BreakDataFlow sanity check).
const VIEW_LIKE_OPS: &[(&str, &str)] = &[
    ("Core", "ReinterpretCast"),
    ("VPUIP", "GenericReshape"),
    ("VPUIP", "SubView"),
    ("VPUIP", "PermuteCast"),
    ("VPUIP", "QuantizeCast"),
    ("VPUIP", "DistributedCast"),
    ("VPUIP", "NonDistributedCast"),
    ("VPUIP", "ShapeCast"),
    ("VPUIP", "Stub"),
    ("VPUIP", "ViewOp"),
    ("VPUIP", "ExtractFlatSlice"),
];

fn is_view_like(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    VIEW_LIKE_OPS
        .iter()
        .any(|&(d, o)| n.dialect == d && n.op == o)
}

pub struct ConvertViewOpsToDeclarationsPass;

impl Pass for ConvertViewOpsToDeclarationsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/convert_view_ops_to_declarations.cpp:39-330"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let funcs: Vec<OpId> = module
            .walk_block(module.module_block())
            .into_iter()
            .filter(|&o| module.op(o).name.dialect == "func" && module.op(o).name.op == "func")
            .collect();
        for func in funcs {
            let region = module.op(func).regions[0];
            let func_block = module.region(region).blocks[0];
            convert_view_ops_to_declarations(module, func_block)?;
        }
        Ok(())
    }
}

/// `AliasesInfoBase::getSource` (aliases_info.cpp:68-73) — the single
/// source, None for a self-rooted value; multi-source is the C++'s
/// own THROW; an UNVISITED value (defined in a region the analysis
/// does not enter) is the C++'s getSources THROW — a PassError here,
/// never a panic (the walk's member loop catches Err only).
fn get_source(info: &AliasesInfo, val: ValueId) -> Result<Option<ValueId>, PassError> {
    let sources = info.try_get_sources(val).ok_or_else(|| PassError {
        pass: PASS,
        message: "value is not covered by the aliases analysis (defined inside a region \
                  AliasesInfo does not enter — expected a function-body value after the \
                  BT51 view hoist)"
            .into(),
    })?;
    if sources.len() != 1 {
        return Err(PassError {
            pass: PASS,
            message: format!(
                "value has {} alias sources — getSource expects exactly one",
                sources.len()
            ),
        });
    }
    Ok(sources[0])
}

/// `ViewLikeRewrite::calculateOffset` (:58-87) — the alias-source
/// chain, computed against the PRE-PASS graph (the stale-analysis
/// snapshot; see the module doc).
fn calculate_offset(info: &AliasesInfo, ctx: &IrContext, val: ValueId) -> Result<i64, PassError> {
    let mut offset = 0i64;
    if let Some(source) = get_source(info, val)? {
        offset = calculate_offset(info, ctx, source)?;
    }
    if let Some(op) = ctx.defining_op(val) {
        let n = &ctx.op(op).name;
        if n.dialect == "VPURT" && n.op == "DeclareBuffer" {
            // :65-67 — the root declaration's byte offset
            offset += ctx
                .get_attr(op, "byte_offset")
                .and_then(|a| a.as_int())
                .unwrap_or(0);
        } else if n.dialect == "VPUIP" && n.op == "SubView" {
            // :69-81 — the SubView's byte offset. The
            // overlapped-distributed-explicit guard (:73-77) is
            // unreachable on this substrate (no distributed types).
            offset += crate::vpux::elf_out::task_sections::subview_byte_offset_of(ctx, op) as i64;
        } else if n.dialect == "VPUIP" && n.op == "ExtractFlatSlice" {
            // :82-84 — the op's `offset` IntAttr (ops.td:2465)
            offset += ctx
                .get_attr(op, "offset")
                .and_then(|a| a.as_int())
                .unwrap_or(0);
        }
    }
    Ok(offset)
}

/// One view's snapshot: everything the rewrite needs, read off the
/// pre-pass graph.
struct ViewPlan {
    op: OpId,
    /// the replaced value (the result; NonDistributedCast's operand —
    /// :188)
    #[allow(dead_code)]
    orig_val: ValueId,
    /// the result whose type the new declaration carries (:209)
    out_val: ValueId,
    offset: i64,
    /// the root DeclareBuffer op
    root: OpId,
}

/// safeRunOnFunc :301-330 — the ViewLikeRewrite over every view-like
/// op in the function, then the full-conversion check.
pub fn convert_view_ops_to_declarations(
    ctx: &mut IrContext,
    func_block: crate::vpux::ir::BlockId,
) -> Result<(), PassError> {
    // :304 — getAnalysis<AliasesInfo>: the pass-entry snapshot over
    // the function's DIRECT ops (aliases_info.cpp:389-397 — the
    // nested regions are entered by the RegionBranch arm; the BT51
    // view hoist guarantees the views live in the function body)
    let info = AliasesInfo::new(ctx, func_block);

    // the conversion surface: view-like ops among the function's
    // direct ops. Ops in NESTED regions are checked separately below
    // (the reference's applyFullConversion would reach them and the
    // alias analysis would THROW — same failure, named loudly here).
    let views: Vec<OpId> = ctx
        .block(func_block)
        .ops
        .iter()
        .copied()
        .filter(|&o| is_view_like(ctx, o))
        .collect();

    if std::env::var("ZEOLITE_DEBUG_CVTD").is_ok() {
        let mut hist: std::collections::BTreeMap<String, usize> = Default::default();
        for o in ctx
            .walk_block(func_block)
            .into_iter()
            .filter(|&o| is_view_like(ctx, o) || ctx.op(o).name.op == "ConcatView")
        {
            *hist.entry(format!("{}", ctx.op(o).name)).or_default() += 1;
        }
        eprintln!("cvtd: view-like census at entry: {hist:?}");
    }

    // --- the snapshot phase (the stale-analysis discipline) ---
    let mut plans: Vec<ViewPlan> = Vec::with_capacity(views.len());
    for op in views {
        // :188 — NonDistributedCast aliases its OPERAND
        let is_non_dist = ctx.op(op).name.op == "NonDistributedCast";
        let out_val = ctx.op(op).results[0];
        let orig_val = if is_non_dist {
            ctx.op(op).operands[0]
        } else {
            out_val
        };
        let offset = calculate_offset(&info, ctx, orig_val)?;
        // :191-194 — the root must be a DeclareBuffer
        let roots = info.try_get_roots(orig_val).ok_or_else(|| PassError {
            pass: PASS,
            message: "the view's value is not covered by the aliases analysis".into(),
        })?;
        if roots.len() != 1 {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "value has {} alias roots — getRoot expects exactly one",
                    roots.len()
                ),
            });
        }
        let root_val = roots[0];
        let root = ctx.defining_op(root_val).ok_or_else(|| PassError {
            pass: PASS,
            message: format!(
                "Unsupported source owner: the alias root of '{}' is a block argument \
                 (expected a VPURT.DeclareBuffer)",
                ctx.op(op).name
            ),
        })?;
        let rn = &ctx.op(root).name;
        if !(rn.dialect == "VPURT" && rn.op == "DeclareBuffer") {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "Unsupported source owner: '{}' at {:?} (the alias root of '{}' at \
                     {:?}) — expected a VPURT.DeclareBuffer",
                    rn,
                    ctx.op(root).loc,
                    ctx.op(op).name,
                    ctx.op(op).loc
                ),
            });
        }
        plans.push(ViewPlan {
            op,
            orig_val,
            out_val,
            offset,
            root,
        });
    }

    // --- the rewrite phase (:217-218 replaceOpWithNewOp) ---
    for plan in plans {
        let ViewPlan {
            op,
            orig_val: _,
            out_val,
            offset,
            root,
        } = plan;
        let out_type = ctx.value_type(out_val).clone();
        // :198-199 — the root's section / sectionIndex
        let section = ctx
            .get_attr(root, "section")
            .and_then(|a| a.as_str())
            .unwrap_or("DDR")
            .to_string();
        let section_index = ctx.get_attr(root, "section_index").cloned();
        // :209-214 — the swizzlingKey (the substrate's attr-carried
        // scheme; see the module doc)
        let swizzling_key = ctx.get_attr(root, "swizzlingKey").cloned();
        // THE TYPE-CARRIED METADATA (the substrate's attr form): the
        // reference's new declaration carries the VIEW's RESULT TYPE
        // verbatim (:217 — `outType`), and the sparsity-compression
        // scheme rides that type (reinferOutputType /
        // propagate_compression_scheme.cpp:111-112 — the SparsityMeta
        // the emitter's wt_sparse detection and FlattenSparseWeights
        // read). On this substrate that metadata is the
        // `sparsity_compression_*` ATTR set stamped down the chain by
        // PropagateSparsityCompression (its own module doc: "the
        // scheme rides the op's attr set — the substrate form of
        // reinferOutputType's type-level carry"), so the conversion
        // carries it onto the declaration — without this the scheme
        // dies with the view and the DPU invariant's wt_dense bit
        // flips (the m4 gate's single-bit divergence).
        let compression_attrs: Vec<(String, Attribute)> = [
            "sparsity_compression_axis",
            "sparsity_compression_num_elems",
            "sparsity_compression_alignment",
        ]
        .iter()
        .filter_map(|k| ctx.get_attr(op, *k).map(|a| (k.to_string(), a.clone())))
        .collect();
        let new = crate::vpux::ir::create_op_at(
            ctx,
            crate::vpux::ir::OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![out_type],
            ctx.op(op).loc.clone(),
            InsertPos::Before(op),
        );
        ctx.set_attr(new, "section", Attribute::Str(section));
        if let Some(si) = section_index {
            ctx.set_attr(new, "section_index", si);
        }
        ctx.set_attr(
            new,
            "byte_offset",
            Attribute::Int {
                value: offset,
                width: 64,
            },
        );
        if let Some(k) = swizzling_key {
            ctx.set_attr(new, "swizzlingKey", k);
        }
        for (k, v) in compression_attrs {
            ctx.set_attr(new, &k, v);
        }
        let new_val = ctx.op(new).results[0];
        ctx.replace_all_uses_with(out_val, new_val);
        ctx.erase_op(op);
    }

    // --- the full-conversion check (:327-329 applyFullConversion) ---
    // any surviving view-like op (outside SwKernelOp's recursively
    // legal regions) or ConcatView fails the conversion — the
    // reference's signalPassFailure.
    for o in ctx.walk_block(func_block) {
        let n = &ctx.op(o).name;
        if n.dialect == "VPUIP" && n.op == "ConcatView" {
            // inside a SwKernel region it is recursively legal
            if !inside_sw_kernel(ctx, o) {
                return Err(PassError {
                    pass: PASS,
                    message: format!(
                        "ConcatView at {:?} survived — BreakDataFlow owns the ConcatView \
                         conversion (convert_view_ops_to_declarations.cpp:312-314, the \
                         sanity check)",
                        ctx.op(o).loc
                    ),
                });
            }
        }
        if is_view_like(ctx, o) && !inside_sw_kernel(ctx, o) {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "view-like op '{}' at {:?} survived the conversion",
                    n,
                    ctx.op(o).loc
                ),
            });
        }
    }
    Ok(())
}

/// `target.markOpRecursivelyLegal<VPUIP::SwKernelOp>` (:318-321) — the
/// op lives inside a SW.Kernel's region.
fn inside_sw_kernel(ctx: &IrContext, op: OpId) -> bool {
    ctx.parent_of_type(op, "VPUIP", "SW.Kernel").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, OpBuilder, OpName};

    fn buf(shape: Vec<i64>, mem: MemoryKind) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            mem,
        )
    }

    fn module_with_func() -> (IrContext, crate::vpux::ir::BlockId) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let (_func, body) = {
            let mut b = OpBuilder::new(&mut ctx);
            b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb)
        };
        (ctx, body)
    }

    fn declare(ctx: &mut IrContext, body: crate::vpux::ir::BlockId, ty: NdType, off: i64) -> OpId {
        let d = create_op_at(
            ctx,
            OpName::new("VPURT", "DeclareBuffer"),
            vec![],
            vec![ty],
            None,
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(d, "section", Attribute::Str("CMX_NN".into()));
        ctx.set_attr(
            d,
            "byte_offset",
            Attribute::Int {
                value: off,
                width: 64,
            },
        );
        d
    }

    /// A SubView chain over a DeclareBuffer folds into ONE declaration
    /// at root + Σ subview offsets, carrying the root's section.
    #[test]
    fn subview_chains_fold_into_declarations() {
        let (mut ctx, body) = module_with_func();
        // base [1,16] CMX at 0x1000; SubView [0,4] size [1,8] → +8 B
        let base = declare(&mut ctx, body, buf(vec![1, 16], MemoryKind::CMX_NN), 0x1000);
        let base_val = ctx.op(base).results[0];
        let sub = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "SubView"),
            vec![base_val],
            vec![buf(vec![1, 8], MemoryKind::CMX_NN)],
            Some("sv".into()),
            InsertPos::BlockEnd(body),
        );
        ctx.set_attr(sub, "static_offsets", Attribute::IntArray(vec![0, 4]));
        let sub_val = ctx.op(sub).results[0];
        // a second view over the SubView's result (a PermuteCast — no
        // offset of its own)
        let cast = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "PermuteCast"),
            vec![sub_val],
            vec![buf(vec![1, 8], MemoryKind::CMX_NN)],
            Some("pc".into()),
            InsertPos::BlockEnd(body),
        );
        let cast_val = ctx.op(cast).results[0];
        let ret = create_op_at(
            &mut ctx,
            OpName::new("func", "return"),
            vec![cast_val],
            vec![],
            None,
            InsertPos::BlockEnd(body),
        );

        convert_view_ops_to_declarations(&mut ctx, body).unwrap();

        // both views are gone; the return reads ONE declaration at
        // 0x1000 + 8 with the base's section
        let def = ctx.defining_op(ctx.op(ret).operands[0]).unwrap();
        assert_eq!(ctx.op(def).name, OpName::new("VPURT", "DeclareBuffer"));
        assert_eq!(
            ctx.get_attr(def, "byte_offset").and_then(|a| a.as_int()),
            Some(0x1008)
        );
        assert_eq!(
            ctx.get_attr(def, "section").and_then(|a| a.as_str()),
            Some("CMX_NN")
        );
        assert_eq!(
            ctx.get_attr(def, "section_index")
                .and_then(|a| a.as_int_array()),
            None
        );
        for o in ctx.walk_block(body) {
            let n = ctx.op(o).name.clone();
            assert!(!is_view_like(&ctx, o), "{} survived", n);
        }
    }

    /// A view whose root is NOT a DeclareBuffer errors loudly (the
    /// reference's "Unsupported source owner" THROW).
    #[test]
    fn non_declaration_roots_error_loudly() {
        let (mut ctx, body) = module_with_func();
        let alloc = create_op_at(
            &mut ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![buf(vec![8], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(body),
        );
        let alloc_res = ctx.op(alloc).results[0];
        let view = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ViewOp"),
            vec![alloc_res],
            vec![buf(vec![8], MemoryKind::CMX_NN)],
            None,
            InsertPos::BlockEnd(body),
        );
        let _ = view;
        let err = convert_view_ops_to_declarations(&mut ctx, body);
        assert!(err.is_err());
        assert!(err
            .unwrap_err()
            .message
            .contains("Unsupported source owner"));
    }

    /// A ConcatView surviving the conversion fails it (the sanity
    /// check) — unless it sits inside a SW.Kernel region (recursively
    /// legal).
    #[test]
    fn surviving_concat_views_fail_the_conversion() {
        let (mut ctx, body) = module_with_func();
        let base = declare(&mut ctx, body, buf(vec![16], MemoryKind::DDR), 0);
        let base_val = ctx.op(base).results[0];
        let cat = create_op_at(
            &mut ctx,
            OpName::new("VPUIP", "ConcatView"),
            vec![base_val, base_val],
            vec![buf(vec![32], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(body),
        );
        let _ = cat;
        let err = convert_view_ops_to_declarations(&mut ctx, body);
        assert!(err.is_err());
        assert!(err.unwrap_err().message.contains("BreakDataFlow"));

        // inside a SW.Kernel region it is legal
        let (mut ctx2, body2) = module_with_func();
        let base2 = declare(&mut ctx2, body2, buf(vec![16], MemoryKind::DDR), 0);
        let base2_val = ctx2.op(base2).results[0];
        let sw = create_op_at(
            &mut ctx2,
            OpName::new("VPUIP", "SW.Kernel"),
            vec![base2_val],
            vec![],
            Some("sw".into()),
            InsertPos::BlockEnd(body2),
        );
        let region = ctx2.create_region(Some(sw));
        ctx2.op_mut(sw).regions.push(region);
        let block = ctx2.create_block(region);
        ctx2.regions[region.0 as usize].blocks.push(block);
        let cat2 = create_op_at(
            &mut ctx2,
            OpName::new("VPUIP", "ConcatView"),
            vec![base2_val, base2_val],
            vec![buf(vec![32], MemoryKind::DDR)],
            None,
            InsertPos::BlockEnd(block),
        );
        let _ = cat2;
        assert!(convert_view_ops_to_declarations(&mut ctx2, body2).is_ok());
    }
}
