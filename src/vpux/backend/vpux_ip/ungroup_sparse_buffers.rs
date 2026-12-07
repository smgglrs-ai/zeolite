//! UngroupSparseBuffers — the ungroup-buffer-section rewriter,
//! translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/rewriters/ungroup_sparse_buffers.cpp, the
//! `ungroup-sparse-buffer` strategy member the
//! UngroupBufferSectionRewriterExecutor pass runs at its pinned
//! NPU40XX pipeline slot — pipelines.cpp:83-87, gated on
//! enableWeightsSparsity = true, the corrected option resolution).
//!
//! `RemoveGroupUngroupRewriter` (:75-137): a GroupSparseBuffer whose
//! users include non-Ungroup ops (on the corpus: the bufferization's
//! Copy of the grouped value) is DECOMPOSED — the user op is cloned
//! once per component with the sparse operands mapped to the
//! UngroupSparseBuffer components (`ungroupOperation` :41-72:
//! `createUngroupedOp` clones the op with
//! `mapper.map(sparseOperands, individualOperands)` and retypes the
//! sparse results to the component types), the original user is
//! replaced by a NEW GroupSparseBuffer over the cloned results, and
//! the tail (:118-130) resolves every remaining UngroupSparseBuffer
//! user of a group to the group's operands — so the task's
//! weights / weights_sparsity_map operands (the Ungroup results the
//! NCE task creation wrapped over the grouped Copy's result,
//! bufferize_vpu_nce_ops_interface.cpp:245-256) become the two
//! individual Copy results, exactly the reference's post-pass form
//! (the m4 live dump: Copy(weights data const → data CMX alloc) +
//! Copy(sparsity map const → map CMX alloc), task
//! weights(%data-copy) weights_sparsity_map(%map-copy)).
//!
//! Substrate judgment (recorded): the reference's SparseBufferType
//! rides op results; this substrate carries the grouping as the
//! GroupSparseBuffer OP (the attr form of the compression), so the
//! cloned Copies' output buffers are NEW memref.allocs typed as the
//! group's component types in the original Copy's output memory kind
//! (the reference reads them out of the group's output type —
//! `sparseType.getData()` / `getSparsityMap()`, :58-66).

use crate::vpux::ir::types::MemoryKind;
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.UngroupBufferSectionRewriterExecutor";

pub struct UngroupSparseBuffersPass;

impl Pass for UngroupSparseBuffersPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/rewriters/ungroup_sparse_buffers.cpp:75-137 (RemoveGroupUngroupRewriter — the ungroup-sparse-buffer strategy the UngroupBufferSectionRewriterExecutor runs, pipelines.cpp:83-87)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // the greedy fixpoint: a round of group decompositions until no
        // group carries a non-Ungroup user (applyPatternsGreedily)
        loop {
            let mut changed = false;
            let groups: Vec<OpId> = ctx
                .walk_block(ctx.module_block())
                .into_iter()
                .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "GroupSparseBuffer"))
                .collect();
            for g in groups {
                changed |= remove_group_ungroup(ctx, g)?;
            }
            // the tail resolution pass: every Ungroup reading a group
            // whose users are now all Ungroup ops resolves to the
            // group's operands and the group dies (:118-130, the
            // success return of the rewriter's second application)
            changed |= resolve_plain_groups(ctx);
            if !changed {
                break;
            }
        }
        Ok(())
    }
}

/// The group's users that are not UngroupSparseBuffer ops
/// (:77-86 `candidates`).
fn candidate_users(ctx: &IrContext, group: OpId) -> Vec<OpId> {
    let out = ctx.op(group).results[0];
    ctx.users(out)
        .into_iter()
        .filter(|&u| ctx.op(u).name != OpName::new("VPUIP", "UngroupSparseBuffer"))
        .collect()
}

/// `remove_group_ungroup` (:88-137) for one group op.
fn remove_group_ungroup(ctx: &mut IrContext, group: OpId) -> Result<bool, PassError> {
    let candidates = candidate_users(ctx, group);
    if candidates.is_empty() {
        return Ok(false);
    }
    let group_res = ctx.op(group).results[0];
    let (data_in, map_in) = (ctx.op(group).operands[0], ctx.op(group).operands[1]);
    let mut last_new_group: Option<OpId> = None;
    for user in candidates {
        // the corpus form: the user is the bufferization's Copy of the
        // grouped value (input = the group result, output = a plain
        // alloc). ungroupOperation (:41-72) — the per-component clones
        let n = ctx.op(user).name.clone();
        if !(n.dialect == "VPUIP" && (n.op == "Copy" || n.op == "NNDMA")) {
            return Err(PassError {
                pass: PASS,
                message: format!(
                    "{PASS}: the group user {} at '{:?}' is not the corpus Copy form — \
                     ungroupOperation's clone over this op class is an untranslated gap \
                     (ungroup_sparse_buffers.cpp:53-54 createUngroupedOp)",
                    n,
                    ctx.op(user).loc
                ),
            });
        }
        // the component output buffers: NEW allocs typed as the group's
        // component types in the Copy's OUTPUT memory kind (the
        // reference's individualResultTypes — the group output type's
        // data/sparsity_map fields, :58-66)
        let out_kind = ctx.value(ctx.op(user).operands[1]).ty.mem_kind;
        let data_ty = component_type(ctx, data_in, out_kind);
        let map_ty = component_type(ctx, map_in, out_kind);
        let data_alloc = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![data_ty.clone()],
            ctx.op(user).loc.clone(),
            InsertPos::Before(user),
        );
        let map_alloc = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("memref", "alloc"),
            vec![],
            vec![map_ty.clone()],
            ctx.op(user).loc.clone(),
            InsertPos::Before(user),
        );
        let data_alloc_v = ctx.op(data_alloc).results[0];
        let map_alloc_v = ctx.op(map_alloc).results[0];
        // createUngroupedOp: the data clone (sparse operands mapped to
        // the components — BOTH the group input and, in the reference,
        // the grouped output; here the output is the fresh component
        // alloc) and the sparsity-map clone
        let data_copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new(&n.dialect, &n.op),
            vec![data_in, data_alloc_v],
            vec![data_ty.clone()],
            ctx.op(user).loc.clone(),
            InsertPos::Before(user),
        );
        let map_copy = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new(&n.dialect, &n.op),
            vec![map_in, map_alloc_v],
            vec![map_ty.clone()],
            ctx.op(user).loc.clone(),
            InsertPos::Before(user),
        );
        // the clones carry the user's attrs (mlir clone semantics —
        // the port/executor fields a Copy-class op may hold), EXCEPT
        // the compression scheme on the sparsity-map clone: the
        // reference's sm clone types as the plain map component (the
        // scheme rides the DATA clone — the SparseBufferType's data
        // field, :58-66)
        for (k, a) in ctx.op(user).attrs.clone() {
            if k != "operandSegmentSizes" && !k.starts_with("sparsity_compression_") {
                ctx.set_attr(map_copy, &k, a.clone());
            }
        }
        for (k, a) in ctx.op(user).attrs.clone() {
            if k != "operandSegmentSizes" {
                ctx.set_attr(data_copy, &k, a.clone());
            }
        }
        // replaceOpWithNewOp<GroupSparseBufferOp>(user, dataResult,
        // smResult, ...) — the user dies, its result's uses read the
        // NEW group over the cloned results (carrying the compression,
        // the attr form of the SparseBufferType fields)
        let new_group = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "GroupSparseBuffer"),
            vec![ctx.op(data_copy).results[0], ctx.op(map_copy).results[0]],
            vec![ctx.value(group_res).ty.clone()],
            ctx.op(user).loc.clone(),
            InsertPos::Before(user),
        );
        for key in [
            "is_weights",
            "sparsity_compression_axis",
            "sparsity_compression_num_elems",
            "sparsity_compression_alignment",
        ] {
            if let Some(a) = ctx.get_attr(group, key) {
                ctx.set_attr(new_group, key, a.clone());
            }
        }
        let user_res = ctx.op(user).results[0];
        let new_group_res = ctx.op(new_group).results[0];
        ctx.replace_all_uses_with(user_res, new_group_res);
        ctx.erase_op(user);
        last_new_group = Some(new_group);
    }
    let _ = last_new_group;
    Ok(true)
}

/// The rewriter's tail + second application (:118-130 + the final
/// `mlir::success()` return): a group whose users are ALL Ungroup ops
/// resolves — every Ungroup's results are replaced by the group's
/// operands and the group (and the dead Ungroup ops) die.
fn resolve_plain_groups(ctx: &mut IrContext) -> bool {
    let mut changed = false;
    let groups: Vec<OpId> = ctx
        .walk_block(ctx.module_block())
        .into_iter()
        .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "GroupSparseBuffer"))
        .collect();
    for g in groups {
        let users = ctx.users(ctx.op(g).results[0]);
        if users.is_empty() {
            // the group died when its last non-Ungroup user was
            // replaced (the reference's DCE via the greedy rewriter /
            // the later canonicalizer — the substrate's local-DCE
            // whitelist does not cover VPUIP view ops, so the pass
            // erases it itself)
            ctx.erase_op(g);
            changed = true;
            continue;
        }
        if users
            .iter()
            .all(|&u| ctx.op(u).name == OpName::new("VPUIP", "UngroupSparseBuffer"))
        {
            let (data, map) = (ctx.op(g).operands[0], ctx.op(g).operands[1]);
            for u in users {
                // the Ungroup's (data, map) results <- the group's
                // operands (:124-127 replaceAllUsesWith per result)
                let (d, m) = (ctx.op(u).results[0], ctx.op(u).results[1]);
                ctx.replace_all_uses_with(d, data);
                ctx.replace_all_uses_with(m, map);
                ctx.erase_op(u);
            }
            ctx.erase_op(g);
            changed = true;
        }
    }
    changed
}

/// The component type of a grouped operand in the target memory kind
/// (the SparseBufferType's component field, substrate form). MILE-44:
/// the DATA component keeps the element type VERBATIM — including the
/// quant decoration (the reference's individualResultTypes,
/// ungroup_sparse_buffers.cpp:58-66 — the group output type's
/// data/sparsity_map fields; the weights' !quant.quantile type must
/// survive into the NCE task's weights operand or the DPU serializer
/// cannot derive the palletization LUT — the golden's wt_plt_cfg=3 +
/// pallet[8] words).
fn component_type(ctx: &IrContext, v: ValueId, kind: MemoryKind) -> crate::vpux::ir::types::NdType {
    crate::vpux::ir::types::NdType {
        bounds: None,
        order_explicit: false,
        mem_kind: kind,
        ..ctx.value(v).ty.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{create_op_at, Attribute, InsertPos, OpName};

    fn ty(shape: Vec<i64>, elem: ElemType, kind: MemoryKind) -> NdType {
        NdType::new(Shape(shape), DimsOrder::C, elem, kind)
    }

    /// The corpus form: GroupSparseBuffer(const, const) → Copy(group →
    /// CMX alloc) → UngroupSparseBuffer(copy result) read by the task;
    /// the pass decomposes the Copy into the two component Copies and
    /// the Ungroup resolves to them.
    #[test]
    fn the_grouped_copy_decomposes_into_component_copies() {
        let mut ctx = IrContext::default();
        let block = ctx.module_block();
        let ddr_data = ty(vec![16, 128], ElemType::F16, MemoryKind::DDR);
        let ddr_map = ty(vec![16, 16], ElemType::U8, MemoryKind::DDR);
        let cmx_data = ty(vec![16, 128], ElemType::F16, MemoryKind::CMX_NN);
        let cmx_map = ty(vec![16, 16], ElemType::U8, MemoryKind::CMX_NN);
        let (group, copy, ungroup) = {
            let data = create_op_at(
                &mut ctx,
                OpName::new("const", "Declare"),
                vec![],
                vec![ddr_data.clone()],
                None,
                InsertPos::BlockEnd(block),
            );
            let map = create_op_at(
                &mut ctx,
                OpName::new("const", "Declare"),
                vec![],
                vec![ddr_map],
                None,
                InsertPos::BlockEnd(block),
            );
            let group_in = vec![ctx.op(data).results[0], ctx.op(map).results[0]];
            let group = create_op_at(
                &mut ctx,
                OpName::new("VPUIP", "GroupSparseBuffer"),
                group_in,
                vec![ddr_data.clone()],
                None,
                InsertPos::BlockEnd(block),
            );
            let alloc = create_op_at(
                &mut ctx,
                OpName::new("memref", "alloc"),
                vec![],
                vec![cmx_data.clone()],
                None,
                InsertPos::BlockEnd(block),
            );
            let copy_in = vec![ctx.op(group).results[0], ctx.op(alloc).results[0]];
            let copy = create_op_at(
                &mut ctx,
                OpName::new("VPUIP", "Copy"),
                copy_in,
                vec![cmx_data.clone()],
                None,
                InsertPos::BlockEnd(block),
            );
            let ungroup_in = vec![ctx.op(copy).results[0]];
            let ungroup = create_op_at(
                &mut ctx,
                OpName::new("VPUIP", "UngroupSparseBuffer"),
                ungroup_in,
                vec![cmx_data.clone(), cmx_map.clone()],
                None,
                InsertPos::BlockEnd(block),
            );
            let task_in = vec![ctx.op(ungroup).results[0], ctx.op(ungroup).results[1]];
            let task = create_op_at(
                &mut ctx,
                OpName::new("VPUIP", "NCEClusterTask"),
                task_in,
                vec![cmx_data],
                None,
                InsertPos::BlockEnd(block),
            );
            ctx.set_attr(
                group,
                "sparsity_compression_num_elems",
                Attribute::IntArray(vec![8, 8]),
            );
            let _ = task;
            (group, copy, ungroup)
        };
        UngroupSparseBuffersPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        // the old grouped Copy and the Ungroup are GONE; the task reads
        // the two component Copies' results
        assert!(ctx
            .walk_block(block)
            .iter()
            .all(|&o| o != copy && o != ungroup && o != group));
        let copies: Vec<OpId> = ctx
            .walk_block(block)
            .into_iter()
            .filter(|&o| ctx.op(o).name == OpName::new("VPUIP", "Copy"))
            .collect();
        assert_eq!(copies.len(), 2);
        let task = ctx
            .walk_block(block)
            .into_iter()
            .find(|&o| ctx.op(o).name == OpName::new("VPUIP", "NCEClusterTask"))
            .unwrap();
        let (w0, w1) = (ctx.op(task).operands[0], ctx.op(task).operands[1]);
        assert_eq!(ctx.value(w0).ty.elem_type, ElemType::F16);
        assert_eq!(ctx.value(w1).ty.elem_type, ElemType::U8);
        assert!(copies.contains(&ctx.defining_op(w0).unwrap()));
        assert!(copies.contains(&ctx.defining_op(w1).unwrap()));
    }
}
