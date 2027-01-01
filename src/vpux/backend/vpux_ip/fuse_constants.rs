//! FuseConstants — translated 1:1, corpus-scoped
//! (dialect/VPUIP/transforms/passes/fuse_constants.cpp, 260 l; the
//! NPU40XX pipeline member at pipelines.cpp:111 — the golden m4's
//! single-DMA packed weight constant's owner).
//!
//! `FuseConstants::matchAndRewrite` (:175-246) over every
//! NCEClusterTask with a weight table (not ELTWISE/AVEPOOL, not
//! already fused, not a zero-offset reused table):
//! 1. `getInputsInFusingOrder` (:125-173): the (Copy, const) pairs in
//!    the FIXED order [weight table, weights, weights sparsity map],
//!    each found by `getCopyAndDeclareOpForFusion`
//!    (utils/constant_fusion.cpp:198-235 — the task operand's defining
//!    Copy whose input is the const, walking spilled Copies).
//! 2. `getFusedConstantType` (:177-206): F16 [1,1,1,total/2] when the
//!    f16 consts' bytes doubled dominate the total, else u8
//!    [1,1,1,total].
//! 3. The fused const (`Const::DeclareOp` with the FuseWeights content
//!    — the byte concatenation in the fusing order) + ONE
//!    `memref.alloc` in CMX (`createAllocOp` :36-53, the non-
//!    distributed arm: the type's memSpace changed to CMX_NN) + ONE
//!    `VPUIP.Copy` (const → alloc, `createFusedCopyOp` :55-67).
//! 4. `replaceConstantsWithFusedConstant` (:56-79): per fused piece a
//!    `VPUIP.SubView` of the fused Copy's output at [0,0,0,offset]
//!    size [1,1,1,size] (sizes in the FUSED element type) + a
//!    `VPUIP.ViewOp` typed as the replaced Copy's output_buff — the
//!    task's operands read the Views; the three per-piece Copies die.
//! 5. The `constantsFused` attr on the task (the PatchWeightsTable
//!    pass's fused-form marker, patch_weights_table.cpp:107-118).
//!
//! The m4 form this produces (the reference's own post-pass dump):
//! fused const f16[1,1,1,1240] = [KG table 256 B][compressed weights
//! 1968 B][sparsity map 256 B], ONE Copy → ONE CMX alloc, the task's
//! weight_table/weights/weights_sparsity_map operands the View chain
//! over the SubViews at element offsets 0 / 128 / 1112.

use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.FuseConstants";

// LFM ROUND 29: the payload-length probe's cell (set once from the env
// at pass-run time; the std::cell route avoids re-reading the env per
// piece).
thread_local! {
    static ZDEC29_FUSE_PAYLOAD: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// NCETaskType (VPUIP/attributes.td:62-79): CONV = 0, ELTWISE = 4,
/// AVEPOOL = 3 — the fused- ineligible task types (:186-188).
const TASK_ELTWISE: i64 = 4;
const TASK_AVEPOOL: i64 = 3;

/// ZEOLITE_DEBUG_FUSE=1 — the decline census (which task classes the
/// fusion declines and why — the mile-34 band attribution).
fn fuse_decline(ctx: &IrContext, task: OpId, why: &str) {
    if std::env::var("ZEOLITE_DEBUG_FUSE").is_err() {
        return;
    }
    let slots = task_operand_slots(ctx, task);
    let shape_of = |v: Option<ValueId>| -> String {
        v.map(|v| {
            let ty = &ctx.value(v).ty;
            format!("{:?}x{:?}", ty.shape.0, ty.elem_type)
        })
        .unwrap_or_else(|| "-".into())
    };
    // the weights operand's defining chain (the first 4 hops) — the
    // no-pair declines' owner
    let chain_of = |v: Option<ValueId>| -> String {
        let Some(mut v) = v else {
            return "-".into();
        };
        let mut out = Vec::new();
        for _ in 0..4 {
            let Some(def) = ctx.defining_op(v) else {
                out.push("arg".into());
                break;
            };
            let n = ctx.op(def).name.to_string();
            // ZEOLITE_DEBUG_FUSE (mile-35): the multi-use census — the
            // first producer's user count + user op names (the DW
            // [48,16] copy-split owner hunt)
            if out.is_empty() && std::env::var("ZEOLITE_DEBUG_FUSE").is_ok() {
                let users: Vec<String> = ctx
                    .users(v)
                    .iter()
                    .map(|&u| ctx.op(u).name.to_string())
                    .collect();
                out.push(format!("{n} users={}", users.len()));
                out.push(format!("[{}]", users.join(",")));
                match ctx.op(def).operands.first() {
                    Some(&i) => v = i,
                    None => break,
                }
                continue;
            }
            out.push(n);
            match ctx.op(def).operands.first() {
                Some(&i) => v = i,
                None => break,
            }
        }
        out.join(" <- ")
    };
    eprintln!(
        "fuse-decline: task_type={} wt={} w={} map={} why={} wchain={}",
        ctx.get_attr(task, "nce_task_type")
            .and_then(|a| a.as_int())
            .unwrap_or(-1),
        shape_of(slots.weight_table),
        shape_of(slots.weights),
        shape_of(slots.weights_sparsity_map),
        why,
        chain_of(slots.weights)
    );
}

pub struct FuseConstantsPass;

impl Pass for FuseConstantsPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/fuse_constants.cpp:175-246 (matchAndRewrite + getInputsInFusingOrder :125-173 + getFusedConstantType :177-206 + replaceConstantsWithFusedConstant :56-79)"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        // LFM ROUND 29: the payload probe's env read (once per run)
        ZDEC29_FUSE_PAYLOAD.with(|f| f.set(std::env::var("ZEOLITE_DEBUG_FUSE_PAYLOAD").is_ok()));
        // collectOpsAndApplyPatterns — the walk over NCEClusterTask ops
        // (collected first: the rewrite erases the per-piece Copies)
        let tasks: Vec<OpId> = ctx
            .walk_block(ctx.module_block())
            .into_iter()
            .filter(|&o| ctx.op(o).name.dialect == "VPUIP" && ctx.op(o).name.op == "NCEClusterTask")
            .collect();
        for t in tasks {
            fuse_constants(ctx, t)?;
        }
        Ok(())
    }
}

/// One (Copy, const) pair of the fusing order
/// (`vpux::ConstantFusing::ConstantVector`).
struct Piece {
    copy: OpId,
    declare: OpId,
    /// getTotalSize of the const's result, in BYTES
    bytes: i64,
}

fn no_materialized_content(ctx: &IrContext, declare: OpId) -> Result<(), PassError> {
    Err(PassError {
        pass: PASS,
        message: format!(
            "{PASS}: the const at '{:?}' carries no materialized content — \
             the FuseWeights concatenation needs the byte window",
            ctx.op(declare).loc
        ),
    })
}

fn fuse_constants(ctx: &mut IrContext, task: OpId) -> Result<(), PassError> {
    // :177-180 — the weight table must exist
    // :182-184 — the fusion is not re-run (constantsFused)
    if ctx.get_attr(task, "constantsFused").is_some() {
        return Ok(());
    }
    // :186-188 — ELTWISE / AVEPOOL are ineligible
    let task_type = ctx
        .get_attr(task, "nce_task_type")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    if task_type == TASK_ELTWISE || task_type == TASK_AVEPOOL {
        return Ok(());
    }
    // :190-193 — the zero-offset weights-table reuse form (TODO
    // E#157078 in the reference — not supported there either)
    if ctx
        .get_attr(task, "is_zero_offset_weights_table")
        .and_then(|a| a.as_int())
        .unwrap_or(0)
        != 0
    {
        return Ok(());
    }

    // getInputsInFusingOrder — the operand slots of the task frame
    // (nce_cluster_task.rs `into_frame`: input, weights,
    // weights_sparsity_map, weight_table, output)
    let slots = task_operand_slots(ctx, task);
    // :215-217 — `if (nceOp.getWeightTable() == nullptr) return
    // mlir::failure();` — a task with NO weight table (the MaxPool
    // form) declines the fusion (matchAndRewrite failure, the op is
    // left alone)
    let Some(weight_table) = slots.weight_table else {
        return Ok(());
    };
    let mut pieces: Vec<Option<Piece>> = Vec::new();
    // slot 0: the weight table (:140-147 — "Couldn't find weight table"
    // is matchFailed: the pattern DECLINES the task, the op is left
    // alone). STAGE29-ZDEC5: the zdec2 pv conv's weights are the
    // ConcatView result (an "activation tensor" weights source, :149-
    // 152 "Non constant layer weights") — the reference declines the
    // whole task there; the substrate's loud Err was a pass FAILURE
    // where the reference's matchAndRewrite returns failure.
    let Some(weight_table_piece) = copy_and_declare(ctx, weight_table, "weight table")? else {
        fuse_decline(ctx, task, "no table copy/declare pair");
        return Ok(());
    };
    pieces.push(Some(weight_table_piece)); // slot 1: the weights (:149-165 — the Copy must have ONE use and a
                                           // const input; a non-const weights input declines the fusion)
    if let Some(w) = slots.weights {
        if ctx.users(w).len() != 1 {
            // "Weights Copy Op has more than one use" — matchFailed
            fuse_decline(ctx, task, "weights copy multi-use");
            return Ok(());
        }
        let Some(piece) = copy_and_declare(ctx, w, "weights")? else {
            // "Weights Copy Op missing" / "Non constant layer weights"
            // (:137-139, :149-152) — matchFailed, the task is skipped
            fuse_decline(ctx, task, "no weights copy/declare pair");
            return Ok(());
        };
        pieces.push(Some(piece));
    } else {
        pieces.push(None);
    }
    // slot 2: the weights sparsity map (:167-185)
    if let Some(m) = slots.weights_sparsity_map {
        if ctx.users(m).len() != 1 {
            return Ok(());
        }
        let Some(piece) = copy_and_declare(ctx, m, "weights sparsity map")? else {
            return Ok(());
        };
        pieces.push(Some(piece));
    } else {
        pieces.push(None);
    }

    // getFusedConstantType (:177-206)
    let mut total: i64 = 0;
    let mut joint_f16: i64 = 0;
    for p in pieces.iter().flatten() {
        let ty = &ctx.value(ctx.op(p.declare).results[0]).ty;
        if ty.elem_type == ElemType::F16 {
            joint_f16 += p.bytes;
        }
        total += p.bytes;
    }
    let (elem, elem_bytes, count) = if joint_f16 * 2 > total {
        (ElemType::F16, 2i64, total / 2)
    } else {
        (ElemType::U8, 1i64, total)
    };
    let fused_ty = NdType::new(
        Shape(vec![1, 1, 1, count]),
        DimsOrder::NCHW,
        elem,
        MemoryKind::DDR,
    );

    // the fused const: the FuseWeights content — the byte
    // concatenation in the fusing order [table][weights][sparsity]
    let mut content: Vec<u8> = Vec::with_capacity(total as usize);
    // GQA/ZDEC2 RECONCILE (zdec14): probe-only — the per-piece sizes
    // (appendContentToVector copies the TYPE's total-alloc window; the
    // golden's fused constants carry 1024-B pad tails inside pieces).
    if std::env::var("ZDEC14_FUSE_DEBUG").is_ok() {
        eprintln!(
            "ZDEC14 fuse {}: total={total} pieces={:?}",
            ctx.op(task).loc.clone().unwrap_or_default(),
            pieces
                .iter()
                .map(|p| p
                    .as_ref()
                    .map(|p| (ctx.op(p.declare).loc.clone().unwrap_or_default(), p.bytes)))
                .collect::<Vec<_>>()
        );
    }
    for p in pieces.iter().flatten() {
        match ctx
            .get_attr(p.declare, "content_bytes")
            .or_else(|| ctx.get_attr(p.declare, "content"))
        {
            Some(a) => match a.as_byte_slice() {
                Some(b) => {
                    // LFM ROUND 29: the per-piece PAYLOAD length against
                    // the type-derived `bytes` — the temporal-conv class
                    // (the [1,1,1,49152] f16 fused blobs materializing
                    // 65,536 B) needs the piece whose window under-runs
                    ZDEC29_FUSE_PAYLOAD.with(|f| {
                        if f.get() {
                            eprintln!(
                                "fuse-payload: piece={:?} type_bytes={} payload_bytes={}",
                                ctx.op(p.declare).loc,
                                p.bytes,
                                b.len()
                            );
                        }
                    });
                    content.extend_from_slice(b)
                }
                None => return no_materialized_content(ctx, p.declare),
            },
            None => return no_materialized_content(ctx, p.declare),
        }
    }
    // the rewriter's insertion point is the NCE op — the fused const /
    // alloc / Copy land AT the task position (AFTER the activation
    // copy: the reference's own post-pass op order, the exec-wrap
    // order the DMA list inherits)
    let anchor = task;
    let fused_const = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![fused_ty.clone()],
        Some(format!(
            "{}_fused_constant",
            ctx.op(task).loc.clone().unwrap_or_default()
        )),
        InsertPos::Before(anchor),
    );
    ctx.set_attr(
        fused_const,
        "content_bytes",
        Attribute::Bytes(content.into()),
    );

    // createAllocOp (:36-53, the non-distributed arm): the memref.alloc
    // in CMX_NN carrying the fused type
    let cmx_ty = NdType {
        bounds: None,
        order_explicit: false,
        mem_kind: MemoryKind::CMX_NN,
        ..fused_ty.clone()
    };
    let alloc = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("memref", "alloc"),
        vec![],
        vec![cmx_ty.clone()],
        ctx.op(fused_const).loc.clone(),
        InsertPos::After(fused_const),
    );
    // createFusedCopyOp (:55-67): ONE Copy(const → alloc)
    let copy = crate::vpux::ir::create_op_at(
        ctx,
        OpName::new("VPUIP", "Copy"),
        vec![ctx.op(fused_const).results[0], ctx.op(alloc).results[0]],
        vec![cmx_ty.clone()],
        ctx.op(fused_const).loc.clone(),
        InsertPos::After(alloc),
    );
    let copy_out = ctx.op(copy).results[0];

    // replaceConstantsWithFusedConstant (:56-79): per piece a SubView at
    // [0,0,0,offset] size [1,1,1,size] + a View typed as the replaced
    // Copy's output_buff; the Copy's result uses read the View
    let mut offset: i64 = 0;
    for p in pieces.into_iter().flatten() {
        let size = p.bytes / elem_bytes;
        let subview = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "SubView"),
            vec![copy_out],
            vec![NdType {
                bounds: None,
                order_explicit: false,
                mem_kind: MemoryKind::CMX_NN,
                ..fused_ty.clone()
            }],
            ctx.op(p.copy).loc.clone(),
            InsertPos::After(copy),
        );
        ctx.set_attr(
            subview,
            "static_offsets",
            Attribute::IntArray(vec![0, 0, 0, offset]),
        );
        ctx.set_attr(
            subview,
            "static_sizes",
            Attribute::IntArray(vec![1, 1, 1, size]),
        );
        // the View's type = the replaced Copy's output_buff type (the
        // reverse view over the fused window); the compression attrs
        // ride the weights View (the substrate form of the reference's
        // sparse-typed View over the compressed weights)
        let out_buff_ty = ctx.value(ctx.op(p.copy).operands[1]).ty.clone();
        let view = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("VPUIP", "ViewOp"),
            vec![ctx.op(subview).results[0]],
            vec![out_buff_ty],
            ctx.op(p.copy).loc.clone(),
            InsertPos::After(subview),
        );
        for key in [
            "sparsity_compression_axis",
            "sparsity_compression_num_elems",
            "sparsity_compression_alignment",
        ] {
            if let Some(a) = ctx.get_attr(p.copy, key) {
                ctx.set_attr(view, key, a.clone());
            }
        }
        let old_result = ctx.op(p.copy).results[0];
        let new_result = ctx.op(view).results[0];
        ctx.replace_all_uses_with(old_result, new_result);
        ctx.erase_op(p.copy);
        offset += size;
    }

    // :243-245 — the constantsFused marker (PatchWeightsTable's
    // fused-form gate)
    ctx.set_attr(task, "constantsFused", Attribute::Bool(true));
    Ok(())
}

/// `getCopyAndDeclareOpForFusion` (utils/constant_fusion.cpp:198-235):
/// the operand's defining Copy + the const at its input, walking
/// spilled Copies (`while (declareOp == nullptr)` :223-232). A
/// ShapeCast-defined operand declines (:204-208); a block-arg operand
/// declines (no defining Copy).
fn copy_and_declare(
    ctx: &mut IrContext,
    operand: ValueId,
    _what: &str,
) -> Result<Option<Piece>, PassError> {
    let mut v = operand;
    loop {
        // getCopyAndDeclareOpForFusion (utils/constant_fusion.cpp:198-
        // 235) leaves copyOp NULL for every non-Copy producer — a block
        // arg, a ShapeCast ("Don't fuse constants defined in ShapeCast
        // for now", :204-208), or any other op (the zdec2 pv conv's
        // ConcatView "activation tensor" weights) — and the caller's
        // matchFailed DECLINES the task (matchAndRewrite failure, the
        // op is left alone)
        let Some(def) = ctx.defining_op(v) else {
            return Ok(None);
        };
        let n = ctx.op(def).name.clone();
        if n.dialect == "VPUIP" && n.op == "ShapeCast" {
            return Ok(None);
        }
        if !(n.dialect == "VPUIP" && (n.op == "Copy" || n.op == "NNDMA")) {
            return Ok(None);
        }
        let input = ctx.op(def).operands[0];
        if let Some(decl) = ctx.defining_op(input) {
            if ctx.op(decl).name == OpName::new("const", "Declare") {
                let ty = ctx.value(ctx.op(decl).results[0]).ty.clone();
                // vpux::getTotalSize over the const's result: the type
                // size, EXCEPT a compression-carrying const (the
                // reference's sparsityCompression memref field —
                // PropagateSparsityCompression's product) sizes to the
                // ALLOC size: sum over OC of
                // align(alignment, ceil(numElems * elemBits / 8))
                let bytes = if let Some(n) = ctx
                    .get_attr(decl, "sparsity_compression_num_elems")
                    .and_then(|a| a.as_int_array())
                {
                    let alignment = ctx
                        .get_attr(decl, "sparsity_compression_alignment")
                        .and_then(|a| a.as_int())
                        .unwrap_or(16);
                    let bits = ty.elem_type.bit_width() as i64;
                    n.iter()
                        .map(|&e| {
                            let b = (e * bits + 7) / 8;
                            (b + alignment - 1) / alignment * alignment
                        })
                        .sum()
                } else {
                    ty.shape.total_size().unwrap_or(0) * (ty.elem_type.bit_width() as i64) / 8
                };
                return Ok(Some(Piece {
                    copy: def,
                    declare: decl,
                    bytes,
                }));
            }
        }
        // spilled: the next Copy up the chain — the reference breaks
        // the walk (declareOp stays null, the task declines) when the
        // next producer is neither a Copy nor a const
        if ctx.defining_op(input).is_none() {
            return Ok(None);
        }
        let next_name = ctx.op(ctx.defining_op(input).unwrap()).name.clone();
        if !(next_name.dialect == "VPUIP" && (next_name.op == "Copy" || next_name.op == "NNDMA")) {
            return Ok(None);
        }
        v = input;
    }
}

/// The task's operand slots (the operandSegmentSizes frame).
struct TaskSlots {
    #[allow(dead_code)]
    input: ValueId,
    weights: Option<ValueId>,
    weights_sparsity_map: Option<ValueId>,
    weight_table: Option<ValueId>,
}

fn task_operand_slots(ctx: &IrContext, task: OpId) -> TaskSlots {
    let seg = ctx
        .get_attr(task, "operandSegmentSizes")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let mut idx = 0usize;
    let mut slots = Vec::with_capacity(seg.len());
    for &s in &seg {
        let mut group = Vec::new();
        for _ in 0..s {
            group.push(ctx.op(task).operands[idx]);
            idx += 1;
        }
        slots.push(group);
    }
    let one = |i: usize| slots.get(i).and_then(|g| g.first().copied());
    // the frame order (into_frame): slot 0 input, slots 1/2 the input
    // sparsity map / SE table (absent), slot 3 weights, slot 4 the
    // weights sparsity map, slot 5 the weight table, slot 20 the
    // output buff
    TaskSlots {
        input: slots.first().and_then(|g| g.first().copied()).unwrap(),
        weights: one(3),
        weights_sparsity_map: one(4),
        weight_table: one(5),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_a_named_pass() {
        assert_eq!(FuseConstantsPass.name(), PASS);
    }
}
