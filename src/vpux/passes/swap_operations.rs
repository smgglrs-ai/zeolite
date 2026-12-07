//! SwapOperationsPass — 1:1 (corpus-scoped) from
//! `dialect/IE/transforms/rewriters/swap_operations.cpp`
//! (IE pipeline member 136, between the member-129 canonicalizer chain
//! and FuseScale/139 — NPU40XX/dialect/IE/transforms/pipelines.cpp).
//!
//! THE CORPUS CARRIER (dump-pinned, the full-pass refdump
//! zattn-gqa-rot.BEFORE.ir at ".*"): zattn-gqa-rot's seqlens chain.
//! ConvertShapeTo4D (member 128) 4D-ifies the past_seqlen Add with the
//! seqlens_k BLOCK-ARG target materialization at the BLOCK BEGIN (mlir
//! DialectConversion.cpp:62-69 computeInsertPoint — block args insert at
//! `insertBlock->begin()`), giving
//! `AffineReshape(seqlens_k)->[1,1,1,1] @ block-top; Add([1,1,1,1]x[1,1,1,1])`.
//! SwapWithBias<IE::AddOp> then swaps the single-value bias through the
//! AffineReshape (member 136):
//!   From: x -> AffineReshape -> Add(AR(x), const)
//!   To:   x -> Add(x, const') -> AffineReshape
//! so the [1] Add takes seqlens_k DIRECTLY (the member-139/232 dump
//! form: `Subtract_462_2 = Add(seqlens_k, const[1]) [1]` +
//! `Subtract_462_3 = AffineReshape -> [1,1,1,1]` AFTER it — the
//! wrap-entry op order's pastlen group).
//!
//! Scoped out with citations (no corpus reach — each a loud record):
//! - SwapWithActivation<Clamp> / SwapGeluExpand (:1251-1252): no
//!   Clamp/Gelu on the corpus at member 136;
//! - SwapWithBias<IE::ScaleShiftOp> (:1254): no ScaleShift (isValidBiasOp
//!   requires weights==nullptr — the corpus scaleshifts carry weights);
//! - SwapTanhSlice/SwapTanhShapeCast/SwapExpandQuantizeCast/
//!   SwapGatherQuantizeCast/SwapDequantMemPermute/
//!   SwapBatchedMemPermuteSlice/SwapAffineReshapeFakeQuantize
//!   (:1256-1262): no Tanh/Expand/Gather-quantize/MemPermute-slice/
//!   FakeQuantize chains on the corpus;
//! - the Concat-parent arm of SwapWithBias (:346-350): no corpus Add has
//!   a Concat activation parent.

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::DimsOrder;
use crate::vpux::ir::{InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers::apply_patterns_greedily;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

/// `IE::getConstParentOp` (dialect/IE/utils/const_attributes.cpp:52-61):
/// walk up through FakeQuantize/Transpose/Negative/Reshape/Broadcast/
/// AffineReshape definers; the terminal must be a const.Declare.
fn get_const_parent_op(ctx: &IrContext, input: ValueId) -> Option<OpId> {
    let mut parent = ctx.defining_op(input);
    while let Some(op) = parent {
        let name = ctx.op(op).name.clone();
        if matches!(
            (name.dialect.as_str(), name.op.as_str()),
            (
                "IE",
                "FakeQuantize"
                    | "Transpose"
                    | "Negative"
                    | "Reshape"
                    | "Broadcast"
                    | "AffineReshape"
            )
        ) {
            let next = ctx.op(op).operands.first().copied();
            parent = next.and_then(|v| ctx.defining_op(v));
        } else if name.dialect == "const" && name.op == "Declare" {
            return Some(op);
        } else {
            return None;
        }
    }
    None
}

/// `isSingleValueBias` (swap_operations.cpp:189-201): the bias input's
/// DIRECT definer is a const.Declare and its shape has no non-trivial
/// dim.
fn is_single_value_bias(ctx: &IrContext, input: ValueId) -> bool {
    let Some(def) = ctx.defining_op(input) else {
        return false;
    };
    if ctx.op(def).name != OpName::new("const", "Declare") {
        return false;
    }
    !ctx.value(input).ty.shape.raw().iter().any(|&d| d != 1)
}

/// `reshapeSingleValueConstant` (swap_operations.cpp:203-216):
/// createOrFold<IE::ReshapeOp>(constInput, [1 x numDims]) + the Reorder
/// when the orders differ.
fn reshape_single_value_constant(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    num_dims: usize,
    input: ValueId,
) -> Result<ValueId, String> {
    let shape = vec![1i64; num_dims];
    let reshaped = ie::create_or_fold_reshape(ctx, pos, loc, input, shape);
    // :212-215 — same DimsOrder (rank-1 all-trivial shapes share the
    // trivial order on this substrate; the corpus carrier is [1] <->
    // [1,1,1,1]) → no Reorder
    Ok(reshaped)
}

/// `SwapWithBias<IE::AddOp>` (swap_operations.cpp:269-417).
struct SwapAddWithBias;

impl RewritePattern for SwapAddWithBias {
    fn name(&self) -> &'static str {
        "SwapWithBias<Add>"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/swap_operations.cpp:269-417"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        // isValidBiasOp(IE::AddOp) (:258-260) — always true.
        let operands = rw.ctx.op(op).operands.clone();
        if operands.len() != 2 {
            return Ok(false);
        }
        // getActivationInput/getBiasInput (:234-245): the lhs is the
        // activation when it is NOT const-parented.
        let lhs_is_activation = get_const_parent_op(rw.ctx, operands[0]).is_none();
        let (activation, bias) = if lhs_is_activation {
            (operands[0], operands[1])
        } else {
            (operands[1], operands[0])
        };
        // :297-301 — don't swap eltwise (both inputs const-parented).
        if get_const_parent_op(rw.ctx, bias).is_none() {
            return Ok(false);
        }
        let Some(parent) = rw.ctx.defining_op(activation) else {
            return Ok(false);
        };
        let parent_name = rw.ctx.op(parent).name.clone();
        // :329-350 — only AffineReshape/Reshape/Transpose parents (the
        // Concat + single-value-bias arm has no corpus reach).
        if !matches!(
            (parent_name.dialect.as_str(), parent_name.op.as_str()),
            ("IE", "AffineReshape" | "Reshape" | "Transpose")
        ) {
            return Ok(false);
        }
        // :318-323 — one use (ElemTypeInfoOpInterface is the AR/Reshape/
        // Transpose view set on this substrate).
        if rw.ctx.users(activation).len() != 1 {
            return Ok(false);
        }
        let parent_input = rw.ctx.op(parent).operands[0];
        let single_value_bias = is_single_value_bias(rw.ctx, bias);
        // (:341-353) — the non-single-value path needs parent rank 4 +
        // checkOrderCompatible. MILE-3 DSIE2: the LLM graph's
        // per-channel biases (the ov_ext linear Add chains) reach it.
        if !single_value_bias {
            let parent_input_rank = rw.ctx.value(parent_input).ty.shape.raw().len();
            if parent_input_rank != 4 {
                return Ok(false);
            }
            let orig_order = rw.ctx.value(activation).ty.order;
            let parent_order = rw.ctx.value(parent_input).ty.order;
            if !check_order_compatible(rw.ctx, op, orig_order, parent_order) {
                return Ok(false);
            }
        }
        // rewriter.setInsertionPointAfter(origOp) (:375) — the new ops
        // land right AFTER the swapped Add, stacking FORWARD (mlir's
        // insertion point is a fixed iterator; each create inserts at
        // it, after the previous one). Chained After-anchors give the
        // same order on this substrate.
        let add_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let parent_loc = rw.ctx.op(parent).loc.clone().unwrap_or_default();
        // Create the new Add for the parent's (single) input operand
        // (:376-397 — the loop over parentOp operands; the view parents
        // carry one).
        let operand_shape = rw.ctx.value(parent_input).ty.shape.raw().to_vec();
        let new_const = if single_value_bias {
            reshape_single_value_constant(
                rw.ctx,
                InsertPos::After(op),
                &ie::take_op_loc(rw.ctx, op, "reshape_in_0"),
                operand_shape.len(),
                bias,
            )?
        } else {
            // alignConstant (swap_operations.cpp:86-186) — None is the
            // reference's "fails to align constant" decline
            match align_constant(rw.ctx, InsertPos::After(op), parent, bias)? {
                Some(v) => v,
                None => return Ok(false),
            }
        };
        // the reshaped const may have folded into its producer (no new
        // op) — the Add stacks after whichever op now defines it
        let const_anchor = rw.ctx.defining_op(new_const).unwrap_or(op);
        let new_add = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("IE", "Add"),
            vec![parent_input, new_const],
            vec![rw.ctx.value(parent_input).ty.clone()],
            Some(ie::take_op_loc(rw.ctx, op, "add_0")),
            InsertPos::After(const_anchor),
        );
        rw.ctx.set_attr(
            new_add,
            "auto_broadcast",
            crate::vpux::ir::Attribute::Opaque("NUMPY".into()),
        );
        let new_add_out = rw.ctx.op(new_add).results[0];
        // Clone the parent view op over the new Add (:399-409 — the
        // element type / DimsOrder juggling is identity on the corpus
        // carrier: same elem type, rank-1 <-> rank-4 trivial orders).
        let out_ty = rw.ctx.value(activation).ty.clone();
        let cloned = crate::vpux::ir::create_op_at(
            rw.ctx,
            parent_name.clone(),
            vec![new_add_out],
            vec![out_ty],
            Some(parent_loc),
            InsertPos::After(new_add),
        );
        // carry the view op's shape payload (shape_value / order)
        for key in ["shape", "shape_value", "dim_mapping", "order"] {
            if let Some(a) = rw.ctx.get_attr(parent, key).cloned() {
                rw.ctx.set_attr(cloned, key, a);
            }
        }
        let _ = add_loc;
        let cloned_out = rw.ctx.op(cloned).results[0];
        // replaceOp(origOp, newParentOp) — the old Add and (dead) parent
        // view die.
        let old_out = rw.ctx.op(op).results[0];
        rw.ctx.replace_all_uses_with(old_out, cloned_out);
        rw.erase_op(op);
        Ok(true)
    }
}

/// checkOrderCompatible (swap_operations.cpp:43-77): when the orders
/// differ, the op's LayoutInfoOpInterface must accept the parent's
/// order on input 0 and propagate it to the output (the IE-dialect SW
/// model — the Hw.sw branch of the substrate's table).
fn check_order_compatible(
    ctx: &IrContext,
    op: OpId,
    orig_order: DimsOrder,
    parent_order: DimsOrder,
) -> bool {
    if orig_order == parent_order {
        return true;
    }
    if parent_order.num_dims() != orig_order.num_dims() {
        return false;
    }
    let Some(model) = crate::vpux::dialect::layout_info::ie_op_layout_model(&ctx.op(op).name)
    else {
        return false;
    };
    let sw_model = match model {
        crate::vpux::dialect::layout_info::OpLayoutModel::Static(m) => m,
        crate::vpux::dialect::layout_info::OpLayoutModel::Hw { sw: Some(m), .. } => m,
        _ => return false,
    };
    let mut info = crate::vpux::dialect::layout_info::LayerLayoutInfo::of(ctx, op);
    if info.set_input(0, parent_order).is_err() {
        return false;
    }
    if sw_model.infer(&mut info).is_err() {
        return false;
    }
    info.get_input(0) == parent_order && info.get_output(0) == parent_order
}

/// alignConstant (swap_operations.cpp:86-186) — the non-single-value
/// bias re-alignment. Returns None for the reference's "cannot align"
/// decline.
fn align_constant(
    ctx: &mut IrContext,
    pos: InsertPos,
    parent: OpId,
    const_input: ValueId,
) -> Result<Option<ValueId>, String> {
    let parent_name = ctx.op(parent).name.clone();
    if parent_name == OpName::new("IE", "Transpose") {
        // (:177-185) — the inverse-order Transpose of the const
        let order = ie::transpose_order(ctx, parent)
            .ok_or_else(|| "Transpose parent without order".to_string())?;
        // deduceInverseOrder: the inverse permutation
        let mut inv = vec![0i64; order.len()];
        for (i, &p) in order.iter().enumerate() {
            inv[p as usize] = i as i64;
        }
        let in_ty = ctx.value(const_input).ty.clone();
        let out_shape: Vec<i64> = inv.iter().map(|&p| in_ty.shape.raw()[p as usize]).collect();
        let out_ty = crate::vpux::ir::types::NdType::new(
            crate::vpux::ir::types::Shape(out_shape),
            DimsOrder::from_num_dims(inv.len()),
            in_ty.elem_type,
            in_ty.mem_kind,
        );
        let transpose = crate::vpux::ir::create_op_at(
            ctx,
            OpName::new("IE", "Transpose"),
            vec![const_input],
            vec![out_ty],
            Some(ie::take_op_loc(ctx, parent, "transpose_cst")),
            pos,
        );
        ctx.set_attr(
            transpose,
            "order",
            crate::vpux::ir::Attribute::IntArray(inv),
        );
        return Ok(Some(ctx.op(transpose).results[0]));
    }
    if parent_name != OpName::new("IE", "AffineReshape")
        && parent_name != OpName::new("IE", "Reshape")
    {
        // VPUX_THROW in the reference — loud
        return Err(format!(
            "SwapWithBias alignConstant: unsupported parent '{}' (swap_operations.cpp:184)",
            parent_name
        ));
    }
    // (:89-166) — the Reshape/AffineReshape arm
    let const_input_shape = ctx.value(const_input).ty.shape.raw().to_vec();
    let parent_input = ctx.op(parent).operands[0];
    let parent_input_shape = ctx.value(parent_input).ty.shape.raw().to_vec();
    // isSplatConst — the splat check gates the AR backtrace
    let const_decl = ctx
        .defining_op(const_input)
        .filter(|&d| ctx.op(d).name == OpName::new("const", "Declare"));
    let is_splat_const = const_decl
        .map(|d| {
            ctx.get_attr(d, "content_bytes")
                .map(|b| match b.as_byte_slice() {
                    Some(bytes) => {
                        let ty = &ctx.value(ctx.op(d).results[0]).ty;
                        let elems = ty.shape.total_size().unwrap_or(1).max(1) as usize;
                        if elems == 0 || bytes.is_empty() || bytes.len() % elems != 0 {
                            return true;
                        }
                        let per = bytes.len() / elems;
                        bytes.chunks(per).all(|c| c == &bytes[..per])
                    }
                    None => true,
                })
                .unwrap_or(true)
        })
        .unwrap_or(false);
    if parent_name == OpName::new("IE", "AffineReshape") && !is_splat_const {
        // (:97-151) — the bias non-trivial dim must map back to the
        // parent's C dim (the whole mapped group carries the bias)
        let mut const_non_trivial_dim = 1i64;
        for (d, &s) in const_input_shape.iter().enumerate() {
            if s > 1 {
                const_non_trivial_dim = d as i64;
                break;
            }
        }
        let non_trivial_size = const_input_shape[const_non_trivial_dim as usize];
        let output_shape = ctx.value(ctx.op(parent).results[0]).ty.shape.raw().to_vec();
        let dim_mapping = ie::ar_dim_mapping(ctx, parent)?;
        let mut candidates: Vec<i64> = Vec::new();
        for (in_dim, group) in dim_mapping.iter().enumerate() {
            let mut maps_to_bias = false;
            let mut siblings_trivial = true;
            for &out_dim in group {
                if out_dim == const_non_trivial_dim {
                    maps_to_bias = true;
                } else if output_shape.get(out_dim as usize).copied().unwrap_or(1) > 1 {
                    siblings_trivial = false;
                }
            }
            if maps_to_bias
                && siblings_trivial
                && parent_input_shape.get(in_dim).copied().unwrap_or(0) == non_trivial_size
            {
                candidates.push(in_dim as i64);
            }
        }
        if candidates.len() != 1 || candidates[0] != 1 {
            return Ok(None);
        }
    }
    // (:153-176) — the size gate + the C-aligned reshape/reorder
    let parent_input_dim_c = parent_input_shape[1];
    if const_input_shape.iter().product::<i64>() != parent_input_dim_c {
        // the splat-float re-shape arm (:156-168)
        if let Some(decl) = const_decl {
            if is_splat_const {
                let ty = ctx.value(const_input).ty.clone();
                if matches!(
                    ty.elem_type,
                    crate::vpux::ir::types::ElemType::F16
                        | crate::vpux::ir::types::ElemType::F32
                        | crate::vpux::ir::types::ElemType::BF16
                        | crate::vpux::ir::types::ElemType::F64
                ) {
                    // the splat value at the const's own element width
                    let Some(bytes) = ctx
                        .get_attr(decl, "content_bytes")
                        .and_then(|a| a.as_byte_arc())
                    else {
                        return Ok(None);
                    };
                    let elems = ty.shape.total_size().unwrap_or(1).max(1) as usize;
                    let per = if bytes.len() % elems == 0 {
                        bytes.len() / elems
                    } else {
                        return Ok(None);
                    };
                    let mut new_shape = vec![1i64; const_input_shape.len()];
                    new_shape[1] = parent_input_dim_c;
                    let n = parent_input_dim_c as usize;
                    let mut new_bytes = Vec::with_capacity(per * n);
                    for _ in 0..n {
                        new_bytes.extend_from_slice(&bytes[..per]);
                    }
                    let new_ty = crate::vpux::ir::types::NdType::new(
                        crate::vpux::ir::types::Shape(new_shape),
                        DimsOrder::from_num_dims(const_input_shape.len()),
                        ty.elem_type,
                        ty.mem_kind,
                    );
                    let new_const = crate::vpux::ir::create_op_at(
                        ctx,
                        OpName::new("const", "Declare"),
                        vec![],
                        vec![new_ty],
                        Some(ie::take_op_loc(ctx, parent, "splt_cst")),
                        pos,
                    );
                    ctx.set_attr(
                        new_const,
                        "content_bytes",
                        crate::vpux::ir::Attribute::Bytes(new_bytes.into()),
                    );
                    ie::propagate_storage_elem(ctx, new_const, decl);
                    return Ok(Some(ctx.op(new_const).results[0]));
                }
            }
        }
        return Ok(None);
    }
    let mut const_shape = vec![1i64; const_input_shape.len()];
    const_shape[1] = parent_input_dim_c;
    let const_reshape = ie::create_or_fold_reshape(
        ctx,
        pos,
        &ie::take_op_loc(ctx, parent, "reshape_cst"),
        const_input,
        const_shape,
    );
    // (:169-176) — the Reorder when the orders differ
    let out_order = ctx.value(const_reshape).ty.order;
    let in_order = ctx.value(parent_input).ty.order;
    if out_order == in_order {
        Ok(Some(const_reshape))
    } else {
        let op = ie::create_reorder(
            ctx,
            pos,
            &ie::append_loc_str(&ie::take_op_loc(ctx, parent, "reshape_cst"), "reorder_cst"),
            const_reshape,
            in_order,
        );
        Ok(Some(ctx.op(op).results[0]))
    }
}

/// SwapOperationsPass (swap_operations.cpp:1244-1266): the greedy
/// pattern set — SwapWithBias<Add> plus AffineReshapeOp's
/// canonicalization patterns (appended at :1263; the substrate runs
/// them as the canonicalizer's own set — the greedy driver's fold
/// surface applies try_fold).
pub struct SwapOperationsPass;

impl Pass for SwapOperationsPass {
    fn name(&self) -> &'static str {
        "IE.swap-operations"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/rewriters/swap_operations.cpp:1244-1266 (via NPU40XX/dialect/IE/transforms/pipelines.cpp:136)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(SwapAddWithBias));
            apply_patterns_greedily(module, body, set, 10).map_err(|e| PassError {
                pass: "IE.swap-operations",
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{Attribute, OpBuilder};

    fn si32(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::I32,
            MemoryKind::DDR,
        )
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn const_si32(
        ctx: &mut IrContext,
        block: crate::vpux::ir::BlockId,
        shape: Vec<i64>,
        value: i32,
    ) -> ValueId {
        let mut b = OpBuilder::new(ctx);
        let bytes = value.to_le_bytes().to_vec();
        let c = b.create(
            OpName::new("const", "Declare"),
            vec![],
            vec![si32(shape)],
            block,
        );
        b.ctx()
            .set_attr(c, "content_bytes", Attribute::Bytes(bytes.into()));
        b.ctx().op(c).results[0]
    }

    /// The corpus carrier: Add(AffineReshape(block-arg), single-value
    /// const) swaps to Add(block-arg, reshaped const) + the AR after
    /// (swap_operations.cpp:329-417).
    #[test]
    fn swap_add_with_bias_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, si32(vec![1]));
        let cst = const_si32(&mut ctx, body, vec![1, 1, 1, 1], -3);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ar = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![arg],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 1, 1, 1]));
            b.ctx()
                .set_attr(ar, "dim_mapping", Attribute::Opaque("[[0,1,2,3]]".into()));
            let arv = b.ctx().op(ar).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![arv, cst],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            let addv = b.ctx().op(add).results[0];
            b.create(OpName::new("func", "return"), vec![addv], vec![], body);
        }
        SwapOperationsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // [const', Add(arg, const'), AffineReshape, return] — the old
        // Add + the const-side reshaped const replace the AR-first form
        assert_eq!(
            names,
            vec!["const.Declare", "IE.Add", "IE.AffineReshape", "func.return"]
        );
        // the new Add takes the BLOCK ARG directly at [1]
        let add = ops[1];
        assert_eq!(ctx.op(add).operands.len(), 2);
        let in0 = ctx.op(add).operands[0];
        assert!(matches!(
            ctx.defining_op(in0),
            None // the block arg has no defining op
        ));
        assert_eq!(ctx.value(ctx.op(add).results[0]).ty.shape.raw(), &[1]);
        // the cloned AR follows with the [1,1,1,1] type
        assert_eq!(
            ctx.value(ctx.op(ops[2]).results[0]).ty.shape.raw(),
            &[1, 1, 1, 1]
        );
    }

    /// :318-323 — a parent view with more than one use declines.
    #[test]
    fn swap_declines_multi_use_parent() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, si32(vec![1]));
        let cst = const_si32(&mut ctx, body, vec![1, 1, 1, 1], -3);
        {
            let mut b = OpBuilder::new(&mut ctx);
            let ar = b.create(
                OpName::new("IE", "AffineReshape"),
                vec![arg],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(ar, "shape_value", Attribute::IntArray(vec![1, 1, 1, 1]));
            let arv = b.ctx().op(ar).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![arv, cst],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
            // a SECOND user of the AR (non-identity order — the greedy
            // driver's fold surface removes identity transposes)
            let t = b.create(
                OpName::new("IE", "Transpose"),
                vec![arv],
                vec![si32(vec![1, 1, 1, 1])],
                body,
            );
            b.ctx()
                .set_attr(t, "order", Attribute::IntArray(vec![0, 2, 1, 3]));
            let addv = b.ctx().op(add).results[0];
            let tv = b.ctx().op(t).results[0];
            b.create(OpName::new("func", "return"), vec![addv, tv], vec![], body);
        }
        SwapOperationsPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "const.Declare",
                "IE.AffineReshape",
                "IE.Add",
                "IE.Transpose",
                "func.return"
            ]
        );
    }
}
