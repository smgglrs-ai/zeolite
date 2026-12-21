//! IE.propagate-mem-permute-through-softmax —
//! dialect/IE/transforms/passes/propagate_mem_permute_through_softmax.cpp
//! (236 l), the second member of buildMemPermutePositioningPipeline
//! (IE/transforms/pipelines.cpp:312), which the NPU40XX DefaultHW path
//! reaches via buildOptimizeMemPermuteAndActivationChannelsExpandPipeline
//! (:261-268) right after convert-to-mem-permute + its canonicalizer.
//!
//! Two patterns, benefit-ordered (benefitHigh=3 / benefitLow=1,
//! utils/passes.cpp:17-19):
//! - SwapSoftmaxAndMemPermute (:29-96): SoftMax → MemPermute swaps when
//!   the softmax axis would land innermost after the permute (the SW
//!   kernel is more efficient with the axis in the last memory dim);
//! - InsertMemPermuteBeforeAndAfterSoftmax (:98-191): when the axis is
//!   NOT in the last memory dim, wrap the softmax in a
//!   MemPermute→SoftMax→MemPermute sandwich that puts it there.
//!
//! Driver: collectOpsAndApplyPatterns (walk_utils.cpp:52-63).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// utils/permute_utils.cpp:145-153 `applyPermutation(srcOrder, dstOrder)`:
/// the order whose dim at position i is srcOrder's dim at position
/// dstOrder.perm[i].
pub fn apply_permutation(src_order: &DimsOrder, perm_order: &DimsOrder) -> DimsOrder {
    let result: Vec<Dim> = perm_order
        .to_permutation()
        .iter()
        .map(|&p| src_order.dim_at(p.0 as usize).expect("dim_at"))
        .collect();
    DimsOrder::from_permutation(&result).expect("applyPermutation")
}

/// utils/permute_utils.hpp:16-31 `applyPerm(memShape, memPerm)` — the
/// permuted memory shape: outShape[i] = memShape[perm.dimAt(i)].
pub fn apply_perm_mem_shape(mem_shape: &[i64], mem_perm: &DimsOrder) -> Vec<i64> {
    (0..mem_shape.len())
        .map(|i| mem_shape[mem_perm.dim_at(i).unwrap().0 as usize])
        .collect()
}

/// softmax_utils.cpp:12-21 `isSoftMaxAxisInLastMemDim` — the softmax
/// axis sits at the last memory position of its input's order.
pub fn is_softmax_axis_in_last_mem_dim(ctx: &IrContext, op: OpId) -> bool {
    let input = ctx.op(op).operands[0];
    let ty = &ctx.value(input).ty;
    let rank = ty.shape.rank();
    let axis = ie::softmax_axis(ctx, op);
    let axis_mem_pos = ty.order.to_mem_dim(Dim(axis)).map(|m| m.0).unwrap_or(-1);
    axis_mem_pos == rank as i64 - 1
}

/// IE.MemPermuteOp::inferReturnTypeComponents (mem_permute.cpp:27-43 →
/// permute_infer.cpp `inferPermuteReturnTypeComponents`): outMemShape =
/// applyPerm(inMemShape, memPerm); outShape = dstOrder.toLogicalOrder.
pub fn mem_permute_result_type(
    in_ty: &crate::vpux::ir::types::NdType,
    dst_order: &DimsOrder,
    mem_perm: &DimsOrder,
) -> crate::vpux::ir::types::NdType {
    let out_mem = apply_perm_mem_shape(&in_ty.mem_shape(), mem_perm);
    let out_shape = dst_order.to_logical_order(&out_mem);
    crate::vpux::ir::types::NdType::new(out_shape, *dst_order, in_ty.elem_type, in_ty.mem_kind)
}

/// The MemPermute `mem_perm` attr (the "[a, b, c]" Opaque string) read
/// back as a DimsOrder (the same parse the wave-6 PermuteCast readers
/// use).
pub fn mem_permute_mem_perm(ctx: &IrContext, op: OpId) -> Option<DimsOrder> {
    parse_order_attr(ctx.get_attr(op, "mem_perm")?)
}

pub fn mem_permute_dst_order(ctx: &IrContext, op: OpId) -> Option<DimsOrder> {
    parse_order_attr(ctx.get_attr(op, "dst_order")?)
}

/// An order-carrying Opaque attr parsed back to a DimsOrder
/// ("NCHW" or "[0, 1, 2, 3]" forms).
pub fn parse_order_attr(a: &Attribute) -> Option<DimsOrder> {
    // the order rides as an Opaque print form ("NCHW" / "[0, 1, 2, 3]")
    // or a plain Str
    let s = match a {
        Attribute::Opaque(s) => s.as_str(),
        Attribute::Str(s) => s.as_str(),
        _ => return None,
    };
    if !s.starts_with('[') {
        return dims_order_from_name(s);
    }
    let nums: Vec<i64> = s
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    if nums.is_empty() {
        return None;
    }
    let perm: Vec<Dim> = nums.iter().map(|&n| Dim(n)).collect();
    DimsOrder::from_permutation(&perm).ok()
}

/// DimsOrder::fromName — the canonical spellings (dims_order.cpp:324+).
fn dims_order_from_name(name: &str) -> Option<DimsOrder> {
    use DimsOrder as D;
    let known = Some(match name {
        "C" => D::C,
        "NC" => D::NC,
        "CN" => D::CN,
        "CHW" => D::CHW,
        "HWC" => D::HWC,
        "HCW" => D::HCW,
        "WHC" => D::WHC,
        "CWH" => D::CWH,
        "NCHW" => D::NCHW,
        "NHWC" => D::NHWC,
        "NHCW" => D::NHCW,
        "NWHC" => D::NWHC,
        "NWCH" => D::NWCH,
        "NCWH" => D::NCWH,
        "WCHN" => D::WCHN,
        "WHNC" => D::WHNC,
        "HWCN" => D::HWCN,
        "HCNW" => D::HCNW,
        "HNWC" => D::HNWC,
        "CWNH" => D::CWNH,
        "CNHW" => D::CNHW,
        "CNWH" => D::CNWH,
        "CHWN" => D::CHWN,
        "HCWN" => D::HCWN,
        "NCDHW" => D::NCDHW,
        "NDHWC" => D::NDHWC,
        _ => return dims_order_from_letters(name),
    });
    known
}

/// The general letter-name fallback — the reference spells orders by
/// alias only (dims_order.cpp:24-67), but its OWN producers emit
/// unaliased codes printed as letters: the MatMulToNCE output
/// marshalling mem_perm is `DimsOrder::fromCode(0x13524)` with the
/// in-tree TODO alias "GCWNH" (convert_IE_to_VPU_NCE.cpp:355-357).
/// The letter→digit rule, derived from the alias table (each alias's
/// digit = the letter's 1-based rank among the name's letters in the
/// canonical dim-letter order G<N<C<D<H<W, G<O<I<Z<Y<X — the two
/// families never mix within a name): the name reads most-major to
/// most-minor, digit N sits at nibble (numDims-1-N)
/// (GNCHW=0x12345, GNHWC=0x12453, GCWNH=0x13524).
fn dims_order_from_letters(name: &str) -> Option<DimsOrder> {
    const LETTER_ORDER: &[u8] = b"GNCDHWOIZYX";
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 6 || !bytes.iter().all(|&c| LETTER_ORDER.contains(&c)) {
        return None;
    }
    // rank = 1-based position of the letter among the name's DISTINCT
    // letters, sorted by LETTER_ORDER
    let mut sorted = bytes.to_vec();
    sorted.sort_by_key(|&c| LETTER_ORDER.iter().position(|&l| l == c).unwrap());
    let rank = |c: u8| -> u64 { (sorted.iter().position(|&s| s == c).unwrap() + 1) as u64 };
    let n = bytes.len() as u64;
    let mut code: u64 = 0;
    for (i, &c) in bytes.iter().enumerate() {
        let nibble = n - 1 - i as u64;
        code |= rank(c) << (4 * nibble);
    }
    DimsOrder::from_code(code).ok()
}

/// The inverse of a memory permutation (mlir::inversePermutation on the
/// perm-order form): if perm[i] = p, inverse[p] = i.
fn inverse_perm(perm: &DimsOrder) -> DimsOrder {
    let n = perm.num_dims();
    let mut inv = vec![0u64; n];
    for i in 0..n {
        let d = perm.dim_at(i).unwrap().0 as usize;
        inv[d] = i as u64;
    }
    let dims: Vec<Dim> = inv.iter().map(|&x| Dim(x as i64)).collect();
    DimsOrder::from_permutation(&dims).expect("inversePermutation")
}

/// The "[a, b, ...]" attr-string form of a permutation order.
fn perm_attr_str(order: &DimsOrder) -> String {
    format!(
        "[{}]",
        order
            .to_permutation()
            .iter()
            .map(|d| d.0.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// createOrFold<IE::MemPermuteOp>(loc, input, dstOrder, memPerm) — the
/// create form (the fold's const branch is the canonicalizer's surface).
pub fn create_mem_permute(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: &DimsOrder,
    mem_perm: &DimsOrder,
) -> OpId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_ty = mem_permute_result_type(&in_ty, dst_order, mem_perm);
    let new = rw.create_before(
        anchor,
        OpName::new("IE", "MemPermute"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(new).loc = Some(loc.to_string());
    rw.ctx.set_attr(
        new,
        "dst_order",
        Attribute::Opaque(ie::order_attr_str(dst_order)),
    );
    rw.ctx
        .set_attr(new, "mem_perm", Attribute::Opaque(perm_attr_str(mem_perm)));
    new
}

// ---------------------------------------------------------------------------
// SwapSoftmaxAndMemPermute (:29-96)
// ---------------------------------------------------------------------------

struct SwapSoftmaxAndMemPermute;

impl RewritePattern for SwapSoftmaxAndMemPermute {
    fn name(&self) -> &'static str {
        "SwapSoftmaxAndMemPermute"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_softmax.cpp:29-96"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::SOFTMAX())
    }
    fn benefit(&self) -> u32 {
        3 // benefitHigh (utils/passes.cpp:19)
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::SOFTMAX() {
            return Ok(false);
        }
        let out = rw.ctx.op(op).results[0];
        let users = rw.ctx.users(out);
        if users.len() != 1 || rw.ctx.op(users[0]).name != OpName::new("IE", "MemPermute") {
            // memPermuteOp == nullptr || !hasOneUse
            return Ok(false);
        }
        let mp = users[0];
        let axis = ie::softmax_axis(rw.ctx, op);
        let mp_input = rw.ctx.op(mp).operands[0];
        let in_order = rw.ctx.value(mp_input).ty.order; // DimsOrder::fromValue(memPermute.getInput())
        let out_order = rw.ctx.value(rw.ctx.op(mp).results[0]).ty.order;

        // outMemOrder = applyPermutation(inOrder, fromAffineMap(memPerm))
        let Some(mem_perm) = mem_permute_mem_perm(rw.ctx, mp) else {
            return Ok(false);
        };
        let out_mem_order = apply_permutation(&in_order, &mem_perm);
        // permuteOutputInnerMostDim = the logical dim at the last memory
        // position of the permuted order
        let inner_most = out_mem_order
            .dim_at(out_mem_order.num_dims() - 1)
            .map(|d| d.0)
            .unwrap_or(-1);
        if axis != inner_most {
            return Ok(false);
        }

        // new MemPermute on the softmax INPUT (same dst_order + mem_perm),
        // at the MemPermute's loc
        let softmax_input = rw.ctx.op(op).operands[0];
        let mp_loc = rw.ctx.op(mp).loc.clone().unwrap_or_default();
        let new_mp = create_mem_permute(
            rw,
            op,
            &mp_loc,
            softmax_input,
            &mem_permute_dst_order(rw.ctx, mp).ok_or("MemPermute without dst_order")?,
            &mem_perm,
        );
        let new_mp_val = rw.ctx.op(new_mp).results[0];

        // new SoftMax replacing the MemPermute: axis = the logical dim at
        // the last memory position of outOrder; pad/elemtype/mask carried
        let optimal_axis = out_order
            .dim_at(out_order.num_dims() - 1)
            .map(|d| d.0)
            .unwrap_or(-1);
        let out_ty = rw.ctx.value(rw.ctx.op(mp).results[0]).ty.clone();
        let new_sm = rw.create_before(
            mp,
            OpName::new("IE", "SoftMax"),
            vec![new_mp_val],
            vec![out_ty],
        );
        rw.ctx.set_attr(
            new_sm,
            "axis",
            Attribute::Int {
                value: optimal_axis,
                width: 64,
            },
        );
        for attr in ["pad_size", "dst_elem_type", "mask_aware", "maskAware"] {
            if let Some(a) = rw.ctx.get_attr(op, attr).cloned() {
                rw.ctx.set_attr(new_sm, attr, a);
            }
        }
        // newSoftMaxOp->setLoc(softMaxOp->getLoc())
        let sm_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        rw.ctx.op_mut(new_sm).loc = Some(sm_loc);
        // changeDimsOrder(newSoftMaxOp, outOrder)
        let new_sm_val = rw.ctx.op(new_sm).results[0];
        ie::change_dims_order(rw.ctx, new_sm_val, out_order);

        // replaceOpWithNewOp(memPermuteOp, newSoftMax) + eraseOp(softMaxOp)
        rw.replace_op(mp, &[new_sm_val]);
        rw.erase_op(op);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// InsertMemPermuteBeforeAndAfterSoftmax (:98-191)
// ---------------------------------------------------------------------------

struct InsertMemPermuteBeforeAndAfterSoftmax;

impl RewritePattern for InsertMemPermuteBeforeAndAfterSoftmax {
    fn name(&self) -> &'static str {
        "InsertMemPermuteBeforeAndAfterSoftmax"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_softmax.cpp:98-191"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(ie::SOFTMAX())
    }
    fn benefit(&self) -> u32 {
        1 // benefitLow (utils/passes.cpp:17)
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != ie::SOFTMAX() {
            return Ok(false);
        }
        let orig_loc = rw.ctx.op(op).loc.clone().unwrap_or_default();
        let axis = ie::softmax_axis(rw.ctx, op);
        let input = rw.ctx.op(op).operands[0];
        let in_order = rw.ctx.value(input).ty.order;

        // :149 — already optimal, nothing to do
        if is_softmax_axis_in_last_mem_dim(rw.ctx, op) {
            return Ok(false);
        }

        // :151-158 — more than one non-MemPermute user of the softmax
        // output: skip (potential perf regression)
        let out = rw.ctx.op(op).results[0];
        let non_mem_permute_users = rw
            .ctx
            .users(out)
            .into_iter()
            .filter(|&u| rw.ctx.op(u).name != OpName::new("IE", "MemPermute"))
            .count();
        if non_mem_permute_users > 1 {
            return Ok(false);
        }

        // :160-175 calculateOptimalOrderMapForSoftmax: move the axis's
        // memory position to the innermost, keeping the others in order
        let size = in_order.num_dims();
        let mem_dim_ind = in_order.to_mem_dim(Dim(axis)).map(|m| m.0).unwrap_or(0);
        let mut perm_vec: Vec<Dim> = Vec::with_capacity(size);
        for i in 0..size {
            if i as i64 != mem_dim_ind {
                perm_vec.push(Dim(i as i64));
            }
        }
        perm_vec.push(Dim(mem_dim_ind));
        let perm_order = DimsOrder::from_permutation(&perm_vec).map_err(|e| e.to_string())?;
        let optimal_dst_order = apply_permutation(&in_order, &perm_order);

        // :177-180 — input MemPermute (loc "input_reorder")
        let input_perm = ie::get_permutation_from_orders(&in_order, &optimal_dst_order);
        let input_perm_order =
            DimsOrder::from_permutation(&input_perm.iter().map(|&p| Dim(p)).collect::<Vec<_>>())
                .map_err(|e| e.to_string())?;
        let input_mp = create_mem_permute(
            rw,
            op,
            &format!("{orig_loc}.input_reorder"),
            input,
            &optimal_dst_order,
            &input_perm_order,
        );
        let input_mp_val = rw.ctx.op(input_mp).results[0];

        // :182-186 — new SoftMax (same loc), optimal axis, order changed
        let optimal_axis = optimal_dst_order
            .dim_at(optimal_dst_order.num_dims() - 1)
            .map(|d| d.0)
            .unwrap_or(-1);
        let orig_out_ty = rw.ctx.value(out).ty.clone();
        let new_sm = rw.create_before(
            op,
            OpName::new("IE", "SoftMax"),
            vec![input_mp_val],
            vec![orig_out_ty.clone()],
        );
        rw.ctx.set_attr(
            new_sm,
            "axis",
            Attribute::Int {
                value: optimal_axis,
                width: 64,
            },
        );
        for attr in ["pad_size", "dst_elem_type", "mask_aware", "maskAware"] {
            if let Some(a) = rw.ctx.get_attr(op, attr).cloned() {
                rw.ctx.set_attr(new_sm, attr, a);
            }
        }
        rw.ctx.op_mut(new_sm).loc = Some(orig_loc.clone());
        let new_sm_val = rw.ctx.op(new_sm).results[0];
        ie::change_dims_order(rw.ctx, new_sm_val, optimal_dst_order);

        // :188-191 — output MemPermute (inverse perm, dst = the ORIGINAL
        // input order, loc "output_reorder"), replacing the softmax
        let output_perm = inverse_perm(&input_perm_order);
        let output_mp = create_mem_permute(
            rw,
            op,
            &format!("{orig_loc}.output_reorder"),
            new_sm_val,
            &in_order,
            &output_perm,
        );
        let output_mp_val = rw.ctx.op(output_mp).results[0];
        rw.replace_op(op, &[output_mp_val]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct PropagateMemPermuteThroughSoftMaxPass;

impl Pass for PropagateMemPermuteThroughSoftMaxPass {
    fn name(&self) -> &'static str {
        "IE.propagate-mem-permute-through-softmax"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/propagate_mem_permute_through_softmax.cpp:196-214"
    }
    fn run(&mut self, ctx: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        for body in crate::vpux::passes::ie::func_bodies(ctx) {
            let mut set = PatternSet::new();
            set.add(Box::new(SwapSoftmaxAndMemPermute));
            set.add(Box::new(InsertMemPermuteBeforeAndAfterSoftmax));
            crate::vpux::passes::drivers::collect_ops_and_apply_patterns(ctx, body, set).map_err(
                |e| PassError {
                    pass: "IE.propagate-mem-permute-through-softmax",
                    message: e,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>, order: DimsOrder) -> NdType {
        NdType::new(Shape(shape), order, ElemType::F16, MemoryKind::DDR)
    }

    fn build_func(ctx: &mut IrContext) -> crate::vpux::ir::BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn softmax(
        ctx: &mut IrContext,
        body: crate::vpux::ir::BlockId,
        input: ValueId,
        out_ty: NdType,
    ) -> OpId {
        let mut b = OpBuilder::new(ctx);
        let sm = b.create(
            OpName::new("IE", "SoftMax"),
            vec![input],
            vec![out_ty],
            body,
        );
        b.ctx().set_attr(
            sm,
            "axis",
            Attribute::Int {
                value: 1,
                width: 64,
            },
        );
        b.ctx().op_mut(sm).loc = Some("sm0".into());
        sm
    }

    /// :29-96 — SoftMax(axis=C) → MemPermute whose permuted order puts C
    /// innermost: the two swap (MemPermute first on the softmax input, the
    /// new SoftMax with the optimal axis replacing the MemPermute).
    #[test]
    fn swap_softmax_and_mem_permute_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg = ctx.add_block_arg(body, f16(vec![1, 8, 4, 4], DimsOrder::NCHW));
        let sm = softmax(&mut ctx, body, arg, f16(vec![1, 8, 4, 4], DimsOrder::NCHW));
        let sm_val = ctx.op(sm).results[0];
        // MemPermute NCHW -> NHWC with mem_perm [3,2,0,1]: out mem =
        // [in[3], in[2], in[0], in[1]] = [4,4,1,8], NHWC logical
        // [N=4,H=4,W=1,C=8]
        let mp_ty = f16(vec![4, 4, 1, 8], DimsOrder::NHWC);
        let _mp = {
            let mut b = OpBuilder::new(&mut ctx);
            let mp = b.create(
                OpName::new("IE", "MemPermute"),
                vec![sm_val],
                vec![mp_ty],
                body,
            );
            b.ctx()
                .set_attr(mp, "dst_order", Attribute::Opaque("NHWC".into()));
            b.ctx()
                .set_attr(mp, "mem_perm", Attribute::Opaque("[3, 2, 0, 1]".into()));
            b.ctx().op_mut(mp).loc = Some("mp0".into());
            let mv = b.ctx().op(mp).results[0];
            b.create(OpName::new("func", "return"), vec![mv], vec![], body);
            mp
        };
        PropagateMemPermuteThroughSoftMaxPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        // MemPermute first, then the swapped SoftMax (axis = the dim at
        // the last mem position of NHWC = W? no: outOrder NHWC's last
        // mem dim is C → optimal axis = 1)
        assert_eq!(names, vec!["IE.MemPermute", "IE.SoftMax", "func.return"]);
        let new_sm = ops[1];
        assert_eq!(
            ctx.get_attr(new_sm, "axis").and_then(|a| a.as_int()),
            Some(1)
        );
        assert_eq!(ctx.op(new_sm).loc.as_deref(), Some("sm0"));
        // the new softmax result carries the MemPermute's output order
        assert_eq!(
            ctx.value(ctx.op(new_sm).results[0]).ty.order,
            DimsOrder::NHWC
        );
        // the new MemPermute consumed the ORIGINAL softmax input
        assert_eq!(ctx.op(ops[0]).operands[0], arg);
    }

    /// :98-191 — a softmax whose axis is NOT in the last memory dim and
    /// has no MemPermute user: the sandwich fires (MemPermute before,
    /// optimal-axis SoftMax, inverse MemPermute after).
    #[test]
    fn insert_mem_permute_around_softmax_fires() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        // input [1,8,4,4] NCHW, axis 1 (C): mem pos 1, not last (3)
        let arg = ctx.add_block_arg(body, f16(vec![1, 8, 4, 4], DimsOrder::NCHW));
        let sm = softmax(&mut ctx, body, arg, f16(vec![1, 8, 4, 4], DimsOrder::NCHW));
        let sm_val = ctx.op(sm).results[0];
        {
            let mut b = OpBuilder::new(&mut ctx);
            b.create(OpName::new("func", "return"), vec![sm_val], vec![], body);
        }
        PropagateMemPermuteThroughSoftMaxPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(
            names,
            vec![
                "IE.MemPermute",
                "IE.SoftMax",
                "IE.MemPermute",
                "func.return"
            ]
        );
        let (in_mp, new_sm, out_mp) = (ops[0], ops[1], ops[2]);
        // the optimal order puts C innermost: input perm moves mem pos 1
        // last; the new softmax axis is the logical dim at the last mem
        // position of the optimal order = C = 1
        assert_eq!(
            ctx.get_attr(new_sm, "axis").and_then(|a| a.as_int()),
            Some(1)
        );
        // the output MemPermute restores the ORIGINAL input order (NCHW)
        assert_eq!(
            ctx.value(ctx.op(out_mp).results[0]).ty.order,
            DimsOrder::NCHW
        );
        assert_eq!(ctx.op(out_mp).loc.as_deref(), Some("sm0.output_reorder"));
        assert_eq!(ctx.op(in_mp).loc.as_deref(), Some("sm0.input_reorder"));
        // round-trip: the output shape equals the original softmax shape
        assert_eq!(
            ctx.value(ctx.op(out_mp).results[0]).ty.shape.raw(),
            vec![1, 8, 4, 4]
        );
    }

    /// :149 — the axis already in the last memory dim: no-op.
    #[test]
    fn insert_is_noop_when_axis_innermost() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        // NHWC input, axis 1 (C): C is the innermost mem dim of NHWC
        // (dims N=0,C=1,H=2,W=3; NHWC perm [N,H,W,C] puts C last)
        let arg = ctx.add_block_arg(body, f16(vec![1, 4, 4, 8], DimsOrder::NHWC));
        let sm = {
            let mut b = OpBuilder::new(&mut ctx);
            let sm = b.create(
                OpName::new("IE", "SoftMax"),
                vec![arg],
                vec![f16(vec![1, 4, 4, 8], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                sm,
                "axis",
                Attribute::Int {
                    value: 1,
                    width: 64,
                },
            );
            b.ctx().op_mut(sm).loc = Some("sm0".into());
            let sv = b.ctx().op(sm).results[0];
            b.create(OpName::new("func", "return"), vec![sv], vec![], body);
            sm
        };
        PropagateMemPermuteThroughSoftMaxPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        let names: Vec<String> = ops.iter().map(|&o| ctx.op(o).name.to_string()).collect();
        assert_eq!(names, vec!["IE.SoftMax", "func.return"]);
        assert_eq!(ctx.op(ops[0]).operands[0], ctx.op(sm).operands[0]);
    }
}
