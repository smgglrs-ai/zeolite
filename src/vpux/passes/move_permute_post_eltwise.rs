//! IE.move-permute-post-eltwise 1:1
//! (dialect/IE/transforms/passes/move_permute_post_eltwise.cpp, 914 l —
//! MemPermutePositioning:5, pipelines.cpp:315, option default TRUE).
//!
//! THE PATTERN (PermuteEltwiseRewriter, :101-665): an NCE eltwise
//! (Add/Multiply/Subtract/GroupConvolution/AvgPool) whose every input
//! is dominated by a MemPermute/PermuteQuantize (through single-branch
//! QuantizeCast/ShapeCast chains) gets the permutes moved BELOW it:
//!
//!```text
//!  Permute      Permute
//!     |          |
//! (QuantizeCast) (QuantizeCast)
//!      \        /
//!        Eltwise
//!           |
//!     (QuantizeCast)
//!          ...
//!```
//! becomes PermuteCast → ShapeCast → (QuantizeCast) → Eltwise →
//! (QuantizeCast) → ShapeCast → PermuteCast → Permute. The eltwise then
//! runs in the permutes' INPUT layout (NHWC DPU form) and the permute
//! fuses into the eltwise ODU downstream.
//!
//! The second rewriter (PermuteEltwiseDiffLayoutRewriter :684-871)
//! handles the two-inputs-DIFFERENT-layouts Add: the non-NCE side is
//! re-routed through a metadata-only PermuteCast and the NCE side's
//! pure-view/permute chain is REPLAYED on the sum.
//!
//! DSIE WALK STATE (mile-11): the reference fires here (:315, +142 PC,
//! +137 SC, −85 PQ — probe-mp11 section 2/3); OUR walk carries 112 MPs
//! at member 191 whose users are all AffineReshape/Reshape (the MP
//! audit) — the pass is a population-gated NO-FIRE on our composition
//! today (recorded; the entry-pool divergence is the (j.16) owner map).
//! The unit tests pin the semantics from the reference's own lit table
//! (tests/lit/NPU/dialect/IE/passes/move_permute_post_eltwise.mlir).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{Dim, DimsOrder, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::propagate_mem_permute_through_softmax::{
    create_mem_permute, mem_permute_dst_order, mem_permute_mem_perm, mem_permute_result_type,
};
use crate::vpux::passes::{Pass, PassContext, PassError};

/// The recorded scoped gaps (the forms the corpus does not carry at
/// this position — the walk evidence above).
pub const MOVE_PERMUTE_POST_ELTWISE_GAPS: &[&str] = &[
    "PermuteEltwiseRewriter<SubtractOp> (no Subtract-with-permute-inputs form at :315 on this corpus)",
    "PermuteEltwiseDiffLayoutRewriter (no different-layout Add pair — both permute inputs share NHWC)",
];

// ---------------------------------------------------------------------------
// The shared helpers
// ---------------------------------------------------------------------------

/// VPU::hasMultiBranches (dialect/VPU/utils/generate_tiling.cpp:256-277)
/// — more than one result, or the single result read by more than one
/// DISTINCT user op.
pub fn has_multi_branches(ctx: &IrContext, op: Option<OpId>) -> bool {
    let Some(op) = op else {
        return false;
    };
    let od = ctx.op(op);
    if od.results.len() != 1 {
        return true;
    }
    let users = ctx.users(od.results[0]);
    if users.len() <= 1 {
        // one user — or zero (use_empty → false, :271-273)
        return false;
    }
    // :275-280 — multiple DISTINCT user ops (an op reading the value
    // twice is one user)
    let first = users[0];
    users.iter().any(|&u| u != first)
}

/// :107-123 `getMappedShape` — the shape the eltwise must run in: the
/// source shape re-expressed in the (result ∘ memPerm) layout, with no
/// data movement. resultShape[resultPerm[d]] = source[sourcePerm[d]],
/// then mappedShape[memPerm[d]] = resultShape[resultPerm[d]].
fn get_mapped_shape(
    source_layout: &DimsOrder,
    result_layout: &DimsOrder,
    mem_perm_layout: &DimsOrder,
    source_shape: &[i64],
) -> Vec<i64> {
    let rank = source_shape.len();
    let mut result_shape = vec![1i64; rank];
    let mut mapped_shape = vec![1i64; rank];
    let source_perm = source_layout.to_permutation();
    let result_perm = result_layout.to_permutation();
    let mem_perm = mem_perm_layout.to_permutation();
    for d in 0..rank {
        result_shape[result_perm[d].0 as usize] = source_shape[source_perm[d].0 as usize];
    }
    for d in 0..rank {
        mapped_shape[mem_perm[d].0 as usize] = result_shape[result_perm[d].0 as usize];
    }
    mapped_shape
}

/// :125-171 `getEltwiseInputPermute` — the MemPermute/PermuteQuantize
/// dominating an eltwise input, walking up through single-branch
/// QuantizeCast/ShapeCast chains. Declines the MP whose grandparent MP
/// carries the SAME dst_order (the canonicalizer folds that pair) and
/// the padded PermuteQuantize.
fn get_eltwise_input_permute(ctx: &IrContext, eltwise_input: ValueId) -> Option<OpId> {
    let mut parent_op = ctx.defining_op(eltwise_input);
    while let Some(parent) = parent_op {
        let name = ctx.op(parent).name.op.as_str();
        if name == "MemPermute" {
            // :132-141 — a MemPermute over another MemPermute with the
            // same dst_order: the canonicalizer takes care of both
            let grand = ctx.defining_op(ctx.op(parent).operands[0]);
            if let Some(g) = grand {
                if ctx.op(g).name.op == "MemPermute" {
                    let a = ctx.get_attr(parent, "dst_order").cloned();
                    let b = ctx.get_attr(g, "dst_order").cloned();
                    if a.is_some() && a == b {
                        return None;
                    }
                }
            }
            return Some(parent);
        } else if name == "PermuteQuantize" {
            // :143-164 — the same grandparent gate for PermuteQuantize
            let grand = ctx.defining_op(ctx.op(parent).operands[0]);
            if let Some(g) = grand {
                if ctx.op(g).name.op == "PermuteQuantize" {
                    let a = ctx.get_attr(parent, "dst_order").cloned();
                    let b = ctx.get_attr(g, "dst_order").cloned();
                    if a.is_some() && a == b {
                        return None;
                    }
                }
            }
            // :158-166 — a PermuteQuantize that also pads for the next
            // NCE eltwise is NOT moved
            let zero = |key: &str| match ctx.get_attr(parent, key) {
                Some(Attribute::IntArray(v)) => v.iter().all(|&x| x == 0),
                _ => true,
            };
            if !(zero("pads_begin") && zero("pads_end")) {
                return None;
            }
            return Some(parent);
        } else if name == "QuantizeCast" {
            if has_multi_branches(ctx, Some(parent)) {
                return None;
            }
            parent_op = ctx.defining_op(ctx.op(parent).operands[0]);
        } else if name == "ShapeCast" {
            if has_multi_branches(ctx, Some(parent)) {
                return None;
            }
            parent_op = ctx.defining_op(ctx.op(parent).operands[0]);
        } else {
            return None;
        }
    }
    None
}

/// :173-186 `getPermutesToMove` — the deduplicated 1-or-2 permute set.
fn get_permutes_to_move(permutes: &[Option<OpId>]) -> Vec<OpId> {
    // the caller guarantees all inputs are permutes (allInputsArePermutes)
    let perms: Vec<OpId> = permutes.iter().flatten().copied().collect();
    if perms.len() == 1 {
        return vec![perms[0]];
    }
    if perms.len() == 2 {
        if perms[0] == perms[1] {
            return vec![perms[0]];
        }
        return vec![perms[0], perms[1]];
    }
    // VPUX_THROW — unreachable on the registered rewriters (numInputs
    // 1 or 2)
    vec![]
}

/// :188-190 `isSplatConstant` — the const's content is a splat. The
/// reference resolves `ContentAttr::isSplat()` via
/// `inferFinalTypeAndSplat` (content.cpp:625-643): the BASE buffer's
/// splatness — checked at the base content's element width, byte-wise
/// (SplatnessCache::detectSplatManually over the DenseResource blob) —
/// propagated through the transformation chain, where every transform
/// the folded-const waves produce PRESERVES splatness (ReorderAttr,
/// BroadcastAttr, CastElemTypeAttr, AffineReshapeAttr all return
/// `inputIsSplat` from inferOutputSplat). The substrate's folded consts
/// carry the raw byte window in `content_bytes` at the SOURCE element
/// width (`storage_elem`; the moveBuffer model, ie.rs:756-771) with the
/// declared type already re-typed — so the splat check runs at the
/// STORAGE width, not the declared width. Checking at the declared
/// width read the f32 window as 2-byte groups (alternating halfwords
/// of one f32 scale) and declined every re-typed splat const — the
/// mile-18 28-class root: our 207 never fired on the scale_query
/// GroupConvolution (verifyGroupConv's all-of-splat gate), so the qk
/// chain never got the reference's dim-major re-expression.
fn is_splat_constant(ctx: &IrContext, op: OpId) -> bool {
    if ctx.op(op).name != OpName::new("const", "Declare") {
        return false;
    }
    let Some(b) = ctx
        .get_attr(op, "content_bytes")
        .and_then(|a| a.as_byte_slice())
    else {
        // a content attr without a materialized window — the symbolic
        // const form: not provably splat, decline (the reference's own
        // isSplat on a ContentAttr resolves the transform chain)
        return false;
    };
    if b.is_empty() {
        return true;
    }
    // the splat-check element width: the storage element the bytes are
    // actually stored in (the base content's width), else the declared
    let storage = crate::vpux::dialect::ie::storage_elem_of(ctx, op)
        .unwrap_or(ctx.value(ctx.op(op).results[0]).ty.elem_type);
    let elem_bytes = (storage.bit_width() as usize).div_ceil(8).max(1);
    if b.len() < elem_bytes {
        return true;
    }
    let (first, rest) = b.split_at(elem_bytes);
    rest.chunks(elem_bytes).all(|c| c == first)
}

/// :55-79 `isEltwiseGroupConvolution` — the 1x1, stride-1, no-pad,
/// no-dilation GroupConvolution (the NCE eltwise-equivalent form).
fn is_eltwise_group_convolution(ctx: &IrContext, op: OpId) -> bool {
    let filter = ctx.op(op).operands[1];
    let f_shape = ctx.value(filter).ty.shape.raw().to_vec();
    // Dims4D::Filter::KX=3, KY=2 (the [OC, IC, KY, KX] filter layout)
    if f_shape.len() != 4 || f_shape[2] != 1 || f_shape[3] != 1 {
        return false;
    }
    let any_large = |key: &str| match ctx.get_attr(op, key) {
        Some(Attribute::IntArray(v)) => v.iter().any(|&x| x != 1),
        _ => false,
    };
    let any_pad = |key: &str| match ctx.get_attr(op, key) {
        Some(Attribute::IntArray(v)) => v.iter().any(|&x| x != 0),
        _ => false,
    };
    !any_large("strides")
        && !any_large("dilations")
        && !any_pad("pads_begin")
        && !any_pad("pads_end")
}

/// pooling_utils.hpp:19-40 `isEltwisePooling` — 1x1 kernel, stride 1,
/// no pads (the pooling the rewriter treats as an eltwise).
fn is_eltwise_pooling(ctx: &IrContext, op: OpId) -> bool {
    let all = |key: &str, f: &dyn Fn(i64) -> bool| match ctx.get_attr(op, key) {
        Some(Attribute::IntArray(v)) => v.iter().all(|&x| f(x)),
        _ => false,
    };
    all("kernel", &|x| x == 1)
        && all("strides", &|x| x == 1)
        && all("pads_begin", &|x| x == 0)
        && all("pads_end", &|x| x == 0)
}

/// :203-228 `isBeneficialToMovePermute` — decline when the permute's
/// input layer could absorb the permutation itself (the AvgPool
/// fan-out comment at :188-201): a single-input eltwise whose permute
/// is multi-use and whose producer implements LayerWithPermute.
fn is_beneficial_to_move_permute(ctx: &IrContext, eltwise_op: OpId) -> bool {
    let od = ctx.op(eltwise_op);
    if od.operands.len() > 1 {
        return true;
    }
    let Some(permute_op) = ctx.defining_op(od.operands[0]) else {
        return true;
    };
    if ctx.users(ctx.op(permute_op).results[0]).len() <= 1 {
        return true;
    }
    let Some(permute_input_op) = ctx.defining_op(ctx.op(permute_op).operands[0]) else {
        return true;
    };
    // LayerWithPermuteInterface on the producer: the NCE classes the
    // 40XX registry covers (layer_permute_ie.cpp) — Convolution,
    // GroupConvolution, MaxPool, AvgPool, Add
    let p_name = ctx.op(permute_input_op).name.op.as_str();
    if !matches!(
        p_name,
        "Convolution" | "GroupConvolution" | "MaxPool" | "MaxPool8" | "AvgPool" | "Add"
    ) {
        return true;
    }
    !crate::vpux::passes::mem_permute_processing::vpu_is_supported_permutation(
        ctx,
        permute_input_op,
        permute_op,
    )
}

/// The eltwise-trait verify callback form (safeRunOnFunc :880-903):
/// which registered rewriter a root op belongs to.
#[derive(Clone, Copy, PartialEq)]
enum EltwiseKind {
    Add,
    Multiply,
    Subtract,
    GroupConvolution,
    AvgPool,
}

impl EltwiseKind {
    fn op_name(&self) -> OpName {
        OpName::new(
            "IE",
            match self {
                EltwiseKind::Add => "Add",
                EltwiseKind::Multiply => "Multiply",
                EltwiseKind::Subtract => "Subtract",
                EltwiseKind::GroupConvolution => "GroupConvolution",
                EltwiseKind::AvgPool => "AvgPool",
            },
        )
    }
    fn num_inputs(&self) -> usize {
        match self {
            EltwiseKind::Add | EltwiseKind::Multiply | EltwiseKind::Subtract => 2,
            EltwiseKind::GroupConvolution | EltwiseKind::AvgPool => 1,
        }
    }
    /// the verifyFunc gate (:880-903)
    fn verify(&self, ctx: &IrContext, op: OpId) -> bool {
        match self {
            // patterns.add<PermuteEltwiseRewriter<Add>>(ctx, nullptr, 2)
            EltwiseKind::Add | EltwiseKind::Multiply => true,
            // Subtract: same nullptr verify (registered :892)
            EltwiseKind::Subtract => true,
            // verifyGroupConv (:883-896): the eltwise form AND every
            // weight/bias operand (1..) a splat const
            EltwiseKind::GroupConvolution => {
                let eltwise_form = is_eltwise_group_convolution(ctx, op);
                let splat = (1..ctx.op(op).operands.len()).all(|i| {
                    ctx.defining_op(ctx.op(op).operands[i])
                        .map(|d| is_splat_constant(ctx, d))
                        .unwrap_or(false)
                });
                if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok() && !(eltwise_form && splat) {
                    let why = if !eltwise_form {
                        "not-eltwise-form"
                    } else {
                        "weights-not-splat"
                    };
                    let w_detail: Vec<String> = (1..ctx.op(op).operands.len())
                        .map(|i| match ctx.defining_op(ctx.op(op).operands[i]) {
                            Some(d) => {
                                let keys: Vec<&str> =
                                    ctx.op(d).attrs.keys().map(|k| k.as_str()).collect();
                                let bytes = ctx
                                    .op(d)
                                    .attrs
                                    .get("content_bytes")
                                    .and_then(|a| a.as_byte_slice())
                                    .map(|b| format!(" bytes={:?}", &b[..b.len().min(16)]))
                                    .unwrap_or_default();
                                format!(
                                    "{}{} ty={} keys={:?}{}",
                                    ctx.op(d).name.to_string(),
                                    ctx.op(d).loc.clone().unwrap_or_default(),
                                    format!(
                                        "{:?}",
                                        ctx.value(ctx.op(op).operands[i]).ty.shape.raw()
                                    ),
                                    keys,
                                    bytes
                                )
                            }
                            None => "no-defining-op".into(),
                        })
                        .collect();
                    eprintln!(
                        "MPE_AUDIT:   GC-VERIFY-DECLINE {} {} ({why}) weights=[{}]",
                        ctx.op(op).loc.clone().unwrap_or_default(),
                        format!("{:?}", ctx.value(ctx.op(op).results[0]).ty.shape.raw()),
                        w_detail.join("; "),
                    );
                }
                eltwise_form && splat
            }
            EltwiseKind::AvgPool => is_eltwise_pooling(ctx, op),
        }
    }
}

// ---------------------------------------------------------------------------
// PermuteEltwiseRewriter (:101-665)
// ---------------------------------------------------------------------------

struct PermuteEltwiseRewriter {
    kind: EltwiseKind,
}

impl RewritePattern for PermuteEltwiseRewriter {
    fn name(&self) -> &'static str {
        "PermuteEltwiseRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/move_permute_post_eltwise.cpp:101-665"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(self.kind.op_name())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != self.kind.op_name() {
            return Ok(false);
        }
        // :246-249 — the EltwiseOp trait or the verify callback
        if !self.kind.verify(rw.ctx, op) {
            return Ok(false);
        }
        // :251-254 — an f32 eltwise is not an NCE target
        let result = rw.ctx.op(op).results[0];
        if rw.ctx.value(result).ty.elem_type == crate::vpux::ir::types::ElemType::F32 {
            if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok() {
                eprintln!(
                    "MPE_AUDIT:   DECLINE-f32 {}",
                    rw.ctx.op(op).loc.clone().unwrap_or_default()
                );
            }
            return Ok(false);
        }
        // :256-262 — every input must be dominated by a permute
        let num_inputs = self.kind.num_inputs().min(rw.ctx.op(op).operands.len());
        let input_permutes: Vec<Option<OpId>> = (0..num_inputs)
            .map(|i| get_eltwise_input_permute(rw.ctx, rw.ctx.op(op).operands[i]))
            .collect();
        if !input_permutes.iter().all(|p| p.is_some()) {
            if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok() {
                eprintln!(
                    "MPE_AUDIT:   DECLINE-no-input-permute {} inputs={:?}",
                    rw.ctx.op(op).loc.clone().unwrap_or_default(),
                    input_permutes
                );
            }
            return Ok(false);
        }
        if !is_beneficial_to_move_permute(rw.ctx, op) {
            if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok() {
                eprintln!(
                    "MPE_AUDIT:   DECLINE-not-beneficial {}",
                    rw.ctx.op(op).loc.clone().unwrap_or_default()
                );
            }
            return Ok(false);
        }
        // :268-301 — the permute input types/layouts/mem_perms
        let permutes: Vec<OpId> = input_permutes.iter().flatten().copied().collect();
        let permute_input_types: Vec<NdType> = permutes
            .iter()
            .map(|&p| rw.ctx.value(rw.ctx.op(p).operands[0]).ty.clone())
            .collect();
        let permute_input_layouts: Vec<DimsOrder> = permutes
            .iter()
            .map(|&p| rw.ctx.value(rw.ctx.op(p).operands[0]).ty.order)
            .collect();
        let permute_mem_perm_layouts: Vec<DimsOrder> = permutes
            .iter()
            .map(|&p| {
                mem_permute_mem_perm(rw.ctx, p)
                    .ok_or("PermuteEltwiseRewriter: no mem_perm".to_string())
            })
            .collect::<Result<_, _>>()?;
        let eltwise_out_elem = rw.ctx.value(result).ty.elem_type;

        // :303-336 — isPermuteElemTypeEquals (MemPermute always true;
        // PermuteQuantize must be a pure permutation)
        let is_permute_elem_type_equals: Vec<bool> = permutes
            .iter()
            .map(|&p| {
                if rw.ctx.op(p).name.op == "MemPermute" {
                    return true;
                }
                // the QuantizeCast users-between walk (:311-324) with
                // the per-axis decline
                let out = rw.ctx.op(p).results[0];
                let mut userop = rw.ctx.users(out).first().copied();
                while let Some(u) = userop {
                    let un = rw.ctx.op(u).name.op.as_str();
                    let view_like = matches!(
                        un,
                        "QuantizeCast"
                            | "AffineReshape"
                            | "Reshape"
                            | "ShapeCast"
                            | "Squeeze"
                            | "Unsqueeze"
                            | "LayoutCast"
                            | "PermuteCast"
                    );
                    if !view_like || rw.ctx.users(rw.ctx.op(u).results[0]).len() != 1 {
                        break;
                    }
                    if un == "QuantizeCast" {
                        // :329 — a per-axis dst elem type blocks the
                        // move. The TYPED check (the QC's result type
                        // carries the parsed quant — parse_quantized_
                        // type at creation, the same form the import
                        // types); the old attr-string sniff
                        // (`contains("axis")`) false-negatived the real
                        // per-axis spelling
                        // `!quant.uniform<u8:f16:2, {…}>` (no "axis"
                        // literal in it).
                        if rw
                            .ctx
                            .value(rw.ctx.op(u).results[0])
                            .ty
                            .is_per_axis_quantized()
                        {
                            return false;
                        }
                    }
                    userop = rw.ctx.users(rw.ctx.op(u).results[0]).first().copied();
                }
                let src_elem = rw.ctx.value(rw.ctx.op(p).operands[0]).ty.elem_type;
                let dst_elem = rw.ctx.value(rw.ctx.op(p).results[0]).ty.elem_type;
                src_elem == dst_elem && eltwise_out_elem == eltwise_out_elem
            })
            .collect();

        // :338-346 — the eltwise shape/layout facts
        let eltwise_input1_type = rw.ctx.value(rw.ctx.op(op).operands[0]).ty.clone();
        let eltwise_input_layout = eltwise_input1_type.order;
        let eltwise_input_shape = eltwise_input1_type.shape.raw().to_vec();
        let eltwise_output_type = rw.ctx.value(result).ty.clone();
        let eltwise_output_layout = eltwise_output_type.order;
        let eltwise_output_shape = eltwise_output_type.shape.raw().to_vec();

        // :348-383 `patternCanBeConverted`
        {
            let audit_decline = |why: &str| {
                if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok() {
                    eprintln!(
                        "MPE_AUDIT:   DECLINE-canBeConverted-{} {}",
                        why,
                        rw.ctx.op(op).loc.clone().unwrap_or_default()
                    );
                }
            };
            if eltwise_input_shape != eltwise_output_shape {
                audit_decline("shape");
                return Ok(false);
            }
            let first = permute_input_layouts[0];
            if !permute_input_layouts.iter().all(|l| *l == first) {
                audit_decline("permute-input-layouts");
                return Ok(false);
            }
            if eltwise_input_layout != DimsOrder::NHWC {
                audit_decline("eltwise-layout");
                return Ok(false);
            }
            if eltwise_output_layout != eltwise_input_layout {
                audit_decline("eltwise-out-layout");
                return Ok(false);
            }
            let first_mp = permute_mem_perm_layouts[0];
            if !permute_mem_perm_layouts.iter().all(|m| *m == first_mp) {
                audit_decline("mem-perms");
                return Ok(false);
            }
            if is_permute_elem_type_equals.iter().any(|&e| !e) {
                audit_decline("elem-type");
                return Ok(false);
            }
            // :371-381 — a multi-consumer output with a ShapeCast
            // consumer declines (the compilation-failure guard)
            let out_users = rw.ctx.users(result);
            let has_shape_cast_consumer = out_users
                .iter()
                .any(|&u| rw.ctx.op(u).name.op == "ShapeCast");
            if out_users.len() > 1 && has_shape_cast_consumer {
                audit_decline("out-sc-consumer");
                return Ok(false);
            }
        }

        // :385-390 — the channel alignment
        let channel_alignment = eltwise_channel_alignment(rw.ctx, op, self.kind);
        let is_channel_aligned =
            |shape: &[i64]| shape.get(1).copied().unwrap_or(1) % channel_alignment == 0;

        // :392-411 `patternCanAvoidShapeCast`
        let pattern_can_avoid_shape_cast = |mapped_shape: &[i64]| -> bool {
            if self.kind == EltwiseKind::GroupConvolution {
                let filter = rw.ctx.op(op).operands[1];
                let f_shape = rw.ctx.value(filter).ty.shape.raw();
                if f_shape.iter().product::<i64>() != 1 {
                    return false;
                }
            }
            // every input permute is the eltwise's sole reader chain
            let all_parent_of_this = permutes.iter().all(|&p| {
                let mb = has_multi_branches(rw.ctx, Some(p));
                let users = rw.ctx.users(rw.ctx.op(p).results[0]);
                let sole = !mb && users.len() == 1 && users[0] == op;
                if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok() && !sole {
                    eprintln!(
                        "MPE_AUDIT:     NOT-SOLE eltwise={} permute={} multi_branch={mb} \
                         users={:?} (op is #{op:?})",
                        rw.ctx.op(op).loc.clone().unwrap_or_default(),
                        rw.ctx.op(p).loc.clone().unwrap_or_default(),
                        users,
                    );
                }
                sole
            });
            if !all_parent_of_this {
                return false;
            }
            let out_users = rw.ctx.users(result);
            if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok()
                && out_users.len() == 1
                && rw.ctx.op(out_users[0]).name.op == "ShapeCast"
            {
                eprintln!(
                    "MPE_AUDIT:     OUT-SC eltwise={} shape-cast sole consumer",
                    rw.ctx.op(op).loc.clone().unwrap_or_default(),
                );
            }
            if out_users.len() == 1 && rw.ctx.op(out_users[0]).name.op == "ShapeCast" {
                return false;
            }
            is_channel_aligned(mapped_shape)
        };

        // :413-470 — the input-side rewrite
        let permutes_to_move = get_permutes_to_move(&input_permutes);
        let neutral_mem_perm = DimsOrder::from_num_dims(4);
        let get_owner_ignore_casts = |ctx: &IrContext, op_operand_owner: OpId| -> OpId {
            // the use-owner walk skipping QuantizeCast/ShapeCast
            let mut owner = op_operand_owner;
            loop {
                let un = ctx.op(owner).name.op.as_str();
                if un == "QuantizeCast" || un == "ShapeCast" {
                    let users = ctx.users(ctx.op(owner).results[0]);
                    if users.is_empty() {
                        return owner;
                    }
                    owner = users[0];
                } else {
                    return owner;
                }
            }
        };

        let mut mapped_shape = get_mapped_shape(
            &permute_input_layouts[0],
            &eltwise_input_layout,
            &permute_mem_perm_layouts[0],
            &rw.ctx
                .value(rw.ctx.op(permutes[0]).operands[0])
                .ty
                .shape
                .raw(),
        );
        let pattern_ok = pattern_can_avoid_shape_cast(&mapped_shape);
        let mut can_avoid_shape_cast = pattern_ok;

        for &cur_permute in &permutes_to_move {
            let permute_output_type = rw.ctx.value(rw.ctx.op(cur_permute).results[0]).ty.clone();
            let cur_permute_input = rw.ctx.op(cur_permute).operands[0];
            let loc = rw.ctx.op(cur_permute).loc.clone().unwrap_or_default();
            let output_val: ValueId;
            if permute_input_layouts[0] != eltwise_input_layout {
                // :426-447 — PermuteCast at the eltwise's input order,
                // then a ShapeCast back to the eltwise's input shape
                // unless the aligned form avoids it
                let pc = create_permute_cast(
                    rw,
                    cur_permute,
                    &loc,
                    cur_permute_input,
                    &eltwise_input_layout,
                    &neutral_mem_perm,
                );
                let new_pc_out_ty = rw.ctx.value(rw.ctx.op(pc).results[0]).ty.clone();
                let new_mapped_shape = new_pc_out_ty.shape.raw().to_vec();
                if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok() {
                    eprintln!(
                        "MPE_AUDIT:   eltwise={} moved={} in_layout={:?} eltwise_layout={:?} \
                         new_mapped_shape={new_mapped_shape:?} aligned={} pattern_ok={pattern_ok}",
                        rw.ctx.op(op).loc.clone().unwrap_or_default(),
                        rw.ctx.op(cur_permute).name.op,
                        permute_input_layouts[0].to_permutation(),
                        eltwise_input_layout.to_permutation(),
                        is_channel_aligned(&new_mapped_shape),
                    );
                }
                can_avoid_shape_cast =
                    can_avoid_shape_cast && is_channel_aligned(&new_mapped_shape);
                if cur_permute == permutes[0] {
                    mapped_shape = new_mapped_shape;
                }
                let mut v = rw.ctx.op(pc).results[0];
                if !can_avoid_shape_cast {
                    v = create_shape_cast_before(rw, cur_permute, &loc, v, &eltwise_input_shape)?;
                }
                output_val = v;
            } else {
                // :448-455 — same layout: a plain ShapeCast
                output_val = create_shape_cast_before(
                    rw,
                    cur_permute,
                    &loc,
                    cur_permute_input,
                    &eltwise_input_shape,
                )?;
            }
            let _ = permute_output_type;
            // :456-461 replaceUsesWithIf(getOwnerIgnoreCasts(...) == eltwiseOp)
            replace_uses_where_owner_is_permute_child(
                rw.ctx,
                rw.ctx.op(cur_permute).results[0],
                output_val,
                op,
                get_owner_ignore_casts,
            );
        }

        let has_permute_quantize = permutes
            .iter()
            .any(|&p| rw.ctx.op(p).name.op == "PermuteQuantize");

        // :463-515 `getInsertPoint` — walk down through single-use
        // QuantizeCast/ShapeCast users
        let get_insert_point = |ctx: &IrContext, mut current: ValueId| -> ValueId {
            loop {
                let users = ctx.users(current);
                if users.is_empty() {
                    return current;
                }
                if users.len() != 1 {
                    return current;
                }
                let user = users[0];
                let un = ctx.op(user).name.op.as_str();
                if un == "QuantizeCast" {
                    if has_permute_quantize {
                        // the PermuteQuantize-compatible check
                        // (isPurePermuteCompatiblePrecision on the dst)
                        let dst_ok = ctx
                            .get_attr(user, "dst_elem_type")
                            .and_then(|a| a.as_str().map(|s| s.to_string()))
                            .map(|s| pure_permute_compatible_spelling(&s))
                            .unwrap_or(true);
                        if !dst_ok {
                            return current;
                        }
                    }
                    current = ctx.op(user).results[0];
                    continue;
                }
                if un == "ShapeCast" {
                    current = ctx.op(user).results[0];
                    continue;
                }
                return current;
            }
        };
        let output_value = get_insert_point(rw.ctx, result);
        let eltwise_output_type2 = rw.ctx.value(output_value).ty.clone();
        let new_output_shape_cast_type = {
            let mut t = eltwise_output_type2.clone();
            t.shape = crate::vpux::ir::types::Shape(mapped_shape.clone());
            t
        };
        // :517-542 `getOutputPermute` — the output MemPermute or
        // PermuteQuantize (the single-cluster pure-permute arm)
        let get_output_permute = |rw: &mut PatternRewriter,
                                  anchor: OpId,
                                  input_value: ValueId|
         -> Result<OpId, String> {
            let src = permutes[0];
            let loc = format!(
                "{}.mempermute",
                rw.ctx.op(op).loc.clone().unwrap_or_default()
            );
            if rw.ctx.op(src).name.op == "MemPermute" {
                let dst_order = mem_permute_dst_order(rw.ctx, src).ok_or("no dst_order")?;
                let mem_perm = mem_permute_mem_perm(rw.ctx, src).ok_or("no mem_perm")?;
                Ok(create_mem_permute(
                    rw,
                    anchor,
                    &loc,
                    input_value,
                    &dst_order,
                    &mem_perm,
                ))
            } else {
                // PermuteQuantize: numCluster==1 && canAvoidShapeCast
                // && pure-permute => MemPermute, else PermuteQuantize
                let num_cluster = 1usize; // config::getTileExecutor(module).getCount()
                let src_elem = rw.ctx.value(rw.ctx.op(src).operands[0]).ty.elem_type;
                let dst_elem_spelling = rw
                    .ctx
                    .get_attr(src, "dst_elem_type")
                    .and_then(|a| a.as_str().map(|s| s.to_string()))
                    .unwrap_or_default();
                let _ = src_elem;
                let pure = pure_permute_compatible_spelling(&dst_elem_spelling);
                if std::env::var("ZEOLITE_DSIE_MPE_AUDIT").is_ok() {
                    eprintln!(
                        "MPE_AUDIT: eltwise={} src={} can_avoid_shape_cast={can_avoid_shape_cast} \
                         pure={pure} dst='{dst_elem_spelling}' mapped_shape={mapped_shape:?}",
                        rw.ctx.op(op).loc.clone().unwrap_or_default(),
                        rw.ctx.op(src).name.op,
                    );
                }
                if num_cluster == 1 && can_avoid_shape_cast && pure {
                    let dst_order = mem_permute_dst_order(rw.ctx, src).ok_or("no dst_order")?;
                    let mem_perm = mem_permute_mem_perm(rw.ctx, src).ok_or("no mem_perm")?;
                    Ok(create_mem_permute(
                        rw,
                        anchor,
                        &loc,
                        input_value,
                        &dst_order,
                        &mem_perm,
                    ))
                } else {
                    let dst_order = mem_permute_dst_order(rw.ctx, src).ok_or("no dst_order")?;
                    let mem_perm = mem_permute_mem_perm(rw.ctx, src).ok_or("no mem_perm")?;
                    // PermuteQuantizeOp::create's INFERRED result type
                    // (the same dst_order+mem_perm form the MemPermute
                    // branch uses): out mem shape = applyPerm(inMemShape,
                    // memPerm), out shape = dstOrder.toLogicalOrder — NOT
                    // the input's type verbatim. The cloned-input form
                    // left the PQ in the PermuteCast's order, so the
                    // trailing output ShapeCast (the eltwise output type)
                    // was a REAL layout cast the canonicalizer could not
                    // fold — the 27-PQ + SC + MP mask-chain remainder of
                    // the mile-17 exit census (the reference's own
                    // post-207 dump carries the FOLDED form: PQ directly
                    // into the softmax-input MemPermute).
                    let pq_out_ty = mem_permute_result_type(
                        &rw.ctx.value(input_value).ty.clone(),
                        &dst_order,
                        &mem_perm,
                    );
                    let pq = rw.create_before(
                        anchor,
                        OpName::new("IE", "PermuteQuantize"),
                        vec![input_value],
                        vec![pq_out_ty],
                    );
                    let pq_loc = format!(
                        "{}._permutequantize",
                        rw.ctx.op(op).loc.clone().unwrap_or_default()
                    );
                    rw.ctx.op_mut(pq).loc = Some(pq_loc);
                    rw.ctx.set_attr(
                        pq,
                        "dst_order",
                        Attribute::Opaque(ie::order_attr_str(&dst_order)),
                    );
                    rw.ctx.set_attr(
                        pq,
                        "mem_perm",
                        Attribute::Opaque(perm_attr_string(&mem_perm)),
                    );
                    if let Some(d) = rw.ctx.get_attr(src, "dst_elem_type").cloned() {
                        rw.ctx.set_attr(pq, "dst_elem_type", d);
                    }
                    for k in ["pads_begin", "pads_end"] {
                        if let Some(a) = rw.ctx.get_attr(src, k).cloned() {
                            rw.ctx.set_attr(pq, k, a);
                        }
                    }
                    Ok(pq)
                }
            }
        };

        if permute_input_layouts[0] != eltwise_input_layout {
            // :544-613 — the output chain ShapeCast -> PermuteCast ->
            // output permute -> (the extra ShapeCast)
            let out_anchor = rw
                .ctx
                .defining_op(output_value)
                .ok_or("no defining op for the insert point")?;
            if can_avoid_shape_cast {
                // :545-560 — retype the ops between the eltwise and the
                // output permute to the mapped shape
                let mut curr_output = output_value;
                loop {
                    let new_ty = {
                        let mut t = rw.ctx.value(curr_output).ty.clone();
                        t.shape = crate::vpux::ir::types::Shape(mapped_shape.clone());
                        t
                    };
                    rw.ctx.values[curr_output.0 as usize].ty = new_ty;
                    let parent = rw.ctx.defining_op(curr_output).ok_or("broken connection")?;
                    if parent == op {
                        break;
                    }
                    curr_output = rw.ctx.op(parent).operands[0];
                }
            }
            let output_shape_cast = create_shape_cast_after_anchor(
                rw,
                out_anchor,
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                output_value,
                &mapped_shape,
                new_output_shape_cast_type.clone(),
            )?;
            let output_permute_cast = create_permute_cast_after(
                rw,
                out_anchor,
                &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                output_shape_cast,
                &permute_input_layouts[0],
                &neutral_mem_perm,
            );
            let pc_out = rw.ctx.op(output_permute_cast).results[0];
            let output_permute = get_output_permute(rw, out_anchor, pc_out)?;
            let out_permute_res = rw.ctx.op(output_permute).results[0];
            // :598-612 — the extra ShapeCast back to the eltwise's
            // output shape, replaceAllUsesExcept(outputShapeCast)
            let out_permute_shape_cast = {
                let o = crate::vpux::ir::create_op_at(
                    rw.ctx,
                    OpName::new("IE", "ShapeCast"),
                    vec![out_permute_res],
                    vec![eltwise_output_type.clone()],
                    rw.ctx.op(op).loc.clone(),
                    crate::vpux::ir::InsertPos::After(output_permute),
                );
                rw.ctx.set_attr(
                    o,
                    "shape",
                    Attribute::IntArray(eltwise_output_shape.clone()),
                );
                rw.ctx.op(o).results[0]
            };
            let except_op = rw
                .ctx
                .defining_op(output_shape_cast)
                .expect("the output ShapeCast's op");
            replace_all_uses_except(rw.ctx, output_value, out_permute_shape_cast, except_op);
        } else {
            // :614-637 — the same-layout output arm
            let out_anchor = rw
                .ctx
                .defining_op(output_value)
                .ok_or("no defining op for the insert point")?;
            let output_shape_cast = {
                let mut t = new_output_shape_cast_type.clone();
                t.shape =
                    crate::vpux::ir::types::Shape(permute_input_types[0].shape.raw().to_vec());
                create_shape_cast_after_anchor(
                    rw,
                    out_anchor,
                    &rw.ctx.op(op).loc.clone().unwrap_or_default(),
                    output_value,
                    &t.shape.raw().to_vec(),
                    t,
                )?
            };
            let output_permute = get_output_permute(rw, out_anchor, output_shape_cast)?;
            // outputPermute result type := the eltwise output type at
            // the ORIGINAL permute's output shape
            let permute_out_shape = rw
                .ctx
                .value(rw.ctx.op(permutes[0]).results[0])
                .ty
                .shape
                .raw()
                .to_vec();
            let out_permute_type = {
                let mut t = eltwise_output_type.clone();
                t.shape = crate::vpux::ir::types::Shape(permute_out_shape);
                t
            };
            let out_permute_res = rw.ctx.op(output_permute).results[0];
            rw.ctx.values[out_permute_res.0 as usize].ty = out_permute_type.clone();
            let permute_out_shape_cast = {
                let o = crate::vpux::ir::create_op_at(
                    rw.ctx,
                    OpName::new("IE", "ShapeCast"),
                    vec![out_permute_res],
                    vec![new_output_shape_cast_type.clone()],
                    rw.ctx.op(op).loc.clone(),
                    crate::vpux::ir::InsertPos::After(output_permute),
                );
                rw.ctx.set_attr(
                    o,
                    "shape",
                    Attribute::IntArray(new_output_shape_cast_type.shape.raw().to_vec()),
                );
                rw.ctx.op(o).results[0]
            };
            let _ = eltwise_output_type2;
            let except_op = rw
                .ctx
                .defining_op(output_shape_cast)
                .expect("the output ShapeCast's op");
            replace_all_uses_except(rw.ctx, output_value, permute_out_shape_cast, except_op);
        }

        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// PermuteEltwiseDiffLayoutRewriter (:684-871)
// ---------------------------------------------------------------------------

struct PermuteEltwiseDiffLayoutRewriter;

impl RewritePattern for PermuteEltwiseDiffLayoutRewriter {
    fn name(&self) -> &'static str {
        "PermuteEltwiseDiffLayoutRewriter"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/move_permute_post_eltwise.cpp:684-871"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(OpName::new("IE", "Add"))
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != OpName::new("IE", "Add") {
            return Ok(false);
        }
        let od = rw.ctx.op(op);
        // :725-731 — both inputs are single-use MemPermutes
        for &input in &od.operands {
            let Some(def) = rw.ctx.defining_op(input) else {
                return Ok(false);
            };
            if rw.ctx.op(def).name.op != "MemPermute" || rw.ctx.users(input).len() != 1 {
                return Ok(false);
            }
        }
        // :733-736 — input and result share the layout
        let in1_ty = rw.ctx.value(od.operands[0]).ty.clone();
        let out_ty = rw.ctx.value(od.results[0]).ty.clone();
        if in1_ty.order != out_ty.order {
            return Ok(false);
        }

        // :738-742 isPureViewOrPermuteOp
        let is_pure_view_or_permute = |name: &str| {
            (matches!(
                name,
                "QuantizeCast"
                    | "AffineReshape"
                    | "Reshape"
                    | "ShapeCast"
                    | "Squeeze"
                    | "Unsqueeze"
                    | "LayoutCast"
                    | "PermuteCast"
            )) || name == "MemPermute"
        };

        // :744-762 getNonViewLikeAndPermuteInput — the chain from the
        // eltwise input up through single-use pure-view/permute ops
        let get_chain = |ctx: &IrContext, input: ValueId| -> Vec<OpId> {
            let mut inputs = Vec::new();
            let Some(mut cur) = ctx.defining_op(input) else {
                return inputs;
            };
            inputs.push(cur);
            while is_pure_view_or_permute(ctx.op(cur).name.op.as_str())
                && ctx.users(ctx.op(cur).results[0]).len() == 1
            {
                let Some(next) = ctx.defining_op(ctx.op(cur).operands[0]) else {
                    break;
                };
                if !is_pure_view_or_permute(ctx.op(next).name.op.as_str()) {
                    break;
                }
                inputs.push(next);
                cur = next;
            }
            inputs
        };
        let left_chain = get_chain(rw.ctx, od.operands[0]);
        let right_chain = get_chain(rw.ctx, od.operands[1]);

        // :764-799 — both chains must express the SAME single mem_perm
        // (views between MemPermutes keep the mem shape)
        let keeps_mem_shape = |ctx: &IrContext, view: OpId| {
            let i = ctx.op(view).operands[0];
            let o = ctx.op(view).results[0];
            ctx.value(i).ty.mem_shape() == ctx.value(o).ty.mem_shape()
        };
        let get_chain_mem_perm = |ctx: &IrContext, chain: &[OpId]| -> Option<DimsOrder> {
            let mut composed: Option<DimsOrder> = None;
            for &c in chain.iter().rev() {
                if ctx.op(c).name.op == "MemPermute" {
                    let mp = mem_permute_mem_perm(ctx, c)?;
                    composed = Some(match composed {
                        None => mp,
                        Some(prev) => compose_perms(&mp, &prev),
                    });
                } else if composed.is_some() && !keeps_mem_shape(ctx, c) {
                    return None;
                }
            }
            composed
        };
        let Some(_left_mem_perm) = get_chain_mem_perm(rw.ctx, &left_chain) else {
            return Ok(false);
        };
        let Some(_right_mem_perm) = get_chain_mem_perm(rw.ctx, &right_chain) else {
            return Ok(false);
        };
        if get_chain_mem_perm(rw.ctx, &left_chain) != get_chain_mem_perm(rw.ctx, &right_chain) {
            return Ok(false);
        }

        // :801-817 — the chain heads' producers: at least one NCE op
        let first_left = *left_chain.last().unwrap();
        let first_right = *right_chain.last().unwrap();
        let first_left_value = rw.ctx.op(first_left).operands[0];
        let first_right_value = rw.ctx.op(first_right).operands[0];
        let first_left_type = rw.ctx.value(first_left_value).ty.clone();
        let first_right_type = rw.ctx.value(first_right_value).ty.clone();
        let nce_supported = |ctx: &IrContext, v: ValueId| -> bool {
            ctx.defining_op(v)
                .map(|p| {
                    matches!(
                        ctx.op(p).name.op.as_str(),
                        "Convolution"
                            | "GroupConvolution"
                            | "MaxPool"
                            | "MaxPool8"
                            | "AvgPool"
                            | "Add"
                            | "Multiply"
                            | "Subtract"
                    )
                })
                .unwrap_or(false)
        };
        let mut is_left_nce = nce_supported(rw.ctx, first_left_value);
        let is_right_nce = nce_supported(rw.ctx, first_right_value);
        if !is_left_nce && !is_right_nce {
            return Ok(false);
        }

        // :819-823 — the NCE side must be NHWC
        if (is_left_nce && first_left_type.order != DimsOrder::NHWC)
            || (is_right_nce && first_right_type.order != DimsOrder::NHWC)
        {
            return Ok(false);
        }

        // :825-831 — the aligned-side preference
        let alignment =
            crate::vpux::dialect::layout_info::nce::get_alignment(&first_left_type.elem_type);
        let is_not_aligned =
            first_left_type.shape.raw().get(1).copied().unwrap_or(1) % alignment != 0;
        if is_left_nce && is_right_nce && is_not_aligned {
            is_left_nce = false;
        }

        // :833-843 tryToFindPermuteCastOp — the metadata PermuteCast on
        // the OTHER side to the NCE side's order/shape
        let (nce_value, nce_ty, other_value) = if is_left_nce {
            (first_left_value, &first_left_type, first_right_value)
        } else {
            (first_right_value, &first_right_type, first_left_value)
        };
        let Some(permute_cast) = try_to_find_permute_cast(
            rw,
            op,
            other_value,
            &nce_ty.order,
            &nce_ty.shape.raw().to_vec(),
        ) else {
            return Ok(false);
        };
        let pc_res = rw.ctx.op(permute_cast).results[0];

        // :845-864 — the new Add at the NCE side's shape
        let new_shape = if is_left_nce {
            first_left_type.shape.raw().to_vec()
        } else {
            first_right_type.shape.raw().to_vec()
        };
        let mut new_type = out_ty.clone();
        new_type.shape = crate::vpux::ir::types::Shape(new_shape);

        // the per-channel scale guard (:851-861)
        if rw.ctx.get_attr(op, "scale").is_some() {
            if new_type.shape.get(Dim(1)) != out_ty.shape.get(Dim(1)) {
                return Ok(false);
            }
            let nce_order = if is_left_nce {
                first_left_type.order
            } else {
                first_right_type.order
            };
            if out_ty.order != nce_order {
                return Ok(false);
            }
        }

        let (new_in1, new_in2) = if is_left_nce {
            (nce_value, pc_res)
        } else {
            (pc_res, nce_value)
        };
        let new_add = crate::vpux::ir::create_op_at(
            rw.ctx,
            OpName::new("IE", "Add"),
            vec![new_in1, new_in2],
            vec![new_type],
            rw.ctx.op(op).loc.clone(),
            crate::vpux::ir::InsertPos::Before(op),
        );
        for (k, v) in rw.ctx.op(op).attrs.clone() {
            rw.ctx.set_attr(new_add, &k, v);
        }
        let mut new_output = rw.ctx.op(new_add).results[0];

        // :866-872 — replay the NCE side's chain on the sum
        let input_ops: Vec<OpId> = if is_left_nce {
            left_chain.clone()
        } else {
            right_chain.clone()
        };
        for &chain_op in input_ops.iter().rev() {
            let new_op = crate::vpux::ir::create_op_at(
                rw.ctx,
                rw.ctx.op(chain_op).name.clone(),
                vec![new_output],
                vec![rw.ctx.value(rw.ctx.op(chain_op).results[0]).ty.clone()],
                rw.ctx.op(chain_op).loc.clone(),
                crate::vpux::ir::InsertPos::After(
                    rw.ctx
                        .defining_op(new_output)
                        .expect("defining op of new output"),
                ),
            );
            for (k, v) in rw.ctx.op(chain_op).attrs.clone() {
                rw.ctx.set_attr(new_op, &k, v);
            }
            new_output = rw.ctx.op(new_op).results[0];
        }
        rw.replace_op(op, &[new_output]);
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The small IR helpers the rewriters share (substrate forms of the
// mlir builders the reference calls inline)
// ---------------------------------------------------------------------------

/// mem_permute.cpp's perm attr print form "[a, b, c, d]".
fn perm_attr_string(order: &DimsOrder) -> String {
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

/// IE::isPurePermuteCompatiblePrecision (dialect/IE/utils/
/// permute_quantize_utils.cpp:15-31) on a quant SPELLING: f16→f16 true;
/// two identical per-tensor u8 quant types with zp 0 true; else false.
/// (Per-axis forms decline — the uniform<...{...}> array spelling.)
fn pure_permute_compatible_spelling(s: &str) -> bool {
    if s == "f16" {
        return true;
    }
    let Ok(q) = crate::vpux::ir::types::parse_quantized_type(s) else {
        return false;
    };
    match &q {
        crate::vpux::ir::types::QuantizedType::Uniform {
            storage,
            zero_point,
            ..
        } => {
            !q.is_fixed_point()
                && matches!(storage, crate::vpux::ir::types::QuantStorage::Elem(e) if e.bit_width() == 8)
                && *zero_point == 0
        }
        _ => false,
    }
}

/// two perms composed: total[i] = inner[outer[i]] (the fusePermutations
/// convention, permute_infer.hpp:19-61).
fn compose_perms(outer: &DimsOrder, inner: &DimsOrder) -> DimsOrder {
    let total: Vec<Dim> = (0..outer.num_dims())
        .map(|i| inner.dim_at(outer.dim_at(i).unwrap().0 as usize).unwrap())
        .collect();
    DimsOrder::from_permutation(&total).expect("compose")
}

/// IE::PermuteCastOp::create before `anchor`.
fn create_permute_cast(
    rw: &mut PatternRewriter,
    anchor: OpId,
    _loc: &str,
    input: ValueId,
    dst_order: &DimsOrder,
    mem_perm: &DimsOrder,
) -> OpId {
    let in_ty = rw.ctx.value(input).ty.clone();
    // the output type: the mem shape permuted by mem_perm, read in
    // dst_order (PermuteCast changes only the order metadata; the
    // SHAPE stays the logical re-mapping the reference's inferType
    // produces — the same form the FusePermuteCasts arm constructs)
    let out_mem: Vec<i64> = (0..in_ty.mem_shape().len())
        .map(|i| in_ty.mem_shape()[mem_perm.dim_at(i).map(|d| d.0 as usize).unwrap_or(i)])
        .collect();
    let out_shape = dst_order.to_logical_order(&out_mem);
    let mut out_ty = in_ty.clone();
    out_ty.shape = out_shape;
    out_ty.order = *dst_order;
    let new = rw.create_before(anchor, ie::PERMUTE_CAST(), vec![input], vec![out_ty]);
    rw.ctx.set_attr(
        new,
        "dst_order",
        Attribute::Opaque(ie::order_attr_str(dst_order)),
    );
    rw.ctx.set_attr(
        new,
        "mem_perm",
        Attribute::Opaque(perm_attr_string(mem_perm)),
    );
    new
}

/// IE::PermuteCastOp::create AFTER `anchor` (setInsertionPointAfter).
fn create_permute_cast_after(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    dst_order: &DimsOrder,
    mem_perm: &DimsOrder,
) -> OpId {
    let in_ty = rw.ctx.value(input).ty.clone();
    let out_mem: Vec<i64> = (0..in_ty.mem_shape().len())
        .map(|i| in_ty.mem_shape()[mem_perm.dim_at(i).map(|d| d.0 as usize).unwrap_or(i)])
        .collect();
    let out_shape = dst_order.to_logical_order(&out_mem);
    let mut out_ty = in_ty.clone();
    out_ty.shape = out_shape;
    out_ty.order = *dst_order;
    let new = crate::vpux::ir::create_op_at(
        rw.ctx,
        ie::PERMUTE_CAST(),
        vec![input],
        vec![out_ty],
        Some(loc.to_string()),
        crate::vpux::ir::InsertPos::After(anchor),
    );
    rw.ctx.set_attr(
        new,
        "dst_order",
        Attribute::Opaque(ie::order_attr_str(dst_order)),
    );
    rw.ctx.set_attr(
        new,
        "mem_perm",
        Attribute::Opaque(perm_attr_string(mem_perm)),
    );
    new
}

/// IE::ShapeCastOp::create before `anchor` (the input-side form).
fn create_shape_cast_before(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> Result<ValueId, String> {
    let in_ty = rw.ctx.value(input).ty.clone();
    if in_ty.shape.raw().iter().product::<i64>() != shape.iter().product::<i64>() {
        return Err(format!("ShapeCast element count mismatch at {loc}"));
    }
    let mut out_ty = in_ty;
    out_ty.shape = crate::vpux::ir::types::Shape(shape.to_vec());
    let o = rw.create_before(
        anchor,
        OpName::new("IE", "ShapeCast"),
        vec![input],
        vec![out_ty],
    );
    rw.ctx.op_mut(o).loc = Some(loc.to_string());
    rw.ctx
        .set_attr(o, "shape", Attribute::IntArray(shape.to_vec()));
    Ok(rw.ctx.op(o).results[0])
}

/// IE::ShapeCastOp::create AFTER `anchor` (the output-side form, with
/// the caller's pre-computed result type).
fn create_shape_cast_after_anchor(
    rw: &mut PatternRewriter,
    anchor: OpId,
    loc: &str,
    _input: ValueId,
    shape: &[i64],
    out_ty: NdType,
) -> Result<ValueId, String> {
    let o = crate::vpux::ir::create_op_at(
        rw.ctx,
        OpName::new("IE", "ShapeCast"),
        vec![_input],
        vec![out_ty],
        Some(loc.to_string()),
        crate::vpux::ir::InsertPos::After(anchor),
    );
    rw.ctx
        .set_attr(o, "shape", Attribute::IntArray(shape.to_vec()));
    Ok(rw.ctx.op(o).results[0])
}

/// replaceUsesWithIf(getOwnerIgnoreCasts(opOperand) == eltwiseOp) —
/// only the eltwise's own operand uses (through the cast-owner walk)
/// move to the new value.
fn replace_uses_where_owner_is_permute_child(
    ctx: &mut IrContext,
    from: ValueId,
    to: ValueId,
    owner: OpId,
    get_owner_ignore_casts: impl Fn(&IrContext, OpId) -> OpId,
) {
    let old_uses: Vec<crate::vpux::ir::Use> = ctx.value(from).uses.clone();
    let mut moved = Vec::new();
    for u in &old_uses {
        if get_owner_ignore_casts(ctx, u.op) == owner {
            // LFM r31 USE-LIST FIX: the DIRECT operand write. The old
            // form called ie::set_operand here, which ALSO inserts the
            // use into `to`'s list — and the splice-onto-front below
            // prepended the same entries again, DOUBLING every moved
            // use (the doubled-(op,operand) entries then failed
            // MoveThroughAdd's hasOneUse gate — the layer-2 SDPA
            // transposition's root: the reference folds the conv's
            // output AR through the mask Add; ours declined on the
            // corrupted count and kept the AR, so the Add stayed in
            // the [1,32,1,1152] domain and EfficientIROrder's
            // moveBefore(first user) never pulled the conv past the
            // broadcast chain). mlir's use.set = dropUse+addUse — ONE
            // registration; the direct write + the single prepend
            // below is that net effect (the ie.rs
            // replace_all_uses_except form).
            ctx.ops[u.op.0 as usize].operands[u.operand] = to;
            moved.push(*u);
        }
    }
    let moved_set: std::collections::HashSet<crate::vpux::ir::Use> =
        moved.iter().copied().collect();
    ctx.values[from.0 as usize].uses = old_uses
        .into_iter()
        .filter(|u| !moved_set.contains(u))
        .collect();
    let mut new_uses = moved;
    new_uses.extend(ctx.values[to.0 as usize].uses.iter().copied());
    ctx.values[to.0 as usize].uses = new_uses;
}

/// rewriter.replaceAllUsesExcept(from, to, exceptOp) — every user of
/// `from` except `except_op` reads `to` after.
fn replace_all_uses_except(ctx: &mut IrContext, from: ValueId, to: ValueId, except_op: OpId) {
    let old_uses: Vec<crate::vpux::ir::Use> = ctx.value(from).uses.clone();
    let mut moved = Vec::new();
    for u in &old_uses {
        if u.op != except_op {
            // LFM r31 USE-LIST FIX: the direct operand write (the
            // ie::set_operand + prepend double — see the twin fix in
            // replace_uses_where_owner_is_permute_child above)
            ctx.ops[u.op.0 as usize].operands[u.operand] = to;
            moved.push(*u);
        }
    }
    let moved_set: std::collections::HashSet<crate::vpux::ir::Use> =
        moved.iter().copied().collect();
    ctx.values[from.0 as usize].uses = old_uses
        .into_iter()
        .filter(|u| !moved_set.contains(u))
        .collect();
    let mut new_uses = moved;
    new_uses.extend(ctx.values[to.0 as usize].uses.iter().copied());
    ctx.values[to.0 as usize].uses = new_uses;
}

/// IE::tryToFindPermuteCastOp (dialect/IE/utils/permute_utils.cpp:15-30)
/// — the metadata PermuteCast from `input` to (outOrder, outShape) when
/// a permutation exists (vpux::tryToFindPermutationForPermuteCast): the
/// input's mem shape must be a permutation of the target mem shape.
fn try_to_find_permute_cast(
    rw: &mut PatternRewriter,
    anchor: OpId,
    input: ValueId,
    out_order: &DimsOrder,
    out_shape: &[i64],
) -> Option<OpId> {
    let in_ty = rw.ctx.value(input).ty.clone();
    let in_mem = in_ty.mem_shape();
    let out_mem = out_order.to_memory_order(&crate::vpux::ir::types::Shape(out_shape.to_vec()));
    // the same multiset of mem dims (the value-matching permutation
    // deduction — no data movement, only a layout re-read)
    let mut a = in_mem.clone();
    let mut b = out_mem.clone();
    a.sort();
    b.sort();
    if a != b {
        return None;
    }
    let new = create_permute_cast(
        rw,
        anchor,
        "",
        input,
        out_order,
        &DimsOrder::from_num_dims(out_mem.len()),
    );
    Some(new)
}

/// The AlignedChannelsOpInterface getInputChannelAlignment for the
/// rewriter's eltwise classes (f16 NCE eltwise: 16 —
/// NCEInvariant::getAlignment via layout_info::nce).
fn eltwise_channel_alignment(ctx: &IrContext, _op: OpId, kind: EltwiseKind) -> i64 {
    let elem = ctx.value(ctx.op(_op).results[0]).ty.elem_type;
    let _ = kind;
    crate::vpux::dialect::layout_info::nce::get_alignment(&elem)
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

pub struct MovePermutePostEltwisePass;

impl Pass for MovePermutePostEltwisePass {
    fn name(&self) -> &'static str {
        "IE.move-permute-post-eltwise"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/move_permute_post_eltwise.cpp:873-908"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            // safeRunOnFunc :885-906 — the six registered rewriters
            // (Add/Multiply/Subtract/GroupConvolution/AvgPool +
            // DiffLayout), applied greedily with the default config
            let mut set = PatternSet::new();
            set.add(Box::new(PermuteEltwiseRewriter {
                kind: EltwiseKind::Add,
            }));
            set.add(Box::new(PermuteEltwiseRewriter {
                kind: EltwiseKind::Multiply,
            }));
            set.add(Box::new(PermuteEltwiseRewriter {
                kind: EltwiseKind::Subtract,
            }));
            set.add(Box::new(PermuteEltwiseRewriter {
                kind: EltwiseKind::GroupConvolution,
            }));
            set.add(Box::new(PermuteEltwiseRewriter {
                kind: EltwiseKind::AvgPool,
            }));
            set.add(Box::new(PermuteEltwiseDiffLayoutRewriter));
            // LFM r37: the WORKLIST-FOLD-INTERLEAVED driver — the C++
            // site runs mlir::applyPatternsGreedily (the deprecated
            // alias of applyPatternsAndFoldGreedily), whose LIFO
            // worklist fold-tries each rewrite's fresh products before
            // the older ops are popped. The round-based approximation
            // kept the conv-rewrite's identity output-side ShapeCast
            // alive through the mask_add match, so the
            // isParentOfThisEltwise gate never saw the conv-side
            // permute as the Add's DIRECT parent and the sixth
            // attention layer's Add took the SC path where the
            // reference's bare-PC branch sets the [1,1152,32,1] frame
            // (the layer-14 DPU record's form pair).
            drivers::apply_patterns_greedily_fold_interleaved(module, body, set, 10).map_err(
                |e| PassError {
                    pass: self.name(),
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
    use crate::vpux::ir::types::{ElemType, MemoryKind, Shape};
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

    fn create_mp(
        b: &mut OpBuilder,
        body: crate::vpux::ir::BlockId,
        input: ValueId,
        in_ty: NdType,
    ) -> OpId {
        // MemPermute {dst_order = NHWC, mem_perm = NHWC} — the lit
        // table's @MovePermutePostAdd form
        let out_mem: Vec<i64> = (0..4)
            .map(|i| in_ty.mem_shape()[DimsOrder::NHWC.dim_at(i).unwrap().0 as usize])
            .collect();
        let out_shape = DimsOrder::NHWC.to_logical_order(&out_mem);
        let out_ty = f16(out_shape.raw().to_vec(), DimsOrder::NHWC);
        let mp = b.create(
            OpName::new("IE", "MemPermute"),
            vec![input],
            vec![out_ty],
            body,
        );
        b.ctx()
            .set_attr(mp, "dst_order", Attribute::Opaque("NHWC".into()));
        b.ctx()
            .set_attr(mp, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
        mp
    }

    /// The lit table's @MovePermutePostAdd: two NHWC MemPermutes into
    /// an NHWC Add — the permutes move below the Add as
    /// PermuteCast(neutral) + the output MemPermute.
    #[test]
    fn move_permute_post_add() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg0 = ctx.add_block_arg(body, f16(vec![1, 3, 256, 256], DimsOrder::NCHW));
        let arg1 = ctx.add_block_arg(body, f16(vec![1, 3, 256, 256], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mp0 = create_mp(
                &mut b,
                body,
                arg0,
                f16(vec![1, 3, 256, 256], DimsOrder::NCHW),
            );
            let mp1 = create_mp(
                &mut b,
                body,
                arg1,
                f16(vec![1, 3, 256, 256], DimsOrder::NCHW),
            );
            let v0 = b.ctx().op(mp0).results[0];
            let v1 = b.ctx().op(mp1).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![v0, v1],
                vec![f16(vec![1, 3, 256, 256], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let add_out = b.ctx().op(add).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![add_out], vec![], body);
        }
        let mut pass = MovePermutePostEltwisePass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        // the lit RUN line: --move-permute-post-eltwise --canonicalize
        crate::vpux::passes::canonicalizer::CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .expect("canon");

        // the lit CHECK form: two input PermuteCasts, the Add in the
        // MAPPED shape (tensor<1x256x3x256>), one output MemPermute
        // above the return
        let mut add_count = 0;
        let mut mp_count = 0;
        let mut pc_count = 0;
        for op in ctx.walk_block(body) {
            let n = ctx.op(op).name.to_string();
            if n == "IE.Add" {
                add_count += 1;
                let out = ctx.op(op).results[0];
                let shape = ctx.value(out).ty.shape.raw().to_vec();
                assert_eq!(shape, vec![1, 256, 3, 256], "the mapped eltwise shape");
            }
            if n == "IE.MemPermute" {
                mp_count += 1;
            }
            if n == "IE.PermuteCast" {
                pc_count += 1;
            }
        }
        assert_eq!(add_count, 1);
        assert_eq!(mp_count, 1, "the output MemPermute");
        assert_eq!(pc_count, 2, "the two input PermuteCasts");
    }

    /// LFM ROUND-31: the use-list invariant pin. The pass's RAUW
    /// helpers (`replace_all_uses_except` /
    /// `replace_uses_where_owner_is_permute_child`) previously called
    /// `ie::set_operand` (which inserts the use into the new value's
    /// list) AND THEN prepended the same entries again — every moved
    /// use was DOUBLED in the new value's list. On the LFM graph the
    /// doubled (op, operand) entries failed MoveThroughAdd's
    /// hasOneUse gate at the propagate-affine-reshape site, so the
    /// scale conv's output AffineReshape never moved through the mask
    /// Add — the layer-2 SDPA transposition's root (the 2-mismatch
    /// kind-sequence decline of the pinned VPUNN cost vector). This
    /// test pins the exact invariant the doubling broke: every live
    /// op's operand appears in its value's uses list EXACTLY once.
    #[test]
    fn moved_uses_are_registered_exactly_once() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg0 = ctx.add_block_arg(body, f16(vec![1, 3, 256, 256], DimsOrder::NCHW));
        let arg1 = ctx.add_block_arg(body, f16(vec![1, 3, 256, 256], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mp0 = create_mp(
                &mut b,
                body,
                arg0,
                f16(vec![1, 3, 256, 256], DimsOrder::NCHW),
            );
            let mp1 = create_mp(
                &mut b,
                body,
                arg1,
                f16(vec![1, 3, 256, 256], DimsOrder::NCHW),
            );
            let v0 = b.ctx().op(mp0).results[0];
            let v1 = b.ctx().op(mp1).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![v0, v1],
                vec![f16(vec![1, 3, 256, 256], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("numpy".into()));
            // a SECOND consumer of mp1's result — the partial-move
            // path (replaceUsesWithIf's owner-filtered form) fires on
            // the Add's rewiring while this user keeps mp1's value
            let extra = b.create(
                OpName::new("IE", "Multiply"),
                vec![v1, v1],
                vec![f16(vec![1, 3, 256, 256], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(extra, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let add_out = b.ctx().op(add).results[0];
            let extra_out = b.ctx().op(extra).results[0];
            let cat = b.create(
                OpName::new("IE", "Concat"),
                vec![add_out, extra_out],
                vec![f16(vec![2, 3, 256, 256], DimsOrder::NHWC)],
                body,
            );
            b.ctx().set_attr(
                cat,
                "static_offsets",
                Attribute::IntArray(vec![0, 0, 0, 0, 1, 0, 0, 0]),
            );
            let cat_out = b.ctx().op(cat).results[0];
            b.create(OpName::new("func", "return"), vec![cat_out], vec![], body);
        }
        let mut pass = MovePermutePostEltwisePass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        crate::vpux::passes::canonicalizer::CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .expect("canon");

        // THE INVARIANT (the walk's ZEOLITE_DSIE_USE_AUDIT form): for
        // every live op and every operand over an op-result value, the
        // (op, index) use entry appears EXACTLY once in that value's
        // uses list.
        let mut checked = 0usize;
        for op in ctx.walk_block(body) {
            let od = ctx.op(op);
            for (idx, &v) in od.operands.iter().enumerate() {
                if !matches!(
                    ctx.values[v.0 as usize].def,
                    crate::vpux::ir::ValueDef::OpResult { .. }
                ) {
                    continue;
                }
                let n = ctx.values[v.0 as usize]
                    .uses
                    .iter()
                    .filter(|u| u.op == op && u.operand == idx)
                    .count();
                assert_eq!(
                    n, 1,
                    "use-list corruption: {}/{} operand {idx} reads value {v:?} with {n} \
                     use entries (expected exactly 1)",
                    od.name.dialect, od.name.op
                );
                checked += 1;
            }
        }
        assert!(checked > 0, "the graph must exercise operand rewiring");
    }

    /// The one-input form (@MovePermutePostAddWithOneInput): the SAME
    /// MemPermute feeding both Add operands collapses to one
    /// PermuteCast.
    #[test]
    fn move_permute_post_add_one_input() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg0 = ctx.add_block_arg(body, f16(vec![1, 3, 256, 256], DimsOrder::NCHW));
        {
            let mut b = OpBuilder::new(&mut ctx);
            let mp0 = create_mp(
                &mut b,
                body,
                arg0,
                f16(vec![1, 3, 256, 256], DimsOrder::NCHW),
            );
            let v0 = b.ctx().op(mp0).results[0];
            let add = b.create(
                OpName::new("IE", "Add"),
                vec![v0, v0],
                vec![f16(vec![1, 3, 256, 256], DimsOrder::NHWC)],
                body,
            );
            b.ctx()
                .set_attr(add, "auto_broadcast", Attribute::Opaque("numpy".into()));
            let add_out = b.ctx().op(add).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![add_out], vec![], body);
        }
        let mut pass = MovePermutePostEltwisePass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        crate::vpux::passes::canonicalizer::CanonicalizerPass
            .run(&mut ctx, &PassContext::default())
            .expect("canon");
        // the lit CHECK form: ONE shared input PermuteCast + the
        // output MemPermute
        let pc_count = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "PermuteCast")
            .count();
        let mp_count = ctx
            .walk_block(body)
            .iter()
            .filter(|&&o| ctx.op(o).name.op == "MemPermute")
            .count();
        assert_eq!(pc_count, 1, "the single shared PermuteCast");
        assert_eq!(mp_count, 1, "the output MemPermute");
    }

    /// The decline: an f32 eltwise is not an NCE target (:251-254).
    #[test]
    fn f32_eltwise_declines() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let arg0 = ctx.add_block_arg(
            body,
            NdType::new(
                Shape(vec![1, 3, 8, 8]),
                DimsOrder::NCHW,
                ElemType::F32,
                MemoryKind::DDR,
            ),
        );
        {
            let mut b = OpBuilder::new(&mut ctx);
            let out_ty = NdType::new(
                Shape(vec![1, 8, 8, 3]),
                DimsOrder::NHWC,
                ElemType::F32,
                MemoryKind::DDR,
            );
            let mp = b.create(
                OpName::new("IE", "MemPermute"),
                vec![arg0],
                vec![out_ty.clone()],
                body,
            );
            b.ctx()
                .set_attr(mp, "dst_order", Attribute::Opaque("NHWC".into()));
            b.ctx()
                .set_attr(mp, "mem_perm", Attribute::Opaque("[0, 2, 3, 1]".into()));
            let v0 = b.ctx().op(mp).results[0];
            let add = b.create(OpName::new("IE", "Add"), vec![v0, v0], vec![out_ty], body);
            let add_out = b.ctx().op(add).results[0];
            let _ret = b.create(OpName::new("func", "return"), vec![add_out], vec![], body);
        }
        let mut pass = MovePermutePostEltwisePass;
        pass.run(&mut ctx, &PassContext::default()).expect("pass");
        // unchanged: the Add still reads the MemPermutes directly
        let add = ctx
            .walk_block(body)
            .into_iter()
            .find(|&o| ctx.op(o).name.op == "Add")
            .unwrap();
        let in0 = ctx.op(add).operands[0];
        let def = ctx.defining_op(in0).unwrap();
        assert_eq!(ctx.op(def).name.op, "MemPermute");
    }

    /// MILE-18: `isSplatConstant` resolves through the folded-cast
    /// STORAGE element (content.cpp:625-643 inferFinalTypeAndSplat —
    /// the base buffer's splatness at the BASE width, propagated; the
    /// substrate's moveBuffer consts carry f32-source bytes under an
    /// f16 type). A [12,1,1,1]f16-typed const whose 48-byte window is
    /// a 4-byte splat IS a splat — the declared-width check read the
    /// alternating f16 halfwords and declined (the 28-class root: the
    /// GroupConvolution arm of 207 never fired).
    #[test]
    fn is_splat_constant_resolves_the_storage_element() {
        let mut ctx = IrContext::default();
        let body = build_func(&mut ctx);
        let w;
        {
            let mut b = OpBuilder::new(&mut ctx);
            w = b.create(
                OpName::new("const", "Declare"),
                vec![],
                vec![f16(vec![12, 1, 1, 1], DimsOrder::NCHW)],
                body,
            );
        }
        let _ = body;
        // the 1/sqrt(128) f32 scale, 12 x 4 bytes — the dump-pinned form
        let scale = 0.088388346f32;
        ctx.set_attr(
            w,
            "content_bytes",
            Attribute::Bytes(
                (0..12)
                    .flat_map(|_| scale.to_le_bytes())
                    .collect::<Vec<u8>>()
                    .into(),
            ),
        );
        ctx.set_attr(w, "storage_elem", Attribute::Str("f32".into()));
        assert!(is_splat_constant(&ctx, w));
        // without the stamp the declared f16 width governs: the same
        // bytes are alternating halfwords — NOT a splat
        ctx.set_attr(w, "storage_elem", Attribute::Str("f16".into()));
        assert!(!is_splat_constant(&ctx, w));
    }
}
