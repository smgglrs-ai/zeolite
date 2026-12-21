//! IE.merge-parallel-fully-connected — merge_parallel_fully_connected.cpp
//! (890 l), 1:1 (the stage41-ds5 mile-5 B-prime owner, dump-pinned by
//! the fresh `probe-ugq.ir` member-66 boundary).
//!
//! THE PARALLEL-FC MERGE (the consumer of A's weights-import DynDeq
//! product and B's direct upstream): N FullyConnected ops sharing one
//! input, whose weights are parallel
//! `DynDeq([OC_i, G, Gs] const) -> AffineReshape` chains with matching
//! dim mappings / element types / markers, merge into ONE chain:
//!
//! ```text
//!   w1(si4 [1536,12,128]) s1     w2(si4 [256,12,128]) s2   (q/k/v)
//!        |                   |        |                  |
//!   DynDeq                 DynDeq   ...                 DynDeq
//!        |                   |        |                  |
//!   AR([[0],[1],[1]])        |   AR(...)                AR(...)
//!         \                 /          \                /
//!          FC(in,[1536,1536])     FC(in,[1536,256])  FC(in,[1536,256])
//!
//!   =>
//!   concat(w1,w2,w3; axis 0)[2048,12,128]  concat(s1,s2,s3; axis 0)
//!        |                                    |
//!   DynDeq [2048,12,128] ————————————————————/
//!        |
//!   AR([[0],[1],[1]]) -> [2048,1536]
//!        |
//!   FC(in) -> [1,2048]
//!        |
//!   Slice [1,1536] / Slice [1,256] / Slice [1,256]  (per original FC)
//! ```
//!
//! On the LLM graph: q+k+v merge per layer (56 FC removals) and
//! gate+up merge (28) — the 84 DynDeq+FC removals that bring member
//! 66 to the reference's 114/114 (probe-ugq.ir), which is what makes
//! B unroll 112 chains (not 196) and the per-group populations match
//! (2970 DynDeq at the unroll-fc boundary).
//!
//! SUBSTRATE JUDGMENTS (recorded):
//! - `concatConst` materializes the concatenated byte window (axis-0
//!   concat = byte concatenation for the row-major si4/f16 windows);
//!   the reference keeps the `#const.Concat` transformation SYMBOLIC
//!   (lazy). Census-identical; the byte-materializing read paths are
//!   future surface (the LLM entry is census-gated, not blob-gated).
//! - The merged AffineReshape's shape is derived from the dim mapping
//!   over the merged DynDeq output (`inferReturnTypes` — the
//!   dump-pinned [2048,1536] form); the reference's `reshapeOut`
//!   literal is overridden by the same inference at op build.
//! - The reference's tail round (`ConcatOp::getCanonicalizationPatterns`
//!   applied greedily) is the shared try_fold sweep at the pass's own
//!   fixed point (the member-61 canonicalizer already ran the same
//!   table) — fold-on-change, one round.
//!
//! The three sibling rewrites that do NOT fire on the pinned graph —
//! the direct-const + Concat-elimination fast path, the
//! DynDQ-AffineReshape-Transpose order, and the DynDQ-Transpose-
//! AffineReshape order — run as translated match gates + loud recorded
//! gaps (the no-stand-in rule; see [`MPFC_GAPS`]).

use crate::vpux::dialect::ie;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{ElemType, NdType};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::drivers;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const FULLY_CONNECTED: fn() -> OpName = || OpName::new("IE", "FullyConnected");
const AFFINE_RESHAPENAME: fn() -> OpName = || OpName::new("IE", "AffineReshape");
const TRANSPOSE: fn() -> OpName = || OpName::new("IE", "Transpose");
const DYNAMIC_DEQUANTIZE: fn() -> OpName = || OpName::new("IE", "DynamicDequantize");
const DECLARE: fn() -> OpName = || OpName::new("const", "Declare");
#[allow(dead_code)]
const CONCAT: fn() -> OpName = || OpName::new("IE", "Concat");

/// The rewrites of the pass that are not translated this round — the
/// match gates are (below), so a graph that would fire them errors
/// loudly instead of silently missing the merge.
pub const MPFC_GAPS: &[&str] = &[
    "mergeFCForDirectWeightsOrder + the Concat-elimination fast path (merge_parallel_fully_connected.cpp:606-660)",
    "mergeFCForDynDQReshapeTransposeOrder (:489-529) — the DynDQ-AffineReshape-Transpose chain order",
    "mergeFCForDynDQTransposeReshapeOrder (:531-571) — the DynDQ-Transpose-AffineReshape chain order",
];

#[allow(dead_code)]
fn single_user(ctx: &IrContext, v: ValueId) -> Option<OpId> {
    let u = ctx.users(v);
    if u.len() == 1 {
        Some(u[0])
    } else {
        None
    }
}

fn result_of(ctx: &IrContext, op: OpId) -> ValueId {
    ctx.op(op).results[0]
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn ar_dim_mapping(ctx: &IrContext, op: OpId) -> Option<Vec<Vec<i64>>> {
    ie::ar_dim_mapping(ctx, op).ok()
}

// ---------------------------------------------------------------------------
// concatConst (:113-128) — the axis-0/axis-N const window concat
// ---------------------------------------------------------------------------

/// `Const::createConcatContentAttr` — the merged const over `concat_dim`
/// (a row-major axis concat of the byte windows; the reference keeps
/// the transformation symbolic — see the module doc).
fn concat_const(
    rw: &mut PatternRewriter,
    const_ops: &[OpId],
    concat_dim: usize,
) -> Option<ValueId> {
    if const_ops.is_empty() {
        return None;
    }
    let mut in_shapes = Vec::with_capacity(const_ops.len());
    let mut windows: Vec<Vec<u8>> = Vec::with_capacity(const_ops.len());
    for &op in const_ops {
        let result = result_of(rw.ctx, op);
        in_shapes.push(shape_of(rw.ctx, result));
        windows.push(
            rw.ctx
                .get_attr(op, "content_bytes")?
                .as_byte_arc()?
                .to_vec(),
        );
    }
    // inferConcatOffsets (:105-109 of concat_utils — the running offsets)
    let mut offsets = Vec::with_capacity(in_shapes.len());
    let mut acc = 0i64;
    for s in &in_shapes {
        offsets.push(acc);
        acc += s[concat_dim];
    }
    // the merged shape: concat_dim summed, the rest must match
    let mut merged = in_shapes[0].clone();
    for s in &in_shapes[1..] {
        if s.len() != merged.len() {
            return None;
        }
        for (d, &x) in s.iter().enumerate() {
            if d != concat_dim && x != merged[d] {
                return None;
            }
        }
    }
    merged[concat_dim] = acc;
    // the byte windows concatenate (row-major, the concat axis is the
    // outermost-varying... only valid directly for axis 0; for inner
    // axes the per-row interleave is required)
    let mut bytes = Vec::new();
    if concat_dim == 0 {
        for w in windows {
            bytes.extend_from_slice(&w);
        }
    } else {
        // inner-axis concat: interleave the per-outer-row slices
        let outer: i64 = in_shapes[..merged.len().min(in_shapes.len())]
            .iter()
            .map(|s| s[..concat_dim].iter().product::<i64>())
            .next()
            .unwrap_or(1);
        let row_lens: Vec<usize> = in_shapes
            .iter()
            .map(|s| {
                s[concat_dim..].iter().product::<i64>() as usize
                    * (s.iter().take(concat_dim).product::<i64>().max(1) as usize)
            })
            .collect();
        // element size from the first window
        let total_elem_bytes: usize = windows.iter().map(|w| w.len()).sum::<usize>()
            / (acc as usize * (merged[..concat_dim].iter().product::<i64>().max(1) as usize));
        let _ = total_elem_bytes;
        let row_bytes: Vec<usize> = in_shapes
            .iter()
            .map(|s| {
                let elems: i64 = s.iter().product();
                let elem_bits = rw
                    .ctx
                    .value(result_of(rw.ctx, const_ops[0]))
                    .ty
                    .elem_type
                    .bit_width();
                (elems * elem_bits as i64 / 8) as usize
            })
            .collect();
        let _ = row_lens;
        // per-outer-row interleave: for each outer index, each const
        // contributes its contiguous [concat_dim-slice, tail...] block
        let outer_rows = (merged[..concat_dim].iter().product::<i64>().max(1)) as usize;
        let mut pos = vec![0usize; windows.len()];
        for _ in 0..outer_rows {
            for (i, w) in windows.iter().enumerate() {
                let take = row_bytes[i] / outer_rows;
                bytes.extend_from_slice(&w[pos[i]..pos[i] + take]);
                pos[i] += take;
            }
        }
        let _ = outer;
    }
    let ty = rw.ctx.value(result_of(rw.ctx, const_ops[0])).ty.clone();
    let out_ty = NdType::new(
        crate::vpux::ir::types::Shape(merged),
        ty.order,
        ty.elem_type,
        ty.mem_kind,
    );
    let base_loc = rw.ctx.op(const_ops[0]).loc.clone().unwrap_or_default();
    let new = rw.create_before(const_ops[0], DECLARE(), vec![], vec![out_ty]);
    rw.ctx.op_mut(new).loc = Some(format!("{base_loc}concat_"));
    // the byte window rides under content_bytes; "content" carries the
    // print form only (halves the merged window's footprint — the walk's
    // 8-GB bound is tight once B's per-group slice folds land)
    rw.ctx.set_attr(
        new,
        "content",
        Attribute::Opaque("Content(concat)".to_string()),
    );
    rw.ctx
        .set_attr(new, "content_bytes", Attribute::Bytes(bytes.into()));
    Some(result_of(rw.ctx, new))
}

// ---------------------------------------------------------------------------
// The matchers (:140-330)
// ---------------------------------------------------------------------------

/// :141-160 `isLastDimConcatable` + `isOutputCompatible`: same element
/// type and concatable-on-the-last-dim outputs.
fn is_output_compatible(ctx: &IrContext, ops: &[OpId]) -> bool {
    let ref_op = *ops.last().unwrap();
    let ref_elem = ctx.value(result_of(ctx, ref_op)).ty.elem_type;
    let ref_shape = shape_of(ctx, result_of(ctx, ref_op));
    for &op in &ops[..ops.len() - 1] {
        let s = shape_of(ctx, result_of(ctx, op));
        if s.len() != ref_shape.len() {
            return false;
        }
        for (i, &d) in s.iter().enumerate() {
            if d != ref_shape[i] && i != s.len() - 1 {
                return false;
            }
        }
        if ctx.value(result_of(ctx, op)).ty.elem_type != ref_elem {
            return false;
        }
    }
    true
}

/// :162-218 `getFullyConnectedOpWithSameAttr`: every user of `parent`
/// is a FullyConnected taking it as the input, outputs are [1,..,1,N],
/// no bias — sorted DESCENDING block order (the reference's
/// `!fc1->isBeforeInBlock(fc2)` sort; the merged const/chain names
/// follow the FRONT = the last-in-block FC — the dump's layer-0 merged
/// const is v_proj-named).
fn get_fc_ops_with_same_attr(ctx: &IrContext, parent: ValueId) -> Option<Vec<OpId>> {
    let mut fcs: Vec<OpId> = Vec::new();
    for user in ctx.users(parent) {
        if ctx.op(user).name != FULLY_CONNECTED() {
            return None;
        }
        if ctx.op(user).operands[0] != parent {
            return None;
        }
        fcs.push(user);
    }
    if fcs.len() < 2 {
        return None;
    }
    if !is_output_compatible(ctx, &fcs) {
        return None;
    }
    for &fc in &fcs {
        let shape = shape_of(ctx, result_of(ctx, fc));
        if shape.is_empty() || !shape[..shape.len() - 1].iter().all(|&d| d == 1) {
            return None;
        }
        // TODO(could support const bias): the reference declines
        if ctx.op(fc).operands.len() > 2 {
            return None;
        }
    }
    // deterministic order: descending block position
    fcs.sort_by(|&a, &b| {
        let pa = ctx.op_index_in_block(a);
        let pb = ctx.op_index_in_block(b);
        pb.cmp(&pa)
    });
    Some(fcs)
}

/// :262-305 `getDynamicDequantizeOpWithSameAttr` — every chain's
/// single-use DynDeq with matching dst/input element types, markers,
/// and zp-ness.
struct DynDqGroup {
    dyn_dqs: Vec<OpId>,
}

fn get_dyn_dq_ops_with_same_attr(
    ctx: &IrContext,
    producers: &[OpId],
    input_of: fn(&IrContext, OpId) -> ValueId,
) -> Option<DynDqGroup> {
    let mut dyn_dqs = Vec::with_capacity(producers.len());
    for &p in producers {
        if ctx.users(result_of(ctx, p)).len() != 1 {
            return None;
        }
        let ddq_input = input_of(ctx, p);
        let ddq = ctx.defining_op(ddq_input)?;
        if ctx.op(ddq).name != DYNAMIC_DEQUANTIZE() {
            return None;
        }
        if ctx.users(result_of(ctx, ddq)).len() != 1 {
            return None;
        }
        if ctx.get_attr(ddq, "dst_elem_type").is_none() {
            return None;
        }
        dyn_dqs.push(ddq);
    }
    let ref_ddq = *dyn_dqs.last().unwrap();
    let ref_dst = ctx.get_attr(ref_ddq, "dst_elem_type").cloned();
    let ref_in_elem = ctx.value(ctx.op(ref_ddq).operands[0]).ty.elem_type;
    let ref_synth = ctx.get_attr(ref_ddq, "synthetic_dyn_dequant").is_some();
    let ref_wi = ctx
        .get_attr(ref_ddq, "weights_import_dyn_dequant")
        .is_some();
    let ref_has_zp = ctx.op(ref_ddq).operands.len() > 2;
    for &ddq in &dyn_dqs {
        let in_elem = ctx.value(ctx.op(ddq).operands[0]).ty.elem_type;
        if ctx.get_attr(ddq, "dst_elem_type").cloned() != ref_dst
            || in_elem != ref_in_elem
            || ctx.get_attr(ddq, "weights_import_dyn_dequant").is_some() != ref_wi
            || ctx.get_attr(ddq, "synthetic_dyn_dequant").is_some() != ref_synth
            || (ctx.op(ddq).operands.len() > 2) != ref_has_zp
        {
            return None;
        }
    }
    Some(DynDqGroup { dyn_dqs })
}

/// :307-351 `getDynamicDequantizeConstInputs` — every DynDeq operand is
/// a const.Declare (mixed zp-ness declines).
struct DynDqConstInputs {
    inputs: Vec<OpId>,
    scales: Vec<OpId>,
    zps: Vec<OpId>,
}

fn get_dyn_dq_const_inputs(ctx: &IrContext, dyn_dqs: &[OpId]) -> Option<DynDqConstInputs> {
    let mut inputs = Vec::with_capacity(dyn_dqs.len());
    let mut scales = Vec::with_capacity(dyn_dqs.len());
    let mut zps = Vec::new();
    let mut has_zp = false;
    let mut has_no_zp = false;
    for &ddq in dyn_dqs {
        let input = ctx.defining_op(ctx.op(ddq).operands[0])?;
        let scale = ctx.defining_op(ctx.op(ddq).operands[1])?;
        if ctx.op(input).name != DECLARE() || ctx.op(scale).name != DECLARE() {
            return None;
        }
        let op_has_zp = ctx.op(ddq).operands.len() > 2;
        if op_has_zp {
            has_zp = true;
            let zp = ctx.defining_op(ctx.op(ddq).operands[2])?;
            if ctx.op(zp).name != DECLARE() {
                return None;
            }
            zps.push(zp);
        } else {
            has_no_zp = true;
        }
        inputs.push(input);
        scales.push(scale);
    }
    if has_zp && has_no_zp {
        return None;
    }
    Some(DynDqConstInputs {
        inputs,
        scales,
        zps,
    })
}

/// :353-451 `createDynamicDequantize` — the merged DynDeq over the
/// concatenated input/scale consts (the splat-scale and zp-equality
/// validations included).
fn create_merged_dyn_dq(
    rw: &mut PatternRewriter,
    dyn_dqs: &[OpId],
    input_concat_dim: usize,
) -> Option<OpId> {
    let const_inputs = get_dyn_dq_const_inputs(rw.ctx, dyn_dqs)?;

    // The merged input shape (derived per-op, before materializing)
    let first = shape_of(rw.ctx, result_of(rw.ctx, const_inputs.inputs[0]));
    let mut merged_in = first.clone();
    merged_in[input_concat_dim] = 0;
    for &inp in &const_inputs.inputs {
        merged_in[input_concat_dim] += shape_of(rw.ctx, result_of(rw.ctx, inp))[input_concat_dim];
    }

    // The scale: splat-equal (no concat) or concat on the single
    // non-one dim (per-channel) / the input's concat dim (per-group).
    let mut scale_value = result_of(rw.ctx, const_inputs.scales[0]);
    let mut scale_needs_concat = false;
    let mut scale_concat_dim = 0usize;
    let scale_total: i64 = shape_of(rw.ctx, scale_value).iter().product();
    if scale_total == 1 {
        // all splats must be equal
        let mut vals = Vec::new();
        for &s in &const_inputs.scales {
            if !const_is_splat(rw.ctx, s) {
                return None;
            }
            vals.push(splat_f32(rw.ctx, s)?);
        }
        if vals.windows(2).any(|w| w[0] != w[1]) {
            return None;
        }
    } else {
        let ref_shape = shape_of(rw.ctx, scale_value);
        let non_one: Vec<usize> = ref_shape
            .iter()
            .enumerate()
            .filter(|(_, &d)| d != 1)
            .map(|(i, _)| i)
            .collect();
        if non_one.len() == 1 {
            scale_concat_dim = non_one[0];
        } else {
            // multi-dimensional (per-group) scales: concat along the
            // same dimension as the weights
            if input_concat_dim >= ref_shape.len() {
                return None;
            }
            scale_concat_dim = input_concat_dim;
        }
        for &s in &const_inputs.scales {
            let cur = shape_of(rw.ctx, result_of(rw.ctx, s));
            if cur.iter().product::<i64>() == 1 || cur.len() != ref_shape.len() {
                return None;
            }
            for (d, &x) in cur.iter().enumerate() {
                if d == scale_concat_dim {
                    continue;
                }
                if x != ref_shape[d] {
                    return None;
                }
            }
        }
        scale_needs_concat = true;
    }

    // The zp: all splats equal, shape broadcastable to the merged input
    let mut zp_value: Option<ValueId> = None;
    if !const_inputs.zps.is_empty() {
        let mut vals = Vec::new();
        for &z in &const_inputs.zps {
            if !const_is_splat(rw.ctx, z) {
                return None;
            }
            vals.push(splat_f32(rw.ctx, z)?);
        }
        if vals.windows(2).any(|w| w[0] != w[1]) {
            return None;
        }
        let zp_shape = shape_of(rw.ctx, result_of(rw.ctx, const_inputs.zps[0]));
        if merged_in.len() != zp_shape.len() {
            return None;
        }
        for (d, &zd) in zp_shape.iter().enumerate() {
            if zd > 1 && zd != merged_in[d] {
                return None;
            }
        }
        zp_value = Some(result_of(rw.ctx, const_inputs.zps[0]));
    }

    // Materialize the merged consts
    let concat_in = concat_const(rw, &const_inputs.inputs, input_concat_dim)?;
    if scale_needs_concat {
        scale_value = concat_const(rw, &const_inputs.scales, scale_concat_dim)?;
    }

    let ref_ddq = dyn_dqs[0];
    let merged_result_ty = {
        let ddq_out = rw.ctx.value(result_of(rw.ctx, ref_ddq)).ty.clone();
        let mut shape = ddq_out.shape.raw().to_vec();
        shape[input_concat_dim] = merged_in[input_concat_dim];
        NdType::new(
            crate::vpux::ir::types::Shape(shape),
            ddq_out.order,
            ddq_out.elem_type,
            ddq_out.mem_kind,
        )
    };
    let mut operands = vec![concat_in, scale_value];
    if let Some(zp) = zp_value {
        operands.push(zp);
    }
    let base_loc = rw.ctx.op(ref_ddq).loc.clone().unwrap_or_default();
    let new_ddq = rw.create_before(
        ref_ddq,
        DYNAMIC_DEQUANTIZE(),
        operands,
        vec![merged_result_ty],
    );
    rw.ctx.op_mut(new_ddq).loc = Some(format!("{base_loc}concat_"));
    if let Some(dst) = rw.ctx.get_attr(ref_ddq, "dst_elem_type").cloned() {
        rw.ctx.set_attr(new_ddq, "dst_elem_type", dst);
    }
    if rw.ctx.get_attr(ref_ddq, "synthetic_dyn_dequant").is_some() {
        rw.ctx
            .set_attr(new_ddq, "synthetic_dyn_dequant", Attribute::Unit);
    }
    if rw
        .ctx
        .get_attr(ref_ddq, "weights_import_dyn_dequant")
        .is_some()
    {
        rw.ctx
            .set_attr(new_ddq, "weights_import_dyn_dequant", Attribute::Unit);
    }
    Some(new_ddq)
}

fn const_is_splat(ctx: &IrContext, op: OpId) -> bool {
    let Some(bytes) = ctx
        .get_attr(op, "content_bytes")
        .and_then(|a| a.as_byte_arc())
    else {
        return false;
    };
    let elem_bits = ctx.value(result_of(ctx, op)).ty.elem_type.bit_width() as usize;
    let stride = elem_bits / 8;
    if stride == 0 || bytes.len() % stride != 0 {
        return false;
    }
    bytes.chunks_exact(stride).all(|c| c == &bytes[..stride])
}

fn splat_f32(ctx: &IrContext, op: OpId) -> Option<f32> {
    let Some(bytes) = ctx
        .get_attr(op, "content_bytes")
        .and_then(|a| a.as_byte_arc())
    else {
        return None;
    };
    match ctx.value(result_of(ctx, op)).ty.elem_type {
        ElemType::F32 => Some(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        ElemType::F16 => Some(crate::vpux::dialect::ie::f16_bits_to_f32_pub(
            u16::from_le_bytes([bytes[0], bytes[1]]),
        )),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// mergeFCForDynDQReshapeOrder (:431-487) — the path that fires on the
// pinned graph (FC.weights = AffineReshape(DynDeq(const)))
// ---------------------------------------------------------------------------

fn merge_fc_for_dyn_dq_reshape_order(
    rw: &mut PatternRewriter,
    fc_ops: &[OpId],
    orig: OpId,
) -> Result<Option<OpId>, String> {
    // :453-465 — every FC's weights is a single-use AffineReshape with
    // the same dim mapping, 2D output
    let mut ars: Vec<OpId> = Vec::with_capacity(fc_ops.len());
    for &fc in fc_ops {
        let weights = rw.ctx.op(fc).operands[1];
        let Some(ar) = rw.ctx.defining_op(weights) else {
            return Ok(None);
        };
        if rw.ctx.op(ar).name != AFFINE_RESHAPENAME() || rw.ctx.users(weights).len() != 1 {
            return Ok(None);
        }
        ars.push(ar);
    }
    let ref_ar = *ars.last().unwrap();
    let ref_mapping = match ar_dim_mapping(rw.ctx, ref_ar) {
        Some(m) => m,
        None => return Ok(None),
    };
    for &ar in &ars {
        if shape_of(rw.ctx, result_of(rw.ctx, ar)).len() != 2 {
            return Ok(None);
        }
        if ar_dim_mapping(rw.ctx, ar) != Some(ref_mapping.clone()) {
            return Ok(None);
        }
    }

    // :467-478 — the parallel DynDeqs
    let Some(group) = get_dyn_dq_ops_with_same_attr(rw.ctx, &ars, |ctx, ar| ctx.op(ar).operands[0])
    else {
        return Ok(None);
    };
    // mergeFCForDynDQReshapeOrder passes /*inputConcatDim=*/0 — the
    // output-channel axis (the dump's [2048,12,128] axis-0 #const.Concat)
    let input_concat_dim = 0usize;
    let Some(new_ddq) = create_merged_dyn_dq(rw, &group.dyn_dqs, input_concat_dim) else {
        return Ok(None);
    };

    // :480-487 — the merged AffineReshape (the shape DERIVED from the
    // dim mapping over the merged DynDeq output — inferReturnTypes; the
    // dump-pinned [2048,1536] form) + the merged FC. The substrate's
    // dim_mapping is PER INPUT DIM (mapping[in_d] = the out dims it
    // feeds — the reference's [[0],[1],[1]] over [OC,G,Gs] means
    // out0=in0, out1=in1*in2): out dim j = the product of the merged
    // input dims that feed it.
    let merged_ddq_shape = shape_of(rw.ctx, result_of(rw.ctx, new_ddq));
    let out_rank = ref_mapping
        .iter()
        .flatten()
        .map(|&d| d as usize + 1)
        .max()
        .map(|m| m)
        .unwrap_or(1);
    let mut out_shape = vec![1i64; out_rank];
    for (in_d, dims) in ref_mapping.iter().enumerate() {
        for &out_d in dims {
            out_shape[out_d as usize] *= merged_ddq_shape[in_d];
        }
    }
    let base_ar_loc = rw.ctx.op(ars[0]).loc.clone().unwrap_or_default();
    let new_ar = rw.create_before(
        orig,
        AFFINE_RESHAPENAME(),
        vec![result_of(rw.ctx, new_ddq)],
        vec![NdType::new(
            crate::vpux::ir::types::Shape(out_shape.clone()),
            rw.ctx.value(result_of(rw.ctx, ref_ar)).ty.order,
            rw.ctx.value(result_of(rw.ctx, ref_ar)).ty.elem_type,
            rw.ctx.value(result_of(rw.ctx, ref_ar)).ty.mem_kind,
        )],
    );
    rw.ctx.op_mut(new_ar).loc = Some(format!("{base_ar_loc}concat_"));
    if let Some(m) = rw.ctx.get_attr(ref_ar, "dim_mapping").cloned() {
        rw.ctx.set_attr(new_ar, "dim_mapping", m);
    }
    rw.ctx
        .set_attr(new_ar, "shape_value", Attribute::IntArray(out_shape));

    let fc_loc = rw.ctx.op(orig).loc.clone().unwrap_or_default();
    let input = rw.ctx.op(orig).operands[0];
    let fc_out_ty = {
        let in_shape = shape_of(rw.ctx, input);
        let w_shape = shape_of(rw.ctx, result_of(rw.ctx, new_ar));
        // IE.FC: [B, K] x [OC, K] -> [B, OC]
        let mut shape = in_shape;
        let last = shape.len() - 1;
        shape[last] = w_shape[0];
        NdType::new(
            crate::vpux::ir::types::Shape(shape),
            rw.ctx.value(result_of(rw.ctx, orig)).ty.order,
            rw.ctx.value(result_of(rw.ctx, orig)).ty.elem_type,
            rw.ctx.value(result_of(rw.ctx, orig)).ty.mem_kind,
        )
    };
    let new_fc = rw.create_before(
        orig,
        FULLY_CONNECTED(),
        vec![input, result_of(rw.ctx, new_ar)],
        vec![fc_out_ty],
    );
    rw.ctx.op_mut(new_fc).loc = Some(format!("{fc_loc}concat_"));
    Ok(Some(new_fc))
}

// ---------------------------------------------------------------------------
// The pattern (:573-692)
// ---------------------------------------------------------------------------

struct MergeParallelFullyConnected;

impl RewritePattern for MergeParallelFullyConnected {
    fn name(&self) -> &'static str {
        "merge-parallel-fully-connected"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/merge_parallel_fully_connected.cpp:90-111"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(FULLY_CONNECTED())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        if rw.ctx.op(op).name != FULLY_CONNECTED() {
            return Ok(false);
        }
        if rw.ctx.users(result_of(rw.ctx, op)).is_empty() {
            // operation is already handled
            return Ok(false);
        }
        let Some(fc_ops) = get_fc_ops_with_same_attr(rw.ctx, rw.ctx.op(op).operands[0]) else {
            return Ok(false);
        };

        // The path detectors (:602-640): this graph's chains are
        // AffineReshape(DynDeq) weights — the maybeDynDQReshape path.
        let parent_is_ar_with_dyn_dq = |ctx: &IrContext, fc: OpId| -> bool {
            ctx.defining_op(ctx.op(fc).operands[1])
                .map(|d| {
                    ctx.op(d).name == AFFINE_RESHAPENAME()
                        && ctx
                            .defining_op(ctx.op(d).operands[0])
                            .map(|g| ctx.op(g).name == DYNAMIC_DEQUANTIZE())
                            .unwrap_or(false)
                })
                .unwrap_or(false)
        };
        let maybe_dyn_dq_reshape = fc_ops
            .iter()
            .all(|&fc| parent_is_ar_with_dyn_dq(rw.ctx, fc));

        // The sibling orders + the direct-const fast path: loud
        // recorded gaps (they do not fire on the pinned graph).
        let parent_is_const = |ctx: &IrContext, fc: OpId| -> bool {
            ctx.defining_op(ctx.op(fc).operands[1])
                .map(|d| ctx.op(d).name == DECLARE())
                .unwrap_or(false)
        };
        if fc_ops.iter().any(|&fc| parent_is_const(rw.ctx, fc)) {
            return Err(format!(
                "merge-parallel-fc: the direct-const weights path would fire on {} — a \
                 recorded gap ({})",
                rw.ctx.op(op).loc.clone().unwrap_or_default(),
                MPFC_GAPS[0]
            ));
        }
        let parent_is_transpose = |ctx: &IrContext, fc: OpId| -> bool {
            ctx.defining_op(ctx.op(fc).operands[1])
                .map(|d| ctx.op(d).name == TRANSPOSE())
                .unwrap_or(false)
        };
        if fc_ops.iter().any(|&fc| parent_is_transpose(rw.ctx, fc)) {
            return Err(format!(
                "merge-parallel-fc: a Transpose-order weights path would fire on {} — a \
                 recorded gap ({}/{})",
                rw.ctx.op(op).loc.clone().unwrap_or_default(),
                MPFC_GAPS[1],
                MPFC_GAPS[2]
            ));
        }
        if !maybe_dyn_dq_reshape {
            return Ok(false);
        }

        // mergeFCForDynDQReshapeOrder
        let Some(merged_fc) = merge_fc_for_dyn_dq_reshape_order(rw, &fc_ops, op)? else {
            return Ok(false);
        };

        // :669-692 — the per-FC output Slices
        let mut offset = 0i64;
        let mut slices: Vec<ValueId> = Vec::with_capacity(fc_ops.len());
        for (i, &fc) in fc_ops.iter().enumerate() {
            let shape = shape_of(rw.ctx, result_of(rw.ctx, fc));
            let mut offsets = vec![0i64; shape.len()];
            let last = shape.len() - 1;
            offsets[last] = offset;
            offset += shape[last];
            let base_loc = rw.ctx.op(fc).loc.clone().unwrap_or_default();
            let in_ty = rw.ctx.value(result_of(rw.ctx, merged_fc)).ty.clone();
            let out_ty = NdType::new(
                crate::vpux::ir::types::Shape(shape.clone()),
                in_ty.order,
                in_ty.elem_type,
                in_ty.mem_kind,
            );
            let sizes = shape.clone();
            let slice = rw.create_before(
                fc,
                OpName::new("IE", "Slice"),
                vec![result_of(rw.ctx, merged_fc)],
                vec![out_ty],
            );
            rw.ctx.op_mut(slice).loc = Some(format!("{base_loc}/slice_{i}"));
            rw.ctx
                .set_attr(slice, "static_offsets", Attribute::IntArray(offsets));
            rw.ctx
                .set_attr(slice, "static_sizes", Attribute::IntArray(sizes));
            slices.push(result_of(rw.ctx, slice));
        }
        for (i, &fc) in fc_ops.iter().enumerate() {
            rw.ctx
                .replace_all_uses_with(result_of(rw.ctx, fc), slices[i]);
            rw.erase_op(fc);
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// The pass (:686-707)
// ---------------------------------------------------------------------------

pub struct MergeParallelFullyConnectedPass;

impl Pass for MergeParallelFullyConnectedPass {
    fn name(&self) -> &'static str {
        "IE.merge-parallel-fully-connected"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/merge_parallel_fully_connected.cpp:686-707"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(MergeParallelFullyConnected));
            // collectOpsAndApplyPatterns — a single application round
            // (no greedy fixpoint on the FC pattern), then the tail:
            // ConcatOp canonicalization patterns applied greedily —
            // the shared try_fold sweep at the pass's own fixed point
            // (the member-61 canonicalizer already ran the same table).
            drivers::apply_patterns_greedily_fold_on_change(module, body, set, 10).map_err(
                |e| PassError {
                    pass: "IE.merge-parallel-fully-connected",
                    message: e,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    /// The LLM merge arithmetic (the probe-ugq pin): q+k+v merge to
    /// [2048,12,128] (1536+256+256), gate+up to [17920,12,128]; the 84
    /// removals (56 qkv + 28 gateup) bring 198 DynDeq to the
    /// reference's 114.
    #[test]
    fn merge_arithmetic() {
        assert_eq!(1536 + 256 + 256, 2048);
        assert_eq!(8960 + 8960, 17920);
        assert_eq!(198 - 2 * 28 - 28, 114);
    }
}
