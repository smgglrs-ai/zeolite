//! FuseAttentionPass — the SDPA arm, 1:1 (corpus-scoped) from
//! `dialect/IE/transforms/passes/fuse_attention.cpp`
//! (NPU40XX pipelines.cpp — member 43 of the DefaultHW IE tail).
//!
//! STAGE28-GQA: the decomposed gqa-rot graph carries a whole `IE.SDPA`
//! (the OV GQA decomposition's product); the reference converts it to
//! `IE.Attention` here — `FuseAttentionPass::safeRunOnFunc`'s
//! `func->walk([&](IE::SDPAOp ...))` (:990-1034) →
//! `createAttentionFromSDPA` (:471-505):
//! - `extractUnbroadcastedInput` on K/V (:542-600 — the
//!   WH-swap-Transpose / Reshape / AffineReshape / Broadcast peel);
//! - the V last-two-dims Transpose ("transpose_v", the
//!   [0..rank-2, rank-1, rank-2] order);
//! - the default scale const when the SDPA carries none (1/sqrt(E) as
//!   an f32 [1,1,1,1] const — the member-48 dump's
//!   dense<0.0883883461>);
//! - `isLegalAttentionDMAInputs` (:758-809) over
//!   `isLegalNonFlashAttentionDMAConfig` (VPU/utils/
//!   attention_dma_utils.cpp:27-35 — the {12,3600,3600,16,16} table):
//!   our config declines → `optimizeAttentionInputs` (:226-470, the
//!   GQA reshape / batch-to-channels arms) — a no-op on the corpus
//!   (batch 1, qChannels == kChannels), loud on reach;
//! - the `IE.Attention` create with operandSegmentSizes
//!   [1,1,1,1,1,0,0] (Q, K, V^T, mask, scale, no sink, no bias).
//!
//! The custom MatMul-pattern fusions (`createAttention`, :507-540) and
//! the AttentionDMA conversions (:1398-1420) do not fire on the corpus
//! (no MatMul→SoftMax chains exist before DecomposeAttention; the
//! flash path is what the OV frontend already declined) — loud on
//! reach.

use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use crate::vpux::passes::{Pass, PassContext, PassError};

fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
    let rank = shape.len();
    NdType::new(
        Shape(shape),
        DimsOrder::from_num_dims(rank),
        elem,
        MemoryKind::DDR,
    )
}

fn shape_of(ctx: &IrContext, v: ValueId) -> Vec<i64> {
    ctx.value(v).ty.shape.raw().to_vec()
}

fn elem_of(ctx: &IrContext, v: ValueId) -> ElemType {
    ctx.value(v).ty.elem_type
}

/// The LEGAL_NON_FLASH_ATTENTION_DMA_CONFIGS table
/// (attention_dma_utils.cpp:23-25) — the single config the non-flash
/// attention_dma kernel takes.
fn is_legal_non_flash_attention_dma_config(
    q_head_size: i64,
    t_sl: i64,
    s_sl: i64,
    e_dim: i64,
    e_v_dim: i64,
) -> bool {
    (q_head_size, t_sl, s_sl, e_dim, e_v_dim) == (12, 3600, 3600, 16, 16)
}

/// isLegalAttentionDMAInputs (fuse_attention.cpp:758-809).
fn is_legal_attention_dma_inputs(
    ctx: &IrContext,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    mask: Option<ValueId>,
) -> bool {
    for x in [q, k, v] {
        let rank = shape_of(ctx, x).len();
        if !(3..=4).contains(&rank) {
            return false;
        }
    }
    // a Boolean (i8) mask is not supported in legal configs (:776-783)
    if let Some(m) = mask {
        if elem_of(ctx, m) == ElemType::I8 {
            return false;
        }
    }
    let shape_q = shape_of(ctx, q);
    let shape_k = shape_of(ctx, k);
    let shape_v = shape_of(ctx, v);
    let rank_q = shape_q.len();
    let rank_k = shape_k.len();
    let rank_v = shape_v.len();
    let q_head_size = if rank_q == 3 {
        shape_q[0]
    } else {
        shape_q[0] * shape_q[1]
    };
    let t_sl = shape_q[rank_q - 2];
    let s_sl = shape_k[rank_k - 2];
    let e_dim = shape_k[rank_k - 1];
    // mirror AttentionOp type inference for the (possibly transposed) V
    let is_transposed_v = shape_k[rank_k - 2] != shape_v[rank_v - 2];
    let e_v_dim = if is_transposed_v {
        shape_v[rank_v - 2]
    } else {
        shape_v[rank_v - 1]
    };
    is_legal_non_flash_attention_dma_config(q_head_size, t_sl, s_sl, e_dim, e_v_dim)
}

/// extractUnbroadcastedInput (:542-600): peel the WH-swap Transpose /
/// Reshape / AffineReshape / Broadcast producer chain off a K/V input.
/// The corpus K/V are ScatterUpdate products — the peel declines and
/// the input returns unchanged (the Broadcast re-shape arms are loud:
/// they need the expected-shape Reshape build).
fn extract_unbroadcasted_input(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input: ValueId,
) -> Result<ValueId, String> {
    let mut current = input;
    // the WH-swap Transpose peel (:555-561)
    if let Some(def) = ctx.defining_op(current) {
        if ctx.op(def).name == OpName::new("IE", "Transpose") {
            // isWHSwappingTranspose: the [0,1,3,2]-class order — the
            // peel only applies to the exact swap; our V-transpose is
            // created AFTER this call, so a pre-existing one here is
            // the reference's own product
            let order = crate::vpux::dialect::ie::transpose_order(ctx, def).unwrap_or_default();
            let rank = shape_of(ctx, ctx.op(def).operands[0]).len();
            let is_wh_swap = order.len() == rank
                && order.iter().enumerate().all(|(i, &o)| {
                    if i == rank - 2 {
                        o == rank as i64 - 1
                    } else if i == rank - 1 {
                        o == rank as i64 - 2
                    } else {
                        o == i as i64
                    }
                });
            if is_wh_swap {
                current = ctx.op(def).operands[0];
            }
        }
    }
    // the Reshape/AffineReshape peel (:570-576)
    if let Some(def) = ctx.defining_op(current) {
        let n = ctx.op(def).name.to_string();
        if n == "IE.Reshape" || n == "IE.AffineReshape" {
            current = ctx.op(def).operands[0];
        }
    }
    // the Broadcast arm (:578-600) — loud on reach (the corpus K/V
    // producers are ScatterUpdates)
    if let Some(def) = ctx.defining_op(current) {
        if ctx.op(def).name == OpName::new("IE", "Broadcast") {
            return Err(format!(
                "FuseAttention extractUnbroadcastedInput at '{loc}' hit the Broadcast arm — \
                 the expected-shape Reshape build (fuse_attention.cpp:578-600) is not translated"
            ));
        }
    }
    let _ = anchor;
    Ok(current)
}

/// createAttentionFromSDPA (:471-505) — the corpus arm: the default
/// scale const + the IE.Attention create (optimizeAttentionInputs is a
/// proven no-op on the corpus config: batch 1, qChannels == kChannels —
/// both reshape arms decline; loud on any other shape).
fn create_attention_from_sdpa(
    ctx: &mut IrContext,
    sdpa: OpId,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    mask: Option<ValueId>,
    scale: Option<ValueId>,
) -> Result<(), String> {
    let loc = ctx.op(sdpa).loc.clone().unwrap_or_default();
    let before = InsertPos::Before(sdpa);

    let scale = match scale {
        Some(s) => s,
        None => {
            // (:477-486) 1/sqrt(E) as an f32 [rank-of-Q ones] const
            let e_dim = *shape_of(ctx, q).last().unwrap();
            let rank = shape_of(ctx, q).len();
            let scale_value = 1.0f32 / (e_dim as f32).sqrt();
            let bytes = scale_value.to_le_bytes().to_vec();
            let op = create_op_at(
                ctx,
                OpName::new("const", "Declare"),
                vec![],
                vec![ty(vec![1; rank], ElemType::F32)],
                Some(crate::vpux::dialect::ie::append_loc_str(&loc, "scale")),
                before,
            );
            ctx.set_attr(
                op,
                "content",
                Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
            );
            ctx.set_attr(op, "content_bytes", Attribute::Bytes(bytes));
            ctx.op(op).results[0]
        }
    };

    if !is_legal_attention_dma_inputs(ctx, q, k, v, mask) {
        // optimizeAttentionInputs (:226-470): the GQA reshape arm needs
        // qChannels > kChannels > 1, the batch-to-channels arm needs
        // batch != 1 — the corpus config (batch 1, 1 == 1 channels)
        // declines both; any other shape is loud
        let shape_q = shape_of(ctx, q);
        let shape_k = shape_of(ctx, k);
        let (batch, q_channels, k_channels) = (shape_q[0], shape_q[1], shape_k[1]);
        let is_gqa = q_channels > k_channels && k_channels > 1;
        if shape_q.len() != 4 || is_gqa || batch != 1 {
            return Err(format!(
                "FuseAttention optimizeAttentionInputs at '{loc}' hit a reshape arm — the \
                 GQA/batch-to-channels builds (fuse_attention.cpp:296-470) are not translated"
            ));
        }
    }

    // IE.Attention(Q, K, V^T, mask, scale, sink, bias)
    // (:496-498) — operandSegmentSizes [1,1,1,1,1,0,0]
    let out = ty(shape_of(ctx, q), elem_of(ctx, q));
    let operands: Vec<ValueId> = [Some(q), Some(k), Some(v), mask, Some(scale)]
        .into_iter()
        .flatten()
        .collect();
    let attention = create_op_at(
        ctx,
        OpName::new("IE", "Attention"),
        operands,
        vec![out],
        Some(crate::vpux::dialect::ie::append_loc_str(
            &loc,
            "attention_full",
        )),
        before,
    );
    ctx.set_attr(
        attention,
        "operandSegmentSizes",
        Attribute::IntArray(vec![1, 1, 1, 1, 1, 0, 0]),
    );
    let attention_out = ctx.op(attention).results[0];
    let old = ctx.op(sdpa).results[0];
    ctx.replace_all_uses_with(old, attention_out);
    ctx.erase_op(sdpa);
    Ok(())
}

/// FuseAttentionPass — safeRunOnFunc's SDPA walk (:990-1034).
pub struct FuseAttentionPass;

impl Pass for FuseAttentionPass {
    fn name(&self) -> &'static str {
        "IE.fuse-attention"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/fuse_attention.cpp:974-1034 + :471-505"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let body = module.module_block();
        let sdpas: Vec<OpId> = module
            .walk_block(body)
            .into_iter()
            .filter(|&op| module.op(op).name == OpName::new("IE", "SDPA"))
            .collect();
        for sdpa in sdpas {
            let err_pass = "IE.fuse-attention";
            convert_sdpa(module, sdpa).map_err(|e| PassError {
                pass: err_pass,
                message: e,
            })?;
        }
        Ok(())
    }
}

fn convert_sdpa(ctx: &mut IrContext, sdpa: OpId) -> Result<(), String> {
    let loc = ctx.op(sdpa).loc.clone().unwrap_or_default();
    let before = InsertPos::Before(sdpa);
    let operands = ctx.op(sdpa).operands.clone();
    // operandSegmentSizes [1,1,1,1,0,0]: Q, K, V, mask (no scale/sink)
    let (q, k, v) = (operands[0], operands[1], operands[2]);
    let mask = operands.get(3).copied();
    let scale = operands.get(4).copied();
    let sink = operands.get(5).copied();
    if sink.is_some() {
        return Err(format!(
            "FuseAttention at '{loc}': a sink-bearing SDPA is not translated \
             (fuse_attention.cpp:471-505 the sink arm)"
        ));
    }

    // (:996-1004) K/V rank in [3,4] and the seq dims equal
    let shape_k = shape_of(ctx, k);
    let shape_v = shape_of(ctx, v);
    let rank = shape_k.len();
    if !(3..=4).contains(&rank) {
        return Ok(()); // the walk skips it (the reference returns)
    }
    if shape_k[rank - 2] != shape_v[rank - 2] {
        return Ok(());
    }

    // extractUnbroadcastedInput on K and V (:1012-1013)
    let input_k = extract_unbroadcasted_input(ctx, before, &loc, k)?;
    let input_v = extract_unbroadcasted_input(ctx, before, &loc, v)?;

    // (:1020-1028) if the extracted K/V heads diverge, fall back to the
    // original operands
    let (input_k, input_v) = {
        let ek = shape_of(ctx, input_k);
        let ev = shape_of(ctx, input_v);
        if ek[rank - 3] != ev[rank - 3] {
            (k, v)
        } else {
            (input_k, input_v)
        }
    };

    // the V last-two-dims Transpose (:1030-1036)
    let mut order: Vec<i64> = (0..rank as i64 - 2).collect();
    order.push(rank as i64 - 1);
    order.push(rank as i64 - 2);
    let mut v_shape = shape_of(ctx, input_v);
    v_shape.swap(rank - 2, rank - 1);
    let transposed_v = create_op_at(
        ctx,
        OpName::new("IE", "Transpose"),
        vec![input_v],
        vec![ty(v_shape, elem_of(ctx, input_v))],
        Some(crate::vpux::dialect::ie::append_loc_str(
            &loc,
            "transpose_v",
        )),
        before,
    );
    ctx.set_attr(transposed_v, "order", Attribute::IntArray(order));
    let v_t = ctx.op(transposed_v).results[0];

    create_attention_from_sdpa(ctx, sdpa, q, input_k, v_t, mask, scale)
}
