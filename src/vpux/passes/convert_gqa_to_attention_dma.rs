//! ConvertGQAToAttentionDMAPass — 1:1 from
//! `dialect/IE/transforms/passes/convert_gqa_to_attention_dma.cpp`
//! (AttentionProcessing member at
//! NPU40XX/dialect/IE/transforms/pipelines.cpp:223 — the FIRST member of
//! the attention chain; `IE.decompose-attention` (force=true) matches
//! only IE::AttentionOp, which never exists after this conversion, so on
//! the 40XX default-hw path the GQA chain IS this pass).
//!
//! Direct op-building (no dialect conversion): RoPE applied to Q and K up
//! front (AttentionDMA has no rotary embedding), the scale/sink/seqlen
//! operand shaping, the AttentionDMA op itself, and the
//! [batch, heads, seq, head] -> [batch, seq, heads*head] output
//! transposition.

use crate::vpux::dialect::ie;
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

fn elem_of(ctx: &IrContext, v: ValueId) -> ElemType {
    ctx.value(v).ty.elem_type
}

/// reshapeTo (convert_gqa_to_attention_dma.cpp:33-35) — a PLAIN
/// IE::ReshapeOp::create (no createOrFold: identity reshapes are real
/// ops here).
fn reshape_to(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    input: ValueId,
    shape: Vec<i64>,
) -> ValueId {
    let out = ty(shape, elem_of(ctx, input));
    let shape_attr = out.shape.raw().to_vec();
    let op = create_op_at(
        ctx,
        OpName::new("IE", "Reshape"),
        vec![input],
        vec![out],
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(op, "shape", Attribute::IntArray(shape_attr));
    ctx.op(op).results[0]
}

/// convertToSI32 (:37-43) — plain IE::ConvertOp::create to si32.
fn convert_to_si32(ctx: &mut IrContext, anchor: InsertPos, loc: &str, input: ValueId) -> ValueId {
    if elem_of(ctx, input) == ElemType::I32 {
        return input;
    }
    let out = ty(ctx.value(input).ty.shape.raw().to_vec(), ElemType::I32);
    let op = create_op_at(
        ctx,
        OpName::new("IE", "Convert"),
        vec![input],
        vec![out],
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(op, "dst_elem_type", Attribute::Str("i32".into()));
    ctx.op(op).results[0]
}

/// Const::createConst<int32_t> — a const.Declare with the raw little-
/// endian i32 window.
fn create_const_i32(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    shape: Vec<i64>,
    values: &[i32],
) -> ValueId {
    let out = ty(shape, ElemType::I32);
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let op = create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out],
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(
        op,
        "content",
        Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
    );
    ctx.set_attr(op, "content_bytes", Attribute::Bytes(bytes.into()));
    ctx.op(op).results[0]
}

/// Const::createFloatConst — a const.Declare with the f16-converted
/// value (the type's element type is f16 on the corpus path).
fn create_float_const_f16(
    ctx: &mut IrContext,
    anchor: InsertPos,
    loc: &str,
    shape: Vec<i64>,
    value: f32,
) -> ValueId {
    let out = ty(shape, ElemType::F16);
    let bits = crate::vpux::passes::convert_precision_to_fp::f32_to_f16_bits(value);
    let bytes = bits.to_le_bytes().to_vec();
    let op = create_op_at(
        ctx,
        OpName::new("const", "Declare"),
        vec![],
        vec![out],
        Some(loc.to_string()),
        anchor,
    );
    ctx.set_attr(
        op,
        "content",
        Attribute::Opaque(format!("Content(Content({} bytes @ 0))", bytes.len())),
    );
    ctx.set_attr(op, "content_bytes", Attribute::Bytes(bytes.into()));
    ctx.op(op).results[0]
}

/// buildPositionIds (:47-69) — position_ids when given, otherwise
/// [pastSeqLen, pastSeqLen+seqLen) with pastSeqLen = seqlens_k + 1 - seqLen.
fn build_position_ids(
    ctx: &mut IrContext,
    anchor: InsertPos,
    base_loc: &str,
    seq_lens_k: ValueId,
    position_ids: Option<ValueId>,
    seq_len: i64,
) -> ValueId {
    if let Some(pos_ids) = position_ids {
        let to32 = convert_to_si32(
            ctx,
            anchor,
            &ie::append_loc_str(base_loc, "position_ids_to_si32"),
            pos_ids,
        );
        return reshape_to(
            ctx,
            anchor,
            &ie::append_loc_str(base_loc, "position_ids"),
            to32,
            vec![seq_len],
        );
    }

    let seq_lens_k32 = convert_to_si32(
        ctx,
        anchor,
        &ie::append_loc_str(base_loc, "seqlens_k_to_si32"),
        seq_lens_k,
    );
    let past_seq_len = reshape_to(
        ctx,
        anchor,
        &ie::append_loc_str(base_loc, "seqlens_k_1d"),
        seq_lens_k32,
        vec![1],
    );

    // offsets = [1-seqLen, ..., 0]
    let offsets: Vec<i32> = (0..seq_len).map(|i| (1 - seq_len + i) as i32).collect();
    let offsets_const = create_const_i32(
        ctx,
        anchor,
        &ie::append_loc_str(base_loc, "position_offsets"),
        vec![seq_len],
        &offsets,
    );

    let out = ty(vec![seq_len], ElemType::I32);
    let add = create_op_at(
        ctx,
        OpName::new("IE", "Add"),
        vec![past_seq_len, offsets_const],
        vec![out],
        Some(ie::append_loc_str(base_loc, "position_ids")),
        anchor,
    );
    ctx.set_attr(add, "auto_broadcast", Attribute::Opaque("NUMPY".into()));
    ctx.op(add).results[0]
}

/// buildRotaryTable (:72-81) — Gather the cos/sin rows of positionIds
/// from [maxSeqLen, rotaryDim/2] into [1, 1, seqLen, rotaryDim/2].
fn build_rotary_table(
    ctx: &mut IrContext,
    anchor: InsertPos,
    base_loc: &str,
    cache: ValueId,
    position_ids: ValueId,
    seq_len: i64,
    name: &str,
) -> ValueId {
    let cache_shape = ctx.value(cache).ty.shape.raw().to_vec();
    let gathered = ty(vec![seq_len, cache_shape[1]], elem_of(ctx, cache));
    let gather = create_op_at(
        ctx,
        OpName::new("IE", "Gather"),
        vec![cache, position_ids],
        vec![gathered],
        Some(ie::append_loc_str(base_loc, &format!("{name}_gather"))),
        anchor,
    );
    for (k, v) in [
        (
            "axis",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        ),
        (
            "batch_dims",
            Attribute::Int {
                value: 0,
                width: 64,
            },
        ),
        (
            "indices_rank",
            Attribute::Int {
                value: 1,
                width: 64,
            },
        ),
    ] {
        ctx.set_attr(gather, k, v);
    }
    let half_rotary_dim = cache_shape[1];
    reshape_to(
        ctx,
        anchor,
        &ie::append_loc_str(base_loc, &format!("{name}_reshape")),
        ctx.op(gather).results[0],
        vec![1, 1, seq_len, half_rotary_dim],
    )
}

/// buildOutput (:97-109) — [batch, numHeads, seqLen, headSize] ->
/// [batch, seqLen, numHeads * headSize].
fn build_output(
    ctx: &mut IrContext,
    anchor: InsertPos,
    base_loc: &str,
    attention_output: ValueId,
) -> ValueId {
    let shape = ctx.value(attention_output).ty.shape.raw().to_vec();
    // permutation {0, 2, 1, 3} — the substrate's IntArray order form
    let transposed = ty(
        vec![shape[0], shape[2], shape[1], shape[3]],
        elem_of(ctx, attention_output),
    );
    let transpose = create_op_at(
        ctx,
        OpName::new("IE", "Transpose"),
        vec![attention_output],
        vec![transposed],
        Some(ie::append_loc_str(base_loc, "output_transpose")),
        anchor,
    );
    ctx.set_attr(transpose, "order", Attribute::IntArray(vec![0, 2, 1, 3]));
    let transposed_v = ctx.op(transpose).results[0];
    reshape_to(
        ctx,
        anchor,
        &ie::append_loc_str(base_loc, "output_reshape"),
        transposed_v,
        vec![shape[0], shape[2], shape[1] * shape[3]],
    )
}

/// convertToAttentionDMA (:111-188). The corpus' GQA operand prefix is
/// (query, key, value, past_key, past_value, seq_lens_k,
/// total_sequence_length, cos_cache, sin_cache, ...) — the importer's
/// fixed GQA input order (IE.cpp:4026-4032).
fn convert_to_attention_dma(ctx: &mut IrContext, gqa: OpId) -> Result<(), String> {
    let loc = ctx.op(gqa).loc.clone().unwrap_or_default();
    let before = InsertPos::Before(gqa);

    // VPUX_THROW_UNLESS(gqaOp.getCausal(), ...) (:117)
    let causal = ctx.get_attr(gqa, "causal").is_some();
    if !causal {
        return Err(format!(
            "GroupQueryAttention at '{loc}' with causal=false is not supported"
        ));
    }

    let operands = ctx.op(gqa).operands.clone();
    let mut query = operands[0];
    let mut key = operands[1];
    let value = operands[2];
    let past_key = operands[3];
    let past_value = operands[4];
    let seq_lens_k = operands[5];
    // operands[6] = total_sequence_length (unused by the conversion)
    let cos_cache = operands[7];
    let sin_cache = operands[8];
    // operands[9..] = position_ids, attention_bias, head_sink, k_scale,
    // v_scale — absent on the corpus prefix; the reference passes
    // nullptrs. position_ids is the only one the conversion reads before
    // the AttentionDMA create.
    let position_ids = operands.get(9).copied();
    let attention_bias = operands.get(11).copied();
    let head_sink = operands.get(12).copied();
    let k_scale = operands.get(13).copied();
    let v_scale = operands.get(14).copied();

    let query_shape = ctx.value(query).ty.shape.raw().to_vec();
    let seq_len = query_shape[2];
    let head_size = query_shape[3];

    // RoPE applied to Q and K up front (:127-143)
    let do_rotary = ctx.get_attr(gqa, "do_rotary").is_some();
    if do_rotary {
        let cos_cache_back = ctx
            .value(cos_cache)
            .ty
            .shape
            .raw()
            .last()
            .copied()
            .unwrap_or(0);
        if 2 * cos_cache_back != head_size {
            return Err(format!(
                "GroupQueryAttention at '{loc}' with partial rotary embedding is not supported"
            ));
        }
        let position_ids = build_position_ids(ctx, before, &loc, seq_lens_k, position_ids, seq_len);
        let cos = build_rotary_table(ctx, before, &loc, cos_cache, position_ids, seq_len, "cos");
        let sin = build_rotary_table(ctx, before, &loc, sin_cache, position_ids, seq_len, "sin");
        let mode = if ctx.get_attr(gqa, "rotary_interleaved").is_some() {
            "PAIRWISE_INTERLEAVED"
        } else {
            "PAIRWISE"
        };

        let rope_out = ty(query_shape.clone(), elem_of(ctx, query));
        let rope_q = create_op_at(
            ctx,
            OpName::new("IE", "RoPE"),
            vec![query, cos, sin],
            vec![rope_out.clone()],
            Some(ie::append_loc_str(&loc, "rope_q")),
            before,
        );
        ctx.set_attr(
            rope_q,
            "mode",
            Attribute::Opaque(format!("Enum(\"{mode}\")")),
        );
        query = ctx.op(rope_q).results[0];

        let key_shape = ctx.value(key).ty.shape.raw().to_vec();
        let rope_k_out = ty(key_shape, elem_of(ctx, key));
        let rope_k = create_op_at(
            ctx,
            OpName::new("IE", "RoPE"),
            vec![key, cos, sin],
            vec![rope_k_out],
            Some(ie::append_loc_str(&loc, "rope_k")),
            before,
        );
        ctx.set_attr(
            rope_k,
            "mode",
            Attribute::Opaque(format!("Enum(\"{mode}\")")),
        );
        key = ctx.op(rope_k).results[0];
    }

    // Default softmax scale 1/sqrt(head_size) (:145-149)
    let attr_scale = match ctx.get_attr(gqa, "scale") {
        Some(Attribute::Opaque(s)) => s
            .trim_start_matches("F32(")
            .trim_end_matches(')')
            .parse::<f32>()
            .unwrap_or(0.0),
        _ => 0.0,
    };
    let scale_value = if attr_scale != 0.0 {
        attr_scale
    } else {
        1.0 / (head_size as f32).sqrt()
    };
    let scale = create_float_const_f16(
        ctx,
        before,
        &ie::append_loc_str(&loc, "scale"),
        vec![1],
        scale_value,
    );

    // A quantized KV cache stays quantized (:151-165) — kv_cache_bit_width
    // 0 on the corpus; the k/v scale shaping is loud on reach.
    let kv_cache_bit_width = ctx
        .get_attr(gqa, "kv_cache_bit_width")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    let (k_scale_v, v_scale_v) = if kv_cache_bit_width != 0 {
        if k_scale.is_none() || v_scale.is_none() {
            return Err(format!(
                "GroupQueryAttention at '{loc}' has a quantized KV cache without k/v scales"
            ));
        }
        return Err(format!(
            "GroupQueryAttention at '{loc}' quantized-KV scale shaping not translated \
             (convert_gqa_to_attention_dma.cpp:84-94)"
        ));
    } else {
        (None, None)
    };
    let _ = (k_scale_v, v_scale_v);

    // head_sink (:168-171)
    let sink = match head_sink {
        Some(hs) => {
            let heads = ctx
                .get_attr(gqa, "num_heads")
                .and_then(|a| a.as_int())
                .unwrap_or(1);
            Some(reshape_to(
                ctx,
                before,
                &ie::append_loc_str(&loc, "head_sink"),
                hs,
                vec![1, heads, 1, 1],
            ))
        }
        None => None,
    };

    // The kernel derives the causal mask from seqlens_k (:173-174)
    let seq_len_k = convert_to_si32(
        ctx,
        before,
        &ie::append_loc_str(&loc, "seqlens_k_to_si32"),
        seq_lens_k,
    );

    let local_window_size = ctx
        .get_attr(gqa, "local_window_size")
        .and_then(|a| a.as_int())
        .unwrap_or(-1);
    let smooth_softmax = matches!(
        ctx.get_attr(gqa, "smooth_softmax"),
        Some(Attribute::Bool(true))
    );
    let sliding_window_cache = matches!(
        ctx.get_attr(gqa, "sliding_window_cache"),
        Some(Attribute::Bool(true))
    );

    // IE::AttentionDMAOp::create (:177-182) — the null optional operands
    // (input_mask, pad_size_s, v_transposed, ...) are omitted: the
    // substrate's optional-operand form (the importer's prefix rule).
    let mut ops_list: Vec<ValueId> = vec![query, key, value, past_key, past_value];
    // mask (null) — omitted
    ops_list.push(scale);
    if let Some(s) = sink {
        ops_list.push(s);
    }
    if let Some(b) = attention_bias {
        ops_list.push(b);
    }
    ops_list.push(seq_len_k);
    if let Some(ks) = k_scale_v {
        ops_list.push(ks);
    }
    if let Some(vs) = v_scale_v {
        ops_list.push(vs);
    }

    let out_ty = ty(
        vec![
            query_shape[0],
            query_shape[1],
            query_shape[2],
            query_shape[3],
        ],
        elem_of(ctx, value),
    );
    let present_ty = ty(
        ctx.value(past_key).ty.shape.raw().to_vec(),
        elem_of(ctx, past_key),
    );
    let attention = create_op_at(
        ctx,
        OpName::new("IE", "AttentionDMA"),
        ops_list,
        vec![out_ty, present_ty.clone(), present_ty],
        Some(loc.clone()),
        before,
    );
    if local_window_size >= 1 {
        ctx.set_attr(
            attention,
            "local_window_size",
            Attribute::Int {
                value: local_window_size,
                width: 64,
            },
        );
    }
    if smooth_softmax && sink.is_none() {
        ctx.set_attr(attention, "smooth_softmax", Attribute::Unit);
    }
    ctx.set_attr(
        attention,
        "sliding_window_cache",
        Attribute::Bool(sliding_window_cache),
    );

    // (:184-187) output/presentK/presentV replacement + erase
    let attention_out = ctx.op(attention).results[0];
    let out_reshape = build_output(ctx, before, &loc, attention_out);
    let (old_out, old_pk, old_pv) = (
        ctx.op(gqa).results[0],
        ctx.op(gqa).results[1],
        ctx.op(gqa).results[2],
    );
    let (new_pk, new_pv) = (ctx.op(attention).results[1], ctx.op(attention).results[2]);
    ctx.replace_all_uses_with(old_out, out_reshape);
    ctx.replace_all_uses_with(old_pk, new_pk);
    ctx.replace_all_uses_with(old_pv, new_pv);
    ctx.erase_op(gqa);
    Ok(())
}

pub struct ConvertGQAToAttentionDMAPass;

impl Pass for ConvertGQAToAttentionDMAPass {
    fn name(&self) -> &'static str {
        "IE.convert-gqa-to-attention-dma"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_gqa_to_attention_dma.cpp:190-209 (safeRunOnFunc)"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        let pass = "IE.convert-gqa-to-attention-dma";
        let block = module.module_block();
        let gqas: Vec<OpId> = module
            .walk_block(block)
            .into_iter()
            .filter(|&o| module.op(o).name == OpName::new("IE", "GroupQueryAttention"))
            .collect();
        for gqa in gqas {
            convert_to_attention_dma(module, gqa).map_err(|e| PassError { pass, message: e })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::OpBuilder;

    fn f16(shape: Vec<i64>) -> NdType {
        ty(shape, ElemType::F16)
    }

    /// The gqa-rot corpus shape: causal GQA with do_rotary +
    /// rotary_interleaved, 9-input prefix.
    #[test]
    fn gqa_rot_converts_to_attention_dma() {
        let mut ctx = IrContext::default();
        let body = {
            let mb = ctx.module_block();
            let mut b = OpBuilder::new(&mut ctx);
            let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
            body
        };
        let gqa = {
            let mut b = OpBuilder::new(&mut ctx);
            let vals: Vec<ValueId> = ["q", "k", "v", "pk", "pv", "slk", "tsl", "cos", "sin"]
                .iter()
                .map(|n| {
                    let shape = if *n == "slk" || *n == "tsl" {
                        vec![1]
                    } else if *n == "cos" || *n == "sin" {
                        vec![8, 64]
                    } else {
                        vec![1, 1, 4, 128]
                    };
                    let o = b.create(OpName::new("IE", "Add"), vec![], vec![f16(shape)], body);
                    b.ctx().op_mut(o).loc = Some(n.to_string());
                    b.ctx().op(o).results[0]
                })
                .collect();
            let outs = vec![
                f16(vec![1, 4, 128]),
                f16(vec![1, 1, 4, 128]),
                f16(vec![1, 1, 4, 128]),
            ];
            let gqa = b.create(OpName::new("IE", "GroupQueryAttention"), vals, outs, body);
            let od = b.ctx().op_mut(gqa);
            od.loc = Some("gqa".into());
            for (k, v) in [
                ("causal", Attribute::Unit),
                ("do_rotary", Attribute::Unit),
                ("rotary_interleaved", Attribute::Unit),
                (
                    "num_heads",
                    Attribute::Int {
                        value: 1,
                        width: 64,
                    },
                ),
                (
                    "kv_num_heads",
                    Attribute::Int {
                        value: 1,
                        width: 64,
                    },
                ),
                (
                    "kv_cache_bit_width",
                    Attribute::Int {
                        value: 0,
                        width: 64,
                    },
                ),
                (
                    "local_window_size",
                    Attribute::Int {
                        value: -1,
                        width: 64,
                    },
                ),
                ("scale", Attribute::Opaque("F32(0.0)".into())),
                ("smooth_softmax", Attribute::Bool(false)),
                ("sliding_window_cache", Attribute::Bool(false)),
            ] {
                od.attrs.insert(k.to_string(), v);
            }
            let results = b.ctx().op(gqa).results.clone();
            for r in results {
                b.create(OpName::new("func", "return"), vec![r], vec![], body);
            }
            gqa
        };
        let _ = gqa;
        ConvertGQAToAttentionDMAPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();

        let names: Vec<String> = ctx
            .walk_block(body)
            .iter()
            .map(|&o| ctx.op(o).name.to_string())
            .collect();
        // The 9 operand Adds, then the conversion chain in creation
        // order: position_ids (Convert+Reshape+offsets const+Add), the
        // two rotary tables (Gather+Reshape each), the two RoPE, the
        // scale const, the seqLenK Convert, the AttentionDMA, and the
        // output Transpose+Reshape. The GQA itself is erased.
        assert_eq!(
            names,
            vec![
                "IE.Add",
                "IE.Add",
                "IE.Add",
                "IE.Add",
                "IE.Add",
                "IE.Add",
                "IE.Add",
                "IE.Add",
                "IE.Add",
                "IE.Convert",    // seqlens_k_to_si32 (position chain)
                "IE.Reshape",    // seqlens_k_1d
                "const.Declare", // position_offsets
                "IE.Add",        // position_ids
                "IE.Gather",     // cos_gather
                "IE.Reshape",    // cos_reshape
                "IE.Gather",     // sin_gather
                "IE.Reshape",    // sin_reshape
                "IE.RoPE",       // rope_q
                "IE.RoPE",       // rope_k
                "const.Declare", // scale
                "IE.Convert",    // seqlens_k_to_si32 (the seqLenK input)
                "IE.AttentionDMA",
                "IE.Transpose", // output_transpose
                "IE.Reshape",   // output_reshape
                "func.return",
                "func.return",
                "func.return",
            ]
        );
        // the output reshape restores the GQA output shape [1,4,128]
        let reshape_out = ctx.walk_block(body)[ctx.walk_block(body).len() - 4];
        assert_eq!(
            ctx.value(ctx.op(reshape_out).results[0]).ty.shape.raw(),
            &[1, 4, 128]
        );
        // the returns read the new results
        for ret in ctx.walk_block(body).iter().rev().take(3) {
            let src = ctx.op(*ret).operands[0];
            let def = ctx.defining_op(src).unwrap();
            assert!(matches!(
                ctx.op(def).name.op.as_str(),
                "Reshape" | "AttentionDMA"
            ));
        }
    }
}
