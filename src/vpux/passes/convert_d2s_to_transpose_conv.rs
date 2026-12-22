//! `IE::createConvertDepth2SpaceToTransposedConvPass` —
//! dialect/IE/transforms/passes/convert_d2s_to_transpose_conv.cpp
//! (299 l), 1:1.
//!
//! STATUS (pass-coverage round 4, unit-block B): COMPLETE —
//! registered (mod.rs), wired at the OPTION-GATED
//! buildConvertToEfficientOps slot (pipelines.cpp:501-503), and the
//! wave4 translated pin flipped. THE OPTION GATE (the mission's
//! question, with evidence): `enableD2SToTransposedConvConversion`
//! (include/vpux/compiler/dialect/IE/transforms/passes.hpp:635-637)
//! defaults TRUE (`llvm::cl::init(true)`); the ONLY overwrite-to-false
//! in the whole tree lives in the HOST dynamic-shape defaults
//! (`pipelines/options_setup.hpp:246`,
//! `setupHostDynamicShapeDefaults` — "the below options enable
//! DepthToSpace as a SHAVE operator" for HostCompile), NOT in the
//! NPU40XX DefaultHW setup (`DefaultHWOptions40XX::setupOptionsCommon`,
//! dialect_pipeline_strategy.cpp:30-49 — it touches neither D2S
//! option). Under the golden NPU40XX DefaultHW config the option is
//! ON: the pass is wired as a NORMAL pass behind the
//! `enable_d2s_to_transposed_conv_conversion` IEPipelineOptions field
//! (mirroring `enable_convert_fc_to_conv`), not a noop-option-off
//! registration.
//!
//! THE PATTERN (ConvertDepth2SpaceToTransposedConv, :216-254) — a
//! DEPTH_FIRST DepthToSpace whose arch verifier approves becomes a
//! TransposedConvolution over a binary-identity-weights const:
//!  - the arch40xx D2SToTransposedConvVerifier
//!    (NPU40XX/dialect/IE/impl/d2s_to_transposed_conv_verifier.cpp
//!    :24-53, translated 1:1): blockSize >= 4 declines ("Better to map
//!    larger block size to DMA"), BLOCKS_FIRST declines, inputChannels
//!    > BENEFICIAL_INPUT_CHANNEL_MAX (256) declines. seOpsEnabled is
//!    ignored on 40XX (the `const bool` parameter);
//!  - the match gates (:227-244): blockSize <= 0, padded_channels
//!    (E#109929), C % blockSize² != 0;
//!  - convertDepthFirstOp (:128-200): the u8/i8 decline (E#109658),
//!    NCEInvariant::verifyKernel (KY=KX=SY=SX=blockSize against
//!    maxKernelSize 11 / NCE_MAX_STRIDE_SIZE 8 at the NPU4000 pin),
//!    createDepthFirstWeights (:61-89 — the [OC, IC, bs, bs] OYXI
//!    window with the reversed-block identity taps, cast f16 +
//!    reorder OIYX materialized), createBinaryFakeQuantize (:108-122 —
//!    the [0, 1] FQ with levels=2 over the weights), and the
//!    TransposedConvolution (strides [bs, bs], pads 0, dilations 1,
//!    output_padding 0) replacing the D2S at the "as_transcov" loc.
//!
//! THE LIT-COVERAGE DECISION: the family's NPU4000 coverage is
//! convert_d2s_to_transpose_conv_40XX.mlir (REQUIRES: platform-NPU4000
//! — the pass's only file that runs at the pin); the 37XX sibling's
//! arch37xx verifier (outputChannels < alignment decline) and the 50XX+
//! sibling do not run at the pin and are not ported. ARBITRATION: the
//! ported file's 3 cases (BS2 conversion, BS3 conversion, BS4 decline)
//! all Pass VERBATIM.

use crate::vpux::dialect::ie::take_op_loc;
use crate::vpux::ir::rewriter::{PatternRewriter, PatternSet, RewritePattern};
use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
use crate::vpux::ir::{Attribute, IrContext, OpId, OpName};
use crate::vpux::passes::drivers::collect_ops_and_apply_patterns;
use crate::vpux::passes::ie::func_bodies;
use crate::vpux::passes::{Pass, PassContext, PassError};

const DEPTH_TO_SPACE: fn() -> OpName = || OpName::new("IE", "DepthToSpace");
const CONST_DECLARE: fn() -> OpName = || OpName::new("const", "Declare");
const FAKE_QUANTIZE: fn() -> OpName = || OpName::new("IE", "FakeQuantize");

/// BENEFICIAL_INPUT_CHANNEL_MAX
/// (NPU40XX/.../d2s_to_transposed_conv_verifier.cpp:23).
const BENEFICIAL_INPUT_CHANNEL_MAX: i64 = 256;

/// config::getNPUConstraints(ctx).maxKernelSize — arch37xx/40xx
/// DPU_MAX_KERNEL_SIZE = 11 (the NPU4000 pin; the nearest-bilinear
/// family's max_kernel_size_for twin).
const MAX_KERNEL_SIZE: i64 = 11;

/// NCEInvariant::verifyKernel's NCE_MAX_STRIDE_SIZE
/// (nce_invariant.cpp:521).
const NCE_MAX_STRIDE_SIZE: i64 = 8;

/// Dims4D::Act::C.
const ACT_C: usize = 1;

/// The arch40xx D2SToTransposedConvVerifier::isBeneficialConversion
/// (NPU40XX/dialect/IE/impl/d2s_to_transposed_conv_verifier.cpp:27-53).
/// The seOpsEnabled parameter is ignored on 40XX.
fn is_beneficial_conversion(ctx: &IrContext, op: OpId) -> bool {
    // (:28-30) — blockSize >= 4 -> DMA
    let block_size = ctx
        .get_attr(op, "block_size")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    if block_size >= 4 {
        return false;
    }
    // (:32-35) — BLOCKS_FIRST -> DMA
    if let Some(Attribute::Opaque(mode)) = ctx.get_attr(op, "mode") {
        if mode.contains("BLOCKS_FIRST") {
            return false;
        }
    }
    // (:41-48) — inputChannels > 256
    let input = ctx.op(op).operands[0];
    let input_channels = ctx.value(input).ty.shape.raw()[ACT_C];
    if input_channels > BENEFICIAL_INPUT_CHANNEL_MAX {
        return false;
    }
    true
}

/// NCEInvariant::verifyKernel (nce_invariant.cpp:502-550) at the
/// pass's kernel form (dilations 1, pads 0).
fn verify_kernel(k_y: i64, k_x: i64, s_y: i64, s_x: i64) -> bool {
    if MAX_KERNEL_SIZE > 0 {
        if k_y > MAX_KERNEL_SIZE || k_y <= 0 {
            return false;
        }
        if k_x > MAX_KERNEL_SIZE || k_x <= 0 {
            return false;
        }
    }
    if s_y > NCE_MAX_STRIDE_SIZE || s_y <= 0 {
        return false;
    }
    if s_x > NCE_MAX_STRIDE_SIZE || s_x <= 0 {
        return false;
    }
    // pads are 0/0/0/0 at this pass — the pad range gates pass
    true
}

/// createDepthFirstWeights (:61-89) — the u8 window over the
/// [OC, IC, KY, KX] OYXI-ordered filter shape, the reversed-block
/// identity taps at `weights[block + y + x]`.
fn create_depth_first_weights(filter_shape: &[i64]) -> Vec<u8> {
    let input_channels = filter_shape[1];
    let output_channels = filter_shape[0];
    let filter_width = filter_shape[3];
    let filter_height = filter_shape[2];
    let filter_size = filter_width * filter_height;
    let total: i64 = filter_shape.iter().product();
    let channel_size = total / output_channels;
    let mut weights = vec![0u8; total as usize];
    for block in 0..filter_size {
        let reverse_block_index = filter_size - 1 - block;
        for channel in 0..output_channels {
            let channel_index = channel * channel_size;
            let y = channel_index + reverse_block_index * input_channels;
            let x = channel * filter_size;
            weights[(block + y + x) as usize] = 1;
        }
    }
    weights
}

/// The `setup.castElemType(f16).reorder(DimsOrder::OIYX)` composition
/// materialized: the OYXI-arranged u8 window cast to f16 and permuted
/// into the OIYX memory arrangement (the logical element (o, i, y, x)
/// moves from the OYXI position o*Y*X*I + y*X*I + x*I + i to the OIYX
/// position o*I*Y*X + i*Y*X + y*X + x).
fn depth_first_weights_f16(
    weights: &[u8],
    oc: i64,
    ic: i64,
    ky: i64,
    kx: i64,
) -> Result<Vec<u8>, String> {
    // f16 is two bytes per element — the cast window is twice the u8 one
    let mut out = vec![0u8; weights.len() * 2];
    for o in 0..oc {
        for i in 0..ic {
            for y in 0..ky {
                for x in 0..kx {
                    let old_pos = o * (ky * kx * ic) + y * (kx * ic) + x * ic + i;
                    let new_pos = o * (ic * ky * kx) + i * (ky * kx) + y * kx + x;
                    let v = f64::from(weights[old_pos as usize]);
                    let bytes = crate::vpux::lit::mlir::f64_to_elem_bytes(v, ElemType::F16)
                        .ok_or("D2S weights: no f16 byte form")?;
                    let base = new_pos as usize * 2;
                    out[base..base + 2].copy_from_slice(&bytes);
                }
            }
        }
    }
    Ok(out)
}

/// createDepthFirstWeightsConst (:91-102) — the f16/OIYX weights const
/// at takeOpLoc(d2sOp, "depth_first").
fn create_depth_first_weights_const(
    rw: &mut PatternRewriter,
    d2s_op: OpId,
    filter_shape: &[i64],
) -> Result<crate::vpux::ir::ValueId, String> {
    let u8_window = create_depth_first_weights(filter_shape);
    let f16_window = depth_first_weights_f16(
        &u8_window,
        filter_shape[0],
        filter_shape[1],
        filter_shape[2],
        filter_shape[3],
    )?;
    let res_ty = NdType::new(
        Shape(filter_shape.to_vec()),
        DimsOrder::from_num_dims(filter_shape.len()),
        ElemType::F16,
        MemoryKind::DDR,
    );
    let loc = take_op_loc(rw.ctx, d2s_op, "depth_first");
    let op = rw.create_before(d2s_op, CONST_DECLARE(), vec![], vec![res_ty]);
    rw.ctx.op_mut(op).loc = Some(loc);
    let shared: std::sync::Arc<[u8]> = f16_window.into();
    rw.ctx
        .set_attr(op, "content", Attribute::Bytes(shared.clone()));
    rw.ctx
        .set_attr(op, "content_bytes", Attribute::Bytes(shared));
    Ok(rw.ctx.op(op).results[0])
}

/// createBinaryFakeQuantize (:108-122) — the [0, 1] FQ over the
/// weights at takeOpLoc(d2sOp, "fq_in").
fn create_binary_fake_quantize(
    rw: &mut PatternRewriter,
    d2s_op: OpId,
    input: crate::vpux::ir::ValueId,
    elem: ElemType,
) -> Result<crate::vpux::ir::ValueId, String> {
    let fq_arg_ty = NdType::new(
        Shape(vec![1, 1, 1, 1]),
        DimsOrder::from_num_dims(4),
        elem,
        MemoryKind::DDR,
    );
    let mut make_splat = |value: f64| -> Result<crate::vpux::ir::ValueId, String> {
        let one = crate::vpux::lit::mlir::f64_to_elem_bytes(value, elem)
            .ok_or_else(|| format!("D2S FQ bound: no byte form for {elem:?}"))?;
        let op = rw.create_before(d2s_op, CONST_DECLARE(), vec![], vec![fq_arg_ty.clone()]);
        let shared: std::sync::Arc<[u8]> = one.into();
        rw.ctx
            .set_attr(op, "content", Attribute::Bytes(shared.clone()));
        rw.ctx
            .set_attr(op, "content_bytes", Attribute::Bytes(shared));
        Ok(rw.ctx.op(op).results[0])
    };
    let fq_low = make_splat(0.0)?;
    let fq_high = make_splat(1.0)?;
    let out_ty = rw.ctx.value(input).ty.clone();
    let fq = rw.create_before(
        d2s_op,
        FAKE_QUANTIZE(),
        vec![input, fq_low, fq_high, fq_low, fq_high],
        vec![out_ty],
    );
    rw.ctx.op_mut(fq).loc = Some(take_op_loc(rw.ctx, d2s_op, "fq_in"));
    rw.ctx.set_attr(
        fq,
        "levels_or_low_fp_type",
        Attribute::Int {
            value: 2,
            width: 64,
        },
    );
    rw.ctx.set_attr(
        fq,
        "auto_broadcast",
        Attribute::Opaque("#IE.auto_broadcast_type<NUMPY>".into()),
    );
    Ok(rw.ctx.op(fq).results[0])
}

/// convertDepthFirstOp (:128-200).
fn convert_depth_first_op(rw: &mut PatternRewriter, d2s_op: OpId) -> Result<bool, String> {
    let input = rw.ctx.op(d2s_op).operands[0];
    let input_ty = rw.ctx.value(input).ty.clone();
    let input_shape = input_ty.shape.raw().to_vec();
    let input_elem = input_ty.elem_type;
    // (:135-137) — the u8/i8 upsample workaround decline
    if input_elem == ElemType::U8 || input_elem == ElemType::I8 {
        return Ok(false);
    }
    let block_size = rw
        .ctx
        .get_attr(d2s_op, "block_size")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    if block_size <= 0 {
        return Err(format!("Unsupported block size: {block_size}"));
    }
    let (filter_width, filter_height) = (block_size, block_size);
    let (stride_x, stride_y) = (block_size, block_size);
    let (dilate_x, dilate_y) = (1i64, 1i64);
    let (pad_top, pad_left, pad_bottom, pad_right) = (0i64, 0i64, 0i64, 0i64);
    let input_channels = input_shape[ACT_C];
    let output_channels = input_channels / (filter_width * filter_height);
    let filter_shape = vec![output_channels, input_channels, filter_height, filter_width];
    // (:163-167) — NCEInvariant::verifyKernel
    if !verify_kernel(filter_height, filter_width, stride_y, stride_x) {
        return Ok(false);
    }
    // (:170-171) — the weights const + its FQ
    let weights_const = create_depth_first_weights_const(rw, d2s_op, &filter_shape)?;
    let fq = create_binary_fake_quantize(rw, d2s_op, weights_const, input_elem)?;
    // (:182-195) — the TransposedConvolution replacing the D2S:
    // out = (in - 1) * stride - padsBegin - padsEnd + dilation*(K-1)
    //       + outputPadding + 1, out C = the filter's OC
    let out_shape = vec![
        input_shape[0],
        output_channels,
        (input_shape[2] - 1) * stride_y + dilate_y * (filter_height - 1) + 1,
        (input_shape[3] - 1) * stride_x + dilate_x * (filter_width - 1) + 1,
    ];
    let mut out_ty = input_ty.clone();
    out_ty.shape = Shape(out_shape);
    let trans_conv = rw.create_before(
        d2s_op,
        OpName::new("IE", "TransposedConvolution"),
        vec![input, fq],
        vec![out_ty],
    );
    for (k, v) in [
        (
            "strides",
            Attribute::IntArray(vec![stride_x as i64, stride_y as i64]),
        ),
        ("pads_begin", Attribute::IntArray(vec![pad_top, pad_left])),
        ("pads_end", Attribute::IntArray(vec![pad_bottom, pad_right])),
        ("dilations", Attribute::IntArray(vec![dilate_x, dilate_y])),
        ("spatial_output_padding", Attribute::IntArray(vec![0, 0])),
        ("operandSegmentSizes", Attribute::IntArray(vec![1, 1, 0, 0])),
    ] {
        rw.ctx.set_attr(trans_conv, k, v);
    }
    // extendOpLoc(transConv, "as_transcov")
    let base = rw.ctx.op(d2s_op).loc.clone().unwrap_or_default();
    rw.ctx.op_mut(trans_conv).loc = Some(crate::vpux::dialect::ie::append_loc_str(
        &base,
        "as_transcov",
    ));
    let out = rw.ctx.op(trans_conv).results[0];
    rw.replace_op(d2s_op, &[out]);
    Ok(true)
}

/// ConvertDepth2SpaceToTransposedConv (:216-254).
struct ConvertDepth2SpaceToTransposedConv;

impl RewritePattern for ConvertDepth2SpaceToTransposedConv {
    fn name(&self) -> &'static str {
        "ConvertDepth2SpaceToTransposedConvPass::ConvertDepth2SpaceToTransposedConv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_d2s_to_transpose_conv.cpp:216-254"
    }
    fn root_op(&self) -> Option<OpName> {
        Some(DEPTH_TO_SPACE())
    }
    fn match_and_rewrite(&self, op: OpId, rw: &mut PatternRewriter) -> Result<bool, String> {
        let input = rw.ctx.op(op).operands[0];
        let input_shape = rw.ctx.value(input).ty.shape.raw().to_vec();
        let block_size = rw
            .ctx
            .get_attr(op, "block_size")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        // (:227-229)
        if block_size <= 0 {
            return Ok(false);
        }
        // (:231-234) — the arch40xx benefit verifier
        if !is_beneficial_conversion(rw.ctx, op) {
            return Ok(false);
        }
        // (:236-238) — E#109929 padded channels
        if rw.ctx.get_attr(op, "padded_channels").is_some() {
            return Ok(false);
        }
        // (:240-244)
        if input_shape[ACT_C] % (block_size * block_size) != 0 {
            return Ok(false);
        }
        let mode_is_blocks_first = matches!(rw.ctx.get_attr(op, "mode"), Some(Attribute::Opaque(m)) if m.contains("BLOCKS_FIRST"));
        // (:246-251) — the mode dispatch (BLOCKS_FIRST is the E#110158
        // unimplemented arm — matchFailed)
        if mode_is_blocks_first {
            return Ok(false);
        }
        if matches!(rw.ctx.get_attr(op, "mode"), Some(Attribute::Opaque(m)) if m.contains("DEPTH_FIRST"))
        {
            return convert_depth_first_op(rw, op);
        }
        // (:253) — unsupported mode
        Ok(false)
    }
}

/// ConvertDepth2SpaceToTransposedConvPass (:277-289) — the
/// seOpsEnabled parameter the verifier receives
/// (config::hasEnableSEPtrsOperations) is ignored by the arch40xx
/// verifier (the `const bool` parameter).
pub struct ConvertDepth2SpaceToTransposedConvPass;

impl Pass for ConvertDepth2SpaceToTransposedConvPass {
    fn name(&self) -> &'static str {
        "IE.convert-d2s-to-transposed-conv"
    }
    fn reference(&self) -> &'static str {
        "dialect/IE/transforms/passes/convert_d2s_to_transpose_conv.cpp:260-299 + pipelines.cpp:501-503"
    }
    fn run(&mut self, module: &mut IrContext, _ctx: &PassContext) -> Result<(), PassError> {
        for body in func_bodies(module) {
            let mut set = PatternSet::new();
            set.add(Box::new(ConvertDepth2SpaceToTransposedConv));
            collect_ops_and_apply_patterns(module, body, set).map_err(|e| PassError {
                pass: self.name(),
                message: e,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::{BlockId, OpBuilder};

    fn ty(shape: Vec<i64>, elem: ElemType) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            elem,
            MemoryKind::DDR,
        )
    }

    fn func_body(ctx: &mut IrContext) -> BlockId {
        let mb = ctx.module_block();
        let mut b = OpBuilder::new(ctx);
        let (_f, body) = b.create_with_body(OpName::new("func", "func"), vec![], vec![], mb);
        body
    }

    fn d2s(
        ctx: &mut IrContext,
        body: BlockId,
        in_t: NdType,
        out_t: NdType,
        bs: i64,
        mode: &str,
    ) -> OpId {
        let input = {
            let mut b = OpBuilder::new(ctx);
            let op = b.create(OpName::new("IE", "Negative"), vec![], vec![in_t], body);
            ctx.op(op).results[0]
        };
        let op = {
            let mut b = OpBuilder::new(ctx);
            b.create(DEPTH_TO_SPACE(), vec![input], vec![out_t], body)
        };
        ctx.set_attr(
            op,
            "block_size",
            Attribute::Int {
                value: bs,
                width: 64,
            },
        );
        ctx.set_attr(op, "mode", Attribute::Opaque(mode.into()));
        op
    }

    /// @DepthToSpaceWithConversionBS2 — the BS2 conversion: the
    /// [8, 32, 2, 2] weights, the binary FQ, the stride-2
    /// TransposedConvolution.
    #[test]
    fn test_convert_bs2() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = d2s(
            &mut ctx,
            body,
            ty(vec![1, 32, 3, 3], ElemType::F16),
            ty(vec![1, 8, 6, 6], ElemType::F16),
            2,
            "#IE.depth_to_space_mode<DEPTH_FIRST>",
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDepth2SpaceToTransposedConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        let ops = ctx.walk_block(body);
        assert!(!ops.iter().any(|&o| ctx.op(o).name == DEPTH_TO_SPACE()));
        let conv = ops
            .iter()
            .copied()
            .find(|&o| ctx.op(o).name == OpName::new("IE", "TransposedConvolution"))
            .unwrap();
        assert_eq!(
            ctx.get_attr(conv, "strides"),
            Some(&Attribute::IntArray(vec![2, 2]))
        );
        assert_eq!(
            ctx.get_attr(conv, "operandSegmentSizes"),
            Some(&Attribute::IntArray(vec![1, 1, 0, 0]))
        );
        // the weights const: [8, 32, 2, 2] f16 with exactly 32 taps set
        let weights = ctx.op(conv).operands[1];
        assert_eq!(
            ctx.value(weights).ty.shape.raw().to_vec(),
            vec![8, 32, 2, 2]
        );
        let fq = ctx.defining_op(weights).unwrap();
        assert_eq!(ctx.op(fq).name, FAKE_QUANTIZE());
        assert_eq!(
            ctx.get_attr(fq, "levels_or_low_fp_type")
                .and_then(|a| a.as_int()),
            Some(2)
        );
        // the weights window: [8, 32, 2, 2] f16 with exactly 32 taps set
        let weights_const = ctx.defining_op(ctx.op(fq).operands[0]).unwrap();
        let bytes = ctx
            .get_attr(weights_const, "content_bytes")
            .and_then(|a| a.as_byte_slice())
            .unwrap();
        let ones = bytes.chunks(2).filter(|w| w == &[0x00, 0x3c]).count();
        assert_eq!(ones, 32, "the identity taps: OC * KY * KX = 8*2*2");
        // the conv output: [1, 8, 6, 6]
        assert_eq!(
            ctx.value(ctx.op(conv).results[0]).ty.shape.raw().to_vec(),
            vec![1, 8, 6, 6]
        );
    }

    /// @DepthToSpaceWithoutConversionBS4 — the arch40xx verifier's
    /// blockSize >= 4 decline (the DMA route).
    #[test]
    fn test_decline_bs4() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = d2s(
            &mut ctx,
            body,
            ty(vec![1, 16, 5, 4], ElemType::F16),
            ty(vec![1, 1, 20, 16], ElemType::F16),
            4,
            "#IE.depth_to_space_mode<DEPTH_FIRST>",
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDepth2SpaceToTransposedConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// The verifier's inputChannels > 256 decline.
    #[test]
    fn test_decline_large_channels() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = d2s(
            &mut ctx,
            body,
            ty(vec![1, 512, 3, 3], ElemType::F16),
            ty(vec![1, 128, 6, 6], ElemType::F16),
            2,
            "#IE.depth_to_space_mode<DEPTH_FIRST>",
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDepth2SpaceToTransposedConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }

    /// BLOCKS_FIRST declines twice — the verifier first, the mode arm
    /// second (E#110158).
    #[test]
    fn test_decline_blocks_first() {
        let mut ctx = IrContext::default();
        let body = func_body(&mut ctx);
        let op = d2s(
            &mut ctx,
            body,
            ty(vec![1, 32, 3, 3], ElemType::F16),
            ty(vec![1, 8, 6, 6], ElemType::F16),
            2,
            "#IE.depth_to_space_mode<BLOCKS_FIRST>",
        );
        let out = ctx.op(op).results[0];
        let mut b = OpBuilder::new(&mut ctx);
        b.create(OpName::new("func", "return"), vec![out], vec![], body);
        ConvertDepth2SpaceToTransposedConvPass
            .run(&mut ctx, &PassContext::default())
            .unwrap();
        assert!(ctx.walk_block(body).iter().any(|&o| o == op));
    }
}
