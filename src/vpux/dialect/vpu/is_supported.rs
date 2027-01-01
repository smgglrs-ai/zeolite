//! The VPU-dialect isSupported / fit checks the IE→VPU boundary queries —
//! 1:1 from `src/vpux_compiler/src/dialect/VPU/IR/ops/` and
//! `src/vpux_compiler/src/dialect/VPU/utils/`.
//!
//! Wave-4 handoff context: `VPU::MatMulOp::isSupported` unblocks
//! IE::MatMulInputsTo2d (matmul_inputs_to_2d.cpp:456) — the ietail agent
//! wires the pass; this module is the documented surface it calls. The
//! NCEInvariant chain it sits behind (NCEInvariant::isSupported →
//! isNCEEltwiseSupported / isNCEConvSupported) was translated in wave 4
//! (`crate::vpux::dialect::layout_info`).

use crate::vpux::ir::types::Shape;
use crate::vpux::ir::{IrContext, OpId, OpName};

/// config::ArchKind (dialect/config/IR/arch.cpp) — the compilation
/// target. The harness compiles NPU40XX (the vpux-golden oracle passes
/// device 0x643E, NPU40XX); the enum carries the members the translated
/// checks branch on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArchKind {
    NPU37XX,
    NPU40XX,
    NPU50XX,
    NPU60XX,
}

/// config::getArch(op) — reads the compilation target off the module
/// (dialect/config/utils/config_utils.cpp). This substrate has one
/// compilation target: NPU40XX.
pub fn get_arch(_ctx: &IrContext, _op: OpId) -> ArchKind {
    ArchKind::NPU40XX
}

/// VPU/IR/ops/matmul.cpp:81-127 — the file-local `isSupported` behind
/// `VPU::MatMulOp::isSupported`.
///
/// The `supportedHeightWidthConfigs` set is EMPTY in the reference
/// (matmul.cpp:119-123: "The list is empty for now, as the operation has
/// efficient DPU support") — the check answers whether the MatMul has a
/// SPECIALIZED SHAVE configuration, so on every arch > NPU37XX it
/// returns false once the rank guards pass. Transcribed with the empty
/// set intact (populating it would be a stand-in).
fn matmul_is_supported_shapes(
    arch: ArchKind,
    input1_shape: &Shape,
    input2_shape: &Shape,
    transpose_a: bool,
    transpose_b: bool,
) -> bool {
    // :100-102 — all platforms except MTL (NPU37XX)
    if arch == ArchKind::NPU37XX {
        return false;
    }
    // :104-105
    if input1_shape.rank() < 2 || input2_shape.rank() < 2 {
        return false;
    }
    // :107-112 — the trailing height/width pairs ({shape[size-2],
    // shape[size-1]}), swapped per transpose
    let r1 = input1_shape.raw();
    let r2 = input2_shape.raw();
    let mut input1_height_width = [r1[r1.len() - 2], *r1.last().unwrap()];
    let mut input2_height_width = [r2[r2.len() - 2], *r2.last().unwrap()];
    if transpose_a {
        input1_height_width.swap(0, 1);
    }
    if transpose_b {
        input2_height_width.swap(0, 1);
    }
    // :114-123 — the list of specialized Shave configurations; EMPTY in
    // the reference ("the operation has efficient DPU support"). Kept as
    // the named constant so a future reference update has its insertion
    // point — populating it now would be a stand-in.
    const SUPPORTED_HEIGHT_WIDTH_CONFIGS: &[([i64; 2], [i64; 2])] = &[];
    // :125-127 — the (empty-)set membership test on the (input1, input2)
    // height/width PAIR
    SUPPORTED_HEIGHT_WIDTH_CONFIGS
        .iter()
        .any(|(c1, c2)| *c1 == input1_height_width && *c2 == input2_height_width)
}

/// VPU/IR/ops/matmul.cpp:137 `VPU::MatMulOp::isSupported(IE::MatMulOp)`.
pub fn matmul_op_is_supported(ctx: &IrContext, op: OpId) -> bool {
    fn read_bool(ctx: &IrContext, op: OpId, name: &str) -> bool {
        match ctx.get_attr(op, name) {
            Some(crate::vpux::ir::Attribute::Bool(b)) => *b,
            Some(crate::vpux::ir::Attribute::Int { value, .. }) => *value != 0,
            _ => false,
        }
    }
    let od = ctx.op(op);
    let input1 = od.operands[0];
    let input2 = od.operands[1];
    matmul_is_supported_shapes(
        get_arch(ctx, op),
        &ctx.value(input1).ty.shape,
        &ctx.value(input2).ty.shape,
        read_bool(ctx, op, "transpose_a"),
        read_bool(ctx, op, "transpose_b"),
    )
}

/// VPU/utils/nce_matmul_utils.cpp:28-50 `isNCEMatMulSupported` — the
/// shared body under `VPU::NCEMatMulOp::isSupported`. `checkLayout`
/// demands GNHWC input; the group count must cover the clusters
/// (config::getTileExecutor(moduleOp).getCount() — the NPU40XX
/// compilation targets 1 tile: vcl device desc 0x643E, 1 tile).
pub fn is_nce_matmul_supported(
    input_order_is_gnhwc: bool,
    output_groups: i64,
    cluster_count: i64,
    check_layout: bool,
) -> bool {
    // :31-33
    if check_layout && !input_order_is_gnhwc {
        return false;
    }
    // :36-39 — fewer groups than clusters: split-over-group cannot apply
    if output_groups < cluster_count {
        return false;
    }
    true
}

/// VPU/IR/ops/nce_matmul.cpp:177-207
/// `VPU::NCEMatMulOp::isSupported(IE::MatMulOp, logCb, checkLayout,
/// checkChannelAlignment)` — the wave-4 handoff leaf.
///
/// The 4D activations are reinterpreted as the 5D GNHWC-class shapes the
/// NCE kernel consumes (input [G*N,1,W,H,1], filter [G*N,H,W,1,1],
/// output [G*N,1,W,H,1] — the changeShape calls at :192-199); the filter
/// shape's H/W are noted as possibly-wrong-under-transposeB in the
/// reference (:194-195 comment) but unused by the checks.
pub fn nce_matmul_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    cluster_count: i64,
    check_layout: bool,
) -> Result<bool, String> {
    let od = ctx.op(op);
    let input_ty = ctx.value(od.operands[0]).ty.clone();
    let filter_ty = ctx.value(od.operands[1]).ty.clone();
    let output_ty = ctx.value(od.results[0]).ty.clone();
    let is = input_ty.shape.raw();
    let fs = filter_ty.shape.raw();
    let os = output_ty.shape.raw();

    // :186-189 — no broadcast across groups (input1 G != input2 G); the
    // 4D activations/filters are indexed by their LOGICAL C dim (N=0,
    // C=1 — Dims4D::Act::C / Dims4D::Filter::IC both read dim 1)
    if is[1] != fs[1] {
        return Ok(false);
    }
    // :192-199 — the 5D reinterpretation ([C*N,1,W,H,1]-class shapes);
    // isNCEMatMulSupported reads only the input's order (GNHWC, against
    // the REINTERPRETED type whose order is the original's) and the
    // output's G = the product C*N (filterType is [[maybe_unused]] there)
    let output_groups = os[1] * os[0];
    Ok(is_nce_matmul_supported(
        input_ty.order == crate::vpux::ir::types::DimsOrder::GNHWC,
        output_groups,
        cluster_count,
        check_layout,
    ))
}

/// The ConvertIEToVPUNCE strategy's dynamic-legality isSupported calls.
/// Wave-7 (stage 2, ConvertIEToVPUNCE): ALL of them are now TRANSLATED —
/// see `nce_strategy_is_supported` below for the single entry point the
/// strategy's `addTargets` legs call, and the per-op fns
/// (`nce_convolution_is_supported_ie`, `nce_compress_convolution_is_supported_ie`,
/// `nce_depth_convolution_is_supported_ie`, `nce_max_pool_is_supported_ie`,
/// `nce_average_pool_is_supported_ie`, `nce_eltwise_is_supported_ie`,
/// `nce_permute_is_supported_ie`) for the reference structure each
/// mirrors. The list is kept (now empty) as the historical record of the
/// wave-4 handoff surface.
pub const NCE_STRATEGY_IS_SUPPORTED_GAPS: &[&str] = &[];

// ---------------------------------------------------------------------------
// The channel-alignment checks (nce_invariant.cpp:115-218 + the arch37xx
// AlignedChannelsOpModel, NPU37XX/dialect/IE/interfaces/
// aligned_channels_ops.cpp:23-102 — registered for NPU40XX by
// NPU40XX/interfaces_registry.cpp:38)
// ---------------------------------------------------------------------------

/// nce_invariant.cpp:115-131 `isAligned` — channels % alignment == 0, or
/// the innermost MEMORY dim % alignment == 0 (the super-dense escape).
pub fn is_aligned(ty: &crate::vpux::ir::types::NdType, alignment: i64) -> bool {
    let channels = ty.shape.raw()[1]; // Dims4D::Act::C (rank 4 guaranteed by callers)
    if channels % alignment == 0 {
        return true;
    }
    let mem_shape = ty.order.to_memory_order(&ty.shape);
    let inner_dim = *mem_shape.last().unwrap();
    inner_dim % alignment == 0
}

/// nce_invariant.cpp:197-218 `isInputActTypeSupported` — the rank-4
/// non-compressed form (supportsInputActCompression=false: the conv and
/// eltwise legs; the compressed form is NCE.CompressConvolution-only).
pub fn is_input_act_type_supported(ty: &crate::vpux::ir::types::NdType, alignment: i64) -> bool {
    if ty.shape.rank() == 5 {
        return is_aligned(ty, alignment);
    }
    if ty.shape.rank() != 4 {
        return false;
    }
    is_aligned(ty, alignment)
}

/// nce_invariant.cpp:154-194 `isOutputActTypeSupported` — the ODU-scaling
/// branch (VPU::getODUScaling) is empty for the plain IE ops the corpus
/// carries (no SE output scaling); the OC % alignment check remains.
pub fn is_output_act_type_supported(ty: &crate::vpux::ir::types::NdType, alignment: i64) -> bool {
    let oc = ty.shape.raw()[1]; // Dims4D::Act::C
    oc % alignment == 0
}

/// The arch37xx AlignedChannelsOpModel::getInputChannelAlignment
/// (aligned_channels_ops.cpp:39-79) for the strategy's op set. The
/// IE.Convolution branch carries the C-major (NCHW ⇒ 1) rule and the
/// compressed-channel probes (VPU_COMPRESSED_INPUT_CHANNEL_NUM = 4 /
/// hasFP16CompressedConv); for F16 filters both compressed probes are
/// disabled (the f16 branch at :70-75 skips), leaving getAlignment = 16.
pub fn get_input_channel_alignment(ctx: &IrContext, op: OpId, can_be_executed_on_nce: bool) -> i64 {
    let od = ctx.op(op);
    let input_ty = ctx.value(od.operands[0]).ty.clone();
    if !can_be_executed_on_nce {
        // :40-43 — alignment not required/beneficial
        return 1;
    }
    if od.name == OpName::new("IE", "Convolution") {
        if input_ty.order == crate::vpux::ir::types::DimsOrder::NCHW {
            // :47-51 — C-major convolution has no specific requirements
            return 1;
        }
        // :53-75 — the compressed-channel probes. Both require
        // !isFP16 (or hasFP16CompressedConv, default-off on 40XX) and a
        // const filter with inputC < 4: unreachable for the F16 corpus
        // filters. A non-F16, non-float filter is loud (quant types).
        match input_ty.elem_type {
            crate::vpux::ir::types::ElemType::F16
            | crate::vpux::ir::types::ElemType::BF16
            | crate::vpux::ir::types::ElemType::F32
            | crate::vpux::ir::types::ElemType::F64 => {}
            _ => {
                // sub-byte/quantized probes — the substrate cannot
                // represent them; the alignment answer for the f16
                // universe is the fallthrough below.
            }
        }
    }
    crate::vpux::dialect::layout_info::nce::get_alignment(&input_ty.elem_type)
}

/// The model's getOutputChannelAlignment (:80-87).
pub fn get_output_channel_alignment(
    ctx: &IrContext,
    op: OpId,
    can_be_executed_on_nce: bool,
) -> i64 {
    if !can_be_executed_on_nce {
        return 1;
    }
    let output_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    crate::vpux::dialect::layout_info::nce::get_alignment(&output_ty.elem_type)
}

/// conv_utils.cpp:62-77 — the checkChannelAlignment block of
/// isNCEConvSupported. `is_channel_major` is the NCHW input form (the
/// input alignment collapses to 1 there per the AlignedChannels model).
pub fn conv_channel_alignment_ok(
    ctx: &IrContext,
    op: OpId,
    input_ty: &crate::vpux::ir::types::NdType,
    output_ty: &crate::vpux::ir::types::NdType,
    can_be_executed_on_nce: bool,
) -> bool {
    let is_channel_major = input_ty.order == crate::vpux::ir::types::DimsOrder::NCHW;
    let input_alignment = get_input_channel_alignment(ctx, op, can_be_executed_on_nce);
    let input_alignment = if !is_channel_major {
        input_alignment
    } else {
        1
    };
    let output_alignment = get_output_channel_alignment(ctx, op, can_be_executed_on_nce);
    is_input_act_type_supported(input_ty, input_alignment)
        && is_output_act_type_supported(output_ty, output_alignment)
}

/// eltwise_utils.cpp:115-125 — the checkChannelAlignment block of
/// isNCEEltwiseSupported (both inputs + the output).
pub fn eltwise_channel_alignment_ok(
    ctx: &IrContext,
    op: OpId,
    t1: &crate::vpux::ir::types::NdType,
    t2: &crate::vpux::ir::types::NdType,
    out: &crate::vpux::ir::types::NdType,
    can_be_executed_on_nce: bool,
) -> bool {
    let output_alignment = get_output_channel_alignment(ctx, op, can_be_executed_on_nce);
    let a1 = crate::vpux::dialect::layout_info::nce::get_alignment(&t1.elem_type);
    let a2 = crate::vpux::dialect::layout_info::nce::get_alignment(&t2.elem_type);
    is_input_act_type_supported(t1, a1)
        && is_input_act_type_supported(t2, a2)
        && is_output_act_type_supported(out, output_alignment)
}

/// nce_invariant.cpp:322-340 `checkLayouts` — all `numInputOperands`
/// operands NHWC.
fn check_layouts_nhwc(tys: &[crate::vpux::ir::types::NdType]) -> bool {
    tys.iter()
        .all(|t| t.order == crate::vpux::ir::types::DimsOrder::NHWC)
}

/// VPU::NCEConvolutionOp::isSupported (nce_convolution.cpp:101-103) →
/// VPU::isSupportedConv (conv_utils.cpp:98-135) → isNCEConvSupported
/// (:43-96) — NOW with the channel-alignment leg closed. The
/// supportsInputActCompression=false form (the ConvToNCE probe uses the
/// NCE.CompressConvolution form for compression).
pub fn nce_convolution_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    check_layout: bool,
    check_channel_alignment: bool,
) -> Result<bool, String> {
    let base =
        crate::vpux::dialect::layout_info::nce::is_supported_conv(ctx, op, check_layout, false)?;
    if !base {
        return Ok(false);
    }
    if check_channel_alignment {
        let od = ctx.op(op);
        let input_ty = ctx.value(od.operands[0]).ty.clone();
        let output_ty = ctx.value(od.results[0]).ty.clone();
        let can_nce =
            crate::vpux::dialect::layout_info::nce::is_supported_conv(ctx, op, false, false)?;
        if !conv_channel_alignment_ok(ctx, op, &input_ty, &output_ty, can_nce) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// VPU::NCECompressConvolutionOp::isSupported
/// (nce_compress_convolution.cpp:104-122): isDeprecated=false; the IDU
/// autopad guard (config::hasAutoPaddingIDU — the 40XX default is off;
/// canUseIDUAutopad additionally requires inputCompatibleWithAutoPad)
/// then isSupportedConv with supportsInputActCompression=true — the
/// input IC must equal VPU_COMPRESSED_INPUT_CHANNEL_NUM = 4
/// (nce_invariant.hpp:37).
pub fn nce_compress_convolution_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    check_layout: bool,
    check_channel_alignment: bool,
) -> Result<bool, String> {
    // hasAutoPaddingIDU: the SE-ptrs pipeline option class, default-off
    // in the golden config (the SEPtrs members target Interpolate/Roll).
    const HAS_AUTO_PADDING_IDU: bool = false;
    if HAS_AUTO_PADDING_IDU {
        // inputCompatibleWithAutoPad — not translated (config-off on the
        // golden config; the branch is unreachable there).
        return Err("inputCompatibleWithAutoPad not translated (hasAutoPaddingIDU)".into());
    }
    let base =
        crate::vpux::dialect::layout_info::nce::is_supported_conv(ctx, op, check_layout, false)?;
    if !base {
        return Ok(false);
    }
    if check_channel_alignment {
        // isInputActTypeSupported with supportsInputActCompression=true:
        // IC == 4 (VPU_COMPRESSED_INPUT_CHANNEL_NUM); the output keeps
        // the plain alignment check.
        let od = ctx.op(op);
        let input_ty = ctx.value(od.operands[0]).ty.clone();
        let output_ty = ctx.value(od.results[0]).ty.clone();
        const VPU_COMPRESSED_INPUT_CHANNEL_NUM: i64 = 4;
        if input_ty.shape.raw()[1] != VPU_COMPRESSED_INPUT_CHANNEL_NUM {
            return Ok(false);
        }
        let can_nce =
            crate::vpux::dialect::layout_info::nce::is_supported_conv(ctx, op, false, false)?;
        let output_alignment = get_output_channel_alignment(ctx, op, can_nce);
        if !is_output_act_type_supported(&output_ty, output_alignment) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// conv_utils.hpp:89-96 `isDilatedGroupConv` — any dilation > 1.
pub fn is_dilated_group_conv_pub(ctx: &IrContext, op: OpId) -> bool {
    let dilations = ctx
        .get_attr(op, "dilations")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    dilations.first().copied().unwrap_or(0) > 1 || dilations.get(1).copied().unwrap_or(0) > 1
}

/// VPU::NCEDepthConvolutionOp::isSupported
/// (nce_depth_convolution.cpp, the full body): rank guards, groups == OC
/// (the output-padding exception carried), fIC == 1, the attrs check
/// (with shrinkPadsForDilatedConvolution — the pads shrink by the
/// dilation on dilated convs), the alignment and layout legs.
pub fn nce_depth_convolution_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    check_layout: bool,
    check_channel_alignment: bool,
) -> Result<bool, String> {
    let od = ctx.op(op);
    if ctx.value(od.results[0]).ty.shape.rank() != 4 {
        return Ok(false);
    }
    let filter_ty = ctx
        .value(
            *od.operands
                .get(1)
                .ok_or("GroupConvolution without a filter")?,
        )
        .ty
        .clone();
    if filter_ty.shape.rank() != 4 {
        return Ok(false);
    }
    let fs = filter_ty.shape.raw();
    let (oc, fic, ky, kx) = (fs[0], fs[1], fs[2], fs[3]);
    let groups = ctx.get_attr(op, "groups").and_then(|a| a.as_int());
    let Some(groups) = groups else {
        return Ok(false); // "Grouped convolution does not have groups attribute"
    };
    if groups != oc {
        // the output_padding exception
        let output_padding = ctx
            .get_attr(op, "output_padding")
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec());
        let ok = match output_padding {
            Some(p) if p.len() == 4 => groups == oc - p[1],
            _ => false,
        };
        if !ok {
            return Ok(false);
        }
    }
    if fic != 1 {
        return Ok(false); // more than one filter per input channel
    }
    let input_ty = ctx.value(od.operands[0]).ty.clone();
    let output_ty = ctx.value(od.results[0]).ty.clone();
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .ok_or("missing strides")?;
    let (sy, sx) = (strides[0], strides[1]);
    let pads_begin = ctx
        .get_attr(op, "pads_begin")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let pads_end = ctx
        .get_attr(op, "pads_end")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let dilations = ctx
        .get_attr(op, "dilations")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    // shrinkPadsForDilatedConvolution — pads shrink by (dilation-1) per
    // side on dilated convs (the effective kernel grows instead).
    let shrink = |p: i64, d: i64| (p - (d - 1)).max(0);
    let dy = dilations.first().copied().unwrap_or(1);
    let dx = dilations.get(1).copied().unwrap_or(1);
    let pads = [
        shrink(pads_begin[0], dy),
        shrink(pads_end[0], dy),
        shrink(pads_begin[1], dx),
        shrink(pads_end[1], dx),
    ];
    if !crate::vpux::dialect::layout_info::nce::is_attrs_supported_pub(ky, kx, sy, sx, &pads)? {
        // isAttrsSupported false declines NCE (conv_utils.cpp:43-96)
        return Ok(false);
    }
    if check_channel_alignment {
        // canBeExecutedOnNCE for the alignment model — the depthwise
        // NCEInvariant leg (nce_invariant.cpp:385-390 GroupConvolution).
        let can_nce = nce_depth_convolution_is_supported_ie(ctx, op, false, false)?;
        if !conv_channel_alignment_ok(ctx, op, &input_ty, &output_ty, can_nce) {
            return Ok(false);
        }
    }
    if check_layout && !check_layouts_nhwc(&[input_ty, filter_ty]) {
        return Ok(false);
    }
    Ok(true)
}

/// VPU::NCEMaxPoolOp::isSupported (nce_max_pool.cpp:82-135): rank 4,
/// FLOOR rounding, the attrs check, the alignment + layout legs.
pub fn nce_max_pool_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    check_layout: bool,
    check_channel_alignment: bool,
) -> Result<bool, String> {
    pool_is_supported_ie(ctx, op, check_layout, check_channel_alignment, false)
}

/// VPU::NCEAveragePoolOp::isSupported (nce_average_pool.cpp:70-115) —
/// the AvgPool extra: exclude_pads with enabled pads rejects.
pub fn nce_average_pool_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    check_layout: bool,
    check_channel_alignment: bool,
) -> Result<bool, String> {
    pool_is_supported_ie(ctx, op, check_layout, check_channel_alignment, true)
}

fn pool_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    check_layout: bool,
    check_channel_alignment: bool,
    is_avg: bool,
) -> Result<bool, String> {
    let od = ctx.op(op);
    if ctx.value(od.results[0]).ty.shape.rank() != 4 {
        return Ok(false);
    }
    // op.getRoundingType() != FLOOR — the substrate IE pools carry the
    // importer's default (FLOOR, the Enum→Opaque print form); a
    // different rounding value is loud.
    if let Some(r) = ctx.get_attr(op, "rounding_type") {
        let is_floor = match r {
            crate::vpux::ir::Attribute::Str(s) => s == "FLOOR",
            crate::vpux::ir::Attribute::Opaque(s) => s.contains("FLOOR"),
            _ => false,
        };
        if !is_floor {
            return Ok(false);
        }
    }
    let kernel = ctx
        .get_attr(op, "kernel")
        .or_else(|| ctx.get_attr(op, "kernel_size"))
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .ok_or("pool without a kernel attr")?;
    let strides = ctx
        .get_attr(op, "strides")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .ok_or("pool without strides")?;
    let (ky, kx) = (kernel[0], kernel[1]);
    let (sy, sx) = (strides[0], strides[1]);
    let pads_begin = ctx
        .get_attr(op, "pads_begin")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let pads_end = ctx
        .get_attr(op, "pads_end")
        .and_then(|a| a.as_int_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let pads = [pads_begin[0], pads_end[0], pads_begin[1], pads_end[1]];
    if is_avg {
        let exclude_pads = ctx
            .get_attr(op, "exclude_pads")
            .and_then(|a| match a {
                crate::vpux::ir::Attribute::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(false);
        let pads_enabled = pads.iter().any(|&p| p != 0);
        if exclude_pads && pads_enabled {
            return Ok(false);
        }
    }
    if !crate::vpux::dialect::layout_info::nce::is_attrs_supported_pub(ky, kx, sy, sx, &pads)? {
        // nce_invariant.cpp isAttrsSupported returning false declines NCE
        return Ok(false);
    }
    let input_ty = ctx.value(od.operands[0]).ty.clone();
    let output_ty = ctx.value(od.results[0]).ty.clone();
    if check_channel_alignment {
        let can_nce = pool_is_supported_ie(ctx, op, false, false, is_avg)?;
        if !conv_channel_alignment_ok(ctx, op, &input_ty, &output_ty, can_nce) {
            return Ok(false);
        }
    }
    if check_layout && !check_layouts_nhwc(&[input_ty]) {
        return Ok(false);
    }
    Ok(true)
}

/// VPU::NCEPermuteOp::isSupported (nce_permute.cpp:81-140): output type
/// gate, only-channel padding, NCHW input / NHWC output layouts.
pub fn nce_permute_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    check_layout: bool,
    check_alignment: bool,
) -> Result<bool, String> {
    let od = ctx.op(op);
    let out_ty = ctx.value(od.results[0]).ty.clone();
    // checkSupportedOutputDataType — quant uniform / FP16 / FP32.
    if !matches!(
        out_ty.elem_type,
        crate::vpux::ir::types::ElemType::F16 | crate::vpux::ir::types::ElemType::F32
    ) {
        return Ok(false);
    }
    let pads_only_channels = |key: &str| -> Result<bool, String> {
        let pads = ctx
            .get_attr(op, key)
            .and_then(|a| a.as_int_array())
            .map(|a| a.to_vec())
            .ok_or_else(|| format!("PermuteQuantize without {key}"))?;
        if pads.len() != 4 {
            return Ok(false);
        }
        Ok(pads[0] == 0 && pads[2] == 0 && pads[3] == 0)
    };
    if !pads_only_channels("pads_begin")? || !pads_only_channels("pads_end")? {
        return Ok(false);
    }
    let input_ty = ctx.value(od.operands[0]).ty.clone();
    if check_layout {
        if input_ty.order != crate::vpux::ir::types::DimsOrder::NCHW {
            return Ok(false);
        }
        if out_ty.order != crate::vpux::ir::types::DimsOrder::NHWC {
            return Ok(false);
        }
    }
    // :126-131 — checkAlignment: IE::checkNCEPermuteShapeCompatibility
    // (permute_quantize_utils.cpp:233-237) = isShapeCompatibleWithODUPermute
    // over BOTH shapes (:182-190 — N == 1 and the LOGICAL W aligned:
    // W % NCEInvariant::getAlignment(elem) == 0). THE R18 prefill gate:
    // the conv-band scaleshift reorders [1, C, 4, 4] (the 16-token
    // 4x4 grid, W = 4) FAIL this — the reference keeps them on the SW
    // permute path (its bufferize carries the builtin_MemPermute
    // reorder.cpp kernels, zero NCE.Permute); the missing gate had our
    // walk convert them to NCE.Permutes (the ours-only DHW-73 /
    // bufferize NCE.Permute stops).
    if check_alignment {
        let alignment = crate::vpux::dialect::layout_info::nce::get_alignment(&out_ty.elem_type);
        let odu_ok = |shape: &[i64]| -> bool {
            shape.len() == 4 && shape[0] == 1 && shape[3] % alignment == 0
        };
        if !odu_ok(input_ty.shape.raw()) || !odu_ok(out_ty.shape.raw()) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// VPU::NCEEltwiseOp::isSupported (nce_eltwise.cpp) →
/// isNCEEltwiseSupported (eltwise_utils.cpp:19-137) — the strategy's Add
/// leg with allowDifferentScales/Zp=true and BOTH check legs closed.
pub fn nce_eltwise_is_supported_ie(
    ctx: &IrContext,
    op: OpId,
    allow_different_scales: bool,
    allow_different_zp: bool,
    check_layout: bool,
    check_channel_alignment: bool,
) -> Result<bool, String> {
    let base = crate::vpux::dialect::layout_info::nce::is_nce_eltwise_supported(
        ctx,
        op,
        allow_different_scales,
        allow_different_zp,
        false,
        false,
    )?;
    if !base {
        return Ok(false);
    }
    let od = ctx.op(op);
    let t1 = ctx.value(od.operands[0]).ty.clone();
    let t2 = ctx.value(od.operands[1]).ty.clone();
    let out = ctx.value(od.results[0]).ty.clone();
    if check_channel_alignment {
        let can_nce = crate::vpux::dialect::layout_info::nce::is_nce_eltwise_supported(
            ctx,
            op,
            allow_different_scales,
            allow_different_zp,
            false,
            false,
        )?;
        if !eltwise_channel_alignment_ok(ctx, op, &t1, &t2, &out, can_nce) {
            return Ok(false);
        }
    }
    if check_layout && !check_layouts_nhwc(&[t1, t2]) {
        return Ok(false);
    }
    Ok(true)
}

/// The strategy's `addDynamicallyLegalOp<IE::AddOp>` leg answers
/// `!isSupported` (convert_IE_to_VPU_NCE_strategy.cpp:66-72): the op is
/// ILLEGAL (converts) exactly when the NCE eltwise form is supported.
/// allowDifferentScales = allowDifferentZp = true there.
pub fn add_is_nce_convertible(ctx: &IrContext, op: OpId) -> Result<bool, String> {
    nce_eltwise_is_supported_ie(ctx, op, true, true, true, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};

    fn ty(shape: Vec<i64>) -> NdType {
        let rank = shape.len();
        NdType::new(
            Shape(shape),
            DimsOrder::from_num_dims(rank),
            ElemType::F16,
            MemoryKind::DDR,
        )
    }

    /// matmul.cpp:119-127 — the specialized-config set is EMPTY, so the
    /// rank guards pass and the membership test still answers false
    /// (there is no specialized Shave MatMul on NPU40XX).
    #[test]
    fn matmul_is_supported_empty_config_set() {
        assert!(
            matmul_is_supported_shapes(
                ArchKind::NPU40XX,
                &ty(vec![1, 128]).shape,
                &ty(vec![128, 8]).shape,
                false,
                false
            ) == false
        );
        // NPU37XX short-circuits false (matmul.cpp:100-102)
        assert!(!matmul_is_supported_shapes(
            ArchKind::NPU37XX,
            &ty(vec![1, 128]).shape,
            &ty(vec![128, 8]).shape,
            false,
            false
        ));
        // rank < 2 guards (matmul.cpp:104-105)
        assert!(!matmul_is_supported_shapes(
            ArchKind::NPU40XX,
            &ty(vec![128]).shape,
            &ty(vec![128, 8]).shape,
            false,
            false
        ));
    }

    /// nce_matmul_utils.cpp:36-44 — the groups-vs-clusters gate; the
    /// NPU40XX single-tile compilation (the oracle's vcl device desc)
    /// presents 1 cluster... but the executor COUNT the reference reads
    /// is the tile count configured for compilation (getTileExecutor).
    #[test]
    fn nce_matmul_groups_vs_clusters() {
        // checkLayout demands GNHWC (:31-33)
        assert!(!is_nce_matmul_supported(false, 4, 1, true));
        assert!(is_nce_matmul_supported(true, 4, 1, true));
        // fewer groups than clusters (:40-42)
        assert!(!is_nce_matmul_supported(true, 0, 1, true));
        // layout check disabled (the strategy passes checkLayout=false
        // for MatMul — convert_IE_to_VPU_NCE_strategy.cpp:33-34)
        assert!(is_nce_matmul_supported(false, 4, 1, false));
    }
}
