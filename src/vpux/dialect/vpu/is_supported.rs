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
use crate::vpux::ir::{IrContext, OpId};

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

/// The ConvertIEToVPUNCE strategy's dynamic-legality isSupported calls
/// NOT yet translated — each sits behind untranslated machinery
/// (aligned-channels checks, quantized types, weight-table shapes):
///
/// - `VPU::NCEConvolutionOp::isSupported` /
///   `VPU::NCECompressConvolutionOp::isSupported`
///   (VPU/IR/ops/nce_convolution.cpp / nce_compress_convolution.cpp)
/// - `VPU::NCEDepthConvolutionOp::isSupported`
/// - `VPU::NCEMaxPoolOp::isSupported` / `VPU::NCEAveragePoolOp::isSupported`
/// - `VPU::NCEEltwiseOp::isSupported` (the eltwise form with
///   allowDifferentScales/allowDifferentZp — distinct from the
///   NCEInvariant eltwise check wave 4 translated)
/// - `VPU::NCEPermuteOp::isSupported`
///
/// (NPU37XX/conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp:31-72,
/// shared by NPU40XX.) Recording them here keeps the strategy target's
/// shape visible; wiring them is wave-5 follow-up work.
pub const NCE_STRATEGY_IS_SUPPORTED_GAPS: &[&str] = &[
    "VPU::NCEConvolutionOp::isSupported",
    "VPU::NCECompressConvolutionOp::isSupported",
    "VPU::NCEDepthConvolutionOp::isSupported",
    "VPU::NCEMaxPoolOp::isSupported",
    "VPU::NCEAveragePoolOp::isSupported",
    "VPU::NCEEltwiseOp::isSupported",
    "VPU::NCEPermuteOp::isSupported",
];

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
