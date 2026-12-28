//! The corpus-scoped VPU op surface: name constants + the `create`
//! builders the IE→VPU conversion patterns build with. Each entry cites
//! the .td def (`tblgen/vpux/compiler/dialect/VPU/ops/*.td`) and the
//! semantic .cpp (`src/vpux_compiler/src/dialect/VPU/IR/ops/*.cpp`).
//!
//! Builder fidelity note (judgment, recorded): the reference's
//! `VPU::XOp::create(...)` builders run the op's tablegen
//! InferTypeOpInterface; for every 1:1 rename pattern in
//! convert_layers_to_VPU.td the VPU op's type inference is the IE op's
//! (same td traits, same infer functions), so the builders here take the
//! result types from the converted IE op. A divergence would surface in
//! the wave-6 byte gate.

use crate::vpux::ir::types::{DimsOrder, NdType};
use crate::vpux::ir::{create_op_at, Attribute, InsertPos, IrContext, OpId, OpName, ValueId};
use std::collections::BTreeMap;

pub const MATMUL: fn() -> OpName = || OpName::new("VPU", "MatMul");
pub const ADD: fn() -> OpName = || OpName::new("VPU", "Add");
pub const MULTIPLY: fn() -> OpName = || OpName::new("VPU", "Multiply");
pub const SOFTMAX: fn() -> OpName = || OpName::new("VPU", "SoftMax");
pub const SWISH: fn() -> OpName = || OpName::new("VPU", "Swish");
pub const SIGMOID: fn() -> OpName = || OpName::new("VPU", "Sigmoid");
pub const RELU: fn() -> OpName = || OpName::new("VPU", "ReLU");
pub const RESHAPE: fn() -> OpName = || OpName::new("VPU", "Reshape");
pub const PERMUTE_CAST: fn() -> OpName = || OpName::new("VPU", "PermuteCast");
pub const GATHER: fn() -> OpName = || OpName::new("VPU", "Gather");
pub const ROPE: fn() -> OpName = || OpName::new("VPU", "RoPE");
pub const SPLIT: fn() -> OpName = || OpName::new("VPU", "Split");
pub const CONVOLUTION: fn() -> OpName = || OpName::new("VPU", "Convolution");
pub const MAX_POOL8: fn() -> OpName = || OpName::new("VPU", "MaxPool8");
pub const ATTENTION_DMA: fn() -> OpName = || OpName::new("VPU", "AttentionDMA");
pub const AFFINE_RESHAPE: fn() -> OpName = || OpName::new("VPU", "AffineReshape");
pub const MEM_PERMUTE: fn() -> OpName = || OpName::new("VPU", "MemPermute");
pub const PERMUTE_QUANTIZE: fn() -> OpName = || OpName::new("VPU", "PermuteQuantize");
pub const LAYOUT_CAST: fn() -> OpName = || OpName::new("VPU", "LayoutCast");
pub const EXPAND: fn() -> OpName = || OpName::new("VPU", "Expand");
pub const SLICE: fn() -> OpName = || OpName::new("VPU", "Slice");
// LFM ROUND-14 (the StridedSlice pairing, piece 3): RewriteStridedSlice
// (convert_layers_to_VPU.td:1493-1507) renames the surviving
// IE.StridedSlice population here; the bufferize pattern owns the
// product (bufferize_vpu_ops_interface.cpp:192-212, piece 4)
pub const STRIDED_SLICE: fn() -> OpName = || OpName::new("VPU", "StridedSlice");
pub const SCALE_SHIFT: fn() -> OpName = || OpName::new("VPU", "ScaleShift");
pub const MAX_POOL: fn() -> OpName = || OpName::new("VPU", "MaxPool");
pub const SHAPE_CAST: fn() -> OpName = || OpName::new("VPU", "ShapeCast");
// GQA2 RECONCILE: the ScatterUpdate/Greater/Select renames
// (convert_layers_to_VPU) — additive consts, no behavior change
pub const GREATER: fn() -> OpName = || OpName::new("VPU", "Greater");
pub const SELECT: fn() -> OpName = || OpName::new("VPU", "Select");
pub const SCATTER_UPDATE: fn() -> OpName = || OpName::new("VPU", "ScatterUpdate");
pub const SCATTER_UPDATE_SW_DMA: fn() -> OpName = || OpName::new("VPU", "ScatterUpdateSwDma");
// The LLM-graph SHAVE classes (convert_layers_to_VPU.td renames):
// Tile (:117), ReduceSum (:287), Sin (:711), Cos (:726), BitwiseAnd
// (:1104), RMS (:2220)
pub const TILE: fn() -> OpName = || OpName::new("VPU", "Tile");
pub const REDUCE_SUM: fn() -> OpName = || OpName::new("VPU", "ReduceSum");
pub const SIN: fn() -> OpName = || OpName::new("VPU", "Sin");
pub const COS: fn() -> OpName = || OpName::new("VPU", "Cos");
pub const BITWISE_AND: fn() -> OpName = || OpName::new("VPU", "BitwiseAnd");
pub const RMS: fn() -> OpName = || OpName::new("VPU", "RMS");
// The comparison/eltwise family the qwen mask chain needs
// (convert_layers_to_VPU.td createEltwiseOp renames):
// Less (:1063), LessEqual (:1068), GreaterEqual (:1080), Maximum
// (:1140), Equal (:1145), NotEqual (:1151)
pub const LESS: fn() -> OpName = || OpName::new("VPU", "Less");
pub const LESS_EQUAL: fn() -> OpName = || OpName::new("VPU", "LessEqual");
pub const GREATER_EQUAL: fn() -> OpName = || OpName::new("VPU", "GreaterEqual");
pub const MAXIMUM: fn() -> OpName = || OpName::new("VPU", "Maximum");
pub const EQUAL: fn() -> OpName = || OpName::new("VPU", "Equal");
pub const NOT_EQUAL: fn() -> OpName = || OpName::new("VPU", "NotEqual");
// :1777-1781 — the qwen mask-chain ScatterND rename
pub const SCATTER_ND_UPDATE: fn() -> OpName = || OpName::new("VPU", "ScatterNDUpdate");

/// The NCE op names the ConvertIEToVPUNCE strategy dispatches on
/// (NPU37XX/conversion/impl/convert_IE_to_VPU_NCE_strategy.cpp:78-85 —
/// shared by NPU40XX through StrategiesInitializer40XX,
/// NPU40XX/dialect/VPU/strategies_initializer.cpp:126-129). The
/// conversion patterns that BUILD them (ConvToNCE, MatMulToNCE,
/// EltwiseToNCE, ...) are a recorded wave-5 gap (weight tables / PPE /
/// sparsity machinery); the names are registered so the legality surface
/// and the registry lookups resolve.
pub const NCE_CONVOLUTION: fn() -> OpName = || OpName::new("VPU", "NCE.Convolution");
pub const NCE_DEPTH_CONVOLUTION: fn() -> OpName = || OpName::new("VPU", "NCE.DepthConvolution");
pub const NCE_COMPRESS_CONVOLUTION: fn() -> OpName =
    || OpName::new("VPU", "NCE.CompressConvolution");
pub const NCE_MATMUL: fn() -> OpName = || OpName::new("VPU", "NCE.MatMul");
pub const NCE_ELTWISE: fn() -> OpName = || OpName::new("VPU", "NCE.Eltwise");
pub const NCE_PERMUTE: fn() -> OpName = || OpName::new("VPU", "NCE.Permute");
pub const NCE_MAX_POOL: fn() -> OpName = || OpName::new("VPU", "NCE.MaxPool");
pub const NCE_AVERAGE_POOL: fn() -> OpName = || OpName::new("VPU", "NCE.AveragePool");
pub const NCE_INTERPOLATE: fn() -> OpName = || OpName::new("VPU", "NCE.Interpolate");

/// VPU::XOp::create at `pos` — the shared builder core: same operands,
/// explicit result types, the ORIGINAL op's attrs carried (the DRR
/// NativeCodeCall builders pass the same attr objects through).
pub fn create_vpu_op_at(
    ctx: &mut IrContext,
    name: OpName,
    operands: Vec<ValueId>,
    result_types: Vec<NdType>,
    loc: &str,
    pos: InsertPos,
    attrs: BTreeMap<String, Attribute>,
) -> OpId {
    let op = create_op_at(
        ctx,
        name,
        operands,
        result_types,
        Some(loc.to_string()),
        pos,
    );
    for (k, v) in attrs {
        ctx.set_attr(op, &k, v);
    }
    op
}

/// VPU::ReshapeOp::create(builder, loc, input, shapeAttr)
/// (VPU/ops/shape_manipulation.td def VPU_ReshapeOp; the AddRewrite
/// rank-wrap path builds these — convert_layers_to_VPU.cpp:742-743).
pub fn create_reshape(
    ctx: &mut IrContext,
    pos: InsertPos,
    loc: &str,
    input: ValueId,
    shape: &[i64],
) -> OpId {
    let in_ty = ctx.value(input).ty.clone();
    let order = DimsOrder::from_num_dims(shape.len());
    let ty = NdType::new(
        crate::vpux::ir::types::Shape(shape.to_vec()),
        order,
        in_ty.elem_type,
        in_ty.mem_kind,
    );
    let op = create_op_at(
        ctx,
        RESHAPE(),
        vec![input],
        vec![ty],
        Some(loc.to_string()),
        pos,
    );
    ctx.set_attr(op, "shape", Attribute::IntArray(shape.to_vec()));
    op
}
