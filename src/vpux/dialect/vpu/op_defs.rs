//! GENERATED FILE — scripts/vpux-gen-vpu-ops.py (stage39-opsvpu) from
//! the pinned npu_compiler tree (0ce4ad625). DO NOT EDIT BY HAND; rerun
//! the generator. The discovery replicates scripts/vpux-census-supply.py
//! census_ops() exactly, so this table and the supply census count the
//! same 242 defs.
//!
//! These are DEFINITIONS — the dialect vocabulary (mlir-tblgen's
//! generated Op classes), each with its .td def citation and the
//! semantic .cpp the transcription is checked against. Pass BEHAVIOR is
//! separate and recorded, not faked: an entry here makes the name
//! resolvable (`DialectRegistry::lookup`), it does not claim the op's
//! verifiers/builders/conversion patterns are translated.

use crate::vpux::ir::registry::OpDefinition;

/// One VPU op definition plus the interface/trait surface the
/// pass families dispatch on (NCE / sparsity / view-like /
/// eltwise / VerticalFusion / tiling / clustered interfaces).
pub struct VpuOpDef {
    pub op: OpDefinition,
    pub traits: &'static [&'static str],
}

/// The greppable registration form (the census's modeled-op
/// scanner matches this invocation — OPSIE RECONCILE: unify
/// with the IE dialect's generator once it lands).
macro_rules! vpux_op_def {
    ($dialect:literal, $mnemonic:literal, $td:literal, $cpp:literal,
     $summary:literal, $traits:expr) => {
        VpuOpDef {
            op: OpDefinition::new($dialect, $mnemonic, $td, $cpp, $summary),
            traits: $traits,
        }
    };
}

/// The FULL VPU op table (ops/*.td) in file order.
pub fn vpu_op_defs() -> Vec<VpuOpDef> {
    vec![
        vpux_op_def!("VPU", "Elu", "VPU/ops/activation.td:14 def VPU_EluOp", "dialect/VPU/IR/ops/elu.cpp", "Elu VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Gelu", "VPU/ops/activation.td:53 def VPU_GeluOp", "dialect/VPU/IR/ops/gelu.cpp", "Gelu VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "HardSigmoid", "VPU/ops/activation.td:85 def VPU_HardSigmoidOp", "dialect/VPU/IR/ops/hard_sigmoid.cpp", "HardSigmoid VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "HSigmoid", "VPU/ops/activation.td:128 def VPU_HSigmoidOp", "dialect/VPU/IR/ops.cpp", "HSigmoid VPU layer",
            &["EltwiseOp", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "HSwish", "VPU/ops/activation.td:147 def VPU_HSwishOp", "dialect/VPU/IR/ops.cpp", "HSwish VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "LeakyRelu", "VPU/ops/activation.td:179 def VPU_LeakyReluOp", "dialect/VPU/IR/ops/leaky_relu.cpp", "LeakyRelu VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "LogSoftmax", "VPU/ops/activation.td:218 def VPU_LogSoftmaxOp", "dialect/VPU/IR/ops/log_softmax.cpp", "LogSoftmax VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Mish", "VPU/ops/activation.td:256 def VPU_MishOp", "dialect/VPU/IR/ops/mish.cpp", "Mish VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "PRelu", "VPU/ops/activation.td:291 def VPU_PReluOp", "dialect/VPU/IR/ops.cpp", "PRelu VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "ReLU", "VPU/ops/activation.td:333 def VPU_ReLUOp", "dialect/VPU/IR/ops.cpp", "ReLU VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Selu", "VPU/ops/activation.td:373 def VPU_SeluOp", "dialect/VPU/IR/ops/selu.cpp", "Selu VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Sigmoid", "VPU/ops/activation.td:414 def VPU_SigmoidOp", "dialect/VPU/IR/ops/sigmoid.cpp", "Sigmoid VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "SoftMax", "VPU/ops/activation.td:453 def VPU_SoftMaxOp", "dialect/VPU/IR/ops.cpp", "SoftMax VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "SoftPlus", "VPU/ops/activation.td:525 def VPU_SoftPlusOp", "dialect/VPU/IR/ops.cpp", "SoftPlus VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "SoftSign", "VPU/ops/activation.td:564 def VPU_SoftSignOp", "dialect/VPU/IR/ops.cpp", "SoftSign VPU layer",
            &["EltwiseOp"]),
        vpux_op_def!("VPU", "Swish", "VPU/ops/activation.td:583 def VPU_SwishOp", "dialect/VPU/IR/ops/swish.cpp", "Swish VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Abs", "VPU/ops/arithmetic.td:17 def VPU_AbsOp", "dialect/VPU/IR/ops/abs.cpp", "Abs VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Acos", "VPU/ops/arithmetic.td:56 def VPU_AcosOp", "dialect/VPU/IR/ops/acos.cpp", "Acos VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Acosh", "VPU/ops/arithmetic.td:95 def VPU_AcoshOp", "dialect/VPU/IR/ops/acosh.cpp", "Acosh VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Asin", "VPU/ops/arithmetic.td:135 def VPU_AsinOp", "dialect/VPU/IR/ops/asin.cpp", "Asin VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Asinh", "VPU/ops/arithmetic.td:174 def VPU_AsinhOp", "dialect/VPU/IR/ops/asinh.cpp", "Asinh VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Atan", "VPU/ops/arithmetic.td:213 def VPU_AtanOp", "dialect/VPU/IR/ops/atan.cpp", "Atan VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "AtanDma", "VPU/ops/arithmetic.td:252 def VPU_AtanDmaOp", "dialect/VPU/IR/ops/atan_dma.cpp", "Atan VPU layer with DMA support",
            &["ReifyRankedShapedTypeOpInterface"]),
        vpux_op_def!("VPU", "Atanh", "VPU/ops/arithmetic.td:278 def VPU_AtanhOp", "dialect/VPU/IR/ops/atanh.cpp", "Atanh VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Ceiling", "VPU/ops/arithmetic.td:317 def VPU_CeilingOp", "dialect/VPU/IR/ops/ceiling.cpp", "Ceiling VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Clamp", "VPU/ops/arithmetic.td:355 def VPU_ClampOp", "dialect/VPU/IR/ops/clamp.cpp", "Clamp VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Cos", "VPU/ops/arithmetic.td:399 def VPU_CosOp", "dialect/VPU/IR/ops/cos.cpp", "Cos VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Cosh", "VPU/ops/arithmetic.td:435 def VPU_CoshOp", "dialect/VPU/IR/ops/cosh.cpp", "Cosh VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "CumSum", "VPU/ops/arithmetic.td:474 def VPU_CumSumOp", "dialect/VPU/IR/ops/cum_sum.cpp", "CumSum VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Erf", "VPU/ops/arithmetic.td:517 def VPU_ErfOp", "dialect/VPU/IR/ops/erf.cpp", "Erf VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "ErfInv", "VPU/ops/arithmetic.td:556 def VPU_ErfInvOp", "dialect/VPU/IR/ops.cpp", "ErfInv VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Exp", "VPU/ops/arithmetic.td:592 def VPU_ExpOp", "dialect/VPU/IR/ops/exp.cpp", "Exp VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Floor", "VPU/ops/arithmetic.td:628 def VPU_FloorOp", "dialect/VPU/IR/ops/floor.cpp", "Floor VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Inverse", "VPU/ops/arithmetic.td:666 def VPU_InverseOp", "dialect/VPU/IR/ops/inverse.cpp", "Inverse VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "Log", "VPU/ops/arithmetic.td:683 def VPU_LogOp", "dialect/VPU/IR/ops/log.cpp", "Log VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Negative", "VPU/ops/arithmetic.td:721 def VPU_NegativeOp", "dialect/VPU/IR/ops/negative.cpp", "Negative VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Round", "VPU/ops/arithmetic.td:758 def VPU_RoundOp", "dialect/VPU/IR/ops/round.cpp", "Round VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Sign", "VPU/ops/arithmetic.td:799 def VPU_SignOp", "dialect/VPU/IR/ops/sign.cpp", "Sign VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Sin", "VPU/ops/arithmetic.td:835 def VPU_SinOp", "dialect/VPU/IR/ops/sin.cpp", "Sin VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Sinh", "VPU/ops/arithmetic.td:872 def VPU_SinhOp", "dialect/VPU/IR/ops/sinh.cpp", "Sinh VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Sqrt", "VPU/ops/arithmetic.td:911 def VPU_SqrtOp", "dialect/VPU/IR/ops/sqrt.cpp", "Sqrt VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Tan", "VPU/ops/arithmetic.td:950 def VPU_TanOp", "dialect/VPU/IR/ops/tan.cpp", "Tan VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Tanh", "VPU/ops/arithmetic.td:989 def VPU_TanhOp", "dialect/VPU/IR/ops/tanh.cpp", "Tanh VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "BitwiseAnd", "VPU/ops/bitwise.td:15 def VPU_BitwiseAndOp", "dialect/VPU/IR/ops/bitwise_and.cpp", "BitwiseAnd VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "BitwiseOr", "VPU/ops/bitwise.td:60 def VPU_BitwiseOrOp", "dialect/VPU/IR/ops/bitwise_or.cpp", "BitwiseOr VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "BitwiseXor", "VPU/ops/bitwise.td:104 def VPU_BitwiseXorOp", "dialect/VPU/IR/ops/bitwise_xor.cpp", "BitwiseXor VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "BitwiseNot", "VPU/ops/bitwise.td:148 def VPU_BitwiseNotOp", "dialect/VPU/IR/ops/bitwise_not.cpp", "BitwiseNot VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "BitwiseRightShift", "VPU/ops/bitwise.td:185 def VPU_BitwiseRightShiftOp", "dialect/VPU/IR/ops/bitwise_right_shift.cpp", "BitwiseRightShift VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "BitwiseLeftShift", "VPU/ops/bitwise.td:227 def VPU_BitwiseLeftShiftOp", "dialect/VPU/IR/ops/bitwise_left_shift.cpp", "BitwiseLeftShift VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Equal", "VPU/ops/comparison.td:16 def VPU_EqualOp", "dialect/VPU/IR/ops/equal.cpp", "Equal VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Greater", "VPU/ops/comparison.td:60 def VPU_GreaterOp", "dialect/VPU/IR/ops/greater.cpp", "Greater VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GreaterEqual", "VPU/ops/comparison.td:103 def VPU_GreaterEqualOp", "dialect/VPU/IR/ops/greater_equal.cpp", "GreaterEqual VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Less", "VPU/ops/comparison.td:146 def VPU_LessOp", "dialect/VPU/IR/ops/less.cpp", "Less VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LessEqual", "VPU/ops/comparison.td:189 def VPU_LessEqualOp", "dialect/VPU/IR/ops/less_equal.cpp", "LessEqual VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "NotEqual", "VPU/ops/comparison.td:232 def VPU_NotEqualOp", "dialect/VPU/IR/ops/not_equal.cpp", "NotEqual VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "IsInf", "VPU/ops/comparison.td:276 def VPU_IsInfOp", "dialect/VPU/IR/ops.cpp", "IsInf VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "IsFinite", "VPU/ops/comparison.td:312 def VPU_IsFiniteOp", "dialect/VPU/IR/ops.cpp", "IsFinite VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LoopSelect", "VPU/ops/control_flow.td:18 def VPU_LoopSelectOp", "dialect/VPU/IR/ops/loop_select.cpp", "Select a slice of the input according to collected execution conditions, helping implement Loop Op.",
            &["Bool8", "SI8"]),
        vpux_op_def!("VPU", "Yield", "VPU/ops/control_flow.td:42 def VPU_YieldOp", "dialect/VPU/IR/ops.cpp", "Terminator for wrapping operation",
            &["HasParent", "Pure", "RegionBranchTerminatorOpInterface", "Terminator"]),
        vpux_op_def!("VPU", "Convolution", "VPU/ops/convolution.td:17 def VPU_ConvolutionOp", "dialect/VPU/IR/ops/convolution.cpp", "Convolution VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "DeformableConvolution", "VPU/ops/convolution.td:45 def VPU_DeformableConvolutionOp", "dialect/VPU/IR/ops/deformable_convolution.cpp", "DeformableConvolution VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "FullyConnected", "VPU/ops/convolution.td:111 def VPU_FullyConnectedOp", "dialect/VPU/IR/ops/fully_connected.cpp", "FullyConnected VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "GroupConvolution", "VPU/ops/convolution.td:129 def VPU_GroupConvolutionOp", "dialect/VPU/IR/ops/group_convolution.cpp", "GroupConvolution VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "MatMul", "VPU/ops/convolution.td:169 def VPU_MatMulOp", "dialect/VPU/IR/ops.cpp", "MatMul VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "TransposedConvolution", "VPU/ops/convolution.td:217 def VPU_TransposedConvolutionOp", "dialect/VPU/IR/ops/transposed_convolution.cpp", "TransposedConvolution VPU layer",
            &["AttrSizedOperandSegments"]),
        vpux_op_def!("VPU", "BatchToSpace", "VPU/ops/data_movement.td:20 def VPU_BatchToSpace", "dialect/VPU/IR/ops/batch_to_space.cpp", "BatchToSpace VPU layer",
            &[]),
        vpux_op_def!("VPU", "Broadcast", "VPU/ops/data_movement.td:40 def VPU_BroadcastOp", "dialect/VPU/IR/ops/broadcast.cpp", "Broadcast VPU layer",
            &["AnyInteger"]),
        vpux_op_def!("VPU", "Concat", "VPU/ops/data_movement.td:60 def VPU_ConcatOp", "dialect/VPU/IR/ops/concat.cpp", "VPU Concat layer",
            &["ClusteredOpInterface", "ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "Copy", "VPU/ops/data_movement.td:141 def VPU_CopyOp", "dialect/VPU/IR/ops/copy.cpp", "Copy VPU layer",
            &["AnyRankedTensor", "DistributedTensor", "SparseTensor"]),
        vpux_op_def!("VPU", "ConditionalCopyOp", "VPU/ops/data_movement.td:168 def VPU_ConditionalCopyOp", "dialect/VPU/IR/ops/conditional_copy.cpp", "Conditional copy VPU layer",
            &["Bool8", "SI8"]),
        vpux_op_def!("VPU", "DepthToSpace", "VPU/ops/data_movement.td:189 def VPU_DepthToSpaceOp", "dialect/VPU/IR/ops/depth_to_space.cpp", "DepthToSpace VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "StaticShapeOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "DynamicExpand", "VPU/ops/data_movement.td:238 def VPU_DynamicExpandOp", "dialect/VPU/IR/ops/dynamic_expand.cpp", "DynamicExpand operation",
            &["DynamicExpand", "Example", "In", "Input", "Output", "This"]),
        vpux_op_def!("VPU", "DynamicTile", "VPU/ops/data_movement.td:274 def VPU_DynamicTileOp", "dialect/VPU/IR/ops/dynamic_tile.cpp", "DynamicTile VPU layer",
            &["BoundsRepresentationInterface", "SWOpInterface"]),
        vpux_op_def!("VPU", "Expand", "VPU/ops/data_movement.td:308 def VPU_ExpandOp", "dialect/VPU/IR/ops/expand.cpp", "Expand tensor with uninitialized values",
            &["ReifyRankedShapedTypeOpInterface", "TilingViewLikeOpInterface"]),
        vpux_op_def!("VPU", "ExpandDilated", "VPU/ops/data_movement.td:337 def VPU_ExpandDilatedOp", "dialect/VPU/IR/ops/expand_dilated.cpp", "Expand tensor with uninitialized values according to dilations",
            &[]),
        vpux_op_def!("VPU", "ExtractImagePatches", "VPU/ops/data_movement.td:355 def VPU_ExtractImagePatchesOp", "dialect/VPU/IR/ops/extract_image_patches.cpp", "InferenceEngine ExtractImagePatches layer",
            &["AnyType"]),
        vpux_op_def!("VPU", "Gather", "VPU/ops/data_movement.td:375 def VPU_GatherOp", "dialect/VPU/IR/ops/gather.cpp", "Gather VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GatherDMA", "VPU/ops/data_movement.td:421 def VPU_GatherDMAOp", "dialect/VPU/IR/ops/gather_dma.cpp", "GatherDMA VPU layer which will be lowered to DMA, used for GatherOps which can be lowered to DMA",
            &["ClusteredOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GatherND", "VPU/ops/data_movement.td:457 def VPU_GatherNDOp", "dialect/VPU/IR/ops.cpp", "GatherND VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GatherElements", "VPU/ops/data_movement.td:507 def VPU_GatherElementsOp", "dialect/VPU/IR/ops/gather_elements.cpp", "GatherElements VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GatherTree", "VPU/ops/data_movement.td:545 def VPU_GatherTreeOp", "dialect/VPU/IR/ops/gather_tree.cpp", "GatherTree VPU layer",
            &[]),
        vpux_op_def!("VPU", "MemPermute", "VPU/ops/data_movement.td:564 def VPU_MemPermuteOp", "dialect/VPU/IR/ops/mem_permute.cpp", "MemPermute VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Pad", "VPU/ops/data_movement.td:609 def VPU_PadOp", "dialect/VPU/IR/ops/pad.cpp", "Pad VPU layer",
            &["AttrSizedOperandSegments", "BoundsRepresentationInterface", "ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "PerAxisTile", "VPU/ops/data_movement.td:695 def VPU_PerAxisTileOp", "dialect/VPU/IR/ops/per_axis_tile.cpp", "Per axis Tile VPU layer",
            &[]),
        vpux_op_def!("VPU", "Reverse", "VPU/ops/data_movement.td:714 def VPU_ReverseOp", "dialect/VPU/IR/ops/reverse.cpp", "Reverse VPU operation",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReverseSequence", "VPU/ops/data_movement.td:755 def VPU_ReverseSequenceOp", "dialect/VPU/IR/ops/reverse_sequence.cpp", "Reverse variable length sequence  VPU operation",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Roll", "VPU/ops/data_movement.td:798 def VPU_RollOp", "dialect/VPU/IR/ops/roll.cpp", "Roll VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ScatterElementsUpdate", "VPU/ops/data_movement.td:838 def VPU_ScatterElementsUpdateOp", "dialect/VPU/IR/ops/scatter_elements_update.cpp", "ScatterElementsUpdate VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ScatterNDUpdate", "VPU/ops/data_movement.td:883 def VPU_ScatterNDUpdateOp", "dialect/VPU/IR/ops/scatter_nd_update.cpp", "ScatterNDUpdate VPU layer",
            &["AnyInteger"]),
        vpux_op_def!("VPU", "ScatterUpdate", "VPU/ops/data_movement.td:901 def VPU_ScatterUpdateOp", "dialect/VPU/IR/ops/scatter_update.cpp", "ScatterUpdate VPU layer",
            &["AnyInteger"]),
        vpux_op_def!("VPU", "ScatterUpdateSwDma", "VPU/ops/data_movement.td:921 def VPU_ScatterUpdateSwDmaOp", "dialect/VPU/IR/ops/scatter_update_sw_dma.cpp", "ScatterUpdate VPU layer using a DMA-from-Shave",
            &[]),
        vpux_op_def!("VPU", "Slice", "VPU/ops/data_movement.td:956 def VPU_SliceOp", "dialect/VPU/IR/ops/slice.cpp", "Extract single slice from ranked tensor or distributed tensor",
            &["DistributedCastOpInterface", "ReifyRankedShapedTypeOpInterface", "TilingViewLikeOpInterface", "ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "SpaceToDepthOp", "VPU/ops/data_movement.td:1005 def VPU_SpaceToDepthOp", "dialect/VPU/IR/ops/space_to_depth.cpp", "SpaceToDepthOp VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "SpaceToBatch", "VPU/ops/data_movement.td:1029 def VPU_SpaceToBatch", "dialect/VPU/IR/ops/space_to_batch.cpp", "SpaceToBatch VPU layer",
            &[]),
        vpux_op_def!("VPU", "Split", "VPU/ops/data_movement.td:1049 def VPU_SplitOp", "dialect/VPU/IR/ops/split.cpp", "Split VPU layer",
            &["ViewLikeOpInterface"]),
        // LFM ROUND-14 (the StridedSlice pairing, piece 3): the def was
        // already registered — RewriteStridedSlice
        // (convert_layers_to_VPU.td:1493-1507) now feeds it; the bufferize
        // pattern (bufferize_vpu_ops_interface.cpp:192-212, piece 4)
        // owns the product
        vpux_op_def!("VPU", "StridedSlice", "VPU/ops/data_movement.td:1076 def VPU_StridedSliceOp", "dialect/VPU/IR/ops/strided_slice.cpp", "StridedSlice VPU layer",
            &["AttrSizedOperandSegments", "BoundsRepresentationInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Tile", "VPU/ops/data_movement.td:1116 def VPU_TileOp", "dialect/VPU/IR/ops/tile.cpp", "Tile VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Upsampling", "VPU/ops/data_movement.td:1138 def VPU_UpsamplingOp", "dialect/VPU/IR/ops/upsampling.cpp", "Upsampling VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "PadDma", "VPU/ops/data_movement.td:1163 def VPU_PadDmaOp", "dialect/VPU/IR/ops/pad_dma.cpp", "Pad VPU layer with dynamic input shape using DMA from SHAVE",
            &[]),
        vpux_op_def!("VPU", "Convert", "VPU/ops/data_type.td:20 def VPU_ConvertOp", "dialect/VPU/IR/ops/convert.cpp", "Convert VPU layer",
            &["CastOpInterface", "ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "StaticShapeOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Dequantize", "VPU/ops/data_type.td:68 def VPU_DequantizeOp", "dialect/VPU/IR/ops/dequantize.cpp", "Dequantize VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "DynamicQuantize", "VPU/ops/data_type.td:107 def VPU_DynamicQuantizeOp", "dialect/VPU/IR/ops/dynamic_quantize.cpp", "Dynamic-Quantize VPU layer",
            &["AttrSizedOperandSegments", "ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Sparsify", "VPU/ops/data_type.td:153 def VPU_SparsifyOp", "dialect/VPU/IR/ops/sparsify.cpp", "Sparsify VPU layer",
            &["EltwiseOp", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Desparsify", "VPU/ops/data_type.td:172 def VPU_DesparsifyOp", "dialect/VPU/IR/ops/desparsify.cpp", "Desparsify VPU layer",
            &["EltwiseOp", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Quantize", "VPU/ops/data_type.td:191 def VPU_QuantizeOp", "dialect/VPU/IR/ops/quantize.cpp", "Quantize VPU layer",
            &["EltwiseOp", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "DynamicDequantize", "VPU/ops/data_type.td:214 def VPU_DynamicDequantizeOp", "dialect/VPU/IR/ops/dynamic_dequantize.cpp", "InferenceEngine Dynamic Dequantize layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "FakeConvert", "VPU/ops/data_type.td:263 def VPU_FakeConvertOp", "dialect/VPU/IR/ops/fake_convert.cpp", "FakeConvert VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "FakeQuantize", "VPU/ops/data_type.td:285 def VPU_FakeQuantizeOp", "dialect/VPU/IR/ops/fake_quantize.cpp", "FakeQuantize VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "QuantizeCast", "VPU/ops/data_type.td:373 def VPU_QuantizeCastOp", "dialect/VPU/IR/ops/quantize_cast.cpp", "Quantize Cast VPU layer",
            &["DistributedCastOpInterface", "ReifyRankedShapedTypeOpInterface", "TilingViewLikeOpInterface", "ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "DPU.Workload", "VPU/ops/dpu.td:20 def VPU_DPUWorkloadOp", "dialect/VPU/IR/ops.cpp", "Workload for a single DPU tile",
            &["AttrSizedOperandSegments", "ParentOneOf"]),
        vpux_op_def!("VPU", "NCE.Convolution", "VPU/ops/dpu.td:137 def VPU_NCEConvolutionOp", "dialect/VPU/IR/ops/nce_convolution.cpp", "NCE version of Convolution layer",
            &["AttrSizedOperandSegments", "AttrSizedResultSegments", "ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "ReifyRankedShapedTypeOpInterface", "ShapeInfoOpInterface", "SingleBlock", "SparseOpInterface", "StaticShapeOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NCE.MatMul", "VPU/ops/dpu.td:266 def VPU_NCEMatMulOp", "dialect/VPU/IR/ops.cpp", "NCE version of MatMul executed on DPU",
            &["AttrSizedOperandSegments", "AttrSizedResultSegments", "ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "SingleBlock", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NCE.DepthConvolution", "VPU/ops/dpu.td:430 def VPU_NCEDepthConvolutionOp", "dialect/VPU/IR/ops/nce_depth_convolution.cpp", "NCE version of Depthwise Convolution layer",
            &["AttrSizedOperandSegments", "AttrSizedResultSegments", "ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "ReifyRankedShapedTypeOpInterface", "ShapeInfoOpInterface", "SingleBlock", "SparseOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NCE.CompressConvolution", "VPU/ops/dpu.td:537 def VPU_NCECompressConvolutionOp", "dialect/VPU/IR/ops/nce_compress_convolution.cpp", "NCE version of Compressed Convolution layer",
            &["ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "ReifyRankedShapedTypeOpInterface", "ShapeInfoOpInterface", "SingleBlock", "SparseOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NCE.MaxPool", "VPU/ops/dpu.td:623 def VPU_NCEMaxPoolOp", "dialect/VPU/IR/ops/nce_max_pool.cpp", "NCE version of MaxPool layer",
            &["AttrSizedOperandSegments", "AttrSizedResultSegments", "ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "ReifyRankedShapedTypeOpInterface", "ShapeInfoOpInterface", "SingleBlock", "SparseOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NCE.AveragePool", "VPU/ops/dpu.td:733 def VPU_NCEAveragePoolOp", "dialect/VPU/IR/ops/nce_average_pool.cpp", "NCE version of AveragePool layer",
            &["AttrSizedOperandSegments", "ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "ReifyRankedShapedTypeOpInterface", "ShapeInfoOpInterface", "SingleBlock", "SparseOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NCE.Eltwise", "VPU/ops/dpu.td:812 def VPU_NCEEltwiseOp", "dialect/VPU/IR/ops/nce_eltwise.cpp", "NCE version of Eltwise layer",
            &["AttrSizedOperandSegments", "AttrSizedResultSegments", "ClusteredOpInterface", "EltwiseOp", "NoRegionArguments", "NoTerminator", "ReifyRankedShapedTypeOpInterface", "ShapeInfoOpInterface", "SingleBlock", "SparseOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NCE.Reduce", "VPU/ops/dpu.td:909 def VPU_NCEReduceOp", "dialect/VPU/IR/ops/nce_reduce.cpp", "NCE version of Reduce layer",
            &["ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "ReifyRankedShapedTypeOpInterface", "ShapeInfoOpInterface", "SingleBlock", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NCE.Permute", "VPU/ops/dpu.td:976 def VPU_NCEPermuteOp", "dialect/VPU/IR/ops/nce_permute.cpp", "More abstract version of combined NCE Permute and Quantization layers",
            &["ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "ReifyRankedShapedTypeOpInterface", "ShapeInfoOpInterface", "SingleBlock", "SparseOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "NCE.Interpolate", "VPU/ops/dpu.td:1044 def VPU_NCEInterpolateOp", "dialect/VPU/IR/ops/nce_interpolate.cpp", "NCE version of Interpolate layer",
            &["AttrSizedOperandSegments", "ClusteredOpInterface", "NoRegionArguments", "NoTerminator", "ShapeInfoOpInterface", "SingleBlock", "SparseOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "StorageElementTable", "VPU/ops/dpu.td:1126 def VPU_StorageElementTableOp", "dialect/VPU/IR/ops/storage_element_table.cpp", "Declares a Storage Element Pointers table",
            &["InferTypeOpInterface", "Pure"]),
        vpux_op_def!("VPU", "PopulateWeightTable", "VPU/ops/dpu.td:1202 def VPU_PopulateWeightTableOp", "dialect/VPU/IR/ops/populate_weight_table.cpp", "Populate weight table VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ZeroPointTable", "VPU/ops/dpu.td:1243 def VPU_ZeroPointTableOp", "dialect/VPU/IR/ops/zero_point_table.cpp", "Operation which helps to create zero-point table.",
            &["Pure"]),
        vpux_op_def!("VPU", "DataPointerTable", "VPU/ops/dpu.td:1283 def VPU_DataPointerTableOp", "dialect/VPU/IR/ops/data_pointer_table.cpp", "Operation which helps to create data-pointer table.",
            &["Pure"]),
        vpux_op_def!("VPU", "Add", "VPU/ops/eltwise.td:14 def VPU_AddOp", "dialect/VPU/IR/ops/add.cpp", "Add VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Divide", "VPU/ops/eltwise.td:63 def VPU_DivideOp", "dialect/VPU/IR/ops/divide.cpp", "Divide VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "FloorMod", "VPU/ops/eltwise.td:106 def VPU_FloorModOp", "dialect/VPU/IR/ops/floor_mod.cpp", "FloorMod VPU layer",
            &["EltwiseOp", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Minimum", "VPU/ops/eltwise.td:129 def VPU_MinimumOp", "dialect/VPU/IR/ops/minimum.cpp", "InferenceEngine Minimum layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Maximum", "VPU/ops/eltwise.td:171 def VPU_MaximumOp", "dialect/VPU/IR/ops/maximum.cpp", "Maximum VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Mod", "VPU/ops/eltwise.td:212 def VPU_ModOp", "dialect/VPU/IR/ops/mod.cpp", "Mod VPU layer",
            &["EltwiseOp", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Multiply", "VPU/ops/eltwise.td:235 def VPU_MultiplyOp", "dialect/VPU/IR/ops/multiply.cpp", "Multiply VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "Power", "VPU/ops/eltwise.td:283 def VPU_PowerOp", "dialect/VPU/IR/ops/power.cpp", "Power VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ScaleShift", "VPU/ops/eltwise.td:326 def VPU_ScaleShiftOp", "dialect/VPU/IR/ops/scale_shift.cpp", "ScaleShift VPU layer",
            &["AttrSizedOperandSegments", "EltwiseOp", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "SquaredDiff", "VPU/ops/eltwise.td:349 def VPU_SquaredDifferenceOp", "dialect/VPU/IR/ops.cpp", "SquaredDiff VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Subtract", "VPU/ops/eltwise.td:392 def VPU_SubtractOp", "dialect/VPU/IR/ops/subtract.cpp", "Subtract VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "DeformablePSROIPooling", "VPU/ops/image.td:17 def VPU_DeformablePSROIPoolingOp", "dialect/VPU/IR/ops.cpp", "DeformablePSROIPooling VPU layer",
            &["AnyFloat"]),
        vpux_op_def!("VPU", "ExperimentalDetectronROIFeatureExtractor", "VPU/ops/image.td:44 def VPU_ExperimentalDetectronROIFeatureExtractorOp", "dialect/VPU/IR/ops/experimental_detectron_roi_feature_extractor.cpp", "ExperimentalDetectronROIFeatureExtractor VPU layer",
            &["AuxiliaryBufferOpInterface"]),
        vpux_op_def!("VPU", "GridSample", "VPU/ops/image.td:78 def VPU_GridSampleOp", "dialect/VPU/IR/ops/grid_sample.cpp", "GridSample VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Interpolate", "VPU/ops/image.td:124 def VPU_InterpolateOp", "dialect/VPU/IR/ops/interpolate.cpp", "Interpolate VPU layer",
            &["AttrSizedOperandSegments", "ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "InterpolateDMA", "VPU/ops/image.td:213 def VPU_InterpolateDMAOp", "dialect/VPU/IR/ops/interpolate_dma.cpp", "Interpolate with scale as runtime parameter VPU layer",
            &["BoundsRepresentationInterface", "ReifyRankedShapedTypeOpInterface"]),
        vpux_op_def!("VPU", "PSROIPooling", "VPU/ops/image.td:253 def VPU_PSROIPoolingOp", "dialect/VPU/IR/ops.cpp", "PSROIPooling VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "ROIAlign", "VPU/ops/image.td:277 def VPU_ROIAlignOp", "dialect/VPU/IR/ops.cpp", "ROIAlign VPU layer",
            &["ResultsAreFloatLike"]),
        vpux_op_def!("VPU", "ROIPooling", "VPU/ops/image.td:305 def VPU_ROIPoolingOp", "dialect/VPU/IR/ops.cpp", "ROIPooling VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "YuvToRgb", "VPU/ops/image.td:326 def VPU_YuvToRgbOp", "dialect/VPU/IR/ops/yuv_to_rgb.cpp", "InferenceEngine NV12/I420 to RGB/BGR layer",
            &["AttrSizedOperandSegments", "ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GenericSwLayer", "VPU/ops/internal.td:22 def VPU_GenericSwLayerOp", "dialect/VPU/IR/ops/generic_sw_layer.cpp", "VPU Op that describes a generic SW Layer",
            &["ArgAndResultAttrsOpInterface", "AttrSizedOperandSegments", "AuxiliaryBufferOpInterface", "CallOpInterface", "ClusteredOpInterface", "InferTypeOpInterface", "LayerOpInterface", "Pure", "SWOpInterface", "SymbolUserOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "UnrolledType", "VPU/ops/internal.td:151 def VPU_UnrolledTypeOp", "dialect/VPU/IR/ops/unrolled_type.cpp", "This layer mediate between unrolled distributed tensor type and usual type",
            &["ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "Empty", "VPU/ops/internal.td:178 def VPU_EmptyOp", "dialect/VPU/IR/ops/empty.cpp", "Empty tensor operation",
            &["Pure"]),
        vpux_op_def!("VPU", "VerticalFusion", "VPU/ops/internal.td:206 def VPU_VerticalFusionOp", "dialect/VPU/IR/ops/vertical_fusion.cpp", "Operation that encapsulates details of VF subgraph",
            &["IsolatedFromAbove", "Pure", "RegionBranchOpInterface", "SingleBlockImplicitTerminator"]),
        vpux_op_def!("VPU", "DistributedCast", "VPU/ops/internal.td:257 def VPU_DistributedCastOp", "dialect/VPU/IR/ops/distributed_cast.cpp", "Operation that casts one DistributedTensor type to another.",
            &["ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "GroupSparseTensor", "VPU/ops/internal.td:295 def VPU_GroupSparseTensorOp", "dialect/VPU/IR/ops/group_sparse_tensor.cpp", "Groups sparse data and metadata into a single value",
            &["AttrSizedOperandSegments", "GroupedViewLikeOpInterface", "InferTypeOpInterface", "Pure", "TilingViewLikeOpInterface"]),
        vpux_op_def!("VPU", "UngroupSparseTensor", "VPU/ops/internal.td:357 def VPU_UngroupSparseTensorOp", "dialect/VPU/IR/ops/ungroup_sparse_tensor.cpp", "Ungroups sparse data and metadata into multiple values",
            &["AttrSizedResultSegments", "InferTypeOpInterface", "MultiViewOpInterface", "Pure"]),
        vpux_op_def!("VPU", "And", "VPU/ops/logical.td:14 def VPU_AndOp", "dialect/VPU/IR/ops/and.cpp", "And VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LogicalNot", "VPU/ops/logical.td:59 def VPU_LogicalNotOp", "dialect/VPU/IR/ops/logical_not.cpp", "Logical Not VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LogicalOr", "VPU/ops/logical.td:96 def VPU_LogicalOrOp", "dialect/VPU/IR/ops/logical_or.cpp", "LogicalOr VPU layer",
            &["ClusteredOpInterface", "Commutative", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LogicalXor", "VPU/ops/logical.td:141 def VPU_LogicalXorOp", "dialect/VPU/IR/ops/logical_xor.cpp", "LogicalXor VPU layer",
            &["Commutative", "EltwiseOp", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GRN", "VPU/ops/normalization.td:16 def VPU_GRNOp", "dialect/VPU/IR/ops/grn.cpp", "GRN VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "GroupNormalization", "VPU/ops/normalization.td:34 def VPU_GroupNormalizationOp", "dialect/VPU/IR/ops/group_normalization.cpp", "GroupNormalization VPU layer",
            &["InferTypeOpInterface"]),
        vpux_op_def!("VPU", "LRN", "VPU/ops/normalization.td:58 def VPU_LRNOp", "dialect/VPU/IR/ops/lrn.cpp", "LRN VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LRN_IE", "VPU/ops/normalization.td:93 def VPU_LRN_IEOp", "dialect/VPU/IR/ops/lrn_ie.cpp", "LRN_IE VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "MVN", "VPU/ops/normalization.td:115 def VPU_MVNOp", "dialect/VPU/IR/ops/mvn.cpp", "MVN1 VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "MVN1SumOp", "VPU/ops/normalization.td:179 def VPU_MVN1SumOp", "dialect/VPU/IR/ops/mvn1_sum.cpp", "MVN1SumOp VPU layer (step 1/3 in MVN1 decomposition)",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "MVN1MeanVar", "VPU/ops/normalization.td:239 def VPU_MVN1MeanVarOp", "dialect/VPU/IR/ops/mvn1_mean_var.cpp", "MVN1MeanVar VPU layer (step 2/3 in MVN1 decomposition)",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "MVN1Normalize", "VPU/ops/normalization.td:307 def VPU_MVN1NormalizeOp", "dialect/VPU/IR/ops/mvn1_normalize.cpp", "MVN1Normalize VPU layer (step 3/3 in MVN1 decomposition)",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "MVN6", "VPU/ops/normalization.td:385 def VPU_MVN6Op", "dialect/VPU/IR/ops/mvn6.cpp", "MVN6 VPU layer",
            &["AttrSizedOperandSegments", "ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "NormalizeL2", "VPU/ops/normalization.td:442 def VPU_NormalizeL2Op", "dialect/VPU/IR/ops/normalize_l2.cpp", "NormalizeL2 VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NormalizeIE", "VPU/ops/normalization.td:478 def VPU_NormalizeIEOp", "dialect/VPU/IR/ops/normalize_ie.cpp", "NormalizeIE VPU layer",
            &[]),
        vpux_op_def!("VPU", "RMS", "VPU/ops/normalization.td:499 def VPU_RMSOp", "dialect/VPU/IR/ops/rms.cpp", "RMS VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "GatedDeltaNet", "VPU/ops/normalization.td:544 def VPU_GatedDeltaNetOp", "dialect/VPU/IR/ops/gated_delta_net.cpp", "GatedDeltaNet VPU layer",
            &["AuxiliaryBufferOpInterface", "ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "AdaptiveAvgPool", "VPU/ops/pooling.td:15 def VPU_AdaptiveAvgPoolOp", "dialect/VPU/IR/ops/adaptive_avg_pool.cpp", "AdaptiveAvgPool VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "AdaptiveMaxPool", "VPU/ops/pooling.td:32 def VPU_AdaptiveMaxPoolOp", "dialect/VPU/IR/ops/adaptive_max_pool.cpp", "AdaptiveMaxPool VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "AvgPool", "VPU/ops/pooling.td:51 def VPU_AvgPoolOp", "dialect/VPU/IR/ops.cpp", "AvgPool VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "AvgPool16", "VPU/ops/pooling.td:76 def VPU_AvgPool16Op", "dialect/VPU/IR/ops.cpp", "AvgPool16 VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "MaxPool", "VPU/ops/pooling.td:103 def VPU_MaxPoolOp", "dialect/VPU/IR/ops.cpp", "MaxPool VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "MaxPool8", "VPU/ops/pooling.td:130 def VPU_MaxPool8Op", "dialect/VPU/IR/ops.cpp", "MaxPool8 VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "CTCGreedyDecoder", "VPU/ops/recurrent.td:17 def VPU_CTCGreedyDecoderOp", "dialect/VPU/IR/ops/ctc_greedy_decoder.cpp", "CTCGreedyDecoder VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "CTCGreedyDecoderSeqLen", "VPU/ops/recurrent.td:36 def VPU_CTCGreedyDecoderSeqLenOp", "dialect/VPU/IR/ops/ctc_greedy_decoder_seq_len.cpp", "CTCGreedyDecoderSeqLen VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "GRUGates", "VPU/ops/recurrent.td:57 def VPU_GRUGatesOp", "dialect/VPU/IR/ops/gru_gates.cpp", "Computes GRU activation functions",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GRUSequence", "VPU/ops/recurrent.td:116 def VPU_GRUSequenceOp", "dialect/VPU/IR/ops/gru_sequence.cpp", "GRUSequence VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GRUSequenceFirstPart", "VPU/ops/recurrent.td:152 def VPU_GRUSequenceFirstPartOp", "dialect/VPU/IR/ops/gru_sequence_first_part.cpp", "GRUSequenceFirstPart VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "GRUSequenceLastPart", "VPU/ops/recurrent.td:173 def VPU_GRUSequenceLastPartOp", "dialect/VPU/IR/ops/gru_sequence_last_part.cpp", "GRUSequenceLastPart VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LSTMCell", "VPU/ops/recurrent.td:208 def VPU_LSTMCellOp", "dialect/VPU/IR/ops/lstm_cell.cpp", "LSTMCell VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "LSTMGates", "VPU/ops/recurrent.td:238 def VPU_LSTMGatesOp", "dialect/VPU/IR/ops/lstm_gates.cpp", "Computes LSTM activation functions",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LSTMSequence", "VPU/ops/recurrent.td:294 def VPU_LSTMSequenceOp", "dialect/VPU/IR/ops/lstm_sequence.cpp", "LSTMSequence VPU layer",
            &["AttrSizedOperandSegments", "ClusteredOpInterface", "SWOpInterface"]),
        vpux_op_def!("VPU", "ReduceL1", "VPU/ops/reduce.td:15 def VPU_ReduceL1Op", "dialect/VPU/IR/ops/reduce_l1.cpp", "ReduceL1 VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceL2", "VPU/ops/reduce.td:58 def VPU_ReduceL2Op", "dialect/VPU/IR/ops/reduce_l2.cpp", "ReduceL2 VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceLogicalAnd", "VPU/ops/reduce.td:101 def VPU_ReduceLogicalAndOp", "dialect/VPU/IR/ops/reduce_logical_and.cpp", "ReduceLogicalAnd VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceLogicalOr", "VPU/ops/reduce.td:144 def VPU_ReduceLogicalOrOp", "dialect/VPU/IR/ops/reduce_logical_or.cpp", "ReduceLogicalOr VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceMax", "VPU/ops/reduce.td:187 def VPU_ReduceMaxOp", "dialect/VPU/IR/ops/reduce_max.cpp", "ReduceMax VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceMean", "VPU/ops/reduce.td:230 def VPU_ReduceMeanOp", "dialect/VPU/IR/ops/reduce_mean.cpp", "ReduceMean VPU Layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceMeanDMA", "VPU/ops/reduce.td:273 def VPU_ReduceMeanDMAOp", "dialect/VPU/IR/ops/reduce_mean_dma.cpp", "Spatial FP16 Mean using SHAVE-managed DMA",
            &["ReifyRankedShapedTypeOpInterface"]),
        vpux_op_def!("VPU", "ReduceMin", "VPU/ops/reduce.td:306 def VPU_ReduceMinOp", "dialect/VPU/IR/ops/reduce_min.cpp", "ReduceMin VPU layer",
            &["ReifyRankedShapedTypeOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceProd", "VPU/ops/reduce.td:331 def VPU_ReduceProdOp", "dialect/VPU/IR/ops/reduce_prod.cpp", "ReduceProd VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceSum", "VPU/ops/reduce.td:374 def VPU_ReduceSumOp", "dialect/VPU/IR/ops/reduce_sum.cpp", "ReduceSum VPU layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "ReduceSquare", "VPU/ops/reduce.td:416 def VPU_ReduceSquareOp", "dialect/VPU/IR/ops/reduce_square.cpp", "ReduceSquare VPU Layer",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "AffineReshape", "VPU/ops/shape_manipulation.td:15 def VPU_AffineReshapeOp", "dialect/VPU/IR/ops/affine_reshape.cpp", "AffineReshape VPU layer",
            &["DistributedCastOpInterface", "TilingViewLikeOpInterface", "ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "DynamicReshape", "VPU/ops/shape_manipulation.td:50 def VPU_DynamicReshapeOp", "dialect/VPU/IR/ops/dynamic_reshape.cpp", "DynamicReshape VPU layer",
            &["BoundsRepresentationInterface", "SWOpInterface"]),
        vpux_op_def!("VPU", "Reshape", "VPU/ops/shape_manipulation.td:83 def VPU_ReshapeOp", "dialect/VPU/IR/ops/reshape.cpp", "Reshape VPU layer",
            &["ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "Squeeze", "VPU/ops/shape_manipulation.td:109 def VPU_SqueezeOp", "dialect/VPU/IR/ops/squeeze.cpp", "Squeeze VPU layer",
            &["ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "Unsqueeze", "VPU/ops/shape_manipulation.td:134 def VPU_UnsqueezeOp", "dialect/VPU/IR/ops/unsqueeze.cpp", "Unsqueeze VPU layer",
            &["ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "ShapeCast", "VPU/ops/shape_manipulation.td:160 def VPU_ShapeCastOp", "dialect/VPU/IR/ops/shape_cast.cpp", "ShapeCast VPU layer",
            &["DistributedCastOpInterface", "TilingViewLikeOpInterface", "ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "ShapeOf", "VPU/ops/shape_manipulation.td:200 def VPU_ShapeOfOp", "dialect/VPU/IR/ops/shape_of.cpp", "ShapeOf VPU layer",
            &["SWOpInterface"]),
        vpux_op_def!("VPU", "Bucketize", "VPU/ops/specialized.td:17 def VPU_BucketizeOp", "dialect/VPU/IR/ops/bucketize.cpp", "Bucketize VPU layer",
            &["AnyFloat", "AnyInteger"]),
        vpux_op_def!("VPU", "DetectionOutput", "VPU/ops/specialized.td:39 def VPU_DetectionOutputOp", "dialect/VPU/IR/ops/detection_output.cpp", "DetectionOutput VPU layer",
            &["AttrSizedOperandSegments"]),
        vpux_op_def!("VPU", "DetectionOutputNormalize", "VPU/ops/specialized.td:64 def VPU_DetectionOutputNormalizeOp", "dialect/VPU/IR/ops/detection_output_normalize.cpp", "DetectionOutputNormalize VPU layer",
            &["AnyFloat"]),
        vpux_op_def!("VPU", "DetectionOutputDecodeBoxes", "VPU/ops/specialized.td:85 def VPU_DetectionOutputDecodeBoxesOp", "dialect/VPU/IR/ops/detection_output_decode_boxes.cpp", "DetectionOutputDecodeBoxes VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "DetectionOutputSort", "VPU/ops/specialized.td:108 def VPU_DetectionOutputSortOp", "dialect/VPU/IR/ops/detection_output_sort.cpp", "DetectionOutputSort VPU layer",
            &["AuxiliaryBufferOpInterface", "ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "DetectionOutputNmsCaffe", "VPU/ops/specialized.td:158 def VPU_DetectionOutputNmsCaffeOp", "dialect/VPU/IR/ops/detection_output_nms_caffe.cpp", "DetectionOutputNmsCaffe VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "DetectionOutputCollectResults", "VPU/ops/specialized.td:190 def VPU_DetectionOutputCollectResultsOp", "dialect/VPU/IR/ops/detection_output_collect_results.cpp", "DetectionOutputCollectResults VPU layer",
            &["AnyFloat"]),
        vpux_op_def!("VPU", "DFT", "VPU/ops/specialized.td:211 def VPU_DFTOp", "dialect/VPU/IR/ops/dft.cpp", "InferenceEngine DFT layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "RDFT", "VPU/ops/specialized.td:233 def VPU_RDFTOp", "dialect/VPU/IR/ops/rdft.cpp", "InferenceEngine RDFT layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "IDFT", "VPU/ops/specialized.td:253 def VPU_IDFTOp", "dialect/VPU/IR/ops/idft.cpp", "InferenceEngine IDFT layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "IRDFT", "VPU/ops/specialized.td:276 def VPU_IRDFTOp", "dialect/VPU/IR/ops/irdft.cpp", "InferenceEngine IRDFT layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "RDFTUncut", "VPU/ops/specialized.td:296 def VPU_RDFTUncutOp", "dialect/VPU/IR/ops/rdft_uncut.cpp", "RDFTUncut VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "IRDFTLastAxis", "VPU/ops/specialized.td:323 def VPU_IRDFTLastAxisOp", "dialect/VPU/IR/ops.cpp", "IRDFTLastAxis VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "DynamicDataMask", "VPU/ops/specialized.td:352 def VPU_DynamicDataMaskOp", "dialect/VPU/IR/ops/dynamic_data_mask.cpp", "Create mask to clear garbage from pad area, added by processing dynamic tensors by upper bounds",
            &["SI32", "SI64"]),
        vpux_op_def!("VPU", "EmbeddingBagOffsetsSum", "VPU/ops/specialized.td:369 def VPU_EmbeddingBagOffsetsSumOp", "dialect/VPU/IR/ops/embedding_bag_offsets_sum.cpp", "InferenceEngine EmbeddingBagOffsetsSum layer",
            &["AttrSizedOperandSegments"]),
        vpux_op_def!("VPU", "EmbeddingSegmentsSum", "VPU/ops/specialized.td:396 def VPU_EmbeddingSegmentsSumOp", "dialect/VPU/IR/ops/embedding_segments_sum.cpp", "EmbeddingSegmentsSum VPU layer",
            &["AttrSizedOperandSegments"]),
        vpux_op_def!("VPU", "EmbeddingBagPackedSum", "VPU/ops/specialized.td:424 def VPU_EmbeddingBagPackedSumOp", "dialect/VPU/IR/ops/embedding_bag_packed_sum.cpp", "EmbeddingBagPackedSum VPU layer",
            &["F16", "F32"]),
        vpux_op_def!("VPU", "Eye", "VPU/ops/specialized.td:442 def VPU_EyeOp", "dialect/VPU/IR/ops/eye.cpp", "Eye VPU layer",
            &["SI32", "SI64"]),
        vpux_op_def!("VPU", "SDPA", "VPU/ops/specialized.td:464 def VPU_SDPAOp", "dialect/VPU/IR/ops/sdpa.cpp", "SDPA VPU layer",
            &["AttrSizedOperandSegments", "AuxiliaryBufferOpInterface", "ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Attention", "VPU/ops/specialized.td:513 def VPU_AttentionOp", "dialect/VPU/IR/ops/attention.cpp", "Attention VPU layer",
            &["AttrSizedOperandSegments", "AuxiliaryBufferOpInterface", "ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "AttentionDMA", "VPU/ops/specialized.td:568 def VPU_AttentionDMAOp", "dialect/VPU/IR/ops/attention_dma.cpp", "Attention VPU layer with DMA support",
            &["AttrSizedOperandSegments", "ReifyRankedShapedTypeOpInterface", "SameVariadicResultSize"]),
        vpux_op_def!("VPU", "RoPE", "VPU/ops/specialized.td:643 def VPU_RoPEOp", "dialect/VPU/IR/ops.cpp", "RoPE VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
        vpux_op_def!("VPU", "NonMaxSuppression", "VPU/ops/specialized.td:689 def VPU_NonMaxSuppressionOp", "dialect/VPU/IR/ops/non_max_suppression.cpp", "NonMaxSuppression VPU layer",
            &["AuxiliaryBufferOpInterface", "BoundsRepresentationInterface"]),
        vpux_op_def!("VPU", "NonZero", "VPU/ops/specialized.td:749 def VPU_NonZeroOp", "dialect/VPU/IR/ops/non_zero.cpp", "NonZero VPU layer",
            &["BoundsRepresentationInterface"]),
        vpux_op_def!("VPU", "OneHot", "VPU/ops/specialized.td:772 def VPU_OneHotOp", "dialect/VPU/IR/ops.cpp", "InferenceEngine OneHot layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Proposal", "VPU/ops/specialized.td:821 def VPU_ProposalOp", "dialect/VPU/IR/ops/proposal.cpp", "Proposal VPU layer",
            &["AuxiliaryBufferOpInterface"]),
        vpux_op_def!("VPU", "RandomUniform", "VPU/ops/specialized.td:863 def VPU_RandomUniformOp", "dialect/VPU/IR/ops/random_uniform.cpp", "RandomUniform VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Range", "VPU/ops/specialized.td:913 def VPU_RangeOp", "dialect/VPU/IR/ops/range.cpp", "Range VPU layer",
            &["BoundsRepresentationInterface"]),
        vpux_op_def!("VPU", "RegionYolo", "VPU/ops/specialized.td:941 def VPU_RegionYoloOp", "dialect/VPU/IR/ops/region_yolo.cpp", "RegionYolo VPU layer",
            &["AnyFloat"]),
        vpux_op_def!("VPU", "ReorgYolo", "VPU/ops/specialized.td:966 def VPU_ReorgYoloOp", "dialect/VPU/IR/ops/reorg_yolo.cpp", "ReorgYolo VPU layer",
            &["AnyFloat", "AnyInteger"]),
        vpux_op_def!("VPU", "Select", "VPU/ops/specialized.td:985 def VPU_SelectOp", "dialect/VPU/IR/ops/select.cpp", "Select VPU layer",
            &["ClusteredOpInterface", "EltwiseOp", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "Stub", "VPU/ops/specialized.td:1032 def VPU_StubOp", "dialect/VPU/IR/ops.cpp", "Substitute operation for stubbing.",
            &["Pure"]),
        vpux_op_def!("VPU", "TopK", "VPU/ops/specialized.td:1055 def VPU_TopKOp", "dialect/VPU/IR/ops.cpp", "TopK VPU layer",
            &["AuxiliaryBufferOpInterface", "ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "TopKDma", "VPU/ops/specialized.td:1115 def VPU_TopKDmaOp", "dialect/VPU/IR/ops.cpp", "TopK VPU layer with DMA support",
            &["AnyRankedTensor", "DistributedTensor"]),
        vpux_op_def!("VPU", "PermuteCast", "VPU/ops/specialized.td:1151 def VPU_PermuteCastOp", "dialect/VPU/IR/ops/permute_cast.cpp", "PermuteCast VPU layer",
            &["DistributedCastOpInterface", "ReifyRankedShapedTypeOpInterface", "StaticShapeOpInterface", "TilingViewLikeOpInterface", "ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "PermuteQuantize", "VPU/ops/specialized.td:1196 def VPU_PermuteQuantizeOp", "dialect/VPU/IR/ops/permute_quantize.cpp", "PermuteQuantize VPU layer",
            &["TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LayoutCast", "VPU/ops/specialized.td:1220 def VPU_LayoutCastOp", "dialect/VPU/IR/ops/layout_cast.cpp", "This layer overrides layout of a given tensor.",
            &["DistributedCastOpInterface", "TilingViewLikeOpInterface", "ViewLikeOpInterface"]),
        vpux_op_def!("VPU", "FlashSDPA", "VPU/ops/specialized.td:1249 def VPU_FlashSDPAOp", "dialect/VPU/IR/ops/flash_sdpa.cpp", "Implements SDPA computation using FlashAttention-2 algorithm",
            &["AuxiliaryBufferOpInterface", "ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LogSoftmaxTopK", "VPU/ops/specialized.td:1339 def VPU_LogSoftmaxTopKOp", "dialect/VPU/IR/ops.cpp", "LogSoftmaxTopK VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "LogSoftmaxPeak", "VPU/ops/specialized.td:1381 def VPU_LogSoftmaxPeakOp", "dialect/VPU/IR/ops/log_softmax_peak.cpp", "LogSoftmaxPeak VPU layer",
            &["ClusteredOpInterface", "SWOpInterface", "TilingBuilderOpInterface"]),
        vpux_op_def!("VPU", "GroupQuantCorrection", "VPU/ops/specialized.td:1423 def VPU_GroupQuantCorrectionOp", "dialect/VPU/IR/ops/group_quant_correction.cpp", "GroupQuantCorrection applies per-group quantization correction to MatMul",
            &["ClusteredOpInterface", "ReifyRankedShapedTypeOpInterface", "SWOpInterface", "TilingBuilderOpInterface", "VerticalFusionOpInterface"]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Vec<VpuOpDef> {
        vpu_op_defs()
    }

    #[test]
    fn vpu_op_count_matches_census_supply() {
        // the committed supply census: 242 VPU op defs in ops/*.td
        // (VPU_StridedSliceOp was already among them — the LFM round-14
        // pairing's RewriteStridedSlice feeds the pre-existing def)
        assert_eq!(all().len(), 242);
    }

    #[test]
    fn every_def_carries_td_citation_and_cpp() {
        for d in all() {
            assert!(d.op.td.starts_with("VPU/ops/"), "{}", d.op.td);
            assert!(d.op.td.contains(" def VPU_"), "{}", d.op.td);
            // file:line + def name — the 1:1 citation form
            let mut parts = d.op.td.split(' ');
            let loc = parts.next().unwrap();
            let def = parts.next_back().unwrap();
            assert!(loc.contains(':'), "{}", d.op.td);
            assert!(def.starts_with("VPU_"), "{}", d.op.td);
            assert!(d.op.cpp.starts_with("dialect/VPU/IR/"), "{}", d.op.cpp);
        }
    }

    #[test]
    fn no_duplicate_mnemonics() {
        let mut names: Vec<String> = all().iter().map(|d| d.op.name.op.clone()).collect();
        let n = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n);
    }

    #[test]
    fn nce_ops_td_surface() {
        // dpu.td: all 10 NCE.* ops declare ClusteredOpInterface +
        // TilingBuilderOpInterface; ShapeInfoOpInterface on 9 of 10
        // and SparseOpInterface on 8 of 10 (NCE.MatMul — dpu.td:266 —
        // declares NEITHER; NCE.Reduce — dpu.td:909 — carries
        // ShapeInfo but not Sparse).
        // NCEOpInterface itself is NOT a tablegen trait — it is
        // attached at RUNTIME by arch-specific external models
        // (NPU37XX/dialect/VPU/impl/nce_op_interfaces.cpp:101-116;
        // NCE.Convolution/MatMul/Reduce/Interpolate/CompressConvolution/
        // DepthConvolution/MaxPool/AveragePool/Eltwise/Permute) — the
        // recorded behavioral follow-up (see docs/vpux-opsvpu-report.md).
        let mut nce_count = 0;
        let mut sparse_count = 0;
        let mut shapeinfo_count = 0;
        for d in all() {
            if d.op.name.op.starts_with("NCE.") {
                nce_count += 1;
                assert!(
                    d.traits.contains(&"ClusteredOpInterface"),
                    "{}",
                    d.op.name.op
                );
                assert!(
                    d.traits.contains(&"TilingBuilderOpInterface"),
                    "{}",
                    d.op.name.op
                );
                if d.traits.contains(&"ShapeInfoOpInterface") {
                    shapeinfo_count += 1;
                }
                if d.traits.contains(&"SparseOpInterface") {
                    sparse_count += 1;
                }
            }
        }
        assert_eq!(nce_count, 10);
        assert_eq!(shapeinfo_count, 9);
        assert_eq!(sparse_count, 8);
    }

    #[test]
    fn spot_checks_against_the_td() {
        // Add (eltwise.td): the six-trait surface
        let add = all().into_iter().find(|d| d.op.name.op == "Add").unwrap();
        assert_eq!(
            add.traits,
            &[
                "ClusteredOpInterface",
                "Commutative",
                "EltwiseOp",
                "SWOpInterface",
                "TilingBuilderOpInterface",
                "VerticalFusionOpInterface"
            ]
        );
        // the dotted NCE IR names
        assert!(all().iter().any(|d| d.op.name.op == "NCE.Convolution"));
        assert!(all().iter().any(|d| d.op.name.op == "DPU.Workload"));
        // view-like ops carry ViewLikeOpInterface
        let sc = all()
            .into_iter()
            .find(|d| d.op.name.op == "ShapeCast")
            .unwrap();
        assert!(
            sc.traits.contains(&"ViewLikeOpInterface"),
            "{:?}",
            sc.traits
        );
    }
}
