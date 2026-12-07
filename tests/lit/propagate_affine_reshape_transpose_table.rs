/// The status table for the propagate-affine-reshape-transpose family
/// (the reference's own
/// NPU/dialect/IE/passes/propagate_affine_reshape_transpose.mlir,
/// RUN chain --propagate-affine-reshape --propagate-transpose
/// --canonicalize). Bootstrapped round-6: 1/7 pass, 6 recorded
/// findings — every one the same class family: the reference's
/// propagate_transpose_affine_reshape_common driver collapses the
/// Transpose+AffineReshape LAYOUT PAIR backward through the consumer
/// chain (AvgPool/Gelu/SoftMax/Add/Concat), our passes do not (the
/// pair survives, or the moved chain reorders differently).
pub static PROPAGATE_AFFINE_RESHAPE_TRANSPOSE_TABLE: &[(&str, Status)] = &[
    (
        "propagate_affine_reshape_transpose.mlir@PropagateAffineReshapeAndTransposeSubgraph",
        Status::Finding("pattern-gap:the Transpose+AffineReshape pair does not collapse backward through the AvgPool->Gelu->AvgPool chain (the quant-dequant sandwich; the reference's propagate_transpose_affine_reshape_common driver)"),
    ),
    (
        "propagate_affine_reshape_transpose.mlir@PropagateAffineReshapeAndTransposeThroughAddWithSelectInput",
        Status::Finding("pattern-gap:no propagation of the Transpose+AR pair through Add with a Select input (the SoftMax reorder absent)"),
    ),
    (
        "propagate_affine_reshape_transpose.mlir@PropagateAffineReshapeAndTransposeThroughAddWithConvertInput",
        Status::Finding("pattern-gap:no propagation of the Transpose+AR pair through Add with a Convert input (the SoftMax reorder absent)"),
    ),
    (
        "propagate_affine_reshape_transpose.mlir@PropagateAsymmetricAffineReshapeAndTransposeThroughAdd",
        Status::Finding("pattern-gap:the ASYMMETRIC AR+Transpose pair does not propagate through Add (SoftMax/Transpose/AffineReshape reorder absent)"),
    ),
    (
        "propagate_affine_reshape_transpose.mlir@PropagateAffineReshapeAndTransposeThroughAddSDPAOptimization",
        Status::Finding("pattern-gap:the SDPA-shaped chain (Add->SoftMax->Transpose->AR x2 + Concat) does not reorder"),
    ),
    (
        "propagate_affine_reshape_transpose.mlir@PropagateAffineReshapeAndTransposeThroughAddWithSymmetricalInput",
        Status::Pass,
    ),
    (
        "propagate_affine_reshape_transpose.mlir@PropagateAffineReshapeAndTransposeThroughAddConcatWithBlockArgInput",
        Status::Finding("pattern-gap:no propagation through Add+Concat with a block-arg input (SoftMax+Conv reorder absent)"),
    ),
];
