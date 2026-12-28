// The status table for the optimize-op-slice family.
// Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// optimize_op_slice.mlir — copied VERBATIM (expectations = the
// reference's own CHECK lines). THE PLATFORM DECISIONS: the file's
// REQUIRES includes the substrate's NPU4000 pin, so it runs; no
// platform variants exist. Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// optimize_op_slice.

pub(crate) static OPTIMIZE_OP_SLICE_TABLE: &[(&str, Status)] = &[
    (
        "optimize_op_slice.mlir@NoChangesAcrossInputsAtHeight",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@ChangesInInput0AtHeight",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@ChangesInInput1SameShapeAtHeight",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@ChangesAtHeightTwoUsers",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NoChangesNoOffsetAttribute",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NoChangesAtHeightWidth",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@ChangesAtHeightWidth",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@ChangesAtChannelHeight",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NoChangesAcrossInputsAtHeightWithAffinReshape",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@ChangesInInput0AtHeightWithAffinReshape",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@TileAffineReshapeSliceOpt",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@TileAffineReshapeSliceNotOpt",
        Status::Pass,
    ),
    ("optimize_op_slice.mlir@TileSliceOpt", Status::Pass),
    ("optimize_op_slice.mlir@TileSliceNotOpt", Status::Pass),
    (
        "optimize_op_slice.mlir@TileSliceNotOptForMultiUser",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@TileSliceNotOptForDifferentAxis",
        Status::Pass,
    ),
    ("optimize_op_slice.mlir@FuseSliceConcat", Status::Pass),
    (
        "optimize_op_slice.mlir@FuseSliceConcatWithPermuteCast",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NotFuseSliceIsNotContinuous",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NotFuseConcatIsNotContinuous",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NotFuseCouldNotInsertPermuteCast",
        Status::Pass,
    ),
    ("optimize_op_slice.mlir@NotFuseMultiDimSlice", Status::Pass),
    (
        "optimize_op_slice.mlir@OptConcatAndSliceWithAffineReshapeAndSplitConcatAxis",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@Opt1DConcatAndSliceWithAffineReshapeAndSplitConcatAxis",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NotOptConcatAndSliceWithAffineReshapeAndSplitConcatAxis",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NotOptConcatAndSliceWithAffineReshapeAndMergeConcatAxis",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@OptConcatAndMoveAfterParentOp",
        Status::Pass,
    ),
    ("optimize_op_slice.mlir@OptRMSAndSlice", Status::Pass),
    (
        "optimize_op_slice.mlir@NotOptRMSAndSliceAsNormalizationDim",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@OptRMSAffineReshapeAndSlice",
        Status::Pass,
    ),
    (
        "optimize_op_slice.mlir@NotOptRMSAffineReshapeAndSliceNormDim",
        Status::Pass,
    ),
];
