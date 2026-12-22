// The status table for the convert-to-spatial-op family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_to_spatial_op.mlir — copied VERBATIM (expectations = the
// reference's own CHECK lines). THE RUN LINE:
// `--init-compiler="platform=%platform% allow-custom-values=true
// enable-se-ptrs-operations=true" --convert-to-spatial-op
// --canonicalize` — the family gate runs the pass alone and resolves
// the init-compiler options through the resolver (the SEPtrs stamp
// registers TransposeRoll exactly as the reference run does; the
// allow-custom-values stamp rides along, inert for this pass; the
// trailing --canonicalize contributes nothing this file's CHECKs pin
// — every case's expectations are the pass's own products, and the
// reference's own outputs carry no canonicalizer-only rewrite, so the
// single-pass chain is the honest arbitration). THE PLATFORM DECISION:
// the file's REQUIRES includes the substrate's NPU4000 pin, so it
// runs. Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test
// vpux_lit_check -- convert_to_spatial.

pub(crate) static CONVERT_TO_SPATIAL_OP_TABLE: &[(&str, Status)] = &[
    (
        "convert_to_spatial_op.mlir@ConvertToSpatialInterpolation",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@BypassSpatialInterpolation",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@ConvertToSpatialInterpolationOnSingleDim",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@BypassSpatialInterpolationOnSingleDim",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@ConvertToSpatialInterpolationWithFullDimsAttr_ShapeCalcMode_SCALES",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@ConvertToSpatialInterpolationWithFullDimsAttr_ShapeCalcMode_SIZES",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@ConvertToSpatialRollAtChannelAndHeight",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@ConvertToSpatialRollAtChannel",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@ConvertToSliceConcatSingleAxis",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@ConvertToSliceConcatMultiAxis",
        Status::Pass,
    ),
    (
        "convert_to_spatial_op.mlir@NotConvertToSliceConcatAllZeroShift",
        Status::Pass,
    ),
];
