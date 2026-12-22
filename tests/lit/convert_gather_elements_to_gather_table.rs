// The status table for the convert-gather-elements-to-gather family.
// Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_gather_elements_to_gather.mlir — copied VERBATIM
// (expectations = the reference's own CHECK lines; the RUN line is
// `--convert-gather-elements-to-gather`, a single pass). THE PLATFORM
// DECISION: the file's REQUIRES includes the substrate's NPU4000 pin,
// so it runs. Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test
// vpux_lit_check -- convert_gather.

pub(crate) static CONVERT_GATHER_ELEMENTS_TO_GATHER_TABLE: &[(&str, Status)] = &[
    (
        "convert_gather_elements_to_gather.mlir@ConvertGatherElementsOnHAndTileToGather",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@ConvertGatherElementsOnWAndTileToGather",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@NotConvertGatherElementsToGatherAsDifferentAxis",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@NotConvertGatherElementsToGatherAsTileNonOneDimsSize",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@ConvertGatherElementsFlatToChunkedGather",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@ConvertGatherElementsFlatPartialChunk",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@NotConvertGatherElementsFlatSmallSize",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@NotConvertGatherElementsFlatNonUnitTrailingDim",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@NotConvertGatherElementsFlatDifferentShapes",
        Status::Pass,
    ),
    (
        "convert_gather_elements_to_gather.mlir@ConvertGatherElementsFlatSI64Indices",
        Status::Pass,
    ),
];
