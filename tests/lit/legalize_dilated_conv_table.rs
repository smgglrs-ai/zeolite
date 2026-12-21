// The status table for the legalize-dilated-conv family.
// Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// legalize_dilated_conv.mlir + legalize_dilated_conv_37XX_40XX.mlir +
// legalize_dilated_conv_sep_enabled_40XX+.mlir — copied VERBATIM
// (expectations = the reference's own CHECK lines). THE PLATFORM
// DECISIONS: all three files' REQUIRES include the substrate's NPU4000
// pin, so all three run; legalize_dilated_conv_50XX+.mlir
// (REQUIRES: platform-NPU5010 || platform-NPU6010) does NOT run at
// the pin and is not ported (its differentiator is the 50XX+
// maxKernelSize=15, the same max-sub-kernel arithmetic the 11-pin
// cases cover). The sibling dilated_conv_convert.mlir belongs to the
// DIFFERENT pass IE.dilated-conv-convert (pipelines.cpp:193, a member
// of buildOperationConversionPipeline) — NOT this pass's coverage.
// The sep-enabled variant's RUN line stamps
// enable-experimental-se-ptrs-operations=true through
// --init-compiler (the family gate's per-file init stamp).
// Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test
// vpux_lit_check -- legalize_dilated_conv. ALL 18 CASES PASS.

pub(crate) static LEGALIZE_DILATED_CONV_TABLE: &[(&str, Status)] = &[
    (
        "legalize_dilated_conv.mlir@LegalizeDilatedConvolution",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@LegalizeDilatedGroupConvolution",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@LegalizeDilatedGroupConvolutionWithConstantWeights",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@ConvertDilatedConvolutionToConvolution1",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@ConvertDilatedConvolutionToConvolution2",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@ConvertXDilatedGroupConvolutionToGroupConvolution",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@ConvertYDilatedGroupConvolutionToGroupConvolution",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@ConvertXDilatedStridedGroupConvolutionToGroupConvolution",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@ConvertYDilatedStridedGroupConvolutionToGroupConvolution",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@LegalizeDilatedConvolution1",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@LegalizeDilatedConvolutionWeightsAsInputs",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@LegalizeDilatedGroupConvolutionWeightsAsInputs",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv.mlir@LegalizeDilatedGroupConvolutionForceSplit",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv_37XX_40XX.mlir@LegalizeDilatedConvolutionTwoDimension",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv_sep_enabled_40XX+.mlir@DontLegalizeDilatedGroupConvolution",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv_sep_enabled_40XX+.mlir@ConvertXDilatedGroupConvolutionToGroupConvolution",
        Status::Pass,
    ),
    (
        "legalize_dilated_conv_sep_enabled_40XX+.mlir@DontLegalizeDilatedGroupConvolutionWeightsAsInputs",
        Status::Pass,
    ),
];
