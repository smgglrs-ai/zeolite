// The status table for the convert-reverse-to-dw-conv family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_reverse_to_dw_conv.mlir — copied VERBATIM (expectations =
// the reference's own CHECK lines; the RUN line is
// `--convert-reverse-to-dw-conv`, a single pass). THE PLATFORM
// DECISION: the file's REQUIRES includes the substrate's NPU4000 pin,
// so it runs. Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test
// vpux_lit_check -- convert_reverse.

pub(crate) static CONVERT_REVERSE_TO_DW_CONV_TABLE: &[(&str, Status)] = &[
    (
        "convert_reverse_to_dw_conv.mlir@ConvertReverseToGroupConvolutionWithAxesOfHW",
        Status::Pass,
    ),
    (
        "convert_reverse_to_dw_conv.mlir@ConvertReverseToGroupConvolutionWithAxesOfNonHW",
        Status::Pass,
    ),
    (
        "convert_reverse_to_dw_conv.mlir@NotConvertReverseToGroupConvolutionWithDiscontinuousAxes",
        Status::Pass,
    ),
    (
        "convert_reverse_to_dw_conv.mlir@NotConvertReverseToGroupConvolutionWithLargeAxes",
        Status::Pass,
    ),
    (
        "convert_reverse_to_dw_conv.mlir@ConvertReverseToGroupConvolutionWithAxisOfW",
        Status::Pass,
    ),
    (
        "convert_reverse_to_dw_conv.mlir@ConvertReverseToGroupConvolutionWithAxisOfNonW",
        Status::Pass,
    ),
    (
        "convert_reverse_to_dw_conv.mlir@NotConvertReverseToGroupConvForUnsupportedDataType",
        Status::Pass,
    ),
];
