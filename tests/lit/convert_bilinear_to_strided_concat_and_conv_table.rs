// The status table for the convert-bilinear-to-strided-concat-and-conv
// family. Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_bilinear_to_strided_concat_and_conv.mlir (+ the 40XX+/50XX+
// platform variants — SAME pass, the RUN line's --init-compiler platform
// selects the per-arch executor/CMX behavior; the substrate's platform
// pin is NPU4000, which every ported file's REQUIRES line includes)
// — copied VERBATIM (expectations = the reference's own CHECK lines).
// Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test
// vpux_lit_check.
//
// THE RUN LINE carries `--canonicalize` — the family gate chains
// CanonicalizerPass behind the pass (the reference's own pipeline form;
// the createPadding concats' static_offsets reprints and the declined
// 1x1 form's NEAREST re-stamp are the canonicalizer's own outputs —
// ConvertPerAxisToOffsets + ConvertToNearest).

pub(crate) static CONVERT_BILINEAR_TO_STRIDED_CONCAT_AND_CONV_TABLE: &[(&str, Status)] = &[
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertBilinearToStridedConcatAndConv_V1",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertBilinearToStridedConcatAndConv_V2",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertBilinearWithFQToStridedConcatAndConv",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertBilinearToStridedConcatAndConvEnableCMXConcat_V2",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertBilinearAlignCornersToStridedConcatAndConv_HW",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertBilinearToStridedConcatAndConv_V1_HALFPIXEL_DoubleUpsample",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertBilinearToStridedConcatAndConv_V1_HALFPIXEL_TripleUpsample",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv_40XX+.mlir@NotConvertIfChannelIs3For40XXPlus",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv_40XX+.mlir@ConvertIfChannelIs3ButNotExactly2xUpscale",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv_40XX+.mlir@ConvertIfDifferentChannelCount",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertInterpolate",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@InterpolateWithAxesNotProvidedFromNgraph",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertBilinearAlignCornersToStridedConcatAndConv_V1",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertInterpolateWithChannelNeedAlign",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertInterpolateWithChannelNeedAlignFourTimes",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@ConvertInterpolateWithChannelNeedAlign3XTimes",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@NotConvertIfScalerIsNotInt",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv.mlir@NotConvertIfScalerHNotEqualScalerW",
        Status::Pass,
    ),
    (
        "convert_bilinear_to_strided_concat_and_conv_50XX+.mlir@ConvertBilinearWithFQToStridedConcatAndConvF8E4M3FN",
        Status::Pass,
    ),
];
