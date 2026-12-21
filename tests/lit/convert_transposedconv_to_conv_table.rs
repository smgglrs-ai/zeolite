// The status table for the convert-transposed-conv-to-conv family.
// Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_transposedconv_to_conv.mlir +
// convert_transposedconv_to_conv_37XX_40XX_50XX_60XX.mlir — copied
// VERBATIM (expectations = the reference's own CHECK lines). THE
// LIT-COVERAGE NOTE: the round-3 mission probe reported no exact-name
// file; the reference tree DOES carry both — the base file (RUN:
// --convert-transposed-conv-to-conv with allow-custom-values=true,
// REQUIRES: all four platforms) and the 37XX_40XX_50XX_60XX
// SEPtrs-decline variant. THE PLATFORM DECISIONS: both files'
// REQUIRES include the substrate's NPU4000 pin, so both run;
// convert_transposedconv_to_conv_50XX+.mlir (REQUIRES: NPU5010 ||
// NPU6010) does NOT run at the pin and is not ported (its cases are
// the 50XX+ maxKernelSize=15 forms of the same conversion). The
// allow-custom-values RUN flag only permits a module-embedded
// config.PipelineOptions (setup_pipeline_options.cpp:73-76) — the
// ported files carry their own blocks, nothing to stamp. The
// module-wrapped cases key under their own @main labels.
// Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test
// vpux_lit_check -- convert_transposed_conv. ALL 17 CASES PASS.

pub(crate) static CONVERT_TRANSPOSEDCONV_TO_CONV_TABLE: &[(&str, Status)] = &[
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DToConv2D",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DToConv2DFQFilterFQParamsReused",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DToConv2DFQFilterFQParamsUnique",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DToConv2DNonConstFilter",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DToConv2DWhitOutputPadding",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DToConv2DWhitOutputPaddingGreaterThanPad",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DToConv2DWhitAsymmetricPadding",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DToConv2DWhitPadding",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DWithBiasToConv2D",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DWithOutputShapeToConv2D",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertTransposedConv2DWithNonConstFilterToConv2D",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@main",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertDilatedTransposedConvToConv",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv.mlir@ConvertDilatedTransposedConvWithStride",
        Status::Pass,
    ),
    (
        "convert_transposedconv_to_conv_37XX_40XX_50XX_60XX.mlir@main",
        Status::Pass,
    ),
];
