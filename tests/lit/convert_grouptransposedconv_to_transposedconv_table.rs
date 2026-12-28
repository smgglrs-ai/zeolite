// The status table for the
// convert-group-transposed-conv-to-transposed-conv family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_grouptransposedconv_to_transposedconv_37XX_40XX_50XX_60XX.mlir
// — copied VERBATIM (expectations = the reference's own CHECK lines).
// THE LIT-COVERAGE NOTE: no exact-name base file exists in the
// reference tree — the pass's ENTIRE lit coverage lives under this
// platform-variant name; the 50XX_60XX sibling (REQUIRES: NPU5010 ||
// NPU6010) does NOT run at the substrate's NPU4000 pin and is not
// ported. The RUN line stamps enable-se-ptrs-operations=true through
// --init-compiler (the family gate's per-file init stamp) and pipes
// --canonicalize (the CanonicalizerPass rides the chain; the
// const-backed Slice/Reshape products of the pass's plain slice arm
// fold into the consts' transform lists there — the reference's own
// createOrFold end state). Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_group_transposed_conv_to_transposed. ALL 6 CASES PASS.

pub(crate) static CONVERT_GROUPTRANSPOSEDCONV_TO_TRANSPOSEDCONV_TABLE: &[(&str, Status)] = &[
    (
        "convert_grouptransposedconv_to_transposedconv_37XX_40XX_50XX_60XX.mlir@ConvertGroupTransposedConvToTransposedConv",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_transposedconv_37XX_40XX_50XX_60XX.mlir@ConvertGroupTransposedConvToTransposedConvQuantized",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_transposedconv_37XX_40XX_50XX_60XX.mlir@ConvertGroupTransposedConvToTransposedConvQuantizedPerAxis",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_transposedconv_37XX_40XX_50XX_60XX.mlir@ConvertGroupTransposedConvToTransposedConvDepthwise",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_transposedconv_37XX_40XX_50XX_60XX.mlir@ConvertGroupTransposedConvToTransposedConvDepthwiseQuantized",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_transposedconv_37XX_40XX_50XX_60XX.mlir@ConvertGroupTransposedConvToTransposedConvDepthwiseQuantizedPerAxis",
        Status::Pass,
    ),
];
