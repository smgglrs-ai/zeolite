// The status table for the convert-group-transposed-conv-to-groupconv
// family. Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_grouptransposedconv_to_groupconv.mlir +
// convert_grouptransposedconv_to_groupconv_37XX_40XX_50XX_60XX.mlir —
// copied VERBATIM (expectations = the reference's own CHECK lines).
// THE PLATFORM DECISIONS: both files' REQUIRES include the
// substrate's NPU4000 pin, so both run (the 37XX_40XX_50XX_60XX
// variant's three SEPtrs-decline cases pin the SE model's claim; the
// base file's own module-wrapped SEPtrs case pins the 16x16-kernel
// decline). The module-wrapped cases key under their own @main
// labels (the two same-named @main splits in the 37XX_40XX_50XX_60XX
// file share one row — the expected status is identical). Reason
// classes as in ie_canonicalize_table.rs; per-case classifications
// via ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_group_transposed. ALL 9 CASES PASS.

pub(crate) static CONVERT_GROUPTRANSPOSEDCONV_TO_GROUPCONV_TABLE: &[(&str, Status)] = &[
    (
        "convert_grouptransposedconv_to_groupconv.mlir@ConvertGroupTransposedConvToGroupConv",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_groupconv.mlir@ConvertGroupTransposedConvToGroupConvWithPadding",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_groupconv.mlir@ConvertGroupTransposedConvToGroupConvWithOutputPadding",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_groupconv.mlir@ConvertGroupTransposedConvToGroupConvWithMultiplyAsFilter",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_groupconv.mlir@ConvertDilatedGroupTransposedConvToGroupConv",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_groupconv.mlir@main",
        Status::Pass,
    ),
    (
        "convert_grouptransposedconv_to_groupconv_37XX_40XX_50XX_60XX.mlir@main",
        Status::Pass,
    ),
];
