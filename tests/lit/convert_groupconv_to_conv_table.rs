// The status table for the convert-groupconv-to-conv family.
// Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_groupconv_to_conv.mlir — copied VERBATIM (expectations =
// the reference's own CHECK lines). THE PLATFORM DECISIONS: the
// file's REQUIRES includes the substrate's NPU4000 pin, so it runs;
// convert_groupconv_to_conv_50XX+.mlir (REQUIRES: NPU5010 ||
// NPU6010) does NOT run at the pin and is not ported. Reason classes
// as in ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_group_conv_to_conv.
//
// ARBITRATION (stage54-adjvpu): 17/17 PASS — the SingleConv plain arm
// (the SubView+PadWithZero composed chains), the FQ arm (the separate
// pad consts + IC-axis concats + the FQ re-stamp), the MultiConv arm
// (the SliceOp::fold SubView clones over the const operands), and the
// AR-wrapped compositions (the moveSubViewBefore swaps) all pass
// through the const_transforms compose engine.

pub(crate) static CONVERT_GROUPCONV_TO_CONV_TABLE: &[(&str, Status)] = &[
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvToSingleConv",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvToMultiConvDueToNonConstWeights",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvToSingleConvWithAsymmetricalWeights",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvToSingleConvWhenChannelNotAligned",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@NotConvertForDWConv",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertForDWConvIfCannotLoweringToNCEDepthConv",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertQuantizedGroupConvToSingleConv",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvToSingleConvOutChannelEqualGroup",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvToSingleConvOutChannelEqualGroupPerAxis",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvWithBigFilterToMultiConv",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertPerTensorGroupConvToSingleConv",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertPerChannelGroupConvToMultiConv",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvToMultiConvWithLargeKernel",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertGroupConvToMultiConvWithLargeKernelAndPad",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertQuantizedGroupConvToSingleConvWithAffineReshape",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertQuantizedGroupConvToMultiConvWithAffineReshapeWhenAxisMerged",
        Status::Pass,
    ),
    (
        "convert_groupconv_to_conv.mlir@ConvertQuantizedGroupConvToMultiConvWithAffineReshapeWhenAxisSplit",
        Status::Pass,
    ),
];
