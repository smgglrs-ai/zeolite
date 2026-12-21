// The status table for the convert-upsampling-to-strided-concat family.
// Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_upsampling_to_strided_concat_37XX.mlir — copied VERBATIM
// (expectations = the reference's own CHECK lines). THE LIT-COVERAGE
// NOTE: the reference tree has NO convert_upsampling_to_strided_concat
// .mlir — the pass's entire lit coverage lives under this platform-
// variant name (RUN: --convert-upsampling-to-strided-concat;
// REQUIRES: platform-NPU3720). The pass itself reads no platform or
// config state (no getArch / getNPUConstraints / executor surface in
// convert_upsampling_to_strided_concat.cpp), so the family runs it
// under the substrate's NPU4000 pin unchanged. Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check.

pub(crate) static CONVERT_UPSAMPLING_TO_STRIDED_CONCAT_TABLE: &[(&str, Status)] = &[
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertUpsamplingToStridedConcatW",
        Status::Pass,
    ),
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertUpsamplingToStridedConcatH",
        Status::Pass,
    ),
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertUpsamplingToStridedConcatC",
        Status::Pass,
    ),
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertUpsamplingToStridedConcatHWC",
        Status::Pass,
    ),
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertUpsamplingToStridedConcatPadWH",
        Status::Pass,
    ),
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertDMAbleUpsamplingToStridedConcatPadWH",
        Status::Pass,
    ),
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertUpsamplingToStridedConcatPadC",
        Status::Pass,
    ),
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertUpsamplingHCToStridedConcatPadW",
        Status::Pass,
    ),
    (
        "convert_upsampling_to_strided_concat_37XX.mlir@ConvertUpsamplingToStridedConcatPadNoFactor",
        Status::Pass,
    ),
];
