// The status table for the convert-nearest-to-broadcast-or-strided-concat
// family. Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_nearest_to_broadcast_or_strided_concat.mlir — copied VERBATIM
// (expectations = the reference's own CHECK lines). Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check.
//
// NOTE: the two SEPtrs splits are module-wrapped with func @main — the
// census key is the FUNC symbol, so both ride this one @main row (each
// split is still checked against its own directive set).

pub(crate) static CONVERT_NEAREST_TO_BROADCAST_OR_STRIDED_CONCAT_TABLE: &[(&str, Status)] = &[
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestToStridedConcat_HW",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestToStridedConcat_HW_ScalesMode",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestToStridedConcat_H",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestToStridedConcat_W",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestToStridedConcatFQPropagation",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestInterpolate4ToStridedConcat",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestInterpolateToStridedConcat_CeilMode",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestInterpolateToStridedConcat_RoundPreferFloorMode",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestInterpolateToStridedConcat_RoundPreferCeilMode",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@ConvertNearestInterpolate4ToStridedConcatFQ",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@NotConvertNearestForNonNTimesUpsampling",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@NotConvertNearestScales",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@NearestToBroadCastConverterWithSIZESMode",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@NearestToBroadCastConverterWithSCALESMode",
        Status::Pass,
    ),
    (
        "convert_nearest_to_broadcast_or_strided_concat.mlir@main",
        Status::Pass,
    ),
];
