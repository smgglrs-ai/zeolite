// The status table for the convert-negative-pad-to-slice family.
// Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_negative_pad_to_slice.mlir @ 0ce4ad625 — copied VERBATIM
// (expectations = the reference's own CHECK lines). Reason classes as
// in ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check.

pub(crate) static CONVERT_NEGATIVE_PAD_TO_SLICE_TABLE: &[(&str, Status)] = &[
    ("convert_negative_pad_to_slice.mlir@ConvertNegativePadBeginToSlice", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertNegativePadEndToSlice", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertNegativePadBothEndsToSlice", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertMixedPadToSliceAndPad", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertMixedPadBeginEndToSliceAndPad", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertMixedPadMultiAxis", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertNegativePadWith3DShape", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertNegativePadEdgeMode", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertNegativePadReflectMode", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@ConvertMixedPadEdgeMode", Status::Pass),
    ("convert_negative_pad_to_slice.mlir@SkipPositivePadOnly", Status::Pass),
];
