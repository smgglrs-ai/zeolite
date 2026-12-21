// The status table for the convert-pad-to-concat family.
// Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_pad_to_concat.mlir — copied VERBATIM (expectations = the
// reference's own CHECK lines). Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check.

pub(crate) static CONVERT_PAD_TO_CONCAT_TABLE: &[(&str, Status)] = &[
    ("convert_pad_to_concat.mlir@convertPadToConcatWithN", Status::Pass),
    ("convert_pad_to_concat.mlir@convertPadToConcatWithHW", Status::Pass),
    ("convert_pad_to_concat.mlir@convertPadToConcatWithNCHW", Status::Pass),
    ("convert_pad_to_concat.mlir@convertPadToConcatWithMultiUser", Status::Pass),
    ("convert_pad_to_concat.mlir@convertPadToConcatWith3DShape", Status::Pass),
    ("convert_pad_to_concat.mlir@convertPadToConcatWith5DShape", Status::Pass),
    ("convert_pad_to_concat.mlir@convertQuantPadToConcat", Status::Pass),
    ("convert_pad_to_concat.mlir@convertQuantPadToConcatLeft", Status::Pass),
    ("convert_pad_to_concat.mlir@convertQuantPadToConcatRight", Status::Pass),
    (
        "convert_pad_to_concat.mlir@convertQuantPadToConcatBeginEndEqualToTwo",
        Status::Pass,
    ),
    (
        "convert_pad_to_concat.mlir@convertQuantPadToConcatPerTensor",
        Status::Pass,
    ),
    (
        "convert_pad_to_concat.mlir@convertQuantPadToConcatPerTensorNonDefaultLayout",
        Status::Pass,
    ),
];
