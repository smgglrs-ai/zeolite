// The status table for the convert-non-constant-pad-to-slice-and-concat
// family. Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_non_constant_pad_to_slice_and_concat.mlir @ 0ce4ad625 —
// copied VERBATIM (expectations = the reference's own CHECK lines).
// Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check.

pub(crate) static CONVERT_NON_CONSTANT_PAD_TO_SLICE_AND_CONCAT_TABLE: &[(&str, Status)] = &[
    ("convert_non_constant_pad_to_slice_and_concat.mlir@convert2DReflectPad", Status::Pass),
    ("convert_non_constant_pad_to_slice_and_concat.mlir@fuse2DReflectPadwith3DType", Status::Pass),
    ("convert_non_constant_pad_to_slice_and_concat.mlir@convert4DReflectPad", Status::Pass),
    ("convert_non_constant_pad_to_slice_and_concat.mlir@convert2DEdgePad", Status::Pass),
    ("convert_non_constant_pad_to_slice_and_concat.mlir@fuse2DEdgePadwith3DType", Status::Pass),
    ("convert_non_constant_pad_to_slice_and_concat.mlir@convert4DEdgePad", Status::Pass),
];
