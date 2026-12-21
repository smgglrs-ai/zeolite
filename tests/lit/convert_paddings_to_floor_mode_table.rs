// The status table for the convert-paddings-to-floor-mode family.
// Sources: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_paddings_to_floor_mode.mlir @ 0ce4ad625 — copied VERBATIM
// (expectations = the reference's own CHECK lines). Reason classes as
// in ie_canonicalize_table.rs; regenerated per-case classifications
// via ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check.

pub(crate) static CONVERT_PADDINGS_TO_FLOOR_MODE_TABLE: &[(&str, Status)] = &[
    ("convert_paddings_to_floor_mode.mlir@MaxPool", Status::Pass),
    ("convert_paddings_to_floor_mode.mlir@AvgPool5D", Status::Pass),
    ("convert_paddings_to_floor_mode.mlir@Convolution5D", Status::Pass),
    ("convert_paddings_to_floor_mode.mlir@AvgPoolExcludePadEnabled", Status::Pass),
    ("convert_paddings_to_floor_mode.mlir@AvgPool16ExcludePadEnabled", Status::Pass),
    ("convert_paddings_to_floor_mode.mlir@MaxPool8", Status::Pass),
];
