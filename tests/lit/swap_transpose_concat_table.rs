// The status table for the swap-transpose-concat family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/
// swap_transpose_concat.mlir — copied VERBATIM (expectations = the
// reference's own CHECK lines; the RUN line is `--swap-transpose-concat`,
// a single pass). THE PLATFORM DECISION: the file's REQUIRES includes
// the substrate's NPU4000 pin, so it runs. Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// swap_transpose.

pub(crate) static SWAP_TRANSPOSE_CONCAT_TABLE: &[(&str, Status)] = &[
    (
        "swap_transpose_concat.mlir@SwapTransposeConcatWithOffsets",
        Status::Pass,
    ),
    (
        "swap_transpose_concat.mlir@SwapTransposeConcatWithAxis",
        Status::Pass,
    ),
];
