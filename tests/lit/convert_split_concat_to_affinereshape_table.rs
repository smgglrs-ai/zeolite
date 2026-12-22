// The status table for the convert-split-concat-to-affinereshape
// family. Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_split_concat_to_affinereshape.mlir — copied VERBATIM
// (expectations = the reference's own CHECK lines). THE PLATFORM
// DECISION: the file's REQUIRES includes the substrate's NPU4000 pin,
// so it runs. THE LIT-COVERAGE VERDICT: the single case is the full
// conversion (the [1,2,120,96,49] split-concat pair re-associated to
// the CHECKed [[0, 1], [2], [2], [3], [4]] mapping — the
// reassociation-map engine's own trace). Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_split_concat.

pub(crate) static CONVERT_SPLIT_CONCAT_TO_AFFINERESHAPE_TABLE: &[(&str, Status)] = &[
    (
        "convert_split_concat_to_affinereshape.mlir@ConvertSplitConcatToAffineReshape",
        Status::Pass,
    ),
];
