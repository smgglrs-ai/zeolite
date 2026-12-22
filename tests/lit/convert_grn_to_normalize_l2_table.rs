// The status table for the convert-grn-to-normalizel2 family.
// Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_grn_to_normalize_l2.mlir — copied VERBATIM (expectations =
// the reference's own CHECK lines). THE PLATFORM DECISION: the file's
// REQUIRES includes the substrate's NPU4000 pin, so it runs. THE
// LIT-COVERAGE VERDICT: both cases are the full conversion — the eps
// carried verbatim, and the f16/f16 small-epsilon arm raising it to
// float16's smallest_mixed_precision_eps (the CHECKed
// 9.9999997171806853E-10 spelling). Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_grn.

pub(crate) static CONVERT_GRN_TO_NORMALIZEL2_TABLE: &[(&str, Status)] = &[
    (
        "convert_grn_to_normalize_l2.mlir@ConvertGRNToNormalizeL2",
        Status::Pass,
    ),
    (
        "convert_grn_to_normalize_l2.mlir@ConvertGRNToNormalizeL2SmallEpsilon",
        Status::Pass,
    ),
];
