// The status table for the convert-d2s-to-transposed-conv family.
// Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_d2s_to_transpose_conv_40XX.mlir — copied VERBATIM
// (expectations = the reference's own CHECK lines; the RUN line is
// `--convert-d2s-to-transposed-conv`, a single pass). THE PLATFORM
// DECISION: the file REQUIRES platform-NPU4000 — the family's ONLY
// coverage that runs at the pin (the 37XX sibling runs the arch37xx
// verifier's outputChannels < alignment decline; the 50XX+ sibling the
// arch50xx one — neither runs at NPU4000 and neither is ported).
// Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test
// vpux_lit_check -- convert_d2s.

pub(crate) static CONVERT_D2S_TO_TRANSPOSED_CONV_TABLE: &[(&str, Status)] = &[
    (
        "convert_d2s_to_transpose_conv_40XX.mlir@DepthToSpaceWithConversionBS2",
        Status::Pass,
    ),
    (
        "convert_d2s_to_transpose_conv_40XX.mlir@DepthToSpaceWithConversionBS3",
        Status::Pass,
    ),
    (
        "convert_d2s_to_transpose_conv_40XX.mlir@DepthToSpaceWithoutConversionBS4",
        Status::Pass,
    ),
];
