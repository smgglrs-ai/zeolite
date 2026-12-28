// The status table for the convert-depth2space family.
// Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_depth2space.mlir — copied VERBATIM (expectations = the
// reference's own CHECK lines). THE PLATFORM DECISIONS: the file's
// REQUIRES includes the substrate's NPU4000 pin, so it runs. THE
// RUN-LINE NOTE: the reference stamps compilation-mode=DefaultHW on
// --init-compiler; the substrate pins DefaultHW (never ReferenceSW),
// so the option is inert and is not stamped. THE LIT-COVERAGE
// VERDICT: the file's single case is the DMA-able decline
// (@Depth2SpaceConvertToNNDMAs) — IE::DepthToSpaceOp is
// unconditionally DMA-legal at the pin (convert_to_dma_utils.cpp:
// 746-751), so the pass is a no-op on its entire ported coverage; the
// conversion arithmetic itself is unreachable at the pin (ReferenceSW
// only) and is carried translated, not lit-covered. Reason classes as
// in ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_depth2space.

pub(crate) static CONVERT_DEPTH2SPACE_TABLE: &[(&str, Status)] = &[
    (
        "convert_depth2space.mlir@Depth2SpaceConvertToNNDMAs",
        Status::Pass,
    ),
];
