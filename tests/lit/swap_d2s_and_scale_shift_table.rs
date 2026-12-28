// The status table for the swap-d2s-and-scale-shift family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/
// swap_d2s_and_scale_shift.mlir — copied VERBATIM (expectations = the
// reference's own CHECK lines). THE PLATFORM DECISION: the file's
// REQUIRES includes the substrate's NPU4000 pin, so it runs. THE
// LIT-COVERAGE VERDICT: the single case is the full swap — the
// biases const's ContentAttr chain gains the composed
// #const.Broadcast<1 : i64, 48 : i64> (BroadcastOp::fold's const arm),
// the identity Reshape folds away, and the new ScaleShift ->
// DepthToSpace order replaces the old pair. Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// swap_d2s_and_scale_shift.

pub(crate) static SWAP_D2S_AND_SCALE_SHIFT_TABLE: &[(&str, Status)] = &[
    (
        "swap_d2s_and_scale_shift.mlir@SwapD2SAndScaleShift",
        Status::Pass,
    ),
];
