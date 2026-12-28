// The status table for the swap-pad-layer family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/swap_pad.mlir — copied
// VERBATIM (expectations = the reference's own CHECK lines). THE
// PLATFORM DECISION: the file's REQUIRES includes the substrate's
// NPU4000 pin, so it runs. THE LIT-COVERAGE VERDICT: the single case
// is the full swap — the #NWCH-ordered Transpose moves below the Pad
// with the pad windows re-indexed into the transposed frame
// ([0, 3, 3, 0] -> [0, 0, 3, 3]). Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check -- swap_pad.

pub(crate) static SWAP_PAD_LAYER_TABLE: &[(&str, Status)] = &[
    (
        "swap_pad.mlir@SwapTransposeWithPerTensorQuant",
        Status::Pass,
    ),
];
