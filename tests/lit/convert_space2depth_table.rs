// The status table for the convert-space2depth family.
// Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_space2depth_40XX+.mlir — copied VERBATIM (expectations =
// the reference's own CHECK lines). THE PLATFORM DECISIONS: the
// 40XX+ file's REQUIRES includes the substrate's NPU4000 pin, so it
// runs; the 37XX sibling (REQUIRES: NPU3720) does NOT run at the pin
// and is not ported (its convert* cases exercise the conversion
// arithmetic the NPU37XX DMA engine's max num planes unlocks — pinned
// by the module's unit test instead). THE LIT-COVERAGE VERDICT: every
// ported case is the DMA-able decline (@noConvertSpaceToDepth_*,
// block sizes 4 and 260 both under the NPU40XX engine's 0x100000000
// max num planes) — the pass is a no-op on its entire ported
// coverage. Reason classes as in ie_canonicalize_table.rs; per-case
// classifications via ZEOLITE_LIT_REPORT=1 cargo test --test
// vpux_lit_check -- convert_space2depth.

pub(crate) static CONVERT_SPACE2DEPTH_TABLE: &[(&str, Status)] = &[
    (
        "convert_space2depth_40XX+.mlir@noConvertSpaceToDepth_BLOCKS_FIRST",
        Status::Pass,
    ),
    (
        "convert_space2depth_40XX+.mlir@noConvertSpaceToDepth_DEPTH_FIRST",
        Status::Pass,
    ),
];
