// The status table for the convert-groupconv-to-conv family.
// Source: npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_groupconv_to_conv.mlir — copied VERBATIM (expectations =
// the reference's own CHECK lines). THE PLATFORM DECISIONS: the
// file's REQUIRES includes the substrate's NPU4000 pin, so it runs;
// convert_groupconv_to_conv_50XX+.mlir (REQUIRES: NPU5010 ||
// NPU6010) does NOT run at the pin and is not ported. Reason classes
// as in ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_groupconv_to_conv.

pub(crate) static CONVERT_GROUPCONV_TO_CONV_TABLE: &[(&str, Status)] = &[];
