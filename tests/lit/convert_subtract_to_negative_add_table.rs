// The status table for the convert-subtract-to-add family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_subtract_to_negative_add.mlir — copied VERBATIM
// (expectations = the reference's own CHECK lines; the RUN line is
// `--convert-subtract-to-add --canonicalize`, so the family gate runs
// the pass + the CanonicalizerPass — the canonicalizer's Operation
// Folder const CSE/hoist owns the CHECK-DAG const blocks, and mlir's
// Commutative-trait operand sort owns Add(const, conv) ->
// Add(conv, const)). THE PLATFORM DECISION: the file's REQUIRES
// includes the substrate's NPU4000 pin, so it runs; the 50XX+
// sibling (REQUIRES NPU5010/6010 — the f8E4M3FN cases) does NOT run
// at the pin and is not ported. THE RECORDED FINDING:
// @DynamicSubtract uses mlir's `dense_resource` const form (the
// dialect_resources block) — the substrate's parser declines it; the
// case's own CHECKs expect the subtract to STAND (the dynamic-shape
// decline), so the finding is a parser gap, not a pass gap. Reason
// classes as in ie_canonicalize_table.rs; per-case classifications
// via ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_subtract.

pub(crate) static CONVERT_SUBTRACT_TO_ADD_TABLE: &[(&str, Status)] = &[
    (
        "convert_subtract_to_negative_add.mlir@SubtractIntInput",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractFP32InputAndNeedConvert2GroupConv",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithConstAtSecondInputDiffShapes",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithSplatConstAtFirstInputConvertToBias",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithNonSplatConstAtFirstInputConvertToBias",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithConstAtFirstInputNotConvertToBias",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithSplatConstFQAtFirstInputNotConvertToBias",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithSplatConstDiffFQRangAtFirstInputNotConvertToBias",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithConstInputsSameShapes",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@NotConvertSubtractWithInputNeedsBroadcast",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithActivationInputsSameShapes",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithFQConstInputsSameShape",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithFQConstInputsDiffShape",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@NotConvertSubtractWithFQActInputNeedsBroadcast",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@SubtractWithFQActInputsSameShape",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@NotConvertSubtractWithInputNeedsExpansion",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@ConvertSubtractIfChannelExpansionNotRequired",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@NotConvertSubtractIfChannelExpansionRequired",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@ConvertSubtractWithConstantMultiplyInput",
        Status::Pass,
    ),
    (
        "convert_subtract_to_negative_add.mlir@ConvertSubtractWithFQConstantMultiplyInput",
        Status::Pass,
    ),
    (
        // the split's func label never parses (the dense_resource
        // const sits INSIDE it) — the harness's split#N fallback key
        "convert_subtract_to_negative_add.mlir@split#21",
        // parser-gap: the dense_resource const form (the
        // dialect_resources block) — the case's own expected behavior
        // is the dynamic-shape decline (the subtract stands)
        Status::Finding("parser-gap:dense_resource const form"),
    ),
];
