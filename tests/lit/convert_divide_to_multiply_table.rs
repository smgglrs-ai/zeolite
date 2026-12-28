// The status table for the convert-divide-to-multiply family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/
// convert_divide_to_multiply.mlir — copied VERBATIM (expectations =
// the reference's own CHECK lines; the RUN line is
// `--convert-divide-to-multiply --canonicalize`, so the family gate
// runs the pass + the CanonicalizerPass — the canonicalizer's
// OperationFolder const CSE/hoist owns the CHECK-DAG const blocks).
// THE PLATFORM DECISION: the file's REQUIRES includes the substrate's
// NPU4000 pin, so it runs; the 37XX sibling (its arch37xx
// size-ratio threshold arm) does not and is not ported. Reason
// classes as in ie_canonicalize_table.rs; per-case classifications
// via ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// convert_divide.

pub(crate) static CONVERT_DIVIDE_TO_MULTIPLY_TABLE: &[(&str, Status)] = &[
    (
        "convert_divide_to_multiply.mlir@DoNotConvertIntegerDivide",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@DoNotConvertConstDividend",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertConstDivisor",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertConstDivisor_NonScalar",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertMultipleDivideOps",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertMultipleDivideOps_NotSecondInput",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertNotOnlyDivideUsers",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertDivideWithConstQuantizedDivisor",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertDivideWithConstDequantizedDivisor",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@DoNotConvertDivideWithConstDequantizedDivisorI4",
        Status::Pass,
    ),
    (
        // the split's func label never parses (the f8 quant alias sits
        // INSIDE its first const) — the harness's split#N fallback key
        "convert_divide_to_multiply.mlir@split#10",
        // parser-gap: the f8E4M3FN quant storage type (the
        // !quant.uniform<f8E4M3FN:f16, ...> element alias) — the
        // substrate's ElemType has no f8 storage class. The case's own
        // expected behavior is the storage-type DECLINE (the Divide
        // stands), so the finding is a parser gap, not a pass gap
        Status::Finding("parser-gap:f8E4M3FN quant storage type"),
    ),
    (
        "convert_divide_to_multiply.mlir@DoNotConvertDivideWithConstDequantizedDivisorPerAxisQuant",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertMultipleDivideOpsWithConstQuantizedDivisor",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertMultipleDivideOpsWithConstDequantizedDivisor",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertMultipleDivideOpsWithConstQuantizedDivisor_NotOnlyDivideUsers",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertMultipleDivideOpsWithConstDequantizedDivisor_NotOnlyDivideUsers",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertMultipleDivideOpsWithQuantizedDivisor_NotSecondInput",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertMultipleDivideOpsWithDequantizedDivisor_NotSecondInput",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@NonConstDivisorConvert",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@NotConvertForDividendIsSmall",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@ConvertWhenDivisorNeedsBroadcast",
        Status::Pass,
    ),
    (
        "convert_divide_to_multiply.mlir@NotConvertDynamicDivideToMultiply",
        Status::Pass,
    ),
];
