// The status table for the reassociate-multiply family. Source:
// npu_compiler/tests/lit/NPU/dialect/IE/passes/reassociate_multiply.mlir
// — copied VERBATIM (expectations = the reference's own CHECK lines).
// THE PLATFORM DECISION: the file's REQUIRES includes the substrate's
// NPU4000 pin, so it runs. THE LIT-COVERAGE VERDICT: 9 cases — the 3
// conversions (@ReassociateMultiply, @ReassociateMultiplyDynamicShape,
// plus the fp16-guard decline class) and the 6 declines (same-size,
// post-op, no-broadcast, multi-use, too-big-output x2, the FP16
// fused-scale guard). The dynamic case exercises getBoundedShape (the
// bounded-tensor bounds the size compare reads). Reason classes as in
// ie_canonicalize_table.rs; per-case classifications via
// ZEOLITE_LIT_REPORT=1 cargo test --test vpux_lit_check --
// reassociate_multiply.

pub(crate) static REASSOCIATE_MULTIPLY_TABLE: &[(&str, Status)] = &[
    (
        "reassociate_multiply.mlir@ReassociateMultiply",
        Status::Pass,
    ),
    (
        "reassociate_multiply.mlir@NotReassociateMultiplySameInputSize",
        Status::Pass,
    ),
    (
        "reassociate_multiply.mlir@NotReassociateMultiplyWithPostOp",
        Status::Pass,
    ),
    (
        "reassociate_multiply.mlir@NotReassociateMultiplyCanNotBroadcast",
        Status::Pass,
    ),
    (
        "reassociate_multiply.mlir@NotReassociateMultiplyMultiUses",
        Status::Pass,
    ),
    (
        "reassociate_multiply.mlir@NotReassociateMultiplyForTooBigOutput",
        Status::Pass,
    ),
    (
        "reassociate_multiply.mlir@NotReassociateMultiplyForTooBigOutputInputBroadcasted",
        Status::Pass,
    ),
    (
        "reassociate_multiply.mlir@ReassociateMultiplyDynamicShape",
        Status::Pass,
    ),
    (
        "reassociate_multiply.mlir@NotReassociateMultiplyScaleExceedsFP16",
        Status::Pass,
    ),
];
