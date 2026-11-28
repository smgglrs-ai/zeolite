//! ONNX front-end for the zeolite model compiler: the path from a real
//! ONNX model file to the NPU workload inputs. Scope of this stage: a
//! LINEAR CHAIN of Conv operators (plus Identity pass-throughs and a
//! Relu folded into its producing Conv as a PPE post-op) —
//! `lower_model` walks the chain input->output and rejects every
//! branching structure with a named error, so a model that produces IR
//! is one the codegen can emit as chained DPU tasks.
//!
//! Pipeline: `parse_onnx_model` = pb.rs (wire format) → proto.rs
//! (onnx.proto3 subset, unknown fields REJECTED) → ir.rs (typed, checked
//! IR with the chain walk). Shape inference through the chain in
//! infer.rs; the codegen bridge (NCE weight swizzle + KG descriptors)
//! in weights.rs.

pub mod compile;
pub mod infer;
pub mod inspect;
pub mod ir;
pub mod pb;
pub mod proto;
pub mod weights;

pub use ir::{AutoPad, ConvSpec, ElemType, ModelIr, Tensor, TensorData, TensorIr};
pub use proto::OnnxError;

/// Parse an ONNX model file's bytes and lower it to the compiler IR.
/// This is the entry point the codegen stage consumes.
pub fn parse_onnx_model(bytes: &[u8]) -> Result<ModelIr, OnnxError> {
    let model = proto::parse_model(bytes)?;
    ir::lower_model(&model)
}

#[cfg(test)]
mod tests {
    const GOLDEN_CONV: &[u8] = include_bytes!("testdata/golden_conv.onnx");
    const SINGLE_CONV: &[u8] = include_bytes!("testdata/single_conv.onnx");
    const CORRUPT: &[u8] = include_bytes!("testdata/corrupt.onnx");
    const MATMUL: &[u8] = include_bytes!("testdata/matmul.onnx");

    #[test]
    fn all_fixtures_parse() {
        for (name, bytes) in [
            ("golden_conv.onnx", GOLDEN_CONV),
            ("single_conv.onnx", SINGLE_CONV),
        ] {
            let ir = super::parse_onnx_model(bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(ir.convs.len(), 1, "{name}");
        }
    }

    #[test]
    fn corrupt_file_rejected() {
        let err = super::parse_onnx_model(CORRUPT).unwrap_err();
        assert!(err.message.contains("exceeds remaining buffer"), "{err}");
    }

    #[test]
    fn unsupported_op_rejected() {
        let err = super::parse_onnx_model(MATMUL).unwrap_err();
        assert!(err.message.contains("MatMul"), "{err}");
        assert!(err.message.contains("outside the classifier head"), "{err}");
    }

    #[test]
    fn empty_input_rejected() {
        let err = super::parse_onnx_model(&[]).unwrap_err();
        assert!(err.message.contains("graph"), "{err}");
    }
}
