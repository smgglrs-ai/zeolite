//! Conv output-shape inference (ONNX spec, onnx/docs/Operators.md#Conv).
//! 2-D NCHW only — the NCE codegen contract.

use crate::onnx::ir::{AutoPad, ConvSpec};

#[derive(Debug, Clone, PartialEq)]
pub struct InferError(pub String);

impl std::fmt::Display for InferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

pub type InferResult<T> = Result<T, InferError>;

fn err<T>(msg: String) -> InferResult<T> {
    Err(InferError(msg))
}

/// Effective (dilated) kernel extent along one spatial axis.
fn effective_kernel(k: i64, d: i64) -> i64 {
    (k - 1) * d + 1
}

/// Output extent along one spatial axis for explicit pads (NOTSET/VALID —
/// VALID means zero pads).
fn out_extent(
    input: i64,
    eff_k: i64,
    pad_begin: i64,
    pad_end: i64,
    stride: i64,
) -> InferResult<i64> {
    let span = input + pad_begin + pad_end - eff_k;
    if span < 0 {
        return err(format!(
            "spatial extent {input} + pads {pad_begin}+{pad_end} smaller than \
             effective kernel {eff_k}"
        ));
    }
    Ok(span / stride + 1)
}

/// The pads actually applied for an auto_pad mode: returns per-axis
/// `[begin, end]` pairs (`p[0]` = h, `p[1]` = w). SAME_* derives pads so
/// the output is ceil(input/stride); the odd remainder goes to the end
/// (SAME_UPPER) or the begin (SAME_LOWER).
pub fn effective_pads(
    input: [i64; 2],
    kernel: [i64; 2],
    strides: [i64; 2],
    dilations: [i64; 2],
    auto_pad: AutoPad,
    explicit_pads: [i64; 4],
) -> InferResult<[[i64; 2]; 2]> {
    match auto_pad {
        // ONNX pads order is [begin_h, begin_w, end_h, end_w].
        AutoPad::NotSet => Ok([
            [explicit_pads[0], explicit_pads[2]],
            [explicit_pads[1], explicit_pads[3]],
        ]),
        AutoPad::Valid => Ok([[0, 0], [0, 0]]),
        AutoPad::SameUpper | AutoPad::SameLower => {
            let mut pads = [[0i64; 2]; 2];
            for a in 0..2 {
                let out = (input[a] + strides[a] - 1) / strides[a];
                let eff_k = effective_kernel(kernel[a], dilations[a]);
                let needed = ((out - 1) * strides[a] + eff_k - input[a]).max(0);
                let extra = needed % 2;
                if auto_pad == AutoPad::SameUpper {
                    pads[a] = [needed / 2, needed / 2 + extra];
                } else {
                    pads[a] = [needed / 2 + extra, needed / 2];
                }
            }
            Ok(pads)
        }
    }
}

/// Spatial output extents (h, w) of a conv.
pub fn conv_output_spatial(
    input: [i64; 2],
    kernel: [i64; 2],
    pads: [i64; 4],
    strides: [i64; 2],
    dilations: [i64; 2],
    auto_pad: AutoPad,
) -> InferResult<[i64; 2]> {
    let p = effective_pads(input, kernel, strides, dilations, auto_pad, pads)?;
    let mut out = [0i64; 2];
    for a in 0..2 {
        let eff_k = effective_kernel(kernel[a], dilations[a]);
        out[a] = out_extent(input[a], eff_k, p[a][0], p[a][1], strides[a])?;
    }
    Ok(out)
}

/// Full NCHW output shape of a ConvSpec applied to the given NCHW input
/// dims (validated by the IR builder to be rank 4).
pub fn conv_output_shape(conv: &ConvSpec, input_dims: &[i64]) -> InferResult<Vec<i64>> {
    if input_dims.len() != 4 {
        return err(format!(
            "conv input must be NCHW rank 4, got rank {}",
            input_dims.len()
        ));
    }
    if input_dims[1] != conv.in_channels {
        return err(format!(
            "conv expects {} input channels, input has {}",
            conv.in_channels, input_dims[1]
        ));
    }
    let spatial = conv_output_spatial(
        [input_dims[2], input_dims[3]],
        conv.kernel,
        conv.pads,
        conv.strides,
        conv.dilations,
        conv.auto_pad,
    )?;
    Ok(vec![
        input_dims[0],
        conv.out_channels,
        spatial[0],
        spatial[1],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(pads: [i64; 4], strides: [i64; 2], dilations: [i64; 2], auto_pad: AutoPad) -> ConvSpec {
        ConvSpec {
            input: "x".into(),
            output: "y".into(),
            weights: "w".into(),
            bias: None,
            pads,
            strides,
            dilations,
            group: 1,
            auto_pad,
            in_channels: 4,
            out_channels: 4,
            kernel: [2, 2],
            post_relu: false,
            pool: None,
        }
    }

    #[test]
    fn table_basic() {
        // (in, k, pads, strides, dilations) -> out
        let cases: &[(i64, i64, [i64; 4], i64, i64, i64)] = &[
            (8, 2, [0, 0, 0, 0], 1, 1, 7), // plain
            (8, 2, [0, 0, 0, 0], 2, 1, 4), // stride 2
            (8, 2, [1, 1, 1, 1], 1, 1, 9), // symmetric pad
            (8, 2, [0, 0, 1, 1], 2, 1, 4), // (8+1-2)/2+1 = 4
            (7, 2, [0, 0, 0, 0], 3, 1, 2), // (7-2)/3+1 = 2
            (8, 3, [0, 0, 0, 0], 1, 2, 4), // dilation: eff_k 5 -> 8-5+1 = 4
            (9, 3, [0, 0, 0, 0], 1, 1, 7), // 3x3 classic
            (2, 2, [0, 0, 0, 0], 1, 1, 1), // golden conv: 2x2 in, 2x2 k
            (8, 1, [0, 0, 0, 0], 1, 1, 8), // 1x1 identity extent
        ];
        for &(inp, k, pads, s, d, expect) in cases {
            let out =
                conv_output_spatial([inp, inp], [k, k], pads, [s, s], [d, d], AutoPad::NotSet)
                    .unwrap();
            assert_eq!(out, [expect, expect], "in={inp} k={k} s={s} d={d}");
        }
    }

    #[test]
    fn asymmetric_pads() {
        // pads [begin_h, begin_w, end_h, end_w] = [1, 0, 2, 0]: h gets
        // 8+1+2-2+1 = 10, w stays 8-2+1 = 7.
        let out = conv_output_spatial(
            [8, 8],
            [2, 2],
            [1, 0, 2, 0],
            [1, 1],
            [1, 1],
            AutoPad::NotSet,
        )
        .unwrap();
        assert_eq!(out, [10, 7]);
    }

    #[test]
    fn auto_pad_modes() {
        // SAME, in=8 s=2 k=2: out=4, needed = 3*2+2-8 = 0.
        let p = effective_pads(
            [8, 8],
            [2, 2],
            [2, 2],
            [1, 1],
            AutoPad::SameUpper,
            [9, 9, 9, 9],
        )
        .unwrap();
        assert_eq!(p, [[0, 0], [0, 0]]);
        // SAME, in=8 s=2 k=3: out=4, needed = 3*2+3-8 = 1 -> extra at end
        // (UPPER) or begin (LOWER).
        let p = effective_pads(
            [8, 8],
            [3, 3],
            [2, 2],
            [1, 1],
            AutoPad::SameUpper,
            [0, 0, 0, 0],
        )
        .unwrap();
        assert_eq!(p, [[0, 1], [0, 1]]);
        let p = effective_pads(
            [8, 8],
            [3, 3],
            [2, 2],
            [1, 1],
            AutoPad::SameLower,
            [0, 0, 0, 0],
        )
        .unwrap();
        assert_eq!(p, [[1, 0], [1, 0]]);
        // SAME with odd total: in=7 s=1 k=2: out=7, needed=1 -> UPPER end.
        let p = effective_pads(
            [7, 7],
            [2, 2],
            [1, 1],
            [1, 1],
            AutoPad::SameUpper,
            [0, 0, 0, 0],
        )
        .unwrap();
        assert_eq!(p, [[0, 1], [0, 1]]);
        // VALID ignores explicit pads.
        let out = conv_output_spatial([8, 8], [2, 2], [5, 5, 5, 5], [1, 1], [1, 1], AutoPad::Valid)
            .unwrap();
        assert_eq!(out, [7, 7]);
    }

    #[test]
    fn same_output_is_ceil_div() {
        for (inp, s) in [(7i64, 2i64), (8, 2), (9, 2), (5, 3)] {
            let out = conv_output_spatial(
                [inp, inp],
                [3, 3],
                [0, 0, 0, 0],
                [s, s],
                [1, 1],
                AutoPad::SameUpper,
            )
            .unwrap();
            assert_eq!(out[0], (inp + s - 1) / s, "in={inp} s={s}");
        }
    }

    #[test]
    fn kernel_larger_than_input_rejected() {
        let e = conv_output_spatial(
            [2, 2],
            [3, 3],
            [0, 0, 0, 0],
            [1, 1],
            [1, 1],
            AutoPad::NotSet,
        )
        .unwrap_err();
        assert!(e.0.contains("smaller than"), "{}", e.0);
    }

    #[test]
    fn full_shape_nchw() {
        let c = spec([0, 0, 1, 1], [2, 2], [1, 1], AutoPad::NotSet);
        assert_eq!(
            conv_output_shape(&c, &[1, 4, 8, 8]).unwrap(),
            vec![1, 4, 4, 4]
        );
        // batch and channels flow through (2x2 kernel shrinks each
        // spatial extent by 1).
        let c = spec([0, 0, 0, 0], [1, 1], [1, 1], AutoPad::NotSet);
        assert_eq!(
            conv_output_shape(&c, &[3, 4, 5, 6]).unwrap(),
            vec![3, 4, 4, 5]
        );
        // channel mismatch rejected.
        let e = conv_output_shape(&c, &[1, 8, 5, 6]).unwrap_err();
        assert!(e.0.contains("channels"), "{}", e.0);
    }

    #[test]
    fn golden_conv_shape() {
        // The golden network: input [1,4,2,2], 2x2 conv, no pads ->
        // [1,4,1,1].
        let c = spec([0, 0, 0, 0], [1, 1], [1, 1], AutoPad::NotSet);
        assert_eq!(
            conv_output_shape(&c, &[1, 4, 2, 2]).unwrap(),
            vec![1, 4, 1, 1]
        );
    }
}
