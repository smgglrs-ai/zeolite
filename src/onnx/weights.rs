//! IR → NCE weight table: the bridge from the ONNX front-end to the DPU
//! codegen stage. Byte layout per docs/dpu-golden-decode.md ("The weight
//! table"):
//!
//! - Weight DATA in NCE order `[o][2y+x][i]` — position
//!   `p = (kh*kw*C_in)*o + (y*kw+x)*C_in + i` holds `W[o][i][y][x]` (the
//!   swizzle of the ONNX OIYX weight tensor), f16, zero-padded.
//! - KG descriptor table: `KG_COUNT` entries of 16 B
//!   `{u32 data_offset; u32 sparsity 0x00ffffff; f32 scale; u32 0}` —
//!   KG k covers output channel k and points at
//!   `KG_DATA_OFFSET + kg_slot*k` relative to the weight-table CMX base.
//! - In the golden blob both live in `buffer.Constant.0.constant` at
//!   +0x100 (KG table) and +0x200 (weight data); the DMA copies place
//!   them at 0x40218440 / 0x40218240 respectively.

use crate::onnx::ir::{ConvSpec, TensorData};

/// CMX offset of the conv weight-table base — the golden conv invariant's
/// `wt_offset` (decode doc CMX map: 0x40218000).
pub const WT_BASE_CMX: u32 = 0x18000;
/// KG data offsets are relative to WT_BASE_CMX; the golden weight data
/// lives at 0x40218240 → offset 0x240.
pub const KG_DATA_OFFSET: u32 = 0x240;
/// KG descriptor count: the NCE Z-padded output-channel count (decode
/// doc: "KGs 4..15 (the padded channels) read the zero tail" — the golden
/// 4-channel conv carries 16 KGs).
pub const KG_COUNT: usize = 16;
/// KG data slots are 32-B aligned (golden: 16 f16 weights = 32 B per KG).
const KG_SLOT_ALIGN: usize = 32;
/// The KG descriptor sparsity word (decode doc: "u32 0x00ffffff").
pub const KG_SPARSITY: u32 = 0x00ff_ffff;

pub struct NceWeightTable {
    /// `KG_COUNT` x 16 B descriptors: `{u32 offset; u32 sparsity; f32
    /// scale; u32 0}` (little-endian).
    pub kg_table: Vec<u8>,
    /// NCE-order `[o][yx][i]` f16 weight data, `KG_COUNT * kg_slot_bytes`
    /// long (real channels first, zero tail for the padded channels).
    pub swizzled_data: Vec<u8>,
    /// Per-KG data slot size in bytes (`= kg_table` offsets' stride).
    pub kg_slot_bytes: usize,
    /// Number of KG descriptors with real (non-zero-tail) data
    /// (`= out_channels`).
    pub real_kg_count: usize,
}

/// Round-to-nearest-even f32 → f16 bits (delegates to the workload path's
/// converter so front-end and blob emitter can never disagree).
fn f32_to_f16_bits(v: f32) -> u16 {
    crate::workload_dpu::f32_to_f16_bits_generic_pub(v)
}

#[derive(Debug, Clone, PartialEq)]
pub struct WeightError(pub String);

impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Build the NCE weight table (swizzled data + KG descriptors) for one
/// conv's weight tensor.
pub fn build_nce_weight_table(
    weights: &TensorData,
    conv: &ConvSpec,
) -> Result<NceWeightTable, WeightError> {
    let [out_c, in_c, kh, kw] = [
        conv.out_channels,
        conv.in_channels,
        conv.kernel[0],
        conv.kernel[1],
    ];
    let expect = (out_c * in_c * kh * kw) as usize;
    if weights.len() != expect {
        return Err(WeightError(format!(
            "weight tensor holds {} elements, conv spec says {}",
            weights.len(),
            expect
        )));
    }
    let elems_per_kg = (in_c * kh * kw) as usize;
    let slot_bytes = elems_per_kg * 2;
    let slot_bytes = slot_bytes.div_ceil(KG_SLOT_ALIGN) * KG_SLOT_ALIGN;
    let n_kg = KG_COUNT.max(out_c as usize);

    // Swizzle OIYX -> [o][yx][i]: position p = slot_elems*o +
    // (y*kw+x)*in_c + i holds W[o][i][y][x].
    let mut data = vec![0u8; n_kg * slot_bytes];
    let oi = |o: usize, i: usize, y: usize, x: usize| -> usize {
        ((o as i64 * in_c + i as i64) * kh + y as i64) as usize * kw as usize + x
    };
    for o in 0..out_c as usize {
        for y in 0..kh as usize {
            for x in 0..kw as usize {
                for i in 0..in_c as usize {
                    let p = (o * slot_bytes) / 2 + (y * kw as usize + x) * in_c as usize + i;
                    let bits = match weights {
                        TensorData::F16(v) => v[oi(o, i, y, x)],
                        TensorData::F32(v) => f32_to_f16_bits(v[oi(o, i, y, x)]),
                    };
                    data[2 * p..2 * p + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
    }

    // KG descriptors: offset = KG_DATA_OFFSET + slot_bytes*k (relative to
    // WT_BASE_CMX), sparsity 0x00ffffff, scale 1.0 (f16 weights; the PPE
    // scale is identity), reserved 0.
    let mut kg_table = vec![0u8; n_kg * 16];
    for k in 0..n_kg {
        let off = 16 * k;
        let data_offset: u32 = KG_DATA_OFFSET + (slot_bytes * k) as u32;
        kg_table[off..off + 4].copy_from_slice(&data_offset.to_le_bytes());
        kg_table[off + 4..off + 8].copy_from_slice(&KG_SPARSITY.to_le_bytes());
        kg_table[off + 8..off + 12].copy_from_slice(&1.0f32.to_le_bytes());
        kg_table[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
    }

    Ok(NceWeightTable {
        kg_table,
        swizzled_data: data,
        kg_slot_bytes: slot_bytes,
        real_kg_count: out_c as usize,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::ir::ElemType;

    const GOLDEN_CONV: &[u8] = include_bytes!("testdata/golden_conv.onnx");
    const SINGLE_CONV: &[u8] = include_bytes!("testdata/single_conv.onnx");

    fn ir_of(bytes: &[u8]) -> crate::onnx::ir::ModelIr {
        crate::onnx::parse_onnx_model(bytes).unwrap()
    }

    // THE byte-exact gate: the ONNX-parsed golden weights must reproduce
    // the golden blob's weight bytes — both the KG table (+0x100) and the
    // swizzled weight data (+0x200 of buffer.Constant.0.constant, whose
    // bytes are pinned in workload_dpu against the hardware-validated
    // golden blob).
    #[test]
    fn golden_weight_table_byte_exact() {
        let ir = ir_of(GOLDEN_CONV);
        let conv = &ir.convs[0];
        let w = ir.tensor(&conv.weights).unwrap();
        let t = build_nce_weight_table(&w.data, conv).unwrap();

        let golden_const = crate::workload_dpu::build_constant_data();
        assert_eq!(t.kg_table.as_slice(), &golden_const[0x100..0x200]);
        assert_eq!(t.swizzled_data.as_slice(), &golden_const[0x200..0x400]);

        // Independent pins straight from docs/dpu-golden-decode.md (not
        // routed through build_constant_data):
        // KG[0]: offset 0x240, sparsity 0x00ffffff, scale 1.0, 0.
        assert_eq!(
            u32::from_le_bytes(t.kg_table[0..4].try_into().unwrap()),
            0x240
        );
        assert_eq!(
            u32::from_le_bytes(t.kg_table[4..8].try_into().unwrap()),
            0x00ff_ffff
        );
        assert_eq!(t.kg_table[8..12], 1.0f32.to_le_bytes());
        assert_eq!(t.kg_table[12..16], [0, 0, 0, 0]);
        // KG[1] at 0x260, KG[15] at 0x420 (the zero tail's last slot).
        assert_eq!(
            u32::from_le_bytes(t.kg_table[16..20].try_into().unwrap()),
            0x260
        );
        assert_eq!(
            u32::from_le_bytes(t.kg_table[15 * 16..15 * 16 + 4].try_into().unwrap()),
            0x420
        );
        // Weight data: 512 B, position p = 16*o + 4*(2y+x) + i holds
        // W[o][i][y][x] = o*16 + i*4 + y*2 + x. The first 32 B (KG[0])
        // hold [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15] as f16.
        let expect: Vec<u16> = [0u16, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
            .iter()
            .map(|&v| crate::workload_dpu::f32_to_f16_bits_pub(v as f32))
            .collect();
        let got: Vec<u16> = (0..16usize)
            .map(|p| u16::from_le_bytes(t.swizzled_data[2 * p..2 * p + 2].try_into().unwrap()))
            .collect();
        assert_eq!(got, expect);
        // The zero pad tail: KGs 4..15 are all zero.
        assert!(t.swizzled_data[4 * 32..].iter().all(|&b| b == 0));
        assert_eq!(t.swizzled_data.len(), 512);
        assert_eq!(t.kg_slot_bytes, 32);
        assert_eq!(t.real_kg_count, 4);
    }

    // f32 weights route through the round-to-nearest-even converter and
    // land in the same swizzled positions.
    #[test]
    fn f32_weights_swizzle() {
        let ir = ir_of(SINGLE_CONV);
        let conv = &ir.convs[0];
        let w = ir.tensor(&conv.weights).unwrap();
        assert_eq!(w.elem, ElemType::F32);
        let t = build_nce_weight_table(&w.data, conv).unwrap();
        assert_eq!(t.kg_slot_bytes, 32);
        // W[o][i][y][x] = o*16+i*4+y*2+x; NCE position of (o=1, y=1, x=0,
        // i=2) = 16*1 + 4*2 + 2 = 26.
        let bits = u16::from_le_bytes(t.swizzled_data[52..54].try_into().unwrap());
        let expect =
            crate::workload_dpu::f32_to_f16_bits_generic_pub((1 * 16 + 2 * 4 + 1 * 2 + 0) as f32);
        assert_eq!(bits, expect);
        // Negative / fractional values survive the f16 conversion.
        // Conv [o=2, i=2, kh=1, kw=2] (8 elements, OIYX flat order
        // (o,i,x)): within a KG, p = x*2 + i (i innermost), so slot 0
        // reads [-1.5, 300.0, 0.25, -0.0] and slot 1 (o=1)
        // [2.0, 0.125, -7.5, 64.0].
        let data = TensorData::F32(vec![-1.5, 0.25, 300.0, -0.0, 2.0, -7.5, 0.125, 64.0]);
        let conv = ConvSpec {
            input: "x".into(),
            output: "y".into(),
            weights: "w".into(),
            bias: None,
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
            group: 1,
            auto_pad: crate::onnx::ir::AutoPad::NotSet,
            in_channels: 2,
            out_channels: 2,
            kernel: [1, 2],
        };
        let t = build_nce_weight_table(&data, &conv).unwrap();
        // Slot 0 (o=0) = f16 positions 0..4; slot 1 (o=1) starts at
        // position kg_slot_bytes/2 = 16.
        let got: Vec<u16> = (0..4usize)
            .chain(16..20usize)
            .map(|p| u16::from_le_bytes(t.swizzled_data[2 * p..2 * p + 2].try_into().unwrap()))
            .collect();
        let expect: Vec<u16> = [-1.5f32, 300.0, 0.25, -0.0, 2.0, 0.125, -7.5, 64.0]
            .iter()
            .map(|&v| crate::workload_dpu::f32_to_f16_bits_generic_pub(v))
            .collect();
        assert_eq!(got, expect);
    }

    // Larger conv: 8 input channels x 3x3 kernel = 72 f16 = 144 B ->
    // slot rounds up to 160 B.
    #[test]
    fn kg_slot_rounding() {
        let conv = ConvSpec {
            input: "x".into(),
            output: "y".into(),
            weights: "w".into(),
            bias: None,
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
            group: 1,
            auto_pad: crate::onnx::ir::AutoPad::NotSet,
            in_channels: 8,
            out_channels: 4,
            kernel: [3, 3],
        };
        let data = TensorData::F16(vec![0u16; 4 * 8 * 3 * 3]);
        let t = build_nce_weight_table(&data, &conv).unwrap();
        assert_eq!(t.kg_slot_bytes, 160);
        assert_eq!(t.swizzled_data.len(), 16 * 160);
        // KG[1] data offset strides by the slot size.
        assert_eq!(
            u32::from_le_bytes(t.kg_table[16..20].try_into().unwrap()),
            KG_DATA_OFFSET + 160
        );
        // Element count mismatch is rejected.
        let bad = TensorData::F16(vec![0u16; 7]);
        assert!(build_nce_weight_table(&bad, &conv).is_err());
    }
}
