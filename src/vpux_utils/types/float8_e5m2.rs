//! core/type/float8_e5m2.{hpp,cpp} (float8_e5m2.cpp:19-96).
//!
//! f8e5m2: 1 sign, 5 exp (bias 15), 2 mantissa; HAS infinity. Conversion
//! is f32 -> f16 -> round-to-nearest-even on the f16 mantissa -> top byte.

use crate::vpux_utils::types::float16::Float16;

const BYTE_SHIFT: u8 = 8;
const F8E5M2_E_SIZE: u8 = 5;
pub const F8E5M2_E_MASK: u8 = 0x7C;
const F8E5M2_M_SIZE: u8 = 2;
pub const F8E5M2_M_MASK: u8 = 0x03;

/// float8_e5m2.cpp:38-73 — emulate_f8e5m2_on_fp16.
pub fn emulate_f8e5m2_on_fp16(arg_f: &[Float16], out_f: &mut [Float16]) {
    const EXP_BITS: u16 = 5;
    const MBITS: u16 = 8;
    const NON_MANT_BITS: u16 = EXP_BITS + 1;
    const LSHIFT: u16 = 10 - (MBITS - NON_MANT_BITS);
    const MASK_MANT: u16 = 0xFFFF << LSHIFT;
    const GRS_BITMASK: u16 = 0x00FF;
    const RNE_TIE: u16 = 0x0180;
    const FP16_INF: u16 = 0x7C00;

    for i in 0..arg_f.len() {
        let mut val_bit_repr = arg_f[i].to_bits();
        let can_round = (val_bit_repr & 0x7F00) < 0x7B00;
        let is_naninf = (val_bit_repr & FP16_INF) == FP16_INF;
        let rnmask = val_bit_repr & GRS_BITMASK;
        let rnmask_tie = val_bit_repr & RNE_TIE;

        if !is_naninf && can_round {
            // round to nearest even
            let round_up = (rnmask > 0x0080) || (rnmask_tie == RNE_TIE);
            val_bit_repr += (round_up as u16) << LSHIFT;
        }
        val_bit_repr &= MASK_MANT; // truncation
        out_f[i] = Float16::from_bits(val_bit_repr);
    }
}

/// float8_e5m2.cpp:75-78 — f32 -> f8e5m2 bits (via f16 + in-place RNE
/// emulation on a single element).
pub fn f32_to_f8e5m2_bits(value: f32) -> u8 {
    let f16 = Float16::from_f32(value);
    let mut out = [Float16::default()];
    emulate_f8e5m2_on_fp16(std::slice::from_ref(&f16), &mut out);
    (out[0].to_bits() >> BYTE_SHIFT) as u8
}

/// float8_e5m2.hpp — class float8_e5m2 (1 byte).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Float8E5M2 {
    value: u8,
}

impl Float8E5M2 {
    pub const fn from_bits(bits: u8) -> Self {
        Float8E5M2 { value: bits }
    }

    /// float8_e5m2.cpp:79-83 — field ctor.
    pub fn from_fields(sign: u32, biased_exponent: u32, fraction: u32) -> Self {
        Float8E5M2 {
            value: (((sign & 0x01) << (F8E5M2_E_SIZE + F8E5M2_M_SIZE))
                | ((biased_exponent & ((F8E5M2_E_MASK >> F8E5M2_M_SIZE) as u32)) << F8E5M2_M_SIZE)
                | (fraction & F8E5M2_M_MASK as u32)) as u8,
        }
    }

    /// float8_e5m2.cpp:84
    pub fn from_f32(value: f32) -> Self {
        Float8E5M2 {
            value: f32_to_f8e5m2_bits(value),
        }
    }

    /// float8_e5m2.cpp:90-92 — operator float(): widen to f16, then f32.
    pub fn to_f32(self) -> f32 {
        Float16::from_bits(((self.value as u16) << BYTE_SHIFT)).to_f32()
    }

    /// float8_e5m2.cpp:94-96
    pub fn to_bits(self) -> u8 {
        self.value
    }

    /// float8_e5m2.cpp:86-88
    pub fn size(self) -> usize {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_encodings() {
        assert_eq!(Float8E5M2::from_f32(0.0).to_bits(), 0x00);
        assert_eq!(Float8E5M2::from_f32(1.0).to_bits(), 0x3C);
        assert_eq!(Float8E5M2::from_f32(2.0).to_bits(), 0x40);
        assert_eq!(Float8E5M2::from_f32(-2.0).to_bits(), 0xC0);
        assert_eq!(Float8E5M2::from_f32(57344.0).to_bits(), 0x7B); // max finite
        assert_eq!(Float8E5M2::from_f32(f32::INFINITY).to_bits(), 0x7C); // inf exists here
        assert_eq!(Float8E5M2::from_f32(f32::NEG_INFINITY).to_bits(), 0xFC);
    }

    #[test]
    fn roundtrip_representable() {
        for bits in [0x00u8, 0x01, 0x3C, 0x40, 0x7B, 0x7C, 0xC0] {
            let v = Float8E5M2::from_bits(bits).to_f32();
            if v.is_finite() {
                assert_eq!(Float8E5M2::from_f32(v).to_bits(), bits, "bits {:#x}", bits);
            }
        }
    }

    #[test]
    fn size_is_one_byte() {
        assert_eq!(std::mem::size_of::<Float8E5M2>(), 1);
    }
}
