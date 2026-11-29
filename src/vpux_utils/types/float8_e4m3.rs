//! core/type/float8_e4m3.{hpp,cpp} (float8_e4m3.cpp:19-150).
//!
//! f8e4m3: 1 sign, 4 exp (bias 7), 3 mantissa; NO infinity — overflow
//! saturates to NaN (0x7F).

use crate::vpux_utils::types::float16::Float16;

// float8_e4m3.cpp:29-36
pub const F8E4M3_S_MASK: u8 = 0x80;
pub const F8E4M3_E_SIZE: u8 = 4;
pub const F8E4M3_E_MASK: u8 = 0x78;
pub const F8E4M3_E_BIAS: u8 = 7;
pub const F8E4M3_E_MAX: u8 = 0x0F;
pub const F8E4M3_M_SIZE: u8 = 3;
pub const F8E4M3_M_MASK: u8 = 0x07;

/// float8_e4m3.cpp:23-26 — the f8 -> f32 LUT (index = bits & 0x7F).
static F8_TO_FLOAT_LUT: [f32; 128] = [
    0.0,
    0.001953125,
    0.00390625,
    0.005859375,
    0.0078125,
    0.009765625,
    0.01171875,
    0.013671875,
    0.015625,
    0.017578125,
    0.01953125,
    0.021484375,
    0.0234375,
    0.025390625,
    0.02734375,
    0.029296875,
    0.03125,
    0.03515625,
    0.0390625,
    0.04296875,
    0.046875,
    0.05078125,
    0.0546875,
    0.05859375,
    0.0625,
    0.0703125,
    0.078125,
    0.0859375,
    0.09375,
    0.1015625,
    0.109375,
    0.1171875,
    0.125,
    0.140625,
    0.15625,
    0.171875,
    0.1875,
    0.203125,
    0.21875,
    0.234375,
    0.25,
    0.28125,
    0.3125,
    0.34375,
    0.375,
    0.40625,
    0.4375,
    0.46875,
    0.5,
    0.5625,
    0.625,
    0.6875,
    0.75,
    0.8125,
    0.875,
    0.9375,
    1.0,
    1.125,
    1.25,
    1.375,
    1.5,
    1.625,
    1.75,
    1.875,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
    3.25,
    3.5,
    3.75,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0,
    6.5,
    7.0,
    7.5,
    8.0,
    9.0,
    10.0,
    11.0,
    12.0,
    13.0,
    14.0,
    15.0,
    16.0,
    18.0,
    20.0,
    22.0,
    24.0,
    26.0,
    28.0,
    30.0,
    32.0,
    36.0,
    40.0,
    44.0,
    48.0,
    52.0,
    56.0,
    60.0,
    64.0,
    72.0,
    80.0,
    88.0,
    96.0,
    104.0,
    112.0,
    120.0,
    128.0,
    144.0,
    160.0,
    176.0,
    192.0,
    208.0,
    224.0,
    240.0,
    256.0,
    288.0,
    320.0,
    352.0,
    384.0,
    416.0,
    448.0,
    f32::NAN,
];

/// float8_e4m3.hpp — class float8_e4m3 (1 byte, static_asserts at
/// float8_e4m3.cpp:23-26).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Float8E4M3 {
    value: u8,
}

impl Float8E4M3 {
    pub const fn from_bits(bits: u8) -> Self {
        Float8E4M3 { value: bits }
    }

    /// float8_e4m3.cpp:128-130 — field-wise ctor.
    pub fn from_fields(sign: u32, biased_exponent: u32, fraction: u32) -> Self {
        Float8E4M3 {
            value: (((sign & 0x01) << (F8E4M3_E_SIZE + F8E4M3_M_SIZE))
                | ((biased_exponent & ((F8E4M3_E_MASK >> F8E4M3_M_SIZE) as u32)) << F8E4M3_M_SIZE)
                | (fraction & F8E4M3_M_MASK as u32)) as u8,
        }
    }

    /// float8_e4m3.cpp:138-139 — from float (via f16).
    pub fn from_f32(value: f32) -> Self {
        Float8E4M3 {
            value: f16_to_f8e4m3_bits(Float16::from_f32(value)),
        }
    }

    /// float8_e4m3.cpp:141-145 — operator float() via the LUT.
    pub fn to_f32(self) -> f32 {
        let mut converted =
            F8_TO_FLOAT_LUT[(self.value & (F8E4M3_E_MASK | F8E4M3_M_MASK)) as usize].to_bits();
        converted |= ((self.value & F8E4M3_S_MASK) as u32) << 24;
        f32::from_bits(converted)
    }

    /// float8_e4m3.cpp:147-149
    pub fn to_bits(self) -> u8 {
        self.value
    }
}

/// float8_e4m3.cpp:50-125 — f16 -> f8e4m3 bits (rounding included).
pub fn f16_to_f8e4m3_bits(value: Float16) -> u8 {
    const F16_S_MASK: u16 = 0x8000;
    const F16_E_MASK: u16 = 0x7C00;
    const F16_E_BIAS: u16 = 15;
    const F16_E_SIZE: u16 = 5;
    const F16_M_MASK: u16 = 0x03FF;
    const F16_M_SIZE: u16 = 10;

    const BYTE_SHIFT: u8 = 8;
    const F8_E_MASK: u16 = (F8E4M3_E_MASK as u16) << BYTE_SHIFT; // 0x7800
    const F8_M_MASK: u16 = (F8E4M3_M_MASK as u16) << BYTE_SHIFT; // 0x0700
    const F8_M_HIDDEN_ONE_MASK: u16 = 0x0800;

    const ROUND_HALF: u16 = 0x01FF;
    const ROUND_NORM: u16 = 0x007F;
    const ROUND_EVEN: u16 = 0x0080;
    const ROUND_ODD: u16 = 0x0180;

    const F8_E_SUBNORMAL_MIN: i16 = -10;

    let input = value.to_bits();
    let mut f8_bits = ((input & F16_S_MASK) >> BYTE_SHIFT) as u8;
    let f16_e_field = input & F16_E_MASK;

    if f16_e_field == F16_E_MASK {
        // f16 Inf/NaN -> f8 NaN (no infinity in this type)
        f8_bits |= F8E4M3_E_MASK | F8E4M3_M_MASK;
    } else if f16_e_field != 0 {
        let mut f8_biased_exp: i16 =
            ((f16_e_field >> F16_M_SIZE) as i16) - (F16_E_BIAS as i16 - F8E4M3_E_BIAS as i16);
        let mut fractional: u16 = (input & F16_M_MASK) << (F16_E_SIZE - F8E4M3_E_SIZE as u16);

        if f8_biased_exp >= 0 {
            if (fractional & ROUND_HALF) == ROUND_ODD || (fractional & ROUND_NORM) != 0 {
                fractional += ROUND_EVEN;
                if fractional & F8_E_MASK != 0 {
                    fractional &= F8_E_MASK;
                    f8_biased_exp += 1;
                }
            }
            fractional &= F8_M_MASK;
        }

        if f8_biased_exp > F8E4M3_E_MAX as i16 {
            // Use NAN as this type has no infinity
            f8_bits |= F8E4M3_E_MASK | F8E4M3_M_MASK;
        } else if f8_biased_exp > 0 {
            f8_bits |= ((f8_biased_exp as u8) << F8E4M3_M_SIZE) | (fractional >> BYTE_SHIFT) as u8;
        } else {
            // Restore the hidden 1 for subnormal calculation
            fractional = F8_M_HIDDEN_ONE_MASK
                | ((input & F16_M_MASK) << (F16_E_SIZE - F8E4M3_E_SIZE as u16));
            let f8_exp: i16 = f8_biased_exp - F8E4M3_E_BIAS as i16;
            let shift: i16 = 1 - f8_exp;
            let sticky_mask: i16 = if f8_exp < F8_E_SUBNORMAL_MIN {
                0
            } else {
                (1 << shift) - 1
            };
            let sticky: u16 = if (fractional as i16 & sticky_mask) != 0 {
                1
            } else {
                0
            };

            fractional = if f8_exp < F8_E_SUBNORMAL_MIN {
                0
            } else {
                fractional >> (1 - f8_biased_exp)
            };
            if ((fractional & ROUND_HALF) == ROUND_ODD && sticky == 0)
                || (fractional & ROUND_NORM) != 0
                || sticky != 0
            {
                fractional += ROUND_EVEN;
            }
            f8_bits |= (fractional >> BYTE_SHIFT) as u8;
        }
    }

    f8_bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_roundtrip() {
        // every finite LUT entry round-trips through from_f32 (positive)
        for (i, v) in F8_TO_FLOAT_LUT.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            let f8 = Float8E4M3::from_bits(i as u8);
            assert_eq!(f8.to_f32(), *v, "lut[{}]", i);
            // converting the value back through f32 -> f8 is identity for
            // representable values
            let back = Float8E4M3::from_f32(*v);
            assert_eq!(back.to_bits(), i as u8, "re-encode lut[{}]", i);
        }
    }

    #[test]
    fn known_encodings() {
        assert_eq!(Float8E4M3::from_f32(0.0).to_bits(), 0x00);
        assert_eq!(Float8E4M3::from_f32(1.0).to_bits(), 0x38);
        assert_eq!(Float8E4M3::from_f32(2.0).to_bits(), 0x40);
        assert_eq!(Float8E4M3::from_f32(-1.0).to_bits(), 0xB8);
        assert_eq!(Float8E4M3::from_f32(448.0).to_bits(), 0x7E); // max finite
        assert_eq!(Float8E4M3::from_f32(1e9).to_bits(), 0x7F); // overflow -> NaN
    }

    #[test]
    fn negative_lut_mirror() {
        for i in 0..0x7F {
            if F8_TO_FLOAT_LUT[i].is_nan() {
                continue;
            }
            let neg = Float8E4M3::from_bits(0x80 | i as u8);
            assert_eq!(neg.to_f32(), -F8_TO_FLOAT_LUT[i]);
        }
    }

    #[test]
    fn size_is_one_byte() {
        assert_eq!(std::mem::size_of::<Float8E4M3>(), 1); // static_assert
    }
}
