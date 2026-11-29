//! core/type/float8_e8m0.{hpp,cpp} (float8_e8m0.cpp:19-84).
//!
//! f8e8m0: 8 exponent bits (bias 127), no sign, no mantissa — a pure
//! power-of-two scale (the MXFP8 scale format).

const F32_M_SIZE: u32 = 23;
const F32_E_MASK: u32 = 0x7F80_0000;
const F32_M_MASK: u32 = 0x007F_FFFF;
const F32_M_ROUND_EVEN_UP: u32 = 0x0040_0000;
const F32_M_ROUND_EVEN_UP_SUBNORMAL: u32 = 0x0060_0000;

/// float8_e8m0.hpp — class float8_e8m0 (1 byte).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Float8E8M0 {
    value: u8,
}

impl Float8E8M0 {
    pub const fn from_bits(bits: u8) -> Self {
        Float8E8M0 { value: bits }
    }

    /// numeric_limits<float8_e8m0>::quiet_NaN() — all-ones exponent+sign
    /// byte (0xFF per the fp8 e8m0 NaN encoding).
    pub const NAN_BITS: u8 = 0xFF;

    /// numeric_limits<float8_e8m0>::min() — 2^-127 encoding (0x01).
    pub const MIN_BITS: u8 = 0x01;

    /// float8_e8m0.cpp:59 — from float.
    pub fn from_f32(value: f32) -> Self {
        Float8E8M0 {
            value: f32_to_f8e8m0_bits(value),
        }
    }

    /// float8_e8m0.cpp:61-80 — operator float().
    pub fn to_f32(self) -> f32 {
        if self.value == Self::NAN_BITS {
            f32::NAN
        } else if self.value == Self::MIN_BITS {
            // 2^-127 = f32::MIN / 2 (a denormal with significand 0.5)
            f32::MIN / 2.0
        } else {
            f32::from_bits((self.value as u32) << F32_M_SIZE)
        }
    }

    /// float8_e8m0.cpp:82-84
    pub fn to_bits(self) -> u8 {
        self.value
    }
}

/// float8_e8m0.cpp:42-57 — f32 -> f8e8m0 bits.
pub fn f32_to_f8e8m0_bits(value: f32) -> u8 {
    let bits = value.to_bits();
    let f32_exp = ((bits & F32_E_MASK) >> F32_M_SIZE) as u8;
    let f32_mantissa = bits & F32_M_MASK;

    if value.is_sign_negative() {
        // negative values -> 0
        0b0000_0000
    } else if f32_exp >= 0b1111_1110 {
        // infinity, NaNs and normal values >= 2^127
        f32_exp - (value.is_infinite() as u8)
    } else if f32_exp == 0b0000_0000 && f32_mantissa <= F32_M_ROUND_EVEN_UP_SUBNORMAL {
        // zero and subnormals with significand <= 0.75 (ties to even)
        0b0000_0000
    } else {
        // normal + larger subnormals: round to nearest, ties to even
        f32_exp
            + ((f32_mantissa > F32_M_ROUND_EVEN_UP)
                || ((f32_mantissa == F32_M_ROUND_EVEN_UP) && (f32_exp & 0x1 != 0)))
                as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_of_two() {
        for e in [0i32, 1, 10, 100, 126] {
            let v = (2.0f32).powi(e);
            let f8 = Float8E8M0::from_f32(v);
            assert_eq!(f8.to_bits(), (127 + e) as u8);
            assert_eq!(f8.to_f32(), v);
        }
    }

    #[test]
    fn special_cases() {
        assert_eq!(f32_to_f8e8m0_bits(-1.0), 0); // negative -> 0
        assert_eq!(f32_to_f8e8m0_bits(0.0), 0);
        assert_eq!(Float8E8M0::from_f32(f32::INFINITY).to_bits(), 0xFE); // 254 - isinf
        assert!(Float8E8M0::from_bits(0xFF).to_f32().is_nan());
        assert_eq!(Float8E8M0::from_bits(0x01).to_f32(), f32::MIN / 2.0); // 2^-127
        assert_eq!(Float8E8M0::from_bits(0x00).to_f32(), 0.0);
    }

    #[test]
    fn rounding_ties_to_even() {
        // rounding happens on the mantissa with ties to the even EXPONENT
        // (float8_e8m0.cpp:55-56); 2 and 4 both sit at exponent 128 (even)
        assert_eq!(f32_to_f8e8m0_bits(1.5), 128); // 1.5 -> 2^1 (mantissa > 0.75 of 2^0)
        assert_eq!(f32_to_f8e8m0_bits(2.5), 128); // mantissa 0.25 < 0.75 -> stays 2^1
        assert_eq!(f32_to_f8e8m0_bits(3.0), 128); // mantissa 0.5, tie, exp even -> 2^1
        assert_eq!(f32_to_f8e8m0_bits(3.6), 129); // mantissa > 0.75 -> 2^2
    }

    #[test]
    fn size_is_one_byte() {
        assert_eq!(std::mem::size_of::<Float8E8M0>(), 1);
    }
}
