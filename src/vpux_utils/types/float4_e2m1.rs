//! core/type/float4_e2m1.{hpp,cpp} (float4_e2m1.cpp:19-118).
//!
//! f4e2m1: 1 sign, 2 exp (bias 1), 1 mantissa; values
//! {0, .5, 1, 1.5, 2, 3, 4, 6} x sign.

// float4_e2m1.cpp:20-29 — the f4 -> f32 LUT
static F4E2M1_TO_F32_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const F4E2M1_E_BIAS: u32 = 1;
const F4E2M1_E_MAX: i32 = 0x03;
const F4E2M1_M_SIZE: u32 = 1;
const F32_M_SIZE: u32 = 23;
const F32_E_MASK: u32 = 0x7F80_0000;
const F32_M_MASK: u32 = 0x007F_FFFF;
const F32_E_BIAS: u32 = 127;
const F32_M_ROUND_EVEN_DOWN: u32 = 0x20_0000;
const F32_M_ROUND_EVEN_UP_126: u32 = 0x40_0000;
const F32_M_ROUND_EVEN_UP: u32 = 0x60_0000;

/// float4_e2m1.hpp — class float4_e2m1 (1 byte, low nibble used).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Float4E2M1 {
    value: u8,
}

impl Float4E2M1 {
    pub const fn from_bits(bits: u8) -> Self {
        Float4E2M1 { value: bits }
    }

    /// float4_e2m1.cpp:113-115 — from float.
    pub fn from_f32(value: f32) -> Self {
        Float4E2M1 {
            value: f32_to_f4e2m1_bits(value),
        }
    }

    /// float4_e2m1.cpp:116-118 — operator float() via the LUT.
    pub fn to_f32(self) -> f32 {
        F4E2M1_TO_F32_LUT[(self.value & 0x0F) as usize]
    }

    /// float4_e2m1.cpp:120-122
    pub fn to_bits(self) -> u8 {
        self.value
    }
}

/// float4_e2m1.cpp:99-110 — f32 -> f4e2m1 bits (the boundary table).
pub fn f32_to_f4e2m1_bits(value: f32) -> u8 {
    let bits = value.to_bits();
    let f32_exp = ((bits & F32_E_MASK) >> F32_M_SIZE) as i32;
    let f32_mantissa = bits & F32_M_MASK;
    let mut f4e2m1_exp: i32 = f32_exp - F32_E_BIAS as i32 + F4E2M1_E_BIAS as i32;

    if f4e2m1_exp < 0 {
        f4e2m1_exp = 0;
    }
    if f4e2m1_exp > F4E2M1_E_MAX {
        f4e2m1_exp = F4E2M1_E_MAX;
    }
    let f4e2m1_exp = (f4e2m1_exp << F4E2M1_M_SIZE) as u8;

    let abs_val = value.abs();
    let f4_sign_bit: u8 = if value.is_sign_negative() {
        0b1000
    } else {
        0b0000
    };

    if abs_val <= 0.25 {
        f4_sign_bit
    } else if (f32_exp == 126 && f32_mantissa >= F32_M_ROUND_EVEN_UP_126)
        || (f32_exp == 127 && f32_mantissa >= F32_M_ROUND_EVEN_UP)
        || (f32_exp == 128 && f32_mantissa >= F32_M_ROUND_EVEN_UP)
    {
        // 0.75<=|v|<1 || 1.75<=|v|<2 || 3.5<=|v|<4
        (f4_sign_bit | f4e2m1_exp) + 2 // mantissa affects exponent bits
    } else if (f32_exp == 127 || f32_exp == 128 || f32_exp == 129)
        && (f32_mantissa <= F32_M_ROUND_EVEN_DOWN)
    {
        // 1<=|v|<=1.25 || 2<=|v|<=2.5 || 4<=|v|<=5
        f4_sign_bit | f4e2m1_exp
    } else {
        // the remaining bands
        (f4_sign_bit | f4e2m1_exp) + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_values() {
        for (i, v) in F4E2M1_TO_F32_LUT.iter().enumerate() {
            assert_eq!(Float4E2M1::from_bits(i as u8).to_f32(), *v);
        }
    }

    #[test]
    fn boundary_mapping() {
        // the documented table (float4_e2m1.cpp:73-81)
        assert_eq!(f32_to_f4e2m1_bits(0.0), 0b0000);
        assert_eq!(f32_to_f4e2m1_bits(0.25), 0b0000); // <= 0.25
        assert_eq!(f32_to_f4e2m1_bits(0.5), 0b0001);
        assert_eq!(f32_to_f4e2m1_bits(1.0), 0b0010);
        assert_eq!(f32_to_f4e2m1_bits(1.25), 0b0010); // <= 1.25
        assert_eq!(f32_to_f4e2m1_bits(1.5), 0b0011);
        assert_eq!(f32_to_f4e2m1_bits(2.0), 0b0100);
        assert_eq!(f32_to_f4e2m1_bits(2.5), 0b0100); // <= 2.5
        assert_eq!(f32_to_f4e2m1_bits(3.0), 0b0101);
        assert_eq!(f32_to_f4e2m1_bits(4.0), 0b0110);
        assert_eq!(f32_to_f4e2m1_bits(5.0), 0b0110); // <= 5.0
        assert_eq!(f32_to_f4e2m1_bits(6.0), 0b0111);
        assert_eq!(f32_to_f4e2m1_bits(100.0), 0b0111); // > 5 clamps
                                                       // negative mirror
        assert_eq!(f32_to_f4e2m1_bits(-1.5), 0b1011);
        assert_eq!(f32_to_f4e2m1_bits(-0.1), 0b1000);
    }

    #[test]
    fn size_is_one_byte() {
        assert_eq!(std::mem::size_of::<Float4E2M1>(), 1);
    }
}
