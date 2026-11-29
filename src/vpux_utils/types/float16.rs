//! core/type/float16.{hpp,cpp} — the TensorFlow-derived f16
//! (float16.cpp:31-192). Bit-exact port of the conversion routines.

/// float16.hpp — class float16 (2 bytes, static_assert at float16.cpp:29).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Float16 {
    value: u16,
}

impl Float16 {
    pub const fn from_bits(bits: u16) -> Self {
        Float16 { value: bits }
    }

    /// float16.cpp:31-106 — float -> float16 constructor.
    pub fn from_f32(value: f32) -> Self {
        let iv = value.to_bits();
        // masks (float16.cpp:36-52)
        const SMASK: u32 = 0x8000_0000;
        const EMASK_32: u32 = 0x7F80_0000;
        const FMASK_32: u32 = 0x007F_FFFF;
        const EMASK_16: u32 = 0x7C00_0000;
        const FMASK_16: u32 = 0x03FF_0000;
        const RHALF_16: u32 = 0x0001_FFFF;
        const RNORM_16: u32 = 0x0000_7FFF;
        const REVEN_16: u32 = 0x0000_8000;
        const RODD_16: u32 = 0x0001_8000;

        let biased_exp_field_32 = iv & EMASK_32;
        let mut frac = (iv & FMASK_32) << 3;
        if biased_exp_field_32 == EMASK_32 {
            // Inf or NaN (float16.cpp:56-66)
            if frac != 0 {
                frac &= FMASK_16;
                if frac == 0 {
                    frac = 0x0001_0000;
                }
            }
            return Float16::from_bits((((iv & SMASK) | EMASK_16 | frac) >> 16) as u16);
        }
        if biased_exp_field_32 == 0 {
            // zero / subnormal underflow (float16.cpp:67-69)
            return Float16::from_bits(((iv & SMASK) >> 16) as u16);
        }
        let mut biased_exp_16: i16 = ((biased_exp_field_32 >> 23) as i16) - 127 + 15;
        // rounding (float16.cpp:72-79)
        if (frac & RHALF_16) == RODD_16 || (frac & RNORM_16) != 0 {
            frac += REVEN_16;
            if frac & EMASK_16 != 0 {
                frac &= EMASK_16;
                biased_exp_16 += 1;
            }
        }
        frac &= FMASK_16;
        if biased_exp_16 > 30 {
            // Infinity (float16.cpp:82-85)
            return Float16::from_bits((((iv & SMASK) | EMASK_16) >> 16) as u16);
        }
        if biased_exp_16 > 0 {
            return Float16::from_bytes(
                ((iv & SMASK) | ((biased_exp_16 as u32) << 26) | frac) >> 16,
            );
        }
        // subnormal (float16.cpp:89-104)
        frac = 0x0400_0000 | ((iv & FMASK_32) << 3);
        let shift: u32 = if biased_exp_16 < -30 {
            0
        } else {
            1u32 << (1 - biased_exp_16)
        };
        let sticky: u32 = if frac & (shift - 1) != 0 { 1 } else { 0 };
        if 1 + (-biased_exp_16) > 31 {
            frac = 0;
        } else {
            frac >>= 1 + (-biased_exp_16);
        }
        frac |= sticky;
        if (frac & RHALF_16) == RODD_16 || (frac & RNORM_16) != 0 {
            frac += REVEN_16;
        }
        Float16::from_bytes((iv & SMASK | frac) >> 16)
    }

    // helper to keep the shifted expressions reading like the C++
    fn from_bytes(bits: u32) -> Self {
        Float16::from_bits(bits as u16)
    }

    /// float16.cpp:120-149 — operator float().
    pub fn to_f32(self) -> f32 {
        const FRAC_SIZE: u32 = 10;
        let exp = 0x1F & (self.value >> FRAC_SIZE) as u32;
        let mut fexp = exp + 127 - 15;
        let mut frac = (self.value & 0x03FF) as u32;
        if exp == 0 {
            if frac == 0 {
                fexp = 0;
            } else {
                // Normalize (float16.cpp:133-139)
                fexp += 1;
                while frac & 0x0400 == 0 {
                    fexp = fexp.wrapping_sub(1);
                    frac <<= 1;
                }
                frac &= 0x03FF;
            }
        } else if exp == 0x1F {
            fexp = 0xFF;
        }
        frac <<= 23 - FRAC_SIZE;
        let i_val = ((self.value & 0x8000) as u32) << 16 | (fexp << 23) | frac;
        f32::from_bits(i_val)
    }

    /// float16.cpp:151-169 — operator==: zero==negative-zero, NaN != NaN,
    /// Infs compare by sign.
    pub fn eq(&self, other: &Float16) -> bool {
        const SMASK_16: u16 = 0x8000;
        const EMASK_16: u16 = 0x7C00;
        const FMASK_16: u16 = 0x03FF;
        if is_zero(*self) && is_zero(*other) {
            return true;
        }
        let this_all_1s = (self.value & EMASK_16) == EMASK_16;
        let other_all_1s = (other.value & EMASK_16) == EMASK_16;
        if this_all_1s && other_all_1s {
            let frac_sum = (self.value & FMASK_16) + (other.value & FMASK_16);
            return if frac_sum == 0 {
                (self.value & SMASK_16) == (other.value & SMASK_16)
            } else {
                false
            };
        }
        self.value == other.value
    }

    /// float16.cpp:178-180
    pub fn to_bits(self) -> u16 {
        self.value
    }

    /// float16.cpp:108-110
    pub fn size(self) -> usize {
        2
    }
}

/// float16.cpp:171-173 — iszero
pub fn is_zero(x: Float16) -> bool {
    (x.to_bits() & 0x7FFF) == 0x0000
}

/// float16.cpp:175-178 — isnan
pub fn is_nan(x: Float16) -> bool {
    (x.to_bits() & 0x7FFF) > 0x7C00
}

/// float16.cpp:180-183 — isinf
pub fn is_inf(x: Float16) -> bool {
    (x.to_bits() & 0x7FFF) == 0x7C00
}

impl From<f32> for Float16 {
    fn from(v: f32) -> Self {
        Float16::from_f32(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_common_values() {
        // exactly-representable values round-trip bit-exactly
        for v in [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            2.0,
            65504.0,
            6.103515625e-5,
            1024.0,
            0.25,
            1.0 / 3.0 + 1.0 / 3.0 + 1.0 / 3.0 - 1.0,
        ] {
            let h = Float16::from_f32(v);
            let back = h.to_f32();
            assert_eq!(back, v, "roundtrip of {}", v);
        }
        // non-representable values land within half an ulp of f16
        for v in [0.333f32, 3.14159, 12345.0] {
            let back = Float16::from_f32(v).to_f32();
            assert!((back - v).abs() / v < 0.001, "approx of {} got {}", v, back);
        }
    }

    #[test]
    fn known_bit_patterns() {
        assert_eq!(Float16::from_f32(1.0).to_bits(), 0x3C00);
        assert_eq!(Float16::from_f32(-1.0).to_bits(), 0xBC00);
        assert_eq!(Float16::from_f32(0.0).to_bits(), 0x0000);
        assert_eq!(Float16::from_f32(-0.0).to_bits(), 0x8000);
        assert_eq!(Float16::from_f32(2.0).to_bits(), 0x4000);
        assert_eq!(Float16::from_f32(65504.0).to_bits(), 0x7BFF); // max normal
        assert_eq!(Float16::from_f32(65520.0).to_bits(), 0x7C00); // -> inf
    }

    #[test]
    fn special_values() {
        let inf = Float16::from_f32(f32::INFINITY);
        assert!(is_inf(inf));
        assert_eq!(inf.to_bits(), 0x7C00);
        let nan = Float16::from_f32(f32::NAN);
        assert!(is_nan(nan));
        assert!(!nan.eq(&nan)); // NaN != NaN (float16.cpp:151-169)
        assert!(Float16::from_f32(0.0).eq(&Float16::from_f32(-0.0))); // +-0 equal
        let pinf = Float16::from_f32(f32::INFINITY);
        let ninf = Float16::from_f32(f32::NEG_INFINITY);
        assert!(pinf.eq(&pinf));
        assert!(!pinf.eq(&ninf)); // Infs compare by sign
    }

    #[test]
    fn subnormal_roundtrip() {
        let v = 5.960464477539063e-8; // smallest f16 subnormal
        let h = Float16::from_f32(v);
        assert_eq!(h.to_bits(), 0x0001);
        assert_eq!(h.to_f32(), v);
        // underflow to zero
        assert_eq!(Float16::from_f32(1e-10).to_bits(), 0);
    }

    #[test]
    fn size_is_two_bytes() {
        assert_eq!(std::mem::size_of::<Float16>(), 2); // static_assert float16.cpp:29
    }
}
