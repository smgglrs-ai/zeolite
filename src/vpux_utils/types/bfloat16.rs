//! core/type/bfloat16.{hpp,cpp} — the TensorFlow-derived bf16
//! (bfloat16.cpp:31-94).

/// bfloat16.hpp — class bfloat16 (2 bytes, static_assert bfloat16.cpp:29).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BFloat16 {
    value: u16,
}

impl BFloat16 {
    pub const fn from_bits(bits: u16) -> Self {
        BFloat16 { value: bits }
    }

    /// bfloat16.cpp:58-65 — operator float(): the f32 with these bits as
    /// its top half.
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.value as u32) << 16)
    }

    /// bfloat16.hpp — construction from float: truncate (round-to-nearest
    /// even is NOT applied by the C++ ctor; it takes the top 16 bits of
    /// the f32 after rounding via the float16 intermediate? No — the C++
    /// ctor used at from_float_vector is a plain truncation of the f32
    /// bits (bfloat16.hpp: static_cast<bfloat16>(a) -> m_value = bits>>16).
    pub fn from_f32_truncate(value: f32) -> Self {
        BFloat16 {
            value: (value.to_bits() >> 16) as u16,
        }
    }

    /// bfloat16.cpp:79-81 — to_bits
    pub fn to_bits(self) -> u16 {
        self.value
    }

    /// bfloat16.cpp:83-85 — size
    pub fn size(self) -> usize {
        2
    }

    /// bfloat16.cpp:33-36 — to_float_vector
    pub fn to_float_vector(v: &[BFloat16]) -> Vec<f32> {
        v.iter().map(|x| x.to_f32()).collect()
    }

    /// bfloat16.cpp:38-46 — from_float_vector
    pub fn from_float_vector(v: &[f32]) -> Vec<BFloat16> {
        v.iter().map(|a| BFloat16::from_f32_truncate(*a)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_semantics() {
        // The C++ ctor truncates the f32 bit pattern (no rounding)
        let b = BFloat16::from_f32_truncate(1.0);
        assert_eq!(b.to_bits(), 0x3F80);
        assert_eq!(b.to_f32(), 1.0);
    }

    #[test]
    fn vector_conversions() {
        let f32s = vec![1.0f32, 2.0, -0.5];
        let bf = BFloat16::from_float_vector(&f32s);
        let back = BFloat16::to_float_vector(&bf);
        assert_eq!(back, f32s);
    }

    #[test]
    fn size_is_two_bytes() {
        assert_eq!(std::mem::size_of::<BFloat16>(), 2); // static_assert bfloat16.cpp:29
    }
}
