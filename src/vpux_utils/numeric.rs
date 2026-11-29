//! core/numeric.hpp — integer/float helpers (numeric.hpp:19-63).

/// numeric.hpp:27-29 — isPowerOfTwo.
pub fn is_power_of_two<T: PrimInt>(val: T) -> bool {
    val > T::zero() && (val & (val - T::one())) == T::zero()
}

/// numeric.hpp:31-36 — alignValUp (rounds away from zero for negatives,
/// matching the C++ isPos trick).
pub fn align_val_up<T: PrimInt>(
    val: T,
    align: T,
) -> Result<T, crate::vpux_utils::error::VpuxException> {
    crate::vpux_throw_unless!(align != T::zero(), "Zero-alignment is not supported");
    let is_pos = T::from_bool(val >= T::zero());
    Ok(((val + is_pos * (align - T::one())) / align) * align)
}

/// numeric.hpp:38-42 — alignValDown (truncating; negative values round
/// toward zero, matching C++ integer division).
pub fn align_val_down<T: PrimInt>(
    val: T,
    align: T,
) -> Result<T, crate::vpux_utils::error::VpuxException> {
    crate::vpux_throw_unless!(align != T::zero(), "Zero-alignment is not supported");
    Ok((val / align) * align)
}

/// numeric.hpp:44-46 — divUp.
pub fn div_up<T: PrimInt>(a: T, b: T) -> T {
    (a + b - T::one()) / b
}

/// numeric.hpp:53-55 — isFloatEqual (fabs diff <= epsilon).
pub fn is_float_equal(a: f32, b: f32) -> bool {
    (a - b).abs() <= f32::EPSILON
}

/// numeric.hpp:56-58 — isDoubleEqual.
pub fn is_double_equal(a: f64, b: f64) -> bool {
    (a - b).abs() <= f64::EPSILON
}

/// The integral subset the C++ templates constrain to (numeric.hpp:25).
pub trait PrimInt:
    Copy
    + PartialEq
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::BitAnd<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn from_bool(b: bool) -> Self;
}

macro_rules! impl_prim_int {
    ($($t:ty),*) => {$(
        impl PrimInt for $t {
            fn zero() -> Self { 0 }
            fn one() -> Self { 1 }
            fn from_bool(b: bool) -> Self { b as $t }
        }
    )*};
}

impl_prim_int!(i8, i16, i32, i64, u8, u16, u32, u64, usize, isize);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_of_two() {
        assert!(is_power_of_two(1u32));
        assert!(is_power_of_two(1024u32));
        assert!(!is_power_of_two(0u32));
        assert!(!is_power_of_two(3u32));
        assert!(!is_power_of_two(0i32));
    }

    #[test]
    fn align_up_down() {
        assert_eq!(align_val_up(13u32, 4).unwrap(), 16);
        assert_eq!(align_val_up(16u32, 4).unwrap(), 16);
        assert_eq!(align_val_down(13u32, 4).unwrap(), 12);
        // negative behavior matches the C++ isPos arithmetic
        assert_eq!(align_val_up(-13i32, 4).unwrap(), -12);
        assert_eq!(align_val_down(-13i32, 4).unwrap(), -12);
        assert!(align_val_up(1u32, 0).is_err());
    }

    #[test]
    fn div_up_matches() {
        assert_eq!(div_up(7u32, 4), 2);
        assert_eq!(div_up(8u32, 4), 2);
        assert_eq!(div_up(0u32, 4), 0);
    }

    #[test]
    fn float_equal_epsilon() {
        assert!(is_float_equal(1.0, 1.0 + 1e-9));
        assert!(!is_float_equal(1.0, 1.1));
        assert!(is_double_equal(1.0, 1.0 + 1e-16));
        assert!(!is_double_equal(1.0, 1.0 + 1e-12)); // 1e-12 > f64::EPSILON
    }
}
