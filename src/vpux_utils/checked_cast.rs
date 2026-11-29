//! core/checked_cast.hpp — safe static_cast with run-time range checks
//! (checked_cast.hpp:21-133). Signed->signed and unsigned->unsigned
//! narrowing with VPUX_THROW on out-of-range; the mixed-sign overload
//! (checked_cast.hpp:104+) uses try_from semantics.

use crate::vpux_utils::error::VpuxException;

/// checked_cast.hpp:35-50 — signed -> signed.
pub fn checked_cast_i64_to_i32(value: i64) -> Result<i32, VpuxException> {
    crate::vpux_throw_unless!(
        value >= i32::MIN as i64 && value <= i32::MAX as i64,
        "Can not safely cast {0} from i64 to i32",
        value
    );
    Ok(value as i32)
}

/// unsigned -> unsigned narrowing.
pub fn checked_cast_u64_to_u32(value: u64) -> Result<u32, VpuxException> {
    crate::vpux_throw_unless!(
        value <= u32::MAX as u64,
        "Can not safely cast {0} from u64 to u32",
        value
    );
    Ok(value as u32)
}

pub fn checked_cast_usize_to_u32(value: usize) -> Result<u32, VpuxException> {
    crate::vpux_throw_unless!(
        value <= u32::MAX as usize,
        "Can not safely cast {0} from usize to u32",
        value
    );
    Ok(value as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_range_passes() {
        assert_eq!(checked_cast_i64_to_i32(123).unwrap(), 123);
        assert_eq!(checked_cast_i64_to_i32(i32::MAX as i64).unwrap(), i32::MAX);
        assert_eq!(checked_cast_u64_to_u32(7).unwrap(), 7);
    }

    #[test]
    fn out_of_range_throws() {
        assert!(checked_cast_i64_to_i32((i32::MAX as i64) + 1).is_err());
        assert!(checked_cast_i64_to_i32((i32::MIN as i64) - 1).is_err());
        assert!(checked_cast_u64_to_u32((u32::MAX as u64) + 1).is_err());
    }
}
