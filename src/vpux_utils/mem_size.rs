//! core/mem_size.{hpp,cpp} — typed memory sizes (mem_size.hpp:19-262,
//! mem_size.cpp:14-27).
//!
//! The C++ MemMultiplier<TYPE, OTHER> template becomes a runtime table
//! (`mem_multiplier`); conversions keep the exact semantics: scaling up
//! always works, scaling down requires exact divisibility
//! (mem_size.hpp:113-119).

use crate::vpux_utils::error::VpuxException;
use std::fmt;

/// mem_size.hpp:25-31
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemType {
    Bit,
    Byte,
    KB,
    MB,
    GB,
}

/// mem_size.cpp:14-27 — stringifyEnum.
impl MemType {
    pub fn stringify(&self) -> &'static str {
        match self {
            MemType::Bit => "Bit",
            MemType::Byte => "Byte",
            MemType::KB => "KB",
            MemType::MB => "MB",
            MemType::GB => "GB",
        }
    }
}

/// mem_size.hpp:37-76 — MemMultiplier<FROM, TO>::value. Rows are FROM,
/// columns TO; 0 = no multiplier (downscale, needs divisibility).
pub const fn mem_multiplier(from: MemType, to: MemType) -> i64 {
    use MemType::*;
    match (from, to) {
        (Bit, Bit) | (Byte, Byte) | (KB, KB) | (MB, MB) | (GB, GB) => 1,
        (Byte, Bit) => 8, // CHAR_BIT
        (KB, Byte) => 1024,
        (MB, KB) => 1024,
        (GB, MB) => 1024,
        (MB, Byte) => 1024 * 1024,
        (GB, KB) => 1024 * 1024,
        (GB, Byte) => 1024 * 1024 * 1024,
        (MB, Bit) => 1024 * 1024 * 8,
        (GB, Bit) => 1024 * 1024 * 1024 * 8,
        // downscale directions are handled by the inverse row
        _ => 0,
    }
}

/// mem_size.hpp:90-257 — MemSize<TYPE>.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MemSize {
    pub mem_type: MemType,
    count: i64,
}

impl MemSize {
    pub const fn new(mem_type: MemType, count: i64) -> Self {
        MemSize { mem_type, count }
    }

    pub const fn count(&self) -> i64 {
        self.count
    }

    /// mem_size.hpp:96-101 — MemSize(size) conversion: scale by
    /// multiplier, or divide with the exact-divisibility check.
    pub fn convert(&self, to: MemType) -> Result<MemSize, VpuxException> {
        if let Some(mult) = nonzero_multiplier(self.mem_type, to) {
            return Ok(MemSize::new(to, self.count * mult));
        }
        // downscale: multiplier of the inverse direction
        let mult = nonzero_multiplier(to, self.mem_type).unwrap();
        crate::vpux_throw_unless!(
            self.count % mult == 0,
            "Can't convert {0} {1} to {2}",
            self.count,
            self.mem_type.stringify(),
            to.stringify()
        );
        Ok(MemSize::new(to, self.count / mult))
    }

    /// mem_size.hpp:244-249 — alignMemSize (via the free fn below).
    pub fn align_to(&self, alignment: MemSize) -> MemSize {
        align_mem_size(*self, alignment)
    }
}

fn nonzero_multiplier(from: MemType, to: MemType) -> Option<i64> {
    let m = mem_multiplier(from, to);
    if m != 0 {
        Some(m)
    } else {
        None
    }
}

impl std::ops::Add for MemSize {
    type Output = MemSize;
    fn add(self, rhs: MemSize) -> MemSize {
        debug_assert_eq!(self.mem_type, rhs.mem_type);
        MemSize::new(self.mem_type, self.count + rhs.count)
    }
}

impl std::ops::Sub for MemSize {
    type Output = MemSize;
    fn sub(self, rhs: MemSize) -> MemSize {
        MemSize::new(self.mem_type, self.count - rhs.count)
    }
}

impl std::ops::Mul<i64> for MemSize {
    type Output = MemSize;
    fn mul(self, mult: i64) -> MemSize {
        MemSize::new(self.mem_type, self.count * mult)
    }
}

impl std::ops::Div<i64> for MemSize {
    type Output = MemSize;
    fn div(self, div: i64) -> MemSize {
        MemSize::new(self.mem_type, self.count / div)
    }
}

impl fmt::Display for MemSize {
    /// mem_size.hpp:127-129 — printFormat: "{count} {TYPE}".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.count, self.mem_type.stringify())
    }
}

/// Convenience ctors matching the C++ aliases (mem_size.hpp:206-210).
pub const fn bit(count: i64) -> MemSize {
    MemSize::new(MemType::Bit, count)
}
pub const fn byte(count: i64) -> MemSize {
    MemSize::new(MemType::Byte, count)
}
pub const fn kb(count: i64) -> MemSize {
    MemSize::new(MemType::KB, count)
}
pub const fn mb(count: i64) -> MemSize {
    MemSize::new(MemType::MB, count)
}
pub const fn gb(count: i64) -> MemSize {
    MemSize::new(MemType::GB, count)
}

/// mem_size.hpp:240-252 — alignMemSize.
pub fn align_mem_size(mem_size: MemSize, alignment: MemSize) -> MemSize {
    let mut aligned = mem_size.count();
    if nonzero_multiplier(alignment.mem_type, mem_size.mem_type).is_some() {
        let alignment_count = alignment
            .convert(mem_size.mem_type)
            .map(|s| s.count())
            .unwrap_or(0);
        if alignment_count != 0 && mem_size.count() % alignment_count != 0 {
            aligned = mem_size.count() + (alignment_count - (mem_size.count() % alignment_count));
        }
    }
    MemSize::new(mem_size.mem_type, aligned)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn multiplier_table() {
        use MemType::*;
        assert_eq!(mem_multiplier(Byte, Byte), 1);
        assert_eq!(mem_multiplier(Byte, Bit), 8);
        assert_eq!(mem_multiplier(KB, Byte), 1024);
        assert_eq!(mem_multiplier(MB, Bit), 1024 * 1024 * 8);
        assert_eq!(mem_multiplier(GB, Byte), 1024 * 1024 * 1024);
        assert_eq!(mem_multiplier(Bit, Byte), 0);
    }

    #[test]
    fn conversions() {
        let b = byte(2048);
        assert_eq!(b.convert(MemType::KB).unwrap().count(), 2);
        assert_eq!(b.convert(MemType::Bit).unwrap().count(), 16384);
        let k = kb(3);
        assert_eq!(k.convert(MemType::Byte).unwrap().count(), 3072);
        // inexact downscale throws (mem_size.hpp:113-119)
        assert!(byte(3).convert(MemType::KB).is_err());
    }

    #[test]
    fn arithmetic() {
        assert_eq!((byte(2) + byte(3)).count(), 5);
        assert_eq!((byte(5) - byte(3)).count(), 2);
        assert_eq!((byte(3) * 4).count(), 12);
        assert_eq!((byte(9) / 2).count(), 4);
    }

    #[test]
    fn alignment() {
        assert_eq!(byte(13).align_to(byte(4)).count(), 16);
        assert_eq!(byte(16).align_to(byte(4)).count(), 16);
        // KB aligned to a Byte alignment: MemMultiplier<Byte,KB> == 0, so
        // the alignment is skipped and the size is unchanged (mem_size.hpp:247)
        assert_eq!(kb(1).align_to(byte(4)).count(), 1);
        // Byte aligned to a KB alignment: rounds UP to whole KBs
        // (MemMultiplier<KB,Byte> = 1024, mem_size.hpp:247-250)
        assert_eq!(byte(1).align_to(kb(1)).count(), 1024);
        assert_eq!(byte(2048).align_to(kb(1)).count(), 2048);
    }

    #[test]
    fn display_format() {
        assert_eq!(byte(5).to_string(), "5 Byte");
        assert_eq!(kb(2).to_string(), "2 KB");
    }
}
