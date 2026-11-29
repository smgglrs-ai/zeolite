//! serialization_utils.hpp — appendValueTo / parseValueFrom
//! (serialization_utils.hpp:17-35).
//!
//! C++ serializes PODs with memcpy (native endianness). Rendered with
//! to_le_bytes/from_le_bytes — identical on every little-endian host this
//! stack targets (x86-64 driver host, NPU SHAVE).

use super::span::Span;

/// serialization_utils.hpp:17-22 — appendValueTo(buffer, value).
pub fn append_value_to<T: ToLeBytes>(buffer: &mut Vec<u8>, value: &T) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

/// serialization_utils.hpp:24-35 — parseValueFrom(buffer, value).
/// Returns false if the span is empty or shorter than sizeof(T); on success
/// the buffer is advanced past the consumed bytes (the &mut Span models the
/// C++ `Span<uint8_t>&` in-out parameter).
pub fn parse_value_from<'a, T: FromLeBytes>(buffer: &mut Span<'a, u8>) -> bool {
    parse_from::<T>(buffer).is_some()
}

/// The memcpy-able primitive set used by the bytecode format.
pub trait ToLeBytes {
    fn to_le_bytes(&self) -> Vec<u8>;
}

pub trait FromLeBytes: Sized {
    /// Returns (value, bytes_consumed) or None if not enough bytes.
    fn from_le_bytes(src: &[u8]) -> Option<(Self, usize)>;
}

macro_rules! impl_pod {
    ($($t:ty),*) => {$(
        impl ToLeBytes for $t {
            fn to_le_bytes(&self) -> Vec<u8> {
                <Self>::to_le_bytes(*self).to_vec()
            }
        }
        impl FromLeBytes for $t {
            fn from_le_bytes(src: &[u8]) -> Option<(Self, usize)> {
                if src.len() < core::mem::size_of::<Self>() {
                    return None;
                }
                let mut b = [0u8; core::mem::size_of::<Self>()];
                b.copy_from_slice(&src[..core::mem::size_of::<Self>()]);
                Some((<$t>::from_le_bytes(b), core::mem::size_of::<Self>()))
            }
        }
    )*};
}

impl_pod!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

/// C++ `std::array<uint16_t, 3>` (Version) and `std::array<uint8_t, 8>`
/// (MagicNumber) are also memcpy'd via appendValueTo/parseValueFrom.
impl ToLeBytes for [u16; 3] {
    fn to_le_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(6);
        for x in self {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }
}

impl FromLeBytes for [u16; 3] {
    fn from_le_bytes(src: &[u8]) -> Option<(Self, usize)> {
        if src.len() < 6 {
            return None;
        }
        let mut out = [0u16; 3];
        for (i, x) in out.iter_mut().enumerate() {
            let mut b = [0u8; 2];
            b.copy_from_slice(&src[i * 2..i * 2 + 2]);
            *x = u16::from_le_bytes(b);
        }
        Some((out, 6))
    }
}

impl ToLeBytes for [u8; 8] {
    fn to_le_bytes(&self) -> Vec<u8> {
        self.to_vec()
    }
}

impl FromLeBytes for [u8; 8] {
    fn from_le_bytes(src: &[u8]) -> Option<(Self, usize)> {
        if src.len() < 8 {
            return None;
        }
        let mut out = [0u8; 8];
        out.copy_from_slice(&src[..8]);
        Some((out, 8))
    }
}

// The `parseValueFrom(&mut ...)` C++ pattern writes through a reference; in
// Rust the value is returned by the wrapper below so call sites read 1:1.
/// parseValueFrom returning the parsed value (C++ out-parameter form).
pub fn parse_from<'a, T: FromLeBytes>(buffer: &mut Span<'a, u8>) -> Option<T> {
    let probe = *buffer;
    if probe.empty() {
        return None;
    }
    match T::from_le_bytes(probe.data()) {
        Some((value, consumed)) => {
            *buffer = buffer.subspan(consumed, super::span::DYNAMIC_EXTENT);
            Some(value)
        }
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_primitives() {
        let mut buf = Vec::new();
        append_value_to(&mut buf, &0x0123_4567_89ab_cdefu64);
        append_value_to(&mut buf, &(-3i16));
        append_value_to(&mut buf, &7u8);
        assert_eq!(buf.len(), 8 + 2 + 1);

        let mut s = Span::new(&buf);
        assert_eq!(parse_from::<u64>(&mut s), Some(0x0123_4567_89ab_cdef));
        assert_eq!(parse_from::<i16>(&mut s), Some(-3));
        assert_eq!(parse_from::<u8>(&mut s), Some(7));
        assert!(s.empty());
    }

    #[test]
    fn short_buffer_fails() {
        let buf = [1u8, 2];
        let mut s = Span::new(&buf);
        assert!(!parse_value_from::<u32>(&mut s));
        assert_eq!(s.size(), 2); // not advanced on failure
    }

    #[test]
    fn arrays_roundtrip() {
        let mut buf = Vec::new();
        append_value_to(&mut buf, &[1u16, 2, 3]);
        append_value_to(&mut buf, &[9u8; 8]);
        let mut s = Span::new(&buf);
        assert_eq!(parse_from::<[u16; 3]>(&mut s), Some([1, 2, 3]));
        assert_eq!(parse_from::<[u8; 8]>(&mut s), Some([9; 8]));
    }
}
