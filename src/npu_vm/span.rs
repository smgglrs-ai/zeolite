//! span.hpp — `intel_npu::vm::Span<T>` (span.hpp:21-203).
//!
//! C++ template over pointer+size. In Rust the borrowed slice `&[T]` IS the
//! span; this module provides the C++-named surface (at/subspan/first/last,
//! as_bytes) so translations of the C++ call sites stay 1:1, plus the
//! `DYNAMIC_EXTENT` sentinel (span.hpp:18).

pub const DYNAMIC_EXTENT: usize = usize::MAX; // span.hpp:18

/// span.hpp:21-203 — a contiguous, non-owning view. `Span<'a, T>` wraps
/// `&'a [T]`; construction from a slice is the `Span(ptr, size)` ctor
/// (span.hpp:37) / `Span(first, last)` (span.hpp:43) equivalents.
#[derive(Debug, Clone, Copy)]
pub struct Span<'a, T> {
    data: &'a [T],
}

impl<'a, T> Span<'a, T> {
    /// span.hpp:37 — Span over [data, data + size). Rust slices already
    /// carry their length, so this is just a reborrow; the C++ assert
    /// (null => size 0) is enforced by the slice type itself.
    pub fn new(data: &'a [T]) -> Self {
        Span { data }
    }

    /// span.hpp:59-64 — `at(i)`, bounds-checked; C++ throws
    /// std::out_of_range("Span index out of bounds").
    pub fn at(&self, i: usize) -> &'a T {
        &self.data[i]
    }

    /// span.hpp:67-71 — unchecked indexing (C++ asserts in debug).
    pub fn get(&self, i: usize) -> &'a T {
        &self.data[i]
    }

    pub fn front(&self) -> Option<&'a T> {
        self.data.first()
    }

    pub fn back(&self) -> Option<&'a T> {
        self.data.last()
    }

    pub fn data(&self) -> &'a [T] {
        self.data
    }

    /// span.hpp:139
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// span.hpp:144
    pub fn size_bytes(&self) -> usize {
        self.data.len() * core::mem::size_of::<T>()
    }

    /// span.hpp:151
    pub fn empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn begin(&self) -> bool {
        // C++ checks `begin() != nullptr` to detect a default-constructed
        // span; in Rust an empty slice is indistinguishable, so empty()
        // serves the same role at the call sites (checked non-null &&
        // non-empty).
        !self.data.is_empty()
    }

    /// span.hpp:161-167 — subspan(offset, count) with runtime count;
    /// DYNAMIC_EXTENT extends to the end (span.hpp:178-183).
    pub fn subspan(&self, offset: usize, count: usize) -> Span<'a, T> {
        let end = if count == DYNAMIC_EXTENT {
            self.data.len()
        } else {
            offset + count
        };
        Span::new(&self.data[offset..end])
    }

    /// span.hpp:156-160 — subspan to the end.
    pub fn subspan_from(&self, offset: usize) -> Span<'a, T> {
        self.subspan(offset, DYNAMIC_EXTENT)
    }

    /// span.hpp:186-189 — first(count).
    pub fn first(&self, count: usize) -> Span<'a, T> {
        Span::new(&self.data[..count])
    }

    /// span.hpp:193-196 — last(count).
    pub fn last(&self, count: usize) -> Span<'a, T> {
        Span::new(&self.data[self.data.len() - count..])
    }
}

impl<'a, T> From<&'a [T]> for Span<'a, T> {
    fn from(s: &'a [T]) -> Self {
        Span::new(s)
    }
}

impl<'a, T> core::ops::Deref for Span<'a, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.data
    }
}

/// span.hpp:205-210 — as_bytes.
pub fn as_bytes<'a, T>(span: Span<'a, T>) -> Span<'a, u8> {
    Span::new(unsafe {
        core::slice::from_raw_parts(span.data().as_ptr() as *const u8, span.size_bytes())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_basics() {
        let arr = [1u8, 2, 3, 4, 5];
        let s = Span::new(&arr);
        assert_eq!(s.size(), 5);
        assert_eq!(s.size_bytes(), 5);
        assert!(!s.empty());
        assert_eq!(*s.at(0), 1);
        assert_eq!(*s.get(4), 5);
        assert_eq!(s.subspan(1, 2).data(), &[2, 3]);
        assert_eq!(s.subspan_from(3).data(), &[4, 5]);
        assert_eq!(s.first(2).data(), &[1, 2]);
        assert_eq!(s.last(2).data(), &[4, 5]);
        assert!(s.begin());
        assert!(!Span::<u8>::new(&[]).begin());
    }

    #[test]
    fn as_bytes_layout() {
        let vals = [1u32, 0x0203_0405];
        let b = as_bytes(Span::new(&vals));
        assert_eq!(b.size(), 8);
        assert_eq!(b.data()[0], 1); // little-endian host matches C++ memcpy
        assert_eq!(b.data()[4], 5);
    }

    #[test]
    #[should_panic]
    fn at_out_of_range_throws() {
        let arr = [1u8];
        let _ = Span::new(&arr).at(1); // std::out_of_range (span.hpp:60-63)
    }
}
