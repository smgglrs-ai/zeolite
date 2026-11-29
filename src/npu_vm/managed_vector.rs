//! managed_vector.hpp — `intel_npu::vm::ManagedVector<T>`
//! (managed_vector.hpp:18-120).
//!
//! Own-or-borrow vector over trivially-copyable T. In Rust the borrow
//! checker encodes the ownership split: `ManagedVector<'a, T>` holds either
//! an owned Vec or a borrowed slice; `is_owned()` / `get()` mirror the C++.

use super::span::Span;

#[derive(Debug)]
pub enum ManagedVector<'a, T: Clone> {
    /// managed_vector.hpp:100-102 — external, non-owning view.
    Borrowed(Span<'a, T>),
    /// managed_vector.hpp:31-39 — owned copy.
    Owned(Vec<T>),
}

impl<'a, T: Clone> ManagedVector<'a, T> {
    /// managed_vector.hpp:29-40 — copyData selects own-vs-reference.
    pub fn new(data: Span<'a, T>, copy_data: bool) -> Self {
        if copy_data {
            ManagedVector::Owned(data.data().to_vec())
        } else {
            ManagedVector::Borrowed(data)
        }
    }

    /// managed_vector.hpp:105-107
    pub fn is_owned(&self) -> bool {
        matches!(self, ManagedVector::Owned(_))
    }

    /// managed_vector.hpp:109-117
    pub fn get(&self) -> &[T] {
        match self {
            ManagedVector::Borrowed(s) => s.data(),
            ManagedVector::Owned(v) => v,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_vs_borrow() {
        let data = vec![1u32, 2, 3];
        let borrowed = ManagedVector::new(Span::new(&data), false);
        let owned = ManagedVector::new(Span::new(&data), true);
        assert!(!borrowed.is_owned());
        assert!(owned.is_owned());
        assert_eq!(borrowed.get(), &[1, 2, 3]);
        assert_eq!(owned.get(), &[1, 2, 3]);
    }
}
