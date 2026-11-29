//! magic_number.hpp + magic_number.cpp — 'NPUByte\0'
//! (magic_number.hpp:17-45, magic_number.cpp:19-52).

use super::serialization_utils::{append_value_to, parse_from};
use super::span::Span;
use crate::npu_vm_log;
use std::fmt::Write;

pub const MAGIC_NUMBER_SIZE: u8 = 8; // magic_number.hpp:17
/// magic_number.hpp:18-19 — 'N','P','U','B','y','t','e','\0'
pub const MAGIC_NUMBER: [u8; MAGIC_NUMBER_SIZE as usize] =
    [0x4E, 0x50, 0x55, 0x42, 0x79, 0x74, 0x65, 0x00];

/// magic_number.hpp:21-45
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MagicNumber {
    value: [u8; MAGIC_NUMBER_SIZE as usize],
}

impl Default for MagicNumber {
    fn default() -> Self {
        MagicNumber { value: [0; 8] }
    }
}

impl MagicNumber {
    pub fn new(value: [u8; MAGIC_NUMBER_SIZE as usize]) -> Self {
        MagicNumber { value } // magic_number.hpp:25-27
    }

    /// magic_number.cpp:19-21
    pub fn value(&self) -> &[u8; MAGIC_NUMBER_SIZE as usize] {
        &self.value
    }

    /// magic_number.cpp:23-25
    pub fn get_binary_size() -> usize {
        MAGIC_NUMBER_SIZE as usize
    }

    /// magic_number.cpp:27-29
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &self.value);
    }

    /// magic_number.cpp:31-41 — parse then compare against MAGIC_NUMBER;
    /// buffer advances only on successful parse.
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(v) = parse_from::<[u8; 8]>(buffer) else {
            npu_vm_log!(error, "Failed to parse magic number from buffer"); // magic_number.cpp:34
            return false;
        };
        self.value = v;
        if self.value != MAGIC_NUMBER {
            npu_vm_log!(error, "Magic number does not match expected value"); // magic_number.cpp:37
            return false;
        }
        true
    }

    /// magic_number.cpp:43-52 — hex bytes to stdout. Returns the string for
    /// tests; `print` writes it.
    pub fn to_display(&self, indent_level: usize) -> String {
        let mut out = String::new();
        super::print_utils::print_indent_to(&mut out, indent_level);
        for b in &self.value {
            let _ = write!(out, "{} ", super::print_utils::to_hex(*b));
        }
        out
    }

    pub fn print(&self, indent_level: usize) {
        print!("{}", self.to_display(indent_level));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_bytes() {
        assert_eq!(&MAGIC_NUMBER[..7], b"NPUByte");
        assert_eq!(MAGIC_NUMBER[7], 0);
    }

    #[test]
    fn roundtrip_and_validate() {
        let mut buf = Vec::new();
        MagicNumber::new(MAGIC_NUMBER).append_to(&mut buf);
        assert_eq!(buf.len(), MagicNumber::get_binary_size());

        let mut m = MagicNumber::default();
        let mut s = Span::new(&buf);
        assert!(m.parse_from(&mut s));
        assert_eq!(*m.value(), MAGIC_NUMBER);
        assert!(s.empty());
    }

    #[test]
    fn wrong_magic_rejected() {
        let mut buf = MAGIC_NUMBER;
        buf[0] = b'X';
        let mut m = MagicNumber::default();
        let mut s = Span::new(&buf);
        // parse succeeds (8 bytes) then the compare fails (magic_number.cpp:37)
        assert!(!m.parse_from(&mut s));
    }

    #[test]
    fn short_buffer_rejected() {
        let buf = [1u8, 2, 3];
        let mut m = MagicNumber::default();
        let mut s = Span::new(&buf);
        assert!(!m.parse_from(&mut s));
    }
}
