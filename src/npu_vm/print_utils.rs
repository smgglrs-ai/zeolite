//! print_utils.hpp + print_utils.cpp — printIndent / toHex / formatVector /
//! formatPtrVectorContent (print_utils.hpp:17-42, print_utils.cpp:16-33).

use std::fmt::Write;

/// print_utils.hpp:17-22 — 2 spaces per indent level, to stdout. The
/// `print_to` variant exists for tests; `print` keeps the C++ stdout
/// destination.
pub fn print_indent_to(w: &mut dyn Write, indent_level: usize) {
    const NUM_SPACES: usize = 2; // print_utils.hpp:19
    for _ in 0..indent_level * NUM_SPACES {
        let _ = write!(w, " ");
    }
}

pub fn print_indent(indent_level: usize) {
    let mut out = String::new();
    print_indent_to(&mut out, indent_level);
    print!("{}", out);
}

/// print_utils.cpp:16-21 — two-digit uppercase hex, zero-padded.
pub fn to_hex(byte: u8) -> String {
    format!("{:02X}", byte)
}

/// print_utils.hpp:26-37 — "[v0, v1, ...]" via operator<<.
pub fn format_vector<T: std::fmt::Display>(values: &[T]) -> String {
    let mut stream = String::new();
    stream.push('[');
    for (i, v) in values.iter().enumerate() {
        if i != 0 {
            let _ = write!(stream, ", ");
        }
        let _ = write!(stream, "{}", v);
    }
    stream.push(']');
    stream
}

/// print_utils.cpp:22-33 — dereferences each int64_t* and formats the
/// pointees. Rust: takes the values the pointers would alias.
pub fn format_ptr_vector_content(values: &[i64]) -> String {
    format_vector(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_hex_two_digits() {
        assert_eq!(to_hex(0x00), "00");
        assert_eq!(to_hex(0x0a), "0A");
        assert_eq!(to_hex(0xff), "FF");
    }

    #[test]
    fn indent() {
        let mut s = String::new();
        print_indent_to(&mut s, 2);
        assert_eq!(s, "    ");
    }

    #[test]
    fn vector_format() {
        assert_eq!(format_vector(&[1, 2, 3]), "[1, 2, 3]");
        assert_eq!(format_vector::<u8>(&[]), "[]");
        assert_eq!(format_ptr_vector_content(&&[5i64, 6][..]), "[5, 6]");
    }
}
