//! version.hpp + version.cpp — bytecode format version
//! (version.hpp:18-86, version.cpp:18-42).

use super::serialization_utils::{append_value_to, parse_from};
use super::span::Span;
use crate::npu_vm_log;

pub const VERSION_SIZE: u8 = 3; // version.hpp:18

/// version.hpp:20-86
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct Version {
    version: [u16; VERSION_SIZE as usize], // {major, minor, patch}
}

impl Version {
    pub fn new(major: u16, minor: u16, patch: u16) -> Self {
        Version {
            version: [major, minor, patch],
        }
    }

    /// version.hpp:31-33 — getMinSupportedVersion
    pub fn get_min_supported_version() -> Version {
        Version::new(1, 0, 0)
    }

    pub fn get_major(&self) -> u16 {
        self.version[0]
    }
    pub fn get_minor(&self) -> u16 {
        self.version[1]
    }
    pub fn get_patch(&self) -> u16 {
        self.version[2]
    }
    pub fn get_full_version(&self) -> &[u16; VERSION_SIZE as usize] {
        &self.version
    }

    /// version.hpp:47-49 — resetPatchNumber
    pub fn reset_patch_number(&self) -> Version {
        Version::new(self.get_major(), self.get_minor(), 0)
    }

    /// version.cpp:18-21 — sizeof(std::array<uint16_t,3>) = 6 bytes.
    pub fn get_binary_size() -> usize {
        6
    }

    /// version.cpp:23-25
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &self.version);
    }

    /// version.cpp:27-33
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        match parse_from::<[u16; 3]>(buffer) {
            Some(v) => {
                self.version = v;
                true
            }
            None => {
                npu_vm_log!(error, "Failed to parse version from buffer");
                false
            }
        }
    }

    /// version.cpp:35-40 — "major.minor.patch"
    pub fn to_display(&self, indent_level: usize) -> String {
        let mut out = String::new();
        super::print_utils::print_indent_to(&mut out, indent_level);
        use std::fmt::Write;
        let _ = write!(
            out,
            "{}.{}.{}",
            self.get_major(),
            self.get_minor(),
            self.get_patch()
        );
        out
    }

    pub fn print(&self, indent_level: usize) {
        print!("{}", self.to_display(indent_level));
    }
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}.{}.{}",
            self.get_major(),
            self.get_minor(),
            self.get_patch()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordering_and_reset() {
        assert!(Version::new(1, 1, 0) > Version::new(1, 0, 9));
        assert!(Version::new(1, 0, 5) >= Version::new(1, 0, 5));
        assert_eq!(
            Version::new(1, 2, 9).reset_patch_number(),
            Version::new(1, 2, 0)
        );
        assert!(Version::new(0, 9, 9) < Version::get_min_supported_version());
    }

    #[test]
    fn roundtrip() {
        let mut buf = Vec::new();
        Version::new(1, 2, 3).append_to(&mut buf);
        assert_eq!(buf.len(), Version::get_binary_size());
        let mut v = Version::default();
        let mut s = Span::new(&buf);
        assert!(v.parse_from(&mut s));
        assert_eq!((v.get_major(), v.get_minor(), v.get_patch()), (1, 2, 3));
        assert!(s.empty());
    }

    #[test]
    fn display() {
        assert_eq!(Version::new(1, 2, 3).to_string(), "1.2.3");
    }
}
