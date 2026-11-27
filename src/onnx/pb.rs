//! Protobuf wire-format subset, read-only: varint, fixed32/fixed64 and
//! length-delimited fields — everything onnx.proto3 uses (proto3 has no
//! groups). Hand-rolled because the repo has a zero-external-crate
//! discipline (TRANSLATION_PLAN.md: libc only); linking libprotobuf or a
//! Rust protobuf crate would violate it. The reference is the protobuf
//! wire-format spec (developers.google.com/protocol-buffers/docs/encoding);
//! onnx.proto3 field semantics live in proto.rs.

use std::fmt;

pub const WIRE_VARINT: u32 = 0;
pub const WIRE_FIXED64: u32 = 1;
pub const WIRE_LEN: u32 = 2;
pub const WIRE_SGROUP: u32 = 3; // proto2 groups — never valid in onnx.proto3
pub const WIRE_EGROUP: u32 = 4;
pub const WIRE_FIXED32: u32 = 5;

/// A varint may be at most 10 bytes; the 10th byte may only carry bit 63.
pub const VARINT_MAX_BYTES: usize = 10;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PbError {
    /// Buffer ended inside a varint / fixed-width value.
    Truncated,
    /// More than 10 bytes, or a 10th byte carrying bits above 2^63.
    OverlongVarint,
    /// A length-delimited length that exceeds the remaining buffer.
    LengthOutOfBounds(u64),
    /// Field number 0 is reserved in the wire format.
    FieldNumberZero,
    /// A wire type this parser does not accept for the field.
    BadWireType(u32),
    /// A string field that is not valid UTF-8.
    BadUtf8,
}

impl fmt::Display for PbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PbError::Truncated => write!(f, "truncated input"),
            PbError::OverlongVarint => write!(f, "overlong varint (>64 bits)"),
            PbError::LengthOutOfBounds(n) => {
                write!(f, "length-delimited length {n} exceeds remaining buffer")
            }
            PbError::FieldNumberZero => write!(f, "field number 0 is reserved"),
            PbError::BadWireType(w) => write!(f, "unsupported wire type {w}"),
            PbError::BadUtf8 => write!(f, "string field is not valid UTF-8"),
        }
    }
}

/// A wire-format error annotated with the byte offset where it was detected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PbErrorAt {
    pub kind: PbError,
    pub offset: usize,
}

impl fmt::Display for PbErrorAt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.kind, self.offset)
    }
}

pub type PbResult<T> = Result<T, PbErrorAt>;

/// Read-only cursor over a wire-format buffer. Field values are pulled by
/// the caller after reading a tag; unknown fields are NOT skipped here —
/// proto.rs rejects them (a parser that silently drops fields is worse
/// than none).
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }

    /// LEB128 base-128 varint. Rejects >10 bytes and a 10th byte with bits
    /// above bit 63 (the spec's u64 ceiling).
    pub fn varint(&mut self) -> PbResult<u64> {
        let start = self.pos;
        let mut result: u64 = 0;
        for i in 0..VARINT_MAX_BYTES {
            let Some(&b) = self.buf.get(self.pos) else {
                return Err(PbErrorAt {
                    kind: PbError::Truncated,
                    offset: start,
                });
            };
            self.pos += 1;
            if i == VARINT_MAX_BYTES - 1 && (b & 0x7f) > 1 {
                return Err(PbErrorAt {
                    kind: PbError::OverlongVarint,
                    offset: self.pos - 1,
                });
            }
            result |= ((b & 0x7f) as u64) << (i * 7);
            if b & 0x80 == 0 {
                return Ok(result);
            }
        }
        Err(PbErrorAt {
            kind: PbError::OverlongVarint,
            offset: start,
        })
    }

    /// Field key: `(field_number << 3) | wire_type`.
    pub fn tag(&mut self) -> PbResult<(u32, u32)> {
        let off = self.pos;
        let key = self.varint()?;
        let field = (key >> 3) as u32;
        if field == 0 {
            return Err(PbErrorAt {
                kind: PbError::FieldNumberZero,
                offset: off,
            });
        }
        Ok((field, (key & 7) as u32))
    }

    pub fn fixed32(&mut self) -> PbResult<u32> {
        let off = self.pos;
        let mut b = [0u8; 4];
        for v in b.iter_mut() {
            let Some(&x) = self.buf.get(self.pos) else {
                return Err(PbErrorAt {
                    kind: PbError::Truncated,
                    offset: off,
                });
            };
            *v = x;
            self.pos += 1;
        }
        Ok(u32::from_le_bytes(b))
    }

    pub fn fixed64(&mut self) -> PbResult<u64> {
        let off = self.pos;
        let mut b = [0u8; 8];
        for v in b.iter_mut() {
            let Some(&x) = self.buf.get(self.pos) else {
                return Err(PbErrorAt {
                    kind: PbError::Truncated,
                    offset: off,
                });
            };
            *v = x;
            self.pos += 1;
        }
        Ok(u64::from_le_bytes(b))
    }

    /// Length-delimited payload, bounds-checked against the remaining buffer.
    pub fn len_delim(&mut self) -> PbResult<&'a [u8]> {
        let off = self.pos;
        let len = self.varint()? as usize;
        if self.buf.len() - self.pos < len {
            return Err(PbErrorAt {
                kind: PbError::LengthOutOfBounds(len as u64),
                offset: off,
            });
        }
        let s = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(s)
    }

    /// Length-delimited string with a UTF-8 check.
    pub fn string(&mut self) -> PbResult<&'a str> {
        let off = self.pos;
        let s = self.len_delim()?;
        std::str::from_utf8(s).map_err(|_| PbErrorAt {
            kind: PbError::BadUtf8,
            offset: off,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint_ok(bytes: &[u8], expect: u64) {
        let mut r = Reader::new(bytes);
        assert_eq!(r.varint().unwrap(), expect, "bytes {bytes:02x?}");
        assert!(r.at_end());
    }

    #[test]
    fn varint_single_byte() {
        varint_ok(&[0x00], 0);
        varint_ok(&[0x01], 1);
        varint_ok(&[0x7f], 127);
    }

    #[test]
    fn varint_multi_byte() {
        varint_ok(&[0x80, 0x01], 128);
        varint_ok(&[0xac, 0x02], 300); // the spec's canonical example
        varint_ok(&[0xff, 0xff, 0xff, 0xff, 0x0f], 0xffff_ffff);
        varint_ok(
            &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01],
            u64::MAX,
        );
    }

    #[test]
    fn varint_truncated() {
        let mut r = Reader::new(&[0x80]);
        assert_eq!(
            r.varint(),
            Err(PbErrorAt {
                kind: PbError::Truncated,
                offset: 0
            })
        );
    }

    #[test]
    fn varint_overlong_eleven_bytes() {
        let bytes = [0xffu8; 11];
        let mut r = Reader::new(&bytes);
        assert_eq!(r.varint().unwrap_err().kind, PbError::OverlongVarint);
    }

    #[test]
    fn varint_overlong_tenth_byte() {
        // 10 bytes, the last carrying bits above bit 63.
        let mut bytes = [0xffu8; 10];
        bytes[9] = 0x02;
        let mut r = Reader::new(&bytes);
        assert_eq!(r.varint().unwrap_err().kind, PbError::OverlongVarint);
    }

    #[test]
    fn varint_max_value_roundtrip_position() {
        // u64::MAX encoded then read: reader must stop exactly at the end.
        let mut r = Reader::new(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]);
        assert_eq!(r.varint().unwrap(), u64::MAX);
        assert_eq!(r.pos(), 10);
    }

    #[test]
    fn tag_decodes_field_and_wire_type() {
        let mut r = Reader::new(&[(7 << 3) | 2, 0x05, 1, 2, 3, 4, 5]);
        assert_eq!(r.tag().unwrap(), (7, WIRE_LEN));
        assert_eq!(r.len_delim().unwrap(), &[1, 2, 3, 4, 5]);
        assert!(r.at_end());
    }

    #[test]
    fn tag_field_number_zero_rejected() {
        let mut r = Reader::new(&[0x00]);
        assert_eq!(
            r.tag(),
            Err(PbErrorAt {
                kind: PbError::FieldNumberZero,
                offset: 0
            })
        );
    }

    #[test]
    fn fixed32_little_endian() {
        let mut r = Reader::new(&[0x44, 0x33, 0x22, 0x11]);
        assert_eq!(r.fixed32().unwrap(), 0x1122_3344);
        assert!(r.at_end());
    }

    #[test]
    fn fixed64_little_endian() {
        let mut r = Reader::new(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(r.fixed64().unwrap(), 0x0807_0605_0403_0201);
    }

    #[test]
    fn fixed_truncated() {
        let mut r = Reader::new(&[1, 2, 3]);
        assert_eq!(r.fixed32().unwrap_err().kind, PbError::Truncated);
        let mut r = Reader::new(&[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(r.fixed64().unwrap_err().kind, PbError::Truncated);
    }

    #[test]
    fn len_delim_exact_bounds() {
        let mut r = Reader::new(&[0x03, b'a', b'b', b'c']);
        assert_eq!(r.len_delim().unwrap(), b"abc");
        assert!(r.at_end());
    }

    #[test]
    fn len_delim_out_of_bounds() {
        let mut r = Reader::new(&[0x05, b'a']);
        assert_eq!(
            r.len_delim(),
            Err(PbErrorAt {
                kind: PbError::LengthOutOfBounds(5),
                offset: 0
            })
        );
    }

    #[test]
    fn string_utf8_checked() {
        let mut r = Reader::new(&[0x01, 0xff]);
        assert_eq!(r.string().unwrap_err().kind, PbError::BadUtf8);
        let mut r = Reader::new(&[0x02, b'o', b'k']);
        assert_eq!(r.string().unwrap(), "ok");
    }

    #[test]
    fn sequential_fields() {
        // varint field 1, then a length-delimited field 2.
        let bytes = [0x08, 0x96, 0x01, 0x12, 0x02, b'h', b'i'];
        let mut r = Reader::new(&bytes);
        assert_eq!(r.tag().unwrap(), (1, WIRE_VARINT));
        assert_eq!(r.varint().unwrap(), 150);
        assert_eq!(r.tag().unwrap(), (2, WIRE_LEN));
        assert_eq!(r.string().unwrap(), "hi");
        assert!(r.at_end());
    }
}
