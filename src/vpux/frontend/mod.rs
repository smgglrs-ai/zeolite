//! The OV-IR entry point: the vcl marshalling format + the IE import
//! target (wave 2 fills the deserializer).
//!
//! The vcl C ABI receives the model as a flat byte stream assembled from
//! the OV IR xml + bin. The format was reverse-engineered from the
//! reference (frontend/xml_deserializer.cpp:76-160) and is now pinned as
//! the harness contract:
//!
//!   vcl_version_info_t {u16 major; u16 minor;}   // 8.5
//!   uint32 num_elements = 2
//!   uint64 xml_size;  uint8 xml[xml_size]
//!   uint64 bin_size;  uint8 bin[bin_size]
//!
//! [`marshal_ov_ir`] is byte-exactly this layout — the golden generator
//! and (eventually) the translated compiler's frontend entry share it.
//!
//! The deserializer itself (frontend/xml_deserializer.cpp, 8.4k l of
//! frontend/ tree) parses the xml into IE-dialect ops (IE.cpp). Wave 2.

/// xml_deserializer.cpp:76-160 — assemble the vcl model_ir stream.
/// `version` must match what vclGetVersion reports as the API version the
/// loader accepts (8.5 for the 1.39.1 / UD2026.44 compiler).
pub fn marshal_ov_ir(version: (u16, u16), xml: &[u8], bin: &[u8]) -> Vec<u8> {
    let mut ir = Vec::with_capacity(24 + xml.len() + bin.len());
    ir.extend_from_slice(&version.0.to_le_bytes());
    ir.extend_from_slice(&version.1.to_le_bytes());
    ir.extend_from_slice(&2u32.to_le_bytes());
    ir.extend_from_slice(&(xml.len() as u64).to_le_bytes());
    ir.extend_from_slice(xml);
    ir.extend_from_slice(&(bin.len() as u64).to_le_bytes());
    ir.extend_from_slice(bin);
    ir
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marshalling_layout() {
        // The oracle harness (zoracle_attn.cpp) builds exactly this byte
        // layout; pinned byte-for-byte on a small case.
        let ir = marshal_ov_ir((8, 5), b"<net/>", b"BIN");
        assert_eq!(
            ir,
            vec![
                0x08, 0x00, 0x05, 0x00, // vcl_version 8.5
                0x02, 0x00, 0x00, 0x00, // num_elements 2
                0x06, 0, 0, 0, 0, 0, 0, 0, // xml size
                b'<', b'n', b'e', b't', b'/', b'>', 0x03, 0, 0, 0, 0, 0, 0, 0, // bin size
                b'B', b'I', b'N',
            ]
        );
    }
}
