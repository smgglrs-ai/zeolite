//! type_section.hpp + type_section.cpp
//! (type_section.hpp:21-149, type_section.cpp:59-351).

use super::except::{vm_error, VmError};
use super::print_utils::print_indent_to;
use super::section_header_table::{SectionHeaderTable, SectionInfo, SectionType};
use super::serialization_utils::{append_value_to, parse_from};
use super::span::Span;
use crate::npu_vm_log;
use std::fmt::Write;

/// type_section.hpp:21-27
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TypeCode {
    Integer = 0x01,
    Float = 0x02,
    Opaque = 0x03,
    Buffer = 0x04,
    Function = 0x05,
}

impl TypeCode {
    pub fn from_u8(v: u8) -> Option<TypeCode> {
        match v {
            0x01..=0x05 => Some(unsafe { std::mem::transmute::<u8, TypeCode>(v) }),
            _ => None,
        }
    }
}

/// type_section.hpp:29-38. `Unknown(u8)` is the Rust rendering of the C++
/// enum read via memcpy (parseValueFrom accepts any byte); it preserves the
/// raw wire value so append_to round-trips unknown formats byte-exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatTypeFormat {
    Ieee754,
    BFloat,
    TFloat,
    E4m3,
    E5m2,
    E2m1,
    E8m0,
    Nf4,
    Unknown(u8),
}

/// type_section.hpp:40-58
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IntegerType {
    pub bit_width: u8,
    pub is_signed: u8,
}

impl IntegerType {
    pub fn get_type_code(&self) -> TypeCode {
        TypeCode::Integer
    }
    pub fn get_bit_width(&self) -> u8 {
        self.bit_width
    }
    pub fn get_signed(&self) -> u8 {
        self.is_signed
    }

    /// type_section.cpp:59-64
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &(TypeCode::Integer as u8));
        append_value_to(buffer, &self.bit_width);
        append_value_to(buffer, &self.is_signed);
    }

    /// type_section.cpp:65-76
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(bw) = parse_from::<u8>(buffer) else {
            npu_vm_log!(error, "Failed to parse IntegerType bitWidth from buffer");
            return false;
        };
        self.bit_width = bw;
        let Some(s) = parse_from::<u8>(buffer) else {
            npu_vm_log!(error, "Failed to parse IntegerType isSigned from buffer");
            return false;
        };
        self.is_signed = s;
        true
    }

    /// type_section.cpp:77-81
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = write!(
            w,
            "{}{}",
            if self.is_signed != 0 { "i" } else { "u" },
            self.bit_width
        );
    }
}

/// type_section.hpp:60-75
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatType {
    pub bit_width: u8,
    pub format: FloatTypeFormat,
}

impl FloatType {
    pub fn get_type_code(&self) -> TypeCode {
        TypeCode::Float
    }
    pub fn get_bit_width(&self) -> u8 {
        self.bit_width
    }

    /// type_section.cpp:82-88
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &(TypeCode::Float as u8));
        append_value_to(buffer, &self.bit_width);
        append_value_to(buffer, &self.format.wire_value());
    }

    /// type_section.cpp:100-112 — raw u8 format; unknown wire values are
    /// preserved (the C++ memcpy-enum accepts any byte).
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(bw) = parse_from::<u8>(buffer) else {
            npu_vm_log!(error, "Failed to parse FloatType bitWidth from buffer");
            return false;
        };
        self.bit_width = bw;
        let Some(f) = parse_from::<u8>(buffer) else {
            npu_vm_log!(error, "Failed to parse FloatType format from buffer");
            return false;
        };
        self.format = float_type_format_from_wire(f);
        true
    }

    /// type_section.cpp:114-133
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = write!(w, "float{}", self.bit_width);
        let fmt_name = match self.format {
            FloatTypeFormat::Ieee754 => " (IEEE754)".to_string(),
            FloatTypeFormat::BFloat => " (BFloat)".to_string(),
            FloatTypeFormat::TFloat => " (TFloat)".to_string(),
            FloatTypeFormat::E4m3 => " (E4M3)".to_string(),
            FloatTypeFormat::E5m2 => " (E5M2)".to_string(),
            FloatTypeFormat::E2m1 => " (E2M1)".to_string(),
            FloatTypeFormat::E8m0 => " (E8M0)".to_string(),
            FloatTypeFormat::Nf4 => " (NF4)".to_string(),
            FloatTypeFormat::Unknown(_) => " (Unknown format)".to_string(), // type_section.cpp:130-131
        };
        let _ = write!(w, "{}", fmt_name);
    }
}

fn float_type_format_from_wire(v: u8) -> FloatTypeFormat {
    match v {
        0x00 => FloatTypeFormat::Ieee754,
        0x01 => FloatTypeFormat::BFloat,
        0x02 => FloatTypeFormat::TFloat,
        0x03 => FloatTypeFormat::E4m3,
        0x04 => FloatTypeFormat::E5m2,
        0x05 => FloatTypeFormat::E2m1,
        0x06 => FloatTypeFormat::E8m0,
        0x07 => FloatTypeFormat::Nf4,
        other => FloatTypeFormat::Unknown(other),
    }
}

impl FloatTypeFormat {
    pub fn wire_value(&self) -> u8 {
        match *self {
            FloatTypeFormat::Ieee754 => 0x00,
            FloatTypeFormat::BFloat => 0x01,
            FloatTypeFormat::TFloat => 0x02,
            FloatTypeFormat::E4m3 => 0x03,
            FloatTypeFormat::E5m2 => 0x04,
            FloatTypeFormat::E2m1 => 0x05,
            FloatTypeFormat::E8m0 => 0x06,
            FloatTypeFormat::Nf4 => 0x07,
            FloatTypeFormat::Unknown(raw) => raw,
        }
    }
}

/// type_section.hpp:77-91
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpaqueType {
    pub bit_width: u8,
}

impl OpaqueType {
    pub fn get_type_code(&self) -> TypeCode {
        TypeCode::Opaque
    }
    pub fn get_bit_width(&self) -> u8 {
        self.bit_width
    }

    /// type_section.cpp:139-142
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &(TypeCode::Opaque as u8));
        append_value_to(buffer, &self.bit_width);
    }

    /// type_section.cpp:147-152
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        match parse_from::<u8>(buffer) {
            Some(bw) => {
                self.bit_width = bw;
                true
            }
            None => {
                npu_vm_log!(error, "Failed to parse OpaqueType bitWidth from buffer");
                false
            }
        }
    }

    /// type_section.cpp:154-157
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = write!(w, "opaque<{}>", self.bit_width);
    }
}

/// type_section.hpp:93-109
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BufferType {
    pub data_type_index: u64,
    pub rank: u8,
    pub shape: Vec<i64>,   // -1 = dynamic
    pub strides: Vec<i64>, // -1 = dynamic
}

impl BufferType {
    pub const MAX_RANK: i64 = u8::MAX as i64; // type_section.hpp:96

    pub fn get_type_code(&self) -> TypeCode {
        TypeCode::Buffer
    }

    /// type_section.cpp:190-203
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &(TypeCode::Buffer as u8));
        append_value_to(buffer, &self.data_type_index);
        append_value_to(buffer, &self.rank);
        for dim in &self.shape {
            append_value_to(buffer, dim);
        }
        for stride in &self.strides {
            append_value_to(buffer, stride);
        }
    }

    /// type_section.cpp:221-247
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(dti) = parse_from::<u64>(buffer) else {
            npu_vm_log!(
                error,
                "Failed to parse BufferType dataTypeIndex from buffer"
            );
            return false;
        };
        self.data_type_index = dti;
        let Some(rank) = parse_from::<u8>(buffer) else {
            npu_vm_log!(error, "Failed to parse BufferType rank from buffer");
            return false;
        };
        self.rank = rank;
        self.shape = vec![0; rank as usize];
        self.strides = vec![0; rank as usize];
        for i in 0..rank as usize {
            match parse_from::<i64>(buffer) {
                Some(d) => self.shape[i] = d,
                None => {
                    npu_vm_log!(error, "Failed to parse BufferType shape dimension {}", i);
                    return false;
                }
            }
        }
        for i in 0..rank as usize {
            match parse_from::<i64>(buffer) {
                Some(d) => self.strides[i] = d,
                None => {
                    npu_vm_log!(error, "Failed to parse BufferType stride dimension {}", i);
                    return false;
                }
            }
        }
        true
    }

    /// type_section.cpp:249-266
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = write!(
            w,
            "buffer<typeIndex={}, rank={}, shape=[",
            self.data_type_index, self.rank
        );
        for (i, d) in self.shape.iter().enumerate() {
            if i != 0 {
                let _ = write!(w, ",");
            }
            let _ = write!(w, "{}", d);
        }
        let _ = write!(w, "], strides=[");
        for (i, d) in self.strides.iter().enumerate() {
            if i != 0 {
                let _ = write!(w, ",");
            }
            let _ = write!(w, "{}", d);
        }
        let _ = write!(w, "]>");
    }
}

/// type_section.hpp:111-122
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FunctionType {
    pub param_type_indices: Vec<u64>,
    pub result_type_indices: Vec<u64>,
}

impl FunctionType {
    pub fn get_type_code(&self) -> TypeCode {
        TypeCode::Function
    }

    /// type_section.cpp:268-280
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &(TypeCode::Function as u8));
        append_value_to(buffer, &(self.param_type_indices.len() as u16));
        for p in &self.param_type_indices {
            append_value_to(buffer, p);
        }
        append_value_to(buffer, &(self.result_type_indices.len() as u16));
        for r in &self.result_type_indices {
            append_value_to(buffer, r);
        }
    }

    /// type_section.cpp:289-313
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(num_params) = parse_from::<u16>(buffer) else {
            npu_vm_log!(error, "Failed to parse FunctionType numParams from buffer");
            return false;
        };
        self.param_type_indices = vec![0; num_params as usize];
        for i in 0..num_params as usize {
            match parse_from::<u64>(buffer) {
                Some(p) => self.param_type_indices[i] = p,
                None => {
                    npu_vm_log!(error, "Failed to parse FunctionType paramTypeIndex {}", i);
                    return false;
                }
            }
        }
        let Some(num_results) = parse_from::<u16>(buffer) else {
            npu_vm_log!(error, "Failed to parse FunctionType numResults from buffer");
            return false;
        };
        self.result_type_indices = vec![0; num_results as usize];
        for i in 0..num_results as usize {
            match parse_from::<u64>(buffer) {
                Some(r) => self.result_type_indices[i] = r,
                None => {
                    npu_vm_log!(error, "Failed to parse FunctionType resultTypeIndex {}", i);
                    return false;
                }
            }
        }
        true
    }

    /// type_section.cpp:315-330
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = write!(w, "function<params=[");
        for (i, p) in self.param_type_indices.iter().enumerate() {
            if i != 0 {
                let _ = write!(w, ",");
            }
            let _ = write!(w, "{}", p);
        }
        let _ = write!(w, "], results=[");
        for (i, r) in self.result_type_indices.iter().enumerate() {
            if i != 0 {
                let _ = write!(w, ",");
            }
            let _ = write!(w, "{}", r);
        }
        let _ = write!(w, "]>");
    }
}

/// type_section.hpp:124-130 — the std::variant. FunctionType is excluded
/// (see the C++ note at type_section.hpp:125-128).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Integer(IntegerType),
    Float(FloatType),
    Opaque(OpaqueType),
    Buffer(BufferType),
}

impl Default for Type {
    fn default() -> Self {
        Type::Integer(IntegerType::default()) // type_section.hpp:129
    }
}

/// type_section.cpp:332-338
pub fn get_type_code(t: &Type) -> TypeCode {
    match t {
        Type::Integer(i) => i.get_type_code(),
        Type::Float(f) => f.get_type_code(),
        Type::Opaque(o) => o.get_type_code(),
        Type::Buffer(b) => b.get_type_code(),
    }
}

/// type_section.cpp:340-351 — throws for BUFFER/FUNCTION.
pub fn get_bit_width(t: &Type) -> Result<u8, VmError> {
    match t {
        Type::Integer(i) => Ok(i.bit_width),
        Type::Float(f) => Ok(f.bit_width),
        Type::Opaque(o) => Ok(o.bit_width),
        Type::Buffer(_) => Err(vm_error(format!(
            "Unsupported type code for getBitWidth: {}",
            get_type_code(t) as u64
        ))),
    }
}

/// type_section.cpp:353-359 — throws unless INTEGER.
pub fn is_type_signed(t: &Type) -> Result<bool, VmError> {
    if get_type_code(t) != TypeCode::Integer {
        return Err(vm_error(format!(
            "isTypeSigned is only applicable to integer types, but got type code: {}",
            get_type_code(t) as u64
        )));
    }
    Ok(matches!(t, Type::Integer(i) if i.is_signed != 0))
}

/// type_section.cpp:361-366
pub fn lookup_type_byte_size(type_byte_sizes: &[u16], type_index: i64) -> u16 {
    if type_index < 0 || type_index as usize >= type_byte_sizes.len() {
        return 0;
    }
    type_byte_sizes[type_index as usize]
}

/// type_section.cpp:29-55 — extractPrimitiveTypeByteSize (anonymous ns).
fn extract_primitive_type_byte_size(
    type_code: TypeCode,
    type_data: &mut Span<u8>,
    type_index: usize,
) -> Option<u16> {
    match type_code {
        TypeCode::Integer => {
            let mut t = IntegerType::default();
            if !t.parse_from(type_data) {
                npu_vm_log!(error, "Failed to parse integer type entry {}", type_index);
                return None;
            }
            Some((t.bit_width as u16).div_ceil(8))
        }
        TypeCode::Float => {
            let mut t = FloatType {
                bit_width: 0,
                format: FloatTypeFormat::Ieee754,
            };
            if !t.parse_from(type_data) {
                npu_vm_log!(error, "Failed to parse float type entry {}", type_index);
                return None;
            }
            Some((t.bit_width as u16).div_ceil(8))
        }
        TypeCode::Opaque => {
            let mut t = OpaqueType::default();
            if !t.parse_from(type_data) {
                npu_vm_log!(error, "Failed to parse opaque type entry {}", type_index);
                return None;
            }
            Some((t.bit_width as u16).div_ceil(8))
        }
        _ => Some(0), // BUFFER / FUNCTION -> 0 (type_section.cpp:52-53)
    }
}

/// type_section.cpp:368-411 — extractTypeByteSizes.
pub fn extract_type_byte_sizes(
    section_header_table: &SectionHeaderTable,
    sections: &[Span<u8>],
) -> Option<Vec<u16>> {
    let section_headers = section_header_table.get_section_headers();
    let num_type_sections = section_headers
        .iter()
        .filter(|h| h.section_type == SectionType::TypeSection)
        .count();
    if num_type_sections > 1 {
        npu_vm_log!(
            error,
            "Expected at most one Type section, but found {}",
            num_type_sections
        );
        return None;
    }

    let mut type_byte_sizes = Vec::new();
    for (header_idx, header) in section_headers.iter().enumerate() {
        if header.section_type != SectionType::TypeSection {
            continue;
        }
        let type_section_info = match &header.info {
            SectionInfo::Data(d) => d,
            _ => {
                npu_vm_log!(
                    error,
                    "Type section header does not contain data section info"
                );
                return None;
            }
        };
        if header_idx >= sections.len() {
            npu_vm_log!(error, "Type section header has no payload");
            return None;
        }
        let section = sections[header_idx];
        for (type_index, data_info) in type_section_info.data_infos.iter().enumerate() {
            if data_info.size == 0
                || data_info.offset > section.size() as u64
                || data_info.size > section.size() as u64 - data_info.offset
            {
                npu_vm_log!(error, "Type entry {} exceeds section bounds", type_index);
                return None;
            }
            let type_span = section.subspan(data_info.offset as usize, data_info.size as usize);
            // C++ static_cast accepts any byte; unknown codes hit the
            // default arm -> byte size 0 (type_section.cpp:52-53).
            let type_code = match TypeCode::from_u8(*type_span.at(0)) {
                Some(c) => c,
                None => {
                    type_byte_sizes.push(0);
                    continue;
                }
            };
            let mut type_data = type_span.subspan(1, super::span::DYNAMIC_EXTENT);
            let byte_size =
                extract_primitive_type_byte_size(type_code, &mut type_data, type_index)?;
            type_byte_sizes.push(byte_size);
        }
    }
    Some(type_byte_sizes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_roundtrip_and_display() {
        let t = IntegerType {
            bit_width: 32,
            is_signed: 1,
        };
        let mut buf = Vec::new();
        t.append_to(&mut buf);
        assert_eq!(buf, vec![0x01, 32, 1]);
        let mut t2 = IntegerType::default();
        // parseFrom consumes bitWidth+isSigned; the type code byte is eaten
        // by the caller (as printType/getDataSectionEntry do in C++)
        let full = Span::new(&buf);
        let mut s = full.subspan(1, crate::npu_vm::span::DYNAMIC_EXTENT);
        assert!(t2.parse_from(&mut s));
        assert_eq!(t2, t);
        let mut out = String::new();
        t2.print_to(&mut out, 0);
        assert_eq!(out, "i32");
    }

    #[test]
    fn float_roundtrip() {
        let t = FloatType {
            bit_width: 16,
            format: FloatTypeFormat::BFloat,
        };
        let mut buf = Vec::new();
        t.append_to(&mut buf);
        assert_eq!(buf, vec![0x02, 16, 0x01]);
        let full = Span::new(&buf);
        let mut s = full.subspan(1, crate::npu_vm::span::DYNAMIC_EXTENT);
        let mut t2 = FloatType {
            bit_width: 0,
            format: FloatTypeFormat::Ieee754,
        };
        assert!(t2.parse_from(&mut s));
        assert_eq!(t2, t);
    }

    #[test]
    fn buffer_roundtrip() {
        let t = BufferType {
            data_type_index: 2,
            rank: 2,
            shape: vec![1, -1],
            strides: vec![-1, 4],
        };
        let mut buf = Vec::new();
        t.append_to(&mut buf);
        let full = Span::new(&buf);
        let mut s = full.subspan(1, crate::npu_vm::span::DYNAMIC_EXTENT);
        let mut t2 = BufferType::default();
        assert!(t2.parse_from(&mut s));
        assert_eq!(t2, t);
        assert!(s.empty());
        assert_eq!(BufferType::MAX_RANK, 255);
    }

    #[test]
    fn function_type_roundtrip() {
        let t = FunctionType {
            param_type_indices: vec![0, 1],
            result_type_indices: vec![2],
        };
        let mut buf = Vec::new();
        t.append_to(&mut buf);
        let full = Span::new(&buf);
        let mut s = full.subspan(1, crate::npu_vm::span::DYNAMIC_EXTENT);
        let mut t2 = FunctionType::default();
        assert!(t2.parse_from(&mut s));
        assert_eq!(t2, t);
    }

    #[test]
    fn bit_width_and_signed() {
        let t = Type::Integer(IntegerType {
            bit_width: 8,
            is_signed: 1,
        });
        assert_eq!(get_bit_width(&t).unwrap(), 8);
        assert!(is_type_signed(&t).unwrap());
        let t = Type::Buffer(BufferType::default());
        assert!(get_bit_width(&t).is_err());
        assert!(is_type_signed(&t).is_err());
    }

    #[test]
    fn byte_size_lookup() {
        let sizes = [1u16, 2, 4];
        assert_eq!(lookup_type_byte_size(&sizes, 0), 1);
        assert_eq!(lookup_type_byte_size(&sizes, 2), 4);
        assert_eq!(lookup_type_byte_size(&sizes, -1), 0);
        assert_eq!(lookup_type_byte_size(&sizes, 3), 0);
    }

    #[test]
    fn extract_byte_sizes_from_sections() {
        // Build: one type section with two entries (i32, f16).
        let mut entry0 = Vec::new();
        IntegerType {
            bit_width: 32,
            is_signed: 1,
        }
        .append_to(&mut entry0);
        let mut entry1 = Vec::new();
        FloatType {
            bit_width: 16,
            format: FloatTypeFormat::Ieee754,
        }
        .append_to(&mut entry1);
        let payload = [entry0.clone(), entry1.clone()].concat();

        let mut table = crate::npu_vm::section_header_table::SectionHeaderTable::default();
        table.add_section_header(crate::npu_vm::section_header_table::SectionHeader::new(
            SectionType::TypeSection,
            0,
            0,
            payload.len() as u64,
            SectionInfo::Data(DataSectionInfoShim {
                num_data: 2,
                data_infos: vec![
                    crate::npu_vm::section_header_table::DataInfo {
                        offset: 0,
                        size: entry0.len() as u64,
                    },
                    crate::npu_vm::section_header_table::DataInfo {
                        offset: entry0.len() as u64,
                        size: entry1.len() as u64,
                    },
                ],
            }),
        ));
        let sections = [Span::new(&payload)];
        let sizes = extract_type_byte_sizes(&table, &sections).unwrap();
        assert_eq!(sizes, vec![4u16, 2]);
    }

    use crate::npu_vm::section_header_table::DataSectionInfo as DataSectionInfoShim;
}
