//! section_header_table.hpp + section_header_table.cpp
//! (section_header_table.hpp:24-183, section_header_table.cpp:22-298).

use super::magic_number::MagicNumber;
use super::print_utils::{print_indent_to, to_hex};
use super::serialization_utils::{append_value_to, parse_from};
use super::span::Span;
use super::version::Version;
use crate::npu_vm_log;
use std::fmt::Write;

/// section_header_table.hpp:95-102
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SectionType {
    FuncSection = 0x00,
    ConstantSection = 0x01,
    StringSection = 0x02,
    KernelSection = 0x03,
    TypeSection = 0x04,
    MetadataSection = 0x05,
}

impl SectionType {
    pub fn from_u8(v: u8) -> Option<SectionType> {
        match v {
            0x00..=0x05 => Some(unsafe { std::mem::transmute::<u8, SectionType>(v) }),
            _ => None,
        }
    }
}

/// section_header_table.hpp:104 / section_header_table.cpp:136-153
pub fn get_section_type_string(t: SectionType) -> String {
    match t {
        SectionType::FuncSection => "Function",
        SectionType::ConstantSection => "Constant",
        SectionType::StringSection => "String",
        SectionType::KernelSection => "Kernel",
        SectionType::TypeSection => "Type",
        SectionType::MetadataSection => "Metadata",
    }
    .to_string()
}

/// section_header_table.hpp:24-46 — the SectionInfo vtable. The two
/// concrete payloads live in SectionHeader::info as an enum (the Rust
/// replacement for unique_ptr<SectionInfo> + dynamic_cast).
#[derive(Debug, Clone)]
pub enum SectionInfo {
    /// section_header_table.hpp:48-70
    Function(FunctionSectionInfo),
    /// section_header_table.hpp:73-91
    Data(DataSectionInfo),
}

/// section_header_table.hpp:48-70
#[derive(Debug, Clone, Default)]
pub struct FunctionSectionInfo {
    pub num_functions: u64,
    pub entrypoint_function_index: u64,
    pub function_infos: Vec<FunctionInfo>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FunctionInfo {
    pub name_index: u64,            // section_header_table.hpp:52
    pub function_type_index: u64,   // :53
    pub num_general_registers: u64, // :54
    pub body_offset: u64,           // :55
    pub body_size: u64,             // :56
}

/// section_header_table.hpp:73-91
#[derive(Debug, Clone, Default)]
pub struct DataSectionInfo {
    pub num_data: u64,
    pub data_infos: Vec<DataInfo>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DataInfo {
    pub offset: u64, // section_header_table.hpp:80
    pub size: u64,   // :81
}

impl FunctionSectionInfo {
    /// section_header_table.cpp:22-28
    pub fn get_binary_size(&self) -> usize {
        8 * 2 + self.function_infos.len() * 8 * 5
    }

    /// section_header_table.cpp:29-39
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &self.num_functions);
        append_value_to(buffer, &self.entrypoint_function_index);
        for fi in &self.function_infos {
            append_value_to(buffer, &fi.name_index);
            append_value_to(buffer, &fi.function_type_index);
            append_value_to(buffer, &fi.num_general_registers);
            append_value_to(buffer, &fi.body_offset);
            append_value_to(buffer, &fi.body_size);
        }
    }

    /// section_header_table.cpp:41-67
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(num_functions) = parse_from::<u64>(buffer) else {
            npu_vm_log!(error, "Failed to parse numFunctions from buffer");
            return false;
        };
        self.num_functions = num_functions;
        let Some(ep) = parse_from::<u64>(buffer) else {
            npu_vm_log!(error, "Failed to parse entrypointFunctionIndex from buffer");
            return false;
        };
        self.entrypoint_function_index = ep;
        for i in 0..self.num_functions {
            let mut fi = FunctionInfo::default();
            macro_rules! field {
                ($f:ident, $msg:literal) => {
                    let Some(v) = parse_from::<u64>(buffer) else {
                        npu_vm_log!(error, concat!($msg, " from buffer, for function {}"), i);
                        return false;
                    };
                    fi.$f = v;
                };
            }
            field!(name_index, "Failed to parse nameIndex");
            field!(function_type_index, "Failed to parse functionTypeIndex");
            field!(num_general_registers, "Failed to parse numGeneralRegisters");
            field!(body_offset, "Failed to parse bodyOffset");
            field!(body_size, "Failed to parse bodySize");
            self.function_infos.push(fi);
        }
        true
    }

    /// section_header_table.cpp:78-92
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = writeln!(
            w,
            "Number of functions: {}, entrypoint function index: {}",
            self.num_functions, self.entrypoint_function_index
        );
        for fi in &self.function_infos {
            print_indent_to(w, indent_level + 1);
            let _ = writeln!(
                w,
                "Name index: {}, function type index: {}, num general registers: {}, body offset: {}, body size: {}",
                fi.name_index, fi.function_type_index, fi.num_general_registers, fi.body_offset, fi.body_size
            );
        }
    }
}

impl DataSectionInfo {
    /// section_header_table.cpp:93-96
    pub fn get_binary_size(&self) -> usize {
        8 + self.data_infos.len() * 16
    }

    /// section_header_table.cpp:98-104
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &self.num_data);
        for di in &self.data_infos {
            append_value_to(buffer, &di.offset);
            append_value_to(buffer, &di.size);
        }
    }

    /// section_header_table.cpp:106-124
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(num_data) = parse_from::<u64>(buffer) else {
            npu_vm_log!(error, "Failed to parse numData from buffer");
            return false;
        };
        self.num_data = num_data;
        for i in 0..self.num_data {
            let mut di = DataInfo::default();
            let Some(off) = parse_from::<u64>(buffer) else {
                npu_vm_log!(error, "Failed to parse offset from buffer, for data {}", i);
                return false;
            };
            di.offset = off;
            let Some(sz) = parse_from::<u64>(buffer) else {
                npu_vm_log!(error, "Failed to parse size from buffer, for data {}", i);
                return false;
            };
            di.size = sz;
            self.data_infos.push(di);
        }
        true
    }

    /// section_header_table.cpp:126-134
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = writeln!(w, "Number of entries: {}", self.num_data);
        for (i, di) in self.data_infos.iter().enumerate() {
            print_indent_to(w, indent_level + 1);
            let _ = writeln!(w, "Entry {} offset: {}, size: {}", i, di.offset, di.size);
        }
    }
}

impl SectionInfo {
    pub fn get_binary_size(&self) -> usize {
        match self {
            SectionInfo::Function(f) => f.get_binary_size(),
            SectionInfo::Data(d) => d.get_binary_size(),
        }
    }

    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        match self {
            SectionInfo::Function(f) => f.append_to(buffer),
            SectionInfo::Data(d) => d.append_to(buffer),
        }
    }

    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        match self {
            SectionInfo::Function(f) => f.parse_from(buffer),
            SectionInfo::Data(d) => d.parse_from(buffer),
        }
    }
}

/// section_header_table.hpp:109-141
#[derive(Debug, Clone)]
pub struct SectionHeader {
    pub section_type: SectionType,
    pub name_index: u64,
    pub offset: u64,
    pub size: u64,
    pub info: SectionInfo,
}

impl SectionHeader {
    pub fn new(
        section_type: SectionType,
        name_index: u64,
        offset: u64,
        size: u64,
        info: SectionInfo,
    ) -> Self {
        SectionHeader {
            section_type,
            name_index,
            offset,
            size,
            info,
        }
    }

    /// section_header_table.cpp:155-157
    pub fn get_binary_size(&self) -> usize {
        1 + 8 * 3 + self.info.get_binary_size()
    }

    /// section_header_table.cpp:159-165
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &(self.section_type as u8));
        append_value_to(buffer, &self.name_index);
        append_value_to(buffer, &self.offset);
        append_value_to(buffer, &self.size);
        self.info.append_to(buffer);
    }

    /// section_header_table.cpp:167-203
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(t) = parse_from::<u8>(buffer) else {
            npu_vm_log!(error, "Failed to parse type from buffer");
            return false;
        };
        let Some(section_type) = SectionType::from_u8(t) else {
            npu_vm_log!(error, "Unknown section type {}", t);
            return false;
        };
        self.section_type = section_type;
        let Some(name_index) = parse_from::<u64>(buffer) else {
            npu_vm_log!(error, "Failed to parse nameIndex from buffer");
            return false;
        };
        self.name_index = name_index;
        let Some(offset) = parse_from::<u64>(buffer) else {
            npu_vm_log!(error, "Failed to parse offset from buffer");
            return false;
        };
        self.offset = offset;
        let Some(size) = parse_from::<u64>(buffer) else {
            npu_vm_log!(error, "Failed to parse size from buffer");
            return false;
        };
        self.size = size;
        match section_type {
            SectionType::FuncSection => {
                let mut f = FunctionSectionInfo::default();
                if !f.parse_from(buffer) {
                    npu_vm_log!(error, "Failed to parse function section info from buffer");
                    return false;
                }
                self.info = SectionInfo::Function(f);
            }
            SectionType::ConstantSection
            | SectionType::KernelSection
            | SectionType::StringSection
            | SectionType::TypeSection
            | SectionType::MetadataSection => {
                let mut d = DataSectionInfo::default();
                if !d.parse_from(buffer) {
                    npu_vm_log!(error, "Failed to parse data section info from buffer");
                    return false;
                }
                self.info = SectionInfo::Data(d);
            }
        }
        true
    }

    /// section_header_table.cpp:207-213
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = writeln!(
            w,
            "Section type: {}, name index: {}, offset: {}, size: {}",
            get_section_type_string(self.section_type),
            self.name_index,
            self.offset,
            self.size
        );
        match &self.info {
            SectionInfo::Function(f) => f.print_to(w, indent_level + 1),
            SectionInfo::Data(d) => d.print_to(w, indent_level + 1),
        }
    }
}

impl Default for SectionHeader {
    fn default() -> Self {
        SectionHeader {
            section_type: SectionType::FuncSection,
            name_index: 0,
            offset: 0,
            size: 0,
            info: SectionInfo::Data(DataSectionInfo::default()),
        }
    }
}

/// section_header_table.hpp:143-183
#[derive(Debug, Clone, Default)]
pub struct SectionHeaderTable {
    num_sections: u64,
    section_headers: Vec<SectionHeader>,
}

impl SectionHeaderTable {
    pub fn get_section_headers(&self) -> &Vec<SectionHeader> {
        &self.section_headers // section_header_table.cpp:214-216
    }

    pub fn get_section_headers_mut(&mut self) -> &mut Vec<SectionHeader> {
        &mut self.section_headers // section_header_table.cpp:218-220
    }

    /// section_header_table.cpp:222-225
    pub fn add_section_header(&mut self, header: SectionHeader) {
        self.section_headers.push(header);
        self.num_sections += 1;
    }

    /// section_header_table.cpp:227-233
    pub fn get_binary_size(&self) -> usize {
        let mut size = 8; // sizeof(_numSections)
        for header in &self.section_headers {
            size += header.get_binary_size();
        }
        size
    }

    /// section_header_table.cpp:235-256 — assigns absolute file offsets in
    /// the fixed order functions, constants, kernels, strings, types,
    /// metadata; payloads start after magic + version + the table itself.
    pub fn compute_offsets(&mut self) {
        let mut current_offset = (MagicNumber::get_binary_size()
            + Version::get_binary_size()
            + self.get_binary_size()) as u64;
        for section_type in [
            SectionType::FuncSection,
            SectionType::ConstantSection,
            SectionType::KernelSection,
            SectionType::StringSection,
            SectionType::TypeSection,
            SectionType::MetadataSection,
        ] {
            for header in &mut self.section_headers {
                if header.section_type == section_type {
                    header.offset = current_offset;
                    current_offset += header.size;
                }
            }
        }
    }

    /// section_header_table.cpp:257-273
    pub fn append_to(&self, buffer: &mut Vec<u8>) {
        append_value_to(buffer, &self.num_sections);
        for section_type in [
            SectionType::FuncSection,
            SectionType::ConstantSection,
            SectionType::KernelSection,
            SectionType::StringSection,
            SectionType::TypeSection,
            SectionType::MetadataSection,
        ] {
            for header in &self.section_headers {
                if header.section_type == section_type {
                    header.append_to(buffer);
                }
            }
        }
    }

    /// section_header_table.cpp:275-291
    pub fn parse_from<'a>(&mut self, buffer: &mut Span<'a, u8>) -> bool {
        let Some(file_num_sections) = parse_from::<u64>(buffer) else {
            npu_vm_log!(error, "Failed to parse numSections from buffer");
            return false;
        };
        for i in 0..file_num_sections {
            let mut header = SectionHeader::default();
            if !header.parse_from(buffer) {
                npu_vm_log!(error, "Failed to parse section header {} from buffer", i);
                return false;
            }
            self.add_section_header(header);
        }
        true
    }

    /// section_header_table.cpp:292-298
    pub fn print_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = writeln!(w, "Number of sections: {}", self.num_sections);
        for header in &self.section_headers {
            header.print_to(w, indent_level + 1);
        }
    }
}

// to_hex used by tests mirroring the C++ print paths
#[allow(dead_code)]
fn _unused(b: u8) -> String {
    to_hex(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_table() -> SectionHeaderTable {
        let mut t = SectionHeaderTable::default();
        t.add_section_header(SectionHeader::new(
            SectionType::FuncSection,
            0,
            0,
            4,
            SectionInfo::Function(FunctionSectionInfo {
                num_functions: 1,
                entrypoint_function_index: 0,
                function_infos: vec![FunctionInfo {
                    name_index: 3,
                    function_type_index: 0,
                    num_general_registers: 8,
                    body_offset: 0,
                    body_size: 4,
                }],
            }),
        ));
        t.add_section_header(SectionHeader::new(
            SectionType::StringSection,
            1,
            0,
            6,
            SectionInfo::Data(DataSectionInfo {
                num_data: 1,
                data_infos: vec![DataInfo { offset: 0, size: 6 }],
            }),
        ));
        t
    }

    #[test]
    fn roundtrip_table() {
        let t = sample_table();
        let mut buf = Vec::new();
        t.append_to(&mut buf);
        assert_eq!(buf.len(), t.get_binary_size());

        let mut t2 = SectionHeaderTable::default();
        let mut s = Span::new(&buf);
        assert!(t2.parse_from(&mut s));
        assert!(s.empty());
        assert_eq!(t2.get_section_headers().len(), 2);
        assert_eq!(
            t2.get_section_headers()[0].section_type,
            SectionType::FuncSection
        );
        match &t2.get_section_headers()[0].info {
            SectionInfo::Function(f) => {
                assert_eq!(f.num_functions, 1);
                assert_eq!(f.function_infos[0].num_general_registers, 8);
            }
            _ => panic!("wrong info kind"),
        }
    }

    #[test]
    fn offsets_follow_header_size_and_order() {
        let mut t = sample_table();
        let hdr_size = t.get_binary_size();
        t.compute_offsets();
        let expected_start = (8 + 6 + hdr_size) as u64;
        let func = &t.get_section_headers()[0];
        let string = &t.get_section_headers()[1];
        assert_eq!(func.offset, expected_start); // functions first
        assert_eq!(string.offset, expected_start + func.size); // then strings
    }

    #[test]
    fn unknown_section_type_rejected() {
        let mut buf = Vec::new();
        append_value_to(&mut buf, &9u8); // invalid type
        let mut h = SectionHeader::default();
        let mut s = Span::new(&buf);
        assert!(!h.parse_from(&mut s));
    }

    #[test]
    fn section_type_strings() {
        assert_eq!(
            get_section_type_string(SectionType::FuncSection),
            "Function"
        );
        assert_eq!(
            get_section_type_string(SectionType::MetadataSection),
            "Metadata"
        );
    }
}
