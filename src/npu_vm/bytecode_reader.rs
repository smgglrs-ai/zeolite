//! bytecode_reader.hpp + bytecode_reader.cpp
//! (bytecode_reader.hpp:23-122, bytecode_reader.cpp:27-1168).
//!
//! The disassembler (printFunctionBody, bytecode_reader.cpp:44-739) is
//! rendered as a mnemonic table + operand decoding per the C++ switch;
//! variadic opcodes (kernel.create / cmd_list.add_kernel / call / retv /
//! buffer.*) get dedicated arms exactly as in the C++.

use super::instructions::*;
use super::magic_number::MagicNumber;
use super::print_utils::{print_indent_to, to_hex};
use super::section_header_table::{
    get_section_type_string, SectionHeader, SectionHeaderTable, SectionInfo, SectionType,
};
use super::span::Span;
use super::type_section::{BufferType, FloatType, FunctionType, IntegerType, OpaqueType, TypeCode};
use super::version::Version;
use crate::npu_vm_log;
use std::fmt::Write;

/// bytecode_reader.hpp:23-122
pub struct BytecodeReader<'a> {
    bytecode: Span<'a, u8>,
    magic_number: MagicNumber,
    version: Version,
    section_header_table: SectionHeaderTable,
    sections: Vec<Span<'a, u8>>,
}

impl<'a> BytecodeReader<'a> {
    /// bytecode_reader.hpp:50-52
    pub fn new(bytecode: Span<'a, u8>) -> Self {
        BytecodeReader {
            bytecode,
            magic_number: MagicNumber::default(),
            version: Version::default(),
            section_header_table: SectionHeaderTable::default(),
            sections: Vec::new(),
        }
    }

    /// bytecode_reader.cpp:859-861
    pub fn get_min_supported_version() -> Version {
        Version::new(1, 0, 0)
    }

    /// bytecode_reader.cpp:863-865
    pub fn get_max_supported_version() -> Version {
        Version::new(1, 2, 0)
    }

    /// bytecode_reader.cpp:867-869
    pub fn get_section_header_table(&self) -> &SectionHeaderTable {
        &self.section_header_table
    }

    pub fn get_section_header_table_mut(&mut self) -> &mut SectionHeaderTable {
        &mut self.section_header_table
    }

    /// bytecode_reader.cpp:871-873
    pub fn get_sections(&self) -> &Vec<Span<'a, u8>> {
        &self.sections
    }

    /// bytecode_reader.cpp:875-923 — getDataSectionEntry.
    pub fn get_data_section_entry(
        &self,
        section_type: SectionType,
        entry_index: usize,
    ) -> Span<'a, u8> {
        let section_headers = self.section_header_table.get_section_headers();
        for (i, header) in section_headers.iter().enumerate() {
            if header.section_type != section_type {
                continue;
            }
            let data_section_info = match &header.info {
                SectionInfo::Data(d) => d,
                _ => {
                    npu_vm_log!(
                        error,
                        "Section header for section of type {} does not contain data section info",
                        section_type as u64
                    );
                    return Span::new(&[]);
                }
            };
            if entry_index as u64 >= data_section_info.num_data {
                npu_vm_log!(
                    error,
                    "Entry index {} out of bounds for section with {} entries",
                    entry_index,
                    data_section_info.num_data
                );
                return Span::new(&[]);
            }
            if entry_index >= data_section_info.data_infos.len() {
                npu_vm_log!(
                    error,
                    "Entry index {} out of bounds for section with {} data infos",
                    entry_index,
                    data_section_info.data_infos.len()
                );
                return Span::new(&[]);
            }
            if i >= self.sections.len() {
                npu_vm_log!(
                    error,
                    "Could not find associated section with section header {}",
                    i
                );
                return Span::new(&[]);
            }
            let data_info = &data_section_info.data_infos[entry_index];
            let section_content = self.sections[i];
            if data_info.offset > section_content.size() as u64
                || data_info.size > section_content.size() as u64 - data_info.offset
            {
                npu_vm_log!(
                    error,
                    "Entry with offset {} and size {} exceeds section bounds",
                    data_info.offset,
                    data_info.size
                );
                return Span::new(&[]);
            }
            return section_content.subspan(data_info.offset as usize, data_info.size as usize);
        }
        Span::new(&[])
    }

    /// bytecode_reader.cpp:925-936 — getString (drops the trailing NUL).
    pub fn get_string(&self, string_index: usize) -> Option<String> {
        let string_entry = self.get_data_section_entry(SectionType::StringSection, string_index);
        if string_entry.empty() {
            return None;
        }
        let mut string_size = string_entry.size();
        if string_size > 0 && *string_entry.at(string_size - 1) == 0 {
            string_size -= 1;
        }
        Some(String::from_utf8_lossy(string_entry.subspan(0, string_size).data()).into_owned())
    }

    /// bytecode_reader.cpp:938-948 — getFunctionType.
    pub fn get_function_type(&self, type_index: usize) -> Option<FunctionType> {
        let mut type_entry = self.get_data_section_entry(SectionType::TypeSection, type_index);
        if type_entry.empty() {
            return None;
        }
        let type_code = TypeCode::from_u8(*type_entry.at(0))?;
        if type_code != TypeCode::Function {
            npu_vm_log!(
                error,
                "Type entry at index {} has invalid type code {}, expected FUNCTION type code",
                type_index,
                type_code as u8
            );
            return None;
        }
        type_entry = type_entry.subspan(1, super::span::DYNAMIC_EXTENT);
        let mut func_type = FunctionType::default();
        if !func_type.parse_from(&mut type_entry) {
            npu_vm_log!(
                error,
                "Failed to parse function type at index {}",
                type_index
            );
            return None;
        }
        Some(func_type)
    }

    /// bytecode_reader.cpp:949-986 — isVersionSupported (static).
    pub fn is_version_supported_bytes(
        bytecode: Span<u8>,
        min_version: Version,
        max_version: Version,
    ) -> bool {
        let mut buffer = bytecode;
        let mut magic_number = MagicNumber::default();
        if !magic_number.parse_from(&mut buffer) {
            npu_vm_log!(error, "Failed to parse magic number");
            return false;
        }
        let mut version = Version::default();
        if !version.parse_from(&mut buffer) {
            npu_vm_log!(error, "Failed to parse version");
            return false;
        }
        // Patch version ignored (bytecode_reader.cpp:969-971)
        let max_version = max_version.reset_patch_number();
        let min_version = min_version.reset_patch_number();
        let bytecode_version = version.reset_patch_number();
        if bytecode_version > max_version {
            npu_vm_log!(
                error,
                "Bytecode version {} exceeds VM version {}. The bytecode requires a newer VM than the one available",
                version,
                max_version
            );
            return false;
        }
        if bytecode_version < min_version {
            npu_vm_log!(
                error,
                "Bytecode version {} is below the minimum supported version {}. This bytecode format has been deprecated",
                version,
                min_version
            );
            return false;
        }
        true
    }

    /// bytecode_reader.cpp:988-990
    pub fn is_version_supported(&self) -> bool {
        Self::is_version_supported_bytes(
            self.bytecode,
            Self::get_min_supported_version(),
            Self::get_max_supported_version(),
        )
    }

    /// bytecode_reader.cpp:992-1013 — parseFileHeader.
    fn parse_file_header(&mut self) -> bool {
        let mut buffer = self.bytecode;
        if !self.magic_number.parse_from(&mut buffer) {
            npu_vm_log!(error, "Failed to parse magic number");
            return false;
        }
        if !self.version.parse_from(&mut buffer) {
            npu_vm_log!(error, "Failed to parse version");
            return false;
        }
        if !self.section_header_table.parse_from(&mut buffer) {
            npu_vm_log!(error, "Failed to parse section header table");
            return false;
        }
        true
    }

    /// bytecode_reader.cpp:1015-1032 — parseSections.
    fn parse_sections(&mut self) -> bool {
        let bytecode_buffer = self.bytecode;
        for header in self.section_header_table.get_section_headers() {
            let (offset, size) = (header.offset, header.size);
            if offset > bytecode_buffer.size() as u64
                || size > bytecode_buffer.size() as u64 - offset
            {
                npu_vm_log!(
                    error,
                    "Section of type {} has invalid offset {} and size {} that exceed bytecode buffer (size {})",
                    header.section_type as u64,
                    offset,
                    size,
                    bytecode_buffer.size()
                );
                return false;
            }
            self.sections
                .push(bytecode_buffer.subspan(offset as usize, size as usize));
        }
        true
    }

    /// bytecode_reader.cpp:1103-1116 — parseFile.
    pub fn parse_file(&mut self) -> bool {
        if !self.is_version_supported() {
            return false;
        }
        if !self.parse_file_header() {
            npu_vm_log!(error, "Failed to parse file header");
            return false;
        }
        if !self.parse_sections() {
            npu_vm_log!(error, "Failed to parse sections");
            return false;
        }
        true
    }

    /// bytecode_reader.cpp:1118-1132 — printFileHeader.
    pub fn print_file_header_to(&self, w: &mut impl Write, indent_level: usize) {
        print_indent_to(w, indent_level);
        let _ = write!(w, "Magic Number: ");
        let _ = write!(w, "{}", self.magic_number.to_display(0));
        let _ = writeln!(w);
        print_indent_to(w, indent_level);
        let _ = write!(w, "Version: ");
        let _ = write!(w, "{}", self.version.to_display(0));
        let _ = writeln!(w);
        print_indent_to(w, indent_level);
        let _ = writeln!(w, "Section Header Table:");
        self.section_header_table.print_to(w, indent_level + 1);
    }

    /// bytecode_reader.cpp:1134-1166 — printFile.
    pub fn print_file_to(&self, w: &mut impl Write, print_full: bool, indent_level: usize) {
        self.print_file_header_to(w, indent_level);
        let mut type_idx_counters = [0usize; 6]; // per-SectionType counters
        let section_headers = self.section_header_table.get_section_headers();
        for i in 0..section_headers.len() {
            if i >= self.sections.len() {
                npu_vm_log!(
                    error,
                    "Could not find associated section with section header {}",
                    i
                );
                continue;
            }
            let section_content = self.sections[i];
            let header = &section_headers[i];
            let counter = &mut type_idx_counters[header.section_type as usize];
            match header.section_type {
                SectionType::FuncSection => {
                    self.print_function_section_to(
                        w,
                        header,
                        section_content,
                        *counter,
                        indent_level + 1,
                    );
                    *counter += 1;
                }
                SectionType::ConstantSection
                | SectionType::StringSection
                | SectionType::KernelSection
                | SectionType::TypeSection
                | SectionType::MetadataSection => {
                    self.print_data_section_to(
                        w,
                        header,
                        section_content,
                        *counter,
                        header.section_type,
                        print_full,
                        indent_level + 1,
                    );
                    *counter += 1;
                }
            }
        }
    }

    /// bytecode_reader.cpp:1034-1063 — printFunctionSection.
    fn print_function_section_to(
        &self,
        w: &mut impl Write,
        section_header: &SectionHeader,
        section_content: Span<'a, u8>,
        section_idx: usize,
        indent_level: usize,
    ) {
        print_indent_to(w, indent_level);
        let _ = writeln!(w, "Function section {}", section_idx);
        let func_section_info = match &section_header.info {
            SectionInfo::Function(f) => f,
            _ => {
                npu_vm_log!(error, "Function section header has invalid info type");
                return;
            }
        };
        for func_info in &func_section_info.function_infos {
            print_indent_to(w, indent_level + 1);
            let function_name = self.get_string(func_info.name_index as usize);
            if function_name.is_none() {
                npu_vm_log!(
                    error,
                    "Failed to retrieve function name string for function with name index {}",
                    func_info.name_index
                );
            }
            let _ = writeln!(
                w,
                "Function name: {}",
                function_name.as_deref().unwrap_or("<unknown>")
            );
            if func_info.body_offset > section_content.size() as u64
                || func_info.body_size > section_content.size() as u64 - func_info.body_offset
            {
                npu_vm_log!(
                    error,
                    "Function {} has invalid body offset {} and size {} that exceed section buffer (size {})",
                    function_name.as_deref().unwrap_or("<unknown>"),
                    func_info.body_offset,
                    func_info.body_size,
                    section_content.size()
                );
                continue;
            }
            let body = section_content
                .subspan(func_info.body_offset as usize, func_info.body_size as usize);
            print_function_body_to(w, body, indent_level + 2);
        }
    }

    /// bytecode_reader.cpp:1065-1101 — printDataSection.
    fn print_data_section_to(
        &self,
        w: &mut impl Write,
        section_header: &SectionHeader,
        section_content: Span<'a, u8>,
        section_idx: usize,
        section_type: SectionType,
        print_full: bool,
        indent_level: usize,
    ) {
        print_indent_to(w, indent_level);
        let _ = writeln!(
            w,
            "{} section {}",
            get_section_type_string(section_type),
            section_idx
        );
        let data_section_info = match &section_header.info {
            SectionInfo::Data(d) => d,
            _ => {
                npu_vm_log!(error, "Section header has invalid info type");
                return;
            }
        };
        for (cst_idx, data_info) in data_section_info.data_infos.iter().enumerate() {
            print_indent_to(w, indent_level + 1);
            let _ = write!(w, "{} {}: ", get_section_type_string(section_type), cst_idx);
            if data_info.offset > section_content.size() as u64
                || data_info.size > section_content.size() as u64 - data_info.offset
            {
                npu_vm_log!(
                    error,
                    "Entry with offset {} and size {} exceeds section bounds",
                    data_info.offset,
                    data_info.size
                );
                continue;
            }
            let content =
                section_content.subspan(data_info.offset as usize, data_info.size as usize);
            match section_type {
                SectionType::ConstantSection | SectionType::KernelSection => {
                    print_constant_to(w, content, print_full)
                }
                SectionType::StringSection => print_string_to(w, content),
                SectionType::TypeSection => print_type_to(w, content),
                SectionType::MetadataSection => {
                    let mut entry = content;
                    super::network_description::print_metadata_entry_to(w, &mut entry)
                }
                _ => {}
            }
            let _ = writeln!(w);
        }
    }
}

/// bytecode_reader.cpp:27-42 — checkInstructionInBounds.
fn check_instruction_in_bounds(function_body: Span<u8>, opcode: OpCode) -> bool {
    match get_instruction_size(opcode, function_body.data(), function_body.size()) {
        None => {
            npu_vm_log!(
                error,
                "Failed to decode instruction size for opcode {}: unknown opcode or malformed instruction body",
                opcode as u16
            );
            false
        }
        Some(size) => {
            if function_body.size() < size {
                npu_vm_log!(
                    error,
                    "Reached end of function body while decoding an instruction. This likely means the function body is malformed"
                );
                false
            } else {
                true
            }
        }
    }
}

/// bytecode_reader.cpp:44-739 — printFunctionBody (the disassembler).
pub fn print_function_body_to(w: &mut impl Write, mut body: Span<u8>, indent_level: usize) {
    fn print_instruction(w: &mut dyn Write, indent_level: usize, opcode: &str, operands: &[i64]) {
        print_indent_to(w, indent_level);
        let _ = write!(w, "{}", opcode);
        for (i, o) in operands.iter().enumerate() {
            let _ = write!(w, " {}", o);
            if i < operands.len() - 1 {
                let _ = write!(w, ",");
            }
        }
        let _ = writeln!(w);
    }

    while body.begin() && !body.empty() {
        if body.size() < OPCODE_SIZE {
            npu_vm_log!(
                error,
                "Reached end of function body while decoding an opcode. This likely means the function body is malformed."
            );
            break;
        }
        let Some(opcode) = get_opcode(body.data()) else {
            npu_vm_log!(
                error,
                "Unknown opcode {}",
                u16::from_le_bytes([body.data()[0], body.data()[1]])
            );
            return;
        };
        if !check_instruction_in_bounds(body, opcode) {
            break;
        }
        let b = body.data();
        // Simple 3-operand ALU forms (bytecode_reader.cpp:63-317 etc.)
        fn r3(w: &mut dyn Write, indent_level: usize, b: &[u8], name: &str) {
            print_instruction(
                w,
                indent_level,
                name,
                &[
                    get_operand(b, 0) as i64,
                    get_operand(b, 1) as i64,
                    get_operand(b, 2) as i64,
                ],
            );
        }
        fn r2(w: &mut dyn Write, indent_level: usize, b: &[u8], name: &str) {
            print_instruction(
                w,
                indent_level,
                name,
                &[get_operand(b, 0) as i64, get_operand(b, 1) as i64],
            );
        }
        let ok = match opcode {
            OpCode::AddI64 => {
                r3(w, indent_level, b, "add.i64");
                true
            }
            OpCode::MulI64 => {
                r3(w, indent_level, b, "mul.i64");
                true
            }
            OpCode::MinI64 => {
                r3(w, indent_level, b, "min.i64");
                true
            }
            OpCode::MaxI64 => {
                r3(w, indent_level, b, "max.i64");
                true
            }
            OpCode::CmpI64 => {
                print_instruction(
                    w,
                    indent_level,
                    "cmp.i64",
                    &[
                        get_operand(b, 0) as i64,
                        get_operand(b, 1) as i64,
                        get_operand(b, 2) as i64,
                        get_operand(b, 3) as i64,
                    ],
                );
                true
            }
            OpCode::CmpF64 => {
                print_instruction(
                    w,
                    indent_level,
                    "cmp.f64",
                    &[
                        get_operand(b, 0) as i64,
                        get_operand(b, 1) as i64,
                        get_operand(b, 2) as i64,
                        get_operand(b, 3) as i64,
                    ],
                );
                true
            }
            OpCode::SubI64 => {
                r3(w, indent_level, b, "sub.i64");
                true
            }
            OpCode::DivI64 => {
                r3(w, indent_level, b, "div.i64");
                true
            }
            OpCode::DivU64 => {
                r3(w, indent_level, b, "div.u64");
                true
            }
            OpCode::MinU64 => {
                r3(w, indent_level, b, "min.u64");
                true
            }
            OpCode::AddU64 => {
                r3(w, indent_level, b, "add.u64");
                true
            }
            OpCode::MaxU64 => {
                r3(w, indent_level, b, "max.u64");
                true
            }
            OpCode::MulU64 => {
                r3(w, indent_level, b, "mul.u64");
                true
            }
            OpCode::RemU64 => {
                r3(w, indent_level, b, "rem.u64");
                true
            }
            OpCode::SubU64 => {
                r3(w, indent_level, b, "sub.u64");
                true
            }
            OpCode::RemI64 => {
                r3(w, indent_level, b, "rem.i64");
                true
            }
            OpCode::AbsI64 => {
                r2(w, indent_level, b, "abs.i64");
                true
            }
            OpCode::And64 => {
                r3(w, indent_level, b, "and.64");
                true
            }
            OpCode::Not64 => {
                r2(w, indent_level, b, "not.64");
                true
            }
            OpCode::Or64 => {
                r3(w, indent_level, b, "or.64");
                true
            }
            OpCode::Xor64 => {
                r3(w, indent_level, b, "xor.64");
                true
            }
            OpCode::Sll64 => {
                r3(w, indent_level, b, "sll.64");
                true
            }
            OpCode::Srl64 => {
                r3(w, indent_level, b, "srl.64");
                true
            }
            OpCode::Sra64 => {
                r3(w, indent_level, b, "sra.64");
                true
            }
            OpCode::CmdListCreate => {
                print_instruction(
                    w,
                    indent_level,
                    "cmd_list.create",
                    &[get_operand(b, 0) as i64],
                );
                true
            }
            OpCode::CmdListClose => {
                print_instruction(
                    w,
                    indent_level,
                    "cmd_list.close",
                    &[get_operand(b, 0) as i64],
                );
                true
            }
            OpCode::CmdListExec => {
                print_instruction(
                    w,
                    indent_level,
                    "cmd_list.exec",
                    &[get_operand(b, 0) as i64, get_operand(b, 1) as i64],
                );
                true
            }
            OpCode::CmdListAddKernel => {
                // bytecode_reader.cpp:167-199
                let cmd_list_reg = get_operand(b, 0) as i64;
                let kernel_reg = get_operand(b, 1) as i64;
                let num_signal_events = get_operand(b, 2);
                if num_signal_events < 0 {
                    npu_vm_log!(
                        error,
                        "Malformed cmd_list.add_kernel instruction: negative signal-event count"
                    );
                    return;
                }
                let mut operands = vec![cmd_list_reg, kernel_reg, num_signal_events as i64];
                for i in 0..num_signal_events {
                    operands.push(get_operand(b, (3 + i) as usize) as i64);
                }
                let num_wait_events = get_operand(b, (3 + num_signal_events) as usize);
                if num_wait_events < 0 {
                    npu_vm_log!(
                        error,
                        "Malformed cmd_list.add_kernel instruction: negative wait-event count"
                    );
                    return;
                }
                operands.push(num_wait_events as i64);
                for i in 0..num_wait_events {
                    operands.push(get_operand(b, (4 + num_signal_events + i) as usize) as i64);
                }
                print_instruction(w, indent_level, "cmd_list.add_kernel", &operands);
                true
            }
            OpCode::KernelCreate => {
                // bytecode_reader.cpp:201-233
                let dst = get_operand(b, 0) as i64;
                let kidx = get_operand(b, 1) as i64;
                let kname_idx = get_operand(b, 2) as i64;
                let num_inputs = get_operand(b, 3);
                if num_inputs < 0 {
                    npu_vm_log!(
                        error,
                        "Malformed kernel.create instruction: negative input count {}",
                        num_inputs
                    );
                    return;
                }
                let mut operands = vec![dst, kidx, kname_idx, num_inputs as i64];
                const INPUTS_OFFSET: usize = 4;
                for i in 0..num_inputs as usize {
                    operands.push(get_operand(b, INPUTS_OFFSET + i) as i64);
                }
                let outputs_count_offset = INPUTS_OFFSET + num_inputs as usize;
                let num_outputs = get_operand(b, outputs_count_offset);
                if num_outputs < 0 {
                    npu_vm_log!(
                        error,
                        "Malformed kernel.create instruction: negative output count {}",
                        num_outputs
                    );
                    return;
                }
                operands.push(num_outputs as i64);
                let outputs_offset = outputs_count_offset + 1;
                for i in 0..num_outputs as usize {
                    operands.push(get_operand(b, outputs_offset + i) as i64);
                }
                print_instruction(w, indent_level, "kernel.create", &operands);
                true
            }
            OpCode::Select => {
                print_instruction(
                    w,
                    indent_level,
                    "select",
                    &[
                        get_operand(b, 0) as i64,
                        get_operand(b, 1) as i64,
                        get_operand(b, 2) as i64,
                        get_operand(b, 3) as i64,
                    ],
                );
                true
            }
            OpCode::Call => {
                // bytecode_reader.cpp:235-265
                let func_idx_reg = get_operand(b, 0) as i64;
                let n = get_operand(b, 1);
                if n < 0 {
                    npu_vm_log!(
                        error,
                        "Malformed call instruction: negative destination register count"
                    );
                    return;
                }
                let mut operands = vec![func_idx_reg, n as i64];
                for i in 0..n {
                    operands.push(get_operand(b, (2 + i) as usize) as i64);
                }
                let m = get_operand(b, (2 + n) as usize);
                if m < 0 {
                    npu_vm_log!(
                        error,
                        "Malformed call instruction: negative argument register count"
                    );
                    return;
                }
                operands.push(m as i64);
                for i in 0..m {
                    operands.push(get_operand(b, (3 + n + i) as usize) as i64);
                }
                print_instruction(w, indent_level, "call", &operands);
                true
            }
            OpCode::Ret => {
                print_instruction(w, indent_level, "ret", &[]);
                true
            }
            OpCode::Retv => {
                // bytecode_reader.cpp:267-274
                let n = get_operand(b, 0);
                let mut operands = vec![n as i64];
                for i in 0..n.max(0) as usize {
                    operands.push(get_operand(b, 1 + i) as i64);
                }
                print_instruction(w, indent_level, "retv", &operands);
                true
            }
            OpCode::Set => {
                print_instruction(
                    w,
                    indent_level,
                    "set",
                    &[get_operand(b, 0) as i64, get_operand(b, 1) as i64],
                );
                true
            }
            OpCode::SetImm => {
                print_instruction(
                    w,
                    indent_level,
                    "set.imm",
                    &[get_operand(b, 0) as i64, get_64bit_imm(b, 1)],
                );
                true
            }
            OpCode::Assert => {
                print_instruction(
                    w,
                    indent_level,
                    "assert",
                    &[get_operand(b, 0) as i64, get_operand(b, 1) as i64],
                );
                true
            }
            OpCode::BufferCreate => {
                // bytecode_reader.cpp:294-304
                let mut operands = vec![get_operand(b, 0) as i64, get_operand(b, 1) as i64];
                let rank = get_operand(b, 2);
                operands.push(rank as i64);
                for i in 0..2 * rank {
                    operands.push(get_operand(b, (3 + i) as usize) as i64);
                }
                print_instruction(w, indent_level, "buffer.create", &operands);
                true
            }
            OpCode::BufferFromConst => {
                // bytecode_reader.cpp:306-318
                let mut operands = vec![
                    get_operand(b, 0) as i64,
                    get_operand(b, 1) as i64,
                    get_operand(b, 2) as i64,
                ];
                let rank = get_operand(b, 3);
                operands.push(rank as i64);
                for i in 0..2 * rank {
                    operands.push(get_operand(b, (4 + i) as usize) as i64);
                }
                print_instruction(w, indent_level, "buffer.from_const", &operands);
                true
            }
            OpCode::BufferGetDim => {
                r3(w, indent_level, b, "buffer.get_dim");
                true
            }
            OpCode::BufferLoad => {
                // bytecode_reader.cpp:320-330
                let mut operands = vec![get_operand(b, 0) as i64, get_operand(b, 1) as i64];
                let rank = get_operand(b, 2);
                operands.push(rank as i64);
                for i in 0..rank {
                    operands.push(get_operand(b, (3 + i) as usize) as i64);
                }
                print_instruction(w, indent_level, "buffer.load", &operands);
                true
            }
            OpCode::BufferSubview => {
                // bytecode_reader.cpp:332-344
                let mut operands = vec![get_operand(b, 0) as i64, get_operand(b, 1) as i64];
                let rank = get_operand(b, 2);
                operands.push(rank as i64);
                const OFFSETS_START: usize = 3;
                for i in 0..3 * rank {
                    operands.push(get_operand(b, OFFSETS_START + i as usize) as i64);
                }
                print_instruction(w, indent_level, "buffer.subview", &operands);
                true
            }
            OpCode::BufferView => {
                // bytecode_reader.cpp:346-360
                let mut operands = vec![
                    get_operand(b, 0) as i64,
                    get_operand(b, 1) as i64,
                    get_operand(b, 2) as i64,
                    get_operand(b, 3) as i64,
                ];
                let rank = get_operand(b, 4);
                operands.push(rank as i64);
                const SHAPE_START: usize = 5;
                for i in 0..2 * rank {
                    operands.push(get_operand(b, SHAPE_START + i as usize) as i64);
                }
                print_instruction(w, indent_level, "buffer.view", &operands);
                true
            }
            OpCode::BufferStore => {
                // bytecode_reader.cpp:362-372
                let mut operands = vec![get_operand(b, 0) as i64, get_operand(b, 1) as i64];
                let rank = get_operand(b, 2);
                operands.push(rank as i64);
                for i in 0..rank {
                    operands.push(get_operand(b, (3 + i) as usize) as i64);
                }
                print_instruction(w, indent_level, "buffer.store", &operands);
                true
            }
            OpCode::BufferCopy => {
                r2(w, indent_level, b, "buffer.copy");
                true
            }
            OpCode::AddF64 => {
                r3(w, indent_level, b, "add.f64");
                true
            }
            OpCode::SubF64 => {
                r3(w, indent_level, b, "sub.f64");
                true
            }
            OpCode::MulF64 => {
                r3(w, indent_level, b, "mul.f64");
                true
            }
            OpCode::DivF64 => {
                r3(w, indent_level, b, "div.f64");
                true
            }
            OpCode::RemF64 => {
                r3(w, indent_level, b, "rem.f64");
                true
            }
            OpCode::MaxF64 => {
                r3(w, indent_level, b, "max.f64");
                true
            }
            OpCode::MinF64 => {
                r3(w, indent_level, b, "min.f64");
                true
            }
            OpCode::AbsF64 => {
                r2(w, indent_level, b, "abs.f64");
                true
            }
            OpCode::NegF64 => {
                r2(w, indent_level, b, "neg.f64");
                true
            }
            OpCode::CeilF64 => {
                r2(w, indent_level, b, "ceil.f64");
                true
            }
            OpCode::FloorF64 => {
                r2(w, indent_level, b, "floor.f64");
                true
            }
            OpCode::RoundF64 => {
                print_instruction(
                    w,
                    indent_level,
                    "round.f64",
                    &[
                        get_operand(b, 0) as i64,
                        get_operand(b, 1) as i64,
                        get_operand(b, 2) as i64,
                    ],
                );
                true
            }
            OpCode::Jmp => {
                print_instruction(w, indent_level, "jmp", &[get_64bit_imm(b, 0)]);
                true
            }
            OpCode::Je => {
                let offset = get_64bit_imm(b, 0);
                let lhs = get_i16_at(b, OPCODE_SIZE + 8);
                let rhs = get_i16_at(b, OPCODE_SIZE + 8 + 2);
                print_instruction(w, indent_level, "je", &[offset, lhs as i64, rhs as i64]);
                true
            }
            OpCode::Jne => {
                let offset = get_64bit_imm(b, 0);
                let lhs = get_i16_at(b, OPCODE_SIZE + 8);
                let rhs = get_i16_at(b, OPCODE_SIZE + 8 + 2);
                print_instruction(w, indent_level, "jne", &[offset, lhs as i64, rhs as i64]);
                true
            }
            OpCode::ConvertI8ToF32
            | OpCode::ConvertI8ToF64
            | OpCode::ConvertI16ToI8
            | OpCode::ConvertI16ToF32
            | OpCode::ConvertI16ToF64
            | OpCode::ConvertI32ToI8
            | OpCode::ConvertI32ToI16
            | OpCode::ConvertI32ToF32
            | OpCode::ConvertI32ToF64
            | OpCode::ConvertI64ToI8
            | OpCode::ConvertI64ToI16
            | OpCode::ConvertI64ToI32
            | OpCode::ConvertI64ToF32
            | OpCode::ConvertI64ToF64
            | OpCode::ConvertF32ToI8
            | OpCode::ConvertF32ToI16
            | OpCode::ConvertF32ToI32
            | OpCode::ConvertF32ToI64
            | OpCode::ConvertF32ToF64
            | OpCode::ConvertF64ToI8
            | OpCode::ConvertF64ToI16
            | OpCode::ConvertF64ToI32
            | OpCode::ConvertF64ToI64
            | OpCode::ConvertF64ToF32 => {
                // bytecode_reader.cpp:394-681 — all converts are dst+src
                let name = convert_mnemonic(opcode);
                print_instruction(
                    w,
                    indent_level,
                    name,
                    &[get_operand(b, 0) as i64, get_operand(b, 1) as i64],
                );
                true
            }
        };
        if !ok {
            // unreachable: every OpCode arm above handled; unknown values
            // were rejected at get_opcode
            npu_vm_log!(error, "Unknown opcode {}", opcode as u16);
            return;
        }
        let Some(instruction_size) = get_instruction_size(opcode, body.data(), body.size()) else {
            npu_vm_log!(
                error,
                "Failed to decode instruction size for opcode {}. This likely means the instruction encoding is malformed",
                opcode as u16
            );
            return;
        };
        body = body.subspan(instruction_size, super::span::DYNAMIC_EXTENT);
    }
}

/// bytecode_reader.cpp:394-681 — the convert.* mnemonic table.
fn convert_mnemonic(op: OpCode) -> &'static str {
    use OpCode::*;
    match op {
        ConvertI8ToF32 => "convert.i8tof32",
        ConvertI8ToF64 => "convert.i8tof64",
        ConvertI16ToI8 => "convert.i16toi8",
        ConvertI16ToF32 => "convert.i16tof32",
        ConvertI16ToF64 => "convert.i16tof64",
        ConvertI32ToI8 => "convert.i32toi8",
        ConvertI32ToI16 => "convert.i32toi16",
        ConvertI32ToF32 => "convert.i32tof32",
        ConvertI32ToF64 => "convert.i32tof64",
        ConvertI64ToI8 => "convert.i64toi8",
        ConvertI64ToI16 => "convert.i64toi16",
        ConvertI64ToI32 => "convert.i64toi32",
        ConvertI64ToF32 => "convert.i64tof32",
        ConvertI64ToF64 => "convert.i64tof64",
        ConvertF32ToI8 => "convert.f32toi8",
        ConvertF32ToI16 => "convert.f32toi16",
        ConvertF32ToI32 => "convert.f32toi32",
        ConvertF32ToI64 => "convert.f32toi64",
        ConvertF32ToF64 => "convert.f32tof64",
        ConvertF64ToI8 => "convert.f64toi8",
        ConvertF64ToI16 => "convert.f64toi16",
        ConvertF64ToI32 => "convert.f64toi32",
        ConvertF64ToI64 => "convert.f64toi64",
        ConvertF64ToF32 => "convert.f64tof32",
        _ => unreachable!(),
    }
}

/// bytecode_reader.cpp:741-774 — printConstant (0x-prefixed hex; partial
/// prints first/last 4 bytes separated by "..." when printFull is off).
pub fn print_constant_to(w: &mut impl Write, constant: Span<u8>, print_full: bool) {
    if constant.empty() {
        let _ = write!(w, "(empty)");
        return;
    }
    let _ = write!(w, "0x");
    const NUM_BYTES: usize = 4;
    if print_full || constant.size() <= NUM_BYTES * 2 {
        for byte in constant.data() {
            let _ = write!(w, "{}", to_hex(*byte));
        }
    } else {
        for i in 0..NUM_BYTES {
            let _ = write!(w, "{}", to_hex(*constant.at(i)));
        }
        let _ = write!(w, "...");
        for i in constant.size() - NUM_BYTES..constant.size() {
            let _ = write!(w, "{}", to_hex(*constant.at(i)));
        }
    }
}

/// bytecode_reader.cpp:776-789 — printString (NUL rendered as "\0").
pub fn print_string_to(w: &mut impl Write, string: Span<u8>) {
    if string.empty() {
        let _ = write!(w, "\"\"");
        return;
    }
    for byte in string.data() {
        if *byte == 0 {
            let _ = write!(w, "\\0");
            continue;
        }
        let _ = write!(w, "{}", *byte as char);
    }
}

/// bytecode_reader.cpp:791-834 — printType.
pub fn print_type_to(w: &mut impl Write, type_bytes: Span<u8>) {
    if type_bytes.empty() {
        let _ = write!(w, "(empty)");
        return;
    }
    let type_code = *type_bytes.at(0);
    let mut type_data = type_bytes.subspan(1, super::span::DYNAMIC_EXTENT);
    match TypeCode::from_u8(type_code) {
        Some(TypeCode::Integer) => {
            let mut t = IntegerType::default();
            if !t.parse_from(&mut type_data) {
                npu_vm_log!(error, "Failed to parse integer type from type data");
                let _ = write!(w, "i<invalid>");
                return;
            }
            t.print_to(w, 0);
        }
        Some(TypeCode::Float) => {
            let mut t = FloatType {
                bit_width: 0,
                format: super::type_section::FloatTypeFormat::Ieee754,
            };
            if !t.parse_from(&mut type_data) {
                npu_vm_log!(error, "Failed to parse float type from type data");
                let _ = write!(w, "f<invalid>");
                return;
            }
            t.print_to(w, 0);
        }
        Some(TypeCode::Opaque) => {
            let mut t = OpaqueType::default();
            if !t.parse_from(&mut type_data) {
                npu_vm_log!(error, "Failed to parse opaque type from type data");
                let _ = write!(w, "opaque<invalid>");
                return;
            }
            t.print_to(w, 0);
        }
        Some(TypeCode::Buffer) => {
            let mut t = BufferType::default();
            if !t.parse_from(&mut type_data) {
                npu_vm_log!(error, "Failed to parse buffer type from type data");
                let _ = write!(w, "buffer<invalid>");
                return;
            }
            t.print_to(w, 0);
        }
        Some(TypeCode::Function) => {
            let mut t = FunctionType::default();
            if !t.parse_from(&mut type_data) {
                npu_vm_log!(error, "Failed to parse function type from type data");
                let _ = write!(w, "function<invalid>");
                return;
            }
            t.print_to(w, 0);
        }
        None => {
            let _ = write!(w, "Unknown type code: {}", to_hex(type_code));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu_vm::magic_number::MAGIC_NUMBER;
    use crate::npu_vm::section_header_table::{
        DataInfo, DataSectionInfo, FunctionInfo, FunctionSectionInfo,
    };

    fn header_bytes(num_sections: u64) -> Vec<u8> {
        // magic + version(1.2.0) + table
        let mut v = Vec::new();
        MagicNumber::new(MAGIC_NUMBER).append_to(&mut v);
        Version::new(1, 2, 0).append_to(&mut v);
        v.extend_from_slice(&num_sections.to_le_bytes());
        v
    }

    #[test]
    fn version_gate() {
        let min = BytecodeReader::get_min_supported_version();
        let max = BytecodeReader::get_max_supported_version();
        let mut good = header_bytes(0);
        assert!(BytecodeReader::is_version_supported_bytes(
            Span::new(&good),
            min,
            max
        ));

        let mut v14 = Vec::new();
        MagicNumber::new(MAGIC_NUMBER).append_to(&mut v14);
        Version::new(1, 4, 0).append_to(&mut v14); // above max 1.2
        assert!(!BytecodeReader::is_version_supported_bytes(
            Span::new(&v14),
            min,
            max
        ));

        let mut v09 = Vec::new();
        MagicNumber::new(MAGIC_NUMBER).append_to(&mut v09);
        Version::new(0, 9, 0).append_to(&mut v09); // below min 1.0
        assert!(!BytecodeReader::is_version_supported_bytes(
            Span::new(&v09),
            min,
            max
        ));

        // patch ignored: 1.2.99 passes (bytecode_reader.cpp:969-971)
        let mut v1299 = Vec::new();
        MagicNumber::new(MAGIC_NUMBER).append_to(&mut v1299);
        Version::new(1, 2, 99).append_to(&mut v1299);
        assert!(BytecodeReader::is_version_supported_bytes(
            Span::new(&v1299),
            min,
            max
        ));
    }

    #[test]
    fn bad_magic_rejected() {
        let mut buf = MAGIC_NUMBER;
        buf[0] = b'X';
        assert!(!BytecodeReader::is_version_supported_bytes(
            Span::new(&buf),
            BytecodeReader::get_min_supported_version(),
            BytecodeReader::get_max_supported_version()
        ));
    }

    #[test]
    fn parse_empty_file() {
        let buf = header_bytes(0);
        let mut reader = BytecodeReader::new(Span::new(&buf));
        assert!(reader.parse_file());
        assert!(reader.get_sections().is_empty());
    }

    /// Build a complete minimal bytecode file: one string section with a
    /// single "main\0" entry.
    fn build_string_file() -> Vec<u8> {
        let payload = b"main\0".to_vec();
        let mut table = SectionHeaderTable::default();
        table.add_section_header(super::SectionHeader::new(
            SectionType::StringSection,
            0,
            0,
            payload.len() as u64,
            SectionInfo::Data(DataSectionInfo {
                num_data: 1,
                data_infos: vec![DataInfo {
                    offset: 0,
                    size: payload.len() as u64,
                }],
            }),
        ));
        table.compute_offsets();
        let mut buf = Vec::new();
        MagicNumber::new(MAGIC_NUMBER).append_to(&mut buf);
        Version::new(1, 2, 0).append_to(&mut buf);
        table.append_to(&mut buf);
        assert_eq!(buf.len(), table.get_section_headers()[0].offset as usize);
        buf.extend_from_slice(&payload);
        buf
    }

    #[test]
    fn string_section_roundtrip() {
        let buf = build_string_file();
        let mut reader = BytecodeReader::new(Span::new(&buf));
        assert!(reader.parse_file());
        assert_eq!(reader.get_sections().len(), 1);
        assert_eq!(reader.get_string(0).as_deref(), Some("main"));
        assert_eq!(reader.get_string(1), None); // out of bounds
    }

    #[test]
    fn truncated_body_rejected() {
        // function section claiming a body larger than the section payload
        let mut buf = header_bytes(1);
        // func section header with body size 100 but tiny payload
        let mut hdr = Vec::new();
        hdr.push(SectionType::FuncSection as u8);
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&4u64.to_le_bytes());
        // FunctionSectionInfo
        hdr.extend_from_slice(&1u64.to_le_bytes()); // numFunctions
        hdr.extend_from_slice(&0u64.to_le_bytes()); // entrypoint
        hdr.extend_from_slice(&0u64.to_le_bytes()); // nameIndex
        hdr.extend_from_slice(&0u64.to_le_bytes()); // typeIndex
        hdr.extend_from_slice(&8u64.to_le_bytes()); // numRegs
        hdr.extend_from_slice(&0u64.to_le_bytes()); // bodyOffset
        hdr.extend_from_slice(&100u64.to_le_bytes()); // bodySize (too big)
        buf.extend_from_slice(&hdr);
        let mut reader = BytecodeReader::new(Span::new(&buf));
        assert!(reader.parse_file()); // header parse OK, section 0 empty span
                                      // printing the function section skips the out-of-bounds body
        let mut out = String::new();
        reader.print_file_to(&mut out, true, 0);
        assert!(out.contains("Function section 0"));
    }

    #[test]
    fn disassemble_simple_body() {
        // set r1, r2 ; ret
        let mut body: Vec<u8> = Vec::new();
        body.extend_from_slice(&(OpCode::Set as u16).to_le_bytes());
        body.extend_from_slice(&1i16.to_le_bytes());
        body.extend_from_slice(&2i16.to_le_bytes());
        body.extend_from_slice(&(OpCode::Ret as u16).to_le_bytes());
        let mut out = String::new();
        print_function_body_to(&mut out, Span::new(&body), 0);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "set 1, 2");
        assert_eq!(lines[1], "ret");
    }

    #[test]
    fn disassemble_variadic_call() {
        // call rs=5, N=1, d=7, M=2, a=8,9
        let mut body: Vec<u8> = Vec::new();
        body.extend_from_slice(&(OpCode::Call as u16).to_le_bytes());
        for o in [5i16, 1, 7, 2, 8, 9] {
            body.extend_from_slice(&o.to_le_bytes());
        }
        let mut out = String::new();
        print_function_body_to(&mut out, Span::new(&body), 0);
        assert_eq!(out.trim_end(), "call 5, 1, 7, 2, 8, 9");
    }

    #[test]
    fn disassemble_je() {
        let mut body: Vec<u8> = Vec::new();
        body.extend_from_slice(&(OpCode::Je as u16).to_le_bytes());
        body.extend_from_slice(&(-7i64).to_le_bytes());
        body.extend_from_slice(&3i16.to_le_bytes());
        body.extend_from_slice(&4i16.to_le_bytes());
        let mut out = String::new();
        print_function_body_to(&mut out, Span::new(&body), 0);
        assert_eq!(out.trim_end(), "je -7, 3, 4");
    }

    #[test]
    fn constant_partial_print() {
        let data: Vec<u8> = (0..16u8).collect();
        let mut full = String::new();
        print_constant_to(&mut full, Span::new(&data), true);
        assert!(full.starts_with("0x000102"));
        assert_eq!(full.len(), 2 + 32);
        let mut partial = String::new();
        print_constant_to(&mut partial, Span::new(&data), false);
        assert!(partial.contains("..."));
        assert_eq!(partial, "0x00010203...0C0D0E0F");
    }

    #[test]
    fn string_print_null_escaped() {
        let data = b"ab\0".to_vec();
        let mut out = String::new();
        print_string_to(&mut out, Span::new(&data));
        assert_eq!(out, "ab\\0");
        let mut empty = String::new();
        print_string_to(&mut empty, Span::new(&[]));
        assert_eq!(empty, "\"\"");
    }

    // FunctionInfo import used by truncated_body_rejected's table shape
    #[allow(dead_code)]
    fn _fi(f: FunctionInfo) -> FunctionInfo {
        f
    }
    #[allow(dead_code)]
    fn _fsi(f: &FunctionSectionInfo) -> &FunctionSectionInfo {
        f
    }
}
