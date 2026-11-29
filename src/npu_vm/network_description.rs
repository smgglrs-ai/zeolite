//! network_description.hpp + network_description.cpp
//! (network_description.hpp:25-172, network_description.cpp:30-487).
//!
//! ov::element::Type / ov::PartialShape / ov::Dimension are mirrored
//! minimally here (ElementType, PartialShape, Dim) — only the semantics
//! parsePrecision/parseShape rely on: dynamic dims (-1), type names, and
//! the dynamic element type as a fallback.

use super::bytecode_reader::BytecodeReader;
use super::except::{vm_error, VmError};
use super::serialization_utils::parse_from;
use super::span::Span;
use super::type_section::{FloatType, FloatTypeFormat, IntegerType, TypeCode};
use crate::npu_vm_log;
use crate::npu_vm_throw_unless;
use std::collections::BTreeSet;
use std::fmt::Write;

/// ov::element::Type subset used by the metadata parser. `Dynamic` is
/// ov::element::dynamic (the fallback for unmappable entries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ElementType {
    #[default]
    Dynamic,
    F16,
    BF16,
    F32,
    F64,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

impl ElementType {
    /// ov element_type.hpp get_type_name()
    pub fn get_type_name(&self) -> &'static str {
        match self {
            ElementType::Dynamic => "dynamic",
            ElementType::F16 => "f16",
            ElementType::BF16 => "bf16",
            ElementType::F32 => "f32",
            ElementType::F64 => "f64",
            ElementType::I8 => "i8",
            ElementType::U8 => "u8",
            ElementType::I16 => "i16",
            ElementType::U16 => "u16",
            ElementType::I32 => "i32",
            ElementType::U32 => "u32",
            ElementType::I64 => "i64",
            ElementType::U64 => "u64",
        }
    }
}

/// ov::Dimension — i64 or dynamic (network_description.cpp:188-196).
pub type Dim = Option<i64>;

/// ov::PartialShape — vector of dimensions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PartialShape {
    pub dims: Vec<Dim>,
}

impl PartialShape {
    /// ov PartialShape::to_string(): "[1,2,-1]" style, dynamic as "?"
    pub fn to_string(&self) -> String {
        let mut s = String::from("[");
        for (i, d) in self.dims.iter().enumerate() {
            if i != 0 {
                s.push(',');
            }
            match d {
                Some(v) => {
                    let _ = write!(s, "{}", v);
                }
                None => s.push('?'),
            }
        }
        s.push(']');
        s
    }
}

/// network_description.hpp:25-134
#[derive(Debug, Clone, Default)]
pub struct IODescriptor {
    pub name_from_compiler: String,
    pub precision: ElementType,
    pub shape_from_compiler: PartialShape,
    pub is_state_input: bool,
    pub is_state_output: bool,
    pub is_shape_tensor: bool,
    pub is_init_input_weights: bool,
    pub is_init_output_weights: bool,
    pub is_main_input_weights: bool,
    pub related_descriptor_index: Option<usize>,
    pub node_friendly_name: String,
    pub output_tensor_names: BTreeSet<String>, // unordered_set
    pub shape_from_ir_model: Option<PartialShape>,
    pub index_used_by_driver: u32,
    pub supports_strided_layout: bool,
}

/// network_description.hpp:137-157
#[derive(Debug, Clone, Default)]
pub struct NetworkMetadata {
    pub name: String,
    pub inputs: Vec<IODescriptor>,
    pub outputs: Vec<IODescriptor>,
    pub profiling_outputs: Vec<IODescriptor>,
    pub num_streams: usize,
    pub num_cmd_lists: usize,
}

/// network_description.hpp:160-166
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MetadataRecordKind {
    Network = 0,
    Input = 1,
    Output = 2,
    ProfilingOutput = 3,
}

impl MetadataRecordKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(MetadataRecordKind::Network),
            1 => Some(MetadataRecordKind::Input),
            2 => Some(MetadataRecordKind::Output),
            3 => Some(MetadataRecordKind::ProfilingOutput),
            _ => None,
        }
    }
}

/// network_description.cpp:30-102 — bindRelatedDescriptors.
impl NetworkMetadata {
    pub fn bind_related_descriptors(&mut self) {
        let mut io_index = 0usize;
        for i in 0..self.inputs.len() {
            if self.inputs[i].related_descriptor_index.is_some() {
                io_index += 1;
                continue;
            }
            if self.inputs[i].is_state_input {
                // state input -> matching state output by name
                if let Some(out_idx) = self.outputs.iter().position(|o| {
                    o.is_state_output && o.name_from_compiler == self.inputs[i].name_from_compiler
                }) {
                    self.inputs[i].related_descriptor_index = Some(out_idx);
                    self.outputs[out_idx].related_descriptor_index = Some(io_index);
                }
            } else if self.inputs[i].is_shape_tensor {
                // shape tensor -> non-shape input with the same name
                if let Some(in_idx) = self.inputs.iter().position(|c| {
                    !c.is_shape_tensor && c.name_from_compiler == self.inputs[i].name_from_compiler
                }) {
                    self.inputs[i].related_descriptor_index = Some(in_idx);
                    self.inputs[in_idx].related_descriptor_index = Some(io_index);
                }
            }
            io_index += 1;
        }

        let mut io_index = 0usize;
        for i in 0..self.outputs.len() {
            if self.outputs[i].related_descriptor_index.is_some() {
                io_index += 1;
                continue;
            }
            if self.outputs[i].is_shape_tensor {
                if let Some(out_idx) = self.outputs.iter().position(|c| {
                    !c.is_shape_tensor && c.name_from_compiler == self.outputs[i].name_from_compiler
                }) {
                    self.outputs[i].related_descriptor_index = Some(out_idx);
                    self.outputs[out_idx].related_descriptor_index = Some(io_index);
                }
            }
            io_index += 1;
        }
    }
}

/// network_description.cpp:104-172 — parsePrecision (throws on missing
/// entries; dynamic fallback for unmappable formats).
fn parse_precision(reader: &BytecodeReader, type_index: usize) -> Result<ElementType, VmError> {
    let mut type_entry = reader.get_data_section_entry(super::SectionType::TypeSection, type_index);
    npu_vm_throw_unless!(
        !type_entry.empty(),
        "Type entry at index {} is not found",
        type_index
    );
    let Some(type_code) = parse_from::<u8>(&mut type_entry).and_then(|b| TypeCode::from_u8(b))
    else {
        // parseValueFrom of the enum consumes 1 byte; unknown codes fall
        // through to the default arm (network_description.cpp:233-242)
        return Ok(ElementType::Dynamic);
    };

    match type_code {
        TypeCode::Float => {
            let mut float_type = FloatType {
                bit_width: 0,
                format: FloatTypeFormat::Ieee754,
            };
            npu_vm_throw_unless!(
                float_type.parse_from(&mut type_entry),
                "Failed to parse float type for type index {}",
                type_index
            );
            if float_type.bit_width == 16 {
                return Ok(match float_type.format {
                    FloatTypeFormat::Ieee754 => ElementType::F16,
                    FloatTypeFormat::BFloat => ElementType::BF16,
                    // Extended formats fall back to dynamic
                    // (network_description.cpp:132-139)
                    _ => ElementType::Dynamic,
                });
            }
            if float_type.bit_width == 32 {
                return Ok(ElementType::F32);
            }
            if float_type.bit_width == 64 {
                return Ok(ElementType::F64);
            }
            Ok(ElementType::Dynamic)
        }
        TypeCode::Integer => {
            let mut int_type = IntegerType::default();
            npu_vm_throw_unless!(
                int_type.parse_from(&mut type_entry),
                "Failed to parse integer type for type index {}",
                type_index
            );
            Ok(match (int_type.bit_width, int_type.is_signed) {
                (8, 0) => ElementType::U8,
                (8, _) => ElementType::I8,
                (16, 0) => ElementType::U16,
                (16, _) => ElementType::I16,
                (32, 0) => ElementType::U32,
                (32, _) => ElementType::I32,
                (64, 0) => ElementType::U64,
                (64, _) => ElementType::I64,
                _ => ElementType::Dynamic,
            })
        }
        // OPAQUE/BUFFER/FUNCTION lack OV mappings
        // (network_description.cpp:234-240)
        _ => Ok(ElementType::Dynamic),
    }
}

/// network_description.cpp:174-206 — parseShape: dims are a packed i64
/// array in the CONSTANT section (size must be a multiple of 8, no rank
/// prefix); dynamic markers are i64::MIN (legacy) and -1 (MLIR sentinel).
fn parse_shape(reader: &BytecodeReader, shape_index: usize) -> Result<PartialShape, VmError> {
    let mut shape_entry =
        reader.get_data_section_entry(super::SectionType::ConstantSection, shape_index);
    npu_vm_throw_unless!(
        !shape_entry.empty(),
        "Shape entry at index {} is not found",
        shape_index
    );
    npu_vm_throw_unless!(
        shape_entry.size() % 8 == 0,
        "Shape entry at index {} has invalid size {}, expected multiple of {}",
        shape_index,
        shape_entry.size(),
        8
    );
    let num_dims = shape_entry.size() / 8;
    let mut shape = PartialShape {
        dims: Vec::with_capacity(num_dims),
    };
    for _ in 0..num_dims {
        let Some(dim_value) = parse_from::<i64>(&mut shape_entry) else {
            unreachable!("size checked above");
        };
        let is_dynamic = dim_value == i64::MIN || dim_value == -1;
        shape
            .dims
            .push(if is_dynamic { None } else { Some(dim_value) });
    }
    Ok(shape)
}

/// network_description.cpp:195-262 — parseDescriptor.
fn parse_descriptor<'a>(
    reader: &BytecodeReader,
    entry: &mut Span<'a, u8>,
) -> Result<IODescriptor, VmError> {
    let name_index = parse_from::<u64>(entry)
        .ok_or_else(|| vm_error("Failed to parse descriptor name index"))?;
    let type_index = parse_from::<u64>(entry)
        .ok_or_else(|| vm_error("Failed to parse descriptor type index"))?;
    let shape_index = parse_from::<u64>(entry)
        .ok_or_else(|| vm_error("Failed to parse descriptor shape index"))?;
    let index_used_by_driver = parse_from::<u32>(entry)
        .ok_or_else(|| vm_error("Failed to parse descriptor index used by driver"))?;
    let has_dynamic_strides = parse_from::<u8>(entry)
        .ok_or_else(|| vm_error("Failed to parse descriptor dynamic strides flag"))?;
    let tensor_name_count = parse_from::<u8>(entry)
        .ok_or_else(|| vm_error("Failed to parse descriptor tensor name count"))?;

    let name = reader.get_string(name_index as usize).ok_or_else(|| {
        vm_error(format!(
            "String entry for descriptor name at index {} is not found",
            name_index
        ))
    })?;

    let mut descriptor = IODescriptor {
        name_from_compiler: name,
        precision: parse_precision(reader, type_index as usize)?,
        shape_from_compiler: parse_shape(reader, shape_index as usize)?,
        index_used_by_driver,
        supports_strided_layout: has_dynamic_strides != 0,
        ..Default::default()
    };

    for _ in 0..tensor_name_count {
        let tensor_name_index = parse_from::<u64>(entry)
            .ok_or_else(|| vm_error("Failed to parse tensor name index for descriptor"))?;
        let tensor_name = reader
            .get_string(tensor_name_index as usize)
            .ok_or_else(|| {
                vm_error(format!(
                    "String entry for tensor name at index {} is not found",
                    tensor_name_index
                ))
            })?;
        descriptor.output_tensor_names.insert(tensor_name);
    }

    let has_shape_from_ir_model =
        parse_from::<u8>(entry).ok_or_else(|| vm_error("Failed to parse hasShapeFromIRModel"))?;
    if has_shape_from_ir_model != 0 {
        let shape_from_ir_model_index = parse_from::<u64>(entry)
            .ok_or_else(|| vm_error("Failed to parse shape from IR model index"))?;
        descriptor.shape_from_ir_model =
            Some(parse_shape(reader, shape_from_ir_model_index as usize)?);
    }

    let has_node_friendly_name =
        parse_from::<u8>(entry).ok_or_else(|| vm_error("Failed to parse hasNodeFriendlyName"))?;
    if has_node_friendly_name != 0 {
        let node_friendly_name_index = parse_from::<u64>(entry)
            .ok_or_else(|| vm_error("Failed to parse descriptor friendly name index"))?;
        let node_friendly_name = reader
            .get_string(node_friendly_name_index as usize)
            .ok_or_else(|| {
                vm_error(format!(
                    "String entry for descriptor name at index {} is not found",
                    node_friendly_name_index
                ))
            })?;
        descriptor.node_friendly_name = node_friendly_name;
    }

    Ok(descriptor)
}

/// network_description.cpp:266-274 — getMetadataSectionInfo.
fn get_metadata_section_info<'r>(
    reader: &'r BytecodeReader,
) -> Option<&'r super::section_header_table::DataSectionInfo> {
    for header in reader.get_section_header_table().get_section_headers() {
        if header.section_type == super::SectionType::MetadataSection {
            if let super::section_header_table::SectionInfo::Data(d) = &header.info {
                return Some(d);
            }
        }
    }
    None
}

/// network_description.cpp:314-323
pub fn parse_network_metadata_bytes(bytecode: &[u8]) -> Option<NetworkMetadata> {
    if bytecode.is_empty() {
        return None;
    }
    let mut reader = BytecodeReader::new(Span::new(bytecode));
    if !reader.parse_file() {
        return None;
    }
    parse_network_metadata(&reader)
}

/// network_description.cpp:325-386 — parseNetworkMetadata(reader).
pub fn parse_network_metadata(reader: &BytecodeReader) -> Option<NetworkMetadata> {
    let mut network = NetworkMetadata {
        num_streams: 1,
        num_cmd_lists: 1,
        ..Default::default()
    };

    let metadata_info = get_metadata_section_info(reader)?;
    for i in 0..metadata_info.data_infos.len() {
        let mut entry = reader.get_data_section_entry(super::SectionType::MetadataSection, i);
        if entry.empty() {
            npu_vm_log!(warn, "Metadata entry at index {} is empty", i);
            return None;
        }

        let record_kind_byte = parse_from::<u8>(&mut entry)?;
        let Some(record_kind) = MetadataRecordKind::from_u8(record_kind_byte) else {
            npu_vm_log!(
                warn,
                "Unknown metadata record kind {} for entry {}",
                record_kind_byte,
                i
            );
            return None;
        };

        match record_kind {
            MetadataRecordKind::Network => {
                let Some(name_index) = parse_from::<u64>(&mut entry) else {
                    npu_vm_log!(
                        warn,
                        "Failed to parse network metadata name field for entry {}",
                        i
                    );
                    return None;
                };
                let Some(num_streams) = parse_from::<u64>(&mut entry) else {
                    npu_vm_log!(
                        warn,
                        "Failed to parse network metadata numStreams field for entry {}",
                        i
                    );
                    return None;
                };
                let Some(num_cmd_lists) = parse_from::<u64>(&mut entry) else {
                    npu_vm_log!(
                        warn,
                        "Failed to parse network metadata numCmdLists field for entry {}",
                        i
                    );
                    return None;
                };
                let Some(name) = reader.get_string(name_index as usize) else {
                    npu_vm_log!(
                        warn,
                        "String entry for network name at index {} is not found",
                        name_index
                    );
                    return None;
                };
                network.name = name;
                network.num_streams = num_streams as usize;
                network.num_cmd_lists = num_cmd_lists as usize;
            }
            MetadataRecordKind::Input => match parse_descriptor(reader, &mut entry) {
                Ok(d) => network.inputs.push(d),
                Err(_) => return None,
            },
            MetadataRecordKind::Output => match parse_descriptor(reader, &mut entry) {
                Ok(d) => network.outputs.push(d),
                Err(_) => return None,
            },
            MetadataRecordKind::ProfilingOutput => match parse_descriptor(reader, &mut entry) {
                Ok(d) => network.profiling_outputs.push(d),
                Err(_) => return None,
            },
        }

        if !entry.empty() {
            npu_vm_log!(
                warn,
                "Trailing bytes are present in metadata entry {} after parsing expected fields",
                i
            );
            return None;
        }
    }

    network.bind_related_descriptors();
    Some(network)
}

/// network_description.cpp:389-480 — printMetadataEntry (writes to `w`;
/// the C++ writes to stdout).
pub fn print_metadata_entry_to(w: &mut impl Write, metadata: &mut Span<u8>) {
    if metadata.empty() {
        let _ = write!(w, "(empty)");
        return;
    }
    let Some(kind_byte) = parse_from::<u8>(metadata) else {
        npu_vm_log!(error, "Failed to parse metadata record kind");
        return;
    };
    let Some(kind) = MetadataRecordKind::from_u8(kind_byte) else {
        npu_vm_log!(error, "Unknown metadata kind: {}", kind_byte);
        return;
    };

    match kind {
        MetadataRecordKind::Network => {
            let (Some(name_index), Some(num_streams), Some(num_cmdlists)) = (
                parse_from::<u64>(metadata),
                parse_from::<u64>(metadata),
                parse_from::<u64>(metadata),
            ) else {
                npu_vm_log!(error, "Failed to parse network_metadata fields");
                return;
            };
            let _ = write!(
                w,
                "networkMetadata<nameIndex={}, numStreams={}, numCmdlists={}>",
                name_index, num_streams, num_cmdlists
            );
        }
        MetadataRecordKind::Input
        | MetadataRecordKind::Output
        | MetadataRecordKind::ProfilingOutput => {
            let (
                Some(name_index),
                Some(type_index),
                Some(shape_index),
                Some(index_used_by_driver),
                Some(has_dynamic_strides),
                Some(tensor_name_count),
            ) = (
                parse_from::<u64>(metadata),
                parse_from::<u64>(metadata),
                parse_from::<u64>(metadata),
                parse_from::<u32>(metadata),
                parse_from::<u8>(metadata),
                parse_from::<u8>(metadata),
            )
            else {
                npu_vm_log!(error, "Failed to parse metadata descriptor fields");
                return;
            };

            let kind_str = match kind {
                MetadataRecordKind::Input => "inputMetadata",
                MetadataRecordKind::Output => "outputMetadata",
                _ => "profilingOutputMetadata",
            };
            let _ = write!(
                w,
                "{}<nameIndex={}, typeIndex={}, shapeIndex={}, driverIdx={}, dynamicStrides={}, tensorNameCount={}",
                kind_str,
                name_index,
                type_index,
                shape_index,
                index_used_by_driver,
                if has_dynamic_strides != 0 { "true" } else { "false" },
                tensor_name_count
            );

            for i in 0..tensor_name_count {
                let Some(tensor_name_index) = parse_from::<u64>(metadata) else {
                    npu_vm_log!(
                        error,
                        "Failed to parse tensor name index at position {}",
                        i as u32
                    );
                    return;
                };
                let _ = write!(w, ", tensorName[{}]={}", i as u32, tensor_name_index);
            }

            let Some(has_shape_from_ir_model) = parse_from::<u8>(metadata) else {
                npu_vm_log!(error, "Failed to parse hasShapeFromIRModel field");
                return;
            };
            let _ = write!(
                w,
                ", hasShapeFromIRModel={}",
                if has_shape_from_ir_model != 0 {
                    "true"
                } else {
                    "false"
                }
            );
            if has_shape_from_ir_model != 0 {
                let Some(shape_from_ir_model_index) = parse_from::<u64>(metadata) else {
                    npu_vm_log!(error, "Failed to parse shapeFromIRModelIndex field");
                    return;
                };
                let _ = write!(w, ", shapeFromIRModelIndex={}", shape_from_ir_model_index);
            }

            let Some(has_node_friendly_name) = parse_from::<u8>(metadata) else {
                npu_vm_log!(error, "Failed to parse hasNodeFriendlyName field");
                return;
            };
            let _ = write!(
                w,
                ", hasNodeFriendlyName={}",
                if has_node_friendly_name != 0 {
                    "true"
                } else {
                    "false"
                }
            );
            if has_node_friendly_name != 0 {
                let Some(node_friendly_name_index) = parse_from::<u64>(metadata) else {
                    npu_vm_log!(error, "Failed to parse nodeFriendlyNameIndex field");
                    return;
                };
                let _ = write!(w, ", nodeFriendlyNameIndex={}", node_friendly_name_index);
            }

            let _ = write!(w, ">");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu_vm::magic_number::{MagicNumber, MAGIC_NUMBER};
    use crate::npu_vm::section_header_table::{
        DataInfo, DataSectionInfo, SectionHeader, SectionHeaderTable, SectionInfo, SectionType,
    };
    use crate::npu_vm::span::Span;
    use crate::npu_vm::version::Version;

    /// Build a full bytecode file with constant + string + type + metadata
    /// sections (shape dims live in the CONSTANT section,
    /// network_description.cpp:176).
    fn build_metadata_file() -> Vec<u8> {
        // Strings: two entries, "net" and "input0" (each its own data entry)
        let strings_payload = b"net\0input0\0".to_vec();
        // Types: entry 0 = i32 (INTEGER, 32, signed)
        let types_payload: Vec<u8> = vec![0x01u8, 32, 1];
        // Constants: entry 0 = shape dims [1, -1] packed as i64s
        let mut constants_payload = Vec::new();
        constants_payload.extend_from_slice(&1i64.to_le_bytes());
        constants_payload.extend_from_slice(&(-1i64).to_le_bytes());

        // Metadata: network record + input record
        let mut md = Vec::new();
        md.push(0u8); // Network
        md.extend_from_slice(&0u64.to_le_bytes()); // nameIndex -> "net"
        md.extend_from_slice(&1u64.to_le_bytes()); // numStreams
        md.extend_from_slice(&1u64.to_le_bytes()); // numCmdLists
        md.push(1u8); // Input
        md.extend_from_slice(&1u64.to_le_bytes()); // nameIndex -> "input0"
        md.extend_from_slice(&0u64.to_le_bytes()); // typeIndex -> i32
        md.extend_from_slice(&0u64.to_le_bytes()); // shapeIndex -> constant entry 0
        md.extend_from_slice(&0u32.to_le_bytes()); // driver index
        md.push(0u8); // hasDynamicStrides
        md.push(0u8); // tensorNameCount
        md.push(0u8); // hasShapeFromIRModel
        md.push(0u8); // hasNodeFriendlyName

        let mut table = SectionHeaderTable::default();
        let add_one = |table: &mut SectionHeaderTable, t: SectionType, payload: &Vec<u8>| {
            table.add_section_header(SectionHeader::new(
                t,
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
        };
        // compute_offsets order: Func, Constant, Kernel, String, Type, Metadata
        add_one(&mut table, SectionType::ConstantSection, &constants_payload);
        table.add_section_header(SectionHeader::new(
            SectionType::StringSection,
            0,
            0,
            strings_payload.len() as u64,
            SectionInfo::Data(DataSectionInfo {
                num_data: 2,
                data_infos: vec![
                    DataInfo { offset: 0, size: 4 },
                    DataInfo { offset: 4, size: 7 },
                ],
            }),
        ));
        add_one(&mut table, SectionType::TypeSection, &types_payload);
        // metadata: each record is its OWN data entry (the parser rejects
        // trailing bytes per entry, network_description.cpp:379-384).
        // Network record = kind(1) + nameIdx/numStreams/numCmdLists (3*8).
        let split = 1 + 3 * 8;
        let (net_rec, input_rec) = md.split_at(split);
        let metadata_payload = [net_rec.to_vec(), input_rec.to_vec()].concat();
        table.add_section_header(SectionHeader::new(
            SectionType::MetadataSection,
            0,
            0,
            metadata_payload.len() as u64,
            SectionInfo::Data(DataSectionInfo {
                num_data: 2,
                data_infos: vec![
                    DataInfo {
                        offset: 0,
                        size: net_rec.len() as u64,
                    },
                    DataInfo {
                        offset: net_rec.len() as u64,
                        size: input_rec.len() as u64,
                    },
                ],
            }),
        ));

        table.compute_offsets();
        let mut buf = Vec::new();
        MagicNumber::new(MAGIC_NUMBER).append_to(&mut buf);
        Version::new(1, 2, 0).append_to(&mut buf);
        table.append_to(&mut buf);

        let headers = table.get_section_headers().clone();
        let mut placed: Vec<(u64, Vec<u8>)> = vec![
            (headers[0].offset, constants_payload),
            (headers[1].offset, strings_payload),
            (headers[2].offset, types_payload),
            (headers[3].offset, metadata_payload),
        ];
        placed.sort_by_key(|(o, _)| *o);
        for (_, p) in placed {
            buf.extend_from_slice(&p);
        }
        buf
    }

    #[test]
    fn parse_full_metadata() {
        let buf = build_metadata_file();
        let mut reader = BytecodeReader::new(Span::new(&buf));
        assert!(reader.parse_file());
        let meta = parse_network_metadata(&reader).expect("metadata");
        assert_eq!(meta.name, "net");
        assert_eq!(meta.num_streams, 1);
        assert_eq!(meta.num_cmd_lists, 1);
        assert_eq!(meta.inputs.len(), 1);
        let input = &meta.inputs[0];
        assert_eq!(input.name_from_compiler, "input0");
        assert_eq!(input.precision, ElementType::I32);
        assert_eq!(input.shape_from_compiler.dims, vec![Some(1), None]);
        assert_eq!(input.precision.get_type_name(), "i32");
    }

    #[test]
    fn no_metadata_section_returns_none() {
        let mut buf = Vec::new();
        MagicNumber::new(MAGIC_NUMBER).append_to(&mut buf);
        Version::new(1, 2, 0).append_to(&mut buf);
        buf.extend_from_slice(&0u64.to_le_bytes());
        let mut reader = BytecodeReader::new(Span::new(&buf));
        assert!(reader.parse_file());
        assert!(parse_network_metadata(&reader).is_none());
    }

    #[test]
    fn bind_related_state_descriptors() {
        let mut net = NetworkMetadata {
            name: "n".into(),
            num_streams: 1,
            num_cmd_lists: 1,
            inputs: vec![IODescriptor {
                name_from_compiler: "state0".into(),
                is_state_input: true,
                ..Default::default()
            }],
            outputs: vec![IODescriptor {
                name_from_compiler: "state0".into(),
                is_state_output: true,
                ..Default::default()
            }],
            profiling_outputs: vec![],
        };
        net.bind_related_descriptors();
        assert_eq!(net.inputs[0].related_descriptor_index, Some(0));
        assert_eq!(net.outputs[0].related_descriptor_index, Some(0));
    }

    #[test]
    fn print_metadata_entry_network() {
        let mut data = Vec::new();
        data.push(0u8);
        data.extend_from_slice(&5u64.to_le_bytes());
        data.extend_from_slice(&2u64.to_le_bytes());
        data.extend_from_slice(&3u64.to_le_bytes());
        let mut s = Span::new(&data);
        let mut out = String::new();
        print_metadata_entry_to(&mut out, &mut s);
        assert_eq!(
            out,
            "networkMetadata<nameIndex=5, numStreams=2, numCmdlists=3>"
        );
    }

    #[test]
    fn print_metadata_entry_input() {
        let mut data = Vec::new();
        data.push(1u8); // Input
        data.extend_from_slice(&1u64.to_le_bytes());
        data.extend_from_slice(&2u64.to_le_bytes());
        data.extend_from_slice(&3u64.to_le_bytes());
        data.extend_from_slice(&7u32.to_le_bytes());
        data.push(1u8); // dynamic strides
        data.push(1u8); // one tensor name
        data.extend_from_slice(&9u64.to_le_bytes());
        data.push(0u8); // no shape from IR
        data.push(1u8); // has node friendly name
        data.extend_from_slice(&11u64.to_le_bytes());
        let mut s = Span::new(&data);
        let mut out = String::new();
        print_metadata_entry_to(&mut out, &mut s);
        assert_eq!(
            out,
            "inputMetadata<nameIndex=1, typeIndex=2, shapeIndex=3, driverIdx=7, dynamicStrides=true, \
             tensorNameCount=1, tensorName[0]=9, hasShapeFromIRModel=false, hasNodeFriendlyName=true, \
             nodeFriendlyNameIndex=11>"
        );
    }

    #[test]
    fn shape_display() {
        let s = PartialShape {
            dims: vec![Some(1), None, Some(64)],
        };
        assert_eq!(s.to_string(), "[1,?,64]");
    }
}
