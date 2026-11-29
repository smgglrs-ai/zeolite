//! vpux-leaf-check — the one-shot no-regression gate for the npu_compiler
//! leaf-crate translations (npu_bytecode_utils -> npu_vm, vpux_utils core
//! -> vpux_utils, vcl ABI shell -> vcl). Run via `cargo test --test
//! vpux_leaf_check`. This is the wave-2+ entry gate: if this file is red,
//! the leaf foundation moved underneath the frontend work.

use zeolite::npu_vm;
use zeolite::vcl;
use zeolite::vpux_utils;

// ---------------------------------------------------------------------------
// npu_bytecode_utils: build a complete bytecode file from scratch through
// the translated emitters and read it back through the translated parser.

#[test]
fn npu_vm_full_blob_roundtrip() {
    use npu_vm::section_header_table::*;
    use npu_vm::span::Span;
    use npu_vm::*;

    // one function ("main": set r1,r2; ret) + one string
    let mut body: Vec<u8> = Vec::new();
    body.extend_from_slice(&(instructions::OpCode::Set as u16).to_le_bytes());
    body.extend_from_slice(&1i16.to_le_bytes());
    body.extend_from_slice(&2i16.to_le_bytes());
    body.extend_from_slice(&(instructions::OpCode::Ret as u16).to_le_bytes());
    let strings = b"main\0".to_vec();

    let mut table = SectionHeaderTable::default();
    table.add_section_header(SectionHeader::new(
        SectionType::FuncSection,
        0,
        0,
        body.len() as u64,
        SectionInfo::Function(section_header_table::FunctionSectionInfo {
            num_functions: 1,
            entrypoint_function_index: 0,
            function_infos: vec![section_header_table::FunctionInfo {
                name_index: 0,
                function_type_index: 0,
                num_general_registers: 4,
                body_offset: 0,
                body_size: body.len() as u64,
            }],
        }),
    ));
    table.add_section_header(SectionHeader::new(
        SectionType::StringSection,
        0,
        0,
        strings.len() as u64,
        SectionInfo::Data(section_header_table::DataSectionInfo {
            num_data: 1,
            data_infos: vec![section_header_table::DataInfo {
                offset: 0,
                size: strings.len() as u64,
            }],
        }),
    ));
    table.compute_offsets();

    let mut blob = Vec::new();
    MagicNumber::new(MAGIC_NUMBER).append_to(&mut blob);
    Version::new(1, 2, 0).append_to(&mut blob);
    table.append_to(&mut blob);
    blob.extend_from_slice(&body);
    blob.extend_from_slice(&strings);

    // parse it back
    let mut reader = BytecodeReader::new(Span::new(&blob));
    assert!(reader.parse_file(), "parse_file");
    assert_eq!(reader.get_string(0).as_deref(), Some("main"));
    assert_eq!(reader.get_sections().len(), 2);

    // the version gate holds on our own emitter
    assert!(BytecodeReader::is_version_supported_bytes(
        Span::new(&blob),
        BytecodeReader::get_min_supported_version(),
        BytecodeReader::get_max_supported_version()
    ));

    // and the disassembler reads the function back
    let mut out = String::new();
    reader.print_file_to(&mut out, true, 0);
    assert!(out.contains("Function name: main"));
    assert!(out.contains("set 1, 2"));
    assert!(out.contains("ret"));
}

#[test]
fn npu_vm_instruction_table_soundness() {
    // every opcode decodes to a size on a maximally-sized scratch buffer
    use npu_vm::instructions::*;
    let mut scratch = vec![0u8; 1024];
    for op in 0x01u16..=0x53 {
        let opcode = OpCode::from_u16(op).unwrap();
        scratch[0..2].copy_from_slice(&op.to_le_bytes());
        if get_static_instruction_size(opcode).is_none() {
            // variadic: ranks/counts read as 0 from the zeroed scratch
            let size = get_instruction_size(opcode, &scratch, scratch.len());
            assert!(
                size.is_some(),
                "variadic opcode {:#x} must decode on zeroed scratch",
                op
            );
        }
    }
}

// ---------------------------------------------------------------------------
// vpux_utils: the core utility invariants

#[test]
fn vpux_utils_core_invariants() {
    use vpux_utils::mem_size::*;
    use vpux_utils::numeric::*;

    assert_eq!(align_val_up(13u32, 8).unwrap(), 16);
    assert_eq!(align_val_down(13u32, 8).unwrap(), 8);
    assert_eq!(div_up(13u32, 8), 2);
    assert!(is_power_of_two(8u32));
    assert_eq!(byte(2048).convert(MemType::KB).unwrap().count(), 2);
    assert_eq!(byte(1).align_to(kb(1)).count(), 1024);

    use vpux_utils::mask::Mask;
    assert_eq!(Mask::from_range(2, 5).unwrap().as_range(), vec![2, 3, 4]);
    assert!(!Mask::from_indexes(&[0, 2]).unwrap().is_continous());

    use vpux_utils::simple_math::MathExpression;
    let mut m = MathExpression::new();
    // variables must be set before parse (the C++ resolves identifiers at
    // parse time, simple_math.cpp:158-165)
    let mut vars = std::collections::BTreeMap::new();
    vars.insert("W".to_string(), "3".to_string());
    vars.insert("H".to_string(), "4".to_string());
    m.set_variables(&vars);
    m.parse("(W+1)*H").unwrap();
    assert_eq!(m.evaluate().unwrap().as_int(), 16);
}

#[test]
fn vpux_utils_float_types_bit_exact() {
    use vpux_utils::types::float16::Float16;
    use vpux_utils::types::float8_e4m3::Float8E4M3;
    use vpux_utils::types::float8_e5m2::Float8E5M2;
    use vpux_utils::types::float8_e8m0::Float8E8M0;
    // pinned C++ bit patterns
    assert_eq!(Float16::from_f32(1.0).to_bits(), 0x3C00);
    assert_eq!(Float8E4M3::from_f32(1.0).to_bits(), 0x38);
    assert_eq!(Float8E5M2::from_f32(f32::INFINITY).to_bits(), 0x7C);
    assert_eq!(Float8E8M0::from_f32(1.0).to_bits(), 127);
    assert_eq!(
        vpux_utils::types::float4_e2m1::f32_to_f4e2m1_bits(1.5),
        0b0011
    );
    assert_eq!(Float16::from_f32(f32::INFINITY).to_bits(), 0x7C00);
}

// ---------------------------------------------------------------------------
// vcl ABI shell: the full handle lifecycle through the Rust-callable core

#[test]
fn vcl_abi_lifecycle() {
    use vcl::types::*;
    use vcl::*;

    let mut cv = vcl_version_info_t::default();
    let mut pv = vcl_version_info_t::default();
    assert_eq!(
        bridge::vcl_get_version(&mut cv, &mut pv),
        VCL_RESULT_SUCCESS
    );
    assert_eq!((cv.major, cv.minor), (7, 10));

    let desc = vcl_compiler_desc_t {
        version: Default::default(),
        debug_level: VCL_LOG_ERROR as i32,
    };
    let device = vcl_device_desc_t {
        size: 24,
        device_id: 0x643E,
        revision: 0,
        tile_count: 2,
    };
    let (compiler, logger) = bridge::vcl_compiler_create(Some(&desc), Some(&device)).unwrap();

    // properties
    let (id, version, opsets) = compiler.get_compiler_prop();
    assert_eq!(version.major, 8);
    assert_eq!(opsets, 11);
    assert!(!id.is_empty());

    // options two-call protocol
    let size = compiler.get_supported_options_size();
    let mut buf = vec![0u8; size];
    compiler.get_supported_options(&mut buf).unwrap();
    let s = std::ffi::CStr::from_bytes_until_nul(&buf)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(s.contains("NPU_ENABLE_STRIDES_FOR")); // LNL is NPU40XX

    // compile is honestly deferred: a NULL model buffer is INVALID_ARGUMENT
    // (vcl_bridge.cpp:293-296 checks before dispatch; wave 2 made the Rust
    // path equally safe), and a REAL marshalled model imports through the
    // translated frontend then fails at the (untranslated) compile step
    // with UNSUPPORTED_FEATURE.
    assert_eq!(
        compiler
            .import_network(&vcl_executable_desc_t {
                model_ir_data: std::ptr::null(),
                model_ir_size: 0,
                options: std::ptr::null(),
                options_size: 0
            })
            .err(),
        Some(VCL_RESULT_ERROR_INVALID_ARGUMENT)
    );
    // the null-buffer path logs nothing; a REAL marshalled model drives
    // the translated frontend (import) and fails at the untranslated
    // compile step, with the reason in the log handle.
    let stream = zeolite::vpux::frontend::marshal_ov_ir(
        (8, 5),
        br#"<net name="t" version="11"><layers>
        <layer id="0" name="x" type="Parameter" version="opset1">
          <data shape="1" element_type="f32" />
          <output><port id="0" precision="FP32"><dim>1</dim></port></output>
        </layer>
        <layer id="1" name="r" type="Result" version="opset1">
          <input><port id="0" precision="FP32"><dim>1</dim></port></input>
        </layer>
        </layers>
        <edges><edge from-layer="0" from-port="0" to-layer="1" to-port="0" /></edges></net>"#,
        b"",
    );
    assert_eq!(
        compiler
            .import_network(&vcl_executable_desc_t {
                model_ir_data: stream.as_ptr(),
                model_ir_size: stream.len() as u64,
                options: std::ptr::null(),
                options_size: 0
            })
            .err(),
        Some(VCL_RESULT_ERROR_UNSUPPORTED_FEATURE)
    );
    let logger = logger.unwrap();
    let mut log_size = 0usize;
    logger.get_string(&mut log_size, std::ptr::null_mut());
    assert!(log_size > 0);

    // device table
    assert_eq!(compiler::platform_for_device_id(0x643E), Some("4000"));
}

// ---------------------------------------------------------------------------
// vpux_elf writer semantics: the emitted blob (the same bytes the `zeolite
// blob` subcommand writes, sha256-pinned) is accepted by the UMD-side
// parser's format gate (elf_parser.cpp checkELFMagic) and parses fully
// through the translated vpux_elf reader — writer and reader agree.

#[test]
fn vpux_elf_writer_parser_agreement() {
    use zeolite::elf::reader::ElfFile;
    use zeolite::elf_parser::BlobContainer;
    use zeolite::elf_parser::ElfParser;
    use zeolite::workload::build_one_dma_blob;

    let blob_bytes = build_one_dma_blob(&zeolite::workload::OneDmaConfig {
        byte_len: 4096,
        dtype: 0, // DTYPE_U8
        input_name: "input",
        output_name: "output",
    });
    assert!(!blob_bytes.is_empty());

    // the UMD-side gate (elf_parser.cpp:1617-1630, checkELFMagic)
    let container = BlobContainer::new_borrowed(blob_bytes.clone());
    assert!(
        ElfParser::check_magic(Some(&container)),
        "writer output must carry the ELF magic"
    );

    // full structural parse via the translated vpux_elf reader
    let elf = ElfFile::parse(&blob_bytes).expect("vpux_elf reader must parse writer output");
    assert!(elf.sections.len() > 1);
    let names: Vec<&str> = elf.sections.iter().map(|s| s.name.as_str()).collect();
    assert!(names.contains(&".symstrtab"), "sections: {:?}", names);
}
