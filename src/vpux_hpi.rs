//! HostParsedInference layer of the Intel NPU stack — a 1:1 Rust translation
//! of libnpu_elf's hpi_component:
//!   hpi_component/src/common/vpux_hpi.cpp        (HostParsedInference orchestration)
//!   hpi_component/include/common/vpux_hpi.hpp
//!   hpi_component/src/4000/hpi_4000.cpp          (NPU4000 arch-specific HPI)
//!   hpi_component/include/4000/hpi_4000.hpp
//!   hpi_component/src/common/hpi_comp_string.cpp (compatibility-string check)
//!   hpi_component/src/common/compat_string_parser.hpp (grammar/parser)
//!   hpi_component/src/common/hpi_common_interface.cpp (arch dispatch)
//!   loader/include/vpux_headers/{metadata,metadata_primitives,serial_metadata,
//!   serial_struct_base}.hpp (NetworkMetadata deserialization)
//!   core/include/vpux_elf/utils/version.hpp + core/src/utils/version.cpp
//!   loader/include/vpux_headers/platform.hpp + loader/src/platform.cpp
//!
//! Reuses the shared zeolite types (elf.rs) and the workload.rs firmware
//! structs (VpuHostParsedInference, VpuPerformanceMetrics,
//! VpuResourceRequirements, TensorRef, SerialDescriptor). The VPUXLoader is
//! crate::vpux_loader's full 1:1 translation, driven through the
//! elf::BufferManager / elf::AccessManager implemented by crate::elf_parser's
//! DriverBufferManager / DriverAccessManager over the translated
//! VPU::VPUDeviceContext — exactly the C++ wiring (vpux_hpi.cpp:231-232
//! constructs VPUXLoader(AccessManager*, BufferManager*)). C++ throws map to
//! Result<_, HpiError>.
//!
//! Mapping notes:
//!   - Only the NPU4000 arch HPI is translated; get_arch_specific_hpi models
//!     the #ifdef CONFIG_TARGET_SOC_4000/HOST_BUILD dispatch and takes the
//!     default (throw) path for every other arch.
//!   - The C++ HostParsedInference is shared (L0 holds it via shared_ptr and
//!     the ElfParser can hand out copies); the Rust port is Send + Sync with
//!     the loaders/parsed-inference behind Mutex so it can live in
//!     Arc<dyn elf_parser::HostParsedInference>.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use crate::elf::*;
use crate::elf_parser::{
    DriverAccessManager, DriverBufferManager, ElfParserError, ElfParserErrorKind,
    HostParsedInference as HostParsedInferenceBoundary,
};
use crate::vpux_loader::{BufferSpecs, DeviceBuffer, LoaderError, ManagedBuffer, VpuxLoader};
use crate::workload::{
    SerialDescriptor, TensorRef, VpuHostParsedInference, VpuPerformanceMetrics,
    VpuResourceRequirements, IDENTIFICATION_SIZE, RESOURCE_REQUIREMENTS_SIZE, TENSOR_REF_SIZE,
};

// --- error handling ------------------------------------------------------------

/// C++ VPUX_ELF_THROW error kinds used by the translated sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpiErrorKind {
    CompatibilityError,
    RangeError,
    ArgsError,
    SectionError,
    AccessError,
    RuntimeError,
}

#[derive(Debug, Clone)]
pub struct HpiError {
    pub kind: HpiErrorKind,
    pub message: String,
}

impl HpiError {
    fn new(kind: HpiErrorKind, message: impl Into<String>) -> HpiError {
        HpiError {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for HpiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for HpiError {}

fn compat_err(msg: impl Into<String>) -> HpiError {
    HpiError::new(HpiErrorKind::CompatibilityError, msg)
}
fn range_err(msg: impl Into<String>) -> HpiError {
    HpiError::new(HpiErrorKind::RangeError, msg)
}
fn args_err(msg: impl Into<String>) -> HpiError {
    HpiError::new(HpiErrorKind::ArgsError, msg)
}
fn section_err(msg: impl Into<String>) -> HpiError {
    HpiError::new(HpiErrorKind::SectionError, msg)
}
fn runtime_err(msg: impl Into<String>) -> HpiError {
    HpiError::new(HpiErrorKind::RuntimeError, msg)
}

// --- platform (platform.hpp:19-27, platform.cpp:44-54) ---------------------------

/// elf::platform::ArchKind (platform.hpp:19-27).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchKind {
    Unknown,  // UNKNOWN = 0
    Vpux30xx, // VPUX30XX = 1
    Npu3720,  // NPU3720 = 3
    Npu4000,  // NPU4000 = 4
    Npu5010,  // NPU5010 = 5
    Npu5020,  // NPU5020 = 5020
    Npu6010,  // NPU6010 = 6010
}

impl ArchKind {
    /// Raw ArchKind : uint64_t value.
    pub fn as_u64(self) -> u64 {
        match self {
            ArchKind::Unknown => 0,
            ArchKind::Vpux30xx => 1,
            ArchKind::Npu3720 => 3,
            ArchKind::Npu4000 => 4,
            ArchKind::Npu5010 => 5,
            ArchKind::Npu5020 => 5020,
            ArchKind::Npu6010 => 6010,
        }
    }

    /// Unknown raw values map to UNKNOWN (equality checks in
    /// check_platform_compatibility still fail for them, as in C++).
    pub fn from_u64(v: u64) -> ArchKind {
        match v {
            1 => ArchKind::Vpux30xx,
            3 => ArchKind::Npu3720,
            4 => ArchKind::Npu4000,
            5 => ArchKind::Npu5010,
            5020 => ArchKind::Npu5020,
            6010 => ArchKind::Npu6010,
            _ => ArchKind::Unknown,
        }
    }
}

/// platform::stringifyArchKind.
fn stringify_arch_kind(arch: ArchKind) -> String {
    match arch {
        ArchKind::Unknown => "UNKNOWN".into(),
        ArchKind::Vpux30xx => "VPUX30XX".into(),
        ArchKind::Npu3720 => "NPU3720".into(),
        ArchKind::Npu4000 => "NPU4000".into(),
        ArchKind::Npu5010 => "NPU5010".into(),
        ArchKind::Npu5020 => "NPU5020".into(),
        ArchKind::Npu6010 => "NPU6010".into(),
    }
}

/// platform::getHardwareTileCount (platform.cpp:44-54).
fn get_hardware_tile_count(arch: ArchKind) -> u64 {
    match arch {
        ArchKind::Unknown => 0,
        ArchKind::Vpux30xx => 2,
        ArchKind::Npu3720 => 2,
        ArchKind::Npu4000 => 6,
        ArchKind::Npu5010 => 3,
        ArchKind::Npu5020 => 1,
        ArchKind::Npu6010 => 4,
    }
}

/// elf::platform::PlatformInfo (platform.hpp:34-36) — one ArchKind, 8 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlatformInfo {
    pub m_arch_kind: ArchKind,
}

// --- version (version.hpp / version.cpp) -----------------------------------------

/// elf::VersionType (version.hpp:22).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionType {
    UnknownVersion = 0,
    ElfAbiVersion = 1,
    MappedInferenceVersion = 2,
}

impl VersionType {
    fn stringify(self) -> &'static str {
        // version.cpp:13-24 stringifyVersionTypeEnum
        match self {
            VersionType::UnknownVersion => "UNKNOWN_VERSION",
            VersionType::ElfAbiVersion => "ELF_ABI_VERSION",
            VersionType::MappedInferenceVersion => "MAPPED_INFERENCE_VERSION",
        }
    }
}

/// elf::Version (version.hpp:26-81).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Version {
    mi_format: u32,
    major: u32,
    minor: u32,
    patch: u32,
    is_valid: bool,
}

impl Version {
    /// version.hpp:28-30.
    pub const fn new(major: u32, minor: u32, patch: u32) -> Version {
        Version {
            mi_format: 0,
            major,
            minor,
            patch,
            is_valid: true,
        }
    }

    /// Version(const elf_note::VersionNote&) (version.hpp:36-42) — the note is
    /// 32 bytes: n_namesz, n_descsz, n_type, n_name[4], n_desc[4].
    fn from_note(note: &[u8]) -> Version {
        let w = |i: usize| u32::from_le_bytes(note[i..i + 4].try_into().unwrap());
        Version {
            mi_format: w(16),
            major: w(20),
            minor: w(24),
            patch: w(28),
            is_valid: true,
        }
    }

    /// version.cpp:28-30.
    pub fn get_mi_format(&self) -> u32 {
        self.mi_format
    }
    /// version.cpp:32-34.
    pub fn get_major(&self) -> u32 {
        self.major
    }
    /// version.cpp:36-38.
    pub fn get_minor(&self) -> u32 {
        self.minor
    }
    /// version.cpp:40-42.
    pub fn get_patch(&self) -> u32 {
        self.patch
    }

    /// version.cpp:56-58.
    pub fn check_validity(&self) -> bool {
        self.is_valid && (self.major > 0 || self.minor > 0 || self.patch > 0)
    }

    /// Version::checkVersionCompatibility (version.cpp:60-84). The C++ throws
    /// CompatibilityError; here it is Err. The "compatible but not fully
    /// matching" warning branch (expected minor > received minor) is Ok.
    pub fn check_version_compatibility(
        expected_version: &Version,
        recieved_version: &Version,
        version_type: VersionType,
    ) -> Result<(), HpiError> {
        let version_type_string = version_type.stringify();

        // version.cpp:66-68
        if !expected_version.check_validity() || !recieved_version.check_validity() {
            return Err(compat_err("Version 0.0.0 is invalid"));
        }

        // version.cpp:70-75
        if expected_version.major != recieved_version.major
            || expected_version.minor < recieved_version.minor
        {
            return Err(compat_err(format!(
                "ERROR! {version_type_string} is NOT compatible with the ELF Expected: {} vs received: {}",
                expected_version, recieved_version
            )));
        }
        // version.cpp:76-79 (warning branch) and :80-83 (perfect match): Ok.
        Ok(())
    }
}

impl fmt::Display for Version {
    /// version.cpp:44-49 toString.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// elf_note::NT_GNU_ABI_TAG (section_header.hpp:102).
pub const NT_GNU_ABI_TAG: u32 = 1;
/// sizeof(elf_note::VersionNote) (section_header.hpp:93-99).
pub const VERSION_NOTE_SIZE: usize = 32;

// --- common helpers (vpux_hpi.cpp:42-80) -------------------------------------------

/// checkTileCountCompatibility (vpux_hpi.cpp:42-52).
pub fn check_tile_count_compatibility(
    blob_tile_count: u64,
    hw_tile_count: u64,
) -> Result<(), HpiError> {
    // do not throw on blobTileCount being 0
    // to allow blobs that don't use NPU tiles at all
    // e.g. DMA-only blobs
    if blob_tile_count > hw_tile_count {
        return Err(compat_err(format!(
            "Incorrect tile count. Requested tile count '{blob_tile_count}' exceeds hardware tile count '{hw_tile_count}'"
        )));
    }
    Ok(())
}

/// checkPlatformCompatibility (vpux_hpi.cpp:54-61).
pub fn check_platform_compatibility(
    blob_arch_kind: ArchKind,
    hw_arch_kind: ArchKind,
) -> Result<(), HpiError> {
    if blob_arch_kind != hw_arch_kind {
        return Err(compat_err(format!(
            "Incorrect arch. Expected: {} vs received: {}",
            stringify_arch_kind(hw_arch_kind),
            stringify_arch_kind(blob_arch_kind)
        )));
    }
    Ok(())
}

/// archFromDeviceId (vpux_hpi.cpp:63-80).
pub fn arch_from_device_id(device_id: u32) -> ArchKind {
    match device_id {
        0x7D1D => ArchKind::Npu3720, // MeteorLake (MTL-P, MTL-H)
        0xAD1D => ArchKind::Npu3720, // ArrowLake (ARL)
        0x643E => ArchKind::Npu4000, // LunarLake (LNL)
        0xB03E => ArchKind::Npu5010, // PantherLake Mobile (PTL-P)
        0xFD3E => ArchKind::Npu5020, // Wildcatlake (WCL)
        0xD71D => ArchKind::Npu6010, // Novalake (NVL) device
        // Unrecognized device ID -> UNKNOWN (logged in C++)
        _ => ArchKind::Unknown,
    }
}

/// For documentation see vcl_device_desc_t in Driver/Plugin/VCL
/// (vpux_hpi.hpp:26-31).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct DeviceDescriptor {
    pub size: u64,
    pub device_id: u32,
    pub revision: u16,
    pub tile_count: u32,
}

/// Structure that gathers configuration options for HPI instances
/// (vpux_hpi.hpp:37-40).
#[derive(Debug, Clone, Copy)]
pub struct HpiConfigs {
    pub nn_version: Version,
    pub arch_kind: ArchKind,
}

impl Default for HpiConfigs {
    fn default() -> Self {
        HpiConfigs {
            nn_version: Version::new(0, 0, 0),
            arch_kind: ArchKind::Unknown,
        }
    }
}

// --- NPU4000 arch-specific HPI (hpi_4000.cpp) --------------------------------------

/// NPU40XX_VERSION_* (hpi_4000.cpp:46-48).
pub const NPU40XX_VERSION_MAJOR: u32 = 1;
pub const NPU40XX_VERSION_MINOR: u32 = 4;
pub const NPU40XX_VERSION_PATCH: u32 = 0;

/// VPU_NNRT_40XX_API_VER_* (vpu_nnrt_api_ver.h:100-102, the version vendored
/// by npu_compiler_elf — note the driver's vendored copy in workload.rs is
/// 11.15.x; getStaticMIVersion cites the compiler-elf one).
pub const VPU_NNRT_40XX_API_VER_MAJOR: u32 = 11;
pub const VPU_NNRT_40XX_API_VER_MINOR: u32 = 14;
pub const VPU_NNRT_40XX_API_VER_PATCH: u32 = 0;

/// hpi_common_interface.hpp:19.
pub const DEFAULT_ALIGN: u64 = 64;

/// vpu_cmx_info_40xx.h:19,42-44.
pub const VPU_WORKSPACE_SIZE_40XX: u64 = 1440 * 1024;
pub const VPU_METADATA_STORAGE_ADDR: u64 = 0x4020_0000 + (1 * 1024 + 14 * 1024);
pub const VPU_WORKSPACE_ADDR: u64 = 0x4020_0000 + (15 * 1024 + 81 * 1024);

/// BufferSpecs as used by getParsedInferenceBufferSpecs/getEntryBufferSpecs
/// (hpi_common_interface.hpp:35-40) — the shared elf::BufferSpecs
/// (crate::vpux_loader::BufferSpecs, buffer_specs.hpp:15-28); re-exported
/// here as the HPI surface.

fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return value;
    }
    (value + alignment - 1) / alignment * alignment
}

/// HostParsedInference_4000_Base + HostParsedInference_4000
/// (hpi_4000.hpp:14-39). The C++ uses SymbolEntry (Elf64_Sym); here Sym64.
#[derive(Clone)]
pub struct HostParsedInference4000 {
    /// symTab_ (hpi_4000.hpp:31).
    sym_tab: Vec<Sym64>,
    /// secTypeContainers_ (hpi_4000.hpp:32).
    sec_type_containers: Vec<u32>,
    /// archKind_ (hpi_4000.hpp:33).
    arch_kind: ArchKind,
}

impl HostParsedInference4000 {
    /// HostParsedInference_4000::HostParsedInference_4000 (hpi_4000.cpp:154-183).
    pub fn new(arch_kind: ArchKind) -> HostParsedInference4000 {
        let mut hpi = HostParsedInference4000 {
            sym_tab: Vec::with_capacity(2),
            sec_type_containers: Vec::with_capacity(2),
            arch_kind,
        };

        // hpi_4000.cpp:158-169 — the CMX metadata symbol.
        let metadata = Sym64 {
            // elf64STInfo(STB_GLOBAL, STT_OBJECT)
            st_info: Sym64::info(STB_GLOBAL, STT_OBJECT),
            st_other: 0, // STV_DEFAULT
            st_shndx: 0,
            st_value: VPU_METADATA_STORAGE_ADDR,
            st_size: 0,
            st_name: 0,
        };
        hpi.sym_tab.push(metadata);
        hpi.sec_type_containers.push(VPU_SHT_CMX_METADATA);

        // hpi_4000.cpp:171-182 — the CMX workspace symbol.
        let cmx_workspace = Sym64 {
            st_info: Sym64::info(STB_GLOBAL, STT_OBJECT),
            st_other: 0, // STV_DEFAULT
            st_shndx: 0,
            st_value: VPU_WORKSPACE_ADDR,
            st_size: VPU_WORKSPACE_SIZE_40XX,
            st_name: 0,
        };
        hpi.sym_tab.push(cmx_workspace);
        hpi.sec_type_containers.push(VPU_SHT_CMX_WORKSPACE);

        hpi
    }

    /// getSymbolTable (hpi_4000.cpp:94-97) — For NPU 4000 we only have one symtab.
    pub fn get_symbol_table(&self, _index: u8) -> Vec<Sym64> {
        self.sym_tab.clone()
    }

    /// getSymbolSectionTypes (hpi_4000.cpp:99-101).
    pub fn get_symbol_section_types(&self) -> Vec<u32> {
        self.sec_type_containers.clone()
    }

    /// getExplicitAllocationsEnabled (hpi_4000.cpp:103-105).
    pub fn get_explicit_allocations_enabled(&self) -> bool {
        true
    }

    /// getParsedInferenceBufferSpecs (hpi_4000.cpp:107-109).
    pub fn get_parsed_inference_buffer_specs(&self) -> BufferSpecs {
        BufferSpecs {
            alignment: DEFAULT_ALIGN,
            size: align_up(size_of::<VpuHostParsedInference>() as u64, DEFAULT_ALIGN),
            proc_flags: SHF_EXECINSTR,
        }
    }

    /// setHostParsedInference (hpi_4000.cpp:111-136). `dev_buffer` is the cpu
    /// view of the device buffer (C++ reinterpret_casts its cpu_addr()).
    pub fn set_host_parsed_inference(
        &self,
        dev_buffer: &mut [u8],
        mapped_entry: &[u64],
        res_req: &VpuResourceRequirements,
        perf_metrics: Option<&[u8]>,
        version: &Version,
        perf_section_size: u64,
    ) -> Result<(), HpiError> {
        let hpi_size = size_of::<VpuHostParsedInference>();
        if dev_buffer.len() < hpi_size {
            return Err(args_err("devBuffer is smaller than VpuHostParsedInference"));
        }

        // hpi_4000.cpp:116-117 — *hpi = {}
        let mut hpi: VpuHostParsedInference = unsafe { std::mem::zeroed() };

        // hpi_4000.cpp:119-121
        hpi.resource_requirements.nn_slice_length = res_req.nn_slice_length;
        hpi.resource_requirements.nn_barriers = res_req.nn_barriers;
        hpi.resource_requirements.nn_slice_count = res_req.nn_slice_count;

        // hpi_4000.cpp:123-130
        if let Some(pm) = perf_metrics {
            if perf_section_size < size_of::<VpuPerformanceMetrics>() as u64 {
                return Err(args_err(
                    "Performance metrics section size is smaller than expected!",
                ));
            }
            let n = size_of::<VpuPerformanceMetrics>();
            hpi.performance_metrics = read_pod(&pm[..n]);
        } else {
            // setDefaultPerformanceMetrics (hpi_4000.cpp:77-87) — already the
            // Default impl of workload::VpuPerformanceMetrics.
            hpi.performance_metrics = VpuPerformanceMetrics::default();
        }

        // hpi_4000.cpp:132-135
        hpi.mmi_access = version.get_mi_format() as u8;
        if mapped_entry.is_empty() {
            return Err(args_err("mapped_entry vector is empty"));
        }
        hpi.mapped.address = mapped_entry[0];
        hpi.mapped.count = mapped_entry.len() as u64;

        let bytes = unsafe { std::slice::from_raw_parts(&hpi as *const _ as *const u8, hpi_size) };
        dev_buffer[..hpi_size].copy_from_slice(bytes);
        Ok(())
    }

    /// getELFLibABIVersion (hpi_4000.cpp:138-140).
    pub fn get_elf_lib_abi_version(&self) -> Version {
        Version::new(
            NPU40XX_VERSION_MAJOR,
            NPU40XX_VERSION_MINOR,
            NPU40XX_VERSION_PATCH,
        )
    }

    /// getStaticMIVersion (hpi_4000.cpp:142-144).
    pub fn get_static_mi_version(&self) -> Version {
        Version::new(
            VPU_NNRT_40XX_API_VER_MAJOR,
            VPU_NNRT_40XX_API_VER_MINOR,
            VPU_NNRT_40XX_API_VER_PATCH,
        )
    }

    /// getArchTilesCount (hpi_4000.cpp:146-152).
    pub fn get_arch_tiles_count(&self) -> u32 {
        // don't use NNRT API headers to avoid dependency on vpu_nnrt_api_40xx.h
        // which brings dependency on other unrelated NNRT API headers (e.g. WLM)
        6
    }

    /// getEntryBufferSpecs — the HostParsedInferenceCommon base returns {}
    /// (hpi_common_interface.cpp:70-73); the 3720 override is not translated.
    pub fn get_entry_buffer_specs(&self, _num_of_entries: usize) -> BufferSpecs {
        BufferSpecs::default()
    }
}

// --- arch dispatch (hpi_common_interface.cpp:25-60) --------------------------------

/// HostParsedInferenceCommon::getArchSpecificHPI modeled as an enum. Only the
/// CONFIG_TARGET_SOC_4000/HOST_BUILD arm is populated; every other arch takes
/// the default (throw) path.
#[derive(Clone)]
pub enum ArchSpecificHpi {
    Npu4000(HostParsedInference4000),
}

impl ArchSpecificHpi {
    /// getSymbolTable.
    pub fn get_symbol_table(&self, index: u8) -> Vec<Sym64> {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.get_symbol_table(index),
        }
    }

    /// getSymbolSectionTypes.
    pub fn get_symbol_section_types(&self) -> Vec<u32> {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.get_symbol_section_types(),
        }
    }

    /// getExplicitAllocationsEnabled.
    pub fn get_explicit_allocations_enabled(&self) -> bool {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.get_explicit_allocations_enabled(),
        }
    }

    /// getParsedInferenceBufferSpecs.
    pub fn get_parsed_inference_buffer_specs(&self) -> BufferSpecs {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.get_parsed_inference_buffer_specs(),
        }
    }

    /// getEntryBufferSpecs.
    pub fn get_entry_buffer_specs(&self, num_of_entries: usize) -> BufferSpecs {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.get_entry_buffer_specs(num_of_entries),
        }
    }

    /// setHostParsedInference.
    pub fn set_host_parsed_inference(
        &self,
        dev_buffer: &mut [u8],
        mapped_entry: &[u64],
        res_req: &VpuResourceRequirements,
        perf_metrics: Option<&[u8]>,
        version: &Version,
        perf_section_size: u64,
    ) -> Result<(), HpiError> {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.set_host_parsed_inference(
                dev_buffer,
                mapped_entry,
                res_req,
                perf_metrics.as_deref(),
                version,
                perf_section_size,
            ),
        }
    }

    /// getELFLibABIVersion.
    pub fn get_elf_lib_abi_version(&self) -> Version {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.get_elf_lib_abi_version(),
        }
    }

    /// getStaticMIVersion.
    pub fn get_static_mi_version(&self) -> Version {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.get_static_mi_version(),
        }
    }

    /// getArchTilesCount.
    pub fn get_arch_tiles_count(&self) -> u32 {
        match self {
            ArchSpecificHpi::Npu4000(h) => h.get_arch_tiles_count(),
        }
    }
}

/// HostParsedInferenceCommon::getArchSpecificHPI (hpi_common_interface.cpp:25-60).
pub fn get_arch_specific_hpi(arch_kind: ArchKind) -> Result<ArchSpecificHpi, HpiError> {
    match arch_kind {
        // hpi_common_interface.cpp:37-41
        ArchKind::Npu4000 => Ok(ArchSpecificHpi::Npu4000(HostParsedInference4000::new(
            arch_kind,
        ))),
        // hpi_common_interface.cpp:54-56 (default: throw) — the 3720/5000/6000
        // HPI implementations are not translated in this build.
        other => Err(range_err(format!(
            "{} arch is not supported",
            stringify_arch_kind(other)
        ))),
    }
}

/// VersionsProvider (vpux_hpi.hpp:42-51, vpux_hpi.cpp:82-91).
pub struct VersionsProvider {
    impl_: ArchSpecificHpi,
}

impl VersionsProvider {
    /// vpux_hpi.cpp:82-84.
    pub fn new(architecture: ArchKind) -> Result<VersionsProvider, HpiError> {
        Ok(VersionsProvider {
            impl_: get_arch_specific_hpi(architecture)?,
        })
    }

    /// vpux_hpi.cpp:86-88.
    pub fn get_library_elf_version(&self) -> Version {
        self.impl_.get_elf_lib_abi_version()
    }

    /// vpux_hpi.cpp:89-91.
    pub fn get_library_mi_version(&self) -> Version {
        self.impl_.get_static_mi_version()
    }
}

// --- NetworkMetadata deserialization (serial_struct_base.hpp chain walk) -----------

/// metadata_primitives.hpp:123 — Identification, 512 bytes.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct Identification {
    /// ArchName — arch_name[256], null-terminated.
    pub arch_name: [u8; 256],
    /// BlobName — blob_name[256], null-terminated.
    pub blob_name: [u8; 256],
}

impl Default for Identification {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for this POD struct.
        unsafe { std::mem::zeroed() }
    }
}

fn cstr(bytes: &[u8]) -> String {
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

/// metadata_primitives.hpp:171-188 — PreprocessingInfo, 268 bytes. The enum
/// fields are the raw 4-byte C enum values (carried opaquely, as the C++
/// comment prescribes).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct PreprocessingInfo {
    pub input_name: [u8; 256],
    pub input_format: u32,  // PreProcessColorSpace
    pub output_format: u32, // PreProcessColorSpace
    pub algorithm: u32,     // PreProcessResizeAlgorithm
}

impl Default for PreprocessingInfo {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for this POD struct.
        unsafe { std::mem::zeroed() }
    }
}

/// metadata_primitives.hpp:193-214 — OVNode, 8784 bytes.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct OvNode {
    pub tensor_names: [[u8; 256]; 32], // TensorName[MAX_METADATA_IO]
    pub shape: [u64; 8],               // [MAX_TENSOR_REF_DIMS]
    pub friendly_name: [u8; 256],
    pub input_name: [u8; 256],
    pub node_type: u32, // OVNodeType
    pub shape_size: u32,
    pub tensor_names_count: u32,
    pub pad: [u8; 4],
}

impl Default for OvNode {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for this POD struct.
        unsafe { std::mem::zeroed() }
    }
}

/// metadata.hpp:18-28 — NetworkMetadata. TensorRef/VpuResourceRequirements are
/// the shared workload.rs structs (same layouts as the C++ ones).
impl Default for NetworkMetadata {
    fn default() -> Self {
        NetworkMetadata {
            m_identification: Identification::default(),
            m_resource_requirements: VpuResourceRequirements::default(),
            m_net_inputs: Vec::new(),
            m_net_outputs: Vec::new(),
            m_in_tensor_descriptors: Vec::new(),
            m_out_tensor_descriptors: Vec::new(),
            m_profiling_outputs: Vec::new(),
            m_preprocessing_info: Vec::new(),
            m_ov_parameters: Vec::new(),
            m_ov_results: Vec::new(),
        }
    }
}

pub struct NetworkMetadata {
    pub m_identification: Identification,
    pub m_resource_requirements: VpuResourceRequirements,
    pub m_net_inputs: Vec<TensorRef>,
    pub m_net_outputs: Vec<TensorRef>,
    pub m_in_tensor_descriptors: Vec<TensorRef>,
    pub m_out_tensor_descriptors: Vec<TensorRef>,
    pub m_profiling_outputs: Vec<TensorRef>,
    pub m_preprocessing_info: Vec<PreprocessingInfo>,
    pub m_ov_parameters: Vec<OvNode>,
    pub m_ov_results: Vec<OvNode>,
}

/// metadata_primitives.hpp:190 — static_assert(sizeof(PreprocessingInfo) == 268).
pub const PREPROCESSING_INFO_SIZE: u64 = 268;
/// metadata_primitives.hpp:216 — static_assert(sizeof(OVNode) == 8784).
pub const OV_NODE_SIZE: u64 = 8784;

/// SerialInputBuffer (serial_struct_base.hpp:65-76).
struct SerialInputBuffer<'a> {
    buffer: &'a [u8],
}

impl<'a> SerialInputBuffer<'a> {
    /// SerialBufferBase ctor (serial_struct_base.hpp:46-50).
    fn new(buffer: &'a [u8]) -> Result<SerialInputBuffer<'a>, HpiError> {
        if buffer.is_empty() {
            return Err(runtime_err("received 0 buffer size"));
        }
        Ok(SerialInputBuffer { buffer })
    }

    fn size(&self) -> u64 {
        self.buffer.len() as u64
    }

    /// getAddressOfOffset (serial_struct_base.hpp:70-75).
    fn get_address_of_offset(&self, offset: u64, size: u64) -> Result<&'a [u8], HpiError> {
        if size == 0 {
            return Err(runtime_err("size is zero"));
        }
        if offset > self.size() || size > self.size() - offset {
            return Err(runtime_err("read request out of bounds"));
        }
        let s = offset as usize;
        Ok(&self.buffer[s..s + size as usize])
    }
}

/// Byte-wise unaligned read of a repr(C, packed) POD.
fn read_pod<T>(bytes: &[u8]) -> T {
    unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const T) }
}

fn read_descriptor(bytes: &[u8]) -> SerialDescriptor {
    read_pod::<SerialDescriptor>(bytes)
}

/// The deserialize() loop bounds checks (serial_struct_base.hpp:224-232).
fn check_descriptor_bounds(desc: &SerialDescriptor, buffer_size: u64) -> Result<(), HpiError> {
    if desc.data_offset > buffer_size {
        return Err(runtime_err("data offset out of bounds"));
    }
    if desc.element_size == 0 && desc.element_count != 0 {
        return Err(runtime_err("element is out of bound"));
    }
    if desc.element_size != 0
        && desc.element_count > (buffer_size - desc.data_offset) / desc.element_size
    {
        return Err(runtime_err("element is out of bound"));
    }
    Ok(())
}

/// The deserializeElement() checks (serial_struct_base.hpp:302-317).
fn check_element_bounds(
    serial: &SerialInputBuffer,
    desc: &SerialDescriptor,
) -> Result<(), HpiError> {
    let buffer_size = serial.size();
    if desc.data_offset > buffer_size {
        return Err(runtime_err("data offset out of bounds"));
    }
    if desc.element_size == 0 && desc.element_count != 0 {
        return Err(runtime_err("element is out of bound"));
    }
    if desc.element_size != 0
        && desc.element_count > (buffer_size - desc.data_offset) / desc.element_size
    {
        return Err(runtime_err("implausible element count"));
    }
    if desc.next_desc_offset != 0 {
        if desc.data_offset > desc.next_desc_offset {
            return Err(range_err(
                "serial descriptor contains invalid data member values",
            ));
        }
        if desc.element_size != 0
            && desc.element_count > (desc.next_desc_offset - desc.data_offset) / desc.element_size
        {
            return Err(range_err(
                "serial descriptor contains invalid data member values",
            ));
        }
    }
    Ok(())
}

/// SerialElement read path (serial_struct_base.hpp:108-142, 289-338) for the
/// addElement (scalar) elements: Identification, ResourceRequirements.
fn read_scalar<T: Default>(
    serial: &SerialInputBuffer,
    desc: &SerialDescriptor,
    expected_size: u64,
) -> Result<T, HpiError> {
    // SerialElement::resize (serial_struct_base.hpp:120-123)
    if desc.element_count > 1 {
        return Err(runtime_err("unsupported resize request"));
    }
    check_element_bounds(serial, desc)?;
    // element->clear() (serial_struct_base.hpp:293-294)
    let mut out = T::default();
    if desc.element_count == 1 {
        // copyToIndex size check (serial_struct_base.hpp:139)
        if desc.element_size != expected_size {
            return Err(runtime_err("unexpected size received"));
        }
        let bytes = serial.get_address_of_offset(desc.data_offset, desc.element_size)?;
        out = read_pod(bytes);
    }
    Ok(out)
}

/// SerialElementVector read path (serial_struct_base.hpp:144-179, 289-338).
fn read_vector<T>(
    serial: &SerialInputBuffer,
    desc: &SerialDescriptor,
    expected_size: u64,
) -> Result<Vec<T>, HpiError> {
    check_element_bounds(serial, desc)?;
    let mut out = Vec::with_capacity(desc.element_count as usize);
    if desc.element_count > 0 {
        // copyToIndex size check (serial_struct_base.hpp:175)
        if desc.element_size != expected_size {
            return Err(runtime_err("unexpected size received"));
        }
        let mut current_data_offset = desc.data_offset;
        for _ in 0..desc.element_count {
            let bytes = serial.get_address_of_offset(current_data_offset, desc.element_size)?;
            out.push(read_pod(bytes));
            current_data_offset += desc.element_size;
        }
    }
    Ok(out)
}

/// Descriptor-chain advance (serial_struct_base.hpp:329-337): a zero
/// next_desc_offset yields a default (all-zero) descriptor for the remaining
/// elements, exactly as the C++.
fn next_descriptor(
    serial: &SerialInputBuffer,
    desc: &SerialDescriptor,
) -> Result<SerialDescriptor, HpiError> {
    let mut next = SerialDescriptor::default();
    if desc.next_desc_offset != 0 {
        let bytes = serial
            .get_address_of_offset(desc.next_desc_offset, size_of::<SerialDescriptor>() as u64)?;
        next = read_descriptor(bytes);
    }
    Ok(next)
}

/// MetadataSerialization::deserialize (serial_metadata.hpp:29,
/// serial_struct_base.hpp:350-355) — walks the SerialMetadata chain.
pub fn deserialize_network_metadata(buffer: &[u8]) -> Result<NetworkMetadata, HpiError> {
    // Buffer should contain at least one descriptor
    // (serial_struct_base.hpp:212-214)
    if (buffer.len() as u64) < size_of::<SerialDescriptor>() as u64 {
        return Err(runtime_err("size mismatch"));
    }
    let serial = SerialInputBuffer::new(buffer)?;

    let mut desc =
        read_descriptor(serial.get_address_of_offset(0, size_of::<SerialDescriptor>() as u64)?);

    let mut metadata = NetworkMetadata {
        m_identification: Identification::default(),
        m_resource_requirements: VpuResourceRequirements::default(),
        m_net_inputs: Vec::new(),
        m_net_outputs: Vec::new(),
        m_in_tensor_descriptors: Vec::new(),
        m_out_tensor_descriptors: Vec::new(),
        m_profiling_outputs: Vec::new(),
        m_preprocessing_info: Vec::new(),
        m_ov_parameters: Vec::new(),
        m_ov_results: Vec::new(),
    };

    // Fixed element order (SerialMetadata, serial_metadata.hpp:15-25).
    for slot in 0..10u64 {
        check_descriptor_bounds(&desc, serial.size())?;
        match slot {
            0 => {
                metadata.m_identification = read_scalar(&serial, &desc, IDENTIFICATION_SIZE as u64)?
            }
            1 => {
                metadata.m_resource_requirements =
                    read_scalar(&serial, &desc, RESOURCE_REQUIREMENTS_SIZE as u64)?
            }
            2 => metadata.m_net_inputs = read_vector(&serial, &desc, TENSOR_REF_SIZE as u64)?,
            3 => metadata.m_net_outputs = read_vector(&serial, &desc, TENSOR_REF_SIZE as u64)?,
            4 => {
                metadata.m_in_tensor_descriptors =
                    read_vector(&serial, &desc, TENSOR_REF_SIZE as u64)?
            }
            5 => {
                metadata.m_out_tensor_descriptors =
                    read_vector(&serial, &desc, TENSOR_REF_SIZE as u64)?
            }
            6 => {
                metadata.m_profiling_outputs = read_vector(&serial, &desc, TENSOR_REF_SIZE as u64)?
            }
            7 => {
                metadata.m_preprocessing_info =
                    read_vector(&serial, &desc, PREPROCESSING_INFO_SIZE)?
            }
            8 => metadata.m_ov_parameters = read_vector(&serial, &desc, OV_NODE_SIZE)?,
            _ => metadata.m_ov_results = read_vector(&serial, &desc, OV_NODE_SIZE)?,
        }
        desc = next_descriptor(&serial, &desc)?;
    }

    Ok(metadata)
}

/// PlatformInfoSerialization::deserialize (platform.hpp:40-47,
/// serial_struct_base.hpp:350-355) — SerialPlatformInfo has a single u64
/// element (the ArchKind).
pub fn deserialize_platform_info(buffer: &[u8]) -> Result<PlatformInfo, HpiError> {
    if (buffer.len() as u64) < size_of::<SerialDescriptor>() as u64 {
        return Err(runtime_err("size mismatch"));
    }
    let serial = SerialInputBuffer::new(buffer)?;
    let desc =
        read_descriptor(serial.get_address_of_offset(0, size_of::<SerialDescriptor>() as u64)?);
    check_descriptor_bounds(&desc, serial.size())?;
    let arch_kind: u64 = read_scalar(&serial, &desc, size_of::<u64>() as u64)?;
    Ok(PlatformInfo {
        m_arch_kind: ArchKind::from_u64(arch_kind),
    })
}

// --- compatibility-string parser (compat_string_parser.hpp) -----------------------

/// Safe ctype helpers to avoid undefined behavior on signed char
/// (compat_string_parser.hpp:147-153).
fn is_lower(c: u8) -> bool {
    c.is_ascii_lowercase()
}
fn is_upper(c: u8) -> bool {
    c.is_ascii_uppercase()
}
fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}
fn is_graph(c: u8) -> bool {
    c.is_ascii_graphic()
}

/// compat::Parser (compat_string_parser.hpp:98-167). Grammar:
///   string ::= expr (';' expr)* ; expr ::= attr | '{' string '}'
///   attr ::= name '=' value | name '=' list ; list ::= '[' string ('|' string)* ']'
///   name ::= [a-z][_a-z0-9]* ; value ::= [A-Z0-9][_A-Z0-9.]*
#[derive(Clone, Copy, PartialEq, Eq)]
enum CaptureMode {
    Attr,
    Str,
}

pub struct Parser<'a> {
    input: &'a [u8],
    current: usize,
    end: usize,

    capture_mode: CaptureMode,
    capture_start: usize,
    /// Nesting level for current capture mode.
    nesting: i32,
    /// Tracks top-level optional attributes.
    optional: i32,
    /// Tracks total nesting depth to prevent stack overflow on malicious input.
    depth: i32,

    attributes: BTreeMap<String, String>,
    optional_attributes: BTreeMap<String, String>,
}

/// compat_string_parser.hpp:126.
const MAX_NESTING: i32 = 20;

impl<'a> Parser<'a> {
    fn empty() -> Parser<'a> {
        Parser {
            input: &[],
            current: 0,
            end: 0,
            capture_mode: CaptureMode::Attr,
            capture_start: 0,
            nesting: 0,
            optional: 0,
            depth: 0,
            attributes: BTreeMap::new(),
            optional_attributes: BTreeMap::new(),
        }
    }

    /// compat_string_parser.hpp:169-172.
    pub fn new(input: &'a [u8], legal_attribute_names: &[&str]) -> Result<Parser<'a>, HpiError> {
        let mut parser = Parser::empty();
        parser.parse(input, legal_attribute_names)?;
        Ok(parser)
    }

    /// compat_string_parser.hpp:174-182.
    pub fn parse(
        &mut self,
        input: &'a [u8],
        legal_attribute_names: &[&str],
    ) -> Result<(), HpiError> {
        self.reset(input, CaptureMode::Attr);
        self.parse_string()?;
        if self.peek() != 0 {
            return Err(self.error_at("at the end of the string"));
        }
        self.validate_attributes(legal_attribute_names)
    }

    /// compat_string_parser.hpp:184-190.
    pub fn get_attribute(&self, name: &str) -> Result<String, HpiError> {
        match self.attributes.get(name) {
            Some(v) => Ok(v.clone()),
            None => Err(runtime_err(format!("Attribute not found: {name}"))),
        }
    }

    /// compat_string_parser.hpp:111-113.
    pub fn get_attributes(&self) -> &BTreeMap<String, String> {
        &self.attributes
    }

    /// compat_string_parser.hpp:114-116.
    pub fn get_optional_attributes(&self) -> &BTreeMap<String, String> {
        &self.optional_attributes
    }

    /// compat_string_parser.hpp:192-203.
    pub fn validate_attributes(&self, legal_attribute_names: &[&str]) -> Result<(), HpiError> {
        if legal_attribute_names.is_empty() {
            return Ok(()); // No validation if no legal attribute names provided
        }
        for name in self.attributes.keys() {
            if !legal_attribute_names.contains(&name.as_str()) {
                return Err(runtime_err(format!("Illegal attribute: {name}")));
            }
        }
        Ok(())
    }

    /// compat_string_parser.hpp:205-213 — breaks down a list of nested
    /// compatibility strings.
    pub fn split_list(list: &str) -> Result<Vec<String>, HpiError> {
        let mut parser = Parser::empty();
        parser.reset(list.as_bytes(), CaptureMode::Str);
        let items = parser.parse_list()?;
        if parser.peek() != 0 {
            return Err(parser.error_at("at the end of the list"));
        }
        Ok(items)
    }

    // --- private machinery (compat_string_parser.hpp:124-163) ---

    /// :215-217.
    fn peek(&self) -> u8 {
        if self.current != self.end {
            self.input[self.current]
        } else {
            0
        }
    }

    /// :219-222.
    fn nextc(&mut self) -> u8 {
        debug_assert!(self.current != self.end);
        let c = self.input[self.current];
        self.current += 1;
        c
    }

    /// :224-229.
    fn expect(&mut self, c: u8) -> Result<(), HpiError> {
        if self.peek() != c {
            let msg = format!("expected '{}'", c as char);
            return Err(self.error_at(&msg));
        }
        self.nextc();
        Ok(())
    }

    /// :231-235.
    fn nest(&mut self) -> Result<(), HpiError> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err(self.error_at("Maximum nesting depth exceeded"));
        }
        Ok(())
    }

    /// :237-240.
    fn unnest(&mut self) {
        debug_assert!(self.depth > 0);
        self.depth -= 1;
    }

    /// :242-253.
    fn reset(&mut self, input: &'a [u8], mode: CaptureMode) {
        self.input = input;
        self.current = 0;
        self.end = input.len();
        self.optional = 0;
        self.nesting = 0;
        self.depth = 0;
        self.capture_mode = mode;
        self.capture_start = self.end;
        self.attributes.clear();
        self.optional_attributes.clear();
    }

    /// :255-261.
    fn start_capture(&mut self, mode: CaptureMode) {
        if self.capture_mode == mode {
            if self.nesting == 0 {
                self.capture_start = self.current;
            }
            self.nesting += 1;
        }
    }

    /// :263-273 — returns the captured range when the nesting level closes,
    /// None for the C++ empty string_view.
    fn stop_capture(&mut self, mode: CaptureMode) -> Option<String> {
        if self.capture_mode == mode {
            self.nesting -= 1;
            if self.nesting == 0 {
                return Some(
                    String::from_utf8_lossy(&self.input[self.capture_start..self.current])
                        .into_owned(),
                );
            }
        }
        None
    }

    /// string ::= expr (';' expr)* — :275-284.
    fn parse_string(&mut self) -> Result<String, HpiError> {
        self.start_capture(CaptureMode::Str);
        self.parse_expr()?;
        while self.peek() == b';' {
            self.nextc(); // ';'
            self.parse_expr()?;
        }
        Ok(self.stop_capture(CaptureMode::Str).unwrap_or_default())
    }

    /// expr ::= attr | '{' string '}' — :286-299.
    fn parse_expr(&mut self) -> Result<(), HpiError> {
        if self.peek() == b'{' {
            self.nest()?;
            self.optional += 1;
            self.nextc(); // '{'
            self.parse_string()?;
            self.expect(b'}')?;
            self.optional -= 1;
            self.unnest();
        } else {
            self.parse_attr()?;
        }
        Ok(())
    }

    /// attr ::= name '=' value | name '=' list — :301-320.
    fn parse_attr(&mut self) -> Result<(), HpiError> {
        let name = self.parse_name()?;
        self.expect(b'=')?;
        if self.peek() == b'[' {
            self.nest()?;
            self.start_capture(CaptureMode::Attr);
            self.parse_list()?;
            let list = self.stop_capture(CaptureMode::Attr);
            if let Some(list) = list {
                if !list.is_empty() {
                    self.set_attribute(&name, &list)?;
                }
            }
            self.unnest();
            return Ok(());
        }
        let value = self.parse_value()?;
        if self.capture_mode == CaptureMode::Attr && self.nesting == 0 {
            self.set_attribute(&name, &value)?;
        }
        Ok(())
    }

    /// list ::= '[' string ('|' string)* ']' — :322-333.
    fn parse_list(&mut self) -> Result<Vec<String>, HpiError> {
        let mut items = Vec::new();
        self.expect(b'[')?;
        items.push(self.parse_string()?);
        while self.peek() == b'|' {
            self.nextc(); // '|'
            items.push(self.parse_string()?);
        }
        self.expect(b']')?;
        Ok(items)
    }

    /// :335-343.
    fn read_chars(&mut self, condition: fn(u8) -> bool) -> String {
        let start = self.current;
        while self.peek() != 0 && condition(self.peek()) {
            self.nextc();
        }
        String::from_utf8_lossy(&self.input[start..self.current]).into_owned()
    }

    /// name ::= [a-z][_a-z0-9]* — :345-353.
    fn parse_name(&mut self) -> Result<String, HpiError> {
        if !is_lower(self.peek()) {
            return Err(self.error_at("expected attribute name"));
        }
        Ok(self.read_chars(|c| is_lower(c) || is_digit(c) || c == b'_'))
    }

    /// value ::= [A-Z0-9][_A-Z0-9.]* — :355-363.
    fn parse_value(&mut self) -> Result<String, HpiError> {
        if !is_upper(self.peek()) && !is_digit(self.peek()) {
            return Err(self.error_at("expected attribute value"));
        }
        Ok(self.read_chars(|c| is_upper(c) || is_digit(c) || c == b'.' || c == b'_'))
    }

    /// :365-379.
    fn error_at(&self, message: &str) -> HpiError {
        if self.peek() == 0 {
            return runtime_err(format!("{message} at the end of the string"));
        }
        let mut msg = String::from("Unexpected character ");
        let c = self.peek();
        if is_graph(c) {
            // Printable non-space character
            msg.push('\'');
            msg.push(c as char);
            msg.push_str("': ");
        }
        msg.push_str(message);
        runtime_err(msg)
    }

    /// :381-390.
    fn set_attribute(&mut self, name: &str, value: &str) -> Result<(), HpiError> {
        if self.attributes.contains_key(name) || self.optional_attributes.contains_key(name) {
            return Err(runtime_err(format!("Duplicate attribute: {name}")));
        }
        if self.optional > 0 {
            self.optional_attributes
                .insert(name.to_string(), value.to_string());
        } else {
            self.attributes.insert(name.to_string(), value.to_string());
        }
        Ok(())
    }
}

// --- compatibility-string check (hpi_comp_string.cpp) ------------------------------

/// hpi_comp_string.cpp:19-33.
fn arch_from_platform(platform: u64) -> Result<ArchKind, HpiError> {
    match platform {
        3720 => Ok(ArchKind::Npu3720),
        4000 => Ok(ArchKind::Npu4000),
        5010 => Ok(ArchKind::Npu5010),
        5020 => Ok(ArchKind::Npu5020),
        6010 => Ok(ArchKind::Npu6010),
        _ => Err(runtime_err("Invalid platform")),
    }
}

/// hpi_comp_string.cpp:35-42. std::stoull also accepts leading whitespace and
/// a sign; the grammar forbids both, so only plain digit strings are accepted.
fn parse_int(s: &str) -> Result<u64, HpiError> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(runtime_err(format!("Invalid integer: {s}")));
    }
    s.parse::<u64>()
        .map_err(|_| runtime_err(format!("Invalid integer: {s}")))
}

/// parse X.Y.Z, where X, Y and Z are unsigned 4-byte integers
/// (hpi_comp_string.cpp:45-76).
fn parse_version(s: &str) -> Result<Version, HpiError> {
    let bytes = s.as_bytes();
    let consume = |offset: usize| -> Result<(u32, usize), HpiError> {
        let mut pos = offset;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == offset {
            // std::stoul throws
            return Err(runtime_err(format!("Invalid version format: {s}")));
        }
        let value: u32 = s[offset..pos]
            .parse()
            .map_err(|_| runtime_err(format!("Invalid version format: {s}")))?;
        Ok((value, pos))
    };

    let (major, major_end) = consume(0)?;
    if major_end >= s.len() || bytes[major_end] != b'.' {
        return Err(runtime_err(format!("Invalid version format: {s}")));
    }

    let (minor, minor_end) = consume(major_end + 1)?;
    if minor_end >= s.len() || bytes[minor_end] != b'.' {
        return Err(runtime_err(format!("Invalid version format: {s}")));
    }

    let (patch, patch_end) = consume(minor_end + 1)?;
    if patch_end != s.len() {
        return Err(runtime_err(format!("Invalid version format: {s}")));
    }

    let version = Version::new(major, minor, patch);
    if !version.check_validity() {
        return Err(runtime_err(format!("Invalid version: {s}")));
    }
    Ok(version)
}

/// checkCompatibilityString (hpi_comp_string.cpp:80-100). fw_mi_version is
/// optional to keep support of existing drivers using previous API.
pub fn check_compatibility_string(
    device_descriptor: &DeviceDescriptor,
    compatibility_string: &str,
    fw_mi_version: Option<Version>,
) -> Result<(), HpiError> {
    let parser = Parser::new(
        compatibility_string.as_bytes(),
        &["compiler", "npu", "t", "elf", "mi"],
    )?;

    // compatibility string contains NPU Platform, which is a enum different from ArchKind
    let blob_platform = parse_int(&parser.get_attribute("npu")?)?;
    let blob_arch_kind = arch_from_platform(blob_platform)?;
    let blob_tile_count = parse_int(&parser.get_attribute("t")?)?;
    let blob_elf_version = parse_version(&parser.get_attribute("elf")?)?;
    let blob_mi_version = parse_version(&parser.get_attribute("mi")?)?;

    let hw_arch_kind = arch_from_device_id(device_descriptor.device_id);
    let arch_hpi = get_arch_specific_hpi(hw_arch_kind)?;
    let lib_elf_version = arch_hpi.get_elf_lib_abi_version();
    let lib_mi_version = fw_mi_version.unwrap_or_else(|| arch_hpi.get_static_mi_version());

    check_platform_compatibility(blob_arch_kind, hw_arch_kind)?;
    check_tile_count_compatibility(blob_tile_count, device_descriptor.tile_count as u64)?;
    Version::check_version_compatibility(
        &lib_elf_version,
        &blob_elf_version,
        VersionType::ElfAbiVersion,
    )?;
    Version::check_version_compatibility(
        &lib_mi_version,
        &blob_mi_version,
        VersionType::MappedInferenceVersion,
    )?;
    Ok(())
}

// --- HostParsedInference (vpux_hpi.cpp) ---------------------------------------------

/// elf::ManagedBuffer bytes: the CPU view of the buffer. Safe while the
/// ManagedBuffer is alive (Static points into the blob, Dynamic owns the Vec,
/// Allocated points at the mapped BO).
fn managed_bytes_mut(buffer: &mut ManagedBuffer) -> &mut [u8] {
    let dev_buffer = buffer.get_buffer();
    if dev_buffer.cpu_addr().is_null() {
        return &mut [];
    }
    unsafe { std::slice::from_raw_parts_mut(dev_buffer.cpu_addr(), dev_buffer.size()) }
}

fn managed_bytes(buffer: &ManagedBuffer) -> &[u8] {
    let dev_buffer = buffer.get_buffer();
    if dev_buffer.cpu_addr().is_null() {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(dev_buffer.cpu_addr(), dev_buffer.size()) }
}

/// Where the parsed inference lives: taken from the blob's VPU_SHT_HPI section
/// (vpux_hpi.cpp:188-194) or freshly allocated and synthesized
/// (vpux_hpi.cpp:196-209).
enum ParsedInference {
    /// The loader's allocated VPU_SHT_HPI section (owned by the loader's
    /// buffer container; queried through getHPISection each time).
    Section,
    /// An AllocatedDeviceBuffer owned here.
    Allocated(ManagedBuffer),
}

/// elf::HostParsedInference (vpux_hpi.hpp:53-107, vpux_hpi.cpp:212-498).
/// Drives crate::vpux_loader::VpuxLoader exactly as the C++ drives VPUXLoader
/// (ctor at vpux_hpi.cpp:231-232, load at :276-322). The C++ shared_ptr
/// semantics map to Send + Sync + Mutex-guarded mutable state so the struct
/// can sit behind Arc<dyn elf_parser::HostParsedInference>.
pub struct HostParsedInference {
    /// BufferManager* bufferManager (vpux_hpi.hpp:60).
    buffer_manager: Arc<DriverBufferManager>,
    /// AccessManager* accessManager (vpux_hpi.hpp:61). Judgment call: the C++
    /// shares one object by pointer between the ElfParser and every loader's
    /// Reader; the Rust DriverAccessManager is a cheap Clone handle over the
    /// same Arc<BlobContainer>/Arc<DriverBufferManager>, so each loader's
    /// Reader gets its own handle to the same state.
    access_manager: DriverAccessManager,
    /// The ctor inputs, kept for the C++ copy constructor (copy_hpi).
    hpi_configs: HpiConfigs,
    device_descriptor: Option<DeviceDescriptor>,
    /// current platform.
    arch_kind: ArchKind,
    mi_version: Version,
    metadata: Arc<NetworkMetadata>,
    platform_info: PlatformInfo,
    /// The VPU_SHT_PERF_METRICS section contents (shared_ptr<ManagedBuffer>).
    perf_metrics: Mutex<Option<Vec<u8>>>,
    /// std::vector<std::unique_ptr<VPUXLoader>> loaders (vpux_hpi.hpp:64).
    loaders: Mutex<Vec<VpuxLoader>>,
    parsed_inference: Mutex<Option<ParsedInference>>,
    /// shared_ptr<AllocatedDeviceBuffer> entries — NPU3720 multi-entry only.
    entries: Mutex<Option<ManagedBuffer>>,
}

impl HostParsedInference {
    /// HostParsedInference ctor (vpux_hpi.cpp:212-274) — the validation gates
    /// in order.
    pub fn new(
        buffer_manager: Arc<DriverBufferManager>,
        access_manager: &DriverAccessManager,
        hpi_configs: HpiConfigs,
        device_descriptor: Option<&DeviceDescriptor>,
    ) -> Result<HostParsedInference, HpiError> {
        // vpux_hpi.cpp:215-221 (NRELEASE forced-compatibility-error hook)
        if let Ok(value) = std::env::var("ELF_THROW_COMPATIBILITY_ERROR") {
            if value == "1" {
                return Err(compat_err(
                    "Compatibility error is forced by \"ELF_THROW_COMPATIBILITY_ERROR=1\"",
                ));
            }
        }

        // vpux_hpi.cpp:222-229 — IMD is allowed to omit device descriptor for now
        let arch_kind = if let Some(dd) = device_descriptor {
            if dd.size < size_of::<DeviceDescriptor>() as u64 {
                return Err(args_err("DeviceDescriptor is too small"));
            }
            arch_from_device_id(dd.device_id)
        } else {
            hpi_configs.arch_kind
        };

        // vpux_hpi.cpp:231-232 — create the loader object to cache sections
        // (VPUXLoader(accessManager, bufferManager)).
        let loader = VpuxLoader::new(Box::new(access_manager.clone()), buffer_manager.clone())
            .map_err(hpi_err_from_loader)?;

        // vpux_hpi.cpp:234-236 — Check ELF Library ABI Compatibility
        let lib_elf_version = get_arch_specific_hpi(arch_kind)?.get_elf_lib_abi_version();
        let elf_abi_version = Self::read_versioning_info_from(&loader, NT_GNU_ABI_TAG)?;
        Version::check_version_compatibility(
            &lib_elf_version,
            &elf_abi_version,
            VersionType::ElfAbiVersion,
        )?;

        // vpux_hpi.cpp:238-239
        let metadata = Self::read_metadata_from(&loader)?;
        let platform_info = Self::read_platform_info_from(&loader)?;

        // vpux_hpi.cpp:241-242 — Check compiler hash compatibility
        Self::check_compiler_hash_from(&loader)?;

        // vpux_hpi.cpp:244
        check_platform_compatibility(platform_info.m_arch_kind, arch_kind)?;

        // vpux_hpi.cpp:246-252 — Check Mapped Inference Compatibility.
        // If Expected Mapped Inference version is not provided via HPI config,
        // fall back to local version.
        let mut nn_expected_version = hpi_configs.nn_version;
        if !nn_expected_version.check_validity() {
            nn_expected_version = get_arch_specific_hpi(arch_kind)?.get_static_mi_version();
        }

        // vpux_hpi.cpp:254-256
        let mi_version = Self::read_versioning_info_from(&loader, NT_NPU_MPI_VERSION)?;
        Version::check_version_compatibility(
            &nn_expected_version,
            &mi_version,
            VersionType::MappedInferenceVersion,
        )?;

        // vpux_hpi.cpp:258-268
        let blob_tile_count = metadata.m_resource_requirements.nn_slice_count as u64;

        // tileCount from DeviceDescriptor is always present and "SKU-aware"
        // e.g. if we are running on 5T NPU4 SKU it will report 5 instead of 6
        // in contrast to getHardwareTileCount above
        let hw_tile_count = match device_descriptor {
            Some(dd) => dd.tile_count as u64,
            None => get_hardware_tile_count(arch_kind),
        };

        check_tile_count_compatibility(blob_tile_count, hw_tile_count)?;

        let this = HostParsedInference {
            buffer_manager,
            access_manager: access_manager.clone(),
            hpi_configs,
            device_descriptor: device_descriptor.copied(),
            arch_kind,
            mi_version,
            metadata: Arc::new(metadata),
            platform_info,
            perf_metrics: Mutex::new(None),
            loaders: Mutex::new(vec![loader]),
            parsed_inference: Mutex::new(None),
            entries: Mutex::new(None),
        };

        // vpux_hpi.cpp:270-273
        if blob_tile_count > hw_tile_count / 2
            && arch_kind != ArchKind::Vpux30xx
            && arch_kind != ArchKind::Npu3720
        {
            this.loaders
                .lock()
                .unwrap()
                .first_mut()
                .unwrap()
                .set_inferences_may_be_run_in_parallel(false);
        }

        Ok(this)
    }

    // --- private helpers (vpux_hpi.cpp:93-164) ---

    /// readPerfMetrics (vpux_hpi.cpp:93-103). The C++ "No performance metrics.
    /// Default to be used!" warning has no logging equivalent here.
    fn read_perf_metrics_from(loader: &VpuxLoader) -> Result<Option<Vec<u8>>, HpiError> {
        let sections = loader
            .get_sections_of_type(VPU_SHT_PERF_METRICS)
            .map_err(hpi_err_from_loader)?;
        if sections.len() > 1 {
            return Err(range_err(
                "Expected only a single section of performance metrics.",
            ));
        }
        if sections.len() == 1 {
            return Ok(Some(managed_bytes(&sections[0]).to_vec()));
        }
        Ok(None)
    }

    /// readMetadata (vpux_hpi.cpp:105-113).
    fn read_metadata_from(loader: &VpuxLoader) -> Result<NetworkMetadata, HpiError> {
        let sections = loader
            .get_sections_of_type(VPU_SHT_NETDESC)
            .map_err(hpi_err_from_loader)?;
        if sections.len() != 1 {
            return Err(range_err("Expected only one metadata section."));
        }
        deserialize_network_metadata(managed_bytes(&sections[0]))
    }

    /// readPlatformInfo (vpux_hpi.cpp:115-123).
    fn read_platform_info_from(loader: &VpuxLoader) -> Result<PlatformInfo, HpiError> {
        let sections = loader
            .get_sections_of_type(VPU_SHT_PLATFORM_INFO)
            .map_err(hpi_err_from_loader)?;
        if sections.len() != 1 {
            return Err(range_err("Expected only one Platform Info section."));
        }
        deserialize_platform_info(managed_bytes(&sections[0]))
    }

    /// checkCompilerHash (vpux_hpi.cpp:125-128).
    fn check_compiler_hash_from(loader: &VpuxLoader) -> Result<(), HpiError> {
        let sections = loader
            .get_sections_of_type(VPU_SHT_COMPILER_HASH)
            .map_err(hpi_err_from_loader)?;
        if sections.len() > 1 {
            return Err(range_err("Expected only one Compiler Hash section."));
        }
        Ok(())
    }

    /// readVersioningInfo (vpux_hpi.cpp:149-164).
    fn read_versioning_info_from(
        loader: &VpuxLoader,
        version_type: u32,
    ) -> Result<Version, HpiError> {
        let note_sections = loader
            .get_sections_of_type(SHT_NOTE)
            .map_err(hpi_err_from_loader)?;
        for section in &note_sections {
            let data = managed_bytes(section);
            if data.len() != VERSION_NOTE_SIZE {
                return Err(section_err("Wrong Versioning Note size"));
            }
            let n_type = u32::from_le_bytes(data[8..12].try_into().unwrap());
            if n_type == version_type {
                return Ok(Version::from_note(data));
            }
        }
        // "Could not retrieve versioning info of type %x" is logged in C++
        Err(range_err("Requested Versioning information was not found"))
    }

    // --- accessors (vpux_hpi.cpp:130-184, 443-484) ---

    /// getElfABIVersion (vpux_hpi.cpp:166-168).
    pub fn get_elf_abi_version(&self) -> Result<Version, HpiError> {
        Self::read_versioning_info_from(&self.loaders.lock().unwrap()[0], NT_GNU_ABI_TAG)
    }

    /// getMIVersion (vpux_hpi.cpp:170-172).
    pub fn get_mi_version(&self) -> Version {
        self.mi_version
    }

    /// getLibraryELFVersion (vpux_hpi.cpp:174-176).
    pub fn get_library_elf_version(&self) -> Result<Version, HpiError> {
        Ok(get_arch_specific_hpi(self.arch_kind)?.get_elf_lib_abi_version())
    }

    /// getLibraryMIVersion (vpux_hpi.cpp:178-180).
    pub fn get_library_mi_version(&self) -> Result<Version, HpiError> {
        Ok(get_arch_specific_hpi(self.arch_kind)?.get_static_mi_version())
    }

    /// getHPISize (vpux_hpi.cpp:182-184).
    pub fn get_hpi_size(&self) -> Result<u64, HpiError> {
        Ok(get_arch_specific_hpi(self.arch_kind)?
            .get_parsed_inference_buffer_specs()
            .size)
    }

    /// readCompatibilityString (vpux_hpi.cpp:130-147) — None if the blob
    /// predates the section.
    pub fn read_compatibility_string(&self) -> Result<Option<String>, HpiError> {
        let sections = self.loaders.lock().unwrap()[0]
            .get_sections_of_type(VPU_SHT_COMPATIBILITY_STRING)
            .map_err(hpi_err_from_loader)?;
        if sections.is_empty() {
            return Ok(None);
        }
        if sections.len() > 1 {
            return Err(range_err(
                "Expected at most one compatibility string section",
            ));
        }
        let data = managed_bytes(&sections[0]);
        if data.is_empty() {
            return Err(range_err("Compatibility string section size is zero"));
        }
        // std::string(ptr, std::find(ptr, ptr + size, '\0'))
        let len = data.iter().position(|&b| b == 0).unwrap_or(data.len());
        Ok(Some(String::from_utf8_lossy(&data[..len]).into_owned()))
    }

    /// getParsedInference (vpux_hpi.cpp:443-445) — the loader's
    /// DeviceBuffer.
    pub fn get_parsed_inference(&self) -> Result<DeviceBuffer, HpiError> {
        match &*self.parsed_inference.lock().unwrap() {
            Some(ParsedInference::Section) => self.loaders.lock().unwrap()[0]
                .get_hpi_section()
                .map_err(hpi_err_from_loader)?
                .ok_or_else(|| section_err("VPU_SHT_HPI section missing")),
            Some(ParsedInference::Allocated(buffer)) => Ok(buffer.get_buffer()),
            None => Err(runtime_err(
                "parsed inference not created (call load() first)",
            )),
        }
    }

    /// getAllocatedBuffers (vpux_hpi.cpp:447-464).
    pub fn get_allocated_buffers(&self) -> Vec<DeviceBuffer> {
        let mut vct = Vec::new();
        {
            let loaders = self.loaders.lock().unwrap();
            for loader in loaders.iter() {
                vct.extend(loader.get_allocated_buffers());
            }
        }
        if let Some(entries) = &*self.entries.lock().unwrap() {
            vct.push(entries.get_buffer());
        }
        // vpux_hpi.cpp:458-461 — the parsed inference is only listed when it
        // is not the loader's own VPU_SHT_HPI section.
        let parsed_inference_owned_by_loader = matches!(
            &*self.parsed_inference.lock().unwrap(),
            Some(ParsedInference::Section)
        );
        if !parsed_inference_owned_by_loader {
            if let Ok(buffer) = self.get_parsed_inference() {
                vct.push(buffer);
            }
        }
        vct
    }

    /// Debug: bytes of an allocated section by name (test/diagnostic use,
    /// through VPUXLoader's Reader surface). Prefer the LIVE allocated
    /// buffer (relocations applied); fall back to the raw file bytes for
    /// sections without an allocated buffer.
    pub fn debug_section_bytes(&self, name: &str) -> Option<Vec<u8>> {
        let loaders = self.loaders.lock().unwrap();
        for loader in loaders.iter() {
            if let Some(dev_buffer) = loader.get_section_buffer_by_name(name) {
                if !dev_buffer.cpu_addr().is_null() && dev_buffer.size() > 0 {
                    return Some(unsafe {
                        std::slice::from_raw_parts(dev_buffer.cpu_addr(), dev_buffer.size())
                            .to_vec()
                    });
                }
            }
            if let Some(bytes) = loader.get_section_data_by_name(name) {
                return Some(bytes);
            }
        }
        None
    }

    /// getInputBuffers (vpux_hpi.cpp:466-468).
    pub fn get_input_buffers(&self) -> Vec<DeviceBuffer> {
        self.loaders.lock().unwrap()[0].get_input_buffers()
    }

    /// getOutputBuffers (vpux_hpi.cpp:470-472).
    pub fn get_output_buffers(&self) -> Vec<DeviceBuffer> {
        self.loaders.lock().unwrap()[0].get_output_buffers()
    }

    /// getProfBuffers (vpux_hpi.cpp:474-476).
    pub fn get_prof_buffers(&self) -> Vec<DeviceBuffer> {
        self.loaders.lock().unwrap()[0].get_prof_buffers()
    }

    /// getMetadata (vpux_hpi.cpp:478-480).
    pub fn get_metadata(&self) -> Arc<NetworkMetadata> {
        self.metadata.clone()
    }

    /// getPlatformInfo (vpux_hpi.cpp:482-484).
    pub fn get_platform_info(&self) -> PlatformInfo {
        self.platform_info
    }

    /// applyInputOutput (vpux_hpi.cpp:486-493): apply same relocation for all
    /// the copies as at this point in time we don't know which one would be
    /// used.
    pub fn apply_input_output(
        &self,
        inputs: &[DeviceBuffer],
        outputs: &[DeviceBuffer],
        profiling: &[DeviceBuffer],
    ) -> Result<(), HpiError> {
        let loaders = self.loaders.lock().unwrap();
        for loader in loaders.iter() {
            loader
                .apply_jit_relocations(inputs, outputs, profiling)
                .map_err(hpi_err_from_loader)?;
        }
        Ok(())
    }

    /// updateSharedScratchBuffers (vpux_hpi.cpp:495-498).
    pub fn update_shared_scratch_buffers(&self, buffers: &[DeviceBuffer]) -> Result<(), HpiError> {
        let mut loaders = self.loaders.lock().unwrap();
        for loader in loaders.iter_mut() {
            loader
                .update_shared_scratch_buffers(buffers)
                .map_err(hpi_err_from_loader)?;
        }
        Ok(())
    }

    // --- load path (vpux_hpi.cpp:186-322) ---

    /// createParsedInference (vpux_hpi.cpp:186-210).
    fn create_parsed_inference(
        &self,
        arch_specific_hpi: &ArchSpecificHpi,
        entries_vct: &[u64],
        refresh_perf_metrics: bool,
    ) -> Result<(), HpiError> {
        let hpi_section = {
            let loaders = self.loaders.lock().unwrap();
            loaders[0].get_hpi_section().map_err(hpi_err_from_loader)?
        };
        if let Some(section_buffer) = hpi_section {
            // vpux_hpi.cpp:188-194
            let expected_size = arch_specific_hpi.get_parsed_inference_buffer_specs().size;
            // the allocated size should be at least the size of the
            // HostParsedInference struct.
            let actual_size = section_buffer.size() as u64;
            if actual_size < expected_size {
                return Err(section_err(
                    "VPU_SHT_HPI section size is smaller than expected.",
                ));
            }
            *self.parsed_inference.lock().unwrap() = Some(ParsedInference::Section);
        } else {
            // vpux_hpi.cpp:196-209
            let specs = arch_specific_hpi.get_parsed_inference_buffer_specs();
            // std::make_shared<elf::AllocatedDeviceBuffer>(bufferManager, specs)
            // — SHF_EXECINSTR in the specs -> WriteCombineFw (WC | MAPPABLE).
            let mut buffer = ManagedBuffer::allocated_new(self.buffer_manager.as_ref(), specs)
                .map_err(hpi_err_from_loader)?;

            if refresh_perf_metrics {
                let loaders = self.loaders.lock().unwrap();
                *self.perf_metrics.lock().unwrap() = Self::read_perf_metrics_from(&loaders[0])?;
            }
            let (perf_metrics, perf_section_size) = {
                let pm = self.perf_metrics.lock().unwrap();
                match pm.as_ref() {
                    Some(v) => (Some(v.clone()), v.len() as u64),
                    None => (None, 0),
                }
            };
            arch_specific_hpi.set_host_parsed_inference(
                managed_bytes_mut(&mut buffer),
                entries_vct,
                &self.metadata.m_resource_requirements,
                perf_metrics.as_deref(),
                &self.mi_version,
                perf_section_size,
            )?;
            *self.parsed_inference.lock().unwrap() = Some(ParsedInference::Allocated(buffer));
        }
        Ok(())
    }

    /// load() (vpux_hpi.cpp:276-322).
    pub fn load(&self) -> Result<(), HpiError> {
        // vpux_hpi.cpp:277
        let arch_specific_hpi = get_arch_specific_hpi(self.platform_info.m_arch_kind)?;

        // vpux_hpi.cpp:279-281
        let symbol_section_types = arch_specific_hpi.get_symbol_section_types();
        let sym_tab_override_mode = !arch_specific_hpi.get_symbol_section_types().is_empty();
        let explicit_allocations_enabled = arch_specific_hpi.get_explicit_allocations_enabled();

        let mut entries_vct: Vec<u64> = Vec::new();
        {
            let mut loaders = self.loaders.lock().unwrap();
            if self.platform_info.m_arch_kind == ArchKind::Npu3720
                && (self.metadata.m_resource_requirements.nn_slice_count as u32)
                    < arch_specific_hpi.get_arch_tiles_count()
            {
                // vpux_hpi.cpp:284-314 — the NPU3720 multi-entry branch,
                // translated 1:1. It is only reachable for NPU3720 blobs, for
                // which get_arch_specific_hpi currently takes the throw path
                // (only the 4000 HPI is translated); kept for fidelity.
                let tile_count = arch_specific_hpi.get_arch_tiles_count() as usize;
                let entry_specs = arch_specific_hpi.get_entry_buffer_specs(tile_count);
                let entries =
                    ManagedBuffer::allocated_new(self.buffer_manager.as_ref(), entry_specs)
                        .map_err(hpi_err_from_loader)?;
                *self.entries.lock().unwrap() = Some(entries);

                // entrySize = entries->getBufferSpecs().size / archTilesCount
                let entry_size = entry_specs.size / tile_count as u64;
                let entries_vpu_addr = self
                    .entries
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .get_buffer()
                    .vpu_addr();

                entries_vct.reserve(loaders.len());
                for idx in 0..tile_count {
                    // vpux_hpi.cpp:296-305
                    let symbol_table = arch_specific_hpi.get_symbol_table(idx as u8);
                    if idx == 0 {
                        // first loader is created.
                        loaders[0]
                            .load(
                                &symbol_table,
                                sym_tab_override_mode,
                                &symbol_section_types,
                                explicit_allocations_enabled,
                            )
                            .map_err(hpi_err_from_loader)?;
                    } else {
                        // create other loaders using the first one that has
                        // been initialized. Pass the symbol table to override
                        // the symbols from the previous loader. (The C++
                        // copy-ctors clone from loaders.front(); the Rust
                        // port re-creates the loader from the same
                        // AccessManager and re-loads it with the new symbol
                        // table.)
                        let mut loader = VpuxLoader::new(
                            Box::new(self.access_manager.clone()),
                            self.buffer_manager.clone(),
                        )
                        .map_err(hpi_err_from_loader)?;
                        loader
                            .load(
                                &symbol_table,
                                sym_tab_override_mode,
                                &symbol_section_types,
                                explicit_allocations_enabled,
                            )
                            .map_err(hpi_err_from_loader)?;
                        loaders.push(loader);
                    }

                    // vpux_hpi.cpp:306-314
                    let entry_device_buffer =
                        loaders[idx].get_entry().map_err(hpi_err_from_loader)?;
                    if (entry_device_buffer.size() as u64) < entry_size {
                        return Err(section_err(
                            "Entry section is smaller than VpuMappedInference",
                        ));
                    }
                    let entry_bytes = unsafe {
                        std::slice::from_raw_parts(
                            entry_device_buffer.cpu_addr(),
                            entry_size as usize,
                        )
                    }
                    .to_vec();
                    let entries_bo = self.entries.lock().unwrap();
                    let entries_bo = entries_bo.as_ref().unwrap();
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            entry_bytes.as_ptr(),
                            entries_bo
                                .get_buffer()
                                .cpu_addr()
                                .add(idx * entry_size as usize),
                            entry_size as usize,
                        );
                    }
                    entries_vct.push(entries_vpu_addr + (idx as u64) * entry_size);
                }
            } else {
                // vpux_hpi.cpp:315-319
                let symbol_table = arch_specific_hpi
                    .get_symbol_table(self.metadata.m_resource_requirements.nn_slice_count as u8);
                loaders[0]
                    .load(
                        &symbol_table,
                        sym_tab_override_mode,
                        &symbol_section_types,
                        explicit_allocations_enabled,
                    )
                    .map_err(hpi_err_from_loader)?;
                entries_vct.push(
                    loaders[0]
                        .get_entry()
                        .map_err(hpi_err_from_loader)?
                        .vpu_addr(),
                );
            }
        }

        // vpux_hpi.cpp:321
        self.create_parsed_inference(&arch_specific_hpi, &entries_vct, true)
    }
}

/// HpiError <- LoaderError (the elf exceptions the loader throws).
fn hpi_err_from_loader(e: LoaderError) -> HpiError {
    HpiError::new(HpiErrorKind::RuntimeError, e.message)
}

/// The HostParsedInferenceFactory for ElfParser::getElfParser: wraps the
/// translated ctor and converts HpiError into the driver's error kinds
/// (elf_parser.cpp:401-428 catch chain).
pub fn hpi_factory(
    buffer: Arc<DriverBufferManager>,
    access: &DriverAccessManager,
    config: HpiConfigs,
    dev_desc: &DeviceDescriptor,
) -> Result<Arc<dyn HostParsedInferenceBoundary>, ElfParserError> {
    let hpi = HostParsedInference::new(buffer, access, config, Some(dev_desc)).map_err(|e| {
        let kind = match e.kind {
            HpiErrorKind::CompatibilityError => ElfParserErrorKind::Compatibility,
            _ => ElfParserErrorKind::Runtime,
        };
        ElfParserError::new(kind, e.message)
    })?;
    Ok(Arc::new(hpi))
}

/// elf_parser::HostParsedInference boundary impl: the vpux_hpi translation
/// behind the ElfParser/Graph/VPUInferenceExecute machinery.
impl HostParsedInferenceBoundary for HostParsedInference {
    /// elf::HostParsedInference::load (vpux_hpi.cpp:276-322).
    fn load(&self) -> Result<(), ElfParserError> {
        HostParsedInference::load(self).map_err(|e| {
            let kind = match e.kind {
                HpiErrorKind::CompatibilityError => ElfParserErrorKind::Compatibility,
                _ => ElfParserErrorKind::Runtime,
            };
            ElfParserError::new(kind, e.message)
        })
    }

    fn get_metadata(&self) -> Option<Arc<NetworkMetadata>> {
        Some(HostParsedInference::get_metadata(self))
    }

    fn get_parsed_inference(&self) -> DeviceBuffer {
        HostParsedInference::get_parsed_inference(self).unwrap_or_default()
    }

    fn get_input_buffers(&self) -> Vec<DeviceBuffer> {
        HostParsedInference::get_input_buffers(self)
    }

    fn get_output_buffers(&self) -> Vec<DeviceBuffer> {
        HostParsedInference::get_output_buffers(self)
    }

    fn get_prof_buffers(&self) -> Vec<DeviceBuffer> {
        HostParsedInference::get_prof_buffers(self)
    }

    fn get_allocated_buffers(&self) -> Vec<DeviceBuffer> {
        HostParsedInference::get_allocated_buffers(self)
    }

    /// applyInputOutput (vpux_hpi.cpp:486-493).
    fn apply_input_output(
        &self,
        inputs: Vec<DeviceBuffer>,
        outputs: Vec<DeviceBuffer>,
        profiling: Vec<DeviceBuffer>,
    ) -> Result<(), ElfParserError> {
        HostParsedInference::apply_input_output(self, &inputs, &outputs, &profiling).map_err(|e| {
            let kind = match e.kind {
                HpiErrorKind::CompatibilityError => ElfParserErrorKind::Compatibility,
                _ => ElfParserErrorKind::Runtime,
            };
            ElfParserError::new(kind, e.message)
        })
    }

    fn update_shared_scratch_buffers(
        &self,
        buffers: Vec<DeviceBuffer>,
    ) -> Result<(), ElfParserError> {
        HostParsedInference::update_shared_scratch_buffers(self, &buffers).map_err(|e| {
            let kind = match e.kind {
                HpiErrorKind::CompatibilityError => ElfParserErrorKind::Compatibility,
                _ => ElfParserErrorKind::Runtime,
            };
            ElfParserError::new(kind, e.message)
        })
    }

    /// HostParsedInference(const HostParsedInference&) copy constructor
    /// (vpux_hpi.cpp:330-360): fresh loaders over the same
    /// BufferManager/AccessManager, re-loaded with the same symbol tables.
    /// Judgment call: the C++ clone-ctors copy the parsed sections from the
    /// original loader tree; the Rust port re-runs the ctor + load over the
    /// same blob (same sections, same relocations, fresh allocations).
    fn copy_hpi(&self) -> Result<Arc<dyn HostParsedInferenceBoundary>, ElfParserError> {
        let copy = HostParsedInference::new(
            self.buffer_manager.clone(),
            &self.access_manager,
            self.hpi_configs,
            self.device_descriptor.as_ref(),
        )
        .map_err(|e| ElfParserError::new(ElfParserErrorKind::Runtime, e.message))?;
        copy.load()
            .map_err(|e| ElfParserError::new(ElfParserErrorKind::Runtime, e.message))?;
        Ok(Arc::new(copy))
    }

    /// zeolite diagnostic extension: section bytes through VPUXLoader's
    /// Reader surface.
    fn debug_section_bytes(&self, name: &str) -> Option<Vec<u8>> {
        HostParsedInference::debug_section_bytes(self, name)
    }
}

// --- tests -------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workload::{
        build_one_dma_blob, OneDmaConfig, DTYPE_U8, NPU4000_NN_SLICE_COUNT, NPU4000_NN_SLICE_LENGTH,
    };

    /// Host-side elf::BufferManager for the loader-path tests: carves
    /// 64-aligned buffers out of an arena with fake VPU addresses.
    struct FakeBm;

    impl crate::vpux_loader::BufferManager for FakeBm {
        fn allocate(
            &self,
            specs: &crate::vpux_loader::BufferSpecs,
        ) -> Result<crate::vpux_loader::DeviceBuffer, crate::vpux_loader::LoaderError> {
            static CURSOR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            static ARENA: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);
            let mut cursor = CURSOR.load(std::sync::atomic::Ordering::Relaxed);
            cursor = (cursor + 63) & !63;
            let size = specs.size as usize;
            let base = cursor;
            cursor += size.max(64);
            CURSOR.store(cursor, std::sync::atomic::Ordering::Relaxed);
            let mut arena = ARENA.lock().unwrap();
            if arena.is_none() {
                *arena = Some(vec![0u8; 1 << 22]);
            }
            let cpu = unsafe { arena.as_ref().unwrap().as_ptr().add(base) as *mut u8 };
            Ok(crate::vpux_loader::DeviceBuffer::new(
                cpu,
                0x1_0000_0000 + base as u64,
                size,
            ))
        }
        fn deallocate(&self, _dev: &mut crate::vpux_loader::DeviceBuffer) {}
        fn lock(&self, _dev: &crate::vpux_loader::DeviceBuffer) {}
        fn unlock(&self, _dev: &crate::vpux_loader::DeviceBuffer) {}
        fn copy(
            &self,
            to: &mut crate::vpux_loader::DeviceBuffer,
            from: &[u8],
        ) -> Result<usize, crate::vpux_loader::LoaderError> {
            unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.cpu_addr(), from.len()) };
            Ok(from.len())
        }
    }

    fn tensor_bytes(t: &TensorRef) -> [u8; TENSOR_REF_SIZE] {
        unsafe { std::ptr::read_unaligned(t as *const TensorRef as *const [u8; TENSOR_REF_SIZE]) }
    }

    fn one_dma_blob() -> Vec<u8> {
        build_one_dma_blob(&OneDmaConfig {
            byte_len: 1024,
            dtype: DTYPE_U8,
            input_name: "input",
            output_name: "output",
        })
    }

    // NetworkMetadata round-trip against workload.rs's serializer.
    #[test]
    fn network_metadata_roundtrip() {
        let blob = one_dma_blob();
        let elf = ElfFile::parse(&blob).unwrap();

        let netdesc = elf
            .find_by_type(VPU_SHT_NETDESC)
            .into_iter()
            .next()
            .unwrap();
        let meta = deserialize_network_metadata(&netdesc.data).unwrap();

        // Identification (workload.rs build_network_metadata).
        assert_eq!(cstr(&meta.m_identification.arch_name), "NPU4000");
        assert_eq!(cstr(&meta.m_identification.blob_name), "zeolite-one-dma");

        // ResourceRequirements. (Copied out to scalars: the workload structs
        // are repr(packed), so their fields cannot be taken by reference.)
        let rr = {
            let r = &meta.m_resource_requirements;
            (r.nn_slice_length, r.nn_slice_count, r.nn_barriers)
        };
        assert_eq!(rr.0, NPU4000_NN_SLICE_LENGTH);
        assert_eq!(rr.1, NPU4000_NN_SLICE_COUNT);
        assert_eq!(rr.2, 0);

        // Tensor vectors: inputs, outputs, in/out descriptors — byte-exact
        // against tensors built by the same constructors the serializer used.
        let input = TensorRef::new_1d("input", 1024, DTYPE_U8);
        let output = TensorRef::new_1d("output", 1024, DTYPE_U8);
        assert_eq!(meta.m_net_inputs.len(), 1);
        assert_eq!(meta.m_net_outputs.len(), 1);
        assert_eq!(meta.m_in_tensor_descriptors.len(), 1);
        assert_eq!(meta.m_out_tensor_descriptors.len(), 1);
        assert_eq!(tensor_bytes(&meta.m_net_inputs[0]), tensor_bytes(&input));
        assert_eq!(tensor_bytes(&meta.m_net_outputs[0]), tensor_bytes(&output));
        assert_eq!(
            tensor_bytes(&meta.m_in_tensor_descriptors[0]),
            tensor_bytes(&input)
        );
        assert_eq!(
            tensor_bytes(&meta.m_out_tensor_descriptors[0]),
            tensor_bytes(&output)
        );

        // mProfilingOutputs, mPreprocessingInfo, mOVParameters, mOVResults:
        // empty in the builder's chain (count=0 elements).
        assert!(meta.m_profiling_outputs.is_empty());
        assert!(meta.m_preprocessing_info.is_empty());
        assert!(meta.m_ov_parameters.is_empty());
        assert!(meta.m_ov_results.is_empty());
    }

    #[test]
    fn platform_info_roundtrip() {
        let blob = one_dma_blob();
        let elf = ElfFile::parse(&blob).unwrap();
        let sec = elf
            .find_by_type(VPU_SHT_PLATFORM_INFO)
            .into_iter()
            .next()
            .unwrap();
        let info = deserialize_platform_info(&sec.data).unwrap();
        assert_eq!(info.m_arch_kind, ArchKind::Npu4000);
    }

    // The version-compatibility rule: major equal, received minor <= expected.
    #[test]
    fn version_compatibility_rule() {
        let lib = Version::new(1, 4, 0);
        // Perfect match.
        assert!(Version::check_version_compatibility(
            &lib,
            &Version::new(1, 4, 0),
            VersionType::ElfAbiVersion
        )
        .is_ok());
        // Older blob minor: compatible (warning branch in C++).
        assert!(Version::check_version_compatibility(
            &lib,
            &Version::new(1, 3, 9),
            VersionType::ElfAbiVersion
        )
        .is_ok());
        // Newer blob minor: incompatible.
        let e = Version::check_version_compatibility(
            &lib,
            &Version::new(1, 5, 0),
            VersionType::ElfAbiVersion,
        )
        .unwrap_err();
        assert_eq!(e.kind, HpiErrorKind::CompatibilityError);
        // Major mismatch: incompatible.
        assert!(Version::check_version_compatibility(
            &lib,
            &Version::new(2, 4, 0),
            VersionType::ElfAbiVersion
        )
        .is_err());
        assert!(Version::check_version_compatibility(
            &Version::new(2, 0, 0),
            &lib,
            VersionType::ElfAbiVersion
        )
        .is_err());
        // 0.0.0 invalid.
        assert!(Version::check_version_compatibility(
            &Version::new(0, 0, 0),
            &lib,
            VersionType::ElfAbiVersion
        )
        .is_err());
        assert!(!Version::new(0, 0, 0).check_validity());
    }

    // The doc example from compat_string_parser.hpp:28-37.
    #[test]
    fn compat_string_parser_doc_example() {
        let cs = "name=A;nested=[key=X;ver=1.2|key=Y;ver=1.3];{optional=V1.4}";
        let parser = Parser::new(cs.as_bytes(), &["name", "nested"]).unwrap();
        assert_eq!(parser.get_attribute("name").unwrap(), "A");
        let nested = parser.get_attribute("nested").unwrap();
        assert_eq!(nested, "[key=X;ver=1.2|key=Y;ver=1.3]");
        assert_eq!(
            Parser::split_list(&nested).unwrap(),
            vec!["key=X;ver=1.2".to_string(), "key=Y;ver=1.3".to_string()]
        );
        assert_eq!(
            parser.get_optional_attributes().get("optional").unwrap(),
            "V1.4"
        );
        assert!(parser.get_attributes().get("optional").is_none());
    }

    #[test]
    fn compat_string_parser_errors() {
        // Illegal attribute (compat_string_parser.hpp:71-73: a component MUST
        // reject the string if an attribute name is not recognized).
        assert!(Parser::new(b"unknown=1", &["name"]).is_err());
        // Duplicate attribute.
        assert!(Parser::new(b"a=1;a=2", &["a"]).is_err());
        // Trailing garbage.
        assert!(Parser::new(b"a=1!", &["a"]).is_err());
        // Missing attribute.
        assert!(Parser::new(b"a=1", &["a"])
            .unwrap()
            .get_attribute("b")
            .is_err());
        // Wrong case.
        assert!(Parser::new(b"A=1", &["A"]).is_err());
        // Whitespace not allowed.
        assert!(Parser::new(b"a= 1", &["a"]).is_err());
    }

    #[test]
    fn arch_from_device_id_table() {
        // vpux_hpi.cpp:63-80
        assert_eq!(arch_from_device_id(0x7D1D), ArchKind::Npu3720); // MeteorLake
        assert_eq!(arch_from_device_id(0xAD1D), ArchKind::Npu3720); // ArrowLake
        assert_eq!(arch_from_device_id(0x643E), ArchKind::Npu4000); // LunarLake
        assert_eq!(arch_from_device_id(0xB03E), ArchKind::Npu5010); // PantherLake
        assert_eq!(arch_from_device_id(0xFD3E), ArchKind::Npu5020); // Wildcatlake
        assert_eq!(arch_from_device_id(0xD71D), ArchKind::Npu6010); // Novalake
        assert_eq!(arch_from_device_id(0xDEAD), ArchKind::Unknown);
    }

    #[test]
    fn arch_dispatch() {
        // hpi_common_interface.cpp:25-60
        let hpi = get_arch_specific_hpi(ArchKind::Npu4000).unwrap();
        assert_eq!(hpi.get_elf_lib_abi_version(), Version::new(1, 4, 0));
        assert_eq!(hpi.get_explicit_allocations_enabled(), true);
        assert_eq!(hpi.get_arch_tiles_count(), 6);
        assert_eq!(
            hpi.get_symbol_section_types(),
            vec![VPU_SHT_CMX_METADATA, VPU_SHT_CMX_WORKSPACE]
        );
        let symtab = hpi.get_symbol_table(0);
        assert_eq!(symtab.len(), 2);
        assert_eq!(symtab[0].st_value, VPU_METADATA_STORAGE_ADDR);
        assert_eq!(symtab[1].st_value, VPU_WORKSPACE_ADDR);
        assert_eq!(symtab[1].st_size, VPU_WORKSPACE_SIZE_40XX);
        // Non-4000 arches take the throw path (only the 4000 HPI is translated).
        assert!(get_arch_specific_hpi(ArchKind::Npu3720).is_err());
        assert!(get_arch_specific_hpi(ArchKind::Unknown).is_err());
        // VersionsProvider (vpux_hpi.cpp:82-91).
        let vp = VersionsProvider::new(ArchKind::Npu4000).unwrap();
        assert_eq!(vp.get_library_elf_version(), Version::new(1, 4, 0));
        assert_eq!(vp.get_library_mi_version(), Version::new(11, 14, 0));
    }

    // checkCompatibilityString (hpi_comp_string.cpp:80-100) end to end.
    #[test]
    fn check_compatibility_string_rules() {
        let dd = DeviceDescriptor {
            size: 24,
            device_id: 0x643E,
            revision: 0,
            tile_count: 6,
        };
        // Good: LNL device, NPU4000 blob, 2 tiles, matching ELF ABI, older MI.
        assert!(check_compatibility_string(
            &dd,
            "compiler=X;npu=4000;t=2;elf=1.4.0;mi=11.4.10",
            None
        )
        .is_ok());
        // Wrong platform (npu=3720 vs hw NPU4000).
        let e =
            check_compatibility_string(&dd, "npu=3720;t=2;elf=1.4.0;mi=11.4.10", None).unwrap_err();
        assert_eq!(e.kind, HpiErrorKind::CompatibilityError);
        // Tile count exceeds hardware (t=7 vs 6).
        assert!(
            check_compatibility_string(&dd, "npu=4000;t=7;elf=1.4.0;mi=11.4.10", None).is_err()
        );
        // ELF ABI major mismatch.
        assert!(
            check_compatibility_string(&dd, "npu=4000;t=2;elf=2.4.0;mi=11.4.10", None).is_err()
        );
        // ELF ABI blob minor newer than lib.
        assert!(
            check_compatibility_string(&dd, "npu=4000;t=2;elf=1.5.0;mi=11.4.10", None).is_err()
        );
        // MI major mismatch.
        assert!(
            check_compatibility_string(&dd, "npu=4000;t=2;elf=1.4.0;mi=12.4.10", None).is_err()
        );
        // MI blob minor newer than lib static (11.14.0).
        assert!(
            check_compatibility_string(&dd, "npu=4000;t=2;elf=1.4.0;mi=11.15.0", None).is_err()
        );
        // Explicit fw MI version overrides the static one.
        assert!(check_compatibility_string(
            &dd,
            "npu=4000;t=2;elf=1.4.0;mi=11.15.0",
            Some(Version::new(11, 15, 0))
        )
        .is_ok());
        // Unknown attribute -> rejected.
        assert!(
            check_compatibility_string(&dd, "npu=4000;t=2;elf=1.4.0;mi=11.4.10;extra=1", None)
                .is_err()
        );
        // Missing required attribute.
        assert!(check_compatibility_string(&dd, "npu=4000;t=2;elf=1.4.0", None).is_err());
        // Unknown device ID -> UNKNOWN arch -> dispatch throws.
        let bad = DeviceDescriptor {
            size: 24,
            device_id: 0xDEAD,
            revision: 0,
            tile_count: 6,
        };
        assert!(
            check_compatibility_string(&bad, "npu=4000;t=2;elf=1.4.0;mi=11.4.10", None).is_err()
        );
    }

    // setHostParsedInference (hpi_4000.cpp:111-136) on a host buffer.
    #[test]
    fn set_host_parsed_inference_4000() {
        let hpi4000 = HostParsedInference4000::new(ArchKind::Npu4000);
        assert_eq!(
            hpi4000.get_parsed_inference_buffer_specs().size,
            align_up(size_of::<VpuHostParsedInference>() as u64, DEFAULT_ALIGN)
        );
        assert_eq!(hpi4000.get_parsed_inference_buffer_specs().size, 384);

        let mut buf = vec![0xFFu8; 384];
        let res_req = VpuResourceRequirements {
            nn_slice_length: 1_384_496,
            deprecated: [0; 6],
            nn_slice_count: 2,
            nn_barriers: 7,
        };
        hpi4000
            .set_host_parsed_inference(
                &mut buf,
                &[0xAA00_0000, 0xBB00_0000],
                &res_req,
                None,
                &Version::new(11, 4, 10),
                0,
            )
            .unwrap();
        let hpi: VpuHostParsedInference = read_pod(&buf);
        // Packed-struct fields are copied out to scalars before comparing
        // (references to them would be unaligned).
        let (nn_len, nn_count, nn_bar) = (
            hpi.resource_requirements.nn_slice_length,
            hpi.resource_requirements.nn_slice_count,
            hpi.resource_requirements.nn_barriers,
        );
        assert_eq!(nn_len, 1_384_496);
        assert_eq!(nn_count, 2);
        assert_eq!(nn_bar, 7);
        // Defaults used when the blob has no perf-metrics section
        // (hpi_4000.cpp:129).
        let pm = hpi.performance_metrics;
        let (freq_base, freq_step, bw_base, bw_step) =
            (pm.freq_base, pm.freq_step, pm.bw_base, pm.bw_step);
        let ticks0 = pm.ticks[0];
        let scal2 = pm.scalability[2];
        assert_eq!(freq_base, 700);
        assert_eq!(freq_step, 100);
        assert_eq!(bw_base, 2000);
        assert_eq!(bw_step, 100);
        assert_eq!(ticks0, [10, 12, 14, 16, 18]);
        assert_eq!(scal2, [0.0, 0.2, 0.4, 0.6, 0.8]);
        // mmi_access = version.getMIFormat() (0 in the note) — hpi_4000.cpp:132.
        let (mmi_access, mapped_addr, mapped_count) =
            (hpi.mmi_access, hpi.mapped.address, hpi.mapped.count);
        assert_eq!(mmi_access, 0);
        assert_eq!(mapped_addr, 0xAA00_0000);
        assert_eq!(mapped_count, 2);

        // Perf-metrics section present: copied verbatim (hpi_4000.cpp:123-127).
        let mut pm = vec![0u8; size_of::<VpuPerformanceMetrics>()];
        pm[0..4].copy_from_slice(&999u32.to_le_bytes()); // freq_base
        hpi4000
            .set_host_parsed_inference(
                &mut buf,
                &[1],
                &res_req,
                Some(&pm),
                &Version::new(11, 4, 10),
                pm.len() as u64,
            )
            .unwrap();
        let hpi: VpuHostParsedInference = read_pod(&buf);
        let freq_base = hpi.performance_metrics.freq_base;
        assert_eq!(freq_base, 999);

        // Perf section too small (hpi_4000.cpp:124-125).
        assert!(hpi4000
            .set_host_parsed_inference(
                &mut buf,
                &[1],
                &res_req,
                Some(&pm[..16]),
                &Version::new(11, 4, 10),
                16
            )
            .is_err());
        // Empty mapped_entry (hpi_4000.cpp:133).
        assert!(hpi4000
            .set_host_parsed_inference(&mut buf, &[], &res_req, None, &Version::new(11, 4, 10), 0)
            .is_err());
    }

    // The HPI constructor's gate order, exercised on the note/metadata level
    // via the static helpers (no device needed).
    #[test]
    fn constructor_gates_on_blob() {
        let blob = one_dma_blob();
        let loader = VpuxLoader::from_blob(blob.clone(), std::sync::Arc::new(FakeBm)).unwrap();

        // ABI note check (vpux_hpi.cpp:234-236): the blob's GNU ABI tag note
        // is 1.4.0, the NPU4000 lib is 1.4.0.
        let elf_abi =
            HostParsedInference::read_versioning_info_from(&loader, NT_GNU_ABI_TAG).unwrap();
        assert_eq!(
            (
                elf_abi.get_major(),
                elf_abi.get_minor(),
                elf_abi.get_patch()
            ),
            (1, 4, 0)
        );
        let lib_elf = get_arch_specific_hpi(ArchKind::Npu4000)
            .unwrap()
            .get_elf_lib_abi_version();
        assert!(Version::check_version_compatibility(
            &lib_elf,
            &elf_abi,
            VersionType::ElfAbiVersion
        )
        .is_ok());

        // MI note check (vpux_hpi.cpp:254-256): blob 11.4.10 vs lib 11.14.0.
        let mi =
            HostParsedInference::read_versioning_info_from(&loader, NT_NPU_MPI_VERSION).unwrap();
        assert_eq!(
            (mi.get_major(), mi.get_minor(), mi.get_patch()),
            (11, 4, 10)
        );
        let lib_mi = get_arch_specific_hpi(ArchKind::Npu4000)
            .unwrap()
            .get_static_mi_version();
        assert!(Version::check_version_compatibility(
            &lib_mi,
            &mi,
            VersionType::MappedInferenceVersion
        )
        .is_ok());

        // readMetadata / readPlatformInfo / checkCompilerHash (vpux_hpi.cpp:238-242).
        let metadata = HostParsedInference::read_metadata_from(&loader).unwrap();
        let blob_tile_count = metadata.m_resource_requirements.nn_slice_count as u64;
        assert_eq!(blob_tile_count, NPU4000_NN_SLICE_COUNT as u64);
        let platform = HostParsedInference::read_platform_info_from(&loader).unwrap();
        assert_eq!(platform.m_arch_kind, ArchKind::Npu4000);
        assert!(HostParsedInference::check_compiler_hash_from(&loader).is_ok());
        check_platform_compatibility(platform.m_arch_kind, ArchKind::Npu4000).unwrap();

        // Tile count check (vpux_hpi.cpp:258-268): blob 6 <= hw 6, but 6 > 6/2
        // on a non-3720 arch -> inferences may NOT run in parallel (:270-273).
        let blob_tile_count = metadata.m_resource_requirements.nn_slice_count as u64;
        let hw_tile_count = get_hardware_tile_count(ArchKind::Npu4000);
        check_tile_count_compatibility(blob_tile_count, hw_tile_count).unwrap();
        assert!(blob_tile_count > hw_tile_count / 2);
    }
}
